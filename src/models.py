"""Model zoo and the shared scorer contract.

Every model in this project, tabular or graph, exposes one method:

    illicit_score(snap) -> np.ndarray of shape (n_nodes_in_snap,)

returning P(illicit) in [0, 1] for every node in snapshot order. The
capture-gap evaluator (``src/regret.py``) consumes these continuous scores and
never sees a hard label, so ranking quality at a budget is measured directly.

Two base classes capture the two regimes:

* ``StaticGraphModel`` - one snapshot's own adjacency at a time (GCN, Skip-GCN,
  MLP). Trained with one optimizer step per snapshot per epoch, the convention
  the milestone GCN established (documented, not a global full-batch step).
* ``TemporalGraphModel`` - a window of consecutive snapshots (EvolveGCN,
  rolling). Lives in ``src/evolvegcn.py``; the base class is here so both share
  ``illicit_score``, checkpoint I/O, and embedding extraction.

Reproducibility: adjacency and feature tensors are built fresh from the cached
numpy arrays and never written back onto the snapshot dict, so arms, seeds, and
adaptation runs can reuse one shared cache without mutating it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.config import CLASS_WEIGHTS


# --------------------------------------------------------------------------
# Tensor builders (no mutation of the snapshot dict)
# --------------------------------------------------------------------------
def build_adjacency(snap: dict, device: str = "cpu") -> torch.Tensor:
    """Sparse symmetric-normalized adjacency for one snapshot, built fresh."""
    n = snap["x_scaled"].shape[0]
    indices = torch.from_numpy(np.stack([snap["src"], snap["dst"]], axis=0).astype(np.int64))
    values = torch.from_numpy(np.ascontiguousarray(snap["w"]).astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, (n, n)).coalesce().to(device)


def build_features(snap: dict, key: str = "x_scaled", device: str = "cpu") -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(snap[key]).astype(np.float32)).to(device)


def build_labels(snap: dict, device: str = "cpu") -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(snap["y"]).astype(np.int64)).to(device)


def masked_adjacency(snap: dict, partition: np.ndarray, device: str = "cpu") -> torch.Tensor:
    """Adjacency with edges that CROSS a boolean partition removed.

    ``partition`` is a per-node boolean (e.g. the random train mask). An edge is
    kept only when both endpoints are on the same side, so message passing can
    never carry information across the random train/test partition. Within-side
    edges and self-loops are preserved, so a node always retains its own
    features; only cross-partition leakage is eliminated.
    """
    n = snap["x_scaled"].shape[0]
    src = snap["src"]
    dst = snap["dst"]
    w = snap["w"]
    edge_ok = partition[src] == partition[dst]
    src = src[edge_ok]
    dst = dst[edge_ok]
    w = w[edge_ok]
    indices = torch.from_numpy(np.stack([src, dst], axis=0).astype(np.int64))
    values = torch.from_numpy(np.ascontiguousarray(w).astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, (n, n)).coalesce().to(device)


def softmax_illicit(logits: torch.Tensor) -> np.ndarray:
    """P(illicit) = softmax(logits)[:, 1] as a numpy array."""
    with torch.no_grad():
        probs = F.softmax(logits, dim=1)[:, 1]
    return probs.detach().cpu().numpy()


# --------------------------------------------------------------------------
# Base classes
# --------------------------------------------------------------------------
class ScorerModel(ABC):
    """Anything that can rank nodes by illicit probability."""

    name: str = "scorer"

    @abstractmethod
    def illicit_score(self, snap: dict) -> np.ndarray:
        """Return P(illicit) in [0, 1] for every node in snapshot order."""


class StaticGraphModel(ScorerModel, nn.Module):
    """Base for models that consume a single snapshot's adjacency.

    Subclasses implement ``forward(x, adjacency, return_embedding=False)``.
    The per-snapshot optimizer-step training convention lives in ``train_static``.
    """

    feature_key: str = "x_scaled"

    def __init__(self):
        nn.Module.__init__(self)

    @abstractmethod
    def forward(self, x: torch.Tensor, adjacency: torch.Tensor, return_embedding: bool = False):
        ...

    def logits(self, snap: dict, device: str = "cpu") -> torch.Tensor:
        x = build_features(snap, self.feature_key, device)
        a = build_adjacency(snap, device)
        return self.forward(x, a)

    @torch.no_grad()
    def illicit_score(self, snap: dict, device: str = "cpu") -> np.ndarray:
        self.eval()
        return softmax_illicit(self.logits(snap, device))

    @torch.no_grad()
    def embed(self, snap: dict, device: str = "cpu") -> np.ndarray:
        """Penultimate-layer embedding for every node (shift/representation diagnostics)."""
        self.eval()
        x = build_features(snap, self.feature_key, device)
        a = build_adjacency(snap, device)
        _, emb = self.forward(x, a, return_embedding=True)
        return emb.detach().cpu().numpy()

    def save(self, path) -> None:
        torch.save({"name": self.name, "state_dict": self.state_dict()}, path)


class TemporalGraphModel(ScorerModel, nn.Module):
    """Base for models that consume a window of consecutive snapshots."""

    feature_key: str = "x_scaled"

    def __init__(self):
        nn.Module.__init__(self)


# --------------------------------------------------------------------------
# GCN (Kipf-Welling, 2-layer) with optional embedding output
# --------------------------------------------------------------------------
class GCN(StaticGraphModel):
    """2-layer GCN. Identical math to the milestone gcn.py, but ``forward`` can
    also return the penultimate (post-ReLU, post-propagation) embedding."""

    name = "gcn"

    def __init__(self, in_dim: int = 165, hidden: int = 100, n_classes: int = 2):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, n_classes)

    def forward(self, x, adjacency, return_embedding: bool = False):
        support = F.linear(x, self.lin1.weight, bias=None)
        hidden = torch.sparse.mm(adjacency, support) + self.lin1.bias
        hidden = F.relu(hidden)
        support = F.linear(hidden, self.lin2.weight, bias=None)
        logits = torch.sparse.mm(adjacency, support) + self.lin2.bias
        if return_embedding:
            return logits, hidden
        return logits


class SkipGCN(StaticGraphModel):
    """Weber's Skip-GCN: concatenate the raw input features to the GCN hidden
    embedding before the classifier, giving the classifier a direct path to the
    node's own features. The fair static ceiling."""

    name = "skip_gcn"

    def __init__(self, in_dim: int = 165, hidden: int = 100, n_classes: int = 2):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.classifier = nn.Linear(hidden + in_dim, n_classes)
        self.in_dim = in_dim
        self.hidden = hidden

    def forward(self, x, adjacency, return_embedding: bool = False):
        support = F.linear(x, self.lin1.weight, bias=None)
        hidden = torch.sparse.mm(adjacency, support) + self.lin1.bias
        hidden = F.relu(hidden)
        combined = torch.cat([hidden, x], dim=1)
        logits = F.linear(combined, self.classifier.weight, bias=None)
        logits = torch.sparse.mm(adjacency, logits) + self.classifier.bias
        if return_embedding:
            return logits, hidden
        return logits


class MLP(StaticGraphModel):
    """Feed-forward classifier on node features with NO message passing.

    Separates "graph helps" from "nonlinearity helps": if the MLP matches the
    GCN, the graph is not adding information at decision time. Adjacency is
    accepted and ignored so the static training loop can treat it uniformly.
    """

    name = "mlp"

    def __init__(self, in_dim: int = 165, hidden: int = 100, n_classes: int = 2):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, n_classes)

    def forward(self, x, adjacency=None, return_embedding: bool = False):
        hidden = F.relu(self.lin1(x))
        logits = self.lin2(hidden)
        if return_embedding:
            return logits, hidden
        return logits


STATIC_MODELS = {
    "gcn": GCN,
    "skip_gcn": SkipGCN,
    "mlp": MLP,
}


# --------------------------------------------------------------------------
# Shared training loop for static models
# --------------------------------------------------------------------------
def _class_weight_tensor(device: str) -> torch.Tensor:
    return torch.tensor(list(CLASS_WEIGHTS), dtype=torch.float32, device=device)


def train_static(
    model: StaticGraphModel,
    snapshots: list[dict],
    train_steps,
    val_steps,
    *,
    max_epochs: int = 400,
    patience: int = 40,
    lr: float = 1e-3,
    seed: int = 0,
    device: str = "cpu",
    select_fn=None,
    verbose: bool = False,
) -> dict:
    """Train a static model with one optimizer step per snapshot per epoch.

    ``select_fn(model) -> float`` returns the validation selection score (higher
    is better); the best state by that score is restored. Default is illicit F1
    on the val window, preserving the milestone behaviour; the final runs pass a
    capture-gap selector instead.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.to(device)

    train_set = set(int(s) for s in train_steps)
    train_snaps = [s for s in snapshots if int(s["t"]) in train_set]

    # Pre-build tensors once (read-only; not written back onto the snap dict).
    cache = {}
    for snap in train_snaps:
        t = int(snap["t"])
        cache[t] = {
            "x": build_features(snap, model.feature_key, device),
            "a": build_adjacency(snap, device),
            "y": build_labels(snap, device),
        }

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(weight=_class_weight_tensor(device))

    if select_fn is None:
        from src.metrics import prf_illicit, pool_scores

        def select_fn(m):
            parts = []
            for snap in snapshots:
                if int(snap["t"]) not in set(int(s) for s in val_steps):
                    continue
                scores = m.illicit_score(snap, device)
                pred = (scores >= 0.5).astype(np.int64)
                parts.append(prf_illicit(snap["y"], pred))
            return pool_scores(parts)["f1"]

    best_score = -1.0
    best_state = None
    best_epoch = 0
    wait = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        weighted_loss = 0.0
        n_labeled = 0
        for snap in train_snaps:
            t = int(snap["t"])
            y = cache[t]["y"]
            labeled = y >= 0
            if int(labeled.sum()) == 0:
                continue
            optimizer.zero_grad()
            logits = model(cache[t]["x"], cache[t]["a"])
            loss = criterion(logits[labeled], y[labeled])
            loss.backward()
            optimizer.step()
            count = int(labeled.sum())
            weighted_loss += float(loss.item()) * count
            n_labeled += count

        val_score = select_fn(model)
        history.append(
            {"epoch": epoch, "train_loss": weighted_loss / max(n_labeled, 1), "val_score": val_score}
        )
        if verbose:
            print(
                f"[{model.name}] epoch {epoch:03d} loss {history[-1]['train_loss']:.4f} "
                f"val_score {val_score:.4f}",
                flush=True,
            )
        if val_score > best_score + 1e-4:
            best_score = val_score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        "best_epoch": best_epoch,
        "best_val_score": float(best_score),
        "epochs_ran": history[-1]["epoch"] if history else 0,
        "history": history,
    }
