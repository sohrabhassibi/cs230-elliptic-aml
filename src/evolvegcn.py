"""EvolveGCN-O: a GCN whose layer weights are evolved over time by a GRU.

Follows Pareja et al. (AAAI 2020), the -O ("output"/weight-only) variant: each
GCN weight matrix is the hidden state of a matrix GRU cell and is rolled forward
one step per snapshot. Unlike -H, there is no node-embedding input to the GRU;
the weights evolve from their own history. This is the right variant for
Elliptic, where nodes do not persist across time steps.

Training uses truncated backprop through time with a 5-step window (detach the
evolving weights every 5 steps), class-weighted cross-entropy, and Adam at
lr 5e-3, matching the reproduced recipe. Inference carries the weight evolution
across the full observed sequence (the whole point of the model), then reads the
logits at each step.

Two configs are provided (see src/config.py): an exact-reproduction split
(31/5/13) used only to check the implementation against the published illicit-F1
band, and the main research split (34/8/7). The static GCN already reaches ~0.58
pooled F1 on our split, so hitting that band on 34/8/7 is NOT evidence of a
correct EvolveGCN; the acceptance check is the exact-repro config.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.config import CLASS_WEIGHTS
from src.models import TemporalGraphModel, build_adjacency, build_features, build_labels, softmax_illicit


class MatGRUGate(nn.Module):
    """One GRU gate over a weight matrix: act(W x + U h + b)."""

    def __init__(self, rows: int, cols: int, activation):
        super().__init__()
        self.W = nn.Parameter(torch.empty(rows, rows))
        self.U = nn.Parameter(torch.empty(rows, rows))
        self.bias = nn.Parameter(torch.zeros(rows, cols))
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.U)
        self.activation = activation

    def forward(self, x: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        return self.activation(self.W @ x + self.U @ hidden + self.bias)


class MatGRUCell(nn.Module):
    """Evolve a weight matrix prev_Q one time step (EvolveGCN-O)."""

    def __init__(self, rows: int, cols: int):
        super().__init__()
        self.update = MatGRUGate(rows, cols, torch.sigmoid)
        self.reset = MatGRUGate(rows, cols, torch.sigmoid)
        self.htilda = MatGRUGate(rows, cols, torch.tanh)
        # Bias the update gate toward retaining the previous weights so the
        # evolution starts close to the identity. Without this, composing the
        # GRU over ~30 steps makes the weights (and hence the logits and loss)
        # explode, which we observed as divergence at the recipe's lr.
        with torch.no_grad():
            self.update.bias.fill_(-2.0)

    def forward(self, prev_Q: torch.Tensor) -> torch.Tensor:
        update = self.update(prev_Q, prev_Q)
        reset = self.reset(prev_Q, prev_Q)
        h_cap = reset * prev_Q
        h_cap = self.htilda(prev_Q, h_cap)
        return (1 - update) * prev_Q + update * h_cap


class EvolveGCNO(TemporalGraphModel):
    """Two evolving GCN layers straight to logits, mirroring the static GCN.

    The architecture matches src/models.GCN (in -> hidden -> n_classes, with a
    bias on each layer) so that, in-distribution, EvolveGCN-O is directly
    comparable to the static GCN; the only difference is that both layer weight
    matrices are rolled forward in time by a matrix GRU. The hidden size matches
    the static GCN (100) rather than the larger size that generalized poorly.
    """

    name = "evolvegcn_o"

    def __init__(self, in_dim: int = 165, hidden: int = 100, n_classes: int = 2):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        # Learned initial weights (the GRU hidden state at t=0) and biases.
        self.init_W1 = nn.Parameter(torch.empty(in_dim, hidden))
        self.init_W2 = nn.Parameter(torch.empty(hidden, n_classes))
        nn.init.xavier_uniform_(self.init_W1)
        nn.init.xavier_uniform_(self.init_W2)
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.b2 = nn.Parameter(torch.zeros(n_classes))
        self.gru1 = MatGRUCell(in_dim, hidden)
        self.gru2 = MatGRUCell(hidden, n_classes)

        self._snapshots = None  # set at train time; used for cached scoring
        self._score_cache = None

    # --- core sequence forward -------------------------------------------
    def _layer(self, adjacency, x, W, b):
        return torch.sparse.mm(adjacency, x @ W) + b

    def forward_window(self, window, device: str = "cpu", want_embed_last: bool = False):
        """Evolve weights across a window of snapshots; return per-step logits.

        ``window`` is an ordered list of snapshot dicts. Returns a list aligned
        with the window of (step, logits) and, optionally, the last embedding.
        """
        W1 = self.init_W1
        W2 = self.init_W2
        outputs = []
        last_embed = None
        for snap in window:
            W1 = self.gru1(W1)
            W2 = self.gru2(W2)
            x = build_features(snap, self.feature_key, device)
            a = build_adjacency(snap, device)
            h1 = F.relu(self._layer(a, x, W1, self.b1))
            logits = self._layer(a, h1, W2, self.b2)
            outputs.append((int(snap["t"]), logits))
            last_embed = h1
        if want_embed_last:
            return outputs, last_embed
        return outputs

    # --- cached scoring over the full sequence ---------------------------
    @torch.no_grad()
    def _build_cache(self, device: str = "cpu"):
        self.eval()
        outputs = self.forward_window(self._snapshots, device)
        self._score_cache = {t: softmax_illicit(logits) for t, logits in outputs}

    def illicit_score(self, snap: dict, device: str = "cpu") -> np.ndarray:
        if self._score_cache is None:
            if self._snapshots is None:
                raise RuntimeError("EvolveGCNO needs its sequence set before scoring")
            self._build_cache(device)
        return self._score_cache[int(snap["t"])]

    @torch.no_grad()
    def embed(self, snap: dict, device: str = "cpu") -> np.ndarray:
        """Embedding at one step, evolving weights through that step."""
        self.eval()
        prefix = [s for s in self._snapshots if int(s["t"]) <= int(snap["t"])]
        _, last_embed = self.forward_window(prefix, device, want_embed_last=True)
        return last_embed.detach().cpu().numpy()

    def invalidate_cache(self):
        self._score_cache = None


def _class_weight_tensor(device: str) -> torch.Tensor:
    return torch.tensor(list(CLASS_WEIGHTS), dtype=torch.float32, device=device)


def train_evolvegcn(
    snapshots,
    train_steps,
    val_steps,
    *,
    hidden: int = 256,
    window: int = 5,
    lr: float = 1e-3,
    grad_clip: float = 1.0,
    max_epochs: int = 200,
    patience: int = 25,
    seed: int = 0,
    device: str = "cpu",
    select: str = "gap",
    budget_pct: float = 5.0,
    verbose: bool = False,
) -> tuple[EvolveGCNO, dict]:
    """Train EvolveGCN-O with truncated BPTT over a ``window``-step span.

    ``select='f1'`` picks the best epoch by val illicit F1 (used for the
    exact-reproduction check); ``select='gap'`` picks by negative normalized
    capture gap on the val window (used for the main runs).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    in_dim = snapshots[0]["x_scaled"].shape[1]
    model = EvolveGCNO(in_dim=in_dim, hidden=hidden)
    model.to(device)
    model._snapshots = snapshots

    train_set = set(int(s) for s in train_steps)
    ordered_train = [s for s in snapshots if int(s["t"]) in train_set]
    ordered_train.sort(key=lambda s: int(s["t"]))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(weight=_class_weight_tensor(device))

    # Pre-build train labels (read-only).
    labels = {int(s["t"]): build_labels(s, device) for s in ordered_train}

    def val_score(m) -> float:
        m.invalidate_cache()
        if select == "f1":
            from src.metrics import prf_illicit, pool_scores
            parts = []
            for snap in snapshots:
                if int(snap["t"]) not in set(int(s) for s in val_steps):
                    continue
                pred = (m.illicit_score(snap, device) >= 0.5).astype(np.int64)
                parts.append(prf_illicit(snap["y"], pred))
            return pool_scores(parts)["f1"]
        from src.regret import collect_scores, evaluate_series
        per_step = collect_scores(m, snapshots, val_steps)
        return -evaluate_series(per_step, budget_pct, "labeled")["pooled"]["normalized_gap"]

    best = -1e9
    best_state = None
    best_epoch = 0
    wait = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        model.invalidate_cache()
        # Evolve across the full train sequence; detach every `window` steps
        # (truncated BPTT) and take an optimizer step on the accumulated loss.
        W1 = model.init_W1
        W2 = model.init_W2
        optimizer.zero_grad()
        accum_loss = 0.0
        accum_count = 0
        steps_in_chunk = 0
        total_loss = 0.0
        total_count = 0
        for snap in ordered_train:
            t = int(snap["t"])
            W1 = model.gru1(W1)
            W2 = model.gru2(W2)
            x = build_features(snap, model.feature_key, device)
            a = build_adjacency(snap, device)
            h1 = F.relu(model._layer(a, x, W1, model.b1))
            logits = model._layer(a, h1, W2, model.b2)
            y = labels[t]
            labeled = y >= 0
            if int(labeled.sum()) > 0:
                loss = criterion(logits[labeled], y[labeled])
                accum_loss = accum_loss + loss
                count = int(labeled.sum())
                accum_count += count
                total_loss += float(loss.item()) * count
                total_count += count
            steps_in_chunk += 1
            if steps_in_chunk >= window:
                if accum_count > 0:
                    accum_loss.backward()
                    if grad_clip:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                optimizer.zero_grad()
                W1 = W1.detach()
                W2 = W2.detach()
                accum_loss = 0.0
                accum_count = 0
                steps_in_chunk = 0
        # Flush the final partial chunk.
        if steps_in_chunk > 0 and accum_count > 0 and isinstance(accum_loss, torch.Tensor):
            accum_loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad()

        vs = val_score(model)
        history.append({"epoch": epoch, "train_loss": total_loss / max(total_count, 1), "val_score": vs})
        if verbose:
            print(f"[evolvegcn] epoch {epoch:03d} loss {history[-1]['train_loss']:.4f} val {vs:.4f}", flush=True)
        if vs > best + 1e-4:
            best = vs
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.invalidate_cache()
    return model, {
        "best_epoch": best_epoch,
        "best_val_score": float(best),
        "select": select,
        "epochs_ran": history[-1]["epoch"] if history else 0,
        "history": history,
    }
