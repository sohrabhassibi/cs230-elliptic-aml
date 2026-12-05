"""Inductive 2-layer GCN with class-weighted cross-entropy."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.metrics import pool_scores, prf_illicit


class GCN(nn.Module):
    def __init__(self, in_dim: int = 165, hidden: int = 100, n_classes: int = 2):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        # H = ReLU(A_hat X W + b), then logits = A_hat H W + b.
        support = F.linear(x, self.lin1.weight, bias=None)
        hidden = torch.sparse.mm(adjacency, support) + self.lin1.bias
        hidden = F.relu(hidden)
        support = F.linear(hidden, self.lin2.weight, bias=None)
        return torch.sparse.mm(adjacency, support) + self.lin2.bias


def _adjacency(snap: dict) -> torch.Tensor:
    if "A" not in snap:
        n = snap["x_scaled"].shape[0]
        indices = torch.from_numpy(np.stack([snap["src"], snap["dst"]], axis=0))
        values = torch.from_numpy(np.ascontiguousarray(snap["w"]))
        snap["A"] = torch.sparse_coo_tensor(indices, values, (n, n)).coalesce()
        snap["x_t"] = torch.from_numpy(np.ascontiguousarray(snap["x_scaled"]))
        snap["y_t"] = torch.from_numpy(np.ascontiguousarray(snap["y"]))
    return snap["A"]


@torch.no_grad()
def _predict_split(model: GCN, snapshots: list[dict], lo: int, hi: int) -> dict:
    model.eval()
    parts = []
    by_timestep = {}
    for snap in snapshots:
        step = snap["t"]
        if step < lo or step > hi:
            continue
        logits = model(snap["x_t"], _adjacency(snap))
        pred = torch.argmax(logits, dim=1).numpy()
        score = prf_illicit(snap["y"], pred)
        parts.append(score)
        by_timestep[str(step)] = score
    pooled = pool_scores(parts)
    return pooled, by_timestep


def train_gcn(
    snapshots: list[dict],
    max_epochs: int = 400,
    patience: int = 40,
    lr: float = 1e-3,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    for snap in snapshots:
        _adjacency(snap)

    model = GCN()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([0.3, 0.7]))
    train_snaps = [snap for snap in snapshots if snap["t"] <= 34]

    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    wait = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        weighted_loss = 0.0
        n_labeled = 0
        for snap in train_snaps:
            labeled = snap["y_t"] >= 0
            if int(labeled.sum()) == 0:
                continue
            optimizer.zero_grad()
            logits = model(snap["x_t"], snap["A"])
            loss = criterion(logits[labeled], snap["y_t"][labeled])
            loss.backward()
            optimizer.step()
            count = int(labeled.sum())
            weighted_loss += float(loss.item()) * count
            n_labeled += count

        val_score, _ = _predict_split(model, snapshots, 35, 42)
        val_f1 = val_score["f1"]
        history.append({"epoch": epoch, "train_loss": weighted_loss / max(n_labeled, 1), "val_f1": val_f1})
        print(
            f"epoch {epoch:03d}  train_loss {history[-1]['train_loss']:.4f}  val_illicit_f1 {val_f1:.4f}",
            flush=True,
        )
        if val_f1 > best_f1 + 1e-4:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"early stop at epoch {epoch}; best epoch {best_epoch} val_f1 {best_f1:.4f}", flush=True)
                break

    model.load_state_dict(best_state)
    val_score, val_by_t = _predict_split(model, snapshots, 35, 42)
    test_score, test_by_t = _predict_split(model, snapshots, 43, 49)
    pooled_score, pooled_by_t = _predict_split(model, snapshots, 35, 49)
    return {
        "val": val_score,
        "test": test_score,
        "pooled_35_49": pooled_score,
        "by_timestep": pooled_by_t,
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "epochs_ran": history[-1]["epoch"],
        "history": history,
        "state_dict": model.state_dict(),
    }
