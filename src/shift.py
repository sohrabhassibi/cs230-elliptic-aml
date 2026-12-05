"""Distribution-distance utilities shared by self-training and diagnostics.

Central Moment Discrepancy (CMD) and an RBF-kernel Maximum Mean Discrepancy
(MMD) measure how far two embedding (or feature) distributions are. BA-DAST
uses CMD to align its pseudo-labeled set to the current unlabeled target; the
diagnostics use both to describe the pre/post-shutdown feature shift. Keeping
one implementation means the number the method optimizes and the number the
report plots are computed identically.
"""

from __future__ import annotations

import numpy as np


def _minmax_scale(x: np.ndarray, y: np.ndarray):
    """Scale both arrays into [0, 1] per dimension using their joint range.

    CMD is defined for distributions on a bounded interval; min-max scaling by
    the pooled range is the standard way to apply it to real activations.
    """
    both = np.vstack([x, y])
    lo = both.min(axis=0)
    hi = both.max(axis=0)
    rng = np.where(hi > lo, hi - lo, 1.0)
    return (x - lo) / rng, (y - lo) / rng


def cmd(x: np.ndarray, y: np.ndarray, k: int = 5) -> float:
    """Central Moment Discrepancy up to order ``k`` (Zellinger et al., 2017)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape[0] == 0 or y.shape[0] == 0:
        return float("nan")
    xs, ys = _minmax_scale(x, y)
    mx = xs.mean(axis=0)
    my = ys.mean(axis=0)
    total = np.linalg.norm(mx - my)
    for order in range(2, k + 1):
        cx = ((xs - mx) ** order).mean(axis=0)
        cy = ((ys - my) ** order).mean(axis=0)
        total += np.linalg.norm(cx - cy)
    return float(total)


def _pairwise_sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa = np.sum(a * a, axis=1)[:, None]
    bb = np.sum(b * b, axis=1)[None, :]
    return np.maximum(aa + bb - 2.0 * a @ b.T, 0.0)


def mmd_rbf(x: np.ndarray, y: np.ndarray, gamma: float | None = None, max_n: int = 2000, seed: int = 0) -> float:
    """Unbiased-ish RBF MMD^2 with the median-distance bandwidth heuristic."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if x.shape[0] > max_n:
        x = x[rng.choice(x.shape[0], max_n, replace=False)]
    if y.shape[0] > max_n:
        y = y[rng.choice(y.shape[0], max_n, replace=False)]
    if x.shape[0] == 0 or y.shape[0] == 0:
        return float("nan")
    dxx = _pairwise_sq_dists(x, x)
    dyy = _pairwise_sq_dists(y, y)
    dxy = _pairwise_sq_dists(x, y)
    if gamma is None:
        med = np.median(dxy[dxy > 0]) if np.any(dxy > 0) else 1.0
        gamma = 1.0 / (med + 1e-12)
    kxx = np.exp(-gamma * dxx).mean()
    kyy = np.exp(-gamma * dyy).mean()
    kxy = np.exp(-gamma * dxy).mean()
    return float(kxx + kyy - 2.0 * kxy)


def per_feature_mean_shift(x_ref: np.ndarray, x_cur: np.ndarray) -> np.ndarray:
    """Standardized per-feature mean shift (|mu_cur - mu_ref| / sigma_ref)."""
    mu_ref = x_ref.mean(axis=0)
    sd_ref = x_ref.std(axis=0)
    sd_ref = np.where(sd_ref > 0, sd_ref, 1.0)
    return np.abs(x_cur.mean(axis=0) - mu_ref) / sd_ref
