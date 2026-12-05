"""Calibration: temperature scaling, Brier score, and expected calibration error.

Separates *ranking* collapse from *calibration* drift. A model can still rank
illicit nodes well (good capture gap) while its probabilities become badly
miscalibrated after the shift, or vice versa. Temperature is fit on validation
only (one scalar on the binary illicit probability), then Brier and ECE are
reported per step, before and after scaling, so the report can say which failure
mode dominates.

Because the scorer contract returns a probability (not logits), temperature
scaling is applied on the illicit probability via its logit: p' = sigmoid(
logit(p) / T). This is the binary-case equivalent of softmax temperature.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    return _sigmoid(_logit(np.asarray(probs, dtype=np.float64)) / max(temperature, _EPS))


def _binary_nll(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs, _EPS, 1.0 - _EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1.0 - p)))


def fit_temperature(probs: np.ndarray, y: np.ndarray, grid=None) -> float:
    """Fit the temperature minimizing binary NLL on labeled nodes (grid search)."""
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y)
    mask = y >= 0
    probs = probs[mask]
    y = y[mask].astype(np.float64)
    if probs.shape[0] == 0 or len(np.unique(y)) < 2:
        return 1.0
    if grid is None:
        grid = np.concatenate([np.linspace(0.05, 1.0, 20), np.linspace(1.1, 5.0, 40)])
    z = _logit(probs)
    best_t, best_nll = 1.0, np.inf
    for t in grid:
        p = _sigmoid(z / t)
        nll = _binary_nll(p, y)
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y)
    mask = y >= 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean((probs[mask] - y[mask]) ** 2))


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y)
    mask = y >= 0
    probs = probs[mask]
    y = y[mask].astype(np.float64)
    if probs.shape[0] == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = probs.shape[0]
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (probs > lo) & (probs <= hi) if i > 0 else (probs >= lo) & (probs <= hi)
        if in_bin.sum() == 0:
            continue
        conf = probs[in_bin].mean()
        acc = y[in_bin].mean()
        ece += (in_bin.sum() / n) * abs(acc - conf)
    return float(ece)


def calibration_report(model, snapshots, val_steps, eval_steps, device="cpu") -> dict:
    """Fit temperature on val, report per-step Brier/ECE before and after."""
    val_set = set(int(s) for s in val_steps)
    eval_set = set(int(s) for s in eval_steps)

    val_probs, val_y = [], []
    for snap in snapshots:
        if int(snap["t"]) in val_set:
            val_probs.append(np.asarray(model.illicit_score(snap)))
            val_y.append(np.asarray(snap["y"]))
    val_probs = np.concatenate(val_probs) if val_probs else np.empty(0)
    val_y = np.concatenate(val_y) if val_y else np.empty(0)
    temperature = fit_temperature(val_probs, val_y)

    per_step = {}
    for snap in snapshots:
        t = int(snap["t"])
        if t not in eval_set:
            continue
        p = np.asarray(model.illicit_score(snap))
        y = np.asarray(snap["y"])
        p_cal = apply_temperature(p, temperature)
        per_step[str(t)] = {
            "brier_raw": brier_score(p, y),
            "brier_cal": brier_score(p_cal, y),
            "ece_raw": expected_calibration_error(p, y),
            "ece_cal": expected_calibration_error(p_cal, y),
        }
    return {"temperature": temperature, "per_step": per_step}
