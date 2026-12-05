"""Illicit-class precision, recall, and F1."""

from __future__ import annotations

import numpy as np


def prf_illicit(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Score the illicit class. Labels are 1 illicit, 0 licit, -1 unlabeled."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labeled = y_true >= 0
    y_true = y_true[labeled]
    y_pred = y_pred[labeled]
    if y_pred.shape[0] != y_true.shape[0]:
        raise ValueError("prediction and label lengths differ")
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support_illicit": int(np.sum(y_true == 1)),
        "support_labeled": int(y_true.shape[0]),
    }


def pool_scores(parts: list[dict]) -> dict:
    tp = sum(p["tp"] for p in parts)
    fp = sum(p["fp"] for p in parts)
    fn = sum(p["fn"] for p in parts)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "support_illicit": int(sum(p["support_illicit"] for p in parts)),
        "support_labeled": int(sum(p["support_labeled"] for p in parts)),
    }
