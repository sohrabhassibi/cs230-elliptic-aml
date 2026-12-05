"""Edge cases for the illicit precision/recall/F1 scorer."""

import numpy as np

from src.metrics import pool_scores, prf_illicit


def test_no_positives_predicted():
    y = np.array([0, 0, 1, 1])
    pred = np.array([0, 0, 0, 0])
    r = prf_illicit(y, pred)
    assert r["precision"] == 0.0
    assert r["recall"] == 0.0
    assert r["f1"] == 0.0
    assert r["tp"] == 0 and r["fn"] == 2


def test_all_correct_positives():
    y = np.array([1, 1, 1])
    pred = np.array([1, 1, 1])
    r = prf_illicit(y, pred)
    assert r["precision"] == 1.0
    assert r["recall"] == 1.0
    assert r["f1"] == 1.0


def test_unlabeled_excluded():
    y = np.array([-1, 1, 0, -1])
    pred = np.array([1, 1, 0, 1])
    r = prf_illicit(y, pred)
    # Only the two labeled nodes count; both correct -> perfect.
    assert r["support_labeled"] == 2
    assert r["f1"] == 1.0


def test_pooling_matches_manual():
    a = prf_illicit(np.array([1, 0]), np.array([1, 0]))
    b = prf_illicit(np.array([1, 1]), np.array([0, 1]))
    pooled = pool_scores([a, b])
    assert pooled["tp"] == 2
    assert pooled["fn"] == 1
