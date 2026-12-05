"""Synthetic capture-gap checks against a hand-computed oracle."""

import numpy as np

from src.regret import evaluate_series, evaluate_step_labeled, topk_indices


def test_hand_computed_single_step():
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.9, 0.1, 0.8, 0.2, 0.3])
    # B = ceil(0.4 * 5) = 2; top-2 scores are nodes 0 (illicit) and 2 (licit).
    r = evaluate_step_labeled(y, s, 40.0)
    assert r["budget"] == 2
    assert r["caught"] == 1
    assert r["oracle"] == 2
    assert r["gap"] == 1
    assert r["recall_at_b"] == 0.5
    assert r["precision_at_b"] == 0.5
    assert abs(r["random_mean"] - 0.8) < 1e-9


def test_perfect_ranking_zero_gap():
    y = np.array([1, 1, 0, 0])
    s = np.array([0.99, 0.98, 0.1, 0.2])
    r = evaluate_step_labeled(y, s, 50.0)  # B = 2
    assert r["caught"] == 2 and r["oracle"] == 2 and r["gap"] == 0


def test_ties_break_by_node_id():
    assert topk_indices(np.array([0.5, 0.5, 0.5, 0.1]), 2).tolist() == [0, 1]


def test_zero_illicit_step_defined():
    y = np.array([0, 0, 0])
    s = np.array([0.4, 0.5, 0.6])
    r = evaluate_step_labeled(y, s, 50.0)
    assert r["oracle"] == 0 and r["gap"] == 0
    assert r["recall_at_b"] is None


def test_pooled_normalized_gap():
    per_step = [
        {"t": 1, "y": np.array([1, 1, 0, 0, 0]), "score": np.array([0.9, 0.1, 0.8, 0.2, 0.3])},
        {"t": 2, "y": np.array([1, 0, 0, 0, 0]), "score": np.array([0.9, 0.1, 0.2, 0.3, 0.4])},
    ]
    res = evaluate_series(per_step, 40.0, "labeled")
    # Step 1 gap 1 (oracle 2), step 2 caught 1 oracle 1 gap 0.
    assert res["pooled"]["cumulative_gap"] == 1
    assert res["pooled"]["oracle"] == 3
    assert abs(res["pooled"]["normalized_gap"] - 1 / 3) < 1e-9
