"""Prequential filtration: no decision may depend on future information."""

import copy

import numpy as np
import pytest

from src.config import assert_no_future


def test_guard_raises_on_future():
    with pytest.raises(ValueError):
        assert_no_future(40, [38, 39, 41])


def test_guard_allows_past_and_present():
    assert_no_future(40, [1, 20, 40]) is None


def test_scores_unchanged_when_future_perturbed(prepared):
    """Perturbing later snapshots must not change earlier steps' frozen scores."""
    from src.models import GCN, train_static
    from src.selftrain import run_adaptation

    snaps = prepared["snapshots"]
    teacher = GCN(in_dim=snaps[0]["x_scaled"].shape[1])
    train_static(teacher, snaps, range(1, 35), range(35, 43), max_epochs=5, patience=10, seed=0)

    test_steps = range(43, 47)
    base = run_adaptation(teacher, snaps, test_steps, strategy="badast", seed=0)

    # Deep-copy and corrupt the features of the two LATEST steps.
    perturbed = copy.deepcopy(snaps)
    for s in perturbed:
        if int(s["t"]) in (45, 46):
            s["x_scaled"] = s["x_scaled"] + 100.0
    pert = run_adaptation(teacher, perturbed, test_steps, strategy="badast", seed=0)

    # Earlier steps (43, 44) were decided before any step-45/46 information,
    # so their scores must be byte-identical.
    for t in (43, 44):
        assert np.allclose(base["scores"][t], pert["scores"][t], atol=0, rtol=0)
