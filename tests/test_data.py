"""Split-count and no-overlap invariants on the prepared snapshots."""

import numpy as np

from src.config import TEST_STEPS, TRAIN_STEPS, VAL_STEPS


def test_step_ranges_frozen():
    assert TRAIN_STEPS == tuple(range(1, 35))
    assert VAL_STEPS == tuple(range(35, 43))
    assert TEST_STEPS == tuple(range(43, 50))


def test_snapshots_partition_nodes(prepared):
    snaps = prepared["snapshots"]
    total = sum(s["y"].shape[0] for s in snaps)
    assert total == prepared["n_nodes"]
    # Each snapshot is a distinct time step, so node sets are disjoint by step.
    steps = [int(s["t"]) for s in snaps]
    assert len(steps) == len(set(steps))
    assert steps == sorted(steps)


def test_known_split_counts(prepared):
    counts = prepared["counts"]
    # These are the fixed facts the report cites.
    assert counts["test"]["timesteps"] == "43-49"
    assert counts["test"]["illicit"] == 169
    assert counts["test"]["labeled"] == 6687
    assert counts["train"]["timesteps"] == "1-34"
    assert counts["val"]["timesteps"] == "35-42"


def test_no_cross_time_edges_within_snapshot(prepared):
    # Every edge in a snapshot connects nodes of that snapshot only (local ids).
    for snap in prepared["snapshots"]:
        n = snap["y"].shape[0]
        assert snap["src"].max(initial=-1) < n
        assert snap["dst"].max(initial=-1) < n


def test_labels_are_valid(prepared):
    for snap in prepared["snapshots"]:
        vals = np.unique(snap["y"])
        assert set(vals.tolist()) <= {-1, 0, 1}
