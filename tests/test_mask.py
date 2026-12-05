"""The edge-masked random split must never keep an edge crossing the partition."""

import numpy as np

from src.models import masked_adjacency


def test_no_edge_crosses_partition(prepared):
    rng = np.random.default_rng(0)
    for snap in prepared["snapshots"][:8]:
        n = snap["y"].shape[0]
        if n == 0:
            continue
        partition = rng.random(n) < 0.7
        a = masked_adjacency(snap, partition).coalesce()
        idx = a.indices().numpy()
        src, dst = idx[0], idx[1]
        # Every surviving edge connects two nodes on the same side.
        assert np.all(partition[src] == partition[dst])


def test_self_loops_survive(prepared):
    # Self-loops are same-partition by definition, so they must remain.
    snap = prepared["snapshots"][5]
    n = snap["y"].shape[0]
    rng = np.random.default_rng(1)
    partition = rng.random(n) < 0.7
    a = masked_adjacency(snap, partition).coalesce()
    idx = a.indices().numpy()
    self_loops = int(np.sum(idx[0] == idx[1]))
    assert self_loops == n
