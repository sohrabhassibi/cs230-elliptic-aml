"""Load Elliptic snapshots and the temporal split.

Each transaction appears in one time step. Model inputs are the 165
non-time features. The scaler is fit on timesteps 1-34 only.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "elliptic_bitcoin_dataset"
CACHE_PATH = ROOT / "data" / "cache" / "prepared.pkl"
CACHE_VERSION = 1

TRAIN_STEPS = range(1, 35)
VAL_STEPS = range(35, 43)
TEST_STEPS = range(43, 50)
POOLED_STEPS = range(35, 50)


def _normalized_adjacency(n: int, src: np.ndarray, dst: np.ndarray):
    """Undirected graph with self-loops and symmetric normalization."""
    if src.size:
        a = np.minimum(src, dst)
        b = np.maximum(src, dst)
        pairs = np.unique(np.stack([a, b], axis=1), axis=0)
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        src_u = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(n, dtype=np.int64)])
        dst_u = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(n, dtype=np.int64)])
    else:
        src_u = np.arange(n, dtype=np.int64)
        dst_u = np.arange(n, dtype=np.int64)
    degree = np.bincount(src_u, minlength=n).astype(np.float64)
    inv_sqrt = np.zeros(n, dtype=np.float64)
    nonzero = degree > 0
    inv_sqrt[nonzero] = 1.0 / np.sqrt(degree[nonzero])
    weight = (inv_sqrt[src_u] * inv_sqrt[dst_u]).astype(np.float32)
    return src_u.astype(np.int64), dst_u.astype(np.int64), weight


def _split_counts(snapshots: list[dict], steps: range) -> dict:
    wanted = set(steps)
    nodes = illicit = licit = unlabeled = 0
    for snap in snapshots:
        if snap["t"] not in wanted:
            continue
        y = snap["y"]
        nodes += int(y.shape[0])
        illicit += int(np.sum(y == 1))
        licit += int(np.sum(y == 0))
        unlabeled += int(np.sum(y < 0))
    return {
        "timesteps": f"{steps.start}-{steps.stop - 1}",
        "nodes": nodes,
        "illicit": illicit,
        "licit": licit,
        "unlabeled": unlabeled,
        "labeled": illicit + licit,
    }


def prepare(data_dir: Path = DATA_DIR, cache_path: Path = CACHE_PATH) -> dict:
    if cache_path.exists():
        with cache_path.open("rb") as handle:
            cached = pickle.load(handle)
        if cached.get("version") == CACHE_VERSION:
            return cached

    print("reading Elliptic CSVs", flush=True)
    raw = pd.read_csv(data_dir / "elliptic_txs_features.csv", header=None)
    tx_id = raw.iloc[:, 0].to_numpy(dtype=np.int64)
    time = raw.iloc[:, 1].to_numpy(dtype=np.int64)
    features = raw.iloc[:, 2:].to_numpy(dtype=np.float32)
    del raw
    if features.shape[1] != 165:
        raise ValueError(f"expected 165 features, found {features.shape[1]}")
    if not np.isfinite(features).all():
        raise ValueError("features contain non-finite values")
    if len(np.unique(tx_id)) != len(tx_id):
        raise ValueError("transaction ids are not unique")

    classes = pd.read_csv(data_dir / "elliptic_txs_classes.csv")
    class_map = {"1": 1, "2": 0, "unknown": -1}
    order = np.argsort(tx_id)
    sorted_ids = tx_id[order]
    class_ids = classes["txId"].to_numpy(dtype=np.int64)
    positions = np.searchsorted(sorted_ids, class_ids)
    if not np.array_equal(sorted_ids[positions], class_ids):
        raise ValueError("class file contains unknown transaction ids")
    labels = np.full(len(tx_id), -1, dtype=np.int64)
    mapped = classes["class"].astype(str).map(class_map)
    if mapped.isna().any():
        raise ValueError("unexpected class label")
    labels[order[positions]] = mapped.to_numpy(dtype=np.int64)

    edges = pd.read_csv(data_dir / "elliptic_txs_edgelist.csv")
    src_ids = edges["txId1"].to_numpy(dtype=np.int64)
    dst_ids = edges["txId2"].to_numpy(dtype=np.int64)
    src_pos = np.searchsorted(sorted_ids, src_ids)
    dst_pos = np.searchsorted(sorted_ids, dst_ids)
    if not np.array_equal(sorted_ids[src_pos], src_ids) or not np.array_equal(sorted_ids[dst_pos], dst_ids):
        raise ValueError("edgelist contains unknown transaction ids")
    src = order[src_pos]
    dst = order[dst_pos]
    same_time = time[src] == time[dst]
    n_cross = int((~same_time).sum())
    src = src[same_time]
    dst = dst[same_time]

    train_rows = (time >= 1) & (time <= 34)
    scaler = StandardScaler()
    scaler.fit(features[train_rows])
    scaled = scaler.transform(features).astype(np.float32)

    snapshots = []
    for step in range(1, 50):
        nodes = np.flatnonzero(time == step)
        local = np.full(len(tx_id), -1, dtype=np.int64)
        local[nodes] = np.arange(nodes.shape[0], dtype=np.int64)
        in_step = (time[src] == step)
        src_local = local[src[in_step]]
        dst_local = local[dst[in_step]]
        adj_src, adj_dst, adj_w = _normalized_adjacency(nodes.shape[0], src_local, dst_local)
        snapshots.append(
            {
                "t": int(step),
                "x_raw": features[nodes],
                "x_scaled": scaled[nodes],
                "y": labels[nodes],
                "src": adj_src,
                "dst": adj_dst,
                "w": adj_w,
            }
        )

    prepared = {
        "version": CACHE_VERSION,
        "n_cross_time_edges_dropped": n_cross,
        "n_nodes": int(len(tx_id)),
        "n_edges": int(src.shape[0]),
        "n_features": 165,
        "snapshots": snapshots,
        "counts": {
            "all": _split_counts(snapshots, range(1, 50)),
            "train": _split_counts(snapshots, TRAIN_STEPS),
            "val": _split_counts(snapshots, VAL_STEPS),
            "test": _split_counts(snapshots, TEST_STEPS),
            "pooled_35_49": _split_counts(snapshots, POOLED_STEPS),
        },
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(prepared, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        f"cached {prepared['n_nodes']} nodes, {prepared['n_edges']} same-time edges, "
        f"dropped {n_cross} cross-time edges",
        flush=True,
    )
    return prepared
