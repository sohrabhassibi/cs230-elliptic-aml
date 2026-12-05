"""Elliptic++ augmented-feature transaction loader.

Elliptic++ (Elmougy and Liu, KDD 2023; git-disl/EllipticPlusPlus) is NOT an
independent dataset: its transaction graph is the SAME 203,769 transactions over
the same 49 time steps, with an augmented feature set (~180+ features) and the
same labels. Running the pipeline here is therefore an *augmented-feature
robustness check* - does the post-shutdown collapse and the BA-DAST adaptation
gap survive a richer feature set on the same transactions? - not a second,
independent replication. The report must say so.

The files ship via Google Drive links in that repo and are not committed here.
If they are absent, this loader stops with a clear message rather than guessing
a source. It verifies the feature count and step range directly from the files
(no hard-coded 166/49) and uses a separate cache keyed by its own version so it
never collides with the base Elliptic cache.

Produced snapshots have the SAME schema as src/data.py (keys: t, x_raw,
x_scaled, y, src, dst, w), so every model, the capture-gap evaluator, BA-DAST,
and the diagnostics run unchanged.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data import _normalized_adjacency, _split_counts

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "elliptic_pp"
CACHE_PATH = ROOT / "data" / "cache" / "prepared_pp.pkl"
# Own version namespace so the Elliptic++ cache never collides with Elliptic's.
CACHE_VERSION = 100

TRAIN_STEPS = range(1, 35)
VAL_STEPS = range(35, 43)
TEST_STEPS = range(43, 50)
POOLED_STEPS = range(35, 50)

# Candidate file names seen across releases of the Elliptic++ transaction set.
_FEATURE_CANDIDATES = ["txs_features.csv", "elliptic_txs_features.csv"]
_CLASS_CANDIDATES = ["txs_classes.csv", "elliptic_txs_classes.csv"]
_EDGE_CANDIDATES = ["txs_edgelist.csv", "elliptic_txs_edgelist.csv"]

_CLASS_MAP = {"1": 1, "2": 0, "unknown": -1, "3": -1, "-1": -1}


def _find(data_dir: Path, candidates: list[str]) -> Path | None:
    for name in candidates:
        p = data_dir / name
        if p.exists():
            return p
    return None


def _download_message(data_dir: Path) -> str:
    return (
        f"Elliptic++ transaction files were not found in {data_dir}.\n"
        "This is a user-download dependency (like the base Elliptic CSVs).\n"
        "Download the Transactions Dataset from the Google Drive links in the\n"
        "git-disl/EllipticPlusPlus repository and place these files there:\n"
        "  - a features CSV  (one of: " + ", ".join(_FEATURE_CANDIDATES) + ")\n"
        "  - a classes CSV   (one of: " + ", ".join(_CLASS_CANDIDATES) + ")\n"
        "  - an edgelist CSV (one of: " + ", ".join(_EDGE_CANDIDATES) + ")\n"
        "Then re-run. The loader verifies the schema and step range from the files."
    )


def files_available(data_dir: Path = DATA_DIR) -> bool:
    return all(_find(data_dir, c) is not None for c in (_FEATURE_CANDIDATES, _CLASS_CANDIDATES, _EDGE_CANDIDATES))


def _read_features(path: Path):
    """Read the features CSV, auto-detecting a header row.

    Returns (tx_id, time, features, feature_names). The first two columns are
    the transaction id and the time step; the rest are features. n_features is
    whatever the file provides, verified downstream.
    """
    head = pd.read_csv(path, nrows=5)
    first_col = str(head.columns[0]).strip().lower()
    has_header = first_col in {"txid", "tx_id", "id"} or not first_col.lstrip("-").isdigit()
    raw = pd.read_csv(path, header=0 if has_header else None)
    feature_names = list(raw.columns[2:]) if has_header else [f"f{i}" for i in range(raw.shape[1] - 2)]
    tx_id = raw.iloc[:, 0].to_numpy(dtype=np.int64)
    time = raw.iloc[:, 1].to_numpy(dtype=np.int64)
    features = raw.iloc[:, 2:].to_numpy(dtype=np.float32)
    return tx_id, time, features, feature_names


def _read_classes(path: Path):
    classes = pd.read_csv(path)
    # Expect columns [txId, class]; tolerate alternate names/positions.
    cols = {c.lower(): c for c in classes.columns}
    id_col = cols.get("txid") or classes.columns[0]
    cls_col = cols.get("class") or classes.columns[-1]
    return classes[id_col].to_numpy(dtype=np.int64), classes[cls_col].astype(str).to_numpy()


def prepare(data_dir: Path = DATA_DIR, cache_path: Path = CACHE_PATH) -> dict:
    if cache_path.exists():
        with cache_path.open("rb") as handle:
            cached = pickle.load(handle)
        if cached.get("version") == CACHE_VERSION:
            return cached

    if not files_available(data_dir):
        raise FileNotFoundError(_download_message(data_dir))

    feat_path = _find(data_dir, _FEATURE_CANDIDATES)
    class_path = _find(data_dir, _CLASS_CANDIDATES)
    edge_path = _find(data_dir, _EDGE_CANDIDATES)

    print(f"reading Elliptic++ features from {feat_path.name}", flush=True)
    tx_id, time, features, feature_names = _read_features(feat_path)
    n_features = int(features.shape[1])
    if not np.isfinite(features).all():
        raise ValueError("Elliptic++ features contain non-finite values")
    if len(np.unique(tx_id)) != len(tx_id):
        raise ValueError("Elliptic++ transaction ids are not unique")

    steps_present = np.unique(time)
    step_lo, step_hi = int(steps_present.min()), int(steps_present.max())
    print(f"Elliptic++ schema: {n_features} features, steps {step_lo}-{step_hi} "
          f"({tx_id.shape[0]} transactions)", flush=True)

    class_ids, class_raw = _read_classes(class_path)
    order = np.argsort(tx_id)
    sorted_ids = tx_id[order]
    positions = np.searchsorted(sorted_ids, class_ids)
    if not np.array_equal(sorted_ids[positions], class_ids):
        raise ValueError("Elliptic++ class file references unknown transaction ids")
    labels = np.full(len(tx_id), -1, dtype=np.int64)
    mapped = np.array([_CLASS_MAP.get(str(c).strip(), None) for c in class_raw])
    if any(m is None for m in mapped):
        bad = sorted({str(c) for c, m in zip(class_raw, mapped) if m is None})
        raise ValueError(f"Elliptic++ unexpected class labels: {bad}")
    labels[order[positions]] = mapped.astype(np.int64)

    edges = pd.read_csv(edge_path)
    src_ids = edges.iloc[:, 0].to_numpy(dtype=np.int64)
    dst_ids = edges.iloc[:, 1].to_numpy(dtype=np.int64)
    src_pos = np.searchsorted(sorted_ids, src_ids)
    dst_pos = np.searchsorted(sorted_ids, dst_ids)
    if not np.array_equal(sorted_ids[src_pos], src_ids) or not np.array_equal(sorted_ids[dst_pos], dst_ids):
        raise ValueError("Elliptic++ edgelist references unknown transaction ids")
    src = order[src_pos]
    dst = order[dst_pos]
    same_time = time[src] == time[dst]
    n_cross = int((~same_time).sum())
    src, dst = src[same_time], dst[same_time]

    train_rows = (time >= TRAIN_STEPS.start) & (time < TRAIN_STEPS.stop)
    scaler = StandardScaler()
    scaler.fit(features[train_rows])
    scaled = scaler.transform(features).astype(np.float32)

    snapshots = []
    for step in range(step_lo, step_hi + 1):
        nodes = np.flatnonzero(time == step)
        local = np.full(len(tx_id), -1, dtype=np.int64)
        local[nodes] = np.arange(nodes.shape[0], dtype=np.int64)
        in_step = time[src] == step
        adj_src, adj_dst, adj_w = _normalized_adjacency(nodes.shape[0], local[src[in_step]], local[dst[in_step]])
        snapshots.append({
            "t": int(step),
            "x_raw": features[nodes],
            "x_scaled": scaled[nodes],
            "y": labels[nodes],
            "src": adj_src,
            "dst": adj_dst,
            "w": adj_w,
        })

    prepared = {
        "version": CACHE_VERSION,
        "dataset": "elliptic_pp",
        "n_cross_time_edges_dropped": n_cross,
        "n_nodes": int(len(tx_id)),
        "n_edges": int(src.shape[0]),
        "n_features": n_features,
        "feature_names": feature_names,
        "step_range": [step_lo, step_hi],
        "snapshots": snapshots,
        "counts": {
            "all": _split_counts(snapshots, range(step_lo, step_hi + 1)),
            "train": _split_counts(snapshots, TRAIN_STEPS),
            "val": _split_counts(snapshots, VAL_STEPS),
            "test": _split_counts(snapshots, TEST_STEPS),
            "pooled_35_49": _split_counts(snapshots, POOLED_STEPS),
        },
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(prepared, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"cached Elliptic++: {prepared['n_nodes']} nodes, {n_features} features, "
          f"{prepared['n_edges']} same-time edges", flush=True)
    return prepared
