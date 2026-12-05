"""Train the milestone baselines and write metrics plus the F1 plot."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.baselines import run_logistic_regression, run_random_forest
from src.data import prepare
from src.gcn import train_gcn
from src.plot_results import plot_illicit_f1

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _public(result: dict) -> dict:
    hidden = {"state_dict", "history"}
    return {key: value for key, value in result.items() if key not in hidden}


def main() -> None:
    prepared = prepare()
    snapshots = prepared["snapshots"]
    print("split counts", json.dumps(prepared["counts"]), flush=True)

    print("fitting logistic regression", flush=True)
    logistic = run_logistic_regression(snapshots)
    print("logistic pooled", logistic["pooled_35_49"], flush=True)

    print("fitting random forest", flush=True)
    forest = run_random_forest(snapshots)
    print("forest pooled", forest["pooled_35_49"], flush=True)

    print("training gcn", flush=True)
    gcn = train_gcn(snapshots)
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.save(gcn["state_dict"], RESULTS / "gcn.pt")

    payload = {
        "counts": prepared["counts"],
        "n_nodes": prepared["n_nodes"],
        "n_edges": prepared["n_edges"],
        "n_cross_time_edges_dropped": prepared["n_cross_time_edges_dropped"],
        "logistic_regression": _public(logistic),
        "random_forest": _public(forest),
        "gcn": _public(gcn),
        "gcn_history": gcn["history"],
    }
    out = RESULTS / "metrics.json"
    out.write_text(json.dumps(payload, indent=2))
    plot_path = RESULTS / "illicit_f1_by_timestep.pdf"
    plot_illicit_f1(payload, plot_path)
    print(f"wrote {out}", flush=True)
    print(f"wrote {plot_path}", flush=True)


if __name__ == "__main__":
    main()
