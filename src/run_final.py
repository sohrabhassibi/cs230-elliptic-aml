"""End-to-end orchestrator for the Elliptic final-project empirics.

Runs the model grid and the BA-DAST adaptation arms over seeds [0, 1, 2],
scores everything with the capture-gap evaluator on both estimands and the full
budget grid, runs the diagnostics and calibration, validates EvolveGCN against
its exact-reproduction split, and (if the files are present) repeats on
Elliptic++. Writes machine-readable results, per-node score arrays (.npz),
checkpoints, and a run log with the git commit and frozen protocol.

Priority tiers (see the plan) are honoured: Tier 1 (capture-gap evaluator,
static encoders, BA-DAST three arms, primary comparison) and Tier 2 (extra
baselines, EvolveGCN, ablations, calibration, diagnostics) run by default;
Tier 3 (Elliptic++) runs only when its data is available.

Usage:
    python -m src.run_final                 # full run, both datasets if present
    python -m src.run_final --seeds 0        # a single seed (quick smoke)
    python -m src.run_final --no-evolvegcn   # skip the heaviest model
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from src.config import (
    BUDGET_GRID_PCT,
    POOLED_STEPS,
    PRIMARY_BUDGET_PCT,
    PROTOCOL,
    SEEDS,
    TEST_STEPS,
    TRAIN_STEPS,
    VAL_STEPS,
    EVOLVE_REPRO_TEST_STEPS,
    EVOLVE_REPRO_TRAIN_STEPS,
    EVOLVE_REPRO_VAL_STEPS,
)
from src.metrics import pool_scores, prf_illicit
from src.regret import collect_scores, evaluate_grid
from src.seeding import seed_everything

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PRED_DIR = RESULTS / "predictions"
CKPT_DIR = RESULTS / "checkpoints"
RUNLOG_DIR = RESULTS / "run_log"

WINDOWS = {"val": VAL_STEPS, "test": TEST_STEPS, "pooled_35_49": POOLED_STEPS}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


class PredictionStore:
    """Accumulate per-step score arrays and labels, then save one .npz."""

    def __init__(self):
        self.arrays = {}

    def add(self, entity: str, per_step: list[dict]):
        for rec in per_step:
            t = int(rec["t"])
            self.arrays[f"y__t{t}"] = np.asarray(rec["y"])
            self.arrays[f"{entity}__t{t}"] = np.asarray(rec["score"], dtype=np.float64)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.arrays)


def _window_f1(per_step: list[dict], steps) -> dict:
    wanted = set(int(s) for s in steps)
    parts = []
    for rec in per_step:
        if int(rec["t"]) not in wanted:
            continue
        pred = (np.asarray(rec["score"]) >= 0.5).astype(np.int64)
        parts.append(prf_illicit(rec["y"], pred))
    return pool_scores(parts) if parts else None


def _filter(per_step, steps):
    wanted = set(int(s) for s in steps)
    return [r for r in per_step if int(r["t"]) in wanted]


def summarize_scores(per_step: list[dict], windows=WINDOWS, budgets=BUDGET_GRID_PCT) -> dict:
    """Capture-gap (both estimands, all budgets) and F1 per requested window."""
    out = {"capture": {}, "f1": {}}
    for wname, steps in windows.items():
        sub = _filter(per_step, steps)
        if not sub:
            continue
        out["f1"][wname] = _window_f1(sub, steps)
        out["capture"][wname] = {
            "labeled": {b: evaluate_grid(sub, [float(b_)], "labeled")[f"{b_:g}"]["pooled"]
                        for b, b_ in [(f"{x:g}", x) for x in budgets]},
            "operational": {b: evaluate_grid(sub, [float(b_)], "operational")[f"{b_:g}"]["pooled"]
                            for b, b_ in [(f"{x:g}", x) for x in budgets]},
        }
    return out


# --------------------------------------------------------------------------
# Model training / scoring for one seed
# --------------------------------------------------------------------------
def train_static_models(snaps, in_dim, seed):
    from src.models import GCN, MLP, SkipGCN, train_static
    from src.regret import capture_gap_selector

    selector = capture_gap_selector(snaps, VAL_STEPS, PRIMARY_BUDGET_PCT)
    models = {}
    infos = {}
    for name, cls in [("gcn", GCN), ("skip_gcn", SkipGCN), ("mlp", MLP)]:
        m = cls(in_dim=in_dim)
        info = train_static(m, snaps, TRAIN_STEPS, VAL_STEPS, seed=seed, select_fn=selector)
        models[name] = m
        infos[name] = info
    return models, infos


def fit_tabular(snaps, seed):
    from src.baselines import fit_local_only, fit_logreg, fit_random_forest, fit_rolling

    return {
        "logistic_regression": fit_logreg(snaps, TRAIN_STEPS, seed=seed),
        "random_forest": fit_random_forest(snaps, TRAIN_STEPS, seed=seed),
        "local_features": fit_local_only(snaps, TRAIN_STEPS, seed=seed),
        "rolling": fit_rolling(snaps, TRAIN_STEPS, halflife=5, seed=seed),
    }


def run_seed(snaps, in_dim, seed, *, with_evolvegcn=True, adaptation=True, dataset="elliptic"):
    from src.calibration import calibration_report
    from src.selftrain import run_adaptation

    store = PredictionStore()
    records = {"models": {}, "adaptation": {}, "train_info": {}, "calibration": {}}

    # --- scorer models (score over the pooled 35-49 window) ----------------
    scorers = {}
    tab = fit_tabular(snaps, seed)
    scorers.update(tab)
    static, infos = train_static_models(snaps, in_dim, seed)
    scorers.update(static)
    records["train_info"].update({k: _public_info(v) for k, v in infos.items()})

    if with_evolvegcn:
        from src.evolvegcn import train_evolvegcn

        evo, evo_info = train_evolvegcn(
            snaps, TRAIN_STEPS, VAL_STEPS, seed=seed, select="gap", budget_pct=PRIMARY_BUDGET_PCT
        )
        scorers["evolvegcn_o"] = evo
        records["train_info"]["evolvegcn_o"] = _public_info(evo_info)

    # Checkpoints: static encoders + EvolveGCN (torch state dicts; gitignored).
    import torch

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("gcn", "skip_gcn", "mlp"):
        torch.save(static[name].state_dict(), CKPT_DIR / f"{dataset}_seed{seed}_{name}.pt")
    if with_evolvegcn:
        torch.save(scorers["evolvegcn_o"].state_dict(), CKPT_DIR / f"{dataset}_seed{seed}_evolvegcn_o.pt")

    for name, scorer in scorers.items():
        per_step = collect_scores(scorer, snaps, POOLED_STEPS)
        store.add(name, per_step)
        records["models"][name] = summarize_scores(per_step)
        records["calibration"][name] = calibration_report(scorer, snaps, VAL_STEPS, TEST_STEPS)

    # --- adaptation arms on the chosen teacher -----------------------------
    teacher_name, teacher = _select_teacher(static, snaps)
    records["teacher"] = teacher_name
    if adaptation:
        import torch

        arm_specs = _arm_specs()
        for label, (strategy, frozen, continual) in arm_specs.items():
            want_ckpt = label == "badast"
            out = run_adaptation(
                teacher, snaps, TEST_STEPS, strategy=strategy, frozen=frozen,
                continual=continual, train_steps=TRAIN_STEPS,
                primary_budget_pct=PRIMARY_BUDGET_PCT, seed=seed, return_model=want_ckpt,
            )
            if want_ckpt and "model" in out:
                torch.save(out["model"].state_dict(), CKPT_DIR / f"{dataset}_seed{seed}_adapt_badast.pt")
            per_step = [{"t": t, "y": _y_for(snaps, t), "score": out["scores"][t]} for t in sorted(out["scores"])]
            store.add(f"adapt_{label}", per_step)
            records["adaptation"][label] = {
                "capture": summarize_scores(per_step, windows={"test": TEST_STEPS})["capture"]["test"],
                "f1": summarize_scores(per_step, windows={"test": TEST_STEPS})["f1"]["test"],
                "diagnostics": out["diagnostics"],
                "strategy": strategy, "frozen": frozen, "continual": continual,
            }

    store.save(PRED_DIR / f"{dataset}_seed{seed}.npz")
    return records


def _arm_specs():
    """Arm label -> (strategy, frozen, continual)."""
    from src.selftrain import STRATEGY_ARMS

    specs = {a: (a, False, True) for a in STRATEGY_ARMS}
    specs["badast_frozen"] = ("badast", True, True)
    specs["badast_independent"] = ("badast", False, False)
    return specs


def _select_teacher(static, snaps):
    """Pick GCN vs Skip-GCN by validation capture gap (lower is better)."""
    from src.regret import collect_scores, evaluate_series

    best_name, best_model, best_gap = None, None, np.inf
    for name in ("gcn", "skip_gcn"):
        per_step = collect_scores(static[name], snaps, VAL_STEPS)
        gap = evaluate_series(per_step, PRIMARY_BUDGET_PCT, "labeled")["pooled"]["normalized_gap"]
        if gap < best_gap:
            best_name, best_model, best_gap = name, static[name], gap
    return best_name, best_model


def _y_for(snaps, t):
    for s in snaps:
        if int(s["t"]) == int(t):
            return np.asarray(s["y"])
    raise KeyError(t)


def _public_info(info: dict) -> dict:
    return {k: v for k, v in info.items() if k != "history"}


# --------------------------------------------------------------------------
# Diagnostics (per seed) and EvolveGCN exact-repro (seed 0)
# --------------------------------------------------------------------------
def run_diagnostics(snaps, seed):
    from src.diagnostics import feature_shift_report, random_split_optimism, representation_report
    from src.models import GCN, train_static
    from src.regret import capture_gap_selector
    from src.selftrain import run_adaptation

    diag = {}
    diag["random_split_optimism"] = random_split_optimism(snaps, seed=seed)
    diag["feature_shift"] = feature_shift_report(snaps)

    teacher = GCN(in_dim=snaps[0]["x_scaled"].shape[1])
    train_static(teacher, snaps, TRAIN_STEPS, VAL_STEPS, seed=seed,
                 select_fn=capture_gap_selector(snaps, VAL_STEPS, PRIMARY_BUDGET_PCT))
    out = run_adaptation(teacher, snaps, TEST_STEPS, strategy="badast", seed=seed, return_model=True)
    diag["representation"] = representation_report(teacher, out["model"], snaps, seed=seed)
    return diag


def evolvegcn_exact_repro(snaps, seed=0):
    """Validate EvolveGCN on the published 31/5/13 split against ~0.51-0.58 F1."""
    from src.evolvegcn import train_evolvegcn
    from src.regret import collect_scores

    model, info = train_evolvegcn(
        snaps, EVOLVE_REPRO_TRAIN_STEPS, EVOLVE_REPRO_VAL_STEPS,
        seed=seed, select="f1",
    )
    per_step = collect_scores(model, snaps, EVOLVE_REPRO_TEST_STEPS)
    parts = [prf_illicit(r["y"], (np.asarray(r["score"]) >= 0.5).astype(np.int64)) for r in per_step]
    pooled = pool_scores(parts)
    return {
        "split": "31/5/13",
        "test_steps": [EVOLVE_REPRO_TEST_STEPS[0], EVOLVE_REPRO_TEST_STEPS[-1]],
        "pooled_illicit_f1": pooled["f1"],
        "published_band": [0.51, 0.58],
        "in_band": 0.45 <= pooled["f1"] <= 0.62,
        "best_epoch": info["best_epoch"],
    }


# --------------------------------------------------------------------------
# Dataset driver
# --------------------------------------------------------------------------
def run_dataset(prepared, dataset, seeds, *, with_evolvegcn, adaptation, diagnostics):
    snaps = prepared["snapshots"]
    in_dim = int(prepared["n_features"])
    result = {"counts": prepared["counts"], "n_features": in_dim, "seeds": {}}
    for seed in seeds:
        t0 = time.time()
        seed_everything(seed)
        print(f"[{dataset}] seed {seed}: training + scoring", flush=True)
        rec = run_seed(snaps, in_dim, seed, with_evolvegcn=with_evolvegcn,
                       adaptation=adaptation, dataset=dataset)
        if diagnostics:
            print(f"[{dataset}] seed {seed}: diagnostics", flush=True)
            rec["diagnostics"] = run_diagnostics(snaps, seed)
        rec["seconds"] = round(time.time() - t0, 1)
        result["seeds"][str(seed)] = rec
        print(f"[{dataset}] seed {seed}: done in {rec['seconds']}s", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--no-evolvegcn", action="store_true")
    ap.add_argument("--no-adaptation", action="store_true")
    ap.add_argument("--no-diagnostics", action="store_true")
    ap.add_argument("--skip-elliptic-pp", action="store_true")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    started = time.time()

    from src.data import prepare

    payload = {
        "protocol": PROTOCOL.as_dict(),
        "primary_comparison": _primary_comparison_dict(),
        "git_commit": git_commit(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "datasets": {},
    }

    prepared = prepare()
    payload["datasets"]["elliptic"] = run_dataset(
        prepared, "elliptic", args.seeds,
        with_evolvegcn=not args.no_evolvegcn,
        adaptation=not args.no_adaptation,
        diagnostics=not args.no_diagnostics,
    )
    payload["datasets"]["elliptic"]["evolvegcn_exact_repro"] = (
        None if args.no_evolvegcn else evolvegcn_exact_repro(prepared["snapshots"], seed=args.seeds[0])
    )

    # Tier 3: Elliptic++ augmented-feature robustness, only if available.
    if not args.skip_elliptic_pp:
        from src import data_pp

        if data_pp.files_available():
            print("Elliptic++ files found: running augmented-feature robustness", flush=True)
            prepared_pp = data_pp.prepare()
            payload["datasets"]["elliptic_pp"] = run_dataset(
                prepared_pp, "elliptic_pp", args.seeds,
                with_evolvegcn=not args.no_evolvegcn,
                adaptation=not args.no_adaptation,
                diagnostics=not args.no_diagnostics,
            )
        else:
            payload["datasets"]["elliptic_pp"] = {"skipped": True, "reason": "files not downloaded"}
            print("Elliptic++ files not found: skipping Tier-3 (download to enable)", flush=True)

    payload["total_seconds"] = round(time.time() - started, 1)

    out = RESULTS / "metrics_final.json"
    out.write_text(json.dumps(payload, indent=2, default=_json_default))
    _write_runlog(payload)
    _write_summary_csv(payload)
    print(f"wrote {out}", flush=True)
    print(f"total wall-clock {payload['total_seconds']}s", flush=True)


def _primary_comparison_dict():
    from src.config import PRIMARY_COMPARISON as pc

    return {
        "metric": pc.metric, "budget_pct": pc.budget_pct,
        "window": [pc.window[0], pc.window[-1]], "arms": list(pc.arms),
        "focus": list(pc.focus), "pairing": pc.pairing, "description": pc.description,
    }


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _write_runlog(payload):
    RUNLOG_DIR.mkdir(parents=True, exist_ok=True)
    log = {
        "git_commit": payload["git_commit"],
        "environment": payload["environment"],
        "protocol": payload["protocol"],
        "total_seconds": payload["total_seconds"],
        "train_info": {
            ds: {seed: rec.get("train_info", {}) for seed, rec in d.get("seeds", {}).items()}
            for ds, d in payload["datasets"].items() if isinstance(d, dict) and "seeds" in d
        },
    }
    (RUNLOG_DIR / "run_log.json").write_text(json.dumps(log, indent=2, default=_json_default))


def _write_summary_csv(payload):
    import csv

    rows = []
    for ds, d in payload["datasets"].items():
        if not isinstance(d, dict) or "seeds" not in d:
            continue
        for seed, rec in d["seeds"].items():
            for name, mrec in rec.get("models", {}).items():
                for wname, cap in mrec.get("capture", {}).items():
                    f1 = mrec.get("f1", {}).get(wname) or {}
                    for budget, pooled in cap["labeled"].items():
                        rows.append(_row(ds, name, seed, wname, budget, pooled, f1))
            for label, arec in rec.get("adaptation", {}).items():
                cap = arec.get("capture", {}).get("labeled", {})
                f1 = arec.get("f1") or {}
                for budget, pooled in cap.items():
                    rows.append(_row(ds, f"adapt_{label}", seed, "test", budget, pooled, f1))

    path = RESULTS / "summary.csv"
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["dataset", "model", "seed", "split", "budget_pct", "precision", "recall",
                         "f1", "capture_gap", "normalized_gap", "recall_at_b", "lift"])
        writer.writerows(rows)


def _row(ds, name, seed, wname, budget, pooled, f1):
    return [
        ds, name, seed, wname, budget,
        (f1 or {}).get("precision"), (f1 or {}).get("recall"), (f1 or {}).get("f1"),
        pooled.get("cumulative_gap"), pooled.get("normalized_gap"),
        pooled.get("recall_at_b"), pooled.get("lift"),
    ]


if __name__ == "__main__":
    main()
