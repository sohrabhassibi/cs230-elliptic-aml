"""Regenerate every report artifact from saved results - no retraining.

Reads results/metrics_final.json and the per-seed .npz score arrays and writes:

  results/aggregates.json  seed mean/std/min/max per dataset x model/arm x
                           split x budget, plus the pre-registered primary
                           comparison as paired per-seed differences.
  results/facts.json       the specific headline numbers with provenance.
  results/tables/          booktabs LaTeX tables (+ CSV) ready to \\input.
  results/figures/         every figure as PDF + PNG + a sidecar caption.
  results/MANIFEST.json    claim/table/figure -> artifact -> config -> commit.
  results/run_log/assets.json  the list of generated assets.

Run after src/run_final.py. Safe to re-run; it reads only saved arrays.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.config import BUDGET_GRID_PCT, POOLED_STEPS, PRIMARY_BUDGET_PCT, TEST_STEPS, TRAIN_STEPS, VAL_STEPS
from src.metrics import prf_illicit
from src.regret import evaluate_step_labeled

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PRED_DIR = RESULTS / "predictions"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

PRIMARY_KEY = f"{PRIMARY_BUDGET_PCT:g}"
MODEL_ORDER = ["logistic_regression", "local_features", "random_forest", "rolling", "mlp",
               "gcn", "skip_gcn", "evolvegcn_o"]
ARM_ORDER = ["control", "naive", "badast", "cmd_no_bandpass", "bandpass_no_cmd",
             "confidence_matched", "random_matched", "equal_class", "entropy_min",
             "badast_frozen", "badast_independent"]
DISPLAY = {
    "logistic_regression": "Logistic regression", "local_features": "LR, local features only",
    "random_forest": "Random forest", "rolling": "LR, recency-weighted", "mlp": "MLP",
    "gcn": "GCN", "skip_gcn": "Skip-GCN", "evolvegcn_o": "EvolveGCN-O",
    "control": "Control (no adaptation)", "naive": "Naive self-training", "badast": "BA-DAST (full)",
    "cmd_no_bandpass": "Matching, no band-pass", "bandpass_no_cmd": "Band-pass, no matching",
    "confidence_matched": "Top-confidence (count-matched)", "random_matched": "Random (count-matched)",
    "equal_class": "BA-DAST, class-balanced", "entropy_min": "Entropy minimization",
    "badast_frozen": "BA-DAST, first layer frozen", "badast_independent": "BA-DAST, reset each step",
}


def _display(name):
    return DISPLAY.get(name, name.replace("_", "\\_"))


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_payload() -> dict:
    return json.loads((RESULTS / "metrics_final.json").read_text())


def load_npz(dataset: str, seed: int):
    path = PRED_DIR / f"{dataset}_seed{seed}.npz"
    return np.load(path) if path.exists() else None


def _stats(values):
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if arr.size == 0:
        return None
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(arr.size),
    }


# --------------------------------------------------------------------------
# Aggregation across seeds
# --------------------------------------------------------------------------
def aggregate(payload: dict) -> dict:
    agg = {}
    for ds, d in payload["datasets"].items():
        if not isinstance(d, dict) or "seeds" not in d:
            continue
        seeds = list(d["seeds"].keys())
        agg[ds] = {"models": {}, "adaptation": {}, "calibration": {}}

        # models: capture metrics per window/budget + F1 per window
        for name in _entities(d, "models"):
            agg[ds]["models"][name] = {}
            for window in ("val", "test", "pooled_35_49"):
                wagg = {"f1": _agg_f1(d, name, window, seeds)}
                for budget in [f"{b:g}" for b in BUDGET_GRID_PCT]:
                    wagg[budget] = _agg_capture(d, "models", name, window, budget, seeds)
                agg[ds]["models"][name][window] = wagg

        # adaptation arms: test window only
        for arm in _entities(d, "adaptation"):
            agg[ds]["adaptation"][arm] = {"f1": _agg_arm_f1(d, arm, seeds)}
            for budget in [f"{b:g}" for b in BUDGET_GRID_PCT]:
                agg[ds]["adaptation"][arm][budget] = _agg_arm_capture(d, arm, budget, seeds)

        # calibration: per-model seed-mean temperature
        for name in _entities(d, "models"):
            temps = [d["seeds"][s]["calibration"].get(name, {}).get("temperature")
                     for s in seeds if name in d["seeds"][s].get("calibration", {})]
            agg[ds]["calibration"][name] = {"temperature": _stats(temps)}

        agg[ds]["primary_comparison"] = _primary_comparison(d, seeds)
    return agg


def _entities(d, kind):
    names = set()
    for s in d["seeds"]:
        names.update(d["seeds"][s].get(kind, {}).keys())
    return [n for n in (MODEL_ORDER if kind == "models" else ARM_ORDER) if n in names] + \
           [n for n in names if n not in MODEL_ORDER and n not in ARM_ORDER]


def _agg_capture(d, kind, name, window, budget, seeds):
    out = {}
    for metric in ("normalized_gap", "recall_at_b", "lift", "cumulative_gap"):
        vals = []
        for s in seeds:
            try:
                vals.append(d["seeds"][s][kind][name]["capture"][window]["labeled"][budget][metric])
            except (KeyError, TypeError):
                pass
        out[metric] = _stats(vals)
    return out


def _agg_arm_capture(d, arm, budget, seeds):
    out = {}
    for metric in ("normalized_gap", "recall_at_b", "lift", "cumulative_gap"):
        vals = []
        for s in seeds:
            try:
                vals.append(d["seeds"][s]["adaptation"][arm]["capture"]["labeled"][budget][metric])
            except (KeyError, TypeError):
                pass
        out[metric] = _stats(vals)
    return out


def _agg_f1(d, name, window, seeds):
    out = {}
    for metric in ("f1", "precision", "recall"):
        vals = []
        for s in seeds:
            try:
                vals.append(d["seeds"][s]["models"][name]["f1"][window][metric])
            except (KeyError, TypeError):
                pass
        out[metric] = _stats(vals)
    return out


def _agg_arm_f1(d, arm, seeds):
    out = {}
    for metric in ("f1", "precision", "recall"):
        vals = []
        for s in seeds:
            try:
                vals.append(d["seeds"][s]["adaptation"][arm]["f1"][metric])
            except (KeyError, TypeError):
                pass
        out[metric] = _stats(vals)
    return out


def _primary_comparison(d, seeds):
    """Paired per-seed differences in test normalized gap at the primary budget."""
    def gap(seed, arm):
        try:
            return d["seeds"][seed]["adaptation"][arm]["capture"]["labeled"][PRIMARY_KEY]["normalized_gap"]
        except (KeyError, TypeError):
            return None

    diffs = {"badast_vs_control": [], "badast_vs_naive": []}
    per_seed = {}
    for s in seeds:
        c, n, b = gap(s, "control"), gap(s, "naive"), gap(s, "badast")
        per_seed[s] = {"control": c, "naive": n, "badast": b}
        if c is not None and b is not None:
            diffs["badast_vs_control"].append(c - b)  # positive => badast lower gap (better)
        if n is not None and b is not None:
            diffs["badast_vs_naive"].append(n - b)
    out = {"budget_pct": PRIMARY_BUDGET_PCT, "per_seed": per_seed, "paired_differences": {}}
    for k, v in diffs.items():
        out["paired_differences"][k] = {"values": v, "stats": _stats(v)}
    out["interpretation"] = "positive difference => BA-DAST has a lower (better) capture gap"
    return out


# --------------------------------------------------------------------------
# Per-step quantities straight from the .npz arrays
# --------------------------------------------------------------------------
def per_step_cumgap(dataset, seeds, entity, steps, budget):
    """Seed-mean and std cumulative capture gap over steps for one entity."""
    curves = []
    for s in seeds:
        npz = load_npz(dataset, int(s))
        if npz is None:
            continue
        gaps = []
        ok = True
        for t in steps:
            yk, sk = f"y__t{t}", f"{entity}__t{t}"
            if sk not in npz.files:
                ok = False
                break
            gaps.append(evaluate_step_labeled(npz[yk], npz[sk], budget)["gap"])
        if ok:
            curves.append(np.cumsum(gaps))
    if not curves:
        return None
    arr = np.vstack(curves)
    return {"steps": list(steps), "cumulative": arr.mean(axis=0).tolist(), "std": arr.std(axis=0).tolist()}


def per_step_f1(dataset, seeds, entity, steps):
    acc = {str(t): [] for t in steps}
    for s in seeds:
        npz = load_npz(dataset, int(s))
        if npz is None:
            continue
        for t in steps:
            sk, yk = f"{entity}__t{t}", f"y__t{t}"
            if sk in npz.files:
                acc[str(t)].append(prf_illicit(npz[yk], (npz[sk] >= 0.5).astype(int))["f1"])
    return {t: float(np.mean(v)) if v else None for t, v in acc.items()}


# --------------------------------------------------------------------------
# Facts (headline numbers with provenance)
# --------------------------------------------------------------------------
def build_facts(payload, agg) -> dict:
    ds = "elliptic"
    d = payload["datasets"][ds]
    seeds = list(d["seeds"].keys())
    commit = payload.get("git_commit")

    def fact(value, source, **extra):
        return {"value": value, "source": source, "git_commit": commit, **extra}

    facts = {}

    # Random-forest collapse, computed from the saved arrays (seed-mean).
    rf_val = _recall_window(ds, seeds, "random_forest", VAL_STEPS)
    rf_test = _recall_window(ds, seeds, "random_forest", TEST_STEPS)
    rf_42 = _recall_window(ds, seeds, "random_forest", [42])
    rf_43 = _recall_window(ds, seeds, "random_forest", [43])
    facts["rf_recall_val"] = fact(rf_val, "predictions/*.npz", split="35-42", budget="0.5-rule")
    facts["rf_recall_test"] = fact(rf_test, "predictions/*.npz", split="43-49")
    facts["rf_recall_step42"] = fact(rf_42, "predictions/*.npz", split="42")
    facts["rf_recall_step43"] = fact(rf_43, "predictions/*.npz", split="43")

    # EvolveGCN exact reproduction.
    er = d.get("evolvegcn_exact_repro") or {}
    facts["evolvegcn_exactrepro_f1"] = fact(er.get("pooled_illicit_f1"), "metrics_final.json",
                                            split="31/5/13 test 37-49", published_band=er.get("published_band"),
                                            in_band=er.get("in_band"))

    # Primary comparison (paired per-seed diffs at the primary budget, test).
    pc = agg[ds]["primary_comparison"]["paired_differences"]
    facts["badast_vs_control_gap_reduction"] = fact(
        (pc["badast_vs_control"]["stats"] or {}).get("mean"),
        "aggregates.json:primary_comparison", budget=f"{PRIMARY_BUDGET_PCT:g}%", split="43-49",
        seeds=seeds, note="mean paired reduction in normalized capture gap; positive favours BA-DAST")
    facts["badast_vs_naive_gap_reduction"] = fact(
        (pc["badast_vs_naive"]["stats"] or {}).get("mean"),
        "aggregates.json:primary_comparison", budget=f"{PRIMARY_BUDGET_PCT:g}%", split="43-49", seeds=seeds)

    # Lift over random at the primary budget for the teacher (gcn) and best arm.
    gcn_lift = agg[ds]["models"].get("gcn", {}).get("test", {}).get(PRIMARY_KEY, {}).get("lift")
    facts["gcn_lift_at_primary_budget"] = fact(
        (gcn_lift or {}).get("mean"), "aggregates.json", budget=f"{PRIMARY_BUDGET_PCT:g}%", split="43-49")

    # Best adaptation arm by mean test gap at primary budget.
    best_arm, best_gap = None, None
    for arm in agg[ds]["adaptation"]:
        st = agg[ds]["adaptation"][arm].get(PRIMARY_KEY, {}).get("normalized_gap")
        if st and (best_gap is None or st["mean"] < best_gap):
            best_arm, best_gap = arm, st["mean"]
    facts["best_adaptation_arm"] = fact(best_arm, "aggregates.json", normalized_gap=best_gap,
                                        budget=f"{PRIMARY_BUDGET_PCT:g}%", split="43-49")

    facts["test_illicit_support"] = fact(payload["datasets"][ds]["counts"]["test"]["illicit"],
                                         "metrics_final.json:counts", split="43-49")
    return facts


def _recall_window(dataset, seeds, entity, steps):
    vals = []
    for s in seeds:
        npz = load_npz(dataset, int(s))
        if npz is None:
            continue
        tp = fn = 0
        for t in steps:
            sk, yk = f"{entity}__t{t}", f"y__t{t}"
            if sk not in npz.files:
                continue
            y = npz[yk]
            pred = (npz[sk] >= 0.5).astype(int)
            lab = y >= 0
            tp += int(np.sum((pred[lab] == 1) & (y[lab] == 1)))
            fn += int(np.sum((pred[lab] == 0) & (y[lab] == 1)))
        if tp + fn > 0:
            vals.append(tp / (tp + fn))
    return float(np.mean(vals)) if vals else None


# --------------------------------------------------------------------------
# LaTeX tables
# --------------------------------------------------------------------------
def _fmt(stat, nd=3):
    if stat is None:
        return "--"
    return f"{stat['mean']:.{nd}f} $\\pm$ {stat['std']:.{nd}f}"


def _write_table(name, header, rows, caption):
    TABLES.mkdir(parents=True, exist_ok=True)
    ncol = len(header)
    lines = ["\\begin{tabular}{l" + "r" * (ncol - 1) + "}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        lines.append(" & ".join(str(c) for c in r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")
    # CSV sibling
    import csv
    with (TABLES / f"{name}.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    (TABLES / f"{name}.caption.txt").write_text(caption.strip() + "\n")


def build_tables(agg, payload):
    ds = "elliptic"
    # main results: per model, test normalized gap @primary, recall@primary, test F1, lift@primary
    rows = []
    for name in _entities(payload["datasets"][ds], "models"):
        m = agg[ds]["models"][name]["test"]
        rows.append([
            _display(name),
            _fmt(m[PRIMARY_KEY]["normalized_gap"]),
            _fmt(m[PRIMARY_KEY]["recall_at_b"]),
            _fmt(agg[ds]["models"][name]["test"]["f1"]["f1"]),
            _fmt(m[PRIMARY_KEY]["lift"], nd=1),
        ])
    _write_table("main_results",
                 ["Model", "Norm.\\ gap $\\downarrow$", f"Recall@{PRIMARY_KEY}\\%",
                  "Test F1", "Excess caught $\\uparrow$"],
                 rows,
                 f"Test-window (43-49) capture metrics at the primary budget ({PRIMARY_KEY}% of the "
                 "population), mean $\\pm$ std over 3 seeds. Lower normalized capture gap is better.")

    # ablation table: arms, test gap@primary, diff vs control
    control = agg[ds]["adaptation"].get("control", {}).get(PRIMARY_KEY, {}).get("normalized_gap")
    rows = []
    for arm in _entities(payload["datasets"][ds], "adaptation"):
        g = agg[ds]["adaptation"][arm].get(PRIMARY_KEY, {}).get("normalized_gap")
        diff = "--"
        if g and control:
            diff = f"{control['mean'] - g['mean']:+.3f}"
        rows.append([_display(arm), _fmt(g), _fmt(agg[ds]["adaptation"][arm].get(PRIMARY_KEY, {}).get("recall_at_b")), diff])
    _write_table("ablation",
                 ["Arm", "Norm.\\ gap $\\downarrow$", f"Recall@{PRIMARY_KEY}\\%", "$\\Delta$ vs control"],
                 rows,
                 "Adaptation arms on the test window at the primary budget, mean $\\pm$ std over 3 seeds. "
                 "$\\Delta$ vs control is the reduction in normalized capture gap (positive is better).")

    # calibration table: teacher gcn per-seed temperature + mean test ECE raw/cal
    rows = []
    for name in ("gcn", "skip_gcn", "random_forest"):
        ece_raw, ece_cal = _mean_ece(payload, ds, name)
        temp = agg[ds]["calibration"].get(name, {}).get("temperature")
        rows.append([_display(name), _fmt(temp, nd=2),
                     f"{ece_raw:.3f}" if ece_raw is not None else "--",
                     f"{ece_cal:.3f}" if ece_cal is not None else "--"])
    _write_table("calibration",
                 ["Model", "Temperature", "ECE raw", "ECE temp-scaled"],
                 rows,
                 "Calibration on the test window: temperature fit on validation only, expected calibration "
                 "error before and after scaling, mean over steps and seeds.")

    # Elliptic++ robustness table if present
    if "elliptic_pp" in agg:
        rows = []
        for name in _entities(payload["datasets"]["elliptic_pp"], "models"):
            m = agg["elliptic_pp"]["models"][name]["test"]
            rows.append([name.replace("_", "\\_"), _fmt(m[PRIMARY_KEY]["normalized_gap"]),
                         _fmt(agg["elliptic_pp"]["models"][name]["test"]["f1"]["f1"])])
        _write_table("elliptic_pp_robustness",
                     ["Model", "Norm.\\ gap $\\downarrow$", "Test F1"], rows,
                     "Elliptic++ augmented-feature robustness: same transactions, richer features. "
                     "Test-window capture gap at the primary budget, mean $\\pm$ std over 3 seeds.")


def _mean_ece(payload, ds, name):
    raws, cals = [], []
    for s in payload["datasets"][ds]["seeds"]:
        cal = payload["datasets"][ds]["seeds"][s].get("calibration", {}).get(name)
        if not cal:
            continue
        for t, rec in cal["per_step"].items():
            if int(t) in TEST_STEPS:
                if rec.get("ece_raw") is not None:
                    raws.append(rec["ece_raw"])
                if rec.get("ece_cal") is not None:
                    cals.append(rec["ece_cal"])
    return (float(np.mean(raws)) if raws else None, float(np.mean(cals)) if cals else None)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def build_figures(payload, agg):
    from src.data import prepare
    from src.plot_results import (plot_calibration, plot_cumulative_gap, plot_feature_shift,
                                   plot_gap_vs_budget, plot_illicit_f1, plot_lift,
                                   plot_projection, plot_random_split_optimism)
    from src.shift import per_feature_mean_shift

    ds = "elliptic"
    d = payload["datasets"][ds]
    seeds = list(d["seeds"].keys())
    made = []

    # 1. Headline cumulative gap (control/naive/badast)
    gap_by_arm = {}
    for arm in ("control", "naive", "badast"):
        c = per_step_cumgap(ds, seeds, f"adapt_{arm}", list(TEST_STEPS), PRIMARY_BUDGET_PCT)
        if c:
            gap_by_arm[arm] = c
    if gap_by_arm:
        plot_cumulative_gap(gap_by_arm, FIGURES / "headline_cumulative_gap",
                            caption="Cumulative clairvoyant-oracle capture gap over the test window at the "
                                    f"primary budget ({PRIMARY_KEY}%), mean +/- std over 3 seeds. Lower is better.")
        made.append("headline_cumulative_gap")

    # 2. Gap vs budget (models)
    gbb = {}
    for name in ("gcn", "skip_gcn", "random_forest", "mlp", "evolvegcn_o", "rolling"):
        if name not in agg[ds]["models"]:
            continue
        budgets, gaps, std = [], [], []
        for b in BUDGET_GRID_PCT:
            st = agg[ds]["models"][name]["test"].get(f"{b:g}", {}).get("normalized_gap")
            if st:
                budgets.append(b); gaps.append(st["mean"]); std.append(st["std"])
        if budgets:
            gbb[_display(name)] = {"budgets": budgets, "gaps": gaps, "std": std}
    if gbb:
        plot_gap_vs_budget(gbb, FIGURES / "gap_vs_budget",
                           caption="Normalized capture gap vs analyst budget on the test window, "
                                   "mean +/- std over 3 seeds.")
        made.append("gap_vs_budget")

    # 3. Lift vs budget
    lbb = {}
    for name in ("logistic_regression", "random_forest", "gcn", "skip_gcn", "evolvegcn_o"):
        if name not in agg[ds]["models"]:
            continue
        budgets, lift = [], []
        for b in BUDGET_GRID_PCT:
            st = agg[ds]["models"][name]["test"].get(f"{b:g}", {}).get("lift")
            if st:
                budgets.append(b); lift.append(st["mean"])
        if budgets:
            lbb[_display(name)] = {"budgets": budgets, "lift": lift}
    if lbb:
        plot_lift(lbb, FIGURES / "lift_vs_budget",
                  caption="Illicit nodes caught above the hypergeometric random baseline, test window.")
        made.append("lift_vs_budget")

    # 4. Per-timestep F1
    per_ts = {}
    for name, label in [("random_forest", "Random forest"), ("gcn", "GCN"),
                        ("skip_gcn", "Skip-GCN"), ("evolvegcn_o", "EvolveGCN-O")]:
        if name in agg[ds]["models"]:
            per_ts[label] = per_step_f1(ds, seeds, name, list(POOLED_STEPS))
    if per_ts:
        plot_illicit_f1(per_ts, FIGURES / "per_timestep_f1",
                        caption="Illicit F1 per time step through the shutdown (seed mean).")
        made.append("per_timestep_f1")

    # 5. Random-split optimism (seed 0 diagnostics)
    diag0 = d["seeds"][seeds[0]].get("diagnostics", {})
    if "random_split_optimism" in diag0:
        plot_random_split_optimism(diag0["random_split_optimism"], FIGURES / "random_split_optimism",
                                   caption="Pooled illicit F1 under a random split vs the temporal split. "
                                           "Random splits inflate performance; the GCN bar is edge-masked.")
        made.append("random_split_optimism")

    # 6. Calibration (gcn per-step ECE raw/cal, seed-mean over test)
    ece = _ece_series(payload, ds, "gcn")
    if ece["steps"]:
        plot_calibration(ece, FIGURES / "calibration_gcn",
                         caption="Per-step expected calibration error for the GCN, before and after "
                                 "validation-fit temperature scaling.")
        made.append("calibration_gcn")

    # 7. Feature shift (train illicit vs test illicit, full per-feature curve)
    prep = prepare()
    snaps = prep["snapshots"]
    tr = np.concatenate([s["x_scaled"][s["y"] == 1] for s in snaps if int(s["t"]) in TRAIN_STEPS])
    te = np.concatenate([s["x_scaled"][s["y"] == 1] for s in snaps if int(s["t"]) in TEST_STEPS])
    shift = per_feature_mean_shift(tr, te)
    plot_feature_shift(shift.tolist(), FIGURES / "feature_shift",
                       caption="Standardized per-feature mean shift, train illicit vs test illicit.")
    made.append("feature_shift")

    # 8. Representation projection (seed 0 diagnostics coords)
    rep = diag0.get("representation", {})
    coords = rep.get("coords")
    if coords and "pca_before" in coords:
        plot_projection(coords, "pca_before", "pca_after", FIGURES / "representation_pca",
                        caption="PCA of test-window embeddings before/after BA-DAST (illustration only).")
        made.append("representation_pca")
        if "tsne_before" in coords:
            plot_projection(coords, "tsne_before", "tsne_after", FIGURES / "representation_tsne",
                            caption="t-SNE of test-window embeddings before/after BA-DAST (illustration only).")
            made.append("representation_tsne")

    return made


def _ece_series(payload, ds, name):
    steps, raw, cal = [], [], []
    seeds = list(payload["datasets"][ds]["seeds"].keys())
    for t in POOLED_STEPS:
        rr, cc = [], []
        for s in seeds:
            rec = payload["datasets"][ds]["seeds"][s].get("calibration", {}).get(name, {}).get("per_step", {}).get(str(t))
            if rec:
                if rec.get("ece_raw") is not None:
                    rr.append(rec["ece_raw"])
                if rec.get("ece_cal") is not None:
                    cc.append(rec["ece_cal"])
        if rr:
            steps.append(t); raw.append(float(np.mean(rr))); cal.append(float(np.mean(cc)) if cc else None)
    return {"steps": steps, "raw": raw, "cal": cal}


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------
def build_manifest(payload, figures_made, facts):
    commit = payload.get("git_commit")
    tables = sorted(p.stem for p in TABLES.glob("*.tex")) if TABLES.exists() else []
    manifest = {
        "git_commit": commit,
        "protocol": payload.get("protocol"),
        "primary_comparison": payload.get("primary_comparison"),
        "artifacts": {
            "aggregates": "results/aggregates.json",
            "facts": "results/facts.json",
            "summary_csv": "results/summary.csv",
            "metrics": "results/metrics_final.json",
            "predictions": sorted(str(p.relative_to(RESULTS)) for p in PRED_DIR.glob("*.npz")),
            "tables": {t: {"tex": f"results/tables/{t}.tex", "csv": f"results/tables/{t}.csv"} for t in tables},
            "figures": {f: {"pdf": f"results/figures/{f}.pdf", "png": f"results/figures/{f}.png",
                            "caption": f"results/figures/{f}.txt"} for f in figures_made},
        },
        "headline_claims": {k: {"value": v["value"], "source": v["source"]} for k, v in facts.items()},
        "notes": "Every artifact regenerates from results/metrics_final.json + predictions/*.npz via "
                 "src/make_report_assets.py; no retraining required.",
    }
    (RESULTS / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, default=str))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    payload = load_payload()
    agg = aggregate(payload)
    (RESULTS / "aggregates.json").write_text(json.dumps(agg, indent=2, default=str))

    facts = build_facts(payload, agg)
    (RESULTS / "facts.json").write_text(json.dumps(facts, indent=2, default=str))

    build_tables(agg, payload)
    figures_made = build_figures(payload, agg)
    build_manifest(payload, figures_made, facts)

    (RESULTS / "run_log").mkdir(parents=True, exist_ok=True)
    (RESULTS / "run_log" / "assets.json").write_text(json.dumps({
        "tables": sorted(p.name for p in TABLES.glob("*.tex")),
        "figures": figures_made,
    }, indent=2))

    print("report assets written:", flush=True)
    print("  aggregates.json, facts.json, MANIFEST.json", flush=True)
    print("  tables:", sorted(p.stem for p in TABLES.glob("*.tex")), flush=True)
    print("  figures:", figures_made, flush=True)


if __name__ == "__main__":
    main()
