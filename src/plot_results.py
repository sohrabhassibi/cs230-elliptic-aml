"""Figure generation for the Elliptic final-project empirics.

Plotting functions are pure: they take already-computed arrays/dicts and a path
stem, and save both a vector PDF (for LaTeX) and a PNG (for quick viewing) plus
a sidecar .txt caption. ``src/make_report_assets.py`` computes the inputs from
saved results and calls these, so figures regenerate without retraining.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_figure(fig, stem: Path, caption: str = "", dpi: int = 200) -> None:
    """Save a figure as PDF + PNG and write a sidecar caption."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    if caption:
        stem.with_suffix(".txt").write_text(caption.strip() + "\n")
    plt.close(fig)


# --------------------------------------------------------------------------
# Milestone-compatible per-timestep F1 (kept, generalized to any model list)
# --------------------------------------------------------------------------
def plot_illicit_f1(per_timestep: dict, stem: Path, series=None, caption: str = ""):
    """``per_timestep``: {label: {step(str): f1_float}}."""
    steps = list(range(35, 50))
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    series = series or list(per_timestep.keys())
    for label in series:
        vals = [per_timestep[label].get(str(s)) for s in steps]
        ax.plot(steps, vals, marker="o", markersize=3.2, linewidth=1.3, label=label)
    ax.axvline(42.5, color="0.35", linestyle="--", linewidth=1.0)
    ax.text(42.6, 0.96, "shutdown", color="0.25", fontsize=8, va="top")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Illicit F1")
    ax.set_xlim(34.5, 49.5)
    ax.set_ylim(0.0, 1.02)
    ax.set_xticks(steps)
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=8)
    fig.tight_layout()
    save_figure(fig, stem, caption)


# --------------------------------------------------------------------------
# Headline: cumulative capture gap over the test window
# --------------------------------------------------------------------------
def plot_cumulative_gap(gap_by_arm: dict, stem: Path, caption: str = ""):
    """``gap_by_arm``: {arm: {'steps': [...], 'cumulative': [...], 'std': [...]?}}."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for arm, d in gap_by_arm.items():
        steps = d["steps"]
        cum = d["cumulative"]
        line, = ax.plot(steps, cum, marker="o", markersize=3.2, linewidth=1.4, label=arm)
        if d.get("std") is not None:
            lo = [c - s for c, s in zip(cum, d["std"])]
            hi = [c + s for c, s in zip(cum, d["std"])]
            ax.fill_between(steps, lo, hi, alpha=0.15, color=line.get_color())
    ax.set_xlabel("Time step (test window)")
    ax.set_ylabel("Cumulative capture gap")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_figure(fig, stem, caption)


# --------------------------------------------------------------------------
# Gap vs budget sweep
# --------------------------------------------------------------------------
def plot_gap_vs_budget(gap_by_model: dict, stem: Path, caption: str = ""):
    """``gap_by_model``: {label: {'budgets': [...], 'gaps': [...], 'std': [...]?}}."""
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for label, d in gap_by_model.items():
        ax.plot(d["budgets"], d["gaps"], marker="o", markersize=3.4, linewidth=1.4, label=label)
        if d.get("std") is not None:
            lo = [g - s for g, s in zip(d["gaps"], d["std"])]
            hi = [g + s for g, s in zip(d["gaps"], d["std"])]
            ax.fill_between(d["budgets"], lo, hi, alpha=0.15)
    ax.set_xlabel("Analyst budget (% of population)")
    ax.set_ylabel("Normalized capture gap (test)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    save_figure(fig, stem, caption)


def plot_lift(lift_by_model: dict, stem: Path, caption: str = ""):
    """``lift_by_model``: {label: {'budgets':[...], 'lift':[...], 'std':[...]?}}."""
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for label, d in lift_by_model.items():
        ax.plot(d["budgets"], d["lift"], marker="s", markersize=3.4, linewidth=1.4, label=label)
    ax.axhline(0.0, color="0.4", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Analyst budget (% of population)")
    ax.set_ylabel("Illicit caught above random (test)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    save_figure(fig, stem, caption)


# --------------------------------------------------------------------------
# Random-split optimism bar chart
# --------------------------------------------------------------------------
def plot_random_split_optimism(optimism: dict, stem: Path, caption: str = ""):
    import numpy as np

    models, rand, temp = [], [], []
    for name, d in optimism.items():
        rf = d.get("random_f1")
        tf = d.get("temporal_f1")
        if rf is None and "edge_masked_random_f1" in d:
            rf = d["edge_masked_random_f1"]
            tf = d.get("temporal_f1", 0.0) or 0.0
        if rf is None:
            continue
        models.append(name)
        rand.append(rf)
        temp.append(tf if tf is not None else 0.0)
    x = np.arange(len(models))
    w = 0.38
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.bar(x - w / 2, rand, w, label="random split")
    ax.bar(x + w / 2, temp, w, label="temporal split")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("Pooled illicit F1")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_figure(fig, stem, caption)


# --------------------------------------------------------------------------
# Calibration reliability (per-step ECE before/after temperature scaling)
# --------------------------------------------------------------------------
def plot_calibration(ece_series: dict, stem: Path, caption: str = ""):
    """``ece_series``: {'steps':[...], 'raw':[...], 'cal':[...]}."""
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.plot(ece_series["steps"], ece_series["raw"], marker="o", markersize=3.2, label="raw ECE")
    ax.plot(ece_series["steps"], ece_series["cal"], marker="o", markersize=3.2, label="temp-scaled ECE")
    ax.axvline(42.5, color="0.35", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Expected calibration error")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save_figure(fig, stem, caption)


# --------------------------------------------------------------------------
# Feature-distribution shift
# --------------------------------------------------------------------------
def plot_feature_shift(shift_values, stem: Path, caption: str = ""):
    """``shift_values``: sorted list of per-feature standardized mean shifts."""
    import numpy as np

    vals = np.sort(np.asarray(shift_values))[::-1]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.plot(np.arange(1, len(vals) + 1), vals, linewidth=1.5)
    ax.set_xlabel("Feature rank")
    ax.set_ylabel("Standardized mean shift (train vs test)")
    fig.tight_layout()
    save_figure(fig, stem, caption)


# --------------------------------------------------------------------------
# Representation projection (illustration only)
# --------------------------------------------------------------------------
def plot_projection(coords: dict, key_before: str, key_after: str, stem: Path, caption: str = ""):
    import numpy as np

    labels = np.asarray(coords["labels"])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for ax, key, title in [(axes[0], key_before, "before BA-DAST"), (axes[1], key_after, "after BA-DAST")]:
        pts = np.asarray(coords[key])
        for cls, color, name in [(0, "0.6", "licit"), (1, "crimson", "illicit")]:
            m = labels == cls
            ax.scatter(pts[m, 0], pts[m, 1], s=5, c=color, label=name, alpha=0.6, linewidths=0)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[1].legend(frameon=False, fontsize=8, markerscale=2)
    fig.suptitle("Test-window embeddings (illustration; not a decision boundary)", fontsize=9)
    fig.tight_layout()
    save_figure(fig, stem, caption)
