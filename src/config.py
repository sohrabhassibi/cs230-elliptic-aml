"""Frozen experimental protocol for the Elliptic final-project empirics.

This module is the single source of truth for every design decision that must
be fixed *before* any model touches the test window (steps 43-49). Importing
constants from here, rather than hard-coding them in each script, is what makes
the pre-registration meaningful: there is exactly one place the budget grid,
the primary budget, the temporal splits, the seeds, and the filtration rule are
defined, and that place is version-controlled with the results.

Decision-theoretic framing (see the plan): illicit-transaction triage is a
budgeted detection problem. At each step an analyst can review a fixed fraction
of the population and we score policies by the gap to a clairvoyant oracle. The
quantities live in ``src/regret.py``; the protocol that fences them lives here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------
# Temporal splits (the project's main split)
# --------------------------------------------------------------------------
# Train on steps 1-34, tune on 35-42, report on 43-49. The dark-market shutdown
# boundary the proposal discusses sits at the 42/43 edge, so the test window is
# exactly the post-shift regime. These mirror src/data.py.
TRAIN_STEPS = tuple(range(1, 35))
VAL_STEPS = tuple(range(35, 43))
TEST_STEPS = tuple(range(43, 50))
POOLED_STEPS = tuple(range(35, 50))
ALL_STEPS = tuple(range(1, 50))

# EvolveGCN exact-reproduction split (31/5/13). Used ONLY to validate the
# EvolveGCN-O implementation against the published illicit-F1 band (~0.51-0.58);
# never used for any research claim. Train 1-31, val 32-36, test 37-49.
EVOLVE_REPRO_TRAIN_STEPS = tuple(range(1, 32))
EVOLVE_REPRO_VAL_STEPS = tuple(range(32, 37))
EVOLVE_REPRO_TEST_STEPS = tuple(range(37, 50))

# --------------------------------------------------------------------------
# Budgeted-detection grid
# --------------------------------------------------------------------------
# beta is an analyst review *capacity as a percent of the step population*.
# B_t = ceil((beta / 100) * |V_t|). The grid is swept for the gap-vs-budget
# figure; the single PRIMARY budget is the headline. 5% = "the analyst can
# review one in twenty flagged items", a plausible triage capacity, frozen here
# before steps 43-49 are ever scored.
BUDGET_GRID_PCT = (0.5, 1.0, 2.0, 5.0, 10.0)
PRIMARY_BUDGET_PCT = 5.0

# --------------------------------------------------------------------------
# Seeds and device
# --------------------------------------------------------------------------
# Three seeds for every stochastic model; report mean/std. CPU is the canonical
# number source: MPS/GPU kernels can differ at the last digits and we never want
# a reported number to depend on which device happened to be available.
SEEDS = (0, 1, 2)
CANONICAL_DEVICE = "cpu"

# Weighted cross-entropy weights carried over from the milestone GCN
# (licit 0.3, illicit 0.7), kept so the static GCN reproduces exactly.
CLASS_WEIGHTS = (0.3, 0.7)

# Confidence band-pass window for self-training pseudo-labels (UPL style): keep
# predictions whose max softmax prob falls inside [lo, hi], so selection is not
# purely the most-confident nodes. Fixed a priori; never tuned on any split.
PSEUDO_CONF_LO = 0.70
PSEUDO_CONF_HI = 0.99

# Per-class cap on pseudo-labels added per step, to keep the adaptation from
# being swamped by the majority (licit) class.
PSEUDO_PER_CLASS_CAP = 2000

# Number of labeled anchor nodes replayed from steps 1-34 in every adaptation
# step, to limit catastrophic forgetting.
ANCHOR_REPLAY_SIZE = 2000


@dataclass(frozen=True)
class BudgetSpec:
    """A review capacity expressed as a percent of the step population."""

    pct: float

    def size(self, population: int) -> int:
        """B_t = ceil((pct/100) * population), capped at the population."""
        b = int(np.ceil((self.pct / 100.0) * population))
        return min(b, population)


@dataclass(frozen=True)
class Protocol:
    """The frozen protocol, bundled so a run can serialize exactly what it used."""

    train_steps: tuple = TRAIN_STEPS
    val_steps: tuple = VAL_STEPS
    test_steps: tuple = TEST_STEPS
    pooled_steps: tuple = POOLED_STEPS
    budget_grid_pct: tuple = BUDGET_GRID_PCT
    primary_budget_pct: float = PRIMARY_BUDGET_PCT
    seeds: tuple = SEEDS
    device: str = CANONICAL_DEVICE
    class_weights: tuple = CLASS_WEIGHTS
    pseudo_conf_lo: float = PSEUDO_CONF_LO
    pseudo_conf_hi: float = PSEUDO_CONF_HI
    pseudo_per_class_cap: int = PSEUDO_PER_CLASS_CAP
    anchor_replay_size: int = ANCHOR_REPLAY_SIZE

    def as_dict(self) -> dict:
        return {
            "train_steps": [self.train_steps[0], self.train_steps[-1]],
            "val_steps": [self.val_steps[0], self.val_steps[-1]],
            "test_steps": [self.test_steps[0], self.test_steps[-1]],
            "pooled_steps": [self.pooled_steps[0], self.pooled_steps[-1]],
            "budget_grid_pct": list(self.budget_grid_pct),
            "primary_budget_pct": self.primary_budget_pct,
            "seeds": list(self.seeds),
            "device": self.device,
            "class_weights": list(self.class_weights),
            "pseudo_conf_lo": self.pseudo_conf_lo,
            "pseudo_conf_hi": self.pseudo_conf_hi,
            "pseudo_per_class_cap": self.pseudo_per_class_cap,
            "anchor_replay_size": self.anchor_replay_size,
        }


PROTOCOL = Protocol()


# --------------------------------------------------------------------------
# Prequential filtration guard
# --------------------------------------------------------------------------
def assert_no_future(current_step: int, used_steps) -> None:
    """Fail loudly if any step used to produce a decision at ``current_step``
    comes from the future.

    The filtration is F_t = {X_s, A_s, pseudo-labels_s : s <= t}. Scores at step
    t, every pseudo-label, every CMD statistic, and every calibration
    temperature must depend only on information through t. This guard is called
    wherever the adaptation loop assembles its training material so that a
    leakage bug becomes an exception, not a silently optimistic number.
    """
    future = [int(s) for s in used_steps if int(s) > int(current_step)]
    if future:
        raise ValueError(
            f"future-information leak: producing a decision at step {current_step} "
            f"but used steps {sorted(future)} which are in the future"
        )


# --------------------------------------------------------------------------
# Rolling-origin backtest folds for hyperparameter selection within 1-34
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RollingFold:
    train_steps: tuple
    eval_steps: tuple


def rolling_origin_folds(
    first_eval: int = 25,
    last_eval: int = 34,
    eval_width: int = 2,
    min_train: int = 10,
) -> list[RollingFold]:
    """Expanding-window folds inside the training block for tuning.

    Each fold trains on steps [1, k) and evaluates on [k, k + eval_width).
    Tuning uses these folds; the single confirmatory pass then happens on the
    held-out val steps 35-42; only after both are frozen are steps 43-49 scored.
    Nothing here ever references a step >= 35.
    """
    folds: list[RollingFold] = []
    k = first_eval
    while k + eval_width - 1 <= last_eval:
        train = tuple(range(1, k))
        eval_ = tuple(range(k, k + eval_width))
        if len(train) >= min_train:
            folds.append(RollingFold(train_steps=train, eval_steps=eval_))
        k += eval_width
    return folds


# --------------------------------------------------------------------------
# Pre-registered primary comparison
# --------------------------------------------------------------------------
# The ONE comparison the project is judged on. Everything else (other budgets,
# other models, ablations) is secondary/exploratory and, if formally tested,
# Holm-corrected as a family.
@dataclass(frozen=True)
class PrimaryComparison:
    metric: str = "normalized_capture_gap"
    budget_pct: float = PRIMARY_BUDGET_PCT
    window: tuple = TEST_STEPS
    arms: tuple = ("control", "naive", "badast")
    focus: tuple = ("badast_vs_control", "badast_vs_naive")
    pairing: str = "per_seed_paired_difference"
    description: str = (
        "Budget-aware distribution-aligned self-training (badast) vs no-adaptation "
        "control vs naive-confidence self-training, one teacher, primary budget, "
        "test window 43-49, compared as paired per-seed differences in normalized "
        "capture gap. Lower gap is better."
    )


PRIMARY_COMPARISON = PrimaryComparison()
