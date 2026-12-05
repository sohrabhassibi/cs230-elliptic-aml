"""Budgeted-detection / capture-gap evaluator.

This is the evaluation framework the whole project is scored on. Given, per
time step, the true labels and a model's continuous illicit scores, it ranks
nodes, reviews the top B_t at a review capacity beta, and measures the gap to a
clairvoyant oracle that would have reviewed the true illicit first.

Nothing here trains or imports a model: it consumes score arrays, so it runs
identically on any baseline, graph model, or adaptation arm, and it can be unit
tested against a hand-computed oracle on synthetic arrays.

Two estimands (kept strictly separate, per the protocol):

* ``labeled``   - the primary, evaluable benchmark. Population V_t = labeled
                  nodes only (y in {0, 1}); a retrospective ranking benchmark.
* ``operational`` - a sensitivity view. Rank ALL nodes (including the 77%
                  unknown); report known-illicit captured, the share of budget
                  spent on unknown nodes, and the pessimistic known-illicit
                  lower bound. True operational precision is NOT identifiable
                  (unknown labels are missing, likely not at random), so we
                  never impute it.

Definitions at step t, capacity beta percent, population V_t, B_t = ceil((beta/
100)|V_t|) capped at |V_t|:
    caught_t  = true illicit in the reviewed top-B_t set
    oracle_t  = min(B_t, illicit_t)
    gap_t     = oracle_t - caught_t                       (>= 0)
    recall@B  = caught_t / illicit_t     (undefined, skipped, when illicit_t=0)
    prec@B    = caught_t / B_t           (undefined, skipped, when B_t=0)
    random    = hypergeometric expectation B_t * illicit_t / |V_t|, with variance
    lift_t    = caught_t - random_mean_t
Ties in score are broken by ascending node id (a stable sort), so the ranking
is deterministic.
"""

from __future__ import annotations

import math

import numpy as np

from src.config import BUDGET_GRID_PCT, BudgetSpec


# --------------------------------------------------------------------------
# Ranking and hypergeometric helpers
# --------------------------------------------------------------------------
def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the top-k by score, descending, ties broken by ascending index."""
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    k = min(k, scores.shape[0])
    # Stable sort on the negated score keeps original (ascending-index) order
    # among equal scores, which is exactly the "break ties by node id" rule.
    order = np.argsort(-scores, kind="stable")
    return order[:k]


def hypergeometric_moments(n_pop: int, n_illicit: int, budget: int) -> tuple[float, float]:
    """Mean and variance of illicit caught when B of N are drawn uniformly."""
    if n_pop <= 0 or budget <= 0:
        return 0.0, 0.0
    mean = budget * n_illicit / n_pop
    if n_pop > 1:
        var = (
            budget
            * (n_illicit / n_pop)
            * ((n_pop - n_illicit) / n_pop)
            * ((n_pop - budget) / (n_pop - 1))
        )
    else:
        var = 0.0
    return float(mean), float(max(var, 0.0))


# --------------------------------------------------------------------------
# Single-step evaluation
# --------------------------------------------------------------------------
def evaluate_step_labeled(y: np.ndarray, scores: np.ndarray, budget_pct: float) -> dict:
    """Primary estimand: labeled nodes only."""
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=np.float64)
    labeled = y >= 0
    y_lab = y[labeled]
    s_lab = scores[labeled]

    population = int(y_lab.shape[0])
    illicit = int(np.sum(y_lab == 1))
    budget = BudgetSpec(budget_pct).size(population)

    chosen = topk_indices(s_lab, budget)
    caught = int(np.sum(y_lab[chosen] == 1))
    oracle = min(budget, illicit)
    gap = oracle - caught

    rand_mean, rand_var = hypergeometric_moments(population, illicit, budget)
    return {
        "population": population,
        "illicit": illicit,
        "budget": budget,
        "caught": caught,
        "oracle": oracle,
        "gap": gap,
        "recall_at_b": (caught / illicit) if illicit > 0 else None,
        "precision_at_b": (caught / budget) if budget > 0 else None,
        "random_mean": rand_mean,
        "random_std": math.sqrt(rand_var),
        "lift": caught - rand_mean,
    }


def evaluate_step_operational(y: np.ndarray, scores: np.ndarray, budget_pct: float) -> dict:
    """Operational sensitivity: rank all nodes, count only known illicit."""
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=np.float64)

    population = int(y.shape[0])
    known_illicit = int(np.sum(y == 1))
    budget = BudgetSpec(budget_pct).size(population)

    chosen = topk_indices(scores, budget)
    y_chosen = y[chosen]
    known_illicit_caught = int(np.sum(y_chosen == 1))
    licit_caught = int(np.sum(y_chosen == 0))
    unknown_caught = int(np.sum(y_chosen < 0))
    return {
        "population": population,
        "known_illicit": known_illicit,
        "budget": budget,
        # Pessimistic: unknowns in the budget are assumed non-illicit.
        "known_illicit_caught": known_illicit_caught,
        "licit_caught": licit_caught,
        "unknown_caught": unknown_caught,
        "budget_spent_on_unknown_frac": (unknown_caught / budget) if budget > 0 else None,
        "known_illicit_recall": (known_illicit_caught / known_illicit) if known_illicit > 0 else None,
    }


# --------------------------------------------------------------------------
# Series (per step + pooled) and the budget grid
# --------------------------------------------------------------------------
def _normalize_series(per_step) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Accept {t: {'y','score'}} or a list of dicts/tuples; return sorted list."""
    items = []
    if isinstance(per_step, dict):
        for t, v in per_step.items():
            items.append((int(t), np.asarray(v["y"]), np.asarray(v["score"], dtype=np.float64)))
    else:
        for entry in per_step:
            if isinstance(entry, dict):
                items.append((int(entry["t"]), np.asarray(entry["y"]),
                              np.asarray(entry["score"], dtype=np.float64)))
            else:
                t, y, s = entry
                items.append((int(t), np.asarray(y), np.asarray(s, dtype=np.float64)))
    items.sort(key=lambda e: e[0])
    return items


def evaluate_series(per_step, budget_pct: float, estimand: str = "labeled") -> dict:
    """Per-step and pooled capture-gap metrics for one budget over a window."""
    series = _normalize_series(per_step)
    step_fn = evaluate_step_labeled if estimand == "labeled" else evaluate_step_operational

    per_step_out = {}
    steps = []
    cumulative_gap = []
    running_gap = 0

    sum_caught = sum_oracle = sum_illicit = sum_budget = 0
    sum_random_mean = 0.0
    sum_random_var = 0.0
    sum_known_illicit = sum_known_caught = sum_unknown_caught = 0

    for t, y, s in series:
        res = step_fn(y, s, budget_pct)
        per_step_out[str(t)] = res
        steps.append(t)
        if estimand == "labeled":
            running_gap += res["gap"]
            cumulative_gap.append(running_gap)
            sum_caught += res["caught"]
            sum_oracle += res["oracle"]
            sum_illicit += res["illicit"]
            sum_budget += res["budget"]
            sum_random_mean += res["random_mean"]
            sum_random_var += res["random_std"] ** 2
        else:
            sum_budget += res["budget"]
            sum_known_illicit += res["known_illicit"]
            sum_known_caught += res["known_illicit_caught"]
            sum_unknown_caught += res["unknown_caught"]

    if estimand == "labeled":
        pooled = {
            "caught": sum_caught,
            "oracle": sum_oracle,
            "illicit": sum_illicit,
            "budget": sum_budget,
            "cumulative_gap": running_gap,
            "normalized_gap": (running_gap / sum_oracle) if sum_oracle > 0 else 0.0,
            "recall_at_b": (sum_caught / sum_illicit) if sum_illicit > 0 else None,
            "precision_at_b": (sum_caught / sum_budget) if sum_budget > 0 else None,
            "random_mean": sum_random_mean,
            "random_std": math.sqrt(sum_random_var),
            "lift": sum_caught - sum_random_mean,
        }
    else:
        pooled = {
            "budget": sum_budget,
            "known_illicit": sum_known_illicit,
            "known_illicit_caught": sum_known_caught,
            "unknown_caught": sum_unknown_caught,
            "budget_spent_on_unknown_frac": (sum_unknown_caught / sum_budget) if sum_budget > 0 else None,
            "known_illicit_recall": (sum_known_caught / sum_known_illicit) if sum_known_illicit > 0 else None,
        }

    return {
        "estimand": estimand,
        "budget_pct": budget_pct,
        "steps": steps,
        "per_step": per_step_out,
        "pooled": pooled,
        "cumulative_gap": cumulative_gap,
    }


def evaluate_grid(per_step, budget_grid=BUDGET_GRID_PCT, estimand: str = "labeled") -> dict:
    """Evaluate every budget in the grid; keyed by the budget string."""
    return {f"{beta:g}": evaluate_series(per_step, beta, estimand) for beta in budget_grid}


def evaluate_all(per_step, budget_grid=BUDGET_GRID_PCT) -> dict:
    """Both estimands over the whole grid: the standard per-model output."""
    return {
        "labeled": evaluate_grid(per_step, budget_grid, "labeled"),
        "operational": evaluate_grid(per_step, budget_grid, "operational"),
    }


# --------------------------------------------------------------------------
# Bridges between a scorer and the evaluator
# --------------------------------------------------------------------------
def collect_scores(model, snapshots, steps) -> list[dict]:
    """Run ``model.illicit_score`` over the given steps; return per-step records.

    Any scorer works: tabular, static graph, or temporal, since they all expose
    ``illicit_score(snap)``. The returned list feeds every evaluate_* function
    and is also what gets persisted to .npz for retrain-free reproduction.
    """
    wanted = set(int(s) for s in steps)
    out = []
    for snap in snapshots:
        t = int(snap["t"])
        if t not in wanted:
            continue
        out.append({"t": t, "y": np.asarray(snap["y"]), "score": np.asarray(model.illicit_score(snap), dtype=np.float64)})
    return out


def capture_gap_selector(snapshots, val_steps, budget_pct):
    """Return a ``select_fn(model) -> higher-is-better`` for train_static.

    Selection maximizes the negative normalized capture gap on the validation
    window at the given budget, so model selection optimizes the same quantity
    the project reports (capture) rather than a 0.5-threshold F1.
    """
    def select_fn(model):
        per_step = collect_scores(model, snapshots, val_steps)
        res = evaluate_series(per_step, budget_pct, "labeled")
        return -res["pooled"]["normalized_gap"]

    return select_fn
