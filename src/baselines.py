"""Tabular and temporal baselines on node features.

Keeps the milestone ``run_logistic_regression`` / ``run_random_forest`` (hard
``.predict``) for backward compatibility, and adds scorer-style wrappers that
return calibrated-ish illicit probabilities for the capture-gap evaluator:

* logistic regression and random forest via ``predict_proba``
* a recency-weighted / last-k "rolling" temporal baseline, to test whether
  EvolveGCN's weight evolution is actually necessary
* a local-feature-only baseline (first 93 transaction-level features, dropping
  the 72 aggregated neighbour features), so "use the graph at decision time" is
  a measured choice rather than an assumption
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.metrics import pool_scores, prf_illicit
from src.models import ScorerModel

# Elliptic's 165 non-time features split into 93 local (transaction-level) and
# 72 aggregated (one-hop neighbour) features. The local-only baseline uses the
# first block.
LOCAL_FEATURE_COUNT = 93


def _collect(snapshots: list[dict], predict) -> dict:
    grouped = {"val": [], "test": [], "pooled_35_49": []}
    by_timestep = {}
    for snap in snapshots:
        step = snap["t"]
        if step < 35:
            continue
        labeled = snap["y"] >= 0
        score = prf_illicit(snap["y"][labeled], predict(snap, labeled))
        by_timestep[str(step)] = score
        grouped["pooled_35_49"].append(score)
        if step <= 42:
            grouped["val"].append(score)
        else:
            grouped["test"].append(score)
    return {
        "val": pool_scores(grouped["val"]),
        "test": pool_scores(grouped["test"]),
        "pooled_35_49": pool_scores(grouped["pooled_35_49"]),
        "by_timestep": by_timestep,
    }


def _train_matrix(snapshots: list[dict], feature_key: str):
    blocks_x = []
    blocks_y = []
    for snap in snapshots:
        if snap["t"] > 34:
            continue
        labeled = snap["y"] >= 0
        blocks_x.append(snap[feature_key][labeled])
        blocks_y.append(snap["y"][labeled])
    return np.concatenate(blocks_x), np.concatenate(blocks_y)


def run_logistic_regression(snapshots: list[dict]) -> dict:
    x_train, y_train = _train_matrix(snapshots, "x_scaled")
    # Default lbfgs stops at 100 iterations on this feature size. Raise the
    # cap so the reported fit is a converged model, and record how many
    # iterations it actually used.
    model = LogisticRegression(max_iter=2000)
    model.fit(x_train, y_train)

    def predict(snap, labeled):
        return model.predict(snap["x_scaled"][labeled])

    result = _collect(snapshots, predict)
    result["n_iter"] = int(np.max(model.n_iter_))
    result["max_iter"] = 2000
    return result


def run_random_forest(snapshots: list[dict]) -> dict:
    x_train, y_train = _train_matrix(snapshots, "x_raw")
    model = RandomForestClassifier(
        n_estimators=50,
        max_features=50,
        n_jobs=-1,
        random_state=0,
    )
    model.fit(x_train, y_train)

    def predict(snap, labeled):
        return model.predict(snap["x_raw"][labeled])

    return _collect(snapshots, predict)


# --------------------------------------------------------------------------
# Scorer-style baselines (probabilities for the capture-gap evaluator)
# --------------------------------------------------------------------------
class SklearnScorer(ScorerModel):
    """Wrap a fitted sklearn classifier as an illicit-probability scorer."""

    def __init__(self, model, feature_key: str, name: str, feature_slice: slice | None = None):
        self.model = model
        self.feature_key = feature_key
        self.name = name
        self.feature_slice = feature_slice
        classes = list(model.classes_)
        self._illicit_col = classes.index(1) if 1 in classes else None

    def _matrix(self, snap: dict) -> np.ndarray:
        x = snap[self.feature_key]
        if self.feature_slice is not None:
            x = x[:, self.feature_slice]
        return x

    def illicit_score(self, snap: dict) -> np.ndarray:
        if self._illicit_col is None:
            # Training block had no illicit class at all; score 0 everywhere.
            return np.zeros(snap[self.feature_key].shape[0], dtype=np.float64)
        proba = self.model.predict_proba(self._matrix(snap))
        return proba[:, self._illicit_col].astype(np.float64)


def _stack(snapshots, steps, feature_key, feature_slice=None, sample_weight_fn=None):
    wanted = set(int(s) for s in steps)
    xs, ys, ws = [], [], []
    for snap in snapshots:
        t = int(snap["t"])
        if t not in wanted:
            continue
        labeled = snap["y"] >= 0
        x = snap[feature_key][labeled]
        if feature_slice is not None:
            x = x[:, feature_slice]
        xs.append(x)
        ys.append(snap["y"][labeled])
        if sample_weight_fn is not None:
            ws.append(np.full(int(labeled.sum()), sample_weight_fn(t), dtype=np.float64))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    w = np.concatenate(ws) if ws else None
    return x, y, w


def fit_logreg(snapshots, train_steps, *, feature_key="x_scaled", feature_slice=None,
               name="logistic_regression", seed=0) -> SklearnScorer:
    x, y, _ = _stack(snapshots, train_steps, feature_key, feature_slice)
    model = LogisticRegression(max_iter=2000, random_state=seed)
    model.fit(x, y)
    return SklearnScorer(model, feature_key, name, feature_slice)


def fit_random_forest(snapshots, train_steps, *, feature_key="x_raw", feature_slice=None,
                      name="random_forest", seed=0) -> SklearnScorer:
    x, y, _ = _stack(snapshots, train_steps, feature_key, feature_slice)
    model = RandomForestClassifier(n_estimators=50, max_features=50, n_jobs=-1, random_state=seed)
    model.fit(x, y)
    return SklearnScorer(model, feature_key, name, feature_slice)


def fit_mlp_scorer(snapshots, train_steps, val_steps, *, seed=0, device="cpu",
                   max_epochs=400, patience=40):
    """Train the no-graph MLP (src/models.MLP) and return it as a scorer."""
    from src.models import MLP, train_static

    model = MLP(in_dim=snapshots[0]["x_scaled"].shape[1])
    info = train_static(
        model, snapshots, train_steps, val_steps,
        max_epochs=max_epochs, patience=patience, seed=seed, device=device,
    )
    return model, info


def fit_local_only(snapshots, train_steps, *, seed=0, name="local_features") -> SklearnScorer:
    """Logistic regression on the 93 local (transaction-level) features only."""
    return fit_logreg(
        snapshots, train_steps, feature_key="x_scaled",
        feature_slice=slice(0, LOCAL_FEATURE_COUNT), name=name, seed=seed,
    )


def fit_rolling(snapshots, train_steps, *, k=5, halflife=None, feature_key="x_scaled",
                name="rolling", seed=0) -> SklearnScorer:
    """Recency-focused temporal baseline.

    If ``halflife`` is set, train on all ``train_steps`` with a recency decay
    weight 0.5 ** ((t_max - t) / halflife). Otherwise restrict training to the
    most recent ``k`` steps. Both test whether a plain recency bias explains any
    gain attributed to EvolveGCN's weight evolution, given Elliptic has no
    cross-time edges or persistent nodes.
    """
    steps_sorted = sorted(int(s) for s in train_steps)
    t_max = steps_sorted[-1]
    if halflife is not None:
        weight_fn = lambda t: 0.5 ** ((t_max - t) / float(halflife))
        x, y, w = _stack(snapshots, steps_sorted, feature_key, sample_weight_fn=weight_fn)
        model = LogisticRegression(max_iter=2000, random_state=seed)
        model.fit(x, y, sample_weight=w)
    else:
        recent = steps_sorted[-k:]
        x, y, _ = _stack(snapshots, recent, feature_key)
        model = LogisticRegression(max_iter=2000, random_state=seed)
        model.fit(x, y)
    return SklearnScorer(model, feature_key, name)
