"""Diagnostics: random-split optimism, feature shift, and representation geometry.

Three analyses the report leans on:

1. ``random_split_optimism`` - how much illicit performance is inflated by
   evaluating on a random node split instead of the temporal split. For the
   tabular/MLP models this is plain evaluation optimism. For the GCN a naive
   random split is literal leakage (message passing mixes train and test node
   features within a snapshot), so the random split here is edge-masked: edges
   crossing the random partition are dropped. A transductive (unmasked) number
   is reported separately, clearly labeled, as a footnote.

2. ``feature_shift_report`` - per-feature standardized mean shift and CMD/MMD
   between the pre- and post-shutdown regimes, separately for illicit and licit
   nodes: descriptive evidence that the regime moved, not a causal claim.

3. ``representation_report`` - quantitative separability of the learned
   embeddings (linear-probe AUC, kNN label purity, class-conditional CMD/MMD,
   score distributions) before vs after BA-DAST, plus 2D PCA/t-SNE coordinates
   saved purely for illustration (never used as evidence of a decision boundary).
"""

from __future__ import annotations

import numpy as np

from src.config import TEST_STEPS, TRAIN_STEPS, VAL_STEPS
from src.metrics import pool_scores, prf_illicit
from src.regret import evaluate_series
from src.shift import cmd, mmd_rbf, per_feature_mean_shift


# --------------------------------------------------------------------------
# 1. Random-split optimism
# --------------------------------------------------------------------------
def _pool_labeled(snapshots, steps, feature_key):
    wanted = set(int(s) for s in steps)
    xs, ys = [], []
    for snap in snapshots:
        if int(snap["t"]) not in wanted:
            continue
        labeled = snap["y"] >= 0
        xs.append(snap[feature_key][labeled])
        ys.append(snap["y"][labeled])
    return np.concatenate(xs), np.concatenate(ys)


def _pool_capture_gap(y, scores, budget_pct=5.0):
    """Treat a pooled set as one 'step' and report capture-gap metrics."""
    res = evaluate_series([{"t": 0, "y": y, "score": scores}], budget_pct, "labeled")
    return res["pooled"]


def _sklearn_scores(model, x):
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(x.shape[0])
    return model.predict_proba(x)[:, classes.index(1)]


def random_split_optimism(snapshots, *, seed=0, budget_pct=5.0):
    """Compare random-split vs temporal-split illicit metrics for each model."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    report = {}

    # --- tabular / MLP: pooled random split over all labeled nodes ---------
    for name, feature_key, make in [
        ("logistic_regression", "x_scaled", lambda: LogisticRegression(max_iter=2000, random_state=seed)),
        ("random_forest", "x_raw", lambda: RandomForestClassifier(
            n_estimators=50, max_features=50, n_jobs=-1, random_state=seed)),
    ]:
        x_all, y_all = _pool_labeled(snapshots, range(1, 50), feature_key)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(x_all.shape[0])
        cut = int(0.7 * perm.shape[0])
        tr, te = perm[:cut], perm[cut:]
        model = make()
        model.fit(x_all[tr], y_all[tr])
        rand_scores = _sklearn_scores(model, x_all[te])
        rand_pred = (rand_scores >= 0.5).astype(int)
        rand_f1 = prf_illicit(y_all[te], rand_pred)["f1"]
        rand_gap = _pool_capture_gap(y_all[te], rand_scores, budget_pct)

        # temporal: train 1-34, test 43-49
        x_tr, y_tr = _pool_labeled(snapshots, TRAIN_STEPS, feature_key)
        x_te, y_te = _pool_labeled(snapshots, TEST_STEPS, feature_key)
        tmodel = make()
        tmodel.fit(x_tr, y_tr)
        temp_scores = _sklearn_scores(tmodel, x_te)
        temp_pred = (temp_scores >= 0.5).astype(int)
        temp_f1 = prf_illicit(y_te, temp_pred)["f1"]
        temp_gap = _pool_capture_gap(y_te, temp_scores, budget_pct)

        report[name] = {
            "random_f1": rand_f1,
            "temporal_f1": temp_f1,
            "optimism_f1": rand_f1 - temp_f1,
            "random_normalized_gap": rand_gap["normalized_gap"],
            "temporal_normalized_gap": temp_gap["normalized_gap"],
            "random_lift": rand_gap["lift"],
            "temporal_lift": temp_gap["lift"],
        }

    # --- MLP (no graph) via the shared trainer -----------------------------
    report["mlp"] = _mlp_random_vs_temporal(snapshots, seed=seed, budget_pct=budget_pct)

    # --- GCN: edge-masked random split + transductive footnote -------------
    report["gcn_edge_masked"] = _gcn_random_vs_temporal(snapshots, seed=seed, budget_pct=budget_pct)

    return report


def _mlp_random_vs_temporal(snapshots, *, seed, budget_pct):
    from src.models import MLP, train_static

    # temporal
    model = MLP(in_dim=snapshots[0]["x_scaled"].shape[1])
    train_static(model, snapshots, TRAIN_STEPS, VAL_STEPS, max_epochs=150, patience=20, seed=seed)
    x_te, y_te = _pool_labeled(snapshots, TEST_STEPS, "x_scaled")
    import torch

    with torch.no_grad():
        logits = model.lin2(torch.relu(model.lin1(torch.from_numpy(x_te))))
        temp_scores = torch.softmax(logits, dim=1)[:, 1].numpy()
    temp_f1 = prf_illicit(y_te, (temp_scores >= 0.5).astype(int))["f1"]
    temp_gap = _pool_capture_gap(y_te, temp_scores, budget_pct)

    # random split pooled (train an MLP directly on a random labeled split)
    x_all, y_all = _pool_labeled(snapshots, range(1, 50), "x_scaled")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(x_all.shape[0])
    cut = int(0.7 * perm.shape[0])
    tr, te = perm[:cut], perm[cut:]
    rand_scores, rand_f1 = _train_plain_mlp(x_all[tr], y_all[tr], x_all[te], y_all[te], seed)
    rand_gap = _pool_capture_gap(y_all[te], rand_scores, budget_pct)
    return {
        "random_f1": rand_f1,
        "temporal_f1": temp_f1,
        "optimism_f1": rand_f1 - temp_f1,
        "random_normalized_gap": rand_gap["normalized_gap"],
        "temporal_normalized_gap": temp_gap["normalized_gap"],
    }


def _train_plain_mlp(x_tr, y_tr, x_te, y_te, seed, epochs=150):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x_tr.shape[1], 100), nn.ReLU(), nn.Linear(100, 2))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss(weight=torch.tensor([0.3, 0.7]))
    xt = torch.from_numpy(np.ascontiguousarray(x_tr).astype(np.float32))
    yt = torch.from_numpy(np.ascontiguousarray(y_tr).astype(np.int64))
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        loss = crit(net(xt), yt)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        logits = net(torch.from_numpy(np.ascontiguousarray(x_te).astype(np.float32)))
        scores = torch.softmax(logits, dim=1)[:, 1].numpy()
    f1 = prf_illicit(y_te, (scores >= 0.5).astype(int))["f1"]
    return scores, f1


def _gcn_random_vs_temporal(snapshots, *, seed, budget_pct):
    """Edge-masked random split for the GCN, plus a transductive footnote."""
    import torch
    from torch import nn

    from src.models import GCN, build_adjacency, build_features, masked_adjacency

    rng = np.random.default_rng(seed)

    # Assign every node in every snapshot to a random partition and build the
    # masked adjacency once (edges crossing the partition dropped).
    masks = {}
    for snap in snapshots:
        n = snap["x_scaled"].shape[0]
        is_train = rng.random(n) < 0.7
        masks[int(snap["t"])] = is_train

    def train_gcn_masked(transductive: bool):
        torch.manual_seed(seed)
        model = GCN(in_dim=snapshots[0]["x_scaled"].shape[1])
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss(weight=torch.tensor([0.3, 0.7]))
        built = {}
        for snap in snapshots:
            t = int(snap["t"])
            x = build_features(snap, "x_scaled")
            a = build_adjacency(snap) if transductive else masked_adjacency(snap, masks[t])
            y = torch.from_numpy(np.ascontiguousarray(snap["y"]).astype(np.int64))
            built[t] = (x, a, y, torch.from_numpy(masks[t]))
        for _ in range(150):
            model.train()
            for snap in snapshots:
                t = int(snap["t"])
                x, a, y, m = built[t]
                sel = (y >= 0) & m
                if int(sel.sum()) == 0:
                    continue
                opt.zero_grad()
                logits = model(x, a)
                loss = crit(logits[sel], y[sel])
                loss.backward()
                opt.step()
        # evaluate on held-out (test-partition) labeled nodes, pooled
        model.eval()
        all_scores, all_y = [], []
        with torch.no_grad():
            for snap in snapshots:
                t = int(snap["t"])
                x, a, y, m = built[t]
                sel = (y >= 0) & (~m)
                if int(sel.sum()) == 0:
                    continue
                logits = model(x, a)
                s = torch.softmax(logits, dim=1)[:, 1].numpy()[sel.numpy()]
                all_scores.append(s)
                all_y.append(y.numpy()[sel.numpy()])
        scores = np.concatenate(all_scores)
        yy = np.concatenate(all_y)
        f1 = prf_illicit(yy, (scores >= 0.5).astype(int))["f1"]
        gap = _pool_capture_gap(yy, scores, budget_pct)
        return f1, gap["normalized_gap"]

    masked_f1, masked_gap = train_gcn_masked(transductive=False)
    trans_f1, trans_gap = train_gcn_masked(transductive=True)
    return {
        "edge_masked_random_f1": masked_f1,
        "edge_masked_random_normalized_gap": masked_gap,
        "transductive_random_f1_footnote": trans_f1,
        "transductive_random_normalized_gap_footnote": trans_gap,
        "note": "temporal-split GCN numbers come from the main run; compare against those.",
    }


# --------------------------------------------------------------------------
# 2. Feature-distribution shift
# --------------------------------------------------------------------------
def feature_shift_report(snapshots, *, top_k=15):
    def feats(steps, label):
        wanted = set(int(s) for s in steps)
        xs = []
        for snap in snapshots:
            if int(snap["t"]) not in wanted:
                continue
            xs.append(snap["x_scaled"][snap["y"] == label])
        return np.concatenate(xs) if xs else np.empty((0, snapshots[0]["x_scaled"].shape[1]))

    report = {}
    train_illicit = feats(TRAIN_STEPS, 1)
    train_licit = feats(TRAIN_STEPS, 0)
    for cls, name, train_block in [(1, "illicit", train_illicit), (0, "licit", train_licit)]:
        pre = feats(VAL_STEPS, cls)
        post = feats(TEST_STEPS, cls)
        shift = per_feature_mean_shift(train_block, post) if post.shape[0] else np.array([])
        top = np.argsort(-shift)[:top_k].tolist() if shift.size else []
        report[name] = {
            "n_pre": int(pre.shape[0]),
            "n_post": int(post.shape[0]),
            "cmd_pre_vs_post": cmd(pre, post) if pre.shape[0] and post.shape[0] else None,
            "mmd_pre_vs_post": mmd_rbf(pre, post) if pre.shape[0] and post.shape[0] else None,
            "top_shifted_features": top,
            "top_shift_values": shift[top].tolist() if shift.size else [],
            "mean_abs_shift_train_vs_post": float(np.mean(shift)) if shift.size else None,
        }
    return report


# --------------------------------------------------------------------------
# 3. Representation geometry (before vs after adaptation)
# --------------------------------------------------------------------------
def _embed_window(model, snapshots, steps, device="cpu"):
    wanted = set(int(s) for s in steps)
    embs, ys = [], []
    for snap in snapshots:
        if int(snap["t"]) not in wanted:
            continue
        embs.append(model.embed(snap, device))
        ys.append(snap["y"])
    return np.concatenate(embs), np.concatenate(ys)


def _linear_probe_auc(emb_fit, y_fit, emb_eval, y_eval, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    mfit = y_fit >= 0
    meval = y_eval >= 0
    if len(np.unique(y_fit[mfit])) < 2 or len(np.unique(y_eval[meval])) < 2:
        return None
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(emb_fit[mfit], y_fit[mfit])
    scores = clf.predict_proba(emb_eval[meval])[:, list(clf.classes_).index(1)]
    return float(roc_auc_score(y_eval[meval], scores))


def _knn_purity(emb, y, k=10):
    from sklearn.neighbors import NearestNeighbors

    m = y >= 0
    e = emb[m]
    yy = y[m]
    illicit = np.flatnonzero(yy == 1)
    if illicit.size == 0 or e.shape[0] <= k:
        return None
    nn = NearestNeighbors(n_neighbors=k + 1).fit(e)
    _, idx = nn.kneighbors(e[illicit])
    idx = idx[:, 1:]  # drop self
    return float(np.mean(yy[idx] == 1))


def representation_report(teacher, adapted_model, snapshots, *, device="cpu", seed=0, make_coords=True):
    out = {}
    for label, model in [("before", teacher), ("after", adapted_model)]:
        emb_val, y_val = _embed_window(model, snapshots, VAL_STEPS, device)
        emb_te, y_te = _embed_window(model, snapshots, TEST_STEPS, device)
        mte = y_te >= 0
        illicit_e = emb_te[mte][y_te[mte] == 1]
        licit_e = emb_te[mte][y_te[mte] == 0]
        out[label] = {
            "linear_probe_auc": _linear_probe_auc(emb_val, y_val, emb_te, y_te, seed),
            "knn_purity": _knn_purity(emb_te, y_te),
            "class_conditional_cmd": (cmd(illicit_e, licit_e) if illicit_e.shape[0] > 1 and licit_e.shape[0] > 1 else None),
            "class_conditional_mmd": (mmd_rbf(illicit_e, licit_e) if illicit_e.shape[0] > 1 and licit_e.shape[0] > 1 else None),
        }
    if make_coords:
        out["coords"] = _projection_coords(teacher, adapted_model, snapshots, device, seed)
    return out


def _projection_coords(teacher, adapted_model, snapshots, device, seed, max_points=1500):
    """2D PCA (and t-SNE) coordinates for illustration only."""
    from sklearn.decomposition import PCA

    emb_te, y_te = _embed_window(teacher, snapshots, TEST_STEPS, device)
    emb_te_after, _ = _embed_window(adapted_model, snapshots, TEST_STEPS, device)
    m = y_te >= 0
    emb_te, emb_te_after, y = emb_te[m], emb_te_after[m], y_te[m]
    rng = np.random.default_rng(seed)
    if emb_te.shape[0] > max_points:
        keep = rng.choice(emb_te.shape[0], max_points, replace=False)
        emb_te, emb_te_after, y = emb_te[keep], emb_te_after[keep], y[keep]
    coords = {"labels": y.tolist()}
    coords["pca_before"] = PCA(n_components=2, random_state=seed).fit_transform(emb_te).tolist()
    coords["pca_after"] = PCA(n_components=2, random_state=seed).fit_transform(emb_te_after).tolist()
    try:
        from sklearn.manifold import TSNE

        coords["tsne_before"] = TSNE(n_components=2, random_state=seed, init="pca").fit_transform(emb_te).tolist()
        coords["tsne_after"] = TSNE(n_components=2, random_state=seed, init="pca").fit_transform(emb_te_after).tolist()
    except Exception as exc:  # t-SNE is illustration-only; never fatal
        coords["tsne_error"] = str(exc)
    return coords
