"""BA-DAST: budget-aware distribution-aligned self-training, with controls.

The headline method and its matched ablations. The teacher is a static encoder
trained on steps 1-34. Moving step by step through the test window under strict
prequential filtration, at each step t the current model first scores step t
(that prediction is frozen and recorded), then the model is adapted using only
information through t (pseudo-labels on step-t unlabeled nodes plus replayed
labeled anchors from 1-34), producing the model that will first be evaluated at
t+1. No future snapshot ever influences a decision.

Arms (selection rule for which unlabeled nodes become pseudo-labels):

* control            - no adaptation (frozen teacher).
* naive              - all unlabeled nodes above a confidence threshold.
* badast             - band-pass confidence window, then a capacity-matched
                       subset chosen to align its embedding distribution to the
                       current unlabeled target (cluster-proportional matching,
                       minimizing CMD). Budget-aware: the number selected scales
                       with the analyst capacity B.
* random_matched     - random unlabeled subset, same count as badast.
* confidence_matched - top-confidence subset, same count as badast.
* bandpass_no_cmd    - band-pass then top-confidence (no distribution matching).
* cmd_no_bandpass    - distribution matching without the confidence window.
* equal_class        - badast but forcing equal pseudo-label class counts.
* entropy_min        - no pseudo-labels; minimize prediction entropy on the
                       unlabeled target (a self-training-free TTA control).

``frozen`` additionally restricts fine-tuning to the classifier head.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.config import (
    ANCHOR_REPLAY_SIZE,
    CLASS_WEIGHTS,
    PSEUDO_CONF_HI,
    PSEUDO_CONF_LO,
    PSEUDO_PER_CLASS_CAP,
    assert_no_future,
)
from src.models import StaticGraphModel, build_adjacency, build_features, build_labels

NAIVE_THRESHOLD = 0.90
# Pseudo-label budget multiplier: how many pseudo-labels to add relative to the
# analyst review capacity B at the step. Keeps the method "budget-aware".
PSEUDO_BUDGET_MULT = 5.0
N_ADAPT_STEPS = 5
ADAPT_LR = 5e-3
ANCHOR_WEIGHT = 1.0

STRATEGY_ARMS = (
    "control",
    "naive",
    "badast",
    "random_matched",
    "confidence_matched",
    "bandpass_no_cmd",
    "cmd_no_bandpass",
    "equal_class",
    "entropy_min",
)


def clone_model(model):
    return copy.deepcopy(model)


def _class_weight_tensor(device):
    return torch.tensor(list(CLASS_WEIGHTS), dtype=torch.float32, device=device)


# --------------------------------------------------------------------------
# Candidate extraction and selection strategies
# --------------------------------------------------------------------------
def _unlabeled_candidates(model: StaticGraphModel, snap: dict, device: str):
    """Return (indices, pred, maxprob, embeddings) for unlabeled nodes at a step."""
    with torch.no_grad():
        model.eval()
        logits = model.logits(snap, device)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        _, emb = model.forward(
            build_features(snap, model.feature_key, device),
            build_adjacency(snap, device),
            return_embedding=True,
        )
        emb = emb.detach().cpu().numpy()
    y = snap["y"]
    unlabeled = np.flatnonzero(y < 0)
    pred = probs[unlabeled].argmax(axis=1)
    maxprob = probs[unlabeled].max(axis=1)
    return unlabeled, pred, maxprob, emb


def _apply_class_cap(order, pred, cap):
    """Keep at most ``cap`` per predicted class, following ``order``."""
    kept = []
    counts = {}
    for i in order:
        c = int(pred[i])
        if counts.get(c, 0) >= cap:
            continue
        counts[c] = counts.get(c, 0) + 1
        kept.append(i)
    return np.asarray(kept, dtype=np.int64)


def _cluster_proportional(cand_emb, cand_conf, target_emb, n_select, *, n_clusters=8, seed=0):
    """Pick ``n_select`` candidate positions whose cluster histogram matches the
    target distribution; within a cluster, prefer the most confident."""
    m = cand_emb.shape[0]
    if n_select >= m:
        return np.arange(m, dtype=np.int64)
    if n_select <= 0:
        return np.empty(0, dtype=np.int64)

    from sklearn.cluster import KMeans

    rng = np.random.default_rng(seed)
    tgt = target_emb
    if tgt.shape[0] > 3000:
        tgt = tgt[rng.choice(tgt.shape[0], 3000, replace=False)]
    k = int(min(n_clusters, tgt.shape[0], m))
    if k < 1:
        order = np.argsort(-cand_conf)[:n_select]
        return order
    km = KMeans(n_clusters=k, random_state=seed, n_init=3)
    km.fit(tgt)
    target_props = np.bincount(km.labels_, minlength=k) / float(km.labels_.shape[0])
    cand_clusters = km.predict(cand_emb)

    selected = []
    for c in range(k):
        quota = int(round(target_props[c] * n_select))
        members = np.flatnonzero(cand_clusters == c)
        if members.size == 0 or quota <= 0:
            continue
        members = members[np.argsort(-cand_conf[members])]
        selected.extend(members[:quota].tolist())
    selected = list(dict.fromkeys(selected))
    if len(selected) < n_select:
        remaining = [i for i in np.argsort(-cand_conf) if i not in set(selected)]
        selected.extend(remaining[: n_select - len(selected)])
    return np.asarray(selected[:n_select], dtype=np.int64)


def select_pseudo(strategy, model, snap, target_emb, *, n_target, device, seed):
    """Return (node_indices, pseudo_labels, diag) for one adaptation step.

    ``node_indices`` index into the snapshot's node array; ``pseudo_labels`` are
    the argmax predicted classes for those nodes.
    """
    unlabeled, pred, maxprob, emb = _unlabeled_candidates(model, snap, device)
    cand_emb_all = emb[unlabeled]
    diag = {"n_unlabeled": int(unlabeled.shape[0])}
    if unlabeled.shape[0] == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), diag

    lo, hi = PSEUDO_CONF_LO, PSEUDO_CONF_HI
    bandpass = (maxprob >= lo) & (maxprob <= hi)

    if strategy == "naive":
        pos = np.flatnonzero(maxprob >= NAIVE_THRESHOLD)
        order = pos[np.argsort(-maxprob[pos])]
        chosen = _apply_class_cap(order, pred, PSEUDO_PER_CLASS_CAP)
    elif strategy == "confidence_matched":
        order = np.argsort(-maxprob)
        order = _apply_class_cap(order, pred, PSEUDO_PER_CLASS_CAP)
        chosen = order[:n_target]
    elif strategy == "random_matched":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(unlabeled.shape[0])
        perm = _apply_class_cap(perm, pred, PSEUDO_PER_CLASS_CAP)
        chosen = perm[:n_target]
    elif strategy == "bandpass_no_cmd":
        pos = np.flatnonzero(bandpass)
        order = pos[np.argsort(-maxprob[pos])]
        order = _apply_class_cap(order, pred, PSEUDO_PER_CLASS_CAP)
        chosen = order[:n_target]
    elif strategy == "cmd_no_bandpass":
        pos = np.arange(unlabeled.shape[0])
        sel_local = _cluster_proportional(cand_emb_all[pos], maxprob[pos], target_emb, n_target, seed=seed)
        chosen = _apply_class_cap(pos[sel_local], pred, PSEUDO_PER_CLASS_CAP)
    elif strategy in ("badast", "equal_class"):
        pos = np.flatnonzero(bandpass)
        if pos.size == 0:
            chosen = np.empty(0, dtype=np.int64)
        elif strategy == "equal_class":
            # Match the target distribution within each predicted class, then
            # balance the two classes to an equal count.
            chosen_parts = []
            per_class = max(n_target // 2, 1)
            for c in (0, 1):
                cls_pos = pos[pred[pos] == c]
                if cls_pos.size == 0:
                    continue
                sel_local = _cluster_proportional(
                    cand_emb_all[cls_pos], maxprob[cls_pos], target_emb, per_class, seed=seed
                )
                chosen_parts.append(cls_pos[sel_local])
            chosen = np.concatenate(chosen_parts) if chosen_parts else np.empty(0, dtype=np.int64)
        else:
            sel_local = _cluster_proportional(cand_emb_all[pos], maxprob[pos], target_emb, n_target, seed=seed)
            chosen = _apply_class_cap(pos[sel_local], pred, PSEUDO_PER_CLASS_CAP)
    else:
        raise ValueError(f"unknown selection strategy {strategy}")

    node_idx = unlabeled[chosen]
    pseudo = pred[chosen].astype(np.int64)

    # Diagnostics: count, class composition, confidence, and CMD(selected,target).
    from src.shift import cmd

    diag.update(
        {
            "n_selected": int(node_idx.shape[0]),
            "n_pseudo_illicit": int(np.sum(pseudo == 1)),
            "n_pseudo_licit": int(np.sum(pseudo == 0)),
            "mean_confidence": float(np.mean(maxprob[chosen])) if chosen.size else None,
            "cmd_selected_vs_target": (
                cmd(emb[node_idx], target_emb) if node_idx.shape[0] > 1 else None
            ),
        }
    )
    return node_idx, pseudo, diag


def pseudo_label_quality(model, snap, device) -> dict:
    """Proxy pseudo-label accuracy: apply the band-pass rule to the LABELED
    nodes and report how often argmax matches the truth. A self-training
    sanity check that does not touch the unlabeled set."""
    with torch.no_grad():
        model.eval()
        logits = model.logits(snap, device)
        probs = F.softmax(logits, dim=1).cpu().numpy()
    y = snap["y"]
    labeled = np.flatnonzero(y >= 0)
    if labeled.size == 0:
        return {"n": 0, "accuracy": None}
    pred = probs[labeled].argmax(axis=1)
    maxp = probs[labeled].max(axis=1)
    band = (maxp >= PSEUDO_CONF_LO) & (maxp <= PSEUDO_CONF_HI)
    if band.sum() == 0:
        return {"n": 0, "accuracy": None}
    acc = float(np.mean(pred[band] == y[labeled][band]))
    return {"n": int(band.sum()), "accuracy": acc}


# --------------------------------------------------------------------------
# One adaptation step (fine-tune) and the full prequential loop
# --------------------------------------------------------------------------
def _anchor_snaps(snapshots, train_steps, n: int = 5):
    train = [s for s in snapshots if int(s["t"]) in set(int(x) for x in train_steps)]
    train.sort(key=lambda s: int(s["t"]))
    return train[-n:]


def _adapt_step(model, snap, node_idx, pseudo, anchor_snaps, *, strategy, frozen, device, seed):
    torch.manual_seed(seed)
    # Prequential guard: every step touched is <= current step.
    used = [int(snap["t"])] + [int(a["t"]) for a in anchor_snaps]
    assert_no_future(int(snap["t"]), used)

    if frozen:
        params = [p for n_, p in model.named_parameters() if "lin1" not in n_ and "gru" not in n_]
    else:
        params = list(model.parameters())
    optimizer = torch.optim.Adam(params, lr=ADAPT_LR)
    criterion = nn.CrossEntropyLoss(weight=_class_weight_tensor(device))

    x = build_features(snap, model.feature_key, device)
    a = build_adjacency(snap, device)
    anchor_cache = [
        (build_features(s, model.feature_key, device), build_adjacency(s, device), build_labels(s, device))
        for s in anchor_snaps
    ]
    if node_idx.shape[0] > 0:
        idx_t = torch.from_numpy(node_idx)
        pseudo_t = torch.from_numpy(pseudo).to(device)
    unlabeled_mask = torch.from_numpy((snap["y"] < 0).astype(np.bool_))

    for _ in range(N_ADAPT_STEPS):
        model.train()
        optimizer.zero_grad()
        logits = model.forward(x, a)
        if strategy == "entropy_min":
            p = F.softmax(logits[unlabeled_mask], dim=1)
            logp = F.log_softmax(logits[unlabeled_mask], dim=1)
            loss_target = -(p * logp).sum(dim=1).mean()
        else:
            if node_idx.shape[0] == 0:
                loss_target = logits.sum() * 0.0
            else:
                loss_target = criterion(logits[idx_t], pseudo_t)
        loss_anchor = logits.sum() * 0.0
        for ax, aa, ay in anchor_cache:
            al = model.forward(ax, aa)
            lab = ay >= 0
            if int(lab.sum()) > 0:
                loss_anchor = loss_anchor + criterion(al[lab], ay[lab])
        loss = loss_target + ANCHOR_WEIGHT * loss_anchor
        loss.backward()
        optimizer.step()
    return model


def run_adaptation(
    teacher,
    snapshots,
    test_steps,
    *,
    strategy="badast",
    frozen=False,
    continual=True,
    train_steps=range(1, 35),
    primary_budget_pct=5.0,
    device="cpu",
    seed=0,
    collect_quality=True,
    return_model=False,
):
    """Prequential adaptation loop. Returns per-step scores and diagnostics.

    ``scores`` maps step -> illicit-probability array (the frozen, pre-adaptation
    prediction for that step), ready for the capture-gap evaluator.
    """
    from src.config import BudgetSpec

    model = clone_model(teacher)
    model.to(device)
    anchors = _anchor_snaps(snapshots, train_steps)
    snap_by_t = {int(s["t"]): s for s in snapshots}
    steps = sorted(int(s) for s in test_steps)

    scores = {}
    diagnostics = {}
    for t in steps:
        snap = snap_by_t[t]
        # (1) frozen prediction for step t with the current model.
        scores[t] = np.asarray(model.illicit_score(snap, device), dtype=np.float64)
        if collect_quality:
            diagnostics.setdefault(str(t), {})["pseudo_quality"] = pseudo_label_quality(model, snap, device)

        if strategy == "control":
            continue

        # (2) adapt on step t -> model used to predict t+1.
        work_model = clone_model(teacher) if (not continual) else model
        work_model.to(device)

        n_unlabeled = int(np.sum(snap["y"] < 0))
        b = BudgetSpec(primary_budget_pct).size(max(n_unlabeled, 1))
        n_target = int(round(PSEUDO_BUDGET_MULT * b))

        if strategy == "entropy_min":
            node_idx = np.empty(0, dtype=np.int64)
            pseudo = np.empty(0, dtype=np.int64)
            sel_diag = {"n_unlabeled": n_unlabeled, "n_selected": 0}
        else:
            target_emb = _unlabeled_candidates(work_model, snap, device)[3][snap["y"] < 0]
            node_idx, pseudo, sel_diag = select_pseudo(
                strategy, work_model, snap, target_emb, n_target=n_target, device=device, seed=seed + t
            )
        diagnostics.setdefault(str(t), {}).update(sel_diag)

        work_model = _adapt_step(
            work_model, snap, node_idx, pseudo, anchors,
            strategy=strategy, frozen=frozen, device=device, seed=seed + t,
        )
        if continual:
            model = work_model
        else:
            # Independent-step: the model that predicts t+1 is teacher adapted on t only.
            model = work_model

    result = {"scores": scores, "diagnostics": diagnostics}
    if return_model:
        result["model"] = model
    return result
