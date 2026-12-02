"""Shared validation objective, operating thresholds, and paired uncertainty."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def choose_threshold(y, probabilities):
    """Maximize mean F1 across the SAME three validation conditions for all models.

    Candidate grid .01--.99 in .01 steps; ties prefer nearest .5, then larger.
    probabilities has shape (conditions, messages).
    """
    thresholds = np.arange(1, 100) / 100
    truth = np.asarray(y, dtype=bool)[None, None, :]
    decisions = np.asarray(probabilities)[None, :, :] >= thresholds[:, None, None]
    tp = np.sum(decisions & truth, axis=2)
    fp = np.sum(decisions & ~truth, axis=2)
    fn = np.sum(~decisions & truth, axis=2)
    den = 2 * tp + fp + fn
    scores = np.divide(2 * tp, den, out=np.zeros_like(tp, dtype=float), where=den != 0).mean(axis=1)
    values = [(float(s), -round(abs(float(t) - .5), 8), float(t)) for s, t in zip(scores, thresholds)]
    score, _, threshold = max(values)
    return float(threshold), score


def metrics(y, p, threshold):
    pred = np.asarray(p) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": float(accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "average_precision": float(average_precision_score(y, p)),
            "auroc": float(roc_auc_score(y, p)),
            "ham_fpr": float(fp / (tn + fp)), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def mean_seed_f1(y, predictions):
    """Average per-seed scores, NOT an ensemble's predictions."""
    y = np.asarray(y, dtype=bool)
    pred = np.atleast_2d(predictions).astype(bool)
    tp = np.sum(pred & y, axis=1)
    fp = np.sum(pred & ~y, axis=1)
    fn = np.sum(~pred & y, axis=1)
    den = 2 * tp + fp + fn
    return float(np.mean(np.divide(2 * tp, den, out=np.zeros_like(tp, dtype=float), where=den != 0)))


def paired_bootstrap(y, groups, a, b, repetitions=2000, seed=411, clean_a=None, clean_b=None):
    """Cluster resample original groups, reusing draws across models/conditions.

    Conditional on this split, trained seeds, and the fixed perturbation draw.
    Does not account for split selection or retraining; intervals are descriptive,
    pointwise, and not corrected for multiple comparisons.

    Absolute effect: F1(A)-F1(B), positive favors A. With clean predictions:
    drop(A)-drop(B), positive means A degrades MORE (negative favors A).
    """
    y, groups = np.asarray(y), np.asarray(groups)
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    ids = np.unique(groups)
    indices = [np.flatnonzero(groups == g) for g in ids]
    rng = np.random.default_rng(seed)
    def effect(ix):
        diff = mean_seed_f1(y[ix], a[:, ix]) - mean_seed_f1(y[ix], b[:, ix])
        if clean_a is None:
            return diff
        clean = mean_seed_f1(y[ix], np.atleast_2d(clean_a)[:, ix]) - mean_seed_f1(y[ix], np.atleast_2d(clean_b)[:, ix])
        return clean - diff
    draws = []
    for _ in range(repetitions):
        ix = np.concatenate([indices[i] for i in rng.integers(len(ids), size=len(ids))])
        if len(np.unique(y[ix])) == 2:
            draws.append(effect(ix))
    if len(draws) < max(10, repetitions // 2):
        raise ValueError("Insufficient valid bootstrap replicates")
    lo, hi = np.quantile(draws, [.025, .975])
    return {"difference": effect(np.arange(len(y))), "ci_low": float(lo), "ci_high": float(hi),
            "valid_bootstraps": len(draws)}
