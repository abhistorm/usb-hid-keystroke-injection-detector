"""Classification metrics from scratch (no scikit-learn)."""
from __future__ import annotations
import numpy as np


def confusion(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return {"tp": int(((y == 1) & (pred == 1)).sum()),
            "fp": int(((y == 0) & (pred == 1)).sum()),
            "tn": int(((y == 0) & (pred == 0)).sum()),
            "fn": int(((y == 1) & (pred == 0)).sum())}


def precision_recall_f1(y, pred):
    c = confusion(y, pred)
    p = c["tp"] / max(c["tp"] + c["fp"], 1)
    r = c["tp"] / max(c["tp"] + c["fn"], 1)
    f1 = 2 * p * r / max(p + r, 1e-12)
    acc = (c["tp"] + c["tn"]) / max(sum(c.values()), 1)
    fpr = c["fp"] / max(c["fp"] + c["tn"], 1)
    return {"precision": float(p), "recall": float(r), "f1": float(f1),
            "accuracy": float(acc), "fpr": float(fpr), **c}


def _curve(y, scores):
    y, scores = np.asarray(y), np.asarray(scores, float)
    order = np.argsort(-scores); y = y[order]
    tp = np.cumsum(y == 1); fp = np.cumsum(y == 0)
    return tp, fp, max((y == 1).sum(), 1), max((y == 0).sum(), 1)


def roc_auc(y, scores):
    tp, fp, P, N = _curve(y, scores)
    tpr = np.concatenate([[0], tp / P]); fpr = np.concatenate([[0], fp / N])
    return float(np.trapz(tpr, fpr))


def pr_auc(y, scores):
    tp, fp, P, _ = _curve(y, scores)
    recall = np.concatenate([[0], tp / P])
    precision = np.concatenate([[1.0], tp / np.maximum(tp + fp, 1)])
    return float(np.trapz(precision, recall))


def roc_points(y, scores):
    tp, fp, P, N = _curve(y, scores)
    return fp / N, tp / P


def pr_points(y, scores):
    tp, fp, P, _ = _curve(y, scores)
    return tp / P, tp / np.maximum(tp + fp, 1)


def recall_at_fpr(y, scores, target_fpr=0.01):
    tp, fp, P, N = _curve(y, scores)
    ok = fp / N <= target_fpr
    return float(tp[ok].max() / P) if ok.any() else 0.0


def best_f1_threshold(y, scores):
    cand = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 199)))
    best_t, best_f = 0.5, -1.0
    for t in cand:
        f = precision_recall_f1(y, (np.asarray(scores) >= t).astype(int))["f1"]
        if f > best_f:
            best_f, best_t = f, float(t)
    return best_t, float(best_f)


def threshold_at_fpr(y, scores, target_fpr=0.01):
    """Lowest threshold whose validation FPR stays within target:
    maximise recall subject to a fixed false-alarm budget (security setting)."""
    y, scores = np.asarray(y), np.asarray(scores, float)
    cand = np.unique(np.quantile(scores, np.linspace(0.001, 0.999, 999)))
    best_t, best_r = float(cand[-1]), -1.0
    for t in cand:
        m = precision_recall_f1(y, (scores >= t).astype(int))
        if m["fpr"] <= target_fpr and m["recall"] > best_r:
            best_r, best_t = m["recall"], float(t)
    return best_t, float(best_r)
