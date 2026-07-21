"""ML/trading metrics for meta-labelling. Accuracy is a diagnostic only; the
objective is expected value per trade in R, after costs (baked into each label's r).

Re-homed from the research build (gbpbot/ml/metrics.py). ``safe_auc`` lazy-imports
sklearn and degrades to NaN if it is absent, so importing this module needs nothing
beyond numpy.
"""
from __future__ import annotations

import numpy as np


def threshold_grid():
    """Candidate probability cut-offs to sweep for the meta-label take/skip decision."""
    return np.round(np.arange(0.30, 0.80, 0.01), 3)


def ev_at(proba, r, thr):
    """(mean-R, count) of the trades a probability cut-off ``thr`` would take."""
    proba = np.asarray(proba, float)
    r = np.asarray(r, float)
    take = proba > thr
    if take.sum() == 0:
        return 0.0, 0
    return float(np.mean(r[take])), int(take.sum())


def best_threshold(proba, r, min_trades: int = 10):
    """Threshold maximising EV-R on a val set, requiring >= ``min_trades`` taken.

    Tuned on validation only — never on the test block — or the cut-off is fit to
    the very returns it is judged on.
    """
    best_t, best_ev = 0.5, -1e9
    for t in threshold_grid():
        ev, n = ev_at(proba, r, t)
        if n >= min_trades and ev > best_ev:
            best_ev, best_t = ev, t
    return best_t, best_ev


def trade_metrics(r_taken) -> dict:
    """Per-trade summary of the R-multiples a strategy actually took."""
    r_taken = np.asarray(r_taken, float)
    n = len(r_taken)
    if n == 0:
        return {"n": 0, "ev_r": 0.0, "win_rate": 0.0, "pf": 0.0, "sharpe": 0.0, "total_r": 0.0}
    wins = r_taken[r_taken > 0].sum()
    losses = -r_taken[r_taken < 0].sum()
    return {
        "n": n,
        "ev_r": float(np.mean(r_taken)),
        "win_rate": float(np.mean(r_taken > 0)),
        "pf": float(wins / losses) if losses > 0 else float("inf"),
        "sharpe": float(np.mean(r_taken) / np.std(r_taken)) if np.std(r_taken) > 0 else 0.0,
        "total_r": float(np.sum(r_taken)),
    }


def confusion(y_true, y_pred) -> dict:
    """TP/TN/FP/FN + precision/recall for a binary meta-label."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "precision": precision, "recall": recall}


def safe_auc(y_true, proba) -> float:
    """ROC-AUC, NaN if sklearn is missing or only one class is present."""
    try:
        from sklearn.metrics import roc_auc_score
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, proba))
    except Exception:
        return float("nan")
