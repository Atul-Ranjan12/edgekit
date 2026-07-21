"""Time-aware validation splits — the leakage firewall.

  walk_forward_windows : the OUT-OF-SAMPLE backtest — train on the rolling past,
                         test on the next block, with an embargo gap. This is the
                         thing we judge.
  PurgedKFold          : leakage-free k-fold for hyperparameter / threshold
                         selection INSIDE one training window (purges labels whose
                         outcome horizon overlaps the validation fold, + embargo).
  time_inner_split     : cheap chronological inner split for early-stop/threshold.

Plain k-fold leaks in time series: a label whose barrier is only *resolved* in the
future overlaps a validation label, so training on it reads the future. Both tools
below purge overlapping labels and embargo a buffer. Ported verbatim from the
research build (gbpbot/ml/splits.py) — the exact purge logic is load-bearing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import WalkForwardConfig


def walk_forward_windows(labels: pd.DataFrame, wf: WalkForwardConfig):
    """Yield dicts with integer positions into `labels` for each test block.

    labels must have columns entry_time (Timestamp) and exit_time (Timestamp).
    Positions are .iloc positions. A train label is kept only if its exit_time
    lands at or before the (embargoed) train-window end — that is the purge.
    """
    et = labels["entry_time"].to_numpy()                 # datetime64[ns]
    xt = labels["exit_time"].to_numpy()
    pos = np.arange(len(labels))

    train_len = np.timedelta64(int(wf.train_days * 24 * 3600), "s")
    test_len = np.timedelta64(int(wf.test_hours * 3600), "s")
    embargo = np.timedelta64(int(wf.embargo_hours * 3600), "s")

    data_start, data_end = et.min(), et.max()
    first_test = data_start + train_len + embargo
    if wf.dev_lookback_days and wf.dev_lookback_days > 0:
        lb = data_end - np.timedelta64(int(wf.dev_lookback_days * 24 * 3600), "s")
        first_test = max(first_test, lb)

    t0 = first_test
    while t0 < data_end:
        t1 = t0 + test_len
        test_mask = (et >= t0) & (et < t1)
        tr_lo = t0 - embargo - train_len
        tr_hi = t0 - embargo
        train_mask = (et >= tr_lo) & (et < tr_hi) & (xt <= tr_hi)   # purge overlap
        if test_mask.any() and train_mask.sum() >= 40:
            yield {
                "t0": pd.Timestamp(t0), "t1": pd.Timestamp(t1),
                "train_pos": pos[train_mask], "test_pos": pos[test_mask],
            }
        t0 = t1


def time_inner_split(train_labels: pd.DataFrame, val_frac: float):
    """Chronological inner split: earliest (1-val_frac) train, latest val_frac for
    early-stop/threshold. Purge train labels overlapping the val block."""
    et = train_labels["entry_time"].to_numpy()
    xt = train_labels["exit_time"].to_numpy()
    order = np.argsort(et)
    n = len(order)
    cut = int(n * (1 - val_frac))
    if cut < 10 or n - cut < 5:
        return order, np.array([], dtype=int)
    val_start = et[order[cut]]
    inner_tr = order[:cut]
    # purge: drop inner-train labels whose horizon runs into the val block
    inner_tr = inner_tr[xt[inner_tr] <= val_start]
    inner_val = order[cut:]
    return inner_tr, inner_val


class PurgedKFold:
    """K contiguous-in-time validation folds with purge + embargo. Use for
    hyperparameter selection inside a training window."""

    def __init__(self, n_splits: int = 4, embargo_frac: float = 0.02):
        self.n_splits = n_splits
        self.embargo_frac = embargo_frac

    def split(self, labels: pd.DataFrame):
        et = labels["entry_time"].to_numpy()
        xt = labels["exit_time"].to_numpy()
        order = np.argsort(et)
        n = len(order)
        emb = int(n * self.embargo_frac)
        folds = np.array_split(order, self.n_splits)
        for f in folds:
            val = f
            val_start, val_end = et[val].min(), et[val].max()
            train = order[~np.isin(order, val)]
            # purge labels whose horizon overlaps the val time span, + embargo bars
            keep = (xt[train] < val_start) | (et[train] > val_end)
            train = train[keep]
            if emb and len(train) > emb:
                train = train[:-emb]
            if len(train) >= 20 and len(val) >= 5:
                yield train, val
