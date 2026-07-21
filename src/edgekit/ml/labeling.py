"""Triple-barrier labelling (López de Prado), cost-aware, with sample-uniqueness
weights. Generalised from the FX research build to price units so it drives any
instrument. The semantics mirror the engine's fills so labels and backtest agree:

  - entry fill at the OPEN of the next bar (i+1)
  - TP = entry + dir * rr * stop ;  SL = entry - dir * stop   (stop in price units)
  - pessimistic: a bar touching BOTH barriers counts as SL (loss)
  - vertical barrier = horizon_bars, optionally also an intraday EOD flatten
  - y = 1 iff TP is hit first; timeout / EOD => y = 0, but net R is still recorded

Costs are charged in the realised R of every label (gross minus ``cost``), and
optionally baked into the TP barrier (``cost_in_label``) so a win must clear costs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import atr as _atr
from .config import LabelConfig


def uniqueness_weights(entry_index, exit_index, n_bars: int) -> np.ndarray:
    """Average-uniqueness weight per label = mean over its lifespan of 1/concurrency.

    Overlapping labels share information; down-weighting concurrent ones stops the
    model over-counting redundant samples (López de Prado, sample weights).
    """
    entry_index = np.asarray(entry_index, dtype=np.int64)
    exit_index = np.asarray(exit_index, dtype=np.int64)
    valid = exit_index >= 0
    conc = np.zeros(n_bars + 1)
    np.add.at(conc, entry_index[valid], 1)                 # difference array over [entry, exit]
    np.add.at(conc, exit_index[valid] + 1, -1)
    conc = np.cumsum(conc)[:n_bars]
    conc[conc < 1] = 1.0
    inv = 1.0 / conc
    prefix = np.concatenate([[0.0], np.cumsum(inv)])
    w = np.ones(len(entry_index))
    s = entry_index[valid]
    eidx = np.minimum(exit_index[valid], n_bars - 1)
    span = (eidx - s + 1).clip(min=1)
    w[valid] = (prefix[eidx + 1] - prefix[s]) / span
    return w


def _barrier_outcomes(o, h, l, c, times_hour, times_day, cand_idx, stop, direction,
                      rr, horizon_bars, eod_flatten, eod_hour, cost, cost_in_label):
    """Walk each candidate to its first-touched barrier. Returns aligned arrays."""
    n = len(c)
    m = len(cand_idx)
    y = np.zeros(m, dtype=np.int8)
    r = np.full(m, np.nan)
    net = np.full(m, np.nan)
    exit_index = np.full(m, -1, dtype=np.int64)
    outcome = np.empty(m, dtype=object)
    d = direction

    for k in range(m):
        i = cand_idx[k]
        e = i + 1                       # entry bar (fill at its open)
        if e >= n:
            outcome[k] = "no_fill"
            continue
        entry = o[e]
        s = stop[i]
        tp_dist = rr * s + (cost if cost_in_label else 0.0)
        tp = entry + d * tp_dist
        sl = entry - d * s
        entry_day = times_day[e]
        j_max = min(e + horizon_bars, n - 1)

        res = None
        for j in range(e, j_max + 1):
            if eod_flatten and (times_hour[j] >= eod_hour or times_day[j] != entry_day):
                res = ("eod", o[j], j)
                break
            if d == 1:
                hit_sl = l[j] <= sl
                hit_tp = h[j] >= tp
            else:
                hit_sl = h[j] >= sl
                hit_tp = l[j] <= tp
            if hit_sl:                  # pessimistic: both-touched counts as SL
                res = ("sl", sl, j)
                break
            if hit_tp:
                res = ("tp", tp, j)
                break
        if res is None:
            res = ("timeout", c[j_max], j_max)

        kind, exit_price, j = res
        gross = d * (exit_price - entry)
        net_px = gross - cost
        y[k] = 1 if kind == "tp" else 0
        net[k] = net_px
        r[k] = net_px / s if s else np.nan
        exit_index[k] = j
        outcome[k] = kind
    return y, r, net, exit_index, outcome


def triple_barrier(df: pd.DataFrame, cand_mask, cfg: LabelConfig, cost: float = 0.0,
                   horizon_bars: int | None = None, both_directions: bool = True) -> pd.DataFrame:
    """Label every candidate bar with the triple-barrier method, both directions.

    ``cand_mask``    : bool array over ``df`` rows — which bars are trade candidates.
    ``cost``         : round-trip cost in price units, charged in each label's net R.
    ``horizon_bars`` : override ``cfg.horizon_bars`` (the vertical barrier).

    Returns a long DataFrame, one row per (candidate, direction), with columns:
    entry_index, entry_time, exit_index, exit_time, dir, y, r, net, stop, outcome,
    weight. ``entry_time``/``exit_time`` carry the clock the splits purge on.
    """
    o, h, l, c = (df[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    times = df.index
    times_hour = times.hour.to_numpy()
    times_day = times.normalize().view("int64")
    n = len(df)
    hb = int(cfg.horizon_bars if horizon_bars is None else horizon_bars)

    a = _atr(h, l, c, cfg.atr_period, wilder=True)
    stop = cfg.stop_atr_mult * a
    if cfg.min_stop is not None:
        stop = np.maximum(stop, cfg.min_stop)
    if cfg.max_stop is not None:
        stop = np.minimum(stop, cfg.max_stop)

    cand_mask = np.asarray(cand_mask, dtype=bool)
    cand_idx = np.flatnonzero(cand_mask & np.isfinite(stop) & (stop > 0) & (np.arange(n) + 1 < n))

    dirs = (1, -1) if both_directions else (1,)
    frames = []
    for d in dirs:
        y, r, net, exit_index, outcome = _barrier_outcomes(
            o, h, l, c, times_hour, times_day, cand_idx, stop, d, cfg.rr, hb,
            cfg.eod_flatten, cfg.eod_hour_utc, cost, cfg.cost_in_label)
        keep = exit_index >= 0
        entry_index = cand_idx + 1
        frames.append(pd.DataFrame({
            "entry_index": entry_index[keep],
            "entry_time": times[entry_index[keep]],
            "exit_index": exit_index[keep],
            "exit_time": times[np.minimum(exit_index[keep], n - 1)],
            "dir": d,
            "y": y[keep],
            "r": r[keep],
            "net": net[keep],
            "stop": stop[cand_idx][keep],
            "outcome": outcome[keep],
        }))

    out = pd.concat(frames, ignore_index=True)
    out["weight"] = uniqueness_weights(out["entry_index"].to_numpy(),
                                       out["exit_index"].to_numpy(), n)
    return out.sort_values("entry_index").reset_index(drop=True)
