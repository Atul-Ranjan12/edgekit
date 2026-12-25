"""Shared conventions every edgekit module agrees on.

The universal currency is the **R-multiple**: a trade's profit measured in units of
its own initial risk (stop distance). A +2R trade made twice what it risked; a -1R
trade lost a full unit of risk. Dollars come later, once from a single sizing scalar
(see :mod:`edgekit.sizing`) — never baked into the strategy.

The OHLC contract, obeyed everywhere:
  - a ``pandas.DataFrame`` indexed by a ``DatetimeIndex``
  - timestamps are UTC and tz-naive (by contract, matching HistoryExporter CSVs)
  - columns ``open, high, low, close`` (float); ``volume`` optional
Use :func:`as_ohlc` to validate/normalise anything before it enters the engine.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

OHLC = ("open", "high", "low", "close")


def as_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalise a bar frame to the OHLC contract.

    Sorts the index, drops duplicate timestamps (keep first), checks the required
    columns exist. Does not resample or fill — that is the caller's decision.
    """
    missing = [c for c in OHLC if c not in df.columns]
    if missing:
        raise ValueError(f"bars missing required columns {missing}; have {list(df.columns)}")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError(f"bars must have a DatetimeIndex, got {type(df.index).__name__}")
    out = df.sort_index()
    out = out[~out.index.duplicated(keep="first")]
    return out


def lag(x, k: int = 1):
    """Causal shift: value known only after bar close is pushed forward ``k`` bars.

    The single most important primitive in the library — *every* indicator must be
    lagged before a strategy may act on it, or the backtest reads the future. Works
    on numpy arrays and pandas Series alike; leading positions become NaN.
    """
    s = pd.Series(np.asarray(x, dtype=float))
    return s.shift(k).to_numpy() if not isinstance(x, pd.Series) else x.shift(k)


@dataclass
class Signal:
    """A strategy's intent to open a position on the *next* bar's open.

    ``stop_dist`` is the stop distance in price units (e.g. ``2 * ATR``); the engine
    turns it into the R denominator. Direction is +1 long, -1 short.
    """
    direction: int
    stop_dist: float
    tag: str = ""


@dataclass
class Trade:
    """One closed round-trip, priced in R. ``r`` is net of costs."""
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    direction: int
    entry: float
    exit: float
    stop_dist: float
    r: float
    bars_held: int
    tag: str = ""
    exit_reason: str = ""


TRADE_COLUMNS = ["entry_time", "exit_time", "direction", "entry", "exit",
                 "stop_dist", "r", "bars_held", "tag", "exit_reason"]


def trades_to_frame(trades: list[Trade]) -> pd.DataFrame:
    """Collect a list of :class:`Trade` into the canonical trade DataFrame.

    Downstream (metrics, sizing, viz) expects at minimum a ``date`` (exit date),
    ``r`` and ``dir`` column; this provides the full record and those aliases.
    """
    if not trades:
        return pd.DataFrame(columns=TRADE_COLUMNS + ["date", "dir"])
    df = pd.DataFrame([t.__dict__ for t in trades])
    df["date"] = pd.to_datetime(df["exit_time"])
    df["dir"] = df["direction"]
    return df


def infer_bars_per_year(index: pd.DatetimeIndex) -> float:
    """Estimate bars-per-year from the median bar spacing — used to annualise Sharpe.

    Robust to weekend gaps because it uses the *median* step, not the mean.
    """
    if len(index) < 3:
        return 252.0
    step = np.median(np.diff(index.as_unit("ns").asi8)) / 1e9  # seconds, whatever unit pandas chose
    if step <= 0:
        return 252.0
    return (365.25 * 24 * 3600) / step


def bootstrap_rng(seed: int = 11) -> np.random.Generator:
    """The repo-wide seeded generator (default seed 11) so results are reproducible."""
    return np.random.default_rng(seed)
