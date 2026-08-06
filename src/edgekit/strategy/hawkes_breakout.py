"""Donchian breakout gated by a Hawkes volatility filter — trade breakouts only
when volatility is self-exciting.

A raw channel breakout loses money in quiet markets: most touches of a 20-bar
extreme in low volatility are noise, and the whipsaw pays the spread. The filter
here is the :func:`edgekit.indicators.hawkes` intensity of absolute log returns —
a decaying-memory accumulator that spikes when large moves cluster (the NeuroTrader
volatility-clustering observation). Breakouts are taken only while the *lagged*
intensity sits above its own rolling ``q``-quantile, i.e. only in the top slice of
recent volatility states, where a range break has real fuel behind it.

Entries are stop orders at the lagged Donchian band (gap-aware fills via the
engine), risk is an ATR multiple, and the exit is a trailing touch of the lagged
channel midline. As with every template: an illustration of the causal pattern,
not a tuned edge.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core import lag
from ..engine import EntryIntent
from ..indicators import atr, donchian, hawkes
from .base import BaseStrategy


class HawkesBreakout(BaseStrategy):
    """Donchian breakout taken only when the Hawkes intensity of ``|log ret|`` is hot.

    ``kappa`` is the Hawkes decay, ``don_n`` the channel lookback, ``q``/``q_win``
    the rolling-quantile volatility gate, ``atr_n``/``stop_mult`` the stop. Every
    indicator (intensity, gate, bands, ATR) is lagged one bar in :meth:`prepare`.
    """

    name = "hawkes_breakout"

    def __init__(self, kappa: float = 0.1, don_n: int = 20, q: float = 0.95,
                 q_win: int = 100, atr_n: int = 20, stop_mult: float = 2.0):
        self.kappa = kappa
        self.don_n = don_n
        self.q = q
        self.q_win = q_win
        self.atr_n = atr_n
        self.stop_mult = stop_mult

    def prepare(self, bars: pd.DataFrame) -> dict:
        o = bars["open"].to_numpy(float)
        h = bars["high"].to_numpy(float)
        l = bars["low"].to_numpy(float)
        c = bars["close"].to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            lr = np.abs(np.diff(np.log(c), prepend=np.log(c[0])))
        inten = hawkes(lr, self.kappa)
        thresh = pd.Series(inten).rolling(self.q_win).quantile(self.q).to_numpy()
        upper, lower = donchian(h, l, self.don_n)
        # lag everything: the gate, the bands and the ATR all describe bars <= i-1
        hot = lag(inten, 1) > lag(thresh, 1)          # NaN compares False -> gate shut
        return dict(
            o=o, h=h, l=l, c=c, hot=hot,
            up=lag(upper, 1),
            lo=lag(lower, 1),
            mid=lag((upper + lower) / 2.0, 1),
            atr=lag(atr(h, l, c, self.atr_n), 1),
        )

    def entry(self, bars: pd.DataFrame, P: dict, i: int) -> EntryIntent | None:
        if not P["hot"][i]:
            return None
        up, lo, a = P["up"][i], P["lo"][i], P["atr"][i]
        if not (up == up and lo == lo and a == a) or a <= 0:  # NaN guard
            return None
        if P["h"][i] >= up:
            return EntryIntent(direction=1, level=up, stop_dist=self.stop_mult * a)
        if P["l"][i] <= lo:
            return EntryIntent(direction=-1, level=lo, stop_dist=self.stop_mult * a)
        return None

    def exit(self, bars: pd.DataFrame, P: dict, pos: dict, i: int) -> float | None:
        o, h, l = P["o"], P["h"], P["l"]
        d = pos["d"]
        m = P["mid"][i]
        if d > 0:
            if l[i] <= pos["stop"]:
                return min(pos["stop"], o[i])
            if m == m and l[i] <= m:                  # trailing exit at the channel midline
                return min(m, o[i])
        else:
            if h[i] >= pos["stop"]:
                return max(pos["stop"], o[i])
            if m == m and h[i] >= m:
                return max(m, o[i])
        return None
