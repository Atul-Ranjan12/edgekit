"""A vanilla moving-average crossover — the textbook trend-following demo.

This is a plain, illustrative strategy: go long when a fast SMA is above a slow SMA,
short when it is below, with an ATR-multiple stop. It exists to exercise the engine and
the validation gauntlet end-to-end — it is *not* tuned or claimed to be an edge. Like the
opening-range breakout, expect the gauntlet to treat it skeptically once costs are priced in.
"""
from __future__ import annotations

import pandas as pd

from ..core import lag
from ..engine import EntryIntent
from ..indicators import atr, sma
from .base import BaseStrategy


class SmaCross(BaseStrategy):
    """Fast/slow SMA crossover with an ATR stop — a generic trend-following template."""

    name = "sma_cross"

    def __init__(self, fast: int = 20, slow: int = 100, atr_n: int = 20, stop_mult: float = 2.0):
        self.fast = fast
        self.slow = slow
        self.atr_n = atr_n
        self.stop_mult = stop_mult

    def prepare(self, bars: pd.DataFrame) -> dict:
        c = bars["close"].to_numpy(float)
        h, l = bars["high"].to_numpy(float), bars["low"].to_numpy(float)
        # lag every indicator so bar i only sees information through i-1 (causal)
        return dict(
            c=c,
            fast=lag(sma(c, self.fast), 1),
            slow=lag(sma(c, self.slow), 1),
            atr=lag(atr(h, l, c, self.atr_n), 1),
        )

    def entry(self, bars: pd.DataFrame, P: dict, i: int) -> EntryIntent | None:
        f, s, a = P["fast"][i], P["slow"][i], P["atr"][i]
        if not (f == f and s == s and a == a) or a <= 0:  # NaN guard
            return None
        prev_f, prev_s = P["fast"][i - 1], P["slow"][i - 1]
        if prev_f != prev_f or prev_s != prev_s:
            return None
        # act on a fresh cross of the lagged lines; enter at this bar's close level
        if prev_f <= prev_s and f > s:
            return EntryIntent(direction=1, level=P["c"][i], stop_dist=self.stop_mult * a)
        if prev_f >= prev_s and f < s:
            return EntryIntent(direction=-1, level=P["c"][i], stop_dist=self.stop_mult * a)
        return None

    def exit(self, bars: pd.DataFrame, P: dict, pos: dict, i: int) -> float | None:
        d = pos["d"]
        h, l = bars["high"].to_numpy(float), bars["low"].to_numpy(float)
        # hard ATR stop
        if d > 0 and l[i] <= pos["stop"]:
            return min(pos["stop"], bars["open"].to_numpy(float)[i])
        if d < 0 and h[i] >= pos["stop"]:
            return max(pos["stop"], bars["open"].to_numpy(float)[i])
        # exit when the SMAs cross back
        f, s = P["fast"][i], P["slow"][i]
        if f == f and s == s:
            if (d > 0 and f < s) or (d < 0 and f > s):
                return P["c"][i]
        return None
