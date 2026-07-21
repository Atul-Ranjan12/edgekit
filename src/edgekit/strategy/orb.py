"""Opening-range breakout — the classic intraday breakout, as a plain template.

Each session's first ``or_bars`` bars define an opening range. Once the range is set, a
break of its high goes long / its low goes short, with the stop parked at the opposite
edge (so the range width *is* 1R). The position is flattened at a ``target_r`` multiple
or at the end of the session — one trade per day.

This is the raw breakout skeleton with no filter — a demonstration strategy, not a tuned
edge (unfiltered, it is typically net-negative once costs are priced in). The session is
derived from the bar index's calendar day — pre-slice/localise the frame to the trading
session you want before backtesting. Intraday, so pass ``warmup`` small and
``bars_per_day`` to match your bar size.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..engine import EntryIntent
from .base import BaseStrategy


class ORB(BaseStrategy):
    """First-touch opening-range breakout with a 1R (opposite-edge) stop and EOD flatten."""

    name = "orb"

    def __init__(self, or_bars: int = 30, target_r: float = 2.0):
        self.or_bars = or_bars
        self.target_r = target_r

    def prepare(self, bars: pd.DataFrame) -> dict:
        o = bars["open"].to_numpy(float)
        h = bars["high"].to_numpy(float)
        l = bars["low"].to_numpy(float)
        c = bars["close"].to_numpy(float)
        day = bars.index.normalize()
        day_id = pd.factorize(day)[0]
        g = pd.DataFrame({"h": h, "l": l}).groupby(day_id)
        bar_of_day = g.cumcount().to_numpy()
        # OR high/low = extremes over the first or_bars bars of each day (causal: known
        # only once the window closes, so exposed on bars with bar_of_day >= or_bars).
        orm = bar_of_day < self.or_bars
        or_high = g["h"].transform(lambda s: s.iloc[:self.or_bars].max()).to_numpy().astype(float).copy()
        or_low = g["l"].transform(lambda s: s.iloc[:self.or_bars].min()).to_numpy().astype(float).copy()
        or_high[orm] = np.nan
        or_low[orm] = np.nan
        return dict(o=o, h=h, l=l, c=c, day_id=day_id, or_ready=~orm,
                    or_high=or_high, or_low=or_low, _traded=set())

    def entry(self, bars: pd.DataFrame, P: dict, i: int) -> EntryIntent | None:
        if not P["or_ready"][i]:
            return None
        day = P["day_id"][i]
        if day in P["_traded"]:
            return None
        orh, orl = P["or_high"][i], P["or_low"][i]
        if not (np.isfinite(orh) and np.isfinite(orl) and orh > orl):
            return None
        h, l = P["h"], P["l"]
        d = 0
        level = 0.0
        if h[i] >= orh:
            d, level = 1, orh
        elif l[i] <= orl:
            d, level = -1, orl
        if d == 0:
            return None
        P["_traded"].add(day)
        return EntryIntent(direction=d, level=level, stop_dist=orh - orl)

    def exit(self, bars: pd.DataFrame, P: dict, pos: dict, i: int) -> float | None:
        o, h, l = P["o"], P["h"], P["l"]
        if P["day_id"][i] != P["day_id"][pos["ei"]]:
            return o[i]                                    # end-of-session flatten
        d = pos["d"]
        target = pos["e"] + d * self.target_r * pos["rpx"]
        if d > 0:
            if l[i] <= pos["stop"]:
                return min(pos["stop"], o[i])
            if h[i] >= target:
                return target
        else:
            if h[i] >= pos["stop"]:
                return max(pos["stop"], o[i])
            if l[i] <= target:
                return target
        return None
