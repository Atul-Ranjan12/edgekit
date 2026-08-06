"""Bollinger-band mean reversion — buy the stretched close, sell it back at the middle.

The counterpart to the trend templates: where :class:`~edgekit.strategy.sma_cross.SmaCross`
bets that a move continues, this bets that an *overstretched* move snaps back. A close
more than ``k`` standard deviations below its ``n``-bar mean is statistically cheap
relative to its own recent noise; the trade is long back to the middle band, with an
ATR-multiple stop for the times "cheap" keeps getting cheaper (the failure mode that
makes naked mean reversion lethal in a trend).

Long-only by design: band shorts on risk assets fight the drift and the template stays
honest about that asymmetry. Like every bundled template it is a demonstration of the
causal engine pattern — lagged bands, gap-aware fills, R-priced trades — not a tuned
edge; expect the gauntlet to be unimpressed once costs are charged.
"""
from __future__ import annotations

import pandas as pd

from ..core import lag
from ..engine import EntryIntent
from ..indicators import atr, sma
from .base import BaseStrategy


class BollingerRevert(BaseStrategy):
    """Long mean reversion off the lower Bollinger band, exit at the middle band.

    ``n``/``k`` set the band (n-bar SMA ± k rolling stds), ``atr_n``/``stop_mult``
    the hard stop. All indicators are lagged one bar in :meth:`prepare` so bar ``i``
    acts only on information through ``i-1``.
    """

    name = "bollinger_revert"

    def __init__(self, n: int = 20, k: float = 2.0, atr_n: int = 20, stop_mult: float = 2.5):
        self.n = n
        self.k = k
        self.atr_n = atr_n
        self.stop_mult = stop_mult

    def prepare(self, bars: pd.DataFrame) -> dict:
        o = bars["open"].to_numpy(float)
        h = bars["high"].to_numpy(float)
        l = bars["low"].to_numpy(float)
        c = bars["close"].to_numpy(float)
        mid = sma(c, self.n)
        sd = pd.Series(c).rolling(self.n).std().to_numpy()
        # lag every indicator (and the trigger close) so bar i sees only bars <= i-1
        return dict(
            o=o, h=h, l=l, c=c,
            c_lag=lag(c, 1),
            mid=lag(mid, 1),
            lower=lag(mid - self.k * sd, 1),
            atr=lag(atr(h, l, c, self.atr_n), 1),
        )

    def entry(self, bars: pd.DataFrame, P: dict, i: int) -> EntryIntent | None:
        cl, lo, a = P["c_lag"][i], P["lower"][i], P["atr"][i]
        if not (cl == cl and lo == lo and a == a) or a <= 0:  # NaN guard
            return None
        if cl < lo:  # yesterday closed below the band -> fade it
            return EntryIntent(direction=1, level=P["c"][i], stop_dist=self.stop_mult * a)
        return None

    def exit(self, bars: pd.DataFrame, P: dict, pos: dict, i: int) -> float | None:
        o, h, l = P["o"], P["h"], P["l"]
        # hard ATR stop, pessimistic on a gap-through
        if l[i] <= pos["stop"]:
            return min(pos["stop"], o[i])
        # take profit at the (lagged) middle band; a gap above it fills at the open
        m = P["mid"][i]
        if m == m and h[i] >= m:
            return max(m, o[i])
        return None
