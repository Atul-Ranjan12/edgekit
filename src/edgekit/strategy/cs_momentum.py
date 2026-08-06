"""Cross-sectional momentum — long recent winners, short recent losers, market-neutral.

The Jegadeesh-Titman classic: rank a universe by its trailing ``lookback``-bar return
(skipping the most recent ``skip`` bars, because the last month tends to *reverse*),
go long the top fraction and short the bottom fraction, rebalance on a calendar rule.
Because the book is long-short with equal gross on each side it is (dollar-)
market-neutral: the bet is purely on relative continuation, not on the market's
direction.

Not a :class:`~edgekit.strategy.base.BaseStrategy` — a portfolio of weights across a
panel doesn't fit the one-position bar loop, so :meth:`CsMomentum.backtest` is a
vectorised pass over a wide price frame returning weights and a daily return series.

Weight convention (documented, tested): rows are **long-short market-neutral** —
each rebalance puts ``+1/(2k)`` on each of the ``k`` winners and ``-1/(2k)`` on each
of the ``k`` losers, so a formed row sums to ~0 (net) with gross exposure 1.
Causality: the weights row at date ``t`` is the *target formed with information
through ``t``*; the return at ``t`` is earned by ``weights.shift(1)``, so nothing is
held before it could have been computed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# pandas offset alias -> period frequency for "last row of the period" rebalancing
_REBAL_FREQ = {"ME": "M", "M": "M", "W": "W", "D": "D", "QE": "Q", "Q": "Q", "YE": "Y", "Y": "Y"}


def _rebalance_mask(index: pd.DatetimeIndex, rule: str) -> np.ndarray:
    """Boolean mask marking the LAST row of each calendar period given by ``rule``
    (``"ME"`` month-end, ``"W"`` weekly, ...). Rebalancing on the last observed row
    of a period uses only data through that row — no peeking at the period ahead."""
    freq = _REBAL_FREQ.get(rule, rule)
    per = pd.PeriodIndex(index, freq=freq)
    return np.r_[per[1:] != per[:-1], True]


def _long_short_row(signal: pd.Series, top_frac: float) -> pd.Series | None:
    """One long-short market-neutral weight row from a cross-sectional signal.

    Ranks the non-NaN entries, puts ``+1/(2k)`` on the top ``k = floor(n*top_frac)``
    (min 1) and ``-1/(2k)`` on the bottom ``k``; everything else (and NaNs) gets 0.
    Net ≈ 0, gross = 1. Returns None when fewer than ``2k`` names have a signal.
    """
    v = signal.dropna()
    n = len(v)
    k = max(1, int(np.floor(n * top_frac)))
    if n < 2 * k:
        return None
    order = v.sort_values().index
    w = pd.Series(0.0, index=signal.index)
    w[order[-k:]] = 1.0 / (2 * k)
    w[order[:k]] = -1.0 / (2 * k)
    return w


class CsMomentum:
    """Cross-sectional momentum portfolio: rank by (lookback - skip) return, long
    the top ``top_frac``, short the bottom ``top_frac``, rebalance per ``rebalance``.
    """

    name = "cs_momentum"

    def __init__(self, lookback: int = 126, skip: int = 21, top_frac: float = 0.2,
                 rebalance: str = "ME"):
        if not 0 < top_frac <= 0.5:
            raise ValueError("top_frac must be in (0, 0.5]")
        self.lookback = lookback
        self.skip = skip
        self.top_frac = top_frac
        self.rebalance = rebalance

    def backtest(self, prices: pd.DataFrame) -> dict:
        """Run the momentum book on a wide close-price frame (rows dates, cols assets).

        The signal at date ``t`` is ``p[t - skip] / p[t - lookback] - 1`` — the
        trailing return excluding the most recent ``skip`` bars. Weights are formed
        on rebalance rows and held (ffilled) until the next one.

        Returns ``{"weights": DataFrame, "returns": Series}``: ``weights`` rows are
        the target formed with information through that date (net ~0, gross 1 once
        warmed up); ``returns`` is the causal portfolio return
        ``(weights.shift(1) * prices.pct_change()).sum(axis=1)``, aligned to
        ``prices.index``.
        """
        px = prices.astype(float)
        mom = px.shift(self.skip) / px.shift(self.lookback) - 1.0
        mask = _rebalance_mask(px.index, self.rebalance)
        W = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
        for t in px.index[mask]:
            w = _long_short_row(mom.loc[t], self.top_frac)
            if w is not None:
                W.loc[t] = w
        W = W.ffill().fillna(0.0)
        rets = px.pct_change()
        port = (W.shift(1) * rets).sum(axis=1)
        port.name = self.name
        return {"weights": W, "returns": port}
