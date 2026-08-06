"""Cointegration pairs trading — trade the z-score of a dynamically-hedged spread.

The stat-arb workhorse: two related instruments, a hedge ratio that turns them into
one (hopefully) stationary spread, and a band trade on that spread's z-score. The
hedge is the :func:`edgekit.timeseries.kalman_hedge` random-walk-state filter (no
window to pick, adapts to a drifting relationship) with
:func:`edgekit.indicators.rolling_ols_hedge` as the windowed fallback.

This is NOT a :class:`~edgekit.strategy.base.BaseStrategy` — the engine's one-bar-frame
world doesn't fit a two-legged position, so :meth:`PairsCoint.backtest` runs its own
vectorised pass and returns the same canonical trade frame (``r``/``date``/``dir``)
priced in R. The R convention here is in **z-units**: entering at ``entry_z`` with the
stop at ``stop_z`` makes ``stop_z - entry_z`` the 1R denominator, so a full stop-out
is -1R by construction and the take-profit back to ``exit_z`` is a known positive
multiple. Every decision AND every mark uses the z-score lagged one bar — the trade
you see at bar ``i`` was decided on information through ``i-1``.

Run :func:`edgekit.timeseries.stationarity_report` / ``half_life`` on the spread
first: a pair that isn't actually cointegrated turns this template into a slow
short-vol position with an occasional catastrophic "divergence is the trade" ending.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core import Trade, as_ohlc, lag, trades_to_frame
from ..costs import CostModel
from ..indicators import rolling_ols_hedge
from ..timeseries import kalman_hedge


class PairsCoint:
    """Band trade on the z-score of a Kalman-hedged spread, R = z-move / (stop_z - entry_z).

    ``entry_z``/``exit_z``/``stop_z`` define the band; ``lookback`` is the rolling
    window for the z-score mean/std; ``hedge`` is ``"kalman"`` (default) or ``"ols"``.
    """

    name = "pairs_coint"

    def __init__(self, entry_z: float = 2.0, exit_z: float = 0.5, stop_z: float = 4.0,
                 lookback: int = 100, hedge: str = "kalman"):
        if not (0 <= exit_z < entry_z < stop_z):
            raise ValueError("need 0 <= exit_z < entry_z < stop_z")
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_z = stop_z
        self.lookback = lookback
        self.hedge = hedge

    def backtest(self, bars_a: pd.DataFrame, bars_b: pd.DataFrame,
                 cost: CostModel | None = None, bars_per_day: float = 1.0) -> pd.DataFrame:
        """Backtest the pair; returns the canonical trade DataFrame priced in R.

        ``bars_a`` is the dependent leg (y), ``bars_b`` the hedge leg (x); both are
        OHLC-contract frames and are aligned on their common index. Long spread
        (``dir=+1``) is entered when the lagged z falls through ``-entry_z``, short
        at ``+entry_z``; the position exits when z reverts inside ``±exit_z``, stops
        out beyond ``±stop_z``, or the data ends (an open tail trade is discarded).

        ``r = dir * (z_exit - z_entry) / (stop_z - entry_z)``. If ``cost`` is given
        it is charged in R with the spread's price-unit risk as the denominator
        (``(stop_z - entry_z) * rolling_std(spread)`` at entry) and ``bars_per_day``
        converting hold-in-bars to days for the swap component.
        """
        a = as_ohlc(bars_a)
        b = as_ohlc(bars_b)
        idx = a.index.intersection(b.index)
        y = a.loc[idx, "close"].to_numpy(float)
        x = b.loc[idx, "close"].to_numpy(float)
        n = len(idx)

        if self.hedge == "kalman":
            spread = kalman_hedge(y, x)["spread"]
        elif self.hedge == "ols":
            spread = rolling_ols_hedge(y, x, self.lookback)[2]
        else:
            raise ValueError(f"unknown hedge {self.hedge!r}; choose 'kalman' or 'ols'")

        s = pd.Series(spread, index=idx)
        mu = s.rolling(self.lookback).mean()
        sd = s.rolling(self.lookback).std()
        z = ((s - mu) / sd.replace(0, np.nan)).to_numpy()
        zL = lag(z, 1)                        # decisions and marks on info through i-1
        sdL = lag(sd.to_numpy(), 1)
        risk_z = self.stop_z - self.entry_z

        trades: list[Trade] = []
        pos: dict | None = None
        for i in range(n):
            zi = zL[i]
            if zi != zi:                      # NaN warmup
                continue
            if pos is None:
                if zi <= -self.entry_z:
                    pos = {"d": 1, "z0": zi, "ei": i}
                elif zi >= self.entry_z:
                    pos = {"d": -1, "z0": zi, "ei": i}
                continue
            d = pos["d"]
            done = (zi >= -self.exit_z) if d > 0 else (zi <= self.exit_z)      # reverted
            stopped = (zi <= -self.stop_z) if d > 0 else (zi >= self.stop_z)   # diverged
            if not (done or stopped):
                continue
            r = d * (zi - pos["z0"]) / risk_z
            if cost is not None:
                risk_px = risk_z * sdL[pos["ei"]]
                if risk_px == risk_px and risk_px > 0:
                    r -= cost.r_cost(y[pos["ei"]], risk_px, (i - pos["ei"]) / bars_per_day)
            trades.append(Trade(
                entry_time=idx[pos["ei"]], exit_time=idx[i], direction=d,
                entry=float(pos["z0"]), exit=float(zi), stop_dist=risk_z, r=float(r),
                bars_held=i - pos["ei"], tag=self.name,
                exit_reason="stop" if stopped else "revert",
            ))
            pos = None
        return trades_to_frame(trades)
