"""Cross-sectional carry — long what pays you to hold it, short what charges you.

Carry is the return an asset earns if its price does not move at all: the futures
roll-down, the FX rate differential, the crypto funding rate (see
:func:`edgekit.data.fetch_funding_rates`). The strategy is deliberately dumb:
rank the universe by its current carry, go long the top fraction, short the bottom
fraction, hold until the next weekly rebalance. Its historical persistence across
asset classes is one of the best-documented premia — and its failure mode ("picking
up pennies in front of the steamroller") is the reason it lives in a market-neutral
long-short book here rather than an outright one.

Not a :class:`~edgekit.strategy.base.BaseStrategy` — a panel of weights doesn't fit
the one-position bar loop, so :meth:`Carry.backtest` is a vectorised pass sharing
its weighting machinery with :class:`~edgekit.strategy.cs_momentum.CsMomentum`.

Weight convention (documented, tested): **long-short market-neutral** — formed rows
sum to ~0 (net) with gross exposure 1. Causality: the weights row at ``t`` is the
target formed with carry observed through ``t``; the return at ``t`` accrues to
``weights.shift(1)``. Supply the ``carry`` frame already stamped at observation
time — a carry value must sit on the row where it became known, never earlier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cs_momentum import _long_short_row, _rebalance_mask


class Carry:
    """Cross-sectional carry portfolio: long the top ``top_frac`` by carry, short
    the bottom ``top_frac``, rebalanced per ``rebalance`` (default weekly)."""

    name = "carry"

    def __init__(self, top_frac: float = 0.3, rebalance: str = "W"):
        if not 0 < top_frac <= 0.5:
            raise ValueError("top_frac must be in (0, 0.5]")
        self.top_frac = top_frac
        self.rebalance = rebalance

    def backtest(self, prices: pd.DataFrame, carry: pd.DataFrame) -> dict:
        """Run the carry book on a wide close-price frame and its carry panel.

        ``prices`` and ``carry`` share columns (assets); ``carry`` is reindexed onto
        the price rows and forward-filled, so a carry observation persists until the
        next one arrives (funding/roll data is usually sparser than prices). Weights
        are formed from the carry visible on each rebalance row and held until the
        next rebalance.

        Returns ``{"weights": DataFrame, "returns": Series}``: ``weights`` rows are
        the target formed with information through that date (net ~0, gross 1 once a
        full cross-section exists); ``returns`` is the causal portfolio return
        ``(weights.shift(1) * prices.pct_change()).sum(axis=1)``, aligned to
        ``prices.index``.
        """
        px = prices.astype(float)
        cy = carry.reindex(index=px.index, columns=px.columns).ffill().astype(float)
        mask = _rebalance_mask(px.index, self.rebalance)
        W = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
        for t in px.index[mask]:
            w = _long_short_row(cy.loc[t], self.top_frac)
            if w is not None:
                W.loc[t] = w
        W = W.ffill().fillna(0.0)
        rets = px.pct_change()
        port = (W.shift(1) * rets).sum(axis=1)
        port.name = self.name
        return {"weights": W, "returns": port}
