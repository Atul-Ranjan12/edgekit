"""Strategy templates — small, illustrative strategies expressed against the causal
:class:`edgekit.engine.Strategy` interface.

Every strategy is a :class:`~edgekit.strategy.base.BaseStrategy`: ``prepare`` builds the
lagged indicator arrays, ``entry``/``exit`` make the per-bar decisions, and ``.backtest``
runs the R-multiple bar loop. These are generic, textbook demos meant to exercise the
engine and the validation gauntlet — not tuned edges. Bring your own strategy by
subclassing ``BaseStrategy``.
"""
from __future__ import annotations

from .base import BaseStrategy
from .bollinger import BollingerRevert
from .carry import Carry
from .cs_momentum import CsMomentum
from .hawkes_breakout import HawkesBreakout
from .orb import ORB
from .pairs import PairsCoint
from .sma_cross import SmaCross

__all__ = [
    "BaseStrategy",
    "BollingerRevert",
    "Carry",
    "CsMomentum",
    "HawkesBreakout",
    "ORB",
    "PairsCoint",
    "SmaCross",
]
