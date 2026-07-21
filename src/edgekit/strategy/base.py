"""The strategy base class — the ``prep``/``P``/bar-loop pattern that every research
script re-hand-rolled, lifted into one ABC that satisfies :class:`edgekit.engine.Strategy`.

A concrete strategy supplies three things and nothing else:

  - :meth:`prepare` — precompute the indicator arrays *once* (the ``P`` dict). Every
    array must be causal: :func:`edgekit.core.lag` it here so the entry/exit logic can
    read ``arr[i]`` freely without reading the future.
  - :meth:`entry`   — on a flat bar ``i``, return an :class:`~edgekit.engine.EntryIntent`
    (direction, breakout level, stop distance) or ``None``.
  - :meth:`exit`    — while in a position on bar ``i``, return an exit price or ``None``.

The engine (:func:`edgekit.engine.run_bar_loop`) does the position bookkeeping, the
gap-aware fills and the cost charge in R. :meth:`backtest` is the one-liner that wires a
strategy to it, so callers write ``SmaCross().backtest(bars)`` and get a trade frame.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from ..costs import CostModel
from ..engine import EntryIntent, run_bar_loop


class BaseStrategy(ABC):
    """ABC implementing the :class:`edgekit.engine.Strategy` protocol.

    Subclasses set ``name`` and implement :meth:`prepare`/:meth:`entry`/:meth:`exit`.
    Tunable parameters belong in ``__init__`` (never hard-coded in the loop) so the
    validation gauntlet can sweep them.
    """

    name: str = "base"

    @abstractmethod
    def prepare(self, bars: pd.DataFrame) -> dict:
        """Precompute causal indicator arrays and return them as the ``P`` dict."""

    @abstractmethod
    def entry(self, bars: pd.DataFrame, P: dict, i: int) -> EntryIntent | None:
        """Entry decision on flat bar ``i`` — an :class:`EntryIntent` or ``None``."""

    @abstractmethod
    def exit(self, bars: pd.DataFrame, P: dict, pos: dict, i: int) -> float | None:
        """Exit price on in-position bar ``i`` — a price or ``None`` to hold."""

    def backtest(self, bars: pd.DataFrame, cost: CostModel | None = None,
                 warmup: int = 210, bars_per_day: float = 6.0) -> pd.DataFrame:
        """Run this strategy through :func:`edgekit.engine.run_bar_loop`.

        Returns the canonical trade DataFrame priced in R. ``bars_per_day`` (H4 = 6)
        converts hold-in-bars to days for the swap component of the cost model; the
        default cost is a fraction-of-price convention (12 bps round-trip + 2 bps/day).
        """
        return run_bar_loop(bars, self, cost, warmup, bars_per_day)
