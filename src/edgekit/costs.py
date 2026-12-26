"""Transaction-cost models and the cost-stress harness.

The repo used two cost conventions: crypto expressed cost as a *fraction of price*
(round-trip spread + per-day swap, ``CR = (0.0012, 0.0002)``), FX expressed it as
*pips*. Both live here. The decisive test is always the same: re-run at 1x/2x/3x
cost — a real edge degrades gracefully, a fake one collapses (validation gauntlet #6).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    """Fraction-of-price cost model (a crypto/CFD convention).

    ``spread_rt`` : round-trip spread as a fraction of price (0.0012 = 12 bps)
    ``swap_day``  : financing/swap per day held, as a fraction of price
    """
    spread_rt: float = 0.0012
    swap_day: float = 0.0002
    rollover_hour: int | None = None   # None: financing accrues pro rata. 0-23: a full day is charged at that UTC hour
    signed_funding: bool = False       # True: the playground engine charges the bars' own "funding" column, signed

    def r_cost(self, entry_price: float, risk_per_unit: float, days: float) -> float:
        """Cost of one round trip expressed in R (divide dollar cost by the risk unit).

        ``risk_per_unit`` is the stop distance in price units (e.g. ``2 * ATR``), the
        same denominator that converts P&L to R.
        """
        if risk_per_unit <= 0:
            return 0.0
        return (self.spread_rt * entry_price + self.swap_day * entry_price * days) / risk_per_unit

    def scaled(self, mult: float) -> CostModel:
        """A copy with both components multiplied — the cost-stress knob."""
        return CostModel(self.spread_rt * mult, self.swap_day * mult, self.rollover_hour, self.signed_funding)


@dataclass(frozen=True)
class PipCostModel:
    """Pips-based cost model (the FX/index convention, from EngineConfig)."""
    spread_pips: float = 0.5
    slippage_pips_per_side: float = 0.2
    commission_per_lot_rt: float = 3.0
    pip_value_per_lot: float = 10.0

    @property
    def cost_pips(self) -> float:
        commission_pips = self.commission_per_lot_rt / self.pip_value_per_lot
        return self.spread_pips + 2 * self.slippage_pips_per_side + commission_pips

    def scaled(self, mult: float) -> PipCostModel:
        return PipCostModel(self.spread_pips * mult, self.slippage_pips_per_side * mult,
                            self.commission_per_lot_rt * mult, self.pip_value_per_lot)


def cost_stress(run_fn: Callable[[CostModel], dict], base: CostModel | None = None,
                mults=(1.0, 2.0, 3.0)) -> dict:
    """Re-run a strategy at escalating cost and return {mult: metrics}.

    ``run_fn`` takes a :class:`CostModel` and returns a metrics dict (e.g. from
    :func:`edgekit.metrics.trade_stats`). Survivor rule of thumb: PF must stay > 1
    at 2x and 3x cost.
    """
    base = base or CostModel()
    return {mult: run_fn(base.scaled(mult)) for mult in mults}
