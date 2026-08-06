"""Optimal execution — the cost of actually getting the position on.

A backtest that assumes fills at mid is quietly long a free-liquidity option
that nobody writes. Real execution is a trade-off with exactly two sides:
trade fast and pay impact (you are the news), or trade slow and wear timing
risk (the price wanders while you wait). Everything in this module is a point
on that frontier.

:func:`almgren_chriss` solves the canonical version: minimise expected
temporary-impact cost plus ``lam`` times cost variance, which yields a
``sinh``-shaped liquidation trajectory. ``lam`` is *urgency* — risk-neutral
traders (``lam -> 0``) recover TWAP; the risk-averse front-load. The naive
schedules (:func:`twap_schedule`, :func:`vwap_schedule`) are the benchmarks
any smarter schedule must beat, and :func:`sqrt_impact` is the empirical
regularity — impact grows with the *square root* of participation, not
linearly — that decides how much size a strategy can carry before eating its
own edge (see ``metrics.capacity_estimate``).

After the fact, :func:`implementation_shortfall` (Perold) is the honest
scorecard: everything lost between the price that justified the trade and the
prices actually paid, split into delay (hesitation) and execution (impact +
spread) so you know which part of the pipeline to fix. numpy + pandas only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ACResult:
    """Almgren-Chriss solution bundle.

    ``trajectory`` — shares still held at each of the ``n+1`` schedule times
    (``trajectory[0] == x0``, ``trajectory[-1] == 0``); ``expected_cost`` —
    expected temporary-impact cost in currency; ``cost_variance`` — variance of
    that cost from price risk while inventory remains; ``kappa`` — the decay
    rate ``sqrt(lam * sigma^2 / eta)`` shaping the trajectory.
    """
    trajectory: np.ndarray
    expected_cost: float
    cost_variance: float
    kappa: float


def almgren_chriss(x0: float, t: float, n: int, sigma: float, eta: float, lam: float) -> ACResult:
    """Almgren-Chriss (2000) optimal liquidation trajectory.

    Minimises ``E[cost] + lam * Var[cost]`` for selling ``x0`` shares over
    horizon ``t`` in ``n`` slices, with linear temporary impact (coefficient
    ``eta``, cost ``eta * v`` per share at trading rate ``v``) and arithmetic
    price volatility ``sigma`` (price units per sqrt(time)). The solution is

        ``kappa = sqrt(lam * sigma^2 / eta)``
        ``x_j = x0 * sinh(kappa * (T - t_j)) / sinh(kappa * T)``

    Larger ``lam`` (or ``sigma``) means larger ``kappa`` means dump early:
    variance hurts more than impact. ``lam = 0`` recovers the risk-neutral
    straight line (TWAP).

    Parameters: ``x0`` — initial shares; ``t`` — horizon; ``n`` — number of
    equal slices; ``sigma`` — price volatility per sqrt(time-unit of ``t``);
    ``eta`` — temporary impact coefficient; ``lam`` — risk aversion (>= 0).
    Returns: :class:`ACResult`. ``expected_cost = (eta/tau) * sum(n_j^2)`` over
    slice sizes ``n_j``; ``cost_variance = sigma^2 * tau * sum(x_j^2)`` over
    post-trade holdings.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    tau = t / n
    kappa = math.sqrt(lam * sigma * sigma / eta) if lam > 0.0 else 0.0
    tj = np.linspace(0.0, t, n + 1)
    if kappa == 0.0:
        x = x0 * (1.0 - tj / t)
    else:
        x = x0 * np.sinh(kappa * (t - tj)) / np.sinh(kappa * t)
    trades = -np.diff(x)                                     # shares sold per slice, sum to x0
    expected_cost = float(eta / tau * np.sum(trades ** 2))
    cost_variance = float(sigma ** 2 * tau * np.sum(x[1:] ** 2))
    return ACResult(trajectory=x, expected_cost=expected_cost,
                    cost_variance=cost_variance, kappa=float(kappa))


def sqrt_impact(q: float, adv: float, sigma_daily: float, c: float = 1.0) -> float:
    """Square-root market impact: ``c * sigma_daily * sqrt(q / adv)``, as a return fraction.

    The most robust empirical law in execution: trading a fraction ``q/adv``
    of average daily volume moves the price by about one daily vol times the
    square root of that participation. Concave — the tenth lot is cheaper than
    the first — which is why capacity dies slowly, then suddenly.

    Parameters: ``q`` — order size (shares/contracts); ``adv`` — average daily
    volume in the same units; ``sigma_daily`` — daily return volatility
    (fraction); ``c`` — liquidity coefficient, empirically O(1).
    Returns: expected impact as a positive return fraction (e.g. 0.001 = 10 bps).
    """
    return float(c * sigma_daily * math.sqrt(q / adv))


def twap_schedule(qty: float, n: int) -> np.ndarray:
    """Time-weighted schedule: ``qty`` split into ``n`` equal child orders.

    The zero-information benchmark — right when you know nothing about intraday
    volume or urgency, and the yardstick every cleverer schedule is judged by.
    Returns an array of length ``n`` summing to ``qty``.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    return np.full(n, float(qty) / n)


def vwap_schedule(qty: float, volume_profile) -> np.ndarray:
    """Volume-weighted schedule: child orders proportional to an expected volume profile.

    Trade when everyone else does, so your participation rate — and thus your
    impact — stays flat. Only as good as the profile; a stale profile is TWAP
    with extra steps.

    Parameters: ``qty`` — total quantity; ``volume_profile`` — array-like of
    non-negative expected volumes per slice (any scale, only proportions matter).
    Returns: array shaped like ``volume_profile`` summing to ``qty``.
    """
    prof = np.asarray(volume_profile, dtype=float)
    total = prof.sum()
    if total <= 0:
        raise ValueError("volume_profile must have positive total volume")
    return float(qty) * prof / total


def implementation_shortfall(decision_price, fill_prices, fill_qtys, side: int = 1,
                             arrival_price: float | None = None) -> dict:
    """Perold's implementation shortfall, in basis points of the decision price.

    The all-in gap between the paper trade and the real one, decomposed so
    blame lands in the right place:

      - ``delay_bps``     — decision to arrival: the cost of hesitating.
      - ``execution_bps`` — arrival to average fill: spread + impact, the desk's problem.
      - ``total_bps``     — ``delay_bps + execution_bps`` exactly.

    Signs follow ``side`` (+1 buy, -1 sell): positive numbers are always *cost*.
    A buy filled above the decision price and a sell filled below it both come
    out positive.

    Parameters: ``decision_price`` — price when the trade was decided;
    ``fill_prices``, ``fill_qtys`` — parallel array-likes of fills;
    ``side`` — +1 buy / -1 sell; ``arrival_price`` — price when the order hit
    the market (defaults to ``decision_price``, collapsing delay to 0).
    Returns: ``{"total_bps", "delay_bps", "execution_bps", "avg_fill"}``.
    """
    p = np.asarray(fill_prices, dtype=float)
    q = np.asarray(fill_qtys, dtype=float)
    if p.shape != q.shape or p.size == 0:
        raise ValueError("fill_prices and fill_qtys must be non-empty and the same shape")
    d = float(decision_price)
    a = d if arrival_price is None else float(arrival_price)
    avg_fill = float(np.sum(p * q) / np.sum(q))
    delay = side * (a - d) / d * 1e4
    execution = side * (avg_fill - a) / d * 1e4
    return {"total_bps": float(delay + execution), "delay_bps": float(delay),
            "execution_bps": float(execution), "avg_fill": avg_fill}
