"""Backtest engines — the bar loop that research scripts otherwise re-hand-roll.

Two engines, two jobs:

  :func:`run_bar_loop` — the workhorse. One position at a time, gap-aware
  fills, pessimistic stops, trailing-channel exits, cost charged in R. Strategy-driven
  via the :class:`Strategy` interface. Returns a trade DataFrame priced in R. This is
  what the strategy templates use and what the gauntlet consumes.

  :func:`run_backtest` — the prop-firm engine. Fixed reward:risk brackets, next-open
  fills, EOD flatten, daily-loss cap, overall circuit breaker — for simulating a
  strategy under prop-firm (e.g. FTMO/BrightFunded) account rules.

Both obey the no-look-ahead contract: a strategy sees bars up to and including the
closed bar ``i``; fills happen at the OPEN of the next bar (or gap-aware at bar i).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from .core import Signal, Trade, as_ohlc, trades_to_frame
from .costs import CostModel, PipCostModel

# ================================================================================
# Generic R-multiple engine (the workhorse)
# ================================================================================

@dataclass
class EntryIntent:
    """A strategy's entry decision on bar i.

    ``direction`` : +1 / -1
    ``level``     : the price the signal triggers at (breakout level); the engine
                    fills gap-aware at ``max(level, open)`` for longs so a gap-through
                    fills at the open, never the stale level.
    ``stop_dist`` : stop distance in price units — the R denominator.
    ``size``      : optional position size as a multiple of one unit of risk (default 1). Read by the
                    playground engine; the result of the trade in R is multiplied by it.
    ``no_stop``   : optional. True makes ``stop_dist`` only the unit R is measured in (a volatility unit, for
                    strategies that exit on time or signal): the playground engine then places no stop order.
    """
    direction: int
    level: float
    stop_dist: float
    size: float = 1.0
    no_stop: bool = False


@runtime_checkable
class Strategy(Protocol):
    """The research-strategy interface consumed by :func:`run_bar_loop`.

    ``prepare`` precomputes indicator arrays once (the ``prep``/``P`` dict pattern).
    ``entry``   returns an :class:`EntryIntent` or None when flat on bar i.
    ``exit``    returns an exit price or None when in a position on bar i.
    Implementations live in :mod:`edgekit.strategy`.
    """
    name: str

    def prepare(self, bars: pd.DataFrame) -> dict: ...
    def entry(self, bars: pd.DataFrame, P: dict, i: int) -> EntryIntent | None: ...
    def exit(self, bars: pd.DataFrame, P: dict, pos: dict, i: int) -> float | None: ...


def run_bar_loop(bars: pd.DataFrame, strategy: Strategy, cost: CostModel | None = None,
                 warmup: int = 210, bars_per_day: float = 6.0) -> pd.DataFrame:
    """Run a :class:`Strategy` bar-by-bar, one position at a time.

    Returns a trade DataFrame (see :func:`edgekit.core.trades_to_frame`): one row per
    closed trade with net R in ``r``, exit date in ``date``, ``dir`` and ``bars_held``.
    ``bars_per_day`` converts hold-in-bars to days for the swap cost (H4 = 6/day).
    """
    bars = as_ohlc(bars)
    cost = cost or CostModel()
    o = bars["open"].to_numpy(float)
    idx = bars.index
    n = len(bars)
    P = strategy.prepare(bars)
    trades: list[Trade] = []
    pos: dict | None = None

    for i in range(warmup, n):
        if pos is None:
            intent = strategy.entry(bars, P, i)
            if intent is None or intent.direction == 0:
                continue
            d = intent.direction
            rpx = intent.stop_dist
            if not np.isfinite(rpx) or rpx <= 0:
                continue
            # gap-aware fill: worse of signal level vs actual open
            e0 = max(intent.level, o[i]) if d > 0 else min(intent.level, o[i])
            pos = {"d": d, "e": e0, "stop": e0 - d * rpx, "rpx": rpx, "ei": i}
        else:
            ex = strategy.exit(bars, P, pos, i)
            if ex is not None:
                d = pos["d"]
                days = (i - pos["ei"]) / bars_per_day
                gross = d * (ex - pos["e"]) / pos["rpx"]
                r = gross - cost.r_cost(pos["e"], pos["rpx"], days)
                trades.append(Trade(
                    entry_time=idx[pos["ei"]], exit_time=idx[i], direction=d,
                    entry=pos["e"], exit=ex, stop_dist=pos["rpx"], r=float(r),
                    bars_held=i - pos["ei"], tag=getattr(strategy, "name", ""),
                ))
                pos = None
    return trades_to_frame(trades)


def fill_entry(level: float, open_price: float, direction: int) -> float:
    """Gap-aware entry fill: a long entering on a gap-up fills at the open, not the
    stale breakout level."""
    return max(level, open_price) if direction > 0 else min(level, open_price)


def fill_stop(stop: float, open_price: float, direction: int) -> float:
    """Pessimistic stop fill: a gap-through the stop fills at the worse of stop/open."""
    return min(stop, open_price) if direction > 0 else max(stop, open_price)


# ================================================================================
# Prop-firm bracket engine (ported from gbpbot/backtest.py)
# ================================================================================

@dataclass
class EngineConfig:
    """Config for the fixed-RR prop-firm engine."""
    cost: PipCostModel = field(default_factory=PipCostModel)
    lots: float = 1.0
    rr: float = 3.0                      # TP distance = rr * stop distance
    min_stop_pips: float = 3.0
    max_stop_pips: float = 40.0
    account_size: float = 100_000.0
    daily_loss_cap_pct: float = 4.0
    overall_loss_cap_pct: float = 8.0
    eod_hour_utc: int = 21
    warmup_bars: int = 100
    pip: float = 1e-4

    @property
    def pip_usd(self) -> float:
        return self.cost.pip_value_per_lot * self.lots


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series
    config: EngineConfig
    ambiguous_bars: int
    halted_days: list = field(default_factory=list)
    overall_halt_at: str | None = None


# A bracket strategy is f(df, i) -> Signal | None, polled on closed bar i when flat.
BracketStrategy = Callable[[pd.DataFrame, int], Signal | None]


def run_backtest(df: pd.DataFrame, strategy: BracketStrategy,
                 cfg: EngineConfig | None = None) -> BacktestResult:
    """Event-driven fixed-RR engine with prop-firm safety rails.

    Fills a signal at the next bar's open; TP = ``rr * stop``; if a bar touches both
    SL and TP it counts as SL (pessimistic). Enforces an EOD flatten, a per-day loss
    cap (no new entries once breached), and an overall equity floor circuit breaker.
    """
    cfg = cfg or EngineConfig()
    df = as_ohlc(df)
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    times = df.index
    PIP = cfg.pip
    cost_pips = cfg.cost.cost_pips

    daily_cap_usd = cfg.account_size * cfg.daily_loss_cap_pct / 100.0
    equity_floor = cfg.account_size * (1 - cfg.overall_loss_cap_pct / 100.0)

    realized = 0.0
    daily_realized: dict = {}
    halted_days: list = []
    overall_halt_at: str | None = None
    ambiguous = 0
    pos: dict | None = None
    pending: Signal | None = None
    trades = []
    equity = np.full(len(df), np.nan)

    def close_trade(i, exit_price, reason):
        nonlocal realized, pos
        pips = pos["direction"] * (exit_price - pos["entry"]) / PIP - cost_pips
        usd = pips * cfg.pip_usd
        realized += usd
        day = times[i].date()
        daily_realized[day] = daily_realized.get(day, 0.0) + usd
        trades.append({
            "entry_time": pos["entry_time"], "exit_time": times[i],
            "direction": pos["direction"], "entry": pos["entry"], "exit": exit_price,
            "stop_pips": pos["stop_pips"], "pips": pips, "usd": usd,
            "r": pips / pos["stop_pips"] if pos["stop_pips"] else np.nan,
            "bars_held": i - pos["entry_index"], "tag": pos["tag"], "exit_reason": reason,
        })
        pos = None

    for i in range(cfg.warmup_bars, len(df)):
        t = times[i]
        day = t.date()

        if pending is not None and pos is None and overall_halt_at is None:
            stop_pips = float(np.clip(pending.stop_dist, cfg.min_stop_pips, cfg.max_stop_pips))
            entry = o[i]
            d = pending.direction
            pos = {"direction": d, "entry": entry, "sl": entry - d * stop_pips * PIP,
                   "tp": entry + d * cfg.rr * stop_pips * PIP, "stop_pips": stop_pips,
                   "tag": pending.tag, "entry_time": t, "entry_index": i}
        pending = None

        if pos is not None:
            if t.hour >= cfg.eod_hour_utc or day != pos["entry_time"].date():
                close_trade(i, o[i], "eod")
            else:
                hit_sl = l[i] <= pos["sl"] if pos["direction"] == 1 else h[i] >= pos["sl"]
                hit_tp = h[i] >= pos["tp"] if pos["direction"] == 1 else l[i] <= pos["tp"]
                if hit_sl and hit_tp:
                    ambiguous += 1
                    close_trade(i, pos["sl"], "sl_ambiguous")
                elif hit_sl:
                    close_trade(i, pos["sl"], "sl")
                elif hit_tp:
                    close_trade(i, pos["tp"], "tp")

        floating = pos["direction"] * (c[i] - pos["entry"]) / PIP * cfg.pip_usd if pos else 0.0
        equity[i] = cfg.account_size + realized + floating
        if equity[i] <= equity_floor and overall_halt_at is None:
            overall_halt_at = str(t)
            if pos is not None:
                close_trade(i, c[i], "overall_halt")
                equity[i] = cfg.account_size + realized

        if pos is None and overall_halt_at is None and i + 1 < len(df):
            day_blocked = daily_realized.get(day, 0.0) <= -daily_cap_usd
            if day_blocked and (not halted_days or halted_days[-1] != str(day)):
                halted_days.append(str(day))
            fill_ok = times[i + 1].hour < cfg.eod_hour_utc and times[i + 1].date() == day
            if not day_blocked and t.hour < cfg.eod_hour_utc and fill_ok:
                sig = strategy(df, i)
                if sig is not None and sig.direction in (1, -1):
                    pending = sig

    if pos is not None:
        close_trade(len(df) - 1, c[-1], "end_of_data")
        equity[-1] = cfg.account_size + realized

    trades_df = pd.DataFrame(trades)
    equity_series = pd.Series(equity, index=times, name="equity").dropna()
    return BacktestResult(trades=trades_df, equity=equity_series, config=cfg,
                          ambiguous_bars=ambiguous, halted_days=halted_days,
                          overall_halt_at=overall_halt_at)
