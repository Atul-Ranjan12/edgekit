"""The playground harness — a hardened runner for *untrusted* strategy code.

The browser playground runs strategies written by strangers and by language models. Both
make the same mistakes a tired researcher makes: they read the bar they are trading on,
fill at prices that never traded, forget the stop, and stop testing the moment a number
looks good. :func:`edgekit.engine.run_bar_loop` trusts the strategy; this module does not.

What it adds on top of the library:

  - :func:`simulate`     — the same Strategy interface, but the engine owns the stop, refuses
    fills outside the bar's range, charges entry-bar stop-outs, and marks to market.
  - :func:`audit`        — proves causality by *re-running the past without the future*:
    indicator arrays are recomputed on truncated history, and individual fills are replayed
    on a bar that has only traded as far as the fill price.
  - the gauntlet    — one function per gate, each returning pass / warn / fail with the
    numbers behind it, plus :func:`verdict` which refuses to average failures away.
  - :func:`holdout`      — the single look at sealed data, judged against what development
    data said to expect.

Everything returns plain JSON-able dicts. numpy + pandas only, so it runs in Pyodide.
"""
from __future__ import annotations

import inspect
import math

import numpy as np
import pandas as pd

from .core import as_ohlc, bootstrap_rng
from .costs import CostModel
from .engine import EntryIntent
from .factors import newey_west_se
from .metrics import max_drawdown, profit_factor, sharpe
from .strategy.base import BaseStrategy
from .validation import (
    deflated_sharpe,
    expected_max_sharpe,
    haircut_sharpe,
    lo_annualisation,
    min_track_record,
    optimal_block_length,
    pbo_cscv,
    permute_ohlc,
    stationary_bootstrap,
)

__all__ = [
    "StrategyError", "load_strategy", "strategy_params", "build", "make_bars", "simulate",
    "summarize", "backtest", "anatomy", "audit", "gate_sample", "gate_costs", "gate_consistency",
    "gate_beta", "sweep_grid", "sweep_point", "gate_plateau", "perm_batch", "gate_permutation",
    "gate_deflated", "gate_transfer", "verdict", "holdout",
    "entry_profile", "random_twin", "random_batch", "gate_random",
    "regimes", "compare_change", "RULES", "gauntlet_rules",
    "edge_confidence", "breakeven_cost", "execution_stress", "daily_point", "overfit_matrix",
    "overfit_probability", "signal_study", "vol_target", "vol_target_report", "ensemble_report", "book_weights",
]

WARMUP = 210
DAY = 86_400.0


# The pass marks of the gauntlet. Each can be changed; the defaults are the house rules.
# (name: default, lowest allowed, highest allowed)
_RULE_SPEC: dict[str, tuple[float, float, float]] = {
    "min_trades_fail": (30, 5, 1000),          # fewer trades than this: nothing can be said
    "min_trades_pass": (100, 10, 5000),        # fewer than this: a warning
    "cost_fail_mult": (2.0, 1.0, 5.0),         # must stay profitable at this multiple of the cost
    "cost_warn_mult": (3.0, 1.0, 10.0),        # a warning if it dies at this multiple
    "min_cost_bps": (5.0, 0.5, 50.0),          # refuse to judge at a round-trip cost below this
    "wf_blocks": (6, 3, 12),                   # how many time blocks the history is cut into
    "wf_fail_below": (4, 1, 12),               # fail when fewer blocks than this made money
    "wf_pass_from": (5, 1, 12),                # pass from this many profitable blocks
    "alpha_t_pass": (2.0, 1.0, 4.0),           # t-statistic of the return left after market exposure
    "alpha_t_warn": (1.3, 0.5, 4.0),
    "plateau_profitable_fail": (0.7, 0.3, 1.0),   # share of neighbouring settings that must stay profitable
    "plateau_profitable_pass": (0.9, 0.3, 1.0),
    "plateau_keep_fail": (0.4, 0.1, 1.0),         # neighbours' median Sharpe as a share of the chosen point
    "plateau_keep_pass": (0.65, 0.1, 1.0),
    "perm_p_fail": (0.05, 0.005, 0.2),         # permutation p-value: fail at or above this
    "perm_p_pass": (0.01, 0.001, 0.2),         # pass below this, a warning in between
    "random_p_pass": (0.05, 0.005, 0.2),       # random-entry control
    "random_p_warn": (0.15, 0.01, 0.5),
    "dsr_pass": (0.95, 0.5, 0.999),            # deflated Sharpe probability
    "dsr_warn": (0.80, 0.3, 0.999),
    "transfer_share": (0.5, 0.0, 1.0),         # share of other markets that must be profitable untouched
    "transfer_min_sharpe": (0.25, 0.0, 2.0),   # ... and "profitable" means at least this Sharpe, not a hair above zero
}
RULES: dict[str, float] = {k: v[0] for k, v in _RULE_SPEC.items()}


def gauntlet_rules(rules: dict | None = None) -> dict:
    """The pass marks in force: the defaults with any overrides, each kept inside a sane range.

    Loosening a rule does not make a strategy better, it makes the test easier; every gate
    reports the marks it used so a result can never be read without them.
    """
    out = dict(RULES)
    for k, v in (rules or {}).items():
        if k not in _RULE_SPEC:
            raise StrategyError(f"Unknown gauntlet rule '{k}'. Rules: {', '.join(RULES)}.")
        _, lo, hi = _RULE_SPEC[k]
        x = float(v)
        if not math.isfinite(x):
            raise StrategyError(f"Gauntlet rule '{k}' must be a number.")
        out[k] = min(max(x, lo), hi)
    for a, b in (("min_trades_fail", "min_trades_pass"), ("alpha_t_warn", "alpha_t_pass"), ("dsr_warn", "dsr_pass"),
                 ("plateau_profitable_fail", "plateau_profitable_pass"), ("plateau_keep_fail", "plateau_keep_pass"),
                 ("perm_p_pass", "perm_p_fail"), ("random_p_pass", "random_p_warn"), ("cost_fail_mult", "cost_warn_mult"),  # noqa: E501
                 ("wf_fail_below", "wf_pass_from")):
        out[b] = max(out[a], out[b])                       # keep each pair in order
    out["wf_blocks"] = int(round(out["wf_blocks"]))
    out["wf_pass_from"] = min(out["wf_pass_from"], out["wf_blocks"])
    out["wf_fail_below"] = min(out["wf_fail_below"], out["wf_pass_from"])
    return out


def _custom(R: dict) -> dict:
    """The rules that differ from the house defaults, for the record."""
    return {k: R[k] for k in RULES if abs(R[k] - RULES[k]) > 1e-12}


class StrategyError(ValueError):
    """Strategy code that cannot be run — the message is written for whoever wrote it."""


# --------------------------------------------------------------------------- #
# loading strategy code
# --------------------------------------------------------------------------- #
def load_strategy(code: str) -> type[BaseStrategy]:
    """Execute strategy source and return the one BaseStrategy subclass it defines."""
    ns: dict = {"__name__": "strategy"}
    exec(compile(code, "strategy.py", "exec"), ns)  # noqa: S102 — sandboxed by the caller
    found = [v for v in ns.values()
             if isinstance(v, type) and issubclass(v, BaseStrategy) and v.__module__ == "strategy"]
    if not found:
        raise StrategyError("No strategy found. Define one class that subclasses ek.strategy.BaseStrategy.")
    leaves = [c for c in found if not any(c is not d and issubclass(d, c) for d in found)]
    if len(leaves) > 1:
        raise StrategyError(f"Found {len(leaves)} strategies ({', '.join(c.__name__ for c in leaves)}). "
                            "Keep exactly one per file.")
    cls = leaves[0]
    missing = sorted(getattr(cls, "__abstractmethods__", ()))
    if missing:
        raise StrategyError(f"{cls.__name__} is missing: {', '.join(m + '()' for m in missing)}")
    return cls


def strategy_params(cls: type) -> dict:
    """Tunable parameters = the keyword defaults of __init__ (numbers, bools, strings)."""
    if cls.__init__ is object.__init__:
        return {}
    out = {}
    for name, p in inspect.signature(cls.__init__).parameters.items():
        if name == "self" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.default is p.empty:
            raise StrategyError(f"Parameter '{name}' needs a default value so the gauntlet can sweep it.")
        if isinstance(p.default, (bool, int, float, str)):
            out[name] = p.default
    return out


def build(cls: type, params: dict | None = None) -> BaseStrategy:
    """Instantiate with overrides, keeping integer parameters integers."""
    base = strategy_params(cls)
    kw = {}
    for k, v in (params or {}).items():
        if k not in base:
            raise StrategyError(f"Unknown parameter '{k}'. This strategy has: {', '.join(base) or 'none'}.")
        kw[k] = int(round(v)) if type(base[k]) is int else v
    return cls(**kw)


def make_bars(t_ms, o, h, l, c, v=None, buy=None, trades=None) -> pd.DataFrame:
    """Build the OHLC frame from raw columns (epoch milliseconds, UTC).

    With ``buy`` (buy-aggressor volume per bar) the frame also carries order flow:
    ``buy_volume``, ``sell_volume`` and ``delta``. ``trades`` is the number of trades in the bar.
    CVD is left out on purpose: it is a running sum, so strategies take it from
    ``edgekit.orderflow.cvd(bars)`` and it stays right when the bars are shuffled.
    """
    idx = pd.DatetimeIndex(np.asarray(t_ms, "float64").astype("int64").astype("datetime64[ms]")).as_unit("ns")
    d = {"open": o, "high": h, "low": l, "close": c}
    if v is not None:
        d["volume"] = v
        if buy is not None and len(buy) == len(v):
            vol, b = np.array(v, float), np.array(buy, float)
            d["buy_volume"], d["sell_volume"], d["delta"] = b, vol - b, 2.0 * b - vol
    if trades is not None and len(trades) == len(c):
        d["trades"] = trades
    return as_ohlc(pd.DataFrame({k: np.array(x, float) for k, x in d.items()}, index=idx))


def _step_seconds(index: pd.DatetimeIndex) -> float:
    if len(index) < 3:
        return DAY
    return float(np.median(np.diff(index.as_unit("ns").asi8))) / 1e9


# --------------------------------------------------------------------------- #
# the engine
# --------------------------------------------------------------------------- #
def _fill(intent, o, h, l):
    """Gap-aware entry fill, or None when the level never traded on this bar."""
    d, lvl = (1 if intent.direction > 0 else -1), float(intent.level)
    if not math.isfinite(lvl):
        return None
    if (d > 0 and lvl > h) or (d < 0 and lvl < l):
        return None
    return max(lvl, o) if d > 0 else min(lvl, o)


def _same(a, b):
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1e-12)


def simulate(bars: pd.DataFrame, strat: BaseStrategy, cost: CostModel | None = None,
             warmup: int = WARMUP, P: dict | None = None) -> dict:
    """Run a strategy bar by bar with fills it cannot cheat.

    Same contract as :func:`edgekit.engine.run_bar_loop`, with four differences:

    1. ``level`` behaves as a real stop/market order: no trade if the bar never reached it.
    2. The engine enforces ``pos["stop"]`` itself, before asking the strategy to exit.
       Moving ``pos["stop"]`` inside ``exit`` therefore trails from the *next* bar.
    3. When the entry bar also touches the stop, bar data cannot say which came first. An
       entry at the open is certain: the whole bar came after it, so it is a loss. An entry
       inside the bar is settled by the usual reading of a bar: one that closed against the
       trade went to the entry first and the stop afterwards (a loss); one that closed with
       the trade went to its far end first and reached the entry on the way back (still
       open). A bar that closed where it opened is booked as a loss. The "unclear" count in
       the result is the number of trades this reading kept alive.
    4. Equity is marked to market every bar. Exit-booked equity hides the drawdown of
       positions that are still open.
    """
    cost = cost or CostModel()
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(bars)
    per_day = DAY / _step_seconds(bars.index)
    roll = None
    if getattr(cost, "rollover_hour", None) is not None:        # financing charged as whole days at a rollover hour
        ts = bars.index.as_unit("ns").asi8 / 1e9
        roll = np.floor((ts - float(cost.rollover_hour) * 3600.0) / DAY)

    def held(a, b):
        return (b - a) / per_day if roll is None else float(roll[b] - roll[a])
    fcum = None
    if getattr(cost, "signed_funding", False):      # funding as it was paid: longs pay a positive rate, shorts receive
        if "funding" not in bars.columns:           # it. Replaces the flat per-day charge.
            raise StrategyError("Signed funding needs a funding column in the bars (perp data fetched with funding).")
        fcum = np.cumsum(np.nan_to_num(bars["funding"].to_numpy(float)))

    def fee_r(q, i):
        """Round trip plus financing from the entry bar to bar i, in R of one full unit."""
        if fcum is None:
            return cost.r_cost(q["e"], q["rpx"], held(q["ei"], i))
        return (cost.spread_rt + q["d"] * (fcum[i] - fcum[q["ei"]])) * q["e"] / q["rpx"]
    if P is None:
        P = strat.prepare(bars)
    if not isinstance(P, dict):
        raise StrategyError("prepare() must return a dict of indicator arrays.")
    trades: list[dict] = []
    mtm = np.zeros(n)
    realized = 0.0
    in_market = 0
    unfilled = bad_exit = unclear = 0
    pos = None

    def close(i, px, reason):
        nonlocal realized, pos
        z = pos["size"]
        gross = z * pos["d"] * (px - pos["e"]) / pos["rpx"]
        fee = z * fee_r(pos, i)
        trades.append({"ei": pos["ei"], "xi": i, "dir": pos["d"], "entry": pos["e"], "exit": px,
                       "stop_dist": pos["rpx"], "stop0": pos["e"] - pos["d"] * pos["rpx"], "gross": gross, "cost": fee,
                       "r": gross - fee, "level": pos["level"], "reason": reason,
                       **({"size": z} if z != 1.0 else {}), **({"no_stop": True} if pos["free"] else {})})
        realized += gross - fee
        pos = None

    for i in range(min(warmup, n), n):
        if pos is None:
            intent = strat.entry(bars, P, i)
            if intent is not None and intent.direction != 0:
                rpx = float(intent.stop_dist)
                if math.isfinite(rpx) and rpx > 0:
                    e = _fill(intent, o[i], h[i], l[i])
                    if e is None:
                        unfilled += 1
                    else:
                        d = 1 if intent.direction > 0 else -1
                        z = getattr(intent, "size", 1.0)
                        z = float(z) if isinstance(z, (int, float)) and math.isfinite(z) and z > 0 else 1.0
                        free = bool(getattr(intent, "no_stop", False))
                        pos = {"d": d, "e": e, "stop": -d * math.inf if free else e - d * rpx, "rpx": rpx, "ei": i,
                               "level": float(intent.level), "size": z, "free": free}
                        in_market += 1
                        hit = l[i] <= pos["stop"] if d > 0 else h[i] >= pos["stop"]
                        if hit and not _same(pos["level"], c[i]):
                            against = c[i] <= o[i] if d > 0 else c[i] >= o[i]
                            if _same(e, o[i]) or against:
                                close(i, pos["stop"], "stop (entry bar)")
                            else:
                                unclear += 1
        else:
            in_market += 1
            d, stop = pos["d"], pos["stop"]
            if (l[i] <= stop) if d > 0 else (h[i] >= stop):
                close(i, min(stop, o[i]) if d > 0 else max(stop, o[i]), "stop")
            else:
                ex = strat.exit(bars, P, pos, i)
                if ex is not None and math.isfinite(ex):
                    ex = float(ex)
                    if ex > h[i] * (1 + 1e-9) or ex < l[i] * (1 - 1e-9):
                        bad_exit += 1
                        ex = float(np.clip(ex, l[i], h[i]))
                    close(i, ex, "signal")
        mtm[i] = realized
        if pos is not None:
            mtm[i] += pos["size"] * (pos["d"] * (c[i] - pos["e"]) / pos["rpx"] - fee_r(pos, i))
    if pos is not None:
        close(n - 1, c[-1], "end of data")
        mtm[-1] = realized
    return {"trades": trades, "mtm": mtm, "P": P, "unfilled": unfilled, "bad_exit": bad_exit, "unclear": unclear,
            "exposure": in_market / max(n - warmup, 1), "warmup": min(warmup, n)}


def _daily(sim: dict, bars: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Daily marked-to-market P&L in R, and the asset's daily log return, aligned."""
    w = sim["warmup"]
    idx = bars.index[w:]
    if len(idx) == 0:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    day = idx.normalize()
    eq = pd.Series(sim["mtm"][w:], index=idx).groupby(day).last()
    px = pd.Series(np.log(bars["close"].to_numpy(float)[w:]), index=idx).groupby(day).last()
    return eq.diff().fillna(eq.iloc[0]), px.diff().fillna(0.0)


def _pf(r):
    v = profit_factor(r) if len(r) else 0.0
    return None if not math.isfinite(v) else float(v)


def _side(r):
    r = np.asarray(r, float)
    return {"n": int(len(r)), "ev": float(r.mean()) if len(r) else 0.0, "pf": _pf(r), "total": float(r.sum())}


def _ppy(daily) -> float:
    """Trading days in a year for this market: 365 when it trades every day, 252 when it closes at weekends."""
    idx = getattr(daily, "index", None)
    if idx is None or len(idx) < 30:
        return 365.0
    span = (idx[-1] - idx[0]).total_seconds() / DAY
    return 365.0 if span <= 0 or len(idx) / span > 0.85 else 252.0


def summarize(sim: dict, bars: pd.DataFrame) -> dict:
    """Headline statistics, all net of cost and in R. Drawdown is marked to market."""
    tr = sim["trades"]
    r = np.array([t["r"] for t in tr], float)
    g = np.array([t["gross"] for t in tr], float)
    d = np.array([t["dir"] for t in tr], int)
    daily, mkt = _daily(sim, bars)
    w = sim["warmup"]
    years = max((bars.index[-1] - bars.index[w]).total_seconds() / (365.25 * DAY), 1e-9) if len(bars) > w else 1e-9
    mdd = max_drawdown(np.concatenate([[0.0], sim["mtm"][w:]]))
    booked = max_drawdown(np.concatenate([[0.0], np.cumsum(r)])) if len(r) else 0.0
    ann = float(r.sum() / years)
    c = bars["close"].to_numpy(float)
    bh = c[w:] / c[w] if len(c) > w else np.ones(1)
    return {
        "n": int(len(r)), "years": float(years), "per_year": float(len(r) / years),
        "total_r": float(r.sum()), "ev_r": float(r.mean()) if len(r) else 0.0,
        "gross_ev_r": float(g.mean()) if len(r) else 0.0,
        "win_rate": float((r > 0).mean()) if len(r) else 0.0, "pf": _pf(r),
        "avg_win": float(r[r > 0].mean()) if (r > 0).any() else 0.0,
        "avg_loss": float(r[r <= 0].mean()) if (r <= 0).any() else 0.0,
        "sharpe": sharpe(daily.to_numpy(), _ppy(daily)), "ann_r": ann,
        "max_dd_r": float(mdd), "booked_dd_r": float(booked), "mar": float(ann / mdd) if mdd > 0 else 0.0,
        "avg_bars": float(np.mean([t["xi"] - t["ei"] for t in tr])) if tr else 0.0,
        "exposure": float(sim["exposure"]), "unfilled": int(sim["unfilled"]), "bad_exit": int(sim["bad_exit"]),
        "entry_bar_unclear": int(sim.get("unclear", 0)),
        "long": _side(r[d > 0]), "short": _side(r[d < 0]),
        "hold_return": float(bh[-1] - 1), "hold_sharpe": sharpe(mkt.to_numpy(), _ppy(mkt)),
        "hold_dd": float((1 - bh / np.maximum.accumulate(bh)).max()),
    }


def _by_year(tr, bars):
    out: dict[int, list] = {}
    for t in tr:
        out.setdefault(int(bars.index[t["xi"]].year), []).append(t["r"])
    return [{"year": y, **_side(v)} for y, v in sorted(out.items())]


def _notes(s: dict) -> list[str]:
    """Plain-language reading of a result. Each note names the likeliest explanation."""
    out = []
    if s["n"] == 0:
        return ["No trades. Check the entry condition, NaN guards and warm-up length."]
    if s["unfilled"] > 5 * s["n"] and s["n"] < 30:
        out.append(f"{s['unfilled']} orders never filled: the bar did not reach the level.")
    if s["bad_exit"]:
        out.append(f"{s['bad_exit']} exits asked for a price the bar never traded. They were moved into range.")
    if s["n"] < 100:
        out.append(f"Only {s['n']} trades. Too few to separate skill from luck.")
    if s["gross_ev_r"] > 0 >= s["ev_r"]:
        out.append("Profitable before costs, not after. The signal is smaller than the spread; "
                   "tuning will not fix that. Trade less often or hold longer.")
    elif s["gross_ev_r"] <= 0:
        out.append("Loses money even before costs. The idea is wrong as stated, not just expensive.")
    lo, sh = s["long"], s["short"]
    if lo["n"] >= 20 and sh["n"] >= 20 and lo["total"] > 0 > sh["total"]:
        out.append("Longs win and shorts lose: this looks like market exposure rather than timing.")
    if s["booked_dd_r"] > 0 and s["max_dd_r"] > 1.4 * s["booked_dd_r"]:
        out.append(f"Marked-to-market drawdown is {s['max_dd_r']:.1f}R against {s['booked_dd_r']:.1f}R when booked "
                   "at exit. Size on the larger one.")
    if s["sharpe"] > 3:
        out.append("Sharpe above 3 on bar data is almost always a leak. Audit it before believing it.")
    return out


def _overlays(P: dict, bars: pd.DataFrame, limit: int = 5) -> dict:
    """Pick the indicator arrays that live on the price scale, so the chart can draw them."""
    c = bars["close"].to_numpy(float)
    raw = [bars[k].to_numpy(float) for k in ("open", "high", "low", "close")]
    out = {}
    for k, v in P.items():
        if len(out) >= limit or not isinstance(k, str):
            continue
        a = np.asarray(v) if isinstance(v, (np.ndarray, pd.Series)) else None
        if a is None or a.ndim != 1 or len(a) != len(c) or a.dtype.kind != "f":
            continue
        ok = np.isfinite(a)
        if ok.mean() < 0.3 or np.median(np.abs(a[ok] / c[ok] - 1)) > 0.3:
            continue
        if any(np.array_equal(a[1:], x[1:]) or np.array_equal(a[1:], x[:-1]) for x in raw):
            continue
        out[k] = a
    return out


def _clean(x):
    """Make a result JSON-safe: numpy scalars to Python, NaN/inf to None."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_clean(v) for v in x.tolist()]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x


def backtest(code: str, bars: pd.DataFrame, params: dict | None = None, cost: CostModel | None = None,
             warmup: int = WARMUP) -> dict:
    """One development backtest: stats, trades, equity, chart overlays and a plain reading."""
    if len(bars) < warmup + 50:
        raise StrategyError(f"Only {len(bars)} bars. The harness needs at least {warmup + 50}.")
    cls = load_strategy(code)
    sim = simulate(bars, build(cls, params), cost, warmup)
    t = bars.index.as_unit("ns").asi8 // 1_000_000_000
    s = summarize(sim, bars)
    daily, _ = _daily(sim, bars)
    return _clean({
        "name": cls.__name__, "params": {**strategy_params(cls), **(params or {})}, "stats": s,
        "years": _by_year(sim["trades"], bars), "notes": _notes(s) + _fill_notes(s, sim["trades"]),
        "trades": [{**x, "et": int(t[x["ei"]]), "xt": int(t[x["xi"]])} for x in sim["trades"]],
        "equity": {"t": (daily.index.as_unit("ns").asi8 // 1_000_000_000).tolist(),
                   "r": daily.cumsum().round(4).tolist()},
        "overlays": {k: [None if not math.isfinite(x) else float(f"{x:.7g}") for x in v.tolist()]
                     for k, v in _overlays(sim["P"], bars).items()},
    })


def _fill_notes(s: dict, trades: list[dict]) -> list[str]:
    """Say so when the result leans on how the entry bar was read."""
    n = max(s["n"], 1)
    out = []
    kept, stopped = s.get("entry_bar_unclear", 0), sum(t["reason"] == "stop (entry bar)" for t in trades)
    if kept >= 5 and kept > 0.1 * n:
        out.append(f"{kept} of {n} trades opened on a bar that also touched their stop and were kept, because the bar "
                   "closed in their favour. Bars cannot prove the order of events: check on a smaller timeframe.")
    if stopped >= 5 and stopped > 0.15 * n:
        out.append(f"{stopped} of {n} trades were stopped on the bar they opened. The stop may be inside the noise "
                   "of one bar: try a wider stop or a smaller timeframe.")
    return out


def anatomy(bars: pd.DataFrame, cost: CostModel | None = None) -> dict:
    """What this market looks like, before anyone proposes a strategy for it."""
    cost = cost or CostModel()
    c = bars["close"].to_numpy(float)
    h, l = bars["high"].to_numpy(float), bars["low"].to_numpy(float)
    r = np.diff(np.log(c))
    ppy = 365.25 * DAY / _step_seconds(bars.index)

    def vr(q):
        x = np.log(c)
        return float((x[q:] - x[:-q]).var() / (q * r.var()))
    atr_pct = float(np.median((h - l) / c))
    yrs = pd.Series(r, index=bars.index[1:]).groupby(bars.index[1:].year)
    return _clean({
        "bars": len(bars), "from": str(bars.index[0]), "to": str(bars.index[-1]),
        "ann_vol": float(r.std() * math.sqrt(ppy)), "autocorr_1": float(np.corrcoef(r[1:], r[:-1])[0, 1]),
        "variance_ratio": {str(q): vr(q) for q in (2, 5, 20, 60)},
        "median_bar_range_pct": atr_pct * 100,
        "cost_in_r_for_2x_range_stop": float(cost.spread_rt / (2 * atr_pct)) if atr_pct > 0 else None,
        "by_year": [{"year": int(y), "return": float(np.expm1(g.sum())), "ann_vol": float(g.std() * math.sqrt(ppy))}
                    for y, g in yrs],
    })


# --------------------------------------------------------------------------- #
# gates
# --------------------------------------------------------------------------- #
def _gate(gid, title, status, summary, **data) -> dict:
    return _clean({"id": gid, "title": title, "status": status, "summary": summary, "data": data})


_BAR_COLUMNS = ("open", "high", "low", "close", "volume", "buy_volume", "sell_volume", "delta", "trades")


def _stub(bars, i, px):
    """History through bar i, where bar i has traded only as far as px and no further."""
    t = bars.iloc[: i + 1].copy()
    o = float(t["open"].iloc[i])
    t.iloc[i, [t.columns.get_loc(k) for k in ("high", "low", "close")]] = [max(o, px), min(o, px), px]
    for k in ("volume", "buy_volume", "sell_volume", "delta", "trades"):   # the bar's final flow is not known yet
        if k in t.columns:
            t.iloc[i, t.columns.get_loc(k)] = 0.0
    for k in t.columns:                                   # joined columns (funding, another market) are not known
        if k not in _BAR_COLUMNS:                         # until the bar closes
            t.iloc[i, t.columns.get_loc(k)] = np.nan
    return t


def _replay(cls, params, bars, trade, warmup) -> str | None:
    """Re-decide one trade with the future removed. Returns the problem, or None."""
    c = bars["close"].to_numpy(float)
    i = trade["ei"]
    at_close = _same(trade["level"], c[i])
    b = bars.iloc[: i + 1] if at_close else _stub(bars, i, trade["entry"])
    strat = build(cls, params)
    intent = strat.entry(b, strat.prepare(b), i)
    ok = False
    if intent is not None and intent.direction != 0 and (intent.direction > 0) == (trade["dir"] > 0):
        e = _fill(intent, *(float(b[k].iloc[i]) for k in ("open", "high", "low")))
        ok = e is not None and abs(e - trade["entry"]) <= 1e-6 * abs(trade["entry"])
        z = getattr(intent, "size", 1.0)
        if ok and abs((float(z) if isinstance(z, (int, float)) and math.isfinite(z) and z > 0 else 1.0)
                      - trade.get("size", 1.0)) > 1e-6 * trade.get("size", 1.0):
            return "position size changes when the bars after the entry are removed"
        if ok and not _same(float(intent.stop_dist), trade["stop_dist"]):
            return "stop distance changes when the bars after the entry are removed"
    if not ok:
        return ("entry disappears when the bars after it are removed" if at_close else
                "entry uses the rest of its own bar: it is not taken when the bar has only reached the fill price")
    j = trade["xi"]
    if j == i or trade["reason"] == "end of data":
        return None
    b = bars.iloc[: j + 1] if _same(trade["exit"], c[j]) else _stub(bars, j, trade["exit"])
    strat = build(cls, params)
    P = strat.prepare(b)
    h, l, o = (b[k].to_numpy(float) for k in ("high", "low", "open"))
    pos = {"d": trade["dir"], "e": trade["entry"],
           "stop": -trade["dir"] * math.inf if trade.get("no_stop") else trade["stop0"],
           "rpx": trade["stop_dist"], "ei": i, "level": trade["level"], "size": trade.get("size", 1.0),
           "free": bool(trade.get("no_stop"))}
    for k in range(i + 1, j + 1):
        d, stop = pos["d"], pos["stop"]
        if (l[k] <= stop) if d > 0 else (h[k] >= stop):
            px = min(stop, o[k]) if d > 0 else max(stop, o[k])
        else:
            px = strat.exit(b, P, pos, k)
            if px is None or not math.isfinite(px):
                continue
            px = float(np.clip(px, l[k], h[k]))
        if k == j and abs(px - trade["exit"]) <= 1e-6 * abs(trade["exit"]):
            return None
        return "exit moves when the future is removed"
    return "exit uses information from after its fill"


def _confirm(cls, params, bars, t, cost, warmup) -> bool:
    """Second opinion for strategies that keep state between trades: replay the whole run."""
    c = bars["close"].to_numpy(float)
    i, j = t["ei"], t["xi"]

    def last(k, px, at_close):
        b = bars.iloc[: k + 1] if at_close else _stub(bars, k, px)
        return simulate(b, build(cls, params), cost, warmup)["trades"]

    a = last(i, t["entry"], _same(t["level"], c[i]))
    def entry_same(x):                                     # every field fixed at the entry must be reproduced
        return (x["ei"] == i and x["dir"] == t["dir"] and bool(x.get("no_stop")) == bool(t.get("no_stop"))
                and all(_same(x.get(k, 1.0), t.get(k, 1.0)) for k in ("entry", "size", "stop_dist", "stop0", "level")))
    if not any(entry_same(x) for x in a):
        return False
    if j == i or t["reason"] == "end of data":
        return True
    return any(entry_same(x) and x["xi"] == j and _same(x["exit"], t["exit"]) and x["reason"] == t["reason"]
               for x in last(j, t["exit"], _same(t["exit"], c[j])))


def _hindsight_exits(tr, bars) -> tuple[int, int]:
    """Exits priced at the exact best tick of their bar — nobody sells every high."""
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    sig = [t for t in tr if t["reason"] == "signal"]
    best = 0
    for t in sig:
        j = t["xi"]
        x = h[j] if t["dir"] > 0 else l[j]
        best += _same(t["exit"], x) and not _same(x, o[j]) and not _same(x, c[j])
    return best, len(sig)


def audit(code: str, bars: pd.DataFrame, params: dict | None = None, cost: CostModel | None = None,
          warmup: int = WARMUP, samples: int = 24) -> dict:
    """Gate 1 — causality. Rebuild the past without the future and demand the same decisions."""
    title = "Causality"
    cls = load_strategy(code)
    sim = simulate(bars, build(cls, params), cost, warmup)
    problems: list[str] = []
    again = simulate(bars, build(cls, params), cost, warmup)
    if [t["r"] for t in again["trades"]] != [t["r"] for t in sim["trades"]]:
        problems.append("Two identical runs gave different trades. Seed any randomness.")
    n = len(bars)
    # indicator arrays: P[:k] must not depend on bars at or after k
    rng = bootstrap_rng(7)
    cuts = sorted({int(x) for x in rng.integers(warmup + 5, n - 2, 6)})
    for k in cuts:
        try:
            Pk = build(cls, params).prepare(bars.iloc[:k])
        except Exception as e:  # noqa: BLE001 — user code may raise anything
            problems.append(f"prepare() fails on the first {k} bars: {type(e).__name__}: {e}")
            break
        for key, v in sim["P"].items():
            a, b = np.asarray(v), np.asarray(Pk.get(key))
            if a.ndim != 1 or len(a) != n or b.shape != (k,) or a.dtype.kind not in "fiub":
                continue
            x, y = a[:k].astype(float), b.astype(float)
            bad = ~((x == y) | (np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= 1e-7 * (np.abs(x) + 1e-9)))
            if bad.any():
                first = int(np.argmax(bad))
                msg = (f"P['{key}'] reads the future: its value {k - first} bar(s) back changes "
                       "when later bars are removed.")
                if not any(f"P['{key}']" in p for p in problems):
                    problems.append(msg)
    # individual decisions, on partially formed bars
    tr = sim["trades"]
    checked = 0
    if tr and not problems:
        pick = rng.permutation(len(tr))[:samples]
        fails: dict[str, int] = {}
        suspects = []
        for q in pick:
            t = tr[int(q)]
            checked += 1
            try:
                why = _replay(cls, params, bars, t, warmup)
            except IndexError:
                why = "decision indexes a bar that has not happened yet"
            if why:
                suspects.append((t, why))
        # A strategy that carries state between trades fails the quick replay honestly. Re-run a few
        # suspects from the first bar; if every one holds up, state explains the rest too.
        def cleared(t):
            try:
                return _confirm(cls, params, bars, t, cost, warmup)
            except Exception:  # noqa: BLE001 — a crash without the future is itself the finding
                return False
        if suspects and not all(cleared(t) for t, _ in suspects[:6]):
            for _, why in suspects:
                fails[why] = fails.get(why, 0) + 1
        problems += [f"{v} of {checked} sampled trades: {k}." for k, v in fails.items()]
    best, nsig = _hindsight_exits(tr, bars)
    if best >= 5 and best > 0.2 * nsig:
        problems.append(f"{best} of {nsig} exits are at the exact best price of their bar. "
                        "The high or low is only known after the bar closes.")
    if sim["bad_exit"]:
        problems.append(f"{sim['bad_exit']} exits were priced outside the bar's range.")
    if problems:
        return _gate("causality", title, "fail", problems[0], problems=problems, checked=checked)
    return _gate("causality", title, "pass",
                 f"{checked} trades replayed with the future removed, and every indicator rebuilt at "
                 f"{len(cuts)} cut points. Nothing changed.", problems=[], checked=checked)


def gate_sample(stats: dict, rules: dict | None = None) -> dict:
    """Gate 2 — enough independent bets to say anything at all."""
    R = gauntlet_rules(rules)
    lo, hi = int(R["min_trades_fail"]), int(R["min_trades_pass"])
    n = stats["n"]
    st = "fail" if n < lo else "warn" if n < hi else "pass"
    return _gate("sample", "Sample size", st, f"{n} trades over {stats['years']:.1f} years"
                 + ("" if n >= hi else f". Under {hi}, luck dominates." if n >= lo else f". Under {lo} proves nothing."),  # noqa: E501
                 n=n)


def gate_costs(code: str, bars: pd.DataFrame, params: dict | None = None, cost: CostModel | None = None,
               warmup: int = WARMUP, rules: dict | None = None) -> dict:
    """Gate 3 — costs at 1x, 2x and 3x. A real edge degrades; a fake one collapses."""
    R = gauntlet_rules(rules)
    m2, m3 = R["cost_fail_mult"], R["cost_warn_mult"]
    cost = cost or CostModel()
    cls = load_strategy(code)
    rows = []
    for m in (1.0, m2, m3):
        s = simulate(bars, build(cls, params), cost.scaled(m), warmup)
        r = np.array([t["r"] for t in s["trades"]], float)
        rows.append({"mult": m, "ev": float(r.mean()) if len(r) else 0.0, "pf": _pf(r), "total": float(r.sum())})
    e1, e2, e3 = (x["ev"] for x in rows)
    if cost.spread_rt < R["min_cost_bps"] / 1e4:
        return _gate("costs", "Cost stress", "fail", f"Round-trip cost is set below {R['min_cost_bps']:g} bps. "
                     "No retail venue charges that once slippage is counted.", rows=rows)
    st = "fail" if e1 <= 0 or e2 <= 0 else "warn" if e3 <= 0 else "pass"
    msg = f"Expectancy {e1:+.3f}R at 1x cost, {e2:+.3f}R at {m2:g}x, {e3:+.3f}R at {m3:g}x."
    return _gate("costs", "Cost stress", st, msg, rows=rows)


def gate_consistency(code: str, bars: pd.DataFrame, params: dict | None = None, cost: CostModel | None = None,
                     warmup: int = WARMUP, k: int | None = None, rules: dict | None = None) -> dict:
    """Gate 4 — profit spread through time, not carried by one episode or five trades."""
    R = gauntlet_rules(rules)
    k = int(k or R["wf_blocks"])
    cls = load_strategy(code)
    sim = simulate(bars, build(cls, params), cost, warmup)
    daily, _ = _daily(sim, bars)
    parts = np.array_split(daily.to_numpy(), k)
    days = np.array_split(daily.index, k)
    blocks = [{"from": str(d[0].date()), "to": str(d[-1].date()), "r": float(p.sum())}
              for p, d in zip(parts, days, strict=True) if len(p)]
    v = np.array([b["r"] for b in blocks])
    r = np.sort([t["r"] for t in sim["trades"]])[::-1]
    npos, wo_best = int((v > 0).sum()), float(v.sum() - v.max()) if len(v) else 0.0
    wo5 = float(r[max(1, len(r) // 50):].sum()) if len(r) else 0.0
    st = "fail" if npos < R["wf_fail_below"] or wo_best <= 0 else "warn" if npos < R["wf_pass_from"] or wo5 <= 0 else "pass"  # noqa: E501
    msg = f"{npos} of {len(blocks)} time blocks made money; {wo_best:+.1f}R remains without the best block"
    msg += f", {wo5:+.1f}R without the top 2% of trades."
    return _gate("consistency", "Walk-forward blocks", st, msg, blocks=blocks, without_best=wo_best, without_top=wo5)


def gate_beta(code: str, bars: pd.DataFrame, params: dict | None = None, cost: CostModel | None = None,
              warmup: int = WARMUP, rules: dict | None = None) -> dict:
    """Gate 5 — is it alpha, or the market with extra steps? Newey-West t on the intercept."""
    R = gauntlet_rules(rules)
    cls = load_strategy(code)
    sim = simulate(bars, build(cls, params), cost, warmup)
    yd, xd = _daily(sim, bars)
    ppy = _ppy(yd)
    y, x = yd.to_numpy(float), xd.to_numpy(float)
    if len(y) < 60 or y.std() == 0 or x.std() == 0:
        return _gate("beta", "Alpha, not beta", "fail", "Not enough daily history to separate alpha from beta.")
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    se = newey_west_se(X, y - X @ b, lags=10)
    t = float(b[0] / se[0]) if se[0] > 0 else 0.0
    corr = float(np.corrcoef(x, y)[0, 1])
    st = "pass" if t >= R["alpha_t_pass"] else "warn" if t >= R["alpha_t_warn"] else "fail"
    return _gate("beta", "Alpha, not beta", st,
                 f"After removing market exposure, alpha is {b[0] * ppy:+.1f}R a year (t = {t:.2f}). "
                 f"Correlation with holding the coin: {corr:+.2f}.", alpha=float(b[0] * ppy), t=t, corr=corr)


def sweep_grid(code: str, params: dict | None = None, limit: int = 24) -> list[dict]:
    """One-at-a-time neighbours of the chosen parameters: each number at 0.7x, 0.85x, 1.15x, 1.3x."""
    base = {**strategy_params(load_strategy(code)), **(params or {})}
    rows = []
    for m in (0.85, 1.15, 0.7, 1.3):
        for k, v in base.items():
            if isinstance(v, (bool, str)) or v == 0:
                continue
            nv = v * m
            if type(v) is int:
                nv = int(round(nv))
                if nv == v:
                    nv = v + (1 if m > 1 else -1)
                if nv < 1:
                    continue
            p = {**(params or {}), k: nv}
            if p not in rows:
                rows.append(p)
    return _clean(rows[:limit])


def sweep_point(code: str, bars: pd.DataFrame, params: dict, cost: CostModel | None = None,
                warmup: int = WARMUP) -> dict:
    """Brief statistics for one parameter set. A crash counts as a failed neighbour."""
    try:
        s = summarize(simulate(bars, build(load_strategy(code), params), cost, warmup), bars)
        return _clean({"params": params, "sharpe": s["sharpe"], "ev": s["ev_r"], "total": s["total_r"], "n": s["n"]})
    except Exception as e:  # noqa: BLE001
        return {"params": params, "sharpe": 0.0, "ev": 0.0, "total": 0.0, "n": 0, "error": f"{type(e).__name__}: {e}"}


def gate_plateau(base_sharpe: float, points: list[dict], rules: dict | None = None) -> dict:
    """Gate 6 — neighbours should look like the chosen point. A lone spike is overfitting."""
    R = gauntlet_rules(rules)
    if not points:
        return _gate("plateau", "Parameter plateau", "warn", "No numeric parameters to sweep.", points=[])
    sh = np.array([p["sharpe"] for p in points], float)
    pos, med = float((sh > 0).mean()), float(np.median(sh))
    keep = med / base_sharpe if base_sharpe > 0 else 0.0
    st = ("fail" if base_sharpe <= 0 or pos < R["plateau_profitable_fail"] or keep < R["plateau_keep_fail"]
          else "warn" if pos < R["plateau_profitable_pass"] or keep < R["plateau_keep_pass"] else "pass")
    return _gate("plateau", "Parameter plateau", st,
                 f"{pos:.0%} of {len(sh)} neighbouring settings stay profitable; their median Sharpe is {med:.2f} "
                 f"against {base_sharpe:.2f} at the chosen point.", points=points, base=base_sharpe, median=med)


def _permuted(bars: pd.DataFrame, seed: int) -> pd.DataFrame:
    cols = [bars[k].to_numpy(float) for k in ("open", "high", "low", "close")]
    o, h, l, c = permute_ohlc(*cols, np.random.default_rng(seed))
    d = {"open": o, "high": h, "low": l, "close": c}
    extra = [k for k in bars.columns if k not in d]  # volume and order flow travel with their bar
    if extra:
        j = np.random.default_rng(seed).permutation(len(bars) - 1)  # the same shuffle permute_ohlc drew
        for k in extra:
            v = bars[k].to_numpy(float)
            d[k] = np.concatenate([v[:1], v[1:][j]])
    return pd.DataFrame(d, index=bars.index)


def perm_batch(code: str, bars: pd.DataFrame, seeds: list[int], params: dict | None = None,
               cost: CostModel | None = None, warmup: int = WARMUP) -> list[float]:
    """Total R of the same strategy on shuffled markets — one number per seed."""
    cls = load_strategy(code)
    out = []
    for s in seeds:
        try:
            sim = simulate(_permuted(bars, int(s)), build(cls, params), cost, warmup)
            out.append(float(sum(t["r"] for t in sim["trades"])))
        except Exception:  # noqa: BLE001 — a crash on noise says nothing, so the draw is dropped, not scored as a loss
            continue
    return out


def gate_permutation(real: float, null: list[float], rules: dict | None = None) -> dict:
    """Gate 7 — how often does a shuffled market do as well? The decisive test."""
    R = gauntlet_rules(rules)
    a = np.asarray(null, float)
    if not len(a):
        return _gate("permutation", "Permutation test", "fail",
                     "The strategy could not run on any shuffled market, so there is nothing to compare it with.")
    p = float((a >= real).sum() + 1) / (len(a) + 1)
    st = "fail" if p >= R["perm_p_fail"] or real <= 0 else "warn" if p >= R["perm_p_pass"] else "pass"
    return _gate("permutation", "Permutation test", st,
                 f"p = {p:.3f}. {int((a >= real).sum())} of {len(a)} shuffled markets matched the real {real:+.1f}R "
                 f"(shuffled median {np.median(a):+.1f}R).", p=p, real=real, null=a.round(3).tolist())


class _RandomEntries(BaseStrategy):
    """The strategy's own exits and stop sizes, with entries drawn at random."""

    def __init__(self, inner: BaseStrategy, profile: dict, seed: int):
        self.inner, self.rng = inner, np.random.default_rng(seed)
        self.p = float(profile["p"])
        self.long = float(profile["long"])
        self.stops = np.asarray(profile["stops"], float)

    def prepare(self, bars):
        P = self.inner.prepare(bars)
        self._o = bars["open"].to_numpy(float)
        return P

    def entry(self, bars, P, i):
        if self.rng.random() >= self.p:
            return None
        d = 1 if self.rng.random() < self.long else -1
        return EntryIntent(d, self._o[i], float(self.rng.choice(self.stops)) * self._o[i])

    def exit(self, bars, P, pos, i):
        return self.inner.exit(bars, P, pos, i)


def random_twin(strat: BaseStrategy, profile: dict, seed: int = 0) -> BaseStrategy:
    """A copy of ``strat`` that keeps its exits and enters at random, per :func:`entry_profile`."""
    return _RandomEntries(strat, profile, seed)


def entry_profile(trades: list[dict], n_bars: int, exposure: float, warmup: int = WARMUP) -> dict:
    """How often, which way and how wide the real strategy trades: what a random twin must match."""
    # entry() was also asked on every bar it then entered on, and those bars count as in the market
    flat = max((1.0 - exposure) * max(n_bars - warmup, 1), 1.0) + len(trades)
    stops = [t["stop_dist"] / t["entry"] for t in trades if t["entry"] > 0 and t["stop_dist"] > 0]
    long = float(np.mean([t["dir"] > 0 for t in trades])) if trades else 0.5
    return _clean({"p": min(len(trades) / flat, 1.0), "long": long, "stops": stops[:: max(len(stops) // 400, 1)]})


def random_batch(code: str, bars: pd.DataFrame, seeds: list[int], profile: dict, params: dict | None = None,
                 cost: CostModel | None = None, warmup: int = WARMUP) -> list[float | None]:
    """Expectancy per trade of random-entry twins: same exits, stops, frequency and long/short mix."""
    cls = load_strategy(code)
    out: list[float | None] = []
    for s in seeds:
        try:
            tr = simulate(bars, random_twin(build(cls, params), profile, int(s)), cost, warmup)["trades"]
            out.append(float(np.mean([t["r"] for t in tr])) if tr else 0.0)
        except Exception:  # noqa: BLE001 - exits that depend on state set in entry() cannot be twinned
            out.append(None)
    return out


def gate_random(real_ev: float, null: list[float | None], rules: dict | None = None) -> dict:
    """Is the entry doing any work? Compare with twins that enter at random and exit the same way.

    This is the control that exposes exits, holding period and market drift dressed up as a signal.
    """
    title = "Random-entry control"
    a = np.asarray([x for x in null if x is not None], float)
    if len(a) < max(10, len(null) // 2):
        return _gate("random", title, "skip",
                     "Not run. The exit depends on state set at entry, so it has no random twin.")
    p = float((a >= real_ev).sum() + 1) / (len(a) + 1)
    med = float(np.median(a))
    R = gauntlet_rules(rules)
    st = "pass" if p < R["random_p_pass"] and real_ev > med else "warn" if p < R["random_p_warn"] else "fail"
    return _gate("random", title, st,
                 f"p = {p:.3f}. The real entries earn {real_ev:+.3f}R a trade; random entries with the same exits earn "
                 f"{med:+.3f}R (median of {len(a)}). " + ("The entry adds timing." if st == "pass" else
                 "Most of the result comes from the exits and the market, not from when it enters." if st == "fail" else
                 "The entry adds a little, not convincingly."), p=p, real=real_ev, median=med, null=a.round(4).tolist())


def gate_deflated(daily_r: list[float], n_trials: int, trial_sharpes: list[float] | None = None,
                  rules: dict | None = None) -> dict:
    """Gate 8 — deflate the Sharpe by every configuration tried on this market."""
    R = gauntlet_rules(rules)
    n_trials = max(int(n_trials), 1)
    # The bar is the best Sharpe that n_trials independent tries with NO skill would be expected to
    # show over this much data, so the spread used is the sampling error of a Sharpe ratio. The
    # spread across the tries themselves is not used: when an edge is real, good and bad settings
    # differ for real, and that honest spread would be charged to the strategy as if it were luck.
    # Treating every try as independent is already the strict reading, since variants overlap.
    d = deflated_sharpe(np.asarray(daily_r, float), n_trials=n_trials, sr_std=None)
    st = "pass" if d >= R["dsr_pass"] else "warn" if d >= R["dsr_warn"] else "fail"
    return _gate("deflated", "Deflated Sharpe", st,
                 f"{d:.0%} probability the Sharpe is real after {n_trials} "
                 f"configuration{'s' if n_trials != 1 else ''} tried on this market.", dsr=d, trials=n_trials)


def gate_transfer(rows: list[dict], rules: dict | None = None) -> dict:
    """Gate 9 — the same rules, untouched, on other coins."""
    R = gauntlet_rules(rules)
    rows = [r for r in rows if r.get("n", 0) >= 10]
    if not rows:
        return _gate("transfer", "Transfer to other coins", "skip", "No comparable markets were available.", rows=[])
    need = R["transfer_min_sharpe"]
    good = sum(r["ev"] > 0 and r.get("sharpe", need) >= need for r in rows)
    weak = sum(r["ev"] > 0 for r in rows) - good
    st = "pass" if good > R["transfer_share"] * len(rows) else "warn"
    return _gate("transfer", "Transfer to other coins", st,
                 f"Holds up without retuning (Sharpe of {need:g} or more) on {good} of {len(rows)} other markets"
                 + (f"; {weak} more made money but too little to count." if weak else "."), rows=rows)


def verdict(gates: list[dict], rules: dict | None = None) -> dict:
    """One failure kills. Warnings mean unproven. Nothing is averaged."""
    out = _verdict(gates)
    custom = _custom(gauntlet_rules(rules))
    out["rules"] = "house rules" if not custom else "custom pass marks"
    out["custom_rules"] = custom
    easier = [k for k, v in custom.items() if (v < RULES[k]) != (k in ("perm_p_fail", "perm_p_pass", "random_p_pass",
                                                                         "random_p_warn"))]
    if easier and out["verdict"] != "killed":
        out["headline"] += " (with easier pass marks than the house rules)"
    return out


def _verdict(gates: list[dict]) -> dict:
    failed = [g["title"] for g in gates if g["status"] == "fail"]
    warned = [g["title"] for g in gates if g["status"] == "warn"]
    if failed:
        return {"verdict": "killed", "headline": f"Killed by {failed[0]}"
                + (f" and {len(failed) - 1} more" if len(failed) > 1 else ""), "failed": failed, "warned": warned}
    if warned:
        return {"verdict": "unproven", "headline": f"Unproven: {', '.join(warned)}", "failed": [], "warned": warned}
    return {"verdict": "survived", "headline": "Survived every gate", "failed": [], "warned": []}


def holdout(code: str, bars: pd.DataFrame, split_ms: float, params: dict | None = None,
            cost: CostModel | None = None, warmup: int = WARMUP) -> dict:
    """The one look at sealed data. Judged against what development data said to expect.

    The full history is simulated so indicators are warm, but only trades *entered* after
    the split count. The expectation band resamples development trades at the holdout's
    trade count — a holdout that is positive but far below the band is still a warning.
    """
    cls = load_strategy(code)
    split = pd.Timestamp(int(split_ms), unit="ms")
    sim = simulate(bars, build(cls, params), cost, warmup)
    dev = np.array([t["r"] for t in sim["trades"] if bars.index[t["ei"]] < split], float)
    out = [t for t in sim["trades"] if bars.index[t["ei"]] >= split]
    r = np.array([t["r"] for t in out], float)
    if len(r) < 5:
        return _clean({"status": "warn", "headline": f"Only {len(r)} trades in the sealed period: too few to judge.",
                       "sealed": _side(r), "dev": _side(dev), "band": None, "equity": np.cumsum(r)})
    band = None
    if len(dev) >= 20:
        rng = bootstrap_rng()
        tot = rng.choice(dev, size=(4000, len(r))).sum(1)
        band = [float(np.percentile(tot, q)) for q in (5, 50, 95)]
    s = _side(r)
    if s["total"] <= 0:
        st, head = "fail", "Failed on sealed data. The edge did not carry forward."
    elif band and s["total"] < band[0]:
        st, head = "warn", "Positive, but well below what development data promised."
    elif len(r) < 20:
        st, head = "warn", f"Positive on unseen data, but {len(r)} trades are too few to prove much."
    else:
        st, head = "pass", "Held up on data it had never seen."
    t = bars.index.as_unit("ns").asi8 // 1_000_000_000
    return _clean({"status": st, "headline": head, "sealed": s, "dev": _side(dev), "band": band,
                   "equity": np.cumsum(r), "times": [int(t[x["xi"]]) for x in out]})


# --------------------------------------------------------------------------- #
# the desk's two habitual questions: where does it earn, and did that change help
# --------------------------------------------------------------------------- #
def _terciles(x: np.ndarray, names: tuple[str, str, str]) -> np.ndarray:
    """Label each value low/mid/high against the values that came BEFORE it (expanding, causal)."""
    s = pd.Series(x)
    lo = s.expanding(200).quantile(1 / 3).shift(1).to_numpy()
    hi = s.expanding(200).quantile(2 / 3).shift(1).to_numpy()
    out = np.full(len(x), "", dtype=object)
    ok = np.isfinite(x) & np.isfinite(lo) & np.isfinite(hi)
    out[ok & (x <= lo)] = names[0]
    out[ok & (x > lo) & (x < hi)] = names[1]
    out[ok & (x >= hi)] = names[2]
    return out


def regimes(code: str, bars: pd.DataFrame, params: dict | None = None, cost: CostModel | None = None,
            warmup: int = WARMUP) -> dict:
    """Where the strategy earns and where it bleeds, by the state of the market when each trade was opened.

    Every state is measured on bars that had closed before the entry bar: trend quality (Kaufman
    efficiency ratio over 60 bars), volatility (20-bar range as a share of price), and whether the
    trade went with or against the 200-bar average. An edge that lives in one bucket is a bet on
    that bucket coming back.
    """
    cls = load_strategy(code)
    sim = simulate(bars, build(cls, params), cost, warmup)
    tr = sim["trades"]
    if len(tr) < 20:
        return _clean({"trades": len(tr), "note": "Fewer than 20 trades: too few to split by regime."})
    h, l, c = (bars[k].to_numpy(float) for k in ("high", "low", "close"))
    cs = pd.Series(c)
    er = (cs.diff(60).abs() / cs.diff().abs().rolling(60).sum()).shift(1).to_numpy()
    vol = (pd.Series(h - l).rolling(20).mean() / cs).shift(1).to_numpy()
    ma = cs.rolling(200).mean().shift(1).to_numpy()
    prev = cs.shift(1).to_numpy()
    trend = _terciles(er, ("choppy", "mixed", "trending"))
    wild = _terciles(vol, ("quiet", "normal", "volatile"))
    r = np.array([t["r"] for t in tr], float)
    ei = np.array([t["ei"] for t in tr], int)
    d = np.array([t["dir"] for t in tr], int)
    side = np.where(np.isfinite(ma[ei]), np.where(d * (prev[ei] - ma[ei]) > 0, "with the 200-bar trend", "against it"), "")  # noqa: E501
    held = np.array([t["xi"] - t["ei"] for t in tr], int)
    q = np.quantile(held, [1 / 3, 2 / 3])
    length = np.where(held <= q[0], "short holds", np.where(held <= q[1], "medium holds", "long holds"))

    def table(labels):
        return [{"state": k, **_side(r[labels == k])} for k in dict.fromkeys(labels) if k != "" and (labels == k).sum() > 0]  # noqa: E501
    out = {
        "trades": int(len(r)), "expectancy_r": float(r.mean()),
        "trend_quality_at_entry": table(trend[ei]), "volatility_at_entry": table(wild[ei]),
        "against_the_big_trend": table(side), "by_holding_time": table(length),
        "by_exit": [{"state": k, **_side(r[np.array([t["reason"] for t in tr]) == k])} for k in dict.fromkeys(t["reason"] for t in tr)],  # noqa: E501
        "entry_bar_stop_outs": int(sum(t["reason"] == "stop (entry bar)" for t in tr)),
    }
    notes = []
    for name in ("trend_quality_at_entry", "volatility_at_entry", "against_the_big_trend"):
        rows = [x for x in out[name] if x["n"] >= 8]
        if len(rows) >= 2:
            best, worst = max(rows, key=lambda x: x["ev"]), min(rows, key=lambda x: x["ev"])
            tot = sum(abs(x["total"]) for x in rows) or 1.0
            if worst["ev"] < 0 < best["ev"]:
                notes.append(f"It makes money when the market is '{best['state']}' ({best['ev']:+.2f}R a trade, {best['n']} trades) and "  # noqa: E501
                             f"loses when it is '{worst['state']}' ({worst['ev']:+.2f}R, {worst['n']} trades).")
            elif best["total"] > 0 and best["total"] / tot > 0.75:
                notes.append(f"About {best['total'] / tot:.0%} of the result comes from '{best['state']}' conditions.")
    if out["entry_bar_stop_outs"] > 0.05 * len(r):
        notes.append(f"{out['entry_bar_stop_outs']} trades were stopped on the bar they opened: the bar closed against "
                     "them after reaching the entry. Finer bars would confirm the order of events.")
    notes.append("A filter built from this table is a new idea with its own test, and usually only rediscovers 'trade less'. "  # noqa: E501
                 "Check it with a change test before believing it.")
    out["reading"] = notes
    return _clean(out)


def compare_change(code: str, bars: pd.DataFrame, changes: dict, params: dict | None = None,
                   cost: CostModel | None = None, warmup: int = WARMUP, draws: int = 3000, seed: int = 11,
                   control: str = "auto") -> dict:
    """Did changing these parameters help, or did it only change how much is traded?

    ``control``: "auto" picks as described below; "removal" or "bootstrap" forces one.

    Runs the strategy as it is and with the change, then asks the question a research desk asks
    before keeping any improvement:

    - the change takes FEWER trades (a filter): it is compared with dropping the same number of
      trades at random. A filter that cannot beat random removal is only trading less.
    - otherwise: the two daily profit streams are compared directly, with a bootstrap of
      their difference in weekly blocks, so "better" has an error bar.
    """
    cls = load_strategy(code)
    base_p = dict(params or {})
    var_p = {**base_p, **changes}
    a = simulate(bars, build(cls, base_p), cost, warmup)
    b = simulate(bars, build(cls, var_p), cost, warmup)
    sa, sb = summarize(a, bars), summarize(b, bars)
    ra = np.array([t["r"] for t in a["trades"]], float)
    rb = np.array([t["r"] for t in b["trades"]], float)
    brief = lambda s: {"trades": s["n"], "expectancy_r": s["ev_r"], "total_r": s["total_r"], "win_rate": s["win_rate"],  # noqa: E731
                       "sharpe": s["sharpe"], "max_drawdown_r": s["max_dd_r"], "r_per_year": s["ann_r"]}
    out = {"change": changes, "as_it_is": brief(sa), "with_the_change": brief(sb)}
    rng = np.random.default_rng(seed)
    if len(ra) < 20 or len(rb) < 10:
        out["verdict"] = "too few trades to judge"
        out["reading"] = "One of the two versions has too few trades for any comparison to mean something."
        return _clean(out)
    if control == "removal" and len(rb) >= len(ra):
        out["verdict"] = "random removal does not apply"
        out["reading"] = ("The change does not take fewer trades, so there is nothing to remove at random. "
                          "Use the bootstrap control.")
        return _clean(out)
    if control == "removal" or (control != "bootstrap" and len(rb) < 0.92 * len(ra)):
        k = len(rb)
        ev = np.array([rng.choice(ra, k, replace=False).mean() for _ in range(draws)])
        p_ev = float((ev >= rb.mean()).mean())
        p_tot = float((ev * k >= rb.sum()).mean())
        out["control"] = {"kind": "random removal of the same number of trades", "trades_removed": int(len(ra) - k),
                          "random_expectancy_r": float(ev.mean()), "p_expectancy": p_ev,
                          "random_total_r": float(ev.mean() * k), "p_total": p_tot}
        if p_ev < 0.05 and rb.sum() >= 0.9 * ra.sum():
            v, why = "helps", "The trades it removes are worse than a random selection, and little profit is given up."
        elif p_ev < 0.05:
            v, why = "better trades, less profit", ("It removes worse-than-average trades, but total profit falls: it is a way to "  # noqa: E501
                                                    "trade less with a higher average, not a way to make more.")
        else:
            v, why = "no better than trading less", ("Dropping the same number of trades at random does as well "
                                                     f"({p_ev:.0%} of random removals match or beat it). The filter adds no information.")  # noqa: E501
    else:
        da, _ = _daily(a, bars)
        db, _ = _daily(b, bars)
        diff = (db - da).to_numpy()
        n, blk = len(diff), 7
        starts = rng.integers(0, max(n - blk, 1), size=(draws, max(n // blk, 1)))
        means = np.array([np.concatenate([diff[s:s + blk] for s in row]).mean() for row in starts]) * _ppy(da)
        lo, hi = np.quantile(means, [0.05, 0.95])
        out["control"] = {"kind": "bootstrap of the daily difference in weekly blocks", "difference_r_per_year": float(diff.mean() * _ppy(da)),  # noqa: E501
                          "range_5_to_95": [float(lo), float(hi)], "p_no_better": float((means <= 0).mean())}
        if lo > 0:
            v, why = "helps", "The improvement stays positive across resampled histories."
        elif hi < 0:
            v, why = "hurts", "The change is worse across resampled histories."
        else:
            v, why = "no clear difference", "The difference is inside the noise: resampled histories put it on both sides of zero."  # noqa: E501
    out["verdict"] = v
    out["reading"] = (why + " Either way this counts as one more configuration tried, and a change chosen after looking at "  # noqa: E501
                      "results still needs the gauntlet.")
    return _clean(out)


# --------------------------------------------------------------------------- #
# indicators: a function of the bars, drawn on the chart and studied before it is traded
# --------------------------------------------------------------------------- #
def load_indicator(code: str):
    """Execute indicator source and return its ``indicator(bars, ...)`` function."""
    ns: dict = {"__name__": "indicator"}
    exec(compile(code, "strategy.py", "exec"), ns)  # noqa: S102 — sandboxed by the caller
    fn = ns.get("indicator")
    if not callable(fn):
        raise StrategyError("No indicator found. Define a function: def indicator(bars, n=20): "
                            "that returns one array, or a dict of named arrays, with one value per bar.")
    return fn


def indicator_params(fn) -> dict:
    """Tunable parameters = the keyword defaults after ``bars``."""
    out = {}
    for i, (name, p) in enumerate(inspect.signature(fn).parameters.items()):
        if i == 0 or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.default is p.empty:
            raise StrategyError(f"Parameter '{name}' needs a default value.")
        if isinstance(p.default, (bool, int, float, str)):
            out[name] = p.default
    return out


def book_state(bars: pd.DataFrame) -> dict:
    """What a strategy may know about the book it is a leg of, as of each bar's OPEN (so nothing from the bar itself):
    open_long and open_short (positions the book's other legs held), and equity (the book's marked-to-market equity as a
    fraction of its start, at the starting size). Outside a book the values are neutral: zeros and ones, in_book False.
    The harness fills the book_* columns; a leg sees the legs listed before it in the book."""
    n = len(bars)

    def col(k, default):
        return bars[k].to_numpy(float) if k in bars.columns else np.full(n, default)
    return {"open_long": col("book_open_long", 0.0), "open_short": col("book_open_short", 0.0),
            "equity": col("book_equity", 1.0), "in_book": "book_equity" in bars.columns}


def _indicator_lines(fn, bars: pd.DataFrame, params: dict | None = None, limit: int = 6) -> dict:
    base, kw = indicator_params(fn), {}
    for k, v in (params or {}).items():
        if k not in base:
            raise StrategyError(f"Unknown parameter '{k}'. This indicator has: {', '.join(base) or 'none'}.")
        kw[k] = int(round(v)) if type(base[k]) is int else v
    out = fn(bars, **kw)
    if isinstance(out, (np.ndarray, pd.Series, list, tuple)):
        out = {"value": out}
    if isinstance(out, dict) and isinstance(out.get("diagnostics"), dict):
        out = dict(out)                                  # notes about the calculation: reported, not drawn
        fn.__dict__["last_diagnostics"] = out.pop("diagnostics")
    if not isinstance(out, dict) or not out:
        raise StrategyError("indicator() must return an array, or a dict of named arrays.")
    lines = {}
    for k, v in list(out.items())[:limit]:
        a = np.asarray(v, dtype=float)
        if a.ndim != 1 or len(a) != len(bars):
            raise StrategyError(f"'{k}' has {a.shape} values for {len(bars)} bars. Return one value per bar.")
        lines[str(k)] = a
    return lines


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 200:
        return None
    ra, rb = pd.Series(a[ok]).rank().to_numpy(), pd.Series(b[ok]).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def _repaints(fn, bars: pd.DataFrame, params: dict | None, lines: dict) -> set[str]:
    """Lines whose value at a bar changes once later bars exist: recompute on history cut short and compare."""
    n, out = len(bars), set()
    for f in (0.5, 0.65, 0.8, 0.9, 0.97):
        k = int(n * f)
        if k < 60 or k >= n:
            continue
        try:
            part = _indicator_lines(fn, bars.iloc[:k], params)
        except Exception:  # noqa: BLE001 — a cut too short for the indicator proves nothing either way
            continue
        for name, full in lines.items():
            a, b = part.get(name, np.array([np.nan]))[-1], full[k - 1]
            both = np.isfinite(a) and np.isfinite(b)
            same = math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9) if both else np.isfinite(a) == np.isfinite(b)
            if not same:
                out.add(name)
    return out


def indicator(code: str, bars: pd.DataFrame, params: dict | None = None,
              horizons: tuple[int, ...] = (1, 5, 20)) -> dict:
    """Run an indicator, check that it does not repaint, and measure what it says about the next bars.

    Repainting: the indicator is recomputed on history cut short at several points. If the value at the
    last bar of a cut differs from the value the full history gives that bar, the line changes after the
    fact and cannot be traded as drawn.

    The study is the rank correlation between the value at a bar's close and the return over the next
    h bars, with the average next-5-bar return in each fifth of the indicator's range. It is measured on
    the same data it is shown on, before costs: a reason to test a rule, never a result.
    """
    fn = load_indicator(code)
    lines = _indicator_lines(fn, bars, params)
    c, n = bars["close"].to_numpy(float), len(bars)
    repaints = _repaints(fn, bars, params, lines)
    out_lines = []
    for name, a in lines.items():
        ok = np.isfinite(a)
        if not ok.any():
            out_lines.append({"name": name, "pane": "own", "values": [None] * n, "repaints": name in repaints,
                              "empty": True})
            continue
        on_price = bool(ok.mean() >= 0.3 and np.median(np.abs(a[ok] / c[ok] - 1)) <= 0.3)
        study = None
        # A line on the price scale is a level, not a signal: levels drift with the market and correlate with anything.
        if name not in repaints and not on_price and np.nanstd(a) > 0:
            ic = {}
            for h in horizons:
                fwd = np.full(n, np.nan)
                fwd[:-h] = np.log(c[h:] / c[:-h])
                r = _spearman(a, fwd)
                if r is not None:
                    m = int((np.isfinite(a) & np.isfinite(fwd)).sum())
                    ic[str(h)] = {"ic": round(r, 4), "t": round(r * math.sqrt(max(m / h - 2, 1)), 2)}
            fwd5 = np.full(n, np.nan)
            fwd5[:-5] = c[5:] / c[:-5] - 1
            m = np.isfinite(a) & np.isfinite(fwd5)
            fifths = None
            if m.sum() >= 500:
                q = pd.qcut(pd.Series(a[m]).rank(method="first"), 5, labels=False).to_numpy()
                fifths = [round(float(fwd5[m][q == j].mean() * 1e4), 1) for j in range(5)]
            if ic:
                study = {"rank_correlation_with_next_bars": ic, "next_5_bar_return_bps_by_fifth_low_to_high": fifths}
        out_lines.append({
            "name": name, "pane": "price" if on_price else "own", "repaints": name in repaints,
            "last": float(a[ok][-1]), "min": float(a[ok].min()), "max": float(a[ok].max()),
            "values": [None if not math.isfinite(x) else float(f"{x:.7g}") for x in a.tolist()], "study": study,
        })
    notes = []
    if repaints:
        notes.append("Repaints: " + ", ".join(sorted(repaints)) + ". The value at a bar changed when later bars "
                     "were added, so the line on the chart is not what you would have seen live. "
                     "Shifted or centred windows are the usual cause.")
    title = (fn.__doc__ or "").strip().split("\n")[0][:80] or "Indicator"
    return _clean({"name": title, "params": {**indicator_params(fn), **(params or {})},
                   "lines": out_lines, "repaints": sorted(repaints), "notes": notes, "bars": n})


# --------------------------------------------------------------------------- #
# the quant bench: how sure, how fragile, how overfit, and is there a signal at all
# --------------------------------------------------------------------------- #
def _resampled_sharpe(x: np.ndarray, block: float, draws: int, rng, ppy: float) -> np.ndarray:
    out = []
    for lo in range(0, draws, 250):                         # in slices, to keep memory small in the browser
        s = x[stationary_bootstrap(len(x), block, min(250, draws - lo), rng)]
        sd = s.std(1)
        out.append(np.where(sd > 0, s.mean(1) / np.where(sd > 0, sd, 1.0), 0.0))
    return np.concatenate(out) * math.sqrt(ppy)


def edge_confidence(daily_r, trade_r=None, n_trials: int = 1, periods_per_year: float = 365.0,
                    draws: int = 2000, seed: int = 11) -> dict:
    """How sure can anyone be that this result is not luck? Error bars, not a point estimate.

    - Sharpe and expectancy get a 90% interval from the stationary bootstrap (Politis & Romano 1994)
      with the block length chosen from the data (Politis & White 2004), so streaks and volatility
      clusters stay in the resamples.
    - The annual Sharpe is restated with Lo's (2002) autocorrelation correction (first 20 lags).
    - The probabilistic Sharpe ratio and the minimum track record length (Bailey & López de Prado 2012)
      say whether the record is long enough for its Sharpe, skew and fat tails.
    - With ``n_trials`` configurations tried: the Sharpe luck alone is expected to reach, the deflated
      Sharpe (Bailey & López de Prado 2014) and the Bonferroni-haircut Sharpe (Harvey & Liu 2015).

    ``daily_r`` is daily marked-to-market P&L in R; ``trade_r`` the per-trade results in time order.
    """
    x = np.asarray(daily_r, float)
    x = x[np.isfinite(x)]
    n, ppy, n_trials = len(x), float(periods_per_year), max(int(n_trials), 1)
    if n < 60 or x.std() == 0:
        return {"status": "fail", "summary": "Fewer than 60 days of results: no interval means anything yet.", "days": n}  # noqa: E501
    rng = np.random.default_rng(seed)
    years = n / ppy
    sr_d = float(x.mean() / x.std())
    sr = sr_d * math.sqrt(ppy)
    # dependence lives in the level and in the size of the moves: take the longer of the two block lengths
    block = max(optimal_block_length(x), optimal_block_length(x ** 2))
    boot = _resampled_sharpe(x, block, draws, rng, ppy)
    lo, hi = (float(q) for q in np.quantile(boot, [0.05, 0.95]))
    p_le0 = float((boot <= 0).mean())
    sr_lo = sr_d * lo_annualisation(x, ppy, max_lag=20)
    psr = deflated_sharpe(x, n_trials=1)
    need = min_track_record(x)
    bar = expected_max_sharpe(n_trials, years)
    dsr = deflated_sharpe(x, n_trials=n_trials)
    cut = haircut_sharpe(sr, years, n_trials)
    out = {
        "days": n, "years": years, "sharpe": sr, "sharpe_90pct_interval": [lo, hi], "mean_block_days": block,
        "chance_sharpe_is_not_positive": p_le0, "sharpe_autocorrelation_adjusted": sr_lo,
        "probabilistic_sharpe": psr,
        "min_track_record_days": None if not math.isfinite(need) else need,
        "track_record_long_enough": bool(math.isfinite(need) and n >= need),
        "configurations_tried": n_trials, "sharpe_luck_alone_reaches": bar, "deflated_sharpe": dsr,
        "haircut_sharpe": cut,
    }
    t = np.asarray(trade_r if trade_r is not None else [], float)
    t = t[np.isfinite(t)]
    if len(t) >= 20:
        tb = max(optimal_block_length(t), 1.0)
        means = np.concatenate([t[stationary_bootstrap(len(t), tb, min(250, draws - k), rng)].mean(1)
                                for k in range(0, draws, 250)])
        e_lo, e_hi = (float(q) for q in np.quantile(means, [0.05, 0.95]))
        out.update(trades=int(len(t)), expectancy_r=float(t.mean()), expectancy_90pct_interval=[e_lo, e_hi],
                   t_stat=float(t.mean() / (t.std(ddof=1) / math.sqrt(len(t)))) if t.std() > 0 else 0.0)
    st = "fail" if lo <= 0 else "warn" if dsr < 0.95 or not out["track_record_long_enough"] else "pass"
    out["status"] = st
    out["summary"] = (
        f"Sharpe {sr:.2f} a year, 90% interval {lo:.2f} to {hi:.2f} over {years:.1f} years"
        + (f"; after {n_trials} configurations tried, luck alone reaches about {bar:.2f} and the haircut Sharpe is {cut:.2f}"  # noqa: E501
           if n_trials > 1 else "")
        + (". The interval includes zero: this cannot be told apart from no edge." if st == "fail"
           else ". Positive, but not yet beyond what the search and the record length could produce by luck." if st == "warn"  # noqa: E501
           else ". The interval stays above zero and the record is long enough for it."))
    return _clean(out)


def breakeven_cost(trades: list[dict], cost: CostModel | None = None, years: float | None = None) -> dict:
    """How much trading cost the edge can absorb before it is gone.

    Costs do not change which trades are taken, so net profit is linear in cost and the answer is
    exact: gross profit divided by what was paid. Reported two ways: the multiple of the whole
    cost model at which total profit is zero, and the round-trip cost in basis points that does
    the same with financing left as it is. Following Novy-Marx & Velikov (2016), a strategy that
    turns over fast needs a wide margin here; under 2x is fragile.
    """
    cost = cost or CostModel()
    if len(trades) < 10:
        return {"status": "fail", "summary": "Fewer than 10 trades: nothing to measure.", "trades": len(trades)}
    g = np.array([t["gross"] for t in trades], float)
    c = np.array([t["cost"] for t in trades], float)
    per_bp = np.array([t["entry"] / t["stop_dist"] for t in trades], float) * 1e-4   # R charged per bp of round-trip cost  # noqa: E501
    spread = per_bp * cost.spread_rt * 1e4
    gross, paid, fin = float(g.sum()), float(c.sum()), float((c - spread).sum())
    mult = gross / paid if paid > 0 else math.inf
    be_bps = (gross - fin) / float(per_bp.sum()) if per_bp.sum() > 0 else math.inf
    now = cost.spread_rt * 1e4
    st = "fail" if gross <= 0 or mult < 2 else "warn" if mult < 3 else "pass"
    out = {
        "trades": len(trades), "gross_r": gross, "cost_paid_r": paid, "net_r": gross - paid,
        "cost_share_of_gross": paid / gross if gross > 0 else None,
        "gross_per_trade_r": float(g.mean()), "cost_per_trade_r": float(c.mean()),
        "breakeven_cost_multiple": None if not math.isfinite(mult) else mult,
        "round_trip_bps_now": now, "breakeven_round_trip_bps": None if not math.isfinite(be_bps) else max(be_bps, 0.0),
        "trades_per_year": len(trades) / years if years else None, "status": st,
    }
    out["summary"] = ("Before costs the trades lose money: there is no edge for costs to remove." if gross <= 0 else
                      f"Costs take {paid / gross:.0%} of the gross profit. The edge is gone at {mult:.1f}x today's costs, "  # noqa: E501
                      f"or at about {max(be_bps, 0):.0f} bps a round trip against {now:.0f} now."
                      + (" That margin is thin: one bad assumption about spread or slippage removes it." if st != "pass" else ""))  # noqa: E501
    return _clean(out)


class _LateEntry(BaseStrategy):
    """The same strategy entering one bar late: whatever would have filled on bar i-1 is bought at the open of bar i."""

    def __init__(self, inner: BaseStrategy, bars: pd.DataFrame):
        self.inner = inner
        self.o, self.h, self.l = (bars[k].to_numpy(float) for k in ("open", "high", "low"))

    def prepare(self, bars):
        return self.inner.prepare(bars)

    def entry(self, bars, P, i):
        if i < 1:
            return None
        it = self.inner.entry(bars, P, i - 1)
        if it is None or it.direction == 0 or _fill(it, self.o[i - 1], self.h[i - 1], self.l[i - 1]) is None:
            return None
        return EntryIntent(it.direction, self.o[i], it.stop_dist)

    def exit(self, bars, P, pos, i):
        return self.inner.exit(bars, P, pos, i)


def _windows(mkt: np.ndarray, span: int, k: int, worst: bool) -> list[int]:
    """Start days of the k most extreme non-overlapping ``span``-day market moves."""
    if len(mkt) < span * 2:
        return []
    roll = np.convolve(mkt, np.ones(span), "valid")
    order, picked = np.argsort(roll if worst else -roll), []
    for s in order:
        if all(abs(int(s) - q) >= span for q in picked):
            picked.append(int(s))
        if len(picked) == k:
            break
    return picked


def execution_stress(code: str, bars: pd.DataFrame, params: dict | None = None, cost: CostModel | None = None,
                     warmup: int = WARMUP, draws: int = 1000, seed: int = 11) -> dict:
    """Three ways a live account differs from a backtest, applied to the strategy.

    1. Late entry: every entry is taken one bar later, at that bar's open, with the same stop
       distance. A swing system should barely notice; an edge that vanishes was living in the
       fill, or in a look at the bar it traded on.
    2. Missed trades: each trade is skipped independently with probability 10%, 20% and 30%
       (``draws`` times each). Reported: the 5th-percentile total and the share of runs still in profit.
    3. Hard markets: the three sharpest 30-day falls and the three sharpest 30-day rallies of the
       market in the test period, and what the strategy made in each. Momentum-style rules are
       known to lose in the rebound after a fall (Daniel & Moskowitz 2016).
    """
    cls = load_strategy(code)
    base = simulate(bars, build(cls, params), cost, warmup)
    r = np.array([t["r"] for t in base["trades"]], float)
    if len(r) < 20:
        return _clean({"status": "fail", "summary": f"Only {len(r)} trades: too few to stress.", "trades": len(r)})
    late = simulate(bars, _LateEntry(build(cls, params), bars), cost, warmup)
    rl = np.array([t["r"] for t in late["trades"]], float)
    ev, ev_l = float(r.mean()), float(rl.mean()) if len(rl) else 0.0
    kept = ev_l / ev if ev > 0 else None
    rng = np.random.default_rng(seed)
    skips = []
    for s in (0.1, 0.2, 0.3):
        tot = ((rng.random((draws, len(r))) >= s) * r).sum(1)
        skips.append({"skipped_share": s, "total_r_5th_percentile": float(np.quantile(tot, 0.05)),
                      "total_r_median": float(np.median(tot)), "share_of_runs_profitable": float((tot > 0).mean())})
    daily, mkt = _daily(base, bars)
    d, m, days = daily.to_numpy(float), mkt.to_numpy(float), daily.index
    span = 30

    def rows(worst):
        return [{"from": str(days[s].date()), "to": str(days[s + span - 1].date()),
                 "market_move_pct": float((math.exp(m[s:s + span].sum()) - 1) * 100),
                 "strategy_r": float(d[s:s + span].sum())} for s in sorted(_windows(m, span, 3, worst))]
    falls, rallies = rows(True), rows(False)
    fragile = skips[1]["share_of_runs_profitable"] < 0.95
    st = ("fail" if ev <= 0 or ev_l <= 0 else "warn" if (kept is not None and kept < 0.5) or fragile else "pass")
    out = {
        "trades": int(len(r)),
        "late_entry": {"expectancy_r_as_tested": ev, "expectancy_r_one_bar_late": ev_l, "trades_one_bar_late": int(len(rl)),  # noqa: E501
                       "share_of_expectancy_kept": kept, "total_r_as_tested": float(r.sum()), "total_r_one_bar_late": float(rl.sum())},  # noqa: E501
        "missed_trades": skips, "sharpest_30_day_falls": falls, "sharpest_30_day_rallies": rallies,
        "lost_in_falls": int(sum(x["strategy_r"] < 0 for x in falls)), "lost_in_rallies": int(sum(x["strategy_r"] < 0 for x in rallies)),  # noqa: E501
        "status": st,
    }
    out["summary"] = (
        ("There is no profit to stress. " if ev <= 0 else
         f"Entering one bar late keeps {kept:.0%} of the expectancy ({ev:+.3f}R to {ev_l:+.3f}R). ")
        + f"Skipping 20% of trades at random leaves {skips[1]['share_of_runs_profitable']:.0%} of runs in profit. "
        + (f"It lost money in {out['lost_in_falls']} of {len(falls)} sharp falls and {out['lost_in_rallies']} of {len(rallies)} sharp rallies."  # noqa: E501
           if falls or rallies else ""))
    return _clean(out)


def daily_point(code: str, bars: pd.DataFrame, params: dict, cost: CostModel | None = None,
                warmup: int = WARMUP) -> dict:
    """One configuration's daily P&L in R, for the overfitting matrix. A crash counts as a flat line."""
    try:
        sim = simulate(bars, build(load_strategy(code), params), cost, warmup)
        s = summarize(sim, bars)
        daily, _ = _daily(sim, bars)
        return _clean({"params": params, "daily": daily.round(5).to_numpy(), "sharpe": s["sharpe"], "ev": s["ev_r"],
                       "total": s["total_r"], "n": s["n"]})
    except Exception as e:  # noqa: BLE001
        return {"params": params, "daily": [], "sharpe": 0.0, "ev": 0.0, "total": 0.0, "n": 0,
                "error": f"{type(e).__name__}: {e}"}


def overfit_matrix(columns: list[list[float]], periods_per_year: float = 365.0) -> dict:
    """Probability of backtest overfitting (CSCV) for a set of configurations tried on the same days.

    Each column is one configuration's daily P&L. History is cut into blocks; for every way of
    calling half of them in-sample, the configuration with the best in-sample Sharpe is looked up
    out of sample. PBO is how often it lands in the bottom half there (Bailey, Borwein, López de
    Prado & Zhu 2017). Read it with the second number: how often the in-sample winner LOSES out of
    sample. A flat, profitable plateau gives PBO near 50% (picking among equals is a coin toss) with
    almost no out-of-sample losses, and that is fine. Noise gives PBO near 50% with losses near 50%.
    """
    cols = [np.asarray(c, float) for c in columns if len(c)]
    cols = [c for c in cols if c.std() > 0]
    T = min((len(c) for c in cols), default=0)
    if len(cols) < 4 or T < 120:
        return {"status": "skip", "summary": "This needs at least 4 configurations that trade and 120 days of results.",
                "configs": len(cols), "days": T}
    M = np.column_stack([c[-T:] for c in cols])
    S = 16 if T >= 800 else 12 if T >= 480 else 8
    o = pbo_cscv(M, S)
    ann = math.sqrt(periods_per_year)
    pbo, loss = o["pbo"], o["prob_oos_loss"]
    st = "fail" if loss >= 0.3 else "warn" if pbo >= 0.5 or loss >= 0.15 else "pass"
    out = {"configs": o["configs"], "days": T, "blocks": S, "splits": o["splits"], "pbo": pbo,
           "chance_the_in_sample_winner_loses_out_of_sample": loss,
           "winner_sharpe_in_sample": o["is_sharpe"] * ann, "winner_sharpe_out_of_sample": o["oos_sharpe"] * ann,
           "median_logit": o["median_logit"], "status": st}
    out["summary"] = (
        f"Across {o['splits']} ways of splitting {T} days, the configuration that looked best in-sample finished in the "  # noqa: E501
        f"bottom half out of sample {pbo:.0%} of the time and lost money {loss:.0%} of the time "
        f"(Sharpe {out['winner_sharpe_in_sample']:.2f} in, {out['winner_sharpe_out_of_sample']:.2f} out). "
        + ("Choosing the best setting here is fitting noise." if st == "fail" else
           "The settings are close to interchangeable: the family holds up, but picking the best one adds nothing. Use the "  # noqa: E501
           "middle of the range." if st == "warn" and loss < 0.15 else
           "Some of what the best setting shows is selection, not edge." if st == "warn" else
           "The in-sample winner keeps winning out of sample."))
    return _clean(out)


def overfit_probability(code: str, bars: pd.DataFrame, grid: list[dict], params: dict | None = None,
                        cost: CostModel | None = None, warmup: int = WARMUP) -> dict:
    """Backtest every parameter set in ``grid`` and run :func:`overfit_matrix` on their daily results."""
    pts = [daily_point(code, bars, {**(params or {}), **g}, cost, warmup) for g in grid]
    out = overfit_matrix([p["daily"] for p in pts], _ppy(_daily_index(bars, warmup)))
    out["points"] = [{k: p.get(k) for k in ("params", "sharpe", "ev", "total", "n", "error") if k in p} for p in pts]
    return _clean(out)


def _daily_index(bars: pd.DataFrame, warmup: int) -> pd.Series:
    idx = bars.index[min(warmup, len(bars)):]
    return pd.Series(0.0, index=idx).groupby(idx.normalize()).last()


def _rank(a: np.ndarray) -> np.ndarray:
    return pd.Series(a).rank().to_numpy()


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0


def signal_study(code: str, bars: pd.DataFrame, params: dict | None = None, horizons: tuple[int, ...] = (1, 5, 20),
                 cost: CostModel | None = None) -> dict:
    """Does a feature say anything about what comes next? Measured before any strategy is built on it.

    ``code`` is an indicator file (``def indicator(bars, ...)``). For each line off the price scale and each
    horizon h, the information coefficient is the Spearman rank correlation between the value at a bar's
    close and the return from the NEXT bar's open to the open h bars after that, on samples h bars apart
    so that no two forward returns overlap. Reported with its t-statistic, its sign in each quarter of
    the history, the forward return by fifth of the signal, the gap between the top and bottom fifth
    against the round-trip cost, and the IC left after the signal's link to trailing volatility is
    removed (most "new" features are volatility in disguise). Lines that repaint are refused.
    """
    cost = cost or CostModel()
    fn = load_indicator(code)
    lines = _indicator_lines(fn, bars, params)
    repaints = _repaints(fn, bars, params, lines)
    o, c, n = bars["open"].to_numpy(float), bars["close"].to_numpy(float), len(bars)
    ret = np.diff(np.log(c), prepend=np.log(c[0]))
    vol = pd.Series(ret).rolling(20).std().to_numpy()                 # trailing, includes the signal bar only
    out_lines, best = [], 0.0
    for name, a in lines.items():
        ok = np.isfinite(a)
        if name in repaints:
            out_lines.append({"name": name, "repaints": True})
            continue
        if not ok.any() or np.nanstd(a) == 0:
            continue
        if ok.mean() >= 0.3 and np.median(np.abs(a[ok] / c[ok] - 1)) <= 0.3:
            out_lines.append({"name": name, "on_price_scale": True,
                              "note": "A level, not a signal. Study its distance from price instead."})
            continue
        rows = []
        for h in horizons:
            fwd = np.full(n, np.nan)
            if n > h + 1:
                fwd[:n - h - 1] = np.log(o[h + 1:] / o[1:n - h])
            keep = np.zeros(n, bool)
            keep[WARMUP::h] = True
            m = keep & np.isfinite(a) & np.isfinite(fwd) & np.isfinite(vol)
            k = int(m.sum())
            if k < 100:
                rows.append({"horizon_bars": h, "samples": k, "note": "Fewer than 100 non-overlapping samples."})
                continue
            ra, rf, rv = _rank(a[m]), _rank(fwd[m]), _rank(vol[m])
            ic, xz, yz = _corr(ra, rf), _corr(ra, rv), _corr(rf, rv)
            t = ic * math.sqrt((k - 2) / max(1 - ic * ic, 1e-12))
            den = math.sqrt(max((1 - xz * xz) * (1 - yz * yz), 1e-12))
            parts = [(_corr(x, y) if len(x) >= 25 else 0.0)
                     for x, y in zip(np.array_split(ra, 4), np.array_split(rf, 4), strict=True)]
            q = pd.qcut(pd.Series(ra).rank(method="first"), 5, labels=False).to_numpy()
            fifths = [float(fwd[m][q == j].mean() * 1e4) for j in range(5)]
            step = np.sign(np.diff(fifths))
            rows.append({
                "horizon_bars": h, "samples": k, "ic": ic, "t": t, "ic_after_removing_volatility": (ic - xz * yz) / den,
                "ic_by_quarter_of_history": parts, "quarters_with_the_same_sign": int(sum(np.sign(x) == np.sign(ic) for x in parts)),  # noqa: E501
                "forward_return_bps_by_fifth_low_to_high": fifths, "monotonic": bool(abs(step.sum()) == 4),
                "top_minus_bottom_fifth_bps": fifths[4] - fifths[0], "round_trip_cost_bps": cost.spread_rt * 1e4,
            })
            best = max(best, abs(t) if sum(np.sign(x) == np.sign(ic) for x in parts) >= 3 else min(abs(t), 1.99))
        sa = a[ok]
        out_lines.append({"name": name, "repaints": False, "signal_autocorrelation": _corr(sa[1:], sa[:-1]) if len(sa) > 2 else None,  # noqa: E501
                          "horizons": rows})
    studied = [x for x in out_lines if x.get("horizons")]
    st = "fail" if repaints and not studied else "skip" if not studied else "pass" if best >= 3 else "warn" if best >= 2 else "fail"  # noqa: E501
    summary = ("It repaints: " + ", ".join(sorted(repaints)) + ". A value that changes after the fact cannot be studied or traded."  # noqa: E501
               if repaints and not studied else
               "There is no line off the price scale to study." if not studied else
               f"Strongest |t| is {best:.1f}. " + (
                   "That clears the t of 3 a searched-for signal needs (Harvey, Liu & Zhu 2016) and holds its sign through "  # noqa: E501
                   "the history. It is a reason to build and test a rule, not a result." if st == "pass" else
                   "Above 2 but under 3: with several horizons tried, that is what chance produces. Treat it as weak." if st == "warn" else  # noqa: E501
                   "Nothing here that chance does not explain, or the sign flips between parts of the history."))
    title = (fn.__doc__ or "").strip().split("\n")[0][:80] or "Indicator"
    return _clean({"name": title, "bars": n, "lines": out_lines, "repaints": sorted(repaints), "status": st, "summary": summary,  # noqa: E501
                   "reading": "IC is measured in-sample and before costs. A single-market IC of a few hundredths is what real "  # noqa: E501
                              "signals look like; a large one usually means a leak. Compare the top-minus-bottom gap with the "  # noqa: E501
                              "round-trip cost before building anything."})


# --------------------------------------------------------------------------- #
# raising Sharpe honestly: ensembles, risk-weighted books, volatility targeting
# --------------------------------------------------------------------------- #
def _sr(x: np.ndarray, ppy: float) -> float:
    x = np.asarray(x, float)
    return float(x.mean() / x.std() * math.sqrt(ppy)) if len(x) > 2 and x.std() > 0 else 0.0


def _dd(x: np.ndarray) -> float:
    return float(max_drawdown(np.concatenate([[0.0], np.cumsum(x)]))) if len(x) else 0.0


def _matrix(columns: list[list[float]]) -> np.ndarray:
    """Daily P&L columns cut to the days they all share (the most recent ones)."""
    cols = [np.nan_to_num(np.asarray(c, float)) for c in columns]
    T = min((len(c) for c in cols), default=0)
    return np.column_stack([c[-T:] for c in cols]) if cols and T else np.zeros((0, 0))


def vol_target(daily_r, span: int = 30, cap: float = 2.0, burn: int = 60) -> np.ndarray:
    """Scale each day's result by target volatility over recent volatility, using only the past.

    Recent volatility is an exponentially weighted standard deviation of the results up to
    YESTERDAY; the target is the average of that estimate over all earlier days, so the average
    leverage stays near 1 and nothing from the future enters. The scale is capped at ``cap`` and
    is 1 for the first ``burn`` days. Sizing down when a strategy's own results get wild cuts the
    worst days; whether it raises Sharpe depends on the asset (Harvey et al. 2018) and in-sample
    gains often rest on look-ahead in the scaling (Cederburg et al. 2020), which this avoids.
    """
    x = np.nan_to_num(np.asarray(daily_r, float))
    vol = pd.Series(x).ewm(span=span, min_periods=max(span // 2, 5)).std().shift(1)
    scale = (vol.expanding(burn).mean().shift(1) / vol).clip(upper=cap).to_numpy()
    return x * np.where(np.isfinite(scale), scale, 1.0)


def vol_target_report(daily_r, periods_per_year: float = 365.0, span: int = 30, cap: float = 2.0) -> dict:
    """Before and after volatility targeting: Sharpe, worst drop, worst day, and the fair comparison."""
    x = np.nan_to_num(np.asarray(daily_r, float))
    if len(x) < 250 or x.std() == 0:
        return {"status": "skip", "summary": "Volatility targeting needs about 250 days of results to judge."}
    y = vol_target(x, span, cap)
    lev = float(np.abs(y).sum() / max(np.abs(x).sum(), 1e-12))
    a, b = x[60:], y[60:] / max(lev, 1e-9)                         # same average size, so only the timing differs
    out = {"days": len(x), "sharpe_before": _sr(a, periods_per_year), "sharpe_after": _sr(b, periods_per_year),
           "max_drawdown_r_before": _dd(a), "max_drawdown_r_after_same_size": _dd(b),
           "worst_day_r_before": float(a.min()), "worst_day_r_after_same_size": float(b.min()),
           "average_scale": lev, "span_days": span, "scale_cap": cap}
    ds, dd = out["sharpe_after"] - out["sharpe_before"], 1 - out["max_drawdown_r_after_same_size"] / max(out["max_drawdown_r_before"], 1e-9)  # noqa: E501
    st = "pass" if ds > 0.1 and dd > 0 else "warn" if dd > 0.05 or ds > 0 else "fail"
    out["status"] = st
    out["summary"] = (f"At the same average size, sizing by recent volatility moves the Sharpe from {out['sharpe_before']:.2f} to "  # noqa: E501
                      f"{out['sharpe_after']:.2f} and the worst drop from {out['max_drawdown_r_before']:.1f}R to "
                      f"{out['max_drawdown_r_after_same_size']:.1f}R. "
                      + ("Worth using." if st == "pass" else "It is risk control here, not extra return." if st == "warn"  # noqa: E501
                         else "It does not help this strategy: its stops already size by volatility."))
    return _clean(out)


def ensemble_report(columns: list[list[float]], labels: list[str] | None = None, periods_per_year: float = 365.0,
                    folds: int = 4) -> dict:
    """Trade every sensible setting at once, or pick the best one? Answered out of sample.

    Each column is one parameter set's daily P&L in R. From 40% of the history onwards, in ``folds``
    steps: (a) the setting with the best Sharpe on everything before is traded on the next stretch,
    (b) all settings are traded together at equal risk. The stretches are joined into two
    out-of-sample records. Also reported: the best setting chosen with hindsight over the whole
    history, which is the number a sweep tempts you to quote, and the typical single setting.
    """
    M = _matrix(columns)
    T, N = M.shape if M.size else (0, 0)
    if N < 3 or T < 300:
        return {"status": "skip", "summary": "An ensemble needs at least 3 settings and 300 days of results.", "settings": N, "days": T}  # noqa: E501
    labels = labels or [str(i + 1) for i in range(N)]
    ppy, first = periods_per_year, int(T * 0.4)
    cuts = np.linspace(first, T, folds + 1).astype(int)
    pick, chosen = [], []
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        sd = M[:a].std(0)
        k = int(np.argmax(np.where(sd > 0, M[:a].mean(0) / np.where(sd > 0, sd, 1.0), -9.0)))
        chosen.append(labels[k])
        pick.append(M[a:b, k])
    pick, ens = np.concatenate(pick), M[first:].mean(1)
    singles = np.array([_sr(M[first:, j], ppy) for j in range(N)])
    full = np.array([_sr(M[:, j], ppy) for j in range(N)])
    off = np.corrcoef(M.T)[np.triu_indices(N, 1)] if N > 1 else np.array([1.0])
    out = {
        "settings": N, "days_out_of_sample": int(T - first), "average_correlation_between_settings": float(np.nanmean(off)),  # noqa: E501
        "sharpe_out_of_sample": {"ensemble_of_all": _sr(ens, ppy), "best_picked_on_the_past": _sr(pick, ppy),
                                 "median_single_setting": float(np.median(singles)), "worst_single_setting": float(singles.min())},  # noqa: E501
        "best_setting_with_hindsight": {"setting": labels[int(np.argmax(full))], "sharpe_whole_history": float(full.max())},  # noqa: E501
        "max_drawdown_r_out_of_sample": {"ensemble_of_all": _dd(ens), "best_picked_on_the_past": _dd(pick)},
        "settings_picked_each_fold": chosen,
    }
    e, b = out["sharpe_out_of_sample"]["ensemble_of_all"], out["sharpe_out_of_sample"]["best_picked_on_the_past"]
    st = "fail" if e <= 0 else "pass" if e >= b - 0.05 else "warn"
    out["status"] = st
    out["summary"] = (f"Out of sample the ensemble of all {N} settings has Sharpe {e:.2f}; picking the best setting on past data "  # noqa: E501
                      f"and trading it forward has {b:.2f}; the typical single setting {np.median(singles):.2f}. "
                      + ("Neither makes money out of sample." if st == "fail" else
                         "Trade the ensemble: it needs no choice, so there is nothing to overfit." if st == "pass" else
                         "Picking did better here, but it changes its mind between folds; check the picks are neighbours."))  # noqa: E501
    return _clean(out)


def book_weights(columns: list[list[float]], labels: list[str] | None = None, periods_per_year: float = 365.0) -> dict:
    """How to weight the legs of a book, judged on the half of history the weights never saw.

    Each column is one leg's daily P&L in R. Three schemes are fitted on the first half and traded
    on the second: equal risk (every leg the same), risk parity (each leg sized by one over its
    volatility, so each contributes the same risk) and maximum Sharpe (mean-variance on first-half
    means and covariances). Optimised weights usually lose to the simple ones out of sample because
    means are estimated too poorly (DeMiguel, Garlappi & Uppal 2009). The diversification arithmetic
    is reported too: N legs of Sharpe S and average correlation ρ combine to S·√(N/(1+(N−1)ρ)).
    Also: what each leg adds, as the change in the book's Sharpe when it is left out.
    """
    M = _matrix(columns)
    T, N = M.shape if M.size else (0, 0)
    if N < 2 or T < 200:
        return {"status": "skip", "summary": "A book needs at least 2 legs sharing 200 days of results.", "legs": N, "days": T}  # noqa: E501
    labels = labels or [str(i + 1) for i in range(N)]
    ppy, h = periods_per_year, T // 2
    A, B = M[:h], M[h:]
    sd = np.where(A.std(0) > 0, A.std(0), np.nan)
    eq = np.ones(N) / N
    rp = np.nan_to_num(1 / sd)
    rp = rp / rp.sum() if rp.sum() > 0 else eq
    try:
        ms = np.linalg.solve(np.cov(A.T) + 1e-9 * np.eye(N), A.mean(0))
        ms = ms / np.abs(ms).sum() if np.abs(ms).sum() > 0 else eq
    except np.linalg.LinAlgError:
        ms = eq
    C = np.corrcoef(M.T)
    off = C[np.triu_indices(N, 1)]
    rho = float(np.nanmean(off))
    legs_sr = np.array([_sr(M[:, j], ppy) for j in range(N)])
    whole = _sr(M @ rp, ppy)
    schemes = {"equal_risk": eq, "risk_parity": rp, "max_sharpe": ms}
    rows = {k: {"sharpe_first_half": _sr(A @ w, ppy), "sharpe_second_half_unseen": _sr(B @ w, ppy),
                "max_drawdown_second_half": _dd(B @ w / max(np.abs(w).sum(), 1e-12) * N)} for k, w in schemes.items()}
    adds = [whole - _sr(np.delete(M, j, 1) @ (np.delete(rp, j) / max(np.delete(rp, j).sum(), 1e-12)), ppy) if N > 2 else None  # noqa: E501
            for j in range(N)]
    mean_s = float(legs_sr.mean())
    out = {
        "legs": [{"leg": labels[j], "sharpe": float(legs_sr[j]), "risk_parity_weight": float(rp[j]),
                  "risk_multiplier": float(rp[j] * N), "sharpe_added_to_the_book": adds[j]} for j in range(N)],
        "days": T, "average_correlation": rho, "average_leg_sharpe": mean_s,
        "sharpe_the_arithmetic_predicts": mean_s * math.sqrt(N / max(1 + (N - 1) * rho, 1e-9)),
        "book_sharpe_risk_parity_whole_history": whole, "schemes": rows,
    }
    best = max(rows, key=lambda k: rows[k]["sharpe_second_half_unseen"])
    drag = [labels[j] for j in range(N) if adds[j] is not None and adds[j] < -0.05]
    st = "fail" if whole <= 0 else "warn" if rho > 0.6 or whole < legs_sr.max() else "pass"
    out["status"] = st
    out["summary"] = (
        f"{N} legs with an average Sharpe of {mean_s:.2f} and average correlation {rho:.2f} combine to {whole:.2f} at risk parity. "  # noqa: E501
        f"On the unseen second half: equal risk {rows['equal_risk']['sharpe_second_half_unseen']:.2f}, risk parity "
        f"{rows['risk_parity']['sharpe_second_half_unseen']:.2f}, optimised {rows['max_sharpe']['sharpe_second_half_unseen']:.2f}. "  # noqa: E501
        + ("The optimised weights won this time; they rarely repeat, so prefer risk parity unless it wins by a wide margin. "  # noqa: E501
           if best == "max_sharpe" else "Simple weights held up at least as well as optimised ones. ")
        + (f"Legs that lower the book's Sharpe: {', '.join(drag)}. " if drag else "")
        + ("The legs are mostly the same bet: more of them will not smooth the book much." if rho > 0.6 else ""))
    return _clean(out)
