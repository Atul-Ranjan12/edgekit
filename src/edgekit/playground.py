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
from .validation import deflated_sharpe, permute_ohlc

__all__ = [
    "StrategyError", "load_strategy", "strategy_params", "build", "make_bars", "simulate",
    "summarize", "backtest", "anatomy", "audit", "gate_sample", "gate_costs", "gate_consistency",
    "gate_beta", "sweep_grid", "sweep_point", "gate_plateau", "perm_batch", "gate_permutation",
    "gate_deflated", "gate_transfer", "verdict", "holdout",
    "entry_profile", "random_twin", "random_batch", "gate_random",
]

WARMUP = 210
DAY = 86_400.0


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
    3. An intrabar entry whose bar also touches the stop is booked as a loss — bar data
       cannot say which came first, so the pessimistic answer is used.
    4. Equity is marked to market every bar. Exit-booked equity hides the drawdown of
       positions that are still open.
    """
    cost = cost or CostModel()
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(bars)
    per_day = DAY / _step_seconds(bars.index)
    if P is None:
        P = strat.prepare(bars)
    if not isinstance(P, dict):
        raise StrategyError("prepare() must return a dict of indicator arrays.")
    trades: list[dict] = []
    mtm = np.zeros(n)
    realized = 0.0
    in_market = 0
    unfilled = bad_exit = 0
    pos = None

    def close(i, px, reason):
        nonlocal realized, pos
        days = (i - pos["ei"]) / per_day
        gross = pos["d"] * (px - pos["e"]) / pos["rpx"]
        fee = cost.r_cost(pos["e"], pos["rpx"], days)
        trades.append({"ei": pos["ei"], "xi": i, "dir": pos["d"], "entry": pos["e"], "exit": px,
                       "stop_dist": pos["rpx"], "stop0": pos["e"] - pos["d"] * pos["rpx"], "gross": gross, "cost": fee,
                       "r": gross - fee, "level": pos["level"], "reason": reason})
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
                        pos = {"d": d, "e": e, "stop": e - d * rpx, "rpx": rpx, "ei": i, "level": float(intent.level)}
                        in_market += 1
                        hit = l[i] <= pos["stop"] if d > 0 else h[i] >= pos["stop"]
                        if hit and not _same(pos["level"], c[i]):
                            close(i, pos["stop"], "stop (entry bar)")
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
            mtm[i] += (pos["d"] * (c[i] - pos["e"]) / pos["rpx"]
                       - cost.r_cost(pos["e"], pos["rpx"], (i - pos["ei"]) / per_day))
    if pos is not None:
        close(n - 1, c[-1], "end of data")
        mtm[-1] = realized
    return {"trades": trades, "mtm": mtm, "P": P, "unfilled": unfilled, "bad_exit": bad_exit,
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
        "sharpe": sharpe(daily.to_numpy(), 365.0), "ann_r": ann,
        "max_dd_r": float(mdd), "booked_dd_r": float(booked), "mar": float(ann / mdd) if mdd > 0 else 0.0,
        "avg_bars": float(np.mean([t["xi"] - t["ei"] for t in tr])) if tr else 0.0,
        "exposure": float(sim["exposure"]), "unfilled": int(sim["unfilled"]), "bad_exit": int(sim["bad_exit"]),
        "long": _side(r[d > 0]), "short": _side(r[d < 0]),
        "hold_return": float(bh[-1] - 1), "hold_sharpe": sharpe(mkt.to_numpy(), 365.0),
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
        "years": _by_year(sim["trades"], bars), "notes": _notes(s),
        "trades": [{**x, "et": int(t[x["ei"]]), "xt": int(t[x["xi"]])} for x in sim["trades"]],
        "equity": {"t": (daily.index.as_unit("ns").asi8 // 1_000_000_000).tolist(),
                   "r": daily.cumsum().round(4).tolist()},
        "overlays": {k: [None if not math.isfinite(x) else float(f"{x:.7g}") for x in v.tolist()]
                     for k, v in _overlays(sim["P"], bars).items()},
    })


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


def _stub(bars, i, px):
    """History through bar i, where bar i has traded only as far as px and no further."""
    t = bars.iloc[: i + 1].copy()
    o = float(t["open"].iloc[i])
    t.iloc[i, [t.columns.get_loc(k) for k in ("high", "low", "close")]] = [max(o, px), min(o, px), px]
    if "volume" in t.columns:
        t.iloc[i, t.columns.get_loc("volume")] = 0.0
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
    pos = {"d": trade["dir"], "e": trade["entry"], "stop": trade["stop0"], "rpx": trade["stop_dist"], "ei": i,
           "level": trade["level"]}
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
    if not any(x["ei"] == i and x["dir"] == t["dir"] and _same(x["entry"], t["entry"]) for x in a):
        return False
    if j == i or t["reason"] == "end of data":
        return True
    return any(x["ei"] == i and x["xi"] == j and _same(x["exit"], t["exit"]) and x["reason"] != "end of data"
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


def gate_sample(stats: dict) -> dict:
    """Gate 2 — enough independent bets to say anything at all."""
    n = stats["n"]
    st = "fail" if n < 30 else "warn" if n < 100 else "pass"
    return _gate("sample", "Sample size", st, f"{n} trades over {stats['years']:.1f} years"
                 + ("" if n >= 100 else ". Under 100, luck dominates." if n >= 30 else ". Under 30 proves nothing."),
                 n=n)


def gate_costs(code: str, bars: pd.DataFrame, params: dict | None = None, cost: CostModel | None = None,
               warmup: int = WARMUP) -> dict:
    """Gate 3 — costs at 1x, 2x and 3x. A real edge degrades; a fake one collapses."""
    cost = cost or CostModel()
    cls = load_strategy(code)
    rows = []
    for m in (1.0, 2.0, 3.0):
        s = simulate(bars, build(cls, params), cost.scaled(m), warmup)
        r = np.array([t["r"] for t in s["trades"]], float)
        rows.append({"mult": m, "ev": float(r.mean()) if len(r) else 0.0, "pf": _pf(r), "total": float(r.sum())})
    e1, e2, e3 = (x["ev"] for x in rows)
    if cost.spread_rt < 0.0005:
        return _gate("costs", "Cost stress", "fail", "Round-trip cost is set below 5 bps. No retail venue charges that "
                     "once slippage is counted.", rows=rows)
    st = "fail" if e1 <= 0 or e2 <= 0 else "warn" if e3 <= 0 else "pass"
    msg = f"Expectancy {e1:+.3f}R at 1x cost, {e2:+.3f}R at 2x, {e3:+.3f}R at 3x."
    return _gate("costs", "Cost stress", st, msg, rows=rows)


def gate_consistency(code: str, bars: pd.DataFrame, params: dict | None = None, cost: CostModel | None = None,
                     warmup: int = WARMUP, k: int = 6) -> dict:
    """Gate 4 — profit spread through time, not carried by one episode or five trades."""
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
    st = "fail" if npos < 4 or wo_best <= 0 else "warn" if npos < 5 or wo5 <= 0 else "pass"
    msg = f"{npos} of {len(blocks)} time blocks made money; {wo_best:+.1f}R remains without the best block"
    msg += f", {wo5:+.1f}R without the top 2% of trades."
    return _gate("consistency", "Walk-forward blocks", st, msg, blocks=blocks, without_best=wo_best, without_top=wo5)


def gate_beta(code: str, bars: pd.DataFrame, params: dict | None = None, cost: CostModel | None = None,
              warmup: int = WARMUP) -> dict:
    """Gate 5 — is it alpha, or the market with extra steps? Newey-West t on the intercept."""
    cls = load_strategy(code)
    sim = simulate(bars, build(cls, params), cost, warmup)
    y, x = (s.to_numpy(float) for s in _daily(sim, bars))
    if len(y) < 60 or y.std() == 0 or x.std() == 0:
        return _gate("beta", "Alpha, not beta", "fail", "Not enough daily history to separate alpha from beta.")
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    se = newey_west_se(X, y - X @ b, lags=10)
    t = float(b[0] / se[0]) if se[0] > 0 else 0.0
    corr = float(np.corrcoef(x, y)[0, 1])
    st = "pass" if t >= 2 else "warn" if t >= 1.3 else "fail"
    return _gate("beta", "Alpha, not beta", st,
                 f"After removing market exposure, alpha is {b[0] * 365:+.1f}R a year (t = {t:.2f}). "
                 f"Correlation with holding the coin: {corr:+.2f}.", alpha=float(b[0] * 365), t=t, corr=corr)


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


def gate_plateau(base_sharpe: float, points: list[dict]) -> dict:
    """Gate 6 — neighbours should look like the chosen point. A lone spike is overfitting."""
    if not points:
        return _gate("plateau", "Parameter plateau", "warn", "No numeric parameters to sweep.", points=[])
    sh = np.array([p["sharpe"] for p in points], float)
    pos, med = float((sh > 0).mean()), float(np.median(sh))
    keep = med / base_sharpe if base_sharpe > 0 else 0.0
    st = "fail" if base_sharpe <= 0 or pos < 0.7 or keep < 0.4 else "warn" if pos < 0.9 or keep < 0.65 else "pass"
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
        except Exception:  # noqa: BLE001 — a crash on noise must not flatter the strategy
            out.append(0.0)
    return out


def gate_permutation(real: float, null: list[float]) -> dict:
    """Gate 7 — how often does a shuffled market do as well? The decisive test."""
    a = np.asarray(null, float)
    p = float((a >= real).sum() + 1) / (len(a) + 1)
    st = "fail" if p >= 0.05 or real <= 0 else "warn" if p >= 0.01 else "pass"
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
    flat = max((1.0 - exposure) * max(n_bars - warmup, 1), 1.0)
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


def gate_random(real_ev: float, null: list[float | None]) -> dict:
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
    st = "pass" if p < 0.05 and real_ev > med else "warn" if p < 0.15 else "fail"
    return _gate("random", title, st,
                 f"p = {p:.3f}. The real entries earn {real_ev:+.3f}R a trade; random entries with the same exits earn "
                 f"{med:+.3f}R (median of {len(a)}). " + ("The entry adds timing." if st == "pass" else
                 "Most of the result comes from the exits and the market, not from when it enters." if st == "fail" else
                 "The entry adds a little, not convincingly."), p=p, real=real_ev, median=med, null=a.round(4).tolist())


def gate_deflated(daily_r: list[float], n_trials: int, trial_sharpes: list[float] | None = None) -> dict:
    """Gate 8 — deflate the Sharpe by every configuration tried on this market."""
    n_trials = max(int(n_trials), 1)
    ts = np.asarray(trial_sharpes or [], float) / math.sqrt(365.0)
    sd = float(ts.std(ddof=1)) if len(ts) >= 10 and ts.std() > 0 else None
    # the spread across near-identical variants can be tiny; never deflate by less than sampling error
    if sd is not None:
        sd = max(sd, 1.0 / math.sqrt(max(len(daily_r), 2)))
    d = deflated_sharpe(np.asarray(daily_r, float), n_trials=n_trials, sr_std=sd)
    st = "pass" if d >= 0.95 else "warn" if d >= 0.8 else "fail"
    return _gate("deflated", "Deflated Sharpe", st,
                 f"{d:.0%} probability the Sharpe is real after {n_trials} "
                 f"configuration{'s' if n_trials != 1 else ''} tried on this market.", dsr=d, trials=n_trials)


def gate_transfer(rows: list[dict]) -> dict:
    """Gate 9 — the same rules, untouched, on other coins."""
    rows = [r for r in rows if r.get("n", 0) >= 10]
    if not rows:
        return _gate("transfer", "Transfer to other coins", "skip", "No comparable markets were available.", rows=[])
    good = sum(r["ev"] > 0 for r in rows)
    st = "pass" if good * 2 > len(rows) else "warn"
    return _gate("transfer", "Transfer to other coins", st,
                 f"Profitable without retuning on {good} of {len(rows)} other markets.", rows=rows)


def verdict(gates: list[dict]) -> dict:
    """One failure kills. Warnings mean unproven. Nothing is averaged."""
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
