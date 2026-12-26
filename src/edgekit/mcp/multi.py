"""Research across markets: one rule pooled over many symbols, a trade hedged with a second leg, and a universe ranked
bar by bar. The engine trades one instrument, so these are built on top of it and say where they approximate."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .. import playground as pg
from .workspace import ToolError


def _daily(index, incs_total: np.ndarray) -> pd.Series:
    return pd.Series(incs_total, index=index.normalize()).groupby(level=0).sum()


def pooled(runs: list[dict], cost_rt_bps: float) -> dict:
    """runs: stored runs of ONE rule on several symbols -> pooled expectancy, by-year, breakeven cost, per-symbol table."""
    tr = [(r["market"]["symbol"], t) for r in runs for t in r["trades"]]
    if len(tr) < 10:
        raise ToolError(f"Only {len(tr)} trades across the pool: too few to say anything.")
    r_ = np.array([t["r"] for _, t in tr], float)
    gross = np.array([t.get("gross", t["r"]) for _, t in tr], float)
    cost = gross - r_
    daily = pd.concat([pd.Series(np.diff(np.asarray(r["equity"]["r"], float), prepend=0.0),
                                 index=pd.to_datetime(r["equity"]["t"], unit="s")) for r in runs], axis=1).fillna(0.0)
    book = daily.mean(axis=1).to_numpy()                       # equal risk on every symbol
    span = max((daily.index[-1] - daily.index[0]).days, 1)
    ppy = 365.0 if len(daily) / span > 0.85 else 252.0
    years: dict[int, list] = {}
    for _, t in tr:
        years.setdefault(pd.Timestamp(t["et"], unit="s").year, []).append(t["r"])
    per = []
    for r in runs:
        s = r["stats"]
        per.append({"symbol": r["market"]["symbol"], "run_id": r["id"], "trades": s["n"], "expectancy_r": s["ev_r"], "win_rate": s["win_rate"],
                    "sharpe": s["sharpe"], "total_r": s["total_r"], "audit": (r.get("audit") or {}).get("status")})
    wk = daily.groupby(np.arange(len(daily)) // 7).sum()
    cc = wk.corr().to_numpy() if daily.shape[1] > 1 else np.ones((1, 1))
    avg_corr = float(cc[np.triu_indices_from(cc, 1)].mean()) if daily.shape[1] > 1 else None
    sd = r_.std()
    n_eff = len(r_) / (1 + (daily.shape[1] - 1) * max(avg_corr or 0.0, 0.0)) if daily.shape[1] > 1 else len(r_)
    pos = [x for x in per if x["expectancy_r"] > 0]
    dirs = np.array([t["dir"] for _, t in tr], float)

    def one_side(k):
        x = r_[k]
        s_ = x.std() if len(x) > 1 else 0.0
        return {"trades": int(len(x)), "expectancy_r": float(x.mean()) if len(x) else None, "win_rate": float((x > 0).mean()) if len(x) else None,
                "total_r": float(x.sum()), "t_of_expectancy": float(x.mean() / s_ * math.sqrt(len(x))) if s_ > 0 else None}
    return pg._clean({
        "long": one_side(dirs > 0), "short": one_side(dirs < 0),
        "symbols": len(runs), "trades": len(r_), "expectancy_r": float(r_.mean()), "expectancy_r_before_costs": float(gross.mean()),
        "win_rate": float((r_ > 0).mean()), "profit_factor": float(r_[r_ > 0].sum() / max(-r_[r_ <= 0].sum(), 1e-9)),
        "t_of_expectancy": float(r_.mean() / sd * math.sqrt(len(r_))) if sd > 0 else 0.0,
        "t_of_expectancy_allowing_for_correlated_symbols": float(r_.mean() / sd * math.sqrt(max(n_eff, 1))) if sd > 0 else 0.0,
        "average_weekly_correlation_between_symbols": avg_corr,
        "equal_risk_book": {"sharpe": pg._sr(book, ppy), "total_r_per_symbol": float(book.sum()), "max_drawdown_r": pg._dd(book),
                            "note": "each day's result averaged over the symbols: one unit of risk split equally"},
        "breakeven_round_trip_bps": float(cost_rt_bps * gross.mean() / cost.mean()) if cost.mean() > 0 and gross.mean() > 0 else None,
        "cost_r_per_trade": float(cost.mean()),
        "symbols_with_positive_expectancy": f"{len(pos)} of {len(per)}",
        "by_year": [{"year": y, "trades": len(v), "expectancy_r": float(np.mean(v)), "total_r": float(np.sum(v))} for y, v in sorted(years.items())],
        "by_symbol": sorted(per, key=lambda x: -x["expectancy_r"]),
        "reading": "The pooled expectancy is the estimate; its t allowing for correlation is the honest one (trades on coins that "
                   "move together are not independent). A rule that is real is positive on most symbols, not carried by one. "
                   "breakeven_round_trip_bps assumes costs scale with the round trip.",
    })


def pooled_gates(frames: list, runs: list[dict], perms: int = 200, twins: int = 30) -> dict:
    """The gauntlet's cost, beta, random-entry and permutation gates on the POOL: per-coin gauntlets say nothing at 10 to
    30 trades a coin, the pool of them can. Seeds are shared across symbols, so twin k (or shuffle k) is one whole pool."""
    tr = [t for r in runs for t in r["trades"]]
    r_ = np.array([t["r"] for t in tr], float)
    cost = np.array([t.get("gross", t["r"]) - t["r"] for t in tr], float)
    rows = [{"mult": k, "expectancy_r": float((r_ - (k - 1) * cost).mean()), "total_r": float((r_ - (k - 1) * cost).sum())} for k in (1.0, 2.0, 3.0)]
    gates = [{"gate": "costs", "status": "pass" if rows[1]["expectancy_r"] > 0 else "warn" if rows[0]["expectancy_r"] > 0 else "fail",
              "summary": "Pooled expectancy " + ", ".join(f"{x['expectancy_r']:+.3f}R at {x['mult']:g}x cost" for x in rows) + ".", "rows": rows}]
    daily = pd.concat([pd.Series(np.diff(np.asarray(r["equity"]["r"], float), prepend=0.0),
                                 index=pd.to_datetime(r["equity"]["t"], unit="s")) for r in runs], axis=1).fillna(0.0)
    mk = pd.concat([np.log(f.bars["close"]).diff().groupby(f.bars.index.normalize()).sum() for f in frames], axis=1).mean(axis=1)
    j = pd.concat([daily.mean(axis=1), mk], axis=1).dropna()
    y, x = j.iloc[:, 0].to_numpy(float), j.iloc[:, 1].to_numpy(float)
    if len(y) >= 60 and y.std() > 0 and x.std() > 0:
        X = np.column_stack([np.ones(len(x)), x])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        se = pg.newey_west_se(X, y - X @ b, lags=10)
        t = float(b[0] / se[0]) if se[0] > 0 else 0.0
        R = pg.gauntlet_rules(None)
        gates.append({"gate": "beta", "status": "pass" if t >= R["alpha_t_pass"] else "warn" if t >= R["alpha_t_warn"] else "fail",
                      "summary": f"The equal-risk pool against the equal-weight market of its own symbols: alpha t = {t:.2f}, correlation "
                                 f"{float(np.corrcoef(x, y)[0, 1]):+.2f}.", "t": t, "corr": float(np.corrcoef(x, y)[0, 1])})
    else:
        gates.append({"gate": "beta", "status": "skip", "summary": "Not enough daily history to separate alpha from beta."})
    if r_.sum() <= 0:
        gates += [{"gate": g, "status": "skip", "summary": "Not run. The pool already loses money after costs."} for g in ("random", "permutation")]
        return {"gates": gates}
    tw_seeds, pm_seeds = list(range(twins)), list(range(perms))
    tw_sum, tw_n, tw_bad = np.zeros(twins), 0, np.zeros(twins, bool)
    nulls = np.zeros(perms)
    for f, r in zip(frames, runs, strict=True):
        n_tr = len(r["trades"])
        if n_tr:
            prof = pg.entry_profile(r["trades"], len(f.bars), r["stats"]["exposure"])
            ev = pg.random_batch(f.code, f.bars, tw_seeds, prof, f.params, f.cost)
            tw_bad |= np.array([e is None for e in ev])
            tw_sum += np.array([0.0 if e is None else e for e in ev]) * n_tr       # weight each symbol's twin by its trades
            tw_n += n_tr
        nulls += np.asarray(pg.perm_batch(f.code, f.bars, pm_seeds, f.params, f.cost), float)
    g = pg.gate_random(float(r_.mean()), [None if b_ else float(v) for v, b_ in zip(tw_sum / max(tw_n, 1), tw_bad, strict=True)], None)
    gates.append({"gate": "random", "status": g["status"], "summary": g["summary"] + f" Pooled over {len(runs)} symbols, {twins} twin pools."})
    g = pg.gate_permutation(float(r_.sum()), nulls.tolist(), None)
    mark = pg.gauntlet_rules(None)["perm_p_pass"]
    short = 1.0 / (perms + 1) >= mark
    gates.append({"gate": "permutation", "status": g["status"],
                  "summary": g["summary"] + (f" With {perms} shuffles the smallest p possible is {1.0 / (perms + 1):.3f}, which is not "
                                             f"below the pass mark of {mark:g}: this gate CANNOT pass at this count; use at least "
                                             f"{int(math.ceil(1.0 / mark))} permutations." if short else "") + f" Each shuffle shuffles every symbol and sums the pool ({perms} shuffled pools; each symbol "
                             "is shuffled on its own, so what the symbols share is not kept: a rule that only rides the common "
                             "move passes this more easily than it should, and the beta gate is the check on that)."})
    bad = [x["gate"] for x in gates if x["status"] == "fail"]
    warn = [x["gate"] for x in gates if x["status"] == "warn"]
    return {"gates": gates, "verdict": "killed" if bad else "unproven" if warn else "survived these four",
            "about": "Four of the gauntlet's ten gates, on the pooled trades. Causality is audited per symbol above. Plateau, "
                     "walk-forward, transfer, sample and deflation are not pooled here: 'survived these four' is not 'survived the gauntlet'."}


def hedged(f, sim: dict, hsym: str, beta, cost, window: int = 180, least: int = 10) -> dict:
    """The strategy's trades with a second leg: short beta x the hedge market for a long, long for a short. Both legs are
    marked to market on every bar and both pay costs. beta: a number, or 'rolling' (trailing OLS beta, known at entry)."""
    bars = f.bars
    col = f"{hsym}_close"
    if col not in bars.columns:
        raise ToolError(f"hedge {hsym}: that market is not joined to these bars. Fetch it at this timeframe first.")
    c, hc, n = bars["close"].to_numpy(float), bars[col].to_numpy(float), len(bars)
    ret, hret = np.diff(np.log(c), prepend=np.nan), np.diff(np.log(hc), prepend=np.nan)
    if beta in (None, "", "rolling"):
        hs = pd.Series(hret)
        bser = (pd.Series(ret).rolling(window, min_periods=60).cov(hs) / hs.rolling(window, min_periods=60).var()).shift(1).to_numpy()
        how = f"trailing {window}-bar beta, as known at the bar before entry"
    else:
        try:
            bser, how = np.full(n, float(beta)), f"fixed beta {float(beta):g}"
        except (TypeError, ValueError) as e:
            raise ToolError("beta is a number, or 'rolling'.") from e
    per_day = pg.DAY / pg._step_seconds(bars.index)
    plain, hed = np.zeros(n), np.zeros(n)
    rows = []
    for t in sim["trades"]:
        a, z, d, e, rpx, size = t["ei"], t["xi"], t["dir"], t["entry"], t["stop_dist"], t.get("size", 1.0)
        k = np.arange(a, z + 1)
        b_ = bser[a] if np.isfinite(bser[a]) else 0.0
        h0 = hc[a - 1] if a > 0 and np.isfinite(hc[a - 1]) else hc[a]
        days = (k - a) / per_day
        p1 = size * (d * (c[k] - e) / rpx - (cost.spread_rt * e + cost.swap_day * e * days) / rpx)
        p1[-1] = t["r"]
        leg2 = size * (-d * b_ * (np.nan_to_num(hc[k] / h0, nan=1.0) - 1.0) * e / rpx
                       - abs(b_) * (cost.spread_rt * e + cost.swap_day * e * days) / rpx)
        plain[a:z + 1] += np.diff(p1, prepend=0.0)
        hed[a:z + 1] += np.diff(p1 + leg2, prepend=0.0)
        rows.append((t["r"], float(p1[-1] + leg2[-1]), float(leg2[-1]), b_, pd.Timestamp(bars.index[a]).year))
    if len(rows) < max(least, 1):
        raise ToolError(f"Only {len(rows)} trades: too few to judge a hedge.")
    R = np.array(rows, float)
    w = sim["warmup"]
    dp, dh = _daily(bars.index[w:], plain[w:]), _daily(bars.index[w:], hed[w:])
    hm = pd.Series(np.nan_to_num(hret[w:]), index=bars.index[w:].normalize()).groupby(level=0).sum()
    span = max((dp.index[-1] - dp.index[0]).days, 1)
    ppy = 365.0 if len(dp) / span > 0.85 else 252.0

    def side(r, d):
        sd = r.std()
        return {"expectancy_r": float(r.mean()), "win_rate": float((r > 0).mean()), "total_r": float(r.sum()),
                "t_of_expectancy": float(r.mean() / sd * math.sqrt(len(r))) if sd > 0 else 0.0,
                "sharpe": pg._sr(d.to_numpy(), ppy), "max_drawdown_r": pg._dd(d.to_numpy()),
                "correlation_of_daily_result_with_the_hedge_market": pg._corr(d.to_numpy(), hm.to_numpy())}
    return {"_raw": {"R": R, "plain": dp, "hedged": dh}, **pg._clean({
        "hedge": hsym, "beta": how, "average_beta_at_entry": float(R[:, 3].mean()), "trades": len(R),
        "unhedged": side(R[:, 0], dp), "hedged": side(R[:, 1], dh),
        "hedge_leg_alone_r": {"total": float(R[:, 2].sum()), "per_trade": float(R[:, 2].mean())},
        "by_year": [{"year": int(y), "trades": int((R[:, 4] == y).sum()), "unhedged_r": float(R[R[:, 4] == y, 0].sum()),
                     "hedged_r": float(R[R[:, 4] == y, 1].sum())} for y in sorted(set(R[:, 4]))],
        "model": "The hedge leg is opened at the hedge market's last close before the entry bar and marked at each bar close to "
                 "the exit bar's close; it pays the same round trip and financing as the first leg, scaled by |beta|. The first "
                 "leg's stop still decides the exit: the hedge has none. R stays the first leg's risk unit, so a hedged trade can "
                 "lose more than 1 R.",
        "reading": "If the hedged expectancy holds up, the edge is in the coin against the market. If it falls to zero, the "
                   "strategy was the market with extra steps. The correlation line shows how much market is left.",
    })}


def pooled_t(r_: np.ndarray, daily: pd.DataFrame) -> dict:
    """t of a pooled expectancy, plain and allowing for symbols that move together (the method of pooled())."""
    m = daily.shape[1]
    wk = daily.groupby(np.arange(len(daily)) // 7).sum()
    cc = wk.corr().to_numpy() if m > 1 else np.ones((1, 1))
    avg = float(np.nanmean(cc[np.triu_indices_from(cc, 1)])) if m > 1 else None
    avg = avg if avg is None or math.isfinite(avg) else 0.0
    sd = r_.std()
    n_eff = len(r_) / (1 + (m - 1) * max(avg or 0.0, 0.0)) if m > 1 else len(r_)
    return {"t": float(r_.mean() / sd * math.sqrt(len(r_))) if sd > 0 else 0.0,
            "t_corr": float(r_.mean() / sd * math.sqrt(max(n_eff, 1))) if sd > 0 else 0.0, "avg_corr": avg}


def cross_section(code: str, frames: dict, params: dict | None, hold: int, tail: float, cost, line: str | None = None) -> dict:
    """Rank a universe on a signal at every bar close; long the top tail and short the bottom, equal weight, entered at the
    next open and held for hold bars. frames: {symbol: bars}, same timeframe."""
    fn = pg.load_indicator(code)
    idx = None
    for b in frames.values():
        idx = b.index if idx is None else idx.union(b.index)
    syms = sorted(frames)
    S, O = np.full((len(idx), len(syms)), np.nan), np.full((len(idx), len(syms)), np.nan)
    for j, s in enumerate(syms):
        b = frames[s]
        got = pg._indicator_lines(fn, b, params, limit=10 ** 6)
        name = line or next(iter(got))
        if name not in got:
            raise ToolError(f"The indicator has no line '{name}'. Lines: {', '.join(got)}.")
        pos = idx.get_indexer(b.index)
        S[pos, j], O[pos, j] = np.asarray(got[name], float), b["open"].to_numpy(float)
    diag = fn.__dict__.get("last_diagnostics")            # of the last market: a note about the calculation, not a line
    n, m = S.shape
    k = max(1, int(round(tail * m)))
    if m < 4 or 2 * k > m:
        raise ToolError(f"A cross-section needs at least 4 markets and room for two tails; got {m} with {k} in each tail.")
    per_day = pg.DAY / pg._step_seconds(idx)
    fwd = np.full((n, m), np.nan)
    if n > hold + 1:
        fwd[:n - hold - 1] = np.log(O[hold + 1:] / O[1:n - hold])
    ok = np.isfinite(S) & np.isfinite(fwd)
    rows = np.flatnonzero((ok.sum(1) >= max(4, 2 * k)) & (np.arange(n) >= pg.WARMUP))
    if len(rows) < 60 * hold:
        raise ToolError(f"Only {len(rows)} bars have enough markets with a signal and a forward return. Fetch a longer or wider universe.")
    out = np.full((n, 5), np.nan)                              # spread, long excess, short excess, rank IC, turnover
    prev_l: dict[int, set] = {}
    prev_s: dict[int, set] = {}
    phase0 = int(rows[0] % hold)
    held: dict[int, tuple] = {}
    for i in rows:
        v = np.flatnonzero(ok[i])
        order = v[np.argsort(S[i, v], kind="stable")]
        lo, hi = order[:k], order[-k:]
        uni = fwd[i, v].mean()
        ph = int(i % hold)
        tl = 1.0 if ph not in prev_l else 1 - len(prev_l[ph] & set(hi)) / k
        tsh = 1.0 if ph not in prev_s else 1 - len(prev_s[ph] & set(lo)) / k
        prev_l[ph], prev_s[ph] = set(hi), set(lo)
        if ph == phase0:
            held[int(i)] = (hi, lo)
        out[i] = (fwd[i, hi].mean() - fwd[i, lo].mean(), fwd[i, hi].mean() - uni, uni - fwd[i, lo].mean(),
                  pg._corr(pg._rank(S[i, v]), pg._rank(fwd[i, v])), (tl + tsh) / 2)
    R = out[rows]
    ph0 = rows % hold == phase0                                # ONE non-overlapping chain: a new portfolio every hold bars
    ic_all, ic = R[:, 3], R[ph0, 3]
    sign = 1.0 if np.nanmean(ic_all) >= 0 else -1.0            # trade it the way the rank correlation points
    spread_all = sign * R[:, 0]
    turn_all = 2 * R[:, 4] * cost.spread_rt                    # two sides: every replaced name pays a round trip
    fin = 2 * cost.swap_day * hold / per_day                   # financing on both sides for the holding period
    net_all = spread_all - turn_all - fin
    g, tc, x = spread_all[ph0], turn_all[ph0], net_all[ph0]
    sd, sdg = x.std(), g.std()
    per_year = 365.0 * per_day / hold
    yrs = pd.DatetimeIndex(idx[rows[ph0]]).year
    t_net = float(x.mean() / sd * math.sqrt(len(x))) if sd > 0 else 0.0
    chains = [float(net_all[rows % hold == p_].mean() * 1e4) for p_ in range(hold) if (rows % hold == p_).any()]
    lr = np.zeros((n, m))
    lr[:-1] = np.nan_to_num(np.log(O[1:] / O[:-1]), nan=0.0, posinf=0.0, neginf=0.0)       # bar j: open j to open j+1
    pnl = np.zeros(n)
    for j_, i in enumerate(rows[ph0]):                         # the chain marked bar by bar, for a daily series
        hi, lo = held[int(i)]
        a_, z_ = i + 1, min(i + 1 + hold, n)
        pnl[a_:z_] += sign * (lr[a_:z_][:, hi].mean(1) - lr[a_:z_][:, lo].mean(1))
        if a_ < n:
            pnl[a_] -= tc[j_] + fin
    first = int(rows[ph0][0]) + 1
    daily = pd.Series(pnl[first:] * 100.0, index=pd.DatetimeIndex(idx[first:]).normalize()).groupby(level=0).sum()
    every = {"what": "every bar starts a portfolio, so the portfolios overlap: more data in the average, but its periods are not "
                     "independent and nobody can trade all of them at this size. Shown for comparison only.",
             "bars_ranked": int(len(rows)), "gross_bps": float(spread_all.mean() * 1e4), "net_bps": float(net_all.mean() * 1e4),
             "rank_ic_mean": float(np.nanmean(ic_all)), "chains": len(chains),
             "share_of_chains_with_a_positive_net": float(np.mean([c_ > 0 for c_ in chains])),
             "net_bps_of_the_worst_and_best_chain": [min(chains), max(chains)]}
    if (net_all.mean() > 0) != (x.mean() > 0) or (np.nanmean(ic_all) > 0) != (np.nanmean(ic) > 0):
        every["WARNING"] = ("The every-bar average and the headline chain DISAGREE IN SIGN. The result depends on which bar the "
                            "portfolios start on: treat it as noise until it holds across chains.")
    return pg._clean({
        "markets": m, "in_each_tail": k, "hold_bars": hold,
        "headline_is": f"ONE non-overlapping chain: a new portfolio every {hold} bars, each held to the next. Every figure below is "
                       "of that chain unless it says otherwise; every_bar_average is the overlapping estimate.",
        "periods": int(ph0.sum()), "independent_periods": int(ph0.sum()), "bars_ranked": int(len(rows)),
        "direction": "long the highest signal, short the lowest" if sign > 0 else "long the LOWEST signal, short the highest (the link is negative)",
        "rank_ic": {"mean": float(np.nanmean(ic)), "t": float(np.nanmean(ic) / np.nanstd(ic) * math.sqrt(len(ic))) if np.nanstd(ic) > 0 else 0.0,
                    "share_of_periods_positive": float((ic > 0).mean())},
        "spread_per_period_bps": {"gross": float(g.mean() * 1e4), "turnover_cost": float(tc.mean() * 1e4), "financing": float(fin * 1e4),
                                  "cost": float((tc.mean() + fin) * 1e4), "net": float(x.mean() * 1e4)},
        "t_of_net_spread": t_net,
        "gross_sharpe": float(g.mean() / sdg * math.sqrt(per_year)) if sdg > 0 else 0.0,
        "net_sharpe": float(x.mean() / sd * math.sqrt(per_year)) if sd > 0 else 0.0,
        "net_return_pct_a_year_per_unit_gross_each_side": float(x.mean() * per_year * 100),
        "worst_period_pct": float(x.min() * 100), "share_of_periods_won": float((x > 0).mean()),
        "turnover_per_period": float(np.nanmean(R[ph0, 4])),
        "legs_excess_over_the_universe_bps": {"long_leg": float(np.nanmean(R[ph0, 1] if sign > 0 else R[ph0, 2]) * 1e4),
                                              "short_leg": float(np.nanmean(R[ph0, 2] if sign > 0 else R[ph0, 1]) * 1e4),
                                              "note": "both should contribute; a spread earned by one leg only is half a strategy"},
        "every_bar_average": every,
        "by_year": [{"year": int(y), "periods": int((yrs == y).sum()), "net_spread_bps": float(x[yrs == y].mean() * 1e4),
                     "rank_ic": float(np.nanmean(ic[yrs == y]))} for y in sorted(set(yrs))],
        "model": f"At each bar close the markets with a signal are ranked; the top {k} are held long and the bottom {k} short at equal "
                 f"weight from the next open for {hold} bars. Costs: a round trip on every replaced name (turnover_cost) plus "
                 "financing on both sides for the holding period. Ranks use only the bar's own cross-section, so nothing is looked "
                 "up from the future. Dollar-neutral, not beta-neutral.",
        "status": "pass" if t_net >= 3 and x.mean() > 0 else "warn" if t_net >= 2 and x.mean() > 0 else "fail",
        "_diag": diag,
        "_daily": {"t": [int(d.value // 1_000_000_000) for d in daily.index], "pct": [float(v) for v in daily.to_numpy()]},
        "_periods": {"n": int(len(x)), "mean": float(x.mean()), "sharpe": float(x.mean() / sd * math.sqrt(per_year)) if sd > 0 else 0.0},
    })


def spread_stress(run: dict, bars: pd.DataFrame, cost, z: float = 2.5, mult: float = 3.0, window: int = 100) -> dict:
    """Entries right after an extreme move pay a wider spread: re-price those trades at mult x the round trip."""
    c = bars["close"].to_numpy(float)
    r = np.abs(np.diff(np.log(c), prepend=np.nan))
    sd = pd.Series(r).rolling(window, min_periods=30).std().shift(1).to_numpy()
    hot = np.zeros(len(c), bool)
    with np.errstate(invalid="ignore"):
        hot[1:] = (r[:-1] > z * sd[:-1])                         # the bar BEFORE the entry bar was extreme
        hot |= r > z * sd                                        # or the entry bar itself
    tr = run["trades"]
    base = np.array([t["r"] for t in tr], float)
    hit = np.array([bool(hot[min(t["ei"], len(hot) - 1)]) for t in tr])
    extra = np.array([(mult - 1) * cost.spread_rt * t["entry"] / t["stop_dist"] * t.get("size", 1.0) for t in tr], float)
    st = base - np.where(hit, extra, 0.0)
    return {"rule": f"an entry on or right after a bar that moved more than {z:g} standard deviations pays {mult:g} x the round trip",
            "entries_after_an_extreme_move": int(hit.sum()), "share_of_entries": float(hit.mean()) if len(hit) else 0.0,
            "expectancy_r": float(base.mean()) if len(base) else 0.0, "expectancy_r_stressed": float(st.mean()) if len(st) else 0.0,
            "total_r": float(base.sum()), "total_r_stressed": float(st.sum()),
            "expectancy_r_of_those_entries": float(base[hit].mean()) if hit.any() else None,
            "expectancy_r_of_those_entries_stressed": float(st[hit].mean()) if hit.any() else None,
            "reading": "Breakouts enter exactly when spreads are widest. If the edge lives in those entries and dies when they "
                       "are re-priced, it was living on a quoted spread nobody gets."}
