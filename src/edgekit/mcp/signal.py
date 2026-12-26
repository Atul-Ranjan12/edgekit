"""Signal studies: what a feature says about later returns, measured per event and judged against the cost of acting on it.

The engine's signal_study (kept as it is for the browser playground) samples every h-th bar from one starting phase.
This one differs where that misled:

- every bar where the signal has a value is an event, at every phase of the day; overlap between h-bar forward returns
  is paid for in the t statistic, which uses the number of events that are at least h bars apart;
- a signal that is mostly empty (NaN except on its events) keeps all of its events at every horizon;
- the tails are shown (top and bottom 5% and 10%), with the cut points, each against the unconditional mean;
- "trade the top fifth long and the bottom fifth short, hold h bars" is run with costs, one position at a time;
- the status is judged on that costed result, not on the rank correlation alone; and no line is dropped silently.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .. import playground as pg
from .workspace import ToolError

MAX_LINES = 24


def _lines(fn, bars, params):
    return pg._indicator_lines(fn, bars, params, limit=10 ** 6)


def _repaints(fn, bars, params, lines) -> set[str]:
    n, out = len(bars), set()
    for f in (0.5, 0.65, 0.8, 0.9, 0.97):
        k = int(n * f)
        if k < 60 or k >= n:
            continue
        try:
            part = _lines(fn, bars.iloc[:k], params)
        except Exception:  # noqa: BLE001 - a cut too short for the indicator proves nothing either way
            continue
        for name, full in lines.items():
            a, b = part.get(name, np.array([np.nan]))[-1], full[k - 1]
            both = np.isfinite(a) and np.isfinite(b)
            if not (math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9) if both else np.isfinite(a) == np.isfinite(b)):
                out.add(name)
    return out


def _apart(idx: np.ndarray, h: int) -> int:
    """How many of these events are at least h bars after the previous one counted: the independent sample size."""
    k, last = 0, -10 ** 9
    for i in idx:
        if i - last >= h:
            k, last = k + 1, i
    return k


def _ic(a, f) -> float:
    return pg._corr(pg._rank(a), pg._rank(f))


def _bucket(f: np.ndarray, uncond: float, shrink: float) -> dict:
    """Mean forward return of a group of events, against the unconditional mean. shrink = independent share of events."""
    k = len(f)
    if k == 0:
        return {"events": 0}
    ex = f.mean() - uncond
    sd = f.std()
    ke = max(k * shrink, 1.0)
    return {"events": int(k), "mean_bps": float(f.mean() * 1e4), "excess_over_unconditional_bps": float(ex * 1e4),
            "t_of_excess": float(ex / sd * math.sqrt(ke)) if sd > 0 and ke > 2 else None}


def _trade(idx: np.ndarray, fwd: np.ndarray, side: int, h: int, cost_frac: float, unit: np.ndarray, years: float) -> dict | None:
    """Enter at the next open on each event, hold h bars, one position at a time (events while in a trade are skipped)."""
    take, free = [], -1
    for i in idx:
        if i >= free:
            take.append(i)
            free = i + h
    if len(take) < 10:
        return {"trades": len(take), "note": "fewer than 10 trades"}
    take = np.asarray(take)
    gross = side * fwd[take]
    net = gross - cost_frac
    r = net / unit[take]
    r = r[np.isfinite(r)]
    sd = net.std()
    return {"side": "long" if side > 0 else "short", "trades": int(len(take)), "gross_bps": float(gross.mean() * 1e4),
            "cost_bps": float(cost_frac * 1e4), "net_bps": float(net.mean() * 1e4), "win_rate": float((net > 0).mean()),
            "t": float(net.mean() / sd * math.sqrt(len(net))) if sd > 0 else 0.0,
            "expectancy_r": float(r.mean()) if len(r) else None, "total_r": float(r.sum()) if len(r) else None,
            "r_per_year": float(r.sum() / years) if len(r) and years > 0 else None}


def study(code: str, bars: pd.DataFrame, params: dict | None, horizons, cost, hedge: str | None = None,
          tail: float = 0.2, cut_window: int | None = 1000) -> dict:
    cuts_text = ("whole-sample quantiles: NOT causal (a live trader could not know them); for description only" if cut_window is None else
                 f"trailing: each value is ranked among the {int(cut_window)} bars up to and including its own, so buckets and trades use "
                 "only what was known then")
    fn = pg.load_indicator(code)
    fn.__dict__.pop("last_diagnostics", None)
    lines = _lines(fn, bars, params)
    diag = fn.__dict__.get("last_diagnostics")
    if len(lines) > MAX_LINES:
        raise ToolError(f"The indicator returns {len(lines)} lines; signal_study takes up to {MAX_LINES}. Return fewer, or study "
                        "them in separate files. (Nothing was dropped silently: nothing was run.)")
    repaints = _repaints(fn, bars, params, lines)
    o, c, n = bars["open"].to_numpy(float), bars["close"].to_numpy(float), len(bars)
    ret = np.diff(np.log(c), prepend=np.log(c[0]))
    vol = pd.Series(ret).rolling(20).std().to_numpy()
    per_day = pg.DAY / pg._step_seconds(bars.index)
    years = max((bars.index[-1] - bars.index[min(pg.WARMUP, n - 1)]).total_seconds() / pg.DAY / 365.25, 1e-9)
    legs = 1
    ho = beta = None
    if hedge:
        col = f"{hedge}_open"
        if col not in bars.columns:
            raise ToolError(f"hedge {hedge}: that market is not joined to these bars. Fetch it at this timeframe first.")
        ho, hc = bars[col].to_numpy(float), bars[f"{hedge}_close"].to_numpy(float)
        hr = pd.Series(np.diff(np.log(hc), prepend=np.nan))
        beta = (pd.Series(ret).rolling(180, min_periods=60).cov(hr) / hr.rolling(180, min_periods=60).var()).to_numpy()
        legs = 2
    out_lines, best_stat, best_net, studied, looks, split = [], 0.0, -1e9, 0, [], 0
    for name, a in lines.items():
        a = np.asarray(a, float)
        ok = np.isfinite(a)
        if name in repaints:
            out_lines.append({"name": name, "repaints": True, "note": "Its past values change when later bars are removed. Not studied."})
            continue
        if ok.any() and set(np.unique(a[ok])) <= {-1.0, 0.0, 1.0} and (a[ok] == 0).mean() > 0.5:
            a = np.where(a == 0, np.nan, a)                    # a +1/-1 event signal: zero means no event
            ok = np.isfinite(a)
        if not ok.any() or (np.nanstd(a) == 0 and ok.mean() > 0.5):
            out_lines.append({"name": name, "note": "Empty or constant. Not studied."})
            continue
        if ok.mean() >= 0.3 and np.median(np.abs(a[ok] / c[ok] - 1)) <= 0.3:
            out_lines.append({"name": name, "on_price_scale": True, "note": "A level, not a signal. Study its distance from price instead."})
            continue
        vals = np.unique(a[ok])
        discrete, flag = len(vals) <= 5, len(vals) == 1          # flag: one value where it fires, empty elsewhere
        rank = None
        if not discrete:                                       # where each value stood among the values BEFORE it
            s = pd.Series(a)
            rank = (s.rank(pct=True) if cut_window is None else
                    s.rolling(int(cut_window), min_periods=min(250, int(cut_window))).rank(pct=True)).to_numpy()
        rows = []
        for h in horizons:
            looks.append((name, h))
            fwd = np.full(n, np.nan)
            if n > h + 1:
                fwd[:n - h - 1] = np.log(o[h + 1:] / o[1:n - h])
                if ho is not None:
                    fwd[:n - h - 1] -= beta[:n - h - 1] * np.log(ho[h + 1:] / ho[1:n - h])
            base = np.isfinite(fwd) & (np.arange(n) >= pg.WARMUP)
            m = base & ok
            idx = np.flatnonzero(m)
            k, ke = len(idx), _apart(idx, h)
            if ke < 30:
                rows.append({"horizon_bars": h, "events": k, "independent_events": ke, "note": "Fewer than 30 independent events.",
                             "verdict": "too few events"})
                continue
            uncond = float(fwd[base].mean())
            av, fv = a[m], fwd[m]
            if flag:                                               # an event flag: the event's mean against every bar's
                ex, sd_e = fv.mean() - uncond, fv.std()
                ic, t = None, float(ex / sd_e * math.sqrt(ke)) if sd_e > 0 else 0.0
            else:
                ic = _ic(av, fv)
                t = ic * math.sqrt(max(ke - 2, 1) / max(1 - ic * ic, 1e-12))
            vm = m & np.isfinite(vol)
            ic_v = None
            if vm.sum() > 100 and not discrete:
                ra, rf, rv = pg._rank(a[vm]), pg._rank(fwd[vm]), pg._rank(vol[vm])
                xz, yz, i0 = pg._corr(ra, rv), pg._corr(rf, rv), pg._corr(ra, rf)
                ic_v = (i0 - xz * yz) / math.sqrt(max((1 - xz * xz) * (1 - yz * yz), 1e-12))
            if flag:
                parts = [float((y.mean() - uncond) * 1e4) if len(y) >= 5 else 0.0 for y in np.array_split(fv, 4)]
            else:
                parts = [(_ic(x, y) if len(x) >= 25 and np.std(x) > 0 else 0.0)
                         for x, y in zip(np.array_split(av, 4), np.array_split(fv, 4), strict=True)]
            same = int(sum(np.sign(x) == np.sign(t) and x != 0 for x in parts))
            shrink = ke / k
            cost_frac = legs * (cost.spread_rt + cost.swap_day * h / per_day)
            unit = np.where(np.isfinite(vol) & (vol > 0), vol * math.sqrt(h), np.nan)
            row = {"horizon_bars": h, "events": k, "independent_events": ke, "ic": ic, "t_overlap_corrected": t,
                   "ic_after_removing_volatility": ic_v,
                   ("event_excess_bps_by_quarter_of_history" if flag else "ic_by_quarter_of_history"): parts,
                   "quarters_with_the_same_sign": same,
                   "unconditional_mean_bps": uncond * 1e4, "round_trip_cost_bps": cost_frac * 1e4}
            if discrete:
                row["by_value"] = [{"value": float(v), **_bucket(fv[av == v], uncond, shrink)} for v in vals]
                hi_i, lo_i = idx[av > 0], idx[av < 0]
                if flag or (not len(hi_i) and not len(lo_i)):             # a 0/1 style flag: its highest value is the event
                    hi_i, lo_i = idx[av == vals[-1]], idx[:0]
                what = ("on each event" if flag else "signal above zero", "signal below zero")
            else:
                rk = rank[m]
                has = np.isfinite(rk)
                row["cut_points"] = cuts_text
                row["signal_cut_points_whole_sample_for_reference"] = {f"p{q}": float(v) for q, v in zip(
                    (5, 10, 20, 50, 80, 90, 95), np.percentile(av, [5, 10, 20, 50, 80, 90, 95]), strict=True)}
                fifth = np.where(has, np.minimum(np.ceil(np.nan_to_num(rk) * 5) - 1, 4), -1)
                row["forward_return_bps_by_fifth_low_to_high"] = [float(fv[fifth == j].mean() * 1e4) if (fifth == j).any() else None
                                                                  for j in range(5)]
                row["tails"] = {"bottom_5pct": _bucket(fv[has & (rk <= 0.05)], uncond, shrink), "bottom_10pct": _bucket(fv[has & (rk <= 0.10)], uncond, shrink),
                                "top_10pct": _bucket(fv[has & (rk > 0.90)], uncond, shrink), "top_5pct": _bucket(fv[has & (rk > 0.95)], uncond, shrink)}
                hi_i, lo_i = idx[has & (rk > 1 - tail)], idx[has & (rk <= tail)]
                what = (f"signal in its top {tail:.0%}", f"signal in its bottom {tail:.0%}")
            sign = 1 if t >= 0 else -1                                     # trade it the way the link points
            tr = [x for x in (_trade(hi_i, fwd, sign, h, cost_frac, unit, years) if len(hi_i) else None,
                              _trade(lo_i, fwd, -sign, h, cost_frac, unit, years) if len(lo_i) else None) if x]
            row["costed_trade"] = {"rule": f"{what[0]}: go {'long' if sign > 0 else 'short'}" + ("" if flag else f"; {what[1]}: the opposite")
                                           + f". Enter at the next open, hold {h} bars, one position at a time.",
                                   "legs": tr, "r_unit": "one R = the 20-bar volatility of one bar x sqrt(holding bars), at entry"}
            good = [x for x in tr if "net_bps" in x]
            best = max(good, key=lambda x: x["net_bps"]) if good else None
            row["best_leg"] = {k_: best[k_] for k_ in ("side", "trades", "net_bps", "expectancy_r")} if best else None
            row["best_leg_net_bps"] = best["net_bps"] if best else None
            pays_bps = bool(best and best["net_bps"] > 0)
            pays_r = bool(best and (best.get("expectancy_r") or 0) > 0)
            if best and pays_bps != pays_r:
                split += 1
                row["bps_and_r_disagree"] = (
                    f"The best leg nets {best['net_bps']:+.1f} bps a trade but {best['expectancy_r']:+.3f} R: "
                    + ("the money comes from the high-volatility trades, which are small in R. Sized by volatility, as a strategy would be, it loses."
                       if pays_bps else "it wins in volatility units but loses in price terms: the losses are in the high-volatility trades."))
            real = abs(t) >= 2 and same >= 3
            row["verdict"] = ("no measurable link" if not real else
                              "a real link, but the best leg loses after costs" if not (pays_bps or pays_r) else
                              "a real link that pays in one unit only (bps and R disagree): not tradable as it stands" if pays_bps != pays_r else
                              "a link that pays for its costs in this sample, in bps and in R" if abs(t) >= 3 else "weak, and only just pays")
            if real and best and len(hi_i) and sign * (fwd[hi_i].mean() - uncond) < 0:
                row["warning"] = "The rank correlation and the top bucket disagree in sign: the link is not in the tail you would trade."
            if same >= 3:
                best_stat = max(best_stat, abs(t))
                if abs(t) >= 2 and best and pays_bps and pays_r:
                    best_net = max(best_net, best["net_bps"])
            rows.append(row)
        studied += 1
        sa = a[ok]
        out_lines.append({"name": name, "repaints": False,
                          "kind": "event flag" if flag else "discrete (by value)" if discrete else "continuous (by trailing rank)",
                          "share_of_bars_with_a_value": float(ok.mean()),
                          "signal_autocorrelation": pg._corr(sa[1:], sa[:-1]) if len(sa) > 2 else None, "horizons": rows})
    n_looks = len(looks)
    bar = math.sqrt(2 * math.log(max(n_looks, 1))) + 1.0 if n_looks > 1 else 2.0     # what the best of n unrelated looks reaches by luck
    multi_fail = best_stat < max(3.0, bar)
    if not studied:
        st = "fail" if repaints else "skip"
        summary = ("It repaints: " + ", ".join(sorted(repaints)) + ". A value that changes after the fact cannot be studied or traded."
                   if repaints else "There is no line off the price scale to study.")
    elif best_stat >= 3 and best_net > 0 and not multi_fail:
        st, summary = "pass", (f"Strongest overlap-corrected |t| is {best_stat:.1f} with a stable sign, and trading its tail nets "
                               f"{best_net:+.1f} bps a trade after costs. A reason to build and test a rule, not a result.")
    elif best_stat >= 2:
        st, summary = "warn", (f"Strongest overlap-corrected |t| is {best_stat:.1f} across {n_looks} line-by-horizon looks (the best of "
                               f"that many unrelated looks reaches about {bar:.1f} by luck). " + (
            f"Its tail nets {best_net:+.1f} bps a trade after costs, but the evidence is thin: several horizons were tried."
            if best_net > 0 else "There is a link, but the best costed leg does not pay for a round trip: real is not the same as tradable."))
    else:
        st, summary = "fail", "Nothing here that chance does not explain, or the sign flips between parts of the history."
    title = (fn.__doc__ or "").strip().split("\n")[0][:80] or "Indicator"
    return pg._clean({
        "name": title, "bars": n, "lines_returned_by_the_indicator": list(lines), "lines_studied": studied, "lines": out_lines,
        "repaints": sorted(repaints), "hedged_against": hedge, "status": st, "diagnostics": diag,
        "summary": summary + (f" In {split} look(s) the costed leg wins in one unit and loses in the other (bps against R): see bps_and_r_disagree." if split else ""),
        "looks": n_looks, "t_the_best_of_that_many_looks_reaches_by_luck": bar, "cut_points": cuts_text, "_looks": looks,
        "units": {"ic": "Spearman rank correlation of the signal with the forward return, over every event",
                  "t_overlap_corrected": "t of the IC using only the count of events at least h bars apart",
                  "forward return": "log return from the next bar's open to the open h bars later, in basis points"
                                    + (", minus beta x the hedge market's return (trailing 180-bar beta)" if hedge else ""),
                  "round_trip_cost_bps": "round trip plus financing for the holding period" + (", on two legs" if hedge else "")},
        "reading": "Judge the costed trade, not the IC. In-sample and one market: a pass is permission to pre-register a rule, "
                   "and every signal study is counted as a try.",
    })
