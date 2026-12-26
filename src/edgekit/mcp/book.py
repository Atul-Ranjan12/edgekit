"""Books: several strategy and market legs on one account, marked to market, with account limits.

The arithmetic follows the playground's Book panel (every leg's daily result in R, staked at its own
percent of the account), and adds what a funded account is judged on: a maximum total drawdown and a
maximum loss in one day, both checked against the lowest bar close inside each day, not only the
daily close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import playground as pg
from .workspace import ToolError

RULES = {"balance": 100_000.0, "sizing": "compound", "max_total_drawdown_pct": 10.0, "drawdown_kind": "static",
         "max_daily_drawdown_pct": 5.0, "profit_target_pct": 0.0, "daily_loss_basis": "initial"}
SCALES = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
BASES = {"initial": "a day's loss is measured from the day's opening equity as a percent of the INITIAL balance (the usual "
                    "prop-firm rule)",
         "day_start": "a day's loss is measured from the day's opening equity as a percent of that opening equity",
         "peak": "a day's loss is measured from the day's opening equity as a percent of the highest equity so far"}
SHARPE = ("Sharpe here is always: mean over standard deviation of the daily marked-to-market result (R for a run; percent "
          "of the stake base for a book, not compounded), times the square root of days per year (365, or 252 for a market "
          "closed at weekends), over the whole window, no risk-free rate.")


def clean_rules(r: dict | None, default_basis: str = "initial") -> dict:
    out = dict(RULES, daily_loss_basis=default_basis)
    for k, v in (r or {}).items():
        if k not in RULES or v is None or v == "":
            continue
        if k == "sizing":
            if v not in ("compound", "fixed"):
                raise ToolError("sizing is 'compound' (risk a percent of the current balance) or 'fixed' (of the starting balance).")
            out[k] = v
        elif k == "drawdown_kind":
            if v not in ("static", "trailing"):
                raise ToolError("drawdown_kind is 'static' (from the starting balance) or 'trailing' (from the highest balance).")
            out[k] = v
        elif k == "daily_loss_basis":
            if v not in BASES:
                raise ToolError("daily_loss_basis is 'initial', 'day_start' or 'peak': what a day's loss is a percent of.")
            out[k] = v
        else:
            try:
                out[k] = float(v)
            except (TypeError, ValueError) as e:
                raise ToolError(f"{k} must be a number.") from e
    if not 100 <= out["balance"] <= 1e9:
        raise ToolError("balance must be between 100 and 1,000,000,000.")
    for k in ("max_total_drawdown_pct", "max_daily_drawdown_pct"):
        if not 0 <= out[k] <= 100:
            raise ToolError(f"{k} is a percent between 0 and 100; 0 means no limit.")
    return out


def clean_overlays(o: dict | None) -> dict:
    """{"vol_target": {"span", "cap", "mode"}, "daily_loss_guard": {"pct"}, "cppi": {"floor_pct", "multiplier", "cap"}}"""
    if o in (None, "", {}):
        return {}
    if not isinstance(o, dict):
        raise ToolError('overlays is an object such as {"vol_target": {"span": 30, "cap": 2, "mode": "entries"}}.')
    spec = {"vol_target": {"span": (30.0, 5, 250), "cap": (2.0, 1, 5), "mode": ("entries", ("entries", "resize"), None)},
            "daily_loss_guard": {"pct": (None, 0.1, 50), "slippage_mult": (2.0, 0, 20)},
            "cppi": {"floor_pct": (None, 1, 90), "multiplier": (1.0, 0.25, 10), "cap": (1.0, 1, 5), "mode": ("resize", ("resize", "entries"), None)}}
    out = {}
    for name, cfg in o.items():
        if name not in spec:
            raise ToolError(f"There is no overlay '{name}'. Overlays: {', '.join(spec)}.")
        if cfg in (None, False):
            continue
        cfg = {} if cfg is True else cfg
        if not isinstance(cfg, dict):
            raise ToolError(f"overlay {name} takes an object of settings: {', '.join(spec[name])}.")
        odd = [k for k in cfg if k not in spec[name]]
        if odd:
            raise ToolError(f"overlay {name} has no setting '{odd[0]}'. Its settings: {', '.join(spec[name])}.")
        row = {}
        for k, (dflt, lo, hi) in spec[name].items():
            v = cfg.get(k, dflt)
            if isinstance(lo, tuple):
                if v not in lo:
                    raise ToolError(f"overlay {name}: {k} is one of {', '.join(lo)}.")
                if name == "cppi" and v == "entries":
                    raise ToolError("overlay cppi: only mode resize is modelled. CPPI here rescales the WHOLE book, open positions "
                                    "included, at each day's open, and pays the round trip on the fraction traded. Letting each trade "
                                    "keep the scale of its entry day would need the book simulated trade by trade inside the account, "
                                    "which this harness does not do; a result labelled 'entries' would be the resize result mislabelled.")
                row[k] = v
                continue
            if v is None:
                raise ToolError(f"overlay {name} needs {k} (between {lo:g} and {hi:g}).")
            v = float(v)
            if not lo <= v <= hi:
                raise ToolError(f"overlay {name}: {k} must be between {lo:g} and {hi:g}.")
            row[k] = v
        out[name] = row
    return out


def trade_incs(trades: list[dict], bars: pd.DataFrame, cost) -> list[tuple[int, np.ndarray]]:
    """Each trade's marked-to-market path as per-bar increments of R from its entry bar to its exit bar, costs included,
    exactly as the engine marks it. Their sum over trades, accumulated, is the engine's equity curve."""
    c = bars["close"].to_numpy(float)
    per_day = pg.DAY / pg._step_seconds(bars.index)
    roll = None
    if getattr(cost, "rollover_hour", None) is not None:
        roll = np.floor((bars.index.as_unit("ns").asi8 / 1e9 - float(cost.rollover_hour) * 3600.0) / pg.DAY)
    fcum = np.cumsum(np.nan_to_num(bars["funding"].to_numpy(float))) if getattr(cost, "signed_funding", False) else None
    out = []
    for t in trades:
        a, z, d, e, rpx, size = t["ei"], t["xi"], t["dir"], t["entry"], t["stop_dist"], t.get("size", 1.0)
        k = np.arange(a, z + 1)
        days = (k - a) / per_day if roll is None else roll[k] - roll[a]
        fin = cost.swap_day * e * days if fcum is None else d * (fcum[k] - fcum[a]) * e
        path = size * (d * (c[k] - e) / rpx - (cost.spread_rt * e + fin) / rpx)
        path[-1] = t["r"]
        out.append((a, np.diff(path, prepend=0.0)))
    return out


def mtm_from(incs, n: int, scales=None) -> np.ndarray:
    tot = np.zeros(n)
    for j, (a, inc) in enumerate(incs):
        tot[a:a + len(inc)] += inc if scales is None else inc * scales[j]
    return np.cumsum(tot)


def leg_series(sim: dict, bars: pd.DataFrame) -> pd.Series:
    """One leg's marked-to-market result in R on every bar after warm-up."""
    w = sim["warmup"]
    return pd.Series(np.asarray(sim["mtm"], float)[w:], index=bars.index[w:])


def combine(legs: list[dict], start=None, end=None, window: str = "common") -> dict:
    """Put the legs on one clock. Each leg: {"label", "risk", "mtm": Series of cumulative R per bar, "trades": [...]}.

    window "common": the days every leg has results for. window "own": from the first day any leg has results; a leg
    contributes nothing before its own first bar. Returns per day (UTC): each leg's result in R, the book's close in
    percent-of-stake units (the sum of risk x R) and the lowest bar close inside the day in the same units.
    """
    if not legs:
        raise ToolError("The book has no legs.")
    if window not in ("common", "own"):
        raise ToolError("window is 'common' (only the days every leg has) or 'own' (each leg from its own first bar).")
    firsts = [x["mtm"].index[0] for x in legs]
    lo = max(firsts) if window == "common" else min(firsts)
    hi = min(x["mtm"].index[-1] for x in legs) if window == "common" else max(x["mtm"].index[-1] for x in legs)
    if start is not None:
        lo = max(lo, pd.Timestamp(start))
    if end is not None:
        hi = min(hi, pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
    if hi - lo < pd.Timedelta(days=30):
        raise ToolError("The legs share fewer than 30 days of results. Fetch data that overlaps for every leg, or use window own.")
    union = legs[0]["mtm"].index
    for x in legs[1:]:
        union = union.union(x["mtm"].index)
    union = union[(union >= lo) & (union <= hi)]
    cols = []
    for x in legs:
        s = x["mtm"]
        base = s[s.index < lo]
        v = s.reindex(union, method="ffill")
        cols.append((v - (float(base.iloc[-1]) if len(base) else 0.0)).fillna(0.0).to_numpy())
    M = np.column_stack(cols)                                     # bars x legs, cumulative R from the first bar of the window
    risk = np.array([float(x["risk"]) for x in legs])
    W = M @ risk                                                  # the book, in percent of the stake base
    day = union.normalize()
    close_r = pd.DataFrame(M, index=day).groupby(level=0).last()
    days = close_r.index
    D = np.diff(close_r.to_numpy(), axis=0, prepend=np.zeros((1, len(legs))))
    w = pd.Series(W, index=day).groupby(level=0)
    C, L = w.last().to_numpy(), w.min().to_numpy()
    prev = np.concatenate([[0.0], C[:-1]])
    cut = [{"leg": x["label"], "own_first_day": str(f.date()), "days_left_out": int((lo - f).days)}
           for x, f in zip(legs, firsts, strict=True) if (lo - f).days > 30] if window == "common" and start is None else []
    # the book inside each day: bar-close increments on a clock of up to 24 slots, so limits and guards see intraday lows
    step = float(np.median(np.diff(union.asi8))) / 1e9 if len(union) > 2 else 86_400.0
    K = int(min(24, max(1, round(86_400.0 / max(step, 1.0)))))
    di = days.get_indexer(day)
    slot = np.clip(((union - day).total_seconds().to_numpy() // (86_400.0 / K)).astype(int), 0, K - 1)
    B = np.zeros((len(days), K))
    np.add.at(B, (di, slot), np.diff(W, prepend=0.0))
    G = np.zeros(len(days) + 1)                                   # percent of stake it costs to close and reopen what is open
    for x in legs:
        rt = float(x.get("rt") or 0.0)
        for t in x.get("trades") or []:
            if rt <= 0 or not t.get("stop_dist"):
                continue
            a_ = int(days.searchsorted(pd.Timestamp(t["et"], unit="s").normalize()))
            z_ = int(days.searchsorted(pd.Timestamp(t["xt"], unit="s").normalize(), side="right"))
            if z_ > a_:
                g = float(x["risk"]) * rt * t["entry"] / t["stop_dist"] * t.get("size", 1.0)
                G[a_] += g
                G[z_] -= g
    return {"days": days, "D": D, "dC": C - prev, "dL": np.minimum(L - prev, C - prev), "risk": risk, "B": B,
            "G": np.cumsum(G)[:-1], "labels": [x["label"] for x in legs], "window": window, "cut": cut}


def vt_scale(daily, span: float = 30, cap: float = 2.0, burn: int = 60) -> np.ndarray:
    """The volatility-target scale for each day, from results up to the day before (the same rule as edgekit's vol_target)."""
    x = pd.Series(np.nan_to_num(np.asarray(daily, float)))
    vol = x.ewm(span=span, min_periods=max(int(span) // 2, 5)).std().shift(1)
    s = (vol.expanding(burn).mean().shift(1) / vol).clip(upper=cap).to_numpy()
    return np.where(np.isfinite(s), s, 1.0)


def _c(c: dict) -> dict:
    """A combined book given only as daily closes and lows still walks: one slot to the low, one back to the close."""
    if "B" in c:
        return c
    return {**c, "B": np.column_stack([c["dL"], c["dC"] - c["dL"]]), "G": np.zeros(len(c["dC"]))}


def walk(get, T: int, P: int, rules: dict, ov: dict | None = None, scale: float = 1.0, die: bool = True, record: bool = False,
         withdraw=None, force=None, stop_at_target: bool = False) -> dict:
    """THE account model: every tool that walks an account (history, resampled futures, restarts, comparisons) calls this.

    get(t) -> (B, G, live): for each of P paths, the day's bar-close increments in percent of stake at scale 1 (P x K), the
    percent it costs to close and reopen what is open, and which paths have a day t at all (None = all).
    Rules are checked at the lowest bar close of the day. die: a breached account stops and its loss is realised at that
    low. The daily-loss guard acts only once a bar has CLOSED beyond the guard level: the loss seen at that close is taken,
    the rest of the day is flat, and closing and reopening is paid for (cost x slippage_mult).
    force: per day, a slot to flatten at regardless of loss (-1 = none): the random control for the guard.
    """
    start, comp = float(rules["balance"]), rules["sizing"] == "compound"
    tot, daily, trailing = rules["max_total_drawdown_pct"], rules["max_daily_drawdown_pct"], rules["drawdown_kind"] == "trailing"
    basis, target = rules.get("daily_loss_basis", "initial"), rules.get("profit_target_pct") or 0.0
    ov = ov or {}
    guard, cppi = ov.get("daily_loss_guard"), ov.get("cppi")
    slip = float((guard or {}).get("slippage_mult", 2.0))
    b, peak = np.full(P, start), np.full(P, start)
    alive = np.ones(P, bool)
    dead_at, reached = np.full(P, -1), np.full(P, -1)
    first = {k: np.full(P, -1) for k in BASES}
    first_tot = np.full(P, -1)
    payout, low_min, worst_rule, days_run = np.zeros(P), np.full(P, start), np.zeros(P), np.zeros(P, int)
    dd, dd_low, guard_n = np.zeros(P), np.zeros(P), np.zeros(P, int)
    ar = np.arange(P)
    rec = {k: np.zeros((T, P)) for k in ("bal", "pct", "lowpct", "s", "seen", "cost", "rcost")} if record else None
    s_prev, s_last = None, np.full(P, float(scale))
    for t in range(T):
        Bt, Gt, live = get(t)
        run = alive if live is None else alive & live
        base = b if comp else np.full(P, start)
        s = np.full(P, float(scale))
        if cppi:
            ref = peak if trailing else start
            cushion = (b - ref * (1 - cppi["floor_pct"] / 100.0)) / (ref * cppi["floor_pct"] / 100.0)
            s = s * np.clip(1 + cppi["multiplier"] * (cushion - 1), 0.0, cppi["cap"])
        cur = np.cumsum(Bt, axis=1) * (s * base / 100.0)[:, None]
        rcost = None
        if cppi:                                         # resizing open positions is a trade: the round trip on the fraction moved
            rcost = np.zeros(P) if s_prev is None else np.abs(s - s_prev) * Gt * base / 100.0
            cur = cur - rcost[:, None]
            s_prev = np.where(run, s, s if s_prev is None else s_prev)
        s_last = np.where(run, s, s_last)
        den = {"initial": np.full(P, start), "day_start": np.maximum(b, 1e-9), "peak": np.maximum(peak, 1e-9)}
        d_close = cur[:, -1]
        seen = cost = None
        if guard or force is not None:
            if force is not None:
                k = np.broadcast_to(np.asarray(force[t]), (P,))
                hit = k >= 0
                k = np.clip(k, 0, cur.shape[1] - 1)
            else:
                h = cur <= -(guard["pct"] / 100.0 * den[basis])[:, None]
                hit, k = h.any(1), h.argmax(1)
            hit = hit & run
            seen = cur[ar, k]
            cost = np.where(hit, slip * Gt * s * base / 100.0, 0.0)
            cur = np.where(hit[:, None] & (np.arange(cur.shape[1])[None, :] > k[:, None]), (seen - cost)[:, None], cur)
            d_close = np.where(hit, seen - cost, cur[:, -1])
            guard_n += hit
        d_low = np.minimum(cur.min(1), d_close)
        d_close, d_low = np.where(run, d_close, 0.0), np.where(run, d_low, 0.0)
        lo_eq, nb = b + d_low, np.maximum(0.0, b + d_close)
        loss = b - lo_eq
        ok = run & (dead_at < 0)
        for kb in BASES:
            if daily > 0:
                hb = ok & (loss / den[kb] * 100.0 >= daily) & (first[kb] < 0)
                first[kb][hb] = t
        br = ok & (first[basis] == t)
        if tot > 0:
            bt_ = ok & (lo_eq <= (peak if trailing else start) * (1 - tot / 100.0))
            first_tot[bt_ & (first_tot < 0)] = t
            br = br | bt_
        worst_rule = np.maximum(worst_rule, np.where(ok, loss / den[basis] * 100.0, 0.0))
        dead_at[br] = t
        if die:
            nb = np.where(br, np.maximum(lo_eq, 0.0), nb)            # the loss is realised at the low that broke the rule
            alive = alive & ~br
        if rec is not None:
            safe = np.maximum(base, 1e-9)
            rec["bal"][t], rec["pct"][t], rec["lowpct"][t], rec["s"][t] = nb, (nb - b) / safe * 100.0, (lo_eq - b) / safe * 100.0, s
            if seen is not None:
                rec["seen"][t], rec["cost"][t] = np.where(hit, -seen / den[basis] * 100.0, 0.0), cost / den[basis] * 100.0
            if rcost is not None:
                rec["rcost"][t] = rcost / safe * 100.0
        low_min = np.minimum(low_min, np.where(run, np.minimum(lo_eq, nb), low_min))
        days_run += run
        b = nb
        dd_low = np.maximum(dd_low, 1 - np.minimum(lo_eq, b) / peak)
        peak = np.maximum(peak, b)
        dd = np.maximum(dd, 1 - b / peak)
        if target > 0:
            ht = run & alive & (reached < 0) & (b >= start * (1 + target / 100.0))
            reached[ht] = t
            if stop_at_target:
                alive = alive & ~ht
        if withdraw is not None:
            w = alive & np.broadcast_to(np.asarray(withdraw(t)), (P,)) & (b > start)
            payout += np.where(w, b - start, 0.0)
            b, peak = np.where(w, start, b), np.where(w, start, peak)
    return {"b": b, "dead_at": dead_at, "reached": reached, "first": first, "first_tot": first_tot, "payout": payout,
            "low_min": low_min, "worst_rule": worst_rule, "days_run": days_run, "dd": dd, "dd_low": dd_low, "guard_n": guard_n,
            "exposure_last": s_last / max(float(scale), 1e-12), "rec": rec}


def _hist(c: dict, scale_ext=None):
    """History as a get() for walk: one path, day t is row t."""
    c = _c(c)
    B, G = c["B"], c["G"]
    if scale_ext is not None:
        B, G = B * np.asarray(scale_ext)[:, None], G * np.asarray(scale_ext)
    return (lambda t: (B[t][None, :], G[t:t + 1], None)), len(B)


JUDGED = ("Rules are judged on FRESH accounts: rule_compliance (a new account on every month-start) and resampled_futures (one "
          "year). These lines show the whole history at the starting size against the starting balance. Nothing here is taken "
          "from a compounded curve: an account that has grown cannot break a limit set on its starting balance again and again.")


def account(c: dict, rules: dict, scale: float = 1.0, per_leg: bool = False, ext=None, overlays: dict | None = None,
            raw=None, force=None) -> dict:
    """The book walked through its whole history ONCE, at the starting size against the starting balance (fixed sizing,
    initial basis), whatever the account's sizing mode. That one walk gives the rule lines, the guard's trigger days and
    the CPPI scale, all on the rule's own basis. Under compound sizing the same daily results are then compounded for the
    return, drawdown and curve: a growth illustration, from which no breach verdict is derived."""
    c = _c(c)
    ov = {k: v for k, v in (overlays or {}).items() if k != "vol_target"}
    start, tot, daily = rules["balance"], rules["max_total_drawdown_pct"], rules["max_daily_drawdown_pct"]
    basis, target, comp = rules.get("daily_loss_basis", "initial"), rules.get("profit_target_pct") or 0.0, rules["sizing"] == "compound"
    days, n = c["days"], len(c["dC"])
    get, _ = _hist(c, ext)
    w = walk(get, n, 1, {**rules, "sizing": "fixed", "daily_loss_basis": "initial"}, ov, scale, die=False, record=True, force=force)
    r = {k: v[:, 0] for k, v in w["rec"].items()}
    pct, lowpct = r["pct"], r["lowpct"]                    # percent of the starting balance = percent of the stake
    if comp:
        bal = start * np.cumprod(1 + np.clip(pct, -99.0, None) / 100.0)
        prev = np.concatenate([[start], bal[:-1]])
        lows = prev * (1 + np.clip(lowpct, -99.0, None) / 100.0)
    else:
        bal = r["bal"]
        prev = np.concatenate([[start], bal[:-1]])
        lows = prev + lowpct * start / 100.0
    used_c = c["dC"] * scale
    effl = np.where(np.abs(used_c) > 1e-9, pct / np.where(np.abs(used_c) > 1e-9, used_c, 1.0), r["s"] / scale)
    rawc = (raw if raw is not None else c)["dC"] * scale
    eff = np.where(np.abs(rawc) > 1e-9, pct / np.where(np.abs(rawc) > 1e-9, rawc, 1.0), 1.0)
    b = float(bal[-1])
    full = np.concatenate([[start], bal])
    pk = np.maximum.accumulate(full)
    ddser = 1 - full / pk
    dd_at = int(ddser.argmax()) - 1 if ddser.max() > 0 else None
    dd_low = max(float(ddser.max()), float((1 - np.minimum(lows, bal) / pk[:-1]).max())) if n else 0.0
    span = max((days[-1] - days[0]).days, 1)
    ppy = 365.0 if n / span > 0.85 else 252.0
    years = max(span / 365.25, 1e-9)
    day = lambda i: None if i is None or i < 0 else str(days[int(i)].date())  # noqa: E731
    cum = np.concatenate([[0.0], np.cumsum(pct)])          # the fixed-size curve, percent of the starting balance
    fall = np.maximum.accumulate(cum)[:-1] - np.minimum(cum[:-1] + lowpct, cum[1:])
    over = np.flatnonzero(-lowpct >= daily) if daily > 0 else np.array([], int)
    worst_i = int(np.argmin(lowpct)) if n else None
    dead = int(w["dead_at"][0])
    ft, fd = int(w["first_tot"][0]), int(w["first"]["initial"][0])
    later = (tot > 0 and float(fall.max()) >= tot) or len(over) > 0
    out = {
        "start_balance": start, "final_balance": b, "return_pct": float((b / start - 1) * 100),
        "annual_return_pct": float(((b / start) ** (1 / years) - 1) * 100) if b > 0 else -100.0,
        "sharpe": pg._sr(pct, ppy),
        "max_drawdown_pct": float(ddser.max() * 100), "max_drawdown_on": day(dd_at),
        "max_drawdown_pct_at_intraday_lows": dd_low * 100,
        "worst_day_pct": float(max(0.0, -pct.min())), "worst_intraday_loss_pct": float(max(0.0, -lowpct.min())),
        "years": float(years), "days": int(n), "from": day(0), "to": day(n - 1),
        **({"history_is": "a growth illustration: each day's result at the starting size, compounded. Return and drawdown are of "
                          "the book left running; the rule lines are not derived from this curve."} if comp else {}),
        "limits": {
            "max_total_drawdown_pct": tot, "drawdown_kind": rules["drawdown_kind"], "max_daily_drawdown_pct": daily,
            "daily_loss_basis": basis, "basis_means": BASES[basis] + "; total drawdown is "
            + ("from the highest balance" if rules["drawdown_kind"] == "trailing" else "from the starting balance")
            + "; both checked at the lowest bar close of the day",
            "judged_on": JUDGED,
            "at_the_starting_size": {
                "largest_daily_loss_pct": float(max(0.0, -lowpct.min())) if n else 0.0, "on": day(worst_i),
                "days_beyond_the_daily_limit": int(len(over)) if daily > 0 else None,
                "deepest_drawdown_pct": float(fall.max()) if n else 0.0, "deepest_drawdown_on": day(int(fall.argmax())) if n else None,
                "units": "percent of the starting balance, at the lowest bar close"},
            "total_drawdown_breached": ft >= 0 and ft == dead, "daily_drawdown_breached": fd >= 0 and fd == dead,
            "account_would_have_been_stopped_on": day(dead), "days_survived": int(dead + 1) if dead >= 0 else None,
            "largest_daily_loss_on_the_rule_basis_pct": float(w["worst_rule"][0]),
            "verdict": (f"BREACH: an account opened on day one at this size would have been stopped on {day(dead)}, {dead + 1} days in "
                        "(starting size, against the starting balance)." if dead >= 0 else
                        "An account opened on day one at this size stays inside both limits for the whole history."
                        + (" One opened at a worse moment would not: see at_the_starting_size and rule_compliance." if later else "")),
        },
    }
    if target > 0:
        reached = int(w["reached"][0])
        out["limits"]["profit_target_pct"] = target
        out["limits"]["profit_target_reached_on"] = day(reached)
        out["limits"]["target_before_breach"] = reached >= 0 and (dead < 0 or reached < dead)
    if ov.get("daily_loss_guard"):
        hit = np.flatnonzero(r["seen"] > 0)
        g = ov["daily_loss_guard"]
        out["daily_loss_guard"] = {
            "level_pct": g["pct"], "trigger_days": int(len(hit)),
            "loss_seen_at_the_bar_close_pct": {"mean": float(r["seen"][hit].mean()), "worst": float(r["seen"][hit].max())} if len(hit) else None,
            "cost_paid_to_close_and_reopen_pct": {"total": float(r["cost"][hit].sum()), "mean": float(r["cost"][hit].mean())} if len(hit) else None,
            "days": [{"date": day(i), "loss_seen_pct": float(r["seen"][i]), "cost_pct": float(r["cost"][i])} for i in hit[:12]],
            "days_listed": f"the first {min(len(hit), 12)} of {len(hit)}; worst_days and its CSV show every day",
            "model": f"The guard acts only after a bar has closed beyond {g['pct']:g}% of the starting balance at the starting size "
                     "(the same basis as the rule lines, so a grown account does not trigger it more often): the loss at that close is "
                     f"taken (it is larger than the level), the book is flat for the rest of the day, and closing and reopening costs "
                     f"{g.get('slippage_mult', 2.0):g} x each open position's round trip. Positions are reopened at the next day's first bar. "
                     "Real fills inside the bar are not modelled; a gap through the level is.",
            "units": "percent of the starting balance"}
    if ov.get("cppi"):
        expo = r["s"] / max(scale, 1e-12)
        out["cppi"] = {
            "mode": "resize", "lowest_exposure": float(expo.min()), "average_exposure": float(expo.mean()),
            "days_below_a_quarter_exposure": int((expo < 0.25).sum()), "exposure_on_the_last_day": float(expo[-1]),
            "resize_cost_pct_total": float(r["rcost"].sum()),
            "model": "CPPI rescales the WHOLE book, open positions included, at each day's open, from the cushion above the floor as "
                     "it stood at the previous close (floor on the same basis as the total-drawdown rule). Resizing is a trade: the "
                     "round trip is charged on the fraction of the open positions moved. A book throttled to a sliver is not "
                     "'safe', it is nearly dead: read days_below_a_quarter_exposure."}
    out.update(_bal=bal, _first=dead if dead >= 0 else None, _ppy=ppy, _pct=pct, _lowpct=lowpct, _eff=eff, _effl=effl)
    if per_leg:
        base = prev if comp else np.full(n, start)
        out["_pnl"] = (c["D"] * c["risk"][None, :] * scale * (base * effl / 100.0)[:, None]).sum(0)
    return out


def by_year(c: dict, acct: dict) -> list[dict]:
    bal, days, start = acct["_bal"], c["days"], acct["start_balance"]
    out, prev = [], start
    for y in sorted(set(days.year)):
        m = np.asarray(days.year == y)
        seg = bal[m]
        peak = np.maximum.accumulate(np.concatenate([[prev], seg]))
        out.append({"year": int(y), "return_pct": float((seg[-1] / prev - 1) * 100) if prev > 0 else 0.0,
                    "max_drawdown_pct": float((1 - np.concatenate([[prev], seg]) / peak).max() * 100)})
        prev = seg[-1]
    return out


def correlations(c: dict) -> dict:
    """Correlation of the legs' weekly results: legs that gain and give back in the same weeks are one bet."""
    D = c["D"]
    k = len(D) // 7
    n = D.shape[1]
    if n < 2 or k < 8:
        return {"average": None, "pairs": []}
    Wk = D[: k * 7].reshape(k, 7, n).sum(1)
    sd = Wk.std(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(Wk.T)
    pairs = [{"a": c["labels"][i], "b": c["labels"][j], "correlation": None if not (sd[i] > 0 and sd[j] > 0) else float(C[i, j])}
             for i in range(n) for j in range(i + 1, n)]
    vals = [p["correlation"] for p in pairs if p["correlation"] is not None]
    pairs.sort(key=lambda p: -(p["correlation"] if p["correlation"] is not None else -9))
    return {"average": float(np.mean(vals)) if vals else None, "pairs": pairs}


def heat(legs: list[dict], lo, hi) -> dict:
    """How many positions were open at once, and how much of the account that put at risk."""
    ev = []
    for x in legs:
        for t in x["trades"]:
            if pd.Timestamp(t["et"], unit="s") < lo or pd.Timestamp(t["xt"], unit="s") > hi + pd.Timedelta(days=1):
                continue
            ev += [(t["et"], 1, x["risk"]), (t["xt"], 0, x["risk"])]
    ev.sort(key=lambda e: (e[0], e[1]))                              # at the same moment, closes come before opens
    open_n = most = 0
    at_risk = worst = 0.0
    for _, is_open, risk in ev:
        if is_open:
            open_n, at_risk = open_n + 1, at_risk + risk
            most, worst = max(most, open_n), max(worst, at_risk)
        else:
            open_n, at_risk = open_n - 1, at_risk - risk
    return {"most_positions_open_at_once": int(most), "most_risk_open_at_once_pct": float(worst), "trades": len(ev) // 2}


PATHS, SEED, BLOCK = 2000, 11, 14
ESTIMATOR = ("One estimator everywhere: the book's days (with their intraday bar closes) are resampled in 14-day blocks into "
             "{paths} one-year futures with seed 11, {haircut:.0%} of the average daily edge removed, and each future is walked "
             "through the same account model as history (limits at the lowest bar close, overlays re-applied, a breached "
             "account stopped). The standard error is sqrt(p(1-p)/paths).")


def _blocks(n: int, horizon: int, paths: int, seed: int = SEED, blk: int = BLOCK) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = int(np.ceil(horizon / blk))
    idx = (rng.integers(0, n, size=(paths, k))[:, :, None] + np.arange(blk)[None, None, :]) % n
    return idx.reshape(paths, -1)[:, :horizon]


def _tensor(legs: list[dict], c: dict, vt=None, hcap: int = 400):
    """days x offset x slot: for each day, the bar-by-bar path (percent of stake) of every trade ENTERED that day, carried
    to its exit; and days x offset, what it costs to close and reopen them. vt = (scale per day, mode) pre-applies a
    volatility target the way history did."""
    days, n, K = c["days"], len(c["days"]), _c(c)["B"].shape[1]
    items, hmax = [], 1
    for j, x in enumerate(legs):
        idx = x["index"]
        dn = idx.normalize()
        p = days.get_indexer(dn)
        q = np.clip(((idx - dn).total_seconds().to_numpy() // (86_400.0 / K)).astype(int), 0, K - 1)
        tr = x.get("trades") or []
        pair = len(tr) == len(x["incs"])
        for m, (a, inc) in enumerate(x["incs"]):
            pp = p[a:a + len(inc)]
            if pp[0] < 0:
                continue
            ok = pp >= 0
            d = np.minimum(pp[ok] - pp[0], hcap - 1)
            w = 1.0 if vt is None else (float(vt[0][pp[0]]) if vt[1] == "entries" else vt[0][pp[ok]])
            t = tr[m] if pair else None
            g = float(x["risk"]) * float(x.get("rt") or 0.0) * t["entry"] / t["stop_dist"] * t.get("size", 1.0) if t and t.get("stop_dist") else 0.0
            items.append((pp[0], d, q[a:a + len(inc)][ok], inc[ok] * c["risk"][j] * w, g * (w if np.isscalar(w) else float(np.mean(w)))))
            hmax = max(hmax, int(d.max()) + 1)
    A, AG = np.zeros((n, hmax, K), np.float32), np.zeros((n, hmax), np.float32)
    for p0, d, q, v, g in items:
        np.add.at(A[p0], (d, q), v)
        AG[p0, : int(d.max()) + 1] += g
    return A, AG


class Sampler:
    """Resampled one-year futures of a book, drawn once and reused, so every scale and every book sees the same futures."""

    def __init__(self, used: dict, method: str = "day_blocks", legs=None, raw=None, vt=None, rows=None, horizon: int = 365,
                 paths: int = PATHS, seed: int = SEED):
        used = _c(used)
        rows = np.arange(len(used["dC"])) if rows is None else np.asarray(rows)
        n, self.T, self.P, self.method = len(rows), horizon, paths, method
        if n < 120:
            raise ToolError(f"Only {n} days of results: resampling a year needs at least 120.")
        self.mean = float(used["dC"][rows].mean())
        self.K = used["B"].shape[1]
        if method == "day_blocks":
            idx = _blocks(n, horizon, paths, seed)
            Bh, Gh = used["B"][rows], used["G"][rows]
            self._get = lambda t: (Bh[idx[:, t]], Gh[idx[:, t]])
            self.how = "days resampled in 14-day blocks, each day carrying its intraday bar closes (a trade longer than a block is cut at its edge)"
        elif method == "trades":
            if legs is None or raw is None:
                raise ToolError("The trade-carried method needs the book's legs.")
            A, AG = _tensor(legs, raw, vt)
            A, AG = A[rows], AG[rows]
            hmax, blk = A.shape[1], BLOCK
            k = int(np.ceil(horizon / blk))
            src = np.random.default_rng(seed).integers(0, n - blk, size=(paths, k))
            Tm, Tg = np.zeros((n - blk + 1, blk + hmax, self.K), np.float32), np.zeros((n - blk + 1, blk + hmax), np.float32)
            for j in range(blk):                           # each source block: its entries, with their whole paths
                Tm[:, j:j + hmax] += A[j:j + n - blk + 1]
                Tg[:, j:j + hmax] += AG[j:j + n - blk + 1]
            Bs, Gs = np.zeros((paths, k * blk + hmax, self.K), np.float32), np.zeros((paths, k * blk + hmax), np.float32)
            for q in range(k):
                Bs[:, q * blk:q * blk + blk + hmax] += Tm[src[:, q]]
                Gs[:, q * blk:q * blk + blk + hmax] += Tg[src[:, q]]
            self._get = lambda t: (Bs[:, t].astype(float), Gs[:, t].astype(float))
            self.how = ("trade-carried: 14-day blocks of ENTRY dates are resampled and every trade entered in a block is carried "
                        "whole, bar close by bar close, so no trade is cut and intraday lows are kept")
        else:
            raise ToolError("method is 'day_blocks' or 'trades'.")

    def walk(self, rules: dict, ov=None, scale: float = 1.0, haircut: float = 0.5, die: bool = True, record: bool = False) -> dict:
        adj = haircut * self.mean / self.K

        def get(t):
            B, G = self._get(t)
            return B - adj, G, None
        return walk(get, self.T, self.P, rules, {k: v for k, v in (ov or {}).items() if k != "vol_target"}, scale, die=die, record=record)

    def chance(self, rules, ov=None, scale: float = 1.0, haircut: float = 0.5) -> float:
        return float((self.walk(rules, ov, scale, haircut)["dead_at"] >= 0).mean())


def _se(p: float, paths: int) -> float:
    return float(np.sqrt(max(p * (1 - p), 0.0) / paths))


def futures(c: dict, rules: dict, scale: float = 1.0, horizon: int = 365, paths: int = PATHS, haircut: float = 0.5,
            ov: dict | None = None, sampler: Sampler | None = None) -> dict | None:
    """History happened once: the chance that a year like these breaks a limit."""
    if len(c["dC"]) < 120:
        return None
    sm = sampler or Sampler(c, horizon=horizon, paths=paths)
    w = sm.walk(rules, ov, scale, haircut)
    start, dead = rules["balance"], w["dead_at"] >= 0
    p = float(dead.mean())
    out = {"paths": sm.P, "horizon_days": sm.T, "share_of_average_edge_removed": haircut, "method": sm.how,
           "chance_of_breaching_a_limit": p, "standard_error": _se(p, sm.P),
           "chance_total_drawdown_limit": float(((w["first_tot"] >= 0) & (w["first_tot"] == w["dead_at"])).mean()),
           "chance_daily_limit": float(((w["first"][rules.get("daily_loss_basis", "initial")] == w["dead_at"]) & dead).mean()),
           "return_pct_5_50_95": [float(q) for q in np.percentile((w["b"] / start - 1) * 100, [5, 50, 95])],
           "drawdown_pct_50_95": [float(q) for q in np.percentile(w["dd_low"] * 100, [50, 95])],
           "note": "Returns here are of accounts that stop at a breach; a breached account keeps the loss at the low that broke the rule."}
    if (ov or {}).get("cppi"):
        thr = ~dead & (w["exposure_last"] < 0.25)
        out["share_ending_throttled_below_a_quarter_exposure"] = float(thr.mean())
        out["chance_of_breach_or_ending_throttled"] = float((dead | thr).mean())
        out["about_throttled"] = ("CPPI turns many would-be breaches into accounts that end the year alive but trading under a quarter "
                                  "of their size. They are not counted as breached; they are not healthy either. Read both lines, and "
                                  "the 5th percentile return.")
    tgt = rules.get("profit_target_pct") or 0.0
    if tgt > 0:
        hit = (w["reached"] >= 0) & ((w["dead_at"] < 0) | (w["reached"] < w["dead_at"]))
        out["chance_target_before_breach"] = float(hit.mean())
        out["median_days_to_target"] = float(np.median(w["reached"][hit]) + 1) if hit.any() else None
    return out


def account_starts(c: dict, rules: dict, ov: dict | None = None, scale: float = 1.0, every="month", horizon: int = 365,
                   withdraw_monthly: bool = False, detail: bool = False) -> dict:
    """Start a fresh account on every month-start (or every N days) and run each through the rules: how the book would
    have treated someone who began on any of those dates."""
    c = _c(c)
    days, n = c["days"], len(c["dC"])
    if every == "month":
        starts = np.flatnonzero(np.concatenate([[True], days.month[1:] != days.month[:-1]]))
    else:
        starts = np.arange(0, n, max(int(every), 1))
    starts = starts[starts <= n - 30]
    if not len(starts):
        raise ToolError("Too little history for even one fresh start (30 days are needed).")
    P, T = len(starts), int(min(horizon, n))
    mend = np.concatenate([days.month[1:] != days.month[:-1], [False]])
    B, G = c["B"], c["G"]

    def get(t):
        rows = starts + t
        live = rows < n
        r = np.minimum(rows, n - 1)
        return np.where(live[:, None], B[r], 0.0), np.where(live, G[r], 0.0), live
    target = rules.get("profit_target_pct") or 0.0
    w = walk(get, T, P, rules, {k: v for k, v in (ov or {}).items() if k != "vol_target"}, scale, die=True,
             withdraw=(lambda t: mend[np.minimum(starts + t, n - 1)] & (starts + t < n)) if withdraw_monthly else None,
             stop_at_target=target > 0 and not withdraw_monthly)
    start = rules["balance"]
    dead, reach = w["dead_at"] >= 0, (w["reached"] >= 0) & ((w["dead_at"] < 0) | (w["reached"] < w["dead_at"]))
    full = (starts + T <= n) | dead | (reach & (target > 0) & (not withdraw_monthly))        # ran to a verdict
    ret = (w["b"] + w["payout"]) / start * 100 - 100
    yrs = np.maximum(w["days_run"], 1) / 365.0
    worst = int(np.argmin(w["low_min"]))
    out = {"starts": int(P), "every": "month-start" if every == "month" else f"{int(every)} days", "horizon_days": T,
           "first_start": str(days[starts[0]].date()), "last_start": str(days[starts[-1]].date()),
           "share_of_starts_that_breach": float(dead.mean()), "starts_that_breach": int(dead.sum()),
           "breached_starts": [str(days[s].date()) for s in starts[dead]][:60],
           "median_days_to_breach": float(np.median(w["dead_at"][dead]) + 1) if dead.any() else None,
           "starts_cut_short_by_the_end_of_data": int((~full).sum()),
           "worst_low_pct_below_start": float(max(0.0, (1 - w["low_min"].min() / start) * 100)), "worst_low_start": str(days[starts[worst]].date()),
           "return_pct_5_50_95": [float(q) for q in np.percentile(ret, [5, 50, 95])],
           "reading": "Each start is one account opened on that date and run for the horizon, or until it breaks a rule"
                      + (" or reaches the target" if target > 0 and not withdraw_monthly else "") + ". Starts overlap, so they are "
                      "not independent: read the share as a description of history, and the resampled chance as the forecast."}
    if rules["max_daily_drawdown_pct"] > 0:
        byb = {k: float((v >= 0).mean()) for k, v in w["first"].items()}
        out["share_of_starts_with_a_daily_breach_by_basis"] = byb
        if max(byb.values()) - min(byb.values()) >= max(0.05, 1.0 / P):
            out["warning"] = ("THE DAILY-LOSS CONCLUSION DEPENDS ON THE BASIS (" + ", ".join(f"{k}: {v:.0%} of starts" for k, v in byb.items())
                              + f"). This account is judged on '{rules.get('daily_loss_basis', 'initial')}': check which reading yours uses.")
    if (ov or {}).get("cppi"):
        out["share_of_starts_ending_throttled_below_a_quarter_exposure"] = float((~dead & (w["exposure_last"] < 0.25)).mean())
    if target > 0:
        out["share_of_starts_reaching_the_target_first"] = float(reach.mean())
        out["median_days_to_target"] = float(np.median(w["reached"][reach]) + 1) if reach.any() else None
    if withdraw_monthly:
        pay = w["payout"] / start * 100 / yrs
        out["monthly_withdrawal"] = {"rule": "at each month-end any balance above the starting balance is paid out and the account "
                                             "continues from the starting balance",
                                     "payout_pct_of_start_per_year_5_50_95": [float(q) for q in np.percentile(pay, [5, 50, 95])],
                                     "payout_pct_per_year_mean": float(pay.mean()),
                                     "payout_pct_per_year_mean_counting_breached_starts_as_lost": float((w["payout"] / start * 100 / (T / 365.0)).mean())}
    if detail:
        out["each_start"] = [{"start": str(days[s].date()), "outcome": "breach" if dead[i] else "target" if reach[i] and target > 0 else "ran",
                              "days": int(w["days_run"][i]), "return_pct": float(ret[i]),
                              "lowest_pct_below_start": float(max(0.0, (1 - w["low_min"][i] / start) * 100))} for i, s in enumerate(starts)]
    return out


def sizing_table(c: dict, rules: dict, with_futures: bool = True, ov: dict | None = None) -> dict:
    """The same book at other sizes, overlays re-run at each: what history did, what fresh starts did, and the resampled chance."""
    limited = rules["max_total_drawdown_pct"] > 0 or rules["max_daily_drawdown_pct"] > 0
    sm = Sampler(c) if with_futures and limited and len(c["dC"]) >= 120 else None
    rows = []
    for s in SCALES:
        a = account(c, rules, s, overlays=ov)
        row = {"risk_scale": s, "annual_return_pct": a["annual_return_pct"], "max_drawdown_pct": a["max_drawdown_pct"],
               "stopped_in_history_on": a["limits"]["account_would_have_been_stopped_on"], "breached_in_history": a["_first"] is not None}
        if limited and len(c["dC"]) >= 60:
            row["share_of_monthly_starts_that_breach"] = account_starts(c, rules, ov, s)["share_of_starts_that_breach"]
        if sm is not None:
            p = sm.chance(rules, ov, s)
            row["chance_of_breach_next_year"], row["standard_error"] = p, _se(p, sm.P)
        rows.append(row)
    best = None
    if limited:
        lo, hi = 0.05, 8.0
        if account(c, rules, lo, overlays=ov)["_first"] is None:
            for _ in range(20):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if account(c, rules, mid, overlays=ov)["_first"] is None else (lo, mid)
            best = np.floor(lo * 100) / 100                                   # round DOWN, then prove it by running it
            while best > 0 and account(c, rules, float(best), overlays=ov)["_first"] is not None:
                best = round(best - 0.01, 2)
            best = float(best) if best > 0 else None
    safe = [r["risk_scale"] for r in rows if not r["breached_in_history"] and r.get("chance_of_breach_next_year", 0) <= 0.05]
    return {"rows": rows, "largest_scale_with_no_breach_in_history": best,
            "largest_tested_scale_under_5pct_breach_chance": max(safe) if safe and limited else None,
            "reading": "risk_scale multiplies every leg's risk; overlays are re-run at each scale. History is one path and the "
                       "best case: size from the resampled chance of breach and the share of fresh starts that breach, then one step lower."}


def _quick(dC: np.ndarray, E: np.ndarray, rules: dict, ppy: float) -> dict:
    """Sharpe, annual return and worst drop of the book under many alternative daily scale series at once (rows of E)."""
    x = dC[None, :] * E / 100.0
    start = rules["balance"]
    eq = start * (np.cumprod(1 + np.clip(x, -0.99, None), axis=1) if rules["sizing"] == "compound" else 1 + np.cumsum(x, axis=1))
    full = np.concatenate([np.full((len(E), 1), start), eq], axis=1)
    sd = x.std(1)
    yrs = max(len(dC) / ppy, 1e-9)
    return {"sharpe": np.where(sd > 0, x.mean(1) / np.where(sd > 0, sd, 1) * np.sqrt(ppy), 0.0),
            "dd": (1 - full / np.maximum.accumulate(full, axis=1)).max(1) * 100,
            "ann": (np.clip(eq[:, -1] / start, 1e-9, None) ** (1 / yrs) - 1) * 100}


def _word(p: float, what: str) -> str:
    return (f"beats the {what} (p = {p:.3f})" if p < 0.05 else
            f"borderline against the {what} (p = {p:.3f}): not distinguishable from it at the usual 5% level" if p < 0.10 else
            f"no better than the {what} (p = {p:.2f})")


def run_book(legs: list[dict], rules: dict, start=None, end=None, window: str = "common", overlays: dict | None = None):
    """Combine the legs, apply the overlays, walk the account. Returns (raw combined, combined as traded, account, vt)."""
    ov = overlays or {}
    c = combine(legs, start, end, window)
    used, vt = c, None
    v = ov.get("vol_target")
    if v:
        s = vt_scale(c["dC"], v["span"], v["cap"])
        vt = (s, v["mode"])
        if v["mode"] == "resize":
            cb = _c(c)                                     # resizing open positions daily is a trade: the round trip on the
            cost = np.abs(np.diff(s, prepend=s[0])) * cb["G"]   # fraction moved, paid at the day's open
            Bs = cb["B"] * s[:, None]
            Bs[:, 0] -= cost
            used = {**c, "B": Bs, "G": cb["G"] * s, "D": c["D"] * s[:, None], "dC": c["dC"] * s - cost, "dL": c["dL"] * s - cost,
                    "resize_cost_pct_total": float(cost.sum())}
        else:                                             # each trade keeps the scale of the day it was entered
            scaled = []
            for x in legs:
                pos = c["days"].get_indexer(x["index"].normalize())
                sc = [float(s[pos[a]]) if pos[a] >= 0 else 1.0 for a, _ in x["incs"]]
                m = mtm_from(x["incs"], len(x["index"]), sc)
                scaled.append({**x, "mtm": pd.Series(m[x["warm"]:], index=x["index"][x["warm"]:])})
            used = {**combine(scaled, c["days"][0], c["days"][-1], window), "cut": c["cut"]}
    a = account(used, rules, per_leg=True, overlays=ov, raw=c)
    return c, used, a, vt


def _addd(x: np.ndarray) -> float:
    cum = np.concatenate([[0.0], np.cumsum(x)])
    return float((np.maximum.accumulate(cum) - cum).max())


def lomo(days, xa: np.ndarray, xb: np.ndarray, ppy: float = 365.0, names=("a", "b")) -> dict:
    """Leave one calendar month out: does a's advantage over b (two daily series, in percent) survive without its single
    best month? Sums, not compounding, so months add up. One month that carries the result is an event, not a rule."""
    key = np.asarray(days.year * 100 + days.month)
    months = sorted(set(key.tolist()))
    lab = lambda m: f"{m // 100}-{m % 100:02d}"  # noqa: E731
    d = xa - xb
    tot = float(d.sum())
    sr = lambda x: float(x.mean() / x.std() * np.sqrt(ppy)) if len(x) > 2 and x.std() > 0 else 0.0  # noqa: E731
    g_s, g_d = sr(xa) - sr(xb), _addd(xb) - _addd(xa)
    rows = []
    for m in months:
        k = key != m
        rows.append((m, float(d[k].sum()), sr(xa[k]) - sr(xb[k]), _addd(xb[k]) - _addd(xa[k]), _addd(xa[k]), _addd(xb[k])))
    sign = 1.0 if tot >= 0 else -1.0
    r_m = min(rows, key=lambda q: sign * q[1])              # the month whose removal hurts the return difference most
    s_m = min(rows, key=lambda q: (1.0 if g_s >= 0 else -1.0) * q[2])
    d_m = min(rows, key=lambda q: (1.0 if g_d >= 0 else -1.0) * q[3])
    ra, rb = _addd(xa), _addd(xb)
    ratio = ra / rb if rb > 0 else None
    q_m = max(rows, key=lambda q: abs((q[4] / q[5] if q[5] > 0 else 1.0) / ratio - 1.0)) if ratio else None
    moved = abs((q_m[4] / q_m[5] if q_m[5] > 0 else 1.0) / ratio - 1.0) if q_m else 0.0
    weak = lambda full, wo: abs(full) > 1e-9 and wo * (1.0 if full >= 0 else -1.0) <= 0.25 * abs(full)  # noqa: E731

    def whose(m):                                           # the month is an event of the book that moved most in it
        k = key == m
        sa, sb = float(xa[k].sum()), float(xb[k].sum())
        own = names[0] if abs(sa) >= abs(sb) else names[1]
        v = sa if own == names[0] else sb
        return {"month": lab(m), names[0]: sa, names[1]: sb, "belongs_to": own,
                "text": f"in {lab(m)} {names[0]} made {sa:+.1f}% and {names[1]} {sb:+.1f}%: the event is {own}'s own {'gain' if v >= 0 else 'loss'}"}
    one = [w_ for w_ in (
        (f"the return difference ({tot:+.1f}% in all) is {r_m[1]:+.1f}% without {lab(r_m[0])}", r_m[0]) if weak(tot, r_m[1]) else None,
        (f"the Sharpe difference ({g_s:+.2f}) is {s_m[2]:+.2f} without {lab(s_m[0])}", s_m[0]) if weak(g_s, s_m[2]) else None,
        (f"the drawdown difference ({g_d:+.1f} points) is {d_m[3]:+.1f} without {lab(d_m[0])}", d_m[0]) if weak(g_d, d_m[3]) else None,
        (f"the ratio of the two drawdowns, which sets the matched sizes, moves {moved:.0%} without {lab(q_m[0])}", q_m[0])
        if q_m and moved >= 0.25 else None) if w_]
    events = [whose(m) for m in dict.fromkeys(m for _, m in one)]
    kind = f"{names[0]}'s advantage over {names[1]}" if tot >= 0 else f"{names[0]}'s shortfall against {names[1]}"
    return {"months": len(months),
            "return_difference_pct": {"all_months": tot, "without_its_most_important_month": r_m[1], "that_month": lab(r_m[0])},
            "sharpe_difference": {"all_months": g_s, "without_its_most_important_month": s_m[2], "that_month": lab(s_m[0])},
            "drawdown_difference_points": {"all_months": g_d, "without_its_most_important_month": d_m[3], "that_month": lab(d_m[0]),
                                           "note": f"{names[1]}'s deepest fall minus {names[0]}'s, in percent of the stake (sums)"},
            **({"drawdown_ratio": {"all_months": ratio, "without_the_month_that_moves_it_most": q_m[4] / q_m[5] if q_m[5] > 0 else None,
                                   "that_month": lab(q_m[0])}} if q_m else {}),
            "one_event": bool(one),
            **({"events": [{k: v for k, v in e.items() if k != "text"} for e in events]} if events else {}),
            "note": ("ONE MONTH CARRIES IT: " + "; ".join(w_ for w_, _ in one) + ". " + "; ".join(e["text"] for e in events).capitalize()
                     + f". {kind[0].upper() + kind[1:]} that rests on one event is an anecdote: it says what happened then, not what "
                     "either rule does." if one else
                     "No single month carries the difference: it shrinks by less than three quarters when any one month is left out.")}


def placebo(c: dict, a: dict, rules: dict, draws: int = 200, seed: int = 5) -> dict:
    """Is a SCALE overlay's timing worth anything (volatility target, CPPI)? Compare it with the same scale series moved to
    random other dates (a circular shift keeps its distribution and its persistence) and with a constant scale of the
    same average. Not a test of the daily-loss guard, which is triggered by the loss itself: see guard_control."""
    raw, n = c["dC"], len(c["dC"])
    eff = np.clip(np.where(np.abs(raw) > 1e-9, a["_pct"] / np.where(np.abs(raw) > 1e-9, raw, 1.0), np.nan), 0.0, 6.0)
    eff = np.where(np.isfinite(eff), eff, np.nanmedian(eff) if np.isfinite(eff).any() else 1.0)
    rng = np.random.default_rng(seed)
    E = np.stack([np.roll(eff, int(k)) for k in rng.integers(30, max(n - 30, 31), draws)] + [np.full(n, eff.mean()), eff])
    q = _quick(raw, E, rules, a["_ppy"])
    real = {k: float(v[-1]) for k, v in q.items()}
    flat = {k: float(v[-2]) for k, v in q.items()}
    pl = {k: v[:-2] for k, v in q.items()}
    p_s, p_d = float((pl["sharpe"] >= real["sharpe"]).mean()), float((pl["dd"] <= real["dd"]).mean())
    days = c["days"]
    xr, xf = raw * eff, raw * eff.mean()                   # the overlay against a constant scale of the same average: matched sizes
    lo = lomo(days, xr, xf, a["_ppy"], ("with the overlay", "constant scale"))
    yrs = [{"year": int(y), "with_overlay_pct": float(xr[np.asarray(days.year == y)].sum()),
            "constant_scale_of_the_same_average_pct": float(xf[np.asarray(days.year == y)].sum()),
            "difference": float((xr - xf)[np.asarray(days.year == y)].sum())} for y in sorted(set(days.year))]
    better = p_s < 0.05 or (p_d < 0.05 and real["ann"] >= 0.9 * float(np.median(pl["ann"])))
    return {"control": f"{draws} placebos: the overlay's own daily scale series shifted to random other dates",
            "average_scale": float(eff.mean()),
            "sharpe": a["sharpe"], "placebo_sharpe_median": float(np.median(pl["sharpe"])), "p_sharpe": p_s,
            "max_drawdown_pct": a["max_drawdown_pct"], "placebo_max_drawdown_pct_median": float(np.median(pl["dd"])), "p_drawdown": p_d,
            "annual_return_pct": a["annual_return_pct"], "placebo_annual_return_pct_median": float(np.median(pl["ann"])),
            "constant_scale_of_the_same_average": {"sharpe": flat["sharpe"], "max_drawdown_pct": flat["dd"], "annual_return_pct": flat["ann"]},
            "by_year_against_a_constant_scale_of_the_same_average": yrs,
            "leave_one_month_out": lo,
            "earned": bool(better and not lo["one_event"]),
            "verdict": f"Sharpe: {_word(p_s, 'placebo')}. Drawdown: {_word(p_d, 'placebo')}. "
                       + ("Its timing adds something a random scale of the same distribution does not" + (
                           ", BUT " + lo["note"] + " 'Beats the placebo' here is a statement about that month, not an endorsement."
                           if lo["one_event"] else "; and no single month carries it. That is evidence in this sample, not a promise.")
                          if p_s < 0.05 or p_d < 0.05 else
                          "Read it as leverage, not timing: a constant scale of the same average is the honest comparison."),
            "units": {"p_sharpe": "share of placebos with a Sharpe at least as high", "p_drawdown": "share of placebos with a drop at least as small"}}


def guard_control(used: dict, rules: dict, ov: dict, a: dict, without: dict, draws: int = 200, seed: int = 9) -> dict:
    """The daily-loss guard against a control that can test it: flattening the book on the SAME NUMBER of randomly chosen
    days, at a random bar of the day, paying the same costs."""
    used = _c(used)
    n, K = used["B"].shape
    k = int((a.get("daily_loss_guard") or {}).get("trigger_days") or 0)
    base = {"trigger_days": k, "with_guard": {x: a[x] for x in ("annual_return_pct", "sharpe", "max_drawdown_pct", "worst_day_pct")},
            "without_guard": {x: without[x] for x in ("annual_return_pct", "sharpe", "max_drawdown_pct", "worst_day_pct")},
            "cost_of_the_guard_pct_a_year": float(without["annual_return_pct"] - a["annual_return_pct"])}
    if k == 0:
        return {**base, "verdict": "The guard never triggered in this history, so it changed nothing and nothing can be said about it."}
    rng = np.random.default_rng(seed)
    F = np.full((n, draws), -1)
    for j in range(draws):
        F[rng.choice(n, size=min(k, n), replace=False), j] = rng.integers(0, K, size=min(k, n))
    get, _ = _hist(used)
    w = walk(lambda t: (np.broadcast_to(get(t)[0], (draws, K)), np.broadcast_to(get(t)[1], (draws,)), None), n, draws,
             {**rules, "sizing": "fixed", "daily_loss_basis": "initial"},          # the same walk as account(): starting size
             {x: v for x, v in ov.items() if x != "vol_target"}, 1.0, die=False, record=True, force=F)
    pct = w["rec"]["pct"]
    sd = pct.std(0)
    sh = np.where(sd > 0, pct.mean(0) / np.where(sd > 0, sd, 1) * np.sqrt(a["_ppy"]), 0.0)
    eq = np.cumprod(1 + np.clip(pct, -99.0, None) / 100.0, axis=0) if rules["sizing"] == "compound" else 1 + np.cumsum(pct, axis=0) / 100.0
    eq = np.concatenate([np.ones((1, draws)), eq])
    dd, wd = (1 - eq / np.maximum.accumulate(eq, axis=0)).max(0) * 100, -pct.min(0)
    p_s, p_d, p_w = float((sh >= a["sharpe"]).mean()), float((dd <= a["max_drawdown_pct"]).mean()), float((wd <= a["worst_day_pct"]).mean())
    return {**base, "control": f"{draws} controls: the book flattened on {k} randomly chosen days at a random bar, same costs",
            "control_sharpe_median": float(np.median(sh)), "p_sharpe": p_s,
            "control_max_drawdown_pct_median": float(np.median(dd)), "p_drawdown": p_d,
            "control_worst_day_pct_median": float(np.median(wd)), "p_worst_day": p_w,
            "verdict": f"Sharpe: {_word(p_s, 'random-day control')}. Drawdown: {_word(p_d, 'random-day control')}. Worst day: "
                       f"{_word(p_w, 'random-day control')}. A guard is insurance with a premium ({base['cost_of_the_guard_pct_a_year']:+.1f}% a "
                       "year here), judged on the worst day and the breach chance it buys, never on Sharpe; and this model still "
                       "fills at a bar close, which a live stop-out in a fast market will not get."}


def closed_daily(x: dict, days) -> np.ndarray:
    """Per day, the R a leg booked from positions that were closed that day (the rest of the day's result was open profit)."""
    pos = days.get_indexer(x["index"].normalize())
    out = np.zeros(len(days))
    for a, inc in x["incs"]:
        z = a + len(inc) - 1
        if pos[z] < 0:
            continue
        k = np.arange(a, z + 1)
        out[pos[z]] += inc[pos[k] == pos[z]].sum()
    return out


def worst_days(legs: list[dict], c: dict, a: dict, n: int = 10) -> list[dict]:
    pct, eff = a["_pct"], a["_effl"]
    contrib = c["D"] * c["risk"][None, :] * eff[:, None]
    closed = np.column_stack([closed_daily(x, c["days"]) for x in legs]) * c["risk"][None, :] * eff[:, None]
    rows = []
    ent = [(np.array([t["et"] for t in x["trades"]], float), np.array([t["xt"] for t in x["trades"]], float),
            np.array([t["dir"] for t in x["trades"]], float)) for x in legs]
    for i in np.argsort(pct)[:n]:
        lo_s = c["days"][i].value / 1e9
        on = [(et < lo_s + 86_400) & (xt >= lo_s) for et, xt, _ in ent]
        rows.append({"date": str(c["days"][i].date()), "book_pct": float(pct[i]), "lowest_bar_close_pct": float(a["_lowpct"][i]),
                     "positions_open_that_day": {"long": int(sum(((d_ > 0) & m).sum() for (_, _, d_), m in zip(ent, on, strict=True))),
                                                 "short": int(sum(((d_ < 0) & m).sum() for (_, _, d_), m in zip(ent, on, strict=True))),
                                                 "legs_with_a_position": int(sum(bool(m.any()) for m in on))},
                     "legs_pct": {lab: float(contrib[i, j]) for j, lab in enumerate(c["labels"]) if abs(contrib[i, j]) > 1e-9},
                     "from_positions_closed_that_day_pct": float(closed[i].sum()),
                     "from_positions_still_open_pct": float(contrib[i].sum() - closed[i].sum())})
    return rows


def daily_csv(path: str, c: dict, a: dict) -> int:
    df = pd.DataFrame({"date": [str(d.date()) for d in c["days"]], "balance": a["_bal"].round(2), "day_pct": a["_pct"].round(5),
                       "lowest_bar_close_pct": a["_lowpct"].round(5), "scale": a["_eff"].round(4)})
    for j, lab in enumerate(c["labels"]):
        df[f"{lab} (R)"] = c["D"][:, j].round(5)
    df.to_csv(path, index=False)
    return len(df)


def _hist_p(xa: np.ndarray, xb: np.ndarray, seed: int = SEED + 1, draws: int = 1000) -> dict:
    """A paired test that leverage cannot pass: the WHOLE shared history of both books resampled with the same 14-day
    blocks at full length, and the difference of their Sharpe ratios taken on each resample. Sharpe does not change
    with size, so two books that differ only by scale give a difference of exactly zero."""
    n = len(xa)
    ix = _blocks(n, n, draws, seed)
    A, B = xa[ix], xb[ix]
    sr = lambda X: np.where(X.std(1) > 0, X.mean(1) / np.where(X.std(1) > 0, X.std(1), 1.0), 0.0) * np.sqrt(365.0)  # noqa: E731
    d = sr(A) - sr(B)
    same = bool(np.abs(d).max() < 1e-9)
    return {"history_difference": float(_sr0(xa) - _sr0(xb)), "p_sharpe_difference_not_above_zero": float((d <= 1e-12).mean()),
            **({"identical": "the two series have the same Sharpe on every resample: they differ by size only, or not at all"} if same else {})}


def _sr0(x: np.ndarray) -> float:
    return float(x.mean() / x.std() * np.sqrt(365.0)) if len(x) > 2 and x.std() > 0 else 0.0


MATCH = ("breach", "loss", "payout")


def compare(A: dict, B: dict, method: str = "day_blocks", horizon: int = 365, paths: int = PATHS, haircut: float = 0.5,
            target_breach: float = 0.05, normalise: bool = False, match_on: str = "breach", loss_pct: float = 5.0,
            target_payout: float | None = None) -> dict:
    """Two books on the same resampled futures. A, B: {"c", "used", "a", "legs", "rules", "ov", "vt", "name"}."""
    if match_on not in MATCH:
        raise ToolError("match_on is 'breach' (the chance of breaking a limit), 'loss' (the chance of ending the year below "
                        "minus loss_pct percent) or 'payout' (the expected payout).")
    days = A["c"]["days"].intersection(B["c"]["days"])
    n = len(days)
    if n < 250:
        raise ToolError(f"The two books share only {n} days. A comparison needs about 250.")

    def measures(w, bal):
        ret, dead = (w["b"] / bal - 1) * 100, w["dead_at"] >= 0
        return {"breach": float(dead.mean()), "loss": float((ret <= -loss_pct).mean()),
                "payout": float(np.where(dead, 0.0, np.maximum(ret, 0.0)).mean()), "_ret": ret, "_dead": dead}
    sides = []
    for S in (A, B):
        rows = S["c"]["days"].get_indexer(days)
        sm = Sampler(S["used"], method, S["legs"], S["c"], S.get("vt"), rows, horizon, paths)
        k = 1.0 / max(float(np.mean(S["a"]["_eff"][rows])), 1e-6) if normalise else 1.0
        w = sm.walk(S["rules"], S["ov"], k, haircut, die=False, record=True)
        wd = sm.walk(S["rules"], S["ov"], k, haircut)
        pct = w["rec"]["pct"]
        sd = pct.std(0)
        sides.append({"S": S, "sm": sm, "k": k, "rows": rows, "final_pct": (w["b"] / S["rules"]["balance"] - 1) * 100,
                      "sharpe": np.where(sd > 0, pct.mean(0) / np.where(sd > 0, sd, 1) * np.sqrt(365.0), 0.0),
                      "worst_day_pct": -pct.min(0), "breach": w["dead_at"] >= 0, "m": measures(wd, S["rules"]["balance"]), "wd": wd,
                      "hist": S["a"]["_pct"][rows] * k})

    def stopped(e, m, w, scale=None):
        p = m["breach"]
        thr = ~m["_dead"] & (w["exposure_last"] < 0.25)
        return {"chance_of_breach": p, "standard_error": _se(p, paths),
                f"chance_of_ending_below_minus_{loss_pct:g}pct": m["loss"], "expected_payout_pct": m["payout"],
                "return_pct_5th_percentile": float(np.percentile(m["_ret"], 5)),
                **({"share_ending_throttled_below_a_quarter_exposure": float(thr.mean())} if e["S"]["ov"].get("cppi") else {})}

    def side(e):
        return {"return_pct_median": float(np.median(e["final_pct"])), "sharpe_median": float(np.median(e["sharpe"])),
                "worst_day_pct_median": float(np.median(e["worst_day_pct"])), **stopped(e, e["m"], e["wd"]),
                "history_mean_day_pct": float(e["S"]["a"]["_pct"][e["rows"]].mean()),
                **({"normalised_by": e["k"]} if normalise else {})}

    def diff(x, y, bigger_is_better=True):
        d = x - y
        lo, hi = np.percentile(d, [5, 95])
        return {"mean": float(d.mean()), "median": float(np.median(d)), "range_5_to_95": [float(lo), float(hi)],
                "p_a_not_better": float((d <= 0).mean() if bigger_is_better else (d >= 0).mean())}
    ba, bb = sides[0]["breach"], sides[1]["breach"]
    only_a, only_b = int((ba & ~bb).sum()), int((bb & ~ba).sum())
    from math import comb
    m, lo_ = only_a + only_b, min(only_a, only_b)
    p_breach = min(1.0, 2 * sum(comb(m, j) for j in range(lo_ + 1)) / 2 ** m) if m else 1.0
    target = target_breach if match_on != "payout" else float(target_payout if target_payout else sides[0]["m"]["payout"])

    def matched(e):
        S, sm = e["S"], e["sm"]
        bal = S["rules"]["balance"]
        if match_on != "payout" and S["rules"]["max_total_drawdown_pct"] <= 0 and S["rules"]["max_daily_drawdown_pct"] <= 0 and match_on == "breach":
            return None
        f = lambda s: measures(sm.walk(S["rules"], S["ov"], s * e["k"], haircut), bal)[match_on]  # noqa: E731 - overlays re-run at every scale
        if match_on == "payout":                           # the smallest size that pays the target
            grid = [0.02 * 1.5 ** i for i in range(16)]
            hit = next((i for i, s in enumerate(grid) if f(s) >= target), None)
            if hit is None:
                return {"risk_scale": None, "note": f"no size up to {grid[-1]:.1f}x reaches an expected payout of {target:.1f}%"}
            a_, b_ = (grid[hit - 1], grid[hit]) if hit else (grid[0], grid[0])
            for _ in range(8 if hit else 0):
                mid = (a_ + b_) / 2
                a_, b_ = (a_, mid) if f(mid) >= target else (mid, b_)
            a_ = b_
        else:                                              # the largest size that keeps the chance at or under the target
            a_, b_ = 0.02, 10.0
            if f(a_) > target:
                return {"risk_scale": None, "note": "even at a fiftieth of the size the chance is above the target"}
            for _ in range(14):
                mid = (a_ + b_) / 2
                a_, b_ = (mid, b_) if f(mid) <= target else (a_, mid)
        s = a_ * e["k"]
        wdie = sm.walk(S["rules"], S["ov"], s, haircut)
        half = sm.walk(S["rules"], S["ov"], s, haircut, die=False)
        fullw = sm.walk(S["rules"], S["ov"], s, 0.0, die=False)
        out = {"risk_scale": float(s), **stopped(e, measures(wdie, bal), wdie),
               "return_pct_median_half_edge": float(np.median(half["b"] / bal - 1) * 100),
               "return_pct_median_full_edge": float(np.median(fullw["b"] / bal - 1) * 100),
               "_half": (half["b"] / bal - 1) * 100, "_full": (fullw["b"] / bal - 1) * 100, "_hist": S["a"]["_pct"][e["rows"]] * s}
        if len(S["used"]["dC"]) >= 60 and (S["rules"]["max_total_drawdown_pct"] > 0 or S["rules"]["max_daily_drawdown_pct"] > 0):
            st = account_starts(S["used"], S["rules"], S["ov"], s, withdraw_monthly=True)
            out["fresh_accounts_every_month_start_in_its_own_history"] = {
                "share_of_starts_that_breach": st["share_of_starts_that_breach"], "starts": st["starts"],
                "payout_pct_per_year_mean": st["monthly_withdrawal"]["payout_pct_per_year_mean"],
                "payout_pct_per_year_mean_counting_breached_starts_as_lost":
                    st["monthly_withdrawal"]["payout_pct_per_year_mean_counting_breached_starts_as_lost"],
                "with": "monthly withdrawal of profit above the starting balance"}
        return out
    names = (A["name"], B["name"])
    ma, mb = matched(sides[0]), matched(sides[1])
    at = {names[0]: {k: v for k, v in (ma or {}).items() if not k.startswith("_")} or None,
          names[1]: {k: v for k, v in (mb or {}).items() if not k.startswith("_")} or None}
    both = bool(ma and mb and "_half" in ma and "_half" in mb)
    ha, hb = (ma["_hist"], mb["_hist"]) if both else (sides[0]["hist"], sides[1]["hist"])
    if both:
        at["a_minus_b"] = {"return_pct_half_edge": diff(ma["_half"], mb["_half"]),
                           "return_pct_full_edge": diff(ma["_full"], mb["_full"])}
        lk = f"chance_of_ending_below_minus_{loss_pct:g}pct"
        la, lb, qa, qb = ma[lk], mb[lk], ma["return_pct_5th_percentile"], mb["return_pct_5th_percentile"]
        if match_on == "breach" and (abs(la - lb) > 0.05 or abs(qa - qb) > max(1.5, 0.25 * max(abs(qa), abs(qb)))):
            at["warning"] = (f"MATCHED ON BREACH IS NOT MATCHED ON RISK: at these sizes {names[0]} ends the year below minus {loss_pct:g}% "
                             f"in {la:.0%} of futures and {names[1]} in {lb:.0%}; their 5th percentile returns are {qa:+.1f}% and {qb:+.1f}%. "
                             "A book that rarely breaches because it throttles or stops trading can still lose more: compare with match_on "
                             "loss as well before calling one better.")
    yr = []
    comp = A["rules"]["sizing"] == "compound"
    tot_y = lambda x: float((np.prod(1 + x / 100.0) - 1) * 100 if comp else x.sum())  # noqa: E731
    for y in sorted(set(days.year)):
        mk = np.asarray(days.year == y)
        r = [tot_y(e["hist"][mk]) for e in sides]
        row = {"year": int(y), names[0]: r[0], names[1]: r[1], "a_minus_b": r[0] - r[1]}
        if both:
            q = [tot_y(ha[mk]), tot_y(hb[mk])]
            row["at_the_matched_sizes"] = {names[0]: q[0], names[1]: q[1], "a_minus_b": q[0] - q[1]}
        yr.append(row)
    what = {"breach": f"a {target:.0%} chance of breaking a limit", "loss": f"a {target:.0%} chance of ending the year below minus {loss_pct:g}%",
            "payout": f"an expected payout of {target:.1f}% of the starting balance"}[match_on]
    key = {"breach": f"at_a_matched_{target:.0%}_chance_of_breach", "loss": f"at_a_matched_{target:.0%}_chance_of_ending_below_minus_{loss_pct:g}pct",
           "payout": "at_a_matched_expected_payout"}[match_on]
    return {"a": names[0], "b": names[1], "shared_days": int(n), "from": str(days[0].date()), "to": str(days[-1].date()),
            "method": method, "how": sides[0]["sm"].how + f"; the SAME blocks for both books (a paired test); {haircut:.0%} of each book's "
            "average daily edge removed; each book's overlays re-applied on every future", "paths": paths, "horizon_days": horizon,
            **({"why_this_differs_from_the_main_estimator": "The trade-carried futures open flat and build their positions up (no trade is "
                "carried in from before day one) and keep every trade whole; the main estimator resamples whole book-days, so it starts "
                "fully invested and cuts trades at block edges. Breach chances from the two therefore differ, usually lower here. "
                "book_run, the sizing table and account sizing all use the main estimator (day_blocks): quote that one."}
               if method == "trades" else {}),
            **({"normalised": "each book divided by its average effective scale in history, so neither wins by running larger"} if normalise else {}),
            names[0]: side(sides[0]), names[1]: side(sides[1]),
            "a_minus_b": {"return_pct": diff(sides[0]["final_pct"], sides[1]["final_pct"]),
                          "sharpe": {**diff(sides[0]["sharpe"], sides[1]["sharpe"]), **_hist_p(sides[0]["hist"], sides[1]["hist"])},
                          "worst_day_pct": diff(sides[0]["worst_day_pct"], sides[1]["worst_day_pct"], bigger_is_better=False),
                          "chance_of_breach": {"difference": float(ba.mean() - bb.mean()), "paths_only_a_breached": only_a,
                                               "paths_only_b_breached": only_b, "p_no_difference": float(p_breach)}},
            "matched_on": f"each book resized until it has {what} (overlays re-run at every size tried)",
            key: at,
            "by_year_in_history": yr,
            "leave_one_month_out": {"at": "the matched sizes" if both else "the sizes compared",
                                    **lomo(days, ha, hb, 365.0, names)},
            "the_p_values": {
                "p_a_not_better": "NOT a p-value on an average: the share of paired one-year futures (the same blocks for both books) in "
                                  "which a did not beat b. At the matched sizes it is the paired test of the comparison.",
                "p_sharpe_difference_not_above_zero": "the whole shared history of both books resampled with the same 14-day blocks at full "
                                                      "length, 1000 times: the share in which a's Sharpe was not above b's. It cannot be "
                                                      "passed by running larger: two books that differ only by size give a difference of zero.",
                "p_no_difference": "an exact sign test on the futures in which only one of the two books breached"},
            "reading": "Compare the books at the matched sizes, not at their raw sizes: a book that only earns more by risking more "
                       "is not better. Then read leave_one_month_out: a difference, or a matched size, that one month carries is an "
                       "event, not an edge. The headline returns are of books left running; the chances are of accounts under the rules."}


def report(legs: list[dict], rules: dict, start=None, end=None, with_futures: bool = True, table: bool = True,
           window: str = "common", overlays: dict | None = None, with_placebo: bool = True) -> dict:
    """legs: [{"label", "risk", "mtm", "trades", "index", "incs", "warm", ...}] -> the whole book report as JSON-able numbers."""
    ov = overlays or {}
    c, used, a, vt = run_book(legs, rules, start, end, window, ov)
    pnl = a.pop("_pnl")
    tot = float(np.abs(pnl).sum()) or 1.0
    lo_t, hi_t = c["days"][0], c["days"][-1] + pd.Timedelta(days=1)
    rows, free = [], 0
    for j, x in enumerate(legs):
        d = c["D"][:, j]
        inside = [t for t in x["trades"] if lo_t <= pd.Timestamp(t["et"], unit="s") and pd.Timestamp(t["xt"], unit="s") <= hi_t]
        r = np.array([t["r"] for t in inside], float)
        free += any(t.get("no_stop") for t in inside)
        rows.append({"leg": x["label"], "risk_pct": float(x["risk"]), "trades": int(len(r)),
                     "win_rate": float((r > 0).mean()) if len(r) else 0.0, "total_r": float(d.sum()),
                     "sharpe": pg._sr(d, a["_ppy"]), "max_drawdown_r": pg._dd(d), "pnl": float(pnl[j]),
                     "share_of_profit": float(pnl[j] / tot), **{k: x[k] for k in ("run_id", "audit") if k in x},
                     **({"worst_trade_r": float(r.min()), "no_price_stop": True} if any(t.get("no_stop") for t in inside) and len(r) else {}),
                     **({"trades_in_its_stored_run": len(x["trades"]),
                         "note": "the stored run covers the leg's own history; inspect_trades with this run_id and the book's "
                                 "start and end lists the trades counted here"} if len(inside) != len(x["trades"]) else {})})
    out = {k: v for k, v in a.items() if not k.startswith("_")}
    out["window"] = {"kind": window, "from": out["from"], "to": out["to"]}
    out["legs"] = rows
    out["by_year"] = by_year(c, a)
    out["correlation_between_legs_weekly"] = correlations(c)
    out.update(heat(legs, c["days"][0], c["days"][-1]))
    limited = rules["max_total_drawdown_pct"] > 0 or rules["max_daily_drawdown_pct"] > 0
    if limited and len(c["dC"]) >= 60:
        st = account_starts(used, rules, ov)
        out["rule_compliance"] = {
            "headline": f"{st['starts_that_breach']} of {st['starts']} fresh accounts started on a month-start broke a rule within "
                        f"{st['horizon_days']} days ({st['share_of_starts_that_breach']:.0%}); the worst got {st['worst_low_pct_below_start']:.1f}% below its start.",
            **{k: st[k] for k in ("starts", "share_of_starts_that_breach", "median_days_to_breach", "worst_low_pct_below_start",
                                  "return_pct_5_50_95")},
            **{k: st[k] for k in ("share_of_starts_reaching_the_target_first", "median_days_to_target") if k in st},
            "more": "account_starts gives every start, other restart intervals and horizons, and monthly withdrawal of profit."}
    if with_futures:
        out["resampled_futures"] = futures(used, rules, ov=ov)
    if table:
        out["sizing"] = sizing_table(used, rules, with_futures, ov)
    if ov:
        base = account(c, rules)
        keep = ("annual_return_pct", "sharpe", "max_drawdown_pct", "worst_day_pct")
        out["overlays"] = {"settings": ov, "without_overlays": {k: base[k] for k in keep}}
        if vt is not None:
            out["overlays"]["vol_target"] = (
                {"mode": "resize", "resize_cost_pct_total": used.get("resize_cost_pct_total", 0.0),
                 "model": "open positions are rescaled at each day's open; the round trip is charged on the fraction moved"}
                if vt[1] == "resize" else
                {"mode": "entries", "model": "each trade keeps the scale of the day it was entered; nothing is resized, so nothing extra is paid"})
        scale_ov = {k: v for k, v in ov.items() if k != "daily_loss_guard"}
        if with_placebo and scale_ov:
            a_sc = a if "daily_loss_guard" not in ov else account(used, rules, overlays=scale_ov, raw=c)
            out["overlays"]["placebo_control"] = {"tests": sorted(scale_ov), **placebo(c, a_sc, rules)}
        if with_placebo and "daily_loss_guard" in ov:
            out["overlays"]["guard_control"] = guard_control(used, rules, ov, a, account(used, rules, overlays=scale_ov, raw=c))
    notes = []
    if c["cut"]:
        notes.append("WINDOW CUT: the book runs only on the days EVERY leg has, from " + out["from"] + ". Left out: "
                     + "; ".join(f"{x['leg']} has results from {x['own_first_day']} ({x['days_left_out']:,} days dropped)" for x in c["cut"])
                     + ". Pass window own to run each leg from its own first bar (legs that start later add nothing before they exist).")
    if any(x.get("audit") == "fail" for x in legs):
        notes.append("At least one leg failed the causality audit, so its results, and the book's, cannot be trusted.")
    if free:
        notes.append(f"{free} leg(s) trade WITHOUT a price stop: their risk percent is the size of one volatility unit, not a bound on "
                     "the loss. 'Risk open at once' understates what such a book can lose in a day; read worst_day_pct and worst_trade_r.")
    if out["most_risk_open_at_once_pct"] > 10:
        notes.append(f"At its busiest the book had {out['most_risk_open_at_once_pct']:.1f}% of the account at risk at once, "
                     f"across {out['most_positions_open_at_once']} open positions.")
    notes.append("Performance is of the book left running. Rules are judged on fresh accounts (rule_compliance, resampled_futures); "
                 "the limits block shows the history at the starting size. Drawdown counts open positions, valued at every bar close; the daily limit is checked against the lowest bar "
                 "close of each day. Real intrabar lows are lower still, so leave a margin under any limit.")
    notes.append("Every leg is a backtest, which is the best case. The book is not validated by its legs' gauntlets alone.")
    out["notes"] = notes
    out["units"] = {"sharpe": SHARPE, "risk_pct": "percent of the stake base risked on each trade of the leg",
                    "total_r": "R, inside the window", "pnl": "account currency", "worst_day_pct": "percent of the day's opening balance",
                    "chance_of_breach": ESTIMATOR.format(paths=PATHS, haircut=0.5)}
    out["_curve"] = {"t": [int(d.value // 1_000_000_000) for d in c["days"]], "bal": a["_bal"].round(2).tolist()}
    out["_daily_r"] = {"labels": c["labels"], "columns": [c["D"][:, j].round(5).tolist() for j in range(len(legs))],
                       "book_pct": a["_pct"].round(6).tolist()}
    out["_state"] = {"c": c, "used": used, "a": a, "ov": ov, "vt": vt}
    return out
