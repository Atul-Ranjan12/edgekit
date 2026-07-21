"""Performance metrics — one honest home for the ``stats``/``mets``/``st``/``tstats``
builder that appeared ~47 times across the research scripts, each subtly different.

Two entry points:
  - :func:`trade_stats`  — from an array of per-trade R-multiples (+ optional dates/holds)
  - :func:`equity_stats` — from a daily P&L / return series (CAGR, Sharpe, Sortino, MAR)

Metrics that were re-derived inline everywhere (``profit_factor``, ``max_drawdown``,
``sharpe``) are exposed standalone too. Sortino and MAR — which had *no* shared
definition in the repo — are added here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def profit_factor(r) -> float:
    r = np.asarray(r, float)
    gross_win = r[r > 0].sum()
    gross_loss = -r[r < 0].sum()
    return float(gross_win / gross_loss) if gross_loss > 0 else float("inf")


def max_drawdown(equity) -> float:
    """Max peak-to-trough drawdown of an equity curve, as a positive number in the
    curve's own units. Pass a cumulative-sum curve for R, or dollars for dollars."""
    eq = np.asarray(equity, float)
    peak = np.maximum.accumulate(eq)
    return float((peak - eq).max())


def max_drawdown_pct(equity) -> float:
    eq = np.asarray(equity, float)
    peak = np.maximum.accumulate(eq)
    return float(((peak - eq) / np.where(peak == 0, np.nan, peak)).max())


def sharpe(returns, periods_per_year: float = 252.0) -> float:
    """Annualised Sharpe of a per-period return series. NB: understates
    trend-following (skewed, autocorrelated) — always report PF/MAR alongside."""
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 and len(r) > 2 else 0.0


def sortino(returns, periods_per_year: float = 252.0) -> float:
    """Annualised Sortino — Sharpe using downside deviation only."""
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    downside = r[r < 0]
    dd = np.sqrt((downside ** 2).mean()) if len(downside) else 0.0
    return float(r.mean() / dd * np.sqrt(periods_per_year)) if dd > 0 else 0.0


def _streaks(wins) -> tuple[int, int]:
    longest_w = longest_l = cur = 0
    prev = None
    for w in wins:
        cur = cur + 1 if w == prev else 1
        prev = w
        if w:
            longest_w = max(longest_w, cur)
        else:
            longest_l = max(longest_l, cur)
    return longest_w, longest_l


def trade_stats(r, dates=None, hold=None) -> dict:
    """The universal per-trade summary in R-space.

    ``r``     : per-trade net R-multiples (array-like)
    ``dates`` : optional exit dates — enables annualised R, max DD, Sharpe, frequency
    ``hold``  : optional holding period per trade (bars or days) — enables avg hold
    """
    r = np.asarray(r, float)
    n = len(r)
    if n == 0:
        return {"n": 0, "total_r": 0.0, "ev_r": 0.0, "win_rate": 0.0, "pf": 0.0}
    w = r > 0
    out = {
        "n": int(n),
        "total_r": float(r.sum()),
        "ev_r": float(r.mean()),
        "win_rate": float(w.mean()),
        "pf": profit_factor(r),
        "avg_win": float(r[w].mean()) if w.any() else 0.0,
        "avg_loss": float(r[~w].mean()) if (~w).any() else 0.0,
        "best": float(r.max()),
        "worst": float(r.min()),
        "win_streak": _streaks(w)[0],
        "loss_streak": _streaks(w)[1],
    }
    if dates is not None:
        d = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
        yrs = max((d.max() - d.min()).days / 365.25, 1e-9)
        daily = pd.Series(r, index=pd.DatetimeIndex(d)).groupby(lambda t: t.normalize()).sum()
        eq = daily.cumsum()
        mdd = max_drawdown(eq.to_numpy()) if len(eq) else 0.0
        ann_r = r.sum() / yrs
        out.update({
            "years": float(yrs),
            "ann_r": float(ann_r),
            "max_dd_r": float(mdd),
            "mar": float(ann_r / mdd) if mdd > 0 else 0.0,
            "sharpe": sharpe(daily.to_numpy(), periods_per_year=365.0),
            "worst_day_r": float(daily.min()) if len(daily) else 0.0,
            "trades_per_year": float(n / yrs),
        })
    if hold is not None:
        h = np.asarray(hold, float)
        out["avg_hold"] = float(np.nanmean(h))
        out["median_hold"] = float(np.nanmedian(h))
    return out


def equity_stats(daily_pnl, account: float | None = None,
                 periods_per_year: float = 252.0) -> dict:
    """Summary of a daily P&L (or return) series.

    If ``account`` is given, ``daily_pnl`` is treated as dollars and returns are
    normalised by it; otherwise ``daily_pnl`` is treated as fractional returns.
    """
    s = pd.Series(daily_pnl).astype(float)
    ret = s / account if account else s
    eq = (1 + ret).cumprod()
    total = float(eq.iloc[-1] - 1) if len(eq) else 0.0
    yrs = max(len(ret) / periods_per_year, 1e-9)
    cagr = float(eq.iloc[-1] ** (1 / yrs) - 1) if len(eq) and eq.iloc[-1] > 0 else -1.0
    mdd = max_drawdown_pct(eq.to_numpy()) if len(eq) else 0.0
    return {
        "total_return": total,
        "cagr": cagr,
        "sharpe": sharpe(ret.to_numpy(), periods_per_year),
        "sortino": sortino(ret.to_numpy(), periods_per_year),
        "max_dd_pct": float(mdd),
        "mar": float(cagr / mdd) if mdd > 0 else 0.0,
        "worst_day": float(ret.min()) if len(ret) else 0.0,
        "best_day": float(ret.max()) if len(ret) else 0.0,
    }


def dd_matched_size(daily_r, dd_budget: float, account: float,
                    daily_cap: float | None = None) -> dict:
    """Dollar-per-R scalar that sizes an R-stream to a drawdown budget.

    Sizes so the historical max drawdown = ``dd_budget`` of ``account`` (e.g. 0.095
    for a 10% prop limit with buffer). If ``daily_cap`` is given (e.g. 0.045 for a
    5% daily limit), the binding of the two constraints wins — the dual-constraint
    dual-constraint sizing. Returns the scalar, binding constraint, and the
    resulting annualised return.
    """
    r = pd.Series(np.asarray(daily_r, float))
    eq = r.cumsum()
    mdd = max_drawdown(eq.to_numpy())
    dollar_dd = dd_budget * account / mdd if mdd > 0 else float("inf")
    binding = "max-dd"
    dollar = dollar_dd
    if daily_cap is not None:
        worst_day = -r.min()
        dollar_day = daily_cap * account / worst_day if worst_day > 0 else float("inf")
        if dollar_day < dollar_dd:
            dollar, binding = dollar_day, "daily"
    return {"dollar_per_r": float(dollar), "binding": binding, "max_dd_r": float(mdd)}
