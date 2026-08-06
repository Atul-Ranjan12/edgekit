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

from .options import norm_cdf as _norm_cdf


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


# ---- trade-path diagnostics ------------------------------------------------------


def mae_mfe(trades: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """Per-trade Maximum Adverse / Favorable Excursion, in R, scanned from bars.

    For each trade the bars between ``entry_time`` and ``exit_time`` (inclusive) are
    scanned: MAE is the worst the position went *against* entry and MFE the best it
    went *for* it, both divided by ``stop_dist`` so they read in the trade's own R
    units (long: adverse = entry - min(low), favorable = max(high) - entry; short
    mirrored). Excursions are floored at 0 — a trade that never ticked against you
    has MAE 0, not a negative number.

    This is the stop/target design tool: if winners rarely show MAE beyond 0.4R the
    stop is too wide; if MFE routinely reaches 3R but exits book 1R the target is
    too tight. Expects the canonical trade frame (``entry_time``, ``exit_time``,
    ``entry``, ``stop_dist`` and ``direction``/``dir``) and an OHLC frame covering
    the trade span. Returns a DataFrame indexed like ``trades`` with columns
    ``mae_r``/``mfe_r`` (NaN when no bars overlap or ``stop_dist`` is not positive).
    """
    dir_col = "direction" if "direction" in trades.columns else "dir"
    mae = np.full(len(trades), np.nan)
    mfe = np.full(len(trades), np.nan)
    for i, (_, tr) in enumerate(trades.iterrows()):
        seg = bars.loc[tr["entry_time"]:tr["exit_time"]]
        stop = float(tr["stop_dist"])
        if len(seg) == 0 or not stop > 0:
            continue
        entry = float(tr["entry"])
        hi = float(seg["high"].max())
        lo = float(seg["low"].min())
        if int(tr[dir_col]) > 0:
            adverse, favorable = entry - lo, hi - entry
        else:
            adverse, favorable = hi - entry, entry - lo
        mae[i] = max(adverse, 0.0) / stop
        mfe[i] = max(favorable, 0.0) / stop
    return pd.DataFrame({"mae_r": mae, "mfe_r": mfe}, index=trades.index)


def edge_decay(r, dates=None, window: int = 50) -> pd.DataFrame:
    """Rolling mean R with a 95% band — is the edge fading as the world adapts?

    Computes the ``window``-trade rolling mean of R and its normal-approximation
    confidence band (``mean ± 1.96*std/sqrt(window)``). The frame's
    ``attrs["slope_t"]`` carries the t-statistic of regressing raw per-trade R on
    trade sequence number: a decisively negative value (< ~-2) says the edge is
    *drifting* down, not just wiggling — the alpha-decay alarm every published
    anomaly eventually rings. Index is ``dates`` (converted to datetimes) when
    given, else trade number. Columns: ``mean_r``, ``ci_lo``, ``ci_hi``.
    """
    rr = pd.Series(np.asarray(r, float))
    if dates is not None:
        rr.index = pd.DatetimeIndex(pd.to_datetime(pd.Series(dates)))
    mean_r = rr.rolling(window).mean()
    half = 1.96 * rr.rolling(window).std() / np.sqrt(window)
    out = pd.DataFrame({"mean_r": mean_r, "ci_lo": mean_r - half, "ci_hi": mean_r + half})
    y = rr.to_numpy()
    good = np.isfinite(y)
    slope_t = float("nan")
    if good.sum() > 3:
        x = np.arange(len(y), dtype=float)[good]
        yy = y[good]
        xm = np.column_stack([np.ones(len(x)), x])
        beta, *_ = np.linalg.lstsq(xm, yy, rcond=None)
        resid = yy - xm @ beta
        sigma2 = (resid @ resid) / (len(x) - 2)
        se = np.sqrt(sigma2 * np.linalg.inv(xm.T @ xm)[1, 1])
        slope_t = float(beta[1] / se) if se > 0 else float("nan")
    out.attrs["slope_t"] = slope_t
    return out


# ---- distribution-aware performance ----------------------------------------------


def probabilistic_sharpe(r, sr_benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio (Bailey & Lopez de Prado): P(true SR > benchmark).

    A point Sharpe hides its own estimation error — which explodes with short
    samples, negative skew and fat tails. PSR deflates for all three::

        PSR = Phi( (SR_hat - SR*) * sqrt(n-1) / sqrt(1 - g3*SR_hat + (g4-1)/4*SR_hat^2) )

    with ``g3`` = skewness and ``g4`` = (Pearson) kurtosis of the per-period returns
    and ``SR_hat`` their **non-annualised** Sharpe. Reads as a probability in (0,1):
    0.95 means you can be 95% confident the true Sharpe beats ``sr_benchmark`` (in
    the same per-period units). Below ~0.9, the track record does not yet prove the
    edge. Returns NaN for degenerate inputs (n < 3 or zero variance).
    """
    x = np.asarray(r, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    sd = x.std()
    if sd <= 0:
        return float("nan")
    sr = x.mean() / sd
    z = (x - x.mean()) / sd
    g3 = float(np.mean(z ** 3))
    g4 = float(np.mean(z ** 4))
    denom = np.sqrt(max(1.0 - g3 * sr + 0.25 * (g4 - 1.0) * sr ** 2, 1e-12))
    stat = (sr - sr_benchmark) * np.sqrt(n - 1.0) / denom
    return float(_norm_cdf(stat))


def omega(r, threshold: float = 0.0) -> float:
    """Omega ratio: probability-weighted gains above ``threshold`` over losses below.

    ``Omega = sum(max(r - threshold, 0)) / sum(max(threshold - r, 0))`` — the whole
    return distribution in one number, using every moment rather than just the first
    two (a Sharpe blind spot for skewed strategies). At the distribution's mean it
    crosses 1; a demanding threshold pushes it below 1, a deeply negative one sends
    it toward infinity. ``inf`` when nothing falls below the threshold.
    """
    x = np.asarray(r, float)
    x = x[np.isfinite(x)]
    gains = np.maximum(x - threshold, 0.0).sum()
    losses = np.maximum(threshold - x, 0.0).sum()
    return float(gains / losses) if losses > 0 else float("inf")


# ---- portfolio friction / capacity ------------------------------------------------


def turnover(weights: pd.DataFrame) -> float:
    """Mean one-period turnover of a weights frame: average of ``sum_i |Δw_i|``.

    Rows are rebalance dates, columns assets. A value of 0.5 means half the book
    changes hands per period (both sides counted); multiply by your per-unit cost to
    convert an optimizer's paper Sharpe into a net one. The first row has no
    predecessor and is excluded. Returns 0.0 for fewer than two rows.
    """
    if len(weights) < 2:
        return 0.0
    dw = weights.astype(float).diff().abs().sum(axis=1).iloc[1:]
    return float(dw.mean())


def capacity_estimate(edge_daily: float, sigma_daily: float, adv: float, c: float = 1.0) -> float:
    """Strategy capacity: the trade size at which square-root impact eats the edge.

    Square-root impact costs ``c*sigma_daily*sqrt(q/adv)`` (as a fraction of price)
    to trade ``q`` against average daily volume ``adv``. Setting cost = ``edge_daily``
    and solving gives ``q* = adv * (edge_daily / (c*sigma_daily))^2`` — beyond this
    size the strategy pays its own alpha to the market. The quadratic is brutal:
    halve the edge and capacity falls 4x, which is why small edges are retail-only.
    ``edge_daily`` and ``sigma_daily`` share units (fractional per day); ``adv`` and
    the result share units (shares, contracts or dollars). Returns NaN for
    non-positive ``sigma_daily``/``c``; 0 for a non-positive edge.
    """
    if sigma_daily <= 0 or c <= 0:
        return float("nan")
    if edge_daily <= 0:
        return 0.0
    return float(adv * (edge_daily / (c * sigma_daily)) ** 2)
