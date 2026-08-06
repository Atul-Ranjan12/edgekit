"""Regression & factor models — the linear toolkit behind alpha attribution.

The gauntlet's :func:`edgekit.validation.is_it_beta` answers one narrow question
(one benchmark, annualised intercept) with ``np.polyfit``. This module is the honest,
inference-carrying version: OLS with standard errors and t-stats so you can ask *is the
alpha statistically distinguishable from zero?* and *which factors does this book load
on?* — not just point estimates.

The math is plain least squares. For ``y = Xβ + ε``:
  β̂ = (XᵀX)⁻¹Xᵀy,   ε̂ = y − Xβ̂,   σ̂² = ε̂ᵀε̂ / (n−k),
  Var(β̂) = σ̂² (XᵀX)⁻¹,   se = √diag,   t = β̂ / se,   R² = 1 − SSR/SST.

numpy.linalg only — no scipy/statsmodels. t-stats are reported against a large-sample
normal (the SE is what carries the information); with hundreds of return observations the
normal/​t distinction is immaterial and keeps ``import edgekit`` scipy-free.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import rolling_beta  # causal cov/var beta — reused, not re-implemented

__all__ = ["ols", "capm", "factor_exposures", "rolling_beta", "newey_west_se"]


def ols(y, X, add_const: bool = True) -> dict:
    """Ordinary least squares via ``np.linalg.lstsq`` with full inference.

    ``y`` : (n,) response. ``X`` : (n,) or (n, k) design (WITHOUT a constant column —
    set ``add_const=True`` to prepend one, which then lands first in ``beta``).

    Returns ``beta`` (const first if added), ``se`` (√ of σ̂²·diag((XᵀX)⁻¹)), ``tstat``
    (beta/se), ``r2``, ``adj_r2``, ``resid``, ``fitted``, ``n``. SE uses the unbiased
    residual variance σ̂² = SSR/(n−k); degenerate dof (n≤k) yields NaN SEs rather than a
    blow-up.
    """
    y = np.asarray(y, float).ravel()
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    if add_const:
        X = np.column_stack([np.ones(len(X)), X])
    n, k = X.shape

    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ beta
    resid = y - fitted

    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k) if n > k else float("nan")

    dof = n - k
    if dof > 0:
        sigma2 = ss_res / dof
        xtx_inv = np.linalg.pinv(X.T @ X)   # pinv: robust to (near-)collinear designs
        var_beta = sigma2 * np.diag(xtx_inv)
        se = np.sqrt(np.clip(var_beta, 0.0, None))
        with np.errstate(divide="ignore", invalid="ignore"):
            tstat = np.where(se > 0, beta / se, 0.0)
    else:
        se = np.full(k, np.nan)
        tstat = np.full(k, np.nan)

    return {
        "beta": beta,
        "se": se,
        "tstat": tstat,
        "r2": float(r2),
        "adj_r2": float(adj_r2),
        "resid": resid,
        "fitted": fitted,
        "n": int(n),
    }


def capm(asset_returns, market_returns, rf: float = 0.0,
         periods_per_year: float = 252.0) -> dict:
    """CAPM regression: (asset − rf) = α + β·(market − rf) + ε.

    ``beta`` = market exposure; ``alpha`` = the per-period intercept, the return NOT
    explained by riding the market. ``alpha_t`` is the t-stat on α — *is it skill?* A big
    |alpha_t| (≳2) with positive α is the evidence you want; a trend-follower that is
    secretly just long the market shows β≈1 and alpha_t≈0. ``alpha_annual`` scales α by
    ``periods_per_year`` for a readable number. ``rf`` may be scalar or per-period array.
    """
    a = np.asarray(asset_returns, float).ravel()
    m = np.asarray(market_returns, float).ravel()
    rf_arr = np.asarray(rf, float)
    ex_a = a - rf_arr
    ex_m = m - rf_arr
    mask = np.isfinite(ex_a) & np.isfinite(ex_m)
    res = ols(ex_a[mask], ex_m[mask], add_const=True)
    alpha, beta = res["beta"][0], res["beta"][1]
    return {
        "alpha": float(alpha),
        "beta": float(beta),
        "alpha_t": float(res["tstat"][0]),
        "beta_t": float(res["tstat"][1]),
        "r2": res["r2"],
        "alpha_annual": float(alpha * periods_per_year),
    }


def factor_exposures(asset_returns, factors) -> dict:
    """Multivariate OLS of an asset's returns on a DataFrame of factor returns.

    asset = α + Σⱼ βⱼ·factorⱼ + ε. ``betas`` and ``tstats`` are dicts keyed by the factor
    column names (loadings and their significance); ``alpha``/``alpha_t`` are the
    unexplained intercept and its t-stat; ``r2`` is how much of the asset's variance the
    factors span. Rows with any NaN (asset or factor) are dropped so the design is clean.
    """
    f = pd.DataFrame(factors)
    y = pd.Series(np.asarray(asset_returns, float).ravel(), index=f.index)
    both = pd.concat([y.rename("__y__"), f], axis=1).dropna()
    names = list(f.columns)
    res = ols(both["__y__"].to_numpy(), both[names].to_numpy(), add_const=True)
    beta, tstat = res["beta"], res["tstat"]
    return {
        "betas": {name: float(beta[i + 1]) for i, name in enumerate(names)},
        "tstats": {name: float(tstat[i + 1]) for i, name in enumerate(names)},
        "alpha": float(beta[0]),
        "alpha_t": float(tstat[0]),
        "r2": res["r2"],
    }


def newey_west_se(X, resid, lags: int) -> np.ndarray:
    """Newey-West HAC standard errors — robust to autocorrelation & heteroskedasticity.

    Return series are serially correlated (vol clustering, overlapping holds), which makes
    plain OLS SEs too small and t-stats too optimistic. NW replaces σ̂²(XᵀX)⁻¹ with the
    sandwich (XᵀX)⁻¹ Ŝ (XᵀX)⁻¹, where Ŝ = Σ₀ + Σ_{l=1..L} w_l (Σ_l + Σ_lᵀ), Σ_l is the
    lag-l cross-moment of the score xᵢε̂ᵢ, and w_l = 1 − l/(L+1) is the Bartlett kernel
    (guarantees a positive-definite Ŝ). ``lags=0`` reduces to White's heteroskedastic SE.
    Returns the SE per coefficient, aligned to the columns of ``X`` as passed.
    """
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    e = np.asarray(resid, float).ravel()
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    u = X * e[:, None]                      # score contributions xᵢ·ε̂ᵢ  (n, k)
    S = u.T @ u                             # lag-0 term Σ₀
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)        # Bartlett weight
        gamma = u[lag:].T @ u[:-lag]        # lag-l cross-moment Σ_l
        S += w * (gamma + gamma.T)
    cov = xtx_inv @ S @ xtx_inv
    return np.sqrt(np.clip(np.diag(cov), 0.0, None))


# --- cross-sectional asset pricing & event-time inference -----------------------


def newey_west(x, lags: int | None = None) -> float:
    """Newey-West (HAC) standard error of the MEAN of a series.

    The scalar companion to :func:`newey_west_se`: ``mean(x)`` is the OLS coefficient
    of a constant-only regression, so its HAC variance is the long-run variance of
    ``x`` divided by ``n``::

        se² = (γ₀ + 2·Σ_{l=1..L} w_l·γ_l) / n,   w_l = 1 − l/(L+1)  (Bartlett)

    with γ_l the lag-l autocovariance. Positive autocorrelation (vol clustering,
    overlapping windows, persistent factor premia) inflates the long-run variance, so
    the NW se is LARGER than the iid ``std/√n`` and the honest t-stat smaller — using
    the iid formula on an AR(1) series overstates significance by
    ``√((1+φ)/(1−φ))``. ``lags`` defaults to the Newey-West plug-in
    ``floor(4·(n/100)^{2/9})``. Returns the se as a float (NaN for n < 2).
    """
    r = np.asarray(x, float).ravel()
    r = r[np.isfinite(r)]
    n = r.size
    if n < 2:
        return float("nan")
    if lags is None:
        lags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    lags = int(min(max(lags, 0), n - 1))
    xc = r - r.mean()
    lrv = float(xc @ xc) / n                        # γ₀
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        lrv += 2.0 * w * float(xc[lag:] @ xc[:-lag]) / n
    return float(np.sqrt(max(lrv, 0.0) / n))


def fama_macbeth(returns: pd.DataFrame, characteristics: dict[str, pd.DataFrame]) -> dict:
    """Fama-MacBeth (1973) two-pass regression: is a characteristic PRICED?

    Pass 1, each period ``t``: cross-sectional OLS of that period's returns on that
    period's characteristics (plus a constant) across the N assets — a per-period
    premium ``γ_t`` per characteristic ("what did one unit of the characteristic pay
    THIS period?"). Pass 2: the premium estimate is the time-series mean of the
    ``γ_t`` and its t-stat comes from their time-series variability — which
    automatically absorbs cross-sectional correlation (the great trap of pooled
    panel OLS). We report ``t_nw``: the mean over its :func:`newey_west` se, so
    persistent premia don't overstate their own significance either.

    ``returns``         : T×N DataFrame (rows = periods, columns = assets).
    ``characteristics`` : dict name -> T×N DataFrame, aligned to ``returns`` and
                          ALREADY LAGGED by the caller — the characteristic must be
                          known before the return it is asked to explain. This
                          function will happily price look-ahead if you feed it.

    Periods with fewer non-NaN assets than coefficients (+1) are skipped. Returns
    ``{"premia": Series, "t_nw": Series, "by_period": DataFrame}`` — all indexed /
    columned by ``["const"] + characteristic names``; ``by_period`` holds the γ_t.
    """
    names = list(characteristics)
    chars = {name: pd.DataFrame(c).reindex(index=returns.index, columns=returns.columns)
             for name, c in characteristics.items()}
    rows, kept = [], []
    for t in returns.index:
        panel = pd.concat(
            [returns.loc[t].rename("__r__")] + [chars[name].loc[t].rename(name) for name in names],
            axis=1,
        ).dropna()
        if len(panel) <= len(names) + 1:                 # not enough cross-section
            continue
        res = ols(panel["__r__"].to_numpy(), panel[names].to_numpy(), add_const=True)
        rows.append(res["beta"])
        kept.append(t)
    if not rows:
        raise ValueError("no period had enough non-NaN assets for a cross-sectional regression")
    by_period = pd.DataFrame(rows, index=pd.Index(kept, name=returns.index.name),
                             columns=["const"] + names)
    premia = by_period.mean()
    se = by_period.apply(newey_west)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_nw = premia / se.replace(0.0, np.nan)
    return {"premia": premia, "t_nw": t_nw, "by_period": by_period}


def event_study(returns: pd.Series, events: list, window: tuple[int, int] = (-5, 10),
                estimation: int = 60) -> dict:
    """Event study in event time: does the event MOVE the return, beyond its baseline?

    For each event, expected return is the mean over the ``estimation`` bars ending
    just before the event window opens (a clean pre-period — the window itself never
    contaminates its own benchmark). Abnormal return AR = actual − expected, stacked
    per relative day across events:

      - ``aar``  : Average Abnormal Return per relative day (index = window offsets).
      - ``car``  : Cumulative AAR — the running sum; a real event shows a jump at 0,
                   a drift *before* 0 smells of leakage or anticipation.
      - ``t_car``: cross-sectional t-stat of the per-event total CAR
                   (mean/​(std/√n) across events) — treats each event as one
                   observation, so overlapping windows are the caller's problem.

    ``events`` : index labels of ``returns`` (positional ints accepted as fallback).
    Events without a full estimation + event window inside the series are dropped;
    ``n_events`` reports how many survived. Raises ``ValueError`` if none do.
    """
    r = returns.astype(float)
    w0, w1 = int(window[0]), int(window[1])
    if w1 < w0:
        raise ValueError(f"window must be (lo, hi) with hi >= lo, got {window}")
    rel = np.arange(w0, w1 + 1)
    stacked = []
    for ev in events:
        if ev in r.index:
            pos = int(r.index.get_loc(ev))
        else:
            pos = int(ev)                                # positional fallback
        est_start = pos + w0 - estimation
        if est_start < 0 or pos + w1 >= len(r) or pos + w0 < 0:
            continue                                     # window falls off the series
        expected = float(r.iloc[est_start:pos + w0].mean())
        stacked.append(r.iloc[pos + w0:pos + w1 + 1].to_numpy() - expected)
    if not stacked:
        raise ValueError("no event had a full estimation + event window inside the series")
    ar = np.vstack(stacked)                              # (n_events, window length)
    aar = pd.Series(ar.mean(axis=0), index=rel, name="aar")
    car = aar.cumsum().rename("car")
    car_per_event = ar.sum(axis=1)
    n_ev = ar.shape[0]
    sd = car_per_event.std(ddof=1) if n_ev > 1 else 0.0
    t_car = float(car_per_event.mean() / (sd / np.sqrt(n_ev))) if sd > 0 else float("nan")
    return {"aar": aar, "car": car, "t_car": t_car, "n_events": int(n_ev)}


__all__ += ["newey_west", "fama_macbeth", "event_study"]
