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
