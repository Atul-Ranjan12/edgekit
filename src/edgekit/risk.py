"""Tail-risk metrics — Value-at-Risk, Expected Shortfall (CVaR), and drawdown shape.

Sharpe/Sortino/MAR (in :mod:`edgekit.metrics`) grade the body of the return
distribution; they *systematically flatter* trend-following, which pays for many
small losses with a few fat right-tail wins and carries an ugly left tail. This
module prices that left tail directly.

Sign convention (non-negotiable): **VaR and CVaR are returned as POSITIVE loss
numbers**. A 5% VaR of ``0.03`` means "on the worst 5% of periods you lose *at
least* 3%". CVaR (=Expected Shortfall) is the average loss *inside* that tail, so
``cvar >= var`` always for the same data and alpha.

Three VaR estimators, increasingly tail-aware:
  - ``historical``     — empirical alpha-quantile; makes no distributional assumption.
  - ``gaussian``       — mu + z*sigma; cheap but blind to skew/fat tails (understates
                         crash risk for negatively-skewed series).
  - ``cornish_fisher`` — Gaussian quantile bent by realised skewness and excess
                         kurtosis via the Cornish-Fisher expansion; recovers the fat,
                         asymmetric tail a plain Gaussian misses.

numpy + pandas only. The Gaussian methods need the normal inverse-CDF; rather than
pull in scipy we use Acklam's rational approximation (``_norm_ppf``, |err| < 1e-9).
"""
from __future__ import annotations

import numpy as np

SQRT_2PI = np.sqrt(2.0 * np.pi)


# --- normal inverse-CDF (Acklam), no scipy -------------------------------------


def _norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF via Acklam's rational approximation.

    Returns z such that Phi(z) = p, for p in (0,1). Relative error < 1.15e-9 over
    the whole open interval. This is the ``scipy.stats.norm.ppf`` we refuse to import.
    """
    if not (0.0 < p < 1.0):
        if p <= 0.0:
            return -np.inf
        if p >= 1.0:
            return np.inf
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    p_low, p_high = 0.02425, 1.0 - 0.02425
    if p < p_low:                                       # lower tail
        q = np.sqrt(-2.0 * np.log(p))
        z = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    elif p <= p_high:                                   # central region
        q = p - 0.5
        r = q * q
        z = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    else:                                               # upper tail
        q = np.sqrt(-2.0 * np.log(1.0 - p))
        z = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    return float(z)


def _clean(returns) -> np.ndarray:
    r = np.asarray(returns, float)
    return r[np.isfinite(r)]


# --- Value-at-Risk -------------------------------------------------------------


def value_at_risk(returns, alpha: float = 0.05, method: str = "historical") -> float:
    """VaR at confidence ``1-alpha``, as a POSITIVE loss fraction.

    ``historical``     : ``-quantile(returns, alpha)`` — empirical alpha-quantile loss.
    ``gaussian``       : ``-(mu + z*sigma)`` with ``z = Phi^-1(alpha) < 0``.
    ``cornish_fisher`` : Gaussian with ``z`` replaced by the Cornish-Fisher quantile
                         ``z_cf = z + (z^2-1)/6 * S + (z^3-3z)/24 * K - (2z^3-5z)/36 * S^2``
                         (S = skewness, K = excess kurtosis), so a fat, skewed left
                         tail widens the VaR beyond the Gaussian estimate.
    """
    r = _clean(returns)
    if r.size == 0:
        return 0.0
    if method == "historical":
        return float(-np.quantile(r, alpha))
    mu, sigma = float(r.mean()), float(r.std())
    z = _norm_ppf(alpha)
    if method == "gaussian":
        return float(-(mu + z * sigma))
    if method == "cornish_fisher":
        s = _skew(r)
        k = _excess_kurtosis(r)
        z_cf = (z
                + (z * z - 1.0) / 6.0 * s
                + (z ** 3 - 3.0 * z) / 24.0 * k
                - (2.0 * z ** 3 - 5.0 * z) / 36.0 * s * s)
        return float(-(mu + z_cf * sigma))
    raise ValueError(f"unknown method {method!r}: use historical|gaussian|cornish_fisher")


def _skew(r: np.ndarray) -> float:
    sigma = r.std()
    return float(((r - r.mean()) ** 3).mean() / sigma ** 3) if sigma > 0 else 0.0


def _excess_kurtosis(r: np.ndarray) -> float:
    sigma = r.std()
    return float(((r - r.mean()) ** 4).mean() / sigma ** 4 - 3.0) if sigma > 0 else 0.0


# --- Expected Shortfall / CVaR -------------------------------------------------


def expected_shortfall(returns, alpha: float = 0.05, method: str = "historical") -> float:
    """CVaR: the mean loss *conditional on* being in the worst-``alpha`` tail, as a
    POSITIVE loss fraction. Always ``>= value_at_risk`` for the same alpha/data.

    ``historical`` : mean of the returns at or below the empirical alpha-quantile, negated.
    ``gaussian``   : closed form ``sigma*phi(z)/alpha - mu`` with ``z = Phi^-1(alpha)``,
                     ``phi`` the standard-normal pdf.
    """
    r = _clean(returns)
    if r.size == 0:
        return 0.0
    if method == "historical":
        q = np.quantile(r, alpha)
        tail = r[r <= q]
        if tail.size == 0:                              # alpha finer than the sample
            tail = np.array([q])
        return float(-tail.mean())
    if method == "gaussian":
        mu, sigma = float(r.mean()), float(r.std())
        z = _norm_ppf(alpha)
        phi = np.exp(-0.5 * z * z) / SQRT_2PI
        return float(sigma * phi / alpha - mu)
    raise ValueError(f"unknown method {method!r}: use historical|gaussian")


# alias — the two names are the same quantity
cvar = expected_shortfall


def var_cvar(returns, alpha: float = 0.05, method: str = "historical") -> dict:
    """Both tail numbers in one pass: ``{"var", "cvar"}`` (positive losses).

    ``cvar`` uses ``gaussian`` when ``method`` is a Gaussian-family estimator
    (``gaussian``/``cornish_fisher``), else ``historical`` — so the pair stays
    internally consistent and ``cvar >= var``.
    """
    var = value_at_risk(returns, alpha, method)
    es_method = "gaussian" if method in ("gaussian", "cornish_fisher") else "historical"
    return {"var": var, "cvar": expected_shortfall(returns, alpha, es_method)}


# --- Drawdown shape ------------------------------------------------------------


def drawdown_series(equity) -> np.ndarray:
    """Running drawdown as a POSITIVE fraction of the prior peak, ``(peak-eq)/peak``.

    One value per point (0 at every new high), for underwater plots. Its max equals
    ``metrics.max_drawdown_pct(equity)``.
    """
    eq = np.asarray(equity, float)
    if eq.size == 0:
        return np.array([], float)
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / np.where(peak == 0, np.nan, peak)
    return np.nan_to_num(dd, nan=0.0)


def ulcer_index(equity) -> float:
    """Ulcer Index — RMS of the drawdown series, ``sqrt(mean(dd^2))``.

    Penalises drawdowns quadratically (deep *and* long hurts more than a single
    scalar max-DD conveys). Always ``>= 0``; 0 iff the curve never gives back a peak.
    """
    dd = drawdown_series(equity)
    return float(np.sqrt((dd ** 2).mean())) if dd.size else 0.0


def tail_ratio(returns, q: float = 0.05) -> float:
    """Gain-to-pain in the tails: ``|upper (1-q) quantile| / |lower q quantile|``.

    With ``q=0.05`` this is |95th pctile| / |5th pctile|. >1 means the winning tail
    is fatter than the losing tail (favourable convexity); <1 flags crash-prone
    payoffs. Returns ``inf`` if the loss tail is exactly zero.
    """
    r = _clean(returns)
    if r.size == 0:
        return 0.0
    hi = abs(np.quantile(r, 1.0 - q))
    lo = abs(np.quantile(r, q))
    return float(hi / lo) if lo > 0 else float("inf")
