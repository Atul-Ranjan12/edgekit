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


# --- Extreme value theory: peaks-over-threshold --------------------------------


def gpd_fit(losses, q: float = 0.95) -> dict:
    """Fit a Generalized Pareto Distribution to threshold exceedances (POT).

    The Pickands-Balkema-de Haan theorem says excesses over a high threshold ``u``
    converge to a GPD ``G(y) = 1 - (1 + xi*y/beta)^(-1/xi)`` regardless of the parent
    distribution — the tail has a universal shape, and ``xi`` is its fatness: ``xi>0``
    is a power-law (Pareto) tail with tail index ``1/xi``, ``xi=0`` exponential,
    ``xi<0`` a finite endpoint. A Pareto(alpha) parent therefore yields ``xi = 1/alpha``.

    Estimation is by probability-weighted moments (Hosking-Wallis 1987), closed form —
    no likelihood iteration, no scipy. With exceedances ``y`` and the PWMs
    ``a0 = E[Y]``, ``a1 = E[Y*(1-F(Y))]`` (estimated from the order statistics with
    unbiased plotting positions)::

        xi   = 2 - a0 / (a0 - 2*a1)
        beta = 2 * a0 * a1 / (a0 - 2*a1)

    PWM is well-behaved for ``xi < 1/2`` — i.e. any tail with finite variance, which
    covers every market you can hold without a death wish.

    ``losses`` : POSITIVE loss numbers (use ``-returns`` for a return series).
    ``q``      : threshold quantile of the losses; exceedances are ``losses > quantile(q)``.

    Returns ``{"xi", "beta", "threshold", "n_exceed"}``. Raises ``ValueError`` when
    fewer than 5 exceedances survive (the tail cannot be fit on a handful of points).
    """
    x = _clean(losses)
    u = float(np.quantile(x, q)) if x.size else 0.0
    y = np.sort(x[x > u] - u)                           # excesses, ascending
    n = y.size
    if n < 5:
        raise ValueError(f"only {n} exceedances above the {q:.0%} threshold; need >= 5")
    a0 = float(y.mean())
    w = (n - 1.0 - np.arange(n)) / (n - 1.0)            # unbiased weights for E[Y*(1-F)]
    a1 = float((y * w).mean())
    denom = a0 - 2.0 * a1
    if abs(denom) < 1e-300:
        raise ValueError("degenerate exceedances: PWM denominator is zero")
    xi = 2.0 - a0 / denom
    beta = 2.0 * a0 * a1 / denom
    if beta <= 0:
        raise ValueError(f"PWM produced non-positive scale beta={beta:.3g}; raise q or check data")
    return {"xi": float(xi), "beta": float(beta), "threshold": u, "n_exceed": int(n)}


def evt_var_es(returns, alpha: float = 0.01, q: float = 0.95) -> tuple[float, float]:
    """EVT (POT) Value-at-Risk and Expected Shortfall at confidence ``1-alpha``.

    Where :func:`value_at_risk` interpolates *inside* the sample, EVT extrapolates
    *beyond* it: fit a GPD to the losses above the ``q``-quantile threshold
    (:func:`gpd_fit`), then read the far quantile off the fitted tail. With ``n``
    observations, ``n_u`` exceedances over threshold ``u``, and tail fraction
    ``p_u = n_u/n``::

        VaR = u + (beta/xi) * ((p_u/alpha)^xi - 1)          (xi -> 0: u + beta*ln(p_u/alpha))
        ES  = (VaR + beta - xi*u) / (1 - xi)                (infinite when xi >= 1)

    On fat-tailed data the EVT VaR sits *above* the Gaussian VaR at deep alphas —
    the Gaussian tail decays too fast and understates rare losses; the GPD tail
    keeps the power law. Both numbers are POSITIVE loss fractions and ``es > var``
    always (for ``xi < 1``).

    ``returns`` : plain returns (losses are ``-returns`` internally).
    ``alpha``   : tail probability of the reported quantile; must be smaller than the
                  tail fraction ``1-q`` or you are interpolating, not extrapolating.
    ``q``       : GPD threshold quantile passed through to :func:`gpd_fit`.
    """
    losses = -_clean(returns)
    n = losses.size
    if n == 0:
        return 0.0, 0.0
    fit = gpd_fit(losses, q)
    xi, beta, u = fit["xi"], fit["beta"], fit["threshold"]
    p_u = fit["n_exceed"] / n
    if alpha >= p_u:
        raise ValueError(f"alpha={alpha} is not beyond the threshold tail (p_u={p_u:.3f}); lower alpha or q")
    ratio = p_u / alpha
    if abs(xi) < 1e-6:                                  # exponential-tail limit
        var = u + beta * np.log(ratio)
        es = var + beta
    else:
        var = u + beta / xi * (ratio ** xi - 1.0)
        es = (var + beta - xi * u) / (1.0 - xi) if xi < 1.0 else float("inf")
    return float(var), float(es)


def hill(losses, k: int | None = None) -> float:
    """Hill estimator of the tail index ``alpha`` (a Pareto tail decays as ``x^-alpha``).

    Uses the top ``k`` order statistics of the POSITIVE losses: with descending order
    stats ``x_(1) >= ... >= x_(k+1)``::

        1/alpha_hat = mean_{i<=k} ln(x_(i) / x_(k+1))

    — the MLE of the Pareto exponent above the random threshold ``x_(k+1)``. Small
    ``alpha`` means a fat tail (moments of order ``>= alpha`` are infinite; alpha=3
    already kills the kurtosis). The classic bias/variance dial is ``k``: too small is
    noisy, too large drags in the non-tail body. Default ``k = floor(sqrt(n))`` — the
    standard pragmatic middle; for serious work sweep ``k`` and look for the Hill-plot
    plateau. Reciprocal of the GPD shape: for a true Pareto, ``alpha = 1/xi``.
    """
    x = _clean(losses)
    x = np.sort(x[x > 0])[::-1]                         # descending, positive only
    n = x.size
    if n < 3:
        raise ValueError(f"need at least 3 positive losses, got {n}")
    if k is None:
        k = int(np.sqrt(n))
    k = int(min(max(k, 2), n - 1))
    inv_alpha = float(np.mean(np.log(x[:k] / x[k])))
    if inv_alpha <= 0:
        return float("inf")                             # ties at the top: no measurable tail
    return float(1.0 / inv_alpha)
