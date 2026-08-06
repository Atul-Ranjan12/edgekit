"""Time-series analysis + causal feature engineering for OHLC data.

Two jobs, one home. First, a small battery of **stationarity / persistence**
diagnostics — the questions that decide *what kind of edge* a series can carry:
is it trending (trade breakouts), mean-reverting (trade the band), or a random
walk (don't bother)? ACF/PACF, variance-ratio, Hurst and an Augmented
Dickey-Fuller stat each answer that from a different angle; :func:`stationarity_report`
fuses them into a one-word verdict. All implemented from scratch in numpy — no
scipy/statsmodels — so ``import edgekit`` stays numpy+pandas only.

Second, :func:`make_features` turns a bar frame into a **causal** feature matrix
for ML/meta-labelling: every column is shifted one bar so row ``i`` only ever
sees information through bar ``i-1`` (the lesson that cost the project a "+34%"
mirage). Indicator maths is reused from :mod:`edgekit.indicators`, not re-derived.

Where p-values are quoted (Ljung-Box) they are left to the caller: with no scipy
we return the statistic and its degrees of freedom, and note which distribution
to look it up against.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import atr as _atr
from .indicators import half_life as _half_life
from .indicators import rsi as _rsi
from .indicators import zscore as _zscore

# ---- returns & volatility ------------------------------------------------------


def returns(prices, log: bool = False) -> np.ndarray:
    """Bar-to-bar returns; ``out[0]`` is NaN (no prior price to divide by).

    ``log=False`` gives simple returns ``p_t/p_{t-1} - 1`` (what a P&L compounds);
    ``log=True`` gives ``ln(p_t/p_{t-1})`` (additive across time, symmetric, the
    right input for vol/stat work). Returns a numpy array aligned to ``prices``.
    """
    p = np.asarray(prices, float)
    out = np.full_like(p, np.nan)
    if len(p) < 2:
        return out
    if log:
        out[1:] = np.log(p[1:] / p[:-1])
    else:
        out[1:] = p[1:] / p[:-1] - 1.0
    return out


def log_returns(prices) -> np.ndarray:
    """Log returns ``ln(p_t/p_{t-1})``; ``[0]`` is NaN. Additive, so summing them
    recovers the total log-growth — the reason stat work prefers them to simple."""
    return returns(prices, log=True)


def rolling_volatility(rets, window: int = 20, periods_per_year: float | None = None) -> np.ndarray:
    """Trailing standard deviation of returns over ``window`` bars (causal).

    Left in per-bar units unless ``periods_per_year`` is supplied, in which case it
    is annualised by ``*sqrt(periods_per_year)`` (the sqrt-of-time rule — variance
    scales linearly with horizon, so vol scales with its square root)."""
    vol = pd.Series(np.asarray(rets, float)).rolling(window).std().to_numpy()
    if periods_per_year:
        vol = vol * np.sqrt(periods_per_year)
    return vol


def ewma_volatility(rets, lam: float = 0.94) -> np.ndarray:
    """RiskMetrics exponentially-weighted vol: ``sigma^2_t = lam*sigma^2_{t-1} +
    (1-lam)*r^2_t``, then ``sqrt``.

    Unlike a flat rolling window it weights recent shocks more heavily, so it
    reacts to a volatility regime change without a hard lookback cliff. ``lam=0.94``
    is RiskMetrics' daily default (≈ a 33-bar effective memory)."""
    r = np.asarray(rets, float)
    r2 = np.nan_to_num(r, nan=0.0) ** 2
    var = pd.Series(r2).ewm(alpha=1.0 - lam, adjust=False).mean().to_numpy()
    return np.sqrt(var)


def realized_vol(rets, window: int = 20) -> np.ndarray:
    """Realized volatility: ``sqrt`` of the rolling *sum* of squared returns.

    The high-frequency-finance estimator of total variation over the window (not a
    per-bar average) — larger than :func:`rolling_volatility` by ~``sqrt(window)``,
    it measures how much the series actually moved, not its typical bar."""
    r2 = pd.Series(np.asarray(rets, float) ** 2)
    return np.sqrt(r2.rolling(window).sum()).to_numpy()


# ---- autocorrelation / persistence ---------------------------------------------


def acf(x, nlags: int = 40) -> np.ndarray:
    """Autocorrelation function for lags ``0..nlags`` (biased/normalised estimator).

    ``acf[k]`` = correlation of the series with itself ``k`` bars back; ``acf[0]==1``
    by construction. Slow decay = persistence/trend; a fast drop then noise = short
    memory; a sharp negative at lag 1 = mean reversion. NaNs are dropped first."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    x = x - x.mean()
    denom = np.dot(x, x)
    out = np.ones(nlags + 1)
    if denom <= 0:
        return out
    for k in range(1, nlags + 1):
        out[k] = np.dot(x[k:], x[: n - k]) / denom
    return out


def pacf(x, nlags: int = 40) -> np.ndarray:
    """Partial autocorrelation for lags ``0..nlags`` via Durbin-Levinson recursion.

    ``pacf[k]`` is the correlation at lag ``k`` *after removing* the linear effect of
    all shorter lags — so it isolates each lag's own contribution. A single spike at
    lag 1 that then dies is the signature of an AR(1); it is how you pick the order
    of an autoregressive fit. ``pacf[0]==1``."""
    r = acf(x, nlags)
    pac = np.zeros(nlags + 1)
    pac[0] = 1.0
    if nlags == 0:
        return pac
    phi = np.zeros((nlags + 1, nlags + 1))
    phi[1, 1] = r[1]
    pac[1] = r[1]
    for k in range(2, nlags + 1):
        num = r[k] - sum(phi[k - 1, j] * r[k - j] for j in range(1, k))
        den = 1.0 - sum(phi[k - 1, j] * r[j] for j in range(1, k))
        pkk = num / den if den != 0 else 0.0
        phi[k, k] = pkk
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - pkk * phi[k - 1, k - j]
        pac[k] = pkk
    return pac


def autocorr(x, lag: int = 1) -> float:
    """Single-lag autocorrelation ``corr(x_t, x_{t-lag})`` — the ``acf`` value at
    ``lag``. Positive => momentum/persistence; negative => reversion."""
    return float(acf(x, lag)[lag])


def ljung_box(x, lags: int = 10) -> dict:
    """Ljung-Box portmanteau test for joint autocorrelation up to ``lags``.

    ``Q = n(n+2) * sum_{k=1}^{lags} rho_k^2/(n-k)``. It answers "is there *any*
    linear structure, or is this white noise?" — the standard residual check on a
    model or a de-meaned return stream. Returns ``{"stat": Q, "dof": lags}``; with
    no scipy the caller compares ``Q`` to a **chi-squared with ``dof`` degrees of
    freedom** (5% crit ≈ 18.3 at dof=10) — ``Q`` above the critical value rejects
    white noise."""
    xx = np.asarray(x, float)
    xx = xx[np.isfinite(xx)]
    n = len(xx)
    r = acf(xx, lags)
    q = n * (n + 2) * sum((r[k] ** 2) / (n - k) for k in range(1, lags + 1))
    return {"stat": float(q), "dof": int(lags)}


def variance_ratio(prices, k: int = 2) -> float:
    """Lo-MacKinlay variance ratio on log prices (overlapping estimator).

    ``VR(k) = Var(k-bar return) / (k * Var(1-bar return))``. Under a random walk the
    ratio is 1 (variance grows linearly with horizon). ``VR>1`` means multi-bar moves
    are *larger* than iid would predict => positive autocorrelation => **trending**;
    ``VR<1`` means moves partly cancel => **mean-reverting**. Uses the unbiased
    overlapping-window denominator so it is usable at modest sample sizes."""
    with np.errstate(invalid="ignore"):
        p = np.log(np.asarray(prices, float))
    p = p[np.isfinite(p)]
    n = len(p) - 1
    if n < k + 1:
        return float("nan")
    mu = (p[-1] - p[0]) / n
    var1 = np.sum((np.diff(p) - mu) ** 2) / n
    if var1 <= 0:
        return float("nan")
    kdiff = p[k:] - p[:-k] - k * mu
    # m carries the factor k, so this variance is already per-period: divide by var1
    # only (dividing by k again would double-count -> spurious 1/k).
    m = k * (n - k + 1) * (1.0 - k / n)
    vark = np.sum(kdiff ** 2) / m
    return float(vark / var1)


def hurst_exponent(x, max_lag: int = 50) -> float:
    """Hurst exponent via the log-log slope of lag-differenced dispersion.

    For lags ``tau`` we regress ``log std(x_{t+tau}-x_t)`` on ``log tau``; the slope
    is ``H``. ``H≈0.5`` = random walk (dispersion grows as ``sqrt(tau)``); ``H>0.5``
    = persistent / trending (moves reinforce); ``H<0.5`` = anti-persistent /
    mean-reverting. A fast, assumption-light read on which regime a *level* series
    is in."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    max_lag = min(max_lag, len(x) // 2)
    if max_lag < 3:
        return float("nan")
    lags = np.arange(2, max_lag)
    tau = np.array([np.std(x[lag:] - x[:-lag]) for lag in lags])
    good = tau > 0
    if good.sum() < 2:
        return float("nan")
    slope = np.polyfit(np.log(lags[good]), np.log(tau[good]), 1)[0]
    return float(slope)


def adf_stat(x, lags: int = 1) -> float:
    """Augmented Dickey-Fuller t-statistic (with constant) via OLS.

    Fits ``Δy_t = a + gamma*y_{t-1} + sum_i delta_i*Δy_{t-i} + e`` and returns the
    t-stat on ``gamma``. Under a unit root (random walk) ``gamma≈0`` and the stat is
    near 0; strong mean reversion pulls ``y`` back to its mean so ``gamma`` is
    negative and the stat is large-negative. Rule of thumb: **below ≈ -2.86 (5%
    Dickey-Fuller crit) => reject the unit root => stationary**. ``lags`` = number of
    lagged differences included to soak up serial correlation."""
    y = np.asarray(x, float)
    y = y[np.isfinite(y)]
    dy = np.diff(y)
    n = len(dy)
    if n <= lags + 3:
        return float("nan")
    ylag = y[:-1]
    rows = n - lags
    yv = dy[lags:]
    cols = [np.ones(rows), ylag[lags:]]
    for i in range(1, lags + 1):
        cols.append(dy[lags - i : n - i])
    xm = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(xm, yv, rcond=None)
    resid = yv - xm @ beta
    dof = rows - xm.shape[1]
    if dof <= 0:
        return float("nan")
    sigma2 = (resid @ resid) / dof
    xtx_inv = np.linalg.inv(xm.T @ xm)
    se_gamma = np.sqrt(sigma2 * xtx_inv[1, 1])
    return float(beta[1] / se_gamma) if se_gamma > 0 else float("nan")


def stationarity_report(x) -> dict:
    """Fuse the four persistence diagnostics into a single regime verdict.

    Returns ``adf_stat``, ``variance_ratio``, ``hurst``, ``autocorr_lag1`` and a
    ``verdict`` in ``{"trending","mean-reverting","random-walk"}``. Each metric votes
    (trend: VR>1, H>0.5, ac1>0; reversion: VR<1, H<0.5, ac1<0, ADF<-2.86) and the
    majority decides — no single statistic is trusted alone, since each is fooled by
    a different pathology. Use it as the first screen when classifying a new series."""
    adf = adf_stat(x)
    vr = variance_ratio(x)
    h = hurst_exponent(x)
    ac1 = autocorr(x, 1)
    score = 0
    if np.isfinite(h):
        score += 1 if h > 0.55 else -1 if h < 0.45 else 0
    if np.isfinite(vr):
        score += 1 if vr > 1.05 else -1 if vr < 0.95 else 0
    if np.isfinite(ac1):
        score += 1 if ac1 > 0.05 else -1 if ac1 < -0.05 else 0
    if np.isfinite(adf) and adf < -2.86:
        score -= 1
    verdict = "trending" if score >= 2 else "mean-reverting" if score <= -2 else "random-walk"
    return {
        "adf_stat": adf,
        "variance_ratio": vr,
        "hurst": h,
        "autocorr_lag1": ac1,
        "verdict": verdict,
    }


# ---- transforms / decomposition ------------------------------------------------


def difference(x, d: int = 1) -> np.ndarray:
    """Apply the first difference ``d`` times (length preserved, ``d`` leading NaNs).

    Differencing is the standard route from a non-stationary level (a price) to a
    stationary series (its returns): ``d=1`` removes a linear trend, ``d=2`` a
    quadratic one. Fit models on the differenced series, then integrate back."""
    s = pd.Series(np.asarray(x, float))
    for _ in range(d):
        s = s.diff()
    return s.to_numpy()


def seasonal_decompose(series, period: int) -> dict:
    """Additive decomposition ``series = trend + seasonal + resid`` (pandas in/out).

    ``trend`` is a centred rolling mean over ``period``; ``seasonal`` is the average
    of the detrended series at each within-period position (mean-centred so it nets
    to zero); ``resid`` is the leftover. A deliberately simple, dependency-free
    stand-in for statsmodels' STL — enough to eyeball a day-of-week or intraday cycle
    and see how much variance it explains. Returns Series aligned to the input."""
    s = pd.Series(series).astype(float)
    n = len(s)
    trend = s.rolling(period, center=True, min_periods=period).mean()
    detrended = (s - trend).to_numpy()
    pos = np.arange(n) % period
    means = np.array([
        np.nanmean(detrended[pos == k]) if np.isfinite(detrended[pos == k]).any() else 0.0
        for k in range(period)
    ])
    means = means - np.nanmean(means)
    seasonal = pd.Series(means[pos], index=s.index)
    resid = s - trend - seasonal
    return {"trend": trend, "seasonal": seasonal, "resid": resid}


# ---- causal feature engineering ------------------------------------------------


def make_features(df: pd.DataFrame, windows=(5, 20, 60), lags=(1, 2, 3, 5),
                  calendar: bool = True) -> pd.DataFrame:
    """Build a **causal** feature matrix from an OHLC frame for ML/meta-labelling.

    Per window: rolling return-vol, momentum (return over the window), z-score
    distance from its SMA. Per bar: log-return, Wilder RSI(14), ATR(14) as a % of
    price, high-low range as a % of price. Plus ``len(lags)`` lagged log-returns and,
    if ``calendar`` and the index is a ``DatetimeIndex``, ``dayofweek``/``hour``.

    The whole frame is shifted one bar at the end, so **row ``i`` uses only
    information available through bar ``i-1``** — a strategy/model may act on row
    ``i`` at the open of bar ``i`` without peeking. Indicator maths is reused from
    :mod:`edgekit.indicators`. Expect ``max(windows)+1`` bars of leading NaN warmup."""
    h = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    idx = df.index
    cs = pd.Series(c, index=idx)

    feat: dict[str, np.ndarray] = {}
    lr = log_returns(c)
    lrs = pd.Series(lr, index=idx)
    feat["log_ret"] = lr
    for w in windows:
        feat[f"vol_{w}"] = lrs.rolling(w).std().to_numpy()
        feat[f"mom_{w}"] = cs.pct_change(w).to_numpy()
        feat[f"z_{w}"] = _zscore(c, w)
    feat["rsi_14"] = _rsi(c, 14)
    feat["atr_pct"] = _atr(h, low, c, 14) / np.where(c == 0, np.nan, c)
    feat["range_pct"] = (h - low) / np.where(c == 0, np.nan, c)
    for lag_k in lags:
        feat[f"log_ret_lag{lag_k}"] = lrs.shift(lag_k).to_numpy()

    out = pd.DataFrame(feat, index=idx)
    if calendar and isinstance(idx, pd.DatetimeIndex):
        out["dayofweek"] = idx.dayofweek
        out["hour"] = idx.hour
    return out.shift(1)


def add_lags(df: pd.DataFrame, cols, lags=(1, 2, 3)) -> pd.DataFrame:
    """Append causal lagged copies ``{col}_lag{L}`` for each column in ``cols``.

    A cheap way to hand a model short memory (the last few bars of a feature) while
    keeping causality obvious — each new column is a backward ``shift`` of an
    existing one. Returns a copy; original columns are untouched."""
    out = df.copy()
    for col in cols:
        for lag_k in lags:
            out[f"{col}_lag{lag_k}"] = df[col].shift(lag_k)
    return out


# ---- dynamic hedging / regime models -------------------------------------------


def kalman_hedge(y, x, delta: float = 1e-4, r: float = 1.0) -> dict:
    """Dynamic hedge ratio via a random-walk-state Kalman filter (Chan pairs setup).

    Regresses ``y`` on ``x`` with a time-varying state ``b_t = [beta_t, alpha_t]``
    that follows a random walk. Observation ``y_t = [x_t, 1]·b_t + v``, ``v~N(0,r)``;
    state noise ``Q = delta/(1-delta) * I``, so smaller ``delta`` => stiffer (slower-
    drifting) hedge, larger ``delta`` => more responsive. The online alternative to
    :func:`indicators.rolling_ols_hedge` — no window to pick, and it adapts to a
    regime shift in the relationship bar-by-bar.

    Returns ``{"beta","alpha","spread"}`` (all length-n ndarrays); ``spread`` is the
    a-posteriori residual ``y - beta*x - alpha`` — the mean-reverting series to trade."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    n = len(y)
    q = delta / (1.0 - delta)
    Q = q * np.eye(2)
    b = np.zeros(2)          # state [beta, alpha]
    P = np.zeros((2, 2))     # state covariance
    beta = np.full(n, np.nan)
    alpha = np.full(n, np.nan)
    spread = np.full(n, np.nan)
    for t in range(n):
        F = np.array([x[t], 1.0])          # observation row
        P = P + Q                          # a-priori covariance
        e = y[t] - F @ b                   # prediction error
        s = F @ P @ F + r                  # observation variance (scalar)
        K = P @ F / s                      # Kalman gain
        b = b + K * e                      # update state
        P = P - np.outer(K, F) @ P
        beta[t] = b[0]
        alpha[t] = b[1]
        spread[t] = y[t] - b[0] * x[t] - b[1]
    return {"beta": beta, "alpha": alpha, "spread": spread}


def ou_params(spread) -> dict:
    """Fit an Ornstein-Uhlenbeck process to ``spread`` by OLS on the AR(1) increments.

    Regresses ``Δs_t = c + m·s_{t-1}`` (i.e. ``Δs = kappa(theta - s_{t-1})dt`` with
    ``dt=1``), so ``kappa = -m`` (reversion speed), ``theta = -c/m`` (equilibrium),
    ``sigma`` = residual std (per-bar shock), and ``half_life = ln2/kappa`` (bars to
    close half the gap). The parametric summary behind a pairs trade: small half-life
    + kappa>0 means the spread snaps back fast enough to trade the band."""
    s = pd.Series(np.asarray(spread, float)).dropna()
    lag_s = s.shift(1).dropna()
    s = s.loc[lag_s.index]
    ds = (s - lag_s).to_numpy()
    xl = lag_s.to_numpy()
    m, c = np.polyfit(xl, ds, 1)           # slope, intercept
    kappa = float(-m)
    theta = float(-c / m) if m != 0 else float("nan")
    sigma = float(np.std(ds - (m * xl + c)))
    return {"kappa": kappa, "theta": theta, "sigma": sigma, "half_life": _half_life(spread)}


def garch11(rets, max_iter: int = 200) -> dict:
    """Fit GARCH(1,1) ``σ²_t = ω + α·r²_{t-1} + β·σ²_{t-1}`` by max-likelihood.

    Volatility clustering as a recursion: today's variance is a base level plus
    yesterday's shock and yesterday's variance. The Gaussian log-likelihood is
    maximised by a **compass / pattern search** (Hooke-Jeeves-style coordinate
    refinement in numpy — no scipy): probe ``±step`` on each of ``ω,α,β`` under the
    stationarity constraints ``α,β≥0, α+β<1, ω>0``; when a full sweep can't improve,
    halve the step. Robust and derivative-free.

    Returns ``{"omega","alpha","beta","cond_vol" (ndarray of σ_t), "forecast"
    (next-step σ), "persistence" (α+β — how slowly shocks decay)}``."""
    r = np.asarray(rets, float)
    r = r[np.isfinite(r)]
    r = r - r.mean()
    n = len(r)
    r2 = r * r
    v = float(r2.mean()) if n else 0.0

    def ll_of(omega, alpha, beta):
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1.0:
            return -np.inf, None
        s2 = np.empty(n)
        s2[0] = v
        for t in range(1, n):
            s2[t] = omega + alpha * r2[t - 1] + beta * s2[t - 1]
        s2 = np.maximum(s2, 1e-16)
        ll = -0.5 * np.sum(np.log(2.0 * np.pi) + np.log(s2) + r2 / s2)
        return float(ll), s2

    # start from a typical high-persistence guess with variance-targeting omega
    alpha, beta = 0.10, 0.85
    omega = v * (1.0 - alpha - beta)
    best_ll, _ = ll_of(omega, alpha, beta)
    steps = {"omega": v * 0.1 + 1e-12, "alpha": 0.2, "beta": 0.2}
    for _ in range(max_iter):
        improved = False
        for name in ("omega", "alpha", "beta"):
            cur = {"omega": omega, "alpha": alpha, "beta": beta}
            for d in (-steps[name], steps[name]):
                trial = dict(cur)
                trial[name] = cur[name] + d
                ll, _ = ll_of(trial["omega"], trial["alpha"], trial["beta"])
                if ll > best_ll:
                    best_ll = ll
                    omega, alpha, beta = trial["omega"], trial["alpha"], trial["beta"]
                    improved = True
        if not improved:
            for k in steps:
                steps[k] *= 0.5
            if steps["alpha"] < 1e-6 and steps["beta"] < 1e-6:
                break
    _, cond_var = ll_of(omega, alpha, beta)
    cond_vol = np.sqrt(cond_var)
    forecast = float(np.sqrt(omega + alpha * r2[-1] + beta * cond_var[-1]))
    return {"omega": float(omega), "alpha": float(alpha), "beta": float(beta),
            "cond_vol": cond_vol, "forecast": forecast, "persistence": float(alpha + beta)}


def hmm_two_state(x, iters: int = 100, seed: int = 0) -> dict:
    """Fit a 2-state Gaussian HMM to ``x`` by Baum-Welch (EM) in pure numpy.

    A regime detector: each bar is emitted by one of two hidden Gaussians and states
    persist via a 2x2 transition matrix — the machinery for calling "calm vs. volatile"
    (or bull vs. bear) regimes. Forward-backward runs with per-bar scaling for
    numerical stability; means are initialised at the low/high quantiles of ``x`` for
    identifiability (state 0 = low, state 1 = high). Sticky transitions let it prefer
    long runs over rapid flip-flopping, so it separates by regime not by sign.

    Returns ``{"states" (0/1 argmax-posterior path), "means", "vars", "trans" (2x2
    row-stochastic), "prob" (posterior P(state 1) per bar)}``."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    rng = np.random.default_rng(seed)
    means = np.array([np.quantile(x, 0.25), np.quantile(x, 0.75)]) + 1e-9 * rng.normal(size=2)
    var = np.array([np.var(x), np.var(x)], float) + 1e-9
    trans = np.array([[0.9, 0.1], [0.1, 0.9]])
    pi = np.array([0.5, 0.5])
    tiny = 1e-300

    def emis():
        b = np.empty((n, 2))
        for k in range(2):
            b[:, k] = np.exp(-0.5 * (x - means[k]) ** 2 / var[k]) / np.sqrt(2.0 * np.pi * var[k])
        return np.maximum(b, tiny)

    gamma = np.full((n, 2), 0.5)
    for _ in range(iters):
        B = emis()
        # forward (scaled)
        a = np.zeros((n, 2))
        sc = np.zeros(n)
        a[0] = pi * B[0]
        sc[0] = a[0].sum() + tiny
        a[0] /= sc[0]
        for t in range(1, n):
            a[t] = (a[t - 1] @ trans) * B[t]
            sc[t] = a[t].sum() + tiny
            a[t] /= sc[t]
        # backward (scaled)
        bta = np.zeros((n, 2))
        bta[-1] = 1.0
        for t in range(n - 2, -1, -1):
            bta[t] = (trans @ (B[t + 1] * bta[t + 1])) / sc[t + 1]
        # posteriors
        gamma = a * bta
        gamma /= gamma.sum(axis=1, keepdims=True) + tiny
        xi = np.zeros((2, 2))
        for t in range(n - 1):
            num = np.outer(a[t], B[t + 1] * bta[t + 1]) * trans
            xi += num / (num.sum() + tiny)
        # M-step
        pi = gamma[0]
        trans = xi / (xi.sum(axis=1, keepdims=True) + tiny)
        for k in range(2):
            w = gamma[:, k]
            ws = w.sum() + tiny
            means[k] = (w * x).sum() / ws
            var[k] = (w * (x - means[k]) ** 2).sum() / ws + 1e-12
    prob = gamma[:, 1]
    states = (prob > 0.5).astype(int)
    return {"states": states, "means": means, "vars": var, "trans": trans, "prob": prob}


# ---- fractional differencing / structural breaks --------------------------------


def fracdiff(series: pd.Series, d: float, threshold: float = 1e-4) -> pd.Series:
    """Fixed-width fractional differencing — FFD (Lopez de Prado, AFML ch. 5).

    Integer differencing (``d=1``) makes a price stationary but throws away *all* of
    its memory; ML features built on plain returns forget where the level is. FFD
    interpolates: apply the binomial expansion of ``(1-B)^d`` with a **fixed-width**
    weight window, truncating once ``|w_k| < threshold``. ``d=0`` returns the series
    unchanged, ``d=1`` reduces to the first difference, and ``0<d<1`` yields a series
    that is (closer to) stationary yet still highly correlated with the original
    level — memory kept, unit root shed. In practice you sweep ``d`` upward and stop
    at the smallest value whose output passes an ADF test.

    Weights follow the recursion ``w_0 = 1``, ``w_k = -w_{k-1} * (d - k + 1) / k``.
    Returns a Series aligned to the input with ``width-1`` leading NaNs (the warmup
    of the fixed window); NaNs inside the input contaminate a full window downstream.
    """
    s = pd.Series(series).astype(float)
    w = [1.0]
    k = 1
    while k <= len(s):
        w_k = -w[-1] * (d - k + 1.0) / k
        if abs(w_k) < threshold:
            break
        w.append(w_k)
        k += 1
    wts = np.array(w)
    width = len(wts)
    vals = s.to_numpy()
    out = np.full(len(s), np.nan)
    if len(s) >= width:
        # convolve flips the kernel, so 'valid' mode computes sum_k w_k * x_{t-k} exactly
        out[width - 1:] = np.convolve(vals, wts, mode="valid")
    return pd.Series(out, index=s.index)


def cusum_breaks(series, threshold: float = 5.0) -> list:
    """Symmetric CUSUM filter on standardized first differences (event sampler).

    Accumulates positive and negative standardized diffs separately — ``S+ = max(0,
    S+ + z_t)``, ``S- = min(0, S- + z_t)`` — and records an event (then resets both)
    whenever either side breaches ``threshold`` standard-deviation units. Because the
    diffs telescope, a breach means the *level* has run ``threshold`` diff-sigmas from
    its last reset low/high: a structural move, not one noisy bar. On stationary noise
    the level is range-bound so the filter stays quiet; around a genuine mean shift it
    fires immediately.

    Returns the list of index labels at which events fire (empty if none). Use it to
    sample bars where something actually happened instead of on the clock.
    """
    s = pd.Series(series).astype(float)
    dz = s.diff().dropna()
    sd = float(dz.std())
    if not np.isfinite(sd) or sd <= 0:
        return []
    events = []
    s_pos = s_neg = 0.0
    for idx, z in ((i, v / sd) for i, v in dz.items()):
        s_pos = max(0.0, s_pos + z)
        s_neg = min(0.0, s_neg + z)
        if s_pos > threshold or s_neg < -threshold:
            events.append(idx)
            s_pos = s_neg = 0.0
    return events


# ---- spectral analysis / entropy -------------------------------------------------


def periodogram(series) -> tuple[np.ndarray, np.ndarray]:
    """Raw periodogram of a series: ``(freq, power)`` with freq in **cycles/bar**.

    Demeans, takes the real FFT and returns ``|X_f|^2 / n`` at the ``rfft``
    frequencies ``0 .. 0.5``. A pure cycle of period ``P`` bars spikes at frequency
    ``1/P`` (e.g. a 20-bar seasonal shows at 0.05). The raw periodogram is an
    *inconsistent* estimator — each bin has ~100% relative variance no matter how
    long the sample — so eyeball peaks here but estimate levels with
    :func:`spectral_density`.
    """
    x = np.asarray(pd.Series(series).astype(float), float)
    x = x[np.isfinite(x)]
    n = len(x)
    x = x - x.mean()
    power = np.abs(np.fft.rfft(x)) ** 2 / max(n, 1)
    freq = np.fft.rfftfreq(n, d=1.0)
    return freq, power


def spectral_density(series, n_smooth: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Daniell-smoothed periodogram: ``(freq, power)`` — a consistent spectrum estimate.

    Averages each raw periodogram bin with its neighbours over a flat window of
    ``n_smooth`` bins (forced odd; edges handled by reflection). Averaging ``m``
    roughly-independent bins cuts the estimator variance by ``~1/m`` at the price of
    smearing resolution over ``m`` adjacent frequencies — the classic
    bias/variance dial. Use the raw :func:`periodogram` to *locate* a sharp cycle and
    this to *measure* the spectrum's shape.
    """
    freq, power = periodogram(series)
    m = max(int(n_smooth) | 1, 1)  # force odd
    if len(power) <= m:
        return freq, power
    padded = np.pad(power, m // 2, mode="reflect")
    smooth = np.convolve(padded, np.ones(m) / m, mode="valid")
    return freq, smooth


def shannon_entropy(series, bins: int = 10, window: int = 100) -> pd.Series:
    """Rolling Shannon entropy (bits) of the series binned within each window.

    Each window's values are histogrammed into ``bins`` equal-width bins over the
    *window's own* range and ``H = -sum p_k log2 p_k`` is reported. High entropy
    (near ``log2(bins)``) means the recent distribution is spread out / unpredictable;
    low entropy means mass is concentrated — a compressible, structured stretch.
    Feed it returns (not levels): entropy of a trending level series is dominated by
    the trend, not the information content.

    Returns a Series aligned to the input with ``window-1`` leading NaNs.
    """
    s = pd.Series(series).astype(float)

    def _ent(v: np.ndarray) -> float:
        v = v[np.isfinite(v)]
        if len(v) < 2 or v.max() == v.min():
            return np.nan
        counts, _ = np.histogram(v, bins=bins)
        p = counts / counts.sum()
        p = p[p > 0]
        return float(-(p * np.log2(p)).sum())

    return s.rolling(window).apply(_ent, raw=True)


# ---- scalar Kalman filters -------------------------------------------------------


def kalman_filter(y, process_var: float = 1e-5, obs_var: float = 1e-3) -> pd.Series:
    """Local-level Kalman filter: the causal, adaptive moving average.

    State model: a hidden level follows a random walk (``x_t = x_{t-1} + w``,
    ``w ~ N(0, process_var)``) and we observe it through noise (``y_t = x_t + v``,
    ``v ~ N(0, obs_var)``). The filter returns the a-posteriori mean of the level at
    each bar using only data up to that bar — so unlike a centred smoother it is safe
    to lag and trade on. The ratio ``process_var/obs_var`` is the only real knob:
    small = stiff/smooth (trust the model), large = responsive (trust the data). The
    steady-state gain is ``~sqrt(process_var/obs_var)``, i.e. defaults give an
    effective memory of ~10 bars.

    Returns the filtered level as a Series aligned to ``y`` (NaN until the first
    finite observation, which initialises the state).
    """
    s = pd.Series(y).astype(float)
    vals = s.to_numpy()
    n = len(vals)
    out = np.full(n, np.nan)
    x = np.nan
    p_cov = 1.0
    for t in range(n):
        if not np.isfinite(vals[t]):
            continue
        if not np.isfinite(x):
            x = vals[t]                       # diffuse start on first observation
            out[t] = x
            continue
        p_cov += process_var                  # predict
        gain = p_cov / (p_cov + obs_var)      # update
        x = x + gain * (vals[t] - x)
        p_cov = (1.0 - gain) * p_cov
        out[t] = x
    return pd.Series(out, index=s.index)


def dynamic_beta(y, x, process_var: float = 1e-5, obs_var: float = 1e-3) -> pd.Series:
    """Time-varying regression slope via a random-walk-coefficient Kalman filter.

    Observation ``y_t = beta_t * x_t + v`` with ``beta_t = beta_{t-1} + w`` — the
    single-coefficient sibling of :func:`kalman_hedge` (no intercept state; demean or
    use :func:`kalman_hedge` when one is needed). Where a rolling-OLS beta drags a
    boxcar window behind it, this updates the slope bar-by-bar and forgets
    exponentially, so a genuine drift in exposure (a beta walking from 0.5 to 1.5)
    is tracked with ~``sqrt(obs_var/process_var)`` bars of lag rather than a full
    window. Starts diffuse (``beta_0 = 0``, ``P_0 = 1``), so the first few estimates
    converge quickly onto the data.

    Returns the filtered beta as a Series (indexed like ``y`` when it is a Series).
    """
    ys = pd.Series(y).astype(float)
    yv = ys.to_numpy()
    xv = np.asarray(pd.Series(x).astype(float), float)
    n = len(yv)
    out = np.full(n, np.nan)
    beta = 0.0
    p_cov = 1.0
    for t in range(n):
        if not (np.isfinite(yv[t]) and np.isfinite(xv[t])):
            out[t] = beta
            continue
        p_cov += process_var
        denom = xv[t] * xv[t] * p_cov + obs_var
        gain = p_cov * xv[t] / denom
        beta = beta + gain * (yv[t] - beta * xv[t])
        p_cov = (1.0 - gain * xv[t]) * p_cov
        out[t] = beta
    return pd.Series(out, index=ys.index)
