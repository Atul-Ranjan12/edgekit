"""Vectorised technical indicators — the single home for logic that was
copy-pasted across ~90 research scripts (``hawk`` alone appeared 52 times).

Every function returns a numpy array aligned to the input bars (index position i is
the indicator computed *through* bar i, inclusive). Values are therefore NOT lagged:
a strategy must :func:`edgekit.core.lag` them before acting, exactly as the research
scripts do with ``.shift(1)`` / ``np.roll(.,1)``. Keeping the lag at the call site
(not baked in) is deliberate — it makes the causality decision visible and testable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def true_range(h, l, c) -> np.ndarray:
    """Wilder true range. First bar falls back to high-low (no prior close)."""
    h, l, c = map(lambda x: np.asarray(x, float), (h, l, c))
    pc = np.roll(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    tr[0] = h[0] - l[0]
    return tr


def atr(h, l, c, n: int = 20, wilder: bool = False) -> np.ndarray:
    """Average true range. ``wilder=False`` = simple rolling mean (breakout default);
    ``wilder=True`` = Wilder smoothing (ewm alpha=1/n)."""
    tr = pd.Series(true_range(h, l, c))
    if wilder:
        return tr.ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()
    return tr.rolling(n).mean().to_numpy()


def atr_log(h, l, c, n: int = 84) -> np.ndarray:
    """Log-space ATR (Wilder ewm on log true range) — the volatility normaliser
    used by the Hawkes volatility filter."""
    h, l, c = map(lambda x: np.asarray(x, float), (h, l, c))
    lpc = np.log(np.roll(c, 1))
    lr = np.maximum(np.log(h) - np.log(l),
                    np.maximum(np.abs(np.log(h) - lpc), np.abs(np.log(l) - lpc)))
    lr[0] = np.log(h[0]) - np.log(l[0])
    return pd.Series(lr).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()


def adx(h, l, c, n: int = 14) -> np.ndarray:
    """Wilder ADX (trend-strength). Ported verbatim from the repo's ``wadx``/``adxf``
    (the standard Wilder ADX)."""
    h, l, c = map(lambda x: np.asarray(x, float), (h, l, c))
    up = np.diff(h, prepend=h[0])
    dn = -np.diff(l, prepend=l[0])
    pl = np.where((up > dn) & (up > 0), up, 0.0)
    mn = np.where((dn > up) & (dn > 0), dn, 0.0)
    t = true_range(h, l, c)
    a = 1.0 / n
    at = pd.Series(t).ewm(alpha=a, adjust=False).mean().to_numpy()
    pdi = 100 * pd.Series(pl).ewm(alpha=a, adjust=False).mean().to_numpy() / np.where(at == 0, np.nan, at)
    mdi = 100 * pd.Series(mn).ewm(alpha=a, adjust=False).mean().to_numpy() / np.where(at == 0, np.nan, at)
    dx = 100 * np.abs(pdi - mdi) / np.where((pdi + mdi) == 0, np.nan, pdi + mdi)
    return pd.Series(dx).ewm(alpha=a, adjust=False).mean().to_numpy()


def sma(x, n: int) -> np.ndarray:
    return pd.Series(np.asarray(x, float)).rolling(n).mean().to_numpy()


def ema(x, n: int) -> np.ndarray:
    return pd.Series(np.asarray(x, float)).ewm(span=n, adjust=False).mean().to_numpy()


def donchian(h, l, n: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Rolling channel: (upper = highest high over n, lower = lowest low over n).
    NOT lagged — breakout entries use ``lag(upper, 1)``."""
    upper = pd.Series(np.asarray(h, float)).rolling(n).max().to_numpy()
    lower = pd.Series(np.asarray(l, float)).rolling(n).min().to_numpy()
    return upper, lower


def rsi(c, n: int = 14) -> np.ndarray:
    """Wilder RSI. n=2 is the mean-reversion (RSI2) variant used on indices."""
    c = np.asarray(c, float)
    d = np.diff(c, prepend=c[0])
    gain = pd.Series(np.where(d > 0, d, 0.0)).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()
    loss = pd.Series(np.where(d < 0, -d, 0.0)).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()
    rs = gain / np.where(loss == 0, np.nan, loss)
    out = 100 - 100 / (1 + rs)
    return np.where(loss == 0, 100.0, out)


def zscore(x, win: int) -> np.ndarray:
    """Rolling z-score of a series over ``win`` bars."""
    s = pd.Series(np.asarray(x, float))
    mu = s.rolling(win).mean()
    sd = s.rolling(win).std()
    return ((s - mu) / sd.replace(0, np.nan)).to_numpy()


def hawkes(x, kappa: float) -> np.ndarray:
    """Hawkes self-exciting intensity: ``o[i] = o[i-1]*exp(-kappa) + x[i]``, scaled
    by kappa. A decaying-memory accumulator — spikes in ``x`` excite the intensity,
    which then decays. Used as a volatility-clustering filter. (NeuroTrader, Guild #94.)
    """
    x = np.asarray(x, float)
    alpha = np.exp(-kappa)
    o = np.full(len(x), np.nan)
    for i in range(1, len(x)):
        o[i] = x[i] if np.isnan(o[i - 1]) else o[i - 1] * alpha + x[i]
    return o * kappa


def hawkes_vol_expansion(h, l, c, atr_lb: int = 84, kappa: float = 0.1,
                         median_win: int = 42) -> np.ndarray:
    """Boolean expansion filter: True when Hawkes intensity of normalised range sits
    above its rolling median (volatility is expanding) — a volatility-regime gate.
    NOT lagged."""
    h, l, c = map(lambda x: np.asarray(x, float), (h, l, c))
    la = atr_log(h, l, c, n=atr_lb)
    inten = hawkes((np.log(h) - np.log(l)) / la, kappa)
    med = pd.Series(inten).rolling(median_win).median().to_numpy()
    return inten > med


# ---- cross-sectional / stat-arb primitives -------------------------------------

def rolling_beta(y, mkt, win: int) -> np.ndarray:
    """Causal rolling beta of ``y`` on ``mkt`` (cov/var over the trailing window)."""
    y = pd.Series(np.asarray(y, float))
    m = pd.Series(np.asarray(mkt, float))
    cov = y.rolling(win).cov(m)
    var = m.rolling(win).var()
    return (cov / var.replace(0, np.nan)).to_numpy()


def residualize(ret, mkt, win: int) -> np.ndarray:
    """Strip the market factor: ``ret - beta*mkt`` using a causal rolling beta.
    The residual-momentum construction (market-neutral)."""
    b = rolling_beta(ret, mkt, win)
    return np.asarray(ret, float) - b * np.asarray(mkt, float)


def rolling_ols_hedge(y, x, win: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal rolling OLS of y on x. Returns (alpha, beta, residual spread).
    The pairs / stat-arb hedge ratio (a lightweight Kalman substitute)."""
    ys = pd.Series(np.asarray(y, float))
    xs = pd.Series(np.asarray(x, float))
    beta = (ys.rolling(win).cov(xs) / xs.rolling(win).var().replace(0, np.nan))
    alpha = ys.rolling(win).mean() - beta * xs.rolling(win).mean()
    resid = ys - (alpha + beta * xs)
    return alpha.to_numpy(), beta.to_numpy(), resid.to_numpy()


def half_life(spread) -> float:
    """Ornstein-Uhlenbeck half-life of mean reversion via an AR(1) fit on the spread.
    Small half-life = fast reversion (a tradeable pair). inf if non-reverting."""
    s = pd.Series(np.asarray(spread, float)).dropna()
    lag_s = s.shift(1).dropna()
    s = s.loc[lag_s.index]
    dz = s - lag_s
    b = np.polyfit(lag_s.to_numpy(), dz.to_numpy(), 1)[0]
    if b >= 0:
        return float("inf")
    return float(-np.log(2) / b)


def cross_sectional_rank(matrix: pd.DataFrame) -> pd.DataFrame:
    """Row-wise rank in [0,1] across assets (columns) — the cross-sectional
    momentum/reversal signal. Row = one date, column = one instrument."""
    return matrix.rank(axis=1, pct=True)
