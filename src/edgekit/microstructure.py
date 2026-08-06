"""Market-microstructure estimators — reading liquidity and toxicity off plain bars.

Most retail-grade backtests price fills at close and call it a day. The market
disagrees: every fill crosses a spread, moves the book, and sometimes trades
against someone who knows more than you. This module estimates those frictions
from the data everyone actually has — close/high/low/volume bars — rather than
the tick-level order book almost nobody has.

Two families live here. **Spread estimators** (:func:`roll_spread`,
:func:`corwin_schultz`) recover the effective bid-ask spread from price
dynamics alone: Roll from the negative autocovariance that bid-ask bounce
imprints on price changes, Corwin-Schultz from the fact that daily high-low
ranges contain both variance (grows with time) and spread (doesn't).
**Impact/toxicity estimators** (:func:`amihud`, :func:`kyle_lambda`,
:func:`vpin`) measure how much price a unit of volume buys and how one-sided
the flow has become — the numbers that decide whether an edge survives its own
execution.

Everything is causal-friendly: rolling outputs at bar ``t`` use only bars
``<= t``, so ``core.lag`` is all you need before a strategy may act on them.
Trade classification without tick data uses the tick rule (:func:`tick_rule`)
or bulk volume classification via the normal CDF (inside :func:`vpin`).
numpy + pandas only; the normal CDF comes from ``math.erf``, not scipy.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

_SQRT2 = math.sqrt(2.0)
_erf = np.frompyfunc(math.erf, 1, 1)


def _norm_cdf(z) -> np.ndarray:
    """Standard normal CDF Phi(z), vectorised over arrays (and scalars) via ``math.erf`` (no scipy)."""
    e = np.asarray(_erf(np.asarray(z, dtype=float) / _SQRT2), dtype=float)
    return 0.5 * (1.0 + e)


def _to_series(x) -> pd.Series:
    """Coerce array-likes to a float Series (RangeIndex); pass Series through as float."""
    return x.astype(float) if isinstance(x, pd.Series) else pd.Series(np.asarray(x, dtype=float))


# --- trade-sign classification ---------------------------------------------------


def tick_rule(close) -> np.ndarray:
    """Tick-rule trade signs: +1 after an uptick, -1 after a downtick, carried forward on no change.

    The classic aggressor-side proxy when you have no quotes: a bar that closed
    higher was (probably) buyer-initiated. Zero changes inherit the previous
    sign — a stream of unchanged prices keeps the last direction rather than
    inventing neutrality. The first bar (no prior change) defaults to +1.

    Parameters: ``close`` — Series or array of prices.
    Returns: ``np.ndarray`` of +1.0 / -1.0, same length as input.
    """
    c = np.asarray(close, dtype=float)
    if c.size == 0:
        return np.array([], dtype=float)
    sign = np.sign(np.diff(c, prepend=c[0]))
    filled = pd.Series(sign).replace(0.0, np.nan).ffill().fillna(1.0)
    return filled.to_numpy()


# --- spread estimators -----------------------------------------------------------


def roll_spread(close) -> float:
    """Roll (1984) effective spread: ``2 * sqrt(-cov(dp_t, dp_{t-1}))``.

    Bid-ask bounce makes successive price changes negatively autocorrelated
    even when the efficient price is a random walk: buy at ask, next print at
    bid, and back. Roll showed that under iid bounce the first-order
    autocovariance of price changes equals ``-s^2/4``, so the spread is
    recoverable from prices alone.

    Parameters: ``close`` — Series or array of trade prices.
    Returns: the spread estimate in *price units* (same units as ``close``),
    or ``nan`` when the autocovariance is non-negative — the model has nothing
    to say there (momentum or too little bounce), and pretending otherwise
    would fabricate a spread.
    """
    c = np.asarray(close, dtype=float)
    dp = np.diff(c[np.isfinite(c)])
    if dp.size < 2:
        return float("nan")
    cov = float(np.cov(dp[1:], dp[:-1])[0, 1])
    if cov >= 0.0:
        return float("nan")
    return float(2.0 * np.sqrt(-cov))


def corwin_schultz(high, low) -> pd.Series:
    """Corwin-Schultz (2012) two-day high-low spread estimator, clipped at zero.

    The trick: the expected squared log range over one day contains variance
    plus spread, while the range over a *two-day* window contains twice the
    variance but the *same* spread (the true high and low of the pair are each
    hit once). Differencing the one-day and two-day ranges isolates the spread
    without needing quotes.

    Per bar ``t``:
      - ``beta  = ln(H_t/L_t)^2 + ln(H_{t-1}/L_{t-1})^2``
      - ``gamma = ln(max(H_t, H_{t-1}) / min(L_t, L_{t-1}))^2``
      - ``alpha = (sqrt(2*beta) - sqrt(beta)) / (3 - 2*sqrt(2)) - sqrt(gamma / (3 - 2*sqrt(2)))``
      - ``spread = 2*(e^alpha - 1)/(1 + e^alpha)``

    Parameters: ``high``, ``low`` — Series or arrays of bar highs/lows.
    Returns: a Series of proportional (fractional) spreads indexed like the
    input, first element NaN, negatives clipped to 0 (noise routinely drives
    the raw estimator below zero; a negative spread is not a thing).
    """
    h = _to_series(high)
    lo = _to_series(low)
    log_hl = np.log(h / lo) ** 2
    beta = log_hl + log_hl.shift(1)
    h2 = pd.concat([h, h.shift(1)], axis=1).max(axis=1)
    l2 = pd.concat([lo, lo.shift(1)], axis=1).min(axis=1)
    gamma = np.log(h2 / l2) ** 2
    denom = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / denom - np.sqrt(gamma / denom)
    spread = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    spread.iloc[0] = np.nan
    return spread.clip(lower=0.0)


# --- illiquidity & price impact --------------------------------------------------


def amihud(close, volume, window: int = 21) -> pd.Series:
    """Amihud (2002) illiquidity: rolling mean of ``|return| / dollar volume``, scaled by 1e6.

    The bluntest impact proxy that actually works: how much (absolute) return
    does one currency unit of trading move? High Amihud = thin market = your
    size is the market's problem, and soon yours.

    Parameters: ``close``, ``volume`` — Series or arrays; ``window`` — rolling
    mean length in bars (default 21, about a trading month on dailies).
    Returns: a Series indexed like the input, ``1e6 * mean(|r_t| / (close_t * volume_t))``
    over the window. NaN until the window fills.
    """
    c = _to_series(close)
    v = pd.Series(np.asarray(volume, dtype=float), index=c.index)
    r = c.pct_change()
    illiq = r.abs() / (c * v) * 1e6
    return illiq.rolling(window).mean()


def kyle_lambda(close, volume, window: int = 63) -> pd.Series:
    """Kyle's lambda: rolling OLS slope of price change on signed volume.

    Kyle (1985): price moves linearly in net order flow, and the slope prices
    adverse selection — the market maker's charge for trading against possibly
    informed flow. We proxy net flow as ``tick_rule(close) * volume`` and fit
    ``dP_t = lambda * sv_t + noise`` on a rolling window, so lambda has units
    of price-per-unit-volume. Bigger lambda, dearer size.

    Parameters: ``close``, ``volume`` — Series or arrays; ``window`` — rolling
    OLS length in bars (default 63, about a quarter on dailies).
    Returns: a Series of rolling slope estimates ``cov(dP, sv)/var(sv)``,
    indexed like the input, NaN until the window fills.
    """
    c = _to_series(close)
    v = pd.Series(np.asarray(volume, dtype=float), index=c.index)
    dp = c.diff()
    sv = pd.Series(tick_rule(c.to_numpy()), index=c.index) * v
    return sv.rolling(window).cov(dp) / sv.rolling(window).var()


def vpin(close, volume, n_buckets: int = 50, window: int = 50) -> pd.Series:
    """VPIN — Volume-synchronised Probability of INformed trading (Easley et al.).

    Order-flow toxicity in [0, 1]: how one-sided is the volume, measured in
    volume time rather than clock time. Without tick data we classify in bulk
    (BVC): each bar's volume splits into buy/sell fractions ``Phi(z)`` and
    ``1 - Phi(z)`` where ``z`` is the bar's price change standardised by the
    sample std of price changes — a strongly-up bar was mostly buys.

    Volume is then accumulated into buckets of equal size (total volume /
    ``n_buckets``); each completed bucket contributes ``|buys - sells| / bucket
    volume``, and VPIN is the mean over the trailing ``window`` buckets.
    Balanced flow keeps it near 0; a one-way stampede drives it toward 1 —
    historically a decent tell that liquidity providers are about to step away.

    Parameters: ``close``, ``volume`` — Series or arrays; ``n_buckets`` — how
    many equal-volume buckets the sample is carved into; ``window`` — buckets
    averaged per VPIN reading. Note the defaults (50/50) yield a single
    reading at the end of the sample; use more buckets or a shorter window for
    a time series.
    Returns: a Series indexed like the input — NaN until ``window`` buckets
    have completed, then the latest VPIN carried forward between bucket closes.
    """
    c = _to_series(close)
    v = np.asarray(volume, dtype=float)
    dp = c.diff().to_numpy()
    sd = np.nanstd(dp)
    z = np.where(np.isnan(dp) | (sd <= 0.0), 0.0, dp / (sd if sd > 0 else 1.0))
    buy = v * _norm_cdf(z)
    sell = v - buy
    bucket_size = v.sum() / n_buckets
    out = np.full(len(v), np.nan)
    imbalances: list[float] = []
    cum_v = cum_b = cum_s = 0.0
    for i in range(len(v)):
        cum_v += v[i]
        cum_b += buy[i]
        cum_s += sell[i]
        if cum_v >= bucket_size:
            imbalances.append(abs(cum_b - cum_s) / cum_v)
            if len(imbalances) >= window:
                out[i] = float(np.mean(imbalances[-window:]))
            cum_v = cum_b = cum_s = 0.0
    return pd.Series(out, index=c.index).ffill()
