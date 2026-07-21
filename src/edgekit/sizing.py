"""Sizing overlays — the layer that turns a book of per-asset R-streams into a
single dollar-risked equity path, and the risk governors that ride on top of it.

Four jobs, kept deliberately separate so they compose:

  1. **Combine** correlated R-streams into one portfolio series without letting the
     loudest (highest-vol) asset dominate — :func:`risk_parity` (inverse-vol) and
     :func:`hrp` (Hierarchical Risk Parity, Lopez de Prado). Both return weights that
     sum to ``n_assets`` per row, so ``(M * weights).sum(axis=1)`` is the book.
  2. **Vol-target** that book so its realised volatility stops drifting —
     :func:`vol_target`.
  3. **Size** the vol-stable stream to a hard drawdown budget — :func:`size_to_dd`
     (delegates the scalar to :func:`edgekit.metrics.dd_matched_size`).
  4. **Govern** the live path with two account-aware throttles: :func:`cppi`
     (floor/cushion CPPI) and :func:`dd_throttle` (halve risk while underwater).

The one non-negotiable across all of them: **every rolling statistic used to weight
or scale bar ``i`` is ``.shift(1)``** — a weight may only see returns through ``i-1``,
never its own bar. Skip that lag and the backtest quietly reads the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from edgekit import metrics


# --------------------------------------------------------------------------- #
# 1. combine — inverse-vol and HRP weights (both sum to n_assets per row)
# --------------------------------------------------------------------------- #
def risk_parity(M: pd.DataFrame, win: int = 90) -> pd.DataFrame:
    """Inverse-volatility (naive risk-parity) weights for a book of R-streams.

    ``M`` is a DataFrame whose columns are per-asset daily-R series. Each asset is
    weighted by the reciprocal of its trailing ``win``-day standard deviation, then
    the row is renormalised to sum to ``n_assets`` — the ``book_dv`` convention, so
    the mean weight is 1.0 and ``(M * weights).sum(axis=1)`` reproduces an equal-risk
    book. The quiet asset gets the larger weight; the loud one is muted.

    The trailing std is ``.shift(1)`` — the weight on day ``i`` is set from vol known
    only through ``i-1``, never peeking at the return it is about to size.
    """
    sig = M.rolling(win).std().shift(1).replace(0, np.nan)
    w = 1.0 / sig
    return w.div(w.sum(axis=1), axis=0) * M.shape[1]


def _ivp(cov: np.ndarray) -> np.ndarray:
    """Inverse-variance portfolio weights of a covariance block (sum to 1)."""
    iv = 1.0 / np.diag(cov)
    return iv / iv.sum()


def _cluster_var(cov: pd.DataFrame, items) -> float:
    """Variance of an inverse-variance-weighted sub-portfolio — the cluster's risk."""
    c = cov.loc[items, items]
    w = _ivp(c.to_numpy()).reshape(-1, 1)
    return float((w.T @ c.to_numpy() @ w).ravel()[0])


def _single_linkage(dist: np.ndarray) -> np.ndarray:
    """Single-linkage agglomerative clustering in the scipy ``linkage`` format.

    Returns an ``(n-1, 4)`` matrix of ``[cluster_a, cluster_b, distance, size]`` rows,
    with singletons ``0..n-1`` and each merge minting the next id ``n, n+1, ...`` —
    exactly what :func:`_quasidiag` expects. Pure numpy so the library keeps its
    numpy+pandas-only footprint (no scipy dependency); O(n^3) is irrelevant for the
    handful of assets in a book.
    """
    n = dist.shape[0]
    active = list(range(n))
    sizes = {i: 1 for i in range(n)}
    dmap = {(i, j): dist[i, j] for i in range(n) for j in range(i + 1, n)}
    key = lambda a, b: (a, b) if a < b else (b, a)  # noqa: E731
    z = []
    nxt = n
    while len(active) > 1:
        best = None
        pair = None
        for ai in range(len(active)):
            for bi in range(ai + 1, len(active)):
                d = dmap[key(active[ai], active[bi])]
                if best is None or d < best:
                    best, pair = d, (active[ai], active[bi])
        ca, cb = pair
        z.append([ca, cb, best, sizes[ca] + sizes[cb]])
        sizes[nxt] = sizes[ca] + sizes[cb]
        active.remove(ca)
        active.remove(cb)
        for cc in active:
            dmap[key(nxt, cc)] = min(dmap[key(ca, cc)], dmap[key(cb, cc)])
        active.append(nxt)
        nxt += 1
    return np.array(z, dtype=float)


def _quasidiag(link: np.ndarray) -> list:
    """Lopez de Prado quasi-diagonalisation: the leaf order of the linkage tree,
    so that similar (correlated) assets end up adjacent for recursive bisection."""
    link = link.astype(int)
    s = pd.Series([link[-1, 0], link[-1, 1]])
    n = link[-1, 3]
    while s.max() >= n:
        s.index = range(0, s.shape[0] * 2, 2)
        df0 = s[s >= n]
        i = df0.index
        j = df0.values - n
        s[i] = link[j, 0]
        df0 = pd.Series(link[j, 1], index=i + 1)
        s = pd.concat([s, df0]).sort_index()
        s.index = range(s.shape[0])
    return s.tolist()


def _hrp_alloc(cov: pd.DataFrame, corr: pd.DataFrame) -> pd.Series:
    """One HRP allocation: cluster on the correlation-distance, order quasi-diagonal,
    then split risk top-down by inverse cluster-variance (recursive bisection)."""
    d = np.sqrt(0.5 * (1 - corr))
    link = _single_linkage(d.to_numpy())
    order = [corr.index[i] for i in _quasidiag(link)]
    w = pd.Series(1.0, index=order)
    clusters = [order]
    while clusters:
        clusters = [c[j:k] for c in clusters
                    for j, k in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for i in range(0, len(clusters), 2):
            c0, c1 = clusters[i], clusters[i + 1]
            v0, v1 = _cluster_var(cov, c0), _cluster_var(cov, c1)
            alpha = 1 - v0 / (v0 + v1)
            w[c0] *= alpha
            w[c1] *= 1 - alpha
    return w.reindex(corr.index)


def hrp(M: pd.DataFrame, lookback: int = 252, step: int = 21) -> pd.DataFrame:
    """Rolling Hierarchical Risk Parity weights for a book of R-streams.

    HRP (Lopez de Prado) clusters the assets by correlation, then allocates risk
    top-down through the tree by inverse cluster-variance — sidestepping the unstable
    covariance-matrix inversion that wrecks plain mean-variance on correlated books.

    Recomputed every ``step`` days on a trailing ``lookback``-day window and held flat
    in between (then forward-filled) — so the weights applied from day ``t`` are built
    only from returns strictly before ``t`` (window ``[t-lookback:t]``), never peeking.
    Like :func:`risk_parity`, the returned weights are renormalised to sum to
    ``n_assets`` per row, so ``(M * weights).sum(axis=1)`` is the book.
    """
    coins = list(M.columns)
    n = len(coins)
    wh = pd.DataFrame(index=M.index, columns=coins, dtype=float)
    for t in range(lookback, len(M), step):
        win = M.iloc[t - lookback:t]
        cov = win.cov()
        cv = win.corr().fillna(0.0).to_numpy().copy()
        np.fill_diagonal(cv, 1.0)
        w = _hrp_alloc(cov, pd.DataFrame(cv, index=coins, columns=coins))
        wh.iloc[t:t + step] = w.to_numpy()
    wh = wh.ffill().fillna(1.0 / n)
    return wh * n


# --------------------------------------------------------------------------- #
# 2. vol-target the combined book
# --------------------------------------------------------------------------- #
def vol_target(port: pd.Series, cap: float = 1.5, win: int = 60,
               med_min: int = 60) -> pd.Series:
    """Scale a portfolio-R series toward a constant volatility, leverage-capped.

    The scale on day ``i`` is (trailing-median vol) / (current ``win``-day vol),
    clipped to ``[0.5, cap]`` — it presses risk up when the book has gone quiet and
    trims it when vol spikes, but never levers past ``cap`` nor cuts below half. The
    target level is the *expanding median* of realised vol, so it is set by the book's
    own history rather than a hand-picked number.

    Both the current vol and the median target are ``.shift(1)`` — the scale for bar
    ``i`` is fixed from information through ``i-1`` only.
    """
    pv = port.rolling(win).std().shift(1)
    scale = ((pv.expanding(min_periods=med_min).median().shift(1)) / pv).clip(0.5, cap).fillna(1.0)
    return port * scale


# --------------------------------------------------------------------------- #
# 3. size the stream to a drawdown budget
# --------------------------------------------------------------------------- #
def size_to_dd(daily_r: pd.Series, dd_budget: float, account: float,
               daily_cap: float | None = None) -> dict:
    """Size a daily-R stream to a hard drawdown budget, in dollars.

    Delegates the dollar-per-R scalar to :func:`edgekit.metrics.dd_matched_size` (the
    single home for that math — no re-deriving max-drawdown here), then applies it and
    returns both the scaled dollar series and the sizing decision. When ``daily_cap``
    is given the binding of the two constraints (max-DD vs worst-day) wins.

    Returns a dict: ``sized`` (the dollar P&L series), plus ``dollar_per_r``,
    ``binding`` and ``max_dd_r`` passed through from the metrics helper. Applied to
    the history, ``sized`` has a max drawdown of ``dd_budget * account`` (when max-DD
    is the binding constraint).
    """
    s = pd.Series(np.asarray(daily_r, float),
                  index=daily_r.index if isinstance(daily_r, pd.Series) else None)
    info = metrics.dd_matched_size(s.to_numpy(), dd_budget, account, daily_cap)
    return {"sized": s * info["dollar_per_r"], **info}


# --------------------------------------------------------------------------- #
# 4. live-path governors — CPPI and the drawdown throttle
# --------------------------------------------------------------------------- #
def cppi(returns, account: float, mstop: float, slope: float = 2.0,
         cap: float | None = None) -> pd.Series:
    """Constant-Proportion Portfolio Insurance on a live P&L stream.

    Runs a trailing floor at ``mstop`` below the high-water mark and risks in
    proportion to the *cushion* — the fraction of the way equity sits from that floor
    up to the high-water mark. The risk multiplier is ``slope * cushion``, floored at
    0 (fully de-risked as equity approaches the floor) and capped at ``cap`` (e.g. a
    daily-loss-safe ceiling); pass ``cap=None`` for no ceiling.

    This is what presses risk when the book is winning and throttles it toward zero as
    it bleeds into the floor — the mechanism behind the prop-challenge survival curves.
    ``returns`` are dollar P&L per period (same units as ``account``); returns the
    throttled dollar P&L series.
    """
    r = pd.Series(np.asarray(returns, float),
                  index=returns.index if isinstance(returns, pd.Series) else None)
    ceil = np.inf if cap is None else cap
    eq = account
    hwm = account
    out = np.empty(len(r))
    for i, x in enumerate(r.to_numpy()):
        floor = hwm * (1 - mstop)
        room = (eq - floor) / (hwm - floor) if hwm > floor else 0.0
        m = min(ceil, max(0.0, slope * room))
        p = x * m
        out[i] = p
        eq += p
        hwm = max(hwm, eq)
    return pd.Series(out, index=r.index)


def dd_throttle(returns, thresh: float = 0.04, factor: float = 0.5) -> pd.Series:
    """Halve risk while the equity curve is more than ``thresh`` below its peak.

    A blunt, path-dependent governor: track equity peak-to-date, and any period whose
    current drawdown-from-peak exceeds ``thresh`` (default 4%) is sized at ``factor``
    (default 0.5) of full risk until the book recovers. Because the throttle changes
    the equity it then measures, it is applied sequentially — the same halve-in-the-hole
    overlay used in the challenge simulator.

    ``returns`` are per-period returns/P&L on a unit equity base; returns the
    throttled series.
    """
    r = pd.Series(np.asarray(returns, float),
                  index=returns.index if isinstance(returns, pd.Series) else None)
    eq = 1.0
    peak = 1.0
    out = np.empty(len(r))
    for i, x in enumerate(r.to_numpy()):
        dd = (peak - eq) / peak if peak > 0 else 0.0
        f = factor if dd > thresh else 1.0
        p = x * f
        out[i] = p
        eq += p
        peak = max(peak, eq)
    return pd.Series(out, index=r.index)
