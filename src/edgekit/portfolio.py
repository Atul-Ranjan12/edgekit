"""Portfolio construction — combine independently-validated strategy books into one
daily-R stream, then decide how much risk each book should carry.

The unit everywhere is the **daily-R series**: one strategy's per-day sum of trade
R-multiples, indexed by date. Three jobs, kept separate so they compose:

  1. :func:`combine` — align a dict of daily-R series onto one date grid (union of
     dates, missing days filled with 0.0 — the ``M_of`` convention) and fold them into
     a single book with equal, fixed, or inverse-vol (risk-parity) weights.
  2. :func:`allocation_sweep` — sweep the risk-share between two books, size every
     blend to the same drawdown budget, and report the return-maximising split plus the
     robust risk-parity default. With a ``cut`` date it fixes weights+sizing on the
     in-sample window and applies them unchanged out-of-sample — the discipline that
     tells curve-fit apart from a construction that generalises.
  3. :func:`correlation` — the pairwise book correlation that justifies combining at
     all (only co-active days count, so idle-zero padding can't inflate it).

Causality lives in :mod:`edgekit.sizing`: :func:`risk_parity` lags every rolling std,
so a weight on day ``i`` sees vol only through ``i-1``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from edgekit import metrics, sizing


# --------------------------------------------------------------------------- #
# alignment — union date grid, missing days are flat (0.0), not NaN
# --------------------------------------------------------------------------- #
def _align(books: dict[str, pd.Series]) -> pd.DataFrame:
    """Fold a dict of daily-R series onto one date grid.

    Each series is collapsed to one value per date (duplicate dates summed), then all
    are reindexed onto the *union* of their dates with gaps filled 0.0 — a day a
    strategy did not trade contributes no R, it is not missing data.
    """
    ser: dict[str, pd.Series] = {}
    grid: pd.DatetimeIndex | None = None
    for k, v in books.items():
        s = pd.Series(v).copy()
        s.index = pd.to_datetime(s.index)
        s = s.groupby(level=0).sum()
        ser[k] = s
        grid = s.index if grid is None else grid.union(s.index)
    grid = grid.sort_values()
    return pd.DataFrame({k: s.reindex(grid).fillna(0.0) for k, s in ser.items()}, index=grid)


# --------------------------------------------------------------------------- #
# combine — one book-R series from a dict of per-strategy daily-R series
# --------------------------------------------------------------------------- #
def combine(books: dict[str, pd.Series], method: str = "risk_parity",
            weights: dict[str, float] | None = None) -> pd.Series:
    """Combine per-strategy daily-R series into a single book daily-R series.

    ``method``:
      - ``'equal'``       — every strategy carries unit weight (``M.sum(axis=1)``).
      - ``'fixed'``       — the per-strategy ``weights`` dict (missing → 0).
      - ``'risk_parity'`` — inverse-vol weights from :func:`edgekit.sizing.risk_parity`
        (the quiet strategy sized up, the loud one muted), each renormalised to sum to
        ``n`` so equal-vol books reduce to the equal case.

    The result is aligned on the union date grid and is NaN-free (early risk-parity
    rows, before the vol window fills, contribute 0.0). No look-ahead: risk-parity's
    trailing std is ``.shift(1)``.
    """
    M = _align(books)
    if method == "equal":
        port = M.sum(axis=1)
    elif method == "fixed":
        if not weights:
            raise ValueError("method='fixed' requires a weights dict")
        w = pd.Series({k: float(weights.get(k, 0.0)) for k in M.columns})
        port = M.mul(w, axis=1).sum(axis=1)
    elif method == "risk_parity":
        w = sizing.risk_parity(M)
        port = (M * w).sum(axis=1)
    else:
        raise ValueError(f"unknown method {method!r}")
    return port.fillna(0.0)


# --------------------------------------------------------------------------- #
# correlation — pairwise, co-active days only
# --------------------------------------------------------------------------- #
def correlation(books: dict[str, pd.Series]) -> pd.DataFrame:
    """Pairwise daily-R correlation of a book dict.

    Only rows where at least one strategy was active (non-zero) enter the estimate —
    the shared idle days (both flat at 0) would otherwise pull every correlation
    spuriously toward zero. Symmetric with a 1.0 diagonal.
    """
    M = _align(books)
    mask = (M != 0).any(axis=1)
    return M[mask].corr()


# --------------------------------------------------------------------------- #
# allocation_sweep — risk-share between two books, DD-matched
# --------------------------------------------------------------------------- #
def _years(index: pd.DatetimeIndex) -> float:
    return max((index.max() - index.min()).days / 365.25, 1e-9)


def allocation_sweep(book_a: pd.Series, book_b: pd.Series, dd_budget: float,
                     daily_cap: float | None, account: float,
                     grid=None, cut=None) -> dict:
    """Sweep the risk-share between two books, size each blend to a drawdown budget.

    For every ``share`` of A in ``grid`` (default 0→1 by 0.1) the two books are
    inverse-vol weighted (``share/vol_a`` and ``(1-share)/vol_b``), blended, then sized
    to ``dd_budget`` of ``account`` via :func:`edgekit.metrics.dd_matched_size` (the
    5%-daily ``daily_cap`` binds when it is tighter). Because every blend is re-sized to
    the *same* DD, the annualised return ranks blends by return-per-unit-drawdown, so the
    maximum tilts toward the higher-Sharpe book.

    Returns a dict: ``table`` (per-share DataFrame), ``best``/``best_share`` (the
    return-maximiser), ``risk_parity`` (the robust 50/50-risk default), ``correlation``.
    Pass ``cut`` (a date) to additionally fix the 50/50 weights *and* the dollar-per-R
    sizing on the in-sample window (< cut) and apply them unchanged out-of-sample
    (≥ cut) — reported under ``oos``.
    """
    M = _align({"A": book_a, "B": book_b})
    a, b = M["A"], M["B"]
    vA, vB = a.std(), b.std()
    yrs = _years(M.index)
    if grid is None:
        grid = np.round(np.arange(0.0, 1.0001, 0.1), 4)

    def _alloc(share: float) -> dict:
        wA = share / vA if vA > 0 else 0.0
        wB = (1 - share) / vB if vB > 0 else 0.0
        R = wA * a + wB * b
        info = metrics.dd_matched_size(R.to_numpy(), dd_budget, account, daily_cap)
        S = info["dollar_per_r"]
        return {
            "share": float(share), "w_a": float(wA), "w_b": float(wB),
            "dollar_per_r": float(S), "binding": info["binding"],
            "annual": float(R.sum() * S / yrs / account),
            "max_dd_pct": float(info["max_dd_r"] * S / account),
            "worst_day_pct": float(-R.min() * S / account),
        }

    rows = [_alloc(float(s)) for s in grid]
    table = pd.DataFrame(rows)
    best = max(rows, key=lambda r: r["annual"])
    corr = correlation({"A": book_a, "B": book_b})
    out = {
        "table": table,
        "best": best,
        "best_share": best["share"],
        "risk_parity": _alloc(0.5),
        "correlation": float(corr.loc["A", "B"]),
    }

    if cut is not None:
        cut = pd.Timestamp(cut)
        ism, oom = M.index < cut, M.index >= cut
        vA_is, vB_is = a[ism].std(), b[ism].std()
        wA_is = 0.5 / vA_is if vA_is > 0 else 0.0
        wB_is = 0.5 / vB_is if vB_is > 0 else 0.0
        portR = wA_is * a + wB_is * b
        info = metrics.dd_matched_size(portR[ism].to_numpy(), dd_budget, account, daily_cap)
        S = info["dollar_per_r"]
        out["oos"] = {
            "dollar_per_r": float(S),
            "is_annual": float(portR[ism].sum() * S / _years(M.index[ism]) / account),
            "oos_annual": float(portR[oom].sum() * S / _years(M.index[oom]) / account),
            "is_sharpe": metrics.sharpe(portR[ism].to_numpy()),
            "oos_sharpe": metrics.sharpe(portR[oom].to_numpy()),
            "oos_max_dd_pct": float(
                metrics.max_drawdown(portR[oom].cumsum().to_numpy()) * S / account),
        }
    return out
