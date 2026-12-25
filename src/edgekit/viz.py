"""Chart vocabulary for backtest results — matplotlib (Agg), base64-inlined.

Every research report in the repo re-derived the same handful of pictures: an
equity curve, an underwater drawdown, a RdYlGn monthly heatmap, a Monte-Carlo
percentile fan, green/red monthly bars, a yearly bar, an R histogram, a
correlation grid, candles. This is the one honest home for them, ported faithfully
from ``run_reports_suite.py`` (light theme, ``heat_img``, block-bootstrap fan),
``run_brightfunded_report.py`` (dark ``#0d1117`` theme, iid-bootstrap 2-band fan),
``run_best_report.py`` (underwater fill, yearly bars) and
``plot_detector_spotcheck.py`` (``draw_candles``).

matplotlib is an optional dependency: it is imported *inside* functions so
``import edgekit`` never drags it in. If it is missing you get a clear pointer to
``pip install edgekit[viz]``.

Charts consume the canonical trade frame (columns ``date`` + ``r`` + ``dir``); the
series they need are derived by :func:`trades_to_daily` / :func:`trades_to_monthly`.

Every chart shares one quiet house style (:func:`_style`): despined top/right, thin
theme-border spines, muted ticks + labels, hairline dashed y-only gridlines, a
semibold left-aligned title and a soft themed legend. Series colours come from a
per-theme ``palette``; dollar/return axes get thousands/percent tick formatting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---- themes -----------------------------------------------------------------
# Exact hexes from the source reports: dark = GitHub-dark (brightfunded);
# light = the reports-suite blue-accent print theme. ``palette`` is an ordered set
# of harmonious series colours (used by multi-series/stacked charts); ``grid`` is
# the hairline gridline colour.
THEMES = {
    "dark": {
        "bg": "#0d1117", "text": "#e6edf3", "card": "#161b22", "border": "#283242",
        "heading": "#9fb3c8", "muted": "#8b98a5", "green": "#3fb950", "red": "#f85149",
        "blue": "#2457d6", "gold": "#b8860b",
        "grid": "#232c3a",
        "palette": ["#58a6ff", "#3fb950", "#d29922", "#f85149", "#bc8cff", "#39c5cf"],
    },
    "light": {
        "bg": "#ffffff", "text": "#1a1a1a", "card": "#f6f8fb", "border": "#dddddd",
        "heading": "#1a3d6d", "muted": "#555555", "green": "#27ae60", "red": "#c0392b",
        "blue": "#1a3d6d", "gold": "#b8860b",
        "grid": "#e6ebf2",
        "palette": ["#1f6feb", "#27ae60", "#c99a2e", "#c0392b", "#8e44ad", "#16a085"],
    },
}

_MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _plt():
    """Import matplotlib with the Agg backend, or raise a helpful ImportError."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        matplotlib.rcParams["text.parse_math"] = False
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover - exercised only without mpl
        raise ImportError(
            "edgekit.viz needs matplotlib; install it with `pip install edgekit[viz]`"
        ) from e
    return plt


def theme(name: str = "dark") -> dict:
    """Look up a theme dict by name (``'dark'`` | ``'light'``)."""
    return THEMES[name]


def _palette(th: dict) -> list:
    """The theme's ordered series palette, with a sane fallback for custom themes."""
    return th.get("palette") or [th["blue"], th["green"], th["gold"], th["red"],
                                 th["heading"], th["muted"]]


# ---- tick formatting helpers ------------------------------------------------
def _fmt_thousands(ax, axis: str = "y") -> None:
    """Comma-group an axis (12,000) — for dollar/level axes."""
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _p: f"{v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def _fmt_percent(ax, axis: str = "y", decimals: int = 0) -> None:
    """Render an axis as percent (values are fractions, e.g. 0.12 → 12%)."""
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _p: f"{v * 100:.{decimals}f}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def _maybe_thousands(ax, values, axis: str = "y") -> None:
    """Apply thousands formatting only when the magnitudes warrant it (dollar-scale)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) and np.nanmax(np.abs(v)) >= 1000:
        _fmt_thousands(ax, axis)


def _style(fig, ax, th: dict) -> None:
    """Paint a figure/axes in the house style so charts sit inside a report seamlessly.

    Despines top/right, thins the remaining spines to the theme border, mutes ticks and
    axis labels, draws hairline dashed y-only gridlines, left-aligns a semibold title and
    softens any legend frame. Accepts a single axes or a collection.
    """
    fig.patch.set_facecolor(th["bg"])
    grid_c = th.get("grid", th["border"])
    axes = ax if isinstance(ax, (list, tuple, np.ndarray)) else [ax]
    for a in np.ravel(axes):
        a.set_facecolor(th["bg"])
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        for side in ("left", "bottom"):
            sp = a.spines[side]
            sp.set_color(th["border"])
            sp.set_linewidth(0.8)
        a.tick_params(colors=th["muted"], labelsize=8, length=3, width=0.8)
        a.xaxis.label.set_color(th["muted"])
        a.yaxis.label.set_color(th["muted"])
        a.xaxis.label.set_size(9)
        a.yaxis.label.set_size(9)
        ttl = a.get_title(loc="center") or a.get_title(loc="left")
        if ttl:
            a.set_title("")  # clear the default centre title before re-placing it left
            a.set_title(ttl, loc="left", pad=10, color=th["text"],
                        fontsize=11, fontweight="bold")
        a.set_axisbelow(True)
        a.grid(False)
        a.grid(True, axis="y", color=grid_c, linestyle="--", linewidth=0.6, alpha=0.45)
        leg = a.get_legend()
        if leg is not None:
            fr = leg.get_frame()
            fr.set_facecolor(th["card"])
            fr.set_edgecolor(th["border"])
            fr.set_linewidth(0.6)
            fr.set_alpha(0.92)
            for t in leg.get_texts():
                t.set_color(th["text"])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # tight_layout is best-effort cosmetics
        try:
            fig.tight_layout()
        except Exception:  # pragma: no cover
            pass


def _style_cbar(cbar, th: dict) -> None:
    """Slim, theme-muted colorbar styling."""
    cbar.outline.set_edgecolor(th["border"])
    cbar.outline.set_linewidth(0.6)
    cbar.ax.tick_params(colors=th["muted"], labelsize=7, length=2, width=0.6)


def _gradient_fill(ax, x, y, color, alpha: float = 0.28):
    """Soft vertical gradient under a line (transparent at the baseline → ``color`` at top).

    Falls back to a flat translucent fill on any incompatibility so it is always safe.
    """
    try:
        import matplotlib.colors as mcolors
        import matplotlib.dates as mdates
        from matplotlib.patches import Polygon
        y = np.asarray(y, float)
        xv = np.asarray(x)
        xn = mdates.date2num(xv) if np.issubdtype(xv.dtype, np.datetime64) \
            else xv.astype(float)
        ymin, ymax = float(np.nanmin(y)), float(np.nanmax(y))
        if not (np.isfinite(ymin) and np.isfinite(ymax)) or ymin == ymax:
            raise ValueError("degenerate range")
        rgb = mcolors.to_rgb(color)
        grad = np.empty((256, 1, 4))
        grad[..., :3] = rgb
        grad[..., 3] = np.linspace(0.0, alpha, 256).reshape(-1, 1)
        im = ax.imshow(grad, aspect="auto", origin="lower",
                       extent=[xn.min(), xn.max(), ymin, ymax], zorder=1)
        verts = np.column_stack([np.concatenate([xn, xn[::-1]]),
                                 np.concatenate([y, np.full_like(y, ymin)])])
        clip = Polygon(verts, closed=True, facecolor="none", edgecolor="none")
        ax.add_patch(clip)
        im.set_clip_path(clip)
        return im
    except Exception:  # pragma: no cover - cosmetics only, never fatal
        yb = np.asarray(y, float)
        base = float(np.nanmin(yb)) if np.isfinite(yb).any() else 0.0
        ax.fill_between(x, yb, base, color=color, alpha=alpha * 0.6, lw=0)
        return None


# ---- base64 -----------------------------------------------------------------
def fig_to_base64(fig, dpi: int = 95) -> str:
    """Render a figure to a base64 PNG string and close it (the repo-wide ``png()``)."""
    import base64
    import io
    plt = _plt()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


# ---- series helpers ---------------------------------------------------------
def trades_to_daily(trades: pd.DataFrame, account: float | None = None) -> pd.Series:
    """Trade frame (``date`` + ``r``) → daily series on a gap-filled calendar.

    Returns net R per calendar day (0 on untraded days). If ``account`` is given
    it is treated as dollars-per-R and the series is scaled to dollars — the input
    the dollar reports (ledger/Monte-Carlo) consume.
    """
    df = pd.DataFrame(trades)
    d = pd.to_datetime(df["date"]).dt.normalize()
    daily = pd.Series(np.asarray(df["r"], float), index=d).groupby(level=0).sum()
    if len(daily):
        cal = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
        daily = daily.reindex(cal, fill_value=0.0)
    if account is not None:
        daily = daily * account
    return daily


def trades_to_monthly(trades: pd.DataFrame, account: float | None = None) -> pd.Series:
    """Trade frame → month-end summed series (R, or dollars if ``account`` given)."""
    return trades_to_daily(trades, account).resample("ME").sum()


# ---- axes-level charts ------------------------------------------------------
def equity_curve(ax, eq, label: str | None = None, color: str | None = None):
    """Plot a cumulative equity curve on ``ax`` (pass a cumsum/level series)."""
    eq = pd.Series(eq)
    c = color or _palette(THEMES["dark"])[0]
    y = eq.to_numpy()
    ax.plot(eq.index, y, lw=1.8, color=c, label=label, solid_capstyle="round")
    ax.margins(x=0)
    _maybe_thousands(ax, y)
    if label:
        ax.legend(fontsize=8)
    return ax


def drawdown(ax, eq, cap: float | None = None, color: str | None = None):
    """Underwater plot: shade peak-to-trough drawdown of an equity curve.

    ``cap`` (in the curve's units, e.g. 0.10 for a 10% prop limit) draws the hard
    line. Mirrors the ``fill_between(-dd, 0)`` underwater chart in the reports.
    """
    eq = pd.Series(eq)
    dd = eq.cummax() - eq
    c = color or THEMES["dark"]["red"]
    under = -dd.to_numpy()
    ax.fill_between(eq.index, under, 0, color=c, alpha=.28, lw=0)
    ax.plot(eq.index, under, color=c, lw=1.0)
    if cap is not None:
        ax.axhline(-cap, ls="--", color=THEMES["dark"]["muted"], lw=.9)
    ax.margins(x=0)
    ax.set_title(f"Drawdown (max {dd.max():.2f})")
    return ax


def monthly_bars(ax, monthly, green=None, red=None):
    """Green/red monthly-P&L bars (brightfunded ``ax[0,0]``)."""
    s = pd.Series(monthly)
    v = s.to_numpy()
    g, r = green or THEMES["dark"]["green"], red or THEMES["dark"]["red"]
    ax.bar(range(len(v)), v, color=[g if x >= 0 else r for x in v], width=.82, linewidth=0)
    step = max(1, len(v) // 12)
    ax.set_xticks(range(0, len(v), step))
    ax.set_xticklabels([str(s.index[i]) for i in range(0, len(v), step)],
                       rotation=45, fontsize=7)
    _maybe_thousands(ax, v)
    ax.set_title(f"Monthly P&L — {(v > 0).mean():.0%} green, avg {np.mean(v):,.2f}")
    return ax


def yearly_bars(ax, yearly, color=None):
    """Yearly return bars (best-report ``ax[1,0]``), green/red by sign."""
    s = pd.Series(yearly)
    x = np.arange(len(s))
    v = s.to_numpy()
    if color is None:
        colors = [THEMES["dark"]["green"] if y >= 0 else THEMES["dark"]["red"] for y in v]
    else:
        colors = color
    ax.bar(x, v, color=colors, width=.72, linewidth=0)
    ax.set_xticks(x)
    ax.set_xticklabels(list(s.index))
    _maybe_thousands(ax, v)
    ax.set_title("Yearly return")
    return ax


def r_histogram(ax, r, color=None):
    """Histogram of per-trade R-multiples with a zero reference line."""
    r = np.asarray(r, float)
    c = color or _palette(THEMES["dark"])[0]
    ax.hist(r, bins=40, color=c, alpha=.8, edgecolor=THEMES["dark"]["bg"], linewidth=.4)
    ax.axvline(0, color=THEMES["dark"]["muted"], lw=1)
    ax.axvline(r.mean(), color=THEMES["dark"]["green"], ls="--", lw=1.3,
               label=f"mean {r.mean():+.2f}R")
    ax.set_title("Per-trade R distribution")
    ax.legend(fontsize=8)
    return ax


def draw_candles(ax, seg: pd.DataFrame, up=None, down=None):
    """OHLC candles: wicks via vlines, bodies via bars (ported from spotcheck)."""
    up = up or THEMES["dark"]["green"]
    down = down or THEMES["dark"]["red"]
    x = np.arange(len(seg))
    rising = seg["close"].to_numpy() >= seg["open"].to_numpy()
    ax.vlines(x, seg["low"], seg["high"], color=THEMES["dark"]["muted"], lw=0.8, zorder=2)
    ax.bar(x, (seg["close"] - seg["open"]).abs(),
           bottom=seg[["open", "close"]].min(axis=1),
           width=0.7, color=np.where(rising, up, down), zorder=3, linewidth=0)
    return ax


def rolling_metrics(ax, daily_r, window: int = 63, metric: str = "sharpe"):
    """Rolling {sharpe|pf|win} over a daily-R series — is the edge stable or fading?

    ``metric``: ``"sharpe"`` (annualised, 252d), ``"pf"`` (gross win / gross loss) or
    ``"win"`` (fraction of positive days). A flat-ish line = a durable edge; a curve
    that decays to zero after the design window is the classic overfit signature.
    """
    s = pd.Series(daily_r).astype(float)
    th = THEMES["dark"]
    metric = metric.lower()
    if metric == "sharpe":
        m = s.rolling(window).mean()
        sd = s.rolling(window).std()
        y = (m / sd * np.sqrt(252.0)).where(sd > 0)
        lbl = f"rolling Sharpe ({window}d)"
    elif metric == "pf":
        gw = s.clip(lower=0).rolling(window).sum()
        gl = (-s.clip(upper=0)).rolling(window).sum()
        y = (gw / gl.where(gl > 0)).clip(upper=10)
        lbl = f"rolling PF ({window}d)"
        ax.axhline(1.0, color=th["muted"], lw=.9, ls="--")
    elif metric == "win":
        y = (s > 0).rolling(window).mean()
        lbl = f"rolling win-rate ({window}d)"
        ax.axhline(0.5, color=th["muted"], lw=.9, ls="--")
    else:
        raise ValueError(f"metric must be sharpe|pf|win, got {metric!r}")
    ax.plot(s.index, y.to_numpy(), lw=1.6, color=_palette(th)[0])
    ax.margins(x=0)
    ax.set_title(lbl)
    return ax


def return_distribution(ax, r, theme: str = "dark"):
    """Histogram of per-trade R with a fitted-normal overlay + 5% VaR/CVaR lines.

    The normal overlay makes the fat left tail obvious; VaR(5%) is the 5th percentile,
    CVaR the mean of the worst 5%. Skew & excess-kurtosis go in the title — trend edges
    are right-skewed & fat-tailed and a symmetric normal badly understates the tails.
    """
    th = THEMES[theme]
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    ax.hist(r, bins=40, density=True, color=_palette(th)[0], alpha=.65,
            edgecolor=th["bg"], linewidth=.4)
    mu, sd = float(r.mean()), float(r.std())
    if sd > 0:
        xs = np.linspace(r.min(), r.max(), 200)
        pdf = np.exp(-((xs - mu) ** 2) / (2 * sd * sd)) / (sd * np.sqrt(2 * np.pi))
        ax.plot(xs, pdf, color=th["gold"], lw=1.6, label="normal fit")
    var = float(np.percentile(r, 5))
    tail = r[r <= var]
    cvar = float(tail.mean()) if len(tail) else var
    ax.axvline(var, color=th["red"], ls="--", lw=1.2, label=f"VaR5 {var:+.2f}R")
    ax.axvline(cvar, color=th["red"], ls=":", lw=1.4, label=f"CVaR5 {cvar:+.2f}R")
    z = (r - mu) / sd if sd > 0 else np.zeros_like(r)
    skew = float((z ** 3).mean())
    exkurt = float((z ** 4).mean() - 3.0)
    ax.set_title(f"Return dist — skew {skew:+.2f}, exc-kurt {exkurt:+.2f}")
    ax.legend(fontsize=7)
    return ax


def trade_scatter(ax, trades: pd.DataFrame):
    """Per-trade R (y) vs holding period in bars (x), green wins / red losses.

    Reveals whether the edge lives in quick scalps or long holds, and whether losers
    cluster at a particular horizon. Uses only ``r`` + ``bars_held``.
    """
    df = pd.DataFrame(trades)
    r = np.asarray(df["r"], float)
    x = np.asarray(df["bars_held"], float) if "bars_held" in df else np.arange(len(df))
    colors = np.where(r >= 0, THEMES["dark"]["green"], THEMES["dark"]["red"])
    ax.scatter(x, r, s=20, c=colors, alpha=.75, edgecolors="none")
    ax.axhline(0, color=THEMES["dark"]["muted"], lw=.9)
    ax.set_xlabel("bars held")
    ax.set_ylabel("R")
    ax.set_title("R vs holding period")
    return ax


def contribution_bars(ax, trades: pd.DataFrame, by: str = "tag"):
    """Total R grouped by the ``tag`` column, horizontal bars (green/red by sign).

    Which sleeve / instrument / setup actually paid? A book that leans on one tag is
    less robust than one whose P&L is spread. Falls back to a single ``all`` bucket if
    the grouping column is absent.
    """
    df = pd.DataFrame(trades)
    key = df[by] if by in df.columns else pd.Series(["all"] * len(df), index=df.index)
    grp = pd.Series(np.asarray(df["r"], float), index=df.index).groupby(key).sum()
    grp = grp.sort_values()
    y = np.arange(len(grp))
    v = grp.to_numpy()
    colors = [THEMES["dark"]["green"] if x >= 0 else THEMES["dark"]["red"] for x in v]
    ax.barh(y, v, color=colors, linewidth=0)
    ax.set_yticks(y)
    ax.set_yticklabels([str(i) for i in grp.index], fontsize=8)
    ax.axvline(0, color=THEMES["dark"]["muted"], lw=.9)
    ax.grid(False)
    ax.set_title(f"Total R by {by}")
    return ax


def seasonality(ax, trades: pd.DataFrame, by: str = "month"):
    """Mean R by calendar month (``by="month"``) or weekday (``by="dow"``), green/red.

    A crude look for calendar effects. Sparse cells are noisy — read it as colour, not
    signal, unless a bucket has many trades.
    """
    df = pd.DataFrame(trades)
    d = pd.to_datetime(df["date"])
    r = pd.Series(np.asarray(df["r"], float))
    if by == "dow":
        grp = r.groupby(d.dt.dayofweek.to_numpy()).mean().reindex(range(7))
        labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    else:
        grp = r.groupby(d.dt.month.to_numpy()).mean().reindex(range(1, 13))
        labels = _MON
    v = grp.to_numpy(dtype=float)
    colors = [THEMES["dark"]["green"] if (x >= 0 or np.isnan(x)) else THEMES["dark"]["red"]
              for x in v]
    ax.bar(range(len(v)), np.nan_to_num(v), color=colors, width=.82, linewidth=0)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8, rotation=45)
    ax.axhline(0, color=THEMES["dark"]["muted"], lw=.9)
    ax.set_title(f"Mean R by {by}")
    return ax


def qq_plot(ax, r):
    """Sample quantiles vs standard-normal quantiles, with a mean/std reference line.

    Points bowing below the line on the left = a fatter-than-normal loss tail. Uses the
    stdlib normal inverse-CDF so no scipy dependency.
    """
    from statistics import NormalDist
    th = THEMES["dark"]
    r = np.asarray(r, float)
    r = np.sort(r[np.isfinite(r)])
    n = len(r)
    nd = NormalDist()
    theo = np.array([nd.inv_cdf((i + 0.5) / n) for i in range(n)]) if n else np.array([])
    ax.scatter(theo, r, s=16, c=_palette(th)[0], alpha=.75, edgecolors="none")
    if n:
        mu, sd = float(r.mean()), float(r.std())
        ax.plot(theo, mu + sd * theo, color=th["red"], lw=1.3, label="normal ref")
        ax.legend(fontsize=8)
    ax.set_xlabel("theoretical quantiles")
    ax.set_ylabel("sample quantiles")
    ax.set_title("Normal Q-Q")
    return ax


def cost_sensitivity(ax, stress: dict):
    """PF (left axis) & EV-R (right axis) vs cost multiplier — the cost-stress picture.

    ``stress`` is what :func:`edgekit.costs.cost_stress` returns fed ``trade_stats``:
    ``{mult: {"pf":.., "ev_r":..}}``. A real edge degrades gracefully and holds PF>1 at
    2–3x; a fake one collapses. The PF=1 breakeven line is drawn.
    """
    th = THEMES["dark"]
    mults = sorted(stress)
    pf = [stress[m].get("pf", np.nan) for m in mults]
    ev = [stress[m].get("ev_r", np.nan) for m in mults]
    ax.plot(mults, pf, "-o", color=_palette(th)[0], lw=1.6, mfc=_palette(th)[0],
            mec=th["bg"], ms=6, label="PF")
    ax.axhline(1.0, color=th["muted"], lw=.9, ls="--")
    ax.set_xlabel("cost multiplier")
    ax.set_ylabel("PF")
    ax.set_title("Cost sensitivity")
    ax2 = ax.twinx()
    ax2.plot(mults, ev, "-s", color=th["gold"], lw=1.6, mfc=th["gold"],
             mec=th["bg"], ms=6, label="EV (R)")
    ax2.set_ylabel("EV (R)")
    ax2.tick_params(colors=th["muted"], labelsize=8)
    ax2.yaxis.label.set_color(th["muted"])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(th["border"])
    ax2.grid(False)
    lines = ax.get_lines()[:1] + ax2.get_lines()[:1]
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=8)
    return ax


def regime_bars(ax, regime_df, metric: str = "ev_r"):
    """Bar a chosen metric per year, green/red — is the edge spread across regimes?

    ``regime_df`` is what :func:`edgekit.validation.regime_by_year` returns (index=year,
    columns n/ev/win/pf/total_r). ``metric`` accepts either the column name or an ``_r``
    alias (``"ev_r"``→``ev``, ``"total_r"``→``total_r``). One-good-year edges are fragile.
    """
    df = pd.DataFrame(regime_df)
    if metric in df.columns:
        col = metric
    elif metric.replace("_r", "") in df.columns:
        col = metric.replace("_r", "")
    else:
        col = df.columns[0]
    v = np.asarray(df[col], float)
    x = np.arange(len(df))
    colors = [THEMES["dark"]["green"] if y >= 0 else THEMES["dark"]["red"] for y in v]
    ax.bar(x, v, color=colors, width=.72, linewidth=0)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in df.index], rotation=45, fontsize=8)
    ax.axhline(0, color=THEMES["dark"]["muted"], lw=.9)
    ax.set_title(f"{col} by year")
    return ax


def trade_overlay(ax, trades: pd.DataFrame):
    """Overlay entry markers on a price/candle axes — ▲ long / ▼ short, coloured by R.

    Lean by design: positional x (one mark per trade in sequence), y = entry price.
    """
    df = pd.DataFrame(trades)
    x = np.arange(len(df))
    r = np.asarray(df["r"], float) if "r" in df else np.zeros(len(df))
    dirs = np.asarray(df["dir"], float) if "dir" in df else np.ones(len(df))
    y = np.asarray(df["entry"], float) if "entry" in df else np.cumsum(r)
    colors = np.where(r >= 0, THEMES["dark"]["green"], THEMES["dark"]["red"])
    long_m, short_m = dirs > 0, dirs <= 0
    for mask, marker in ((long_m, "^"), (short_m, "v")):
        if mask.any():
            ax.scatter(x[mask], y[mask], marker=marker, s=42,
                       c=colors[mask], zorder=6, edgecolors=THEMES["dark"]["bg"],
                       linewidths=.4)
    return ax


# ---- figure-level charts ----------------------------------------------------
def monthly_heatmap(monthly_returns, theme: str = "dark", title: str = "Monthly return"):
    """Year × month RdYlGn heatmap of monthly returns → Figure (ported ``heat_img``).

    Accepts a Series indexed by month (DatetimeIndex or PeriodIndex). Diverging colours
    centred at 0, hairline cell borders and a slim themed colorbar.
    """
    plt = _plt()
    th = THEMES[theme]
    s = pd.Series(monthly_returns)
    idx = s.index.to_timestamp() if isinstance(s.index, pd.PeriodIndex) \
        else pd.DatetimeIndex(s.index)
    df = pd.DataFrame({"y": idx.year, "m": idx.month, "r": s.to_numpy()})
    piv = df.pivot_table(index="y", columns="m", values="r").reindex(columns=range(1, 13))
    vals = piv.to_numpy(dtype=float)
    vmax = np.nanmax(np.abs(vals)) if np.isfinite(vals).any() else 1.0
    vmax = vmax or 1.0
    fig, ax = plt.subplots(figsize=(11, 0.9 + 0.45 * max(len(piv), 1)))
    im = ax.imshow(vals, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(12))
    ax.set_xticklabels(_MON, fontsize=8)
    ax.set_yticks(range(len(piv)))
    ax.set_yticklabels(list(piv.index), fontsize=8)
    for i in range(len(piv)):
        for jc in range(12):
            v = vals[i, jc]
            if not np.isnan(v):
                tc = "#f5f5f5" if abs(v) / vmax > 0.6 else "#101418"
                ax.text(jc, i, f"{v:+.1f}", ha="center", va="center", fontsize=7, color=tc)
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.012)
    _style_cbar(cbar, th)
    _style(fig, ax, th)
    # hairline cell borders drawn ON TOP of the image (bg-coloured seams)
    ax.set_axisbelow(False)
    ax.grid(False)
    ax.set_xticks(np.arange(-.5, 12, 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(piv), 1), minor=True)
    ax.grid(True, which="minor", color=th["bg"], linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    return fig


def equity_with_drawdown(eq, theme: str = "dark", title: str = "Equity"):
    """Two stacked shared-x panels → Figure: equity curve on top, underwater below.

    The single most-read backtest picture. ``eq`` is a cumulative level series (cumsum
    R, or dollars). The equity line gets a soft gradient fill; the bottom panel is a red
    underwater ``fill_between(-drawdown, 0)`` so the pain is read at the same x as the gains.
    """
    plt = _plt()
    th = THEMES[theme]
    eq = pd.Series(eq).astype(float)
    dd = eq.cummax() - eq
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True,
                                   gridspec_kw={"height_ratios": [2.4, 1]})
    x = eq.index
    y = eq.to_numpy()
    c = _palette(th)[0]
    ax0.plot(x, y, lw=1.8, color=c, zorder=3, solid_capstyle="round")
    _gradient_fill(ax0, x, y, c, alpha=.30)
    ax0.margins(x=0)
    ax0.set_title(title)
    _maybe_thousands(ax0, y)
    under = -dd.to_numpy()
    ax1.fill_between(x, under, 0, color=th["red"], alpha=.30, lw=0)
    ax1.plot(x, under, color=th["red"], lw=1.0)
    ax1.margins(x=0)
    ax1.set_title(f"Drawdown (max {dd.max():.2f})")
    _maybe_thousands(ax1, under)
    _style(fig, (ax0, ax1), th)
    return fig


def allocation_area(weights, theme: str = "dark", title: str = "Allocation"):
    """Stacked area of a weights DataFrame (rows=time, cols=assets) over time → Figure.

    How the book's capital shifts across sleeves through the sample. Columns stack in
    frame order, coloured from the theme palette; the legend names the assets.
    """
    plt = _plt()
    th = THEMES[theme]
    w = pd.DataFrame(weights)
    cols = list(w.columns)
    palette = _palette(th)
    colors = [palette[i % len(palette)] for i in range(len(cols))]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.stackplot(w.index, [w[c].to_numpy(dtype=float) for c in cols],
                 labels=[str(c) for c in cols], colors=colors, alpha=.9,
                 edgecolor=th["bg"], linewidth=.4)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left", ncol=max(1, len(cols) // 3))
    ax.margins(x=0, y=0)
    _style(fig, ax, th)
    return fig


def rolling_correlation(book_a, book_b, window: int = 63, theme: str = "dark"):
    """Rolling correlation of two daily-R series → Figure (diversification check).

    Two books that look uncorrelated on average can lock together in a crisis. Aligns on
    the shared index before rolling. The zero line is drawn.
    """
    plt = _plt()
    th = THEMES[theme]
    a, b = pd.Series(book_a).astype(float), pd.Series(book_b).astype(float)
    joined = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    rc = joined["a"].rolling(window).corr(joined["b"])
    c = _palette(th)[0]
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.plot(rc.index, rc.to_numpy(), lw=1.6, color=c)
    ax.fill_between(rc.index, rc.to_numpy(), 0, color=c, alpha=.12, lw=0)
    ax.axhline(0, color=th["muted"], lw=.9, ls="--")
    ax.set_ylim(-1, 1)
    ax.margins(x=0)
    ax.set_title(f"Rolling correlation ({window}d)")
    _style(fig, ax, th)
    return fig


def mc_terminal_hist(paths_or_terminal, theme: str = "dark",
                     title: str = "Terminal P&L"):
    """Histogram of Monte-Carlo terminal outcomes → Figure, with 5th/median/95th lines.

    Accepts an ``(n_sims, horizon)`` paths array (terminals = last column) OR a 1-D
    array of terminal values. The percentile lines frame the realistic outcome band —
    plan around the 5th, not the median.
    """
    plt = _plt()
    th = THEMES[theme]
    arr = np.asarray(paths_or_terminal, float)
    term = arr[:, -1] if arr.ndim == 2 else arr.ravel()
    p5, p50, p95 = np.percentile(term, [5, 50, 95])
    c = _palette(th)[0]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.hist(term, bins=50, color=c, alpha=.55, edgecolor=c, linewidth=.5)
    top = ax.get_ylim()[1]
    for val, cc, lab in ((p5, th["red"], f"5th {p5:,.1f}"),
                         (p50, th["gold"], f"median {p50:,.1f}"),
                         (p95, th["green"], f"95th {p95:,.1f}")):
        ax.axvline(val, color=cc, ls="--", lw=1.3, label=lab)
        ax.text(val, top * 0.98, f" {val:,.0f}", color=cc, fontsize=7,
                va="top", ha="left", rotation=90)
    _maybe_thousands(ax, term, axis="x")
    ax.set_title(title)
    ax.legend(fontsize=8)
    _style(fig, ax, th)
    return fig


def permutation_hist(null_stats, real_stat, theme: str = "dark",
                     title: str = "Permutation null"):
    """Null-distribution histogram with the real stat as a line + p-value → Figure.

    The Masters permutation picture: ``p = (#{null >= real} + 1) / (N + 1)``. If the real
    stat sits deep in the right tail (p<0.01) the edge is unlikely to be luck; if it sits
    inside the null cloud it is noise.
    """
    plt = _plt()
    th = THEMES[theme]
    null = np.asarray(null_stats, float)
    null = null[np.isfinite(null)]
    n = len(null)
    p = (int((null >= real_stat).sum()) + 1) / (n + 1)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.hist(null, bins=40, color=th["muted"], alpha=.55, edgecolor=th["bg"],
            linewidth=.4, label="null")
    ax.axvline(real_stat, color=th["green"], lw=2.0, label=f"real {real_stat:.3f}")
    ax.set_title(f"{title} — p = {p:.4f}")
    ax.legend(fontsize=8)
    _style(fig, ax, th)
    return fig


def save_png(fig, path, dpi: int = 115):
    """Write a figure to ``path`` (tight bbox, theme facecolor kept) and close it.

    Returns the :class:`~pathlib.Path`. The disk twin of :func:`fig_to_base64` for when
    a report wants a real PNG on disk rather than an inline data-URI.
    """
    from pathlib import Path
    plt = _plt()
    p = Path(path)
    fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return p


def mc_fan(paths, actual=None, theme: str = "dark", title: str = "Monte-Carlo fan",
           target: float | None = None, terminal_hist: bool = False):
    """Percentile fan of simulated equity paths → Figure — the headline picture.

    ``paths`` is an ``(n_sims, horizon)`` ndarray of equity paths. Draws graduated
    translucent 5–95% and 25–75% bands, a crisp median line, an optionally distinct
    ``actual`` path (1-D), and annotates the terminal 5th / median / 95th values at the
    right edge.

    Optional keywords (both default to the original single-panel behaviour):

    * ``target`` — draw a subtle horizontal reference line (a goal / ruin level).
    * ``terminal_hist`` — append a slim right-side marginal histogram of the terminal
      values, sharing the y-axis (the professional "cone + terminal distribution" look).
    """
    plt = _plt()
    th = THEMES[theme]
    paths = np.asarray(paths, float)
    pc = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    x = np.arange(paths.shape[1])
    base = _palette(th)[0]
    if terminal_hist:
        fig, (ax, axh) = plt.subplots(
            1, 2, figsize=(11, 3.8), sharey=True,
            gridspec_kw={"width_ratios": [4.4, 1], "wspace": 0.04})
    else:
        fig, ax = plt.subplots(figsize=(11, 3.8))
        axh = None
    ax.fill_between(x, pc[0], pc[4], color=base, alpha=.12, lw=0, label="5–95%")
    ax.fill_between(x, pc[1], pc[3], color=base, alpha=.26, lw=0, label="25–75%")
    ax.plot(x, pc[2], color=base, lw=2.0, label="median", solid_capstyle="round", zorder=5)
    if target is not None:
        ax.axhline(target, color=th["muted"], ls=(0, (5, 4)), lw=1.0, alpha=.85, zorder=2)
        ax.annotate(f"target {target:,.0f}", xy=(0, target), xytext=(2, 3),
                    textcoords="offset points", fontsize=7.5, color=th["muted"],
                    va="bottom", ha="left")
    if actual is not None:
        a = np.asarray(actual, float)
        ax.plot(np.arange(len(a)), a, color=th["green"], lw=1.9, label="actual",
                zorder=6, solid_capstyle="round")
    xr = float(x[-1]) if len(x) else 0.0
    term_pcts = ((pc[4][-1], th["green"]), (pc[2][-1], base), (pc[0][-1], th["red"]))
    if axh is None:
        # single panel: annotate the terminal values just past the right edge
        for val, c in term_pcts:
            ax.annotate(f"{val:,.0f}", xy=(xr, val), xytext=(7, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=8,
                        color=c, fontweight="bold", annotation_clip=False, zorder=7)
    ax.set_title(title)
    ax.margins(x=0)
    _maybe_thousands(ax, pc.ravel())
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    if axh is not None:
        # the marginal panel carries the terminal distribution + its own value labels
        term = paths[:, -1]
        axh.hist(term, bins=40, orientation="horizontal", color=base, alpha=.45,
                 edgecolor=base, linewidth=.4)
        for val, c in term_pcts:
            axh.axhline(val, color=c, lw=1.1, alpha=.9)
            axh.annotate(f"{val:,.0f}", xy=(1, val), xycoords=("axes fraction", "data"),
                         xytext=(4, 0), textcoords="offset points", va="center",
                         ha="left", fontsize=7.5, color=c, fontweight="bold",
                         annotation_clip=False, zorder=7)
        axh.set_title("Terminal")
    _style(fig, (ax, axh) if axh is not None else ax, th)
    if axh is not None:
        axh.grid(False)
        axh.tick_params(labelleft=False, left=False)
        axh.spines["left"].set_visible(False)
        axh.set_xticks([])
        axh.set_xlabel("")
    return fig


def corr_heatmap(corr, theme: str = "dark", title: str = "Correlation"):
    """Correlation-matrix heatmap → Figure. ``corr`` is a square DataFrame.

    Diverging RdYlGn centred at 0, hairline cell borders and a slim themed colorbar.
    """
    plt = _plt()
    th = THEMES[theme]
    corr = pd.DataFrame(corr)
    vals = corr.to_numpy(dtype=float)
    labels = list(corr.columns)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(1.4 + 0.7 * n, 0.9 + 0.7 * n))
    im = ax.imshow(vals, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(n):
        for jc in range(n):
            v = vals[i, jc]
            tc = "#f5f5f5" if abs(v) > 0.6 else "#101418"
            ax.text(jc, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color=tc)
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    _style_cbar(cbar, th)
    _style(fig, ax, th)
    ax.set_axisbelow(False)
    ax.grid(False)
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(True, which="minor", color=th["bg"], linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    return fig


# ---- order flow and the order book ---------------------------------------------
def cvd_panel(bars, theme: str = "dark", title: str = "Price, delta and CVD", last: int | None = 300):
    """Three stacked panels -> Figure: candles, per-bar delta, cumulative volume delta.

    ``bars`` needs OHLC plus ``delta`` (or ``buy_volume`` and ``volume``). Green delta bars are net
    aggressive buying, red net selling. ``last`` keeps the newest bars so candles stay readable.
    """
    from .orderflow import delta as _delta
    plt = _plt()
    th = THEMES[theme]
    seg = bars.iloc[-last:] if last else bars
    d = _delta(seg)
    x = np.arange(len(seg))
    fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(11, 6.6), sharex=True,
                                     gridspec_kw={"height_ratios": [2.6, 1, 1.2]})
    draw_candles(a0, seg.reset_index(drop=True), up=th["green"], down=th["red"])
    a0.set_title(title)
    a1.bar(x, d, width=0.8, color=np.where(d >= 0, th["green"], th["red"]), lw=0)
    a1.axhline(0, color=th["border"], lw=0.8)
    a1.set_title("Delta (buy minus sell aggressor volume)")
    c = np.cumsum(d)
    a2.plot(x, c, color=_palette(th)[0], lw=1.5)
    _gradient_fill(a2, x, c, _palette(th)[0], alpha=.22)
    a2.set_title("Cumulative volume delta")
    step = max(1, len(seg) // 8)
    a2.set_xticks(x[::step])
    a2.set_xticklabels([pd.Timestamp(t).strftime("%m-%d %H:%M") for t in seg.index[::step]], fontsize=7)
    for a in (a0, a1, a2):
        a.margins(x=0.005)
    _style(fig, (a0, a1, a2), th)
    return fig


def footprint_chart(fp, theme: str = "dark", title: str = "Footprint", max_bars: int = 12, ratio: float = 3.0):
    """Footprint -> Figure: at every price of each bar, sell-aggressor volume on the left, buy-aggressor on the right.

    ``fp`` comes from :func:`edgekit.orderflow.footprint`. Cell shading is the cell's delta; diagonal
    imbalances
    (``ratio``) are printed bold. Only the last ``max_bars`` bars are drawn.
    """
    from .orderflow import footprint_imbalance
    plt = _plt()
    th = THEMES[theme]
    fi = footprint_imbalance(fp, ratio)
    bars_ = list(dict.fromkeys(fi.index.get_level_values(0)))[-max_bars:]
    fi = fi.loc[fi.index.get_level_values(0).isin(bars_)]
    prices = np.sort(fi.index.get_level_values(1).unique())
    tick = float(np.min(np.diff(prices))) if len(prices) > 1 else 1.0
    fig, ax = plt.subplots(figsize=(1.6 + 1.25 * len(bars_), min(11.0, 1.4 + 0.2 * len(prices))))
    top = float(np.abs(fi["delta"]).quantile(0.97)) or 1.0
    for bi, b in enumerate(bars_):
        cell = fi.xs(b, level=0)
        for p, r in cell.iterrows():
            a = min(1.0, abs(r["delta"]) / top) * 0.55
            ax.add_patch(plt.Rectangle((bi - 0.46, p - tick / 2), 0.92, tick, lw=0,
                                       color=th["green"] if r["delta"] >= 0 else th["red"], alpha=a))
            w = "bold" if r["imbalance"] != 0 else "normal"
            ax.text(bi - 0.04, p, f"{r['bid_volume']:.3g}", ha="right", va="center", fontsize=6.5,
                    color=th["red"] if r["imbalance"] < 0 else th["text"],
                    fontweight=w if r["imbalance"] < 0 else "normal")
            ax.text(bi + 0.04, p, f"{r['ask_volume']:.3g}", ha="left", va="center", fontsize=6.5,
                    color=th["green"] if r["imbalance"] > 0 else th["text"],
                    fontweight=w if r["imbalance"] > 0 else "normal")
        poc = cell["total"].idxmax()
        ax.add_patch(plt.Rectangle((bi - 0.46, poc - tick / 2), 0.92, tick, fill=False, lw=0.9, edgecolor=th["gold"]))
        ax.text(bi, prices[0] - tick * 1.4, f"{cell['delta'].sum():+.3g}", ha="center", va="center", fontsize=7,
                color=th["green"] if cell["delta"].sum() >= 0 else th["red"])
    ax.set_xlim(-0.6, len(bars_) - 0.4)
    ax.set_ylim(prices[0] - tick * 2.2, prices[-1] + tick)
    ax.set_xticks(range(len(bars_)))
    ax.set_xticklabels([pd.Timestamp(b).strftime("%H:%M") for b in bars_], fontsize=8)
    ax.set_title(f"{title}  (sell | buy, bar delta below, gold = most traded price)")
    _style(fig, ax, th)
    ax.grid(False)
    return fig


def volume_profile_chart(profile, theme: str = "dark", title: str = "Volume profile"):
    """Horizontal volume-by-price -> Figure, with the point of control and value area marked.

    ``profile`` is the dict from :func:`edgekit.orderflow.volume_profile`.
    """
    plt = _plt()
    th = THEMES[theme]
    s = profile["profile"]
    px = s.index.to_numpy(float)
    tick = float(np.min(np.diff(px))) if len(px) > 1 else 1.0
    inside = (px >= profile["val"]) & (px < profile["vah"])
    fig, ax = plt.subplots(figsize=(6.2, 6.4))
    ax.barh(px, s.to_numpy(), height=tick * 0.9, color=np.where(inside, _palette(th)[0], th["muted"]), alpha=.85, lw=0)
    ax.axhline(profile["poc"], color=th["gold"], lw=1.2, label=f"POC {profile['poc']:,.2f}")
    ax.axhline(profile["vah"], color=th["muted"], lw=0.8, ls="--", label=f"VAH {profile['vah']:,.2f}")
    ax.axhline(profile["val"], color=th["muted"], lw=0.8, ls="--", label=f"VAL {profile['val']:,.2f}")
    ax.set_title(title)
    ax.set_xlabel("volume")
    ax.legend(loc="lower right", fontsize=8)
    _style(fig, ax, th)
    return fig


def depth_chart(bids, asks, theme: str = "dark", title: str = "Order book depth"):
    """Cumulative resting size on each side of the mid -> Figure. Both sides are best-first [[price, size], ...]."""
    plt = _plt()
    th = THEMES[theme]
    b, a = np.asarray(bids, float).reshape(-1, 2), np.asarray(asks, float).reshape(-1, 2)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.step(b[:, 0], np.cumsum(b[:, 1]), where="post", color=th["green"], lw=1.4)
    ax.fill_between(b[:, 0], np.cumsum(b[:, 1]), step="post", color=th["green"], alpha=.22, lw=0)
    ax.step(a[:, 0], np.cumsum(a[:, 1]), where="post", color=th["red"], lw=1.4)
    ax.fill_between(a[:, 0], np.cumsum(a[:, 1]), step="post", color=th["red"], alpha=.22, lw=0)
    tot_b, tot_a = float(b[:, 1].sum()), float(a[:, 1].sum())
    imb = (tot_b - tot_a) / (tot_b + tot_a) if tot_b + tot_a > 0 else 0.0
    ax.set_title(f"{title}  (imbalance {imb:+.2f})")
    ax.set_xlabel("price")
    ax.set_ylabel("cumulative size")
    _style(fig, ax, th)
    return fig


def book_heatmap_chart(heat, theme: str = "dark", title: str = "Resting liquidity"):
    """Depth heatmap -> Figure: resting size by price through time, with the mid drawn on top.

    ``heat`` is the dict from :func:`edgekit.orderflow.book_heatmap`. Brightness is log size, so walls
    show as bright horizontal bands and pulled liquidity as bands that stop.
    """
    plt = _plt()
    th = THEMES[theme]
    z = np.log1p(heat["bids"] + heat["asks"])
    fig, ax = plt.subplots(figsize=(11, 5))
    n = z.shape[1]
    ax.imshow(z, origin="lower", aspect="auto", cmap="magma" if theme == "dark" else "YlOrBr",
              extent=(0, n, heat["prices"][0], heat["prices"][-1]), interpolation="nearest",
              vmax=float(np.quantile(z[z > 0], 0.995)) if (z > 0).any() else 1.0)
    ax.plot(np.arange(n) + 0.5, heat["mid"], color="#ffffff" if theme == "dark" else "#111111", lw=1.0)
    step = max(1, n // 8)
    ax.set_xticks(np.arange(0, n, step))
    ax.set_xticklabels([pd.Timestamp(t).strftime("%H:%M:%S") for t in heat["times"][::step]], fontsize=7)
    ax.set_title(title)
    _style(fig, ax, th)
    ax.grid(False)
    return fig
