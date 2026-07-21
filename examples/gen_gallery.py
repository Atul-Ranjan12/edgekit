"""Render every edgekit.viz chart to light + dark PNGs for the docs gallery.

Writes <edgekit-docs>/public/charts/<id>.{light,dark}.png at 2x DPI from a single
seeded SYNTHETIC backtest — no real strategy is involved. Ids match
edgekit-docs/lib/charts.ts. Run:

    ~/Documents/edgekit/.venv/bin/python examples/gen_gallery.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from edgekit import viz

# Output dir: pass one as argv[1] (e.g. a docs site's public/charts), else ./gallery_out.
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "gallery_out"
DPI = 200
ACCOUNT = 100_000.0
DOLLAR = 1_000.0            # dollars per R
THEMES = ("light", "dark")


# ---- one seeded synthetic backtest ---------------------------------------------
def build():
    rng = np.random.default_rng(7)
    n = 420
    # trend-following-ish R: many small losers, occasional fat winners -> nice equity
    r = np.where(rng.random(n) < 0.42, rng.normal(1.6, 1.1, n).clip(0.05), -rng.uniform(0.4, 1.0, n))
    r += rng.normal(0.0, 0.15, n)
    dates = pd.to_datetime("2019-01-02") + pd.to_timedelta(
        np.sort(rng.integers(0, 365 * 6, n)), unit="D")
    price = 100 + np.cumsum(rng.normal(0.05, 1.0, n))
    trades = pd.DataFrame({
        "date": dates,
        "r": r,
        "dir": rng.choice([1, -1], n),
        "entry": price,
        "exit": price * (1 + r * 0.001),
        "stop_dist": np.abs(rng.normal(2.0, 0.3, n)),
        "bars_held": rng.integers(2, 60, n),
        "tag": rng.choice(["trend", "breakout", "mean-rev"], n, p=[0.5, 0.3, 0.2]),
    })
    daily_r = viz.trades_to_daily(trades)
    daily_d = daily_r * DOLLAR
    equity = ACCOUNT + daily_d.cumsum()
    monthly_pct = viz.trades_to_monthly(trades, DOLLAR) / ACCOUNT * 100
    yearly_pct = (daily_d.resample("YE").sum() / ACCOUNT * 100)
    yearly_pct.index = yearly_pct.index.year

    # MC forward paths (block-ish bootstrap of daily $)
    a = daily_d.to_numpy()
    idx = rng.integers(0, len(a), size=(4000, 252))
    paths = ACCOUNT + np.cumsum(a[idx], axis=1)
    # one realised horizon-length path to overlay inside the cone
    actual = ACCOUNT + np.cumsum(a[rng.integers(0, len(a), 252)])

    # portfolio bits
    m_idx = pd.date_range("2019-01-31", periods=60, freq="ME")
    w = np.abs(rng.normal(1, 0.4, (60, 3)).cumsum(axis=0) % 3 + 0.5)
    weights = pd.DataFrame(w / w.sum(axis=1, keepdims=True), index=m_idx,
                           columns=["trend", "breakout", "mean-rev"])
    book_a = pd.Series(rng.normal(0.03, 1, 800), index=pd.date_range("2019-01-01", periods=800))
    book_b = 0.4 * book_a + pd.Series(rng.normal(0, 1, 800), index=book_a.index)
    books = pd.DataFrame({"trend": book_a, "breakout": book_b,
                          "mean-rev": pd.Series(rng.normal(0, 1, 800), index=book_a.index)})
    corr = books.corr()

    # gauntlet bits
    null_stats = rng.normal(0.0, 45.0, 600)
    real_stat = 165.0
    regime_df = pd.DataFrame({
        "ev": [0.06, 0.19, -0.03, 0.22, 0.11, 0.14],
        "pf": [1.2, 1.7, 0.9, 1.9, 1.4, 1.5],
    }, index=[2019, 2020, 2021, 2022, 2023, 2024])
    stress = {1.0: {"pf": 1.62, "ev_r": 0.14}, 2.0: {"pf": 1.28, "ev_r": 0.07},
              3.0: {"pf": 1.02, "ev_r": 0.01}}

    return dict(trades=trades, daily_r=daily_r, equity=equity, monthly=monthly_pct,
                yearly=yearly_pct, paths=paths, actual=actual, weights=weights, book_a=book_a,
                book_b=book_b, corr=corr, null_stats=null_stats, real_stat=real_stat,
                regime_df=regime_df, stress=stress)


def _axes(theme, draw, figsize=(7.2, 3.8)):
    """Build a themed figure for an axes-level chart."""
    plt = viz._plt()
    fig, ax = plt.subplots(figsize=figsize)
    draw(ax)
    viz._style(fig, ax, viz.THEMES[theme])
    return fig


def renderers(D):
    t, th = D["trades"], None  # noqa
    return {
        # Monte-Carlo (actual path is one realised horizon-length run, so it sits in the cone)
        "mc_fan": lambda th: viz.mc_fan(D["paths"], actual=D["actual"],
                                        theme=th, target=ACCOUNT, title="Monte-Carlo fan (1-yr)"),
        "mc_dashboard": lambda th: viz.mc_fan(D["paths"], actual=D["actual"],
                                              theme=th, target=ACCOUNT, terminal_hist=True,
                                              title="Monte-Carlo fan + terminal distribution"),
        "mc_terminal_hist": lambda th: viz.mc_terminal_hist(D["paths"], theme=th,
                                                            title="Terminal P&L (1-yr)"),
        # Performance
        "equity_with_drawdown": lambda th: viz.equity_with_drawdown(D["equity"], theme=th,
                                                                    title="Equity & drawdown"),
        "equity_curve": lambda th: _axes(th, lambda ax: (viz.equity_curve(ax, D["equity"], label="strategy"),
                                                         ax.set_title("Equity curve"))),
        "drawdown": lambda th: _axes(th, lambda ax: viz.drawdown(ax, D["equity"])),
        "monthly_bars": lambda th: _axes(th, lambda ax: viz.monthly_bars(ax, D["monthly"])),
        "yearly_bars": lambda th: _axes(th, lambda ax: viz.yearly_bars(ax, D["yearly"])),
        "monthly_heatmap": lambda th: viz.monthly_heatmap(D["monthly"], theme=th,
                                                          title="Monthly return (%)"),
        # Distribution & trades
        "return_distribution": lambda th: _axes(
            th, lambda ax: viz.return_distribution(ax, D["trades"]["r"].to_numpy(), theme=th)),
        "r_histogram": lambda th: _axes(th, lambda ax: viz.r_histogram(ax, D["trades"]["r"].to_numpy())),
        "trade_scatter": lambda th: _axes(th, lambda ax: viz.trade_scatter(ax, D["trades"])),
        "qq_plot": lambda th: _axes(th, lambda ax: viz.qq_plot(ax, D["trades"]["r"].to_numpy())),
        "contribution_bars": lambda th: _axes(th, lambda ax: viz.contribution_bars(ax, D["trades"], by="tag")),
        "seasonality": lambda th: _axes(th, lambda ax: viz.seasonality(ax, D["trades"], by="month")),
        # Portfolio & gauntlet
        "allocation_area": lambda th: viz.allocation_area(D["weights"], theme=th,
                                                          title="Allocation over time"),
        "corr_heatmap": lambda th: viz.corr_heatmap(D["corr"], theme=th, title="Correlation"),
        "rolling_correlation": lambda th: viz.rolling_correlation(D["book_a"], D["book_b"],
                                                                 window=63, theme=th),
        "rolling_metrics": lambda th: _axes(
            th, lambda ax: viz.rolling_metrics(ax, D["daily_r"], window=63, metric="sharpe")),
        "permutation_hist": lambda th: viz.permutation_hist(D["null_stats"], D["real_stat"],
                                                           theme=th, title="Permutation null"),
        "cost_sensitivity": lambda th: _axes(th, lambda ax: viz.cost_sensitivity(ax, D["stress"])),
        "regime_bars": lambda th: _axes(th, lambda ax: viz.regime_bars(ax, D["regime_df"], metric="ev")),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = build()
    R = renderers(D)
    for cid, make in R.items():
        for theme in THEMES:
            fig = make(theme)
            viz.save_png(fig, OUT / f"{cid}.{theme}.png", dpi=DPI)
        print(f"  {cid}", flush=True)
    print(f"[gallery] wrote {len(R) * len(THEMES)} PNGs to {OUT}")


if __name__ == "__main__":
    main()
