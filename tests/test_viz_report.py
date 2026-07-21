"""viz + report: base64/PNG round-trip, figure builders, self-contained HTML."""
from __future__ import annotations

import base64

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from edgekit import report as R
from edgekit import viz


def _synthetic_trades(n=400, seed=11):
    """A synthetic trade frame with the canonical date/r/dir/entry columns."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="3D")
    r = rng.standard_normal(n) * 0.8 + 0.15  # slight positive edge
    return pd.DataFrame({
        "date": dates,
        "r": r,
        "dir": rng.choice([-1, 1], n),
        "entry": 100 + np.cumsum(rng.standard_normal(n)),
        "stop_dist": rng.uniform(0.5, 2.0, n),
        "bars_held": rng.integers(1, 40, n),
        "tag": rng.choice(["BTC", "ETH", "BNB"], n),
    })


def test_fig_to_base64_is_png():
    plt = viz._plt()
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 1, 0])
    b64 = viz.fig_to_base64(fig)
    assert isinstance(b64, str) and len(b64) > 100
    assert base64.b64decode(b64).startswith(b"\x89PNG")


def test_series_helpers():
    tr = _synthetic_trades()
    daily = viz.trades_to_daily(tr)
    assert isinstance(daily, pd.Series) and len(daily) > 0
    # gap-filled to a continuous daily calendar
    assert (daily.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    monthly = viz.trades_to_monthly(tr, account=500.0)
    assert isinstance(monthly, pd.Series) and len(monthly) > 0


def test_figure_builders_return_figures():
    from matplotlib.figure import Figure
    tr = _synthetic_trades()
    monthly = viz.trades_to_monthly(tr)
    paths = np.cumsum(np.random.default_rng(1).standard_normal((200, 252)), axis=1)
    corr = pd.DataFrame(np.corrcoef(np.random.default_rng(2).standard_normal((4, 100))),
                        index=list("ABCD"), columns=list("ABCD"))
    for fig in (viz.monthly_heatmap(monthly),
                viz.mc_fan(paths, actual=paths[0]),
                viz.corr_heatmap(corr)):
        assert isinstance(fig, Figure)


def test_mc_fan_optional_kwargs():
    """The new mc_fan options (target line + terminal marginal) still return a Figure."""
    from matplotlib.figure import Figure
    paths = np.cumsum(np.random.default_rng(7).standard_normal((250, 180)), axis=1) + 1000
    for theme in ("dark", "light"):
        assert isinstance(viz.mc_fan(paths, theme=theme, target=1050.0), Figure)
        assert isinstance(viz.mc_fan(paths, theme=theme, terminal_hist=True), Figure)
        assert isinstance(
            viz.mc_fan(paths, actual=paths[0], theme=theme, target=980.0,
                       terminal_hist=True), Figure)


def test_axes_charts_run():
    plt = viz._plt()
    tr = _synthetic_trades()
    daily = viz.trades_to_daily(tr)
    monthly = viz.trades_to_monthly(tr)
    fig, axes = plt.subplots(2, 3)
    viz.equity_curve(axes[0, 0], daily.cumsum(), label="eq")
    viz.drawdown(axes[0, 1], daily.cumsum(), cap=5.0)
    viz.monthly_bars(axes[0, 2], monthly)
    viz.yearly_bars(axes[1, 0], daily.groupby(daily.index.year).sum())
    viz.r_histogram(axes[1, 1], tr["r"])
    seg = pd.DataFrame({"open": [1, 2, 3], "high": [2, 3, 4],
                        "low": [0, 1, 2], "close": [2, 1, 4]})
    viz.draw_candles(axes[1, 2], seg)
    viz.trade_overlay(axes[1, 2], tr.head(3))
    plt.close(fig)


def test_report_render_self_contained():
    tr = _synthetic_trades()
    monthly = viz.trades_to_monthly(tr)
    fig = viz.monthly_heatmap(monthly)
    title = "Demo — Live Report"
    html = (R.Report(title, meta="BTC/ETH · $100k", theme="dark")
            .kpi_row([("Annual", "+37%", "DD 9%"), {"label": "Pass", "val": "82%"}])
            .section("Monthly")
            .chart(fig)
            .month_table(monthly)
            .table(["a", "b"], [[1, 2], [3, 4]])
            .caveat("plan around the realistic number")
            .render())
    assert "<!doctype" in html
    assert title in html
    assert "data:image/png;base64," in html
    assert "http://" not in html and "https://" not in html


def test_report_light_theme_and_write(tmp_path):
    html = R.Report("Light", theme="light").card("x", "1").render()
    assert "<!doctype" in html and "http://" not in html
    p = R.Report("W", theme="dark").card("y", "2").write(tmp_path / "r.html")
    assert p.exists() and "data:" not in p.read_text()  # no chart added here


def test_new_axes_charts_return_same_ax():
    plt = viz._plt()
    tr = _synthetic_trades()
    daily = viz.trades_to_daily(tr)
    stress = {1.0: {"pf": 1.5, "ev_r": 0.15}, 2.0: {"pf": 1.2, "ev_r": 0.08},
              3.0: {"pf": 1.05, "ev_r": 0.03}}
    from edgekit import validation
    regime = validation.regime_by_year(tr["r"], tr["date"])
    checks = [
        lambda ax: viz.rolling_metrics(ax, daily, metric="sharpe"),
        lambda ax: viz.rolling_metrics(ax, daily, window=30, metric="pf"),
        lambda ax: viz.rolling_metrics(ax, daily, window=30, metric="win"),
        lambda ax: viz.return_distribution(ax, tr["r"]),
        lambda ax: viz.trade_scatter(ax, tr),
        lambda ax: viz.contribution_bars(ax, tr, by="tag"),
        lambda ax: viz.seasonality(ax, tr, by="month"),
        lambda ax: viz.seasonality(ax, tr, by="dow"),
        lambda ax: viz.qq_plot(ax, tr["r"]),
        lambda ax: viz.cost_sensitivity(ax, stress),
        lambda ax: viz.regime_bars(ax, regime, metric="ev_r"),
    ]
    for draw in checks:
        fig, ax = plt.subplots()
        assert draw(ax) is ax
        plt.close(fig)


def test_new_figure_charts_return_figures():
    from matplotlib.figure import Figure
    tr = _synthetic_trades()
    daily = viz.trades_to_daily(tr)
    other = daily * 0.5 + np.random.default_rng(3).standard_normal(len(daily)) * 0.1
    weights = pd.DataFrame(
        {"BTC": np.linspace(0.5, 0.3, 50), "ETH": np.linspace(0.3, 0.4, 50),
         "BNB": np.linspace(0.2, 0.3, 50)},
        index=pd.date_range("2021-01-01", periods=50, freq="W"))
    paths = np.cumsum(np.random.default_rng(4).standard_normal((300, 120)), axis=1) + 100
    null_stats = np.random.default_rng(5).standard_normal(500) * 0.5
    figs = [
        viz.equity_with_drawdown(daily.cumsum()),
        viz.allocation_area(weights),
        viz.rolling_correlation(daily, other, window=30),
        viz.mc_terminal_hist(paths),
        viz.mc_terminal_hist(paths[:, -1]),  # 1-D terminal
        viz.permutation_hist(null_stats, real_stat=1.6),
    ]
    for fig in figs:
        assert isinstance(fig, Figure)


def test_save_png(tmp_path):
    plt = viz._plt()
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [1, 3, 2])
    p = viz.save_png(fig, tmp_path / "chart.png")
    assert p.exists() and p.read_bytes().startswith(b"\x89PNG")


def test_report_image_raw_bytes():
    plt = viz._plt()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    png = base64.b64decode(viz.fig_to_base64(fig))
    html = R.Report("Img", theme="dark").image(png).render()
    assert "data:image/png;base64," in html
    assert "http://" not in html and "https://" not in html


def test_report_metrics_and_gauntlet_and_grid():
    from matplotlib.figure import Figure

    from edgekit.metrics import trade_stats
    tr = _synthetic_trades()
    st = trade_stats(tr["r"].to_numpy(), dates=tr["date"])
    monthly = viz.trades_to_monthly(tr)
    fig1 = viz.monthly_heatmap(monthly)
    fig2 = viz.equity_with_drawdown(viz.trades_to_daily(tr).cumsum())
    assert isinstance(fig1, Figure)
    stress = {1.0: {"pf": 1.5, "ev_r": 0.15}, 2.0: {"pf": 1.1, "ev_r": 0.05}}
    html = (R.Report("Metrics", theme="dark")
            .grid([fig1, fig2], cols=2)
            .metrics_table(st, title="Trade stats")
            .gauntlet_panel(perm_p=0.004, stress=stress, beta=0.03, dsr=1.1, pbo=0.42)
            .render())
    assert "<!doctype" in html
    assert "Validation" in html and "PASS" in html
    assert "data:image/png;base64," in html
    assert "http://" not in html and "https://" not in html


def test_tear_sheet_html_and_write(tmp_path):
    tr = _synthetic_trades()
    html = R.tear_sheet(tr, account=500.0, title="Demo tear sheet", theme="dark")
    assert "<!doctype" in html
    assert "data:image/png;base64," in html
    assert "http://" not in html and "https://" not in html
    p = R.tear_sheet(tr, title="T", out=tmp_path / "ts.html")
    assert p.exists() and "<!doctype" in p.read_text()


def test_three_report_suite(tmp_path):
    tr = _synthetic_trades()
    paths = R.three_report_suite(tr, account=100_000.0, out_dir=tmp_path,
                                 title_prefix="Demo")
    assert len(paths) == 3
    for p in paths:
        assert p.exists()
        txt = p.read_text()
        assert "<!doctype" in txt and "data:image/png;base64," in txt
        assert "http://" not in txt and "https://" not in txt
