"""edgekit — a systematic-trading research toolkit.

Load bars, run a causal backtest, then put the result through the validation
gauntlet (permutation, walk-forward, cost-stress, is-it-beta) that decides whether
an edge is real — and, if it survives, size it and ship it to a live bot.

Prime directive: assume every edge is fake until proven otherwise.

The full pipeline, end to end::

    import edgekit as ek
    bars   = ek.data.load_bars("prices.csv")
    bars   = ek.data.resample_ohlcv(bars, "4h")
    trades = ek.strategy.SmaCross().backtest(bars)        # causal R-multiple backtest
    stats  = ek.trade_stats(trades.r, dates=trades.date)  # honest metrics
    p      = ek.validation.mcpt(...)                       # is the edge real? (p<0.01)
    sized  = ek.sizing.size_to_dd(daily_r, 0.095, 100_000) # size to a DD budget
    ek.report.Report("SMA cross").kpi_row(...).write("report.html")

Every submodule is re-exported here; ``import edgekit as ek`` then ``ek.<module>``.
Heavy deps (matplotlib, sklearn/xgboost/lightgbm, pyarrow) are optional extras — the
modules that need them import lazily, so ``import edgekit`` always works on numpy+pandas.
"""
from __future__ import annotations

__version__ = "0.1.0"

# submodules — all importable with only numpy+pandas present
from . import (
    challenge,
    core,
    costs,
    data,
    engine,
    factors,
    indicators,
    metrics,
    ml,
    optimize,
    options,
    portfolio,
    report,
    risk,
    sizing,
    strategy,
    timeseries,
    validation,
    viz,
)
from .core import OHLC, Signal, Trade, as_ohlc, lag, trades_to_frame
from .costs import CostModel, cost_stress
from .data import fetch, fetch_binance_klines, fetch_coinbase, fetch_stooq, fetch_yahoo
from .engine import EntryIntent, run_backtest, run_bar_loop
from .factors import capm, factor_exposures, ols
from .metrics import (
    dd_matched_size,
    equity_stats,
    max_drawdown,
    profit_factor,
    sharpe,
    sortino,
    trade_stats,
)
from .optimize import (
    efficient_frontier,
    equal_risk_contribution,
    ledoit_wolf,
    max_sharpe,
    min_variance,
)
from .options import bs_greeks, bs_price, implied_vol
from .report import Report, tear_sheet, three_report_suite
from .risk import expected_shortfall, value_at_risk, var_cvar
from .timeseries import (
    acf,
    garch11,
    hmm_two_state,
    hurst_exponent,
    kalman_hedge,
    log_returns,
    make_features,
    ou_params,
    returns,
    stationarity_report,
    variance_ratio,
)
from .viz import (
    allocation_area,
    contribution_bars,
    cost_sensitivity,
    equity_with_drawdown,
    mc_terminal_hist,
    permutation_hist,
    qq_plot,
    regime_bars,
    return_distribution,
    rolling_correlation,
    rolling_metrics,
    save_png,
    seasonality,
    trade_scatter,
)

__all__ = [
    "__version__",
    # submodules
    "challenge", "core", "costs", "data", "engine", "factors", "indicators", "metrics",
    "ml", "optimize", "options", "portfolio", "report", "risk", "sizing", "strategy",
    "timeseries", "validation", "viz",
    # optimize
    "min_variance", "max_sharpe", "efficient_frontier", "equal_risk_contribution",
    "ledoit_wolf",
    # factors
    "ols", "capm", "factor_exposures",
    # options
    "bs_price", "bs_greeks", "implied_vol",
    # risk
    "value_at_risk", "expected_shortfall", "var_cvar",
    # timeseries
    "returns", "log_returns", "make_features", "stationarity_report", "acf",
    "variance_ratio", "hurst_exponent",
    "kalman_hedge", "ou_params", "garch11", "hmm_two_state",
    # core types
    "OHLC", "Signal", "Trade", "as_ohlc", "lag", "trades_to_frame",
    # data fetchers (keyless, multi-source)
    "fetch", "fetch_binance_klines", "fetch_stooq", "fetch_coinbase", "fetch_yahoo",
    # engine
    "EntryIntent", "run_bar_loop", "run_backtest",
    # costs
    "CostModel", "cost_stress",
    # metrics
    "trade_stats", "equity_stats", "max_drawdown", "profit_factor",
    "sharpe", "sortino", "dd_matched_size",
    # report
    "Report", "tear_sheet", "three_report_suite",
    # viz (new chart vocabulary)
    "rolling_metrics", "return_distribution", "trade_scatter", "contribution_bars",
    "seasonality", "qq_plot", "cost_sensitivity", "regime_bars",
    "equity_with_drawdown", "allocation_area", "rolling_correlation",
    "mc_terminal_hist", "permutation_hist", "save_png",
]
