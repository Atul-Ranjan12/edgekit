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

__version__ = "0.4.0"

# submodules — all importable with only numpy+pandas present
from . import (
    allocate,
    challenge,
    core,
    costs,
    data,
    dependence,
    engine,
    execution,
    factors,
    indicators,
    metrics,
    microstructure,
    ml,
    monitor,
    optimize,
    options,
    orderflow,
    playground,
    portfolio,
    report,
    risk,
    sim,
    sizing,
    strategy,
    timeseries,
    validation,
    viz,
)
from .allocate import ewma_weights, regret, thompson, ucb
from .core import OHLC, Signal, Trade, as_ohlc, lag, trades_to_frame
from .costs import CostModel, cost_stress
from .data import (
    dollar_bars,
    fetch,
    fetch_binance_klines,
    fetch_coinbase,
    fetch_funding_rates,
    fetch_stooq,
    fetch_yahoo,
    imbalance_bars,
    volume_bars,
)
from .dependence import Copula, corr_mst, fit_copula, kendall_matrix, sample_copula, spearman_matrix, tail_dependence
from .engine import EntryIntent, run_backtest, run_bar_loop
from .execution import (
    ACResult,
    almgren_chriss,
    implementation_shortfall,
    sqrt_impact,
    twap_schedule,
    vwap_schedule,
)
from .factors import capm, event_study, factor_exposures, fama_macbeth, newey_west, ols
from .metrics import (
    capacity_estimate,
    dd_matched_size,
    edge_decay,
    equity_stats,
    mae_mfe,
    max_drawdown,
    omega,
    probabilistic_sharpe,
    profit_factor,
    sharpe,
    sortino,
    trade_stats,
    turnover,
)
from .microstructure import amihud, corwin_schultz, kyle_lambda, roll_spread, tick_rule, vpin
from .monitor import KillSwitch, cusum, psr_monitor, reconcile
from .optimize import (
    black_litterman,
    efficient_frontier,
    equal_risk_contribution,
    ledoit_wolf,
    max_sharpe,
    michaud_resample,
    min_variance,
    mp_denoise,
    turnover_penalized,
)
from .options import (
    binomial_tree,
    bs_greeks,
    bs_price,
    delta_hedge_sim,
    implied_vol,
    merton_price,
    svi_fit,
    svi_iv,
    variance_swap_strike,
)
from .report import Report, tear_sheet, three_report_suite
from .risk import evt_var_es, expected_shortfall, gpd_fit, hill, value_at_risk, var_cvar
from .sim import (
    antithetic,
    control_variate,
    garch_paths,
    gbm_paths,
    halton,
    heston_paths,
    merton_paths,
    quasi_normals,
    regime_switching_paths,
)
from .timeseries import (
    acf,
    cusum_breaks,
    dynamic_beta,
    fracdiff,
    garch11,
    hmm_two_state,
    hurst_exponent,
    kalman_filter,
    kalman_hedge,
    log_returns,
    make_features,
    ou_params,
    periodogram,
    returns,
    shannon_entropy,
    spectral_density,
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
    "allocate", "challenge", "core", "costs", "data", "dependence", "engine", "execution",
    "factors", "indicators", "metrics", "microstructure", "ml", "monitor", "optimize",
    "options", "orderflow", "playground", "portfolio", "report", "risk", "sim", "sizing", "strategy",
    "timeseries", "validation", "viz",
    # optimize
    "min_variance", "max_sharpe", "efficient_frontier", "equal_risk_contribution",
    "ledoit_wolf", "black_litterman", "mp_denoise", "michaud_resample", "turnover_penalized",
    # factors
    "ols", "capm", "factor_exposures", "newey_west", "fama_macbeth", "event_study",
    # options
    "bs_price", "bs_greeks", "implied_vol", "binomial_tree", "merton_price",
    "svi_fit", "svi_iv", "delta_hedge_sim", "variance_swap_strike",
    # risk
    "value_at_risk", "expected_shortfall", "var_cvar", "gpd_fit", "evt_var_es", "hill",
    # dependence
    "Copula", "kendall_matrix", "spearman_matrix", "fit_copula", "sample_copula",
    "tail_dependence", "corr_mst",
    # sim
    "gbm_paths", "merton_paths", "heston_paths", "garch_paths", "regime_switching_paths",
    "antithetic", "control_variate", "halton", "quasi_normals",
    # timeseries
    "returns", "log_returns", "make_features", "stationarity_report", "acf",
    "variance_ratio", "hurst_exponent",
    "kalman_hedge", "ou_params", "garch11", "hmm_two_state",
    "fracdiff", "cusum_breaks", "periodogram", "spectral_density", "shannon_entropy",
    "kalman_filter", "dynamic_beta",
    # core types
    "OHLC", "Signal", "Trade", "as_ohlc", "lag", "trades_to_frame",
    # data fetchers (keyless, multi-source) + alternative bars
    "fetch", "fetch_binance_klines", "fetch_stooq", "fetch_coinbase", "fetch_yahoo",
    "fetch_funding_rates", "volume_bars", "dollar_bars", "imbalance_bars",
    # engine
    "EntryIntent", "run_bar_loop", "run_backtest",
    # costs
    "CostModel", "cost_stress",
    # metrics
    "trade_stats", "equity_stats", "max_drawdown", "profit_factor",
    "sharpe", "sortino", "dd_matched_size",
    "mae_mfe", "edge_decay", "probabilistic_sharpe", "omega", "turnover", "capacity_estimate",
    # microstructure
    "tick_rule", "roll_spread", "corwin_schultz", "amihud", "kyle_lambda", "vpin",
    # execution
    "ACResult", "almgren_chriss", "sqrt_impact", "twap_schedule", "vwap_schedule",
    "implementation_shortfall",
    # allocate
    "thompson", "ucb", "ewma_weights", "regret",
    # monitor
    "cusum", "psr_monitor", "reconcile", "KillSwitch",
    # report
    "Report", "tear_sheet", "three_report_suite",
    # viz (new chart vocabulary)
    "rolling_metrics", "return_distribution", "trade_scatter", "contribution_bars",
    "seasonality", "qq_plot", "cost_sensitivity", "regime_bars",
    "equity_with_drawdown", "allocation_area", "rolling_correlation",
    "mc_terminal_hist", "permutation_hist", "save_png",
]
