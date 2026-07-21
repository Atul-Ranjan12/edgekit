# edgekit — Build Contract (read before writing any module)

This is the binding spec for module authors. Follow it exactly so modules compose.

## Conventions (non-negotiable)

- **Package root:** `src/edgekit/`. Your module is `src/edgekit/<name>.py` (or a
  subpackage `src/edgekit/<name>/`). Tests go in `tests/test_<name>.py`.
- **Python 3.10+.** Start every module with `from __future__ import annotations`.
- **Core deps are numpy + pandas only.** matplotlib is allowed only in `viz`/`report`;
  sklearn/xgboost/lightgbm only in `ml`. Import heavy deps *inside functions* or guard
  with a helpful ImportError so `import edgekit` never requires an extra.
- **R-multiple is the currency.** Trades are priced in R. Never bake dollar sizing into a
  strategy or metric.
- **Causality:** indicators are returned UNLAGGED; lag at the call site with
  `edgekit.core.lag(x, 1)`. Anything acting on bar `i` may only use data through bar `i-1`.
  Fills are gap-aware (`engine.fill_entry`/`fill_stop`).
- **Docstrings** explain the *why* (economic rationale, the bug it avoids), in the terse,
  substance-dense style of the existing modules. Match `indicators.py`/`metrics.py` tone.
- **Reproducibility:** use `edgekit.core.bootstrap_rng(seed=11)` for any bootstrap/MC.
- **Reuse the foundation:** import from `edgekit.core`, `edgekit.indicators`,
  `edgekit.metrics`, `edgekit.costs`, `edgekit.engine`. Do not re-implement ATR/ADX/PF/etc.

## OHLC contract

A bar frame: `DatetimeIndex` (tz-naive UTC), float columns `open, high, low, close`
(+ optional `volume`). Validate inputs with `edgekit.core.as_ohlc(df)`.

## Trade DataFrame contract (output of the engine)

Columns include `entry_time, exit_time, direction, entry, exit, stop_dist, r,
bars_held, tag, exit_reason`, plus aliases `date` (exit date) and `dir`. Metrics/sizing/
viz consume `r` + `date`. Build it with `edgekit.core.trades_to_frame(list[Trade])`.

## Already-built public API you can rely on

```python
core:       OHLC, as_ohlc(df), lag(x,k=1), Signal, Trade, trades_to_frame(list),
            infer_bars_per_year(index), bootstrap_rng(seed=11)
indicators: true_range, atr(h,l,c,n,wilder), atr_log, adx(h,l,c,n), sma, ema,
            donchian(h,l,n)->(up,lo), rsi(c,n), zscore(x,win), hawkes(x,kappa),
            hawkes_vol_expansion(h,l,c,...)->bool[], rolling_beta, residualize,
            rolling_ols_hedge(y,x,win)->(a,b,resid), half_life(spread), cross_sectional_rank(df)
metrics:    trade_stats(r,dates=None,hold=None)->dict, equity_stats(daily,account=None,ppy)->dict,
            profit_factor(r), max_drawdown(eq), max_drawdown_pct(eq), sharpe(ret,ppy),
            sortino(ret,ppy), dd_matched_size(daily_r,dd_budget,account,daily_cap=None)->dict
costs:      CostModel(spread_rt,swap_day).r_cost(entry,rpx,days)/.scaled(m), PipCostModel,
            cost_stress(run_fn, base, mults=(1,2,3))->{mult: metrics}
engine:     EntryIntent(direction,level,stop_dist), Strategy (Protocol: name, prepare, entry, exit),
            run_bar_loop(bars, strategy, cost=None, warmup=210, bars_per_day=6)->trades_df,
            fill_entry(level,open,dir), fill_stop(stop,open,dir),
            EngineConfig, BacktestResult, run_backtest(df, bracket_strategy, cfg)
```

## Per-module required public surface

### data  (`data/` subpackage or `data.py`)
`load_bars(path)` (csv+parquet, schema-validate, sort, dedup);
`REQUIRED_COLUMNS`; `resample_ohlcv(df, rule, label='left', closed='left')` with shared
`OHLCV_AGG` + `TIMEFRAME_RULES` (incl `W-FRI`); `to_ny(index)`/`to_tz(index,tz)`;
`rth_mask(index, start='09:30', end='16:00', tz='America/New_York')`; `minute_of_day(index,tz)`;
`integrity_report(df, bar_minutes)` (data-quality report); `stitch(frames)`;
`chronological_split(df, train=0.6, val=0.2)`; `fetch_binance_klines(symbol, interval, start, out=None)`
(SSL-ctx + retry + paginate + dedup); `hashed_parquet_cache(key_parts, builder, cache_dir)`.

### sizing  (`sizing.py`)
`risk_parity(M)` (inverse-vol weights); `vol_target(port, cap=1.5, win=60)`;
`hrp(M, lookback=252, step=21)` (Hierarchical Risk Parity); `cppi(returns, account, mstop,
slope=2.0, cap=None)`; `dd_throttle(returns, thresh=0.04, factor=0.5)`;
`size_to_dd(daily_r, dd_budget, account, daily_cap=None)` (delegate to
metrics.dd_matched_size + return the scaled series).

### validation  (`validation.py`)
`permute_ohlc(o,h,l,c,rng)` (Masters bar-permutation);
`permute_returns(ret,rng)`; `mcpt(real_stat, null_fn, n=1000, rng=None)->p` implementing
`(#{null>=real}+1)/(N+1)`; `pbo_cscv(M, S=16)->{pbo, median_logit}` (M = T×Nconfig return
matrix); `deflated_sharpe(returns, n_trials, ...)->dsr`; `walk_forward(labels_or_df, cfg,
refit=False)` and `oos_split(df, cut='2023-01-01')`/`is_oos_split(M, frac=0.55)`;
`cost_stress` (re-export from costs); `is_it_beta(strat_ret, bench_ret)->{beta, alpha}`;
`param_sweep(run_fn, grid)->{sharpe_spread,...}` (plateau detector); `regime_by_year(r, dates)`;
`regime_by_adx(net, adx, thr=20)`; `block_bootstrap_mc(returns, block=5, horizon=252, n=20000, rng=None)`
returning terminal + dd distributions, plus `dd95(returns)`.

### strategy  (`strategy/` subpackage)
A `base.py` with an ABC (`BaseStrategy`) implementing the `engine.Strategy` protocol
(fields: `name`; methods `prepare/entry/exit`) + a `.backtest(bars, cost=None)` convenience
calling `run_bar_loop`. Concrete strategies each in their own file, each a class with
tunable params in `__init__`. The bundled strategies are deliberately plain, illustrative
templates — they exist to exercise the engine and the validation gauntlet, not as tuned
edges:
`ORB(or_bars=30, target_r=2.0)` (bare opening-range breakout — typically net-negative once
costs are priced in) and `SmaCross(fast=20, slow=100, atr_n=20, stop_mult=2.0)` (textbook
fast/slow SMA crossover with an ATR stop). Bring your own edge by subclassing
`BaseStrategy`.

### portfolio  (`portfolio.py`)
`combine(books: dict[str, pd.Series], method='risk_parity'|'equal'|'fixed', weights=None)` over daily-R
series; `allocation_sweep(book_a, book_b, dd_budget, daily_cap, account)` (sweeps share,
sizes to DD, returns best + risk-parity rec, IS/OOS); `correlation(books)`.

### challenge  (`challenge.py`)
`ChallengeRules` dataclass (account, phase targets T1/T2, daily_loss, max_loss, min_days) with presets
`FTMO_1STEP`, `CFT_2PHASE`, `BRIGHTFUNDED`; `simulate(daily_pnl_dollars, rules, n=12000, rng=None)->pass_rate`
(block-bootstrap through phases w/ daily+max-loss breach);
`days_to_pass(daily_pnl, rules, n=...)->distribution`.

### viz  (`viz.py`)
matplotlib (Agg). `fig_to_base64(fig, dpi=95)->str`; `THEMES` (dark `#0d1117` + light) as dicts;
`equity_curve(ax, eq, ...)`, `drawdown(ax, eq, cap=None)`, `monthly_heatmap(monthly_returns)->fig`,
`monthly_bars`, `yearly_bars`, `mc_fan(paths, actual=None)->fig`, `r_histogram(r)`, `corr_heatmap(corr)`,
`draw_candles(ax, seg)` + `trade_overlay(ax, trades)`.

### report  (`report.py`, depends on viz)
`Report` builder: `.header(title, meta)`, `.kpi_row(cards)`, `.card(label,val,sub)`, `.table(...)`,
`.month_table(monthly)`, `.chart(fig)`, `.section(title)`, `.caveat(text)`, `.render()->html`,
`.write(path)`. Two `theme=` options (dark/light). A `three_report_suite(...)` helper producing the
Challenge / Live / Realistic trio.

### ml  (`ml/` subpackage)
The meta-labelling / ML stack: `features.build_features(df, families, ...)`;
`labeling.triple_barrier(df, cand_mask, cfg)` + `uniqueness_weights`; `splits` (purged
`walk_forward_windows`, `PurgedKFold`, `time_inner_split`);
`models.make_model(name, task, params)` (rf/xgb/lgbm/hgb, lazy-import); `metrics` (ev_at, best_threshold,
trade_metrics); `MetaLabeler(threshold=0.55)`; `export_trees(clf)->str` +
`emit_csharp(...)`/`emit_python(...)` for cloud-safe cBot inference;
`shuffle_label_gate(...)` null test. Guard all sklearn/xgb imports.

## Definition of done (every module)

1. Public functions above exist with those names/signatures.
2. `tests/test_<name>.py` with ≥1 causality/identity test and ≥1 behavior test; all pass.
3. No import of an optional dep at module top level (guard inside functions).
4. `ruff check` clean. Faithful to the cited source (same numbers where applicable).
