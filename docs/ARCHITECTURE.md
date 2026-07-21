# edgekit — Architecture & Design

> A systematic-trading research toolkit: **load → backtest → prove-or-kill → size → ship.**
> Prime directive: *assume every edge is fake until proven otherwise.*

## Why this exists

edgekit is extracted from a large systematic-trading research repo, where a genuinely good
core coexisted with ~280 standalone scripts that inlined the same machinery over and over.
Measured duplication that motivated the extraction:

| Duplicated thing | Copies |
|---|---|
| `ROOT = Path(__file__)...parent.parent` boilerplate | 203 |
| `matplotlib.use("Agg")` report header | 107 |
| OHLC resample agg dict | 103 |
| Permutation / MCPT logic | ~60 |
| Hawkes `hawk()` (verbatim) | 52 |
| Trade-stats builder (`stats`/`mets`/`st`) | ~47 |
| Inline report CSS | 87 |

edgekit turns that into one installable, tested package with a single public API.

## Design principles

1. **R-multiple is the currency.** Strategies emit trades priced in R (profit ÷ initial
   risk). Dollars are applied *once*, later, from a single sizing scalar — never baked in.
2. **Causality is a first-class, tested property.** Indicators are returned unlagged; the
   caller lags them explicitly (`edgekit.core.lag`). Property tests perturb future bars and
   assert the past does not move. (This is the lesson of many a look-ahead mirage.)
3. **Lean core, optional heavy deps.** Core = numpy + pandas. `[viz]` (matplotlib),
   `[ml]` (sklearn/xgboost/lightgbm), `[io]` (pyarrow) are extras.
4. **Data-agnostic.** edgekit never owns market data; it takes paths/frames. The CSVs stay
   in the caller's repo.
5. **The gauntlet is the product.** Anyone can backtest; edgekit's value is the disciplined
   pipeline that decides whether the number is real.

## Package layout

```
edgekit/
  core          R-multiple + OHLC contract, Signal/Trade, lag(), reproducible RNG        [built]
  indicators    atr adx donchian hawkes rsi zscore rolling_beta half_life xsec_rank      [built]
  metrics       trade_stats · equity_stats · sharpe/sortino/pf/max_dd/mar · dd_matched   [built]
  costs         CostModel (fraction & pips) · cost_stress                                [built]
  engine        run_bar_loop (R workhorse) + Strategy protocol · run_backtest (prop-firm) [built]
  data          load_bars · fetch_binance · resample · sessions/RTH · integrity · cache  [module]
  sizing        risk_parity · hrp · vol_target · cppi · dd_throttle · size_to_dd          [module]
  validation    permutation(ohlc/returns) · pbo_cscv · deflated_sharpe · walk_forward     [module]
                · oos_split · cost_stress · is_it_beta · param_sweep · block_bootstrap_mc
  strategy      BaseStrategy ABC + illustrative templates (ORB · SmaCross)               [module]
  portfolio     book combination · allocation sweep + OOS · correlation                   [module]
  challenge     prop-firm simulator (FTMO/CFT/BrightFunded) · pass-rate · days-to-pass     [module]
  viz           equity · drawdown · monthly heatmap · mc_fan · r_hist · candles · themes   [module]
  report        HTML Report builder · cards · tables · Challenge/Live/Realistic suite      [module]
  ml            features · triple_barrier_labels · models · purged walk-forward            [module]
                · calibration · MetaLabeler · tree export (cloud-safe cBot codegen)
```

## Dependency graph

```
core ── indicators ── strategy ─┐
  │         │                   │
  ├── metrics ── sizing ── portfolio, challenge
  │         │
  ├── costs ── engine ── strategy
  │
  ├── data ── ml
  └── validation (metrics)      viz ── report
```

## The validation gauntlet (run in order, stop believing at the first failure)

1. Causality / look-ahead audit — enforced by construction + property tests.
2. Realistic fills + costs — `costs.CostModel`, gap-aware fills in `engine`.
3. **Monte-Carlo permutation test** — `validation.mcpt`; `p < 0.01` = real edge.
4. Walk-forward across regimes — `validation.walk_forward`.
5. Regime split (per-year, trend-vs-chop) — `validation.regime_*`.
6. Cost stress ×1/2/3 — `costs.cost_stress`.
7. Is-it-beta — `validation.is_it_beta`.
8. Parameter robustness (smooth plateau) — `validation.param_sweep`.
9. Honest forward projection — haircut ×0.85 (edge decay) × ~0.75 (size-down).

## Relationship to a host research repo

edgekit is a **standalone installable library** a research repo can depend on
(`pip install -e path/to/edgekit`). Migration is incremental: a handful of research
scripts are ported onto edgekit as reference recipes in `examples/`; the rest keep running
untouched, and new research is written against edgekit. edgekit never owns market data or
strategy IP — it is generic tooling.

## Testing philosophy

- **Causality property tests** (perturb-the-future) — the load-bearing correctness tests.
- **Regression pins** — pin known numeric results of the bundled templates so a refactor
  that silently changes them fails CI.
- **Statistical-validity tests** — e.g. a no-edge input must yield a non-significant
  permutation p-value (the gauntlet refuses to bless noise).
- **Identity/unit tests** for metrics and indicators.
- Every module ships its own `tests/test_<module>.py`.
