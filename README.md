# edgekit

A systematic-trading research toolkit: **load → backtest → prove-or-kill → size → ship.**

> Prime directive: *assume every edge is fake until proven otherwise. Your job is to
> disprove your own strategy — what survives is real.*

edgekit is the reusable core extracted from a large quant-research repo. It replaces
~280 copy-pasted research scripts with one installable, tested library: the same
indicator (`hawkes`) that was pasted 52 times, the trade-stats builder pasted ~47
times, the permutation test ~60 times — each now lives in exactly one place, with tests.

Free and open source under the [Apache 2.0 licence](LICENSE). Docs and a browser playground: https://www.edgekit.pro

## Install

Straight from GitHub, no clone needed (Python 3.10 or newer):

```bash
pip install "git+https://github.com/Atul-Ranjan12/edgekit.git"            # lean core: numpy + pandas only
pip install "edgekit[all] @ git+https://github.com/Atul-Ranjan12/edgekit.git"   # + charts, ML, parquet, dev tools
```

Or clone it to read, change and test the code:

```bash
git clone https://github.com/Atul-Ranjan12/edgekit.git
cd edgekit
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[all]"     # everything (viz + ml + io + dev)
pytest                      # the whole test suite
```

Smaller installs from a clone: `pip install -e .` (core), `pip install -e ".[viz]"` (+ matplotlib),
`pip install -e ".[ml]"` (+ scikit-learn / xgboost / lightgbm).

`import edgekit` always works on numpy+pandas alone; heavy deps load lazily only when
you call the code that needs them.

## Run the playground on your own machine

The playground at https://www.edgekit.pro/playground is a separate open-source project,
[edgekit-docs](https://github.com/Atul-Ranjan12/edgekit-docs). It has no server: the library runs in your
browser, and your data, code and API key stay on your machine. To run it locally (Node 20 or newer):

```bash
git clone https://github.com/Atul-Ranjan12/edgekit-docs.git
cd edgekit-docs
npm install
npm run dev                 # open http://localhost:3000/playground
```

It ships with a copy of this library. To try your own changes to edgekit in it, clone both repositories side
by side and run `python3 scripts/sync_playground.py` in edgekit-docs.

## The full pipeline

```python
import edgekit as ek

# 1. load + resample
bars = ek.data.load_bars("ohlcv.csv")
bars = ek.data.resample_ohlcv(bars, "4h")

# 2. causal backtest — an illustrative template strategy
trades = ek.strategy.SmaCross().backtest(bars)
stats  = ek.trade_stats(trades.r, dates=trades.date)      # PF, MAR, EV, Sharpe...

# 3. PROVE it — Monte-Carlo permutation test (p < 0.01 = real edge)
p = ek.validation.mcpt(trades.r.sum(), null_stat, n=1000)

# 4. size to a prop-firm drawdown budget (10% max / 5% daily)
sized = ek.sizing.size_to_dd(daily_r, dd_budget=0.095, account=100_000, daily_cap=0.045)

# 5. simulate the challenge + report
rate = ek.challenge.simulate(daily_pnl, ek.challenge.BRIGHTFUNDED)
ek.report.Report("Strategy").kpi_row(cards).write("report.html")
```

The bundled strategies (`ORB`, `SmaCross`) are deliberately plain, illustrative
templates — they exist to exercise the engine and the gauntlet end-to-end, not as tuned
edges. Bring your own strategy by subclassing `edgekit.strategy.BaseStrategy`.

## Modules

| Module | What it does |
|---|---|
| `core` | R-multiple + OHLC contract, `lag()`, Signal/Trade, reproducible RNG |
| `data` | load/fetch/resample/RTH-sessions/integrity/stitch/cache/splits · volume/dollar/imbalance bars · funding rates |
| `indicators` | atr · adx · donchian · hawkes · rsi · zscore · rolling-OLS hedge · half-life |
| `timeseries` | returns · vol · ACF · variance-ratio · Hurst · fracdiff · spectra · Kalman filter/beta · entropy · breaks |
| `sim` | GBM · Merton jumps · Heston · GARCH · regime-switching paths · antithetic/control-variate/Halton |
| `engine` | `run_bar_loop` (R workhorse + Strategy interface) · `run_backtest` (prop-firm) |
| `costs` | CostModel (fraction & pips) · `cost_stress` ×1/2/3 |
| `execution` | Almgren-Chriss · sqrt-impact law · TWAP/VWAP schedules · implementation shortfall |
| `microstructure` | Roll & Corwin-Schultz spreads · Amihud · Kyle lambda · VPIN · tick rule |
| `orderflow` | free order-flow + order-book data to your own disk · delta, CVD, footprint, volume profile · book imbalance, microprice, OFI, depth heatmap |
| `metrics` | trade_stats · equity_stats · sharpe/sortino/pf/max_dd/mar · MAE/MFE · PSR · edge decay · capacity |
| `risk` | VaR/CVaR (historical, Gaussian, Cornish-Fisher) · **EVT** (GPD, Hill) · drawdown shape |
| `dependence` | rank correlations · Gaussian/t copulas · tail dependence · correlation MST |
| `sizing` | risk_parity · hrp · vol_target · cppi · dd_throttle · size_to_dd |
| `allocate` | online allocation — Thompson sampling · UCB · EWMA weights · regret |
| `optimize` | mean-variance · efficient frontier · ERC · Ledoit-Wolf · Black-Litterman · MP denoising |
| `factors` | OLS/CAPM · factor exposures · Fama-MacBeth · Newey-West · event studies |
| `validation` | **the gauntlet** — permutation · pbo/cscv · deflated-sharpe · walk-forward · is-it-beta |
| `strategy` | `BaseStrategy` ABC + templates (ORB · SmaCross · BollingerRevert · HawkesBreakout · PairsCoint · CsMomentum · Carry) |
| `portfolio` | book combination · allocation sweep + OOS · correlation |
| `challenge` | prop-firm simulator (FTMO / CFT / BrightFunded) · pass-rate · days-to-pass |
| `monitor` | live-vs-backtest — CUSUM drift · PSR monitor · reconciliation · kill switch |
| `options` | Black-Scholes + Greeks · binomial trees · Merton jumps · SVI smile · variance swaps · hedge sim |
| `viz` / `report` | matplotlib charts + themes · self-contained HTML reports |
| `ml` | features · triple-barrier labels · purged walk-forward · models · feature importance · **cloud-safe tree export** |

## The validation gauntlet

Run in order; stop believing at the first failure.

1. **Causality** — indicators are unlagged; you `lag()` explicitly. Property tests perturb
   future bars and assert the past doesn't move.
2. **Realistic costs** — `CostModel`, gap-aware fills.
3. **Permutation (MCPT)** — `validation.mcpt`; `p < 0.01`.
4. **Walk-forward** — `validation.walk_forward`.
5. **Regime split** — `validation.regime_by_year` / `regime_by_adx`.
6. **Cost stress ×1/2/3** — `costs.cost_stress`.
7. **Is-it-beta** — `validation.is_it_beta`.
8. **Parameter robustness** — `validation.param_sweep` (smooth plateau, not a knife-edge).
9. **Honest forward** — haircut ×0.85 (edge decay) × ~0.75 (size-down).

## Playground

`edgekit.playground` is the harness behind the browser playground in edgekit-docs: it loads a strategy
from source, simulates it with enforced stops and marked-to-market drawdown, audits it for look-ahead,
and runs the gauntlet gate by gate, including a random-entry control (`random_twin`: same exits, same
trade frequency and side mix, entries at random). Everything returns plain JSON-safe dicts.

### What the harness knows (0.3.x)

- **Adjustable pass marks.** Every threshold of the gauntlet lives in `edgekit.playground.RULES` and can be overridden per call (`rules={"perm_p_fail": 0.01}`) or in the playground's Settings. Changed marks are reported with the verdict.
- **`regimes(code, bars)`** shows where a strategy earns and where it bleeds: trending or choppy, quiet or volatile, with or against the 200-bar trend, by holding time and by exit.
- **`compare_change(code, bars, changes)`** tests a change the way a research desk would. A filter is compared with removing the same number of trades at random; anything else gets a bootstrap error bar.
- **Entry-bar fills** are settled by the bar itself: an entry at the open that touches its stop is a loss; an entry inside a bar that then closes with the trade stays open.
- **Deflated Sharpe** is charged against the best Sharpe that the counted number of no-skill tries would show over the same amount of data.

### White paper

*An Audit and Nine Tests* explains what each test of the gauntlet does, why it works, and how it performed on 300 simulated markets where the truth is known. Read it at https://www.edgekit.pro/whitepaper or open [`paper/gauntlet.pdf`](paper/gauntlet.pdf). The simulations and figures are reproducible:

```bash
python paper/experiments.py && python paper/figures.py
```

## Design

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/BUILD_CONTRACT.md`](docs/BUILD_CONTRACT.md).
A standalone, installable library. R-multiple is the currency; causality is a tested
property; core stays numpy+pandas.

## Tests

```bash
pytest            # causality, statistical validity, and round-trip tests
```

The load-bearing ones: **causality property tests** (perturb future bars, assert the past
doesn't move), **no-edge-gives-non-significant-p** (the gauntlet refuses to bless noise),
and **tree-export round-trip** (cloud-safe cBot inference matches sklearn within 1e-6).

## Free order-flow data, on your own disk

Trades with their aggressor side, and order-book depth, from free public archives (no key, no account,
nothing passes through an edgekit server):

```bash
edgekit-orderflow BTCUSDT --start 2026-07-01 --end 2026-12-24   # six months of 1-minute order flow, about 40 MB
edgekit-orderflow BTCUSDT --kind bookDepth                      # resting size by distance from the mid (futures)
python examples/orderflow_sample.py                             # CVD, footprint, profile, depth and heatmap charts
```

```python
from edgekit import orderflow as of

bars = of.download_history("BTCUSDT", "2026-07-01", "2026-12-24")   # OHLCV + buy_volume, sell_volume, delta, trades, cvd
bars = of.fetch_flow_klines("BTCUSDT", "4h", "2018-01-01")          # years of bars with delta, no trade files needed
book = of.fetch_depth("BTCUSDT", 1000)                              # the live book
```

Sources, limits and every function: https://www.edgekit.pro/docs/api/orderflow

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

[Apache 2.0](LICENSE), copyright 2026 Atul Ranjan. Use it, change it, ship it, including commercially; keep the
licence and the [NOTICE](NOTICE) file with copies you pass on. edgekit is research software, provided
without warranty. Nothing in it is investment advice, and a backtest is not a promise of future results.
