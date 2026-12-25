# edgekit API Reference

> A systematic-trading research toolkit: **load → backtest → prove-or-kill → size → ship.**
> Prime directive: *assume every edge is fake until proven otherwise.*

This is the complete, source-derived API reference for `edgekit` v0.2.0. Every public
symbol below is copied faithfully from the code — signatures, defaults, and return
shapes are exact.

**Core conventions (read first):**

- The universal currency is the **R-multiple** — a trade's profit measured in units of
  its own initial risk (stop distance). Dollars are applied once, later, from a single
  sizing scalar; never baked into a strategy.
- **OHLC contract:** a `pandas.DataFrame` indexed by a tz-naive UTC `DatetimeIndex`, with
  float columns `open, high, low, close` (`volume`/`tick_volume` optional).
- **Causality:** indicators are returned *unlagged*; the caller lags them explicitly with
  `edgekit.core.lag`. Every strategy/sizing rolling stat is `.shift(1)` so bar `i` only
  ever sees information through `i-1`.
- **Lean core:** `import edgekit` needs only numpy + pandas. Heavy deps are optional
  extras loaded lazily: `[viz]` (matplotlib), `[ml]` (scikit-learn / xgboost / lightgbm),
  `[io]` (pyarrow).

Top-level convenience re-exports (available as `edgekit.<name>`): **all 25 submodules**
(`allocate, challenge, core, costs, data, dependence, engine, execution, factors,
indicators, metrics, microstructure, ml, monitor, optimize, options, portfolio, report,
risk, sim, sizing, strategy, timeseries, validation, viz`), plus well over a hundred
flat symbol re-exports: the core types (`OHLC, Signal, Trade, as_ohlc, lag,
trades_to_frame`), the engines (`EntryIntent, run_bar_loop, run_backtest`), costs
(`CostModel, cost_stress`), the keyless data fetchers and information-driven bars
(`fetch, fetch_binance_klines, fetch_stooq, fetch_coinbase, fetch_yahoo,
fetch_funding_rates, volume_bars, dollar_bars, imbalance_bars`), the report builders
(`Report, tear_sheet, three_report_suite`), and the public surfaces of `metrics, risk,
dependence, sim, timeseries, optimize, factors, options, microstructure, execution,
allocate, monitor` plus the `viz` chart vocabulary. The exact list is `__all__` in
`src/edgekit/__init__.py`.

---

## Table of contents

- [`core`](#core)
- [`data`](#data)
- [`indicators`](#indicators)
- [`timeseries`](#timeseries)
- [`sim`](#sim)
- [`engine`](#engine)
- [`costs`](#costs)
- [`microstructure`](#microstructure)
- [`orderflow`](#orderflow)
- [`execution`](#execution)
- [`metrics`](#metrics)
- [`risk`](#risk)
- [`dependence`](#dependence)
- [`optimize`](#optimize)
- [`factors`](#factors)
- [`options`](#options)
- [`sizing`](#sizing)
- [`allocate`](#allocate)
- [`validation`](#validation)
- [`portfolio`](#portfolio)
- [`challenge`](#challenge)
- [`monitor`](#monitor)
- [`viz`](#viz)
- [`report`](#report)
- [`strategy`](#strategy) — `BaseStrategy`, `ORB`, `SmaCross`, `BollingerRevert`, `HawkesBreakout`, `PairsCoint`, `CsMomentum`, `Carry`
- [`ml`](#ml) — `config`, `labeling`, `splits`, `features`, `models`, `metrics`, `importance`, `export`

---

## core

`edgekit.core` — shared conventions every module agrees on: the R-multiple, the OHLC
contract, the causal `lag()` primitive, the `Signal`/`Trade` dataclasses, and the
reproducible RNG. This is the vocabulary the rest of the library speaks.

### `as_ohlc`

```python
as_ohlc(df: pd.DataFrame) -> pd.DataFrame
```

Validate and normalise a bar frame to the OHLC contract: sorts the index, drops duplicate
timestamps (keep first), and checks the required `open/high/low/close` columns exist.
Does **not** resample or fill — that is the caller's decision.

- Returns: the cleaned OHLC `DataFrame` (monotone, unique index).
- Raises `ValueError` if columns are missing, `TypeError` if the index is not a `DatetimeIndex`.

```python
from edgekit.core import as_ohlc
bars = as_ohlc(raw_df)   # sorted, deduped, schema-checked
```

### `lag`

```python
lag(x, k: int = 1)
```

Causal shift: a value known only after a bar's close is pushed forward `k` bars. **The
single most important primitive in the library** — every indicator must be lagged before
a strategy acts on it, or the backtest reads the future. Works on numpy arrays and pandas
Series alike; leading positions become NaN.

- Returns: same type as input (numpy array in, numpy array out; Series in, Series out).

```python
from edgekit.core import lag
lagged = lag(atr_array, 1)   # arr[i] now reflects the value through bar i-1
```

### `Signal` (dataclass)

```python
Signal(direction: int, stop_dist: float, tag: str = "")
```

A strategy's intent to open a position on the *next* bar's open. `stop_dist` is the stop
distance in price units (the engine turns it into the R denominator); `direction` is +1
long, -1 short. Consumed by the prop-firm `run_backtest` engine.

### `Trade` (dataclass)

```python
Trade(entry_time, exit_time, direction: int, entry: float, exit: float,
      stop_dist: float, r: float, bars_held: int, tag: str = "", exit_reason: str = "")
```

One closed round-trip, priced in R. `r` is **net of costs**.

### `trades_to_frame`

```python
trades_to_frame(trades: list[Trade]) -> pd.DataFrame
```

Collect a list of `Trade` into the canonical trade DataFrame. Adds a `date` (exit date)
and `dir` (direction alias) column on top of the full record, because downstream
(metrics, sizing, viz) expects at minimum `date` + `r` + `dir`.

- Returns: DataFrame with columns `entry_time, exit_time, direction, entry, exit,
  stop_dist, r, bars_held, tag, exit_reason, date, dir` (empty frame with those columns +
  `date`/`dir` if `trades` is empty).
- Module constant `TRADE_COLUMNS` lists the base column order.

### `infer_bars_per_year`

```python
infer_bars_per_year(index: pd.DatetimeIndex) -> float
```

Estimate bars-per-year from the *median* bar spacing (robust to weekend gaps) — used to
annualise Sharpe. Falls back to `252.0` for fewer than 3 bars or a non-positive step.

### `bootstrap_rng`

```python
bootstrap_rng(seed: int = 11) -> np.random.Generator
```

The repo-wide seeded generator (default seed 11) so results are reproducible.

```python
from edgekit.core import bootstrap_rng
rng = bootstrap_rng()          # seed 11
```

**Module constant:** `OHLC = ("open", "high", "low", "close")`.

---

## data

`edgekit.data` — the data/preprocessing plumbing that feeds the causal engine: load bars,
resample to swing timeframes, mark DST-correct sessions, split chronologically, fetch from
Binance, and cache. It never looks at strategy signals, only the raw bar frame. Two enforced
rules: **holdout is sealed** (read once at the very end) and **sessions are DST-correct**
(anchored via `zoneinfo`, never a fixed UTC hour). Core deps numpy+pandas; parquet I/O
needs `pyarrow`.

**Module constants:** `REQUIRED_COLUMNS = ["open","high","low","close","tick_volume"]`;
`OHLCV_AGG` (first/max/min/last/sum); `TIMEFRAME_RULES = {"M15":"15min","M30":"30min",
"H1":"1h","H4":"4h","D1":"1D","W1":"W-FRI"}` (weekly anchored on Friday).

### `load_bars`

```python
load_bars(path: str | Path) -> pd.DataFrame
```

Load bars from a HistoryExporter CSV (`time_utc,open,high,low,close,tick_volume`) or a
processed `.parquet` split. Validates schema, sorts, drops duplicate timestamps (keep
first) so the frame is monotone and unique.

- Returns: OHLCV DataFrame indexed by `time_utc`.
- Raises `ValueError` on missing columns; `ImportError` (helpful message) if a parquet path
  is read without `pyarrow`.

```python
from edgekit import data
bars = data.load_bars("ohlcv_5m.csv")
```

### `resample_ohlcv`

```python
resample_ohlcv(df, rule: str, label: str = "left", closed: str = "left") -> pd.DataFrame
```

Downsample OHLCV bars to a coarser `rule` (a `TIMEFRAME_RULES` key like `"H4"` or a raw
pandas offset alias). `label="left"`/`closed="left"` stamp each bar with the timestamp of
its OPEN and include the left edge — the causal convention, so a strategy acting at a bar's
timestamp only sees bars that have closed. Empty weekend daily/weekly buckets are dropped
(requiring positive volume).

```python
h4 = data.resample_ohlcv(bars, "H4")   # first open, max high, min low, last close, summed vol
```

### `to_tz`, `to_ny`

```python
to_tz(index, tz: str) -> pd.DatetimeIndex
to_ny(index) -> pd.DatetimeIndex
```

Convert a bar index to timezone `tz` (`to_ny` is the America/New_York shortcut). tz-naive
input is assumed UTC and localized before conversion — the DST-correct way to reason about
session boundaries.

### `minute_of_day`

```python
minute_of_day(index, tz: str = "America/New_York") -> np.ndarray
```

Minutes since local midnight (`hour*60 + minute`) in timezone `tz` — the primitive behind
every session mask, DST-correct because it reads the wall clock in `tz`.

### `rth_mask`

```python
rth_mask(index, start: str = "09:30", end: str = "16:00",
         tz: str = "America/New_York") -> np.ndarray
```

Boolean mask selecting regular-trading-hours bars (default US cash 09:30–16:00 NY).
Left-inclusive, right-exclusive (`start <= t < end`), so the 16:00 close bar is excluded.
Handles overnight windows (`start > end`) by OR-ing the wrap-around.

```python
mask = data.rth_mask(bars.index)      # 09:30 NY in, 16:00 NY out
session = bars[mask]
```

### `integrity_report`

```python
integrity_report(df: pd.DataFrame, bar_minutes: int) -> dict
```

Describe what the data actually is: span, gaps, suspect bars. A gap is a step larger than
one bar interval; Friday→Sunday/Monday weekend gaps are counted separately from intraweek
gaps (which indicate missing data).

- Returns dict keys: `bars, start, end, bar_minutes, span_days, zero_range_bars,
  weekend_gaps, intraweek_gaps, intraweek_gap_bars_missing, largest_intraweek_gaps` (list
  of `{at, gap}`), `median_range_pips, spike_bars_range_gt_20x_median, bad_ohlc_bars`.

```python
rep = data.integrity_report(bars, bar_minutes=5)
print(rep["intraweek_gaps"], rep["weekend_gaps"])
```

### `stitch`

```python
stitch(frames: list[pd.DataFrame]) -> pd.DataFrame
```

Concatenate bar frames from multiple epochs into one series, dedup overlapping timestamps
(keep first) and sort. NB: a real time gap between epochs survives the stitch — don't run
one continuous backtest across it. Returns an empty frame if all inputs are empty/None.

### `Split` (NamedTuple) and `chronological_split`

```python
class Split(NamedTuple): train; val; holdout
chronological_split(df, train: float = 0.6, val: float = 0.2) -> Split
```

Chronological train/validation/holdout split by *row-count fractions* (splitting by
position, not shuffling, preserves the arrow of time). Holdout is everything after
train+val — the **sealed set read once at the very end**; tuning on it is forbidden.

```python
sp = data.chronological_split(bars, train=0.6, val=0.2)
model.fit(sp.train)   # never touch sp.holdout until the very end
```

### `fetch_binance_klines`

```python
fetch_binance_klines(symbol: str, interval: str, start,
                     out: str | Path | None = None) -> pd.DataFrame
```

Download klines from the Binance public REST API into the loader format. Paginates forward
from `start` (datetime/str/UTC-ms) in 1000-bar pages, retrying on transient errors, until
~now; dedups by open time and sorts. Stdlib `urllib` only (no `requests`/API key).
`tick_volume` holds Binance trade count. If `out` is given, also writes a
HistoryExporter-style CSV.

- Returns: frame indexed by `time_utc` with `open,high,low,close,tick_volume`.
- Raises `ValueError` on an unsupported `interval` (known: `1m,3m,5m,15m,30m,1h,2h,4h,6h,8h,12h,1d,3d,1w`).

```python
df = data.fetch_binance_klines("SOLUSDT", "5m", "2018-01-01", out="solusdt_5m.csv")
```

### `hashed_parquet_cache`

```python
hashed_parquet_cache(key_parts, builder: Callable[[], pd.DataFrame],
                     cache_dir: str | Path) -> pd.DataFrame
```

Memoize an expensive DataFrame build to a content-keyed parquet file. The filename is a
hash of `key_parts` (any JSON-able values); if it exists it's read, otherwise `builder()`
runs and its result is written. Change any key part → fresh build (no stale-cache bug).
Needs `pyarrow`.

```python
df = data.hashed_parquet_cache(["SOLUSDT", 5, {"tf": "H4"}], build_fn, "cache/")
```

### Other keyless fetchers (signatures only)

```python
fetch(source: str, symbol: str, interval: str = "1d", start=None, end=None,
      out: str | Path | None = None) -> pd.DataFrame      # one common entry point over the sources below
fetch_stooq(symbol: str, interval: str = "d", start=None, end=None) -> pd.DataFrame
fetch_coinbase(product: str = "BTC-USD", granularity: int = 86400, start=None, end=None) -> pd.DataFrame
fetch_yahoo(symbol: str, interval: str = "1d", start=None, end=None) -> pd.DataFrame
```

### `fetch_funding_rates`

```python
fetch_funding_rates(symbol: str = "BTCUSDT", limit: int = 1000) -> pd.DataFrame
```

Fetch perpetual funding-rate history from Binance futures
(`fapi/v1/fundingRate`, keyless, stdlib transport): at most `limit` <= 1000
most-recent settlements (~8h apart, so ~333 days per call). Funding is the carry of a
perpetual — the natural input to `edgekit.strategy.Carry` on a crypto universe.
Offline or blocked, raises a clear `ConnectionError` instead of an opaque urllib
traceback.

- Returns: frame indexed by `time_utc` (tz-naive UTC, sorted, de-duplicated) with one
  float `rate` column (per-interval funding fraction; longs pay shorts when positive).

### `volume_bars`

```python
volume_bars(df: pd.DataFrame, threshold: float) -> pd.DataFrame
```

Resample time bars into **volume bars**: one bar per `threshold` units traded, so
busy periods produce many bars and dead ones few — per-bar returns are closer to
i.i.d. (the Lopez de Prado argument for information-driven bars). `df` is an
OHLC-contract frame with a `volume`/`tick_volume` column. Each output bar is stamped
with the timestamp of the LAST source bar in its bucket (the completion time), so
acting on a bar at its own timestamp never reads the future. The final partial bucket
is kept. Raises `ValueError` for a non-positive threshold.

- Returns: OHLCV bars (`open/high/low/close/volume`) indexed by `time_utc`.

### `dollar_bars`

```python
dollar_bars(df: pd.DataFrame, threshold: float) -> pd.DataFrame
```

Like `volume_bars` but the running total is `close * volume` — traded value, not unit
count. More stable across long histories: when the price 10x-es, a fixed unit-volume
threshold silently 10x-es the value per bar, while a dollar threshold keeps bars
economically comparable. Same bucketing, completion-time stamping, and partial-bucket
handling as `volume_bars`.

### `imbalance_bars`

```python
imbalance_bars(df: pd.DataFrame, threshold: float) -> pd.DataFrame
```

Resample time bars into **imbalance bars**: each source bar's volume is signed by the
tick rule (`edgekit.microstructure.tick_rule`, lazily imported) and accumulated; when
`|Σ sign·volume|` crosses `threshold` the bar closes and the accumulator resets.
One-sided flow — the footprint of informed trading — mints bars quickly, so these
bars oversample exactly the periods where prices are being pushed. The final partial
bucket is kept. Raises `ValueError` for a non-positive threshold.

---

## indicators

`edgekit.indicators` — vectorised technical indicators, the single home for logic that was
copy-pasted across ~90 research scripts. **Every function returns a numpy array aligned to
the input bars, computed *through* bar `i` inclusive — values are NOT lagged.** A strategy
must `edgekit.core.lag` them before acting. Keeping the lag at the call site is deliberate:
it makes the causality decision visible and testable.

### `true_range`

```python
true_range(h, l, c) -> np.ndarray
```

Wilder true range. First bar falls back to high−low (no prior close). Always ≥ 0.

### `atr`

```python
atr(h, l, c, n: int = 20, wilder: bool = False) -> np.ndarray
```

Average true range. `wilder=False` = simple rolling mean (the common default); `wilder=True` =
Wilder smoothing (ewm alpha=1/n).

```python
from edgekit import indicators as ind
from edgekit.core import lag
N = lag(ind.atr(bars.high, bars.low, bars.close, 20), 1)
```

### `atr_log`

```python
atr_log(h, l, c, n: int = 84) -> np.ndarray
```

Log-space ATR (Wilder ewm on log true range) — the volatility normaliser used by the
Hawkes volatility filter.

### `adx`

```python
adx(h, l, c, n: int = 14) -> np.ndarray
```

Wilder ADX (trend-strength), ported verbatim from the repo's `wadx`/`adxf`.

### `sma`, `ema`

```python
sma(x, n: int) -> np.ndarray
ema(x, n: int) -> np.ndarray
```

Rolling simple mean; exponential mean (`ewm(span=n, adjust=False)`).

### `donchian`

```python
donchian(h, l, n: int = 20) -> tuple[np.ndarray, np.ndarray]
```

Rolling channel: `(upper = highest high over n, lower = lowest low over n)`. NOT lagged —
lag it (`lag(upper, 1)`) before a breakout rule acts on it.

```python
up, lo = ind.donchian(bars.high, bars.low, 20)
```

### `rsi`

```python
rsi(c, n: int = 14) -> np.ndarray
```

Wilder RSI, bounded [0,100]. `n=2` is the fast mean-reversion variant.

### `zscore`

```python
zscore(x, win: int) -> np.ndarray
```

Rolling z-score of a series over `win` bars.

### `hawkes`

```python
hawkes(x, kappa: float) -> np.ndarray
```

Hawkes self-exciting intensity: `o[i] = o[i-1]*exp(-kappa) + x[i]`, scaled by kappa. A
decaying-memory accumulator — spikes in `x` excite the intensity, which then decays. Used
as a volatility-clustering filter (NeuroTrader).

### `hawkes_vol_expansion`

```python
hawkes_vol_expansion(h, l, c, atr_lb: int = 84, kappa: float = 0.1,
                     median_win: int = 42) -> np.ndarray
```

Boolean expansion filter: True when the Hawkes intensity of normalised range sits above
its rolling median (volatility is expanding) — a generic volatility-regime gate. NOT lagged.

### `rolling_beta`

```python
rolling_beta(y, mkt, win: int) -> np.ndarray
```

Causal rolling beta of `y` on `mkt` (cov/var over the trailing window).

### `residualize`

```python
residualize(ret, mkt, win: int) -> np.ndarray
```

Strip the market factor: `ret - beta*mkt` using a causal rolling beta — the
residual-momentum (market-neutral) construction.

### `rolling_ols_hedge`

```python
rolling_ols_hedge(y, x, win: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]
```

Causal rolling OLS of y on x. Returns `(alpha, beta, residual spread)` — the pairs/stat-arb
hedge ratio (a lightweight Kalman substitute).

### `half_life`

```python
half_life(spread) -> float
```

Ornstein-Uhlenbeck half-life of mean reversion via an AR(1) fit on the spread. Small
half-life = fast reversion (a tradeable pair); `inf` if non-reverting.

```python
hl = ind.half_life(spread_series)   # < ~60 bars = a live pair
```

### `cross_sectional_rank`

```python
cross_sectional_rank(matrix: pd.DataFrame) -> pd.DataFrame
```

Row-wise rank in [0,1] across assets (columns) — the cross-sectional momentum/reversal
signal (row = one date, column = one instrument).

---

## timeseries

`edgekit.timeseries` — time-series statistics and state-space tools: return/volatility
transforms, autocorrelation and stationarity diagnostics, Kalman filters, GARCH, HMM
regimes, fractional differencing, structural-break events, and spectral analysis.
numpy + pandas only.

Core toolkit (signatures only; full docstrings in the source):

```python
returns(prices, log: bool = False) -> np.ndarray
log_returns(prices) -> np.ndarray
rolling_volatility(rets, window: int = 20, periods_per_year: float | None = None) -> np.ndarray
ewma_volatility(rets, lam: float = 0.94) -> np.ndarray
realized_vol(rets, window: int = 20) -> np.ndarray
acf(x, nlags: int = 40) -> np.ndarray
pacf(x, nlags: int = 40) -> np.ndarray
autocorr(x, lag: int = 1) -> float
ljung_box(x, lags: int = 10) -> dict
variance_ratio(prices, k: int = 2) -> float
hurst_exponent(x, max_lag: int = 50) -> float
adf_stat(x, lags: int = 1) -> float
stationarity_report(x) -> dict
difference(x, d: int = 1) -> np.ndarray
seasonal_decompose(series, period: int) -> dict
make_features(df: pd.DataFrame, windows=(5, 20, 60), lags=(1, 2, 3, 5), calendar: bool = True) -> pd.DataFrame
add_lags(df: pd.DataFrame, cols, lags=(1, 2, 3)) -> pd.DataFrame
kalman_hedge(y, x, delta: float = 1e-4, r: float = 1.0) -> dict
ou_params(spread) -> dict
garch11(rets, max_iter: int = 200) -> dict
hmm_two_state(x, iters: int = 100, seed: int = 0) -> dict
```

### `fracdiff`

```python
fracdiff(series: pd.Series, d: float, threshold: float = 1e-4) -> pd.Series
```

Fixed-width fractional differencing — FFD (Lopez de Prado, AFML ch. 5). Applies the
binomial expansion of `(1-B)^d` with a fixed-width weight window, truncating once
`|w_k| < threshold` (recursion `w_0 = 1`, `w_k = -w_{k-1}*(d-k+1)/k`). `d=0` is the
identity, `d=1` the first difference; `0 < d < 1` sheds the unit root while keeping
memory of the level. In practice, sweep `d` upward and stop at the smallest value
whose output passes an ADF test.

- Returns: Series aligned to the input with `width-1` leading NaNs (the fixed-window
  warmup).

### `cusum_breaks`

```python
cusum_breaks(series, threshold: float = 5.0) -> list
```

Symmetric CUSUM filter on standardized first differences — the event sampler.
Accumulates positive and negative standardized diffs separately (`S+ = max(0, S+ + z)`,
`S- = min(0, S- + z)`) and records an event — then resets both — whenever either side
breaches `threshold` standard-deviation units, i.e. the *level* has run `threshold`
diff-sigmas from its last reset. Use it to sample bars where something actually
happened instead of on the clock.

- Returns: list of index labels where events fire (empty if none, or if the diffs are
  degenerate).

### `periodogram`

```python
periodogram(series) -> tuple[np.ndarray, np.ndarray]
```

Raw periodogram `(freq, power)`: demean, real FFT, `|X_f|^2 / n` at the `rfft`
frequencies `0..0.5` in **cycles/bar** (a pure cycle of period `P` bars spikes at
`1/P`). Inconsistent estimator (~100% per-bin relative variance) — eyeball peaks
here, estimate levels with `spectral_density`.

### `spectral_density`

```python
spectral_density(series, n_smooth: int = 7) -> tuple[np.ndarray, np.ndarray]
```

Daniell-smoothed periodogram `(freq, power)` — a consistent spectrum estimate.
Averages each raw bin with its neighbours over a flat window of `n_smooth` bins
(forced odd; edges handled by reflection): variance cut by ~1/m at the price of
resolution smeared over m adjacent frequencies. Returns the raw periodogram
unchanged when the series is shorter than the window.

### `shannon_entropy`

```python
shannon_entropy(series, bins: int = 10, window: int = 100) -> pd.Series
```

Rolling Shannon entropy (bits): each window's values are histogrammed into `bins`
equal-width bins over the *window's own* range and `H = -sum p_k log2 p_k` reported.
High (near `log2(bins)`) = spread-out/unpredictable; low = concentrated, structured.
Feed it returns, not levels. Series aligned to the input with `window-1` leading NaNs
(NaN also for constant windows).

### `kalman_filter`

```python
kalman_filter(y, process_var: float = 1e-5, obs_var: float = 1e-3) -> pd.Series
```

Local-level Kalman filter — the causal, adaptive moving average. A hidden random-walk
level observed through noise; returns the a-posteriori level at each bar using only
data through that bar, so it is safe to lag and trade on. The one real knob is the
ratio `process_var/obs_var`: small = stiff/smooth, large = responsive; steady-state
gain `~sqrt(process_var/obs_var)` (defaults give ~10 bars of effective memory).

- Returns: filtered level Series aligned to `y` (NaN until the first finite
  observation, which initialises the state).

### `dynamic_beta`

```python
dynamic_beta(y, x, process_var: float = 1e-5, obs_var: float = 1e-3) -> pd.Series
```

Time-varying regression slope via a random-walk-coefficient Kalman filter:
`y_t = beta_t * x_t + v` with `beta_t = beta_{t-1} + w` — the single-coefficient
sibling of `kalman_hedge` (no intercept state; demean or use `kalman_hedge` when one
is needed). Tracks a genuinely drifting exposure with `~sqrt(obs_var/process_var)`
bars of lag instead of dragging a full rolling-OLS window. Starts diffuse
(`beta_0 = 0`, `P_0 = 1`).

- Returns: filtered beta Series (indexed like `y` when it is a Series).

---

## sim

`edgekit.sim` — Monte-Carlo world-building: price-path models that each relax exactly
one GBM lie (jumps, stochastic volatility, discrete-time clustering, regimes) plus the
variance-reduction toolkit (antithetic pairs, control variates, quasi-Monte-Carlo).
Discretisation is opinionated: GBM/Merton exponentiate exact log increments (no Euler
drift bias, strictly positive paths); Heston uses full-truncation Euler. numpy +
pandas only; every stochastic function takes `rng` and defaults to
`edgekit.core.bootstrap_rng()` — identical seeds give identical worlds.

### `gbm_paths`

```python
gbm_paths(s0: float, mu: float, sigma: float, t: float = 1.0, steps: int = 252,
          n_paths: int = 1000, rng: np.random.Generator | None = None) -> np.ndarray
```

Geometric Brownian motion, exact log-space discretisation:
`S_{k+1} = S_k * exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z)` — exact in distribution
at the grid points (`E[S_T] = s0*exp(mu*t)` regardless of step count), strictly
positive. `mu`/`sigma` annualised; `t` in years.

- Returns: `(n_paths, steps+1)` array; column 0 is `s0`.

### `merton_paths`

```python
merton_paths(s0: float, mu: float, sigma: float, lam: float, jump_mu: float,
             jump_sigma: float, t: float = 1.0, steps: int = 252,
             n_paths: int = 1000, rng: np.random.Generator | None = None) -> np.ndarray
```

Merton jump-diffusion: GBM plus compound-Poisson log-jumps. Per step
`N ~ Poisson(lam*dt)` jumps add `N(jump_mu*N, jump_sigma^2*N)` to the log increment
(`lam` = jumps/year; negative `jump_mu` = crash model). Drift is *not*
jump-compensated — turning jumps on visibly shifts the terminal mean (deliberate).

- Returns: `(n_paths, steps+1)` array of strictly positive prices.

### `heston_paths`

```python
heston_paths(s0: float, mu: float, v0: float, kappa: float, theta: float, xi: float,
             rho: float, t: float = 1.0, steps: int = 252, n_paths: int = 1000,
             rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]
```

Heston stochastic volatility via full-truncation Euler: `dv = kappa(theta - v)dt +
xi sqrt(v) dW_v`, `corr(dW_s, dW_v) = rho` (equities: `rho < 0`, the leverage
effect). `max(v, 0)` is used in both drift and diffusion — the least-biased simple
Euler fix.

- Returns: `(S, V)` — prices and variances, each `(n_paths, steps+1)`; `V[:, 0] = v0`,
  `V >= 0` everywhere.

### `garch_paths`

```python
garch_paths(mu: float, omega: float, alpha: float, beta: float, n: int = 1000,
            n_paths: int = 100, rng: np.random.Generator | None = None) -> np.ndarray
```

GARCH(1,1) *return* paths (not prices) — volatility clustering in discrete time:
`sigma_t^2 = omega + alpha*eps_{t-1}^2 + beta*sigma_{t-1}^2`, gaussian shocks. The
recursion starts at the unconditional variance `omega/(1-alpha-beta)` so paths are
stationary from bar one. Raises `ValueError` unless `alpha + beta < 1`.

- Returns: `(n_paths, n)` array of returns — compound them yourself for equity curves.

### `regime_switching_paths`

```python
regime_switching_paths(mu: tuple[float, float] = (0.0008, -0.0005),
                       sigma: tuple[float, float] = (0.008, 0.025),
                       p_stay: tuple[float, float] = (0.98, 0.95),
                       n: int = 1000, n_paths: int = 100,
                       rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]
```

Two-state Markov regime-switching returns: state 0 draws `N(mu[0], sigma[0]^2)`,
state 1 draws `N(mu[1], sigma[1]^2)`; each bar the chain stays with probability
`p_stay[state]`, else flips. Defaults = quiet drift-up vs volatile drift-down with
sticky transitions. All paths start in state 0.

- Returns: `(returns, states)`, both `(n_paths, n)`; `states` an int array of 0/1.

### `antithetic`

```python
antithetic(n: int, d: int = 1, rng: np.random.Generator | None = None) -> np.ndarray
```

Antithetic standard normals: the second half is the negated first half, so every odd
sample moment is exactly zero (even `n`) and monotone estimators get negatively
correlated pairs — variance reduction for free. Odd `n` truncates the last pair.

- Returns: `(n, d)` array; rows `i` and `i + n//2` sum to zero for even `n`.

### `control_variate`

```python
control_variate(y, x, x_true_mean: float) -> dict
```

Control-variate estimator of `E[y]` using a correlated `x` with known mean:
`beta = cov(y,x)/var(x)`, `y_cv = y - beta*(x - x_true_mean)` — unbiased with variance
shrunk by `1 - corr(y,x)^2`. Classic use: price an exotic with the analytic-BS
vanilla on the same paths as the control.

- Returns: `{"estimate", "beta", "var_reduction"}` (`var_reduction` = fraction of
  variance removed, 0 → useless, →1 perfect).

### `halton`

```python
halton(n: int, d: int = 1) -> np.ndarray
```

Halton low-discrepancy sequence: `n` points in `(0,1)^d`, dimension `j` the van der
Corput radical-inverse in the `j`-th prime base. Fills the cube evenly, so running
means converge like `log(n)/n` instead of `1/sqrt(n)`. Deterministic (no `rng`);
index starts at 1 so 0 never appears. Beyond ~10 dimensions the high-base coordinates
correlate — scramble or use fewer dims.

- Returns: `(n, d)` array, every entry strictly inside (0, 1).

### `quasi_normals`

```python
quasi_normals(n: int, d: int = 1) -> np.ndarray
```

Quasi-random standard normals: `halton` pushed through the normal inverse-CDF
(Acklam, from `edgekit.risk`). The low-discrepancy structure survives the monotone
transform — quasi-Monte-Carlo convergence on smooth payoffs. Deterministic; `(n, d)`
array, all values finite.

---

## engine

`edgekit.engine` — two backtest engines. Both obey the no-look-ahead contract: a strategy
sees bars up to and including the closed bar `i`; fills happen at the OPEN of the next bar
(or gap-aware at bar `i`).

### `EntryIntent` (dataclass)

```python
EntryIntent(direction: int, level: float, stop_dist: float)
```

A strategy's entry decision on bar `i`. `direction` +1/-1; `level` the trigger price (the
engine fills gap-aware at `max(level, open)` for longs so a gap-through fills at the open,
never the stale level); `stop_dist` the stop distance in price units (the R denominator).

### `Strategy` (Protocol)

```python
class Strategy(Protocol):
    name: str
    def prepare(self, bars) -> dict: ...
    def entry(self, bars, P: dict, i: int) -> EntryIntent | None: ...
    def exit(self, bars, P: dict, pos: dict, i: int) -> float | None: ...
```

The research-strategy interface consumed by `run_bar_loop` (runtime-checkable). `prepare`
precomputes indicator arrays once (the `P` dict); `entry` returns an `EntryIntent` or None
when flat; `exit` returns an exit price or None while in a position. Implementations live
in `edgekit.strategy`.

### `run_bar_loop`

```python
run_bar_loop(bars, strategy: Strategy, cost: CostModel | None = None,
             warmup: int = 210, bars_per_day: float = 6.0) -> pd.DataFrame
```

The research workhorse. Run a `Strategy` bar-by-bar, one position at a time, with gap-aware
fills, pessimistic stops, and cost charged in R. `bars_per_day` converts hold-in-bars to
days for the swap cost (H4 = 6/day).

- Returns: the canonical trade DataFrame (`trades_to_frame`): one row per closed trade with
  net R in `r`, exit date in `date`, plus `dir` and `bars_held`.

```python
from edgekit.engine import run_bar_loop
from edgekit.strategy import SmaCross
trades = run_bar_loop(bars, SmaCross(), warmup=210, bars_per_day=6)
```

### `fill_entry`, `fill_stop`

```python
fill_entry(level: float, open_price: float, direction: int) -> float
fill_stop(stop: float, open_price: float, direction: int) -> float
```

Gap-aware entry fill (a long gapping up fills at the open, not the stale level); pessimistic
stop fill (a gap-through fills at the worse of stop/open). Helpers used inside the loop.

### `EngineConfig` (dataclass)

```python
EngineConfig(cost: PipCostModel = PipCostModel(), lots: float = 1.0, rr: float = 3.0,
             min_stop_pips: float = 3.0, max_stop_pips: float = 40.0,
             account_size: float = 100_000.0, daily_loss_cap_pct: float = 4.0,
             overall_loss_cap_pct: float = 8.0, eod_hour_utc: int = 21,
             warmup_bars: int = 100, pip: float = 1e-4)
```

Config for the fixed-RR prop-firm engine. `rr` sets `TP distance = rr * stop distance`.
Property `pip_usd` = `cost.pip_value_per_lot * lots`.

### `BacktestResult` (dataclass)

```python
BacktestResult(trades: pd.DataFrame, equity: pd.Series, config: EngineConfig,
               ambiguous_bars: int, halted_days: list = [], overall_halt_at: str | None = None)
```

Result bundle of `run_backtest`. `trades` columns include `entry_time, exit_time,
direction, entry, exit, stop_pips, pips, usd, r, bars_held, tag, exit_reason`.

### `run_backtest`

```python
run_backtest(df, strategy: BracketStrategy, cfg: EngineConfig | None = None) -> BacktestResult
```

Event-driven fixed-RR prop-firm engine with safety rails. Fills a signal at the next bar's
open; `TP = rr * stop`; if a bar touches both SL and TP it counts as SL (pessimistic).
Enforces an EOD flatten, a per-day loss cap (no new entries once breached), and an overall
equity-floor circuit breaker. A `BracketStrategy` is `Callable[[pd.DataFrame, int], Signal
| None]`, polled on closed bar `i` when flat.

```python
from edgekit.engine import run_backtest, EngineConfig
from edgekit.core import Signal

def my_strat(df, i):
    if breakout(df, i):
        return Signal(direction=1, stop_dist=20.0, tag="brk")
    return None

res = run_backtest(df, my_strat, EngineConfig(rr=3.0, account_size=100_000))
print(res.equity.iloc[-1], res.overall_halt_at)
```

---

## costs

`edgekit.costs` — transaction-cost models and the cost-stress harness. Two conventions:
crypto expresses cost as a fraction of price, FX as pips. The decisive test is always the
same: re-run at 1x/2x/3x cost — a real edge degrades gracefully, a fake one collapses.

### `CostModel` (frozen dataclass)

```python
CostModel(spread_rt: float = 0.0012, swap_day: float = 0.0002)
```

Fraction-of-price cost model (the crypto convention). `spread_rt` = round-trip
spread as a fraction of price (0.0012 = 12 bps); `swap_day` = financing/swap per day held.

- `r_cost(entry_price, risk_per_unit, days) -> float` — cost of one round trip expressed in
  R (`(spread_rt*price + swap_day*price*days) / risk_per_unit`; 0.0 if `risk_per_unit <= 0`).
- `scaled(mult) -> CostModel` — a copy with both components multiplied (the cost-stress knob).

```python
from edgekit.costs import CostModel
cost = CostModel()                 # 12 bps round-trip + 2 bps/day
double = cost.scaled(2.0)
```

### `PipCostModel` (frozen dataclass)

```python
PipCostModel(spread_pips: float = 0.5, slippage_pips_per_side: float = 0.2,
             commission_per_lot_rt: float = 3.0, pip_value_per_lot: float = 10.0)
```

Pips-based cost model (the FX/index convention, used by `EngineConfig`).

- Property `cost_pips` = `spread_pips + 2*slippage_pips_per_side + commission_per_lot_rt/pip_value_per_lot`.
- `scaled(mult) -> PipCostModel` (scales spread/slippage/commission; keeps pip value).

### `cost_stress`

```python
cost_stress(run_fn: Callable[[CostModel], dict], base: CostModel | None = None,
            mults=(1.0, 2.0, 3.0)) -> dict
```

Re-run a strategy at escalating cost and return `{mult: metrics}`. `run_fn` takes a
`CostModel` and returns a metrics dict (e.g. from `trade_stats`). Survivor rule of thumb:
PF must stay > 1 at 2x and 3x. Re-exported as `edgekit.validation.cost_stress` (gauntlet
step 6).

```python
from edgekit.costs import cost_stress
from edgekit.strategy import SmaCross
def run(cost): return trade_stats(SmaCross().backtest(bars, cost=cost).r)
grid = cost_stress(run)          # {1.0: {...}, 2.0: {...}, 3.0: {...}}
```

---

## orderflow

`edgekit.orderflow` — real order flow and order-book data from free public sources, downloaded to
your own disk, plus the measures and loaders that turn it into something a strategy can use. Sign
convention: +1 the buyer crossed the spread, -1 the seller did.

| Group | Functions |
|---|---|
| Download | `download_history(symbol, start, end, out_dir, kind, market, bars)`, `history_urls`, `download`; command line `edgekit-orderflow` |
| Trades | `load_agg_trades`, `fetch_agg_trades`, `load_tardis_trades`, `as_trades`, `flow_bars(trades, rule)`, `fetch_flow_klines`, `add_flow`, `has_flow` |
| Measures | `delta`, `cvd(bars, window=None)`, `delta_divergence`, `absorption`, `large_trades`, `footprint`, `footprint_imbalance`, `volume_profile` |
| Book | `fetch_depth`, `record_depth`, `load_book_snapshots`, `book_arrays`, `load_book_depth`, `depth_band_imbalance`, `spread`, `book_imbalance`, `microprice`, `ofi`, `depth_curve`, `slippage`, `walls`, `book_heatmap` |

`download_history` turns each day of raw trades into flow bars (OHLCV, `buy_volume`, `sell_volume`,
`delta`, `trades`, `vwap`, `cvd`) and deletes the raw file unless `keep_raw=True`; days already on
disk are skipped. `kind` is `aggTrades` (spot or futures), `bookDepth` or `metrics` (futures only).
All measures are causal but include their own bar: `lag()` them before deciding with them. Trades go
back years; the full order book has no free history, only depth bands and sample days. Charts:
`viz.cvd_panel`, `footprint_chart`, `volume_profile_chart`, `depth_chart`, `book_heatmap_chart`.

## microstructure

`edgekit.microstructure` — liquidity and flow-toxicity estimators read off plain
close/high/low/volume bars (no order book required). Two families: **spread
estimators** (`roll_spread`, `corwin_schultz`) recover the effective bid-ask spread
from price dynamics alone; **impact/toxicity estimators** (`amihud`, `kyle_lambda`,
`vpin`) measure how much price a unit of volume buys and how one-sided the flow is.
Rolling outputs at bar `t` use only bars `<= t` — `core.lag` before a strategy acts.
numpy + pandas only (normal CDF via `math.erf`).

### `tick_rule`

```python
tick_rule(close) -> np.ndarray
```

Tick-rule trade signs: +1 after an uptick, -1 after a downtick, carried forward on no
change (first bar defaults to +1). The classic aggressor-side proxy without quotes.

- Returns: array of +1.0/-1.0, same length as the input.

### `roll_spread`

```python
roll_spread(close) -> float
```

Roll (1984) effective spread `2*sqrt(-cov(dp_t, dp_{t-1}))`: bid-ask bounce makes
successive price changes negatively autocorrelated, and under iid bounce that
autocovariance equals `-s^2/4`.

- Returns: spread in *price units*, or `nan` when the autocovariance is non-negative
  (the model has nothing to say — pretending otherwise would fabricate a spread).

### `corwin_schultz`

```python
corwin_schultz(high, low) -> pd.Series
```

Corwin-Schultz (2012) two-day high-low spread estimator: the one-day squared log
range contains variance + spread while the two-day range contains twice the variance
but the *same* spread — differencing them isolates the spread without quotes.

- Returns: Series of proportional (fractional) spreads indexed like the input, first
  element NaN, negatives clipped to 0.

### `amihud`

```python
amihud(close, volume, window: int = 21) -> pd.Series
```

Amihud (2002) illiquidity: rolling mean of `|return| / dollar volume`, scaled by
1e6 — how much absolute return one currency unit of trading moves. High Amihud =
thin market.

- Returns: Series indexed like the input, NaN until the window fills.

### `kyle_lambda`

```python
kyle_lambda(close, volume, window: int = 63) -> pd.Series
```

Kyle's lambda: rolling OLS slope of price change on signed volume (net flow proxied
as `tick_rule(close) * volume`), i.e. `cov(dP, sv)/var(sv)` over the window — the
price of adverse selection, in price-per-unit-volume. Bigger lambda, dearer size.

- Returns: Series of rolling slopes, NaN until the window fills.

### `vpin`

```python
vpin(close, volume, n_buckets: int = 50, window: int = 50) -> pd.Series
```

VPIN — Volume-synchronised Probability of INformed trading (Easley et al.), in
[0, 1]. Bulk volume classification splits each bar's volume into buy/sell fractions
`Phi(z)` / `1 - Phi(z)` (z = standardised price change); volume accumulates into
`total_volume/n_buckets`-sized buckets, each contributing `|buys - sells|/bucket
volume`; VPIN is the mean over the trailing `window` buckets. Note the defaults
(50/50) yield a single reading at the end of the sample — use more buckets or a
shorter window for a time series.

- Returns: Series indexed like the input — NaN until `window` buckets complete, then
  the latest VPIN carried forward between bucket closes.

---

## execution

`edgekit.execution` — optimal execution: every function is a point on the trade-off
between trading fast (pay impact) and trading slow (wear timing risk). Almgren-Chriss
optimal liquidation, the TWAP/VWAP benchmark schedules, the square-root impact law
(the capacity input of `metrics.capacity_estimate`), and Perold's implementation-
shortfall scorecard. numpy + pandas only.

### `ACResult` (dataclass)

```python
ACResult(trajectory: np.ndarray, expected_cost: float, cost_variance: float, kappa: float)
```

Almgren-Chriss solution bundle: `trajectory` = shares still held at each of the `n+1`
schedule times (`trajectory[0] == x0`, `trajectory[-1] == 0`); `expected_cost` =
expected temporary-impact cost in currency; `cost_variance` = variance of that cost
from price risk while inventory remains; `kappa` = the decay rate
`sqrt(lam*sigma^2/eta)` shaping the trajectory.

### `almgren_chriss`

```python
almgren_chriss(x0: float, t: float, n: int, sigma: float, eta: float, lam: float) -> ACResult
```

Almgren-Chriss (2000) optimal liquidation: minimise `E[cost] + lam*Var[cost]` for
selling `x0` shares over horizon `t` in `n` slices, linear temporary impact `eta`,
arithmetic volatility `sigma`. Solution `x_j = x0 * sinh(kappa*(T - t_j)) /
sinh(kappa*T)` with `kappa = sqrt(lam*sigma^2/eta)`; `lam = 0` recovers the
risk-neutral straight line (TWAP), larger `lam`/`sigma` front-loads. Raises
`ValueError` for `n < 1`.

- Returns: `ACResult` (`expected_cost = (eta/tau)*sum(n_j^2)`;
  `cost_variance = sigma^2*tau*sum(x_j^2)`).

### `sqrt_impact`

```python
sqrt_impact(q: float, adv: float, sigma_daily: float, c: float = 1.0) -> float
```

Square-root market impact `c * sigma_daily * sqrt(q/adv)`: trading a fraction of ADV
moves price by ~one daily vol times the square root of that participation — the most
robust empirical law in execution, and concave (capacity dies slowly, then suddenly).

- Returns: expected impact as a positive return fraction (0.001 = 10 bps).

### `twap_schedule`

```python
twap_schedule(qty: float, n: int) -> np.ndarray
```

Time-weighted schedule: `qty` split into `n` equal child orders — the
zero-information benchmark. Returns a length-`n` array summing to `qty`; raises
`ValueError` for `n < 1`.

### `vwap_schedule`

```python
vwap_schedule(qty: float, volume_profile) -> np.ndarray
```

Volume-weighted schedule: child orders proportional to an expected volume profile
(any scale — only proportions matter), keeping participation rate flat. Returns an
array shaped like `volume_profile` summing to `qty`; raises `ValueError` on a
non-positive total profile.

### `implementation_shortfall`

```python
implementation_shortfall(decision_price, fill_prices, fill_qtys, side: int = 1,
                         arrival_price: float | None = None) -> dict
```

Perold's implementation shortfall in bps of the decision price, decomposed so blame
lands in the right place: `delay_bps` (decision → arrival: hesitation),
`execution_bps` (arrival → average fill: spread + impact), `total_bps` = their exact
sum. Signs follow `side` (+1 buy / -1 sell): positive is always *cost*.
`arrival_price` defaults to `decision_price` (delay collapses to 0). Raises
`ValueError` on empty/mismatched fills.

- Returns: `{"total_bps", "delay_bps", "execution_bps", "avg_fill"}`.

---

## metrics

`edgekit.metrics` — performance metrics, one honest home for the `stats`/`mets`/`st`
builder pasted ~47 times. Two entry points: `trade_stats` (from per-trade R) and
`equity_stats` (from a daily return series).

### `profit_factor`

```python
profit_factor(r) -> float
```

Gross win / gross loss. Returns `inf` when there are no losses.

### `max_drawdown`

```python
max_drawdown(equity) -> float
```

Max peak-to-trough drawdown of an equity curve, as a positive number in the curve's own
units (pass a cumsum curve for R, dollars for dollars).

### `max_drawdown_pct`

```python
max_drawdown_pct(equity) -> float
```

Max drawdown as a fraction of the running peak.

### `sharpe`, `sortino`

```python
sharpe(returns, periods_per_year: float = 252.0) -> float
sortino(returns, periods_per_year: float = 252.0) -> float
```

Annualised Sharpe (understates trend-following — always report PF/MAR alongside); Sortino
uses downside deviation only. Both return 0.0 for degenerate/too-short input.

### `trade_stats`

```python
trade_stats(r, dates=None, hold=None) -> dict
```

The universal per-trade summary in R-space. `dates` (exit dates) unlocks annualised
metrics; `hold` unlocks avg/median hold.

- Always: `n, total_r, ev_r, win_rate, pf, avg_win, avg_loss, best, worst, win_streak,
  loss_streak`. (For `n==0`: `n, total_r, ev_r, win_rate, pf` only.)
- With `dates`: adds `years, ann_r, max_dd_r, mar, sharpe, worst_day_r, trades_per_year`.
- With `hold`: adds `avg_hold, median_hold`.

```python
from edgekit import trade_stats
st = trade_stats(trades.r, dates=trades.date)
print(st["pf"], st["mar"], st["ann_r"])
```

### `equity_stats`

```python
equity_stats(daily_pnl, account: float | None = None, periods_per_year: float = 252.0) -> dict
```

Summary of a daily P&L (or return) series. If `account` is given, `daily_pnl` is treated as
dollars and normalised by it; otherwise as fractional returns.

- Returns: `total_return, cagr, sharpe, sortino, max_dd_pct, mar, worst_day, best_day`.

### `dd_matched_size`

```python
dd_matched_size(daily_r, dd_budget: float, account: float, daily_cap: float | None = None) -> dict
```

Dollar-per-R scalar that sizes an R-stream to a drawdown budget. Sizes so historical max
drawdown = `dd_budget * account` (e.g. 0.095 for a 10% prop limit with buffer). If
`daily_cap` is given (e.g. 0.045 for a 5% daily limit), the binding of the two constraints
wins — the dual-constraint sizing.

- Returns: `dollar_per_r, binding` (`"max-dd"` or `"daily"`), `max_dd_r`.

```python
from edgekit import dd_matched_size
info = dd_matched_size(daily_r, dd_budget=0.10, account=100_000, daily_cap=0.03)
```

### `mae_mfe`

```python
mae_mfe(trades: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame
```

Per-trade Maximum Adverse / Favorable Excursion in R, scanned from the bars between
`entry_time` and `exit_time` (inclusive) and divided by `stop_dist` (long: adverse =
entry − min(low), favorable = max(high) − entry; short mirrored; excursions floored
at 0). The stop/target design tool: winners with MAE rarely beyond 0.4R = stop too
wide; MFE routinely 3R with 1R exits = target too tight. Expects the canonical trade
frame (`entry_time`, `exit_time`, `entry`, `stop_dist`, `direction`/`dir`) plus an
OHLC frame covering the span.

- Returns: DataFrame indexed like `trades` with columns `mae_r`/`mfe_r` (NaN when no
  bars overlap or `stop_dist` is not positive).

### `edge_decay`

```python
edge_decay(r, dates=None, window: int = 50) -> pd.DataFrame
```

Rolling `window`-trade mean R with a 95% normal-approximation band
(`mean ± 1.96*std/sqrt(window)`) — is the edge fading as the world adapts? The
frame's `attrs["slope_t"]` carries the t-stat of regressing per-trade R on trade
sequence number: decisively negative (< ~−2) means drift, not wiggle. Index is
`dates` (as datetimes) when given, else trade number.

- Returns: DataFrame with columns `mean_r, ci_lo, ci_hi` and `attrs["slope_t"]`.

### `probabilistic_sharpe`

```python
probabilistic_sharpe(r, sr_benchmark: float = 0.0) -> float
```

Probabilistic Sharpe Ratio (Bailey & Lopez de Prado): P(true SR > benchmark),
deflating the point Sharpe for short samples, skewness and kurtosis —
`PSR = Phi((SR_hat - SR*)*sqrt(n-1) / sqrt(1 - g3*SR_hat + (g4-1)/4*SR_hat^2))` with
the **non-annualised** per-period Sharpe. 0.95 = 95% confident the true Sharpe beats
`sr_benchmark`; below ~0.9 the track record does not yet prove the edge.

- Returns: probability in (0,1); NaN for degenerate input (n < 3 or zero variance).

### `omega`

```python
omega(r, threshold: float = 0.0) -> float
```

Omega ratio: `sum(max(r - threshold, 0)) / sum(max(threshold - r, 0))` — the whole
return distribution in one number, every moment included (a Sharpe blind spot for
skewed strategies). Crosses 1 at the distribution's mean; `inf` when nothing falls
below the threshold.

### `turnover`

```python
turnover(weights: pd.DataFrame) -> float
```

Mean one-period turnover of a weights frame (rows = rebalance dates, columns =
assets): average of `sum_i |Δw_i|`, both sides counted — 0.5 means half the book
changes hands per period. Multiply by your per-unit cost to convert a paper Sharpe
into a net one. First row excluded; returns 0.0 for fewer than two rows.

### `capacity_estimate`

```python
capacity_estimate(edge_daily: float, sigma_daily: float, adv: float, c: float = 1.0) -> float
```

Strategy capacity: the trade size at which square-root impact eats the edge. Setting
`c*sigma_daily*sqrt(q/adv) = edge_daily` gives `q* = adv * (edge_daily /
(c*sigma_daily))^2` — halve the edge and capacity falls 4x. `edge_daily`/`sigma_daily`
share units (fractional per day); `adv` and the result share units (shares, contracts
or dollars).

- Returns: `q*`; NaN for non-positive `sigma_daily`/`c`; 0 for a non-positive edge.

---

## risk

`edgekit.risk` — tail-risk metrics: Value-at-Risk and Expected Shortfall (CVaR),
drawdown shape, and extreme value theory (peaks-over-threshold). Sign convention
(non-negotiable): **VaR/CVaR are returned as POSITIVE loss numbers**, and
`cvar >= var` always for the same data/alpha. numpy + pandas only — the normal
inverse-CDF is Acklam's rational approximation (`_norm_ppf`), not scipy.

Core toolkit (signatures only; full docstrings in the source):

```python
value_at_risk(returns, alpha: float = 0.05, method: str = "historical") -> float   # historical|gaussian|cornish_fisher
expected_shortfall(returns, alpha: float = 0.05, method: str = "historical") -> float   # historical|gaussian; alias `cvar`
var_cvar(returns, alpha: float = 0.05, method: str = "historical") -> dict         # {"var", "cvar"}
drawdown_series(equity) -> np.ndarray      # running DD as a positive fraction of peak
ulcer_index(equity) -> float               # RMS of the drawdown series
tail_ratio(returns, q: float = 0.05) -> float
```

### `gpd_fit`

```python
gpd_fit(losses, q: float = 0.95) -> dict
```

Fit a Generalized Pareto Distribution to threshold exceedances (peaks-over-threshold).
Pickands-Balkema-de Haan: excesses over a high threshold converge to a GPD whose
shape `xi` is the tail's fatness (`xi>0` power-law with tail index `1/xi`, `xi=0`
exponential, `xi<0` finite endpoint). Estimation is closed-form probability-weighted
moments (Hosking-Wallis 1987): `xi = 2 - a0/(a0 - 2*a1)`,
`beta = 2*a0*a1/(a0 - 2*a1)` — well-behaved for any finite-variance tail
(`xi < 1/2`). `losses` are POSITIVE loss numbers (use `-returns`); exceedances are
`losses > quantile(q)`.

- Returns: `{"xi", "beta", "threshold", "n_exceed"}`.
- Raises `ValueError` with fewer than 5 exceedances, a degenerate PWM denominator, or
  a non-positive fitted scale.

### `evt_var_es`

```python
evt_var_es(returns, alpha: float = 0.01, q: float = 0.95) -> tuple[float, float]
```

EVT (POT) VaR and Expected Shortfall at confidence `1-alpha`: fit a GPD to the losses
above the `q`-quantile (`gpd_fit`), then read the far quantile off the fitted tail —
extrapolating *beyond* the sample where `value_at_risk` interpolates inside it. With
tail fraction `p_u = n_exceed/n`: `VaR = u + (beta/xi)*((p_u/alpha)^xi - 1)` (the
`xi→0` limit is `u + beta*ln(p_u/alpha)`), `ES = (VaR + beta - xi*u)/(1 - xi)`
(infinite when `xi >= 1`). Both POSITIVE loss fractions; `es > var` for `xi < 1`.

- Returns: `(var, es)`; `(0.0, 0.0)` for empty input.
- Raises `ValueError` when `alpha >= p_u` (you are interpolating, not extrapolating —
  lower `alpha` or `q`).

### `hill`

```python
hill(losses, k: int | None = None) -> float
```

Hill estimator of the tail index `alpha` (a Pareto tail decays as `x^-alpha`), from
the top `k` order statistics of the POSITIVE losses:
`1/alpha_hat = mean_{i<=k} ln(x_(i)/x_(k+1))`. Small `alpha` = fat tail (moments of
order `>= alpha` are infinite). `k` is the bias/variance dial; default
`k = floor(sqrt(n))` — for serious work sweep `k` and look for the Hill-plot plateau.
Reciprocal of the GPD shape: for a true Pareto, `alpha = 1/xi`.

- Returns: `alpha_hat` (`inf` when ties at the top leave no measurable tail).
- Raises `ValueError` with fewer than 3 positive losses.

---

## dependence

`edgekit.dependence` — dependence beyond Pearson: rank correlation, elliptical
copulas, empirical tail dependence, and the correlation minimum-spanning tree.
Portfolios die in the corners, not the body: the **gaussian** copula has zero tail
dependence (extremes asymptotically independent — the 2008 mistake), the **t** copula
shares one chi-square shock across margins so everything crashes together with
probability that does not vanish. numpy + pandas only (normal CDF via `math.erf`,
Student-t CDF via a built-in incomplete-beta continued fraction).

### `kendall_matrix`, `spearman_matrix`

```python
kendall_matrix(returns: pd.DataFrame) -> pd.DataFrame
spearman_matrix(returns: pd.DataFrame) -> pd.DataFrame
```

Rank correlation matrices of the columns of `returns` (Kendall tau counts
concordant/discordant pairs; Spearman is Pearson on the ranks) — rank-based, so a
single fat-tailed outlier cannot drag them the way it drags Pearson. Symmetric
DataFrames with unit diagonal, columns preserved.

### `Copula` (dataclass)

```python
Copula(family: str, corr: pd.DataFrame, df: float)
```

A fitted elliptical copula: `family` (`"gaussian"` or `"t"`), the correlation matrix
`corr` (labels preserved), and degrees of freedom `df` (meaningful for the t family
only; carried along regardless).

### `fit_copula`

```python
fit_copula(returns: pd.DataFrame, family: str = "gaussian", df: float = 5.0) -> Copula
```

Fit an elliptical copula by rank inversion: Kendall's tau per pair mapped through the
exact relation `rho = sin(pi/2 * tau)` (valid for both families), so the fit never
touches the possibly fat-tailed marginals. The matrix is repaired to the nearest
valid correlation (eigenvalue clip, unit diagonal) so it is always sample-able.
Raises `ValueError` for an unknown family.

### `sample_copula`

```python
sample_copula(cop: Copula, n: int, rng: np.random.Generator | None = None) -> pd.DataFrame
```

Draw `n` joint uniforms from a fitted copula (columns preserved). gaussian:
correlated normals pushed through `Phi`; t: the same normals divided by a *shared*
`sqrt(chi2_df/df)` shock per row (the sharing is where tail dependence comes from),
pushed through the Student-t CDF. Feed the columns through your own marginal
inverse-CDFs to get simulated returns. `rng` defaults to `core.bootstrap_rng()`.

- Returns: `(n, N)` DataFrame of values strictly inside (0, 1).

### `tail_dependence`

```python
tail_dependence(x, y, q: float = 0.05) -> dict
```

Empirical tail-dependence coefficients — do extremes co-occur? Rank-transforms both
series to pseudo-uniforms `u = rank/(n+1)` and counts
`lower = P(u_x <= q and u_y <= q)/q`, `upper = P(u_x > 1-q and u_y > 1-q)/q`. Under
independence both ~`q`; under perfect dependence both 1. Pure counting, no model.

- Returns: `{"lower", "upper"}` (both 0.0 for empty input).

### `corr_mst`

```python
corr_mst(returns: pd.DataFrame) -> list[tuple[str, str, float]]
```

Minimum spanning tree of the correlation matrix (Prim's algorithm) on the metric
`d = sqrt(2*(1-rho))` — the Mantegna skeleton of the market. Tightly clustered
branches are one bet, not diversification.

- Returns: list of `(name_a, name_b, rho)` edges — exactly `N-1` edges for `N >= 2`
  columns (empty list otherwise); `rho` is the Pearson correlation of the kept pair.

---

## optimize

`edgekit.optimize` — portfolio optimization: turn expected returns and a covariance
matrix into weights. Closed-form Markowitz solutions plus the estimation-error-aware
fixes (shrinkage, denoising, resampling, turnover penalties). **The closed-form
solvers are unconstrained** — a negative weight is a short; add box/no-short
constraints downstream. A near-singular `Σ` is ridge-repaired internally so inverses
stay finite. numpy + pandas only; `returns` is T×N (columns = assets), weights come
back as `np.ndarray` summing to 1.

Core toolkit (signatures only; full docstrings in the source):

```python
sample_cov(returns) -> np.ndarray
ledoit_wolf(returns) -> np.ndarray                 # shrinkage toward a scaled identity
min_variance(cov) -> np.ndarray
max_sharpe(mu, cov, rf: float = 0.0) -> np.ndarray
mean_variance(mu, cov, risk_aversion: float = 1.0) -> np.ndarray
efficient_frontier(mu, cov, n: int = 50) -> dict   # {"returns","vols","weights","sharpe"}
risk_contributions(weights, cov) -> np.ndarray
equal_risk_contribution(cov, iters: int = 200, tol: float = 1e-8) -> np.ndarray
portfolio_vol(weights, cov) -> float
portfolio_return(weights, mu) -> float
```

### `black_litterman`

```python
black_litterman(w_mkt, cov, views_p, views_q, tau: float = 0.05, delta: float = 2.5,
                omega=None) -> dict
```

Black-Litterman posterior expected returns and the weights they imply. Start from the
market-implied equilibrium returns `π = δ·Σ·w_mkt` and tilt toward linear views
`P·μ = Q + ε` (`ε ~ N(0, Ω)`) via the closed-form Bayesian update
`μ_bl = π + τΣPᵀ(PτΣPᵀ + Ω)⁻¹(Q − Pπ)`. `Ω` defaults to `τ·diag(PΣPᵀ)`
(He-Litterman); a 1-D `omega` is treated as a diagonal. Weights come from the same
utility that generated π (`w ∝ Σ⁻¹μ_bl/δ`), renormalised to sum 1. `views_p` is a
K×N pick matrix, `views_q` length-K view returns; a Series `w_mkt` indexes `mu_bl`.

- Returns: `{"mu_bl": Series/array, "w_bl": np.ndarray summing to 1}`.

### `mp_denoise`

```python
mp_denoise(corr, n_obs: int) -> np.ndarray
```

Marchenko-Pastur denoising of a correlation matrix: eigenvalues below the MP noise
edge `λ₊ = (1 + sqrt(N/n_obs))²` are replaced by their average (trace preserved),
the matrix rebuilt and rescaled to unit diagonal. Pure noise collapses to the
identity; signal eigenvalues/vectors pass through untouched; conditioning is fixed so
`Σ⁻¹` downstream stops amplifying noise. Raises `ValueError` for non-positive
`n_obs`.

- Returns: the denoised N×N correlation matrix as `np.ndarray`.

### `michaud_resample`

```python
michaud_resample(mu, cov, n_boot: int = 200, long_only: bool = True,
                 rng=None) -> np.ndarray
```

Michaud resampled-efficiency weights — average the optimizer over its own estimation
noise. Per bootstrap: draw a 120-period synthetic panel from `N(μ, Σ)` (eigen-factor
transform), re-estimate `μ_b`/`Σ_b`, take the tangency direction `Σ_b⁻¹μ_b`, clip
negatives when `long_only`, normalise (degenerate draws fall back to equal weight);
average across `n_boot` draws and renormalise. Washes out corner solutions at the
cost of a mild, deliberate shrink toward equal weight. `rng` defaults to
`core.bootstrap_rng()`.

- Returns: length-N weights summing to 1 (all `>= 0` when `long_only`).

### `turnover_penalized`

```python
turnover_penalized(mu, cov, w_prev, gamma_tc: float = 1.0,
                   risk_aversion: float = 2.5) -> np.ndarray
```

Fully-invested mean-variance weights with an L1 turnover penalty anchored at
`w_prev`: `max_w wᵀμ − (λ/2)wᵀΣw − γ‖w − w_prev‖₁ s.t. 1ᵀw = 1`. The L1 kink absorbs
small edges (no trade) so only conviction moves the book — `γ→∞` freezes the
portfolio, `γ=0` recovers plain constrained mean-variance. Solved by proximal
projected gradient (Lipschitz-safe step `1/(λ·λ_max(Σ))`, soft-threshold of the trade,
projection onto the budget hyperplane; 5000 iterations / 1e-12 step stop).

- Returns: length-N weights summing to 1 (long/short — add boxes downstream).

---

## factors

`edgekit.factors` — regression and factor models with real inference (standard
errors, t-stats): OLS, CAPM, multi-factor exposures, HAC (Newey-West) errors,
Fama-MacBeth cross-sectional pricing, and event studies. numpy.linalg only — t-stats
are reported against a large-sample normal. Re-exports `rolling_beta` from
`edgekit.indicators`.

Core toolkit (signatures only; full docstrings in the source):

```python
ols(y, X, add_const: bool = True) -> dict      # beta, se, tstat, r2, adj_r2, resid, fitted, n
capm(asset_returns, market_returns, rf: float = 0.0, periods_per_year: float = 252.0) -> dict
factor_exposures(asset_returns, factors) -> dict
newey_west_se(X, resid, lags: int) -> np.ndarray   # HAC SEs per coefficient (Bartlett kernel)
```

### `newey_west`

```python
newey_west(x, lags: int | None = None) -> float
```

Newey-West (HAC) standard error of the MEAN of a series — the scalar companion to
`newey_west_se`: `se² = (γ₀ + 2·Σ w_l·γ_l)/n` with Bartlett weights
`w_l = 1 − l/(L+1)`. Positive autocorrelation inflates the long-run variance, so the
NW se is LARGER than the iid `std/√n` and the honest t-stat smaller. `lags` defaults
to the plug-in `floor(4·(n/100)^(2/9))`.

- Returns: the se as a float (NaN for n < 2).

### `fama_macbeth`

```python
fama_macbeth(returns: pd.DataFrame, characteristics: dict[str, pd.DataFrame]) -> dict
```

Fama-MacBeth (1973) two-pass regression: is a characteristic PRICED? Pass 1: per
period, cross-sectional OLS of that period's returns on that period's characteristics
(plus a constant) → per-period premia `γ_t`. Pass 2: the premium is the time-series
mean of the `γ_t`, its `t_nw` the mean over its `newey_west` se — absorbing
cross-sectional correlation and premium persistence. `returns` is T×N;
`characteristics` maps name → T×N frame, aligned and **ALREADY LAGGED by the caller**
(the function will happily price look-ahead if you feed it). Periods with too few
non-NaN assets are skipped; raises `ValueError` if none survive.

- Returns: `{"premia": Series, "t_nw": Series, "by_period": DataFrame}` — all
  indexed/columned by `["const"] + characteristic names`.

### `event_study`

```python
event_study(returns: pd.Series, events: list, window: tuple[int, int] = (-5, 10),
            estimation: int = 60) -> dict
```

Event study in event time: does the event MOVE the return beyond its baseline? Per
event, expected return = mean over the `estimation` bars ending just before the
window opens; abnormal return = actual − expected, stacked per relative day.
`aar` = average abnormal return per relative day; `car` = its running sum (a drift
*before* 0 smells of leakage or anticipation); `t_car` = cross-sectional t-stat of
per-event total CAR (overlapping windows are the caller's problem). `events` are
index labels of `returns` (positional ints accepted as fallback); events without a
full estimation + event window are dropped. Raises `ValueError` on a reversed window
or when no event survives.

- Returns: `{"aar": Series, "car": Series, "t_car": float, "n_events": int}`.

---

## options

`edgekit.options` — option pricing and volatility-surface tools: Black-Scholes(-
Merton) analytics, a CRR binomial lattice for American exercise, Merton
jump-diffusion pricing, Gatheral's SVI smile, a delta-hedge Monte-Carlo, and
variance-swap replication. numpy only — normal CDF via `math.erf`, SVI fitting via a
built-in Nelder-Mead simplex, path randomness via `core.bootstrap_rng`.

Core toolkit (signatures only; full docstrings in the source):

```python
norm_cdf(x)
norm_pdf(x)
bs_price(S, K, t, r, sigma, kind="call", q=0.0)
bs_greeks(S, K, t, r, sigma, kind="call", q=0.0) -> dict
implied_vol(price, S, K, t, r, kind="call", q=0.0, tol=1e-6, max_iter=100) -> float
```

### `binomial_tree`

```python
binomial_tree(s, k, t, r, sigma, n: int = 500, kind: str = "call", american: bool = True) -> float
```

Cox-Ross-Rubinstein binomial price — the workhorse for American exercise. Recombining
lattice `u = e^{sigma*sqrt(dt)}`, `d = 1/u`, risk-neutral `p = (e^{r*dt} - d)/(u - d)`;
with `american=True` each node takes `max(continuation, immediate exercise)`. The
European price converges to `bs_price` at `O(1/n)`. Degenerate inputs (`t <= 0` or
`sigma <= 0`) return intrinsic value. `t` in years, `sigma`/`r` annualised.

- Returns: the option value at the root as a float.

### `merton_price`

```python
merton_price(s, k, t, r, sigma, lam, jump_mu, jump_sigma, kind: str = "call", n_terms: int = 40) -> float
```

Merton (1976) jump-diffusion price by conditioning on the Poisson jump count: a
Poisson-weighted series of Black-Scholes prices with jump-adjusted inputs
(`sigma_n^2 = sigma^2 + n*jump_sigma^2/t`,
`r_n = r - lam*kappa + n*ln(1+kappa)/t`, `kappa = e^{jump_mu + jump_sigma^2/2} - 1`).
`lam <= 0` collapses exactly to `bs_price`. Downward jumps (`jump_mu < 0`) fatten the
left tail, so OTM puts price above BS at the same diffusive vol — the model's whole
point. `n_terms=40` is ample for any sane `lam*t`.

### `svi_fit`

```python
svi_fit(log_moneyness, iv, t) -> dict
```

Fit Gatheral's raw SVI to one expiry's smile: total implied variance
`w(k) = a + b*(rho*(k-m) + sqrt((k-m)^2 + sig^2))` over log-moneyness `k = ln(K/F)`.
Minimises MSE in total-variance space via the built-in Nelder-Mead (no scipy) with
soft penalties (`b >= 0`, `|rho| < 1`, `sig > 0`, `w > 0`) and a second restart from
the first optimum. SVI parameters are notoriously degenerate — judge the fit by its
curve (residuals), not parameter identity.

- Returns: `{"a", "b", "rho", "m", "sig", "loss"}` (`loss` = terminal MSE in total
  variance).

### `svi_iv`

```python
svi_iv(params: dict, log_moneyness, t) -> np.ndarray
```

Evaluate an SVI fit back to implied vols: `iv(k) = sqrt(w(k)/t)`. `params` is the
dict from `svi_fit`; `log_moneyness` scalar or array. Total variance is floored at 0
before the root so an extrapolated wing cannot go complex.

- Returns: ndarray of positive annualised vols.

### `delta_hedge_sim`

```python
delta_hedge_sim(s0, k, t, r, sigma_real, sigma_hedge, steps: int = 52, n_paths: int = 2000,
                kind: str = "call", rng: np.random.Generator | None = None) -> dict
```

Monte-Carlo P&L of a *short* option, BS-delta-hedged at the wrong (or right) vol:
sell at `bs_price(sigma_hedge)`, rebalance to the `sigma_hedge` delta on each of
`steps` dates while the world moves as a GBM at `sigma_real` (risk-neutral drift `r`,
so vol is the only wedge); cash accrues at `r`. Hedging at the true vol leaves mean
P&L ~0 with `1/sqrt(steps)` residual noise; `sigma_real > sigma_hedge` bleeds at rate
`0.5*Gamma*S^2*(sigma_hedge^2 - sigma_real^2)` — the P&L engine of every
vol-risk-premium trade. `rng` defaults to `core.bootstrap_rng()`.

- Returns: `{"pnl": ndarray of per-path P&L, "mean", "std"}`.

### `variance_swap_strike`

```python
variance_swap_strike(strikes, ivs, s, t, r: float = 0.0) -> float
```

Fair variance-swap strike `K_var` (in vol² units) by discrete static replication of
the log contract — a `1/K²`-weighted strip of OTM options (the VIX construction):
puts below `K0` (largest strike ≤ forward), calls above, put/call average at `K0`,
plus the `(F/K0 - 1)²` correction. Options priced via `bs_price` at each strike's own
iv — the model only converts quotes; the weighting does the replication. The strip
should span well into both wings or the strike is biased low. Quote `sqrt(K_var)` to
compare with vols.

---

## sizing

`edgekit.sizing` — the layer that turns a book of R-streams into a single dollar-risked
equity path plus the risk governors on top. **Non-negotiable: every rolling statistic used
to weight/scale bar `i` is `.shift(1)`.** Four composable jobs: combine → vol-target →
size-to-DD → govern.

### `risk_parity`

```python
risk_parity(M: pd.DataFrame, win: int = 90) -> pd.DataFrame
```

Inverse-volatility (naive risk-parity) weights for a book of R-streams. Columns are
per-asset daily-R series; each weighted by the reciprocal of its trailing `win`-day std,
renormalised so the row sums to `n_assets` (mean weight 1.0, so `(M*weights).sum(axis=1)` is
the book). The quiet asset gets more weight; the loud one is muted. Trailing std is
`.shift(1)` (causal).

```python
from edgekit import sizing
w = sizing.risk_parity(M)               # sums to n_assets per row
book = (M * w).sum(axis=1)
```

### `hrp`

```python
hrp(M: pd.DataFrame, lookback: int = 252, step: int = 21) -> pd.DataFrame
```

Rolling Hierarchical Risk Parity weights (Lopez de Prado): cluster assets by correlation,
allocate risk top-down by inverse cluster-variance — sidestepping the unstable covariance
inversion that wrecks plain mean-variance. Recomputed every `step` days on a trailing
`lookback` window, held flat then forward-filled (weights from day `t` built only from
returns before `t`). Renormalised to sum to `n_assets` per row. Pure numpy (no scipy).

### `vol_target`

```python
vol_target(port: pd.Series, cap: float = 1.5, win: int = 60, med_min: int = 60) -> pd.Series
```

Scale a portfolio-R series toward a constant volatility, leverage-capped. Scale on day `i`
= (trailing-median vol) / (current `win`-day vol), clipped to `[0.5, cap]`. The target level
is the *expanding median* of realised vol (set by the book's own history). Both terms
`.shift(1)`.

```python
stable = sizing.vol_target(book, cap=1.5)
```

### `size_to_dd`

```python
size_to_dd(daily_r: pd.Series, dd_budget: float, account: float,
           daily_cap: float | None = None) -> dict
```

Size a daily-R stream to a hard drawdown budget in dollars. Delegates the scalar to
`metrics.dd_matched_size`, applies it, and returns the sizing decision. When `daily_cap` is
given the binding of the two constraints wins.

- Returns: `sized` (the dollar P&L series), plus `dollar_per_r, binding, max_dd_r`.

```python
res = sizing.size_to_dd(daily_r, dd_budget=0.095, account=100_000)
res["sized"]        # dollar P&L series with max DD == budget (when max-dd binds)
```

### `cppi`

```python
cppi(returns, account: float, mstop: float, slope: float = 2.0, cap: float | None = None) -> pd.Series
```

Constant-Proportion Portfolio Insurance on a live P&L stream. Runs a trailing floor at
`mstop` below the high-water mark and risks in proportion to the cushion; risk multiplier =
`slope * cushion`, floored at 0 (fully de-risked near the floor) and capped at `cap`
(`None` = no ceiling). `returns` are dollar P&L per period. Presses risk when winning,
throttles toward zero as it bleeds into the floor.

```python
throttled = sizing.cppi(daily_pnl, account=100_000, mstop=0.10, slope=2.0, cap=1.5)
```

### `dd_throttle`

```python
dd_throttle(returns, thresh: float = 0.04, factor: float = 0.5) -> pd.Series
```

Halve risk while the equity curve is more than `thresh` below its peak (default: below 4%
sizes at 0.5× until recovery). Path-dependent, applied sequentially. `returns` are
per-period returns/P&L on a unit equity base.

---

## allocate

`edgekit.allocate` — allocation as a multi-armed bandit over a panel of strategy
returns: each column is an arm, each period a pull, and the allocator concentrates
capital on the best arm *while still learning which one that is*. All weights are
long-only convex combinations (sum to 1); apply them to the **next** period's returns
— allocating period `t` money using period `t` returns is time travel. numpy + pandas
only; `thompson` takes `rng` and defaults to `core.bootstrap_rng()`.

### `thompson`

```python
thompson(returns: pd.DataFrame, n_draws: int = 2000, rng: np.random.Generator | None = None) -> pd.Series
```

Thompson-sampling weights: P(arm has the highest true mean), by posterior simulation.
Each column gets the known-variance Normal posterior `N(mean, std/sqrt(n))` on its
mean; `n_draws` joint samples are drawn and an arm's weight is the fraction of draws
it wins. Exploration priced by posterior probability, no tuning knob.

- Returns: Series indexed by column, non-negative, summing to 1.

### `ucb`

```python
ucb(returns: pd.DataFrame, c: float = 2.0) -> pd.Series
```

Upper-confidence-bound weights: each arm scored `mean + c*std/sqrt(n)` — its
plausible upside, so under-sampled arms keep getting looked at. Scores below zero are
floored (an arm whose *optimistic* case still loses deserves nothing), the rest
normalised. Bigger `c` = more exploration.

- Returns: Series indexed by column, non-negative, summing to 1 (equal-weight if
  every upper bound is <= 0).

### `ewma_weights`

```python
ewma_weights(returns: pd.DataFrame, halflife: int = 63) -> pd.Series
```

Recency-weighted risk-adjusted weights: `max(ewma_mean, 0) / ewma_vol` — a fading
Sharpe per arm, normalised — so an arm that stopped working bleeds weight at the pace
of the `halflife` (default 63, about a quarter on dailies). Negative fading means are
floored at zero (long-only capital allocation).

- Returns: Series indexed by column, non-negative, summing to 1 (equal-weight if
  every score is zero).

### `regret`

```python
regret(returns: pd.DataFrame, weights: pd.DataFrame | None = None) -> pd.Series
```

Cumulative regret: the best-in-hindsight single arm's cumulative return minus the
allocator's realised cumulative return, through time. The *shape* is the diagnosis:
sub-linear (flattening) growth means the allocator found the best arm; linear growth
means it never learned. `weights` (optional T×K, applied to same-period returns —
the caller is responsible for having lagged them) defaults to equal weight.

- Returns: Series indexed like `returns` of cumulative regret over time.

---

## validation

`edgekit.validation` — **the validation gauntlet, the crown jewel.** Assume every edge is
fake until proven otherwise. numpy+pandas only (permutation/normal-quantile math is
implemented here so `import edgekit` never needs scipy). `cost_stress` is re-exported here
from `edgekit.costs` (gauntlet step 6).

`__all__`: `permute_ohlc, permute_returns, mcpt, pbo_cscv, deflated_sharpe, walk_forward,
oos_split, is_oos_split, is_it_beta, param_sweep, regime_by_year, regime_by_adx,
block_bootstrap_mc, dd95, cost_stress`.

### `permute_ohlc`

```python
permute_ohlc(o, h, l, c, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
```

Masters/NeuroTrader OHLC bar-permutation — the null for trend/breakout systems. Decomposes
each log bar into four increments (gap, high−open, low−open, close−open), applies ONE
shared permutation to all four (so rebuilt bars stay internally valid), then cumsums back
into prices. Destroys serial structure (trends, autocorrelation) while preserving the
return marginal and bar shapes.

- Returns `(open, high, low, close)` arrays. Bar 0 is the untouched anchor.

### `permute_returns`

```python
permute_returns(ret, rng) -> np.ndarray
```

Shuffle a return series — the null for anything that acts on returns directly. Breaks
time-ordering while keeping the exact return marginal.

### `mcpt`

```python
mcpt(real_stat: float, null_fn, n: int = 1000, rng=None) -> float
```

Monte-Carlo permutation p-value: how often does random data match the real edge?
`null_fn(rng) -> stat` produces one statistic on freshly-permuted data. `p = (#{null >=
real} + 1)/(N+1)` — the `+1` guarantees `p > 0`. `p < 0.01` → real edge; a no-edge
strategy yields `p ~ U(0,1)`.

```python
from edgekit import validation as v
from edgekit.core import bootstrap_rng
real = trend_stat(o, h, l, c)
def null_fn(rng): return trend_stat(*v.permute_ohlc(o, h, l, c, rng))
p = v.mcpt(real, null_fn, n=1000, rng=bootstrap_rng())
```

### `pbo_cscv`

```python
pbo_cscv(M, S: int = 16) -> dict
```

Probability of Backtest Overfitting via CSCV (Bailey & Lopez de Prado). `M` is a
`T × Nconfig` matrix of per-period returns (one column per config tried). Splits time into
`S` blocks; over every balanced train/test partition picks the IS-best config and records
its OOS rank. PBO = fraction of splits where the IS-winner lands bottom-half OOS. >50% =
overfit; <35% = acceptable.

- Returns: `pbo, median_logit`.

### `deflated_sharpe`

```python
deflated_sharpe(returns, n_trials: int = 1, sr_std: float | None = None,
                periods_per_year: float = 252.0) -> float
```

Deflated Sharpe Ratio: probability the Sharpe is real given you ran `n_trials`. Discounts
the observed Sharpe by the expected maximum Sharpe under the null across `n_trials`, then
converts to a probability with the skew/kurtosis correction. `n_trials=1` → no deflation
(PSR vs 0). Want DSR > 0.95.

```python
dsr = v.deflated_sharpe(winning_returns, n_trials=100, sr_std=0.03)
```

### `walk_forward`

```python
walk_forward(M, cfgs=None, k: int = 6, refit: bool = False, periods_per_year: float = 252.0) -> dict
```

`M` = `T × Nconfig` return matrix (or a 1-D single-strategy series).

- `refit=True` (needs the matrix + `cfgs` labels): expanding-window re-optimisation — pick
  the IS-best config, apply to the next fold, concatenate OOS. Returns `refit, oos_sharpe,
  picks, n_folds, oos_returns, stable`.
- `refit=False`: honest sequential-block test — split one strategy's returns into `k`
  consecutive blocks and check each is positive. Returns `refit, k, blocks` (list of
  `{n, sharpe, total, positive}`), `n_positive`.

```python
out = v.walk_forward(daily_r, k=6, refit=False)
print(out["n_positive"], "/", out["k"])
```

### `oos_split`, `is_oos_split`

```python
oos_split(df, cut: str = "2023-01-01")      # -> (in_sample, out_of_sample) date-indexed slices
is_oos_split(M, frac: float = 0.55)         # -> (IS, OOS) arrays split chronologically at frac
```

Hard calendar cut vs. positional cut on a bare array; used to measure IS→OOS Sharpe
degradation.

### `is_it_beta`

```python
is_it_beta(strat_ret, bench_ret, periods_per_year: float = 252.0) -> dict
```

Regress strategy returns on the benchmark: is this alpha or just beta? `beta` = the
slope; `alpha` = the annualised intercept residual. A trend-follower that is really just
long the market shows high beta and ~0 alpha.

- Returns: `beta, alpha`.

### `param_sweep`

```python
param_sweep(run_fn, grid) -> dict
```

Plateau detector: a real edge is robust to its knobs, an overfit one is a spike.
`run_fn(params) -> sharpe` (or a dict containing `'sharpe'`) over every `params` in `grid`.

- Returns: `sharpe_min, sharpe_median, sharpe_max, spread, n`.

### `regime_by_year`

```python
regime_by_year(r, dates) -> pd.DataFrame
```

Per-year breakdown of an R-stream — is the edge spread across years or one lucky one?
DataFrame indexed by calendar year with columns `n, ev, win, pf, total_r`.

### `regime_by_adx`

```python
regime_by_adx(net, adx, thr: float = 20.0) -> dict
```

Split net returns into chop (ADX<thr) vs trend (ADX>=thr). Trend systems should make money
in trends and bleed little in chop.

- Returns: `chop_ev, trend_ev, n_chop, n_trend`.

### `block_bootstrap_mc`

```python
block_bootstrap_mc(returns, block: int = 5, horizon: int = 252, n: int = 20000, rng=None) -> dict
```

Stationary block-bootstrap of a daily-return stream → forward wealth & DD distributions.
Resampling 5-day *blocks* preserves autocorrelation/vol-clustering so the drawdown
distribution is honest. Over `n` simulated `horizon`-length paths.

- Returns: `terminal` (array of terminal cum-returns), `drawdowns` (array of max DDs).
- Raises `ValueError` if fewer than `block+1` returns.

### `dd95`

```python
dd95(returns, block: int = 5, horizon: int = 252, n: int = 15000, rng=None) -> float
```

95th-percentile max drawdown from the block-bootstrap — the number to size against (more
conservative than the single realised historical drawdown).

```python
worst = v.dd95(daily_r, horizon=252)     # size the book against this, not the lucky historical DD
```

---

## portfolio

`edgekit.portfolio` — combine independently-tested strategy books into one daily-R
stream, then decide how much risk each carries. The unit everywhere is the **daily-R
series** (one strategy's per-day sum of trade R-multiples, indexed by date). Missing days
are filled with 0.0 (a strategy that didn't trade contributes no R, it's not missing data).
Causality lives in `sizing.risk_parity` (lagged std).

### `combine`

```python
combine(books: dict[str, pd.Series], method: str = "risk_parity",
        weights: dict[str, float] | None = None) -> pd.Series
```

Combine per-strategy daily-R series into a single book daily-R series, aligned on the union
date grid and NaN-free.

- `method="equal"` — unit weight each (`M.sum(axis=1)`).
- `method="fixed"` — the per-strategy `weights` dict (missing → 0); raises `ValueError` if no dict.
- `method="risk_parity"` — inverse-vol weights (renormalised to sum to `n`).

```python
from edgekit import portfolio
book = portfolio.combine({"trend": r_trend, "meanrev": r_mr}, method="risk_parity")
```

### `correlation`

```python
correlation(books: dict[str, pd.Series]) -> pd.DataFrame
```

Pairwise daily-R correlation. Only rows where at least one strategy was active (non-zero)
enter the estimate (shared idle days would pull correlations spuriously toward zero).
Symmetric with a 1.0 diagonal.

### `allocation_sweep`

```python
allocation_sweep(book_a: pd.Series, book_b: pd.Series, dd_budget: float,
                 daily_cap: float | None, account: float, grid=None, cut=None) -> dict
```

Sweep the risk-share between two books, size each blend to the same drawdown budget, report
the return-maximising split plus the robust risk-parity default. For every `share` of A in
`grid` (default 0→1 by 0.1) the books are inverse-vol weighted, blended, and sized to
`dd_budget` (the `daily_cap` binds when tighter). Pass `cut` (a date) to fix the 50/50
weights + sizing on the in-sample window and apply them unchanged out-of-sample.

- Returns: `table` (per-share DataFrame with `share, w_a, w_b, dollar_per_r, binding,
  annual, max_dd_pct, worst_day_pct`), `best`, `best_share`, `risk_parity` (the 0.5-share
  alloc), `correlation`. With `cut`: also `oos` (`dollar_per_r, is_annual, oos_annual,
  is_sharpe, oos_sharpe, oos_max_dd_pct`).

```python
res = portfolio.allocation_sweep(r_trend, r_mr, dd_budget=0.10, daily_cap=0.05,
                                 account=100_000, cut="2023-01-01")
print(res["best_share"], res["oos"]["oos_annual"])
```

---

## challenge

`edgekit.challenge` — prop-firm challenge simulation. A prop challenge is a path problem,
not an average-return problem, so the only honest answer is Monte-Carlo over resampled
paths. Both entry points take `daily_pnl_dollars` (P&L *after* sizing, dollars/day) so the
breach limits are absolute dollars. Block-bootstrap (not i.i.d.) keeps losing streaks
intact.

### `ChallengeRules` (frozen dataclass)

```python
ChallengeRules(account: float, phase_targets: list[float], daily_loss: float,
               max_loss: float, min_days: int = 4)
```

A prop-firm evaluation's hard constraints, all in account dollars. `phase_targets` = the
profit target per phase (`[10_000, 5_000]` for a 2-phase eval; one entry = single-phase).
`daily_loss`/`max_loss` are positive dollar limits. `min_days` = minimum active days before
a phase may be marked passed.

**Presets** (all $100k accounts):

| Preset | phase_targets | daily_loss | max_loss | min_days |
|---|---|---|---|---|
| `FTMO_1STEP` | `[10_000]` | 5_000 | 10_000 | 4 |
| `CFT_2PHASE` | `[8_000, 5_000]` | 5_000 | 10_000 | 4 |
| `BRIGHTFUNDED` | `[8_000, 5_000]` | 5_000 | 10_000 | 3 |

### `simulate`

```python
simulate(daily_pnl_dollars, rules: ChallengeRules, n: int = 12000,
         rng=None, block: int = 5, phase_days: int = 400) -> float
```

Block-bootstrap pass rate for a sized daily-P&L stream through `rules` — the fraction of
`n` Monte-Carlo paths that clear every phase without breaching the daily-loss or max-loss
limits.

```python
from edgekit import challenge
rate = challenge.simulate(daily_pnl_dollars, challenge.FTMO_1STEP)
```

### `days_to_pass`

```python
days_to_pass(daily_pnl_dollars, rules: ChallengeRules, n: int = 12000,
             rng=None, block: int = 5, phase_days: int = 400) -> dict
```

Distribution of days-to-pass (all phases) over the paths that pass.

- Returns: `median, p25, p75, mean, pass_rate, n_pass` (day counts are NaN when nothing passes).

---

## monitor

`edgekit.monitor` — live monitoring: deciding, with statistics agreed to *in
advance*, when a strategy is dead. A CUSUM change-point detector, an expanding
Probabilistic Sharpe track, a backtest-vs-live gap test, and a kill switch composing
them into a single yes/no you committed to before the drawdown made you clever.
numpy + pandas only (normal CDF via `math.erf`).

### `cusum`

```python
cusum(r, k: float = 0.5, h: float = 4.0) -> dict
```

One-sided lower CUSUM on standardised returns (Page 1954): the statistic accumulates
shortfall `S_t = max(0, S_{t-1} + (-z_t - k))`; `k` (in sigmas) forgives ordinary bad
luck, and when `S_t > h` an alarm fires and the statistic resets (repeated
deterioration → repeated alarms). Small persistent deterioration — the way edges
actually die — trips it long before any single month looks remarkable. Tuning: `k` is
half the shift you want to detect fastest; larger `h` trades speed for fewer false
alarms.

- Returns: `{"stat": Series of S_t (indexed like the cleaned input), "alarms": list
  of index labels where an alarm fired}`.

### `psr_monitor`

```python
psr_monitor(r, sr_benchmark: float = 0.0, min_obs: int = 20) -> pd.Series
```

Expanding Probabilistic Sharpe Ratio: at each bar, P(true Sharpe > `sr_benchmark`) on
all returns so far, with the Bailey & Lopez de Prado skew/kurtosis penalty (per-period
`SR = mean/std`, full kurtosis). A genuine edge drives the track toward 1 as evidence
accumulates; a lucky backtest going live drifts toward 0.5 and below. `min_obs` is
floored at 4 (skew/kurt need a few observations).

- Returns: Series in [0, 1] indexed like the input, NaN before `min_obs` or where the
  variance correction is degenerate.

### `reconcile`

```python
reconcile(backtest_r, live_r) -> dict
```

Welch unequal-variance t-test on backtest vs live mean returns — is live just
unlucky? `mean_gap` = backtest mean − live mean (positive = live underperforming);
`p_value` is two-sided via the normal approximation (fine at monitoring sample sizes;
at n < 30 treat as indicative). A small p-value says the gap is real — look for
costs, slippage, or a dead edge, in that order. Raises `ValueError` with fewer than 2
observations on either side.

- Returns: `{"mean_gap", "t_stat", "p_value"}`.

### `KillSwitch` (dataclass)

```python
KillSwitch(max_dd: float = 0.10, psr_floor: float = 0.05, cusum_h: float = 5.0,
           cusum_k: float = 0.5)
.check(live_r) -> dict
```

Pre-committed shutdown rules, checked mechanically against live returns: kill on a
drawdown of the compounded live equity beyond `max_dd`, on the expanding PSR dropping
below `psr_floor` (NaN — too little data — never triggers), or on any CUSUM alarm
anywhere in the sample (a change-point in the past is not forgiven by a recent good
week). Any single trigger is sufficient. If it says kill, kill.

- `check` returns: `{"kill": bool, "reasons": list[str], "dd": float, "psr": float}`.

---

## viz

`edgekit.viz` — chart vocabulary for backtest results: matplotlib (Agg backend),
base64-inlined. **matplotlib is an optional dependency, imported inside functions** — a
missing install gives a clear pointer to `pip install edgekit[viz]`. Charts consume the
canonical trade frame (`date` + `r` + `dir`); series are derived by `trades_to_daily` /
`trades_to_monthly`.

**Themes:** `THEMES` dict with `"dark"` (GitHub-dark `#0d1117`) and `"light"` (blue-accent
print) palettes; `theme(name="dark") -> dict` looks one up.

### `fig_to_base64`

```python
fig_to_base64(fig, dpi: int = 95) -> str
```

Render a figure to a base64 PNG string and close it.

### `trades_to_daily`

```python
trades_to_daily(trades: pd.DataFrame, account: float | None = None) -> pd.Series
```

Trade frame (`date` + `r`) → net R per calendar day on a gap-filled calendar (0 on untraded
days). If `account` is given it's treated as dollars-per-R and the series is scaled to
dollars.

### `trades_to_monthly`

```python
trades_to_monthly(trades: pd.DataFrame, account: float | None = None) -> pd.Series
```

Trade frame → month-end (`"ME"`) summed series (R, or dollars if `account` given).

### Axes-level charts (plot onto a supplied `ax`, return `ax`)

```python
equity_curve(ax, eq, label: str | None = None, color: str | None = None)
drawdown(ax, eq, cap: float | None = None, color: str | None = None)   # underwater; cap draws the hard limit line
monthly_bars(ax, monthly, green=None, red=None)
yearly_bars(ax, yearly, color=None)
r_histogram(ax, r, color=None)
draw_candles(ax, seg: pd.DataFrame, up=None, down=None)                # OHLC candles: wicks + bodies
trade_overlay(ax, trades: pd.DataFrame)                                # ▲ long / ▼ short, coloured by R
```

```python
plt = viz._plt()
fig, ax = plt.subplots()
viz.equity_curve(ax, daily.cumsum(), label="eq")
viz.drawdown(ax, daily.cumsum(), cap=0.10)
```

### Figure-level charts (return a matplotlib `Figure`)

```python
monthly_heatmap(monthly_returns, theme: str = "dark", title: str = "Monthly return")
mc_fan(paths, actual=None, theme: str = "dark", title: str = "Monte-Carlo fan")
corr_heatmap(corr, theme: str = "dark", title: str = "Correlation")
```

- `monthly_heatmap` — year × month RdYlGn heatmap (accepts a Series indexed by month).
- `mc_fan` — percentile fan (5/25/50/75/95 bands + median) of an `(n_sims, horizon)` paths
  array; overlays `actual` (1-D) if given.
- `corr_heatmap` — correlation-matrix heatmap from a square DataFrame.

```python
fig = viz.monthly_heatmap(viz.trades_to_monthly(trades), theme="dark")
```

---

## report

`edgekit.report` — self-contained HTML reports. Everything is inlined (CSS in a `<style>`
block, every chart a `data:image/png;base64,` URI) so the file opens anywhere with no
network. Pure-Python f-strings; matplotlib only reached through `edgekit.viz`.

### Module functions

```python
build_css(theme: str = "dark") -> str                    # inline stylesheet for a theme
card_html(label, val, sub: str = "") -> str              # one KPI card (HTML-escaped)
month_table_html(monthly, theme: str = "dark") -> str    # year × month grid table with row totals
```

### `Report` (chainable builder)

```python
Report(title: str, meta: str = "", theme: str = "dark")   # theme in {"dark","light"} or ValueError
```

Assembles one self-contained HTML page. Every method returns `self` for chaining.

| Method | Purpose |
|---|---|
| `header(title, meta="")` | Reset page title/meta |
| `nav(links: list[tuple[str,str]])` | Row of (label, href) cross-links |
| `section(title)` | An `<h2>` heading |
| `hero(label, value, sub="")` | The big highlighted headline number |
| `kpi_row(cards)` | Flex row of KPI cards; each card is `(label, val[, sub])` or a dict |
| `card(label, val, sub="")` | A single KPI card |
| `table(headers, rows)` | A plain table (`headers` list, `rows` list of cell-lists) |
| `month_table(monthly)` | Year × month grid with totals |
| `chart(fig, dpi=95)` | Embed a matplotlib figure as inline base64 PNG (closes it) |
| `caveat(text)` | A muted caveat box |
| `html_text(raw)` | Append a raw HTML fragment verbatim |
| `render() -> str` | Assemble the full `<!doctype html>` string |
| `write(path) -> Path` | Render and write to `path` |

```python
from edgekit.report import Report
(Report("Strategy report", meta="$100k account", theme="dark")
    .kpi_row([("Annual", "+12%", "DD-matched 9%"), {"label": "Pass", "val": "—"}])
    .section("Equity").chart(fig)
    .month_table(monthly)
    .caveat("Backtest ceiling; plan around the realistic report.")
    .write("live.html"))
```

### `three_report_suite`

```python
three_report_suite(trades: pd.DataFrame, account: float, out_dir,
                   title_prefix: str = "Strategy", theme: str = "dark",
                   dd_budget: float = 0.095, haircut: float = 0.85, split: float = 0.90) -> list[Path]
```

Emit the linked Challenge / Live / Realistic trio. Sizes the trade R-stream to `dd_budget`
of `account`, then renders three cross-linked self-contained pages (aggressive challenge,
live-ceiling, `haircut`-adjusted realistic). Returns the three written paths.

```python
from edgekit.report import three_report_suite
paths = three_report_suite(trades, account=100_000, out_dir="reports/", title_prefix="Strategy")
```

---

## strategy

`edgekit.strategy` — a small set of illustrative strategy templates expressed against the
causal `Strategy` interface. Every strategy subclasses `BaseStrategy`: `prepare` builds
lagged indicator arrays, `entry`/`exit` make per-bar decisions, and `.backtest(bars)` runs
the R-multiple bar loop. The bundled strategies are deliberately plain, textbook demos —
they exist to exercise the engine and the validation gauntlet end-to-end, not as tuned
edges. Bring your own strategy by subclassing `BaseStrategy`.

Three panel/two-leg strategies (`PairsCoint`, `CsMomentum`, `Carry`) are **not**
`BaseStrategy` subclasses — a two-legged position or a panel of weights doesn't fit
the one-position bar loop, so they run their own vectorised `backtest`.

`__all__`: `BaseStrategy, BollingerRevert, Carry, CsMomentum, HawkesBreakout, ORB,
PairsCoint, SmaCross`.

### `BaseStrategy` (ABC)

The abstract base implementing the `Strategy` protocol. Subclasses set `name` and
implement:

```python
prepare(self, bars) -> dict                        # precompute causal indicator arrays (the P dict)
entry(self, bars, P, i) -> EntryIntent | None      # entry decision on flat bar i
exit(self, bars, P, pos, i) -> float | None        # exit price on in-position bar i
```

And inherit the one-liner wiring:

```python
backtest(self, bars, cost: CostModel | None = None, warmup: int = 210,
         bars_per_day: float = 6.0) -> pd.DataFrame
```

Runs the strategy through `run_bar_loop` and returns the canonical trade DataFrame priced
in R. Default cost = fraction-of-price convention (12 bps round-trip + 2 bps/day). `bars_per_day`
(H4 = 6) converts holds to days for the swap cost.

### `ORB`

```python
ORB(or_bars: int = 30, target_r: float = 2.0)
```

Opening-range breakout — a bare intraday breakout template. Each session's first `or_bars`
bars define an opening range; a break of its high goes long / its low goes short, with the
stop at the opposite edge (range width = 1R). Flattened at `target_r` × risk or at end of
session — one trade per day. This is the raw breakout skeleton with no filter: unfiltered,
it is typically net-negative once costs are priced in, which makes it a useful example of
what the validation gauntlet is meant to *reject*.

- **Notes:** the session is derived from the bar index's calendar day — pre-slice/localise
  the frame to your trading session first. Intraday, so pass a small `warmup` and
  `bars_per_day` matching your bar size.

```python
from edgekit.strategy import ORB
trades = ORB(or_bars=30, target_r=2.0).backtest(session_bars, warmup=12, bars_per_day=48)
```

### `SmaCross`

```python
SmaCross(fast: int = 20, slow: int = 100, atr_n: int = 20, stop_mult: float = 2.0)
```

A vanilla fast/slow simple-moving-average crossover with an ATR stop — the textbook
trend-following demo. Go long on a fresh cross of the (lagged) fast SMA above the slow SMA,
short on the mirror; exit on a `stop_mult`-ATR stop or when the SMAs cross back. Every
indicator is lagged one bar so bar `i` only sees information through `i-1` (causal). Like
the opening-range breakout it is illustrative, not a tuned edge — expect the gauntlet to
treat it skeptically once costs are priced in.

```python
from edgekit.strategy import SmaCross
trades = SmaCross().backtest(bars, warmup=210, bars_per_day=6)
st = trade_stats(trades.r, dates=trades.date)
```

### `BollingerRevert`

```python
BollingerRevert(n: int = 20, k: float = 2.0, atr_n: int = 20, stop_mult: float = 2.5)
```

Long-only mean reversion off the lower Bollinger band (`n`-bar SMA ± `k` rolling
stds): yesterday's close below the lagged lower band buys with a `stop_mult`-ATR
stop; exit at the lagged middle band (gap-aware fill) or on the hard stop
(pessimistic on a gap-through). Long-only by design — band shorts on risk assets
fight the drift. All indicators lagged one bar in `prepare`; `.backtest(bars)`
inherited from `BaseStrategy`.

### `HawkesBreakout`

```python
HawkesBreakout(kappa: float = 0.1, don_n: int = 20, q: float = 0.95,
               q_win: int = 100, atr_n: int = 20, stop_mult: float = 2.0)
```

Donchian breakout gated by a Hawkes volatility filter: breakouts of the lagged
`don_n` channel (long above the upper band, short below the lower, stop-order entries
with gap-aware fills) are taken only while the lagged Hawkes intensity of
`|log returns|` (decay `kappa`) sits above its rolling `q`-quantile over `q_win` bars
— i.e. only when volatility is self-exciting and a range break has fuel. Risk is a
`stop_mult`-ATR stop; exit is a trailing touch of the lagged channel midline.
`.backtest(bars)` inherited.

### `PairsCoint`

```python
PairsCoint(entry_z: float = 2.0, exit_z: float = 0.5, stop_z: float = 4.0,
           lookback: int = 100, hedge: str = "kalman")
.backtest(bars_a, bars_b, cost: CostModel | None = None,
          bars_per_day: float = 1.0) -> pd.DataFrame
```

Cointegration pairs trading: a band trade on the z-score of a dynamically-hedged
spread — `hedge="kalman"` (`timeseries.kalman_hedge`, default) or `"ols"`
(`indicators.rolling_ols_hedge` over `lookback`). `bars_a` is the dependent leg (y),
`bars_b` the hedge leg (x), aligned on their common index. Long spread when the
lagged z falls through `-entry_z`, short at `+entry_z`; exit when z reverts inside
`±exit_z`, stop beyond `±stop_z` (an open tail trade is discarded). **R is in
z-units:** `r = dir*(z_exit - z_entry)/(stop_z - entry_z)`, so a full stop-out is -1R
by construction; if `cost` is given it is charged in R against the spread's
price-unit risk at entry. Every decision and mark uses z lagged one bar. Raises
`ValueError` unless `0 <= exit_z < entry_z < stop_z`. Returns the canonical trade
frame. Run `stationarity_report`/`half_life` on the spread first.

### `CsMomentum`

```python
CsMomentum(lookback: int = 126, skip: int = 21, top_frac: float = 0.2,
           rebalance: str = "ME")
.backtest(prices: pd.DataFrame) -> dict
```

Cross-sectional momentum (Jegadeesh-Titman): signal at `t` is
`p[t-skip]/p[t-lookback] - 1` (skipping the most recent `skip` bars, which tend to
reverse); long the top `top_frac`, short the bottom, rebalanced on the last row of
each calendar period (`"ME"` month-end, `"W"` weekly, ...). Weight rows are
**long-short market-neutral**: `+1/(2k)` on each of the `k` winners, `-1/(2k)` on
the losers — net ≈ 0, gross 1. Causality: the weights row at `t` is the target formed
with information through `t`; the return at `t` accrues to `weights.shift(1)`.
Raises `ValueError` unless `0 < top_frac <= 0.5`.

- Returns: `{"weights": DataFrame, "returns": Series}` with `returns =
  (weights.shift(1) * prices.pct_change()).sum(axis=1)`, aligned to `prices.index`.

### `Carry`

```python
Carry(top_frac: float = 0.3, rebalance: str = "W")
.backtest(prices: pd.DataFrame, carry: pd.DataFrame) -> dict
```

Cross-sectional carry: long what pays you to hold it, short what charges you. The
`carry` panel (futures roll, FX rate differential, crypto funding — see
`data.fetch_funding_rates`) shares columns with `prices`, is reindexed onto the price
rows and forward-filled (funding/roll data is sparser than prices); rank by the carry
visible on each rebalance row (default weekly), long top / short bottom `top_frac`.
Same market-neutral weight convention, causality, and `{"weights", "returns"}` return
shape as `CsMomentum`. Supply `carry` stamped at observation time — a value must sit
on the row where it became known, never earlier. Raises `ValueError` unless
`0 < top_frac <= 0.5`.

---

## ml

`edgekit.ml` — the meta-labelling / ML framework (the Lopez de Prado stack): label each
candidate with a triple barrier, weight by uniqueness, validate with purged walk-forward
(no leakage), fit a gradient-boosted meta-label, and freeze it to a cloud-safe tree blob a
cTrader cBot can evaluate with no sklearn. **`import edgekit.ml` needs only numpy+pandas** —
sklearn / xgboost / lightgbm (and yaml) are lazy-imported inside the functions that fit
models, so you only pay when you actually fit.

`__all__` includes submodules (`config, export, features, importance, labeling,
metrics, models, splits`) and re-exported symbols listed below.

### ml.config

Experiment configuration dataclasses. YAML I/O is optional/lazy.

- **`LabelConfig`** — triple-barrier geometry in *price* units.
  ```python
  LabelConfig(rr: float = 2.0, stop_atr_mult: float = 1.0, atr_period: int = 14,
              min_stop: float | None = None, max_stop: float | None = None,
              horizon_bars: int = 48, eod_flatten: bool = False,
              eod_hour_utc: int = 21, cost_in_label: bool = False)
  ```
  `rr` sets the TP as a multiple of the stop distance; `min_stop`/`max_stop` clamp the ATR
  stop; `eod_flatten` adds an intraday vertical barrier (leave False for 24/7 assets);
  `cost_in_label` widens the TP by `cost` so a labelled win must clear costs.

- **`SessionConfig`** — UTC session windows for session-aware feature families.
  ```python
  SessionConfig(london_start: int = 7, london_end: int = 16, overlap_start: int = 12,
                overlap_end: int = 16, mode: str = "london_and_overlap")
  ```

- **`WalkForwardConfig`** — rolling OOS walk geometry.
  ```python
  WalkForwardConfig(train_days: float = 7.0, test_hours: float = 4.0,
                    embargo_hours: float = 4.0, dev_lookback_days: float = 365,
                    inner_val_frac: float = 0.3)
  ```
  `embargo_hours` (≥ label horizon) gaps train from test so no train label's outcome leaks
  into the test window. `dev_lookback_days=0` walks all data.

- **`ModelConfig`** — `ModelConfig(name: str = "hgb", params: dict = {})` (`name` in
  `"rf"|"xgb"|"lgbm"|"hgb"`).

- **`ExperimentConfig`** — single source of truth for a run.
  ```python
  ExperimentConfig(experiment_id="exp", data_path="", bar_minutes=5, holdout_frac=0.2,
                   feature_families=[...], label=LabelConfig(), session=SessionConfig(),
                   wf=WalkForwardConfig(), models=[ModelConfig("hgb")], seed=7,
                   shuffle_labels=False, out_root=".")
  ```
  Methods: `logs_dir() -> Path`, `to_dict() -> dict`, classmethods `from_yaml(path)` (lazy
  `yaml`) and `from_dict(raw)`. (Not in the top-level `ml.__all__` but public on the config
  module.)

### ml.labeling

Triple-barrier labelling (Lopez de Prado), cost-aware, with sample-uniqueness weights.
Semantics mirror the engine's fills so labels and backtest agree: entry fill at the next
bar's open; `TP = entry + dir*rr*stop`, `SL = entry - dir*stop`; a bar touching both
barriers counts as SL (pessimistic); vertical barrier = `horizon_bars` (+ optional EOD);
`y=1` iff TP hit first.

- **`triple_barrier`**
  ```python
  triple_barrier(df, cand_mask, cfg: LabelConfig, cost: float = 0.0,
                 horizon_bars: int | None = None, both_directions: bool = True) -> pd.DataFrame
  ```
  Label every candidate bar, both directions. `cand_mask` = bool array over `df` rows;
  `cost` = round-trip cost in price units charged in each label's net R. Returns a long
  DataFrame, one row per (candidate, direction), columns: `entry_index, entry_time,
  exit_index, exit_time, dir, y, r, net, stop, outcome, weight`.

  ```python
  from edgekit.ml import triple_barrier, LabelConfig
  cfg = LabelConfig(rr=2.0, stop_atr_mult=1.0, horizon_bars=48)
  labels = triple_barrier(bars, cand_mask, cfg, cost=0.0)
  ```

- **`uniqueness_weights`**
  ```python
  uniqueness_weights(entry_index, exit_index, n_bars: int) -> np.ndarray
  ```
  Average-uniqueness weight per label = mean over its lifespan of 1/concurrency —
  down-weighting overlapping labels so the model doesn't over-count redundant samples.

### ml.splits

Time-aware validation splits — the leakage firewall. Ported verbatim from the research
build (the exact purge logic is load-bearing).

- **`walk_forward_windows`**
  ```python
  walk_forward_windows(labels: pd.DataFrame, wf: WalkForwardConfig)   # generator
  ```
  The out-of-sample backtest — train on the rolling past, test on the next block, with an
  embargo gap. `labels` must have `entry_time`/`exit_time` columns. Yields dicts of `.iloc`
  positions: `{t0, t1, train_pos, test_pos}`. A train label is kept only if its `exit_time`
  ≤ the embargoed train-window end (the purge); windows need ≥ 40 train labels.

  ```python
  from edgekit.ml import walk_forward_windows, WalkForwardConfig
  for w in walk_forward_windows(labels, WalkForwardConfig(train_days=7, test_hours=8, embargo_hours=6)):
      Xtr, Xte = labels.iloc[w["train_pos"]], labels.iloc[w["test_pos"]]
  ```

- **`time_inner_split`**
  ```python
  time_inner_split(train_labels: pd.DataFrame, val_frac: float) -> (inner_tr, inner_val)
  ```
  Chronological inner split for early-stop/threshold: earliest `(1-val_frac)` train, latest
  `val_frac` val, purging train labels whose horizon runs into the val block. Returns arrays
  of positions.

- **`PurgedKFold`**
  ```python
  PurgedKFold(n_splits: int = 4, embargo_frac: float = 0.02)
  .split(labels) -> yields (train, val)   # index arrays
  ```
  K contiguous-in-time folds with purge + embargo, for hyperparameter selection inside a
  training window. Purges train labels whose horizon overlaps the val fold's time span, plus
  an embargo tail.

### ml.features

Feature engineering for meta-labelling. Every feature at bar `i` uses only bars `<= i`.

- **`build_features`**
  ```python
  build_features(df, families: list[str] | None = None, mtf_rule: str = "1h") -> pd.DataFrame
  ```
  Build the selected causal feature families, aligned to `df` (inf → NaN). `families`
  defaults to all of `FAMILIES = ["price","atr","trend","macd","structure","volume","time",
  "mtf","reversal","extra"]`. `mtf_rule` is the pandas offset for the higher-timeframe
  context (shifted one completed bar so it never peeks). The `volume` family is skipped
  unless a `tick_volume` column is present.

  ```python
  from edgekit.ml import build_features
  X = build_features(bars, families=["price", "trend", "macd", "structure"])
  ```

### ml.models

Model factory: RF / XGBoost / LightGBM / HistGBM behind one fit/predict_proba API. All heavy
imports are lazy — the module imports with only numpy present; a missing backend raises a
clear `ImportError` at `make_model` time.

- **`ModelWrapper`**
  ```python
  ModelWrapper(name: str, estimator, task: str = "classification")
  .fit(X, y, sample_weight=None) -> self
  .predict_proba(X) -> np.ndarray      # P(class 1); constant for a degenerate single-class window
  .predict(X)
  ```

- **`make_model`**
  ```python
  make_model(name: str, task: str = "classification", params: dict | None = None,
             seed: int = 7) -> ModelWrapper
  ```
  Build a `ModelWrapper` for backend `name` (`'rf'|'xgb'|'lgbm'|'hgb'`). `task` is
  `'classification'` or `'regression'`; `params` override the tuned defaults. **Optional
  deps:** `rf`/`hgb` need scikit-learn, `xgb` needs xgboost, `lgbm` needs lightgbm — each
  raises an actionable `ImportError` if absent. Raises `ValueError` for an unknown name.

  ```python
  from edgekit.ml import make_model
  m = make_model("hgb", params={"max_iter": 30})
  m.fit(X, y)
  p = m.predict_proba(X)      # P(win) per row
  ```

### ml.metrics

ML/trading metrics for meta-labelling — the objective is EV per trade in R, after costs.

```python
threshold_grid() -> np.ndarray                          # candidate cut-offs 0.30..0.79 step 0.01
ev_at(proba, r, thr) -> (mean_R, count)                 # of the trades a cut-off would take
best_threshold(proba, r, min_trades: int = 10) -> (best_t, best_ev)   # tune on VAL only
trade_metrics(r_taken) -> dict                          # {n, ev_r, win_rate, pf, sharpe, total_r}
confusion(y_true, y_pred) -> dict                       # {tp, tn, fp, fn, precision, recall}
safe_auc(y_true, proba) -> float                        # ROC-AUC; NaN if sklearn missing / one class
```

- **Optional dep:** `safe_auc` lazy-imports sklearn and degrades to `NaN` if it's absent or
  only one class is present.

```python
from edgekit.ml import best_threshold, ev_at, trade_metrics
thr, ev = best_threshold(val_proba, val_r, min_trades=10)   # never tune on the test block
mean_r, n = ev_at(test_proba, test_r, thr)
```

### ml.importance

Feature importance and probability post-processing — the Lopez de Prado ladder:
**MDI** (fast, biased, in-sample), **MDA** (permute one feature OOS — expensive,
honest), **SFI** (one feature at a time — immune to substitution effects). Only
believe a feature that survives MDA *and* SFI. The `splits` argument everywhere is an
iterable of `(train_idx, test_idx)` integer-position pairs — hand it the purged
walk-forward from `ml.splits`; plain KFold quietly inflates every number. sklearn is
never imported here: fitted models / factories arrive from the caller (see
`ml.models.make_model`).

- **`mdi`**
  ```python
  mdi(model, feature_names) -> pd.Series
  ```
  Mean decrease in impurity — the in-sample tree importance, normalised to sum 1.
  `model` is a fitted ensemble exposing `feature_importances_` (raw sklearn estimator
  or a `ModelWrapper` around one). Substitution-biased and in-sample: a first look
  only. Raises `ValueError` on a name/importance length mismatch.

- **`mda`**
  ```python
  mda(model_factory, X: pd.DataFrame, y, splits, rng: np.random.Generator | None = None) -> pd.DataFrame
  ```
  Mean decrease in accuracy — permutation importance, out of sample, per split: fit
  `model_factory()` (a zero-arg callable, e.g. `lambda: make_model("hgb")`) on each
  train block, score the test block by mean Bernoulli log-likelihood, then permute
  one test column at a time and record `base_score - permuted_score`. `rng` defaults
  to `core.bootstrap_rng()`. Returns a DataFrame indexed by feature with columns
  `mean` and `std` across splits — positive mean = the feature helps out of sample.

- **`sfi`**
  ```python
  sfi(model_factory, X: pd.DataFrame, y, splits) -> pd.Series
  ```
  Single-feature importance: fit the model on ONE feature at a time per split and
  average the OOS mean log-likelihood — no twin to lean on, so substitution effects
  vanish. Returns a Series indexed by feature (input column order); slowest of the
  trio (features × splits fits) — confirm the shortlist, don't screen hundreds.

- **`bet_size_from_prob`**
  ```python
  bet_size_from_prob(p, n_classes: int = 2) -> np.ndarray
  ```
  Turn a class probability into a signed bet size in `[-1, 1]` (Lopez de Prado):
  `z = (p - 1/n_classes)/sqrt(p*(1-p))`, `size = 2*Phi(z) - 1`. No edge
  (`p = 1/n_classes`) sizes to exactly 0; conviction grows monotonically and
  saturates instead of jumping at a hard threshold. Scalar or array in; always an
  ndarray out (`p` of exactly 0/1 maps to -1/+1). Sizes only mean anything if `p` is
  calibrated — check `calibration_curve` first.

- **`calibration_curve`**
  ```python
  calibration_curve(y_true, p_pred, bins: int = 10) -> pd.DataFrame
  ```
  Reliability-diagram data: bins `p_pred` into `bins` equal-width buckets over
  `[0, 1]` and reports, per non-empty bucket, `p_mean`, `frac_pos` and `n`. A
  calibrated model tracks the diagonal; points below it are over-confidence — which
  turns `bet_size_from_prob` into over-betting. Raises `ValueError` on a length
  mismatch. Returns a DataFrame with columns `p_mean, frac_pos, n` in bin order.

### ml.export

Cloud-safe model export: serialise a fitted HistGradientBoosting meta-label to a plain
tree-array string, and generate pure-Python / pure-C# inference for a cBot. Blob format:
`"<baseline>#<tree>|<tree>..."`, `tree = "<node>;<node>..."`, `node =
"feat,thr,left,right,isleaf,missleft,value"`; P(class 1) = sigmoid(baseline + sum of
hit-leaf values). Module constant `THRESHOLD = 0.55`.

- **`export_trees(clf) -> str`** — serialise a fitted `HistGradientBoostingClassifier` to
  the blob (reads sklearn's private node arrays). Raises `TypeError` if not a fitted
  HistGradientBoosting estimator.
- **`parse_trees(blob) -> (baseline, trees)`** — parse a blob into the baseline float and a
  list of node-tuple lists.
- **`tree_predict_proba(blob, X) -> np.ndarray`** — the reference pure-python forward pass
  (no sklearn); must match sklearn's `predict_proba` to float tolerance (the round-trip
  guarantee).
- **`MetaLabeler`**
  ```python
  MetaLabeler(blob: str | None = None, clf=None, threshold: float = 0.55,
              feature_names: list[str] | None = None)
  .proba(X) -> np.ndarray
  .take(X) -> np.ndarray        # boolean take/skip at the threshold
  ```
  A frozen meta-label — take a trade only when P(win) ≥ threshold. Built from a fitted
  estimator (`clf=`, exported immediately) or a raw `blob=`; needs either. Carries no
  sklearn dependency once constructed.
- **`emit_python(models, feature_names=None, threshold=0.55) -> str`** — generate a
  self-contained pure-Python inference module (no numpy/sklearn); defines `BLOBS,
  THRESHOLD, FEATURES` and `predict(name, x)` / `take(name, x)`.
- **`emit_csharp(models, feature_names=None, threshold=0.55, class_name="Models",
  namespace="cAlgo.Robots") -> str`** — generate a C# static class embedding the blob(s) +
  pure-C# tree inference (`Predict(name, x)`, `Threshold`), for a cTrader cBot.
- **`shuffle_label_gate(make_model_fn, X, y, r=None, n=10, test_frac=0.3, seed=0) -> dict`**
  — leakage null test: permute the labels, refit, confirm the model learns nothing (OOS AUC
  ~ 0.5). Returns `{mean_auc, aucs, mean_ev}`. A pipeline that scores high on shuffled
  labels has a leak.

`models` in the emit/export functions is a blob string or `{name: blob}`.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from edgekit.ml import export_trees, tree_predict_proba, MetaLabeler, emit_csharp

clf = HistGradientBoostingClassifier(max_depth=3, max_iter=40).fit(X, y)
blob = export_trees(clf)
assert abs(tree_predict_proba(blob, X) - clf.predict_proba(X)[:, 1]).max() < 1e-6  # round-trip
meta = MetaLabeler(clf=clf, threshold=0.55)
take = meta.take(X_live)                     # boolean take/skip, no sklearn needed
cs_source = emit_csharp({"orb": blob}, feature_names=feat_names)   # drop into a cBot
```
