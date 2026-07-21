# edgekit API Reference

> A systematic-trading research toolkit: **load → backtest → prove-or-kill → size → ship.**
> Prime directive: *assume every edge is fake until proven otherwise.*

This is the complete, source-derived API reference for `edgekit` v0.1.0. Every public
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

Top-level convenience re-exports (available as `edgekit.<name>`): submodules `challenge,
core, costs, data, engine, indicators, metrics, ml, portfolio, report, sizing, strategy,
validation, viz`; and symbols `OHLC, Signal, Trade, as_ohlc, lag, trades_to_frame,
EntryIntent, run_bar_loop, run_backtest, CostModel, cost_stress, trade_stats,
equity_stats, max_drawdown, profit_factor, sharpe, sortino, dd_matched_size`.

---

## Table of contents

- [`core`](#core)
- [`data`](#data)
- [`indicators`](#indicators)
- [`engine`](#engine)
- [`costs`](#costs)
- [`metrics`](#metrics)
- [`sizing`](#sizing)
- [`validation`](#validation)
- [`portfolio`](#portfolio)
- [`challenge`](#challenge)
- [`viz`](#viz)
- [`report`](#report)
- [`strategy`](#strategy) — `BaseStrategy`, `ORB`, `SmaCross`
- [`ml`](#ml) — `config`, `labeling`, `splits`, `features`, `models`, `metrics`, `export`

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

`__all__`: `BaseStrategy, ORB, SmaCross`.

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

---

## ml

`edgekit.ml` — the meta-labelling / ML framework (the Lopez de Prado stack): label each
candidate with a triple barrier, weight by uniqueness, validate with purged walk-forward
(no leakage), fit a gradient-boosted meta-label, and freeze it to a cloud-safe tree blob a
cTrader cBot can evaluate with no sklearn. **`import edgekit.ml` needs only numpy+pandas** —
sklearn / xgboost / lightgbm (and yaml) are lazy-imported inside the functions that fit
models, so you only pay when you actually fit.

`__all__` includes submodules (`config, export, features, labeling, metrics, models,
splits`) and re-exported symbols listed below.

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
