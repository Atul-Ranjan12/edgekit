"""Data / preprocessing layer — load bars, resample to swing timeframes, mark
sessions, split chronologically, fetch, and cache.

Everything here is the plumbing that feeds the causal engine: it never looks at
strategy signals, only at the raw bar frame. The OHLC contract (see
:mod:`edgekit.core`) is the output shape — a tz-naive UTC ``DatetimeIndex`` with
float ``open/high/low/close`` (+ optional volume).

Two rules that cost the research project real money and are enforced here:
  - **Holdout is sealed.** :func:`chronological_split` puts the last slice aside;
    it is read once, at the very end. Tuning on it is forbidden.
  - **Sessions are DST-correct.** Never anchor an RTH window on a fixed UTC hour —
    the US cash open drifts an hour twice a year. :func:`to_ny`/:func:`rth_mask`
    convert through ``zoneinfo`` so 09:30 is always 09:30 in New York.

Core deps are numpy + pandas only. Parquet I/O needs ``pyarrow``; those paths are
guarded so a missing extra gives a clear message instead of an opaque ImportError.
"""
from __future__ import annotations

import hashlib
import io
import json
import ssl
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from .core import as_ohlc

# HistoryExporter/Binance loader schema. tick_volume is kept (not the OHLC-contract
# optional `volume`) because the source loaders require it and integrity/profile
# code downstream consumes it.
REQUIRED_COLUMNS = ["open", "high", "low", "close", "tick_volume"]

# Aggregation for any OHLCV resample — the only correct way to downsample bars:
# first open, max high, min low, last close, summed volume. Anything else (e.g.
# mean close) fabricates prices that never traded.
OHLCV_AGG = {"open": "first", "high": "max", "low": "min", "close": "last",
             "tick_volume": "sum"}

# pandas offset alias per swing timeframe. The FX/weekly bar is anchored on Friday
# (W-FRI) so a "week" closes at the Friday NY session end, not Sunday — matches the
# repo convention and keeps weekend gaps out of the weekly bar body.
TIMEFRAME_RULES = {"M15": "15min", "M30": "30min", "H1": "1h", "H4": "4h",
                   "D1": "1D", "W1": "W-FRI"}


def _read_parquet(path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except ImportError as e:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "reading/writing parquet needs the optional 'pyarrow' dependency "
            "(pip install pyarrow); or use CSV") from e


def load_bars(path: str | Path) -> pd.DataFrame:
    """Load bars from a HistoryExporter CSV or a processed parquet split.

    CSV format is ``time_utc,open,high,low,close,tick_volume`` (timestamps UTC,
    naive in the frame but UTC by contract). Validates the schema, sorts, and drops
    duplicate timestamps (keep first) so the frame is monotone and unique — the
    invariant every indicator and the engine assume. Ported from
    ``gbpbot/data.py::load_csv``.
    """
    if str(path).endswith(".parquet"):
        df = _read_parquet(path)
    else:
        df = pd.read_csv(path, parse_dates=["time_utc"], index_col="time_utc")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df


def resample_ohlcv(df: pd.DataFrame, rule: str, label: str = "left",
                   closed: str = "left") -> pd.DataFrame:
    """Downsample OHLCV bars to a coarser ``rule`` (a key of :data:`TIMEFRAME_RULES`
    or a raw pandas offset alias).

    ``label='left'`` / ``closed='left'`` stamp each bar with the timestamp of its
    OPEN and include the left edge — the causal convention used across the repo, so
    a strategy acting at a bar's timestamp only ever sees bars that have closed.
    Empty daily/weekly buckets (weekends) are dropped by requiring positive volume.
    """
    rule = TIMEFRAME_RULES.get(rule, rule)
    agg = {c: how for c, how in OHLCV_AGG.items() if c in df.columns}
    out = (df.resample(rule, label=label, closed=closed)
             .agg(agg)
             .dropna(subset=["open", "high", "low", "close"]))
    if rule in ("1D", "W-FRI") and "tick_volume" in out.columns:
        out = out[out["tick_volume"] > 0]  # drop empty weekend bars
    return out


def to_tz(index, tz: str) -> pd.DatetimeIndex:
    """Convert a bar index to timezone ``tz``. tz-naive input is assumed UTC (the
    OHLC contract) and localized before conversion — the DST-correct way to reason
    about session boundaries."""
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    return idx.tz_convert(tz)


def to_ny(index) -> pd.DatetimeIndex:
    """Convert a bar index to America/New_York (US cash-session clock)."""
    return to_tz(index, "America/New_York")


def minute_of_day(index, tz: str = "America/New_York") -> np.ndarray:
    """Minutes since local midnight (``hour*60 + minute``) in timezone ``tz``.

    The primitive behind every session mask; DST-correct because it reads the wall
    clock in ``tz``, not a fixed UTC offset."""
    t = to_tz(index, tz)
    return (t.hour * 60 + t.minute).to_numpy()


def rth_mask(index, start: str = "09:30", end: str = "16:00",
             tz: str = "America/New_York") -> np.ndarray:
    """Boolean mask selecting regular-trading-hours bars (default US cash 09:30–16:00 NY).

    Left-inclusive, right-exclusive (``start <= t < end``) so the 16:00 close bar is
    excluded — matching the ORB / volume-profile session idiom. Handles overnight
    windows (``start > end``, e.g. a Sydney session) by OR-ing the wrap-around.
    """
    def _mins(hhmm: str) -> int:
        h, m = hhmm.split(":")
        return int(h) * 60 + int(m)

    mod = minute_of_day(index, tz)
    s, e = _mins(start), _mins(end)
    if s <= e:
        return (mod >= s) & (mod < e)
    return (mod >= s) | (mod < e)  # window wraps past midnight


def integrity_report(df: pd.DataFrame, bar_minutes: int) -> dict:
    """Describe what the data actually is: span, gaps, suspect bars.

    A gap is a step between consecutive bars larger than one bar interval.
    Weekend gaps (Friday -> Sunday/Monday) are normal for FX and counted
    separately from intraweek gaps, which indicate missing data.
    """
    deltas = df.index.to_series().diff().dropna()
    bar = pd.Timedelta(minutes=bar_minutes)
    gaps = deltas[deltas > bar]
    # gap ends at timestamp ts and started at ts - g; Friday->Sunday/Monday is a
    # normal FX weekend, anything else is missing data
    is_weekend = pd.Series(
        [(ts - g).weekday() == 4 or ts.weekday() in (5, 6) for ts, g in gaps.items()],
        index=gaps.index, dtype=bool)
    intraweek_gaps = gaps[~is_weekend]

    rng = df["high"] - df["low"]
    median_range = float(rng.median())
    report = {
        "bars": len(df),
        "start": str(df.index[0]),
        "end": str(df.index[-1]),
        "bar_minutes": bar_minutes,
        "span_days": (df.index[-1] - df.index[0]).days,
        "zero_range_bars": int((rng == 0).sum()),
        "weekend_gaps": int(is_weekend.sum()),
        "intraweek_gaps": int(len(intraweek_gaps)),
        "intraweek_gap_bars_missing": int(
            sum((g / bar) - 1 for g in intraweek_gaps)) if len(intraweek_gaps) else 0,
        "largest_intraweek_gaps": [
            {"at": str(ts), "gap": str(g)}
            for ts, g in intraweek_gaps.sort_values(ascending=False).head(10).items()
        ],
        "median_range_pips": round(median_range / 1e-4, 2),
        "spike_bars_range_gt_20x_median": int((rng > 20 * median_range).sum()),
        "bad_ohlc_bars": int(((df.high < df.low) | (df.high < df.open) | (df.high < df.close)
                              | (df.low > df.open) | (df.low > df.close)).sum()),
    }
    return report


def stitch(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate bar frames from multiple epochs into one series.

    Deduplicates overlapping timestamps (keep first) and sorts — the combine step
    from make_gbpusd_swing_tf. NB: a real time gap between epochs survives the
    stitch; don't run one continuous backtest across it.
    """
    frames = [f for f in frames if f is not None and len(f)]
    if not frames:
        return pd.DataFrame()
    c = pd.concat(frames)
    c = c[~c.index.duplicated(keep="first")].sort_index()
    return c


class Split(NamedTuple):
    """Chronological train / validation / holdout slices (contiguous, no overlap)."""
    train: pd.DataFrame
    val: pd.DataFrame
    holdout: pd.DataFrame


def chronological_split(df: pd.DataFrame, train: float = 0.6,
                        val: float = 0.2) -> Split:
    """Chronological train/validation/holdout split (fractions of row count).

    Holdout is everything after train+validation — the sealed set read ONCE at the
    very end. Splitting by position (not by shuffling) preserves the arrow of time,
    so validation never contains a bar that precedes a training bar.
    """
    n = len(df)
    i_train = int(n * train)
    i_val = int(n * (train + val))
    return Split(df.iloc[:i_train], df.iloc[i_train:i_val], df.iloc[i_val:])


# --- binance fetch -----------------------------------------------------------

# Binance interval -> milliseconds, for pagination stepping.
_INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000,
    "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000, "3d": 259_200_000,
    "1w": 604_800_000,
}

# The proxy in this environment injects a self-signed cert; an unverified context
# is required to reach the public (read-only, keyless) market-data endpoints.
_SSL_CTX = ssl._create_unverified_context()

# A browser-ish UA — some public endpoints (notably Yahoo) reject the default
# urllib agent with a 4xx, but serve the same request with any real-looking UA.
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; edgekit/data)"}


def _http_get(url: str, retries: int = 6) -> str:
    """HTTP GET returning the response body as decoded text, with bounded backoff.

    The shared transport for every fetcher here. Public market-data endpoints
    rate-limit and occasionally 5xx, so a single request is not reliable — this
    retries with a linear-ish backoff and re-raises the last error if all attempts
    fail. Uses stdlib ``urllib`` only (no ``requests``, no API key) through an
    SSL-unverified context (see :data:`_SSL_CTX`). Parsing (JSON/CSV) is the
    caller's job — kept separate so every parser is unit-testable offline.
    """
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=_HEADERS)
            with urllib.request.urlopen(req, timeout=30, context=_SSL_CTX) as r:
                return r.read().decode("utf-8")
        except Exception as e:  # noqa: BLE001 - retry any transient network error
            last_exc = e
            if attempt == retries - 1:
                raise
            time.sleep(1.0 + attempt)
    raise last_exc  # pragma: no cover - loop always returns or raises above


# Columns of the common fetch contract (OHLC contract + volume).
_FETCH_COLUMNS = ["open", "high", "low", "close", "volume"]


def _empty_ohlc() -> pd.DataFrame:
    """An empty but correctly-typed contract frame (float OHLCV, named UTC index)."""
    idx = pd.DatetimeIndex([], name="time_utc")
    return pd.DataFrame({c: pd.Series(dtype=float) for c in _FETCH_COLUMNS}, index=idx)


def _write_csv(df: pd.DataFrame, out: str | Path) -> None:
    """Write a fetched frame to a HistoryExporter-style CSV (``time_utc`` index +
    OHLCV columns), creating parent dirs — the existing writer convention."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, date_format="%Y-%m-%d %H:%M:%S")


def _to_ms(start) -> int:
    if isinstance(start, (int, np.integer)):
        return int(start)
    ts = pd.Timestamp(start)
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    return int(ts.value // 1_000_000)


def _to_epoch(x) -> int:
    """A datetime/str/int -> UTC epoch SECONDS (tz-naive input assumed UTC)."""
    if isinstance(x, (int, np.integer)):
        return int(x)
    ts = pd.Timestamp(x)
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    return int(ts.value // 1_000_000_000)


def _to_yyyymmdd(x) -> str:
    """A date/datetime/str -> ``YYYYMMDD`` string (the Stooq date-range format)."""
    return pd.Timestamp(x).strftime("%Y%m%d")


def _utcnow_naive() -> pd.Timestamp:
    """Now, as a tz-naive UTC timestamp (the OHLC-contract clock)."""
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def _parse_binance_rows(rows: list) -> pd.DataFrame:
    """Parse Binance kline rows into the OHLC-contract frame.

    Each row is ``[openTime(ms), open, high, low, close, volume, closeTime,
    quoteVol, numTrades, ...]``. Returns a frame indexed by the bar OPEN time
    (tz-naive UTC ``time_utc``) with float ``open/high/low/close/volume``, sorted
    and de-duplicated via :func:`edgekit.core.as_ohlc`.
    """
    if not rows:
        return _empty_ohlc()
    idx = pd.to_datetime([int(r[0]) for r in rows], unit="ms")
    df = pd.DataFrame(
        {"open": [float(r[1]) for r in rows],
         "high": [float(r[2]) for r in rows],
         "low": [float(r[3]) for r in rows],
         "close": [float(r[4]) for r in rows],
         "volume": [float(r[5]) for r in rows]},
        index=pd.DatetimeIndex(idx, name="time_utc"))
    return as_ohlc(df)


def fetch_binance_klines(symbol: str, interval: str, start,
                         out: str | Path | None = None) -> pd.DataFrame:
    """Download klines from the Binance public REST API into the loader format.

    Paginates forward from ``start`` (a datetime/str/UTC-ms) in 1000-bar pages,
    retrying on transient errors, until it reaches ~now; dedups by open time and
    sorts. Uses the shared stdlib :func:`_http_get` transport (no ``requests``/API
    key). Returns a frame indexed by ``time_utc`` with
    ``open,high,low,close,tick_volume`` (``tick_volume`` holds the Binance
    base-asset volume); if ``out`` is given, also writes a HistoryExporter-style
    CSV. Ported from research/fetch_btc.py; parsing lives in
    :func:`_parse_binance_rows`.
    """
    step = _INTERVAL_MS.get(interval)
    if step is None:
        raise ValueError(f"unsupported interval {interval!r}; known: {sorted(_INTERVAL_MS)}")
    base = (f"https://api.binance.com/api/v3/klines?symbol={symbol}"
            f"&interval={interval}&limit=1000&startTime={{}}")
    now_ms = int(_utcnow_naive().value // 1_000_000)

    rows: list = []
    t = _to_ms(start)
    last = None
    while True:
        data = json.loads(_http_get(base.format(t)))
        if not data:
            break
        rows.extend(data)
        newlast = data[-1][0]
        if newlast == last:
            break
        last = newlast
        t = newlast + step
        if newlast > now_ms - step:
            break
        time.sleep(0.08)

    df = _parse_binance_rows(rows).rename(columns={"volume": "tick_volume"})
    if out is not None:
        _write_csv(df, out)
    return df


# --- stooq / coinbase / yahoo fetchers --------------------------------------

def _parse_stooq_csv(text: str) -> pd.DataFrame:
    """Parse a Stooq download CSV (``Date,Open,High,Low,Close,Volume``) into the
    OHLC-contract frame.

    Column matching is case-insensitive; a missing ``Volume`` column (common for
    FX symbols) is filled with 0.0. An empty body or a Stooq error line (e.g. "No
    data") yields an empty contract frame rather than raising.
    """
    text = (text or "").strip()
    if not text or "Date" not in text.splitlines()[0]:
        return _empty_ohlc()
    raw = pd.read_csv(io.StringIO(text))
    cols = {c.lower(): c for c in raw.columns}
    if "date" not in cols:
        return _empty_ohlc()
    vol = raw[cols["volume"]].astype(float) if "volume" in cols else 0.0
    df = pd.DataFrame(
        {"open": raw[cols["open"]].astype(float),
         "high": raw[cols["high"]].astype(float),
         "low": raw[cols["low"]].astype(float),
         "close": raw[cols["close"]].astype(float),
         "volume": vol})
    df.index = pd.DatetimeIndex(pd.to_datetime(raw[cols["date"]]).values, name="time_utc")
    return as_ohlc(df)


def fetch_stooq(symbol: str, interval: str = "d", start=None, end=None) -> pd.DataFrame:
    """Fetch daily/weekly/monthly OHLC history from Stooq's keyless CSV endpoint.

    Hits ``https://stooq.com/q/d/l/?s={symbol}&i={d|w|m}`` (plus ``d1``/``d2`` =
    ``start``/``end`` as ``YYYYMMDD`` when given) and parses the CSV via
    :func:`_parse_stooq_csv`. No API key.

    Stooq symbol conventions: US equities/ETFs are suffixed ``.us`` (``"aapl.us"``,
    ``"spy.us"``); indices are ``^``-prefixed (``"^spx"``, ``"^ndq"``, ``"^dji"``);
    FX pairs are the concatenated codes (``"eurusd"``, ``"gbpusd"``); commodities
    like ``"xauusd"``. Interval ``i`` is one of ``d`` (daily), ``w`` (weekly), ``m``
    (monthly).

    Returns a frame indexed by ``time_utc`` with float ``open/high/low/close/volume``.
    """
    url = f"https://stooq.com/q/d/l/?s={symbol}&i={interval}"
    if start is not None:
        url += f"&d1={_to_yyyymmdd(start)}"
    if end is not None:
        url += f"&d2={_to_yyyymmdd(end)}"
    return _parse_stooq_csv(_http_get(url))


def _parse_coinbase_rows(rows: list) -> pd.DataFrame:
    """Parse Coinbase Exchange candle rows into the OHLC-contract frame.

    NB the Coinbase row order is ``[time(sec), low, high, open, close, volume]`` —
    not OHLC order — so the mapping is explicit here. Returns a frame indexed by
    ``time_utc`` (tz-naive UTC) with float ``open/high/low/close/volume``, sorted
    ascending and de-duplicated via :func:`edgekit.core.as_ohlc` (Coinbase serves
    newest-first).
    """
    if not rows:
        return _empty_ohlc()
    idx = pd.to_datetime([int(r[0]) for r in rows], unit="s")
    df = pd.DataFrame(
        {"open": [float(r[3]) for r in rows],
         "high": [float(r[2]) for r in rows],
         "low": [float(r[1]) for r in rows],
         "close": [float(r[4]) for r in rows],
         "volume": [float(r[5]) for r in rows]},
        index=pd.DatetimeIndex(idx, name="time_utc"))
    return as_ohlc(df)


def fetch_coinbase(product: str = "BTC-USD", granularity: int = 86400,
                   start=None, end=None) -> pd.DataFrame:
    """Fetch candles from the Coinbase Exchange public API (keyless).

    Hits ``https://api.exchange.coinbase.com/products/{product}/candles`` with
    ``granularity`` in SECONDS (Coinbase supports 60/300/900/3600/21600/86400). The
    endpoint returns at most ~300 candles per request, so when ``start`` is given
    this paginates forward in 300-candle windows to ``end`` (default now) and
    stitches the pages; with no ``start`` it returns the single most-recent page.

    Returns a frame indexed by ``time_utc`` with float ``open/high/low/close/volume``.
    """
    base = (f"https://api.exchange.coinbase.com/products/{product}/candles"
            f"?granularity={int(granularity)}")
    if start is None:
        return _parse_coinbase_rows(json.loads(_http_get(base)))
    s = pd.Timestamp(start).tz_localize(None) if pd.Timestamp(start).tz else pd.Timestamp(start)
    e = (pd.Timestamp(end).tz_localize(None) if end is not None and pd.Timestamp(end).tz
         else pd.Timestamp(end)) if end is not None else _utcnow_naive()
    win = pd.Timedelta(seconds=int(granularity) * 300)
    frames: list[pd.DataFrame] = []
    cur = s
    while cur < e:
        stop = min(cur + win, e)
        url = (f"{base}&start={cur.strftime('%Y-%m-%dT%H:%M:%SZ')}"
               f"&end={stop.strftime('%Y-%m-%dT%H:%M:%SZ')}")
        frames.append(_parse_coinbase_rows(json.loads(_http_get(url))))
        cur = stop
        time.sleep(0.2)
    return stitch(frames) if frames else _empty_ohlc()


def _parse_yahoo_json(obj: dict) -> pd.DataFrame:
    """Parse a Yahoo Finance chart-API JSON object into the OHLC-contract frame.

    Accepts either the full response (``{"chart": {"result": [...]}}``) or a single
    ``result`` dict. Reads ``result.timestamp`` and
    ``result.indicators.quote[0].{open,high,low,close,volume}``; candles with a null
    OHLC value (Yahoo pads holidays/half-days) are dropped. Returns a frame indexed
    by ``time_utc`` (tz-naive UTC) with float ``open/high/low/close/volume``.
    """
    if isinstance(obj, dict) and "chart" in obj:
        results = (obj.get("chart") or {}).get("result") or []
        if not results:
            return _empty_ohlc()
        obj = results[0]
    ts = (obj or {}).get("timestamp") or []
    if not ts:
        return _empty_ohlc()
    q = obj["indicators"]["quote"][0]
    idx = pd.to_datetime([int(t) for t in ts], unit="s")
    df = pd.DataFrame(
        {"open": q.get("open"), "high": q.get("high"), "low": q.get("low"),
         "close": q.get("close"), "volume": q.get("volume")},
        index=pd.DatetimeIndex(idx, name="time_utc")).astype(float)
    df = df.dropna(subset=["open", "high", "low", "close"])
    return as_ohlc(df)


def fetch_yahoo(symbol: str, interval: str = "1d", start=None, end=None) -> pd.DataFrame:
    """Fetch OHLC history from Yahoo Finance's chart JSON endpoint (keyless).

    Hits ``https://query1.finance.yahoo.com/v8/finance/chart/{symbol}`` with
    ``interval`` (``1d``, ``1wk``, ``1mo``, ``1h``, ``5m``, ...) and ``period1`` /
    ``period2`` epoch-second bounds (``start``/``end``; default full history →
    now). Parsing lives in :func:`_parse_yahoo_json`.

    Best-effort only: the chart endpoint is undocumented and can be rate-limited or
    blocked outright (HTTP 401/429), and intraday history is range-capped. Prefer
    Stooq for reliable EOD equity/index/FX data. Symbols are Yahoo tickers
    (``"AAPL"``, ``"SPY"``, ``"^GSPC"``, ``"EURUSD=X"``, ``"BTC-USD"``).

    Returns a frame indexed by ``time_utc`` with float ``open/high/low/close/volume``.
    """
    p1 = _to_epoch(start) if start is not None else 0
    p2 = _to_epoch(end) if end is not None else int(_utcnow_naive().value // 1_000_000_000)
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
           f"?interval={interval}&period1={p1}&period2={p2}")
    return _parse_yahoo_json(json.loads(_http_get(url)))


# --- multi-source dispatcher -------------------------------------------------

SOURCES = {"binance", "coinbase", "stooq", "yahoo"}

# Map a common interval string to each source's native form (pass-through if absent).
_COMMON_TO_BINANCE = {"1mo": "1M", "1M": "1M"}
_COMMON_TO_STOOQ = {"1d": "d", "1w": "w", "1wk": "w", "1mo": "m",
                    "daily": "d", "weekly": "w", "monthly": "m",
                    "d": "d", "w": "w", "m": "m"}
_COMMON_TO_COINBASE = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600,
                       "6h": 21600, "1d": 86400}


def fetch(source: str, symbol: str, interval: str = "1d",
          start=None, end=None, out: str | Path | None = None) -> pd.DataFrame:
    """Fetch OHLC bars from any supported keyless source, one common entry point.

    Routes to :func:`fetch_binance_klines`, :func:`fetch_coinbase`,
    :func:`fetch_stooq`, or :func:`fetch_yahoo` by ``source`` (one of
    :data:`SOURCES`), mapping the common ``interval`` to each source's native form
    where sensible (e.g. ``"1d"`` -> Stooq ``"d"`` / Coinbase ``86400`` seconds).
    Every source returns the same contract: a frame indexed by ``time_utc``
    (tz-naive UTC) with float ``open/high/low/close/volume``. If ``out`` is given,
    also writes a ``time_utc,open,high,low,close,volume`` CSV. No API key for any
    source. Raises :class:`ValueError` for an unknown ``source``.
    """
    src = str(source).lower()
    if src not in SOURCES:
        raise ValueError(f"unknown source {source!r}; known: {sorted(SOURCES)}")
    if src == "binance":
        bi = _COMMON_TO_BINANCE.get(interval, interval)
        df = fetch_binance_klines(symbol, bi, start if start is not None else 0)
        df = df.rename(columns={"tick_volume": "volume"})
    elif src == "coinbase":
        gran = _COMMON_TO_COINBASE.get(interval)
        if gran is None:
            gran = int(interval) if str(interval).isdigit() else 86400
        df = fetch_coinbase(symbol, granularity=gran, start=start, end=end)
    elif src == "stooq":
        si = _COMMON_TO_STOOQ.get(interval, interval)
        df = fetch_stooq(symbol, interval=si, start=start, end=end)
    else:  # yahoo
        df = fetch_yahoo(symbol, interval=interval, start=start, end=end)
    if out is not None:
        _write_csv(df, out)
    return df


# --- content-hashed parquet cache -------------------------------------------

def _hash(*parts) -> str:
    """16-hex-char digest of arbitrary JSON-able parts (sorted keys) — stable across
    runs so the same inputs map to the same cache file. Ported from ml/data_prep.py."""
    h = hashlib.sha1(json.dumps(parts, default=str, sort_keys=True).encode()).hexdigest()
    return h[:16]


def hashed_parquet_cache(key_parts, builder: Callable[[], pd.DataFrame],
                         cache_dir: str | Path) -> pd.DataFrame:
    """Memoize an expensive DataFrame build to a content-keyed parquet file.

    The cache filename is a hash of ``key_parts`` (any JSON-able values — file
    stamps, config dicts, param tuples): if the file exists it is read, otherwise
    ``builder()`` runs and its result is written. Change any key part and you get a
    fresh build — no stale-cache bug from mutating inputs under a fixed name.
    Needs the optional ``pyarrow`` extra for the parquet I/O.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _hash(key_parts)
    path = cache_dir / f"cache_{key}.parquet"
    if path.exists():
        return _read_parquet(path)
    df = builder()
    try:
        df.to_parquet(path)
    except ImportError as e:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "hashed_parquet_cache needs the optional 'pyarrow' dependency "
            "(pip install pyarrow)") from e
    return df


# --- funding rates ------------------------------------------------------------

def _parse_funding_rates(rows: list) -> pd.DataFrame:
    """Parse Binance futures ``/fundingRate`` rows into a one-column ``rate`` frame.

    Each row is ``{"symbol", "fundingTime" (ms), "fundingRate" (str), ...}``.
    Returns a frame indexed by ``time_utc`` (tz-naive UTC ``DatetimeIndex``, sorted
    ascending, de-duplicated keep-first) with a single float ``rate`` column — the
    per-interval funding fraction (~every 8h on Binance; longs pay shorts when
    positive). Pure and offline-testable, like every parser in this module.
    """
    if not rows:
        return pd.DataFrame({"rate": pd.Series(dtype=float)},
                            index=pd.DatetimeIndex([], name="time_utc"))
    idx = pd.to_datetime([int(r["fundingTime"]) for r in rows], unit="ms")
    df = pd.DataFrame({"rate": [float(r["fundingRate"]) for r in rows]},
                      index=pd.DatetimeIndex(idx, name="time_utc"))
    df = df.sort_index()
    return df[~df.index.duplicated(keep="first")]


def fetch_funding_rates(symbol: str = "BTCUSDT", limit: int = 1000) -> pd.DataFrame:
    """Fetch perpetual funding-rate history from Binance futures (keyless).

    Hits ``https://fapi.binance.com/fapi/v1/fundingRate`` for ``symbol`` (at most
    ``limit`` <= 1000 most-recent settlements, ~8h apart => ~333 days per call)
    through the shared stdlib :func:`_http_get` transport. Funding is the carry of a
    perpetual: the periodic payment that pins the perp to spot — the natural input
    to :class:`edgekit.strategy.Carry` on a crypto universe.

    Returns a frame indexed by ``time_utc`` (tz-naive UTC) with one float ``rate``
    column (parsing lives in :func:`_parse_funding_rates`). Offline or blocked, this
    raises a clear :class:`ConnectionError` instead of an opaque urllib traceback.
    """
    url = (f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={symbol}"
           f"&limit={int(limit)}")
    try:
        body = _http_get(url)
    except Exception as e:
        raise ConnectionError(
            f"fetch_funding_rates: could not reach the Binance futures API "
            f"({url}) — offline, blocked, or rate-limited: {e}") from e
    return _parse_funding_rates(json.loads(body))


# --- information-driven bars (volume / dollar / imbalance) --------------------

def _bar_volume_col(df: pd.DataFrame) -> str:
    """The volume column of a bar frame — ``volume`` (fetch contract) or
    ``tick_volume`` (loader contract), whichever is present."""
    for c in ("volume", "tick_volume"):
        if c in df.columns:
            return c
    raise ValueError(
        f"bar sampling needs a 'volume' or 'tick_volume' column; have {list(df.columns)}")


def _agg_buckets(df: pd.DataFrame, bucket_id: np.ndarray, vol_col: str) -> pd.DataFrame:
    """Aggregate source bars per bucket id with the only correct OHLCV reduction
    (first/max/min/last/sum). Each output bar is stamped with the timestamp of the
    LAST source bar in its bucket — the moment the bar completed, so acting on a bar
    at its own timestamp never reads the future."""
    g = df.groupby(bucket_id)
    out = pd.DataFrame({
        "open": g["open"].first(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
        "volume": g[vol_col].sum(),
    })
    ts = df.index.to_series().groupby(bucket_id).last()
    out.index = pd.DatetimeIndex(ts.to_numpy(), name="time_utc")
    return out


def volume_bars(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Resample time bars into **volume bars**: one bar per ``threshold`` units traded.

    Clock bars sample the market at arbitrary times; volume bars sample it by
    activity, so busy periods produce many bars and dead ones few — returns per bar
    are closer to i.i.d. (the López de Prado argument for information-driven bars).
    A source bar joins the bucket open when it arrives; the bar whose volume carries
    the running total across a multiple of ``threshold`` closes the bucket. The
    final partial bucket is kept, so the bar count is ``≈ total_volume/threshold``.

    ``df`` is an OHLC-contract frame with a ``volume``/``tick_volume`` column;
    ``threshold`` is in the same units. Returns OHLCV bars stamped at completion time.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    df = as_ohlc(df)
    vc = _bar_volume_col(df)
    w = df[vc].to_numpy(float)
    cum_before = np.cumsum(w) - w                    # cumulative volume BEFORE each row
    bucket = np.floor(cum_before / float(threshold)).astype(int)
    return _agg_buckets(df, bucket, vc)


def dollar_bars(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Resample time bars into **dollar bars**: one bar per ``threshold`` of value traded.

    Like :func:`volume_bars` but the running total is ``close * volume`` — traded
    value, not unit count. This is the more stable choice across long histories:
    when the price 10x-es, a fixed unit-volume threshold silently 10x-es the value
    per bar, while a dollar threshold keeps bars economically comparable. Same
    bucketing and completion-time stamping as :func:`volume_bars`; the final partial
    bucket is kept.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    df = as_ohlc(df)
    vc = _bar_volume_col(df)
    w = df["close"].to_numpy(float) * df[vc].to_numpy(float)
    cum_before = np.cumsum(w) - w
    bucket = np.floor(cum_before / float(threshold)).astype(int)
    return _agg_buckets(df, bucket, vc)


def imbalance_bars(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Resample time bars into **imbalance bars**: close a bar when the absolute
    signed-volume imbalance since the bar opened reaches ``threshold``.

    Each source bar's volume is signed by the tick rule
    (:func:`edgekit.microstructure.tick_rule` — +1 on an uptick, -1 on a downtick,
    carry-forward on no change) and accumulated; when ``|Σ sign·volume|`` crosses
    ``threshold`` the bar closes and the accumulator resets. One-sided flow — the
    footprint of informed trading — mints bars quickly; balanced churn does not, so
    these bars oversample exactly the periods where prices are being pushed. The
    final partial bucket is kept.

    ``edgekit.microstructure`` is imported lazily so ``import edgekit.data`` never
    depends on it; a missing module raises a clear ImportError here instead.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    try:
        from .microstructure import tick_rule
    except ImportError as e:  # pragma: no cover - depends on module availability
        raise ImportError(
            "imbalance_bars needs edgekit.microstructure.tick_rule; "
            "the edgekit.microstructure module is not available") from e
    df = as_ohlc(df)
    vc = _bar_volume_col(df)
    sv = np.asarray(tick_rule(df["close"].to_numpy(float)), float) * df[vc].to_numpy(float)
    n = len(df)
    bucket = np.zeros(n, dtype=int)
    b = 0
    run = 0.0
    for i in range(n):
        run += sv[i]
        bucket[i] = b
        if abs(run) >= threshold:                    # this row completes the bar
            b += 1
            run = 0.0
    return _agg_buckets(df, bucket, vc)
