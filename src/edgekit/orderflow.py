"""Order flow and the order book: who traded, at what price, and what was resting there.

Bars say where price went. Order flow says who pushed it: every trade has an
aggressor, the side that crossed the spread. Buy-aggressor volume minus
sell-aggressor volume is delta, and its running sum is cumulative volume delta
(CVD). The order book is the other half: the resting bids and asks that the
aggressors trade into.

Three levels of data, from the cheapest up:

1. Bar flow. Binance klines carry taker-buy volume and the trade count for every
   bar of their history, so delta and CVD cost nothing extra
   (fetch_flow_klines, add_flow).
2. Trades. Aggregate trades with the aggressor side (load_agg_trades,
   fetch_agg_trades, load_tardis_trades). From these come any bar size
   (flow_bars), the footprint (volume at each price split by aggressor) and the
   volume profile.
3. The book. Snapshots (fetch_depth, record_depth, load_book_snapshots,
   load_book_depth) and what is read off them: imbalance, microprice, order-flow
   imbalance, depth curves, slippage, walls and the liquidity heatmap.

Sign convention: +1 is a buy aggressor (lifted the ask), -1 a sell aggressor (hit
the bid). Everything rolling is causal (bar t uses bars <= t), so call
edgekit.core.lag before acting on it. numpy + pandas only.
"""
from __future__ import annotations

import io
import json
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

TRADE_COLS = ["price", "qty", "side"]
_AGG_NAMES = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id",
              "transact_time", "is_buyer_maker", "is_best_match"]
_REST = "https://data-api.binance.vision/api/v3"  # public market data, no key


def download(url: str, path, max_bytes: int | None = None) -> Path:
    """Save a public data file (skipped when it already exists) and return its path.

    max_bytes keeps only the start of a large file: a truncated .csv.gz still
    loads with the readers here, which is how a free multi-gigabyte book file
    becomes a small sample. Same transport as the other edgekit fetchers.
    """
    import urllib.request

    from .data import _HEADERS, _SSL_CTX
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=_HEADERS), timeout=120, context=_SSL_CTX) as r:
        tmp.write_bytes(r.read(max_bytes) if max_bytes else r.read())
    tmp.replace(path)
    return path


# --------------------------------------------------------------------------- #
# trades
# --------------------------------------------------------------------------- #
def _epoch_index(x) -> pd.DatetimeIndex:
    """Epoch seconds, milliseconds, microseconds or nanoseconds to a UTC-naive index."""
    a = np.asarray(x, dtype="int64")
    if not len(a):
        return pd.DatetimeIndex([], name="time_utc")
    m = int(np.median(a))
    unit = "s" if m < 10**11 else "ms" if m < 10**14 else "us" if m < 10**17 else "ns"
    return pd.DatetimeIndex(pd.to_datetime(a, unit=unit), name="time_utc")


def as_trades(df: pd.DataFrame) -> pd.DataFrame:
    """Check and normalise a trade frame: DatetimeIndex, float price and qty, side in {+1, -1}."""
    missing = [c for c in TRADE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"trades missing columns {missing}; have {list(df.columns)}")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("trades must have a DatetimeIndex")
    out = df[TRADE_COLS].astype(float)
    out["side"] = np.where(out["side"].to_numpy() >= 0, 1.0, -1.0)
    return out.sort_index(kind="stable")


def _truthy(s: pd.Series) -> np.ndarray:
    if s.dtype == bool:
        return s.to_numpy()
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "t"]).to_numpy()


def _parse_agg_trades(raw: pd.DataFrame) -> pd.DataFrame:
    idx = _epoch_index(raw["transact_time"].to_numpy())
    maker = _truthy(raw["is_buyer_maker"])  # the buyer was resting, so the aggressor sold
    return as_trades(pd.DataFrame({"price": raw["price"].to_numpy(float), "qty": raw["quantity"].to_numpy(float),
                                   "side": np.where(maker, -1.0, 1.0)}, index=idx))


def load_agg_trades(path) -> pd.DataFrame:
    """Read a Binance aggTrades file, as published free at data.binance.vision (.csv or .zip).

    Spot files have no header and futures files have one; timestamps are
    milliseconds in older files and microseconds in newer ones. All are handled.
    Returns the trade frame: index time_utc, columns price, qty, side.
    """
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            data = z.read(z.namelist()[0])
    else:
        data = path.read_bytes()
    head = data[:200].split(b"\n", 1)[0].split(b",")[0]
    has_header = not head.replace(b".", b"").strip().isdigit()
    raw = pd.read_csv(io.BytesIO(data), header=0 if has_header else None)
    raw.columns = _AGG_NAMES[: raw.shape[1]]
    return _parse_agg_trades(raw)


def _parse_agg_json(rows: list) -> pd.DataFrame:
    if not rows:
        return as_trades(pd.DataFrame({c: [] for c in TRADE_COLS}, index=pd.DatetimeIndex([], name="time_utc")))
    idx = _epoch_index([r["T"] for r in rows])
    return as_trades(pd.DataFrame({"price": [float(r["p"]) for r in rows], "qty": [float(r["q"]) for r in rows],
                                   "side": [-1.0 if r["m"] else 1.0 for r in rows]}, index=idx))


def fetch_agg_trades(symbol: str = "BTCUSDT", start=None, end=None, max_trades: int = 200_000) -> pd.DataFrame:
    """Fetch aggregate trades from Binance's public market-data API (no key).

    With no start this returns the latest 1,000. With a start it pages forward
    to end (default now), stopping at max_trades. For whole days of history the
    daily files at data.binance.vision are far faster: see load_agg_trades.
    """
    from .data import _http_get, _to_ms
    if start is None:
        return _parse_agg_json(json.loads(_http_get(f"{_REST}/aggTrades?symbol={symbol}&limit=1000")))
    t0 = _to_ms(start)
    t1 = _to_ms(end) if end is not None else int(pd.Timestamp.now("UTC").value // 1_000_000)
    first = min(t1, t0 + 3_600_000 - 1)
    rows = json.loads(_http_get(f"{_REST}/aggTrades?symbol={symbol}&startTime={t0}&endTime={first}&limit=1000"))
    out = list(rows)
    while rows and len(out) < max_trades and rows[-1]["T"] < t1:
        rows = json.loads(_http_get(f"{_REST}/aggTrades?symbol={symbol}&fromId={rows[-1]['a'] + 1}&limit=1000"))
        out.extend(rows)
    return _parse_agg_json([r for r in out if r["T"] <= t1][:max_trades])


def load_tardis_trades(path) -> pd.DataFrame:
    """Read a Tardis.dev trades CSV (its first-of-the-month files are free for every exchange)."""
    raw = _read_csv_tolerant(path)
    idx = _epoch_index(raw["timestamp"].to_numpy())
    side = np.where(raw["side"].astype(str).str.lower().to_numpy() == "sell", -1.0, 1.0)
    return as_trades(pd.DataFrame({"price": raw["price"].to_numpy(float), "qty": raw["amount"].to_numpy(float),
                                   "side": side}, index=idx))


def flow_bars(trades: pd.DataFrame, rule: str = "1min") -> pd.DataFrame:
    """Build OHLCV bars with order flow from trades.

    Columns: open, high, low, close, volume, buy_volume, sell_volume, delta,
    trades, vwap. Bars with no trades are dropped rather than invented.
    """
    t = as_trades(trades)
    q, buy = t["qty"], t["qty"].where(t["side"] > 0, 0.0)
    kw = {"label": "left", "closed": "left"}
    g = t["price"].resample(rule, **kw)
    out = g.ohlc()
    out["volume"] = q.resample(rule, **kw).sum()
    out["buy_volume"] = buy.resample(rule, **kw).sum()
    out["sell_volume"] = out["volume"] - out["buy_volume"]
    out["delta"] = out["buy_volume"] - out["sell_volume"]
    out["trades"] = g.count().astype(float)
    out["vwap"] = (t["price"] * q).resample(rule, **kw).sum() / out["volume"].where(out["volume"] > 0)
    return out[out["trades"] > 0]


def _parse_flow_klines(rows: list) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime([int(r[0]) for r in rows], unit="ms"), name="time_utc")

    def col(j):
        return np.array([float(r[j]) for r in rows])

    df = pd.DataFrame({"open": col(1), "high": col(2), "low": col(3), "close": col(4), "volume": col(5),
                       "buy_volume": col(9), "trades": col(8)}, index=idx)
    return add_flow(df[~df.index.duplicated(keep="first")].sort_index())


def fetch_flow_klines(symbol: str = "BTCUSDT", interval: str = "1h", start="2024-01-01", end=None) -> pd.DataFrame:
    """Binance bars with order flow for their whole history, free.

    Every Binance kline carries the taker-buy volume and the number of trades,
    so delta and CVD exist for any bar size back to the listing date without
    downloading a single trade. Returns OHLCV plus buy_volume, sell_volume,
    delta, delta_pct, cvd and trades.
    """
    from .data import _INTERVAL_MS, _http_get, _to_ms
    step = _INTERVAL_MS[interval]
    t = _to_ms(start)
    t1 = _to_ms(end) if end is not None else int(pd.Timestamp.now("UTC").value // 1_000_000)
    rows: list = []
    while t < t1:
        url = f"{_REST}/klines?symbol={symbol}&interval={interval}&startTime={t}&endTime={t1}&limit=1000"
        page = json.loads(_http_get(url))
        if not page:
            break
        rows.extend(page)
        t = int(page[-1][0]) + step
        if len(page) < 1000:
            break
    return _parse_flow_klines(rows)


def add_flow(bars: pd.DataFrame, buy_col: str = "buy_volume") -> pd.DataFrame:
    """Add sell_volume, delta, delta_pct and cvd to bars that have volume and buy volume."""
    if buy_col not in bars.columns or "volume" not in bars.columns:
        raise ValueError(f"bars need 'volume' and '{buy_col}' columns to derive order flow")
    out = bars.copy()
    v, b = out["volume"].astype(float), out[buy_col].astype(float)
    out["buy_volume"] = b
    out["sell_volume"] = v - b
    out["delta"] = 2.0 * b - v
    out["delta_pct"] = (out["delta"] / v.where(v > 0)).fillna(0.0)
    out["cvd"] = out["delta"].cumsum()
    return out


def has_flow(bars: pd.DataFrame) -> bool:
    """True when the bars carry order flow (a delta or buy_volume column)."""
    return "delta" in bars.columns or ("buy_volume" in bars.columns and "volume" in bars.columns)


def delta(bars: pd.DataFrame) -> np.ndarray:
    """Per-bar delta (buy-aggressor minus sell-aggressor volume) as an array."""
    if "delta" in bars.columns:
        return bars["delta"].to_numpy(float)
    if "buy_volume" in bars.columns and "volume" in bars.columns:
        return 2.0 * bars["buy_volume"].to_numpy(float) - bars["volume"].to_numpy(float)
    raise ValueError("these bars have no order flow: no 'delta' or 'buy_volume' column")


def cvd(bars: pd.DataFrame, window: int | None = None) -> np.ndarray:
    """Cumulative volume delta. With a window it is the rolling sum over that many bars instead."""
    d = delta(bars)
    if window is None:
        return np.cumsum(d)
    return pd.Series(d).rolling(int(window), min_periods=1).sum().to_numpy()


def delta_divergence(close, cvd_values, lookback: int = 20) -> np.ndarray:
    """Price and CVD disagreeing at an extreme: +1 bullish, -1 bearish, 0 otherwise.

    Bearish: price closes at a new lookback-bar high while CVD does not, so the
    high was made without net buying. Bullish is the mirror. Causal: bar t uses
    bars <= t.
    """
    c, v = pd.Series(np.asarray(close, float)), pd.Series(np.asarray(cvd_values, float))
    n = int(lookback)
    c_hi, c_lo = c >= c.rolling(n).max(), c <= c.rolling(n).min()
    v_hi, v_lo = v >= v.rolling(n).max(), v <= v.rolling(n).min()
    return np.where(c_hi & ~v_hi, -1.0, np.where(c_lo & ~v_lo, 1.0, 0.0))


def absorption(bars: pd.DataFrame, window: int = 50) -> np.ndarray:
    """One-sided volume taken per unit of range, as a rolling z-score.

    A high value means heavy aggressive flow that barely moved price: someone
    was absorbing it with resting orders. Causal.
    """
    d = np.abs(delta(bars))
    rng = (bars["high"] - bars["low"]).to_numpy(float)
    x = pd.Series(np.log1p(d / np.where(rng > 0, rng, np.nan))).ffill()
    mu = x.rolling(window, min_periods=max(2, window // 2)).mean()
    sd = x.rolling(window, min_periods=max(2, window // 2)).std()
    return ((x - mu) / sd.where(sd > 0)).to_numpy()


def large_trades(trades: pd.DataFrame, quantile: float = 0.99) -> pd.DataFrame:
    """The trades at or above a size quantile: the prints worth marking on a chart."""
    t = as_trades(trades)
    return t[t["qty"] >= t["qty"].quantile(quantile)]


# --------------------------------------------------------------------------- #
# footprint and volume profile
# --------------------------------------------------------------------------- #
def footprint(trades: pd.DataFrame, rule: str = "5min", tick: float = 1.0) -> pd.DataFrame:
    """Volume at each price inside each bar, split by aggressor.

    Returns a frame indexed by (bar, price) with bid_volume (sell aggressors
    hitting the bid), ask_volume (buy aggressors lifting the ask), delta and
    total. tick is the price bucket size.
    """
    if tick <= 0:
        raise ValueError("tick must be positive")
    t = as_trades(trades)
    q, s = t["qty"].to_numpy(), t["side"].to_numpy()
    df = pd.DataFrame({"bar": t.index.floor(rule), "price": np.floor(t["price"].to_numpy() / tick + 1e-9) * tick,
                       "bid_volume": np.where(s < 0, q, 0.0), "ask_volume": np.where(s > 0, q, 0.0)})
    out = df.groupby(["bar", "price"], sort=True)[["bid_volume", "ask_volume"]].sum()
    out["delta"] = out["ask_volume"] - out["bid_volume"]
    out["total"] = out["ask_volume"] + out["bid_volume"]
    return out


def footprint_imbalance(fp: pd.DataFrame, ratio: float = 3.0, min_volume: float = 0.0) -> pd.DataFrame:
    """Diagonal imbalances in a footprint: +1 buy, -1 sell, 0 none, for each cell.

    The standard comparison is diagonal: buying at a price against selling one
    level below. A buy imbalance is ask_volume >= ratio x the bid_volume of the
    level under it. Adds an imbalance column and returns the frame.
    """
    out = fp.copy()
    below_bid = fp.groupby(level=0)["bid_volume"].shift(1)
    above_ask = fp.groupby(level=0)["ask_volume"].shift(-1)
    buy = (fp["ask_volume"] >= ratio * below_bid) & (fp["ask_volume"] > min_volume) & (below_bid > 0)
    sell = (fp["bid_volume"] >= ratio * above_ask) & (fp["bid_volume"] > min_volume) & (above_ask > 0)
    out["imbalance"] = np.where(buy, 1.0, np.where(sell, -1.0, 0.0))
    return out


def volume_profile(price, volume, tick: float | None = None, bins: int = 60, value_area: float = 0.70) -> dict:
    """Volume by price, with the point of control and the value area.

    price and volume are matching arrays: trades, or bar closes (or typical
    prices) with bar volumes. Returns a dict with profile (a Series indexed by
    price), poc, vah, val and total. The value area is grown outward from the
    point of control until it holds value_area of the volume.
    """
    p, v = np.asarray(price, float), np.asarray(volume, float)
    ok = np.isfinite(p) & np.isfinite(v)
    p, v = p[ok], v[ok]
    if not len(p):
        raise ValueError("no prices to profile")
    if tick is None:
        span = float(p.max() - p.min())
        tick = span / bins if span > 0 else max(abs(float(p[0])) * 1e-4, 1e-9)
    lo = np.floor(p.min() / tick) * tick
    k = np.floor((p - lo) / tick + 1e-9).astype(int)
    vol = np.bincount(k, weights=v)
    levels = lo + tick * np.arange(len(vol))
    i = int(np.argmax(vol))
    a = b = i
    need, got = value_area * vol.sum(), vol[i]
    while got < need and (a > 0 or b < len(vol) - 1):
        up = vol[b + 1] if b < len(vol) - 1 else -1.0
        dn = vol[a - 1] if a > 0 else -1.0
        if up >= dn:
            b += 1
            got += vol[b]
        else:
            a -= 1
            got += vol[a]
    return {"profile": pd.Series(vol, index=pd.Index(levels, name="price"), name="volume"),
            "poc": float(levels[i]), "vah": float(levels[b] + tick), "val": float(levels[a]), "total": float(vol.sum())}


# --------------------------------------------------------------------------- #
# the order book
# --------------------------------------------------------------------------- #
def _parse_depth(obj: dict) -> dict:
    def side(k):
        return np.array([[float(p), float(q)] for p, q in obj.get(k, [])], float).reshape(-1, 2)

    return {"bids": side("bids"), "asks": side("asks"), "id": obj.get("lastUpdateId")}


def fetch_depth(symbol: str = "BTCUSDT", limit: int = 100) -> dict:
    """One order-book snapshot from Binance's public API: {"bids": [[price, size], ...], "asks": [...]}.

    Bids are best-first (descending), asks best-first (ascending). There is no
    free history of the full book: to study it over time, record snapshots
    (record_depth) or use a free sample (load_book_snapshots).
    """
    from .data import _http_get
    return _parse_depth(json.loads(_http_get(f"{_REST}/depth?symbol={symbol}&limit={int(limit)}")))


def snapshot_row(depth: dict, levels: int = 20) -> dict:
    """One fetch_depth result as a wide row, in the layout load_book_snapshots returns."""
    row = {}
    for name in ("asks", "bids"):
        a = depth[name]
        for i in range(min(levels, len(a))):
            row[f"{name}[{i}].price"], row[f"{name}[{i}].amount"] = float(a[i, 0]), float(a[i, 1])
    return row


def record_depth(symbol: str = "BTCUSDT", seconds: float = 60.0, every: float = 1.0, levels: int = 20) -> pd.DataFrame:
    """Poll the book for a while and return the snapshots in the same wide layout as load_book_snapshots."""
    import time
    rows, stamps, end = [], [], time.time() + seconds
    while time.time() < end:
        rows.append(snapshot_row(fetch_depth(symbol, max(levels, 5)), levels))
        stamps.append(pd.Timestamp.now("UTC").tz_localize(None))
        time.sleep(max(0.0, every))
    return pd.DataFrame(rows, index=pd.DatetimeIndex(stamps, name="time_utc"))


def _read_csv_tolerant(path, nrows: int | None = None) -> pd.DataFrame:
    """read_csv that also reads a truncated .gz (a partial download) up to where it stops."""
    try:
        return pd.read_csv(path, nrows=nrows)
    except (EOFError, OSError, zlib.error):
        chunks, d = [], zlib.decompressobj(16 + zlib.MAX_WBITS)
        with open(path, "rb") as f:
            while b := f.read(1 << 20):
                try:
                    chunks.append(d.decompress(b))
                except zlib.error:
                    break
        text = b"".join(chunks).decode("utf-8", "ignore")
        return pd.read_csv(io.StringIO(text[: text.rfind("\n") + 1]), nrows=nrows)


def load_book_snapshots(path, nrows: int | None = None) -> pd.DataFrame:
    """Read a Tardis.dev book_snapshot_N CSV: one row per book update, top N levels a side.

    Columns stay as published (asks[0].price, asks[0].amount, bids[0].price ...),
    indexed by exchange time. Use book_arrays to get plain matrices.
    """
    raw = _read_csv_tolerant(path, nrows)
    keep = [c for c in raw.columns if c.startswith(("asks[", "bids["))]
    out = raw[keep].astype(float)
    out.index = _epoch_index(raw["timestamp"].to_numpy())
    return out


def book_arrays(snapshots: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Wide snapshots to four (time x level) matrices: bid_px, bid_sz, ask_px, ask_sz, best level first."""
    n = sum(1 for c in snapshots.columns if c.startswith("bids[") and c.endswith(".price"))

    def pick(side, what):
        return snapshots[[f"{side}[{i}].{what}" for i in range(n)]].to_numpy(float)

    return pick("bids", "price"), pick("bids", "amount"), pick("asks", "price"), pick("asks", "amount")


def load_book_depth(path) -> pd.DataFrame:
    """Read a Binance futures bookDepth file (free at data.binance.vision, .csv or .zip).

    These give the resting size within 1% to 5% of the mid on each side, about
    twice a minute. Returns a frame indexed by time with one column per
    percentage band (negative = bids below, positive = asks above) in base
    units, plus the same bands in quote currency as notional_<band>.
    """
    raw = pd.read_csv(path)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    depth = raw.pivot_table(index="timestamp", columns="percentage", values="depth", aggfunc="last")
    notional = raw.pivot_table(index="timestamp", columns="percentage", values="notional", aggfunc="last")
    notional.columns = [f"notional_{c:g}" for c in notional.columns]
    depth.columns = [float(c) for c in depth.columns]
    out = pd.concat([depth, notional], axis=1)
    out.index.name = "time_utc"
    return out


def depth_band_imbalance(depth: pd.DataFrame, pct: float = 1.0) -> pd.Series:
    """Imbalance of resting size within pct percent of the mid, from load_book_depth: (bid - ask) / (bid + ask)."""
    b, a = depth[-float(pct)].astype(float), depth[float(pct)].astype(float)
    return ((b - a) / (b + a).where((b + a) > 0)).rename(f"imbalance_{pct:g}pct")


def spread(bid, ask) -> np.ndarray:
    """Quoted spread as a fraction of the mid."""
    b, a = np.asarray(bid, float), np.asarray(ask, float)
    return (a - b) / ((a + b) / 2.0)


def book_imbalance(bid_sz, ask_sz, levels: int | None = None):
    """Resting-size imbalance in [-1, 1]: (bids - asks) / (bids + asks) over the top levels.

    Takes vectors (one snapshot, returns a float) or (time x level) matrices
    (returns an array). Positive means more size is bid than offered.
    """
    b, a = np.atleast_2d(np.asarray(bid_sz, float)), np.atleast_2d(np.asarray(ask_sz, float))
    if levels is not None:
        b, a = b[:, :levels], a[:, :levels]
    sb, sa = np.nansum(b, axis=1), np.nansum(a, axis=1)
    out = np.divide(sb - sa, sb + sa, out=np.zeros_like(sb), where=(sb + sa) > 0)
    return out if np.ndim(bid_sz) > 1 else float(out[0])


def microprice(bid, ask, bid_sz, ask_sz) -> np.ndarray:
    """Size-weighted mid: it leans toward the side with less resting size, where price is likelier to go next."""
    b, a, qb, qa = (np.asarray(x, float) for x in (bid, ask, bid_sz, ask_sz))
    tot = qb + qa
    return np.where(tot > 0, (a * qb + b * qa) / np.where(tot > 0, tot, 1.0), (a + b) / 2.0)


def ofi(bid, bid_sz, ask, ask_sz) -> np.ndarray:
    """Order-flow imbalance at the best quotes (Cont, Kukanov and Stoikov, 2014), one value per update.

    It counts what was added to or taken from the best bid and ask between
    consecutive snapshots. Positive values are net buying pressure. The first
    element is 0.
    """
    b, qb, a, qa = (np.asarray(x, float) for x in (bid, bid_sz, ask, ask_sz))
    out = np.zeros(len(b))
    if len(b) < 2:
        return out
    db, da = np.diff(b), np.diff(a)
    bid_flow = np.where(db > 0, qb[1:], np.where(db < 0, -qb[:-1], qb[1:] - qb[:-1]))
    ask_flow = np.where(da < 0, qa[1:], np.where(da > 0, -qa[:-1], qa[1:] - qa[:-1]))
    out[1:] = bid_flow - ask_flow
    return out


def depth_curve(levels) -> pd.DataFrame:
    """Cumulative size and notional walking away from the best price, for one side (best-first [[price, size], ...])."""
    a = np.asarray(levels, float).reshape(-1, 2)
    return pd.DataFrame({"price": a[:, 0], "size": a[:, 1], "cum_size": np.cumsum(a[:, 1]),
                         "cum_notional": np.cumsum(a[:, 0] * a[:, 1])})


def slippage(levels, qty: float) -> dict:
    """Walk one side of the book with a market order of qty: average fill, worst price, fraction filled, slippage."""
    a = np.asarray(levels, float).reshape(-1, 2)
    if not len(a) or qty <= 0:
        return {"avg": float("nan"), "worst": float("nan"), "filled": 0.0, "slippage": float("nan")}
    before = np.concatenate([[0.0], np.cumsum(a[:, 1])[:-1]])
    take = np.minimum(a[:, 1], np.maximum(qty - before, 0.0))
    got = float(take.sum())
    if got <= 0:
        return {"avg": float("nan"), "worst": float("nan"), "filled": 0.0, "slippage": float("nan")}
    avg = float((take * a[:, 0]).sum() / got)
    return {"avg": avg, "worst": float(a[np.nonzero(take)[0][-1], 0]), "filled": min(1.0, got / qty),
            "slippage": float(abs(avg - a[0, 0]) / a[0, 0])}


def walls(levels, k: int = 3, min_ratio: float = 3.0) -> pd.DataFrame:
    """The largest resting orders on one side: levels at least min_ratio times the median size, biggest first."""
    a = np.asarray(levels, float).reshape(-1, 2)
    if not len(a):
        return pd.DataFrame({"price": [], "size": [], "ratio": []})
    med = float(np.median(a[:, 1])) or 1e-12
    df = pd.DataFrame({"price": a[:, 0], "size": a[:, 1], "ratio": a[:, 1] / med})
    return df[df["ratio"] >= min_ratio].sort_values("size", ascending=False).head(k).reset_index(drop=True)


def book_heatmap(snapshots: pd.DataFrame, tick: float | None = None, rows: int = 120, cols: int = 400) -> dict:
    """Resting liquidity through time on a fixed price grid: the picture behind a depth heatmap.

    Returns a dict with times, prices, bids, asks and mid, where bids and asks
    are (price x time) matrices of resting size. Snapshots are thinned to at
    most cols columns and prices bucketed into about rows levels.
    """
    step = max(1, len(snapshots) // cols)
    snap = snapshots.iloc[::step]
    bp, bs, ap, az = book_arrays(snap)
    lo, hi = float(np.nanmin(bp)), float(np.nanmax(ap))
    if tick is None:
        tick = (hi - lo) / rows if hi > lo else 1.0
    n = int(np.ceil((hi - lo) / tick)) + 1
    prices = lo + tick * np.arange(n)
    bids, asks = np.zeros((n, len(snap))), np.zeros((n, len(snap)))
    for mat, px, sz in ((bids, bp, bs), (asks, ap, az)):
        ok = np.isfinite(px)
        k = np.clip(np.floor((np.where(ok, px, lo) - lo) / tick + 1e-9).astype(int), 0, n - 1)
        t = np.broadcast_to(np.arange(len(snap))[:, None], k.shape)
        np.add.at(mat, (k.ravel(), t.ravel()), np.where(ok, np.nan_to_num(sz), 0.0).ravel())
    mid = (bp[:, 0] + ap[:, 0]) / 2.0
    return {"times": snap.index, "prices": prices, "bids": bids, "asks": asks, "mid": mid}


# --------------------------------------------------------------------------- #
# months of history, on your own disk
# --------------------------------------------------------------------------- #
_VISION = "https://data.binance.vision/data"
_KINDS = {"aggTrades": ("spot", "futures"), "bookDepth": ("futures",), "metrics": ("futures",)}


def history_urls(symbol: str, start, end, kind: str = "aggTrades", market: str = "spot") -> list[tuple[str, str]]:
    """The free daily files on data.binance.vision covering start..end, as (url, filename) pairs.

    kind is aggTrades (every trade with its aggressor side; spot or futures),
    bookDepth (resting size within 1% to 5% of the mid, twice a minute; futures)
    or metrics (open interest and long/short ratios every 5 minutes; futures).
    """
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {sorted(_KINDS)}")
    if market not in _KINDS[kind]:
        raise ValueError(f"{kind} is published for {' and '.join(_KINDS[kind])} only")
    root = "spot" if market == "spot" else "futures/um"
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D")
    base = f"{_VISION}/{root}/daily/{kind}/{symbol}"
    return [(f"{base}/{symbol}-{kind}-{d:%Y-%m-%d}.zip", f"{symbol}-{kind}-{d:%Y-%m-%d}.zip") for d in days]


def _load_metrics(path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw.pop("create_time")), name="time_utc")
    return raw.drop(columns=["symbol"], errors="ignore").astype(float)


def download_history(symbol: str = "BTCUSDT", start=None, end=None, out_dir="orderflow_data",
                     kind: str = "aggTrades", market: str = "spot", bars: str = "1min", keep_raw: bool = False,
                     workers: int = 4, progress=print) -> pd.DataFrame:
    """Download days, months or years of order-flow history to your own disk, free and with no key.

    For aggTrades each day's trades (tens of megabytes) are turned into flow
    bars of size bars (OHLCV, buy_volume, sell_volume, delta, trades, vwap) and
    the raw file is deleted unless keep_raw, so a year of one-minute order flow
    is a few tens of megabytes. For bookDepth and metrics the files are small
    and are joined as they are. Days already on disk are not downloaded again.

    Returns the combined frame and writes it to
    out_dir/<symbol>_<market>_<kind>[_<bars>].csv (and .parquet when pyarrow is
    installed). start defaults to 30 days before end, end to yesterday (UTC).
    """
    from concurrent.futures import ThreadPoolExecutor
    yesterday = pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
    end = pd.Timestamp(end).normalize() if end is not None else yesterday
    start = pd.Timestamp(start).normalize() if start is not None else end - pd.Timedelta(days=29)
    out = Path(out_dir)
    raw_dir = out / "raw"
    day_dir = out / "days" / f"{symbol}_{market}_{kind}" / (bars if kind == "aggTrades" else "all")
    day_dir.mkdir(parents=True, exist_ok=True)
    jobs = history_urls(symbol, start, end, kind, market)
    say = progress or (lambda *_: None)

    def one(job):
        url, name = job
        done = day_dir / name.replace(".zip", ".csv")
        if done.exists():
            return done, "cached"
        try:
            z = download(url, raw_dir / name)
        except Exception as e:  # noqa: BLE001 - a missing day (not yet published, or a delisting) must not stop the rest
            return None, f"missing ({type(e).__name__})"
        try:
            if kind == "aggTrades":
                df = flow_bars(load_agg_trades(z), bars)
            else:
                df = load_book_depth(z) if kind == "bookDepth" else _load_metrics(z)
        except Exception as e:  # noqa: BLE001
            z.unlink(missing_ok=True)
            return None, f"unreadable ({type(e).__name__})"
        df.to_csv(done)
        if not keep_raw:
            z.unlink(missing_ok=True)
        return done, "downloaded"

    parts, n = [], 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for (_, name), (path, status) in zip(jobs, pool.map(one, jobs), strict=True):
            n += 1
            say(f"[{n}/{len(jobs)}] {name}: {status}")
            if path is not None:
                parts.append(path)
    if not parts:
        raise RuntimeError(f"nothing was downloaded for {symbol} {kind} between {start:%Y-%m-%d} and {end:%Y-%m-%d}")
    frame = pd.concat([pd.read_csv(p, index_col=0, parse_dates=True) for p in parts]).sort_index()
    frame = frame[~frame.index.duplicated(keep="first")]
    frame.index.name = "time_utc"
    if kind == "aggTrades":
        frame["cvd"] = frame["delta"].cumsum()
    stem = out / (f"{symbol}_{market}_{kind}" + (f"_{bars}" if kind == "aggTrades" else ""))
    frame.to_csv(stem.with_suffix(".csv"))
    try:
        frame.to_parquet(stem.with_suffix(".parquet"))
    except Exception:  # noqa: BLE001 - parquet is optional (pip install edgekit[io])
        pass
    say(f"{len(frame):,} rows, {frame.index[0]} to {frame.index[-1]} -> {stem.with_suffix('.csv')}")
    return frame


def _main(argv=None) -> int:
    """Command line: python -m edgekit.orderflow BTCUSDT --start 2026-09-01 --end 2026-12-24"""
    import argparse
    ap = argparse.ArgumentParser(prog="edgekit-orderflow",
                                 description="Download free order-flow history from data.binance.vision.")
    ap.add_argument("symbol", nargs="?", default="BTCUSDT")
    ap.add_argument("--start", help="first day, YYYY-MM-DD (default: 30 days before --end)")
    ap.add_argument("--end", help="last day, YYYY-MM-DD (default: yesterday)")
    ap.add_argument("--kind", default="aggTrades", choices=sorted(_KINDS),
                    help="aggTrades (default), bookDepth or metrics")
    ap.add_argument("--market", default=None, choices=["spot", "futures"],
                    help="default: spot for aggTrades, futures otherwise")
    ap.add_argument("--bars", default="1min", help="bar size the trades are turned into (default 1min)")
    ap.add_argument("--out", default="orderflow_data", help="folder to write to")
    ap.add_argument("--keep-raw", action="store_true", help="keep the raw trade files (large)")
    a = ap.parse_args(argv)
    market = a.market or ("spot" if a.kind == "aggTrades" else "futures")
    download_history(a.symbol.upper(), a.start, a.end, a.out, a.kind, market, a.bars, a.keep_raw)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
