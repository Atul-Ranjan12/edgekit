"""Data, frames and the engine calls behind the tools. Everything heavy is imported here, lazily."""
from __future__ import annotations

import json
import math
import os
import re
import traceback
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import playground as pg
from ..costs import CostModel
from .workspace import COSTS, DAY_MS, ToolError, Workspace, iso, js_hash, now_ms, sha, slug

TF_MS = {"1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000, "1h": 3_600_000,
         "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000, "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000}
PEERS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
SPOT_URLS = ("https://api.binance.com/api/v3/klines", "https://data-api.binance.vision/api/v3/klines")
PERP_URLS = ("https://fapi.binance.com/fapi/v1/klines",)
MAX_BARS = 1_500_000


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def data_key(symbol: str, tf: str, market: str = "spot") -> str:
    return f"{slug(symbol).upper()}_{tf}" + ("" if market == "spot" else f"_{slug(market)}")


def _to_ms(x, what: str) -> int:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return int(x if x > 1e11 else x * 1000)
    try:
        ts = pd.Timestamp(str(x))
    except (ValueError, TypeError) as e:
        raise ToolError(f"Could not read the {what} date '{x}'. Use YYYY-MM-DD.") from e
    return int((ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")).value // 1_000_000)


STALE_DAYS = 30
MAX_MARKETS = 40                                           # other datasets one file may declare
MAX_LEGS = 60                                              # legs in one book


def _index(ws: Workspace, raw: bool = False) -> dict:
    """The datasets. Each is sealed over its own last year when it arrives, EXCEPT one that ended more than 30 days before
    the workspace's newest data (a delisted coin): its own last year is an older calendar year that every other dataset
    shows in development, so it is sealed by calendar, at the workspace seal date. raw: as stored, for writing back."""
    idx = ws.read_json("data/index.json", {}) or {}
    if raw or not idx:
        return idx
    cfg = ws.config()
    days = int(cfg.get("seal_days") or 0)
    if days <= 0:
        return idx
    newest = max(int(e["to"]) for e in idx.values())
    day = newest // DAY_MS * DAY_MS
    cal = min(int(cfg.get("seal_anchor", day)), day + DAY_MS) - days * DAY_MS
    for e in idx.values():
        s = e.get("sealed_from")
        if s is not None and int(e["to"]) < newest - STALE_DAYS * DAY_MS and s < cal:
            e["sealed_own"], e["sealed_from"], e["sealed_by"] = s, cal, "calendar"
            e.pop("dev_rows", None)
    return idx


def _fetch_rows(urls, symbol: str, tf: str, t0: int, t1: int) -> list:
    """Every page of klines between t0 and t1, several pages at a time (the pages are known in advance)."""
    from concurrent.futures import ThreadPoolExecutor

    from ..data import _http_get
    step, err = TF_MS[tf], None
    span = 1000 * step
    starts = list(range(t0, t1, span))

    def page(base, s, retries=3):
        out = json.loads(_http_get(f"{base}?symbol={symbol}&interval={tf}&startTime={s}&endTime={min(s + span - 1, t1)}&limit=1000",
                                   retries=retries))
        if not isinstance(out, list):
            raise ToolError(f"Binance answered: {str(out)[:200]}")
        return out
    for base in urls:
        try:
            first = page(base, starts[-1], 1)            # the newest page first: a bad symbol or host fails at once
            with ThreadPoolExecutor(8) as ex:
                pages = list(ex.map(lambda s, base=base: page(base, s), starts[:-1]))
            return [r for pg_ in [*pages, first] for r in pg_]
        except ToolError:
            raise
        except Exception as e:  # noqa: BLE001 - try the next host, then report the last failure
            err = e
    hint = "Check the symbol (for example BTCUSDT)" if "400" in str(err) else "Check the network"
    raise ToolError(f"Could not download {symbol} {tf} from Binance ({type(err).__name__}: {str(err)[:160]}). {hint}, then "
                    "call data_fetch again; or bring your own file with data_import_csv.")


def _store(ws: Workspace, key: str, cols: dict, meta: dict) -> dict:
    t = np.asarray(cols["t"], "int64")
    order = np.argsort(t, kind="stable")
    keep = order[np.concatenate([[True], np.diff(t[order]) > 0])] if len(t) else order
    arrays = {k: np.asarray(v)[keep] for k, v in cols.items() if v is not None}
    t = arrays["t"]
    if len(t) < 300:
        raise ToolError(f"Only {len(t)} bars: the harness needs a few hundred at least. Use an earlier start date.")
    cfg = ws.config()
    with ws.lock():
        idx = _index(ws, raw=True)
        old = idx.get(key, {})
        sealed = old.get("sealed_from", "unset")
        if sealed == "unset":                            # set once, when the dataset first arrives, and never moved:
            days = int(cfg["seal_days"])                 # a seal that follows the latest bar would leak the old seal
            last_day = int(t[-1]) // DAY_MS * DAY_MS
            sealed = None if days <= 0 else min(int(cfg.get("seal_anchor", last_day)), last_day + DAY_MS) - days * DAY_MS
        tmp = ws.path("data", f".{key}.{os.getpid()}.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, ws.path("data", f"{key}.npz"))
        c = arrays["c"]
        entry = {**old, **meta, "key": key, "rows": int(len(t)), "from": int(t[0]), "to": int(t[-1]),
                 "has_flow": "bv" in arrays, "extra": sorted(k[2:] for k in arrays if k.startswith("x_")), "sealed_from": sealed, "fetched_at": now_ms(),
                 "dev_rows": int(len(t) if sealed is None else np.searchsorted(t, sealed)),
                 "hash": js_hash(f"{len(t)}|{int(t[0])}|{int(t[-1])}|{','.join(str(float(x)) for x in c[::97])}")}
        idx[key] = entry
        ws.write_json("data/index.json", idx)
    return entry


def _funding(symbol: str, t0: int, t1: int) -> tuple[np.ndarray, np.ndarray]:
    """Binance USD-M funding settlements between t0 and t1: (times in ms, rates as fractions)."""
    from ..data import _http_get
    ts, rs, s = [], [], t0
    for _ in range(200):
        try:
            rows = json.loads(_http_get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={symbol}&startTime={s}&limit=1000", retries=3))
        except Exception as e:  # noqa: BLE001
            raise ToolError(f"Could not download funding history for {symbol} ({type(e).__name__}: {str(e)[:120]}). "
                            "Call data_fetch again without funding, or retry.") from e
        if not isinstance(rows, list) or not rows:
            break
        ts += [int(r["fundingTime"]) for r in rows]
        rs += [float(r["fundingRate"]) for r in rows]
        if len(rows) < 1000 or ts[-1] >= t1:
            break
        s = ts[-1] + 1
    return np.asarray(ts, "int64"), np.asarray(rs, float)


def data_fetch(ws: Workspace, symbol: str, tf: str, start=None, end=None, market: str = "spot", funding: bool = False) -> dict:
    symbol = slug(symbol).upper()
    if tf not in TF_MS:
        raise ToolError(f"Unknown timeframe '{tf}'. Use one of: {', '.join(TF_MS)}.")
    if market not in ("spot", "perp"):
        raise ToolError("market must be 'spot' or 'perp'.")
    step, now = TF_MS[tf], now_ms()
    t0 = _to_ms(start if start not in (None, "") else "2018-01-01", "start")
    t1 = min(_to_ms(end, "end") if end not in (None, "", "latest") else now, now)
    if (t1 - t0) / step > MAX_BARS:
        raise ToolError(f"That is about {int((t1 - t0) / step):,} bars of {tf}. Choose a later start (at most {MAX_BARS:,} bars).")
    if t1 - t0 < 300 * step:
        raise ToolError("The dates cover fewer than 300 bars. Choose an earlier start.")
    key = data_key(symbol, tf, market)
    old, have = _index(ws).get(key), None
    if old and ws.path("data", f"{key}.npz").exists() and old["from"] <= t0 + step:
        have = dict(np.load(ws.path("data", f"{key}.npz")))
        t0 = int(have["t"][-1])                          # extend: refetch from the last stored bar
    rows = _fetch_rows(SPOT_URLS if market == "spot" else PERP_URLS, symbol, tf, t0, t1) if t0 < t1 else []
    rows = [r for r in rows if int(r[0]) + step <= now]   # a bar that has not closed is not data yet
    new = {"t": [int(r[0]) for r in rows], **{k: [float(r[j]) for r in rows] for k, j in
                                               (("o", 1), ("h", 2), ("l", 3), ("c", 4), ("v", 5), ("n", 8), ("bv", 9))}}
    if have is not None:
        new = {k: np.concatenate([have[k], np.asarray(new[k], have[k].dtype)]) for k in new if k in have and not k.startswith("x_")}
    elif not rows:
        raise ToolError(f"Binance returned no {tf} bars for {symbol} ({market}) in those dates. Check the symbol and dates.")
    if funding and market != "perp":
        raise ToolError("Funding exists only for perpetuals: call data_fetch with market perp and funding true.")
    extra_note = None
    if funding or (old or {}).get("extra") == ["funding"]:
        t = np.asarray(new["t"], "int64")
        ft, fr = _funding(symbol, int(t.min()), int(t.max()) + step)
        per_bar = np.zeros(len(t))                       # the funding settled during each bar, known at its close
        if len(ft):
            order = np.argsort(t, kind="stable")
            j = np.searchsorted(t[order], ft, "left") - 1    # the bar whose (open, open + step] holds the settlement
            ok = (j >= 0) & (ft > t[order][np.clip(j, 0, None)]) & (ft <= t[order][np.clip(j, 0, None)] + step)
            np.add.at(per_bar, order[j[ok]], fr[ok])
            gap = np.diff(ft) if len(ft) > 1 else np.array([28_800_000.0])
            every = float(np.median(gap))
            per_day = float(fr.mean() * 86_400_000 / max(every, 1)) * 1e4
            expect = max((int(t.max()) + step - int(t.min())) / max(every, 1), 1)
            cover, lost = len(ft) / expect, int(len(ft) - ok.sum())
            years = pd.to_datetime(ft, unit="ms").year
            by_year = {int(y): round(float(fr[years == y].sum() / max((years == y).sum() * every / 86_400_000, 1e-9)) * 1e4, 2) for y in sorted(set(years))}
            extra_note = {"settlements": int(len(ft)), "every_hours": round(every / 3_600_000, 1), "coverage": round(float(cover), 3),
                          "longest_gap_hours": round(float(gap.max()) / 3_600_000, 1), "settlements_not_matched_to_a_bar": lost,
                          "average_bps_a_day": round(per_day, 2), "average_bps_a_day_by_year": by_year,
                          "share_of_settlements_at_exactly_1bp": round(float(np.isclose(fr, 0.0001).mean()), 3),
                          "the_column": "bars['funding'] on a bar is the sum of the funding rates settled during that bar (after its open, up "
                                        "to and including its close), as a fraction: 0.0001 is 1 bp. On a 1h bar it is zero except in a "
                                        "settlement hour; on a 4h bar it is one settlement on every second bar; on a 1d bar it is the day's "
                                        "settlements added up. It is known at the bar's close, and means the same at every timeframe.",
                          "note": "Longs pay when it is positive. By default the engine charges the flat per-day cost to both sides; "
                                  'pass cost {"name": "perp", "funding": "signed"} to charge this column with its sign instead, or read '
                                  "bars['funding'] in the strategy."}
            if cover < 0.97 or gap.max() > 3.5 * every or lost:
                extra_note["WARNING"] = (f"Funding history is incomplete: {cover:.0%} of the expected settlements, longest gap "
                                         f"{gap.max() / 3_600_000:.0f} hours, {lost} unmatched. Averages from it are too low.")
            elif abs(per_day) < 0.3:
                extra_note["check"] = ("The average is close to zero. That can be real (a coin whose funding sat at the floor or flipped "
                                       "sign), but compare the by-year figures with the exchange's funding page before relying on it.")
        new["x_funding"] = per_bar
    meta = {"symbol": symbol, "timeframe": tf, "market": market, "source": "binance"}
    e = _store(ws, key, new, meta)
    out = {**describe(e), "added_bars": int(e["rows"] - (len(have["t"]) if have is not None else 0)), "cached": have is not None}
    if extra_note:
        out["funding"] = extra_note
    return out


def data_import_csv(ws: Workspace, path: str, symbol: str, tf: str | None = None, market: str = "csv", extra_columns=None) -> dict:
    p = os.path.expanduser(str(path))
    if not os.path.isfile(p):
        raise ToolError(f"There is no file at {p}. Give the full path to a CSV with time, open, high, low, close columns.")
    try:
        df = pd.read_csv(p)
    except Exception as e:  # noqa: BLE001
        raise ToolError(f"Could not read {p} as CSV: {e}") from e
    low = {c.lower().strip(): c for c in df.columns}

    def col(*names):
        return next((low[n] for n in names if n in low), None)
    tcol = col("time", "timestamp", "date", "datetime", "time_utc", "open_time", "t")
    need = {k: col(k, k[0]) for k in ("open", "high", "low", "close")}
    if tcol is None or None in need.values():
        raise ToolError(f"The CSV needs a time column and open, high, low, close. It has: {', '.join(map(str, df.columns))}.")
    raw = df[tcol]
    if pd.api.types.is_numeric_dtype(raw):
        t = raw.astype("float64").to_numpy()
        t = (t if np.nanmedian(t) > 1e11 else t * 1000).astype("int64")
    else:
        t = pd.to_datetime(raw, utc=True, errors="coerce")
        if t.isna().any():
            raise ToolError(f"{int(t.isna().sum())} rows of '{tcol}' are not dates. Use ISO dates or epoch seconds.")
        t = (t.astype("int64") // 1_000_000).to_numpy() if str(t.dtype).endswith("ns, UTC]") else np.array([int(x.value // 1_000_000) for x in t])  # noqa: E501
    cols = {"t": t, **{k[0]: df[c].astype(float).to_numpy() for k, c in need.items()}}
    v, bv, n = col("volume", "tick_volume", "vol", "v"), col("buy_volume", "taker_buy_volume", "taker_buy_base", "bv"), col("trades", "n")
    cols["v"] = df[v].astype(float).to_numpy() if v else np.zeros(len(df))
    if bv and v:
        cols["bv"] = df[bv].astype(float).to_numpy()
    if n:
        cols["n"] = df[n].astype(float).to_numpy()
    used = {tcol, *need.values(), v, bv, n}
    if extra_columns in ("all", ["all"]):
        extra_columns = [c for c in df.columns if c not in used and pd.api.types.is_numeric_dtype(df[c])]
    for c in extra_columns or []:
        src = low.get(str(c).lower().strip())
        if src is None or src in used:
            raise ToolError(f"extra_columns: the CSV has no spare column '{c}'. Its columns: {', '.join(map(str, df.columns))}.")
        name = re.sub(r"[^a-z0-9_]+", "_", str(c).lower().strip()).strip("_")
        if name in pg._BAR_COLUMNS or not name:
            raise ToolError(f"extra_columns: '{c}' collides with a bar column. Rename it in the file.")
        cols["x_" + name] = pd.to_numeric(df[src], errors="coerce").astype(float).to_numpy()
    step = float(np.median(np.diff(np.sort(cols["t"])))) if len(df) > 2 else 0
    guess = min(TF_MS, key=lambda k: abs(TF_MS[k] - step)) if step else None
    tf = tf or guess
    if tf not in TF_MS:
        raise ToolError(f"Give the timeframe of the file, one of: {', '.join(TF_MS)}.")
    e = _store(ws, data_key(symbol, tf, market), cols, {"symbol": slug(symbol).upper(), "timeframe": tf, "market": slug(market),
                                                        "source": "csv", "file": p})
    out = describe(e)
    if guess and guess != tf:
        out["warning"] = f"The bars in the file are about {guess} apart, not {tf}."
    return out


def describe(e: dict) -> dict:
    step = TF_MS.get(e["timeframe"], DAY_MS)
    s = e.get("sealed_from")
    dev = e["dev_rows"] if "dev_rows" in e else e["rows"] if s is None else int(max(0, min(e["rows"], (s - e["from"]) // step)))
    return {"symbol": e["symbol"], "timeframe": e["timeframe"], "market": e["market"], "source": e.get("source"),
            "bars": e["rows"], "from": iso(e["from"]), "to": iso(e["to"]), "order_flow": bool(e.get("has_flow")),
            **({"extra_columns": e["extra"]} if e.get("extra") else {}),
            "sealed_from": iso(s), "development_bars": dev,
            "seal": "nothing is sealed" if s is None else
            f"sealed by calendar from {iso(s)} (the workspace seal date): this dataset ended on {iso(e['to'])[:10]}, more than "
            f"{STALE_DAYS} days before the newest data here, so its own last year is not held back" if e.get("sealed_by") == "calendar" else
            f"bars from {iso(s)} onward are sealed: no tool but seal_read sees them"}


def find_dataset(ws: Workspace, symbol: str, tf: str, market: str | None = None) -> dict:
    idx = _index(ws)
    sym = slug(symbol).upper() if symbol else ""
    if not sym or not tf:
        raise ToolError("Give symbol and timeframe, for example symbol BTCUSDT and timeframe 4h.")
    cands = [e for e in idx.values() if e["symbol"] == sym and e["timeframe"] == tf and (market is None or e["market"] == market)]
    if not cands:
        have = ", ".join(sorted(f"{e['symbol']} {e['timeframe']}" + ("" if e["market"] == "spot" else f" ({e['market']})")
                                for e in idx.values())) or "none yet"
        raise ToolError(f"No data for {sym} {tf}{' ' + market if market else ''} in this workspace. Call data_fetch with "
                        f"symbol {sym} and timeframe {tf} first (or data_import_csv). Datasets here: {have}.")
    return sorted(cands, key=lambda e: (e["market"] != "spot", e["market"]))[0]


def load_bars(ws: Workspace, e: dict, start=None, end=None, sealed: bool = False):
    """The development bars of a dataset (or all of them with sealed=True) and a note on what was clipped."""
    z = np.load(ws.path("data", f"{e['key']}.npz"))
    t = z["t"]
    s = e.get("sealed_from")
    hi = len(t) if (sealed or s is None) else int(np.searchsorted(t, s, "left"))
    lo = 0
    if start not in (None, ""):
        lo = int(np.searchsorted(t, _to_ms(start, "start"), "left"))
    if end not in (None, "", "latest"):
        hi = min(hi, int(np.searchsorted(t, _to_ms(end, "end"), "right")))
    has = set(z.files)
    bars = pg.make_bars(t[lo:hi], z["o"][lo:hi], z["h"][lo:hi], z["l"][lo:hi], z["c"][lo:hi], z["v"][lo:hi] if "v" in has else None,
                        z["bv"][lo:hi] if "bv" in has else None, z["n"][lo:hi] if "n" in has else None)
    for k in sorted(has):
        if k.startswith("x_"):                           # imported or fetched extras: bars["funding"], bars["oi"], ...
            bars[k[2:]] = z[k][lo:hi]
    hidden = 0 if s is None else int(len(t) - np.searchsorted(t, s, "left"))
    note = ("Nothing is sealed in this dataset." if s is None else
            f"Sealed by calendar: {e['symbol']} ended on {iso(e['to'])[:10]}, more than {STALE_DAYS} days before the newest data in the "
            f"workspace, so the workspace seal date ({iso(s)[:10]}) applies and {hidden:,} of its bars are held back."
            if e.get("sealed_by") == "calendar" and not sealed else
            f"Sealed: the {hidden:,} bars from {iso(s)} onward were clipped off and not used." if not sealed else
            f"SEALED DATA INCLUDED: bars from {iso(s)} onward ({hidden:,}) are in this result.")
    if len(bars) < pg.WARMUP + 50 and not sealed:
        raise ToolError(f"Only {len(bars)} development bars of {e['symbol']} {e['timeframe']} are available"
                        f"{'' if s is None else ' before the sealed period'} in those dates; the harness needs "
                        f"{pg.WARMUP + 50}. Fetch an earlier start with data_fetch, or widen start/end.")
    return bars, note


def declared_markets(code: str, indicator: bool = False) -> list[str]:
    """The other datasets a file asks for: `markets = [...]` on the strategy class, MARKETS = [...] in an indicator file."""
    try:
        m = pg.load_indicator(code).__globals__.get("MARKETS") if indicator else getattr(pg.load_strategy(code), "markets", None)
    except BaseException:  # noqa: BLE001 - the caller reports load errors with their line
        return []
    if m is None:
        return []
    if isinstance(m, str) or not isinstance(m, (list, tuple)) or not all(isinstance(x, str) for x in m) or len(m) > MAX_MARKETS:
        raise ToolError('markets must be a list of up to 40 dataset names, such as ["BTCUSDT"] or ["BTCUSDT:4h:perp"].')
    return list(m)


def join_markets(ws: Workspace, bars: pd.DataFrame, data: dict, wanted: list[str], sealed: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Join other datasets to the bars, causally: each row gets the other market's last bar that had CLOSED by this
    bar's close. Returns (the widened frame, notes); the frame is built with one concat.

    ONE naming rule: SYMBOL_field for a dataset of the bars' own timeframe, SYMBOL_<timeframe>_field for another
    timeframe, whatever the market; a second dataset of the same symbol and timeframe (the perp beside the spot) is
    SYMBOL_<market>_field. Fields: open, high, low, close, volume, buy_volume, trades and any extra columns. The name the
    older rule gave (SYMBOL_<market>_field whenever a market was spelled out) is kept as an alias. The traded market
    itself may be listed: its columns are the bar's own values, so one file can run on every member of its universe."""
    notes, cols, taken = [], {}, {}
    step = TF_MS.get(data["timeframe"], DAY_MS)
    close_t = bars.index.as_unit("ns").asi8 // 1_000_000 + step
    names = {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "bv": "buy_volume", "n": "trades"}
    for spec in wanted:
        parts = spec.split(":")
        sym, tf, mk = parts[0], (parts[1] if len(parts) > 1 and parts[1] else data["timeframe"]), (parts[2] if len(parts) > 2 else None)
        try:
            e = find_dataset(ws, sym, tf, mk) if mk else next(
                (x for x in [_index(ws).get(data_key(sym, tf, data["market"]))] if x), None) or find_dataset(ws, sym, tf)
        except ToolError as ex:
            raise ToolError(f"The file declares market '{spec}', which is not in the workspace. {ex}") from ex
        base = slug(e["symbol"]).upper()
        pre = base + ("" if e["timeframe"] == data["timeframe"] else f"_{e['timeframe']}")
        if taken.get(pre, e["key"]) != e["key"]:
            pre += f"_{e['market']}"
        if pre in taken:
            continue
        taken[pre] = e["key"]
        old = base + ("" if len(parts) < 3 else f"_{e['market']}") + ("" if tf == data["timeframe"] else f"_{tf}")
        made = {}
        if e["key"] == data["key"]:                       # a universe file run on one of its own members
            for col in bars.columns:
                if col in names.values() or col not in _OWN_SKIP:
                    made[col] = bars[col].to_numpy(float)
            notes.append(f"{e['symbol']} is the traded market itself: {pre}_open/high/low/close/volume are this bar's own values.")
        else:
            z = np.load(ws.path("data", f"{e['key']}.npz"))
            ot = z["t"] + TF_MS.get(e["timeframe"], DAY_MS)
            j = np.searchsorted(ot, close_t, "right") - 1     # the last other bar closed at or before this bar's close
            for k in z.files:
                col = names.get(k) or (k[2:] if k.startswith("x_") else None)
                if col:
                    made[col] = np.where(j >= 0, z[k].astype(float)[np.clip(j, 0, None)], np.nan)
            stale = int((close_t - ot[np.clip(j, 0, None)] > 3 * step).sum()) if len(ot) else len(bars)
            notes.append(f"Joined {e['symbol']} {e['timeframe']} ({e['market']}) as {pre}_open/high/low/close/volume: each row holds "
                         f"its last bar closed by this bar's close" + (f"; {stale:,} rows are more than 3 bars stale or empty." if stale else "."))
        for col, v in made.items():
            for name in dict.fromkeys((f"{pre}_{col}", f"{old}_{col}")):
                if name not in bars.columns:
                    cols[name] = v
    if cols:
        attrs = dict(bars.attrs)
        bars = pd.concat([bars, pd.DataFrame(cols, index=bars.index)], axis=1)
        bars.attrs.update(attrs)
    return bars, notes


_OWN_SKIP = ("delta", "sell_volume")


# --------------------------------------------------------------------------- #
# strategies, costs and the frame of one test
# --------------------------------------------------------------------------- #
def read_code(ws: Workspace, name: str, kind: str = "strategies") -> str:
    p = ws.path(kind, f"{slug(name)}.py")
    if not p.exists():
        have = sorted(x.stem for x in ws.path(kind).glob("*.py"))
        raise ToolError(f"There is no {kind[:-1] if kind != 'strategies' else 'strategy'} named '{name}'. "
                        + (f"Saved: {', '.join(have)}." if have else "Save one with strategy_save first."))
    return p.read_text()


def parse_cost(ws: Workspace, c) -> tuple[CostModel, str]:
    if c in (None, "", {}):
        c = ws.config()["cost"]
    if isinstance(c, str):
        if c not in COSTS:
            raise ToolError(f"Unknown cost preset '{c}'. Presets: {', '.join(COSTS)}; or give "
                            '{"round_trip_bps": 12, "per_day_bps": 3}.')
        rt, day, _ = COSTS[c]
        name, roll, signed = c, None, False
    elif isinstance(c, dict):
        if c.get("name") in COSTS and "round_trip_bps" not in c and c.get("rollover_hour") in (None, "") and c.get("funding") != "signed":
            return parse_cost(ws, c["name"])
        odd = [k for k in c if k not in ("name", "round_trip_bps", "per_day_bps", "rollover_hour", "funding")]
        if odd:
            raise ToolError(f"cost has no field '{odd[0]}'. Fields: round_trip_bps, per_day_bps, rollover_hour, funding (and name).")
        if c.get("funding") not in (None, "", "flat", "signed"):
            raise ToolError("cost funding is 'flat' (the per-day charge, to both sides: the default) or 'signed' (the bars' own "
                            "funding column: longs pay a positive rate and shorts receive it).")
        if c.get("name") in COSTS and "round_trip_bps" not in c:
            c = {"round_trip_bps": COSTS[c["name"]][0], "per_day_bps": COSTS[c["name"]][1], **c}
        try:
            rt, day = float(c.get("round_trip_bps")), float(c.get("per_day_bps", 0) or 0)
            roll = None if c.get("rollover_hour") in (None, "") else int(float(c["rollover_hour"]))
        except (TypeError, ValueError) as e:
            raise ToolError('A custom cost needs numbers: {"round_trip_bps": 12, "per_day_bps": 3}.') from e
        if roll is not None and not 0 <= roll <= 23:
            raise ToolError("rollover_hour is an hour of the day in UTC, 0 to 23.")
        name = str(c.get("name") or "custom")
        signed = c.get("funding") == "signed"
    else:
        raise ToolError('cost is a preset name (perp, spot, cfd, stock, fx) or {"round_trip_bps": 12, "per_day_bps": 3}.')
    if not (math.isfinite(rt) and math.isfinite(day)) or rt < 0.5 or day < 0:
        raise ToolError("Costs must be realistic: the round trip cannot be under 0.5 bps and financing cannot be negative.")
    how = "" if day == 0 else " pro rata" if roll is None else f" charged as a whole day at {roll:02d}:00 UTC"
    if signed:
        return (CostModel(rt / 1e4, day / 1e4, roll, True),
                f"{name}: {rt:g} bps round trip, signed funding from the data in place of the per-day charge (shorts receive a positive rate)")
    return CostModel(rt / 1e4, day / 1e4, roll), f"{name}: {rt:g} bps round trip, {day:g} bps a day{how}"


@dataclass
class Frame:
    name: str
    code: str
    params: dict
    cost: CostModel
    cost_name: str
    symbol: str
    tf: str
    market: str
    bars: pd.DataFrame
    data: dict
    seal: str
    start: str | None = None
    end: str | None = None
    run: dict | None = field(default=None, repr=False)
    fid: str = ""
    notes: list = field(default_factory=list)

    def fingerprint(self, params: dict | None = None, code: bool = True) -> str:
        p = self.params if params is None else params
        if not hasattr(self, "_defaults"):               # the same configuration however it was spelled: defaults filled
            try:                                         # in, and 20 the same as 20.0
                from .. import playground as pg
                self._defaults = pg.strategy_params(pg.load_strategy(self.code))
            except Exception:  # noqa: BLE001
                self._defaults = {}
        p = {k: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v for k, v in {**self._defaults, **p}.items()}
        return sha("|".join([sha(self.code.strip()) if code else "", self.symbol, self.tf, self.market, json.dumps(p, sort_keys=True, default=str)]))


def frame(ws: Workspace, a: dict, sealed: bool = False) -> Frame:
    """Resolve what a call is about: a saved run (run_id), or a strategy on a market, with explicit arguments winning."""
    run = ws.load_run(a["run_id"]) if a.get("run_id") else None
    if run is None and not a.get("strategy"):
        last = ws.recent_runs(1)
        if not last:
            raise ToolError("Say what to test: give strategy, symbol and timeframe (or a run_id from an earlier backtest).")
        run = ws.load_run(last[0]["id"])
    m = (run or {}).get("market", {})
    name = slug(a.get("strategy") or run["strategy"])
    code = read_code(ws, name) if (a.get("strategy") or run is None) else run["code"]
    symbol, tf = a.get("symbol") or m.get("symbol"), a.get("timeframe") or m.get("timeframe")
    data = find_dataset(ws, symbol, tf, a.get("market") or (m.get("market") if not a.get("symbol") else None))
    start, end = a.get("start", m.get("start") if run else None), a.get("end", m.get("end") if run else None)
    bars, note = load_bars(ws, data, start, end, sealed)
    params = a.get("params") if a.get("params") is not None else (run or {}).get("given_params", {})
    if not isinstance(params, dict):
        raise ToolError('params must be an object of parameter names and values, such as {"n": 30}.')
    cost, cname = parse_cost(ws, a.get("cost") if a.get("cost") not in (None, "") else (run or {}).get("cost_spec"))
    bars, notes = join_markets(ws, bars, data, declared_markets(code), sealed)
    if len(notes) > 4:
        notes = [f"Joined {len(notes)} other markets causally (each row holds the other market's last bar closed by this bar's close)."]
    bars.attrs.update(symbol=data["symbol"], timeframe=data["timeframe"], market=data["market"])
    if not (a.get("market") or m.get("market")) and data["market"] not in ("spot", "csv"):
        notes.append(f"No market was given: {data['symbol']} {tf} resolved to the {data['market']} dataset. Pass market to choose.")
    if cost.signed_funding and "funding" not in bars.columns:
        raise ToolError(f"Signed funding needs a funding column, and {data['symbol']} {tf} ({data['market']}) has none. Call data_fetch "
                        "with market perp and funding true, or import a CSV with extra_columns [\"funding\"].")
    base, _ = parse_cost(ws, None)
    if cost.spread_rt < base.spread_rt - 1e-12 or cost.swap_day < base.swap_day - 1e-12:
        notes.append(f"COST BELOW THE WORKSPACE DEFAULT: this run uses {cname}; the workspace default is "
                     f"{base.spread_rt * 1e4:g} bps round trip and {base.swap_day * 1e4:g} bps a day. Results are not comparable with "
                     "runs at the default, and cheaper costs must be what the venue really charges.")
    kind = cname.split(":")[0]
    if data.get("source") == "binance" and kind in ("perp", "spot") and kind != data["market"]:
        notes.append(f"Bars are Binance {data['market']} but costs are the {kind} preset. The two prices differ by the basis and "
                     f"{'spot pays no funding' if kind == 'perp' else 'perps pay funding'}: fetch market {kind} bars to test what "
                     "would be traded, or set the cost to match the bars.")
    if re.search(r"(BTC|ETH|BNB)$", data["symbol"]) and not re.match(r"^(BTC|ETH|BNB)(USD|USDT|USDC)", data["symbol"]) \
            and len(data["symbol"]) > 6:
        notes.append(f"{data['symbol']} is a cross. Traded as two USD legs (long one coin, short the other) it pays two round "
                     "trips and two financing charges: double the cost for an honest figure.")
    fid = ws.family("strategy", name, code)
    return Frame(name, code, dict(params), cost, cname, data["symbol"], tf, data["market"], bars, data, note, start, end, run,
                 fid, notes)


def count(ws: Workspace, f: Frame, pairs: list) -> dict:
    """Count configurations the researcher chose: (params or None for the frame's own, sharpe). Returns the family's counts."""
    return ws.count(f.fid, [(f.fingerprint(p), s, f.symbol) for p, s in pairs])[1]


def tried(ws: Workspace, f: Frame) -> dict:
    return ws.trial_counts(f.fid)


def explain(e: BaseException, code: str | None = None, name: str = "the strategy") -> str:
    """An exception from strategy code as one sentence with the line that raised it."""
    if isinstance(e, ToolError):
        return str(e)
    src = (code or "").splitlines()

    def at(n):
        return f" at line {n} of {name}" + (f": `{src[n - 1].strip()}`" if n and 0 < n <= len(src) else "")
    if isinstance(e, pg.StrategyError):
        return f"{e} Fix {name} with strategy_save and repeat the call."
    if isinstance(e, SyntaxError) and (e.filename or "") == "strategy.py":
        return f"SyntaxError: {e.msg}{at(e.lineno or 0)}. Fix the code with strategy_save and repeat the call."
    line = None
    for f in traceback.extract_tb(e.__traceback__):
        if f.filename == "strategy.py":
            line = f.lineno
    if line is not None:
        return f"{type(e).__name__}: {e}{at(line)}. Fix the code with strategy_save and repeat the call."
    where = traceback.extract_tb(e.__traceback__)[-1:] or [None]
    loc = f" ({os.path.basename(where[0].filename)}:{where[0].lineno})" if where[0] else ""
    return (f"{type(e).__name__}: {e}{loc}. This did not come from a line of the strategy; check the arguments, "
            "and if it persists report it as a harness bug.")


# --------------------------------------------------------------------------- #
# statistics the way the tools report them
# --------------------------------------------------------------------------- #
def daily_r(bt_or_run: dict) -> np.ndarray:
    eq = np.asarray(bt_or_run["equity"]["r"], float)
    return np.diff(eq, prepend=0.0)


def dd_of(cum: np.ndarray) -> float:
    c = np.concatenate([[0.0], np.asarray(cum, float)])
    return float((np.maximum.accumulate(c) - c).max()) if len(c) else 0.0


def account_view(daily: np.ndarray, risk_pct: float, ppy: float) -> dict:
    """What the R stream does to an account that risks risk_pct of its balance on each trade, compounding daily."""
    x = np.asarray(daily, float) * risk_pct / 100.0
    eq = np.cumprod(1.0 + np.clip(x, -0.99, None))
    yrs = max(len(x) / ppy, 1e-9)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))
    return {"risk_pct_per_trade": risk_pct, "annual_return_pct": float((eq[-1] ** (1 / yrs) - 1) * 100) if len(eq) and eq[-1] > 0 else -100.0,
            "max_drawdown_pct": float((1 - np.concatenate([[1.0], eq]) / peak).max() * 100) if len(eq) else 0.0}


def ppy_of(t_seconds) -> float:
    t = np.asarray(t_seconds, float)
    if len(t) < 30:
        return 365.0
    span = (t[-1] - t[0]) / 86_400
    return 365.0 if span <= 0 or len(t) / span > 0.85 else 252.0


def brief_stats(bt: dict, risk_pct: float) -> dict:
    s, d = bt["stats"], daily_r(bt)
    side = lambda x: {"trades": x["n"], "expectancy_r": x["ev"], "profit_factor": x["pf"], "total_r": x["total"]}  # noqa: E731
    return {
        "trades": s["n"], "years": s["years"], "trades_per_year": s["per_year"], "win_rate": s["win_rate"],
        "expectancy_r": s["ev_r"], "expectancy_r_before_costs": s["gross_ev_r"], "profit_factor": s["pf"],
        "avg_win_r": s["avg_win"], "avg_loss_r": s["avg_loss"], "sharpe": s["sharpe"],
        "annual_return_r": s["ann_r"], "total_r": s["total_r"],
        "max_drawdown_r": dd_of(np.cumsum(d)), "max_drawdown_r_every_bar": s["max_dd_r"],
        "max_drawdown_r_closed_trades_only": s["booked_dd_r"],
        "exposure": s["exposure"], "avg_bars_held": s["avg_bars"],
        "long": side(s["long"]), "short": side(s["short"]),
        "buy_and_hold": {"return_pct": s["hold_return"] * 100, "sharpe": s["hold_sharpe"], "max_drawdown_pct": s["hold_dd"] * 100},
        "account": account_view(d, risk_pct, ppy_of(bt["equity"]["t"])),
        **_sizes(bt["trades"]),
    }


def _sizes(trades: list) -> dict:
    z = np.array([t.get("size", 1.0) for t in trades], float)
    free = sum(1 for t in trades if t.get("no_stop"))
    out = {}
    if len(z) and (z != 1.0).any():
        out["position_size"] = {"min": float(z.min()), "mean": float(z.mean()), "max": float(z.max()),
                                "note": "R is per full unit of risk: a half-size trade that loses its stop books -0.5 R"}
    if free:
        out["trades_without_a_price_stop"] = free
    return out


def hypothesis_flag(ws: Workspace, name: str, kind: str = "strategy", book: str | None = None) -> dict:
    return ws.hypothesis_status(name, kind, book)


def behaviour(f: Frame, trades: list) -> str:
    """What a configuration did: the market, the parameters and the trade list, whatever the code that produced them."""
    rows = [(int(t["et"]), int(t["xt"]), int(t["dir"]), round(float(t["r"]), 6)) for t in trades]
    return sha(json.dumps([f.fingerprint(code=False), rows], default=str))


def seal_line(ws: Workspace, note: str, strategy: str | None = None) -> str:
    reads = ws.seal_reads()
    if not reads:
        return note
    mine = sum(1 for r in reads if strategy and strategy in (r.get("strategies") or []))
    return (f"{note} Sealed data has been read {len(reads)} time{'s' if len(reads) != 1 else ''} in this workspace"
            + (f", {mine} of them for {strategy}: later results for it are no longer blind to the sealed period." if mine else "."))


# --------------------------------------------------------------------------- #
# one backtest, stored
# --------------------------------------------------------------------------- #
def backtest_sim(f: Frame) -> tuple[dict, dict]:
    """pg.backtest without the chart overlays, returning the raw simulation too (its bar-by-bar equity feeds the books)."""
    if len(f.bars) < pg.WARMUP + 50:
        raise pg.StrategyError(f"Only {len(f.bars)} bars. The harness needs at least {pg.WARMUP + 50}.")
    cls = pg.load_strategy(f.code)
    sim = pg.simulate(f.bars, pg.build(cls, f.params), f.cost)
    t = f.bars.index.as_unit("ns").asi8 // 1_000_000_000
    s = pg.summarize(sim, f.bars)
    daily, _ = pg._daily(sim, f.bars)
    return pg._clean({
        "name": cls.__name__, "params": {**pg.strategy_params(cls), **f.params}, "stats": s,
        "years": pg._by_year(sim["trades"], f.bars), "notes": pg._notes(s) + pg._fill_notes(s, sim["trades"]),
        "trades": [{**x, "et": int(t[x["ei"]]), "xt": int(t[x["xi"]])} for x in sim["trades"]],
        "equity": {"t": (daily.index.as_unit("ns").asi8 // 1_000_000_000).tolist(), "r": daily.cumsum().round(4).tolist()},
    }), sim


def run_backtest(ws: Workspace, f: Frame, note: str = "", audit: bool = True, kind: str = "backtest", extra: dict | None = None,
                 journal: bool = True, count: bool = True, book: str | None = None) -> dict:
    bt, sim = backtest_sim(f)
    au = None
    if audit:
        key = f"{f.fingerprint()}|{f.data['hash']}|{len(f.bars)}"
        cache = ws.read_json("runs/_audits.json", {}) or {}
        au = cache.get(key)
        if au is None:
            au = pg.audit(f.code, f.bars, f.params, f.cost)
            with ws.lock():
                cache = ws.read_json("runs/_audits.json", {}) or {}
                cache[key] = {k: au[k] for k in ("id", "title", "status", "summary", "data")}
                ws.write_json("runs/_audits.json", cache)
    beh = behaviour(f, bt["trades"])
    new, counts = ws.count(f.fid, [(f.fingerprint(), bt["stats"]["sharpe"], f.symbol, beh)]) if count else (0, ws.trial_counts(f.fid))
    total = counts["used_for_deflation"]
    bt["notes"] = list(bt["notes"]) + f.notes
    t = f.bars.index.as_unit("ns").asi8 // 1_000_000
    rid = ws.new_id()
    run = {
        "id": rid, "kind": kind, "at": now_ms(), "strategy": f.name, "class": bt["name"], "code": f.code,
        "code_sha": sha(f.code.strip()), "note": note, "given_params": f.params, "params": bt["params"],
        "cost": {"spread_rt": f.cost.spread_rt, "swap_day": f.cost.swap_day, "rollover_hour": f.cost.rollover_hour},
        "cost_name": f.cost_name, "family": f.fid,
        "cost_spec": {"name": f.cost_name.split(":")[0], "round_trip_bps": f.cost.spread_rt * 1e4, "per_day_bps": f.cost.swap_day * 1e4,
                      **({"rollover_hour": f.cost.rollover_hour} if f.cost.rollover_hour is not None else {}),
                      **({"funding": "signed"} if f.cost.signed_funding else {})},
        "market": {"symbol": f.symbol, "timeframe": f.tf, "market": f.market, "source": f.data.get("source"), "key": f.data["key"],
                   "from": int(t[0]), "to": int(t[-1]), "bars": len(f.bars), "sealed_from": f.data.get("sealed_from"),
                   "hash": f.data["hash"], "start": f.start, "end": f.end},
        "fingerprint": f.fingerprint(), "stats": bt["stats"], "years": bt["years"], "notes": bt["notes"],
        "trades": bt["trades"], "equity": bt["equity"], "audit": au, "trials": total,
        "hypothesis": hypothesis_flag(ws, f.name, book=book), "behaviour": beh, **(extra or {}),
    }
    ws.save_run(run)
    if journal:
        s = bt["stats"]
        ws.journal("run" if kind == "backtest" else kind, run_id=rid, strategy=f.name, symbol=f.symbol, timeframe=f.tf,
                   params=f.params, trades=s["n"], expectancy_r=round(s["ev_r"], 4), sharpe=round(s["sharpe"], 3),
                   total_r=round(s["total_r"], 2), audit=(au or {}).get("status"), new_configuration=bool(new), note=note)
    run["_new"], run["_sim"] = bool(new), sim
    return run


def run_summary(ws: Workspace, run: dict, risk_pct: float | None = None, seal_note: str = "") -> dict:
    risk = float(risk_pct or ws.config()["risk_pct"])
    m = run["market"]
    au = run.get("audit")
    return {
        "run_id": run["id"], "strategy": run["strategy"], "params": run["params"],
        "market": {"symbol": m["symbol"], "timeframe": m["timeframe"], "market": m["market"], "from": iso(m["from"]),
                   "to": iso(m["to"]), "bars": m["bars"]},
        "cost": run["cost_name"], "stats": brief_stats(run, risk),
        "by_year": [{"year": y["year"], "trades": y["n"], "expectancy_r": y["ev"], "total_r": y["total"]} for y in run["years"]],
        "causality_audit": {"status": au["status"], "summary": au["summary"]} if au else {"status": "not run"},
        "notes": run["notes"], "hypothesis": run.get("hypothesis"),
        "configurations_tried": ws.trial_counts(run.get("family")), "seal": seal_line(ws, seal_note, run["strategy"]),
    }


# --------------------------------------------------------------------------- #
# the gauntlet: the playground's ten checks in the playground's order
# --------------------------------------------------------------------------- #
GATES = [("causality", "Causality"), ("sample", "Sample size"), ("costs", "Cost stress"), ("consistency", "Walk-forward blocks"),
         ("beta", "Alpha, not beta"), ("plateau", "Parameter plateau"), ("transfer", "Transfer to other coins"),
         ("random", "Random-entry control"), ("permutation", "Permutation test"), ("deflated", "Deflated Sharpe")]


def _quiet():
    """A worker process must never write to the pipe the MCP client reads."""
    import sys
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1):
        try:
            os.dup2(devnull, fd)
        except OSError:
            pass
    sys.stdout = open(os.devnull, "w")  # noqa: SIM115


def _perm_job(a):
    code, bars, seeds, params, cost = a
    return "perm", seeds, pg.perm_batch(code, bars, seeds, params, cost)


def _rand_job(a):
    code, bars, seeds, profile, params, cost = a
    return "rand", seeds, pg.random_batch(code, bars, seeds, profile, params, cost)


PARALLEL = False      # the server turns this on. Worker processes re-import the main module, which is only safe to
#                       assume for our own entry point; a script calling the tools in-process stays serial unless it asks.


def _workers(jobs: int, bars: int) -> int:
    env = os.environ.get("EDGEKIT_MCP_WORKERS")
    if env:
        return max(1, int(env))
    if not PARALLEL or jobs * bars < 2_000_000:
        return 1
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def run_gauntlet(ws: Workspace, f: Frame, rules: dict | None = None, perms: int | None = None, peers=None,
                 fetch_peers: bool = True, note: str = "") -> dict:
    R = pg.gauntlet_rules(rules)
    rules = pg._custom(R) or None                                    # only the marks that differ, clamped
    perms = int(min(max(perms or ws.config()["permutations"], 20), 2000))
    gates = {gid: {"id": gid, "title": title, "status": "skip", "summary": "", "data": {}} for gid, title in GATES}
    run = run_backtest(ws, f, note=note or "gauntlet", audit=True, kind="gauntlet", journal=False)
    st, code, bars, P, cost = run["stats"], f.code, f.bars, f.params, f.cost
    sweep: list[dict] = []
    timing: dict[str, float] = {}

    def skip(ids, why):
        for i in ids:
            gates[i].update(status="skip", summary=why)

    def finish():
        g = [gates[i] for i, _ in GATES]
        v = pg.verdict(g, rules)
        run.update(gates=g, verdict=v, sweep_sharpes=[p["sharpe"] for p in sweep], trials=tried(ws, f)["used_for_deflation"], timing_s=timing)
        ws.save_run({k: v for k, v in run.items() if not k.startswith("_")})
        ws.journal("gauntlet", run_id=run["id"], strategy=f.name, symbol=f.symbol, timeframe=f.tf, params=f.params,
                   verdict=v["verdict"], headline=v["headline"], trades=st["n"], expectancy_r=round(st["ev_r"], 4),
                   sharpe=round(st["sharpe"], 3), failed=v["failed"], warned=v["warned"], custom_rules=v.get("custom_rules") or None)
        return run

    import time
    rest = [i for i, _ in GATES][1:]
    gates["causality"] = run["audit"]
    if run["audit"]["status"] == "fail":
        skip(rest, "Not run. Results from a strategy that sees the future mean nothing.")
        return finish()
    gates["sample"] = pg.gate_sample(st, rules)
    if st["n"] < min(10, R["min_trades_fail"]):
        skip(rest[1:], "Not run. There are too few trades to test.")
        return finish()
    t0 = time.time()
    gates["costs"] = pg.gate_costs(code, bars, P, cost, rules=rules)
    gates["consistency"] = pg.gate_consistency(code, bars, P, cost, rules=rules)
    gates["beta"] = pg.gate_beta(code, bars, P, cost, rules=rules)
    grid = pg.sweep_grid(code, P)
    sweep = [pg.sweep_point(code, bars, p, cost) for p in grid]
    # the neighbours are a diagnostic the harness chose, not ideas the researcher tried: they are not counted
    gates["plateau"] = pg.gate_plateau(st["sharpe"], sweep, rules)
    timing["cheap_gates"] = round(time.time() - t0, 2)

    t0 = time.time()
    rows, missing = [], []
    pool = sorted((e for e in _index(ws).values() if e["timeframe"] == f.tf and e["market"] == f.market and e["symbol"] != f.symbol),
                  key=lambda e: (-int(e.get("rows") or 0), e["symbol"]))
    own = [e["symbol"] for e in pool[:8]]
    want = [s.upper() for s in peers] if peers else own        # by default: the other markets already in the workspace
    chosen = (f"the {len(want)} peers named in the call" if peers else
              f"the {len(own)} {f.tf} {f.market} markets with the longest history of the {len(pool)} in the workspace (pass peers to choose)")
    joins = declared_markets(code)
    for sym in want:
        try:
            try:
                try:
                    e = find_dataset(ws, sym, f.tf, f.market)
                except ToolError:
                    e = find_dataset(ws, sym, f.tf)                # the same symbol from another venue still tests transfer
            except ToolError:
                if not (fetch_peers and peers):
                    raise ToolError("not in the workspace at this timeframe (set fetch_peers true, or data_fetch it)") from None
                data_fetch(ws, sym, f.tf, iso(f.data["from"]), None, f.market if f.market in ("spot", "perp") else "spot")
                e = find_dataset(ws, sym, f.tf)
            pb, _ = load_bars(ws, e, f.start, f.end)
            pb, _ = join_markets(ws, pb, e, joins)             # a peer gets the same joined markets and attrs as the run itself:
            pb.attrs.update(symbol=e["symbol"], timeframe=e["timeframe"], market=e["market"])   # without them a universe rule trades nothing
            row = pg.sweep_point(code, pb, P, cost)
            if row.get("error"):
                raise ToolError(f"the strategy raised on this market: {row['error']}")
            rows.append({**row, "symbol": sym})
        except Exception as ex:  # noqa: BLE001 - a missing peer is not a reason to stop the run
            missing.append(f"{sym}: {str(ex)[:160]}")
    gates["transfer"] = pg.gate_transfer(rows, rules)
    if not want:
        gates["transfer"]["summary"] = (f"No other {f.tf} market is in the workspace. data_fetch some (or pass peers) so the rule "
                                        "can be tried untouched elsewhere.")
    thin = [r["symbol"] for r in rows if r.get("n", 0) < 10]
    if want and gates["transfer"]["status"] == "skip":
        gates["transfer"]["summary"] = (f"Not judged: of the {len(want)} peer markets, {len(missing)} could not be run"
                                        + (f" ({'; '.join(missing[:3])}{' ...' if len(missing) > 3 else ''})" if missing else "")
                                        + f" and {len(thin)} made fewer than 10 trades" + (f" ({', '.join(thin[:6])})" if thin else "") + ".")
    if want:
        gates["transfer"]["summary"] += f" Peers: {chosen}."
        gates["transfer"]["data"]["peers_chosen"] = chosen
    if missing:
        gates["transfer"]["data"]["not_available"] = missing
    timing["transfer"] = round(time.time() - t0, 2)

    if st["total_r"] <= 0:
        skip(["random", "permutation", "deflated"], "Not run. It already loses money after costs.")
        return finish()

    t0 = time.time()
    profile = pg.entry_profile(run["trades"], len(bars), st["exposure"])
    twins_n, real, p_fail = 100, st["total_r"], R["perm_p_fail"]
    twins: list = []
    nulls: list[float] = []

    def lost():
        return sum(x >= real for x in nulls) + 1 >= p_fail * (perms + 1)     # a pass is out of reach: stop shuffling
    rand_jobs = [(code, bars, list(range(i, min(i + 5, twins_n))), profile, P, cost) for i in range(0, twins_n, 5)]
    perm_jobs = [(code, bars, list(range(i, min(i + 4, perms))), P, cost) for i in range(0, perms, 4)]
    w = _workers(twins_n + perms, len(bars))
    done_pool = False
    if w > 1:
        try:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(w, mp_context=mp.get_context("spawn"), initializer=_quiet) as ex:
                futs = [ex.submit(_rand_job, j) for j in rand_jobs] + [ex.submit(_perm_job, j) for j in perm_jobs]
                for fu in as_completed(futs):
                    kind, _, out = fu.result()
                    (twins if kind == "rand" else nulls).extend(out)
                    if kind == "perm" and lost():
                        for x in futs:
                            x.cancel()
            done_pool = True
        except Exception:  # noqa: BLE001 - no pool on this machine: do it in this process
            twins, nulls = [], []
    if not done_pool:
        for j in rand_jobs:
            twins.extend(_rand_job(j)[2])
        for j in perm_jobs:
            if lost():
                break
            nulls.extend(_perm_job(j)[2])
    gates["random"] = pg.gate_random(st["ev_r"], twins[:twins_n], rules)
    gates["permutation"] = pg.gate_permutation(real, nulls, rules)
    if len(nulls) < perms:
        gates["permutation"]["data"]["stopped_early"] = f"after {len(nulls)} of {perms} shuffles: a pass was out of reach"
    timing["random_and_permutation"] = round(time.time() - t0, 2)
    timing["workers"] = w if done_pool else 1
    trials = tried(ws, f)
    gates["deflated"] = pg.gate_deflated(daily_r(run).tolist(), trials["used_for_deflation"], None, rules)
    gates["deflated"]["summary"] = gates["deflated"]["summary"].replace(
        "tried on this market", f"counted ({trials['this_idea_family']} of this idea, {trials['other_idea_families']} other ideas)")
    return finish()


def gate_brief(g: dict, detail: bool = False) -> dict:
    out = {"gate": g["id"], "status": g["status"], "summary": g["summary"]}
    d = g.get("data") or {}
    if detail:
        out["data"] = {k: v for k, v in d.items() if k != "null"}
    else:
        keep = {k: v for k, v in d.items() if isinstance(v, (int, float, str, bool)) or v is None}
        if g["id"] == "costs":
            keep["rows"] = d.get("rows")
        if g["id"] == "transfer":
            keep["peers_chosen"] = d.get("peers_chosen")
            keep["rows"] = [{"symbol": r.get("symbol"), "trades": r.get("n"), "expectancy_r": r.get("ev"), "sharpe": r.get("sharpe"),
                             "total_r": r.get("total")} for r in d.get("rows", [])]
            if d.get("not_available"):
                keep["not_available"] = d["not_available"]
        if g["id"] == "causality" and d.get("problems"):
            keep["problems"] = d["problems"]
        if keep:
            out["data"] = keep
    return out


def anatomy_more(bars: pd.DataFrame) -> dict:
    """What the engine's anatomy leaves out: when the market moves, how fat its tails are, what flow says, and whether
    its trendiness is stable across the history."""
    c = bars["close"].to_numpy(float)
    r = pd.Series(np.diff(np.log(c)), index=bars.index[1:])
    step = pg._step_seconds(bars.index)
    out: dict = {}

    def table(key, names):
        rows = []
        for k, g in r.groupby(key):
            if len(g) >= 30:
                sd = g.std()
                rows.append({"when": names(k), "bars": int(len(g)), "mean_bps": float(g.mean() * 1e4), "vol_bps": float(sd * 1e4),
                             "t": float(g.mean() / sd * math.sqrt(len(g))) if sd > 0 else 0.0})
        return rows
    if step < 86_400:
        out["by_hour_of_day_utc"] = table(r.index.hour, lambda k: f"{int(k):02d}:00")
    out["by_day_of_week"] = table(r.index.dayofweek, lambda k: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][int(k)])
    x = r.to_numpy()
    sd = x.std()
    if sd > 0:
        z = (x - x.mean()) / sd
        out["tails"] = {"skew": float((z ** 3).mean()), "excess_kurtosis": float((z ** 4).mean() - 3),
                        "return_pct_at_1st_and_99th_percentile": [float(q * 100) for q in np.percentile(x, [1, 99])],
                        "worst_bar_pct": float(x.min() * 100), "best_bar_pct": float(x.max() * 100),
                        "share_of_bars_beyond_3_sd": float((np.abs(z) > 3).mean()), "a_normal_market_would_have": 0.0027}
    lx = np.log(c)
    eras = []
    for part in np.array_split(np.arange(len(c)), 3):
        if len(part) > 200:
            seg = lx[part]
            v1 = np.diff(seg).var()
            eras.append({"from": str(bars.index[part[0]].date()), "to": str(bars.index[part[-1]].date()),
                         **{f"vr_{q}": float((seg[q:] - seg[:-q]).var() / (q * v1)) if v1 > 0 else None for q in (5, 20, 60)}})
    out["variance_ratio_by_era"] = eras
    if "buy_volume" in bars.columns and float(bars["volume"].sum()) > 0:
        v, bv = bars["volume"].to_numpy(float), bars["buy_volume"].to_numpy(float)
        share = np.where(v > 0, bv / np.where(v > 0, v, 1), np.nan)[1:]
        ok = np.isfinite(share)
        nxt = np.concatenate([x[1:], [np.nan]])
        ok2 = ok & np.isfinite(nxt)
        out["order_flow"] = {"taker_buy_share_mean": float(np.nanmean(share)),
                             "correlation_of_buy_share_with_the_same_bar_return": float(np.corrcoef(share[ok], x[ok])[0, 1]),
                             "correlation_of_buy_share_with_the_next_bar_return": float(np.corrcoef(share[ok2], nxt[ok2])[0, 1]),
                             "reading": "The same-bar link is mechanical (buying moves price). Only the next-bar link could be traded, "
                                        "and it is usually near zero."}
    for k in [k for k in bars.columns if k not in pg._BAR_COLUMNS][:8]:
        e = bars[k].to_numpy(float)
        out.setdefault("extra_columns", {})[k] = {"share_of_bars_with_a_value": float(np.isfinite(e).mean()),
                                                  "mean": float(np.nanmean(e)) if np.isfinite(e).any() else None}
    return pg._clean(out)


# --------------------------------------------------------------------------- #
# small studies
# --------------------------------------------------------------------------- #
def parse_values(v, lo: int, hi: int) -> list[float]:
    if isinstance(v, str):
        v = [x for x in v.replace(";", ",").replace(" ", ",").split(",") if x]
    if not isinstance(v, (list, tuple)):
        raise ToolError(f"Give {lo} to {hi} numbers, as a list such as [20, 30, 40].")
    out = []
    for x in v:
        try:
            y = float(x)
        except (TypeError, ValueError) as e:
            raise ToolError(f"'{x}' is not a number.") from e
        y = int(y) if math.isfinite(y) and float(y).is_integer() else y
        if y not in out:
            out.append(y)
    if not lo <= len(out) <= hi:
        raise ToolError(f"Give {lo} to {hi} distinct values; got {len(out)}.")
    return out


def parse_grid(g, limit: int = 24) -> tuple[list[dict], list[str]]:
    """{"n": [20, 30], "stop": [2, 3]} or "n=20,30; stop=2,3" -> every combination, with labels."""
    if isinstance(g, str):
        d = {}
        for part in g.split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                d[k.strip()] = v
        g = d
    if not isinstance(g, dict) or not g:
        raise ToolError('Give a grid such as {"n": [20, 30, 40, 55], "stop": [2, 3]}: one or two parameters.')
    if len(g) > 3:
        raise ToolError("A grid takes at most three parameters.")
    names = list(g)
    vals = [parse_values(g[k], 2, 12) for k in names]
    combos: list[dict] = [{}]
    for k, vs in zip(names, vals, strict=True):
        combos = [{**c, k: v} for c in combos for v in vs]
    if len(combos) > limit:
        raise ToolError(f"That grid has {len(combos)} combinations; the limit is {limit}. Use fewer values.")
    if len(combos) < 3:
        raise ToolError("A grid needs at least 3 combinations.")
    return combos, [", ".join(f"{k}={v:g}" for k, v in c.items()) for c in combos]


def check_params(f: Frame, names) -> dict:
    base = pg.strategy_params(pg.load_strategy(f.code))
    for n in names:
        if n not in base:
            raise ToolError(f"The strategy has no parameter '{n}'. Its parameters: {', '.join(base) or 'none'}.")
    return base


def trade_digest(run: dict, filt: str = "all", sort: str = "time", limit: int = 12) -> dict:
    tr = run["trades"]
    if not tr:
        raise ToolError("That run has no trades to inspect.")
    r = np.array([t["r"] for t in tr], float)
    held = np.array([t["xi"] - t["ei"] for t in tr], int)
    streak = best = 0
    for x in r:
        streak = streak + 1 if x <= 0 else 0
        best = max(best, streak)

    def group(key):
        out: dict = {}
        for t in tr:
            out.setdefault(key(t), []).append(t["r"])
        return [{"group": k, "trades": len(v), "expectancy_r": float(np.mean(v)), "total_r": float(np.sum(v)),
                 "win_rate": float(np.mean(np.array(v) > 0))} for k, v in out.items()]
    top = np.sort(r)[::-1][: max(1, len(r) // 10)]
    pick = {"all": lambda t: True, "wins": lambda t: t["r"] > 0, "losses": lambda t: t["r"] <= 0,
            "long": lambda t: t["dir"] > 0, "short": lambda t: t["dir"] < 0}.get(filt)
    if pick is None:
        raise ToolError("filter is one of: all, wins, losses, long, short.")
    rows = [(i, t) for i, t in enumerate(tr) if pick(t)]
    order = {"time": lambda x: x[1]["et"], "best": lambda x: -x[1]["r"], "worst": lambda x: x[1]["r"],
             "longest": lambda x: -(x[1]["xi"] - x[1]["ei"])}.get(sort)
    if order is None:
        raise ToolError("sort is one of: time, best, worst, longest.")
    rows.sort(key=order)
    rows = rows[-limit:] if sort == "time" else rows[:limit]
    stamp = lambda s: pd.Timestamp(int(s), unit="s").strftime("%Y-%m-%d %H:%M")  # noqa: E731
    return {
        "run_id": run["id"], "trades": len(tr), "by_exit": group(lambda t: t["reason"]),
        "by_side": group(lambda t: "long" if t["dir"] > 0 else "short"),
        "bars_held": {"median": float(np.median(held)), "winners_median": float(np.median(held[r > 0])) if (r > 0).any() else None,
                      "losers_median": float(np.median(held[r <= 0])) if (r <= 0).any() else None, "longest": int(held.max())},
        **_sizes(tr), "longest_losing_streak": int(best), "best_trade_r": float(r.max()), "worst_trade_r": float(r.min()),
        "share_of_profit_from_best_tenth": float(top.sum() / r.sum()) if r.sum() > 0 else None,
        "total_r_without_best_tenth": float(r.sum() - top.sum()),
        "listed": [{"n": i + 1, "side": "long" if t["dir"] > 0 else "short", "entered": stamp(t["et"]), "exited": stamp(t["xt"]),
                    "entry": t["entry"], "exit": t["exit"], "r": t["r"], "bars": t["xi"] - t["ei"], "exit_reason": t["reason"],
                    "size": t.get("size", 1.0), **({"no_price_stop": True} if t.get("no_stop") else {})}
                   for i, t in rows],
        "listing": f"{len(rows)} of {sum(1 for t in tr if pick(t))} {filt} trades, sorted by {sort}",
    }


def walk_forward(ws: Workspace, f: Frame, name: str, values: list, folds: int = 4) -> dict:
    check_params(f, [name])
    folds = int(min(6, max(3, folds or 4)))
    n, warm = len(f.bars), pg.WARMUP
    first = int(n * 0.4)
    step = (n - first) // folds
    if step < 150:
        raise ToolError("There is not enough history to walk forward. Use fewer folds or fetch an earlier start.")

    def go(a, b, v=None):
        return pg.sweep_point(f.code, f.bars.iloc[a:b], {**f.params, **({} if v is None else {name: v})}, f.cost)
    rows, last = [], []
    tuned = tuned_n = fixed = fixed_n = in_ev = used = 0
    day = lambda i: str(f.bars.index[i].date())  # noqa: E731
    for k in range(folds):
        cut = first + k * step
        end = n if k == folds - 1 else cut + step
        tr = [(v, go(0, cut, v)) for v in values]
        if all(x.get("error") for _, x in tr):
            raise ToolError(f"Every value failed in training: {tr[0][1]['error']}")
        last = tr
        ok = [(v, x) for v, x in tr if not x.get("error") and x["n"] >= 10]
        if not ok:
            rows.append({"fold": k + 1, "trained_until": day(cut), "note": "No value made 10 trades in training."})
            continue
        bv, bx = max(ok, key=lambda q: q[1]["sharpe"])
        oos, base = go(cut - warm, end, bv), go(cut - warm, end)
        tuned, tuned_n, fixed, fixed_n = tuned + oos["total"], tuned_n + oos["n"], fixed + base["total"], fixed_n + base["n"]
        in_ev, used = in_ev + bx["ev"], used + 1
        rows.append({"fold": k + 1, "trained_until": day(cut), "tested_until": day(end - 1), "chosen_value": bv,
                     "in_sample": {"trades": bx["n"], "expectancy_r": bx["ev"], "sharpe": bx["sharpe"]},
                     "out_of_sample": {"trades": oos["n"], "expectancy_r": oos["ev"], "total_r": oos["total"]},
                     "default_value_same_window": {"trades": base["n"], "expectancy_r": base["ev"], "total_r": base["total"]}})
    count(ws, f, [({**f.params, name: v}, x["sharpe"]) for v, x in last])
    oos_ev, is_ev = (tuned / tuned_n if tuned_n else 0.0), (in_ev / used if used else 0.0)
    return {"parameter": name, "values": values, "folds": rows,
            "out_of_sample_total": {"retuned_each_fold": {"trades": tuned_n, "total_r": tuned, "expectancy_r": oos_ev},
                                    "default_value_never_retuned": {"trades": fixed_n, "total_r": fixed,
                                                                    "expectancy_r": fixed / fixed_n if fixed_n else 0.0}},
            "share_of_in_sample_expectancy_kept_out_of_sample": oos_ev / is_ev if is_ev > 0 else None,
            "reading": "Each fold picks the value with the best Sharpe on everything before it, then trades the next stretch it "
                       "has never seen. If retuning does not beat the untouched default out of sample, the parameter does not "
                       "need tuning: keep the default. A position open at a fold boundary is not carried over."}
