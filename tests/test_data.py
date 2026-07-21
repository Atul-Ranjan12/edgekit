"""Data-layer tests: resample correctness, DST-aware sessions, sealed holdout,
gap detection, and cache memoization. No test touches the network.
"""
import json

import numpy as np
import pandas as pd
import pytest

from edgekit import data


def _m1(n, start="2020-01-06 00:00", seed=0):
    """Synthetic 1-minute OHLCV bars, UTC-naive."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="1min")
    close = 100 + np.cumsum(rng.normal(0, 0.1, n))
    high = close + np.abs(rng.normal(0, 0.05, n))
    low = close - np.abs(rng.normal(0, 0.05, n))
    open_ = close + rng.normal(0, 0.02, n)
    vol = rng.integers(1, 100, n).astype(float)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "tick_volume": vol}, index=idx)


def test_resample_m1_to_h4_aggregation():
    """H4 bar = first open / max high / min low / last close / summed volume of its
    240 constituent M1 bars."""
    df = _m1(240 * 3)  # exactly 3 H4 buckets
    h4 = data.resample_ohlcv(df, "H4")
    assert len(h4) == 3
    first = df.iloc[:240]
    assert h4["open"].iloc[0] == pytest.approx(first["open"].iloc[0])
    assert h4["high"].iloc[0] == pytest.approx(first["high"].max())
    assert h4["low"].iloc[0] == pytest.approx(first["low"].min())
    assert h4["close"].iloc[0] == pytest.approx(first["close"].iloc[-1])
    assert h4["tick_volume"].iloc[0] == pytest.approx(first["tick_volume"].sum())
    # left-labelled: first bucket stamped at the series start
    assert h4.index[0] == df.index[0]


def test_rth_mask_ny_inclusion_exclusion():
    """09:30 NY is included, 16:00 NY is excluded (left-inclusive/right-exclusive),
    and pre-open/after-close bars are out. Uses a winter date (EST = UTC-5)."""
    # 14:30 UTC == 09:30 EST (the cash open); build hourly-ish probe bars in UTC.
    idx = pd.DatetimeIndex([
        "2020-01-06 13:29",  # 08:29 EST  -> out (pre-open)
        "2020-01-06 14:30",  # 09:30 EST  -> in  (open, inclusive)
        "2020-01-06 18:00",  # 13:00 EST  -> in
        "2020-01-06 21:00",  # 16:00 EST  -> out (close, exclusive)
        "2020-01-06 22:00",  # 17:00 EST  -> out (after close)
    ])
    m = data.rth_mask(idx)
    assert list(m) == [False, True, True, False, False]


def test_minute_of_day_and_to_ny():
    idx = pd.DatetimeIndex(["2020-01-06 14:30"])  # 09:30 EST
    assert data.minute_of_day(idx)[0] == 9 * 60 + 30
    assert data.to_ny(idx)[0].hour == 9


def test_chronological_split_sizes_and_order():
    """0.6/0.2/0.2 by row count, contiguous, no overlap, holdout is the last slice."""
    df = _m1(1000)
    sp = data.chronological_split(df, train=0.6, val=0.2)
    assert (len(sp.train), len(sp.val), len(sp.holdout)) == (600, 200, 200)
    # no overlap, fully partitions, preserves order
    assert sp.train.index.max() < sp.val.index.min()
    assert sp.val.index.max() < sp.holdout.index.min()
    assert sp.holdout.index[-1] == df.index[-1]
    assert len(sp.train) + len(sp.val) + len(sp.holdout) == len(df)


def test_integrity_report_detects_intraweek_gap():
    """A hole punched into a Wednesday must register as an intraweek gap (not a
    weekend gap)."""
    df = _m1(600)  # starts Monday 2020-01-06, 1-min bars
    # drop 10 contiguous bars mid-week (04:59 -> 05:10 = 11-min gap)
    df_gap = pd.concat([df.iloc[:300], df.iloc[310:]])
    rep = data.integrity_report(df_gap, bar_minutes=1)
    assert rep["intraweek_gaps"] == 1
    assert rep["weekend_gaps"] == 0
    assert rep["intraweek_gap_bars_missing"] == 10  # (11min gap / 1min) - 1
    # clean data reports no intraweek gaps
    assert data.integrity_report(df, bar_minutes=1)["intraweek_gaps"] == 0


def test_integrity_report_ignores_weekend_gap():
    """Friday->Monday jump is a normal FX weekend, not missing data."""
    fri = _m1(5, start="2020-01-10 23:55")   # Fri late (bars into Sat 00:00 naive)
    mon = _m1(5, start="2020-01-13 00:00")   # Mon
    df = pd.concat([fri, mon])
    rep = data.integrity_report(df, bar_minutes=1)
    assert rep["weekend_gaps"] >= 1
    assert rep["intraweek_gaps"] == 0


def test_stitch_dedups_and_sorts():
    a = _m1(100, start="2020-01-06 00:00")
    b = _m1(100, start="2020-01-06 01:00")  # overlaps last ~40 bars of a
    s = data.stitch([b, a])  # pass out of order to prove sort
    assert s.index.is_monotonic_increasing
    assert not s.index.has_duplicates
    assert s.index[0] == a.index[0]


def test_hashed_parquet_cache_builds_once():
    pytest.importorskip("pyarrow")
    import tempfile

    calls = {"n": 0}

    def builder():
        calls["n"] += 1
        return _m1(20)

    with tempfile.TemporaryDirectory() as d:
        key = ["sym", 5, {"a": 1}]
        first = data.hashed_parquet_cache(key, builder, d)
        second = data.hashed_parquet_cache(key, builder, d)  # should hit cache
        assert calls["n"] == 1
        pd.testing.assert_frame_equal(first, second, check_freq=False)
        # a different key forces a rebuild
        data.hashed_parquet_cache(["sym", 6, {"a": 1}], builder, d)
        assert calls["n"] == 2


def test_load_bars_missing_columns(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"time_utc": pd.date_range("2020-01-01", periods=3, freq="h"),
                  "open": [1, 2, 3]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        data.load_bars(p)


def test_load_bars_roundtrip_csv(tmp_path):
    df = _m1(50)
    p = tmp_path / "bars.csv"
    df.to_csv(p, index_label="time_utc")
    loaded = data.load_bars(p)
    assert list(loaded.columns[:5]) == ["open", "high", "low", "close", "tick_volume"]
    assert loaded.index.is_monotonic_increasing
    assert len(loaded) == 50


# --- multi-source fetch: parsers are pure + offline --------------------------

def _assert_contract(df):
    """A parsed frame must obey the OHLC+volume contract."""
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.tz is None                       # tz-naive UTC
    assert df.index.name == "time_utc"
    assert df.index.is_monotonic_increasing          # sorted ascending
    assert not df.index.has_duplicates               # de-duplicated
    for c in df.columns:
        assert df[c].dtype == float


def test_parse_stooq_csv():
    # rows deliberately out of date order to prove sorting
    text = (
        "Date,Open,High,Low,Close,Volume\n"
        "2020-01-03,100.5,102.0,100.0,101.5,1200\n"
        "2020-01-02,100.0,101.0,99.5,100.5,1000\n"
    )
    df = data._parse_stooq_csv(text)
    _assert_contract(df)
    assert len(df) == 2
    assert list(df.index) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]
    assert list(df["close"]) == pytest.approx([100.5, 101.5])
    assert df["high"].iloc[1] == pytest.approx(102.0)
    # FX-style CSV with no Volume column -> volume filled with 0.0
    fx = data._parse_stooq_csv("Date,Open,High,Low,Close\n2020-01-02,1.1,1.2,1.05,1.15\n")
    _assert_contract(fx)
    assert fx["volume"].iloc[0] == 0.0
    # empty / error body -> empty contract frame (no raise)
    assert len(data._parse_stooq_csv("")) == 0
    assert len(data._parse_stooq_csv("No data")) == 0


def test_parse_coinbase_rows():
    # Coinbase order is [time, low, high, open, close, volume], newest-first.
    rows = [
        [1578009600, 99.0, 101.0, 100.0, 100.5, 10.0],   # 2020-01-03
        [1577923200, 98.0, 100.0, 99.0, 99.5, 12.0],     # 2020-01-02
    ]
    df = data._parse_coinbase_rows(rows)
    _assert_contract(df)
    assert df.index[0] == pd.Timestamp("2020-01-02")     # sorted ascending
    # verify the low/high/open/close remap on the 2020-01-03 row
    r = df.loc[pd.Timestamp("2020-01-03")]
    assert (r["open"], r["high"], r["low"], r["close"], r["volume"]) == \
        pytest.approx((100.0, 101.0, 99.0, 100.5, 10.0))
    assert len(data._parse_coinbase_rows([])) == 0


def test_parse_yahoo_json_drops_nulls():
    obj = {"chart": {"result": [{
        "timestamp": [1577923200, 1578009600, 1578096000],
        "indicators": {"quote": [{
            "open": [99.0, 100.0, None],
            "high": [100.0, 101.0, None],
            "low": [98.0, 99.0, None],
            "close": [99.5, 100.5, None],
            "volume": [10, 11, None],
        }]},
    }]}}
    df = data._parse_yahoo_json(obj)
    _assert_contract(df)
    assert len(df) == 2                                  # null candle dropped
    assert list(df["close"]) == pytest.approx([99.5, 100.5])
    # empty result -> empty frame
    assert len(data._parse_yahoo_json({"chart": {"result": []}})) == 0


def test_parse_binance_rows():
    rows = [
        [1577923200000, "100.0", "101.0", "99.0", "100.5", "5.0",
         1577923259999, "500", 50, "0", "0", "0"],
        [1578009600000, "100.5", "102.0", "100.0", "101.5", "6.0",
         1578009659999, "600", 60, "0", "0", "0"],
    ]
    df = data._parse_binance_rows(rows)
    _assert_contract(df)
    assert df.index[0] == pd.Timestamp("2020-01-02")
    assert list(df["close"]) == pytest.approx([100.5, 101.5])
    assert df["volume"].iloc[0] == pytest.approx(5.0)
    assert len(data._parse_binance_rows([])) == 0


def test_sources_has_four_keys():
    assert data.SOURCES == {"binance", "coinbase", "stooq", "yahoo"}


def test_fetch_dispatch_stooq_no_network(monkeypatch):
    """fetch('stooq', ...) parses a canned payload via a monkeypatched transport —
    no socket is opened."""
    csv = ("Date,Open,High,Low,Close,Volume\n"
           "2020-01-02,100.0,101.0,99.5,100.5,1000\n"
           "2020-01-03,100.5,102.0,100.0,101.5,1200\n")
    calls = {}

    def fake_get(url, retries=6):
        calls["url"] = url
        return csv

    monkeypatch.setattr(data, "_http_get", fake_get)
    df = data.fetch("stooq", "spy.us", interval="1d",
                    start="2020-01-01", end="2020-02-01")
    _assert_contract(df)
    assert list(df["close"]) == pytest.approx([100.5, 101.5])
    # common "1d" mapped to Stooq "i=d"; date range passed as YYYYMMDD
    assert "i=d" in calls["url"]
    assert "d1=20200101" in calls["url"] and "d2=20200201" in calls["url"]


def test_fetch_dispatch_yahoo_no_network(monkeypatch):
    obj = {"chart": {"result": [{
        "timestamp": [1577923200, 1578009600],
        "indicators": {"quote": [{
            "open": [99.0, 100.0], "high": [100.0, 101.0],
            "low": [98.0, 99.0], "close": [99.5, 100.5], "volume": [10, 11],
        }]},
    }]}}
    monkeypatch.setattr(data, "_http_get", lambda url, retries=6: json.dumps(obj))
    df = data.fetch("yahoo", "SPY", interval="1d")
    _assert_contract(df)
    assert list(df["close"]) == pytest.approx([99.5, 100.5])


def test_fetch_dispatch_writes_csv(monkeypatch, tmp_path):
    csv = "Date,Open,High,Low,Close,Volume\n2020-01-02,1.0,2.0,0.5,1.5,10\n"
    monkeypatch.setattr(data, "_http_get", lambda url, retries=6: csv)
    out = tmp_path / "sub" / "spy.csv"
    data.fetch("stooq", "spy.us", out=out)
    assert out.exists()
    header = out.read_text().splitlines()[0]
    assert header == "time_utc,open,high,low,close,volume"


def test_fetch_unknown_source_raises():
    with pytest.raises(ValueError, match="unknown source"):
        data.fetch("bloomberg", "AAPL")
