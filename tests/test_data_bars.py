"""Information-driven bar sampling + funding-rate parsing. No test touches the
network: the fetcher is exercised through its pure parser / a monkeypatched
transport, matching the existing data-layer test convention.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from edgekit import data


def _tiny():
    """Hand-built 6-row OHLCV frame with volume 2 per row (total 12)."""
    idx = pd.date_range("2021-01-01", periods=6, freq="1min")
    return pd.DataFrame({
        "open": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
        "high": [10.5, 11.9, 12.5, 13.5, 14.8, 15.5],
        "low": [9.5, 10.8, 11.5, 12.2, 13.8, 14.5],
        "close": [10.2, 11.5, 12.2, 13.2, 14.2, 15.2],
        "volume": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
    }, index=idx)


# --------------------------------------------------------------------------- #
# volume bars
# --------------------------------------------------------------------------- #
def test_volume_bars_count_and_aggregation():
    df = _tiny()
    vb = data.volume_bars(df, threshold=4.0)         # 12 total volume / 4 = 3 bars
    assert len(vb) == 3
    # first bucket = rows 0-1: first open, max high, min low, last close, summed vol
    assert vb["open"].iloc[0] == pytest.approx(10.0)
    assert vb["high"].iloc[0] == pytest.approx(11.9)
    assert vb["low"].iloc[0] == pytest.approx(9.5)
    assert vb["close"].iloc[0] == pytest.approx(11.5)
    assert vb["volume"].iloc[0] == pytest.approx(4.0)
    # stamped at the completing source bar's timestamp
    assert vb.index[0] == df.index[1]
    assert vb["volume"].sum() == pytest.approx(df["volume"].sum())


def test_volume_bars_count_approximates_total_over_threshold():
    rng = np.random.default_rng(0)
    n = 500
    idx = pd.date_range("2021-01-01", periods=n, freq="1min")
    c = 100 + np.cumsum(rng.normal(0, 0.1, n))
    df = pd.DataFrame({"open": c, "high": c + 0.1, "low": c - 0.1, "close": c,
                       "volume": rng.uniform(1, 10, n)}, index=idx)
    thr = 50.0
    vb = data.volume_bars(df, thr)
    expect = df["volume"].sum() / thr
    assert abs(len(vb) - expect) <= max(3, 0.1 * expect)


def test_volume_bars_accepts_tick_volume_and_rejects_missing():
    df = _tiny().rename(columns={"volume": "tick_volume"})
    vb = data.volume_bars(df, threshold=4.0)
    assert len(vb) == 3 and "volume" in vb.columns
    with pytest.raises(ValueError, match="volume"):
        data.volume_bars(_tiny().drop(columns=["volume"]), 4.0)
    with pytest.raises(ValueError, match="positive"):
        data.volume_bars(_tiny(), 0.0)


# --------------------------------------------------------------------------- #
# dollar bars
# --------------------------------------------------------------------------- #
def test_dollar_bars_count_and_aggregation():
    df = _tiny()
    total_dollars = float((df["close"] * df["volume"]).sum())
    thr = total_dollars / 3.0
    db = data.dollar_bars(df, thr)
    assert 2 <= len(db) <= 4                          # ≈ total/threshold = 3
    # dollar value accumulates faster at higher prices -> later buckets are shorter
    first_rows = (df["close"] * df["volume"]).cumsum() < thr
    k = int(first_rows.sum()) + 1                     # rows in the first bucket
    assert db["open"].iloc[0] == pytest.approx(df["open"].iloc[0])
    assert db["close"].iloc[0] == pytest.approx(df["close"].iloc[k - 1])
    assert db["volume"].iloc[0] == pytest.approx(df["volume"].iloc[:k].sum())
    assert db["volume"].sum() == pytest.approx(df["volume"].sum())


# --------------------------------------------------------------------------- #
# imbalance bars (skipped until edgekit.microstructure lands)
# --------------------------------------------------------------------------- #
def test_imbalance_bars_resets_on_threshold():
    pytest.importorskip("edgekit.microstructure")
    df = _tiny()                                      # closes strictly rising -> all +1 ticks
    ib = data.imbalance_bars(df, threshold=4.0)       # |signed vol| == vol here
    assert len(ib) == 3
    assert ib["volume"].sum() == pytest.approx(df["volume"].sum())
    assert ib["open"].iloc[0] == pytest.approx(10.0)
    assert ib["close"].iloc[0] == pytest.approx(11.5)


# --------------------------------------------------------------------------- #
# funding rates: pure parser + monkeypatched transport, offline error path
# --------------------------------------------------------------------------- #
_ROWS = [
    {"symbol": "BTCUSDT", "fundingTime": 1577865600000, "fundingRate": "0.00010000"},
    {"symbol": "BTCUSDT", "fundingTime": 1577836800000, "fundingRate": "-0.00025000"},
    {"symbol": "BTCUSDT", "fundingTime": 1577836800000, "fundingRate": "0.99900000"},  # dup, dropped
]


def test_parse_funding_rates_contract():
    df = data._parse_funding_rates(_ROWS)
    assert list(df.columns) == ["rate"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.tz is None and df.index.name == "time_utc"
    assert df.index.is_monotonic_increasing and not df.index.has_duplicates
    assert len(df) == 2                               # duplicate timestamp dropped (keep first)
    assert df["rate"].iloc[0] == pytest.approx(-0.00025)
    assert df["rate"].iloc[1] == pytest.approx(0.0001)
    assert df.index[0] == pd.Timestamp("2020-01-01 00:00:00")
    assert len(data._parse_funding_rates([])) == 0


def test_fetch_funding_rates_no_network(monkeypatch):
    calls = {}

    def fake_get(url, retries=6):
        calls["url"] = url
        return json.dumps(_ROWS[:2])

    monkeypatch.setattr(data, "_http_get", fake_get)
    df = data.fetch_funding_rates("ETHUSDT", limit=500)
    assert list(df.columns) == ["rate"]
    assert len(df) == 2
    assert "fapi" in calls["url"] and "symbol=ETHUSDT" in calls["url"] and "limit=500" in calls["url"]


def test_fetch_funding_rates_offline_raises_clear_error(monkeypatch):
    def dead(url, retries=6):
        raise OSError("network unreachable")

    monkeypatch.setattr(data, "_http_get", dead)
    with pytest.raises(ConnectionError, match="fetch_funding_rates"):
        data.fetch_funding_rates()
