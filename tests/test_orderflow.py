"""Order-flow tests: aggressor signs from Binance files, bars and footprints that conserve
volume, CVD and divergence causality, the volume profile's value area, and the order-book
measures on hand-built books.
"""
import gzip
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from edgekit import orderflow as of
from edgekit import playground as pg


def _trades(n=4000, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="s")
    side = np.where(rng.random(n) < 0.55, 1.0, -1.0)
    price = 100.0 + np.cumsum(side * 0.01 + rng.normal(0, 0.02, n))
    return pd.DataFrame({"price": price, "qty": rng.exponential(1.0, n), "side": side}, index=idx)


# ---- loading -------------------------------------------------------------------
def test_load_agg_trades_headerless_microseconds_zip(tmp_path):
    rows = "1,100.0,2.0,1,1,1700000000000000,True,True\n2,100.5,3.0,2,2,1700000001000000,False,True\n"
    p = tmp_path / "t.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("t.csv", rows)
    t = of.load_agg_trades(p)
    assert list(t["side"]) == [-1.0, 1.0]          # buyer was the maker -> the aggressor sold
    assert t.index[0] == pd.Timestamp("2023-11-14 22:13:20")
    assert (t.index[1] - t.index[0]).total_seconds() == 1.0


def test_load_agg_trades_with_header_milliseconds(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
                 "1,50.0,1.5,1,1,1700000000000,false\n2,49.0,0.5,2,2,1700000000500,true\n")
    t = of.load_agg_trades(p)
    assert list(t["side"]) == [1.0, -1.0] and list(t["qty"]) == [1.5, 0.5]


def test_parse_agg_json_and_depth():
    t = of._parse_agg_json([{"a": 1, "p": "10.0", "q": "2", "T": 1700000000000, "m": True},
                            {"a": 2, "p": "10.1", "q": "1", "T": 1700000000100, "m": False}])
    assert list(t["side"]) == [-1.0, 1.0]
    d = of._parse_depth({"lastUpdateId": 7, "bids": [["10", "1"], ["9", "2"]], "asks": [["11", "3"]]})
    assert d["bids"].shape == (2, 2) and d["asks"][0, 1] == 3.0 and d["id"] == 7


def test_truncated_gzip_snapshot_file_is_read_up_to_the_cut(tmp_path):
    head = "exchange,symbol,timestamp,local_timestamp,asks[0].price,asks[0].amount,bids[0].price,bids[0].amount\n"
    body = "".join(f"x,BTC,{1700000000000000 + i * 1000},0,{101 + i % 3},1.5,{100 + i % 3},2.5\n"
                   for i in range(5000))
    raw = gzip.compress((head + body).encode())
    p = tmp_path / "snap.csv.gz"
    p.write_bytes(raw[: len(raw) // 2])
    s = of.load_book_snapshots(p)
    assert 100 < len(s) < 5000 and list(s.columns)[0] == "asks[0].price"
    bp, bs, ap, az = of.book_arrays(s)
    assert bp.shape == (len(s), 1) and (ap > bp).all()


def test_load_book_depth_pivots_bands(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("timestamp,percentage,depth,notional\n"
                 "2024-01-01 00:00:00,-1.00,30,3000\n2024-01-01 00:00:00,1.00,10,1000\n")
    d = of.load_book_depth(p)
    assert d.loc[d.index[0], -1.0] == 30 and d.loc[d.index[0], "notional_1"] == 1000
    assert of.depth_band_imbalance(d, 1.0).iloc[0] == pytest.approx(0.5)


# ---- bars, delta, cvd -----------------------------------------------------------
def test_flow_bars_conserve_volume_and_delta():
    t = _trades()
    b = of.flow_bars(t, "1min")
    assert b["volume"].sum() == pytest.approx(t["qty"].sum())
    assert b["delta"].sum() == pytest.approx((t["qty"] * t["side"]).sum())
    assert np.allclose(b["buy_volume"] + b["sell_volume"], b["volume"])
    assert (b["high"] >= b["low"]).all() and b["trades"].sum() == len(t)


def test_add_flow_and_cvd_match():
    b = of.flow_bars(_trades(), "1min")[["open", "high", "low", "close", "volume", "buy_volume"]]
    f = of.add_flow(b)
    assert np.allclose(f["cvd"], np.cumsum(of.delta(b)))
    assert np.allclose(of.cvd(b), f["cvd"]) and of.has_flow(b)
    assert f["delta_pct"].abs().max() <= 1.0
    with pytest.raises(ValueError):
        of.delta(b[["open", "high", "low", "close"]])


def test_cvd_window_and_divergence_are_causal():
    b = of.flow_bars(_trades(6000), "1min")
    full = of.delta_divergence(b["close"], of.cvd(b), 10)
    cut = of.delta_divergence(b["close"].iloc[:60], of.cvd(b.iloc[:60]), 10)
    assert np.array_equal(full[:60], cut)
    a_full, a_cut = of.absorption(b, 20), of.absorption(b.iloc[:60], 20)
    assert np.allclose(a_full[:60], a_cut, equal_nan=True)
    assert set(np.unique(full)) <= {-1.0, 0.0, 1.0}


def test_divergence_flags_a_high_without_buying():
    close = np.r_[np.linspace(100, 110, 30), 111.0]
    cvd = np.r_[np.linspace(0, 50, 30), 40.0]      # the last high is made while CVD falls
    assert of.delta_divergence(close, cvd, 10)[-1] == -1.0


# ---- footprint and profile ------------------------------------------------------
def test_footprint_totals_and_imbalance():
    idx = pd.to_datetime(["2024-01-01 00:00:01"] * 4)
    t = pd.DataFrame({"price": [100.2, 100.7, 101.1, 101.4], "qty": [1.0, 9.0, 2.0, 0.5], "side": [-1, 1, 1, -1]},
                     index=idx)
    fp = of.footprint(t, "1min", 1.0)
    bar = pd.Timestamp("2024-01-01")
    assert fp.loc[(bar, 100.0), "bid_volume"] == 1.0 and fp.loc[(bar, 100.0), "ask_volume"] == 9.0
    assert fp["total"].sum() == pytest.approx(12.5)
    fi = of.footprint_imbalance(fp, ratio=1.5)
    assert fi.loc[(bar, 101.0), "imbalance"] == 1.0   # 2.0 bought at 101 against 1.0 sold at 100


def test_volume_profile_poc_and_value_area():
    rng = np.random.default_rng(1)
    p = rng.normal(100.0, 2.0, 50_000)
    vp = of.volume_profile(p, np.ones_like(p), tick=0.25)
    assert abs(vp["poc"] - 100.0) < 0.75
    inside = ((p >= vp["val"]) & (p < vp["vah"])).mean()
    assert 0.70 <= inside < 0.76
    assert vp["val"] < vp["poc"] < vp["vah"] and vp["total"] == pytest.approx(len(p))


# ---- the book -------------------------------------------------------------------
def test_book_imbalance_microprice_spread():
    assert of.book_imbalance([3.0, 1.0], [1.0, 1.0]) == pytest.approx(1 / 3)
    m = of.book_imbalance(np.array([[3.0, 1.0], [1.0, 1.0]]), np.array([[1.0, 1.0], [3.0, 1.0]]), levels=1)
    assert np.allclose(m, [0.5, -0.5])
    assert of.microprice(99.0, 101.0, 3.0, 1.0) == pytest.approx(100.5)   # more bid size -> nearer the ask
    assert of.spread(99.0, 101.0) == pytest.approx(0.02)


def test_ofi_signs():
    # the bid steps up with size (buying pressure), then the ask steps down with size (selling pressure)
    o = of.ofi([100, 101, 101], [5, 4, 4], [102, 102, 101.5], [5, 5, 6])
    assert o[0] == 0 and o[1] == 4 and o[2] == -6


def test_depth_curve_slippage_walls():
    asks = [[100.0, 1.0], [101.0, 2.0], [102.0, 10.0]]
    assert list(of.depth_curve(asks)["cum_size"]) == [1.0, 3.0, 13.0]
    s = of.slippage(asks, 3.0)
    assert s["avg"] == pytest.approx((100 + 202) / 3) and s["worst"] == 101.0 and s["filled"] == 1.0
    assert of.slippage(asks, 100.0)["filled"] == pytest.approx(0.13)
    w = of.walls([[100.0, 1.0], [99.0, 1.0], [98.0, 1.2], [97.0, 30.0]])
    assert len(w) == 1 and w.loc[0, "price"] == 97.0


def test_book_heatmap_conserves_size():
    idx = pd.date_range("2024-01-01", periods=50, freq="s")
    s = pd.DataFrame({"asks[0].price": 101.0, "asks[0].amount": 2.0, "asks[1].price": 102.0, "asks[1].amount": 1.0,
                      "bids[0].price": 100.0, "bids[0].amount": 3.0, "bids[1].price": 99.0, "bids[1].amount": 1.0},
                     index=idx)
    h = of.book_heatmap(s, tick=1.0)
    assert h["bids"].sum() == pytest.approx(4.0 * 50) and h["asks"].sum() == pytest.approx(3.0 * 50)
    assert h["bids"].shape == (len(h["prices"]), 50) and np.allclose(h["mid"], 100.5)


# ---- the browser harness --------------------------------------------------------
def test_make_bars_carries_flow_and_permutation_keeps_it_with_the_bar():
    n = 400
    rng = np.random.default_rng(2)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    t = (pd.date_range("2024-01-01", periods=n, freq="h").asi8 // 10**6).astype(float)
    v = rng.uniform(50, 150, n)
    buy = v * rng.uniform(0.3, 0.7, n)
    bars = pg.make_bars(t, c, c * 1.01, c * 0.99, c, v, buy, np.full(n, 10.0))
    assert np.allclose(bars["delta"], 2 * buy - v) and np.allclose(bars["sell_volume"], v - buy)
    assert "cvd" not in bars.columns and of.has_flow(bars)
    sh = pg._permuted(bars, 5)
    assert list(sh.columns) == list(bars.columns)
    assert np.allclose(np.sort(sh["delta"]), np.sort(bars["delta"]))
    assert np.allclose(sh["buy_volume"] + sh["sell_volume"], sh["volume"])   # still the same bar's numbers
    assert not np.allclose(sh["delta"], bars["delta"])
    plain = pg.make_bars(t, c, c * 1.01, c * 0.99, c, v)
    assert "delta" not in plain.columns


def test_charts_render():
    pytest.importorskip("matplotlib")
    from edgekit import viz
    t = _trades(3000)
    b = of.flow_bars(t, "1min")
    figs = [viz.cvd_panel(b), viz.footprint_chart(of.footprint(t.iloc[:600], "1min", 0.05)),
            viz.volume_profile_chart(of.volume_profile(t["price"], t["qty"], bins=30)),
            viz.depth_chart([[100, 1], [99, 2]], [[101, 1], [102, 3]])]
    idx = pd.date_range("2024-01-01", periods=30, freq="s")
    s = pd.DataFrame({"asks[0].price": 101.0, "asks[0].amount": 2.0, "bids[0].price": 100.0, "bids[0].amount": 3.0},
                     index=idx)
    figs.append(viz.book_heatmap_chart(of.book_heatmap(s, tick=0.5)))
    buf = io.BytesIO()
    for f in figs:
        f.savefig(buf, format="png")
    assert buf.tell() > 10_000


def test_history_urls_and_kinds():
    urls = of.history_urls("BTCUSDT", "2026-01-30", "2026-02-02")
    assert len(urls) == 4 and urls[0][1] == "BTCUSDT-aggTrades-2026-01-30.zip"
    assert "/spot/daily/aggTrades/BTCUSDT/" in urls[0][0]
    depth = of.history_urls("BTCUSDT", "2026-01-01", "2026-01-01", "bookDepth", "futures")
    assert "/futures/um/daily/bookDepth/" in depth[0][0]
    with pytest.raises(ValueError):
        of.history_urls("BTCUSDT", "2026-01-01", "2026-01-02", "bookDepth", "spot")
    with pytest.raises(ValueError):
        of.history_urls("BTCUSDT", "2026-01-01", "2026-01-02", "nope")


def test_download_history_builds_resumes_and_skips_missing_days(tmp_path, monkeypatch):
    src = tmp_path / "remote"
    src.mkdir()
    for day in ("2026-01-01", "2026-01-03"):                       # the 2nd is missing on purpose
        t0 = int(pd.Timestamp(day).value // 1_000_000)
        rows = [f"{i},{100 + i % 7},{1 + i % 3},{i},{i},{t0 + i * 20_000},{'true' if i % 2 else 'false'},true"
                for i in range(600)]
        with zipfile.ZipFile(src / f"BTCUSDT-aggTrades-{day}.zip", "w") as z:
            z.writestr(f"BTCUSDT-aggTrades-{day}.csv", "\n".join(rows))
    calls = []

    def fake(url, path, max_bytes=None):
        calls.append(url)
        f = src / url.rsplit("/", 1)[1]
        if not f.exists():
            raise FileNotFoundError(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f.read_bytes())
        return path

    monkeypatch.setattr(of, "download", fake)
    out = tmp_path / "data"
    df = of.download_history("BTCUSDT", "2026-01-01", "2026-01-03", out, bars="5min", workers=2, progress=None)
    assert {"buy_volume", "sell_volume", "delta", "trades", "cvd"} <= set(df.columns)
    assert df.index.is_monotonic_increasing and df.index[0] == pd.Timestamp("2026-01-01")
    assert df.index[-1].date() == pd.Timestamp("2026-01-03").date()
    np.testing.assert_allclose(df["cvd"].to_numpy(), df["delta"].cumsum().to_numpy())
    np.testing.assert_allclose(df["buy_volume"] + df["sell_volume"], df["volume"])
    assert (out / "BTCUSDT_spot_aggTrades_5min.csv").exists()
    assert not list((out / "raw").glob("*.zip"))                   # raw trades are not kept by default
    n = len(calls)
    again = of.download_history("BTCUSDT", "2026-01-01", "2026-01-03", out, bars="5min", progress=None)
    assert len(calls) == n + 1                                     # only the missing day is tried again
    assert len(again) == len(df)
