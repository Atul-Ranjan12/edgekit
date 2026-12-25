"""Order flow and order book on free data: download a sample, compute, draw.

    python examples/orderflow_sample.py            # writes PNGs to ./orderflow_out

Sources (all free, no key):
  - Binance daily aggregate trades and futures book depth: https://data.binance.vision
  - Tardis.dev first-of-the-month order-book snapshots:    https://datasets.tardis.dev
"""
from pathlib import Path

import pandas as pd

import edgekit as ek
from edgekit import orderflow as of

OUT = Path("orderflow_out")
OUT.mkdir(exist_ok=True)
DAY, SYMBOL = "2026-12-20", "BTCUSDT"


def get(url: str, name: str, max_bytes: int | None = None) -> Path:
    return of.download(url, OUT / name, max_bytes)


base = "https://data.binance.vision/data"
trades = of.load_agg_trades(get(f"{base}/spot/daily/aggTrades/{SYMBOL}/{SYMBOL}-aggTrades-{DAY}.zip", "aggTrades.zip"))
print(f"{len(trades):,} trades, {trades.index[0]} to {trades.index[-1]}")

bars = of.flow_bars(trades, "5min")
ek.viz.save_png(ek.viz.cvd_panel(bars, title=f"{SYMBOL} 5m, {DAY}"), OUT / "cvd.png")

fp = of.footprint(trades[trades.index >= trades.index[-1] - pd.Timedelta(hours=1)], "5min", tick=10.0)
ek.viz.save_png(ek.viz.footprint_chart(fp, title=f"{SYMBOL} 5m footprint"), OUT / "footprint.png")

vp = of.volume_profile(trades.price, trades.qty, tick=25.0)
print(f"POC {vp['poc']:,.0f}  value area {vp['val']:,.0f} to {vp['vah']:,.0f}")
ek.viz.save_png(ek.viz.volume_profile_chart(vp, title=f"{SYMBOL} volume profile, {DAY}"), OUT / "profile.png")

depth = of.fetch_depth(SYMBOL, 500)                      # the live book, right now
ek.viz.save_png(ek.viz.depth_chart(depth["bids"], depth["asks"]), OUT / "depth.png")
print("imbalance, top 20 levels:", round(of.book_imbalance(depth["bids"][:, 1], depth["asks"][:, 1], 20), 3))
print("cost of buying 5 BTC at market:", of.slippage(depth["asks"], 5.0))

# two hours of full-depth history: the first megabytes of a free Tardis file
TARDIS = "https://datasets.tardis.dev/v1/binance/book_snapshot_25/2026/12/01/BTCUSDT.csv.gz"
snap = of.load_book_snapshots(get(TARDIS, "book_snapshot_25.csv.gz", 5_000_000))
few_minutes = snap.iloc[:2500]                           # 25 levels span only a few dollars: zoom in
ek.viz.save_png(ek.viz.book_heatmap_chart(of.book_heatmap(few_minutes, rows=160)), OUT / "heatmap.png")
bp, bs, ap, az = of.book_arrays(snap)
print("mean order-flow imbalance per update:", round(float(of.ofi(bp[:, 0], bs[:, 0], ap[:, 0], az[:, 0]).mean()), 4))
print("charts written to", OUT.resolve())
