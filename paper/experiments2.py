# ruff: noqa: E501, E402, I001
"""More evidence for the white paper: what each test measures, and the traps each one is there to catch.

    python paper/experiments2.py           # writes paper/results2.json (a few minutes on 8 cores)
    python paper/figures2.py               # draws the extra figures and writes paper/stats2.json
"""
from __future__ import annotations

import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from edgekit import playground as pg

from experiments import BREAK, _MOM, configs, market

HERE = Path(__file__).parent
# The same breakout, long side only: in a rising market it profits from being long, not from its timing.
LONGB = BREAK.replace('''        if P["l"][i] <= P["lo"][i]:
            return EntryIntent(-1, P["lo"][i], self.stop * a)
''', "").replace("class Break", "class LongBreak")
assert LONGB != BREAK
HONEST = {
    "up bar, acted on next bar": "lag(c > np.concatenate([[np.nan], c[:-1]])) > 0",
    "above its 20-bar average, lagged": "lag(c > pd.Series(c).rolling(20).mean().to_numpy()) > 0",
    "new 10-bar high, lagged": "lag(c >= pd.Series(c).rolling(10).max().to_numpy()) > 0",
}
LEAKS = {
    "reads the next close": "np.append(c[1:], np.nan) > c",
    "uses the bar's own close at its open": "c > o",
    "centred moving average": "c > pd.Series(c).rolling(11, center=True).mean().to_numpy()",
    "scaled by the whole sample": "(c - np.nanmean(c)) / np.nanstd(c) < -0.5",
    "below the high of the next 10 bars": "c < pd.Series(c[::-1]).rolling(10).max().to_numpy()[::-1] * 0.99",
}


def drifting(n=8000, seed=0, mu=0.0002, vol=0.01):
    """A market that only goes up on average: steady drift, no pattern to time."""
    rng = np.random.default_rng(seed)
    r = rng.normal(mu, vol, n)
    c = 100 * np.exp(np.cumsum(r))
    o = np.concatenate([[100.0], c[:-1]])
    w = np.abs(rng.normal(0, vol / 2, (2, n)))
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + w[0]), "low": np.minimum(o, c) * (1 - w[1]),
                         "close": c, "volume": rng.lognormal(0, 1, n)}, index=pd.date_range("2019-01-01", periods=n, freq="4h"))


def anatomy(job):
    """The numbers behind each verdict, for a searched-for winner on noise and on a strong planted edge."""
    trend, seed = job
    bars = market(8000, seed=seed, trend=trend)
    tried = [pg.sweep_point(BREAK, bars, p) for p in configs(20, seed)]
    p = max(tried, key=lambda x: x["sharpe"])["params"]
    bt = pg.backtest(BREAK, bars, p)
    grid = [pg.sweep_point(BREAK, bars, q) for q in pg.sweep_grid(BREAK, p)]
    sharpes = [x["sharpe"] for x in tried] + [x["sharpe"] for x in grid]
    eq = np.array(bt["equity"]["r"])
    co, cs, be = pg.gate_costs(BREAK, bars, p), pg.gate_consistency(BREAK, bars, p), pg.gate_beta(BREAK, bars, p)
    ra = pg.gate_random(bt["stats"]["ev_r"], pg.random_batch(BREAK, bars, list(range(60)), pg.entry_profile(bt["trades"], len(bars), bt["stats"]["exposure"]), p))
    pe = pg.gate_permutation(bt["stats"]["total_r"], pg.perm_batch(BREAK, bars, list(range(200)), p))
    de = pg.gate_deflated(np.diff(eq, prepend=0).tolist(), len(sharpes), sharpes)
    return {"trend": trend, "seed": seed, "sharpe": bt["stats"]["sharpe"], "ev_r": bt["stats"]["ev_r"], "n": bt["stats"]["n"],
            "costs": co["data"]["rows"], "blocks": cs["data"]["blocks"], "without_best": cs["data"].get("without_best"), "without_top": cs["data"].get("without_top"),
            "beta_t": be["data"].get("t"), "corr": be["data"].get("corr"), "neighbours_profitable": float(np.mean([g["sharpe"] > 0 for g in grid])),
            "neighbour_median": float(np.median([g["sharpe"] for g in grid])), "random_p": ra["data"].get("p"), "random_real": ra["data"].get("real"), "random_median": ra["data"].get("median"),
            "perm_p": pe["data"].get("p"), "dsr": de["data"].get("dsr")}


def exposure(seed):
    """A long-only breakout, fixed at the textbook setting, on a market that drifts up and has nothing to time."""
    bars = drifting(seed=20_000 + seed)
    p = {"n": 20, "stop": 2.0}
    bt = pg.backtest(LONGB, bars, p)
    be = pg.gate_beta(LONGB, bars, p)
    ra = pg.gate_random(bt["stats"]["ev_r"], pg.random_batch(LONGB, bars, list(range(60)), pg.entry_profile(bt["trades"], len(bars), bt["stats"]["exposure"]), p))
    pe = pg.gate_permutation(bt["stats"]["total_r"], pg.perm_batch(LONGB, bars, list(range(200)), p))
    return {"sharpe": bt["stats"]["sharpe"], "total_r": bt["stats"]["total_r"], "ev_r": bt["stats"]["ev_r"], "n": bt["stats"]["n"], "hold_sharpe": bt["stats"].get("hold_sharpe"),
            "beta": be["status"], "beta_t": be["data"].get("t"), "corr": be["data"].get("corr"), "random": ra["status"], "random_p": ra["data"].get("p"),
            "random_median": ra["data"].get("median"), "permutation": pe["status"], "perm_p": pe["data"].get("p")}


def costs(seed):
    """Twenty random settings on pure noise, priced three ways."""
    bars = market(8000, seed=30_000 + seed)
    out = []
    for p in configs(20, seed):
        row = [pg.backtest(BREAK, bars, p, c)["stats"] for c in (pg.CostModel(0.0, 0.0), pg.CostModel(), pg.CostModel(0.0024, 0.0004))]
        out.append({"per_year": row[0]["per_year"], "ev": [r["ev_r"] for r in row], "total": [r["total_r"] for r in row]})
    return out


def leak(job):
    kind, name, expr, seed = job
    code = _MOM.replace("SIGNAL", expr)
    bars = market(8000, seed=40_000 + seed)
    bt, au = pg.backtest(code, bars), pg.audit(code, bars)
    return {"kind": kind, "name": name, "seed": seed, "sharpe": bt["stats"]["sharpe"], "total_r": bt["stats"]["total_r"], "n": bt["stats"]["n"], "audit": au["status"]}


def small_samples():
    """A record with no edge at all (40% winners of +1.5R, 60% losers of -1R): how often does it look good by luck?"""
    rng = np.random.default_rng(1)
    out = []
    for n in (20, 30, 50, 100, 200, 500, 1000):
        r = np.where(rng.random((40_000, n)) < 0.4, 1.5, -1.0)
        ev = r.mean(1)
        pf = np.where(r > 0, r, 0).sum(1) / np.maximum(-np.where(r < 0, r, 0).sum(1), 1e-9)
        out.append({"n": n, "pf_above_1_3": float((pf > 1.3).mean()), "pf_above_1_5": float((pf > 1.5).mean()), "ev_above_0_2": float((ev > 0.2).mean()),
                    "ev_lo": float(np.quantile(ev, 0.05)), "ev_hi": float(np.quantile(ev, 0.95))})
    return out


def main():
    t0 = time.time()
    with Pool() as pool:
        ana = pool.map(anatomy, [(tr, 1000 * k + s) for k, tr in ((0, 0.0), (4, 0.16)) for s in range(60)], chunksize=1)
        exp = pool.map(exposure, range(60), chunksize=1)
        cst = pool.map(costs, range(60))
        lk = pool.map(leak, [(kind, name, expr, s) for kind, d in (("honest", HONEST), ("leak", LEAKS)) for name, expr in d.items() for s in range(20)])
    out = {"anatomy": ana, "exposure": exp, "costs": cst, "leaks": lk, "small": small_samples(), "seconds": round(time.time() - t0)}
    (HERE / "results2.json").write_text(json.dumps(out))
    print("done in", out["seconds"], "s")


if __name__ == "__main__":
    main()
