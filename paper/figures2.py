# ruff: noqa: E501, E402, E702, I001
"""Draws the extra figures of the white paper from paper/results.json and paper/results2.json, and writes paper/stats2.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "figures"
D1 = json.loads((HERE / "results.json").read_text())
D = json.loads((HERE / "results2.json").read_text())
INK, SOFT, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"
GOOD, BAD, WARN, BLUE = "#1f8a5b", "#c0392b", "#d08a1d", "#2f5fd0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": SOFT, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.labelcolor": INK, "figure.dpi": 200, "savefig.bbox": "tight"})
S = {}
med = lambda xs: float(np.median([x for x in xs if x is not None]))  # noqa: E731
share = lambda xs: float(np.mean(list(xs)))  # noqa: E731


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


# 1. What each test measured: noise winners against strong-edge winners.
ana = {}
for label, tr in (("noise", 0.0), ("strong", 0.16)):
    rows = [r for r in D["anatomy"] if r["trend"] == tr]
    ev = np.array([[c.get("ev_r", c.get("ev")) if isinstance(c, dict) else c for c in r["costs"]] for r in rows], dtype=float)
    blocks = [sum(1 for b in r["blocks"] if (b.get("r", b.get("total_r", 0)) if isinstance(b, dict) else b) > 0) for r in rows]
    ana[label] = {"n": len(rows), "sharpe": med(r["sharpe"] for r in rows), "ev_1x": float(np.median(ev[:, 0])), "ev_2x": float(np.median(ev[:, 1])), "ev_3x": float(np.median(ev[:, 2])),
                  "profitable_at_2x": share(ev[:, 1] > 0), "blocks": float(np.median(blocks)), "positive_without_top": share((r["without_top"] or 0) > 0 for r in rows),
                  "beta_t": med(r["beta_t"] for r in rows), "neighbours": med(r["neighbours_profitable"] for r in rows), "random_p": med(r["random_p"] for r in rows),
                  "random_edge": med((r["random_real"] or 0) - (r["random_median"] or 0) for r in rows), "perm_p": med(r["perm_p"] for r in rows),
                  "perm_below_0_05": share((r["perm_p"] or 1) < 0.05 for r in rows), "dsr": med(r["dsr"] for r in rows), "dsr_above_0_95": share((r["dsr"] or 0) >= 0.95 for r in rows)}
S["anatomy"] = ana
S["anatomy_sample_row"] = {"costs": D["anatomy"][0]["costs"], "blocks": D["anatomy"][0]["blocks"]}

# 2. Each test on its own: the share it lets through, on noise and on a strong edge (from the main experiment).
ids = ["costs", "consistency", "beta", "plateau", "random", "permutation", "deflated"]
names = ["2 Costs", "3 Time", "4 Market", "5 Settings", "7 Random", "8 Shuffled", "9 Tries"]
runs = [r for r in D1["gauntlet"] if r["tries"] == 20]
alone = {}
for tr, label in ((0.0, "noise"), (0.16, "strong")):
    rs = [r for r in runs if r["trend"] == tr]
    alone[label] = {g: share(r["gates"][g] != "fail" for r in rs) for g in ids}
    alone[label]["all"] = share(r["verdict"] != "killed" for r in rs)
    alone[label]["backtest_profit"] = share(r["total_r"] > 0 for r in rs)
S["alone"] = alone
fig, ax = plt.subplots(figsize=(6.6, 3.2))
x = np.arange(len(ids) + 2)
lab = ["Backtest\nprofit"] + [n.replace(" ", "\n", 1) for n in names] + ["All\nnine"]
a = [alone["noise"]["backtest_profit"]] + [alone["noise"][g] for g in ids] + [alone["noise"]["all"]]
b = [alone["strong"]["backtest_profit"]] + [alone["strong"][g] for g in ids] + [alone["strong"]["all"]]
ax.bar(x - 0.19, np.array(a) * 100, 0.38, color=BAD, label="no edge: let through by mistake")
ax.bar(x + 0.19, np.array(b) * 100, 0.38, color=GOOD, label="strong edge: let through")
for xi, v in zip(x - 0.19, a, strict=True):
    ax.text(xi, v * 100 + 1.5, f"{v * 100:.0f}", ha="center", fontsize=7.5, color=BAD)
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8); ax.set_ylabel("% of strategies not failed"); ax.set_ylim(0, 112)
ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.16))
save(fig, "alone")

# 3. The exposure trap.
e = D["exposure"]
S["exposure"] = {"n": len(e), "profitable": share(r["total_r"] > 0 for r in e), "median_sharpe": med(r["sharpe"] for r in e), "median_hold_sharpe": med(r["hold_sharpe"] for r in e),
                 "median_corr": med(r["corr"] for r in e), "beta_not_pass": share(r["beta"] != "pass" for r in e), "beta_fail": share(r["beta"] == "fail" for r in e),
                 "random_not_pass": share(r["random"] != "pass" for r in e), "random_fail": share(r["random"] == "fail" for r in e),
                 "perm_not_pass": share(r["permutation"] != "pass" for r in e), "perm_fail": share(r["permutation"] == "fail" for r in e),
                 "caught_by_any": share(r["beta"] == "fail" or r["random"] == "fail" or r["permutation"] == "fail" for r in e),
                 "flagged_by_any": share(r["beta"] != "pass" or r["random"] != "pass" or r["permutation"] != "pass" for r in e)}

# 4. Costs.
c = [x for m in D["costs"] for x in m]
tot = np.array([x["total"] for x in c]); ev = np.array([x["ev"] for x in c]); py = np.array([x["per_year"] for x in c])
S["costs"] = {"settings": len(c), "profitable_free": share(tot[:, 0] > 0), "profitable_real": share(tot[:, 1] > 0), "profitable_double": share(tot[:, 2] > 0),
              "median_trades_per_year": float(np.median(py)), "median_cost_r": float(np.median(ev[:, 0] - ev[:, 1])), "median_ev_free": float(np.median(ev[:, 0])),
              "flipped": share((tot[:, 0] > 0) & (tot[:, 1] <= 0)) / max(share(tot[:, 0] > 0), 1e-9)}

# 5. Look-ahead.
lk = {}
for r in D["leaks"]:
    k = lk.setdefault((r["kind"], r["name"]), {"sharpe": [], "flag": []})
    k["sharpe"].append(r["sharpe"]); k["flag"].append(r["audit"] == "fail")
S["leaks"] = [{"kind": k[0], "name": k[1], "median_sharpe": float(np.median(v["sharpe"])), "flagged": float(np.mean(v["flag"])), "n": len(v["flag"])} for k, v in lk.items()]

# 6. Small samples.
S["small"] = D["small"]
fig, ax = plt.subplots(figsize=(6.0, 3.0))
ns = [r["n"] for r in D["small"]]
ax.fill_between(ns, [r["ev_lo"] for r in D["small"]], [r["ev_hi"] for r in D["small"]], color=BLUE, alpha=0.16, lw=0, label="where 9 in 10 records land")
ax.axhline(0, color=INK, lw=1, label="the truth: no edge")
ax.axvline(100, color=GOOD, lw=1, ls="--"); ax.text(104, 0.42, "pass mark", color=GOOD, fontsize=8)
ax.axvline(30, color=BAD, lw=1, ls="--"); ax.text(31, 0.42, "fail", color=BAD, fontsize=8)
ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.set_xlabel("number of trades"); ax.set_ylabel("average profit per trade (R)")
ax.legend(frameon=False, fontsize=8, loc="lower right")
save(fig, "smallsample")

# 7. How often the best of N looks good on noise (half-sample, zero cost, from the selection experiment).
sel = np.array(D1["selection"])[:, :, 0]
rng = np.random.default_rng(0)
rows = []
for n in (1, 5, 20, 100):
    best = np.array([m[rng.choice(len(m), n, replace=False)].max() for m in sel for _ in range(200)])
    rows.append({"n": n, "above_0": float((best > 0).mean()), "above_0_5": float((best > 0.5).mean()), "above_1": float((best > 1.0).mean()), "median": float(np.median(best))})
S["best_of_n"] = rows
(HERE / "stats2.json").write_text(json.dumps(S, indent=1))
print(json.dumps(S, indent=1))
