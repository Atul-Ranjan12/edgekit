"""Cloud-safe model export: serialise a fitted HistGradientBoosting meta-label to a
plain tree-array string, and generate pure-Python / pure-C# inference for a cBot.

Why: a cTrader cloud cBot cannot import sklearn (no HTTP, version-locked runtime).
So we freeze the model to a string of decision-tree node arrays and re-implement the
forward pass in one language-agnostic loop — inference then needs *nothing* but the
string. This module's :func:`tree_predict_proba` is that reference forward pass; the
round-trip (sklearn ``predict_proba`` == :func:`tree_predict_proba`) is the guarantee.

Blob format (ported from research/export_breakout_models.py):
    "<baseline>#<tree>|<tree>..."   tree = "<node>;<node>..."
    node = "feat,thr,left,right,isleaf,missleft,value"
Probability of class 1 = sigmoid(baseline + sum of hit-leaf values).
"""
from __future__ import annotations

import math

import numpy as np

from .metrics import safe_auc

THRESHOLD = 0.55        # meta-label take/skip default (breakout research)


def _g(x) -> str:
    """Shortest string that round-trips the float EXACTLY (Python ``repr``).

    Exactness matters: HistGBM split thresholds are actual data values (bin edge =
    max of the left bin), so a sample equal to a threshold routes left under ``<=``.
    Any lossy rounding would flip such boundary samples and break sklearn parity.
    """
    return repr(float(x))


def _unwrap(clf):
    return getattr(clf, "estimator", clf)


def export_trees(clf) -> str:
    """Serialise a fitted ``HistGradientBoostingClassifier`` to the tree-array blob.

    Reads sklearn's private ``_baseline_prediction`` / ``_predictors`` node arrays;
    for binary classification each boosting iteration contributes one tree. The
    resulting string is self-describing and needs no sklearn to evaluate.
    """
    clf = _unwrap(clf)
    if not hasattr(clf, "_predictors"):
        raise TypeError("export_trees expects a fitted HistGradientBoosting* estimator "
                        f"(no _predictors on {type(clf).__name__})")
    base = float(np.ravel(clf._baseline_prediction)[0])
    trees = []
    for it in clf._predictors:
        nd = it[0].nodes                     # binary: one predictor per iteration
        nodes = [",".join([str(int(nd[k]["feature_idx"])), _g(nd[k]["num_threshold"]),
                           str(int(nd[k]["left"])), str(int(nd[k]["right"])),
                           "1" if nd[k]["is_leaf"] else "0",
                           "1" if nd[k]["missing_go_to_left"] else "0",
                           _g(nd[k]["value"])]) for k in range(len(nd))]
        trees.append(";".join(nodes))
    return f"{_g(base)}#" + "|".join(trees)


# --- pure-python inference (the reference forward pass) ----------------------

def parse_trees(blob: str):
    """Parse a blob into ``(baseline, trees)`` where each tree is a list of node
    tuples ``(feat, thr, left, right, is_leaf, miss_left, value)``."""
    base_s, _, rest = blob.partition("#")
    baseline = float(base_s)
    trees = []
    for ts in rest.split("|"):
        nodes = []
        for ns in ts.split(";"):
            f = ns.split(",")
            nodes.append((int(f[0]), float(f[1]), int(f[2]), int(f[3]),
                          f[4] == "1", f[5] == "1", float(f[6])))
        trees.append(nodes)
    return baseline, trees


def _raw_one(baseline, trees, x) -> float:
    raw = baseline
    for nodes in trees:
        i = 0
        while not nodes[i][4]:                       # while not leaf
            feat, thr, left, right, _leaf, miss_left, _val = nodes[i]
            xv = x[feat]
            if xv != xv:                             # NaN -> configured side
                i = left if miss_left else right
            else:
                i = left if xv <= thr else right     # sklearn split: x <= thr goes left
        raw += nodes[i][6]
    return raw


def tree_predict_proba(blob: str, X) -> np.ndarray:
    """P(class 1) for each row of ``X`` from a blob — pure python, no sklearn.

    This is the exact function a cBot re-implements; it must match sklearn's
    ``predict_proba`` to floating tolerance (see the round-trip test)."""
    baseline, trees = parse_trees(blob)
    X = np.asarray(X, dtype=float)
    out = np.empty(len(X), dtype=float)
    for r in range(len(X)):
        raw = _raw_one(baseline, trees, X[r])
        out[r] = 1.0 / (1.0 + math.exp(-raw))
    return out


# --- meta-labeler ------------------------------------------------------------

class MetaLabeler:
    """A frozen meta-label: take a trade only when P(win) >= ``threshold`` (0.55).

    Built either from a fitted estimator (``clf=``, exported immediately) or a raw
    ``blob=``. Carries no sklearn dependency once constructed, so the same object
    scores identically in research and in the exported cBot.
    """

    def __init__(self, blob: str | None = None, clf=None, threshold: float = THRESHOLD,
                 feature_names: list[str] | None = None):
        if blob is None and clf is None:
            raise ValueError("MetaLabeler needs either a blob or a fitted clf")
        self.blob = blob if blob is not None else export_trees(clf)
        self.threshold = threshold
        self.feature_names = feature_names

    def proba(self, X) -> np.ndarray:
        return tree_predict_proba(self.blob, X)

    def take(self, X) -> np.ndarray:
        """Boolean take/skip decision at the threshold."""
        return self.proba(X) >= self.threshold


# --- code generation ---------------------------------------------------------

def _as_models(models) -> dict[str, str]:
    return {"model": models} if isinstance(models, str) else dict(models)


def emit_python(models, feature_names: list[str] | None = None,
                threshold: float = THRESHOLD) -> str:
    """Generate a self-contained pure-Python inference module (no numpy/sklearn).

    ``models`` is a blob string or ``{name: blob}``. The output defines ``BLOBS``,
    ``THRESHOLD``, ``FEATURES`` and ``predict(name, x)`` / ``take(name, x)`` — valid,
    importable python that a script or cloud-python cBot can drop in verbatim.
    """
    models = _as_models(models)
    feats = feature_names or []
    lines = [
        '"""AUTO-GENERATED by edgekit.ml.export — do not edit by hand.',
        'Pure-python HistGBM meta-label inference (no numpy/sklearn required)."""',
        "import math",
        "",
        f"THRESHOLD = {threshold!r}",
        f"FEATURES = {feats!r}",
        "BLOBS = {",
    ]
    for name, blob in models.items():
        lines.append(f"    {name!r}: {blob!r},")
    lines += [
        "}",
        "",
        "",
        "def _parse(blob):",
        "    base, _, rest = blob.partition('#')",
        "    trees = []",
        "    for ts in rest.split('|'):",
        "        nodes = []",
        "        for ns in ts.split(';'):",
        "            f = ns.split(',')",
        "            nodes.append((int(f[0]), float(f[1]), int(f[2]), int(f[3]),",
        "                          f[4] == '1', f[5] == '1', float(f[6])))",
        "        trees.append(nodes)",
        "    return float(base), trees",
        "",
        "",
        "def predict(name, x):",
        "    baseline, trees = _parse(BLOBS[name])",
        "    raw = baseline",
        "    for nodes in trees:",
        "        i = 0",
        "        while not nodes[i][4]:",
        "            feat, thr, left, right, _leaf, miss_left, _val = nodes[i]",
        "            xv = x[feat]",
        "            if xv != xv:",
        "                i = left if miss_left else right",
        "            else:",
        "                i = left if xv <= thr else right",
        "        raw += nodes[i][6]",
        "    return 1.0 / (1.0 + math.exp(-raw))",
        "",
        "",
        "def take(name, x):",
        "    return predict(name, x) >= THRESHOLD",
        "",
    ]
    return "\n".join(lines)


def emit_csharp(models, feature_names: list[str] | None = None,
                threshold: float = THRESHOLD, class_name: str = "Models",
                namespace: str = "cAlgo.Robots") -> str:
    """Generate a C# static class embedding the blob(s) + pure-C# tree inference.

    Long blobs are chunked into concatenated string literals (C# has a literal-length
    limit). Emits ``Predict(name, x)`` returning sigmoid(baseline + leaf sum) and a
    ``Threshold`` const — the cloud-safe forward pass for a cTrader cBot.
    """
    models = _as_models(models)
    feats = ",".join(feature_names or [])
    L = [
        "// AUTO-GENERATED by edgekit.ml.export — do not edit by hand.",
        "// Embedded HistGBM meta-labels. Pure-C# tree inference (cloud-safe).",
        '// Blob: "<baseline>#<tree>|..."  tree="node;node"  node="feat,thr,left,right,isleaf,missleft,value".',
        "using System;",
        "using System.Collections.Generic;",
        "using System.Globalization;",
        f"namespace {namespace}",
        "{",
        f"    public static class {class_name}",
        "    {",
        f'        public const string Features = "{feats}";',
        f"        public const double Threshold = {threshold:.6g};",
    ]
    for name, blob in models.items():
        L.append(f"        public const string {name} =")
        parts = [blob[i:i + 12000] for i in range(0, len(blob), 12000)]
        for j, p in enumerate(parts):
            L.append(f'            "{p}"' + (";" if j == len(parts) - 1 else " +"))
    L += [
        "        public static string Get(string name)",
        "        {",
        "            switch (name)",
        "            {",
    ]
    for name in models:
        L.append(f'                case "{name}": return {name};')
    L += [
        "                default: return null;",
        "            }",
        "        }",
        "        public static double Predict(string name, double[] x)",
        "        {",
        "            var inv = CultureInfo.InvariantCulture;",
        "            string blob = Get(name);",
        "            int hash = blob.IndexOf('#');",
        "            double raw = double.Parse(blob.Substring(0, hash), inv);",
        "            foreach (var ts in blob.Substring(hash + 1).Split('|'))",
        "            {",
        "                var ns = ts.Split(';');",
        "                int i = 0;",
        "                while (true)",
        "                {",
        "                    var f = ns[i].Split(',');",
        '                    bool leaf = f[4] == "1";',
        "                    if (leaf) { raw += double.Parse(f[6], inv); break; }",
        "                    double xv = x[int.Parse(f[0], inv)];",
        "                    double thr = double.Parse(f[1], inv);",
        "                    int left = int.Parse(f[2], inv), right = int.Parse(f[3], inv);",
        '                    bool missLeft = f[5] == "1";',
        "                    i = double.IsNaN(xv) ? (missLeft ? left : right)",
        "                                         : (xv <= thr ? left : right);",
        "                }",
        "            }",
        "            return 1.0 / (1.0 + Math.Exp(-raw));",
        "        }",
        "    }",
        "}",
    ]
    return "\n".join(L)


# --- null gate ---------------------------------------------------------------

def shuffle_label_gate(make_model_fn, X, y, r=None, n: int = 10,
                       test_frac: float = 0.3, seed: int = 0) -> dict:
    """Leakage null test: permute the labels, refit, and confirm the model learns
    nothing (OOS AUC ~ 0.5, EV ~ costs). A pipeline that scores high on *shuffled*
    labels has a leak — this is the tripwire.

    ``make_model_fn`` returns a fresh estimator with ``fit(X, y)`` /
    ``predict_proba(X)``. Returns mean OOS AUC (and EV if ``r`` given) across ``n``
    shuffles.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    N = len(y)
    cut = int(N * (1 - test_frac))
    aucs, evs = [], []
    for _ in range(n):
        yp = rng.permutation(y)
        m = make_model_fn()
        m.fit(X[:cut], yp[:cut])
        p = np.asarray(m.predict_proba(X[cut:]), dtype=float)
        aucs.append(safe_auc(yp[cut:], p))
        if r is not None:
            take = p > 0.5
            evs.append(float(np.mean(np.asarray(r, float)[cut:][take])) if take.any() else 0.0)
    return {
        "mean_auc": float(np.nanmean(aucs)),
        "aucs": aucs,
        "mean_ev": float(np.nanmean(evs)) if evs else None,
    }
