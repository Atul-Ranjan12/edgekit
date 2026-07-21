"""edgekit.ml tests.

The load-bearing guarantees:
  1. purged walk-forward NEVER leaks a train label's outcome past the embargo into
     the test window (the whole point of López de Prado purging);
  2. the cloud-safe tree export round-trips — our pure-python forward pass matches
     sklearn's ``predict_proba`` to float tolerance (proves a cBot will agree);
  3. triple-barrier labels behave (trend -> longs win more; both-touched = loss);
  4. the meta-label threshold and the model factory's lazy-import guard.
"""
import math

import numpy as np
import pandas as pd
import pytest

from edgekit import ml
from edgekit.ml import (
    LabelConfig,
    MetaLabeler,
    WalkForwardConfig,
    make_model,
    triple_barrier,
    walk_forward_windows,
)
from edgekit.ml.splits import PurgedKFold


# --------------------------------------------------------------------------- #
# 1. Leakage prevention — the most important test.
# --------------------------------------------------------------------------- #
def _synthetic_labels(seed=0):
    rng = np.random.default_rng(seed)
    entries = pd.date_range("2022-01-01", periods=24 * 90, freq="1h")
    horizons = rng.integers(1, 7, len(entries))          # 1..6h barrier horizons
    exits = entries + pd.to_timedelta(horizons, unit="h")
    return pd.DataFrame({"entry_time": entries, "exit_time": exits})


def test_walk_forward_purges_no_leak():
    """Every train label's exit_time must land at or before (test_start - embargo);
    no outcome from training may be resolved inside the embargo or test window."""
    labels = _synthetic_labels()
    wf = WalkForwardConfig(train_days=7, test_hours=8, embargo_hours=6,
                           dev_lookback_days=0)
    windows = list(walk_forward_windows(labels, wf))
    assert windows, "expected at least one walk-forward window"
    embargo = pd.Timedelta(hours=6)
    for w in windows:
        tr = labels.iloc[w["train_pos"]]
        te = labels.iloc[w["test_pos"]]
        t0 = w["t0"]
        assert len(tr) and len(te)
        # THE GUARANTEE: no train label resolves past the embargo boundary.
        assert tr["exit_time"].max() <= t0 - embargo
        # test entries live strictly in the test block, after the embargo gap.
        assert te["entry_time"].min() >= t0
        assert te["entry_time"].max() < w["t1"]
        # and the embargo gap is real: last train entry precedes t0 - embargo.
        assert tr["entry_time"].max() < t0 - embargo


def test_purged_kfold_no_horizon_overlap():
    """PurgedKFold train labels never overlap the validation fold's time span."""
    labels = _synthetic_labels(seed=1)
    pk = PurgedKFold(n_splits=4, embargo_frac=0.02)
    folds = list(pk.split(labels))
    assert folds
    for train, val in folds:
        v_start = labels["entry_time"].iloc[val].min()
        v_end = labels["entry_time"].iloc[val].max()
        tr = labels.iloc[train]
        overlap = (tr["exit_time"] >= v_start) & (tr["entry_time"] <= v_end)
        assert not overlap.any(), "a train label's horizon overlaps the val fold"


# --------------------------------------------------------------------------- #
# 2. Triple-barrier labelling behaviour.
# --------------------------------------------------------------------------- #
def _uptrend(n=600, seed=3):
    rng = np.random.default_rng(seed)
    close = 100 + np.linspace(0, 60, n) + np.cumsum(rng.normal(0, 0.2, n))
    idx = pd.date_range("2022-01-01", periods=n, freq="1h")
    wig = np.abs(rng.normal(0, 0.3, n))
    high = close + wig
    low = close - wig
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def test_triple_barrier_uptrend_longs_win_more():
    df = _uptrend()
    cand = np.zeros(len(df), dtype=bool)
    cand[::5] = True
    cfg = LabelConfig(rr=1.0, stop_atr_mult=1.0, atr_period=14, horizon_bars=40)
    lab = triple_barrier(df, cand, cfg)
    long_wr = lab.loc[lab["dir"] == 1, "y"].mean()
    short_wr = lab.loc[lab["dir"] == -1, "y"].mean()
    assert long_wr > short_wr, f"uptrend should favour longs ({long_wr:.2f} vs {short_wr:.2f})"


def test_triple_barrier_both_touched_is_loss():
    """A bar touching BOTH barriers is pessimistically labelled a stop-out (y=0)."""
    n = 25
    o = np.full(n, 100.0)
    h = np.full(n, 100.2)
    l = np.full(n, 99.8)
    c = np.full(n, 100.0)
    e = 21                                           # entry bar (= candidate 20 + 1)
    h[e] = 105.0                                     # straddles tp (102) and sl (99)
    l[e] = 95.0
    idx = pd.date_range("2022-01-01", periods=n, freq="1h")
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)
    cand = np.zeros(n, dtype=bool)
    cand[20] = True
    cfg = LabelConfig(rr=2.0, min_stop=1.0, max_stop=1.0, horizon_bars=5)  # fixed stop=1
    lab = triple_barrier(df, cand, cfg, both_directions=True)
    lg = lab[lab["dir"] == 1].iloc[0]
    assert lg["outcome"] == "sl" and lg["y"] == 0


# --------------------------------------------------------------------------- #
# 3. Meta-label threshold (no sklearn needed).
# --------------------------------------------------------------------------- #
def test_metalabeler_threshold():
    # one tree: split on feature 0; left leaf +0.5 (p=0.62>=.55), right leaf -0.5 (p=.38)
    blob = "0#0,0,1,2,0,1,0;0,0,0,0,1,0,0.5;0,0,0,0,1,0,-0.5"
    ml_ = MetaLabeler(blob=blob, threshold=0.55)
    X = [[-1.0], [1.0]]                              # -1 -> left(take), +1 -> right(skip)
    p = ml_.proba(X)
    assert p[0] == pytest.approx(1 / (1 + math.exp(-0.5)), abs=1e-9)
    assert p[1] == pytest.approx(1 / (1 + math.exp(0.5)), abs=1e-9)
    assert list(ml_.take(X)) == [True, False]


# --------------------------------------------------------------------------- #
# 4. Model factory lazy-import guard.
# --------------------------------------------------------------------------- #
def test_make_model_unknown_raises():
    with pytest.raises(ValueError):
        make_model("does_not_exist")


def test_make_model_xgb_without_dep():
    pytest.importorskip  # noqa: B018 - just ensuring pytest is present
    try:
        import xgboost  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="xgboost"):
            make_model("xgb")
    else:
        m = make_model("xgb", params={"n_estimators": 10})
        assert hasattr(m, "predict_proba")


def test_make_model_hgb_fits():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    m = make_model("hgb", params={"max_iter": 30})
    m.fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (300,) and (0 <= p).all() and (p <= 1).all()


# --------------------------------------------------------------------------- #
# 5. Tree export round-trip — the cloud-safe guarantee (needs sklearn).
# --------------------------------------------------------------------------- #
def test_tree_export_roundtrip_parity():
    pytest.importorskip("sklearn")
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(7)
    X = rng.normal(size=(500, 5))
    y = ((X[:, 0] + 0.5 * X[:, 2] - X[:, 3]) > 0).astype(int)
    clf = HistGradientBoostingClassifier(max_depth=3, max_iter=40, learning_rate=0.1,
                                         random_state=0).fit(X, y)
    blob = ml.export_trees(clf)
    p_sk = clf.predict_proba(X)[:, 1]
    p_pp = ml.tree_predict_proba(blob, X)
    assert np.max(np.abs(p_sk - p_pp)) < 1e-6, "pure-python inference must match sklearn"

    # MetaLabeler built from the fitted clf agrees with the blob path.
    ml_ = MetaLabeler(clf=clf, threshold=0.55)
    assert np.array_equal(ml_.take(X), p_pp >= 0.55)


def test_emit_python_is_valid_and_matches():
    pytest.importorskip("sklearn")
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(int)
    clf = HistGradientBoostingClassifier(max_depth=2, max_iter=15, random_state=0).fit(X, y)
    blob = ml.export_trees(clf)

    src = ml.emit_python({"m": blob}, feature_names=["a", "b", "c"])
    ns: dict = {}
    exec(compile(src, "<emit_python>", "exec"), ns)     # must be valid python
    got = np.array([ns["predict"]("m", list(row)) for row in X])
    assert np.max(np.abs(got - ml.tree_predict_proba(blob, X))) < 1e-9

    cs = ml.emit_csharp({"m": blob}, feature_names=["a", "b", "c"])
    assert isinstance(cs, str) and len(cs) > 0 and "public static double Predict" in cs


def test_shuffle_label_gate_is_chance():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(2)
    X = rng.normal(size=(400, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)           # real signal...
    # ...but on SHUFFLED labels the model must learn nothing (AUC ~ 0.5).
    res = ml.shuffle_label_gate(lambda: make_model("hgb", params={"max_iter": 25}),
                                X, y, n=4, seed=0)
    assert 0.35 < res["mean_auc"] < 0.65
