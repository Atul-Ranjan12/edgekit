"""Risk-module tests: VaR/CVaR sign convention, closed-form Gaussian identities,
the CVaR>=VaR coherence inequality, the Cornish-Fisher fat-tail widening, and the
drawdown shape metrics against a hand-computed example.

Gaussian identities use a large N(0,1) sample so the empirical moments sit on top
of theory; tolerances are wide enough for one seed, tight enough to catch a sign
flip or a dropped factor.
"""
import numpy as np

from edgekit import risk


def _rng(seed=11):
    return np.random.default_rng(seed)


# ---- _norm_ppf against known standard-normal quantiles -------------------------


def test_norm_ppf_known_quantiles():
    assert np.isclose(risk._norm_ppf(0.05), -1.6448536, atol=1e-5)
    assert np.isclose(risk._norm_ppf(0.01), -2.3263479, atol=1e-5)
    assert np.isclose(risk._norm_ppf(0.5), 0.0, atol=1e-9)
    assert np.isclose(risk._norm_ppf(0.975), 1.959964, atol=1e-5)


# ---- historical VaR = empirical 5th-percentile loss ----------------------------


def test_historical_var_matches_empirical_quantile():
    r = _rng(1).normal(0.0, 0.02, 20000)
    var = risk.value_at_risk(r, alpha=0.05, method="historical")
    expected = -np.quantile(r, 0.05)          # positive loss
    assert var > 0
    assert np.isclose(var, expected)


# ---- gaussian VaR of N(0,1) ----------------------------------------------------


def test_gaussian_var_standard_normal():
    r = _rng(2).standard_normal(500000)
    v05 = risk.value_at_risk(r, alpha=0.05, method="gaussian")
    v01 = risk.value_at_risk(r, alpha=0.01, method="gaussian")
    assert v05 > 0 and v01 > 0
    assert np.isclose(v05, 1.645, atol=0.02)
    assert np.isclose(v01, 2.326, atol=0.02)


def test_gaussian_es_standard_normal():
    r = _rng(3).standard_normal(500000)
    es = risk.expected_shortfall(r, alpha=0.05, method="gaussian")
    assert np.isclose(es, 2.063, atol=0.02)   # phi(z)/alpha for N(0,1)


# ---- CVaR >= VaR (coherence) ---------------------------------------------------


def test_cvar_ge_var_all_methods():
    r = _rng(4).standard_normal(50000) * 0.03 - 0.001
    for method in ("historical", "gaussian"):
        var = risk.value_at_risk(r, alpha=0.05, method=method)
        es = risk.expected_shortfall(r, alpha=0.05, method=method)
        assert es >= var, method


def test_cvar_alias_and_var_cvar_dict():
    r = _rng(5).standard_normal(10000) * 0.02
    assert risk.cvar is risk.expected_shortfall
    d = risk.var_cvar(r, alpha=0.05, method="historical")
    assert set(d) == {"var", "cvar"}
    assert d["cvar"] >= d["var"] > 0


# ---- Cornish-Fisher widens the tail for skewed/fat data ------------------------


def test_cornish_fisher_gt_gaussian_negative_skew_fat_tails():
    rng = _rng(6)
    # negatively-skewed, fat-tailed: t-noise minus a squared (one-sided) shock
    t = rng.standard_t(4, 40000) * 0.01
    shock = rng.standard_normal(40000) ** 2 * 0.01
    r = t - shock                              # heavy negative skew + excess kurtosis
    assert risk._skew(r) < -0.3
    assert risk._excess_kurtosis(r) > 1.0
    v_g = risk.value_at_risk(r, alpha=0.05, method="gaussian")
    v_cf = risk.value_at_risk(r, alpha=0.05, method="cornish_fisher")
    assert v_cf > v_g


# ---- drawdown series & ulcer ---------------------------------------------------


def test_drawdown_series_hand_computed():
    eq = np.array([100.0, 110.0, 88.0, 121.0, 100.0])
    dd = risk.drawdown_series(eq)
    #   peaks:  100, 110, 110, 121, 121
    #   dd:       0,   0, 0.2,   0, 21/121
    expected = np.array([0.0, 0.0, 0.2, 0.0, 21.0 / 121.0])
    assert dd.shape == eq.shape
    assert np.all(dd >= 0.0)
    assert np.allclose(dd, expected)


def test_ulcer_index_nonneg_and_zero_when_monotone():
    assert risk.ulcer_index(np.array([1.0, 2.0, 3.0, 4.0])) == 0.0
    ui = risk.ulcer_index(np.array([100.0, 110.0, 88.0, 121.0, 100.0]))
    assert ui >= 0.0
    dd = risk.drawdown_series(np.array([100.0, 110.0, 88.0, 121.0, 100.0]))
    assert np.isclose(ui, np.sqrt((dd ** 2).mean()))


# ---- tail ratio ----------------------------------------------------------------


def test_tail_ratio_symmetric_and_skewed():
    sym = _rng(7).standard_normal(100000)
    assert np.isclose(risk.tail_ratio(sym, q=0.05), 1.0, atol=0.05)
    # fatter right tail -> ratio > 1
    r = _rng(8).standard_normal(100000)
    r[r > 0] *= 2.0
    assert risk.tail_ratio(r, q=0.05) > 1.5
