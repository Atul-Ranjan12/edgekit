"""EVT tests: GPD-PWM shape recovery on a known Pareto tail (xi = 1/alpha), the
POT VaR/ES ordering and its fat-tail advantage over the Gaussian estimator on
t(3) data, and the Hill estimator recovering the Pareto exponent.

All samples are seeded and large enough that the anchors are stable but the
tolerances would still catch a sign flip, a swapped PWM weight, or an alpha/xi
reciprocal mix-up.
"""
import numpy as np
import pytest

from edgekit import risk


def _rng(seed=11):
    return np.random.default_rng(seed)


# ---- gpd_fit: Pareto(alpha=3) losses => xi ~ 1/3 -------------------------------


def test_gpd_fit_recovers_pareto_shape():
    losses = _rng(1).pareto(3.0, 60000) + 1.0        # Pareto(xm=1, alpha=3): xi = 1/3
    fit = risk.gpd_fit(losses, q=0.95)
    assert set(fit) == {"xi", "beta", "threshold", "n_exceed"}
    assert np.isclose(fit["xi"], 1.0 / 3.0, atol=0.08)
    assert fit["beta"] > 0
    assert np.isclose(fit["threshold"], np.quantile(losses, 0.95))
    assert fit["n_exceed"] == int((losses > fit["threshold"]).sum())


def test_gpd_fit_exponential_tail_has_xi_near_zero():
    losses = _rng(2).exponential(0.02, 60000)        # exponential parent: xi = 0
    fit = risk.gpd_fit(losses, q=0.95)
    assert abs(fit["xi"]) < 0.08


def test_gpd_fit_rejects_too_few_exceedances():
    with pytest.raises(ValueError):
        risk.gpd_fit(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), q=0.95)


# ---- evt_var_es: ordering, positivity, fat tail beats gaussian -----------------


def test_evt_var_es_ordering_and_positivity():
    r = _rng(3).standard_t(3, 50000) * 0.01
    var, es = risk.evt_var_es(r, alpha=0.01, q=0.95)
    assert es > var > 0


def test_evt_var_exceeds_gaussian_var_on_fat_tails():
    # t(3): true 1% quantile is 4.54*scale, a Gaussian fit says ~4.03*scale.
    r = _rng(4).standard_t(3, 50000) * 0.01
    var_evt, _ = risk.evt_var_es(r, alpha=0.01, q=0.95)
    var_gauss = risk.value_at_risk(r, alpha=0.01, method="gaussian")
    assert var_evt > var_gauss


def test_evt_var_es_rejects_alpha_inside_the_sample():
    r = _rng(5).standard_normal(5000) * 0.01
    with pytest.raises(ValueError):
        risk.evt_var_es(r, alpha=0.10, q=0.95)       # alpha not beyond the threshold


# ---- hill: Pareto exponent recovered within ~25% -------------------------------


def test_hill_recovers_pareto_alpha():
    losses = _rng(6).pareto(3.0, 60000) + 1.0
    alpha_hat = risk.hill(losses)
    assert abs(alpha_hat - 3.0) / 3.0 < 0.25


def test_hill_explicit_k_and_guards():
    losses = _rng(7).pareto(3.0, 60000) + 1.0
    alpha_hat = risk.hill(losses, k=500)
    assert abs(alpha_hat - 3.0) / 3.0 < 0.25
    with pytest.raises(ValueError):
        risk.hill(np.array([1.0, 2.0]))              # too few positive losses
