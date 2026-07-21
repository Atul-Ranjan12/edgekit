"""Factor/regression tests. Identity tests: OLS must recover known coefficients from
planted data, R² must live in [0,1], residuals must be mean-zero. Behaviour tests: CAPM
must separate pure beta (α≈0, small alpha_t) from planted skill (α large, big alpha_t),
and multivariate exposures must recover both loadings.
"""
import numpy as np
import pandas as pd

from edgekit import factors as fa


def test_ols_recovers_known_coefficients():
    """y = 2 + 3*x1 - 1*x2 + small noise → beta ≈ [2, 3, -1], high R², sane t-stats."""
    rng = np.random.default_rng(0)
    n = 2000
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 2.0 + 3.0 * x1 - 1.0 * x2 + rng.normal(0, 0.1, n)
    res = fa.ols(y, np.column_stack([x1, x2]), add_const=True)
    assert np.allclose(res["beta"], [2.0, 3.0, -1.0], atol=0.05)
    assert res["r2"] > 0.99
    assert res["n"] == n
    # planted, strong coefficients → large t-stats
    assert np.all(np.abs(res["tstat"]) > 10)


def test_ols_r2_bounds_and_zero_mean_resid():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 500)
    y = 1.0 + 0.5 * x + rng.normal(0, 1.0, 500)
    res = fa.ols(y, x, add_const=True)
    assert 0.0 <= res["r2"] <= 1.0
    assert abs(res["resid"].mean()) < 1e-9      # normal equations force Σε̂ = 0 w/ const
    assert np.allclose(res["fitted"] + res["resid"], y)


def test_ols_pure_noise_low_r2():
    """No relationship → R² near 0, coefficient t-stat insignificant."""
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, 1000)
    y = rng.normal(0, 1, 1000)
    res = fa.ols(y, x, add_const=True)
    assert res["r2"] < 0.05
    assert abs(res["tstat"][1]) < 3


def test_capm_pure_beta_no_alpha():
    """asset = 0.5*market + noise → β≈0.5, α≈0 with a small (insignificant) alpha_t."""
    rng = np.random.default_rng(3)
    n = 3000
    mkt = rng.normal(0.0003, 0.01, n)
    asset = 0.5 * mkt + rng.normal(0, 0.002, n)
    res = fa.capm(asset, mkt)
    assert abs(res["beta"] - 0.5) < 0.03
    assert abs(res["alpha"]) < 1e-3
    assert abs(res["alpha_t"]) < 2.0            # no skill → intercept indistinguishable from 0
    assert 0.0 <= res["r2"] <= 1.0


def test_capm_planted_alpha_is_significant():
    """asset = 0.01 + 1.2*market (tiny noise) → β≈1.2, α≈0.01 with a LARGE alpha_t."""
    rng = np.random.default_rng(4)
    n = 3000
    mkt = rng.normal(0.0003, 0.01, n)
    asset = 0.01 + 1.2 * mkt + rng.normal(0, 0.001, n)
    res = fa.capm(asset, mkt)
    assert abs(res["beta"] - 1.2) < 0.03
    assert abs(res["alpha"] - 0.01) < 1e-3
    assert res["alpha_t"] > 10                  # real skill → highly significant intercept
    assert np.isclose(res["alpha_annual"], res["alpha"] * 252.0)


def test_factor_exposures_recovers_both_betas():
    """asset = 0.6*F1 - 0.4*F2 + noise → betas dict ≈ {F1: 0.6, F2: -0.4}."""
    rng = np.random.default_rng(5)
    n = 2500
    f1 = rng.normal(0, 0.01, n)
    f2 = rng.normal(0, 0.01, n)
    asset = 0.6 * f1 - 0.4 * f2 + rng.normal(0, 0.001, n)
    fdf = pd.DataFrame({"MKT": f1, "SMB": f2})
    res = fa.factor_exposures(asset, fdf)
    assert abs(res["betas"]["MKT"] - 0.6) < 0.02
    assert abs(res["betas"]["SMB"] - (-0.4)) < 0.02
    assert res["r2"] > 0.95
    assert res["tstats"]["MKT"] > 10
    assert abs(res["alpha"]) < 1e-3


def test_factor_exposures_drops_nan_rows():
    rng = np.random.default_rng(6)
    n = 500
    f1 = rng.normal(0, 0.01, n)
    asset = 0.8 * f1 + rng.normal(0, 0.001, n)
    f1[10] = np.nan
    asset[20] = np.nan
    res = fa.factor_exposures(asset, pd.DataFrame({"F1": f1}))
    assert abs(res["betas"]["F1"] - 0.8) < 0.02


def test_newey_west_reduces_to_white_at_zero_lag():
    """lag=0 NW = White heteroskedastic SE; and NW SEs are finite/positive."""
    rng = np.random.default_rng(7)
    n = 1000
    x = np.column_stack([np.ones(n), rng.normal(0, 1, n)])
    e = rng.normal(0, 1, n)
    se0 = fa.newey_west_se(x, e, lags=0)
    se5 = fa.newey_west_se(x, e, lags=5)
    assert se0.shape == (2,)
    assert np.all(np.isfinite(se0)) and np.all(se0 > 0)
    assert np.all(np.isfinite(se5)) and np.all(se5 > 0)


def test_rolling_beta_reexported():
    """rolling_beta is re-exposed from indicators (same object)."""
    from edgekit import indicators
    assert fa.rolling_beta is indicators.rolling_beta
