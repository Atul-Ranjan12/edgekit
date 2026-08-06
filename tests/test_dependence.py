"""Dependence-module tests: the t-CDF against exact analytic values (Cauchy,
normal limit), copula fit on independent data recovering near-identity
correlation, tau->rho inversion on strongly dependent data, sample_copula
uniform margins and rank-correlation round-trip, t-copula tail dependence
beating the gaussian's, and the MST structural invariants (N-1 edges, spanning,
perfect-correlation edge picked up).

Everything is seeded through np.random.default_rng and sized to run fast while
keeping the empirical assertions well clear of their tolerances.
"""
import numpy as np
import pandas as pd

from edgekit import dependence
from edgekit.dependence import (
    Copula,
    corr_mst,
    fit_copula,
    kendall_matrix,
    sample_copula,
    spearman_matrix,
    tail_dependence,
)


def _rng(seed=11):
    return np.random.default_rng(seed)


# ---- _t_cdf against exact values -----------------------------------------------


def test_t_cdf_exact_cauchy_and_symmetry():
    # df=1 is Cauchy: F(t) = 1/2 + arctan(t)/pi
    for t in (-3.0, -1.0, 0.0, 0.5, 1.0, 4.0):
        expected = 0.5 + np.arctan(t) / np.pi
        assert np.isclose(dependence._t_cdf(t, 1.0), expected, atol=1e-9)
    # symmetry: F(-t) = 1 - F(t)
    assert np.isclose(dependence._t_cdf(-1.7, 5.0), 1.0 - dependence._t_cdf(1.7, 5.0), atol=1e-12)


def test_t_cdf_normal_limit_and_array_shape():
    # large df -> standard normal CDF
    assert np.isclose(dependence._t_cdf(1.959964, 1e6), 0.975, atol=1e-4)
    assert np.isclose(dependence._t_cdf(0.0, 7.0), 0.5, atol=1e-12)
    arr = dependence._t_cdf(np.array([[-1.0, 0.0], [1.0, 2.0]]), 4.0)
    assert arr.shape == (2, 2)
    assert np.all((arr > 0) & (arr < 1))
    assert np.all(np.diff(arr.ravel()) > 0)  # monotone in t


# ---- rank matrices --------------------------------------------------------------


def test_rank_matrices_shape_diag_symmetry():
    rng = _rng(1)
    df = pd.DataFrame(rng.standard_normal((300, 3)), columns=["a", "b", "c"])
    for mat in (kendall_matrix(df), spearman_matrix(df)):
        assert list(mat.columns) == ["a", "b", "c"]
        assert np.allclose(np.diag(mat.to_numpy()), 1.0)
        assert np.allclose(mat.to_numpy(), mat.to_numpy().T)


# ---- fit_copula -----------------------------------------------------------------


def test_fit_copula_independent_near_identity():
    rng = _rng(2)
    df = pd.DataFrame(rng.standard_normal((2000, 3)), columns=["a", "b", "c"])
    cop = fit_copula(df)
    assert isinstance(cop, Copula)
    assert cop.family == "gaussian"
    off = cop.corr.to_numpy() - np.eye(3)
    assert np.allclose(np.diag(cop.corr.to_numpy()), 1.0)
    assert np.max(np.abs(off)) < 0.08  # near-identity for independent data


def test_fit_copula_recovers_strong_dependence():
    rng = _rng(3)
    z = rng.standard_normal(3000)
    df = pd.DataFrame({"a": z + 0.3 * rng.standard_normal(3000),
                       "b": z + 0.3 * rng.standard_normal(3000)})
    cop = fit_copula(df, family="t", df=4.0)
    assert cop.family == "t" and cop.df == 4.0
    # true gaussian rho ~= 1/1.09 ~= 0.917; tau-inversion should land close
    assert cop.corr.loc["a", "b"] > 0.85
    # matrix must be a valid correlation (PSD)
    assert np.linalg.eigvalsh(cop.corr.to_numpy()).min() > 0


def test_fit_copula_rejects_unknown_family():
    df = pd.DataFrame(_rng(4).standard_normal((50, 2)), columns=["a", "b"])
    try:
        fit_copula(df, family="clayton")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


# ---- sample_copula --------------------------------------------------------------


def test_sample_copula_uniform_margins_and_roundtrip():
    rng = _rng(5)
    corr = pd.DataFrame([[1.0, 0.6], [0.6, 1.0]], index=["a", "b"], columns=["a", "b"])
    u = sample_copula(Copula("gaussian", corr, 5.0), 4000, rng=rng)
    assert list(u.columns) == ["a", "b"]
    assert u.shape == (4000, 2)
    vals = u.to_numpy()
    assert np.all((vals > 0) & (vals < 1))
    # margins uniform: mean 1/2, var 1/12
    assert np.allclose(vals.mean(axis=0), 0.5, atol=0.03)
    assert np.allclose(vals.var(axis=0), 1.0 / 12.0, atol=0.01)
    # dependence round-trip: refit the copula from the sampled uniforms
    refit = fit_copula(u)
    assert np.isclose(refit.corr.loc["a", "b"], 0.6, atol=0.06)


def test_sample_copula_deterministic_default_rng():
    corr = pd.DataFrame(np.eye(2), index=["a", "b"], columns=["a", "b"])
    u1 = sample_copula(Copula("gaussian", corr, 5.0), 100)
    u2 = sample_copula(Copula("gaussian", corr, 5.0), 100)
    assert np.allclose(u1.to_numpy(), u2.to_numpy())  # bootstrap_rng default seed


def test_t_copula_tail_dependence_beats_gaussian():
    corr = pd.DataFrame([[1.0, 0.7], [0.7, 1.0]], index=["a", "b"], columns=["a", "b"])
    n = 20000
    ug = sample_copula(Copula("gaussian", corr, 5.0), n, rng=_rng(6))
    ut = sample_copula(Copula("t", corr, 3.0), n, rng=_rng(6))
    td_g = tail_dependence(ug["a"], ug["b"], q=0.05)
    td_t = tail_dependence(ut["a"], ut["b"], q=0.05)
    # the shared chi-square shock makes joint extremes far more likely
    assert td_t["lower"] > td_g["lower"]
    assert td_t["upper"] > td_g["upper"]
    assert td_t["lower"] > 0.35  # t(df=3, rho=0.7) has strong tail dependence


# ---- tail_dependence ------------------------------------------------------------


def test_tail_dependence_comonotone_and_independent():
    rng = _rng(7)
    x = rng.standard_normal(5000)
    td_same = tail_dependence(x, 2.0 * x + 1.0, q=0.05)  # perfect monotone dependence
    assert td_same["lower"] > 0.95 and td_same["upper"] > 0.95
    y = rng.standard_normal(5000)
    td_ind = tail_dependence(x, y, q=0.05)
    assert td_ind["lower"] < 0.2 and td_ind["upper"] < 0.2
    assert set(td_ind) == {"lower", "upper"}


# ---- corr_mst -------------------------------------------------------------------


def test_corr_mst_structure():
    rng = _rng(8)
    z = rng.standard_normal(500)
    df = pd.DataFrame({
        "a": z + 0.1 * rng.standard_normal(500),
        "b": z + 0.1 * rng.standard_normal(500),     # a-b nearly identical
        "c": rng.standard_normal(500),
        "d": rng.standard_normal(500),
        "e": rng.standard_normal(500),
    })
    edges = corr_mst(df)
    assert len(edges) == len(df.columns) - 1        # N-1 edges
    nodes = {n for e in edges for n in e[:2]}
    assert nodes == set(df.columns)                  # spanning
    # the near-perfect pair must be directly linked, with high rho on that edge
    linked = {frozenset(e[:2]): e[2] for e in edges}
    assert frozenset(("a", "b")) in linked
    assert linked[frozenset(("a", "b"))] > 0.9


def test_corr_mst_trivial_sizes():
    rng = _rng(9)
    one = pd.DataFrame({"a": rng.standard_normal(50)})
    assert corr_mst(one) == []
    two = pd.DataFrame(rng.standard_normal((50, 2)), columns=["a", "b"])
    edges = corr_mst(two)
    assert len(edges) == 1 and set(edges[0][:2]) == {"a", "b"}
