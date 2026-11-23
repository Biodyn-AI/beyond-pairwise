"""Tests of the closure test (``sagmb.motifs.closure``; key ``motifs.closure_test``).

* five and six tests per triangle type, their order and their conditioning sets;
* the partial correlations against the inverse of the residual correlation matrix of the tested genes and against
  the precision matrix of the genes with the programs; z against the full matrix R^U; Heywood genes;
* the jackknife SE against a direct loop, t and p against the incomplete beta function and scipy quantiles,
  failed tests, p_max, calls and shares by hand; the Fisher-z reference; the pseudo-donor groups;
* population check: in a linear-Gaussian SEM with known programs z is 0 exactly where the pair is d-separated.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_motifs_closure.py``
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy import special, stats

from sagmb.common import rng
from sagmb.motifs import closure as C
from sagmb.sim.motifs import dsep as D


def all_triangles(p: int, n_tf: int) -> np.ndarray:
    return np.array([t for t in itertools.combinations(range(p), 3) if t[1] < n_tf])


def factor_model(label: str, p: int = 9, k: int = 2):
    """(rho, lam, psi, r^U) of a k-factor model whose residual covariance is not diagonal."""
    g = rng(label)
    load = g.normal(0.0, 0.6, (p, k))
    a = g.normal(0.0, 1.0, (p, p))
    resid = a @ a.T / p + 0.5 * np.eye(p)
    s = np.sqrt(np.diag(load @ load.T + resid))
    d = np.sqrt(np.diag(resid))
    return (load @ load.T + resid) / np.outer(s, s), load / s[:, None], (d / s) ** 2, resid / np.outer(d, d)


def test_tests_of_a_triangle():
    t = C.tests(np.array([[0, 2, 3], [1, 2, 7]]), n_tf=4)
    rows = list(zip(*(x.tolist() for x in t)))
    assert rows == [(0, 0, 2, 3, False), (0, 0, 2, 3, True), (0, 0, 3, 2, False), (0, 0, 3, 2, True),
                    (0, 2, 3, 0, False), (0, 2, 3, 0, True),
                    (1, 1, 2, 7, False), (1, 1, 7, 2, False), (1, 1, 7, 2, True), (1, 2, 7, 1, False),
                    (1, 2, 7, 1, True)]
    tri = all_triangles(9, 4)
    t = C.tests(tri, 4)
    assert np.array_equal(np.bincount(t.tri), np.where(tri[:, 2] < 4, 6, 5))
    assert np.array_equal(np.sort(np.stack([t.u, t.v, t.w], axis=1), axis=1), tri[t.tri])
    # the only pair without a test given its third node is the TF-TF pair of a two-TF triangle
    per_pair = {}
    for i, u, v, w, g in zip(*(x.tolist() for x in t)):
        per_pair.setdefault((i, u, v), []).append(g)
    assert len(per_pair) == 3 * len(tri)
    assert all(gs == ([False] if v < 4 <= tri[i, 2] else [False, True]) for (i, u, v), gs in per_pair.items())
    for bad in ([[2, 1, 3]], [[0, 5, 6]], [[1, 1, 2]]):
        with pytest.raises(ValueError):
            C.tests(np.array(bad), 4)
    none = C.tests(np.zeros((0, 3), dtype=int), 4)              # a network without a triangle
    res = C.evaluate(C.z_values(np.eye(3), np.zeros((3, 1)), np.ones(3), none), np.zeros((10, 0)), 9)
    p_max, ffl, failed = C.calls(none, res.p, 0)
    assert all(len(x) == 0 for x in (*none, *res, p_max, ffl, failed))
    assert np.isnan(C.shares(ffl, np.zeros((0, 3), dtype=int), 4, failed).share).all()


def test_partial_correlation_against_matrix_inverse():
    rho, lam, psi, ru = factor_model("test.closure.partial")
    p, k = lam.shape
    t = C.tests(all_triangles(p, 5), 5)
    r = np.tanh(C.z_values(rho, lam, psi, t))
    joint = np.block([[rho, lam], [lam.T, np.eye(k)]])          # correlation matrix of the genes and the programs
    for i, (u, v, w, g) in enumerate(zip(t.u, t.v, t.w, t.given_w)):
        genes = [u, v, w] if g else [u, v]
        for matrix, index in ((ru, genes), (joint, genes + list(range(p, p + k)))):
            prec = np.linalg.inv(matrix[np.ix_(index, index)])
            assert abs(r[i] + prec[0, 1] / np.sqrt(prec[0, 0] * prec[1, 1])) < 1e-10


def test_z_against_full_residual_matrix():
    rho, lam, psi, _ = factor_model("test.closure.full", p=12, k=3)
    t = C.tests(all_triangles(12, 6), 6)
    z32 = C.z_values(rho.astype(np.float32), lam.astype(np.float32), psi, t)
    assert z32.dtype == np.float64
    np.testing.assert_allclose(z32, C.z_values(rho, lam, psi, t), atol=1e-5)
    psi = psi.copy()
    psi[2] = 0.005                      # a Heywood gene: the clipped uniqueness is the diagonal of R^U
    full = rho - lam @ lam.T
    np.fill_diagonal(full, psi)
    full /= np.sqrt(np.outer(psi, psi))
    expect = np.empty(len(t.u))
    for i, (u, v, w, g) in enumerate(zip(t.u, t.v, t.w, t.given_w)):
        r = full[u, v]
        if g:
            ok = abs(full[u, w]) < 1 and abs(full[v, w]) < 1
            r = (r - full[u, w] * full[v, w]) / np.sqrt((1 - full[u, w] ** 2) * (1 - full[v, w] ** 2)) if ok else np.nan
        expect[i] = np.arctanh(np.clip(r, -0.999, 0.999))
    z = C.z_values(rho, lam, psi, t)
    np.testing.assert_allclose(z, expect, rtol=1e-10, atol=1e-12, equal_nan=True)
    assert np.isnan(z).any() and np.isclose(np.abs(z), np.arctanh(0.999)).any()


def test_non_finite_values_stay_non_finite():
    rho = np.array([[1.0, 0.2, 0.9], [0.2, 1.0, 0.9], [0.9, 0.9, 1.0]])
    t = C.tests(np.array([[0, 1, 2]]), 3)
    z = C.z_values(rho, np.zeros((3, 0)), np.array([1.0, 1.0, 0.25]), t)      # r^U with gene 2 is 1.8
    top = np.arctanh(0.999)
    # (0,1|F), (0,1|2,F): both factors of the denominator negative, (0,2|F) clipped, (0,2|1,F), (1,2|F), (1,2|0,F)
    np.testing.assert_allclose(z, [np.arctanh(0.2), np.nan, top, np.nan, top, np.nan], equal_nan=True)
    rho[0, 1] = rho[1, 0] = np.nan
    assert np.isnan(C.z_values(rho, np.zeros((3, 0)), np.ones(3), t)).tolist() == [True, True, False, True, False, True]
    assert np.isnan(C.z_values(rho, np.zeros((3, 0)), np.array([1.0, 1.0, 0.0]), t)[2:]).all()


def test_jackknife_se_t_and_p():
    g = rng("test.closure.jackknife")
    n_folds, m, df = 10, 40, 9
    zf, z = g.normal(0.1, 0.05, (n_folds, m)), g.normal(0.1, 0.03, m)
    se = [np.sqrt((n_folds - 1) / n_folds * sum((zf[d, j] - zf[:, j].mean()) ** 2 for d in range(n_folds)))
          for j in range(m)]
    res = C.evaluate(z, zf, df)
    np.testing.assert_allclose(res.se, se, rtol=1e-12)
    np.testing.assert_allclose(res.t, z / np.array(se), rtol=1e-12)
    # two-sided p of a t statistic by the regularised incomplete beta function, and at the 0.975 quantiles
    np.testing.assert_allclose(res.p, special.betainc(df / 2, 0.5, df / (df + res.t ** 2)), rtol=1e-10)
    for df in (9, 7):
        one = C.evaluate(np.array([stats.t.ppf(0.975, df)]), np.array([[1.0], [-1.0]]), df)      # SE = 1
        assert one.se[0] == 1.0 and abs(one.p[0] - 0.05) < 1e-9
    with pytest.raises(ValueError):
        C.evaluate(z, zf[:1], df)


def test_failed_tests_calls_and_shares():
    tri = np.array([[0, 1, 2], [0, 1, 5], [1, 2, 6], [0, 2, 7]])
    t = C.tests(tri, n_tf=3)                                    # 6 + 5 + 5 + 5 tests
    zf, z = rng("test.closure.failed").normal(0.0, 0.1, (10, 21)), np.full(21, 0.5)
    zf[:, 3] = np.arctanh(0.999)                                # every fold at the clip: zero SE
    z[7] = np.nan                                               # non-finite value
    zf[4, 9] = np.nan                                           # non-finite fold value
    res = C.evaluate(z, zf, 9)
    assert np.flatnonzero(res.failed).tolist() == [3, 7, 9] and res.se[3] == 0.0
    assert np.isnan(res.t[[3, 7, 9]]).all() and np.isfinite(res.t[~res.failed]).all()
    p_max, ffl, failed = C.calls(t, res.p, 4)
    assert failed.tolist() == [True, True, False, False] and np.isnan(p_max[:2]).all() and not ffl[:2].any()
    assert p_max[2] == res.p[11:16].max() and p_max[3] == res.p[16:].max()

    p = np.array([.001, .02, .05, .01, .03, .04] + [.001, .2, .01, .01, .01] + [.01] * 5 + [.01, np.nan, .01, .01, .01])
    p_max, ffl, failed = C.calls(t, p, 4)
    np.testing.assert_array_equal(p_max, [0.05, 0.2, 0.01, np.nan])
    assert ffl.tolist() == [True, False, True, False] and failed.tolist() == [False, False, False, True]
    assert C.calls(t, p, 4, alpha=0.3)[1].tolist() == [True, True, True, False]
    s = C.shares(ffl, tri, 3, failed)
    assert (s.n_tri.tolist(), s.n_ffl.tolist(), s.n_failed.tolist()) == ([4, 3, 1], [2, 1, 1], [1, 1, 0])
    np.testing.assert_allclose(s.share, [1 / 2, 1 / 3, 1.0])
    np.testing.assert_array_equal(C.shares(np.array([True]), tri[1:2], 3).share, [1.0, 1.0, np.nan])


def test_fisher_reference():
    z, given = np.array([0.05, -0.05, 0.0, np.nan]), np.array([False, True, True, False])
    res = C.fisher_reference(z, n=2000, k=4, given_w=given)
    se = 1 / np.sqrt(2000 - 4 - 3 - np.array([0, 1, 1, 0]))
    np.testing.assert_allclose(res.se, se, rtol=1e-15)
    np.testing.assert_allclose(res.p[:3], special.erfc(np.abs(z[:3]) / se[:3] / np.sqrt(2)), rtol=1e-12)
    assert np.isnan(res.p[3]) and res.p[2] == 1.0
    assert np.isnan(C.fisher_reference(np.array([0.1]), 8, 4, np.array([True])).p[0])       # n - k - 3 - m = 0


def test_pseudo_donor_groups():
    label = "sim.motifs.M.k03_phi000.rep000.closure_groups"
    a = C.pseudo_donor_groups(label, 2000)
    assert np.array_equal(np.bincount(a), np.full(10, 200))
    assert np.array_equal(a, C.pseudo_donor_groups(label, 2000))
    assert not np.array_equal(a, C.pseudo_donor_groups(label.replace("rep000", "rep001"), 2000))
    assert np.array_equal(a[rng(label).permutation(2000)], np.arange(2000) % 10)
    sizes = np.bincount(C.pseudo_donor_groups(label, 2003), minlength=10)
    assert sizes.sum() == 2003 and sizes.max() - sizes.min() == 1


def test_population_z_is_zero_where_d_separated():
    """x = (I - B')^-1 (Lambda f + eps) with known programs: R^U is the correlation of (I - B')^-1 eps."""
    n_tf, p = 4, 8
    arcs = np.array([[0, 1], [0, 2], [1, 2],                    # a feed-forward loop of three TFs
                     [0, 4], [3, 4], [3, 5], [3, 6], [2, 6], [1, 7], [2, 7]])
    g = rng("test.closure.population")
    b = np.zeros((p, p))
    b[arcs[:, 0], arcs[:, 1]] = g.uniform(0.4, 0.9, len(arcs)) * g.choice([-1.0, 1.0], len(arcs))
    load = np.zeros((p, 2))                                     # each gene loads on at most one program
    load[[0, 4, 5], 0], load[[2, 7], 1] = g.uniform(0.3, 0.8, 3), g.uniform(0.3, 0.8, 2)
    a = np.linalg.inv(np.eye(p) - b.T)
    cov = a @ (load @ load.T + np.eye(p)) @ a.T
    s = np.sqrt(np.diag(cov))
    rho, lam, psi = cov / np.outer(s, s), a @ load / s[:, None], np.diag(a @ a.T) / s ** 2
    tri = all_triangles(p, n_tf)
    t = C.tests(tri, n_tf)
    z = C.z_values(rho, lam, psi, t)
    truth = D.test_truths(arcs, p, t)
    assert 20 < truth.sum() < len(z) - 20
    assert np.abs(z[truth]).max() < 1e-12 and np.abs(z[~truth]).min() > 1e-3
    assert not D.triangle_null(t, truth, len(tri))[0]           # the feed-forward loop {0, 1, 2}
    # the TFs 0 and 3 are d-separated given F and connected given their common child 4: the test left out
    collider = C.Tests(np.array([0, 0]), np.array([0, 0]), np.array([3, 3]), np.array([4, 4]), np.array([False, True]))
    z = C.z_values(rho, lam, psi, collider)
    assert abs(z[0]) < 1e-12 and abs(z[1]) > 0.01
