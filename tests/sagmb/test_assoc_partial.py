"""Tests of ``sagmb.assoc.partial``: the natural cubic spline basis and the (weighted) residualisation.

The column space of the basis is compared with patsy's natural cubic regression spline and with the natural
interpolating splines of scipy at the same knots (fitted values of a regression, never coefficients); the
residuals with ``numpy.linalg.lstsq`` on a design built here from the patsy basis, with and without weights.
"""
from __future__ import annotations

import numpy as np
import patsy
import pytest
from scipy.interpolate import CubicSpline

from sagmb.assoc import partial as pt


def _fitted(X, y, w=None):
    """Fitted values of the (weighted) least-squares regression of y on X."""
    s = np.ones(len(y)) if w is None else np.sqrt(w)
    return X @ np.linalg.lstsq(X * s[:, None], y * s, rcond=None)[0]


def _cr(x, k=None):
    """The patsy basis of the natural cubic spline of x with the knots k (minimum, tertiles and maximum by
    default); its columns sum to 1, so the constant is in their span."""
    if k is None:
        k = [x.min(), *np.quantile(x, [1 / 3, 2 / 3]), x.max()]
    return np.asarray(patsy.cr(x, knots=list(k[1:-1]), lower_bound=k[0], upper_bound=k[-1]))


def _reference_design(n, fixed_cov=None, half_cov=None):
    cols = [np.ones((n, 1))]
    for cov in (fixed_cov, half_cov):
        if cov is not None:
            cov = cov[:, None] if cov.ndim == 1 else cov
            cols.extend(_cr(cov[:, j]) for j in range(cov.shape[1]))
    return np.hstack(cols)


def _structure(rng, n=400, n_t=40, n_g=80):
    tf, tg = rng.integers(0, n_t, n), rng.integers(0, n_g, n)
    cov = np.column_stack([rng.standard_normal(n_t)[tf], rng.uniform(size=n_t)[tf], rng.standard_normal(n_g)[tg],
                           rng.uniform(size=n_g)[tg], np.bincount(tf, minlength=n_t)[tf].astype(float),
                           np.log1p(np.bincount(tg, minlength=n_g)[tg])])
    return tf, tg, cov


def test_tertiles_follow_the_linear_quantile_rule():
    rng = np.random.default_rng(1)
    for n in (1, 2, 3, 4, 7, 10, 100, 301):
        x = rng.standard_normal((5, n))
        x[1] = np.round(x[1])                                 # ties
        t1, t2 = pt.tertiles(x)
        np.testing.assert_allclose(t1, np.quantile(x, 1 / 3, axis=1), rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(t2, np.quantile(x, 2 / 3, axis=1), rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(pt.tertiles(x[0]), np.quantile(x[0], [1 / 3, 2 / 3]), rtol=1e-13, atol=1e-15)
    assert [float(v) for v in pt.tertiles(np.arange(7.0))] == [2.0, 4.0]
    np.testing.assert_array_equal(pt.knots(np.arange(7.0)), [0.0, 2.0, 4.0, 6.0])


def test_basis_spans_the_natural_cubic_spline_with_tertile_knots():
    rng = np.random.default_rng(2)
    for x in (rng.standard_normal(200), rng.exponential(size=157), rng.uniform(-3, 5, size=64)):
        y = np.sin(x) + rng.standard_normal(x.size)
        B = pt.spline_basis(x)
        assert B.shape == (x.size, 3) == (x.size, pt.DF)
        X = np.column_stack([np.ones(x.size), B])
        assert np.linalg.matrix_rank(X) == 4
        want = _fitted(_cr(x), y)
        np.testing.assert_allclose(_fitted(X, y), want, rtol=0, atol=1e-10)
        # patsy's own knot rule with df = 3 and a centring constraint: the same four knots without ties
        centred = np.asarray(patsy.dmatrix("cr(x, df=3, constraints='center')", {"x": x}))
        np.testing.assert_allclose(_fitted(centred, y), want, rtol=0, atol=1e-9)
        # the natural interpolating splines through unit values at the knots (scipy) span the same space
        k = pt.knots(x)
        cardinal = np.column_stack([CubicSpline(k, np.eye(4)[i], bc_type="natural")(x) for i in range(4)])
        np.testing.assert_allclose(_fitted(cardinal, y), want, rtol=0, atol=1e-10)


def test_spline_is_cubic_smooth_and_linear_beyond_the_boundary_knots():
    k = np.array([-1.0, 0.2, 0.9, 2.5])
    grid = np.linspace(-3.0, 5.0, 16001)
    B = pt.natural_spline(grid, k)
    assert B.shape == (grid.size, 3)
    h = grid[1] - grid[0]
    d2 = np.diff(B, 2, axis=0) / h ** 2                       # second derivative at grid[1:-1]
    mid = grid[1:-1]
    assert np.max(np.abs(d2[(mid < k[0] - 2 * h) | (mid > k[-1] + 2 * h)])) < 1e-6      # linear outside
    assert np.max(np.abs(np.diff(d2, axis=0))) < 20 * h       # the second derivative has no jump
    d3 = np.diff(d2, axis=0) / h                              # piecewise constant third derivative
    for a, b in zip(k[:-1], k[1:]):
        inner = (mid[:-1] > a + 3 * h) & (mid[:-1] < b - 3 * h)
        assert np.max(np.ptp(d3[inner], axis=0)) < 1e-3
    np.testing.assert_allclose(pt.natural_spline(grid, k[[0, 3]])[:, 0], (grid + 1.0) / 3.5)
    with pytest.raises(ValueError):
        pt.natural_spline(grid, [1.0, 1.0, 2.0])


def test_fewer_distinct_knots():
    rng = np.random.default_rng(3)
    y = rng.standard_normal(90)
    # exactly three distinct values among the four knots: the basis of the three distinct knots
    x3 = np.concatenate([np.zeros(40), rng.uniform(0.1, 1.0, size=50)])       # first tertile = minimum
    k3 = pt.knots(x3)
    assert k3.size == 3 and k3[0] == 0.0
    B3 = pt.spline_basis(x3)
    assert B3.shape == (90, 2)
    np.testing.assert_allclose(_fitted(np.column_stack([np.ones(90), B3]), y), _fitted(_cr(x3, k3), y), atol=1e-10)
    # two distinct values among the knots: linear
    x2 = np.concatenate([np.zeros(70), rng.uniform(0.5, 1.0, size=19), [2.0]])
    assert pt.knots(x2).size == 2
    np.testing.assert_allclose(pt.spline_basis(x2), (x2 / 2.0)[:, None])
    xb = (rng.random(90) < 0.5).astype(float)                 # a binary covariate
    assert pt.spline_basis(xb).shape == (90, 1)
    # a constant covariate adds nothing
    assert pt.spline_basis(np.full(90, 3.0)).shape == (90, 0)
    X = pt.design(90, np.column_stack([x3, x2, np.full(90, 3.0)]), rng.standard_normal(90))
    assert X.shape == (90, 1 + 2 + 1 + 0 + 3) and np.all(X[:, 0] == 1.0)
    with pytest.raises(ValueError):
        pt.knots(np.array([1.0, np.nan]))


def test_residualise_one_half_against_lstsq():
    rng = np.random.default_rng(4)
    _, _, cov = _structure(rng)
    n = cov.shape[0]
    g = 0.5 * cov[:, 0] + rng.standard_normal(n)
    y = np.cos(cov[:, 0]) + cov[:, 3] ** 2 + 0.3 * g + rng.standard_normal(n)
    X = _reference_design(n, cov, g)
    np.testing.assert_allclose(pt.residualise(y, cov, g), y - _fitted(X, y), atol=1e-9)
    w = rng.multinomial(40, np.full(40, 1 / 40))[rng.integers(0, 40, n)].astype(float)
    assert (w == 0).any() and (w > 1).any()
    r = pt.residualise(y, cov, g, w)
    np.testing.assert_allclose(r, y - _fitted(X, y, w), atol=1e-9)             # zero-weight edges included
    assert abs(np.sum(w * r)) < 1e-8 and np.max(np.abs((X * w[:, None]).T @ r)) < 1e-7
    assert abs(np.sum(r)) > 1e-3                              # the unweighted sum is not what was fitted
    # edges without a score are left out of the fit and stay missing
    ym = y.copy()
    miss = rng.random(n) < 0.2
    ym[miss] = np.nan
    r = pt.residualise(ym, cov, g, w)
    assert np.all(np.isnan(r[miss]))
    np.testing.assert_allclose(r[~miss], (y - _fitted(X, y, np.where(miss, 0.0, w)))[~miss], atol=1e-9)
    assert np.all(np.isnan(pt.residualise(np.full(n, np.nan), cov)))
    with pytest.raises(ValueError):
        pt.residualise(y, cov, g, -w)


def _block_reference(Y, cov, G, W):
    """Per half: lstsq on the patsy design of the fixed covariates and of that half's covariates.  Also returns
    where the residual is identified: every edge with a score when the design has its full rank on the edges in
    the fit, only the edges in the fit otherwise."""
    n, H = Y.shape
    out = np.full((n, H), np.nan)
    known = np.zeros((n, H), dtype=bool)
    for h in range(H):
        half = None if G is None else np.column_stack([g[:, h] for g in G])
        X = _reference_design(n, cov, half)
        w = np.ones(n) if W is None else (W if W.ndim == 1 else W[:, h])
        rows = ~np.isnan(Y[:, h])
        w = np.where(rows, w, 0.0)
        y0 = np.where(rows, Y[:, h], 0.0)
        out[rows, h] = (y0 - _fitted(X, y0, w))[rows]
        full = np.linalg.matrix_rank(X * np.sqrt(w)[:, None]) == np.linalg.matrix_rank(X)
        known[:, h] = rows if full else (w > 0)
    return out, known


@pytest.mark.parametrize("weights", ["none", "shared", "per_half"])
@pytest.mark.parametrize("missing", [False, True])
def test_block_against_lstsq(weights, missing):
    rng = np.random.default_rng(5)
    tf, tg, cov = _structure(rng)
    n, H = cov.shape[0], 23
    G = cov[:, [0]] * 0.6 + rng.standard_normal((n, H))
    Y1 = np.sin(cov[:, [2]]) + 0.4 * G + rng.standard_normal((n, H))
    Y2 = cov[:, [4]] * 0.1 + rng.standard_normal((n, H))
    if missing:
        Y1[rng.random((n, H)) < 0.1] = np.nan
        Y2[:, 3] = np.nan                                     # a half without any score
    W = None
    if weights != "none":                                     # TF x target multinomial weights, many of them 0
        k = 1 if weights == "shared" else H
        W = (rng.multinomial(40, np.full(40, 1 / 40), size=k).T[tf]
             * rng.multinomial(80, np.full(80, 1 / 80), size=k).T[tg]).astype(float)
        W = W[:, 0] if weights == "shared" else W
    fixed = pt.fixed_basis(cov)
    assert fixed.Q.shape == (n, 19) and fixed.n_design == 19 and fixed.pairs.shape == (n, 190)
    np.testing.assert_allclose(fixed.Q.T @ fixed.Q, np.eye(19), atol=1e-12)
    R1, R2 = pt.residualise_block([Y1, Y2], fixed, G, W, block=7)
    for R, Y in ((R1, Y1), (R2, Y2)):
        np.testing.assert_array_equal(np.isnan(R), np.isnan(Y))
        want, known = _block_reference(Y, cov, [G], W)
        np.testing.assert_array_equal(known, ~np.isnan(Y))        # full rank: every residual is identified
        np.testing.assert_allclose(R[known], want[known], atol=1e-9)
    # one property alone, another block size, and the plain function give the same residuals
    np.testing.assert_allclose(pt.residualise_block(Y1, fixed, G, W), R1, atol=1e-9, equal_nan=True)
    if weights == "per_half":                                 # a weight column that serves 4 consecutive halves
        Wk = W[:, :5]
        Ra, Rb = pt.residualise_block([Y1[:, :20], Y2[:, :20]], fixed, G[:, :20], Wk, block=7)
        Rc, Rd = pt.residualise_block([Y1[:, :20], Y2[:, :20]], fixed, G[:, :20], np.repeat(Wk, 4, axis=1), block=6)
        np.testing.assert_allclose(Ra, Rc, atol=1e-10, equal_nan=True)
        np.testing.assert_allclose(Rb, Rd, atol=1e-10, equal_nan=True)
        with pytest.raises(ValueError):
            pt.residualise_block(Y1[:, :20], fixed, G[:, :20], W[:, :3])
    w5 = None if W is None else (W if W.ndim == 1 else W[:, 5])
    np.testing.assert_allclose(pt.residualise(Y1[:, 5], cov, G[:, 5], w5), R1[:, 5], atol=1e-8, equal_nan=True)


def test_block_with_other_sets_of_covariates():
    rng = np.random.default_rng(6)
    tf, tg, cov = _structure(rng, n=200)
    n, H = 200, 9
    Y = rng.standard_normal((n, H)) + cov[:, [1]]
    G1, G2 = rng.standard_normal((n, H)), rng.exponential(size=(n, H))
    W = rng.poisson(1.0, size=(n, H)).astype(float)
    # two half-specific covariates and no fixed one
    R = pt.residualise_block(Y, pt.fixed_basis(None, n), [G1, G2], W)
    want, known = _block_reference(Y, None, [G1, G2], W)
    assert known.all()
    np.testing.assert_allclose(R, want, atol=1e-8)
    # fixed covariates only
    R = pt.residualise_block(Y, pt.fixed_basis(cov), None, W)
    want, known = _block_reference(Y, cov, None, W)
    assert known.all()
    np.testing.assert_allclose(R, want, atol=1e-8)
    # collinear fixed covariates (a repeated column and a constant one): the same residuals
    dup = np.column_stack([cov, cov[:, 0], np.ones(n)])
    fixed = pt.fixed_basis(dup)
    assert fixed.n_design == 1 + 7 * 3 and fixed.p == 19
    np.testing.assert_allclose(pt.residualise_block(Y, fixed, G1, W), _block_reference(Y, cov, [G1], W)[0],
                               atol=1e-8)
    with pytest.raises(ValueError):
        pt.residualise_block(Y, fixed, G1[:, :4], W)
    with pytest.raises(ValueError):
        pt.residualise_block(Y, fixed, G1, -W)
    with pytest.raises(ValueError):
        pt.fixed_basis(None)


def test_block_refits_halves_that_the_batch_solver_cannot_take():
    rng = np.random.default_rng(7)
    tf, tg, cov = _structure(rng, n=200)
    n, H = 200, 8
    Y = rng.standard_normal((n, H))
    G = rng.standard_normal((n, H))
    G[:, 1] = np.where(rng.random(n) < 0.5, 0.0, rng.uniform(0.1, 1.0, size=n))      # three distinct knots
    G[:, 2] = (rng.random(n) < 0.3).astype(float)                                     # linear
    G[:, 3] = 1.0                                                                     # constant
    W = rng.poisson(1.0, size=(n, H)).astype(float)
    W[:, 5] = 0.0
    W[:12, 5] = 1.0                                           # fewer edges in the fit than columns
    fixed = pt.fixed_basis(cov)
    R = pt.residualise_block(Y, fixed, G, W, block=3)
    want = np.empty((n, H))
    for h in range(H):
        X = np.hstack([np.ones((n, 1))] + [_cr(cov[:, j]) for j in range(6)])
        k = pt.knots(G[:, h])
        if k.size > 1:
            X = np.hstack([X, _cr(G[:, h], k) if k.size > 2 else G[:, [h]]])
        want[:, h] = Y[:, h] - _fitted(X, Y[:, h], W[:, h])
    keep = [h for h in range(H) if h != 5]
    np.testing.assert_allclose(R[:, keep], want[:, keep], atol=1e-8)
    assert np.max(np.abs(R[:12, 5])) < 1e-8                   # an exact fit of the 12 edges with weight
    assert np.all(np.isfinite(R))
    # weights that leave too few TFs for the TF-level splines: the residuals of the edges in the fit are unique
    tf, tg, cov = _structure(rng, n=200, n_t=8, n_g=50)
    W = np.column_stack([np.where(np.isin(tf, rng.permutation(8)[:5]), 1.0, 0.0) for _ in range(H)])
    W *= rng.poisson(1.0, size=(n, H)) + 1.0
    G = rng.standard_normal((n, H))
    want, known = _block_reference(Y, cov, [G], W)
    assert not known.all() and known.mean() > 0.4
    np.testing.assert_array_equal(known, W > 0)
    R = pt.residualise_block(Y, pt.fixed_basis(cov), G, W)
    np.testing.assert_allclose(R[known], want[known], atol=1e-8)
    assert np.all(np.isfinite(R))


def test_exact_spline_functions_of_the_covariates_leave_no_residual():
    rng = np.random.default_rng(8)
    tf, tg, cov = _structure(rng)
    n, H = cov.shape[0], 12
    G = rng.standard_normal((n, H))
    W = rng.poisson(1.0, size=(n, H)).astype(float)
    Y = np.empty((n, H))
    for h in range(H):
        X = _reference_design(n, cov, G[:, h])                # patsy columns: a natural spline of every covariate
        Y[:, h] = X @ rng.standard_normal(X.shape[1])
    fixed = pt.fixed_basis(cov)
    scale = np.max(np.abs(Y))
    for w in (None, W[:, 0], W):
        assert np.max(np.abs(pt.residualise_block(Y, fixed, G, w))) < 1e-9 * scale
    assert np.max(np.abs(pt.residualise(Y[:, 0], cov, G[:, 0], W[:, 0]))) < 1e-9 * scale
    # a function outside the space keeps a residual, and the residuals are orthogonal to the design
    Y2 = Y + np.abs(G) ** 0.5
    R = pt.residualise_block(Y2, fixed, G, W)
    assert np.min(np.std(R, axis=0)) > 0.05
    for h in range(H):
        X = _reference_design(n, cov, G[:, h])
        assert np.max(np.abs((X * W[:, [h]]).T @ R[:, h])) < 1e-7
