"""Tests of r_res, M12 and M11 (``sagmb.leadlag.resid``; key ``leadlag.secondary_estimands``, E6 and M11, with
``sim.leadlag_methods`` and ``shared.p_value_empirical``).

* the cell residuals against ``curves.Run.fitted``; r_res against the residuals of ``numpy.linalg.lstsq`` on
  (1, log lib) and ``scipy.stats.pearsonr``; the formula from sums; a library without variation;
* M12 against a loop over donor resamples with the same generator (cells of the drawn donors stacked, the
  regression fitted on each resample, the curves of the data fixed) and ``numpy.percentile``;
* M11: the strata, a permutation that leaves the multiset within every (u decile x donor) cell unchanged, and the
  draws of r_res and of theta_P against an explicit loop (surrogate built stratum by stratum, a new fit per draw);
* p-values in the form (1 + b) / (B + 1); determinism given the generator.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_leadlag_resid.py``
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy import stats

from sagmb.common import PRESPECIFIED
from sagmb.leadlag import curves as cv
from sagmb.leadlag import pseudotime as pt
from sagmb.leadlag import resid as rs
from sagmb.leadlag import theta as th

LAMS = (0.05, 0.1, 0.2)
IX = np.array([0, 2, 3, 0])
IY = np.array([1, 0, 4, 4])


def _data(n=420, seed=0, n_nan=8):
    """Cells with a uniform u, donors with the codes 3, 7, 11 and 20, libraries, and five genes; genes 0 and 1
    share a fluctuation of the cell (a residual correlation), and gene 4 follows the library."""
    g = np.random.default_rng(seed)
    u = g.uniform(0.001, 0.999, n)
    donor = np.array([3, 7, 11, 20])[g.integers(0, 4, n)]
    lib = np.exp(g.normal(8.0, 0.5, n))
    eps = g.normal(0, 0.5, n)
    off = g.normal(0, 0.2, (21, 5))
    shape = np.c_[1 / (1 + np.exp(-(u - 0.4) / 0.08)), 1 / (1 + np.exp(-(u - 0.5) / 0.08)),
                  np.exp(-(u - 0.5) ** 2 / 0.02), np.zeros(n), np.zeros(n)]
    mu = np.array([0.8, 0.8, 0.6, 0.5, 0.7]) * np.exp(1.5 * shape + off[donor]) * (lib / 3000.0)[:, None]
    mu[:, :2] *= np.exp(eps)[:, None]
    Y = g.poisson(mu)
    X = np.log1p(1e4 * Y / lib[:, None])
    X[:, 4] += 0.5 * np.log(lib)
    u[g.choice(n, n_nan, replace=False)] = np.nan
    return u, donor, lib, X


def _lstsq_r(ex, ey, loglib):
    """r_res written plainly: residuals of two least-squares fits on (1, log lib), then their correlation."""
    A = np.c_[np.ones(loglib.size), loglib]
    rx = ex - A @ np.linalg.lstsq(A, ex, rcond=None)[0]
    ry = ey - A @ np.linalg.lstsq(A, ey, rcond=None)[0]
    return stats.pearsonr(rx, ry)[0]


def test_cell_residuals_are_x_minus_the_fitted_values():
    u, donor, _, X = _data()
    run = cv.Run(u, donor)
    fit = run.fit(X)
    rows = np.flatnonzero(np.isfinite(u))
    want = X[rows] - run.fitted(fit)[rows]
    e = rs.cell_residuals(run, X)
    assert e.shape == (rows.size, 5) and np.allclose(e, want, atol=1e-12)
    assert np.allclose(rs.cell_residuals(run, sp.csr_matrix(X), genes=[4, 1], fit=fit), want[:, [4, 1]], atol=1e-12)
    assert np.allclose(rs.cell_residuals(run, X, genes=[2]), want[:, [2]], atol=1e-12)
    # the residual of a cell: x minus the curve at the centre of its bin minus the effect of its donor
    i = rows[5]
    k = np.searchsorted(run.donor_levels, donor[i])
    assert np.isclose(e[5, 0], X[i, 0] - fit.m_bins[run.bin[i], 0] - fit.alpha[k, 0])
    with pytest.raises(ValueError):
        rs.cell_residuals(run, X[:-1])
    with pytest.raises(ValueError):
        rs.cell_residuals(run, X, fit=run.fit(X[:, :3]))


def test_r_res_against_lstsq_residuals():
    u, donor, lib, X = _data()
    run = cv.Run(u, donor)
    rows = np.flatnonzero(np.isfinite(u))
    e = X[rows] - run.fitted(run.fit(X))[rows]
    lg = np.log(lib[rows])
    r = rs.r_res(run, X, IX, IY, lib)
    want = np.array([_lstsq_r(e[:, a], e[:, b], lg) for a, b in zip(IX, IY)])
    assert r.shape == (4,) and np.allclose(r, want, rtol=0, atol=1e-10)
    assert r[0] > 0.1                                                           # the shared fluctuation
    assert np.allclose(rs.r_res(run, sp.csr_matrix(X), IX, IY, lib, fit=run.fit(X)), r, atol=1e-12)
    # the regression matters: gene 4 follows the library, and the plain correlation of residuals differs
    plain = np.array([stats.pearsonr(e[:, a], e[:, b])[0] for a, b in zip(IX, IY)])
    assert np.max(np.abs(plain - r)) > 1e-3
    # the scale of the library does not matter, the swap of X and Y neither
    assert np.allclose(rs.r_res(run, X, IX, IY, 7.0 * lib), r, atol=1e-10)
    assert np.allclose(rs.r_res(run, X, IY, IX, lib), r, atol=1e-12)
    # other curves: unadjusted, another bandwidth
    for h, adjust in ((0.10, True), (0.05, False)):
        other = cv.Run(u, donor, h, adjust=adjust)
        e2 = X[rows] - other.fitted(other.fit(X))[rows]
        assert np.isclose(rs.r_res(other, X, IX[:1], IY[:1], lib)[0], _lstsq_r(e2[:, 0], e2[:, 1], lg), atol=1e-10)
    with pytest.raises(ValueError):
        rs.r_res(run, X, IX, IY, np.where(np.arange(u.size) == rows[0], 0.0, lib))
    with pytest.raises(ValueError):
        rs.r_res(run, X, IX, IY, lib[:-1])
    text = PRESPECIFIED["leadlag"]["secondary_estimands"]
    assert "regressed on log lib_decontx_nondom with an intercept" in text
    assert f"B = {rs.B_M12}, stream leadlag.m12" in text and f"B = {rs.B_M11}, stream leadlag.m11" in text


def test_partial_correlation_from_sums():
    g = np.random.default_rng(3)
    n = 200
    lg = g.normal(size=n)
    x = 0.7 * lg + g.normal(size=n)
    y = -0.4 * lg + 0.5 * x + g.normal(size=n)

    def sums(a, b, c):
        return (n, c.sum(), c @ c, a.sum(), a @ c, a @ a, b.sum(), b @ c, b @ b, a @ b)

    assert np.isclose(rs.partial_correlation(*sums(x, y, lg)), _lstsq_r(x, y, lg), atol=1e-12)
    # a library without variation: only the intercept is fitted
    const = np.full(n, 2.5)
    assert np.isclose(rs.partial_correlation(*sums(x, y, const)), stats.pearsonr(x, y)[0], atol=1e-12)
    assert np.isclose(rs.partial_correlation(*sums(x, y, 0 * const)), stats.pearsonr(x, y)[0], atol=1e-12)
    # no variation left in a residual: undefined
    assert np.isnan(rs.partial_correlation(*sums(3.0 + 2.0 * lg, y, lg)))
    assert np.isnan(rs.partial_correlation(*sums(np.ones(n), y, lg)))
    assert rs.partial_correlation(*sums(x, 2 * x + 1, lg)) == pytest.approx(1.0)
    assert rs.partial_correlation(*sums(x, -x, lg)) == pytest.approx(-1.0)


def test_m12_against_a_loop_over_donor_resamples():
    u, donor, lib, X = _data()
    run = cv.Run(u, donor)
    B = 40
    res = rs.m12(run, X, IX, IY, lib, np.random.default_rng(12), B=B)
    rows = np.flatnonzero(np.isfinite(u))
    e = X[rows] - run.fitted(run.fit(X))[rows]                                 # the curves of the data, fixed
    lg, dn = np.log(lib[rows]), donor[rows]
    levels = np.unique(dn)
    assert list(levels) == [3, 7, 11, 20]
    g = np.random.default_rng(12)
    drawn = g.integers(0, levels.size, size=(B, levels.size))
    draws = np.empty((IX.size, B))
    for b in range(B):
        cells = np.concatenate([np.flatnonzero(dn == levels[k]) for k in drawn[b]])     # a donor twice: its cells twice
        for p in range(IX.size):
            draws[p, b] = _lstsq_r(e[cells, IX[p]], e[cells, IY[p]], lg[cells])
    assert np.allclose(res.draws, draws, rtol=0, atol=1e-9)
    assert np.allclose(res.estimate, rs.r_res(run, X, IX, IY, lib), atol=1e-13)
    assert np.allclose(res.lower, np.percentile(draws, 2.5, axis=1), atol=1e-9)
    assert np.allclose(res.upper, np.percentile(draws, 97.5, axis=1), atol=1e-9)
    assert np.allclose(res.variance, draws.var(axis=1, ddof=1)) and list(res.n_draws) == [B] * 4
    assert np.all(res.lower <= res.upper) and np.all(res.lower[0] < res.estimate[0] < res.upper[0])
    assert any(len(set(row)) < levels.size for row in drawn)                    # resamples with a repeated donor
    # the sums of the donors: every donor once is the data; every donor twice gives the same value
    sums_ = rs._pair_sums(run, X, IX, IY, lib, None)
    jx, jy, s = sums_[1], sums_[2], sums_[-1]
    assert s.n.sum() == rows.size and np.allclose(s.n, [np.sum(dn == k) for k in levels])
    assert np.allclose(rs.r_res_from_sums(s, jx, jy, np.full(4, 2.0)), res.estimate, atol=1e-12)
    one = rs.r_res_from_sums(s, jx, jy, np.array([[0, 3, 0, 0], [1, 1, 1, 1]]))
    cells = np.flatnonzero(dn == 7)
    assert np.isclose(one[0, 0], _lstsq_r(e[cells, 0], e[cells, 1], lg[cells]), atol=1e-10)
    assert np.allclose(one[1], res.estimate, atol=1e-12)
    # deterministic given the generator; the fit of the caller and a sparse matrix change nothing
    again = rs.m12(run, sp.csr_matrix(X), IX, IY, lib, np.random.default_rng(12), B=B, fit=run.fit(X), level=0.5)
    assert np.allclose(again.draws, res.draws, atol=1e-12)
    assert np.all(again.upper - again.lower <= res.upper - res.lower)
    assert not np.allclose(rs.m12(run, X, IX, IY, lib, np.random.default_rng(13), B=B).draws, res.draws)


def test_m12_with_fewer_than_two_donors_has_no_interval():
    u, donor, lib, X = _data()
    one = cv.Run(u, np.full(u.size, 7))                                        # every cell of one donor
    assert one.donor_levels.size == 1 and not rs.m12_has_interval(one) and rs.M12_MIN_DONORS == 2
    g = np.random.default_rng(12)
    res = rs.m12(one, X, IX, IY, lib, g, B=30)
    # the estimate is r_res of the data; a resample of one donor is the data, so there is no interval
    assert np.allclose(res.estimate, rs.r_res(one, X, IX, IY, lib), atol=1e-13) and np.isfinite(res.estimate).all()
    for name in ("lower", "upper", "variance"):
        assert getattr(res, name).shape == (IX.size,) and np.isnan(getattr(res, name)).all(), name
    assert res.n_draws.tolist() == [0] * IX.size and res.draws.shape == (IX.size, 30) and np.isnan(res.draws).all()
    assert g.bit_generator.state == np.random.default_rng(12).bit_generator.state        # no draw was taken
    # two donors are enough for an interval of positive width
    two = cv.Run(u, np.where(donor < 10, 3, 20))
    res = rs.m12(two, X, IX, IY, lib, np.random.default_rng(12), B=30)
    assert rs.m12_has_interval(two) and np.isfinite(res.lower).all() and np.all(res.upper - res.lower > 0)
    assert res.n_draws.tolist() == [30] * IX.size


def test_strata_and_permutation_within_strata():
    u, donor, _, X = _data()
    run = cv.Run(u, donor)
    rows = np.flatnonzero(np.isfinite(u))
    codes = rs.strata(run)
    want = pt._bins(u[rows], 10) * 4 + np.searchsorted(np.unique(donor[rows]), donor[rows])
    assert rs.N_DECILES == 10 and np.array_equal(codes, want) and codes.max() < 40
    g = np.random.default_rng(4)
    keys = g.random(rows.size)
    perm = rs.permute_within(codes, keys)
    assert np.array_equal(np.sort(perm), np.arange(rows.size))                  # a permutation of the cells
    assert np.array_equal(codes[perm], codes)                                   # every value stays in its stratum
    value = g.normal(size=rows.size)
    moved = value[perm]
    n_moved = 0
    for c in np.unique(codes):
        cells = np.flatnonzero(codes == c)
        assert np.array_equal(np.sort(moved[cells]), np.sort(value[cells]))     # the multiset is unchanged
        assert np.array_equal(perm[cells], cells[np.argsort(keys[cells], kind="stable")])
        n_moved += int((perm[cells] != cells).sum())
    assert n_moved > rows.size / 2
    # a stratum of one cell keeps its value
    single = np.array([5, 1, 1, 9, 1])
    p = rs.permute_within(single, np.array([0.3, 0.9, 0.1, 0.2, 0.5]))
    assert p[0] == 0 and p[3] == 3 and list(p[[1, 2, 4]]) == [2, 4, 1]


def test_m11_against_an_explicit_loop():
    u, donor, lib, X = _data()
    run = cv.Run(u, donor)
    B = 6
    res = rs.m11(run, X, IX, IY, lib, np.random.default_rng(17), B=B)
    rows = np.flatnonzero(np.isfinite(u))
    full = run.fit(X)
    fitted = run.fitted(full)[rows]
    e = X[rows] - fitted
    lg = np.log(lib[rows])
    codes = pt._bins(u[rows], 10) * 4 + np.searchsorted(np.unique(donor[rows]), donor[rows])
    g = np.random.default_rng(17)
    r_draws = np.empty((IX.size, B))
    curves = []
    for b in range(B):
        keys = g.random(rows.size)
        ystar = np.zeros_like(X)
        for c in np.unique(codes):                   # Y's residuals permuted within each (u decile x donor) cell
            cells = np.flatnonzero(codes == c)
            src = cells[np.argsort(keys[cells], kind="stable")]
            ystar[rows[cells]] = fitted[cells] + e[src]
        refit = cv.Run(u, donor).fit(ystar)          # the curve and the donor effects of y*, fitted again
        es = ystar[rows] - run.fitted(refit)[rows]
        for p in range(IX.size):
            r_draws[p, b] = _lstsq_r(e[:, IX[p]], es[:, IY[p]], lg)
        curves.append(refit.m)
        for c in np.unique(codes):                   # the multiset of residuals within the cell is unchanged
            cells = np.flatnonzero(codes == c)
            assert np.allclose(np.sort((ystar[rows] - fitted)[cells], axis=0), np.sort(e[cells], axis=0), atol=1e-12)
    assert np.allclose(res.draws_r_res, r_draws, rtol=0, atol=1e-9)
    assert np.allclose(res.r_res, rs.r_res(run, X, IX, IY, lib), atol=1e-13)
    assert np.array_equal(res.p_r_res, (1 + (np.abs(r_draws) >= np.abs(res.r_res)[:, None]).sum(axis=1)) / (B + 1))
    assert list(res.n_draws_r_res) == [B] * 4
    for lam in LAMS:
        obs = th.pair_statistics(full.m, IX, IY, lam, spearman=False)
        null = np.empty((IX.size, B))
        for b in range(B):                           # X's curve on the data, the curve of y*
            two = np.concatenate([full.m[:, IX], curves[b][:, IY]], axis=1)
            null[:, b] = th.pair_statistics(two, np.arange(4), np.arange(4) + 4, lam, s=obs.s,
                                            spearman=False).theta_p
        w = res.theta[lam]
        assert np.allclose(w.estimate, obs.theta_p, atol=1e-12) and np.array_equal(w.s, obs.s)
        assert np.allclose(w.draws, null, rtol=0, atol=1e-9)
        assert np.array_equal(w.p, (1 + (np.abs(null) >= np.abs(obs.theta_p)[:, None]).sum(axis=1)) / (B + 1))
        assert np.allclose(w.variance, null.var(axis=1, ddof=1))
    # the surrogate keeps the curve: theta_P of (X, y*) stays near the value on the data; it removes the coupling
    # of the two residuals: r_res of the surrogates is centred near 0 for the pair with a shared fluctuation
    assert abs(np.mean(res.draws_r_res[0])) < res.r_res[0] / 2
    # deterministic; the fit of the caller, a sparse matrix, the orientation and a single window
    again = rs.m11(run, sp.csr_matrix(X), IX, IY, lib, np.random.default_rng(17), B=B, fit=full, lams=[0.1],
                   s={0.1: -res.theta[0.1].s})
    assert list(again.theta) == [0.1] and np.allclose(again.draws_r_res, res.draws_r_res, atol=1e-10)
    assert np.allclose(again.theta[0.1].draws, -res.theta[0.1].draws, atol=1e-10)
    assert np.array_equal(again.theta[0.1].p, res.theta[0.1].p)
    other = rs.m11(run, X, IX, IY, lib, np.random.default_rng(18), B=B)
    assert not np.allclose(other.draws_r_res, res.draws_r_res)
    one = rs.m11(run, X, IX[:1], IY[:1], lib, np.random.default_rng(1), B=1)
    assert one.draws_r_res.shape == (1, 1) and one.theta[0.2].draws.shape == (1, 1)
    assert one.p_r_res[0] in (0.5, 1.0)


def test_a_gene_without_variation_has_no_r_res():
    u, donor, lib, X = _data()
    X = X.copy()
    X[:, 1] = 0.0
    run = cv.Run(u, donor)
    ix, iy = np.array([0, 2]), np.array([1, 0])
    r = rs.r_res(run, X, ix, iy, lib)
    assert np.isnan(r[0]) and np.isfinite(r[1])
    a = rs.m12(run, X, ix, iy, lib, np.random.default_rng(2), B=5)
    assert np.isnan(a.lower[0]) and np.isnan(a.upper[0]) and list(a.n_draws) == [0, 5]
    b = rs.m11(run, X, ix, iy, lib, np.random.default_rng(2), B=5)
    assert np.isnan(b.p_r_res[0]) and np.isfinite(b.p_r_res[1]) and list(b.n_draws_r_res) == [0, 5]
    assert np.isnan(b.theta[0.1].p[0]) and np.isfinite(b.theta[0.1].p[1])
