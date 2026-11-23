"""Tests of the C2 curves (``sagmb.leadlag.curves``; keys ``leadlag.curves``, ``leadlag.temporal_r2``,
``leadlag.monotonicity_class``, ``leadlag.half_rise_position``, ``leadlag.evaluability_screen``, the half-rise
category of ``leadlag.matching`` and the truth curves of ``sim.leadlag_truth``).

* the lattice against the key text and the grid positions of ``leadlag.grid_lags``;
* agreement with the pseudotime stage: the bin smoother against ``pseudotime.smoother_matrix``, R2_t and the
  unadjusted R2 against ``pseudotime.temporal_r2``, the curve at the bin centres and the donor effects against the
  backfitting written cell by cell with ``pseudotime.smoother_matrix``;
* the lattice curves against a brute-force local-linear fit (weighted least squares at each point, cells at
  their bin centres, backfitting cell by cell) written here;
* linearity in X; integer weights against replicated cells; reversal of u; a linear gene across empty bins;
  points without data in reach; a constant gene; cells without a u; dense, CSR and float32 inputs;
* the truth smoother against a run with one cell per bin and ``numpy.interp``;
* isotonic regression against the max-min formula and (when importable) ``sklearn.isotonic``; the class, the
  half-rise position and the net-change category on closed-form curves; the screen against exact fractions.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_leadlag_curves.py``
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp

from sagmb.common import PRESPECIFIED
from sagmb.leadlag import curves as cv
from sagmb.leadlag import pseudotime as pt

LL = PRESPECIFIED["leadlag"]


def _data(n=500, n_donors=4, seed=0, n_nan=9):
    """Cells with a uniform u (no value on a bin edge), donors and five genes of different kinds."""
    g = np.random.default_rng(seed)
    u = g.uniform(0.001, 0.999, n)
    donor = g.integers(0, n_donors, n)
    off = g.normal(0.0, 0.6, n_donors)
    X = np.c_[np.sin(2 * np.pi * u) + g.normal(0, 0.4, n),                           # temporal
              g.normal(0, 1, n),                                                     # noise
              off[donor] + g.normal(0, 0.3, n),                                      # donor only
              np.where(g.uniform(size=n) < 0.3, np.log1p(g.poisson(3, n)), 0.0),     # sparse
              1.0 / (1.0 + np.exp(-(u - 0.4) / 0.08)) + off[donor] + g.normal(0, 0.2, n)]
    u[g.choice(n, n_nan, replace=False)] = np.nan
    return u, donor, X


def _brute(x, u, donor, h, points, adjust=True, rounds=10):
    """Local-linear fit of one gene by weighted least squares at each point, cells at their bin centres; donor
    effects by backfitting cell by cell.  Returns (curve at points, alpha, R2, fitted value of each cell)."""
    f = np.isfinite(u)
    x, donor = np.asarray(x, float)[f], np.asarray(donor)[f]
    c = (np.minimum((u[f] * 400).astype(int), 399) + 0.5) / 400
    _, dc = np.unique(donor, return_inverse=True)
    nd = np.bincount(dc).astype(float)

    def smooth(y, t):
        out = np.empty(len(t))
        for k, tk in enumerate(t):
            d = c - tk
            w = np.exp(-0.5 * (d / h) ** 2)
            A = np.c_[np.ones_like(d), d]
            out[k] = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * y))[0]
        return out

    cu, inv = np.unique(c, return_inverse=True)
    alpha = np.zeros(nd.size)
    if adjust:
        for _ in range(rounds):
            mi = smooth(x - alpha[dc], cu)[inv]
            alpha = np.bincount(dc, weights=x - mi) / nd
            alpha -= (nd @ alpha) / x.size
    y = x - alpha[dc]
    mi = smooth(y, cu)[inv]
    r2 = 1 - ((y - mi) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return smooth(y, points), alpha, r2, mi + alpha[dc]


def _stage_backfit(X, u, donor, h):
    """The backfitting of ``pseudotime.temporal_r2`` with ``pseudotime.smoother_matrix``, on the cells: the curve
    at the 400 bin centres and the donor effects."""
    f = np.isfinite(u)
    X = np.asarray(X, float)[f]
    b = pt._bins(u[f], 400)
    _, dc = np.unique(np.asarray(donor)[f], return_inverse=True)
    N, nd = np.bincount(b, minlength=400).astype(float), np.bincount(dc).astype(float)
    L = pt.smoother_matrix(N, h)

    def by(code, k, Y):
        return np.stack([np.bincount(code, weights=Y[:, j], minlength=k) for j in range(Y.shape[1])], axis=1)

    alpha = np.zeros((nd.size, X.shape[1]))
    for _ in range(10):
        M = L @ by(b, 400, X - alpha[dc])
        alpha = by(dc, nd.size, X - M[b]) / nd[:, None]
        alpha -= (nd @ alpha) / f.sum()
    return L @ by(b, 400, X - alpha[dc]), alpha


# ----------------------------------------------------------------------------
# Lattice and constants
# ----------------------------------------------------------------------------


def test_lattice_and_constants_are_those_of_the_keys():
    txt = LL["curves"]
    assert "{0, 0.0005, ..., 1} (2,001 points)" in txt and "400 equal bins of u" in txt and "h = 0.05" in txt
    assert "for 10 rounds and a final m-step" in txt and "Bandwidths 0.025 and 0.10" in txt
    assert cv.LATTICE.size == cv.N_LATTICE == 2001 and cv.LATTICE[0] == 0.0 and cv.LATTICE[-1] == 1.0
    np.testing.assert_allclose(np.diff(cv.LATTICE), 0.0005, atol=1e-15)
    assert (cv.N_BINS, cv.BANDWIDTH, cv.BACKFIT_ROUNDS, cv.BANDWIDTHS) == (400, 0.05, 10, (0.025, 0.05, 0.10))
    np.testing.assert_allclose(cv.BIN_CENTRES, (np.arange(400) + 0.5) / 400)
    assert "monotone if >= 0.90" in LL["monotonicity_class"] and cv.MONOTONE_MIN_R2 == 0.90
    assert ">= 1/2" in LL["half_rise_position"] and cv.HALF_RISE_LEVEL == 0.5
    assert "|m(1) - m(0)| < 0.5 (max m - min m)" in LL["matching"] and cv.NET_CHANGE_MIN == 0.5
    scr = LL["evaluability_screen"]
    assert (cv.DETECTION_PRIMARY, cv.DETECTION_SENSITIVITY, cv.R2_MIN) == (
        scr["detection_primary"], scr["detection_sensitivity"], scr["r2_t_min"]) == (0.1, 0.05, 0.01)


@pytest.mark.parametrize("lam", [0.05, 0.10, 0.20])
def test_lattice_holds_every_grid_position(lam):
    k = round(lam * 100)
    ug = lam / 2 + (1 - lam) * np.arange(101) / 100                      # leadlag.grid_lags
    pos = ug[:, None] + np.arange(-k, k + 1)[None, :] / 100 / 2          # u_g + tau/2 (and u_g - tau/2 by symmetry)
    idx = cv.lattice_index(pos)
    np.testing.assert_allclose(cv.LATTICE[idx], pos, atol=1e-12)
    assert idx.min() == 0 and idx.max() == 2000
    with pytest.raises(ValueError):
        cv.lattice_index([0.00125])
    with pytest.raises(ValueError):
        cv.lattice_index([1.0005])


# ----------------------------------------------------------------------------
# Agreement with the pseudotime stage
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("h", [0.025, 0.05, 0.10])
def test_bin_smoother_is_the_stage_smoother(h):
    u, donor, _ = _data(n=300, seed=1)                                   # 300 cells in 400 bins: many empty bins
    run = cv.Run(u, donor, h)
    assert (run.n_bin == 0).sum() > 100
    np.testing.assert_allclose(run.n_bin, np.bincount(pt._bins(u[np.isfinite(u)], 400), minlength=400))
    want = pt.smoother_matrix(run.n_bin, h)
    np.testing.assert_allclose(run.smoother, want, rtol=1e-13, atol=1e-13 * np.abs(want).max())
    S, ok = cv.local_linear_matrix(cv.BIN_CENTRES, run.n_bin, h)
    assert ok.all() and run.bins_ok.all() and run.lattice_ok.all()
    np.testing.assert_allclose(S, want, rtol=1e-13, atol=1e-13 * np.abs(want).max())
    S, ok = cv.local_linear_matrix(cv.LATTICE, run.n_bin, h)
    np.testing.assert_allclose(run.evaluator, S, rtol=1e-13, atol=1e-13 * np.abs(S).max())
    w = np.random.default_rng(3).poisson(1.0, u.size).astype(float)      # weighted bin counts
    rw = cv.Run(u, donor, h, weights=w)
    np.testing.assert_allclose(rw.smoother, pt.smoother_matrix(rw.n_bin, h), rtol=1e-13, atol=1e-10)


@pytest.mark.parametrize("h", [0.025, 0.05, 0.10])
def test_r2_curve_at_bin_centres_and_donor_effects_agree_with_the_stage(h):
    u, donor, X = _data(n=700, n_donors=5, seed=2)
    run = cv.Run(u, donor, h)
    fit = run.fit(X)
    r2a, r2u, nf = pt.temporal_r2(sp.csr_matrix(X), u, donor, h=h)
    assert nf == run.n_cells == 691 and run.weight_total == 691.0
    np.testing.assert_allclose(fit.r2, r2a, rtol=0, atol=1e-11)
    np.testing.assert_allclose(fit.r2_unadjusted, r2u, rtol=0, atol=1e-11)
    M, alpha = _stage_backfit(X, u, donor, h)
    occupied = run.n_bin > 0
    np.testing.assert_allclose(fit.m_bins[occupied], M[occupied], rtol=0, atol=1e-11)
    np.testing.assert_allclose(fit.m_bins, M, rtol=0, atol=1e-9)         # empty bins: the same local-linear value
    np.testing.assert_allclose(fit.alpha, alpha, rtol=0, atol=1e-11)
    np.testing.assert_allclose((run.n_donor @ fit.alpha) / run.weight_total, 0, atol=1e-13)
    assert fit.adjusted and not fit.constant.any() and fit.r2[0] > 0.5 and fit.r2[1] < 0.2
    # the unadjusted fit: alpha = 0, its R2 is the stage's unadjusted R2, from a run or from the same sums
    for una in (cv.Run(u, donor, h, adjust=False).fit(X), run.fit_sums(run.sums(X), adjust=False)):
        assert not una.adjusted and not una.alpha.any()
        np.testing.assert_allclose(una.r2, r2u, rtol=0, atol=1e-11)
        np.testing.assert_allclose(una.m_bins, pt.smoother_matrix(run.n_bin, h) @ run.sums(X).bin, atol=1e-11)


def test_dense_csr_and_float32_inputs_give_one_fit():
    u, donor, X = _data(seed=4)
    X32 = X.astype(np.float32)
    run = cv.Run(u, donor)
    ref = run.fit(X32.astype(np.float64))
    for M in (X32, sp.csr_matrix(X32), sp.csc_matrix(X32), sp.coo_matrix(X32)):
        f = run.fit(M)
        np.testing.assert_allclose(f.m, ref.m, rtol=0, atol=1e-12)
        np.testing.assert_allclose(f.r2, ref.r2, rtol=0, atol=1e-12)
        np.testing.assert_allclose(f.alpha, ref.alpha, rtol=0, atol=1e-12)
    # a CSR matrix with a repeated entry (not canonical) is read as the sum of its entries
    dup = sp.csr_matrix((np.r_[X32[0, 0] / 2, X32[0, 0] / 2].astype(np.float32), [0, 0], [0, 2] + [2] * (len(u) - 1)),
                        shape=(len(u), 1))
    one = np.zeros((len(u), 1), dtype=np.float32)
    one[0, 0] = X32[0, 0]
    assert not dup.has_canonical_format
    np.testing.assert_allclose(run.sums(dup).sq, run.sums(one).sq, rtol=1e-12)
    with pytest.raises(ValueError):
        run.fit(X[:-1])


# ----------------------------------------------------------------------------
# The lattice curves
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("h, adjust", [(0.05, True), (0.025, True), (0.10, False)])
def test_lattice_curves_match_a_brute_force_local_linear_fit(h, adjust):
    u, donor, X = _data(n=260, n_donors=3, seed=5, n_nan=6)
    run = cv.Run(u, donor, h, adjust=adjust)
    fit = run.fit(X)
    assert fit.m.shape == (2001, 5) and fit.m_bins.shape == (400, 5) and fit.alpha.shape == (3, 5)
    cells = run.fitted(fit)
    assert np.isnan(cells[~run.in_run]).all() and cells.shape == X.shape
    for j in (0, 3, 4):
        m, alpha, r2, mi = _brute(X[:, j], u, donor, h, cv.LATTICE, adjust=adjust)
        np.testing.assert_allclose(fit.m[:, j], m, rtol=0, atol=1e-8)
        np.testing.assert_allclose(fit.alpha[:, j], alpha, rtol=0, atol=1e-9)
        np.testing.assert_allclose(cells[run.in_run, j], mi, rtol=0, atol=1e-9)
        assert fit.r2[j] == pytest.approx(r2, abs=1e-9)
    np.testing.assert_allclose(run.fitted(fit, genes=[4, 0]), cells[:, [4, 0]], equal_nan=True)


def test_fit_is_linear_in_x():
    u, donor, X = _data(seed=6)
    run = cv.Run(u, donor, 0.05)
    f = run.fit(X)
    coef = np.random.default_rng(7).normal(size=(5, 3))
    g = run.fit(X @ coef)
    np.testing.assert_allclose(g.m, f.m @ coef, rtol=0, atol=1e-11)
    np.testing.assert_allclose(g.m_bins, f.m_bins @ coef, rtol=0, atol=1e-11)
    np.testing.assert_allclose(g.alpha, f.alpha @ coef, rtol=0, atol=1e-11)
    # one gene at a time or all at once, in any order
    np.testing.assert_allclose(run.fit(X[:, [3, 0]]).m, f.m[:, [3, 0]], rtol=0, atol=1e-13)


def test_integer_weights_equal_replicated_cells():
    u, donor, X = _data(n=600, n_donors=5, seed=8)
    g = np.random.default_rng(9)
    w = g.integers(0, 4, u.size).astype(float)
    w[donor == 2] = 0.0                                                   # a donor without weight
    idx = np.repeat(np.arange(u.size), w.astype(int))
    for h in (0.025, 0.10):
        weighted = cv.Run(u, donor, h, weights=w)
        fw = weighted.fit(sp.csr_matrix(X))
        rep = cv.Run(u[idx], donor[idx], h)
        fr = rep.fit(X[idx])
        assert weighted.weight_total == rep.n_cells == np.isfinite(u[idx]).sum()
        assert ((weighted.n_bin == 0) & (cv.Run(u, donor, h).n_bin > 0)).any()      # bins emptied by the weights
        np.testing.assert_allclose(weighted.n_bin, rep.n_bin)
        np.testing.assert_allclose(fw.m, fr.m, rtol=0, atol=1e-10)
        np.testing.assert_allclose(fw.m_bins, fr.m_bins, rtol=0, atol=1e-10)
        np.testing.assert_allclose(fw.r2, fr.r2, rtol=0, atol=1e-10)
        np.testing.assert_allclose(fw.r2_unadjusted, fr.r2_unadjusted, rtol=0, atol=1e-10)
        present = np.isin(weighted.donor_levels, rep.donor_levels)
        assert list(weighted.donor_levels[~present]) == [2] and not fw.alpha[~present].any()
        np.testing.assert_allclose(fw.alpha[present], fr.alpha, rtol=0, atol=1e-10)
        np.testing.assert_allclose(cv.Run(u, donor, h).reweight(w).fit(X).m, fw.m, rtol=0, atol=1e-12)
    for bad in (np.full(u.size, -1.0), np.zeros(u.size), np.ones(3)):
        with pytest.raises(ValueError):
            cv.Run(u, donor, weights=bad)


def test_reversal_of_u_reverses_the_curve():
    u, donor, X = _data(seed=10)
    a = cv.Run(u, donor, 0.05).fit(X)
    b = cv.Run(1.0 - u, donor, 0.05).fit(X)
    np.testing.assert_allclose(b.m, a.m[::-1], rtol=0, atol=1e-10)
    np.testing.assert_allclose(b.m_bins, a.m_bins[::-1], rtol=0, atol=1e-10)
    np.testing.assert_allclose(b.alpha, a.alpha, rtol=0, atol=1e-10)
    np.testing.assert_allclose(b.r2, a.r2, rtol=0, atol=1e-10)


def test_derived_runs_equal_fresh_runs():
    u, donor, X = _data(seed=11)
    base = cv.Run(u, donor, 0.05)
    s = base.sums(X)
    other = base.at_bandwidth(0.10)
    np.testing.assert_allclose(other.fit_sums(s).m, cv.Run(u, donor, 0.10).fit(X).m, rtol=0, atol=1e-13)
    assert base.h == 0.05 and other.h == 0.10 and other.adjust
    g = np.random.default_rng(12)
    rows = np.flatnonzero(np.isfinite(u))
    shuffled = u.copy()
    shuffled[rows] = u[g.permutation(rows)]                               # u permuted over the run's cells
    moved = base.reorder(shuffled)
    assert moved.smoother is base.smoother and moved.evaluator is base.evaluator
    fresh = cv.Run(shuffled, donor, 0.05).fit(X)
    np.testing.assert_allclose(moved.fit(X).m, fresh.m, rtol=0, atol=1e-13)
    np.testing.assert_allclose(moved.fit(X).alpha, fresh.alpha, rtol=0, atol=1e-13)
    assert np.abs(fresh.m - base.fit(X).m).max() > 0.1
    half = np.where(g.uniform(size=u.size) < 0.5, u, np.nan)              # other cells: everything is rebuilt
    np.testing.assert_allclose(base.reorder(half).fit(X).m, cv.Run(half, donor, 0.05).fit(X).m, rtol=0, atol=1e-13)


def test_cells_without_u_are_left_out():
    u, donor, X = _data(seed=13, n_nan=40)
    keep = np.isfinite(u)
    Xo = X.copy()
    Xo[~keep] = 1e6                                                       # their values must not matter
    full, sub = cv.Run(u, donor).fit(sp.csr_matrix(Xo)), cv.Run(u[keep], donor[keep]).fit(X[keep])
    for name in ("m", "m_bins", "alpha", "r2", "r2_unadjusted"):
        np.testing.assert_allclose(getattr(full, name), getattr(sub, name), rtol=0, atol=1e-11)
    run = cv.Run(u, donor)
    assert (run.bin[~keep] == -1).all() and (run.donor_index[~keep] == -1).all() and not run.weights[~keep].any()
    np.testing.assert_array_equal(run.bin[keep], pt._bins(u[keep], 400))
    np.testing.assert_array_equal(run.donor_levels[run.donor_index[keep]], donor[keep])
    np.testing.assert_allclose(run.counts.sum(axis=1), run.n_bin)
    np.testing.assert_allclose(run.counts.sum(axis=0), run.n_donor)


def test_empty_bins_have_weight_zero_and_nothing_is_zero_filled():
    g = np.random.default_rng(14)
    u = np.r_[g.uniform(0.0, 0.3, 200), g.uniform(0.7, 1.0, 200)]         # no cell between 0.3 and 0.7
    donor = g.integers(0, 3, u.size)
    centre = (pt._bins(u, 400) + 0.5) / 400
    X = np.c_[1.0 + 2.0 * centre, np.full(u.size, 0.25)]                  # linear in the cells' positions; constant
    for adjust in (True, False):
        run = cv.Run(u, donor, 0.05, adjust=adjust)
        fit = run.fit(X)
        assert (run.n_bin[125:275] == 0).all() and run.lattice_ok.all()
        np.testing.assert_allclose(fit.m[:, 0], 1.0 + 2.0 * cv.LATTICE, rtol=0, atol=1e-8)     # across the gap
        np.testing.assert_allclose(fit.m_bins[:, 0], 1.0 + 2.0 * cv.BIN_CENTRES, rtol=0, atol=1e-8)
        np.testing.assert_allclose(fit.alpha, 0, atol=1e-9)
        assert fit.r2[0] == pytest.approx(1.0, abs=1e-9)
    # cells in four bins only and a narrow kernel: far points have no data in reach and are NaN, never 0
    u4 = g.uniform(0.0, 0.01, 60)
    run = cv.Run(u4, np.zeros(60, dtype=int), 0.025)
    fit = run.fit(np.c_[g.normal(size=60), 3.0 + 0.0 * u4])
    assert run.lattice_ok[0] and not run.lattice_ok[-1] and not run.bins_ok[-1] and run.bins_ok[:4].all()
    np.testing.assert_array_equal(np.isnan(fit.m), np.repeat(~run.lattice_ok[:, None], 2, axis=1))
    np.testing.assert_array_equal(np.isnan(fit.m_bins), np.repeat(~run.bins_ok[:, None], 2, axis=1))
    assert (fit.m[run.lattice_ok, 1] == 3.0).all() and fit.constant.tolist() == [False, True]
    S, ok = cv.local_linear_matrix(cv.LATTICE, run.n_bin, 0.025)
    np.testing.assert_array_equal(ok, run.lattice_ok)
    assert np.isnan(S[~ok]).all()
    # a run whose cells share one bin has a singular design there; fewer than 3 cells are no run
    with pytest.raises(ValueError, match="singular"):
        cv.Run(np.full(10, 0.5), np.zeros(10, dtype=int))
    with pytest.raises(ValueError, match="at least 3"):
        cv.Run(np.r_[0.1, 0.7, np.full(8, np.nan)], np.zeros(10, dtype=int))
    with pytest.raises(ValueError):
        cv.Run(np.r_[0.1, 0.7, 1.2], np.zeros(3, dtype=int))


def test_constant_gene():
    u, donor, X = _data(seed=15)
    out = ~np.isfinite(u)
    Z = np.c_[np.zeros(u.size), np.full(u.size, 0.7), X[:, 0], np.where(out, 5.0, 0.0)]   # last: zero in the run
    run = cv.Run(u, donor)
    for fit in (run.fit(Z), run.fit(sp.csr_matrix(Z)), run.fit(Z, adjust=False)):
        assert fit.constant.tolist() == [True, True, False, True]
        assert np.isnan(fit.r2[[0, 1, 3]]).all() and np.isnan(fit.r2_unadjusted[[0, 1, 3]]).all()
        assert (fit.m[:, [0, 3]] == 0.0).all() and (fit.m_bins[:, 0] == 0.0).all() and not fit.alpha[:, [0, 1, 3]].any()
        np.testing.assert_allclose(fit.m[:, 1], 0.7, rtol=1e-13)
        assert (np.diff(fit.m[:, 1]) == 0).all()                          # exactly constant
        assert (cv.curve_variance(fit.m)[[0, 1, 3]] == 0.0).all() and cv.curve_variance(fit.m)[2] > 0.01
        assert cv.flat(fit.m).tolist() == [True, True, False, True]
        cls, r2 = cv.monotonicity_class(fit.m)
        assert cls.tolist()[:2] == [cv.UNDEFINED, cv.UNDEFINED] and np.isnan(r2[:2]).all()
        assert np.isnan(cv.half_rise_position(fit.m)[[0, 1, 3]]).all() and not cv.net_change(fit.m)[[0, 1, 3]].any()
    assert np.isnan(pt.temporal_r2(sp.csr_matrix(Z), u, donor)[0][[0, 1, 3]]).all()


# ----------------------------------------------------------------------------
# Truth curves
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("h", [0.025, 0.05, 0.10])
def test_truth_smoother_is_the_smoother_with_one_cell_per_bin(h):
    c = cv.BIN_CENTRES
    v = np.c_[1.0 / (1.0 + np.exp(-(c - 0.4) / 0.05)), np.exp(-0.5 * ((c - 0.6) / 0.07) ** 2), 1.0 + 2.0 * c]
    lat = cv.truth_smoothed(v, h)
    assert lat.shape == (2001, 3)
    fit = cv.Run(c, np.zeros(400, dtype=int), h, adjust=False).fit(v)     # equal bin weights, no donor term
    np.testing.assert_allclose(lat, fit.m, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cv.truth_smoothed(v, h, at_centres=True), fit.m_bins, rtol=0, atol=1e-12)
    one_donor = cv.Run(c, np.zeros(400, dtype=int), h).fit(v)             # one donor: its effect is 0
    assert not one_donor.alpha.any()
    np.testing.assert_allclose(one_donor.m, fit.m, rtol=0, atol=1e-13)
    np.testing.assert_allclose(lat[:, 2], 1.0 + 2.0 * cv.LATTICE, rtol=0, atol=1e-10)   # a line is reproduced
    pts = cv.LATTICE[::125]
    np.testing.assert_allclose(lat[::125, 1], _brute(v[:, 1], c, np.zeros(400), h, pts, adjust=False)[0], atol=1e-9)
    assert np.abs(lat[:, 1] - np.exp(-0.5 * ((cv.LATTICE - 0.6) / 0.07) ** 2)).max() > 1e-3    # smoothing bias
    # trailing axes; one curve
    batch = np.stack([v, 2.0 * v], axis=2)
    np.testing.assert_allclose(cv.truth_smoothed(batch, h), np.stack([lat, 2.0 * lat], axis=2), atol=1e-12)
    np.testing.assert_allclose(cv.truth_smoothed(v[:, 0], h), lat[:, 0], atol=1e-13)
    with pytest.raises(ValueError):
        cv.truth_smoothed(v[:-1], h)


def test_truth_interpolation_of_the_402_values():
    g = np.random.default_rng(16)
    v, m0, m1 = g.normal(size=(400, 4)), g.normal(size=4), g.normal(size=4)
    out = cv.truth_interpolated(v, m0, m1)
    knots = np.r_[0.0, cv.BIN_CENTRES, 1.0]
    for j in range(4):
        np.testing.assert_allclose(out[:, j], np.interp(cv.LATTICE, knots, np.r_[m0[j], v[:, j], m1[j]]), atol=1e-13)
    np.testing.assert_array_equal(out[0], m0)
    np.testing.assert_array_equal(out[-1], m1)
    one = cv.truth_interpolated(v[:, 0], m0[0], m1[0])
    assert one.shape == (2001,)
    np.testing.assert_allclose(one, out[:, 0], atol=1e-15)
    line = cv.truth_interpolated(3.0 - cv.BIN_CENTRES, 3.0, 2.0)
    np.testing.assert_allclose(line, 3.0 - cv.LATTICE, atol=1e-13)
    assert cv.truth_interpolated(np.stack([v, v], axis=2), 0.0, 1.0).shape == (2001, 4, 2)


def test_flat_truth_curve_has_no_class_and_no_half_rise():
    lat = cv.truth_smoothed(np.full(400, 1.3), 0.05)                      # constant up to rounding
    assert np.abs(lat - 1.3).max() < 1e-12
    cls, r2 = cv.monotonicity_class(lat)
    assert cls == cv.UNDEFINED and np.isnan(r2) and cv.flat(lat) and np.isnan(cv.half_rise_position(lat))
    assert not cv.net_change(lat)


# ----------------------------------------------------------------------------
# Isotonic regression, class, half-rise position, net change
# ----------------------------------------------------------------------------


def _max_min(y):
    """Isotonic (non-decreasing) fit by the max-min formula: fit_i = max_{a <= i} min_{b >= i} mean(y[a..b])."""
    n = len(y)
    cs = np.r_[0.0, np.cumsum(y)]
    return np.array([max(min((cs[b + 1] - cs[a]) / (b + 1 - a) for b in range(i, n)) for a in range(i + 1))
                     for i in range(n)])


def test_isotonic_fit_matches_the_max_min_formula():
    g = np.random.default_rng(17)
    Y = np.c_[g.normal(size=(24, 6)), np.arange(24.0), -np.arange(24.0), np.r_[np.zeros(12), np.ones(12)],
              g.integers(0, 3, 24).astype(float)]                         # with ties
    inc, dec = cv.isotonic_fit(Y), cv.isotonic_fit(Y, increasing=False)
    r2i, r2d = cv.isotonic_r2(Y)
    tss = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
    for j in range(Y.shape[1]):
        np.testing.assert_allclose(inc[:, j], _max_min(Y[:, j]), atol=1e-12)
        np.testing.assert_allclose(dec[:, j], _max_min(Y[::-1, j])[::-1], atol=1e-12)
        assert r2i[j] == pytest.approx(1 - ((Y[:, j] - inc[:, j]) ** 2).sum() / tss[j], abs=1e-12)
        assert r2d[j] == pytest.approx(1 - ((Y[:, j] - dec[:, j]) ** 2).sum() / tss[j], abs=1e-12)
    assert (np.diff(inc, axis=0) >= 0).all() and (np.diff(dec, axis=0) <= 0).all()
    assert r2i[6] == 1.0 and r2d[6] == pytest.approx(0.0, abs=1e-12) and r2d[7] == 1.0 and r2i[8] == 1.0
    np.testing.assert_allclose(cv.isotonic_fit(Y[:, 0]), inc[:, 0])                    # one curve
    r3 = cv.isotonic_r2(np.stack([Y, Y[::-1]], axis=2))                                # trailing axes
    assert r3[0].shape == (10, 2)
    np.testing.assert_allclose(r3[0][:, 1], r2d, atol=1e-12)
    np.testing.assert_allclose(r3[1][:, 1], r2i, atol=1e-12)


def test_isotonic_fit_matches_sklearn_on_lattice_curves():
    iso = pytest.importorskip("sklearn.isotonic")
    g = np.random.default_rng(18)
    t = cv.LATTICE
    Y = np.c_[np.sin(3 * t) + 0.05 * g.normal(size=t.size), np.cumsum(g.normal(0.02, 1, t.size)) / 40,
              np.exp(-0.5 * ((t - 0.3) / 0.1) ** 2), t ** 2 + 0.2 * np.sin(40 * t)]
    r2i, r2d = cv.isotonic_r2(Y)
    for j in range(Y.shape[1]):
        tss = ((Y[:, j] - Y[:, j].mean()) ** 2).sum()
        for increasing, mine in ((True, r2i[j]), (False, r2d[j])):
            ref = iso.IsotonicRegression(increasing=increasing).fit_transform(t, Y[:, j])
            np.testing.assert_allclose(cv.isotonic_fit(Y[:, j], increasing), ref, atol=1e-10)
            assert mine == pytest.approx(1 - ((Y[:, j] - ref) ** 2).sum() / tss, abs=1e-10)


def test_class_on_closed_form_curves():
    t = cv.LATTICE
    tent = 1.0 - np.abs(2.0 * t - 1.0)
    M = np.c_[1.0 / (1.0 + np.exp(-(t - 0.4) / 0.05)), 5.0 - 3.0 * t ** 2, tent, np.exp(-0.5 * ((t - 0.5) / 0.1) ** 2)]
    inc, dec = cv.isotonic_r2(M)
    assert inc[0] == 1.0 and dec[0] == pytest.approx(0.0, abs=1e-12)
    assert dec[1] == 1.0 and inc[1] == pytest.approx(0.0, abs=1e-12)
    # tent: the increasing fit follows 2u up to a = 1 - sqrt(1/2) and is flat at v = 2a after it;
    # RSS = (2 (1 - v)^3 + v^3) / 6 and TSS = 1/12 in the continuum
    v = 2.0 - np.sqrt(2.0)
    want = 1.0 - 2.0 * (2.0 * (1.0 - v) ** 3 + v ** 3)
    assert want == pytest.approx(0.313708, abs=1e-6)
    assert inc[2] == pytest.approx(want, abs=2e-3) and dec[2] == pytest.approx(inc[2], abs=1e-12)
    cls, r2 = cv.monotonicity_class(M)
    assert cls.tolist() == [cv.MONOTONE, cv.MONOTONE, cv.LANDMARK, cv.LANDMARK] and cls.dtype == np.int8
    np.testing.assert_allclose(r2, np.maximum(inc, dec))
    assert cv.class_of_r2([0.90, 0.8999999, 1.0, np.nan, -0.1]).tolist() == [1, 0, 1, -1, 0]
    assert [cv.CLASS_NAMES[c] for c in (1, 0, -1)] == ["monotone", "landmark", "undefined"]
    # a monotone curve with a ripple: the class turns to landmark when the ripple is large
    ripple = lambda a: t + a * np.sin(2 * np.pi * 5 * t)                 # noqa: E731
    assert cv.monotonicity_class(ripple(0.02))[0] == cv.MONOTONE
    assert cv.monotonicity_class(ripple(1.0))[0] == cv.LANDMARK
    f = cv.curve_features(M)
    assert set(f) == {"iso_r2_increasing", "iso_r2_decreasing", "iso_r2", "cls", "q", "net_change", "m0", "m1",
                      "range"}
    np.testing.assert_array_equal(f["cls"], cls)
    np.testing.assert_allclose(f["range"], M.max(axis=0) - M.min(axis=0))
    assert cv.curve_features(np.stack([M, M], axis=2))["q"].shape == (4, 2)


def test_half_rise_position_on_closed_form_curves():
    t = cv.LATTICE
    step = (t >= 0.3).astype(float)
    logistic = 1.0 / (1.0 + np.exp(-(t - 0.4) / 0.05))
    M = np.c_[3.0 + 2.0 * t, 3.0 - 2.0 * t, t ** 2, 5.0 - 3.0 * t ** 2, step, logistic,
              1.0 - np.abs(2.0 * t - 1.0), np.full(t.size, 2.0)]
    q = cv.half_rise_position(M)
    assert q[0] == 0.5 and q[1] == 0.5                                    # linear: half of the change at 1/2
    assert q[2] == 0.7075 and q[3] == 0.7075                              # first lattice point >= sqrt(1/2)
    assert q[4] == 0.3
    lo, hi = logistic[0], logistic[-1]                                    # half of the net change, in closed form
    exact = 0.4 + 0.05 * np.log(((lo + hi) / 2) / (1 - (lo + hi) / 2))
    assert 0 <= q[5] - exact < 0.0005 and q[5] == cv.LATTICE[np.searchsorted(cv.LATTICE, exact)]
    assert np.isnan(q[6]) and np.isnan(q[7])                              # m(1) = m(0); flat
    np.testing.assert_array_equal(np.isnan(cv.half_rise_position(np.where(t[:, None] == 0.25, np.nan, M))), True)
    # the first point that reaches the level, also when the curve falls back below it later
    bump = np.where((t >= 0.2) & (t < 0.25), 0.8, t)
    assert cv.half_rise_position(bump) == 0.2
    assert cv.half_rise_position(np.stack([M, M], axis=2)).shape == (8, 2)


def test_net_change_category():
    t = cv.LATTICE
    tent = 1.0 - np.abs(2.0 * t - 1.0)
    # s u + tent: range 1 + s/2 and |m(1) - m(0)| = s, so a net change needs s >= 2/3
    M = np.c_[0.6 * t + tent, 0.7 * t + tent, -0.7 * t - tent, tent, t, np.full(t.size, 4.0)]
    assert cv.net_change(M).tolist() == [False, True, True, False, True, False]
    edge = np.zeros(t.size)
    edge[1000], edge[-1] = 2.0, 1.0                                       # |m(1) - m(0)| = 0.5 x range: not '<'
    assert cv.net_change(edge)
    edge[1000] = 2.5
    assert not cv.net_change(edge)


def test_curve_variance_over_lattice_positions():
    g = np.random.default_rng(19)
    M = np.c_[g.normal(size=(2001, 3)), np.full(2001, 0.1), np.zeros(2001)]
    idx = cv.lattice_index(0.05 + 0.9 * np.arange(101) / 100)             # the grid of the 0.10 window
    np.testing.assert_allclose(cv.curve_variance(M, idx), M[idx].var(axis=0), rtol=1e-12, atol=1e-25)
    np.testing.assert_allclose(cv.curve_variance(M)[:3], M[:, :3].var(axis=0), rtol=1e-12)
    assert (cv.curve_variance(M, idx)[3:] == 0.0).all() and cv.flat(M, idx).tolist() == [False] * 3 + [True] * 2
    part = M[:, 0].copy()
    part[idx] = 7.0                                                       # constant on the grid only
    assert cv.curve_variance(part, idx) == 0.0 and cv.curve_variance(part) > 0 and not cv.flat(part)
    shifted = np.stack([idx - 10, idx, idx + 10], axis=1)                 # positions x lags
    out = cv.curve_variance(M, shifted)
    assert out.shape == (3, 5)
    np.testing.assert_allclose(out[2], M[idx + 10].var(axis=0), rtol=1e-12, atol=1e-25)
    assert np.isnan(cv.curve_variance(np.where(np.arange(2001) == 5, np.nan, M[:, 0])))


# ----------------------------------------------------------------------------
# Evaluability screen
# ----------------------------------------------------------------------------


def test_detection_is_the_exact_integer_rule():
    n_cells = np.array([1005, 1005, 30, 60, 60, 7, 0])
    nnz = np.array([100, 101, 3, 3, 2, 1, 0])
    for frac in (0.1, 0.05, 0.2):
        want = [Fraction(int(a)) >= Fraction(str(frac)) * int(b) for a, b in zip(nnz, n_cells)]
        assert cv.detected(nnz, n_cells, frac).tolist() == want
        np.testing.assert_array_equal(cv.detected(nnz, n_cells, frac), pt._at_least(nnz, n_cells, frac))
    assert cv.detected(nnz, n_cells).tolist() == [False, True, True, False, False, True, True]
    assert cv.detected(3, 60, 0.05) and not cv.detected(2, 60, 0.05) and cv.detected(12, 60, 0.2)
    r2 = np.array([0.5, 0.5, 0.01, 0.5, 0.5, np.nan, 0.5])
    assert cv.evaluable(nnz, n_cells, r2).tolist() == [False, True, True, False, False, False, True]
    assert cv.evaluable(nnz, n_cells, r2, detection=0.05).tolist() == [True, True, True, True, False, False, True]
    assert not cv.evaluable(50, 100, 0.0099999) and cv.evaluable(50, 100, 0.01)
    ok = np.array([True, False, True, True])
    assert cv.pairs_evaluable(ok, [0, 0, 2, 1], [2, 1, 3, 1]).tolist() == [True, False, True, False]


def test_n_nonzero_counts_cells_with_a_value():
    g = np.random.default_rng(20)
    X = np.where(g.uniform(size=(50, 6)) < 0.3, g.gamma(2.0, 1.0, (50, 6)), 0.0)
    want = (X != 0).sum(axis=0)
    np.testing.assert_array_equal(cv.n_nonzero(X), want)
    S = sp.csr_matrix(X)
    S.data[:3] = 0.0                                                      # stored zeros are not counted
    np.testing.assert_array_equal(cv.n_nonzero(S), (S.toarray() != 0).sum(axis=0))
    mask = g.uniform(size=50) < 0.5
    np.testing.assert_array_equal(cv.n_nonzero(sp.csr_matrix(X), mask), (X[mask] != 0).sum(axis=0))
    np.testing.assert_array_equal(cv.n_nonzero(X, np.flatnonzero(mask)), (X[mask] != 0).sum(axis=0))
    assert cv.n_nonzero(X).dtype == np.int64
