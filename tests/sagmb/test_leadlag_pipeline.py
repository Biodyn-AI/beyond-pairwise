"""Tests of the C2 pipeline blocks (``sagmb.leadlag.pipeline``; keys ``leadlag.dpt``, ``leadlag.half_samples``,
``leadlag.ordering_library``, ``leadlag.placebo_orderings``, ``leadlag.m7``, ``leadlag.donor_rule``,
``leadlag.gap_flag``, ``leadlag.direction_controls``, ``sim.leadlag_pseudotime_modes``, ``sim.leadlag_metrics``).

* orderings: the oracle against ``scipy.stats.rankdata``; the ordering expression against log1p written here; a
  gene-split ordering recovers a planted time, is deterministic and leaves out cells without a library; cells with
  a non-finite DPT are left out and counted; the in-sample expression holds the appended genes;
* halves: donor halves against ``halfsample.half_design_problems`` and an enumeration, cell halves donor by donor;
  a half's ordering against a direct call of the stage on the half's rows, unchanged when the other rows change;
* the two-group ordering against the construction of the pseudotime stage with the same generator;
* the statistics of a run against direct calls of ``curves`` and ``theta`` and against ``pseudotime.temporal_r2``;
* the half-sample block against ``halfsample.infer`` on statistics computed by a loop written here; with an odd
  number of donors (factors r_h other than 1) against V, the df and the interval written out here;
* the reversal test of ``leadlag.direction_controls`` on fitted curves, unadjusted and donor-adjusted;
* the design quantities against scipy and brute-force loops.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_leadlag_pipeline.py``
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import scipy.sparse as sp
from scipy import stats

from sagmb import common
from sagmb.leadlag import curves as cv
from sagmb.leadlag import halfsample as hs
from sagmb.leadlag import pipeline as pl
from sagmb.leadlag import pseudotime as pt
from sagmb.leadlag import theta as th

N_O = 240                                    # ordering genes of the fixture
IX, IY = np.array([0, 2, 4, 6, 8, 10, 1]), np.array([1, 3, 5, 7, 9, 11, 0])


def _dataset(n=360, n_donors=6, n_eval=12, seed=0):
    """Poisson counts along a planted time: ordering genes and evaluated genes with sigmoid and pulse shapes."""
    g = np.random.default_rng(seed)
    tau = g.uniform(size=n)
    donor = np.arange(n) % n_donors
    lib = np.exp(g.normal(np.log(2000.0), 0.3, n))
    p = N_O + n_eval
    centre, width = g.uniform(0.1, 0.9, p), g.uniform(0.05, 0.2, p)
    z = (tau[:, None] - centre) / width
    sign = np.where(g.uniform(size=p) < 0.5, 1.0, -1.0)
    phi = np.where(np.arange(p) % 3 == 0, np.exp(-0.5 * z * z), 1 / (1 + np.exp(-sign * z)))
    mu = lib[:, None] * np.exp(np.log(g.uniform(2e-4, 2e-3, p)) + 2.0 * phi + g.normal(0, 0.1, (n_donors, p))[donor])
    Y = g.poisson(mu).astype(np.int32)
    Y[:, N_O + 11] = (g.uniform(size=n) < 0.05) * Y[:, N_O + 11]          # a gene detected in about 5% of the cells
    return {"Y": sp.csr_matrix(Y), "tau": tau, "donor": donor, "lib": lib,
            "root": tau < np.quantile(tau, 0.6), "terminal": tau > np.quantile(tau, 0.6)}


@pytest.fixture(scope="module")
def data():
    d = _dataset()
    d["x_o"], d["lib_o"] = pl.ordering_expression(d["Y"][:, :N_O])
    d["X"] = pl.evaluation_expression(d["Y"][:, N_O:], d["lib"]).toarray().astype(float)
    d["source"] = pl.DPTOrderings(d["x_o"], d["lib_o"], d["root"], d["terminal"])
    d["full"] = d["source"].full()
    return d


def _same(a, b):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# ----------------------------------------------------------------------------
# Orderings
# ----------------------------------------------------------------------------


def test_oracle_ordering_is_the_midrank_time():
    g = np.random.default_rng(1)
    t = np.round(g.uniform(size=50), 1)                                   # ties
    t[7] = np.nan
    o = pl.oracle_ordering(t)
    f = np.isfinite(t)
    np.testing.assert_allclose(o.u[f], (stats.rankdata(t[f]) - 0.5) / f.sum(), rtol=0, atol=1e-15)
    assert np.isnan(o.u[7]) and o.kind == pl.ORACLE and o.n_finite == 49 and o.ok and o.dpt is None
    half = np.array([3, 4, 9, 20, 21, 30, 44])
    h = pl.oracle_ordering(t, half)                                       # re-ranked within the half
    np.testing.assert_allclose(h.u[half], (stats.rankdata(t[half]) - 0.5) / half.size, rtol=0, atol=1e-15)
    assert np.isnan(np.delete(h.u, half)).all()
    _same(h.cells, half)
    mask = np.zeros(50, bool)
    mask[half] = True
    _same(pl.oracle_ordering(t, mask).u, h.u)                             # a mask or an index
    _same(pl.OracleOrderings(t).half(pl.Half("donor", 0, 0, "a", half, (0,), 1.0)).u, h.u)
    # tau and u* have the same ranks
    _same(pl.oracle_ordering(np.exp(t)).u, o.u)


def test_ordering_expression_and_its_library():
    g = np.random.default_rng(2)
    Y = g.poisson(0.7, (30, 8)).astype(np.int32)
    Y[4] = 0
    x, lib = pl.ordering_expression(sp.csr_matrix(Y))
    _same(lib, Y.sum(axis=1))
    ok = lib > 0
    np.testing.assert_allclose(x.toarray()[ok], np.log1p(1e4 * Y[ok] / lib[ok, None]), rtol=2e-7)
    assert x[4].nnz == 0 and lib[4] == 0 and x.dtype == np.float32
    E = g.poisson(2.0, (30, 3)).astype(np.int32)                          # in-sample: appended genes enter the library
    x2, lib2 = pl.ordering_expression(Y, E)
    assert x2.shape == (30, 11)
    _same(lib2, Y.sum(axis=1) + E.sum(axis=1))
    np.testing.assert_allclose(x2.toarray(), np.log1p(1e4 * np.c_[Y, E] / lib2[:, None]), rtol=2e-7)
    flags = np.array([True] * 6 + [False] * 5)                            # genes outside the library stay features
    x3, lib3 = pl.ordering_expression(Y, E, in_library=flags)
    _same(lib3, Y[:, :6].sum(axis=1))
    assert x3.shape == (30, 11)
    X = pl.evaluation_expression(Y, np.full(30, 500.0))
    np.testing.assert_allclose(X.toarray(), np.log1p(1e4 * Y / 500.0), rtol=2e-7)


def test_gene_split_ordering_recovers_the_planted_time(data):
    o, tau = data["full"], data["tau"]
    assert o.status == pl.OK and o.kind == pl.DPT and o.n_finite == tau.size and o.n_excluded == 0
    assert stats.spearmanr(o.u, tau)[0] > 0.93                            # the planted time, in its direction
    np.testing.assert_allclose(np.sort(o.u), (np.arange(tau.size) + 0.5) / tau.size)
    assert data["root"][o.root] and o.n_root_candidates == 1 and o.root == o.medoid      # no jitter on the full data
    assert o.auc > 0.99 and not o.auc_flag and o.n_components == 1 and not o.components_flag
    assert o.n_nonfinite == 0 and o.n_hvg == N_O and np.isfinite(o.dpt).all()
    again = data["source"].full()                                          # deterministic
    _same(again.u, o.u)
    _same(again.dpt, o.dpt)
    res = pt.run_ordering(data["x_o"], np.arange(N_O), data["lib_o"] > 0, data["root"], data["terminal"])
    _same(res.u, o.u)                                                      # the protocol of the stage, as it is


def test_cells_without_library_and_cells_with_nonfinite_dpt_are_left_out_and_counted():
    d = _dataset(seed=3)
    n = d["tau"].size
    Y = d["Y"][:, :N_O].toarray()
    alien = np.zeros(n, bool)
    alien[np.random.default_rng(1).choice(n, 30, replace=False)] = True
    Y[alien] = 0                                                          # a second cluster on its own genes
    Y[np.ix_(alien, np.arange(40))] = np.random.default_rng(2).poisson(60, (30, 40))
    Y[np.ix_(~alien, np.arange(40))] = 0
    empty = np.flatnonzero(~alien)[[5, 77]]
    Y[empty] = 0                                                          # two cells without an ordering library
    root, term = d["root"] & ~alien, d["terminal"] & ~alien
    x, lib = pl.ordering_expression(Y)
    o = pl.dpt_ordering(x, lib > 0, root, term)
    assert o.status == pl.OK and o.n_excluded == 2 and o.n_nonfinite == 30
    assert o.n_components == 2 and o.components_flag
    assert np.isinf(o.dpt[alien]).all() and np.isnan(o.dpt[empty]).all()
    assert np.isnan(o.u[alien]).all() and np.isnan(o.u[empty]).all()
    inside = ~alien
    inside[empty] = False
    assert o.n_finite == inside.sum() == n - 32
    _same(o.finite, inside)
    np.testing.assert_allclose(np.sort(o.u[inside]), (np.arange(n - 32) + 0.5) / (n - 32))
    assert stats.spearmanr(o.u[inside], d["tau"][inside])[0] > 0.9
    # the curves and the diagnostics read the cells with a u only
    X = pl.evaluation_expression(d["Y"][:, N_O:], d["lib"])
    st = pl.run_statistics(o, d["donor"], X, IX, IY)
    assert st.n_cells == n - 32 and st.n_detection_cells == n
    dg = pl.run_diagnostics(o, d["donor"], d["lib"])
    assert (dg["n_cells"], dg["n_finite"], dg["n_excluded"], dg["n_nonfinite"]) == (n, n - 32, 2, 30)
    # a run without root-state cells gives no ordering
    bad = pl.dpt_ordering(x, lib > 0, np.zeros(n, bool), term)
    assert bad.status == "no_root_state_cells" and not bad.ok and bad.n_finite == 0 and bad.root == -1
    with pytest.raises(ValueError):
        pl.run_statistics(bad, d["donor"], X, IX, IY)


def test_in_sample_ordering_takes_the_appended_genes(data):
    x, lib = pl.ordering_expression(data["Y"][:, :N_O], data["Y"][:, N_O:])
    o = pl.DPTOrderings(x, lib, data["root"], data["terminal"]).full()
    assert x.shape[1] == N_O + 12 and N_O < o.n_hvg <= N_O + 12 and o.status == pl.OK
    assert stats.spearmanr(o.u, data["tau"])[0] > 0.93
    assert not np.array_equal(o.u, data["full"].u)


# ----------------------------------------------------------------------------
# Halves
# ----------------------------------------------------------------------------


def test_donor_halves_are_balanced_complementary_and_all_distinct_when_few():
    donor = np.repeat([0, 3, 10, 11], [5, 6, 7, 8])                       # four donors: 6 distinct halves < S
    halves = pl.donor_halves(donor, 100, np.random.default_rng(0))
    assert len(halves) == hs.n_design_halves(4, 100) == 6
    assert [h.half_id for h in halves] == list(range(6)) and [h.pair_id for h in halves] == [0, 0, 1, 1, 2, 2]
    assert [h.side for h in halves] == list("ababab") and all(h.kind == "donor" and h.r == 1.0 for h in halves)
    assert hs.half_design_problems([h.donors for h in halves], [0, 3, 10, 11]) == []
    # code order, not the order of the plain strings ('0', '10', '11', '3')
    assert [h.donors for h in halves[::2]] == [(0, 3), (0, 10), (0, 11)]
    assert {frozenset(h.donors) for h in halves} == {frozenset(c) for c in itertools.combinations([0, 3, 10, 11], 2)}
    for a, b in zip(halves[::2], halves[1::2]):
        _same(np.sort(np.r_[a.cells, b.cells]), np.arange(donor.size))
        _same(a.cells, np.flatnonzero(np.isin(donor, a.donors)))
    # five donors: every half of 2 and its complement of 3, with the factors D_h / (D - D_h)
    donor5 = np.arange(40) % 5
    h5 = pl.donor_halves(donor5, 100, np.random.default_rng(0))
    assert len(h5) == 20 and hs.half_design_problems([h.donors for h in h5], range(5)) == []
    assert all(len(h.donors) == 2 and h.r == pytest.approx(2 / 3) for h in h5[::2])
    assert all(len(h.donors) == 3 and h.r == pytest.approx(3 / 2) for h in h5[1::2])
    # eight donors, S = 10: five distinct pairs drawn from the generator
    donor8 = np.arange(64) % 8
    h8 = pl.donor_halves(donor8, 10, np.random.default_rng(4))
    assert len(h8) == 10 and hs.half_design_problems([h.donors for h in h8], range(8)) == []
    assert [h.donors for h in pl.donor_halves(donor8, 10, np.random.default_rng(4))] == [h.donors for h in h8]
    assert [h.donors for h in pl.donor_halves(donor8, 10, np.random.default_rng(5))] != [h.donors for h in h8]
    assert pl.donor_halves(np.zeros(9, int), 100, np.random.default_rng(0)) == []         # one donor: no half
    assert pl.donor_names([0, 7, 12]).tolist() == ["d00", "d07", "d12"]
    assert pl.donor_names([3, 120]).tolist() == ["d003", "d120"]


def test_cell_halves_split_every_donor():
    donor = np.repeat([0, 1, 2], [10, 7, 4])
    halves = pl.cell_halves(donor, 8, np.random.default_rng(3))
    assert len(halves) == 8 and [h.half_id for h in halves] == list(range(8))
    assert all(h.kind == "cell" and h.donors == (0, 1, 2) for h in halves)
    for a, b in zip(halves[::2], halves[1::2]):
        assert (a.pair_id, a.side, b.pair_id, b.side) == (a.half_id // 2, "a", a.half_id // 2, "b")
        _same(np.sort(np.r_[a.cells, b.cells]), np.arange(21))
        na = np.bincount(donor[a.cells], minlength=3)
        assert na[0] == 5 and na[1] in (3, 4) and na[2] == 2              # an odd cell goes to either side
        assert a.r == pytest.approx(a.n_cells / (21 - a.n_cells)) and b.r == pytest.approx(1 / a.r)
    assert len({tuple(h.cells) for h in halves}) == 8


def test_a_half_ordering_uses_only_its_rows(data):
    donor, src = data["donor"], data["source"]
    halves = pl.donor_halves(donor, 100, np.random.default_rng(0))
    half = halves[7]
    o = src.half(half, np.random.default_rng(11))
    idx = half.cells
    assert o.status == pl.OK and np.isnan(np.delete(o.u, idx)).all()
    _same(o.cells, idx)
    np.testing.assert_allclose(np.sort(o.u[idx]), (np.arange(idx.size) + 0.5) / idx.size)
    # the stage's protocol on the rows of the half, with the root jitter from the same generator
    res = pt.run_ordering(data["x_o"][idx], np.arange(N_O), (data["lib_o"] > 0)[idx], data["root"][idx],
                          data["terminal"][idx], jitter_frac=pt.ROOT_JITTER_FRAC, root_rng=np.random.default_rng(11))
    _same(res.u, o.u[idx])
    n_ext = math.ceil(0.1 * data["root"][idx].sum())
    assert o.n_root_candidates == math.ceil(0.1 * n_ext) == 2 and o.root == idx[res.root]
    assert stats.spearmanr(o.u[idx], data["tau"][idx])[0] > 0.93
    # the expression, the library and the states of the other rows changed: the same ordering of the half
    x2 = data["x_o"].toarray()
    inside = np.isin(np.arange(donor.size), idx)
    out = np.flatnonzero(~inside)
    x2[out] = np.random.default_rng(5).permutation(x2[out], axis=1)
    lib2 = data["lib_o"].copy()
    lib2[out[:3]] = 0.0
    src2 = pl.DPTOrderings(sp.csr_matrix(x2), lib2, np.where(inside, data["root"], ~data["root"]),
                           np.where(inside, data["terminal"], False))
    _same(src2.half(half, np.random.default_rng(11)).u, o.u)
    with pytest.raises(ValueError):
        src.half(half, None)                                              # a half needs its generator
    # the oracle half: u* outside the half does not matter
    t2 = data["tau"].copy()
    t2[out] = np.random.default_rng(6).uniform(size=out.size)
    _same(pl.OracleOrderings(t2).half(half).u, pl.OracleOrderings(data["tau"]).half(half).u)


# ----------------------------------------------------------------------------
# Two-group placebo
# ----------------------------------------------------------------------------


def test_two_group_ordering_puts_the_root_state_cells_first():
    g = np.random.default_rng(8)
    root = g.uniform(size=90) < 0.4
    o = pl.two_group_ordering(root, np.random.default_rng(1))
    assert o.kind == pl.TWO_GROUP and o.ok and o.n_finite == 90
    assert o.u[root].max() < o.u[~root].min()
    np.testing.assert_allclose(np.sort(o.u), (np.arange(90) + 0.5) / 90)
    # the construction of the pseudotime stage with the generator of its label
    stage = pt.two_group_orderings(root, "B_plasma")
    for j in (0, 13):
        _same(pl.two_group_ordering(root, common.rng(pt.two_group_label("B_plasma", j))).u, stage[:, j])
    half = np.sort(g.choice(90, 41, replace=False))
    h = pl.TwoGroupOrderings(root).half(half, np.random.default_rng(2))
    assert np.isnan(np.delete(h.u, half)).all()
    np.testing.assert_allclose(np.sort(h.u[half]), (np.arange(41) + 0.5) / 41)
    assert h.u[half][root[half]].max() < h.u[half][~root[half]].min()
    assert not np.array_equal(np.argsort(h.u[half]), np.argsort(o.u[half]))            # redrawn within the half
    _same(pl.two_group_ordering(root, np.random.default_rng(2), half).u, h.u)
    stage_half = pt.two_group_orderings(root[half], "B_plasma", "donor", 4)
    _same(pl.two_group_ordering(root, common.rng(pt.two_group_label("B_plasma", 5, "donor", 4)), half).u[half],
          stage_half[:, 5])
    with pytest.raises(ValueError):
        pl.two_group_ordering(root, None)


# ----------------------------------------------------------------------------
# Statistics of a run
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("h,adjust", [(0.05, True), (0.10, True), (0.05, False), (0.025, False)])
def test_run_statistics_equal_direct_calls_of_curves_and_theta(data, h, adjust):
    u, donor, X = data["full"].u, data["donor"], data["X"]
    st = pl.run_statistics(data["full"], donor, X, IX, IY, h=h, adjust=adjust)
    fit = cv.Run(u, donor, h, adjust=adjust).fit(X)
    _same(st.fit.m, fit.m)
    assert st.h == h and st.adjusted == adjust and st.n_cells == u.size and st.lams == (0.05, 0.1, 0.2)
    direct = th.pair_statistics_windows(fit.m, IX, IY)
    for lam in th.LAMBDAS:
        for name in ("a_p", "rho0", "s", "theta_p", "a_s", "theta_s", "peak_lag", "at_boundary", "evaluable"):
            _same(getattr(st.windows[lam], name), getattr(direct[lam], name))
        _same(st.stack("theta_p")[:, th.LAMBDAS.index(lam)], direct[lam].theta_p)
        _same(st.orientation()[lam], direct[lam].s)
    cls, iso = cv.monotonicity_class(fit.m)
    q = cv.half_rise_position(fit.m)
    _same(st.cls, cls)
    _same(st.iso_r2, iso)
    _same(st.q, q)
    _same(st.delta_half, q[IY] - q[IX])
    _same(st.landmark, cls[IX] == cv.LANDMARK)
    both = (cls[IX] == cv.MONOTONE) & (cls[IY] == cv.MONOTONE)
    _same(st.both_monotone, both)
    _same(st.delta_half_monotone, np.where(both, q[IY] - q[IX], np.nan))
    _same(st.theta_s_landmark, np.where((cls[IX] == cv.LANDMARK)[:, None], st.stack("theta_s"), np.nan))
    assert st.landmark.any() and (~st.landmark).any()
    # the screen: whole-number detection over all cells, the donor-adjusted R2_t at h = 0.05 whatever the curves
    r2, _, n_cells = pt.temporal_r2(sp.csr_matrix(X), u, donor)
    np.testing.assert_allclose(st.r2_t, r2, rtol=0, atol=1e-10)
    nnz = (X != 0).sum(axis=0)
    _same(st.n_nonzero, nnz)
    assert st.n_detection_cells == n_cells == u.size
    ok = (10 * nnz >= u.size) & (r2 >= 0.01)
    _same(st.screened, ok)
    _same(st.pair_screened, ok[IX] & ok[IY])
    assert ok[:11].all() and not ok[11]                                   # the sparse gene fails the detection


def test_run_statistics_with_an_orientation_weights_and_options(data):
    u, donor, X = data["full"].u, data["donor"], data["X"]
    full = pl.run_statistics(u, donor, X, IX, IY)                         # a plain vector u
    g = np.random.default_rng(3)
    w = g.poisson(1.0, u.size).astype(float)
    s_given = {lam: np.where(np.arange(IX.size) % 2 == 0, 1.0, -1.0) for lam in th.LAMBDAS}
    mask = np.arange(IX.size) < 3
    st = pl.run_statistics(u, donor, X, IX, IY, weights=w, s=s_given, spearman=mask, screen=False, classes=False,
                           keep=False)
    fit = cv.Run(u, donor, 0.05, weights=w).fit(X)
    direct = th.pair_statistics_windows(fit.m, IX, IY, s=s_given, spearman=mask)
    for lam in th.LAMBDAS:
        _same(st.windows[lam].theta_p, direct[lam].theta_p)
        _same(st.windows[lam].theta_s, direct[lam].theta_s)
        _same(st.windows[lam].s, s_given[lam])
        assert np.isnan(st.windows[lam].theta_s[3:]).all() and np.isfinite(st.windows[lam].theta_s[:3]).all()
    assert st.run is None and st.fit is None and st.cls is None and st.screened is None
    with pytest.raises(ValueError):
        st.delta_half_monotone
    # the orientation of the full data, passed as its statistics; one window; CSR input
    one = pl.run_statistics(u, donor, sp.csr_matrix(X), IX, IY, s=full, lams=(0.1,), weights=w)
    assert one.lams == (0.1,) and list(one.windows) == [0.1]
    np.testing.assert_allclose(one.windows[0.1].theta_p,
                               th.pair_statistics(fit.m, IX, IY, 0.1, s=full.windows[0.1].s).theta_p, atol=1e-12)
    # detection over the cells of a half when the ordering is that of a half
    half = pl.Half("donor", 0, 0, "a", np.flatnonzero(donor < 3), (0, 1, 2), 1.0)
    oh = pl.OracleOrderings(data["tau"]).half(half)
    sh = pl.run_statistics(oh, donor, X, IX, IY)
    _same(sh.n_nonzero, (X[half.cells] != 0).sum(axis=0))
    assert sh.n_detection_cells == half.n_cells == sh.n_cells


def test_reversal_of_time_changes_the_sign_of_theta_on_fitted_curves():
    """``leadlag.direction_controls``: theta_P(1 - u) = -theta_P(u) and theta_S(1 - u) = -theta_S(u) for unadjusted
    and donor-adjusted curves.  The cells are kept off the bin edges k/400, where u and 1 - u fall into bins
    that are not mirror images; the fit along 1 - u is then the mirror image up to rounding (2e-15 here: the
    smoother adds the same terms in the other order), and theta of exactly mirrored curves changes sign exactly."""
    g = np.random.default_rng(12)
    n = 700
    u = (np.floor(g.uniform(size=n) * 400) + g.uniform(0.2, 0.8, n)) / 400
    donor = g.integers(0, 5, n)
    off = g.normal(0, 0.4, (5, 8))
    c, w = g.uniform(0.2, 0.8, 8), g.uniform(0.05, 0.2, 8)
    z = (u[:, None] - c) / w
    X = np.where(np.arange(8) % 2 == 0, np.exp(-0.5 * z * z), 1 / (1 + np.exp(-z))) + off[donor] \
        + g.normal(0, 0.3, (n, 8))
    ix, iy = np.array([0, 2, 4, 6, 1, 3]), np.array([1, 3, 5, 7, 2, 0])
    for adjust in (True, False):
        a = pl.run_statistics(u, donor, X, ix, iy, adjust=adjust)
        b = pl.run_statistics(1.0 - u, donor, X, ix, iy, adjust=adjust)
        np.testing.assert_allclose(b.fit.m, a.fit.m[::-1], rtol=0, atol=1e-12)
        for lam in th.LAMBDAS:
            wa, wb = a.windows[lam], b.windows[lam]
            assert np.abs(wa.theta_p).min() > 1e-3 and np.abs(wa.theta_s).min() > 1e-3
            np.testing.assert_allclose(wb.theta_p, -wa.theta_p, rtol=0, atol=1e-12)
            np.testing.assert_allclose(wb.theta_s, -wa.theta_s, rtol=0, atol=1e-12)
            np.testing.assert_allclose(wb.rho0, wa.rho0, rtol=0, atol=1e-12)
            _same(wb.s, wa.s)
            _same(wb.peak_lag, -wa.peak_lag)
        # exactly on the mirrored curves themselves
        m = th.pair_statistics_windows(th.reverse_time(a.fit.m), ix, iy)
        for lam in th.LAMBDAS:
            _same(m[lam].theta_p, -a.windows[lam].theta_p)
            _same(m[lam].theta_s, -a.windows[lam].theta_s)


# ----------------------------------------------------------------------------
# The half-sample block
# ----------------------------------------------------------------------------


def _loop(data, halves, order_of, full, want_s):
    """Half statistics by a plain loop: curves of the half, theta with the full-data orientation."""
    P, W = IX.size, len(th.LAMBDAS)
    tp, ts, pk = (np.full((len(halves), P, W), np.nan) for _ in range(3))
    dh = np.full((len(halves), P), np.nan)
    for k, half in enumerate(halves):
        u = order_of(half)
        fit = cv.Run(u, data["donor"], full.h, adjust=full.adjusted).fit(data["X"])
        q = cv.half_rise_position(fit.m)
        dh[k] = q[IY] - q[IX]
        for j, lam in enumerate(th.LAMBDAS):
            ps = th.pair_statistics(fit.m, IX, IY, lam, s=full.windows[lam].s, spearman=want_s)
            tp[k, :, j], ts[k, :, j], pk[k, :, j] = ps.theta_p, ps.theta_s, ps.peak_lag
    return tp, ts, dh, pk


def _oracle_half(tau, half):
    u = np.full(tau.size, np.nan)
    u[half.cells] = (stats.rankdata(tau[half.cells]) - 0.5) / half.n_cells
    return u


def _check_inference(got: hs.Inference, want: hs.Inference):
    assert got.references == want.references == hs.REFERENCES and got.n_stored == want.n_stored
    for name in ("estimate", "variance", "mean_half", "n_finite", "enough", "estimable", "lower", "upper", "p",
                 "reject", "df", "crit", "p_null", "reject_null", "covers"):
        _same(getattr(got, name), getattr(want, name))


def test_m7_block_equals_halfsample_infer_on_a_loop(data):
    donor, X, tau = data["donor"], data["X"], data["tau"]
    src = pl.OracleOrderings(tau)
    full = pl.run_statistics(src.full(), donor, X, IX, IY)
    halves = pl.donor_halves(donor, 100, np.random.default_rng(0))        # six donors: all 20 halves
    assert len(halves) == 20
    far = np.where(np.arange(IX.size) % 2 == 0, 0.0, 10.0)                # values already oriented by the caller:
    null_p = full.stack("theta_p") + far[:, None]                         # the estimate itself, or a value far away
    null_s = full.stack("theta_s") + far[:, None]
    null_d = full.delta_half + far
    state, states = pl.state_labels(data["root"], data["terminal"])
    res = pl.m7_block(X, donor, IX, IY, full, halves, src, null_theta_p=null_p, null_theta_s=null_s,
                      null_delta_half=null_d, state=state, states=states)
    tp, ts, dh, pk = _loop(data, halves, lambda h: _oracle_half(tau, h), full, full.landmark)
    _same(res.halves.theta_p, tp)
    _same(res.halves.theta_s, ts)
    _same(res.halves.delta_half, dh)
    _same(res.halves.peak_lag, pk)
    _same(res.halves.r, np.ones(20))
    df = hs.reference_df(np.bincount(donor))
    assert res.df == df == pl.reference_df(donor, full.u) and res.method == "M7" and res.label == ""
    _check_inference(res.theta_p, hs.infer(full.stack("theta_p"), tp, np.ones(20), df, null=null_p))
    est_s = np.where(full.landmark[:, None], full.stack("theta_s"), np.nan)
    _check_inference(res.theta_s, hs.infer(est_s, ts, np.ones(20), df, null=null_s))
    est_d = np.where(full.both_monotone, full.delta_half, np.nan)
    _check_inference(res.delta_half, hs.infer(est_d, dh, np.ones(20), df, null=null_d))
    # theta_S only where the TF is of landmark class, Delta_half only where both genes are monotone
    assert np.isnan(ts[:, ~full.landmark]).all() and np.isfinite(ts[:, full.landmark]).all()
    _same(res.theta_s.no_estimate, np.repeat(~full.landmark[:, None], 3, axis=1))
    _same(res.delta_half.no_estimate, ~full.both_monotone)
    assert res.theta_p.estimable.all() and res.theta_p.covers.shape == (IX.size, 3, 4)
    _same(res.theta_p.ref().covers, np.repeat((far == 0)[:, None], 3, axis=1))          # non-coverage is ~covers
    _same(res.theta_p.ref().reject_null, np.repeat((far != 0)[:, None], 3, axis=1))
    # the range of the peak lags over the halves (E3)
    for p in range(IX.size):
        for j in range(3):
            v = pk[np.isfinite(pk[:, p, j]), p, j]
            lo, hi = np.quantile(v, [0.025, 0.975])
            assert res.peak_lag_n[p, j] == v.size == 20
            assert (res.peak_lag_low[p, j], res.peak_lag_high[p, j]) == pytest.approx((lo, hi), abs=1e-15)
    # the table of the halves
    t = res.halves.table
    assert list(t.columns) == list(pl.HALF_COLUMNS) and len(t) == 20 and (t["status"] == pl.OK).all()
    for k, half in enumerate(halves):
        idx = half.cells
        by = [int((data["root"][idx]).sum()), int((data["terminal"][idx]).sum())]
        assert t.loc[k, "state_min"] == min(by) and not t.loc[k, "state_flag"] and t.loc[k, "n_donors"] == 3
        assert t.loc[k, "kish_donors"] == pytest.approx(3.0) and t.loc[k, "n_finite"] == idx.size == t.loc[k, "n_cells"]
        assert t.loc[k, "spearman_full"] == pytest.approx(stats.spearmanr(_oracle_half(tau, half)[idx], full.u[idx])[0])
    assert (res.n_halves, res.n_used, res.n_failed, res.n_auc_flagged, res.n_state_flagged) == (20, 20, 0, 0, 0)
    assert res.without_auc_flagged() is None
    # the sensitivity without AUC-flagged halves: S is the number of halves that remain
    res.halves.table.loc[[2, 9, 17], "auc_flag"] = True
    sens = pl.half_inference(full, res.halves, df, null_theta_p=null_p, drop_auc_flagged=True)
    use = np.setdiff1d(np.arange(20), [2, 9, 17])
    _check_inference(sens.theta_p, hs.infer(full.stack("theta_p"), tp[use], np.ones(17), df, null=null_p))
    assert (sens.n_auc_flagged, sens.n_used, sens.n_halves, sens.dropped_auc_flagged) == (3, 17, 20, True)
    np.testing.assert_allclose(sens.peak_lag_low[0], np.quantile(pk[use, 0], 0.025, axis=0), rtol=0, atol=1e-15)
    res.n_auc_flagged = 3
    _same(res.without_auc_flagged().theta_p.variance, sens.theta_p.variance)
    # theta_S for every pair on request; the block from the full-data ordering; kept orderings give the same
    res_all = pl.m7_block(X, donor, IX, IY, src.full(), halves, pl.half_orderings(src, halves),
                          theta_s_pairs=pl.ALL_PAIRS)
    _, ts_all, _, _ = _loop(data, halves, lambda h: _oracle_half(tau, h), full, True)
    _same(res_all.halves.theta_s, ts_all)
    _check_inference(res_all.theta_s, hs.infer(full.stack("theta_s"), ts_all, np.ones(20), df))
    _same(res_all.theta_p.variance, res.theta_p.variance)
    assert res_all.theta_p.covers is None


def test_m7_block_with_an_odd_number_of_donors_pairs_each_factor_with_its_half():
    """``leadlag.m7``: 'for a donor half holding D_h of the D donors r_h = D_h/(D - D_h)'.  Seven donors of unequal
    size, every balanced half (35 of three donors and their complements of four), and one gene expressed in one
    donor only, so that a pair is undefined on the 35 halves without that donor.  V, the df and the interval are
    written out here from the half estimates of a plain loop and the donors of each half."""
    d = _dataset(n=420, n_donors=7, seed=5)
    keep = (d["donor"] < 4) | (np.arange(420) % 2 == 0)                   # donors of 60 and of 30 cells
    donor, tau = d["donor"][keep], d["tau"][keep]
    X = pl.evaluation_expression(d["Y"][keep][:, N_O:], d["lib"][keep]).toarray().astype(float)
    X[donor != 0, 9] = 0.0                                                # the target of pair 4: one donor only
    assert np.bincount(donor).tolist() == [60] * 4 + [30] * 3 and (X[donor == 0, 9] > 0).any()
    src = pl.OracleOrderings(tau)
    full = pl.run_statistics(src.full(), donor, X, IX, IY)
    halves = pl.donor_halves(donor, 100, np.random.default_rng(0))
    assert len(halves) == 70 and hs.half_design_problems([h.donors for h in halves], range(7)) == []
    # the factor of each half from its own donors: 3/4 for a half of three donors, 4/3 for its complement
    r = np.array([len(h.donors) / (7 - len(h.donors)) for h in halves])
    assert sorted(len(h.donors) for h in halves) == [3] * 35 + [4] * 35 and set(np.round(r, 9)) == {0.75, 1.333333333}
    null_p = full.stack("theta_p") + np.where(np.arange(IX.size) % 2 == 0, 0.0, 10.0)[:, None]
    res = pl.m7_block(X, donor, IX, IY, full, halves, src, null_theta_p=null_p)
    _same(res.halves.r, r)
    data7 = {"donor": donor, "X": X}
    tp, ts, dh, _ = _loop(data7, halves, lambda h: _oracle_half(tau, h), full, full.landmark)
    _same(res.halves.theta_p, tp)
    with_donor = np.array([0 in h.donors for h in halves])
    assert with_donor.sum() == 35 and sorted(np.round(r[with_donor], 9)) == [0.75] * 15 + [1.333333333] * 20
    assert np.isnan(tp[~with_donor, 4]).all() and np.isfinite(tp[with_donor, 4]).all()   # pair 4: S' = 35 of 70
    assert np.isfinite(np.delete(tp, 4, axis=1)).all()

    def variance(theta_half, factors):                  # V = (1/S') sum_h r_h (theta_h - theta_bar)^2, pair by pair
        out = np.full(theta_half.shape[1:], np.nan)
        for index in np.ndindex(*out.shape):
            values = theta_half[(slice(None),) + index]
            finite = np.flatnonzero(np.isfinite(values))
            if finite.size:
                mean = values[finite].mean()
                out[index] = sum(factors[k] * (values[k] - mean) ** 2 for k in finite) / finite.size
        return out

    counts = np.bincount(donor)
    df = counts.sum() ** 2 / (counts ** 2).sum() - 1                      # D_Kish - 1 = 5.37, not D - 1 = 6
    assert res.df["kish"] == pytest.approx(df, rel=1e-12) and 5.3 < df < 5.4 and res.df["donors"] == 6
    crit = stats.t.ppf(0.975, df)
    for inference, estimate, theta_half in ((res.theta_p, full.stack("theta_p"), tp),
                                            (res.theta_s, np.where(full.landmark[:, None], full.stack("theta_s"),
                                                                   np.nan), ts),
                                            (res.delta_half, np.where(full.both_monotone, full.delta_half, np.nan),
                                             dh)):
        V = variance(theta_half, r)
        got = np.asarray(inference.variance)
        has = np.isfinite(V) & np.isfinite(estimate)
        np.testing.assert_allclose(got[has], V[has], rtol=1e-11, atol=1e-18)
        _same(inference.n_finite, np.isfinite(theta_half).sum(axis=0))
        ok = has & np.asarray(inference.estimable)
        ref = inference.ref()
        np.testing.assert_allclose(ref.lower[ok], (estimate - crit * np.sqrt(V))[ok], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(ref.upper[ok], (estimate + crit * np.sqrt(V))[ok], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(ref.p[ok], 2 * stats.t.sf(np.abs(estimate[ok]) / np.sqrt(V[ok]), df), rtol=1e-8,
                                   atol=1e-300)
    V = variance(tp, r)
    # a block that dropped the factors, or gave each half the factor of its complement, has another V
    for wrong in (np.ones(70), r.reshape(35, 2)[:, ::-1].ravel()):
        assert np.abs(variance(tp, wrong) / V - 1).min() > 1e-3
    # the pair that is undefined on the halves without donor 0: S' = 35 < 0.9 S, not estimable, not covered
    assert res.theta_p.n_finite[4].tolist() == [35] * 3 and not res.theta_p.estimable[4].any()
    estimable = np.delete(np.arange(IX.size), 4)
    assert res.theta_p.estimable[estimable].all() and (res.theta_p.n_finite[estimable] == 70).all()
    ref = res.theta_p.ref()
    assert np.isnan(ref.lower[4]).all() and not ref.covers[4].any() and np.isfinite(res.theta_p.variance[4]).all()
    _same(ref.covers[estimable], np.repeat((np.arange(IX.size) % 2 == 0)[estimable, None], 3, axis=1))
    _check_inference(res.theta_p, hs.infer(full.stack("theta_p"), tp, r, pl.reference_df(donor, full.u), null=null_p))
    assert (res.n_halves, res.n_used, res.n_failed) == (70, 70, 0)


def test_m7c_on_cell_halves_and_state_flags(data):
    donor, X, tau = data["donor"], data["X"], data["tau"]
    src = pl.OracleOrderings(tau)
    full = pl.run_statistics(src.full(), donor, X, IX, IY, adjust=False, h=0.10)
    halves = pl.cell_halves(donor, 8, np.random.default_rng(2))
    state = np.where(tau < np.quantile(tau, 0.08), "a", "b")              # a state of about 29 cells
    res = pl.m7_block(X, donor, IX, IY, full, halves, src, state=state, states=("a", "b"))
    assert res.method == "M7c" and res.kind == "cell" and res.label == hs.M7C_LABEL
    r = np.array([h.n_cells / (tau.size - h.n_cells) for h in halves])
    _same(res.halves.r, r)
    tp, _, _, _ = _loop(data, halves, lambda h: _oracle_half(tau, h), full, full.landmark)
    _same(res.halves.theta_p, tp)
    _check_inference(res.theta_p, hs.infer(full.stack("theta_p"), tp, r, pl.reference_df(donor, full.u)))
    t = res.halves.table
    mins = [min(int((state[h.cells] == s).sum()) for s in "ab") for h in halves]
    assert t["state_min"].tolist() == mins and t["state_flag"].tolist() == [m < 20 for m in mins]
    assert res.n_state_flagged == sum(m < 20 for m in mins) > 0 and (t["n_donors"] == 6).all()
    comp = pl.half_composition(halves[0], state, donor, ("a", "b"))
    assert comp["state_min"] == mins[0] and comp["n_by_state"]["a"] == mins[0] and comp["n_donors"] == 6
    assert pl.half_composition(halves[0], state, donor, ("a", "b"), state_min=5)["state_flag"] is False
    with pytest.raises(ValueError):
        pl.half_statistics(X, donor, IX, IY, full, halves + pl.donor_halves(donor, 4, np.random.default_rng(0)), src)
    labels, names = pl.state_labels(data["root"], data["terminal"])
    assert names == ("root", "terminal") and set(labels) <= {"root", "terminal", ""}
    _same(labels == "root", data["root"])


def test_m7_block_with_the_dpt_of_every_half(data):
    donor, X = data["donor"], data["X"]
    four = donor < 4                                                      # four donors: three complementary pairs
    Y = data["Y"][four]
    d4, root, term = donor[four], data["root"][four], data["terminal"][four]
    x, lib = pl.ordering_expression(Y[:, :N_O])
    X4 = X[four]
    src = pl.DPTOrderings(x, lib, root, term)
    full_o = src.full()
    full = pl.run_statistics(full_o, d4, X4, IX, IY)
    halves = pl.donor_halves(d4, 100, np.random.default_rng(0))
    calls = []

    def rng_for(kind, half_id):
        calls.append((kind, half_id))
        return np.random.default_rng([3, half_id])

    res = pl.m7_block(X4, d4, IX, IY, full, halves, src, rng_for)
    assert calls == [("donor", k) for k in range(6)]
    orders = [src.half(h, np.random.default_rng([3, h.half_id])) for h in halves]
    tp, ts, dh, pk = _loop({"donor": d4, "X": X4}, halves, lambda h: orders[h.half_id].u, full, full.landmark)
    _same(res.halves.theta_p, tp)
    _same(res.halves.theta_s, ts)
    _same(res.halves.delta_half, dh)
    _same(res.halves.peak_lag, pk)
    t = res.halves.table
    for k, o in enumerate(orders):
        idx = halves[k].cells
        assert t.loc[k, "auc"] == o.auc and t.loc[k, "status"] == pl.OK and t.loc[k, "n_nonfinite"] == 0
        assert t.loc[k, "spearman_full"] == pytest.approx(stats.spearmanr(o.u[idx], full_o.u[idx])[0])
        assert t.loc[k, "spearman_full"] > 0.9                            # the halves agree with the full data
    assert res.n_auc_flagged == 0 and res.n_failed == 0 and res.theta_p.estimable.all()
    kept = pl.KeptOrderings(halves, orders)                               # the same halves, unadjusted curves
    un = pl.m7_block(X4, d4, IX, IY, full_o, halves, kept, adjust=False)
    assert not un.full.adjusted and np.abs(un.halves.theta_p - tp).max() > 0
    # root-state cells in one donor only: the halves without it have no ordering, and no pair is estimable
    only0 = root & (d4 == 0)
    src0 = pl.DPTOrderings(x, lib, only0, term)
    res0 = pl.m7_block(X4, d4, IX, IY, full, halves, src0, rng_for)
    status = res0.halves.table["status"].tolist()
    assert status == [pl.OK if 0 in h.donors else "no_root_state_cells" for h in halves]
    assert res0.n_failed == 3 and np.isnan(res0.halves.theta_p[np.array(status) != pl.OK]).all()
    _same(res0.theta_p.n_finite, np.full((IX.size, 3), 3))
    assert not res0.theta_p.estimable.any() and res0.theta_p.not_estimable.all()         # S' = 3 < 0.9 x 6
    assert np.isnan(res0.theta_p.lower).all() and not res0.theta_p.reject.any()
    assert np.isnan(res0.halves.table["spearman_full"][np.array(status) != pl.OK]).all()
    # the two-group placebo on the same halves: the order is redrawn in every half
    tg = pl.TwoGroupOrderings(root)
    tfull = pl.run_statistics(tg.full(np.random.default_rng(1)), d4, X4, IX, IY)
    pres = pl.m7_block(X4, d4, IX, IY, tfull, halves, tg, rng_for, adjust=True)
    tp2, _, _, _ = _loop({"donor": d4, "X": X4}, halves,
                         lambda h: pl.two_group_ordering(root, np.random.default_rng([3, h.half_id]), h.cells).u,
                         tfull, tfull.landmark)
    _same(pres.halves.theta_p, tp2)
    assert not pres.halves.table["auc_flag"].any() and np.isnan(pres.halves.table["auc"]).all()


# ----------------------------------------------------------------------------
# Design quantities
# ----------------------------------------------------------------------------


def test_run_diagnostics(data):
    o, donor, lib = data["full"], data["donor"], data["lib"]
    u = o.u
    dg = pl.run_diagnostics(o, donor, lib)
    assert dg["n_cells"] == dg["n_finite"] == 360 and dg["n_donors"] == 6 and dg["status"] == pl.OK
    assert dg["d_kish"] == pytest.approx(6.0) and dg["top_donor_share"] == pytest.approx(1 / 6)
    # the donor rule of the key: 20 cells in each tertile of u, 8 donors
    tert = np.array([[((donor == d) & (np.minimum((u * 3).astype(int), 2) == k)).sum() for k in range(3)]
                     for d in range(6)])
    tab = dg["donor_table"]
    assert tab["donor"].tolist() == [f"d0{d}" for d in range(6)]
    _same(tab[["n_t1", "n_t2", "n_t3"]].to_numpy(), tert)
    _same(tab["meets_rule"].to_numpy(), tert.min(axis=1) >= 20)
    rule = dg["donor_rule"]
    assert rule["n_donors_meeting"] == int((tert.min(axis=1) >= 20).sum()) and rule["min_donors"] == 8
    assert rule["pass"] is False and rule["fallback"] == "M7c" and rule["min_cells_per_tertile"] == 20
    # the minimum scaled by n / N_L, not rounded
    scaled = pl.run_diagnostics(o, donor, lib, n_lineage=600)
    assert scaled["donor_rule"]["min_cells_per_tertile"] == pytest.approx(12.0)
    assert scaled["donor_rule"]["min_cells_key"] == 20
    _same(scaled["donor_table"]["meets_rule"].to_numpy(), tert.min(axis=1) >= 12)
    assert scaled["donor_rule"]["n_donors_meeting"] == int((tert.min(axis=1) >= 12).sum()) > rule["n_donors_meeting"]
    odd = pl.run_diagnostics(o, donor, lib, n_lineage=1447)                # 20 x 360 / 1447 = 4.976
    assert odd["donor_rule"]["min_cells_per_tertile"] == pytest.approx(20 * 360 / 1447)
    # Cramer's V of donor x decile of u, Spearman(lib, u) and the gap statistic
    dec = np.minimum((u * 10).astype(int), 9)
    table = np.array([[((donor == d) & (dec == k)).sum() for k in range(10)] for d in range(6)])
    assert dg["cramers_v_donor"] == pytest.approx(stats.contingency.association(table, method="cramer"))
    assert dg["spearman_lib_u"] == pytest.approx(stats.spearmanr(lib, u)[0])
    t = np.sort(o.dpt)
    m = math.ceil(0.005 * t.size) - 1                                     # cells allowed inside the open interval
    gap = max(t[i + m + 1] - t[i] for i in range(t.size - m - 1)) / (t[-1] - t[0])
    assert dg["gap"] == pytest.approx(gap) and dg["gap_flag"] == (gap > 0.2)
    # a time with a hole is flagged; a plain vector u has no time of its own
    hole = np.where(data["tau"] > 0.5, data["tau"] + 1.0, data["tau"])
    flagged = pl.run_diagnostics(u, donor, time=hole)
    assert flagged["gap"] > 0.2 and flagged["gap_flag"] and math.isnan(flagged["spearman_lib_u"])
    plain = pl.run_diagnostics(u, donor)
    assert math.isnan(plain["gap"]) and plain["gap_flag"] is False and plain["n_excluded"] == 0
