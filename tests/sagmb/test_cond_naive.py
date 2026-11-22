"""Tests of the C1 naive cell-level tests, their size formula, E5a and the donor-replication count
(``sagmb.cond.naive``; keys ``cond.naive_methods``, ``cond.size_formula``, ``cond.decompositions``, ``cond.lung``,
``sim.cond_methods``, ``sim.cond_run``).

* M0 and M0b against ``scipy.stats.spearmanr`` and the formulas written out; K_e = 2; the clip; the 50-cell rule;
* the two-sample test and its three variances (the jackknife against a direct loop over reduced samples);
* the run-split placebo: which units are tested, and the counts that the pooled rate sums;
* the size formula in closed cases, the shared-donor form by hand and its reductions, the band and the labels;
* E5a: the three terms by a loop over units and states, their exact sum, r_S = 0 for equal state means;
* the replication count on a hand example;
* the compiled kernels against the numpy and scipy reference to 1e-10.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_cond_naive.py``
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import norm, rankdata, spearmanr

from sagmb.common import rng
from sagmb.cond import naive as N
from sagmb.cond import unit as U

Z975 = norm.ppf(0.975)


def make_cells(label: str, n: int, rho: float = 0.3, donors: int = 3, shift: float = 0.0) -> N.Cells:
    """Poisson-lognormal counts of one state; ``shift`` raises the log-means of both genes."""
    g = rng(label)
    depth = np.exp(np.log(4500.0) + g.normal(0.0, 0.4, n))
    eps = g.multivariate_normal([0.0, 0.0], [[1.0, rho], [rho, 1.0]], n)
    ya = g.poisson(depth * np.exp(-8.3 + shift + eps[:, 0])).astype(float)
    yb = g.poisson(depth * np.exp(-7.9 + shift + 0.8 * eps[:, 1])).astype(float)
    return N.Cells(ya, yb, ya + yb + g.poisson(depth), donor=g.integers(0, donors, n))


def pooled(cells) -> N.Cells:
    return N.Cells(*(np.concatenate([getattr(c, name) for c in cells]) for name in ("ya", "yb", "lib")))


def scale_o(c: N.Cells) -> tuple[np.ndarray, np.ndarray]:
    return np.log1p(1e4 * c.ya / c.lib), np.log1p(1e4 * c.yb / c.lib)


def spearman_z(c: N.Cells) -> float:
    return float(np.arctanh(spearmanr(*scale_o(c)).statistic))


def same(a, b, atol: float = 1e-10) -> None:
    """Two results of one type agree field by field (NaN in the same places)."""
    if isinstance(a, dict):
        assert list(a) == list(b)
        a, b = tuple(a.values()), tuple(b.values())
    for x, y in zip(a, b):
        if isinstance(x, tuple):
            same(x, y, atol)
        else:
            np.testing.assert_allclose(np.asarray(x, dtype=float), np.asarray(y, dtype=float), rtol=0, atol=atol)


def test_m0_and_m0b_against_scipy_and_the_formulas():
    states = [make_cells("test.cond_naive.m0.a", 70), make_cells("test.cond_naive.m0.b", 55, rho=0.7),
              make_cells("test.cond_naive.m0.c", 120, rho=-0.4), make_cells("test.cond_naive.m0.d", 40, rho=0.1)]
    n = np.array([70, 55, 120, 40])
    pools = N.pool_statistics(states)
    np.testing.assert_array_equal(pools.n, n)
    z = np.array([spearman_z(c) for c in states])
    np.testing.assert_allclose(np.arctanh(pools.r), z, atol=1e-12)
    m0, m0b = N.m0(pools), N.m0b(pools)
    for k in range(4):
        others = [i for i in range(4) if i != k]
        z_rest = spearman_z(pooled([states[i] for i in others]))             # re-ranked within the comparator pool
        assert np.arctanh(pools.r_other[k]) == pytest.approx(z_rest, abs=1e-12)
        se0 = np.sqrt(1 / (n[k] - 3) + 1 / (n[others].sum() - 3))
        seb = np.sqrt(1 / (n[k] - 3) + sum(1 / (n[i] - 3) for i in others) / 3 ** 2)
        for test, diff, se in ((m0, z[k] - z_rest, se0), (m0b, z[k] - z[others].mean(), seb)):
            assert test.estimate[k] == pytest.approx(diff, abs=1e-12) and test.se[k] == pytest.approx(se, rel=1e-12)
            assert test.stat[k] == pytest.approx(diff / se, abs=1e-10)
            if test.tested[k]:
                assert test.p[k] == pytest.approx(2 * norm.sf(abs(diff / se)), rel=1e-10)
                assert test.reject[k] == (abs(diff / se) > Z975)
    assert m0.tested.tolist() == [True, True, True, False]                    # M0 needs >= 50 cells in the state
    assert np.isnan(m0.p[3]) and not m0.reject[3] and m0b.tested.all()
    assert m0.reject[:3].any() and m0b.reject.any()                           # the correlations differ strongly
    same(N.pool_statistics(states, compiled=False), pools)


def test_two_states_clip_and_undefined_pools():
    a, b = make_cells("test.cond_naive.k2.a", 80), make_cells("test.cond_naive.k2.b", 64, rho=0.6)
    pools = N.pool_statistics([a, b])
    m0, m0b = N.m0(pools), N.m0b(pools)
    same(m0, m0b, atol=1e-12)                                                 # K_e = 2: one test
    assert m0.stat[0] == pytest.approx(-m0.stat[1], abs=1e-12)
    np.testing.assert_allclose(pools.r_other, pools.r[::-1], atol=1e-14)
    two = N.two_sample(a, b)
    assert two["inv_n3"].stat == pytest.approx(m0.stat[0], abs=1e-12) and two["inv_n3"].p == pytest.approx(m0.p[0])
    steps = np.arange(60.0)
    perfect = N.Cells(steps, steps, np.full(60, 5000.0))                      # r = 1 is clipped at 0.999
    flat = N.Cells(np.zeros(60), steps, np.full(60, 5000.0))                  # gene a has no variance
    pools = N.pool_statistics([perfect, a, flat])
    assert pools.r[0] == 1.0 and np.isnan(pools.r[2]) and np.isfinite(pools.r_other).all()
    m0, m0b = N.m0(pools), N.m0b(pools)
    assert m0.estimate[0] == pytest.approx(np.arctanh(0.999) - np.arctanh(pools.r_other[0]))
    assert m0.tested.tolist() == [True, True, False] and not m0b.tested.any() and not m0b.reject.any()
    one = N.pool_statistics([a])                                              # one state: no comparator
    assert np.isnan(one.r_other[0]) and not N.m0(one).tested[0] and not N.m0b(one).tested[0]
    with pytest.raises(ValueError):
        N.pool_statistics([])
    with pytest.raises(ValueError):
        N.Cells(steps, steps[:-1], steps)


def test_two_sample_three_variances():
    a = make_cells("test.cond_naive.two.a", 90)
    b = make_cells("test.cond_naive.two.b", 130, rho=0.55)
    plain = N.two_sample(a, b)
    assert set(plain) == {"inv_n3", "fieller"}                                # no groups: no jackknife variant
    a = replace(a, groups=U.jackknife_groups(90, rng("test.cond_naive.two.a.jk")))
    b = replace(b, groups=U.jackknife_groups(130, rng("test.cond_naive.two.b.jk")))
    res = N.two_sample(a, b)
    assert tuple(res) == N.VARIANCES
    diff, v = spearman_z(a) - spearman_z(b), 1 / 87 + 1 / 127
    v_jk = 0.0
    for c in (a, b):                                                          # the grouped jackknife by a loop
        z_del = np.array([spearman_z(N.Cells(c.ya[c.groups != g], c.yb[c.groups != g], c.lib[c.groups != g]))
                          for g in range(20)])
        v_jk += max(19 / 20 * ((z_del - z_del.mean()) ** 2).sum(), 1 / (c.n_cells - 3))
    for name, var in (("inv_n3", v), ("fieller", 1.06 * v), ("jackknife", v_jk)):
        t = res[name]
        assert t.estimate == pytest.approx(diff, abs=1e-12) and t.se == pytest.approx(np.sqrt(var), rel=1e-10)
        assert t.p == pytest.approx(2 * norm.sf(abs(diff) / np.sqrt(var)), rel=1e-9)
        assert bool(t.reject) == (abs(diff) / np.sqrt(var) > Z975) and bool(t.tested)
    assert res["jackknife"].se >= res["inv_n3"].se                            # the floor of cond.unit_variance
    same(N.two_sample(a, b, compiled=False), res)
    t = N.z_test(np.array([0.3, 0.19, 0.3, np.nan]), np.array([0.01, 0.01, 0.0, 0.01]))      # by hand
    np.testing.assert_allclose(t.stat[:2], [3.0, 1.9])
    np.testing.assert_allclose(t.p[:2], [2 * norm.sf(3.0), 2 * norm.sf(1.9)])
    assert t.reject.tolist() == [True, False, False, False] and t.tested.tolist() == [True, True, False, False]
    assert N.F_FIELLER == 1.06 and N.ALPHA == 0.05


def test_run_split_units_and_counts():
    sizes = [(60, 70), (60, 40), (80, 80), (55, 52)]                          # cells of run 0 and run 1 per unit
    parts = [make_cells(f"test.cond_naive.run.u{u}.r{r}", n, rho=(0.2, 0.75)[r]) for u, pair in enumerate(sizes)
             for r, n in enumerate(pair)]
    parts[5].ya[3:] = 0.0                                                     # unit 2, run 1: gene a in 3 cells
    cells = N.Cells(*(np.concatenate([getattr(c, name) for c in parts]) for name in ("ya", "yb", "lib")),
                    donor=np.repeat([7, 7, 3, 3, 5, 5, 9, 9], [n for pair in sizes for n in pair]))
    run = np.repeat([0, 1] * 4, [n for pair in sizes for n in pair])
    res = N.run_split(cells, run)
    assert res.unit.tolist() == [3, 5, 7, 9]                                  # units in increasing code order
    assert res.n.tolist() == [[60, 40], [80, 80], [60, 70], [55, 52]]
    assert res.test.tested.tolist() == [False, False, True, True]             # < 50 cells; gene a not detected
    assert res.m == 2 and res.x == int(res.test.reject.sum()) and not res.test.reject[:2].any()
    for row, (i, j) in ((2, (0, 1)), (3, (6, 7))):
        two = N.two_sample(parts[i], parts[j])["inv_n3"]
        assert res.test.stat[row] == pytest.approx(two.stat, abs=1e-12) and res.test.p[row] == pytest.approx(two.p)
    loose = N.run_split(cells, run, min_cells=0, detection=False)             # the cell rule and detection off
    assert loose.m == 4 and loose.test.tested.all() and loose.x >= res.x
    same(N.run_split(cells, run, compiled=False), res)
    with pytest.raises(ValueError):
        N.run_split(cells, run + 1)


def test_size_formula_closed_cases():
    a = N.Design(n=[100, 100, 100, 100], donor=[0, 1, 2, 3])
    b = N.Design(n=[50] * 8, donor=np.arange(10, 18))
    within = 1 / 397 + 1 / 397
    assert N.two_sample_size(a, b, f=1.0) == pytest.approx(0.05, abs=1e-12)   # no between-unit variance: nominal
    assert N.two_sample_size(a, b, f=1.06, variance="fieller") == pytest.approx(0.05, abs=1e-12)
    assert N.two_sample_size(a, b) == pytest.approx(2 * norm.cdf(-Z975 / np.sqrt(1.06)), abs=1e-12)
    assert N.M2_PREDICTED == 0.05
    v_test, v_true = N.variances((a, b), (1, -1), tau2_donor=0.04, f=1.0)     # equal shares: tau^2 / J
    assert v_test == pytest.approx(within) and v_true == pytest.approx(within + 0.04 * (1 / 4 + 1 / 8))
    size = N.two_sample_size(a, b, tau2_donor=0.04, f=1.0)
    assert size == pytest.approx(2 * norm.cdf(-Z975 * np.sqrt(v_test / v_true))) == N.predicted_size(v_test, v_true)
    assert N.variances((a, b), (1, -1), tau2_donor=0.04, variance="fieller")[0] == pytest.approx(1.06 * within)
    # runs within donor-tissues within donors: sums of squared shares by hand
    c = N.Design(n=[30, 70, 60, 40], donor=[0, 0, 0, 1], tissue=[0, 0, 1, 0])
    assert c.w("run") == pytest.approx(0.0225 + 0.1225 + 0.09 + 0.04)
    assert c.w("tissue") == pytest.approx(0.25 + 0.09 + 0.04) and c.w("donor") == pytest.approx(0.64 + 0.04)
    v_true = N.variances((c, a), (1, -1), tau2_run=0.01, tau2_tissue=0.02, tau2_donor=0.03, f=1.0)[1]
    assert v_true == pytest.approx(1 / 197 + 1 / 397 + 0.01 * (0.275 + 0.25) + 0.02 * (0.38 + 0.25)
                                   + 0.03 * (0.68 + 0.25))
    # a level shared by A and B contributes 0: the cell split keeps the band of cond.placebo_cell_split
    huge = dict(tau2_run=1.0, tau2_tissue=1.0, tau2_donor=1.0)
    band = [N.two_sample_size(a, a, f=f, shared=N.PLACEBO_SHARED["cell"], **huge) for f in (1.0, 1.06)]
    assert [round(p, 3) for p in band] == [0.050, 0.057]
    assert N.variances((c, a), (1, -1), f=1.0, shared=("tissue", "donor"), **huge)[1] == pytest.approx(
        1 / 197 + 1 / 397 + 0.275 + 0.25)
    # the run split of one unit: 2 tau_run^2 on top of the within-run terms
    one, two = N.Design(n=[80], donor=[4]), N.Design(n=[120], donor=[4])
    expect = 2 * norm.cdf(-Z975 * np.sqrt((1 / 77 + 1 / 117) / (1.06 * (1 / 77 + 1 / 117) + 2 * 0.0004)))
    assert N.two_sample_size(one, two, tau2_run=0.0004, shared=N.PLACEBO_SHARED["run"]) == pytest.approx(expect)
    np.testing.assert_allclose(N.run_split_size([80, 60], [120, 60], 0.0004), [expect, N.two_sample_size(
        N.Design(n=[60], donor=[1]), N.Design(n=[60], donor=[1]), tau2_run=0.0004, shared=("tissue", "donor"))])
    assert N.run_split_size(80, 120, 0.0, f=1.0) == pytest.approx(0.05)
    d = N.Design.from_cells(donor=[5, 5, 5, 2, 2, 2, 2], run=[0, 1, 1, 0, 0, 0, 0])
    assert d.n.tolist() == [4, 1, 2] and d.donor.tolist() == [2, 5, 5] and d.n_cells == 7
    assert d.w("run") == pytest.approx(21 / 49) and d.w("tissue") == d.w("donor") == pytest.approx(25 / 49)
    for bad in (dict(tau2_donor=0.01, tau2_b=0.02), dict(shared=("cell",)), dict(variance="jackknife")):
        with pytest.raises(ValueError):
            N.variances((a, b), (1, -1), **bad)


def test_m0b_shared_donor_form_and_reductions():
    states = [N.Design(n=[60, 40], donor=[0, 1]), N.Design(n=[50, 50], donor=[0, 2]),
              N.Design(n=[30, 90], donor=[1, 3])]
    weights = (1.0, -0.5, -0.5)
    within = 1 / 97 + (1 / 97 + 1 / 117) / 4
    state_specific = 0.36 + 0.16 + ((0.25 + 0.25) + (0.0625 + 0.5625)) / 4    # sum_j c_jA^2 + (K - 1)^-2 sum sum c_jl^2
    shared = 0.35 ** 2 + 0.275 ** 2 + 0.25 ** 2 + 0.375 ** 2                  # sum_j (c_jA - mean_l c_jl)^2
    v_test, v_true = N.variances(states, weights, tau2_donor=0.01, tau2_b=0.004, f=1.0)
    assert v_test == pytest.approx(within)
    assert v_true == pytest.approx(within + 0.006 * state_specific + 0.004 * shared)
    size = N.m0b_size(states, 0, tau2_donor=0.01, tau2_b=0.004, f=1.0)
    assert size == pytest.approx(2 * norm.cdf(-Z975 * np.sqrt(v_test / v_true)))
    assert size < N.m0b_size(states, 0, tau2_donor=0.01, f=1.0)               # shared donors cancel in part
    assert N.m0b_size(states, 0, f=1.0) == pytest.approx(0.05)
    # tau_b = 0: the unshared form, whatever the overlap of the donors
    assert N.variances(states, weights, tau2_donor=0.01, f=1.0)[1] == pytest.approx(within + 0.01 * state_specific)
    # donors in one state each: the unshared form, whatever tau_b
    apart = [N.Design(n=[60, 40], donor=[0, 1]), N.Design(n=[50, 50], donor=[2, 3]), N.Design(n=[30, 90], donor=[4, 5])]
    for tau2_b in (0.0, 0.004, 0.01):
        assert N.variances(apart, weights, tau2_donor=0.01, tau2_b=tau2_b, f=1.0)[1] == pytest.approx(
            within + 0.01 * state_specific)
    # run term of the shared-donor form (the run arm): each unit split into two runs
    runs = [N.Design(n=[40, 20, 30, 10], donor=[0, 0, 1, 1]), N.Design(n=[25, 25, 50], donor=[0, 0, 2]), states[2]]
    w_run = 0.16 + 0.04 + 0.09 + 0.01 + (0.0625 + 0.0625 + 0.25 + 0.0625 + 0.5625) / 4
    assert N.variances(runs, weights, tau2_donor=0.01, tau2_b=0.004, tau2_run=0.002, f=1.0)[1] == pytest.approx(
        within + 0.006 * state_specific + 0.004 * shared + 0.002 * w_run)
    # K_e = 2 with separate donors: the two-sample formula
    assert N.m0b_size(apart[:2], 1, tau2_donor=0.01, tau2_b=0.004) == pytest.approx(
        N.two_sample_size(apart[0], apart[1], tau2_donor=0.01))
    with pytest.raises(ValueError):
        N.m0b_size(states[:1], 0)


def test_donor_term_is_the_variance_of_the_weighted_donor_state_effects():
    """Brute force: the donor-state effects b_j + u_js have covariance tau_b^2 between the states of a donor and
    variance tau_b^2 + tau_u^2; the donor term of V_true is the variance of sum_s w_s sum_j c_js (b_j + u_js)."""
    g = rng("test.cond_naive.formula.quadratic")
    donors = [np.sort(g.choice(9, 6, replace=False)) for _ in range(4)]       # 4 states, 6 of 9 donors each
    states = [N.Design(n=g.integers(50, 400, 6), donor=d) for d in donors]
    weights = np.array([1.0, -1 / 3, -1 / 3, -1 / 3])
    tau2, tau2_b = 0.0121, 0.0049
    load = np.concatenate([w * s.n / s.n.sum() for w, s in zip(weights, states)])            # w_s c_js per (j, s)
    donor = np.concatenate(donors)
    cov = tau2_b * (donor[:, None] == donor[None, :]) + (tau2 - tau2_b) * np.eye(len(donor))
    within = float(np.sum(weights ** 2 / (np.array([s.n_cells for s in states]) - 3)))
    v_test, v_true = N.variances(states, weights, tau2_donor=tau2, tau2_b=tau2_b, f=1.06)
    assert v_test == pytest.approx(within) and v_true == pytest.approx(1.06 * within + load @ cov @ load)
    assert N.m0b_size(states, 0, tau2_donor=tau2, tau2_b=tau2_b) == pytest.approx(N.predicted_size(v_test, v_true))


def test_band_and_agreement_labels():
    band = N.prediction_band([0.10, 0.20], [0.04, 0.06], [0.125, 0.25])
    assert band == pytest.approx((0.15, 0.05, 0.1875, 0.05, 0.1875))
    assert N.prediction_band([0.30], [0.05], [0.10])[3:] == (0.05, 0.30)       # P_mean above P75
    assert N.prediction_band([0.02], [0.05], [0.10])[3:] == (0.02, 0.10)       # P_mean below P25
    f1, f106 = np.array([0.08, 0.10]), np.array([0.09, 0.12])                 # a simulation cell: band over f
    assert N.prediction_band(f106, f1, f106) == pytest.approx((0.105, 0.09, 0.105, 0.09, 0.105))
    assert N.agreement(0.22, band.hi, 0.30, band).label == N.CONSISTENT == "consistent"            # touching
    assert N.agreement(0.22, np.nextafter(band.hi, 1), 0.30, band).label == N.UNDER == "formula under-predicts"
    assert N.agreement(0.03, 0.01, band.lo, band).label == "consistent"
    assert N.agreement(0.03, 0.01, np.nextafter(band.lo, 0), band).label == N.OVER == "formula over-predicts"
    inside = N.agreement(0.12, 0.10, 0.14, band)
    assert inside.label == "consistent" and inside[1:] == pytest.approx((-0.03, -0.05, -0.01))
    assert N.agreement(0.5, 0.01, 0.99, band).label == "consistent"           # the interval covers the band
    empty = N.prediction_band([], [], [])
    assert np.isnan(empty.lo) and N.agreement(0.1, 0.05, 0.15, empty).label == N.NOT_COMPUTED == "not computed"
    missing = N.agreement(0.1, np.nan, np.nan, band)
    assert missing.label == "not computed" and np.isnan(missing[1:]).all()


def e5a_by_loops(states) -> np.ndarray:
    """E5a by its definition, with loops over units and states: 1 / N covariances of the pooled midranks."""
    xa, xb = scale_o(pooled(states))
    ra, rb = rankdata(xa), rankdata(xb)
    state = np.repeat(np.arange(len(states)), [c.n_cells for c in states])
    donor = np.concatenate([c.donor for c in states])
    n = len(ra)
    within = between_units = between_states = 0.0
    for k in range(len(states)):
        in_state = state == k
        for j in np.unique(donor[in_state]):
            u = in_state & (donor == j)
            within += ((ra[u] - ra[u].mean()) * (rb[u] - rb[u].mean())).sum() / n
            between_units += u.sum() * (ra[u].mean() - ra[in_state].mean()) * (rb[u].mean() - rb[in_state].mean()) / n
        between_states += in_state.sum() * (ra[in_state].mean() - ra.mean()) * (rb[in_state].mean() - rb.mean()) / n
    sd = ra.std() * rb.std()
    return np.array([np.mean((ra - ra.mean()) * (rb - rb.mean())) / sd, within / sd, between_units / sd,
                     between_states / sd])


def test_e5a_exact_split():
    states = [make_cells("test.cond_naive.e5a.a", 90, shift=1.0), make_cells("test.cond_naive.e5a.b", 60),
              make_cells("test.cond_naive.e5a.c", 75, rho=0.5, donors=4)]
    pools = N.pool_statistics(states)
    rows = np.vstack([pools.e5a_other, pools.e5a])
    np.testing.assert_allclose(rows[:, 1:].sum(axis=1), rows[:, 0], rtol=0, atol=1e-12)      # r_W + r_D + r_S
    np.testing.assert_allclose(pools.e5a, e5a_by_loops(states), rtol=0, atol=1e-10)
    assert pools.e5a[0] == pytest.approx(spearmanr(*scale_o(pooled(states))).statistic, abs=1e-12)
    assert pools.e5a[3] > 0.05                                                # state 0 has both means raised
    for k in range(3):                                                        # the comparator pool of M0 for state k
        rest = [c for i, c in enumerate(states) if i != k]
        np.testing.assert_allclose(pools.e5a_other[k], e5a_by_loops(rest), rtol=0, atol=1e-10)
        np.testing.assert_allclose(N.e5a(rest), pools.e5a_other[k], rtol=0, atol=1e-12)
        assert pools.e5a_other[k, 0] == pools.r_other[k]
    assert abs(pools.e5a_other[2, 3]) > abs(pools.e5a_other[0, 3])            # only the pools with state 0 mix means
    x = scale_o(pooled(states))
    state = np.repeat([0, 1, 2], [90, 60, 75])
    unit = 10 * state + np.concatenate([c.donor for c in states])
    np.testing.assert_allclose(N.e5a_reference(rankdata(x[0]), rankdata(x[1]), unit, state), pools.e5a, atol=1e-10)
    sparse = [replace(c, unit=10 ** 9 + 7 * c.donor) for c in states]         # sparse unit codes: the same units
    np.testing.assert_allclose(N.e5a(sparse), pools.e5a, rtol=0, atol=1e-14)
    whole = N.e5a([N.Cells(c.ya, c.yb, c.lib) for c in states])               # one unit per state: no r_D
    assert whole[2] == pytest.approx(0.0, abs=1e-12) and whole[3] == pytest.approx(pools.e5a[3], abs=1e-12)
    two = N.pool_statistics(states[:2])                                       # K = 2: a comparator of one state
    assert (two.e5a_other[:, 3] == 0.0).all() and (np.abs(two.e5a_other[:, 2]) > 0).all()


def test_e5a_no_between_state_term_for_equal_state_means():
    """Every state holds the same values of gene a, so the state means of its pooled midranks are equal."""
    g = rng("test.cond_naive.e5a.equal")
    values = np.array([0, 0, 0, 0, 1, 1, 2, 3, 5, 8, 0, 0, 1, 4, 4, 9], dtype=float)
    states = [N.Cells(g.permutation(values), g.poisson(2.0 + k, 16).astype(float), np.full(16, 4000.0),
                      donor=np.arange(16) % 3) for k in range(3)]
    row = N.e5a(states)
    assert row[3] == 0.0 and abs(row[2]) > 1e-3 and row[1] + row[2] == pytest.approx(row[0], abs=1e-12)
    np.testing.assert_allclose(row, e5a_by_loops(states), rtol=0, atol=1e-12)


def pattern(kind: str, donor: int, n: int = 60) -> N.Cells:
    """Hand-made cells of one donor and state: gene b increases with gene a (r = 1), decreases with it (r = -1) or
    is symmetric about the middle cell (r = 0)."""
    ya = np.arange(n, dtype=float)
    yb = {"up": ya, "down": n - 1 - ya, "none": np.abs(2 * ya - (n - 1))}[kind]
    return N.Cells(ya, yb, np.full(n, 6000.0), donor=np.full(n, donor))


def test_donor_replication_hand_example():
    def states(kinds):                                                        # kinds[k][j]: state k, donor j
        return [pooled_with_donor([pattern(kind, j) for j, kind in enumerate(row) if kind]) for row in kinds]

    def pooled_with_donor(cells):
        return replace(pooled(cells), donor=np.concatenate([c.donor for c in cells]))

    z_none = spearman_z(pattern("none", 0))
    assert z_none == pytest.approx(0.0, abs=1e-12)
    res = N.donor_replication(states([["up", "up", "up", "none"], ["none"] * 4]))
    se = np.sqrt(2 / 57)
    np.testing.assert_allclose(res.test.stat[:, 0], [(np.arctanh(0.999) - z_none) / se] * 3 + [0.0], atol=1e-10)
    np.testing.assert_allclose(res.test.stat[:, 1], -res.test.stat[:, 0], atol=1e-12)        # K = 2: opposite
    assert res.donors.tolist() == [0, 1, 2, 3] and res.test.reject.sum(axis=0).tolist() == [3, 3]
    assert res.n_pos.tolist() == [3, 0] and res.n_neg.tolist() == [0, 3] and res.replicated.tolist() == [True, True]
    flipped = N.donor_replication(states([["up", "up", "down", "none"], ["none"] * 4]))
    assert flipped.test.reject[:, 0].sum() == 3                               # 3 significant donors, 2 signs
    assert flipped.n_pos.tolist() == [2, 1] and flipped.n_neg.tolist() == [1, 2]
    assert flipped.replicated.tolist() == [False, False]
    assert N.donor_replication(states([["up", "up", "down", "none"], ["none"] * 4]), need=2).replicated.all()
    # three states, donor 3 without state 2: the mean over the donor's other states and its variance
    three = N.donor_replication(states([["up", "up", "none", "up"], ["none", "down", "none", "none"],
                                        ["down", "down", "down", None]]))
    z = {"up": np.arctanh(0.999), "down": -np.arctanh(0.999), "none": z_none}
    assert three.test.stat[0, 0] == pytest.approx((z["up"] - (z["none"] + z["down"]) / 2) / np.sqrt(1.5 / 57))
    assert three.test.stat[1, 1] == pytest.approx((z["down"] - (z["up"] + z["down"]) / 2) / np.sqrt(1.5 / 57))
    assert three.test.stat[3, 0] == pytest.approx((z["up"] - z["none"]) / se)                # K_j = 2
    assert np.isnan(three.test.stat[3, 2]) and not three.test.tested[3, 2]
    # with u = atanh(0.999), the z of donors 0..3 in states (0, 1, 2) are (u, 0, -u), (u, -u, -u), (0, 0, -u) and
    # (u, 0); their contrasts are (1.5u, 0, -1.5u), (2u, -u, -u), (u/2, u/2, -u) and (u, -u), all but one significant
    assert three.n_pos.tolist() == [4, 1, 0] and three.n_neg.tolist() == [0, 2, 3]
    assert three.test.reject.sum() == 10 and not three.test.reject[0, 1]
    assert three.replicated.tolist() == [True, False, True]
    same(N.donor_replication(states([["up", "up", "none", "up"], ["none", "down", "none", "none"],
                                     ["down", "down", "down", None]]), compiled=False), three)
    with pytest.raises(ValueError):
        N.donor_replication([N.Cells(np.arange(9.0), np.arange(9.0), np.ones(9))])


@pytest.mark.parametrize("label,n", [("test.cond_naive.kernel.a", 45), ("test.cond_naive.kernel.b", 310)])
def test_compiled_kernels_equal_the_reference(label, n):
    g = rng(label)
    states = [make_cells(f"{label}.s{k}", n + 13 * k, rho=0.2 * k, donors=5, shift=0.4 * k) for k in range(4)]
    states[1].ya[:] = np.minimum(states[1].ya, 1.0)                           # heavy ties
    states[3].yb[:] = 0.0                                                     # no variance in state 3
    fast, slow = N.pool_statistics(states), N.pool_statistics(states, compiled=False)
    same(fast, slow)
    assert np.isnan(fast.r[3]) and np.isfinite(fast.r[:3]).all() and np.isfinite(fast.e5a_other).all()
    same(N.m0(fast), N.m0(slow))
    same(N.m0b(fast), N.m0b(slow))
    cells = pooled(states)
    part = g.integers(-1, 7, cells.n_cells)                                   # -1: a cell in no part
    r, size = N.partition_r(cells.ya, cells.yb, cells.lib, part, 8)
    same((r, size), N.partition_r(cells.ya, cells.yb, cells.lib, part, 8, compiled=False))
    x = scale_o(cells)
    for p in range(7):
        assert r[p] == pytest.approx(spearmanr(x[0][part == p], x[1][part == p]).statistic, abs=1e-12)
        assert size[p] == (part == p).sum()
    assert np.isnan(r[7]) and size[7] == 0
    with pytest.raises(ValueError):
        N.partition_r(cells.ya, cells.yb, cells.lib, part, 6)
