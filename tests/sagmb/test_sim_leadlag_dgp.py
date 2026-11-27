"""Tests of ``sagmb.sim.leadlag.dgp`` on made-up inputs (``inputs.synthetic``) and small sizes: the time law
against its CDF and against a quadrature of the density, the kappa bisection against the definition, u* and the
pseudo-states, the library laws and their classes against direct computation, the mimic cells against the draws
written by hand, the pools against the lineage's pools and against the exact expectations of log-rates written
here, one larger draw against the calibrated detection and R2 and against the definition of the cell
fluctuation, the count draws against a plain numpy draw, extra zeros, determinism, the reuse rules and the
parameter files."""
from __future__ import annotations

import dataclasses
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
from scipy import integrate, stats

from sagmb import common
from sagmb.leadlag import pseudotime as ptime
from sagmb.sim.leadlag import design as dsg
from sagmb.sim.leadlag import dgp
from sagmb.sim.leadlag import expect as ex
from sagmb.sim.leadlag import inputs
from sagmb.sim.leadlag import shapes as sh

SMALL = dataclasses.replace(dsg.design("core"), n=600)      # the core design with fewer cells
N_SETS = 8                                                  # sets per focal pool of the test fixtures
SIGMA = 0.3


def small(name: str) -> dsg.Design:
    return dataclasses.replace(dsg.design(name), n=600)


def layout(name: str, r: int, n_sets: int) -> tuple:
    """The pair layout of a replicate with its set indices folded into a pool of ``n_sets`` sets."""
    return tuple(dataclasses.replace(p, tf_set=p.tf_set % n_sets, target_set=p.target_set % n_sets)
                 for p in dsg.pairs(name, r))


@pytest.fixture(scope="module")
def inp():
    return inputs.synthetic()


@pytest.fixture(scope="module")
def lin(inp):
    return inp["B_plasma"]


@pytest.fixture(scope="module")
def core(inp):
    return dgp.build_params(SMALL, inp, n_sets=N_SETS)


@pytest.fixture(scope="module")
def mimic(inp):
    return dgp.build_params("mimic_B_plasma", inp, n_sets=4)


@pytest.fixture(scope="module")
def big(lin, core):
    """One larger draw of the core law at the reference donor (donor effects 0): 20,000 cells."""
    d = dataclasses.replace(SMALL, n=20000)
    rng = np.random.default_rng(5)
    cells = dgp.draw_cells(d, lin, core.kappa, rng)
    return dgp.generate(d, core, cells, layout("core", 0, N_SETS), rng, donor_sd=0.0)


def same_matrix(a: sp.csr_matrix, b: sp.csr_matrix) -> bool:
    return a.shape == b.shape and (a != b).nnz == 0


# ----------------------------------------------------------------------------
# The time law
# ----------------------------------------------------------------------------


def density(kind: str, t: float) -> float:
    """The design densities written from the key: Beta(0.6, 1.6); uniform; 0.25% uniform in (0.35, 0.55) and the
    rest Beta(0.6, 1.6) outside it."""
    b = stats.beta(0.6, 1.6)
    if kind == "beta":
        return float(b.pdf(t))
    if kind == "uniform":
        return 1.0
    if 0.35 <= t <= 0.55:
        return 0.0025 / 0.20
    return 0.9975 * float(b.pdf(t)) / float(b.cdf(0.35) + b.sf(0.55))


@pytest.mark.parametrize("kind", ["beta", "uniform", "sparse_window"])
def test_density_cdf_is_the_integral_of_the_density_and_inverts(kind):
    F = dgp.Density(kind)
    for t in (0.02, 0.2, 0.35, 0.41, 0.55, 0.7, 0.97):
        cuts = [c for c in (0.35, 0.55) if c < t]
        # from the upper end, so that the integrable singularity of the Beta density at 0 is not integrated
        upper = integrate.quad(lambda s: density(kind, s), t, 1.0, points=[c for c in (0.35, 0.55) if c > t] or None,
                               limit=200, epsabs=1e-12, epsrel=1e-12)[0]
        assert F.sf(t) == pytest.approx(upper, abs=1e-8), (t, cuts)
        assert F.cdf(t) + F.sf(t) == pytest.approx(1.0, abs=1e-13)
    t = np.concatenate([np.linspace(1e-6, 0.999999, 401), [0.35, 0.55, 0.3499999, 0.5500001]])
    assert np.allclose(F.ppf(F.cdf(t)), t, atol=1e-10)
    assert np.allclose(F.isf(F.sf(t)), t, atol=1e-10)
    assert F.cdf(0.0) == 0.0 and F.sf(1.0) == 0.0 and F.ppf(0.0) == 0.0 and F.isf(0.0) == 1.0
    if kind == "sparse_window":
        assert F.cdf(0.55) - F.cdf(0.35) == pytest.approx(0.0025, abs=1e-13)
    with pytest.raises(ValueError):
        dgp.Density("normal")


def marginal_cdf(kind: str, kappa: float, D: int, t, donor=None):
    """G(t) = (1/D) sum_d Phi(Phi^-1(F(t)) - kappa z_d), z_d = Phi^-1((d - 1/2)/D), written with scipy alone."""
    F = stats.beta.cdf(t, 0.6, 1.6) if kind == "beta" else np.asarray(t, dtype=float)
    z = stats.norm.ppf((np.arange(1, D + 1) - 0.5) / D)
    z = z if donor is None else z[[donor]]
    return stats.norm.cdf(stats.norm.ppf(F)[..., None] - kappa * z).mean(axis=-1)


@pytest.mark.parametrize("kind,kappa", [("beta", 0.0), ("beta", 0.8), ("uniform", 1.5), ("sparse_window", 0.8)])
def test_time_law_against_its_cdf(kind, kappa):
    D, n = 8, 80000
    law = dgp.TimeLaw(kind, D, kappa)
    t = np.linspace(0.001, 0.999, 300)
    if kind != "sparse_window":                                     # the CDF against the formula of the key
        assert np.allclose(law.cdf(t), marginal_cdf(kind, kappa, D, t), atol=1e-12)
        assert np.allclose(law.cdf(t, donor=2), marginal_cdf(kind, kappa, D, t, donor=2), atol=1e-12)
    donor = dgp.equal_donors(n, D)
    assert np.array_equal(np.bincount(donor), np.full(D, n // D)) and np.all(np.diff(donor) >= 0)
    tau = law.tau(np.random.default_rng(11).random(n), donor)
    assert tau.min() >= 0.0 and tau.max() <= 1.0
    bound = 1.63 / math.sqrt(n)                                     # 1% point of the Kolmogorov distance
    assert stats.kstest(tau, law.cdf).statistic < bound
    for d in (0, 5, 7):                                             # the law of one donor
        own = tau[donor == d]
        assert stats.kstest(own, lambda x, d=d: law.cdf(x, donor=d)).statistic < 1.63 / math.sqrt(own.size)
    if kappa > 0:                                                   # a later donor code has later times
        assert tau[donor == 7].mean() > tau[donor == 0].mean()
    # u* of the draw is the marginal CDF at tau up to sampling error, and G^-1 inverts G
    assert np.abs(dgp.quantile_time(tau) - law.cdf(tau)).max() < bound
    u = np.linspace(0.0005, 0.9995, 700)
    assert np.allclose(law.cdf(law.quantile(u)), u, atol=1e-10)
    q = law.quantile(ex.U_STAR)
    assert q[0] == 0.0 and q[-1] == 1.0 and np.all(np.diff(q) > 0)


def test_time_law_of_a_design_and_donor_scores():
    assert np.allclose(dgp.donor_scores(4), stats.norm.ppf([0.125, 0.375, 0.625, 0.875]))
    assert dgp.donor_scores(1)[0] == 0.0
    assert np.array_equal(dgp.equal_donors(7, 3), [0, 0, 0, 1, 1, 2, 2])
    assert dgp.time_law("ofat2", 0.5) == dgp.TimeLaw("sparse_window", 8, 0.5)
    assert dgp.time_law("ofat4").donors == 1 and dgp.time_law("ofat1").density == "uniform"
    one = dgp.TimeLaw("beta", 1, 3.0)                               # one donor: no shift whatever kappa
    assert np.allclose(one.quantile(ex.BIN_CENTRES), stats.beta.ppf(ex.BIN_CENTRES, 0.6, 1.6))
    with pytest.raises(ValueError):
        dgp.time_law("mimic_B_plasma")


def test_cramers_v_is_that_of_the_pseudotime_stage():
    g = np.random.default_rng(5)
    donor = g.integers(0, 6, 900)
    u = g.beta(1.0 + donor / 3.0, 2.0)
    assert dgp.cramers_v(donor, u) == pytest.approx(ptime.cramers_v(donor, ptime._bins(u, 10)), abs=1e-12)
    assert dgp.cramers_v(donor, np.full(900, 0.999999)) != dgp.cramers_v(donor, u)
    assert math.isnan(dgp.cramers_v(np.zeros(10, dtype=int), np.linspace(0, 0.99, 10)))
    assert np.array_equal(dgp.quantile_time([3.0, 1.0, 1.0, 9.0]), (np.array([3.0, 1.5, 1.5, 4.0]) - 0.5) / 4)


def test_kappa_bisection_reaches_its_target():
    n, D, target = 400, 4, 0.30
    kappa, v = dgp.calibrate_kappa(n, D, target, np.random.default_rng(3))
    assert 0.0 < kappa < 8.0 and abs(v - target) < 0.004
    # the definition: tau from the Beta law at that shift, u* its quantile time, V of donor x decile as the
    # pseudotime stage computes it, averaged over the 20 datasets of the same uniforms
    uniforms = np.random.default_rng(3).random((20, n))
    donor = np.repeat(np.arange(D), n // D)

    def mean_v(k: float) -> float:
        law = dgp.TimeLaw("beta", D, k)
        return float(np.mean([ptime.cramers_v(donor, ptime._bins(ptime.quantile_time(law.tau(u, donor)), 10))
                              for u in uniforms]))

    assert mean_v(kappa) == pytest.approx(v, abs=1e-12)
    assert mean_v(0.0) < mean_v(0.5 * kappa) < v < mean_v(2.0 * kappa)
    # the density does not enter: V is a function of the ranks of tau
    law = dgp.TimeLaw("sparse_window", D, kappa)
    again = np.mean([dgp.cramers_v(donor, dgp.quantile_time(law.tau(u, donor))) for u in uniforms])
    assert again == pytest.approx(v, abs=1e-12)


def test_design_kappa_reads_the_calib_stream():
    k, v = dgp.design_kappa(SMALL)
    assert (k, v) == dgp.calibrate_kappa(600, 8, 0.25, common.rng("sim.leadlag.core.calib"))
    assert abs(v - 0.25) < 0.004
    k5, v5 = dgp.design_kappa(small("ofat5"))                       # strong confounding: a larger shift
    assert k5 > k and abs(v5 - 0.60) < 0.004
    assert dgp.design_kappa(small("ofat1"))[0] != k                 # its own stream
    for name in ("ofat4", "mimic_B_plasma", "fullmimic_B_plasma"):
        k0, v0 = dgp.design_kappa(name)
        assert k0 == 0.0 and math.isnan(v0)


# ----------------------------------------------------------------------------
# Cells, pseudo-states, libraries
# ----------------------------------------------------------------------------


def test_pseudo_states_cut_at_quantiles_of_tau():
    tau = np.random.default_rng(0).random(1000)
    root, term = dgp.pseudo_states(tau, 0.389, 0.431)
    rank = stats.rankdata(tau)
    assert np.array_equal(root, (rank - 0.5) / 1000 < 0.389) and root.sum() == 389
    assert np.array_equal(term, (rank - 0.5) / 1000 > 1 - 0.431) and term.sum() == 431
    assert not (root & term).any() and tau[root].max() < tau[~root].min() and tau[term].min() > tau[~term].max()
    tied = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])     # tied cells share their state
    root, term = dgp.pseudo_states(tied, 0.25, 0.3)
    assert root.tolist() == [True] * 4 + [False] * 6 and term.tolist() == [False] * 7 + [True] * 3


def test_cells_of_the_core_geometry(lin):
    n, kappa = 1000, 0.7
    d = dataclasses.replace(SMALL, n=n)
    cells = dgp.draw_cells(d, lin, kappa, np.random.default_rng(1))
    g = np.random.default_rng(1)                                    # the same draws by hand
    uniform, z = g.random(n), g.standard_normal(n)
    donor = np.repeat(np.arange(8), n // 8)
    tau = stats.beta.ppf(stats.norm.cdf(stats.norm.ppf(uniform) + kappa * stats.norm.ppf((donor + 0.5) / 8)), 0.6, 1.6)
    assert np.array_equal(cells.donor, donor) and cells.donors == 8 and cells.n == n
    assert np.allclose(cells.tau, tau, atol=1e-9)
    assert np.allclose(cells.u_star, (stats.rankdata(cells.tau) - 0.5) / n, atol=1e-15)
    assert sorted(cells.u_star.tolist()) == pytest.approx(((np.arange(n) + 0.5) / n).tolist())
    assert np.allclose(cells.lib, lin.L_med * np.exp(lin.s_lib * z))
    assert cells.lib_all is None and cells.source is None
    n_root = sum((k - 0.5) / n < lin.q_root for k in range(1, n + 1))
    n_term = sum((k - 0.5) / n > 1 - lin.q_term for k in range(1, n + 1))
    assert cells.root.sum() == n_root and cells.terminal.sum() == n_term and abs(n_root - n * lin.q_root) <= 0.5
    assert cells.tau[cells.root].max() < cells.tau[~cells.root].min()
    assert dgp.draw_cells(SMALL, lin, kappa, np.random.default_rng(1)).n == 600


def test_library_laws_of_the_one_factor_designs(lin):
    n = 60000
    g = np.random.default_rng(2)
    z, u = g.standard_normal(n), (g.permutation(n) + 0.5) / n
    plain, none = dgp.draw_library("core", lin, u, z)
    assert none is None and np.allclose(np.log(plain), math.log(lin.L_med) + lin.s_lib * z)
    # ofat8: depth correlated with u*
    deep, none = dgp.draw_library("ofat8", lin, u, z)
    beta, sigma = math.sqrt(12) * lin.s_lib * lin.rho_lib, lin.s_lib * math.sqrt(1 - lin.rho_lib ** 2)
    assert none is None and dgp.depth_trend(lin) == pytest.approx((beta, sigma))
    assert np.allclose(np.log(deep), math.log(lin.L_med) + beta * (u - 0.5) + sigma * z)
    se = (1 - lin.rho_lib ** 2) / math.sqrt(n)
    assert np.corrcoef(np.log(deep), u)[0, 1] == pytest.approx(lin.rho_lib, abs=4 * se)
    assert np.log(deep).std() == pytest.approx(lin.s_lib, rel=0.015)
    # ofat9: the closure identity lib = (1 - f) lib_all, and the all-gene library is the core's over 1 - f_bar
    nondom, lib_all = dgp.draw_library("ofat9", lin, u, z)
    f = lin.f_nonlib_root + (lin.f_nonlib_term - lin.f_nonlib_root) * u
    assert np.allclose(dgp.nonlibrary_share(lin, u), f)
    assert f.min() > lin.f_nonlib_root > 0 and f.max() < lin.f_nonlib_term
    assert np.allclose(nondom, (1 - f) * lib_all, rtol=1e-14)
    assert np.allclose(lib_all, plain / (1 - f.mean()), rtol=1e-14)
    assert f.mean() == pytest.approx(0.5 * (lin.f_nonlib_root + lin.f_nonlib_term), abs=1e-12)
    assert np.corrcoef(np.log(nondom), u)[0, 1] < -0.05 < 0.02 > abs(np.corrcoef(np.log(lib_all), u)[0, 1])
    with pytest.raises(ValueError):
        dgp.draw_library("mimic_B_plasma", lin, u, z)


def sampled_classes(mean: float, sd: float, seed: int) -> np.ndarray:
    """exp of the mean of log lib in 20 groups of equal count of a large sorted sample of a normal law."""
    x = np.sort(mean + sd * np.random.default_rng(seed).standard_normal(2_000_000))
    return np.exp(x.reshape(20, -1).mean(axis=1))


def test_library_classes_against_direct_computation(lin):
    fixed = dgp.library_classes("core", lin)
    assert fixed.shape == (20,) and np.all(np.diff(fixed) > 0)
    assert np.allclose(fixed, sampled_classes(lin.log_L_med, lin.s_lib, 4), rtol=4e-3)
    for name in ("ofat3", "ofat7", "m10", "core_n10000"):
        assert np.array_equal(dgp.library_classes(name, lin), fixed)
    u = np.array([0.0, 0.3, 1.0])
    beta, sigma = dgp.depth_trend(lin)
    deep = dgp.library_classes("ofat8", lin, u)
    assert deep.shape == (3, 20)
    for i, x in enumerate(u):
        assert np.allclose(deep[i], sampled_classes(lin.log_L_med + beta * (x - 0.5), sigma, 5 + i), rtol=4e-3)
    assert np.allclose(np.log(deep).mean(axis=1), lin.log_L_med + beta * (u - 0.5))
    # ofat9: lib_nondom is the core's library times (1 - f(u*)) / (1 - f_bar)
    f, f_bar = dgp.nonlibrary_share(lin, u), 0.5 * (lin.f_nonlib_root + lin.f_nonlib_term)
    assert np.allclose(dgp.library_classes("ofat9", lin, u), fixed * ((1 - f) / (1 - f_bar))[:, None])
    assert dgp.library_classes("ofat8", lin).shape == (402, 20) == dgp.library_classes("mimic_B_plasma", lin).shape


def test_lineage_library_classes_by_brute_force(lin):
    u = np.array([0.0, 0.0041, 0.2503, 0.5, 0.9931, 1.0])
    got = dgp.library_classes("mimic_B_plasma", lin, u)
    counts = []
    for i, x in enumerate(u):
        s = np.sort(np.log(lin.cell_lib[np.abs(lin.cell_u - x) <= 0.01]))
        counts.append(s.size)
        # every cell 20 times: 20 consecutive groups of s.size values, each of probability 1/20 under the
        # empirical law of the window
        assert np.allclose(got[i], np.exp(np.repeat(s, 20).reshape(20, s.size).mean(axis=1)), rtol=1e-12)
        assert np.log(got[i]).mean() == pytest.approx(s.mean(), abs=1e-12)
    assert counts[0] < counts[2] and counts[-1] < counts[3]             # the window is cut at 0 and at 1
    # a count that is a multiple of 20: groups of equal count; fewer cells than classes: a cell spans classes
    lib = np.exp(np.random.default_rng(1).normal(8.0, 0.7, 43))
    stub = SimpleNamespace(lineage="x", cell_u=np.r_[np.full(40, 0.500), np.full(3, 0.900)], cell_lib=lib)
    two = dgp.lineage_library_classes(stub, np.array([0.5, 0.9]))
    assert np.allclose(two[0], np.exp(np.sort(np.log(lib[:40])).reshape(20, 2).mean(axis=1)))
    assert np.allclose(np.log(two[1]).mean(), np.log(lib[40:]).mean()) and len(set(np.round(two[1], 9))) == 5
    with pytest.raises(ValueError):
        dgp.lineage_library_classes(stub, np.array([0.2]))


def test_reflect():
    assert np.allclose(dgp.reflect([-0.003, 0.4, 1.004, 0.0, 1.0, -1.2, 2.3]), [0.003, 0.4, 0.996, 0.0, 1.0, 0.8, 0.3])


def test_mimic_cells_allocation_copies_and_reflection(lin):
    cells = dgp.draw_mimic_cells("mimic_B_plasma", lin, np.random.default_rng(7))
    n = cells.n
    assert n == 800 == lin.n_mimic and cells.donors == lin.D_L and cells.lib_all is None
    quota = n * lin.N_d / lin.N_L                                   # largest remainder by hand
    alloc = np.floor(quota).astype(int)
    alloc[np.argsort(-(quota - alloc), kind="stable")[: n - alloc.sum()]] += 1
    assert np.array_equal(np.bincount(cells.donor, minlength=lin.D_L), alloc) and np.all(np.diff(cells.donor) >= 0)
    g = np.random.default_rng(7)                                    # the draws by hand
    source = np.concatenate([np.flatnonzero(lin.cell_donor == k)[g.integers(0, lin.N_d[k], alloc[k])]
                             for k in range(lin.D_L)])
    u = lin.cell_u[source] + 0.002 * g.standard_normal(n)
    assert np.array_equal(cells.source, source)
    assert np.array_equal(lin.cell_donor[cells.source], cells.donor)        # a real cell of its donor
    assert np.array_equal(cells.lib, lin.cell_lib[source])
    assert (u < 0).any()                                            # this draw has a cell to reflect
    assert np.allclose(cells.u_star, np.where(u < 0, -u, np.where(u > 1, 2 - u, u)), atol=1e-15)
    assert cells.u_star.min() > 0 and cells.u_star.max() < 1
    noise = cells.u_star - lin.cell_u[source]
    assert np.abs(noise).max() < 6 * 0.002 and noise[u > 0].std() == pytest.approx(0.002, rel=0.1)
    assert np.array_equal(cells.tau, lin.dpt_quantile(cells.u_star))
    rank = stats.rankdata(cells.tau)
    assert np.array_equal(cells.root, (rank - 0.5) / n < lin.q_root)
    assert np.array_equal(cells.terminal, (rank - 0.5) / n > 1 - lin.q_term)
    full = dgp.draw_mimic_cells("fullmimic_B_plasma", lin, np.random.default_rng(8))
    assert np.array_equal(np.bincount(full.donor), lin.N_d) and len(np.unique(full.source)) < full.n


def test_law_of_each_design_family(lin):
    lw = dgp.law(SMALL, lin, 0.7)
    assert np.array_equal(lw.u, ex.U_STAR) and lw.tau[0] == 0.0 and lw.tau[-1] == 1.0 and lw.kappa == 0.7
    assert np.array_equal(lw.focal, lw.tau) and not lw.library.per_point and lw.zero_prob == 0.0
    assert np.allclose(marginal_cdf("beta", 0.7, 8, lw.tau[1:-1]), ex.BIN_CENTRES, atol=1e-10)
    assert np.array_equal(lw.classes, np.tile(dgp.library_classes("core", lin), (402, 1)))
    assert dgp.law("ofat7", lin, 0.7).zero_prob == 0.1
    assert np.allclose(dgp.law("ofat4", lin, 0.0).tau, stats.beta.ppf(ex.U_STAR, 0.6, 1.6))
    assert np.allclose(dgp.law("ofat1", lin, 0.0).tau, ex.U_STAR)
    deep = dgp.law("ofat8", lin, 0.7)
    assert deep.library.per_point and np.array_equal(deep.tau, lw.tau)
    m = dgp.law("mimic_B_plasma", lin)
    assert np.array_equal(m.focal, ex.U_STAR) and np.array_equal(m.tau, lin.dpt_quantile(ex.U_STAR))
    assert m.library.per_point and m.classes.shape == (402, 20) and m.kappa == 0.0
    at = dgp.law("mimic_B_plasma", lin, u=np.array([0.2, 0.6]))
    assert np.array_equal(at.classes, dgp.lineage_library_classes(lin, np.array([0.2, 0.6])))


# ----------------------------------------------------------------------------
# Parameter pools
# ----------------------------------------------------------------------------


def test_ordering_genes_of_the_core(core, lin):
    o = core.ordering
    assert core.design == core.sets == "core" and core.lineage == "B_plasma" and core.n_sets == N_SETS
    assert len(o) == lin.n_O and o.kind == "gene" and o.link == "affine" and o.calibrated and o.truth is None
    g = common.rng("sim.leadlag.core.genes")                        # the draws of the stream by hand
    source = g.integers(0, lin.n_extra, lin.n_O)
    drawn = sh.draw_ordering_shapes(g, lin.n_O)
    assert np.array_equal(o.source, source)
    assert np.array_equal(o.p, lin.extra_detect[source]) and np.array_equal(o.r, lin.extra_r2[source])
    assert np.array_equal(o.flat, o.r < 0.01) and 0 < o.flat.sum() < lin.n_O
    assert np.all(o.amp[o.flat] == 0.0) and np.all(o.shape.kind[o.flat] == sh.FLAT)
    keep = ~o.flat
    assert np.array_equal(o.shape.kind[keep], drawn.kind[keep])
    assert np.array_equal(o.shape.centre[keep], drawn.centre[keep])
    assert np.array_equal(o.shape.scale[keep], drawn.scale[keep])
    assert np.all(o.amp[o.at_bound] == 10.0) and np.all(o.r2[o.at_bound] < o.r[o.at_bound])
    free = keep & ~o.at_bound
    assert free.sum() > 100 and o.r2_error[free].max() < 0.002 and o.detection_error.max() < 0.002
    assert not o.outside().any()
    # what the parameters achieve, from the log-rates written here
    lw = dgp.law(SMALL, lin, core.kappa)
    tau = dgp.TimeLaw("beta", 8, core.kappa).quantile(ex.U_STAR)
    eta = o.a + o.amp * sh.phi(o.shape.kind, o.shape.centre, o.shape.scale, tau)
    assert np.allclose(o.detection, ex.detection(eta, lw.library), atol=1e-12)
    assert np.allclose(o.r2, ex.population_r2(eta, lw.library), atol=1e-12)
    assert np.allclose(dgp.ordering_truth(core, lw), ex.truth_curve(eta, lw.library), atol=1e-12)
    rep = core.report()
    assert rep["outside_tolerance"] == 0 and rep["pools"]["ordering"]["flat"] == int(o.flat.sum())
    assert rep["kappa"] == core.kappa > 0 and abs(rep["cramers_v"] - 0.25) < 0.004
    assert rep["at_bound"] == sum(int(p.at_bound.sum()) for p in core.pools().values())


def test_focal_pools_of_the_core(core, lin):
    assert set(core.tf) == {"sigmoid", "pulse", ""} and len(core.target) == 21
    assert set(core.pools()) >= {"ordering", "tf.sigmoid", "tf.flat", "target.pulse.M_kin002", "target.flat.M_flat"}
    lw = dgp.law(SMALL, lin, core.kappa)
    g = common.rng("sim.leadlag.core.focal")
    drawn = {p: sh.draw_tf_shapes(g, N_SETS, p) for p in ("sigmoid", "pulse")}
    unrelated = {p: sh.draw_ordering_shapes(g, N_SETS) for p in ("sigmoid", "pulse")}
    for profile in ("sigmoid", "pulse"):
        tf = core.tf_pool(profile)
        assert len(tf) == N_SETS and tf.kind == "gene" and np.all(tf.p == 0.30) and np.all(tf.r == lin.r_tf)
        centre, scale = tf.shape.centre, tf.shape.scale
        assert np.array_equal(centre, drawn[profile].centre) and np.array_equal(scale, drawn[profile].scale)
        assert np.all((centre >= 0.30) & (centre <= 0.60) & (scale >= 0.05) & (scale <= 0.10))
        assert np.all(tf.shape.kind == (sh.SIGMOID_UP if profile == "sigmoid" else sh.PULSE))
        assert np.all(tf.source == -1)
        assert tf.detection_error.max() < 1e-6 and tf.r2_error.max() < 1e-4 and np.all(tf.amp > 0)
        eta_x = tf.a + tf.amp * tf.shape.phi(lw.focal)
        assert np.allclose(tf.truth, ex.truth_curve(eta_x, lw.library, SIGMA), atol=1e-12)
        for mechanism in dsg.MECHANISMS[:-1]:
            tg = core.target_pool(profile, mechanism)
            m = sh.mechanism(mechanism)
            assert tg.kind == "target" and tg.link == m.link and len(tg) == N_SETS and tg.truth.shape == (402, N_SETS)
            assert not tg.outside().any()
            if mechanism == "M_ident":
                assert np.array_equal(tg.a, tf.a) and np.array_equal(tg.amp, tf.amp) and np.array_equal(tg.r, tf.r)
                assert np.allclose(tg.truth, tf.truth, atol=1e-12)
                continue
            assert np.all(tg.p == 0.30) and np.all(tg.r == lin.r_tgt) and tg.detection_error.max() < 1e-6
            if m.link == "floor":
                assert np.all((tg.amp >= 0.05) & (tg.amp < 1.0))
            if mechanism == "M_unrel":
                assert np.array_equal(tg.shape.centre, unrelated[profile].centre)
        # log-rates of three links written here: the delay acts on tau, the Hill link on the rescaled TF rate
        aff, dly, hil = (core.target_pool(profile, m) for m in ("M_aff", "M_del005", "M_hill02"))
        phi_x = tf.shape.phi(lw.focal)
        z = np.expm1(tf.amp * phi_x) / np.expm1(tf.amp)
        etas = {"M_aff": aff.a + aff.amp * phi_x,
                "M_del005": dly.a + dly.amp * tf.shape.phi(lw.focal - 0.05),
                "M_hill02": hil.a + np.log(hil.amp + (1 - hil.amp) * z ** 4 / (0.2 ** 4 + z ** 4))}
        for mechanism, eta in etas.items():
            tg = core.target_pool(profile, mechanism)
            sd = SIGMA * 0.5 * math.exp(-(0.05 if mechanism == "M_del005" else 0.0) / 0.02)
            assert np.allclose(tg.truth, ex.truth_curve(eta, lw.library, sd), atol=1e-11)
            assert np.allclose(tg.r2, ex.population_r2(eta, lw.library, sd), atol=1e-11)
            assert np.allclose(core.focal_eta(mechanism, profile, lw.focal)[1], eta, atol=1e-11)
    flat_tf, flat_tg = core.tf_pool(""), core.target_pool("", "M_flat")
    assert np.all(flat_tf.amp == 0) and np.all(flat_tg.amp == 0) and np.all(flat_tf.flat)
    assert np.all(np.isnan(flat_tg.r))
    assert np.allclose(flat_tf.detection, 0.30, atol=1e-6) and np.allclose(flat_tg.detection, 0.30, atol=1e-6)
    assert np.abs(flat_tf.r2).max() < 1e-12 and np.ptp(flat_tg.truth, axis=0).max() < 1e-12
    assert flat_tg.a[0] != flat_tf.a[0]                             # the target's fluctuation is half the TF's
    t = np.array([0.2, 0.7])
    sub = core.focal_eta("M_aff", "pulse", t, tf_sets=[3, 1], target_sets=[3, 1])
    assert sub[0].shape == (2, 2) and np.allclose(sub[1], core.focal_eta("M_aff", "pulse", t)[1][:, [3, 1]])
    args = core.focal_args("pulse", "M_unrel", [3, 1], [3, 1])
    assert set(args) == {"mechanism", "tf", "a_y", "amp_y", "shape_y"} and args["mechanism"] == "M_unrel"
    assert np.array_equal(args["shape_y"].centre, core.target_pool("pulse", "M_unrel").shape.centre[[3, 1]])
    assert np.array_equal(args["tf"].a, core.tf_pool("pulse").a[[3, 1]])
    assert core.focal_args("pulse", "M_aff")["shape_y"] is None
    eta_x, eta_y = sh.focal_eta(args.pop("mechanism"), args.pop("tf"), t, **args)
    assert np.array_equal(eta_y, core.focal_eta("M_unrel", "pulse", t, [3, 1], [3, 1])[1])
    with pytest.raises(KeyError):
        core.target_pool("pulse", "M_flat")
    with pytest.raises(ValueError):
        core.target_pool("pulse", "M_aff").genes


def test_pools_of_a_mimic_design(mimic, lin):
    assert mimic.kappa == 0.0 and math.isnan(mimic.cramers_v) and mimic.report()["cramers_v"] is None
    assert {m for _, m in mimic.target} == set(dsg.mechanisms("mimic_B_plasma")) and len(mimic.target) == 19
    lw = dgp.law("mimic_B_plasma", lin)
    g = common.rng("sim.leadlag.mimic_B_plasma.focal")              # the first draws of the stream by hand
    first = sh.draw_tf_shapes(g, 4, "sigmoid")
    source = g.integers(0, lin.n_tf, 4)
    tf = mimic.tf_pool("sigmoid")
    assert np.array_equal(tf.shape.centre, first.centre) and np.array_equal(tf.source, source)
    for profile in ("sigmoid", "pulse"):
        tf = mimic.tf_pool(profile)
        assert np.array_equal(tf.p, lin.tf_detect[tf.source]) and np.array_equal(tf.r, lin.tf_r2[tf.source])
        # focal genes are functions of u*: the stored truth is that of a + b phi(u*) under the lineage's law
        eta = tf.a + tf.amp * tf.shape.phi(ex.U_STAR)
        assert np.allclose(tf.truth, ex.truth_curve(eta, lw.library, SIGMA), atol=1e-12)
        for mechanism in ("M_aff", "M_hill08", "M_del010", "M_kin005", "M_unrel"):
            tg = mimic.target_pool(profile, mechanism)
            assert np.array_equal(tg.p, lin.target_detect[tg.source]) and np.array_equal(tg.r, lin.target_r2[tg.source])
            assert tg.detection_error.max() < 1e-6
        ident = mimic.target_pool(profile, "M_ident")
        assert np.array_equal(ident.a, tf.a) and np.array_equal(ident.source, tf.source)
    flat_tf, flat_tg = mimic.tf_pool(""), mimic.target_pool("", "M_flat")
    assert np.array_equal(flat_tf.p, lin.tf_detect[flat_tf.source])
    assert np.array_equal(flat_tg.p, lin.target_detect[flat_tg.source])
    o = mimic.ordering                                              # ordering genes keep their shapes on tau
    eta = o.a + o.amp * o.shape.phi(lin.dpt_quantile(ex.U_STAR))
    assert np.allclose(o.detection, ex.detection(eta, lw.library), atol=1e-12) and o.detection_error.max() < 1e-6
    assert np.array_equal(o.p, lin.extra_detect[o.source])
    for pool in mimic.pools().values():                             # every miss of a target is on record
        s = pool.summary()
        assert s["outside_detection"] == 0 and s["outside_r2"] == int(pool.outside().sum())


def test_the_record_counts_a_set_outside_the_tolerance_once(core):
    """``sim.leadlag_dgp``: 'Each design records the achieved |R2 - r_g| and |detection - p_g|, with tolerance
    0.002 for each.'  Three sets of a pool are moved by hand: one misses its detection target, one its R2 target
    and one both; the record counts three sets, and the two kinds of miss apart in the summary of the pool."""
    o = core.ordering
    free = np.flatnonzero(~o.flat & ~o.at_bound & np.isfinite(o.r))[:3]
    detection, r2 = o.detection.copy(), o.r2.copy()
    detection[free[[0, 2]]] += 0.01
    r2[free[[1, 2]]] += 0.01
    moved = dataclasses.replace(o, detection=detection, r2=r2)
    assert moved.outside().tolist() == np.isin(np.arange(len(o)), free).tolist()
    rep = dataclasses.replace(core, ordering=moved).report()
    assert (rep["pools"]["ordering"]["outside_detection"], rep["pools"]["ordering"]["outside_r2"]) == (2, 2)
    assert rep["outside_tolerance"] == 3 and core.report()["outside_tolerance"] == 0
    tf = core.tf_pool("pulse")                                      # a second pool: the sets of every pool add up
    k = int(np.flatnonzero(~tf.flat & ~tf.at_bound)[0])
    both = dataclasses.replace(tf, detection=tf.detection + 0.01 * (np.arange(len(tf)) == k),
                               r2=tf.r2 + 0.01 * (np.arange(len(tf)) == k))
    rep = dataclasses.replace(core, ordering=moved, tf={**core.tf, "pulse": both}).report()
    assert rep["outside_tolerance"] == 4 and rep["pools"]["tf.pulse"]["outside_detection"] == 1
    # a pool taken unchanged from another design is held to no tolerance and is not counted
    taken = dataclasses.replace(moved, calibrated=False)
    assert dataclasses.replace(core, ordering=taken).report()["outside_tolerance"] == 0


def test_reuse_rules(inp, lin, core, mimic):
    same = ("a", "amp", "p", "r", "source", "flat", "at_bound")

    def equal(x: dgp.Pool, y: dgp.Pool, fields=same) -> bool:
        return (all(np.array_equal(getattr(x, f), getattr(y, f), equal_nan=True) for f in fields)
                and np.array_equal(x.shape.kind, y.shape.kind)
                and np.array_equal(x.shape.centre, y.shape.centre, equal_nan=True))

    # a one-factor design: the core's sets unchanged, its own kappa, what they achieve under its own law
    one = dgp.build_params(small("ofat1"), inp, base=core)
    assert (one.design, one.sets) == ("ofat1", "core") and one.kappa != core.kappa and one.kappa > 0
    assert equal(one.ordering, core.ordering) and not one.ordering.calibrated
    assert {m for _, m in one.target} == set(dsg.mechanisms("ofat1")) and ("pulse", "M_hill02") not in one.target
    for key, pool in one.target.items():
        assert equal(pool, core.target[key]) and not pool.calibrated
    for profile, pool in one.tf.items():
        assert equal(pool, core.tf[profile])
    lw = dgp.law("ofat1", lin, one.kappa)                           # the uniform density: another time of a gene
    o = one.ordering
    eta = o.a + o.amp * o.shape.phi(lw.tau)
    assert np.allclose(o.detection, ex.detection(eta, lw.library), atol=1e-12)
    assert np.abs(o.r2 - core.ordering.r2).max() > 0.01
    assert one.report()["calibrated_genes"] == 0 and one.report()["pools"]["ordering"]["outside_r2"] is None
    # ofat6: the focal (a, b) solved again at detection 0.10, shapes and R2 targets kept
    six = dgp.build_params(small("ofat6"), inp, base=core)
    assert equal(six.ordering, core.ordering) and not six.ordering.calibrated
    for profile in ("sigmoid", "pulse", ""):
        tf, old = six.tf[profile], core.tf[profile]
        assert tf.calibrated and np.all(tf.p == 0.10) and np.allclose(tf.detection, 0.10, atol=1e-6)
        assert np.array_equal(tf.shape.centre, old.shape.centre, equal_nan=True) and np.all(tf.a < old.a)
        assert np.array_equal(tf.r, old.r, equal_nan=True)
    for (profile, mechanism), tg in six.target.items():
        assert tg.calibrated and np.all(tg.p == 0.10) and np.allclose(tg.detection, 0.10, atol=1e-6)
        assert np.array_equal(tg.r, core.target[(profile, mechanism)].r, equal_nan=True) and not tg.outside().any()
    assert np.array_equal(six.target[("pulse", "M_unrel")].shape.centre, core.target[("pulse", "M_unrel")].shape.centre)
    assert six.report()["calibrated_genes"] == N_SETS * (3 + 11)
    # the full-size mimic design: the mimic's sets, and the same law, so the same achieved values and truths
    full = dgp.build_params("fullmimic_B_plasma", inp, base=mimic)
    assert full.sets == "mimic_B_plasma" and set(full.target) == set(mimic.target)
    for name, pool in full.pools().items():
        assert equal(pool, mimic.pools()[name], same + ("detection", "r2")) and not pool.calibrated
    assert np.array_equal(full.tf["pulse"].truth, mimic.tf["pulse"].truth)
    # the global-test design: the core's ordering genes and its own kappa, no focal pool
    m10 = dgp.build_params("m10", inp, base=core)
    assert equal(m10.ordering, core.ordering) and m10.tf == {} and m10.target == {} and m10.kappa > 0
    assert dgp.design_kappa("m10") == (m10.kappa, m10.cramers_v)
    with pytest.raises(ValueError):
        dgp.dataset("m10", 0, m10, inp)
    with pytest.raises(ValueError):
        dgp.build_params("ofat1", inp, base=mimic)
    with pytest.raises(ValueError):
        dgp.build_params("core", inp["mono_macro"])


def test_public_pool_builders(lin):
    lw = dgp.law("m10", lin, 0.6)
    g = np.random.default_rng(0)
    tf = dgp.gene_pool(sh.draw_m10_tf_shapes(g, 3), [0.3, 0.2, 0.5], 0.05, lw, lw.focal, sd=SIGMA, source=[4, 5, 6])
    assert tf.kind == "gene" and tf.source.tolist() == [4, 5, 6] and tf.truth.shape == (402, 3)
    assert np.allclose(tf.detection, [0.3, 0.2, 0.5], atol=1e-6) and np.allclose(tf.r2, 0.05, atol=1e-4)
    resp = dgp.target_pool("M_del005", tf, 0.25, 0.04, lw)
    assert resp.kind == "target" and np.allclose(resp.detection, 0.25, atol=1e-6)
    assert np.allclose(resp.r2, 0.04, atol=1e-4)
    eta_x, eta_y = dgp.focal_eta("M_del005", tf, resp, lw.focal, tf_sets=[2, 0], target_sets=[2, 0])
    assert np.allclose(eta_y[:, 0], resp.a[2] + resp.amp[2] * tf.shape[[2]].phi(lw.focal - 0.05)[:, 0])
    assert np.allclose(eta_x[:, 1], tf.a[0] + tf.amp[0] * tf.shape[[0]].phi(lw.focal)[:, 0])
    flat = dgp.gene_pool(sh.Shapes.flat(2), 0.4, math.nan, lw, lw.tau, truth=False)
    assert np.all(flat.flat) and flat.truth is None and np.allclose(flat.detection, 0.4, atol=1e-6)


def test_save_and_load_round_trip(tmp_path, core, inp):
    kept = dataclasses.replace(core, more={"late": core.tf["sigmoid"]}, extra={"graph": np.arange(6).reshape(3, 2)})
    path = dgp.save(kept, tmp_path)
    assert path == tmp_path / "params" / "core.npz" == dgp.params_path(tmp_path, "core") and path.exists()
    back = dgp.load(tmp_path, "core")
    assert (back.design, back.sets, back.lineage, back.n_sets) == ("core", "core", "B_plasma", N_SETS)
    assert back.kappa == core.kappa and back.cramers_v == core.cramers_v
    assert back.seconds == pytest.approx(dict(core.seconds))
    assert list(back.pools()) == list(kept.pools()) and set(back.tf) == set(core.tf)
    assert set(back.target) == set(core.target)
    for name, pool in kept.pools().items():
        other = back.pools()[name]
        assert (other.kind, other.link, other.calibrated) == (pool.kind, pool.link, pool.calibrated)
        for f in ("a", "amp", "p", "r", "source", "detection", "r2", "flat", "at_bound"):
            x, y = getattr(pool, f), getattr(other, f)
            assert x.dtype == y.dtype and np.array_equal(x, y, equal_nan=True), (name, f)
        assert np.array_equal(pool.shape.kind, other.shape.kind)
        assert np.array_equal(pool.shape.centre, other.shape.centre, equal_nan=True)
        assert np.array_equal(pool.shape.scale, other.shape.scale, equal_nan=True)
        assert (pool.truth is None) == (other.truth is None)
        assert pool.truth is None or np.array_equal(pool.truth, other.truth)
    assert np.array_equal(back.extra["graph"], np.arange(6).reshape(3, 2)) and set(back.more) == {"late"}
    record = json.loads(path.with_suffix(".json").read_text())
    assert record == json.loads(json.dumps(kept.report()))
    assert record["tolerance"] == 0.002 and record["pools"]["tf.pulse"]["genes"] == N_SETS
    assert {"outside_tolerance", "at_bound", "kappa", "cramers_v", "seconds"} <= set(record)
    # the stored sets give the same dataset
    assert same_matrix(dgp.dataset(SMALL, 0, core, inp).Y, dgp.dataset(SMALL, 0, back, inp).Y)
    assert sorted(p.name for p in (tmp_path / "params").iterdir()) == ["core.json", "core.npz"]


# ----------------------------------------------------------------------------
# Counts
# ----------------------------------------------------------------------------


def test_eta_blocks():
    g = np.random.default_rng(4)
    genes = sh.Genes(g.normal(-7.0, 1.0, 23), g.uniform(0.0, 4.0, 23), sh.draw_ordering_shapes(g, 23))
    t, donor = g.random(50), g.integers(0, 3, 50)
    gamma, fluct = g.normal(size=(23, 3)), g.normal(size=(23, 50))
    full = genes.eta(t).T + gamma[:, donor] + fluct
    for block in (None, 1, 7, 23, 100):
        parts = list(dgp.eta_blocks(genes, t, donor, gamma, fluct, block=block))
        assert np.allclose(np.vstack(parts), full, atol=1e-13) and all(p.flags.c_contiguous for p in parts)
    assert [b.shape for b in dgp.eta_blocks(genes, t, block=7)] == [(7, 50), (7, 50), (7, 50), (2, 50)]
    assert np.allclose(np.vstack(list(dgp.eta_blocks(genes, t))), genes.eta(t).T, atol=1e-13)
    assert dgp.block_genes(31779) == 125 and dgp.block_genes(10 ** 9) == 1


def test_nb_counts_against_a_plain_draw_whatever_the_blocks():
    g = np.random.default_rng(1)
    n, G = 700, 37
    eta, lib = g.normal(-7.5, 1.5, (G, n)), np.exp(g.normal(8.5, 0.6, n))
    # gene after gene, each over the cells: one numpy call on the (genes, cells) array of success probabilities
    plain = np.random.default_rng(21).negative_binomial(5, 5.0 / (5.0 + lib * np.exp(eta)))
    assert 0.05 < (plain > 0).mean() < 0.9
    for cuts in ([G], [1] * G, [5, 20, 12]):
        blocks = np.split(eta, np.cumsum(cuts)[:-1])
        Y = dgp.nb_counts(np.random.default_rng(21), blocks, lib)
        assert sp.issparse(Y) and Y.format == "csr" and Y.dtype == np.int32 and Y.shape == (n, G)
        assert Y.has_sorted_indices and Y.nnz == np.count_nonzero(plain) and np.array_equal(Y.toarray(), plain.T)
    assert np.array_equal(eta, np.vstack(blocks))                   # the blocks are not written to
    assert dgp.nb_counts(np.random.default_rng(0), [], lib).shape == (n, 0)
    with pytest.raises(ValueError):
        dgp.nb_counts(np.random.default_rng(0), [eta.T], lib)


def test_nb_counts_have_the_negative_binomial_law():
    n = 200000
    means = np.array([0.3, 4.0, 60.0])
    lib = np.full(n, 5000.0)
    eta = np.repeat(np.log(means / 5000.0)[:, None], n, axis=1)
    Y = dgp.nb_counts(np.random.default_rng(3), [eta], lib).toarray()
    for j, mu in enumerate(means):
        var = mu + mu * mu / 5.0                                    # NB with size 5
        assert Y[:, j].mean() == pytest.approx(mu, abs=5 * math.sqrt(var / n))
        assert Y[:, j].var() == pytest.approx(var, rel=0.03)
        p0 = (5.0 / (5.0 + mu)) ** 5
        assert (Y[:, j] == 0).mean() == pytest.approx(p0, abs=5 * math.sqrt(p0 * (1 - p0) / n) + 1e-9)


def test_extra_zeros():
    g = np.random.default_rng(0)
    n, G = 5000, 40
    eta, lib = g.normal(-8.0, 1.0, (G, n)), np.full(n, 4000.0)
    plain = dgp.nb_counts(np.random.default_rng(9), [eta], lib).toarray()
    thinned = dgp.nb_counts(np.random.default_rng(9), [eta[:25], eta[25:]], lib, zero_prob=0.1)
    assert thinned.dtype == np.int32 and thinned.has_sorted_indices
    Z = thinned.toarray()
    assert np.all((Z == plain) | (Z == 0))
    lost, nnz = np.count_nonzero((plain > 0) & (Z == 0)), np.count_nonzero(plain)
    assert abs(lost / nnz - 0.1) < 4 * math.sqrt(0.09 / nnz)
    ones, more = plain == 1, plain >= 3                             # an extra zero does not depend on the count
    assert abs((Z[ones] == 0).mean() - (Z[more] == 0).mean()) < 0.02
    # by hand: after all counts, one uniform per gene and cell, gene after gene
    h = np.random.default_rng(9)
    y = h.negative_binomial(5, 5.0 / (5.0 + lib * np.exp(eta)))
    y[h.random((G, n)) < 0.1] = 0
    assert np.array_equal(Z, y.T)
    for cuts in ([G], [1] * G):                                     # whatever the blocks
        again = dgp.nb_counts(np.random.default_rng(9), np.split(eta, np.cumsum(cuts)[:-1]), lib, zero_prob=0.1)
        assert same_matrix(again, thinned)


# ----------------------------------------------------------------------------
# A dataset
# ----------------------------------------------------------------------------


def test_dataset_structure_and_determinism(inp, lin, core):
    a = dgp.dataset(SMALL, 0, core, inp)
    b = dgp.dataset(SMALL, 0, core, inp)
    n_o, P = lin.n_O, 88
    assert a.label == "sim.leadlag.core.rep000" and a.design == "core" and a.r == 0
    assert a.Y.format == "csr" and a.Y.dtype == np.int32 and a.Y.shape == (600, n_o + 2 * P) and a.Y.has_sorted_indices
    assert (a.n, a.n_genes, a.n_ordering, a.donors) == (600, n_o + 176, n_o, 8)
    assert same_matrix(a.Y, b.Y)                                    # the same label gives the same dataset
    for f in ("tau", "u_star", "donor", "lib", "root", "terminal", "gamma", "focal_mean"):
        assert np.array_equal(getattr(a, f), getattr(b, f))
    # columns: the ordering genes, then the focal genes in pair order, the TF before its target
    assert a.pairs == dsg.pairs("core", 0) and np.array_equal(a.tf, n_o + 2 * np.arange(P))
    assert np.array_equal(a.target, a.tf + 1) and np.array_equal(a.ordering, np.arange(n_o))
    assert np.array_equal(a.focal, np.arange(n_o, n_o + 2 * P))
    assert np.all(a.roles[:n_o] == dgp.ROLE_ORDERING) and np.all(a.roles[a.tf] == dgp.ROLE_TF)
    assert np.all(a.roles[a.target] == dgp.ROLE_TARGET) and a.roles.dtype == np.int8
    assert a.tf_set.tolist() == [p.tf_set for p in a.pairs] and a.target_set.tolist() == [p.target_set for p in a.pairs]
    assert max(a.tf_set) == 7 and a.focal_mean.shape == (600, 2 * P) and a.zero_prob == 0.0
    # the cells are the first draws of the dataset label
    cells = dgp.draw_cells(SMALL, lin, core.kappa, common.rng("sim.leadlag.core.rep000"))
    assert np.array_equal(a.tau, cells.tau) and np.array_equal(a.lib, cells.lib) and np.array_equal(a.root, cells.root)
    assert a.lib_all is None and a.source is None and a.library() is a.lib and a.library("lib_nondom") is a.lib
    with pytest.raises(KeyError):
        a.library("lib_all")
    # donor effects: N(0, 0.3^2) per gene and donor, none for the two genes of an M_flat pair
    flat = np.array([p.mechanism == "M_flat" for p in a.pairs])
    assert a.gamma.shape == (n_o + 2 * P, 8) and flat.sum() == 8
    assert np.all(a.gamma[a.tf[flat]] == 0) and np.all(a.gamma[a.target[flat]] == 0)
    rest = np.delete(a.gamma, np.r_[a.tf[flat], a.target[flat]], axis=0)
    assert np.all(rest != 0) and rest.std() == pytest.approx(0.3, rel=0.05) and abs(rest.mean()) < 0.02
    ident = [i for i, p in enumerate(a.pairs) if p.mechanism == "M_ident"]
    assert not np.allclose(a.gamma[a.tf[ident]], a.gamma[a.target[ident]])       # the target has its own
    # another replicate differs
    c = dgp.dataset(SMALL, 1, core, inp, pairs=layout("core", 1, N_SETS))
    assert c.label == "sim.leadlag.core.rep001" and not same_matrix(a.Y, c.Y) and not np.array_equal(a.tau, c.tau)
    assert c.tf_set.tolist() != a.tf_set.tolist()
    with pytest.raises(IndexError):                                 # replicate 1 needs sets beyond a pool of 8
        dgp.dataset(SMALL, 1, core, inp)
    with pytest.raises(ValueError):
        dgp.dataset(small("ofat1"), 0, core, inp)


def test_dataset_is_the_documented_sequence_of_draws(inp, lin, core):
    """Every draw of a core dataset in its order, written with plain numpy calls on the generator of its label:
    uniforms of the times, normals of the libraries, donor effects, eps, eps', then the counts gene after gene."""
    ds = dgp.dataset(SMALL, 0, core, inp)
    n, n_o, P, D = 600, lin.n_O, 88, 8
    g = common.rng("sim.leadlag.core.rep000")
    uniform, z = g.random(n), g.standard_normal(n)
    donor = np.repeat(np.arange(D), n // D)
    tau = dgp.TimeLaw("beta", D, core.kappa).tau(uniform, donor)
    lib = np.exp(lin.log_L_med + lin.s_lib * z)
    gamma = 0.3 * g.standard_normal((n_o + 2 * P, D))
    eps = 0.3 * g.standard_normal((P, n))
    ident = [i for i, p in enumerate(ds.pairs) if p.mechanism == "M_ident"]
    eps2 = 0.3 * g.standard_normal((len(ident), n))
    assert len(ident) == 8 and np.array_equal(ds.tau, tau) and np.array_equal(ds.lib, lib)
    o = core.ordering
    eta = np.empty((n_o + 2 * P, n))
    eta[:n_o] = (o.a + o.amp * o.shape.phi(tau)).T + gamma[:n_o][:, donor]
    for i, p in enumerate(ds.pairs):
        m = sh.mechanism(p.mechanism)
        eta_x, eta_y = core.focal_eta(p.mechanism, p.profile, tau, [p.tf_set], [p.target_set])
        fx, fy = m.coef_x[0] * eps[i], m.coef_y[0] * eps[i]
        if i in ident:
            fy = fy + m.coef_y[1] * eps2[ident.index(i)]
        k = n_o + 2 * i
        donor_x, donor_y = (0.0, 0.0) if p.mechanism == "M_flat" else (gamma[k, donor], gamma[k + 1, donor])
        eta[k], eta[k + 1] = eta_x[:, 0] + fx + donor_x, eta_y[:, 0] + fy + donor_y
    counts = g.negative_binomial(5, 5.0 / (np.exp(eta) * lib + 5.0))
    assert np.array_equal(ds.Y.toarray(), counts.T)
    assert np.allclose(ds.focal_mean, (lib * np.exp(eta[n_o:])).T, rtol=1e-12)


def expected_totals(mean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sd of the column totals of NB(size 5) counts with cell means ``mean`` (cells x genes)."""
    return mean.sum(axis=0), np.sqrt((mean + mean * mean / 5.0).sum(axis=0))


def test_counts_follow_the_means_of_their_columns(big, core):
    n_o = len(core.ordering)
    o = core.ordering
    mean = big.lib[:, None] * np.exp(o.a + o.amp * sh.phi(o.shape.kind, o.shape.centre, o.shape.scale, big.tau))
    total = np.asarray(big.Y.sum(axis=0)).ravel()
    centre, sd = expected_totals(mean)
    assert np.abs((total[:n_o] - centre) / sd).max() < 4.5
    centre, sd = expected_totals(big.focal_mean)                    # the focal block, in column order
    assert np.abs((total[n_o:] - centre) / sd).max() < 4.5
    assert np.abs((total[n_o:][::-1] - centre) / sd).max() > 6      # ... and not in the reverse order


def test_larger_draw_meets_the_calibrated_detection_and_r2(big, core, lin):
    """Simulated detection and R2 of the calibrated genes against their targets, within Monte Carlo error."""
    n, n_o = big.n, len(core.ordering)
    lw = dgp.law(SMALL, lin, core.kappa)
    x = np.log1p(1e4 * big.Y.toarray() / big.lib[:, None])
    detected = np.asarray((big.Y > 0).mean(axis=0)).ravel()
    pools = [core.ordering] + [core.tf_pool(p.profile) for p in big.pairs]
    target, achieved, flat, bound = [np.empty(big.n_genes) for _ in range(4)]
    target[:n_o], achieved[:n_o] = core.ordering.p, core.ordering.r2
    flat[:n_o], bound[:n_o] = core.ordering.flat, core.ordering.at_bound
    r_target = np.full(big.n_genes, np.nan)
    r_target[:n_o] = core.ordering.r
    # E[x | tau_i] at donor effect 0 of every gene: the exact expectation at the cell's own time
    o = core.ordering
    cond = np.empty((n, big.n_genes))
    cond[:, :n_o] = ex.truth_curve(o.a + o.amp * o.shape.phi(big.tau), lw.library, 0.0)
    for i, p in enumerate(big.pairs):
        m = sh.mechanism(p.mechanism)
        tf, tg = core.tf_pool(p.profile), core.target_pool(p.profile, p.mechanism)
        eta_x, eta_y = core.focal_eta(p.mechanism, p.profile, big.tau, [p.tf_set], [p.target_set])
        for col, pool, j, eta, coef in ((big.tf[i], tf, p.tf_set, eta_x, m.coef_x),
                                        (big.target[i], tg, p.target_set, eta_y, m.coef_y)):
            cond[:, col] = ex.truth_curve(eta[:, 0], lw.library, float(sh.fluctuation_sd(coef)))
            target[col], achieved[col], flat[col], bound[col] = pool.p[j], pool.r2[j], pool.flat[j], pool.at_bound[j]
            r_target[col] = pool.r[j]
    assert len(pools) == 89
    se = np.sqrt(target * (1 - target) / n)
    assert np.abs(detected - target).max() < 0.02 and np.abs((detected - target) / se).max() < 4.5
    assert abs((detected - target).mean()) < 0.001
    # R2 of x on time: Cov(x, E[x | tau]) / Var(x), since E[x | tau] is the regression of x on tau
    xc, cc = x - x.mean(axis=0), cond - cond.mean(axis=0)
    r2 = (xc * cc).sum(axis=0) / (xc * xc).sum(axis=0)
    se_r2 = np.sqrt(np.maximum(achieved, 0.002) / n)
    assert np.abs((r2 - achieved) / se_r2).max() < 5.0 and np.abs(r2 - achieved).max() < 0.03
    free = (flat == 0) & (bound == 0) & np.isfinite(r_target)
    assert free.sum() > 250 and np.abs(r2[free] - r_target[free]).max() < 0.03
    assert abs((r2[free] - r_target[free]).mean()) < 0.002 and np.all(np.abs(r2[flat == 1]) < 1e-9)
    # and the regression itself: the mean of x in 20 groups of cells along tau follows E[x | tau]
    group = np.minimum((big.u_star * 20).astype(int), 19)
    gap = np.array([(x[group == k] - cond[group == k]).mean(axis=0) for k in range(20)])
    spread = x.std(axis=0) / math.sqrt(n / 20)
    assert np.abs(gap / np.maximum(spread, 1e-12)).max() < 5.5


def test_cell_fluctuation_and_coupling_of_every_mechanism(big, core):
    """log(mean count) - log lib - noise-free log-rate is coef[0] eps + coef[1] eps' with eps, eps' ~ N(0, 0.3^2)."""
    n = big.n
    seen = set()
    for i, p in enumerate(big.pairs):
        eta_x, eta_y = core.focal_eta(p.mechanism, p.profile, big.tau, [p.tf_set], [p.target_set])
        fx = np.log(big.focal_mean[:, 2 * i] / big.lib) - eta_x[:, 0]
        fy = np.log(big.focal_mean[:, 2 * i + 1] / big.lib) - eta_y[:, 0]
        delay = {"M_del002": 0.02, "M_del005": 0.05, "M_del010": 0.10, "M_kin002": 0.02,
                 "M_kin005": 0.05}.get(p.mechanism, 0.0)
        c = 0.0 if p.mechanism == "M_unrel" else 0.5 * math.exp(-delay / 0.02)
        var_y = c * c * 0.09 + (0.75 * 0.09 if p.mechanism == "M_ident" else 0.0)
        tol = 5 * 0.09 * math.sqrt(2.0 / n)
        assert fx.var() == pytest.approx(0.09, abs=tol) and abs(fx.mean()) < 5 * 0.3 / math.sqrt(n)
        assert fy.var() == pytest.approx(var_y, abs=tol)
        assert np.cov(fx, fy)[0, 1] == pytest.approx(c * 0.09, abs=tol)     # 0.5 x 0.3^2 for the delay-0 links
        if p.mechanism in ("M_flat", "M_aff", "M_hill02", "M_hill08"):
            assert np.allclose(fy, 0.5 * fx, atol=1e-9)                 # within-cell correlation 1
        if p.mechanism == "M_ident":
            assert np.corrcoef(fx, fy)[0, 1] == pytest.approx(0.5, abs=0.02)
        if i:                                                       # each pair has its own eps
            q = big.pairs[0]
            other = (np.log(big.focal_mean[:, 0] / big.lib)
                     - core.focal_eta(q.mechanism, q.profile, big.tau, [q.tf_set], [q.target_set])[0][:, 0])
            assert abs(np.corrcoef(fx, other)[0, 1]) < 5 / math.sqrt(n)
        seen.add(p.mechanism)
    assert seen == set(dsg.MECHANISMS)


def test_one_factor_datasets(inp, lin, core):
    # ofat9: both libraries, counts on lib_nondom
    d9 = small("ofat9")
    p9 = dgp.build_params(d9, inp, base=core)
    ds = dgp.dataset(d9, 0, p9, inp)
    f = dgp.nonlibrary_share(lin, ds.u_star)
    assert ds.lib_all is not None and np.allclose(ds.lib, (1 - f) * ds.lib_all, rtol=1e-14)
    assert ds.library("lib_all") is ds.lib_all and ds.library("lib_nondom") is ds.lib
    assert len(ds.pairs) == 48 and ds.Y.shape == (600, lin.n_O + 96)
    i = next(k for k, p in enumerate(ds.pairs) if p.mechanism == "M_unrel")
    pool, j = p9.target_pool(ds.pairs[i].profile, "M_unrel"), ds.pairs[i].target_set
    eta = pool.a[j] + pool.amp[j] * pool.shape[[j]].phi(ds.tau)[:, 0] + ds.gamma[ds.target[i], ds.donor]
    assert np.allclose(ds.focal_mean[:, 2 * i + 1], ds.lib * np.exp(eta), rtol=1e-10)
    # ofat8: the library follows u*
    d8 = dataclasses.replace(dsg.design("ofat8"), n=4000)
    c8 = dgp.draw_cells(d8, lin, 0.7, np.random.default_rng(6))
    assert np.corrcoef(np.log(c8.lib), c8.u_star)[0, 1] == pytest.approx(lin.rho_lib, abs=0.06)
    # ofat4: one donor; ofat3: fewer cells; ofat2: a sparse window of tau
    assert dgp.draw_cells("ofat4", lin, 0.0, np.random.default_rng(6)).donors == 1
    assert dgp.draw_cells("ofat3", lin, 0.7, np.random.default_rng(6)).n == 1000
    c2 = dgp.draw_cells(dataclasses.replace(dsg.design("ofat2"), n=40000), lin, 0.0, np.random.default_rng(6))
    inside = ((c2.tau > 0.35) & (c2.tau < 0.55)).mean()
    assert inside == pytest.approx(0.0025, abs=4 * math.sqrt(0.0025 / 40000))
    # ofat7: the counts of the same streams with extra zeros
    d7 = small("ofat7")
    p7 = dgp.build_params(d7, inp, base=core)
    cells = dgp.draw_cells(d7, lin, p7.kappa, np.random.default_rng(12))
    pairs = dsg.pairs("ofat7", 0)
    with_zeros = dgp.generate(d7, p7, cells, pairs, np.random.default_rng(13))
    without = dgp.generate(dataclasses.replace(d7, zero_inflation=0.0), p7, cells, pairs, np.random.default_rng(13))
    assert with_zeros.zero_prob == 0.1 and without.zero_prob == 0.0
    A, B = with_zeros.Y.toarray(), without.Y.toarray()
    assert np.all((A == B) | (A == 0)) and A.sum() < B.sum()
    assert 1 - with_zeros.Y.nnz / without.Y.nnz == pytest.approx(0.1, abs=4 * math.sqrt(0.09 / without.Y.nnz))
    assert np.array_equal(with_zeros.focal_mean, without.focal_mean)        # the mean before extra zeros
    assert p7.ordering.detection == pytest.approx(0.9 * core.ordering.detection, abs=0.01)


def test_mimic_dataset(inp, lin, mimic):
    pairs = layout("mimic_B_plasma", 0, 4)
    ds = dgp.dataset("mimic_B_plasma", 0, mimic, inp, pairs=pairs)
    label = "sim.leadlag.mimic_B_plasma.rep000"
    cells = dgp.draw_mimic_cells("mimic_B_plasma", lin, common.rng(label + ".cells"))
    assert ds.label == label and ds.n == 800 and ds.donors == lin.D_L and ds.Y.shape == (800, lin.n_O + 200)
    assert np.array_equal(ds.source, cells.source) and np.array_equal(ds.u_star, cells.u_star)
    assert np.array_equal(ds.lib, lin.cell_lib[ds.source]) and np.array_equal(ds.tau, lin.dpt_quantile(ds.u_star))
    assert len(ds.pairs) == 100 and ds.gamma.shape == (lin.n_O + 200, lin.D_L)
    assert not np.allclose(ds.tau, ds.u_star, atol=0.02)
    # the donor effects and eps are the first draws of the dataset label (no cell is drawn from it)
    g = common.rng(label)
    gamma = 0.3 * g.standard_normal((lin.n_O + 200, lin.D_L))
    eps = 0.3 * g.standard_normal((100, 800))
    keep = np.array([p.mechanism != "M_flat" for p in pairs])
    assert np.array_equal(ds.gamma[ds.tf[keep]], gamma[ds.tf[keep]])
    assert np.array_equal(ds.gamma[: lin.n_O], gamma[: lin.n_O])
    # focal genes are functions of u*: an M_unrel target has no fluctuation, a TF carries eps
    for i, p in enumerate(pairs):
        if p.mechanism != "M_unrel":
            continue
        tg, tf = mimic.target_pool(p.profile, "M_unrel"), mimic.tf_pool(p.profile)
        eta_y = tg.a[p.target_set] + tg.amp[p.target_set] * tg.shape[[p.target_set]].phi(ds.u_star)[:, 0]
        mean_y = ds.lib * np.exp(eta_y + ds.gamma[ds.target[i], ds.donor])
        assert np.allclose(ds.focal_mean[:, 2 * i + 1], mean_y, rtol=1e-10)
        eta_x = tf.a[p.tf_set] + tf.amp[p.tf_set] * tf.shape[[p.tf_set]].phi(ds.u_star)[:, 0]
        mean_x = ds.lib * np.exp(eta_x + eps[i] + ds.gamma[ds.tf[i], ds.donor])
        assert np.allclose(ds.focal_mean[:, 2 * i], mean_x, rtol=1e-10)
    # ordering genes keep their shapes on tau: their totals follow the means at tau, not at u*
    o = mimic.ordering
    total = np.asarray(ds.Y[:, : lin.n_O].sum(axis=0)).ravel()

    def z_scores(time: np.ndarray) -> np.ndarray:
        eta = o.a + o.amp * o.shape.phi(time) + ds.gamma[: lin.n_O, ds.donor].T
        centre, sd = expected_totals(ds.lib[:, None] * np.exp(eta))
        return (total - centre) / sd

    assert np.abs(z_scores(ds.tau)).max() < 4.5 < np.abs(z_scores(ds.u_star)).max()
    # a timing-only dataset: another label, so other cells and counts, on the same layout
    timing = dgp.dataset("mimic_B_plasma", 0, mimic, inp, pairs=pairs, label=dsg.timing_label("mimic_B_plasma", 0))
    assert timing.label == "sim.leadlag.mimic_B_plasma.timing0" and not np.array_equal(timing.source, ds.source)
    again = dgp.draw_mimic_cells("mimic_B_plasma", lin, common.rng("sim.leadlag.mimic_B_plasma.timing0.cells"))
    assert np.array_equal(timing.source, again.source) and not same_matrix(timing.Y, ds.Y)
    assert dgp.dataset("mimic_B_plasma", 0, mimic, inp, pairs=pairs, keep_mean=False).focal_mean is None
    # the delay-0 TF sets of a profile are disjoint within a replicate of the real layout
    real = dsg.pairs("mimic_B_plasma", 3)
    sets = [p.tf_set for p in real if p.mechanism in dsg.DELAY0 and p.profile == "pulse"]
    assert len(sets) == 32 == len(set(sets))
