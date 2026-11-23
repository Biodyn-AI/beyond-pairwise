"""Tests of ``sagmb.sim.leadlag.expect``: the sums against a brute-force sum to a far tail and a Monte Carlo sample,
the table against the direct sum over the range used, Gauss-Hermite against scipy quadrature, the detection
formula, the population R2 and the calibration against slow implementations written here, the cross-moment and
r_res against Monte Carlo, zero inflation."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, optimize, special, stats

from sagmb.sim.leadlag import expect as ex
from sagmb.sim.leadlag import shapes as sh

SIGMA = 0.3


# ----------------------------------------------------------------------------
# slow references (no shared code with the module)
# ----------------------------------------------------------------------------


def far_tail_moments(mu, lib, n_max=None):
    """E[x] and E[x^2] by the pmf written with log-gamma functions, summed far beyond the 1 - 1e-10 quantile."""
    n_max = int(60 * mu + 400) if n_max is None else n_max
    y = np.arange(n_max + 1.0)
    log_pmf = (special.gammaln(y + 5) - special.gammaln(5.0) - special.gammaln(y + 1)
               + 5 * math.log(5 / (5 + mu)) + (y * math.log(mu / (5 + mu)) if mu > 0 else np.where(y > 0, -np.inf, 0)))
    pmf = np.exp(log_pmf)
    x = np.log1p(1e4 * y / lib)
    return float(pmf @ x), float(pmf @ (x * x))


def nb_counts(rng, mean):
    """NB(size 5) counts of the given means as a gamma mixture of Poisson counts."""
    return rng.poisson(mean * rng.gamma(5.0, 1.0 / 5.0, size=np.shape(mean)))


def core_law(n_classes=20, zero_prob=0.0):
    return ex.LibraryLaw(ex.normal_library_classes(math.log(5000.0), 0.8, n_classes), zero_prob)


def beta_tau(u=ex.U_STAR):
    """tau = G^-1(u*) of the core density Beta(0.6, 1.6) without donor confounding."""
    return stats.beta.ppf(u, 0.6, 1.6)


# ----------------------------------------------------------------------------
# layer 1: the direct sum
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("mu,lib", [(0.003, 5000.0), (0.4, 800.0), (2.5, 5000.0), (40.0, 30000.0), (700.0, 2000.0)])
def test_direct_sum_against_far_tail(mu, lib):
    m, m2 = ex.direct_moments(mu, lib)
    fm, fm2 = far_tail_moments(mu, lib)
    q = stats.nbinom.ppf(1 - 1e-10, 5, 5 / (5 + mu))
    x_q = math.log1p(1e4 * q / lib)
    # the sum stops at the 1 - 1e-10 quantile: it misses a mass below 1e-10, at x above x_q
    assert 0 <= fm - m <= 3e-10 * x_q
    assert 0 <= fm2 - m2 <= 3e-10 * x_q ** 2
    assert m.shape == () and ex.direct_moments(0.0, lib) == (0.0, 0.0)


def test_direct_sum_against_monte_carlo():
    rng = np.random.default_rng(101)
    n = 2_000_000
    for mu, lib in ((0.3, 5000.0), (3.0, 1500.0), (60.0, 20000.0)):
        x = np.log1p(1e4 * nb_counts(rng, np.full(n, mu)) / lib)
        m, m2 = ex.direct_moments(mu, lib)
        assert abs(x.mean() - m) < 5 * x.std() / math.sqrt(n)
        assert abs((x * x).mean() - m2) < 5 * (x * x).std() / math.sqrt(n)


def test_direct_sum_broadcasts_and_inflates():
    mu = np.array([[0.2], [5.0]])
    lib = np.array([1000.0, 5000.0, 20000.0])
    m, m2 = ex.direct_moments(mu, lib)
    assert m.shape == m2.shape == (2, 3)
    assert m[1, 0] == pytest.approx(far_tail_moments(5.0, 1000.0)[0], abs=1e-8)
    z, z2 = ex.direct_moments(mu, lib, zero_prob=0.1)
    np.testing.assert_allclose(z, 0.9 * m, rtol=1e-15)
    np.testing.assert_allclose(z2, 0.9 * m2, rtol=1e-15)


# ----------------------------------------------------------------------------
# layer 2: the table
# ----------------------------------------------------------------------------


def test_table_against_direct_sum_over_the_range_used():
    """Agreement to 1e-7 for mean counts from 1e-9 to 1e6 and libraries from 100 to 1e6 (the simulated libraries
    lie between about 500 and 1e5), and at the two ends of the library grid."""
    rng = np.random.default_rng(7)
    mu = np.exp(rng.uniform(math.log(1e-9), math.log(3e4), 400))
    lib = np.exp(rng.uniform(math.log(100.0), math.log(1e6), 400))
    mu = np.concatenate([mu, [3e5, 1e6, 1e6, 2.0, 40.0, 2.0, 40.0]])
    lib = np.concatenate([lib, [700.0, 5000.0, 1e5, 10.0, 10.0, 1e7, 1e7]])
    m, m2 = ex.moments(mu, lib)
    d, d2 = ex.direct_moments(mu, lib)
    assert np.abs(m - d).max() < 1e-8
    assert np.abs(m2 - d2).max() < 1e-7
    # the table holds the full expectation, the direct sum stops at the 1 - 1e-10 quantile
    assert np.all(m - d > -1e-10) and np.all(m2 - d2 > -1e-9)


def test_table_interpolation_error_and_integral_nodes():
    rng = np.random.default_rng(8)
    mu = np.exp(rng.uniform(math.log(1e-8), math.log(1e12), 3000))
    lib = np.exp(rng.uniform(math.log(10.0), math.log(1e7), 3000))
    m, m2 = ex.moments(mu, lib)
    i, i2 = ex.integral_moments(mu, lib)
    assert np.abs(m - i).max() < 1e-10
    assert np.abs(m2 - i2).max() < 1e-9
    # the integral identities against the far-tail sum, where that sum is complete to 1e-13
    for a, b in ((0.05, 3000.0), (1.0, 500.0), (7.0, 5000.0), (150.0, 50000.0)):
        fm, fm2 = far_tail_moments(a, b)
        im, im2 = ex.integral_moments(a, b)
        assert float(im) == pytest.approx(fm, abs=2e-12) and float(im2) == pytest.approx(fm2, abs=2e-11)


def test_table_beyond_its_ends_and_input_checks():
    # below the first node the moments are proportional to the mean count
    m, m2 = ex.moments(1e-11, 4000.0)
    assert float(m) == pytest.approx(1e-11 * math.log1p(2.5), rel=1e-6)
    assert float(m2) == pytest.approx(1e-11 * math.log1p(2.5) ** 2, rel=1e-6)
    assert ex.moments(0.0, 4000.0) == (0.0, 0.0)
    # above the last node (mean 1e13) x shifts by the log of the ratio of the means
    for lib in (100.0, 5000.0, 1e6):
        m, m2 = ex.moments(3e15, lib)
        i, i2 = ex.integral_moments(3e15, lib)
        assert float(m) == pytest.approx(float(i), abs=1e-8) and float(m2) == pytest.approx(float(i2), abs=1e-7)
        # the continuous limit: Y / mu is Gamma(5, rate 5) distributed
        cont = integrate.quad(lambda g: stats.gamma.pdf(g, 5, scale=0.2) * math.log1p(1e4 * 3e15 * g / lib), 0, 30)[0]
        assert float(m) == pytest.approx(cont, abs=1e-7)
    assert ex.moments(np.ones((2, 3)), 5000.0)[0].shape == (2, 3)
    z, z2 = ex.moments(2.0, 5000.0, zero_prob=0.1)
    m, m2 = ex.moments(2.0, 5000.0)
    assert float(z) == pytest.approx(0.9 * float(m)) and float(z2) == pytest.approx(0.9 * float(m2))
    for bad in ((1.0, 5.0), (1.0, 2e7), (-1.0, 5000.0), (np.nan, 5000.0)):
        with pytest.raises(ValueError):
            ex.moments(*bad)


# ----------------------------------------------------------------------------
# Gauss-Hermite, detection, library classes
# ----------------------------------------------------------------------------


def test_gauss_hermite_rule():
    z, w = ex.gauss_hermite()
    assert z.size == w.size == 8 == ex.GH_ORDER and w.sum() == pytest.approx(1.0, abs=1e-15)
    for k in range(16):                                              # exact up to degree 15
        want = 0.0 if k % 2 else float(special.factorial2(k - 1)) if k else 1.0
        assert float(w @ z ** k) == pytest.approx(want, abs=1e-10 * max(1.0, abs(want)))
    assert float(w @ np.exp(SIGMA * z)) == pytest.approx(math.exp(SIGMA ** 2 / 2), abs=1e-14)


@pytest.mark.parametrize("eta,sd", [(-9.5, 0.3), (-7.0, 0.3), (-5.0, 0.15), (-11.0, 0.3 * 0.5 * math.exp(-1))])
def test_gauss_hermite_against_scipy_quadrature(eta, sd):
    """A gene's moments and detection at one time point: 8 nodes against adaptive quadrature over the normal."""
    law = ex.LibraryLaw(np.array([900.0, 4000.0, 21000.0]))
    still = ex.LibraryLaw(law.lib[0])

    def over_normal(f):
        return integrate.quad(lambda z: stats.norm.pdf(z) * f(eta + sd * z), -9, 9, epsabs=1e-13, epsrel=1e-13)[0]

    m, m2 = ex.moments_curve(np.array([eta]), law, sd)
    assert float(m[0]) == pytest.approx(over_normal(lambda e: float(ex.moments_curve(np.array([e]), still)[0][0])),
                                        abs=1e-9)
    assert float(m2[0]) == pytest.approx(over_normal(lambda e: float(ex.moments_curve(np.array([e]), still)[1][0])),
                                         abs=1e-9)
    det = ex.detection_curve(np.array([eta]), law, sd)
    want = over_normal(lambda e: float(np.mean(1 - (5 / (5 + law.lib[0] * math.exp(e))) ** 5)))
    assert float(det[0]) == pytest.approx(want, abs=1e-9)


def test_detection_formula():
    mu = np.array([0.0, 1e-6, 0.03, 0.7, 4.0, 90.0, 5000.0])
    np.testing.assert_allclose(ex.zero_probability(mu), stats.nbinom.pmf(0, 5, 5 / (5 + mu)), rtol=1e-13)
    lib = np.array([[800.0, 3000.0, 9000.0], [1200.0, 5000.0, 30000.0]])
    law = ex.LibraryLaw(lib)
    eta = np.array([[-8.0, -6.5], [-9.0, -3.0]])
    det = ex.detection_curve(eta, law)
    for t in range(2):
        for g in range(2):
            want = np.mean(1 - stats.nbinom.pmf(0, 5, 5 / (5 + lib[t] * math.exp(eta[t, g]))))
            assert det[t, g] == pytest.approx(want, abs=1e-14)
    # the population detection: equal weights by default for a curve that is not on the standard points
    np.testing.assert_allclose(ex.detection(eta, law), det.mean(axis=0), rtol=1e-15)
    np.testing.assert_allclose(ex.detection(eta, law, weight=[3.0, 1.0]), 0.75 * det[0] + 0.25 * det[1], rtol=1e-15)
    assert ex.detection(eta[:, 0], law) == pytest.approx(det[:, 0].mean())
    # extra zeros
    np.testing.assert_allclose(ex.detection_curve(eta, ex.LibraryLaw(lib, 0.1)), 0.9 * det, rtol=1e-15)
    # Monte Carlo
    rng = np.random.default_rng(5)
    n = 400_000
    k = rng.integers(0, 3, n)
    y = nb_counts(rng, lib[1, k] * np.exp(-9.0 + 0.3 * rng.standard_normal(n)))
    got = float(ex.detection_curve(np.array([0.0, -9.0]), law, 0.3)[1])
    assert abs((y > 0).mean() - got) < 5 * math.sqrt(got * (1 - got) / n)


def test_standard_points_and_weights():
    assert ex.U_STAR.shape == ex.U_WEIGHT.shape == (402,)
    assert ex.U_STAR[0] == 0 and ex.U_STAR[-1] == 1
    np.testing.assert_allclose(ex.U_STAR[1:-1], (np.arange(400) + 0.5) / 400, rtol=0, atol=0)
    assert ex.U_WEIGHT[0] == ex.U_WEIGHT[-1] == 0 and ex.U_WEIGHT.sum() == pytest.approx(1.0)
    assert np.all(ex.U_WEIGHT[1:-1] == 1 / 400)
    np.testing.assert_array_equal(ex.u_weight(402), ex.U_WEIGHT)
    np.testing.assert_allclose(ex.u_weight(7), 1 / 7)
    from sagmb.leadlag import pseudotime
    assert ex.N_BINS == pseudotime.R2_BINS and ex.SIZE == 5 and ex.TAIL == 1e-10
    with pytest.raises(ValueError):
        ex.detection(np.zeros(4), core_law(), weight=[1.0, 1.0])


def test_library_classes_and_law():
    lib = ex.normal_library_classes(math.log(5000.0), 0.8)
    assert lib.shape == (20,) and np.all(np.diff(lib) > 0)
    assert np.mean(np.log(lib)) == pytest.approx(math.log(5000.0), abs=1e-12)
    edges = stats.norm.ppf(np.arange(21) / 20)
    for k in (0, 7, 19):                                             # the conditional mean of log lib in the class
        num = integrate.quad(lambda z: z * stats.norm.pdf(z), edges[k], edges[k + 1])[0]
        assert math.log(lib[k]) == pytest.approx(math.log(5000.0) + 0.8 * num / 0.05, abs=1e-10)
    per_point = ex.normal_library_classes(math.log(5000.0) + np.array([-0.2, 0.0, 0.3]), 0.5, 4)
    assert per_point.shape == (3, 4)
    np.testing.assert_allclose(per_point[2] / per_point[1], math.exp(0.3), rtol=1e-12)
    law = ex.LibraryLaw(per_point, 0.1)
    assert law.per_point and law.n_classes == 4 and law.rows(3).tolist() == [0, 1, 2]
    np.testing.assert_array_equal(law.class_lib(3), per_point)
    with pytest.raises(ValueError):
        law.rows(4)
    const = ex.LibraryLaw(lib)
    assert not const.per_point and const.rows(5).tolist() == [0] * 5 and const.class_lib(2).shape == (2, 20)
    for bad in ([5.0, 100.0], [100.0, np.nan], np.ones((2, 2, 2)) * 100.0, []):
        with pytest.raises(ValueError):
            ex.LibraryLaw(bad)
    with pytest.raises(ValueError):
        ex.LibraryLaw(lib, zero_prob=1.0)


# ----------------------------------------------------------------------------
# layer 3: curves of a gene, the population R2
# ----------------------------------------------------------------------------


def brute_point(eta, lib, sd, zero_prob=0.0):
    """E[x], E[x^2] and P(Y > 0) at one time point: far-tail sums over the classes and the eight nodes."""
    z, w = np.polynomial.hermite_e.hermegauss(8)
    w = w / w.sum()
    nodes = [(0.0, 1.0)] if sd == 0 else list(zip(z, w))
    m = m2 = det = 0.0
    for zj, wj in nodes:
        for L in lib:
            mu = L * math.exp(eta + sd * zj)
            a, b = far_tail_moments(mu, L)
            m += wj * a / len(lib)
            m2 += wj * b / len(lib)
            det += wj * (1 - (5 / (5 + mu)) ** 5) / len(lib)
    keep = 1 - zero_prob
    return keep * m, keep * m2, keep * det


@pytest.mark.parametrize("sd", [0.0, 0.3, 0.15])
def test_curves_against_brute_force(sd):
    rng = np.random.default_rng(31)
    lib = np.exp(rng.normal(math.log(5000.0), 0.8, (6, 5)))
    eta = rng.uniform(-13.0, -4.0, (6, 2))
    for law in (ex.LibraryLaw(lib), ex.LibraryLaw(lib[0]), ex.LibraryLaw(lib, 0.1)):
        m, m2 = ex.moments_curve(eta, law, sd)
        det = ex.detection_curve(eta, law, sd)
        assert m.shape == m2.shape == det.shape == (6, 2)
        np.testing.assert_array_equal(ex.truth_curve(eta, law, sd), m)
        for t in range(6):
            for g in range(2):
                want = brute_point(eta[t, g], law.class_lib(6)[t], sd, law.zero_prob)
                assert m[t, g] == pytest.approx(want[0], abs=2e-9)
                assert m2[t, g] == pytest.approx(want[1], abs=2e-8)
                assert det[t, g] == pytest.approx(want[2], abs=1e-13)
    # one gene without a gene axis, and one sd per gene
    law = ex.LibraryLaw(lib)
    one = ex.moments_curve(eta[:, 1], law, sd)
    np.testing.assert_array_equal(one[0], ex.moments_curve(eta, law, sd)[0][:, 1])
    mixed = ex.moments_curve(eta, law, np.array([0.0, sd]))[0]
    np.testing.assert_array_equal(mixed[:, 0], ex.moments_curve(eta, law, 0.0)[0][:, 0])
    np.testing.assert_array_equal(mixed[:, 1], ex.moments_curve(eta, law, sd)[0][:, 1])


def test_curves_at_extreme_rates():
    """Rates beyond the row tables: far below (proportional to the rate) and far above (x shifts)."""
    law = core_law(4)
    lib = law.lib[0]
    for eta in (-37.0, -31.0, 23.5, 30.0):
        m, m2 = ex.moments_curve(np.array([eta]), law)
        want = np.mean(ex.integral_moments(lib * math.exp(eta), lib), axis=1)
        assert float(m[0]) == pytest.approx(want[0], rel=1e-9, abs=1e-9)
        assert float(m2[0]) == pytest.approx(want[1], rel=1e-9, abs=1e-8)
    with pytest.raises(ValueError):
        ex.moments_curve(np.array([np.inf]), law)
    with pytest.raises(ValueError):
        ex.moments_curve(np.zeros(3), law, sd=-0.1)


def brute_r2(eta, lib, weight, sd):
    """Population R2 by the law of total variance, from far-tail sums."""
    pts = [brute_point(e, L, sd) for e, L in zip(eta, lib)]
    m = np.array([p[0] for p in pts])
    m2 = np.array([p[1] for p in pts])
    mean = weight @ m
    return (weight @ (m - mean) ** 2) / (weight @ m2 - mean ** 2)


@pytest.mark.parametrize("sd", [0.0, 0.3])
def test_population_r2_against_brute_force(sd):
    rng = np.random.default_rng(37)
    lib = np.exp(rng.normal(math.log(4000.0), 0.6, (9, 3)))
    law = ex.LibraryLaw(lib)
    t = (np.arange(9) + 0.5) / 9
    shape = sh.Shapes([sh.SIGMOID_UP, sh.PULSE], [0.4, 0.6], [0.08, 0.1])
    eta = sh.Genes([-9.0, -8.0], [3.0, 1.5], shape).eta(t)
    w = np.full(9, 1 / 9)
    got = ex.population_r2(eta, law, sd)
    for g in range(2):
        assert got[g] == pytest.approx(brute_r2(eta[:, g], lib, w, sd), abs=1e-8)
    w = rng.dirichlet(np.ones(9))
    assert ex.population_r2(eta[:, 0], law, sd, weight=w) == pytest.approx(brute_r2(eta[:, 0], lib, w, sd), abs=1e-8)
    # a flat gene has R2 0 under a library law that does not depend on time
    assert ex.population_r2(np.full(9, -8.0), ex.LibraryLaw(lib[0]), sd) == pytest.approx(0.0, abs=1e-12)
    assert ex.r2_from_moments(np.zeros(4), np.zeros(4)) == 0.0
    np.testing.assert_array_equal(ex.r2_from_moments(np.zeros((4, 2)), np.zeros((4, 2))), [0.0, 0.0])


def test_population_r2_monte_carlo():
    """The R2 of the smoothed x on u* in a large sample approaches the population value."""
    rng = np.random.default_rng(41)
    law = core_law()
    gene = sh.Genes([-9.2], [2.2], sh.Shapes([sh.SIGMOID_UP], [0.35], [0.08]))
    want = float(ex.population_r2(gene.eta(beta_tau()), law)[0])
    n = 1_000_000
    b = rng.integers(0, 400, n)
    u = (b + 0.5) / 400
    lib = law.lib[0][rng.integers(0, 20, n)]
    x = np.log1p(1e4 * nb_counts(rng, lib * np.exp(gene.eta(beta_tau(u))[:, 0])) / lib)
    bin_mean = np.bincount(b, x, 400) / np.bincount(b, minlength=400)
    got = np.var(bin_mean[b]) / np.var(x)
    assert got == pytest.approx(want, abs=0.004)


# ----------------------------------------------------------------------------
# calibration
# ----------------------------------------------------------------------------


def test_calibration_reaches_both_targets_on_a_grid():
    law = core_law()
    tau = beta_tau()
    shape = sh.Shapes([sh.SIGMOID_UP, sh.SIGMOID_DOWN, sh.PULSE, sh.SIGMOID_UP, sh.PULSE],
                      [0.3, 0.25, 0.3, 0.1, 0.15], [0.1, 0.08, 0.12, 0.05, 0.1])
    ps, rs = np.meshgrid([0.05, 0.3, 0.6, 0.95], [0.01, 0.03, 0.1, 0.25])
    n_cases = ps.size
    big = sh.Shapes(np.repeat(shape.kind, n_cases), np.repeat(shape.centre, n_cases), np.repeat(shape.scale, n_cases))
    p, r = np.tile(ps.ravel(), 5), np.tile(rs.ravel(), 5)
    for sd in (0.0, 0.3):
        cal = ex.calibrate_genes(big, p, r, law, tau, sd=sd)
        assert cal.a.shape == (80,) and not cal.flat.any() and not cal.detection_at_bound.any()
        assert cal.detection_error.max() < 1e-9                     # far inside the tolerance 0.002
        free = ~cal.at_bound
        assert free.sum() >= 60
        assert cal.r2_error[free].max() < 1e-5
        assert np.all(cal.within()) and np.all(cal.within(1e-5))
        assert np.all((cal.amp[free] > 0) & (cal.amp[free] < 10))
        # at a bound: b = 10 and the R2 there is below the target
        assert np.all(cal.amp[cal.at_bound] == 10.0) and np.all(cal.r2[cal.at_bound] < r[cal.at_bound])
        # the achieved values are those of the curve functions at the returned parameters
        eta = sh.Genes(cal.a, cal.amp, big).eta(tau)
        np.testing.assert_allclose(cal.detection, ex.detection(eta, law, sd), rtol=1e-10)
        np.testing.assert_allclose(cal.r2, ex.population_r2(eta, law, sd), rtol=1e-10)
        np.testing.assert_allclose(cal.detection, p, atol=1e-9)
        np.testing.assert_allclose(cal.r2[free], r[free], atol=1e-5)


def test_calibration_at_a_bound_and_flat_genes():
    law = core_law()
    tau = beta_tau()
    shape = sh.Shapes([sh.PULSE, sh.SIGMOID_UP, sh.FLAT, sh.SIGMOID_UP], [0.5, 0.3, np.nan, 0.3],
                      [0.03, 0.1, np.nan, 0.1])
    cal = ex.calibrate_genes(shape, [0.02, 0.3, 0.4, 0.3], [0.9, 0.2, 0.3, 0.004], law, tau)
    assert cal.at_bound.tolist() == [True, False, False, False]
    assert cal.amp[0] == 10.0 and cal.r2[0] < 0.9 and cal.r2_error[0] == pytest.approx(0.9 - cal.r2[0])
    assert cal.flat.tolist() == [False, False, True, True]          # a flat shape, and a target R2 below 0.01
    assert cal.amp[2] == cal.amp[3] == 0.0 and cal.r2[2] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(cal.detection, [0.02, 0.3, 0.4, 0.3], atol=1e-9)
    assert cal.within().all() and cal.within().shape == (4,)
    assert not ex.Calibration(**{**cal.__dict__, "at_bound": np.zeros(4, bool)}).within()[0]
    # a flat gene: the closed-form detection of a constant rate
    want = np.mean(1 - (5 / (5 + law.lib[0] * math.exp(cal.a[2]))) ** 5)
    assert want == pytest.approx(0.4, abs=1e-9)
    # a detection target that no rate reaches
    lost = ex.calibrate(np.zeros(402), 1.0, 0.0, law, flat=True)
    assert lost.detection_at_bound[0] and lost.a[0] == pytest.approx(ex.A_MAX, abs=1e-6)
    assert not cal.detection_at_bound.any()
    with pytest.raises(ValueError):
        ex.calibrate(np.full(402, 1.5), 0.3, 0.1, law)


def slow_calibration(drive, p, r, lib, weight, link):
    """The joint bisection written out with scipy root finding for a and far-tail sums for the R2."""
    def eta_of(a, amp):
        return a + (amp * drive if link == "affine" else np.log(amp + (1 - amp) * drive))

    def solve_a(amp):
        f = lambda a: weight @ np.mean(1 - (5 / (5 + lib[None, :] * np.exp(eta_of(a, amp))[:, None])) ** 5, 1) - p
        return optimize.brentq(f, -40, 10, xtol=1e-13)

    def r2(a, amp):
        return brute_r2(eta_of(a, amp), [lib] * drive.size, weight, 0.0)

    lo, hi = (0.0, 10.0) if link == "affine" else (0.05, 1.0)
    edge = hi if link == "affine" else lo
    if r2(solve_a(edge), edge) < r:
        return solve_a(edge), edge, True
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        below = r2(solve_a(mid), mid) < r
        if below == (link == "affine"):
            lo = mid
        else:
            hi = mid
    amp = 0.5 * (lo + hi)
    return solve_a(amp), amp, False


@pytest.mark.parametrize("link,p,r", [("affine", 0.3, 0.12), ("affine", 0.7, 0.05), ("floor", 0.3, 0.1),
                                      ("affine", 0.05, 0.8), ("floor", 0.2, 0.9)])
def test_calibration_against_a_slow_implementation(link, p, r):
    lib = np.array([1500.0, 4000.0, 12000.0])
    law = ex.LibraryLaw(lib)
    t = (np.arange(12) + 0.5) / 12
    drive = sh.Shapes([sh.SIGMOID_UP], [0.45], [0.1]).phi(t)[:, 0]
    w = np.full(12, 1 / 12)
    a, amp, bound = slow_calibration(drive, p, r, lib, w, link)
    cal = ex.calibrate(drive, p, r, law, link=link)
    assert bool(cal.at_bound[0]) is bound
    assert cal.amp[0] == pytest.approx(amp, abs=2e-6 if not bound else 0)
    assert cal.a[0] == pytest.approx(a, abs=2e-5)
    if bound:
        assert amp == (10.0 if link == "affine" else 0.05)


def test_calibration_of_focal_targets():
    law = core_law()
    tau = beta_tau()
    rng = np.random.default_rng(43)
    n = 6
    tfs = sh.Shapes.concat([sh.draw_tf_shapes(rng, 3, "sigmoid"), sh.draw_tf_shapes(rng, 3, "pulse")])
    ctf = ex.calibrate_genes(tfs, 0.30, 0.08, law, tau, sd=sh.SIGMA_EPS)
    assert ctf.within(1e-5).all() and not ctf.at_bound.any()
    tf = sh.Genes(ctf.a, ctf.amp, tfs)
    own = sh.draw_ordering_shapes(rng, n)
    for name in sh.MECHANISM_NAMES:
        m = sh.MECHANISMS[name]
        if name == "M_flat":
            flat_tf = sh.Genes(ctf.a, np.zeros(n), sh.Shapes.flat(n))
            cal = ex.calibrate_targets(name, flat_tf, 0.30, 0.05, law, tau)
            assert cal.flat.all() and np.all(cal.amp == 0) and cal.detection_error.max() < 1e-9
            continue
        cal = ex.calibrate_targets(name, tf, 0.30, 0.05, law, tau, own if name == "M_unrel" else None)
        _, eta_y = sh.focal_eta(name, tf, tau, cal.a, cal.amp, own if name == "M_unrel" else None)
        sd = float(sh.fluctuation_sd(m.coef_y))
        np.testing.assert_allclose(cal.detection, ex.detection(eta_y, law, sd), rtol=1e-12)
        np.testing.assert_allclose(cal.r2, ex.population_r2(eta_y, law, sd), rtol=1e-12)
        if name == "M_ident":                                        # copies the TF and has the TF's marginal law
            np.testing.assert_array_equal(cal.a, tf.a)
            np.testing.assert_array_equal(cal.amp, tf.b)
            np.testing.assert_allclose(cal.detection, ctf.detection, rtol=1e-12)
            np.testing.assert_allclose(cal.r2, ctf.r2, rtol=1e-12)
            continue
        free = ~cal.at_bound
        assert cal.detection_error.max() < 1e-9 and cal.r2_error[free].max() < 1e-5, name
        if m.calibrated == "c":
            assert np.all((cal.amp >= 0.05) & (cal.amp < 1.0)) and free.all()
        else:
            assert np.all((cal.amp > 0) & (cal.amp <= 10.0))
    # the floor at its bound: c = 0.05 when the target R2 is not reached
    cal = ex.calibrate_targets("M_hill08", tf, 0.30, 0.9, law, tau)
    assert cal.at_bound.all() and np.all(cal.amp == 0.05) and np.all(cal.r2 < 0.9)
    # focal detection 0.10 (the one-factor design that re-solves the focal parameters)
    cal = ex.calibrate_targets("M_aff", tf, 0.10, 0.05, law, tau)
    assert cal.detection_error.max() < 1e-9


def test_ident_target_has_the_tf_curve():
    """M_ident: (X, Y) is exchangeable given (tau, lib), so the two genes have one expectation curve."""
    law = core_law()
    tau = beta_tau()
    tf = sh.Genes([-9.1, -8.4], [2.0, 4.5], sh.Shapes([sh.SIGMOID_UP, sh.PULSE], [0.4, 0.5], [0.07, 0.06]))
    m = sh.MECHANISMS["M_ident"]
    eta_x, eta_y = sh.focal_eta(m, tf, tau)
    mx, mx2 = ex.moments_curve(eta_x, law, sh.fluctuation_sd(m.coef_x))
    my, my2 = ex.moments_curve(eta_y, law, sh.fluctuation_sd(m.coef_y))
    np.testing.assert_allclose(my, mx, rtol=1e-13, atol=0)
    np.testing.assert_allclose(my2, mx2, rtol=1e-13, atol=0)
    np.testing.assert_allclose(ex.detection_curve(eta_y, law, sh.fluctuation_sd(m.coef_y)),
                               ex.detection_curve(eta_x, law, sh.fluctuation_sd(m.coef_x)), rtol=1e-13)
    # and the cross-moment is symmetric in the two genes
    c = ex.cross_moment(eta_x[:5, 0], eta_y[:5, 0], law, m.coef_x, m.coef_y)
    np.testing.assert_allclose(ex.cross_moment(eta_y[:5, 0], eta_x[:5, 0], law, m.coef_y, m.coef_x), c, rtol=1e-12)


def test_threads_and_time_dependent_law():
    rng = np.random.default_rng(47)
    shape = sh.draw_ordering_shapes(rng, 12)
    p, r = rng.uniform(0.05, 0.9, 12), rng.uniform(0.02, 0.2, 12)
    tau = beta_tau()
    # depth correlated with u*: log lib = log L + beta (u* - 1/2) + N(0, sigma^2)
    law = ex.LibraryLaw(ex.normal_library_classes(math.log(5000.0) + 1.0 * (ex.U_STAR - 0.5), 0.75))
    one = ex.calibrate_genes(shape, p, r, law, tau)
    two = ex.calibrate_genes(shape, p, r, law, tau, threads=3)
    for field in ("a", "amp", "detection", "r2", "at_bound"):
        np.testing.assert_array_equal(getattr(one, field), getattr(two, field))
    assert one.detection_error.max() < 1e-9 and one.r2_error[~one.at_bound].max() < 1e-5
    # the same genes under the law without the trend achieve something else: truths are per law
    eta = sh.Genes(one.a, one.amp, shape).eta(tau)
    other = ex.population_r2(eta, core_law())
    assert np.abs(other - one.r2).max() > 1e-3
    # a flat gene under a library law that depends on u* has a truth curve that follows the library: with a
    # deeper library the same rate gives fewer zeros, and E[log1p(1e4 Y / lib)] rises
    m = ex.truth_curve(np.full(402, -8.0), law)
    assert m[-1] - m[0] > 0.05 and np.all(np.diff(m) > 0) and ex.population_r2(np.full(402, -8.0), law) > 1e-4


# ----------------------------------------------------------------------------
# pairs
# ----------------------------------------------------------------------------


def brute_cross(eta_x, eta_y, lib, cx, cy):
    """E[x_X x_Y] at one time point and library value: far-tail sums at the product nodes of (eps, eps')."""
    z, w = np.polynomial.hermite_e.hermegauss(8)
    w = w / w.sum()
    total = 0.0
    for z1, w1 in zip(z, w):
        for z2, w2 in zip(z, w):
            fx = far_tail_moments(lib * math.exp(eta_x + SIGMA * (cx[0] * z1 + cx[1] * z2)), lib)[0]
            fy = far_tail_moments(lib * math.exp(eta_y + SIGMA * (cy[0] * z1 + cy[1] * z2)), lib)[0]
            total += w1 * w2 * fx * fy
    return total


@pytest.mark.parametrize("name", ["M_aff", "M_ident", "M_del005", "M_unrel"])
def test_cross_moment_against_brute_force_and_monte_carlo(name):
    m = sh.MECHANISMS[name]
    lib = np.array([[1200.0, 6000.0], [3000.0, 15000.0]])
    law = ex.LibraryLaw(lib)
    eta_x, eta_y = np.array([-8.2, -7.0]), np.array([-7.6, -8.8])
    c = ex.cross_moment(eta_x, eta_y, law, m.coef_x, m.coef_y)
    assert c.shape == (2, 2)
    for t in range(2):
        for k in range(2):
            assert c[t, k] == pytest.approx(brute_cross(eta_x[t], eta_y[t], lib[t, k], m.coef_x, m.coef_y), abs=5e-9)
    mx, _ = ex.class_moments(eta_x, law, float(sh.fluctuation_sd(m.coef_x)))
    my, _ = ex.class_moments(eta_y, law, float(sh.fluctuation_sd(m.coef_y)))
    if name == "M_unrel":                                            # no shared fluctuation: the product of the means
        np.testing.assert_allclose(c, mx * my, rtol=1e-13)
    else:
        assert np.all(c > mx * my)                                   # a positive within-cell covariance
    rng = np.random.default_rng(53)
    n = 1_500_000
    e1, e2 = SIGMA * rng.standard_normal(n), SIGMA * rng.standard_normal(n)
    L = lib[1, 0]
    x = np.log1p(1e4 * nb_counts(rng, L * np.exp(eta_x[1] + m.coef_x[0] * e1 + m.coef_x[1] * e2)) / L)
    y = np.log1p(1e4 * nb_counts(rng, L * np.exp(eta_y[1] + m.coef_y[0] * e1 + m.coef_y[1] * e2)) / L)
    assert abs((x * y).mean() - c[1, 0]) < 5 * (x * y).std() / math.sqrt(n)
    assert abs(x.mean() - mx[1, 0]) < 5 * x.std() / math.sqrt(n)
    assert abs(y.mean() - my[1, 0]) < 5 * y.std() / math.sqrt(n)


def test_class_moments_and_independent_normals():
    lib = np.array([[1200.0, 6000.0, 20000.0]])
    law = ex.LibraryLaw(lib[0])
    eta = np.array([-8.0, -6.0])
    for sd in (0.0, 0.3):
        m, m2 = ex.class_moments(eta, law, sd)
        assert m.shape == (2, 3)
        for t in range(2):
            for k in range(3):
                want = brute_point(eta[t], [lib[0, k]], sd)
                assert m[t, k] == pytest.approx(want[0], abs=2e-9) and m2[t, k] == pytest.approx(want[1], abs=2e-8)
        np.testing.assert_allclose(m.mean(axis=1), ex.moments_curve(eta, law, sd)[0], atol=1e-9)
    # X on eps, Y on eps' only (a responder of another TF): independent given (t, lib)
    c = ex.cross_moment(eta, eta[::-1].copy(), law, (1.0, 0.0), (0.0, 0.7))
    mx, _ = ex.class_moments(eta, law, 0.3)
    my, _ = ex.class_moments(eta[::-1].copy(), law, 0.3 * 0.7)
    np.testing.assert_allclose(c, mx * my, rtol=1e-13)
    with pytest.raises(ValueError):
        ex.cross_moment(eta, eta[:1], law, (1.0, 0.0), (0.5, 0.0))
    with pytest.raises(ValueError):
        ex.class_moments(np.zeros((2, 2)), law)


def partial_correlation_from_sample(x, y, log_lib):
    """Pearson correlation of the residuals of x and of y after a regression on log lib with an intercept."""
    design = np.column_stack([np.ones_like(log_lib), log_lib])
    rx = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    ry = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


@pytest.mark.parametrize("name", ["M_aff", "M_ident", "M_unrel"])
def test_r_res_against_monte_carlo(name):
    m = sh.MECHANISMS[name]
    law = core_law()
    tau = beta_tau()
    tf = sh.Genes([-8.6], [2.5], sh.Shapes([sh.SIGMOID_UP], [0.4], [0.08]))
    own = sh.Shapes([sh.PULSE], [0.3], [0.1])
    eta_x, eta_y = sh.focal_eta(m, tf, tau, [-8.9], [1.8], own if name == "M_unrel" else None)
    eta_x, eta_y = eta_x[:, 0], eta_y[:, 0]
    # stand-ins for the smoothed truth curves: the exact curves, slightly distorted (r_res takes them as given)
    hx = ex.truth_curve(eta_x, law, float(sh.fluctuation_sd(m.coef_x))) + 0.02 * np.sin(6 * ex.U_STAR)
    hy = ex.truth_curve(eta_y, law, float(sh.fluctuation_sd(m.coef_y))) - 0.03 * ex.U_STAR
    got = ex.r_res(eta_x, eta_y, law, m.coef_x, m.coef_y, hx, hy)
    rng = np.random.default_rng(59)
    n = 1_200_000
    b = rng.integers(0, 400, n) + 1                                  # index into the standard points
    lib = law.lib[0][rng.integers(0, 20, n)]
    e1, e2 = SIGMA * rng.standard_normal(n), SIGMA * rng.standard_normal(n)
    x = np.log1p(1e4 * nb_counts(rng, lib * np.exp(eta_x[b] + m.coef_x[0] * e1 + m.coef_x[1] * e2)) / lib)
    y = np.log1p(1e4 * nb_counts(rng, lib * np.exp(eta_y[b] + m.coef_y[0] * e1 + m.coef_y[1] * e2)) / lib)
    want = partial_correlation_from_sample(x - hx[b], y - hy[b], np.log(lib))
    assert got == pytest.approx(want, abs=5 / math.sqrt(n))
    if name == "M_unrel":
        assert abs(got) < 0.02                                       # only what the shared library leaves
    else:
        assert got > 0.01


def test_r_res_special_cases():
    tau = beta_tau()
    tf = sh.Genes([-8.6], [2.5], sh.Shapes([sh.SIGMOID_UP], [0.4], [0.08]))
    m = sh.MECHANISMS["M_aff"]
    eta_x, eta_y = (e[:, 0] for e in sh.focal_eta(m, tf, tau, [-8.9], [1.8]))
    # one library value: nothing to adjust for; with exact curves the residual correlation is the mean
    # within-cell covariance over the root of the two mean within-cell variances
    law = ex.LibraryLaw(np.array([5000.0]))
    hx, hx2 = ex.moments_curve(eta_x, law, 0.3)
    hy, hy2 = ex.moments_curve(eta_y, law, 0.15)
    c = ex.cross_moment(eta_x, eta_y, law, m.coef_x, m.coef_y)[:, 0]
    w = ex.U_WEIGHT
    want = (w @ (c - hx * hy)) / math.sqrt((w @ (hx2 - hx ** 2)) * (w @ (hy2 - hy ** 2)))
    assert ex.r_res(eta_x, eta_y, law, m.coef_x, m.coef_y, hx, hy) == pytest.approx(want, rel=1e-12)
    # no coupling and one library value: exactly no residual correlation
    u = sh.MECHANISMS["M_unrel"]
    hy0 = ex.truth_curve(eta_y, law)
    assert ex.r_res(eta_x, eta_y, law, u.coef_x, u.coef_y, hx, hy0) == pytest.approx(0.0, abs=1e-12)
    # weights: only the weighted points count
    w2 = np.zeros(402)
    w2[100:140] = 1.0
    part = ex.r_res(eta_x[100:140], eta_y[100:140], law, m.coef_x, m.coef_y, hx[100:140], hy[100:140])
    assert ex.r_res(eta_x, eta_y, law, m.coef_x, m.coef_y, hx, hy, weight=w2) == pytest.approx(part, rel=1e-12)
    # on the standard points the smoothed curves may be given at the 400 bin centres only
    full = ex.r_res(eta_x, eta_y, law, m.coef_x, m.coef_y, hx, hy)
    assert ex.r_res(eta_x, eta_y, law, m.coef_x, m.coef_y, hx[1:-1], hy[1:-1]) == full
    assert ex.r_res(eta_x, eta_y, law, m.coef_x, m.coef_y, hx + 5.0 * (ex.U_WEIGHT == 0), hy) == full
    # a gene that is never expressed has no residual variance
    assert math.isnan(ex.r_res(np.full(402, -800.0), eta_y, law, m.coef_x, m.coef_y, np.zeros(402), hy))
    with pytest.raises(ValueError):
        ex.r_res(eta_x, eta_y, law, m.coef_x, m.coef_y, hx[:5], hy)


# ----------------------------------------------------------------------------
# zero inflation
# ----------------------------------------------------------------------------


def test_zero_inflation():
    plain, inflated = core_law(5), core_law(5, zero_prob=ex.ZERO_INFLATION)
    assert ex.ZERO_INFLATION == 0.1
    eta = np.linspace(-11, -5, 7)
    m, m2 = ex.moments_curve(eta, plain, 0.3)
    z, z2 = ex.moments_curve(eta, inflated, 0.3)
    np.testing.assert_allclose(z, 0.9 * m, rtol=1e-14)
    np.testing.assert_allclose(z2, 0.9 * m2, rtol=1e-14)
    np.testing.assert_allclose(ex.detection_curve(eta, inflated, 0.3), 0.9 * ex.detection_curve(eta, plain, 0.3),
                               rtol=1e-14)
    a = sh.MECHANISMS["M_aff"]
    c = ex.cross_moment(eta, eta + 0.5, plain, a.coef_x, a.coef_y)
    np.testing.assert_allclose(ex.cross_moment(eta, eta + 0.5, inflated, a.coef_x, a.coef_y), 0.81 * c, rtol=1e-14)
    cm, cm2 = ex.class_moments(eta, plain, 0.3)
    zm, zm2 = ex.class_moments(eta, inflated, 0.3)
    np.testing.assert_allclose(zm, 0.9 * cm, rtol=1e-14)
    np.testing.assert_allclose(zm2, 0.9 * cm2, rtol=1e-14)
    # Monte Carlo of the inflated law: extra zeros drawn independently for the two genes
    rng = np.random.default_rng(61)
    n = 1_000_000
    L = plain.lib[0][2]
    e = SIGMA * rng.standard_normal(n)
    yx = nb_counts(rng, L * np.exp(-7.0 + e)) * (rng.random(n) >= 0.1)
    yy = nb_counts(rng, L * np.exp(-6.5 + 0.5 * e)) * (rng.random(n) >= 0.1)
    x, y = np.log1p(1e4 * yx / L), np.log1p(1e4 * yy / L)
    one = ex.LibraryLaw(np.array([L]), 0.1)
    assert abs(x.mean() - float(ex.moments_curve(np.array([-7.0]), one, 0.3)[0][0])) < 5 * x.std() / math.sqrt(n)
    got = float(ex.cross_moment(np.array([-7.0]), np.array([-6.5]), one, a.coef_x, a.coef_y)[0, 0])
    assert abs((x * y).mean() - got) < 5 * (x * y).std() / math.sqrt(n)
    assert abs((yx > 0).mean() - float(ex.detection_curve(np.array([-7.0]), one, 0.3)[0])) < 5 * 0.5 / math.sqrt(n)
    # the R2 under extra zeros is lower than without them, and the calibration reaches its targets under them
    tau = beta_tau()
    gene = sh.Genes([-8.5], [3.0], sh.Shapes([sh.SIGMOID_UP], [0.3], [0.1]))
    law20, law20z = core_law(), core_law(zero_prob=0.1)
    assert ex.population_r2(gene.eta(tau), law20z)[0] < ex.population_r2(gene.eta(tau), law20)[0]
    cal = ex.calibrate_genes(gene.shape, 0.3, 0.1, law20z, tau)
    assert cal.detection_error[0] < 1e-9 and cal.r2_error[0] < 1e-5 and not cal.at_bound[0]
    eta = sh.Genes(cal.a, cal.amp, gene.shape).eta(tau[1:-1:8])[:, 0]
    brute = [brute_point(e, law20z.lib[0], 0.0, 0.1) for e in eta]
    assert np.mean([b[2] for b in brute]) == pytest.approx(0.3, abs=0.01)
    # a detection above 1 - zero_prob cannot be reached
    assert ex.calibrate(np.zeros(402), 0.95, 0.0, law20z, flat=True).detection_at_bound[0]
