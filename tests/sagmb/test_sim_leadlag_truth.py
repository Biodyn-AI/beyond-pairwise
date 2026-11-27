"""Tests of ``sagmb.sim.leadlag.truth`` (key ``sim.leadlag_truth``).

* a truth curve against a brute-force expectation written here (the pmf summed far into its tail, 40 Gauss-Hermite
  nodes, the library classes) and against a large Monte Carlo draw;
* the primary truth against a local-linear fit solved here by weighted least squares, the secondary truth against
  ``numpy.interp``;
* the truths of each mechanism family against direct calls of ``sagmb.leadlag.theta`` and ``curves`` on curves
  built here from the formulas of ``sim.leadlag_mechanisms``;
* P3 (M_aff: near 0, not exactly), M_ident (exactly 0 for both statistics), the sign of the delay and kinetic
  truths and the peak lag of a delay, P5 (the rule, and a Hill link whose image is strictly increasing), the tie
  tolerance, the M_flat convention;
* the two-group truth against a direct average on a tiny dataset, the cell expectations against the direct sum,
  and linearity: the curve of the expectations equals the mean of the curves over many count draws;
* pool truths against single-pair truths, the look-up of a replicate's pairs, the bandwidth runs.

The laws, the parameter sets and the datasets are made up here; nothing is a result of the study.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_leadlag_truth.py``
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import special, stats
from scipy.stats import rankdata

from sagmb.leadlag import curves as cv
from sagmb.leadlag import theta as th
from sagmb.sim.leadlag import design as de
from sagmb.sim.leadlag import expect as ex
from sagmb.sim.leadlag import shapes as sh
from sagmb.sim.leadlag import truth as tr

LAMS = (0.05, 0.10, 0.20)
TAU = stats.beta.ppf(ex.U_STAR, 0.6, 1.6)                 # tau = G^-1(u*) of a Beta(0.6, 1.6) time law
THETAS = ("a_p", "theta_p", "a_s", "theta_s")


# ----------------------------------------------------------------------------
# made-up laws and parameter sets
# ----------------------------------------------------------------------------


def free_law() -> tr.Law:
    """A library law that does not depend on u*: one row of 20 classes."""
    return tr.design_law(TAU, ex.normal_library_classes(math.log(5000.0), 0.8))


def trend_law(time=TAU) -> tr.Law:
    """A library law whose mean log library rises with u*: one row of classes per point."""
    beta, sigma = math.sqrt(12) * 0.8 * 0.365, 0.8 * math.sqrt(1 - 0.365 ** 2)
    return tr.design_law(time, ex.normal_library_classes(math.log(5000.0) + beta * (ex.U_STAR - 0.5), sigma))


FREE, TREND = free_law(), trend_law()
LAWS = {"free": FREE, "trend": TREND}


def tfs(kind: int) -> sh.Genes:
    return sh.Genes([-9.6, -9.2], [1.6, 2.2], sh.Shapes([kind, kind], [0.35, 0.5], [0.06, 0.09]))


def sets(mech: str, kind: int = sh.PULSE) -> tr.FocalSets:
    """Two pairs of a mechanism with hand-set parameters."""
    tf, m = tfs(kind), sh.mechanism(mech)
    if m.kind == "flat":
        return tr.FocalSets(mech, sh.Genes(tf.a, [0.0, 0.0], sh.Shapes.flat(2)), a_y=[-9.4, -9.0])
    if m.kind == "ident":
        return tr.FocalSets(mech, tf)
    amp = [0.15, 0.3] if m.link == "floor" else [1.2, 1.8]
    shape_y = sh.Shapes([sh.SIGMOID_DOWN, sh.PULSE], [0.6, 0.7], [0.1, 0.05]) if m.kind == "unrelated" else None
    return tr.FocalSets(mech, tf, [-9.4, -9.0], amp, shape_y)


def random_pools(n: int, seed: int = 11) -> dict:
    """Pools of n sets under the keys (profile, mechanism), with drawn shapes and made-up amplitudes."""
    g = np.random.default_rng(seed)
    pools = {}
    for profile in sh.PROFILES:
        tf = sh.Genes(g.uniform(-9.8, -9.0, n), g.uniform(1.0, 2.5, n), sh.draw_tf_shapes(g, n, profile))
        for name, m in sh.MECHANISMS.items():
            if m.kind == "flat":
                continue
            amp = g.uniform(0.1, 0.4, n) if m.link == "floor" else g.uniform(0.8, 2.0, n)
            shape_y = sh.draw_ordering_shapes(g, n) if m.kind == "unrelated" else None
            pools[(profile, name)] = tr.FocalSets(name, tf, g.uniform(-9.8, -9.0, n), amp, shape_y)
    flat = sh.Genes(g.uniform(-9.8, -9.0, n), np.zeros(n), sh.Shapes.flat(n))
    pools[("", "M_flat")] = tr.FocalSets("M_flat", flat, a_y=g.uniform(-9.8, -9.0, n))
    return pools


# ----------------------------------------------------------------------------
# slow references (no code shared with the module)
# ----------------------------------------------------------------------------


def far_tail_mean(mu: float, lib: float) -> float:
    """E[log1p(1e4 Y / lib)], Y ~ NB(mean mu, size 5), by the pmf summed far beyond its 1 - 1e-10 quantile."""
    y = np.arange(int(60 * mu + 400) + 1.0)
    log_pmf = (special.gammaln(y + 5) - special.gammaln(5.0) - special.gammaln(y + 1)
               + 5 * math.log(5 / (5 + mu)) + y * math.log(mu / (5 + mu)))
    return float(np.exp(log_pmf) @ np.log1p(1e4 * y / lib))


def nb_counts(rng, mean):
    """NB(size 5) counts of the given means as a gamma mixture of Poisson counts."""
    return rng.poisson(mean * rng.gamma(5.0, 1.0 / 5.0, size=np.shape(mean)))


def shape_by_hand(kind: int, c: float, w: float, t) -> np.ndarray:
    """A sigmoid or a pulse rescaled to [0, 1] over [0, 1]; the value at 0 for a negative time."""
    t = np.maximum(np.asarray(t, dtype=float), 0.0)
    if kind == sh.PULSE:
        def f(x):
            return np.exp(-0.5 * ((x - c) / w) ** 2)
        low = min(f(0.0), f(1.0))
        return (f(t) - low) / (1.0 - low)

    def f(x):
        return 1.0 / (1.0 + np.exp(-(x - c) / w))
    up = (f(t) - f(0.0)) / (f(1.0) - f(0.0))
    return up if kind == sh.SIGMOID_UP else 1.0 - up


def eta_by_hand(s: tr.FocalSets, j: int, time) -> tuple[np.ndarray, np.ndarray]:
    """Log-rates of pair j from the formulas of the key, written here (the kinetic integral through shapes)."""
    m, tf = s.mech, s.tf
    kind, c, w = int(tf.shape.kind[j]), float(tf.shape.centre[j]), float(tf.shape.scale[j])
    phi = shape_by_hand(kind, c, w, time)
    eta_x = tf.a[j] + tf.b[j] * phi
    if m.kind == "affine":
        return eta_x, s.a_y[j] + s.amp_y[j] * shape_by_hand(kind, c, w, time - m.lag)
    if m.kind == "hill":
        z = np.expm1(tf.b[j] * phi) / math.expm1(tf.b[j])
        return eta_x, s.a_y[j] + np.log(s.amp_y[j] + (1 - s.amp_y[j]) * z ** 4 / (m.K ** 4 + z ** 4))
    if m.kind == "unrelated":
        y = s.shape_y
        return eta_x, s.a_y[j] + s.amp_y[j] * shape_by_hand(int(y.kind[j]), float(y.centre[j]), float(y.scale[j]),
                                                           time)
    return tuple(e[:, j] for e in s.eta(time))


def local_linear(y: np.ndarray, t: float, h: float) -> float:
    """The local-linear Gaussian-kernel fit at t of the values y at the 400 bin centres, equal bin weights."""
    c = (np.arange(400) + 0.5) / 400
    w = np.sqrt(np.exp(-0.5 * ((c - t) / h) ** 2))
    design = np.stack([np.ones(400), c - t], axis=1)
    return float(np.linalg.lstsq(design * w[:, None], y * w, rcond=None)[0][0])


def assert_same(a: tr.PairTruth, b: tr.PairTruth, atol: float = 1e-10) -> None:
    for name, x in a.arrays().items():
        y = b.arrays()[name]
        if x.dtype.kind == "f":
            np.testing.assert_allclose(x, y, rtol=0, atol=atol, equal_nan=True, err_msg=name)
        else:
            np.testing.assert_array_equal(x, y, err_msg=name)


# ----------------------------------------------------------------------------
# the law and the truth curves of a gene
# ----------------------------------------------------------------------------


def test_design_law_reads_the_shape_of_the_classes():
    assert FREE.library_free and not TREND.library_free
    assert FREE.library.lib.shape == (1, 20) and TREND.library.lib.shape == (402, 20)
    assert tr.design_law(TAU, FREE.library.lib[0], library_free=False).library_free is False
    other = TREND.at(ex.U_STAR)
    assert other.library is TREND.library and np.array_equal(other.time, ex.U_STAR) and not other.library_free
    assert tr.design_law(TAU, ex.LibraryLaw(FREE.library.lib[0], 0.1)).library.zero_prob == 0.1
    assert tr.design_law(TAU, FREE.library.lib[0], 0.1).library.zero_prob == 0.1
    # one row per point with equal rows is a law that does not depend on u*
    assert tr.design_law(TAU, np.tile(FREE.library.lib[0], (402, 1))).library_free
    with pytest.raises(ValueError):
        tr.design_law(TAU[:-1], FREE.library.lib[0])
    with pytest.raises(ValueError):
        tr.design_law(TAU, TREND.library.lib[:400])


def test_truth_values_against_a_brute_force_expectation():
    """8 fluctuation nodes and the table of expect.py against 40 nodes and the far-tail sum: measured 3e-12."""
    s = sets("M_aff")
    m_x, m_y = tr.pair_values(s, TREND)
    eta_x, eta_y = s.eta(TREND.time)
    z, w = np.polynomial.hermite_e.hermegauss(40)
    w = w / math.sqrt(2 * math.pi)
    for t in (0, 1, 57, 200, 333, 401):
        libs = TREND.library.lib[t]
        for eta, sd, got in ((eta_x[t, 0], 0.3, m_x[t, 0]), (eta_y[t, 1], 0.15, m_y[t, 1])):
            brute = np.mean([sum(wj * far_tail_mean(lib * math.exp(eta + sd * zj), lib) for zj, wj in zip(z, w))
                             for lib in libs])
            assert got == pytest.approx(brute, abs=1e-8)


def test_truth_values_against_monte_carlo():
    rng = np.random.default_rng(2024)
    s = sets("M_del005")
    m_x, m_y = tr.pair_values(s, TREND)
    eta_x, eta_y = s.eta(TREND.time)
    n = 400_000
    for t in (90, 260):
        lib = TREND.library.lib[t][rng.integers(0, 20, n)]
        eps = rng.normal(0.0, 0.3, n)
        coef = s.mech.coef_y[0]
        for eta, c, got in ((eta_x[t, 1], 1.0, m_x[t, 1]), (eta_y[t, 1], coef, m_y[t, 1])):
            x = np.log1p(1e4 * nb_counts(rng, lib * np.exp(eta + c * eps)) / lib)
            assert abs(x.mean() - got) < 5 * x.std() / math.sqrt(n)


@pytest.mark.parametrize("h", [0.025, 0.05, 0.10])
def test_primary_truth_is_the_smoother_applied_by_hand(h):
    m = tr.gene_truth(tfs(sh.PULSE), FREE, sd=sh.SIGMA_EPS).m
    prim = tr.primary_curve(m, h)
    assert prim.shape == (2001, 2)
    for k in (0, 1, 137, 800, 1000, 1999, 2000):
        for g in range(2):
            assert prim[k, g] == pytest.approx(local_linear(m[1:-1, g], k / 2000, h), abs=1e-9)
    np.testing.assert_allclose(tr.smoothed_centres(m, h)[[0, 199, 399]],
                               [[local_linear(m[1:-1, g], c, h) for g in range(2)]
                                for c in ((0.5 / 400), (199.5 / 400), (399.5 / 400))], atol=1e-9)
    np.testing.assert_allclose(tr.primary_curve(m[:, 0], h), prim[:, 0], rtol=0, atol=1e-13)


def test_secondary_truth_is_the_interpolation_of_the_402_values():
    m = tr.gene_truth(tfs(sh.SIGMOID_UP), TREND, sd=sh.SIGMA_EPS).m
    sec = tr.secondary_curve(m)
    for g in range(2):
        np.testing.assert_allclose(sec[:, g], np.interp(np.arange(2001) / 2000, ex.U_STAR, m[:, g]), atol=1e-13)
    assert np.array_equal(sec[0], m[0]) and np.array_equal(sec[-1], m[-1])


def test_constant_truth_stays_exactly_constant():
    flat = sh.Genes([-9.3, -8.1], [0.0, 0.0], sh.Shapes.flat(2))
    gt = tr.gene_truth(flat, FREE)
    assert gt.constant.all()
    for curve in (gt.primary(0.05), gt.primary(0.025), gt.secondary()):
        assert np.all(curve == gt.m[0])
    f = gt.summaries()
    assert np.all(f["cls"] == cv.UNDEFINED) and np.isnan(f["q"]).all()
    # under a library law that follows u* the truth curve of a flat gene follows it too
    gt = tr.gene_truth(flat, TREND)
    assert not gt.constant.any() and np.all(np.diff(gt.m[1:-1], axis=0) > 0)
    assert np.all(gt.summaries()["cls"] == cv.MONOTONE)
    assert tr.constant(np.ones(402)).shape == () and tr.primary_curve(np.full(402, 0.3)).tolist() == [0.3] * 2001


def test_gene_truth_classes_and_half_rise():
    genes = sh.Genes([-9.0, -9.0, -9.0], [2.0, 2.0, 2.0],
                     sh.Shapes([sh.SIGMOID_UP, sh.SIGMOID_DOWN, sh.PULSE], [0.5, 0.5, 0.5], [0.05, 0.05, 0.05]))
    gt = tr.gene_truth(genes, FREE.at(ex.U_STAR))
    f, f2 = gt.summaries(0.05), gt.summaries(None)
    assert f["cls"].tolist() == [cv.MONOTONE, cv.MONOTONE, cv.LANDMARK] == f2["cls"].tolist()
    # a sigmoid centred at 0.5 on the u* scale reaches half of its net change near 0.5 (not at it: the curve is
    # on the scale of x, and the smoother widens it)
    assert np.all(np.abs(f["q"][:2] - 0.5) < 0.05) and np.all(np.abs(f2["q"][:2] - 0.5) < 0.05)
    assert gt.m.shape == (402, 3) and not gt.constant.any()


# ----------------------------------------------------------------------------
# truths of a pair against direct calls on curves built here
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("law_name", ["free", "trend"])
@pytest.mark.parametrize("mech", ["M_aff", "M_hill02", "M_hill08", "M_del005", "M_kin005", "M_unrel"])
def test_pair_truth_against_direct_calls(mech, law_name):
    law = LAWS[law_name]
    kind = sh.SIGMOID_UP if mech in ("M_hill02", "M_kin005") else sh.PULSE
    s = sets(mech, kind)
    hs = (0.025, 0.05)
    t = tr.pair_truth(s, law, bandwidths=hs, r_res=True)
    assert t.windows == LAMS and t.bandwidths == hs and len(t) == 2
    assert t.a_p.shape == (2, 3, 2) and t.a_p_sec.shape == (2, 3) and t.q_x.shape == (2, 2) and t.computed.all()
    m = s.mech
    sd_x, sd_y = 0.3, 0.3 * math.hypot(*m.coef_y)
    for j in range(2):
        eta_x, eta_y = eta_by_hand(s, j, law.time)
        vals = np.stack([ex.truth_curve(eta_x, law.library, sd_x), ex.truth_curve(eta_y, law.library, sd_y)], axis=1)
        np.testing.assert_allclose(np.stack([t.m_x[:, j], t.m_y[:, j]], axis=1), vals, atol=1e-11)
        sec = np.stack([np.interp(np.arange(2001) / 2000, ex.U_STAR, vals[:, g]) for g in range(2)], axis=1)
        for k, h in enumerate(hs):
            prim = cv.truth_smoothed(vals[1:-1], h)
            for w, lam in enumerate(LAMS):
                ref = th.pair_statistics(prim, [0], [1], lam, tie_tol=1e-9)
                for name in ("a_p", "rho0", "theta_p", "a_s", "theta_s"):
                    assert getattr(t, name)[j, w, k] == pytest.approx(float(getattr(ref, name)[0]), abs=1e-9), name
                assert t.s[j, w, k] == ref.s[0] and t.theta_p[j, w, k] == t.s[j, w, k] * t.a_p[j, w, k]
                assert t.peak_lag[j, w, k] == ref.peak_lag[0] and t.at_boundary[j, w, k] == ref.at_boundary[0]
                assert t.at("theta_p", lam, h)[j] == t.theta_p[j, w, k]
                assert t.at("theta_p_sec", lam)[j] == t.theta_p_sec[j, w]
            cls, r2 = cv.monotonicity_class(prim)
            q = cv.half_rise_position(prim)
            assert (t.cls_x[j, k], t.cls_y[j, k]) == tuple(cls)
            assert (t.iso_r2_x[j, k], t.iso_r2_y[j, k]) == pytest.approx(tuple(r2), abs=1e-10)
            assert (t.q_x[j, k], t.q_y[j, k]) == tuple(q) and t.delta_half[j, k] == pytest.approx(q[1] - q[0])
            assert t.at("delta_half", h=h)[j] == t.delta_half[j, k] and t.at("p5")[j] == t.p5[j]
            assert bool(t.both_monotone[j, k]) is bool(cls[0] == cv.MONOTONE and cls[1] == cv.MONOTONE)
            direct = ex.r_res(eta_x, eta_y, law.library, m.coef_x, m.coef_y,
                              cv.truth_smoothed(vals[1:-1, 0], h, at_centres=True),
                              cv.truth_smoothed(vals[1:-1, 1], h, at_centres=True))
            assert t.r_res[j, k] == pytest.approx(direct, abs=1e-10)
        p5 = law_name == "free" and mech in ("M_aff", "M_hill02", "M_hill08")
        assert bool(t.p5[j]) is p5 and not t.by_convention[j] and not t.rates_are_sizes[j]
        for w, lam in enumerate(LAMS):
            ref = th.pair_statistics(sec, [0], [1], lam, tie_tol=1e-9)
            assert t.a_p_sec[j, w] == pytest.approx(float(ref.a_p[0]), abs=1e-9)
            assert t.s_sec[j, w] == ref.s[0] and t.peak_lag_sec[j, w] == ref.peak_lag[0]
            assert t.theta_p_sec[j, w] == t.s_sec[j, w] * t.a_p_sec[j, w]
            if not p5:
                assert t.a_s_sec[j, w] == pytest.approx(float(ref.a_s[0]), abs=1e-9)
                assert t.theta_s_sec[j, w] == pytest.approx(float(ref.theta_s[0]), abs=1e-9)
        cls2 = cv.monotonicity_class(sec)[0]
        q2 = cv.half_rise_position(sec)
        assert (t.cls_x_sec[j], t.cls_y_sec[j]) == tuple(cls2)
        np.testing.assert_array_equal([t.q_x_sec[j], t.q_y_sec[j]], q2)       # NaN where m(1) = m(0) exactly
        np.testing.assert_allclose(t.delta_half_sec[j], q2[1] - q2[0], atol=1e-15, equal_nan=True)
    np.testing.assert_array_equal(t.smoothing_bias("theta_p"), t.theta_p - t.theta_p_sec[:, :, None])
    np.testing.assert_array_equal(t.smoothing_bias("delta_half"), t.delta_half - t.delta_half_sec[:, None])
    # the r_res sums do not depend on the number of threads, and may be left out
    assert_same(tr.pair_truth(s, law, bandwidths=hs, threads=2), t, atol=0.0)
    assert np.isnan(tr.pair_truth(s, law, r_res=False).r_res).all()


def test_p3_affine_link_is_near_zero_and_not_exactly_zero():
    """P3 needs m_Y = a + b m_X.  M_aff is affine on the scale of the log-rate; E[log1p(1e4 Y / lib)] is not an
    affine function of the log-rate, and the two genes differ in a, b and the sd of their fluctuation, so m*_Y is
    an increasing but not an affine function of m*_X.  With these sets |theta_P| is at most 0.011 at the widest
    window (0.006 at the middle one); a pair of delay 0.05 with the same TFs has a truth at least 4 times
    larger."""
    for kind in (sh.SIGMOID_UP, sh.PULSE):
        t = tr.pair_truth(sets("M_aff", kind), FREE, r_res=False)
        for a in (t.theta_p[:, :, 0], t.theta_p_sec):
            assert np.all(np.abs(a) < 0.02) and np.all(np.abs(a) > 1e-5)
        delayed = tr.pair_truth(sets("M_del005", kind), FREE, r_res=False)
        assert np.all(np.abs(delayed.theta_p) > 2 * np.abs(t.theta_p))
        # an exactly affine image of the TF's truth curve has theta_P = 0 (P3), whatever the sign of the slope
        prim = tr.primary_curve(t.m_x)
        both = np.concatenate([prim, 2.0 + 3.0 * prim, 1.0 - 0.5 * prim], axis=1)
        st = tr.curve_statistics(both, [0, 1, 0, 1], [2, 3, 4, 5])
        assert np.abs(st.theta_p).max() < 1e-12 and np.abs(st.theta_s).max() < 1e-12
        assert np.all(st.s[:2] == 1.0) and np.all(st.s[2:] == -1.0)


@pytest.mark.parametrize("law_name", ["free", "trend"])
def test_m_ident_is_exactly_zero_for_both_statistics(law_name):
    for kind in (sh.SIGMOID_UP, sh.PULSE):
        t = tr.pair_truth(sets("M_ident", kind), LAWS[law_name], bandwidths=(0.025, 0.05, 0.10))
        assert np.array_equal(t.m_x, t.m_y)
        for name in THETAS:
            assert np.all(getattr(t, name) == 0.0) and np.all(getattr(t, name + "_sec") == 0.0), name
        assert np.all(t.s == 1.0) and np.all(t.rho0 == 1.0) and np.all(t.peak_lag == 0.0)
        assert np.all(t.delta_half == 0.0) and np.all(t.cls_x == t.cls_y)
        assert t.p5.all() and not t.by_convention.any() and not t.is_flat.any()
        assert np.all(t.r_res > 0.01)               # the two genes share half of the cell fluctuation


def test_delays_and_kinetics_have_positive_truths_that_grow_with_the_delay():
    for kind in (sh.SIGMOID_UP, sh.PULSE):
        t = {m: tr.pair_truth(sets(m, kind), FREE, r_res=False)
             for m in ("M_del002", "M_del005", "M_del010", "M_kin002", "M_kin005")}
        for name, v in t.items():
            assert np.all(v.s == 1.0) and np.all(v.theta_p > 0) and np.all(v.theta_p_sec > 0), name
            # Delta_half is the target's later half-rise where both truth curves are monotone (a sigmoid TF)
            assert np.all(v.both_monotone == (kind == sh.SIGMOID_UP))
            assert np.all(v.delta_half[:, 0] > 0) or kind == sh.PULSE
        assert np.all(t["M_del002"].theta_p < t["M_del005"].theta_p)
        assert np.all(t["M_del005"].theta_p < t["M_del010"].theta_p)
        assert np.all(t["M_kin002"].theta_p < t["M_kin005"].theta_p)
    # a pulse TF with the focal time on the u* scale (the mimic designs): the peak lag is the delay when the
    # window holds it, and the boundary of the window otherwise
    law = TREND.at(ex.U_STAR)
    for mech, delta in (("M_del002", 0.02), ("M_del005", 0.05), ("M_del010", 0.10)):
        v = tr.pair_truth(sets(mech, sh.PULSE), law, r_res=False)
        for w, lam in enumerate(LAMS):
            assert np.all(v.peak_lag[:, w, 0] == min(delta, lam))
            assert np.all(v.at_boundary[:, w, 0] == (delta >= lam))
        assert np.all(v.theta_s > 0)


def test_p5_rule_and_a_hill_link():
    # where the library law does not depend on u*: set to 0 for the monotone links at delay 0, not for a delay
    for mech in ("M_aff", "M_hill02", "M_hill08"):
        t = tr.pair_truth(sets(mech), FREE, r_res=False)
        assert t.p5.all() and np.all(t.a_s_sec == 0.0) and np.all(t.theta_s_sec == 0.0)
        assert np.all(np.isfinite(t.theta_s)) and np.all(np.abs(t.theta_p_sec) > 0)       # the rest is evaluated
        assert not tr.pair_truth(sets(mech), TREND, r_res=False).p5.any()
    assert not tr.pair_truth(sets("M_del002"), FREE, r_res=False).p5.any()
    assert not tr.pair_truth(sets("M_unrel"), FREE, r_res=False).p5.any()
    # P5 on curves: a Hill link whose image is strictly increasing in floating point (a wide TF profile seen on a
    # part of [0, 1], so that neither curve has a flat tail) has an evaluated secondary theta_S of exactly 0,
    # the value that the rule sets, while its theta_P is not 0
    wide = tr.design_law(0.35 + 0.6 * ex.U_STAR, FREE.library)
    tf = sh.Genes([-9.4, -9.0], [1.5, 2.0], sh.Shapes([sh.SIGMOID_UP, sh.PULSE], [0.5, 0.55], [0.25, 0.3]))
    for mech in ("M_hill02", "M_hill08"):
        s = tr.FocalSets(mech, tf, [-9.3, -9.1], [0.2, 0.3])
        sec = tr.secondary_curve(np.concatenate(tr.pair_values(s, wide), axis=1))
        st = tr.curve_statistics(sec, [0, 1], [2, 3])
        assert np.all(st.a_s == 0.0) and np.all(st.theta_s == 0.0) and np.abs(st.theta_p).min() > 1e-4
        assert np.all(tr.pair_truth(s, wide, r_res=False).theta_s_sec == 0.0)
    # with the profiles of the key the Hill image is flat, to within the tie tolerance, where the TF's curve
    # still varies, so the evaluated value is not 0: the rule sets it
    s = sets("M_hill08", sh.PULSE)
    sec = tr.secondary_curve(np.concatenate(tr.pair_values(s, FREE), axis=1))
    assert np.abs(tr.curve_statistics(sec, [0, 1], [2, 3]).theta_s).max() > 0.01


def test_ranks_on_truth_curves_use_the_tie_tolerance():
    """Two ramps with flat ends, the second later.  Noise far below 1e-9 of the range is added to both: with the
    tolerance of the key the theta_S truth is that of the clean curves, where the flat ends are ties; a slow loop
    with ranks of rounded values gives the same number; without the tolerance the noise is ranked."""
    u = np.arange(2001) / 2000
    clean = np.stack([np.clip((u - 0.3) / 0.4, 0, 1), 2.0 * np.clip((u - 0.4) / 0.4, 0, 1)], axis=1)
    noisy = clean + np.random.default_rng(5).uniform(-1e-11, 1e-11, clean.shape)
    got, ref = tr.curve_statistics(noisy, [0], [1]), tr.curve_statistics(clean, [0], [1])
    np.testing.assert_array_equal(got.a_s, ref.a_s)
    np.testing.assert_array_equal(got.theta_s, ref.theta_s)
    np.testing.assert_allclose(got.theta_p, ref.theta_p, atol=1e-9)
    for w, lam in enumerate(LAMS):
        win = th.window(lam)
        rho = []
        for k in range(win.n_lags):
            rx = rankdata(np.round(noisy[win.index_x[k], 0], 6))
            ry = rankdata(np.round(noisy[win.index_y[k], 1], 6))
            rho.append(np.corrcoef(rx, ry)[0, 1])
        rho = np.array(rho)
        slow = rho[win.n_half + 1:].mean() - rho[:win.n_half].mean()
        assert got.a_s[0, w] == pytest.approx(slow, abs=1e-12) and abs(slow) > 0.01
        untied = th.pair_statistics(noisy, [0], [1], lam, tie_tol=0.0)
        assert abs(float(untied.a_s[0]) - slow) > 1e-4
    assert tr.TIE_TOL == 1e-9


@pytest.mark.parametrize("law_name", ["free", "trend"])
def test_m_flat_convention(law_name):
    law = LAWS[law_name]
    t = tr.pair_truth(sets("M_flat"), law, bandwidths=(0.025, 0.05, 0.10))
    for name in THETAS:
        assert np.all(getattr(t, name) == 0.0) and np.all(getattr(t, name + "_sec") == 0.0), name
    assert t.is_flat.all() and t.by_convention.all() and not t.p5.any()
    assert np.all(t.r_res > 0.005) and np.all(np.isfinite(t.r_res))       # Y carries 0.5 eps_i: evaluated
    if law_name == "free":                     # constant truth curves: H0_shuf holds, the rates are sizes
        assert t.rates_are_sizes.all() and t.constant_x.all() and t.constant_y.all()
        assert np.all(t.m_x == t.m_x[0]) and np.all(t.m_y == t.m_y[0])
        assert np.isnan(t.s).all() and np.isnan(t.peak_lag).all() and np.isnan(t.delta_half).all()
        assert np.all(t.cls_x == cv.UNDEFINED) and np.all(t.cls_y_sec == cv.UNDEFINED)
        assert np.allclose(t.r_res, t.r_res[:, :1])                       # no curve to subtract: the same at every h
    else:                                      # the truth curves follow the library law: call rates
        assert not t.rates_are_sizes.any() and not t.constant_x.any() and not t.constant_y.any()
        assert np.all(np.abs(t.s) == 1.0) and np.all(np.isfinite(t.delta_half))
    # the flag is for M_flat only, and a constant curve in a pair of another mechanism gets the same values
    other = tr.pair_truth(tr.FocalSets("M_aff", tfs(sh.PULSE), [-9.4, -9.0], [0.0, 1.0]), FREE, r_res=False)
    assert other.constant_y.tolist() == [True, False] and other.by_convention.tolist() == [True, False]
    assert not other.rates_are_sizes.any() and not other.is_flat.any()
    assert np.all(other.theta_p[0] == 0.0) and np.all(other.theta_s_sec[0] == 0.0) and np.isnan(other.s[0]).all()
    assert np.all(other.theta_p[1] != 0.0)


def test_a_curve_tied_on_a_grid_has_no_truth_at_that_window():
    """An M_unrel target whose own pulse lies at the end of the time axis: under a time law that puts few cells
    there, its truth values are equal over u* < 0.89 and its whole change lies beyond.  On the secondary curve the
    shifted grids of the two wider windows then hold rounding only, and a correlation with them would be noise
    (it changes in its first digit when the truth values are changed in their last)."""
    late = sh.Shapes([sh.PULSE, sh.PULSE], [0.9, 0.6], [0.03, 0.1])
    s = tr.FocalSets("M_unrel", tfs(sh.PULSE), [-9.4, -9.0], [1.2, 1.8], late)
    t = tr.pair_truth(s, FREE, bandwidths=(0.025, 0.05, 0.10), r_res=False)
    assert np.all(t.m_y[:350, 0] == t.m_y[0, 0]) and not t.constant_y.any() and not t.by_convention.any()
    assert np.isnan(t.theta_p_sec).tolist() == [[False, True, True], [False, False, False]]
    assert np.isnan(t.s_sec).tolist() == [[False, False, True], [False, False, False]]
    only = np.zeros((2, 3, 3), dtype=bool)
    only[0, 2, 0] = True                                    # primary: only the widest window at h = 0.025
    for name in ("a_p", "theta_p", "a_s", "theta_s", "peak_lag"):
        np.testing.assert_array_equal(np.isnan(getattr(t, name)), only, err_msg=name)
        np.testing.assert_array_equal(np.isnan(getattr(t, name + "_sec")), np.isnan(t.theta_p_sec), err_msg=name)
    assert not t.at_boundary[0, 2, 0] and np.all(np.abs(t.s) == 1.0)
    # the grids themselves, against a loop written here
    sec = tr.secondary_curve(np.concatenate([t.m_x, t.m_y], axis=1))
    for lam in LAMS:
        win = th.window(lam)
        some, centre = tr.tied_grids(sec, [2, 0, 3, 2], lam)
        slow = []
        for g in (2, 0, 3, 2):
            tol = 1e-9 * (sec[:, g].max() - sec[:, g].min())
            tied = [bool(np.all(np.diff(np.sort(sec[win.index_y[k], g])) < tol) or np.ptp(sec[win.index_y[k], g]) == 0)
                    for k in range(win.n_lags)]
            slow.append((any(tied), tied[win.n_half]))
        assert list(zip(some.tolist(), centre.tolist())) == slow
    assert tr.tied_grids(sec, [2], 0.2)[0].tolist() == [True] and tr.tied_grids(sec, [2], 0.05)[0].tolist() == [False]
    # the values that remain do not move with the last digit of the truth values, and the same windows are NaN
    rng = np.random.default_rng(0)
    base = tr.curve_statistics(sec, [0, 1], [2, 3])
    for _ in range(3):
        noisy = np.concatenate([t.m_x, t.m_y], axis=1) * (1 + rng.uniform(-2e-16, 2e-16, (402, 4)))
        got = tr.curve_statistics(tr.secondary_curve(noisy), [0, 1], [2, 3])
        np.testing.assert_allclose(got.a_p, base.a_p, rtol=0, atol=1e-9, equal_nan=True)
    # without the rule the correlation at the widest window is rounding: two perturbations disagree
    raw = [float(th.pair_statistics(tr.secondary_curve(np.concatenate([t.m_x, t.m_y], axis=1)
                                                       * (1 + rng.uniform(-2e-16, 2e-16, (402, 4)))),
                                    [0], [2], 0.2, spearman=False).a_p[0]) for _ in range(4)]
    assert max(raw) - min(raw) > 1e-3


def test_asymmetry_for_any_list_of_curves():
    gt = tr.gene_truth(random_pools(6)[("pulse", "M_unrel")].tf, FREE, sd=0.3)
    flat = tr.gene_truth(sh.Genes([-9.0], [0.0], sh.Shapes.flat(1)), FREE)
    m = np.concatenate([gt.primary(), flat.primary()], axis=1)            # genes 0..5 vary, gene 6 is constant
    ix, iy = np.array([0, 1, 2, 5, 6, 3]), np.array([3, 4, 0, 1, 2, 6])
    a = tr.asymmetry(m, ix, iy)
    assert a.shape == (6, 3)
    for w, lam in enumerate(LAMS):
        ref = th.pair_statistics(m, ix, iy, lam, spearman=False)
        np.testing.assert_allclose(a[:4, w], ref.a_p[:4], atol=1e-12)
        assert np.isnan(ref.a_p[4:]).all() and np.all(a[4:, w] == 0.0)
        np.testing.assert_array_equal(tr.asymmetry(m, ix, iy, lam), a[:, w])
    assert np.isnan(tr.asymmetry(m, ix, iy, 0.1, constant=np.nan)[4:]).all()
    # swap antisymmetry (P1), and the Y-like curves in their own array
    np.testing.assert_array_equal(tr.asymmetry(m, iy, ix), -a)
    np.testing.assert_array_equal(tr.asymmetry(m, ix, np.arange(6), m_y=m[:, iy]), a)
    st = tr.curve_statistics(m, ix, iy, (0.1,), spearman=False)
    assert st.constant.tolist() == [False] * 4 + [True] * 2 and np.isnan(st.a_s).all() and np.isnan(st.s[4:]).all()


# ----------------------------------------------------------------------------
# two-group placebo
# ----------------------------------------------------------------------------


def small_dataset(n: int, seed: int, donors: int = 3):
    """Cells of a made-up dataset with two focal pairs: u*, donors, libraries, cell log-rates (cells, 4)."""
    g = np.random.default_rng(seed)
    u_star = (g.permutation(n) + 0.5) / n
    donor = g.integers(0, donors, n)
    lib = np.exp(g.normal(math.log(5000.0) + 0.6 * (u_star - 0.5) + 0.3 * (donor - 1), 0.5, n))
    s = sets("M_del005", sh.SIGMOID_UP)
    eta_x, eta_y = s.eta(u_star)
    eps = g.normal(0.0, 0.3, n)
    gamma = g.normal(0.0, 0.3, (donors, 4))
    eta = np.stack([eta_x[:, 0], eta_y[:, 0], eta_x[:, 1], eta_y[:, 1]], axis=1) + gamma[donor] + 3.0
    eta[:, 0::2] += eps[:, None]
    eta[:, 1::2] += s.mech.coef_y[0] * eps[:, None]
    return u_star, donor, lib, eta


def test_cell_expectation_against_the_direct_sum():
    _, _, lib, eta = small_dataset(12, 1)
    got = tr.cell_expectation(eta, lib)
    assert got.shape == (12, 4)
    np.testing.assert_allclose(got, ex.direct_moments(lib[:, None] * np.exp(eta), lib[:, None])[0], atol=1e-8)
    np.testing.assert_allclose(tr.cell_expectation(eta[:, 0], lib), got[:, 0], rtol=1e-15)
    np.testing.assert_allclose(tr.cell_expectation(eta, lib, zero_prob=0.1), 0.9 * got, rtol=1e-14)
    # a fluctuation that is not in eta is integrated out: against 40 nodes of the direct sum
    z, w = np.polynomial.hermite_e.hermegauss(40)
    sd = np.array([0.3, 0.15, 0.0, 0.3])
    slow = sum(wj * ex.direct_moments(lib[:, None] * np.exp(eta + sd * zj), lib[:, None])[0] for zj, wj in zip(z, w))
    np.testing.assert_allclose(tr.cell_expectation(eta, lib, sd=sd), slow / math.sqrt(2 * math.pi), atol=1e-8)
    with pytest.raises(ValueError):
        tr.cell_expectation(eta, lib[:-1])


def test_two_group_orders_keep_the_root_cells_first():
    root = np.random.default_rng(3).random(57) < 0.4
    orders = tr.two_group_orders(np.random.default_rng(8), root, 7)
    assert orders.shape == (57, 7)
    for k in range(7):
        np.testing.assert_allclose(np.sort(orders[:, k]), (np.arange(57) + 0.5) / 57)
        assert orders[root, k].max() < orders[~root, k].min()
    assert len({tuple(orders[:, k]) for k in range(7)}) == 7
    np.testing.assert_array_equal(orders, tr.two_group_orders(np.random.default_rng(8), root, 7))


def test_two_group_truth_against_a_direct_average():
    n, k = 90, 6
    u_star, donor, lib, eta = small_dataset(n, 2)
    expected = tr.cell_expectation(eta, lib)
    root = u_star < 0.45
    ix, iy = np.array([0, 2, 0]), np.array([1, 3, 3])
    got = tr.two_group_truth(np.random.default_rng(77), expected, root, donor, ix, iy, n_orders=k)
    # the same reorderings drawn here, one fresh fit per reordering, a plain mean
    g = np.random.default_rng(77)
    a, b = np.flatnonzero(root), np.flatnonzero(~root)
    fits = []
    for _ in range(k):
        order = np.r_[g.permutation(a), g.permutation(b)]
        u = np.empty(n)
        u[order] = (np.arange(n) + 0.5) / n
        fits.append(cv.Run(u, donor, 0.05).fit(expected).m)
    mean = np.mean(fits, axis=0)
    np.testing.assert_allclose(got.curves, mean, atol=1e-11)
    assert got.adjusted and got.windows == LAMS and got.a_p.shape == (3, 3)
    for w, lam in enumerate(LAMS):
        ref = th.pair_statistics(mean, ix, iy, lam, spearman=False)
        np.testing.assert_allclose(got.a_p[:, w], ref.a_p, atol=1e-8)
        np.testing.assert_array_equal(got.s[:, w], ref.s)
        np.testing.assert_allclose(got.theta_p[:, w], ref.theta_p, atol=1e-8)
    assert np.all(got.theta_p == got.s * got.a_p) and np.abs(got.theta_p).max() > 1e-6
    # reorderings drawn before give the same truth, also at another bandwidth through the same reorderings
    orders = tr.two_group_orders(np.random.default_rng(77), root, k)
    again = tr.two_group_truth(None, expected, None, donor, ix, iy, orders=orders)
    np.testing.assert_array_equal(again.theta_p, got.theta_p)
    np.testing.assert_allclose(tr.two_group_curves(orders, donor, expected, 0.10),
                               np.mean([cv.Run(orders[:, j], donor, 0.10).fit(expected).m for j in range(k)], axis=0),
                               atol=1e-11)
    # unadjusted curves: the truth is 0 (P3) and nothing is drawn
    g = np.random.default_rng(1)
    zero = tr.two_group_truth(g, expected, root, donor, ix, iy, adjusted=False)
    assert not zero.adjusted and zero.curves is None and np.all(zero.a_p == 0.0) and np.all(zero.theta_p == 0.0)
    assert g.random() == np.random.default_rng(1).random()


def test_expected_curve_is_the_mean_of_the_curves_over_count_draws():
    """For fixed u and donors the donor-adjusted curve is linear in x: the curve of E[x_i] is the mean of the
    curves of x over count draws (500 draws; within 5 standard errors at every lattice point)."""
    n, draws = 300, 500
    u_star, donor, lib, eta = small_dataset(n, 4)
    orders = tr.two_group_orders(np.random.default_rng(9), u_star < 0.5, 2)
    expected = tr.two_group_curves(orders, donor, tr.cell_expectation(eta, lib))
    rng = np.random.default_rng(10)
    mean = lib[:, None, None] * np.exp(eta)[:, :, None]
    x = np.log1p(1e4 * nb_counts(rng, np.broadcast_to(mean, (n, 4, draws))) / lib[:, None, None])
    fitted = tr.two_group_curves(orders, donor, x.reshape(n, 4 * draws)).reshape(2001, 4, draws)
    se = fitted.std(axis=2, ddof=1) / math.sqrt(draws)
    assert np.all(np.abs(fitted.mean(axis=2) - expected) < 5 * se)
    assert se.max() < 0.05 and np.abs(expected).max() > 1.0
    # and exactly: the curve of a mean of matrices is the mean of their curves
    np.testing.assert_allclose(tr.two_group_curves(orders, donor, x.mean(axis=2)), fitted.mean(axis=2), atol=1e-11)


# ----------------------------------------------------------------------------
# pools
# ----------------------------------------------------------------------------


def test_bandwidth_runs_follow_the_method_rows():
    core = tr.bandwidth_runs("core")
    assert set(core) == set(de.MECHANISMS)
    for mech, hs in core.items():
        assert hs == ((0.025, 0.05, 0.1) if mech in ("M_flat", "M_ident", "M_unrel") else (0.05,))
    for name in ("ofat3", "ofat8", "mimic_B_plasma", "fullmimic_B_plasma"):
        runs = tr.bandwidth_runs(name)
        assert set(runs) == set(de.mechanisms(name)) and all(hs == (0.05,) for hs in runs.values())
    assert tr.bandwidth_runs("m10") == {}
    assert (tr.WINDOWS, tr.H, tr.N_REORDER) == ((0.05, 0.10, 0.20), 0.05, 100)


def test_pool_truths_equal_single_pair_truths():
    pools = random_pools(4)
    keys = [("sigmoid", "M_ident"), ("sigmoid", "M_kin002"), ("pulse", "M_hill02"), ("pulse", "M_unrel"),
            ("pulse", "M_del010"), ("", "M_flat")]
    runs = tr.bandwidth_runs("core")
    for law in (FREE, TREND):
        got = tr.pool_truths({k: pools[k] for k in keys}, law, bandwidths=runs, threads=2)
        assert list(got) == keys
        for key in keys:
            t = got[key]
            assert len(t) == 4 and t.bandwidths == runs[key[1]] and np.all(t.mechanism == key[1])
            for j in (0, 3):
                single = tr.pair_truth(pools[key][j], law, bandwidths=runs[key[1]])
                assert len(single) == 1
                assert_same(t.take([j]), single)
            assert_same(t.take([2, 0]), tr.pair_truth(pools[key][[2, 0]], law, bandwidths=runs[key[1]]))
    # one list of runs for every pool
    same = tr.pool_truths({k: pools[k] for k in keys[:2]}, FREE, bandwidths=(0.05, 0.10), r_res=False)
    assert all(t.bandwidths == (0.05, 0.10) for t in same.values())


def test_lookup_reads_the_pairs_of_a_replicate_by_set_index(tmp_path):
    pools = random_pools(de.N_SETS)
    truths = tr.pool_truths(pools, FREE, bandwidths=tr.bandwidth_runs("core"), r_res=False)
    assert sum(len(t) for t in truths.values()) == 21 * 50
    for r in (0, 37):
        pairs = de.pairs("core", r)
        got = tr.lookup(truths, pairs)
        assert len(got) == 88 and got.bandwidths == (0.025, 0.05, 0.1) and got.windows == LAMS
        assert got.m_x.shape == (402, 88) and got.theta_p.shape == (88, 3, 3)
        k = got.bandwidth_index(0.05)
        for p in pairs:
            pool = truths[(p.profile, p.mechanism)]
            j, i = p.target_set, p.index
            assert got.mechanism[i] == p.mechanism
            np.testing.assert_array_equal(got.theta_p[i, :, k], pool.theta_p[j, :, pool.bandwidth_index(0.05)])
            assert got.at("a_p", 0.2)[i] == pool.at("a_p", 0.2)[j]
            np.testing.assert_array_equal(got.theta_s_sec[i], pool.theta_s_sec[j])
            np.testing.assert_array_equal(got.m_y[:, i], pool.m_y[:, j])
            np.testing.assert_array_equal(got.cls_x[i, k], pool.cls_x[j, pool.bandwidth_index(0.05)])
            three = p.mechanism in ("M_flat", "M_ident", "M_unrel")
            assert got.computed[i].tolist() == [three, True, three]
            if not three:                                # no run at 0.025 and 0.10: no value there
                assert np.isnan(got.a_p[i][:, [0, 2]]).all() and not got.at_boundary[i][:, [0, 2]].any()
                assert np.all(got.cls_x[i, [0, 2]] == cv.UNDEFINED)
    # the arrays go to a file and back
    path = tmp_path / "truths.npz"
    np.savez(path, **got.arrays())
    with np.load(path) as stored:
        assert_same(tr.PairTruth.from_arrays(stored), got, atol=0.0)
    with pytest.raises(ValueError):
        tr.lookup(truths, [de.Pair(0, "M_aff", "pulse", 0, 1, 2)])
    with pytest.raises(ValueError):
        tr.PairTruth.concat([truths[("", "M_flat")], tr.pair_truth(sets("M_aff"), FREE, windows=(0.1,), r_res=False)])


def test_focal_sets_are_checked_and_indexed():
    s = sets("M_unrel")
    assert len(s) == 2 and s.mechanism == "M_unrel" and s.mech is sh.MECHANISMS["M_unrel"]
    one = s[1]
    assert len(one) == 1 and one.a_y.tolist() == [s.a_y[1]] and one.shape_y.kind.tolist() == [s.shape_y.kind[1]]
    eta_x, eta_y = one.eta(TAU)
    np.testing.assert_array_equal(eta_y[:, 0], s.eta(TAU)[1][:, 1])
    assert tr.FocalSets(sh.MECHANISMS["M_ident"], tfs(sh.PULSE)).mechanism == "M_ident"
    for bad in (dict(mechanism="M_aff", tf=tfs(sh.PULSE)), dict(mechanism="M_aff", tf=tfs(sh.PULSE), a_y=[1.0, 2.0]),
                dict(mechanism="M_unrel", tf=tfs(sh.PULSE), a_y=[1.0, 2.0], amp_y=[1.0, 2.0]),
                dict(mechanism="M_aff", tf=tfs(sh.PULSE), a_y=[1.0], amp_y=[1.0, 2.0])):
        with pytest.raises(ValueError):
            tr.FocalSets(**bad)
