"""Tests of ``sagmb.sim.leadlag.shapes``: every formula against a direct transcription written here, the kinetic
integral against ``scipy.integrate.quad``, the draws against the ranges of the keys."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate

from sagmb.sim.leadlag import shapes as sh

TIMES = np.array([0.0, 0.013, 0.2, 0.41, 0.5, 0.777, 1.0])


# ----------------------------------------------------------------------------
# direct transcriptions of the key formulas (scalar, no shared code)
# ----------------------------------------------------------------------------


def logistic(t, c, w):
    return 1.0 / (1.0 + math.exp(-(t - c) / w))


def phi_ref(kind, c, w, t):
    t = max(t, 0.0)
    if kind == "flat":
        return 0.0
    if kind in ("up", "down"):
        up = (logistic(t, c, w) - logistic(0.0, c, w)) / (logistic(1.0, c, w) - logistic(0.0, c, w))
        return up if kind == "up" else 1.0 - up
    g = lambda s: math.exp(-(s - c) ** 2 / (2.0 * w ** 2))          # noqa: E731
    low = min(g(0.0), g(1.0))
    return (g(t) - low) / (1.0 - low)


def z_ref(kind, c, w, a, b, t):
    """The noise-free TF rate rescaled by its smallest and largest value over a fine grid of [0, 1]."""
    grid = np.unique(np.concatenate([np.linspace(0.0, 1.0, 20001), [c]]))
    rate = np.array([math.exp(a + b * phi_ref(kind, c, w, s)) for s in grid])
    return (math.exp(a + b * phi_ref(kind, c, w, t)) - rate.min()) / (rate.max() - rate.min())


def hill_ref(z, K):
    return z ** 4 / (K ** 4 + z ** 4)


KIND = {"up": sh.SIGMOID_UP, "down": sh.SIGMOID_DOWN, "pulse": sh.PULSE, "flat": sh.FLAT}


def one_tf(kind="up", c=0.45, w=0.07, a=-9.0, b=2.5) -> sh.Genes:
    return sh.Genes([a], [b], sh.Shapes([KIND[kind]], [c], [w]))


# ----------------------------------------------------------------------------
# shapes and genes
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("kind,c,w", [("up", 0.3, 0.05), ("down", 0.3, 0.05), ("up", 0.93, 0.15),
                                      ("pulse", 0.2, 0.03), ("pulse", 0.9, 0.15), ("pulse", 0.5, 0.1)])
def test_phi_against_transcription(kind, c, w):
    s = sh.Shapes([KIND[kind]], [c], [w])
    t = np.concatenate([[-0.3, -1e-9], TIMES])
    got = s.phi(t)
    assert got.shape == (t.size, 1)
    want = np.array([phi_ref(kind, c, w, x) for x in t])
    np.testing.assert_allclose(got[:, 0], want, rtol=0, atol=1e-14)
    assert got[0, 0] == got[2, 0] == s.phi(0.0)[0]                   # constant below time 0


def test_phi_is_rescaled_to_the_unit_interval():
    rng = np.random.default_rng(3)
    s = sh.draw_ordering_shapes(rng, 400)
    grid = np.linspace(0.0, 1.0, 2001)
    val = s.phi(grid)
    assert val.shape == (2001, 400)
    assert val.min() >= -1e-15 and val.max() <= 1 + 1e-15
    sig = s.kind != sh.PULSE
    ends = s.phi(np.array([0.0, 1.0]))
    up = s.kind == sh.SIGMOID_UP
    np.testing.assert_allclose(ends[0, up], 0.0, atol=1e-15)
    np.testing.assert_allclose(ends[1, up], 1.0, atol=1e-15)
    down = s.kind == sh.SIGMOID_DOWN
    np.testing.assert_allclose(ends[0, down], 1.0, atol=1e-15)
    np.testing.assert_allclose(ends[1, down], 0.0, atol=1e-15)
    pulse = s[~sig]
    at_centre = np.array([pulse[[i]].phi(pulse.centre[i])[0] for i in range(len(pulse))])
    np.testing.assert_allclose(at_centre, 1.0, atol=1e-15)
    far = np.where(pulse.centre < 0.5, 1.0, 0.0)                     # the end farther from the centre
    at_far = np.array([pulse[[i]].phi(far[i])[0] for i in range(len(pulse))])
    np.testing.assert_allclose(at_far, 0.0, atol=1e-15)
    # monotone sigmoids, single-peaked pulses
    d = np.diff(val, axis=0)
    assert np.all(d[:, up] >= -1e-15) and np.all(d[:, down] <= 1e-15)


def test_decreasing_is_one_minus_increasing_and_flat_is_zero():
    t = np.linspace(-0.1, 1.0, 57)
    up = sh.Shapes([sh.SIGMOID_UP], [0.37], [0.08]).phi(t)
    down = sh.Shapes([sh.SIGMOID_DOWN], [0.37], [0.08]).phi(t)
    np.testing.assert_allclose(up + down, 1.0, atol=1e-15)
    flat = sh.Shapes.flat(3)
    assert np.all(flat.phi(t) == 0.0) and flat.phi(t).shape == (57, 3)
    mixed = sh.Shapes.concat([flat, sh.Shapes([sh.PULSE], [0.4], [0.05])])
    assert len(mixed) == 4 and np.all(mixed.phi(t)[:, :3] == 0) and mixed.phi(0.4)[3] == 1.0
    with pytest.raises(ValueError):
        sh.phi([7], [0.5], [0.1], t)
    with pytest.raises(ValueError):
        sh.Shapes([1, 2], [0.5], [0.1])


def test_pulse_with_centre_outside_the_unit_interval():
    c, w = 1.2, 0.3                                                  # maximum over [0, 1] at t = 1
    t = np.linspace(0.0, 1.0, 11)
    g = np.exp(-(t - c) ** 2 / (2 * w ** 2))
    want = (g - g[0]) / (g[-1] - g[0])
    np.testing.assert_allclose(sh.Shapes([sh.PULSE], [c], [w]).phi(t)[:, 0], want, atol=1e-14)


def test_genes_eta_and_indexing():
    rng = np.random.default_rng(5)
    s = sh.draw_ordering_shapes(rng, 6)
    g = sh.Genes(rng.normal(-9, 1, 6), rng.uniform(0, 5, 6), s)
    t = np.array([[0.1, 0.5], [0.7, 0.9]])
    eta = g.eta(t)
    assert eta.shape == (2, 2, 6)
    for i in range(6):
        kind = {v: k for k, v in KIND.items()}[int(s.kind[i])]
        want = g.a[i] + g.b[i] * phi_ref(kind, s.centre[i], s.scale[i], 0.7)
        assert eta[1, 0, i] == pytest.approx(want, abs=1e-13)
    sub = g[[4, 1]]
    np.testing.assert_array_equal(sub.eta(t), eta[..., [4, 1]])
    assert len(sub) == 2 and len(g[2:]) == 4
    with pytest.raises(ValueError):
        sh.Genes([0.0], [1.0, 2.0], s[:1])


# ----------------------------------------------------------------------------
# draws
# ----------------------------------------------------------------------------


def test_ordering_shape_law():
    n = 40000
    s = sh.draw_ordering_shapes(np.random.default_rng(11), n)
    sig = s.kind != sh.PULSE
    se = math.sqrt(0.25 / n)
    assert abs(sig.mean() - 0.6) < 5 * se
    assert abs((s.kind[sig] == sh.SIGMOID_UP).mean() - 0.5) < 5 * math.sqrt(0.25 / sig.sum())
    assert s.centre[sig].min() >= 0.05 and s.centre[sig].max() <= 0.95
    assert s.centre[~sig].min() >= 0.10 and s.centre[~sig].max() <= 0.90
    assert s.scale.min() >= 0.03 and s.scale.max() <= 0.15
    # uniform within the ranges: means and spreads
    assert abs(s.centre[sig].mean() - 0.5) < 0.01 and abs(s.centre[~sig].mean() - 0.5) < 0.01
    assert abs(s.scale.mean() - 0.09) < 0.002
    assert abs(s.centre[sig].std() - 0.9 / math.sqrt(12)) < 0.01
    assert abs(s.scale[~sig].std() - 0.12 / math.sqrt(12)) < 0.002
    assert set(np.unique(s.kind)) == {sh.SIGMOID_UP, sh.SIGMOID_DOWN, sh.PULSE}


def test_draws_are_reproducible_and_prefix_stable():
    for draw in (sh.draw_ordering_shapes, sh.draw_m10_tf_shapes, sh.draw_late_shapes,
                 lambda rng, n: sh.draw_tf_shapes(rng, n, "pulse")):
        a = draw(np.random.default_rng(2), 50)
        b = draw(np.random.default_rng(2), 50)
        c = draw(np.random.default_rng(2), 20)
        for field in ("kind", "centre", "scale"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
            np.testing.assert_array_equal(getattr(a, field)[:20], getattr(c, field))


def test_focal_m10_and_late_shape_laws():
    rng = np.random.default_rng(13)
    for profile, kind in (("sigmoid", sh.SIGMOID_UP), ("pulse", sh.PULSE)):
        s = sh.draw_tf_shapes(rng, 5000, profile)
        assert np.all(s.kind == kind)
        assert 0.30 <= s.centre.min() and s.centre.max() <= 0.60 and abs(s.centre.mean() - 0.45) < 0.01
        assert 0.05 <= s.scale.min() and s.scale.max() <= 0.10 and abs(s.scale.mean() - 0.075) < 0.002
    with pytest.raises(KeyError):
        sh.draw_tf_shapes(rng, 3, "ramp")
    s = sh.draw_m10_tf_shapes(rng, 20000)
    assert set(np.unique(s.kind)) == {sh.SIGMOID_UP, sh.PULSE}
    assert abs((s.kind == sh.SIGMOID_UP).mean() - 0.6) < 5 * math.sqrt(0.24 / 20000)
    assert 0.20 <= s.centre.min() and s.centre.max() <= 0.60 and abs(s.centre.mean() - 0.40) < 0.01
    assert 0.05 <= s.scale.min() and s.scale.max() <= 0.10
    s = sh.draw_late_shapes(rng, 5000)
    assert np.all(s.kind == sh.SIGMOID_UP)
    assert 0.60 <= s.centre.min() and s.centre.max() <= 0.90 and abs(s.centre.mean() - 0.75) < 0.01
    assert 0.03 <= s.scale.min() and s.scale.max() <= 0.15 and abs(s.scale.mean() - 0.09) < 0.003


# ----------------------------------------------------------------------------
# mechanisms
# ----------------------------------------------------------------------------


def test_mechanism_register():
    assert sh.MECHANISM_NAMES == ("M_flat", "M_ident", "M_aff", "M_hill02", "M_hill08", "M_del002", "M_del005",
                                  "M_del010", "M_kin002", "M_kin005", "M_unrel")
    m = sh.MECHANISMS
    # truth: delay 0 for M_flat, M_ident, M_aff and the Hill links, otherwise delta or 1/g
    want = {"M_flat": 0.0, "M_ident": 0.0, "M_aff": 0.0, "M_hill02": 0.0, "M_hill08": 0.0, "M_del002": 0.02,
            "M_del005": 0.05, "M_del010": 0.10, "M_kin002": 0.02, "M_kin005": 0.05}
    for name, delay in want.items():
        assert m[name].true_delay == delay
    assert math.isnan(m["M_unrel"].true_delay)
    assert [k for k in m if not m[k].regulation] == ["M_flat", "M_unrel"]
    assert [k for k in m if not m[k].donor_effects] == ["M_flat"]
    assert {k: m[k].calibrated for k in m} == {
        "M_flat": None, "M_ident": None, "M_aff": "b", "M_hill02": "c", "M_hill08": "c", "M_del002": "b",
        "M_del005": "b", "M_del010": "b", "M_kin002": "c", "M_kin005": "c", "M_unrel": "b"}
    assert m["M_hill02"].K == 0.2 and m["M_hill08"].K == 0.8 and m["M_kin002"].K == 0.5 and m["M_kin005"].K == 0.5
    assert sh.mechanism("M_aff") is m["M_aff"] and sh.mechanism(m["M_aff"]) is m["M_aff"]


def test_fluctuation_coefficients():
    m = sh.MECHANISMS
    for name in sh.MECHANISM_NAMES:
        assert m[name].coef_x == (1.0, 0.0)                          # eta_X = ... + eps_i
    assert m["M_flat"].coef_y == (0.5, 0.0)
    assert m["M_unrel"].coef_y == (0.0, 0.0)
    for name, d in (("M_aff", 0.0), ("M_hill02", 0.0), ("M_hill08", 0.0), ("M_del002", 0.02), ("M_del005", 0.05),
                    ("M_del010", 0.10), ("M_kin002", 0.02), ("M_kin005", 0.05)):
        assert m[name].coef_y == (pytest.approx(0.5 * math.exp(-d / 0.02), rel=1e-15), 0.0)
    cy = np.array(m["M_ident"].coef_y)
    cx = np.array(m["M_ident"].coef_x)
    # same variance as the TF, within-cell covariance 0.5 x 0.3^2 and correlation 0.5
    assert sh.fluctuation_sd(cy) == pytest.approx(0.3, rel=1e-15)
    assert sh.fluctuation_sd(cx) == pytest.approx(0.3, rel=1e-15)
    assert 0.09 * float(cx @ cy) == pytest.approx(0.5 * 0.3 ** 2)
    assert float(cx @ cy) / math.sqrt(float(cx @ cx) * float(cy @ cy)) == pytest.approx(0.5)
    # the other delay-0 links: covariance 0.5 x 0.3^2 and correlation 1
    ca = np.array(m["M_aff"].coef_y)
    assert 0.09 * float(cx @ ca) == pytest.approx(0.5 * 0.3 ** 2)
    assert float(cx @ ca) / math.sqrt(float(cx @ cx) * float(ca @ ca)) == pytest.approx(1.0)
    assert sh.fluctuation_sd(np.array([[3.0, 4.0], [0.0, 0.0]])).tolist() == pytest.approx([1.5, 0.0])


@pytest.mark.parametrize("kind,c,w,b", [("up", 0.45, 0.07, 2.5), ("pulse", 0.33, 0.06, 4.0), ("up", 0.6, 0.05, 10.0)])
def test_z_x_against_grid_rescaling(kind, c, w, b):
    tf = one_tf(kind, c, w, -8.0, b)
    t = np.concatenate([[-0.2], TIMES])
    got = sh.z_x(tf, t)[:, 0]
    want = np.array([z_ref(kind, c, w, -8.0, b, x) for x in t])
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
    assert got[0] == got[1]                                          # the value at 0 below time 0
    assert got.min() >= 0 and got.max() <= 1


def test_z_x_limit_at_zero_amplitude():
    tf = one_tf("up", 0.4, 0.06, -8.0, 0.0)
    np.testing.assert_array_equal(sh.z_x(tf, TIMES), tf.shape.phi(TIMES))
    small = one_tf("up", 0.4, 0.06, -8.0, 1e-9)
    np.testing.assert_allclose(sh.z_x(small, TIMES), tf.shape.phi(TIMES), atol=1e-9)
    with pytest.raises(ValueError):
        sh.z_x(one_tf(b=-1.0), TIMES)


def test_hill_function():
    z = np.array([0.0, 0.1, 0.2, 0.5, 0.8, 1.0])
    for K in (0.2, 0.5, 0.8):
        np.testing.assert_allclose(sh.hill(z, K), [hill_ref(v, K) for v in z], rtol=1e-15)
        assert sh.hill(K, K) == pytest.approx(0.5)


def kinetic_ref(kind, c, w, a, b, t, mean_delay):
    """y(t) = int_0^inf g exp(-g l) h_0.5(z_X(t - l)) dl by scipy quadrature (the part l > t in closed form)."""
    g = 1.0 / mean_delay
    z = lambda s: (math.exp(b * phi_ref(kind, c, w, s)) - 1.0) / (math.exp(b) - 1.0)       # noqa: E731
    f = lambda l: g * math.exp(-g * l) * hill_ref(z(t - l), 0.5)                          # noqa: E731
    if t <= 0:
        return hill_ref(z(0.0), 0.5)
    points = sorted({min(t, k * mean_delay) for k in (1, 3, 6, 12)} | {max(0.0, t - c)})
    val, _ = integrate.quad(f, 0.0, t, points=[p for p in points if 0 < p < t], epsabs=1e-13, epsrel=1e-13,
                            limit=400)
    return val + math.exp(-g * t) * hill_ref(z(0.0), 0.5)


@pytest.mark.parametrize("kind,c,w,b", [("up", 0.45, 0.07, 2.5), ("pulse", 0.33, 0.05, 6.0), ("up", 0.31, 0.05, 10.0),
                                        ("pulse", 0.6, 0.1, 1.0)])
@pytest.mark.parametrize("mean_delay", [0.02, 0.05])
def test_kinetic_integral_against_quad(kind, c, w, b, mean_delay):
    tf = one_tf(kind, c, w, -8.0, b)
    t = np.array([-0.1, 0.0, 0.00031, 0.013, 0.2, 0.41, 0.5, 0.6249, 0.777, 1.0])
    got = sh.kinetic_response(tf, t, mean_delay)[:, 0]
    want = np.array([kinetic_ref(kind, c, w, -8.0, b, x, mean_delay) for x in t])
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)
    assert got[0] == got[1] == hill_ref(float(sh.z_x(tf, 0.0)[0]), 0.5)


def test_kinetic_integral_properties():
    rng = np.random.default_rng(17)
    tf = sh.Genes(np.full(6, -8.0), rng.uniform(0.5, 10, 6), sh.draw_tf_shapes(rng, 6, "sigmoid"))
    t = np.linspace(0.0, 1.0, 401)
    for mean_delay in (0.02, 0.05):
        y = sh.kinetic_response(tf, t, mean_delay)
        assert y.shape == (401, 6) and y.min() >= 0 and y.max() <= 1
        # y solves y' = g (h(z) - y): central differences on the fine grid
        h = sh.hill(sh.z_x(tf, t), 0.5)
        dy = (y[2:] - y[:-2]) / (t[2:] - t[:-2])[:, None]
        np.testing.assert_allclose(dy, (h[1:-1] - y[1:-1]) / mean_delay, atol=2e-2)
        # an increasing drive gives a response that lags it and never exceeds it
        assert np.all(y <= h + 1e-12)
        # the same values whatever array of times they are asked in
        np.testing.assert_allclose(sh.kinetic_response(tf, t[[7, 300]], mean_delay), y[[7, 300]], atol=1e-13)
        np.testing.assert_allclose(sh.kinetic_response(tf, 0.75, mean_delay), y[300], atol=1e-13)
    # a vanishing delay gives the drive itself
    near = sh.kinetic_response(tf, t, 1e-4)
    np.testing.assert_allclose(near, sh.hill(sh.z_x(tf, t), 0.5), atol=2e-3)


@pytest.mark.parametrize("profile", ["sigmoid", "pulse"])
def test_mechanism_formulas_against_transcription(profile):
    kind = "up" if profile == "sigmoid" else "pulse"
    c, w, ax, bx = 0.42, 0.06, -8.5, 3.0
    tf = one_tf(kind, c, w, ax, bx)
    ay = -9.25
    shape_y = sh.Shapes([sh.SIGMOID_DOWN], [0.7], [0.1])
    z = lambda s: (math.exp(bx * phi_ref(kind, c, w, s)) - 1.0) / (math.exp(bx) - 1.0)     # noqa: E731
    for name in sh.MECHANISM_NAMES:
        m = sh.MECHANISMS[name]
        amp = {"b": 1.7, "c": 0.3, None: 0.0}[m.calibrated]
        eta_x, eta_y = sh.focal_eta(name, tf if name != "M_flat" else one_tf("flat", b=0.0, a=ax), TIMES,
                                    a_y=[ay], amp_y=[amp], shape_y=shape_y if name == "M_unrel" else None)
        assert eta_x.shape == eta_y.shape == (TIMES.size, 1)
        for i, t in enumerate(TIMES):
            x_want = ax + (0.0 if name == "M_flat" else bx * phi_ref(kind, c, w, t))
            assert eta_x[i, 0] == pytest.approx(x_want, abs=1e-12)
            if name == "M_flat":
                want = ay
            elif name == "M_ident":
                want = x_want
            elif name == "M_aff":
                want = ay + amp * phi_ref(kind, c, w, t)
            elif name.startswith("M_hill"):
                K = 0.2 if name == "M_hill02" else 0.8
                want = math.log(math.exp(ay) * (amp + (1 - amp) * hill_ref(z(t), K)))
            elif name.startswith("M_del"):
                delta = {"M_del002": 0.02, "M_del005": 0.05, "M_del010": 0.10}[name]
                want = ay + amp * phi_ref(kind, c, w, t - delta)     # phi_X at 0 when t < delta
            elif name.startswith("M_kin"):
                mean_delay = 0.02 if name == "M_kin002" else 0.05
                y = kinetic_ref(kind, c, w, ax, bx, t, mean_delay)
                want = math.log(math.exp(ay) * (amp + (1 - amp) * y))
            else:
                want = ay + amp * phi_ref("down", 0.7, 0.1, t)
            assert eta_y[i, 0] == pytest.approx(want, abs=2e-9), (name, t)


def test_delay_is_a_shift_and_clamps_at_zero():
    rng = np.random.default_rng(19)
    tf = sh.Genes(np.full(5, -8.0), rng.uniform(1, 4, 5), sh.draw_tf_shapes(rng, 5, "pulse"))
    t = np.linspace(0.0, 1.0, 101)
    aff = sh.target_drive("M_aff", tf, t)
    for name, delta in (("M_del002", 0.02), ("M_del005", 0.05), ("M_del010", 0.10)):
        d = sh.target_drive(name, tf, t)
        k = int(round(delta / 0.01))
        np.testing.assert_allclose(d[k:], aff[:-k], atol=1e-13)      # the affine drive, delta later
        np.testing.assert_allclose(d[:k], np.broadcast_to(aff[0], (k, 5)), atol=1e-13)
    np.testing.assert_array_equal(sh.target_drive("M_ident", tf, t), aff)
    assert np.all(sh.target_drive("M_flat", tf, t) == 0)
    with pytest.raises(ValueError):
        sh.target_drive("M_unrel", tf, t)
    with pytest.raises(ValueError):
        sh.target_drive("M_unrel", tf, t, sh.Shapes.flat(2))


def test_drives_lie_in_the_unit_interval_and_links():
    rng = np.random.default_rng(23)
    tf = sh.Genes(np.full(8, -8.0), rng.uniform(0.2, 10, 8), sh.draw_m10_tf_shapes(rng, 8))
    t = np.linspace(0, 1, 201)
    own = sh.draw_ordering_shapes(rng, 8)
    for name in sh.MECHANISM_NAMES:
        d = sh.target_drive(name, tf, t, own if name == "M_unrel" else None)
        assert d.shape == (201, 8) and d.min() >= 0 and d.max() <= 1 + 1e-12
    d = rng.random((4, 3))
    a, amp = np.array([-1.0, 0.5, 2.0]), np.array([0.3, 0.05, 0.9])
    np.testing.assert_allclose(sh.link_eta("affine", a, amp, d), a + amp * d)
    np.testing.assert_allclose(np.exp(sh.link_eta("floor", a, amp, d)), np.exp(a) * (amp + (1 - amp) * d))
    with pytest.raises(ValueError):
        sh.link_eta("cubic", a, amp, d)


def test_ident_and_flat_pairs():
    rng = np.random.default_rng(29)
    tf = sh.Genes(rng.normal(-9, 0.5, 4), rng.uniform(1, 3, 4), sh.draw_tf_shapes(rng, 4, "sigmoid"))
    t = np.linspace(0, 1, 33)
    ex, ey = sh.focal_eta("M_ident", tf, t)
    np.testing.assert_array_equal(ex, ey)                            # the target takes a_X, b_X and phi_X
    assert ey is not ex
    flat = sh.Genes(tf.a, np.zeros(4), sh.Shapes.flat(4))
    ex, ey = sh.focal_eta("M_flat", flat, t, a_y=np.arange(4.0))
    assert np.all(ex == tf.a) and np.all(ey == np.arange(4.0)) and ey.shape == (33, 4)
    with pytest.raises(ValueError):
        sh.focal_eta("M_flat", tf, t, a_y=np.zeros(4))
