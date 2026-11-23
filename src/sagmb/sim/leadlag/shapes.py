"""Shapes, genes and the eleven focal mechanisms of the lead-lag simulation, as log-rate functions of time.

Keys: ``sim.leadlag_dgp`` (genes: eta_g(tau) = a_g + b_g phi_g(tau), the shape law of the ordering genes),
``sim.leadlag_mechanisms`` (the focal pairs), ``sim.leadlag_m10`` (the ranges of its TF sets and of the late
sigmoids) and ``sim.leadlag_mimic`` (the focal formulas take u* in place of tau: the time argument of every
function here is whatever time the caller passes).

Everything is data or a pure function of time, vectorised over an array of times on the leading axes and over a set
of genes or pairs on the last axis.  Nothing is drawn here except in the four ``draw_*`` functions, which take a
``numpy.random.Generator`` and draw shapes with the ranges of the keys.

* A shape phi is a logistic sigmoid 1 / (1 + exp(-(t - centre) / width)), increasing or decreasing (one minus the
  increasing one), a Gaussian pulse exp(-(t - centre)^2 / (2 sd^2)), or flat (phi = 0).  A sigmoid and a pulse are
  rescaled to [0, 1] by their exact minimum and maximum over t in [0, 1].  phi takes its t = 0 value for t < 0
  (``sim.leadlag_mechanisms``: 'phi_X and z_X take their tau = 0 values for tau < 0').
* A gene has eta(t) = a + b phi(t) (:class:`Genes`).
* A focal pair (TF X, target Y) of mechanism M (:data:`MECHANISMS`): the TF is a gene; z_X(t) is its noise-free
  rate rescaled to [0, 1] over t in [0, 1]; the target's noise-free log-rate is ``link_eta(link, a_Y, amp_Y,
  drive)``, with ``drive`` in [0, 1] the mechanism's function of the TF (:func:`target_drive`): phi_X(t - delta)
  for the affine link and the delays, the Hill function of z_X for the Hill links, the kinetic integral for the
  kinetics, the target's own shape for M_unrel; the link is affine (a + b drive) or a floor
  (a + log(c + (1 - c) drive), i.e. rate exp(a) (c + (1 - c) drive)).
* The cell fluctuation of each gene is written as two coefficients on two independent N(0, 0.3^2) variables
  (eps_i, eps'_i): ``coef_x`` and ``coef_y`` of the mechanism.  The generator adds
  ``coef[0] * eps + coef[1] * eps'`` to the noise-free log-rate, and the exact expectations
  (``sagmb.sim.leadlag.expect``) integrate over the same two variables, so both read one definition.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import special

SIGMA_EPS = 0.3                 # sd of eps_i and eps'_i (sim.leadlag_mechanisms)
SIGMA_DONOR = 0.3               # sd of the donor effects gamma_dg (sim.leadlag_dgp)
COUPLING = 0.5                  # within-cell coupling of a target: + 0.5 exp(-d / 0.02) eps_i
COUPLING_SCALE = 0.02
B_RANGE = (0.0, 10.0)           # the amplitude b of the affine link (bisection range of sim.leadlag_dgp)
FLOOR_RANGE = (0.05, 1.0)       # the floor c_Y of the Hill links and the kinetics: [0.05, 1)
KINETIC_K = 0.5                 # h_0.5 inside the kinetic integral
HILL_POWER = 4

FLAT, SIGMOID_UP, SIGMOID_DOWN, PULSE = 0, 1, 2, 3
KIND_NAMES = {FLAT: "flat", SIGMOID_UP: "sigmoid_up", SIGMOID_DOWN: "sigmoid_down", PULSE: "pulse"}

# Shape laws of the keys: (low, high) of a uniform draw.
ORDERING_SHAPE = {"p_sigmoid": 0.6, "p_increasing": 0.5,
                  "sigmoid_centre": (0.05, 0.95), "sigmoid_width": (0.03, 0.15),
                  "pulse_centre": (0.10, 0.90), "pulse_sd": (0.03, 0.15)}          # sim.leadlag_dgp
TF_PROFILE = {"sigmoid": {"kind": SIGMOID_UP, "centre": (0.30, 0.60), "scale": (0.05, 0.10)},
              "pulse": {"kind": PULSE, "centre": (0.30, 0.60), "scale": (0.05, 0.10)}}   # sim.leadlag_mechanisms
M10_TF = {"p_sigmoid": 0.6, "centre": (0.20, 0.60), "scale": (0.05, 0.10)}        # sim.leadlag_m10, TFs
LATE_SIGMOID = {"centre": (0.60, 0.90), "width": (0.03, 0.15)}                    # sim.leadlag_m10, H0_late
PROFILES = tuple(TF_PROFILE)


# ----------------------------------------------------------------------------
# Shapes and genes
# ----------------------------------------------------------------------------


def phi(kind, centre, scale, t) -> np.ndarray:
    """Shape values at the times ``t``: shape ``t.shape + (G,)`` for parameter arrays of shape (G,).

    ``kind`` holds the codes FLAT, SIGMOID_UP, SIGMOID_DOWN and PULSE; ``scale`` is the logistic width or the pulse
    sd.  The values are rescaled to [0, 1] over t in [0, 1] by the exact minimum and maximum there (a sigmoid is
    monotone, so its extremes are at 0 and 1; a pulse has its maximum at its centre, or at the nearer end when the
    centre is outside [0, 1], and its minimum at the end farther from the centre).  A time below 0 takes the value
    at 0.
    """
    kind = np.atleast_1d(np.asarray(kind))
    centre = np.atleast_1d(np.asarray(centre, dtype=float))
    scale = np.atleast_1d(np.asarray(scale, dtype=float))
    tt = np.maximum(np.asarray(t, dtype=float), 0.0)[..., None]
    out = np.zeros(np.broadcast_shapes(tt.shape, kind.shape))
    sig = (kind == SIGMOID_UP) | (kind == SIGMOID_DOWN)
    if sig.any():
        c, w = centre[sig], scale[sig]
        s0, s1 = special.expit(-c / w), special.expit((1.0 - c) / w)
        up = (special.expit((tt - c) / w) - s0) / (s1 - s0)
        out[..., sig] = np.where(kind[sig] == SIGMOID_UP, up, 1.0 - up)
    pul = kind == PULSE
    if pul.any():
        c, w = centre[pul], scale[pul]
        g0, g1 = np.exp(-0.5 * (c / w) ** 2), np.exp(-0.5 * ((1.0 - c) / w) ** 2)
        low = np.minimum(g0, g1)
        high = np.where((c >= 0.0) & (c <= 1.0), 1.0, np.maximum(g0, g1))
        out[..., pul] = (np.exp(-0.5 * ((tt - c) / w) ** 2) - low) / (high - low)
    known = sig | pul | (kind == FLAT)
    if not known.all():
        raise ValueError(f"unknown shape kind(s): {np.unique(kind[~known]).tolist()}")
    return out


@dataclass(frozen=True)
class Shapes:
    """A set of G shapes: ``kind`` (int8 codes), ``centre`` and ``scale`` (logistic width or pulse sd), each (G,).

    A flat shape ignores its centre and scale (stored as NaN by :meth:`flat`).
    """

    kind: np.ndarray
    centre: np.ndarray
    scale: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "kind", np.atleast_1d(np.asarray(self.kind, dtype=np.int8)))
        object.__setattr__(self, "centre", np.atleast_1d(np.asarray(self.centre, dtype=float)))
        object.__setattr__(self, "scale", np.atleast_1d(np.asarray(self.scale, dtype=float)))
        if not self.kind.shape == self.centre.shape == self.scale.shape or self.kind.ndim != 1:
            raise ValueError("kind, centre and scale must be one-dimensional arrays of one length")

    def __len__(self) -> int:
        return self.kind.size

    def __getitem__(self, index) -> "Shapes":
        return Shapes(self.kind[index], self.centre[index], self.scale[index])

    def phi(self, t) -> np.ndarray:
        """Shape values at the times ``t``, shape ``t.shape + (G,)`` (see :func:`phi`)."""
        return phi(self.kind, self.centre, self.scale, t)

    @staticmethod
    def flat(n: int) -> "Shapes":
        return Shapes(np.full(n, FLAT, dtype=np.int8), np.full(n, np.nan), np.full(n, np.nan))

    @staticmethod
    def concat(parts) -> "Shapes":
        parts = list(parts)
        return Shapes(np.concatenate([p.kind for p in parts]), np.concatenate([p.centre for p in parts]),
                      np.concatenate([p.scale for p in parts]))


@dataclass(frozen=True)
class Genes:
    """A set of G genes with log-rate eta(t) = a + b phi(t): ``a`` and ``b`` of shape (G,) and their shapes."""

    a: np.ndarray
    b: np.ndarray
    shape: Shapes

    def __post_init__(self):
        object.__setattr__(self, "a", np.atleast_1d(np.asarray(self.a, dtype=float)))
        object.__setattr__(self, "b", np.atleast_1d(np.asarray(self.b, dtype=float)))
        if not self.a.shape == self.b.shape == self.shape.kind.shape:
            raise ValueError("a, b and the shapes must have one length")

    def __len__(self) -> int:
        return self.a.size

    def __getitem__(self, index) -> "Genes":
        return Genes(self.a[index], self.b[index], self.shape[index])

    def eta(self, t) -> np.ndarray:
        """The noise-free log-rate a + b phi(t), shape ``t.shape + (G,)``."""
        return self.a + self.b * self.shape.phi(t)


# ----------------------------------------------------------------------------
# Draws of shapes (the only functions that use a generator)
# ----------------------------------------------------------------------------


def _between(u: np.ndarray, bounds) -> np.ndarray:
    low, high = bounds
    return low + (high - low) * u


def draw_ordering_shapes(rng: np.random.Generator, n: int) -> Shapes:
    """n ordering-type shapes (``sim.leadlag_dgp``): a sigmoid with probability 0.6 (increasing or decreasing with
    probability 1/2 each; centre ~ U(0.05, 0.95), width ~ U(0.03, 0.15)) or a pulse with probability 0.4
    (centre ~ U(0.10, 0.90), sd ~ U(0.03, 0.15)).

    Each shape takes four uniforms in the order kind, direction, centre, scale, shape after shape (the direction of
    a pulse is drawn and not used), so the first k shapes of a draw of n do not depend on n.
    """
    u = rng.random((int(n), 4))
    law = ORDERING_SHAPE
    sigmoid = u[:, 0] < law["p_sigmoid"]
    kind = np.where(sigmoid, np.where(u[:, 1] < law["p_increasing"], SIGMOID_UP, SIGMOID_DOWN), PULSE)
    centre = np.where(sigmoid, _between(u[:, 2], law["sigmoid_centre"]), _between(u[:, 2], law["pulse_centre"]))
    scale = np.where(sigmoid, _between(u[:, 3], law["sigmoid_width"]), _between(u[:, 3], law["pulse_sd"]))
    return Shapes(kind, centre, scale)


def draw_tf_shapes(rng: np.random.Generator, n: int, profile: str) -> Shapes:
    """n focal TF profiles (``sim.leadlag_mechanisms``): ``profile`` 'sigmoid' is an increasing sigmoid with
    centre ~ U(0.30, 0.60) and width ~ U(0.05, 0.10), 'pulse' a pulse with centre ~ U(0.30, 0.60) and
    sd ~ U(0.05, 0.10).  Two uniforms per shape, in the order centre, scale."""
    law = TF_PROFILE[profile]
    u = rng.random((int(n), 2))
    return Shapes(np.full(int(n), law["kind"]), _between(u[:, 0], law["centre"]), _between(u[:, 1], law["scale"]))


def draw_m10_tf_shapes(rng: np.random.Generator, n: int) -> Shapes:
    """n TF shapes of the global-test design (``sim.leadlag_m10``): an increasing sigmoid or a pulse with
    probabilities 0.6 and 0.4, centre ~ U(0.20, 0.60), width or sd ~ U(0.05, 0.10).  Three uniforms per shape, in
    the order kind, centre, scale."""
    u = rng.random((int(n), 3))
    kind = np.where(u[:, 0] < M10_TF["p_sigmoid"], SIGMOID_UP, PULSE)
    return Shapes(kind, _between(u[:, 1], M10_TF["centre"]), _between(u[:, 2], M10_TF["scale"]))


def draw_late_shapes(rng: np.random.Generator, n: int) -> Shapes:
    """n late targets of the cell H0_late (``sim.leadlag_m10``): increasing sigmoids with centre ~ U(0.60, 0.90)
    and the ordering-type width ~ U(0.03, 0.15).  Two uniforms per shape, in the order centre, width."""
    u = rng.random((int(n), 2))
    return Shapes(np.full(int(n), SIGMOID_UP), _between(u[:, 0], LATE_SIGMOID["centre"]),
                  _between(u[:, 1], LATE_SIGMOID["width"]))


# ----------------------------------------------------------------------------
# The eleven mechanisms
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Mechanism:
    """One focal mechanism of ``sim.leadlag_mechanisms``.

    ``kind``: 'flat', 'ident', 'affine' (M_aff and the delays), 'hill', 'kinetic' or 'unrelated'.
    ``lag``: the delay inside the formula (delta of a delay, the mean delay 1/g of a kinetic link, else 0).
    ``K``: the Hill constant (0.2 or 0.8; 0.5 inside the kinetic integral), else None.
    ``link``: how the target's parameters enter its log-rate ('affine': a + b drive; 'floor':
    a + log(c + (1 - c) drive)); ``calibrated``: the target parameter that the calibration solves for the R2
    ('b', 'c', or None for M_flat, which has b = 0, and M_ident, which copies the TF).
    ``coef_x``, ``coef_y``: the coefficients of the two genes' log-rates on (eps_i, eps'_i), both N(0, 0.3^2).
    ``donor_effects``: False for M_flat (gamma_dX = gamma_dY = 0).
    ``true_delay`` and ``regulation``: the mechanism truth; M_unrel has no delay (NaN).
    """

    name: str
    kind: str
    lag: float
    K: float | None
    link: str
    calibrated: str | None
    coef_x: tuple[float, float]
    coef_y: tuple[float, float]
    donor_effects: bool
    true_delay: float
    regulation: bool


def coupling(d: float) -> float:
    """The coefficient 0.5 exp(-d / 0.02) of eps_i in a coupled target's log-rate (d = 0, delta or 1/g)."""
    return COUPLING * math.exp(-d / COUPLING_SCALE)


def _mechanisms() -> dict[str, Mechanism]:
    x = (1.0, 0.0)                                           # eta_X = a_X + b_X phi_X + eps_i
    rows = [
        Mechanism("M_flat", "flat", 0.0, None, "affine", None, x, (COUPLING, 0.0), False, 0.0, False),
        Mechanism("M_ident", "ident", 0.0, None, "affine", None, x, (COUPLING, math.sqrt(0.75)), True, 0.0, True),
        Mechanism("M_aff", "affine", 0.0, None, "affine", "b", x, (coupling(0.0), 0.0), True, 0.0, True),
        Mechanism("M_hill02", "hill", 0.0, 0.2, "floor", "c", x, (coupling(0.0), 0.0), True, 0.0, True),
        Mechanism("M_hill08", "hill", 0.0, 0.8, "floor", "c", x, (coupling(0.0), 0.0), True, 0.0, True),
    ]
    for token, delta in (("002", 0.02), ("005", 0.05), ("010", 0.10)):
        rows.append(Mechanism(f"M_del{token}", "affine", delta, None, "affine", "b", x, (coupling(delta), 0.0),
                              True, delta, True))
    for token, mean_delay in (("002", 0.02), ("005", 0.05)):
        rows.append(Mechanism(f"M_kin{token}", "kinetic", mean_delay, KINETIC_K, "floor", "c", x,
                              (coupling(mean_delay), 0.0), True, mean_delay, True))
    rows.append(Mechanism("M_unrel", "unrelated", 0.0, None, "affine", "b", x, (0.0, 0.0), True, math.nan, False))
    return {m.name: m for m in rows}


MECHANISMS: dict[str, Mechanism] = _mechanisms()
MECHANISM_NAMES = tuple(MECHANISMS)


def mechanism(name) -> Mechanism:
    """The mechanism of that name (a :class:`Mechanism` is returned as it is)."""
    return name if isinstance(name, Mechanism) else MECHANISMS[name]


def fluctuation_sd(coef) -> np.ndarray:
    """The sd of a gene's cell fluctuation coef[0] eps + coef[1] eps': 0.3 times the norm of the coefficients
    (last axis of ``coef``)."""
    c = np.asarray(coef, dtype=float)
    return SIGMA_EPS * np.sqrt(np.sum(c * c, axis=-1))


def z_x(tf: Genes, t) -> np.ndarray:
    """z_X(t): the noise-free TF rate exp(a_X + b_X phi_X(t)) rescaled to [0, 1] over t in [0, 1].

    phi_X takes both 0 and 1 on [0, 1], so for b_X > 0 this is (exp(b_X phi_X) - 1) / (exp(b_X) - 1); at b_X = 0
    the rate is constant and the limit phi_X is returned.  b_X must not be negative.  Shape ``t.shape + (P,)``.
    """
    if np.any(tf.b < 0):
        raise ValueError("z_x needs b_X >= 0")
    p = tf.shape.phi(t)
    pos = tf.b > 0
    b = np.where(pos, tf.b, 1.0)
    return np.where(pos, np.expm1(b * p) / np.expm1(b), p)


def hill(z, K: float) -> np.ndarray:
    """h_K(z) = z^4 / (K^4 + z^4)."""
    z4 = np.asarray(z, dtype=float) ** HILL_POWER
    return z4 / (K ** HILL_POWER + z4)


KINETIC_PANELS = 800            # panels of width 1/800 per unit time
KINETIC_NODES = 8               # Gauss-Legendre nodes per panel


def kinetic_response(tf: Genes, t, mean_delay: float, K: float = KINETIC_K) -> np.ndarray:
    """y(t) = int_0^inf g exp(-g l) h_K(z_X(t - l)) dl, with g = 1 / ``mean_delay``; shape ``t.shape + (P,)``.

    z_X is constant below time 0, so y(t) = exp(-g t) h_K(z_X(0)) + int_0^t g exp(-g (t - s)) h_K(z_X(s)) ds for
    t >= 0 and y(t) = h_K(z_X(0)) for t < 0.  The integral is a deterministic quadrature: 8-node Gauss-Legendre on
    panels of width 1/800 from 0 upwards, accumulated by the exact recursion
    y(e_{j+1}) = exp(-g / 800) y(e_j) + (panel integral), and one more 8-node rule from the last panel edge below t
    to t itself, so no value is interpolated.  Accuracy: for the shapes of the keys (width or sd >= 0.03,
    b_X <= 10, mean delay 0.02 or 0.05) the result changes by less than 1e-14 when the panels are made eight times
    narrower, and it agrees with ``scipy.integrate.quad`` to 1e-9 (the tolerance of the test).
    """
    g = 1.0 / float(mean_delay)
    tt = np.maximum(np.asarray(t, dtype=float), 0.0)
    x, w = np.polynomial.legendre.leggauss(KINETIC_NODES)
    half = 0.5 * (x + 1.0)                                       # nodes on (0, 1)
    d = 1.0 / KINETIC_PANELS
    n_pan = max(1, int(math.ceil(float(tt.max(initial=0.0)) * KINETIC_PANELS)))
    edges = np.arange(n_pan + 1) * d

    def drive(s):
        return hill(z_x(tf, s), K)

    s = edges[:-1, None] + half * d                              # (panels, nodes)
    weight = 0.5 * d * w * g * np.exp(-g * (edges[1:, None] - s))
    panel = np.einsum("jq,jqp->jp", weight, drive(s))            # (panels, P)
    grid = np.empty((n_pan + 1, len(tf)))
    grid[0] = drive(np.zeros(1))[0]
    decay = math.exp(-g * d)
    for j in range(n_pan):
        grid[j + 1] = decay * grid[j] + panel[j]
    j = np.minimum((tt * KINETIC_PANELS).astype(np.int64), n_pan - 1)
    rest = tt - edges[j]                                         # in [0, d]
    s = edges[j][..., None] + half * rest[..., None]             # t.shape + (nodes,)
    weight = 0.5 * rest[..., None] * w * g * np.exp(-g * (tt[..., None] - s))
    return np.exp(-g * rest)[..., None] * grid[j] + np.einsum("...q,...qp->...p", weight, drive(s))


def target_drive(mech, tf: Genes, t, shape_y: Shapes | None = None) -> np.ndarray:
    """The mechanism's function of the TF that drives the target, in [0, 1]; shape ``t.shape + (P,)``.

    M_flat: 0.  M_ident and M_aff: phi_X(t).  Delays: phi_X(t - delta).  Hill links: h_K(z_X(t)).  Kinetics:
    y(t) of :func:`kinetic_response`.  M_unrel: the target's own shape phi_Y(t) (``shape_y``, an ordering-type
    shape that does not depend on the TF).
    """
    m = mechanism(mech)
    t = np.asarray(t, dtype=float)
    if m.kind == "flat":
        return np.zeros(t.shape + (len(tf),))
    if m.kind in ("ident", "affine"):
        return tf.shape.phi(t - m.lag)
    if m.kind == "hill":
        return hill(z_x(tf, t), m.K)
    if m.kind == "kinetic":
        return kinetic_response(tf, t, m.lag, m.K)
    if shape_y is None:
        raise ValueError("M_unrel needs the target's own shape (shape_y)")
    if len(shape_y) != len(tf):
        raise ValueError("shape_y must hold one shape per pair")
    return shape_y.phi(t)


def link_eta(link: str, a, amp, drive) -> np.ndarray:
    """The noise-free log-rate of a gene from its drive in [0, 1]: 'affine' a + amp * drive (amp = b), 'floor'
    a + log(amp + (1 - amp) * drive) (amp = the floor c, i.e. rate exp(a) (c + (1 - c) drive))."""
    a, amp, drive = np.asarray(a, dtype=float), np.asarray(amp, dtype=float), np.asarray(drive, dtype=float)
    if link == "affine":
        return a + amp * drive
    if link == "floor":
        return a + np.log(amp + (1.0 - amp) * drive)
    raise ValueError(f"unknown link {link!r}")


def focal_eta(mech, tf: Genes, t, a_y=None, amp_y=None, shape_y: Shapes | None = None
              ) -> tuple[np.ndarray, np.ndarray]:
    """Noise-free log-rates (eta_X, eta_Y) of P focal pairs at the times ``t``, each of shape ``t.shape + (P,)``.

    ``tf`` holds the P TFs; ``a_y`` and ``amp_y`` (b_Y, or the floor c_Y of a Hill or kinetic link) the targets'
    parameters, each (P,).  M_ident copies the TF (``a_y`` and ``amp_y`` are not read); M_flat has b = 0 for both
    genes (``amp_y`` is not read, and ``tf.b`` must be 0).  The cell fluctuations ``coef_x`` and ``coef_y`` of the
    mechanism are not included.
    """
    m = mechanism(mech)
    eta_x = tf.eta(t)
    if m.kind == "ident":
        return eta_x, eta_x.copy()
    if m.kind == "flat":
        if np.any(tf.b != 0):
            raise ValueError("an M_flat TF has b = 0")
        return eta_x, np.broadcast_to(np.asarray(a_y, dtype=float), eta_x.shape).copy()
    return eta_x, link_eta(m.link, a_y, amp_y, target_drive(m, tf, t, shape_y))
