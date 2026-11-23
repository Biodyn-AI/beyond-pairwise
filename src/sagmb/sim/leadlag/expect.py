"""Exact expectations of x = log1p(1e4 Y / lib) under the count law of the lead-lag simulation, and the calibration.

Keys: ``sim.leadlag_truth`` (first paragraph: the truth curve m*_g(u*) = E[x | u*] at donor effect 0, over the count
law, the cell fluctuation and the library law at u*; the r_res truth) and ``sim.leadlag_dgp`` (calibration of
(a_g, b_g) to a detection and a population R2); ``sim.leadlag_mechanisms`` (the same calibration for a focal
target's b_Y or floor c_Y); ``sim.leadlag_ofat`` item 7 (extra zeros); ``leadlag.curves`` (x and the 400 bins).

The count law is Y ~ NB(mean lib exp(eta + fluctuation), size 5), with extra zeros of probability ``zero_prob`` in
the zero-inflated design; the fluctuation of a gene is ``coef[0] eps + coef[1] eps'`` with eps, eps' independent
N(0, 0.3^2) (``sagmb.sim.leadlag.shapes``); the library law at a time point is a set of equal-probability classes,
each with one library value (the caller builds them: one set for every point, or one set per point).

Three layers, each tested against the one before it:

1. The definition (:func:`direct_moments`): the NB pmf summed up to its 1 - 1e-10 quantile.
2. A table of E[x | mean count, lib] and E[x^2 | mean count, lib] (:func:`moments`): the nodes are the full
   expectations, from the identities log w = int (e^-v - e^-vw) / v dv and
   log^2 w = 2 int log(v) (e^-vw - e^-v) / v dv - 2 gamma log w (w = 1 + s Y, s = 1e4 / lib), whose expectation
   over Y needs only the NB generating function; in the variable log v the integrand is analytic in a strip of
   half-width pi/2 and the trapezoid rule of step 0.25 has an error near 1e-17.  The grid is uniform in
   (log lib, log mean count), steps 0.05 and 0.025, for libraries from 10 to 1e7 and mean counts from 9e-9 to
   1e13, and values between nodes are 6-point Lagrange interpolations (measured error below 3e-11 for E[x] and
   2e-10 for E[x^2] over the whole grid).  A node differs from the truncated sum of layer 1 only by the mass
   beyond the 1 - 1e-10 quantile, at most 1e-10 times the largest x^2 (measured: the table exceeds the direct sum
   by at most 3e-9 for E[x] and 5e-8 for E[x^2] up to a mean count of 3e6).  Below the first node both moments
   are proportional to the mean count; above the last x shifts by the log of the ratio of the means.
3. Per library law (:class:`LibraryLaw`), the class means of the two moments and of P(Y > 0) as functions of the
   log-rate, one row per set of classes, on a grid of step 0.025 with the same interpolation (measured error of a
   row against the nodes' identities: 4e-12 for E[x], 3e-11 for E[x^2], 6e-13 for P(Y > 0)).  The truth curves,
   the population R2 and the bisection of the calibration read these rows, so a truth curve of one gene costs
   microseconds.  The reported detection (:func:`detection`) is the closed form, not the row table.

The truths that the simulation reports are those of layers 2 and 3 (:func:`truth_curve`, :func:`moments_curve`,
:func:`class_moments`, :func:`cross_moment`, :func:`moments`); :func:`direct_moments` is their reference.

The fluctuation is integrated by 8-node Gauss-Hermite quadrature: a gene's own moments over its total fluctuation,
one normal variable of sd 0.3 |coef| (so the M_ident target, whose total fluctuation has the TF's sd, has the TF's
curve to rounding); the cross-moment of a pair over eps and, where a gene depends on it, eps' (given both, the two
counts are independent).

Time points.  Curve functions take the log-rate ``eta`` at T time points on axis 0 and a set of genes on the last
axis.  The standard points are :data:`U_STAR`: u* = 0, the 400 bin centres, u* = 1; population averages (detection,
R2, r_res) use :data:`U_WEIGHT`, equal weights on the 400 centres and none on the two ends.  For another T the
default weights are equal.  The map from u* to a gene's time (tau = G^-1(u*), or u* itself for the focal genes of a
mimic design) is applied by the caller when it evaluates the shapes; :func:`calibrate_genes` and
:func:`calibrate_targets` take the times as an argument.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit
from scipy import stats

from . import shapes

SIZE = 5                         # NB size (sim.leadlag_dgp)
CP10K = 1e4                      # x = log1p(1e4 Y / lib) (leadlag.curves)
TAIL = 1e-10                     # the pmf is summed up to its 1 - 1e-10 quantile (sim.leadlag_truth)
GH_ORDER = 8                     # Gauss-Hermite nodes per normal variable
N_BINS = 400                     # bins of u (leadlag.curves, leadlag.temporal_r2)
N_CLASSES = 20                   # equal-probability library classes
ZERO_INFLATION = 0.1             # extra zeros of the zero-inflated design (sim.leadlag_ofat, item 7)
TOLERANCE = 0.002                # of |R2 - r| and |detection - p| (sim.leadlag_dgp)
R2_FLAT = 0.01                   # a gene with a target R2 below this is flat (sim.leadlag_dgp)

AMP_STEPS = 20                   # bisection steps of b on [0, 10] (or of the floor c on [0.05, 1))
A_MIN, A_MAX = -40.0, 10.0       # bracket of the inner bisection for a
A_STEPS = 60
B_RANGE = shapes.B_RANGE
FLOOR_RANGE = shapes.FLOOR_RANGE
AFFINE, FLOOR = 0, 1
LINKS = {"affine": AFFINE, "floor": FLOOR}

BIN_CENTRES = (np.arange(N_BINS) + 0.5) / N_BINS
U_STAR = np.concatenate([[0.0], BIN_CENTRES, [1.0]])
U_WEIGHT = np.concatenate([[0.0], np.full(N_BINS, 1.0 / N_BINS), [0.0]])

# Grids of the tables.
LIB_MIN, LIB_MAX = 10.0, 1e7
_H_LAM = 0.05
_LAM0 = math.log(LIB_MIN)
_N_LAM = int(math.ceil((math.log(LIB_MAX) - _LAM0) / _H_LAM)) + 1
_H_ELL = 0.025
_ELL0 = -18.5                                    # mean count 9e-9
_N_ELL = int(round((30.0 - _ELL0) / _H_ELL)) + 1
_ELL1 = _ELL0 + (_N_ELL - 1) * _H_ELL            # mean count 1e13
_H_ETA = 0.025
_ETA0 = -30.0
_N_ETA = int(round((22.0 - _ETA0) / _H_ETA)) + 1
_ETA1 = _ETA0 + (_N_ETA - 1) * _H_ETA
_INV_H_LAM, _INV_H_ELL, _INV_H_ETA = 1.0 / _H_LAM, 1.0 / _H_ELL, 1.0 / _H_ETA

# Trapezoid nodes in w = log v of the two integral identities.
_H_W = 0.25
_W = np.arange(int(round(-84.0 / _H_W)), int(round(3.75 / _H_W)) + 1) * _H_W
_EXP_W = np.exp(_W)
_DAMP_W = np.exp(-_EXP_W)
_W_CUT = 43.0                                    # the integrand is below 1e-18 of its mass beyond this
_EULER = float(np.euler_gamma)


def gauss_hermite(n: int = GH_ORDER) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights of the n-node Gauss-Hermite rule for a standard normal variable (weights sum to 1)."""
    z, w = np.polynomial.hermite_e.hermegauss(n)
    return z, w / math.sqrt(2.0 * math.pi)


_GH_Z, _GH_W = gauss_hermite(GH_ORDER)


def u_weight(n_points: int) -> np.ndarray:
    """Default weights of a population average over ``n_points`` time points: :data:`U_WEIGHT` for the 402
    standard points, equal weights otherwise."""
    if n_points == U_STAR.size:
        return U_WEIGHT.copy()
    return np.full(n_points, 1.0 / n_points)


def _weights(weight, n_points: int) -> np.ndarray:
    w = u_weight(n_points) if weight is None else np.asarray(weight, dtype=float)
    if w.shape != (n_points,) or np.any(w < 0) or not w.sum() > 0:
        raise ValueError("weights must be non-negative, one per time point, with a positive sum")
    return w / w.sum()


# ----------------------------------------------------------------------------
# Layer 1: the definition
# ----------------------------------------------------------------------------


def zero_probability(mu) -> np.ndarray:
    """P(Y = 0) = (5 / (5 + mu))^5 of the NB(mean mu, size 5) law (closed form)."""
    return (SIZE / (SIZE + np.asarray(mu, dtype=float))) ** SIZE


def direct_moments(mu, lib, zero_prob: float = 0.0, tail: float = TAIL) -> tuple[np.ndarray, np.ndarray]:
    """E[x] and E[x^2] of x = log1p(1e4 Y / lib), Y ~ NB(mean mu, size 5), by the sum of the pmf from 0 up to its
    1 - ``tail`` quantile (``sim.leadlag_truth``); with extra zeros of probability ``zero_prob`` both are
    multiplied by 1 - zero_prob.  ``mu`` and ``lib`` broadcast; one sum per element (slow for a large mean)."""
    mu, lib = np.broadcast_arrays(np.asarray(mu, dtype=float), np.asarray(lib, dtype=float))
    m, m2 = np.empty(mu.shape), np.empty(mu.shape)
    for i in np.ndindex(mu.shape):
        p = SIZE / (SIZE + mu[i])
        y = np.arange(int(stats.nbinom.ppf(1.0 - tail, SIZE, p)) + 1.0)
        pmf = stats.nbinom.pmf(y, SIZE, p)
        x = np.log1p(CP10K * y / lib[i])
        m[i], m2[i] = pmf @ x, pmf @ (x * x)
    keep = 1.0 - zero_prob
    return keep * m, keep * m2


# ----------------------------------------------------------------------------
# Layer 2: the table of E[x | mean count, lib] and E[x^2 | mean count, lib]
# ----------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _nonzero(mu):
    """1 - (5 / (5 + mu))^5 without cancellation at a small mean."""
    u = mu / SIZE
    q = 1.0 / (1.0 + u)
    return u * q * (1.0 + q * (1.0 + q * (1.0 + q * (1.0 + q))))


@njit(cache=True, nogil=True)
def _integral_grid(lam, ell, f1, f2):
    """Full expectations E[x] and E[x^2] on the grid lam (log lib) x ell (log mean count), by the trapezoid rule
    in w = log v: E[x] = int exp(-e^w) (1 - M) dw and E[x^2] = -2 int w exp(-e^w) (1 - M) dw - 2 gamma E[x], with
    M = (1 + (mu / 5) (1 - exp(-s e^w)))^-5 the NB generating function at exp(-s e^w), s = 1e4 / lib."""
    n_w = _W.size
    grow = np.empty(n_w)
    for i in range(lam.size):
        s = CP10K * math.exp(-lam[i])
        log_s = math.log(s)
        for j in range(n_w):
            grow[j] = -math.expm1(-s * _EXP_W[j])
        for n in range(ell.size):
            cut = -_W_CUT - max(0.0, ell[n] + log_s)
            j0 = max(0, int(math.floor((cut - _W[0]) / _H_W)))
            mu = math.exp(ell[n])
            a1 = 0.0
            a2 = 0.0
            for j in range(j0, n_w):
                t = _DAMP_W[j] * _nonzero(mu * grow[j])
                a1 += t
                a2 += _W[j] * t
            f1[i, n] = _H_W * a1
            f2[i, n] = -2.0 * _H_W * a2 - 2.0 * _EULER * _H_W * a1


def integral_moments(mu, lib) -> tuple[np.ndarray, np.ndarray]:
    """The full expectations E[x] and E[x^2] at given points, by the integral identities of the table nodes (no
    interpolation, no truncation of the count law); ``mu`` > 0 and ``lib`` broadcast."""
    mu, lib = np.broadcast_arrays(np.asarray(mu, dtype=float), np.asarray(lib, dtype=float))
    m, m2 = np.empty(mu.size), np.empty(mu.size)
    a, b = np.empty((1, 1)), np.empty((1, 1))
    for i, (u, v) in enumerate(zip(mu.ravel(), lib.ravel())):
        _integral_grid(np.array([math.log(v)]), np.array([math.log(u)]), a, b)
        m[i], m2[i] = a[0, 0], b[0, 0]
    return m.reshape(mu.shape), m2.reshape(mu.shape)


@lru_cache(maxsize=1)
def table() -> tuple[np.ndarray, np.ndarray]:
    """The two tables, shape (log lib nodes, log mean nodes); built once per process (about 0.3 s)."""
    f1, f2 = np.empty((_N_LAM, _N_ELL)), np.empty((_N_LAM, _N_ELL))
    _integral_grid(_LAM0 + _H_LAM * np.arange(_N_LAM), _ELL0 + _H_ELL * np.arange(_N_ELL), f1, f2)
    return f1, f2


@njit(cache=True, nogil=True)
def _lag6(t):
    """Lagrange weights of the six nodes -2, -1, 0, 1, 2, 3 at the position t."""
    a = t + 2.0
    b = t + 1.0
    d = t - 1.0
    e = t - 2.0
    f = t - 3.0
    return (b * t * d * e * f * (-1.0 / 120.0), a * t * d * e * f * (1.0 / 24.0), a * b * d * e * f * (-1.0 / 12.0),
            a * b * t * e * f * (1.0 / 12.0), a * b * t * d * f * (-1.0 / 24.0), a * b * t * d * e * (1.0 / 120.0))


@njit(cache=True, nogil=True)
def _stencil(pos, n):
    """First node and weights of the 6-point stencil around the grid position ``pos`` (clamped into the grid)."""
    p = min(max(pos, 0.0), n - 1.0)
    i = min(max(int(p), 2), n - 4)
    return i - 2, _lag6(p - i)


@njit(cache=True, nogil=True)
def _beyond(a, b, ell):
    """The two moments at log mean count ``ell`` from their values (a, b) at the nearest node of the grid."""
    if ell < _ELL0:                              # both moments are proportional to a small mean count
        s = math.exp(ell - _ELL0)
        return a * s, b * s
    if ell > _ELL1:                              # x shifts by the log of the ratio of the means
        d = ell - _ELL1
        return a + d, b + 2.0 * d * a + d * d
    return a, b


@njit(cache=True, nogil=True)
def _look(f1, f2, i0, wl, ell):
    """E[x] and E[x^2] at log mean count ``ell``, for the log-lib stencil (i0, wl)."""
    j0, we = _stencil((ell - _ELL0) * _INV_H_ELL, _N_ELL)
    a = 0.0
    b = 0.0
    for r in range(6):
        ra = 0.0
        rb = 0.0
        for c in range(6):
            ra += we[c] * f1[i0 + r, j0 + c]
            rb += we[c] * f2[i0 + r, j0 + c]
        a += wl[r] * ra
        b += wl[r] * rb
    return _beyond(a, b, ell)


@njit(cache=True, nogil=True)
def _look_1d(c1, c2, ell):
    """As :func:`_look`, on the two tables already interpolated to one library value."""
    j0, we = _stencil((ell - _ELL0) * _INV_H_ELL, _N_ELL)
    a = 0.0
    b = 0.0
    for c in range(6):
        a += we[c] * c1[j0 + c]
        b += we[c] * c2[j0 + c]
    return _beyond(a, b, ell)


@njit(cache=True, nogil=True)
def _look_points(f1, f2, mu, lib, o1, o2):
    for p in range(mu.size):
        if mu[p] <= 0.0:
            o1[p] = 0.0
            o2[p] = 0.0
        else:
            i0, wl = _stencil((math.log(lib[p]) - _LAM0) * _INV_H_LAM, _N_LAM)
            o1[p], o2[p] = _look(f1, f2, i0, wl, math.log(mu[p]))


def _check_lib(lib: np.ndarray) -> None:
    if not np.all(np.isfinite(lib)) or np.any(lib < LIB_MIN) or np.any(lib > LIB_MAX):
        raise ValueError(f"library values must lie in [{LIB_MIN:g}, {LIB_MAX:g}]")


def moments(mu, lib, zero_prob: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """E[x] and E[x^2] of x = log1p(1e4 Y / lib), Y ~ NB(mean mu, size 5), from the table (any mu >= 0, lib in
    [10, 1e7]); with extra zeros both are multiplied by 1 - zero_prob.  ``mu`` and ``lib`` broadcast, so this also
    gives the cell expectations E[x_i] of a dataset from its cell means and libraries."""
    mu, lib = np.broadcast_arrays(np.asarray(mu, dtype=float), np.asarray(lib, dtype=float))
    if np.any(mu < 0) or not np.all(np.isfinite(mu)):
        raise ValueError("mean counts must be finite and non-negative")
    _check_lib(lib)
    f1, f2 = table()
    o1, o2 = np.empty(mu.size), np.empty(mu.size)
    _look_points(f1, f2, np.ascontiguousarray(mu).ravel(), np.ascontiguousarray(lib).ravel(), o1, o2)
    keep = 1.0 - zero_prob
    return keep * o1.reshape(mu.shape), keep * o2.reshape(mu.shape)


# ----------------------------------------------------------------------------
# Layer 3: a library law and its row tables
# ----------------------------------------------------------------------------


def normal_library_classes(mean_log, sd_log: float, n_classes: int = N_CLASSES) -> np.ndarray:
    """Equal-probability classes of a log-normal library law, log lib ~ N(mean_log, sd_log^2): each class is
    represented by exp of the conditional mean of log lib in the class, in closed form,
    mean_log + sd_log K (pdf(z_{k-1}) - pdf(z_k)) with z_k the k/K normal quantile.  ``mean_log`` may be an array
    (one law per time point); the classes are on the last axis."""
    z = stats.norm.ppf(np.arange(n_classes + 1) / n_classes)
    pdf = stats.norm.pdf(z)                                   # 0 at the two infinite ends
    return np.exp(np.asarray(mean_log, dtype=float)[..., None] + sd_log * n_classes * (pdf[:-1] - pdf[1:]))


@njit(cache=True, nogil=True)
def _row_tables(f1, f2, lib, tm, tm2, td):
    """Class means of E[x], E[x^2] and P(Y > 0) at the rates exp(eta_n), one row per row of ``lib``."""
    n_rows, n_k = lib.shape
    c1 = np.empty(_N_ELL)
    c2 = np.empty(_N_ELL)
    for r in range(n_rows):
        for n in range(_N_ETA):
            tm[r, n] = 0.0
            tm2[r, n] = 0.0
            td[r, n] = 0.0
        for k in range(n_k):
            lam = math.log(lib[r, k])
            i0, wl = _stencil((lam - _LAM0) * _INV_H_LAM, _N_LAM)
            for n in range(_N_ELL):                  # the tables at this library value
                a = 0.0
                b = 0.0
                for q in range(6):
                    a += wl[q] * f1[i0 + q, n]
                    b += wl[q] * f2[i0 + q, n]
                c1[n] = a
                c2[n] = b
            for n in range(_N_ETA):
                eta = _ETA0 + n * _H_ETA
                a, b = _look_1d(c1, c2, eta + lam)
                tm[r, n] += a
                tm2[r, n] += b
                td[r, n] += _nonzero(lib[r, k] * math.exp(eta))
        for n in range(_N_ETA):
            tm[r, n] /= n_k
            tm2[r, n] /= n_k
            td[r, n] /= n_k


class LibraryLaw:
    """The library law of a design at the time points, and whether the counts carry extra zeros.

    ``lib``: shape (K,), one set of K equal-probability classes at every time point (the core law), or (T, K), one
    set per time point (a law that depends on u*).  ``zero_prob``: the probability of an extra zero.
    """

    def __init__(self, lib, zero_prob: float = 0.0):
        lib = np.array(lib, dtype=float)
        if lib.ndim not in (1, 2) or lib.size == 0:
            raise ValueError("lib must have shape (K,) or (T, K)")
        _check_lib(lib)
        if not 0.0 <= zero_prob < 1.0:
            raise ValueError("zero_prob must be in [0, 1)")
        self.per_point = lib.ndim == 2
        self.lib = np.ascontiguousarray(lib if lib.ndim == 2 else lib[None, :])
        self.zero_prob = float(zero_prob)
        self._tables = None

    @property
    def n_classes(self) -> int:
        return self.lib.shape[1]

    def rows(self, n_points: int) -> np.ndarray:
        """The row of ``lib`` (and of the row tables) of each of ``n_points`` time points."""
        if not self.per_point:
            return np.zeros(n_points, dtype=np.int64)
        if n_points != self.lib.shape[0]:
            raise ValueError(f"the law has {self.lib.shape[0]} time points, the curve {n_points}")
        return np.arange(n_points, dtype=np.int64)

    def class_lib(self, n_points: int) -> np.ndarray:
        """The class libraries at each time point, shape (T, K)."""
        return self.lib[self.rows(n_points)]

    def tables(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Row tables (rows, log-rate nodes) of the class means of E[x], E[x^2] and P(Y > 0), before extra zeros."""
        if self._tables is None:
            shape = (self.lib.shape[0], _N_ETA)
            tm, tm2, td = np.empty(shape), np.empty(shape), np.empty(shape)
            _row_tables(*table(), self.lib, tm, tm2, td)
            self._tables = (tm, tm2, td)
        return self._tables


@njit(cache=True, nogil=True)
def _row_detect(td, r, eta):
    if eta < _ETA0:
        return td[r, 0] * math.exp(eta - _ETA0)
    if eta > _ETA1:
        return 1.0 - (1.0 - td[r, _N_ETA - 1]) * math.exp(-SIZE * (eta - _ETA1))
    j, w = _stencil((eta - _ETA0) * _INV_H_ETA, _N_ETA)
    return (w[0] * td[r, j] + w[1] * td[r, j + 1] + w[2] * td[r, j + 2] + w[3] * td[r, j + 3]
            + w[4] * td[r, j + 4] + w[5] * td[r, j + 5])


@njit(cache=True, nogil=True)
def _row_moments(tm, tm2, r, eta):
    j, w = _stencil((eta - _ETA0) * _INV_H_ETA, _N_ETA)
    a = 0.0
    b = 0.0
    for c in range(6):
        a += w[c] * tm[r, j + c]
        b += w[c] * tm2[r, j + c]
    if eta < _ETA0:
        s = math.exp(eta - _ETA0)
        return a * s, b * s
    if eta > _ETA1:
        d = eta - _ETA1
        return a + d, b + 2.0 * d * a + d * d
    return a, b


@njit(cache=True, nogil=True)
def _point_moments(tm, tm2, r, eta, sd):
    """E[x] and E[x^2] at one time point: the row tables averaged over the gene's fluctuation of sd ``sd``."""
    if sd == 0.0:
        return _row_moments(tm, tm2, r, eta)
    a = 0.0
    b = 0.0
    for j in range(GH_ORDER):
        x, y = _row_moments(tm, tm2, r, eta + sd * _GH_Z[j])
        a += _GH_W[j] * x
        b += _GH_W[j] * y
    return a, b


@njit(cache=True, nogil=True)
def _curves(eta, sd, rows, tm, tm2, m, m2):
    for g in range(eta.shape[1]):
        for t in range(eta.shape[0]):
            m[t, g], m2[t, g] = _point_moments(tm, tm2, rows[t], eta[t, g], sd[g])


@njit(cache=True, nogil=True)
def _detection_curve(eta, sd, rows, lib, out):
    n_k = lib.shape[1]
    for g in range(eta.shape[1]):
        for t in range(eta.shape[0]):
            r = rows[t]
            acc = 0.0
            if sd[g] == 0.0:
                rate = math.exp(eta[t, g])
                for k in range(n_k):
                    acc += _nonzero(lib[r, k] * rate)
            else:
                for j in range(GH_ORDER):
                    rate = math.exp(eta[t, g] + sd[g] * _GH_Z[j])
                    part = 0.0
                    for k in range(n_k):
                        part += _nonzero(lib[r, k] * rate)
                    acc += _GH_W[j] * part
            out[t, g] = acc / n_k


def _as_curves(eta, sd) -> tuple[np.ndarray, np.ndarray, bool]:
    """``eta`` as a contiguous (T, G) array, ``sd`` as (G,), and whether ``eta`` came without a gene axis."""
    eta = np.asarray(eta, dtype=float)
    single = eta.ndim == 1
    if eta.ndim not in (1, 2):
        raise ValueError("eta must have shape (T,) or (T, G)")
    eta = np.ascontiguousarray(eta[:, None] if single else eta)
    if not np.all(np.isfinite(eta)):
        raise ValueError("log-rates must be finite")
    sd = np.ascontiguousarray(np.broadcast_to(np.asarray(sd, dtype=float), (eta.shape[1],)))
    if np.any(sd < 0):
        raise ValueError("a fluctuation sd cannot be negative")
    return eta, sd, single


def moments_curve(eta, law: LibraryLaw, sd=0.0) -> tuple[np.ndarray, np.ndarray]:
    """E[x | t] and E[x^2 | t] at donor effect 0 for log-rates ``eta`` of shape (T,) or (T, G): the expectation
    over the count law, the gene's cell fluctuation (sd ``sd``, a scalar or one per gene) and the library classes
    of each time point."""
    eta, sd, single = _as_curves(eta, sd)
    tm, tm2, _ = law.tables()
    m, m2 = np.empty(eta.shape), np.empty(eta.shape)
    _curves(eta, sd, law.rows(eta.shape[0]), tm, tm2, m, m2)
    keep = 1.0 - law.zero_prob
    m *= keep
    m2 *= keep
    return (m[:, 0], m2[:, 0]) if single else (m, m2)


def truth_curve(eta, law: LibraryLaw, sd=0.0) -> np.ndarray:
    """The truth curve m*(t) = E[x | t] of :func:`moments_curve`."""
    return moments_curve(eta, law, sd)[0]


def detection_curve(eta, law: LibraryLaw, sd=0.0) -> np.ndarray:
    """The expected detection P(Y > 0 | t), with the closed-form NB zero probability summed over the fluctuation
    nodes and the library classes (and the extra zeros of the law); shape of ``eta``."""
    eta, sd, single = _as_curves(eta, sd)
    out = np.empty(eta.shape)
    _detection_curve(eta, sd, law.rows(eta.shape[0]), law.lib, out)
    out *= 1.0 - law.zero_prob
    return out[:, 0] if single else out


def detection(eta, law: LibraryLaw, sd=0.0, weight=None):
    """The population detection P(Y > 0): :func:`detection_curve` averaged over the time points (``weight``; by
    default the 400 bin centres of the standard points).  A float for ``eta`` of shape (T,), else (G,)."""
    eta = np.asarray(eta, dtype=float)
    return _weights(weight, eta.shape[0]) @ detection_curve(eta, law, sd)


def r2_from_moments(m, m2, weight=None):
    """The population R2 of x on u*: the variance over the time points of E[x | t] divided by the total variance
    of x (0 when x is constant).  ``m`` and ``m2`` of shape (T,) or (T, G)."""
    m, m2 = np.asarray(m, dtype=float), np.asarray(m2, dtype=float)
    w = _weights(weight, m.shape[0])
    mean = w @ m
    between = w @ (m * m) - mean * mean
    total = w @ m2 - mean * mean
    if np.ndim(total) == 0:
        return float(between / total) if total > 0 else 0.0
    out = np.zeros(total.shape)
    np.divide(between, total, out=out, where=total > 0)
    return out


def population_r2(eta, law: LibraryLaw, sd=0.0, weight=None):
    """The population R2 of x = log1p(1e4 Y / lib) on u* for log-rates ``eta`` (``sim.leadlag_dgp``)."""
    m, m2 = moments_curve(eta, law, sd)
    return r2_from_moments(m, m2, weight)


# ----------------------------------------------------------------------------
# Pairs: moments per library class, the cross-moment and r_res
# ----------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _class_moments(eta, sd, rows, lib, f1, f2, m, m2):
    for t in range(eta.size):
        r = rows[t]
        for k in range(lib.shape[1]):
            lam = math.log(lib[r, k])
            i0, wl = _stencil((lam - _LAM0) * _INV_H_LAM, _N_LAM)
            if sd == 0.0:
                m[t, k], m2[t, k] = _look(f1, f2, i0, wl, eta[t] + lam)
            else:
                a = 0.0
                b = 0.0
                for j in range(GH_ORDER):
                    x, y = _look(f1, f2, i0, wl, eta[t] + sd * _GH_Z[j] + lam)
                    a += _GH_W[j] * x
                    b += _GH_W[j] * y
                m[t, k] = a
                m2[t, k] = b


@njit(cache=True, nogil=True)
def _cross(eta_x, eta_y, cx, cy, rows, lib, f1, f2, out):
    """E[x_X x_Y | t, class]: given (eps, eps') the two counts are independent, so the product of the two
    conditional means is summed over the nodes of eps and, if a gene depends on it, of eps'."""
    n1 = GH_ORDER if (cx[0] != 0.0 or cy[0] != 0.0) else 1
    n2 = GH_ORDER if (cx[1] != 0.0 or cy[1] != 0.0) else 1
    for t in range(eta_x.size):
        r = rows[t]
        for k in range(lib.shape[1]):
            lam = math.log(lib[r, k])
            i0, wl = _stencil((lam - _LAM0) * _INV_H_LAM, _N_LAM)
            acc = 0.0
            for j1 in range(n1):
                z1 = _GH_Z[j1] if n1 > 1 else 0.0
                w1 = _GH_W[j1] if n1 > 1 else 1.0
                fx = 0.0
                fy = 0.0
                if cx[1] == 0.0:
                    fx, _ = _look(f1, f2, i0, wl, eta_x[t] + cx[0] * z1 + lam)
                if cy[1] == 0.0:
                    fy, _ = _look(f1, f2, i0, wl, eta_y[t] + cy[0] * z1 + lam)
                for j2 in range(n2):
                    z2 = _GH_Z[j2] if n2 > 1 else 0.0
                    w2 = _GH_W[j2] if n2 > 1 else 1.0
                    if cx[1] != 0.0:
                        fx, _ = _look(f1, f2, i0, wl, eta_x[t] + cx[0] * z1 + cx[1] * z2 + lam)
                    if cy[1] != 0.0:
                        fy, _ = _look(f1, f2, i0, wl, eta_y[t] + cy[0] * z1 + cy[1] * z2 + lam)
                    acc += w1 * w2 * fx * fy
            out[t, k] = acc


def class_moments(eta, law: LibraryLaw, sd: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """E[x | t, class] and E[x^2 | t, class] of one gene, each of shape (T, K): the expectation over the count law
    and the gene's fluctuation at each library class of each time point (extra zeros included)."""
    eta = np.ascontiguousarray(eta, dtype=float)
    if eta.ndim != 1:
        raise ValueError("class_moments takes one gene: eta of shape (T,)")
    shape = (eta.size, law.n_classes)
    m, m2 = np.empty(shape), np.empty(shape)
    _class_moments(eta, float(sd), law.rows(eta.size), law.lib, *table(), m, m2)
    keep = 1.0 - law.zero_prob
    return keep * m, keep * m2


def cross_moment(eta_x, eta_y, law: LibraryLaw, coef_x, coef_y) -> np.ndarray:
    """E[x_X x_Y | t, class] of a pair, shape (T, K).  ``coef_x`` and ``coef_y`` are the two genes' coefficients
    on (eps, eps'), both N(0, 0.3^2) and shared by the pair (``shapes.Mechanism.coef_x``, ``coef_y``); extra zeros
    are independent between the two genes."""
    eta_x = np.ascontiguousarray(eta_x, dtype=float)
    eta_y = np.ascontiguousarray(eta_y, dtype=float)
    if eta_x.ndim != 1 or eta_x.shape != eta_y.shape:
        raise ValueError("cross_moment takes one pair: eta_x and eta_y of shape (T,)")
    cx = shapes.SIGMA_EPS * np.asarray(coef_x, dtype=float)
    cy = shapes.SIGMA_EPS * np.asarray(coef_y, dtype=float)
    if cx.shape != (2,) or cy.shape != (2,):
        raise ValueError("coef_x and coef_y hold two coefficients each")
    out = np.empty((eta_x.size, law.n_classes))
    _cross(eta_x, eta_y, cx, cy, law.rows(eta_x.size), law.lib, *table(), out)
    return (1.0 - law.zero_prob) ** 2 * out


def r_res(eta_x, eta_y, law: LibraryLaw, coef_x, coef_y, curve_x, curve_y, weight=None) -> float:
    """The r_res truth of a pair (``sim.leadlag_truth``): the population partial correlation, given log lib, of
    x_X - curve_x(u*) and x_Y - curve_y(u*) over the joint law of (u*, lib, counts).

    ``eta_x``, ``eta_y``: the noise-free log-rates at the T time points; ``curve_x``, ``curve_y``: the smoothed
    truth curves m*_{X,h} and m*_{Y,h} at the same points (computed elsewhere; a value at a point of weight 0 is
    not used, and for the 402 standard points the curves may be given at the 400 bin centres only).  The joint
    law puts ``weight`` on the time points and equal probability on the K classes of a point, each class at its
    library value; 'given log lib' is the linear regression on log lib with an intercept, as in the estimator.
    NaN when a residual has no variance left.
    """
    eta_x = np.asarray(eta_x, dtype=float)
    n = eta_x.shape[0]

    def at_points(curve) -> np.ndarray:
        h = np.asarray(curve, dtype=float)
        if n == U_STAR.size and h.shape == (N_BINS,):
            h = np.concatenate([[0.0], h, [0.0]])
        if h.shape != (n,):
            raise ValueError("the smoothed curves must have one value per time point")
        return h[:, None]

    hx, hy = at_points(curve_x), at_points(curve_y)
    mx, sx = class_moments(eta_x, law, float(shapes.fluctuation_sd(coef_x)))
    my, sy = class_moments(eta_y, law, float(shapes.fluctuation_sd(coef_y)))
    cxy = cross_moment(eta_x, eta_y, law, coef_x, coef_y)
    w = _weights(weight, n)[:, None] / law.n_classes
    log_lib = np.log(law.class_lib(n))

    def mean(v):
        return float(np.sum(w * v))

    # moments of the residuals r_X = x_X - curve_x and r_Y = x_Y - curve_y, and of log lib
    mean_x, mean_y, mean_l = mean(mx - hx), mean(my - hy), mean(log_lib)
    var_x = mean(sx - 2.0 * hx * mx + hx * hx) - mean_x * mean_x
    var_y = mean(sy - 2.0 * hy * my + hy * hy) - mean_y * mean_y
    cov = mean(cxy - hx * my - hy * mx + hx * hy) - mean_x * mean_y
    var_l = mean(log_lib * log_lib) - mean_l * mean_l
    if var_l > 0:                                # remove the linear regression of each residual on log lib
        cov_xl = mean((mx - hx) * log_lib) - mean_x * mean_l
        cov_yl = mean((my - hy) * log_lib) - mean_y * mean_l
        cov -= cov_xl * cov_yl / var_l
        var_x -= cov_xl * cov_xl / var_l
        var_y -= cov_yl * cov_yl / var_l
    if not (var_x > 0 and var_y > 0):
        return math.nan
    return cov / math.sqrt(var_x * var_y)


# ----------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _mean_detection(a, off, sd, wt, rows, td):
    acc = 0.0
    for t in range(off.size):
        e = a + off[t]
        if sd == 0.0:
            acc += wt[t] * _row_detect(td, rows[t], e)
        else:
            part = 0.0
            for j in range(GH_ORDER):
                part += _GH_W[j] * _row_detect(td, rows[t], e + sd * _GH_Z[j])
            acc += wt[t] * part
    return acc


@njit(cache=True, nogil=True)
def _solve_a(off, sd, target, wt, rows, td):
    """Bisection for a: the mean over the time points of P(NB count > 0) equals ``target``."""
    lo = A_MIN
    hi = A_MAX
    for _ in range(A_STEPS):
        mid = 0.5 * (lo + hi)
        if _mean_detection(mid, off, sd, wt, rows, td) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@njit(cache=True, nogil=True)
def _r2_at(a, off, sd, wt, rows, tm, tm2, keep):
    s1 = 0.0
    s2 = 0.0
    q = 0.0
    for t in range(off.size):
        m, m2 = _point_moments(tm, tm2, rows[t], a + off[t], sd)
        s1 += wt[t] * m
        s2 += wt[t] * m * m
        q += wt[t] * m2
    mean = keep * s1
    total = keep * q - mean * mean
    if total <= 0.0:
        return 0.0
    return (keep * keep * s2 - mean * mean) / total


@njit(cache=True, nogil=True)
def _offsets(link, amp, drive, off):
    for t in range(drive.size):
        if link == AFFINE:
            off[t] = amp * drive[t]
        else:
            off[t] = math.log(amp + (1.0 - amp) * drive[t])


@njit(cache=True, nogil=True)
def _calibrate(drive, link, sd, p, r, flat, wt, rows, tm, tm2, td, keep, a_out, amp_out, bound_out):
    """Joint bisection per gene (column of ``drive``): the bound first, then AMP_STEPS halvings of the amplitude,
    a solved for the detection at each step and the R2 evaluated at (a, amplitude)."""
    n_t, n_g = drive.shape
    d = np.empty(n_t)
    off = np.empty(n_t)
    for g in range(n_g):
        d[:] = drive[:, g]
        target = p[g] / keep
        affine = link[g] == AFFINE
        if flat[g]:
            amp = 0.0 if affine else 1.0
            _offsets(link[g], amp, d, off)
            a_out[g] = _solve_a(off, sd[g], target, wt, rows, td)
            amp_out[g] = amp
            bound_out[g] = False
            continue
        lo = B_RANGE[0] if affine else FLOOR_RANGE[0]
        hi = B_RANGE[1] if affine else FLOOR_RANGE[1]
        edge = hi if affine else lo                  # the amplitude of the largest R2
        _offsets(link[g], edge, d, off)
        a = _solve_a(off, sd[g], target, wt, rows, td)
        if _r2_at(a, off, sd[g], wt, rows, tm, tm2, keep) < r[g]:
            amp = edge
            bound_out[g] = True
        else:
            for _ in range(AMP_STEPS):
                mid = 0.5 * (lo + hi)
                _offsets(link[g], mid, d, off)
                a = _solve_a(off, sd[g], target, wt, rows, td)
                below = _r2_at(a, off, sd[g], wt, rows, tm, tm2, keep) < r[g]
                if below == affine:                  # the R2 rises with b and falls with the floor c
                    lo = mid
                else:
                    hi = mid
            amp = 0.5 * (lo + hi)
            _offsets(link[g], amp, d, off)
            a = _solve_a(off, sd[g], target, wt, rows, td)
            bound_out[g] = False
        a_out[g] = a
        amp_out[g] = amp


@dataclass(frozen=True)
class Calibration:
    """Calibrated parameters of G genes and what they achieve under the law they were calibrated on.

    ``a``; ``amp`` (b of the affine link, or the floor c); ``detection`` and ``r2``: the achieved population values
    (closed-form detection; R2 from the truth curves); ``detection_error`` = |detection - p| and ``r2_error`` =
    |R2 - r|; ``at_bound``: the R2 at the bound (b = 10, or c = 0.05) is below the target, so the amplitude is the
    bound; ``detection_at_bound``: the detection target is outside what the bracket of a reaches; ``flat``: the
    gene is flat (only a was solved).
    """

    a: np.ndarray
    amp: np.ndarray
    detection: np.ndarray
    r2: np.ndarray
    detection_error: np.ndarray
    r2_error: np.ndarray
    at_bound: np.ndarray
    detection_at_bound: np.ndarray
    flat: np.ndarray

    def within(self, tolerance: float = TOLERANCE) -> np.ndarray:
        """Per gene: the detection is within the tolerance, and so is the R2 unless the gene is flat or at a
        bound."""
        return (self.detection_error <= tolerance) & (self.flat | self.at_bound | (self.r2_error <= tolerance))


def _link_codes(link, n: int) -> np.ndarray:
    if isinstance(link, str):
        return np.full(n, LINKS[link], dtype=np.int64)
    codes = np.array([LINKS[v] if isinstance(v, str) else int(v) for v in np.atleast_1d(link)], dtype=np.int64)
    return np.ascontiguousarray(np.broadcast_to(codes, (n,)))


def _link_eta(codes: np.ndarray, a: np.ndarray, amp: np.ndarray, drive: np.ndarray) -> np.ndarray:
    """Log-rates (T, G) of genes with link codes ``codes``: a + amp drive (affine) or
    a + log(amp + (1 - amp) drive) (floor)."""
    floor = codes == FLOOR
    eta = a + amp * drive
    if floor.any():
        eta[:, floor] = a[floor] + np.log(amp[floor] + (1.0 - amp[floor]) * drive[:, floor])
    return eta


def calibrate(drive, p, r, law: LibraryLaw, sd=0.0, link="affine", flat=None, weight=None,
              threads: int = 1) -> Calibration:
    """Joint bisection of ``sim.leadlag_dgp`` for genes with log-rate a + amp drive(t) ('affine': amp = b in
    [0, 10]) or a + log(amp + (1 - amp) drive(t)) ('floor': amp = c in [0.05, 1)).

    ``drive``: the gene's shape at the T time points, in [0, 1], shape (T,) or (T, G) (for an ordering gene
    phi_g(tau(u*)); for a focal target ``shapes.target_drive``).  ``p``, ``r``: the detection and R2 targets (scalars
    or (G,)).  ``sd``: the sd of the gene's cell fluctuation.  ``flat``: genes that get no amplitude (b = 0), for
    which only a is solved.  ``weight``: the weights of the population averages over the time points.

    The bound is tested first: when the R2 at b = 10 (c = 0.05) is below r the amplitude is the bound and
    ``at_bound`` is set.  Otherwise 20 halvings of [0, 10] (of [0.05, 1]), at each of which a is solved by
    bisection (60 halvings of [-40, 10]) for the detection and the R2 is evaluated at (a, amplitude); the
    amplitude is the midpoint of the last interval and a is solved once more there.  ``threads`` > 1 spreads the
    genes over that many threads (the result does not depend on it).
    """
    drive = np.asarray(drive, dtype=float)
    if drive.ndim == 1:
        drive = drive[:, None]
    n_t, n_g = drive.shape
    if not np.all(np.isfinite(drive)) or drive.min(initial=0.0) < 0 or drive.max(initial=0.0) > 1:
        raise ValueError("drive must lie in [0, 1]")
    p = np.ascontiguousarray(np.broadcast_to(np.asarray(p, dtype=float), (n_g,)))
    r = np.ascontiguousarray(np.broadcast_to(np.asarray(r, dtype=float), (n_g,)))
    sd = np.ascontiguousarray(np.broadcast_to(np.asarray(sd, dtype=float), (n_g,)))
    codes = _link_codes(link, n_g)
    flat = np.zeros(n_g, dtype=np.bool_) if flat is None else np.ascontiguousarray(
        np.broadcast_to(np.asarray(flat, dtype=np.bool_), (n_g,)))
    w = _weights(weight, n_t)
    used = np.flatnonzero(w > 0)
    wt, rows = np.ascontiguousarray(w[used]), np.ascontiguousarray(law.rows(n_t)[used])
    tm, tm2, td = law.tables()
    keep = 1.0 - law.zero_prob
    a, amp, bound = np.empty(n_g), np.empty(n_g), np.zeros(n_g, dtype=np.bool_)

    def run(lo: int, hi: int) -> None:
        _calibrate(np.ascontiguousarray(drive[used, lo:hi]), codes[lo:hi], sd[lo:hi], p[lo:hi], r[lo:hi],
                   flat[lo:hi], wt, rows, tm, tm2, td, keep, a[lo:hi], amp[lo:hi], bound[lo:hi])

    cuts = np.linspace(0, n_g, max(1, min(int(threads), n_g)) + 1).astype(int)
    if len(cuts) == 2:
        run(0, n_g)
    else:
        with ThreadPoolExecutor(len(cuts) - 1) as pool:
            list(pool.map(run, cuts[:-1], cuts[1:]))
    eta = _link_eta(codes, a, amp, drive)
    m, m2 = moments_curve(eta, law, sd)
    det = w @ detection_curve(eta, law, sd)
    r2 = r2_from_moments(m, m2, w)
    edge = 1e-9 * (A_MAX - A_MIN)
    return Calibration(a=a, amp=amp, detection=det, r2=r2, detection_error=np.abs(det - p),
                       r2_error=np.abs(r2 - r), at_bound=bound,
                       detection_at_bound=(a > A_MAX - edge) | (a < A_MIN + edge), flat=flat.copy())


def calibrate_genes(shape: shapes.Shapes, p, r, law: LibraryLaw, tau, sd=0.0, weight=None,
                    threads: int = 1) -> Calibration:
    """(a_g, b_g) of genes with eta = a + b phi(tau): ordering-type genes (``sd`` = 0) or focal and M10 TFs
    (``sd`` = 0.3, their eps_i).  ``tau``: the genes' time at each time point of the law (tau = G^-1(u*) at the
    points :data:`U_STAR`, or u* itself for the focal genes of a mimic design).  A gene whose shape is flat or
    whose target R2 is below 0.01 is flat (b = 0, ``sim.leadlag_dgp``)."""
    r = np.broadcast_to(np.asarray(r, dtype=float), (len(shape),))
    flat = (shape.kind == shapes.FLAT) | (r < R2_FLAT)
    return calibrate(shape.phi(tau), p, r, law, sd=sd, link="affine", flat=flat, weight=weight, threads=threads)


def calibrate_targets(mech, tf: shapes.Genes, p, r, law: LibraryLaw, t, shape_y: shapes.Shapes | None = None,
                      weight=None, threads: int = 1) -> Calibration:
    """The targets of P focal pairs of one mechanism, given their calibrated TFs ``tf`` (``sim.leadlag_mechanisms``):
    b_Y (M_aff, the delays, M_unrel) or the floor c_Y (Hill links and kinetics) for the R2 target ``r`` and a_Y for
    the detection target ``p``.  ``t``: the focal genes' time at each time point of the law.  M_flat solves a_Y
    only (b = 0); M_ident copies the TF's a and b, and the result reports what the copy achieves.  ``shape_y``:
    the targets' own shapes for M_unrel.  The fluctuation is the mechanism's ``coef_y``."""
    m = shapes.mechanism(mech)
    sd = float(shapes.fluctuation_sd(m.coef_y))
    drive = shapes.target_drive(m, tf, t, shape_y)
    n = drive.shape[1]
    p = np.broadcast_to(np.asarray(p, dtype=float), (n,))
    r = np.broadcast_to(np.asarray(r, dtype=float), (n,))
    if m.kind == "ident":
        w = _weights(weight, drive.shape[0])
        eta = tf.eta(t)
        mom, mom2 = moments_curve(eta, law, sd)
        det, r2 = w @ detection_curve(eta, law, sd), r2_from_moments(mom, mom2, w)
        none = np.zeros(n, dtype=np.bool_)
        return Calibration(a=tf.a.copy(), amp=tf.b.copy(), detection=det, r2=r2, detection_error=np.abs(det - p),
                           r2_error=np.abs(r2 - r), at_bound=none, detection_at_bound=none.copy(), flat=none.copy())
    return calibrate(drive, p, r, law, sd=sd, link=m.link, flat=m.kind == "flat", weight=weight, threads=threads)
