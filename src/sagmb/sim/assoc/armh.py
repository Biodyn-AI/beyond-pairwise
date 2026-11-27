"""Arm H of the C4 simulation: score-generated errors for the properties C, L and M.

Keys followed (``PRESPECIFIED``): the arm-H paragraph and the truth sentence of ``sim.assoc_dgp``,
``sim.assoc_grid`` (arm H: rho in {0, 0.2} x rel in {0.25, 0.50}; the calibration and truth streams),
``sim.assoc_structure`` (for each edge its eligible states, per state the donors with an eligible unit, and the
donor-state cell counts n_jk; the donor weights) and, through ``sagmb.assoc.score_c``, ``assoc.score_c``.

One replicate (:func:`draw`)
----------------------------
Everything comes from the one generator of the replicate, standard normal draws in this order (n edges, n_T
TFs, n_G targets, D donors; n_es eligible edge-states sorted by edge then state; n_rows eligible (edge, state,
donor) rows sorted by edge, state, donor):

1. latent base: ``alpha`` (n_T, 3), ``beta`` (n_G, 3), ``gamma`` (n, 3), the columns in the order C, L, M;
2. ``a`` (n_es,), the directions of the state means;
3. ``z`` (n,), the part of r0 that is not G^M;
4. donor-state noise: ``b`` (n, D), ``u`` (n_rows,), ``e`` (n_rows,);
5. donor errors, for each of epsilon^L, xi and epsilon^M in this order: TF part (n_T, D), target part (n_G, D),
   edge part (n, D).

From them:

* latent Gaussians G = (sqrt(0.2) alpha[tf] + sqrt(0.1) beta[tg] + sqrt(0.7) gamma) A', with A the lower
  Cholesky factor of the 3 x 3 matrix with 1 on the diagonal and rho elsewhere: every component (TF, target,
  edge) is correlated rho between each two of the three properties, and at rho = 0 the base is used as drawn;
* population values T^M = G^M, T^L = 0.1 + 0.1 G^L, T^C = 0.01 Q_K(Phi(G^C)) with Q_K the quantile function of
  chi2_(K-1) / (K - 1) and K the edge's eligible states (:func:`population_c`);
* state means mu_ek = sqrt(T^C_e) a_ek over the eligible states of the edge, a_e centred and scaled so that
  (K_e - 1)^-1 sum_k a_ek^2 = 1: the between-state variance of the true means is T^C_e exactly;
* donor-state values zeta_jke = mu_ek + sqrt(lambda) x_jke at the rows, with the unit-lambda noise
  x = sqrt(0.005) (b_ej + u_ejk) + e_jke / sqrt(max(n_jk - 3, 1)); b is one value per edge and donor, shared by
  the donor's states;
* r0_e = 0.1 + 0.1 (0.5 G^M_e + sqrt(0.75) z_e);
* donor errors eta_ej = (sqrt(0.2) a_(a j) + sqrt(0.1) b_(c j) + sqrt(0.7) g_(e j)) / sqrt(w_j) for the TF a and
  the target c of edge e, kept as w_j eta_ej; the three sets are independent of each other.

Half-scores (:func:`half_scores`)
---------------------------------
A set of H halves is a matrix V (D, H) of donor multiplicities (0 = absent).  For a half h, a weighted donor
mean of an error is m(eta)_e = sum_j V_jh w_j eta_ej / sum_j V_jh w_j (variance sum_j V_jh^2 w_j / (sum_j V_jh
w_j)^2, which is 1 / W_h without copies).  Then

* C^(h): ``score_c.model_scores`` on the donor-state values, with the true tau^2 = 0.01 lambda and
  v_jk = lambda / max(n_jk - 3, 1), the model covariance and squared multiplicities; NaN where fewer than 2
  states enter the half;
* L^(h)_e = sign(r0_e + 0.05 xi^(h)_e) (sign(r0_e) T^L_e + sigma_L epsilon^L(h)_e), with xi^(h) = m(eta^xi) /
  sqrt(2) and epsilon^L(h) = m(eta^L) / sqrt(2) (unit variance at W_h = 1/2) and sign(0) = +1;
* M^(h) = T^M + sigma_M epsilon^M(h), epsilon^M(h) = m(eta^M).

The full-data scores are the same expressions on a column of ones; a bootstrap half reuses the same donor-state
values and donor errors with its multiplicities.

Calibration (:func:`calibrate`)
-------------------------------
lambda and sigma_M are set per reliability level on 200 replicates drawn at rho = 0 from the one generator of
``sim.assoc.H.calib.rel=<rel>``; sigma_L per cell on 100 replicates from the one generator of
``sim.assoc.H.calib.rho=<rho>,rel=<rel>``.  A calibration replicate is one call of :func:`draw`.  Its half-scores
are taken on the 50 application splits, and its reliability is the estimator's own: the z-average over the
splits of the Pearson correlation of the two halves' rank-inverse-normal scores over the edges where both are
defined (:func:`split_reliability`).  The target is the plain mean of that reliability over the calibration
replicates.  The base draws are kept and rescaled at every step: C at any lambda from the three parts of
``score_c.model_parts`` (one pass per replicate), M and L from the stored donor errors.

The search (:func:`solve`) is a bisection on the logarithm of the variance scale (lambda, sigma_M^2,
sigma_L^2), after a bracket has been found from a starting value by doubling or halving, and it ends at the
first value whose mean reliability is within 0.001 of the target.  Nothing is tuned when a target cannot be
reached: when the mean reliability at scale 0 is already below the target (sign errors of L, missing states of
C), the value 0 is returned with the reliability achieved there and ``reached = False``; when it stays above
the target after 40 doublings, the last value is returned with ``reached = False``.  Each calibrated value
carries the achieved mean reliability, the last bracket and the number of evaluations.

Truths (:func:`truths`)
-----------------------
The correlations of the rank-inverse-normal population values, (T^C, T^L) and (T^L, T^M), over the edges, as
the mean of the Pearson correlations of 100 draws of the population values from the one generator of
``sim.assoc.H.truth`` (per draw the latent base of step 1 above); the same base draws serve every rho, and the
Monte Carlo value is used at rho = 0 too.  The truth of (C, L) at rho = 0.2 lies below 0.2: Q_K depends on K, so
over edges with different K the pooled ranks of T^C are not a monotone function of G^C.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Iterable, NamedTuple, Sequence

import numpy as np
from numba import njit, prange
from scipy.special import gammainccinv, gammaincinv, ndtr

from sagmb import common
from sagmb.assoc import estimator as est
from sagmb.assoc import score_c
from sagmb.assoc import splits as sp
from sagmb.sim.assoc import design as grid
from sagmb.sim.assoc.inputs import Inputs, Structure

SHARES = grid.SHARES                 # TF, target and edge variance shares (0.2, 0.1, 0.7)
PROPERTIES = ("C", "L", "M")         # the column order of the latent Gaussians
PAIRS = grid.H_PAIRS                 # ("CL", "LM")
T_C_SCALE = 0.01                     # T^C = 0.01 Q_K(Phi(G^C))
T_L_MEAN, T_L_SCALE = 0.1, 0.1       # T^L = 0.1 + 0.1 G^L
R0_MEAN, R0_SCALE, R0_LOAD = 0.1, 0.1, 0.5      # r0 = 0.1 + 0.1 (0.5 G^M + sqrt(0.75) z)
XI_SCALE = 0.05                      # the sign of L is that of r0 + 0.05 xi
VAR_B = 0.005                        # var(b) at lambda = 1 (the donor effect shared by the states)
VAR_U = 0.005                        # var(u) at lambda = 1 (the donor-state effect)
N_OFFSET = 3                         # var(e_jk) = lambda / max(n_jk - 3, 1)
TOL = 0.001                          # tolerance of a calibration, in reliability
MAX_EXPAND = 40                      # doublings or halvings in the search of a bracket
MAX_STEPS = 80                       # evaluations of the mean reliability in one calibration
RHOS = (0, 0.2)                      # the rho of the arm-H cells
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_FASTMATH = {"reassoc", "contract"}  # sums may be reordered and fused; NaN and infinity keep their meaning


class Params(NamedTuple):
    """The parameters of an arm-H cell: ``rho`` of the latent Gaussians and the calibrated error scales."""

    rho: float
    lam: float = 1.0
    sigma_L: float = 1.0
    sigma_M: float = 1.0


class Scores(NamedTuple):
    """The scores of the three properties, each (n, H) for a set of halves or (n,) for the full data."""

    C: np.ndarray
    L: np.ndarray
    M: np.ndarray


class Errors(NamedTuple):
    """The donor-level errors of a set of halves, each (n, H): epsilon^L(h), xi^(h) and epsilon^M(h)."""

    eps_L: np.ndarray
    xi: np.ndarray
    eps_M: np.ndarray


# ----------------------------------------------------------------------------
# The structure as arm H reads it
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Layout:
    """What arm H needs of a structure, built once (:func:`layout`).

    ``rows``: the eligible (edge, state, donor) rows (``score_c.Rows``).  The eligible edge-states, sorted by
    edge then state: ``es_edge`` and ``es_state`` (n_es,); ``row_es`` (n_rows,) is the edge-state of each row.
    ``v0`` (S, D): the within variance at lambda = 1, 1 / max(n_jk - 3, 1); ``sd_e`` (n_rows,): its square root at
    each row.
    """

    rows: score_c.Rows
    es_edge: np.ndarray
    es_state: np.ndarray
    row_es: np.ndarray
    v0: np.ndarray
    sd_e: np.ndarray

    @property
    def n_es(self) -> int:
        return int(self.es_edge.size)


@lru_cache(maxsize=8)
def layout(structure: Structure) -> Layout:
    """The rows and edge-states of a structure and its unit-lambda within variances (cached per structure)."""
    rows = score_c.compact(structure.elig)
    if int(structure.K.min()) < 2:
        raise ValueError("arm H needs at least 2 eligible states for every edge")
    code = rows.edge * rows.n_states + rows.state
    es, row_es = np.unique(code, return_inverse=True)
    v0 = 1.0 / np.maximum(structure.n_jk.T.astype(np.float64) - N_OFFSET, 1.0)
    return Layout(rows=rows, es_edge=es // rows.n_states, es_state=es % rows.n_states,
                  row_es=np.ascontiguousarray(row_es, dtype=np.int64), v0=v0,
                  sd_e=np.sqrt(v0[rows.state, rows.donor]))


# ----------------------------------------------------------------------------
# Population values
# ----------------------------------------------------------------------------


def mixing(rho: float) -> np.ndarray:
    """The lower Cholesky factor A (3, 3) of the correlation matrix with ``rho`` off the diagonal: a row of
    independent standard normals times A' has pairwise correlation rho; the identity at rho = 0."""
    rho = float(rho)
    if not -0.5 < rho < 1.0:
        raise ValueError(f"three variables have a common correlation in (-1/2, 1), not {rho}")
    return np.linalg.cholesky(np.full((3, 3), rho) + (1.0 - rho) * np.eye(3))


def latent_base(structure: Structure, rng: np.random.Generator) -> np.ndarray:
    """Step 1 of the draw order: ``alpha`` (n_T, 3), ``beta`` (n_G, 3), ``gamma`` (n, 3), and from them the base
    sqrt(0.2) alpha[tf] + sqrt(0.1) beta[tg] + sqrt(0.7) gamma, (n, 3): the latent Gaussians at rho = 0."""
    alpha = rng.standard_normal((structure.n_T, 3))
    beta = rng.standard_normal((structure.n_G, 3))
    gamma = rng.standard_normal((structure.n, 3))
    s_t, s_g, s_e = (math.sqrt(s) for s in SHARES)
    return s_t * alpha[structure.tf] + s_g * beta[structure.tg] + s_e * gamma


def population_c(g, K) -> np.ndarray:
    """T^C = 0.01 Q_K(Phi(g)), Q_K the quantile function of chi2_(K-1) / (K - 1) (``sim.assoc_dgp``); its mean
    over a standard normal g is 0.01.  ``g`` and ``K`` broadcast; K >= 2.  The upper half is taken from the
    upper tail, so that a large g loses no precision."""
    g = np.asarray(g, dtype=np.float64)
    K = np.asarray(K)
    if np.any(K < 2):
        raise ValueError("T^C needs K >= 2 eligible states")
    g, df = np.broadcast_arrays(g, K - 1.0)
    low = g <= 0.0
    half = np.empty(g.shape)
    half[low] = gammaincinv(0.5 * df[low], ndtr(g[low]))
    half[~low] = gammainccinv(0.5 * df[~low], ndtr(-g[~low]))
    return T_C_SCALE * 2.0 * half / df


def population(G, K) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The population values (T^C, T^L, T^M), each (n,), of latent Gaussians ``G`` (n, 3) (columns C, L, M)."""
    G = np.asarray(G, dtype=np.float64)
    return population_c(G[:, 0], K), T_L_MEAN + T_L_SCALE * G[:, 1], G[:, 2].copy()


# ----------------------------------------------------------------------------
# One replicate
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Data:
    """One replicate of an arm-H cell (:func:`draw`).

    ``G`` (n, 3): the latent Gaussians (columns C, L, M); ``T_C``, ``T_L``, ``T_M`` (n,): the population
    values; ``r0`` (n,): the population lag-0 correlation; ``base_L`` (n,) = sign(r0) T^L.  ``mu`` (n, S): the
    state means, 0 at a state that is not eligible for the edge; ``mu_rows`` (n_rows,): the state mean of each
    row; ``noise`` (n_rows,): b + u + e at lambda = 1.  ``E_L``, ``E_xi``, ``E_M`` (n, D): w_j eta_ej of
    epsilon^L, xi and epsilon^M.  The arrays do not depend on lambda, sigma_L or sigma_M: other scales are
    passed to :func:`half_scores`.
    """

    structure: Structure
    layout: Layout
    params: Params
    G: np.ndarray
    T_C: np.ndarray
    T_L: np.ndarray
    T_M: np.ndarray
    r0: np.ndarray
    base_L: np.ndarray
    mu: np.ndarray
    mu_rows: np.ndarray
    noise: np.ndarray
    E_L: np.ndarray
    E_xi: np.ndarray
    E_M: np.ndarray

    def zeta(self, lam: float | None = None) -> np.ndarray:
        """The donor-state values at the rows, (n_rows,): mu + sqrt(lambda) noise (lambda of the replicate
        unless given)."""
        lam = self.params.lam if lam is None else float(lam)
        return self.mu_rows + math.sqrt(lam) * self.noise


def _sign(x: np.ndarray) -> np.ndarray:
    """+1 where x >= 0 and -1 elsewhere (sign(0) = +1)."""
    return np.where(x >= 0.0, 1.0, -1.0)


def _donor_errors(structure: Structure, rng: np.random.Generator) -> np.ndarray:
    """w_j eta_ej of one error, (n, D): TF part (n_T, D), target part (n_G, D), edge part (n, D), in this order
    from ``rng``; eta_ej = (sqrt(0.2) a_(a j) + sqrt(0.1) b_(c j) + sqrt(0.7) g_(e j)) / sqrt(w_j)."""
    a = rng.standard_normal((structure.n_T, structure.D))
    b = rng.standard_normal((structure.n_G, structure.D))
    g = rng.standard_normal((structure.n, structure.D))
    s_t, s_g, s_e = (math.sqrt(s) for s in SHARES)
    eta = s_t * a[structure.tf]
    eta += s_g * b[structure.tg]
    eta += s_e * g
    eta *= np.sqrt(structure.w)[None, :]
    return eta


def draw(params: Params, structure: Structure, rng: np.random.Generator) -> Data:
    """One replicate of an arm-H cell on ``structure``, everything from ``rng`` in the order of the module
    docstring.  Only ``params.rho`` enters the draws; the scales are kept for :func:`half_scores`."""
    params = Params(*params)
    lay = layout(structure)
    rows = lay.rows
    n, D = structure.n, structure.D
    G = latent_base(structure, rng) @ mixing(params.rho).T                       # step 1
    T_C, T_L, T_M = population(G, structure.K)
    a = rng.standard_normal(lay.n_es)                                            # step 2
    z = rng.standard_normal(n)                                                   # step 3
    b = rng.standard_normal((n, D))                                              # step 4
    u = rng.standard_normal(rows.n_rows)
    e = rng.standard_normal(rows.n_rows)
    E_L = _donor_errors(structure, rng)                                          # step 5
    E_xi = _donor_errors(structure, rng)
    E_M = _donor_errors(structure, rng)

    K = structure.K.astype(np.float64)
    a -= (np.bincount(lay.es_edge, weights=a, minlength=n) / K)[lay.es_edge]
    scale = np.sqrt((K - 1.0) / np.bincount(lay.es_edge, weights=a * a, minlength=n))
    mu_es = (np.sqrt(T_C) * scale)[lay.es_edge] * a
    mu = np.zeros((n, rows.n_states))
    mu[lay.es_edge, lay.es_state] = mu_es
    noise = b[rows.edge, rows.donor]
    noise *= math.sqrt(VAR_B)
    u *= math.sqrt(VAR_U)
    noise += u
    e *= lay.sd_e
    noise += e
    r0 = R0_MEAN + R0_SCALE * (R0_LOAD * G[:, 2] + math.sqrt(1.0 - R0_LOAD ** 2) * z)
    return Data(structure=structure, layout=lay, params=params, G=G, T_C=T_C, T_L=T_L, T_M=T_M, r0=r0,
                base_L=_sign(r0) * T_L, mu=mu, mu_rows=mu_es[lay.row_es], noise=noise, E_L=E_L, E_xi=E_xi, E_M=E_M)


# ----------------------------------------------------------------------------
# Half-scores
# ----------------------------------------------------------------------------


def _halves(V, n_donors: int) -> np.ndarray:
    """The multiplicity matrix as float64 (D, H); a vector is one half."""
    V = np.asarray(V, dtype=np.float64)
    if V.ndim == 1:
        V = V[:, None]
    if V.ndim != 2 or V.shape[0] != n_donors:
        raise ValueError(f"the halves are a matrix of multiplicities of shape ({n_donors}, H), not {V.shape}")
    if not np.all(np.isfinite(V)) or np.any(V < 0):
        raise ValueError("multiplicities must be finite and >= 0 (0 = the donor is not in the half)")
    return V


def donor_weights(V, w) -> np.ndarray:
    """The coefficients of a weighted donor mean, (H, D): ``V[j, h] / sum_j V[j, h] w[j]``, so that the mean of
    an error in half h is the sum over donors of the coefficient times w_j eta_ej.  NaN for a half without
    donors."""
    w = np.asarray(w, dtype=np.float64)
    V = _halves(V, w.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.ascontiguousarray(V.T / (V.T @ w)[:, None])


def half_variance(V, w) -> np.ndarray:
    """The variance of a weighted donor mean of unit-variance donor errors, (H,): sum_j V_j^2 w_j / (sum_j V_j
    w_j)^2, which is 1 / W_h for a half without copies."""
    w = np.asarray(w, dtype=np.float64)
    return (donor_weights(V, w) ** 2) @ w


def errors(data: Data, V) -> Errors:
    """epsilon^L(h), xi^(h) and epsilon^M(h) of a set of halves, each (n, H), by matrix products: the weighted
    donor means of the three errors, the first two divided by sqrt(2)."""
    A = donor_weights(V, data.structure.w).T
    return Errors(_INV_SQRT2 * (data.E_L @ A), _INV_SQRT2 * (data.E_xi @ A), data.E_M @ A)


@njit(cache=True, parallel=True, error_model="numpy", fastmath=_FASTMATH)
def _lm_kernel(E_L, E_xi, E_M, A, base_L, r0, T_M, sigma_L, sigma_M, out_L, out_M):   # pragma: no cover (compiled)
    """L and M of every edge and half: the three weighted donor means of an edge and half in one pass.
    ``A`` (H, D) are the coefficients of :func:`donor_weights`."""
    n, D = E_L.shape
    H = A.shape[0]
    for e in prange(n):
        for h in range(H):
            sl = 0.0
            sx = 0.0
            sm = 0.0
            for j in range(D):
                a = A[h, j]
                sl += a * E_L[e, j]
                sx += a * E_xi[e, j]
                sm += a * E_M[e, j]
            s = 1.0 if r0[e] + (XI_SCALE * _INV_SQRT2) * sx >= 0.0 else -1.0
            out_L[e, h] = s * (base_L[e] + (sigma_L * _INV_SQRT2) * sl)
            out_M[e, h] = T_M[e] + sigma_M * sm


def half_scores(data: Data, V, params: Params | None = None) -> Scores:
    """The half-scores of C, L and M for a set of halves (module docstring).

    ``V`` (D, H): ``V[j, h]`` = the multiplicity of donor j in half h, 0 when absent (the 50 splits, the halves
    of bootstrap replicates, or a column of ones for the full data; a vector is one half).  ``params`` replaces
    the scales lambda, sigma_L and sigma_M of the replicate (its rho is not read).  Returns ``Scores(C, L, M)``,
    each float64 (n, H); C is NaN where fewer than 2 states enter the half, and every score of a half without
    donors is NaN.
    """
    p = data.params if params is None else Params(*params)
    lam, sigma_L, sigma_M = float(p.lam), float(p.sigma_L), float(p.sigma_M)
    if not (math.isfinite(lam) and lam >= 0 and math.isfinite(sigma_L) and math.isfinite(sigma_M)):
        raise ValueError("lambda must be finite and >= 0, and sigma_L and sigma_M finite")
    lay = data.layout
    V = _halves(V, data.structure.D)
    if lam > 0:
        C = score_c.model_scores(data.zeta(lam), lay.rows, lam * lay.v0, lam * VAR_B, lam * VAR_U, V)
    else:                                        # no error: the between-state variance of the entering states
        C = score_c.model_parts(data.mu, data.noise, lay.rows, lay.v0, VAR_B, VAR_U, V)[0]
    shape = (data.structure.n, V.shape[1])
    L, M = np.empty(shape), np.empty(shape)
    _lm_kernel(data.E_L, data.E_xi, data.E_M, donor_weights(V, data.structure.w), data.base_L, data.r0, data.T_M,
               sigma_L, sigma_M, L, M)
    return Scores(C, L, M)


def full_scores(data: Data, params: Params | None = None) -> Scores:
    """The full-data scores, each (n,): :func:`half_scores` on a column of ones (every donor once)."""
    s = half_scores(data, np.ones((data.structure.D, 1)), params)
    return Scores(s.C[:, 0], s.L[:, 0], s.M[:, 0])


# ----------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------


def split_reliability(x) -> float:
    """rel^ of one property from its half-scores on R splits: ``x`` (n, 2 R), columns 2 r and 2 r + 1 the two
    halves of split r.  The z-average over the splits of the Pearson correlation of the two halves'
    rank-inverse-normal scores over the edges where both are defined (``assoc.estimator``)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] % 2:
        raise ValueError(f"half-scores of R splits have shape (n, 2 R), not {x.shape}")
    t = est.rin(x)
    return float(est.z_average(est.pearson(t[:, 0::2], t[:, 1::2]))[0])


def solve(f: Callable[[float], float], target: float, start: float, tol: float = TOL,
          max_expand: int = MAX_EXPAND, max_steps: int = MAX_STEPS) -> tuple[float, float, float, float, int, bool]:
    """A scale q >= 0 with |f(q) - target| <= tol for a function f that decreases in q (a mean reliability as
    a function of an error variance scale): ``(q, f(q), lo, hi, steps, reached)``.

    From ``start`` the scale is doubled (f above the target) or halved (below) until the target is bracketed;
    then the bracket is bisected on the log scale (q = sqrt(lo hi)).  The search ends at the first q within the
    tolerance.  ``lo`` and ``hi`` are the last bracket, ``steps`` the evaluations of f.  ``reached`` is False,
    and nothing else is tried, when f(0) is below the target by more than the tolerance (q = 0 is returned, with
    hi the smallest scale tried), when the target is not bracketed within ``max_expand`` doublings or halvings,
    or after ``max_steps`` evaluations.
    """
    q = float(start)
    if not (math.isfinite(q) and q > 0):
        raise ValueError("the search starts from a positive scale")
    r = f(q)
    steps = 1
    if abs(r - target) <= tol:
        return q, r, q, q, steps, True
    if r > target:                               # the scale is too small
        lo, hi = q, math.inf
        for _ in range(max_expand):
            q *= 2.0
            r = f(q)
            steps += 1
            if abs(r - target) <= tol:
                return q, r, lo, q, steps, True
            if r < target:
                hi = q
                break
            lo = q
        if not math.isfinite(hi):
            return q, r, lo, hi, steps, False
    else:                                        # the scale is too large: is the target reachable at all?
        hi = q
        r_zero = f(0.0)
        steps += 1
        if abs(r_zero - target) <= tol or r_zero < target:
            return 0.0, r_zero, 0.0, hi, steps, abs(r_zero - target) <= tol
        lo = 0.0
        for _ in range(max_expand):
            q *= 0.5
            r = f(q)
            steps += 1
            if abs(r - target) <= tol:
                return q, r, q, hi, steps, True
            if r > target:
                lo = q
                break
            hi = q
        if lo == 0.0:
            return q, r, lo, hi, steps, False
    while steps < max_steps:
        q = math.sqrt(lo * hi)
        r = f(q)
        steps += 1
        if abs(r - target) <= tol:
            return q, r, lo, hi, steps, True
        if r > target:
            lo = q
        else:
            hi = q
    return q, r, lo, hi, steps, False


class Calibrated(NamedTuple):
    """One calibrated value.  ``parameter``: 'lambda', 'sigma_M' or 'sigma_L'; ``rel``: the target level;
    ``rho``: the cell's rho for sigma_L, None for a value of a level; ``value``: the calibrated value;
    ``achieved``: the mean over the calibration replicates of the split-half reliability at the value;
    ``lo``, ``hi``: the last bracket of the search, in the units of the value; ``steps``: evaluations of the
    mean reliability; ``reached``: |achieved - rel| <= the tolerance; ``n_replicates``; ``label``: the stream."""

    parameter: str
    rel: float
    rho: float | None
    value: float
    achieved: float
    lo: float
    hi: float
    steps: int
    reached: bool
    n_replicates: int
    label: str


def _same(a, b) -> bool:
    return abs(float(a) - float(b)) < 1e-9


@dataclass(frozen=True)
class Calibration:
    """The calibrated values of arm H on one structure: ``values`` holds one :class:`Calibrated` per level for
    lambda and for sigma_M and one per cell for sigma_L; ``tol`` is the tolerance of the search."""

    values: tuple[Calibrated, ...]
    tol: float = TOL

    def get(self, parameter: str, rel: float, rho: float | None = None) -> Calibrated:
        """The calibrated value of a parameter at a level (and, for sigma_L, a rho)."""
        for c in self.values:
            if c.parameter == parameter and _same(c.rel, rel) and (c.rho is None or
                                                                   (rho is not None and _same(c.rho, rho))):
                return c
        raise KeyError(f"no calibrated {parameter} at rel = {rel}" + ("" if rho is None else f", rho = {rho}"))

    def params(self, rho: float, rel: float) -> Params:
        """The parameters of the cell (rho, rel)."""
        return Params(float(rho), self.get("lambda", rel).value, self.get("sigma_L", rel, rho).value,
                      self.get("sigma_M", rel).value)

    @property
    def reached(self) -> bool:
        """True when every target was reached within the tolerance."""
        return all(c.reached for c in self.values)

    def rows(self) -> list[dict]:
        """One dict per calibrated value, with the fields of :class:`Calibrated` (rho None for a level)."""
        return [c._asdict() for c in self.values]

    @classmethod
    def from_rows(cls, rows: Iterable[dict], tol: float = TOL) -> "Calibration":
        """The calibration from the rows of :meth:`rows` (as read back from a table)."""
        out = []
        for r in rows:
            rho = r["rho"]
            rho = None if rho is None or rho == "" or (isinstance(rho, float) and math.isnan(rho)) else float(rho)
            reached = r["reached"]
            reached = reached.strip().lower() == "true" if isinstance(reached, str) else bool(reached)
            out.append(Calibrated(str(r["parameter"]), float(r["rel"]), rho, float(r["value"]),
                                  float(r["achieved"]), float(r["lo"]), float(r["hi"]), int(r["steps"]),
                                  reached, int(r["n_replicates"]), str(r["label"])))
        return cls(tuple(out), tol)


def _start_lambda(rel: float) -> float:
    return 2.0 * (1.0 - rel) / rel


def _start_sigma_m2(rel: float) -> float:
    """sigma^2 = V (1 - rel) / (2 rel) with V = 1: the closed form of ``sim.assoc_dgp`` at W_h = 1/2."""
    return (1.0 - rel) / (2.0 * rel)


def _start_sigma_l2(rel: float) -> float:
    return 0.015 * (1.0 - rel) / rel


def calibrate_level(structure: Structure, V, rng: np.random.Generator, rel: float, n_replicates: int,
                    tol: float = TOL, label: str = "") -> tuple[Calibrated, Calibrated]:
    """lambda and sigma_M of a reliability level: ``n_replicates`` replicates drawn at rho = 0 from ``rng``, one
    after the other; ``V`` (D, 2 R) the halves of the R calibration splits.  Returns the two calibrated values."""
    lay = layout(structure)
    V = _halves(V, structure.D)
    A = donor_weights(V, structure.w).T                                          # (D, 2 R)
    base = []
    for _ in range(n_replicates):
        d = draw(Params(0.0), structure, rng)
        parts = score_c.model_parts(d.mu, d.noise, lay.rows, lay.v0, VAR_B, VAR_U, V)
        base.append((parts, d.T_M, d.E_M))

    def rel_c(lam: float) -> float:
        return float(np.mean([split_reliability(score_c.combine(*parts, lam)) for parts, _, _ in base]))

    def rel_m(q: float) -> float:
        s = math.sqrt(q)
        return float(np.mean([split_reliability(t[:, None] + s * (E @ A)) for _, t, E in base]))

    q, r, lo, hi, steps, ok = solve(rel_c, rel, _start_lambda(rel), tol)
    lam = Calibrated("lambda", float(rel), None, q, r, lo, hi, steps, ok, n_replicates, label)
    q, r, lo, hi, steps, ok = solve(rel_m, rel, _start_sigma_m2(rel), tol)
    sigma_m = Calibrated("sigma_M", float(rel), None, math.sqrt(q), r, math.sqrt(lo), math.sqrt(hi), steps, ok,
                         n_replicates, label)
    return lam, sigma_m


def calibrate_cell(structure: Structure, V, rng: np.random.Generator, rho: float, rel: float, n_replicates: int,
                   tol: float = TOL, label: str = "") -> Calibrated:
    """sigma_L of the cell (rho, rel): ``n_replicates`` replicates drawn at the cell's rho from ``rng``, one after
    the other; ``V`` (D, 2 R) the halves of the R calibration splits."""
    V = _halves(V, structure.D)
    A = donor_weights(V, structure.w).T
    base = []
    for _ in range(n_replicates):
        d = draw(Params(float(rho)), structure, rng)
        sign = _sign(d.r0[:, None] + (XI_SCALE * _INV_SQRT2) * (d.E_xi @ A)).astype(np.int8)
        base.append((sign, d.base_L, d.E_L))

    def rel_l(q: float) -> float:
        s = math.sqrt(q) * _INV_SQRT2
        return float(np.mean([split_reliability(sign * (b[:, None] + s * (E @ A))) for sign, b, E in base]))

    q, r, lo, hi, steps, ok = solve(rel_l, rel, _start_sigma_l2(rel), tol)
    return Calibrated("sigma_L", float(rel), float(rho), math.sqrt(q), r, math.sqrt(lo), math.sqrt(hi), steps, ok,
                      n_replicates, label)


def calibrate(inputs: Inputs, rng_for: Callable[[str], np.random.Generator] = common.rng, *,
              levels: Sequence[float] = grid.REL_H, rhos: Sequence[float] = RHOS,
              n_level: int = grid.H_CALIB_LEVEL_REPS, n_cell: int = grid.H_CALIB_CELL_REPS,
              tol: float = TOL) -> Calibration:
    """The calibration of arm H on the main structure of ``inputs`` and its 50 application splits
    (``sim.assoc_dgp``; module docstring).  ``rng_for`` gives the generator of a stream label; the labels are
    ``sim.assoc.H.calib.rel=<rel>`` (lambda and sigma_M of a level, ``n_level`` replicates at rho = 0) and
    ``sim.assoc.H.calib.rho=<rho>,rel=<rel>`` (sigma_L of a cell, ``n_cell`` replicates).  The result depends
    on nothing but the inputs and the streams.  At the size of the real structure the kept draws of a level take
    about 5 GB (three (n, 100) arrays per replicate for C, one for M)."""
    structure = inputs.main
    V = sp.halves_matrix(inputs.split_half)
    values: list[Calibrated] = []
    for rel in levels:
        label = grid.h_calib_label(rel)
        values.extend(calibrate_level(structure, V, rng_for(label), rel, n_level, tol, label))
    for rel in levels:
        for rho in rhos:
            label = grid.h_calib_label(rel, rho)
            values.append(calibrate_cell(structure, V, rng_for(label), rho, rel, n_cell, tol, label))
    return Calibration(tuple(values), tol)


# ----------------------------------------------------------------------------
# Truths
# ----------------------------------------------------------------------------


class Truth(NamedTuple):
    """The truth of one pair at one rho: the mean of the Pearson correlations of the rank-inverse-normal
    population values over the draws, its Monte Carlo standard error (SD / sqrt(draws)) and the draws."""

    rho: float
    pair: str
    value: float
    mc_se: float
    n_draws: int


@dataclass(frozen=True)
class Truths:
    """The arm-H truths of a structure: one :class:`Truth` per rho and pair ('CL', 'LM')."""

    values: tuple[Truth, ...]

    def get(self, rho: float, pair: str) -> Truth:
        for t in self.values:
            if _same(t.rho, rho) and t.pair == pair:
                return t
        raise KeyError(f"no truth of the pair {pair!r} at rho = {rho}")

    def value(self, rho: float, pair: str) -> float:
        return self.get(rho, pair).value

    def rows(self) -> list[dict]:
        return [t._asdict() for t in self.values]

    @classmethod
    def from_rows(cls, rows: Iterable[dict]) -> "Truths":
        return cls(tuple(Truth(float(r["rho"]), str(r["pair"]), float(r["value"]), float(r["mc_se"]),
                               int(r["n_draws"])) for r in rows))


def truth_draws(structure: Structure, rng: np.random.Generator, rhos: Sequence[float] = RHOS,
                n_draws: int = grid.H_TRUTH_DRAWS) -> np.ndarray:
    """The correlations of the rank-inverse-normal population values of each draw: float (n_draws, len(rhos), 2),
    the last axis (T^C, T^L) and (T^L, T^M).  Per draw the latent base of step 1 comes from ``rng``; every rho
    uses the same base."""
    mix = [mixing(rho) for rho in rhos]
    out = np.empty((n_draws, len(mix), 2))
    for i in range(n_draws):
        base = latent_base(structure, rng)
        for k, A in enumerate(mix):
            t = est.rin(np.column_stack(population(base @ A.T, structure.K)))
            out[i, k, 0] = est.pearson(t[:, 0], t[:, 1])
            out[i, k, 1] = est.pearson(t[:, 1], t[:, 2])
    return out


def truths(structure: Structure, rng: np.random.Generator, rhos: Sequence[float] = RHOS,
           n_draws: int = grid.H_TRUTH_DRAWS) -> Truths:
    """The arm-H truths (``sim.assoc_dgp``): per rho and pair the mean over ``n_draws`` draws of the Pearson
    correlation of the rank-inverse-normal population values, with its Monte Carlo standard error.  ``rng`` is
    the one generator of ``sim.assoc.H.truth`` (:data:`sagmb.sim.assoc.design.H_TRUTH`)."""
    r = truth_draws(structure, rng, rhos, n_draws)
    mean = r.mean(axis=0)
    se = r.std(axis=0, ddof=1) / math.sqrt(n_draws) if n_draws > 1 else np.full(mean.shape, np.nan)
    return Truths(tuple(Truth(float(rho), pair, float(mean[k, p]), float(se[k, p]), int(n_draws))
                        for k, rho in enumerate(rhos) for p, pair in enumerate(PAIRS)))
