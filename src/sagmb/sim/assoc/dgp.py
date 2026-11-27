"""Generator of the C4 simulation, arms A to G (``sim.assoc_dgp``).

No cell is simulated.  A replicate draws, on the bipartite TF-target graph of a structure, the population values
of two properties X and Y of every edge and one error per edge and donor; the score of a half is the population
value plus the weighted mean of the errors of the half's donors.  Arm H (score-generated errors) has its own
module.

Keys followed:

* ``sim.assoc_dgp``: T^X_e = alpha^X_a + beta^X_c + gamma^X_e with the variance shares of the cell (TF, target,
  edge), each component correlated rho across X and Y; in arm C only alpha is correlated, with correlation
  rho / s_T.  X^(h)_e = T^X_e + delta Q_e + sigma_X g_e epsilon^X(h)_e, epsilon^X(h)_e the weighted mean of the
  donor errors eta^X_ej over the half, eta^X_ej = (sqrt(s_T) a^X_{a j} + sqrt(s_G) b^X_{c j} + sqrt(s_E)
  g^X_{e j}) / sqrt(w_j).  sigma_X by bisection so that the expected split-half reliability, averaged on the
  Fisher-z scale over the 50 application splits, equals rel_X (:func:`calibrate_sigma`).  Arm B: the nuisance Q
  and the scale g_e from the covariate Z_e, and the observed covariate G^(h).  Arm D: the error xi shared by all
  halves.  Arm E: Y observed above a threshold.  Truths (:func:`truths`).
* ``sim.assoc_grid``: the factors of each arm come with the cell (``sagmb.sim.assoc.design.Cell``): rho, the two
  reliabilities, omega (arm A), pi (arm E), the structure (arm G), the shares, delta and psi.
* ``sim.assoc_structure``: the graph, the donor weights and Z_e of a ``sagmb.sim.assoc.inputs.Structure``.

Half-scores are a function of a weight matrix ``V`` of shape ``(D, H)``: ``V[j, h]`` is the multiplicity of donor
j in half h (0 when absent).  The 50 splits, the halves of the bootstrap replicates (with copies) and the full
data (a column of ones) all go through :func:`half_scores`, on the same donor errors.  With u_ej = sqrt(w_j)
eta_ej (unit variance),

    epsilon(h)_e = sum_j V[j, h] w_j eta_ej / sum_j V[j, h] w_j = sum_j C[j, h] u_ej,
    C[j, h] = V[j, h] sqrt(w_j) / sum_i V[i, h] w_i,     var epsilon(h)_e = v_h = sum_j C[j, h]^2

(:func:`half_design`); v_h = 1 / W_h for a half without copies and 1 for the full data.  The scores of all halves
are one matrix product per property.

The draws of a replicate, all from the one generator passed to :func:`draw`, in this order (standard normal
arrays; D donors, n_T TFs, n_G targets, n edges):

1. ``(2, n_T)``, ``(2, n_G)``, ``(2, n)``: the TF, target and edge components of the population values; row 0
   gives the X component and row 1 the part of the Y component that is independent of it;
2. ``(D, n_T)``, ``(D, n_G)``, ``(D, n)``: the donor-error components a, b, g of X;
3. the same three arrays for the part of the Y errors that is independent of the X errors;
4. arm B only: ``(n_T,)``, ``(n_G,)``, ``(n,)`` for zeta, then ``(n,)``, the noise of the full-data covariate;
5. arm D only: ``(n_T,)``, ``(n_G,)``, ``(n,)`` for xi.

The noise n^(h) of the observed covariate of a half (arm B) is not drawn here: the caller draws it from the
generator of the split or of the bootstrap replicate (:func:`covariate_noise` fixes the order) and passes it.

Readings, where the text leaves a choice:

* the donor errors carry the shares of the cell, as the population values do: in arm F (0.4, 0.2, 0.4), so that
  the half-scores have the arm's node shares at every reliability.  The printed error formula holds 0.2, 0.1 and
  0.7 in every arm: a departure from the literal text;
* V_X = var(T^X) = 1 in every arm (in arm B the key says so; elsewhere delta = 0), the model variance and not
  the variance realised over the edges; the formula sets sigma in every arm, arm D included, and in arm E rel_Y
  is the reliability of the latent Y;
* the bisection runs on [0, s], s = sqrt(V (1 - rel) / (2 rel)) (the solution at W_h = 1/2, an upper bound of
  the solution for any other split), and returns the first midpoint whose expected reliability is within 1e-4
  of rel; s itself when the halves are equal;
* a half with copies: the threshold of arm E and the standardised errors of the covariate of arm B use v_h in
  place of 1 / W_h, so that every half has the cell's prevalence and unit-variance standardised errors;
* the standardised half error of the covariate is epsilon(h) / sqrt(v_h), without the scale g_e; nu^(h) uses the
  errors of X and Y of the same half, and has unit variance because omega = 0 in arm B;
* arm B: the same Q enters X and Y; zeta and xi have the shares (0.2, 0.1, 0.7) in every arm, as printed;
* the full-data covariate of arm B (for the comparator that residualises on it) has its own noise, drawn with
  the replicate's data.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Sequence

import numpy as np
from scipy import special

from sagmb.sim.assoc import design as grid
from sagmb.sim.assoc.inputs import Inputs, Structure

TOL_REL = 1e-4                      # tolerance of the bisection for sigma, in reliability
MAX_BISECTIONS = 200
ARMS = ("A", "B", "C", "D", "E", "F", "G")
NUISANCE_SHARES = grid.SHARES       # shares of zeta (arm B) and xi (arm D): 0.2 / 0.1 / 0.7
Q_ON_Z = 0.5                        # Q_e = 0.5 Z_e + sqrt(0.75) zeta_e
G_ON_NU = 0.3                       # G^(h)_e = Q_e + 0.3 nu^(h)_e
NU_ON_E = 0.3                       # nu^(h) = 0.3 e^X + 0.3 e^Y + sqrt(0.82) n^(h)
NU_ON_N = math.sqrt(1.0 - 2 * NU_ON_E ** 2)


# ----------------------------------------------------------------------------
# sigma: the expected split-half reliability and its bisection
# ----------------------------------------------------------------------------


def split_half_corr(sigma, W1, W2, V: float = 1.0, g2: float = 1.0):
    """The expected correlation of the two half-scores of a property over the edges:
    V / sqrt((V + sigma^2 g2 / W_1)(V + sigma^2 g2 / W_2)), V the variance of the population values and W_1, W_2
    the half weights.  For halves with copies pass 1 / v_h in place of W_h.  Arrays broadcast."""
    s2 = np.square(sigma) * g2
    return V / np.sqrt((V + s2 / np.asarray(W1, dtype=float)) * (V + s2 / np.asarray(W2, dtype=float)))


def expected_reliability(sigma: float, split_W, V: float = 1.0, g2: float = 1.0) -> float:
    """The expected split-half reliability at ``sigma``, averaged on the Fisher-z scale over the splits:
    tanh(mean_r atanh(corr_r)), ``split_W`` float ``(R, 2)`` the half weights of the splits."""
    W = np.asarray(split_W, dtype=float)
    if W.ndim != 2 or W.shape[1] != 2 or not len(W) or (W <= 0).any():
        raise ValueError("the half weights are positive, one row (W_1, W_2) per split")
    with np.errstate(divide="ignore"):              # sigma = 0: every correlation is 1 and so is the average
        return float(np.tanh(np.mean(np.arctanh(split_half_corr(sigma, W[:, 0], W[:, 1], V, g2)))))


def sigma_equal_halves(rel: float, V: float = 1.0) -> float:
    """sigma at W_h = 1/2: sqrt(V (1 - rel) / (2 rel))."""
    if not 0.0 < rel < 1.0:
        raise ValueError(f"a reliability is in (0, 1), not {rel!r}")
    return math.sqrt(V * (1.0 - rel) / (2.0 * rel))


def calibrate_sigma(rel: float, split_W, V: float = 1.0, tol: float = TOL_REL) -> float:
    """sigma such that :func:`expected_reliability` over the splits equals ``rel`` within ``tol``, by bisection.

    The expected reliability falls as sigma grows and, at a given sigma, is largest for equal halves; so the
    solution lies in (0, s], s = :func:`sigma_equal_halves`.  Returned: s when its reliability is within ``tol``
    (equal halves give it exactly), else the first midpoint of the bisection of [0, s] within ``tol``.
    """
    hi = sigma_equal_halves(rel, V)
    if abs(expected_reliability(hi, split_W, V) - rel) <= tol:
        return hi
    lo = 0.0
    for _ in range(MAX_BISECTIONS):
        mid = 0.5 * (lo + hi)
        value = expected_reliability(mid, split_W, V)
        if abs(value - rel) <= tol:
            return mid
        if value > rel:
            lo = mid
        else:
            hi = mid
    raise ValueError("the bisection for sigma did not reach its tolerance")


# ----------------------------------------------------------------------------
# Parameters of a cell
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Params:
    """The generator constants of a cell.

    ``J``: the structure the cell runs on.  ``shares``: (s_T, s_G, s_E) of the population values and of the donor
    errors.  ``corr``: the correlation across X and Y of the TF, target and edge components of the population
    values ((rho, rho, rho); arm C: (rho / s_T, 0, 0)).  ``sigma_x``, ``sigma_y``: calibrated on the application
    splits with the variances ``V_x``, ``V_y``.  ``truth``: rho_marg = (rho + delta^2) / (1 + delta^2), which is
    rho when delta = 0 and the latent rho in arm E; ``truth_partial``: rho.
    """
    cell_id: str
    arm: str
    J: int
    rho: float
    rel_x: float
    rel_y: float
    shares: tuple[float, float, float]
    corr: tuple[float, float, float]
    omega: float
    delta: float
    psi: float
    pi: float | None
    sigma_x: float
    sigma_y: float
    V_x: float
    V_y: float
    truth: float
    truth_partial: float


def truths(rho: float, delta: float = 0.0) -> tuple[float, float]:
    """(rho_marg, rho_partial) of ``sim.assoc_dgp``: corr(T^X + delta Q, T^Y + delta Q) = (rho + delta^2) /
    (1 + delta^2) for unit-variance T and Q, and rho."""
    return (rho + delta ** 2) / (1.0 + delta ** 2), float(rho)


def prepare(cell: grid.Cell, inputs: Inputs) -> Params:
    """The constants of a cell of arms A to G: sigma_X and sigma_Y from the 50 application splits of ``inputs``
    (:func:`calibrate_sigma` with V = 1) and the truths.  Deterministic: nothing is drawn."""
    if cell.arm not in ARMS:
        raise ValueError(f"arm {cell.arm} has its own generator; this module serves arms {ARMS[0]} to {ARMS[-1]}")
    s_T, s_G, s_E = (float(s) for s in cell.shares)
    if abs(s_T + s_G + s_E - 1.0) > 1e-12 or min(s_T, s_G, s_E) < 0:
        raise ValueError("the variance shares are non-negative and sum to 1")
    corr = (cell.rho / s_T, 0.0, 0.0) if cell.arm == "C" else (cell.rho,) * 3
    if max(abs(c) for c in corr) > 1.0 + 1e-12:
        raise ValueError(f"cell {cell.cell_id}: a correlation of {max(corr)} between components")
    truth, partial = truths(cell.rho, cell.delta)
    V = 1.0                                     # var(T): the calibration variance of every arm
    return Params(cell_id=cell.cell_id, arm=cell.arm, J=int(cell.structure), rho=float(cell.rho),
                  rel_x=float(cell.rel_x), rel_y=float(cell.rel_y), shares=(s_T, s_G, s_E),
                  corr=tuple(min(1.0, c) for c in corr), omega=float(cell.omega), delta=float(cell.delta),
                  psi=float(cell.psi), pi=None if cell.pi is None else float(cell.pi),
                  sigma_x=calibrate_sigma(cell.rel_x, inputs.split_W, V),
                  sigma_y=calibrate_sigma(cell.rel_y, inputs.split_W, V), V_x=V, V_y=V, truth=truth,
                  truth_partial=partial)


# ----------------------------------------------------------------------------
# One replicate
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Data:
    """The draws of one replicate (arrays are read-only; n edges, D donors).

    ``T_x``, ``T_y``: float ``(n,)``, the population values.  ``E_x``, ``E_y``: float ``(D, n)``, the donor errors
    in unit variance, u_ej = sqrt(w_j) eta_ej (row j = donor j); eta is :attr:`eta_x`, :attr:`eta_y`.  ``w``:
    ``(D,)``, the donor weights.  Arm B: ``Q``, the nuisance; ``g``, the error scale g_e (mean of g^2 = 1);
    ``noise_full``, the noise of the full-data covariate; else None.  Arm D: ``xi``; else None.
    ``A_x``, ``A_y`` (``(D + 2, n)``) and, in arm B, ``A_g`` (``(D + 1, n)``) are the matrices that
    :func:`half_scores` multiplies: the donor errors (times g_e in arm B), the part of the score that no half
    changes, and a row of ones.
    """
    params: Params
    w: np.ndarray
    T_x: np.ndarray
    T_y: np.ndarray
    E_x: np.ndarray
    E_y: np.ndarray
    A_x: np.ndarray
    A_y: np.ndarray
    Q: np.ndarray | None = None
    g: np.ndarray | None = None
    xi: np.ndarray | None = None
    noise_full: np.ndarray | None = None
    A_g: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.T_x)

    @property
    def D(self) -> int:
        return len(self.w)

    @property
    def eta_x(self) -> np.ndarray:
        """eta^X_ej, float ``(D, n)``."""
        return self.E_x / np.sqrt(self.w)[:, None]

    @property
    def eta_y(self) -> np.ndarray:
        """eta^Y_ej, float ``(D, n)``."""
        return self.E_y / np.sqrt(self.w)[:, None]


def _node_sum(shares, node_a: np.ndarray, node_c: np.ndarray, edge: np.ndarray, tf: np.ndarray,
              tg: np.ndarray) -> np.ndarray:
    """sqrt(s_T) a[..., tf] + sqrt(s_G) c[..., tg] + sqrt(s_E) edge: unit-variance values with the node shares,
    written into ``edge`` (the last axis runs over the TFs, the targets and the edges)."""
    s_T, s_G, s_E = shares
    edge *= math.sqrt(s_E)
    edge += math.sqrt(s_T) * np.take(node_a, tf, axis=-1)
    edge += math.sqrt(s_G) * np.take(node_c, tg, axis=-1)
    return edge


def _mix(first: np.ndarray, second: np.ndarray, corr: float) -> np.ndarray:
    """corr x first + sqrt(1 - corr^2) x second, written into ``second``."""
    if corr == 0.0:
        return second
    second *= math.sqrt(max(0.0, 1.0 - corr * corr))
    second += corr * first
    return second


def draw(params: Params, structure: Structure, rng: np.random.Generator) -> Data:
    """One replicate of a cell on a structure, every draw from ``rng`` in the order of the module docstring."""
    if structure.J != params.J:
        raise ValueError(f"cell {params.cell_id} runs on the structure at J = {params.J}, not {structure.J}")
    tf, tg, n, D = structure.tf, structure.tg, structure.n, structure.D
    n_T, n_G = structure.n_T, structure.n_G

    # 1. population values: each component of Y = corr x the component of X + an independent part
    zT, zG, zE = rng.standard_normal((2, n_T)), rng.standard_normal((2, n_G)), rng.standard_normal((2, n))
    for z, c in zip((zT, zG, zE), params.corr):
        _mix(z[0], z[1], c)
    T = _node_sum(params.shares, zT, zG, zE, tf, tg)                    # (2, n): T^X, T^Y

    # 2. and 3. donor errors in unit variance, (D, n); Y = omega x the errors of X + an independent part
    rows = D + 2
    A_x, A_y = np.empty((rows, n)), np.empty((rows, n))
    for A in (A_x, A_y):
        a, b = rng.standard_normal((D, n_T)), rng.standard_normal((D, n_G))
        rng.standard_normal(out=A[:D])
        _node_sum(params.shares, a, b, A[:D], tf, tg)
    _mix(A_x[:D], A_y[:D], params.omega)
    E_x, E_y = A_x[:D], A_y[:D]
    base_x, base_y = T[0].copy(), T[1].copy()
    Q = g = xi = noise_full = A_g = None

    if params.arm == "B":
        # 4. nuisance, error scale and the matrix of the covariate
        zeta = _node_sum(NUISANCE_SHARES, rng.standard_normal(n_T), rng.standard_normal(n_G),
                         rng.standard_normal(n), tf, tg)
        noise_full = rng.standard_normal(n)
        Z = structure.Z
        Q = Q_ON_Z * Z + math.sqrt(1.0 - Q_ON_Z ** 2) * zeta
        g = np.exp(-0.5 * Z) / math.sqrt(float(np.mean(np.exp(-Z))))
        base_x += params.delta * Q
        base_y += params.delta * Q
        E_x, E_y = E_x.copy(), E_y.copy()
        A_g = np.empty((D + 1, n))
        np.add(E_x, E_y, out=A_g[:D])
        A_g[D] = Q
        A_x[:D] *= g
        A_y[:D] *= g
    if params.arm == "D":
        # 5. the error shared by every half and by the full data
        xi = _node_sum(NUISANCE_SHARES, rng.standard_normal(n_T), rng.standard_normal(n_G),
                       rng.standard_normal(n), tf, tg)
        base_y += params.sigma_y * math.sqrt(2.0 * params.psi) * xi
    A_x[D], A_y[D] = base_x, base_y
    A_x[D + 1], A_y[D + 1] = 1.0, 1.0
    out = Data(params=params, w=structure.w, T_x=T[0], T_y=T[1], E_x=E_x, E_y=E_y, A_x=A_x, A_y=A_y, Q=Q, g=g,
               xi=xi, noise_full=noise_full, A_g=A_g)
    for a in (out.T_x, out.T_y, out.E_x, out.E_y, out.A_x, out.A_y, out.Q, out.g, out.xi, out.noise_full, out.A_g):
        if a is not None:
            a.setflags(write=False)
    return out


# ----------------------------------------------------------------------------
# Half-scores
# ----------------------------------------------------------------------------


class Scores(NamedTuple):
    """The scores of H halves: ``X`` and ``Y`` float64 ``(n, H)``, stored column by column; ``G``, the observed
    covariate of arm B, the same shape, or None.  In arm E ``Y`` is the observed score max(Y - c_h, 0)."""
    X: np.ndarray
    Y: np.ndarray
    G: np.ndarray | None = None


def half_design(V, w) -> tuple[np.ndarray, np.ndarray]:
    """(C, v) of a set of halves: C[j, h] = V[j, h] sqrt(w_j) / sum_i V[i, h] w_i, float ``(D, H)``, so that
    epsilon(h)_e = sum_j C[j, h] u_ej; and v_h = sum_j C[j, h]^2 = sum_j V[j, h]^2 w_j / (sum_j V[j, h] w_j)^2,
    the variance of epsilon(h)_e (1 / W_h without copies, 1 for the full data).  ``V``: ``(D, H)`` multiplicities;
    a half without a donor is refused."""
    V = np.asarray(V, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if V.ndim != 2 or V.shape[0] != len(w) or (V < 0).any():
        raise ValueError("the halves are a matrix (donors, halves) of multiplicities")
    total = (V * w[:, None]).sum(axis=0)
    if (total <= 0).any():
        raise ValueError("a half without a donor has no score")
    C = V * np.sqrt(w)[:, None] / total
    return C, np.square(C).sum(axis=0)


def thresholds(params: Params, v) -> np.ndarray:
    """c_h of arm E: sqrt(V_Y + sigma_Y^2 v_h) Phi^-1(1 - pi), the threshold above which a share pi of the
    half-scores of Y lies (v_h = 1 / W_h without copies, 1 for the full data)."""
    if params.pi is None:
        raise ValueError("only arm E has a threshold")
    return np.sqrt(params.V_y + params.sigma_y ** 2 * np.asarray(v, dtype=float)) * special.ndtri(1.0 - params.pi)


def _product(coef: np.ndarray, A: np.ndarray) -> np.ndarray:
    """(coef' A)' as an ``(n, H)`` array stored column by column: column h = sum_i coef[i, h] A[i]."""
    return np.dot(coef.T, A).T


def half_scores(data: Data, V, noise=None, latent: bool = False) -> Scores:
    """The scores of the halves ``V`` (``(D, H)`` multiplicities; a column of ones is the full data).

    X^(h) = T^X + delta Q + sigma_X g_e epsilon^X(h) and the same for Y; arm D: Y^(h) = T^Y + sigma_Y (sqrt(2 psi)
    xi + sqrt(1 - psi) epsilon^Y(h)); arm E: Y^(h) is returned as max(Y^(h) - c_h, 0) (:func:`thresholds` at
    v_h), unless ``latent``.  Arm B with ``noise`` (standard normal, ``(n, H)``, :func:`covariate_noise`): also
    G^(h) = Q + 0.3 nu^(h), nu^(h) = 0.3 e^X + 0.3 e^Y + sqrt(0.82) n^(h), e = epsilon(h) / sqrt(v_h).
    """
    p, D = data.params, data.D
    C, v = half_design(V, data.w)
    H = C.shape[1]
    coef = np.empty((D + 2, H))
    coef[:D] = p.sigma_x * C
    coef[D], coef[D + 1] = 1.0, 0.0
    X = _product(coef, data.A_x)
    coef[:D] = (p.sigma_y * math.sqrt(1.0 - p.psi)) * C
    if p.arm == "E" and not latent:
        coef[D + 1] = -thresholds(p, v)
    Y = _product(coef, data.A_y)
    if p.arm == "E" and not latent:
        np.maximum(Y, 0.0, out=Y)
    G = None
    if p.arm == "B" and noise is not None:
        noise = np.asarray(noise, dtype=np.float64)
        if noise.shape != (data.n, H):
            raise ValueError(f"the covariate noise has the shape (edges, halves) = {(data.n, H)}, not {noise.shape}")
        coef = np.empty((D + 1, H))
        coef[:D] = (G_ON_NU * NU_ON_E) * C / np.sqrt(v)
        coef[D] = 1.0
        G = _product(coef, data.A_g)
        G += (G_ON_NU * NU_ON_N) * noise
    return Scores(X, Y, G)


def full_scores(data: Data, latent: bool = False) -> Scores:
    """The full-data scores, float ``(n,)`` each: :func:`half_scores` of a column of ones (every donor once); in
    arm B with the covariate noise of the replicate, in arm E with the threshold of the full data."""
    noise = None if data.noise_full is None else data.noise_full[:, None]
    s = half_scores(data, np.ones((data.D, 1)), noise, latent)
    return Scores(s.X[:, 0], s.Y[:, 0], None if s.G is None else s.G[:, 0])


def covariate_noise(generators: Sequence[np.random.Generator], n: int, per: int) -> np.ndarray:
    """The noise n^(h) of the observed covariate of arm B for the halves of several generators: from each
    generator in turn one array ``(per, n)`` of standard normals, row i for its i-th half (a split: half 1, half
    2; a bootstrap replicate: split 1 half 1, split 1 half 2, split 2 half 1, split 2 half 2).  Returns float
    ``(n, len(generators) x per)``, column k x per + i for half i of generator k: the column order of
    ``splits.halves_matrix`` (per = 2) and of the half columns of a bootstrap block (per = 4)."""
    out = np.empty((len(generators) * int(per), int(n)))
    for k, gen in enumerate(generators):
        gen.standard_normal(out=out[k * per:(k + 1) * per])
    return out.T
