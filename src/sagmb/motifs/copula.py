"""Latent correlation and factor fit of the zero-inflated Gaussian-copula k-factor null (N4), steps (1) to (4).

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``motifs.n4`` (1), (2): per gene the zero fraction pi_j = n0_j / n (:func:`zero_fractions`), midranks with the
  zeros as one tie block and normal scores w_ij = Phi^-1(r_ij / (n + 1)) (:func:`normal_scores`), R_W = the Pearson
  correlation matrix of the columns of W, each column centred by its mean and scaled to unit variance, float32,
  symmetrised (:func:`normal_corr`).  A column without variance has no correlation: it gets zero correlations and a
  unit diagonal and is counted (:func:`constant_columns`, ``Latent.n_constant``).
* ``motifs.n4`` (3): the bridge h(rho; pi_i, pi_j) = Corr(g_i(Z_i), g_j(Z_j)) for a standard bivariate normal with
  correlation rho, g_j(z) = z 1{z > q_j} + Phi^-1(pi_j / 2) 1{z <= q_j}, q_j = Phi^-1(pi_j) (:func:`bridge_h`),
  tabulated on the 20 x 20 x 81 grid of the key (:data:`PI_GRID`, :data:`RHO_GRID`, :func:`bridge_table`); for a
  pair the curve rho -> h is interpolated bilinearly in (pi_i, pi_j) and inverted in rho by monotone linear
  interpolation (:func:`bridge_invert`); pi_j above 0.995 is clipped to 0.995 in the bridge only and counted
  (:func:`n_pi_clipped`); the result is clipped to |rho| <= 0.99 with a unit diagonal.  :func:`hermite_rule` is
  the first-order rule R_W / (a_i a_j), a_j = Corr(g_j(Z), Z), the backup of the unit tests.
* ``motifs.n4`` (4): principal-axis factoring at k (:func:`factor`): start Psi_0 = clip(1 - max over j' != j of
  |rho_jj'|, 0.005, 1) (:func:`start_psi`) or the Psi that the caller passes (the full-data Psi at the same k for a
  fold fit); iterate Lambda = V_k diag(max(mu, 0))^(1/2) from the top-k eigenpairs of rho - Psi (``eigsh``, largest
  algebraic, started from the normalised vector of ones at the first iteration and from the normalised sum of the
  previous iteration's k eigenvectors afterwards) and Psi = clip(1 - ||lambda_j||^2, 0.005, 1) until
  max |Delta Psi| < 1e-5 or 30 iterations.  ``rho - Psi`` is the reduced correlation matrix: rho with its diagonal
  replaced by 1 - Psi.  The fit records its iteration count, whether it converged, the Heywood cases (Psi at 0.005)
  and the non-positive eigenvalues among the top k (the diagnostics of (8) that belong to a fit).
* ``motifs.jackknife``: a fold fit starts from the full-data Psi (``psi0``) and its loadings are rotated by the
  orthogonal Procrustes rotation onto the full-data loadings (:func:`procrustes`).
* ``motifs.closure_test``: the residual correlation R^U = rho - Lambda Lambda' and r^U_uv = R^U_uv /
  sqrt(R^U_uu R^U_vv) (:func:`resid_corr`, :func:`resid_pairs`); the diagonal of R^U is the clipped uniqueness Psi
  (equal to 1 - ||lambda_j||^2 except in a Heywood case).

Numerical settings that the keys leave open, fixed here:

* The bridge is computed by bivariate-normal integration in two steps: the inner integral over Z_j given Z_i = z in
  closed form (a normal with mean rho z and variance 1 - rho^2), the outer integral over z by a composite
  Gauss-Legendre rule (:data:`QUAD_PANELS` panels of :data:`QUAD_ORDER` nodes on each side of q_i, on
  [-:data:`QUAD_LIMIT`, :data:`QUAD_LIMIT`]).  Its error on the grid is below 1e-12.
* 'u on 81 equal steps' is read as 81 equally spaced values of u, both ends included, so that rho = 0 is a grid
  value (h = 0 there exactly).  The inversion is linear in rho between two grid values.  A curve is flat at its
  lower end when both genes have many zeros (the correlation of the two transformed variables has reached its
  lower limit); an R_W entry below the curve gives -0.99, as the clip of the key states.
* The eigenpairs come from ``scipy.sparse.linalg.eigsh`` on the float64 reduced matrix with tolerance
  :data:`EIG_TOL` and the default number of Lanczos vectors.  Each eigenvector is given the sign that makes its
  entry of largest magnitude positive, so that the loadings of a fit do not depend on the sign that the solver
  returns.

The bridge inversion is a compiled serial loop over the pairs (``numba.njit(cache=True)``); a plain numpy reference
is in the tests.  No function of this module draws a random number.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

PI_GRID = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.875, 0.9, 0.925, 0.95, 0.96, 0.97,
                    0.98, 0.99, 0.995])
PI_GRID.setflags(write=False)
N_RHO = 81
RHO_CLIP = 0.99
PI_CLIP = 0.995
PSI_FLOOR = 0.005
MAX_ITER = 30
TOL = 1e-5

# rho = tanh(u), u on 81 equally spaced values of [-atanh 0.99, atanh 0.99]: odd-symmetric with an exact 0
_HALF = (N_RHO - 1) // 2
RHO_GRID = np.tanh(math.atanh(RHO_CLIP) * (np.arange(-_HALF, _HALF + 1) / _HALF))
RHO_GRID[0], RHO_GRID[-1] = -RHO_CLIP, RHO_CLIP
RHO_GRID.setflags(write=False)

QUAD_LIMIT = 9.0               # the outer integral runs over [-9, 9]; the normal density is below 1e-17 outside
QUAD_PANELS = 32               # panels on each side of the threshold q_i
QUAD_ORDER = 16                # Gauss-Legendre nodes per panel
EIG_TOL = 1e-10                # relative accuracy asked of eigsh
_SQRT_2PI = math.sqrt(2.0 * math.pi)


class Latent(NamedTuple):
    """The latent correlation of a dataset: ``rho`` float32 ``(p, p)``, symmetric with a unit diagonal; the zero
    fractions ``pi``; the number of cells ``n``; the number of genes with pi above 0.995 (clipped in the bridge
    only); the number of genes without variance (zero correlations)."""
    rho: np.ndarray
    pi: np.ndarray
    n: int
    n_pi_clipped: int
    n_constant: int = 0


class Factors(NamedTuple):
    """A principal-axis fit: loadings ``lam`` float64 ``(p, k)``, uniquenesses ``psi`` ``(p,)`` (clipped to
    [0.005, 1]), ``k``, the number of iterations, whether max |Delta Psi| fell below 1e-5, the number of Heywood
    cases (Psi at 0.005) and the number of non-positive eigenvalues among the top k of the last iteration."""
    lam: np.ndarray
    psi: np.ndarray
    k: int
    iterations: int
    converged: bool
    n_heywood: int
    n_nonpositive: int


# ----------------------------------------------------------------------------
# Steps (1) and (2): zero fractions, normal scores, their correlation
# ----------------------------------------------------------------------------


def _cells_by_genes(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("a non-empty (cells, genes) matrix is needed")
    return X


def zero_fractions(X: np.ndarray) -> np.ndarray:
    """pi_j = n0_j / n: the share of zero cells of each gene (column) of ``X``; float64 ``(p,)``."""
    X = _cells_by_genes(X)
    return (X.shape[0] - np.count_nonzero(X, axis=0)) / float(X.shape[0])


def normal_scores(X: np.ndarray) -> np.ndarray:
    """Normal scores w_ij = Phi^-1(r_ij / (n + 1)) of the midranks r_ij of each column; float32 ``(n, p)``.

    Ties take the average rank, so the zeros of a gene are one tie block with the midrank (n0_j + 1) / 2.  Twice a
    midrank is an integer between 2 and 2n, so the scores are read from a table of these values; the genes are
    ranked in blocks of columns to bound the memory of a large dataset.
    """
    X = _cells_by_genes(X)
    n, p = X.shape
    table = np.zeros(2 * n + 2)
    table[1:-1] = ndtri(np.arange(1, 2 * n + 1) / (2.0 * (n + 1)))
    table = table.astype(np.float32)
    W = np.empty((n, p), dtype=np.float32)
    step = max(1, 2_000_000 // n)
    for lo in range(0, p, step):
        twice = rankdata(X[:, lo:lo + step], axis=0, method="average")
        twice *= 2.0
        W[:, lo:lo + step] = table[twice.astype(np.int32)]
    return W


def constant_columns(W: np.ndarray) -> np.ndarray:
    """bool ``(p,)``: the columns of ``W`` without variance (every entry equal)."""
    W = _cells_by_genes(W)
    return W.min(axis=0) == W.max(axis=0)


def normal_corr(W: np.ndarray) -> np.ndarray:
    """R_W: the Pearson correlation matrix of the columns of ``W``; float32 ``(p, p)``, symmetrised, unit diagonal.

    Each column is centred by its mean and scaled to unit variance (means and scales in float64, the products in
    float32).  A column without variance gets zero correlations and a unit diagonal (:func:`constant_columns`
    names these columns).
    """
    W = _cells_by_genes(W)
    const = constant_columns(W)
    mean = W.mean(axis=0, dtype=np.float64)
    U = np.asarray(W, dtype=np.float32) - mean.astype(np.float32)
    scale = np.sqrt(np.einsum("ij,ij->j", U, U, dtype=np.float64))
    scale[const | (scale <= 0)] = np.inf
    U *= (1.0 / scale).astype(np.float32)
    R = U.T @ U
    R = 0.5 * (R + R.T)
    np.clip(R, -1.0, 1.0, out=R)
    np.fill_diagonal(R, 1.0)
    return R


# ----------------------------------------------------------------------------
# Step (3): the bridge
# ----------------------------------------------------------------------------


def _margins(pi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(q, c, mean, var, a)`` of g(Z) for zero fractions ``pi`` in [0, 1): the threshold q = Phi^-1(pi), the
    value c = Phi^-1(pi / 2) of the zero block, E g(Z), Var g(Z) and a = Corr(g(Z), Z).  pi = 0 is g(z) = z
    (q = -inf, c set to 0)."""
    pi = np.asarray(pi, dtype=np.float64)
    if np.any(~np.isfinite(pi)) or np.any(pi < 0) or np.any(pi >= 1):
        raise ValueError("the zero fractions of the bridge must lie in [0, 1)")
    pos = pi > 0
    safe = np.where(pos, pi, 0.5)
    q = np.where(pos, ndtri(safe), -np.inf)
    c = np.where(pos, ndtri(safe / 2.0), 0.0)
    qf = np.where(pos, q, 0.0)
    dens = np.where(pos, np.exp(-0.5 * qf * qf) / _SQRT_2PI, 0.0)
    mean = dens + c * pi                                    # E[Z 1{Z > q}] = phi(q)
    second = (1.0 - pi) + qf * dens + c * c * pi            # E[Z^2 1{Z > q}] = 1 - pi + q phi(q)
    var = second - mean * mean
    a = ((1.0 - pi) + (qf - c) * dens) / np.sqrt(var)       # E[g(Z) Z] = 1 - pi + (q - c) phi(q)
    return q, c, mean, var, a


def _gauss_legendre(order: int, panels: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights of the composite Gauss-Legendre rule on [0, 1] with ``panels`` equal panels."""
    x, w = np.polynomial.legendre.leggauss(order)
    left = np.arange(panels) / panels
    nodes = (left[:, None] + (0.5 * (x + 1.0) / panels)[None, :]).ravel()
    weights = np.tile(0.5 * w / panels, panels)
    return nodes, weights


def bridge_h(rho, pi_i, pi_j, panels: int = QUAD_PANELS, order: int = QUAD_ORDER) -> np.ndarray:
    """h(rho; pi_i, pi_j) = Corr(g_i(Z_i), g_j(Z_j)) by bivariate-normal integration; the arguments broadcast.

    E[g_i(Z_i) g_j(Z_j)] = c_i int_{z <= q_i} phi(z) G_j(z) dz + int_{z > q_i} z phi(z) G_j(z) dz, with the inner
    integral in closed form: G_j(z) = E[g_j(Z_j) | Z_i = z] = m Phi(-t) + s phi(t) + c_j Phi(t), m = rho z,
    s = sqrt(1 - rho^2), t = (q_j - m) / s.  The outer integral takes the composite Gauss-Legendre rule on each
    side of q_i.  Needs |rho| < 1 and zero fractions in [0, 1); the rule is set for |rho| <= 0.99.
    """
    rho, pi_i, pi_j = np.broadcast_arrays(np.asarray(rho, dtype=np.float64), np.asarray(pi_i, dtype=np.float64),
                                          np.asarray(pi_j, dtype=np.float64))
    shape = rho.shape
    rho, pi_i, pi_j = rho.ravel(), pi_i.ravel(), pi_j.ravel()
    if np.any(~np.isfinite(rho)) or np.any(np.abs(rho) >= 1):
        raise ValueError("the bridge needs |rho| < 1")
    q_i, c_i, mean_i, var_i, _ = _margins(pi_i)
    q_j, c_j, mean_j, var_j, _ = _margins(pi_j)
    x, w = _gauss_legendre(order, panels)
    split = np.maximum(q_i, -QUAD_LIMIT)                    # pi_i = 0: the lower side is empty
    s = np.sqrt(1.0 - rho * rho)
    cross = np.empty(rho.size)
    step = max(1, 2_000_000 // x.size)
    for lo in range(0, rho.size, step):
        sl = slice(lo, lo + step)
        r_, s_, qj_, cj_, sp_ = rho[sl, None], s[sl, None], q_j[sl, None], c_j[sl, None], split[sl, None]
        total = 0.0
        for lower in (True, False):                         # z <= q_i (g_i = c_i), then z > q_i (g_i = z)
            start = -QUAD_LIMIT if lower else sp_
            width = (sp_ + QUAD_LIMIT) if lower else (QUAD_LIMIT - sp_)
            z = start + width * x[None, :]
            m = r_ * z
            t = (qj_ - m) / s_
            inner = m * ndtr(-t) + s_ * (np.exp(-0.5 * t * t) / _SQRT_2PI) + cj_ * ndtr(t)
            outer = np.exp(-0.5 * z * z) / _SQRT_2PI * inner * (c_i[sl, None] if lower else z)
            total = total + width[:, 0] * (outer @ w)
        cross[sl] = total
    return ((cross - mean_i * mean_j) / np.sqrt(var_i * var_j)).reshape(shape)


_TABLE: np.ndarray | None = None


def bridge_table() -> np.ndarray:
    """The bridge on the grid of the key: float64 ``(20, 20, 81)``, entry ``[a, b, m]`` = h(RHO_GRID[m];
    PI_GRID[a], PI_GRID[b]).  Symmetric in (a, b), non-decreasing in m (flat at its lower end where both zero
    fractions are large), exactly 0 at rho = 0.  Computed once per process (under a second) and kept in memory;
    read-only."""
    global _TABLE
    if _TABLE is None:
        ia, ib = np.triu_indices(PI_GRID.size)
        h = bridge_h(RHO_GRID[None, :], PI_GRID[ia][:, None], PI_GRID[ib][:, None])
        table = np.empty((PI_GRID.size, PI_GRID.size, N_RHO))
        table[ia, ib] = h
        table[ib, ia] = h
        table[:, :, _HALF] = 0.0
        if np.diff(table, axis=2).min() < -1e-12:
            raise RuntimeError("the bridge table is not monotone in rho")
        table = np.maximum.accumulate(table, axis=2)        # a flat stretch never steps down by rounding
        table.setflags(write=False)
        _TABLE = table
    return _TABLE


def n_pi_clipped(pi: np.ndarray) -> int:
    """The number of zero fractions above 0.995 (clipped to 0.995 in the bridge only)."""
    return int(np.count_nonzero(np.asarray(pi, dtype=np.float64) > PI_CLIP))


def _pi_cells(pi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Grid cell and weight of each zero fraction for the linear interpolation in pi: pi (clipped to 0.995) lies
    between ``PI_GRID[cell]`` and ``PI_GRID[cell + 1]`` with weight ``wt`` on the upper value."""
    pi = np.asarray(pi, dtype=np.float64)
    if pi.ndim != 1 or np.any(~np.isfinite(pi)) or np.any(pi < 0) or np.any(pi > 1):
        raise ValueError("the zero fractions must be a vector of values in [0, 1]")
    pc = np.minimum(pi, PI_CLIP)
    cell = np.clip(np.searchsorted(PI_GRID, pc, side="right") - 1, 0, PI_GRID.size - 2)
    wt = (pc - PI_GRID[cell]) / (PI_GRID[cell + 1] - PI_GRID[cell])
    return cell.astype(np.int64), np.clip(wt, 0.0, 1.0)


@njit(cache=True)
def _invert_pairs(RW, cell, wt, table, rho_grid, out):  # pragma: no cover - compiled
    """For every pair i < j: the curve m -> h(rho_m) at (pi_i, pi_j) is the bilinear interpolation of the four
    neighbouring table curves; a bisection finds the last grid value whose curve value is at most RW[i, j], and rho
    is interpolated linearly up to the next grid value.  A value outside the curve takes the end of the grid."""
    p = RW.shape[0]
    last = rho_grid.shape[0] - 1
    for i in range(p):
        out[i, i] = 1.0
        ai = cell[i]
        wi = wt[i]
        for j in range(i + 1, p):
            aj = cell[j]
            wj = wt[j]
            w00 = (1.0 - wi) * (1.0 - wj)
            w10 = wi * (1.0 - wj)
            w01 = (1.0 - wi) * wj
            w11 = wi * wj
            t00 = table[ai, aj]
            t10 = table[ai + 1, aj]
            t01 = table[ai, aj + 1]
            t11 = table[ai + 1, aj + 1]
            r = RW[i, j]
            lo = 0
            hi = last
            c_lo = w00 * t00[lo] + w10 * t10[lo] + w01 * t01[lo] + w11 * t11[lo]
            c_hi = w00 * t00[hi] + w10 * t10[hi] + w01 * t01[hi] + w11 * t11[hi]
            if r < c_lo:
                value = rho_grid[lo]
            elif r >= c_hi:
                value = rho_grid[hi]
            elif r != r:
                value = np.nan
            else:
                while hi - lo > 1:                          # c_lo <= r < c_hi throughout
                    mid = (lo + hi) >> 1
                    c_mid = w00 * t00[mid] + w10 * t10[mid] + w01 * t01[mid] + w11 * t11[mid]
                    if c_mid <= r:
                        lo = mid
                        c_lo = c_mid
                    else:
                        hi = mid
                        c_hi = c_mid
                value = rho_grid[lo] + (r - c_lo) / (c_hi - c_lo) * (rho_grid[hi] - rho_grid[lo])
            out[i, j] = value
            out[j, i] = value


def bridge_invert(RW: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """rho_tilde from R_W by the bridge: float32 ``(p, p)``, symmetric, |rho| <= 0.99, unit diagonal.

    For each pair the tabulated curve is interpolated bilinearly in (pi_i, pi_j) and inverted in rho by monotone
    linear interpolation; pi above 0.995 is clipped to 0.995 (:func:`n_pi_clipped` counts them); an R_W entry
    beyond the curve gives -0.99 or 0.99.  ``RW`` is symmetric and is read in its upper triangle.
    """
    RW = np.ascontiguousarray(RW, dtype=np.float32)
    if RW.ndim != 2 or RW.shape[0] != RW.shape[1]:
        raise ValueError("RW must be a square matrix")
    cell, wt = _pi_cells(pi)
    if cell.size != RW.shape[0]:
        raise ValueError("one zero fraction per gene is needed")
    out = np.empty(RW.shape, dtype=np.float32)
    _invert_pairs(RW, cell, wt, bridge_table(), RHO_GRID, out)
    return out


def hermite_rule(RW: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """The first-order Hermite rule rho = R_W / (a_i a_j), a_j = Corr(g_j(Z), Z), with the clips of the bridge
    (pi at 0.995, |rho| <= 0.99) and a unit diagonal; float32.  The backup of the unit tests."""
    a = _margins(np.minimum(np.asarray(pi, dtype=np.float64), PI_CLIP))[4]
    out = np.clip(np.asarray(RW, dtype=np.float64) / np.outer(a, a), -RHO_CLIP, RHO_CLIP).astype(np.float32)
    np.fill_diagonal(out, 1.0)
    return out


def latent_from_corr(RW: np.ndarray, pi: np.ndarray, n: int, n_constant: int = 0) -> Latent:
    """The latent correlation from a normal-score correlation matrix and the zero fractions of its genes."""
    pi = np.asarray(pi, dtype=np.float64)
    return Latent(bridge_invert(RW, pi), pi, int(n), n_pi_clipped(pi), int(n_constant))


def latent(X: np.ndarray) -> Latent:
    """Steps (1) to (3) on the expression matrix ``X`` (cells in rows): zero fractions, normal scores of the
    midranks, their correlation and the bridge."""
    X = _cells_by_genes(X)
    pi = zero_fractions(X)
    W = normal_scores(X)
    n_constant = int(np.count_nonzero(constant_columns(W)))
    return latent_from_corr(normal_corr(W), pi, X.shape[0], n_constant)


# ----------------------------------------------------------------------------
# Step (4): principal-axis factoring
# ----------------------------------------------------------------------------


def start_psi(rho: np.ndarray) -> np.ndarray:
    """Psi_0 = clip(1 - max over j' != j of |rho_jj'|, 0.005, 1); float64 ``(p,)``."""
    B = np.abs(np.asarray(rho))
    np.fill_diagonal(B, 0.0)
    return np.clip(1.0 - B.max(axis=1).astype(np.float64), PSI_FLOOR, 1.0)


def _fix_signs(V: np.ndarray) -> np.ndarray:
    """Each column with its entry of largest magnitude positive (the first such entry on a tie)."""
    top = np.abs(V).argmax(axis=0)
    sign = np.sign(V[top, np.arange(V.shape[1])])
    sign[sign == 0] = 1.0
    return V * sign


def top_eigenpairs(A: np.ndarray, k: int, v0: np.ndarray | None = None, tol: float = EIG_TOL,
                   ) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` largest (algebraic) eigenvalues of the symmetric matrix ``A``, in decreasing order, and their
    eigenvectors with the sign rule of :func:`_fix_signs`.

    ``eigsh`` (largest algebraic) started from ``v0`` (default: the normalised vector of ones).  A matrix with
    fewer than k + 2 rows takes the dense solver, which needs no start vector.
    """
    p = A.shape[0]
    if not 1 <= k <= p:
        raise ValueError(f"k must be between 1 and the number of genes, not {k}")
    if k >= p - 1:
        mu, V = eigh(A)
        mu, V = mu[::-1][:k], V[:, ::-1][:, :k]
    else:
        if v0 is None:
            v0 = np.full(p, 1.0 / math.sqrt(p))
        mu, V = eigsh(A, k=k, which="LA", v0=v0, tol=tol)
        order = np.argsort(-mu, kind="stable")
        mu, V = mu[order], V[:, order]
    return mu, _fix_signs(V)


def factor(rho: np.ndarray, k: int, psi0: np.ndarray | None = None) -> Factors:
    """Principal-axis factoring of the latent correlation ``rho`` at ``k`` factors (``motifs.n4`` (4)).

    ``psi0`` is the start Psi: None for a full-data fit or a fit at another k (:func:`start_psi`), the full-data
    Psi at the same k for a fold fit.  ``k = 0`` returns loadings of shape ``(p, 0)`` and Psi = 1.  The loadings
    and the Psi returned belong together: Psi = clip(1 - ||lambda_j||^2, 0.005, 1) of these loadings.
    """
    rho = np.asarray(rho)
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise ValueError("rho must be a square matrix")
    p = rho.shape[0]
    k = int(k)
    if k == 0:
        return Factors(np.zeros((p, 0)), np.ones(p), 0, 0, True, 0, 0)
    if psi0 is None:
        psi = start_psi(rho)
    else:
        psi = np.array(psi0, dtype=np.float64)
        if psi.shape != (p,) or np.any(~np.isfinite(psi)):
            raise ValueError("psi0 must hold one finite value per gene")
    A = np.array(rho, dtype=np.float64)
    diag = np.arange(p)
    v0 = None
    converged = False
    iterations = 0
    lam = np.zeros((p, k))
    mu = np.zeros(k)
    for iterations in range(1, MAX_ITER + 1):
        A[diag, diag] = 1.0 - psi
        mu, V = top_eigenpairs(A, k, v0)
        lam = V * np.sqrt(np.maximum(mu, 0.0))
        new = np.clip(1.0 - np.einsum("ij,ij->i", lam, lam), PSI_FLOOR, 1.0)
        change = float(np.max(np.abs(new - psi)))
        psi = new
        if change < TOL:
            converged = True
            break
        v0 = V.sum(axis=1)
        v0 /= np.linalg.norm(v0)
    return Factors(lam, psi, k, iterations, converged, int(np.count_nonzero(psi <= PSI_FLOOR)),
                   int(np.count_nonzero(mu <= 0)))


# ----------------------------------------------------------------------------
# Rotation of fold loadings, residual correlation
# ----------------------------------------------------------------------------


def procrustes(lam: np.ndarray, target: np.ndarray) -> np.ndarray:
    """``lam @ Q`` for the orthogonal Q that minimises ||lam Q - target||_F: Q = U V' from the singular value
    decomposition lam' target = U S V'."""
    lam = np.asarray(lam, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if lam.ndim != 2 or lam.shape != target.shape:
        raise ValueError("loadings and target must be matrices of the same shape")
    if lam.shape[1] == 0:
        return lam.copy()
    U, _, Vt = np.linalg.svd(lam.T @ target)
    return lam @ (U @ Vt)


def resid_corr(rho: np.ndarray, lam: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """r^U: the residual correlation R^U = rho - lam lam' with the clipped uniqueness ``psi`` on its diagonal,
    scaled to a unit diagonal, r^U_uv = R^U_uv / sqrt(psi_u psi_v); float32 ``(p, p)``."""
    lam32 = np.asarray(lam, dtype=np.float32)
    d = (1.0 / np.sqrt(np.asarray(psi, dtype=np.float64))).astype(np.float32)
    R = np.asarray(rho, dtype=np.float32) - lam32 @ lam32.T
    R *= d[:, None]
    R *= d[None, :]
    np.fill_diagonal(R, 1.0)
    return R


def resid_pairs(rho: np.ndarray, lam: np.ndarray, psi: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """r^U of the pairs ``(i[t], j[t])`` only (1 where i = j): the entries of :func:`resid_corr`, in float64."""
    i = np.asarray(i, dtype=np.intp)
    j = np.asarray(j, dtype=np.intp)
    lam = np.asarray(lam, dtype=np.float64)
    psi = np.asarray(psi, dtype=np.float64)
    r = np.asarray(rho)[i, j].astype(np.float64) - np.einsum("tk,tk->t", lam[i], lam[j])
    return np.where(i == j, 1.0, r / np.sqrt(psi[i] * psi[j]))
