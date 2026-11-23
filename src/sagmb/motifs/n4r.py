"""N4_k+R, the descriptive null 'k programs plus regulation without planted closure', and its simulation-only
variant N4+R_noTT.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``): ``motifs.n4_plus_r`` (every clause), ``motifs.scores`` and
``motifs.closure_test`` (the factor-adjusted score |r^U|), ``motifs.n4`` (the loadings, the column scaling, the zero
block and the ranks of a replicate; steps (1) to (3) for a pilot), ``motifs.streams`` and ``sim.motifs_streams`` (the
labels ``n4r_order``, ``n4r.rep<bbbb>.<graph|weights|latent>``, ``n4r_pilot.<j>`` and
``n4rnott.rep<bbbb>.<graph|weights|latent>``) and ``sim.motifs_methods`` (N4+R_noTT).

**The model.**  A replicate is Z* = F Lambda_k' + Psi_k^(1/2) U~ with the fitted Lambda_k and Psi_k, then the column
scaling, the zero block and the ranks of N4 (``n4.latent_values``, ``n4.rank_latent``, ``n4.rep_stats``).  N4 takes
independent standard normal columns for U~; here U~ = (I - c Gamma')^-1 eta is a standardised acyclic linear model
on a residual graph: U~_j = sum_a c gamma_aj U~_a + eta_j over the arcs a -> j, eta_j ~ N(0, omega_j), with
omega_j = 1 - Var(sum_a c gamma_aj U~_a), so that every U~_j has unit variance.

**Conventions.**  Genes are in id order with the ``n_tf`` TFs first.  An arc list is int32 ``(E, 2)`` with rows
(source, target); every source is a TF.  ``order[a]`` is the place of TF ``a`` in the random order pi_R (0 = first),
so a TF -> TF arc a -> b runs along pi_R when ``order[a] < order[b]``.  A graph of N4+R lists its TF -> TF arcs
first, then its TF -> non-TF arcs, each block sorted by (source, target).

**What :func:`prepare` does**, once per dataset and k:

1. The observed residual graph G^U_obs: the K pairs of C with the largest |r^U| (:func:`observed_graph`), r^U the
   residual latent correlation of ``copula.resid_corr`` at the fitted loadings, ties by the dataset's tie keys
   (``graph.top_edges``); the observed threshold tau^U_K is the |r^U| of the last pair taken.
2. Its orientation (:func:`orient`): a TF-TF edge runs from the TF that comes first in pi_R, a TF-non-TF edge from
   its TF.  pi_R is ``common.rng(streams.n4r_order()).permutation(n_tf)``, the TF at each place.
3. The weight pool: the signed r^U of the K edges.  r^U is scaled by the clipped Psi, so a pair at the lower clip
   of the bridge has |r^U| near 1 and a pair of a gene with a Heywood case can have |r^U| above 1; such values are
   in the pool as they are, and the variance floor below keeps the model defined.
4. The common factor c (:func:`calibrate` on :class:`Pilots`): the secant method on log c from c = 1 and c = 0.5
   (each step from the last two points), at most 4 evaluations in all, c kept in [0.25, 2] (a step outside is
   moved to the end), so that the median over 3 pilot replicates of the pilot threshold equals the observed
   tau^U_K; the evaluated c whose median is closest to the target is kept.  A pilot replicate is a replicate of
   the model: its graph, weights and latent draws all come from its one label, in this order: the swap chain is
   seeded with ``common.seed_for(label)``; then ``common.rng(label)`` gives ``integers(0, K, E)`` (the weights, as
   places in the pool), ``standard_normal((n, k))`` (F) and ``standard_normal((n, p))`` (the normals behind eta),
   both float32.  They are drawn once, so every evaluation uses the same draws and differs only in c.  The pilot
   threshold is the K-th largest |r^U| over C of the pilot's own bridged latent correlation: the zero fractions
   and the normal scores of the exact midranks of the pilot's zero-inflated data (:func:`zero_block_scores`), R_W
   of the TF columns against all columns and its bridge inversion (:func:`latent_block`), minus Lambda Lambda' at
   the fitted loadings and scaled by the fitted Psi (no refit); a gene with fewer than 5 cells above its zero
   block in the pilot has no ranked pair.

**What a replicate does** (:func:`residual`, :func:`replicate`): G_R = G^U_obs after 100|E| swap attempts
(:func:`rewire`); one weight per arc drawn with replacement from the pool (``integers(0, K, E)`` on the weights
label, entry e for row e of the arc list of G_R); omega and the unit variances solved in pi_R order, the TFs in
order and then the non-TFs (:func:`sem`); F and the normals from ``n4.draw`` on the latent label; then the N4
functions.

**The swap chain.**  One attempt draws an arc index uniformly from all arcs; its block (TF -> TF or TF -> non-TF)
is the block of the attempt, so a block is chosen in proportion to its number of arcs; a second index is drawn
uniformly from the arcs of that block, with replacement.  The two arcs exchange their targets, (u1 -> v1,
u2 -> v2) to (u1 -> v2, u2 -> v1).  The attempt is refused, and still counts, when the two indices are equal, when
a new arc is already present (this covers equal sources and equal targets), or, in the TF -> TF block, when a new
arc is a self-loop or runs against pi_R.  Every node keeps its out- and its in-degree within each block.  The move
that undoes a swap has the same probability as the swap, so the chain is symmetric and lazy and its stationary
law is uniform on the graphs it can reach.  The chain is compiled and serial, with one seed per graph
(``common.seed_for(label)``) and the generator of the graph-null kernels (splitmix64, exactly uniform bounded
draws).

**The variances.**  For a target j with parents a (all TFs) and b_a = c gamma_aj, Var(sum_a b_a U~_a) =
sum_{a, a'} b_a b_a' Sigma_aa', Sigma the covariance matrix of the TF values, which the recursion builds exactly:
for a TF t and a TF s before it in pi_R, Sigma_ts = sum_a b_a Sigma_as (eta_t is independent of every earlier
value), and Sigma_ts = 0 when t has no parent.  When omega_j = 1 - Var(.) falls below 0.05 the incoming weights of
j are multiplied by the common factor sqrt(0.95 / Var(.)), so that omega_j = 0.05, and the gene is counted.

**N4+R_noTT** (:func:`prepare_nott`, ``replicate(..., nott=True)``): a fresh graph per replicate with TF -> non-TF
arcs only (:func:`bipartite`): TF a gets as many targets as it has non-TF neighbours in the observed network G_obs
at kappa = 10, drawn uniformly without repeat (the targets with the smallest of one uniform key per TF and
non-TF, ``random((n_tf, p - n_tf))`` on the graph label).  It takes the pool and the calibrated c of N4+R on the
same dataset, runs no pilot, and draws its weights and latent values as N4+R does, on the ``n4rnott`` labels.
"""
from __future__ import annotations

import math
from typing import Callable, NamedTuple

import numpy as np
from numba import njit
from scipy.special import ndtri

from sagmb import common
from sagmb.motifs import copula, graph, n4, scores
from sagmb.motifs.copula import _pi_cells
from sagmb.motifs.swaps import _below

KAPPA = 10                  # the residual graph has K = kappa |T| edges
SWAP_FACTOR = 100           # swap attempts per arc of G^U_obs
OMEGA_FLOOR = 0.05          # the smallest innovation variance
N_PILOT = 3                 # pilot replicates of the calibration
C_START = (1.0, 0.5)        # start values of the secant method
C_MIN, C_MAX = 0.25, 2.0    # c is kept in this interval
MAX_EVALUATIONS = 4         # evaluations of the calibration in all, the two start values included


class Plan(NamedTuple):
    """What the replicates of one dataset and k share.

    ``edges`` is G^U_obs as an edge list in decreasing order of (|r^U|, key); ``arcs`` its orientation (the
    ``k_tt`` TF -> TF arcs first); ``order`` the place of each TF in pi_R; ``pool`` the signed r^U of the rows of
    ``edges``; ``c`` the calibrated factor; ``evaluations`` the pairs (c, median pilot threshold) in the order
    evaluated and ``pilot_taus`` the thresholds of the 3 pilots at each; ``target`` the observed tau^U_K.  For the
    variant without TF -> TF arcs (``nott``) ``out_deg`` holds the number of targets of each TF, and ``edges``,
    ``arcs`` and ``order`` are empty or None.
    """
    edges: np.ndarray
    arcs: np.ndarray
    k_tt: int
    order: np.ndarray | None
    pool: np.ndarray
    c: float
    evaluations: tuple[tuple[float, float], ...] = ()
    pilot_taus: tuple[tuple[float, ...], ...] = ()
    target: float = math.nan
    out_deg: np.ndarray | None = None
    nott: bool = False


class Sem(NamedTuple):
    """A solved residual model: the arcs ``src -> dst`` in a topological order (grouped by target, the TF targets
    in pi_R order, then the non-TF targets), their coefficients ``b`` (c gamma, times the factor of a target at
    the floor), the innovation variances ``omega`` ``(p,)``, the covariance matrix ``sigma`` of the TF values and
    the number of genes whose incoming weights were scaled to the floor."""
    src: np.ndarray
    dst: np.ndarray
    b: np.ndarray
    omega: np.ndarray
    sigma: np.ndarray
    n_floor: int


class Residual(NamedTuple):
    """The residual part of one replicate: programs ``F`` float32 ``(n, k)``, residual values ``U`` float32
    ``(n, p)`` with unit variances, the graph ``arcs``, its ``weights`` as drawn (before c), the solved model
    ``sem`` and the accepted share of the swap attempts (NaN without a chain)."""
    F: np.ndarray
    U: np.ndarray
    arcs: np.ndarray
    weights: np.ndarray
    sem: Sem
    accept: float


class Info(NamedTuple):
    """Counts of one replicate: genes with incoming weights scaled to omega = 0.05, columns of Z* divided by a
    value above 1 (``n4.latent_values``), the accepted share of the swap attempts, the arcs and the TF -> TF arcs
    of the graph."""
    n_floor: int
    n_scaled: int
    accept: float
    n_arcs: int
    n_tt: int


# ----------------------------------------------------------------------------
# The observed residual graph and its orientation
# ----------------------------------------------------------------------------


def observed_graph(model, n_tf: int, K: int, keys: np.ndarray, excluded: np.ndarray | None = None,
                   ) -> tuple[np.ndarray, np.ndarray, float]:
    """G^U_obs, its weight pool and the observed threshold: ``(edges, pool, tau)``.

    ``edges`` are the ``K`` pairs of C with the largest |r^U| in decreasing order of (|r^U|, key), r^U =
    ``copula.resid_corr(model.rho, model.lam, model.psi)``; ``pool`` (float64) the signed r^U of these pairs;
    ``tau`` the |r^U| of the last one.  ``excluded`` are the genes without a ranked pair (the constant-gene rule
    on the observed data).  Fewer than ``K`` edges come back only when fewer pairs are ranked.
    """
    r = copula.resid_corr(model.rho, model.lam, model.psi)[:int(n_tf)]
    edges = graph.top_edges(np.abs(r), keys, int(K), excluded)
    if len(edges) == 0:
        raise ValueError("the residual graph has no edge")
    pool = r[edges[:, 0], edges[:, 1]].astype(np.float64)
    return edges, pool, float(abs(pool[-1]))


def draw_order(label: str, n_tf: int) -> np.ndarray:
    """pi_R: int64 ``(n_tf,)``, the place of each TF; ``common.rng(label).permutation(n_tf)`` is the TF at each
    place."""
    order = np.empty(int(n_tf), dtype=np.int64)
    order[common.rng(label).permutation(int(n_tf))] = np.arange(int(n_tf))
    return order


def orient(edges: np.ndarray, order: np.ndarray, n_tf: int) -> tuple[np.ndarray, int]:
    """The arcs of an edge list: a TF-TF edge from the TF with the smaller place in ``order``, a TF-non-TF edge
    from its TF.  Returns ``(arcs, k_tt)``: the ``k_tt`` TF -> TF arcs first, each block sorted by (source,
    target)."""
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    a, b = e[:, 0].copy(), e[:, 1].copy()
    tt = b < n_tf
    back = np.zeros(len(e), dtype=bool)
    back[tt] = order[a[tt]] > order[b[tt]]
    a[back], b[back] = e[back, 1], e[back, 0]
    k = np.lexsort((b, a, ~tt))
    return np.ascontiguousarray(np.stack((a[k], b[k]), axis=1).astype(np.int32)), int(np.count_nonzero(tt))


# ----------------------------------------------------------------------------
# Graphs of the replicates
# ----------------------------------------------------------------------------


@njit(cache=True)
def _chain(arcs, k_tt, adj, order, attempts, seed):  # pragma: no cover - compiled
    """The swap chain on the rows ``arcs`` (the ``k_tt`` TF -> TF arcs first) and their adjacency ``adj[source,
    target]``; returns the number of accepted swaps."""
    k = arcs.shape[0]
    if k == 0:
        return 0
    uk = np.uint64(k)
    u_tt = np.uint64(k_tt)
    u_tn = np.uint64(k - k_tt)
    state = np.uint64(seed)
    accepted = 0
    for _ in range(attempts):
        state, i = _below(state, uk)
        if i < k_tt:
            state, j = _below(state, u_tt)
        else:
            state, j = _below(state, u_tn)
            j += k_tt
        if i == j:
            continue
        u1 = arcs[i, 0]
        v1 = arcs[i, 1]
        u2 = arcs[j, 0]
        v2 = arcs[j, 1]
        if adj[u1, v2] != 0 or adj[u2, v1] != 0:        # also equal sources and equal targets
            continue
        if i < k_tt and (order[u1] >= order[v2] or order[u2] >= order[v1]):     # a self-loop or against pi_R
            continue
        adj[u1, v1] = 0
        adj[u2, v2] = 0
        adj[u1, v2] = 1
        adj[u2, v1] = 1
        arcs[i, 1] = v2
        arcs[j, 1] = v1
        accepted += 1
    return accepted


def rewire(arcs: np.ndarray, k_tt: int, order: np.ndarray, n_tf: int, p: int, label: str,
           factor: float = SWAP_FACTOR) -> tuple[np.ndarray, float]:
    """G_R: the graph ``arcs`` (as :func:`orient` returns it) after ``factor`` x |E| swap attempts seeded with
    ``common.seed_for(label)``.  Row e of the result has the source of row e of ``arcs``.  Returns ``(arcs,
    accepted share of the attempts)``."""
    out = np.array(arcs, dtype=np.int32, order="C").reshape(-1, 2)
    adj = np.zeros((int(n_tf), int(p)), dtype=np.uint8)
    adj[out[:, 0], out[:, 1]] = 1
    attempts = int(factor * len(out))
    accepted = _chain(out, int(k_tt), adj, np.ascontiguousarray(order, dtype=np.int64), attempts,
                      np.uint64(common.seed_for(label)))
    return out, accepted / max(attempts, 1)


def tf_out_degrees(edges: np.ndarray, n_tf: int) -> np.ndarray:
    """int64 ``(n_tf,)``: the number of non-TF neighbours of each TF in an edge list."""
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    return np.bincount(e[e[:, 1] >= n_tf, 0], minlength=int(n_tf)).astype(np.int64)


def bipartite(out_deg: np.ndarray, n_tf: int, p: int, label: str) -> np.ndarray:
    """A random graph of TF -> non-TF arcs with the out-degrees ``out_deg``: one uniform key per (TF, non-TF)
    from ``common.rng(label).random((n_tf, p - n_tf))``; the targets of TF a are the ``out_deg[a]`` non-TFs with
    its smallest keys, a uniform draw without repeat.  Arcs sorted by (source, target)."""
    out_deg = np.asarray(out_deg, dtype=np.int64)
    n_non = int(p) - int(n_tf)
    if out_deg.shape != (int(n_tf),) or out_deg.min(initial=0) < 0 or out_deg.max(initial=0) > n_non:
        raise ValueError("one out-degree between 0 and the number of non-TFs is needed per TF")
    ranked = np.argsort(common.rng(label).random((int(n_tf), n_non)), axis=1, kind="stable")
    take = np.arange(n_non)[None, :] < out_deg[:, None]
    src = np.nonzero(take)[0]
    dst = ranked[take] + int(n_tf)
    k = np.lexsort((dst, src))
    return np.ascontiguousarray(np.stack((src[k], dst[k]), axis=1).astype(np.int32))


# ----------------------------------------------------------------------------
# The standardised residual model
# ----------------------------------------------------------------------------


@njit(cache=True)
def _solve(n_tf, src, dst, gamma, order, c, floor, sigma, omega, b):  # pragma: no cover - compiled
    """Innovation variances, coefficients and the TF covariance of the arcs in topological order (grouped by
    target).  Fills ``sigma`` (n_tf, n_tf), ``omega`` (p,) and ``b`` (E,); returns the genes at the floor."""
    m = src.shape[0]
    for j in range(omega.shape[0]):
        omega[j] = 1.0
    for t in range(n_tf):
        for s in range(n_tf):
            sigma[t, s] = 0.0
        sigma[t, t] = 1.0
    n_floor = 0
    e = 0
    while e < m:
        j = dst[e]
        end = e + 1
        while end < m and dst[end] == j:
            end += 1
        v = 0.0                                         # Var(sum_a c gamma_aj U_a)
        for x in range(e, end):
            bx = c * gamma[x]
            for y in range(e, end):
                v += bx * c * gamma[y] * sigma[src[x], src[y]]
        f = 1.0
        if 1.0 - v < floor:
            f = math.sqrt((1.0 - floor) / v)
            omega[j] = floor
            n_floor += 1
        else:
            omega[j] = 1.0 - v
        for x in range(e, end):
            b[x] = f * c * gamma[x]
        if j < n_tf:                                    # covariances of TF j with the TFs before it
            for s in range(n_tf):
                if order[s] < order[j]:
                    acc = 0.0
                    for x in range(e, end):
                        acc += b[x] * sigma[src[x], s]
                    sigma[j, s] = acc
                    sigma[s, j] = acc
        e = end
    return n_floor


@njit(cache=True)
def _fill(E, out, sd, src, dst, b):  # pragma: no cover - compiled
    """``out`` = the model values of each row of normals ``E``: the innovations sd_j E_ij, then the arcs in
    topological order.  ``out`` may be ``E``."""
    n, p = E.shape
    m = src.shape[0]
    for i in range(n):
        for j in range(p):
            out[i, j] = sd[j] * E[i, j]
        for e in range(m):
            out[i, dst[e]] += b[e] * out[i, src[e]]


def sem(arcs: np.ndarray, weights: np.ndarray, c: float, order: np.ndarray | None, n_tf: int, p: int,
        floor: float = OMEGA_FLOOR) -> Sem:
    """Solve the residual model of the arcs ``a -> j`` with weights gamma and the common factor ``c``:
    omega_j = 1 - Var(sum_a c gamma_aj U_a) in pi_R order (the TFs, then the non-TFs), with the incoming weights
    of a gene scaled by a common factor when omega_j would be below ``floor``.  ``order`` may be None for a graph
    without TF -> TF arcs."""
    arcs = np.asarray(arcs, dtype=np.int64).reshape(-1, 2)
    weights = np.asarray(weights, dtype=np.float64)
    n_tf, p = int(n_tf), int(p)
    if weights.shape != (len(arcs),):
        raise ValueError("one weight per arc is needed")
    to_tf = arcs[:, 1] < n_tf
    if order is None:
        if to_tf.any():
            raise ValueError("a graph with TF -> TF arcs needs the TF order")
        order = np.arange(n_tf)
    order = np.ascontiguousarray(order, dtype=np.int64)
    if np.any(order[arcs[to_tf, 0]] >= order[arcs[to_tf, 1]]):
        raise ValueError("a TF -> TF arc runs against the TF order")
    rank = np.where(to_tf, order[np.minimum(arcs[:, 1], n_tf - 1)], arcs[:, 1])
    k = np.lexsort((arcs[:, 0], rank))                  # TF targets by their place (below n_tf), then the others
    src = np.ascontiguousarray(arcs[k, 0], dtype=np.int32)
    dst = np.ascontiguousarray(arcs[k, 1], dtype=np.int32)
    sigma = np.empty((n_tf, n_tf))
    omega = np.empty(p)
    b = np.empty(len(k))
    n_floor = _solve(n_tf, src, dst, np.ascontiguousarray(weights[k]), order, float(c), float(floor), sigma, omega,
                     b)
    return Sem(src, dst, b, omega, sigma, int(n_floor))


def fill(model: Sem, E: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """U~ float32 ``(n, p)`` from the standard normals ``E`` float32 ``(n, p)``: eta_ij = sqrt(omega_j) E_ij and
    U~ = (I - B')^-1 eta by forward recursion over the arcs, row by row.  ``out`` (default: a new array) may be
    ``E`` itself."""
    E = np.ascontiguousarray(E, dtype=np.float32)
    if out is None:
        out = np.empty_like(E)
    _fill(E, out, np.sqrt(model.omega).astype(np.float32), model.src, model.dst, model.b.astype(np.float32))
    return out


# ----------------------------------------------------------------------------
# Steps (1) to (3) on the TF x V block of a dataset
# ----------------------------------------------------------------------------


@njit(cache=True)
def _invert_block(RW, cell, wt, table, rho_grid, out):  # pragma: no cover - compiled
    """The bridge inversion of ``copula.bridge_invert`` for the pairs (a, b) with a a TF (a row of ``RW``) and
    a < b: the same curve, bisection and arithmetic, so the same values.  ``out[a, b]`` and, for a TF b,
    ``out[b, a]``; a unit diagonal."""
    n_tf, p = RW.shape
    last = rho_grid.shape[0] - 1
    for i in range(n_tf):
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
                while hi - lo > 1:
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
            if j < n_tf:
                out[j, i] = value


def bridge_block(RW: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """The rows of ``copula.bridge_invert`` that belong to the TFs: float32 ``(n_tf, p)`` from the block ``RW``
    ``(n_tf, p)`` of R_W (TF columns against all columns; read where b > a) and the zero fractions of all genes.
    Entry ``[a, b]`` equals entry ``[a, b]`` of ``bridge_invert`` on the full matrix."""
    RW = np.ascontiguousarray(RW, dtype=np.float32)
    cell, wt = _pi_cells(pi)
    if RW.ndim != 2 or RW.shape[0] > RW.shape[1] or cell.size != RW.shape[1]:
        raise ValueError("a block (n_tf, p) of R_W and one zero fraction per gene are needed")
    out = np.empty(RW.shape, dtype=np.float32)
    _invert_block(RW, cell, wt, copula.bridge_table(), copula.RHO_GRID, out)
    return out


def zero_block_scores(Z: np.ndarray, pi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Steps (1) and (2) of ``motifs.n4`` on the zero-inflated data of the latent values ``Z`` float32 ``(n, p)``:
    the cells with z_ij <= q_j = Phi^-1(pi_j) are the zeros of gene j and the others keep the order of z, as in a
    replicate ranked by exact midranks (``n4.rank_blocks``).  Returns ``(W, n_zero)``: the normal scores
    Phi^-1(r / (n + 1)) of the midranks r (float32, the values of ``copula.normal_scores`` on such data) and the
    number of zeros of each gene."""
    Z = np.ascontiguousarray(Z, dtype=np.float32)
    n = Z.shape[0]
    twice, nonzero = n4.rank_blocks(Z, n4.thresholds(pi)[None, :], np.array([0, n]))
    twice *= 2.0                                            # twice a midrank is an integer between 2 and 2n
    table = np.zeros(2 * n + 2)
    table[1:-1] = ndtri(np.arange(1, 2 * n + 1) / (2.0 * (n + 1)))
    return table.astype(np.float32)[twice.astype(np.int32)], n - nonzero[0]


def latent_block(W: np.ndarray, pi: np.ndarray, n_tf: int) -> np.ndarray:
    """Step (3) of ``motifs.n4`` on the TF x V block: float32 ``(n_tf, p)``, the bridged latent correlation of
    each TF with every gene from the normal scores ``W`` and the zero fractions ``pi`` of a dataset (R_W of the
    TF columns against all columns, then the bridge inversion)."""
    return bridge_block(scores.corr_block(W, int(n_tf)), pi)


# ----------------------------------------------------------------------------
# Calibration of the common factor
# ----------------------------------------------------------------------------


class _Pilot(NamedTuple):
    arcs: np.ndarray
    weights: np.ndarray
    F: np.ndarray
    E: np.ndarray


class Pilots:
    """The pilot replicates of the calibration on one dataset: their graphs, weights and latent draws are drawn
    once (label ``streams.n4r_pilot(j)``, in the order of the module docstring), so :meth:`taus` is a function
    of c alone."""

    def __init__(self, model, n_tf: int, K: int, keys: np.ndarray, arcs: np.ndarray, k_tt: int,
                 order: np.ndarray, pool: np.ndarray, streams, n_pilot: int = N_PILOT):
        self.model, self.n_tf, self.K, self.keys, self.order = model, int(n_tf), int(K), keys, order
        self.p = len(model.pi)
        n, k = int(model.n), int(model.k)
        lam = np.asarray(model.lam, dtype=np.float32)
        self.ll = lam[:self.n_tf] @ lam.T                       # Lambda Lambda' of the TF rows
        self.d = (1.0 / np.sqrt(np.asarray(model.psi, dtype=np.float64))).astype(np.float32)
        self.pilots = []
        for j in range(n_pilot):
            label = streams.n4r_pilot(j)
            g_arcs, _ = rewire(arcs, k_tt, order, n_tf, self.p, label)
            gen = common.rng(label)
            weights = np.asarray(pool)[gen.integers(0, len(pool), len(g_arcs))]
            F = gen.standard_normal((n, k), dtype=np.float32)
            E = gen.standard_normal((n, self.p), dtype=np.float32)
            self.pilots.append(_Pilot(g_arcs, weights, F, E))
        self._buffer = np.empty((n, self.p), dtype=np.float32)

    def latent(self, j: int, c: float) -> np.ndarray:
        """Z* of pilot ``j`` at the factor ``c``, before the zero block: float32 ``(n, p)``."""
        pil = self.pilots[j]
        U = fill(sem(pil.arcs, pil.weights, c, self.order, self.n_tf, self.p), pil.E, out=self._buffer)
        return n4.latent_values(self.model, pil.F, U)[0]

    def tau(self, j: int, c: float) -> float:
        """The residual threshold of pilot ``j`` at ``c``: the K-th largest |r^U| over C of the bridged latent
        correlation of its zero-inflated data minus Lambda Lambda', scaled by the fitted Psi."""
        n = int(self.model.n)
        W, n_zero = zero_block_scores(self.latent(j, c), self.model.pi)
        R = latent_block(W, n_zero / n, self.n_tf)
        R -= self.ll
        R *= self.d[:self.n_tf, None]
        R *= self.d[None, :]
        np.abs(R, out=R)
        return _kth(R, self.keys, self.K, n - n_zero < graph.MIN_NONZERO)

    def taus(self, c: float) -> tuple[float, ...]:
        return tuple(self.tau(j, c) for j in range(len(self.pilots)))

    def median(self, c: float) -> float:
        return float(np.median(self.taus(c)))


def _kth(S: np.ndarray, keys: np.ndarray, K: int, excluded: np.ndarray | None) -> float:
    """The K-th largest score over the ranked pairs of C (the smallest ranked score when fewer are ranked)."""
    e = graph.top_edges(S, keys, K, excluded)
    return float(S[e[-1, 0], e[-1, 1]]) if len(e) else math.nan


def calibrate(evaluate: Callable[[float], float], target: float,
              ) -> tuple[float, tuple[tuple[float, float], ...]]:
    """The secant method on log c for ``evaluate(c) = target``: ``(c, evaluations)``.

    ``evaluate`` is called at c = 1 and c = 0.5, then at the secant step from the last two points, moved to the
    end of [0.25, 2] when it falls outside, at most 4 times in all.  The step is moved in log c, before the
    exponential: two values that hardly differ give a step of any size, which goes to the end that its sign names
    (0.25 for a step below log 0.25, 2 for a step above log 2), so no arithmetic error leaves this function.  Two
    equal values give a horizontal secant line, whose step has no direction: the iteration stops there, as it
    does when the last value equals the target, when a value is not finite or when the step returns to a c
    already evaluated.  The c whose value is closest to the target is returned (the earlier one on a tie), with
    the pairs (c, value) in the order evaluated.
    """
    x_min, x_max = math.log(C_MIN), math.log(C_MAX)
    cs = [float(c) for c in C_START]
    values = [float(evaluate(c)) for c in cs]
    while len(cs) < MAX_EVALUATIONS:
        g0, g1 = values[-2] - target, values[-1] - target
        if g1 == 0 or g1 == g0 or not (math.isfinite(g0) and math.isfinite(g1)):
            break
        x0, x1 = math.log(cs[-2]), math.log(cs[-1])
        x = x1 - g1 * (x1 - x0) / (g1 - g0)             # float arithmetic: finite or +-inf, never an exception
        if x != x:
            break
        c = C_MIN if x <= x_min else C_MAX if x >= x_max else min(max(math.exp(x), C_MIN), C_MAX)
        if any(math.isclose(c, old, rel_tol=1e-12) for old in cs):
            break
        cs.append(c)
        values.append(float(evaluate(c)))
    gaps = [abs(v - target) if math.isfinite(v) else math.inf for v in values]
    return cs[int(np.argmin(gaps))], tuple(zip(cs, values))


# ----------------------------------------------------------------------------
# Public functions
# ----------------------------------------------------------------------------


def prepare(model, n_tf: int, K: int, streams, keys: np.ndarray, excluded: np.ndarray | None = None) -> Plan:
    """The plan of N4+R on one dataset at the k of ``model`` (an ``n4.Model``): the observed residual graph of
    ``K`` edges, its orientation along the seeded TF order, the weight pool and the factor c calibrated on the 3
    pilot replicates.  ``keys`` are the dataset's tie keys, ``excluded`` its constant genes (no ranked pair)."""
    edges, pool, target = observed_graph(model, n_tf, K, keys, excluded)
    order = draw_order(streams.n4r_order(), n_tf)
    arcs, k_tt = orient(edges, order, n_tf)
    pilots = Pilots(model, n_tf, K, keys, arcs, k_tt, order, pool, streams)
    taus: list[tuple[float, ...]] = []

    def median(c: float) -> float:
        taus.append(pilots.taus(c))
        return float(np.median(taus[-1]))

    c, evaluations = calibrate(median, target)
    return Plan(edges, arcs, k_tt, order, pool, c, evaluations, tuple(taus), target)


def prepare_nott(model, obs_edges: np.ndarray, n_tf: int, streams, c: float, pool: np.ndarray) -> Plan:
    """The plan of N4+R_noTT: the TF out-degrees are the numbers of non-TF neighbours of each TF in ``obs_edges``
    (the observed network G_obs at kappa = 10); ``c`` and ``pool`` are those of the N4+R plan of the same dataset.
    Nothing is drawn here (``streams`` is not read): every graph is drawn by its replicate."""
    out_deg = tf_out_degrees(obs_edges, n_tf)
    if out_deg.max(initial=0) > len(model.pi) - int(n_tf):
        raise ValueError("a TF has more non-TF neighbours than the model has non-TF genes")
    none = np.empty((0, 2), dtype=np.int32)
    return Plan(none, none, 0, None, np.asarray(pool, dtype=np.float64), float(c), out_deg=out_deg, nott=True)


def residual(plan: Plan, model, b: int, n_tf: int, streams, nott: bool = False) -> Residual:
    """The graph, the weights, the programs and the residual values U~ of replicate ``b`` (labels
    ``streams.n4r(b, part)``, or ``streams.n4rnott(b, part)`` with ``nott``)."""
    if bool(nott) != plan.nott:
        raise ValueError("the plan and the argument nott name different procedures")
    p = len(model.pi)
    label = streams.n4rnott if nott else streams.n4r
    if nott:
        arcs, accept = bipartite(plan.out_deg, n_tf, p, label(b, "graph")), math.nan
    else:
        arcs, accept = rewire(plan.arcs, plan.k_tt, plan.order, n_tf, p, label(b, "graph"))
    weights = plan.pool[common.rng(label(b, "weights")).integers(0, len(plan.pool), len(arcs))]
    F, E = n4.draw(label(b, "latent"), int(model.n), int(model.k), p)
    solved = sem(arcs, weights, plan.c, plan.order, n_tf, p)
    E = np.ascontiguousarray(E, dtype=np.float32)
    return Residual(F, fill(solved, E, out=E), arcs, weights, solved, accept)


def replicate_info(plan: Plan, model, b: int, n_tf: int, keys: np.ndarray, Ks, streams, ranks: str = "pit",
                   inner: dict | None = None, factor: float = 100, nott: bool = False) -> tuple[n4.Rep, Info]:
    """Replicate ``b`` and its counts: Z* = F Lambda' + Psi^(1/2) U~ with the column scaling, the zero block and
    the ranks of N4, then the statistics of N4 at the budgets ``Ks`` (``inner`` and ``factor`` as in
    ``n4.rep_stats``)."""
    res = residual(plan, model, b, n_tf, streams, nott)
    Z, n_scaled = n4.latent_values(model, res.F, res.U)
    V, const = n4.rank_latent(Z, model.pi, ranks)
    rep = n4.rep_stats(V, const, n_tf, keys, Ks, inner, factor)
    n_tt = int(np.count_nonzero(res.arcs[:, 1] < n_tf))
    return rep, Info(res.sem.n_floor, int(n_scaled), res.accept, len(res.arcs), n_tt)


def replicate(plan: Plan, model, b: int, n_tf: int, keys: np.ndarray, Ks, streams, ranks: str = "pit",
              inner: dict | None = None, factor: float = 100, nott: bool = False) -> n4.Rep:
    """Replicate ``b`` of N4+R (or of N4+R_noTT with ``nott`` and a plan of :func:`prepare_nott`): the statistics
    of N4 on the replicate's network at the budgets ``Ks``."""
    return replicate_info(plan, model, b, n_tf, keys, Ks, streams, ranks, inner, factor, nott)[0]


def theta_plus_r(tri_obs, tri_rep):
    """theta^+R_k = log Tri_obs - log mean Tri* over the replicates (``n4.theta``: ``tri_rep`` is ``(B,)``, or
    ``(B, m)`` with ``tri_obs`` ``(m,)``; NaN when a count under a log is zero or not finite)."""
    return n4.theta(tri_obs, tri_rep)
