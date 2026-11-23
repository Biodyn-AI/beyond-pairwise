"""N4_k, the zero-inflated Gaussian-copula k-factor parametric bootstrap for S1: the fitted model, its replicates
(PIT or exact ranks), the statistics of a replicate with its inner N3b graphs, the estimates theta, theta^cal and
theta^M, the PIT pilot and the adequacy diagnostics of a replicate.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``motifs.n4`` (1)-(4), through ``sagmb.motifs.copula``: :func:`fit` joins the latent correlation and the
  principal-axis fit at k in one :class:`Model`; a fold fit starts from the full-data Psi (``psi0``) and has its
  loadings rotated onto the full-data loadings (``rotate_to``; ``motifs.jackknife``).
* ``motifs.n4`` (5): replicate b draws F ~ N(0, I_k) (n x k) and E ~ N(0, I_p) (n x p) in float32 from one stream
  (:func:`draw`: F first, then E); Z* = F Lambda' + E Psi^(1/2), each column divided by
  sqrt(||lambda_j||^2 + Psi_j) (:func:`latent_values`; the genes where this exceeds 1 are counted); the zero block
  is z*_ij <= q_j = Phi^-1(pi_j) with the pi_j of the model passed; PIT ranks give the zeros the midrank
  (n0*_j + 1)/2 of the replicate's own zero count and the other cells (n + 1) Phi(z*_ij), n the number of rows of
  the replicate; exact ranks are the true midranks of the replicate column with its zero block as one tie
  (:func:`rank_latent`); then the constant-gene rule of ``motifs.objects`` on the replicate, S1 of
  ``motifs.scores``, the budgets of ``motifs.budget`` from one selection and Tri and M of ``motifs.statistics`` at
  every budget asked, and for the budgets with inner graphs the N3b mean of Tri over B_deg = 20 graphs
  (:func:`rep_stats`; N4cal).
* ``motifs.jackknife``, common random numbers: the full data use all rows of the draw of a label, a fold the rows
  of its cells with its own fit (the argument ``rows``); the inner graphs of replicate b have the same labels in
  every fold (the caller passes them).
* ``motifs.estimands``: E2 :func:`theta`, E3 :func:`theta_cal`, E4 :func:`theta_m`; expectations are replicate
  means.  A zero or non-finite count under a log gives NaN, which the callers count as a failure.
* ``motifs.n4`` (6): :func:`pit_pilot`, with the exact delta = ln 1.10 of ``motifs.labels`` in the bound delta/10.
* ``motifs.n4`` (8): the diagnostics of a fit are in ``Model.info`` (iterations, convergence, Heywood and
  non-positive counts, clipped zero fractions, genes without variance, pairs at the lower clip, rescaled columns);
  those of a replicate in :class:`Diag` (:func:`diagnostics`) and their comparison with the observed network in
  :func:`adequacy`.  They are reported and never used to choose k.

Numerical settings that the keys leave open, fixed here:

* The column scaling is applied to the loadings and to Psi^(1/2) before the product (the same values as dividing
  the columns of Z* afterwards, up to float32 rounding).  A gene counts as rescaled when
  sqrt(||lambda_j||^2 + Psi_j) exceeds 1 by more than 1e-9: without a Heywood case the sum is 1 up to rounding.
* Phi is 0.5 erfc(-z / sqrt 2) in float64, stored in float32 after the product with n + 1.
* A cell is in the zero block when its float32 value, read in float64, is at or below q_j in float64; pi_j = 0
  gives q_j = -inf (no zero) and pi_j = 1 gives q_j = +inf (all zeros).
* Exact ranks sort the float32 values of the cells above the zero block; equal values share their mean rank.

The compiled kernels are serial; plain numpy and scipy references are in the tests.  The only random draws are
those of :func:`draw` (``common.rng(label)``) and the swap chains of the inner graphs (one seed per graph label).
"""
from __future__ import annotations

import math
from typing import Callable, NamedTuple, Sequence

import numpy as np
from numba import njit
from scipy import stats as sp_stats
from scipy.special import ndtri

from sagmb import common
from sagmb.motifs import copula, graph, scores, swaps
from sagmb.motifs.labels import DELTA

RANKS = ("pit", "exact")
B_DEG = 20                     # motifs.n4 (5): inner N3b graphs per replicate graph
PILOT_J = 40                   # motifs.n4 (6): latent draws of the PIT pilot
PILOT_BOUND = DELTA / 10.0     # the paired interval must lie inside +-delta/10 (0.0095 is its rounding)
SCALE_TOL = 1e-9               # a column is counted as rescaled when its scale exceeds 1 by more than this
QQ_PROBS = np.linspace(0.0, 1.0, 201)       # probabilities of the score quantiles of the diagnostics
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


class Model(NamedTuple):
    """A fitted N4_k model.  ``rho`` float32 ``(p, p)`` latent correlation; ``pi`` ``(p,)`` zero fractions;
    ``lam`` float64 ``(p, k)`` loadings (rotated onto the full-data loadings in a fold fit); ``psi`` ``(p,)``
    uniquenesses; ``k``; ``n`` the number of cells fitted; ``info`` the record of the fit (:func:`fit_info`)."""
    rho: np.ndarray
    pi: np.ndarray
    lam: np.ndarray
    psi: np.ndarray
    k: int
    n: int
    info: dict


class Rep(NamedTuple):
    """Statistics of one replicate at the budgets asked: ``tri`` and ``m`` int64 ``(len(Ks),)``; ``null_mean`` and
    ``null_c2`` float64, the N3b mean of Tri over the inner graphs and the variance of Tri / mean Tri (NaN at a
    budget without inner graphs); ``n_const`` the number of constant genes of the replicate."""
    tri: np.ndarray
    m: np.ndarray
    null_mean: np.ndarray
    null_c2: np.ndarray
    n_const: int


class Diag(NamedTuple):
    """Adequacy diagnostics of one network (``motifs.n4`` (8)); the first four are arrays over the budgets."""
    tau: np.ndarray            # the K-th largest score (NaN when the graph has fewer than K edges)
    tf_degree: np.ndarray      # (len(Ks), n_tf) int64: the degree of each TF in G_K
    gini: np.ndarray           # Gini index of the TF degrees (NaN for a graph without edges)
    jaccard: np.ndarray        # Jaccard index of the edge set and the observed edge set (NaN without one)
    q_all: np.ndarray          # quantiles of the score over all pairs of C at the probabilities asked
    top: np.ndarray            # the scores of the edges in decreasing order: [:K] are the scores above tau_K


class Pilot(NamedTuple):
    """Outcome of the PIT pilot: ``use_pit`` and one dict per (k, K) (:func:`pit_pilot`)."""
    use_pit: bool
    rows: list


# ----------------------------------------------------------------------------
# The fit
# ----------------------------------------------------------------------------


def column_scale(lam: np.ndarray, psi: np.ndarray) -> tuple[np.ndarray, int]:
    """``(s, n_scaled)``: s_j = sqrt(||lambda_j||^2 + Psi_j), by which column j of Z* is divided, and the number
    of genes where it exceeds 1 (a Heywood case: Psi_j at its floor with ||lambda_j||^2 above 0.995)."""
    lam = np.asarray(lam, dtype=np.float64)
    s = np.sqrt(np.einsum("ij,ij->i", lam, lam) + np.asarray(psi, dtype=np.float64))
    return s, int(np.count_nonzero(s > 1.0 + SCALE_TOL))


def fit_info(lat: copula.Latent, fac: copula.Factors, lam: np.ndarray) -> dict:
    """The record of a fit: iteration count, convergence, Heywood cases, non-positive eigenvalues among the top k,
    zero fractions clipped in the bridge, genes without variance, pairs of genes at the lower clip of the latent
    correlation (entries at or below -0.99 above the diagonal) and rescaled columns."""
    low = np.float32(-copula.RHO_CLIP)
    return {"iterations": int(fac.iterations), "converged": bool(fac.converged), "n_heywood": int(fac.n_heywood),
            "n_nonpositive": int(fac.n_nonpositive), "n_pi_clipped": int(lat.n_pi_clipped),
            "n_constant": int(lat.n_constant), "n_lower_clip": int(np.count_nonzero(np.triu(lat.rho <= low, 1))),
            "n_scaled": column_scale(lam, fac.psi)[1]}


def fit(X: np.ndarray | None, k: int, psi0: np.ndarray | None = None, lat: copula.Latent | None = None,
        rotate_to: np.ndarray | None = None) -> Model:
    """The N4_k fit of the cells ``X`` (``motifs.n4`` (1)-(4)).

    ``lat`` is a latent correlation already computed on ``X`` (fits at several k share it; ``X`` is then not
    read).  ``psi0`` is the start Psi (None: the start of the key for a full-data fit or a fit at another k; the
    full-data Psi at the same k for a fold fit).  With ``rotate_to``, the full-data loadings, the loadings are
    rotated onto them by the orthogonal Procrustes rotation (a fold fit of ``motifs.jackknife``).
    """
    if lat is None:
        lat = copula.latent(X)
    fac = copula.factor(lat.rho, k, psi0)
    lam = fac.lam if rotate_to is None else copula.procrustes(fac.lam, rotate_to)
    return Model(lat.rho, lat.pi, lam, fac.psi, int(fac.k), int(lat.n), fit_info(lat, fac, lam))


# ----------------------------------------------------------------------------
# Step (5): draws, latent values, ranks
# ----------------------------------------------------------------------------


def draw(label: str, n: int, k: int, p: int) -> tuple[np.ndarray, np.ndarray]:
    """``(F, E)`` of one replicate from ``common.rng(label)``: F float32 ``(n, k)`` standard normal first, then E
    float32 ``(n, p)``.  Row i belongs to cell i of the dataset: the full data use all rows, a fold the rows of its
    cells, and the within-block form uses the same draw."""
    g = common.rng(label)
    F = g.standard_normal((int(n), int(k)), dtype=np.float32)
    E = g.standard_normal((int(n), int(p)), dtype=np.float32)
    return F, E


def inner_labels(streams, k: int, b: int, kappas: Sequence[float], n_tf: int, n_inner: int = B_DEG,
                 width: int = 4) -> dict[int, list[str]]:
    """The ``inner`` argument of replicate ``b``: for each kappa the budget K and the labels of its B_deg inner
    N3b graphs (``Streams.n4cal``; the same labels in every fold and for the within-block form)."""
    return {graph.budget(kappa, n_tf): [streams.n4cal(k, b, j, kappa, width) for j in range(int(n_inner))]
            for kappa in kappas}


@njit(cache=True)
def _add_noise(Z, U, d, rows):  # pragma: no cover - compiled
    """Z[i, j] += U[rows[i], j] * d[j]."""
    n, p = Z.shape
    for i in range(n):
        r = rows[i]
        for j in range(p):
            Z[i, j] += U[r, j] * d[j]


def row_index(rows, n: int) -> np.ndarray:
    """Row indices of a draw of ``n`` rows: all rows for None, else an index array (or a bool mask)."""
    if rows is None:
        return np.arange(n, dtype=np.int64)
    rows = np.asarray(rows)
    if rows.dtype == np.bool_:
        if rows.shape != (n,):
            raise ValueError("a row mask needs one value per row of the draw")
        rows = np.flatnonzero(rows)
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    if rows.ndim != 1 or (rows.size and (rows.min() < 0 or rows.max() >= n)):
        raise ValueError("rows must index rows of the draw")
    return rows


def latent_values(model, F: np.ndarray, U: np.ndarray, rows=None) -> tuple[np.ndarray, int]:
    """``(Z, n_scaled)``: Z = F[rows] lam' + U[rows] psi^(1/2) with each column divided by
    sqrt(||lam_j||^2 + psi_j), float32 ``(n_rows, p)``, and the number of genes where that quantity exceeds 1.

    ``model`` holds ``lam`` ``(p, k)`` and ``psi`` ``(p,)``; ``U`` is the noise matrix E of N4 (or the residual
    matrix of N4+R); ``rows`` are the rows of the draw to use (None: all; a fold: the rows of its cells).
    """
    lam = np.asarray(model.lam, dtype=np.float64)
    psi = np.asarray(model.psi, dtype=np.float64)
    p, k = lam.shape
    F = np.asarray(F, dtype=np.float32)
    U = np.ascontiguousarray(U, dtype=np.float32)
    if psi.shape != (p,) or U.ndim != 2 or U.shape[1] != p or F.shape != (U.shape[0], k):
        raise ValueError(f"F must be (n, {k}) and U (n, {p}) for this model, not {F.shape} and {U.shape}")
    s, n_scaled = column_scale(lam, psi)
    lam_t = np.ascontiguousarray((lam / s[:, None]).T, dtype=np.float32)
    d = (np.sqrt(psi) / s).astype(np.float32)
    idx = row_index(rows, U.shape[0])
    Z = np.ascontiguousarray((F if rows is None else F[idx]) @ lam_t)
    _add_noise(Z, U, d, idx)
    return Z, n_scaled


def thresholds(pi: np.ndarray) -> np.ndarray:
    """q = Phi^-1(pi) in float64: -inf at pi = 0 (no zero block) and +inf at pi = 1 (every cell a zero)."""
    pi = np.asarray(pi, dtype=np.float64)
    if np.any(~np.isfinite(pi)) or np.any(pi < 0) or np.any(pi > 1):
        raise ValueError("zero fractions must lie in [0, 1]")
    return ndtri(pi)


@njit(cache=True)
def _pit(Z, q, V):  # pragma: no cover - compiled
    """PIT ranks of every column: (n + 1) Phi(z) above the threshold, the midrank (n0 + 1)/2 of the column's own
    zero count at or below it.  Returns the zero counts."""
    n, p = Z.shape
    n0 = np.zeros(p, dtype=np.int64)
    scale = 0.5 * (n + 1.0)
    for i in range(n):
        for j in range(p):
            z = Z[i, j]
            if z > q[j]:
                V[i, j] = scale * math.erfc(-z * _INV_SQRT2)
            else:
                n0[j] += 1
                V[i, j] = -1.0
    mid = np.empty(p, dtype=np.float32)
    for j in range(p):
        mid[j] = 0.5 * (n0[j] + 1.0)
    for i in range(n):
        for j in range(p):
            if V[i, j] < 0:
                V[i, j] = mid[j]
    return n0


@njit(cache=True)
def _exact_groups(Z, bits, q, starts, use, V, nz):  # pragma: no cover - compiled
    """Exact midranks of each column within each group of rows (group g owns rows starts[g]:starts[g + 1]), with
    the cells at or below q[g, j] as one tie block: a zero takes (n0 + 1)/2 and a cell above the threshold n0 + its
    mean rank among the cells above it.  ``bits`` is ``Z`` read as uint32: the bit pattern of a non-negative
    float32 increases with its value and that of a negative one with its size, so a key (order-preserving 32 bits,
    position) sorts a column directly.  ``nz[g, j]`` receives the number of cells above the threshold; an entry
    with ``use[g, j]`` False is counted, not ranked, and set to 0."""
    p = Z.shape[1]
    n_max = 0
    for g in range(starts.shape[0] - 1):
        n_max = max(n_max, starts[g + 1] - starts[g])
    keys = np.empty(n_max, dtype=np.uint64)
    low31 = np.uint64(0x7FFFFFFF)
    top = np.uint64(0x80000000)
    low32 = np.uint64(0xFFFFFFFF)
    shift = np.uint64(32)
    for g in range(starts.shape[0] - 1):
        s = starts[g]
        e = starts[g + 1]
        for j in range(p):
            qj = q[g, j]
            if not use[g, j]:
                c = 0
                for t in range(s, e):
                    if Z[t, j] > qj:
                        c += 1
                    V[t, j] = 0.0
                nz[g, j] = c
                continue
            m = 0
            for t in range(s, e):
                z = Z[t, j]
                if z > qj:
                    b = np.uint64(bits[t, j]) & low31
                    if z < 0:
                        b = low31 - b
                    else:
                        b = b | top
                    keys[m] = (b << shift) | np.uint64(t - s)
                    m += 1
            nz[g, j] = m
            n0 = e - s - m
            if n0 > 0:
                zero_rank = 0.5 * (n0 + 1.0)
                for t in range(s, e):
                    V[t, j] = zero_rank
            if m == 0:
                continue
            ks = keys[:m]
            ks.sort()
            i = 0
            while i < m:
                b = ks[i] >> shift
                i2 = i + 1
                while i2 < m and (ks[i2] >> shift) == b:
                    i2 += 1
                rank = n0 + 0.5 * (i + 1 + i2)             # n0 + the mean of the positions i + 1 .. i2
                for t in range(i, i2):
                    V[s + np.int64(ks[t] & low32), j] = rank
                i = i2


def rank_blocks(Z: np.ndarray, q: np.ndarray, starts: np.ndarray, use: np.ndarray | None = None,
                ) -> tuple[np.ndarray, np.ndarray]:
    """``(V, nonzero)``: exact midranks within blocks of rows, each block with its own zero thresholds.

    Block g owns the rows ``starts[g]:starts[g + 1]`` of ``Z``; a cell of gene j there is a zero when
    z <= ``q[g, j]``; its zeros take the midrank (n0 + 1)/2 and the other cells n0 + their mean rank among the
    cells above the threshold.  ``V`` is float32 like ``Z``; ``nonzero`` int64 ``(n_blocks, p)`` counts the cells
    above the threshold.  Where ``use[g, j]`` is False the entry is counted and not ranked (0 in ``V``).
    """
    Z = np.ascontiguousarray(Z, dtype=np.float32)
    q = np.ascontiguousarray(q, dtype=np.float64)
    starts = np.ascontiguousarray(starts, dtype=np.int64)
    n_blocks, p = starts.size - 1, Z.shape[1]
    use = np.ones((n_blocks, p), dtype=np.bool_) if use is None else np.ascontiguousarray(use, dtype=np.bool_)
    if (Z.ndim != 2 or q.shape != (n_blocks, p) or use.shape != (n_blocks, p) or starts[0] != 0
            or starts[-1] != Z.shape[0] or np.any(np.diff(starts) < 0)):
        raise ValueError("Z, q, starts and use do not fit together")
    V = np.empty(Z.shape, dtype=np.float32)
    nz = np.zeros((n_blocks, p), dtype=np.int64)
    _exact_groups(Z, Z.view(np.uint32), q, starts, use, V, nz)
    return V, nz


def rank_latent(Z: np.ndarray, pi: np.ndarray, ranks: str = "pit") -> tuple[np.ndarray, np.ndarray]:
    """``(V, excluded)``: the rank values of a replicate from its latent values (``motifs.n4`` (5)).

    The zero block of gene j is z <= q_j = Phi^-1(``pi[j]``).  ``ranks = "pit"``: the zeros take the midrank
    (n0*_j + 1)/2 of the replicate's own zero count, the other cells (n + 1) Phi(z), n = the number of rows of
    ``Z``.  ``ranks = "exact"``: the true midranks of the column with its zero block as one tie.  ``V`` is float32
    ``(n, p)``, ready for ``scores.corr_block``.  ``excluded`` bool ``(p,)`` marks the constant genes of the
    replicate: fewer than 5 cells above the zero block (``motifs.objects``).
    """
    Z = np.ascontiguousarray(Z, dtype=np.float32)
    if Z.ndim != 2:
        raise ValueError("Z must be (cells, genes)")
    n, p = Z.shape
    q = thresholds(pi)
    if q.shape != (p,):
        raise ValueError("one zero fraction per gene is needed")
    if ranks == "pit":
        V = np.empty((n, p), dtype=np.float32)
        nonzero = n - _pit(Z, q, V)
    elif ranks == "exact":
        V, nz = rank_blocks(Z, q[None, :], np.array([0, n]))
        nonzero = nz[0]
    else:
        raise ValueError(f"ranks must be one of {RANKS}, not {ranks!r}")
    return V, nonzero < graph.MIN_NONZERO


def rank_values(model, F: np.ndarray, E: np.ndarray, rows=None, ranks: str = "pit") -> tuple[np.ndarray, dict]:
    """Step (5) up to the ranks on the rows ``rows`` of the draw ``(F, E)`` with the fit ``model`` (a fold passes
    its rows and its own model): ``(V, info)`` with ``V`` of :func:`rank_latent` and ``info`` = the number of
    rescaled columns ``n_scaled``, the number of constant genes ``n_const`` and their mask ``excluded``."""
    Z, n_scaled = latent_values(model, F, E, rows)
    V, excluded = rank_latent(Z, model.pi, ranks)
    return V, {"n_scaled": n_scaled, "n_const": int(np.count_nonzero(excluded)), "excluded": excluded}


# ----------------------------------------------------------------------------
# Step (5), continued: the network of a replicate and its statistics
# ----------------------------------------------------------------------------


def s1_values(V: np.ndarray, excluded: np.ndarray, n_tf: int) -> np.ndarray:
    """S1 of a replicate from its rank values: |correlation| of the TF x V block, float32 ``(n_tf, p)``, with
    s = 0 for every pair of a constant gene (``motifs.objects``)."""
    S = scores.corr_block(V, n_tf)
    np.abs(S, out=S)
    excluded = np.asarray(excluded, dtype=np.bool_)
    if excluded.any():
        S[:, excluded] = 0.0
        S[excluded[:int(n_tf)], :] = 0.0
    return S


def edge_stats(edges: np.ndarray, n_tf: int, p: int, Ks: Sequence[int], inner: dict | None = None,
               factor: float = 100, n_const: int = 0) -> Rep:
    """Tri and M of the graphs ``edges[:K]`` for each K of ``Ks`` and, for the budgets in ``inner`` (a dict
    ``K -> list of labels``), the N3b mean of Tri and c^2 over one null graph per label at ``factor`` x |E|
    attempts (``swaps.null_mean``).  ``edges`` is the list of ``graph.top_edges`` at the largest budget."""
    Ks = [int(K) for K in Ks]
    inner = {} if inner is None else {int(K): list(labels) for K, labels in inner.items()}
    if set(inner) - set(Ks):
        raise ValueError(f"inner names budgets {sorted(set(inner) - set(Ks))} that are not in Ks")
    tri = np.zeros(len(Ks), dtype=np.int64)
    m = np.zeros(len(Ks), dtype=np.int64)
    mean = np.full(len(Ks), np.nan)
    c2 = np.full(len(Ks), np.nan)
    for i, K in enumerate(Ks):
        e = edges[:K]
        st = graph.stats(e, n_tf, p)
        tri[i], m[i] = st.tri, st.m
        if K in inner and len(e) and inner[K]:
            mean[i], c2[i] = swaps.null_mean(e, n_tf, p, inner[K], factor)
    return Rep(tri, m, mean, c2, int(n_const))


def score_stats(S: np.ndarray, excluded: np.ndarray, n_tf: int, keys: np.ndarray, Ks: Sequence[int],
                inner: dict | None = None, factor: float = 100) -> Rep:
    """The statistics of the network of a score matrix ``S`` ``(n_tf, p)``: one ``graph.top_edges`` call at the
    largest budget (the pairs of an ``excluded`` gene are not ranked), then :func:`edge_stats`."""
    excluded = np.asarray(excluded, dtype=np.bool_)
    Ks = [int(K) for K in Ks]
    edges = graph.top_edges(S, keys, max(Ks, default=0), excluded)
    return edge_stats(edges, n_tf, S.shape[1], Ks, inner, factor, int(np.count_nonzero(excluded)))


def rep_stats(V: np.ndarray, excluded: np.ndarray, n_tf: int, keys: np.ndarray, Ks: Sequence[int],
              inner: dict | None = None, factor: float = 100) -> Rep:
    """The statistics of a replicate from its rank values ``V`` ``(n, p)`` (``motifs.n4`` (5)).

    |correlation| of the TF x V block (S1), the constant-gene rule (``excluded``), the graphs at every budget K of
    ``Ks`` from one selection with the tie keys ``keys`` of the dataset, Tri and M at each budget, and for the
    budgets in ``inner`` (a dict ``K -> list of labels``) the N3b mean of Tri and c^2 over those labels, the chains
    at ``factor`` x |E| attempts (the length in force for the dataset's N3b graphs).
    """
    return score_stats(s1_values(V, excluded, n_tf), excluded, n_tf, keys, Ks, inner, factor)


def replicate(model, F: np.ndarray, E: np.ndarray, n_tf: int, keys: np.ndarray, Ks: Sequence[int], rows=None,
              ranks: str = "pit", inner: dict | None = None, factor: float = 100) -> Rep:
    """One N4 replicate from the draw ``(F, E)`` of its label: :func:`rank_values` on ``rows`` with the fit
    ``model``, then :func:`rep_stats`.  The full data pass ``rows=None``; fold -d passes the rows of its cells,
    its own fit and the same ``(F, E)``, tie keys and inner labels."""
    V, info = rank_values(model, F, E, rows, ranks)
    return rep_stats(V, info["excluded"], n_tf, keys, Ks, inner, factor)


# ----------------------------------------------------------------------------
# Estimates (motifs.estimands E2, E3, E4)
# ----------------------------------------------------------------------------


def _log(x) -> np.ndarray:
    """log x in float64, NaN where x is zero, negative or not finite (no warning)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, np.nan)
    np.log(x, out=out, where=np.isfinite(x) & (x > 0))
    return out


def _mean0(a: np.ndarray) -> np.ndarray:
    """The mean over the replicates (axis 0); NaN without a replicate or with a non-finite entry."""
    a = np.asarray(a, dtype=np.float64)
    if a.shape[0] == 0:
        return np.full(a.shape[1:], np.nan)
    with np.errstate(invalid="ignore", over="ignore"):
        return a.mean(axis=0)


def _value(x: np.ndarray):
    return float(x) if np.ndim(x) == 0 else x


def theta(tri_obs, tri_rep):
    """E2: theta = log Tri_obs - log mean_b Tri*_b.  ``tri_rep`` is ``(B,)``, or ``(B, m)`` with ``tri_obs``
    ``(m,)`` (one column per budget).  NaN when a count under a log is zero or not finite."""
    return _value(_log(tri_obs) - _log(_mean0(np.atleast_1d(tri_rep))))


def theta_cal(tri_obs, mean_obs, tri_rep, mean_rep):
    """E3: theta^cal = log(Tri_obs / E_N3b[Tri | G_obs]) - mean_b log(Tri*_b / E_N3b[Tri | G*_b]), with the N3b
    means ``mean_obs`` of the observed graph and ``mean_rep`` of each replicate graph.  Shapes as in
    :func:`theta`.  NaN when a count or a mean under a log is zero or not finite, in any replicate."""
    null = _mean0(_log(np.atleast_1d(tri_rep)) - _log(np.atleast_1d(mean_rep)))
    return _value(_log(tri_obs) - _log(mean_obs) - null)


def theta_m(m_obs, m_rep):
    """E4: theta^M = log M_obs - log mean_b M*_b.  Shapes and NaN cases as in :func:`theta`."""
    return theta(m_obs, m_rep)


# ----------------------------------------------------------------------------
# Step (6): the PIT pilot
# ----------------------------------------------------------------------------


def pilot_d(count_pit, count_exact) -> tuple[np.ndarray, np.ndarray]:
    """``(d, one_zero)`` per draw: d = log(count_PIT / count_exact), 0 when both counts are 0, and NaN with
    ``one_zero`` True when only one of them is 0."""
    a = np.asarray(count_pit, dtype=np.float64)
    b = np.asarray(count_exact, dtype=np.float64)
    one_zero = (a == 0) != (b == 0)
    d = _log(a) - _log(b)
    d[(a == 0) & (b == 0)] = 0.0
    return d, one_zero


def _paired(d: np.ndarray, one_zero: np.ndarray) -> tuple[float, float, float, float, int]:
    """Mean, SD and the paired 95% interval mean +- t sd / sqrt(J) of the draws without a one-zero case."""
    v = d[~one_zero]
    j = int(v.size)
    mean = float(v.mean()) if j else math.nan
    sd = float(v.std(ddof=1)) if j > 1 else math.nan
    half = float(sp_stats.t.ppf(0.975, j - 1)) * sd / math.sqrt(j) if j > 1 else math.nan
    return mean, sd, mean - half, mean + half, int(np.count_nonzero(one_zero))


def pit_pilot(models: dict, streams, n_tf: int, keys: np.ndarray, Ks: Sequence[int], J: int = PILOT_J,
              rank: Callable | None = None) -> Pilot:
    """The PIT acceptance pilot of ``motifs.n4`` (6) on the fits ``models`` (a dict ``k -> Model``) of one dataset.

    For each k and each of ``J`` latent draws (label ``streams.pit_pilot(k, j)``, a full draw of :func:`draw`) the
    replicate is ranked by PIT and by exact midranks from the same latent values, and d_j = log(Tri_PIT,j /
    Tri_exact,j) at each budget of ``Ks`` (:func:`pilot_d`).  A (k, K) passes when no draw has exactly one zero
    count and the paired 95% interval mean d +- t_(J-1, 0.975) sd(d) / sqrt(J) lies inside +-delta/10 (limits
    included), delta = ln 1.10.  ``use_pit`` is True when every (k, K) passes; otherwise exact midranks are used
    for every replicate.  ``rows`` holds one dict per (k, K): ``k``, ``K``, ``J``, ``mean``, ``sd``, ``lower``,
    ``upper``, ``n_one_zero``, ``passed``, the mean counts ``tri_pit``, ``tri_exact``, ``m_pit``, ``m_exact`` and,
    for M (reported, in no criterion), ``m_mean``, ``m_sd`` and ``m_n_one_zero`` of the same log ratio.

    ``rank`` replaces :func:`rank_latent` (same arguments); the tests use it.
    """
    rank = rank_latent if rank is None else rank
    Ks = [int(K) for K in Ks]
    J = int(J)
    rows = []
    for k in sorted(models):
        model = models[k]
        if int(model.k) != int(k):
            raise ValueError(f"the model under k = {k} has {model.k} factors")
        tri = np.zeros((2, J, len(Ks)))
        m = np.zeros((2, J, len(Ks)))
        for j in range(J):
            F, E = draw(streams.pit_pilot(int(k), j), model.n, model.k, len(model.pi))
            Z, _ = latent_values(model, F, E)
            for a, kind in enumerate(RANKS):
                V, excluded = rank(Z, model.pi, kind)
                rep = rep_stats(V, excluded, n_tf, keys, Ks)
                tri[a, j], m[a, j] = rep.tri, rep.m
        for i, K in enumerate(Ks):
            mean, sd, lower, upper, n_one = _paired(*pilot_d(tri[0, :, i], tri[1, :, i]))
            passed = bool(n_one == 0 and math.isfinite(lower) and math.isfinite(upper)
                          and -PILOT_BOUND <= lower and upper <= PILOT_BOUND)
            m_mean, m_sd, _, _, m_one = _paired(*pilot_d(m[0, :, i], m[1, :, i]))
            rows.append({"k": int(k), "K": K, "J": J, "mean": mean, "sd": sd, "lower": lower, "upper": upper,
                         "n_one_zero": n_one, "passed": passed, "tri_pit": float(tri[0, :, i].mean()),
                         "tri_exact": float(tri[1, :, i].mean()), "m_pit": float(m[0, :, i].mean()),
                         "m_exact": float(m[1, :, i].mean()), "m_mean": m_mean, "m_sd": m_sd,
                         "m_n_one_zero": m_one})
    return Pilot(bool(rows) and all(r["passed"] for r in rows), rows)


# ----------------------------------------------------------------------------
# Step (8): adequacy diagnostics of a replicate (reported, never used to choose k)
# ----------------------------------------------------------------------------


def gini(x) -> float:
    """The Gini index of non-negative values: sum_i sum_j |x_i - x_j| / (2 n sum_i x_i); NaN when the sum is 0."""
    x = np.sort(np.asarray(x, dtype=np.float64).ravel())
    n, total = x.size, float(x.sum())
    if n == 0 or not total > 0:
        return math.nan
    return float(2.0 * (np.arange(1, n + 1) @ x) / (n * total) - (n + 1.0) / n)


def jaccard(edges_a: np.ndarray, edges_b: np.ndarray, n_tf: int, p: int) -> float:
    """The Jaccard index of two edge sets, |A and B| / |A or B|; NaN when both are empty."""
    a = graph.pair_index(edges_a[:, 0], edges_a[:, 1], n_tf, p)
    b = graph.pair_index(edges_b[:, 0], edges_b[:, 1], n_tf, p)
    both = np.intersect1d(a, b).size
    union = np.unique(a).size + np.unique(b).size - both
    return both / union if union else math.nan


def diagnostics(S: np.ndarray, edges: np.ndarray, n_tf: int, Ks: Sequence[int], obs_edges: np.ndarray | None = None,
                probs: np.ndarray = QQ_PROBS) -> Diag:
    """The diagnostics of ``motifs.n4`` (8) that belong to one network: the score matrix ``S`` ``(n_tf, p)`` and
    its edge list ``edges`` at the largest budget (``graph.top_edges``), observed or of a replicate.

    Per budget K: tau_K (the K-th largest score), the TF degrees, their Gini index and, with the observed edge
    list ``obs_edges`` (at least the largest budget), the Jaccard index of ``edges[:K]`` and ``obs_edges[:K]``.
    For the QQ comparisons: the quantiles of the score over all pairs of C at ``probs`` (a pair of a constant gene
    enters with s = 0) and the edge scores in decreasing order.
    """
    n_tf, p = int(n_tf), S.shape[1]
    Ks = [int(K) for K in Ks]
    top = np.asarray(S[edges[:, 0], edges[:, 1]], dtype=np.float64)
    tau = np.array([top[K - 1] if 0 < K <= top.size else np.nan for K in Ks])
    deg = np.array([graph.degrees(edges[:K], p)[:n_tf] for K in Ks], dtype=np.int64).reshape(len(Ks), n_tf)
    jac = np.full(len(Ks), np.nan)
    if obs_edges is not None:
        jac = np.array([jaccard(edges[:K], obs_edges[:K], n_tf, p) for K in Ks])
    q_all = np.quantile(graph.pair_values(S).astype(np.float64), probs)
    return Diag(tau, deg, np.array([gini(d) for d in deg]), jac, q_all, top)


def replicate_diag(model, F: np.ndarray, E: np.ndarray, n_tf: int, keys: np.ndarray, Ks: Sequence[int],
                   obs_edges: np.ndarray | None = None, rows=None, ranks: str = "pit", inner: dict | None = None,
                   factor: float = 100) -> tuple[Rep, Diag]:
    """:func:`replicate` with the diagnostics of the replicate's network (the same network, scored once)."""
    V, info = rank_values(model, F, E, rows, ranks)
    Ks = [int(K) for K in Ks]
    S = s1_values(V, info["excluded"], n_tf)
    edges = graph.top_edges(S, keys, max(Ks, default=0), info["excluded"])
    rep = edge_stats(edges, n_tf, S.shape[1], Ks, inner, factor, info["n_const"])
    return rep, diagnostics(S, edges, n_tf, Ks, obs_edges)


def adequacy(obs: Diag, reps: Sequence[Diag]) -> dict:
    """Observed against null, from the diagnostics of the observed network and of the replicates at one k:
    ``qq_all`` and ``qq_top`` (observed values, null means: the QQ data of |S| over all pairs and above tau_K, the
    latter read up to K), ``tau`` (observed, null mean), ``degree_spearman`` (the Spearman correlation of the
    observed TF degrees with their null mean, per budget), ``gini`` (observed, null mean) and ``jaccard`` (the mean
    over the replicates).  M is in the replicate statistics."""
    n_top = min([obs.top.size] + [r.top.size for r in reps])
    deg = np.mean([r.tf_degree for r in reps], axis=0)
    rho = []
    for a, b in zip(obs.tf_degree, deg):
        const = a.min() == a.max() or b.min() == b.max()
        rho.append(math.nan if const else float(sp_stats.spearmanr(a, b)[0]))
    with np.errstate(invalid="ignore"):
        return {"qq_all": (obs.q_all, np.mean([r.q_all for r in reps], axis=0)),
                "qq_top": (obs.top[:n_top], np.mean([r.top[:n_top] for r in reps], axis=0)),
                "tau": (obs.tau, np.mean([r.tau for r in reps], axis=0)),
                "degree_spearman": np.array(rho),
                "gini": (obs.gini, np.mean([r.gini for r in reps], axis=0)),
                "jaccard": np.mean([r.jaccard for r in reps], axis=0)}
