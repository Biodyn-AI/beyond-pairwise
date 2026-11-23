"""Network objects of C3: candidate pairs, the constant-gene rule, edge budgets, tie keys, top-K graphs, triangle
and dyad statistics, the triangle list and per-edge properties.

Keys followed:

* ``motifs.objects``: the candidate set C = the unordered pairs {a, b} of V with at least one TF,
  |C| = |T|(|V| - 1) - |T|(|T| - 1)/2; the canonical pair order (TF by id, then partner by id); a gene with fewer
  than 5 nonzero cells has no ranked pair.
* ``motifs.budget``: G_K = the K pairs of C with the largest score, K = floor(kappa |T| + 1/2); ties are broken by
  one uniform key per pair of C, drawn once per dataset in the canonical order; all kappa come from one selection.
* ``motifs.statistics``: Tri = T2 + T3, M, wedges W, transitivity 3 Tri / W, and per edge t_e, m_e and c_e.

Conventions of this module (and of every C3 module).  Genes are in id order with the TFs first, so gene ``a`` is a
TF exactly when ``a < n_tf``.  The canonical order of C is row-major over ``(a, b)`` with ``a < n_tf`` and
``a < b < p``: a TF-TF pair is listed once, under its smaller index.  An **edge list** is int32 ``(K, 2)`` with rows
``(a, b)``, ``a < n_tf``, ``a < b``, without a repeated row.  A **score matrix** ``S`` is float ``(n_tf, p)``, entry
``[a, b]`` for TF ``a`` and gene ``b``; only ``b > a`` is read.

The graph functions (:func:`stats`, :func:`triangles`, :func:`edge_properties`) work on sorted adjacency lists
built from the edge list in compiled, serial kernels; :func:`tri_counts` does the same count on a dense adjacency
matrix for callers that hold one.  The tests keep plain numpy and brute-force references of each kernel.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from numbers import Integral, Rational
from typing import NamedTuple

import numpy as np
from numba import njit

from sagmb.common import rng

KAPPAS = (2.5, 5, 10, 20, 40)    # motifs.budget: edge budgets per TF
KAPPA_PRIMARY = 10
MIN_NONZERO = 5                  # motifs.objects: a gene with fewer nonzero cells has no ranked pair


# ----------------------------------------------------------------------------
# Candidate pairs
# ----------------------------------------------------------------------------


def n_candidates(n_tf: int, p: int) -> int:
    """|C| = |T|(|V| - 1) - |T|(|T| - 1)/2 (``motifs.objects``)."""
    n_tf, p = int(n_tf), int(p)
    if not 0 <= n_tf <= p:
        raise ValueError(f"need 0 <= n_tf <= p, not n_tf = {n_tf}, p = {p}")
    return n_tf * (p - 1) - n_tf * (n_tf - 1) // 2


@lru_cache(maxsize=16)
def pair_arrays(n_tf: int, p: int) -> tuple[np.ndarray, np.ndarray]:
    """The pairs of C in canonical order as two int32 arrays ``(a, b)`` of length |C|.

    Cached per ``(n_tf, p)`` and read-only: every call returns the same two arrays.
    """
    n_c = n_candidates(n_tf, p)
    a = np.repeat(np.arange(n_tf, dtype=np.int32), p - 1 - np.arange(n_tf))
    b = np.arange(n_c, dtype=np.int64) - _row_offsets(n_tf, p)[a] + a + 1
    b = b.astype(np.int32)
    a.setflags(write=False), b.setflags(write=False)
    return a, b


def _row_offsets(n_tf: int, p: int) -> np.ndarray:
    """Position of the pair ``(a, a + 1)`` in the canonical order: a(p - 1) - a(a - 1)/2."""
    a = np.arange(n_tf, dtype=np.int64)
    return a * (p - 1) - a * (a - 1) // 2


def pair_index(a, b, n_tf: int, p: int) -> np.ndarray:
    """Position in the canonical order of the pairs ``(a, b)`` with ``a < n_tf`` and ``a < b < p`` (int64)."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    if np.any(a < 0) or np.any(a >= n_tf) or np.any(b <= a) or np.any(b >= p):
        raise ValueError("pair_index needs a < n_tf and a < b < p")
    return a * (p - 1) - a * (a - 1) // 2 + b - a - 1


def pair_values(M: np.ndarray) -> np.ndarray:
    """The entries of an ``(n_tf, p)`` matrix at the pairs of C, in canonical order (length |C|)."""
    M = np.ascontiguousarray(M)
    if M.ndim != 2 or M.shape[0] > M.shape[1]:
        raise ValueError(f"a matrix (n_tf, p) with n_tf <= p is needed, not shape {M.shape}")
    return _pair_values(M)


def constant_genes(X: np.ndarray) -> np.ndarray:
    """bool ``(p,)``: the genes with fewer than 5 nonzero cells in ``X`` (cells in rows).

    ``motifs.objects``: such a gene gets s = 0 for all its pairs in that dataset, fold, subsample or replicate, its
    pairs are not ranked (pass the result as ``excluded`` to :func:`top_edges`), and the caller counts it.
    """
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be (cells, genes)")
    return np.count_nonzero(X, axis=0) < MIN_NONZERO


# ----------------------------------------------------------------------------
# Budget and tie keys
# ----------------------------------------------------------------------------


def _fraction(x) -> Fraction:
    """An exact rational: integers and rationals as they are, a float by its shortest decimal form (2.5 = 5/2)."""
    if isinstance(x, (Integral, Rational)):
        return Fraction(x)
    return Fraction(repr(float(x)))


def budget(kappa, n_tf: int) -> int:
    """K = floor(kappa |T| + 1/2) in exact arithmetic (``motifs.budget``): 2.5 x 163 = 407.5 gives 408."""
    k = _fraction(kappa)
    if k <= 0 or int(n_tf) < 0:
        raise ValueError(f"need kappa > 0 and n_tf >= 0, not {kappa!r} and {n_tf!r}")
    return (2 * k.numerator * int(n_tf) + k.denominator) // (2 * k.denominator)


def budgets(n_tf: int, kappas=KAPPAS) -> tuple[int, ...]:
    """The budgets of several kappa."""
    return tuple(budget(k, n_tf) for k in kappas)


def tie_keys(label: str, n_tf: int, p: int) -> np.ndarray:
    """float64 ``(|C|,)``: one uniform key per pair of C in canonical order, drawn from ``common.rng(label)``.

    ``motifs.budget``: drawn once per dataset (the label of ``Streams.tie_key()``) and reused for every score, fold,
    replicate and kappa of that dataset.
    """
    return rng(label).random(n_candidates(n_tf, p))


# ----------------------------------------------------------------------------
# Top-K graphs
# ----------------------------------------------------------------------------


def top_edges(S: np.ndarray, keys: np.ndarray, K_max: int, excluded: np.ndarray | None = None) -> np.ndarray:
    """The pairs of C in decreasing order of (score, key), truncated at ``K_max``: an edge list int32 ``(K, 2)``.

    The graph at budget ``K <= K_max`` is ``edges[:K]``, so every kappa of a dataset comes from one call at the
    largest budget (one ``argpartition`` of the |C| scores, then a sort of the selected pairs only).

    A pair is ranked by its score and, among equal scores, by its tie key (the larger key first; equal keys, which
    a continuous draw does not produce, by the earlier canonical position).  A tie block that straddles the cut is
    resolved by the same rule.  Not ranked, and so never an edge: the pairs of a gene with ``excluded[gene]`` True
    (the constant-gene rule of ``motifs.objects``) and the pairs with a NaN score (-inf likewise).  ``K`` is below
    ``K_max`` only when fewer pairs are ranked.  A score of 0 is an ordinary score: its pair is ranked last, among
    its ties.

    ``S`` is a score matrix ``(n_tf, p)`` (float32 or float64), ``keys`` the array of :func:`tie_keys`.
    """
    S = np.ascontiguousarray(S)
    if S.dtype not in (np.float32, np.float64):
        S = S.astype(np.float64)
    if S.ndim != 2 or S.shape[0] > S.shape[1]:
        raise ValueError(f"a score matrix (n_tf, p) with n_tf <= p is needed, not shape {S.shape}")
    n_tf, p = S.shape
    n_c = n_candidates(n_tf, p)
    keys = np.asarray(keys)
    if keys.shape != (n_c,):
        raise ValueError(f"{n_c} tie keys are needed, not shape {keys.shape}")
    if excluded is None:
        skip = np.zeros(p, dtype=np.bool_)
    else:
        skip = np.ascontiguousarray(excluded, dtype=np.bool_)
        if skip.shape != (p,):
            raise ValueError(f"excluded must have shape ({p},)")
    v, n_ranked = _ranked_scores(S, skip)
    K = min(int(K_max), n_ranked)
    if K <= 0:
        return np.empty((0, 2), dtype=np.int32)
    kth = n_c - K
    part = np.argpartition(v, kth)
    cut = v[part[kth]]                      # the K-th largest score
    top = part[kth:]
    above = top[v[top] > cut]
    need = K - above.size                   # pairs to take from the tie block at the cut
    tied = np.flatnonzero(v == cut)
    if tied.size > need:                    # the tie block straddles the cut: the largest keys enter
        tied = tied[np.lexsort((tied, -keys[tied]))[:need]]
    sel = np.concatenate((above, tied))
    sel = sel[np.lexsort((sel, -keys[sel], -v[sel]))]
    a, b = pair_arrays(n_tf, p)
    return np.stack((a[sel], b[sel]), axis=1)


@njit(cache=True)
def _ranked_scores(S, skip):
    """Scores of the pairs of C in canonical order, -inf for a pair that is not ranked; the number ranked."""
    n_tf, p = S.shape
    out = np.empty(n_tf * (p - 1) - n_tf * (n_tf - 1) // 2, S.dtype)
    c = 0
    n_ranked = 0
    for a in range(n_tf):
        if skip[a]:
            for b in range(a + 1, p):
                out[c] = -np.inf
                c += 1
            continue
        for b in range(a + 1, p):
            v = S[a, b]
            if skip[b] or v != v or v == -np.inf:
                out[c] = -np.inf
            else:
                out[c] = v
                n_ranked += 1
            c += 1
    return out, n_ranked


@njit(cache=True)
def _pair_values(M):
    n_tf, p = M.shape
    out = np.empty(n_tf * (p - 1) - n_tf * (n_tf - 1) // 2, M.dtype)
    c = 0
    for a in range(n_tf):
        for b in range(a + 1, p):
            out[c] = M[a, b]
            c += 1
    return out


# ----------------------------------------------------------------------------
# Statistics of a graph
# ----------------------------------------------------------------------------


class Stats(NamedTuple):
    """Statistics of G_K (``motifs.statistics``)."""
    tri: int                # Tri = T2 + T3 = tr(A^3)/6
    t2: int                 # triangles with exactly two TFs
    t3: int                 # triangles among three TFs, tr((D_T A)^3)/6
    m: int                  # TF-TF dyads M
    wedges: int             # W = sum_v C(d_v, 2)
    transitivity: float     # 3 Tri / W, NaN when W = 0


def _edge_array(edges: np.ndarray, n_tf: int, p: int) -> np.ndarray:
    e = np.ascontiguousarray(edges, dtype=np.int32)
    if e.ndim != 2 or e.shape[1] != 2:
        raise ValueError(f"an edge list (K, 2) is needed, not shape {e.shape}")
    if e.size and (e.min() < 0 or e[:, 0].max() >= n_tf or e[:, 1].max() >= p or np.any(e[:, 0] >= e[:, 1])):
        raise ValueError("every edge must be (a, b) with a < n_tf and a < b < p")
    return e


def stats(edges: np.ndarray, n_tf: int, p: int) -> Stats:
    """Tri, T2, T3, M, W and the transitivity of the graph with the edge list ``edges``.

    Every triangle has at least two TFs (a pair without a TF is never an edge), so each triangle holds a TF-TF
    edge: T2 = the common non-TF neighbours summed over the TF-TF edges, and 3 T3 = their common TF neighbours.
    """
    e = _edge_array(edges, n_tf, p)
    t3, t2, m, w = _stats(e, int(n_tf), int(p))
    tri = t2 + t3
    return Stats(int(tri), int(t2), int(t3), int(m), int(w), 3.0 * tri / w if w > 0 else float("nan"))


def degrees(edges: np.ndarray, p: int) -> np.ndarray:
    """int64 ``(p,)``: the degree of every gene."""
    e = np.asarray(edges)
    return np.bincount(e.reshape(-1), minlength=int(p)).astype(np.int64)


def triangles(edges: np.ndarray, n_tf: int, p: int) -> np.ndarray:
    """int32 ``(n_tri, 3)``: each triangle once as a row ``u < v < w`` (so ``u`` and ``v`` are TFs), the rows in
    lexicographic order."""
    return _triangles(_edge_array(edges, n_tf, p), int(n_tf), int(p))


def edge_properties(edges: np.ndarray, n_tf: int, p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per edge e = {a, b}, in the row order of ``edges`` (``motifs.statistics``):

    ``t_e`` (int64) the number of triangles containing e, ``m_e`` (int8) = 1{t_e > 0} and ``c_e`` (float64) =
    t_e / min(d_a - 1, d_b - 1), 0 when the minimum is 0.
    """
    t_e, c_e = _edge_properties(_edge_array(edges, n_tf, p), int(p))
    return t_e, (t_e > 0).astype(np.int8), c_e


def adjacency(edges: np.ndarray, p: int) -> np.ndarray:
    """uint8 ``(p, p)``: the symmetric adjacency matrix of the edge list."""
    e = np.asarray(edges)
    adj = np.zeros((int(p), int(p)), dtype=np.uint8)
    adj[e[:, 0], e[:, 1]] = 1
    adj[e[:, 1], e[:, 0]] = 1
    return adj


@njit(cache=True)
def tri_counts(adj, n_tf):
    """``(Tri, T3)`` of a dense symmetric adjacency matrix whose edges all hold a TF (the first ``n_tf`` genes)."""
    p = adj.shape[0]
    t2 = 0
    t3 = 0
    for u in range(n_tf):
        for v in range(u + 1, n_tf):
            if adj[u, v] != 0:
                for w in range(v + 1, n_tf):
                    if adj[u, w] != 0 and adj[v, w] != 0:
                        t3 += 1
                for w in range(n_tf, p):
                    if adj[u, w] != 0 and adj[v, w] != 0:
                        t2 += 1
    return t2 + t3, t3


@njit(cache=True)
def _neighbours(edges, p):
    """Degrees and sorted adjacency lists: the neighbours of ``v`` are ``nbr[ptr[v]:ptr[v + 1]]``, increasing.

    Two counting passes and no sort: the arcs are first grouped by their head, then dealt to their tails in the
    order of the heads.
    """
    k = edges.shape[0]
    deg = np.zeros(p, dtype=np.int64)
    for e in range(k):
        deg[edges[e, 0]] += 1
        deg[edges[e, 1]] += 1
    ptr = np.zeros(p + 1, dtype=np.int64)
    for v in range(p):
        ptr[v + 1] = ptr[v] + deg[v]
    by_head = np.empty(2 * k, dtype=np.int32)
    pos = ptr[:p].copy()
    for e in range(k):
        a = edges[e, 0]
        b = edges[e, 1]
        by_head[pos[a]] = b
        pos[a] += 1
        by_head[pos[b]] = a
        pos[b] += 1
    nbr = np.empty(2 * k, dtype=np.int32)
    pos = ptr[:p].copy()
    for head in range(p):
        for i in range(ptr[head], ptr[head + 1]):
            tail = by_head[i]
            nbr[pos[tail]] = head
            pos[tail] += 1
    return deg, ptr, nbr


@njit(cache=True)
def _common(ptr, nbr, a, b, split):
    """The numbers of common neighbours of ``a`` and ``b`` with index below ``split`` and at or above it."""
    i = ptr[a]
    i_end = ptr[a + 1]
    j = ptr[b]
    j_end = ptr[b + 1]
    low = 0
    high = 0
    while i < i_end and j < j_end:
        x = nbr[i]
        y = nbr[j]
        if x < y:
            i += 1
        elif y < x:
            j += 1
        else:
            if x < split:
                low += 1
            else:
                high += 1
            i += 1
            j += 1
    return low, high


@njit(cache=True)
def _stats(edges, n_tf, p):
    deg, ptr, nbr = _neighbours(edges, p)
    three_t3 = 0
    t2 = 0
    m = 0
    for e in range(edges.shape[0]):
        b = edges[e, 1]
        if b < n_tf:
            m += 1
            low, high = _common(ptr, nbr, edges[e, 0], b, n_tf)
            three_t3 += low
            t2 += high
    w = 0
    for v in range(p):
        w += deg[v] * (deg[v] - 1) // 2
    return three_t3 // 3, t2, m, w


@njit(cache=True)
def _triangles(edges, n_tf, p):
    deg, ptr, nbr = _neighbours(edges, p)
    n_tri = 0
    for e in range(edges.shape[0]):             # each triangle once: at its TF-TF edge (u, v), u < v < w
        v = edges[e, 1]
        if v < n_tf:
            low, high = _common(ptr, nbr, edges[e, 0], v, v + 1)
            n_tri += high
    out = np.empty((n_tri, 3), dtype=np.int32)
    r = 0
    for u in range(n_tf):
        for iu in range(ptr[u], ptr[u + 1]):
            v = nbr[iu]
            if v <= u:
                continue
            if v >= n_tf:
                break
            i = ptr[u]
            i_end = ptr[u + 1]
            j = ptr[v]
            j_end = ptr[v + 1]
            while i < i_end and j < j_end:
                x = nbr[i]
                y = nbr[j]
                if x < y:
                    i += 1
                elif y < x:
                    j += 1
                else:
                    if x > v:
                        out[r, 0] = u
                        out[r, 1] = v
                        out[r, 2] = x
                        r += 1
                    i += 1
                    j += 1
    return out


@njit(cache=True)
def _edge_properties(edges, p):
    deg, ptr, nbr = _neighbours(edges, p)
    k = edges.shape[0]
    t_e = np.empty(k, dtype=np.int64)
    c_e = np.zeros(k, dtype=np.float64)
    for e in range(k):
        a = edges[e, 0]
        b = edges[e, 1]
        low, high = _common(ptr, nbr, a, b, p)
        t_e[e] = low
        d = min(deg[a], deg[b]) - 1
        if d > 0:
            c_e[e] = low / d
    return t_e, c_e
