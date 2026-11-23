"""Graph nulls of the motif component: swap chains N1, N1b, N3 and N3b, null draws, Monte Carlo p-values and the
mixing rule (``motifs.graph_nulls``, ``motifs.statistics``, ``shared.p_value_empirical``; the sentences of
``sim.motifs_methods`` on graph nulls, the mixing rule and Monte Carlo p-values; ``motifs.streams`` for the seeds;
``motifs.jackknife`` for the c^2 of :func:`null_mean`).

A graph is an **edge list**: int rows ``(a, b)`` with ``a < n_tf`` and ``a < b < p`` (genes in id order, the
``n_tf`` TFs first), so every edge is a candidate pair of C (at least one TF).  Each null graph is the last state of
a lazy double-edge-swap chain that starts from the observed graph: an attempt that is refused leaves the graph as it
is and counts as an attempt.  One chain uses one seed, ``common.seed_for(label)``, and draws its proposals from a
splitmix64 generator written in the kernel (``motifs.streams``: "numba kernels run serially with one seed per
replicate or graph"); a bounded integer comes from the upper 32 bits of one output by the multiply-and-refuse rule,
which is exactly uniform.  The kernels are compiled, serial and work on a dense boolean adjacency of the TF rows
(``n_tf`` x ``p``: no pair without a TF is ever an edge, so these rows hold the whole graph).  The start list is put
in a fixed order (below), so a null graph depends on the graph and on its label, not on the row order of ``edges``.

The four chains (|E| is the number of edges; for N1 and N1b the number of arcs):

* **N1** (``"n1"``), the legacy directed swap on the directed representation: a TF-TF edge is two arcs, a
  TF-non-TF edge the arc TF -> non-TF; arcs are listed by (source, target).  One attempt draws two arc indices
  independently and uniformly, with replacement; the swap (u1 -> v1, u2 -> v2) to (u1 -> v2, u2 -> v1) is refused
  only if the two indices are equal, u1 = u2, v1 = v2, or a new arc is already present.  A self-loop (v2 = u1 or
  v1 = u2) is allowed and later moves like any arc.  In- and out-degrees are kept.  3|E| attempts.
* **N1b** (``"n1b"``): N1 that also refuses a swap that would make a self-loop.
* **N3** (``"n3"``): undirected swaps of the simple graph.  One attempt draws two edge indices independently and
  uniformly, with replacement, then one coin; equal indices are refused.  For the stored rows (x1, y1) and (x2, y2)
  the coin chooses between the two ways of re-pairing the four ends, {x1, y2} with {x2, y1} or {x1, x2} with
  {y1, y2}; the swap is refused if a new pair is a self-loop, is not in C (two non-TFs) or is already an edge.
  Every degree is kept.  100|E| attempts.
* **N3b** (``"n3b"``): the first index is drawn uniformly from all edges and its block (TF-TF or TF-non-TF) is the
  block of the attempt, so a block is chosen with probability proportional to its edge count; the second index is
  drawn uniformly from the edges of that block, with replacement (equal indices are refused).  In the TF-TF block
  a coin chooses the re-pairing as in N3; in the TF-non-TF block the two edges exchange their non-TF ends (the only
  re-pairing inside the block) and no coin is drawn.  A self-loop or a pair that is already an edge is refused.
  Each node keeps its TF-TF degree and its TF-non-TF degree.  100|E| attempts.

Why N3 and N3b are uniform on the graphs they can reach: a move takes two edges out and puts two pairs in, so two
graphs G and G' are joined by at most one (unordered) choice of edges and one re-pairing.  Its probability is
2 x (1/|E|^2) x 1/2 in N3, 2 x (1/|E|)(1/|E_TT|) x 1/2 in the TF-TF block and 2 x (1/|E|)(1/|E_TN|) in the
TF-non-TF block of N3b, whatever the order and orientation of the stored rows (the coin gives each re-pairing
probability 1/2 under either orientation), and the block sizes are the same in G and G'.  The move back has the
same probability, so the transition matrix is symmetric; the chain is lazy (equal indices), hence aperiodic, and
its stationary law is uniform on the set of graphs that swaps can reach from the observed graph.

Statistics of a null graph: Tri of the undirected simple graph (for N1 and N1b of the undirected simple
projection: an arc in either direction is an edge, self-loops are dropped) and M.  Under N3 and N3b M is the number
of TF-TF edges and has zero variance (it is fixed by the TF-TF degrees), so it is tested only under N1 and N1b,
where M is the feedback count of the legacy counter.  That counter, for the N1 and N1b rows only: for every TF A
and every successor B of A that is a TF, FFL adds the number of common successors of A and B other than A and B
(a self-loop A -> A makes B = A and adds the other successors of A), and feedback adds 1 if B -> A is an arc (a
self-loop adds 1); feedback is then halved, rounding down.  On the directed representation of an undirected graph
FFL = 2 T2 + 6 T3 and feedback = M.
"""
from __future__ import annotations

import math
from typing import Callable, NamedTuple, Sequence

import numpy as np
from numba import njit

from .. import common

NULLS = ("n1", "n1b", "n3", "n3b")
ATTEMPTS = {"n1": 3, "n1b": 3, "n3": 100, "n3b": 100}   # attempts per edge (N1, N1b: per arc)
MIX_FACTORS = (300, 1000)                               # the longer lengths of the mixing rule
MIX_GRAPHS = 50                                         # graphs on each side of a comparison
MIX_SD = 3.0                                            # 'three standard errors'


class Draws(NamedTuple):
    """Statistics of B null graphs.  ``tri``, ``m``, ``ffl`` and ``self_loops`` are int64 ``(B,)``; ``m`` is the
    number of TF-TF edges under N3 and N3b (constant) and the legacy feedback count under N1 and N1b; ``ffl`` and
    ``self_loops`` are -1 under N3 and N3b; ``accept`` is the share of accepted attempts of each chain."""
    tri: np.ndarray
    m: np.ndarray
    ffl: np.ndarray
    self_loops: np.ndarray
    accept: np.ndarray


class Step(NamedTuple):
    """One comparison of the mixing rule: Tri of 50 graphs at ``factor_a`` against 50 graphs at ``factor_b``."""
    factor_a: float
    factor_b: float
    mean_a: float
    mean_b: float
    sd_a: float
    sd_b: float
    threshold: float
    failed: bool


class Mixed(NamedTuple):
    """Outcome of the mixing rule: the B graphs at the length in force, that length and the logged comparisons."""
    draws: Draws
    factor: float
    steps: tuple[Step, ...]


# ----------------------------------------------------------------------------------------------------------------
# generator of the kernels: splitmix64, bounded draws from the upper 32 bits of one output
# ----------------------------------------------------------------------------------------------------------------
_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_MUL1 = np.uint64(0xBF58476D1CE4E5B9)
_MUL2 = np.uint64(0x94D049BB133111EB)
_S27, _S30, _S31, _S32, _S63 = np.uint64(27), np.uint64(30), np.uint64(31), np.uint64(32), np.uint64(63)
_LOW32 = np.uint64(0xFFFFFFFF)
_TWO32 = np.uint64(1 << 32)


@njit(cache=True)
def _mix64(z):
    """The output function of splitmix64 on the advanced state ``z``."""
    z = (z ^ (z >> _S30)) * _MUL1
    z = (z ^ (z >> _S27)) * _MUL2
    return z ^ (z >> _S31)


@njit(cache=True)
def _below(state, n):
    """``(new state, value)``: one exactly uniform draw from 0..n-1 (``n`` uint64, 1 <= n < 2^32).

    With x the upper 32 bits of one output, the value is floor(x n / 2^32); the draw is repeated while the low
    32 bits of x n are below 2^32 mod n, so every value has the same number of accepted x."""
    state += _GAMMA
    m = (_mix64(state) >> _S32) * n
    low = m & _LOW32
    if low < n:
        floor = (_TWO32 - n) % n
        while low < floor:
            state += _GAMMA
            m = (_mix64(state) >> _S32) * n
            low = m & _LOW32
    return state, np.int64(m >> _S32)


@njit(cache=True)
def _coin(state):
    """``(new state, bit)``: the top bit of one output."""
    state += _GAMMA
    return state, np.int64(_mix64(state) >> _S63)


# ----------------------------------------------------------------------------------------------------------------
# chains
# ----------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _put(adj, rows, n_tf, value):
    """Write ``value`` at the entries of the undirected edges ``rows`` (first node a TF; a TF-TF edge has two)."""
    for e in range(rows.shape[0]):
        x = rows[e, 0]
        y = rows[e, 1]
        adj[x, y] = value
        if y < n_tf:
            adj[y, x] = value


@njit(cache=True)
def _chain_n3(cur, adj, n_tf, attempts, seed):
    """N3 on the rows ``cur`` (first node of every row a TF, kept so) and their adjacency; returns the number of
    accepted swaps."""
    k = cur.shape[0]
    if k == 0:
        return 0
    uk = np.uint64(k)
    state = np.uint64(seed)
    accepted = 0
    for _ in range(attempts):
        state, i = _below(state, uk)
        state, j = _below(state, uk)
        state, coin = _coin(state)
        if i == j:
            continue
        x1 = cur[i, 0]
        y1 = cur[i, 1]
        x2 = cur[j, 0]
        y2 = cur[j, 1]
        if coin == 0:                       # {x1, y2} and {x2, y1}: each holds a TF
            a1 = x1
            b1 = y2
            a2 = x2
            b2 = y1
        else:                               # {x1, x2} and {y1, y2}: the second pair needs a TF
            a1 = x1
            b1 = x2
            if y1 < n_tf:
                a2 = y1
                b2 = y2
            elif y2 < n_tf:
                a2 = y2
                b2 = y1
            else:
                continue
        if a1 == b1 or a2 == b2:
            continue
        if adj[a1, b1] != 0 or adj[a2, b2] != 0:
            continue
        adj[x1, y1] = 0
        if y1 < n_tf:
            adj[y1, x1] = 0
        adj[x2, y2] = 0
        if y2 < n_tf:
            adj[y2, x2] = 0
        adj[a1, b1] = 1
        if b1 < n_tf:
            adj[b1, a1] = 1
        adj[a2, b2] = 1
        if b2 < n_tf:
            adj[b2, a2] = 1
        cur[i, 0] = a1
        cur[i, 1] = b1
        cur[j, 0] = a2
        cur[j, 1] = b2
        accepted += 1
    return accepted


@njit(cache=True)
def _chain_n3b(cur, adj, k_tt, attempts, seed):
    """N3b on the rows ``cur`` (the ``k_tt`` TF-TF edges first, then the TF-non-TF edges as (TF, non-TF)) and their
    adjacency; returns the number of accepted swaps."""
    k = cur.shape[0]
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
            state, coin = _coin(state)
            if i == j:
                continue
            x1 = cur[i, 0]
            y1 = cur[i, 1]
            x2 = cur[j, 0]
            y2 = cur[j, 1]
            if coin == 0:
                a1 = x1
                b1 = y2
                a2 = x2
                b2 = y1
            else:
                a1 = x1
                b1 = x2
                a2 = y1
                b2 = y2
            if a1 == b1 or a2 == b2:
                continue
            if adj[a1, b1] != 0 or adj[a2, b2] != 0:
                continue
            adj[x1, y1] = 0
            adj[y1, x1] = 0
            adj[x2, y2] = 0
            adj[y2, x2] = 0
            adj[a1, b1] = 1
            adj[b1, a1] = 1
            adj[a2, b2] = 1
            adj[b2, a2] = 1
            cur[i, 0] = a1
            cur[i, 1] = b1
            cur[j, 0] = a2
            cur[j, 1] = b2
        else:
            state, j = _below(state, u_tn)
            j += k_tt
            if i == j:
                continue
            x1 = cur[i, 0]
            y1 = cur[i, 1]
            x2 = cur[j, 0]
            y2 = cur[j, 1]
            if adj[x1, y2] != 0 or adj[x2, y1] != 0:     # also the case of a shared TF or a shared non-TF
                continue
            adj[x1, y1] = 0
            adj[x2, y2] = 0
            adj[x1, y2] = 1
            adj[x2, y1] = 1
            cur[i, 1] = y2
            cur[j, 1] = y1
        accepted += 1
    return accepted


@njit(cache=True)
def _chain_n1(arcs, adj, attempts, seed, no_loops):
    """N1 (``no_loops`` false) or N1b on the arcs (source, target) and their adjacency ``adj[source, target]``;
    returns the number of accepted swaps."""
    m = arcs.shape[0]
    if m == 0:
        return 0
    um = np.uint64(m)
    state = np.uint64(seed)
    accepted = 0
    for _ in range(attempts):
        state, i = _below(state, um)
        state, j = _below(state, um)
        if i == j:
            continue
        u1 = arcs[i, 0]
        v1 = arcs[i, 1]
        u2 = arcs[j, 0]
        v2 = arcs[j, 1]
        if u1 == u2 or v1 == v2:
            continue
        if no_loops and (u1 == v2 or u2 == v1):
            continue
        if adj[u1, v2] != 0 or adj[u2, v1] != 0:
            continue
        adj[u1, v1] = 0
        adj[u2, v2] = 0
        adj[u1, v2] = 1
        adj[u2, v1] = 1
        arcs[i, 1] = v2
        arcs[j, 1] = v1
        accepted += 1
    return accepted


# ----------------------------------------------------------------------------------------------------------------
# statistics of a chain state
# ----------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _tri_undirected(cur, adj, n_tf, ptr, nbr, pos):
    """``(Tri, M)`` of the simple graph ``cur``.  Every triangle holds a TF-TF edge: for each such edge the
    neighbours of its end of smaller degree are looked up in the row of the other end; a triangle of three TFs is
    met three times.  ``ptr`` are the offsets of the TF neighbour lists (TF degrees, which the chains keep)."""
    k = cur.shape[0]
    for t in range(n_tf):
        pos[t] = ptr[t]
    for e in range(k):
        x = cur[e, 0]
        y = cur[e, 1]
        nbr[pos[x]] = y
        pos[x] += 1
        if y < n_tf:
            nbr[pos[y]] = x
            pos[y] += 1
    t2 = 0
    t3 = 0
    m = 0
    for e in range(k):
        o = cur[e, 1]
        if o >= n_tf:
            continue
        m += 1
        s = cur[e, 0]
        if ptr[o + 1] - ptr[o] < ptr[s + 1] - ptr[s]:
            s, o = o, s
        for q in range(ptr[s], ptr[s + 1]):
            c = nbr[q]
            if adj[o, c] != 0:              # c = o is not counted: the graph has no self-loop
                if c < n_tf:
                    t3 += 1
                else:
                    t2 += 1
    return t2 + t3 // 3, m


@njit(cache=True)
def _stats_directed(arcs, adj, n_tf, optr, succ, uptr, unbr, pos):
    """``(Tri, feedback, FFL, self-loops)`` of a directed chain state: the legacy counter on the arcs and Tri of the
    undirected simple projection.  ``optr`` are the offsets of the successor lists (out-degrees, kept)."""
    m = arcs.shape[0]
    uptr[0] = 0
    for t in range(n_tf):
        pos[t] = optr[t]
        uptr[t + 1] = 0
    loops = 0
    for e in range(m):
        u = arcs[e, 0]
        v = arcs[e, 1]
        succ[pos[u]] = v
        pos[u] += 1
        if u == v:
            loops += 1
        elif v >= n_tf:
            uptr[u + 1] += 1
        elif not (u > v and adj[v, u] != 0):      # a reciprocated pair is one edge, taken from its smaller node
            uptr[u + 1] += 1
            uptr[v + 1] += 1
    for t in range(n_tf):
        uptr[t + 1] += uptr[t]
        pos[t] = uptr[t]
    for e in range(m):
        u = arcs[e, 0]
        v = arcs[e, 1]
        if u == v:
            continue
        if v >= n_tf:
            unbr[pos[u]] = v
            pos[u] += 1
        elif not (u > v and adj[v, u] != 0):
            unbr[pos[u]] = v
            pos[u] += 1
            unbr[pos[v]] = u
            pos[v] += 1
    ffl = 0
    back = 0
    t2 = 0
    t3 = 0
    for e in range(m):
        a = arcs[e, 0]
        b = arcs[e, 1]
        if b >= n_tf:
            continue
        # legacy counter on the arc A -> B, B a TF (B = A for a self-loop)
        if adj[b, a] != 0:
            back += 1
        s = a
        o = b
        if optr[b + 1] - optr[b] < optr[a + 1] - optr[a]:
            s = b
            o = a
        for q in range(optr[s], optr[s + 1]):
            c = succ[q]
            if c != a and c != b and adj[o, c] != 0:
                ffl += 1
        # triangles of the projection through the TF-TF edge {a, b}, taken once
        if a == b or (a > b and adj[b, a] != 0):
            continue
        s = a
        o = b
        if uptr[b + 1] - uptr[b] < uptr[a + 1] - uptr[a]:
            s = b
            o = a
        for q in range(uptr[s], uptr[s + 1]):
            c = unbr[q]
            if c == o:
                continue
            if c >= n_tf:
                if adj[o, c] != 0:
                    t2 += 1
            elif adj[o, c] != 0 or adj[c, o] != 0:
                t3 += 1
    return t2 + t3 // 3, back // 2, ffl, loops


# ----------------------------------------------------------------------------------------------------------------
# one call per set of graphs: the adjacency is built once and put back after each chain
# ----------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _draw_undirected(start, k_tt, n_tf, p, seeds, attempts, blockwise):
    """Tri, M and accepted swaps of one N3 (``blockwise`` false) or N3b graph per seed."""
    k = start.shape[0]
    n = seeds.shape[0]
    adj = np.zeros((n_tf, p), np.uint8)
    _put(adj, start, n_tf, 1)
    ptr = np.zeros(n_tf + 1, np.int64)
    for e in range(k):
        ptr[start[e, 0] + 1] += 1
        if start[e, 1] < n_tf:
            ptr[start[e, 1] + 1] += 1
    for t in range(n_tf):
        ptr[t + 1] += ptr[t]
    nbr = np.empty(ptr[n_tf], np.int32)
    pos = np.empty(n_tf, np.int64)
    cur = np.empty_like(start)
    tri = np.empty(n, np.int64)
    m = np.empty(n, np.int64)
    acc = np.empty(n, np.int64)
    for g in range(n):
        cur[:, :] = start
        if blockwise:
            acc[g] = _chain_n3b(cur, adj, k_tt, attempts, seeds[g])
        else:
            acc[g] = _chain_n3(cur, adj, n_tf, attempts, seeds[g])
        tri[g], m[g] = _tri_undirected(cur, adj, n_tf, ptr, nbr, pos)
        _put(adj, cur, n_tf, 0)
        _put(adj, start, n_tf, 1)
    return tri, m, acc


@njit(cache=True)
def _draw_directed(arcs0, n_tf, p, seeds, attempts, no_loops):
    """Tri, feedback, FFL, self-loops and accepted swaps of one N1 or N1b (``no_loops``) graph per seed."""
    m = arcs0.shape[0]
    n = seeds.shape[0]
    adj = np.zeros((n_tf, p), np.uint8)
    optr = np.zeros(n_tf + 1, np.int64)
    for e in range(m):
        adj[arcs0[e, 0], arcs0[e, 1]] = 1
        optr[arcs0[e, 0] + 1] += 1
    for t in range(n_tf):
        optr[t + 1] += optr[t]
    succ = np.empty(m, np.int32)
    uptr = np.empty(n_tf + 1, np.int64)
    unbr = np.empty(2 * m, np.int32)
    pos = np.empty(n_tf, np.int64)
    arcs = np.empty_like(arcs0)
    tri = np.empty(n, np.int64)
    back = np.empty(n, np.int64)
    ffl = np.empty(n, np.int64)
    loops = np.empty(n, np.int64)
    acc = np.empty(n, np.int64)
    for g in range(n):
        arcs[:, :] = arcs0
        acc[g] = _chain_n1(arcs, adj, attempts, seeds[g], no_loops)
        tri[g], back[g], ffl[g], loops[g] = _stats_directed(arcs, adj, n_tf, optr, succ, uptr, unbr, pos)
        for e in range(m):
            adj[arcs[e, 0], arcs[e, 1]] = 0
        for e in range(m):
            adj[arcs0[e, 0], arcs0[e, 1]] = 1
    return tri, back, ffl, loops, acc


# ----------------------------------------------------------------------------------------------------------------
# start lists, seeds
# ----------------------------------------------------------------------------------------------------------------
def _prepare(edges, n_tf: int, p: int) -> tuple[np.ndarray, int]:
    """The start list of the undirected chains and the number of TF-TF edges: the TF-TF edges in the order
    (a, b), then the TF-non-TF edges in the order (a, b)."""
    e = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
    a, b = e[:, 0], e[:, 1]
    if not 0 < n_tf <= p:
        raise ValueError(f"n_tf = {n_tf} and p = {p} are not a gene set with TFs")
    if len(e) and not (a.min() >= 0 and a.max() < n_tf and b.max() < p and (a < b).all()):
        raise ValueError("an edge list has rows (a, b) with 0 <= a < n_tf and a < b < p")
    tn = b >= n_tf
    start = np.ascontiguousarray(e[np.lexsort((b, a, tn))])
    if len(e) > 1 and (start[1:] == start[:-1]).all(axis=1).any():
        raise ValueError("the edge list holds an edge twice")
    return start, int(len(e) - np.count_nonzero(tn))


def _arcs(start: np.ndarray, k_tt: int) -> np.ndarray:
    """The directed representation of a start list, arcs (source, target) in the order (source, target)."""
    arcs = np.concatenate([start, start[:k_tt, ::-1]])
    return np.ascontiguousarray(arcs[np.lexsort((arcs[:, 1], arcs[:, 0]))])


def _check_null(null: str) -> None:
    if null not in NULLS:
        raise ValueError(f"{null!r} is not one of {NULLS}")


def _seeds(labels: Sequence[str]) -> np.ndarray:
    labels = list(labels)
    if len(set(labels)) != len(labels):
        raise ValueError("two null graphs share a label")
    return np.array([common.seed_for(lab) for lab in labels], dtype=np.uint64)


def _attempts(null: str, factor: float | None, size: int) -> int:
    f = ATTEMPTS[null] if factor is None else factor
    if f < 0:
        raise ValueError("the number of attempts per edge is negative")
    return int(f * size)


# ----------------------------------------------------------------------------------------------------------------
# public functions
# ----------------------------------------------------------------------------------------------------------------
def null_draws(edges, n_tf: int, p: int, null: str, labels: Sequence[str], factor: float | None = None) -> Draws:
    """One null graph of ``null`` per label, each chain started from the graph ``edges`` and seeded with
    ``common.seed_for(label)`` (``motifs.graph_nulls``).

    The chain makes ``factor`` x |E| attempts (default ``ATTEMPTS[null]``; |E| the number of edges, for N1 and N1b
    the number of arcs of the directed representation); ``factor = 0`` gives the statistics of the graph itself.
    Returns :class:`Draws`.  M has zero variance under N3 and N3b (the swaps keep the TF-TF degrees, hence the
    number of TF-TF edges); under N1 and N1b ``m`` is the feedback count of the legacy counter, which adds a
    self-loop as half a pair, rounded down (the number of reciprocated TF pairs is ``m - self_loops // 2``).
    """
    _check_null(null)
    start, k_tt = _prepare(edges, n_tf, p)
    seeds = _seeds(labels)
    if null in ("n3", "n3b"):
        attempts = _attempts(null, factor, len(start))
        tri, m, acc = _draw_undirected(start, k_tt, n_tf, p, seeds, attempts, null == "n3b")
        none = np.full(len(seeds), -1, dtype=np.int64)
        return Draws(tri, m, none, none.copy(), acc / max(attempts, 1))
    arcs = _arcs(start, k_tt)
    attempts = _attempts(null, factor, len(arcs))
    tri, back, ffl, loops, acc = _draw_directed(arcs, n_tf, p, seeds, attempts, null == "n1b")
    return Draws(tri, back, ffl, loops, acc / max(attempts, 1))


def null_graph(edges, n_tf: int, p: int, null: str, label: str, factor: float | None = None) -> np.ndarray:
    """The null graph of one label, the graph whose statistics :func:`null_draws` returns for it: for N3 and N3b an
    edge list (rows ``a < b``, in the order of the chain's list), for N1 and N1b the arcs (source, target), which
    may hold self-loops under N1."""
    _check_null(null)
    start, k_tt = _prepare(edges, n_tf, p)
    seed = np.uint64(common.seed_for(label))
    adj = np.zeros((n_tf, p), dtype=np.uint8)
    if null in ("n3", "n3b"):
        attempts = _attempts(null, factor, len(start))
        _put(adj, start, n_tf, 1)
        if null == "n3":
            _chain_n3(start, adj, n_tf, attempts, seed)
        else:
            _chain_n3b(start, adj, k_tt, attempts, seed)
        return np.sort(start, axis=1)
    arcs = _arcs(start, k_tt)
    adj[arcs[:, 0], arcs[:, 1]] = 1
    _chain_n1(arcs, adj, _attempts(null, factor, len(arcs)), seed, null == "n1b")
    return arcs


def null_mean(edges, n_tf: int, p: int, labels: Sequence[str], factor: float = 100) -> tuple[float, float]:
    """``(mean Tri, c^2)`` over one N3b graph per label: the Monte Carlo value of E_N3b[Tri | G] and the variance
    (divisor B - 1) of Tri / mean Tri (the c^2 of ``motifs.jackknife``).  The same graphs as
    ``null_draws(edges, n_tf, p, "n3b", labels, factor)``.  c^2 is NaN when the mean is 0 or with one label."""
    start, k_tt = _prepare(edges, n_tf, p)
    tri, _, _ = _draw_undirected(start, k_tt, n_tf, p, _seeds(labels), _attempts("n3b", factor, len(start)), True)
    mean = float(tri.mean()) if len(tri) else math.nan
    if len(tri) < 2 or not mean > 0:
        return mean, math.nan
    return mean, float(tri.var(ddof=1)) / mean ** 2


def mc_p(obs: float, values) -> tuple[float, float, float]:
    """Monte Carlo p-values ``(p_up, p_low, p_two)`` of ``obs`` against the B null ``values``
    (``shared.p_value_empirical``, ``motifs.graph_nulls``): p_up = (1 + #{values >= obs}) / (B + 1), p_low the same
    with <=, p_two = min(1, 2 min(p_up, p_low)).  With B + 1 a multiple of 40 the two-sided test at 0.05 has level
    exactly 0.05 for a continuous exchangeable statistic (``sim.motifs_methods``); ties make it conservative."""
    v = np.asarray(values).ravel()
    b = v.size
    p_up = (1 + int(np.count_nonzero(v >= obs))) / (b + 1)
    p_low = (1 + int(np.count_nonzero(v <= obs))) / (b + 1)
    return p_up, p_low, min(1.0, 2 * min(p_up, p_low))


def compare(tri_a, tri_b, factor_a: float, factor_b: float) -> Step:
    """One comparison of the mixing rule on the Tri values of two sets of graphs: it fails when
    |mean_a - mean_b| > 3 sqrt(s_a^2 / n_a + s_b^2 / n_b), s^2 the sample variances (divisor n - 1)."""
    a = np.asarray(tri_a, dtype=float)
    b = np.asarray(tri_b, dtype=float)
    mean_a, mean_b = float(a.mean()), float(b.mean())
    var_a, var_b = float(a.var(ddof=1)), float(b.var(ddof=1))
    threshold = MIX_SD * math.sqrt(var_a / len(a) + var_b / len(b))
    return Step(factor_a, factor_b, mean_a, mean_b, math.sqrt(var_a), math.sqrt(var_b), threshold,
                bool(abs(mean_a - mean_b) > threshold))


def mixing(edges, n_tf: int, p: int, null: str, labels: Sequence[str], mix_labels: Sequence[str],
           draw: Callable[..., Draws] | None = None) -> Mixed:
    """The mixing rule of ``motifs.graph_nulls`` for one null on one graph (run per null, dataset and score at
    kappa = 10; in simulation on every dataset).

    The B graphs of ``labels`` are drawn at the null's own length (``ATTEMPTS``: 100|E|, for N1 and N1b 3|E|).
    Tri of the first 50 is compared (:func:`compare`) with Tri of 50 extra graphs at 300|E| attempts (mixing labels
    0-49).  If the comparison fails, the null is repeated at 300|E| on the same graph labels and the first 50
    graphs of the repeat are compared with 50 extra graphs at 1,000|E| (mixing labels 50-99); if that fails too,
    the null is repeated at 1,000|E|, the last step.  Returns the graphs at the length in force, that length
    (``factor``) and one :class:`Step` per comparison made.

    ``draw`` replaces :func:`null_draws` (same arguments, called with ``factor`` given); the tests use it.
    """
    _check_null(null)
    draw = null_draws if draw is None else draw
    labels, mix_labels = list(labels), list(mix_labels)
    if len(labels) < MIX_GRAPHS or len(mix_labels) != MIX_GRAPHS * len(MIX_FACTORS):
        raise ValueError(f"the mixing rule needs at least {MIX_GRAPHS} graph labels and "
                         f"{MIX_GRAPHS * len(MIX_FACTORS)} mixing labels")
    factor = ATTEMPTS[null]
    draws = draw(edges, n_tf, p, null, labels, factor)
    steps = []
    for s, longer in enumerate(MIX_FACTORS):
        extra = draw(edges, n_tf, p, null, mix_labels[s * MIX_GRAPHS:(s + 1) * MIX_GRAPHS], longer)
        steps.append(compare(draws.tri[:MIX_GRAPHS], extra.tri, factor, longer))
        if not steps[-1].failed:
            break
        factor = longer
        draws = draw(edges, n_tf, p, null, labels, factor)
    return Mixed(draws, factor, tuple(steps))
