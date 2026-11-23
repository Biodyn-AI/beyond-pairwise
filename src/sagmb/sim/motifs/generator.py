"""Known-truth generator of the C3 simulation: the regulatory digraph G* with planted feed-forward loops, its
weights and reverse arcs, programs, loadings and donors, the latent linear model, the two observation models and
the rewired replicates of the N5 oracle.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``): ``sim.motifs_generator`` (every clause), the N5 clause of
``sim.motifs_methods``, ``sim.motifs_streams`` (one stream per part), ``sim.motifs_real_design_inputs`` (what the
generator reads: detection pools, libraries, s_hub, the arm-A composition) and ``sim.motifs_tier1`` (the cells).
The module reads no file: a design cell, its part labels and the real-design inputs come in as objects with the
fields of ``sim/motifs/design.py`` (``Cell``, ``Parts``) and ``sim/motifs/inputs.py`` (``Inputs``).

Genes are indexed with the |T| TFs first (0 .. |T| - 1) and the |H| targets after them.  An arc ``(a, b)`` means
a -> b with weight beta_ab = ``B[a, b]``; sources are TFs.  ``Params.order[a]`` is the place of TF a in the random
order pi (0 = first), so a forward TF -> TF arc has ``order[a] < order[b]``.

**The swap.**  One proposal draws two arc indices independently and uniformly, with replacement, and exchanges the
targets of the two arcs: (u1 -> v1, u2 -> v2) becomes (u1 -> v2, u2 -> v1).  It is refused, and still counts as a
proposal, when a new arc is already present (this covers equal indices, equal sources and equal targets), is a
self-loop or runs against pi.  Every node keeps its in- and its out-degree, so the numbers of TF -> TF and of
TF -> target arcs stay as drawn.  The proposal that undoes a move has the same probability as the move, so the
chain without a filter is symmetric and lazy, and uniform on the graphs it can reach.  The chains are compiled
(serial) and read their proposals from arrays drawn with ``common.rng(label)``.

**Order of the draws, one generator per part** (``sim.motifs_streams``):

* ``pi``: ``pareto(1.5, |T|)`` (the propensities are (1 + draw)^g), then ``permutation(|T|)`` (the TF at each
  place of pi).
* ``graph``: the TF -> target arcs, then the TF -> TF arcs (each in rounds: for the m arcs still missing, m
  uniforms that pick the sources by the inverse CDF of w, then m integers for the targets; pairs are taken in the
  order drawn and a pair already present is skipped); ``integers(0, |E*|, (10|E*|, 2))`` for the burn-in on the
  arcs in the order drawn; ``integers(0, |E*|, (200|E*|, 2))`` for the side chain of Fbar_0, which starts from the
  burned-in graph with its arcs sorted by (source, target).
* ``plant``: ``integers(0, |E*|, (200|E*|, 2))``, then ``random(200|E*|)``; proposal t uses row t and uniform t,
  on the burned-in arcs sorted by (source, target).
* ``weights``: ``uniform(0.4, 0.9, |E*|)``, then ``random(|E*|)`` (positive below 0.7), for the arcs of G* sorted
  by (source, target).
* ``mutual``: ``permutation(n_TT)`` whose first round-half-up(psi n_TT) entries choose the TF -> TF arcs (in sorted
  order) that get a reverse arc; then ``uniform(0.4, 0.9, m)`` and ``random(m)`` for the reverse weights, in the
  sorted order of the chosen arcs.
* ``loadings``: ``random(p)`` (loads below 0.3), ``integers(0, k0, p)`` (the program), ``uniform(0.3, 0.8, p)``,
  ``random(p)`` (positive below 0.8); nothing is drawn when k0 = 0.
* ``detection``: ``integers(0, |pool of TFs|, |T|)``, then ``integers(0, |pool of targets|, |H|)``.
* ``cells``: ``permutation(n)``: row i takes the labels of entry ``perm[i]`` of the sorted label list (types in
  order; in arm A donors in order and states within a donor).
* ``programs``: ``standard_normal((n, C - 1))`` for the type dimensions, then ``standard_normal((n, k_extra))``.
* ``donors`` (arm A): ``standard_normal((D, C - 1))`` for the offsets, then ``standard_normal(D)`` for the log
  library factors: the donor library factor is drawn here, after the offsets.
* ``library``: ``standard_normal(n)``.
* ``latent``: ``standard_normal((n, p))`` in float32, row by row.
* ``counts``: ``negative_binomial(3, 3 / (3 + mean))`` for the ``(n, p)`` matrix, row by row.

An N5 replicate draws from the one stream of its label, in this order: the 200|E*| proposals of its rewiring,
then the parts ``cells``, ``programs``, ``donors``, ``library``, ``latent`` and ``counts`` as above.

Readings, where the texts are silent: Pareto(1.5) is the Lomax draw of numpy, so 1 + Pareto is at least 1; the
bisection for g runs on [0, 64] until the interval has no interior float; a TF -> TF arc is drawn as a source
(proportional to w) and a target (uniform among the other TFs) and then turned along pi; proposals, not accepted
moves, are counted everywhere; Fbar_0 comes from a side chain and the phi = 0 graph is the state at the end of the
burn-in; the planting stops at the first state with F >= (1 + phi) Fbar_0; a gene's program is uniform among the k0
programs; type C (the last, the smallest) has mean 0; a gene is centred and scaled with divisor n over the cells of
its dataset; alpha_j solves the detection equation given the realised libraries and latent values, on the bracket
[-30, 0], and a target outside the bracket takes its end (counted); the latent matrix is float32.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np
from numba import njit
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import splu

from sagmb import common
from sagmb.sim.motifs.inputs import DONOR_LIBRARY_LOG_SD     # log-SD of the donor library factor, exp(N(0, 0.2^2))

PARETO_SHAPE = 1.5
HUB_FRACTION = Fraction(1, 10)      # the ceil(0.1 |T|) largest propensities carry s_hub
G_HIGH = 64.0                       # upper end of the bisection bracket of g
TARGET_ARCS = 15                    # TF -> target arcs per TF
TF_ARCS = Fraction(3, 2)            # TF -> TF arcs per TF (rounded half up)
BURN_IN = 10                        # proposals of the burn-in, in units of |E*|
FBAR_STATES = 200                   # states of the side chain, one every |E*| proposals
PLANT_MAX = 200                     # proposals of the planting at most, in units of |E*|
N5_PROPOSALS = 200                  # proposals of an N5 rewiring, in units of |E*|
W_LOW, W_HIGH, W_POSITIVE = 0.4, 0.9, 0.7
RADIUS_MAX = 0.8                    # spectral radius allowed for the TF-TF block (arm PSI)
TYPE_RATIO = Fraction(3, 5)         # type shares proportional to 0.6^c
TYPE_MEAN, TYPE_SD = 2.0, 0.5
LOAD_P, LOAD_LOW, LOAD_HIGH, LOAD_POSITIVE = 0.3, 0.3, 0.8, 0.8
DONOR_SD = 0.3                      # SD of a donor offset; the library factor has DONOR_LIBRARY_LOG_SD (inputs)
SLOPE, NB_SIZE, SCALE = 0.7, 3.0, 1e4   # NB_SIZE: the one size of the counts and of the detection equation
ALPHA_LOW, ALPHA_HIGH, ALPHA_TOL, ALPHA_ITER = -30.0, 0.0, 1e-12, 200
CHUNK = 1 << 22                     # entries of the (rows, p) blocks in which the latent and the counts are drawn
DATASET_PARTS = ("cells", "programs", "donors", "library", "latent", "counts")


@dataclass(frozen=True)
class Params:
    """The parameter parts of a dataset (shared by the datasets that share the labels of these parts).

    ``order``: place of each TF in pi (None for regulation 'none'); ``propensity``: w, scaled to sum 1; ``arcs``:
    int32 ``(E, 2)`` rows (source, target) of G*, sorted by source and then target; ``weights``: beta of each arc;
    ``mutual``: int32 ``(m, 2)`` reverse arcs (source, target) of arm PSI with ``mutual_weights`` after the
    rescaling by c (empty when c = 0); ``loadings``: Lambda ``(p, k0)``; ``detection``: assigned detection
    ``(p,)`` (None under O1); ``info``: what the tables report (see :func:`parameters`).
    """
    n_tf: int
    p: int
    order: np.ndarray | None
    propensity: np.ndarray | None
    arcs: np.ndarray
    weights: np.ndarray
    mutual: np.ndarray
    mutual_weights: np.ndarray
    loadings: np.ndarray
    detection: np.ndarray | None
    info: dict = field(default_factory=dict)


@dataclass
class Dataset:
    """One simulated dataset.

    ``X``: float32 ``(n, p)``, log1p(1e4 y / sum y) under O2 and the standardised latent under O1; ``counts``:
    int32 ``(n, p)`` (None under O1 or when dropped); ``cell_type``: type of each row, 0 .. C - 1; ``donor`` and
    ``block`` (donor x C + type): arm A only; ``type_counts``: cells per type; ``scores``: the factor scores f
    ``(n, k0)``, donor offsets included; ``library``: l_i and ``alpha``: alpha_j (O2); ``latent``: the standardised
    latent, kept on request; ``info``: all-zero cells, genes whose detection target met a bracket end, and for an
    N5 replicate its rewired ``arcs`` with their ``weights``, the FFL count ``F`` and the accepted moves.
    """
    X: np.ndarray
    counts: np.ndarray | None
    cell_type: np.ndarray
    donor: np.ndarray | None
    block: np.ndarray | None
    type_counts: np.ndarray
    info: dict
    scores: np.ndarray | None = None
    library: np.ndarray | None = None
    alpha: np.ndarray | None = None
    latent: np.ndarray | None = None


# ----------------------------------------------------------------------------
# Compiled kernels (serial; no kernel draws a random number)
# ----------------------------------------------------------------------------


@njit(cache=True)
def _allowed(adj, pos, n_tf, u1, v1, u2, v2):
    """May (u1 -> v1, u2 -> v2) become (u1 -> v2, u2 -> v1)?  No duplicate, no self-loop, no arc against pi."""
    if adj[u1, v2] != 0 or adj[u2, v1] != 0:
        return False
    if v2 < n_tf and pos[u1] >= pos[v2]:
        return False
    if v1 < n_tf and pos[u2] >= pos[v1]:
        return False
    return True


@njit(cache=True)
def _chain(src, dst, adj, pos, n_tf, idx):
    """The unbiased swap chain: one proposal per row of ``idx``; changes ``dst`` and ``adj``; accepted moves."""
    accepted = 0
    for k in range(idx.shape[0]):
        i = idx[k, 0]
        j = idx[k, 1]
        u1 = src[i]
        v1 = dst[i]
        u2 = src[j]
        v2 = dst[j]
        if _allowed(adj, pos, n_tf, u1, v1, u2, v2):
            adj[u1, v1] = 0
            adj[u2, v2] = 0
            adj[u1, v2] = 1
            adj[u2, v1] = 1
            dst[i] = v2
            dst[j] = v1
            accepted += 1
    return accepted


@njit(cache=True)
def _ffl_adj(adj, n_tf):
    """Directed FFL count of an acyclic graph held as the int8 adjacency of its TF rows."""
    p = adj.shape[1]
    total = 0
    for a in range(n_tf):
        for b in range(n_tf):
            if adj[a, b] != 0:
                s = 0
                for c in range(p):
                    s += adj[a, c] & adj[b, c]
                total += s
    return total


@njit(cache=True)
def _through(adj, n_tf, u, v):
    """FFLs of the graph that hold the arc u -> v: as the shortcut, as the first leg or as the second leg."""
    p = adj.shape[1]
    s = 0
    for b in range(n_tf):
        s += adj[u, b] & adj[b, v]          # u -> b -> v, with u -> v the shortcut
        s += adj[b, u] & adj[b, v]          # b -> u -> v, with u -> v the second leg
    if v < n_tf:
        for c in range(p):
            s += adj[u, c] & adj[v, c]      # u -> v -> c, with u -> v the first leg
    return s


@njit(cache=True)
def _plant(src, dst, adj, pos, n_tf, idx, unif, f, target):
    """Metropolis swaps with acceptance min(1, exp(F' - F)) until F >= target or the proposals run out.

    F is updated from the FFLs that hold the two arcs taken out and the two arcs put in.  Returns (F, proposals
    used, accepted moves).
    """
    used = 0
    accepted = 0
    n = idx.shape[0]
    while f < target and used < n:
        i = idx[used, 0]
        j = idx[used, 1]
        r = unif[used]
        used += 1
        u1 = src[i]
        v1 = dst[i]
        u2 = src[j]
        v2 = dst[j]
        if not _allowed(adj, pos, n_tf, u1, v1, u2, v2):
            continue
        d = -_through(adj, n_tf, u1, v1)
        adj[u1, v1] = 0
        d -= _through(adj, n_tf, u2, v2)
        adj[u2, v2] = 0
        adj[u1, v2] = 1
        d += _through(adj, n_tf, u1, v2)
        adj[u2, v1] = 1
        d += _through(adj, n_tf, u2, v1)
        if d >= 0 or r < math.exp(d):
            dst[i] = v2
            dst[j] = v1
            f += d
            accepted += 1
        else:
            adj[u1, v2] = 0
            adj[u2, v1] = 0
            adj[u1, v1] = 1
            adj[u2, v2] = 1
    return f, used, accepted


@njit(cache=True)
def _ffl_lists(indptr, nbr, p):
    """Directed FFL count from out-neighbour lists (any simple digraph, cycles of two included)."""
    mark = np.zeros(p, np.int8)
    total = 0
    for a in range(p):
        for t in range(indptr[a], indptr[a + 1]):
            mark[nbr[t]] = 1
        for t in range(indptr[a], indptr[a + 1]):
            b = nbr[t]
            for s in range(indptr[b], indptr[b + 1]):
                c = nbr[s]
                if c != a and mark[c] != 0:
                    total += 1
        for t in range(indptr[a], indptr[a + 1]):
            mark[nbr[t]] = 0
    return total


@njit(cache=True)
def _add_programs(x, scores, l_ptr, l_prog, l_val):
    """x += f Lambda', row by row, from the nonzero loadings of each gene."""
    n, p = x.shape
    for i in range(n):
        for j in range(p):
            for t in range(l_ptr[j], l_ptr[j + 1]):
                x[i, j] += l_val[t] * scores[i, l_prog[t]]


@njit(cache=True)
def _propagate(x, src, dst, w):
    """x[:, dst] += w x[:, src] for the arcs in the order given (a topological order), row by row."""
    n = x.shape[0]
    for i in range(n):
        for e in range(src.shape[0]):
            x[i, dst[e]] += w[e] * x[i, src[e]]


@njit(cache=True)
def _standardise(x):
    """Centre and scale each column in place (divisor n); returns the means and SDs before the scaling."""
    n, p = x.shape
    mean = np.zeros(p)
    for i in range(n):
        for j in range(p):
            mean[j] += x[i, j]
    mean /= n
    sd = np.zeros(p)
    for i in range(n):
        for j in range(p):
            d = x[i, j] - mean[j]
            sd[j] += d * d
    for j in range(p):
        sd[j] = math.sqrt(sd[j] / n)
        if sd[j] == 0.0:
            sd[j] = 1.0
    for i in range(n):
        for j in range(p):
            x[i, j] = (x[i, j] - mean[j]) / sd[j]
    return mean, sd


@njit(cache=True)
def _detect(c, ea, size):
    """Mean over the cells of P(y > 0) = 1 - (1 + c_i e^alpha)^-size, and its derivative in alpha.

    ``size`` is the size of the negative binomial counts (the caller passes ``NB_SIZE``).  A whole size is raised
    by repeated multiplication (size 3: t t t), any other by ``**``.
    """
    n = c.shape[0]
    k = int(size)
    whole = k >= 1 and k == size
    s = 0.0
    d = 0.0
    for i in range(n):
        t = 1.0 / (1.0 + c[i] * ea)
        if whole:
            tp = t
            for _ in range(k - 1):
                tp *= t
        else:
            tp = t ** size
        s += tp
        d += (1.0 - t) * tp
    return 1.0 - s / n, size * d / n


@njit(cache=True)
def _root(c, target, lo, hi, tol, max_iter, size):
    """alpha in [lo, hi] with mean detection ``target``: Newton steps on the logit scale inside a bracket.

    Returns (alpha, end, iterations) with end = -1 or 1 when the target lies at or beyond the detection at the
    lower or upper end of the bracket (alpha is then that end).
    """
    g_lo, _ = _detect(c, math.exp(lo), size)
    if target <= g_lo:
        return lo, -1, 0
    g_hi, _ = _detect(c, math.exp(hi), size)
    if target >= g_hi:
        return hi, 1, 0
    a = math.log(((1.0 - target) ** (-1.0 / size) - 1.0) / c.mean())        # the root if all cells were equal
    if not (a > lo and a < hi):
        a = 0.5 * (lo + hi)
    logit_t = math.log(target / (1.0 - target))
    for it in range(1, max_iter + 1):
        g, dg = _detect(c, math.exp(a), size)
        r = g - target
        if abs(r) <= tol:
            return a, 0, it
        if r < 0:
            lo = a
        else:
            hi = a
        step = 0.5 * (lo + hi)
        if dg > 0.0 and g > 0.0 and g < 1.0:
            newton = a - (math.log(g / (1.0 - g)) - logit_t) * g * (1.0 - g) / dg
            if newton > lo and newton < hi:
                step = newton
        if step == a or not (step > lo and step < hi):
            return a, 0, it
        a = step
    return a, 0, max_iter


@njit(cache=True)
def _alpha(x, lib, det, lo, hi, tol, max_iter, slope, size):
    """alpha_j of every gene: the mean over the cells of P(y_ij > 0) equals ``det[j]``, y_ij negative binomial
    with mean lib_i exp(alpha_j + slope x_ij) and the given size.  Genes are handled in blocks of 32 columns."""
    n, p = x.shape
    alpha = np.empty(p)
    end = np.zeros(p, np.int8)
    iters = np.zeros(p, np.int32)
    width = 32
    c = np.empty((width, n))
    for j0 in range(0, p, width):
        m = min(width, p - j0)
        for i in range(n):
            li = lib[i] / size
            for b in range(m):
                c[b, i] = li * math.exp(slope * x[i, j0 + b])
        for b in range(m):
            a, e, it = _root(c[b], det[j0 + b], lo, hi, tol, max_iter, size)
            alpha[j0 + b] = a
            end[j0 + b] = e
            iters[j0 + b] = it
    return alpha, end, iters


@njit(cache=True)
def _log_normalise(y, out, scale):
    """out = log1p(scale y_ij / sum_j y_ij) row by row; a row of zeros stays zero.  Returns the all-zero rows."""
    n, p = y.shape
    zero = 0
    for i in range(n):
        tot = 0
        for j in range(p):
            tot += y[i, j]
        if tot == 0:
            zero += 1
            for j in range(p):
                out[i, j] = 0.0
            continue
        for j in range(p):
            v = y[i, j]
            if v > 0:
                out[i, j] = math.log1p(scale * v / tot)
            else:
                out[i, j] = 0.0
    return zero


# ----------------------------------------------------------------------------
# Counts fixed by the design
# ----------------------------------------------------------------------------


def half_up(x) -> int:
    """floor(x + 1/2) of a rational: the rounding of every count derived from a product."""
    return math.floor(Fraction(x) + Fraction(1, 2))


def arc_counts(n_tf: int) -> tuple[int, int]:
    """(TF -> target arcs, TF -> TF arcs) = (15|T|, 1.5|T| rounded half up): 1,500 and 150; 2,445 and 245."""
    return TARGET_ARCS * int(n_tf), half_up(TF_ARCS * int(n_tf))


def hub_count(n_tf: int) -> int:
    """ceil(0.1 |T|)."""
    return math.ceil(HUB_FRACTION * int(n_tf))


def type_counts(n: int, n_types: int) -> np.ndarray:
    """Cells per type for shares proportional to 0.6^c, c = 1..C, by largest remainder (ties: the smaller c).

    n = 2,000: C = 4 gives 919, 551, 331, 199 and C = 9 gives 808, 485, 291, 174, 105, 63, 38, 23, 13.
    """
    q = [TYPE_RATIO ** c for c in range(1, int(n_types) + 1)]
    total = sum(q)
    exact = [int(n) * v / total for v in q]
    counts = [math.floor(v) for v in exact]
    by_remainder = sorted(range(len(q)), key=lambda c: (-(exact[c] - counts[c]), c))
    for c in by_remainder[: int(n) - sum(counts)]:
        counts[c] += 1
    return np.array(counts, dtype=np.int64)


# ----------------------------------------------------------------------------
# The regulatory digraph
# ----------------------------------------------------------------------------


def propensities(pareto: np.ndarray, s_hub: float) -> tuple[np.ndarray, float, float]:
    """w_a = (1 + Pareto_a)^g scaled to sum 1, g and the share of the ceil(0.1 |T|) largest w.

    g is found by bisection on [0, 64], halving until the interval has no interior float, so that the share equals
    ``s_hub``; a value of ``s_hub`` at or below the share at g = 0 gives g = 0 and one at or above the share at
    g = 64 gives g = 64 (the share returned then differs from ``s_hub``).
    """
    lx = np.log1p(np.asarray(pareto, dtype=float))
    lx = lx - lx.max()
    top = np.argsort(-lx, kind="stable")[: hub_count(len(lx))]

    def share(g: float) -> float:
        w = np.exp(g * lx)
        return float(w[top].sum() / w.sum())

    lo, hi = 0.0, G_HIGH
    if s_hub <= share(lo):
        g = lo
    elif s_hub >= share(hi):
        g = hi
    else:
        while True:
            mid = 0.5 * (lo + hi)
            if not lo < mid < hi:
                break
            if share(mid) < s_hub:
                lo = mid
            else:
                hi = mid
        g = lo if abs(share(lo) - s_hub) <= abs(share(hi) - s_hub) else hi
    w = np.exp(g * lx)
    return w / w.sum(), float(g), share(g)


def initial_arcs(gen: np.random.Generator, w: np.ndarray, order: np.ndarray, n_tf: int,
                 n_target: int) -> np.ndarray:
    """The arcs before the burn-in, int64 ``(E, 2)`` in the order drawn: TF -> target arcs, then TF -> TF arcs.

    Sources proportional to ``w``; a target uniform among the |H| targets, or among the other TFs for a TF -> TF
    arc, which is then turned so that it runs along ``order``; a pair already present is skipped and drawn again.
    """
    n_tn, n_tt = arc_counts(n_tf)
    if n_tn > n_tf * n_target or n_tt > n_tf * (n_tf - 1) // 2:
        raise ValueError(f"{n_tn} + {n_tt} arcs do not fit {n_tf} TFs and {n_target} targets")
    cdf = np.cumsum(w)
    cdf = cdf / cdf[-1]
    present = np.zeros((n_tf, n_tf + n_target), dtype=bool)
    arcs: list[tuple[int, int]] = []
    for tf_block, need in ((False, n_tn), (True, n_tt)):
        have = 0
        while have < need:
            m = need - have
            s = np.minimum(np.searchsorted(cdf, gen.random(m), side="right"), n_tf - 1)
            if tf_block:
                t = gen.integers(0, n_tf - 1, m)
                t = t + (t >= s)
            else:
                t = n_tf + gen.integers(0, n_target, m)
            for a, b in zip(s.tolist(), t.tolist()):
                if tf_block and order[a] > order[b]:
                    a, b = b, a
                if not present[a, b]:
                    present[a, b] = True
                    arcs.append((a, b))
                    have += 1
    return np.array(arcs, dtype=np.int64).reshape(-1, 2)


def _state(arcs: np.ndarray, n_tf: int, p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kernel arrays of an arc list: sources, targets, and the int8 adjacency of the TF rows."""
    arcs = np.asarray(arcs, dtype=np.int64).reshape(-1, 2)
    src, dst = arcs[:, 0].copy(), arcs[:, 1].copy()
    adj = np.zeros((n_tf, p), dtype=np.int8)
    adj[src, dst] = 1
    return src, dst, adj


def _sorted(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    k = np.lexsort((dst, src))
    return np.column_stack([src[k], dst[k]]).astype(np.int32)


def ffl_count(arcs, p: int) -> int:
    """Directed feed-forward loops of a digraph: the triples of distinct nodes (a, b, c) with a -> b, b -> c and
    a -> c.  ``arcs`` are rows (source, target) on nodes 0 .. p - 1; self-loops and repeated rows are ignored."""
    arcs = np.asarray(arcs, dtype=np.int64).reshape(-1, 2)
    arcs = np.unique(arcs[arcs[:, 0] != arcs[:, 1]], axis=0)          # sorted by source, then target
    indptr = np.zeros(int(p) + 1, dtype=np.int64)
    np.cumsum(np.bincount(arcs[:, 0], minlength=int(p)), out=indptr[1:])
    return int(_ffl_lists(indptr, np.ascontiguousarray(arcs[:, 1]), int(p)))


def rewire(arcs: np.ndarray, order: np.ndarray, n_tf: int, p: int, idx: np.ndarray) -> tuple[np.ndarray, int]:
    """Run the proposals ``idx`` (rows of two arc indices) of the unbiased swap on an arc list.

    Row k of the result has the source of row k of ``arcs``, so a weight held per row moves with its arc as the N5
    clause of ``sim.motifs_methods`` states.  Returns (arcs int32, accepted moves).
    """
    src, dst, adj = _state(arcs, n_tf, p)
    accepted = _chain(src, dst, adj, np.asarray(order, dtype=np.int64), n_tf,
                      np.ascontiguousarray(idx, dtype=np.int64).reshape(-1, 2))
    return np.column_stack([src, dst]).astype(np.int32), int(accepted)


def base_graph(order: np.ndarray, w: np.ndarray, n_tf: int, n_target: int, label: str) -> tuple[np.ndarray, dict]:
    """The burned-in graph of a base draw (part ``graph``) and Fbar_0.

    Initial arcs, 10|E*| proposals of the unbiased swap, then a side chain from the burned-in graph whose FFL count
    is read after |E*|, 2|E*|, ..., 200|E*| proposals; Fbar_0 is the mean of the 200 counts.  Returns the burned-in
    arcs sorted by (source, target) and a dict with ``F_burn``, ``Fbar_0``, ``F_side_sd`` and ``accept_burn``.
    """
    gen = common.rng(label)
    order = np.asarray(order, dtype=np.int64)
    p = n_tf + n_target
    start = initial_arcs(gen, w, order, n_tf, n_target)
    n_arcs = len(start)
    src, dst, adj = _state(start, n_tf, p)
    accepted = _chain(src, dst, adj, order, n_tf, gen.integers(0, n_arcs, size=(BURN_IN * n_arcs, 2)))
    arcs = _sorted(src, dst)
    f_burn = int(_ffl_adj(adj, n_tf))
    src, dst, adj = _state(arcs, n_tf, p)
    idx = gen.integers(0, n_arcs, size=(FBAR_STATES * n_arcs, 2))
    f_side = np.empty(FBAR_STATES)
    for s in range(FBAR_STATES):
        _chain(src, dst, adj, order, n_tf, idx[s * n_arcs:(s + 1) * n_arcs])
        f_side[s] = _ffl_adj(adj, n_tf)
    return arcs, {"F_burn": f_burn, "Fbar_0": float(f_side.mean()), "F_side_sd": float(f_side.std()),
                  "accept_burn": accepted / max(1, BURN_IN * n_arcs)}


def plant(arcs: np.ndarray, order: np.ndarray, n_tf: int, p: int, phi: float, fbar: float,
          label: str) -> tuple[np.ndarray, dict]:
    """Plant feed-forward loops (part ``plant``): Metropolis swaps from the burned-in graph, accepted with
    probability min(1, exp(F' - F)), until F >= (1 + phi) Fbar_0 or 200|E*| proposals are used.

    Returns the arcs sorted by (source, target) and a dict with ``F``, ``proposals``, ``accepted`` and ``short``
    (the graph stayed below its target and is kept).
    """
    gen = common.rng(label)
    n_arcs = len(arcs)
    src, dst, adj = _state(arcs, n_tf, p)
    target = (1.0 + float(phi)) * float(fbar)
    idx = gen.integers(0, n_arcs, size=(PLANT_MAX * n_arcs, 2))
    unif = gen.random(PLANT_MAX * n_arcs)
    f, used, accepted = _plant(src, dst, adj, np.asarray(order, dtype=np.int64), n_tf, idx, unif,
                               int(_ffl_adj(adj, n_tf)), target)
    return _sorted(src, dst), {"F": int(f), "proposals": int(used), "accepted": int(accepted),
                               "short": bool(f < target)}


def draw_weights(gen: np.random.Generator, m: int) -> np.ndarray:
    """m weights s U(0.4, 0.9), s = +1 with probability 0.7: the magnitudes first, then the signs."""
    mag = gen.uniform(W_LOW, W_HIGH, m)
    return np.where(gen.random(m) < W_POSITIVE, mag, -mag)


def spectral_radius(b: np.ndarray) -> float:
    """Spectral radius of a square matrix, from the eigenvalues of its strongly connected blocks (the acyclic
    part of a weight matrix contributes zeros, which a dense eigenvalue routine would return with error)."""
    b = np.asarray(b, dtype=float)
    n_comp, comp = csgraph.connected_components(sparse.csr_matrix(b != 0), directed=True, connection="strong")
    radius = float(np.abs(np.diag(b)).max()) if len(b) else 0.0
    for k in np.flatnonzero(np.bincount(comp, minlength=n_comp) > 1):
        nodes = np.flatnonzero(comp == k)
        radius = max(radius, float(np.abs(np.linalg.eigvals(b[np.ix_(nodes, nodes)])).max()))
    return radius


def mutual_arcs(arcs: np.ndarray, weights: np.ndarray, n_tf: int, psi: float,
                label: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Reverse arcs of arm PSI (part ``mutual``) and their rescaling.

    round-half-up(psi x n_TT) of the TF -> TF arcs, chosen uniformly without replacement, get a reverse arc with
    its own weight.  If the spectral radius of the TF-TF block of B exceeds 0.8, the reverse weights (only they)
    are multiplied by c, the largest of 1, 0.99, ..., 0.01, 0 with radius <= 0.8; c = 0 removes the reverse arcs
    (empty arrays are returned) and sets the flag ``c_zero``.  Returns the reverse arcs (source, target), their
    weights after the rescaling, and a dict with ``n_mutual`` (reverse arcs drawn), ``c``, ``c_zero``, ``radius``
    (after the rescaling) and ``radius_unscaled``.
    """
    tt = np.flatnonzero(arcs[:, 1] < n_tf)
    m = half_up(Fraction(str(psi)) * len(tt))
    gen = common.rng(label)
    chosen = tt[np.sort(gen.permutation(len(tt))[:m])]
    w_rev = draw_weights(gen, m)
    rev = np.ascontiguousarray(arcs[chosen][:, ::-1]).astype(np.int32)
    block = np.zeros((n_tf, n_tf))
    block[arcs[tt, 0], arcs[tt, 1]] = weights[tt]
    unscaled = c = radius = None
    for step in range(100, -1, -1):
        c = step / 100.0
        block[rev[:, 0], rev[:, 1]] = c * w_rev
        radius = spectral_radius(block)
        if unscaled is None:
            unscaled = radius
        if radius <= RADIUS_MAX:
            break
    info = {"c": c, "c_zero": bool(c == 0.0), "radius": radius, "radius_unscaled": unscaled, "n_mutual": int(m)}
    if c == 0.0:
        return rev[:0], w_rev[:0], info
    return rev, c * w_rev, info


def draw_loadings(p: int, k0: int, label: str) -> np.ndarray:
    """Lambda ``(p, k0)`` (part ``loadings``): a gene loads on one program with probability 0.3, the program
    uniform among the k0, the loading U(0.3, 0.8) and positive with probability 0.8."""
    lam = np.zeros((p, k0))
    if k0 == 0:
        return lam
    gen = common.rng(label)
    loads = gen.random(p) < LOAD_P
    prog = gen.integers(0, k0, p)
    mag = gen.uniform(LOAD_LOW, LOAD_HIGH, p)
    sign = np.where(gen.random(p) < LOAD_POSITIVE, 1.0, -1.0)
    genes = np.flatnonzero(loads)
    lam[genes, prog[genes]] = mag[genes] * sign[genes]
    return lam


def draw_detection(n_tf: int, n_target: int, inputs, label: str) -> np.ndarray:
    """Assigned detection of every gene (part ``detection``): TFs from the pool of TFs, targets from the pool of
    non-TF genes, with replacement."""
    gen = common.rng(label)
    det_tf, det_target = np.asarray(inputs.det_tf, dtype=float), np.asarray(inputs.det_target, dtype=float)
    i = gen.integers(0, len(det_tf), n_tf)
    j = gen.integers(0, len(det_target), n_target)
    return np.concatenate([det_tf[i], det_target[j]])


def parameters(cell, parts, inputs) -> Params:
    """The parameter parts of a dataset of ``cell`` on the part labels ``parts`` (``sim.motifs_generator``).

    ``info`` holds: ``n_tt``, ``n_tn`` (arc counts), ``g`` and ``hub_share`` (the share of the propensities of the
    ceil(0.1 |T|) largest, equal to s_hub unless g met an end of its bracket), ``hub_share_arcs`` (the share of the
    arcs of G* whose source is among the ceil(0.1 |T|) TFs of largest out-degree), ``accept_burn``, ``F_burn``,
    ``Fbar_0``, ``F_side_sd``, ``F`` (FFL count of G*), ``phi`` (the target), ``phi_hat`` = F / Fbar_0 - 1,
    ``short`` (below its target after 200|E*| proposals), ``proposals`` and ``accepted`` (planting), and for arm
    PSI ``n_mutual``, ``c``, ``c_zero``, ``radius``, ``radius_unscaled``; ``n_loaded`` genes with a loading.
    """
    n_tf, n_target = int(cell.n_tf), int(cell.n_target)
    p = n_tf + n_target
    k0 = int(cell.n_types) - 1 + int(cell.k_extra)
    info: dict = {"n_tt": 0, "n_tn": 0, "g": math.nan, "hub_share": math.nan, "hub_share_arcs": math.nan,
                  "accept_burn": math.nan, "F_burn": 0, "Fbar_0": math.nan, "F_side_sd": math.nan, "F": 0,
                  "phi": None, "phi_hat": math.nan, "short": False, "proposals": 0, "accepted": 0,
                  "n_mutual": 0, "c": None, "c_zero": False, "radius": 0.0, "radius_unscaled": 0.0}
    order = w = None
    arcs = np.zeros((0, 2), dtype=np.int32)
    weights = np.zeros(0)
    mutual, mutual_w = np.zeros((0, 2), dtype=np.int32), np.zeros(0)
    if cell.regulation != "none":
        gen = common.rng(parts.pi)
        pareto = gen.pareto(PARETO_SHAPE, n_tf)
        order = np.empty(n_tf, dtype=np.int64)
        order[gen.permutation(n_tf)] = np.arange(n_tf)
        w, g, share = propensities(pareto, float(inputs.s_hub))
        arcs, base = base_graph(order, w, n_tf, n_target, parts.graph)
        phi = float(cell.phi or 0.0)
        info.update(base, g=g, hub_share=share, phi=phi, F=base["F_burn"])
        if phi > 0:
            arcs, planted = plant(arcs, order, n_tf, p, phi, base["Fbar_0"], parts.plant)
            info.update(planted)
        weights = draw_weights(common.rng(parts.weights), len(arcs))
        out_deg = np.sort(np.bincount(arcs[:, 0], minlength=n_tf))[::-1]
        info.update(n_tt=int((arcs[:, 1] < n_tf).sum()), n_tn=int((arcs[:, 1] >= n_tf).sum()),
                    hub_share_arcs=float(out_deg[: hub_count(n_tf)].sum() / len(arcs)),
                    phi_hat=info["F"] / info["Fbar_0"] - 1.0 if info["Fbar_0"] > 0 else math.nan)
        if float(cell.psi or 0.0) > 0:
            mutual, mutual_w, rescaled = mutual_arcs(arcs, weights, n_tf, cell.psi, parts.mutual)
            info.update(rescaled)
    loadings = draw_loadings(p, k0, parts.loadings)
    info["n_loaded"] = int((loadings != 0).any(axis=1).sum())
    detection = draw_detection(n_tf, n_target, inputs, parts.detection) if cell.obs == "O2" else None
    return Params(n_tf=n_tf, p=p, order=order, propensity=w, arcs=arcs, weights=weights, mutual=mutual,
                  mutual_weights=mutual_w, loadings=loadings, detection=detection, info=info)


# ----------------------------------------------------------------------------
# The latent model
# ----------------------------------------------------------------------------


class _Sem:
    """x = (I - B')^-1 (Lambda f + eps) for blocks of rows: the arcs in a topological order, the nonzero loadings
    of each gene and, when B has cycles, the sparse LU of the TF-TF block of I - B'."""

    def __init__(self, params: Params):
        n_tf, p = params.n_tf, params.p
        lam = np.asarray(params.loadings, dtype=float)
        gene, prog = np.nonzero(lam)                                   # row-major: genes in order
        self.l_ptr = np.zeros(p + 1, dtype=np.int64)
        np.cumsum(np.bincount(gene, minlength=p), out=self.l_ptr[1:])
        self.l_prog, self.l_val = prog.astype(np.int64), lam[gene, prog]
        arcs = np.asarray(params.arcs, dtype=np.int64).reshape(-1, 2)
        w = np.asarray(params.weights, dtype=float)
        self.n_tf, self.lu = n_tf, None
        if len(arcs):
            order = np.asarray(params.order, dtype=np.int64)
            to_tf = arcs[:, 1] < n_tf
            rank = np.where(to_tf, order[np.minimum(arcs[:, 1], n_tf - 1)], arcs[:, 1])
            k = np.lexsort((arcs[:, 0], rank))                         # TF -> TF arcs along pi, then the targets
            arcs, w, to_tf = arcs[k], w[k], to_tf[k]
        else:
            to_tf = np.zeros(0, dtype=bool)
        cyclic = len(params.mutual) > 0 and bool(np.any(np.asarray(params.mutual_weights) != 0))
        if cyclic:                                                     # the TF block by LU, the targets by arcs
            rev = np.asarray(params.mutual, dtype=np.int64)
            rows = np.concatenate([arcs[to_tf, 1], rev[:, 1]])         # B'[b, a] = beta_ab
            cols = np.concatenate([arcs[to_tf, 0], rev[:, 0]])
            vals = np.concatenate([w[to_tf], np.asarray(params.mutual_weights, dtype=float)])
            b_t = sparse.csc_matrix((vals, (rows, cols)), shape=(n_tf, n_tf))
            self.lu = splu(sparse.identity(n_tf, format="csc") - b_t)
            arcs, w = arcs[~to_tf], w[~to_tf]
        self.src, self.dst = np.ascontiguousarray(arcs[:, 0]), np.ascontiguousarray(arcs[:, 1])
        self.w = np.ascontiguousarray(w)

    def solve(self, x: np.ndarray, scores: np.ndarray) -> None:
        """``x`` holds eps for a block of rows on entry and the latent values on return."""
        if len(self.l_val):
            _add_programs(x, scores, self.l_ptr, self.l_prog, self.l_val)
        if self.lu is not None:
            u_t = np.ascontiguousarray(x[:, :self.n_tf].T, dtype=np.float64)
            x[:, :self.n_tf] = self.lu.solve(u_t).T
        if len(self.w):
            _propagate(x, self.src, self.dst, self.w)


def solve_latent(u: np.ndarray, params: Params) -> np.ndarray:
    """x with (I - B') x_i = u_i for every row of ``u`` (float32 ``(n, p)``; the programs are not added)."""
    x = np.array(u, dtype=np.float32, order="C")
    _Sem(replace(params, loadings=np.zeros((params.p, 0)))).solve(x, np.zeros((len(x), 0)))
    return x


# ----------------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------------


def _draw(cell, params: Params, inputs, n: int | None, gens: dict, counts: bool, latent: bool) -> Dataset:
    """One dataset from the generators of its parts (``gens``: part -> generator, read in the order ``cells``,
    ``programs``, ``donors``, ``library``, ``latent``, ``counts``)."""
    n = int(cell.n if n is None else n)
    p = params.p
    n_types = int(cell.n_types)
    kt, k_extra = n_types - 1, int(cell.k_extra)
    arm_a = cell.arm == "A"
    o2 = cell.obs == "O2"

    # rows: fixed counts, labels permuted over the rows
    donor = lib_donor = None
    if arm_a:
        comp = np.asarray(inputs.composition(n), dtype=np.int64)
        if comp.shape[1] != n_types or comp.sum() != n:
            raise ValueError("the donor x state counts do not match the cell")
        n_donors = comp.shape[0]
        donor_sorted = np.repeat(np.repeat(np.arange(n_donors), n_types), comp.ravel())
        type_sorted = np.repeat(np.tile(np.arange(n_types), n_donors), comp.ravel())
        t_counts = comp.sum(axis=0)
    else:
        t_counts = type_counts(n, n_types)
        type_sorted = np.repeat(np.arange(n_types), t_counts)
    perm = gens["cells"].permutation(n)
    cell_type = type_sorted[perm]
    if arm_a:
        donor = donor_sorted[perm]

    # programs and donors
    scores = np.zeros((n, kt + k_extra))
    if kt:
        scores[:, :kt] = TYPE_SD * gens["programs"].standard_normal((n, kt))
        rows = np.flatnonzero(cell_type < kt)
        scores[rows, cell_type[rows]] += TYPE_MEAN
    if k_extra:
        scores[:, kt:] = gens["programs"].standard_normal((n, k_extra))
    if arm_a:
        offsets = DONOR_SD * gens["donors"].standard_normal((n_donors, kt))
        lib_donor = np.exp(DONOR_LIBRARY_LOG_SD * gens["donors"].standard_normal(n_donors))
        scores[:, :kt] += offsets[donor]

    # libraries
    lib = None
    if o2:
        z = gens["library"].standard_normal(n)
        if arm_a:
            scale, sd = np.asarray(inputs.L_c, dtype=float), np.asarray(inputs.sigma_within, dtype=float)
            lib = scale[cell_type] * np.exp(sd[cell_type] * z) * lib_donor[donor]
        else:
            lib = float(inputs.L) * np.exp(float(inputs.sigma_l) * z)

    # latent values, standardised over the cells of the dataset
    sem = _Sem(params)
    x = np.empty((n, p), dtype=np.float32)
    step = max(1, CHUNK // p)
    for a in range(0, n, step):
        gens["latent"].standard_normal(dtype=np.float32, out=x[a:a + step])
        sem.solve(x[a:a + step], scores[a:a + step])
    _, sd_raw = _standardise(x)
    info = {"n": n, "p": p, "obs": cell.obs, "latent_sd_max": float(sd_raw.max()), "zero_cells": 0,
            "alpha_low": 0, "alpha_high": 0, "alpha_end_genes": np.zeros(0, dtype=np.int64), "alpha_iterations": 0}
    out = Dataset(X=x, counts=None, cell_type=cell_type, donor=donor,
                  block=donor * n_types + cell_type if arm_a else None, type_counts=t_counts, info=info,
                  scores=scores, library=lib, latent=x if latent else None)
    if not o2:
        return out

    # counts and the log-normalised matrix
    alpha, end, iters = _alpha(x, lib, np.asarray(params.detection, dtype=float), ALPHA_LOW, ALPHA_HIGH, ALPHA_TOL,
                               ALPHA_ITER, SLOPE, NB_SIZE)
    obs = np.empty_like(x) if latent else x                           # in place unless the latent is kept
    y_all = np.empty((n, p), dtype=np.int32) if counts else None
    zero = 0
    for a in range(0, n, step):
        mu = x[a:a + step].astype(np.float64)
        mu *= SLOPE
        mu += alpha
        np.exp(mu, out=mu)
        mu *= lib[a:a + step, None]
        mu += NB_SIZE
        np.divide(NB_SIZE, mu, out=mu)                                 # success probability size / (size + mean)
        y = gens["counts"].negative_binomial(NB_SIZE, mu)
        if y_all is not None:
            y_all[a:a + step] = y
        zero += _log_normalise(y, obs[a:a + step], SCALE)
    info.update(zero_cells=int(zero), alpha_low=int((end < 0).sum()), alpha_high=int((end > 0).sum()),
                alpha_end_genes=np.flatnonzero(end != 0), alpha_iterations=int(iters.max()))
    out.X, out.counts, out.alpha = obs, y_all, alpha
    return out


def dataset(cell, params: Params, parts, inputs, n: int | None = None, counts: bool = True,
            latent: bool = False) -> Dataset:
    """A dataset of ``cell`` with the parameters ``params``, its per-dataset parts on the labels of ``parts``.

    ``n`` overrides the cell's n (truth datasets: the type counts, or in arm A the donor x state counts
    ``inputs.composition(n)``, are fixed at that n).  ``counts=False`` drops the count matrix and ``latent=True``
    keeps the standardised latent next to ``X``; without it the O2 matrix is written over the latent, so a dataset
    of 50,000 cells and 2,200 genes holds one float32 matrix.
    """
    arm_a, o2 = cell.arm == "A", cell.obs == "O2"
    needed = {"cells": True, "programs": int(cell.n_types) - 1 + int(cell.k_extra) > 0, "donors": arm_a,
              "library": o2, "latent": True, "counts": o2}
    gens = {part: common.rng(getattr(parts, part)) for part in DATASET_PARTS if needed[part]}
    return _draw(cell, params, inputs, n, gens, counts, latent)


def n5_dataset(cell, params: Params, parts, label: str, inputs, counts: bool = True,
               latent: bool = False) -> Dataset:
    """An N5 replicate (``sim.motifs_methods``): the generator of ``cell`` with G* replaced by a fresh rewiring.

    200|E*| proposals of the unbiased swap from G*, each arc keeping its weight; the true loadings and detections;
    fresh cell-type permutation, programs, donors, libraries, noise and counts.  Every draw comes from the one
    stream ``label``, the proposals first (``parts`` is not read).  ``info`` holds the rewired ``arcs`` with their
    ``weights`` (row k keeps the source and the weight of row k of ``params.arcs``), ``F`` and ``accepted``.
    """
    if len(params.mutual):
        raise ValueError("an N5 rewiring is defined for an acyclic G* only (no N5 in arm PSI)")
    gen = common.rng(label)
    n_arcs = len(params.arcs)
    arcs, accepted = params.arcs, 0
    if n_arcs:
        arcs, accepted = rewire(params.arcs, params.order, params.n_tf, params.p,
                                gen.integers(0, n_arcs, size=(N5_PROPOSALS * n_arcs, 2)))
    out = _draw(cell, replace(params, arcs=arcs), inputs, None, dict.fromkeys(DATASET_PARTS, gen), counts, latent)
    out.info.update(arcs=arcs, weights=params.weights, F=ffl_count(arcs, params.p), accepted=accepted)
    return out
