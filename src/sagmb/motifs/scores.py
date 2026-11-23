"""Scores of C3: midranks, S1 (|Spearman|), the per-block gene eligibility, S2 (the weighted within-block Fisher z)
with its weights, and the Ledoit-Wolf partial-correlation score of the simulation.

Keys followed:

* ``motifs.scores``, S1: s_ab = |Spearman| with midranks (average ranks, zeros one tie block) over all cells.
* ``motifs.scores``, S2: s_ab = |zbar_ab|, zbar_ab = sum_b (n_b - 3) atanh(r_ab,b) / W_ab with W_ab = sum_b
  (n_b - 3) over the blocks with n_b >= 10 cells in which both genes pass ``shared.block_gene_detection`` on those
  cells; r_ab,b is the within-block Spearman correlation (midranks recomputed within the block), |r| clipped at
  0.999 before atanh; a pair without a contributing block or with W_ab < W_min = 0.25 x the median of W_ab over C
  has s = 0.  W_ab depends only on the per-block one-gene eligibility (:func:`s2_weights` needs nothing else).
* ``shared.block_gene_detection``: a gene passes in a block when it has at least ``min_nonzero`` = 5 nonzero cells
  there and its nonzero cells are at least ``min_fraction`` = 0.05 of the block's cells.
* ``motifs.objects``: a gene with fewer than 5 nonzero cells in the dataset gets s = 0 for all its pairs
  (:func:`s1` sets it; under S2 such a gene is eligible in no block).
* ``sim.motifs_methods``, score variants: the Ledoit-Wolf partial correlation (:func:`lw_partial`), simulation only.

``X`` is the expression matrix ``(n, p)`` of a dataset (x of ``shared.log_transform``: a zero count is a zero of
``X``), cells in rows, genes in columns with the first ``n_tf`` columns the TFs.  A score matrix is ``(n_tf, p)``,
entry ``[a, b]`` for TF ``a`` and gene ``b``; an entry ``[a, a]`` is no pair of C and is never read.

Blocks.  :func:`block_layout` lists the blocks with at least 10 cells in increasing order of their value and the
rows of each, block after block.  A matrix "in layout order" has one row per such cell in that order: block ``i``
owns its rows ``starts[i]:starts[i + 1]``.  :func:`block_midranks` returns the within-block midranks in layout
order and :func:`s2_from_ranks` turns any matrix of within-block rank values in layout order into S2 with a given
eligibility and weight floor: the replicates of the within-block null use it with the observed eligibility, W and
W_min, as ``motifs.n4`` (9) asks.

Correlations are computed in float32 BLAS from centred and scaled columns (their means and sums of squares in
float64); the Fisher z sums and the weights of S2 and the whole Ledoit-Wolf score are float64.  A float32
correlation over thousands of cells differs from its float64 value by about 1e-7 for most pairs and by up to about
1e-5 for a gene whose sum is carried by a few cells; the tests state both bounds.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy import linalg

from sagmb.common import PRESPECIFIED
from sagmb.motifs import graph

DETECTION = PRESPECIFIED["shared"]["block_gene_detection"]     # {'min_nonzero': 5, 'min_fraction': 0.05}
MIN_BLOCK_CELLS = 10           # motifs.scores: blocks with n_b >= 10 cells
Z_CLIP = 0.999                 # motifs.scores: |r| clipped at 0.999 before atanh
W_MIN_FRACTION = 0.25          # motifs.scores: W_min = 0.25 x the median of W_ab over C
_ROWS = 512                    # rows per chunk when columns are centred and scaled


# ----------------------------------------------------------------------------
# Midranks and S1
# ----------------------------------------------------------------------------


def midranks(X: np.ndarray) -> np.ndarray:
    """float32 ``(n, p)``: the average ranks (1..n) of each column of ``X``; equal values, so all zeros of a
    gene, share the mean of their ranks.  ``X`` must hold no NaN."""
    X = _matrix(X)
    n, p = X.shape
    out = np.empty((n, p), dtype=np.float32)
    _rank_groups(X, np.arange(n, dtype=np.int64), np.array([0, n], dtype=np.int64),
                 np.ones((1, p), dtype=np.bool_), out)
    return out


def corr_block(V: np.ndarray, n_tf: int) -> np.ndarray:
    """float32 ``(n_tf, p)``: the Pearson correlation of the first ``n_tf`` columns of ``V`` with all its columns.

    A column without variance gives 0 for all its pairs, not NaN.  On midranks this is the Spearman correlation.
    """
    Z = _standardise(np.asarray(V))
    C = Z[:, :int(n_tf)].T @ Z
    return np.clip(C, -1.0, 1.0, out=C)


def s1(X: np.ndarray, n_tf: int) -> np.ndarray:
    """S1 of ``motifs.scores``: float32 ``(n_tf, p)``, |Spearman| with midranks over all cells of ``X``.

    A gene with fewer than 5 nonzero cells gets s = 0 for all its pairs (``motifs.objects``); its pairs are kept
    out of the ranking by ``graph.top_edges(..., excluded=graph.constant_genes(X))``.
    """
    S = np.abs(corr_block(midranks(X), n_tf))
    const = graph.constant_genes(X)
    if const.any():
        S[:, const] = 0.0
        S[const[:int(n_tf)], :] = 0.0
    return S


def _matrix(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("a matrix (cells, genes) is needed")
    if X.dtype == np.bool_ or X.dtype.kind not in "fiu":
        X = X.astype(np.float64)
    return X


def _standardise(V: np.ndarray, dtype=np.float32) -> np.ndarray:
    """The columns of ``V`` centred and scaled to unit sum of squares (a column without variance: all 0)."""
    if V.ndim != 2:
        raise ValueError("a matrix (cells, genes) is needed")
    n, p = V.shape
    mean = V.mean(axis=0, dtype=np.float64).astype(dtype)
    Z = np.empty((n, p), dtype=dtype)
    ss = np.zeros(p, dtype=np.float64)
    for s in range(0, n, _ROWS):
        chunk = np.subtract(V[s:s + _ROWS], mean, out=Z[s:s + _ROWS], dtype=dtype, casting="unsafe")
        ss += np.add.reduce(chunk * chunk, axis=0, dtype=np.float64)
    inv = np.zeros(p, dtype=np.float64)
    np.divide(1.0, np.sqrt(ss), out=inv, where=ss > 0)
    Z *= inv.astype(dtype)
    return Z


def _rank_groups(X: np.ndarray, rows: np.ndarray, starts: np.ndarray, use: np.ndarray, out: np.ndarray) -> None:
    """Midranks of each column of ``X`` within each group of rows, written to ``out``.

    Group ``g`` holds the rows ``rows[starts[g]:starts[g + 1]]`` of ``X``; its ranks (1..group size) go to
    ``out[starts[g]:starts[g + 1]]``.  A column with ``use[g, j]`` False is skipped in group ``g``.  Zeros are not
    sorted: they take the mean rank of their block directly, between the negative and the positive values.
    float32 input takes a kernel that sorts each value packed with its position in one integer; any other type
    takes the argsort kernel (the tests compare both with scipy).
    """
    if X.dtype == np.float32:
        _midranks_groups_f32(X, X.view(np.uint32), rows, starts, use, out)
    else:
        _midranks_groups(X, rows, starts, use, out)


@njit(cache=True)
def _midranks_groups(X, rows, starts, use, out):
    p = X.shape[1]
    n_max = 0
    for g in range(starts.shape[0] - 1):
        n_max = max(n_max, starts[g + 1] - starts[g])
    vals = np.empty(n_max, dtype=X.dtype)
    pos = np.empty(n_max, dtype=np.int64)
    for g in range(starts.shape[0] - 1):
        s = starts[g]
        e = starts[g + 1]
        for j in range(p):
            if not use[g, j]:
                continue
            m = 0
            n_neg = 0
            for t in range(s, e):
                v = X[rows[t], j]
                if v != 0:
                    vals[m] = v
                    pos[m] = t
                    m += 1
                    if v < 0:
                        n_neg += 1
            n_zero = e - s - m
            if n_zero > 0:
                zero_rank = n_neg + 0.5 * (n_zero + 1)
                for t in range(s, e):
                    out[t, j] = zero_rank
            if m == 0:
                continue
            order = np.argsort(vals[:m])
            i = 0
            while i < m:
                v = vals[order[i]]
                k = i + 1
                while k < m and vals[order[k]] == v:
                    k += 1
                rank = 0.5 * (i + 1 + k)                 # mean of the positions i + 1 .. k
                if v > 0:
                    rank += n_zero
                for t in range(i, k):
                    out[pos[order[t]], j] = rank
                i = k


@njit(cache=True)
def _midranks_groups_f32(X, bits, rows, starts, use, out):
    """The float32 kernel: ``bits`` is ``X`` read as uint32.  The bit pattern of a positive float32 increases with
    its value and that of a negative one with its size, so a key (order-preserving 32 bits, row position) sorts
    the nonzero values of a column directly; equal values have equal upper halves."""
    p = X.shape[1]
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
            if not use[g, j]:
                continue
            m = 0
            n_neg = 0
            for t in range(s, e):
                r = rows[t]
                if X[r, j] != 0:
                    b = np.uint64(bits[r, j])
                    if X[r, j] < 0:
                        b = low31 - (b & low31)
                        n_neg += 1
                    else:
                        b = b | top
                    keys[m] = (b << shift) | np.uint64(t)
                    m += 1
            n_zero = e - s - m
            if n_zero > 0:
                zero_rank = n_neg + 0.5 * (n_zero + 1)
                for t in range(s, e):
                    out[t, j] = zero_rank
            if m == 0:
                continue
            ks = keys[:m]
            ks.sort()
            i = 0
            while i < m:
                b = ks[i] >> shift
                k = i + 1
                while k < m and (ks[k] >> shift) == b:
                    k += 1
                rank = 0.5 * (i + 1 + k)                 # mean of the positions i + 1 .. k
                if b >= top:
                    rank += n_zero
                for t in range(i, k):
                    out[np.int64(ks[t] & low32), j] = rank
                i = k


# ----------------------------------------------------------------------------
# Blocks and eligibility
# ----------------------------------------------------------------------------


class Blocks(NamedTuple):
    """The blocks of a dataset with at least 10 cells (:func:`block_layout`)."""
    ids: np.ndarray         # (n_blocks,) the block values, increasing
    n_b: np.ndarray         # (n_blocks,) int64 cells per block
    rows: np.ndarray        # (sum n_b,) int64 rows of the dataset, block after block, increasing within a block
    starts: np.ndarray      # (n_blocks + 1,) int64: block i owns rows[starts[i]:starts[i + 1]]


def block_layout(block: np.ndarray, min_cells: int = MIN_BLOCK_CELLS) -> Blocks:
    """The blocks (values of the int array ``block``; a negative value = no block) with at least ``min_cells``
    cells, in increasing order of their value, and the rows of each."""
    block = np.asarray(block)
    if block.ndim != 1 or block.dtype.kind not in "iu":
        raise ValueError("block must be a 1-d integer array")
    rows = np.flatnonzero(block >= 0)
    rows = rows[np.argsort(block[rows], kind="stable")]
    ids, counts = np.unique(block[rows], return_counts=True)
    keep = counts >= min_cells
    rows = rows[np.repeat(keep, counts)]
    n_b = counts[keep].astype(np.int64)
    starts = np.concatenate(([0], np.cumsum(n_b))).astype(np.int64)
    return Blocks(ids[keep], n_b, rows.astype(np.int64), starts)


def eligible(nonzero: np.ndarray, n_b: np.ndarray) -> np.ndarray:
    """``shared.block_gene_detection`` from the nonzero counts ``(n_blocks, p)`` and the block sizes: at least 5
    nonzero cells and a nonzero fraction of at least 0.05 (compared exactly, as nonzero x 20 >= n_b)."""
    frac = Fraction(repr(float(DETECTION["min_fraction"])))
    nz = np.asarray(nonzero, dtype=np.int64)
    n_b = np.asarray(n_b, dtype=np.int64)
    return (nz >= int(DETECTION["min_nonzero"])) & (nz * frac.denominator >= frac.numerator * n_b[:, None])


def block_eligibility(X: np.ndarray, block: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(ids, n_b, elig)``: the blocks with at least 10 cells, their sizes and ``elig`` bool ``(n_blocks, p)``,
    True where the gene passes ``shared.block_gene_detection`` on the cells of the block."""
    X = _matrix(X)
    lay = _layout_of(X, block)
    return lay.ids, lay.n_b, eligible(_group_nonzero(X, lay.rows, lay.starts), lay.n_b)


def _layout_of(X: np.ndarray, block: np.ndarray) -> Blocks:
    if np.shape(block) != (X.shape[0],):
        raise ValueError("block needs one value per cell of X")
    return block_layout(block)


@njit(cache=True)
def _group_nonzero(X, rows, starts):
    """Nonzero cells per group of rows and column, int64 ``(n_groups, p)``."""
    p = X.shape[1]
    out = np.zeros((starts.shape[0] - 1, p), dtype=np.int64)
    for g in range(starts.shape[0] - 1):
        for t in range(starts[g], starts[g + 1]):
            r = rows[t]
            for j in range(p):
                out[g, j] += X[r, j] != 0
    return out


def block_midranks(X: np.ndarray, layout: Blocks, elig: np.ndarray | None = None) -> np.ndarray:
    """float32 ``(sum n_b, p)`` in layout order: the midranks of each gene within each block (1..n_b).

    With ``elig`` only the eligible (block, gene) entries are ranked; the others are 0.
    """
    X = _matrix(X)
    p = X.shape[1]
    use = np.ones((layout.n_b.size, p), dtype=np.bool_) if elig is None else np.ascontiguousarray(elig, np.bool_)
    if use.shape != (layout.n_b.size, p):
        raise ValueError(f"elig must have shape ({layout.n_b.size}, {p})")
    if layout.rows.size and layout.rows.max() >= X.shape[0]:
        raise ValueError("the layout names rows that X does not have")
    out = np.zeros((layout.rows.size, p), dtype=np.float32)
    _rank_groups(X, layout.rows, layout.starts, use, out)
    return out


# ----------------------------------------------------------------------------
# S2
# ----------------------------------------------------------------------------


class S2(NamedTuple):
    """S2 of a dataset (:func:`s2`)."""
    S: np.ndarray           # (n_tf, p) float64 score |zbar|, 0 without a contributing block or below W_min
    zbar: np.ndarray        # (n_tf, p) float64 weighted mean Fisher z (0 without a contributing block)
    W: np.ndarray           # (n_tf, p) float64 weights W_ab
    W_min: float            # 0.25 x the median of W_ab over C
    n_below: int            # pairs of C with W_ab < W_min
    ids: np.ndarray         # (n_blocks,) the blocks with at least 10 cells
    n_b: np.ndarray         # (n_blocks,) their sizes
    elig: np.ndarray        # (n_blocks, p) bool, shared.block_gene_detection


def s2_weights(n_b: np.ndarray, elig: np.ndarray, n_tf: int) -> tuple[np.ndarray, float, int]:
    """``(W, W_min, n_below)`` of S2 from the one-gene eligibility alone.

    ``W`` float64 ``(n_tf, p)``: W_ab = sum of (n_b - 3) over the blocks in which both genes are eligible (whole
    numbers, exact).  ``W_min`` = 0.25 x the median of W_ab over all pairs of C, pairs with W_ab = 0 included.
    ``n_below`` = the number of pairs of C with W_ab < W_min.
    """
    n_b = np.asarray(n_b, dtype=np.float64)
    e = np.asarray(elig, dtype=np.float64)
    if e.ndim != 2 or e.shape[0] != n_b.size:
        raise ValueError("elig must be (n_blocks, p) with one row per block size")
    W = (e[:, :int(n_tf)] * (n_b - 3.0)[:, None]).T @ e
    w_c = graph.pair_values(W)
    W_min = W_MIN_FRACTION * float(np.median(w_c)) if w_c.size else 0.0
    return W, W_min, int(np.count_nonzero(w_c < W_min))


def s2_from_ranks(R, starts: np.ndarray, elig: np.ndarray, n_tf: int, W: np.ndarray,
                  W_min: float) -> tuple[np.ndarray, np.ndarray]:
    """``(S, zbar)`` of S2 from within-block rank values, a given eligibility and given weights.

    ``R`` is ``(sum n_b, p)`` in layout order (block ``i`` owns the rows ``starts[i]:starts[i + 1]``), or a
    sequence of one ``(n_b, p)`` array per block; any values whose within-block Pearson correlation is the wanted
    r_ab,b serve (within-block midranks).  Only the eligible (block, gene) entries are read.  ``elig``, ``W`` and
    ``W_min`` are those of :func:`block_eligibility` and :func:`s2_weights`: of the same data for an observed
    score, of the observed data for a replicate.  A column without variance in a block gives r = 0 there.
    """
    if isinstance(R, (list, tuple)):
        starts = np.concatenate(([0], np.cumsum([len(r) for r in R])))
        R = np.concatenate(R, axis=0) if len(R) else np.zeros((0, np.shape(elig)[1]), dtype=np.float32)
    R = np.asarray(R)
    starts = np.asarray(starts, dtype=np.int64)
    elig = np.asarray(elig, dtype=np.bool_)
    n_tf = int(n_tf)
    p = elig.shape[1]
    W = np.asarray(W, dtype=np.float64)
    if R.shape != (starts[-1], p) or elig.shape[0] != starts.size - 1 or W.shape != (n_tf, p):
        raise ValueError("R, starts, elig and W do not fit together")
    zsum = np.zeros((n_tf, p), dtype=np.float64)
    for i in range(starts.size - 1):
        genes = np.flatnonzero(elig[i])
        n_t = int(np.searchsorted(genes, n_tf))          # the eligible TFs come first
        if n_t == 0 or genes.size < 2:
            continue
        Z = _standardise(R[starts[i]:starts[i + 1]][:, genes])
        r = Z[:, :n_t].T @ Z
        _add_fisher_z(zsum, r, genes, float(starts[i + 1] - starts[i] - 3), Z_CLIP)
    zbar = np.zeros((n_tf, p), dtype=np.float64)
    np.divide(zsum, W, out=zbar, where=W > 0)
    S = np.abs(zbar)
    S[(W <= 0) | (W < W_min)] = 0.0
    return S, zbar


def s2(X: np.ndarray, block: np.ndarray, n_tf: int) -> S2:
    """S2 of ``motifs.scores`` on the cells ``X`` with the blocks ``block`` (int ``(n,)``, negative = no block).

    A fold or a subsample is scored by passing its rows: eligibility, W and W_min are then those of its own
    blocks.
    """
    X = _matrix(X)
    lay = _layout_of(X, block)
    elig = eligible(_group_nonzero(X, lay.rows, lay.starts), lay.n_b)
    W, W_min, n_below = s2_weights(lay.n_b, elig, n_tf)
    S, zbar = s2_from_ranks(block_midranks(X, lay, elig), lay.starts, elig, n_tf, W, W_min)
    return S2(S, zbar, W, W_min, n_below, lay.ids, lay.n_b, elig)


@njit(cache=True)
def _add_fisher_z(zsum, r, genes, weight, clip):
    """zsum[genes[i], genes[j]] += weight x atanh(r[i, j]) with |r| clipped at ``clip``.

    ``r`` is float32 and its atanh is taken in float32 (the error of r itself is of the same size); a clipped
    entry adds exactly weight x atanh(clip); the sum is float64."""
    z_clip = math.atanh(clip)
    for i in range(r.shape[0]):
        a = genes[i]
        for j in range(r.shape[1]):
            v = r[i, j]
            if v >= clip:
                zsum[a, genes[j]] += weight * z_clip
            elif v <= -clip:
                zsum[a, genes[j]] -= weight * z_clip
            else:
                zsum[a, genes[j]] += weight * math.atanh(v)


# ----------------------------------------------------------------------------
# Ledoit-Wolf partial correlation (simulation only)
# ----------------------------------------------------------------------------


class LW(NamedTuple):
    """The Ledoit-Wolf estimate of a correlation matrix (:func:`lw_correlation`)."""
    corr: np.ndarray        # (q, q) float64: (1 - shrinkage) R + shrinkage x mu x I over the columns kept
    shrinkage: float        # b^2 / d^2 of Ledoit and Wolf (2004)
    mu: float               # tr(R) / q, 1 for a correlation matrix
    keep: np.ndarray        # (p,) bool: the columns in the matrix


def lw_correlation(V: np.ndarray, excluded: np.ndarray | None = None) -> LW:
    """Ledoit-Wolf (2004) shrinkage toward the scaled identity of the correlation matrix of the columns of ``V``.

    The columns are centred and scaled to variance 1 (divisor n), so their sample covariance S = Z'Z/n is the
    correlation matrix R, and the estimator of the 2004 paper is applied to Z: m = tr(S)/q, d^2 = ||S - m I||^2,
    bbar^2 = n^-2 sum_k ||z_k z_k' - S||^2 over the rows z_k, b^2 = min(bbar^2, d^2), with the norm
    ||A||^2 = tr(AA')/q, and the estimate (b^2/d^2) m I + (1 - b^2/d^2) S.  A column without variance, and a
    column of ``excluded``, is left out of the matrix (q columns stay).
    """
    V = np.asarray(V, dtype=np.float64)
    n, p = V.shape
    Z = V - V.mean(axis=0)
    sd = np.sqrt(np.einsum("ij,ij->j", Z, Z) / n)
    keep = (V.max(axis=0) > V.min(axis=0)) if n else np.zeros(p, dtype=np.bool_)
    if excluded is not None:
        keep &= ~np.asarray(excluded, dtype=np.bool_)
    Z = Z[:, keep] / sd[keep]
    q = Z.shape[1]
    if q == 0:
        return LW(np.zeros((0, 0)), 0.0, float("nan"), keep)
    R = Z.T @ Z / n
    mu = float(np.trace(R)) / q
    sum_sq = float(np.einsum("ij,ij->", R, R))                   # tr(S^2)
    d2 = (sum_sq - q * mu * mu) / q
    row = np.einsum("ij,ij->i", Z, Z)                            # z_k'z_k
    bbar2 = (float(row @ row) / n - sum_sq) / (n * q)            # n^-2 sum_k tr((z_k z_k' - S)^2) / q
    b2 = min(bbar2, d2)
    shrinkage = b2 / d2 if d2 > 0 else 0.0
    R *= 1.0 - shrinkage
    R[np.diag_indices(q)] += shrinkage * mu
    return LW(R, float(shrinkage), mu, keep)


def lw_partial(V: np.ndarray, n_tf: int, excluded: np.ndarray | None = None) -> np.ndarray:
    """The Ledoit-Wolf partial-correlation score: float64 ``(n_tf, p)``, |partial correlation| of TF ``a`` and
    gene ``b`` given all other genes, -P_ab / sqrt(P_aa P_bb) with P the inverse of :func:`lw_correlation` of the
    columns of ``V`` (the midranks of the dataset).  A gene left out of the matrix has 0 for all its pairs.
    """
    n_tf = int(n_tf)
    lw = lw_correlation(V, excluded)
    out = np.zeros((n_tf, lw.keep.size), dtype=np.float64)
    genes = np.flatnonzero(lw.keep)
    n_t = int(np.searchsorted(genes, n_tf))
    if n_t == 0:
        return out
    P = linalg.cho_solve(linalg.cho_factor(lw.corr, lower=True, check_finite=False), np.eye(genes.size),
                         check_finite=False)
    d = np.sqrt(np.diag(P))
    out[np.ix_(genes[:n_t], genes)] = np.abs(P[:n_t] / (d[:n_t, None] * d[None, :]))
    return out
