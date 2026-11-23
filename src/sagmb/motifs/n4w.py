"""N4^W_k, the within-block form of the copula k-factor null for the score S2: the within-block fit, the fold fit by
subtraction of a donor's blocks, and block-wise replicates scored by S2.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``motifs.n4`` (9): within each block of ``motifs.scores`` (at least 10 cells) midranks, normal scores
  Phi^-1(r / (n_b + 1)) and zero fractions pi_jb; each gene's normal scores are centred within the block and set to
  0 in the blocks where the gene fails ``shared.block_gene_detection`` (:func:`block_scores`); R_W is the
  correlation of these padded columns pooled over the blocks, from the sums of cross-products and of squares over
  the blocks (:func:`cross_products`, :func:`pooled_corr`); the bridge takes pi_j = the n_b-weighted mean of pi_jb
  over the gene's eligible blocks (:func:`pooled_pi`); factoring as in (4) (:func:`fit`).  A fold fit subtracts
  the cross-products of the left-out donor's blocks from the full-data sums, which is exact because within-block
  ranks do not change when another block leaves (:func:`drop`); it starts from the full-data Psi and its loadings
  are rotated onto the full-data loadings (``motifs.jackknife``).
* ``motifs.n4`` (9), replicates (:func:`replicate`): drawn block by block from (Lambda, Psi) with the draws of (5),
  row i of the draw of a label belonging to cell i of the dataset, so that replicate b of S1 and of S2 share their
  random numbers; the column scaling of (5); zero thresholds q_jb = Phi^-1(pi_jb); exact within-block midranks
  (no PIT); S2 recomputed with the observed per-block gene eligibility and W floor (``motifs.scores``); then the
  constant-gene rule of ``motifs.objects``, the budgets and the statistics as for S1 (``n4.score_stats``).

What the keys leave open, fixed here:

* The sums of cross-products are float64 (the padded scores are stored in float32), so that a fold's sums equal
  those of a direct fit on the fold's blocks to about 1e-12; R_W is float32, symmetrised, with a unit diagonal.
* The model keeps the padded scores (cells x genes, float32) and the pooled sums (genes x genes), not one matrix of
  cross-products per block; a donor's cross-products are recomputed from its rows when it is dropped.
* A gene that is eligible in no block has no padded score: zero correlations with a unit diagonal (counted as a
  gene without variance), and for the bridge the n_b-weighted mean of pi_jb over all blocks, which no entry of the
  latent correlation reads.
* A block where a gene has pi_jb = 0 has no zero cell in a replicate (q_jb = -inf).  pi_jb = 1 gives q_jb = +inf:
  every cell of the block is a zero, and the gene is not eligible there.  The zero threshold of a gene that is not
  eligible in a block is q_jb = Phi^-1(pi_jb) like any other; it serves the count of the gene's cells above the
  zero block (the constant-gene rule), and its ranks are not computed because S2 reads eligible entries only.
* The constant-gene rule of a replicate counts a gene's cells above the zero block over the replicate's cells, the
  cells of the blocks.
* ``sim.motifs_truth`` draws datasets of the target's size from the fit to a large dataset; the key does not say
  how their blocks are formed.  :func:`replicate_design` takes the block of every drawn cell, uses the blocks with
  at least 10 cells, gives each the zero thresholds of the block of the fit with the same value, and computes
  eligibility and the W floor on the drawn dataset itself.
"""
from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np
from scipy.special import ndtri

from sagmb.motifs import copula, graph, n4, scores


class ModelW(NamedTuple):
    """A fitted N4^W_k model.  The first seven fields are those of ``n4.Model`` (``n`` = the cells in blocks,
    ``pi`` the pooled zero fractions of the bridge).  The cells of the blocks are in layout order: block i owns
    the positions ``starts[i]:starts[i + 1]``, and position t is row ``rows[t]`` of the dataset and of a draw."""
    rho: np.ndarray
    pi: np.ndarray
    lam: np.ndarray
    psi: np.ndarray
    k: int
    n: int
    info: dict
    ids: np.ndarray                # (n_blocks,) the block values, increasing
    n_b: np.ndarray                # (n_blocks,) int64 cells per block
    rows: np.ndarray               # (n,) int64 rows of the dataset, block after block
    starts: np.ndarray             # (n_blocks + 1,) int64
    nonzero: np.ndarray            # (n_blocks, p) int64 nonzero cells of each gene in each block
    elig: np.ndarray               # (n_blocks, p) bool, shared.block_gene_detection
    W: np.ndarray | None           # (n, p) float32 padded normal scores in layout order (None: sums not kept)
    C: np.ndarray | None           # (p, p) float64 sums of cross-products over the blocks (None: not kept)

    @property
    def pi_b(self) -> np.ndarray:
        """float64 ``(n_blocks, p)``: the zero fraction pi_jb of each gene in each block."""
        return 1.0 - self.nonzero / self.n_b[:, None].astype(np.float64)


# ----------------------------------------------------------------------------
# The pieces of the fit
# ----------------------------------------------------------------------------


def block_nonzero(X: np.ndarray, layout: scores.Blocks) -> np.ndarray:
    """int64 ``(n_blocks, p)``: the nonzero cells of each gene in each block of ``layout``."""
    out = np.empty((layout.n_b.size, X.shape[1]), dtype=np.int64)
    for i in range(layout.n_b.size):
        out[i] = np.count_nonzero(X[layout.rows[layout.starts[i]:layout.starts[i + 1]]], axis=0)
    return out


def block_scores(X: np.ndarray, layout: scores.Blocks, elig: np.ndarray) -> np.ndarray:
    """The padded normal scores, float32 ``(sum n_b, p)`` in layout order: within each block the midranks of a
    gene (zeros one tie block), w = Phi^-1(r / (n_b + 1)), centred by the gene's mean over the block; 0 in the
    blocks where the gene is not eligible."""
    W = scores.block_midranks(X, layout, elig)                 # 0 where not eligible
    for i in range(layout.n_b.size):
        s, e = int(layout.starts[i]), int(layout.starts[i + 1])
        n_b = e - s
        table = np.zeros(2 * n_b + 2)                           # twice a midrank is an integer in 2 .. 2 n_b
        table[1:-1] = ndtri(np.arange(1, 2 * n_b + 1) / (2.0 * (n_b + 1)))
        w = table[np.rint(2.0 * W[s:e]).astype(np.intp)]
        w -= w.mean(axis=0)
        w[:, ~elig[i]] = 0.0
        W[s:e] = w
    return W


def cross_products(W: np.ndarray) -> np.ndarray:
    """float64 ``(p, p)``: the sum over the rows of ``W`` of the cross-products of its columns.  The padded scores
    are centred within each block, so over the rows of some blocks this is the sum of their within-block
    cross-products, and its diagonal the sums of squares."""
    W = np.asarray(W, dtype=np.float64)
    return W.T @ W


def pooled_corr(C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(R_W, constant)`` from the pooled sums of cross-products: R_W = C_ij / sqrt(C_ii C_jj), float32,
    symmetrised, unit diagonal; a gene without a sum of squares (``constant``) has zero correlations."""
    d = np.diag(C).astype(np.float64)
    constant = ~(d > 0)
    inv = np.zeros(d.size)
    np.divide(1.0, np.sqrt(d), out=inv, where=~constant)
    R = (C * inv[:, None] * inv[None, :]).astype(np.float32)
    R = 0.5 * (R + R.T)
    np.clip(R, -1.0, 1.0, out=R)
    np.fill_diagonal(R, 1.0)
    return R, constant


def pooled_pi(nonzero: np.ndarray, n_b: np.ndarray, elig: np.ndarray) -> np.ndarray:
    """pi_j of the bridge: the n_b-weighted mean of pi_jb over the gene's eligible blocks, that is its zero cells
    over its cells in those blocks; for a gene without an eligible block, the same over all blocks."""
    n_b = np.asarray(n_b, dtype=np.int64)[:, None]
    zeros = n_b - np.asarray(nonzero, dtype=np.int64)
    cells = (elig * n_b).sum(axis=0)
    never = cells == 0
    num = np.where(never, zeros.sum(axis=0), (elig * zeros).sum(axis=0))
    return num / np.where(never, n_b.sum(), cells).astype(np.float64)


def _solve(ids, n_b, rows, starts, nonzero, elig, W, C_sum, C_keep, k, psi0, rotate_to) -> ModelW:
    """Bridge, factoring and the record of the fit from the pooled sums ``C_sum``."""
    RW, constant = pooled_corr(C_sum)
    pi = pooled_pi(nonzero, n_b, elig)
    lat = copula.latent_from_corr(RW, pi, int(n_b.sum()), int(np.count_nonzero(constant)))
    fac = copula.factor(lat.rho, k, psi0)
    lam = fac.lam if rotate_to is None else copula.procrustes(fac.lam, rotate_to)
    info = n4.fit_info(lat, fac, lam)
    info.update(n_blocks=int(n_b.size), n_ineligible=int(np.count_nonzero(~elig.any(axis=0))))
    return ModelW(lat.rho, pi, lam, fac.psi, int(fac.k), int(lat.n), info, ids, n_b, rows, starts, nonzero, elig, W,
                  C_keep)


# ----------------------------------------------------------------------------
# Fit and fold fit
# ----------------------------------------------------------------------------


def fit(X: np.ndarray, block: np.ndarray, k: int, psi0: np.ndarray | None = None,
        rotate_to: np.ndarray | None = None) -> ModelW:
    """The N4^W_k fit of the cells ``X`` with the blocks ``block`` (int ``(n,)``, a negative value = no block;
    blocks with fewer than 10 cells are not used): ``motifs.n4`` (9).  ``psi0`` and ``rotate_to`` as in
    ``n4.fit``.  The model keeps the padded scores and the pooled sums, from which :func:`drop` makes the folds."""
    X = np.asarray(X)
    if X.ndim != 2 or np.shape(block) != (X.shape[0],):
        raise ValueError("X must be (cells, genes) and block one value per cell")
    lay = scores.block_layout(block)
    if lay.n_b.size == 0:
        raise ValueError("no block with at least 10 cells")
    nonzero = block_nonzero(X, lay)
    elig = scores.eligible(nonzero, lay.n_b)
    W = block_scores(X, lay, elig)
    C = cross_products(W)
    return _solve(lay.ids, lay.n_b, lay.rows, lay.starts, nonzero, elig, W, C, C, k, psi0, rotate_to)


def drop(model_w: ModelW, donor_blocks: Sequence[int], k: int, psi0: np.ndarray | None = None,
         rotate_to: np.ndarray | None = None, keep_sums: bool = False) -> ModelW:
    """The fold fit without the blocks ``donor_blocks`` (block values; those that the model does not hold, a
    donor's blocks of fewer than 10 cells, are ignored).

    The pooled sums are the full-data sums minus the cross-products of the left-out blocks, pi_j is recomputed
    over the remaining blocks, then bridge and factoring.  A gene that is eligible in none of the remaining blocks
    gets sums of exactly 0 (its padded scores there are all 0), so that it is a gene without variance as in a
    direct fit on the fold's cells.  With ``k`` the k of ``model_w``, ``psi0=None`` starts from the Psi of
    ``model_w`` and ``rotate_to=None`` rotates onto its loadings (the fold fit of ``motifs.jackknife``); at another
    k, None is the start of the key and no rotation.  The rows of the fold model are still rows of the full
    dataset, so :func:`replicate` reads the fold's rows of a full draw.  The fold model keeps neither padded scores
    nor sums unless ``keep_sums`` (it then can be dropped from again).
    """
    if model_w.W is None or model_w.C is None:
        raise ValueError("this model keeps no sums: drop blocks from the full-data model")
    out = np.isin(model_w.ids, np.asarray(donor_blocks))
    if out.all():
        raise ValueError("no block is left")
    cells_out = np.repeat(out, model_w.n_b)
    keep = ~out
    C = model_w.C
    if out.any():
        C = C - cross_products(model_w.W[cells_out])
        # a gene whose eligible blocks all left has no padded score in the fold: its sums are 0, not the rounding
        # noise of the subtraction (decided from the eligibility of the remaining blocks, not from the sums)
        gone = ~model_w.elig[keep].any(axis=0)
        C[gone, :] = 0.0
        C[:, gone] = 0.0
    if int(k) == int(model_w.k):
        psi0 = model_w.psi if psi0 is None else psi0
        rotate_to = model_w.lam if rotate_to is None else rotate_to
    n_b = model_w.n_b[keep]
    starts = np.concatenate(([0], np.cumsum(n_b))).astype(np.int64)
    W = np.ascontiguousarray(model_w.W[~cells_out]) if keep_sums else None
    return _solve(model_w.ids[keep], n_b, model_w.rows[~cells_out], starts, model_w.nonzero[keep],
                  model_w.elig[keep], W, C, C if keep_sums else None, k, psi0, rotate_to)


# ----------------------------------------------------------------------------
# Replicates
# ----------------------------------------------------------------------------


def latent_blocks(model_w: ModelW, F: np.ndarray, E: np.ndarray, rows=None) -> tuple[np.ndarray, int]:
    """``(Z, n_scaled)``: the latent values of the cells of the blocks, in layout order, from the draw ``(F, E)``
    of step (5) with the column scaling of (5) (``n4.latent_values``).  The cell at position t reads row
    ``model_w.rows[t]`` of the draw; ``rows`` is needed only for a model fitted on a subset of the dataset's cells
    and gives the dataset rows of that subset (a fold made by :func:`drop` needs none)."""
    idx = model_w.rows if rows is None else n4.row_index(rows, len(E))[model_w.rows]
    return n4.latent_values(model_w, F, E, idx)


def _block_s2(Z: np.ndarray, q: np.ndarray, starts: np.ndarray, n_tf: int, elig: np.ndarray, W: np.ndarray,
              W_min: float) -> tuple[np.ndarray, np.ndarray]:
    """S2 and the constant genes of latent values in layout order: zero block z <= q[b, j], exact midranks within
    each block, S2 with the eligibility ``elig``, the weights ``W`` and the floor ``W_min``; a gene with fewer
    than 5 cells above the zero block over all blocks is constant and has s = 0."""
    V, above = n4.rank_blocks(Z, q, starts, elig)
    excluded = above.sum(axis=0) < graph.MIN_NONZERO
    S, _ = scores.s2_from_ranks(V, starts, elig, n_tf, W, W_min)
    if excluded.any():
        S[:, excluded] = 0.0
        S[excluded[:int(n_tf)], :] = 0.0
    return S, excluded


def replicate_scores(model_w: ModelW, F: np.ndarray, E: np.ndarray, n_tf: int, obs: scores.S2, rows=None,
                     ) -> tuple[np.ndarray, np.ndarray]:
    """``(S, excluded)`` of one N4^W replicate: S2 of the replicate, float64 ``(n_tf, p)``, and its constant
    genes (fewer than 5 cells above the zero block over the cells of the blocks; their pairs have s = 0).

    Latent values block by block (:func:`latent_blocks`), zero block z <= q_jb = Phi^-1(pi_jb), exact midranks
    within each block, then S2 with the eligibility, the weights and the W floor of ``obs``, the ``scores.s2``
    result of the observed data (of the fold's data for a fold model).  ``obs`` must belong to the cells of the
    model: the same blocks, block sizes and eligibility table, else an error."""
    if not np.array_equal(obs.ids, model_w.ids) or not np.array_equal(obs.n_b, model_w.n_b):
        raise ValueError("obs and the model do not have the same blocks")
    if not np.array_equal(obs.elig, model_w.elig):
        raise ValueError("obs and the model do not have the same eligibility table")
    Z, _ = latent_blocks(model_w, F, E, rows)
    return _block_s2(Z, n4.thresholds(model_w.pi_b), model_w.starts, n_tf, obs.elig, obs.W, obs.W_min)


def replicate(model_w: ModelW, F: np.ndarray, E: np.ndarray, n_tf: int, keys: np.ndarray, Ks: Sequence[int],
              obs: scores.S2, rows=None, inner: dict | None = None, factor: float = 100) -> n4.Rep:
    """One N4^W replicate from the draw ``(F, E)`` of its label (the draw of the S1 replicate with the same
    index): :func:`replicate_scores`, then the graphs at the budgets ``Ks`` with the tie keys ``keys``, Tri and M,
    and the inner N3b graphs of ``inner`` (a dict ``K -> list of labels``) as in ``n4.rep_stats``."""
    S, excluded = replicate_scores(model_w, F, E, n_tf, obs, rows)
    return n4.score_stats(S, excluded, n_tf, keys, Ks, inner, factor)


def design_scores(model_w: ModelW, F: np.ndarray, E: np.ndarray, block: np.ndarray, n_tf: int,
                  ) -> tuple[np.ndarray, np.ndarray]:
    """``(S, excluded)`` of a dataset drawn from the fit with a block design of its own (``sim.motifs_truth``: the
    datasets of the target's size drawn from the fit to a large dataset).

    ``block`` gives the block of each row of the draw ``(F, E)`` (a negative value = no block).  Its blocks with
    at least 10 cells are used; each takes the zero thresholds of the block of the model with the same value;
    eligibility, the weights and the W floor are computed on the drawn dataset itself, a cell above the zero block
    counting as a nonzero cell."""
    lay = scores.block_layout(block)
    pos = np.searchsorted(model_w.ids, lay.ids)
    if np.shape(block) != (len(E),) or np.any(pos >= model_w.ids.size) or np.any(model_w.ids[pos] != lay.ids):
        raise ValueError("block needs one value per row of the draw, and each block used a block of the model")
    q = n4.thresholds(model_w.pi_b[pos])
    Z, _ = n4.latent_values(model_w, F, E, lay.rows)
    above = np.array([np.count_nonzero(Z[lay.starts[i]:lay.starts[i + 1]] > q[i], axis=0)
                      for i in range(lay.n_b.size)], dtype=np.int64).reshape(lay.n_b.size, Z.shape[1])
    elig = scores.eligible(above, lay.n_b)
    W, W_min, _ = scores.s2_weights(lay.n_b, elig, n_tf)
    return _block_s2(Z, q, lay.starts, n_tf, elig, W, W_min)


def replicate_design(model_w: ModelW, F: np.ndarray, E: np.ndarray, block: np.ndarray, n_tf: int, keys: np.ndarray,
                     Ks: Sequence[int], inner: dict | None = None, factor: float = 100) -> n4.Rep:
    """:func:`design_scores`, then the statistics of :func:`replicate`: a dataset of the block design ``block``
    drawn from the fit, scored with its own eligibility and W floor."""
    S, excluded = design_scores(model_w, F, E, block, n_tf)
    return n4.score_stats(S, excluded, n_tf, keys, Ks, inner, factor)
