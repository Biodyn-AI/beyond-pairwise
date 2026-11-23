"""Tests of the C3 scores (``sagmb.motifs.scores``; keys ``motifs.scores``, ``shared.block_gene_detection`` and the
score variants of ``sim.motifs_methods``).

* midranks (both kernels) against ``scipy.stats.rankdata``; the correlation block against ``numpy.corrcoef``; S1
  against ``scipy.stats.spearmanr``; the constant-gene rule;
* the block layout and the per-block eligibility against a direct count with exact fractions;
* S2 against a loop over pairs and blocks written here (scipy's Spearman per block, clip, atanh, weights, the W
  floor); W from the eligibility alone; pairs without a contributing block; a replicate scored with the observed
  eligibility and weights;
* the Ledoit-Wolf shrinkage against the formulas of the 2004 paper computed term by term, the partial correlations
  against a matrix inverse, and a chain X -> Y -> Z as the case the score is meant for.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_motifs_scores.py``
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import rankdata, spearmanr

from sagmb.common import PRESPECIFIED, rng
from sagmb.motifs import graph as G
from sagmb.motifs import scores as SC


def zero_inflated(label: str, n: int, p: int, detection=None, dtype=np.float32) -> np.ndarray:
    """Correlated non-negative data with zeros, as log1p of scaled counts."""
    g = rng(label)
    detection = g.uniform(0.15, 0.95, p) if detection is None else np.broadcast_to(detection, (p,))
    latent = g.standard_normal((n, 2)) @ g.normal(0.0, 0.6, (2, p)) + g.standard_normal((n, p))
    counts = g.poisson(np.exp(0.6 * latent) * -np.log1p(-detection))
    lib = g.uniform(0.5, 2.0, n)
    return np.log1p(counts / lib[:, None]).astype(dtype)


# ----------------------------------------------------------------------------
# Midranks, correlation block, S1
# ----------------------------------------------------------------------------


def test_midranks_against_scipy():
    g = rng("test.motifs.scores.midranks")
    cases = {
        "zero_inflated_f32": zero_inflated("test.motifs.scores.midranks.x", 300, 9),
        "signed_ties_f32": g.integers(-3, 4, (200, 6)).astype(np.float32) / 2,
        "continuous_f32": g.standard_normal((150, 5)).astype(np.float32),
        "signed_ties_f64": g.integers(-3, 4, (200, 6)) / 2,
        "continuous_f64": g.standard_normal((150, 5)),
        "counts_int": g.poisson(0.7, (120, 7)),
        "constant": np.full((40, 3), 2.5, dtype=np.float32),
    }
    cases["signed_ties_f32"][::7, 0] = -0.0                              # a negative zero is a zero
    for name, X in cases.items():
        R = SC.midranks(X)
        assert R.dtype == np.float32 and R.shape == X.shape, name
        np.testing.assert_array_equal(R, rankdata(X, method="average", axis=0), err_msg=name)
    X = cases["zero_inflated_f32"]
    for view in (X[:, ::2], np.asfortranarray(X), X[::3]):               # strided and Fortran-ordered input
        np.testing.assert_array_equal(SC.midranks(view), rankdata(view, method="average", axis=0))
    R = SC.midranks(X)
    for j in range(X.shape[1]):                                          # zeros are one tie block at the bottom
        n0 = int((X[:, j] == 0).sum())
        assert n0 > 0 and np.all(R[X[:, j] == 0, j] == (n0 + 1) / 2) and R[X[:, j] > 0, j].min() > n0


def test_corr_block_and_s1():
    n, p, n_tf = 400, 12, 5
    X = zero_inflated("test.motifs.scores.s1", n, p)
    X[:, 7] = 0.0                                                        # no nonzero cell: no variance
    X[:, 9] = 0.0
    X[:3, 9] = [1.0, 2.0, 3.0]                                           # 3 nonzero cells: variance, but constant
    X[:, 2] = 0.0
    X[:4, 2] = 1.0                                                       # a TF with 4 nonzero cells
    V = rng("test.motifs.scores.corr").standard_normal((n, p))
    V[:, 3] = 1.25
    C = SC.corr_block(V, n_tf)
    assert C.dtype == np.float32 and C.shape == (n_tf, p) and np.isfinite(C).all()
    ok = np.arange(p) != 3
    np.testing.assert_allclose(C[np.ix_(ok[:n_tf], ok)], np.corrcoef(V[:, ok], rowvar=False)[:n_tf - 1], atol=2e-6)
    assert np.all(C[3] == 0) and np.all(C[:, 3] == 0)                    # no variance: 0, not NaN
    rho = np.abs(spearmanr(X[:, [j for j in range(p) if j != 7]]).statistic)
    rho = np.insert(np.insert(rho, 7, 0.0, axis=0), 7, 0.0, axis=1)
    got = np.abs(SC.corr_block(SC.midranks(X), n_tf))
    spike = np.isin(np.arange(p), [2, 9])                                # genes with 3 or 4 nonzero cells
    np.testing.assert_allclose(got[np.ix_(~spike[:n_tf], ~spike)], rho[np.ix_(~spike[:n_tf], ~spike)], atol=2e-6)
    np.testing.assert_allclose(got, rho[:n_tf], atol=2e-5)               # float32 sums of a few large terms
    S = SC.s1(X, n_tf)
    const = G.constant_genes(X)
    np.testing.assert_array_equal(np.flatnonzero(const), [2, 7, 9])
    assert rho[0, 9] > 0 and rho[2, 0] > 0                               # defined correlations, set to 0 by the rule
    rho[:, const] = 0.0
    rho[const, :] = 0.0
    assert S.dtype == np.float32 and np.all(S[:, const] == 0) and np.all(S[2] == 0)
    np.testing.assert_allclose(S, rho[:n_tf], atol=2e-6)


# ----------------------------------------------------------------------------
# Blocks and eligibility
# ----------------------------------------------------------------------------


def block_data(label: str, sizes, p: int, det_by_block=None):
    """Zero-inflated data in blocks of the given sizes (rows shuffled), detection per (block, gene) if given."""
    g = rng(label)
    block = g.permutation(np.repeat(np.arange(len(sizes)), sizes))
    X = zero_inflated(label + ".x", len(block), p)
    if det_by_block is not None:
        X = X + 0.2                                                      # all positive, then zeros by block and gene
        X[g.random(X.shape) >= np.asarray(det_by_block)[block]] = 0.0
    return X.astype(np.float32), block


def direct_eligibility(X, block, min_cells=10):
    rule = PRESPECIFIED["shared"]["block_gene_detection"]
    assert rule == {"min_nonzero": 5, "min_fraction": 0.05}
    ids = [b for b in sorted(set(block.tolist())) if b >= 0 and (block == b).sum() >= min_cells]
    elig = np.zeros((len(ids), X.shape[1]), dtype=bool)
    for i, b in enumerate(ids):
        nz = (X[block == b] != 0).sum(axis=0)
        n_b = int((block == b).sum())
        elig[i] = [k >= 5 and Fraction(int(k), n_b) >= Fraction(1, 20) for k in nz]
    return np.array(ids), np.array([(block == b).sum() for b in ids]), elig


def test_block_layout_and_eligibility():
    sizes = [30, 9, 12, 10, 45, 3, 120]
    X, block = block_data("test.motifs.scores.elig", sizes, 8)
    block = block * 3                                                    # block values need not be 0..B-1
    block[np.flatnonzero(block == 12)[:5]] = -1                          # five cells of block 4 have no block
    big = np.flatnonzero(block == 18)                                    # the block of 120 cells
    X[big, 0] = 0.0
    X[big[:5], 0] = 1.0                                                  # 5 of 120 nonzero: below 5%
    X[big, 1] = 0.0
    X[big[:6], 1] = 1.0                                                  # 6 of 120: exactly 5%, passes
    small = np.flatnonzero(block == 9)                                   # the block of 10 cells
    X[small, 2] = 0.0
    X[small[:4], 2] = 1.0                                                # 4 nonzero cells: fails
    X[small, 3] = 0.0
    X[small[:5], 3] = 1.0                                                # 5 nonzero cells: passes
    lay = SC.block_layout(block)
    np.testing.assert_array_equal(lay.ids, [0, 6, 9, 12, 18])            # blocks of 9 and 3 cells are dropped
    np.testing.assert_array_equal(lay.n_b, [30, 12, 10, 40, 120])
    np.testing.assert_array_equal(lay.starts, [0, 30, 42, 52, 92, 212])
    for i, b in enumerate(lay.ids):
        np.testing.assert_array_equal(lay.rows[lay.starts[i]:lay.starts[i + 1]], np.flatnonzero(block == b))
    ids, n_b, elig = SC.block_eligibility(X, block)
    want = direct_eligibility(X, block)
    for got, ref in zip((ids, n_b, elig), want):
        np.testing.assert_array_equal(got, ref)
    assert elig.dtype == bool
    assert (elig[4, 0], elig[4, 1], elig[2, 2], elig[2, 3]) == (False, True, False, True)
    R = SC.block_midranks(X, lay)                                        # midranks recomputed within each block
    for i, b in enumerate(lay.ids):
        np.testing.assert_array_equal(R[lay.starts[i]:lay.starts[i + 1]],
                                      rankdata(X[block == b], method="average", axis=0))
    R_e = SC.block_midranks(X, lay, elig)                                # only eligible entries are ranked
    mask = np.repeat(elig, lay.n_b, axis=0)
    np.testing.assert_array_equal(R_e, np.where(mask, R, 0.0))


# ----------------------------------------------------------------------------
# S2
# ----------------------------------------------------------------------------


def direct_s2(X, block, n_tf):
    """S2 by its definition: a loop over the pairs of C and the blocks, scipy's Spearman within each block."""
    ids, n_b, elig = direct_eligibility(X, block)
    p = X.shape[1]
    zbar = np.zeros((n_tf, p))
    W = np.zeros((n_tf, p))
    for a in range(n_tf):
        for b in range(a + 1, p):
            num = 0.0
            for i, blk in enumerate(ids):
                if elig[i, a] and elig[i, b]:
                    cells = block == blk
                    r = spearmanr(X[cells, a], X[cells, b]).statistic
                    num += (n_b[i] - 3) * math.atanh(min(max(r, -0.999), 0.999))
                    W[a, b] += n_b[i] - 3
            zbar[a, b] = num / W[a, b] if W[a, b] > 0 else 0.0
    pairs = [(a, b) for a in range(n_tf) for b in range(a + 1, p)]
    w_c = np.array([W[a, b] for a, b in pairs])
    W_min = 0.25 * float(np.median(w_c))
    S = np.where((W > 0) & (W >= W_min), np.abs(zbar), 0.0)
    return S, zbar, W, W_min, int((w_c < W_min).sum())


def s2_case():
    """10 genes, 4 TFs, 9 blocks (two below 10 cells).  Gene 8 is detected in block 2 only (18 cells), gene 9 in
    blocks 0 and 1 only and TF 3 in neither of these three blocks: the pairs of TF 3 with genes 8 and 9 have no
    contributing block, and the pairs of the other TFs with gene 8 have the weight 15, below the floor.  Gene 5 is
    a monotone copy of TF 0 (r = 1 in every block)."""
    sizes = [40, 25, 18, 10, 60, 7, 33, 9, 14]
    p, n_tf = 10, 4
    det = np.full((len(sizes), p), 0.7)
    det[:, 8] = 0.0
    det[2, 8] = 0.9
    det[:, 9] = 0.0
    det[:2, 9] = 0.8
    det[:3, 3] = 0.0
    det[3, 6] = 0.3                                                      # a gene that fails in the block of 10 cells
    X, block = block_data("test.motifs.scores.s2", sizes, p, det)
    X[:, 5] = np.expm1(X[:, 0]) * 3.0
    return X, block, n_tf


def test_s2_against_direct_loop():
    X, block, n_tf = s2_case()
    p = X.shape[1]
    S, zbar, W, W_min, n_below = direct_s2(X, block, n_tf)
    res = SC.s2(X, block, n_tf)
    upper = np.triu(np.ones((n_tf, p), dtype=bool), 1)                   # the entries of pairs of C
    np.testing.assert_array_equal(res.W[upper], W[upper])
    assert res.W_min == W_min and res.n_below == n_below and W_min > 0 and n_below > 0
    np.testing.assert_allclose(res.zbar[upper], zbar[upper], atol=2e-6)
    np.testing.assert_allclose(res.S[upper], S[upper], atol=2e-6)
    ids, n_b, elig = direct_eligibility(X, block)
    for got, ref in zip((res.ids, res.n_b, res.elig), (ids, n_b, elig)):
        np.testing.assert_array_equal(got, ref)
    # the engineered pairs
    for b in (8, 9):                                                     # no contributing block
        assert res.W[3, b] == 0 and res.S[3, b] == 0 and res.zbar[3, b] == 0
    assert res.W[1, 8] == 15 < W_min and res.S[1, 8] == 0 and res.zbar[1, 8] != 0   # below the floor: s = 0
    assert n_below >= 5                                                  # pairs with W = 0 are below a positive floor
    assert res.W[0, 5] > W_min and res.S[0, 5] == pytest.approx(math.atanh(0.999), abs=1e-12)   # |r| clipped
    assert (res.S[upper] > 0).sum() > 10
    # the canonical vector of W gives the median and the count
    w_c = G.pair_values(res.W)
    assert res.W_min == 0.25 * np.median(w_c) and res.n_below == (w_c < res.W_min).sum()


def test_s2_weights_depend_on_eligibility_only():
    X, block, n_tf = s2_case()
    res = SC.s2(X, block, n_tf)
    W, W_min, n_below = SC.s2_weights(res.n_b, res.elig, n_tf)           # from the one-gene eligibility alone
    np.testing.assert_array_equal(W, res.W)
    assert (W_min, n_below) == (res.W_min, res.n_below)
    for a in range(n_tf):
        for b in range(X.shape[1]):
            assert W[a, b] == sum(n - 3 for n, e in zip(res.n_b, res.elig) if e[a] and e[b])
    g = rng("test.motifs.scores.s2.other_values")
    X2 = np.where(X != 0, g.uniform(0.5, 3.0, X.shape), 0.0).astype(np.float32)   # same zeros, other values
    res2 = SC.s2(X2, block, n_tf)
    np.testing.assert_array_equal(res2.W, res.W)
    np.testing.assert_array_equal(res2.elig, res.elig)
    assert (res2.W_min, res2.n_below) == (res.W_min, res.n_below)
    assert not np.allclose(res2.S, res.S)
    # all pairs with W = 0 enter the median: with most genes eligible nowhere the floor is 0 and nothing is below
    elig = np.zeros_like(res.elig)
    elig[:, :3] = True
    W0, W_min0, n_below0 = SC.s2_weights(res.n_b, elig, n_tf)
    assert W_min0 == 0 and n_below0 == 0 and W0[0, 1] == (res.n_b - 3).sum()


def test_s2_from_ranks_replicate_and_fold():
    X, block, n_tf = s2_case()
    obs = SC.s2(X, block, n_tf)
    lay = SC.block_layout(block)
    R = SC.block_midranks(X, lay, obs.elig)
    S, zbar = SC.s2_from_ranks(R, lay.starts, obs.elig, n_tf, obs.W, obs.W_min)
    np.testing.assert_array_equal(S, obs.S)
    per_block = [R[lay.starts[i]:lay.starts[i + 1]] for i in range(len(lay.ids))]
    S_list, zbar_list = SC.s2_from_ranks(per_block, None, obs.elig, n_tf, obs.W, obs.W_min)
    np.testing.assert_array_equal(S_list, S)
    np.testing.assert_array_equal(zbar_list, zbar)
    # a replicate: other data on the same cells, scored with the observed eligibility, W and W floor
    Xr = zero_inflated("test.motifs.scores.s2.replicate", X.shape[0], X.shape[1], 0.6)
    Sr, zr = SC.s2_from_ranks(SC.block_midranks(Xr, lay, obs.elig), lay.starts, obs.elig, n_tf, obs.W, obs.W_min)
    upper = np.triu(np.ones(Sr.shape, dtype=bool), 1)
    want = np.zeros_like(Sr)
    for a, b in zip(*np.nonzero(upper)):
        num = 0.0
        for i, blk in enumerate(lay.ids):
            if obs.elig[i, a] and obs.elig[i, b]:
                r = spearmanr(Xr[block == blk, a], Xr[block == blk, b]).statistic
                num += (lay.n_b[i] - 3) * math.atanh(min(max(r, -0.999), 0.999))
        if obs.W[a, b] > 0 and obs.W[a, b] >= obs.W_min:
            want[a, b] = abs(num / obs.W[a, b])
    np.testing.assert_allclose(Sr[upper], want[upper], atol=2e-6)
    # a fold (the cells of block 4 left out): its own blocks, weights and floor
    rows = np.flatnonzero(block != 4)
    fold = SC.s2(X[rows], block[rows], n_tf)
    keep = lay.ids != 4
    W_f, W_min_f, n_below_f = SC.s2_weights(lay.n_b[keep], obs.elig[keep], n_tf)
    np.testing.assert_array_equal(fold.ids, lay.ids[keep])
    np.testing.assert_array_equal(fold.W, W_f)
    assert (fold.W_min, fold.n_below) == (W_min_f, n_below_f) and fold.W_min < obs.W_min
    S_f = direct_s2(X[rows], block[rows], n_tf)[0]
    np.testing.assert_allclose(fold.S[upper], S_f[upper], atol=2e-6)


# ----------------------------------------------------------------------------
# Ledoit-Wolf partial correlation
# ----------------------------------------------------------------------------


def ledoit_wolf_2004(Z: np.ndarray):
    """The estimator of the 2004 paper term by term on the rows z_k of Z (norm ||A||^2 = tr(AA')/p)."""
    n, p = Z.shape
    S = Z.T @ Z / n
    m = np.trace(S) / p
    d2 = ((S - m * np.eye(p)) ** 2).sum() / p
    bbar2 = sum(((np.outer(z, z) - S) ** 2).sum() / p for z in Z) / n ** 2
    b2 = min(bbar2, d2)
    return b2 / d2 * m * np.eye(p) + (1 - b2 / d2) * S, b2 / d2, bbar2, d2


@pytest.mark.parametrize("n,p", [(60, 8), (25, 12), (300, 6), (8, 10)])
def test_ledoit_wolf_against_the_closed_form(n, p):
    g = rng(f"test.motifs.scores.lw.{n}.{p}")
    V = SC.midranks(zero_inflated(f"test.motifs.scores.lw.x.{n}.{p}", n, p, 0.8)).astype(np.float64)
    V += g.standard_normal((n, 1)) * V.std(axis=0)                       # a common factor: real correlation
    Z = (V - V.mean(axis=0)) / V.std(axis=0)
    want, shrinkage, bbar2, d2 = ledoit_wolf_2004(Z)
    lw = SC.lw_correlation(V)
    assert lw.keep.all() and lw.mu == pytest.approx(1.0, abs=1e-12)
    assert lw.shrinkage == pytest.approx(shrinkage, rel=1e-10) and 0 < lw.shrinkage <= 1
    np.testing.assert_allclose(lw.corr, want, atol=1e-12)
    n_tf = 3
    P = np.linalg.inv(want)
    partial = -P / np.sqrt(np.outer(np.diag(P), np.diag(P)))
    got = SC.lw_partial(V, n_tf)
    assert got.shape == (n_tf, p)
    off = ~np.eye(p, dtype=bool)[:n_tf]
    np.testing.assert_allclose(got[off], np.abs(partial[:n_tf])[off], atol=1e-10)


def test_ledoit_wolf_full_shrinkage_and_left_out_columns():
    g = rng("test.motifs.scores.lw.edge")
    V = g.standard_normal((500, 3))                                      # independent columns: bbar^2 is about
    Z = (V - V.mean(axis=0)) / V.std(axis=0)                             # (p + 1)/n and d^2 about (p - 1)/n
    _, shrinkage, bbar2, d2 = ledoit_wolf_2004(Z)
    assert bbar2 > d2 and shrinkage == 1.0                               # b^2 = min(bbar^2, d^2): intensity 1
    lw = SC.lw_correlation(V)
    assert lw.shrinkage == 1.0
    np.testing.assert_allclose(lw.corr, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(SC.lw_partial(V, 2)[~np.eye(3, dtype=bool)[:2]], 0.0, atol=1e-12)
    V = g.standard_normal((80, 7))
    V[:, 2] = 0.1                                                        # a column without variance
    excluded = np.zeros(7, dtype=bool)
    excluded[5] = True
    got = SC.lw_partial(V, 4, excluded)
    assert np.all(got[:, [2, 5]] == 0) and np.all(got[2] == 0)
    rest = [0, 1, 3, 4, 6]
    np.testing.assert_allclose(got[np.ix_([0, 1, 3], rest)], SC.lw_partial(V[:, rest], 3), atol=1e-12)
    assert not SC.lw_correlation(V).keep[2] and SC.lw_correlation(V).corr.shape == (6, 6)


def test_partial_correlation_removes_the_indirect_pair():
    g = rng("test.motifs.scores.lw.chain")                               # chain X -> Y -> Z plus an unrelated gene
    n = 4000
    x = g.standard_normal(n)
    y = 0.8 * x + 0.6 * g.standard_normal(n)
    z = 0.8 * y + 0.6 * g.standard_normal(n)
    V = SC.midranks(np.stack((x, z, y, g.standard_normal(n)), axis=1))
    marginal = np.abs(SC.corr_block(V, 1))[0]
    partial = SC.lw_partial(V, 1)[0]
    assert marginal[1] > 0.5 and partial[1] < 0.05                       # X - Z: correlated, not adjacent given Y
    assert partial[2] > 0.5 and partial[3] < 0.05
