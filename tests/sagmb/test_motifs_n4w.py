"""Tests of the within-block form of the copula k-factor null (``sagmb.motifs.n4w``; keys ``motifs.n4`` (9),
``motifs.scores`` (S2), ``motifs.jackknife`` for the fold fit).

* the padded normal scores, the pooled sums, R_W and the pooled zero fractions against a direct computation with
  ``scipy.stats.rankdata`` and loops; a gene that is eligible in no block; cells outside the blocks;
* a fold made by subtraction against a direct fit on the data without the donor's blocks, also for genes whose
  eligible blocks all leave with the donor (exact zeros, no warning);
* replicates: the draws of the S1 replicate with the same index, block thresholds, exact within-block midranks,
  S2 with the observed eligibility and W floor against a loop over pairs and blocks, the constant-gene rule, and
  the statistics against a slow path through ``graph`` and ``swaps``.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_motifs_n4w.py``
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy.special import ndtri
from scipy.stats import rankdata

from sagmb.common import rng
from sagmb.motifs import copula, graph, n4, n4w, scores, swaps
from sagmb.motifs.streams import Streams

N_TF, P, K_FACTORS, N_STATES = 6, 24, 2, 3
NEVER, ALWAYS, RARE = 20, 21, 22            # genes: eligible in no block, never zero, 5 nonzero cells in one block


def dataset():
    """600 cells of 5 donors x 3 states (block = donor x 3 + state): 14 blocks of 22 to 70 cells, one block of 6
    cells and 8 cells without a block; 24 genes from a zero-inflated two-factor model, three of them by design."""
    g = rng("test.n4w.data")
    sizes = np.array([70, 40, 30, 60, 50, 22, 45, 35, 25, 55, 44, 30, 48, 32, 6])
    block = np.concatenate([np.repeat(np.arange(15), sizes), np.full(8, -1)])
    g.shuffle(block)
    n = block.size
    lam = np.zeros((P, K_FACTORS))
    lam[:12, 0] = g.uniform(0.5, 0.8, 12)
    lam[8:20, 1] = g.uniform(-0.7, 0.7, 12)
    lam[8:12] *= 0.7
    Z = g.standard_normal((n, K_FACTORS)) @ lam.T + g.standard_normal((n, P)) * np.sqrt(1 - (lam ** 2).sum(1))
    Z += 0.5 * (block % N_STATES)[:, None] * g.uniform(-1, 1, P)       # state shifts: pooled ranks would mislead
    pi = g.uniform(0.1, 0.75, P)
    X = np.where(Z > ndtri(pi), np.exp(0.5 * Z), 0.0)
    X[:, NEVER] = 0.0
    for b in range(15):                                                 # 2 nonzero cells per block: never eligible
        X[np.flatnonzero(block == b)[:2], NEVER] = 1.0 + g.random(2)
    X[:, ALWAYS] = np.exp(0.3 * Z[:, ALWAYS])
    X[:, RARE] = 0.0
    X[np.flatnonzero(block == 1)[:5], RARE] = 1.0 + g.random(5)        # block 1 has 40 cells: 5 cells, 12.5%
    return X.astype(np.float32), block, block // N_STATES


@pytest.fixture(scope="module")
def data():
    X, block, donor = dataset()
    return X, block, donor, n4w.fit(X, block, K_FACTORS)


def direct_padded(X, block):
    """Padded scores, eligibility and zero counts block by block, with scipy ranks and plain loops."""
    ids = [b for b in np.unique(block) if b >= 0 and (block == b).sum() >= 10]
    parts, elig, zeros = [], [], []
    for b in ids:
        Xb = X[block == b].astype(float)
        n_b = len(Xb)
        nonzero = (Xb != 0).sum(axis=0)
        ok = (nonzero >= 5) & (nonzero / n_b >= 0.05)
        w = ndtri(rankdata(Xb, axis=0, method="average") / (n_b + 1))
        w -= w.mean(axis=0)
        w[:, ~ok] = 0.0
        parts.append(w), elig.append(ok), zeros.append(n_b - nonzero)
    return np.array(ids), parts, np.array(elig), np.array(zeros)


# ----------------------------------------------------------------------------
# The fit
# ----------------------------------------------------------------------------


def test_fit_pools_within_block_scores(data):
    X, block, donor, model = data
    ids, parts, elig, zeros = direct_padded(X, block)
    n_b = np.array([len(w) for w in parts])
    padded = np.concatenate(parts)
    np.testing.assert_array_equal(model.ids, ids)
    np.testing.assert_array_equal(model.n_b, n_b)
    np.testing.assert_array_equal(model.elig, elig)
    np.testing.assert_array_equal(model.nonzero, n_b[:, None] - zeros)
    np.testing.assert_array_equal(block[model.rows], np.repeat(ids, n_b))       # layout order, block after block
    assert model.n == 586 and 14 not in ids and model.W.dtype == np.float32 and model.C.dtype == np.float64
    np.testing.assert_allclose(model.W, padded, atol=2e-6)
    C = padded.T @ padded                                               # sums of cross-products and of squares
    np.testing.assert_allclose(model.C, C, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(model.C, sum(w.T @ w for w in parts), rtol=1e-5, atol=1e-4)
    RW, constant = n4w.pooled_corr(model.C)
    live = np.flatnonzero(~constant)
    np.testing.assert_array_equal(np.flatnonzero(constant), [NEVER])
    np.testing.assert_allclose(RW[np.ix_(live, live)], np.corrcoef(padded[:, live].T), atol=2e-6)
    assert (RW[NEVER, live] == 0).all() and RW[NEVER, NEVER] == 1 and RW.dtype == np.float32
    np.testing.assert_array_equal(RW, RW.T)
    pi = np.array([zeros[elig[:, j], j].sum() / n_b[elig[:, j]].sum() if elig[:, j].any()
                   else zeros[:, j].sum() / n_b.sum() for j in range(P)])
    np.testing.assert_allclose(model.pi, pi, atol=1e-14)
    np.testing.assert_allclose(model.pi_b, zeros / n_b[:, None], atol=1e-14)
    assert model.pi[ALWAYS] == 0.0 and model.pi[RARE] == 35 / 40 and model.pi[NEVER] == 1 - 28 / 586
    lat = copula.latent_from_corr(RW, pi, 586, 1)                       # bridge and factoring as in (4)
    fac = copula.factor(lat.rho, K_FACTORS)
    np.testing.assert_array_equal(model.rho, lat.rho)
    np.testing.assert_allclose(model.lam, fac.lam, atol=1e-10)
    np.testing.assert_allclose(model.psi, fac.psi, atol=1e-10)
    assert model.info["n_constant"] == 1 and model.info["n_ineligible"] == 1 and model.info["n_blocks"] == 14
    assert model.info["iterations"] == fac.iterations and model.k == K_FACTORS
    assert abs(model.rho[0, 1]) > 0.2 and (model.rho[NEVER, live] == 0).all()
    with pytest.raises(ValueError):
        n4w.fit(X, np.full(len(X), -1), K_FACTORS)
    with pytest.raises(ValueError):
        n4w.fit(X, block[:-1], K_FACTORS)


def test_an_ineligible_gene_has_zero_scores_in_that_block(data):
    X, block, donor, model = data
    assert (~model.elig).sum() > 14 and model.elig[:, ALWAYS].all() and not model.elig[:, NEVER].any()
    np.testing.assert_array_equal(np.flatnonzero(model.elig[:, RARE]), [1])
    for b in range(model.n_b.size):
        Wb = model.W[model.starts[b]:model.starts[b + 1]]
        assert (Wb[:, ~model.elig[b]] == 0).all()
        np.testing.assert_allclose(Wb.mean(axis=0), 0.0, atol=1e-6)     # centred within the block
        assert (Wb[:, model.elig[b]].std(axis=0) > 0.1).all()
    assert (model.W[:, NEVER] == 0).all()


def test_drop_equals_a_direct_fit_without_the_donor(data):
    X, block, donor, model = data
    d = 1
    keep = donor != d
    fold = n4w.drop(model, np.unique(block[~keep]), K_FACTORS, keep_sums=True)
    direct = n4w.fit(X[keep], block[keep], K_FACTORS, psi0=model.psi, rotate_to=model.lam)
    np.testing.assert_allclose(fold.C, direct.C, rtol=1e-10, atol=1e-10)        # the same sums
    np.testing.assert_allclose(fold.pi, direct.pi, atol=1e-14)                  # the same pi
    np.testing.assert_array_equal(fold.W, direct.W)
    for name in ("ids", "n_b", "starts", "nonzero", "elig"):
        np.testing.assert_array_equal(getattr(fold, name), getattr(direct, name))
    np.testing.assert_array_equal(fold.rows, np.flatnonzero(keep)[direct.rows])  # rows of the full dataset
    np.testing.assert_allclose(fold.rho, direct.rho, atol=1e-5)
    np.testing.assert_allclose(fold.lam, direct.lam, atol=1e-4)
    np.testing.assert_allclose(fold.psi, direct.psi, atol=1e-4)
    assert fold.n == direct.n == 586 - (model.n_b[np.isin(model.ids, [3, 4, 5])]).sum()
    assert fold.info["iterations"] == direct.info["iterations"] and fold.info["n_blocks"] == 11
    cold = n4w.fit(X[keep], block[keep], K_FACTORS)                     # the fold starts from the full-data Psi
    np.testing.assert_allclose(fold.psi, cold.psi, atol=1e-3)
    np.testing.assert_allclose(fold.lam, copula.procrustes(cold.lam, model.lam), atol=1e-3)
    assert not np.allclose(fold.C, model.C) and np.abs(fold.lam - model.lam).max() < 0.2
    light = n4w.drop(model, np.unique(block[~keep]), K_FACTORS)
    np.testing.assert_array_equal(light.lam, fold.lam)
    assert light.W is None and light.C is None
    with pytest.raises(ValueError):
        n4w.drop(light, [0], K_FACTORS)
    two = n4w.drop(fold, [0, 1, 2], K_FACTORS, psi0=model.psi, rotate_to=model.lam)      # donor 0 after donor 1
    both = n4w.drop(model, [0, 1, 2, 3, 4, 5], K_FACTORS)
    np.testing.assert_allclose(two.lam, both.lam, atol=1e-6)
    same = n4w.drop(model, [14, 99], K_FACTORS, keep_sums=True)         # a donor without a block of 10 cells
    assert same.C is model.C and same.n == model.n
    np.testing.assert_allclose(same.lam, model.lam, atol=1e-4)
    with pytest.raises(ValueError):
        n4w.drop(model, model.ids, K_FACTORS)
    other_k = n4w.drop(model, [3, 4, 5], 1)                             # another k: the start of the key
    np.testing.assert_allclose(other_k.psi, copula.factor(other_k.rho, 1).psi, atol=1e-10)


def test_drop_gives_exact_zeros_to_genes_that_lose_their_last_eligible_block():
    X, block, donor = dataset()
    X = X.copy()
    lost = np.arange(12, 18)                                            # eligible only in the blocks of donor 3
    X[np.ix_(donor != 3, lost)] = 0.0
    model = n4w.fit(X, block, K_FACTORS)
    own = np.unique(block[donor == 3])
    out = np.isin(model.ids, own)
    assert model.elig[out][:, lost].any(axis=0).all() and not model.elig[~out][:, lost].any()
    assert (np.diag(model.C)[lost] > 1).all() and np.abs(model.rho[np.ix_(lost, lost)] - np.eye(6)).max() > 0.05
    keep = donor != 3
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                  # no square root of a negative sum
        fold = n4w.drop(model, own, K_FACTORS, keep_sums=True)
        direct = n4w.fit(X[keep], block[keep], K_FACTORS, psi0=model.psi, rotate_to=model.lam)
    assert (fold.C[lost] == 0).all() and (fold.C[:, lost] == 0).all() and (fold.W[:, lost] == 0).all()
    np.testing.assert_allclose(fold.C, direct.C, rtol=0, atol=1e-11)
    np.testing.assert_array_equal(fold.rho, direct.rho)                 # the same R_W in float32
    others = np.setdiff1d(np.arange(P), lost)
    assert (fold.rho[np.ix_(lost, others)] == 0).all() and (fold.rho[np.ix_(lost, lost)] == np.eye(6)).all()
    np.testing.assert_allclose(fold.pi, direct.pi, atol=1e-14)
    assert fold.info["n_constant"] == direct.info["n_constant"] == 7    # the six genes and the gene never eligible
    assert fold.info["n_ineligible"] == direct.info["n_ineligible"] == 7
    np.testing.assert_allclose(fold.lam, direct.lam, atol=1e-10)
    np.testing.assert_allclose(fold.psi, direct.psi, atol=1e-10)
    assert (fold.psi[lost] == 1).all() and model.info["n_constant"] == 1
    assert (model.C[lost][:, lost] != 0).any()                          # the full-data model is not changed
    with warnings.catch_warnings():                                     # a second drop from the fold's sums
        warnings.simplefilter("error")
        two = n4w.drop(fold, [0, 1, 2], K_FACTORS, psi0=model.psi, rotate_to=model.lam, keep_sums=True)
    assert (two.C[RARE] == 0).all() and two.info["n_constant"] == 8     # the rare gene was eligible in block 1 only


# ----------------------------------------------------------------------------
# Replicates
# ----------------------------------------------------------------------------


def test_s1_and_s2_replicates_share_their_draws(data):
    X, block, donor, model = data
    n = len(X)
    F, E = n4.draw(Streams("test.n4w.ds").n4(K_FACTORS, 4), n, K_FACTORS, P)
    Z, n_scaled = n4w.latent_blocks(model, F, E)
    full, _ = n4.latent_values(model, F, E)                             # the S1 form on the same draw: cell i, row i
    np.testing.assert_array_equal(Z, full[model.rows])
    np.testing.assert_allclose(Z, F[model.rows] @ model.lam.T + E[model.rows] * np.sqrt(model.psi), atol=3e-6)
    assert n_scaled == model.info["n_scaled"] == 0
    keep = donor != 2
    fold = n4w.drop(model, np.unique(block[~keep]), K_FACTORS)
    Zf, _ = n4w.latent_blocks(fold, F, E)                               # a fold reads its rows of the full draw
    np.testing.assert_array_equal(Zf, n4.latent_values(fold, F, E)[0][fold.rows])
    assert keep[fold.rows].all()
    direct = n4w.fit(X[keep], block[keep], K_FACTORS, psi0=model.psi, rotate_to=model.lam)
    Zd, _ = n4w.latent_blocks(direct, F, E, rows=np.flatnonzero(keep))  # a fit on a subset names its rows
    np.testing.assert_array_equal(Zd, n4.latent_values(direct, F, E)[0][fold.rows])
    np.testing.assert_array_equal(Zd, n4w.latent_blocks(direct, F, E, rows=keep)[0])
    np.testing.assert_allclose(Zd, Zf, atol=1e-3)


def slow_s2(V, starts, elig, n_tf, W, W_min):
    S = np.zeros((n_tf, V.shape[1]))
    for a in range(n_tf):
        for c in range(a + 1, V.shape[1]):
            z = 0.0
            for b in range(len(starts) - 1):
                if elig[b, a] and elig[b, c]:
                    x, y = V[starts[b]:starts[b + 1], a], V[starts[b]:starts[b + 1], c]
                    r = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else 0.0
                    z += (starts[b + 1] - starts[b] - 3) * math.atanh(min(max(r, -0.999), 0.999))
            if W[a, c] > 0 and W[a, c] >= W_min:
                S[a, c] = abs(z / W[a, c])
    return S


def test_replicate_scores_use_block_thresholds_exact_ranks_and_the_observed_eligibility(data):
    X, block, donor, model = data
    obs = scores.s2(X, block, N_TF)
    st = Streams("test.n4w.ds")
    found = None
    for b in range(12):                      # a replicate in which the rare gene has fewer than 5 cells above zero
        F, E = n4.draw(st.n4(K_FACTORS, b), len(X), K_FACTORS, P)
        S, excluded = n4w.replicate_scores(model, F, E, N_TF, obs)
        if excluded[RARE] and found is None:
            found = (F, E, S, excluded)
    assert found is not None
    F, E, S, excluded = found
    Z, _ = n4w.latent_blocks(model, F, E)
    q = ndtri(model.pi_b)
    V = np.zeros(Z.shape)
    above = np.zeros((14, P), dtype=int)
    for b in range(14):
        rows = slice(model.starts[b], model.starts[b + 1])
        for j in range(P):
            z = Z[rows, j].astype(float)
            above[b, j] = (z > q[b, j]).sum()
            V[rows, j] = rankdata(np.where(z > q[b, j], z, -np.inf), method="average")
    assert q[1, RARE] == pytest.approx(ndtri(35 / 40)) and np.isneginf(q[:, ALWAYS]).all()
    assert (above[:, ALWAYS] == model.n_b).all()                        # pi_jb = 0: no zero cell in the replicate
    assert np.isposinf(q[np.arange(14) != 1, RARE]).all() and above[np.arange(14) != 1, RARE].sum() == 0
    np.testing.assert_array_equal(excluded, above.sum(axis=0) < 5)
    assert excluded[RARE] and above[:, NEVER].sum() >= 5 and not excluded[NEVER]
    # observed eligibility, not the replicate's own: eligible entries with fewer than 5 cells above zero stay in
    own = (above >= 5) & (above * 20 >= model.n_b[:, None])
    assert (obs.elig & ~own).sum() > 0 and (~obs.elig & own)[:, NEVER].any()
    want = slow_s2(V, model.starts, obs.elig, N_TF, obs.W, obs.W_min)
    want[:, excluded] = 0.0
    pairs = np.arange(P)[None, :] > np.arange(N_TF)[:, None]            # the pairs of C; other entries are not read
    np.testing.assert_allclose(S[pairs], want[pairs], atol=1e-4)
    assert (S[:, NEVER] == 0).all() and (S[:, RARE] == 0).all() and S[0, 1] > 0.1
    assert np.abs(want - slow_s2(V, model.starts, own, N_TF, obs.W, obs.W_min)).max() > 1e-3
    # the W floor of obs: a higher floor sets the pairs below it to 0
    floor = float(np.median(graph.pair_values(obs.W)))
    high = obs._replace(W_min=floor)
    S_high, _ = n4w.replicate_scores(model, F, E, N_TF, high)
    low = (obs.W < floor) & (S > 0) & pairs
    assert low.sum() > 5 and (S_high[low] == 0).all()
    np.testing.assert_array_equal(S_high[(obs.W >= floor) & pairs], S[(obs.W >= floor) & pairs])
    # obs must belong to the cells of the model: the same blocks and the same eligibility table
    np.testing.assert_array_equal(obs.elig, model.elig)
    with pytest.raises(ValueError, match="blocks"):
        n4w.replicate_scores(model, F, E, N_TF, obs._replace(ids=obs.ids + 1))
    fewer = obs.elig.copy()
    fewer[:7, 3] = False                                                # same shape, other values
    W2, W_min2, _ = scores.s2_weights(obs.n_b, fewer, N_TF)
    with pytest.raises(ValueError, match="eligibility"):
        n4w.replicate_scores(model, F, E, N_TF, obs._replace(elig=fewer, W=W2, W_min=W_min2))
    X2 = X.copy()                                                       # other data with the same block sizes
    X2[block == 4, 2] = 0.0
    other = scores.s2(X2, block, N_TF)
    np.testing.assert_array_equal(other.ids, model.ids), np.testing.assert_array_equal(other.n_b, model.n_b)
    assert other.elig.shape == model.elig.shape and (other.elig != model.elig).sum() == 1
    keys = graph.tie_keys(st.tie_key(), N_TF, P)
    with pytest.raises(ValueError, match="eligibility"):
        n4w.replicate(model, F, E, N_TF, keys, [30], other)


def test_replicate_statistics_and_a_fold(data):
    X, block, donor, model = data
    obs = scores.s2(X, block, N_TF)
    st = Streams("test.n4w.ds")
    keys = graph.tie_keys(st.tie_key(), N_TF, P)
    Ks = [graph.budget(5, N_TF), graph.budget(2.5, N_TF)]
    inner = n4.inner_labels(st, K_FACTORS, 0, (5,), N_TF, n_inner=5)
    F, E = n4.draw(st.n4(K_FACTORS, 0), len(X), K_FACTORS, P)
    rep = n4w.replicate(model, F, E, N_TF, keys, Ks, obs, inner=inner, factor=40)
    S, excluded = n4w.replicate_scores(model, F, E, N_TF, obs)
    edges = graph.top_edges(S, keys, max(Ks), excluded)
    for i, K in enumerate(Ks):
        stats = graph.stats(edges[:K], N_TF, P)
        assert (rep.tri[i], rep.m[i]) == (stats.tri, stats.m)
    tri = swaps.null_draws(edges[:30], N_TF, P, "n3b", inner[30], 40).tri
    assert rep.null_mean[0] == pytest.approx(tri.mean()) and rep.null_c2[0] == pytest.approx(
        tri.var(ddof=1) / tri.mean() ** 2)
    assert math.isnan(rep.null_mean[1]) and rep.n_const == excluded.sum() and rep.tri[0] > 0
    assert not np.isin(edges, np.flatnonzero(excluded)).any()
    # a fold: its own fit, the scores of its own data, the same draw; equal to a direct fit on the fold's cells
    keep = donor != 0
    fold = n4w.drop(model, np.unique(block[~keep]), K_FACTORS)
    obs_f = scores.s2(X[keep], block[keep], N_TF)
    rep_f = n4w.replicate(fold, F, E, N_TF, keys, Ks, obs_f)
    direct = n4w.fit(X[keep], block[keep], K_FACTORS, psi0=model.psi, rotate_to=model.lam)
    S_f, _ = n4w.replicate_scores(fold, F, E, N_TF, obs_f)
    S_d, _ = n4w.replicate_scores(direct, F, E, N_TF, obs_f, rows=np.flatnonzero(keep))
    upper = np.arange(P)[None, :] > np.arange(N_TF)[:, None]
    np.testing.assert_allclose(S_f[upper], S_d[upper], atol=1e-6)
    assert rep_f.tri.shape == (2,) and obs_f.W_min <= obs.W_min
    with pytest.raises(ValueError):
        n4w.replicate(fold, F, E, N_TF, keys, Ks, obs)                  # the blocks of obs must be the model's


def test_replicate_design_takes_the_thresholds_of_the_fit_and_its_own_eligibility(data):
    X, block, donor, model = data
    sizes = {0: 60, 1: 50, 4: 45, 7: 40, 9: 4, 13: 55, -1: 6}          # a design of its own; block 9 too small
    new_block = np.repeat(list(sizes), list(sizes.values()))
    rng("test.n4w.design").shuffle(new_block)
    st = Streams("test.n4w.truth")
    F, E = n4.draw(st.n4(K_FACTORS, 0, width=3), len(new_block), K_FACTORS, P)
    S, excluded = n4w.design_scores(model, F, E, new_block, N_TF)
    full, _ = n4.latent_values(model, F, E)
    ids = [0, 1, 4, 7, 13]
    starts = np.concatenate(([0], np.cumsum([sizes[b] for b in ids])))
    V = np.zeros((starts[-1], P))
    above = np.zeros((len(ids), P), dtype=int)
    for i, b in enumerate(ids):
        q = ndtri(model.pi_b[list(model.ids).index(b)])                 # the thresholds of the matching block
        z = full[new_block == b].astype(float)
        above[i] = (z > q).sum(axis=0)
        V[starts[i]:starts[i + 1]] = rankdata(np.where(z > q, z, -np.inf), axis=0, method="average")
    n_b = np.diff(starts)
    elig = (above >= 5) & (above * 20 >= n_b[:, None])                  # eligibility of the drawn dataset
    W = np.array([[sum((n_b[i] - 3) for i in range(len(ids)) if elig[i, a] and elig[i, c]) for c in range(P)]
                  for a in range(N_TF)], dtype=float)
    pairs = np.arange(P)[None, :] > np.arange(N_TF)[:, None]
    W_min = 0.25 * np.median(W[pairs])
    want = slow_s2(V, starts, elig, N_TF, W, W_min)
    want[:, above.sum(axis=0) < 5] = 0.0
    np.testing.assert_array_equal(excluded, above.sum(axis=0) < 5)
    np.testing.assert_allclose(S[pairs], want[pairs], atol=1e-4)
    assert (elig != model.elig[np.isin(model.ids, ids)]).any() and S[0, 1] > 0.1 and W_min > 0
    keys = graph.tie_keys(st.tie_key(), N_TF, P)
    rep = n4w.replicate_design(model, F, E, new_block, N_TF, keys, [30, 15])
    np.testing.assert_array_equal(rep.tri, n4.score_stats(S, excluded, N_TF, keys, [30, 15]).tri)
    with pytest.raises(ValueError):                                     # a block that the fit does not hold
        n4w.design_scores(model, F, E, np.where(new_block == 0, 14, new_block), N_TF)
    with pytest.raises(ValueError):
        n4w.design_scores(model, F, E, new_block[:-1], N_TF)
