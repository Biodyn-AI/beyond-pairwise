"""Tests of the blocks of one C3 dataset (``sagmb.motifs.pipeline``; keys ``motifs.graph_nulls``, ``motifs.n4``,
``motifs.estimands``, ``motifs.jackknife``, ``motifs.labels``, ``motifs.closure_test``, ``sim.motifs_methods``).

Each block is compared with a slow path written here that calls the underlying modules step by step on one small
dataset (a two-factor model with zero inflation, 400 cells, 100 genes, 14 TFs, 6 donors of unequal size, one of
them without a block of 10 cells): the same labels must give the same numbers.

* the observed network and the latent correlation; one graph test with its p-values at B and at the first 39;
* the N4 estimates and Monte Carlo tests by hand, also at k = 0;
* one fold of the jackknife recomputed by hand and the assembled intervals against ``jackknife.interval``;
* one fold and its replicates rebuilt without the functions of the package that the block calls (labels typed out,
  ``scipy.stats.rankdata``, a full sort of the pairs, triangles counted over all triples), with PIT and with exact
  ranks, and a jackknife run with exact ranks;
* common random numbers: another order of the blocks, of the k values or of the folds changes nothing;
* the chain length of the mixing rule reaches the fold graphs and the inner graphs;
* folds of the S2 block against a direct ``n4w.fit`` on the data without the donor, also for a donor that takes a
  gene's only eligible blocks with it and for a donor without a block;
* the closure folds against direct fold fits; N4+R, the score variants and the k values against their modules;
* a dataset without triangles in its replicates: non-finite intervals, the label 'not finite', no exception.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_motifs_pipeline.py``
"""
from __future__ import annotations

import itertools
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

from sagmb.common import rng
from sagmb.motifs import closure, copula, graph, jackknife, k_choice, labels, n4, n4r, n4w, pipeline, scores
from sagmb.motifs import size_formula, swaps
from sagmb.motifs.streams import Streams

T = "test.motifs.pipeline"
N_TF, KAPPAS, K_FIT = 14, (10, 5), 2
DONOR_CELLS = (120, 100, 80, 60, 32, 8)        # the last donor has no block of 10 cells


def make_dataset(label: str, n: int = 400, p: int = 100, k: int = 2, loaded: float = 0.8):
    """Zero-inflated data of a k-factor model: ``(X, donor, block, state counts)``; gene 30 is constant and
    gene 31 is expressed in donor 0 only."""
    g = rng(label)
    lam = np.zeros((p, max(k, 1)))
    on = g.random(p) < loaded
    lam[on, g.integers(0, max(k, 1), on.sum())] = g.uniform(0.5, 0.85, on.sum()) * g.choice([-1.0, 1.0], on.sum())
    Z = g.standard_normal((n, max(k, 1))) @ lam.T + g.standard_normal((n, p)) * np.sqrt(1 - (lam ** 2).sum(1))
    X = np.where(Z > ndtri(g.uniform(0.2, 0.8, p)), np.exp(0.5 * Z), 0.0).astype(np.float32)
    X[3:, 30] = 0.0                                                    # at most 3 nonzero cells
    donor = g.permutation(np.repeat(np.arange(len(DONOR_CELLS)), DONOR_CELLS))[:n]
    state = g.integers(0, 3, n)
    X[donor != 0, 31] = 0.0
    return X, donor, donor * 3 + state, np.bincount(state, minlength=3)


@pytest.fixture(scope="module")
def ctx():
    X, donor, block, type_counts = make_dataset(f"{T}.data")
    n, p = X.shape
    st = Streams(f"{T}.d0")
    keys = graph.tie_keys(st.tie_key(), N_TF, p)
    obs = pipeline.observe(X, N_TF, keys, KAPPAS)
    nulls = pipeline.graph_tests(obs, st, 10)
    f = nulls["n3b"].factor
    obs_null = {10: nulls["n3b"], 5: pipeline.graph_tests(obs, st, 5, ("n3b",), mix=False, factor=f)["n3b"]}
    res = pipeline.n4_block(X, obs, K_FIT, st, kappas_inner=KAPPAS, factor=f, obs_null=obs_null, keep=10)
    triangles, tests = pipeline.closure_tests(obs, 10)
    jk = pipeline.jackknife_block(X, donor, obs, res, st, tests=tests)
    return SimpleNamespace(X=X, donor=donor, block=block, type_counts=type_counts, n=n, p=p, st=st, keys=keys,
                           obs=obs, nulls=nulls, f=f, obs_null=obs_null, res=res, triangles=triangles, tests=tests,
                           jk=jk)


def same(a, b):
    """Equal values, NaN equal to NaN."""
    np.testing.assert_array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float))


def by_hand_p(obs, values):
    v = np.asarray(values, dtype=float)
    up, low = (1 + (v >= obs).sum()) / (v.size + 1), (1 + (v <= obs).sum()) / (v.size + 1)
    return up, low, min(1.0, 2 * min(up, low))


# ----------------------------------------------------------------------------
# Observed network, latent correlation, k
# ----------------------------------------------------------------------------


def test_observe_against_the_modules(ctx):
    X, obs = ctx.X, ctx.obs
    excluded = graph.constant_genes(X)
    assert excluded[30] and obs.n_const == excluded.sum() >= 1 and (obs.n, obs.n_tf, obs.p) == (400, 14, 100)
    S = scores.s1(X, N_TF)
    edges = graph.top_edges(S, ctx.keys, 140, excluded)
    np.testing.assert_array_equal(obs.edges, edges)
    np.testing.assert_array_equal(obs.ranks, scores.midranks(X))
    assert obs.Ks == (140, 70) and obs.score == "s1" and not np.isin(30, obs.edges)
    for i, K in enumerate(obs.Ks):
        assert obs.stats[i] == graph.stats(edges[:K], N_TF, 100) and obs.stats[i].tri > 0
        assert obs.tau[i] == float(S[edges[K - 1, 0], edges[K - 1, 1]])
        d = size_formula.degrees(edges[:K], N_TF, 100)
        np.testing.assert_array_equal(obs.degrees[i].d_tt, d.d_tt)
        assert obs.n3[i] == size_formula.n3_expectation(d.deg)
        assert obs.n3b[i] == size_formula.n3b_expectation(d.d_tt, d.d_tn, d.d_c)
    np.testing.assert_array_equal(obs.edges_at(5), edges[:70])
    assert obs.stat(5.0) == obs.stats[1] and set(obs.timings) == {"ranks", "score", "network"}
    with pytest.raises(KeyError):
        obs.K(20)


def test_latent_is_the_latent_of_copula_and_k_values(ctx):
    for X in (ctx.X, ctx.X[ctx.donor != 0], ctx.X.astype(np.float64)[:57]):
        mine, ref = pipeline.latent(X), copula.latent(X)
        np.testing.assert_array_equal(mine.rho, ref.rho)
        np.testing.assert_array_equal(mine.pi, ref.pi)
        assert (mine.n, mine.n_pi_clipped, mine.n_constant) == (ref.n, ref.n_pi_clipped, ref.n_constant)
    np.testing.assert_array_equal(pipeline.latent(ctx.X, ctx.obs.ranks).rho, copula.latent(ctx.X).rho)
    lat = copula.latent(ctx.X)
    kv = pipeline.k_values(ctx.X, ctx.type_counts)
    k_hat, mu = k_choice.eigen_ratio(lat.rho)
    assert kv.k_hat == k_hat and kv.k_ct == 3 and kv.k_star == max(k_hat, 3) and kv.k_member == 2 * kv.k_star
    np.testing.assert_allclose(kv.eigenvalues, mu)
    assert pipeline.k_values(lat, ctx.type_counts)[:4] == kv[:4]


# ----------------------------------------------------------------------------
# Graph nulls
# ----------------------------------------------------------------------------


def test_graph_tests_against_swaps(ctx):
    obs, st = ctx.obs, ctx.st
    e = obs.edges_at(10)
    for null in swaps.NULLS:
        r = ctx.nulls[null]
        names = [st.graph_null("s1", 10, null, g) for g in range(199)]
        ref = swaps.mixing(e, N_TF, 100, null, names, [st.graph_null_mix("s1", null, g) for g in range(100)])
        np.testing.assert_array_equal(r.tri, ref.draws.tri)
        np.testing.assert_array_equal(r.m, ref.draws.m)
        assert r.factor == ref.factor and r.steps == ref.steps and r.mixed and r.B == 199 and r.K == 140
        assert (r.tri_obs, r.m_obs) == (obs.stat(10).tri, obs.stat(10).m)
        assert tuple(r.p_tri) == pytest.approx(by_hand_p(r.tri_obs, ref.draws.tri))
        assert tuple(r.p_tri_first) == pytest.approx(by_hand_p(r.tri_obs, ref.draws.tri[:39]))
        assert r.p_tri_first.up * 40 == pytest.approx(round(r.p_tri_first.up * 40))
        tri = ref.draws.tri.astype(float)
        assert r.mean == pytest.approx(tri.mean()) and r.sd == pytest.approx(tri.std(ddof=1))
        assert r.ratio == pytest.approx(r.tri_obs / tri.mean())
        assert r.c2 == pytest.approx(np.var(tri / tri.mean(), ddof=1))
        assert r.accept_rate == pytest.approx(ref.draws.accept.mean())
        if null in ("n1", "n1b"):
            assert tuple(r.p_m) == pytest.approx(by_hand_p(r.m_obs, ref.draws.m))
            assert tuple(r.p_m_first) == pytest.approx(by_hand_p(r.m_obs, ref.draws.m[:39]))
            assert math.isnan(r.formula) and (r.self_loops >= 0).all()
        else:
            assert r.p_m is None and r.p_m_first is None and (r.m == r.m_obs).all()
    d = size_formula.degrees(e, N_TF, 100)
    assert ctx.nulls["n3"].formula == size_formula.n3_expectation(d.deg)
    assert ctx.nulls["n3b"].formula == size_formula.n3b_expectation(d.d_tt, d.d_tn, d.d_c).mu
    names = [st.graph_null("s1", 10, "n3b", g) for g in range(199)]            # c^2 as the jackknife takes it
    assert (ctx.nulls["n3b"].mean, ctx.nulls["n3b"].c2) == swaps.null_mean(e, N_TF, 100, names, ctx.f)


def test_graph_tests_without_the_rule_and_on_another_graph(ctx):
    obs, st = ctx.obs, ctx.st
    r = ctx.obs_null[5]
    names = [st.graph_null("s1", 5, "n3b", g) for g in range(199)]
    np.testing.assert_array_equal(r.tri, swaps.null_draws(obs.edges_at(5), N_TF, 100, "n3b", names, ctx.f).tri)
    assert not r.mixed and r.steps == () and r.factor == ctx.f and r.K == 70
    two = pipeline.graph_tests(obs, st, 5, ("n1", "n3"), B=45, score="lw", mix=False, factor={"n3": 7},
                               edges=obs.edges[20:90])
    ref = swaps.null_draws(obs.edges[20:90], N_TF, 100, "n3", [st.graph_null("lw", 5, "n3", g) for g in range(45)], 7)
    np.testing.assert_array_equal(two["n3"].tri, ref.tri)
    assert two["n3"].factor == 7 and two["n1"].factor == 3 and two["n3"].score == "lw"
    assert two["n3"].tri_obs == graph.stats(obs.edges[20:90], N_TF, 100).tri and two["n3"].B == 45
    mean = pipeline.n3b_mean(obs.edges_at(5), N_TF, 100, names[:20], 30)
    assert mean[:2] == swaps.null_mean(obs.edges_at(5), N_TF, 100, names[:20], 30) and (mean.B, mean.factor) == (20, 30)
    with pytest.raises(ValueError):
        pipeline.graph_tests(obs, st, 10, ("n3b",), factor=300)                # the rule sets the length itself


def test_the_mixing_length_is_passed_down(ctx, monkeypatch):
    X, obs, st = ctx.X, ctx.obs, ctx.st

    def unmixed(edges, n_tf, p, null, names, factor=None):         # the graphs at 100|E| look far from the rest
        d = swaps.null_draws(edges, n_tf, p, null, names, factor)
        return d._replace(tri=d.tri + 10_000) if factor == 100 else d

    r = pipeline.graph_tests(obs, st, 10, ("n3b",), draw=unmixed)["n3b"]
    assert r.factor == 300 and [s.failed for s in r.steps] == [True, False]
    names = [st.graph_null("s1", 10, "n3b", g) for g in range(199)]
    np.testing.assert_array_equal(r.tri, swaps.null_draws(obs.edges_at(10), N_TF, 100, "n3b", names, 300).tri)
    assert not np.array_equal(r.tri, ctx.nulls["n3b"].tri)

    seen = []
    real = swaps.null_mean

    def spy(edges, n_tf, p, names, factor=100):
        seen.append((factor, list(names)[0]))
        return real(edges, n_tf, p, names, factor)

    monkeypatch.setattr(swaps, "null_mean", spy)
    obs_null = {10: r, 5: pipeline.graph_tests(obs, st, 5, ("n3b",), mix=False, factor=r.factor)["n3b"]}
    res = pipeline.n4_block(X, obs, K_FIT, st, B=6, kappas_inner=KAPPAS, factor=r.factor, obs_null=obs_null, keep=2)
    jk = pipeline.jackknife_block(X, ctx.donor, obs, res, st, B_fold=3, B_graph=25)
    s2 = pipeline.s2_block(X, ctx.donor, ctx.block, N_TF, ctx.keys, K_FIT, st, B=4, B_fold=2, B_graph=25,
                           factor_n3b=300)
    assert {f for f, _ in seen} == {300} and jk.factor == 300 and s2.null.factor == 300 and not s2.null.mixed
    kinds = {name.split(".")[4] + ("/fold" if ".fold" in name else "") for _, name in seen}
    assert kinds == {"n4cal", "graph_null/fold"}
    assert len(seen) == 6 * 2 + 6 * (2 + 3 * 2) + 4 + 6 * (1 + 2) - 2 * 0
    with pytest.raises(ValueError):                                 # inner graphs shorter than the observed ones
        pipeline.n4_block(X, obs, K_FIT, st, B=3, kappas_inner=(10,), factor=100, obs_null=obs_null)
    with pytest.raises(ValueError):
        pipeline.jackknife_block(X, ctx.donor, obs, res, st, B_fold=2, B_graph=5, factor=100)
    with pytest.raises(ValueError):                                 # theta^cal without the observed N3b graphs
        pipeline.n4_block(X, obs, K_FIT, st, B=3, kappas_inner=(10,))
    with pytest.raises(ValueError):                                 # more fold draws than full-data replicates
        pipeline.jackknife_block(X, ctx.donor, obs, res, st, B_fold=7, B_graph=5)


# ----------------------------------------------------------------------------
# N4
# ----------------------------------------------------------------------------


def slow_n4(ctx, k, B=39, inner_kappas=KAPPAS):
    """The replicates of N4_k step by step: fit, draw, latent values, ranks, statistics."""
    model = n4.fit(ctx.X, k)
    reps, draws = [], []
    for b in range(B):
        F, E = n4.draw(ctx.st.n4(k, b), ctx.n, k, ctx.p)
        Z, _ = n4.latent_values(model, F, E)
        V, excluded = n4.rank_latent(Z, model.pi, "pit")
        inner = {graph.budget(kap, N_TF): [ctx.st.n4cal(k, b, j, kap) for j in range(20)] for kap in inner_kappas}
        reps.append(n4.rep_stats(V, excluded, N_TF, ctx.keys, [140, 70], inner, ctx.f))
        draws.append((F, E))
    return model, reps, draws


def test_n4_block_against_a_slow_path(ctx):
    res, obs = ctx.res, ctx.obs
    model, reps, draws = slow_n4(ctx, K_FIT)
    np.testing.assert_array_equal(res.model.lam, model.lam)
    np.testing.assert_array_equal(res.model.psi, model.psi)
    tri, m = np.array([r.tri for r in reps]), np.array([r.m for r in reps])
    mu = np.array([r.null_mean for r in reps])
    np.testing.assert_array_equal(res.tri, tri)
    np.testing.assert_array_equal(res.m, m)
    np.testing.assert_array_equal(res.null_mean, mu)
    assert (res.k, res.B, res.kappas, res.Ks, res.kappas_inner, res.score) == (2, 39, KAPPAS, (140, 70), KAPPAS, "s1")
    assert len(res.draws) == 10 and all(np.array_equal(a[1], b[1]) and np.array_equal(a[0], b[0])
                                        for a, b in zip(res.draws, draws))
    for i, kappa in enumerate(KAPPAS):
        t_obs, m_obs, g = obs.stats[i].tri, obs.stats[i].m, ctx.obs_null[kappa].tri.astype(float)
        assert res.theta[i] == pytest.approx(math.log(t_obs) - math.log(tri[:, i].mean()))
        assert res.theta_m[i] == pytest.approx(math.log(m_obs) - math.log(m[:, i].mean()))
        assert res.theta_cal[i] == pytest.approx(math.log(t_obs / g.mean()) - np.log(tri[:, i] / mu[:, i]).mean())
        assert tuple(res.p_tri[i]) == pytest.approx(by_hand_p(t_obs, tri[:, i]))
        assert tuple(res.p_m[i]) == pytest.approx(by_hand_p(m_obs, m[:, i]))
        assert tuple(res.p_cal[i]) == pytest.approx(by_hand_p(t_obs / g[:20].mean(), tri[:, i] / mu[:, i]))
        assert res.obs_mean[i] == pytest.approx(g.mean()) and res.obs_mean_first[i] == pytest.approx(g[:20].mean())
        assert res.obs_c2[i] == pytest.approx(np.var(g / g.mean(), ddof=1)) and res.obs_B[i] == 199
        assert res.p_tri[i].two * 40 == pytest.approx(round(res.p_tri[i].two * 40))        # B + 1 = 40
    assert np.isfinite(res.theta).all() and np.isfinite(res.theta_cal).all()
    assert set(res.timings) == {"latent", "fit", "draws", "replicates"}


def test_n4_block_at_k_zero_and_without_inner_graphs(ctx):
    res = pipeline.n4_block(ctx.X, ctx.obs, 0, ctx.st, B=8)
    model, reps, _ = slow_n4(ctx, 0, B=8, inner_kappas=())
    assert res.model.lam.shape == (100, 0) and (res.model.psi == 1).all() and res.model.k == 0
    np.testing.assert_array_equal(res.tri, np.array([r.tri for r in reps]))
    assert np.isnan(res.null_mean).all() and np.isnan(res.theta_cal).all() and (res.obs_B == 0).all()
    assert all(math.isnan(x.two) for x in res.p_cal) and res.draws == []
    assert res.theta[0] == pytest.approx(math.log(ctx.obs.stats[0].tri) - math.log(res.tri[:, 0].mean()))
    assert res.theta[0] > 1                                    # independent margins have far fewer triangles


# ----------------------------------------------------------------------------
# The jackknife
# ----------------------------------------------------------------------------


def test_one_fold_of_the_jackknife_by_hand(ctx):
    X, donor, st, res, jk = ctx.X, ctx.donor, ctx.st, ctx.res, ctx.jk
    d = 1
    i = int(np.flatnonzero(jk.donors == d)[0])
    rows = np.flatnonzero(donor != d)
    Xd = X[rows]
    edges = graph.top_edges(scores.s1(Xd, N_TF), ctx.keys, 140, graph.constant_genes(Xd))
    fold = n4.fit(Xd, K_FIT, psi0=res.model.psi, rotate_to=res.model.lam)
    assert jk.fits[K_FIT]["iterations"][i] == fold.info["iterations"] and jk.fits[K_FIT]["error"][i] is None
    assert jk.fits[K_FIT]["converged"][i] == int(fold.info["converged"])
    same(jk.z_folds[K_FIT][i], closure.z_values(fold.rho, fold.lam, fold.psi, ctx.tests))
    assert jk.n_const_fold[i] == graph.constant_genes(Xd).sum()
    tri = np.zeros((10, 2))
    mu = np.zeros((10, 2))
    for b in range(10):
        F, E = n4.draw(st.n4(K_FIT, b), ctx.n, K_FIT, ctx.p)               # the draw of the full data, fold rows
        inner = {K: [st.n4cal(K_FIT, b, j, kap) for j in range(20)] for kap, K in zip(KAPPAS, (140, 70))}
        rep = n4.replicate(fold, F, E, N_TF, ctx.keys, [140, 70], rows, "pit", inner, ctx.f)
        tri[b], mu[b] = rep.tri, rep.null_mean
    np.testing.assert_array_equal(jk.rep_tri[K_FIT][:, i], tri)
    np.testing.assert_array_equal(jk.rep_null_mean[K_FIT][:, i], mu)
    for j, (kappa, K) in enumerate(zip(KAPPAS, (140, 70))):
        t_obs = graph.stats(edges[:K], N_TF, 100).tri
        names = [st.graph_null("s1", kappa, "n3b", g, fold=d) for g in range(199)]
        mean, c2 = swaps.null_mean(edges[:K], N_TF, 100, names, ctx.f)
        assert (jk.tri_fold[i, j], jk.null_mean_fold[i, j], jk.c2_fold[i, j]) == (t_obs, mean, c2)
        theta = math.log(t_obs) - math.log(tri[:, j].mean())
        theta_cal = math.log(t_obs / mean) - np.log(tri[:, j] / mu[:, j]).mean()
        assert jk.entries[(K_FIT, "theta", kappa)].theta_fold[i] == pytest.approx(theta)
        assert jk.entries[(K_FIT, "theta_cal", kappa)].theta_fold[i] == pytest.approx(theta_cal)


def scratch_ranks(lam, psi, pi, rows, label, n, ranks):
    """Step (5) of ``motifs.n4`` on the rows ``rows`` of the draw of ``label`` in plain numpy and scipy: the rank
    values of the replicate and its constant genes (fewer than 5 cells above the zero block)."""
    g = rng(label)
    F = g.standard_normal((n, lam.shape[1]), dtype=np.float32)                 # F first, then E
    E = g.standard_normal((n, len(psi)), dtype=np.float32)
    Z = F[rows].astype(float) @ lam.T + E[rows] * np.sqrt(psi)
    Z /= np.sqrt((lam ** 2).sum(axis=1) + psi)
    zero = Z <= ndtri(pi)
    if ranks == "pit":
        V = np.where(zero, (zero.sum(axis=0) + 1) / 2, (len(rows) + 1) * ndtr(Z))
    else:
        V = rankdata(np.where(zero, -np.inf, Z), axis=0)                       # the zero block is one tie
    return V, (~zero).sum(axis=0) < 5


def scratch_network(V, constant, keys, K):
    """The K pairs of C with the largest |correlation| of the columns of ``V`` (TFs = the first 14), ties by the
    larger key, from a full sort; a constant gene has no pair.  Returns the edges and the number of triangles,
    counted over all triples of nodes."""
    U = V - V.mean(axis=0)
    norm = np.sqrt((U ** 2).sum(axis=0))
    U = np.divide(U, norm, out=np.zeros_like(U), where=norm > 0)
    S = np.abs(U[:, :N_TF].T @ U)
    pairs, c = [], 0
    for a in range(N_TF):                                           # canonical order: TF, then partner
        for b in range(a + 1, V.shape[1]):
            if not (constant[a] or constant[b]):
                pairs.append((-S[a, b], -keys[c], a, b))
            c += 1
    edges = [(a, b) for _, _, a, b in sorted(pairs)[:K]]
    adj = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    tri = sum(1 for u, v, w in itertools.combinations(sorted(adj), 3)
              if v in adj[u] and w in adj[u] and w in adj[v])
    return np.array(edges, dtype=np.int32), tri


def test_a_fold_and_its_replicates_from_scratch_with_pit_and_exact_ranks(ctx):
    X, donor, st = ctx.X, ctx.donor, ctx.st
    exact = pipeline.n4_block(X, ctx.obs, K_FIT, st, B=6, kappas_inner=KAPPAS, ranks="exact", factor=ctx.f,
                              obs_null=ctx.obs_null, keep=3)
    jk_exact = pipeline.jackknife_block(X, donor, ctx.obs, exact, st, B_fold=3, B_graph=30)
    assert exact.ranks == jk_exact.ranks == "exact" and not np.array_equal(exact.tri, ctx.res.tri[:6])
    with pytest.raises(ValueError):                                 # the folds rank as the full data do
        pipeline.jackknife_block(X, donor, ctx.obs, exact, st, B_fold=3, B_graph=30, ranks="pit")

    name = f"{T}.d0"                                # every label below is typed out as the stream keys write it
    keys = rng(f"{name}.tie_key").random(14 * 99 - 14 * 13 // 2)
    budget = {10: ("kap100", 140), 5: ("kap050", 70)}               # K = floor(kappa |T| + 1/2), |T| = 14
    d = 3
    rows = np.flatnonzero(donor != d)
    Xd = X[rows]
    R = rankdata(Xd, axis=0)                                        # the fold's observed network
    constant = (Xd != 0).sum(axis=0) < 5
    assert constant[30] and not constant[31]
    for j, kappa in enumerate(KAPPAS):
        token, K = budget[kappa]
        edges, tri = scratch_network(R, constant, keys, K)
        for jk, B_graph in ((ctx.jk, 199), (jk_exact, 30)):
            names = [f"{name}.graph_null.s1.{token}.n3b.fold{d:02d}.g{g:04d}" for g in range(B_graph)]
            assert jk.tri_fold[d, j] == tri
            assert (jk.null_mean_fold[d, j], jk.c2_fold[d, j]) == swaps.null_mean(edges, N_TF, 100, names, ctx.f)

    full = copula.factor(copula.latent(X).rho, K_FIT)               # the fold fit: its own latent correlation,
    fac = copula.factor(copula.latent(Xd).rho, K_FIT, full.psi)     # started from the full-data Psi, rotated
    lam = copula.procrustes(fac.lam, full.lam)
    pi = (Xd == 0).mean(axis=0)                                     # the fold's zero fractions
    for ranks, jk, replicates in (("pit", ctx.jk, (0, 4, 9)), ("exact", jk_exact, (0, 2))):
        for b in replicates:                                        # the fold's rows of the full-data draw b
            V, constant_b = scratch_ranks(lam, fac.psi, pi, rows, f"{name}.n4.k02.rep{b:04d}", 400, ranks)
            for j, kappa in enumerate(KAPPAS):
                token, K = budget[kappa]
                edges, tri = scratch_network(V, constant_b, keys, K)
                names = [f"{name}.n4cal.k02.rep{b:04d}.deg{i:02d}.{token}" for i in range(20)]
                assert jk.rep_tri[K_FIT][b, d, j] == tri
                assert jk.rep_null_mean[K_FIT][b, d, j] == swaps.null_mean(edges, N_TF, 100, names, ctx.f)[0]
    for b, res in ((5, exact), (17, ctx.res)):                      # a full-data replicate: all rows, full fit
        V, constant_b = scratch_ranks(full.lam, full.psi, (X == 0).mean(axis=0), np.arange(400),
                                      f"{name}.n4.k02.rep{b:04d}", 400, res.ranks)
        assert [res.tri[b, 0], res.tri[b, 1]] == [scratch_network(V, constant_b, keys, K)[1] for K in (140, 70)]

    t, mu = jk_exact.rep_tri[K_FIT], jk_exact.rep_null_mean[K_FIT]  # the intervals of the run with exact ranks
    for j, kappa in enumerate(KAPPAS):
        fold = np.log(jk_exact.tri_fold[:, j] / jk_exact.null_mean_fold[:, j]) - np.log(t[..., j] / mu[..., j]).mean(0)
        g = ctx.obs_null[kappa].tri.astype(float)
        ref = jackknife.interval(exact.theta_cal[j], fold, np.log(t[..., j] / mu[..., j]),
                                 np.log(exact.tri[:, j] / exact.null_mean[:, j]), jk_exact.df, 6,
                                 graph=(jk_exact.c2_fold[:, j], 30, np.var(g / g.mean(), ddof=1), 199))
        entry = jk_exact.entries[(K_FIT, "theta_cal", kappa)]
        np.testing.assert_allclose(np.array(entry.interval, dtype=float), np.array(ref, dtype=float), rtol=1e-12)
        assert entry.label == labels.label(ref.lower, ref.upper) and entry.interval.B_fold == 3


def test_the_intervals_are_those_of_the_jackknife_module(ctx):
    res, jk = ctx.res, ctx.jk
    counts = np.bincount(ctx.donor)
    df = jackknife.df_kish(counts)
    np.testing.assert_array_equal(jk.donors, np.arange(6))
    np.testing.assert_array_equal(jk.counts, counts)
    assert (jk.D, jk.df, jk.B_fold, jk.B_graph, jk.ks, jk.kappas) == (6, df, 10, 199, (K_FIT,), KAPPAS) and df == 3
    assert jk.d_kish == pytest.approx(400 ** 2 / (counts ** 2).sum()) and jk.factor == ctx.f
    assert set(jk.entries) == {(K_FIT, s, kappa) for s in ("theta", "theta_cal") for kappa in KAPPAS}
    t = jk.rep_tri[K_FIT]
    mu = jk.rep_null_mean[K_FIT]
    for j, kappa in enumerate(KAPPAS):
        i = res.index(kappa)
        g = ctx.obs_null[kappa].tri.astype(float)
        e = jk.entries[(K_FIT, "theta", kappa)]
        fold = np.log(jk.tri_fold[:, j]) - np.log(t[:, :, j].mean(axis=0))
        y = t[:, :, j] / t[:, :, j].mean(axis=0)
        ref = jackknife.interval(res.theta[i], fold, y, res.tri[:, i] / res.tri[:, i].mean(), df, 39)
        np.testing.assert_allclose(np.array(e.interval, dtype=float), np.array(ref, dtype=float), rtol=1e-12)
        np.testing.assert_allclose(e.theta_fold, fold, rtol=1e-12)
        np.testing.assert_allclose(e.y_fold, y, rtol=1e-12)
        assert e.interval.V_MC_g == 0 and e.interval.df == 3 and e.interval.B_fold == 10 and e.interval.D == 6
        c = jk.entries[(K_FIT, "theta_cal", kappa)]
        fold = np.log(jk.tri_fold[:, j] / jk.null_mean_fold[:, j]) - np.log(t[:, :, j] / mu[:, :, j]).mean(axis=0)
        ref = jackknife.interval(res.theta_cal[i], fold, np.log(t[:, :, j] / mu[:, :, j]),
                                 np.log(res.tri[:, i] / res.null_mean[:, i]), df, 39,
                                 graph=(jk.c2_fold[:, j], 199, np.var(g / g.mean(), ddof=1), 199))
        np.testing.assert_allclose(np.array(c.interval, dtype=float), np.array(ref, dtype=float), rtol=1e-12)
        assert c.interval.V_MC_g > 0 and c.interval.mc_g_full > 0
        for entry in (e, c):
            iv = entry.interval
            assert iv.finite and entry.label == labels.label(iv.lower, iv.upper) in labels.LABELS
            assert entry.label_d1 == labels.label(iv.lower_d1, iv.upper_d1)
            assert iv.upper_d1 - iv.lower_d1 < iv.upper - iv.lower             # t_5 against t_3
            assert entry.v == pytest.approx(10 * iv.V_MC) and entry.flag_mc == (iv.V_MC + iv.V_MC_g > iv.V_J / 2)
            assert entry.flag_budget == (math.sqrt(iv.V_MC) > labels.DELTA / 4)


def test_block_order_k_order_and_fold_order_change_nothing(ctx, monkeypatch):
    X, donor, obs, st = ctx.X, ctx.donor, ctx.obs, ctx.st
    kw = dict(kappas_inner=KAPPAS, factor=ctx.f, obs_null=ctx.obs_null)
    res3 = pipeline.n4_block(X, obs, 3, st, **kw)                               # another k first, no draw kept
    res2 = pipeline.n4_block(X, obs, K_FIT, st, **kw)
    for name in ("tri", "m", "null_mean", "theta", "theta_cal", "theta_m"):
        same(getattr(res2, name), getattr(ctx.res, name))
    both = pipeline.jackknife_block(X, donor, obs, {3: res3, K_FIT: res2}, st, tests=ctx.tests)
    assert both.ks == (3, K_FIT) and len(both.entries) == 8
    for key, entry in ctx.jk.entries.items():                                   # draws drawn again, k = 3 first
        same(both.entries[key].interval, entry.interval)
        same(both.entries[key].theta_fold, entry.theta_fold)
        assert both.entries[key].label == entry.label
    same(both.z_folds[K_FIT], ctx.jk.z_folds[K_FIT])
    alone = pipeline.jackknife_block(X, donor, obs, res3, st, kappas=(5,))
    assert set(alone.entries) == {(3, "theta", 5), (3, "theta_cal", 5)} and alone.z_folds == {}
    same(alone.entries[(3, "theta_cal", 5)].interval, both.entries[(3, "theta_cal", 5)].interval)
    fewer = pipeline.jackknife_block(X, donor, obs, res3, st, B_graph={10: 199, 5: 40})     # graphs per kappa
    same(fewer.entries[(3, "theta_cal", 10)].interval, both.entries[(3, "theta_cal", 10)].interval)
    names = [st.graph_null("s1", 5, "n3b", g, fold=4) for g in range(40)]
    rows = donor != 4
    edges = graph.top_edges(scores.s1(X[rows], N_TF), ctx.keys, 70, graph.constant_genes(X[rows]))
    assert (fewer.null_mean_fold[4, 1], fewer.c2_fold[4, 1]) == swaps.null_mean(edges, N_TF, 100, names, ctx.f)
    v_g = fewer.entries[(3, "theta_cal", 5)].interval.V_MC_g
    assert v_g == pytest.approx(25 / 6 * (fewer.c2_fold[:, 1] / 40).mean())                # (D - 1)^2 / D, D = 6

    monkeypatch.setattr(pipeline, "fold_codes", lambda codes: np.unique(codes)[::-1])
    back = pipeline.jackknife_block(X, donor, obs, ctx.res, st, tests=ctx.tests)
    np.testing.assert_array_equal(back.donors, ctx.jk.donors[::-1])
    same(back.tri_fold[::-1], ctx.jk.tri_fold)
    same(back.null_mean_fold[::-1], ctx.jk.null_mean_fold)
    same(back.rep_tri[K_FIT][:, ::-1], ctx.jk.rep_tri[K_FIT])
    same(back.z_folds[K_FIT][::-1], ctx.jk.z_folds[K_FIT])
    for key, entry in ctx.jk.entries.items():
        same(back.entries[key].theta_fold[::-1], entry.theta_fold)
        np.testing.assert_allclose(np.array(back.entries[key].interval, dtype=float),
                                   np.array(entry.interval, dtype=float), rtol=1e-10)


# ----------------------------------------------------------------------------
# S2 with N4^W
# ----------------------------------------------------------------------------


def test_s2_block_and_one_fold_against_a_direct_fit(ctx):
    X, donor, block, st, keys = ctx.X, ctx.donor, ctx.block, ctx.st, ctx.keys
    s2 = pipeline.s2_block(X, donor, block, N_TF, keys, K_FIT, st, draws=ctx.res.draws)
    full = scores.s2(X, block, N_TF)
    edges = graph.top_edges(full.S, keys, 140, graph.constant_genes(X))
    np.testing.assert_array_equal(s2.net.edges, edges)
    assert (s2.W_min, s2.n_below, s2.n_blocks, s2.net.score) == (full.W_min, full.n_below, full.n_b.size, "s2")
    assert not np.isin(block[donor == 5], full.ids).any()          # the donor of 8 cells has no block
    names = [st.graph_null("s2", 10, "n3b", g) for g in range(199)]
    mixed = swaps.mixing(edges, N_TF, 100, "n3b", names, [st.graph_null_mix("s2", "n3b", g) for g in range(100)])
    np.testing.assert_array_equal(s2.null.tri, mixed.draws.tri)
    f = s2.null.factor
    assert f == mixed.factor and s2.jackknife.factor == f and s2.n4.factor == f and s2.n4.model.rho is None

    model = n4w.fit(X, block, K_FIT)
    t_obs = graph.stats(edges, N_TF, 100).tri
    tri, mu = np.zeros(39), np.zeros(39)
    for b in range(39):
        F, E = n4.draw(st.n4(K_FIT, b), ctx.n, K_FIT, ctx.p)                   # the draws of the S1 replicates
        inner = {140: [st.n4cal(K_FIT, b, j, 10) for j in range(20)]}
        rep = n4w.replicate(model, F, E, N_TF, keys, [140], full, inner=inner, factor=f)
        tri[b], mu[b] = rep.tri[0], rep.null_mean[0]
    same(s2.n4.tri[:, 0], tri)
    same(s2.n4.null_mean[:, 0], mu)
    g = mixed.draws.tri.astype(float)
    assert s2.n4.theta[0] == pytest.approx(math.log(t_obs) - math.log(tri.mean()))
    assert s2.n4.theta_cal[0] == pytest.approx(math.log(t_obs / g.mean()) - np.log(tri / mu).mean())
    assert tuple(s2.n4.p_cal[0]) == pytest.approx(by_hand_p(t_obs / g[:20].mean(), tri / mu))
    redrawn = pipeline.s2_block(X, donor, block, N_TF, keys, K_FIT, st, B=12, B_fold=3, B_graph=60)
    same(redrawn.n4.tri[:, 0], tri[:12])                                        # without the kept draws

    jk = s2.jackknife
    np.testing.assert_array_equal(jk.donors, np.arange(6))
    assert jk.df == 3 and jk.score == "s2" and set(jk.entries) == {(K_FIT, "theta", 10), (K_FIT, "theta_cal", 10)}
    assert full.elig[:, 31].any() and not full.elig[np.isin(full.ids, block[donor != 0]), 31].any()
    for d in (0, 2, 5):                     # gene 31 leaves with donor 0; donor 5 has no block (all sums stay)
        rows = np.flatnonzero(donor != d)
        fold = scores.s2(X[rows], block[rows], N_TF)
        fold_edges = graph.top_edges(fold.S, keys, 140, graph.constant_genes(X[rows]))
        direct = n4w.fit(X[rows], block[rows], K_FIT, psi0=model.psi, rotate_to=model.lam)
        assert fold.n_b.size == full.n_b.size - np.isin(full.ids, block[donor == d]).sum()
        names = [st.graph_null("s2", 10, "n3b", g, fold=d) for g in range(199)]
        mean, c2 = swaps.null_mean(fold_edges, N_TF, 100, names, f)
        assert (jk.tri_fold[d, 0], jk.null_mean_fold[d, 0], jk.c2_fold[d, 0]) == (
            graph.stats(fold_edges, N_TF, 100).tri, mean, c2)
        assert jk.fits[K_FIT]["iterations"][d] == direct.info["iterations"]
        assert jk.fits[K_FIT]["n_constant"][d] == direct.info["n_constant"]
        dropped = n4w.drop(model, np.unique(block[donor == d]), K_FIT)          # the fold fit of the block
        np.testing.assert_array_equal(dropped.rho[31], direct.rho[31])          # zeros when the gene has no block
        np.testing.assert_allclose(dropped.lam, direct.lam, atol=1e-7)
        np.testing.assert_allclose(dropped.rho, direct.rho, atol=1e-6)
        for b in range(10):
            F, E = n4.draw(st.n4(K_FIT, b), ctx.n, K_FIT, ctx.p)
            inner = {140: [st.n4cal(K_FIT, b, j, 10) for j in range(20)]}
            rep = n4w.replicate(direct, F, E, N_TF, keys, [140], fold, rows=rows, inner=inner, factor=f)
            assert (jk.rep_tri[K_FIT][b, d, 0], jk.rep_null_mean[K_FIT][b, d, 0]) == (rep.tri[0], rep.null_mean[0])
    t, m = jk.rep_tri[K_FIT][:, :, 0], jk.rep_null_mean[K_FIT][:, :, 0]
    fold = np.log(jk.tri_fold[:, 0] / jk.null_mean_fold[:, 0]) - np.log(t / m).mean(axis=0)
    ref = jackknife.interval(s2.n4.theta_cal[0], fold, np.log(t / m), np.log(tri / mu), 3, 39,
                             graph=(jk.c2_fold[:, 0], 199, np.var(g / g.mean(), ddof=1), 199))
    entry = jk.entries[(K_FIT, "theta_cal", 10)]
    np.testing.assert_allclose(np.array(entry.interval, dtype=float), np.array(ref, dtype=float), rtol=1e-12)
    assert entry.interval.finite and entry.label == labels.label(ref.lower, ref.upper)
    with pytest.raises(ValueError):                                 # a block across two donors
        pipeline.s2_block(X, donor, np.zeros(ctx.n, dtype=np.int64), N_TF, keys, K_FIT, st, B=2, B_fold=2)


# ----------------------------------------------------------------------------
# Closure test
# ----------------------------------------------------------------------------


def test_closure_block_and_fold_fits(ctx):
    X, obs, model = ctx.X, ctx.obs, ctx.res.model
    first = pipeline.closure_block(model, obs)
    np.testing.assert_array_equal(first.triangles, graph.triangles(obs.edges_at(10), N_TF, 100))
    assert len(first.triangles) == obs.stat(10).tri and first.result is None and first.shares is None
    tests = closure.tests(first.triangles, N_TF)
    z = closure.z_values(model.rho, model.lam, model.psi, tests)
    same(first.z, z)
    fisher = closure.fisher_reference(z, 400, K_FIT, tests.given_w)
    same(first.fisher.p, fisher.p)
    f_max, f_ffl, f_failed = closure.calls(tests, fisher.p, len(first.triangles))
    same(first.fisher_p_max, f_max)
    same(first.fisher_shares.share, closure.shares(f_ffl, first.triangles, N_TF, f_failed).share)

    groups = closure.pseudo_donor_groups(f"{T}.groups", 400, 5)
    folds = pipeline.fold_closure(X, groups, model, tests)
    direct = np.array([closure.z_values(m.rho, m.lam, m.psi, tests) for m in (
        n4.fit(X[groups != g], K_FIT, psi0=model.psi, rotate_to=model.lam) for g in range(5))])
    same(folds.z, direct)
    assert folds.z.shape == (5, len(tests.tri)) and (folds.fits["iterations"] > 0).all()
    np.testing.assert_array_equal(folds.groups, np.arange(5))
    res = pipeline.closure_block(model, obs, 10, folds.z, df=4)
    ref = closure.evaluate(z, direct, 4)
    same(res.result.p, ref.p)
    p_max, ffl, failed = closure.calls(tests, ref.p, len(first.triangles))
    same(res.p_max, p_max)
    np.testing.assert_array_equal(res.ffl, ffl)
    same(res.shares.share, closure.shares(ffl, first.triangles, N_TF, failed).share)
    assert (res.D, res.df, res.k, res.n, res.n_failed_tests) == (5, 4, K_FIT, 400, int(ref.failed.sum()))
    donors = pipeline.closure_block(model, obs, 10, ctx.jk.z_folds[K_FIT], ctx.jk.df)      # the donor folds
    same(donors.result.se, closure.jackknife_se(ctx.jk.z_folds[K_FIT]))
    none = pipeline.closure_block(model, obs, 10, folds.z, df=0)                          # no t distribution
    assert none.failed.all() and none.n_failed_tests == len(tests.tri) and none.shares.n_ffl.sum() == 0
    with pytest.raises(ValueError):
        pipeline.closure_block(model, obs, 10, folds.z[:, :-1], df=4)


# ----------------------------------------------------------------------------
# N4+R, score variants
# ----------------------------------------------------------------------------


def test_n4r_block_and_variants_against_their_modules(ctx):
    X, obs, st, model = ctx.X, ctx.obs, ctx.st, ctx.res.model
    r = pipeline.n4r_block(model, obs, st, B=6)
    plan = n4r.prepare(model, N_TF, 140, st, ctx.keys, obs.excluded)
    reps = [n4r.replicate_info(plan, model, b, N_TF, ctx.keys, [140], st) for b in range(6)]
    tri = np.array([rep.tri[0] for rep, _ in reps])
    np.testing.assert_array_equal(r.tri, tri)
    np.testing.assert_array_equal(r.n_floor, [info.n_floor for _, info in reps])
    assert (r.c, r.evaluations, r.pilot_taus, r.target) == (plan.c, plan.evaluations, plan.pilot_taus, plan.target)
    assert r.theta_plus_r == pytest.approx(math.log(obs.stat(10).tri) - math.log(tri.mean()))
    assert tuple(r.p_tri) == pytest.approx(by_hand_p(obs.stat(10).tri, tri)) and r.mean_floor == r.n_floor.mean()
    assert not np.isin(30, r.plan.edges) and (r.K, r.k, r.B, r.nott) == (140, K_FIT, 6, False)
    nott = pipeline.n4r_block(model, obs, st, B=4, nott=True, plan=r.plan)
    ref_plan = n4r.prepare_nott(model, obs.edges_at(10), N_TF, st, plan.c, plan.pool)
    ref = [n4r.replicate(ref_plan, model, b, N_TF, ctx.keys, [140], st, nott=True).tri[0] for b in range(4)]
    np.testing.assert_array_equal(nott.tri, ref)
    assert nott.c == plan.c and nott.plan.nott and (nott.n_tt == 0).all() and np.isnan(nott.accept).all()
    with pytest.raises(ValueError):
        pipeline.n4r_block(model, obs, st, B=2, plan=nott.plan)

    out = pipeline.variant_tests(X, obs, model, st, B=45)
    S = np.abs(copula.resid_corr(model.rho, model.lam, model.psi)[:N_TF])
    for token, matrix in (("fadj", S), ("lw", scores.lw_partial(scores.midranks(X), N_TF, obs.excluded))):
        edges = graph.top_edges(matrix, ctx.keys, 140, obs.excluded)
        np.testing.assert_array_equal(out[token].net.edges, edges)
        names = [st.graph_null(token, 10, "n3b", g) for g in range(45)]
        draws = swaps.null_draws(edges, N_TF, 100, "n3b", names, 100)
        null = out[token].null
        np.testing.assert_array_equal(null.tri, draws.tri)
        assert (null.factor, null.mixed, null.score, null.B) == (100, False, token, 45)
        assert null.tri_obs == graph.stats(edges, N_TF, 100).tri == out[token].net.stats[0].tri
        assert tuple(null.p_tri) == pytest.approx(by_hand_p(null.tri_obs, draws.tri))
    assert not np.array_equal(out["fadj"].net.edges, obs.edges)


# ----------------------------------------------------------------------------
# Non-finite values
# ----------------------------------------------------------------------------


def test_no_triangle_in_a_replicate_gives_not_finite_and_no_exception(ctx):
    X, donor, block, _ = make_dataset(f"{T}.sparse", n=300, p=40, k=0, loaded=0.0)        # independent genes
    donor = np.minimum(donor, 4)
    st = Streams(f"{T}.d1")
    keys = graph.tie_keys(st.tie_key(), 6, 40)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        obs = pipeline.observe(X, 6, keys, (1,))                                # 6 edges among 219 pairs
        nulls = pipeline.graph_tests(obs, st, 1, ("n3b",), B=60)
        res = pipeline.n4_block(X, obs, 0, st, B=12, kappas_inner=(1,), factor=nulls["n3b"].factor,
                                obs_null={1: nulls["n3b"]}, keep=4)
        triangles, tests = pipeline.closure_tests(obs, 1)
        jk = pipeline.jackknife_block(X, donor, obs, res, st, B_fold=4, B_graph=30, tests=tests)
        clo = pipeline.closure_block(res.model, obs, 1, jk.z_folds[0], jk.df)
    assert (res.tri[:, 0] == 0).any() and math.isnan(res.theta_cal[0]) and math.isnan(res.p_cal[0].two)
    for stat in ("theta", "theta_cal"):
        entry = jk.entries[(0, stat, 1)]
        assert not entry.interval.finite and entry.label == labels.NOT_FINITE == entry.label_d1
        assert entry.flag_budget and not entry.flag_mc
    assert len(clo.triangles) == obs.stat(1).tri and (len(triangles) > 0 or np.isnan(clo.shares.share).all())


def test_a_fold_fit_that_fails_gives_a_non_finite_interval(ctx, monkeypatch):
    real = n4.fit

    def fit(X, k, psi0=None, lat=None, rotate_to=None):
        if lat is not None and lat.n == 400 - 80:                               # the fold without donor 2
            raise np.linalg.LinAlgError("no convergence")
        return real(X, k, psi0, lat, rotate_to)

    monkeypatch.setattr(n4, "fit", fit)
    jk = pipeline.jackknife_block(ctx.X, ctx.donor, ctx.obs, ctx.res, ctx.st, kappas=(10,), B_fold=3, B_graph=20,
                                  tests=ctx.tests)
    assert "no convergence" in jk.fits[K_FIT]["error"][2] and jk.fits[K_FIT]["iterations"][2] == -1
    assert [e is None for e in jk.fits[K_FIT]["error"]] == [True, True, False, True, True, True]
    assert np.isnan(jk.rep_tri[K_FIT][:, 2]).all() and np.isfinite(jk.rep_tri[K_FIT][:, [0, 1, 3, 4, 5]]).all()
    assert np.isnan(jk.z_folds[K_FIT][2]).all() and np.isfinite(jk.tri_fold).all()
    for entry in jk.entries.values():
        assert entry.label == labels.NOT_FINITE and math.isnan(entry.theta_fold[2])
    clo = pipeline.closure_block(ctx.res.model, ctx.obs, 10, jk.z_folds[K_FIT], jk.df)
    assert clo.failed.all() and clo.n_failed_tests == len(ctx.tests.tri)
