"""Tests of the N4 replicates, their statistics, the estimates and the PIT pilot (``sagmb.motifs.n4``; keys
``motifs.n4`` (4)-(8), ``motifs.estimands``, ``motifs.jackknife`` for the common random numbers).

* the fit record against the pieces of ``sagmb.motifs.copula``; a fold fit (start Psi, Procrustes rotation);
* latent values against a direct numpy expression, the count of rescaled columns, unit variances, the zero
  fractions of the model, and the correlation of pooled replicates against Lambda Lambda' + Psi;
* PIT ranks against the formula in a loop; exact ranks against ``scipy.stats.rankdata`` on the censored column
  (ties, negative values, blocks of rows); PIT against exact ranks on a clear-cut network;
* common random numbers: one label gives one (F, E), and a fold reads the rows of its cells;
* the replicate statistics against a slow path through ``scores``, ``graph`` and ``swaps``;
* theta, theta^cal and theta^M by hand, and their NaN cases; the PIT pilot (pass, injected bias, the one-zero and
  both-zero rules, its stream labels); the diagnostics against loops and sets.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_motifs_n4.py``
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

from sagmb.common import rng
from sagmb.motifs import copula, graph, n4, scores, swaps
from sagmb.motifs.streams import Streams

N_TF = 8


def make_model(lam, psi, pi, n) -> n4.Model:
    lam = np.asarray(lam, dtype=float)
    return n4.Model(np.eye(len(pi), dtype=np.float32), np.asarray(pi, dtype=float), lam, np.asarray(psi, float),
                    lam.shape[1], n, {})


def clique_model(n=1500, p=30) -> n4.Model:
    """Genes 0-3 (TFs) and 8, 9 load 0.9 on one factor: 14 candidate pairs with latent correlation 0.81 (a
    network of 16 triangles); the other genes are independent."""
    lam = np.zeros((p, 1))
    lam[[0, 1, 2, 3, 8, 9], 0] = 0.9
    pi = np.tile([0.0, 0.3, 0.5, 0.6], p)[:p]
    return make_model(lam, 1 - lam[:, 0] ** 2, pi, n)


def zero_inflate(Z, pi):
    return np.where(Z > ndtri(np.asarray(pi)), np.exp(0.5 * Z), 0.0).astype(np.float32)


# ----------------------------------------------------------------------------
# The fit
# ----------------------------------------------------------------------------


def test_fit_joins_the_copula_steps_and_a_fold_fit_rotates():
    g = rng("test.n4.fit")
    n, p, k = 600, 14, 2
    lam0 = g.uniform(-0.7, 0.7, (p, k))
    X = zero_inflate(g.standard_normal((n, k)) @ lam0.T + g.standard_normal((n, p)) * np.sqrt(1 - (lam0 ** 2).sum(1)),
                     g.uniform(0.1, 0.7, p))
    lat = copula.latent(X)
    fac = copula.factor(lat.rho, k)
    model = n4.fit(X, k)
    np.testing.assert_array_equal(model.rho, lat.rho)
    np.testing.assert_array_equal(model.pi, copula.zero_fractions(X))
    np.testing.assert_allclose(model.lam, fac.lam, atol=1e-12)
    np.testing.assert_allclose(model.psi, fac.psi, atol=1e-12)
    assert (model.k, model.n) == (k, n)
    assert model.info == {"iterations": fac.iterations, "converged": fac.converged, "n_heywood": fac.n_heywood,
                          "n_nonpositive": fac.n_nonpositive, "n_pi_clipped": 0, "n_constant": 0, "n_lower_clip": 0,
                          "n_scaled": 0}
    shared = n4.fit(None, k, lat=lat)                                   # fits at several k share the latent step
    np.testing.assert_array_equal(shared.lam, model.lam)
    assert n4.fit(None, 0, lat=lat).lam.shape == (p, 0)
    rows = np.arange(n) % 5 != 0                                        # a fold: start Psi and rotation
    fold = n4.fit(X[rows], k, psi0=model.psi, rotate_to=model.lam)
    fac_f = copula.factor(copula.latent(X[rows]).rho, k, model.psi)
    np.testing.assert_allclose(fold.lam, copula.procrustes(fac_f.lam, model.lam), atol=1e-10)
    np.testing.assert_allclose((fold.lam ** 2).sum(1), (fac_f.lam ** 2).sum(1), atol=1e-10)
    assert np.abs(fold.lam - model.lam).max() < np.abs(fac_f.lam - model.lam).max() + 1e-12
    assert fold.n == rows.sum() and fold.info["iterations"] == fac_f.iterations


def test_fit_info_counts_the_lower_clip_and_rescaled_columns():
    p = 6
    rho = np.eye(p, dtype=np.float32)
    for i, j in ((0, 1), (0, 4), (2, 5)):
        rho[i, j] = rho[j, i] = -copula.RHO_CLIP
    rho[1, 3] = rho[3, 1] = -0.5
    lat = copula.Latent(rho, np.full(p, 0.5), 100, 2, 1)
    lam = np.zeros((p, 1))
    lam[:3, 0] = [1.1, 0.999, 0.5]                                     # two Heywood genes: scale above 1
    psi = np.clip(1 - lam[:, 0] ** 2, copula.PSI_FLOOR, 1)
    info = n4.fit_info(lat, copula.Factors(lam, psi, 1, 7, False, 2, 0), lam)
    assert info == {"iterations": 7, "converged": False, "n_heywood": 2, "n_nonpositive": 0, "n_pi_clipped": 2,
                    "n_constant": 1, "n_lower_clip": 3, "n_scaled": 2}
    s, n_scaled = n4.column_scale(lam, psi)
    np.testing.assert_allclose(s[:3], np.sqrt([1.21 + 0.005, 0.999 ** 2 + 0.005, 1.0]))
    assert n_scaled == 2


# ----------------------------------------------------------------------------
# Draws and latent values
# ----------------------------------------------------------------------------


def test_draw_is_one_stream_f_first_and_rows_select_the_cells_of_a_fold():
    n, k, p = 40, 3, 7
    F, E = n4.draw("test.n4.draw", n, k, p)
    g = rng("test.n4.draw")
    np.testing.assert_array_equal(F, g.standard_normal((n, k), dtype=np.float32))
    np.testing.assert_array_equal(E, g.standard_normal((n, p), dtype=np.float32))
    assert F.dtype == E.dtype == np.float32
    F2, E2 = n4.draw("test.n4.draw", n, k, p)                           # the same label: the same draw
    np.testing.assert_array_equal(F, F2), np.testing.assert_array_equal(E, E2)
    assert not np.array_equal(E, n4.draw("test.n4.draw2", n, k, p)[1])
    lam = rng("test.n4.lam").uniform(-0.5, 0.5, (p, k))
    full = make_model(lam, 1 - (lam ** 2).sum(1), np.full(p, 0.4), n)
    fold = make_model(0.9 * lam, 1 - 0.81 * (lam ** 2).sum(1), np.full(p, 0.3), n - 10)      # its own fit
    rows = np.setdiff1d(np.arange(n), np.arange(5, 15))
    Z_fold, _ = n4.latent_values(fold, F, E, rows)
    np.testing.assert_array_equal(Z_fold, n4.latent_values(fold, F[rows], E[rows])[0])
    np.testing.assert_array_equal(Z_fold, n4.latent_values(fold, F, E, np.isin(np.arange(n), rows))[0])
    np.testing.assert_allclose(Z_fold, F[rows] @ (0.9 * lam).T + E[rows] * np.sqrt(fold.psi), atol=2e-6)
    V, info = n4.rank_values(fold, F, E, rows, "exact")
    np.testing.assert_array_equal(V, n4.rank_latent(Z_fold, fold.pi, "exact")[0])
    np.testing.assert_array_equal(n4.latent_values(full, F, E)[0][rows], n4.latent_values(full, F, E, rows)[0])
    with pytest.raises(ValueError):
        n4.latent_values(full, F, E, np.array([0, n]))
    with pytest.raises(ValueError):
        n4.latent_values(full, F[:, :2], E)


def test_latent_values_direct_expression_scaled_columns_and_zero_factors():
    g = rng("test.n4.latent")
    n, p, k = 25, 9, 2
    lam = g.uniform(-0.6, 0.6, (p, k))
    lam[0] = [1.0, 0.5]                                                # Heywood: ||lam||^2 = 1.25, psi = 0.005
    lam[4] = [0.0, 1.02]
    psi = np.clip(1 - (lam ** 2).sum(1), copula.PSI_FLOOR, 1)
    model = make_model(lam, psi, np.full(p, 0.5), n)
    F, U = n4.draw("test.n4.latent.draw", n, k, p)
    Z, n_scaled = n4.latent_values(model, F, U)
    s = np.sqrt((lam ** 2).sum(1) + psi)
    direct = (F.astype(float) @ lam.T + U.astype(float) * np.sqrt(psi)) / s
    assert Z.dtype == np.float32 and Z.shape == (n, p) and n_scaled == 2
    np.testing.assert_allclose(Z, direct, atol=3e-6)
    np.testing.assert_allclose(s[[0, 4]], [math.sqrt(1.255), math.sqrt(1.0404 + 0.005)])
    zero = make_model(np.zeros((p, 0)), np.ones(p), np.full(p, 0.5), n)       # k = 0: independent margins
    F0, U0 = n4.draw("test.n4.latent.k0", n, 0, p)
    Z0, n0 = n4.latent_values(zero, F0, U0)
    np.testing.assert_array_equal(Z0, U0)
    assert n0 == 0 and F0.shape == (n, 0)


def test_replicate_columns_have_unit_variance_and_the_zero_fractions_of_the_model():
    g = rng("test.n4.margins")
    n, p, k = 20000, 12, 2
    lam = g.uniform(-0.65, 0.65, (p, k))
    lam[3] = [0.9, 0.8]                                                # a rescaled column
    psi = np.clip(1 - (lam ** 2).sum(1), copula.PSI_FLOOR, 1)
    pi = np.array([0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.2, 0.4, 0.6, 0.8, 1.0])
    model = make_model(lam, psi, pi, n)
    F, E = n4.draw("test.n4.margins.draw", n, k, p)
    Z, n_scaled = n4.latent_values(model, F, E)
    assert n_scaled == 1
    np.testing.assert_allclose(Z.var(axis=0), 1.0, atol=5 * math.sqrt(2 / n))
    np.testing.assert_allclose(Z.mean(axis=0), 0.0, atol=5 / math.sqrt(n))
    for kind in n4.RANKS:
        V, excluded = n4.rank_latent(Z, pi, kind)
        zero = np.isclose(V, V.min(axis=0))                             # the zero block is the lowest rank value
        share = np.where(pi > 0, zero.mean(axis=0), 0.0)
        np.testing.assert_allclose(share, pi, atol=5 * 0.5 / math.sqrt(n))
        np.testing.assert_array_equal(excluded, pi == 1.0)


def test_pooled_replicates_have_the_latent_correlation_of_the_fitted_model():
    g = rng("test.n4.pooled")
    n, p, k = 2500, 16, 2
    lam0 = np.zeros((p, k))
    lam0[:8, 0] = g.uniform(0.4, 0.8, 8)
    lam0[6:, 1] = g.uniform(-0.7, 0.7, p - 6)
    lam0[6:8] *= 0.7
    psi0 = 1 - (lam0 ** 2).sum(1)
    X = zero_inflate(g.standard_normal((n, k)) @ lam0.T + g.standard_normal((n, p)) * np.sqrt(psi0),
                     g.uniform(0.0, 0.6, p))
    model = n4.fit(X, k)
    Z = np.concatenate([n4.latent_values(model, *n4.draw(f"test.n4.pooled.rep{b}", n, k, p))[0] for b in range(6)])
    s = np.sqrt((model.lam ** 2).sum(1) + model.psi)
    implied = (model.lam @ model.lam.T + np.diag(model.psi)) / np.outer(s, s)
    np.testing.assert_allclose(np.corrcoef(Z.T), implied, atol=5 / math.sqrt(len(Z)))
    truth = lam0 @ lam0.T + np.diag(psi0)                               # the fit itself: within its sampling error
    assert np.abs(np.corrcoef(Z.T) - truth).max() < 0.1


# ----------------------------------------------------------------------------
# Ranks
# ----------------------------------------------------------------------------


def small_latent(n=60, p=7):
    g = rng("test.n4.ranks")
    Z = g.standard_normal((n, p)).astype(np.float32)
    Z[:10, 2] = Z[10:20, 2]                                             # ties above the zero block
    Z[0, 3], Z[1, 3], Z[2, 3] = 0.0, -0.0, np.float32(-1e-30)
    pi = np.array([0.0, 0.25, 0.5, 0.2, 0.95, 1.0, 0.7])
    return Z, pi


def test_pit_ranks_follow_the_formula():
    Z, pi = small_latent()
    n, p = Z.shape
    V, excluded = n4.rank_latent(Z, pi)
    assert V.dtype == np.float32
    for j in range(p):
        q = ndtri(pi[j])
        zeros = [i for i in range(n) if Z[i, j] <= q]
        for i in range(n):
            want = (len(zeros) + 1) / 2 if i in zeros else (n + 1) * ndtr(float(Z[i, j]))
            assert V[i, j] == pytest.approx(want, rel=1e-6)
        assert excluded[j] == (n - len(zeros) < 5)
    assert not excluded[0] and excluded[5] and (V[:, 5] == (n + 1) / 2).all()
    half = n4.rank_latent(Z[:30], pi)[0]                                # n is the number of rows of the replicate
    above = Z[:30, 0] > -np.inf
    np.testing.assert_allclose(half[above, 0], 31 * ndtr(Z[:30, 0].astype(float)), rtol=1e-6)
    with pytest.raises(ValueError):
        n4.rank_latent(Z, pi, "midrank")
    with pytest.raises(ValueError):
        n4.rank_latent(Z, pi[:-1])


def censored_ranks(z, q):
    """Midranks of a column whose cells at or below q are one tie block below every other cell."""
    return rankdata(np.where(z.astype(float) > q, z.astype(float), -np.inf), method="average")


def test_exact_ranks_are_the_midranks_of_the_censored_column():
    Z, pi = small_latent()
    n, p = Z.shape
    V, excluded = n4.rank_latent(Z, pi, "exact")
    for j in range(p):
        np.testing.assert_array_equal(V[:, j], censored_ranks(Z[:, j], ndtri(pi[j])))
    np.testing.assert_array_equal(excluded, [False, False, False, False, (Z[:, 4] > ndtri(0.95)).sum() < 5, True,
                                             False])
    assert V[0, 3] == V[1, 3] > V[2, 3]                                 # 0.0 and -0.0 tie, above a negative value
    assert len(set(V[:20, 2])) <= 11                                    # the ties of gene 2 share their mean rank
    starts = np.array([0, 12, 12, 37, n])                               # blocks of rows with their own thresholds
    q = ndtri(rng("test.n4.blocks").uniform(0.05, 0.9, (4, p)))
    use = rng("test.n4.use").random((4, p)) < 0.8
    Vb, nz = n4.rank_blocks(Z, q, starts, use)
    for b in range(4):
        rows = slice(starts[b], starts[b + 1])
        for j in range(p):
            assert nz[b, j] == (Z[rows, j] > q[b, j]).sum()
            want = censored_ranks(Z[rows, j], q[b, j]) if use[b, j] else np.zeros(starts[b + 1] - starts[b])
            np.testing.assert_array_equal(Vb[rows, j], want)
    with pytest.raises(ValueError):
        n4.rank_blocks(Z, q, starts[:-1], use)


def test_pit_and_exact_ranks_agree_on_a_clear_cut_network():
    model = clique_model()
    p = len(model.pi)
    keys = graph.tie_keys("test.n4.clique.keys", N_TF, p)
    F, E = n4.draw("test.n4.clique.draw", model.n, 1, p)
    Z, _ = n4.latent_values(model, F, E)
    nets = {}
    for kind in n4.RANKS:
        V, excluded = n4.rank_latent(Z, model.pi, kind)
        S = n4.s1_values(V, excluded, N_TF)
        nets[kind] = (S, {tuple(e) for e in graph.top_edges(S, keys, 14, excluded)})
        rep = n4.rep_stats(V, excluded, N_TF, keys, [14])
        assert (rep.tri[0], rep.m[0], rep.n_const) == (16, 6, 0)
    assert np.abs(nets["pit"][0] - nets["exact"][0]).max() < 0.03
    assert nets["pit"][1] == nets["exact"][1] == {(a, b) for a in range(4) for b in (0, 1, 2, 3, 8, 9) if a < b}


# ----------------------------------------------------------------------------
# Replicate statistics
# ----------------------------------------------------------------------------


def test_rep_stats_against_scores_graph_and_swaps():
    g = rng("test.n4.stats")
    n, p, k = 500, 40, 2
    lam = np.zeros((p, k))
    lam[:20, 0] = g.uniform(0.5, 0.8, 20)
    lam[10:32, 1] = g.uniform(0.4, 0.6, 22)
    lam[10:20] *= 0.7
    pi = g.uniform(0.0, 0.7, p)
    pi[[5, 30]] = 0.995                                                 # constant genes of most replicates
    model = make_model(lam, 1 - (lam ** 2).sum(1), pi, n)
    st = Streams("test.n4.stats.ds")
    keys = graph.tie_keys(st.tie_key(), N_TF, p)
    Ks = [graph.budget(5, N_TF), graph.budget(10, N_TF), graph.budget(2.5, N_TF)]
    inner = n4.inner_labels(st, k, 3, (10, 2.5), N_TF, n_inner=6)
    assert sorted(inner) == [20, 80] and inner[80][5] == "test.n4.stats.ds.n4cal.k02.rep0003.deg05.kap100"
    F, E = n4.draw(st.n4(k, 3), n, k, p)
    rep = n4.replicate(model, F, E, N_TF, keys, Ks, ranks="exact", inner=inner, factor=30)
    V, info = n4.rank_values(model, F, E, None, "exact")
    excluded = info["excluded"]
    assert excluded[5] and excluded[30] and rep.n_const == info["n_const"] == excluded.sum() >= 2
    S = np.abs(scores.corr_block(V, N_TF))
    assert np.abs(S - np.abs(np.corrcoef(V.T)[:N_TF])).max() < 1e-5
    S[:, excluded] = 0
    edges = graph.top_edges(S, keys, max(Ks), excluded)
    assert not np.isin(edges, np.flatnonzero(excluded)).any()
    for i, K in enumerate(Ks):
        stats = graph.stats(edges[:K], N_TF, p)
        assert (rep.tri[i], rep.m[i]) == (stats.tri, stats.m)
        if K in inner:
            tri = swaps.null_draws(edges[:K], N_TF, p, "n3b", inner[K], 30).tri
            assert rep.null_mean[i] == pytest.approx(tri.mean())
            assert rep.null_c2[i] == pytest.approx(tri.var(ddof=1) / tri.mean() ** 2)
        else:
            assert math.isnan(rep.null_mean[i]) and math.isnan(rep.null_c2[i])
    assert rep.tri[1] > 0 and rep.tri.dtype == np.int64
    plain = n4.rep_stats(V, excluded, N_TF, keys, Ks)
    np.testing.assert_array_equal(plain.tri, rep.tri)
    assert np.isnan(plain.null_mean).all()
    rows = np.arange(n) % 4 != 1                                        # a fold: the rows of its cells
    np.testing.assert_array_equal(n4.replicate(model, F, E, N_TF, keys, Ks, rows=rows).tri,
                                  n4.replicate(model, F[rows], E[rows], N_TF, keys, Ks).tri)
    with pytest.raises(ValueError):
        n4.rep_stats(V, excluded, N_TF, keys, Ks, {7: ["a"]})


# ----------------------------------------------------------------------------
# Estimates
# ----------------------------------------------------------------------------


def test_theta_theta_cal_theta_m_by_hand_and_nan_cases():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert n4.theta(20, [5, 15]) == pytest.approx(math.log(2))
        assert n4.theta_m(3, [1, 2, 3]) == pytest.approx(math.log(3 / 2))
        assert n4.theta_cal(8, 4, [2, 4], [1, 4]) == pytest.approx(0.5 * math.log(2))
        want = math.log(30 / 12.5) - np.mean([math.log(9 / 6.0), math.log(14 / 7.5), math.log(11 / 5.5)])
        assert n4.theta_cal(30, 12.5, [9, 14, 11], [6.0, 7.5, 5.5]) == pytest.approx(want)
        both = n4.theta([20, 6], np.array([[5, 2], [15, 4]]))           # one column per budget
        np.testing.assert_allclose(both, [math.log(2), math.log(2)])
        cal = n4.theta_cal([8, 0], [4, 1], np.array([[2, 3], [4, 3]]), np.array([[1.0, 2], [4, 2]]))
        assert cal[0] == pytest.approx(0.5 * math.log(2)) and math.isnan(cal[1])
        for bad in (n4.theta(0, [5, 15]), n4.theta(20, [0, 0]), n4.theta(20, [5, np.nan]), n4.theta(20, []),
                    n4.theta(np.inf, [5, 15]), n4.theta(20, [5, np.inf]), n4.theta_m(0, [1, 2]),
                    n4.theta_cal(8, 0, [2, 4], [1, 4]), n4.theta_cal(8, 4, [0, 4], [1, 4]),
                    n4.theta_cal(8, 4, [2, 4], [0, 4]), n4.theta_cal(8, 4, [2, 4], [np.nan, 4]),
                    n4.theta_cal(0, 4, [2, 4], [1, 4]), n4.theta_cal(8, 4, [], [])):
            assert isinstance(bad, float) and math.isnan(bad)
        assert n4.theta(20, [0, 40]) == pytest.approx(0.0)              # a zero replicate count is no failure here


# ----------------------------------------------------------------------------
# The PIT pilot
# ----------------------------------------------------------------------------


def test_pilot_d_rules():
    d, one_zero = n4.pilot_d([10, 0, 0, 7], [5, 0, 3, 0])
    assert d[0] == pytest.approx(math.log(2)) and d[1] == 0.0 and math.isnan(d[2]) and math.isnan(d[3])
    np.testing.assert_array_equal(one_zero, [False, False, True, True])
    assert n4.PILOT_BOUND == pytest.approx(math.log(1.10) / 10) and abs(n4.PILOT_BOUND - 0.0095) < 5e-5


def test_pit_pilot_passes_fails_on_a_bias_and_applies_the_zero_rules():
    model = clique_model(n=1200)
    p = len(model.pi)
    st = Streams("test.n4.pilot.ds")
    keys = graph.tie_keys(st.tie_key(), N_TF, p)
    pilot = n4.pit_pilot({1: model}, st, N_TF, keys, [14], J=6)
    row = pilot.rows[0]
    assert pilot.use_pit and len(pilot.rows) == 1 and row["passed"]
    assert (row["k"], row["K"], row["J"], row["n_one_zero"]) == (1, 14, 6, 0)
    assert row["mean"] == row["sd"] == row["lower"] == row["upper"] == 0.0
    assert row["tri_pit"] == row["tri_exact"] == 16 and row["m_pit"] == row["m_exact"] == 6

    def biased(Z, pi, kind):                 # the PIT ranks lose gene 9 of the clique: 10 triangles instead of 16
        if kind == "pit":
            Z = Z.copy()
            Z[:, 9] = Z[::-1, 20]
        return n4.rank_latent(Z, pi, kind)

    bad = n4.pit_pilot({1: model}, st, N_TF, keys, [14], J=6, rank=biased)
    row = bad.rows[0]
    assert not bad.use_pit and not row["passed"] and row["n_one_zero"] == 0
    assert row["mean"] == pytest.approx(math.log(10 / 16), abs=0.1) and row["upper"] < -n4.PILOT_BOUND
    assert row["m_mean"] == pytest.approx(0.0, abs=0.05)                # M (6 TF-TF edges) is not in the criterion

    def star(Z, pi, kind):                   # the PIT ranks of a star: TF 0 with 14 non-TF genes, no triangle
        if kind == "pit":
            Z = np.stack([np.roll(Z[:, j], 37 * (j + 1)) for j in range(Z.shape[1])], axis=1)      # independent
            Z[:, 8:22] = 0.95 * Z[:, [0]] + math.sqrt(1 - 0.95 ** 2) * Z[:, 8:22]
        return n4.rank_latent(Z, pi, kind)

    one = n4.pit_pilot({1: model}, st, N_TF, keys, [14, 2], J=4, rank=star)
    by_K = {r["K"]: r for r in one.rows}
    assert not one.use_pit and by_K[14]["n_one_zero"] == 4 and not by_K[14]["passed"]
    assert math.isnan(by_K[14]["mean"]) and by_K[14]["tri_pit"] == 0 and by_K[14]["tri_exact"] == 16
    assert by_K[14]["m_pit"] == 0 and by_K[14]["m_n_one_zero"] == 4
    assert by_K[2]["passed"] and by_K[2]["mean"] == 0.0                 # two edges: both counts 0 in every draw
    assert by_K[2]["tri_pit"] == by_K[2]["tri_exact"] == 0 and by_K[2]["n_one_zero"] == 0


def test_pit_pilot_draws_from_its_own_stream():
    g = rng("test.n4.pilot2")
    n, p, k = 300, 24, 2
    lam = g.uniform(-0.7, 0.7, (p, k))
    model = make_model(lam, 1 - (lam ** 2).sum(1), g.uniform(0, 0.6, p), n)
    st = Streams("immune", app=True)
    keys = graph.tie_keys(st.tie_key(), N_TF, p)
    pilot = n4.pit_pilot({k: model}, st, N_TF, keys, [40, 20], J=1)
    F, E = n4.draw("motifs.pit_pilot.immune.k02.00", n, k, p)
    for kind in n4.RANKS:
        rep = n4.replicate(model, F, E, N_TF, keys, [40, 20], ranks=kind)
        assert [r[f"tri_{kind}"] for r in pilot.rows] == list(rep.tri)
        assert [r[f"m_{kind}"] for r in pilot.rows] == list(rep.m)
    assert not pilot.use_pit and all(math.isnan(r["sd"]) for r in pilot.rows)      # one draw has no interval
    with pytest.raises(ValueError):
        n4.pit_pilot({3: model}, st, N_TF, keys, [20], J=1)


# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------


def test_diagnostics_against_loops_and_sets():
    x = np.array([3.0, 0.0, 7.0, 1.0, 1.0])
    want = sum(abs(a - b) for a in x for b in x) / (2 * len(x) * x.sum())
    assert n4.gini(x) == pytest.approx(want) and n4.gini(np.full(4, 2.0)) == pytest.approx(0.0)
    assert math.isnan(n4.gini(np.zeros(3)))
    model = clique_model(n=800)
    p = len(model.pi)
    keys = graph.tie_keys("test.n4.diag.keys", N_TF, p)
    Ks = [30, 14]
    reps, diags = [], []
    obs_edges = None
    for b in range(3):
        F, E = n4.draw(f"test.n4.diag.rep{b}", model.n, 1, p)
        rep, dg = n4.replicate_diag(model, F, E, N_TF, keys, Ks, obs_edges)
        np.testing.assert_array_equal(rep.tri, n4.replicate(model, F, E, N_TF, keys, Ks).tri)
        V, info = n4.rank_values(model, F, E)
        S = n4.s1_values(V, info["excluded"], N_TF)
        edges = graph.top_edges(S, keys, 30, info["excluded"])
        obs_edges = edges if obs_edges is None else obs_edges
        pairs = np.sort(np.array([S[a, c] for a in range(N_TF) for c in range(a + 1, p)], dtype=float))[::-1]
        np.testing.assert_allclose(dg.tau, [pairs[29], pairs[13]])
        np.testing.assert_allclose(dg.top, pairs[:30])
        np.testing.assert_allclose(dg.q_all, np.quantile(pairs, n4.QQ_PROBS))
        for i, K in enumerate(Ks):
            np.testing.assert_array_equal(dg.tf_degree[i], np.bincount(edges[:K].ravel(), minlength=p)[:N_TF])
            assert dg.gini[i] == pytest.approx(n4.gini(dg.tf_degree[i]))
            if b:
                a, c = {tuple(e) for e in edges[:K]}, {tuple(e) for e in obs_edges[:K]}
                assert dg.jaccard[i] == pytest.approx(len(a & c) / len(a | c))
        reps.append(rep), diags.append(dg)
    assert np.isnan(diags[0].jaccard).all() and diags[1].jaccard[1] == 1.0     # the clique is in every replicate
    out = n4.adequacy(diags[0], diags[1:])
    np.testing.assert_allclose(out["tau"][1], np.mean([d.tau for d in diags[1:]], axis=0))
    assert out["degree_spearman"].shape == (2,) and out["degree_spearman"][1] == pytest.approx(1.0)
    assert out["qq_top"][0].shape == out["qq_top"][1].shape == (30,) and out["jaccard"][1] == 1.0
    np.testing.assert_allclose(out["gini"][0], diags[0].gini)
