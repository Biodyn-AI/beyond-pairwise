"""Tests of ``sagmb.sim.assoc.armh`` (arm H of ``sim.assoc_dgp``: the generator, its calibration, its truths).

All on made-up structures (``inputs.synthetic``): a small one for the references that loop over edges, and one of
3,000 edges for the Monte Carlo checks.  References, each independent of the module:

* the draw order: every array of a replicate is rebuilt in plain loops from the raw normal draws of the stream,
  taken in the documented order (:func:`reference_draw`), with the chi-square quantile from ``scipy.stats``;
* L and M of a half against sums over the donors of the half, a donor with copies written out as repeated
  donors (:func:`reference_lm`); C against ``score_c.model_scores`` called with variances computed here;
* laws by Monte Carlo over a handful of replicates: the correlation of the latent Gaussians, the mean and the law
  of T^C, the correlation of r0 with T^M, the variances of the donor-level errors of a half, the sign-error rate
  of L against its normal probability, the mean of C against T^C;
* the calibration: the achieved mean reliabilities are recomputed through :func:`armh.draw`,
  :func:`armh.half_scores` and the estimator on the calibration streams; a target that cannot be reached is
  reported and nothing is tuned;
* the truths: one draw recomputed with ``scipy.stats.rankdata``, and their values at rho = 0 and 0.2.

The Monte Carlo checks use fixed streams, so their outcome is fixed; their limits are 4 standard errors.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from sagmb.assoc import estimator as est
from sagmb.assoc import score_c
from sagmb.assoc import splits as sp
from sagmb.common import rng
from sagmb.sim.assoc import armh
from sagmb.sim.assoc import design as grid
from sagmb.sim.assoc import inputs


@pytest.fixture(scope="module")
def small():
    return inputs.synthetic(seed=5, n_tf=10, n_target=30, n_edges=90)


@pytest.fixture(scope="module")
def big():
    return inputs.synthetic(seed=11, n_tf=60, n_target=400, n_edges=3000)


def halves_with_copies(g, D, H):
    """Multiplicities 0 to 3, every half with at least 3 donors."""
    V = g.integers(0, 4, size=(D, H)) * (g.random((D, H)) < 0.6)
    for h in range(H):
        V[g.choice(D, size=3, replace=False), h] += 1
    return V.astype(np.int64)


def z_mean(x):
    """Mean and its standard error over the first axis."""
    x = np.asarray(x, dtype=float)
    return x.mean(axis=0), x.std(axis=0, ddof=1) / math.sqrt(len(x))


# ----------------------------------------------------------------------------
# References written for the tests
# ----------------------------------------------------------------------------


def reference_draw(s, rho, g):
    """A replicate rebuilt from the raw draws of ``g`` in the documented order, in plain loops."""
    n, D, S = s.n, s.D, s.elig.shape[1]
    alpha, beta, gamma = g.standard_normal((s.n_T, 3)), g.standard_normal((s.n_G, 3)), g.standard_normal((n, 3))
    states = [(e, k) for e in range(n) for k in range(S) if s.elig[e, k].any()]
    a = g.standard_normal(len(states))
    z = g.standard_normal(n)
    rows = [(e, k, j) for e in range(n) for k in range(S) for j in range(D) if s.elig[e, k, j]]
    b, u, eps = g.standard_normal((n, D)), g.standard_normal(len(rows)), g.standard_normal(len(rows))
    raw = [(g.standard_normal((s.n_T, D)), g.standard_normal((s.n_G, D)), g.standard_normal((n, D)))
           for _ in range(3)]                                          # epsilon^L, xi, epsilon^M

    l32 = rho * (1 - rho) / math.sqrt(1 - rho ** 2)                    # the Cholesky factor, written out
    l33 = math.sqrt(1 - rho ** 2 - l32 ** 2)
    G = np.empty((n, 3))
    for e in range(n):
        x = math.sqrt(0.2) * alpha[s.tf[e]] + math.sqrt(0.1) * beta[s.tg[e]] + math.sqrt(0.7) * gamma[e]
        G[e] = x[0], rho * x[0] + math.sqrt(1 - rho ** 2) * x[1], rho * x[0] + l32 * x[1] + l33 * x[2]
    K = np.array([sum(1 for ee, _ in states if ee == e) for e in range(n)])
    T_C = 0.01 * stats.chi2.ppf(stats.norm.cdf(G[:, 0]), K - 1) / (K - 1)
    mu = np.zeros((n, S))
    i = 0
    for e in range(n):
        ks = [k for ee, k in states if ee == e]
        x = a[i:i + len(ks)] - a[i:i + len(ks)].mean()
        mu[e, ks] = math.sqrt(T_C[e]) * x * math.sqrt((len(ks) - 1) / np.sum(x * x))
        i += len(ks)
    noise = np.array([math.sqrt(0.005) * b[e, j] + math.sqrt(0.005) * u[r]
                      + eps[r] / math.sqrt(max(s.n_jk[j, k] - 3, 1)) for r, (e, k, j) in enumerate(rows)])
    E = [np.array([[math.sqrt(s.w[j]) * (math.sqrt(0.2) * ta[s.tf[e], j] + math.sqrt(0.1) * tb[s.tg[e], j]
                                         + math.sqrt(0.7) * te[e, j]) for j in range(D)] for e in range(n)])
         for ta, tb, te in raw]
    r0 = 0.1 + 0.1 * (0.5 * G[:, 2] + math.sqrt(0.75) * z)
    return dict(G=G, T_C=T_C, T_L=0.1 + 0.1 * G[:, 1], T_M=G[:, 2], mu=mu, noise=noise, r0=r0, rows=rows,
                E_L=E[0], E_xi=E[1], E_M=E[2])


def reference_lm(d, V, sigma_L, sigma_M):
    """L and M of every edge and half from sums over the donors of the half, each copy a donor of its own."""
    s = d.structure
    L, M = np.empty((s.n, V.shape[1])), np.empty((s.n, V.shape[1]))
    for h in range(V.shape[1]):
        donors = np.repeat(np.arange(s.D), V[:, h])
        for e in range(s.n):
            mean = [float(np.sum(s.w[donors] * (E[e, donors] / s.w[donors])) / np.sum(s.w[donors]))
                    for E in (d.E_L, d.E_xi, d.E_M)]
            eps_l, xi = mean[0] / math.sqrt(2), mean[1] / math.sqrt(2)
            sign = 1.0 if d.r0[e] + 0.05 * xi >= 0 else -1.0
            L[e, h] = sign * ((1.0 if d.r0[e] >= 0 else -1.0) * d.T_L[e] + sigma_L * eps_l)
            M[e, h] = d.T_M[e] + sigma_M * mean[2]
    return L, M


# ----------------------------------------------------------------------------
# One replicate
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("rho", [0.0, 0.2])
def test_draw_follows_the_documented_order(small, rho):
    s = small.main
    g = rng(f"test.sim.assoc.armh.order.{rho}")
    d = armh.draw(armh.Params(rho, 2.5, 0.07, 0.9), s, g)
    g2 = rng(f"test.sim.assoc.armh.order.{rho}")
    want = reference_draw(s, rho, g2)
    assert g.standard_normal() == g2.standard_normal()                 # the same number of draws was taken
    for name in ("G", "T_C", "T_L", "T_M", "mu", "noise", "r0", "E_L", "E_xi", "E_M"):
        assert np.allclose(getattr(d, name), want[name], rtol=1e-10, atol=1e-13), name
    rows = d.layout.rows
    assert [tuple(r) for r in zip(rows.edge, rows.state, rows.donor)] == want["rows"]
    assert np.allclose(d.mu_rows, want["mu"][rows.edge, rows.state], rtol=1e-10, atol=1e-13)
    assert np.array_equal(d.base_L, np.where(d.r0 >= 0, 1.0, -1.0) * d.T_L)
    assert np.allclose(d.zeta(), d.mu_rows + math.sqrt(2.5) * d.noise) and np.array_equal(d.zeta(0.0), d.mu_rows)
    assert d.params == armh.Params(rho, 2.5, 0.07, 0.9)
    # only rho enters the draws
    again = armh.draw(armh.Params(rho), s, rng(f"test.sim.assoc.armh.order.{rho}"))
    assert np.array_equal(again.noise, d.noise) and np.array_equal(again.E_xi, d.E_xi)


def test_between_state_variance_of_the_state_means_is_t_c(big):
    s = big.main
    d = armh.draw(armh.Params(0.2), s, rng("test.sim.assoc.armh.mu"))
    eligible = s.elig.any(axis=2)
    assert np.array_equal(d.mu != 0, eligible)                         # a mean per eligible state, 0 elsewhere
    assert np.abs(d.mu.sum(axis=1)).max() < 1e-14                      # centred over the eligible states
    between = (d.mu ** 2).sum(axis=1) / (s.K - 1)
    assert np.allclose(between, d.T_C, rtol=1e-12, atol=0)
    e = int(np.argmax(s.K))
    assert np.var(d.mu[e, eligible[e]], ddof=1) == pytest.approx(d.T_C[e], rel=1e-12)
    assert d.T_C.min() > 0


def test_population_c_is_the_chi_square_quantile():
    g = np.linspace(-6.0, 6.0, 241)
    for K in range(2, 11):
        got = armh.population_c(g, K) * (K - 1) / 0.01
        low = g <= 0
        assert np.allclose(got[low], stats.chi2.ppf(stats.norm.cdf(g[low]), K - 1), rtol=1e-9, atol=1e-300)
        assert np.allclose(got[~low], stats.chi2.isf(stats.norm.sf(g[~low]), K - 1), rtol=1e-9)
        assert np.all(np.diff(got) > 0)                                # increasing in g
    # the law and the mean over independent standard normals: 0.01 chi2_(K-1) / (K - 1), mean 0.01
    x = rng("test.sim.assoc.armh.population_c").standard_normal((9, 40_000))
    for i, K in enumerate(range(2, 11)):
        t = armh.population_c(x[i], K)
        assert abs(t.mean() - 0.01) < 4 * 0.01 * math.sqrt(2 / (K - 1)) / math.sqrt(x.shape[1])
        assert stats.kstest(t * (K - 1) / 0.01, stats.chi2(K - 1).cdf).pvalue > 1e-3
    # K per edge
    K = np.array([2, 5, 10])
    assert np.allclose(armh.population_c(np.array([0.3, -1.0, 2.0]), K),
                       [armh.population_c(v, k) for v, k in zip((0.3, -1.0, 2.0), K)])
    with pytest.raises(ValueError):
        armh.population_c(g, 1)


def test_mixing_is_the_square_root_of_the_common_correlation():
    assert np.array_equal(armh.mixing(0), np.eye(3))
    for rho in (0.2, 0.5, -0.3):
        A = armh.mixing(rho)
        assert np.allclose(A @ A.T, np.full((3, 3), rho) + (1 - rho) * np.eye(3)) and np.allclose(A, np.tril(A))
    with pytest.raises(ValueError):
        armh.mixing(1.0)


def test_latent_gaussians_and_r0_have_their_laws(big):
    """corr(G^X, G^Y) = rho for each two of the three, unit variances, corr(r0, T^M) = 0.5, E r0 = E T^L = 0.1;
    means over 30 replicates, within 4 standard errors."""
    s = big.main
    for rho in (0.0, 0.2):
        g = rng(f"test.sim.assoc.armh.latent.{rho}")
        stat = []
        for _ in range(30):
            d = armh.draw(armh.Params(rho), s, g)
            c = np.corrcoef(d.G.T)
            stat.append([c[0, 1], c[0, 2], c[1, 2], *d.G.var(axis=0), np.corrcoef(d.r0, d.T_M)[0, 1], d.r0.mean(),
                         d.T_L.mean(), np.corrcoef(d.T_L, d.G[:, 1])[0, 1], d.r0.std()])
        mean, se = z_mean(stat)
        want = np.array([rho, rho, rho, 1, 1, 1, 0.5, 0.1, 0.1, 1.0, 0.1])
        assert np.all(np.abs(mean[:9] - want[:9]) < 4 * se[:9] + 0.002), (mean, se)
        assert mean[9] == pytest.approx(1.0) and abs(mean[10] - 0.1) < 0.005
        assert se[0] > 1.5 / math.sqrt(30 * s.n)                       # node sharing: wider than independent edges


# ----------------------------------------------------------------------------
# Half-scores
# ----------------------------------------------------------------------------


def test_l_and_m_against_sums_over_the_donors(small):
    s = small.main
    g = rng("test.sim.assoc.armh.lm")
    d = armh.draw(armh.Params(0.2, 3.0, 0.08, 0.7), s, g)
    V = np.column_stack([sp.halves_matrix(small.split_half[:3]), halves_with_copies(g, s.D, 6), np.ones(s.D, int)])
    got = armh.half_scores(d, V)
    L, M = reference_lm(d, V, 0.08, 0.7)
    assert got.L.shape == got.M.shape == got.C.shape == (s.n, V.shape[1])
    assert np.allclose(got.L, L, rtol=1e-10, atol=1e-13) and np.allclose(got.M, M, rtol=1e-10, atol=1e-13)
    # the same from the matrix products of errors(): xi and epsilon^L carry the factor 1 / sqrt(2)
    er = armh.errors(d, V)
    assert np.allclose(got.M, d.T_M[:, None] + 0.7 * er.eps_M, rtol=1e-12, atol=1e-14)
    sign = np.where(d.r0[:, None] + 0.05 * er.xi >= 0, 1.0, -1.0)
    assert np.allclose(got.L, sign * (d.base_L[:, None] + 0.08 * er.eps_L), rtol=1e-12, atol=1e-14)
    assert (sign < 0).any() and (sign != np.where(d.r0 >= 0, 1.0, -1.0)[:, None]).any()
    A = armh.donor_weights(V, s.w)
    assert np.allclose(A @ s.w, 1.0) and np.allclose(er.xi * math.sqrt(2), d.E_xi @ A.T)
    # a half without donors has no score
    empty = armh.half_scores(d, np.zeros(s.D))
    assert np.isnan(empty.C).all() and np.isnan(empty.L).all() and np.isnan(empty.M).all()
    with pytest.raises(ValueError):
        armh.half_scores(d, V[:-1])
    with pytest.raises(ValueError):
        armh.half_scores(d, -V)
    with pytest.raises(ValueError):
        armh.half_scores(d, V, armh.Params(0.2, -1.0, 0.1, 0.1))


def test_c_is_the_model_covariance_score_of_the_donor_state_values(small):
    """C through ``score_c.model_scores`` with tau^2 = 0.01 lambda and v = lambda / max(n_jk - 3, 1), computed
    here from the structure; the dense form of the values; halves with copies reuse the same values."""
    s = small.main
    g = rng("test.sim.assoc.armh.c")
    lam = 2.5
    d = armh.draw(armh.Params(0.0, lam, 0.1, 1.0), s, g)
    V = np.column_stack([sp.halves_matrix(small.split_half[:4]), halves_with_copies(g, s.D, 6)])
    zeta = np.zeros(s.elig.shape)
    rows = d.layout.rows
    zeta[rows.edge, rows.state, rows.donor] = d.mu[rows.edge, rows.state] + math.sqrt(lam) * d.noise
    v = lam / np.maximum(s.n_jk.T - 3, 1)
    want = score_c.model_scores(zeta, s.elig, v, 0.005 * lam, 0.005 * lam, V)
    got = armh.half_scores(d, V).C
    assert np.allclose(got, want, rtol=1e-12, atol=1e-15, equal_nan=True)
    assert np.array_equal(np.isnan(got), score_c.n_entering(s.elig, V) < 2)
    assert np.allclose(d.layout.v0, 1.0 / np.maximum(s.n_jk.T - 3, 1))
    # other scales for the same draws; lambda = 0 leaves the between-state variance of the entering states
    other = armh.half_scores(d, V, armh.Params(0.0, 0.4, 0.1, 1.0)).C
    want = score_c.model_scores(d.mu[:, :, None] + math.sqrt(0.4) * (zeta - d.mu[:, :, None]) / math.sqrt(lam),
                                s.elig, 0.4 * v / lam, 0.002, 0.002, V)
    assert np.allclose(other, want, rtol=1e-10, atol=1e-14, equal_nan=True)
    zero = armh.half_scores(d, V, armh.Params(0.0, 0.0, 0.0, 0.0))
    for e in range(0, s.n, 7):
        for h in range(V.shape[1]):
            enter = [k for k in range(s.elig.shape[1]) if (s.elig[e, k] & (V[:, h] > 0)).sum() >= 2]
            want_c = np.var(d.mu[e, enter], ddof=1) if len(enter) >= 2 else np.nan
            assert np.allclose(zero.C[e, h], want_c, rtol=1e-10, atol=1e-16, equal_nan=True)
    assert np.array_equal(zero.M, np.repeat(d.T_M[:, None], V.shape[1], axis=1))
    assert np.array_equal(np.abs(zero.L), np.repeat(np.abs(d.T_L)[:, None], V.shape[1], axis=1))


def test_full_data_scores_and_copies(big):
    s = big.main
    g = rng("test.sim.assoc.armh.full")
    d = armh.draw(armh.Params(0.2, 3.0, 0.08, 0.7), s, g)
    full = armh.full_scores(d)
    ones = armh.half_scores(d, np.ones((s.D, 1), dtype=np.int64))
    for a, b in zip(full, ones):
        assert a.shape == (s.n,) and np.array_equal(a, b[:, 0])
    assert np.isfinite(full.C).all()                                   # every eligible state enters the full data
    # the multiplicities enter through ratios: every donor three times is every donor once
    V = halves_with_copies(g, s.D, 5)
    one, three = armh.half_scores(d, V), armh.half_scores(d, 3 * V)
    assert np.allclose(one.C, three.C, rtol=1e-9, atol=1e-13, equal_nan=True)
    assert np.allclose(one.L, three.L, rtol=1e-12, atol=1e-14) and np.allclose(one.M, three.M, rtol=1e-12, atol=1e-14)
    # a set of halves is evaluated column by column, and twice gives the same numbers
    part = armh.half_scores(d, V[:, 1:3])
    again = armh.half_scores(d, V)
    for a, b, c in zip(one, part, again):
        assert np.array_equal(a[:, 1:3], b, equal_nan=True) and np.array_equal(a, c, equal_nan=True)
    # params replace the scales of the replicate
    other = armh.Params(0.2, 1.2, 0.2, 0.3)
    d2 = armh.draw(other, s, rng("test.sim.assoc.armh.full"))
    for a, b in zip(armh.half_scores(d, V[:, :2], other), armh.half_scores(d2, V[:, :2])):
        assert np.array_equal(a, b, equal_nan=True)


def test_donor_errors_of_a_half_have_the_stated_variance(big):
    """var epsilon^M(h) = sum_j V_j^2 w_j / (sum_j V_j w_j)^2 (1 / W_h without copies); xi^(h) and epsilon^L(h)
    half of it (1 at W_h = 1/2).  Mean squares over edges and 30 replicates: per error, the mean ratio over the
    halves within 4 standard errors of 1; per error and half, within 0.05."""
    s = big.main
    g = rng("test.sim.assoc.armh.errors")
    V = np.column_stack([sp.halves_matrix(big.split_half[:3]), halves_with_copies(g, s.D, 4), np.ones(s.D, int)])
    var = armh.half_variance(V, s.w)
    assert np.allclose(var[:6], 1.0 / big.split_W[:3].ravel()) and var[-1] == pytest.approx(1.0)
    explicit = [(V[:, h] ** 2 * s.w).sum() / (V[:, h] * s.w).sum() ** 2 for h in range(V.shape[1])]
    assert np.allclose(var, explicit)
    ratio = []
    for _ in range(30):
        er = armh.errors(armh.draw(armh.Params(0.0), s, g), V)
        ratio.append([(er.eps_M ** 2).mean(axis=0) / var, (er.xi ** 2).mean(axis=0) / (var / 2),
                      (er.eps_L ** 2).mean(axis=0) / (var / 2)])
    ratio = np.array(ratio)                                            # (replicates, 3 errors, halves)
    mean, se = z_mean(ratio.mean(axis=2))
    assert np.all(np.abs(mean - 1.0) < 4 * se) and np.all(se < 0.01), (mean, se)
    assert np.all(np.abs(ratio.mean(axis=0) - 1.0) < 0.05)
    # the three errors of a replicate are uncorrelated (mean correlation over halves near 0)
    c = [np.corrcoef(er.eps_L[:, h], er.xi[:, h])[0, 1] for h in range(V.shape[1])]
    assert abs(np.mean(c)) < 0.15


def test_sign_errors_of_l_follow_the_normal_probability(big):
    """P(sign(r0 + 0.05 xi) != sign(r0) | r0) = Phi(-|r0| / (0.05 sd xi)), sd xi = sqrt(var_h / 2).  With
    sigma_L = 0 a sign error is L T^L < 0.  Mean rate over edges and halves, 12 replicates, 4 standard errors."""
    s = big.main
    g = rng("test.sim.assoc.armh.sign")
    V = np.column_stack([sp.halves_matrix(big.split_half[:5]), halves_with_copies(g, s.D, 4)])
    sd = np.sqrt(armh.half_variance(V, s.w) / 2.0)
    diff, rate = [], []
    for _ in range(12):
        d = armh.draw(armh.Params(0.2), s, g)
        L = armh.half_scores(d, V, armh.Params(0.2, 1.0, 0.0, 1.0)).L
        wrong = (L * d.T_L[:, None]) < 0
        expect = stats.norm.cdf(-np.abs(d.r0)[:, None] / (0.05 * sd[None, :]))
        diff.append(wrong.mean() - expect.mean())
        rate.append(wrong.mean())
    mean, se = z_mean(diff)
    assert abs(mean) < 4 * se, (mean, se)
    assert 0.03 < np.mean(rate) < 0.25 and se < 0.004                  # sign errors are not rare


def test_c_half_scores_are_unbiased_for_t_c(big):
    """The mean over edges of C^(h) - T^C is zero within Monte Carlo limits on the halves of the application
    splits (W_h near 1/2) and on the full data, over the edges whose eligible states all enter the half; over
    the others, of C^(h) minus the between-state variance of the true means of the entering states."""
    s = big.main
    g = rng("test.sim.assoc.armh.unbiased")
    V = np.column_stack([sp.halves_matrix(big.split_half[:4]), np.ones(s.D, int)])
    assert np.all(np.abs(big.split_W[:4] - 0.5) < 0.2)
    K_h = score_c.n_entering(s.elig, V)
    all_in = K_h == s.K[:, None]
    stat = []
    for _ in range(4):
        d = armh.draw(armh.Params(0.0, 3.0), s, g)
        C = armh.half_scores(d, V).C
        c0 = score_c.model_parts(d.mu, d.noise, d.layout.rows, d.layout.v0, 0.005, 0.005, V)[0]
        assert np.allclose(c0[all_in], np.broadcast_to(d.T_C[:, None], C.shape)[all_in], rtol=1e-9)
        stat.append((C - d.T_C[:, None])[all_in])
        stat.append((C - c0)[~all_in & (K_h >= 2)])
    for x, least in ((np.concatenate(stat[0::2]), 50_000), (np.concatenate(stat[1::2]), 200)):
        assert x.size > least and abs(x.mean()) < 4 * x.std(ddof=1) / math.sqrt(x.size)
    assert np.concatenate(stat[0::2]).std() > 0.002                    # the errors are not small next to T^C


# ----------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------


def test_split_reliability_is_the_reliability_of_the_estimator(big):
    s = big.main
    d = armh.draw(armh.Params(0.2, 3.0, 0.08, 0.7), s, rng("test.sim.assoc.armh.rel"))
    sc = armh.half_scores(d, sp.halves_matrix(big.split_half))
    block = est.evaluate_block(est.rin(sc.C[:, 0::2]), est.rin(sc.C[:, 1::2]), est.rin(sc.L[:, 0::2]),
                               est.rin(sc.L[:, 1::2]))
    assert armh.split_reliability(sc.C) == pytest.approx(block.rel_x[0], abs=1e-12)
    assert armh.split_reliability(sc.L) == pytest.approx(block.rel_y[0], abs=1e-12)
    # by hand on one split of M: Pearson correlation of the normal scores of the average ranks
    m1, m2 = sc.M[:, 0], sc.M[:, 1]
    t1, t2 = (stats.norm.ppf((stats.rankdata(m) - 0.5) / m.size) for m in (m1, m2))
    assert armh.split_reliability(sc.M[:, :2]) == pytest.approx(np.corrcoef(t1, t2)[0, 1], abs=1e-10)
    assert np.isnan(sc.C).any()                                        # C is missing for some edges and halves
    with pytest.raises(ValueError):
        armh.split_reliability(sc.M[:, :3])


def test_solve_brackets_and_bisects_on_the_log_scale():
    calls = []

    def f(q):
        calls.append(q)
        return 1.0 / (1.0 + q)

    q, r, lo, hi, steps, ok = armh.solve(f, 0.25, 0.5, 0.001)          # root at q = 3
    assert ok and abs(r - 0.25) <= 0.001 and abs(q - 3.0) < 0.05 and lo <= q <= hi and steps == len(calls)
    assert calls[:4] == [0.5, 1.0, 2.0, 4.0] and calls[4] == pytest.approx(math.sqrt(2.0 * 4.0))
    calls.clear()
    q, r, lo, hi, steps, ok = armh.solve(f, 0.8, 4.0, 0.001)           # root at q = 0.25, from above
    assert ok and abs(r - 0.8) <= 0.001 and calls[:2] == [4.0, 0.0] and calls[2] == 2.0 and steps == len(calls)
    assert armh.solve(f, 0.5, 1.0, 0.001) == (1.0, 0.5, 1.0, 1.0, 1, True)       # the start is within the tolerance
    # the largest reliability is below the target: scale 0, its reliability, not reached
    q, r, lo, hi, steps, ok = armh.solve(lambda q: 0.6 / (1.0 + q), 0.75, 2.0, 0.001)
    assert (q, r, lo, hi, steps, ok) == (0.0, 0.6, 0.0, 2.0, 2, False)
    # ... within the tolerance of the target at scale 0: reached there
    assert armh.solve(lambda q: 0.7505 / (1.0 + q), 0.75, 2.0, 0.001)[::5] == (0.0, True)
    # the reliability never falls to the target: not reached, the last scale tried
    q, r, lo, hi, steps, ok = armh.solve(lambda q: 0.9, 0.5, 1.0, 0.001, max_expand=5)
    assert (q, r, steps, ok) == (32.0, 0.9, 6, False) and math.isinf(hi)
    # a function with a jump over the target: the evaluations run out
    q, r, lo, hi, steps, ok = armh.solve(lambda q: 0.9 if q < 3 else 0.1, 0.5, 1.0, 0.001, max_steps=20)
    assert not ok and steps == 20 and lo < 3 <= hi
    with pytest.raises(ValueError):
        armh.solve(f, 0.5, 0.0)


@pytest.fixture(scope="module")
def calibrated(small_calibration_inputs):
    return armh.calibrate(small_calibration_inputs, n_level=6, n_cell=4)


@pytest.fixture(scope="module")
def small_calibration_inputs():
    return inputs.synthetic(seed=2, n_tf=30, n_target=200, n_edges=1200)


def test_calibration_reaches_its_targets_and_is_reproducible(small_calibration_inputs, calibrated):
    inp, cal = small_calibration_inputs, calibrated
    s = inp.main
    V = sp.halves_matrix(inp.split_half)
    assert cal.reached and len(cal.values) == 8 and cal.tol == 0.001
    assert [(c.parameter, c.rel, c.rho) for c in cal.values] == [
        ("lambda", 0.25, None), ("sigma_M", 0.25, None), ("lambda", 0.5, None), ("sigma_M", 0.5, None),
        ("sigma_L", 0.25, 0.0), ("sigma_L", 0.25, 0.2), ("sigma_L", 0.5, 0.0), ("sigma_L", 0.5, 0.2)]
    for c in cal.values:
        assert c.reached and abs(c.achieved - c.rel) <= 0.001 and c.value > 0 and c.lo <= c.value <= c.hi
        assert c.steps >= 1 and c.n_replicates == (4 if c.parameter == "sigma_L" else 6)
        assert c.label == grid.h_calib_label(c.rel, c.rho)
    assert cal.get("lambda", 0.25).value > cal.get("lambda", 0.5).value          # more error for less reliability
    assert cal.get("sigma_M", 0.25).value > cal.get("sigma_M", 0.5).value
    assert cal.get("sigma_L", 0.25, 0.2).value > cal.get("sigma_L", 0.5, 0.2).value
    # the achieved values, recomputed from the streams through draw, half_scores and the estimator's reliability
    for rel in grid.REL_H:
        p = cal.params(0, rel)
        assert p == armh.Params(0.0, cal.get("lambda", rel).value, cal.get("sigma_L", rel, 0).value,
                                cal.get("sigma_M", rel).value)
        g = rng(grid.h_calib_label(rel))
        rel_c, rel_m = [], []
        for _ in range(6):
            sc = armh.half_scores(armh.draw(armh.Params(0.0), s, g), V, p)
            rel_c.append(armh.split_reliability(sc.C))
            rel_m.append(armh.split_reliability(sc.M))
        assert np.mean(rel_c) == pytest.approx(cal.get("lambda", rel).achieved, abs=1e-9)
        assert np.mean(rel_m) == pytest.approx(cal.get("sigma_M", rel).achieved, abs=1e-9)
        for rho in (0, 0.2):
            g = rng(grid.h_calib_label(rel, rho))
            p = cal.params(rho, rel)
            rel_l = [armh.split_reliability(armh.half_scores(armh.draw(armh.Params(rho), s, g), V, p).L)
                     for _ in range(4)]
            assert np.mean(rel_l) == pytest.approx(cal.get("sigma_L", rel, rho).achieved, abs=1e-9)
    # the same inputs and streams give the same values; the rows read back give the same calibration
    again = armh.calibrate(inp, n_level=6, n_cell=4)
    assert again == cal
    text = [{k: ("" if v is None else str(v)) for k, v in row.items()} for row in cal.rows()]
    assert armh.Calibration.from_rows(text) == cal and armh.Calibration.from_rows(cal.rows()) == cal
    with pytest.raises(KeyError):
        cal.get("lambda", 0.8)
    with pytest.raises(KeyError):
        cal.get("sigma_L", 0.25)


def test_a_target_out_of_reach_is_reported_and_nothing_is_tuned(small_calibration_inputs):
    """The sign errors bound the reliability of L below 1: at a target of 0.97 the search returns sigma_L = 0
    with the reliability achieved there and ``reached = False``."""
    inp = small_calibration_inputs
    s = inp.main
    V = sp.halves_matrix(inp.split_half)
    c = armh.calibrate_cell(s, V, rng("test.sim.assoc.armh.unreachable"), 0.2, 0.97, 4, label="x")
    assert (c.value, c.lo, c.reached, c.steps, c.parameter, c.rho, c.label) == (0.0, 0.0, False, 2, "sigma_L", 0.2, "x")
    assert 0.3 < c.achieved < 0.97 - 0.001 and c.hi > 0
    g = rng("test.sim.assoc.armh.unreachable")
    rel = [armh.split_reliability(armh.half_scores(armh.draw(armh.Params(0.2), s, g), V,
                                                   armh.Params(0.2, 1.0, 0.0, 1.0)).L) for _ in range(4)]
    assert np.mean(rel) == pytest.approx(c.achieved, abs=1e-9)
    assert not armh.Calibration((c,)).reached


# ----------------------------------------------------------------------------
# Truths
# ----------------------------------------------------------------------------


def test_truths(big):
    s = big.main
    tr = armh.truths(s, rng(grid.H_TRUTH), n_draws=40)
    assert [(t.rho, t.pair, t.n_draws) for t in tr.values] == [(0.0, "CL", 40), (0.0, "LM", 40), (0.2, "CL", 40),
                                                               (0.2, "LM", 40)]
    r = armh.truth_draws(s, rng(grid.H_TRUTH), n_draws=40)
    assert r.shape == (40, 2, 2)
    for k, rho in enumerate((0, 0.2)):
        for p, pair in enumerate(("CL", "LM")):
            t = tr.get(rho, pair)
            assert t.value == pytest.approx(r[:, k, p].mean()) == tr.value(rho, pair)
            assert t.mc_se == pytest.approx(r[:, k, p].std(ddof=1) / math.sqrt(40))
    # near 0 at rho = 0; at rho = 0.2 near rho for (L, M) and below it for (C, L)
    assert abs(tr.value(0, "CL")) < 4 * tr.get(0, "CL").mc_se and abs(tr.value(0, "LM")) < 4 * tr.get(0, "LM").mc_se
    assert abs(tr.value(0.2, "LM") - 0.2) < 4 * tr.get(0.2, "LM").mc_se + 0.003
    assert 0.15 < tr.value(0.2, "CL") < 0.2 + 2 * tr.get(0.2, "CL").mc_se
    # (C, L) lies below the correlation of the latent Gaussians of the same draws, which is rho on average
    g = rng(grid.H_TRUTH)
    latent = []
    for _ in range(40):
        t = est.rin(armh.latent_base(s, g) @ armh.mixing(0.2).T)
        latent.append([est.pearson(t[:, 0], t[:, 1]), est.pearson(t[:, 1], t[:, 2])])
    latent = np.array(latent)
    assert np.allclose(latent[:, 1], r[:, 1, 1], atol=1e-12)           # T^L and T^M keep the ranks of G^L and G^M
    loss, se = z_mean(latent[:, 0] - r[:, 1, 0])
    assert loss > 4 * se and 0.002 < loss < 0.04
    # the same base draws serve every rho
    assert np.array_equal(armh.truth_draws(s, rng(grid.H_TRUTH), rhos=(0,), n_draws=5)[:, 0], r[:5, 0])
    assert np.array_equal(armh.truth_draws(s, rng(grid.H_TRUTH), rhos=(0.2,), n_draws=5)[:, 0], r[:5, 1])
    # the first draw by hand: the latent base of the stream, ranks and normal scores from scipy
    base = armh.latent_base(s, rng(grid.H_TRUTH))
    T = armh.population(base @ armh.mixing(0.2).T, s.K)
    score = [stats.norm.ppf((stats.rankdata(t) - 0.5) / s.n) for t in T]
    assert r[0, 1, 0] == pytest.approx(np.corrcoef(score[0], score[1])[0, 1], abs=1e-10)
    assert r[0, 1, 1] == pytest.approx(np.corrcoef(score[1], score[2])[0, 1], abs=1e-10)
    assert armh.Truths.from_rows(tr.rows()) == tr
    with pytest.raises(KeyError):
        tr.get(0.5, "CL")


def test_why_the_truth_of_c_and_l_is_below_rho(big):
    """T^C is an increasing function of G^C among the edges of one K, but Q_K depends on K: over all edges the
    ranks of T^C are not those of G^C, so the correlation of its normal scores with those of T^L is attenuated."""
    s = big.main
    d = armh.draw(armh.Params(0.2), s, rng("test.sim.assoc.armh.why"))
    for K in np.unique(s.K):
        at = s.K == K
        assert stats.spearmanr(d.T_C[at], d.G[at, 0])[0] == pytest.approx(1.0)
    assert stats.spearmanr(d.T_C, d.G[:, 0])[0] < 0.97
    assert stats.spearmanr(d.T_L, d.G[:, 1])[0] == pytest.approx(1.0)
