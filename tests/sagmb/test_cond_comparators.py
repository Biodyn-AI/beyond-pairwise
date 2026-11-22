"""Tests of ``sagmb.cond.comparators`` (C1 comparators, keys ``sim.cond_methods``, ``cond.methods_roles`` and
``cond.memento``).

References:

* metafor and clubSandwich values (``fixtures/cond_comparators/metafor_clubsandwich.json``, written by
  ``make_fixtures.R`` in that folder; the tests read the JSON and need no R): HKSJ against
  ``rma(method = "REML", test = "knha")`` and PB1 against ``lm`` with ``vcovCR(type = "CR2")`` and
  ``linear_contrast``;
* slow direct implementations in this file: the cluster wild bootstrap with every bootstrap sample refitted from
  scratch (dense matrices, another choice of constraints) on the same weight draws, a loop over all sign vectors,
  a loop over the permutations of M1, a loop for the stopping rule;
* scipy (the REML score solved by ``optimize.brentq``, an exact ``permutation_test``, ``rankdata``) and ``stage2``
  and ``stats`` of this package for the quantities the comparators share with them.

The inputs are a handful of small made-up datasets; no test computes a rate.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import optimize, stats

from sagmb.common import rng, seed_for
from sagmb.cond import comparators as C
from sagmb.cond import stage2 as S2
from sagmb.cond import stats as ST

REF = json.loads((Path(__file__).parent / "fixtures" / "cond_comparators" / "metafor_clubsandwich.json").read_text())


def draw_rows(g, K, J, p_row=1.0, shift=0.0, tau=0.05):
    """Donor-state rows of one pair: an incidence with at least two rows per state, variance estimates floored at
    1 / (n - 3), a donor effect, ``shift`` added to the first state.  States are coded 1..K, donors 3j + 2."""
    while True:
        inc = g.random((J, K)) < p_row
        if inc.sum(axis=0).min() >= 2 and inc.sum(axis=1).min() >= 1:
            break
    j, k = np.nonzero(inc)
    n = np.clip(np.round(200 * g.lognormal(0, 0.5, j.size)), 50, 500)
    v = np.maximum(1 / (n - 3), 1.06 / (n - 3) * g.chisquare(19, j.size) / 19)
    zeta = 0.3 + shift * (k == 0) + g.normal(0, tau, J)[j] + g.normal(0, np.sqrt(1.06 / (n - 3)))
    perm = g.permutation(j.size)
    return zeta[perm], v[perm], (k + 1)[perm], (3 * j + 2)[perm]


def draw_cells(g, J, n, rho=(0.3, 0.3), mean=(1.0, 2.0), depth=5000.0, libs=None):
    """Poisson-lognormal cells of J donors in the states 1 and 2: counts (cells, 3) of gene a, gene b and the rest
    of the library, state and donor codes.  ``libs`` draws the depth from a few values, which ties the values."""
    Y, state, donor = [], [], []
    for j in range(J):
        for si, s in enumerate((1, 2)):
            depth_i = depth * np.exp(g.normal(0, 0.3, n)) if libs is None else g.choice(libs, n)
            e = g.multivariate_normal([0, 0], [[1, rho[si]], [rho[si], 1]], n)
            lam = np.array(mean) / depth * np.exp(0.8 * e - 0.32)
            Y.append(np.column_stack([g.poisson(depth_i[:, None] * lam), g.poisson(depth_i)]))
            state.append(np.full(n, s))
            donor.append(np.full(n, 10 + j))
    return np.vstack(Y), np.concatenate(state), np.concatenate(donor)


def slow_sequential(exceed, h=20):
    b = 0
    for i, e in enumerate(exceed, 1):
        b += bool(e)
        if b == h:
            return h / i, i, h, True
    return (1 + b) / (len(exceed) + 1), len(exceed), b, False


# ----------------------------------------------------------------------------
# The stopping rule and the decision
# ----------------------------------------------------------------------------


def test_sequential_p_on_scripted_sequences():
    def script(n, hits):
        e = np.zeros(n, dtype=bool)
        e[np.asarray(hits, dtype=int) - 1] = True                      # draws are numbered from 1
        return e

    cases = [
        (script(399, range(1, 21)), (1.0, 20, 20, True)),              # the first 20 draws all exceed
        (script(399, list(range(3, 60, 3)) + [57, 58, 300]), (20 / 58, 58, 20, True)),   # later ones are not read
        (script(399, range(1, 39, 2)), (20 / 400, 399, 19, False)),    # 19 exceedances: not stopped
        (script(399, []), (1 / 400, 399, 0, False)),
        (script(399, list(range(1, 20)) + [399]), (20 / 399, 399, 20, True)),   # the 20th on the last draw
        (script(1999, list(range(1, 20)) + [400]), (20 / 400, 400, 20, True)),
        (script(1999, range(1, 8)), (8 / 2000, 1999, 7, False)),
    ]
    for exceed, expected in cases:
        assert C.sequential_p(exceed) == pytest.approx(expected, rel=1e-15)
        assert C.sequential_p(exceed) == pytest.approx(slow_sequential(exceed), rel=1e-15)
    # a fixed number of draws: (1 + b) / (B + 1), whatever the order
    assert C.sequential_p(script(199, range(1, 26)), h=None) == (26 / 200, 199, 25, False)
    assert C.sequential_p(np.zeros(0, dtype=bool)) == (1.0, 0, 0, False)
    # a decision is p <= alpha: with h = 20 that is fewer than 20 exceedances among the first 399 draws
    assert C._decided("x", 20 / 400).reject and not C._decided("x", 20 / 399).reject
    assert not C._decided("x", 0.05, strict=True).reject and C._decided("x", 10 / 200).reject
    assert C.ALPHA == 0.05 and (C.H_STOP, C.M1_B, C.CWB_B_MAX, C.M3_B_MAX_SIM, C.M3_B_APP) == (20, 199, 399, 1999,
                                                                                                9999)


def test_paired_differences():
    zeta = np.array([0.5, 0.1, 0.3, 0.9, 0.2, 0.7, 0.4])
    v = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07])
    state = np.array([1, 2, 1, 3, 2, 1, 2])
    donor = np.array([9, 4, 4, 9, 9, 7, 5])                # donors 4 and 9 have both states; 7 and 5 one each
    d, s, donors = C.paired_differences(zeta, v, state, donor, 1, 2)
    assert donors.tolist() == [4, 9]
    assert d == pytest.approx([0.3 - 0.1, 0.5 - 0.2]) and s == pytest.approx([0.03 + 0.02, 0.01 + 0.05])
    assert C.paired_differences(zeta, v, state, donor, 2, 1)[0] == pytest.approx(-d)
    assert C.paired_differences(zeta, v, state, donor, 3, 2)[2].tolist() == [9]
    with pytest.raises(ValueError):
        C.paired_differences(zeta, v, state, np.array([9, 4, 9, 9, 9, 7, 5]), 1, 2)   # donor 9 twice in state 1
    with pytest.raises(ValueError):
        C.paired_differences(zeta, v, state, donor, 1, 1)


# ----------------------------------------------------------------------------
# PB1
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("x", REF["pb1"], ids=[x["name"] for x in REF["pb1"]])
def test_pb1_against_clubsandwich(x):
    for i, k in enumerate(sorted(set(x["state"]))):
        r = C.pb1(x["zeta"], x["state"], x["donor"], k)
        assert r.ok and r.method == "PB1" and r.n_units == len(set(x["donor"]))
        got = (r.estimate, r.se, r.df, r.statistic, r.p)
        assert got == pytest.approx(tuple(x[key][i] for key in ("est", "se", "df", "t", "p")), rel=1e-9)
        assert r.testable == (x["df"][i] >= 4 - 1e-9) and r.reject == (x["p"][i] <= 0.05)


def test_pb1_is_ols_and_the_unit_weight_fit():
    g = rng("test.cond.comparators.pb1")
    for K, J, p_row in ((4, 8, 0.7), (2, 5, 0.9), (3, 12, 1.0)):
        zeta, v, state, donor = draw_rows(g, K, J, p_row)
        beta = np.linalg.lstsq(np.eye(K)[state - 1], zeta, rcond=None)[0]        # ordinary least squares
        fit = S2.fit(zeta, v, state, donor, weights=np.ones(zeta.size))
        for k in range(1, K + 1):
            r = C.pb1(zeta, state, donor, k)
            c = S2.contrast(fit, k)
            assert r.estimate == pytest.approx(beta[k - 1] - np.delete(beta, k - 1).mean(), abs=1e-13)
            assert (r.estimate, r.se, r.df, r.statistic, r.p) == pytest.approx((c.delta, c.se, c.df, c.t, c.p),
                                                                              rel=1e-12)
            assert r.testable == c.testable and r.row()["decision"] == int(c.p <= 0.05)


def test_pb1_degenerate_inputs():
    zeta, state, donor = [0.1, 0.2, 0.3, 0.5, 0.4], [1, 1, 2, 2, 3], [1, 2, 1, 2, 1]
    r = C.pb1(zeta, state, donor, 1)                                   # state 3 has one row
    assert not r.ok and r.status == S2.STATUS[2] and r.reject is None and math.isnan(r.p)
    assert C.pb1([0.1, math.nan, 0.3, 0.5], [1, 1, 2, 2], [1, 2, 1, 2], 1).status == S2.STATUS[1]
    assert C.pb1(zeta[:4], state[:4], donor[:4], 7).status == C.UNTESTABLE          # no row of state 7
    assert C.pb1(zeta[:2], state[:2], donor[:2], 1).status == C.UNTESTABLE          # one state
    r = C.pb1([0.2, 0.2, 0.4, 0.4], [1, 1, 2, 2], [1, 2, 1, 2], 1)                 # no residual variance
    assert r.status.startswith("no statistic") and r.estimate == pytest.approx(-0.2) and r.row()["decision"] is None
    r = C.pb1([0.1, 0.3, 0.2, 0.5], [1, 1, 2, 2], [1, 2, 1, 2], 1)                 # df = 1: decided, not testable
    assert r.ok and not r.testable and r.df == pytest.approx(1.0)


# ----------------------------------------------------------------------------
# HKSJ
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("x", REF["hksj"], ids=[x["name"] for x in REF["hksj"]])
def test_hksj_against_metafor(x):
    r = C.hksj_paired(x["d"], x["s"])
    assert r.ok and r.df == x["df"] == len(x["d"]) - 1 and r.n_units == len(x["d"])
    assert r.info["tau2"] == pytest.approx(x["tau2"], abs=1e-9 * np.mean(x["s"]))
    assert (r.estimate, r.se, r.statistic, r.p) == pytest.approx((x["mu"], x["se"], x["t"], x["p"]), rel=1e-8)
    half = stats.t.ppf(0.975, r.df) * r.se
    assert (r.estimate - half, r.estimate + half) == pytest.approx((x["lo"], x["hi"]), rel=1e-8, abs=1e-10)
    assert r.reject == (x["p"] <= 0.05)
    # the default stopping threshold of metafor moves the p-value in the fourth decimal at most
    assert r.p == pytest.approx(x["p_default"], abs=5e-4)


def test_fixtures_cover_the_cases():
    tau2 = np.array([x["tau2"] for x in REF["hksj"]])
    start = np.array([x["hedges_start"] for x in REF["hksj"]])
    assert ((tau2 < 1e-10) & (start > 1e-4)).any() and ((tau2 > 1e-4) & (start == 0)).any()
    assert {len(x["d"]) for x in REF["hksj"]} >= {2, 3, 16, 17, 35}
    df = np.concatenate([x["df"] for x in REF["pb1"]])
    assert (df < 4).any() and (df >= 4).any()


def dense_reml(d, s):
    """REML on dense matrices: the root of the REML score d'PPd - tr P by scipy's brentq (0 when the score at 0 is
    not positive), then the weighted mean, the weighted residual sum of squares and the sum of the weights."""
    k = d.size
    one = np.ones((k, 1))

    def projector(t):
        W = np.diag(1 / (s + t))
        return W - W @ one @ one.T @ W / (one.T @ W @ one)

    def score(t):
        P = projector(t)
        return d @ P @ P @ d - np.trace(P)

    tau2 = 0.0
    if score(0.0) > 0:
        hi = s.mean() + d.var(ddof=1)
        while score(hi) > 0:
            hi *= 2
        tau2 = optimize.brentq(score, 0.0, hi, xtol=1e-18, rtol=1e-15)
    w = 1 / (s + tau2)
    mu = w @ d / w.sum()
    return tau2, mu, w @ (d - mu) ** 2, w.sum()


def restricted_loglik(d, s, tau2):
    w = 1 / (s + tau2)
    return -0.5 * (np.log(s + tau2).sum() + math.log(w.sum()) + w @ (d - w @ d / w.sum()) ** 2)


def test_reml_kernel_against_dense_reference():
    g = rng("test.cond.comparators.reml")
    n_zero = 0
    for k in (2, 3, 5, 8, 8, 13, 16, 16, 24, 35):
        for tau in (0.0, 0.1, 0.4):
            s = g.uniform(0.004, 0.04, k) * g.choice([0.2, 1.0, 5.0], k)
            d = g.normal(0.05, np.sqrt(s + tau ** 2))
            tau2, mu, rss, sw, evaluations, converged = C._reml_kernel(d, s, C.REML_TOL, C.REML_MAX_DOUBLINGS)
            ref = dense_reml(d, s)
            assert converged and evaluations <= 80
            assert tau2 == pytest.approx(ref[0], abs=1e-11 * (s.mean() + ref[0]))
            assert (mu, rss, sw) == pytest.approx(ref[1:], rel=1e-10, abs=1e-13)
            n_zero += tau2 == 0.0
            # the estimate maximises the restricted log-likelihood (written out here, not through its derivative)
            grid = np.concatenate([[0.0], np.geomspace(1e-7, 100.0, 300) * s.mean()])
            assert restricted_loglik(d, s, tau2) >= max(restricted_loglik(d, s, x) for x in grid) - 1e-12
    assert 0 < n_zero < 30


def test_hksj_rows_and_degenerate_inputs():
    g = rng("test.cond.comparators.hksj")
    zeta, v, state, donor = draw_rows(g, 4, 9, 0.75)
    d, s, donors = C.paired_differences(zeta, v, state, donor, 1, 2)
    a, b = C.hksj(zeta, v, state, donor, 1, 2), C.hksj_paired(d, s)
    assert a == b and a.n_units == donors.size and a.df == donors.size - 1
    back = C.hksj(zeta, v, state, donor, 2, 1)                         # the other direction: the sign changes
    assert (back.estimate, back.statistic, back.p) == pytest.approx((-a.estimate, -a.statistic, a.p), rel=1e-12)
    for dd, ss in (([], []), ([0.1], [0.02])):
        r = C.hksj_paired(dd, ss)
        assert r.status == C.UNTESTABLE and "donors" in r.note and r.reject is None
    assert C.hksj_paired([0.1, math.inf], [0.02, 0.02]).status == C.BAD_VALUES
    assert C.hksj_paired([0.1, 0.2], [0.02, 0.0]).status == C.BAD_VALUES
    r = C.hksj_paired([0.1, 0.1, 0.1], [0.02, 0.03, 0.04])
    assert r.status.startswith("no statistic") and r.estimate == pytest.approx(0.1) and r.reject is None
    r = C.hksj([0.4, 0.1, 0.3], [0.01] * 3, [1, 2, 1], [1, 1, 2], 1, 2)             # one donor with both
    assert r.status == C.UNTESTABLE and r.n_units == 1


# ----------------------------------------------------------------------------
# CWB
# ----------------------------------------------------------------------------


def slow_cwb_statistics(fit, g):
    """The Wald statistic of every bootstrap sample, each refitted from scratch: weighted least squares with the
    weights of the fit, the CR2 covariance with the adjustment matrices of the fit, and the Wald statistic of the
    differences from the first state (the module takes the differences from the last)."""
    K = fit.states.size
    X = np.eye(K)[fit.k]
    W = np.diag(fit.w)
    M = np.linalg.inv(X.T @ W @ X)
    mu0 = fit.w @ fit.zeta / fit.w.sum()
    e0 = fit.zeta - mu0
    Cm = np.hstack([-np.ones((K - 1, 1)), np.eye(K - 1)])
    root = np.sqrt(fit.w)
    out = []
    for gb in np.asarray(g, dtype=float):
        y = mu0 + e0 * gb[fit.j]
        beta = np.linalg.lstsq(root[:, None] * X, root * y, rcond=None)[0]
        e = y - X @ beta
        V = np.zeros((K, K))
        for rows, A in fit.adjustment_matrices():
            score = M @ X[rows].T @ W[np.ix_(rows, rows)] @ A @ e[rows]
            V += np.outer(score, score)
        c = Cm @ beta
        out.append(float(c @ np.linalg.solve(Cm @ V @ Cm.T, c)))
    return np.array(out)


@pytest.mark.parametrize("K,J,p_row,shift,kind", [(4, 8, 0.7, 0.0, "webb"), (3, 20, 1.0, 0.0, "rademacher"),
                                                  (4, 12, 0.8, 0.5, "webb"), (2, 18, 1.0, 0.25, "rademacher")])
def test_cwb_against_slow_direct_implementation(K, J, p_row, shift, kind):
    label = f"test.cond.comparators.cwb.{K}.{J}"
    zeta, v, state, donor = draw_rows(rng(label), K, J, p_row, shift)
    fit = S2.fit(zeta, v, state, donor)
    g = C.wild_weights(rng(label + ".cwb"), fit.n_donors)
    assert g.shape == (399, fit.n_donors)
    q = slow_cwb_statistics(fit, g)
    q_obs = slow_cwb_statistics(fit, np.ones((1, fit.n_donors)))[0]
    expected = slow_sequential(q >= q_obs)
    r = C.cwb(fit, rng(label + ".cwb"))
    assert r.ok and r.info == {"weights": kind, "undefined": 0} and r.n_units == fit.n_donors and not r.exact
    assert r.statistic == pytest.approx(q_obs, rel=1e-9) == pytest.approx(float(S2.wald(fit)), rel=1e-9)
    assert (r.p, r.n_draws, r.n_exceed, r.stopped) == expected
    assert r.reject == (not r.stopped) and r.stopped == (shift == 0.0)       # these four: stopped under the null
    given = C.cwb(fit, weights=g)
    assert (given.p, given.n_draws, given.n_exceed, given.stopped) == expected
    # the statistics of the module's vectorised refit, draw by draw
    mu0 = fit.w @ fit.zeta / fit.w.sum()
    assert S2.wald(fit, mu0 + (fit.zeta - mu0) * g[:, fit.j]) == pytest.approx(q, rel=1e-8)


def test_cwb_weights_and_exact_properties():
    g = rng("test.cond.comparators.cwb.weights")
    assert C.WEBB.sum() == pytest.approx(0, abs=1e-15) and (C.WEBB ** 2).mean() == pytest.approx(1)
    webb, rad = C.wild_weights(g, 16, 600), C.wild_weights(g, 17, 600)
    assert sorted(set(webb.ravel())) == sorted(C.WEBB) and sorted(set(rad.ravel())) == [-1.0, 1.0]
    for J, kind in ((16, "webb"), (17, "rademacher")):
        fit = S2.fit(*draw_rows(g, 3, J))
        assert fit.n_donors == J and C.cwb(fit, g).info["weights"] == kind
        # every weight +1 (or -1) reproduces the data (or its mirror image about the common mean): every
        # bootstrap statistic equals the observed one, every draw exceeds, and the test stops at draw 20
        for sign in (1.0, -1.0):
            r = C.cwb(fit, weights=np.full((399, J), sign))
            assert (r.p, r.n_draws, r.n_exceed, r.stopped, r.reject) == (1.0, 20, 20, True, False)
        mu0 = fit.w @ fit.zeta / fit.w.sum()
        same = S2.wald(fit, np.vstack([fit.zeta, 2 * mu0 - fit.zeta, 7.0 + fit.zeta]))
        assert same == pytest.approx(np.full(3, float(S2.wald(fit))), rel=1e-10)
    # the Wald statistic does not change with a common factor on the weights: Webb weights of one absolute value
    # per draw give the statistics of Rademacher weights
    fit = S2.fit(*draw_rows(g, 3, 9, shift=0.4))
    signs = C.wild_weights(g, 17, 399)[:, :9]
    scaled = C.cwb(fit, weights=signs * np.sqrt(g.choice([0.5, 1.0, 1.5], size=(399, 1))))
    assert scaled == C.cwb(fit, weights=signs) and scaled.info["weights"] == "given"
    with pytest.raises(ValueError):
        C.cwb(fit)                                                     # draws without a generator
    with pytest.raises(ValueError):
        C.cwb(fit, weights=np.ones((399, 8)))


def test_cwb_enumeration_and_degenerate_inputs():
    g = rng("test.cond.comparators.cwb.small")
    zeta, v, state, donor = draw_rows(g, 2, 3, shift=0.2)              # 3 donors: 6^3 = 216 weight vectors
    fit = S2.fit(zeta, v, state, donor)
    r = C.cwb(fit)
    every = np.array(list(itertools.product(C.WEBB, repeat=3)))
    count = int(np.sum(slow_cwb_statistics(fit, every) >= float(S2.wald(fit)) * (1 - 1e-9)))
    assert r.exact and r.n_draws == 216 and r.n_exceed == count >= 2 and r.p == count / 216 and not r.stopped
    zeta, v, state, donor = draw_rows(g, 2, 4)                         # 4 donors: 1,296 vectors, drawn
    assert not C.cwb(S2.fit(zeta, v, state, donor), g).exact
    bad = S2.fit([0.1, 0.2, 0.3], [0.01] * 3, [1, 1, 2], [1, 2, 1])   # a state with one row
    r = C.cwb(bad, g)
    assert r.status == S2.STATUS[2] and r.reject is None and r.n_draws == 0
    one = S2.fit([0.1, 0.2, 0.3], [0.01] * 3, [1, 1, 1], [1, 2, 3])
    assert C.cwb(one, g).status == C.UNTESTABLE
    zeta, v, state, donor = draw_rows(g, 4, 2)                         # 2 donors, 3 constraints: singular
    assert C.cwb(S2.fit(zeta, v, state, donor), g).status.startswith("no statistic")


# ----------------------------------------------------------------------------
# M3
# ----------------------------------------------------------------------------


def test_m3_exact_against_brute_force():
    g = rng("test.cond.comparators.m3.exact")
    for J in range(1, 12):
        s = g.uniform(0.004, 0.04, J)
        d = g.normal(0.03, np.sqrt(s + 0.01))
        u = d / s
        count = sum(abs(np.dot(signs, u)) >= abs(u.sum()) - 1e-12 * np.abs(u).sum()
                    for signs in itertools.product((1.0, -1.0), repeat=J))
        r = C.m3_paired(d, s)
        assert r.ok and r.exact and (r.n_units, r.n_draws, r.n_exceed) == (J, 2 ** J, count) and not r.stopped
        assert r.p == count / 2 ** J and r.reject == (r.p <= 0.05)
        assert r.statistic == pytest.approx(np.sum(d / s) / np.sum(1 / s), rel=1e-13) == r.estimate
        assert C.m3_paired(d, 3.0 * s).p == r.p and C.m3_paired(-d, s).p == r.p
        if J >= 2:
            ref = stats.permutation_test((u,), lambda x, axis: x.sum(axis=axis), permutation_type="samples",
                                         vectorized=True, n_resamples=np.inf, alternative="two-sided")
            assert r.p == pytest.approx(ref.pvalue, rel=1e-12)
    assert C.sign_flip_count([0.5, -0.25, 1.0]) == (4, 8)             # |sum| = 1.25: + - + and + + + and mirrors


def test_m3_minimum_p_and_sixteen_donors():
    g = rng("test.cond.comparators.m3.min")
    for J in range(1, 17):
        r = C.m3_paired(g.uniform(0.5, 1.5, J), g.uniform(0.004, 0.04, J))     # every difference positive
        assert r.exact and r.n_exceed == 2 and r.p == 2.0 ** (1 - J) and r.reject == (J >= 6)
    d, s = g.normal(0, 0.2, 16), g.uniform(0.004, 0.04, 16)
    u = d / s
    signs = 1.0 - 2.0 * ((np.arange(1 << 16)[:, None] >> np.arange(16)) & 1)
    count = int(np.sum(np.abs(signs @ u) >= abs(u.sum()) - 1e-12 * np.abs(u).sum()))
    r = C.m3_paired(d, s)                                              # no generator: nothing is drawn
    assert r.exact and r.n_draws == 65536 and r.n_exceed == count and r.p == count / 65536
    assert C.m3_paired(np.zeros(5), np.full(5, 0.01)).p == 1.0


@pytest.mark.parametrize("form,B,h", [("simulation", 1999, 20), ("application", 9999, None)])
def test_m3_random_form_from_its_stream(form, B, h):
    g = rng("test.cond.comparators.m3.random")
    for J, shift in ((17, 0.0), (24, 0.12), (35, 0.3)):
        s = g.uniform(0.004, 0.04, J)
        d = g.normal(shift, np.sqrt(s + 0.02))
        label = f"test.cond.comparators.m3.rep{J}.m3"
        r = C.m3_paired(d, s, rng(label), form)
        u = d / s
        signs = 1.0 - 2.0 * rng(label).integers(0, 2, size=(B, J), dtype=np.uint8)
        exceed = [abs(np.dot(row, u)) >= abs(u.sum()) - 1e-12 * np.abs(u).sum() for row in signs]
        expected = slow_sequential(exceed, h if h else B + 1)
        assert not r.exact and (r.p, r.n_draws, r.n_exceed, r.stopped) == expected
        assert r == C.m3_paired(d, s, rng(label), form)               # the same stream, the same result
        assert r.stopped == (form == "simulation" and shift == 0.0) and (r.stopped or r.n_draws == B)
    with pytest.raises(ValueError):
        C.m3_paired(d, s)                                              # more than 16 donors need a generator
    with pytest.raises(ValueError):
        C.m3_paired(d, s, g, form="other")


def test_m3_rows_and_degenerate_inputs():
    g = rng("test.cond.comparators.m3.rows")
    zeta, v, state, donor = draw_rows(g, 4, 10, 0.8)
    d, s, donors = C.paired_differences(zeta, v, state, donor, 1, 2)
    assert C.m3(zeta, v, state, donor, 1, 2) == C.m3_paired(d, s) and donors.size <= 10
    r = C.m3([0.4, 0.1], [0.01] * 2, [1, 2], [1, 2], 1, 2)            # no donor with both states
    assert r.status == C.UNTESTABLE and r.reject is None and r.n_units == 0
    assert C.m3_paired([0.1, math.nan], [0.02, 0.02]).status == C.BAD_VALUES
    assert C.m3_paired([0.1, 0.2], [0.02, -1.0]).status == C.BAD_VALUES


# ----------------------------------------------------------------------------
# M1
# ----------------------------------------------------------------------------


def test_m1_kernel_against_reference_and_stats():
    g = rng("test.cond.comparators.m1.kernel")
    Y, state, _ = draw_cells(g, 3, 40, mean=(0.6, 1.5), libs=[3000.0, 5000.0, 8000.0])     # zeros and other ties
    lib = Y.sum(axis=1).astype(float)
    xa, xb = (np.log1p(1e4 * Y[:, i] / lib) for i in (0, 1))
    labels = np.vstack([state == 1] + [g.permutation(state == 1) for _ in range(30)]).astype(np.uint8)
    labels[-1] = 0
    labels[-1, :3] = 1                                                 # three cells: gene a may be all zero
    runs = [np.unique(x, return_inverse=True) for x in (xa, xb)]
    t = C._m1_kernel(runs[0][1].astype(np.int64), runs[0][0].size, runs[1][1].astype(np.int64), runs[1][0].size,
                     labels, 0.999)
    ref = np.array([C.m1_statistic(xa, xb, row) for row in labels])
    assert np.array_equal(np.isnan(t), np.isnan(ref)) and np.isfinite(t[:-1]).all()
    assert t[np.isfinite(t)] == pytest.approx(ref[np.isfinite(ref)], abs=1e-10)
    # the observed statistic is the scale-O statistic of each state's pooled cells
    z = [ST.fisher_z(ST.block_r(ST.Block(counts=Y[state == s, :2].T, lib=lib[state == s]), [0, 1], "O")[0], "O")[0]
         for s in (1, 2)]
    assert t[0] == pytest.approx(z[0] - z[1], abs=1e-12)


def test_m1_against_direct_loop():
    g = rng("test.cond.comparators.m1.loop")
    Y, state, _ = draw_cells(g, 4, 50, rho=(0.9, 0.0), mean=(8.0, 12.0))
    extra = g.poisson(1.0, size=(30, 3)) + np.array([0, 0, 4000])     # cells of a third state: left out
    Y_all = np.vstack([Y[:200], extra, Y[200:]])
    state_all = np.concatenate([state[:200], np.full(30, 3), state[200:]])
    lib = Y.sum(axis=1).astype(float)
    xa, xb = (np.log1p(1e4 * Y[:, i] / lib) for i in (0, 1))
    for B in (19, 199):
        label = f"test.cond.comparators.m1.rep{B}.m1"
        r = C.m1(Y_all[:, 0], Y_all[:, 1], Y_all.sum(axis=1), state_all, 1, 2, rng(label), B)
        gen, first = rng(label), (state == 1).astype(np.uint8)
        t_obs = C.m1_statistic(xa, xb, first)
        b = sum(abs(C.m1_statistic(xa, xb, gen.permutation(first))) >= abs(t_obs) for _ in range(B))
        assert r.ok and r.statistic == pytest.approx(t_obs, abs=1e-12) and r.n_units == 400
        assert (r.p, r.n_draws, r.n_exceed) == ((1 + b) / (B + 1), B, b) and r.reject == (r.p <= 0.05)
        assert r.info == {"n_k": 200, "n_l": 200, "undefined": 0}
    assert r.statistic > 0.3 and r.p == 1 / 200                       # correlated in state 1 only
    swapped = C.m1(Y[:, 0], Y[:, 1], lib, state, 2, 1, rng(label))
    assert swapped.statistic == pytest.approx(-r.statistic, abs=1e-12)


def test_m1_degenerate_inputs():
    g = rng("test.cond.comparators.m1.bad")
    Y, state, _ = draw_cells(g, 2, 30)
    lib = Y.sum(axis=1).astype(float)
    r = C.m1(Y[:, 0], Y[:, 1], lib, np.where(np.arange(120) < 119, 1, 2), 1, 2, g)       # one cell in state 2
    assert r.status == C.UNTESTABLE and r.reject is None
    assert C.m1(Y[:, 0], Y[:, 1], lib, state, 1, 5, g).status == C.UNTESTABLE             # no cell of state 5
    r = C.m1(np.where(state == 1, 0, Y[:, 0]), Y[:, 1], lib, state, 1, 2, g)             # gene a all zero in state 1
    assert r.status.startswith("no statistic") and math.isnan(r.p)
    assert C.m1(Y[:, 0], Y[:, 1], np.where(np.arange(120) == 7, 0.0, lib), state, 1, 2, g).status.startswith("a count")
    with pytest.raises(ValueError):
        C.m1(Y[:, 0], Y[:5, 1], lib, state, 1, 2, g)


# ----------------------------------------------------------------------------
# memento
# ----------------------------------------------------------------------------


def test_memento_wrapper():
    memento = pytest.importorskip("memento")
    g = rng("test.cond.comparators.memento")
    label = "test.cond.comparators.memento.rep0.memento"
    assert C.memento_seed(label) == seed_for(label) % 2 ** 32
    # a tiny dataset with a clear difference: correlation 0.8 in state 1, none in state 2; 5 donors, 60 cells each
    Y, state, donor = draw_cells(g, 5, 60, rho=(0.8, 0.0), mean=(4.0, 6.0))
    kwargs = dict(num_boot=300)
    before = np.random.get_state()[1].copy()
    r = C.memento_test(Y, state, donor, 1, 2, label, **kwargs)
    assert r.ok and r.method == "memento" and r.n_units == 5 and r.n_draws == 300 and r.info["groups"] == 10
    assert r.estimate > 0.2 and 0 <= r.p < 0.05 and r.reject and r.statistic == pytest.approx(r.estimate / r.se)
    again = C.memento_test(Y, state, donor, 1, 2, label, **kwargs)
    assert (again.p, again.estimate, again.se) == (r.p, r.estimate, r.se)            # the seed fixes the result
    other = C.memento_test(Y, state, donor, 1, 2, label + "x", **kwargs)
    assert other.p != r.p and other.estimate == r.estimate                           # another stream, other draws
    assert np.array_equal(before, np.random.get_state()[1])           # the global generator is not used
    back = C.memento_test(Y, state, donor, 2, 1, label, **kwargs)
    assert back.estimate == pytest.approx(-r.estimate, rel=1e-9)
    # the size factors are the package's formula with every column in its mask
    from scipy.sparse import csr_matrix
    ref = memento.estimator._estimate_size_factor(csr_matrix(Y.astype(float)), "hyper_relative", shrinkage=0.5,
                                                  mask=np.ones(3, dtype=bool))
    assert C.memento_size_factors(Y) == pytest.approx(ref, rel=1e-12)
    # the package's own choice of genes on three columns takes the counts of the pair itself.  With genes that
    # most cells express the call returns (a decision, or 'untestable' when a gene divided by its own counts has no
    # positive variance estimate and memento's filter drops it); with sparse genes the size factors are not
    # finite, which is reported as a failure
    assert C.memento_test(Y, state, donor, 1, 2, label, size_genes="package", **kwargs).status in (C.DECIDED,
                                                                                                  C.UNTESTABLE)
    sparse, s2, d2 = draw_cells(g, 5, 60, mean=(0.3, 0.4))
    failed = C.memento_test(sparse, s2, d2, 1, 2, label, size_genes="package", **kwargs)
    assert failed.status.startswith("failed: size factors") and failed.reject is None and math.isnan(failed.p)
    assert C.memento_test(sparse, s2, d2, 1, 2, label, **kwargs).ok
    # degenerate inputs
    none = Y.copy()
    none[:, 0] = 0                                                     # gene a is not expressed: filtered
    r = C.memento_test(none, state, donor, 1, 2, label, **kwargs)
    assert r.status == C.UNTESTABLE and "filter" in r.note and r.reject is None
    assert C.memento_test(Y, state, donor, 1, 9, label).status == C.UNTESTABLE       # no cell of state 9
    split = np.where(state == 1, donor, donor + 100)                   # no donor has both states
    assert C.memento_test(Y, state, split, 1, 2, label, **kwargs).note.startswith("no donor")
    cell_level = C.memento_test(Y, state, split, 1, 2, label, donor_effects=False, **kwargs)   # the placebo form
    assert cell_level.ok and cell_level.estimate > 0.2 and cell_level.info["groups"] == 10
    few = C.memento_test(Y[::20], state[::20], donor[::20], 1, 2, label, **kwargs)   # 3 cells per group: memento
    assert few.status == C.UNTESTABLE and few.info["groups"] == 0                    # keeps groups of 10 cells
    # an error inside the package is reported, not raised (its setup asserts a capture rate below 1)
    failed = C.memento_test(Y, state, donor, 1, 2, label, capture_rate=1.5, **kwargs)
    assert failed.status == "failed: AssertionError" and failed.reject is None and math.isnan(failed.p)
    with pytest.raises(ValueError):
        C.memento_test(Y, state, donor, 1, 2, label, size_genes="other")


def test_memento_missing_package_is_reported(monkeypatch):
    # the module imports without memento (the import is inside the function); a missing package is a failure status
    monkeypatch.setitem(sys.modules, "memento", None)
    Y, state, donor = draw_cells(rng("test.cond.comparators.memento.missing"), 2, 20)
    r = C.memento_test(Y, state, donor, 1, 2, "test.cond.comparators.memento.missing.memento")
    assert r.status == "failed: ModuleNotFoundError" and r.reject is None and r.row()["decision"] is None
