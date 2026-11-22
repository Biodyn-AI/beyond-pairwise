"""Tests of ``sagmb.cond.stage2`` (C1 stage 2, key ``cond.stage2``).

Three independent references:

* clubSandwich and metafor values of eight small unbalanced designs (``fixtures/cond_stage2/clubsandwich_cr2.json``,
  written by ``make_fixtures.R`` in that folder; the tests read the JSON and need no R): the moment tau^2 and Q,
  the state means, the CR2 covariance, the Satterthwaite df of the means and of the contrasts, the contrast t
  interval and p-value, the TREAT p-value from R's pt, the HTZ omnibus of equal means and of given contrast
  values, and the same with unit weights;
* :func:`dense_reference`, the matrix formulas of Pustejovsky and Tipton (2018) and Tipton and Pustejovsky (2015)
  written out densely, without the one-hot structure that the module uses;
* closed forms and hand arithmetic (tau^2 on a tiny design, a weighted least-squares solve, the t distribution
  through the incomplete beta function).

The compiled kernel is compared with the plain path on 1,000 random designs to 1e-10, the unit test that
``sim.cond_s4b`` asks for: it compares two implementations and computes no rate.  A second comparison takes 1,500
designs with fewer donors than constraints, where the covariance of the constraints is singular and the omnibus
has no statistic in either path.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import special, stats

from sagmb.common import rng
from sagmb.cond import multiplicity
from sagmb.cond import stage2 as S2

FIXTURE = Path(__file__).parent / "fixtures" / "cond_stage2" / "clubsandwich_cr2.json"
DESIGNS = json.loads(FIXTURE.read_text())["designs"]
M = 0.1


def close(a, b, tol=1e-9):
    """Equal to a relative tolerance (absolute below 1), with NaN in the same places."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b))
    ok = ~np.isnan(a)
    assert np.all(np.abs(a[ok] - b[ok]) <= tol * np.maximum(1.0, np.abs(b[ok]))), (a, b)


def draw_design(g, K, J, p_row, min_rows=2):
    """Donor-state rows of one edge as the summary-level simulation draws them: an incomplete donor x state
    incidence, v-hat = max(1/(n - 3), v chi2_19/19), a donor and a donor-state effect.  Codes are not 0..K-1."""
    while True:
        inc = g.random((J, K)) < p_row
        if inc.sum(axis=0).min() >= min_rows and inc.sum(axis=1).min() >= 1:
            break
    j, k = np.nonzero(inc)
    n = np.clip(np.round(200 * g.lognormal(0, 0.5, j.size)), 50, 500)
    v_true = 1.06 / (n - 3)
    v_hat = np.maximum(1 / (n - 3), v_true * g.chisquare(19, j.size) / 19)
    tau = g.choice([0.0, 0.05, 0.10])
    zeta = (0.3 + 0.1 * g.normal(size=K)[k] + g.normal(0, tau / math.sqrt(2), J)[j]
            + g.normal(0, tau / math.sqrt(2), j.size) + g.normal(0, np.sqrt(v_true)))
    perm = g.permutation(j.size)
    return zeta[perm], v_hat[perm], (3 * k + 2)[perm], (7 * j - 5)[perm]


def contrast_matrix(K):
    C = np.full((K, K), -1.0 / (K - 1))
    np.fill_diagonal(C, 1.0)
    return C


def dense_reference(zeta, v, state, donor, weights=None):
    """Stage 2 by the matrix formulas of the papers: DerSimonian-Laird tau^2 through the residual projection,
    CR2 adjustment matrices A_j = D_j' B_j^(+1/2) D_j with B_j = D_j (I - H)_j Phi (I - H)_j' D_j', the cluster
    matrices G_j = M X_j' W_j A_j (I - H)_j, and from them the Satterthwaite and HTZ degrees of freedom."""
    zeta, v = np.asarray(zeta, dtype=float), np.asarray(v, dtype=float)
    states, k = np.unique(state, return_inverse=True)
    donors, j = np.unique(donor, return_inverse=True)
    N, K = zeta.size, states.size
    X = np.eye(K)[k]
    W0 = np.diag(1 / v)
    P0 = W0 - W0 @ X @ np.linalg.inv(X.T @ W0 @ X) @ X.T @ W0
    Q = float(zeta @ P0 @ zeta)
    tau2 = max(0.0, (Q - (N - K)) / np.trace(P0))
    w = 1 / (v + tau2) if weights is None else np.asarray(weights, dtype=float)
    W, Phi = np.diag(w), np.diag(1 / w)
    Mb = np.linalg.inv(X.T @ W @ X)
    mu = Mb @ X.T @ W @ zeta
    IH = np.eye(N) - X @ Mb @ X.T @ W
    e = zeta - X @ mu
    V, G, A = np.zeros((K, K)), [], []
    for d in range(donors.size):
        idx = np.flatnonzero(j == d)
        Dj = np.linalg.cholesky(Phi[np.ix_(idx, idx)]).T
        Bj = Dj @ IH[idx] @ Phi @ IH[idx].T @ Dj.T
        ev, U = np.linalg.eigh((Bj + Bj.T) / 2)
        root = np.array([1 / math.sqrt(x) if x > 1e-12 * ev.max() else 0.0 for x in ev])
        Aj = Dj.T @ (U * root) @ U.T @ Dj
        Ej = Mb @ X[idx].T @ W[np.ix_(idx, idx)] @ Aj
        V += Ej @ np.outer(e[idx], e[idx]) @ Ej.T
        G.append(Ej @ IH[idx])
        A.append(Aj)
    G, phi = np.array(G), 1 / w

    def satterthwaite(c):
        g = np.einsum("k,jkn->jn", np.asarray(c, dtype=float), G)
        Gam = (g * phi) @ g.T
        return float(np.trace(Gam) ** 2 / np.sum(Gam ** 2))

    def htz(C, d):
        C, q = np.asarray(C, dtype=float), len(C)
        Omega = C @ Mb @ X.T @ W @ Phi @ W @ X @ Mb @ C.T
        ev, U = np.linalg.eigh(Omega)
        Gt = np.einsum("sk,jkn->jsn", (U / np.sqrt(ev)) @ U.T @ C, G)
        T = np.einsum("jsn,n,ltn->jlst", Gt, phi, Gt)
        total = np.sum(np.einsum("jlss->jl", T) ** 2) + np.einsum("jlst,jlts->", T, T)
        eta = q * (q + 1) / total
        r = C @ mu - np.asarray(d, dtype=float)
        wald = float(r @ np.linalg.solve(C @ V @ C.T, r))
        return (eta - q + 1) / (eta * q) * wald, eta

    return dict(tau2=tau2, Q=Q, mu=mu, V=V, A=A, satterthwaite=satterthwaite, htz=htz, states=states)


# ----------------------------------------------------------------------------
# tau^2 and the weighted fit
# ----------------------------------------------------------------------------


def test_moment_tau2_by_hand():
    # state 0: two rows with v = 0.01 (w0 = 100), values 0.1 and 0.5: mean 0.3, Q = 100 (0.04 + 0.04) = 8
    # state 1: three rows with v = 0.02 (w0 = 50), values 0.2, 0.2, 0.5: mean 0.3, Q = 50 (0.01 + 0.01 + 0.04) = 3
    # denominator: (200 + 150) - (2 * 100^2 / 200 + 3 * 50^2 / 150) = 350 - 150 = 200; N - K = 3
    zeta = [0.1, 0.5, 0.2, 0.2, 0.5]
    v = [0.01, 0.01, 0.02, 0.02, 0.02]
    state, donor = [0, 0, 1, 1, 1], [0, 1, 0, 1, 2]
    f = S2.fit(zeta, v, state, donor)
    assert f.ok and f.status == "ok" and (f.n_rows, f.n_donors) == (5, 3)
    assert f.Q == pytest.approx(11.0, rel=1e-12)
    assert f.tau2 == pytest.approx((11.0 - 3.0) / 200.0, rel=1e-12)
    close(f.w, [1 / 0.05] * 2 + [1 / 0.06] * 3, 1e-12)
    close(f.mu, [0.3, 0.3], 1e-12)
    # ten times the variances: Q = 1.1 < N - K, so the estimate is at its floor
    f0 = S2.fit(zeta, [10 * x for x in v], state, donor)
    assert f0.Q == pytest.approx(1.1, rel=1e-12) and f0.tau2 == 0.0
    # a given tau^2 or given weights replace the estimate
    assert S2.fit(zeta, v, state, donor, tau2=0.5).tau2 == 0.5
    fw = S2.fit(zeta, v, state, donor, weights=np.ones(5))
    assert math.isnan(fw.tau2) and fw.Q == pytest.approx(11.0, rel=1e-12)
    close(fw.mu, [0.3, 0.3], 1e-12)
    with pytest.raises(ValueError):
        S2.fit(zeta, v, state, donor, tau2=0.1, weights=np.ones(5))


def test_fit_is_weighted_least_squares():
    g = rng("test.cond.stage2.lstsq")
    for K, J in ((2, 6), (4, 9), (7, 12)):
        zeta, v, state, donor = draw_design(g, K, J, 0.7)
        f = S2.fit(zeta, v, state, donor)
        X = (state[:, None] == f.states[None, :]).astype(float)
        root = np.sqrt(f.w)
        beta = np.linalg.lstsq(X * root[:, None], zeta * root, rcond=None)[0]
        close(f.mu, beta, 1e-11)
        close(f.w, 1 / (v + f.tau2), 1e-13)
        close(f.resid, zeta - X @ beta, 1e-11)
        assert np.array_equal(f.states[f.k], state) and np.array_equal(f.donors[f.j], donor)


# ----------------------------------------------------------------------------
# clubSandwich fixtures and the dense formulas
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("design", DESIGNS, ids=[d["name"] for d in DESIGNS])
def test_against_clubsandwich(design):
    x = design
    args = (x["zeta"], x["v"], x["state"], x["donor"])
    K = len(x["mu"])
    for f, ref in ((S2.fit(*args), x), (S2.fit(*args, weights=np.ones(len(x["zeta"]))), x["ols"])):
        assert f.ok
        if ref is x:
            for key in ("tau2", "tau2_metafor"):
                assert f.tau2 == pytest.approx(x[key], abs=1e-12)
            for key in ("Q", "QE_metafor"):
                assert f.Q == pytest.approx(x[key], rel=1e-10)
            close(f.w, x["w"])
        close(f.mu, ref["mu"])
        close(f.V / np.max(np.abs(ref["V"])), np.array(ref["V"]) / np.max(np.abs(ref["V"])))
        means = [S2.linear(f, np.eye(K)[i], m=0.0) for i in range(K)]
        close([c.se for c in means], ref["mean_se"])
        close([c.df for c in means], ref["mean_df"])
        close([c.p for c in means], ref["mean_p"])
        cs = [S2.contrast(f, k, M) for k in f.states]
        for name, key in (("delta", "est"), ("se", "se"), ("df", "df"), ("p", "p"), ("p_treat", "p_treat")):
            close([getattr(c, name) for c in cs], ref["contrast"][key])
        close([c.lo for c in cs], ref["contrast"]["lo"], 1e-8)
        close([c.hi for c in cs], ref["contrast"]["hi"], 1e-8)
        assert [c.testable for c in cs] == [d >= 4 for d in ref["contrast"]["df"]]
        for om, r in ((S2.omnibus(f), ref["omnibus"]),
                      (S2.omnibus(f, ref["omnibus_delta0"]["delta0"]), ref["omnibus_delta0"])):
            assert om.df1 == r["df1"] == K - 1
            # without denominator df clubSandwich prints F = 0 and no p-value; the module has no statistic there
            close([om.F, om.df2], [r["F"] if r["df2"] > 0 else math.nan, r["df2"]])
            close(om.p, math.nan if r["p"] is None else r["p"])
            assert om.testable == (r["df2"] >= 4) and om.ok == (r["df2"] > 0)
            assert (r["df2"] > 0) or (r["F"] == 0 and r["p"] is None)
        close(S2.omnibus(f).eta, ref["omnibus"]["eta"])


def test_fixtures_cover_the_cases():
    df = np.concatenate([d["contrast"]["df"] for d in DESIGNS])
    assert (df < 4).any() and (df >= 4).any()
    assert any(d["tau2"] == 0 for d in DESIGNS) and any(d["tau2"] > 0 for d in DESIGNS)
    assert any(d["omnibus"]["df2"] >= 4 for d in DESIGNS) and any(d["omnibus"]["df2"] < 0 for d in DESIGNS)
    one_row = [np.bincount(d["donor"]).tolist().count(1) for d in DESIGNS]
    assert max(one_row) >= 1 and {len(d["mu"]) for d in DESIGNS} >= {2, 3, 4, 5, 8}


def test_against_dense_formulas():
    g = rng("test.cond.stage2.dense")
    cases = [draw_design(g, K, J, p) for K, J, p in ((2, 5, 0.8), (3, 6, 0.7), (4, 7, 0.6), (6, 9, 0.7), (9, 8, 0.8))]
    # a donor with a single row, and donors that each sit in one state only
    cases.append((np.array([0.21, 0.35, 0.18, 0.40, 0.25, 0.31, 0.5]), np.array([.01, .02, .01, .03, .02, .01, .02]),
                  np.array([0, 1, 0, 1, 0, 1, 0]), np.array([0, 0, 1, 1, 2, 2, 3])))
    seen = {True: 0, False: 0}
    for n_case, (zeta, v, state, donor) in enumerate(cases):
        for weights in (None, np.ones(zeta.size)):
            f = S2.fit(zeta, v, state, donor, weights=weights)
            ref = dense_reference(zeta, v, state, donor, weights)
            K = f.states.size
            if weights is None:
                assert f.tau2 == pytest.approx(ref["tau2"], abs=1e-12) and f.Q == pytest.approx(ref["Q"], rel=1e-10)
            close(f.mu, ref["mu"])
            close(f.V / np.abs(ref["V"]).max(), ref["V"] / np.abs(ref["V"]).max())
            for (rows, Aj), Aref in zip(f.adjustment_matrices(), ref["A"]):
                assert np.array_equal(f.j[rows], np.full(rows.size, f.j[rows[0]]))
                close(Aj, Aref)
            C = contrast_matrix(K)
            for c in list(C) + [g.normal(size=K), np.eye(K)[0]]:
                assert S2.linear(f, c).df == pytest.approx(ref["satterthwaite"](c), rel=1e-9)
            # the omnibus through other constraints than the module's: K - 1 of the K contrasts
            delta0 = g.normal(0, 0.05, K)
            delta0 -= delta0.mean()
            for d0 in (None, delta0):
                F, eta = ref["htz"](C[:K - 1], np.zeros(K - 1) if d0 is None else d0[:K - 1])
                om = S2.omnibus(f, d0)
                seen[om.ok] += 1
                if om.ok:
                    assert eta - (K - 1) + 1 > 0
                    close([om.F, om.eta, om.df2], [F, eta, eta - (K - 1) + 1], 1e-8)
                else:               # no denominator df (case 4: as many donors as constraints): no statistic
                    assert om.df2 == pytest.approx(eta - (K - 1) + 1, rel=1e-8) and om.df2 <= 0
                    assert math.isnan(om.F) and math.isnan(om.p) and om.eta == pytest.approx(eta, rel=1e-8)
    assert seen[True] >= 12 and seen[False] >= 4
    assert S2.fit(*cases[-1]).adjustment_matrices()[3][1].shape == (1, 1)


# ----------------------------------------------------------------------------
# Contrast: t, interval, TREAT, testability
# ----------------------------------------------------------------------------


def t_cdf(x, df):
    """Student t distribution function through the regularised incomplete beta function."""
    tail = 0.5 * special.betainc(df / 2, 0.5, df / (df + x * x))
    return tail if x < 0 else 1 - tail


def test_contrast_t_interval_and_treat_formula():
    g = rng("test.cond.stage2.treat")
    zeta, v, state, donor = draw_design(g, 4, 10, 0.8)
    f = S2.fit(zeta, v, state, donor)
    for k in f.states:
        c0 = S2.contrast(f, k, 0.0)
        pos = int(np.searchsorted(f.states, k))
        others = np.delete(f.mu, pos)
        assert c0.delta == pytest.approx(f.mu[pos] - others.mean(), rel=1e-12)
        cvec = contrast_matrix(4)[pos]
        assert c0.se == pytest.approx(math.sqrt(cvec @ f.V @ cvec), rel=1e-12)
        assert c0.t == pytest.approx(c0.delta / c0.se, rel=1e-13)
        assert c0.p == pytest.approx(2 * t_cdf(-abs(c0.t), c0.df), rel=1e-10)
        assert c0.p_treat == c0.p                      # m = 0 is the point null
        half = stats.t.ppf(0.975, c0.df) * c0.se
        assert (c0.lo, c0.hi) == pytest.approx((c0.delta - half, c0.delta + half), rel=1e-10)
        previous = c0.p
        for m in (0.05, 0.1, 0.2):
            c = S2.contrast(f, k, m)
            want = t_cdf(-(abs(c.t) - m / c.se), c.df) + t_cdf(-(abs(c.t) + m / c.se), c.df)
            assert c.p_treat == pytest.approx(want, rel=1e-10)
            assert c.p_treat > previous and (c.delta, c.se, c.df, c.p) == (c0.delta, c0.se, c0.df, c0.p)
            previous = c.p_treat
    assert S2.contrast(f, f.states[0]).p_treat == S2.contrast(f, f.states[0], S2.M_FISHER_Z).p_treat
    assert S2.M_FISHER_Z == 0.1 and S2.ALPHA == 0.05
    with pytest.raises(ValueError):
        S2.contrast(f, 12345)
    with pytest.raises(ValueError):
        S2.contrast(f, f.states[0], -0.1)
    with pytest.raises(ValueError):
        S2.linear(f, np.ones(3))


def test_treat_p_is_cut_at_one_in_both_paths(monkeypatch):
    # The two tails of TREAT sum to 1 at t = 0, and their rounded values can sum to 1 + 2^-52 (met once in 2e7
    # random cases below 4 df).  Here the distribution function is replaced by one whose two values sum to exactly
    # that, so the cut is reached whatever the platform rounds.
    lo = 0.4
    hi = float(np.nextafter(np.nextafter(0.6, 1.0), 1.0))
    assert lo + hi == 1.0000000000000002
    monkeypatch.setattr(S2, "stdtr", lambda df, x: np.where(np.asarray(x) < 0, lo, hi))
    zeta = np.array([0.1, 0.3, 0.2, 0.4, 0.3, 0.1, 0.4, 0.2])          # the two state means are equal: t = 0
    v, state, donor = np.full(8, 0.01), np.repeat([0, 1], 4), np.tile(np.arange(4), 2)
    f = S2.fit(zeta, v, state, donor)
    c = S2.contrast(f, 0)
    assert c.delta == 0.0 and c.se > 0 and c.t == 0.0 and c.p_treat == 1.0
    assert S2.linear(f, [1.0, -1.0]).p_treat == 1.0
    assert S2._contrast_stats(0.0, 0.05, 3.0, 0.1).p_treat == 1.0
    many = S2.fit_many(zeta, v, state, donor, [0, 8])
    assert many.p_treat.tolist() == [1.0, 1.0] and many.t.tolist() == [0.0, 0.0]
    # the screen takes no value above 1: it accepts these as they are
    multiplicity.screen(many.p_treat[:1], [0, 1])
    with pytest.raises(ValueError):
        multiplicity.screen([lo + hi], [0, 1])
    monkeypatch.undo()
    # with the real distribution function: at t = 0 the sum is 1, and never above it on a grid below and above 4 df
    for df in np.linspace(1.05, 12.0, 40):
        for shift in np.linspace(0.05, 4.0, 60):
            for t in (0.0, 1e-17, 2.1e-16):
                assert S2._contrast_stats(t * 0.05, 0.05, float(df), shift * 0.05).p_treat <= 1.0


def test_two_states_are_one_test():
    g = rng("test.cond.stage2.two_states")
    zeta, v, state, donor = draw_design(g, 2, 9, 0.8)
    f = S2.fit(zeta, v, state, donor)
    a, b = (S2.contrast(f, k) for k in f.states)
    assert a.delta == -b.delta and a.t == -b.t and (a.lo, a.hi) == (-b.hi, -b.lo)
    assert (a.se, a.df, a.p, a.p_treat, a.testable) == (b.se, b.df, b.p, b.p_treat, b.testable)
    om = S2.omnibus(f)                               # HTZ with q = 1 is the contrast t
    assert om.df1 == 1 and om.F == pytest.approx(a.t ** 2, rel=1e-10)
    assert om.df2 == pytest.approx(a.df, rel=1e-10) and om.p == pytest.approx(a.p, rel=1e-9)
    many = S2.fit_many(zeta, v, state, donor, [0, zeta.size])
    index, ptr = many.family()
    assert many.testable.tolist() == [True, True] and index.tolist() == [0] and ptr.tolist() == [0, 1]


def test_not_testable_below_four_df_keeps_p():
    x = next(d for d in DESIGNS if d["name"] == "k3_j4_complete_low_df")
    f = S2.fit(x["zeta"], x["v"], x["state"], x["donor"])
    for k in f.states:
        c = S2.contrast(f, k)
        assert not c.testable and c.ok and c.df < 4
        assert 0 < c.p < 1 and 0 < c.p_treat < 1 and c.lo < c.delta < c.hi
    om = S2.omnibus(f)
    assert not om.testable and om.ok and 0 < om.p < 1 and om.df2 < 4
    # five donors with both states and unit weights: the df is exactly J - 1 = 4, whatever the rounding
    g = rng("test.cond.stage2.df4")
    for _ in range(20):
        fit5 = S2.fit(g.normal(size=10), np.full(10, 0.01), np.repeat([0, 1], 5), np.tile(np.arange(5), 2),
                      weights=np.full(10, g.uniform(0.5, 50)))
        c = S2.contrast(fit5, 0)
        assert c.df == pytest.approx(4.0, abs=1e-12) and c.testable


def test_degenerate_designs_fail_without_raising():
    nan = math.nan
    # one donor per state: every leverage is 1 and nothing is left to estimate a variance from
    f = S2.fit([0.2, 0.3, 0.4], [0.01, 0.01, 0.01], [0, 1, 2], [0, 1, 2])
    assert not f.ok and f.status == S2.STATUS[2] and np.isnan(f.mu).all() and np.isnan(f.V).all()
    assert f.states.tolist() == [0, 1, 2] and f.n_rows == 3 and f.n_donors == 3
    c, om = S2.contrast(f, 1), S2.omnibus(f)
    assert not c.ok and not c.testable and math.isnan(c.p) and math.isnan(c.p_treat) and math.isnan(c.delta)
    assert not om.ok and not om.testable and math.isnan(om.p) and math.isnan(S2.c_score(f))
    # one state with a single row among complete ones fails too
    assert not S2.fit([0.2, 0.3, 0.4, 0.1, 0.2], [0.01] * 5, [0, 0, 1, 1, 2], [0, 1, 0, 1, 0]).ok
    # zero variance: the fit exists, the statistics do not
    z = S2.fit([0.2, 0.2, 0.2, 0.3, 0.3, 0.3], [0.01] * 6, [0, 0, 0, 1, 1, 1], [0, 1, 2, 0, 1, 2])
    assert z.ok and np.all(z.V == 0) and z.tau2 == 0
    c, om = S2.contrast(z, 0), S2.omnibus(z)
    assert c.delta == pytest.approx(-0.1) and c.se == 0 and not c.ok and not c.testable and math.isnan(c.p)
    assert not om.ok and not om.testable and math.isnan(om.F)
    # with six donors the df reach the floor: a testable contrast and omnibus without a statistic
    z6 = S2.fit([0.2] * 6 + [0.3] * 6, [0.01] * 12, [0] * 6 + [1] * 6, list(range(6)) * 2)
    c, om = S2.contrast(z6, 0), S2.omnibus(z6)
    assert c.df == pytest.approx(5.0) and c.testable and not c.ok and math.isnan(c.t) and math.isnan(c.p_treat)
    assert om.df2 == pytest.approx(5.0) and om.testable and not om.ok and math.isnan(om.p)
    many6 = S2.fit_many(z6.zeta, z6.v, [0] * 6 + [1] * 6, list(range(6)) * 2, [0, 12])
    assert many6.testable.tolist() == [True, True] and np.isnan(many6.p_treat).all() and many6.omnibus_testable[0]
    assert many6.family()[0].tolist() == [0] and math.isnan(many6.point_null_p()[0]) and many6.failed.tolist() == [True]
    # values or variances that are not usable, and no row at all
    rows = ([0, 0, 1, 1], [0, 1, 0, 1])
    for zeta, v in (([0.1, nan, 0.2, 0.3], [0.01] * 4), ([0.1, 0.2, 0.2, 0.3], [0.01, 0.0, 0.01, 0.01]),
                    ([0.1, 0.2, 0.2, 0.3], [0.01, -1.0, 0.01, 0.01]), ([0.1, 0.2, math.inf, 0.3], [0.01] * 4)):
        bad = S2.fit(zeta, v, *rows)
        assert not bad.ok and bad.status == S2.STATUS[1] and not S2.contrast(bad, 0).ok
    assert not S2.fit([], [], [], []).ok
    assert not S2.fit([0.1, 0.2, 0.2, 0.3], [0.01] * 4, *rows, weights=[1, 1, 0, 1]).ok
    # one state: the mean and its variance exist, a contrast and an omnibus do not
    one = S2.fit([0.1, 0.2, 0.4], [0.01] * 3, [5, 5, 5], [0, 1, 2])
    assert one.ok and one.V.shape == (1, 1) and S2.linear(one, [1.0], 0.0).df == pytest.approx(2.0)
    assert not S2.contrast(one, 5).ok and not S2.omnibus(one).ok and math.isnan(S2.c_score(one))
    # the same edges through the kernel
    zeta = [0.2, 0.3, 0.4] + [0.2, 0.2, 0.2, 0.3, 0.3, 0.3] + [0.1, nan, 0.2, 0.3] + [0.1, 0.2, 0.4]
    v = [0.01] * len(zeta)
    state = [0, 1, 2] + [0, 0, 0, 1, 1, 1] + [0, 0, 1, 1] + [5, 5, 5]
    donor = [0, 1, 2] + [0, 1, 2, 0, 1, 2] + [0, 1, 0, 1] + [0, 1, 2]
    many = S2.fit_many(zeta, v, state, donor, [0, 3, 9, 13, 13, 16])
    assert many.ok.tolist() == [False, True, False, False, True] and many.status.tolist() == [2, 0, 1, 1, 0]
    assert many.n_states.tolist() == [3, 2, 2, 0, 1] and many.state_ptr.tolist() == [0, 3, 5, 7, 7, 8]
    assert not many.testable.any() and np.isnan(many.p).all() and np.isnan(many.p_omnibus).all()
    assert many.se[3:5].tolist() == [0.0, 0.0] and many.mu[7] == pytest.approx(one.mu[0])
    assert many.family()[1].tolist() == [0] * 6 and np.isnan(many.point_null_p()).all()
    assert many.failed.tolist() == [True, False, True, True, False]      # below the df floor nothing is missing
    # misuse raises: two rows of a donor in one state, unequal lengths, a broken pointer
    with pytest.raises(ValueError, match="two rows"):
        S2.fit([0.1, 0.2, 0.3, 0.4], [0.01] * 4, [0, 0, 1, 1], [0, 0, 1, 2])
    with pytest.raises(ValueError, match="two rows"):
        S2.fit_many([0.1, 0.2, 0.3, 0.4], [0.01] * 4, [0, 0, 1, 1], [0, 0, 1, 2], [0, 4])
    with pytest.raises(ValueError):
        S2.fit([0.1, 0.2], [0.01], [0, 1], [0, 1])
    with pytest.raises(ValueError):
        S2.fit_many([0.1, 0.2], [0.01, 0.01], [0, 1], [0, 1], [0, 1])
    with pytest.raises(ValueError):
        S2.fit([0.1, 0.2], [0.01, 0.01], [0.0, 1.0], [0, 1])


# ----------------------------------------------------------------------------
# The compiled kernel
# ----------------------------------------------------------------------------


def test_fit_many_matches_plain_path_on_1000_designs():
    g = rng("test.cond.stage2.kernel")
    parts, ptr = [], [0]
    for i in range(1000):
        K, J = int(g.integers(2, 11)), int(g.integers(4, 26))
        zeta, v, state, donor = draw_design(g, K, J, g.uniform(0.5, 1.0))
        if i % 50 == 21:                             # a state with a single row
            keep = state != state[0]
            keep[0] = True
            zeta, v, state, donor = zeta[keep], v[keep], state[keep], donor[keep]
        if i % 100 == 13:                            # a value that is not finite
            zeta[0] = math.nan
        if i % 100 == 57:                            # identical values within every state: no variance
            zeta = np.round(zeta, 1)[np.searchsorted(np.unique(state), state) % 2]
        parts.append((zeta, v, state, donor))
        ptr.append(ptr[-1] + zeta.size)
    zeta, v, state, donor = (np.concatenate(x) for x in zip(*parts))
    many = S2.fit_many(zeta, v, state, donor, ptr, M)
    assert many.state_ptr[-1] == many.mu.size == many.edge.size and many.n_rows.tolist() == np.diff(ptr).tolist()
    counts = dict(failed=0, flat=0, testable=0, untestable=0, omnibus=0, singular=0)
    failed = []
    for i, (z_i, v_i, s_i, d_i) in enumerate(parts):
        f = S2.fit(z_i, v_i, s_i, d_i)
        sl = slice(many.state_ptr[i], many.state_ptr[i + 1])
        assert np.array_equal(many.state[sl], f.states) and np.all(many.edge[sl] == i)
        assert np.array_equal(many.rows[sl], np.bincount(f.k, minlength=f.states.size))
        assert (bool(many.ok[i]), S2.STATUS[many.status[i]]) == (f.ok, f.status)
        assert (many.n_states[i], many.n_donors[i]) == (f.states.size, f.n_donors)
        close([many.tau2[i], many.Q[i], many.c_score[i]], [f.tau2, f.Q, S2.c_score(f)], 1e-10)
        close(many.mu[sl], f.mu, 1e-10)
        cs = [S2.contrast(f, k, M) for k in f.states]
        for name in ("delta", "se", "df", "t", "p", "lo", "hi", "p_treat"):
            close(getattr(many, name)[sl], [getattr(c, name) for c in cs], 1e-10)
        assert many.testable[sl].tolist() == [c.testable for c in cs]
        om = S2.omnibus(f)
        close([many.F[i], many.df2[i], many.p_omnibus[i], many.eta[i]], [om.F, om.df2, om.p, om.eta], 1e-10)
        assert (many.df1[i], bool(many.omnibus_testable[i])) == (om.df1, om.testable)
        failed.append(not f.ok or any(c.testable and not c.ok for c in cs) or (om.testable and not om.ok))
        counts["failed"] += not f.ok
        counts["flat"] += f.ok and not any(c.ok for c in cs)
        counts["testable"] += sum(c.testable for c in cs)
        counts["untestable"] += sum(c.ok and not c.testable for c in cs)
        counts["omnibus"] += om.testable
        counts["singular"] += f.ok and not om.ok
    # the designs exercise every branch
    assert counts["failed"] == 30 and counts["flat"] == 10 and counts["testable"] > 3000
    assert counts["untestable"] > 300 and counts["omnibus"] > 300 and counts["singular"] > 20
    index, eptr = many.family()
    assert eptr[-1] == index.size and many.testable[index].all()
    per_edge = np.array([many.testable[many.state_ptr[i]:many.state_ptr[i + 1]].sum() for i in range(1000)])
    assert np.array_equal(np.diff(eptr), np.where(many.n_states == 2, np.minimum(per_edge, 1), per_edge))
    pn = many.point_null_p()
    assert np.array_equal(~np.isnan(pn), many.omnibus_testable & (np.diff(eptr) > 0) & ~np.isnan(many.p_omnibus))
    assert np.array_equal(pn[~np.isnan(pn)], many.p_omnibus[~np.isnan(pn)])
    assert many.failed.tolist() == failed and 30 < sum(failed) <= 40


def test_singular_omnibus_has_no_statistic_in_either_path():
    # Fewer donors than the K - 1 constraints: C V C' is singular, and its last Cholesky pivot is rounding error of
    # about the size of the pivot tolerance, which the two paths can read differently.  The statistic is NaN in both
    # because the denominator df are negative.  (With F = max(df2, 0) Q / (eta q), 6 of these 1,500 designs gave 0.0
    # in one path and NaN in the other on the machine on which this test was written.)
    g = rng("test.cond.stage2.singular")
    parts, ptr = [], [0]
    while len(parts) < 1500:
        K = int(g.integers(4, 9))
        J = int(g.integers(2, K - 1))
        inc = g.random((J, K)) < g.uniform(0.6, 1.0)
        if inc.sum(axis=0).min() < 2:
            continue
        j, k = np.nonzero(inc)
        parts.append((g.normal(0.2, 0.1, j.size), np.exp(g.uniform(math.log(0.002), math.log(0.05), j.size)), k, j))
        ptr.append(ptr[-1] + j.size)
    many = S2.fit_many(*(np.concatenate(x) for x in zip(*parts)), ptr)
    assert many.ok.all() and np.isnan(many.F).all() and np.isnan(many.p_omnibus).all()
    assert (many.df2 < 0).all() and not many.omnibus_testable.any() and not many.failed.any()
    plain = [S2.omnibus(S2.fit(*x)) for x in parts]
    assert all(math.isnan(o.F) and math.isnan(o.p) and not o.ok and not o.testable for o in plain)
    close(many.df2, [o.df2 for o in plain], 1e-10)
    close(many.eta, [o.eta for o in plain], 1e-10)
    assert (many.n_donors < many.n_states - 1).all()
    # the Wald statistic itself exists in some of them by rounding: this is what the statistic must not depend on
    wald = np.array([float(S2.wald(S2.fit(*x))) for x in parts])
    assert np.isnan(wald).sum() > 1000
    # as many donors as constraints with unit weights: the scores of a state sum to zero over the donors, so the
    # covariance is singular there too; and with other weights it is not, but no denominator df are left
    for weights, tau2 in ((np.ones(12), None), (None, None)):
        zeta, v = g.normal(0.2, 0.1, 12), g.uniform(0.004, 0.02, 12)
        state, donor = np.tile(np.arange(4), 3), np.repeat(np.arange(3), 4)
        f = S2.fit(zeta, v, state, donor, weights=weights)
        o, m = S2.omnibus(f), S2.fit_many(zeta, v, state, donor, [0, 12], weights=weights)
        assert f.n_donors == 3 == o.df1 and o.df2 <= 0 and math.isnan(o.F) and math.isnan(m.F[0])
        assert math.isnan(o.p) and math.isnan(m.p_omnibus[0]) and m.df2[0] == pytest.approx(o.df2, rel=1e-10)


def test_fit_many_options_and_codes():
    g = rng("test.cond.stage2.options")
    parts = [draw_design(g, K, J, 0.8) for K, J in ((3, 8), (2, 6), (5, 10))]
    ptr = np.concatenate(([0], np.cumsum([p[0].size for p in parts])))
    zeta, v, state, donor = (np.concatenate(x) for x in zip(*parts))
    base = S2.fit_many(zeta, v, state, donor, ptr)
    # codes beyond the direct lookup range go through their ranks: same numbers, the codes returned as given
    far = S2.fit_many(zeta, v, state * 10 ** 6 - 7, donor * 10 ** 7, ptr)
    assert np.array_equal(far.state, base.state * 10 ** 6 - 7)
    for name in ("mu", "delta", "se", "df", "p_treat", "F", "eta", "tau2"):
        assert np.array_equal(getattr(far, name), getattr(base, name))
    assert np.array_equal(S2.fit_many(zeta, v, state, donor, ptr, 0.0).p_treat, base.p)
    # unit weights (ordinary least squares) and a given tau^2, against the plain path
    for kwargs in (dict(weights=np.ones(zeta.size)), dict(tau2=0.004), dict(tau2=np.array([0.0, 0.01, 0.002]))):
        many = S2.fit_many(zeta, v, state, donor, ptr, **kwargs)
        for i, (z_i, v_i, s_i, d_i) in enumerate(parts):
            kw = {k: (x[ptr[i]:ptr[i + 1]] if k == "weights" else float(np.broadcast_to(x, 3)[i]))
                  for k, x in kwargs.items()}
            f = S2.fit(z_i, v_i, s_i, d_i, **kw)
            sl = slice(many.state_ptr[i], many.state_ptr[i + 1])
            close(many.tau2[i], f.tau2)
            close(many.se[sl], [S2.contrast(f, k).se for k in f.states], 1e-10)
            close(many.df[sl], [S2.contrast(f, k).df for k in f.states], 1e-10)
            close(many.F[i], S2.omnibus(f).F, 1e-10)
    with pytest.raises(ValueError):
        S2.fit_many(zeta, v, state, donor, ptr, tau2=0.1, weights=np.ones(zeta.size))
    empty = S2.fit_many([], [], [], [], [0])
    assert empty.ok.size == 0 and empty.mu.size == 0 and empty.state_ptr.tolist() == [0]


# ----------------------------------------------------------------------------
# Omnibus against given values, reuse of a fit, C score
# ----------------------------------------------------------------------------


def test_omnibus_delta0_and_reuse_of_the_fit():
    g = rng("test.cond.stage2.reuse")
    zeta, v, state, donor = draw_design(g, 4, 12, 0.85)
    f = S2.fit(zeta, v, state, donor)
    K, q = 4, 3
    delta_hat = np.array([S2.contrast(f, k).delta for k in f.states])
    at_estimate = S2.omnibus(f, delta_hat)           # the estimate lies in every confidence region
    assert at_estimate.F == pytest.approx(0.0, abs=1e-12) and at_estimate.p == pytest.approx(1.0)
    assert S2.omnibus(f, np.zeros(K)).F == S2.omnibus(f).F
    assert at_estimate.eta == S2.omnibus(f).eta
    with pytest.raises(ValueError, match="sum to zero"):
        S2.omnibus(f, f.mu)                          # state means are not contrasts
    with pytest.raises(ValueError):
        S2.omnibus(f, np.zeros(3))
    om = S2.omnibus(f)
    assert om.F == pytest.approx((om.eta - q + 1) * float(S2.wald(f)) / (om.eta * q), rel=1e-12)
    assert om.p == pytest.approx(stats.f.sf(om.F, q, om.eta - q + 1), rel=1e-10)
    # refit keeps the weights and the adjustment matrices: on the fit's own values it returns the fit
    mu, V = S2.refit(f, zeta)
    close(mu[0], f.mu, 1e-12)
    close(V[0], f.V, 1e-12)
    # on other responses it equals a fit with those weights given, draw by draw
    Y = g.normal(0.3, 0.1, (5, zeta.size))
    mu, V = S2.refit(f, Y)
    Q = S2.wald(f, Y)
    Q0 = S2.wald(f, Y, delta_hat)
    assert mu.shape == (5, K) and V.shape == (5, K, K) and Q.shape == (5,)
    for b in range(5):
        fb = S2.fit(Y[b], v, state, donor, weights=f.w)
        close(mu[b], fb.mu, 1e-11)
        close(V[b] / np.abs(fb.V).max(), fb.V / np.abs(fb.V).max(), 1e-11)
        assert Q[b] == pytest.approx(float(S2.wald(fb)), rel=1e-9)
        assert Q0[b] == pytest.approx(float(S2.wald(fb, delta0=delta_hat)), rel=1e-9)
    with pytest.raises(ValueError):
        S2.refit(S2.fit([0.2, 0.3], [0.01, 0.01], [0, 1], [0, 1]), [0.1, 0.2])


def test_c_score():
    g = rng("test.cond.stage2.c_score")
    zeta, v, state, donor = draw_design(g, 5, 10, 0.8)
    f = S2.fit(zeta, v, state, donor)
    K = 5
    P = np.eye(K) - np.ones((K, K)) / K
    want = (np.sum((f.mu - f.mu.mean()) ** 2) - np.trace(P @ f.V)) / (K - 1)
    assert S2.c_score(f) == pytest.approx(want, rel=1e-12)
    # donors that each sit in one state: V is diagonal and the score is var(mu) - mean(SE^2)
    state = np.repeat([0, 1, 2], 4)
    donor = np.arange(12)
    f = S2.fit(g.normal(0.3, 0.1, 12), g.uniform(0.005, 0.02, 12), state, donor)
    assert np.allclose(f.V, np.diag(np.diag(f.V)), atol=0)
    assert S2.c_score(f) == pytest.approx(np.var(f.mu, ddof=1) - np.mean(np.diag(f.V)), rel=1e-12)
    # equal state means and large variances: the score can be negative
    f = S2.fit([0.1, 0.5, 0.1, 0.5, 0.1, 0.5], [0.01] * 6, [0, 0, 1, 1, 2, 2], [0, 1, 2, 3, 4, 5])
    assert S2.c_score(f) < 0
