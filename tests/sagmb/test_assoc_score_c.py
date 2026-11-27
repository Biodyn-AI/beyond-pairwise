"""Tests of ``sagmb.assoc.score_c`` (keys ``assoc.score_c`` and the arm-H sentences of ``sim.assoc_dgp`` on C).

References, each independent of the module:

* the formula against the projection matrix P_K written out, and a batch against a loop over its members;
* the entering-states rule against sets of donors built in Python loops;
* the application form against ``sagmb.cond.stage2`` called directly on rows selected by hand;
* the compiled kernel of the model-covariance form against :func:`reference`, which takes one edge and one half
  at a time, writes the copies of a donor out as repeated rows, fits the weighted state means by the normal
  equations and propagates the covariance of the repeated rows through the fit;
* the scaling in lambda against the kernel run at each lambda;
* unit test (i) of ``assoc.score_c``: with the working model of the stage-2 fit correct, the mean of C over
  simulated edges equals the between-state variance of the true means within Monte Carlo limits; under donor
  effects shared across states with the moment tau^2, the relative bias is printed with its Monte Carlo interval
  (reported, not asserted);
* the model-covariance form is unbiased under the full model with multiplicities (mean over simulated edges
  within Monte Carlo limits), and is biased when the shared donor effect is left out of the covariance.

Unit test (ii) of the key (copies with the CR2 covariance) needs a stage-2 fit with multiplicities and is not
written here.  The Monte Carlo tests draw at most 20 small datasets from fixed streams, so their outcome is fixed.
"""
from __future__ import annotations

import numpy as np
import pytest

from sagmb.assoc import score_c as SC
from sagmb.common import rng
from sagmb.cond import stage2 as S2


def close(a, b, tol=1e-10):
    """Equal to a relative tolerance (absolute below 1), with NaN in the same places."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    same = (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= tol * np.maximum(1.0, np.abs(b)))
    return a.shape == b.shape and bool(np.all(same))


# ----------------------------------------------------------------------------
# References written for the tests
# ----------------------------------------------------------------------------


def projection_formula(mu, V):
    """(K - 1)^-1 [mu' P mu - tr(P V)] with P written out."""
    K = len(mu)
    P = np.eye(K) - np.ones((K, K)) / K
    return float((mu @ P @ mu - np.trace(P @ V)) / (K - 1))


def entering_states(elig_e, m):
    """The states of one edge that enter a half: at least 2 distinct donors of the half are eligible."""
    donors = [{j for j in range(elig_e.shape[1]) if elig_e[k, j] and m[j] > 0} for k in range(elig_e.shape[0])]
    return [k for k, d in enumerate(donors) if len(d) >= 2]


def reference(zeta, elig, v, var_b, var_u, mult):
    """The model-covariance score, one edge and half at a time, with the copies of a donor as repeated rows.

    Rows: one per eligible (state, donor) of an entering state and per copy of the donor.  State means by the
    normal equations with weights 1 / (v + tau^2); the covariance of the rows is var_b for two rows of one donor,
    plus var_u + v when they are also of one state (two copies of a donor-state value are the same number);
    C by the projection formula."""
    n, S, D = elig.shape
    H = mult.shape[1]
    tau2 = var_b + var_u
    out = np.full((n, H), np.nan)
    for e in range(n):
        for h in range(H):
            states = entering_states(elig[e], mult[:, h])
            K = len(states)
            if K < 2:
                continue
            rows = [(i, j) for i, k in enumerate(states) for j in range(D) if elig[e, k, j]
                    for _ in range(int(mult[j, h]))]
            ki = np.array([r[0] for r in rows])
            ji = np.array([r[1] for r in rows])
            ks = np.array(states)[ki]
            X = np.zeros((len(rows), K))
            X[np.arange(len(rows)), ki] = 1.0
            W = np.diag(1.0 / (v[ks, ji] + tau2))
            A = np.linalg.solve(X.T @ W @ X, X.T @ W)
            same_donor = ji[:, None] == ji[None, :]
            same_state = ki[:, None] == ki[None, :]
            sigma = same_donor * (var_b + same_state * (var_u + v[ks, ji])[:, None])
            out[e, h] = projection_formula(A @ zeta[e, ks, ji], A @ sigma @ A.T)
    return out


def random_structure(g, n_edges, S, D):
    """Eligibility with missing states (states with 0 or 1 donor, edges with fewer than 2 states), variances."""
    elig = g.random((n_edges, S, D)) < g.uniform(0.1, 0.9, size=(n_edges, 1, 1))
    elig[g.random((n_edges, S)) < 0.25] = False            # whole states missing
    v = g.uniform(0.002, 0.2, size=(S, D))
    return elig, v


def random_halves(g, D, H):
    """Multiplicities 0 to 4, with the full data, a split without copies and a one-donor half among them."""
    mult = g.integers(0, 5, size=(D, H)) * (g.random((D, H)) < 0.7)
    mult[:, 0] = 1
    half = g.permutation(D) < D // 2
    mult[:, 1], mult[:, 2] = half, ~half
    mult[:, 3] = 0
    mult[g.integers(D), 3] = 3
    return mult.astype(np.int64)


def rows_of(elig_e):
    """(state, donor) rows of one edge in the order of the stage-2 input."""
    state, donor = np.nonzero(elig_e)
    return state, donor


# ----------------------------------------------------------------------------
# The formula
# ----------------------------------------------------------------------------


def test_formula_is_the_projection_form():
    g = rng("test.assoc.score_c.formula")
    for K in (2, 3, 5, 10):
        mu = g.standard_normal(K)
        B = g.standard_normal((K, K))
        V = B @ B.T * 0.05
        c = SC.formula(mu, V)
        assert isinstance(c, float)
        assert abs(c - projection_formula(mu, V)) < 1e-12
    # hand value: mu = (1, 3), V = diag(0.5, 1.5): [(1 - 2)^2 + (3 - 2)^2 - (2 - 2 / 2)] / 1 = 1
    assert SC.formula([1.0, 3.0], np.diag([0.5, 1.5])) == pytest.approx(1.0)
    # an off-diagonal covariance lowers the correction: tr(P V) = 2 - (2 + 2 x 0.4) / 2 = 0.6
    assert SC.formula([1.0, 3.0], [[0.5, 0.4], [0.4, 1.5]]) == pytest.approx(2.0 - 0.6)


def test_formula_keeps_negative_values_and_is_missing_below_two_states():
    assert SC.formula([0.1, 0.1, 0.1], np.eye(3)) == pytest.approx(-1.0)         # no truncation at 0
    assert np.isnan(SC.formula([0.3], [[0.1]]))
    assert np.isnan(SC.formula(np.zeros(0), np.zeros((0, 0))))
    assert np.isnan(SC.formula([0.3, 0.5, 0.1], np.eye(3), enter=np.array([False, True, False])))


def test_formula_batch_with_entering_states():
    g = rng("test.assoc.score_c.formula_batch")
    n, S = 200, 6
    mu = g.standard_normal((n, S))
    B = g.standard_normal((n, S, S))
    V = B @ B.transpose(0, 2, 1) * 0.05
    enter = g.random((n, S)) < 0.6
    enter[:5] = False
    enter[5:10, 1:] = False
    mu_nan, V_nan = mu.copy(), V.copy()
    mu_nan[~enter] = np.nan                                 # entries of the other states are not read
    V_nan[~(enter[:, :, None] & enter[:, None, :])] = np.nan
    got = SC.formula(mu_nan, V_nan, enter)
    assert got.shape == (n,)
    for i in range(n):
        idx = np.flatnonzero(enter[i])
        if idx.size < 2:
            assert np.isnan(got[i])
        else:
            assert abs(got[i] - projection_formula(mu[i, idx], V[i][np.ix_(idx, idx)])) < 1e-12
    assert close(SC.formula(mu, V), [projection_formula(mu[i], V[i]) for i in range(n)], 1e-12)
    assert SC.formula(mu.reshape(10, 20, S), V.reshape(10, 20, S, S)).shape == (10, 20)


def test_formula_refuses_wrong_shapes():
    with pytest.raises(ValueError):
        SC.formula(np.zeros(3), np.zeros((3, 2)))
    with pytest.raises(ValueError):
        SC.formula(np.zeros((4, 3)), np.zeros((3, 3)))
    with pytest.raises(ValueError):
        SC.formula(np.zeros(3), np.eye(3), enter=np.ones(2, dtype=bool))
    with pytest.raises(ValueError):
        SC.formula(np.zeros(3), np.eye(3), enter=np.ones(3))


# ----------------------------------------------------------------------------
# Application form without copies
# ----------------------------------------------------------------------------


def random_rows(g, n_edges, S=5, D=12):
    """Stage-2 rows of several edges: (zeta, v, state, donor, edge_ptr), state and donor codes not from 0."""
    zeta, v, state, donor, ptr = [], [], [], [], [0]
    for _ in range(n_edges):
        elig = g.random((S, D)) < g.uniform(0.15, 0.8)
        s, d = rows_of(elig)
        state.append(s * 3 + 7)
        donor.append(d + 100)
        zeta.append(g.standard_normal(s.size) * 0.2)
        v.append(g.uniform(0.002, 0.05, s.size))
        ptr.append(ptr[-1] + s.size)
    return (np.concatenate(zeta), np.concatenate(v), np.concatenate(state), np.concatenate(donor),
            np.array(ptr, dtype=np.int64))


def test_entering_rows_against_sets():
    g = rng("test.assoc.score_c.entering_rows")
    zeta, v, state, donor, ptr = random_rows(g, 60)
    half = np.array([100, 103, 104, 107, 108, 111])
    for donors in (None, half):
        got = SC.entering_rows(state, donor, donors, ptr)
        want = np.zeros(state.size, dtype=bool)
        for e in range(ptr.size - 1):
            rows = range(ptr[e], ptr[e + 1])
            in_half = [i for i in rows if donors is None or donor[i] in set(donors.tolist())]
            for i in in_half:
                want[i] = len({donor[r] for r in in_half if state[r] == state[i]}) >= 2
        assert np.array_equal(got, want)
        assert got.any() and not got.all()
        lo, hi = ptr[7], ptr[8]                              # one edge alone, without edge_ptr
        assert np.array_equal(SC.entering_rows(state[lo:hi], donor[lo:hi], donors), want[lo:hi])
    assert SC.entering_rows(np.zeros(0, int), np.zeros(0, int)).size == 0
    with pytest.raises(ValueError):
        SC.entering_rows(state, donor[:-1])
    with pytest.raises(ValueError):
        SC.entering_rows(state.astype(float), donor)
    with pytest.raises(ValueError):
        SC.entering_rows(state, donor, None, ptr[:-1])


def test_score_fit_is_the_formula_with_the_cr2_covariance():
    g = rng("test.assoc.score_c.score_fit")
    zeta, v, state, donor, ptr = random_rows(g, 1, S=4, D=9)
    keep = SC.entering_rows(state, donor)
    fit = S2.fit(zeta[keep], v[keep], state[keep], donor[keep])
    assert fit.ok and fit.states.size >= 2
    assert SC.score_fit(fit) == S2.c_score(fit)
    assert abs(SC.score_fit(fit) - projection_formula(fit.mu, fit.V)) < 1e-12
    assert abs(SC.score_fit(fit) - SC.formula(fit.mu, fit.V)) < 1e-12


def test_score_half_fits_the_half_donors_in_the_entering_states():
    # states 0, 1, 2; donors 0-5; the half is donors 0-2; state 2 has one donor of the half and stays out
    state = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    donor = np.array([0, 1, 2, 3, 0, 2, 4, 5, 2, 3, 4])
    g = rng("test.assoc.score_c.score_half")
    zeta = g.standard_normal(state.size) * 0.3
    v = g.uniform(0.01, 0.05, state.size)
    half = [0, 1, 2]
    rows = np.array([0, 1, 2, 4, 5])                         # selected by hand
    want = S2.fit(zeta[rows], v[rows], state[rows], donor[rows])
    got = SC.fit_half(zeta, v, state, donor, half)
    assert got.ok and np.array_equal(got.states, [0, 1]) and np.array_equal(got.donors, [0, 1, 2])
    assert np.array_equal(got.mu, want.mu) and np.array_equal(got.V, want.V) and got.tau2 == want.tau2
    assert SC.score_half(zeta, v, state, donor, half) == S2.c_score(want)
    # a given tau^2 replaces the moment estimate
    assert SC.score_half(zeta, v, state, donor, half, tau2=0.02) == S2.c_score(
        S2.fit(zeta[rows], v[rows], state[rows], donor[rows], tau2=0.02))
    # the full data: every donor, all three states
    full = SC.fit_half(zeta, v, state, donor)
    assert np.array_equal(full.states, [0, 1, 2]) and full.n_rows == state.size
    assert SC.score_half(zeta, v, state, donor) == S2.c_score(S2.fit(zeta, v, state, donor))
    # fewer than 2 entering states: missing
    assert np.isnan(SC.score_half(zeta, v, state, donor, [0, 1]))        # only state 0 has two of these donors
    assert np.isnan(SC.score_half(zeta, v, state, donor, [5]))           # no state enters
    with pytest.raises(ValueError):
        SC.score_half(zeta[:-1], v, state, donor, half)


def test_score_half_many_agrees_with_one_edge_at_a_time():
    g = rng("test.assoc.score_c.score_half_many")
    zeta, v, state, donor, ptr = random_rows(g, 150)
    half = np.array([100, 101, 104, 105, 106, 109, 110])
    for donors in (None, half):
        for tau2 in (None, 0.01):
            many = SC.score_half_many(zeta, v, state, donor, ptr, donors, tau2=tau2)
            one = np.array([SC.score_half(zeta[a:b], v[a:b], state[a:b], donor[a:b], donors, tau2=tau2)
                            for a, b in zip(ptr[:-1], ptr[1:])])
            assert close(many, one)
            assert np.isnan(one).any() and np.isfinite(one).sum() > 50
    tau2_e = g.uniform(0.0, 0.03, ptr.size - 1)             # one value per edge
    many = SC.score_half_many(zeta, v, state, donor, ptr, half, tau2=tau2_e)
    one = [SC.score_half(zeta[a:b], v[a:b], state[a:b], donor[a:b], half, tau2=t)
           for a, b, t in zip(ptr[:-1], ptr[1:], tau2_e)]
    assert close(many, one)


# ----------------------------------------------------------------------------
# Model-covariance form: the rows in compact form, and the entering states
# ----------------------------------------------------------------------------


def test_compact_layout_and_round_trip():
    g = rng("test.assoc.score_c.compact")
    elig, _ = random_structure(g, 40, 5, 7)
    elig[3] = False                                          # an edge without a cell
    layout = SC.compact(elig)
    assert (layout.n_edges, layout.n_states, layout.n_donors) == elig.shape == layout.shape
    assert layout.n_rows == elig.sum() and layout.ptr[0] == 0 and layout.ptr[-1] == layout.n_rows
    assert np.array_equal(np.diff(layout.ptr), elig.sum(axis=(1, 2)))
    order = np.lexsort((layout.donor, layout.state, layout.edge))          # sorted by edge, state, donor
    assert np.array_equal(order, np.arange(layout.n_rows))
    assert np.array_equal(layout.mask(), elig)
    dense = g.standard_normal(elig.shape)
    values = layout.gather(dense)
    assert np.array_equal(values, dense[elig])
    back = layout.scatter(values)
    assert np.array_equal(back[elig], dense[elig]) and np.isnan(back[~elig]).all()
    assert np.array_equal(layout.scatter(values, fill=0.0), np.where(elig, dense, 0.0))
    with pytest.raises(ValueError):
        SC.compact(elig.astype(float))
    with pytest.raises(ValueError):
        layout.gather(dense[:, :, :-1])
    with pytest.raises(ValueError):
        layout.scatter(values[:-1])


def test_n_entering_against_sets():
    g = rng("test.assoc.score_c.n_entering")
    elig, _ = random_structure(g, 50, 6, 9)
    mult = random_halves(g, 9, 10)
    want = np.array([[len(entering_states(elig[e], mult[:, h])) for h in range(mult.shape[1])]
                     for e in range(elig.shape[0])])
    assert np.array_equal(SC.n_entering(elig, mult), want) and SC.n_entering(elig, mult).shape == want.shape
    assert np.array_equal(SC.n_entering(SC.compact(elig), mult), want)
    assert (want[:, 3] == 0).all()                           # a half of one donor, three copies: no state enters
    assert np.array_equal(want[:, 0], (elig.sum(axis=2) >= 2).sum(axis=1))


# ----------------------------------------------------------------------------
# Model-covariance form: the kernel against the reference
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("n_edges,S,D,H", [(60, 5, 7, 12), (40, 6, 9, 10), (12, 10, 20, 8), (30, 3, 4, 9)])
def test_kernel_agrees_with_the_reference(n_edges, S, D, H):
    g = rng(f"test.assoc.score_c.kernel.{n_edges}.{S}.{D}")
    elig, v = random_structure(g, n_edges, S, D)
    mult = random_halves(g, D, H)
    zeta = g.standard_normal((n_edges, S, D)) * 0.3
    var_b, var_u = 0.013, 0.007
    want = reference(zeta, elig, v, var_b, var_u, mult)
    got = SC.model_scores(zeta, elig, v, var_b, var_u, mult)
    assert got.shape == (n_edges, H) and got.dtype == np.float64
    assert close(got, want)
    assert np.isnan(want).any() and np.isfinite(want).sum() > want.size // 4      # missing states are exercised
    assert np.isnan(got[:, 3]).all()                         # one donor with three copies is one donor
    assert (got[np.isfinite(got)] < 0).any()                 # negative values are kept
    # the compact form of the eligibility and of the values gives the same numbers
    layout = SC.compact(elig)
    assert np.array_equal(SC.model_scores(layout.gather(zeta), layout, v, var_b, var_u, mult), got, equal_nan=True)
    # values outside the rows are not read
    junk = np.where(elig, zeta, np.nan)
    assert np.array_equal(SC.model_scores(junk, elig, v, var_b, var_u, mult), got, equal_nan=True)
    # a half is evaluated on its own: any subset of the columns, and one column as a vector
    assert np.array_equal(SC.model_scores(zeta, layout, v, var_b, var_u, mult[:, 4:7]), got[:, 4:7], equal_nan=True)
    assert np.array_equal(SC.model_scores(zeta, layout, v, var_b, var_u, mult[:, 5]), got[:, 5:6], equal_nan=True)
    # an edge is evaluated on its own: the edges in another order
    rev = SC.model_scores(zeta[::-1], elig[::-1], v, var_b, var_u, mult)
    assert np.array_equal(rev[::-1], got, equal_nan=True)
    # a constant added to every value of an edge leaves its score unchanged
    shift = g.uniform(-50.0, 50.0, size=(n_edges, 1, 1))
    assert close(SC.model_scores(zeta + shift, layout, v, var_b, var_u, mult), got, 1e-9)


def test_kernel_without_a_shared_effect_and_without_copies_matches_the_stage2_means():
    """With var_b = 0 the model covariance is diagonal, diag(1 / W_k); without copies and with tau^2 given, the
    weighted means are those of the stage-2 fit, so C is the formula with the fit's means and that diagonal."""
    g = rng("test.assoc.score_c.kernel_stage2")
    n_edges, S, D = 80, 5, 10
    elig, v = random_structure(g, n_edges, S, D)
    zeta = g.standard_normal((n_edges, S, D)) * 0.3
    half = (g.permutation(D) < 5).astype(np.int64)
    tau2 = 0.02
    got = SC.model_scores(zeta, elig, v, 0.0, tau2, np.column_stack([half, np.ones(D, dtype=np.int64)]))
    for col, donors in ((0, np.flatnonzero(half)), (1, None)):
        n_finite = 0
        for e in range(n_edges):
            state, donor = rows_of(elig[e])
            fit = SC.fit_half(zeta[e, state, donor], v[state, donor], state, donor, donors, tau2=tau2)
            if not fit.ok or fit.states.size < 2:
                assert np.isnan(got[e, col])
                continue
            n_finite += 1
            assert abs(got[e, col] - SC.formula(fit.mu, np.diag(1.0 / fit.S))) < 1e-10
        assert n_finite > 20


def test_parts_give_the_score_at_every_lambda():
    g = rng("test.assoc.score_c.parts")
    n_edges, S, D, H = 70, 6, 11, 10
    elig, v0 = random_structure(g, n_edges, S, D)
    layout = SC.compact(elig)
    mult = random_halves(g, D, H)
    mu = g.standard_normal((n_edges, S)) * 0.2
    noise = g.standard_normal((n_edges, S, D))
    b0, u0 = 0.4, 0.6
    c0, c1, c2 = SC.model_parts(mu, noise, layout, v0, b0, u0, mult)
    assert c0.shape == c1.shape == c2.shape == (n_edges, H)
    for lam in (0.0, 0.03, 0.4, 1.0, 2.7, 25.0):
        got = SC.combine(c0, c1, c2, lam)
        if lam > 0:
            zeta = mu[:, :, None] + np.sqrt(lam) * noise
            assert close(got, SC.model_scores(zeta, layout, lam * v0, lam * b0, lam * u0, mult))
    # c0: the between-state variance of the true means of the entering states; c2: the score of the noise
    for e in range(n_edges):
        for h in range(H):
            states = entering_states(elig[e], mult[:, h])
            if len(states) < 2:
                assert np.isnan(c0[e, h]) and np.isnan(c1[e, h]) and np.isnan(c2[e, h])
            else:
                assert abs(c0[e, h] - np.var(mu[e, states], ddof=1)) < 1e-12
    assert np.array_equal(SC.combine(c0, c1, c2, 0.0), c0, equal_nan=True)
    assert close(c2, SC.model_scores(noise, layout, v0, b0, u0, mult))
    assert close(c2, reference(noise, elig, v0, b0, u0, mult))
    # the compact form of the noise, and the parts against the reference at one lambda
    assert np.array_equal(SC.model_parts(mu, layout.gather(noise), elig, v0, b0, u0, mult)[1], c1, equal_nan=True)
    lam = 0.37
    assert close(SC.combine(c0, c1, c2, lam),
                 reference(mu[:, :, None] + np.sqrt(lam) * noise, elig, lam * v0, lam * b0, lam * u0, mult))
    with pytest.raises(ValueError):
        SC.combine(c0, c1, c2, -1.0)
    with pytest.raises(ValueError):
        SC.model_parts(mu[:, :-1], noise, layout, v0, b0, u0, mult)


def test_kernel_refuses_bad_inputs():
    g = rng("test.assoc.score_c.refusals")
    elig, v = random_structure(g, 10, 4, 6)
    zeta = g.standard_normal(elig.shape)
    mult = np.ones((6, 2), dtype=np.int64)
    with pytest.raises(ValueError):
        SC.model_scores(zeta[:, :, :-1], elig, v, 0.1, 0.1, mult)
    with pytest.raises(ValueError):
        SC.model_scores(zeta, elig, v[:-1], 0.1, 0.1, mult)
    with pytest.raises(ValueError):
        SC.model_scores(zeta, elig, v, 0.1, 0.1, mult[:-1])
    with pytest.raises(ValueError):
        SC.model_scores(zeta, elig, v, 0.1, 0.1, -mult)
    with pytest.raises(ValueError):
        SC.model_scores(zeta, elig, v, -0.1, 0.1, mult)
    with pytest.raises(ValueError):
        SC.model_scores(zeta, elig, v, np.nan, 0.1, mult)
    with pytest.raises(ValueError):
        SC.model_scores(np.where(elig, np.nan, zeta), elig, v, 0.1, 0.1, mult)      # a missing value at a row
    with pytest.raises(ValueError):
        SC.model_parts(np.full(elig.shape[:2], np.inf), zeta, elig, v, 0.1, 0.1, mult)
    bad = v.copy()
    bad[np.nonzero(elig.any(axis=0))[0][0], np.nonzero(elig.any(axis=0))[1][0]] = 0.0
    with pytest.raises(ValueError):
        SC.model_scores(zeta, elig, bad, 0.0, 0.0, mult)     # a zero variance where a row exists
    wide = np.zeros((2, 2, SC.MAX_DONORS + 1), dtype=bool)
    with pytest.raises(ValueError):
        SC.model_scores(np.zeros(wide.shape), wide, np.ones(wide.shape[1:]), 0.1, 0.1,
                        np.ones((SC.MAX_DONORS + 1, 1)))
    # a variance outside the rows is not read
    loose = np.where(elig.any(axis=0), v, -1.0)
    assert np.array_equal(SC.model_scores(zeta, elig, loose, 0.1, 0.1, mult),
                          SC.model_scores(zeta, elig, v, 0.1, 0.1, mult), equal_nan=True)


# ----------------------------------------------------------------------------
# Monte Carlo: unit test (i) of the key, and the unbiasedness of the model-covariance form
# ----------------------------------------------------------------------------


def mc(diff):
    """Mean, its Monte Carlo standard error and the number of finite values."""
    d = diff[np.isfinite(diff)]
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size)), int(d.size)


def half_dataset(g, n_edges, tau2, shared):
    """One simulated dataset for unit test (i): per edge 2 to 6 states on 20 donors, of which donors 0-9 are the
    half; a state has 2 to 12 donors (so a state can have fewer than 2 donors of the half and stay out).
    zeta_jk = mu_k + b_j + u_jk + e_jk with var(e) = v; ``shared`` puts half of tau^2 into b (one effect per
    donor, shared by its states) and half into u, otherwise all of it into u (the working model of the fit).
    Returns the half's donors and, per edge, the rows that enter the half's fit (selected here, without the
    module) and the between-state variance of the true means of the entering states (NaN with fewer than 2)."""
    half = np.arange(10)
    out = []
    for _ in range(n_edges):
        K = int(g.integers(2, 7))
        mu = g.standard_normal(K) * 0.1
        state = np.concatenate([np.full(nd, k) for k, nd in enumerate(g.integers(2, 13, size=K))])
        donor = np.concatenate([g.choice(20, size=nd, replace=False) for nd in np.bincount(state)])
        n_cells = np.minimum(500, np.maximum(50, np.round(200 * np.exp(0.5 * g.standard_normal(state.size)))))
        v = 1.0 / (n_cells - 3.0)
        b = g.standard_normal(20) * np.sqrt(tau2 / 2.0) if shared else np.zeros(20)
        u = g.standard_normal(state.size) * np.sqrt(tau2 / 2.0 if shared else tau2)
        zeta = mu[state] + b[donor] + u + g.standard_normal(state.size) * np.sqrt(v)
        enter = [k for k in range(K) if np.isin(donor[state == k], half).sum() >= 2]
        truth = float(np.var(mu[enter], ddof=1)) if len(enter) >= 2 else np.nan
        keep = np.isin(donor, half) & np.isin(state, enter)
        out.append((zeta[keep], v[keep], state[keep], donor[keep], truth))
    return half, out


def test_unit_i_mean_of_c_is_the_between_state_variance_when_the_working_model_holds():
    """``assoc.score_c`` unit test (i), first part: a half without copies, no donor effect shared across states,
    v_jk and tau^2 at their true values (``stage2.fit`` with the true tau^2, ``stage2.c_score``)."""
    g = rng("test.assoc.score_c.unit_i.working_model")
    tau2 = 0.01
    diff, naive, n_missing = [], [], 0
    for _ in range(20):                                      # 20 simulated datasets of 300 edges
        half, edges = half_dataset(g, 300, tau2, shared=False)
        for zeta, v, state, donor, truth in edges:
            fit = S2.fit(zeta, v, state, donor, tau2=tau2)
            c = S2.c_score(fit)
            if np.isnan(truth):
                n_missing += 1
                assert np.isnan(c)
                continue
            diff.append(c - truth)
            naive.append(np.var(fit.mu, ddof=1) - truth)
    mean, se, n = mc(np.array(diff))
    mean_naive, se_naive, _ = mc(np.array(naive))
    print(f"\nunit test (i), working model correct: mean of C minus the between-state variance = {mean:.3e} "
          f"(MC SE {se:.3e}, {n} edges, {n_missing} without a score); without the correction {mean_naive:.3e}")
    assert n > 4000 and n_missing > 50
    assert abs(mean) < 3.0 * se                              # within Monte Carlo limits
    assert mean_naive > 10.0 * se_naive                      # the uncorrected between-state variance is biased up


def test_unit_i_reports_the_relative_bias_under_a_shared_donor_effect(capsys):
    """``assoc.score_c`` unit test (i), second part: donor effects shared across states (half of tau^2), moment
    tau^2.  The relative bias is reported with its Monte Carlo interval; only its existence is asserted."""
    g = rng("test.assoc.score_c.unit_i.shared_effect")
    tau2 = 0.01
    diff, truths = [], []
    for _ in range(20):
        half, edges = half_dataset(g, 300, tau2, shared=True)
        for zeta, v, state, donor, truth in edges:
            if np.isnan(truth):
                continue
            diff.append(SC.score_half(zeta, v, state, donor, half) - truth)
            truths.append(truth)
    mean, se, n = mc(np.array(diff))
    scale = float(np.mean(truths))
    rel, lo, hi = mean / scale, (mean - 1.96 * se) / scale, (mean + 1.96 * se) / scale
    with capsys.disabled():
        print(f"\nassoc.score_c unit test (i), donor effect shared across states (var b = var u = tau^2 / 2, "
              f"tau^2 = {tau2}), moment tau^2: relative bias of C = {rel:+.4f} "
              f"(95% Monte Carlo interval {lo:+.4f} to {hi:+.4f}; {n} edges of 20 datasets; "
              f"mean between-state variance {scale:.5f})")
    assert np.isfinite(rel) and np.isfinite(lo) and np.isfinite(hi)


def test_model_form_is_unbiased_under_the_full_model_with_multiplicities():
    """zeta = mu + b_j + u_jk + e_jk with b shared by the states of a donor; halves with copies.  The mean over
    simulated edges of C minus the between-state variance of the true means of the entering states is zero
    within Monte Carlo limits in every half; it is not when the covariance treats b as a donor-state effect."""
    g = rng("test.assoc.score_c.model_unbiased")
    n_edges, S, D = 6000, 5, 8
    elig = g.random((n_edges, S, D)) < 0.7
    v = g.uniform(0.002, 0.03, size=(S, D))
    var_b, var_u = 0.02, 0.005
    mult = np.array([[1, 1, 1, 1, 1, 1, 1, 1],              # the full data
                     [1, 1, 1, 1, 0, 0, 0, 0],              # a half without copies
                     [0, 2, 1, 0, 3, 0, 1, 0],              # halves with copies
                     [2, 0, 0, 1, 1, 1, 0, 2],
                     [0, 0, 4, 0, 1, 2, 0, 0]]).T
    mu = g.standard_normal((n_edges, S)) * 0.1
    noise = (g.standard_normal((n_edges, 1, D)) * np.sqrt(var_b) + g.standard_normal((n_edges, S, D)) * np.sqrt(var_u)
             + g.standard_normal((n_edges, S, D)) * np.sqrt(v))
    zeta = mu[:, :, None] + noise
    layout = SC.compact(elig)
    c = SC.model_scores(zeta, layout, v, var_b, var_u, mult)
    # the truth: the between-state variance of the true means of the entering states, per edge and half
    enter = np.einsum("ekj,jh->ekh", elig.astype(int), (mult > 0).astype(int)) >= 2
    K = enter.sum(axis=1)
    mean = np.where(enter, mu[:, :, None], 0.0).sum(axis=1) / np.maximum(K, 1)
    ss = np.where(enter, (mu[:, :, None] - mean[:, None, :]) ** 2, 0.0).sum(axis=1)
    truth = np.where(K >= 2, ss / np.maximum(K - 1, 1), np.nan)
    assert np.array_equal(SC.n_entering(layout, mult), K)
    assert close(SC.model_parts(mu, noise, layout, v, var_b, var_u, mult)[0], truth, 1e-12)
    wrong = SC.model_scores(zeta, layout, v, 0.0, var_b + var_u, mult)      # b taken for a donor-state effect
    for h in range(mult.shape[1]):
        mean, se, n = mc(c[:, h] - truth[:, h])
        mean_w, se_w, _ = mc(wrong[:, h] - truth[:, h])
        print(f"half {h}: mean C - truth = {mean:+.3e} (MC SE {se:.3e}, {n} edges); "
              f"with b as a donor-state effect {mean_w:+.3e} (MC SE {se_w:.3e})")
        assert n > 5000
        assert abs(mean) < 3.5 * se
        assert mean_w < -6.0 * se_w                          # leaving the shared effect out over-corrects
