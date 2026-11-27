"""Tests of ``sagmb.leadlag.m10`` (keys ``leadlag.m10``, ``leadlag.confirmatory``, ``leadlag.direction_controls``,
``sim.leadlag_m10``, the M10 sentence of ``sim.leadlag_truth``, ``shared.resampling_rules`` and
``shared.p_value_empirical``).

* D, T, Theta_TF, Theta_decoy and the TF-weighted mean against a triple loop (pairs, members, decoys) written
  here, with theta_P from a loop over lags with ``numpy.corrcoef``;
* the orientation applied once, on a pair with rho_P(0) < 0 (the unit test that ``leadlag.m10`` asks for), and the
  second entry (asymmetries and orientations as arrays; the DiD truth with the dataset's orientations);
* the gene-level permutation: E T* = 0 by enumeration of every assignment, the enumerated T* against the
  vectorised draws, the p-value against a brute-force count, the pair-level replacement;
* the stopping rule against a direct transcription, each window on the same draws; its level on a few hundred
  exchangeable inputs made here, with a loose bound;
* the sign flip of T under time reversal, exactly (``leadlag.direction_controls``);
* the pigeonhole and target-only weights against an explicit resampling loop, the redraw of an empty resample,
  the pooled T and its interval;
* M10u against a loop over sets and pairs, and without a pair in its statistic; Holm against a hand computation;
* pairs without a control or a decoy, and pairs with an undefined value, leave the statistic and are counted;
* a matching made by ``sagmb.leadlag.matching.match``, the column map and determinism given the generators.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_leadlag_m10.py``
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from sagmb.common import rng
from sagmb.cond import comparators, multiplicity
from sagmb.leadlag import m10
from sagmb.leadlag import matching as mt
from sagmb.leadlag import theta as th

LAMS = (0.05, 0.10, 0.20)
U = np.arange(2001) / 2000.0
N_GENES = 30
KINDS = ("T", "Theta_TF", "Theta_decoy")


def smooth(label: str, n: int, h: float = 0.05) -> np.ndarray:
    """Random smooth curves on the lattice, (2001, n): white noise on 400 bins under a Gaussian kernel."""
    centres = (np.arange(400) + 0.5) / 400
    k = np.exp(-0.5 * ((U[:, None] - centres[None, :]) / h) ** 2)
    k /= k.sum(axis=1, keepdims=True)
    return k @ rng(label).standard_normal((400, n))


def side(genes, members, size: int) -> mt.MatchedSide:
    genes = np.asarray(genes, dtype=np.int64)
    mem = np.full((genes.size, size), -1, dtype=np.int64)
    for i, row in enumerate(members):
        mem[i, :len(row)] = sorted(row)
    return mt.MatchedSide(gene=genes, members=mem, n=np.array([len(r) for r in members], dtype=np.int64),
                          level=np.zeros(genes.size, dtype=np.int64), pool=np.zeros((genes.size, 1), dtype=bool),
                          n_level=np.zeros((genes.size, 4), dtype=np.int64),
                          few_level0=np.zeros(genes.size, dtype=bool), size=size)


def make_matching(tfs, decoys, targets, controls, pairs, m: int = 3, r: int = 3) -> mt.Matching:
    """A ``Matching`` written by hand: ``pairs`` holds (position of the TF, position of the target)."""
    ia = np.array([p[0] for p in pairs], dtype=np.int64)
    ig = np.array([p[1] for p in pairs], dtype=np.int64)
    t, a = side(targets, controls, m), side(tfs, decoys, r)
    return mt.Matching(bins=None, targets=t, tfs=a, pair_tf_index=ia, pair_target_index=ig,
                       pair_kept=(t.n[ig] >= 1) & (a.n[ia] >= 1), counts={}, levels={}, balance=[])


def fixture_matching() -> mt.Matching:
    """4 TFs with 3, 2, 1 and 3 decoys; 5 targets with 3, 2, 1, 3 and 3 controls (target 5 is also a control of
    target 7); 10 pairs, with shared TFs and shared targets."""
    return make_matching(tfs=[0, 1, 2, 3], decoys=[[10, 11, 12], [11, 13], [14], [10, 15, 16]],
                         targets=[4, 5, 6, 7, 8], controls=[[17, 18, 19], [18, 20], [21], [5, 22, 23], [24, 25, 26]],
                         pairs=[(0, 0), (0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 3), (3, 4), (0, 4), (1, 4)])


def slow_pair(mx: np.ndarray, my: np.ndarray, lam: float) -> tuple[float, float]:
    """(A, s) of one pair: the unoriented asymmetry of rho_P and the sign of rho_P(0), by a loop over lags."""
    n = int(round(100 * lam))
    ug = lam / 2 + (1 - lam) * np.arange(101) / 100
    rho = {}
    for j in range(-n, n + 1):
        ix = np.rint((ug - j / 200) * 2000).astype(int)
        iy = np.rint((ug + j / 200) * 2000).astype(int)
        rho[j] = np.corrcoef(mx[ix], my[iy])[0, 1]
    a = np.mean([rho[j] for j in range(1, n + 1)]) - np.mean([rho[j] for j in range(-n, 0)])
    return float(a), (-1.0 if rho[0] < 0 else 1.0)


def slow_values(m: np.ndarray, match: mt.Matching, lam: float) -> dict:
    """theta_P = s A of every (TF or decoy, member) that a pair needs, keyed by the two gene numbers."""
    out = {}
    for ia, ig in zip(match.pair_tf_index, match.pair_target_index):
        xs = [match.tfs.gene[ia]] + [d for d in match.tfs.members[ia] if d >= 0]
        ks = [match.targets.gene[ig]] + [k for k in match.targets.members[ig] if k >= 0]
        for x, k in itertools.product(xs, ks):
            if (x, k) not in out:
                a, s = slow_pair(m[:, x], m[:, k], lam)
                out[(x, k)] = s * a
    return out


def loop_statistic(match: mt.Matching, value: dict, kind: str = "T", assign=None, pair_assign=None,
                   tf_weighted: bool = False, skip=()) -> tuple[float, int]:
    """The statistic by a triple loop over pairs, members and decoys: ``(value, J)``.

    ``assign[g]`` (or ``pair_assign[j]``, counted over the pairs in the statistic) is the position, in the matched
    set of the pair's target, of the member that takes the place of the target; the others are its controls.
    ``skip``: pairs left out.
    """
    terms, tf_of = [], []
    for j, (ia, ig) in enumerate(zip(match.pair_tf_index, match.pair_target_index)):
        a = match.tfs.gene[ia]
        decoys = [d for d in match.tfs.members[ia] if d >= 0]
        members = [match.targets.gene[ig]] + [k for k in match.targets.members[ig] if k >= 0]
        if len(members) < 2 or not decoys or j in skip:
            continue

        def contribution(k):
            dec = 0.0
            for d in decoys:
                dec += value[(d, k)]
            dec /= len(decoys)
            return {"T": value[(a, k)] - dec, "Theta_TF": value[(a, k)], "Theta_decoy": dec}[kind]

        c = 0
        if assign is not None:
            c = assign[ig]
        elif pair_assign is not None:
            c = pair_assign[len(terms)]
        rest = 0.0
        for i, k in enumerate(members):
            if i != c:
                rest += contribution(k)
        terms.append(contribution(members[c]) - rest / (len(members) - 1))
        tf_of.append(ia)
    if not terms:
        return float("nan"), 0
    if tf_weighted:
        per_tf = [np.mean([t for t, a in zip(terms, tf_of) if a == b]) for b in sorted(set(tf_of))]
        return float(np.mean(per_tf)), len(terms)
    return float(np.mean(terms)), len(terms)


def random_contributions(match: mt.Matching, label: str, lam: float = 0.10, boost: float = 0.0):
    """Contributions from random asymmetries and orientations (no curves): ``(Contributions, value dict)``;
    ``boost`` is added to the theta_P of every (TF, its target)."""
    lay = m10.layout(match)
    g = rng(label)
    a, s = g.uniform(-1, 1, lay.ix.size), g.choice([-1.0, 1.0], lay.ix.size)
    if boost:
        own = lay.combo[:, 0, 0]
        a[own] = s[own] * (np.abs(a[own]) + boost)
    con = m10.from_asymmetry(lay, a, s, lam)
    return con, {(int(x), int(k)): float(si * ai) for x, k, ai, si in zip(lay.ix, lay.iy, a, s)}


# ----------------------------------------------------------------------------
# Contributions and statistics
# ----------------------------------------------------------------------------


def test_d_and_t_against_a_triple_loop():
    match = fixture_matching()
    m = smooth("test.m10.curves", N_GENES)
    con = m10.contributions(m, match)
    assert list(con) == [0.05, 0.1, 0.2]
    for lam in LAMS:
        c, value = con[lam], slow_values(m, match, lam)
        lay = c.layout
        assert c.J == 10 and lay.n_pairs == 10 and np.array_equal(lay.pair, np.arange(10))
        for j in range(10):
            a = match.tfs.gene[lay.pair_tf[j]]
            decoys = [d for d in match.tfs.members[lay.pair_tf[j]] if d >= 0]
            members = [match.targets.gene[lay.pair_target[j]]] + \
                [k for k in match.targets.members[lay.pair_target[j]] if k >= 0]
            assert lay.n_members[j] == len(members) and lay.n_decoys[j] == len(decoys)
            for i, k in enumerate(members):
                dec = np.mean([value[(d, k)] for d in decoys])
                assert c.theta[j, i] == pytest.approx(value[(a, k)], abs=1e-12)
                assert c.decoy[j, i] == pytest.approx(dec, abs=1e-12)
                assert c.d[j, i] == pytest.approx(value[(a, k)] - dec, abs=1e-12)
            assert np.all(np.isnan(c.d[j, len(members):]))
        for kind in KINDS:
            assert c.statistic(kind) == pytest.approx(loop_statistic(match, value, kind)[0], abs=1e-12)
        assert c.T_tfw == pytest.approx(loop_statistic(match, value, "T", tf_weighted=True)[0], abs=1e-12)
        assert c.T == pytest.approx(c.Theta_TF - c.Theta_decoy, abs=1e-14)
        assert c.summary()["J"] == 10 and c.summary()["n_tfs"] == 4 and c.summary()["n_targets"] == 5
        assert c.weights("T").sum() == pytest.approx(1.0) and c.weights("T_tfw").sum() == pytest.approx(1.0)


def test_orientation_is_applied_once_on_a_pair_with_negative_rho0():
    """``leadlag.m10``: D uses s A once, A being the unoriented asymmetry."""
    tf = 1 / (1 + np.exp(-(U - 0.40) / 0.08))
    target = -1 / (1 + np.exp(-(U - 0.48) / 0.08))                  # falls where the TF rises: rho_P(0) < 0
    control = np.exp(-0.5 * ((U - 0.6) / 0.15) ** 2)
    decoy = 1 / (1 + np.exp(-(U - 0.55) / 0.10))
    m = np.column_stack([tf, target, control, decoy])
    match = make_matching(tfs=[0], decoys=[[3]], targets=[1], controls=[[2]], pairs=[(0, 0)], m=1, r=1)
    for lam in LAMS:
        c = m10.contributions(m, match, [lam])[lam]
        a, s = slow_pair(tf, target, lam)
        a_d, s_d = slow_pair(decoy, target, lam)
        assert s == -1.0 and s_d == -1.0 and abs(a) > 1e-3 and abs(a_d) > 1e-3
        own = c.layout.combo[0, 0, 0]
        assert c.s[own] == -1.0 and c.a[own] == pytest.approx(a, abs=1e-12)        # the layout keeps A unoriented
        assert c.theta[0, 0] == pytest.approx(-a, abs=1e-12)                        # s A: not A, not s s A
        assert c.d[0, 0] == pytest.approx(s * a - s_d * a_d, abs=1e-12)
        value = slow_values(m, match, lam)
        assert c.T == pytest.approx(loop_statistic(match, value)[0], abs=1e-12)
        # the second entry takes A and s as arrays and orients once as well
        again = m10.from_asymmetry(c.layout, c.a, c.s, lam)
        assert np.array_equal(again.d, c.d, equal_nan=True) and again.T == c.T


def test_second_entry_gives_the_did_truth_with_the_orientations_of_the_dataset():
    match = fixture_matching()
    m, m_true = smooth("test.m10.curves", N_GENES), smooth("test.m10.truth", N_GENES)
    con = m10.contributions(m, match)
    for lam in LAMS:
        c = con[lam]
        true = th.pair_statistics(m_true, c.layout.ix, c.layout.iy, lam, spearman=False)
        truth = m10.with_asymmetry(c, true.a_p)
        assert truth.layout is c.layout and np.array_equal(truth.s, c.s) and np.array_equal(truth.kept, c.kept)
        value = {}
        for x, k in zip(c.layout.ix, c.layout.iy):                   # s_hat A*: the dataset's s, the truth's A
            a_star, _ = slow_pair(m_true[:, x], m_true[:, k], lam)
            _, s_hat = slow_pair(m[:, x], m[:, k], lam)
            value[(x, k)] = s_hat * a_star
        assert truth.T == pytest.approx(loop_statistic(match, value)[0], abs=1e-12)
        assert np.any(true.s != c.s) and truth.T != pytest.approx(m10.contributions(m_true, match, [lam])[lam].T)
    lay = con[0.1].layout
    with pytest.raises(ValueError):
        m10.from_asymmetry(lay, np.zeros(3), np.ones(3), 0.1)
    with pytest.raises(ValueError):
        m10.from_asymmetry(lay, np.zeros(lay.ix.size), np.full(lay.ix.size, 0.5), 0.1)
    with pytest.raises(ValueError):
        m10.contributions(np.stack([m, m], axis=2), match)           # no batch axis


def test_time_reversal_changes_the_sign_of_t_exactly():
    match = fixture_matching()
    m = smooth("test.m10.curves", N_GENES)
    forward, backward = m10.contributions(m, match), m10.contributions(th.reverse_time(m), match)
    for lam in LAMS:
        for name in m10.STATISTICS:
            assert backward[lam].statistic(name) == -forward[lam].statistic(name) != 0.0
        assert np.array_equal(backward[lam].s, forward[lam].s)
        assert np.array_equal(backward[lam].d, -forward[lam].d, equal_nan=True)


def test_pairs_without_control_or_decoy_and_undefined_pairs_leave_and_are_counted():
    # target 6 has no control, TF 2 has no decoy; pair (2, 6) lacks both
    match = make_matching(tfs=[0, 1, 2], decoys=[[10, 11], [12], []], targets=[4, 5, 6],
                          controls=[[17, 18], [19], []], pairs=[(0, 0), (0, 2), (1, 1), (2, 0), (2, 2), (1, 0)])
    m = smooth("test.m10.curves", N_GENES)
    con = m10.contributions(m, match)
    lay = con[0.1].layout
    assert lay.counts == {"n_pairs": 6, "n_pairs_no_control": 2, "n_pairs_no_decoy": 2,
                          "n_pairs_no_control_no_decoy": 1, "n_pairs_matched": 3}
    assert np.array_equal(lay.pair, [0, 2, 5]) and np.array_equal(lay.target_sizes, [3, 2, 1])
    for lam in LAMS:
        value = slow_values(m, match, lam)
        t, j = loop_statistic(match, value)
        assert j == 3 == con[lam].J and con[lam].T == pytest.approx(t, abs=1e-12)
        # the TF-weighted mean is over the two TFs that keep a pair, not over the three of the matching
        assert con[lam].T_tfw == pytest.approx(loop_statistic(match, value, tf_weighted=True)[0], abs=1e-12)
        assert con[lam].summary()["n_tfs"] == 2 and lay.n_tfs == 3 and con[lam].T_tfw != pytest.approx(t)

    flat = m.copy()
    flat[:, 19] = 0.25                                               # the control of target 5 has a constant curve
    con = m10.contributions(flat, match)
    for lam in LAMS:
        c = con[lam]
        assert np.array_equal(c.kept, [True, False, True]) and c.n_undefined == 1
        assert c.summary()["n_pairs_undefined"] == 1 and c.J == 2
        value = slow_values(m, match, lam)
        assert c.T == pytest.approx(loop_statistic(match, value, skip={2})[0], abs=1e-12)
        assert np.isfinite(m10.permutation_test(c, rng("test.m10.perm"), B=50)[lam]["T"].p)

    none = make_matching(tfs=[0], decoys=[[]], targets=[4], controls=[[17]], pairs=[(0, 0)])
    c = m10.contributions(m, none)[0.1]
    assert c.J == 0 and np.isnan(c.T) and c.layout.counts["n_pairs_no_decoy"] == 1
    r = m10.permutation_test(c, rng("test.m10.perm"), B=50)[0.1]["T"]
    assert np.isnan(r.p) and not r.reject() and r.draws == 0
    assert np.isnan(m10.pigeonhole_interval(c, rng("test.m10.boot"), B=20)[0.1]["T"].lo)
    assert np.isnan(m10.m10u(m, c, np.arange(20, 28), rng("test.m10.m10u"), 5)[0.1].p)


# ----------------------------------------------------------------------------
# Permutation tests
# ----------------------------------------------------------------------------


def test_permutation_mean_is_zero_and_the_enumeration_gives_the_exact_p():
    match = fixture_matching()
    con, value = random_contributions(match, "test.m10.random")
    sizes = con.layout.target_sizes
    assert np.array_equal(sizes, [4, 3, 2, 4, 4])
    every = list(itertools.product(*[range(k) for k in sizes]))                  # 384 assignments
    for kind in KINDS:
        t = loop_statistic(match, value, kind)[0]
        enumerated = np.array([loop_statistic(match, value, kind, assign=a)[0] for a in every])
        assert abs(enumerated.mean()) < 1e-15                                     # E T* = 0
        assert enumerated[0] == pytest.approx(t, abs=1e-15)                       # the observed assignment is one
        res = m10.permutation_test(con, rng("test.m10.unused"), (kind,), B=len(every))[0.1][kind]
        assert res.exact and res.draws == len(every) and not res.stopped
        assert np.allclose(res.null, enumerated, atol=1e-14, rtol=0)              # same order as the product
        count = sum(abs(x) >= abs(t) for x in enumerated)
        assert res.exceed == count and res.p == count / len(every) and res.p >= 1 / len(every)
    table = m10.unit_table(con, "T", "gene")
    for g, k in enumerate(sizes):
        assert abs(table[g, :k].sum()) < 1e-15 and np.all(table[g, k:] == 0)
    weighted = np.array([loop_statistic(match, value, "T", assign=a, tf_weighted=True)[0] for a in every])
    res = m10.permutation_test(con, rng("test.m10.unused"), ("T_tfw",), B=1000)[0.1]["T_tfw"]
    assert abs(weighted.mean()) < 1e-15 and np.allclose(res.null, weighted, atol=1e-14, rtol=0)
    # an enumeration takes no draw
    g = rng("test.m10.unused")
    m10.permutation_test(con, g, B=len(every))
    assert g.integers(0, 10**9) == rng("test.m10.unused").integers(0, 10**9)


def test_vectorised_draws_against_the_enumeration_and_a_brute_force_p():
    match = fixture_matching()
    con, value = random_contributions(match, "test.m10.random")
    sizes = con.layout.target_sizes
    B = 150                                                                        # fewer than 384: sampled
    res = m10.permutation_test(con, rng("test.m10.perm"), KINDS, B=B)[0.1]
    choice = rng("test.m10.perm").integers(0, sizes[None, :], size=(B, sizes.size))   # the draws, transcribed
    assert all(np.unique(choice[:, g]).size == sizes[g] for g in range(sizes.size))
    for kind in KINDS:
        t = loop_statistic(match, value, kind)[0]
        by_assignment = {a: loop_statistic(match, value, kind, assign=a)[0]
                         for a in itertools.product(*[range(k) for k in sizes])}
        null = np.array([by_assignment[tuple(row)] for row in choice])
        r = res[kind]
        assert not r.exact and r.draws == B and r.null.shape == (B,)
        assert np.allclose(r.null, null, atol=1e-14, rtol=0)
        b = sum(abs(x) >= abs(t) for x in null)
        assert r.exceed == b and r.p == (1 + b) / (B + 1) and r.stat == pytest.approx(t, abs=1e-15)
        assert r.reject(0.05) == ((1 + b) / (B + 1) <= 0.05)


def test_pair_level_replacement_draws_one_member_per_pair():
    match = fixture_matching()
    con, value = random_contributions(match, "test.m10.random")
    lay = con.layout
    B = 60
    r = m10.permutation_test(con, rng("test.m10.pair"), ("Theta_TF",), unit="pair", B=B)[0.1]["Theta_TF"]
    choice = rng("test.m10.pair").integers(0, lay.n_members[None, :], size=(B, lay.n_pairs))
    null = np.array([loop_statistic(match, value, "Theta_TF", pair_assign=row)[0] for row in choice])
    t = loop_statistic(match, value, "Theta_TF")[0]
    assert np.allclose(r.null, null, atol=1e-14, rtol=0) and r.unit == "pair"
    assert r.p == (1 + sum(abs(x) >= abs(t) for x in null)) / (B + 1)
    table = m10.unit_table(con, "Theta_TF", "pair")
    assert table.shape == (10, 4) and np.allclose(table.sum(axis=1), 0, atol=1e-15)
    with pytest.raises(ValueError):
        m10.permutation_test(con, rng("test.m10.pair"), unit="cell")
    with pytest.raises(ValueError):
        m10.permutation_test(con, rng("test.m10.pair"), ("Theta",))


def transcribed_stopping(exceed, h, b_max):
    """shared.resampling_rules: stop at the h-th exceedance, p = h / L after L draws; otherwise
    (b + 1) / (B_max + 1)."""
    b = 0
    for draw in range(1, b_max + 1):
        if exceed[draw - 1]:
            b += 1
            if b == h:
                return h / draw, draw, True
    return (b + 1) / (b_max + 1), b_max, False


def test_stopping_rule_against_a_direct_transcription():
    g = rng("test.m10.stop")
    for rate, n in ((0.5, 60), (0.1, 300), (0.02, 400), (0.0, 50), (1.0, 20), (1.0, 19)):
        for _ in range(5):
            exceed = g.random(n) < rate
            for h in (1, 5, 20):
                p, used, stopped = transcribed_stopping(exceed, h, n)
                got = m10.sequential_p(exceed, h)
                assert got == (p, used, int(exceed[:used].sum()), stopped)
                assert got == comparators.sequential_p(exceed, h)
            b = int(exceed.sum())
            assert m10.sequential_p(exceed) == ((1 + b) / (n + 1), n, b, False)
    assert m10.sequential_p(np.ones(20, dtype=bool), 20)[0] == 1.0
    assert m10.sequential_p(np.zeros(1999, dtype=bool), 20)[0] == 1 / 2000
    with pytest.raises(ValueError):
        m10.sequential_p(np.zeros(0, dtype=bool), 20)

    # in the test: one sequence of draws for the three windows, each window stops at its own exceedance
    match = fixture_matching()
    null_con, v_null = random_contributions(match, "test.m10.random")
    strong, v_strong = random_contributions(match, "test.m10.random", boost=1.5)
    lay = strong.layout
    wins = {0.05: m10.from_asymmetry(lay, null_con.a, null_con.s, 0.05),
            0.1: m10.from_asymmetry(lay, strong.a, strong.s, 0.1),
            0.2: m10.from_asymmetry(lay, 0.5 * null_con.a, null_con.s, 0.2)}
    values = {0.05: v_null, 0.1: v_strong, 0.2: {k: 0.5 * v for k, v in v_null.items()}}
    B, h = 400, 20                                                               # more than the 384 assignments
    fixed = m10.permutation_test(wins, rng("test.m10.seq"), B=B - 100)
    stopped = m10.permutation_test(wins, rng("test.m10.seq"), B=B - 100, h=h)
    choice = rng("test.m10.seq").integers(0, lay.target_sizes[None, :], size=(B - 100, 5))
    for lam in LAMS:
        f, s = fixed[lam]["T"], stopped[lam]["T"]
        assert np.array_equal(f.null, s.null) and not f.exact and not s.exact
        t = loop_statistic(match, values[lam])[0]
        exceed = [abs(loop_statistic(match, values[lam], assign=row)[0]) >= abs(t) for row in choice]
        p, used, stop = transcribed_stopping(exceed, h, B - 100)
        assert (s.p, s.draws, s.stopped) == (p, used, stop) and f.p == (1 + sum(exceed)) / (B - 100 + 1)
        assert s.exceed == sum(exceed[:used]) and f.draws == B - 100 and not f.stopped
        assert s.reject(0.05) == (p <= 0.05) and s.reject(0.025) == (p <= 0.025)
    assert np.array_equal(fixed[0.2]["T"].null, 0.5 * fixed[0.05]["T"].null)     # the same draws at every window
    assert stopped[0.05]["T"].stopped and not stopped[0.1]["T"].stopped
    assert stopped[0.1]["T"].p == (1 + stopped[0.1]["T"].exceed) / (B - 100 + 1) <= 0.025
    assert any((row == 0).all() for row in choice)       # the observed assignment is drawn and counts as a tie
    # with B_max at least the number of assignments, the enumeration replaces the stopping rule
    exact = m10.permutation_test(wins, rng("test.m10.seq"), B=B, h=h)[0.05]["T"]
    assert exact.exact and exact.draws == 384 and not exact.stopped and exact.p == exact.exceed / 384


def test_the_stopping_test_holds_its_level_on_exchangeable_input():
    """600 inputs in which a target and its controls are exchangeable: the oriented value of (TF, gene) is an
    effect of the gene, shared by the pairs of a target, plus noise, and that of (decoy, gene) is noise.  The
    gene-level permutation with Besag-Clifford stopping (M10 as the simulation runs it) rejects at about its
    level; a permutation that replaces the members pair by pair, which these inputs do not support, does not."""
    n_tf, n_target, n_inputs = 6, 12, 600
    match = make_matching(tfs=list(range(n_tf)),
                          decoys=[[10 + 3 * a + j for j in range(2 + a % 2)] for a in range(n_tf)],
                          targets=[30 + g for g in range(n_target)],
                          controls=[[50 + 3 * g + j for j in range(3)] for g in range(n_target)],
                          pairs=[(a % n_tf, g) for g in range(n_target) for a in range(g, g + 1 + g % 3)])
    lay = m10.layout(match)
    assert lay.n_pairs == 24 and np.bincount(lay.pair_target).tolist() == [1, 2, 3] * 4      # in-degrees 1 to 3
    assert np.prod(lay.target_sizes.astype(float)) > 1999                # too many assignments to enumerate
    own = lay.combo[:, 0, :]
    own = own[own >= 0]                                                  # the combinations (TF, member)
    p_gene, p_pair, stopped = np.empty(n_inputs), np.empty(n_inputs), 0
    for i in range(n_inputs):
        g = rng(f"test.leadlag.m10.level.input{i:03d}")
        effect = g.normal(0.0, 0.3, 100)                                 # one value per gene
        a = g.normal(0.0, 0.1, lay.ix.size)
        a[own] += effect[lay.iy[own]]
        con = m10.from_asymmetry(lay, a, np.ones(lay.ix.size), 0.1)
        res = m10.permutation_test(con, rng(f"test.leadlag.m10.level.perm{i:03d}"), ("T",), B=1999,
                                   h=m10.H_STOP)[0.1]["T"]
        assert not res.exact and res.draws <= 1999 and (res.exceed == m10.H_STOP) == res.stopped
        assert res.p == (m10.H_STOP / res.draws if res.stopped else (1 + res.exceed) / 2000)
        p_gene[i], stopped = res.p, stopped + res.stopped
        p_pair[i] = m10.permutation_test(con, rng(f"test.leadlag.m10.level.pair{i:03d}"), ("T",), unit="pair",
                                         B=1999, h=m10.H_STOP)[0.1]["T"].p
    # level 0.05: Monte Carlo SE 0.009 at 600 inputs; the bounds are about 3.4 SE wide
    assert 0.02 <= np.mean(p_gene <= 0.05) <= 0.08
    assert 0.005 <= np.mean(p_gene <= 0.025) <= 0.05                     # the Holm level of the power rows
    assert 0.45 <= p_gene.mean() <= 0.55 and stopped >= 0.95 * n_inputs  # near uniform; a null test stops early
    assert np.abs(np.quantile(p_gene, [0.25, 0.5, 0.75]) - [0.25, 0.5, 0.75]).max() < 0.06
    assert np.mean(p_pair <= 0.05) > 0.10                                # the inputs tell the two units apart


# ----------------------------------------------------------------------------
# M10u
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("decoy_term", [False, True])
def test_m10u_against_a_loop_over_sets_and_pairs(decoy_term):
    match = fixture_matching()
    m = smooth("test.m10.curves", N_GENES + 8)
    pool = np.arange(N_GENES, N_GENES + 8)
    lams = (0.05, 0.20) if decoy_term else LAMS
    con = m10.contributions(m, match, lams)
    n_sets = 9
    res = m10.m10u(m, con, pool, rng("test.m10.m10u"), n_sets, decoy_term=decoy_term)
    pick = rng("test.m10.m10u").integers(0, pool.size, size=(n_sets, 5))          # a pool gene per set and target
    for lam in lams:
        def theta_p(x, k):
            return float(th.pair_statistics(m, np.array([x]), np.array([k]), lam, spearman=False).theta_p[0])

        def value(ia, k):
            v = theta_p(match.tfs.gene[ia], k)
            if decoy_term:
                v -= np.mean([theta_p(d, k) for d in match.tfs.members[ia] if d >= 0])
            return v

        pairs = list(zip(match.pair_tf_index, match.pair_target_index))
        stat = np.mean([value(ia, match.targets.gene[ig]) for ia, ig in pairs])
        null = np.array([np.mean([value(ia, pool[pick[b, ig]]) for ia, ig in pairs]) for b in range(n_sets)])
        r = res[lam]
        assert r.stat == pytest.approx(stat, abs=1e-12) and np.allclose(r.null, null, atol=1e-12, rtol=0)
        assert r.centre == pytest.approx(null.mean(), abs=1e-12) and r.n_undefined == 0
        b = sum(abs(x - null.mean()) >= abs(stat - null.mean()) for x in null)
        assert r.p == (1 + b) / (n_sets + 1) and r.exceed == b and r.unit == "set"
        if not decoy_term:
            assert r.stat == pytest.approx(con[lam].theta[:, 0].mean(), abs=1e-14)
    with pytest.raises(ValueError):
        m10.m10u(m, con, np.zeros(0, dtype=int), rng("test.m10.m10u"))


def test_m10u_without_a_pair_has_no_centre():
    match = fixture_matching()
    m = smooth("test.m10.curves", N_GENES + 8)
    pool = np.arange(N_GENES, N_GENES + 8)
    con = m10.contributions(m, match, LAMS)
    lay = con[0.1].layout
    none = np.zeros(lay.n_pairs, dtype=bool)                             # a window that keeps no pair
    empty = {0.1: m10.from_asymmetry(lay, con[0.1].a, con[0.1].s, 0.1, pairs=none), 0.2: con[0.2]}
    res = m10.m10u(m, empty, pool, rng("test.m10.m10u"), 9)
    gone, kept = res[0.1], res[0.2]
    assert np.isnan(gone.stat) and np.isnan(gone.p) and gone.draws == 0 and gone.null.size == 0
    assert np.isnan(gone.centre)                         # the mean of the sets does not exist: not the 0 of a test
    assert np.isfinite(kept.centre) and kept.centre == pytest.approx(kept.null.mean())
    # a permutation without a pair keeps the centre 0 that its deviations are taken from
    perm = m10.permutation_test(empty, rng("test.m10.perm"), B=50)
    assert np.isnan(perm[0.1]["T"].stat) and perm[0.1]["T"].centre == 0.0 and perm[0.2]["T"].centre == 0.0


# ----------------------------------------------------------------------------
# Intervals, the pooled T and Holm
# ----------------------------------------------------------------------------


def loop_bootstrap(terms, tf, target, generator, B: int, two_way: bool) -> tuple[np.ndarray, int]:
    """Resample the TFs and the targets with replacement and weigh each pair by the product of the numbers of
    times its TF and its target were drawn; an empty resample is drawn again in the next round."""
    tfs, targets = sorted(set(tf)), sorted(set(target))
    values, todo, redrawn = [None] * B, list(range(B)), 0
    while todo:
        i_tf = generator.integers(0, len(tfs), size=(len(todo), len(tfs))) if two_way else None
        i_target = generator.integers(0, len(targets), size=(len(todo), len(targets)))
        again = []
        for row, b in enumerate(todo):
            drawn_targets = [targets[i] for i in i_target[row]]
            drawn_tfs = [tfs[i] for i in i_tf[row]] if two_way else None
            num = den = 0.0
            for j in range(len(terms)):
                w = drawn_targets.count(target[j]) * (drawn_tfs.count(tf[j]) if two_way else 1)
                num += w * terms[j]
                den += w
            if den == 0:
                again.append(b)
                redrawn += 1
            else:
                values[b] = num / den
        todo = again
    return np.array(values), redrawn


def test_pigeonhole_and_target_bootstrap_against_an_explicit_resampling_loop():
    match = fixture_matching()
    con, _ = random_contributions(match, "test.m10.random")
    lay = con.layout
    B = 120
    for two_way, function in ((True, m10.pigeonhole_interval), (False, m10.target_bootstrap_interval)):
        got = function(con, rng("test.m10.boot"), B)[0.1]
        for i, kind in enumerate(KINDS):
            want, redrawn = loop_bootstrap(list(con.pair_terms(kind)), list(lay.pair_tf), list(lay.pair_target),
                                           rng("test.m10.boot"), B, two_way)
            iv = got[kind]
            assert np.allclose(iv.draws, want, atol=1e-13, rtol=0) and iv.n_redrawn == redrawn and iv.B == B
            lo, hi = np.percentile(want, [2.5, 97.5])
            assert iv.lo == pytest.approx(lo, abs=1e-13) and iv.hi == pytest.approx(hi, abs=1e-13)
            assert iv.estimate == con.statistic(kind) and iv.covers(0.5 * (iv.lo + iv.hi))
            assert not iv.covers(iv.hi + 1.0) and not iv.covers(float("nan"))
    # the weights themselves: products of multiplicities
    g = rng("test.m10.weights")
    c_tf, c_target = m10.multiplicities(g, 4, 6), m10.multiplicities(g, 5, 6)
    assert np.all(c_tf.sum(axis=1) == 4) and np.all(c_target.sum(axis=1) == 5)
    w = m10.pair_weights(c_tf, c_target, lay.pair_tf, lay.pair_target)
    for b, j in itertools.product(range(6), range(10)):
        assert w[b, j] == c_tf[b, lay.pair_tf[j]] * c_target[b, lay.pair_target[j]]
    assert np.array_equal(m10.pair_weights(None, c_target, lay.pair_tf, lay.pair_target), c_target[:, lay.pair_target])
    with pytest.raises(ValueError):
        m10.pigeonhole_interval(con, rng("test.m10.boot"), B, statistics=("T_tfw",))


def test_an_empty_resample_is_drawn_again_and_windows_share_their_resamples():
    terms, tf, target = [0.3, -0.2], ["a", "b"], ["g", "h"]            # weights sum to 0 in 1 resample of 8
    want, redrawn = loop_bootstrap(terms, tf, target, rng("test.m10.empty"), 200, True)
    got, n_redrawn = m10.bootstrap_draws(terms, tf, target, rng("test.m10.empty"), 200)
    assert redrawn > 5 and n_redrawn == redrawn and np.allclose(got, want, atol=1e-15, rtol=0)
    assert np.all(np.isfinite(got)) and set(np.round(got, 12)) <= {0.3, -0.2, 0.05, round(0.4 / 3, 12),
                                                                    round(-0.1 / 3, 12)}

    match = fixture_matching()
    con, _ = random_contributions(match, "test.m10.random")
    lay = con.layout
    a_missing = con.a.copy()
    a_missing[lay.combo[3, 1, 1]] = np.nan                               # one value of pair 3 is undefined
    wins = {0.05: m10.from_asymmetry(lay, 2.0 * con.a, con.s, 0.05), 0.1: m10.from_asymmetry(lay, con.a, con.s, 0.1),
            0.2: m10.from_asymmetry(lay, a_missing, con.s, 0.2)}
    iv = m10.pigeonhole_interval(wins, rng("test.m10.boot"), 80, statistics=("T",))
    assert np.allclose(iv[0.05]["T"].draws, 2.0 * iv[0.1]["T"].draws, atol=1e-14, rtol=0)   # the same resamples
    assert wins[0.2].J == 9 and wins[0.2].n_undefined == 1 and np.isfinite(iv[0.2]["T"].lo)
    k = wins[0.2].kept
    g = rng("test.m10.boot")
    loop_bootstrap(list(con.pair_terms("T")), list(lay.pair_tf), list(lay.pair_target), g, 80, True)
    want, _ = loop_bootstrap(list(wins[0.2].pair_terms("T")[k]), list(lay.pair_tf[k]), list(lay.pair_target[k]), g,
                             80, True)                                    # the generator continues
    assert np.allclose(iv[0.2]["T"].draws, want, atol=1e-13, rtol=0)


def test_pooled_t_and_its_pigeonhole_interval():
    one = fixture_matching()
    two = make_matching(tfs=[0, 1], decoys=[[10], [11, 12]], targets=[4, 5, 6], controls=[[17], [18, 19], [20]],
                        pairs=[(0, 0), (0, 1), (1, 1), (1, 2)])
    c1, _ = random_contributions(one, "test.m10.random")
    c2, _ = random_contributions(two, "test.m10.random2")
    ids1 = (["TFa", "TFb", "TFc", "TFd"], ["g1", "g2", "g3", "g4", "g5"])
    ids2 = (["TFb", "TFx"], ["g5", "g1", "g9"])                          # TFb, g1 and g5 are in both lineages
    pooled = m10.pooled_statistic([c1.T, c2.T], [c1.J, c2.J])
    terms = np.concatenate([c1.pair_terms(), c2.pair_terms()])
    assert pooled == pytest.approx((10 * c1.T + 4 * c2.T) / 14, abs=1e-15)
    assert pooled == pytest.approx(terms.mean(), abs=1e-15)
    assert np.isnan(m10.pooled_statistic([np.nan, np.nan], [0, 0]))
    assert m10.pooled_statistic([np.nan, 0.5], [0, 3]) == 0.5
    tf = [ids1[0][i] for i in c1.layout.pair_tf] + [ids2[0][i] for i in c2.layout.pair_tf]
    target = [ids1[1][i] for i in c1.layout.pair_target] + [ids2[1][i] for i in c2.layout.pair_target]
    want, _ = loop_bootstrap(list(terms), tf, target, rng("test.m10.pool"), 100, True)
    iv = m10.pooled_pigeonhole([c1, c2], [ids1[0], ids2[0]], [ids1[1], ids2[1]], rng("test.m10.pool"), 100)
    assert np.allclose(iv.draws, want, atol=1e-13, rtol=0) and iv.estimate == pytest.approx(pooled, abs=1e-15)
    lo, hi = np.percentile(want, [2.5, 97.5])
    assert iv.lo == pytest.approx(lo, abs=1e-13) and iv.hi == pytest.approx(hi, abs=1e-13)
    with pytest.raises(ValueError):
        m10.pooled_pigeonhole([c1, m10.from_asymmetry(c2.layout, c2.a, c2.s, 0.2)], [ids1[0], ids2[0]],
                              [ids1[1], ids2[1]], rng("test.m10.pool"), 10)


def test_holm_against_a_hand_computation():
    # two lineages: the smaller p-value is tested at alpha / 2, the larger at alpha
    for p, adjusted, reject in (((0.03, 0.01), (0.03, 0.02), (True, True)),
                                ((0.04, 0.03), (0.06, 0.06), (False, False)),
                                ((0.02, 0.5), (0.04, 0.5), (True, False)),
                                ((0.026, 0.04), (0.052, 0.052), (False, False)),
                                ((0.7, 0.6), (1.0, 1.0), (False, False))):
        r, adj = m10.holm(p)
        assert np.allclose(adj, adjusted, atol=1e-15, rtol=0) and tuple(r) == reject
        assert np.array_equal(r, multiplicity.holm(np.array(p), 0.05))
    r, adj = m10.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06], atol=1e-15, rtol=0) and tuple(r) == (True, False, False)
    assert m10.ALPHA == 0.05 and bool(m10.decide(0.025, m10.ALPHA / 2)) and not m10.decide(0.0251, m10.ALPHA / 2)
    assert tuple(m10.decide([0.05, 0.0501, np.nan])) == (True, False, False)
    with pytest.raises(ValueError):
        m10.holm([0.2, np.nan])


# ----------------------------------------------------------------------------
# A matching of the matching module, the column map and determinism
# ----------------------------------------------------------------------------


def test_with_a_matching_of_the_matching_module_and_determinism():
    n, n_tf = 60, 6
    g = rng("test.m10.table")
    ids = np.array([f"ENSG{i:05d}" for i in range(n)])
    cls, net = np.ones(n, dtype=int), np.ones(n, dtype=bool)
    cls[10] = 0                                    # target 10 is the only landmark gene: it has no control
    net[5] = False                                 # TF 5 is the only gene without a net change: it has no decoy
    table = {"ensembl_id": ids, "is_tf": np.arange(n) < n_tf, "detect_frac": g.random(n), "mean_log": g.random(n),
             "r2_t": g.random(n), "cls": cls, "q": g.random(n), "net_change": net}
    pairs = [(0, 6), (0, 7), (1, 6), (1, 8), (2, 9), (2, 10), (3, 7), (4, 9), (5, 6), (5, 10), (3, 10)]
    tf_ids, target_ids = ids[[p[0] for p in pairs]], ids[[p[1] for p in pairs]]
    excluded = {t: target_ids[tf_ids == t].tolist() for t in np.unique(tf_ids)}
    match = mt.match(table, tf_ids, target_ids, excluded, rng("test.m10.controls"), rng("test.m10.decoys"))
    lay = m10.layout(match)
    assert np.array_equal(lay.pair, np.flatnonzero(match.pair_kept)) and lay.n_pairs == 7
    for key in ("n_pairs", "n_pairs_no_control", "n_pairs_no_decoy", "n_pairs_no_control_no_decoy"):
        assert lay.counts[key] == match.counts[key]
    assert lay.counts["n_pairs_no_control"] == 3 and lay.counts["n_pairs_no_decoy"] == 2
    assert np.array_equal(lay.tf_col, [p[0] for p in np.array(pairs)[lay.pair]])
    assert np.array_equal(lay.target_col, [p[1] for p in np.array(pairs)[lay.pair]])

    m = smooth("test.m10.curves60", n)
    con = m10.contributions(m, match)
    for lam in LAMS:
        value = slow_values(m, match, lam) if lam == 0.1 else None
        if value is not None:
            assert con[lam].T == pytest.approx(loop_statistic(match, value)[0], abs=1e-12)
    # curves in another column order, and lattice-last storage
    col = rng("test.m10.columns").permutation(n)
    moved = np.empty_like(m)
    moved[:, col] = m
    other = m10.contributions(moved, match, gene_col=col)
    last = m10.contributions(np.ascontiguousarray(m.T), match, lattice_last=True)
    for lam in LAMS:
        assert other[lam].T == con[lam].T == last[lam].T
        assert np.array_equal(other[lam].layout.ix, col[con[lam].layout.ix])

    def run(seed: str) -> list:
        perm = m10.permutation_test(con, rng(seed + ".a"), ("T", "Theta_TF"), B=199, h=20)
        pair = m10.permutation_test(con, rng(seed + ".b"), ("Theta_TF",), unit="pair", B=199, h=20)
        sets = m10.m10u(m, con, np.arange(30, 60), rng(seed + ".c"), 20)
        hole = m10.pigeonhole_interval(con, rng(seed + ".d"), 100)
        boot = m10.target_bootstrap_interval(con, rng(seed + ".e"), 100)
        out = []
        for lam in LAMS:
            out += [perm[lam]["T"].null, pair[lam]["Theta_TF"].null, sets[lam].null, hole[lam]["T"].draws,
                    boot[lam]["T"].draws,
                    np.array([perm[lam]["T"].p, perm[lam]["Theta_TF"].p, pair[lam]["Theta_TF"].p, sets[lam].p,
                              hole[lam]["T"].lo, hole[lam]["Theta_decoy"].hi, boot[lam]["T"].lo])]
        return out

    first, second, other_seed = run("test.m10.run"), run("test.m10.run"), run("test.m10.other")
    assert all(np.array_equal(x, y) for x, y in zip(first, second))
    assert not any(np.array_equal(x, z) for x, z in zip(first, other_seed))
    with pytest.raises(ValueError):
        m10.layout(match, gene_col=np.arange(5))
    with pytest.raises(ValueError):
        m10.permutation_test({0.1: con[0.1], 0.2: m10.contributions(m, match, [0.2])[0.2]}, rng("test.m10.x"))
