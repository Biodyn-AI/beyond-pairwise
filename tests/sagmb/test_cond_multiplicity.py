"""Tests of ``sagmb.cond.multiplicity`` (key ``cond.screen_multiplicity``): BH, BY and Holm against direct
textbook loops and against statsmodels; the two-stage screen on an example worked by hand, including its stage-2
level; the point-null family; the truth flags and false-call counts of ``sim.cond_s4b``."""
from __future__ import annotations

import math

import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from sagmb.common import rng
from sagmb.cond import multiplicity as MU


def bh_loop(p, q, by=False):
    """Benjamini-Hochberg (1995), or Benjamini-Yekutieli (2001) with ``by``, as the papers state it."""
    n = len(p)
    c = sum(1 / i for i in range(1, n + 1)) if by else 1.0
    ranked = sorted(range(n), key=lambda i: p[i])
    last = 0
    for rank, i in enumerate(ranked, start=1):
        if p[i] <= rank * q / (n * c):
            last = rank
    out = [False] * n
    for i in ranked[:last]:
        out[i] = True
    return out


def holm_loop(p, level):
    """Holm (1979): step down through the ordered p-values and stop at the first that fails."""
    n = len(p)
    out = [False] * n
    for rank, i in enumerate(sorted(range(n), key=lambda i: p[i]), start=1):
        if p[i] > level / (n - rank + 1):
            break
        out[i] = True
    return out


def test_bh_by_holm_against_textbook_loops_and_statsmodels():
    g = rng("test.cond.multiplicity.procedures")
    for trial in range(20):
        n = int(g.integers(1, 40))
        p = g.uniform(size=n) ** g.choice([1, 3, 8])              # from uniform to many small p-values
        if trial % 4 == 0:
            p = np.round(p, 2)                                    # ties, zeros
        for q in (0.05, 0.2):
            library = {name: multipletests(p, q, method=name)[0].tolist() for name in ("fdr_bh", "fdr_by", "holm")}
            assert MU.bh(p, q).tolist() == bh_loop(list(p), q) == library["fdr_bh"]
            assert MU.by(p, q).tolist() == bh_loop(list(p), q, by=True) == library["fdr_by"]
            assert MU.holm(p, q).tolist() == holm_loop(list(p), q) == library["holm"]
    assert MU.bh(np.array([0.01, 0.04, 0.03, 0.5]), 0.05).tolist() == [True, False, False, False]
    assert MU.bh(np.array([0.01, 0.02, 0.03, 0.5]), 0.05).tolist() == [True, True, True, False]   # step-up
    assert MU.by(np.array([0.01, 0.02, 0.03, 0.5]), 0.05).tolist() == [False] * 4                 # 0.05 / (25/12)
    assert MU.holm(np.array([0.02, 0.012, 0.03]), 0.05).tolist() == [True, True, True]            # 0.036, 0.04, 0.03
    assert MU.holm(np.array([0.04, 0.012, 0.03]), 0.05).tolist() == [False, True, False]          # stops at 2 * 0.03
    assert MU.holm(np.array([0.5, 0.0]), 0.0).tolist() == [False, True]
    for f in (MU.bh, MU.by):
        assert f(np.array([]), 0.05).size == 0 and f(np.array([]), 0.05).dtype == bool
        with pytest.raises(ValueError):
            f(np.array([0.1, math.nan]), 0.05)
        with pytest.raises(ValueError):
            f(np.array([0.1, 1.2]), 0.05)
        with pytest.raises(ValueError):
            f(np.array([0.1]), 1.5)
    with pytest.raises(ValueError):
        MU.holm(np.array([0.1, math.nan]), 0.05)
    assert MU.Q_FDR == 0.05 and MU.M_FISHER_Z == 0.1


def test_screen_hand_example():
    # six edges; edge 3 has no testable contrast and is outside the family, so |E| = 5
    p = np.array([0.001, 0.5, 0.004,          # edge 0, K' = 3: p_e = 3 * 0.001 = 0.003
                  0.004,                      # edge 1, K' = 1 (two states, one test): p_e = 0.004
                  0.02, 0.6,                  # edge 2, K' = 2: p_e = 0.04
                  0.005, 0.0055, 0.5, 0.9,    # edge 4, K' = 4: p_e = 0.02
                  0.4, 0.3])                  # edge 5, K' = 2: p_e = 0.6
    ptr = np.array([0, 3, 4, 6, 6, 10, 12])
    s = MU.screen(p, ptr)
    assert s.p_edge[[0, 1, 2, 4, 5]] == pytest.approx([0.003, 0.004, 0.04, 0.02, 0.6]) and math.isnan(s.p_edge[3])
    # BH over 5 edges at q = 0.05: sorted p_e 0.003, 0.004, 0.02, 0.04, 0.6 against 0.01, 0.02, 0.03, 0.04, 0.05;
    # the largest rank that passes is 4 (0.04 <= 0.04), so R1 = 4 and the stage-2 level is 0.05 * 4 / 5 = 0.04
    assert s.selected.tolist() == [True, True, True, False, True, False]
    assert (s.n_family, s.n_selected) == (5, 4) and s.level2 == pytest.approx(0.04)
    # Holm at 0.04 within each selected edge:
    #   edge 0: 3 * 0.001 <= 0.04, 2 * 0.004 <= 0.04, 1 * 0.5 > 0.04      -> calls on 0.001 and 0.004
    #   edge 1: 1 * 0.004 <= 0.04                                         -> call
    #   edge 2: 2 * 0.02 <= 0.04, 1 * 0.6 > 0.04                          -> call on 0.02
    #   edge 4: 4 * 0.005 <= 0.04, 3 * 0.0055 <= 0.04, 2 * 0.5 > 0.04     -> calls on 0.005 and 0.0055
    assert s.calls.tolist() == [True, False, True, True, True, False, True, True, False, False, False, False]
    # BY in stage 1 divides the thresholds by 1 + 1/2 + ... + 1/5 = 137/60: 0.00438, 0.00876, 0.0131, ...;
    # 0.004 <= 0.00876 is the last that passes, so R1 = 2 and stage 2 runs at 0.05 * 2 / 5 = 0.02
    b = MU.screen(p, ptr, stage1="BY")
    assert b.selected.tolist() == [True, True, False, False, False, False] and b.level2 == pytest.approx(0.02)
    assert b.calls.tolist() == [True, False, True, True] + [False] * 8
    # another q
    assert MU.screen(p, ptr, q=0.001).n_selected == 0 and MU.screen(p, ptr, q=0.001).level2 == 0.0
    assert not MU.screen(p, ptr, q=0.001).calls.any()
    with pytest.raises(ValueError):
        MU.screen(p, ptr, stage1="bonferroni")
    with pytest.raises(ValueError):
        MU.screen(p, ptr[:-1])
    with pytest.raises(ValueError):
        MU.screen(np.where(p > 0.8, np.nan, p), ptr)
    none = MU.screen(np.array([]), np.array([0, 0, 0]))
    assert math.isnan(none.level2) and none.n_family == 0 and not none.selected.any() and none.calls.size == 0


def test_screen_against_a_loop_and_every_selected_edge_has_a_call():
    g = rng("test.cond.multiplicity.screen")
    for trial in range(20):
        n_edges = int(g.integers(1, 60))
        k = g.integers(0, 6, n_edges)                              # some edges without a testable contrast
        ptr = np.concatenate(([0], np.cumsum(k)))
        p = g.uniform(size=ptr[-1]) ** g.choice([1, 4, 10])
        if trial % 5 == 0:
            p = np.round(p, 3)
        for stage1 in ("BH", "BY"):
            s = MU.screen(p, ptr, 0.05, stage1)
            inside = [e for e in range(n_edges) if k[e] > 0]
            p_e = [min(1.0, k[e] * min(p[ptr[e]:ptr[e + 1]])) for e in inside]
            sel = bh_loop(p_e, 0.05, by=stage1 == "BY")
            assert s.selected[inside].tolist() == sel and not s.selected[k == 0].any()
            assert s.p_edge[inside] == pytest.approx(p_e) and np.isnan(s.p_edge[k == 0]).all()
            level = 0.05 * sum(sel) / len(inside) if inside else math.nan
            assert (math.isnan(level) and math.isnan(s.level2)) or s.level2 == pytest.approx(level, abs=1e-15)
            calls = np.zeros(p.size, dtype=bool)
            for e, chosen in zip(inside, sel):
                if chosen:
                    calls[ptr[e]:ptr[e + 1]] = MU.holm(p[ptr[e]:ptr[e + 1]], s.level2)
            assert np.array_equal(s.calls, calls)
            per_edge = np.array([s.calls[ptr[e]:ptr[e + 1]].sum() for e in range(n_edges)])
            assert np.all(per_edge[s.selected] >= 1) and np.all(per_edge[~s.selected] == 0)


def test_point_null():
    # NaN is outside the family: with 4 hypotheses the thresholds are 0.0125, 0.025, 0.0375, 0.05 and three p-values
    # pass; counted as 6 hypotheses (0.0083, 0.0167, 0.025, ...) only the first would
    p = np.array([0.001, math.nan, 0.036, 0.02, math.nan, 0.9])
    assert MU.point_null(p).tolist() == [True, False, True, True, False, False]
    assert MU.point_null(p, 0.02).tolist() == [True, False, False, False, False, False]
    assert MU.point_null(p, 0.02)[~np.isnan(p)].tolist() == MU.bh(p[~np.isnan(p)], 0.02).tolist()
    assert MU.point_null(np.array([math.nan, math.nan])).tolist() == [False, False]


def test_truth_flags_and_false_calls():
    # one state shifted by 0.3 among four: its contrast is 0.3, the others -0.3 / 3, on the boundary of |delta| <= 0.1
    mu = np.array([0.3, 0.0, 0.0, 0.0])
    delta = np.array([mu[k] - np.delete(mu, k).mean() for k in range(4)])
    assert MU.interval_null(delta).tolist() == [False, True, True, True]
    assert MU.interval_null([0.1 + 0.2 - 0.2, -0.1, 0.1000001, 0.05, -0.3]).tolist() == [True, True, False, True, False]
    assert MU.interval_null([0.15, 0.25], 0.2).tolist() == [True, False]
    null = np.array([True, True, False, True, True, True, False, False])
    ptr = np.array([0, 2, 3, 3, 6, 8])
    assert MU.edge_null(null, ptr).tolist() == [True, False, True, True, False]
    calls = np.array([True, False, True, False, False, True, True, False])
    assert MU.false_calls(calls, null) == (2, 4, 0.5)
    c = MU.false_calls(calls, null)
    assert (c.V, c.D, c.fdp) == (2, 4, 0.5)
    assert MU.false_calls(np.zeros(8, dtype=bool), null) == (0, 0, 0.0)          # FDP = V / max(D, 1)
    assert MU.false_calls(calls, np.ones(8, dtype=bool)) == (4, 4, 1.0)          # every hypothesis null: FWER event
    with pytest.raises(ValueError):
        MU.false_calls(calls, null[:-1])
    # stage-1 selections of the hand example above with the truth 'only edge 0 holds a meaningful contrast'
    p = np.array([0.001, 0.5, 0.004, 0.004, 0.02, 0.6, 0.005, 0.0055, 0.5, 0.9, 0.4, 0.3])
    ptr = np.array([0, 3, 4, 6, 6, 10, 12])
    truth = np.ones(12, dtype=bool)
    truth[0] = False
    s = MU.screen(p, ptr)
    assert MU.false_calls(s.calls, truth) == (5, 6, 5 / 6)
    assert MU.false_calls(s.selected, MU.edge_null(truth, ptr)) == (3, 4, 0.75)
