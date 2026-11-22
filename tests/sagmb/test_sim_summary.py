"""Tests of the summary helpers of the simulation tables (``sagmb.sim.summary``).

Every record is written by hand; nothing is simulated.

* each label rule at its boundary values, and on the reference arithmetic that ``shared.mc_interval`` prints; the
  wording by class of ``sim.replicate_policy``;
* counts from hand-made records (also read back from a store), the three ways a failure enters a rate, and the
  per-replicate counts of a pooled rate;
* the replicate bootstrap: reproducible from its label, equal to a direct loop, linear quantiles;
* the realised FDR in both of its cases, and paired differences against a hand computation.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_summary.py``
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from sagmb import common
from sagmb.common import PRESPECIFIED as P
from sagmb.sim import intervals as I
from sagmb.sim import store
from sagmb.sim import summary as S

NAN = math.nan


# ----------------------------------------------------------------------------- labels
def test_constants_are_those_of_the_keys():
    assert "[0.025, 0.075]" in P["shared"]["bradley_rule"] and S.BRADLEY_BAND == (0.025, 0.075)
    assert "[0.925, 0.975]" in P["shared"]["coverage_rule"] and S.COVERAGE_BAND == (0.925, 0.975)
    assert "fewer than 1,000 decided replicates" in P["sim"]["replicate_policy"] and S.RESOLVED_FROM == 1000
    assert "2,000 resamples" in P["shared"]["mc_interval"] and S.B_MCBOOT == 2000
    for text in ("'not resolved at R = <R>'", "'within the band at R = <R>'", "printed only for class C and D rows"):
        assert text in P["sim"]["replicate_policy"]


@pytest.mark.parametrize("lo, hi, bradley, band", [
    (0.025, 0.075, "calibrated", "within"), (0.03, 0.07, "calibrated", "within"),          # the band is closed
    (0.0249, 0.075, "unclear", "unresolved"), (0.025, 0.0751, "unclear", "unresolved"),
    (0.075, 0.09, "unclear", "unresolved"), (0.0751, 0.09, "anti-conservative", "above"),   # '>' is strict
    (0.0, 0.025, "unclear", "unresolved"), (0.0, 0.0249, "conservative", "below"),          # '<' is strict
    (0.0, 1.0, "unclear", "unresolved"), (NAN, NAN, "none", "none"),
])
def test_bradley_and_band_labels_at_their_boundaries(lo, hi, bradley, band):
    assert S.bradley_label(lo, hi) == bradley and S.band_label(lo, hi) == band


def test_bradley_label_on_the_reference_arithmetic_of_the_key():
    cp = I.clopper_pearson
    assert S.bradley_label(*cp(58, 1000)) == "calibrated" and S.bradley_label(*cp(59, 1000)) == "unclear"
    assert S.bradley_label(*cp(5, 20)) == "anti-conservative" and S.bradley_label(*cp(4, 20)) == "unclear"
    assert S.bradley_label(*cp(0, 146)) == "conservative" and S.bradley_label(*cp(0, 145)) == "unclear"
    assert all(S.bradley_label(*cp(x, 324)) != "calibrated" for x in range(325))      # needs n >= 325
    assert [round(S.p_calibrated(n), 3) for n in (300, 400, 500, 800, 1000, 1500, 2000)] == \
        [0.0, 0.177, 0.374, 0.776, 0.875, 0.977, 0.996]
    assert S.p_calibrated(999.5) == S.p_calibrated(1000) and math.isnan(S.p_calibrated(0))
    exp = S.expected_label_counts([1000] * 8)                                          # 0.125 'unclear' per cell
    assert round(exp["unclear"] / 8, 3) == 0.125 and sum(exp.values()) == pytest.approx(8.0)


@pytest.mark.parametrize("lo, hi, label", [
    (0.925, 0.975, "calibrated"), (0.9249, 0.975, "unclear"), (0.925, 0.9751, "unclear"), (0.90, 0.925, "unclear"),
    (0.90, 0.9249, "under-covering"), (0.975, 1.0, "unclear"), (0.9751, 1.0, "over-covering"), (NAN, 0.95, "none"),
])
def test_coverage_label_at_its_boundaries(lo, hi, label):
    assert S.coverage_label(lo, hi) == label


def test_coverage_label_on_the_non_coverage_scale_and_three_way_label():
    assert [S.coverage_label(lo, hi, "non_coverage") for lo, hi in
            ((0.025, 0.075), (0.0751, 0.2), (0.075, 0.2), (0.0, 0.0249), (0.0, 0.025))] == \
        ["calibrated", "under-covering", "unclear", "over-covering", "unclear"]
    for x, n in ((930, 1000), (951, 1000), (900, 1000), (995, 1000), (17, 20), (2000, 2000)):   # x covering intervals
        non = S.coverage_label(*I.clopper_pearson(n - x, n), scale="non_coverage")
        assert non == S.coverage_label(*I.clopper_pearson(x, n))
    limits = ((-0.2, -0.001), (-0.2, 0.0), (0.0, 0.2), (0.001, 0.2), (NAN, NAN))
    assert [S.three_way_label(lo, hi) for lo, hi in limits] == ["below", "contains", "contains", "above", "none"]
    assert S.three_way_label(0.2, 0.4, value=0.3) == "contains" and S.three_way_label(0.31, 0.4, value=0.3) == "above"


@pytest.mark.parametrize("label, row_class, n, printed", [
    ("unclear", "C", 1000, "unclear"), ("unclear", "D", 3000, "unclear"),
    ("unclear", "C", 999, "not resolved at R = 999"), ("unclear", "D", 500, "not resolved at R = 500"),
    ("unclear", "P", 2000, "not resolved at R = 2000"), ("unclear", "X", np.int64(50), "not resolved at R = 50"),
    ("calibrated", "C", 999, "calibrated"), ("calibrated", "D", 500, "calibrated"),
    ("calibrated", "P", 2000, "within the band at R = 2000"), ("calibrated", "X", 200, "within the band at R = 200"),
    ("anti-conservative", "P", 200, "anti-conservative"), ("under-covering", "X", 50, "under-covering"),
    ("within", "P", 200, "within"), ("unresolved", "P", 200, "unresolved"), ("none", "X", 0, "none"),
])
def test_wording_by_class(label, row_class, n, printed):
    assert S.class_wording(label, row_class, n) == printed
    assert S.class_wording("unclear", "C", 199, symbol="n") == "not resolved at n = 199"      # a placebo rate
    with pytest.raises(ValueError):
        S.class_wording(label, "A", n)


# ----------------------------------------------------------------------------- counts
def hand_records() -> pd.DataFrame:
    """Ten replicates of two methods.  M: decided in 0-6 (events in 0, 1, 2), untestable in 7, failed in 8 and 9.
    N: decided in every replicate (events in 0 and 5); its second indicator ``wide`` is 1 in 0-3."""
    rows = []
    for r in range(10):
        status = "decided" if r <= 6 else "untestable" if r == 7 else "failed fit" if r == 8 else "non-finite statistic"
        rows.append({"replicate": r, "method": "M", "unit": "state 1", "status": status,
                     "decision": int(r <= 2) if r <= 6 else None, "wide": None})
        rows.append({"replicate": r, "method": "N", "unit": "state 1", "status": "decided",
                     "decision": int(r in (0, 5)), "wide": r <= 3})
    return pd.DataFrame(rows)


COUNTS = [["M", 10, 9, 1, 2, 3], ["N", 10, 10, 0, 0, 2]]       # method, R, n_decided, n_untestable, n_failed, n_events


def test_counts_from_hand_made_records(tmp_path):
    recs = hand_records()
    tab = S.counts(recs)
    assert list(tab.columns) == ["method", "unit", "decision", "R", "n_decided", "n_untestable", "n_failed", "n_events"]
    assert tab.drop(columns=["unit", "decision"]).values.tolist() == COUNTS
    assert (tab["n_decided"] + tab["n_untestable"] == tab["R"]).all()
    two = S.counts(recs[recs["method"] == "N"], by="method", decisions={"reject": "decision", "wide": "wide"})
    assert two[["decision", "n_events"]].values.tolist() == [["reject", 2], ["wide", 4]]
    first = S.counts(recs[recs["replicate"] < 5], by=["method"])                     # the first 5 replicates only
    assert first[["R", "n_events"]].values.tolist() == [[5, 3], [5, 1]]
    with pytest.raises(ValueError, match="pooled rate"):                             # two rows per replicate
        S.counts(recs, by=["unit"])
    with pytest.raises(ValueError, match="non-event"):                               # decided without an indicator
        S.counts(recs, decisions=["wide"])
    st = store.Store(tmp_path, "sim.cond.s4b.T0")                                    # the same records, stored
    st.write(range(5), recs[recs["replicate"] < 5].drop(columns="wide"))
    st.write(range(5, 10), recs[recs["replicate"] >= 5].drop(columns="wide"))
    for categories in (False, True):
        stored = S.counts(st.read(categories=categories))
        assert stored.drop(columns=["unit", "decision"]).values.tolist() == COUNTS


def test_rate_counts_and_interval_by_failure_rule():
    assert S.rate_counts(3, 9, 2) == (3, 7)                       # outside a rule: failures leave n
    assert S.rate_counts(3, 9, 2, failures="event") == (5, 9)     # in a rule: each failure is an event
    assert S.rate_counts(3, 9, 2, failures="non_event") == (3, 9)
    r = S.rate_interval(3, 9, 2)
    assert (r.x, r.n, r.rate) == (3, 7, 3 / 7) and (r.lower, r.upper) == I.clopper_pearson(3, 7)
    assert S.rate_interval(3, 9, 2, "event")[:3] == (5 / 9, *I.clopper_pearson(5, 9))
    tab = S.counts(hand_records())
    arr = S.rate_interval(tab["n_events"], tab["n_decided"], tab["n_failed"])
    assert arr.n.tolist() == [7, 10] and arr.rate.tolist() == [3 / 7, 0.2]
    empty = S.rate_interval(0, 0)
    assert empty.n == 0 and math.isnan(empty.rate) and S.bradley_label(empty.lower, empty.upper) == "none"
    for bad in ((3, 2, 0), (1, 5, 5), (1, 5, 0, "ignored")):
        with pytest.raises(ValueError):
            S.rate_counts(*bad)


def test_replicate_counts_of_a_pooled_rate():
    # four replicates with three tests (edges) each
    spec = {0: [("decided", 1), ("decided", 1), ("decided", 0)],
            1: [("decided", 1), ("failed fit", None), ("decided", 0)],
            2: [("decided", 0), ("untestable", None), ("decided", 0)], 3: [("untestable", None)] * 3}
    recs = pd.DataFrame([{"replicate": r, "method": "M", "unit": f"edge {j}", "status": s, "decision": d}
                         for r, tests in spec.items() for j, (s, d) in enumerate(tests)])
    tab = S.replicate_counts(recs)
    assert list(tab.columns) == ["method", "replicate", "n_tests", "m", "x", "n_untestable", "n_failed"]
    assert tab[["m", "x", "n_untestable", "n_failed"]].values.tolist() == \
        [[3, 2, 0, 0], [2, 1, 0, 1], [2, 0, 1, 0], [0, 0, 3, 0]]
    for failures, m_x in (("event", [[3, 2], [3, 2], [2, 0], [0, 0]]), ("non_event", [[3, 2], [3, 1], [2, 0], [0, 0]])):
        assert S.replicate_counts(recs, failures=failures)[["m", "x"]].values.tolist() == m_x
    kg = I.korn_graubard(tab["x"], tab["m"])
    assert (kg.n_tests, kg.events, kg.clusters) == (7, 3, 3) and kg.rate == 3 / 7
    xc, mc = S.cluster_sums(tab["x"], tab["m"], ["p1", "p0", "p1", "p0"])           # two replicates per profile
    assert xc.tolist() == [1, 2] and mc.tolist() == [2, 5]


# ----------------------------------------------------------------------------- replicate bootstrap
VALUES = np.array([0.0, 0.0, 0.5, 1.0, 0.0, 0.25, 0.0, 1.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.1])
LABEL = "sim.cond.s4b.T2.mcboot.fdr"


def test_bootstrap_interval_is_reproducible_and_matches_a_direct_loop():
    lo, hi = S.bootstrap_interval(VALUES, np.mean, LABEL)
    assert (lo, hi) == S.bootstrap_interval(VALUES, np.mean, LABEL)
    assert (lo, hi) != S.bootstrap_interval(VALUES, np.mean, LABEL + "2")
    g, n = common.rng(LABEL), VALUES.size
    means = [VALUES[g.integers(0, n, size=n)].mean() for _ in range(2000)]        # resample b = 0, 1, ... in order
    s = np.sort(means)
    by_hand = [s[int(h)] + (h - int(h)) * (s[int(h) + 1] - s[int(h)]) for h in (0.025 * 1999, 0.975 * 1999)]
    assert (lo, hi) == pytest.approx(tuple(by_hand), abs=1e-15)                   # linear quantiles
    idx = common.rng(LABEL).integers(0, n, size=(2000, n))                        # the same draws in one call
    assert (lo, hi) == tuple(np.quantile(VALUES[idx].mean(axis=1), [0.025, 0.975]))
    mean, n_lo, n_hi = I.mean_interval(VALUES)                                    # near the normal interval
    assert lo < mean < hi and abs((hi - lo) / (n_hi - n_lo) - 1) < 0.15


def test_bootstrap_interval_of_rows_and_degenerate_cases():
    pairs = np.column_stack([VALUES, np.arange(1, 21)])                           # rows stay together
    g = common.rng(LABEL)
    direct = [(lambda v: v[:, 0].sum() / v[:, 1].sum())(pairs[g.integers(0, 20, size=20)]) for _ in range(300)]
    assert S.bootstrap_interval(pairs, S.ratio_of_sums, LABEL, B=300) == tuple(np.quantile(direct, [0.025, 0.975]))
    assert S.bootstrap_interval([0.3] * 7, np.mean, LABEL, B=50) == pytest.approx((0.3, 0.3))
    assert all(math.isnan(v) for v in S.bootstrap_interval([[1.0, 0.0]] * 5, S.ratio_of_sums, LABEL, B=20))


def test_realised_fdr_in_both_cases():
    v = np.array([0, 2, 0, 1, 0, 0, 3, 0])                                        # every hypothesis null: V = D
    assert S.fdp([1, 0, 3], [4, 0, 3]).tolist() == [0.25, 0.0, 1.0]
    assert S.realised_fdr(v, v, all_null=True) == (3 / 8, *I.clopper_pearson(3, 8))       # the FWER
    v2, d2 = np.array([1, 0, 0, 2, 0, 1]), np.array([4, 0, 5, 2, 3, 10])
    fdr, lo, hi = S.realised_fdr(v2, d2, all_null=False, label=LABEL)
    assert fdr == pytest.approx((0.25 + 1.0 + 0.1) / 6)
    assert (lo, hi) == S.bootstrap_interval(S.fdp(v2, d2), np.mean, LABEL)
    with pytest.raises(ValueError, match="V = D"):
        S.realised_fdr(v2, d2, all_null=True)


# ----------------------------------------------------------------------------- paired differences
def test_paired_difference_by_hand():
    p = S.paired_difference([1, 0, 1, 1, 0, 1, None], [0, 0, 1, 0, 0, None, 1])     # differences 1, 0, 0, 1, 0
    half = 1.96 * math.sqrt(0.3) / math.sqrt(5)          # SD^2 = (2 * 0.36 + 3 * 0.16) / 4 = 0.3
    assert (p.n, p.n_dropped, p.label) == (5, 2, "contains")
    assert (p.difference, p.lower, p.upper) == pytest.approx((0.4, 0.4 - half, 0.4 + half))
    up = S.paired_difference([1] * 9 + [0], [0] * 10)
    assert up.difference == 0.9 and up.label == "above"
    assert S.paired_difference([0] * 10, [1] * 9 + [0]).label == "below"
    one = S.paired_difference([1, None], [0, 1])
    assert (one.n, one.label) == (1, "none") and math.isnan(one.lower)


def test_paired_difference_aligns_replicates_and_bootstraps():
    a = pd.Series([1, 0, 1, 1], index=[3, 0, 1, 2], dtype="Int8")       # replicate 4 is missing here
    b = pd.Series([0.0, 0.0, 1.0, 0.0, 1.0], index=[0, 1, 2, 3, 4])
    p = S.paired_difference(a, b)
    assert (p.n, p.n_dropped) == (4, 1) and p.difference == pytest.approx(((0 - 0) + (1 - 0) + (1 - 1) + (1 - 0)) / 4)
    boot = S.paired_difference(a, b, mcboot=LABEL)                       # differences in replicate order 0, 1, 2, 3
    assert (boot.lower, boot.upper) == S.bootstrap_interval(np.array([0.0, 1.0, 0.0, 1.0]), np.mean, LABEL)
    assert boot.label == S.three_way_label(boot.lower, boot.upper) and boot.difference == p.difference
