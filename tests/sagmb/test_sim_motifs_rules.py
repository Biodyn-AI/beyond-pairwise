"""Tests of the switching rules of the C3 simulation study and of the coverage flag (``sagmb.sim.motifs.rules``).

Every table is written by hand; nothing is simulated.

* the statuses at the boundary counts 5, 6, 11 and 12 of 120 against direct Beta quantiles, with the pass
  probabilities 0.919 and 0.705;
* Newcombe's method 10 against an implementation written here from the published formula, a worked example of
  the literature and the probabilities 0.737 and 0.984 that the register prints for clause (b);
* rule 7: clause (a), clause (b) with and without the veto, the flags, every failure count; the row of clause (b)
  is empty unless the clause is read;
* rule 8 at 5 and 6 of 40, on the row of the statistic that rule 7 chose; 0.206;
* rule 9: k = 188 at N0 = 200, each candidate B, a tie at the exact delta/4, non-finite and absent v_s; 0.796;
* the coverage flag at 220 and 221 of 240, its label in the class wording, and 'not evaluated' when rule 7 is
  unevaluable although the coverage rows exist;
* protected values when a row is absent; the rules in order, the file written and the note on every row.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_motifs_rules.py``
"""
from __future__ import annotations

import math
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sagmb.common import PRESPECIFIED
from sagmb.motifs import labels as L
from sagmb.sim import intervals as I
from sagmb.sim import summary
from sagmb.sim.motifs import rules as R

CAL, THETA = R.THETA_CAL, R.THETA
ARM_R = {"A1": 120, "A2": 30, "A3": 50, "A4": 40}
REGISTER = PRESPECIFIED["sim"]["switch_register"]["entries"]


# ----------------------------------------------------------------------------- hand-made tables
def count(entry, cell_id, role, candidate, reps, events, failed=0, n=None) -> dict:
    n = reps if n is None else n
    return {"entry": entry, "cell_id": cell_id, "role": role, "candidate": candidate, "R": reps, "n_decided": n,
            "n_untestable": reps - n, "n_failed": failed, "n_events": events}


def switch(excess=(3, 4), s2=(2, 2), cover=(115, 28, 48, 37)) -> list[dict]:
    """The count rows of entries 7 to 9 for both statistics: (theta_cal, theta) false-'excess' counts in A1 and
    decisive S2 counts, and the covering datasets per arm-A cell."""
    rows = []
    for s, x in zip(R.STATISTICS, excess):
        rows += [count(7, "A1", "excess", s, 120, x), count(7, "A4", "explained", s, 40, 0)]
        rows += [count(7, c, "coverage", s, ARM_R[c], k) for c, k in zip(ARM_R, cover)]
    rows += [count(8, "A1", "s2_decisive", s, 40, x) for s, x in zip(R.STATISTICS, s2)]
    rows += [count(9, c, "vs", s, ARM_R[c], 0) for s in R.STATISTICS for c in R.NULL_CELLS]
    return rows


def change(rows, entry, cell_id, role, candidate, **counts) -> list[dict]:
    out = [dict(r) for r in rows]
    hit = next(r for r in out if (r["entry"], r["cell_id"], r["role"], r["candidate"]) == (entry, cell_id, role,
                                                                                         candidate))
    hit.update(counts)
    return out


def drop(rows, entry, cell_id, role, candidate) -> list[dict]:
    return [r for r in rows if (r["entry"], r["cell_id"], r["role"], r["candidate"]) != (entry, cell_id, role,
                                                                                       candidate)]


def a4(cal=(), theta=(), failed_cal=(), failed_theta=(), n=40, truth_lower=0.2) -> pd.DataFrame:
    """The A4 companion table: the replicates in ``cal`` and ``theta`` are labelled 'explained' for that statistic
    and the others 'excess'; ``failed_*`` set the failure flag; two k* values are realised."""
    rows = []
    for r in range(n):
        for s, explained, failed in ((CAL, cal, failed_cal), (THETA, theta, failed_theta)):
            rows.append({"replicate": r, "statistic": s, "label": "explained" if r in explained else "excess",
                         "failed": int(r in failed), "k_star": 11 + r % 2, "truth": 0.3, "truth_mc_error": 0.01,
                         "truth_lower": truth_lower})
    return pd.DataFrame(rows)


def vs(cal, theta) -> pd.DataFrame:
    """The companion table of v_s: 200 values per statistic for A1 (120), A2 (30) and A3 (50), in this order."""
    cells = np.repeat(R.NULL_CELLS, [120, 30, 50])
    reps = np.concatenate([np.arange(120), np.arange(30), np.arange(50)])
    return pd.concat([pd.DataFrame({"cell_id": cells, "replicate": reps, "statistic": s, "v_s": np.asarray(v, float)})
                      for s, v in ((CAL, cal), (THETA, theta))], ignore_index=True)


def spread(n_high: int, ratio: float, B: int = 10, n: int = 200) -> np.ndarray:
    """n values of v_s of which ``n_high`` have sqrt(v_s / B) = ``ratio`` x delta/4 and the others a tenth of
    delta/4, the high ones scattered over the cells."""
    v = np.full(n, B * (0.1 * R.THRESHOLD) ** 2)
    v[np.linspace(0, n - 1, n_high).round().astype(int)] = B * (ratio * R.THRESHOLD) ** 2
    return v


LOW = spread(0, 1.0)


def rows_of(result, clause, **where) -> pd.DataFrame:
    t = result.rows[result.rows["clause"] == clause]
    for k, v in where.items():
        t = t[t[k] == v]
    return t


def b_row_is_empty(result, note: str) -> bool:
    """Whether the row of clause (b) holds no difference, no limit and no pass, and the given note."""
    row = rows_of(result, R.C_B).iloc[0]
    return bool(row[["estimate", "lower", "upper"]].isna().all() and row["pass"] == "" and row["note"] == note
                and row["n"] == 40 and not result.detail["read_b"])


# ----------------------------------------------------------------------------- statuses of motifs.label_oc_rule
@pytest.mark.parametrize("x, status", [(0, "pass"), (5, "pass"), (6, "undetermined"), (11, "undetermined"),
                                       (12, "fail"), (30, "fail")])
def test_status_at_the_boundary_counts_of_120(x, status):
    st = R.label_oc_status(x, 120)
    assert st.status == status and st.passes == (status == "pass") and (st.x, st.n) == (x, 120)
    lower = stats.beta.ppf(0.025, x, 120 - x + 1) if x else 0.0
    upper = stats.beta.ppf(0.975, x + 1, 120 - x)
    assert (st.lower, st.upper) == pytest.approx((lower, upper), rel=1e-10)
    assert (upper <= 0.10) == (status == "pass") and (lower > 0.05) == (status == "fail")
    assert (st.x_pass, st.x_fail) == (5, 12)


def test_status_limits_and_pass_probabilities_are_those_of_the_register():
    assert round(R.label_oc_status(5, 120).upper, 4) == 0.0946 and round(R.label_oc_status(12, 120).lower, 4) == 0.0527
    direct = {p: sum(math.comb(120, x) * p ** x * (1 - p) ** (120 - x) for x in range(6)) for p in (0.025, 0.0375)}
    st = R.label_oc_status(3, 120)
    assert st.p_pass == pytest.approx(direct, rel=1e-10)
    assert [round(v, 3) for v in st.p_pass.values()] == [0.919, 0.705]
    oc = REGISTER[6]["operating_characteristic"]
    assert "P(pass | false-'excess' 0.025, nominal) = 0.919" in oc and "(1.5 x nominal) = 0.705" in oc
    assert R.p_pass(80, 0.025) == pytest.approx(0.677, abs=5e-4)        # the register's figure at R = 80
    assert R.label_oc_status(0, 20).status == "undetermined"            # 0 of 20: upper limit 0.168


# ----------------------------------------------------------------------------- Newcombe method 10
def newcombe_reference(a, b, c, d, z=stats.norm.ppf(0.975)):
    """Method 10 of Newcombe (1998) from the published steps: Wilson limits as the roots of the score equation,
    phi with its continuity rule, then the two square-root half-widths."""
    n = a + b + c + d

    def wilson(x):
        roots = np.roots([1 + z * z / n, -(2 * x / n + z * z / n), (x / n) ** 2])
        return float(min(roots.real)), float(max(roots.real))
    (l2, u2), (l3, u3) = wilson(a + b), wilson(a + c)
    A, Bq = (a + b) * (c + d) * (a + c) * (b + d), a * d - b * c
    if A == 0:
        phi = 0.0
    elif Bq > n / 2:
        phi = (Bq - n / 2) / math.sqrt(A)
    elif Bq >= 0:
        phi = 0.0
    else:
        phi = Bq / math.sqrt(A)
    p2, p3 = (a + b) / n, (a + c) / n
    delta = math.sqrt((p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u3 - p3) + (u3 - p3) ** 2)
    eps = math.sqrt((u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p3 - l3) + (p3 - l3) ** 2)
    return (b - c) / n, (b - c) / n - delta, (b - c) / n + eps


def test_newcombe_method_10_against_the_published_formula():
    for a, b, c in product(range(13), repeat=3):                        # every paired table of 12 units
        if a + b + c <= 12:
            got = R.newcombe_paired(a, b, c, 12 - a - b - c)
            assert tuple(got[:3]) == pytest.approx(newcombe_reference(a, b, c, 12 - a - b - c), abs=1e-7)
            assert -1 <= got.lower <= got.difference <= got.upper <= 1 and got.n == 12
    for table in ((30, 9, 1, 0), (3, 12, 2, 23), (0, 5, 0, 35), (7, 0, 0, 33)):
        assert tuple(R.newcombe_paired(*table)[:3]) == pytest.approx(newcombe_reference(*table), abs=1e-9)
    worked = R.newcombe_paired(14, 5, 0, 22)                            # 41 pairs: 0.122, 95% interval 0.011 to 0.226
    assert [round(v, 3) for v in worked[:3]] == [0.122, 0.011, 0.226]
    same = R.newcombe_paired(7, 0, 0, 33)                               # no discordant pair
    assert same.difference == 0 and same.lower < 0 < same.upper
    with pytest.raises(ValueError):
        R.newcombe_paired(0, 0, 0, 0)


@pytest.mark.parametrize("discordance, printed", [(0.15, 0.737), (0.25, 0.984)])
def test_newcombe_reproduces_the_clause_b_probabilities_of_the_register(discordance, printed):
    """P(the lower limit is above 0) over 40 datasets when both statistics say 'explained' in a share 0.10 and
    theta^cal alone in the stated share: every table with a positive probability is enumerated."""
    total = 0.0
    for both in range(41):
        for cal_only in range(41 - both):
            if R.newcombe_paired(both, cal_only, 0, 40 - both - cal_only).lower > 0:
                total += stats.multinomial.pmf([both, cal_only, 40 - both - cal_only], 40,
                                               [0.10, discordance, 0.90 - discordance])
    assert total == pytest.approx(printed, abs=5e-4)
    assert f"{printed}" in REGISTER[6]["operating_characteristic"]


# ----------------------------------------------------------------------------- rule 7
def test_clause_a_switches_when_theta_passes_and_theta_cal_does_not():
    for x_cal, status in ((6, "undetermined"), (12, "fail")):
        res = R.primary_statistic(switch(excess=(x_cal, 5)), a4(cal=range(12)))
        assert res.value == "theta" and res.evaluated and res.protected == "theta_cal"
        assert b_row_is_empty(res, "not read: theta_cal does not pass")  # clause (b) is not computed
        assert res.detail["status"] == {CAL: status, THETA: "pass"}
        assert res.detail["clause_a"] and not res.detail["clause_b"] and res.detail["flag"] == ""
        cand = rows_of(res, R.C_CANDIDATE)
        assert cand["status"].tolist() == [status, "pass"] and cand["pass"].tolist() == ["fail", "pass"]
        assert cand["x"].tolist() == [x_cal, 5] and cand["R"].tolist() == [120, 120]
        assert set(res.rows["value"]) == {"theta"} and set(res.rows["outcome"]) == {"evaluated"}


@pytest.mark.parametrize("excess, flag, who", [
    ((3, 6), "", "theta does"), ((6, 6), L.FLAG_NOT_RESOLVED, "theta and theta_cal do"),
    ((11, 12), L.FLAG_NOT_RESOLVED, "theta and theta_cal do"),
    ((12, 6), L.FLAG_NOT_CALIBRATED, "theta and theta_cal do"),
    ((40, 40), L.FLAG_NOT_CALIBRATED, "theta and theta_cal do")])
def test_theta_cal_stays_with_its_flag_when_theta_does_not_pass(excess, flag, who):
    res = R.primary_statistic(switch(excess=excess), a4(cal=range(12)))    # clause (b) would hold if both passed
    assert res.value == "theta_cal" and res.evaluated and res.detail["flag"] == flag
    assert not res.detail["clause_a"] and not res.detail["clause_b"]
    assert set(res.rows["flag"]) == {flag}
    assert rows_of(res, R.C_ENTRY)["status"].item() == res.detail["status"][CAL]
    # the difference lies above 0, and the row of clause (b) still prints none: the clause is not read
    assert res.detail["paired"].lower > 0 and b_row_is_empty(res, f"not read: {who} not pass")
    assert rows_of(res, R.C_B_COUNT)["x"].tolist() == [12, 0]           # the counts per statistic stay


def test_clause_b_with_and_without_the_veto():
    counts = switch(excess=(3, 4))                                      # both pass
    table = a4(cal=range(12), theta=(0,))                               # 'explained': theta_cal 12, theta 1 (shared)
    res = R.primary_statistic(counts, table)
    paired = res.detail["paired"]
    assert tuple(paired[3:]) == (1, 11, 0, 28) and tuple(paired[:3]) == pytest.approx(newcombe_reference(1, 11, 0, 28))
    assert paired.lower > 0 and res.detail["evaluable"] and res.detail["clause_b"] and not res.detail["clause_a"]
    assert res.value == "theta" and res.detail["flag"] == "" and res.detail["read_b"]
    row = rows_of(res, R.C_B).iloc[0]
    assert row["note"] == "both 1, theta_cal only 11, theta only 0, neither 28"
    assert (row["estimate"], row["lower"], row["upper"]) == pytest.approx(tuple(paired[:3]))
    assert row["pass"] == "pass" and row["interval"] == "Newcombe method 10" and row["cell_id"] == "A4"
    assert rows_of(res, R.C_B_COUNT)["x"].tolist() == [12, 1]
    # the veto: a truth whose lower limit does not exceed delta at one realised k*, for either statistic
    for where, value in ((1, L.DELTA), (0, 0.05), (41, math.nan)):
        vetoed = table.copy()
        vetoed.loc[where, "truth_lower"] = value
        res = R.primary_statistic(counts, vetoed)
        assert res.value == "theta_cal" and res.evaluated and not res.detail["evaluable"]
        assert not res.detail["clause_b"] and res.detail["flag"] == ""  # theta_cal passes: no flag
        assert rows_of(res, R.C_B_VETO)["pass"].item() == "fail"
        assert rows_of(res, R.C_B_TRUTH)["pass"].tolist().count("fail") == 1
        row = rows_of(res, R.C_B).iloc[0]                               # both pass: the clause is read and printed
        assert res.detail["read_b"] and row["lower"] > 0 and row["pass"] == "fail"
    assert len(rows_of(R.primary_statistic(counts, table), R.C_B_TRUTH)) == 4       # 2 statistics x 2 k* values
    # the veto never enters clause (a)
    assert R.primary_statistic(switch(excess=(6, 4)), a4(truth_lower=0.0)).value == "theta"
    # an interval that reaches 0 does not license the switch
    even = R.primary_statistic(counts, a4(cal=range(5), theta=range(3, 8)))
    assert even.value == "theta_cal" and even.detail["paired"].difference == 0 and not even.detail["clause_b"]
    few = R.primary_statistic(counts, a4(cal=range(3)))
    assert few.detail["paired"].lower <= 0 < few.detail["paired"].difference and few.value == "theta_cal"


def test_failures_count_against_theta_in_clause_b_and_as_excess_in_a1():
    counts = switch(excess=(3, 4))
    base = R.primary_statistic(counts, a4(cal=range(12)))
    assert base.value == "theta" and tuple(base.detail["paired"][3:]) == (0, 12, 0, 28)
    # a failed dataset of theta is a false 'explained' of theta
    res = R.primary_statistic(counts, a4(cal=range(12), failed_theta=range(20, 30)))
    assert tuple(res.detail["paired"][3:]) == (0, 12, 10, 18) and res.value == "theta_cal"
    counted = rows_of(res, R.C_B_COUNT, statistic=THETA).iloc[0]
    assert (counted["x"], counted["n_failed"], counted["n_events"], counted["n"]) == (10, 10, 0, 40)
    # a failed dataset of theta_cal is none of theta_cal, whatever its label
    res = R.primary_statistic(counts, a4(cal=range(12), failed_cal=range(8)))
    assert tuple(res.detail["paired"][3:]) == (0, 4, 0, 36)
    counted = rows_of(res, R.C_B_COUNT, statistic=CAL).iloc[0]
    assert (counted["x"], counted["n_failed"], counted["n_events"]) == (4, 8, 4)
    # a label 'not finite' is a failure without the flag; the flag may be written as text
    table = a4(cal=range(12))
    table.loc[(table["statistic"] == THETA) & (table["replicate"] >= 30), "label"] = L.NOT_FINITE
    assert tuple(R.primary_statistic(counts, table).detail["paired"][3:]) == (0, 12, 10, 18)
    table = a4(cal=range(12), failed_theta=range(20, 30))
    table["failed"] = table["failed"].map({0: "False", 1: "True"})
    assert tuple(R.primary_statistic(counts, table).detail["paired"][3:]) == (0, 12, 10, 18)
    # A1: a failed fit or a non-finite interval is a false 'excess' of either statistic
    res = R.primary_statistic(change(counts, 7, "A1", "excess", THETA, n_events=3, n_failed=3), a4())
    assert res.detail["status"][THETA] == "undetermined" and res.value == "theta_cal"
    row = rows_of(res, R.C_CANDIDATE, candidate=THETA).iloc[0]
    assert (row["x"], row["n"]) == (6, 120) and row["rate_without_failures"] == pytest.approx(3 / 117)
    res = R.primary_statistic(change(counts, 7, "A1", "excess", CAL, n_events=2, n_failed=4), a4())
    assert res.detail["status"][CAL] == "undetermined" and res.value == "theta"       # clause (a)
    # a pass on fewer than half of the replicates reads undetermined
    res = R.primary_statistic(change(counts, 7, "A1", "excess", THETA, n_decided=50, n_untestable=70, n_events=0),
                              a4(cal=range(12)))
    assert res.detail["statuses"][THETA].status == "pass" and res.detail["status"][THETA] == "undetermined"
    assert res.value == "theta_cal"


def test_rule_7_is_unevaluable_when_a_row_is_absent():
    counts, table = switch(excess=(12, 3)), a4()                        # evaluated, this would give theta
    assert R.primary_statistic(counts, table).value == "theta"
    cases = {"A1 excess theta": (drop(counts, 7, "A1", "excess", THETA), table),
             "A1 excess theta_cal": (drop(counts, 7, "A1", "excess", CAL), table),
             "A4 explained theta": (drop(counts, 7, "A4", "explained", THETA), table),
             "sim_motifs_switch_a4_labels: no rows": (counts, None),
             "sim_motifs_switch_a4_labels: 39 datasets with both statistics of 40": (counts, table.iloc[:-1]),
             "A1 excess theta: no decided replicate": (
                 change(counts, 7, "A1", "excess", THETA, n_decided=0, n_untestable=120, n_events=0), table)}
    for reason, (c, t) in cases.items():
        res = R.primary_statistic(c, t)
        assert res.value == "theta_cal" and res.outcome == "unevaluable" and not res.evaluated
        assert res.detail["flag"] == L.FLAG_NOT_EVALUATED and reason in res.detail["missing"]
        assert set(res.rows["outcome"]) == {"unevaluable"} and set(res.rows["reason"]) == {reason}
        assert set(rows_of(res, R.C_CANDIDATE)["status"]) == {"unevaluable"}
        assert rows_of(res, R.C_ENTRY)["status"].item() == "unevaluable"
        assert len(rows_of(res, R.C_B)) == 0 or b_row_is_empty(res, "not read: the entry is unevaluable")
    # replicates r >= R of the A4 rows are not read
    more = pd.concat([a4(cal=range(12)), a4(n=45).iloc[80:]], ignore_index=True)
    assert R.primary_statistic(switch(), more).detail["paired"].n == 40
    with pytest.raises(ValueError):
        R.primary_statistic(switch() + [count(7, "A1", "excess", THETA, 120, 1)], table)


# ----------------------------------------------------------------------------- rule 8
@pytest.mark.parametrize("x, value", [(0, "label"), (5, "label"), (6, "ratio_only"), (40, "ratio_only")])
def test_s2_core_at_the_boundary_counts_of_40(x, value):
    res = R.s2_core(switch(s2=(x, 0)))
    assert res.value == value and res.protected == "label" and res.evaluated
    assert (res.detail["x"], res.detail["n"], res.detail["x_min"]) == (x, 40, 6)
    assert res.detail["lower"] == pytest.approx(stats.beta.ppf(0.025, x, 41 - x) if x else 0.0, rel=1e-10)
    assert (res.detail["lower"] > 0.05) == (value == "ratio_only")
    assert rows_of(res, R.C_CELL)["x"].item() == x and rows_of(res, R.C_ENTRY)["candidate"].item() == value


def test_s2_core_reads_the_statistic_of_rule_7_and_counts_failures_as_decisive():
    counts = switch(s2=(2, 6))
    assert R.s2_core(counts, "theta_cal").value == "label" and R.s2_core(counts, "theta").value == "ratio_only"
    seven = R.primary_statistic(switch(excess=(12, 3)), a4())
    assert seven.value == "theta" and R.s2_core(counts, seven).detail["statistic"] == "theta"
    res = R.s2_core(counts, "theta")
    assert rows_of(res, R.C_REPORTED)["candidate"].tolist() == ["theta_cal"]        # printed, not read
    failed = change(switch(s2=(3, 0)), 8, "A1", "s2_decisive", CAL, n_failed=3)
    assert R.s2_core(failed).value == "ratio_only" and R.s2_core(failed).detail["x"] == 6
    assert round(I.clopper_pearson(6, 40)[0], 4) == 0.0571 and round(I.clopper_pearson(5, 40)[0], 4) == 0.0419
    oc = R.s2_core(counts).oc
    assert round(oc[R.OC_RATIO_ONLY_TWICE], 3) == 0.206 and round(oc[R.OC_RATIO_ONLY_NOMINAL], 3) == 0.014
    assert oc[R.OC_RATIO_ONLY_TWICE] == pytest.approx(1 - stats.binom.cdf(5, 40, 0.10))
    assert "detection 0.206" in REGISTER[7]["operating_characteristic"]
    for absent in (drop(counts, 8, "A1", "s2_decisive", CAL),
                   change(counts, 8, "A1", "s2_decisive", CAL, n_decided=0, n_untestable=40, n_events=0)):
        res = R.s2_core(absent)
        assert res.value == "label" and res.outcome == "unevaluable" and res.detail["missing"]
    with pytest.raises(ValueError):
        R.s2_core(counts, "theta_m")


# ----------------------------------------------------------------------------- rule 9
def test_order_index():
    assert R.order_index(200) == 188
    for n in (29, 60, 200, 240):                        # the definition, by a direct search
        k = next(k for k in range(1, n + 1) if stats.binom.cdf(k - 1, n, 0.9) >= 0.95)
        assert R.order_index(n) == k
    assert stats.binom.cdf(187, 200, 0.9) == pytest.approx(0.968, abs=5e-4) and stats.binom.cdf(186, 200, 0.9) < 0.95
    assert R.order_index(28) is None and R.order_index(29) == 29        # 1 - 0.9^n >= 0.95 from n = 29


@pytest.mark.parametrize("cal, theta, value, met", [
    ((12, 9.0), (12, 9.0), 10, True),                   # 12 of 200 above at every B: the 188th value is low
    ((13, 1.3), (0, 1.0), 20, True),                    # 13 above at B = 10; 1.3 / sqrt(2) < 1 at B = 20
    ((0, 1.0), (13, 2.0), 50, True),                    # both statistics must qualify: 2 / sqrt(5) < 1
    ((13, 3.0), (13, 1.3), 100, True),                  # 3 / sqrt(10) < 1: the last candidate qualifies
    ((13, 4.0), (0, 1.0), 100, False),                  # none qualifies: the protected value
])
def test_b_fold_start_takes_the_smallest_qualifying_candidate(cal, theta, value, met):
    res = R.b_fold_start(vs(spread(*cal), spread(*theta)))
    assert res.value == value and res.detail["met"] == met and res.evaluated and res.protected == 100
    assert rows_of(res, R.C_ENTRY)["pass"].item() == ("met" if met else "not met")
    assert res.detail["N0"] == {CAL: 200, THETA: 200} and res.detail["k"] == {CAL: 188, THETA: 188}
    assert res.detail["exceed"][(10, CAL)] == (cal[0] if cal[1] > 1 else 0)
    passes = res.detail["passes"]
    assert [B for B in R.B_CANDIDATES if passes[B]] == ([B for B in R.B_CANDIDATES if B >= value] if met else [])
    for (B, s), limit in res.detail["limits"].items():  # the 188th smallest of sqrt(v_s / B), directly
        v = spread(*(cal if s == CAL else theta))
        assert limit == pytest.approx(sorted(math.sqrt(x / B) for x in v)[187], rel=1e-12)
    assert len(rows_of(res, R.C_B_FOLD)) == 8 and len(rows_of(res, R.C_CELL)) == 6


def test_b_fold_start_tie_at_the_exact_delta_over_four():
    assert R.THRESHOLD == math.log(1.10) / 4 and round(R.THRESHOLD, 4) == 0.0238
    v = 10 * R.THRESHOLD ** 2                           # the largest v_s with sqrt(v_s / 10) <= delta/4
    while math.sqrt(v / 10) > R.THRESHOLD:
        v = math.nextafter(v, 0.0)
    while math.sqrt(math.nextafter(v, math.inf) / 10) <= R.THRESHOLD:
        v = math.nextafter(v, math.inf)
    assert math.sqrt(v / 10) == R.THRESHOLD             # a tie
    tied, above = LOW.copy(), LOW.copy()
    tied[:13], above[:13] = v, math.nextafter(v, math.inf)
    assert R.b_fold_start(vs(tied, LOW)).value == 10 and R.b_fold_start(vs(above, LOW)).value == 20
    assert R.b_fold_start(vs(tied, LOW)).detail["exceed"][(10, CAL)] == 0
    # the printed 0.0238 is a rounding: 0.02382 lies above it and below the exact delta/4
    assert R.b_fold_start(vs(spread(13, 0.02382 / R.THRESHOLD), LOW)).value == 10
    assert R.b_fold_start(vs(spread(13, 0.02383 / R.THRESHOLD), LOW)).value == 20


def test_b_fold_start_counts_non_finite_and_absent_values_as_infinite():
    for bad in (math.nan, math.inf, -1.0):
        v = LOW.copy()
        v[:12] = bad
        assert R.b_fold_start(vs(v, LOW)).value == 10   # 12 of 200 may be infinite
        v[150] = bad
        res = R.b_fold_start(vs(LOW, v))                # the 13th: infinite at every B
        assert res.value == 100 and not res.detail["met"] and res.detail["limits"][(100, THETA)] == math.inf
        assert rows_of(res, R.C_CELL, statistic=THETA)["n_failed"].tolist() == [12, 0, 1]
    # with the count rows, a dataset of R without a row counts as infinite and r >= R is not read
    table = vs(spread(12, 1.3), LOW)
    assert R.b_fold_start(table, switch()).value == 10
    cut = table.drop(index=5)                           # A1 replicate 5 of theta_cal, one of the low values
    assert R.b_fold_start(cut, switch()).value == 20 and R.b_fold_start(cut).detail["N0"][CAL] == 199
    assert R.b_fold_start(cut, switch()).detail["N0"] == {CAL: 200, THETA: 200}
    extra = pd.concat([table, pd.DataFrame({"cell_id": "A1", "replicate": [120, 121], "statistic": CAL, "v_s": 9.0})])
    assert R.b_fold_start(extra, switch()).value == 10 and R.b_fold_start(extra).value == 20
    assert R.b_fold_start(table.rename(columns={"cell_id": "cell"})).value == 10
    with pytest.raises(ValueError):
        R.b_fold_start(pd.concat([table, table.iloc[:1]]))


def test_b_fold_start_operating_characteristic_and_protected_value():
    res = R.b_fold_start(vs(LOW, LOW), switch())
    figures = [round(res.oc[k], 3) for k in (R.OC_B_HALF, R.OC_PERCENTILE_COVERAGE, R.OC_B_TARGET)]
    assert figures == [0.796, 0.968, 0.032]
    assert res.oc[R.OC_B_HALF] == pytest.approx(sum(stats.binom.pmf(x, 200, 0.05) for x in range(13)))
    oc = REGISTER[8]["operating_characteristic"]
    assert "each statistic passes with 0.796 for iid datasets" in oc and "P(B_0 <= B) <= 0.032" in oc
    assert rows_of(res, R.C_OC, decision=R.OC_B_HALF)["operating_characteristic"].item() == res.oc[R.OC_B_HALF]
    cases = [(vs(LOW, LOW), drop(switch(), 9, "A2", "vs", THETA)), (None, switch()), (vs(LOW, LOW), []),
             (vs(LOW, LOW)[lambda t: t["cell_id"] != "A3"], None)]
    for table, counts in cases:
        res = R.b_fold_start(table, counts)
        assert res.value == 100 and res.outcome == "unevaluable" and res.detail["missing"] and not res.detail["met"]
        assert rows_of(res, R.C_ENTRY)["pass"].item() == "none"
    small = vs(LOW, LOW)[lambda t: t["replicate"] < 5]  # 15 datasets: no order statistic qualifies
    res = R.b_fold_start(small)
    assert res.value == 100 and res.evaluated and not res.detail["met"] and res.detail["k"][CAL] is None


# ----------------------------------------------------------------------------- the coverage flag
def test_coverage_flag_at_220_and_221_of_240():
    low, high = R.coverage_flag(220, 240), R.coverage_flag(221, 240)
    assert low.flagged and low.status == "flagged" and low.flag == L.FLAG_COVERAGE_BELOW
    assert not high.flagged and high.status == "not flagged" and high.flag == ""
    assert low.upper == pytest.approx(stats.beta.ppf(0.975, 221, 20), rel=1e-10) and low.upper < 0.95 <= high.upper
    assert low.lower == pytest.approx(stats.beta.ppf(0.025, 220, 21), rel=1e-10)
    assert R.coverage_flag(240, 240).upper == 1.0 and not R.coverage_flag(240, 240).flagged
    assert R.coverage_flag(0, 240).flagged


def test_coverage_pools_the_arm_a_rows_of_the_primary_statistic():
    counts = switch(cover=(115, 28, 48, 30))            # 221 of 240
    counts = change(counts, 7, "A4", "coverage", THETA, n_events=29)                # theta: 220
    counts = change(counts, 7, "A4", "coverage", CAL, n_failed=5)                   # non-finite: they do not cover
    res = R.coverage(counts, "theta_cal")
    assert res.value == "not flagged" and res.detail["flag"] == "" and res.app_key == "" and res.evaluated
    row = rows_of(res, R.C_COVERAGE).iloc[0]
    assert [row[k] for k in ("R", "n_decided", "n_events", "n_failed", "x", "n")] == [240, 240, 221, 5, 221, 240]
    assert (row["lower"], row["upper"]) == pytest.approx(I.clopper_pearson(221, 240)) and row["status"] == "not flagged"
    assert row["rate"] == pytest.approx(221 / 240) and row["rule"] == "motifs.label_oc_rule" and row["entry"] == 7
    assert row["note"] == "shared.coverage_rule: not resolved at R = 240"           # 'unclear' below 1,000
    res = R.coverage(counts, "theta")
    assert res.value == "flagged" and res.detail["flag"] == L.FLAG_COVERAGE_BELOW
    assert res.detail["coverage"].x == 220 and rows_of(res, R.C_COVERAGE)["status"].item() == "flagged"
    res = R.coverage(drop(counts, 7, "A2", "coverage", CAL))
    assert res.value == "not evaluated" and res.detail["flag"] == L.FLAG_COVERAGE_NOT_EVALUATED
    assert res.outcome == "unevaluable" and rows_of(res, R.C_COVERAGE)["status"].item() == "not evaluated"
    wide = counts + [count(7, c, "coverage_d1", CAL, ARM_R[c], ARM_R[c] - 2) for c in ARM_R]
    reported = rows_of(R.coverage(wide), R.C_COVERAGE_D1).iloc[0]
    assert (reported["x"], reported["n"], reported["note"]) == (232, 240, "read by no rule")


@pytest.mark.parametrize("scale, covering, wording", [
    (1, (100, 25, 40, 35), "under-covering"),           # 200 of 240: the upper limit is below 0.925
    (1, (115, 28, 48, 37), "not resolved at R = 240"),  # 228 of 240: 'unclear' reads so below 1,000 replicates
    (10, (1140, 285, 475, 380), "calibrated"),          # 2,280 of 2,400: inside [0.925, 0.975], a class-D row
    (10, (1115, 279, 465, 371), "unclear"),             # 2,230 of 2,400: 'unclear' is printed from 1,000 on
])
def test_coverage_note_words_the_label_of_x_cov_over_n_as_a_class_d_row(scale, covering, wording):
    counts = [count(7, c, "coverage", CAL, scale * ARM_R[c], x) for c, x in zip(ARM_R, covering)]
    res = R.coverage(counts)
    n, x = scale * 240, sum(covering)
    assert rows_of(res, R.C_COVERAGE)["note"].item() == f"shared.coverage_rule: {wording}"
    assert wording == summary.class_wording(summary.coverage_label(*I.clopper_pearson(x, n)), "D", n)
    # the limits are those of x_cov / n with the non-finite intervals in n
    failed = change(counts, 7, "A1", "coverage", CAL, n_failed=scale * 5)
    assert rows_of(R.coverage(failed), R.C_COVERAGE)["note"].item() == f"shared.coverage_rule: {wording}"


def test_coverage_flag_is_not_evaluated_when_rule_7_is_unevaluable():
    counts = drop(switch(cover=(115, 28, 48, 29)), 7, "A1", "excess", CAL)          # every coverage row: 220 of 240
    assert R.coverage(counts, "theta_cal").value == "flagged"           # a statistic given by name is read
    out = R.evaluate({R.SWITCH_INPUTS: counts, R.A4_LABELS: a4(), R.VS: vs(LOW, LOW)})
    flag = out["coverage_flag"]
    assert out[7].outcome == "unevaluable" and out[7].value == "theta_cal"
    assert flag.value == "not evaluated" and flag.outcome == "unevaluable" and not flag.evaluated
    assert flag.detail["flag"] == L.FLAG_COVERAGE_NOT_EVALUATED and flag.detail["missing"] == ("entry 7 unevaluable",)
    row = rows_of(flag, R.C_COVERAGE).iloc[0]
    assert (row["status"], row["value"], row["reason"], row["note"]) == ("not evaluated", "not evaluated",
                                                                         "entry 7 unevaluable", "entry 7 unevaluable")
    assert row[["n_events", "n_decided", "x", "n", "rate", "lower", "upper"]].isna().all() and len(flag.rows) == 1
    assert R.coverage(counts, out[7]).value == "not evaluated"
    assert out[8].outcome == "evaluated" and out[8].detail["statistic"] == "theta_cal"      # rule 8 is still read


# ----------------------------------------------------------------------------- the rules in order; files
def test_evaluate_applies_the_rules_in_order_and_writes_the_outcomes(tmp_path):
    tables = {R.SWITCH_INPUTS: pd.DataFrame(switch(excess=(12, 3), s2=(2, 6), cover=(115, 28, 48, 29))),
              R.A4_LABELS: a4(), R.VS: vs(spread(13, 1.3), LOW)}
    out = R.evaluate(tables)
    assert list(out) == [7, "coverage_flag", 8, 9]
    assert [out[k].value for k in out] == ["theta", "flagged", "ratio_only", 20]
    assert out[8].detail["statistic"] == "theta" and out["coverage_flag"].detail["statistic"] == "theta"
    assert tuple(tables[R.SWITCH_INPUTS].columns) == R.COUNT_COLUMNS
    assert tuple(tables[R.A4_LABELS].columns) == R.A4_COLUMNS and tuple(tables[R.VS].columns) == R.VS_COLUMNS
    written = R.write(out, tmp_path / "tables" / f"{R.OUTCOMES}.csv")
    back = pd.read_csv(tmp_path / "tables" / f"{R.OUTCOMES}.csv", keep_default_na=False)
    assert list(back.columns) == R.COLUMNS == list(written.columns) and len(back) == len(written)
    head = back[back["clause"] == "entry"]
    assert head["entry"].tolist() == [7, 8, 9] and head["value"].tolist() == ["theta", "ratio_only", "20"]
    assert head["app_key"].tolist() == [R.ENTRY[e][1] for e in (7, 8, 9)] and set(back["outcome"]) == {"evaluated"}
    assert back[back["clause"] == "candidate"]["status"].tolist() == ["fail", "pass"]
    flag = back[back["clause"] == "coverage_flag"]
    assert len(flag) == 1 and flag["status"].item() == "flagged" and flag["value"].item() == "flagged"
    assert (int(flag["n_events"].item()), int(flag["n_decided"].item())) == (220, 240)
    b = back[back["clause"] == "(b)"].iloc[0]           # theta_cal fails: clause (b) is not read, the cells are empty
    assert (b["estimate"], b["lower"], b["upper"], b["pass"]) == ("", "", "", "")
    assert b["note"] == "not read: theta_cal does not pass"
    oc = back[back["clause"] == R.C_OC].set_index("decision")["operating_characteristic"].astype(float)
    printed = (R.OC_PASS_NOMINAL, R.OC_PASS_ONE_HALF, R.OC_RATIO_ONLY_TWICE, R.OC_B_HALF)
    assert [round(oc[k], 3) for k in printed] == [0.919, 0.705, 0.206, 0.796]
    assert out[7].oc == {R.OC_PASS_NOMINAL: pytest.approx(stats.binom.cdf(5, 120, 0.025)),
                         R.OC_PASS_ONE_HALF: pytest.approx(stats.binom.cdf(5, 120, 0.0375))}
    # the same outcomes from the CSV files of the input tables
    for name, table in tables.items():
        table.to_csv(tmp_path / f"{name}.csv", index=False)
    read = R.read_tables(tmp_path)
    assert set(read) == set(tables)
    again = R.evaluate(read)
    assert [again[k].value for k in again] == [out[k].value for k in out]
    pd.testing.assert_frame_equal(again[7].rows, out[7].rows)


def test_evaluate_without_tables_gives_every_protected_value(tmp_path):
    out = R.evaluate(R.read_tables(tmp_path))
    assert [out[k].value for k in out] == ["theta_cal", "not evaluated", "label", 100]
    assert all(not out[k].evaluated for k in out) and out[7].detail["flag"] == L.FLAG_NOT_EVALUATED
    assert out["coverage_flag"].detail["flag"] == L.FLAG_COVERAGE_NOT_EVALUATED
    table = R.write(out, tmp_path / "out.csv")
    assert set(table["outcome"]) == {"unevaluable"} and (table["reason"] != "").all()
    # rule 7 unevaluable: rule 8 reads the protected statistic and rule 9 its own rows; the flag is not evaluated
    counts = drop(switch(s2=(2, 6)), 7, "A4", "explained", THETA)
    out = R.evaluate({R.SWITCH_INPUTS: counts, R.A4_LABELS: a4(), R.VS: vs(LOW, LOW)})
    assert (out[7].outcome, out[8].outcome, out[9].outcome) == ("unevaluable", "evaluated", "evaluated")
    assert (out[8].value, out[8].detail["statistic"], out[9].value) == ("label", "theta_cal", 10)
    assert out["coverage_flag"].value == "not evaluated"


def test_write_appends_a_note_to_every_row(tmp_path):
    out = R.evaluate({R.SWITCH_INPUTS: switch(), R.A4_LABELS: a4(cal=range(12)), R.VS: vs(LOW, LOW)})
    text = "partial inputs: truths of A4 not complete"
    plain = R.write(out, tmp_path / "plain.csv")
    noted = R.write(out, tmp_path / "noted.csv", note=text)
    assert (plain["note"] == "").any() and (plain["note"] != "").any()
    assert noted["note"].tolist() == [f"{old}; {text}" if old else text for old in plain["note"]]
    assert noted.drop(columns="note").equals(plain.drop(columns="note")) and list(noted.columns) == R.COLUMNS
    back = pd.read_csv(tmp_path / "noted.csv", keep_default_na=False)
    assert back["note"].tolist() == noted["note"].tolist() and back["note"].str.endswith(text).all()
    assert not any(text in old for k in out for old in out[k].rows["note"])         # the results are not changed
    for empty in (None, ""):
        assert R.write(out, tmp_path / "again.csv", note=empty).equals(plain)
