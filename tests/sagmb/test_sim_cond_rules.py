"""Tests of the three switching rules of the C1 simulation study (``sagmb.sim.cond.rules``).

Every table is written by hand; nothing is simulated.

* count rows in the layout of ``sagmb.sim.cond.tables.switch_rows``; a cell under its criterion against direct
  Clopper-Pearson limits, at the largest passing count, with a limit exactly at the bound, a decided fraction of
  exactly one half, no testable replicate, and a failed fit counted as a rejection;
* rule 1: the ladder in every outcome (5, 8, 12, 16), both check labels, the rungs above the value, absent rows;
* rule 2: true, false by a named cell, false by a veto; a veto cell that is listed as not read;
* rule 3: each clause and the veto; the bootstrap reproduced from its stream label; the profile-clustered
  Korn-Graubard limits against the formula; the replicates read in T2 and T3; an unevaluable outcome;
* the three rules in order, from the S0 rows alone, and the file written.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_cond_rules.py``
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sagmb import common
from sagmb.sim import intervals as I
from sagmb.sim import store
from sagmb.sim.cond import design as D
from sagmb.sim.cond import rules as R
from sagmb.sim.cond import tables as T

BOTH = {"meaningful": True, "point_null": True}
FAILED = "failed fit: a state with fewer than two rows"


# ----------------------------------------------------------------------------- hand-made tables
def count(entry, cell_id, role, R_, events, n=None, failed=0, candidate="", method="M2-O contrast t",
          decision="rejection") -> dict:
    n = R_ if n is None else n
    return {"entry": entry, "rule": R.ENTRY[entry][0], "cell_id": cell_id, "role": role, "method": method,
            "candidate": candidate, "decision": decision, "R": R_, "n_decided": n, "n_untestable": R_ - n,
            "n_failed": failed, "n_events": events, "replicates": f"0-{R_ - 1}"}


def rows12() -> list[dict]:
    """The count rows of entries 1 and 2 for every cell of the registry, each at 5% rejections of its replicates."""
    out = []
    for cell, row in D.rule_rows(D.J_MIN):
        J = cell.value("J")
        role = "rung" if J in D.J_MIN_RUNGS else "check"
        out.append(count(1, cell.cell_id, role, row.n, row.n // 20, candidate=D.J_MIN_RUNGS.get(J, J)))
    for role in ("named", "veto"):
        for cell, row in D.rule_rows(D.L_SCALE, role):
            out.append(count(2, cell.cell_id, role, row.n, row.n // 20, method="M2-L contrast t"))
    return out


def change(rows, entry, role, where, **counts) -> list[dict]:
    """A copy of ``rows`` with new counts in the first row of an entry and role whose cell id starts with
    ``where``."""
    out = [dict(r) for r in rows]
    hit = next(r for r in out if r["entry"] == entry and r["role"] == role and r["cell_id"].startswith(where))
    hit.update(counts)
    return out


def drop(rows, entry, role, where) -> list[dict]:
    hit = next(r for r in rows if r["entry"] == entry and r["role"] == role and r["cell_id"].startswith(where))
    return [r for r in rows if r is not hit]


def fwer(**events) -> list[dict]:
    """The count rows of entry 3: T0 and T1 for the meaningful family and T0 for the point-null family."""
    counts = {"T0_meaningful": 100, "T1_meaningful": 100, "T0_point_null": 100} | events
    return [count(3, key[:2], "named", 2000, x, candidate=key[3:], method="M2-O", decision="false call")
            for key, x in counts.items()]


def fdp_table(**values) -> pd.DataFrame:
    """``sim_cond_s4b_fdp``: 60 replicates per family and cell with a mean FDP of 0.05 unless ``values`` gives the
    FDP_r of a family and cell ('meaningful_T2'); the family 'stage1' is there and is not read."""
    base = np.tile([0.0, 0.1, 0.05], 20)
    rows = []
    for family in ("meaningful", "stage1", "point_null"):
        for cell in ("T1", "T2", "T3"):
            for r, f in enumerate(values.get(f"{family}_{cell}", base)):
                rows.append({"cell_id": cell, "replicate": r, "method": "M2-O", "family": family, "V_r": 1,
                             "D_r": 20, "FDP_r": f, "status": store.DECIDED})
    return pd.DataFrame(rows)


def pooled_table(x=None, m=6, htz=None, profiles=20, per=5) -> pd.DataFrame:
    """``sim_cond_s5_pooled``: replicate r on profile r mod ``profiles``; ``m`` testable contrasts per replicate,
    one non-coverage in each of the first ``profiles`` replicates (one per profile), and an HTZ region that
    excludes the truth in replicates 0, 21, 42, 63 and 84 (five profiles) unless given."""
    n = profiles * per
    r = np.arange(n)
    x = (r < profiles).astype(int) if x is None else np.asarray(x)
    htz = (r % 21 == 0).astype(int) if htz is None else np.asarray(htz)
    return pd.DataFrame({"cell_id": "arm=null", "replicate": r, "method": "M2-O",
                         "profile": [f"{p:03d}" for p in r % profiles], "m_r": m, "x_r": x, "rejections_0": 0,
                         "htz_testable": 1, "htz_noncoverage": htz, "status": store.DECIDED})


def kg_brute(x_c, m_c) -> tuple[float, float, float]:
    """(lower, upper, n_eff) of ``shared.mc_interval`` for cluster sums, written out."""
    x_c, m_c = np.asarray(x_c, dtype=float), np.asarray(m_c, dtype=float)
    N, p, C = m_c.sum(), x_c.sum() / m_c.sum(), (m_c >= 1).sum()
    v = C / (C - 1) * ((x_c - p * m_c) ** 2).sum() / N ** 2
    n_eff = min(N, p * (1 - p) / v) if v > 0 else N
    a = p * n_eff
    return stats.beta.ppf(0.025, a, n_eff - a + 1), stats.beta.ppf(0.975, a + 1, n_eff - a), n_eff


def one(result, **where) -> dict:
    rows = result.rows
    for k, v in where.items():
        rows = rows[rows[k] == v]
    assert len(rows) == 1, where
    return rows.iloc[0].to_dict()


# ----------------------------------------------------------------------------- count rows and one cell
def test_count_rows_have_the_layout_of_the_tables_module():
    mine = {(r["entry"], r["cell_id"], r["role"]): r for r in rows12()}
    assert len(mine) == 90 + 60 + 24 + 42
    for scenario, cell_id in (("s0", "J=4,nbar=50,tau=0,rho0=0,pair=low"), ("s1", "factor=iii,rho0=0.6"),
                              ("s0", "J=8,nbar=200,tau=0.05,rho0=0.3,pair=median"),
                              ("s0", "J=16,nbar=800,tau=0.1,rho0=0,pair=median")):
        for theirs in T.switch_rows(D.cell(scenario, cell_id), store.records([])):
            hand = mine[(theirs["entry"], cell_id, theirs["role"])]
            assert set(hand) == set(theirs)
            assert all(hand[k] == theirs[k] for k in ("rule", "method", "candidate", "decision", "replicates"))
    assert set(R.COUNT_COLUMNS) <= set(T.COLUMNS[T.SWITCH])


def test_a_cell_is_judged_on_events_plus_failures_over_decided():
    row = count(1, "c", "rung", 3000, 183, n=2900, failed=6)
    got = R.judge(row)
    lo, up = I.clopper_pearson(189, 2900)
    c = got.columns
    assert (c["x"], c["n"], c["lower"], c["upper"]) == (189, 2900, lo, up) and got.ok and up <= 0.075
    assert c["rate"] == 189 / 2900 and c["rate_without_failures"] == 183 / 2894 and c["pass"] == "pass"
    assert c["decided_fraction"] == pytest.approx(2900 / 3000) and c["n_untestable"] == 100
    # one failed fit more is a rejection more: the upper limit crosses the bound
    worse = R.judge(row | {"n_failed": 7})
    assert worse.columns["x"] == 190 and not worse.ok and worse.reasons == ("upper limit",)
    assert R.judge(row | {"n_failed": 7}, "lower").ok           # as a veto cell it does not veto
    with pytest.raises(ValueError, match="'upper' or 'lower'"):
        R.judge(row, "two-sided")


@pytest.mark.parametrize("n, largest", [(100, 2), (500, 25), (2000, 126), (3000, 196)])
def test_largest_passing_count_and_a_limit_exactly_at_the_bound(n, largest):
    """The reference arithmetic of ``shared.mc_interval``; '<=' at the bound itself."""
    assert R.judge(count(1, "c", "rung", n, largest)).ok and not R.judge(count(1, "c", "rung", n, largest + 1)).ok
    up = I.clopper_pearson(largest + 1, n)[1]
    row = count(1, "c", "rung", n, largest + 1)
    assert R.judge(row, limit=up).ok and not R.judge(row, limit=np.nextafter(up, 0)).ok
    # a veto needs a lower limit above the bound: equal to it is no veto
    lo = I.clopper_pearson(largest + 1, n)[0]
    assert R.judge(row, "lower", limit=lo).ok and not R.judge(row, "lower", limit=np.nextafter(lo, 0)).ok


def test_decided_fraction_and_cells_without_a_testable_replicate():
    half = R.judge(count(1, "c", "check", 3000, 75, n=1500))
    assert half.ok and half.columns["decided_fraction"] == 0.5                  # exactly one half is not below it
    below = R.judge(count(1, "c", "check", 3000, 70, n=1499))
    assert not below.ok and below.reasons == ("decided fraction",) and below.columns["upper"] <= 0.075
    assert R.judge(count(2, "c", "veto", 500, 5, n=100), "lower", fraction=False).ok
    none = R.judge(count(1, "c", "check", 3000, 0, n=0))
    assert not none.ok and none.reasons == ("no testable replicate",) and np.isnan(none.columns["upper"])
    assert R.judge(count(2, "c", "veto", 500, 0, n=0), "lower").ok              # no interval: no veto
    assert not R.judge(count(1, "c", "check", 0, 0)).ok                         # a cell that did not run


# ----------------------------------------------------------------------------- rule 1
@pytest.mark.parametrize("failing, value, above, failed_above", [
    ((), 5, "pass", ()), ((8,), 5, "fail", (8,)), ((12,), 5, "fail", (12,)), ((8, 12), 5, "fail", (8, 12)),
    ((4,), 8, "pass", ()), ((4, 12), 8, "fail", (12,)), ((4, 8), 12, "none", ()), ((4, 8, 12), 16, "none", ())])
def test_ladder_in_every_outcome(failing, value, above, failed_above):
    rows = rows12()
    for J in failing:                                   # one cell of the rung at 197 of 3,000
        rows = change(rows, 1, "rung", f"J={J},nbar=200,tau=0.05", n_events=197)
    got = R.j_min(rows)
    assert (got.value, got.outcome, got.app_key) == (value, "evaluated", "app.cond_j_min") and got.evaluated
    assert got.detail["rungs"] == {J: J not in failing for J in (4, 8, 12)}
    assert (got.detail["rung_above"], got.detail["failed_rungs_above"]) == (above, failed_above)
    assert got.detail["labels"] == () and got.detail["checks"] == {5: True, 16: True}
    assert set(got.rows["value"]) == {str(value)} and len(got.rows) == 8 + 150
    assert one(got, clause="rungs above the value")["pass"] == ("" if above == "none" else above)
    assert [one(got, clause=f"rung J = {J}", role="")["pass"] for J in (4, 8, 12)] == \
        ["fail" if J in failing else "pass" for J in (4, 8, 12)]
    assert set(got.rows.loc[got.rows["cell_id"] != "", "role"]) == {"named", "check"}


def test_rule_1_boundary_failures_and_decided_fraction():
    rows = rows12()
    cell = "J=4,nbar=50,tau=0.1,rho0=0.3,pair=low"
    assert R.j_min(change(rows, 1, "rung", cell, n_events=196)).value == 5
    assert R.j_min(change(rows, 1, "rung", cell, n_events=197)).value == 8
    got = R.j_min(change(rows, 1, "rung", cell, n_events=190, n_failed=7))     # failed fits count as rejections
    row = one(got, cell_id=cell)
    assert got.value == 8 and (row["x"], row["pass"], row["note"], row["candidate"]) == (197, "fail", "upper limit", 5)
    assert one(got, clause="rung J = 4", role="")["note"] == "29 of 30 cells pass"
    up = I.clopper_pearson(197, 3000)[1]
    assert R.j_min(change(rows, 1, "rung", cell, n_events=197), limit=up).value == 5
    assert R.j_min(change(rows, 1, "rung", cell, n_events=197), limit=np.nextafter(up, 0)).value == 8
    # a rung cell with fewer than half of its replicates testable fails its rung, whatever its limit
    assert R.j_min(change(rows, 1, "rung", "J=8,", n_decided=1400, n_untestable=1600, n_events=10)).detail["rungs"] == \
        {4: True, 8: False, 12: True}


def test_check_labels():
    rows = rows12()
    five = change(rows, 1, "check", "J=5,", n_decided=1499, n_untestable=1501, n_events=60)
    got = R.j_min(five)
    assert got.value == 5 and got.detail["checks"] == {5: False, 16: True}
    assert got.detail["labels"] == ("size not verified at J = 5",) and one(got, clause="labels")["note"] == \
        "size not verified at J = 5"
    assert one(got, clause="check J = 5", cell_id="")["pass"] == "fail"
    # the J = 5 check sets a label only at J_min = 5, the J = 16 check only at J_min = 16
    got = R.j_min(change(five, 1, "rung", "J=4,", n_events=300))
    assert got.value == 8 and got.detail["labels"] == () and got.detail["checks"][5] is False
    sixteen = change(rows, 1, "check", "J=16,", n_events=197)
    assert R.j_min(sixteen).detail["labels"] == () and R.j_min(sixteen).value == 5
    for J in (4, 8, 12):
        sixteen = change(sixteen, 1, "rung", f"J={J},", n_events=197)
    got = R.j_min(sixteen)
    assert got.value == 16 and got.detail["labels"] == ("size not verified at J = 16",)
    assert one(got, clause="no rung passes")["pass"] == ""


def test_rule_1_reads_the_s0_rows_alone_and_absent_rows(tmp_path):
    rows = rows12()
    s0 = [r for r in rows if r["entry"] == 1]
    assert R.j_min(s0).value == 5 and R.j_min(pd.DataFrame(s0)).value == 5
    path = tmp_path / "switch.csv"
    T.frame(T.SWITCH, change(rows, 1, "rung", "J=4,", n_events=197)).to_csv(path, index=False)
    assert R.j_min(pd.read_csv(path)).value == 8                # candidates read back as 5.0, 8.0, ..., NaN
    # an absent rung cell: the protected value; an absent check cell fails its check
    got = R.j_min(drop(rows, 1, "rung", "J=12,nbar=800"))
    assert (got.value, got.outcome, got.detail["rung_above"]) == (16, "unevaluable", "none") and not got.evaluated
    assert got.detail["missing"] == ("J=12,nbar=800,tau=0,rho0=0,pair=median",)
    assert one(got, cell_id=got.detail["missing"][0])["note"] == "no row in the tables"
    got = R.j_min(drop(rows, 1, "check", "J=16,"))
    assert (got.value, got.outcome, got.detail["checks"][16], got.detail["labels"]) == (5, "evaluated", False, ())
    got = R.j_min(None)
    assert (got.value, got.outcome, got.detail["labels"]) == (16, "unevaluable", ("size not verified at J = 16",))
    with pytest.raises(ValueError, match="two count rows"):
        R.j_min(rows + rows[:1])


# ----------------------------------------------------------------------------- rule 2
def test_rule_2_true_false_by_a_named_cell_and_by_a_veto():
    rows = rows12()
    got = R.l_scale(rows)
    assert (got.value, got.outcome, got.app_key) == (True, "evaluated", "app.cond_l_inferential")
    assert got.detail["failed"] == () and got.detail["not_read"] == () and len(got.rows) == 2 + 24 + 42
    assert one(got, clause="(a) named cells", cell_id="")["note"] == "24 of 24 cells pass"
    assert one(got, clause="(b) veto cells", cell_id="")["note"] == "0 of 42 cells read veto; 0 not read " \
                                                                    "(expected count < 50)"
    # (a): a named cell above the bound; a named cell with fewer than half of its replicates L-testable
    got = R.l_scale(change(rows, 2, "named", "factor=i,rho0=0", n_events=197))
    assert got.value is False and got.detail["failed"] == ("upper limit",) and got.detail["named"] is False
    assert R.l_scale(change(rows, 2, "named", "J=16,nbar=800", n_events=190, n_failed=7)).value is False
    assert R.l_scale(change(rows, 2, "named", "factor=ii", n_decided=1500, n_untestable=1500, n_events=75)).value
    got = R.l_scale(change(rows, 2, "named", "factor=ii", n_decided=1499, n_untestable=1501, n_events=70))
    assert got.value is False and got.detail["failed"] == ("decided fraction",)
    got = R.l_scale(change(rows, 2, "named", "factor=ii", n_decided=0, n_untestable=3000, n_events=0))
    assert got.value is False and got.detail["failed"] == ("decided fraction",)
    # (b): a veto cell is read over its L-testable replicates, with no decided-fraction clause
    veto = "J=8,nbar=200,tau=0,rho0=0,pair=low"
    assert I.min_vetoing_count(179, 0.075) == 22
    quiet = change(rows, 2, "veto", veto, n_decided=179, n_untestable=321, n_events=21)
    assert R.l_scale(quiet).value is True and one(R.l_scale(quiet), cell_id=veto)["decided_fraction"] < 0.5
    loud = change(quiet, 2, "veto", veto, n_events=22)
    got = R.l_scale(loud)
    assert got.value is False and got.detail["failed"] == ("veto",) and got.detail["vetoing"] == (veto,)
    row = one(got, cell_id=veto)
    assert (row["pass"], row["note"], row["lower"]) == ("fail", "veto", I.clopper_pearson(22, 179)[0])
    assert R.l_scale(change(quiet, 2, "veto", veto, n_events=15, n_failed=7)).value is False
    assert R.l_scale(change(rows, 2, "veto", veto, n_decided=0, n_untestable=500, n_events=0)).value is True
    lo = I.clopper_pearson(22, 179)[0]
    assert R.l_scale(loud, limit=lo).value is True and R.l_scale(loud, limit=np.nextafter(lo, 0)).value is False
    both = R.l_scale(change(loud, 2, "named", "factor=i,rho0=0", n_events=197))
    assert both.detail["failed"] == ("upper limit", "veto")


def test_a_veto_cell_below_the_expected_count_is_not_read():
    veto = "J=8,nbar=200,tau=0,rho0=0,pair=low"
    loud = change(rows12(), 2, "veto", veto, n_decided=179, n_untestable=321, n_events=60)
    assert R.l_scale(loud).value is False
    got = R.l_scale(loud, expected_counts={veto: 49.999})
    assert got.value is True and got.detail["not_read"] == (veto,) and got.detail["vetoing"] == ()
    row = one(got, cell_id=veto)                                # listed, with its counts and limits
    assert (row["pass"], row["note"], row["x"]) == ("", "not read (expected count < 50)", 60)
    assert row["lower"] == I.clopper_pearson(60, 179)[0] and row["expected_count"] == 49.999
    assert one(got, clause="(b) veto cells", cell_id="")["note"].startswith("0 of 41 cells read veto; 1 not read")
    assert R.l_scale(loud, expected_counts={veto: 50.0}).value is False         # 50 is read
    # an absent row: of a named or a read veto cell, unevaluable; of a cell that is not read, nothing
    rows = rows12()
    for role, where in (("named", "factor=baseline"), ("veto", veto)):
        got = R.l_scale(drop(rows, 2, role, where))
        assert (got.value, got.outcome, len(got.detail["missing"])) == (False, "unevaluable", 1)
    got = R.l_scale(drop(rows, 2, "veto", veto), expected_counts={veto: 10})
    assert (got.value, got.outcome) == (True, "evaluated")


def test_design_expected_counts_of_the_veto_cells():
    counts = R.veto_expected_counts()
    assert set(counts) == {c.cell_id for c, _ in D.rule_rows(D.L_SCALE, "veto")} and len(counts) == 42
    by_j = {J: {round(v) for k, v in counts.items() if k.startswith(f"J={J},")} for J in (8, 12, 16)}
    assert by_j == {8: {179}, 12: {430}, 16: {489}} and min(counts.values()) >= R.VETO_MIN_COUNT


# ----------------------------------------------------------------------------- rule 3
def test_rule_3_licenses_both_statements():
    got = R.fdr_claim(fwer(), fdp_table(), pooled_table(), ())
    assert (got.value, got.outcome, got.app_key) == (BOTH, "restated by sim_cap_01", "app.cond_fdr_claim")
    assert got.detail["failed"] == {"meaningful": (), "point_null": ()} and got.detail["missing"] == ()
    assert got.detail["clauses"]["point_null"] == {"i": True, "ii": True, "iii": True, "veto": True}
    assert list(got.rows["clause"]) == ["meaningful", "point_null"] + ["(i) meaningful"] * 4 + \
        ["(i) point_null"] * 4 + ["(ii)", "(iii)", "veto"]
    assert set(got.rows["value"]) == {"meaningful=true;point_null=true"}
    t0 = one(got, cell_id="T0", candidate="meaningful")
    assert (t0["x"], t0["n"], t0["upper"], t0["interval"]) == (100, 2000, I.clopper_pearson(100, 2000)[1],
                                                               "Clopper-Pearson")


@pytest.mark.parametrize("change_, value, failed", [
    ({"fwer": {"T0_meaningful": 127}}, {"meaningful": False, "point_null": True}, {"meaningful": ("i",)}),
    ({"fwer": {"T1_meaningful": 120, "n_failed": 7}}, {"meaningful": False, "point_null": True},
     {"meaningful": ("i",)}),
    ({"fwer": {"T0_point_null": 127}}, {"meaningful": True, "point_null": False}, {"point_null": ("i",)}),
    ({"fdp": {"meaningful_T3": [0.0, 0.3] * 30}}, {"meaningful": False, "point_null": True}, {"meaningful": ("i",)}),
    ({"fdp": {"point_null_T1": [0.0, 0.3] * 30}}, {"meaningful": True, "point_null": False}, {"point_null": ("i",)}),
    ({"pooled": {"x": np.r_[np.full(20, 6), np.zeros(80, dtype=int)]}}, {"meaningful": False, "point_null": False},
     {"meaningful": ("ii",), "point_null": ("ii",)}),
    ({"labels": ("size not verified at J = 5",)}, {"meaningful": False, "point_null": False},
     {"meaningful": ("iii",), "point_null": ("iii",)}),
    ({"pooled": {"htz": np.arange(100) % 2}}, {"meaningful": True, "point_null": False}, {"point_null": ("veto",)})])
def test_rule_3_each_clause_and_the_veto(change_, value, failed):
    counts = dict(change_.get("fwer", {}))
    extra = counts.pop("n_failed", 0)
    rows = fwer(**counts)
    if extra:                                           # failed analyses count as replicates with a false call
        rows[1]["n_failed"] = extra
    got = R.fdr_claim(rows, fdp_table(**change_.get("fdp", {})), pooled_table(**change_.get("pooled", {})),
                      change_.get("labels", ()))
    assert got.value == value and got.outcome == "restated by sim_cap_01"
    assert got.detail["failed"] == {"meaningful": (), "point_null": ()} | failed
    assert one(got, clause="meaningful")["pass"] == ("pass" if value["meaningful"] else "fail")
    assert one(got, clause="(iii)")["pass"] == ("fail" if "labels" in change_ else "pass")


def test_bootstrap_limit_is_reproduced_from_its_stream_label():
    values = np.r_[np.zeros(40), np.full(15, 0.2), np.full(5, 0.5)]            # mean 0.0917
    table = fdp_table(meaningful_T2=values, point_null_T2=values)
    got = R.mean_fdp(table, "meaningful", "T2")
    g = common.rng("switch.cond_fdr_claim.T2.mcboot")
    means = [values[g.integers(0, 60, size=60)].mean() for _ in range(2000)]
    lower, upper = np.quantile(means, [0.025, 0.975])
    c = got.columns
    assert (c["lower"], c["upper"], c["estimate"], c["n"]) == (lower, upper, values.mean(), 60)
    assert c["note"] == "upper limit; stream switch.cond_fdr_claim.T2.mcboot" and not got.ok
    assert R.mean_fdp(table, "meaningful", "T2", limit=upper).ok                # '<=' at the bound itself
    assert not R.mean_fdp(table, "meaningful", "T2", limit=np.nextafter(upper, 0)).ok
    other = R.mean_fdp(table, "point_null", "T2").columns       # the same values on the family's own stream
    g = common.rng("switch.cond_fdr_claim.point_null_T2.mcboot")
    assert other["upper"] == np.quantile([values[g.integers(0, 60, size=60)].mean() for _ in range(2000)], 0.975)
    assert other["upper"] != upper and R.mean_fdp(table, "meaningful", "T2").columns["upper"] == upper
    assert [R.stream(f, c) for f, c in (("meaningful", "T3"), ("point_null", "T1"))] == \
        ["switch.cond_fdr_claim.T3.mcboot", "switch.cond_fdr_claim.point_null_T1.mcboot"]


def test_replicates_read_and_failed_analyses_in_the_fdp_table():
    low = np.full(300, 0.04)
    table = fdp_table(meaningful_T2=np.r_[low[:255], np.ones(45)], meaningful_T3=np.r_[low[:128], np.ones(172)])
    for cell, n in (("T2", 255), ("T3", 128)):                  # the R of the decision row: r < 255 and r < 128
        c = R.mean_fdp(table, "meaningful", cell).columns
        assert (c["R"], c["n"], c["estimate"], c["upper"], c["pass"]) == (n, n, pytest.approx(0.04),
                                                                          pytest.approx(0.04), "pass")
    assert R.READ_R == {"T1": 2000, "T2": 255, "T3": 128, "arm=null": 2000}
    # a replicate whose analysis failed counts as FDP_r = 1, whatever the table holds for it
    table = fdp_table(point_null_T3=np.full(60, 0.04))
    hit = (table["family"] == "point_null") & (table["cell_id"] == "T3") & (table["replicate"] < 3)
    table.loc[hit, "status"] = FAILED
    c = R.mean_fdp(table, "point_null", "T3").columns
    assert c["n_failed"] == 3 and c["estimate"] == pytest.approx((57 * 0.04 + 3) / 60) and c["pass"] == "fail"
    assert R.mean_fdp(table[table["cell_id"] != "T3"], "point_null", "T3") is None
    assert R.mean_fdp(None, "point_null", "T3") is None
    with pytest.raises(ValueError, match="more than one row per replicate"):
        R.mean_fdp(pd.concat([table, table]), "point_null", "T3")


def test_pooled_noncoverage_has_the_profile_as_its_cluster():
    x = np.r_[np.full(8, 2), np.zeros(92, dtype=int)]           # 16 of 600, in 8 of the 20 profiles
    table = pooled_table(x=x)
    got = R.pooled_noncoverage(table)
    x_c, m_c = np.r_[np.full(8, 2), np.zeros(12)], np.full(20, 30)
    lower, upper, n_eff = kg_brute(x_c, m_c)
    c = got.columns
    assert (c["n_tests"], c["n_events"], c["clusters"], c["R"], c["n_decided"]) == (600, 16, 20, 100, 100)
    assert (c["lower"], c["upper"], c["n_eff"]) == pytest.approx((lower, upper, n_eff))
    assert c["design_effect"] == pytest.approx(600 / n_eff) and c["rate"] == 16 / 600 and got.ok
    by_replicate = I.korn_graubard(x, np.full(100, 6))          # the replicate as the cluster: another interval
    assert by_replicate.n_eff != pytest.approx(n_eff)
    assert R.pooled_noncoverage(table, limit=c["upper"]).ok
    assert not R.pooled_noncoverage(table, limit=np.nextafter(c["upper"], 0)).ok
    # fewer than half of the replicates with a testable contrast: the cell fails, whatever its limit
    m = np.r_[np.full(49, 12), np.zeros(51, dtype=int)]
    got = R.pooled_noncoverage(pooled_table(x=np.r_[np.ones(20, dtype=int), np.zeros(80, dtype=int)], m=m))
    assert not got.ok and got.reasons == ("decided fraction",) and got.columns["upper"] <= 0.075
    assert got.columns["n_untestable"] == 51
    # a failed analysis is a non-coverage of each of its testable contrasts
    table = pooled_table()
    table.loc[table["replicate"] >= 97, "status"] = FAILED
    c = R.pooled_noncoverage(table).columns
    assert (c["n_events"], c["n_failed"], c["rate"]) == (20, 18, 38 / 600)
    one_profile = pooled_table(x=np.r_[1, np.zeros(99, dtype=int)], m=np.r_[6, np.zeros(99, dtype=int)])
    got = R.pooled_noncoverage(one_profile)
    assert not got.ok and got.reasons[0].startswith("no interval") and np.isnan(got.columns["upper"])


def test_region_veto_over_the_testable_replicates():
    got = R.region_veto(pooled_table())
    c = got.columns
    assert got.ok and (c["n_decided"], c["n_tests"], c["n_events"], c["clusters"]) == (100, 100, 5, 20)
    assert c["lower"] == pytest.approx(kg_brute(np.r_[np.ones(5), np.zeros(15)], np.full(20, 5))[0])
    htz = (np.arange(100) % 20 < 8).astype(int)                 # every replicate of 8 profiles: 40 of 100
    table = pooled_table(htz=htz)
    got = R.region_veto(table)
    lower, _, n_eff = kg_brute(np.r_[np.full(8, 5), np.zeros(12)], np.full(20, 5))
    c = got.columns
    assert not got.ok and got.reasons == ("veto",) and (c["pass"], c["note"]) == ("fail", "veto")
    assert (c["lower"], c["n_eff"], c["design_effect"]) == pytest.approx((lower, n_eff, 100 / n_eff))
    assert R.region_veto(table, limit=c["lower"]).ok            # a lower limit equal to the bound is no veto
    assert not R.region_veto(table, limit=np.nextafter(c["lower"], 0)).ok
    # read over the testable replicates only, at any count; without an interval there is no veto
    table["htz_testable"] = (table["replicate"] % 20 < 8).astype(int)           # 40 testable, all outside
    c = R.region_veto(table).columns
    assert (c["n_decided"], c["n_untestable"], c["clusters"], c["rate"], c["pass"]) == (40, 60, 8, 1.0, "fail")
    table["htz_testable"] = (table["replicate"] % 20 == 0).astype(int)          # one profile with a test
    got = R.region_veto(table)
    assert got.ok and got.columns["note"].startswith("no veto: fewer than 2") and got.columns["clusters"] == 1
    table["htz_testable"] = 0
    assert R.region_veto(table).ok and R.region_veto(table).columns["n_decided"] == 0
    # a testable replicate whose analysis failed is a non-coverage of the region, whatever its indicator
    table = pooled_table(htz=np.zeros(100, dtype=int))
    table.loc[table["replicate"] < 50, "status"] = FAILED
    table.loc[table["replicate"] < 10, "htz_testable"] = 0
    c = R.region_veto(table).columns
    assert (c["n_decided"], c["n_failed"], c["n_events"], c["rate"], c["pass"]) == (90, 40, 0, 40 / 90, "fail")
    assert R.region_veto(None) is None and R.region_veto(table[table["replicate"] > 5000]) is None


def test_rule_3_unevaluable_when_a_row_it_reads_is_absent():
    got = R.fdr_claim(fwer(), None, pooled_table(), ())
    assert got.value == {"meaningful": False, "point_null": False} and got.outcome == "unevaluable"
    assert got.detail["missing"] == ("T2 meaningful mean FDP", "T3 meaningful mean FDP", "T1 point_null mean FDP",
                                     "T2 point_null mean FDP", "T3 point_null mean FDP")
    assert set(got.rows["outcome"]) == {"unevaluable"} and one(got, clause="meaningful")["pass"] == "fail"
    assert one(got, clause="(ii)")["pass"] == "pass"            # the rows that exist keep their limits
    got = R.fdr_claim(fwer()[1:], fdp_table(), pooled_table(), ())
    assert got.outcome == "unevaluable" and got.detail["missing"] == ("T0 meaningful false call",)
    got = R.fdr_claim(fwer(), fdp_table(), None, ())
    assert got.detail["missing"] == ("arm=null non-coverage", "arm=null point_null region non-coverage")
    assert got.value is not R.PROTECTED[3] and R.PROTECTED[3] == {"meaningful": False, "point_null": False}


# ----------------------------------------------------------------------------- the three rules in order; files
def test_evaluate_applies_the_rules_in_order():
    tables = {R.SWITCH_INPUTS: pd.DataFrame(rows12() + fwer()), R.S4B_FDP: fdp_table(), R.S5_POOLED: pooled_table()}
    got = R.evaluate(tables)
    assert list(got) == [1, 2, 3] and [got[k].value for k in got] == [5, True, BOTH]
    assert [got[k].outcome for k in got] == ["evaluated", "evaluated", "restated by sim_cap_01"]
    # a label of rule 1 removes both FDR statements of rule 3; rule 2 does not read it
    rows = change(rows12(), 1, "check", "J=5,", n_events=197) + fwer()
    got = R.evaluate(tables | {R.SWITCH_INPUTS: pd.DataFrame(rows)})
    assert got[1].value == 5 and got[1].detail["labels"] == ("size not verified at J = 5",) and got[2].value is True
    assert got[3].value == {"meaningful": False, "point_null": False}
    assert got[3].detail["failed"] == {"meaningful": ("iii",), "point_null": ("iii",)}
    assert one(got[3], clause="(iii)")["note"] == "size not verified at J = 5"
    # the S0 rows alone: rule 1 is evaluated, the others have no row to read
    s0 = [r for r in rows12() if r["entry"] == 1]
    got = R.evaluate({R.SWITCH_INPUTS: pd.DataFrame(s0)})
    assert [(got[k].value, got[k].outcome) for k in got] == [
        (5, "evaluated"), (False, "unevaluable"), ({"meaningful": False, "point_null": False}, "unevaluable")]
    # the limit and the expected counts reach the rules
    veto = "J=12,nbar=800,tau=0.1,rho0=0.3,pair=median"
    loud = change(rows12(), 2, "veto", veto, n_events=200) + fwer()
    assert R.evaluate(tables | {R.SWITCH_INPUTS: loud})[2].value is False
    assert R.evaluate(tables | {R.SWITCH_INPUTS: loud}, expected_counts={veto: 0.0})[2].value is True
    assert R.evaluate(tables, limit=0.055)[1].value == 16


def test_tables_are_read_and_the_rows_written(tmp_path):
    tables = {R.SWITCH_INPUTS: T.frame(T.SWITCH, rows12()), R.S4B_FDP: fdp_table(), R.S5_POOLED: pooled_table()}
    tables[R.SWITCH_INPUTS] = pd.concat([tables[R.SWITCH_INPUTS], pd.DataFrame(fwer())], ignore_index=True)
    for name, table in tables.items():
        table.to_csv(tmp_path / f"{name}.csv", index=False)
    read = R.read_tables(tmp_path)
    assert sorted(read) == sorted(tables) and read[R.S5_POOLED]["profile"].iloc[0] == "000"
    got = R.evaluate(read)
    assert [got[k].value for k in got] == [5, True, BOTH]
    direct = R.evaluate(tables)
    assert all(got[k].rows.equals(direct[k].rows) for k in got)
    written = R.write(got, tmp_path / "out" / "switch_outcomes.csv")
    back = pd.read_csv(tmp_path / "out" / "switch_outcomes.csv", keep_default_na=False)
    assert list(back.columns) == R.COLUMNS and len(back) == len(written) == 158 + 68 + 13
    assert back["entry"].tolist() == sorted(back["entry"]) and set(back["rule"]) == set(D.RULES)
    assert back.groupby("entry")["value"].unique().map(list).to_dict() == {
        1: ["5"], 2: ["true"], 3: ["meaningful=true;point_null=true"]}
    assert set(back["pass"]) == {"pass", ""} and set(back["role"]) == {"", "named", "check", "veto"}
    assert R.read_tables(tmp_path / "out") == {}
    assert [R.value_text(v) for v in (16, False, np.True_, {"meaningful": True, "point_null": False})] == \
        ["16", "false", "true", "meaningful=true;point_null=false"]
