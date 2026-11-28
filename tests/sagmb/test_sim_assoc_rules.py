"""Tests of the four switching rules of the C4 simulation (``sagmb.sim.assoc.rules``).

Hand-made companion tables in which every count is known:

* the assessable flag of each entry at its thresholds, and the integer-count table;
* entry 10: a pooled criterion at its boundary count (``intervals.max_passing_count``), the ascending search
  (the smallest passing candidate while a larger one fails), the veto at its boundary count, an empty pool, a
  Korn-Graubard pool against ``intervals.korn_graubard`` on the clusters written out in the test, failures and
  rows without a decision counted as events;
* entries 11 and 13: thresholds, bands, the values at each floor;
* entry 12: the design-expected counts and the units against ``sagmb.sim.c4_model``, the limit against a direct
  resampling on the same stream, the rounding up, the projected and the realised power;
* the chain of the four rules, 'none' and false passing down, unevaluable entries, the outcome file;
* the pass decisions of entry 10 against the criteria of the design model (``c4_model.sim_floor``, written out
  here on the same counts, with the two pairs of an arm-H replicate identical);
* the operating characteristics: the draws of entry 10 rebuilt as tables, entry 13 against an exact sum.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_assoc_rules.py``
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sagmb import common
from sagmb.assoc import gate
from sagmb.sim import c4_model as M
from sagmb.sim import intervals as I
from sagmb.sim.assoc import design as D
from sagmb.sim.assoc import inputs
from sagmb.sim.assoc import rules as R

NC, EQ = D.NONCOVERAGE, D.EQ_CLAIM
SIZES = {5: (6000, 900_000, 80_000), 8: (5900, 880_000, 79_000), 12: (5200, 700_000, 60_000),
         16: (3000, 250_000, 30_000)}                   # made-up (|E4(J)|, P_T, P_G)
N = 60                                                  # replicates per unit of the clean tables


def rows(cell_id: str, pair: str = "", method: str = "P", n: int = 1, start: int = 0, rel=(0.9, 0.9), n_any=0,
         status: str = "ok", covered=1, eq=0, a3=0, z=0.0, se_boot=1.0, se_0=1.0) -> list[dict]:
    """n rows of one unit of the companion table, replicates start .. start + n - 1."""
    return [dict(cell_id=cell_id, pair=pair, method=method, replicate=start + i, status=status, truth=0.0, rhohat=0.0,
                 z_hat=z, clipped=0, rel_x=rel[0], rel_y=rel[1], rel_x_unres=math.nan, rel_y_unres=math.nan, B=500,
                 n_relstar_x=0, n_relstar_y=0, n_relstar_any=n_any, covered=covered, eq_claim=eq, eq_claim_a3=a3,
                 se_boot=se_boot, se_0=se_0, deff=1.0, p_half=math.nan) for i in range(n)]


def book(units, n: int = N, **kw) -> dict:
    """unit id -> its rows: n clean replicates (assessable at every candidate, covered, no claim)."""
    return {u.unit_id: rows(u.cell.cell_id, u.pair, u.method, n=n, **kw) for u in units}


def frame(b: dict) -> pd.DataFrame:
    return pd.DataFrame([r for rs in b.values() for r in rs])


def mark(b: dict, unit, count: int, start: int = 0, **values) -> None:
    for row in b[unit.unit_id][start:start + count]:
        row.update(values)


def spread(b: dict, units, total: int, **values) -> None:
    """``total`` rows marked over the units, one more per unit in turn."""
    per = [total // len(units) + (i < total % len(units)) for i in range(len(units))]
    for u, k in zip(units, per):
        mark(b, u, k, **values)


def unit(cell_id: str, pair: str = "") -> D.Unit:
    return next(u for u in D.floor_units() if u.unit_id == D.unit_id(cell_id, pair))


def row_of(res: R.Result, clause: str, candidate: str, cell_id: str, decision: str = "non-coverage") -> pd.Series:
    t = res.rows
    hit = t[(t["clause"] == clause) & (t["candidate"] == candidate) & (t["cell_id"] == cell_id)
            & (t["decision"] == decision)]
    assert len(hit) == 1
    return hit.iloc[0]


FLOOR_UNITS = D.floor_units()
ARM_A = [u for u in FLOOR_UNITS if u.arm == "A"]


# ----------------------------------------------------------------------------- assessability and counts
def test_assessable_flags_of_each_entry():
    spec = [("P", "ok", 0.25, 0.25, 25), ("P", "ok", 0.25, 0.2499, 0), ("P", "ok", 0.9, 0.9, 26),
            ("P", "ok", math.nan, 0.9, 0), ("P", "ok", 0.9, 0.9, None), ("P", "failed: LinAlgError", 0.9, 0.9, None),
            ("P", "failed split", math.nan, math.nan, None), ("P-latent", "ok", 0.25, 0.5, 0),
            ("P-latent", "ok", 0.24, 0.9, 0), ("P-latent", "ok", 0.9, 0.49, 0), ("P-partial-half", "ok", 0.25, 0.25, 0),
            ("P-partial-half", "ok", 0.2, 0.9, 0)]
    t = pd.DataFrame(spec, columns=["method", "status", "rel_x", "rel_y", "n_relstar_any"])
    t["n_relstar_any"] = t["n_relstar_any"].astype("Int64")        # counts with <NA>, as the typed records hold them

    def flags(entry, floor):
        return [int(v) for v in R.assessable(t, entry, floor)]

    # entry 10: both rel^ >= r, at most 25 excluded; a missing rel^ or an 'ok' row without the count is out, a
    # failed row without the count is read
    assert flags(10, 0.25) == [1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0]
    assert flags(10, 0.15) == [1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1]
    assert flags(10, 0.50) == [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    # entry 11: rel^_X >= max(floor, 0.25), rel^_M >= max(floor, 0.50); entry 13: both >= max(floor, 0.25)
    assert flags(11, 0.10) == flags(11, 0.25) == [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0]
    assert flags(11, 0.50) == [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    assert flags(13, 0.10) == flags(13, 0.25) == [1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0]
    assert flags(13, 0.50) == [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    # entry 12: a P-latent row by the thresholds of entry 11, the other rows by those of entry 10
    assert flags(12, 0.10) == [1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1]
    assert flags(10, "none") == flags(13, None) == [0] * 12
    assert R.thresholds(10, 0.15) == (0.15, 0.15) and R.thresholds(11, 0.15) == (0.25, 0.5)
    assert R.thresholds(11, 0.8) == (0.8, 0.8) and R.thresholds(13, 0.1) == (0.25, 0.25)
    assert R.thresholds(12, 0.1, "P-latent") == (0.25, 0.5) and R.thresholds(12, 0.1, "P") == (0.1, 0.1)
    assert R.thresholds(13, "none") is None and R.floor_of(0.1 + 1e-12) == 0.1 and R.floor_of("none") is None
    with pytest.raises(ValueError):
        R.floor_of(0.2)
    assert (R.MAX_EXCLUDED, R.BOUND, R.X_MIN_M, R.M_MIN, R.X_MIN_B) == (M.MAX_EXCLUDED, M.BOUND, M.X_MIN_M, M.M_MIN,
                                                                        M.X_MIN_B)


def test_switch_inputs_counts():
    a = "arm=A,rho=0.2,rel_x=0.1,rel_y=0.1,omega=0"
    e = "arm=E,rho=0.2,rel_x=0.25,rel_y=0.8,pi=0.05"
    b = "arm=B,rho=0,rel_x=0.5,rel_y=0.5"
    lines = (rows(a, n=3, rel=(0.3, 0.3)) + rows(a, start=3, rel=(0.3, 0.3), covered=0, eq=1)
             + rows(a, start=4, rel=(0.3, 0.3), status="no finite rhohat", covered=None, eq=None)
             + rows(a, start=5, rel=(0.12, 0.3), covered=0) + rows(a, start=6, rel=(0.05, 0.3), covered=0)
             + rows(a, start=7, rel=(0.3, 0.3), n_any=26, covered=0)
             + rows(e, method="P-latent", rel=(0.3, 0.6)) + rows(e, method="P-latent", start=1, rel=(0.24, 0.9))
             + rows(e, method="P-latent", start=2, rel=(0.3, 0.45))
             + rows(b, method="P-partial-half", n=2, rel=(0.3, 0.3), covered=0) + rows(b, n=5, rel=(0.9, 0.9)))
    t = R.switch_inputs(pd.DataFrame(lines))
    assert list(t.columns) == R.INPUT_COLUMNS and (t["n_decided"] + t["n_untestable"] == t["R"]).all()
    # 39 units x 5 candidates, 17 of them with the claim too; 12 and 4 units at the floors at which they qualify
    assert t.groupby("entry").size().to_dict() == {10: (39 + 17) * 5, 11: (6 * 3 + 6 * 4) * 3 // 2,
                                                   13: (2 * 3 + 2 * 4) * 3 // 2}
    assert set(t["decision"]) == {"non-coverage", "equivalence claim"} and len(t) == 364

    def counts(entry, cell, decision="non-coverage"):
        s = t[(t["entry"] == entry) & (t["cell_id"] == cell) & (t["decision"] == decision)]
        return {c: tuple(int(v) for v in row) for c, *row in s[["candidate", "R", "n_decided", "n_failed",
                                                                 "n_events"]].itertuples(index=False)}

    assert counts(10, a) == {0.1: (8, 6, 1, 2), 0.15: (8, 5, 1, 1), 0.25: (8, 5, 1, 1), 0.5: (8, 0, 0, 0),
                             0.8: (8, 0, 0, 0)}
    assert counts(10, a, "equivalence claim")[0.1] == (8, 6, 1, 1)
    assert counts(11, e) == {0.1: (3, 1, 0, 0), 0.15: (3, 1, 0, 0), 0.25: (3, 1, 0, 0)}
    assert counts(11, e, "equivalence claim") == counts(11, e)
    assert counts(13, b) == {0.1: (2, 2, 0, 2), 0.15: (2, 2, 0, 2), 0.25: (2, 2, 0, 2), 0.5: (2, 0, 0, 0)}
    absent = t[(t["entry"] == 10) & (t["cell_id"] == "arm=F,rho=0,rel_x=0.25,rel_y=0.25")]
    assert (absent[["R", "n_decided", "n_events"]] == 0).all().all() and set(absent["method"]) == {"P"}
    assert set(t.loc[t["cell_id"].str.startswith("arm=H"), "pair"]) == {"CL", "LM"}
    with pytest.raises(ValueError):                     # a unit listed twice at a replicate
        R.Table(pd.DataFrame(rows(a, n=2) + rows(a, start=1)))


# ----------------------------------------------------------------------------- entry 10
def test_floor_criterion_at_its_boundary_and_the_ascending_search():
    clean = R.reliability_floor(frame(book(FLOOR_UNITS)), oc=False)
    assert clean.value == 0.1 and clean.outcome == "evaluated" and all(clean.detail["passes"].values())
    near = [u for u in ARM_A if u.level == 0.1]         # the pool of (ii) at r = 0.10: 7 units
    n_pool = len(near) * N
    x_max = I.max_passing_count(n_pool, 0.075)
    assert len(near) == 7 and 0 < x_max < 4 * len(near)
    for extra, floor in ((0, 0.1), (1, 0.15)):
        b = book(FLOOR_UNITS)
        spread(b, near, x_max + extra, covered=0)
        res = R.reliability_floor(frame(b), oc=False)
        read = res.detail["pools"][0.1][("ii", NC)]
        assert (read.n, read.x, read.passes) == (n_pool, x_max + extra, extra == 0)
        assert (read.upper <= 0.075) == (extra == 0) and read.columns["interval"] == "Clopper-Pearson"
        assert read.upper == pytest.approx(I.clopper_pearson(x_max + extra, n_pool)[1])
        assert res.value == floor and res.detail["passes"][0.15] and not res.detail["vetoing"][0.1]
        # the events enter the pool of (i) at every candidate, and (ii) at 0.15 with five more units
        assert res.detail["pools"][0.8][("i", NC)].x == x_max + extra
        assert res.detail["pools"][0.15][("ii", NC)].n == 12 * N
    note = row_of(res, "candidate", "0.10", "", "")["note"]
    assert note == "fails (ii)" and row_of(res, "candidate", "0.15", "", "")["pass"] == "pass"
    # the smallest passing candidate is kept although a larger one fails: events in the level-0.15 units
    mid = [u for u in ARM_A if u.level == 0.15]
    b = book(FLOOR_UNITS)
    spread(b, mid, I.max_passing_count(12 * N, 0.075) + 1, covered=0)
    res = R.reliability_floor(frame(b), oc=False)
    assert res.value == 0.1 and res.detail["passes"] == {0.1: True, 0.15: False, 0.25: True, 0.5: True, 0.8: True}
    assert "passing: 0.10, 0.25, 0.50, 0.80" in row_of(res, "entry", "", "", "")["note"]
    assert res.rows["value"].eq("0.10").all() and res.rows["outcome"].eq("evaluated").all()


def test_floor_veto_and_claim_veto():
    x_veto = I.min_vetoing_count(N, 0.075)
    top = unit("arm=A,rho=0,rel_x=0.8,rel_y=0.8,omega=0")
    for count, value in ((x_veto - 1, 0.1), (x_veto, "none")):
        b = book(FLOOR_UNITS)
        mark(b, top, count, covered=0)
        res = R.reliability_floor(frame(b), oc=False)
        assert res.value == value and res.outcome == "evaluated"
        # every pooled criterion holds at every candidate: only the unit's own lower limit decides
        assert all(p.passes for pools in res.detail["pools"].values() for p in pools.values())
        veto = row_of(res, "(v)", "0.80", top.unit_id)
        assert (veto["n"], veto["x"], veto["role"]) == (N, count, "veto")
        assert veto["pass"] == ("pass" if value == 0.1 else "fail")
        assert (veto["lower"] > 0.075) == (value == "none") and veto["interval"] == "Clopper-Pearson"
        assert veto["lower"] == pytest.approx(I.clopper_pearson(count, N)[0])
    assert res.detail["vetoing"][0.1] == (f"{top.unit_id} (non-coverage)",) and res.value == "none"
    assert "(v): " + top.unit_id in row_of(res, "candidate", "0.50", "", "")["note"]
    # a rho = 0.2 unit of level 0.10 is in no claim band, but its claim rate vetoes
    low = unit("arm=A,rho=0.2,rel_x=0.1,rel_y=0.1,omega=0")
    b = book(FLOOR_UNITS)
    mark(b, low, x_veto, eq_claim=1)
    res = R.reliability_floor(frame(b), oc=False)
    assert res.value == "none" and res.detail["vetoing"][0.25] == (f"{low.unit_id} (equivalence claim)",)
    assert res.detail["pools"][0.25][("i", EQ)].x == x_veto and res.detail["pools"][0.25][("iv", EQ)].x == 0
    # units of a non-coverage upper limit below 0.025 are marked conservative
    status = res.rows[(res.rows["clause"] == "(v)") & (res.rows["decision"] == "non-coverage")]["status"]
    assert (I.clopper_pearson(0, N)[1] < 0.025) is False and not status.eq("conservative").any()
    big = R.reliability_floor(frame(book(FLOOR_UNITS, n=200)), oc=False)
    veto_rows = big.rows[(big.rows["clause"] == "(v)") & (big.rows["decision"] == "non-coverage")]
    assert I.clopper_pearson(0, 200)[1] < 0.025 and veto_rows["status"].eq("conservative").all()


def test_floor_empty_pool_failures_and_rows_without_a_decision():
    near = [u for u in ARM_A if u.level == 0.1]
    b = book(FLOOR_UNITS)
    for u in near:                                      # never assessable: the pool of (ii) at 0.10 is empty
        mark(b, u, N, rel_x=0.05)
    res = R.reliability_floor(frame(b), oc=False)
    empty = res.detail["pools"][0.1][("ii", NC)]
    assert (empty.n, empty.x, empty.upper, empty.passes) == (0, 0, 1.0, False) and math.isnan(empty.columns["rate"])
    assert res.value == 0.15 and res.detail["pools"][0.15][("ii", NC)].n == 5 * N
    veto = row_of(res, "(v)", "0.80", near[0].unit_id)
    assert (veto["n"], veto["pass"]) == (0, "pass") and "contributes nothing" in veto["note"]
    assert math.isnan(veto["upper"])
    # failures count as events; an assessable 'ok' row without a decision counts as an event and is listed
    u = unit("arm=F,rho=0.2,rel_x=0.5,rel_y=0.5")
    b = book(FLOOR_UNITS)
    mark(b, u, 3, status="failed: LinAlgError", n_relstar_any=None, covered=None, eq_claim=None)
    mark(b, u, 1, start=3, status="no finite rhohat", covered=None, eq_claim=None)
    mark(b, u, 1, start=4, status="failed split", rel_x=math.nan, rel_y=math.nan, n_relstar_any=None, covered=None)
    mark(b, u, 1, start=5, covered=None)
    mark(b, u, 1, start=6, covered=0, eq_claim=1)
    res = R.reliability_floor(frame(b), oc=False)
    for decision, events in (("non-coverage", 2), ("equivalence claim", 1)):
        veto = row_of(res, "(v)", "0.25", u.unit_id, decision)
        assert (veto["R"], veto["n_decided"], veto["n_untestable"], veto["n_failed"], veto["n_events"], veto["x"]) == (
            N, N - 1, 1, 4, events, events + 4)
        assert veto["rate"] == pytest.approx((events + 4) / (N - 1))
        assert veto["rate_without_failures"] == pytest.approx(events / (N - 5))
    assert res.detail["undecided"] == [(u.unit_id, "non-coverage", 5)]
    assert "1 assessable 'ok' rows without a decision counted as events" in row_of(res, "entry", "", "", "")["note"]
    pooled = res.detail["pools"][0.5][("iv", EQ)]
    assert pooled.x == 5 and pooled.columns["n_failed"] == 4 and pooled.columns["n_events"] == 1


def test_floor_korn_graubard_pool_against_the_clusters():
    h0, h2 = "arm=H,rho=0,rel=0.25", "arm=H,rho=0.2,rel=0.25"
    f0, f2 = unit("arm=F,rho=0,rel_x=0.25,rel_y=0.25"), unit("arm=F,rho=0.2,rel_x=0.25,rel_y=0.25")
    cl, lm = unit(h0, "CL"), unit(h0, "LM")
    b = book(FLOOR_UNITS)
    mark(b, cl, 10, start=50, rel_x=0.05)               # CL not assessable in replicates 50 to 59
    mark(b, lm, 5, start=0, rel_y=0.05)                 # LM not assessable in replicates 0 to 4
    mark(b, cl, 5, start=10, covered=0)                 # both pairs miss in replicates 10 to 12
    mark(b, lm, 3, start=10, covered=0)
    mark(b, lm, 1, start=40, covered=0)
    mark(b, f0, 2, covered=0)
    res = R.reliability_floor(frame(b), oc=False)
    read = res.detail["pools"][0.25][("iii", NC)]
    # the clusters written out: every arm-F replicate alone, an arm-H replicate with its assessable pairs
    m_h = np.array([(r < 50) + (r >= 5) for r in range(N)])
    x_h = np.array([(10 <= r < 15) + (10 <= r < 13 or r == 40) for r in range(N)])
    x_r = np.concatenate([np.r_[np.ones(2), np.zeros(N - 2)], np.zeros(N), x_h, np.zeros(N)])
    m_r = np.concatenate([np.ones(N), np.ones(N), m_h, np.full(N, 2)])
    kg = I.korn_graubard(x_r, m_r)
    assert set(read.units) == {f0.unit_id, f2.unit_id, cl.unit_id, lm.unit_id, f"{h2}:CL", f"{h2}:LM"}
    assert (read.n, read.x) == (kg.n_tests, kg.events) == (6 * N - 15, 11)
    c = read.columns
    assert c["interval"] == "Korn-Graubard, replicate clusters" and f"{kg.clusters} clusters" in c["note"]
    assert kg.clusters == 4 * N
    assert (c["lower"], c["upper"], c["n_eff"]) == pytest.approx((kg.lower, kg.upper, kg.n_eff))
    assert c["design_effect"] == pytest.approx(kg.design_effect) and kg.design_effect > 1
    assert kg.upper > I.clopper_pearson(11, kg.n_tests)[1] and read.passes == (kg.upper <= 0.075)
    # the pooled criterion of (i) holds the same clusters among its 39 units; the veto reads each pair alone
    assert res.detail["pools"][0.25][("i", NC)].columns["interval"] == "Korn-Graubard, replicate clusters"
    assert res.detail["pools"][0.25][("ii", NC)].columns["interval"] == "Clopper-Pearson"
    veto = row_of(res, "(v)", "0.25", cl.unit_id)
    assert (veto["n"], veto["x"], veto["interval"]) == (50, 5, "Clopper-Pearson")
    # one cluster only: no Korn-Graubard interval, so the pool never licenses and prints no limit
    b = book(FLOOR_UNITS)
    for u in (f0, f2, cl, lm, unit(h2, "CL"), unit(h2, "LM")):
        mark(b, u, N if u.arm == "F" or u.cell.cell_id == h2 else N - 1, rel_x=0.05)
    res = R.reliability_floor(frame(b), oc=False)
    read = res.detail["pools"][0.25][("iii", NC)]
    assert (read.n, read.x, read.passes) == (2, 0, False) and math.isnan(read.upper)
    assert "no interval" in read.columns["note"] and not res.detail["passes"][0.25] and res.detail["passes"][0.5]
    # the helper of the tables: criterion (iv) at a candidate, with the upper limit 1 of the rule at n = 0
    band = R.claim_band(frame(b), 0.5)
    assert band.units == res.detail["pools"][0.5][("iv", EQ)].units and band.columns == res.detail["pools"][0.5][
        ("iv", EQ)].columns and len(band.units) == 6
    none = R.claim_band(frame(book(FLOOR_UNITS, rel=(0.6, 0.6))), 0.8)
    assert (none.n, none.upper, none.passes) == (0, 1.0, False) and math.isnan(none.columns["lower"])


def test_floor_decisions_agree_with_the_criteria_of_the_design_model():
    """Random tables in which the (L, M) pair of an arm-H replicate repeats its (C, L) pair: the rule's pass of
    each candidate against the criteria of ``c4_model.sim_floor`` (``h_dep='full'``), written out here on the
    same counts with the model's Korn-Graubard limit and Clopper-Pearson tables."""
    cp = M.cp_tables()
    model = [(u, u.arm == "A", u.arm == "H", u.pair == "LM", u.claim, u.level) for u in FLOOR_UNITS]
    seen = set()
    for seed in range(6):
        g = np.random.default_rng(seed)
        p, q, n = g.uniform(0.02, 0.06), g.uniform(0.0, 0.04), 150
        b, counts = {}, {}
        for u in FLOOR_UNITS:
            if u.pair == "LM":                          # the twin of the pair CL of its cell
                twin = b[D.unit_id(u.cell.cell_id, "CL")]
                b[u.unit_id] = [dict(row, pair="LM") for row in twin]
                counts[u.unit_id] = counts[D.unit_id(u.cell.cell_id, "CL")]
                continue
            top = g.choice([0.05, 0.1, 0.15, 0.25, 0.5, 0.8], size=n, p=[0.05, 0.1, 0.1, 0.15, 0.2, 0.4])
            miss, claim = g.random(n) < p, g.random(n) < q
            b[u.unit_id] = [dict(r, rel_x=float(v) + 0.01, rel_y=0.95, covered=int(not e), eq_claim=int(c))
                            for r, v, e, c in zip(rows(u.cell.cell_id, u.pair, n=n), top, miss, claim)]
            counts[u.unit_id] = {r: (int((top >= r).sum()), int((miss & (top >= r)).sum()),
                                     int((claim & (top >= r)).sum())) for r in D.FLOOR_CANDIDATES}
        res = R.reliability_floor(frame(b), oc=False)
        for r in D.FLOOR_CANDIDATES:
            def ok(mask, k):
                units = [(counts[u.unit_id][r], is_h, is_lm) for (u, *_r), (is_h, is_lm), keep in zip(
                    model, [(m[2], m[3]) for m in model], mask) if keep]
                n_s = sum(c[0] for c, h, _ in units if not h)
                x_s = sum(c[k] for c, h, _ in units if not h)
                if any(h for _, h, _ in units):
                    n_p = sum(c[0] for c, h, lm_ in units if h and not lm_)
                    x_p = sum(c[k] for c, h, lm_ in units if h and not lm_)
                    return bool(M.kg_upper(n_s, x_s, n_p, x_p) <= M.BOUND)
                return n_s > 0 and x_s <= cp.xmax[n_s]
            every = [True] * len(model)
            claim_units = [m[4] for m in model]
            other = sorted({m[5] for m in model if not m[1] and m[5] >= r})
            passes = ok(every, 1) and ok(claim_units, 2) and ok([m[1] and m[5] <= r for m in model], 1)
            if other:
                passes = passes and ok([not m[1] and m[5] == other[0] for m in model], 1)
            passes = passes and ok([m[4] and m[5] >= max(r, 0.5) for m in model], 2)
            veto = any(c[r][0] > 0 and (c[r][1] >= cp.xmin[c[r][0]] or (u.claim and c[r][2] >= cp.xmin[c[r][0]]))
                       for u, c in ((u, counts[u.unit_id]) for u in FLOOR_UNITS))
            assert res.detail["passes"][r] == (passes and not veto)
            seen.add(res.detail["passes"][r])
    assert seen == {True, False}


# ----------------------------------------------------------------------------- entries 11 and 13
def test_m_latent_bands_floors_and_values():
    units = D.m_latent_units()
    low = [u for u in units if u.cell.pi == 0.05]
    clean = R.m_latent(frame(book(units)), 0.1, oc=False)
    assert clean.values == {R.PI_MIN: 0.05, R.M_ASSESSABLE: True} and clean.detail["passes"] == {0.05: True, 0.1: True,
                                                                                               0.25: True}
    assert clean.detail["pools"][0.05][("i", NC)].n == 12 * N and clean.detail["pools"][0.1][("ii", NC)].n == 4 * N
    assert clean.detail["pools"][0.25][("i", EQ)].n == 2 * N and set(clean.rows["method"]) <= {"P-latent", ""}
    # the band of pi = 0.05 fails at one event above its boundary; the pooled criterion still holds
    x_max = I.max_passing_count(len(low) * N, 0.075)
    for extra, pi_min in ((0, 0.05), (1, 0.1)):
        b = book(units)
        spread(b, low, x_max + extra, covered=0)
        res = R.m_latent(frame(b), 0.25, oc=False)
        assert res.values == {R.PI_MIN: pi_min, R.M_ASSESSABLE: True} and res.outcomes[R.M_ASSESSABLE][0] == "evaluated"
        assert res.detail["pools"][0.05][("ii", NC)].passes == (extra == 0)
        assert res.detail["pools"][0.05][("i", NC)].passes
        assert res.detail["pools"][0.1][("i", NC)].x == 0 and res.detail["passes"][0.25]
    assert res.rows.loc[res.rows["app_key"] == R.M_ASSESSABLE, "value"].tolist() == ["True"]
    assert set(res.rows.loc[res.rows["app_key"] == R.PI_MIN, "value"]) == {"0.10"}
    # a vetoing unit of prevalence 0.25 is read by every candidate: 'none' and false
    b = book(units)
    mark(b, next(u for u in units if u.cell.pi == 0.25), I.min_vetoing_count(N, 0.075), covered=0)
    res = R.m_latent(frame(b), 0.1, oc=False)
    assert res.values == {R.PI_MIN: "none", R.M_ASSESSABLE: False} and res.outcome == "evaluated"
    assert not any(res.detail["passes"].values()) and all(len(v) == 1 for v in res.detail["vetoing"].values())
    # thresholds max(floor, 0.25) and max(floor, 0.50): no row assessable gives empty pools, which fail
    for rel in ((0.24, 0.9), (0.9, 0.49)):
        res = R.m_latent(frame(book(units, rel=rel)), 0.1, oc=False)
        assert res.values[R.PI_MIN] == "none" and res.detail["pools"][0.05][("i", NC)].upper == 1.0
    assert R.m_latent(frame(book(units, rel=(0.3, 0.6))), 0.25, oc=False).value == 0.05
    # the floor selects the units: six at 0.50 (the others are not read), none at 0.80 or 'none'
    half = [u for u in units if u.level == 0.5]
    res = R.m_latent(frame(book(half)), 0.5, oc=False)
    assert res.value == 0.05 and res.outcome == "evaluated" and res.detail["pools"][0.05][("i", NC)].n == 6 * N
    assert R.m_latent(frame(book(half, rel=(0.6, 0.45))), 0.5, oc=False).value == "none"
    res = R.m_latent(frame(book(half)), 0.25, oc=False)
    assert res.values == {R.PI_MIN: "none", R.M_ASSESSABLE: False} and res.outcome == "unevaluable"
    assert res.outcomes[R.M_ASSESSABLE][0] == "unevaluable" and "pi=0.05 (P-latent): no row" in res.reason
    for floor in (0.8, "none", None):
        res = R.m_latent(frame(book(units)), floor)
        assert res.values == {R.PI_MIN: "none", R.M_ASSESSABLE: False} and res.outcome == "evaluated"
        assert len(res.rows) == 2 and res.oc == {}


def test_partial_band_and_values():
    units = D.partial_units()
    low, high = [u for u in units if u.level == 0.25], [u for u in units if u.level == 0.5]
    res = R.partial(frame(book(units)), 0.1, oc=False)
    assert res.value is True and res.detail["pools"][("ii", NC)].n == 2 * N
    assert res.detail["pools"][("i", EQ)].n == 2 * N
    x_max = I.max_passing_count(2 * N, 0.075)
    assert x_max + 1 <= I.max_passing_count(4 * N, 0.075)           # the pooled criterion holds with these events
    for where, extra, value in ((low, 0, True), (low, 1, False), (high, 1, True)):
        b = book(units)
        spread(b, where, x_max + extra, covered=0)
        res = R.partial(frame(b), 0.15, oc=False)
        band = res.detail["pools"][("ii", NC)]
        assert res.value is value and res.detail["pools"][("i", NC)].passes and not res.detail["vetoing"]
        assert set(band.units) == {u.unit_id for u in low} and band.x == (x_max + extra if where is low else 0)
    assert res.rows["value"].eq("True").all() and row_of(res, "entry", "0.15", "", "")["pass"] == "pass"
    # both residualised rel^ >= max(floor, 0.25)
    assert R.partial(frame(book(units, rel=(0.25, 0.25))), 0.1, oc=False).value is True
    assert R.partial(frame(book(units, rel=(0.24, 0.9))), 0.1, oc=False).value is False
    # at a floor of 0.50 the two (0.50, 0.50) units are the pool and the band; none at 0.80 or 'none'
    res = R.partial(frame(book(high)), 0.5, oc=False)
    assert res.value is True and set(res.detail["pools"][("ii", NC)].units) == {u.unit_id for u in high}
    assert R.partial(frame(book(high, rel=(0.4, 0.9))), 0.5, oc=False).value is False
    res = R.partial(frame(book(high)), 0.25, oc=False)
    assert res.value is False and res.outcome == "unevaluable" and "rel_x=0.25" in res.reason
    for floor in (0.8, "none"):
        res = R.partial(frame(book(units)), floor)
        assert res.value is False and res.outcome == "evaluated" and len(res.rows) == 1
    b = book(units)
    mark(b, high[0], I.min_vetoing_count(N, 0.075), covered=0)
    res = R.partial(frame(b), 0.25, oc=False)
    assert res.value is False and res.detail["vetoing"] == (f"{high[0].unit_id} (non-coverage)",)


# ----------------------------------------------------------------------------- entry 12
def test_expected_counts_and_units_against_the_design_model():
    small = {5: (3000, 500_000, 40_000), 8: (2900, 480_000, 39_000), 12: (2500, 330_000, 30_000),
             16: (900, 60_000, 9_000)}
    for sizes in (SIZES, small):
        S = R.as_sizes(sizes)
        n, p_t, p_g = sizes[5]
        deff = 1 + p_t / n * 0.2 ** 2 + p_g / n * 0.1 ** 2
        n_eff = n / deff
        assert S.deff() == pytest.approx(deff) and S.n_c() == pytest.approx(n_eff)
        assert S.e4 == {J: v[0] for J, v in sizes.items()}
        ratio = {J: (v[0] / (1 + v[1] / v[0] * 0.04 + v[2] / v[0] * 0.01)) / n_eff for J, v in sizes.items() if J != 5}
        assert S.deff(5, D.SHARES_F) == pytest.approx(1 + 4 * (deff - 1))
        for floor in D.FLOOR_CANDIDATES:
            cells = D.kappa_cells(floor, S.e4)
            mine = [(u, R.expected_count(u.cell, floor, S)) for u in cells]
            theirs = [(c, M.expected_count(c, floor, n_eff, deff=deff)) for c in M.kappa_cells(ratio)
                      if c.level >= floor]
            key = lambda arm, x, y, J, omega: (arm, x, y, J or 0, omega)                    # noqa: E731
            assert {key(u.arm + u.pair, u.cell.rel_x, u.cell.rel_y, u.cell.J, u.cell.omega): e for u, e in mine} == \
                pytest.approx({key(c.arm, c.rel_x, c.rel_y, c.J, c.omega): e for c, e in theirs})
            got, want = R.kappa_units(mine), M.kappa_units(theirs)       # the model lists its cells in another order
            assert sorted((k.kind, k.level, len(k.members)) for k in got) == sorted(
                (k.kind, k.level, len(k.cells)) for k in want)
            assert sorted(k.expected for k in got) == pytest.approx(sorted(k.expected for k in want))
            assert [k.label for k in got if k.kind == "pool"] == [M.pool_label("P", k.level) for k in want
                                                                   if k.kind == "pool"]
            for pi_min in D.PREVALENCES:
                latent = [(u, R.expected_count(u.cell, floor, S)) for u in D.kappa_latent_cells(floor, pi_min)]
                model = [(c, M.expected_count(c, floor, n_eff)) for c in M.latent_kappa_cells(pi_min, R=750)
                         if c.level >= floor]
                assert sorted(e for _, e in latent) == pytest.approx(sorted(e for _, e in model))
                assert [(k.kind, len(k.members)) for k in R.kappa_units(latent)] == [
                    (k.kind, len(k.cells)) for k in M.kappa_units(model)]
    cells = D.kappa_cells(0.1, R.as_sizes(small).e4)
    pools = [k for k in R.kappa_units([(u, R.expected_count(u.cell, 0.1, small)) for u in cells]) if k.kind == "pool"]
    assert pools and all(k.label.startswith("pool=P,level=") for k in pools)        # the small sizes do form pools
    a = D.cell("arm=A,rho=0.5,rel_x=0.25,rel_y=0.25,omega=0")
    assert R.expected_count(a, 0.25, SIZES) == pytest.approx(R.expected_count(D.cell(D.TIMING_CELL), 0.25, SIZES))
    assert R.expected_count(a, 0.5, SIZES) is None and R.expected_count(a, "none", SIZES) is None
    assert R.expected_count(D.cell("arm=F,rho=0.2,rel_x=0.5,rel_y=0.5"), 0.5, SIZES) == pytest.approx(
        500 * M.pair_share(0.5, 0.5, 0.5, 0.5, R.as_sizes(SIZES).n_c(5, D.SHARES_F)), rel=1e-6)
    with pytest.raises(ValueError):
        R.expected_count(D.cell("arm=B,rho=0,rel_x=0.5,rel_y=0.5"), 0.25, SIZES)
    # the rounding to six decimals, half up, and the pool of every cell of a level, summed before the rounding
    u1, u2, u3 = D.kappa_cells(0.5, R.as_sizes(SIZES).e4)[:3]
    assert u1.level == u2.level == 0.5 and R.enters(49.9999995) and not R.enters(49.9999994)
    for counts, kinds in (((49.9999995, 49.9999994), ["cell", "pool"]), ((30.0, 19.9999994), []),
                          ((30.0, 19.9999995), ["pool"]), ((60.0, 70.0), ["cell", "cell"])):
        listed = list(zip((u1, u2), counts))
        got = R.kappa_units(listed)
        assert [k.kind for k in got] == kinds == [k.kind for k in M.kappa_units(listed)]
        assert all(k.expected == math.fsum(counts) and len(k.members) == 2 for k in got if k.kind == "pool")
    assert (R.E_C_MIN, R.KAPPA_Q, R.B_SWITCH) == (M.E_C_MIN, 0.975, 2000)
    # the sizes from the committed structure table (here of a made-up structure)
    inp = inputs.synthetic()
    S = R.sizes_from_table(inputs.rows(inp))
    assert S.J_main == inp.J_main and S.e4 == dict(inp.e4_sizes)
    assert all(S.structures[J] == (s.n, s.P_T, s.P_G) and S.deff(J) == pytest.approx(s.deff(0.2, 0.1))
               for J, s in inp.structures.items())
    assert R.as_sizes({J: {"n_edges": v[0], "P_T": v[1], "P_G": v[2]} for J, v in SIZES.items()}) == R.as_sizes(SIZES)


def test_sizes_give_every_j_candidate_when_a_structure_is_not_held():
    # a structure table in which E4 at J = 16 has fewer than 200 edges: the structure is not held, so its rows
    # are missing, but its |E4(J)| (row n_e4_pairs) decides the cells of arm G
    t = inputs.rows(inputs.synthetic()).astype(str)
    t = t[(t["J"] != "16") | (t["quantity"] == "n_e4_pairs")].copy()
    t.loc[(t["quantity"] == "n_e4_pairs") & (t["J"] == "16"), "value"] = "150"
    S = R.sizes_from_table(t)
    assert sorted(S.structures) == [5, 8, 12] and S.e4 == {5: 600.0, 8: 593.0, 12: 522.0, 16: 150.0}
    assert {c.structure for c in D.cells(S.e4, S.J_main, "G")} == {8, 12}
    b = full_book(n=20)
    res = R.kappa_se(frame(b), S, 0.1, pi_min=0.05, B=20)               # no structure at J = 16 is looked for
    assert res.outcome == "evaluated" and not any("J=16" in k for k in res.detail["P"]["cells"])
    assert {D.cell(k, S.e4).structure for k in res.detail["P"]["cells"] if "arm=G" in k} == {8, 12}
    assert all(r.entry == k for k, r in R.evaluate(frame(b), S, B=20, oc=False).items())
    # without the rows n_e4_pairs the held structures give the sizes, as before
    plain = R.sizes_from_table(t[t["quantity"] != "n_e4_pairs"])
    assert plain.e4_sizes is None and plain.e4 == {5: 600.0, 8: 593.0, 12: 522.0}


def test_read_tables_gives_back_every_float_as_written(tmp_path):
    # pandas writes the shortest round-trip form of a float; its default parser reads many such texts a unit in
    # the last place away (about 1,000 of these 3,000), the round-trip parser reads every one back exactly
    g = np.random.default_rng(12)
    values = g.normal(0, 0.3, 3000)
    lines = rows("arm=A,rho=0,rel_x=0.8,rel_y=0.8,omega=0", n=3000)
    for row, v in zip(lines, values):
        row.update(z_hat=float(v), rel_x=float(abs(v)), se_0=float(v * v))
    pd.DataFrame(lines).to_csv(tmp_path / "sim_assoc_replicates.csv", index=False)
    t = R.read_tables(tmp_path)[R.REPLICATES]
    np.testing.assert_array_equal(t["z_hat"].to_numpy(), values)
    np.testing.assert_array_equal(t["rel_x"].to_numpy(), np.abs(values))
    np.testing.assert_array_equal(t["se_0"].to_numpy(), values * values)
    assert set(t["pair"]) == {""} and t["cell_id"].map(type).eq(str).all()


def test_kappa_limit_against_a_direct_resampling():
    g = np.random.default_rng(7)
    u, v = g.normal(0, 1.2, 30), np.abs(g.normal(1, 0.2, 30))
    label, B = D.kappa_mcboot_label("arm=A,rho=0,rel_x=0.8,rel_y=0.8,omega=0"), 300
    got = R.kappa_limit([R.Stratum(np.ones(30, dtype=int), u, u ** 2, v ** 2)], label, B)
    idx = common.rng(label).integers(0, 30, size=(B, 30))
    ratios = [max(np.std(u[i], ddof=1), math.sqrt(np.mean(v[i] ** 2))) for i in idx]
    assert got.n == 30 and (got.sd_u, got.rms_v) == pytest.approx((np.std(u, ddof=1), math.sqrt(np.mean(v ** 2))))
    assert got.ratio == max(got.sd_u, got.rms_v) and got.kappa == pytest.approx(np.quantile(ratios, 0.975), rel=1e-10)
    assert got.excess == pytest.approx(got.kappa / got.ratio) and got.kappa > got.ratio
    # a pool: stratified by cell, the two pairs of an arm-H replicate drawn together
    h = "arm=H,rho=0,rel=0.25"
    a = unit("arm=A,rho=0,rel_x=0.25,rel_y=0.25,omega=0")
    lines = []
    for uid, pair, k, skip in ((a.cell.cell_id, "", 12, ()), (h, "CL", 9, (1, 4)), (h, "LM", 9, (4, 7, 8))):
        for r in range(k):
            lines += rows(uid, pair, start=r, rel=(0.9, 0.9) if r not in skip else (0.1, 0.9), z=float(g.normal()),
                          se_0=float(g.uniform(0.5, 1.5)), se_boot=float(g.uniform(0.5, 1.5)))
    table = R.Table(pd.DataFrame(lines))
    values = [R.kappa_values(table, x, 0.25) for x in (a, unit(h, "CL"), unit(h, "LM"))]
    parts = R.strata(values)
    assert [v.n for v in values] == [12, 7, 6] and [s.m.tolist() for s in parts] == [[1] * 12, [2, 1, 2, 2, 2, 2, 1, 1]]
    label = D.kappa_mcboot_label(D.pool_label("P", 0.25))
    got = R.kappa_limit(parts, label, B)
    per = {r: [(vv.u[r], vv.v[r]) for vv in values[1:] if vv.has[r]] for r in range(9) if r != 4}
    clusters = [[(values[0].u[r], values[0].v[r])] for r in range(12)], list(per.values())
    rng = common.rng(label)
    draws = [rng.integers(0, len(c), size=(B, len(c))) for c in clusters]
    ratios = []
    for b in range(B):
        pairs = [p for c, d in zip(clusters, draws) for i in d[b] for p in c[i]]
        uu, vv = np.array(pairs).T
        ratios.append(max(np.std(uu, ddof=1), math.sqrt(np.mean(vv ** 2))))
    assert got.n == 25 and got.kappa == pytest.approx(np.quantile(ratios, 0.975), rel=1e-10)
    assert R.kappa_limit([R.Stratum(np.ones(1, dtype=int), u[:1], u[:1] ** 2, v[:1] ** 2)], label, B).n == 1
    assert math.isnan(R.kappa_limit([], label, B).kappa)
    assert [R.round_up(x) for x in (1.23, 1.2301, 1.2300000001, 1.2, 0.999, 2.0)] == [1.23, 1.24, 1.24, 1.2, 1.0, 2.0]


def test_kappa_se_values_rows_power_and_failure_cases():
    cid = "arm=A,rho=0,rel_x=0.8,rel_y=0.8,omega=0"      # the one P cell at a floor of 0.80
    g = np.random.default_rng(3)
    z, se0, seb, a3 = g.normal(0, 0.06, 40), g.uniform(0.04, 0.06, 40), g.uniform(0.04, 0.07, 40), g.random(40) < 0.6
    lines = [r for i in range(40) for r in rows(cid, start=i, z=float(z[i]), se_0=float(se0[i]), se_boot=float(seb[i]),
                                                a3=int(a3[i]))]
    lines += rows(cid, n=2, start=40, rel=(0.5, 0.9), z=5.0)                 # not assessable at 0.80
    lines += rows(cid, start=42, status="no finite rhohat", z=math.nan)      # assessable, a failure: no value
    S = R.as_sizes(SIZES)
    res = R.kappa_se(pd.DataFrame(lines), SIZES, 0.8, B=400)
    u, v = z / se0, seb / se0
    label = f"switch.assoc_kappa_se.{cid}.mcboot"
    idx = common.rng(label).integers(0, 40, size=(400, 40))
    kappa = np.quantile([max(np.std(u[i], ddof=1), math.sqrt(np.mean(v[i] ** 2))) for i in idx], 0.975)
    assert res.values == {R.KAPPA: R.round_up(kappa), R.KAPPA_M: "none"} and res.value >= kappa > res.value - 0.01
    assert res.outcomes == {R.KAPPA: ("evaluated", ""), R.KAPPA_M: ("evaluated", "")}
    cell = row_of(res, "cell", "0.80", cid, R.RATIO)
    e_c = R.expected_count(D.cell(cid), 0.8, S)
    assert (cell["R"], cell["n_decided"], cell["n_failed"], cell["n"]) == (43, 41, 1, 40)
    assert cell["status"] == "enters alone"
    assert (cell["estimate"], cell["upper"], cell["expected_count"]) == pytest.approx(
        (max(np.std(u, ddof=1), math.sqrt(np.mean(v ** 2))), kappa, e_c)) and e_c >= 50
    assert label in cell["note"] and "excess kappa / ratio" in cell["note"] and cell["method"] == "P"
    assert res.detail["P"]["entering"] == (cid,) and res.detail["P"]["cells"][cid].kappa == pytest.approx(kappa)
    assert "rounded up to 2 decimals" in row_of(res, "entry", "0.80", "", "")["note"]
    heads = res.rows[res.rows["clause"] == "entry"]
    assert heads.loc[heads["app_key"] == R.KAPPA_M, "note"].tolist() == ["app.assoc_m_assessable is false"]
    # the realised TOST power over the assessable replicates (a failure is no claim) and the projected one
    power = res.detail["power"][(cid, "P")]
    assert (power["n"], power["x"]) == (41, int(a3.sum())) and power["realised"] == pytest.approx(a3.sum() / 41)
    assert power["projected"] == pytest.approx(np.mean(gate.tost_power(res.value * se0)))
    line = row_of(res, "TOST power", "0.80", cid, R.POWER)
    assert (line["x"], line["n"], line["n_failed"]) == (int(a3.sum()), 41, 1)
    assert line["estimate"] == pytest.approx(power["projected"])
    assert (line["lower"], line["upper"]) == pytest.approx(I.clopper_pearson(int(a3.sum()), 41))
    # every bootstrapped method of every rho = 0 cell with the bootstrap has a power row: P in arms A (11), B (2),
    # F (2), G (9), H (2 x 2); P-partial-half in arm B (2); P-latent in arm E (6)
    power_rows = res.rows[res.rows["clause"] == "TOST power"]
    counted = power_rows.groupby("method").size().to_dict()
    assert counted == {"P": 11 + 2 + 2 + 9 + 4, "P-latent": 6, "P-partial-half": 2}
    b_cell = "arm=B,rho=0,rel_x=0.5,rel_y=0.5"
    assert power_rows.loc[power_rows["cell_id"] == b_cell, "method"].tolist() == ["P", "P-partial-half"]
    assert set(power_rows.loc[power_rows["cell_id"] == b_cell, "app_key"]) == {R.KAPPA}
    # arm B: P read at the thresholds of entry 10, P-partial-half at those of entry 13 (both rel^ >= 0.25)
    b_lines = rows(b_cell, n=3, rel=(0.2, 0.9), a3=1) + rows(b_cell, method="P-partial-half", n=3, rel=(0.2, 0.9), a3=1)
    b_lines += rows(b_cell, start=3, n=2, a3=1) + rows(b_cell, method="P-partial-half", start=3, n=2, a3=1)
    got = R.kappa_se(pd.DataFrame(lines + b_lines), SIZES, 0.1, B=50).detail["power"]
    assert (got[(b_cell, "P")]["n"], got[(b_cell, "P")]["x"]) == (5, 5)
    assert (got[(b_cell, "P-partial-half")]["n"], got[(b_cell, "P-partial-half")]["x"]) == (2, 2)
    # no P-latent cell at a floor of 0.80; at 0.50 the three cells with pi >= 0.10 are absent: unevaluable
    assert res.detail["pi_min"] is None and "P-latent" not in res.detail
    res = R.kappa_se(pd.DataFrame(lines), SIZES, 0.8, pi_min=0.05, B=50)
    assert res.values[R.KAPPA_M] == "none" and res.outcomes[R.KAPPA_M] == ("evaluated", "")
    res = R.kappa_se(pd.DataFrame(lines), SIZES, 0.5, pi_min=0.1, B=50)
    assert res.outcomes[R.KAPPA_M][0] == res.outcome == "unevaluable"
    assert res.values == {R.KAPPA: "none", R.KAPPA_M: "none"}
    assert res.reason.count("no row in the table") == 8 and set(res.detail["P-latent"]["cells"]) == {
        "arm=E,rho=0,rel_x=0.5,rel_y=0.5,pi=0.1", "arm=E,rho=0,rel_x=0.5,rel_y=0.5,pi=0.25"}
    assert res.rows.loc[res.rows["clause"] == "entry", "status"].tolist() == ["unevaluable", "unevaluable"]
    # fewer than 2 values: the unit does not enter, and no unit is left
    res = R.kappa_se(pd.DataFrame(lines[:1] + lines[40:]), SIZES, 0.8, B=50)
    cell = row_of(res, "cell", "0.80", cid, R.RATIO)
    assert res.value == "none" and res.outcome == "evaluated" and cell["n"] == 1 and math.isnan(cell["upper"])
    assert cell["status"] == "does not enter (fewer than 2 assessable replicates)"
    assert row_of(res, "entry", "0.80", "", "")["note"] == "no unit enters"
    res = R.kappa_se(pd.DataFrame(lines), SIZES, "none", pi_min=0.05, m_assessable=True, B=50)
    assert res.values == {R.KAPPA: "none", R.KAPPA_M: "none"} and res.outcome == "evaluated" and len(res.rows) == 2


# ----------------------------------------------------------------------------- the chain and the files
def full_book(seed: int = 0, n: int = N) -> dict:
    """Clean rows of every cell with the bootstrap that a rule reads, with values for entry 12."""
    S = R.as_sizes(SIZES)
    g = np.random.default_rng(seed)
    units = list(FLOOR_UNITS) + [u for u in D.kappa_cells(0.1, S.e4) if u.arm == "G"] + list(D.m_latent_units())
    units += list(D.partial_units())
    b = book(units, n)
    for rs in b.values():
        for row in rs:
            row.update(se_0=0.05, z_hat=float(g.normal(0, 0.055)), se_boot=float(g.uniform(0.05, 0.06)),
                       eq_claim_a3=int(g.random() < 0.5))
    return b


def test_the_chain_the_outcome_file_and_the_tables(tmp_path):
    b = full_book()
    res = R.evaluate(frame(b), SIZES, B=200)
    assert list(res) == [10, 11, 12, 13] and [r.entry for r in res.values()] == [10, 11, 12, 13]
    assert [r.rule for r in res.values()] == ["assoc.reliability_floor_rule", "assoc.m_latent_rule",
                                             "assoc.kappa_se_rule", "assoc.partial_rule"]
    assert res[10].value == 0.1 and res[11].values == {R.PI_MIN: 0.05, R.M_ASSESSABLE: True} and res[13].value is True
    assert all(isinstance(res[12].values[k], float) and 1.0 < res[12].values[k] < 1.6 for k in (R.KAPPA, R.KAPPA_M))
    assert res[12].values[R.KAPPA] == round(res[12].values[R.KAPPA], 2) and all(r.evaluated for r in res.values())
    assert len(res[12].detail["P"]["cells"]) == 26 and len(res[12].detail["P-latent"]["cells"]) == 6
    # operating characteristics at the counts as run: probabilities that add up, on their streams
    law = res[10].oc
    at, none = law["P(floor = candidate | nominal)"], law["P(floor = 'none' | nominal)"][""]
    assert sum(at.values()) + none == pytest.approx(1)
    assert law["P(floor <= candidate | nominal)"]["0.15"] == pytest.approx(
        law["P(floor = candidate | nominal)"]["0.10"] + law["P(floor = candidate | nominal)"]["0.15"])
    assert set(law["P(candidate passes | nominal)"]) == {"0.10", "0.15", "0.25", "0.50", "0.80"}
    # at 0.80 the claim band is one unit of 60 replicates, which passes without a claim only
    assert law["P(candidate passes | nominal)"]["0.80"] <= stats.binom.pmf(0, N, 0.05) + 0.05
    oc = res[10].rows[res[10].rows["clause"] == "operating characteristic"]
    assert len(oc) == 5 + 5 + 2 + 1 and oc["note"].eq("stream switch.assoc_reliability_floor.oc.mcboot").all()
    assert oc["n"].eq(200).all() and oc["operating_characteristic"].between(0, 1).all()
    assert sum(res[11].oc["P(app.assoc_m_pi_min = prevalence | nominal)"].values()) == pytest.approx(
        res[11].oc["P(app.assoc_m_assessable | nominal)"][""])
    assert R.M_OC_MCBOOT == "switch.assoc_m_pi_min.oc.mcboot"
    assert R.PARTIAL_OC_MCBOOT == "switch.assoc_partial_testable.oc.mcboot"
    assert 0 <= res[13].oc["P(app.assoc_partial_testable | nominal)"]["0.10"] <= 1
    again = R.evaluate(R.Table(frame(b)), R.as_sizes(SIZES), B=200)
    assert all(again[k].values == res[k].values and again[k].oc == res[k].oc for k in res)
    # the outcome file
    path = R.write(res, tmp_path / "out" / "sim_assoc_switch_outcomes.csv", note="partial run")
    back = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(back.columns) == R.COLUMNS and len(back) == sum(len(r.rows) for r in res.values())
    assert back["note"].str.endswith("partial run").all() and set(back["outcome"]) == {"evaluated"}
    assert back.groupby("app_key")["value"].agg(set).to_dict() == {
        R.FLOOR: {"0.10"}, R.PI_MIN: {"0.05"}, R.M_ASSESSABLE: {"True"}, R.PARTIAL: {"True"},
        R.KAPPA: {f"{res[12].values[R.KAPPA]:.2f}"}, R.KAPPA_M: {f"{res[12].values[R.KAPPA_M]:.2f}"}}
    assert set(back["entry"]) == {"10", "11", "12", "13"} and set(back["pass"]) == {"", "pass"}
    assert set(back.loc[back["cell_id"].str.contains("arm=H"), "cell_id"].str[-3:]) == {":CL", ":LM"}
    assert not res[10].rows["note"].str.contains("partial run").any()                 # the results are not changed
    # the tables read back from files give the same values; an empty pair stays empty
    frame(b).to_csv(tmp_path / "sim_assoc_replicates.csv", index=False)
    R.switch_inputs(frame(b)).to_csv(tmp_path / "sim_assoc_switch_inputs.csv", index=False)
    inputs.rows(inputs.synthetic()).to_csv(tmp_path / "sim_assoc_structure.csv", index=False)
    tables = R.read_tables(tmp_path)
    assert set(tables) == {R.REPLICATES, R.SWITCH_INPUTS, R.STRUCTURE}
    assert set(tables[R.REPLICATES]["pair"]) == {"", "CL", "LM"}
    assert R.sizes_from_table(tables[R.STRUCTURE]).J_main == 5 and len(tables[R.SWITCH_INPUTS]) == 364
    read = R.evaluate(tables[R.REPLICATES], SIZES, B=200)
    assert all(read[k].values == res[k].values for k in res) and R.read_tables(tmp_path / "out") == {}
    text = frame(b).astype({"covered": bool, "eq_claim": bool}).astype(str)             # every column as text
    assert set(text["covered"]) == {"True"} and R.reliability_floor(text, oc=False).value == 0.1
    assert not R.reliability_floor(text, oc=False).detail["undecided"]


def test_none_false_and_unevaluable_pass_down_the_chain():
    b = full_book(n=20)
    mark(b, unit("arm=A,rho=0,rel_x=0.8,rel_y=0.8,omega=0"), 20, covered=0)             # a veto at every candidate
    res = R.evaluate(frame(b), SIZES, B=50)
    assert res[10].value == "none" and res[11].values == {R.PI_MIN: "none", R.M_ASSESSABLE: False}
    assert res[12].values == {R.KAPPA: "none", R.KAPPA_M: "none"} and res[13].value is False
    assert all(r.evaluated for r in res.values()) and [len(res[k].rows) for k in (11, 12, 13)] == [2, 2, 1]
    assert res[11].rows["note"].eq("the floor is 'none'").all() and res[10].oc != {}
    # a unit without rows: entry 10 keeps its protected value and reads 'unevaluable'; the later entries are
    # evaluated at that value and are 'unevaluable' too, each at its protected value
    b = full_book(n=20)
    gone = "arm=H,rho=0.2,rel=0.5:LM"
    del b[gone]
    res = R.evaluate(frame(b), SIZES, B=50)
    assert (res[10].value, res[10].outcome, res[10].protected) == ("none", "unevaluable", "none") and res[10].oc == {}
    assert res[10].reason == f"{gone} (P): no row in the table" == res[10].detail["missing"][0]
    head = res[10].rows[res[10].rows["clause"].isin(["entry", "candidate"])]
    assert head["status"].eq("unevaluable").all() and res[10].rows["outcome"].eq("unevaluable").all()
    assert res[10].detail["passes"][0.1] and row_of(res[10], "(v)", "0.10", gone)["note"] == "no row in the table"
    inherited = "evaluated at the protected value of entry 10, which is unevaluable"
    for k in (11, 12, 13):
        assert res[k].values == {key: R.PROTECTED[key] for key in R.ENTRY[k][1]}
        assert all(res[k].outcomes[key] == ("unevaluable", inherited) for key in R.ENTRY[k][1])
        assert (res[k].outcome, res[k].reason, res[k].detail["missing"]) == ("unevaluable", inherited, (inherited,))
        t = res[k].rows
        assert t["outcome"].eq("unevaluable").all() and t["reason"].eq(inherited).all()
        assert t.loc[t["clause"] == "entry", "status"].eq("unevaluable").all() and not res[k].evaluated
    assert (res[13].value, res[12].value) == (False, "none")
    # an arm-E unit without rows: entry 11 is unevaluable, and with it app.assoc_kappa_se_m; entry 10,
    # app.assoc_kappa_se and entry 13 are evaluated
    b = full_book(n=60)
    latent = next(u for u in D.m_latent_units(0.1) if u.cell.rho == 0)
    del b[latent.unit_id]
    res = R.evaluate(frame(b), SIZES, B=50)
    assert res[10].evaluated and res[10].value == 0.1 and res[13].evaluated and res[13].value is True
    assert res[11].outcome == "unevaluable" and res[11].values == {R.PI_MIN: "none", R.M_ASSESSABLE: False}
    assert res[12].outcomes[R.KAPPA][0] == "evaluated" and isinstance(res[12].values[R.KAPPA], float)
    assert res[12].values[R.KAPPA_M] == "none" and res[12].outcomes[R.KAPPA_M] == (
        "unevaluable", "evaluated at the protected value of entry 11, which is unevaluable")
    t = res[12].rows
    assert t.loc[t["app_key"] == R.KAPPA_M, "outcome"].eq("unevaluable").all()
    assert t.loc[t["app_key"] == R.KAPPA, "outcome"].eq("evaluated").all()
    assert t.loc[(t["app_key"] == R.KAPPA) & (t["clause"] == "entry"), "status"].eq("").all()
    # fewer replicates than the design R are noted, not refused
    assert "39 units with fewer replicates than their design R" in row_of(
        R.reliability_floor(frame(full_book(n=20)), oc=False), "entry", "", "", "")["note"]


# ----------------------------------------------------------------------------- operating characteristics
def test_floor_operating_characteristic_draws_rebuilt_as_tables(monkeypatch):
    monkeypatch.setattr(R, "OC_BLOCK", 4)               # two blocks: 4 draws, then 2
    b = book(FLOOR_UNITS)
    for u in FLOOR_UNITS[::3]:                          # some replicates assessable at the low candidates only
        mark(b, u, 20, rel_x=0.2)
        mark(b, u, 5, start=20, rel_x=0.05)
    table = frame(b)
    drawn = R.floor_oc_passes(table, B=6)
    assert drawn.shape == (6, 5) and np.array_equal(drawn, R.floor_oc_passes(table, B=6))
    rates = R.nominal_floor_rates()
    assert {v for v in rates.values()} == {(0.05, None), (0.05, 0.0), (0.05, 0.05)}
    assert sum(v[1] == 0.05 for v in rates.values()) == 6 and sum(v[1] == 0.0 for v in rates.values()) == 11
    rng = common.rng("switch.assoc_reliability_floor.oc.mcboot")
    draw = 0
    for d in (4, 2):
        events = {}
        for u in FLOOR_UNITS:                           # the documented order: unit by unit, non-coverage, then claims
            n = sum(row["rel_x"] >= 0.1 for row in b[u.unit_id])
            miss = rng.random((d, n)) < 0.05
            claim = rng.random((d, n)) < 0.05 if rates[u.unit_id][1] else np.zeros((d, n), dtype=bool)
            events[u.unit_id] = (miss, claim)
        for i in range(d):
            c = {uid: [dict(row) for row in rs] for uid, rs in b.items()}
            for uid, (miss, claim) in events.items():
                live = [row for row in c[uid] if row["rel_x"] >= 0.1]
                for row, e, q in zip(live, miss[i], claim[i]):
                    row.update(covered=int(not e), eq_claim=int(q))
            passes = R.reliability_floor(frame(c), oc=False).detail["passes"]
            assert [passes[r] for r in D.FLOOR_CANDIDATES] == drawn[draw].tolist()
            draw += 1
    law = R.floor_law(np.array([[0, 1, 1, 0, 0], [0, 0, 0, 0, 0], [1, 0, 1, 1, 1], [0, 0, 0, 1, 0]], dtype=bool))
    assert law["P(floor = candidate | nominal)"] == {"0.10": 0.25, "0.15": 0.25, "0.25": 0.0, "0.50": 0.25, "0.80": 0.0}
    assert law["P(floor <= candidate | nominal)"] == {"0.15": 0.5, "0.25": 0.5}
    assert law["P(floor = 'none' | nominal)"] == {"": 0.25}
    assert law["P(candidate passes | nominal)"] == {"0.10": 0.25, "0.15": 0.25, "0.25": 0.5, "0.50": 0.5, "0.80": 0.25}


def test_partial_operating_characteristic_against_an_exact_sum():
    """Entry 13 at a floor of 0.50: two units with n1 and n2 assessable replicates; P(testable) at non-coverage
    0.05 in both and a claim rate of 0.05 in the rho = 0.2 unit, summed over the binomial counts."""
    u0, u2 = D.partial_units(0.5)
    assert (u0.rho, u2.rho) == (0.0, 0.2)
    n1, n2, B = 350, 300, 4000
    b = {u0.unit_id: rows(u0.cell.cell_id, method=u0.method, n=n1) + rows(u0.cell.cell_id, method=u0.method, n=40,
                                                                           start=n1, rel=(0.4, 0.9)),
         u2.unit_id: rows(u2.cell.cell_id, method=u2.method, n=n2)}
    res = R.partial(frame(b), 0.5, B=B)
    got = res.oc["P(app.assoc_partial_testable | nominal)"]["0.50"]
    x_pool = I.max_passing_count(n1 + n2, 0.075)
    v1, v2 = I.min_vetoing_count(n1, 0.075), I.min_vetoing_count(n2, 0.075)
    p1, p2 = stats.binom.pmf(np.arange(n1 + 1), n1, 0.05), stats.binom.pmf(np.arange(n2 + 1), n2, 0.05)
    cover = sum(p1[i] * p2[j] for i in range(v1) for j in range(v2) if i + j <= x_pool)     # (i), (ii), the veto
    claim = stats.binom.cdf(min(I.max_passing_count(n2, 0.075), v2 - 1), n2, 0.05)
    exact = cover * claim
    assert 0.05 < exact < 0.95 and abs(got - exact) < 4 * math.sqrt(exact * (1 - exact) / B)
    line = res.rows[res.rows["clause"] == "operating characteristic"].iloc[0]
    assert line["note"] == "stream switch.assoc_partial_testable.oc.mcboot" and line["n"] == B
    assert res.value is True and res.detail["pools"][("i", NC)].n == n1 + n2
