"""Tests of the registry of the C1 simulation design cells (``sagmb.sim.cond.design``).

* the number of cells per scenario family and in all (463), with the counts that the design keys print;
* cell ids unique within a family, dataset labels unique over the study, and the ids and labels that the key
  texts print, character by character;
* the cells of the three switching rules against the counts of the keys and against the enumeration of
  ``sagmb.sim.design_thresholds``, written separately from the same keys;
* replicate ranges, classes and roles of rows worked out by hand from the key texts;
* the cell sets of the methods of ``sim.cond_methods`` and the number of replicate datasets.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_cond_design.py``
"""
from __future__ import annotations

from collections import Counter

import pytest

from sagmb.common import PRESPECIFIED
from sagmb.sim import design_thresholds as DT
from sagmb.sim.cond import design as D

SIM = PRESPECIFIED["sim"]
COUNTS = {"s0": 228, "s1": 15, "s2": 3, "s2b": 12, "s3": 82, "s4a": 2, "s4b": 4, "s5": 3, "s6": 8, "comp": 2,
          "run": 12, "misspec": 8, "dvar": 84}
DATASETS = {"s0": 498_000, "s1": 39_000, "s2": 3_000, "s2b": 6_000, "s3": 43_000, "s4a": 400, "s4b": 4_200,
            "s5": 3_000, "s6": 4_000, "comp": 2_000, "run": 12_000, "misspec": 8_000, "dvar": 168_000}
REF = "J=16,nbar=200,tau=0.05,rho0=0.3,pair=median"       # a named scale-L cell of S0 that every method reads


def rows(scenario: str, cell_id: str) -> dict:
    return {(x.method, x.scale, x.analysis): (x.n, x.cls) for x in D.cell(scenario, cell_id).rows}


# ----------------------------------------------------------------------------- cells
def test_cell_counts_per_family_and_in_all():
    assert {s: len(D.cells(s)) for s in D.SCENARIOS} == COUNTS
    assert len(D.cells()) == sum(COUNTS.values()) == 463
    printed = (("cond_s0", "228 cells"), ("cond_s1", "15 cells"), ("cond_s2", "3 cells"), ("cond_s2b", "12 cells"),
               ("cond_s6", "8 cells"), ("cond_compositional", "2 cells"), ("cond_run", "12 cells"),
               ("cond_dvar", "84 cells"), ("cond_misspec", "4 cells per arm"), ("cond_s3", "the 72 cells"))
    assert all(phrase in SIM[key] for key, phrase in printed)
    assert Counter(c.value("arm") for c in D.cells("s3")) == {"full": 72, "half": 6, "boundary": 4}
    assert Counter(c.value("arm") for c in D.cells("misspec")) == {"zip": 4, "gamma": 4}
    assert Counter(c.R for c in D.cells("s0")) == {3000: 150, 1000: 18, 500: 60}       # (a)+(b); J = 6; J = 24, 0.20
    assert set(D.KEYS) == set(D.TABLES) and all(k.split(".")[1] in SIM for k in D.KEYS.values())


def test_ids_unique_in_a_family_and_labels_unique_over_the_study():
    for s in D.SCENARIOS:
        assert len({c.cell_id for c in D.cells(s)}) == COUNTS[s]
    no_token = ("s3", "s5", "misspec")                    # ids that begin with 'arm=' drop the scenario token
    for c in D.cells():
        assert c.cell_id.startswith("arm=") == (c.scenario in no_token)
        assert c.stem == "sim.cond." + (c.cell_id if c.scenario in no_token else f"{c.scenario}.{c.cell_id}")
        assert all(c.label(r) == f"{c.stem}.rep{r:04d}" for r in (0, 1, c.R // 2, c.R - 1))
    # every label of the study in the form checked above, then the labels of 11 families as the helper writes them
    stems = [(c.stem, c.R) for c in D.cells()]
    assert len({f"{stem}.rep{r:04d}" for stem, R in stems for r in range(R)}) == D.n_datasets() == 790_600
    small = [c for c in D.cells() if c.scenario not in ("s0", "dvar")]
    assert len({c.label(r) for c in small for r in range(c.R)}) == sum(c.R for c in small) == 124_600
    arms = [{c.value("arm") for c in D.cells(s)} for s in no_token]
    assert sum(map(len, arms)) == len(set.union(*arms)) == 8          # full ... gamma are distinct


def test_ids_and_labels_that_the_keys_print():
    assert D.cell("s5", "arm=null").label(17) == "sim.cond.arm=null.rep0017"
    assert "sim.cond.arm=null.rep0017" in SIM["cond_generator"] and "sim.cond.arm=null.rep0017" in SIM["streams"]
    printed = (("s0", "J=8,nbar=200,tau=0.05,rho0=0.3,pair=median", "cond_metrics"),
               ("s1", "factor=i,rho0=0.3", "cond_metrics"), ("s1", "factor=ii,rho0=0.3", "cond_metrics"),
               ("s2", "Delta_mix=1.0", "cond_metrics"), ("s2b", "Delta_sub=1.0,rho0=0,s_pi=1.0", "streams"),
               ("s6", "Delta_ab=1.0,arm=with,rho0=0", "cond_metrics"),
               ("s6", "Delta_ab=1.0,arm=without,rho0=0", "cond_metrics"), ("comp", "rho0=0.3", "cond_metrics"),
               ("s5", "arm=null", "cond_s5"), ("s5", "arm=alt", "cond_s5"), ("s5", "arm=lung", "cond_s5"))
    for scenario, cell_id, key in printed:
        assert cell_id in SIM[key] and D.cell(scenario, cell_id).cell_id == cell_id
    labels = (("s0", REF, 0, "sim.cond.s0.J=16,nbar=200,tau=0.05,rho0=0.3,pair=median.rep0000"),
              ("s0", "J=5,nbar=200,tau=0.1,rho0=0.3,pair=low", 2999,
               "sim.cond.s0.J=5,nbar=200,tau=0.1,rho0=0.3,pair=low.rep2999"),
              ("s0", "J=24,nbar=800,tau=0.2,rho0=0,pair=median", 499,
               "sim.cond.s0.J=24,nbar=800,tau=0.2,rho0=0,pair=median.rep0499"),
              ("s1", "factor=baseline,rho0=0.6", 5, "sim.cond.s1.factor=baseline,rho0=0.6.rep0005"),
              ("s3", "arm=boundary,delta_1=0.1,J=8,nbar=200,tau=0.05", 999,
               "sim.cond.arm=boundary,delta_1=0.1,J=8,nbar=200,tau=0.05.rep0999"),
              ("s3", "arm=full,delta_1=0.2,J=16,nbar=800,tau=0.05", 0,
               "sim.cond.arm=full,delta_1=0.2,J=16,nbar=800,tau=0.05.rep0000"),
              ("s3", "arm=half,delta_1=0.3,J=8,nbar=200,tau=0.05", 1,
               "sim.cond.arm=half,delta_1=0.3,J=8,nbar=200,tau=0.05.rep0001"),
              ("s4a", "A", 199, "sim.cond.s4a.A.rep0199"), ("s4b", "T0", 1999, "sim.cond.s4b.T0.rep1999"),
              ("s6", "Delta_ab=0,arm=without,rho0=0.3", 12, "sim.cond.s6.Delta_ab=0,arm=without,rho0=0.3.rep0012"),
              ("run", "J=8,nbar=200,tau_run=0.02", 3, "sim.cond.run.J=8,nbar=200,tau_run=0.02.rep0003"),
              ("misspec", "arm=zip,J=8,rho0=0", 0, "sim.cond.arm=zip,J=8,rho0=0.rep0000"),
              ("dvar", "n=50,pair=0.05_0.5,rho=0.3", 1999, "sim.cond.dvar.n=50,pair=0.05_0.5,rho=0.3.rep1999"),
              ("dvar", "n=500,pair=0.9_0.9,rho=0", 7, "sim.cond.dvar.n=500,pair=0.9_0.9,rho=0.rep0007"))
    for scenario, cell_id, r, label in labels:
        assert D.cell(scenario, cell_id).label(r) == label
    assert "0.05_0.5" in SIM["cond_dvar"] and "sim.cond.dvar.<cell id>.mcboot" in SIM["cond_dvar"]
    assert D.cell("dvar", "n=50,pair=0.05_0.5,rho=0.3").mcboot() == "sim.cond.dvar.n=50,pair=0.05_0.5,rho=0.3.mcboot"
    assert D.cell("s5", "arm=null").stream(17, "cwb") == "sim.cond.arm=null.rep0017.cwb"
    assert max(c.R for c in D.cells()) - 1 == 2999 and D.WIDTH == len("2999")


def test_values_and_lookups():
    c = D.cell("s0", "J=4,nbar=50,tau=0,rho0=0,pair=median")
    assert [type(v) for _, v in c.factors] == [int, int, int, int, str]         # 0 is typed 0, never 0.0
    assert D.cell("s1", "factor=iv,rho0=0").value("J") == 16 and D.cells("s3")[0].value("rho0") == 0.3
    assert D.cells("comp")[0].key == "sim.cond_compositional" and D.cells("s0")[0].fixed == ()
    assert D.dvar_detections(D.cell("dvar", "n=50,pair=0.05_0.5,rho=0.3")) == (0.05, 0.5)
    assert D.dvar_detections(D.cell("dvar", "n=50,pair=low,rho=0")) is None
    assert len({c.value("pair") for c in D.cells("dvar")}) == 7
    for bad in (("s0", "J=4,nbar=800,tau=0,rho0=0,pair=low"), ("s0", "J=6,nbar=50,tau=0,rho0=0,pair=low"),
                ("s0", "J=4,nbar=50,tau=0.10,rho0=0,pair=median"), ("s5", "T0")):
        with pytest.raises(KeyError):
            D.cell(*bad)
    with pytest.raises(KeyError):
        c.value("Delta_mix")
    with pytest.raises(KeyError):                         # two M2-O rows: the analysis must be given
        D.cell("s6", "Delta_ab=1.0,arm=with,rho0=0").row("M2-O")
    assert D.plan(c) is c.rows and D.cell("s6", "Delta_ab=1.0,arm=with,rho0=0").row("M2-O", analysis="oracle").n == 500


# ----------------------------------------------------------------------------- switching rules
def test_j_min_rungs_and_checks():
    assert "the 150 rule and check cells" in SIM["cond_s0"] and "(30 cells per J)" in SIM["cond_s0"]
    assert len(D.rule_cells(D.J_MIN)) == 150
    assert len(D.rule_cells(D.J_MIN, "rung")) == 90 and len(D.rule_cells(D.J_MIN, "check")) == 60
    for J in (4, 5, 8, 12, 16):
        got = D.j_min_cells(J)
        assert {c.cell_id for c in got} == {c["cell"] for c in DT.check_cells(J)} and len(got) == 30
        role = D.Role(D.J_MIN, "rung" if J in D.J_MIN_RUNGS else "check")
        assert all(c.row("M2-O") == D.Row("M2-O", "O", 3000, "D", (role,)) for c in got)
        assert Counter((c.value("pair"), c.value("nbar")) for c in got) == \
            {("median", 50): 6, ("median", 200): 6, ("median", 800): 6, ("low", 50): 6, ("low", 200): 6}
    assert D.j_min_cells(6) == () and list(D.J_MIN_RUNGS.items()) == [(4, 5), (8, 8), (12, 12)]


def test_scale_l_named_and_veto_cells():
    named, veto = D.rule_cells(D.L_SCALE, "named"), D.rule_cells(D.L_SCALE, "veto")
    assert {(c.scenario, c.cell_id) for c in named} == \
        {(c["design"].replace("sim.cond_", ""), c["cell"]) for c in DT.named_cells()}
    assert {c.cell_id for c in veto} == {c["cell"] for c in DT.veto_cells()}
    assert Counter(c.scenario for c in named) == {"s0": 12, "s1": 12} and len(veto) == 42
    assert sum(c.row("M2-L").cls == "D" for c in D.cells("s0")) == 54          # 12 named + 42 veto
    assert all(c.row("M2-L") == D.Row("M2-L", "L", 3000, "D", (D.Role(D.L_SCALE, "named"),)) for c in named)
    assert all(c.row("M2-L") == D.Row("M2-L", "L", 500, "D", (D.Role(D.L_SCALE, "veto"),)) for c in veto)
    assert all(c.value("J") == 16 and c.value("pair") == "median" for c in named)
    assert Counter(c.value("J") for c in veto) == {8: 18, 12: 18, 16: 6}
    assert {c.value("factor") for c in named if c.scenario == "s1"} == {"i", "ii", "iii", "baseline"}
    assert all(c.row("M2-L").cls == "P" and c.row("M2-L").n == 500 for c in D.j_min_cells(5))    # descriptive


def test_fdr_claim_cells():
    named = D.rule_cells(D.FDR_CLAIM, "named")
    assert [(c.scenario, c.cell_id, c.R) for c in named] == \
        [("s4b", "T0", 2000), ("s4b", "T1", 2000), ("s4b", "T2", 100), ("s4b", "T3", 100), ("s5", "arm=null", 2000)]
    assert [c.cell_id for c in D.rule_cells(D.FDR_CLAIM, "veto")] == ["arm=null"]
    assert all(x.method == "M2-O" and x.n == c.R and x.cls == "D" for c, x in D.rule_rows(D.FDR_CLAIM))
    assert len(D.rule_rows(D.FDR_CLAIM)) == 5 and sum(len(D.rule_rows(rule)) for rule in D.RULES) == 221


# ----------------------------------------------------------------------------- analysis plan
def test_rows_by_hand():
    every = {(m, "O", ""): (3000, "C") for m in ("M0", "M0b", "PB1", "HKSJ", "M3")}
    assert rows("s0", REF) == {("M2-O", "O", ""): (3000, "D"), ("M2-D", "D", ""): (500, "P"),
                               ("M2-L", "L", ""): (3000, "D"), ("CWB", "O", ""): (1000, "C"),
                               ("M1", "O", ""): (1000, "C"), ("memento", "raw", ""): (500, "P"), **every}
    c = D.cell("s0", REF)
    assert [len(c.rows_at(r)) for r in (0, 499, 500, 999, 1000, 2999)] == [11, 11, 9, 9, 7, 7]
    assert {x.method for x in c.rows_at(500)} == set(D.METHODS) - {"M2-D", "M2-L2", "memento"}
    assert c.row("M2-D").replicates == range(500) and c.row("M2-O").roles == (D.Role(D.J_MIN, "check"),)
    # tau = 0.20 at J = 8: R = 500, so M1 and CWB run on all 500 (class P); memento has no tau = 0.20 cell
    low = {(m, "O", ""): (500, "P") for m in ("M2-O", "M0", "M0b", "PB1", "HKSJ", "M3", "CWB", "M1")}
    assert rows("s0", "J=8,nbar=200,tau=0.2,rho0=0.3,pair=median") == \
        {("M2-D", "D", ""): (500, "P"), ("M2-L", "L", ""): (500, "P"), **low}
    # J = 6: class C on scale O at R = 1,000, scales D and L on the first 500; a low-pair veto cell at J = 12
    six = rows("s0", "J=6,nbar=50,tau=0,rho0=0,pair=median")
    assert six[("M2-O", "O", "")] == (1000, "C") and six[("M2-L", "L", "")] == (500, "P") and len(six) == 9
    assert D.cell("s0", "J=6,nbar=50,tau=0.2,rho0=0,pair=median").row("M2-O").cls == "P"
    veto = rows("s0", "J=12,nbar=200,tau=0.1,rho0=0,pair=low")
    assert veto[("M2-O", "O", "")] == (3000, "D") and veto[("M2-L", "L", "")] == (500, "D") and len(veto) == 9
    assert rows("s0", "J=12,nbar=50,tau=0.1,rho0=0,pair=low")[("M2-L", "L", "")] == (500, "P")
    # S1: L and L2 at 3,000, O and D on the first 1,000; factor (iv) at 1,000 on every scale, not a named cell
    assert rows("s1", "factor=ii,rho0=0.3") == \
        {("M2-O", "O", ""): (1000, "C"), ("M2-D", "D", ""): (1000, "C"), ("M2-L", "L", ""): (3000, "D"),
         ("M2-L2", "L2", ""): (3000, "C"), ("M0b", "O", ""): (1000, "C"), ("CWB", "O", ""): (1000, "C"),
         ("memento", "raw", ""): (500, "P")}
    four = D.cell("s1", "factor=iv,rho0=0.6")
    assert four.R == 1000 and four.row("M2-L") == D.Row("M2-L", "L", 1000, "C") and four.row("M2-L2").n == 1000
    # S3 and S5
    assert rows("s3", "arm=boundary,delta_1=0.1,J=5,nbar=200,tau=0.05") == \
        {("M2-O", "O", ""): (1000, "C"), ("M2-L", "L", ""): (1000, "C")}
    assert rows("s3", "arm=full,delta_1=0.05,J=4,nbar=50,tau=0.1") == \
        {("M2-O", "O", ""): (500, "P"), ("M2-L", "L", ""): (500, "P")}
    null = D.cell("s5", "arm=null")
    assert null.row("M2-O").roles == (D.Role(D.FDR_CLAIM, "named"), D.Role(D.FDR_CLAIM, "veto"))
    assert (null.row("CWB").n, null.row("memento").n, null.row("M0b").n, null.row("M2-L").n) == \
        (1000, 500, 2000, 2000)
    assert rows("s5", "arm=alt") == {(m, s, ""): (500, "P") for m, s in
                                     (("M2-O", "O"), ("M2-L", "L"), ("M0", "O"), ("M0b", "O"), ("CWB", "O"))}
    assert set(rows("s5", "arm=lung")) == {("M2-O", "O", ""), (D.REPLICATION, "O", ""), ("CWB", "O", "")}
    # two analyses per replicate in the compositional arm and in S6
    comp = rows("comp", "rho0=0.3")
    assert len(comp) == 8 and comp[("M2-O", "O", "lib_all")] == comp[("M0b", "O", "lib_nondom")] == (1000, "C")
    assert set(rows("s6", "Delta_ab=1.0,arm=with,rho0=0")) == {("M2-O", "O", "cluster"), ("M2-O", "O", "oracle")}
    assert set(rows("run", "J=8,nbar=200,tau_run=0")) == {("M0b", "O", ""), ("M2-O", "O", ""), (D.RUN_SPLIT, "O", "")}
    assert rows("dvar", "n=100,pair=median,rho=0.6") == {(D.DVAR, s, ""): (2000, "P") for s in "ODL"}


def test_row_invariants():
    for c in D.cells():
        assert max(x.n for x in c.rows) == c.R and min(x.n for x in c.rows) >= 1
        assert len({(x.method, x.scale, x.analysis) for x in c.rows}) == len(c.rows)
        assert len({k for k, _ in c.factors + c.fixed}) == len(c.factors) + len(c.fixed)   # value() is unambiguous
        for x in c.rows:
            assert (x.cls == "D") == bool(x.roles) and x.cls in "DCP"
            assert x.n >= {"D": 100, "C": 1000, "P": 200}[x.cls]      # the floors of sim.replicate_policy
    stated = {"s2": "C", "s2b": "P", "s4a": "P", "s6": "P", "comp": "C", "run": "C", "misspec": "C", "dvar": "P"}
    for s, cls in stated.items():                         # keys that give one class to the whole scenario
        assert {x.cls for c in D.cells(s) for x in c.rows} == {cls} and f"class {cls}" in SIM[D.KEYS[s][4:]]


def test_method_cell_sets():
    has = {m: [c for c in D.cells() if any(x.method == m for x in c.rows)] for m in D.METHODS}
    assert {c.cell_id for c in has["M1"]} == \
        {f"J={J},nbar=200,tau={t},rho0=0.3,pair=median" for J in (8, 16) for t in ("0", "0.05", "0.1", "0.2")}
    assert Counter(c.scenario for c in has["memento"]) == {"s0": 12, "s1": 15, "s5": 1}
    assert all(c.value("tau") <= 0.10 and c.value("J") in (8, 16) for c in has["memento"] if c.scenario == "s0")
    assert sum(c.row("memento").n for c in has["memento"]) == 14_000      # 28 cells x 500 replicates
    assert Counter(c.scenario for c in has["CWB"]) == {"s0": 228, "s1": 15, "s5": 3}
    assert all(c.row("CWB").n == min(1000, c.R) for c in has["CWB"])
    assert {c.scenario for c in has["M2-L2"]} == {"s1"}
    assert all({c.scenario for c in has[m]} == {"s0"} for m in ("PB1", "HKSJ", "M3", "M1"))
    assert {c.scenario for c in has["M0"]} == {"s0", "s2", "s5"}
    assert {c.scenario for c in has["M0b"]} == {"s0", "s1", "s2", "s2b", "s5", "comp", "run"}
    assert {x.scale for c in D.cells() for x in c.rows} == {"O", "D", "L", "L2", D.RAW}


# ----------------------------------------------------------------------------- datasets and sequencing
def test_number_of_replicate_datasets():
    assert {s: D.n_datasets(s) for s in D.SCENARIOS} == DATASETS
    assert D.n_datasets() == sum(DATASETS.values()) == 790_600


def test_sequencing_steps():
    assert D.STEP_1 + D.STEP_3 == tuple(s for s in D.SCENARIOS if s not in D.STEP_3) + D.STEP_3
    assert [c for c in D.cells() if D.needs_j_star(c)] == list(D.step_cells(3))
    assert {c.scenario for c in D.step_cells(3)} == {"s4b", "s5"} and len(D.step_cells(3)) == 7
    assert len(D.step_cells(1)) == 456 and set(D.step_cells(1)) | set(D.step_cells(3)) == set(D.cells())
