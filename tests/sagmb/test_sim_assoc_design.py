"""Tests of the design registry of the C4 simulation (``sagmb.sim.assoc.design``).

* the counts that ``sim.assoc_grid`` prints, against an enumeration of the boot cells written out by hand;
* R, classes and generator constants of every arm, with the arm-E raise of decision row ``sim_cap_02``;
* the ids and labels that the key texts print, character by character; unique ids and labels; every label of
  the simulation grammar read back by ``labels.parse``;
* arm G as a function of the sizes |E4(J)|;
* the methods of each arm and the rows with the bootstrap;
* the units of register entries 10 to 13 against the unit lists of ``sagmb.sim.c4_model`` (written separately
  from the same keys), and the pools of entry 10 against the masks of its model draws;
* the cost projection against the formula written out with hand counts.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_assoc_design.py``
"""
from __future__ import annotations

import dataclasses
from collections import Counter

import pytest

from sagmb import common, decisions_f1
from sagmb.common import PRESPECIFIED
from sagmb.sim import c4_model as M
from sagmb.sim import labels as L
from sagmb.sim.assoc import design as D

SIM, ASSOC = PRESPECIFIED["sim"], PRESPECIFIED["assoc"]
GRID = SIM["assoc_grid"]
E4 = {5: 5000, 8: 5000, 12: 5000, 16: 5000}             # the planning size at every J
EX_A = "arm=A,rho=0.2,rel_x=0.1,rel_y=0.8,omega=0"       # the two example ids of the key
EX_E = "arm=E,rho=0,rel_x=0.25,rel_y=0.8,pi=0.05"
EQUAL5 = [(x, x) for x in (0.10, 0.15, 0.25, 0.50, 0.80)]
MIXED3 = [(0.10, 0.80), (0.15, 0.80), (0.25, 0.80)]


def model_tuple(u: D.Unit) -> tuple:
    """A unit as ``c4_model.FloorUnit`` writes it."""
    return (u.arm + u.pair, u.cell.rel_x, u.cell.rel_y, u.rho, u.cell.omega, u.R)


# ----------------------------------------------------------------------------- cells
def test_cell_counts_of_the_key():
    assert len(D.cells()) == 120 and len(D.cells(E4)) == 129
    assert Counter(c.arm for c in D.cells(E4)) == dict(A=80, B=4, C=4, D=6, E=18, F=4, G=9, H=4)
    n = D.counts(E4)
    assert (n["cells"], n["boot_cells"], n["replicates"]) == (129, 62, 81_300)
    assert (n["boot_replicates"], n["boot_runs"]) == (47_800, 57_800)   # a_cell = 2 in arms B and H: two runs
    assert {a: v[1] for a, v in n["by_arm"].items()} == dict(A=27, B=4, C=2, D=0, E=12, F=4, G=9, H=4)
    assert D.counts()["cells"] == 120 and D.counts()["boot_cells"] == 53
    for phrase in ("= 80 cells", "Boot (27 cells)", "the 19 boot cells", "the other 8 boot cells",
                   "the 53 point-only cells", "= 18 cells", "12 cells, R = 700", "at most 9 cells",
                   "at most 129 cells, at most 62 with the bootstrap"):
        assert phrase in GRID
    # arm A: the boot cells written out as the key lists them
    boot = {(rho, p, 0) for rho in (0, 0.2) for p in EQUAL5 + MIXED3} | {(0.5, p, 0) for p in EQUAL5}
    boot |= {(rho, (x, x), 0.3) for rho in (0, 0.2) for x in (0.10, 0.25, 0.50)}
    a = D.cells(arm="A")
    assert {(c.rho, (c.rel_x, c.rel_y), c.omega) for c in a if c.boot} == boot and len(boot) == 27
    assert Counter(c.R for c in a if c.boot) == {1000: 19, 500: 8}
    assert all((c.R == 1000) == (c.level <= 0.25) for c in a if c.boot)
    assert Counter(c.R for c in a if not c.boot) == {500: 53}
    assert len({(c.rho, c.rel_x, c.rel_y, c.omega) for c in a}) == 80 == 5 * 8 * 2


def test_replicates_classes_and_constants_per_arm():
    by = {c.cell_id: c for c in D.cells(E4)}
    R = {a: Counter((c.level, c.boot, c.R) for c in D.cells(E4, arm=a)) for a in "BCDEFGH"}
    assert R["B"] == {(0.25, True, 2500): 2, (0.5, True, 1000): 2}
    assert R["C"] == {(0.25, True, 500): 1, (0.5, True, 500): 1, (0.25, False, 500): 1, (0.5, False, 500): 1}
    assert R["D"] == {(0.25, False, 500): 3, (0.5, False, 500): 3}
    assert R["E"] == {(0.25, True, 750): 6, (0.5, True, 750): 6, (0.25, False, 500): 3, (0.5, False, 500): 3}
    assert R["F"] == {(0.25, True, 1000): 2, (0.5, True, 500): 2} == R["H"]
    assert R["G"] == {(0.25, True, 200): 3, (0.5, True, 200): 3, (0.1, True, 200): 3}
    assert all(c.boot == (c.rho == 0.2) for c in D.cells(arm="C"))
    assert all(c.boot == (c.rho != 0.5) for c in D.cells(arm="E"))
    # the arm-E raise: the key states 700, the public decision row sim_cap_02 sets 750
    row = [x for x in decisions_f1.rows() if x["id"] == "sim_cap_02"]
    assert len(row) == 1 and "run at R = 750 in place of 700" in row[0]["item"] and row[0]["date"] == "2026-11-20"
    assert (D.R_E_BOOT, D.R_E_BOOT_KEY) == (750, 700) and "The 6 point-only arm-E cells keep R = 500" in row[0]["item"]
    # classes: D for the boot cells of every arm but C
    assert all(c.cls == ("D" if c.boot and c.arm != "C" else "P") for c in by.values())
    assert Counter(c.cls for c in by.values()) == {"D": 60, "P": 69}
    # generator constants
    for c in by.values():
        assert c.shares == ((0.4, 0.2, 0.4) if c.arm == "F" else (0.2, 0.1, 0.7)) and sum(c.shares) == pytest.approx(1)
        assert c.delta == (0.3 if c.arm == "B" else 0) and c.psi == (0.3 if c.arm == "D" else 0)
        assert (c.pi is None) == (c.arm != "E") and (c.omega == 0 or c.arm == "A")
        assert c.pairs == (("CL", "LM") if c.arm == "H" else ("",))
        assert c.main == (c.arm != "G") and c.structure == (c.J if c.arm == "G" else 5)
        assert c.estimator == ("P-latent" if c.arm == "E" else "P")
        assert c.a_cell == {"B": 2, "H": 2, "E": 0.75}.get(c.arm, 1)       # arm G: 1 at equal sizes
    assert Counter(c.pi for c in D.cells(arm="E")) == {0.05: 6, 0.1: 6, 0.25: 6}
    assert {(c.rho, c.rel_x, c.rel_y) for c in D.cells(arm="H")} == {(r, x, x) for r in (0, 0.2) for x in (0.25, 0.5)}
    assert by[EX_A].value("omega") == 0 and by[EX_E].value("pi") == 0.05
    with pytest.raises(KeyError):
        by[EX_A].value("pi")


def test_arm_g_follows_the_sizes():
    assert D.arm_g_structures(E4) == (8, 12, 16)
    assert D.arm_g_structures({5: 9000, 8: 199, 12: 200, 16: 8000}) == (12, 16)
    assert D.arm_g_structures(E4, J_main=12) == (5, 8, 16)
    sizes = {5: 6000, 8: 5900, 12: 5200, 16: 150}
    g = D.cells(sizes, arm="G")
    assert [c.cell_id for c in g] == [f"arm=G,rho=0,rel_x={x},rel_y={y},J={J}"
                                      for x, y in ((0.25, 0.25), (0.5, 0.5), (0.1, 0.8)) for J in (8, 12)]
    assert all(c.a_cell == sizes[c.J] / 6000 and c.structure == c.J and c.R == 200 and c.boot for c in g)
    assert len(D.cells(sizes)) == 126 and D.counts(sizes)["boot_cells"] == 59
    assert all(c.structure == 8 for c in D.cells(E4, J_main=8) if c.arm != "G")
    assert {c.J for c in D.cells(E4, J_main=8, arm="G")} == {5, 12, 16}
    # the other arms do not depend on the sizes
    assert [c for c in D.cells(sizes) if c.arm != "G"] == list(D.cells())
    assert D.cell("arm=G,rho=0,rel_x=0.1,rel_y=0.8,J=12", sizes).level == 0.1
    for bad in ("arm=G,rho=0,rel_x=0.1,rel_y=0.8,J=16", "arm=A,rho=0.0,rel_x=0.1,rel_y=0.8,omega=0"):
        with pytest.raises(KeyError):
            D.cell(bad, sizes)
    with pytest.raises(KeyError):
        D.cell("arm=G,rho=0,rel_x=0.1,rel_y=0.8,J=12")                   # arm G needs the sizes
    with pytest.raises(ValueError):
        D.cells({5: 5000, 8: 5000})
    with pytest.raises(ValueError):
        D.cells(E4, J_main=6)
    # the main structure: J*, or 5 when |E4(J*)| < 500 (sim.assoc_structure)
    assert D.main_structure(16, {5: 9000, 16: 499}) == 5 and D.main_structure(16, {5: 9000, 16: 500}) == 16
    assert D.main_structure(5, E4) == 5 == D.J_MAIN
    assert "with |E4(J)| >= 200" in SIM["assoc_structure"] and "If |E4(J*)| < 500" in SIM["assoc_structure"]


# ----------------------------------------------------------------------------- ids and labels
def test_ids_and_labels_of_the_key_examples():
    assert EX_A in GRID and EX_E in GRID and EX_A in SIM["streams"]
    a, e = D.cell(EX_A), D.cell(EX_E)
    assert (a.arm, a.rho, a.rel_x, a.rel_y, a.omega, a.boot, a.R) == ("A", 0.2, 0.1, 0.8, 0.0, True, 1000)
    assert (e.arm, e.rho, e.rel_x, e.rel_y, e.pi, e.boot, e.R) == ("E", 0.0, 0.25, 0.8, 0.05, True, 750)
    d = D.dataset_label(a, 17)
    assert d == "sim.assoc.arm=A,rho=0.2,rel_x=0.1,rel_y=0.8,omega=0.rep0017" and d in SIM["streams"]
    assert a.label == "sim.assoc." + EX_A and D.dataset_label(e, 749) == f"sim.assoc.{EX_E}.rep0749"
    assert D.split_label(d, 7) == d + ".split.r07" and D.boot_label(d, 12) == d + ".boot.b012"
    assert D.split_labels(d)[-1] == d + ".split.r49" and D.boot_labels(d)[-1] == d + ".boot.b499"
    assert len(D.split_labels(d)) == 50 and len(D.boot_labels(d)) == 500 and D.n3_label(d) == d + ".N3"
    assert D.mcboot_label(a) == a.label + ".mcboot" and D.mcboot_label(a, "bias") == a.label + ".mcboot.bias"
    for bad in (lambda: D.split_label(d, 50), lambda: D.boot_label(d, 500), lambda: D.split_label(d, -1),
                lambda: D.dataset_label(a, 10_000)):
        with pytest.raises(ValueError):
            bad()
    # the timing cell and the cell of the quantity 'orth_rate' are cells of the grid
    t = D.timing_cell()
    assert (t.arm, t.rho, t.rel_x, t.rel_y, t.omega, t.boot) == ("A", 0, 0.25, 0.25, 0, True)
    assert "5 timing-only datasets of the arm-A boot cell (rho = 0, (0.25, 0.25), omega = 0" in GRID
    assert D.timing_label(t, 4) == "sim.assoc.arm=A,rho=0,rel_x=0.25,rel_y=0.25,omega=0.timing4" and D.N_TIMING == 5
    orth = "arm=A,rho=0.2,rel_x=0.25,rel_y=0.25,omega=0"
    assert f"in the cell '{orth}'" in SIM["assoc_metrics"] and D.cell(orth).R == 1000
    # arm-H calibration and truth streams (sim.assoc_dgp), values as in the cell ids
    dgp = SIM["assoc_dgp"]
    for template in ("sim.assoc.H.calib.rel=<rel>", "sim.assoc.H.calib.rho=<rho>,rel=<rel>", "sim.assoc.H.truth"):
        assert template in dgp
    assert D.h_calib_label(0.25) == "sim.assoc.H.calib.rel=0.25"
    assert D.h_calib_label(0.50) == "sim.assoc.H.calib.rel=0.5"
    assert D.h_calib_label(0.25, 0.0) == "sim.assoc.H.calib.rho=0,rel=0.25" == D.h_calib_label(0.25, 0)
    assert D.h_calib_label(0.5, 0.2) == "sim.assoc.H.calib.rho=0.2,rel=0.5" and D.H_TRUTH == "sim.assoc.H.truth"
    assert {D.h_calib_label(c.rel_x, c.rho) for c in D.cells(arm="H")} == {
        f"sim.assoc.H.calib.{c.cell_id[len('arm=H,'):]}" for c in D.cells(arm="H")}
    for rel, rho in ((0.1, None), (0.25, 0.5)):
        with pytest.raises(ValueError):
            D.h_calib_label(rel, rho)


def test_ids_and_labels_are_unique_and_parse():
    cs = D.cells(E4)
    assert len({c.cell_id for c in cs}) == 129 == len({c.label for c in cs})
    data = [D.dataset_label(c, r) for c in cs for r in range(c.R)]
    assert len(set(data)) == 81_300
    for c in cs:
        assert L.parse_cell_id(c.cell_id) == c.factors and c.factors[0] == ("arm", c.arm)
        last = {"A": ["omega"], "E": ["pi"], "G": ["J"]}.get(c.arm, [])
        assert [k for k, _ in c.factors[1:]] == (["rho", "rel"] if c.arm == "H" else ["rho", "rel_x", "rel_y"] + last)
        assert all(isinstance(v, int) == (v == 0 or k == "J") for k, v in c.factors[1:])    # 0 is typed as an integer
        d, t = D.dataset_label(c, c.R - 1), D.timing_label(c, 3)
        p = L.parse(d)
        assert (p.component, p.scenario, p.cell, p.kind, p.r, p.width, p.suffix) == ("assoc", None, c.cell_id, "rep",
                                                                                    c.R - 1, 4, ())
        assert d == f"sim.assoc.{c.cell_id}.rep{c.R - 1:04d}" and L.parse(c.label).label == c.label
        assert (L.parse(t).kind, L.parse(t).r, L.parse(t).cell) == ("timing", 3, c.cell_id)
        for x in (D.split_label(d, 49), D.boot_label(d, 499), D.n3_label(d), D.split_label(t, 0), D.boot_label(t, 7),
                  D.mcboot_label(c), D.mcboot_label(c, "kappa", "CL")):
            assert L.parse(x).label == x and L.parse(x).cell == c.cell_id
        assert L.parse(D.mcboot_label(c, "kappa")).kind == "mcboot"
    # the streams of one replicate and of the design are distinct labels with distinct seeds
    d = D.dataset_label(cs[0], 0)
    streams = [d, D.n3_label(d), *D.split_labels(d), *D.boot_labels(d), D.H_TRUTH, D.FLOOR_OC_MCBOOT,
               *(D.h_calib_label(rel) for rel in D.REL_H), *(D.h_calib_label(c.rel_x, c.rho) for c in D.cells(arm="H"))]
    assert len(set(streams)) == 2 + 50 + 500 + 2 + 2 + 4 and not set(streams) & set(data[1:])
    assert len({common.seed_for(x) for x in streams}) == len(streams)
    for x in (D.H_TRUTH, D.h_calib_label(0.25), D.h_calib_label(0.5, 0.2)):
        assert L.parse(x).label == x and L.parse(x).scenario.startswith("H")


def test_switch_stream_labels():
    assert "switch.assoc_kappa_se.<unit>.mcboot" in SIM["streams"] and "'pool=P,level=0.1'" in ASSOC["kappa_se_rule"]
    assert D.FLOOR_OC_MCBOOT == "switch.assoc_reliability_floor.oc.mcboot"
    entries = PRESPECIFIED["sim"]["switch_register"]["entries"]
    assert entries[9]["app_keys"][0] == "app." + D.ENTRY_FLOOR and entries[11]["app_keys"][0] == "app." + D.ENTRY_KAPPA
    h = D.cells(arm="H")[0]
    u = D.Unit(h, "LM")
    assert u.unit_id == "arm=H,rho=0,rel=0.25:LM" and D.split_unit_id(u.unit_id) == (h.cell_id, "LM")
    assert D.split_unit_id(EX_A) == (EX_A, "") and D.unit_id(EX_A) == EX_A
    assert D.kappa_mcboot_label(u) == "switch.assoc_kappa_se.arm=H,rho=0,rel=0.25:LM.mcboot"
    assert D.kappa_mcboot_label(D.cell(EX_E)) == f"switch.assoc_kappa_se.{EX_E}.mcboot" == D.kappa_mcboot_label(EX_E)
    assert D.kappa_mcboot_label("arm=G,rho=0,rel_x=0.1,rel_y=0.8,J=16").endswith("J=16.mcboot")
    for method in ("P", "P-latent"):
        for lv in D.LEVELS:
            assert D.pool_label(method, lv) == M.pool_label(method, lv) == f"pool={method},level={lv!r}"
            stream = f"switch.assoc_kappa_se.pool={method},level={lv!r}.mcboot"
            assert D.kappa_mcboot_label(D.pool_label(method, lv)) == stream
    assert D.pool_label("P", 0.1 + 1e-12) == "pool=P,level=0.1"
    for bad in ("pool=P,level=0.10", "pool=N1,level=0.1", "pool=P,level=0.3", "arm=H,rho=0,rel=0.25",
                "arm=A,rho=0,rel_x=0.1,rel_y=0.1,omega=0:CL", "rho=0,rel=0.25", "arm=Z,rho=0", h):
        with pytest.raises(ValueError):
            D.kappa_mcboot_label(bad)
    with pytest.raises(ValueError):
        D.pool_label("P-partial-half", 0.25)
    for x in (D.FLOOR_OC_MCBOOT, D.kappa_mcboot_label(u)):               # the switch family is outside labels.parse
        with pytest.raises(ValueError):
            L.parse(x)
    with pytest.raises(ValueError):
        D.unit_id(EX_A, "CM")


# ----------------------------------------------------------------------------- methods
def test_methods_of_each_arm():
    point = ("N1", "N2", "N3", "P", "P-split")
    want = {("A", True): point + ("P-pig50", "MoM"), ("A", False): point + ("MoM",),
            ("B", True): point + ("P-partial-half", "P-partial-full"), ("C", True): point, ("C", False): point,
            ("D", False): point, ("E", True): ("N1", "N2", "N3", "P-split", "P-latent", "P-RIN"),
            ("F", True): point + ("P-pig50",), ("G", True): point + ("P-pig50",), ("H", True): ("N1", "P", "P-pig50")}
    want[("E", False)] = want[("E", True)]
    boot = {"A": ("P",), "B": ("P", "P-partial-half"), "C": ("P",), "E": ("P-latent",), "F": ("P",), "G": ("P",),
            "H": ("P",)}
    for c in D.cells(E4):
        ms = D.methods(c)
        assert ms == want[(c.arm, c.boot)] and list(ms) == sorted(ms, key=D.METHODS.index)
        assert D.boot_methods(c) == (boot[c.arm] if c.boot else ())
        assert D.rows(c) == tuple((m, pair) for pair in c.pairs for m in ms)
        assert ("P-pig50" in ms) == (c.boot and c.arm in "AFGH")
    h = D.cells(arm="H")[0]
    assert D.rows(h) == (("N1", "CL"), ("P", "CL"), ("P-pig50", "CL"), ("N1", "LM"), ("P", "LM"), ("P-pig50", "LM"))
    assert D.boot_rows(h) == (("P", "CL"), ("P", "LM"))
    assert D.boot_rows(D.cells(arm="B")[0]) == (("P", ""), ("P-partial-half", ""))
    assert set(D.BOOT_METHODS) < set(D.METHODS) and len(D.METHODS) == 11
    methods_key = SIM["assoc_methods"]
    assert "Arm H runs N1, P and P-pig50 for the pairs (C, L) and (L, M)." in methods_key
    assert "P-pig50 (comparator, boot cells of arms A, F, G and H)" in methods_key
    assert "MoM (arm A, point only)" in methods_key
    assert "the bootstrap only for P-partial-half" in methods_key
    assert (D.N_SPLITS, D.B_BOOT, D.B_N3) == (50, 500, 200) and "B = 200 TF x target" in methods_key


# ----------------------------------------------------------------------------- units of the rules
def test_units_agree_with_the_design_model():
    # entry 10: the 39 units, their levels and R
    us = D.floor_units()
    assert len(us) == 39 and sorted(map(model_tuple, us)) == sorted(tuple(u) for u in M.floor_units())
    assert Counter(u.level for u in us) == {0.1: 7, 0.15: 5, 0.25: 13, 0.5: 11, 0.8: 3}
    assert "with 7, 5, 13, 11 and 3 units at 0.10, 0.15, 0.25, 0.50 and 0.80" in SIM["switch_register"]["entries"][9][
        "named_cells"]
    assert all(u.method == "P" and u.cell.boot and u.cell.cls == "D" for u in us) and len({u.unit_id for u in us}) == 39
    assert D.FLOOR_CANDIDATES == M.CANDIDATES and D.PREVALENCES == M.PREVALENCES
    # entry 11: the model's units at R = 750 (its default is the 700 of the key)
    for floor, n in ((0.10, 12), (0.15, 12), (0.25, 12), (0.50, 6), (0.80, 0), (None, 0), ("none", 0)):
        got = D.m_latent_units(floor)
        want = [] if floor in (None, "none") else [u for u in M.m_latent_units(R=750) if min(u[1], u[2]) >= floor]
        assert len(got) == n and sorted((u.cell.pi, u.cell.rel_x, u.cell.rel_y, u.rho, u.R) for u in got) == sorted(
            tuple(u) for u in want)
        assert all(u.method == "P-latent" and u.pair == "" for u in got)
    assert M.R_E == D.R_E_BOOT_KEY == 700 and len(D.m_latent_units()) == 12
    # entry 13
    for floor, n in ((0.10, 4), (0.25, 4), (0.50, 2), (0.80, 0), (None, 0)):
        got = D.partial_units(floor)
        want = [] if floor is None else M.partial_units(floor)
        assert len(got) == n
        assert sorted((u.cell.rel_x, u.cell.rel_y, u.rho, u.R) for u in got) == sorted(tuple(u) for u in want)
        assert all(u.method == "P-partial-half" for u in got)
    # entry 12: P cells (arm G on the structures given) and P-latent cells
    sizes = {5: 6000, 8: 5900, 12: 5200, 16: 3000}
    ratio = {J: sizes[J] / sizes[5] for J in (8, 12, 16)}
    model = M.kappa_cells(ratio)
    for floor, n in ((0.10, 26), (0.15, 20), (0.25, 18), (0.50, 9), (0.80, 1), ("none", 0)):
        got = D.kappa_cells(floor, sizes)
        want = [] if floor == "none" else [c for c in model if c.level >= floor]
        assert len(got) == n == len(want) and all(u.rho == 0 and u.cell.boot and u.method == "P" for u in got)
        # the model's size is |E4(J)| / |E4(J*)| in arm G, the cost factor of the cell there, and 1 elsewhere
        mine = [(u.arm + u.pair, u.cell.rel_x, u.cell.rel_y, u.R, u.cell.a_cell if u.arm == "G" else 1.0,
                 u.cell.J or 0, u.cell.omega) for u in got]
        assert sorted(mine) == sorted((c.arm, c.rel_x, c.rel_y, c.R, c.size, c.J or 0, c.omega) for c in want)
    assert len(D.kappa_cells(0.10, {**sizes, 16: 150})) == 23
    for floor in (0.10, 0.25, 0.50, 0.80):
        for pi_min in D.PREVALENCES:
            got = D.kappa_latent_cells(floor, pi_min)
            want = [c for c in M.latent_kappa_cells(pi_min, R=750) if c.level >= floor]
            assert sorted((u.cell.rel_x, u.cell.rel_y, u.R, u.cell.pi) for u in got) == sorted(
                (c.rel_x, c.rel_y, c.R, c.pi) for c in want)
            assert all(u.method == "P-latent" and u.rho == 0 for u in got)
    assert len(D.kappa_latent_cells(0.25, 0.05)) == 6 and len(D.kappa_latent_cells(0.5, 0.1)) == 2
    assert D.kappa_latent_cells(0.25, "none") == () == D.kappa_latent_cells(None, 0.05)
    levels = D.by_level(D.kappa_cells(0.10, sizes))
    # arm A, then F, H (two pairs) and G (three structures) at each level
    assert {lv: len(v) for lv, v in levels.items()} == {0.1: 3 + 3, 0.15: 2, 0.25: 3 + 1 + 2 + 3, 0.5: 2 + 1 + 2 + 3,
                                                        0.8: 1}
    assert list(levels) == sorted(levels)
    with pytest.raises(ValueError):
        D.kappa_cells(0.2, sizes)


def test_floor_pools_against_the_masks_of_the_model():
    model = [tuple(u) for u in M.floor_units()]
    level = {u: min(u[1], u[2]) for u in model}
    for r in D.FLOOR_CANDIDATES:
        pools = {p.key: p for p in D.floor_pools(r)}
        got = {k: sorted(map(model_tuple, p.units)) for k, p in pools.items()}
        # the masks of c4_model.sim_floor, written from the model's own unit list
        other = sorted({level[u] for u in model if u[0] != "A" and level[u] >= r})
        want = {("i", "noncoverage"): model, ("i", "eq_claim"): [u for u in model if u[3] == 0.2],
                ("ii", "noncoverage"): [u for u in model if u[0] == "A" and level[u] <= r],
                ("iv", "eq_claim"): [u for u in model if u[3] == 0.2 and level[u] >= max(r, 0.5)],
                ("v", "noncoverage"): model, ("v", "eq_claim"): [u for u in model if u[3] == 0.2]}
        if other:
            want[("iii", "noncoverage")] = [u for u in model if u[0] != "A" and level[u] == other[0]]
        assert got == {k: sorted(v) for k, v in want.items()}
        assert [p.key for p in D.floor_pools(r)] == [k for k in (("i", "noncoverage"), ("i", "eq_claim"),
                                                                 ("ii", "noncoverage"), ("iii", "noncoverage"),
                                                                 ("iv", "eq_claim"), ("v", "noncoverage"),
                                                                 ("v", "eq_claim")) if k in want]
        assert D.departure_level(r) == (other[0] if other else None) == {0.8: None, 0.5: 0.5}.get(r, 0.25)
        assert all(p.entry == 10 and p.veto == (p.criterion == "v") and p.units for p in pools.values())
        # Korn-Graubard where a pooled count holds arm-H units, Clopper-Pearson otherwise and in the veto
        for p in pools.values():
            assert p.has_arm_h == any(u.arm == "H" for u in p.units)
            assert p.limit == ("Korn-Graubard" if p.has_arm_h and not p.veto else "Clopper-Pearson")
        assert pools[("ii", "noncoverage")].limit == "Clopper-Pearson"
        assert pools[("i", "noncoverage")].limit == "Korn-Graubard"
        assert pools[("iv", "eq_claim")].has_arm_h == (r <= 0.5)
    sizes = {r: {p.key: len(p.units) for p in D.floor_pools(r)} for r in D.FLOOR_CANDIDATES}
    assert [sizes[r][("ii", "noncoverage")] for r in D.FLOOR_CANDIDATES] == [7, 12, 19, 24, 27]
    assert [sizes[r].get(("iii", "noncoverage")) for r in D.FLOOR_CANDIDATES] == [6, 6, 6, 6, None]
    assert [sizes[r][("iv", "eq_claim")] for r in D.FLOOR_CANDIDATES] == [6, 6, 6, 6, 1]
    assert sizes[0.1][("i", "eq_claim")] == 17 and D.floor_pools(0.1 + 1e-12) == D.floor_pools(0.10)
    with pytest.raises(ValueError):
        D.floor_pools(0.2)


def test_pools_of_entries_11_and_13():
    def shape(pools):
        return [(p.criterion, p.name, p.decision, len(p.units), p.veto) for p in pools]

    assert shape(D.m_latent_pools(0.25, 0.05)) == [
        ("i", "pooled", "noncoverage", 12, False), ("i", "pooled", "eq_claim", 6, False),
        ("ii", "band", "noncoverage", 4, False),
        ("iii", "veto", "noncoverage", 12, True), ("iii", "veto", "eq_claim", 6, True)]
    assert [n for _, _, _, n, _ in shape(D.m_latent_pools(0.10, 0.10))] == [8, 4, 4, 8, 4]
    assert [n for _, _, _, n, _ in shape(D.m_latent_pools(0.15, 0.25))] == [4, 2, 4, 4, 2]
    assert [n for _, _, _, n, _ in shape(D.m_latent_pools(0.50, 0.10))] == [4, 2, 2, 4, 2]
    assert D.m_latent_pools(0.80, 0.05) == () == D.m_latent_pools("none", 0.05)
    for floor in (0.25, 0.50):
        for pi in D.PREVALENCES:
            pools = {p.key: p for p in D.m_latent_pools(floor, pi)}
            assert all(u.cell.pi >= pi and u.level >= floor for u in pools[("i", "noncoverage")].units)
            assert {u.cell.pi for u in pools[("ii", "noncoverage")].units} == {pi}
            assert all(u.rho == 0.2 for u in pools[("i", "eq_claim")].units)
            assert all(p.entry == 11 and p.limit == "Clopper-Pearson" for p in pools.values())
    with pytest.raises(ValueError):
        D.m_latent_pools(0.25, 0.15)
    # entry 13: the band holds the units at the lowest design reliability among those that qualify
    assert shape(D.partial_pools(0.15)) == [
        ("i", "pooled", "noncoverage", 4, False), ("i", "pooled", "eq_claim", 2, False),
        ("ii", "band", "noncoverage", 2, False),
        ("iii", "veto", "noncoverage", 4, True), ("iii", "veto", "eq_claim", 2, True)]
    assert {(u.level, u.R) for u in D.partial_band(0.25)} == {(0.25, 2500)}
    assert [n for _, _, _, n, _ in shape(D.partial_pools(0.50))] == [2, 1, 2, 2, 1]
    assert {(u.level, u.R) for u in D.partial_band(0.50)} == {(0.5, 1000)}
    assert D.partial_pools(0.80) == () == D.partial_pools(None) and D.partial_band(0.80) == ()
    assert all(p.entry == 13 and p.limit == "Clopper-Pearson" for p in D.partial_pools(0.25))
    assert "the 4 arm-B P-partial-half bootstrap cells" in ASSOC["partial_rule"]
    assert "The 12 arm-E P-latent bootstrap cells".lower() in ASSOC["m_latent_rule"].lower()


# ----------------------------------------------------------------------------- cost projection
def test_cost_projection_formula(capsys):
    t = 1.85e-3                                         # seconds per split evaluation
    # hand counts: R x a_cell over the boot cells (A, B x 2, C, E x 0.75, F, G, H x 2), point-only replicates,
    # replicates with P-pig50 (boot cells of arms A, F, G, H), and the arm-H calibration replicates
    boot = 23_000 + 2 * 7_000 + 1_000 + 0.75 * 9_000 + 3_000 + 1_800 + 2 * 3_000
    point = 53 * 500 + 2 * 500 + 6 * 500 + 6 * 500
    pig = 23_000 + 3_000 + 1_800 + 3_000
    calib = 2 * 2 * 200 + 4 * 100
    want = {"boot": boot * 1050 * t / 3600, "point": point * (50 * t + 0.015) / 3600, "pig50": pig * 0.063 / 3600,
            "h_calibration": calib * 10 * 50 * t / 3600}
    got = D.cost_breakdown(t, E4)
    assert {k: got[k] for k in want} == pytest.approx(want, rel=1e-12)
    total = D.projected_cpu_hours(t, E4)
    assert total == got["total"] == pytest.approx(sum(want.values()), rel=1e-12) == pytest.approx(31.8215, abs=5e-5)
    for phrase in ("R (2 B + 50) t_split a_cell", "R (50 t_split + 0.015 s)", "P-pig50 at 63 ms per replicate",
                   "(2 levels x 2 properties x 200 replicates + 4 cells x 100 replicates for sigma_L)",
                   "a_cell = 2 for arms B and H, 0.75 for E, |E4(J)| / |E4(J*)| for G, and 1 otherwise",
                   "this key's F1 estimate of 29.8 CPU-h"):
        assert phrase in GRID
    # at the R the key states for arm E (700): 450 fewer effective bootstrap replicates
    key_grid = [dataclasses.replace(c, R=D.R_E_BOOT_KEY) if c.arm == "E" and c.boot else c for c in D.cells(E4)]
    at_key_r = D.cost_breakdown(t, E4, grid=key_grid)
    assert got["boot"] - at_key_r["boot"] == pytest.approx(0.75 * 12 * 50 * 1050 * t / 3600)
    assert at_key_r["total"] == pytest.approx(31.5787, abs=5e-5)
    # arm G scales with |E4(J)| / |E4(J*)|; a structure below 200 edges drops its three cells
    half = D.cost_breakdown(t, {**E4, 16: 2500})
    assert got["boot"] - half["boot"] == pytest.approx(3 * 200 * 0.5 * 1050 * t / 3600)
    none16 = D.cost_breakdown(t, {**E4, 16: 150})
    assert got["boot"] - none16["boot"] == pytest.approx(3 * 200 * 1050 * t / 3600)
    assert got["pig50"] - none16["pig50"] == pytest.approx(600 * 0.063 / 3600) and none16["point"] == got["point"]
    doubled = D.projected_cpu_hours(2 * t, E4)         # the terms in t_split double, 0.015 s and P-pig50 do not
    assert doubled - total == pytest.approx(got["boot"] + got["h_calibration"] + point * 50 * t / 3600)
    assert 0.9 * D.F1_ESTIMATE_CPU_H < total < 1.1 * D.F1_ESTIMATE_CPU_H          # 'about 30 CPU-h'
    with capsys.disabled():
        print(f"\nC4 projection at t_split = 1.85 ms, |E4(J)| = 5,000 at every J: {total:.2f} CPU-h "
              f"({at_key_r['total']:.2f} at R = 700 in arm E; the key prints {D.F1_ESTIMATE_CPU_H}); terms "
              + ", ".join(f"{k} {v:.2f}" for k, v in got.items() if k != "total"))
