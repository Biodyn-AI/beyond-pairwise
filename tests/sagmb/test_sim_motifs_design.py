"""Tests of the design of the C3 simulation (``sagmb.sim.motifs.design``).

* the cells of each arm and the dataset counts that the tier keys print (15 arm-M cells and 1,050 datasets, 240
  arm-A datasets, 450 Tier 2 datasets), with the fields of one cell of each arm written by hand;
* the label of one dataset of every family, character by character, with its padding, and the refused indices;
* the sharing rules of the generator parts: every dataset of the design is enumerated and the labels are compared
  with classes of draws written here from ``sim.motifs_streams``, separately from the module;
* the replicate ranges of the method rows worked out by hand from ``sim.motifs_methods`` and ``sim.motifs_truth``;
* the fixed Monte Carlo sizes, the truth sizes and the rows that register entries 7 to 9 read.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_motifs_design.py``
"""
from __future__ import annotations

import dataclasses
from collections import Counter, defaultdict
from fractions import Fraction

import pytest
from scipy import stats

from sagmb.common import PRESPECIFIED
from sagmb.motifs.streams import Streams
from sagmb.sim import labels
from sagmb.sim.motifs import design as D

SIM = PRESPECIFIED["sim"]
PER_DATASET = ("programs", "cells", "donors", "library", "counts", "latent")


def all_datasets() -> list[tuple]:
    """Every dataset of the design as (cell, kind, r, j): replicates, timing0 and the truth datasets."""
    out = []
    for c in D.cells():
        out += [(c, "rep", r, None) for r in range(c.R)] + [(c, "timing", 0, None)]
        targets = [None] if c.arm == "A" else list(D.reps(c, "truth")) if c.arm == "M" else []
        for r in targets:
            out += [(c, "truth_gen", r, j) for j in D.truth_gen(c)]
            out += [(c, "truth_big", r, j if c.arm == "A" else None) for j in D.truth_big(c)]
    return out


# ----------------------------------------------------------------------------- cells
def test_cells_and_dataset_counts_of_the_tier_keys():
    assert [len(D.cells(arm=a)) for a in D.ARMS] == [15, 1, 2, 4, 9] and len(D.cells()) == 31
    assert {a: D.n_datasets(arm=a) for a in D.ARMS} == D.N_DATASETS == {"M": 1050, "PSI": 100, "CLO": 100,
                                                                         "A": 240, "O1": 450}
    assert all(s in SIM["motifs_tier1"] for s in ("(1,050 datasets)", "(240 datasets)"))
    assert "(450 datasets)" in SIM["motifs_tier2"]
    assert D.n_datasets(tier=1) == 1490 and D.n_datasets(tier=2) == 450 and {c.arm for c in D.cells(2)} == {"O1"}
    m = D.cells(arm="M")
    assert Counter(c.R for c in m) == {100: 6, 50: 9} and all((c.R == 100) == (c.null is not None) for c in m)
    assert Counter(c.null for c in m) == {"H0_prog": 3, "H0_FFL": 3, None: 9}
    assert [c.name for c in m[:6]] == ["k00_none", "k00_phi000", "k00_phi025", "k00_phi050", "k00_phi100", "k03_none"]
    assert len({(c.arm, c.name) for c in D.cells()}) == 31
    for c in D.cells():
        assert c.k0 == c.n_types - 1 + c.k_extra and c.p == c.n_tf + c.n_target
        assert c.label == f"sim.motifs.{c.arm}.{c.name}" and D.cell(c.arm, c.name) is c
        assert (c.regulation == "none") == (c.phi is None) and c.row_class == ("D" if c.arm == "A" else "X")
        assert c.obs == ("O1" if c.arm in ("CLO", "O1") else "O2") and c.tier == (2 if c.arm == "O1" else 1)
    assert [c.name for c in D.cells(arm="O1")] == [f"k0{k}_{reg}" for k in (0, 3, 8)
                                                    for reg in ("none", "phi000", "phi050")]
    with pytest.raises(KeyError):
        D.cell("M", "k05_none")


def test_fields_of_one_cell_of_each_arm():
    def fields(arm, name):
        return dataclasses.astuple(D.cell(arm, name))
    #                                        n     |T|  |H|   C  extra k0  regulation phi  psi  obs   R  class tier
    assert fields("M", "k08_phi025") == ("M", "k08_phi025", 2000, 100, 1000, 9, 0, 8, "phi", 0.25, 0.0, "O2", 50,
                                         "X", 1)
    assert fields("M", "k00_none") == ("M", "k00_none", 2000, 100, 1000, 1, 0, 0, "none", None, 0.0, "O2", 100, "X", 1)
    assert fields("PSI", "psi030") == ("PSI", "psi030", 2000, 100, 1000, 4, 0, 3, "phi", 0.0, 0.3, "O2", 100, "X", 1)
    assert fields("CLO", "phi100") == ("CLO", "phi100", 2000, 100, 1000, 4, 0, 3, "phi", 1.0, 0.0, "O1", 50, "X", 1)
    assert fields("O1", "k03_phi050") == ("O1", "k03_phi050", 2000, 100, 1000, 4, 0, 3, "phi", 0.5, 0.0, "O1", 50,
                                          "X", 2)
    assert fields("A", "A1") == ("A", "A1", 4000, 163, 2037, 10, 0, 9, "none", None, 0.0, "O2", 120, "D", 1)
    assert fields("A", "A2") == ("A", "A2", 4000, 163, 2037, 10, 20, 29, "none", None, 0.0, "O2", 30, "D", 1)
    assert fields("A", "A3")[8:10] == ("phi", 0.0) and fields("A", "A4")[8:10] == ("phi", 1.0)
    assert [c.R for c in D.cells(arm="A")] == [120, 30, 50, 40]
    # |T| = round(2,200 x 785 / 10,590), half up, and the immune ratio of the tier key
    a1 = D.cell("A", "A1")
    assert a1.n_tf == int(Fraction(2200 * 785, 10590) + Fraction(1, 2)) and a1.p == 2200
    assert [c.null for c in D.cells(arm="A")] == ["H0_prog", "H0_prog", "H0_FFL", None]
    assert D.cell("PSI", "psi030").null is None and D.cell("CLO", "phi000").null == "H0_FFL"
    assert D.cell("M", "k03_none").kappas == (5, 10, 20) and a1.kappas == (10, 2.5)
    assert all(c.kappas == (10,) for c in D.cells() if c.arm in ("PSI", "CLO", "O1"))
    assert D.paired(D.cell("PSI", "psi030")) is D.cell("M", "k03_phi000")
    assert [D.reg_token(x) for x in (None, 0.0, 0.25, 0.5, 1.0)] == ["none", "phi000", "phi025", "phi050", "phi100"]


# ----------------------------------------------------------------------------- labels
def test_dataset_labels_of_every_family_with_their_padding():
    a1, a4, m = D.cell("A", "A1"), D.cell("A", "A4"), D.cell("M", "k03_none")
    assert D.dataset_label(a1, "rep", 7) == "sim.motifs.A.A1.rep007"
    assert D.dataset_label(a1, "rep", 119) == "sim.motifs.A.A1.rep119"
    assert D.dataset_label(D.cell("M", "k03_phi000"), "rep", 0) == "sim.motifs.M.k03_phi000.rep000"
    assert D.dataset_label(D.cell("PSI", "psi030"), "rep", 12) == "sim.motifs.PSI.psi030.rep012"
    assert D.dataset_label(D.cell("CLO", "phi100"), "rep", 49) == "sim.motifs.CLO.phi100.rep049"
    assert D.dataset_label(D.cell("O1", "k08_phi050"), "rep", 3) == "sim.motifs.O1.k08_phi050.rep003"
    assert D.dataset_label(a1, "timing") == D.dataset_label(a1, "timing", 0) == "sim.motifs.A.A1.timing0"
    assert D.dataset_label(m, "timing", 12) == "sim.motifs.M.k03_none.timing12"            # not padded
    assert D.dataset_label(a1, "truth_gen", j=12) == "sim.motifs.A.A1.truth.gen.012"
    assert D.dataset_label(a1, "truth_big", j=1) == "sim.motifs.A.A1.truth.big.1"
    assert D.dataset_label(a4, "truth_big", j=3) == "sim.motifs.A.A4.truth.big.3"
    assert D.dataset_label(m, "truth_gen", 2, 7) == "sim.motifs.M.k03_none.rep002.truth.gen.007"
    assert D.dataset_label(m, "truth_big", 2) == "sim.motifs.M.k03_none.rep002.truth.big"
    for label, kind in ((D.dataset_label(a1, "rep", 7), "rep"), (D.dataset_label(m, "timing"), "timing")):
        got = labels.parse(label)                                    # in the grammar of sim.streams
        assert (got.component, got.kind, got.label) == ("motifs", kind, label)
    # method streams hang on these labels as sim.motifs_streams writes them
    assert Streams(D.dataset_label(a1, "timing")).pit_pilot(10, 3) == "sim.motifs.A.A1.timing0.pit_pilot.k10.03"
    assert Streams(D.dataset_label(a1, "truth_big", j=1)).n4(12, 5, width=3) == \
        "sim.motifs.A.A1.truth.big.1.n4.k12.rep005"
    assert Streams(D.dataset_label(a1, "truth_gen", j=0)).n3b_inner(4, 2.5) == \
        "sim.motifs.A.A1.truth.gen.000.n3b.deg04.kap025"


@pytest.mark.parametrize("arm,name,kind,r,j", [
    ("A", "A1", "rep", 120, None), ("A", "A1", "rep", -1, None), ("A", "A1", "rep", None, None),
    ("A", "A1", "rep", 3, 0), ("A", "A1", "truth_gen", 0, 0), ("A", "A1", "truth_gen", None, 80),
    ("A", "A1", "truth_big", None, 2), ("A", "A1", "truth_big", None, None), ("A", "A1", "other", 0, None),
    ("M", "k03_none", "truth_gen", 5, 0), ("M", "k03_none", "truth_gen", 0, 50), ("M", "k03_none", "truth_big", 0, 1),
    ("M", "k03_phi025", "truth_big", 0, None), ("PSI", "psi030", "truth_gen", 0, 0),
    ("CLO", "phi000", "truth_big", 0, None), ("O1", "k03_none", "truth_gen", 0, 0), ("M", "k03_none", "timing", 0, 1)])
def test_indices_outside_the_design_are_refused(arm, name, kind, r, j):
    with pytest.raises(ValueError):
        D.dataset_label(D.cell(arm, name), kind, r, j)
    with pytest.raises(ValueError):
        D.parts(D.cell(arm, name), kind, r, j)


def test_parts_of_one_dataset_of_every_family():
    def own(label, **other):
        return D.Parts(**{**{p: f"{label}.{p}" for p in D.PARTS}, **other})
    base, k = "sim.motifs.M.base.rep005", "sim.motifs.M"
    shared = dict(pi=f"{base}.pi", graph=f"{base}.graph")
    assert D.parts(D.cell("M", "k08_phi025"), "rep", 5) == own(
        f"{k}.k08_phi025.rep005", **shared, plant=f"{k}.phi025.rep005.plant", weights=f"{k}.phi025.rep005.weights")
    assert D.parts(D.cell("M", "k00_none"), "rep", 5) == own(
        f"{k}.k00_none.rep005", **shared, plant=f"{k}.none.rep005.plant", weights=f"{k}.none.rep005.weights")
    assert D.parts(D.cell("CLO", "phi100"), "rep", 5) == own(
        "sim.motifs.CLO.phi100.rep005", **shared, plant=f"{k}.phi100.rep005.plant",
        weights=f"{k}.phi100.rep005.weights")
    assert D.parts(D.cell("O1", "k03_phi050"), "rep", 5) == own(
        "sim.motifs.O1.k03_phi050.rep005", **shared, plant=f"{k}.phi050.rep005.plant",
        weights=f"{k}.phi050.rep005.weights")
    psi = D.parts(D.cell("PSI", "psi030"), "rep", 5)
    assert psi == dataclasses.replace(D.parts(D.cell("M", "k03_phi000"), "rep", 5),
                                      mutual="sim.motifs.PSI.psi030.rep005.mutual")
    a = "sim.motifs.A.A3"
    params = {p: f"{a}.{p}" for p in D.PARAMETER_PARTS}
    a3 = D.cell("A", "A3")
    assert D.parts(a3, "rep", 5) == own(f"{a}.rep005", **params)
    assert D.parts(a3, "timing") == own(f"{a}.timing0", **params)
    assert D.parts(a3, "truth_gen", j=149) == own(f"{a}.truth.gen.149", **params)
    assert D.parts(a3, "truth_big", j=1) == own(f"{a}.truth.big.1", **params)
    for arm, name in (("M", "k03_phi100"), ("PSI", "psi030"), ("CLO", "phi000"), ("O1", "k00_none")):
        c = D.cell(arm, name)                       # a timing-only dataset outside arm A draws every part itself
        assert D.parts(c, "timing") == own(f"{c.label}.timing0")
    m = D.cell("M", "k03_phi100")                   # a truth dataset: the six parameter parts of its replicate
    rep = D.parts(m, "rep", 4)
    want = {p: getattr(rep, p) for p in D.PARAMETER_PARTS}
    assert want["loadings"] == f"{k}.k03_phi100.rep004.loadings" and want["plant"] == f"{k}.phi100.rep004.plant"
    assert D.parts(m, "truth_gen", 4, 49) == own(f"{k}.k03_phi100.rep004.truth.gen.049", **want)
    assert D.parts(m, "truth_big", 4) == own(f"{k}.k03_phi100.rep004.truth.big", **want)


def draw_class(c, kind, r, j, part) -> tuple:
    """The draw that a part of a dataset is, written from sim.motifs_streams: two parts with equal classes are one
    draw and must carry one label, and two different classes two labels."""
    if c.arm == "PSI" and kind == "rep" and part != "mutual":
        c = D.cell("M", "k03_phi000")               # every stream of rep r of the paired M cell
    if c.arm == "A":
        if part in D.PARAMETER_PARTS:
            return ("A", c.name, part)              # one draw per cell
    elif kind != "timing" and c.arm in ("M", "CLO", "O1"):
        if part in ("pi", "graph"):
            return ("base", r, part)                # without k0 and without phi
        if part in ("plant", "weights"):
            return ("reg", c.reg, r, part)          # without k0
        if part in ("loadings", "detection"):
            return (c.arm, c.name, "rep", r, None, part)        # of the replicate, also for its truth datasets
    return (c.arm, c.name, kind, r, j, part)


def test_sharing_rules_over_every_dataset_of_the_design():
    datasets = all_datasets()
    assert len(datasets) == 1940 + 31 + (560 + 10) + 9 * 5 * 51
    names = [D.dataset_label(*d) for d in datasets]
    assert len(set(names)) == len(names)            # no two datasets share a label
    by_label, by_class = defaultdict(set), defaultdict(set)
    for d in datasets:
        p = D.parts(*d)
        for part in D.PARTS:
            label = getattr(p, part)
            assert label.endswith("." + part)       # so two different parts never share a label
            by_label[label].add(draw_class(*d, part))
            by_class[draw_class(*d, part)].add(label)
    assert all(len(v) == 1 for v in by_label.values())      # one label, one draw
    assert all(len(v) == 1 for v in by_class.values())      # one draw, one label
    # per-dataset parts are drawn once per dataset, except by a PSI dataset and its paired M replicate
    owners = defaultdict(set)
    for d, name in zip(datasets, names):
        for part in PER_DATASET:
            owners[getattr(D.parts(*d), part)].add(name)
    shared = {frozenset(v) for v in owners.values() if len(v) > 1}
    assert shared == {frozenset({f"sim.motifs.PSI.psi030.rep{r:03d}", f"sim.motifs.M.k03_phi000.rep{r:03d}"})
                      for r in range(100)}


def test_sharing_rules_stated_one_by_one():
    def get(arm, name, r=7, kind="rep", j=None):
        return D.parts(D.cell(arm, name), kind, r, j)
    m = {reg: get("M", f"k03_{reg}") for reg in ("phi000", "phi025", "phi050", "phi100")}
    # the phi cells of one rep share pi and graph and differ in plant and weights
    assert len({(p.pi, p.graph) for p in m.values()}) == 1
    assert len({p.plant for p in m.values()}) == 4 and len({p.weights for p in m.values()}) == 4
    for reg, p in m.items():                        # G* and its weights of (phi, rep) are shared across k0
        for k0 in (0, 8):
            q = get("M", f"k0{k0}_{reg}")
            assert (q.pi, q.graph, q.plant, q.weights) == (p.pi, p.graph, p.plant, p.weights)
            assert not {q.programs, q.loadings, q.cells, q.library, q.detection, q.counts, q.latent} \
                & set(dataclasses.astuple(p))
    assert get("M", "k03_phi000", 8).pi != m["phi000"].pi           # another rep, another base draw
    # CLO and O1 take the arm-M graph of their phi and rep, and nothing else
    for arm, name, reg in (("CLO", "phi100", "phi100"), ("CLO", "phi000", "phi000"), ("O1", "k08_phi050", "phi050")):
        q, p = get(arm, name), m[reg]
        assert (q.pi, q.graph, q.plant, q.weights) == (p.pi, p.graph, p.plant, p.weights)
        assert all(x.startswith(f"sim.motifs.{arm}.{name}.rep007.") for x in
                   (q.mutual, q.programs, q.loadings, q.cells, q.donors, q.library, q.detection, q.counts, q.latent))
    # PSI rep r is rep r of M k03_phi000 except for 'mutual'
    psi = get("PSI", "psi030")
    assert {f.name for f in dataclasses.fields(psi) if getattr(psi, f.name) != getattr(m["phi000"], f.name)} == \
        {"mutual"}
    # arm-A cells share nothing with each other; within a cell the parameter parts are common to all its datasets
    used = {}
    for c in D.cells(arm="A"):
        ds = [d for d in all_datasets() if d[0] is c]
        sets = [set(dataclasses.astuple(D.parts(*d))) for d in ds]
        used[c.name] = set().union(*sets)
        assert set.intersection(*sets) == {f"{c.label}.{p}" for p in D.PARAMETER_PARTS}
    assert all(not (used[a] & used[b]) for a in used for b in used if a < b)
    assert not any(x.startswith("sim.motifs.A.") for p in m.values() for x in dataclasses.astuple(p))


# ----------------------------------------------------------------------------- replicate ranges
def test_replicate_ranges_of_the_method_rows():
    def rows(arm, name):
        c = D.cell(arm, name)
        return {m: len(D.reps(c, m)) for m in D.METHODS if len(D.reps(c, m))}
    base = {"nulls": 100, "n3b_kappa": 30, "n4": 100, "n4_k0": 50, "n4r": 100, "variants": 30}
    assert rows("M", "k03_phi000") == {**base, "n4_kmis": 50, "n4r_nott": 50, "n5": 30, "closure": 100, "truth": 5}
    assert rows("M", "k00_phi000") == {**base, "n4r_nott": 50, "n5": 30, "closure": 100, "truth": 5}
    assert rows("M", "k08_none") == {**base, "n4_kmis": 50, "closure": 50, "truth": 5}
    assert rows("M", "k00_none") == {**base, "closure": 50, "truth": 5}
    alt = {"nulls": 50, "n3b_kappa": 30, "n4": 50, "n4_k0": 50, "n4r": 50, "variants": 30, "closure": 50}
    assert rows("M", "k03_phi025") == rows("M", "k08_phi050") == {**alt, "n5_oracle": 20}
    assert rows("M", "k03_phi100") == {**alt, "n4_kmis": 50, "n5": 30, "truth": 5}
    assert rows("M", "k00_phi100") == {**alt, "n5": 30, "truth": 5}
    assert rows("PSI", "psi030") == {"nulls": 100, "n4": 100}
    assert rows("CLO", "phi000") == rows("CLO", "phi100") == {"closure": 50}
    assert all(rows("O1", c.name) == {"nulls": 50, "n4": 50, "n4r": 50, "closure": 50} for c in D.cells(arm="O1"))
    arm_a = {"nulls": 120, "n3b_kappa": 120, "n4": 120, "closure": 120, "jackknife": 120, "truth": 120}
    assert rows("A", "A1") == {**arm_a, "k_member": 40, "s2": 40}
    assert rows("A", "A2") == {**{k: 30 for k in arm_a}, "k_member": 30}
    assert rows("A", "A3") == {**{k: 50 for k in arm_a}, "n4r": 50}
    assert rows("A", "A4") == {k: 40 for k in arm_a}
    for c in D.cells():
        for m in D.METHODS:
            r = D.reps(c, m)
            assert r == range(len(r)) and len(r) <= c.R             # a row runs on the first replicates
    with pytest.raises(KeyError):
        D.reps(D.cell("A", "A1"), "n6")
    for phrase in ("N3b also at kappa 5 and 20 on reps 0-29", "at k0 on reps 0-49", "on reps 0-49 of the phi = 0 cells",
                   "reps 0-29 of the phi = 0 and phi = 1.0 cells", "reps 0-19 of the phi = 0.25 and 0.5 cells",
                   "reps 0-49 of the null and phi = 1.0 cells with k0 in {3, 8}", "N4+R at k* in A3"):
        assert phrase in SIM["motifs_methods"]


def test_row_totals_and_pooled_closure_rows():
    def total(method, arm=None):
        return sum(len(D.reps(c, method)) for c in D.cells(arm=arm))
    cells_with = {m: [c.name for c in D.cells(arm="M") if len(D.reps(c, m))] for m in D.METHODS}
    assert len(cells_with["n4_kmis"]) == 6 and all(n[:3] in ("k03", "k08") for n in cells_with["n4_kmis"])
    assert len(cells_with["n5"]) == 6 and len(cells_with["n5_oracle"]) == 6 and len(cells_with["truth"]) == 9
    assert not set(cells_with["n5"]) & set(cells_with["n5_oracle"])
    assert [D.k_misspecified(D.cell("M", f"k0{k}_none")) for k in (3, 8)] == [(2, 8), (4, 18)]
    # closure: 15 x 50 datasets by the method list, and the second 50 replicates of the three phi = 0 cells
    assert total("closure", "M") == 15 * 50 + 3 * 50 and total("truth", "M") == 45
    pools = {name: [(c.name, len(r)) for c, r in D.closure_pool(name)] for name in ("M", "CLO", "A", "power")}
    assert {k: sum(n for _, n in v) for k, v in pools.items()} == {"M": 300, "CLO": 100, "A": 170, "power": 150}
    assert pools["A"] == [("A1", 120), ("A3", 50)] and [n for n, _ in pools["power"]] == \
        ["k00_phi100", "k03_phi100", "k08_phi100"]
    for phrase in ("(300 datasets;", "(100 datasets)", "(170 datasets;", "(150 datasets)"):
        assert phrase in SIM["motifs_metrics"]
    with pytest.raises(KeyError):
        D.closure_pool("O1")


# ----------------------------------------------------------------------------- fixed sizes and rule rows
def test_monte_carlo_sizes_and_truth_sizes():
    assert (D.B_GRAPH, D.B_POWER, D.B_N4, D.B_ORACLE, D.B_DEG, D.B_FOLD, D.PILOT_J) == (199, 39, 39, 10, 20, 10, 40)
    assert (D.B_GRAPH + 1) % 40 == 0 and (D.B_N4 + 1) % 40 == 0     # B + 1 a multiple of 40 (sim.motifs_methods)
    assert D.MIX_GRAPHS == (50, 50) and D.MIX_FIRST == 50 and D.CLOSURE_GROUPS == 10
    assert D.WIDTH == labels.rep_width("motifs") == 3 and max(c.R for c in D.cells()) - 1 == 119
    assert set(D.B) <= set(D.METHODS) and D.B["nulls"] == D.B["variants"] == 199 and D.B["n5_oracle"] == 10
    assert all(D.B[m] == 39 for m in ("n4", "n4_k0", "n4_kmis", "n4r", "n4r_nott", "n5", "k_member", "s2"))
    assert [D.inner_kappas(D.cell(*x)) for x in (("A", "A2"), ("M", "k03_none"), ("PSI", "psi030"),
                                                 ("O1", "k00_none"), ("CLO", "phi000"))] == \
        [(10, 2.5), (10,), (10,), (10,), ()]
    assert [c.name for c in D.cells() if D.pilot_k_member(c)] == ["A1", "A2"]
    # arm A: 200 generator datasets = the cell's R datasets plus fresh ones; large datasets 0, 1 (0-3 in A4)
    a = D.cells(arm="A")
    assert [len(D.truth_gen(c)) for c in a] == [80, 170, 150, 160]
    assert all(c.R + len(D.truth_gen(c)) == D.TRUTH_GEN["A"] == 200 for c in a)
    assert [list(D.truth_big(c)) for c in a] == [[0, 1], [0, 1], [0, 1], [0, 1, 2, 3]]
    assert D.TRUTH_BIG_N == {"A": 50_000, "M": 25_000} and D.TRUTH_N4 == 200
    # arm M: 50 generator datasets and one large dataset per rep, on reps 0-4 of the null and phi = 1.0 cells
    for c in D.cells(arm="M"):
        has = c.null is not None or c.phi == 1.0
        assert (len(D.reps(c, "truth")), len(D.truth_gen(c)), len(D.truth_big(c))) == ((5, 50, 1) if has else (0, 0, 0))
    assert all(len(D.truth_gen(c)) == len(D.truth_big(c)) == 0 for c in D.cells() if c.arm in ("PSI", "CLO", "O1"))


def test_rows_read_by_register_entries_7_to_9():
    def got(entry):
        return [(c.name, len(r)) for c, r in D.rule_rows(entry)]
    entries = SIM["switch_register"]["entries"]
    assert {e: entries[e - 1]["rule_key"] for e in (7, 8, 9)} == D.RULES
    assert got(7) == [("A1", 120), ("A4", 40)] and got(8) == [("A1", 40)]
    assert got(9) == [("A1", 120), ("A2", 30), ("A3", 50)] and got(D.COVERAGE) == [("A1", 120), ("A2", 30),
                                                                                     ("A3", 50), ("A4", 40)]
    assert D.rule_rows(8)[0][1] == D.reps(D.cell("A", "A1"), "s2") == range(40)
    n0 = sum(n for _, n in got(9))
    assert n0 == 200 and "N0 = 200" in entries[8]["named_cells"]
    # the order statistic of entry 9 at this N0: the smallest k with P(Bin(N0, 0.9) <= k - 1) >= 0.95 is 188
    k = next(k for k in range(1, n0 + 1) if stats.binom.cdf(k - 1, n0, 0.9) >= 0.95)
    assert k == 188 and "(N0 = 200: k = 188)" in entries[8]["limits"]
    assert all(c.null is not None for c, _ in D.rule_rows(9)) and all(c.row_class == "D" for c, _ in D.rule_rows(7))
    with pytest.raises(KeyError):
        D.rule_rows(6)
