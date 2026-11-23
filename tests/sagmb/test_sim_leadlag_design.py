"""Tests of the design of the C2 simulation (``sagmb.sim.leadlag.design``).

* the designs, their tiers, R and geometry against the numbers that the design keys print, and the total of
  Tier 1 datasets summed by hand; each one-factor design is the core with one change;
* the focal cells and the pair counts of the keys (88, 48 and 100 pairs; 64 delay-0 pairs, 32 with a pulse TF);
* the pair layout of a replicate against a listing written here from the indexing sentences of
  ``sim.leadlag_mechanisms`` and ``sim.leadlag_mimic``, with examples worked by hand, and the disjoint TF sets
  of the delay-0 mechanisms of the mimic designs;
* the pools and cells that the rules name, the rows that the rules read and the classes of the rows;
* the six cells of the global-test design with both names;
* the method rows with their B and the first-100 rule of the mimic designs;
* every label against the text of the keys (examples character by character, templates with their placeholders
  filled by hand), ``labels.parse`` round trips, distinct labels and seeds, the store of each block.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_leadlag_design.py``
"""
from __future__ import annotations

import dataclasses
import decimal
from collections import Counter
from decimal import Decimal

import pytest

from sagmb import common
from sagmb.common import PRESPECIFIED as P
from sagmb.leadlag import streams as app
from sagmb.sim import labels, store
from sagmb.sim.leadlag import design as D

SIM = P["sim"]
OFATS = tuple(f"ofat{k}" for k in range(1, 10))
MIMICS = ("mimic_B_plasma", "mimic_mono_macro", "fullmimic_B_plasma", "mimic_AT2_AT1", "fullmimic_mono_macro")
ORDER = ("M_ident", "M_aff", "M_hill02", "M_hill08", "M_del002", "M_del005", "M_del010", "M_kin002", "M_kin005",
         "M_unrel")                                                       # the order of sim.leadlag_core
PAIRS_PER_CELL = {                                                         # P_f, written from the three keys
    "core": {**{m: 4 for m in ORDER}, "M_flat": 8},
    "ofat": {"M_ident": 4, "M_aff": 4, "M_hill08": 4, "M_del005": 4, "M_unrel": 4, "M_flat": 8},
    "mimic": {"M_ident": 8, "M_aff": 8, "M_hill02": 8, "M_hill08": 8, "M_del002": 4, "M_del005": 4, "M_del010": 4,
              "M_kin005": 2, "M_unrel": 2, "M_flat": 4},
}


def kind_of(name: str) -> str:
    return "mimic" if "mimic" in name else "ofat" if name.startswith("ofat") else "core"


def listing(name: str, r: int) -> list[tuple]:
    """The pairs of replicate r, written from the sentences of the keys: (index, mechanism, profile, slot, TF
    set, target set)."""
    per, out = PAIRS_PER_CELL[kind_of(name)], []
    for profile in ("sigmoid", "pulse"):
        for mechanism in ORDER:
            for i in range(per.get(mechanism, 0)):
                P_f = per[mechanism]
                if kind_of(name) == "mimic" and mechanism in ("M_ident", "M_aff", "M_hill02", "M_hill08"):
                    k = {"M_ident": 0, "M_aff": 1, "M_hill02": 2, "M_hill08": 3}[mechanism]
                    j = (4 * r * P_f + k * P_f + i) % 50
                else:
                    j = (r * P_f + i) % 50
                out.append((len(out), mechanism, profile, i, j, j))
    for i in range(per["M_flat"]):
        out.append((len(out), "M_flat", "", i, (r * per["M_flat"] + i) % 50, (r * per["M_flat"] + i) % 50))
    return out


# ----------------------------------------------------------------------------- designs
def test_design_names_tiers_and_replicate_counts():
    names = ("Design names: core, ofat1 to ofat9, mimic_B_plasma, mimic_mono_macro, fullmimic_B_plasma and m10; in "
             "Tier 2 core_n10000, countsplit_nb, countsplit_pois, mimic_AT2_AT1 and fullmimic_mono_macro.")
    assert names in SIM["leadlag_streams"]
    assert D.TIER1 == ("core",) + OFATS + ("mimic_B_plasma", "mimic_mono_macro", "fullmimic_B_plasma", "m10")
    assert D.TIER2 == ("core_n10000", "mimic_AT2_AT1", "fullmimic_mono_macro") and D.DESIGNS == D.TIER1 + D.TIER2
    assert [d.name for d in D.designs(1)] == list(D.TIER1) and [d.tier for d in D.designs(2)] == [2, 2, 2]
    for fragment, key in (("R = 100 datasets", "leadlag_core"), ("R = 100 per design", "leadlag_ofat"),
                          ("R = 250 datasets", "leadlag_mimic"), ("R = 50 datasets", "leadlag_mimic"),
                          ("R = 100; the design of mimic_B_plasma at n = N_L = 31,779", "leadlag_mimic"),
                          ("mimic_B_plasma (R = 250;", "leadlag_compute"),
                          ("fullmimic_B_plasma (R = 100;", "leadlag_compute"),
                          ("R = 50 (core_n10000)", "leadlag_tier2"),
                          ("all 6 distinct donor halves and 50 cell halves, R = 100", "leadlag_tier2")):
        assert fragment in SIM[key]
    R = {d.name: d.R for d in D.designs()}
    assert R == {"core": 100, **{o: 100 for o in OFATS}, "mimic_B_plasma": 250, "mimic_mono_macro": 50,
                 "fullmimic_B_plasma": 100, "m10": None, "core_n10000": 50, "mimic_AT2_AT1": 100,
                 "fullmimic_mono_macro": 100}
    # Tier 1 by hand: core, nine one-factor designs, the three mimic designs, three null and three alternative cells
    assert D.n_datasets(1) == 100 + 9 * 100 + 250 + 50 + 100 + 3 * 1085 + 3 * 200 == 5255
    assert D.n_datasets(2) == 250 and D.n_datasets() == 5505 and D.n_datasets(name="m10") == 3855
    assert len(D.blocks(1)) == 13 + 6 and len(D.blocks()) == 22 and len({b.label for b in D.blocks()}) == 22
    assert [(b.cell, b.R) for b in D.blocks(name="m10")] == [("H0_null", 1085), ("H0_late", 1085), ("H0_select", 1085),
                                                             ("H1_002", 200), ("H1_005", 200), ("H1_010", 200)]
    assert D.blocks(2, "core") == () and D.block("core") == D.blocks(name="core")[0]
    assert D.design("core") is D.design(D.design("core"))
    with pytest.raises(KeyError):
        D.design("countsplit_nb")                   # not in this registry
    for bad in (("m10",), ("core", "H0_null")):
        with pytest.raises(ValueError):
            D.block(*bad)


def test_geometry_of_the_core_and_one_change_per_one_factor_design():
    for fragment in ("n = 3,000 cells, D = 8 donors of equal size", "(V = 0.25)", "focal detection 0.30",
                     "skewed density Beta(0.6, 1.6)", "NB size 5", "Modes: oracle, gene-split and in-sample"):
        assert fragment in SIM["leadlag_core"]
    core = D.design("core")
    assert (core.kind, core.tier, core.key, core.lineage) == ("core", 1, "sim.leadlag_core", "B_plasma")
    assert (core.n, core.n_rule, core.donors, core.donor_sizes, core.density, core.cramers_v) == (
        3000, "fixed", 8, "equal", "beta", 0.25)
    assert (core.library, core.focal_detection, core.zero_inflation, core.factor, core.params) == (
        "lognormal", 0.30, 0.0, None, "core")
    assert core.modes == ("oracle", "gene-split", "in-sample") == D.MODES and core.row_class == "X"
    assert core.halves == () and core.first == 0 and core.libraries == ("lib_nondom",) and len(core.extra) == 0
    assert (D.BETA, D.NB_SIZE) == ((0.6, 1.6), 5)
    for fragment in ("1. uniform density;", "0.25% of the cells uniform in tau within (0.35, 0.55)", "3. n = 1,000;",
                     "4. D = 1;", "(V = 0.60)", "6. focal detection 0.10", "probability 0.1", "rho_lib = 0.365",
                     "from 0.369 to 0.581", "Mode: gene-split"):
        assert fragment in SIM["leadlag_ofat"]
    assert (D.SPARSE_SHARE, D.SPARSE_WINDOW, D.ZERO_INFLATION, D.RHO_LIB, D.NONLIBRARY_SHARE) == (
        0.0025, (0.35, 0.55), 0.1, 0.365, (0.369, 0.581))
    changed = {1: {"density": "uniform"}, 2: {"density": "sparse_window"}, 3: {"n": 1000},
               4: {"donors": 1, "cramers_v": None}, 5: {"cramers_v": 0.6}, 6: {"focal_detection": 0.1},
               7: {"zero_inflation": 0.1}, 8: {"library": "depth_trend"},
               9: {"library": "compositional", "libraries": ("lib_nondom", "lib_all")}}
    base = dataclasses.asdict(core)
    for k, change in changed.items():
        d = D.design(f"ofat{k}")
        got = {f: v for f, v in dataclasses.asdict(d).items() if v != base[f]}
        field, value = d.factor
        assert got == {"name": f"ofat{k}", "kind": "ofat", "key": "sim.leadlag_ofat", "modes": ("gene-split",),
                       "factor": (field, value), **change}
        assert change[field] == value and D.OFAT[k] == d.factor and d.params == "core"
    assert [d.name for d in D.designs() if d.calibrates_kappa] == ["core", "ofat1", "ofat2", "ofat3", "ofat5", "ofat6",
                                                                  "ofat7", "ofat8", "ofat9", "m10", "core_n10000"]
    m10 = D.design("m10")
    assert (m10.n, m10.donors, m10.density, m10.cramers_v, m10.lineage, m10.params) == (3000, 8, "beta", 0.25,
                                                                                        "B_plasma", "core")
    assert m10.modes == ("oracle", "gene-split") and "Modes: gene-split and oracle" in SIM["leadlag_m10"]
    big = D.design("core_n10000")
    assert (big.n, big.modes, big.kind, big.key, big.params) == (10000, ("oracle", "gene-split"), "core",
                                                                 "sim.leadlag_tier2", "core")


def test_mimic_designs_take_cells_and_donors_from_their_lineage():
    assert "n = 7,900 for B_plasma (N_L = 31,779) and 4,700 for mono_macro (N_L = 18,641)" in SIM["leadlag_mimic"]
    assert "(16 and 12, S1 values)" in SIM["leadlag_mimic"] and "n = N_L = 2,794" in SIM["leadlag_tier2"]
    assert "n_O = 3,052 for B_plasma, 3,050 for mono_macro and 3,270 for AT2_AT1" in SIM["leadlag_dgp"]
    assert "(B_plasma 0.597 / 0.403; mono_macro 0.389 / 0.431; AT2_AT1 0.716 / 0.284)" in SIM["leadlag_root"]
    assert {k: dataclasses.astuple(v)[1:] for k, v in D.LINEAGES.items()} == {
        "B_plasma": (31779, 16, 3052, 0.597, 0.403), "mono_macro": (18641, 12, 3050, 0.389, 0.431),
        "AT2_AT1": (2794, 4, 3270, 0.716, 0.284)}
    got = {n: (d.lineage, d.n, d.n_rule, d.donors, d.modes, d.halves, d.first, d.params, d.tier)
           for n, d in ((n, D.design(n)) for n in MIMICS)}
    both, gs = ("oracle", "gene-split"), ("gene-split",)
    assert got == {
        "mimic_B_plasma": ("B_plasma", 7900, "quarter", 16, both, (("donor", 100),), 100, "mimic_B_plasma", 1),
        "mimic_mono_macro": ("mono_macro", 4700, "quarter", 12, both, (("donor", 100), ("cell", 100)), 100,
                             "mimic_mono_macro", 1),
        "fullmimic_B_plasma": ("B_plasma", 31779, "full", 16, gs, (("donor", 100),), 0, "mimic_B_plasma", 1),
        "mimic_AT2_AT1": ("AT2_AT1", 2794, "full", 4, both, (("donor", 6), ("cell", 50)), 100, "mimic_AT2_AT1", 2),
        "fullmimic_mono_macro": ("mono_macro", 18641, "full", 12, gs, (("donor", 100),), 0, "mimic_mono_macro", 2)}
    for name in MIMICS:
        d = D.design(name)
        assert (d.donor_sizes, d.density, d.library, d.cramers_v, d.focal_detection) == ("lineage",) * 3 + (None,) * 2
        assert not d.calibrates_kappa and d.focal_time == "u_star" and d.row_class == "X"
        assert d.n_halves("donor") == dict(d.halves)["donor"] and d.n_halves("cell") == dict(d.halves).get("cell", 0)
    assert D.design("core").focal_time == "tau" and D.design("core").n_halves("donor") == 0
    assert [len(D.design(n).extra) for n in MIMICS] == [100, 50, 0, 100, 0]          # the first-100 rule
    # round(N_L / 4, -2), half up, against decimal arithmetic
    for N in list(range(0, 3000)) + [18641, 31779, 31800, 31799, 2794]:
        exact = int((Decimal(N) / 400).quantize(Decimal(1), rounding=decimal.ROUND_HALF_UP)) * 100
        assert D.quarter(N) == exact
    assert D.n_cells("mimic_B_plasma") == D.n_cells("mimic_B_plasma", 31779) == 7900
    assert D.n_cells("mimic_B_plasma", 20000) == 5000 and D.n_cells("fullmimic_B_plasma", 30001) == 30001
    assert D.n_cells("core", 31779) == 3000 and D.n_cells("ofat3") == 1000
    assert D.root_shares("core") == D.root_shares("m10") == D.root_shares("fullmimic_B_plasma") == (0.597, 0.403)
    assert D.root_shares("mimic_mono_macro") == (0.389, 0.431) and D.root_shares("mimic_AT2_AT1") == (0.716, 0.284)


# ----------------------------------------------------------------------------- cells and pairs
def test_focal_cells_and_pair_counts_of_the_keys():
    for fragment, key in (("P_f = 4 per cell and 8 for M_flat, so 88 focal pairs (176 genes) per dataset",
                           "leadlag_core"), ("Each profile cell holds 400 tests", "leadlag_core"),
                          ("(800 tests)", "leadlag_core"), ("so 48 pairs (96 genes) per dataset", "leadlag_ofat"),
                          ("Mechanisms: M_flat, M_ident, M_aff, M_hill08, M_del005 and M_unrel", "leadlag_ofat"),
                          ("x 2 profiles = 64 pairs, 32 with a pulse TF and 32 with a sigmoid TF", "leadlag_mimic"),
                          ("(24 pairs)", "leadlag_mimic"), ("(8 pairs)", "leadlag_mimic"),
                          ("4 for M_flat. Total 100 pairs (200 genes)", "leadlag_mimic")):
        assert fragment in SIM[key]
    assert len(D.MECHANISMS) == 11 and D.MECHANISMS == ORDER + ("M_flat",) and D.DELAY0 == ORDER[:4]
    assert D.PROFILES == ("sigmoid", "pulse") and D.N_SETS == 50
    assert {n: D.n_pairs(n) for n in D.DESIGNS} == {"core": 88, **{o: 48 for o in OFATS}, **{m: 100 for m in MIMICS},
                                                    "m10": 0, "core_n10000": 88}
    core = D.cells("core")
    assert len(core) == 21 and [c.pairs for c in core] == [4] * 20 + [8] and core[-1].id == "mechanism=M_flat"
    assert [c.id for c in core[:2]] == ["profile=sigmoid,mechanism=M_ident", "profile=sigmoid,mechanism=M_aff"]
    assert core[10].id == "profile=pulse,mechanism=M_ident" and core[4].pairs * D.design("core").R == 400
    assert D.mechanisms("ofat4") == ("M_ident", "M_aff", "M_hill08", "M_del005", "M_unrel", "M_flat")
    assert len(D.cells("ofat4")) == 11 and D.cells("m10") == () and D.mechanisms("m10") == ()
    assert "M_kin002" not in D.mechanisms("mimic_B_plasma") and len(D.mechanisms("mimic_B_plasma")) == 10
    for name in D.DESIGNS:
        if name != "m10":
            per = PAIRS_PER_CELL[kind_of(name)]
            assert {(c.mechanism, c.profile): c.pairs for c in D.cells(name)} == {
                **{(m, p): n for m, n in per.items() if m != "M_flat" for p in ("sigmoid", "pulse")},
                ("M_flat", ""): per["M_flat"]}
            assert D.cell(name, "M_flat").pairs == per["M_flat"]
    mimic = Counter()
    for p in D.pairs("mimic_B_plasma", 0):
        group = ("delay0" if p.mechanism in D.DELAY0 else "del" if "del" in p.mechanism else
                 "flat" if p.mechanism == "M_flat" else "kin_unrel")
        mimic[group] += 1
        mimic[group, p.profile] += 1
    assert (mimic["delay0"], mimic["delay0", "pulse"], mimic["delay0", "sigmoid"]) == (64, 32, 32)
    assert (mimic["del"], mimic["kin_unrel"], mimic["flat"], mimic["flat", ""]) == (24, 8, 4, 4)
    # each pair has its own two genes: 176, 96 and 200 focal genes, the TF of pair p at 2p and its target at 2p + 1
    for name, genes in (("core", 176), ("ofat7", 96), ("mimic_mono_macro", 200)):
        ps = D.pairs(name, 1)
        assert sorted([p.tf_gene for p in ps] + [p.target_gene for p in ps]) == list(range(genes))
        assert all(p.target_gene == p.tf_gene + 1 == 2 * p.index + 1 for p in ps)
    with pytest.raises(KeyError):
        D.cell("ofat1", "M_hill02", "pulse")
    with pytest.raises(ValueError):
        D.pairs("m10", 0)


def test_pair_layout_follows_the_indexing_sentences():
    assert "(r P_f + i) mod 50, i = 0..P_f - 1" in SIM["leadlag_mechanisms"]
    assert "50 TF sets per profile" in SIM["leadlag_mechanisms"]
    assert "50 target sets per (profile, mechanism)" in SIM["leadlag_mechanisms"]
    assert "(4 r P_f + k P_f + i) mod 50" in SIM["leadlag_mimic"]
    assert "(0 = M_ident, 1 = M_aff, 2 = M_hill02, 3 = M_hill08)" in SIM["leadlag_mimic"]
    for name in D.DESIGNS:
        if name == "m10":
            continue
        R = D.design(name).R
        for r in (0, 1, 2, 3, 13, 24, 25, R - 1):
            got = [dataclasses.astuple(p) for p in D.pairs(name, r)]
            assert got == listing(name, r)
            assert [p.index for p in D.pairs(name, r)] == list(range(D.n_pairs(name)))
    # by hand: core r = 13, slot 3: 13 x 4 + 3 = 55 -> 5; M_flat of the core r = 13, slot 7: 13 x 8 + 7 = 111 -> 11
    assert D.set_index("core", "M_del005", 13, 3) == 5 and D.set_index("core", "M_flat", 13, 7) == 11
    # mimic r = 3, M_hill02 (k = 2), slot 5: 4 x 3 x 8 + 2 x 8 + 5 = 117 -> 17; M_del010 r = 3, slot 2: 14
    assert D.set_index("mimic_B_plasma", "M_hill02", 3, 5) == 17
    assert D.set_index("mimic_B_plasma", "M_del010", 3, 2) == 14
    # mimic r = 249, M_hill08 (k = 3), slot 7: 7,968 + 24 + 7 = 7,999 -> 49; M_kin005 r = 249, slot 1: 499 -> 49
    assert D.set_index("mimic_B_plasma", "M_hill08", 249, 7) == 49
    assert D.set_index("mimic_B_plasma", "M_kin005", 249, 1) == 49
    p = D.pairs("mimic_B_plasma", 3)[21]            # sigmoid, M_hill02, slot 5
    assert dataclasses.astuple(p) == (21, "M_hill02", "sigmoid", 5, 17, 17)
    assert p.cell == "profile=sigmoid,mechanism=M_hill02"
    assert D.pairs("fullmimic_B_plasma", 7) == D.pairs("mimic_B_plasma", 7)       # the sets of mimic_B_plasma
    assert D.pairs("ofat3", 5)[-1].cell == "mechanism=M_flat" and D.pairs("ofat3", 5)[-1].profile == ""
    for bad in (("core", "M_ident", 0, 4), ("core", "M_ident", 0, -1), ("mimic_B_plasma", "M_kin005", 0, 2)):
        with pytest.raises(ValueError):
            D.set_index(*bad)
    with pytest.raises(KeyError):
        D.set_index("ofat1", "M_kin002", 0, 0)
    for r in (-1, 100, True, 1.0, None):
        with pytest.raises(ValueError):
            D.pairs("core", r)
    assert len(D.pairs("mimic_B_plasma", 249)) == 100
    with pytest.raises(ValueError):
        D.pairs("mimic_B_plasma", 250)


def test_delay0_tf_sets_are_disjoint_within_a_replicate_of_a_mimic_design():
    for name in MIMICS:
        used = set()
        for r in range(D.design(name).R):
            ps = D.pairs(name, r)
            assert all(p.tf_set == p.target_set and 0 <= p.tf_set < 50 for p in ps)
            for profile in D.PROFILES:
                sets = [p.tf_set for p in ps if p.profile == profile and p.mechanism in D.DELAY0]
                assert len(sets) == 32 == len(set(sets))                    # no two pooled pairs share a TF shape
                used.update(sets)
            for c in D.cells(name):                                         # distinct sets within every cell
                own = [p.tf_set for p in ps if (p.mechanism, p.profile) == (c.mechanism, c.profile)]
                assert len(own) == c.pairs == len(set(own))
        assert used == set(range(50))
    # in the core the mechanisms of a profile share the TF sets of the replicate: (r P_f + i) mod 50 in every cell
    for r in (0, 7, 99):
        by_cell = {}
        for p in D.pairs("core", r):
            by_cell.setdefault((p.profile, p.mechanism), []).append(p.tf_set)
        assert {tuple(v) for k, v in by_cell.items() if k[1] != "M_flat"} == {tuple((4 * r + i) % 50 for i in range(4))}
    # the default rule would repeat TF sets across the four delay-0 mechanisms of a mimic profile
    assert len({(3 * 8 + i) % 50 for _ in range(4) for i in range(8)}) == 8


def test_pools_and_cells_that_the_rules_name():
    for name in MIMICS:
        pool = D.delay0_pool(name)
        ps = D.pairs(name, 0)
        assert len(pool) == 64 and all(ps[i].mechanism in D.DELAY0 for i in pool)
        # by hand: 32 sigmoid pairs, then the 16 other profiled sigmoid pairs, then the 32 pulse pairs from 48
        assert pool == D.members(name, D.POOL_DELAY0) == D.members(name, D.POOL_LANDMARK)
        assert pool == tuple(range(32)) + tuple(range(48, 80))
        veto = [D.members(name, c) for c in D.veto_cells()]
        assert [len(v) for v in veto] == [8] * 8 and sorted(i for v in veto for i in v) == list(pool)
        pulse = [D.members(name, c) for c in D.pulse_cells()]
        assert [len(v) for v in pulse] == [8] * 4 and all(ps[i].profile == "pulse" for v in pulse for i in v)
        sigmoid = D.members(name, D.LANDMARK_SIGMOID)
        assert len(sigmoid) == 32 and sorted(sigmoid + tuple(i for v in pulse for i in v)) == list(pool)
        assert D.members(name, "mechanism=M_flat") == (96, 97, 98, 99)
        assert D.members(name, "profile=pooled,mechanism=M_del005") == D.members(name, "mechanism=M_del005")
        assert len(D.members(name, "profile=pooled,mechanism=M_del005")) == 8
    assert D.veto_cells() == tuple(f"profile={p},mechanism={m}" for p in ("sigmoid", "pulse")
                                   for m in ("M_ident", "M_aff", "M_hill02", "M_hill08"))
    assert D.pulse_cells() == tuple(f"pool=landmark,profile=pulse,mechanism={m}"
                                    for m in ("M_ident", "M_aff", "M_hill02", "M_hill08"))
    assert (D.POOL_DELAY0, D.POOL_LANDMARK, D.LANDMARK_SIGMOID) == (D.pool_id("delay0"), D.pool_id("landmark"),
                                                                    D.pool_id("landmark", "sigmoid"))
    assert len(D.delay0_pool("core")) == 32 and len(D.delay0_pool("ofat2")) == 24 and D.delay0_pool("m10") == ()
    assert [D.needs_landmark(c) for c in (D.POOL_DELAY0, D.POOL_LANDMARK, D.pulse_cells()[0], D.veto_cells()[0],
                                          D.LANDMARK_SIGMOID)] == [False, True, True, False, True]
    assert D.cell_id("M_flat") == "mechanism=M_flat"
    assert D.cell_id("M_aff", "pooled") == "profile=pooled,mechanism=M_aff"
    for call in (lambda: D.cell_id("M_flat", "pulse"), lambda: D.cell_id("M_x"), lambda: D.cell_id("M_aff", "ramp"),
                 lambda: D.pool_id("delay"), lambda: D.pool_id("delay0", "pulse"),
                 lambda: D.pool_id("landmark", "", "M_aff"), lambda: D.pool_id("landmark", "pulse", "M_del005"),
                 lambda: D.members("core", "pool=all"), lambda: D.members("core", "tau=0.05"),
                 lambda: D.members("core", "M_flat")):
        with pytest.raises(ValueError):
            call()


def test_rows_that_the_rules_read_and_classes():
    inputs, register = SIM["leadlag_switch_inputs"], SIM["switch_register"]["entries"]
    assert "its 8 mechanism x profile cells and the pooled delay-0 cell of fullmimic_B_plasma (R = 100)" in inputs
    assert "veto, the 4 pulse-profile cells of that pool" in inputs
    assert [e["rule_key"] for e in register[3:6]] == [D.RULES[4], D.RULES[5], D.RULES[6]]
    count = Counter((x.entry, x.role) for x in D.rule_rows())
    assert count == {(4, "named"): 6, (4, "veto"): 3, (5, "named"): 1, (5, "veto"): 9, (6, "named"): 1,
                     (6, "veto"): 4, (6, "reported"): 1}
    named5, = D.rule_rows(5, "named")
    assert dataclasses.astuple(named5) == (5, "named", "mimic_B_plasma", "pool=delay0", "M7", 250)
    assert named5.rule == "leadlag.m7_calls_rule"
    # the test counts of register entry 5: 64 pairs x 250 datasets, and 64 x 100 in the full-size design
    assert "16,000 tests" in register[4]["named_cells"] and "6,400 tests" in register[4]["veto_cells"]
    assert len(D.members(named5.design, named5.cell)) * named5.R == 16000
    full = [x for x in D.rule_rows(5, "veto") if x.design == "fullmimic_B_plasma"]
    assert len(full) == 1 and len(D.members(full[0].design, full[0].cell)) * full[0].R == 6400
    assert [x.cell for x in D.rule_rows(5, "veto")[:8]] == list(D.veto_cells())
    assert [(x.cell, x.method) for x in D.rule_rows(6)] == [("pool=landmark", "M8")] + [
        (c, "M8") for c in D.pulse_cells()] + [("pool=landmark,profile=sigmoid", "M8")]
    assert [(x.cell, x.R) for x in D.rule_rows(4, "veto")] == [("H0_null", 1085), ("H0_late", 1085),
                                                               ("H0_select", 1085)]
    assert all(x.method == "M10" and x.design == "m10" for x in D.rule_rows(4))
    with pytest.raises(KeyError):
        D.rule_rows(7)
    # classes
    assert "The gene-split cells are class D" in SIM["leadlag_m10"]
    assert "the oracle-mode rows of the same datasets are class P" in SIM["leadlag_m10"]
    assert [D.row_class("m10", m, "M10", "H1_002") for m in ("gene-split", "oracle")] == ["D", "P"]
    assert D.row_class("m10", "gene-split") == "D" and D.row_class("m10", "oracle", "M10u") == "P"
    gs = "gene-split"
    for x in D.rule_rows(5) + D.rule_rows(6):
        expected = "X" if x.role == "reported" else "D"
        assert D.row_class(x.design, gs, x.method, x.cell) == expected
        assert D.row_class(x.design, gs, x.method, x.cell, primary=False) == "X"      # a comparator, the placebo
        assert D.row_class("mimic_B_plasma", "oracle", x.method, x.cell) == "X"
        assert D.row_class("mimic_mono_macro", gs, x.method, x.cell) == "X"
    assert D.row_class("mimic_B_plasma", gs, "M7") == "D" and D.row_class("mimic_B_plasma", gs, "M8") == "D"
    for method, cell in (("M9", "pool=delay0"), ("M3", "pool=delay0"), ("M6", None), ("M8", "pool=delay0"),
                         ("M7", "pool=landmark"), ("M7", "profile=sigmoid,mechanism=M_del005"),
                         ("M7", "mechanism=M_flat"), ("M8", "profile=pulse,mechanism=M_ident")):
        assert D.row_class("mimic_B_plasma", gs, method, cell) == "X"
    assert D.row_class("fullmimic_B_plasma", gs, "M7", "pool=delay0") == "D"
    for method, cell in (("M7", "profile=pulse,mechanism=M_ident"), ("M8", "pool=landmark"), ("M9", None)):
        assert D.row_class("fullmimic_B_plasma", gs, method, cell) == "X"
    assert D.row_class("mimic_B_plasma", "two-group", "M7", "pool=delay0") == "X"
    assert {D.row_class(n, m) for n in ("core",) + OFATS + D.TIER2 + ("mimic_mono_macro",)
            for m in D.design(n).modes} == {"X"}
    for bad in (("core", "two-group"), ("ofat1", "oracle"), ("fullmimic_B_plasma", "oracle"), ("m10", "in-sample")):
        with pytest.raises(KeyError):
            D.row_class(*bad)


# ----------------------------------------------------------------------------- the global-test design
def test_cells_of_the_global_test_design_have_both_names():
    text = SIM["leadlag_m10"]
    assert ("R = 1,085 for each of the null cells H0_null, H0_late and H0_select and R = 200 for each of the "
            "alternative cells H1_0.02, H1_0.05 and H1_0.10") in text
    assert "replicate index zero-padded to 4 digits" in text
    assert [(c.name, c.key_name, c.R, c.null, c.delta, c.targets) for c in D.M10_CELLS] == [
        ("H0_null", "H0_null", 1085, True, None, "ordering"), ("H0_late", "H0_late", 1085, True, None, "late"),
        ("H0_select", "H0_select", 1085, True, None, "select"), ("H1_002", "H1_0.02", 200, False, 0.02, "responder"),
        ("H1_005", "H1_0.05", 200, False, 0.05, "responder"), ("H1_010", "H1_0.10", 200, False, 0.10, "responder")]
    for c in D.M10_CELLS:
        assert D.m10_cell(c.name) is c is D.m10_cell(c.key_name) and c.key_name in text
        assert D.store_label("m10", c.key_name) == D.store_label("m10", c.name) == f"sim.leadlag.m10.{c.name}"
        assert D.dataset_label("m10", c.R - 1, c.key_name) == f"sim.leadlag.m10.{c.name}.rep{c.R - 1:04d}"
        with pytest.raises(ValueError):
            D.dataset_label("m10", c.R, c.name)
    with pytest.raises(ValueError):                 # why two names: a label takes no '.' in a cell name
        labels.cell_label("leadlag", "m10", "H1_0.02")
    with pytest.raises(KeyError):
        D.m10_cell("H1_0.2")
    assert (D.WIDTH, D.WIDTH_M10) == (3, 4) and D.rep_width("m10") == 4
    assert {D.rep_width(n) for n in D.DESIGNS if n != "m10"} == {3}
    assert max(b.R for b in D.blocks() if b.design != "m10") - 1 < 10 ** D.WIDTH
    for fragment in ("100 screened E2 targets", "one pool of 300 pre-calibrated TF sets",
                     "a pool of 2,000 non-target genes", "4,000 pre-calibrated ordering-type sets",
                     "2,000 pre-calibrated sets", "3,000 ordering-type candidates", "Controls (m = 3), decoys (r = 3)"):
        assert fragment in text
    assert (D.M10_TARGETS, D.M10_TF_SETS, D.M10_POOL_GENES, D.M10_POOL_SETS, D.M10_LATE_SETS, D.M10_SELECT_CANDIDATES,
            D.M10_CONTROLS, D.M10_DECOYS) == (100, 300, 2000, 4000, 2000, 3000, 3, 3)


# ----------------------------------------------------------------------------- methods
def test_method_rows_with_their_draws():
    text = SIM["leadlag_methods"]
    for fragment in ("M1 (B = 200; one-sided and two-sided), M2 (B = 200), M3 (B = 200), M4 (B = 200), M5 IAAFT "
                     "(B = 200;", "M5z (B = 200), M6 (B = 200), M11 (B = 200), M12 (donor-cluster bootstrap from "
                     "donor-level sufficient statistics with the full-data curves fixed, B = 200), M13 (B = 200)",
                     "Core design, in-sample mode: theta_P point estimates only",
                     "for M_flat, M_ident and M_unrel: M3 also at h = 0.025 and h = 0.10",
                     "One-factor designs, gene-split mode: M1, M3, M6, theta_P, theta_S and r_res",
                     "In the first 100 datasets of a mimic design also M6",
                     "fullmimic_B_plasma, gene-split mode: M7, M8 and M9 only", "Lambda in {0.05, 0.10, 0.20}"):
        assert fragment in text

    def names(design, mode, r=None):
        return [x.name + ("/" + x.variant if x.variant else "") for x in D.methods(design, mode, r)]

    ten = ["M1", "M2", "M3", "M4", "M5", "M5z", "M6", "M11", "M12", "M13"]
    for name in ("core", "core_n10000"):
        assert names(name, "gene-split") == ten and names(name, "oracle") == ten + ["M3/size_formula"]
        assert {x.B for x in D.methods(name)} == {200} and {x.first for x in D.methods(name)} == {None}
        extra = D.method(name, "oracle", "M3", "size_formula")
        assert (extra.bandwidths, extra.mechanisms) == ((0.025, 0.1), ("M_flat", "M_ident", "M_unrel"))
        assert D.method(name, "oracle", "M3").bandwidths == (0.05,) and D.method(name, "oracle", "M3").mechanisms == ()
        assert D.estimates(name, "oracle") == D.estimates(name, "gene-split") == ("theta_P", "theta_S", "Delta_half",
                                                                                 "r_res")
    assert names("core", "in-sample") == [] and D.estimates("core", "in-sample") == ("theta_P",)
    for name in OFATS:
        assert names(name, None) == ["M1", "M3", "M6"] and {x.mode for x in D.methods(name)} == {"gene-split"}
        assert {x.B for x in D.methods(name)} == {200} and D.estimates(name, "gene-split") == ("theta_P", "theta_S",
                                                                                               "r_res")
    assert D.design("ofat9").libraries == ("lib_nondom", "lib_all")
    assert "ofat9 runs them under both libraries" in text
    # mimic designs: half-sample procedures on every dataset, M6, M3 and the placebo on the first 100
    for name, cell_halves in (("mimic_B_plasma", False), ("mimic_mono_macro", True), ("mimic_AT2_AT1", True)):
        always = ["M7", "M8", "M9"] + (["M7c"] if cell_halves else [])
        for mode in ("oracle", "gene-split"):
            assert names(name, mode, r=99) == always + ["M6", "M3"] and names(name, mode, r=100) == always
            assert D.estimates(name, mode) == ("theta_P", "theta_S", "Delta_half")
        placebo = ["M3", "M7"] + (["M7c"] if cell_halves else [])
        assert names(name, "two-group", r=0) == names(name, "two-group", r=99) == placebo
        assert names(name, "two-group", r=100) == [] and D.estimates(name, "two-group") == ("theta_P",)
        for x in D.methods(name, "two-group"):
            assert x.curves == ("adjusted", "unadjusted") and x.first == 100
        assert {x.curves for m in ("oracle", "gene-split") for x in D.methods(name, m)} == {("adjusted",)}
        assert {(x.name, x.B, x.first) for x in D.methods(name) if x.B} == {("M6", 200, 100), ("M3", 200, 100)}
    m7 = D.method("mimic_B_plasma", "gene-split", "M7")
    assert (m7.B, m7.first, m7.halves, m7.references) == (None, None, "donor", ("kish", "donors", "satterthwaite",
                                                                              "normal"))
    assert D.method("mimic_mono_macro", "oracle", "M7c").halves == "cell"
    assert [D.method("mimic_B_plasma", "gene-split", m).references for m in ("M8", "M9")] == [("kish",)] * 2
    for name in ("fullmimic_B_plasma", "fullmimic_mono_macro"):
        assert names(name, None) == ["M7", "M8", "M9"] and {x.mode for x in D.methods(name)} == {"gene-split"}
        assert {x.first for x in D.methods(name)} == {None}
    # the global test
    m10 = SIM["leadlag_m10"]
    for fragment in ("(h = 20, B_max = 1,999;", "M10u (200 sets of uniformly drawn pool genes",
                     "(B = 500; suffix .pigeonhole)", "(B = 500; suffix .targetboot)"):
        assert fragment in m10
    for mode in ("oracle", "gene-split"):
        assert [(x.name, x.B) for x in D.methods("m10", mode)] == [
            ("M10", 1999), ("M10_TF", 1999), ("M10_pair", 1999), ("M10u", 200), ("pigeonhole", 500),
            ("targetboot", 500)]
    assert (D.M10_H, D.M10_B_MAX, D.B_NULL, D.FIRST) == (20, 1999, 200, 100) and D.estimates("m10", "oracle") == ()
    # every row with draws has a stream, a half-sample row has halves of its kind and none of its own draws
    for name in D.DESIGNS:
        b = D.blocks(name=name)[0]
        for x in D.methods(name):
            assert x.mode in D.design(name).modes + ("two-group",) and x.runs(0)
            if x.B is None:
                assert x.halves in ("donor", "cell") and D.design(name).n_halves(x.halves) > 0
                with pytest.raises(ValueError):
                    b.streams(0).method(x.name)
            else:
                assert b.streams(0).method(x.name, two_group=x.mode == "two-group").startswith(b.dataset(0) + ".")
    with pytest.raises(KeyError):
        D.method("core", "in-sample", "M3")
    with pytest.raises(KeyError):
        D.method("ofat1", "gene-split", "M5")
    with pytest.raises(KeyError):
        D.estimates("ofat1", "oracle")


# ----------------------------------------------------------------------------- labels
B3 = D.streams("mimic_B_plasma", 3)
MM = D.streams("mimic_mono_macro", 49)
H1 = D.streams("m10", 199, "H1_0.02")

# (section, key, the text as the key prints it, the label built here)
EXAMPLES = [
    ("sim", "streams", "sim.leadlag.m10.H0_null.rep0017", D.dataset_label("m10", 17, "H0_null")),
    ("sim", "streams", "sim.leadlag.m10.graph", D.m10_stream("graph")),
    ("sim", "leadlag_streams", "sim.leadlag.m10.graph", D.m10_stream("graph")),
    ("sim", "leadlag_streams", "sim.leadlag.m10.tf_pool", D.m10_stream("tf_pool")),
    ("sim", "leadlag_streams", "sim.leadlag.m10.pool", D.m10_stream("pool")),
    ("sim", "leadlag_streams", "sim.leadlag.m10.late", D.m10_stream("late")),
    ("sim", "leadlag_streams", "sim.leadlag.m10.responders", D.m10_stream("responders")),
    ("sim", "leadlag_m10", "(stream sim.leadlag.m10.graph)", f"(stream {D.m10_stream('graph')})"),
    ("sim", "leadlag_m10", "(pool stream sim.leadlag.m10.tf_pool;", f"(pool stream {D.m10_stream('tf_pool')};"),
    ("sim", "leadlag_m10", "(stream sim.leadlag.m10.pool)", f"(stream {D.m10_stream('pool')})"),
    ("sim", "leadlag_m10", "(stream sim.leadlag.m10.late)", f"(stream {D.m10_stream('late')})"),
    ("sim", "leadlag_m10", "(stream sim.leadlag.m10.responders)", f"(stream {D.m10_stream('responders')})"),
]

# (section, key, the template as the key prints it, the values of its placeholders, the label built here)
TEMPLATES = [
    ("sim", "leadlag_streams", "sim.leadlag.<design>.calib", {"<design>": "ofat5"}, D.design_stream("ofat5", "calib")),
    ("sim", "leadlag_streams", "sim.leadlag.<design>.genes", {"<design>": "core"}, D.design_stream("core", "genes")),
    ("sim", "leadlag_streams", "sim.leadlag.<design>.focal", {"<design>": "mimic_mono_macro"},
     D.design_stream("mimic_mono_macro", "focal")),
    ("sim", "leadlag_dgp", "sim.leadlag.<design>.calib", {"<design>": "m10"}, D.design_stream("m10", "calib")),
    ("sim", "leadlag_dgp", "sim.leadlag.<design>.genes", {"<design>": "mimic_B_plasma"},
     D.design_stream("mimic_B_plasma", "genes")),
    ("sim", "leadlag_mechanisms", "sim.leadlag.<design>.focal", {"<design>": "core"}, D.design_stream("core", "focal")),
    ("sim", "leadlag_streams", "sim.leadlag.<design>.timing<r>", {"<design>": "fullmimic_B_plasma", "<r>": "1"},
     D.timing_label("fullmimic_B_plasma", 1)),
    ("sim", "leadlag_streams", "sim.leadlag.<design>.rep<rrr>", {"<design>": "mimic_B_plasma", "<rrr>": "249"},
     D.dataset_label("mimic_B_plasma", 249)),
    ("sim", "leadlag_core", "sim.leadlag.core.rep<rrr>", {"<rrr>": "007"}, D.dataset_label("core", 7)),
    ("sim", "leadlag_ofat", "sim.leadlag.ofat<k>.rep<rrr>", {"<k>": "9", "<rrr>": "099"}, D.dataset_label("ofat9", 99)),
    ("sim", "leadlag_mimic", "sim.leadlag.<design>.rep<rrr>.cells", {"<design>": "mimic_mono_macro", "<rrr>": "049"},
     MM.cells()),
    ("sim", "leadlag_pseudotime_modes", "sim.leadlag.<design>.rep<rrr>.halves",
     {"<design>": "mimic_B_plasma", "<rrr>": "003"}, B3.halves()),
    ("sim", "leadlag_pseudotime_modes", "sim.leadlag.<design>.rep<rrr>.half_root.<kind>.h<iii>",
     {"<design>": "mimic_B_plasma", "<rrr>": "003", "<kind>": "donor", "<iii>": "007"}, B3.half_root("donor", 7)),
    ("sim", "leadlag_pseudotime_modes", "sim.leadlag.<design>.rep<rrr>.cellhalves",
     {"<design>": "mimic_mono_macro", "<rrr>": "049"}, MM.halves("cell")),
    ("sim", "leadlag_methods", "sim.leadlag.<design>.rep<rrr>.two_group",
     {"<design>": "mimic_B_plasma", "<rrr>": "003"}, B3.two_group()),
    ("sim", "leadlag_streams", "sim.leadlag.m10.<cell>.rep<rrrr>", {"<cell>": "H0_select", "<rrrr>": "1084"},
     D.dataset_label("m10", 1084, "H0_select")),
    ("sim", "leadlag_m10", "sim.leadlag.m10.<cell>.rep<rrrr>.tfs", {"<cell>": "H1_002", "<rrrr>": "0199"},
     H1.m10("tfs")),
    ("sim", "leadlag_streams", "sim.leadlag.<design>.<cell id>.mcboot.<table>",
     {"<design>": "mimic_B_plasma", "<cell id>": "pool=delay0", "<table>": "mimic"},
     D.mcboot_label("mimic_B_plasma", D.POOL_DELAY0, D.TABLE["mimic_B_plasma"])),
    ("sim", "leadlag_streams", "sim.leadlag.<design>.<cell id>.mcboot.<table>.<contrast>",
     {"<design>": "core", "<cell id>": "mechanism=M_unrel", "<table>": "core", "<contrast>": "profile_diff"},
     D.contrast_label("core", "M_unrel", D.TABLE["core"])),
    ("sim", "leadlag_mc_ci", "sim.leadlag.core.profile=pulse,mechanism=M_ident.mcboot.<table>", {"<table>": "core"},
     D.mcboot_label("core", D.cell_id("M_ident", "pulse"), "core")),
    ("sim", "streams", "sim.leadlag.core.profile=pulse,mechanism=M_ident.mcboot.<table>", {"<table>": "size_formula"},
     D.mcboot_label("core", "profile=pulse,mechanism=M_ident", "size_formula")),
]


@pytest.mark.parametrize("section, key, printed, built", EXAMPLES)
def test_example_labels_of_the_keys_character_by_character(section, key, printed, built):
    assert printed in P[section][key] and built == printed


@pytest.mark.parametrize("section, key, template, fills, built", TEMPLATES)
def test_label_templates_of_the_keys(section, key, template, fills, built):
    assert template in P[section][key]
    for placeholder, value in fills.items():
        assert placeholder in template
        template = template.replace(placeholder, value)
    assert "<" not in template and built == template


def test_replicate_suffixes_in_the_order_of_the_stream_key():
    key = SIM["leadlag_streams"]
    listed = ("with the suffixes .cells (mimic cell draws), .halves, .half_root.<kind>.h<iii>, .cellhalves, "
              ".two_group, .two_group.<kind>.h<iii>, .two_group_expected, .<method> (null and bootstrap draws of "
              "each method) and .split (Tier 2)")
    assert listed in key
    d = B3.dataset
    assert d == "sim.leadlag.mimic_B_plasma.rep003"
    got = [B3.cells(), B3.halves("donor"), B3.half_root("cell", 99), B3.halves("cell"), B3.two_group(),
           B3.two_group("donor", 0), B3.two_group_expected(), B3.method("M5z")]
    assert [x[len(d):] for x in got] == [".cells", ".halves", ".half_root.cell.h099", ".cellhalves", ".two_group",
                                         ".two_group.donor.h000", ".two_group_expected", ".M5z"]
    assert [B3.method(m)[len(d):] for m in D.DRAWING] == [".M1", ".M2", ".M3", ".M4", ".M5", ".M5z", ".M6", ".M11",
                                                          ".M12", ".M13"]
    assert B3.method("M3", two_group=True) == d + ".two_group.M3"            # the method on the placebo
    listed = "with the suffixes .tfs, .reg, .select, .match, .decoy, .perm.<method>, .m10u, .pigeonhole and .targetboot"
    assert listed in key and "suffix .perm.<method>" in SIM["leadlag_m10"]
    h = H1.dataset
    assert h == "sim.leadlag.m10.H1_002.rep0199"
    got = [H1.m10(s) for s in ("tfs", "reg", "select", "match", "decoy")] + [H1.perm("M10_pair"), H1.m10("m10u"),
                                                                             H1.m10("pigeonhole"), H1.m10("targetboot")]
    assert [x[len(h):] for x in got] == [".tfs", ".reg", ".select", ".match", ".decoy", ".perm.M10_pair", ".m10u",
                                         ".pigeonhole", ".targetboot"]
    assert [H1.method(m)[len(h):] for m in ("M10", "M10_TF", "M10_pair", "M10u", "pigeonhole", "targetboot")] == [
        ".perm.M10", ".perm.M10_TF", ".perm.M10_pair", ".m10u", ".pigeonhole", ".targetboot"]
    assert D.streams("core", 7) == D.block("core").streams(7) == D.Streams("sim.leadlag.core.rep007")
    # the half token is that of the application labels
    assert B3.half_root("donor", 7).endswith(app.half_root("B_plasma", "donor", 7).split("B_plasma")[1])


def test_labels_that_were_run_for_the_shared_layer():
    assert D.dataset_label("core", 7) == "sim.leadlag.core.rep007"
    assert B3.half_root("donor", 7) == "sim.leadlag.mimic_B_plasma.rep003.half_root.donor.h007"
    assert B3.method("M3") == "sim.leadlag.mimic_B_plasma.rep003.M3" and B3.halves().endswith("rep003.halves")
    assert D.mcboot_label("core", "profile=pulse,mechanism=M_ident", "size") == (
        "sim.leadlag.core.profile=pulse,mechanism=M_ident.mcboot.size")
    assert D.design_stream("core", "calib") == "sim.leadlag.core.calib"
    assert D.timing_label("core") == "sim.leadlag.core.timing0"
    assert D.timing_label("m10", 1, "H1_0.05") == "sim.leadlag.m10.H1_005.timing1"
    assert D.cell_label("core") == D.store_label("core") == D.design("core").label == "sim.leadlag.core"
    assert D.cell_label("core", D.cell_id("M_ident", "pulse")) == "sim.leadlag.core.profile=pulse,mechanism=M_ident"
    assert D.mcboot_label("m10", "H1_0.10", "m10") == "sim.leadlag.m10.H1_010.mcboot.m10"
    assert D.mcboot_label("mimic_B_plasma", D.pulse_cells()[0], "mimic") == (
        "sim.leadlag.mimic_B_plasma.pool=landmark,profile=pulse,mechanism=M_ident.mcboot.mimic")
    assert D.TABLE == {"core": "core", **{o: "ofat" for o in OFATS}, "mimic_B_plasma": "mimic",
                       "mimic_mono_macro": "mimic", "fullmimic_B_plasma": "mimic", "m10": "m10",
                       **{t: "tier2" for t in D.TIER2}}
    # seeds of five labels, pinned so that a later change of a label is noticed
    assert {x: common.seed_for(x) for x in (
        D.dataset_label("core", 7), D.dataset_label("m10", 17, "H1_0.02"), B3.half_root("donor", 7),
        D.design_stream("core", "focal"), D.mcboot_label("mimic_B_plasma", D.POOL_DELAY0, "mimic"))} == {
        "sim.leadlag.core.rep007": 4250330276574317847,
        "sim.leadlag.m10.H1_002.rep0017": 4661661688193106568,
        "sim.leadlag.mimic_B_plasma.rep003.half_root.donor.h007": 5784502056686739572,
        "sim.leadlag.core.focal": 8161831624126296262,
        "sim.leadlag.mimic_B_plasma.pool=delay0.mcboot.mimic": 6447379583800579862}


def all_labels() -> dict[str, tuple]:
    """Every label of the design at the first and the last replicate of each block: label -> (scenario, cell,
    kind, r, suffix) as ``labels.parse`` must read it."""
    out: dict[str, tuple] = {}

    def add(label, scenario, cell, kind, r, suffix):
        assert label not in out, label
        out[label] = (scenario, cell, kind, r, tuple(suffix))

    for d in D.designs():
        for purpose in D.DESIGN_STREAMS:
            add(D.design_stream(d.name, purpose), d.name, purpose, "", None, ())
    for purpose in D.M10_STREAMS:
        add(D.m10_stream(purpose), "m10", purpose, "", None, ())
    for b in D.blocks():
        d = D.design(b.design)
        add(b.label, b.design, b.cell, "", None, ())
        add(D.timing_label(b.design, 0, b.cell), b.design, b.cell, "timing", 0, ())
        for r in (0, b.R - 1):
            s = b.streams(r)
            add(s.dataset, b.design, b.cell, "rep", r, ())
            if d.kind == "m10":
                for suffix in D.M10_SUFFIXES:
                    add(s.m10(suffix), b.design, b.cell, "rep", r, (suffix,))
                for m in D.M10_TESTS:
                    add(s.perm(m), b.design, b.cell, "rep", r, ("perm", m))
                continue
            add(s.cells(), b.design, None, "rep", r, ("cells",))
            add(s.two_group(), b.design, None, "rep", r, ("two_group",))
            add(s.two_group_expected(), b.design, None, "rep", r, ("two_group_expected",))
            for m in D.DRAWING:
                add(s.method(m), b.design, None, "rep", r, (m,))
                add(s.method(m, two_group=True), b.design, None, "rep", r, ("two_group", m))
            for kind, token in (("donor", "halves"), ("cell", "cellhalves")):
                add(s.halves(kind), b.design, None, "rep", r, (token,))
                for half in (0, 99):
                    h = f"h{half:03d}"
                    add(s.half_root(kind, half), b.design, None, "rep", r, ("half_root", kind, h))
                    add(s.two_group(kind, half), b.design, None, "rep", r, ("two_group", kind, h))
        cells = [c.name for c in D.M10_CELLS] if d.kind == "m10" else (
            [c.id for c in D.cells(d.name)] + [D.cell_id(m, "pooled") for m in D.mechanisms(d.name) if m != "M_flat"]
            + [D.POOL_DELAY0, D.POOL_LANDMARK, D.LANDMARK_SIGMOID] + list(D.pulse_cells()))
        for c in cells if b.cell in (None, "H0_null") else []:
            add(D.mcboot_label(d.name, c, D.TABLE[d.name]), d.name, c, "mcboot", None, (D.TABLE[d.name],))
        for m in D.mechanisms(d.name):
            if m != "M_flat":
                add(D.contrast_label(d.name, m, D.TABLE[d.name]), d.name, f"mechanism={m}", "mcboot", None,
                    (D.TABLE[d.name], "profile_diff"))
    return out


def test_every_label_parses_back_and_is_distinct():
    made = all_labels()
    assert len(made) > 1500
    for label, (scenario, cell, kind, r, suffix) in made.items():
        p = labels.parse(label)
        assert p.label == label and p.component == "leadlag"
        assert (p.scenario, p.cell, p.kind, p.r, p.suffix) == (scenario, cell, kind, r, suffix)
        assert p.width == ((4 if scenario == "m10" else 3) if kind == "rep" else None)
        if kind == "mcboot" and cell and "=" in cell:
            assert labels.cell_id(p.factors) == cell
    assert len({common.seed_for(x) for x in made}) == len(made)
    assert labels.parse(D.streams("m10", 17, "H0_null").perm("M10_TF")).cell_label == D.store_label("m10", "H0_null")


def test_store_of_each_block(tmp_path):
    paths = {b.label: store.Store(tmp_path, b.label).path.relative_to(tmp_path).as_posix() for b in D.blocks()}
    assert paths["sim.leadlag.core"] == "leadlag/core.parquet"
    assert paths["sim.leadlag.mimic_B_plasma"] == "leadlag/mimic_B_plasma.parquet"
    assert paths["sim.leadlag.m10.H0_null"] == "leadlag/m10/H0_null.parquet"
    assert paths["sim.leadlag.m10.H1_002"] == "leadlag/m10/H1_002.parquet"
    assert len(set(paths.values())) == 22 and not list(tmp_path.iterdir())
    assert [b.label for b in D.blocks(name="ofat9")] == ["sim.leadlag.ofat9"] == [D.store_label("ofat9")]


@pytest.mark.parametrize("call", [
    lambda: D.dataset_label("core", 100), lambda: D.dataset_label("core", -1), lambda: D.dataset_label("core", True),
    lambda: D.dataset_label("mimic_mono_macro", 50), lambda: D.dataset_label("m10", 200, "H1_0.02"),
    lambda: D.dataset_label("m10", 0), lambda: D.dataset_label("core", 0, "H0_null"),
    lambda: D.store_label("m10"), lambda: D.cell_label("core", "calib"), lambda: D.cell_label("core", "tau=0.10"),
    lambda: D.design_stream("core", "graph"), lambda: D.m10_stream("calib"), lambda: D.timing_label("core", -1),
    lambda: B3.halves("donors"), lambda: B3.half_root("donor", 1000), lambda: B3.half_root("Cell", 0),
    lambda: B3.two_group("donor"), lambda: B3.two_group(None, 3), lambda: B3.method("M7"), lambda: B3.method("m3"),
    lambda: H1.method("M10", two_group=True), lambda: H1.m10("perm"), lambda: H1.perm("M10u"),
    lambda: D.mcboot_label("core", "profile=ramp mechanism"), lambda: D.contrast_label("core", "M_x", "core"),
])
def test_refused_labels(call):
    with pytest.raises(ValueError):
        call()


def test_unknown_names():
    for call in (lambda: D.dataset_label("ofat10", 0), lambda: D.dataset_label("m10", 0, "H1_0.2"),
                 lambda: D.design_stream("plasmode", "calib"), lambda: D.methods("countsplit_pois"),
                 lambda: D.cells("mimic")):
        with pytest.raises(KeyError):
            call()


def test_tokens_of_windows_and_bandwidths():
    assert D.WINDOWS == (0.05, 0.1, 0.2) and D.BANDWIDTHS == (0.025, 0.05, 0.1)
    assert (D.H, D.LAMBDA_DEFAULT) == (0.05, 0.1)
    assert [D.window_token(v) for v in D.WINDOWS] == ["L005", "L010", "L020"]
    assert [D.bandwidth_token(v) for v in D.BANDWIDTHS] == ["h0025", "h005", "h010"]
    assert D.window_token is app.window_token and D.bandwidth_token is app.bandwidth_token
    assert D.KINDS == ("donor", "cell") == app.KINDS
    assert "The default is 0.10" in P["leadlag"]["lambda_rule"]
    # the tokens are label tokens: a unit or a stream may carry them
    assert labels.sub(D.dataset_label("core", 0), "M3", D.window_token(0.2), D.bandwidth_token(0.025)) == (
        "sim.leadlag.core.rep000.M3.L020.h0025")
