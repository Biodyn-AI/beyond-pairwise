"""Tests of the cell and stream names of ``sim.streams`` (``sagmb.sim.labels``).

* every complete example label that the keys print, built here and compared character by character, and label
  templates of the component stream clauses with their placeholders filled;
* value tokens follow the type passed (0 against 0.0, 0.10 written 0.1), numpy scalars give the token of the
  Python number, booleans and strings that read as numbers are refused;
* parsing: the parts of cell, dataset, timing and resampling labels, the round trip, labels outside the grammar;
* the seeds of five labels, pinned as integers, so that a later change of a label is noticed.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_labels.py``
"""
from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from sagmb import common
from sagmb.common import PRESPECIFIED as P
from sagmb.sim import labels as L

S0 = [("J", 8), ("nbar", 200), ("tau", 0.05), ("rho0", 0.3), ("pair", "median")]
ARM_A = [("arm", "A"), ("rho", 0.2), ("rel_x", 0.10), ("rel_y", 0.8), ("omega", 0)]
ARM_E = [("arm", "E"), ("rho", 0), ("rel_x", 0.25), ("rel_y", 0.8), ("pi", 0.05)]
DVAR = [("n", 50), ("pair", "0.05_0.5"), ("rho", 0)]
M10, S5, S4A = L.cell_label("leadlag", "m10"), L.cell_label("cond", "s5"), L.cell_label("cond", "s4a")

# (section, key, the text as the key prints it, the label built here)
EXAMPLES = [
    ("sim", "streams", "sim.cond.arm=null.rep0017", L.dataset_label("cond", "s5", [("arm", "null")], 17, 4)),
    ("sim", "streams", "Delta_sub=1.0,rho0=0,s_pi=1.0", L.cell_id([("Delta_sub", 1.0), ("rho0", 0), ("s_pi", 1.0)])),
    ("sim", "streams", "arm=A,rho=0.2,rel_x=0.1,rel_y=0.8,omega=0", L.cell_id(ARM_A)),
    ("sim", "streams", "sim.leadlag.m10.H0_null.rep0017",
     L.dataset_label("leadlag", "m10", "H0_null", 17, L.rep_width("leadlag", "m10"))),
    ("sim", "streams", "sim.leadlag.plasmode.B_plasma.link=hill02,delta=0.05.rep017",
     L.dataset_label("leadlag", "plasmode.B_plasma", [("link", "hill02"), ("delta", 0.05)], 17, 3)),
    ("sim", "streams", "sim.assoc.arm=A,rho=0.2,rel_x=0.1,rel_y=0.8,omega=0.rep0017",
     L.dataset_label("assoc", None, ARM_A, 17, L.rep_width("assoc"))),
    ("sim", "streams", "sim.cond.s5.profiles", L.sub(S5, "profiles")),
    ("sim", "streams", "sim.leadlag.m10.graph", L.sub(M10, "graph")),
    ("sim", "streams", "switch.leadlag_lambda.0.05.mcboot", L.switch_label("leadlag_lambda", 0.05)),
    ("sim", "streams", "switch.cond_fdr_claim.T2.mcboot", L.switch_label("cond_fdr_claim", "T2")),
    ("sim", "streams", "switch.cond_fdr_claim.point_null_T1.mcboot", L.switch_label("cond_fdr_claim", "point_null_T1")),
    ("sim", "cond_generator", "sim.cond.arm=null.rep0017", L.dataset_label("cond", None, "arm=null", 17, 4)),
    ("sim", "cond_s4a", "sim.cond.s4a.graph", L.sub(S4A, "graph")),
    ("sim", "cond_s4a", "sim.cond.s4a.truth", L.sub(S4A, "truth")),
    ("sim", "cond_s5", "sim.cond.s5.profiles", L.sub(S5, "profiles")),
    ("sim", "cond_metrics", "J=8,nbar=200,tau=0.05,rho0=0.3,pair=median", L.cell_id(S0)),
    ("sim", "cond_metrics", "factor=ii,rho0=0.3", L.cell_id([("factor", "ii"), ("rho0", 0.3)])),
    ("sim", "cond_metrics", "Delta_ab=1.0,arm=without,rho0=0",
     L.cell_id([("Delta_ab", 1.0), ("arm", "without"), ("rho0", 0)])),
    ("sim", "leadlag_streams", "sim.leadlag.m10.tf_pool", L.sub(M10, "tf_pool")),
    ("sim", "leadlag_streams", "sim.leadlag.m10.responders", L.sub(M10, "responders")),
    ("sim", "leadlag_mc_ci", "sim.leadlag.core.profile=pulse,mechanism=M_ident.mcboot",
     L.mcboot_label(L.cell_label("leadlag", "core", [("profile", "pulse"), ("mechanism", "M_ident")]))),
    ("sim", "assoc_grid", "arm=E,rho=0,rel_x=0.25,rel_y=0.8,pi=0.05", L.cell_id(ARM_E)),
]

# (section, key, the template as the key prints it, the values of its placeholders, the label built here)
TEMPLATES = [
    ("sim", "streams", "switch.assoc_kappa_se.<unit>.mcboot", {"<unit>": "pool=P-latent,level=0.25"},
     L.switch_label("assoc_kappa_se", L.cell_id([("pool", "P-latent"), ("level", 0.25)]))),
    ("sim", "cond_generator", "sim.cond.<scenario>.<cell id>.rep<rrrr>",
     {"<scenario>": "s0", "<cell id>": "J=4,nbar=50,tau=0,rho0=0,pair=low", "<rrrr>": "2999"},
     L.dataset_label("cond", "s0", [("J", 4), ("nbar", 50), ("tau", 0), ("rho0", 0), ("pair", "low")], 2999,
                     L.rep_width("cond"))),
    ("sim", "cond_dvar", "sim.cond.dvar.<cell id>.mcboot", {"<cell id>": "n=50,pair=0.05_0.5,rho=0"},
     L.mcboot_label(L.cell_label("cond", "dvar", DVAR))),
    ("sim", "cond_compute", "sim.cond.<scenario>.<cell id>.timing<r>",
     {"<scenario>": "s0", "<cell id>": "J=8,nbar=200,tau=0.05,rho0=0.3,pair=median", "<r>": "19"},
     L.timing_label(L.cell_label("cond", "s0", S0), 19)),
    ("sim", "leadlag_streams", "sim.leadlag.plasmode.<lineage>.link=<link>,delta=<delta>.rep<rrr>",
     {"<lineage>": "AT2_AT1", "<link>": "affine", "<delta>": "0.0", "<rrr>": "007"},
     L.dataset_label("leadlag", "plasmode.AT2_AT1", [("link", "affine"), ("delta", 0.0)], 7, 3)),
    ("sim", "leadlag_streams", "sim.leadlag.<design>.<cell id>.mcboot.<table>.<contrast>",
     {"<design>": "core", "<cell id>": "mechanism=M_ident", "<table>": "core", "<contrast>": "profile_diff"},
     L.mcboot_label(L.cell_label("leadlag", "core", [("mechanism", "M_ident")]), "core", "profile_diff")),
    ("sim", "motifs_streams", "sim.motifs.<arm>.<cell>.rep<rrr>.<part>",
     {"<arm>": "M", "<cell>": "k03_phi025", "<rrr>": "029", "<part>": "counts"},
     L.sub(L.dataset_label("motifs", "M", "k03_phi025", 29, L.rep_width("motifs")), "counts")),
    ("sim", "motifs_streams", "sim.motifs.<arm>.<cell>.timing0.pit_pilot.k<kk>.<jj>",
     {"<arm>": "CLO", "<cell>": "phi100", "<kk>": "05", "<jj>": "03"},
     L.sub(L.timing_label(L.cell_label("motifs", "CLO", "phi100"), 0), "pit_pilot", L.indexed("k", 5, 2),
           L.indexed("", 3, 2))),
    ("sim", "assoc_grid", "sim.assoc.<cell>.rep<iiii>",
     {"<cell>": "arm=E,rho=0,rel_x=0.25,rel_y=0.8,pi=0.05", "<iiii>": "0699"},
     L.dataset_label("assoc", None, ARM_E, 699, 4)),
    ("shared", "streams", "leadlag.half_root.<lineage>.<kind>.h<iii>",
     {"<lineage>": "B_plasma", "<kind>": "donor", "<iii>": "007"},
     L.sub("leadlag.half_root", "B_plasma", "donor", L.indexed("h", 7, 3))),
]


@pytest.mark.parametrize("section, key, printed, built", EXAMPLES)
def test_example_labels_of_the_keys_character_by_character(section, key, printed, built):
    assert printed in P[section][key]
    assert built == printed


@pytest.mark.parametrize("section, key, template, fills, built", TEMPLATES)
def test_label_templates_of_the_stream_clauses(section, key, template, fills, built):
    assert template in P[section][key]
    for placeholder, value in fills.items():
        assert placeholder in template
        template = template.replace(placeholder, value)
    assert "<" not in template and built == template


def test_sub_streams_scenario_and_width_rules():
    d = L.dataset_label("assoc", None, ARM_E, 3, 4)
    assert all(clause in P["sim"]["streams"] for clause in ("'.half.h<iii>'", "'.split.r<rr>'", "'.boot.b<bbb>'"))
    assert L.sub(d, "half", L.indexed("h", 7, 3)) == d + ".half.h007"
    assert L.sub(d, "split", L.indexed("r", 49, 2)) == d + ".split.r49"
    assert L.sub(d, "boot", L.indexed("b", 12, 3)) == d + ".boot.b012" and L.sub(d, "M3") == d + ".M3"
    full = [("arm", "full"), ("delta_1", 0.15), ("J", 8), ("nbar", 200), ("tau", 0.05)]
    assert L.dataset_label("cond", "s3", full, 1, 4) == "sim.cond.arm=full,delta_1=0.15,J=8,nbar=200,tau=0.05.rep0001"
    s6 = [("Delta_ab", 1.0), ("arm", "with"), ("rho0", 0)]              # the arm is not the first factor
    assert L.cell_label("cond", "s6", s6) == "sim.cond.s6.Delta_ab=1.0,arm=with,rho0=0"
    assert L.cell_label("leadlag", "core") == "sim.leadlag.core"        # a design with a single cell
    assert L.cell_label("cond", "s0", L.cell_id(S0)) == L.cell_label("cond", "s0", dict(S0))
    assert [L.rep_width(c) for c in L.COMPONENTS] == [4, 3, 3, 4]
    for bad in (("x", "s0", "A", 0, 4), ("cond", None, None, 0, 4), ("cond", "s0", "tau=0.10", 0, 4),
                ("cond", "s0", S0, 0, 2), ("cond", "s0", S0, 10000, 4), ("cond", "s0", S0, True, 4)):
        with pytest.raises(ValueError):
            L.dataset_label(*bad)


# ----------------------------------------------------------------------------- value tokens
def test_value_tokens_follow_the_type_not_the_value():
    values = (0, 0.0, 1, 1.0, 0.10, 0.05, 200, 1e-05, -0.5, 0.30)
    assert [L.value_token(v) for v in values] == ["0", "0.0", "1", "1.0", "0.1", "0.05", "200", "1e-05", "-0.5",
                                                  "0.3"]
    assert "(0.0, 0.02, 0.05 and 0.1)" in P["sim"]["leadlag_streams"]
    assert [L.value_token(v) for v in (0.0, 0.02, 0.05, 0.10)] == ["0.0", "0.02", "0.05", "0.1"]
    assert [L.value_token(v) for v in ("median", "0.05_0.5", "P-latent")] == ["median", "0.05_0.5", "P-latent"]
    for py, npv in ((0, np.int64(0)), (16, np.int32(16)), (4, np.uint8(4)), (0.10, np.float64(0.10)),
                    (1.0, np.float64(1.0)), (0.0, np.float64(0))):          # numpy scalars
        assert L.value_token(npv) == L.value_token(py)
    assert L.cell_id({"J": np.int64(8), "tau": np.float64(0.05)}) == "J=8,tau=0.05"
    assert [type(v) for _, v in L.parse_cell_id("Delta_sub=1.0,rho0=0,pair=low")] == [float, int, str]


@pytest.mark.parametrize("bad", [True, False, np.bool_(True), np.float32(0.1), Fraction(1, 10), Decimal("0.1"), None,
                                 float("nan"), float("inf"), "0.10", "1", "1e-3", "", "a b", "a,b", "a=b", "a.b"])
def test_refused_value_tokens(bad):
    with pytest.raises((TypeError, ValueError)):
        L.value_token(bad)


# ----------------------------------------------------------------------------- parsing
PARSED = {
    "sim.cond.s0.J=8,nbar=200,tau=0.05,rho0=0.3,pair=median.rep0017":
        ("cond", "s0", "J=8,nbar=200,tau=0.05,rho0=0.3,pair=median", "rep", 17, 4, ()),
    "sim.cond.arm=null.rep0017.jk": ("cond", None, "arm=null", "rep", 17, 4, ("jk",)),
    "sim.leadlag.plasmode.B_plasma.link=hill02,delta=0.05.rep017":
        ("leadlag", "plasmode.B_plasma", "link=hill02,delta=0.05", "rep", 17, 3, ()),
    "sim.leadlag.core.rep017.half_root.donor.h007": ("leadlag", "core", None, "rep", 17, 3,
                                                     ("half_root", "donor", "h007")),
    "sim.motifs.M.k03_phi000.rep017.n4.k05.rep0003": ("motifs", "M", "k03_phi000", "rep", 17, 3,
                                                      ("n4", "k05", "rep0003")),
    "sim.motifs.CLO.phi100.timing0.pit_pilot.k05.03": ("motifs", "CLO", "phi100", "timing", 0, None,
                                                       ("pit_pilot", "k05", "03")),
    "sim.leadlag.core.profile=pulse,mechanism=M_ident.mcboot.core.profile_diff":
        ("leadlag", "core", "profile=pulse,mechanism=M_ident", "mcboot", None, None, ("core", "profile_diff")),
    "sim.cond.s4a.A": ("cond", "s4a", "A", "", None, None, ()),
}


@pytest.mark.parametrize("label", list(PARSED))
def test_parse_round_trip(label):
    p = L.parse(label)
    assert (p.component, p.scenario, p.cell, p.kind, p.r, p.width, p.suffix) == PARSED[label]
    assert p.label == label
    if p.kind == "rep":
        assert L.sub(L.dataset_label(p.component, p.scenario, p.cell, p.r, p.width), *p.suffix) == label


def test_parse_types_the_factors_and_reads_every_label_built_above():
    p = L.parse("sim.assoc.arm=A,rho=0.2,rel_x=0.1,rel_y=0.8,omega=0.rep0017")
    assert p.factors == (("arm", "A"), ("rho", 0.2), ("rel_x", 0.1), ("rel_y", 0.8), ("omega", 0))
    assert [type(v) for _, v in p.factors] == [str, float, float, float, int] and L.cell_id(p.factors) == p.cell
    assert p.cell_label == "sim.assoc.arm=A,rho=0.2,rel_x=0.1,rel_y=0.8,omega=0" and L.parse(M10).factors == ()
    built = [b for *_, b in EXAMPLES + TEMPLATES
             if b.startswith("sim.") and (".rep" in b or ".timing" in b or ".mcboot" in b)]
    assert len(built) >= 12 and all(L.parse(label).label == label for label in built)


@pytest.mark.parametrize("label", [
    "sim.cond.s3.arm=full,delta_1=0.15,J=8,nbar=200,tau=0.05.rep0001",      # the scenario is omitted before arm=
    "sim.cond.s0.J=8,nbar=200,tau=0.10,rho0=0.3,pair=median.rep0017",       # 0.10 is written 0.1
    "sim.cond.s0.J=08,nbar=200,tau=0,rho0=0.3,pair=median.rep0017",         # an integer is not padded
    "sim.cond.s0.J=8,nbar=200,tau=0,rho0=0.3,pair=median.timing007",        # a timing index is not padded
    "sim.motifs.A.A1.truth.big.0.n4.k05.rep003",                            # a truth dataset, not a replicate
    "sim.other.s0.rep001", "cond.app.immune", "switch.cond_fdr_claim.T2.mcboot",
])
def test_parse_refuses_labels_outside_the_grammar(label):
    with pytest.raises(ValueError):
        L.parse(label)


# ----------------------------------------------------------------------------- seeds
SEEDS = {
    "sim.cond.s0.J=8,nbar=200,tau=0.05,rho0=0.3,pair=median.rep0017": 1174850451652381205,
    "sim.cond.arm=null.rep0017.jk": 3840868502251788274,
    "sim.leadlag.m10.H0_null.rep0017": 7452396248046143241,
    "sim.assoc.arm=A,rho=0.2,rel_x=0.1,rel_y=0.8,omega=0.rep0017": 8453254116646619298,
    "sim.cond.dvar.n=50,pair=0.05_0.5,rho=0.mcboot": 5162455446080522948,
}


def test_seeds_of_five_labels_are_pinned():
    built = [L.dataset_label("cond", "s0", S0, 17, 4),
             L.sub(L.dataset_label("cond", "s5", [("arm", "null")], 17, 4), "jk"),
             L.dataset_label("leadlag", "m10", "H0_null", 17, 4),
             L.dataset_label("assoc", None, ARM_A, 17, 4),
             L.mcboot_label(L.cell_label("cond", "dvar", DVAR))]
    assert built == list(SEEDS) and common.SEED == P["shared"]["seed"] == 20261026
    for label, seed in SEEDS.items():
        assert common.seed_for(label) == seed
        assert common.rng(label).integers(0, 2**62) == np.random.default_rng(seed).integers(0, 2**62)
