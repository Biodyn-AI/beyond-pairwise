"""The committed arithmetic test of the F1 keys and the tests of its harness (``sim_arithmetic.harness``).

Default suite (synthetic texts, no key file):

* printed numbers, resolutions, number tokens and their signs (a minus sign, not a range dash or a hyphen; no token
  inside a name, an ordinal or a dotted version); fields of structured key texts (register entries by number);
  anchors that must occur exactly once (overlapping occurrences counted), cut no number and no sign, and hold each
  printed value as often as it is printed, or name the occurrence of a value that repeats inside the anchor;
* the registration API of the entry modules and every registration error it reports (ids 'shared' and
  'shared.<...>' included);
* the comparison rule approved on 2026-11-09: exact figures rounded half up at the printed resolution, Monte Carlo
  figures by their 95% interval against the rounding interval (boundary cases included), bounds on the whole
  interval of a Monte Carlo result, unrounded, and an exact bound by its value or its rounding at the printed
  resolution, ranges endpoint by endpoint, 'about' figures at their stated resolution; results of the wrong kind,
  too few draws, Monte Carlo results drawn without the figure's seeds, failing recomputations and missing anchors
  give 'error';
* the flag-consistency check of sim.replicate_policy (D): missing flags, listed cases that meet their threshold,
  undecided figures, the wrong list, listed cases without figures, entries without lists, the threshold clauses;
* seeds derived from the figure ids (one stream per label), shared draws computed once and one computation per
  shared label, the seeds of a recomputation that raises in its record (a shared computation's included), the JSON
  report (with the counts per verdict, the rules over the modules a run checked and the modules that failed to
  load, and no absolute path: the key directory by its name, paths in exception texts in their public form, also
  under roots whose path holds a space, the external drive's included, code files by their repository-relative
  path) and the failure lines;
* the report's record of the code that ran (``code_files``, on synthetic entry modules executed from files outside
  the repository): exactly the harness, the repository modules the recomputations import and every entry module a
  run loads with the modules of the package that it imports (transitively, relative imports and imports inside
  functions included; a module that fails to register too, one without a file adds none), each with the SHA-256 of
  its bytes when the run first reached it; a run on an entry module, or on a module that it imports, with one byte
  changed records the change; a load that imports a module anew (an entry module whose earlier import failed, a
  repository module that no earlier load imported, also in a load that fails) records the bytes of that import, as
  does a check whose recomputation imports a module inside its function (the modules it imported, not those its
  file names after an edit), an entry module whose import fails again records its last attempt, and a module
  already imported keeps its record; the imports of a source that the record follows, and the files of the modules
  that a load imports, read without attribute hooks (a lazily loaded module is not run);
* figures that read pinned inputs (synthetic entry modules on a temporary repository layout): 'not run' while
  sim_design_inputs.csv does not exist, failing nothing; once it exists they run like any other figure, and a
  refusal of sagmb.data.pinning.pinned_path is an error; a pinned read that the figure does not declare is an error
  while the table does not exist; a refused path on the external drive is reported in its public form;
* the key source (PRESPECIFIED after F1; before, the keys PRESPECIFIED holds with the drafted key files, read only
  through SAGMB_ARITHMETIC_KEY_DIR, on a PRESPECIFIED copy that holds none of the keys the test drafts, so that the
  test keeps its meaning once PRESPECIFIED holds the F1 keys), the discovery of entry modules, and the clean
  registration of every entry module of the package.

Marker ``arithmetic`` (deselected by default; ``-m arithmetic``): the anchors of every entry module and the
threshold clauses against the key source, and the rules over all entry modules (unique ids, an entry's lists
declared once, with its role figures), then one test per entry module ``sim_arithmetic/entries_*.py`` that
recomputes its figures and checks its flags; the JSON report goes to SAGMB_ARITHMETIC_REPORT (else a temporary
directory).  Before F1 the key source is the keys PRESPECIFIED holds with the drafted key files of the directory that
SAGMB_ARITHMETIC_KEY_DIR names, and without it the tests skip.

Run: ``cd repo && PYTHONPATH=src python -m pytest -q tests/sagmb/test_sim_arithmetic.py`` (harness tests);
``cd repo && SAGMB_ARITHMETIC_KEY_DIR=<directory of the drafted keys_*.json> SAGMB_ARITHMETIC_REPORT=<file outside
the repository> PYTHONPATH=src python -m pytest -q -m arithmetic tests/sagmb/test_sim_arithmetic.py`` (the arithmetic
test; after F1 without SAGMB_ARITHMETIC_KEY_DIR).
"""
from __future__ import annotations

import copy
import csv
import functools
import importlib.machinery
import importlib.util
import json
import os
import re
import sys
import types
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from sagmb import common
from sagmb.sim import intervals as I
from sim_arithmetic import harness as H

POLICY_TEXT = ("replicates R per simulation row; the operating characteristic is computed at F1; a rule whose first "
               "probability is below 0.90 is reported as low-resolution, and a rule whose second probability "
               "exceeds 0.10 as low-protection, next to its outcome; a rule on a gain and the defect test "
               + H._GAIN_CLAUSE + "; R is fixed at F1")
ENTRY_1 = ("P(rung passes | size 0.05 in all 30) = 0.997 at testable fraction 1, 0.812 at 0.6; 0.022 with one cell at "
           "0.075 (1.5 x nominal). Low resolution: the rung at fraction 0.6.")
ENTRY_2 = ("Candidate 0.10 passes with 0.19 at n_eff 602 and 0.67 at 964 (95% Monte Carlo intervals); one veto "
           "cell at 0.075 is vetoed with only 0.015, so the rule licenses with 0.970-0.980; P(none) <= 0.006; "
           "about 1,300 assessable replicates, about 160-180 at 0.50. Low-protection in its veto cells.")


def texts() -> dict:
    return {
        H.POLICY: POLICY_TEXT,
        H.REGISTER: {"contract": "one entry per switching rule",
                     "entries": [{"entry": 2, "operating_characteristic": ENTRY_2},
                                 {"entry": 1, "operating_characteristic": ENTRY_1, "limits": "at most 196"}]},
        "shared.mc_interval": "the largest count with an upper limit <= 0.075 is 2, 7, 25, 58, 126 and 196 at n = "
                              "100, 200, 500, 1,000, 2,000 and 3,000; at n = 20 the interval is [0, 0.168]",
        "sim.budget": "C1 40.73 + C2 32.41 = 73.14 CPU-h; 6.5e-5 at 1.5 times it; rho = -0.3 and 0.95-0.96",
    }


def source(t: dict | None = None) -> H.KeySource:
    return H.KeySource("key_dir", texts() if t is None else t, "synthetic", {"keys_toy.json": "0" * 64})


def seeded(ctx, result):
    """``result`` of a recomputation that drew its fixed seed (``ctx.rng``), as a Monte Carlo result must."""
    ctx.rng()
    return result


def mc(ctx, est: float, lo: float, up: float, draws: int = H.MIN_DRAWS) -> H.MonteCarlo:
    return seeded(ctx, H.MonteCarlo(est, lo, up, draws, 0.001, "test"))


def one(t: dict | None = None, **kw) -> H.Record:
    """Register one figure (defaults: an exact figure of shared.mc_interval) and evaluate it."""
    reg = H.Registry("entries_test")
    spec = dict(id="f", key="shared.mc_interval", anchor="58, 126", printed="58", kind="exact",
                recompute=lambda ctx: 58)
    spec.update(kw)
    fig = reg.figure(spec.pop("id"), **spec)
    return H.evaluate(fig, texts() if t is None else t)


# ----------------------------------------------------------------------------- printed numbers, fields, anchors
def test_printed_numbers_and_resolution():
    assert H.printed_value("1,300") == Decimal(1300) and H.printed_value("6.5e-5") == Decimal("0.000065")
    assert H.printed_value("-0.05") == Decimal("-0.05") and H.printed_value("\u22120.3") == Decimal("-0.3")
    assert [str(H.printed_resolution(s)) for s in ("0.50", "1,300", "6.5e-5", "0.006", "196")] == \
        ["0.01", "1", "0.000001", "0.001", "1"]
    for bad in ("1,30", "0.5.1", "about 3", "", "1 300"):
        with pytest.raises(ValueError):
            H.printed_value(bad)
    text = "C4 and z_0.975 are names; n = 1,000 and 2,000 and 3,000; 0.95-0.96; 6.5e-5 at E1(J); 0.90."
    assert H.numbers_in(text) == ["1,000", "2,000", "3,000", "0.95", "0.96", "6.5e-5", "0.90"]
    assert H.printed_count("0.95-0.96 and 0.96", "0.96") == 2
    assert H.printed_count("rho = -0.3 and 0.3", "-0.3") == 1 and H.printed_count("rho = -0.3", "0.3") == 0
    assert H.printed_count("[-0.999, 0.999]", "-0.999") == 1 and H.printed_count("x −0.3", "-0.3") == 1
    assert H.printed_count("0.950", "0.95") == 0 and H.printed_count("10.95", "0.95") == 0
    # a hyphen after a word character is no sign, nor is the minus of a plus-or-minus
    assert H.printed_count("the level-0.10 units", "0.10") == 1 and H.printed_count("SHA-256", "-256") == 0
    assert H.printed_count("mu = +-0.05", "0.05") == 1 and H.printed_count("mu = +-0.05", "-0.05") == 0
    # digits glued to a word are no number, and no token is the integer part of a decimal: an ordinal, a name, a
    # dotted version
    assert H.numbers_in("about the 93.5th percentile") == [] and H.numbers_in("the 90th percentile") == []
    assert H.printed_count("about the 93.5th percentile", "93") == 0
    assert H.numbers_in("for example 0.05_0.5, R = 2,000") == ["2,000"] and H.numbers_in("version 0.1.3") == []


def test_field_text_and_locate():
    t = texts()
    assert H.field_text(t, "shared.mc_interval").startswith("the largest count")
    assert H.field_text(t, H.REGISTER, H.entry_field(1)) == ENTRY_1          # by entry number, not position
    assert H.field_text(t, H.REGISTER, "entries[1].limits") == "at most 196"
    assert H.field_text(t, H.REGISTER, "contract") == "one entry per switching rule"
    assert H.locate(t, H.REGISTER, H.entry_field(2), "0.67 at 964") == ENTRY_2.index("0.67 at 964")
    for key, field, msg in (("sim.none", None, "not in the key source"), (H.REGISTER, None, "not a text"),
                            (H.REGISTER, "entries[3].operating_characteristic", "0 items with entry 3"),
                            (H.REGISTER, "entries[1].criterion", "no member 'criterion'"),
                            (H.REGISTER, "entries[1]", "not a text"), (H.REGISTER, "entries.1", "malformed")):
        with pytest.raises(H.AnchorError, match=msg):
            H.field_text(t, key, field)
    with pytest.raises(H.AnchorError, match="occurs 0 times"):
        H.locate(t, "shared.mc_interval", None, "59, 126")
    with pytest.raises(H.AnchorError, match="occurs 2 times"):
        H.locate(t, "shared.mc_interval", None, "0, 2")
    # overlapping occurrences count (str.count finds one of each)
    lap = {"sim.x": "P(pass) = 0.50 / 0.50 / 0.50 at n_eff 482 / 602 / 964",
           "sim.y": "rates 0.05, 0.05, 0.05 and 0.06"}
    for key, anchor in (("sim.x", "0.50 / 0.50"), ("sim.y", "0.05, 0.05")):
        with pytest.raises(H.AnchorError, match="occurs 2 times"):
            H.locate(lap, key, None, anchor)
    assert H.locate(lap, "sim.x", None, "0.50 / 0.50 / 0.50") == 10
    with pytest.raises(H.AnchorError, match="non-empty"):
        H.locate(lap, "sim.x", None, "")
    oc2 = H.entry_field(2)
    for key, field, cut in (("shared.mc_interval", None, "8, 126"), ("shared.mc_interval", None, "0.16"),
                            ("sim.budget", None, "6.5"), ("shared.mc_interval", None, "000; at n = 2"),
                            ("sim.budget", None, "0.3 and 0.95"), ("sim.budget", None, "-0.96"),
                            ("sim.budget", None, "1 40.73"), (H.REGISTER, oc2, ",300 assessable"),
                            (H.REGISTER, oc2, "about 1,")):
        # inside 58, 0.168, 6.5e-5 and 3,000; the sign of -0.3; the range dash of 0.95-0.96 read as a sign; the
        # name C1; inside 1,300 at either end
        with pytest.raises(H.AnchorError, match="cuts a number"):
            H.locate(t, key, field, cut)
    assert H.locate(t, "shared.mc_interval", None, "[0, 0.168]") > 0
    budget = t["sim.budget"]
    assert H.locate(t, "sim.budget", None, "0.96") == budget.index("0.96")       # a range endpoint
    assert H.locate(t, "sim.budget", None, "-0.3 and") == budget.index("-0.3")   # the sign inside the anchor
    assert H.locate({"sim.z": "all level-0.10 units"}, "sim.z", None, "0.10 units") == 10    # a hyphen
    # an ordinal reads no number, and an anchor that ends inside it would make one of it
    pct = {"sim.p": "B_0 targets about the 93.5th percentile"}
    assert H.locate(pct, "sim.p", None, "about the 93.5th percentile") == pct["sim.p"].index("about")
    with pytest.raises(H.AnchorError, match="cuts a number"):
        H.locate(pct, "sim.p", None, "about the 93.5")


# ----------------------------------------------------------------------------- registration
@pytest.mark.parametrize("kw, msg", [
    (dict(id="a b"), "without spaces"),
    # ctx.shared('x') draws from 'arithmetic.shared.x', the stream of ctx.rng('x') of figure 'shared' and of
    # ctx.rng() of figure 'shared.x'
    (dict(id="shared.mc_interval"), "an id is neither 'shared' nor 'shared.<...>'"),
    (dict(id="shared"), "an id is neither 'shared' nor 'shared.<...>'"),
    (dict(key="mc_interval"), "is not '<section>.<key>'"),
    (dict(field="entries[one].limits"), "malformed field"),
    (dict(kind="approx"), "is not one of"),
    (dict(kind="range"), "a range figure prints 2 value"),
    (dict(printed="fifty"), "not numbers as printed"),
    (dict(printed=58), "not numbers as printed"),
    (dict(kind="bound"), "a bound needs op"),
    (dict(op=">="), "a bound needs op"),
    (dict(kind="bound", op="=>"), "op '=>' is not one of"),
    (dict(kind="bound", op=">=", resolution="0.01"), "a bound has no resolution"),
    (dict(kind="about"), "states its resolution"),
    (dict(anchor=""), "an anchor is a non-empty string"),
    (dict(anchor=58), "an anchor is a non-empty string"),
    (dict(printed="196"), "printed 196 occurs 0 times as a number in the anchor \\(needs 1\\)$"),
    (dict(anchor="58, 58", printed="58"), "printed 58 occurs 2 times as a number in the anchor \\(needs 1, or name "
                                          "its occurrence\\)"),
    (dict(occurrence=1), "occurrence 1 of printed 58: the anchor holds it 1 times"),
    (dict(printed="196", occurrence=0), "occurrence 0 of printed 196: the anchor holds it 0 times"),
    (dict(pinned_inputs="yes"), "pinned_inputs is True or False"),
    (dict(resolution="5"), "not a multiple of the resolution"),
    (dict(resolution=("1", "1")), "one resolution per printed value"),
    (dict(role="nominal"), "names its register entry"),
    (dict(role="power", entry=1), "role 'power' is not one of"),
    (dict(entry=0), "not a positive integer"),
    (dict(case="x"), "only a figure with a role has one"),
    (dict(min_draws=20_000), "min_draws must be an integer >= 300,000"),
    (dict(recompute=58), "recompute is not callable"),
])
def test_registration_errors(kw, msg):
    reg = H.Registry("entries_test")
    spec = dict(key="shared.mc_interval", anchor="58, 126", printed="58", kind="exact", recompute=lambda ctx: 58)
    spec.update(kw)
    fid = spec.pop("id", "f")
    with pytest.raises(H.RegistrationError, match=msg) as e:
        reg.figure(fid, **spec)
    assert "entries_test: figure" in str(e.value) and not reg.figures


def test_registration_records_the_table_row():
    reg = H.Registry("entries_test")
    f = reg.figure("e2.range", key=H.REGISTER, field=H.entry_field(2), anchor="licenses with 0.970-0.980",
                   printed=("0.970", "0.980"), kind="range", recompute=lambda ctx: (0.97, 0.98), entry=2,
                   role="nominal")
    assert f.resolution == (Decimal("0.001"), Decimal("0.001")) and f.case == "e2.range" and f.module == "entries_test"
    g = reg.figure("e2.about", key=H.REGISTER, field=H.entry_field(2), anchor="about 1,300 assessable",
                   printed="1,300", kind="about", resolution=100, recompute=lambda ctx: 1349)
    assert g.resolution == (Decimal(100),) and g.case is None and g.min_draws == H.MIN_DRAWS
    b = reg.figure("e2.bound", key=H.REGISTER, field=H.entry_field(2), anchor="P(none) <= 0.006", printed="0.006",
                   kind="bound", op="<=", recompute=lambda ctx: 0.006)
    assert b.resolution == (Decimal("0.001"),)                     # its printed resolution
    assert f.occurrence == (None, None) and b.occurrence == (None,) and not (f.pinned_inputs or b.pinned_inputs)
    with pytest.raises(H.RegistrationError, match="duplicate id"):
        reg.figure("e2.bound", key=H.REGISTER, anchor="x 1", printed="1", kind="exact", recompute=lambda ctx: 1)
    assert list(reg.figures) == ["e2.range", "e2.about", "e2.bound"]


REPEATS = ("J* = 5: P(floor = 0.50) = 0.006 / 0.001 / < 0.001, P(none) = 0.006 / 0.001 / < 0.001; J* = 8: "
           "P(floor = 0.50) = 0.006 / 0.001 / < 0.001, P(none) = 0.006 / 0.001 / < 0.001; J* = 12: P(none) = 0.011")


def test_a_value_that_repeats_in_its_anchor_names_its_occurrence():
    """Every substring around the J* = 5 'P(none) = 0.001' that holds that 0.001 once occurs twice in the text, so its
    anchor holds 0.001 twice and the figure names its occurrence: 0 for P(none) = 0.001, 1 for P(none) < 0.001."""
    t = {**texts(), "sim.floor": REPEATS}
    for gap in (", P(none) = 0.006 / 0.001 / < ", " / < 0.001, P(none) = 0.006 / "):    # between equal neighbours
        assert len(H._occurrences(REPEATS, gap)) == 2
    anchor = ", P(none) = 0.006 / 0.001 / < 0.001; J* = 8"
    assert H.locate(t, "sim.floor", None, anchor) > 0 and H.printed_count(anchor, "0.001") == 2
    reg = H.Registry("entries_test")
    kw = dict(key="sim.floor", anchor=anchor, printed="0.001")
    with pytest.raises(H.RegistrationError, match=r"printed 0\.001 occurs 2 times as a number in the anchor \(needs 1, "
                                                  r"or name its occurrence\)"):
        reg.figure("none.602", kind="exact", recompute=lambda ctx: 0.0012, **kw)
    f = reg.figure("none.602", kind="exact", occurrence=0, recompute=lambda ctx: 0.0012, **kw)
    b = reg.figure("none.964", kind="bound", op="<", occurrence=[1], recompute=lambda ctx: 0.0004, **kw)
    g = reg.figure("none.482", key="sim.floor", anchor=anchor, printed="0.006", kind="exact",
                   recompute=lambda ctx: 0.006)
    assert (f.occurrence, b.occurrence, g.occurrence) == ((0,), (1,), (None,))
    moved = reg.figure("none.602.moved", kind="exact", occurrence=np.int64(0), recompute=lambda ctx: 0.0016, **kw)
    assert moved.occurrence == (0,) and type(moved.occurrence[0]) is int
    run = H.Run(source(t))
    res = run.check(reg)
    assert [(r.id, r.verdict, r.occurrence) for r in res.records] == [
        ("none.602", "agrees", [0]), ("none.964", "agrees", [1]), ("none.482", "agrees", [None]),
        ("none.602.moved", "changed", [0])]
    (line,) = res.failures
    assert "printed 0.001 (occurrence 0); recomputed 0.0016 (exact)" in line, line
    assert [r["occurrence"] for r in run.report()["records"]] == [[0], [1], [None], [0]]   # the token of each figure
    # an occurrence is an index of the anchor's tokens equal to the value: in range, an int, one per printed value
    for occ, msg in ((2, "occurrence 2 of printed 0.001: the anchor holds it 2 times"), (-1, "occurrence -1 of"),
                     (True, "occurrence True of"), ("0", "occurrence '0' of"), (1.0, "occurrence 1.0 of"),
                     ((0, 1), "one occurrence per printed value")):
        with pytest.raises(H.RegistrationError, match=re.escape(msg)):
            reg.figure("x", kind="exact", occurrence=occ, recompute=lambda ctx: 0.001, **kw)
    # the two copies of a range's printed value name each its own token, or neither does
    rk = dict(key="sim.x", anchor="0.50 / 0.50 / 0.50", printed=("0.50", "0.50"), kind="range",
              recompute=lambda ctx: (0.5, 0.5))
    for occ, msg in ((None, "printed 0.50 occurs 3 times as a number in the anchor (needs 2, or name its occurrence)"),
                     ((0, None), "printed 0.50 is printed 2 times: name the occurrence of each copy or of none"),
                     ((1, 1), "the copies of printed 0.50 name one occurrence twice"), ((0, 3), "occurrence 3 of")):
        with pytest.raises(H.RegistrationError, match=re.escape(msg)):
            reg.figure("r", occurrence=occ, **rk)
    r = reg.figure("r", occurrence=(0, 2), **rk)
    lap = {**texts(), "sim.x": "P(pass) = 0.50 / 0.50 / 0.50 at n_eff 482 / 602 / 964"}
    assert r.occurrence == (0, 2) and H.evaluate(r, lap).verdict == "agrees"


def test_flag_list_registration():
    reg = H.Registry("entries_test")
    fl = reg.flags(2, low_protection={"veto": "Low-protection in its veto cells"})
    assert fl.field == H.entry_field(2) and fl.low_resolution == {} and fl.list_of("veto") == ["low_protection"]
    assert reg.flags(1, low_resolution=[("rung 0.6", "the rung at fraction 0.6")]).low_resolution == \
        {"rung 0.6": "the rung at fraction 0.6"}
    assert reg.flags(9, key="motifs.b_fold_rule").field is None
    for kw, msg in ((dict(entry=2), "declared twice"), (dict(entry=0), "not a positive integer"),
                    (dict(entry=3, low_resolution={"a": "x"}, low_protection={"a": "y"}), "in both lists"),
                    (dict(entry=4, low_resolution=[("a", "")]), "needs a non-empty anchor"),
                    (dict(entry=5, low_resolution=[("a", "x"), ("a", "y")]), "listed twice"),
                    (dict(entry=6, low_resolution=["a"]), "is a \\(name, anchor\\) pair"),
                    (dict(entry=7, low_resolution=[("", "x")]), "low_resolution: a case name is a non-empty string"),
                    (dict(entry=8, low_protection={1: "x"}), "low_protection: a case name is a non-empty string")):
        e = kw.pop("entry")
        with pytest.raises(H.RegistrationError, match=msg):
            reg.flags(e, **kw)


# ----------------------------------------------------------------------------- the comparison rule
def test_exact_figures_round_half_up_at_the_printed_resolution():
    t = texts()
    t["shared.mc_interval"] += "; 0.13 here and 0.12 there; 0.50 at last"
    assert one(t, anchor="0.13 here", printed="0.13", recompute=lambda ctx: 0.125).verdict == "agrees"
    r = one(t, anchor="0.12 there", printed="0.12", recompute=lambda ctx: 0.125)   # round() would give 0.12
    assert r.verdict == "changed" and "rounds to 0.13 at 0.01, printed 0.12" in r.message
    assert one(t, anchor="0.50 at", printed="0.50", recompute=lambda ctx: Fraction(1, 2)).verdict == "agrees"
    assert one(t, anchor="0.50 at", printed="0.50", recompute=lambda ctx: 0.4951).verdict == "agrees"
    assert one(t, anchor="0.50 at", printed="0.50", recompute=lambda ctx: 0.4949).verdict == "changed"
    assert one(printed="58", recompute=lambda ctx: H.Exact(58)).rounded == ["58"]
    r = one(anchor="2,000 and 3,000", printed="3,000", recompute=lambda ctx: 3000)
    assert r.verdict == "agrees" and r.resolution == ["1"]


def test_about_figures_at_their_stated_resolution():
    kw = dict(key=H.REGISTER, field=H.entry_field(2), anchor="about 1,300 assessable", printed="1,300",
              kind="about", resolution=100)
    assert one(**kw, recompute=lambda ctx: 1349.99).verdict == "agrees"
    assert one(**kw, recompute=lambda ctx: 1350).verdict == "changed"                  # 1,400 at 100
    assert one(**kw, recompute=lambda ctx: mc(ctx, 1352.0, 1348.0, 1356.0)).verdict == "agrees"
    rng = dict(kw, anchor="about 160-180 at 0.50", printed=("160", "180"), resolution=10)
    assert one(**rng, recompute=lambda ctx: (161.1, 175.0)).verdict == "agrees"
    r = one(**rng, recompute=lambda ctx: (161.1, 186.0))
    assert r.verdict == "changed" and r.message.startswith("180: rounds to 190")


def test_monte_carlo_figures_by_their_interval():
    kw = dict(key=H.REGISTER, field=H.entry_field(2), kind="monte_carlo")
    at19 = dict(kw, anchor="with 0.19 at n_eff 602", printed="0.19")
    at67 = dict(kw, anchor="0.67 at 964", printed="0.67")
    assert one(**at19, recompute=lambda ctx: mc(ctx, 0.1858, 0.1844, 0.1872)).verdict == "agrees"    # 0.1850 inside
    assert one(**at67, recompute=lambda ctx: mc(ctx, 0.6747, 0.6730, 0.6764)).verdict == "agrees"    # 0.6730-0.6749
    assert one(**at19, recompute=lambda ctx: mc(ctx, 0.1847, 0.1844, 0.1849999)).verdict == "changed"
    assert one(**at19, recompute=lambda ctx: mc(ctx, 0.18, 0.18, 0.185)).verdict == "agrees"        # 0.185 rounds up
    assert one(**at19, recompute=lambda ctx: mc(ctx, 0.2, 0.195, 0.2)).verdict == "changed"         # 0.195 is 0.20
    r = one(**at19, recompute=lambda ctx: seeded(ctx, H.mc_rate(55_740, 300_000)))
    assert r.verdict == "agrees" and r.method == ["clopper-pearson"] and r.draws == [300_000]
    assert r.interval[0] == list(I.clopper_pearson(55_740, 300_000))
    r = one(**at19, recompute=lambda ctx: mc(ctx, 0.1858, 0.1844, 0.1872, draws=299_999))
    assert r.verdict == "error" and "fewer than the 300,000" in r.message
    big = one(**at19, min_draws=1_200_000, recompute=lambda ctx: mc(ctx, 0.1858, 0.1844, 0.1872))
    assert big.verdict == "error" and "1,200,000" in big.message


def test_bounds_hold_on_the_whole_interval():
    kw = dict(key=H.REGISTER, field=H.entry_field(2), anchor="P(none) <= 0.006", printed="0.006", kind="bound")
    assert one(**kw, op="<=", recompute=lambda ctx: mc(ctx, 0.0055, 0.0052, 0.0059)).verdict == "agrees"
    # the interval of a Monte Carlo result is not rounded: an upper limit of 0.00601 (0.006 at 0.001) misses
    r = one(**kw, op="<=", recompute=lambda ctx: mc(ctx, 0.0057, 0.0054, 0.00601))
    assert r.verdict == "changed" and r.message == "the interval does not satisfy <= 0.006"
    assert r.rounded == [None] and r.resolution == ["0.001"]
    assert one(**kw, op="<=", recompute=lambda ctx: Fraction(6, 1000)).verdict == "agrees"
    assert one(**kw, op="<", recompute=lambda ctx: Fraction(6, 1000)).verdict == "changed"
    assert one(**kw, op=">=", recompute=lambda ctx: mc(ctx, 0.0062, 0.0060, 0.0064)).verdict == "agrees"
    assert one(**kw, op=">", recompute=lambda ctx: mc(ctx, 0.0062, 0.0060, 0.0064)).verdict == "changed"
    # an exact result holds by its value or by its rounding half up at the printed resolution
    r = one(**kw, op="<=", recompute=lambda ctx: 0.0060004)
    assert r.verdict == "agrees" and r.message == "" and r.rounded == ["0.006"]
    assert one(**kw, op=">=", recompute=lambda ctx: Fraction(59_996, 10_000_000)).verdict == "agrees"
    assert one(**kw, op="<=", recompute=lambda ctx: 0.0061).verdict == "agrees"
    r = one(**kw, op="<=", recompute=lambda ctx: 0.0066)                                     # rounds to 0.007
    assert r.verdict == "changed" and r.message == ("neither the value nor its rounding 0.007 at 0.001 satisfies "
                                                    "<= 0.006")
    r = one(**kw, op="<", recompute=lambda ctx: 0.0060004)                     # 0.006 < 0.006 fails too
    assert r.verdict == "changed" and r.message == ("neither the value nor its rounding 0.006 at 0.001 satisfies "
                                                    "< 0.006")
    # a strict bound that the value satisfies holds although the value rounds onto the printed limit
    assert one(**kw, op="<", recompute=lambda ctx: 0.0059996).verdict == "agrees"
    assert one(**kw, op=">", recompute=lambda ctx: 0.0060004).verdict == "agrees"
    assert one(**kw, op=">", recompute=lambda ctx: Fraction(6, 1000)).verdict == "changed"
    six = dict(kw, anchor="6.5e-5 at 1.5", printed="6.5e-5", key="sim.budget", field=None, op="<=")
    r = one(**six, recompute=lambda ctx: 6.500736845661218e-05)
    assert r.verdict == "agrees" and r.rounded == ["0.000065"] and r.resolution == ["0.000001"]
    r = one(**six, recompute=lambda ctx: 6.55e-05)                             # a tie, half up to 0.000066
    assert r.verdict == "changed" and r.rounded == ["0.000066"]


def test_ranges_endpoint_by_endpoint():
    kw = dict(key=H.REGISTER, field=H.entry_field(2), anchor="licenses with 0.970-0.980", printed=("0.970", "0.980"),
              kind="range")
    assert one(**kw, recompute=lambda ctx: (0.9704, mc(ctx, 0.9799, 0.9790, 0.9808))).verdict == "agrees"
    r = one(**kw, recompute=lambda ctx: (0.9694, 0.98))
    assert r.verdict == "changed" and r.message == "0.970: rounds to 0.969 at 0.001, printed 0.970"
    r = one(**kw, recompute=lambda ctx: 0.97)
    assert r.verdict == "error" and "2 printed value(s) need as many results, got 1" in r.message


def test_monte_carlo_results_need_fixed_seeds():
    """A Monte Carlo result whose recomputation drew no seed through ctx.rng or ctx.shared is an error."""
    kw = dict(key=H.REGISTER, field=H.entry_field(2), anchor="with 0.19 at n_eff 602", printed="0.19",
              kind="monte_carlo")
    msg = "a Monte Carlo result draws its fixed seeds through ctx.rng or ctx.shared"
    unseeded = one(**kw, recompute=lambda ctx: H.mc_rate(int(np.random.default_rng().binomial(300_000, 0.19)),
                                                         300_000))
    assert unseeded.verdict == "error" and msg in unseeded.message and unseeded.seeds == []
    assert unseeded.recomputed == [] and unseeded.interval == []
    rng = dict(kw, kind="range", anchor="licenses with 0.970-0.980", printed=("0.970", "0.980"))
    r = one(**rng, recompute=lambda ctx: (0.97, H.MonteCarlo(0.98, 0.979, 0.981, H.MIN_DRAWS)))
    assert r.verdict == "error" and msg in r.message
    b = dict(kw, kind="bound", op="<=", anchor="P(none) <= 0.006", printed="0.006")
    assert msg in one(**b, recompute=lambda ctx: H.mc_normal(0.0055, 0.0001, H.MIN_DRAWS)).message
    r = one(**kw, recompute=lambda ctx: H.mc_rate(int(ctx.rng().binomial(300_000, 0.19)), 300_000))
    assert r.verdict == "agrees" and r.seeds == [common.seed_for("arithmetic.f")]
    assert one(recompute=lambda ctx: 58).seeds == [] and one(recompute=lambda ctx: 58).verdict == "agrees"


def test_results_of_the_wrong_kind_and_failures_are_errors():
    r = one(recompute=lambda ctx: mc(ctx, 58, 57, 59))
    assert r.verdict == "error" and "an exact figure needs an exact result" in r.message
    r = one(kind="monte_carlo", recompute=lambda ctx: 58)
    assert r.verdict == "error" and "needs a MonteCarlo result" in r.message
    for bad in ("58", True, [58, 59], H.MonteCarlo(0.5, 0.6, 0.7, H.MIN_DRAWS), float("nan"), H.Exact("fifty"),
                H.Exact(None)):
        assert one(recompute=lambda ctx, b=bad: b).verdict == "error", bad

    def boom(ctx):
        ctx.rng("draws")
        raise ZeroDivisionError("no draws")
    r = one(recompute=boom)
    assert r.verdict == "error" and r.message.startswith("recomputation raised ZeroDivisionError: no draws at ")
    assert "test_sim_arithmetic.py:" in r.message and len(r.seeds) == 1
    r = one(t={**texts(), "shared.mc_interval": "rewritten by its owner"})
    assert r.verdict == "error" and "occurs 0 times" in r.message and r.recomputed == []


# ----------------------------------------------------------------------------- flag consistency
def _flag_registry(lists: dict | None = None, **figs) -> H.Registry:
    """Entry 1's three figures (one nominal case listed as low resolution), with ``figs`` replacing or adding
    figures (None drops one) and ``lists`` replacing the flag lists."""
    reg = H.Registry("entries_test")
    oc1 = H.entry_field(1)
    base = {
        "rung1": dict(field=oc1, anchor="0.997 at testable fraction 1", printed="0.997", role="nominal",
                      case="rung", recompute=lambda ctx: 0.997),
        "rung06": dict(field=oc1, anchor="0.812 at 0.6", printed="0.812", role="nominal", case="rung 0.6",
                       recompute=lambda ctx: 0.812),
        "onecell": dict(field=oc1, anchor="0.022 with one cell", printed="0.022", role="one_cell",
                        recompute=lambda ctx: 0.022),
    }
    base.update(figs)
    for fid, spec in base.items():
        if spec is None:
            continue
        spec = dict(spec)
        entry = 1 if spec.get("field", oc1) == oc1 else 2
        reg.figure(fid, key=H.REGISTER, kind=spec.pop("kind", "exact"), entry=spec.pop("entry", entry), **spec)
    for entry, kw in (lists if lists is not None else {1: dict(low_resolution={"rung 0.6": "the rung at fraction 0.6"})}
                      ).items():
        reg.flags(entry, **kw)
    return reg


def _check(reg: H.Registry, t: dict | None = None) -> H.ModuleResult:
    return H.Run(source(t)).check(reg)


def test_consistent_flags_pass():
    res = _check(_flag_registry())
    assert res.failures == []
    assert {r.id: (r.flag, r.flag_check) for r in res.records} == {
        "rung1": ("meets", "consistent"), "rung06": ("misses", "consistent"), "onecell": ("meets", "consistent")}


def test_missing_flag_and_listed_case_that_meets():
    res = _check(_flag_registry(lists={1: dict()}))
    assert res.records[1].flag_check == "missing flag"
    assert res.problems == ["entry 1: rung06 misses the nominal threshold 0.90 but case 'rung 0.6' is not in "
                            "low_resolution"]
    res = _check(_flag_registry(lists={1: dict(low_resolution={"rung 0.6": "the rung at fraction 0.6",
                                                               "rung": "P(rung passes"})}))
    assert res.records[0].flag_check == "listed but meets"
    assert res.problems == ["entry 1: low_resolution case 'rung' lists figures that meet their threshold (rung1)"]


def test_undecided_figures_are_never_passed():
    straddle = dict(field=H.entry_field(1), anchor="0.997 at testable fraction 1", printed="0.997", role="nominal",
                    kind="monte_carlo", recompute=lambda ctx: mc(ctx, 0.9, 0.8995, 0.9005))
    res = _check(_flag_registry(rung1=None, x=straddle))
    rec = next(r for r in res.records if r.id == "x")
    assert rec.verdict == "changed" and rec.flag == "undecided" and rec.flag_check == "undecided"
    assert any("x is undecided against the nominal threshold 0.90" in p for p in res.problems)
    t = texts()
    t[H.REGISTER]["entries"][1]["operating_characteristic"] += " Here 0.90 straddles."
    ok = dict(straddle, anchor="Here 0.90 straddles", printed="0.90")
    res = _check(_flag_registry(rung1=None, x=ok), t)
    rec = next(r for r in res.records if r.id == "x")
    assert rec.verdict == "undecided" and rec.flag_check == "undecided" and "straddles the nominal" in rec.message
    assert not any("undecided" in p for p in res.problems) and any(f.startswith("undecided: x") for f in res.failures)


def test_one_cell_and_range_roles():
    above = dict(field=H.entry_field(1), anchor="0.022 with one cell", printed="0.022", role="one_cell",
                 kind="monte_carlo", case="cell", recompute=lambda ctx: mc(ctx, 0.10015, 0.1001, 0.1002))
    res = _check(_flag_registry(onecell=above, lists={1: dict(low_resolution={"rung 0.6": "the rung at fraction 0.6",
                                                                              "cell": "Low resolution"})}))
    rec = next(r for r in res.records if r.id == "onecell")
    assert rec.verdict == "changed" and rec.flag == "misses" and rec.flag_check == "wrong list"
    assert any("has case 'cell' in low_resolution, not low_protection" in p for p in res.problems)
    rng = dict(field=H.entry_field(2), anchor="licenses with 0.970-0.980", printed=("0.970", "0.980"),
               kind="range", role="one_cell", case="veto", entry=2, recompute=lambda ctx: (0.97, 0.98))
    lists = {1: dict(low_resolution={"rung 0.6": "the rung at fraction 0.6"}),
             2: dict(low_protection={"veto": "Low-protection in its veto cells"})}
    res = _check(_flag_registry(r=rng, lists=lists))
    assert res.failures == [] and next(r for r in res.records if r.id == "r").flag == "misses"


def test_list_and_threshold_problems():
    res = _check(_flag_registry(lists={1: dict(low_resolution={"rung 0.6": "the rung at fraction 0.6",
                                                               "ghost": "the rung at fraction 0.6"})}))
    assert res.problems == ["entry 1: low_resolution case 'ghost' has no figure with a role"]
    res = _check(_flag_registry(lists={1: dict(low_resolution={"rung 0.6": "no such sentence"})}))
    assert res.problems[0].startswith("entry 1 low_resolution case 'rung 0.6': anchor 'no such sentence' occurs 0")
    res = _check(_flag_registry(lists={}))
    assert {r.flag_check for r in res.records} == {"no flag lists"}
    assert res.problems == ["entry 1: figures with a role but no flag lists (rung1, ...)"]
    t = texts()
    t[H.POLICY] = POLICY_TEXT.replace("below 0.90", "below 0.85")
    res = _check(_flag_registry(), t)
    assert res.problems == ["threshold: anchor 'a rule whose first probability is below 0.90 is reported as "
                            "low-resolution' occurs 0 times in sim.replicate_policy"]


# ----------------------------------------------------------------------------- seeds, shared draws, report
def test_seeds_derive_from_the_figure_id():
    seen = {}

    def draw(ctx):
        seen[ctx.figure.id] = (ctx.rng().random(), ctx.rng("b").random())
        return 58
    a, b = one(id="fig.a", recompute=draw), one(id="fig.b", recompute=draw)
    assert a.seeds == [common.seed_for("arithmetic.fig.a"), common.seed_for("arithmetic.fig.a.b")]
    assert b.seeds[0] == common.seed_for("arithmetic.fig.b") != a.seeds[0]
    first = seen["fig.a"]
    one(id="fig.a", recompute=draw)
    assert seen["fig.a"] == first                                   # the same draws on every run


def test_each_stream_of_a_figure_has_its_own_label():
    """A second ctx.rng with the label of an earlier one (or none twice) would repeat its stream: verdict 'error'."""
    kw = dict(key=H.REGISTER, field=H.entry_field(2), anchor="with 0.19 at n_eff 602", printed="0.19",
              kind="monte_carlo")

    def draws(*labels):
        def rec(ctx):
            events = [int(ctx.rng(lab).binomial(300_000, 0.19)) for lab in labels]
            return H.mc_rate(events[-1], 300_000)
        return rec
    for labels, call in (((None, None), "ctx.rng()"), (("a", "a"), "ctx.rng('a')"), ((None, ""), "ctx.rng()")):
        r = one(**kw, recompute=draws(*labels))
        assert r.verdict == "error" and r.recomputed == [] and len(r.seeds) == 1, (labels, r.message)
        assert r.message.startswith(f"recomputation raised HarnessError: {call} is called twice in figure f: both "
                                    f"calls give one stream; give each stream its own label"), r.message
    r = one(**kw, recompute=draws(None, "b"))
    assert r.verdict == "agrees" and r.seeds == [common.seed_for("arithmetic.f"), common.seed_for("arithmetic.f.b")]


def test_shared_draws_are_computed_once_per_run():
    calls = []

    def law(rng):
        calls.append(1)
        return int(rng.binomial(300_000, 0.97))

    def rec(ctx):
        return H.mc_rate(ctx.shared("e2.nominal.602", law), 300_000)
    reg = H.Registry("entries_test")
    t = texts()
    t[H.REGISTER]["entries"][0]["operating_characteristic"] += " Twice 0.97 and once 0.97 again."
    reg.figure("s1", key=H.REGISTER, field=H.entry_field(2), anchor="Twice 0.97", printed="0.97",
               kind="monte_carlo", recompute=rec)
    reg.figure("s2", key=H.REGISTER, field=H.entry_field(2), anchor="once 0.97", printed="0.97",
               kind="monte_carlo", recompute=rec)
    reg.figure("s3", key=H.REGISTER, field=H.entry_field(2), anchor="0.97 again", printed="0.97",
               kind="monte_carlo", recompute=lambda ctx: H.mc_rate(ctx.shared("e2.nominal.602", lambda g: 1), 9))
    res = H.Run(source(t)).check(reg)
    s1, s2, s3 = res.records
    assert len(calls) == 1 and s1.recomputed == s2.recomputed and s1.verdict == s2.verdict == "agrees"
    assert s1.seeds == s2.seeds == [common.seed_for("arithmetic.shared.e2.nominal.602")]
    assert s3.verdict == "error" and "names two different computations" in s3.message


def test_a_shared_computation_that_raises_lists_its_seed():
    """The record of a figure whose shared computation draws and then raises lists the shared seed, as ctx.rng does,
    and so does its failure line, so that the failure can be reproduced."""
    def law(g):
        g.random(10)
        raise ValueError("a <= 0")
    seed = common.seed_for("arithmetic.shared.raises")
    r = one(key=H.REGISTER, field=H.entry_field(2), anchor="with 0.19 at n_eff 602", printed="0.19",
            kind="monte_carlo", recompute=lambda ctx: H.mc_rate(ctx.shared("raises", law), 300_000))
    assert r.verdict == "error" and r.message.startswith("recomputation raised ValueError: a <= 0 at ")
    assert r.seeds == [seed] and f"; seeds [{seed}]; recomputation raised" in r.line()


def _law(g, p):
    return int(g.binomial(300_000, p))


def _closure(p):
    return lambda g: _law(g, p)


@pytest.mark.parametrize("first, second, same", [
    (_closure(0.19), _closure(0.67), False),                       # one factory, other parameters
    (functools.partial(_law, p=0.19), functools.partial(_law, p=0.67), False),
    (_closure(0.19), _closure(0.19), True),                        # new closures, the same computation
    (functools.partial(_law, p=0.19), functools.partial(_law, p=0.19), True),
])
def test_shared_labels_name_one_computation(first, second, same):
    """A label used with another computation is refused (the second figure would get the first one's draws)."""
    t = texts()
    t[H.REGISTER]["entries"][0]["operating_characteristic"] += " Here 0.19 and there 0.19 too."
    reg = H.Registry("entries_test")
    for fid, anchor, fn in (("a", "Here 0.19", first), ("b", "there 0.19", second)):
        reg.figure(fid, key=H.REGISTER, field=H.entry_field(2), anchor=anchor, printed="0.19", kind="monte_carlo",
                   recompute=lambda ctx, fn=fn: H.mc_rate(ctx.shared("nominal", fn), 300_000))
    a, b = H.Run(source(t)).check(reg).records
    assert a.verdict == "agrees"
    if same:
        assert b.verdict == "agrees" and b.recomputed == a.recomputed and b.seeds == a.seeds
    else:
        assert b.verdict == "error" and "names two different computations" in b.message and b.recomputed == []


def test_same_computation():
    """Functions by code, globals, defaults and closure contents; partials, methods, arrays; cycles terminate."""
    def walker(k):
        def walk(g, n=k):
            return 0 if n == 0 else walk(g, n - 1)        # its closure holds walk itself
        return walk

    def holding(v):
        return lambda g: v

    class Law:
        def __init__(self, p):
            self.p = p

        def draw(self, g):
            return _law(g, self.p)
    law = Law(0.19)
    same, other = H.same_computation, (lambda f, g: not H.same_computation(f, g))
    assert same(walker(3), walker(3)) and other(walker(3), walker(4))
    assert same(holding(np.arange(3.0)), holding(np.arange(3.0))) and other(holding(np.arange(3.0)),
                                                                            holding(np.arange(1.0, 4.0)))
    assert same(holding(np.array([0.5, np.nan])), holding(np.array([0.5, np.nan])))
    assert other(holding(np.arange(3.0)), holding(np.arange(3)))                   # another dtype
    assert same(holding({"n": (1, [2.5, "a"])}), holding({"n": (1, [2.5, "a"])}))
    assert other(holding({"n": (1, [2.5, "a"])}), holding({"n": (1, [2.5, "b"])}))
    assert other(holding(1), holding(1.0)) and other(holding(Decimal("0.1")), holding(0.1))
    assert same(law.draw, law.draw) and other(law.draw, Law(0.19).draw)            # objects only by identity
    assert other(lambda g: 1, lambda g: 2) and other(_closure(0.19), functools.partial(_law, p=0.19))
    assert other(holding(types.SimpleNamespace(p=1)), holding(types.SimpleNamespace(p=2)))


def test_context_numbers_are_the_numbers_in_the_keys():
    got = {}

    def rec(ctx):
        got["n"] = ctx.numbers(H.REGISTER, H.entry_field(1), "one cell at 0.075 (1.5 x nominal)")
        got["signed"] = ctx.numbers("sim.budget", None, "rho = -0.3 and 0.95-0.96")     # a sign, a range dash
        got["cut"] = ctx.numbers("sim.budget", None, "0.3 and")
        return 58
    r = one(recompute=rec)
    assert got["n"] == [Decimal("0.075"), Decimal("1.5")]
    assert got["signed"] == [Decimal("-0.3"), Decimal("0.95"), Decimal("0.96")]
    assert "cut" not in got and r.verdict == "error" and "cuts a number" in r.message      # never read as 0.3


def test_report_and_failure_lines(tmp_path):
    reg = H.Registry("entries_test")
    reg.figure("good", key="shared.mc_interval", anchor="58, 126", printed="58", kind="exact",
               recompute=lambda ctx: I.max_passing_count(1000, 0.075))
    reg.figure("moved", key=H.REGISTER, field=H.entry_field(2), anchor="with 0.19 at n_eff 602", printed="0.19",
               kind="monte_carlo", recompute=lambda ctx: H.mc_rate(int(ctx.rng().binomial(300_000, 0.17)), 300_000))
    run = H.Run(source())
    res = run.check(reg)
    assert [r.verdict for r in res.records] == ["agrees", "changed"]
    (line,) = res.failures
    assert re.fullmatch(r"changed: moved \[sim\.switch_register entries\[2\]\.operating_characteristic\] anchor "
                        r"'with 0\.19 at n_eff 602': printed 0\.19; recomputed 0\.1[67]\d* \(SE 0\.00069; "
                        r"95% 0\.1\d+-0\.1\d+; 300,000 draws\); seeds \[\d+\]; no value of the interval rounds to "
                        r"0\.19 at 0\.01", line), line
    path = run.write(tmp_path / "out" / "report.json")
    rep = json.loads(path.read_text())
    assert rep["format"] == H.REPORT_FORMAT and rep["rule"] == H.COMPARISON_RULE and rep["min_draws"] == 300_000
    assert rep["counts"] == {"agrees": 1, "changed": 1, "undecided": 0, "not run": 0, "error": 0}
    assert rep["source"] == {"kind": "key_dir", "location": "synthetic", "sha256": {"keys_toy.json": "0" * 64},
                             "keys": len(texts())}
    assert rep["pinned_table"]["path"] == "{TABLES}/sim_design_inputs.csv"
    assert rep["thresholds"] == {"nominal": "0.90", "one_cell": "0.10", "gain": "0.50", "defect": "0.50"}
    assert set(rep["code"]) == {"git_head", "dirty", "dirty_sha256"}
    assert rep["code_files"] == every_run_code()           # no entry module loaded: the harness and src modules
    good, moved = rep["records"]
    assert {"id", "key", "anchor", "printed", "occurrence", "pinned_inputs", "recomputed", "interval",
            "verdict"} <= set(good)
    assert good["printed"] == ["58"] and good["recomputed"] == [58.0] and good["interval"] == [None]
    assert good["occurrence"] == [None] and good["pinned_inputs"] is False
    assert moved["interval"][0][0] < moved["recomputed"][0] < moved["interval"][0][1]
    assert moved["seeds"] == [common.seed_for("arithmetic.moved")] and moved["module"] == "entries_test"
    assert rep["flag_problems"] == [] and rep["modules"] == ["entries_test"] and rep["cross_module_problems"] == []
    assert rep["entry_modules"] == H.entry_module_names() and rep["load_errors"] == []


def test_a_run_reports_the_modules_that_fail_to_load():
    """A module that fails to import or register has no record; the report names it with its error."""
    run = H.Run(source())
    with pytest.raises(H.RegistrationError, match="defines no register"):
        run.load(types.ModuleType("sim_arithmetic.entries_bad"))
    wrong = types.ModuleType("sim_arithmetic.entries_wrong")
    wrong.register = lambda reg: reg.figure("w", key="shared.mc_interval", anchor="58, 126", printed="59",
                                            kind="exact", recompute=lambda ctx: 59)
    with pytest.raises(H.RegistrationError, match="printed 59 occurs 0 times"):
        run.load(wrong)
    with pytest.raises(ModuleNotFoundError):
        run.load("entries_absent")
    good = types.ModuleType("sim_arithmetic.entries_good")
    good.register = lambda reg: reg.figure("g", key="shared.mc_interval", anchor="58, 126", printed="58",
                                           kind="exact", recompute=lambda ctx: 58)
    assert run.check(run.load(good)).failures == []
    rep = run.report()
    assert rep["modules"] == ["entries_good"] and rep["counts"]["agrees"] == 1
    assert [e["module"] for e in rep["load_errors"]] == ["entries_bad", "entries_wrong", "entries_absent"]
    assert rep["load_errors"][0]["error"] == "RegistrationError: entries_bad defines no register(reg)"
    assert rep["load_errors"][1]["error"].startswith("RegistrationError: entries_wrong: figure 'w': printed 59")
    assert rep["load_errors"][2]["error"].startswith("ModuleNotFoundError: ")


# ----------------------------------------------------------------------------- the code a run reads
REPO_ROOT = Path(__file__).resolve().parents[2]
# synthetic modules of the package: an entry module that imports a module of the package inside a function (never
# called: the record reads the imports of a source, it runs none), which imports a third one relatively, which
# imports the first back; and an entry module without register(reg).  Each starts with '"""A' (change_one_byte)
TOY_FILES = {
    "entries_toy": ('"""A synthetic entry module."""\nfrom sim_arithmetic import harness as H\n\n\n'
                    'def register(reg):\n'
                    '    reg.figure("toy", key="shared.mc_interval", anchor="58, 126", printed="58", kind="exact",\n'
                    '               recompute=lambda ctx: H.Exact(58))\n\n\n'
                    'def _imports():\n'
                    '    from sim_arithmetic import entries_toydep, not_a_module  # noqa: F401\n'),
    "entries_toydep": ('"""A module that the toy imports."""\n\n\n'
                       'def helper():\n    from .entries_toydep2 import VALUE\n    return VALUE\n'),
    "entries_toydep2": '"""A module that entries_toydep imports."""\nimport sim_arithmetic.entries_toy  # noqa: F401\n'
                       '\nVALUE = 1\n',
    "entries_toybad": '"""A synthetic entry module without register(reg)."""\n',
}


@pytest.fixture
def toy_package(tmp_path, monkeypatch):
    """The modules of TOY_FILES in a directory outside the repository that ends the package's search path, so that
    the record finds the modules they import (``harness.module_file``); a test executes them from their files
    (``file_module``), and no bytecode is written, so that a module executed after an edit runs the edited bytes."""
    d = tmp_path / "toy"
    d.mkdir()
    for name, text in TOY_FILES.items():
        (d / f"{name}.py").write_text(text)
    pkg = sys.modules[H.__package__]
    monkeypatch.setattr(pkg, "__path__", [*pkg.__path__, str(d)])
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    return d


def file_module(path: Path) -> types.ModuleType:
    """A module object executed from ``path`` and named as a module of the package, not put in sys.modules."""
    spec = importlib.util.spec_from_file_location(f"{H.__package__}.{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def change_one_byte(path: Path) -> None:
    """The first 'A' of the file becomes 'a': one byte changes, the size stays."""
    old = path.read_bytes()
    i = old.index(b"A")
    path.write_bytes(old[:i] + b"a" + old[i + 1:])
    new = path.read_bytes()
    assert len(new) == len(old) and sum(a != b for a, b in zip(old, new)) == 1


def every_run_code() -> dict:
    """The code files that every run records, as named here: the harness and every *.py file of src/sagmb/sim/,
    src/sagmb/data/pinning.py and src/sagmb/common.py, by repository-relative path, with the SHA-256 of their bytes
    now."""
    files = [REPO_ROOT / "tests" / "sagmb" / "sim_arithmetic" / "harness.py",
             *(REPO_ROOT / "src" / "sagmb" / "sim").rglob("*.py"), REPO_ROOT / "src" / "sagmb" / "data" / "pinning.py",
             REPO_ROOT / "src" / "sagmb" / "common.py"]
    return {f.relative_to(REPO_ROOT).as_posix(): common.sha256_file(f) for f in files}


def test_the_report_records_the_code_that_ran(toy_package):
    """code_files: the SHA-256 of the harness, of the repository modules the recomputations import and of every entry
    module the run loads, with the modules of the package that it imports (transitively, through a relative import
    and an import inside a function, each file once; a name that no module has adds none), keyed by
    repository-relative path, a file outside the repository by its name; a module that fails to register is hashed
    too, one without a file adds none."""
    base = every_run_code()
    files = {name: toy_package / f"{name}.py" for name in TOY_FILES}
    run = H.Run(source())
    assert H.REPO_ROOT == REPO_ROOT and run.report()["code_files"] == base           # before any load
    assert {"src/sagmb/sim/intervals.py", "src/sagmb/sim/c4_model.py", "src/sagmb/sim/__init__.py"} <= set(base)
    assert run.check(run.load(file_module(files["entries_toy"]))).failures == []
    with pytest.raises(H.RegistrationError, match="defines no register"):
        run.load(file_module(files["entries_toybad"]))
    with pytest.raises(H.RegistrationError, match="defines no register"):
        run.load(types.ModuleType("sim_arithmetic.entries_nofile"))
    with pytest.raises(ModuleNotFoundError):
        run.load("entries_absent")
    rep = run.report()
    assert rep["code_files"] == {**base, **{f"{name}.py": common.sha256_file(p) for name, p in files.items()}}
    assert list(rep["code_files"]) == sorted(rep["code_files"])
    assert [e["module"] for e in rep["load_errors"]] == ["entries_toybad", "entries_nofile", "entries_absent"]
    assert all(not k.startswith("/") and ".." not in k.split("/") for k in rep["code_files"])
    # a module of the package found through the search path: its repository-relative path
    assert [H.code_key(p) for p in H.entry_code_paths("harness")] == ["tests/sagmb/sim_arithmetic/harness.py"]
    assert H.entry_code_paths("entries_absent") == [] == H.entry_code_paths(types.ModuleType("x"))


def test_the_code_record_changes_with_one_byte(toy_package):
    """A run keeps the hash of the bytes it read first (an entry module loaded again after an edit keeps it); a run on
    an entry module with one byte changed, or on a module that it imports with one byte changed, records that change
    and no other."""
    toy, dep2 = toy_package / "entries_toy.py", toy_package / "entries_toydep2.py"

    def run_on(mod) -> tuple[H.Run, dict]:
        run = H.Run(source())
        run.check(run.load(mod))
        return run, run.report()["code_files"]
    mod = file_module(toy)
    run, first = run_on(mod)
    change_one_byte(toy)
    run.load(mod)
    assert run.report()["code_files"] == first
    _, edited = run_on(file_module(toy))
    assert edited == {**first, "entries_toy.py": common.sha256_file(toy)}
    assert edited["entries_toy.py"] != first["entries_toy.py"]
    change_one_byte(dep2)
    _, imported = run_on(file_module(toy))
    assert imported == {**edited, "entries_toydep2.py": common.sha256_file(dep2)}
    assert imported["entries_toydep2.py"] != edited["entries_toydep2.py"]


def test_a_load_that_imports_a_module_records_the_bytes_of_that_import(toy_package, monkeypatch):
    """A failed import keeps no module, so a later load of the same run imports the file anew (the marked anchors
    test, then test_entry_module): the record holds the bytes of that import, which the figures ran.  A repository
    module that the Run hashed when it was created and that a load imports first (here a load that then fails) is
    hashed again by that load.  A module that has been imported keeps its record: no later load imports it again."""
    pkg = sys.modules[H.__package__]
    name = f"{H.__package__}.entries_toyflaky"
    lib = toy_package / "lib" / "toylib_late.py"                # a synthetic repository module, imported by name
    lib.parent.mkdir()
    lib.write_text('"""A synthetic repository module."""\nVALUE = 1\n')
    monkeypatch.syspath_prepend(str(lib.parent))
    monkeypatch.setattr(H, "run_code_paths", lambda f=H.run_code_paths: [*f(), lib])
    flaky = toy_package / "entries_toyflaky.py"
    fixed = TOY_FILES["entries_toy"].replace("as H\n", "as H\nimport toylib_late  # noqa: F401\n", 1)
    flaky.write_text(fixed.replace("import toylib_late", "import toylib_late, not_a_module", 1))
    try:
        run = H.Run(source())
        created = run.report()["code_files"]["toylib_late.py"]
        change_one_byte(lib)                        # an edit after the Run is created, before a load imports it
        with pytest.raises(ModuleNotFoundError):
            run.load("entries_toyflaky")            # imports toylib_late, then fails at not_a_module
        assert name not in sys.modules and "toylib_late" in sys.modules
        imported = common.sha256_file(lib)
        flaky.write_text(fixed)                     # the edit is finished
        assert run.check(run.load("entries_toyflaky")).failures == []          # imported anew
        ran = common.sha256_file(flaky)
        change_one_byte(flaky)                      # edits after both imports, which no later load repeats
        lib.write_text(lib.read_text() + "# edited after its import\n")
        run.load("entries_toyflaky")
        rep = run.report()
        assert rep["code_files"]["entries_toyflaky.py"] == ran != common.sha256_file(flaky)
        assert rep["code_files"]["toylib_late.py"] == imported
        assert imported not in (created, common.sha256_file(lib))
        assert [e["module"] for e in rep["load_errors"]] == ["entries_toyflaky"]           # the failed load stays
    finally:
        sys.modules.pop(name, None)
        sys.modules.pop("toylib_late", None)
        vars(pkg).pop("entries_toyflaky", None)


def test_a_recomputation_that_imports_a_module_records_the_bytes_of_that_import(toy_package, monkeypatch):
    """A recomputation that imports a module inside its function imports it when the run checks its entry module,
    after the load (the marked anchors test loads every entry module before test_entry_module checks it): the record
    holds the bytes of that import, for a repository module and for a module of the package alike."""
    pkg = sys.modules[H.__package__]
    lib = toy_package / "lib" / "toylib_lazy.py"                # a synthetic repository module, imported by name
    lib.parent.mkdir()
    lib.write_text('"""A synthetic repository module."""\nVALUE = 58\n')
    monkeypatch.syspath_prepend(str(lib.parent))
    monkeypatch.setattr(H, "run_code_paths", lambda f=H.run_code_paths: [*f(), lib])
    dep = toy_package / "entries_toylazydep.py"
    dep.write_text('"""A module that the recomputation imports."""\nVALUE = 1\n')
    (toy_package / "entries_toylazy.py").write_text(
        '"""A synthetic entry module."""\nfrom sim_arithmetic import harness as H\n\n\n'
        'def _value(ctx):\n    import toylib_lazy\n    from .entries_toylazydep import VALUE\n'
        '    return H.Exact(toylib_lazy.VALUE * VALUE)\n\n\n'
        'def register(reg):\n'
        '    reg.figure("toy", key="shared.mc_interval", anchor="58, 126", printed="58", kind="exact",\n'
        '               recompute=_value)\n')
    try:
        run = H.Run(source())
        reg = run.load("entries_toylazy")                       # imports neither module
        assert "toylib_lazy" not in sys.modules and f"{H.__package__}.entries_toylazydep" not in sys.modules
        change_one_byte(lib)                                    # edits after the load, before the check
        change_one_byte(dep)
        assert run.check(reg).failures == []                    # the recomputation imports both
        rep = run.report()["code_files"]
        assert rep["toylib_lazy.py"] == common.sha256_file(lib)
        assert rep["entries_toylazydep.py"] == common.sha256_file(dep)
    finally:
        sys.modules.pop("toylib_lazy", None)
        for n in ("entries_toylazy", "entries_toylazydep"):
            sys.modules.pop(f"{H.__package__}.{n}", None)
            vars(pkg).pop(n, None)


def test_a_module_whose_import_fails_again_records_its_last_attempt(toy_package):
    """A failed import keeps no module, so each load of the module reads its file anew: when the import fails at every
    load, the record holds the bytes of the last attempt, the one whose error load_errors holds."""
    pkg = sys.modules[H.__package__]
    f = toy_package / "entries_toytwice.py"
    try:
        run = H.Run(source())
        for undefined in ("first_undefined", "second_undefined"):
            f.write_text(f'"""A synthetic entry module."""\nVALUE = {undefined}\n')
            with pytest.raises(NameError, match=undefined):
                run.load("entries_toytwice")
        rep = run.report()
        assert rep["code_files"]["entries_toytwice.py"] == common.sha256_file(f)
        assert rep["load_errors"] == [{"module": "entries_toytwice",
                                       "error": "NameError: name 'second_undefined' is not defined"}]
    finally:
        sys.modules.pop(f"{H.__package__}.entries_toytwice", None)
        vars(pkg).pop("entries_toytwice", None)


def test_a_check_records_the_imports_that_ran_not_those_the_file_names(toy_package):
    """A check hashes again the modules of the package that its recomputations imported, not those that the entry
    module's file names at the check: an edit of the file after the load (the module keeps the code of the load)
    that drops a function's import of a module leaves the record of that module's import."""
    pkg = sys.modules[H.__package__]
    dep = toy_package / "entries_toyreparsedep.py"
    dep.write_text('"""A module that the recomputation imports."""\nVALUE = 1\n')
    ent = toy_package / "entries_toyreparse.py"
    ent.write_text(
        '"""A synthetic entry module."""\nfrom sim_arithmetic import harness as H\n\n\n'
        'def _value(ctx):\n    from .entries_toyreparsedep import VALUE\n    return H.Exact(58 * VALUE)\n\n\n'
        'def register(reg):\n'
        '    reg.figure("toy", key="shared.mc_interval", anchor="58, 126", printed="58", kind="exact",\n'
        '               recompute=_value)\n')
    try:
        run = H.Run(source())
        reg = run.load("entries_toyreparse")                    # does not import the dependency
        ent.write_text(ent.read_text().replace("    from .entries_toyreparsedep import VALUE\n", "    VALUE = 1\n"))
        change_one_byte(dep)                                    # edits after the load, before the check
        assert run.check(reg).failures == []                    # the code of the load imports the dependency
        assert run.report()["code_files"]["entries_toyreparsedep.py"] == common.sha256_file(dep)
    finally:
        for n in ("entries_toyreparse", "entries_toyreparsedep"):
            sys.modules.pop(f"{H.__package__}.{n}", None)
            vars(pkg).pop(n, None)


def test_package_imports(tmp_path):
    """The imports of a source that name a module of the package, wherever they stand (absolute, relative to the
    package, inside a function); other imports, '*', the package itself and a source that does not parse give none."""
    src = tmp_path / "m.py"
    src.write_text("import os, sim_arithmetic.entries_a as A\nfrom sim_arithmetic import harness, entries_b\n"
                   "from sim_arithmetic.entries_c import f\nfrom . import entries_d\nfrom .entries_e import g\n"
                   "from .. import outside\nfrom ..up import x\nfrom sim_arithmetic import *\nimport sim_arithmetic\n"
                   "import numpy.random\nfrom sagmb.sim import intervals\n\n\ndef lazy():\n"
                   "    from sim_arithmetic import entries_f\n")
    assert H.package_imports(src) == {"entries_a", "harness", "entries_b", "entries_c", "entries_d", "entries_e",
                                      "entries_f"}
    (tmp_path / "bad.py").write_text("def broken(:\n")
    assert H.package_imports(tmp_path / "bad.py") == set() == H.package_imports(tmp_path / "absent.py")
    assert H.module_file("entries_absent") is None and H.module_file("*") is None
    assert H.module_file("harness.x") is None and H.module_file("") is None              # module names only
    assert H.module_file("harness").resolve() == H.PACKAGE_DIR / "harness.py"
    assert H.code_key(H.PACKAGE_DIR / "harness.py") == "tests/sagmb/sim_arithmetic/harness.py"
    assert H.code_key(tmp_path / "x" / "entries_y.py") == "entries_y.py"


def test_imported_files(tmp_path, monkeypatch):
    """The files of the modules of sys.modules by name, resolved and read without attribute hooks: a lazily loaded
    module is not run, a placeholder's __getattr__ is not called; a module without a file, a placeholder that is no
    module (None, a class, an object) and a name that sys.modules does not hold add none."""
    lazy = tmp_path / "toy_lazy.py"
    lazy.write_text('raise RuntimeError("the lazily loaded module ran")\n')
    loader = importlib.util.LazyLoader(importlib.machinery.SourceFileLoader("toy_lazy", str(lazy)))
    mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location("toy_lazy", lazy, loader=loader))
    loader.exec_module(mod)                                 # runs nothing until an attribute is read

    class Hooked:
        def __getattr__(self, attr):
            raise RuntimeError(f"__getattr__({attr!r}) called")
    for name, obj in {"toy_lazy": mod, "toy_nofile": types.ModuleType("toy_nofile"), "toy_none": None,
                      "toy_class": type("Placeholder", (), {}), "toy_hooked": Hooked()}.items():
        monkeypatch.setitem(sys.modules, name, obj)
    names = ["toy_lazy", "toy_nofile", "toy_none", "toy_class", "toy_hooked", "toy_absent", H.__name__]
    assert H.imported_files(names) == {lazy.resolve(), H.PACKAGE_DIR / "harness.py"}
    assert type(mod) is not types.ModuleType                # still not run


# ----------------------------------------------------------------------------- figures that read pinned inputs
TOY_TABLE = "design_toy.csv"


@pytest.fixture
def pinned_world(tmp_path, monkeypatch):
    """The repository, its tables and OUT in a temporary directory (the external drive elsewhere), with one design
    table that the synthetic figures read through sagmb.data.pinning.pinned_path, and no sim_design_inputs.csv."""
    repo = tmp_path / "repo"
    roots = {"REPO": repo, "TABLES": repo / "data" / "sagmb" / "tables", "INPUTS": repo / "data" / "sagmb" / "inputs",
             "OUT": tmp_path / "out", "EXT": tmp_path / "ext", "OUT_EXT": tmp_path / "ext" / "out"}
    for name, p in roots.items():
        p.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(common, name, p)
    (roots["TABLES"] / TOY_TABLE).write_text("block,n\nb1,29\nb2,29\n")
    return roots["TABLES"]


def _pin(tables, listed: dict) -> None:
    """Write sim_design_inputs.csv with one row per listed table, ``{name: sha256}`` (two data records each)."""
    rows = [f"{{TABLES}}/{name},{sha},2" for name, sha in sorted(listed.items())]
    (tables / H.PINNED_TABLE).write_text("\n".join(["path,sha256,rows", *rows]) + "\n")


def _pinned_module(calls: list) -> types.ModuleType:
    """A synthetic entry module: two figures that read the toy table through pinned_path and declare it (one with the
    role of entry 1's rung, whose flag lists it declares), and one that reads nothing."""
    from sagmb.data import pinning

    def total(ctx):
        calls.append(ctx.figure.id)
        with open(pinning.pinned_path(f"{{TABLES}}/{TOY_TABLE}"), newline="") as fh:
            return sum(int(row["n"]) for row in csv.DictReader(fh))

    def register(reg):
        reg.figure("pin.total", key="shared.mc_interval", anchor="58, 126", printed="58", kind="exact",
                   recompute=total, pinned_inputs=True)
        reg.figure("pin.rung06", key=H.REGISTER, field=H.entry_field(1), anchor="0.812 at 0.6", printed="0.812",
                   kind="exact", entry=1, role="nominal", case="rung 0.6", pinned_inputs=True,
                   recompute=lambda ctx: total(ctx) and 0.812)
        reg.figure("plain", key="shared.mc_interval", anchor="25, 58", printed="25", kind="exact",
                   recompute=lambda ctx: I.max_passing_count(500, 0.075))
        reg.flags(1, low_resolution={"rung 0.6": "the rung at fraction 0.6"})
    mod = types.ModuleType("sim_arithmetic.entries_pinned")
    mod.register = register
    return mod


def test_figures_that_read_pinned_inputs(pinned_world):
    """'not run' while sim_design_inputs.csv does not exist: located, not recomputed, failing nothing and counted;
    once the table exists the figures run like any other, and a refusal of pinned_path is an error."""
    from sagmb.data import pinning
    assert H.pinned_table() == pinning.table_path() and H.PINNED_TABLE == pinning.TABLE_NAME
    calls: list = []
    run = H.Run(source())
    res = run.check(run.load(_pinned_module(calls)))
    total, rung, plain = res.records
    assert calls == [] and res.failures == [] and res.problems == []
    for r in (total, rung):
        assert r.verdict == "not run" and r.message == H.NOT_RUN_REASON and r.pinned_inputs is True
        assert r.recomputed == [] and r.seeds == [] and r.flag is None
    assert "{TABLES}/sim_design_inputs.csv does not exist" in total.message
    assert rung.flag_check == "not evaluated" and plain.verdict == "agrees" and plain.pinned_inputs is False
    rep = run.report()
    assert rep["counts"] == {"agrees": 1, "changed": 0, "undecided": 0, "not run": 2, "error": 0}
    assert rep["pinned_table"] == {"path": "{TABLES}/sim_design_inputs.csv", "sha256": None}
    assert [(r["verdict"], r["pinned_inputs"]) for r in rep["records"]] == [("not run", True), ("not run", True),
                                                                           ("agrees", False)]
    # a missing anchor is an error before the table is looked at
    gone = one(t={**texts(), "shared.mc_interval": "rewritten by its owner"}, pinned_inputs=True)
    assert gone.verdict == "error" and "occurs 0 times" in gone.message
    # the table lists the file: the figures run and agree, with their flags
    sha = common.sha256_file(pinned_world / TOY_TABLE)
    _pin(pinned_world, {TOY_TABLE: sha})
    run = H.Run(source())
    res = run.check(run.load(_pinned_module(calls)))
    assert [r.verdict for r in res.records] == ["agrees"] * 3 and res.failures == [] and res.problems == []
    assert calls == ["pin.total", "pin.rung06"] and res.records[1].flag_check == "consistent"
    assert run.report()["pinned_table"]["sha256"] == common.sha256_file(pinned_world / H.PINNED_TABLE)
    # a refusal of pinned_path is then an error: an unlisted file, a file that changed after the pinning
    for listed, refusal in (({"design_other.csv": sha}, "UnlistedInput: {TABLES}/design_toy.csv is not listed in "
                                                         "sim_design_inputs.csv"),
                            ({TOY_TABLE: "0" * 64}, "PinMismatch: {TABLES}/design_toy.csv: sha256 ")):
        _pin(pinned_world, listed)
        res = H.Run(source()).check(H.load_registry(_pinned_module([])))
        assert [r.verdict for r in res.records] == ["error", "error", "agrees"] and len(res.failures) == 2
        assert res.records[0].message.startswith(f"recomputation raised {refusal}"), res.records[0].message
        assert res.records[1].flag_check == "not evaluated" and res.problems == []


def test_a_pinned_read_without_the_declaration_is_an_error(pinned_world):
    """A figure that reads a pinned file but does not declare it fails while the table does not exist, and says why."""
    from sagmb.data import pinning
    r = one(recompute=lambda ctx: pinning.pinned_path(f"{{TABLES}}/{TOY_TABLE}") and 58)
    assert r.verdict == "error" and r.pinned_inputs is False
    assert r.message.startswith("recomputation raised FileNotFoundError: {TABLES}/sim_design_inputs.csv missing")
    assert r.message.endswith(H.UNDECLARED_PINNED) and "declares pinned_inputs=True" in r.message
    _pin(pinned_world, {TOY_TABLE: common.sha256_file(pinned_world / TOY_TABLE)})
    assert one(recompute=lambda ctx: pinning.pinned_path(f"{{TABLES}}/{TOY_TABLE}") and 58).verdict == "agrees"


def test_a_refused_path_on_the_external_drive_is_public(pinned_world, tmp_path, monkeypatch):
    """pinned_path refuses a file on the external drive and prints the path it is given unquoted; the drive's default
    path holds a space, and the record and the report name the file as OUT_EXT/..., with no part of the drive's path."""
    from sagmb.data import pinning
    ext = tmp_path / "Crucial X6" / "MacBook"
    monkeypatch.setattr(common, "EXT", ext)
    monkeypatch.setattr(common, "OUT_EXT", ext / "outputs" / "sagmb")
    _pin(pinned_world, {TOY_TABLE: common.sha256_file(pinned_world / TOY_TABLE)})
    reg = H.Registry("entries_test")
    reg.figure("drive", key="shared.mc_interval", anchor="58, 126", printed="58", kind="exact", pinned_inputs=True,
               recompute=lambda ctx: pinning.pinned_path(common.OUT_EXT / "marginals" / "genes.parquet") and 58)
    run = H.Run(source())
    (rec,) = run.check(reg).records
    assert rec.verdict == "error" and rec.message.startswith(
        "recomputation raised PinError: OUT_EXT/marginals/genes.parquet: not under {TABLES} or {OUT}; only those "
        "files are pinned at pinning.py:"), rec.message
    text = json.dumps(run.report())
    assert "OUT_EXT/marginals/genes.parquet" in text and str(tmp_path) not in text and "Crucial X6" not in text


# ----------------------------------------------------------------------------- key source and entry modules
def _write_keys(d, items_a, items_b):
    d.mkdir(parents=True, exist_ok=True)
    (d / "keys_a.json").write_text(json.dumps({"owner": "a", "keys": items_a}))
    (d / "keys_b.json").write_text(json.dumps({"owner": "b", "keys": items_b}))
    (d / "notes.json").write_text(json.dumps({"keys": [{"key": "sim.notes", "text": "not read"}]}))
    return d


DRAFTED = ("sim.a", "sim.switch_register")          # the keys the key-source tests draft


@pytest.fixture
def pending(monkeypatch):
    """A PRESPECIFIED copy whose F1 sections are still pending and which holds none of the keys the tests draft
    (absent before F1, held after it), so that the tests keep their meaning once PRESPECIFIED holds the F1 keys."""
    mod = copy.deepcopy(common.PRESPECIFIED)
    mod["pending_f1"] = ["sim", "cond", "leadlag", "motifs", "assoc"]
    for name in DRAFTED:
        section, key = name.split(".", 1)
        mod.get(section, {}).pop(key, None)
    monkeypatch.setattr(common, "PRESPECIFIED", mod)
    return mod


def test_key_source_before_f1(tmp_path, pending):
    src, why = H.resolve_key_source({})
    assert src is None and H.KEY_DIR_ENV in why                     # never a default folder
    src, why = H.resolve_key_source({H.KEY_DIR_ENV: str(tmp_path / "absent")})
    assert src is None and "names no directory" in why
    d = _write_keys(tmp_path / "k", [{"key": "sim.a", "text": "one", "status": "new"}],
                    [{"key": "sim.switch_register", "text": {"entries": []}}])
    src, why = H.resolve_key_source({H.KEY_DIR_ENV: str(d)})
    assert why == "" and src.kind == "key_dir" and src.location == "k"           # its name, no path
    # the texts PRESPECIFIED will hold after the write: the keys it holds and the drafted ones
    assert set(src.texts) == set(H.prespecified_texts()) | set(DRAFTED)
    assert {k: src.texts[k] for k in ("sim.a", "sim.switch_register")} == {"sim.a": "one",
                                                                           "sim.switch_register": {"entries": []}}
    assert src.texts["shared.bradley_rule"] == common.PRESPECIFIED["shared"]["bradley_rule"]
    assert src.sha256 == {**{f: common.sha256_file(d / f) for f in ("keys_a.json", "keys_b.json")},
                          "PRESPECIFIED before F1": common.prespecified_hash(common.FREEZE_SECTIONS["F1"])}
    assert src.describe()["keys"] == len(H.prespecified_texts()) + 2
    (d / "keys_c.json").write_text(json.dumps({"keys": [{"key": "shared.alpha", "text": 0.05}]}))
    with pytest.raises(H.HarnessError, match="drafted keys already in PRESPECIFIED: shared.alpha$"):
        H.resolve_key_source({H.KEY_DIR_ENV: str(d)})
    (d / "keys_c.json").write_text(json.dumps({"keys": [{"key": "sim.a", "text": "two"}, {"text": "x"}]}))
    with pytest.raises(H.HarnessError, match="key sim.a also in keys_a.json; keys_c.json: a 'keys' item without"):
        H.resolve_key_source({H.KEY_DIR_ENV: str(d)})
    (d / "keys_c.json").write_text("{not json")
    with pytest.raises(H.HarnessError, match="keys_c.json: not JSON"):
        H.read_key_dir(d)
    (d / "keys_c.json").write_text("[1]")
    with pytest.raises(H.HarnessError, match="keys_c.json: no list 'keys'"):
        H.read_key_dir(d)
    with pytest.raises(H.HarnessError, match="no keys_\\*.json file"):
        H.read_key_dir(tmp_path)


def test_key_source_after_f1(tmp_path, monkeypatch):
    mod = copy.deepcopy(common.PRESPECIFIED)
    mod["pending_f1"] = []
    mod["sim"]["switch_register"] = {"entries": []}
    monkeypatch.setattr(common, "PRESPECIFIED", mod)
    src, why = H.resolve_key_source({})
    assert why == "" and src.kind == "prespecified" and src.texts["sim.switch_register"] == {"entries": []}
    assert src.texts["shared.alpha"] == 0.05 and "pending_f1" not in {k.split(".")[0] for k in src.texts}
    assert src.sha256 == {"F1 sections": common.prespecified_hash(common.FREEZE_SECTIONS["F1"])}
    with pytest.raises(H.HarnessError, match="PRESPECIFIED holds the F1 sections"):
        H.resolve_key_source({H.KEY_DIR_ENV: str(tmp_path)})


def test_report_path(tmp_path):
    assert H.report_path(tmp_path, {}) == tmp_path / H.REPORT_NAME
    assert H.report_path(tmp_path, {H.REPORT_ENV: str(tmp_path / "r.json")}) == tmp_path / "r.json"


def test_public_text():
    """Paths in the text of an exception: under the repository's roots in their public form, elsewhere by their file
    name; ratios, placeholder paths and relative paths are kept."""
    out = common.OUT / "marginals" / "immune" / "block_sums.h5"
    assert H.public_text(f"read {common.TABLES / 'design_blocks.csv'}; then '{out}'") == \
        "read {TABLES}/design_blocks.csv; then '{OUT}/marginals/immune/block_sums.h5'"
    assert H.public_text(f"({common.REPO / 'src' / 'sagmb' / 'common.py'}), {common.INPUTS / 'x.tsv'}") == \
        "({REPO}/src/sagmb/common.py), {INPUTS}/x.tsv"
    assert H.public_text(f"x={common.REPO}") == "x={REPO}"
    assert H.public_text("[Errno 2] No such file or directory: '/elsewhere/a/b.csv'") == \
        "[Errno 2] No such file or directory: 'b.csv'"
    for kept in ("{OUT}/marginals/immune/genes.parquet", "0.025 / 0.025 / 0.021", "rel^ / (rel^ + 2.13 (1 - rel^))",
                 "x/y/z", "E[F(X)]/n", "1/2/3", "a /b", "data/sagmb/tables/design_blocks.csv"):
        assert H.public_text(kept) == kept


def test_public_text_when_a_root_holds_a_space(tmp_path, monkeypatch):
    """A root whose path holds a space (a checkout under 'My Projects', SAGMB_OUT on a drive whose name has one) is
    replaced as a whole, in its absolute and its resolved form, and the external drive (its default path holds one)
    as written, as OUT_EXT/... or EXT/...; a quoted path outside the roots up to its quote."""
    base = tmp_path / "with space"
    (base / "out").mkdir(parents=True)
    (tmp_path / "a link").symlink_to(base / "out", target_is_directory=True)       # OUT, resolved to base / 'out'
    repo = base / "repo"
    for name, p in (("REPO", repo), ("TABLES", repo / "data" / "sagmb" / "tables"),
                    ("INPUTS", repo / "data" / "sagmb" / "inputs"), ("OUT", tmp_path / "a link")):
        monkeypatch.setattr(common, name, p)
    assert H.public_text(f"read {common.TABLES / 'design_blocks.csv'}; then '{common.OUT / 'x.h5'}'") == \
        "read {TABLES}/design_blocks.csv; then '{OUT}/x.h5'"
    assert H.public_text(f"({repo / 'src' / 'sagmb' / 'common.py'}), {common.INPUTS / 'x.tsv'}, "
                         f"{base / 'out' / 'y.h5'}") == "({REPO}/src/sagmb/common.py), {INPUTS}/x.tsv, {OUT}/y.h5"
    assert H.public_text(f"x={repo}: gone; see {repo}.") == "x={REPO}: gone; see {REPO}."
    ext = tmp_path / "Crucial X6" / "MacBook"
    monkeypatch.setattr(common, "EXT", ext)
    monkeypatch.setattr(common, "OUT_EXT", ext / "outputs" / "sagmb")
    # the refusal of pinning.input_key prints the path it is given unquoted
    assert H.public_text(f"PinError: {common.OUT_EXT / 'marginals' / 'genes.parquet'}: not under {{TABLES}} or "
                         "{OUT}; only those files are pinned") == \
        "PinError: OUT_EXT/marginals/genes.parquet: not under {TABLES} or {OUT}; only those files are pinned"
    assert H.public_text(f"see {ext / 'other' / 'x.h5'}") == "see EXT/other/x.h5"
    # a form that the drive shares with a root keeps the root's label (SAGMB_OUT set on the drive)
    monkeypatch.setattr(common, "OUT_EXT", common.OUT)
    assert H.public_text(f"see {common.OUT / 'y.h5'} and {ext / 'z.h5'}") == "see {OUT}/y.h5 and EXT/z.h5"
    # a path that only starts like a root is no root; a quoted path outside the roots ends at its closing quote
    assert H.public_text(f"[Errno 2] No such file or directory: '{base / 'repo2' / 'my file.csv'}'") == \
        "[Errno 2] No such file or directory: 'my file.csv'"
    assert H.public_text(f"'{repo}.git'") == "'repo.git'"
    assert H.public_text(f"('{tmp_path / 'other dir' / 'y.csv'}', \"{tmp_path / 'z dir' / 'z.csv'}\")") == \
        "('y.csv', \"z.csv\")"
    for kept in ("anchor '/ 0.025 / 0.021' occurs 0 times", "anchor '/n, then 1/2' occurs 0 times",
                 "anchor '/n (1 - rel^)/2' occurs 0 times", "'{OUT}/my dir/x.h5'", "'a / b / c'",
                 "P = I - 11'/K and v = 1/n' (a prime opens no quote)"):
        assert H.public_text(kept) == kept


def test_the_report_records_no_absolute_path(tmp_path, pending, monkeypatch):
    """The key directory by its name, next to the SHA-256 of its files; paths in the text of an exception (a
    recomputation that raised, a module that does not load) in their public form or by their file name; code files
    by their repository-relative path, an entry module outside the repository by its file name."""
    d = _write_keys(tmp_path / "drafted", [{"key": "sim.a", "text": "the largest count is 58 at n = 1,000"}], [])
    src, _ = H.resolve_key_source({H.KEY_DIR_ENV: str(d)})
    assert src.location == "drafted" and set(src.sha256) == {"keys_a.json", "keys_b.json", "PRESPECIFIED before F1"}
    raised = {"tables": f"cannot read {common.TABLES / 'design_x.csv'}",
              "repo": f"see {common.REPO / 'tests' / 'x.py'}:3",
              "elsewhere": f"[Errno 2] No such file or directory: '{tmp_path / 'scratch' / 'y.csv'}'"}
    reg = H.Registry("entries_test")
    for fid, msg in raised.items():
        def boom(ctx, msg=msg):
            raise OSError(msg)
        reg.figure(fid, key="sim.a", anchor="is 58 at", printed="58", kind="exact", recompute=boom)
    bad = types.ModuleType("sim_arithmetic.entries_bad")

    def register(reg):
        raise ImportError(f"cannot import name 'z' ({common.REPO / 'src' / 'sagmb' / 'z.py'})")
    bad.register = register
    outside = tmp_path / "modules" / "entries_outside.py"
    outside.parent.mkdir()
    outside.write_text('"""A synthetic entry module outside the repository."""\n\n\ndef register(reg):\n    pass\n')
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    run = H.Run(src)
    with pytest.raises(ImportError):
        run.load(bad)
    run.check(reg)
    run.check(run.load(file_module(outside)))
    text = run.write(tmp_path / "report.json").read_text()
    for machine in {str(tmp_path), os.path.realpath(tmp_path), str(common.REPO), str(Path.home())}:
        assert machine not in text, machine
    rep = json.loads(text)
    assert rep["code_files"] == {**every_run_code(), "entries_outside.py": common.sha256_file(outside)}
    assert rep["source"]["location"] == "drafted" and rep["source"]["sha256"] == src.sha256
    msg = {r["id"]: r["message"] for r in rep["records"]}
    assert msg["tables"].startswith("recomputation raised OSError: cannot read {TABLES}/design_x.csv at ")
    assert msg["repo"].startswith("recomputation raised OSError: see {REPO}/tests/x.py:3 at ")
    assert msg["elsewhere"].startswith("recomputation raised OSError: [Errno 2] No such file or directory: 'y.csv' ")
    assert rep["load_errors"] == [{"module": "entries_bad",
                                   "error": "ImportError: cannot import name 'z' ({REPO}/src/sagmb/z.py)"}]


def test_entry_module_discovery_and_loading(tmp_path):
    for name in ("entries_e01.py", "entries_c4.py", "helpers.py", "_entries_off.py"):
        (tmp_path / name).write_text("")
    assert H.entry_module_names(tmp_path) == ["entries_c4", "entries_e01"]
    mod = types.ModuleType("sim_arithmetic.entries_toy")
    mod.register = lambda reg: reg.figure("toy", key="shared.mc_interval", anchor="58, 126", printed="58",
                                          kind="exact", recompute=lambda ctx: 58)
    reg = H.load_registry(mod)
    assert reg.module == "entries_toy" and list(reg.figures) == ["toy"] and reg.figures["toy"].module == "entries_toy"
    with pytest.raises(H.RegistrationError, match="defines no register"):
        H.load_registry(types.ModuleType("sim_arithmetic.entries_empty"))


def test_cross_module_rules():
    a, b = H.Registry("entries_a"), H.Registry("entries_b")
    for reg in (a, b):
        reg.figure("same", key="shared.mc_interval", anchor="58, 126", printed="58", kind="exact",
                   recompute=lambda ctx: 58)
    a.flags(1)
    b.flags(1)
    b.figure("role", key=H.REGISTER, field=H.entry_field(1), anchor="0.812 at 0.6", printed="0.812", kind="exact",
             recompute=lambda ctx: 0.812, entry=2, role="nominal")
    a.flags(2)
    assert H.cross_module_problems([a, b]) == [
        "figure 'same' is registered by entries_a and entries_b",
        "the flag lists of entry 1 are declared by entries_a and entries_b",
        "entry 2: figures with a role in ['entries_b'], its flag lists in entries_a"]


def test_a_run_reports_the_cross_module_rules():
    """Two modules that each register id 'dup' and declare the lists of entry 4 are checked one by one, and agree
    one by one with the same seed; the report of their run states both problems."""
    run = H.Run(source())
    for name in ("entries_a", "entries_b"):
        reg = H.Registry(name)
        reg.figure("dup", key="shared.mc_interval", anchor="58, 126", printed="58", kind="exact",
                   recompute=lambda ctx: seeded(ctx, 58))
        reg.flags(4)
        assert run.check(reg).failures == []
    rep = run.report()
    a, b = rep["records"]
    assert a["id"] == b["id"] == "dup" and a["seeds"] == b["seeds"] == [common.seed_for("arithmetic.dup")]
    assert rep["cross_module_problems"] == ["figure 'dup' is registered by entries_a and entries_b",
                                            "the flag lists of entry 4 are declared by entries_a and entries_b"]


def test_a_module_is_checked_once_per_run():
    """A second check of a module in one run would repeat its records in the report, which cross_module_problems (one
    registry per module name) cannot see: HarnessError, and the report keeps the first check's records only."""
    run = H.Run(source())
    reg = H.Registry("entries_test")
    reg.figure("once", key="shared.mc_interval", anchor="58, 126", printed="58", kind="exact",
               recompute=lambda ctx: 58)
    assert run.check(reg).failures == []
    with pytest.raises(H.HarnessError, match="entries_test is already checked in this run"):
        run.check(reg)
    assert [r["id"] for r in run.report()["records"]] == ["once"]


ENTRY_MODULES = H.entry_module_names()


def test_entry_modules_register_cleanly():
    """Every entry module of the package imports and registers without error (no key file needed)."""
    regs = [H.load_registry(m) for m in ENTRY_MODULES]
    assert H.cross_module_problems(regs) == []
    for reg in regs:
        role_entries = {f.entry for f in reg.figures.values() if f.role is not None}
        assert role_entries <= set(reg.flag_lists), (reg.module, sorted(role_entries - set(reg.flag_lists)))


def test_design_and_s1_read_n_l_as_the_cells_with_a_finite_dpt(monkeypatch):
    """N_L of sim.leadlag_inputs and sim.leadlag_mimic ('lineage cells with a finite DPT') is one count in
    entries_design and entries_s1, n_cells of design_lineages.csv less its n_lib_O_excluded and n_nonfinite cells,
    also where those columns are not zero (they are zero in the committed table); the design figures of N_L and of
    the mimic sizes read it."""
    import pandas as pd
    D = importlib.import_module(f"{H.__package__}.entries_design")
    S = importlib.import_module(f"{H.__package__}.entries_s1")
    rows = {n: pd.Series({"lineage": n, "n_cells": 31_790 + 100 * i, "n_lib_O_excluded": 7, "n_nonfinite": 4})
            for i, n in enumerate(D.LINEAGES)}

    def lineage(name):
        D._USES[0] += 1                                  # a read of the design table, as the figures declare
        return rows[name]
    monkeypatch.setattr(D, "lineage", lineage)
    want = {n: int(rows[n].n_cells) - 11 for n in D.LINEAGES}
    assert {n: D.n_l(n) for n in D.LINEAGES} == {n: S.finite_dpt_cells(n) for n in D.LINEAGES} == want
    reg = H.load_registry("entries_design")
    ctx = types.SimpleNamespace(numbers=lambda key, field, anchor: [Decimal(4), Decimal(-2)])   # round(N_L/4, -2)
    for n in D.LINEAGES:
        assert reg.figures[f"design.lineages.inputs.n_cells.{n}"].recompute(ctx) == float(want[n])
    for n in ("B_plasma", "mono_macro"):
        assert reg.figures[f"design.mimic.n_l.{n}"].recompute(ctx) == want[n]
        assert reg.figures[f"design.mimic.n.{n}"].recompute(ctx) == int(I.round_half_up(Fraction(want[n], 4), 100))
    assert reg.figures["design.mimic.full_n"].recompute(ctx) == want["B_plasma"]


# ----------------------------------------------------------------------------- the committed arithmetic test
@pytest.fixture(scope="module")
def arithmetic_run(tmp_path_factory):
    """The run over the key source; its JSON report is written when the module's tests are done."""
    src, why = H.resolve_key_source()
    run = H.Run(src) if src is not None else None
    yield run, why
    if run is not None:
        run.write(H.report_path(tmp_path_factory.mktemp("arithmetic")))


@pytest.mark.arithmetic
def test_anchors_and_thresholds(arithmetic_run):
    """Every entry module loads, every anchor of every entry module and the threshold clauses resolve in the key
    source, and the rules over all entry modules (unique ids, an entry's lists declared once, with its role figures)
    hold (no computation)."""
    run, why = arithmetic_run
    if run is None:
        pytest.skip(why)
    t = run.source.texts
    regs, probs = [], []
    for m in ENTRY_MODULES:
        try:
            regs.append(run.load(m))
        except Exception as e:  # noqa: BLE001 - in the report's load_errors; its test_entry_module raises it
            probs.append(f"{m}: does not load: {type(e).__name__}: {e}")
    probs += H.threshold_problems(t) + H.cross_module_problems(regs)
    for reg in regs:
        for f in reg.figures.values():
            try:
                H.locate(t, f.key, f.field, f.anchor)
            except H.AnchorError as e:
                probs.append(f"{reg.module} {f.id}: {e}")
        for fl in reg.flag_lists.values():
            for name in H.FLAG_LISTS:
                for case, anchor in getattr(fl, name).items():
                    try:
                        H.locate(t, fl.key, fl.field, anchor)
                    except H.AnchorError as e:
                        probs.append(f"{reg.module} entry {fl.entry} {name} {case!r}: {e}")
    assert not probs, "\n".join(probs)


@pytest.mark.arithmetic
@pytest.mark.parametrize("module", ENTRY_MODULES or [pytest.param(None, marks=pytest.mark.skip(
    reason="no entry module (sim_arithmetic/entries_*.py) registers a figure yet"))])
def test_entry_module(arithmetic_run, module):
    """Recompute every figure of one entry module and check its flags under the comparison rule."""
    run, why = arithmetic_run
    if run is None:
        pytest.skip(why)
    res = run.check(run.load(module))
    assert not res.failures, f"{module}: {len(res.failures)} failure(s)\n" + "\n".join(res.failures)
