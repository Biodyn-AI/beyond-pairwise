"""Tests of the licensed-sentence guard and the exactly-one enumeration (sagmb.paper_assets.licensed).

* the parser reads the sentence keys and the domain and joint-constraint lines of the binding keys (tuples with
  NaN and booleans, booleans with NaN, intervals with ``integers`` and ``or NaN``, template members, ``none``) and
  lists every format, grammar and domain problem (an interval that holds no finite number, or of a count no
  integer, is empty);
* conditions are evaluated as prose_numbers evaluates a wording case (a comparison with NaN is false, strings stay
  strings, no builtins), and the compiled form of the enumeration agrees with it on the points of both passes;
* the guard selects one sentence per slot and reports missing values, values outside their declared domains (a
  template member with its placeholder unfilled among them, and -inf or inf, which bound an interval and are no
  values of it), violated joint constraints, slots with no or several true conditions, and printed NaN, infinite
  numbers, booleans or 'none';
* the enumeration counts the admissible assignments of a small fixture slot by slot, in both passes, and catches
  mutations (a duplicated, a deleted or a narrowed condition, a dropped constraint), as a mutation self-test; the
  point rule (literals lent by sets, booleans as 1 or 0, truth values at 0, intervals compared with each other
  sharing their points, integers only for a count) catches a duplicated or deleted sentence wherever the guard
  refuses the mutated keys; a rate compared with a count is tried on both sides of every integer of the count, so
  that a region on the narrow side of an integer inside a gap fails both passes where it has no true condition, as
  the guard refuses it; wording macros compared with each other tie and differ at strings that the slot names
  nowhere (template members compared with each other that share none are not enumerated); an order comparison of
  a wording macro with a template member is the documented limit of both passes (they pass a slot that the guard
  refuses at an instance between the strings that it names); a slot with no admissible assignment, a first pass
  whose points the constraints all exclude (described as such, also where the pass with constraint points is not
  enumerated or cannot evaluate a constraint) and a condition that cannot be evaluated fail; check lists every
  slot that reads a macro without a declared domain; the CLI prints the counts per component and pass, from a key
  directory or from PRESPECIFIED;
* the second pass, with constraint points, refuses slots that the first pass passes although a region that only a
  joint constraint delimits (by a literal, by comparing two intervals, by naming an instance of a template member)
  has no true condition, at the admissible values at which the guard refuses them;
* marked ``data`` and ``key_files`` (deselected by default; run alone with ``-m key_files``): the drafted F1 key
  files of the planning folder, outside the repository, give 772 sentences in 150 slots, every slot exactly-one in
  both passes, with C1 447, C2 67,468, C3 690 and C4 360 admissible assignments in the first pass and C1 447,
  C2 302,380, C3 690 and C4 389 in the pass with constraint points; skipped when the folder is absent.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_licensed_sentences.py``
"""
from __future__ import annotations

import copy
import itertools
import json
import math

import numpy as np
import pytest

from sagmb import common
from sagmb.paper_assets import licensed as L
from sagmb.paper_assets import prose_numbers as PN

NAN = float("nan")
C1, C4 = "cond.licensed_sentences", "assoc.licensed_sentences"
KEYS = [C1, C4]

COND_BINDING = "\n".join([
    "The stage writes the fixture macros (sim_fixture.csv, one row per cell).",
    "- condition-macro domains: {nRate} in [0, 1] or NaN; {wLabel} in ('calibrated', 'conservative', "
    "'not resolved at R = <R>', 'none'); {nCalls} in [0, inf] integers; {nJ} in (5, 8, 12); {nLo}, {nHi} in "
    "[0, 1] or NaN",
    "- joint constraints: not ({nLo} > {nHi}); ({nLo} >= 0) == ({nHi} >= 0)",
])
ASSOC_BINDING = "\n".join([
    "The gate outcome and its pilot flag.",
    "- condition-macro domains: {wGate} in ('pass', 'fail'); {nAssessable} in (True, False).",
    "- joint constraints: {wGate} != 'pass' or {nAssessable} == True.",
])


def S(id_, slot, cond, sentence, kind="simulation", **kw):
    return {"id": id_, "kind": kind, "slot": slot, "condition": cond, "sentence": sentence, **kw}


COND_SENTENCES = [
    S("rate.low", "sim_rate", "{nRate} <= 0.05", r"The rate was \nRate{}, at most the nominal level."),
    S("rate.high", "sim_rate", "{nRate} > 0.05", r"The rate was \nRate{}, above the nominal level."),
    S("rate.nan", "sim_rate", "not ({nRate} >= 0)", "The rate was not evaluated before gate G2."),
    S("label.cal", "sim_label", "{wLabel} == 'calibrated'", "The test was calibrated."),
    S("label.cons", "sim_label", "{wLabel} == 'conservative'", "The test was conservative."),
    S("label.other", "sim_label", "{wLabel} not in ('calibrated', 'conservative', 'none')",
      r"The test was \wLabel{}."),
    S("label.none", "sim_label", "{wLabel} == 'none'", "The label was not evaluated before gate G2."),
    S("calls.zero", "app_calls", "{nCalls} == 0", "No pair was called.", kind="application"),
    S("calls.some", "app_calls", "{nCalls} >= 1", r"\nCalls{} pairs were called.", kind="application"),
    S("j.small", "sim_j", "{nJ} in (5, 8)", r"With \nJ{} donors the rule held."),
    S("j.large", "sim_j", "{nJ} == 12", r"With \nJ{} donors the rule held as well."),
    S("size.cal", "sim_size", "0.025 <= {nLo} and {nHi} <= 0.075", r"The size was calibrated (\nLo{}, \nHi{})."),
    S("size.anti", "sim_size", "{nLo} > 0.075", r"The size was anti-conservative (\nLo{})."),
    S("size.cons", "sim_size", "{nHi} < 0.025", r"The size was conservative (\nHi{})."),
    S("size.unclear", "sim_size", "{nLo} >= 0 and not (0.025 <= {nLo} and {nHi} <= 0.075) and not ({nLo} > 0.075) "
      "and not ({nHi} < 0.025)", r"The size was of unclear calibration (\nLo{}, \nHi{})."),
    S("size.nan", "sim_size", "not ({nLo} >= 0)", "The size was not evaluated before gate G2."),
    S("unit", "app_unit", "True", "The unit of replication is the donor.", kind="application",
      outcome_independent=True),
]
ASSOC_SENTENCES = [
    S("gate.pass", "app_gate", "{wGate} == 'pass' and {nAssessable} == True", "The gate passed.", kind="application"),
    S("gate.fail", "app_gate", "{wGate} == 'fail'", "The gate failed.", kind="application"),
]
VALUES = {"nRate": 0.03, "wLabel": "calibrated", "nCalls": 7, "nJ": 12, "nLo": 0.03, "nHi": 0.07, "wGate": "pass",
          "nAssessable": True}
SELECTED = {C1: {"sim_rate": "rate.low", "sim_label": "label.cal", "app_calls": "calls.some", "sim_j": "j.large",
                 "sim_size": "size.cal", "app_unit": "unit"},
            C4: {"app_gate": "gate.pass"}}
# admissible assignments per slot, counted by hand from the enumeration rule (points at, between and beyond the
# literals; integers for a count; NaN where declared; joint constraints of the slot's macros)
ASSIGNMENTS = {"sim_rate": 5, "sim_label": 4, "app_calls": 3, "sim_j": 3, "sim_size": 21, "app_unit": 1,
               "app_gate": 3}
# the second pass, with constraint points, differs in sim_size only: its constraints compare {nLo} with {nHi}, so
# both take the breakpoints 0, 0.025, 0.075 and 1 with two points per gap (10 points and NaN each), and they admit
# the 55 pairs with {nLo} <= {nHi} and NaN for both
SECOND_ASSIGNMENTS = dict(ASSIGNMENTS, sim_size=56)


def texts() -> dict:
    """Fresh fixture key texts (the tests mutate them)."""
    return {"cond.outputs": COND_BINDING, "assoc.gate": ASSOC_BINDING,
            C1: copy.deepcopy(COND_SENTENCES), C4: copy.deepcopy(ASSOC_SENTENCES)}


def entry(t: dict, sid: str) -> dict:
    return next(e for k in KEYS for e in t[k] if e["id"] == sid)


def problems(err) -> set[str]:
    return {p.kind for p in err.value.problems}


# ----------------------------------------------------------------------------- parsing
def test_parse_sentences_and_declarations():
    t = texts()
    ss = L.parse_sentences(t, KEYS)
    assert [len(ss[k]) for k in KEYS] == [17, 2]
    assert list(L.slots_of(ss[C1])) == ["sim_rate", "sim_label", "app_calls", "sim_j", "sim_size", "app_unit"]
    unit = ss[C1][-1]
    assert unit.outcome_independent and unit.condition == "True" and unit.macros == ()
    size = next(s for s in ss[C1] if s.id == "size.cal")
    assert size.macros == ("nLo", "nHi") and size.printed == ("nLo", "nHi") and size.kind == "simulation"
    d = L.parse_declarations(t)
    assert sorted(d.domains) == ["nAssessable", "nCalls", "nHi", "nJ", "nLo", "nRate", "wGate", "wLabel"]
    rate, calls, j = d.domains["nRate"], d.domains["nCalls"], d.domains["nJ"]
    assert (rate.kind, rate.lo, rate.hi, rate.nan, rate.integer, rate.key) == (
        "interval", 0, 1, True, False, "cond.outputs")
    assert (calls.lo, calls.hi, calls.integer, calls.nan) == (0, math.inf, True, False)
    assert j.values == (5, 8, 12) and not j.nan and d.domains["nAssessable"].values == (True, False)
    assert d.domains["wGate"].key == "assoc.gate"                       # a trailing full stop is not a value
    assert [c.text for c in d.constraints] == ["not ({nLo} > {nHi})", "({nLo} >= 0) == ({nHi} >= 0)",
                                               "{wGate} != 'pass' or {nAssessable} == True"]
    assert d.constraints[2].macros == ("wGate", "nAssessable") and d.constraints[2].key == "assoc.gate"
    assert str(rate) == "[0, 1] or NaN" and str(calls) == "[0, inf] integers" and str(j) == "(5, 8, 12)"


def test_domain_line_forms():
    text = "\n".join([
        "Prose that mentions - condition-macro domains: inside a line is not read.",
        "- condition-macro domains: {nA} in (0, 1, NaN); {nB} in (0.1,); {nC} in (-0.5, 2) or NaN; {nD} in "
        "[-inf, inf] or NaN; {wE}, {wF} in ('a; b', 'robust except <variants> (not computed)', 'none'); {nG} in "
        "[0.0375, 0.0375]; {nH} in [0, 11] integers or NaN.",
        "- joint constraints: none",
        "- joint constraints: {wE} != 'a; b' or {nA} == 0; ({nD} > 0 or {nD} <= 0) == ({nC} >= -1).",
    ])
    d = L.parse_declarations({"x.binding": text, C1: [{"not": "read"}]})
    dom = d.domains
    assert dom["nA"].values[:2] == (0, 1) and math.isnan(dom["nA"].values[2]) and dom["nA"].nan
    assert dom["nB"].values == (0.1,) and dom["nC"].values[:2] == (-0.5, 2) and dom["nC"].nan
    assert (dom["nD"].lo, dom["nD"].hi, dom["nD"].nan) == (-math.inf, math.inf, True)
    assert dom["wE"] == dom["wF"] and dom["wE"].values == ("a; b", "robust except <variants> (not computed)", "none")
    assert (dom["nG"].lo, dom["nG"].hi) == (0.0375, 0.0375)
    assert (dom["nH"].integer, dom["nH"].nan, dom["nH"].hi) == (True, True, 11)
    assert [c.text for c in d.constraints] == ["{wE} != 'a; b' or {nA} == 0",
                                               "({nD} > 0 or {nD} <= 0) == ({nC} >= -1)"]


@pytest.mark.parametrize("line,msg", [
    ("- condition-macro domains: {nA} = (0, 1)", "not in the form"),
    ("- condition-macro domains: {nA} in [1, 0]", "is empty"),
    ("- condition-macro domains: {nA} in [0.2, 0.8] integers", "integers is empty"),     # no integer in it
    ("- condition-macro domains: {nA} in [inf, inf] integers", "integers is empty"),
    ("- condition-macro domains: {nA} in [inf, inf]", "is empty"),                  # bounds, no finite number
    ("- condition-macro domains: {nA} in [-inf, -inf] or NaN", "is empty"),
    ("- condition-macro domains: {nA} in [0, 1, 2]", "two limits"),
    ("- condition-macro domains: {nA} in (0, x)", "not a literal"),
    ("- condition-macro domains: {nA} in (0, 1); {nA} in (0, 2)", "declared again"),
    ("- condition-macro domains: {wA} in (0, 1)", "set of strings"),
    ("- condition-macro domains: {wA} in [0, 1]", "set of strings"),
    ("- condition-macro domains: {nA} in ('a', 'b')", "numbers, booleans or an interval"),
    ("- condition-macro domains: {nA} in (0, True)", "mixes booleans and numbers"),
    ("- condition-macro domains: {nA} in (0, 1)\n- joint constraints: {nA} + 1 > 0", "outside the condition grammar"),
    ("- condition-macro domains: {nA} in (0, 1)\n- joint constraints: {nA} == {nB}", "without a declared domain"),
])
def test_declaration_problems(line, msg):
    with pytest.raises(L.LicensedError, match=msg):
        L.parse_declarations({"x.binding": line})


def test_integer_intervals_that_hold_an_integer():
    line = "- condition-macro domains: {nA} in [0.5, inf] integers; {nB} in [-inf, 0.5] integers; {nC} in [2, 2] " \
           "integers; {nD} in [0.2, 1.2] integers or NaN"
    d = L.parse_declarations({"x.binding": line}).domains
    assert d["nA"].contains(1) and d["nB"].contains(0) and d["nC"].contains(2) and d["nD"].contains(1)
    assert not d["nD"].contains(0) and d["nD"].contains(NAN)


def _set(t, sid, **kw):
    e = entry(t, sid)
    for k, v in kw.items():
        if v is None:
            e.pop(k, None)
        else:
            e[k] = v
    return t


@pytest.mark.parametrize("mutate,msg", [
    (lambda t: t.pop(C4), "assoc.licensed_sentences: missing"),
    (lambda t: t.update({C4: {"a": 1}}), "not a JSON array"),
    (lambda t: _set(t, "rate.low", sentence=None), "members"),
    (lambda t: _set(t, "rate.low", source="x"), "members"),
    (lambda t: _set(t, "rate.low", sentence=3), "not a string"),
    (lambda t: _set(t, "rate.low", kind="result"), "kind 'result'"),
    (lambda t: _set(t, "rate.low", slot="sim-rate"), "not letters, digits and underscores"),
    (lambda t: _set(t, "rate.high", id="rate.low"), "used 2 times"),
    (lambda t: _set(t, "rate.low", id="cond.outputs"), "the id is a key name"),
    (lambda t: _set(t, "unit", outcome_independent=False), "only true is allowed"),
    (lambda t: _set(t, "rate.low", outcome_independent=True), "a condition that is not True"),
    (lambda t: _set(t, "unit", outcome_independent=None), "without outcome_independent"),
    (lambda t: _set(t, "rate.low", condition="{nRate} <= "), "does not parse"),
])
def test_sentence_format_problems(mutate, msg):
    t = texts()
    mutate(t)
    with pytest.raises(L.LicensedError, match=msg):
        L.parse_sentences(t, KEYS)


@pytest.mark.parametrize("cond", [
    "True", "{nA} <= 0.05", "0.025 <= {nA} <= 0.075", "{wA} == 'x' and not ({nB} >= 0)", "{nA} in (5, 8)",
    "{wA} not in ('a', 'b') or {nC} == True", "{nA} > -1.5", "({nA} >= 0) == ({nB} > 0 or {nB} <= 0)", "{nA}",
    "not {nA} == {nB}",
])
def test_grammar_accepts(cond):
    assert L.grammar_problem(cond) is None


@pytest.mark.parametrize("cond,msg", [
    ("{nA} + 1 > 0", "BinOp"), ("abs({nA}) > 0", "Call"), ("nA > 0", "not a macro reference"),
    ("{nA} in {nB}", "other than a tuple"), ("{nA} in ({nB}, 1)", "not a literal"), ("({nA}, 1) == (1, 1)", "tuple"),
    ("{nA} is None", "operator Is"), ("{nA} == None", "literal None"), ("-{nA} > 0", "UnaryOp"),
    ("{nA1} > 0", "Set"), ("{wA}.real > 0", "Attribute"), ("{nA} >", "does not parse"),
    ("1 if {nA} else 0", "IfExp"),
])
def test_grammar_rejects(cond, msg):
    assert msg in L.grammar_problem(cond)


# ----------------------------------------------------------------------------- evaluation
def test_evaluate_follows_prose_numbers():
    vals = {"nA": NAN, "nB": 0.05, "wC": "none", "nD": True, "nE": np.int64(12), "nF": np.bool_(False)}
    table = {"{nA} > 0": False, "{nA} <= 0": False, "{nA} == {nA}": False, "{nA} != 0": True,
             "not ({nA} >= 0)": True, "{nB} <= 0.05": True, "{wC} == 'none'": True, "{wC} != 'None'": True,
             "{nD} == True": True, "{nD} == 1": True, "{nE} in (5, 12)": True, "{nF} == False": True,
             "{nA} in (0, 1)": False, "{nA}": True}
    for cond, want in table.items():
        assert L.evaluate(cond, vals) is want, cond
        assert bool(PN._eval(cond, vals, "check")[0]) is want, cond
        names = PN.REF.findall(cond)
        assert bool(L._compile(cond, sorted(set(names)))(*(PN._val(vals[n]) for n in sorted(set(names))))) is want
    with pytest.raises(KeyError, match="nZ"):
        L.evaluate("{nZ} > 0", vals)


@pytest.mark.parametrize("constraint_points", [False, True])
def test_compiled_conditions_agree_with_the_evaluator(constraint_points):
    t = texts()
    decl = L.parse_declarations(t)
    for ss in L.parse_sentences(t, KEYS).values():
        for entries in L.slots_of(ss).values():
            pts = L.slot_points(entries, decl, constraint_points)
            names = list(pts)
            fns = [L._compile(s.condition, names) for s in entries]
            for combo in itertools.product(*pts.values()):
                vals = dict(zip(names, combo))
                for s, f in zip(entries, fns):
                    assert bool(f(*map(PN._val, combo))) is L.evaluate(s.condition, vals)


def test_domain_contains():
    d = L.parse_declarations(texts()).domains
    rate, calls, j, lab, flag = d["nRate"], d["nCalls"], d["nJ"], d["wLabel"], d["nAssessable"]
    assert rate.contains(0) and rate.contains(1) and rate.contains(NAN) and rate.contains(np.float64(0.5))
    assert not rate.contains(1.01) and not rate.contains(True) and not rate.contains("0.5") and not rate.contains(None)
    assert calls.contains(0) and calls.contains(7.0) and calls.contains(np.int64(3))
    assert not calls.contains(2.5) and not calls.contains(math.inf) and not calls.contains(-1) \
        and not calls.contains(NAN)
    assert j.contains(12.0) and not j.contains(7) and not j.contains(NAN)
    assert flag.contains(True) and flag.contains(np.bool_(False)) and not flag.contains(1) and not flag.contains(0.0)
    assert not L.Domain("set", values=(0, 1)).contains(True)            # a boolean is not a number
    assert lab.contains("none") and lab.contains("not resolved at R = 500") and lab.contains("not resolved at R = X")
    assert not lab.contains("not resolved at R = ") and not lab.contains("unclear") and not lab.contains(NAN)
    assert not lab.contains("not resolved at R = <R>")                 # a template member is not itself a value
    assert not lab.contains("not resolved at R = <R> or 500")


def test_boolean_domain_with_nan():
    """A boolean macro whose source row can be absent declares NaN, as ``or NaN`` or as a member."""
    t = {"x.binding": "- condition-macro domains: {nFlag} in (True, False) or NaN",
         C1: [S("on", "s", "{nFlag} == True", "The flag was set."), S("off", "s", "{nFlag} == False", "It was not."),
              S("nan", "s", "not ({nFlag} == True or {nFlag} == False)", "It was not evaluated before gate G2.")]}
    flag = L.parse_declarations(t).domains["nFlag"]
    assert flag == L.parse_declarations({"x.binding": "- condition-macro domains: {nFlag} in (True, False, NaN)"}) \
        .domains["nFlag"]
    assert flag.nan and flag.contains(NAN) and flag.contains(True) and flag.contains(np.bool_(False))
    assert not flag.contains(1) and not flag.contains(0.0) and str(flag) == "(True, False, NaN)"
    r = L.check(t, [C1]).results[0]
    assert r.ok and r.assignments == 3 and r.selected == {"on": 1, "off": 1, "nan": 1}
    assert L.guard(t, {"nFlag": NAN}, [C1])[C1]["s"].id == "nan"
    t[C1].pop()                                                          # the NaN case deleted
    r = L.check(t, [C1]).results[0]
    assert r.none_true == 1 and math.isnan(r.example[0]["nFlag"])


# ----------------------------------------------------------------------------- guard
def test_guard_selects_one_sentence_per_slot():
    sel = L.guard(texts(), VALUES, KEYS)
    assert {k: {slot: s.id for slot, s in v.items()} for k, v in sel.items()} == SELECTED
    np_vals = dict(VALUES, nRate=np.float64(0.03), nCalls=np.int64(7), nAssessable=np.bool_(True))
    assert L.guard(texts(), np_vals, KEYS)[C1]["sim_rate"].id == "rate.low"
    other = dict(VALUES, nRate=NAN, wLabel="not resolved at R = 500", nCalls=0, nJ=5, nLo=NAN, nHi=NAN,
                 wGate="fail", nAssessable=False)
    got = {slot: s.id for v in L.guard(texts(), other, KEYS).values() for slot, s in v.items()}
    assert got == {"sim_rate": "rate.nan", "sim_label": "label.other", "app_calls": "calls.zero", "sim_j": "j.small",
                   "sim_size": "size.nan", "app_unit": "unit", "app_gate": "gate.fail"}


@pytest.mark.parametrize("change,kinds", [
    ({"nRate": 1.5}, {"domain"}),
    ({"nCalls": 2.5}, {"domain"}),
    ({"nJ": 7}, {"domain", "none true"}),
    ({"nJ": NAN}, {"domain", "none true"}),                       # NaN outside a domain that does not declare it
    ({"nAssessable": 1}, {"domain"}),                             # a number where a boolean is declared
    ({"wLabel": "maybe"}, {"domain"}),
    ({"wLabel": "not resolved at R = <R>"}, {"domain"}),           # the template member with its placeholder
    ({"nRate": "high"}, {"domain", "error"}),
    ({"wGate": "pass", "nAssessable": False}, {"constraint", "none true"}),
    ({"nLo": 0.08, "nHi": 0.01}, {"constraint", "several true"}),
    ({"nLo": NAN, "nHi": 0.01}, {"constraint", "several true"}),
])
def test_guard_problems(change, kinds):
    with pytest.raises(L.GuardError) as err:
        L.guard(texts(), dict(VALUES, **change), KEYS)
    assert problems(err) == kinds
    assert all(p.where and p.message for p in err.value.problems)


def test_guard_reports_missing_values():
    vals = {k: v for k, v in VALUES.items() if k != "nRate"}
    with pytest.raises(L.GuardError) as err:
        L.guard(texts(), vals, KEYS)
    assert problems(err) == {"missing"} and err.value.problems[0].where == "nRate"
    t = texts()
    _set(t, "j.large", sentence=r"With \nJ{} of \nDonors{} donors.")      # a printed macro without a value
    with pytest.raises(L.GuardError) as err:
        L.guard(t, VALUES, KEYS)
    assert problems(err) == {"missing"} and "nDonors" in str(err.value)


def test_guard_refuses_unprintable_values():
    t = texts()
    _set(t, "rate.nan", sentence=r"The rate \nRate{} was not evaluated before gate G2.")
    _set(t, "label.none", sentence=r"The label was \wLabel{}.")
    _set(t, "gate.pass", sentence=r"The gate passed (\nAssessable{}).")
    with pytest.raises(L.GuardError) as err:
        L.guard(t, dict(VALUES, nRate=NAN, wLabel="none"), KEYS)
    assert problems(err) == {"printing"}
    assert sorted(p.message.split(" prints ")[0] for p in err.value.problems) == ["gate.pass", "label.none",
                                                                                  "rate.nan"]


def test_guard_refuses_printing_an_infinite_value():
    """-inf and inf bound an interval and are no values of it: the guard refuses an infinite value of a macro with an
    interval domain as outside that domain and, where the selected sentence prints it, as printing
    (prose_numbers.fmt_tex prints finite numbers only); an infinite value of a printed macro without a declared
    domain is refused as printing only."""
    values = (math.inf, -math.inf, np.float64("inf"), NAN, True, np.bool_(False), "none", 0.0, np.int64(3), 1e308,
              "a")
    assert [L.unprintable(v) for v in values] == [True] * 7 + [False] * 4
    t = {"x.binding": "- condition-macro domains: {nT} in [-inf, inf] or NaN; {nU} in [0, inf]",
         C1: [S("pos", "s", "{nT} > 0", r"The contrast was positive ($t = \nT{}$, ratio \nRatio{})."),
              S("neg", "s", "{nT} <= 0", r"The contrast was not positive ($t = \nT{}$)."),
              S("nan", "s", "not ({nT} > 0 or {nT} <= 0)", "The contrast was not computed before gate G2.")]}
    nt, nu = (L.parse_declarations(t).domains[m] for m in ("nT", "nU"))
    infinite = (math.inf, -math.inf, np.float64("inf"), np.float64("-inf"))
    assert not any(d.contains(v) for d in (nt, nu) for v in infinite)
    assert nt.contains(-1e308) and nt.contains(1e308) and nt.contains(NAN) and nu.contains(0) and nu.contains(1e308)
    assert not nu.contains(NAN) and not nu.contains(-1e-9)
    assert L.check(t, [C1]).ok
    assert L.guard(t, {"nT": 2.0, "nRatio": 1.0}, [C1])[C1]["s"].id == "pos"
    for vals, kinds in (({"nT": math.inf, "nRatio": 1.0}, {"domain", "printing"}),
                        ({"nT": -math.inf}, {"domain", "printing"}),
                        ({"nT": 2.0, "nRatio": np.float64("inf")}, {"printing"})):    # no declared domain
        with pytest.raises(L.GuardError) as err:
            L.guard(t, vals, [C1])
        assert problems(err) == kinds, vals


def test_guard_reports_several_true_conditions():
    t = texts()
    t[C1].append(S("rate.low2", "sim_rate", "{nRate} <= 0.05", "A duplicate."))
    with pytest.raises(L.GuardError) as err:
        L.guard(t, VALUES, KEYS)
    assert problems(err) == {"several true"} and "rate.low2" in str(err.value)


def test_guard_needs_declared_condition_macros():
    t = texts()
    _set(t, "j.large", condition="{nJ} == 12 and {nOther} > 0")
    with pytest.raises(L.LicensedError, match="nOther"):
        L.guard(t, dict(VALUES, nOther=1), KEYS)


def test_check_lists_every_slot_that_reads_an_undeclared_macro():
    """check names every slot whose conditions read a macro without a declared domain, with all such macros, in one
    error, as the guard names all the macros."""
    t = {"x.binding": "- condition-macro domains: {nA} in [0, 1]",
         C1: [S("z", "s1", "{nZ} > 0", "Z."), S("y", "s2", "{nY} > 0 and {nX} > 0", "Y."),
              S("a", "s3", "{nA} > 0.5", "A."), S("b", "s3", "{nA} <= 0.5", "B.")]}
    with pytest.raises(L.LicensedError) as err:
        L.check(t, [C1])
    assert err.value.problems == [f"{C1} / s1: condition macros without a declared domain ['nZ']",
                                  f"{C1} / s2: condition macros without a declared domain ['nX', 'nY']"]
    with pytest.raises(L.LicensedError, match=r"\['nX', 'nY', 'nZ'\]"):
        L.guard(t, {"nA": 0.2, "nX": 1.0, "nY": 1.0, "nZ": 1.0}, [C1])


# ----------------------------------------------------------------------------- enumeration
def test_enumeration_counts_the_admissible_assignments():
    rep = L.check(texts(), KEYS)
    assert rep.ok
    by = {r.slot: r for r in rep.results}
    assert {s: r.assignments for s, r in by.items()} == ASSIGNMENTS
    assert {s: r.second.assignments for s, r in by.items()} == SECOND_ASSIGNMENTS
    assert by["sim_size"].constraints == 2 and by["app_gate"].constraints == 1 and by["sim_rate"].constraints == 0
    assert by["sim_size"].second.constraints == 2 and by["sim_size"].second.second is None
    assert by["sim_rate"].selected == {"rate.low": 3, "rate.high": 1, "rate.nan": 1}
    assert [(s.component, s.sentences, s.slots, s.assignments) for s in rep.summaries] == \
        [("C1", 17, 6, 37), ("C4", 2, 1, 3)]
    assert [(s.second_assignments, s.failing, s.second_failing) for s in rep.summaries] == [(72, [], []), (3, [], [])]
    assert all(r.pass_ok and r.second.pass_ok and not r.printing and not r.never_selected for r in rep.results)


def _pts(conds, line):
    decl = L.parse_declarations({"x.binding": "- condition-macro domains: " + line})
    entries = [L.Sentence("k", f"s{i}", "simulation", "s", c, "") for i, c in enumerate(conds)]
    return L.slot_points(entries, decl)


def test_domain_points():
    pts = _pts
    assert pts(["{nA} <= 0.05"], "{nA} in [0, 1] or NaN")["nA"][:-1] == [0.025, 0.05, 0.525]
    assert math.isnan(pts(["{nA} <= 0.05"], "{nA} in [0, 1] or NaN")["nA"][-1])
    assert pts(["{nA} > 0"], "{nA} in [-inf, inf]")["nA"] == [-1.0, 0.0, 1.0]
    assert pts(["{nA} == {nA}"], "{nA} in [0, inf] integers")["nA"] == [0.0, 1.0, 2.0]       # no literal
    assert pts(["{nA} >= 2"], "{nA} in [0, 11] integers")["nA"] == [1.0, 2.0, 3.0, 6.0, 7.0]
    assert pts(["{nA} >= 2.5"], "{nA} in [0, 11] integers")["nA"] == [1.0, 2.0, 3.0, 6.0, 7.0]   # integers only
    lent = pts(["{nA} > {nB}", "{nB} <= 0.3"], "{nA} in [0, 1]; {nB} in (0.2, 0.7, NaN)")
    assert lent["nA"] == pytest.approx([0.1, 0.2, 0.45, 0.7, 0.85])   # a set lends its numbers, not its literals
    assert lent["nB"][:2] == [0.2, 0.7] and math.isnan(lent["nB"][2])
    flags = pts(["{nA} == {nF}"], "{nA} in [0, 3]; {nF} in (True, False)")
    assert flags["nA"] == [0.0, 0.5, 1.0, 2.0] and flags["nF"] == [True, False]       # a boolean is 1 or 0
    tail = pts(["{nA} > {nB}"], "{nA} in [0, 1] or NaN; {nB} in [0.0375, 0.0375]")   # a one-point interval
    assert tail["nA"][:-1] == pytest.approx([0.01875, 0.0375, 0.51875]) and tail["nB"] == [0.0375]
    assert pts(["{nA}", "{nA} < -5"], "{nA} in [-2, 1]")["nA"] == [-1.0, 0.0, 0.5]   # a truth value changes at 0
    assert pts(["({nB} > 0.5) == {nA}"], "{nA} in [0, 3]; {nB} in [0, 1]")["nA"] == [0.0, 0.5, 1.0, 2.0]
    assert pts(["{nA} == True"], "{nA} in [0, 3]")["nA"] == [0.5, 1.0, 2.0]
    assert pts(["{nA} in (5, 8)"], "{nA} in (5, 8, 12) or NaN")["nA"][:3] == [5, 8, 12]
    tmpl = pts(["{wA} == 'sensitive to M3'", "{wA} == 'robust'"], "{wA} in ('robust', 'sensitive to <variants>')")
    assert tmpl["wA"] == ["robust", "sensitive to X", "sensitive to M3"]  # a filled instance and the named one
    named = pts(["{wA} == 'sensitive to X'", "{wA} != 'sensitive to <variants>'"],
                "{wA} in ('robust', 'sensitive to <variants>')")
    assert named["wA"] == ["robust", "sensitive to XX", "sensitive to X"]   # the raw member is no instance
    assert pts(["{wA} == 'X'"], "{wA} in ('<a>', '<b>')")["wA"] == ["XX", "XXX", "X"]    # one instance each


def test_interval_groups_share_their_points():
    """Intervals compared with each other take the breakpoints of all of them and as many points per gap as they
    are, so that both orders inside one gap, and a tie at the literal of any of them, are enumerated."""
    pair = _pts(["{nA} > {nB}", "{nB} <= 0.3"], "{nA} in [0, 1]; {nB} in [0, 1]")
    assert pair["nA"] == pair["nB"] == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.7 / 3 + 0.3, 1.4 / 3 + 0.3, 1.0])
    chain = _pts(["{nA} < {nB}", "{nB} < {nC}", "{nC} > 0.3"], "{nA}, {nB}, {nC} in [0, 1]")
    assert chain["nA"] == chain["nB"] == chain["nC"] and len(chain["nA"]) == 9 and 0.3 in chain["nA"]
    mixed = _pts(["{nA} > {nB}"], "{nA} in [0, 11] integers; {nB} in [0, 0.5]")   # a count and a rate
    assert mixed["nA"] == [0.0, 1.0, 4.0, 7.0, 8.0, 10.0, 11.0]
    assert mixed["nB"] == pytest.approx([0.0, 1 / 6, 1 / 3, 0.5])
    rate = _pts(["{nA} == {nB}"], "{nA} in [0, 10] integers; {nB} in [0, 10]")
    assert set(rate["nA"]) <= set(rate["nB"])          # the rate takes the count's integers, so that they can tie


def _one_slot(line: str, *conds: str) -> dict:
    return {"x.binding": "- condition-macro domains: " + line,
            C1: [S(f"s{i}", "s", c, "A sentence.") for i, c in enumerate(conds)]}


# a count and a rate whose order changes inside a gap of their breakpoints, on the narrow side of the count's only
# integer in it: (conditions, the region of {nR} at {nC} = 1 with no true condition, an admissible value there)
NARROW = [(["{nC} >= {nR}", "{nC} < {nR} and not ({nC} > 0.5 and {nR} < 1.05)"], (1.0, 1.05), 1.02),
          (["{nC} <= {nR}", "{nC} > {nR} and not ({nC} < 1.5 and {nR} > 0.95)"], (0.95, 1.0), 0.98)]


@pytest.mark.parametrize("conds,region,rate", NARROW)
def test_a_count_and_a_rate_in_one_gap(conds, region, rate):
    """A rate compared with a count takes points on both sides of every integer of the count, so that their order is
    enumerated also on the narrow side of an integer inside a gap (here {nR} just above or below {nC} = 1): both
    passes fail the slot and the guard refuses a value there; with a sentence for the region, both pass and the
    guard selects it."""
    t = _one_slot("{nC} in [0, 2] integers; {nR} in [0, 2]", *conds)
    r = L.check(t, [C1]).results[0]
    assert not r.pass_ok and not r.second.pass_ok and r.none_true == r.second.none_true == 2
    gap, held = r.example
    assert held == [] and gap["nC"] == 1.0 and region[0] < gap["nR"] < region[1]
    with pytest.raises(L.GuardError) as err:
        L.guard(t, {"nC": 1, "nR": rate}, [C1])
    assert problems(err) == {"none true"}
    t[C1].append(S("rest", "s", " and ".join(f"not ({c})" for c in conds), "The rest."))
    r = L.check(t, [C1]).results[0]
    assert r.ok and r.selected["rest"] == r.second.selected["rest"] == 2 and r.never_selected == []
    assert L.guard(t, {"nC": 1, "nR": rate}, [C1])[C1]["s"].id == "rest"


def test_compared_wording_macros_tie_and_differ():
    """Wording macros compared with each other take each other's strings and, per template member, as many filled
    instances as there are such macros with one, the same for each: a slot that misses a tie or a difference at
    strings that it names nowhere fails, as the guard refuses such values; template members compared with each
    other that share none are not enumerated."""
    pair = "{wA}, {wB} in ('robust', 'sensitive to <variants>')"
    assert _pts(["{wA} == {wB}"], pair) == {"wA": ["robust", "sensitive to X", "sensitive to XX"],
                                            "wB": ["robust", "sensitive to X", "sensitive to XX"]}
    t = _one_slot(pair, "{wA} == {wB}", "{wA} != {wB} and ({wA} == 'robust' or {wB} == 'robust')")   # two variants
    r = L.check(t, [C1]).results[0]
    assert not r.ok and r.assignments == 9 and r.none_true == 2
    assert r.example == ({"wA": "sensitive to X", "wB": "sensitive to XX"}, [])
    with pytest.raises(L.GuardError) as err:
        L.guard(t, {"wA": "sensitive to M3", "wB": "sensitive to M7c"}, [C1])
    assert problems(err) == {"none true"}
    r = L.check(_one_slot(pair, "{wA} == {wB}", "{wA} != {wB}"), [C1]).results[0]
    assert r.ok and r.assignments == 9 and r.selected == {"s0": 3, "s1": 6}
    t = _one_slot("{wA} in ('<factor>',); {wB} in ('1.25', 'none')", "{wA} != {wB}")   # a member of the other set
    r = L.check(t, [C1]).results[0]
    assert not r.ok and r.none_true == 2 and r.example == ({"wA": "1.25", "wB": "1.25"}, [])
    with pytest.raises(L.GuardError) as err:
        L.guard(t, {"wA": "1.25", "wB": "1.25"}, [C1])
    assert problems(err) == {"none true"}
    # a chain: the string that only {wC} is compared with reaches {wA} through {wB}
    eq = "{wA} == {wB} and {wB} == {wC}"
    t = _one_slot("{wA}, {wB}, {wC} in ('robust', 'sensitive to <variants>')", eq + " and {wC} == 'sensitive to M3'",
                  f"not ({eq})", eq + " and {wC} != 'sensitive to M3'")
    r = L.check(t, [C1]).results[0]
    assert r.ok and r.assignments == 125                # 3 instances, 'robust' and 'sensitive to M3' for each
    t[C1].pop(0)
    r = L.check(t, [C1]).results[0]
    assert r.none_true == 1 and r.example[0] == {m: "sensitive to M3" for m in ("wA", "wB", "wC")}
    # different template members: instances can coincide, and the slot is not enumerated
    t = _one_slot("{wA} in ('sensitive to <variants>',); {wB} in ('sensitive to <variants> (not computed)',)",
                  "{wA} != {wB}")
    r = L.check(t, [C1]).results[0]
    assert not r.ok and r.not_enumerated.startswith("{wA}, {wB}: compared with each other") and not r.assignments
    assert "not enumerated" in L._describe(r) and r.never_selected == []
    with pytest.raises(L.GuardError) as err:
        L.guard(t, {"wA": "sensitive to X (not computed)", "wB": "sensitive to X (not computed)"}, [C1])
    assert problems(err) == {"none true"}
    # ... unless only a macro without a template member connects them: they then tie only at its strings
    r = L.check(_one_slot("{wA} in ('a <x>', 'none'); {wB} in ('none', 'b'); {wC} in ('c <y>', 'none')", eq,
                          f"not ({eq})"), [C1]).results[0]
    assert r.ok and r.assignments == 18 and r.selected == {"s0": 1, "s1": 17}


def test_order_comparison_of_a_template_member_is_not_covered():
    """The documented limit of both passes: a template member is tried only at filled instances and at the strings
    that the slot names, so an order comparison of a wording macro with one is not covered.  Both passes pass this
    slot, and the guard refuses an instance between the strings that it names."""
    t = _one_slot("{wA} in ('a <x>', 'none')", "{wA} <= 'a Y'", "{wA} >= 'a Z'")
    r = L.check(t, [C1]).results[0]
    assert r.ok and r.assignments == r.second.assignments == 4
    assert L.parse_declarations(t).domains["wA"].contains("a Ya")              # 'a Y' < 'a Ya' < 'a Z'
    with pytest.raises(L.GuardError) as err:
        L.guard(t, {"wA": "a Ya"}, [C1])
    assert problems(err) == {"none true"}


LT = "{nA} < {nB} and {nA} > 0 and {nB} < 1"
TIE = "{nA} == {nB} and {nB} == {nC} and {nC} == 0.3"
EQ = "{nA} == {nB} and {nA} > 0 and {nA} < 10"
OR = "({nA} or {nB}) > 0.7 and ({nA} or {nB}) < 0.9"
CMP = "({nB} > 0.5) == {nA} and {nB} > 0.5"


@pytest.mark.parametrize("line,conds,mutation,values", [
    ("{nA}, {nB} in [0, 1]", [LT, f"not ({LT})"], "duplicate", {"nA": 0.3, "nB": 0.6}),     # two orders, one gap
    ("{nA}, {nB}, {nC} in [0, 1]", [TIE, f"not ({TIE})"], "duplicate", {"nA": 0.3, "nB": 0.3, "nC": 0.3}),
    ("{nA} in [0, 10] integers; {nB} in [0, 10]", [EQ, f"not ({EQ})"], "duplicate", {"nA": 4, "nB": 4.0}),  # tie
    #                                                 (the rate takes the count's integers, else they never tie)
    ("{nA} in [-2, 1]", ["{nA}", "not {nA}"], "delete", {"nA": 0.0}),                      # a truth value
    ("{nA}, {nB} in [0, 1]", [OR, f"not ({OR})"], "duplicate", {"nA": 0.8, "nB": 0.2}),     # an operand of or
    ("{nA} in [0, 3]; {nB} in [0, 1]", [CMP, f"not ({CMP})"], "duplicate", {"nA": 1.0, "nB": 0.75}),
    ("{nA} in [0, 3]", ["{nA} == True", "{nA} != True"], "duplicate", {"nA": 1.0}),          # a boolean literal
])
def test_point_rule_mutations(line, conds, mutation, values):
    """Mutation self-test of the point rule: in each slot below, duplicating the sentence that holds at
    ``values``, or deleting it, is caught by the enumeration, and the guard refuses ``values`` too."""
    t = {"x.binding": "- condition-macro domains: " + line,
         C1: [S(f"s{i}", "s", c, "A sentence.") for i, c in enumerate(conds)]}
    assert L.check(t, [C1]).ok
    held = L.guard(t, values, [C1])[C1]["s"]
    if mutation == "duplicate":
        t[C1].append(S("copy", "s", held.condition, "A copy."))
    else:
        t[C1] = [e for e in t[C1] if e["id"] != held.id]
    r = L.check(t, [C1]).results[0]
    assert (r.several_true if mutation == "duplicate" else r.none_true) > 0 and not r.ok
    with pytest.raises(L.GuardError) as err:
        L.guard(t, values, [C1])
    assert problems(err) == {"several true" if mutation == "duplicate" else "none true"}


def test_integer_points_stay_in_the_domain():
    """A count is enumerated at integers only, also next to a literal that is not one (the guard agrees)."""
    t = {"x.binding": "- condition-macro domains: {nA} in [0, 11] integers",
         C1: [S("low", "s", "{nA} <= 1", "A."), S("two", "s", "{nA} >= 2 and {nA} < 2.5", "B."),
              S("high", "s", "{nA} >= 2.5", "C.")]}
    r = L.check(t, [C1]).results[0]
    assert r.ok and r.assignments == 6 and r.selected == {"low": 2, "two": 1, "high": 3}
    assert [L.guard(t, {"nA": v}, [C1])[C1]["s"].id for v in range(12)] == ["low"] * 2 + ["two"] + ["high"] * 9


def test_enumeration_needs_an_admissible_assignment():
    t = {"x.binding": "- condition-macro domains: {nA} in [0, 1]\n- joint constraints: {nA} > 0.5; {nA} < 0.5",
         C1: [S("a", "s", "{nA} > 0.5", "A."), S("b", "s", "{nA} > 0.7", "B.")]}
    rep = L.check(t, [C1])
    r = rep.results[0]
    assert r.assignments == r.second.assignments == 0 and r.constraints == 2 and not r.exactly_one and not rep.ok
    assert "no admissible assignment" in L._describe(r) and "no admissible assignment" in L._describe(r.second)
    with pytest.raises(L.GuardError) as err:
        L.guard(t, {"nA": 0.6}, [C1])
    assert problems(err) == {"constraint"}


def test_first_pass_points_that_the_constraints_all_exclude():
    """A first pass whose points a constraint all excludes fails, described as such and not as a slot without
    admissible assignments: the pass with constraint points admits one, at which the guard selects a sentence.  The
    same holds where that pass is not enumerated (too many assignments, or template members compared with each
    other that share none; the guard selects a sentence at an admissible value) or cannot evaluate a constraint at
    its points (the guard refuses such an outcome as an error)."""
    t = {"x.binding": "- condition-macro domains: {nA} in [0, 1]\n- joint constraints: {nA} > 0.6",
         C1: [S("hi", "s", "{nA} > 0.1", "A."), S("lo", "s", "{nA} <= 0.1", "B.")]}
    rep = L.check(t, [C1])
    r = rep.results[0]
    assert r.assignments == 0 and not r.pass_ok and r.second.assignments == 1 and r.second.pass_ok and not rep.ok
    assert L._describe(r) == f"{C1} / s: no point of this pass is admissible (1 admissible assignments with " \
        "constraint points)"
    assert L.guard(t, {"nA": 0.8}, [C1])[C1]["s"].id == "hi"
    r = L.check(t, [C1], max_assignments=4).results[0]      # 3 first-pass points, 5 with constraint points
    assert r.assignments == 0 and r.second.too_large == 5
    assert L._describe(r) == f"{C1} / s: no point of this pass is admissible (the pass with constraint points is " \
        "not enumerated)"
    t["x.binding"] += "; {nA} < 0.6 or {nA} > 'x'"         # not evaluable above 0.6, where no first-pass point lies
    r = L.check(t, [C1]).results[0]
    assert (r.assignments, r.errors, r.second.assignments, r.second.errors) == (0, 0, 0, 1)
    assert L._describe(r) == f"{C1} / s: no point of this pass is admissible (a joint constraint cannot be " \
        "evaluated in 1 assignments with constraint points)"
    with pytest.raises(L.GuardError) as err:
        L.guard(t, {"nA": 0.8}, [C1])
    assert problems(err) == {"error"}
    t = _one_slot("{wA} in ('a <x>', 'none'); {wB} in ('<y>', 'none')", "{wA} != 'none' and {wB} != 'none'",
                  "{wA} == 'none' or {wB} == 'none'")
    t["x.binding"] += "\n- joint constraints: {wA} != {wB}; {wA} == 'a 1'"     # only the constraints compare them
    r = L.check(t, [C1]).results[0]
    assert r.assignments == 0 and not r.not_enumerated and "share no template member" in r.second.not_enumerated
    assert L._describe(r) == f"{C1} / s: no point of this pass is admissible (the pass with constraint points is " \
        "not enumerated)"
    assert L.guard(t, {"wA": "a 1", "wB": "b"}, [C1])[C1]["s"].id == "s0"


def test_enumeration_reports_evaluation_errors():
    """An order comparison of a string with a number is in the grammar but cannot be evaluated: the enumeration
    reports it per slot, as the guard does, instead of raising."""
    t = {"x.binding": "- condition-macro domains: {wA} in ('a', 'b'); {nB} in [0, 1]",
         C1: [S("p", "s", "{wA} > 0.5", "P."), S("q", "s", "not ({wA} > 0.5)", "Q."),
              S("u", "u", "{nB} > 0.5", "U."), S("v", "u", "{nB} <= 0.5", "V.")]}
    bad, good = L.check(t, [C1]).results
    assert bad.errors == 2 and bad.assignments == 2 and not bad.exactly_one and good.ok
    assert bad.error[0] == {"wA": "a"} and bad.error[1].startswith("p: TypeError")
    assert "cannot be evaluated in 2" in L._describe(bad)
    with pytest.raises(L.GuardError) as err:
        L.guard(t, {"wA": "a", "nB": 0.2}, [C1])
    assert problems(err) == {"error"}
    t["x.binding"] += "\n- joint constraints: {wA} < 1"
    bad = L.check(t, [C1]).results[0]
    assert bad.errors == 2 and bad.assignments == 0 and bad.error[1].startswith("joint constraint '{wA} < 1'")
    assert "no admissible assignment" not in L._describe(bad)


def _slot(rep, slot):
    return next(r for r in rep.results if r.slot == slot)


@pytest.mark.parametrize("name,mutate,slot,failure", [
    ("duplicated condition", lambda t: t[C1].append(S("rate.copy", "sim_rate", "{nRate} <= 0.05", "Copy.")),
     "sim_rate", "several_true"),
    ("deleted condition", lambda t: t[C1].remove(entry(t, "rate.nan")), "sim_rate", "none_true"),
    ("deleted NaN case of a pair", lambda t: t[C1].remove(entry(t, "size.nan")), "sim_size", "none_true"),
    ("gap at a literal", lambda t: _set(t, "rate.low", condition="{nRate} < 0.05"), "sim_rate", "none_true"),
    ("gap at an integer", lambda t: _set(t, "calls.some", condition="{nCalls} > 1"), "app_calls", "none_true"),
    ("overlap of strings", lambda t: _set(t, "label.other", condition="{wLabel} not in ('calibrated', 'none')"),
     "sim_label", "several_true"),
    ("gap at a string", lambda t: _set(t, "label.none", condition="{wLabel} == 'nothing'"), "sim_label",
     "none_true"),
    ("dropped joint constraint", lambda t: t.update({"assoc.gate": ASSOC_BINDING.split("\n- joint")[0]}),
     "app_gate", "none_true"),
    ("dropped order constraint", lambda t: t.update({"cond.outputs": COND_BINDING.replace(
        "not ({nLo} > {nHi}); ", "")}), "sim_size", "several_true"),
])
def test_mutations_are_caught(name, mutate, slot, failure):
    """Mutation self-test: each mutation of the exactly-one fixture fails exactly the slot it touches."""
    t = texts()
    mutate(t)
    rep = L.check(t, KEYS)
    bad = [r.slot for r in rep.results if not r.ok]
    assert bad == [slot], name
    r = _slot(rep, slot)
    assert getattr(r, failure) > 0 and r.example is not None, name


def test_enumeration_reports_printing_and_size():
    t = texts()
    _set(t, "rate.nan", sentence=r"The rate \nRate{} was not evaluated before gate G2.")
    r = _slot(L.check(t, KEYS), "sim_rate")
    assert r.exactly_one and not r.ok and len(r.printing) == 1 and r.printing[0][:2] == ("rate.nan", "nRate")
    big = _slot(L.check(texts(), KEYS, max_assignments=20), "sim_size")
    assert big.too_large == 42 and not big.ok and big.assignments == 0 and big.second.too_large == 121


# slots that the first pass passes although a region that only the joint constraint delimits has no true condition:
# (domains, constraint, conditions, an admissible value in that region, the admissible assignments of the first and
# of the second pass and those of the second pass without a true condition)
GAPS = [
    # a literal that only the constraint names: {nA} in (0.5, 0.7) with {nB} false
    ("{nA} in [0, 1]; {nB} in (True, False)", "{nB} == True or {nA} > 0.5",
     ["{nB} == True", "{nB} == False and {nA} >= 0.7"], {"nA": 0.6, "nB": False}, (5, 8, 1)),
    # intervals that only the constraint compares: {nHi} in (0.02, 0.04) with {nLo} <= {nHi}
    ("{nLo}, {nHi} in [0, 1]", "{nLo} <= {nHi}",
     ["{nLo} >= 0.1", "{nLo} < 0.1 and not ({nHi} > 0.02 and {nHi} < 0.04)"], {"nLo": 0.01, "nHi": 0.03}, (2, 91, 11)),
    # an instance of a template member that only the constraint names
    ("{wA} in ('robust', 'sensitive to <variants>'); {nB} in (True, False)",
     "{wA} == 'robust' or {wA} == 'sensitive to M3' or {nB} == True",
     ["{wA} == 'robust'", "{wA} != 'robust' and {nB} == True"], {"wA": "sensitive to M3", "nB": False}, (3, 5, 1)),
]


@pytest.mark.parametrize("line,constraint,conds,values,counts", GAPS)
def test_constraint_points_catch_a_gap(line, constraint, conds, values, counts):
    """The first pass tries the region at a point that the constraint excludes and passes; the second pass, with
    constraint points, tries it at admissible points with no true condition and fails, and the guard refuses an
    admissible value there.  With a sentence for the region, both passes pass and the guard selects it."""
    t = {"x.binding": f"- condition-macro domains: {line}\n- joint constraints: {constraint}",
         C1: [S(f"s{i}", "s", c, "A sentence.") for i, c in enumerate(conds)]}
    rep = L.check(t, [C1])
    r = rep.results[0]
    assert r.pass_ok and r.constraints == 1 and not r.second.pass_ok and not r.ok and not rep.ok
    assert (r.assignments, r.second.assignments, r.second.none_true) == counts and not r.second.several_true
    gap, held = r.second.example
    assert held == [] and L.evaluate(constraint, gap) and L.evaluate(constraint, values)       # admissible gaps
    with pytest.raises(L.GuardError) as err:
        L.guard(t, values, [C1])
    assert problems(err) == {"none true"}
    t[C1].append(S("rest", "s", " and ".join(f"not ({c})" for c in conds), "The rest."))
    r = L.check(t, [C1]).results[0]
    assert r.ok and not r.selected["rest"] and r.second.selected["rest"] == counts[2] and r.never_selected == []
    assert L.guard(t, values, [C1])[C1]["s"].id == "rest"


# ----------------------------------------------------------------------------- key texts and CLI
def _four(t: dict) -> dict:
    return dict(t, **{"leadlag.licensed_sentences": [], "motifs.licensed_sentences": []})


def _write_key_files(d, t: dict):
    d.mkdir(parents=True, exist_ok=True)
    items = [{"key": k, "text": v, "status": "new"} for k, v in t.items()]
    (d / "keys_a.json").write_text(json.dumps({"owner": "a", "keys": items[:2]}))
    (d / "keys_b.json").write_text(json.dumps({"owner": "b", "keys": items[2:]}))
    (d / "other.json").write_text(json.dumps({"keys": [{"key": "cond.outputs", "text": "not read"}]}))
    return d


def test_key_dir_texts(tmp_path):
    t = _four(texts())
    assert L.key_dir_texts(_write_key_files(tmp_path / "k", t)) == t
    with pytest.raises(L.LicensedError, match="no keys_"):
        L.key_dir_texts(tmp_path / "empty")
    (tmp_path / "k" / "keys_c.json").write_text(json.dumps({"keys": [{"key": "cond.outputs", "text": "x"}]}))
    with pytest.raises(L.LicensedError, match="also in keys_a.json"):
        L.key_dir_texts(tmp_path / "k")
    (tmp_path / "k" / "keys_c.json").write_text(json.dumps([1, 2]))
    with pytest.raises(L.LicensedError, match="no list 'keys'"):
        L.key_dir_texts(tmp_path / "k")
    (tmp_path / "k" / "keys_c.json").write_text('{"keys": [')
    with pytest.raises(L.LicensedError, match="keys_c.json: not JSON"):
        L.key_dir_texts(tmp_path / "k")


def test_cli_check_on_a_key_dir(tmp_path, capsys):
    d = _write_key_files(tmp_path / "k", _four(texts()))
    assert L.main(["check", "--key-dir", str(d)]) == 0
    out = capsys.readouterr().out
    assert "8 declared condition macros and 3 joint constraints in 2 keys" in out
    assert "C1 cond.licensed_sentences: 17 sentences in 6 slots, 37 admissible assignments, slots that fail: 0" in out
    assert "C1 cond.licensed_sentences, pass with constraint points: 72 admissible assignments, slots that fail: 0" \
        in out
    assert "C2 leadlag.licensed_sentences: 0 sentences in 0 slots" in out
    assert "19 sentences in 7 slots, 40 admissible assignments; every slot exactly-one" in out
    assert "pass with constraint points: 75 admissible assignments; every slot exactly-one" in out
    t = _four(texts())
    t[C1].remove(entry(t, "rate.nan"))
    assert L.main(["check", "--key-dir", str(_write_key_files(tmp_path / "bad", t)), "--slots"]) == 1
    out = capsys.readouterr().out
    assert "slots that fail: 1" in out and "cond.licensed_sentences / sim_rate: no true condition in 1" in out
    assert "1 slots fail" in out and "sim_rate: 2 sentences" in out


def test_cli_prints_the_pass_with_constraint_points(tmp_path, capsys):
    """The counts of the first pass are printed as before, those of the second pass on their own lines; the check
    fails when the second pass fails."""
    line, constraint, conds, _, _ = GAPS[0]
    t = _four({"x.binding": f"- condition-macro domains: {line}\n- joint constraints: {constraint}",
               C1: [S(f"s{i}", "s", c, "A sentence.") for i, c in enumerate(conds)], C4: []})
    assert L.main(["check", "--key-dir", str(_write_key_files(tmp_path / "k", t)), "--slots"]) == 1
    out = capsys.readouterr().out
    assert "C1 cond.licensed_sentences: 2 sentences in 1 slots, 5 admissible assignments, slots that fail: 0" in out
    assert "C1 cond.licensed_sentences, pass with constraint points: 8 admissible assignments, slots that fail: 1" \
        in out
    assert "cond.licensed_sentences / s: no true condition in 1; e.g. {'nA': 0.6, 'nB': False} -> []" in out
    assert "2 sentences in 1 slots, 5 admissible assignments; every slot exactly-one" in out
    assert "pass with constraint points: 8 admissible assignments; 1 slots fail" in out
    assert "s: 2 sentences, 2 macros, 5 admissible assignments (8 with constraint points), 1 constraints applied, " \
        "FAILS" in out


def test_cli_check_on_prespecified(monkeypatch, capsys):
    t = _four(texts())
    pre = {"cond": {"outputs": t["cond.outputs"], "licensed_sentences": t[C1]},
           "assoc": {"gate": t["assoc.gate"], "licensed_sentences": t[C4]},
           "leadlag": {"licensed_sentences": []}, "motifs": {"licensed_sentences": []}, "pending_f1": []}
    monkeypatch.setattr(common, "PRESPECIFIED", pre)
    assert L.prespecified_texts() == t
    assert L.main(["check"]) == 0 and "every slot exactly-one" in capsys.readouterr().out
    monkeypatch.setattr(common, "PRESPECIFIED", {"cond": {"outputs": t["cond.outputs"]}})
    assert L.main(["check"]) == 1
    assert "cond.licensed_sentences: missing" in capsys.readouterr().out


# ----------------------------------------------------------------------------- drafted F1 key files
DRAFT_COUNTS = {"C1": (304, 64, 447), "C2": (249, 39, 67468), "C3": (129, 30, 690), "C4": (90, 17, 360)}
DRAFT_SECOND = {"C1": 447, "C2": 302380, "C3": 690, "C4": 389}     # admissible assignments with constraint points


@pytest.mark.data
@pytest.mark.key_files
def test_drafted_key_files_are_exactly_one(draft_key_files):
    files = draft_key_files
    sha = {p.name: common.sha256_file(p) for p in files}
    t = L.key_dir_texts(files[0].parent)
    rep = L.check(t)
    got = {s.component: (s.sentences, s.slots, s.assignments) for s in rep.summaries}
    assert got == DRAFT_COUNTS, f"counts {got} on the key files {sha}"
    second = {s.component: s.second_assignments for s in rep.summaries}
    assert second == DRAFT_SECOND, f"counts with constraint points {second} on the key files {sha}"
    assert sum(s.sentences for s in rep.summaries) == 772 and len(rep.results) == 150
    assert [r.slot for r in rep.results if not r.pass_ok] == [], sha                 # the first pass
    assert [r.slot for r in rep.results if not r.second.pass_ok] == [], sha          # the pass with constraint points
    assert rep.ok and all(r.ok for r in rep.results)
    assert (len(rep.declarations.domains), len(rep.declarations.constraints)) == (170, 120), sha
    decl = rep.declarations
    sentences = L.parse_sentences(t)
    for ss in sentences.values():                       # the guard accepts every value that the enumeration uses
        for entries in L.slots_of(ss).values():
            for constraint_points in (False, True):
                for name, pts in L.slot_points(entries, decl, constraint_points).items():
                    assert all(decl.domains[name].contains(p) for p in pts), (entries[0].slot, name)
    # mutation self-test on the drafted keys: in one slot per component, deleting a selected sentence leaves an
    # assignment with no true condition, and duplicating it gives one with two, in both passes
    for key, ss in sentences.items():
        r = next(x for x in rep.results if x.key == key and x.sentences > 1 and x.selected[x.ids[0]])
        entries = L.slots_of(ss)[r.slot]
        dropped = L.enumerate_slot(entries[1:], decl)
        for p in (dropped, dropped.second):
            assert p.none_true > 0 and not p.several_true, (key, r.slot)
        dup = L.Sentence(key, entries[0].id + ".copy", entries[0].kind, r.slot, entries[0].condition, "")
        doubled = L.enumerate_slot(entries + [dup], decl)
        for p in (doubled, doubled.second):
            assert p.several_true > 0 and not p.none_true, (key, r.slot)
