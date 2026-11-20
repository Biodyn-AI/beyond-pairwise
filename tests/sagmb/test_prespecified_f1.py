"""Regression tests of the keys that the F1 write added to ``common.PRESPECIFIED``, against ``shared.wording_rule``.

The tests read the written keys (the four licensed-sentence keys and the keys that bind their macros) with the
repository's own functions, ``sagmb.paper_assets.licensed``, ``checker``, ``style`` and ``prose_numbers``:

* format: every entry of the four sentence keys has the members ``id, kind, slot, condition, sentence`` (strings),
  a kind ``simulation`` or ``application`` and a slot name of letters, digits and underscores; ids and slot names
  are unique over the four keys and no id is a key name; ``outcome_independent`` is ``true`` and stands exactly on
  the sentences whose condition is ``True``;
* paper checker: every sentence passes ``scan_literals`` (with the identifiers that the wording rule adds to
  ``IDENT_ALLOW``, which holds each of them), ``scan_words``, ``scan_placeholders`` and ``latex_text_problems`` as
  written, and prints its macros as ``\\nName{}`` or ``\\wName{}``;
* grammar: every condition and every joint constraint is in the condition grammar;
* declared domains and joint constraints: the lines parse, every macro that a condition reads is declared, once,
  in a key that is not a sentence key;
* exactly-one: every slot passes both passes of the enumeration, no selected sentence prints NaN, an infinite
  number, a boolean or 'none', the declared domains hold every enumeration point, and a deleted or duplicated
  sentence is caught on the written keys;
* deferral wording: in a body slot or a recommendation row, a sentence that a deferral status ('unevaluable',
  'deferred') selects says 'before gate G2'; so does a sentence of a recommendation row, and a simulation sentence
  of any other body slot, that holds when an 'unevaluable' register status forces a macro it reads to a deferral
  value (an application sentence of a body slot is not held to this second check); a simulation sentence without
  these words that a 'none' or NaN value selects is the outcome of a rule that ran (its condition needs a status
  'evaluated' or 'complete');
* abstract slots: their number per component, full sentences of at most 12 words at the longest declared value of
  every macro they print (a wording macro that they print has a declared set of strings);
* recommendation rows: the slots are those that ``shared.wording_rule`` lists, and every sentence has the three
  parts 'Pitfall: ', 'Consequence: ' and 'Remedy: ', in this order, each ending with a full stop;
* fixed words: the words and limits that the tests above use ('before gate G2', the status values, 12 words, the
  numbers of abstract slots, the three parts of a row) are those that ``shared.wording_rule`` states;
* macros: every macro of a condition or a sentence is named in a key that declares domains (by its name, or by a
  name pattern with ``<...>`` placeholders); no macro has two specifications over the parts of ``numbers.tex``, a
  component whose part ``numbers_<component>.py`` exists has one specification for each of its macros, and until
  then only the macros of stage S0 are specified;
* constants that committed code reads from PRESPECIFIED (the band of ``shared.bradley_rule`` and the ratio of the
  C3 margin by a regex, ``shared.alpha``, the C4 margin): the binding keys state the values that the code reads;
* constants that the bindings state as read from a PRESPECIFIED text by a regex, for a part of ``numbers.tex``
  that is not written yet: the source text holds the passage once, with the value that the binding states;
* committed design tables of the S1 reference run: the bindings state the rows and columns that the test reads,
  and the macros that they define on them take the values that the key texts quote.

The counts that depend on the key texts are the literal :data:`COUNTS`, between the two marker lines, with a
digest of the declared domains and joint constraints as they parse (``declarations_sha256``: a changed value,
bound or literal of a declaration changes it); :func:`f1_counts` recomputes them from PRESPECIFIED, and
``python tests/sagmb/test_prespecified_f1.py`` prints the literal for the keys as they stand.  The phrases of
:data:`RULE_PHRASES`, :data:`RULE_IDENTIFIERS`, :data:`STATED`, :data:`REGEX_READ` and :data:`QUOTED` are copied
from key texts.  After the F1 freeze none of them changes, because the keys cannot change.

The whole module is skipped while ``PRESPECIFIED['pending_f1']`` lists a section.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_prespecified_f1.py``
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import itertools
import math
import pprint
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

if __name__ == "__main__":                                # run as a script: put src on the path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from sagmb import common  # noqa: E402
from sagmb.paper_assets import checker as C  # noqa: E402
from sagmb.paper_assets import licensed as L  # noqa: E402
from sagmb.paper_assets import prose_numbers as PN  # noqa: E402
from sagmb.paper_assets import prose_numbers_spec as SPEC  # noqa: E402
from sagmb.paper_assets import style as S  # noqa: E402

pytestmark = pytest.mark.skipif(bool(common.PRESPECIFIED["pending_f1"]),
                                reason="the F1 sections are pending; their keys are written at the F1 write")

COMPONENT = {key: comp for comp, key in L.LS_KEYS.items()}          # sentence key -> C1..C4
PARTS = {"C1": "cond", "C2": "leadlag", "C3": "motifs", "C4": "assoc"}   # numbers_<part>.py of a component
PROSE = "sec_results.tex"                                           # a prose file name for the checker scans
G2_WORDS = "before gate G2"
DEFERRAL = ("unevaluable", "deferred")                              # status values of a deferral
REGISTER = {"evaluated", "unevaluable"}                             # status values of a register entry
DONE = ("evaluated", "complete")                                    # status values of a quantity that ran
ABSTRACT_MAX_WORDS = 12
MACRO_USE = re.compile(r"\\([nw][A-Z][A-Za-z]*)(\{\})?")
# a macro name in a key text, or a name pattern such as nAssocRho<P>Lo (each <...> stands for letters)
NAME_TOKEN = re.compile(r"(?<![A-Za-z{\\])[nw][A-Z][A-Za-z]*(?:<[A-Za-z]+>[A-Za-z]*)*")
RECOMMEND_NAME = re.compile(r"\b[a-z0-9_]*recommend_[a-z0-9_]+\b")
_PART = r"(?:(?!Pitfall: |Consequence: |Remedy: ).)+\."
RECOMMEND_ROW = re.compile(rf"Pitfall: {_PART} Consequence: {_PART} Remedy: {_PART}", re.S)

# >>> recorded counts (the output of f1_counts() on the keys as written; printed by running this file)
COUNTS = {'keys': {'shared': 67, 'sim': 60, 'cond': 41, 'leadlag': 45, 'motifs': 26, 'assoc': 20, 'app': 0},
          'sentences': {'C1': 304, 'C2': 249, 'C3': 129, 'C4': 90},
          'slots': {'C1': 64, 'C2': 39, 'C3': 30, 'C4': 17},
          'simulation': {'C1': 102, 'C2': 39, 'C3': 40, 'C4': 47},
          'application': {'C1': 202, 'C2': 210, 'C3': 89, 'C4': 43},
          'outcome_independent': {'C1': 1, 'C2': 5, 'C3': 1, 'C4': 0},
          'abstract_slots': {'C1': 2, 'C2': 2, 'C3': 1, 'C4': 2},
          'recommend_slots': {'C1': 6, 'C2': 5, 'C3': 5, 'C4': 2},
          'recommend_sentences': {'C1': 30, 'C2': 14, 'C3': 16, 'C4': 6},
          'before_gate_g2': {'C1': 27, 'C2': 26, 'C3': 22, 'C4': 16},
          'macros': {'C1': 253, 'C2': 136, 'C3': 141, 'C4': 91},
          'number_macros': {'C1': 144, 'C2': 101, 'C3': 115, 'C4': 71},
          'wording_macros': {'C1': 109, 'C2': 35, 'C3': 26, 'C4': 20},
          'condition_macros': {'C1': 60, 'C2': 47, 'C3': 35, 'C4': 28},
          'printed_macros': {'C1': 201, 'C2': 118, 'C3': 119, 'C4': 68},
          'assignments': {'C1': 447, 'C2': 67449, 'C3': 690, 'C4': 360},
          'assignments_with_constraint_points': {'C1': 447, 'C2': 302361, 'C3': 690, 'C4': 389},
          'rule_outcomes_without_the_words': {'C1': 0, 'C2': 2, 'C3': 0, 'C4': 6},
          'reach_statuses': {'C1': ['wCondFdrOutcome', 'wCondJminOutcome', 'wCondLOutcome'],
                             'C2': ['wLlLambdaOutcome', 'wLlMEightOutcome', 'wLlMSevenOutcome'],
                             'C3': ['wMotifsEntryEightOutcome', 'wMotifsEntryNineOutcome', 'wMotifsEntrySevenOutcome'],
                             'C4': ['wAssocFloorStatus',
                                    'wAssocKappaSEMStatus',
                                    'wAssocKappaSEStatus',
                                    'wAssocMStatus',
                                    'wAssocPartialStatus']},
          'reach_assignments': {'C1': 45, 'C2': 52, 'C3': 115, 'C4': 63},
          'largest_slot': ['abstract_m10', 57600],
          'macros_in_all': 620,
          'macros_of_several_components': ['nAlpha'],
          'domains': {'declared': 172,
                      'read_by_a_condition': 170,
                      'intervals': 33,
                      'intervals_with_nan': 31,
                      'intervals_of_integers': 6,
                      'sets_of_strings': 123,
                      'sets_of_strings_with_none': 41,
                      'sets_of_booleans': 5,
                      'sets_of_numbers': 11},
          'declared_and_not_read': ['wLlShuffleUnrelPulse', 'wLlShuffleUnrelSigmoid'],
          'boolean_macros': ['nAssocAppCut',
                             'nAssocGateFailC',
                             'nAssocGatePairAssessable',
                             'nAssocMAssessable',
                             'nAssocPartialTestable'],
          'number_macros_never_nan': ['nAssocAppCut',
                                      'nAssocBiasMargin',
                                      'nAssocGateFailC',
                                      'nAssocGatePairAssessable',
                                      'nAssocMAssessable',
                                      'nAssocPartialTestable',
                                      'nCondJmin',
                                      'nCondNcalls',
                                      'nLlLambda',
                                      'nLlLambdaDefault',
                                      'nMotifsUpperTailBound'],
          'template_members': ['<factor with two decimals>',
                               'not resolved at R = <R>',
                               'not resolved at n = <n>',
                               'robust except <variants> (not computed)',
                               'sensitive to <variants>',
                               'sensitive to <variants>; <variants> not computed',
                               'within the band at R = <R>'],
          'constraints': {'declared': 120, 'that_apply_to_no_slot': 44},
          'binding_keys': {'assoc.decision': [4, 17],
                           'assoc.gate': [4, 7],
                           'cond.outputs': [37, 23],
                           'leadlag.placebo_details': [23, 10],
                           'motifs.outputs': [20, 6],
                           'sim.assoc_metrics': [20, 16],
                           'sim.cond_metrics': [23, 8],
                           'sim.leadlag_metrics': [26, 26],
                           'sim.motifs_metrics': [15, 7]},
          'register_statuses_that_force': 14,
          'macros_of_stage_s0': ['nAlpha', 'nBradleyHi', 'nBradleyLo', 'nMarginAssoc'],
          'declarations_sha256': '0ec64986e252b203'}
# <<< recorded counts

# The words and limits above as shared.wording_rule states them: a name in braces stands for the constant of this
# file (``abstract_words``: the limit of a sentence times the number of abstract slots).
RULE_PHRASES = [
    "says so with the words '{G2_WORDS}'",
    "the status macro of a register entry is '{DONE[0]}' when",
    "and '{DEFERRAL[0]}' when it reads",
    "is '{DONE[1]}' when every cell it reads reached its R before gate G2 and '{DEFERRAL[1]}' otherwise",
    "each sentence a full sentence of at most {ABSTRACT_MAX_WORDS} words at the longest value of every macro it "
    "prints",
    "seven slots in all (at most {abstract_words} words)",
    "three parts that begin 'Pitfall: ', 'Consequence: ' and 'Remedy: ' in this order",
    "each part ending with a full stop",
]
# the identifier patterns that shared.wording_rule adds to IDENT_ALLOW of the paper checker
RULE_IDENTIFIERS = ("M1[0-3]", "M7c", "AT[12]", "A[1-4]")

# Constants that committed code reads from PRESPECIFIED, as the binding keys state them: (key, phrase).  A name
# in braces stands for the printed value of that committed macro of stage S0, or for one of the derived values
# of stated_values().
STATED = [
    ("sim.cond_metrics", "nBradleyLo and nBradleyHi = {nBradleyLo} and {nBradleyHi}, the band of "
                         "shared.bradley_rule (the committed S0 macros)"),
    ("sim.assoc_metrics", "nAlpha = PRESPECIFIED shared.alpha ({nAlpha}) and nMarginAssoc = PRESPECIFIED "
                          "shared.margins.assoc_Delta_rho ({nMarginAssoc}), the committed S0 macros"),
    ("sim.assoc_metrics", "nAssocBiasMargin = nMarginAssoc / 4 ({quarter_margin})"),
    ("sim.leadlag_metrics", "nLlAlpha = PRESPECIFIED shared.alpha ({nAlpha}); nLlHolmLevel = shared.alpha / 2 "
                            "({half_alpha},"),
    ("motifs.outputs", "nAlpha: PRESPECIFIED shared.alpha ({nAlpha})"),
    ("motifs.outputs", "nMotifsMarginRatio: PRESPECIFIED shared.margins.motifs_delta_log_ratio, the ratio inside "
                       "the logarithm ({nMarginMotifRatio})"),
    ("motifs.outputs", "the bounds of PRESPECIFIED shared.bradley_rule ({nBradleyHi} and {nBradleyLo})"),
    ("motifs.outputs", "nMotifsUpperTailBound: constant of motifs.placebo ({upper_tail}, 1.5 times shared.alpha "
                       "/ 2)"),
]
# Constants that the bindings state as read from a PRESPECIFIED text by a regex (the part of numbers.tex that will
# read them is not written yet): (binding key, phrase that states the macros and their values, key of the source
# text, regex of the source passage, whose groups are the values in the order of the phrase).
REGEX_READ = [
    ("sim.assoc_metrics", "nAssocOrthRho ({0}) and nAssocOrthRel ({1}), the rho and rel_x of the cell of the row "
                          "quantity == 'orth_rate'",
     "sim.assoc_metrics", r"quantity 'orth_rate': [^;]* in the cell 'arm=A,rho=([0-9.]+),rel_x=([0-9.]+),"),
    ("sim.assoc_metrics", "nAssocBiasMinN = {0}, the bound on the design-expected assessable count",
     "sim.assoc_metrics", r"design-expected assessable count at r \(assoc\.kappa_se_rule\), rounded to six "
                          r"decimals, is >= ([0-9]+),"),
    ("sim.assoc_metrics", "nAssocKappaPctl = {0}, the percentile of assoc.kappa_se_rule",
     "assoc.kappa_se_rule", r"kappa_unit = the ([0-9.]+)% percentile of ratio"),
    ("sim.assoc_metrics", "nAssocMRelMin = {0}, the bound on the tetrachoric rel^_M of assoc.m_latent_rule",
     "assoc.m_latent_rule", r"tetrachoric rel\^_M >= max\(floor, ([0-9.]+)\)"),
    ("assoc.gate", "nAssocGatePower = {0} (the power bound of (c))",
     "assoc.gate", r"\(c\) at least one pilot-assessable pair has projected power >= ([0-9.]+)\. "),
    ("assoc.gate", "nAssocMinEdges = {0} (the |E4| bound of (a))", "assoc.gate", r"\(a\) \|E4\| >= ([0-9]+);"),
    ("assoc.gate", "nAssocMinEdgesApp = {0} (the |E4| bound of 'no_application')",
     "assoc.gate", r"outcome is 'no_application' if \|E4\| < ([0-9]+);"),
]
S0_VALUES = {"nAlpha": 0.05, "nMarginAssoc": 0.2, "nBradleyLo": 0.025, "nBradleyHi": 0.075,
             "nMarginMotifRatio": 1.1}
# declared one-value domains of constants that follow from them: macro -> name of stated_values()
DERIVED_DOMAINS = {"nAssocBiasMargin": "quarter_margin", "nMotifsUpperTailBound": "upper_tail"}

# Values of the committed design tables of the S1 reference run that the bindings define as macros, and the
# phrases of key texts that quote them: (key, phrase); a name in braces stands for the value of DESIGN.  The last
# three phrases are the definitions of the bindings that design_values() follows (rows, columns, order).
DESIGN = {"nCondSoneDepthHigh": 10543, "nCondSoneDepthLow": 3074,
          "wCondStatesSixteen": "CD8-positive, alpha-beta T cell and macrophage",
          "nLlDonorsMonomacro": 12, "nLlDonorsRuleMonomacro": 6, "nLlDonorsAtTwo": 4, "nLlDonorsRuleAtTwo": 2,
          "nLlProjRhoBplasma": 0.369, "nLlProjRhoMonomacro": 0.382}
QUOTED = [
    ("sim.cond_metrics", "S1 values {nCondSoneDepthHigh:,} and {nCondSoneDepthLow:,}"),
    ("sim.cond_s1", "S1 values {nCondSoneDepthHigh:,}, classical monocyte, and {nCondSoneDepthLow:,}, mast cell"),
    ("sim.cond_metrics", "S1 value '{wCondStatesSixteen}'"),
    ("shared.s1_reference_run", "mono_macro, {nLlDonorsRuleMonomacro} of {nLlDonorsMonomacro}, and AT2_AT1, "
                                "{nLlDonorsRuleAtTwo} of {nLlDonorsAtTwo}, are under M7c"),
    ("sim.cond_metrics", "nCondSoneDepthHigh and nCondSoneDepthLow = the largest and the smallest "
                         "lib_decontx_nondom_median over the rows of design_libraries.csv with dataset immune, "
                         "stratum 3p and regime_eligible True"),
    ("sim.cond_metrics", "wCondStatesSixteen = the state names of the rows of design_states.csv with dataset "
                         "immune, eligible True, fate kept and n_donors_with_eligible_block >= 16, in table order, "
                         "joined by 'and'"),
    ("leadlag.placebo_details", "nLlDonorsMonomacro and nLlDonorsRuleMonomacro = the columns n_donors and "
                                "n_donors_rule of the row of lineage mono_macro, and nLlDonorsAtTwo and "
                                "nLlDonorsRuleAtTwo = those of the row of lineage AT2_AT1; nLlProjRho<L> = the "
                                "column proj_placebo_abs_spearman_median of the row of lineage <L>"),
]


# ----------------------------------------------------------------------------- the keys
@pytest.fixture(scope="module")
def texts() -> dict:
    return L.prespecified_texts()


@pytest.fixture(scope="module")
def sentences(texts) -> dict:
    return L.parse_sentences(texts)


@pytest.fixture(scope="module")
def decl(texts) -> L.Declarations:
    return L.parse_declarations(texts)


@pytest.fixture(scope="module")
def report(texts) -> L.Report:
    return L.check(texts)


def macros_of(ss: list) -> set:
    """The macros that the conditions read or the sentences print."""
    return {m for s in ss for m in s.macros + s.printed}


def body_slots(ss: list) -> dict:
    """The slots outside the abstract: body slots and recommendation rows."""
    return {name: entries for name, entries in L.slots_of(ss).items() if "abstract" not in name}


def binding_keys(decl: L.Declarations) -> set:
    """The keys whose text declares a domain or a joint constraint."""
    return {d.key for d in decl.domains.values()} | {c.key for c in decl.constraints}


def named_macros(text: str) -> tuple[set, list]:
    """The macro names that a key text holds and the regular expressions of its name patterns."""
    tokens = set(NAME_TOKEN.findall(text))
    return ({t for t in tokens if "<" not in t},
            [re.compile(re.sub(r"<[A-Za-z]+>", "[A-Za-z]+", t)) for t in sorted(tokens) if "<" in t])


def unbound(macros: set, texts: dict, keys: set) -> list:
    """The macros that no text of ``keys`` names, by name or by a name pattern."""
    names, patterns = set(), []
    for k in sorted(keys):
        a, b = named_macros(texts[k])
        names |= a
        patterns += b
    return sorted(m for m in macros if m not in names and not any(p.fullmatch(m) for p in patterns))


def number_parts() -> list:
    """The parts of ``numbers.tex``: those that ``prose_numbers_spec.PARTS`` lists, then every component part
    ``numbers_<component>.py`` that exists and is not listed yet."""
    more = [p for p in PARTS.values() if importlib.util.find_spec(f"sagmb.paper_assets.numbers_{p}")]
    return list(dict.fromkeys([*SPEC.PARTS, *more]))


def part_specs(parts: list) -> list:
    return [n for p in parts for n in importlib.import_module(f"sagmb.paper_assets.numbers_{p}").specs()]


# ----------------------------------------------------------------------------- deferral wording
def _absent(v) -> bool:
    """'none' or NaN: the value of a macro whose quantity an outcome does not hold."""
    return v == "none" if isinstance(v, str) else isinstance(v, float) and math.isnan(v)


def _deferral_value(v) -> bool:
    return _absent(v) or (isinstance(v, str) and v in DEFERRAL)


def _ev(combo: tuple) -> tuple:
    return tuple(PN._val(v) for v in combo)


def deferral_scan(entries: list, decl: L.Declarations) -> dict:
    """The selections of one slot, over the admissible points of the first pass, of sentences without the words
    'before gate G2': ``status`` holds (id, macro, value) where a deferral status selects the sentence (its
    condition reads the status macro and holds at no other admissible value of it that is not a deferral status,
    the other macros fixed; a value is admissible when the joint constraints that apply to the slot hold with
    it); ``absent`` maps the id of a simulation sentence that a 'none' or NaN value selects in the same sense to
    whether each such selection also needs a status macro at 'evaluated' or 'complete' (the condition holds at no
    other value of that status, admissible or not)."""
    names = sorted({m for s in entries for m in s.macros})
    pts = L.slot_points(entries, decl)
    raw = [pts[n] for n in names]
    fns = [L._compile(s.condition, names) for s in entries]
    cfs = [L._compile(c.text, names) for c in L.applied_constraints(entries, decl)]
    status = [i for i in range(len(names)) if any(isinstance(v, str) and v in DEFERRAL for v in raw[i])]
    out = {"status": set(), "absent": {}}

    def needed(j: int, i: int, combo: tuple, same, admissible: bool = True) -> bool:
        """No point of macro ``i`` outside ``same`` keeps condition ``j`` true, the other macros fixed (with
        ``admissible``: no such point that the applied joint constraints admit)."""
        others = (_ev(combo[:i] + (v,) + combo[i + 1:]) for v in raw[i] if not same(v))
        return not any(fns[j](*ev) and (not admissible or all(c(*ev) for c in cfs)) for ev in others)

    for combo in itertools.product(*raw):
        ev = _ev(combo)
        if not all(f(*ev) for f in cfs):
            continue
        hits = [j for j, f in enumerate(fns) if f(*ev)]
        if len(hits) != 1 or G2_WORDS in entries[hits[0]].sentence:
            continue                                      # exactly-one is the enumeration's own test
        j, s = hits[0], entries[hits[0]]
        for i in status:
            if names[i] in s.macros and combo[i] in DEFERRAL and needed(j, i, combo, lambda v: v in DEFERRAL):
                out["status"].add((s.id, names[i], combo[i]))
        if s.kind != "simulation":
            continue
        for i, n in enumerate(names):
            if n in s.macros and _absent(combo[i]) and needed(j, i, combo, _absent):
                ran = any(names[k] in s.macros and combo[k] in DONE
                          and needed(j, k, combo, lambda v, at=combo[k]: v == at, False) for k in status)
                out["absent"][s.id] = out["absent"].get(s.id, True) and ran
                break
    return out


def deferral_forcing(decl: L.Declarations) -> dict:
    """``{status macro of a register entry: {macro: values left}}``: the macros whose points the joint constraints
    that name both restrict when the status is 'unevaluable' (their other macros free over their points)."""
    doms, out = decl.domains, {}
    for st in sorted(doms):
        if doms[st].kind != "set" or not REGISTER <= {v for v in doms[st].values if isinstance(v, str)}:
            continue
        mine = [c for c in decl.constraints if st in c.macros]
        forced = {}
        for m in sorted({x for c in mine for x in c.macros} - {st}):
            cs = [c for c in mine if m in c.macros]
            others = sorted({x for c in cs for x in c.macros} - {st, m})
            nums, strs, peers = L._literals([c.text for c in cs])
            pts = {n: L.domain_points(n, doms[n], nums, strs, peers, doms) for n in [m] + others}
            fns = [L._compile(c.text, [st, m] + others) for c in cs]
            left = [v for v in pts[m]
                    if any(all(f("unevaluable", PN._val(v), *_ev(o)) for f in fns)
                           for o in itertools.product(*(pts[n] for n in others)))]
            if len(left) < len(pts[m]):
                forced[m] = left
        if forced:
            out[st] = forced
    return out


def deferral_reach(entries: list, decl: L.Declarations, forcing: dict) -> tuple[list, int, set]:
    """For every register status that forces a macro that the slot reads: the admissible assignments of the slot's
    macros with that status at 'unevaluable' (a joint constraint applies when it names only them and the status).
    Returns the statuses, the number of assignments, and (id, kind, status, macro, value) for every sentence
    without the words 'before gate G2' that holds there and reads the status, or a forced macro at a deferral
    value."""
    slot = sorted({m for s in entries for m in s.macros})
    pts = L.slot_points(entries, decl)
    statuses, tried, found = [], 0, set()
    for st, forced in sorted(forcing.items()):
        reads = set(forced) & set(slot)
        if not reads:
            continue
        statuses.append(st)
        names = sorted(set(slot) | {st})
        at = {n: i for i, n in enumerate(names)}
        fns = [L._compile(s.condition, names) for s in entries]
        cfs = [L._compile(c.text, names) for c in decl.constraints if set(c.macros) <= set(names)]
        for combo in itertools.product(*(["unevaluable"] if n == st else pts[n] for n in names)):
            ev = _ev(combo)
            if not all(f(*ev) for f in cfs):
                continue
            tried += 1
            for s, f in zip(entries, fns):
                if G2_WORDS in s.sentence or not f(*ev):
                    continue
                hit = [(st, "unevaluable")] if st in s.macros else []
                hit += [(m, combo[at[m]]) for m in sorted(reads & set(s.macros)) if _deferral_value(combo[at[m]])]
                found |= {(s.id, s.kind, st, m, repr(v)) for m, v in hit}
    return statuses, tried, found


# ----------------------------------------------------------------------------- recorded counts
def f1_counts(rep: L.Report | None = None) -> dict:
    """The counts of the F1 keys that :data:`COUNTS` records, recomputed from ``common.PRESPECIFIED`` (``rep``: the
    enumeration of its keys, when the caller holds it)."""
    texts = L.prespecified_texts()
    sentences, rep = L.parse_sentences(texts), rep if rep is not None else L.check(texts)
    decl, doms = rep.declarations, rep.declarations.domains
    out = {"keys": {sec: len(d) for sec, d in common.PRESPECIFIED.items() if isinstance(d, dict)}}
    for what in ("sentences", "slots", "simulation", "application", "outcome_independent", "abstract_slots",
                 "recommend_slots", "recommend_sentences", "before_gate_g2", "macros", "number_macros",
                 "wording_macros", "condition_macros", "printed_macros", "assignments",
                 "assignments_with_constraint_points", "rule_outcomes_without_the_words", "reach_statuses",
                 "reach_assignments"):
        out[what] = {}
    forcing = deferral_forcing(decl)
    for key, ss in sentences.items():
        c, slots, used = COMPONENT[key], L.slots_of(ss), macros_of(ss)
        out["sentences"][c], out["slots"][c] = len(ss), len(slots)
        for kind in L.KINDS:
            out[kind][c] = sum(s.kind == kind for s in ss)
        out["outcome_independent"][c] = sum(s.outcome_independent for s in ss)
        out["abstract_slots"][c] = sum("abstract" in n for n in slots)
        out["recommend_slots"][c] = sum("recommend" in n for n in slots)
        out["recommend_sentences"][c] = sum(len(e) for n, e in slots.items() if "recommend" in n)
        out["before_gate_g2"][c] = sum(G2_WORDS in s.sentence for s in ss)
        out["macros"][c] = len(used)
        out["number_macros"][c] = sum(m.startswith("n") for m in used)
        out["wording_macros"][c] = sum(m.startswith("w") for m in used)
        out["condition_macros"][c] = len({m for s in ss for m in s.macros})
        out["printed_macros"][c] = len({m for s in ss for m in s.printed})
        scans = [deferral_scan(e, decl) for e in body_slots(ss).values()]
        out["rule_outcomes_without_the_words"][c] = sum(len(x["absent"]) for x in scans)
        reach = [deferral_reach(e, decl, forcing) for e in body_slots(ss).values()]
        out["reach_statuses"][c] = sorted({st for r in reach for st in r[0]})
        out["reach_assignments"][c] = sum(r[1] for r in reach)
    for s in rep.summaries:
        out["assignments"][s.component] = s.assignments
        out["assignments_with_constraint_points"][s.component] = s.second_assignments
    largest = max(rep.results, key=lambda r: r.assignments)
    out["largest_slot"] = [largest.slot, largest.assignments]
    every = [macros_of(ss) for ss in sentences.values()]
    out["macros_in_all"] = len(set().union(*every))
    out["macros_of_several_components"] = sorted(m for m, n in Counter(m for u in every for m in u).items() if n > 1)
    read = {m for ss in sentences.values() for s in ss for m in s.macros}
    sets = {n: d for n, d in doms.items() if d.kind == "set"}
    strings = {n: d for n, d in sets.items() if all(isinstance(v, str) for v in d.values)}
    booleans = sorted(n for n, d in sets.items() if any(isinstance(v, bool) for v in d.values))
    out["domains"] = {
        "declared": len(doms), "read_by_a_condition": len(read & set(doms)),
        "intervals": sum(d.kind == "interval" for d in doms.values()),
        "intervals_with_nan": sum(d.kind == "interval" and d.nan for d in doms.values()),
        "intervals_of_integers": sum(d.kind == "interval" and d.integer for d in doms.values()),
        "sets_of_strings": len(strings), "sets_of_strings_with_none": sum("none" in d.values for d in strings.values()),
        "sets_of_booleans": len(booleans), "sets_of_numbers": len(sets) - len(strings) - len(booleans)}
    out["declared_and_not_read"] = sorted(set(doms) - read)
    out["boolean_macros"] = booleans
    out["number_macros_never_nan"] = sorted(n for n, d in doms.items() if n.startswith("n") and not d.nan)
    out["template_members"] = sorted({v for d in strings.values() for v in d.values if L.PLACEHOLDER.search(v)})
    slot_names = [{m for s in e for m in s.macros} for ss in sentences.values() for e in L.slots_of(ss).values()]
    out["constraints"] = {"declared": len(decl.constraints),
                          "that_apply_to_no_slot": sum(not any(set(c.macros) <= n for n in slot_names)
                                                       for c in decl.constraints)}
    out["binding_keys"] = {k: [sum(d.key == k for d in doms.values()), sum(c.key == k for c in decl.constraints)]
                           for k in sorted(binding_keys(decl))}
    out["register_statuses_that_force"] = len(forcing)
    defined = {n.name for n in part_specs(["s0"])}
    out["macros_of_stage_s0"] = sorted(set().union(*every) & defined)
    declared = [f"{n} in {doms[n]} ({doms[n].key})" for n in sorted(doms)]      # what the declarations say
    declared += [f"{c.key}: {c.text}" for c in decl.constraints]
    out["declarations_sha256"] = hashlib.sha256("\n".join(declared).encode()).hexdigest()[:16]
    return out


def counts_source(counts: dict) -> str:
    """The source of the literal :data:`COUNTS` for ``counts``."""
    return "COUNTS = " + pprint.pformat(counts, indent=1, width=110, sort_dicts=False).replace("\n", "\n" + " " * 9)


def test_recorded_counts(texts, report):
    got = f1_counts(report)
    assert list(got) == list(COUNTS)
    assert {k: v for k, v in got.items() if v != COUNTS[k]} == {}
    rule = texts["shared.wording_rule"]                   # the numbers of slots that the wording rule fixes
    assert sum(COUNTS["abstract_slots"].values()) == 7 and "seven slots in all" in rule
    assert sum(COUNTS["recommend_slots"].values()) == 18 and "the 18 rows" in rule


# ----------------------------------------------------------------------------- format
def test_sentence_keys_have_the_format(texts, sentences):
    assert not common.PRESPECIFIED["pending_f1"]
    assert list(sentences) == list(L.LS_KEYS.values())
    ids, slots = Counter(), Counter()
    for key in L.LS_KEYS.values():
        arr = texts[key]
        assert isinstance(arr, list) and arr, key
        for e in arr:
            assert set(L.MEMBERS) <= set(e) <= set(L.MEMBERS) | set(L.OPTIONAL), (key, e.get("id"))
            assert all(isinstance(e[m], str) and e[m] == e[m].strip() and e[m] for m in L.MEMBERS), (key, e["id"])
            assert e["kind"] in L.KINDS and re.fullmatch(r"[A-Za-z0-9_]+", e["slot"]), (key, e["id"])
            assert "\n" not in e["sentence"] and "\t" not in e["sentence"], (key, e["id"])
            assert e["id"] not in texts, (key, e["id"])
            fixed = e["condition"] == "True"
            assert ("outcome_independent" in e) == fixed and e.get("outcome_independent", True) is True, e["id"]
        ids.update(e["id"] for e in arr)
        slots.update({e["slot"] for e in arr})
        assert [(s.id, s.kind, s.slot, s.condition, s.sentence) for s in sentences[key]] == \
            [tuple(e[m] for m in L.MEMBERS) for e in arr]
    assert [i for i, n in ids.items() if n > 1] == []                 # also over the four keys
    assert [s for s, n in slots.items() if n > 1] == []
    for ss in sentences.values():                                     # a slot holds sentences of one kind
        assert [n for n, e in L.slots_of(ss).items() if len({s.kind for s in e}) > 1] == []


def test_sentences_pass_the_paper_checker(texts, sentences):
    allowed = [rx for rx, _ in C.IDENT_ALLOW]             # the extension that the wording rule names is in place
    assert [p for p in RULE_IDENTIFIERS if p not in allowed or p not in texts["shared.wording_rule"]] == []
    probs = []
    for ss in sentences.values():
        for s in ss:
            files = [PROSE] + ([C.ABSTRACT_TEX] if "abstract" in s.slot else [])
            found = [str(p) for f in files for scan in (C.scan_literals, C.scan_words, C.scan_placeholders)
                     for p in scan(f, s.sentence)]
            found += S.latex_text_problems(s.sentence)
            found += [f"\\{name} without {{}}" for name, braces in MACRO_USE.findall(s.sentence) if not braces]
            found += [f"macro name {m}" for m in s.printed + s.macros
                      if not PN.NAME_RE.fullmatch(m) or m in C.LATEX_CLASH or m.startswith(("nLeft", "nRight"))]
            probs += [(s.id, p) for p in found]
    assert probs == []


def test_conditions_and_constraints_are_in_the_grammar(sentences, decl):
    assert [(s.id, g) for ss in sentences.values() for s in ss for g in [L.grammar_problem(s.condition)] if g] == []
    assert [(c.text, g) for c in decl.constraints for g in [L.grammar_problem(c.text)] if g] == []
    assert [s.id for ss in sentences.values() for s in ss if s.condition != "True" and not s.macros] == []


# ----------------------------------------------------------------------------- domains and exactly-one
def test_every_condition_macro_has_one_declared_domain(texts, sentences, decl):
    read = {m for ss in sentences.values() for s in ss for m in s.macros}
    assert sorted(read - set(decl.domains)) == []
    assert not binding_keys(decl) & set(L.LS_KEYS.values())
    lines = [ln for k in binding_keys(decl) for ln in texts[k].split("\n")]
    declared = [m for ln in lines if ln.startswith(L.DOM_LINE) for m in PN.REF.findall(ln)]
    assert sorted(m for m, n in Counter(declared).items() if n > 1) == [] and set(declared) == set(decl.domains)
    for name, d in decl.domains.items():                              # 'none' and NaN are declared, never implied
        if name.startswith("w"):
            assert d.kind == "set" and all(isinstance(v, str) for v in d.values), name
        else:
            assert d.kind == "interval" or not any(isinstance(v, str) for v in d.values), name
    for c in decl.constraints:
        assert set(c.macros) <= set(decl.domains) and c.macros, c.text


def test_every_slot_is_exactly_one(sentences, decl, report):
    assert [L._describe(r) for r in report.results if not r.pass_ok] == []                # the first pass
    assert [L._describe(r.second) for r in report.results if not r.second.pass_ok] == []  # with constraint points
    assert report.ok and all(r.ok and r.exactly_one for r in report.results)
    assert [(r.slot, p.printing) for r in report.results for p in (r, r.second) if p.printing] == []
    assert [(r.slot, p.too_large or p.not_enumerated) for r in report.results for p in (r, r.second)
            if p.too_large or p.not_enumerated] == []
    assert [r.slot for r in report.results] == [n for ss in sentences.values() for n in L.slots_of(ss)]
    for ss in sentences.values():                         # the guard accepts every value that the enumeration uses
        for entries in L.slots_of(ss).values():
            for constraint_points in (False, True):
                for name, pts in L.slot_points(entries, decl, constraint_points).items():
                    assert all(decl.domains[name].contains(p) for p in pts), (entries[0].slot, name)


def test_a_deleted_or_duplicated_sentence_is_caught(sentences, decl, report):
    """Mutation check on the written keys: in one slot per component, deleting a selected sentence leaves an
    assignment with no true condition, and duplicating it gives one with two, in both passes."""
    for key, ss in sentences.items():
        r = next(x for x in report.results if x.key == key and x.sentences > 1 and x.selected[x.ids[0]])
        entries = L.slots_of(ss)[r.slot]
        dropped = L.enumerate_slot(entries[1:], decl)
        for p in (dropped, dropped.second):
            assert p.none_true > 0 and not p.several_true, (key, r.slot)
        copy = L.Sentence(key, entries[0].id + ".copy", entries[0].kind, r.slot, entries[0].condition, "")
        doubled = L.enumerate_slot(entries + [copy], decl)
        for p in (doubled, doubled.second):
            assert p.several_true > 0 and not p.none_true, (key, r.slot)


# ----------------------------------------------------------------------------- wording of the slots
def test_deferral_statuses_say_before_gate_g2(sentences, decl):
    forcing = deferral_forcing(decl)
    assert forcing, "no register status forces a macro: the reach check would be empty"
    for key, ss in sentences.items():
        for name, entries in body_slots(ss).items():
            scan = deferral_scan(entries, decl)
            assert sorted(scan["status"]) == [], (key, name)
            assert sorted(i for i, ran in scan["absent"].items() if not ran) == [], (key, name)
            reach = deferral_reach(entries, decl, forcing)[2]
            # the reach check: every sentence of a recommendation row, the simulation sentences of the other slots
            assert sorted(x for x in reach if "recommend" in name or x[1] != "application") == [], (key, name)


def test_a_missing_deferral_sentence_is_caught(sentences, decl):
    """The scan has teeth: without the words, a sentence that a deferral status selects is reported."""
    hits = 0
    for ss in sentences.values():
        for entries in body_slots(ss).values():
            bare = [L.Sentence(s.key, s.id, s.kind, s.slot, s.condition, s.sentence.replace(G2_WORDS, ""))
                    for s in entries]
            hits += len(deferral_scan(bare, decl)["status"])
    assert hits > 0


def words_at_longest(sentence: str, decl: L.Declarations) -> int:
    """Words of a sentence when every macro it prints takes its longest declared string (one word otherwise)."""
    def longest(m) -> str:
        d = decl.domains.get(m.group(1))
        vals = [v for v in d.values if isinstance(v, str) and v != "none"] if d is not None and d.kind == "set" else []
        return max(vals, key=lambda v: len(C.latex_words(v))) if vals else "X"
    return len(C.latex_words(re.sub(r"\\([nw][A-Z][A-Za-z]*)\{\}", longest, sentence)))


def test_abstract_slots(sentences, decl):
    for key, ss in sentences.items():
        for name, entries in L.slots_of(ss).items():
            if "abstract" not in name:
                continue
            for s in entries:
                assert re.match(r"[A-Z\\$]", s.sentence) and s.sentence.endswith("."), s.id
                # the longest value of every printed macro is known: a number, or a declared set of strings
                assert all(m.startswith("n") or (m in decl.domains and decl.domains[m].kind == "set")
                           for m in s.printed), s.id
                assert words_at_longest(s.sentence, decl) <= ABSTRACT_MAX_WORDS, s.id


def test_recommendation_rows(texts, sentences):
    rows = {name: e for ss in sentences.values() for name, e in L.slots_of(ss).items() if "recommend" in name}
    assert set(rows) == set(RECOMMEND_NAME.findall(texts["shared.wording_rule"]))
    assert [s.id for e in rows.values() for s in e if not RECOMMEND_ROW.fullmatch(s.sentence)] == []
    assert not RECOMMEND_ROW.fullmatch("Pitfall: a. Remedy: b. Consequence: c.")
    assert not RECOMMEND_ROW.fullmatch("Pitfall: a. Consequence: b. Remedy: c") \
        and RECOMMEND_ROW.fullmatch("Pitfall: a. Consequence: b. Remedy: c.")
    for name, e in rows.items():                          # a row reads labels, or holds in every outcome
        assert all(s.macros or s.outcome_independent for s in e), name


def test_wording_rule_states_the_fixed_words(texts):
    rule = texts["shared.wording_rule"]
    assert REGISTER == {DONE[0], DEFERRAL[0]}
    words = dict(G2_WORDS=G2_WORDS, DONE=DONE, DEFERRAL=DEFERRAL, ABSTRACT_MAX_WORDS=ABSTRACT_MAX_WORDS,
                 abstract_words=ABSTRACT_MAX_WORDS * sum(COUNTS["abstract_slots"].values()))
    assert [p for p in RULE_PHRASES if p.format(**words) not in rule] == []
    per_component = rule[rule.index("seven slots in all"):]           # 'C1 two (...), C2 two (...), C3 one (...'
    number = {1: "one", 2: "two", 3: "three"}
    assert [c for c, n in COUNTS["abstract_slots"].items() if f"{c} {number[n]} (" not in per_component] == []


# ----------------------------------------------------------------------------- macros
def test_every_macro_is_named_in_a_binding_key(texts, sentences, decl):
    keys = binding_keys(decl)
    for key, ss in sentences.items():
        assert unbound(macros_of(ss), texts, keys) == [], key
    assert unbound({"nNoSuchMacro", "nAssocRhoXYLo"}, texts, keys) == ["nNoSuchMacro"]
    assert unbound({"nAlpha"}, texts, set()) == ["nAlpha"]


def test_no_macro_has_two_specifications(sentences):
    parts = number_parts()
    assert parts[0] == "s0" and set(SPEC.PARTS) <= set(parts)
    specs = part_specs(parts)
    defined = Counter(n.name for n in specs)
    used = {COMPONENT[key]: macros_of(ss) for key, ss in sentences.items()}
    assert sorted(m for u in used.values() for m in u if defined[m] > 1) == []
    for comp, part in PARTS.items():                      # a written component part specifies each of its macros
        if part in parts:
            assert sorted(used[comp] - set(defined)) == [], f"numbers_{part}.py"
    if not set(PARTS.values()) & set(parts):              # until then the other names are a contract
        assert sorted(set().union(*used.values()) & set(defined)) == COUNTS["macros_of_stage_s0"]
    done = [n for n in PN.evaluate([n for n in part_specs(["s0"]) if n.name in COUNTS["macros_of_stage_s0"]])]
    assert [(n.name, n.error) for n in done if n.error] == [] and len(done) == len(COUNTS["macros_of_stage_s0"])


def stated_values() -> dict:
    """The printed values of the committed S0 macros of :data:`S0_VALUES` and the values derived from them."""
    done = {n.name: n for n in PN.evaluate([n for n in part_specs(["s0"]) if n.name in S0_VALUES])}
    assert not [n.name for n in done.values() if n.error]
    assert {k: n.raw for k, n in done.items()} == S0_VALUES
    alpha, margin = done["nAlpha"].raw, done["nMarginAssoc"].raw
    return {**{k: n.tex for k, n in done.items()}, "half_alpha": f"{alpha / 2:g}",
            "quarter_margin": f"{margin / 4:g}", "upper_tail": f"{1.5 * alpha / 2:g}"}


def test_constants_read_from_prespecified_equal_the_stated_values(texts, decl):
    values = stated_values()
    assert PN.bradley_bounds() == (float(values["nBradleyLo"]), float(values["nBradleyHi"]))
    assert [(key, phrase) for key, phrase in STATED if phrase.format(**values) not in texts[key]] == []
    for macro, name in DERIVED_DOMAINS.items():           # the one value of the declared domain
        d = decl.domains[macro]
        assert d.contains(float(values[name])) and not d.nan, macro
        assert (d.lo == d.hi) if d.kind == "interval" else len(d.values) == 1, macro


def test_constants_read_by_a_regex_equal_the_stated_values(texts, sentences):
    used = set().union(*(macros_of(ss) for ss in sentences.values()))
    for key, phrase, source, pattern in REGEX_READ:
        found = re.findall(pattern, texts[source])
        assert len(found) == 1, (source, pattern)         # the source passage is there once
        values = found[0] if isinstance(found[0], tuple) else (found[0],)
        assert phrase.format(*values) in texts[key], (key, phrase, values)
        assert set(NAME_TOKEN.findall(phrase)) <= used, phrase
    stated = sum(v.count("by a regex") for v in texts.values() if isinstance(v, str))
    assert stated == 4 and len({m for _, phrase, _, _ in REGEX_READ for m in NAME_TOKEN.findall(phrase)}) == 8


def design_values() -> dict:
    """The macros that the bindings define on the committed design tables, read as the bindings state."""
    lib = pd.read_csv(common.TABLES / "design_libraries.csv")
    depth = lib[(lib["dataset"] == "immune") & (lib["stratum"] == "3p") & lib["regime_eligible"]][
        "lib_decontx_nondom_median"]
    st = pd.read_csv(common.TABLES / "design_states.csv")
    sixteen = st[(st["dataset"] == "immune") & st["eligible"] & (st["fate"] == "kept")
                 & (st["n_donors_with_eligible_block"] >= 16)]["state"]
    lin = pd.read_csv(common.TABLES / "design_lineages.csv").set_index("lineage")
    out = {"nCondSoneDepthHigh": depth.max(), "nCondSoneDepthLow": depth.min(),
           "wCondStatesSixteen": " and ".join(sixteen)}
    for tag, lineage in (("Monomacro", "mono_macro"), ("AtTwo", "AT2_AT1")):
        out[f"nLlDonors{tag}"] = lin.loc[lineage, "n_donors"]
        out[f"nLlDonorsRule{tag}"] = lin.loc[lineage, "n_donors_rule"]
    for tag, lineage in (("Bplasma", "B_plasma"), ("Monomacro", "mono_macro")):
        out[f"nLlProjRho{tag}"] = round(float(lin.loc[lineage, "proj_placebo_abs_spearman_median"]), 3)
    return out


def test_committed_design_macros_equal_the_quoted_values(texts, sentences):
    got = design_values()
    assert list(got) == list(DESIGN)
    for name, want in DESIGN.items():                     # counts and depths are whole numbers
        assert got[name] == want and (not isinstance(want, int) or float(got[name]).is_integer()), name
    assert [(key, phrase) for key, phrase in QUOTED if phrase.format(**DESIGN) not in texts[key]] == []
    used = set().union(*(macros_of(ss) for ss in sentences.values()))
    assert sorted(set(DESIGN) - used) == []               # every one of them is a macro of a sentence


if __name__ == "__main__":
    print(counts_source(f1_counts()))
