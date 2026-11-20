"""Tests of the decision-log rows of the F1 write (module ``f1``, ``sagmb.decisions_f1``) and of the state of
``common.PRESPECIFIED`` after that write.

The module holds one ``pre.<section>.<key>`` row per key added at the F1 write and the dated decisions recorded
with it.  ``test_decisions`` compares its rows with the committed log and scans them with ``PRIVATE_PATTERNS``;
everything else that is specific to the module is here.

Wording rule (``test_f1_rows_match_no_drafting_pattern``).  The F1 keys were drafted with working ids and working
documents that are not public, so the rows are scanned for more patterns than ``PRIVATE_PATTERNS``: the lists
``F1_DRAFT_PATTERNS``, ``F1_PROCESS_PATTERNS`` and ``F1_ID_PATTERNS`` below.  They are literals of their own:
``PRIVATE_PATTERNS`` stays as it is, because rows of the earlier modules hold some of these words (a hypothesis
label, the annex of the plan).
Where each pattern applies:

* the id and the note of every row, and the item of every row that is not a ``pre`` row, must match none of them;
* the item of a ``pre`` row is a key text.  A key text may name the hypotheses H0 and H1, may cite the annex of the
  plan or a critique of a method, and may use ordinary words that two of the process patterns also match
  ('critical', a numbered round of a procedure).  So ``KEY_TEXT_MAY_MATCH`` is not applied to these items, and of
  the labels ``H<n>`` only H0 and H1 pass.  Two of the id patterns also match ordinary words of the key texts (a
  range of components, 'C1-C3'; an index, 'K-1'): of their matches only the words of ``KEY_TEXT_ID_WORDS`` pass.
  Every other pattern applies to the key texts too.  All of this is tried on the canonical JSON of the item and on
  the strings of the value (canonical JSON writes a line break as a backslash and 'n', which hides a word at the
  start of a line from a pattern that begins with a word boundary).

Citation rule (``test_f1_rows_cite_only_rows_of_the_log``).  A cited row is a token ``pre.<section>.<key>``, or a
token with underscores whose first part begins the id of a row of the log (``g1_...``, ``look_...``, ``f1_...``).
Names of pipeline stages (``sim_cond``, ``g1_summary``), names of PRESPECIFIED keys, file names and parts of a path
are not citations.  Every cited row must be in the log; the common beginning of several ids (``f1w_fig`` for the
rows ``f1w_fig_<nnn>``) cites those rows.  A token ``app_...`` may name a row that is written after F1 (an
application budget): until that row is in the log, it must be a name that a key text holds.
"""
from __future__ import annotations

import ast
import datetime as dt
import importlib
import json
import re
import string
from pathlib import Path

import pandas as pd
import pytest

from sagmb import common, decisions, decisions_f1, decisions_g1, stages

ROWS = decisions_f1.rows()
BY_ID = {r["id"]: r for r in ROWS}
PRE_ROWS = [r for r in ROWS if r["id"].startswith("pre.")]
OTHER_ROWS = [r for r in ROWS if not r["id"].startswith("pre.")]
F1_SECTIONS = common.FREEZE_SECTIONS["F1"]

# rows that the F1 keys or the plan of the write name: the two simulation budgets, the pinned comparator, one row
# per decision of the F1 decision memo, the accepted drafting choices and the comparison rule of the arithmetic test
NAMED_ROWS = ["sim_budget", "sim_motifs_budget", "memento_install", "sim_cap_01", "sim_cap_02",
              "f1_d2_app_budgets", "f1_d3_deviations", "f1_d4_low_resolution", "f1_d5_readings", "f1_d6_memento",
              "f1_d7_broad_class", "f1_drafting_choices", "f1w_check_rule"]
DEVIATION_LINES = string.ascii_lowercase[:25]          # lines (a) to (y) of the deviation register
N_READINGS = 181                    # readings of key texts confirmed by the author (2026-11-15; six on 2026-11-20)
N_DECISION_5_READINGS = 7                              # readings of approved keys (decision 5 of the memo)

# ids that the F1 write must not create: these rows are written later, from compute records or at F2
WRITTEN_LATER = [r"app_cut_", r"app_motifs_budget$", r"app_leadlag_budget$", r"app_assoc_budget$", r"switch\.",
                 r"pre\.app\."]

# Wording that must not reach an F1 row (see the module docstring for where each list applies).
# Working ids and marks of the drafts, and two words that mostly came with them:
F1_DRAFT_PATTERNS = [r"OD-", r"\bH\d+\b", r"\bX\d+\b", r"\[REV", r"PLAN_DRAFT", r"\{RERUN", r"critique", r"annex"]
# Working folders and the vocabulary of the drafting process:
F1_PROCESS_PATTERNS = [r"checks/", r"planning/", r"critic", r"\b[Rr]ound[ -](?:[A-Z]|\d+)\b", r"memo section",
                       r"review log"]
# Working ids of the drafts and names of working files:
F1_ID_PATTERNS = [r"\b(?:FW|D-C\d|C[1-4])-[A-Za-z0-9]", r"\bK-\d+\b", r"\bR-[A-Z0-9]+-\d+", r"\bRB\d+-",
                  r"\bF1-\d+\b", r"\bR3-\d+\b", r"\.json\b", r"\.md\b"]
# Patterns that a key text may match (the item of a pre row); H<n> is handled apart: H0 and H1 pass
KEY_TEXT_MAY_MATCH = [r"critique", r"annex", r"critic", r"\b[Rr]ound[ -](?:[A-Z]|\d+)\b"]
# Two id patterns also match ordinary words of the key texts: a range of components, an adjective and an index.
# A match is read to the end of its word, and only these words pass (a working id has other characters there)
KEY_TEXT_ID_WORDS = {r"\b(?:FW|D-C\d|C[1-4])-[A-Za-z0-9]": {"C1-C3", "C2-specific"}, r"\bK-\d+\b": {"K-1"}}
# The rows of the module that are implementation choices; every other row that is not a pre row is a decision
MODULE_DESIGN_ROWS = {"f1w_private_name_rule", "f1w_boundary_figures", "f1w_read_001_design"}
HYPOTHESIS_LABELS = r"\bH\d+\b"

# a row id as it appears in running text: not inside a path, a file name or a longer dotted label
ID_TOKEN = re.compile(r"(?<![\w./<~-])(pre\.[a-z]+\.[a-z0-9_]+|[a-z][a-z0-9]*(?:_[A-Za-z0-9]+)+)(?:~[a-z0-9]+)?"
                      r"(?![\w<]|\.[a-z])")


def _cited_text(r: dict) -> str:
    """The text of a row that this module wrote as prose: the note, and for a row that is not a pre row the item.
    The item of a pre row is the key text itself, which the tests of the key texts cover."""
    return r["note"] if r["id"].startswith("pre.") else f"{r['item']} {r['note']}"


def _strings(v):
    """The strings of a JSON value, member names included."""
    if isinstance(v, str):
        yield v
    elif isinstance(v, list):
        for x in v:
            yield from _strings(x)
    elif isinstance(v, dict):
        for k, x in v.items():
            yield k
            yield from _strings(x)


def _numbers(prefix: str, width: int) -> list[int]:
    """The numbers n of the ids ``<prefix><n>``; n must be written with ``width`` digits."""
    found = [i[len(prefix):] for i in BY_ID if re.fullmatch(rf"{re.escape(prefix)}\d+", i)]
    assert all(len(n) == width for n in found), prefix
    return sorted(int(n) for n in found)


def _other_module_rows() -> dict[str, dict]:
    return {r["id"]: r for m in decisions.ROW_MODULES if m != "f1"
            for r in importlib.import_module(f"sagmb.decisions_{m}").rows()}


def _private_patterns() -> list[str]:
    """``PRIVATE_PATTERNS`` as the source of test_decisions writes it (a checker of the key texts reads the list
    from the source in the same way, so it has to stay a literal list of strings)."""
    tree = ast.parse((Path(__file__).parent / "test_decisions.py").read_text())
    found = [n.value for n in tree.body if isinstance(n, ast.Assign)
             and any(getattr(t, "id", None) == "PRIVATE_PATTERNS" for t in n.targets)]
    assert len(found) == 1
    return ast.literal_eval(found[0])


def test_private_patterns_stay_a_literal_list():
    patterns = _private_patterns()
    assert isinstance(patterns, list) and patterns and all(isinstance(p, str) for p in patterns)
    assert not set(patterns) & set(F1_DRAFT_PATTERNS + F1_PROCESS_PATTERNS + F1_ID_PATTERNS)


def test_f1_is_a_row_module():
    assert "f1" in decisions.ROW_MODULES and "switches" not in decisions.ROW_MODULES


def test_f1_rows_validate():
    assert all(set(r) == {"id", "date", "status", "item", "note"} for r in ROWS)
    df = pd.DataFrame([{"module": "f1", **r} for r in ROWS])[decisions.COLUMNS]
    assert decisions.validate(df) == []
    assert len(BY_ID) == len(ROWS)
    assert not set(BY_ID) & set(_other_module_rows())


def test_f1_statuses():
    """A pre row is prespecified.  Every other row is a decision of the author, but the rows of
    ``MODULE_DESIGN_ROWS``: implementation choices that depend on no result.  The write records no look, no
    sensitivity and no change after results."""
    assert {r["status"] for r in PRE_ROWS} == {"prespecified"}
    assert {r["id"] for r in OTHER_ROWS if r["status"] != "author_decision"} == MODULE_DESIGN_ROWS
    assert all(BY_ID[i]["status"] == "module_design" for i in MODULE_DESIGN_ROWS)


def test_prespecified_has_nothing_pending_after_the_f1_write():
    assert common.PRESPECIFIED["pending_f1"] == []
    assert all(common.PRESPECIFIED[s] for s in F1_SECTIONS)


def test_f1_pre_rows_are_the_f1_keys_that_no_earlier_module_holds():
    earlier = {i for i in _other_module_rows() if i.startswith("pre.")}
    want = {i for i in decisions.prespecified_key_ids(F1_SECTIONS) if i not in earlier}
    got = [r["id"] for r in PRE_ROWS]
    assert want and len(got) == len(set(got))
    assert set(got) == want
    assert set(got) == {f"pre.{s}.{k}" for s, items in decisions_f1.PRE.items() for k in items}
    assert set(decisions_f1.PRE) <= set(F1_SECTIONS)                    # no app key is written at F1
    assert all(any(i.startswith(f"pre.{s}.") for i in got) for s in F1_SECTIONS)
    assert set(decisions_f1.NOTES) == {i.removeprefix("pre.") for i in got}


def test_f1_pre_items_are_the_written_values():
    """Each item is the literal snapshot of the value in PRESPECIFIED, and each pre row has a note of its own."""
    for r in PRE_ROWS:
        sec, key = r["id"].split(".", 2)[1:]
        value = common.PRESPECIFIED[sec][key]
        assert r["item"] == f"{key} = {common.canonical_json(value)}", r["id"]
        assert json.loads(decisions_f1.PRE[sec][key]) == value, r["id"]
        assert r["note"] == decisions_f1.NOTES[f"{sec}.{key}"], r["id"]
        assert r["note"].strip() and r["note"].strip() != "SAGMB reframe plan v1", r["id"]


def test_f1_named_rows_are_present():
    assert not [i for i in NAMED_ROWS if i not in BY_ID]
    letters = {i.removeprefix("f1_d3_") for i in BY_ID if re.fullmatch(r"f1_d3_[a-z]", i)}
    assert letters == set(DEVIATION_LINES)                              # one row per line of the register
    assert _numbers("f1w_read_", 3) == list(range(1, N_READINGS + 1))   # one row per confirmed reading
    caps = _numbers("sim_cap_", 2)                                      # one row per raise, numbered in order
    assert caps == list(range(1, len(caps) + 1))
    for prefix, width in (("f1w_fig_", 3), ("f1w_flag_", 2)):           # one row per changed figure and per flag;
        numbers = _numbers(prefix, width)                               # their numbers may leave gaps
        assert numbers and numbers[0] == 1, prefix


def test_f1_decision_5_has_one_row_per_reading_that_cites_the_row_it_reads():
    earlier = {i for i in _other_module_rows() if i.startswith("pre.")}
    readings = [r for i, r in BY_ID.items() if i.startswith("f1_d5_") and i != "f1_d5_readings"]
    assert len(readings) == N_DECISION_5_READINGS
    for r in readings:
        assert r["id"] in BY_ID["f1_d5_readings"]["item"], r["id"]
        assert {m.group(1) for m in ID_TOKEN.finditer(_cited_text(r))} & earlier, r["id"]


def test_f1_creates_no_row_that_is_written_later():
    assert not [i for i in BY_ID for p in WRITTEN_LATER if re.match(p, i)]


def test_f1_rows_match_no_drafting_pattern():
    """The wording rule of the module docstring."""
    patterns = _private_patterns() + F1_DRAFT_PATTERNS + F1_PROCESS_PATTERNS + F1_ID_PATTERNS
    assert len(set(patterns)) == len(patterns) and set(KEY_TEXT_MAY_MATCH) < set(patterns)
    assert set(KEY_TEXT_ID_WORDS) < set(F1_ID_PATTERNS)
    prose = "\n".join(f"{r['id']} {_cited_text(r)}" for r in ROWS)
    assert not [p for p in patterns if re.search(p, prose)]
    key_texts = "\n".join(r["item"] for r in PRE_ROWS)
    # canonical JSON writes a line break as a backslash and 'n', which hides a word at the start of a line from a
    # pattern that begins with a word boundary: the strings of the values are scanned as well
    key_texts += "\n" + "\n".join(s for d in decisions_f1.PRE.values() for v in d.values()
                                  for s in _strings(json.loads(v)))
    for p in patterns:
        if p == HYPOTHESIS_LABELS:
            assert set(re.findall(p, key_texts)) <= {"H0", "H1"}
        elif p in KEY_TEXT_ID_WORDS:
            assert set(re.findall(p + r"[\w-]*", key_texts)) <= KEY_TEXT_ID_WORDS[p], p
        elif p not in KEY_TEXT_MAY_MATCH:
            assert not re.search(p, key_texts), p


def test_f1_rows_name_only_keys_that_exist():
    """Every '<section>.<key>' token of a note, or of a row that is not a pre row, is a key of PRESPECIFIED or one
    of the app keys that the switching rules name; those are set at F2 and are no keys before it."""
    app_keys = {k for e in common.PRESPECIFIED["sim"]["switch_register"]["entries"] for k in e["app_keys"]}
    assert len(app_keys) == 15 and all(k.startswith("app.") for k in app_keys)
    sections = "|".join(s for s in common.PRESPECIFIED if s != "pending_f1")
    token = re.compile(rf"(?<![\w.])({sections})\.([a-z][a-z0-9_]*)")
    n = 0
    for r in ROWS:
        for sec, key in token.findall(_cited_text(r)):
            n += 1
            assert key in common.PRESPECIFIED[sec] or f"{sec}.{key}" in app_keys, (r["id"], f"{sec}.{key}")
    assert n > 0


def test_f1_rows_cite_only_rows_of_the_log():
    """The citation rule of the module docstring, on the committed log (after 'decisions write all')."""
    log = set(decisions.read_log()["id"])
    assert set(BY_ID) <= log, "run: python -m sagmb.decisions write all"
    families = {i.split("_", 1)[0] for i in log if not i.startswith("pre.") and "_" in i}
    no_rows = set(stages.by_name()) | {k for s in common.PRESPECIFIED if s != "pending_f1"
                                       for k in common.PRESPECIFIED[s]}
    key_texts = common.canonical_json({s: common.PRESPECIFIED[s] for s in F1_SECTIONS})
    n = 0
    for r in ROWS:
        for m in ID_TOKEN.finditer(_cited_text(r)):
            token = m.group(0)
            if token in log or any(i.startswith(token + "_") for i in log):
                n += 1
            elif token.startswith("app_"):
                assert token in key_texts, (r["id"], token)
            else:
                assert not token.startswith("pre."), (r["id"], token)
                assert token.split("_", 1)[0] not in families or token in no_rows, (r["id"], token)
    assert n > 0


def test_post_look_key_says_so_and_cites_the_look():
    """leadlag.donor_axis_reporting was set after a disclosed look; its note says so in the words of the G1 rows."""
    note = BY_ID["pre.leadlag.donor_axis_reporting"]["note"]
    assert decisions_g1.AFTER in note
    assert "look_g1_rerun_validation" in note and "g1_d15_c2_reporting" in note


def test_memento_row_names_the_wheel_of_the_lock():
    """The version and the wheel SHA-256 of row memento_install are those that requirements-sagmb.lock pins."""
    lock = (common.REPO / "requirements-sagmb.lock").read_text()
    pins = re.findall(r"^# memento-de \(cond\.memento\): wheel \S+ sha256=([0-9a-f]{64})$", lock, re.M)
    versions = re.findall(r"^memento-de==(\S+)$", lock, re.M)
    assert len(pins) == 1 and len(versions) == 1
    row = BY_ID["memento_install"]
    assert set(re.findall(r"\b[0-9a-f]{64}\b", f"{row['item']} {row['note']}")) == {pins[0]}
    assert f"memento-de {versions[0]}" in row["item"]


def test_f1_dates():
    """The pre rows carry the date of the write; no other row of the module is dated after it."""
    day = dt.date.fromisoformat(decisions_f1.DATE).isoformat()
    assert {r["date"] for r in PRE_ROWS} == {day}
    for r in OTHER_ROWS:
        assert dt.date.fromisoformat(r["date"]).isoformat() == r["date"] <= day, r["id"]


@pytest.mark.parametrize("text, hit", [("the annex of the plan", True), ("critical value", True),
                                       ("Round Z", True), ("round 12", True), ("rounded half up", False),
                                       ("a round number", False), ("H0", True), ("the T2 cell at R = 255", False)])
def test_drafting_patterns_on_examples(text, hit):
    assert any(re.search(p, text) for p in F1_DRAFT_PATTERNS + F1_PROCESS_PATTERNS + F1_ID_PATTERNS) == hit
