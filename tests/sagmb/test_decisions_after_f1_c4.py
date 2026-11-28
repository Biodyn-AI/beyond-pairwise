"""The decision-log rows of the C4 code (``sagmb.decisions_after_f1_c4``, part of module ``after_f1``).

The rows are public text: their form is checked here (ids, dates, statuses), that each names a key of
``PRESPECIFIED`` that exists and only rows that exist, that none matches a pattern that must not reach the public
log, that the lines of the module keep the width of the repository, and that the writer of module ``after_f1``
returns them after the rows of C2 and before those of C3, which stay last.
"""
from __future__ import annotations

import importlib
import inspect
import re

import pandas as pd

from sagmb import common, decisions, decisions_after_f1, decisions_after_f1_c1, decisions_after_f1_c2
from sagmb import decisions_after_f1_c3
from sagmb import decisions_after_f1_c4 as c4

from test_decisions import PRIVATE_PATTERNS  # noqa: E402  (tests/sagmb is on sys.path under pytest)
from test_decisions_after_f1_c2 import WORKING_PATTERNS as C2_WORKING_PATTERNS  # noqa: E402
from test_decisions_after_f1_c3 import KEY, ROW_ID  # noqa: E402

ROWS = c4.rows()
BEFORE = "before any replicate of the C4 simulation ran"
AUTHOR = {"dev_c4_arm_f_error_shares", "dev_c4_arm_h_truth"}         # the rows that the author decided
# Working ids, roles and file names of the build of the code, which stay out of a public row: those of C3 and C2,
# and the words of the working notes of C4
WORKING_PATTERNS = C2_WORKING_PATTERNS + [r"\bspec\b", r"\bdecision \d+\b", r"\bscratchpad\b", r"\bfixer\b",
                                          r"\bsession\b"]
# the deviations that the build of C4 records
DEVIATIONS = {"dev_c4_arm_f_error_shares", "dev_c4_arm_h_truth", "dev_c4_timing_rule", "dev_c4_run_rules",
              "dev_c4_switch_outcomes", "dev_c4_calibration_table", "dev_c4_e2_built", "dev_c4_not_built"}


def _text(r: dict) -> str:
    return f"{r['id']} {r['item']} {r['note']}"


def _other_rows() -> dict[str, dict]:
    """The rows of every writer module without the C4 rows."""
    mine = {r["id"] for r in ROWS}
    return {r["id"]: r for m in decisions.ROW_MODULES
            for r in importlib.import_module(f"sagmb.decisions_{m}").rows() if r["id"] not in mine}


def test_ids_are_unique_and_carry_the_c4_prefix():
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"(?:int|dev)_c4_[a-z0-9]+(?:_[a-z0-9]+)*", i) for i in ids), ids
    assert [i for i, *_ in c4.INTERPRETATIONS] == [i for i in ids if i.startswith("int_c4_")]
    assert [i for i, *_ in c4.DEVIATIONS] == [i for i in ids if i.startswith("dev_c4_")]
    assert len(c4.INTERPRETATIONS) >= 50 and DEVIATIONS == {i for i, *_ in c4.DEVIATIONS}
    others = [r["id"] for m in decisions.ROW_MODULES if m != "after_f1"
              for r in importlib.import_module(f"sagmb.decisions_{m}").rows()]
    others += [i for i, *_ in decisions_after_f1.PROCEDURE + decisions_after_f1.AUTHOR_DEVIATIONS]
    others += [r["id"] for r in decisions_after_f1_c1.rows() + decisions_after_f1_c2.rows()
               + decisions_after_f1_c3.rows()]
    assert not set(ids) & set(others)


def test_rows_validate_and_are_dated_before_the_first_replicate():
    df = pd.DataFrame([{"module": "after_f1", **r} for r in ROWS])[decisions.COLUMNS]
    assert decisions.validate(df) == []
    assert c4.DATE == "2026-11-28" and set(df["date"]) == {c4.DATE}
    for r in ROWS:
        assert r["status"] == ("author_decision" if r["id"] in AUTHOR else "module_design"), r["id"]
        assert r["note"].endswith(BEFORE), r["id"]
        assert r["item"] == r["item"].strip() and r["note"] == r["note"].strip() and "  " not in _text(r), r["id"]
    for r in ROWS:
        if r["id"] in AUTHOR:
            assert r["note"].startswith("author 2026-11-2"), r["id"]
    # each row says what the code does with the words, and which reading it did not take
    for r in ROWS:
        assert r["id"].startswith("dev_") or "Not taken: " in r["item"], r["id"]


def test_every_row_names_existing_prespecified_keys():
    for r in ROWS:
        assert KEY.search(r["item"]), r["id"]
        for sec, key in KEY.findall(r["item"] + " " + r["note"]):
            assert key in common.PRESPECIFIED[sec], (r["id"], f"{sec}.{key}")


def test_the_key_pattern_reads_keys_and_no_c4_stream_label():
    found = KEY.findall("sim.assoc_grid, '.rep<iiii> for the data', streams assoc.split.r<rr> and assoc.boot.b<bbb>, "
                        "sim.assoc.<cell id>.timing<r>, sim.assoc.H.calib.rel=<rel>, sim.assoc.H.truth, "
                        "switch.assoc_kappa_se.<unit>.mcboot, sagmb.assoc.estimator, app.assoc_kappa_se_m and "
                        "assoc.kappa_se_rule (entry 12) with shared.mc_interval.")
    assert found == [("sim", "assoc_grid"), ("assoc", "kappa_se_rule"), ("shared", "mc_interval")]


def test_rows_name_only_rows_that_exist():
    known = {r["id"] for r in ROWS} | set(_other_rows())
    named = set()
    for r in ROWS:
        for i in ROW_ID.findall(r["item"] + " " + r["note"]):
            assert i in known, (r["id"], i)
            named.add(i)
    assert {"proc_after_f1", "sim_cap_02"} <= named


def test_rows_match_no_private_or_working_pattern():
    assert r"\brejected\b" in PRIVATE_PATTERNS
    for r in ROWS:
        hits = [p for p in PRIVATE_PATTERNS + WORKING_PATTERNS if re.search(p, _text(r))]
        assert not hits, (r["id"], hits)


def test_the_working_patterns_leave_the_words_of_the_keys_alone():
    """The patterns added for C4 match a made-up working note and none of the phrases that a row takes from the
    keys."""
    assert all(any(re.search(p, text) for p in WORKING_PATTERNS)
               for text in ("by spec decision 9", "the decision 14 of the build", "a fixer session"))
    for text in ("assoc.decision, 'p_E <= alpha exactly when'", "a dated decision-log row", "entries 10 to 13",
                 "an independent review of the C4 code", "the decided-fraction clause", "sim_cap_02"):
        assert not any(re.search(p, text) for p in WORKING_PATTERNS), text


def test_the_module_is_plain_text_of_the_repository_width():
    """Lines of at most 120 characters, ASCII only, and no private or working pattern anywhere in the module
    (docstring and comments included)."""
    source = inspect.getsource(c4)
    assert all(len(line) <= 120 for line in source.splitlines())
    assert source.isascii()
    assert not [p for p in PRIVATE_PATTERNS + WORKING_PATTERNS if re.search(p, source)]


def test_rows_are_written_with_module_after_f1_after_c2_and_before_c3():
    rows = decisions_after_f1.rows()
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) and ids[0] == "proc_after_f1"
    start = ids.index(ROWS[0]["id"])
    assert rows[start:start + len(ROWS)] == ROWS
    c2 = [r["id"] for r in decisions_after_f1_c2.rows()]
    c3 = [r["id"] for r in decisions_after_f1_c3.rows()]
    assert ids.index(c2[-1]) < start and start + len(ROWS) == ids.index(c3[0])
    assert ids[-len(c3):] == c3
    assert "after_f1" in decisions.ROW_MODULES
