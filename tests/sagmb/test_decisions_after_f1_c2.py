"""The decision-log rows of the C2 code (``sagmb.decisions_after_f1_c2``, part of module ``after_f1``).

The rows are public text: their form is checked here (ids, dates, statuses), that each names a key of
``PRESPECIFIED`` that exists and only rows that exist, that none matches a pattern that must not reach the public
log, that the lines of the module keep the width of the repository, and that the writer of module ``after_f1``
returns them between the rows of C1 and those of C3.
"""
from __future__ import annotations

import importlib
import inspect
import re

import pandas as pd

from sagmb import common, decisions, decisions_after_f1, decisions_after_f1_c1, decisions_after_f1_c3
from sagmb import decisions_after_f1_c2 as c2

from test_decisions import PRIVATE_PATTERNS  # noqa: E402  (tests/sagmb is on sys.path under pytest)
from test_decisions_after_f1_c3 import KEY, ROW_ID  # noqa: E402
from test_decisions_after_f1_c3 import WORKING_PATTERNS as C3_WORKING_PATTERNS  # noqa: E402

ROWS = c2.rows()
BEFORE = "written before the C2 simulation run started"
AFTER = "written after the C2 simulation run"
AFTER_RUN = {"dev_c2_run_platforms"}                    # the one row written after the run
# Working ids, roles and file names of the build of the code, which stay out of a public row: those of C3 and the
# entry ids of the working notes of C2
WORKING_PATTERNS = C3_WORKING_PATTERNS + [r"\b(?:HS|RL|LR)-\d+\b", r"\bSW-R\d+", r"\bbuild spec\b", r"\bdigest\b",
                                          r"\btask text\b", r"\bscratch root\b", r"\bagents?\b"]
# the deviations that every build of C2 on the lighter route records
DEVIATIONS = {"dev_c2_plasmode", "dev_c2_tier2", "dev_c2_compute", "dev_c2_run_rules", "dev_c2_switch_outcomes",
              "dev_c2_m10_cell_names", "dev_c2_exact_expectations", "dev_c2_donor_rule_outcome", "dev_c2_tables",
              "dev_c2_inputs_table"}


def _text(r: dict) -> str:
    return f"{r['id']} {r['item']} {r['note']}"


def _other_rows() -> dict[str, dict]:
    """The rows of every writer module without the C2 rows."""
    mine = {r["id"] for r in ROWS}
    return {r["id"]: r for m in decisions.ROW_MODULES
            for r in importlib.import_module(f"sagmb.decisions_{m}").rows() if r["id"] not in mine}


def test_ids_are_unique_and_carry_the_c2_prefix():
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"(?:int|dev)_c2_[a-z0-9]+(?:_[a-z0-9]+)*", i) for i in ids), ids
    assert [i for i, *_ in c2.INTERPRETATIONS] == [i for i in ids if i.startswith("int_c2_")]
    assert [i for i, *_ in c2.DEVIATIONS] == [i for i in ids if i.startswith("dev_c2_")]
    assert c2.INTERPRETATIONS and DEVIATIONS <= {i for i, *_ in c2.DEVIATIONS}
    others = [r["id"] for m in decisions.ROW_MODULES if m != "after_f1"
              for r in importlib.import_module(f"sagmb.decisions_{m}").rows()]
    others += [i for i, *_ in decisions_after_f1.PROCEDURE + decisions_after_f1.AUTHOR_DEVIATIONS]
    others += [r["id"] for r in decisions_after_f1_c1.rows() + decisions_after_f1_c3.rows()]
    assert not set(ids) & set(others)


def test_rows_validate_and_are_dated_before_the_run():
    df = pd.DataFrame([{"module": "after_f1", **r} for r in ROWS])[decisions.COLUMNS]
    assert decisions.validate(df) == []
    assert c2.DATE == "2026-11-27"
    assert set(df["date"]) == {c2.DATE} and set(df["status"]) == {"module_design"}
    for r in ROWS:
        assert r["note"].endswith(AFTER if r["id"] in AFTER_RUN else BEFORE), r["id"]
        assert r["item"] == r["item"].strip() and r["note"] == r["note"].strip() and "  " not in _text(r), r["id"]


def test_every_row_names_existing_prespecified_keys():
    for r in ROWS:
        assert KEY.search(r["item"]), r["id"]
        for sec, key in KEY.findall(r["item"] + " " + r["note"]):
            assert key in common.PRESPECIFIED[sec], (r["id"], f"{sec}.{key}")


def test_the_key_pattern_reads_keys_and_no_c2_stream_label():
    found = KEY.findall("sim.leadlag_streams, 'per replicate sim.leadlag.m10.<cell>.rep<rrrr>' and leadlag.m7 "
                        "(sim/leadlag/rules.py) sim.leadlag.<design>.calib switch.leadlag_lambda.<L'>.mcboot "
                        "sim.leadlag.m10.H1_002.rep<rrrr> app.leadlag_lambda shared.alpha / 2.")
    assert found == [("sim", "leadlag_streams"), ("leadlag", "m7"), ("shared", "alpha")]


def test_rows_name_only_rows_that_exist():
    known = {r["id"] for r in ROWS} | set(_other_rows())
    for r in ROWS:
        for i in ROW_ID.findall(r["item"] + " " + r["note"]):
            assert i in known, (r["id"], i)


def test_rows_match_no_private_or_working_pattern():
    assert r"\brejected\b" in PRIVATE_PATTERNS
    for r in ROWS:
        hits = [p for p in PRIVATE_PATTERNS + WORKING_PATTERNS if re.search(p, _text(r))]
        assert not hits, (r["id"], hits)


def test_the_working_patterns_leave_the_words_of_the_keys_alone():
    """The patterns added for C2 match a made-up entry id and none of the phrases that a row takes from the keys."""
    assert any(re.search(p, "see XX-3 and HS-0, LR-0") for p in WORKING_PATTERNS)
    for text in ("comparators t_{D-1}", "sim.switch_register entries 5 and 6", "the M7c arm", "M5z (B = 200)",
                 "an independent review", "the suffix .mcboot.<table>", "H1_0.02, H1_0.05 and H1_0.10"):
        assert not any(re.search(p, text) for p in WORKING_PATTERNS), text


def test_the_module_is_plain_text_of_the_repository_width():
    """Lines of at most 120 characters, ASCII only, and no private pattern anywhere in the module (docstring and
    comments included)."""
    source = inspect.getsource(c2)
    assert all(len(line) <= 120 for line in source.splitlines())
    assert source.isascii()
    assert not [p for p in PRIVATE_PATTERNS + WORKING_PATTERNS if re.search(p, source)]


def test_rows_are_written_with_module_after_f1():
    rows = decisions_after_f1.rows()
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) and ids[0] == "proc_after_f1"
    start = ids.index(ROWS[0]["id"])
    assert rows[start:start + len(ROWS)] == ROWS
    c1 = [r["id"] for r in decisions_after_f1_c1.rows()]
    c3 = [r["id"] for r in decisions_after_f1_c3.rows()]
    assert ids.index(c1[-1]) < start and start + len(ROWS) - 1 < ids.index(c3[0])
    assert ids[-len(c3):] == c3
    assert "after_f1" in decisions.ROW_MODULES
