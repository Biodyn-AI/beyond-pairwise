"""The decision-log rows of the C3 code (``sagmb.decisions_after_f1_c3``, part of module ``after_f1``).

The rows are public text: their form is checked here (ids, dates, statuses), that each names a key of
``PRESPECIFIED`` that exists and only rows that exist, that none matches a pattern that must not reach the public
log, and that the writer of module ``after_f1`` returns them.
"""
from __future__ import annotations

import importlib
import re

import pandas as pd

from sagmb import common, decisions, decisions_after_f1, decisions_after_f1_c1
from sagmb import decisions_after_f1_c3 as c3

from test_decisions import PRIVATE_PATTERNS  # noqa: E402  (tests/sagmb is on sys.path under pytest)

ROWS = c3.rows()
BEFORE = "before any replicate of the C3 simulation ran"
# Working ids, roles and file names of the build of the code, which stay out of a public row
WORKING_PATTERNS = [r"\bC[1-4]-R\d+", r"\b(?:MR|JK|RU|SF|LB|CR)-\d+\b", r"[Ii]ntegrator", r"\bwave\b", r"planning",
                    r"[Rr]eviewer", r"harvest", r"\bbrief\b", r"\.md\b"]
# the sections with keys (the section app is empty until gate G2), and a key as a row names it: section.key, not
# the start of a stream label (sim.motifs.<arm>...) or of a module path
SECTIONS = "|".join(s for s, keys in common.PRESPECIFIED.items() if isinstance(keys, dict) and keys)
KEY = re.compile(rf"(?<![\w./])({SECTIONS})\.([a-z][a-z0-9_]*)(?![a-z0-9_])(?!\.[A-Za-z<])")
ROW_ID = re.compile(r"\b(?:int|dev)_c\d_[a-z0-9_]+|(?<=\brow )[a-z][a-z0-9]*(?:_[a-z0-9]+)+")


def _text(r: dict) -> str:
    return f"{r['id']} {r['item']} {r['note']}"


def _other_rows() -> dict[str, dict]:
    """The rows of every writer module without the C3 rows."""
    mine = {r["id"] for r in ROWS}
    return {r["id"]: r for m in decisions.ROW_MODULES
            for r in importlib.import_module(f"sagmb.decisions_{m}").rows() if r["id"] not in mine}


def test_ids_are_unique_and_carry_the_c3_prefix():
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"(?:int|dev)_c3_[a-z0-9]+(?:_[a-z0-9]+)*", i) for i in ids), ids
    assert [i for i, *_ in c3.INTERPRETATIONS] == [i for i in ids if i.startswith("int_c3_")]
    assert [i for i, *_ in c3.DEVIATIONS] == [i for i in ids if i.startswith("dev_c3_")]
    assert c3.INTERPRETATIONS and c3.DEVIATIONS
    others = [r["id"] for m in decisions.ROW_MODULES if m != "after_f1"
              for r in importlib.import_module(f"sagmb.decisions_{m}").rows()]
    others += [i for i, *_ in decisions_after_f1.PROCEDURE + decisions_after_f1.AUTHOR_DEVIATIONS]
    others += [r["id"] for r in decisions_after_f1_c1.rows()]
    assert not set(ids) & set(others)


def test_rows_validate_and_are_dated_before_the_first_replicate():
    df = pd.DataFrame([{"module": "after_f1", **r} for r in ROWS])[decisions.COLUMNS]
    assert decisions.validate(df) == []
    assert set(df["date"]) == {"2026-11-23"} and set(df["status"]) == {"module_design"}
    for r in ROWS:
        assert r["note"].endswith(BEFORE), r["id"]
        assert r["item"] == r["item"].strip() and r["note"] == r["note"].strip() and "  " not in _text(r), r["id"]


def test_every_row_names_existing_prespecified_keys():
    for r in ROWS:
        assert KEY.search(r["item"]), r["id"]
        for sec, key in KEY.findall(r["item"] + " " + r["note"]):
            assert key in common.PRESPECIFIED[sec], (r["id"], f"{sec}.{key}")


def test_the_key_pattern_reads_keys_and_no_stream_label():
    found = KEY.findall("sim.motifs_streams, 'sim.motifs.M.base.rep<rrr>.<part>' and motifs.n4 (9); "
                        "(sim/motifs/rules.py) motifs.tie_key.<dataset> app.motifs_s2_core shared.alpha.")
    assert found == [("sim", "motifs_streams"), ("motifs", "n4"), ("shared", "alpha")]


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


def test_rows_are_written_with_module_after_f1():
    rows = decisions_after_f1.rows()
    assert rows[-len(ROWS):] == ROWS
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) and ids[0] == "proc_after_f1"
    c1 = [r["id"] for r in decisions_after_f1_c1.rows()]
    assert ids[ids.index(c1[0]):ids.index(c1[0]) + len(c1)] == c1 and ids.index(c1[-1]) < ids.index(ROWS[0]["id"])
    assert "after_f1" in decisions.ROW_MODULES
