from __future__ import annotations

import re
import shutil

import pandas as pd
import pytest

from sagmb import common, decisions, decisions_s0


def test_committed_log_is_valid():
    df = decisions.read_log()
    assert len(df) > 0, "run: python -m sagmb.decisions write s0"
    assert decisions.validate(df) == []


def test_committed_log_matches_the_s0_writer():
    df = decisions.read_log()
    got = df[df["module"] == "s0"].drop(columns="module").reset_index(drop=True)
    want = pd.DataFrame(decisions_s0.rows())[["id", "date", "status", "item", "note"]]
    pd.testing.assert_frame_equal(got, want, check_dtype=False)


def test_every_shared_key_has_a_prespecified_row():
    assert not [k for k in decisions.coverage() if k.startswith("pre.shared.")]


def test_prespecified_rows_match_the_current_values():
    """A PRESPECIFIED value changed without a new dated row fails here (rows are literal snapshots)."""
    df = decisions.read_log()
    df = df[df["status"] == "prespecified"]
    for sec in [s for s in common.PRESPECIFIED if s != "pending_f1"]:
        for k, v in common.PRESPECIFIED[sec].items():
            r = df[df["id"] == f"pre.{sec}.{k}"]
            assert len(r) == 1, f"pre.{sec}.{k}"
            assert r["item"].iloc[0] == f"{k} = {common.canonical_json(v)}", f"pre.{sec}.{k} changed"


# Patterns that must never reach the public log; the names and ids themselves live only in the private log.
PRIVATE_PATTERNS = [r"SAGMB\.\d{4}\.\d{4}", r"PONE-D-\d{2}-\d{5}", r"archive_private", r"tracking\.csv",
                    r"\brejected\b"]


def test_public_log_matches_no_private_pattern():
    text = common.DECISION_LOG.read_text()
    assert not [p for p in PRIVATE_PATTERNS if re.search(p, text)]


@pytest.mark.data
def test_public_log_repeats_nothing_from_the_private_log():
    """Names of people (e.g. suggested referees) and manuscript ids of the private log stay out of the public one."""
    if not common.PRIVATE_DECISION_LOG.exists():
        pytest.skip("private decision log not present (fresh clone)")
    public = common.DECISION_LOG.read_text()
    priv = decisions.read_log(common.PRIVATE_DECISION_LOG)
    names = []
    for item in priv.loc[priv["id"] == "g0_referees", "item"]:
        body = item.split(":", 1)[1]
        names += [n.strip().removeprefix("alternate").strip() for n in re.split(r"[;,]", body) if n.strip()]
    assert names, "no referee names parsed from the private log"
    for n in names:
        assert n not in public and n.split()[-1] not in public, n
    for item in priv["item"]:
        for mid in re.findall(r"SAGMB\.\d{4}\.\d{4}|PONE-D-\d{2}-\d{5}", item):
            assert mid not in public, mid


def test_private_rows_go_to_the_private_log(tmp_log, monkeypatch):
    log, _ = tmp_log
    priv = log.parent / "private" / "private_decisions.csv"
    priv.parent.mkdir()
    private = [dict(id="p1", date="2026-10-26", status="author_decision", item="Jane Doe", note="")]
    monkeypatch.setattr(decisions_s0, "private_rows", lambda: private, raising=False)
    decisions.write_rows("s0", path=log, private_path=priv)
    assert list(decisions.read_log(priv)["id"]) == ["p1"]
    assert "Jane Doe" not in log.read_text()
    shutil.rmtree(priv.parent)
    decisions.write_rows("s0", path=log, private_path=priv)            # no private directory: skipped
    assert not priv.exists()


def test_frozen_prespecified_rows_cannot_change(tmp_log, monkeypatch):
    log, ff = tmp_log
    row = dict(id="pre.shared.seed", date="2026-10-26", status="prespecified", item="seed = 1", note="")
    decisions.write_module_rows("m", [row])
    ff.write_text('{"F1": {"hash": "x", "date": "2026-10-27", "sections": ["shared"]}}')
    decisions.write_module_rows("m", [row])                               # unchanged: fine
    with pytest.raises(ValueError):
        decisions.write_module_rows("m", [dict(row, item="seed = 2")])     # silent edit
    with pytest.raises(ValueError):
        decisions.write_module_rows("m", [dict(row, date="2026-10-27")])   # backdating / redating
    with pytest.raises(ValueError):
        decisions.write_module_rows("m", [])                              # removal
    decisions.write_module_rows("m", [dict(row, status="superseded"),
                                      dict(id="ph", date="2026-10-28", status="post_hoc", item="x", note="")])


def test_rewriting_a_module_keeps_its_position(tmp_log):
    log, _ = tmp_log
    r = lambda i: dict(id=i, date="2026-10-26", status="module_design", item=i, note="")
    decisions.write_module_rows("a", [r("a1")])
    decisions.write_module_rows("b", [r("b1")])
    decisions.write_module_rows("a", [r("a1"), r("a2")])
    assert list(decisions.read_log(log)["id"]) == ["a1", "a2", "b1"]


def test_written_freezes_are_covered():
    for level, entry in common.read_freeze().items():
        assert decisions.coverage(level, on_or_before=entry["date"]) == []


def test_write_module_rows_is_idempotent(tmp_log):
    log, _ = tmp_log
    rows = [dict(id="a1", date="2026-10-26", status="module_design", item="x", note="")]
    decisions.write_module_rows("m", rows)
    decisions.write_module_rows("m", rows)
    decisions.write_module_rows("n", [dict(id="b1", date="2026-10-26", status="sensitivity", item="y", note="")])
    df = decisions.read_log(log)
    assert list(df["id"]) == ["a1", "b1"]
    assert decisions.has_row("a1") and decisions.has_row("b1", status="sensitivity")
    assert not decisions.has_row("b1", status="post_hoc")


@pytest.mark.parametrize("bad", [
    dict(id="x", date="2026-10-26", status="whatever", item="i", note=""),
    dict(id="x", date="26.10.2026", status="post_hoc", item="i", note=""),
    dict(id="x", date="2026-10-26", status="post_hoc", item="  ", note=""),
    dict(id="pre.shared.seed", date="2026-10-26", status="post_hoc", item="i", note=""),
])
def test_invalid_rows_are_rejected(tmp_log, bad):
    with pytest.raises(ValueError):
        decisions.write_module_rows("m", [bad])


def test_ids_are_unique_across_modules(tmp_log):
    decisions.write_module_rows("m", [dict(id="dup", date="2026-10-26", status="post_hoc", item="i", note="")])
    with pytest.raises(ValueError):
        decisions.write_module_rows("n", [dict(id="dup", date="2026-10-26", status="post_hoc", item="i", note="")])
