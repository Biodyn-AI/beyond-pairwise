"""Tests of the decision-log rows of the paper-assets machinery (sagmb.decisions_paper_assets).

The rows validate, use ids not taken by another module of the committed log, and can be written next to the
committed rows (on a temporary copy of the log).  A restated row keeps its earlier text as ``<id>~s0``
(superseded, earlier date).  The two rows of the F1 write are those that the keys name: ``shared.wording_rule``
names ``pa_wording_exactly_one`` for the exactly-one enumeration, and ``assoc.decision`` asks for a row that
supersedes ``pa_tost_outcomes`` for the C4 application outcomes (checked against the key texts once the F1 keys
are written).  ``pa_tost_outcomes`` stays in force for the rest, and its note names that row.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_paper_assets_decisions.py``
"""
from __future__ import annotations

import importlib
import re
import shutil

import pandas as pd

from sagmb import common, decisions, decisions_paper_assets as D
from sagmb.paper_assets import licensed as L

OUTCOME_MACROS = ("wAssocOutcomeCL", "wAssocOutcomeCM", "wAssocOutcomeLM", "wAssocPartOutcomeCL")


def test_rows_validate():
    rows = D.rows()
    df = pd.DataFrame([{"module": "paper_assets", **r} for r in rows])[decisions.COLUMNS]
    assert decisions.validate(df) == []
    assert set(df["status"]) == {"module_design", "superseded"} and df["id"].is_unique
    assert all(i.startswith("pa_") for i in df["id"])
    assert set(df["date"]) == {D.DATE, D.DATE_F1} and D.DATE < D.DATE_F1


def test_restated_rows_keep_their_earlier_text():
    df = pd.DataFrame(D.rows())
    current = df[df["status"] == "module_design"].set_index("id")
    assert not [i for i in current.index if "~" in i]
    old = df[df["status"] == "superseded"]
    assert list(old["id"]) == [f"{i}~s0" for i, _, _ in D.SUPERSEDED] and len(old) >= 1
    for _, r in old.iterrows():
        base = r["id"].partition("~")[0]
        assert base in current.index and r["note"].endswith(f"superseded on {D.DATE_F1} ({base})"), r["id"]
        assert r["date"] == D.DATE < current.loc[base, "date"] == D.DATE_F1, r["id"]
        assert r["item"] != current.loc[base, "item"] and r["id"] in current.loc[base, "note"], r["id"]
    assert not {i for i, _, _ in D.DESIGN} & {i for i, _, _ in D.DESIGN_F1}


def test_rows_of_the_f1_write():
    rows = {r["id"]: r for r in D.rows()}
    assert [i for i, _, _ in D.DESIGN_F1] == ["pa_wording_exactly_one", "pa_assoc_outcome_labels"]
    assert all(rows[i]["date"] == D.DATE_F1 and rows[i]["status"] == "module_design" for i, _, _ in D.DESIGN_F1)
    exact = rows["pa_wording_exactly_one"]["item"]
    assert rows["pa_wording_exactly_one~s0"]["item"] in exact         # the rule of the wording macros stays
    for words in ("licensed.guard", "licensed.check", "declared domain", "joint constraint", "admissible",
                  "at, between and beyond the literals", "NaN, an infinite number, a boolean or 'none'",
                  "a comparison with NaN is false"):
        assert words in exact, words
    assert hasattr(L, "guard") and hasattr(L, "check")
    labels = rows["pa_assoc_outcome_labels"]["item"]
    assert "supersedes pa_tost_outcomes for the C4 application outcomes" in labels
    assert "column code of assoc_outcomes.csv" in labels and all(m in labels for m in OUTCOME_MACROS)
    tost = rows["pa_tost_outcomes"]                                   # superseded for those outcomes only
    assert tost["status"] == "module_design" and tost["date"] == D.DATE and "prose_numbers.tost" in tost["item"]
    assert D.SUPERSEDED_IN_PART == {"pa_tost_outcomes": ("the C4 application outcomes", "pa_assoc_outcome_labels")}
    assert tost["note"].endswith(f"superseded for the C4 application outcomes on {D.DATE_F1} "
                                 "(pa_assoc_outcome_labels)")
    pointed = [r["id"] for r in rows.values() if r["status"] == "module_design" and "; superseded for " in r["note"]]
    assert pointed == list(D.SUPERSEDED_IN_PART) and set(pointed) <= {i for i, _, _ in D.DESIGN}


def test_rows_of_the_f1_write_follow_the_keys():
    """The key texts name the two rows; the families and pairs of the four outcome macros in the row are those of
    the key, and its outcome codes are those of the declared domains."""
    if common.PRESPECIFIED["pending_f1"]:
        return                                            # the keys are written at the F1 write
    assert D.DATE_F1 <= importlib.import_module("sagmb.decisions_f1").DATE    # dated on or before the write
    texts = L.prespecified_texts()
    assert "module row pa_wording_exactly_one enumerates them" in texts["shared.wording_rule"]
    decision = texts["assoc.decision"]
    assert "a dated module_design row supersedes pa_tost_outcomes for the C4 application outcomes" in decision
    assert "reads the column code" in decision and "assoc_outcomes.csv" in decision
    labels = {r["id"]: r for r in D.rows()}["pa_assoc_outcome_labels"]["item"]
    assert ("wAssocOutcomeCL, wAssocOutcomeCM and wAssocOutcomeLM = code of the rows family == 'marginal' and "
            "pair == 'CL', 'CM' and 'LM'") in decision
    assert "wAssocPartOutcomeCL = code of the row family == 'partial' and pair == 'CL'" in decision
    assert "the rows of family marginal and pairs CL, CM and LM, and the row of family partial and pair CL" in labels
    domains = L.parse_declarations(texts).domains
    codes = {m: [v for v in domains[m].values if v != "none"] for m in OUTCOME_MACROS}
    assert all("none" in domains[m].values and domains[m].key == "assoc.decision" for m in OUTCOME_MACROS)
    assert set(codes["wAssocOutcomeCL"]) == set(codes["wAssocOutcomeCM"]) == set(codes["wAssocOutcomeLM"])
    assert set(codes["wAssocPartOutcomeCL"]) - set(codes["wAssocOutcomeCL"]) == {"reported_untested"}
    listed = re.search(r"the sentence of each code \(([^)]*)\)", labels).group(1)
    assert set(re.findall(r"[a-z]+_[a-z]+|associated|equivalent|inconclusive", listed)) == \
        set(codes["wAssocPartOutcomeCL"])


def test_rows_fit_the_committed_log(tmp_log):
    log, _ = tmp_log
    src = common.REPO / "data" / "sagmb" / "tables" / "analysis_decisions.csv"
    if src.exists():
        shutil.copy(src, log)
    before = decisions.read_log(log)
    df = decisions.write_module_rows("paper_assets", D.rows(), log)
    assert len(df) == len(before[before["module"] != "paper_assets"]) + len(D.rows())
    assert decisions.validate(df) == []
