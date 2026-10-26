"""Tests of the decision-log rows of the paper-assets machinery (sagmb.decisions_paper_assets).

The rows validate, use ids not taken by another module of the committed log, and can be written next to the
committed rows (on a temporary copy of the log).

Run: ``cd repo && python -m pytest -q tests/sagmb/test_paper_assets_decisions.py``
"""
from __future__ import annotations

import shutil

import pandas as pd

from sagmb import common, decisions, decisions_paper_assets as D


def test_rows_validate():
    rows = D.rows()
    df = pd.DataFrame([{"module": "paper_assets", **r} for r in rows])[decisions.COLUMNS]
    assert decisions.validate(df) == []
    assert set(df["status"]) == {"module_design"} and df["id"].is_unique
    assert all(i.startswith("pa_") for i in df["id"])


def test_rows_fit_the_committed_log(tmp_log):
    log, _ = tmp_log
    src = common.REPO / "data" / "sagmb" / "tables" / "analysis_decisions.csv"
    if src.exists():
        shutil.copy(src, log)
    before = decisions.read_log(log)
    df = decisions.write_module_rows("paper_assets", D.rows(), log)
    assert len(df) == len(before[before["module"] != "paper_assets"]) + len(D.rows())
    assert decisions.validate(df) == []
