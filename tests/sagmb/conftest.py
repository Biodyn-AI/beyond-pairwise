"""Test configuration: put ``repo/src`` on the import path and define the ``data`` marker.

Tests marked ``data`` read the Tabula Sapiens files or other large local inputs; pytest.ini deselects them by default
(run them with ``-m data``), and they skip when an input is missing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def pytest_configure(config):
    config.addinivalue_line("markers", "data: needs local data files outside the repository (deselected by default; "
                                       "run with -m data; skipped if absent)")


@pytest.fixture
def tmp_log(tmp_path, monkeypatch):
    """Point the decision log and the freeze file at a temporary directory."""
    from sagmb import common
    log = tmp_path / "analysis_decisions.csv"
    ff = tmp_path / "freeze.json"
    monkeypatch.setattr(common, "DECISION_LOG", log)
    monkeypatch.setattr(common, "FREEZE_FILE", ff)
    return log, ff
