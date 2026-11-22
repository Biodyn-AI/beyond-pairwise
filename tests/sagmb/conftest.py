"""Test configuration: put ``repo/src`` on the import path, define the ``data`` marker and the drafted key files.

Tests marked ``data`` read the Tabula Sapiens files or other large local inputs; pytest.ini deselects them by default
(run them with ``-m data``), and they skip when an input is missing. Tests marked ``key_files`` (marked ``data`` too)
read the drafted F1 key files, ``keys_*.json``, from the folder that the environment variable ``SAGMB_DRAFT_KEY_DIR``
names (outside the repository), through the fixture ``draft_key_files``; they skip when it is unset or holds none.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Thread caps for the whole session, set before any test module imports numba: a module with compiled kernels
# (sagmb.cond) is collected before the modules that set these caps themselves, and numba refuses a change of
# NUMBA_NUM_THREADS once its threads run.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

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


@pytest.fixture
def draft_key_files():
    """The drafted F1 key files (``keys_*.json``, sorted) of the folder that ``SAGMB_DRAFT_KEY_DIR`` names; skips the
    test when the variable is unset or the folder holds none."""
    d = os.environ.get("SAGMB_DRAFT_KEY_DIR")
    files = sorted(Path(d).glob("keys_*.json")) if d else []
    if not files:
        pytest.skip("no drafted F1 key files (SAGMB_DRAFT_KEY_DIR names their folder, outside the repository)")
    return files
