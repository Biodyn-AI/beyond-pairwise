"""Tests of the paper-assets CLI (``python -m sagmb.make_paper_assets``) on temporary directories.

* help and unknown commands; ``numbers`` writes ``numbers.tex`` and ``numbers --check`` passes on it and fails
  after a change; ``tables`` writes the registered tables; ``figures`` with no registered figure; ``refs``
  writes the per-document reference lists and ``refs --check`` fails after a citation changes; ``check``
  fails on a broken manuscript and passes on a clean one; ``all`` runs every step;
* the real CLI runs as a subprocess (``numbers --check`` on the committed paper).

Run: ``cd repo && python -m pytest -q tests/sagmb/test_paper_assets_cli.py``
"""
from __future__ import annotations

import os
import subprocess
import sys

import pandas as pd
import pytest

from sagmb import common, make_paper_assets as CLI
from sagmb.paper_assets import figures as F
from sagmb.paper_assets import prose_numbers as PN
from sagmb.paper_assets import style as S

from test_checker import write_paper  # noqa: E402  (tests/sagmb is on sys.path under pytest)


@pytest.fixture
def cli_tmp(tmp_path, monkeypatch):
    paper, tables, reports = tmp_path / "paper", tmp_path / "tables", tmp_path / "reports"
    tables.mkdir()
    monkeypatch.setattr(S, "PAPER", paper)
    monkeypatch.setattr(S, "TABLES", tables)
    monkeypatch.setattr(S, "REPORTS", reports)
    pd.DataFrame({"module": ["s0", "s0", "x"], "id": ["a", "b", "c"], "date": ["2026-10-26"] * 3,
                  "status": ["prespecified", "post_hoc", "module_design"], "item": ["i"] * 3, "note": [""] * 3}
                 ).to_csv(tables / "analysis_decisions.csv", index=False)
    specs = lambda: [PN.Num("nBlockMinCells", const="PRESPECIFIED:shared.block_min_cells", fmt="int"),  # noqa: E731
                     PN.Num("nAlpha", const="PRESPECIFIED:shared.alpha", fmt="r2", helper=True),
                     PN.Num("wTostOutcome", cases=[("1 == 1", "orthogonal within the margin")],
                            allow_words=("orthogonal",))]
    monkeypatch.setattr(PN, "load_specs", specs)
    return paper, tables, reports


def test_help_and_unknown(capsys):
    assert CLI.main([]) == 0 and "Usage" in capsys.readouterr().out
    assert CLI.main(["nonsense"]) == 2
    assert CLI.main(["all", "extra"]) == 2 and CLI.main(["check", "extra"]) == 2


def test_numbers_then_check(cli_tmp, capsys):
    paper, _, reports = cli_tmp
    write_paper(paper, **{"numbers.tex": None})
    assert CLI.main(["numbers"]) == 0
    assert (paper / "numbers.tex").exists() and (reports / "binding_number_audit.csv").exists()
    assert CLI.main(["numbers", "--check"]) == 0
    assert CLI.main(["check"]) == 0, capsys.readouterr().out
    (paper / "sec_methods.tex").write_text((paper / "sec_methods.tex").read_text() + "\nWe ran 12 tests.\n")
    assert CLI.main(["check"]) == 1
    assert "literal-number" in capsys.readouterr().out
    (paper / "numbers.tex").write_text((paper / "numbers.tex").read_text().replace("{50}", "{51}"))
    assert CLI.main(["numbers", "--check"]) == 1


def test_check_reports_format_problems(cli_tmp, capsys):
    paper, _, _ = cli_tmp
    write_paper(paper, **{"numbers.tex": None})
    assert CLI.main(["numbers"]) == 0
    main = (paper / "main.tex").read_text().replace("; network motifs", "")
    (paper / "main.tex").write_text(main)
    assert CLI.main(["check"]) == 1
    out = capsys.readouterr().out
    assert "main.tex:" in out and "[keywords]" in out


def test_tables_and_figures(cli_tmp, tmp_path, monkeypatch):
    paper, _, _ = cli_tmp
    assert CLI.main(["tables"]) == 0
    assert (paper / "tables" / "tabS_decision_status.tex").exists()
    assert CLI.main(["tables", "--out-dir", str(tmp_path / "t")]) == 0
    assert (tmp_path / "t" / "tabS_decision_status.tex").exists()
    assert CLI.main(["figures"]) == 0
    monkeypatch.setitem(F.REGISTRY, "figBad", lambda out_dir: {})
    with pytest.raises(RuntimeError, match="did not write"):
        CLI.main(["figures", "figBad"])


def test_refs_then_check(cli_tmp, capsys):
    paper, _, _ = cli_tmp
    write_paper(paper)
    assert CLI.main(["refs", "--check"]) == 1                  # not written yet
    assert CLI.main(["refs"]) == 0 and CLI.main(["refs", "--check"]) == 0
    assert "{pearl2009}" in (paper / "references_main.tex").read_text()
    assert not (paper / "references_supplement.tex").exists()  # no supplement.tex
    intro = (paper / "sec_intro.tex").read_text().replace("\\citep{pearl2009}", "\\citep{pearl2009,fosdick2018}")
    (paper / "sec_intro.tex").write_text(intro)
    assert CLI.main(["refs"]) == 0                             # unchanged: fosdick2018 is not in the master
    (paper / "sec_intro.tex").write_text(intro.replace("\\citep{pearl2009,fosdick2018}", "\\citep{fosdick2018}"))
    assert CLI.main(["refs", "--check"]) == 1
    assert CLI.main(["check"]) == 1 and "[citation-undefined]" in capsys.readouterr().out


def test_all_generates_and_check_gates(cli_tmp, capsys):
    paper, _, _ = cli_tmp
    write_paper(paper, **{"numbers.tex": None})
    (paper / "sec_intro.tex").write_text((paper / "sec_intro.tex").read_text() + "\\TODO{cite more}\n")
    assert CLI.main(["all"]) == 0, capsys.readouterr().out       # a draft marker does not stop generation
    assert (paper / "tables" / "tabS_decision_status.tex").exists() and (paper / "numbers.tex").exists()
    assert (paper / "references_main.tex").exists()
    assert CLI.main(["check"]) == 1 and "[placeholder]" in capsys.readouterr().out
    (paper / "sec_intro.tex").write_text((paper / "sec_intro.tex").read_text() + "We cite 12 papers.\n")
    assert CLI.main(["all"]) == 1                                 # a literal number does


def _run(*args):
    env = common.thread_env(1)
    env["PYTHONPATH"] = str(common.REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-m", "sagmb.make_paper_assets", *args], cwd=common.REPO, env=env,
                          capture_output=True, text=True, timeout=600)


def test_cli_runs_as_a_module():
    r = _run("--help")
    assert r.returncode == 0 and "make_paper_assets" in r.stdout


def test_committed_paper_is_bound():
    """numbers.tex is current and the committed prose has no literal number, undefined or unused macro."""
    r = _run("numbers", "--check", "--quiet")
    assert r.returncode == 0, r.stdout + r.stderr
