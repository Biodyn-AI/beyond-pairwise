"""Tests of the pipeline entry point ``sagmb.reproduce_all`` and the stage registry ``sagmb.stages``.

Adapted from subproject 24 ``src/r2/tests/test_reproduce_all.py``.  No analysis stage is run: the stage
subprocesses are mocked, except for tiny stdlib commands (``python -c``, ``python -m json.tool``) that check
the real measurement and the repeat check.
"""
from __future__ import annotations

import copy
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sagmb import common, decisions
from sagmb import reproduce_all as RA
from sagmb import stages as ST
from sagmb.stages import IMPLEMENTED, Stage

REAL_RUN_COMMAND = RA.run_command
PY = sys.executable
OK = dict(load1=1.0, free_gb=64.0, max_load=8.0, min_free_gb=8.0, ok=True)
BUSY = dict(load1=440.0, free_gb=2.0, max_load=8.0, min_free_gb=8.0, ok=False)

EXPECTED_ORDER = ["decisions", "inputs", "extract", "marginals", "pseudotime", "g1_summary", "freeze_F1", "sim_cond", "sim_leadlag",
                  "sim_motifs", "sim_assoc", "freeze_F2", "unitstats", "blockstats", "cond_app", "leadlag_app",
                  "motifs_app", "assoc_gate", "assoc_app", "legacy", "sensitivity", "paper_assets", "release"]


def _names(sel):
    return [s.name for s in sel]


def _stage(name, *, group="setup", module="sagmb.decisions", **kw):
    kw.setdefault("status", IMPLEMENTED)
    return Stage(name, ((module, name),), group, **kw)


@pytest.fixture
def sandbox(tmp_path, monkeypatch, tmp_log):
    """Tables, outputs and configs in tmp_path; no freeze; machine idle; every module found; subprocess mocked."""
    tables = tmp_path / "tables"
    tables.mkdir()
    monkeypatch.setattr(common, "TABLES", tables)
    monkeypatch.setattr(common, "OUT", tmp_path / "out")
    monkeypatch.setattr(common, "CONFIGS", tmp_path / "configs")
    status = SimpleNamespace(seq=[], calls=0)

    def fake_status(*a, **k):
        status.calls += 1
        return dict(status.seq.pop(0) if status.seq else OK)
    monkeypatch.setattr(common, "machine_status", fake_status)
    monkeypatch.setattr(RA, "module_missing", lambda m: False)
    calls, exit_codes = [], {}

    def fake_run(argv, log, env, cwd):
        calls.append(dict(argv=list(argv), env=dict(env), cwd=cwd))
        log.write("fake run\n")
        return dict(exit_code=exit_codes.get(argv[2], 0), wall_s=0.01, peak_rss_mib=12.0, cpu_user_s=0.0,
                    cpu_sys_s=0.0)
    monkeypatch.setattr(RA, "run_command", fake_run)
    sleeps = []
    monkeypatch.setattr(RA.time, "sleep", lambda s: sleeps.append(s))
    return SimpleNamespace(path=tmp_path, tables=tables, calls=calls, exit_codes=exit_codes, status=status,
                           sleeps=sleeps)


def _modules_run(sb):
    return [c["argv"][2] for c in sb.calls]


# ----------------------------------------------------------------------------- registry
def test_registry_is_consistent_and_in_dependency_order():
    assert ST.problems(ST.STAGES) == []
    assert _names(ST.STAGES) == EXPECTED_ORDER
    assert {s.name for s in ST.STAGES if s.status == IMPLEMENTED} == {"decisions", "inputs", "extract", "marginals",
                                                                      "pseudotime", "g1_summary", "paper_assets"}
    assert all(s.status in ST.STATUSES and s.group in ST.GROUPS for s in ST.STAGES)
    for s in ST.STAGES:
        for c in s.commands + s.tables_commands:
            assert c[0].startswith("sagmb."), (s.name, c)


def test_s0_stage_commands():
    by = ST.by_name()
    assert by["decisions"].commands == tuple(("sagmb.decisions", "write", m) for m in decisions.ROW_MODULES) + (
        ("sagmb.decisions", "validate"),)
    assert ("sagmb.decisions", "write", "s0") in by["decisions"].commands
    assert by["inputs"].commands == (("sagmb.data.inputs", "verify"),)
    assert by["paper_assets"].commands == (("sagmb.make_paper_assets", "all"),)
    for n in ("decisions", "inputs", "paper_assets"):
        assert not by[n].heavy and by[n].freeze is None and by[n].tables_only


def test_outcome_blindness_rule_in_the_registry():
    """No stage before the F2 gate computes a two-gene statistic; pairwise work needs F2; sims need F1."""
    idx = {s.name: i for i, s in enumerate(ST.STAGES)}
    f1, f2 = idx["freeze_F1"], idx["freeze_F2"]
    assert idx["pseudotime"] < f1 < idx["sim_cond"] and idx["sim_assoc"] < f2 < idx["unitstats"]
    for i, s in enumerate(ST.STAGES):
        if i < f2:
            assert not s.two_gene and s.freeze != "F2", s.name
        if s.two_gene:
            assert s.freeze == "F2" and i > f2, s.name
        if s.group in ("pairwise", "application", "legacy", "sensitivity"):
            assert s.two_gene, s.name
        if s.group == "simulation":
            assert s.freeze == "F1" and f1 < i < f2, s.name
        if s.group == "data":
            assert s.freeze is None and i < f1, s.name
    assert ST.STAGES[-1].name == "release" and ST.STAGES[-2].name == "paper_assets"


def test_tables_only_path_is_light_and_skips_the_raw_data_stages():
    tab = [s for s in ST.STAGES if s.tables_only]
    assert {"extract", "unitstats", "blockstats", "release"}.isdisjoint(_names(tab))
    assert {"decisions", "inputs", "paper_assets"} <= set(_names(tab))
    assert not [s.name for s in tab if s.heavy_for(True)]
    assert ST.by_name()["sim_cond"].commands_for(True) != ST.by_name()["sim_cond"].commands_for(False)


def test_problems_flags_inconsistent_registries():
    gate = Stage("freeze_F2", (("sagmb.decisions", "validate"),), "freeze", freeze="F2")
    bad = [
        ([_stage("a"), _stage("a")], "more than once"),
        ([_stage("a", two_gene=True)], "needs F2"),
        ([_stage("a", group="pairwise", freeze="F2"), gate], "before the gate"),
        ([_stage("a", status="done")], "status"),
        ([_stage("a", group="nope")], "group"),
        ([_stage("a", freeze="F3")], "freeze"),
        ([_stage("a", tables_commands=(("sagmb.x", "tables"),))], "tables-only"),
        ([Stage("a", ((),), "setup")], "malformed"),
        ([_stage("a", outputs=("{TABLES}/pipeline_stage_timings.csv",))], "run-specific"),
        ([_stage("a", outputs=("{TABLES}/x.csv", "{TABLES}/pipeline_release_check.csv"))], "pipeline_release_check"),
    ]
    for reg, word in bad:
        errs = ST.problems(reg)
        assert any(word in e for e in errs), (word, errs)
    assert ST.problems([gate, _stage("a", group="pairwise", freeze="F2", two_gene=True)]) == []


def test_implemented_stage_modules_exist():
    mods = [m for s in ST.STAGES if s.status == IMPLEMENTED for t in (False, True) for m in s.modules(t)]
    missing = [m for m in mods if RA.module_missing(m)]
    if missing:
        pytest.skip(f"S0 modules not written yet: {missing}")
    assert not missing


# ----------------------------------------------------------------------------- selection
def test_select_only_from_skip_and_tables_only():
    reg = ST.STAGES
    assert _names(RA.select(reg)) == EXPECTED_ORDER
    assert _names(RA.select(reg, only=["paper_assets", "decisions"])) == ["decisions", "paper_assets"]  # registry order
    sel = _names(RA.select(reg, from_="unitstats"))
    assert sel[0] == "unitstats" and sel[-1] == "release" and "sim_cond" not in sel
    sel = _names(RA.select(reg, from_="unitstats", skip=["legacy", "release"]))
    assert "legacy" not in sel and sel[-1] == "paper_assets"
    tab = _names(RA.select(reg, tables_only=True))
    assert tab == [s.name for s in reg if s.tables_only]
    assert _names(RA.select(reg, from_="freeze_F2", tables_only=True))[:2] == ["freeze_F2", "cond_app"]
    for kw in (dict(only=["nope"]), dict(from_="nope"), dict(skip=["nope"]), dict(only=["decisions"], from_="inputs"),
               dict(only=["extract"], tables_only=True), dict(only=["decisions"], skip=["decisions"])):
        with pytest.raises(RA.PipelineError):
            RA.select(reg, **kw)


# ----------------------------------------------------------------------------- list / dry run
def test_list_and_dry_run_run_nothing(sandbox, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("a stage was run")
    monkeypatch.setattr(RA, "run_command", boom)
    assert RA.main(["--list"]) == 0
    out = capsys.readouterr().out
    for s in ST.STAGES:
        assert s.name in out
    assert "implemented: decisions, inputs, extract, marginals, pseudotime, g1_summary, paper_assets" in out
    assert RA.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    for s in ST.STAGES:
        assert f"== {s.name} [" in out
    for cmd in ("python -m sagmb.decisions write s0", "python -m sagmb.decisions validate",
                "python -m sagmb.data.inputs verify", "python -m sagmb.make_paper_assets all"):
        assert cmd in out
    assert "PLANNED (a run refuses it)" in out and "a run of this selection is refused" in out
    assert "freeze F1 (REFUSES: freeze F1 has not been written)" in out
    assert "# machine now: load1 1.0" in out
    assert RA.main(["--dry-run", "--tables-only"]) == 0
    out = capsys.readouterr().out
    for s in ST.STAGES:
        assert (f"== {s.name} [" in out) == s.tables_only, s.name
        if s.tables_only:
            assert all(RA.display(c) in out for c in s.commands_for(True)), s.name
    assert RA.main(["--dry-run", "--only", "decisions", "paper_assets"]) == 0
    out = capsys.readouterr().out
    assert "== inputs" not in out and "refused" not in out and "machine now" not in out
    assert not RA.timings_path().exists() and not RA.logs_root().exists()


# ----------------------------------------------------------------------------- running (mocked subprocess)
def test_planned_stages_refuse_before_anything_runs(sandbox, capsys):
    assert RA.main(["--only", "sim_cond"]) == RA.EXIT_USAGE
    err = capsys.readouterr().err
    assert "planned" in err and "sim_cond (sagmb.sim.cond)" in err
    assert RA.main(["--only", "decisions", "unitstats"]) == RA.EXIT_USAGE      # the whole selection is refused
    assert "--only decisions" in capsys.readouterr().err
    assert RA.main([]) == RA.EXIT_USAGE
    assert RA.main(["--tables-only"]) == RA.EXIT_USAGE
    assert sandbox.calls == [] and not RA.timings_path().exists()


def test_missing_module_refuses(sandbox, monkeypatch, capsys):
    monkeypatch.setattr(RA, "module_missing", lambda m: m == "sagmb.not_there")
    reg = (_stage("a"), _stage("b", module="sagmb.not_there"))
    assert RA.main([], registry=reg) == RA.EXIT_USAGE
    assert "b: sagmb.not_there" in capsys.readouterr().err and sandbox.calls == []


def test_module_missing_never_raises():
    assert RA.module_missing("sagmb.decisions") is False
    assert RA.module_missing("sagmb.definitely_missing_zz") is True
    assert RA.module_missing("sagmb.no_such_package_zz.inputs") is True           # missing parent package
    assert RA.module_missing("json.tool") is False


def test_s0_stages_run_with_thread_caps_and_are_timed(sandbox):
    assert RA.main(["--only", "decisions", "inputs", "paper_assets"]) == 0
    expected = [[PY, "-m", "sagmb.decisions", "write", m] for m in decisions.ROW_MODULES]
    expected += [[PY, "-m", "sagmb.decisions", "validate"], [PY, "-m", "sagmb.data.inputs", "verify"],
                 [PY, "-m", "sagmb.make_paper_assets", "all"]]
    assert [c["argv"] for c in sandbox.calls] == expected
    for c in sandbox.calls:
        env = c["env"]
        assert all(env[v] == "2" for v in common.THREAD_VARS)
        assert env["PYTHONPATH"].split(":")[0] == str(RA.SRC)
        assert env["SAGMB_OUT"] == str(common.OUT) and env["SAGMB_RUN_ID"] and "SAGMB_POST_HOC" not in env
        assert c["cwd"] == common.REPO
    rows = RA.read_timings()
    assert [r["stage"] for r in rows] == ["decisions", "inputs", "paper_assets"]
    assert list(rows[0]) == RA.TIMING_COLUMNS
    assert len({r["run_id"] for r in rows}) == 1
    assert all(r["exit_code"] == "0" and r["mode"] == "full" and r["repeat"] == "0" for r in rows)
    assert all(float(r["wall_s"]) >= 0 and float(r["peak_rss_mib"]) == 12.0 for r in rows)
    assert rows[0]["commands"] == " && ".join(RA.display(c) for c in ST.by_name()["decisions"].commands)
    run_dir = RA.logs_root() / rows[0]["run_id"]
    log = (run_dir / "decisions.log").read_text()
    assert log.startswith("# ") and "python -m sagmb.decisions validate" in log and "fake run" in log
    assert "finished: exit 0" in (run_dir / "run.log").read_text()
    env = json.loads(RA.environment_path().read_text())
    assert env["python"] and env["threads_children"]["OMP_NUM_THREADS"] == "2"
    # a second run appends
    assert RA.main(["--only", "decisions", "--no-record"]) == 0
    assert len(RA.read_timings()) == 3
    assert RA.main(["--only", "decisions"]) == 0
    assert len(RA.read_timings()) == 4 and len({r["run_id"] for r in RA.read_timings()}) == 2


def test_failed_stage_stops_the_run(sandbox):
    sandbox.exit_codes["sagmb.data.inputs"] = 3
    assert RA.main(["--only", "decisions", "inputs", "paper_assets"]) == RA.EXIT_FAIL
    assert "sagmb.make_paper_assets" not in _modules_run(sandbox)
    assert [(r["stage"], r["exit_code"]) for r in RA.read_timings()] == [("decisions", "0"), ("inputs", "3")]


def test_timing_table_with_other_columns_is_refused(sandbox, capsys):
    RA.timings_path().write_text("stage,wall\nx,1\n")
    assert RA.main(["--only", "decisions"]) == RA.EXIT_USAGE
    assert "columns" in capsys.readouterr().err and sandbox.calls == []
    assert RA.main(["--only", "decisions", "--no-record"]) == 0


def _write_f1(monkeypatch):
    mod = copy.deepcopy(common.PRESPECIFIED)              # every F1 section filled, nothing pending
    for sec in common.FREEZE_SECTIONS["F1"]:
        mod[sec] = mod[sec] or {"toy": sec}
    mod["pending_f1"] = []
    monkeypatch.setattr(common, "PRESPECIFIED", mod)
    rows = [dict(id=k, date="2026-10-26", status="prespecified", item=k, note="")
            for k in decisions.prespecified_key_ids(common.FREEZE_SECTIONS["F1"])]
    decisions.write_module_rows("t", rows)
    decisions.write_freeze("F1", "test", today="2026-10-27")
    return mod


def test_freeze_guard_enforced(sandbox, monkeypatch, capsys):
    reg = (_stage("pre"), _stage("post", group="simulation", module="sagmb.sim.cond", freeze="F1"))
    assert RA.main(["--no-record"], registry=reg) == RA.EXIT_FAIL
    out = capsys.readouterr().out
    assert "[post] REFUSED by the freeze guard (F1): freeze F1 has not been written" in out
    assert _modules_run(sandbox) == ["sagmb.decisions"]
    mod = _write_f1(monkeypatch)
    sandbox.calls.clear()
    assert RA.main(["--no-record"], registry=reg) == 0
    assert _modules_run(sandbox) == ["sagmb.decisions", "sagmb.sim.cond"]
    mod["shared"]["block_cap"] = 999                                    # PRESPECIFIED changed after F1
    sandbox.calls.clear()
    assert RA.main(["--no-record", "--only", "post"], registry=reg) == RA.EXIT_FAIL
    assert "PRESPECIFIED changed since freeze F1" in capsys.readouterr().out and sandbox.calls == []
    assert RA.main(["--no-record", "--only", "post", "--post-hoc", "ph1"], registry=reg) == RA.EXIT_FAIL
    decisions.write_module_rows("t2", [dict(id="ph1", date="2026-10-28", status="post_hoc", item="x", note="")])
    assert RA.main(["--no-record", "--only", "post", "--post-hoc", "ph1"], registry=reg) == 0
    assert sandbox.calls[-1]["env"]["SAGMB_POST_HOC"] == "ph1"
    assert RA.main(["--dry-run", "--post-hoc", "ph1"], registry=reg) == 0
    assert "freeze F1 (ok)" in capsys.readouterr().out


def test_machine_guard_for_heavy_stages(sandbox, capsys):
    reg = (_stage("light"),
           _stage("big", group="simulation", module="sagmb.sim.cond", heavy=True, tables_only=True,
                  tables_commands=(("sagmb.sim.cond", "tables"),)))
    sandbox.status.seq = [BUSY]
    assert RA.main(["--no-record"], registry=reg) == RA.EXIT_BUSY
    assert "[big] REFUSED: machine busy (load1 440.0" in capsys.readouterr().out
    assert _modules_run(sandbox) == ["sagmb.decisions"] and sandbox.status.calls == 1     # light stage: no check
    # waiting: busy twice, then idle
    sandbox.calls.clear()
    sandbox.status.seq, sandbox.status.calls = [BUSY, BUSY, OK], 0
    assert RA.main(["--no-record", "--only", "big", "--wait-busy", "5", "--busy-poll", "60"], registry=reg) == 0
    assert sandbox.sleeps == [60, 60] and sandbox.status.calls == 3 and _modules_run(sandbox) == ["sagmb.sim.cond"]
    # the waiting budget runs out
    sandbox.calls.clear()
    sandbox.sleeps.clear()
    sandbox.status.seq = [BUSY] * 5
    argv = ["--no-record", "--only", "big", "--wait-busy", "2", "--busy-poll", "60"]
    assert RA.main(argv, registry=reg) == RA.EXIT_BUSY
    assert sandbox.sleeps == [60, 60] and sandbox.calls == []
    # --force-busy skips the guard and is recorded
    sandbox.status.seq, sandbox.status.calls = [BUSY] * 5, 0
    assert RA.main(["--only", "big", "--force-busy"], registry=reg) == 0
    assert sandbox.status.calls <= 1                     # only the environment record asks
    row = RA.read_timings()[-1]
    assert row["stage"] == "big" and row["heavy"] == "True" and row["forced_busy"] == "True"
    # tables-only: the tables command of a heavy stage is light
    sandbox.calls.clear()
    sandbox.status.seq, sandbox.status.calls = [BUSY] * 5, 0
    assert RA.main(["--no-record", "--tables-only", "--only", "big"], registry=reg) == 0
    assert sandbox.status.calls == 0 and sandbox.calls[0]["argv"][2:] == ["sagmb.sim.cond", "tables"]


def test_repeat_check_real_subprocess(sandbox, tmp_path, monkeypatch):
    monkeypatch.setattr(RA, "run_command", REAL_RUN_COMMAND)
    src, dst = tmp_path / "in.json", tmp_path / "out.json"
    src.write_text('{"b": 1, "a": [1, 2]}')
    reg = (Stage("toy", (("json.tool", "--sort-keys", str(src), str(dst)),), "setup", tables_only=True,
                 outputs=(str(dst), "{TABLES}/never_*.csv"), status=IMPLEMENTED),)
    assert RA.main(["--repeat-check"], registry=reg) == 0
    assert json.loads(dst.read_text()) == {"a": [1, 2], "b": 1}
    rows = RA.read_timings()
    assert [(r["stage"], r["repeat"], r["exit_code"]) for r in rows] == [("toy", "0", "0"), ("toy", "1", "0")]
    assert float(rows[0]["peak_rss_mib"]) > 1
    run_dir = RA.logs_root() / rows[0]["run_id"]
    rep = list(csv.DictReader(open(run_dir / "repeat_check.csv")))
    assert {r["output"]: (r["identical"], r["sha256_run1"] == "missing") for r in rep} == {
        str(dst): ("True", False), "{TABLES}/never_*.csv": ("True", True)}
    assert (run_dir / "toy.repeat1.log").exists()


def test_repeat_check_detects_nondeterminism(sandbox, tmp_path, monkeypatch, capsys):
    out = tmp_path / "res"
    n = []

    def drifting(argv, log, env, cwd):
        n.append(1)
        out.mkdir(exist_ok=True)
        (out / "t.csv").write_text(f"x\n{len(n)}\n")
        return dict(exit_code=0, wall_s=0.0, peak_rss_mib=1.0, cpu_user_s=0.0, cpu_sys_s=0.0)
    monkeypatch.setattr(RA, "run_command", drifting)
    reg = (_stage("toy", outputs=(str(out),)), _stage("after"))
    assert RA.main(["--repeat-check", "--no-record"], registry=reg) == RA.EXIT_FAIL
    assert "[toy] repeat check: OUTPUTS DIFFER" in capsys.readouterr().out
    assert len(n) == 4                                  # the run continues after a difference


def test_repeat_check_ignores_the_run_specific_tables(sandbox, monkeypatch, capsys):
    """A table glob also matches the timing table, which the first run appends to before the second."""
    def writes_table(argv, log, env, cwd):
        (common.TABLES / "result.csv").write_text("x\n1\n")
        (common.TABLES / "pipeline_release_check.csv").write_text(f"check\n{len(sandbox.calls)}\n")
        sandbox.calls.append(argv)
        return dict(exit_code=0, wall_s=0.0, peak_rss_mib=1.0, cpu_user_s=0.0, cpu_sys_s=0.0)
    monkeypatch.setattr(RA, "run_command", writes_table)
    reg = (_stage("toy", outputs=("{TABLES}/*.csv",)),)
    assert RA.main(["--repeat-check"], registry=reg) == 0
    assert len(RA.read_timings()) == 2                                  # the timing table changed in between
    rows = list(csv.DictReader(open(RA.logs_root() / RA.read_timings()[0]["run_id"] / "repeat_check.csv")))
    assert [(r["output"], r["identical"]) for r in rows] == [(str(common.TABLES / "result.csv"), "True")]
    assert "1 file(s) byte-identical" in capsys.readouterr().out
    assert not RA.run_specific(common.TABLES / "result.csv") and RA.run_specific(RA.timings_path())


def test_run_command_measures_time_memory_and_exit(tmp_path):
    env = RA.child_env()
    code = "b = bytearray(80 * 2**20); b[::4096] = b'x' * len(b[::4096]); print('done')"
    with open(tmp_path / "a.log", "w") as fh:
        r = RA.run_command([PY, "-c", code], fh, env, tmp_path)
    assert r["exit_code"] == 0 and r["wall_s"] > 0 and r["peak_rss_mib"] >= 40
    assert "done" in (tmp_path / "a.log").read_text()
    with open(tmp_path / "b.log", "w") as fh:
        r = RA.run_command([PY, "-c", "import os, sys; print(os.environ['OMP_NUM_THREADS']); sys.exit(3)"], fh, env,
                           tmp_path)
    assert r["exit_code"] == 3 and (tmp_path / "b.log").read_text().strip() == "2"


# ----------------------------------------------------------------------------- manifest
def _tree(tmp_path):
    root = tmp_path / "repo"
    tables, configs = root / "data" / "sagmb" / "tables", root / "configs" / "sagmb"
    inputs, paper = root / "data" / "sagmb" / "inputs", root / "paper" / "sagmb"
    for d in (tables, configs, inputs, paper):
        d.mkdir(parents=True)
    (tables / "b.csv").write_text("x,y\n1,2\n")
    (tables / "a.csv").write_text("z\n3\n")
    (tables / "analysis_decisions.csv.lock").write_text("")
    (tables / "analysis_decisions.csv.tmp").write_text("partial")
    for stem in ST.RUN_SPECIFIC_TABLES:                       # rewritten by every run or release check
        (tables / f"{stem}.csv").write_text("run_id\n1\n")
    (tables / "notes.txt").write_text("not covered")
    (configs / "freeze.json").write_text("{}\n")
    (configs / "freeze.json.tmp").write_text("{")
    (configs / "grid.yaml").write_text("a: 1\n")
    (inputs / "inputs_manifest.json").write_text('{"references": {}}\n')
    (inputs / "inputs_manifest.json.lock").write_text("")
    (paper / "numbers.tex").write_text("\\newcommand{\\nSeed}{1}\n")
    extra = (inputs / "inputs_manifest.json", paper / "numbers.tex")
    return SimpleNamespace(root=root, tables=tables, configs=configs, inputs=inputs, paper=paper,
                           kw=dict(root=root, tables=tables, configs=configs, extra=extra))


COVERED = ["configs/sagmb/freeze.json", "data/sagmb/inputs/inputs_manifest.json", "data/sagmb/tables/a.csv",
           "data/sagmb/tables/b.csv", "paper/sagmb/numbers.tex"]


def _shasum_ok(manifest, root):
    r = subprocess.run(["shasum", "-a", "256", "-c", str(manifest)], cwd=root, capture_output=True, text=True)
    return r.returncode == 0


def test_manifest_round_trip_and_tamper_detection(tmp_path):
    t = _tree(tmp_path)
    kw, tables, configs = t.kw, t.tables, t.configs
    m = RA.write_manifest(tables / "MANIFEST.sha256", **kw)
    lines = m.read_text().splitlines()
    assert [ln.split("  ")[1] for ln in lines] == COVERED
    assert all(len(ln.split("  ")[0]) == 64 for ln in lines)
    assert RA.check_manifest(m, **kw) == []
    for stem in ST.RUN_SPECIFIC_TABLES:                       # run-specific: not covered
        (tables / f"{stem}.csv").write_text("run_id\n1\n2\n")
    (tables / "x.csv.lock").write_text("")
    assert RA.check_manifest(m, **kw) == []
    if shutil.which("shasum"):
        assert _shasum_ok(m, t.root)
    (tables / "a.csv").write_text("z\n4\n")
    (tables / "c.csv").write_text("new\n")
    (configs / "freeze.json").unlink()
    (t.paper / "numbers.tex").write_text("\\newcommand{\\nSeed}{2}\n")
    probs = RA.check_manifest(m, **kw)
    assert "checksum differs: data/sagmb/tables/a.csv" in probs
    assert "checksum differs: paper/sagmb/numbers.tex" in probs
    assert "not in manifest: data/sagmb/tables/c.csv" in probs
    assert "missing: configs/sagmb/freeze.json" in probs and len(probs) == 4
    m.write_text(m.read_text() + "garbage line\n" + "z" * 64 + "  data/sagmb/tables/b.csv\n")
    probs = RA.check_manifest(m, **kw)
    assert any(p.startswith("malformed line 6") for p in probs) and any(p.startswith("malformed line 7") for p in probs)
    assert "missing" in RA.check_manifest(tmp_path / "none.sha256", **kw)[0]


def test_manifest_default_coverage_includes_the_extra_files(tmp_path, monkeypatch):
    t = _tree(tmp_path)
    for k, v in dict(REPO=t.root, TABLES=t.tables, CONFIGS=t.configs, INPUTS=t.inputs, PAPER=t.paper).items():
        monkeypatch.setattr(common, k, v)
    assert [p.relative_to(t.root).as_posix() for p in RA.manifest_files()] == COVERED
    (t.paper / "numbers.tex").unlink()                        # an extra file that does not exist is not covered
    assert "paper/sagmb/numbers.tex" not in [p.relative_to(t.root).as_posix() for p in RA.manifest_files()]
    monkeypatch.setattr(common, "PAPER", tmp_path / "elsewhere")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "numbers.tex").write_text("x\n")
    with pytest.raises(RA.PipelineError, match="outside the repository root"):
        RA.manifest_files()


def test_check_manifest_rejects_duplicates_aliases_and_escapes(tmp_path):
    t = _tree(tmp_path)
    kw = t.kw
    m = RA.write_manifest(t.tables / "MANIFEST.sha256", **kw)
    good = m.read_text()
    h_b = common.sha256_file(t.tables / "b.csv")
    h_a = common.sha256_file(t.tables / "a.csv")

    def check(extra_lines):
        m.write_text(good + "".join(ln + "\n" for ln in extra_lines))
        return RA.check_manifest(m, **kw)

    # the same path twice with conflicting checksums: shasum -c fails, the old check kept the last hash
    probs = check([f"{h_a}  data/sagmb/tables/b.csv"])
    assert probs == ["line 6: listed more than once: data/sagmb/tables/b.csv (first on line 4, with a different "
                     "checksum)"]
    if shutil.which("shasum"):
        assert not _shasum_ok(m, t.root)
    assert check([f"{h_b}  data/sagmb/tables/b.csv"]) == [
        "line 6: listed more than once: data/sagmb/tables/b.csv (first on line 4)"]
    # duplicates first and last: the first entry is the one checked
    m.write_text(f"{h_a}  data/sagmb/tables/b.csv\n" + good)
    probs = RA.check_manifest(m, **kw)
    assert "checksum differs: data/sagmb/tables/b.csv" in probs
    assert any("listed more than once: data/sagmb/tables/b.csv" in p for p in probs)
    # aliases of a covered path, absolute paths, paths outside the root
    hosts = tmp_path / "outside.txt"
    hosts.write_text("secret\n")
    h_h = common.sha256_file(hosts)
    for rel, word in [("data/sagmb/tables/./b.csv", "not in normal form"),
                      ("data/sagmb//tables/b.csv", "not in normal form"),
                      ("data/sagmb/tables/../tables/b.csv", "not in normal form"),
                      ("../outside.txt", "outside the repository root"),
                      ("../../etc/hosts", "outside the repository root"),
                      (str(hosts), "absolute path")]:
        probs = check([f"{h_h if 'outside' in rel or rel.startswith('/') else h_b}  {rel}"])
        assert probs == [f"line 6: {RA._path_problem(rel, t.root)}: {rel}"] and word in probs[0], (rel, probs)
    # a symbolic link inside the root that points outside it
    (t.root / "link.txt").symlink_to(hosts)
    assert check([f"{h_h}  link.txt"]) == ["line 6: path outside the repository root (through a symbolic link): "
                                           "link.txt"]
    # listed files the manifest does not cover: run-specific tables, lock files, other files
    timing = t.tables / "pipeline_release_check.csv"
    lock = t.inputs / "inputs_manifest.json.lock"
    probs = check([f"{common.sha256_file(timing)}  data/sagmb/tables/pipeline_release_check.csv",
                   f"{common.sha256_file(lock)}  data/sagmb/inputs/inputs_manifest.json.lock",
                   f"{common.sha256_file(t.tables / 'notes.txt')}  data/sagmb/tables/notes.txt"])
    assert [p.split(" (")[0] for p in probs] == ["not covered: data/sagmb/tables/pipeline_release_check.csv",
                                                  "not covered: data/sagmb/inputs/inputs_manifest.json.lock",
                                                  "not covered: data/sagmb/tables/notes.txt"]
    # upper-case hex is accepted (shasum -c accepts it too)
    m.write_text(good.replace(h_b, h_b.upper()))
    assert RA.check_manifest(m, **kw) == []


def test_write_manifest_refuses_a_covered_link_outside_the_root(tmp_path):
    t = _tree(tmp_path)
    (tmp_path / "far.csv").write_text("x\n1\n")
    (t.tables / "far.csv").symlink_to(tmp_path / "far.csv")
    with pytest.raises(RA.PipelineError, match="outside the repository root"):
        RA.write_manifest(t.tables / "MANIFEST.sha256", **t.kw)
    assert not (t.tables / "MANIFEST.sha256").exists()


def test_manifest_cli(tmp_path, monkeypatch, capsys):
    t = _tree(tmp_path)
    for k, v in dict(REPO=t.root, TABLES=t.tables, CONFIGS=t.configs, INPUTS=t.inputs, PAPER=t.paper).items():
        monkeypatch.setattr(common, k, v)
    assert RA.main(["--check-manifest"]) == RA.EXIT_FAIL
    assert RA.main(["--write-manifest"]) == 0
    assert RA.manifest_path() == t.tables / "MANIFEST.sha256" and RA.manifest_path().exists()
    assert [ln.split("  ")[1] for ln in RA.manifest_path().read_text().splitlines()] == COVERED
    assert RA.main(["--check-manifest"]) == 0
    assert "manifest ok" in capsys.readouterr().out
    (t.tables / "pipeline_release_check.csv").write_text("check\ntables\n")      # a release check appended
    assert RA.main(["--check-manifest"]) == 0
    (t.tables / "b.csv").write_text("tampered\n")
    assert RA.main(["--check-manifest"]) == RA.EXIT_FAIL
    assert "checksum differs: data/sagmb/tables/b.csv" in capsys.readouterr().out
    (tmp_path / "far.csv").write_text("x\n")
    (t.tables / "far.csv").symlink_to(tmp_path / "far.csv")
    assert RA.main(["--write-manifest"]) == RA.EXIT_USAGE
    assert "outside the repository root" in capsys.readouterr().err


def test_run_specific_tables_are_shared_with_release_check():
    """One list of run-specific tables: the manifest and the repeat check here, the table comparison there."""
    RC = pytest.importorskip("sagmb.release_check")
    assert set(RC.RUN_SPECIFIC_TABLES) == set(ST.RUN_SPECIFIC_TABLES)
    assert "pipeline_release_check" in ST.RUN_SPECIFIC_TABLES and "pipeline_stage_timings" in ST.RUN_SPECIFIC_TABLES


def test_numbers_tex_holds_no_run_dependent_macro():
    """numbers.tex is in the table manifest, so a pipeline-timing macro (as in subproject 24, \\nPipe...) would
    make --check-manifest fail after every run: such numbers belong in a file the manifest does not cover."""
    p = common.PAPER / "numbers.tex"
    if not p.exists():
        pytest.skip("paper/sagmb/numbers.tex not generated yet")
    assert "\\newcommand{\\nPipe" not in p.read_text()


# ----------------------------------------------------------------------------- requirements / environment
def test_imported_modules_and_distributions(tmp_path):
    d = tmp_path / "pkg"
    d.mkdir()
    (d / "mod.py").write_text("import numpy as np\nimport json, os.path\nfrom pandas import DataFrame\n"
                              "import helper\nfrom . import sibling\nimport notapkg_zz9\nimport sagmb.common\n")
    (d / "helper.py").write_text("x = 1\n")
    assert RA.imported_modules([d]) == {"numpy", "pandas", "helper", "notapkg_zz9"}
    dists, missing = RA.imported_distributions([d])
    assert "numpy" in dists and "pandas" in dists and missing == ["notapkg_zz9"]
    assert RA.module_distributions("numpy") == ["numpy"]                    # no top_level.txt in conda builds
    assert RA.module_distributions("notapkg_zz9") == []


def test_requirements_lock_pins_imported_distributions(tmp_path):
    p = RA.write_requirements(tmp_path / "requirements-sagmb.lock")
    text = p.read_text()
    pins = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    assert pins and all(ln.count("==") == 1 for ln in pins)
    names = [ln.split("==")[0] for ln in pins]
    assert {"numpy", "pandas", "pytest"} <= {n.lower() for n in names}
    assert names == sorted(names, key=str.lower)
    assert RA.write_requirements(tmp_path / "again.lock").read_text() == text          # deterministic
    assert RA.requirements_path() == common.REPO / "requirements-sagmb.lock"


def test_environment_record(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "machine_status", lambda *a, **k: dict(OK))
    p = RA.write_environment(tmp_path / "env.json")
    text = p.read_text()
    env = json.loads(text)
    assert env["python"] and env["cpu_count"] >= 1
    # committed file: no absolute path of this machine
    for private in {sys.executable, sys.prefix, sys.base_prefix, os.path.expanduser("~"), str(common.REPO)}:
        assert private not in text, private
    assert "executable" not in env and "prefix" not in env
    pe = env["python_environment"]
    assert pe["python"] == env["python"] and not pe["interpreter"].startswith("/")
    if (Path(sys.prefix) / "conda-meta").is_dir():
        assert pe["kind"] == "conda"
        assert pe["name"] == (Path(sys.prefix).name if Path(sys.prefix).parent.name == "envs" else "base")
        assert (Path(sys.prefix) / pe["interpreter"]).samefile(sys.executable)
    assert all("directory" not in k for d in env["blas"]["numpy_build"].values() if isinstance(d, dict) for k in d)
    assert set(env["threads_children"]) == set(common.THREAD_VARS)
    assert all(v == "2" for v in env["threads_children"].values())
    assert "numpy" in env["distributions"] and "numpy_build" in env["blas"]
    assert env["machine_status"]["ok"] is True and env["max_heavy_processes"] == 2
    if sys.platform == "darwin":
        assert int(env["hw.memsize"]) > 0


def test_scrub_paths_replaces_private_prefixes():
    subs = {"/home/u": "~", "/home/u/envs/x": "<prefix>"}
    obj = {"exe": "/home/u/envs/x/bin/python", "/home/u/k": ["/home/u/a.txt", ("/opt/b",), 3, None],
           "n": {"m": "no path"}}
    assert RA.scrub_paths(obj, subs) == {"exe": "<prefix>/bin/python", "~/k": ["~/a.txt", ["/opt/b"], 3, None],
                                         "n": {"m": "no path"}}        # longest prefix first
    out = RA.scrub_paths({"a": sys.executable, "b": f"{os.path.expanduser('~')}/x"})
    assert out["a"].startswith("<prefix>") and out["b"] == "~/x"


# ----------------------------------------------------------------------------- input tracing (release archive)
def _trace_lines(path):
    return [tuple(ln.split("\t", 2)) for ln in path.read_text().splitlines()]


def test_trace_inputs_records_reads_writes_and_listings(sandbox, tmp_path, monkeypatch):
    monkeypatch.setattr(RA, "run_command", REAL_RUN_COMMAND)
    src, dst = tmp_path / "in.json", tmp_path / "out.json"
    src.write_text('{"a": 1}')
    reg = (Stage("toy", (("json.tool", str(src), str(dst)),), "setup", status=IMPLEMENTED),
           Stage("again", (("json.tool", str(dst), str(tmp_path / "copy.json")),), "setup", status=IMPLEMENTED))
    assert RA.main(["--trace-inputs"], registry=reg) == 0
    assert json.loads(dst.read_text()) == {"a": 1} and (tmp_path / "copy.json").exists()
    rows = RA.read_timings()
    assert [r["traced"] for r in rows] == ["True", "True"]
    trace = RA.logs_root() / rows[0]["run_id"] / "trace"
    assert [f.name for f in sorted(trace.glob("*.txt"))] == ["01_toy.txt", "02_again.txt"]   # execution order
    first, second = _trace_lines(trace / "01_toy.txt"), _trace_lines(trace / "02_again.txt")
    assert all(k in "RWL" and pid.isdigit() and p.startswith("/") for k, pid, p in first + second)
    assert ("R", str(src)) in {(k, p) for k, _, p in first} and ("W", str(dst)) in {(k, p) for k, _, p in first}
    assert ("R", str(dst)) in {(k, p) for k, _, p in second}
    assert any(k == "L" for k, _, _ in first)                     # the import system lists sys.path entries
    assert "inputs traced to" in (RA.logs_root() / rows[0]["run_id"] / "toy.log").read_text()


def test_traced_command_keeps_exit_code_and_argv(tmp_path):
    env = RA.child_env()
    bad = ("json.tool", str(tmp_path / "missing.json"))
    codes = []
    for trace in (None, tmp_path / "t.txt"):
        with open(tmp_path / "log.txt", "w") as fh:
            codes.append(RA.run_command(RA.argv_for(bad, trace), fh, env, tmp_path)["exit_code"])
    assert codes[0] != 0 and codes[0] == codes[1]
    assert RA.argv_for(bad) == [PY, "-m", *bad]
    assert RA.argv_for(bad, tmp_path / "t.txt")[:2] == [PY, "-c"]


# ----------------------------------------------------------------------------- decision-log rows of the pipeline
def test_pipeline_decision_rows_are_valid_and_write_idempotently(tmp_log):
    from sagmb import decisions_pipeline, decisions_s0
    rows = decisions_pipeline.rows()
    assert rows and all(r["status"] == "module_design" and r["id"].startswith("pipe_") for r in rows)
    log, _ = tmp_log
    decisions.write_module_rows("s0", decisions_s0.rows())
    df = decisions.write_module_rows("pipeline", rows)
    assert decisions.validate(df) == []
    before = log.read_bytes()
    decisions.write_module_rows("pipeline", decisions_pipeline.rows())
    assert log.read_bytes() == before
