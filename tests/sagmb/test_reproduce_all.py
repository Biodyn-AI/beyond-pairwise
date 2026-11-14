"""Tests of the pipeline entry point ``sagmb.reproduce_all`` and the stage registry ``sagmb.stages``.

Adapted from subproject 24 ``src/r2/tests/test_reproduce_all.py``.  No analysis stage is run: the stage
subprocesses are mocked, except for tiny stdlib commands (``python -c``, ``python -m json.tool``) that check
the real measurement and the repeat check.  The git state is mocked in the sandbox (the working tree of the
repository is whatever it is while the tests run); one test models a checkout in which the driver's records are
tracked files, and one reads a real temporary git repository.  HDF5 files are tiny h5py files in tmp_path.
"""
from __future__ import annotations

import copy
import csv
import json
import os
import re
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
REAL_DISTRIBUTION = RA.md.distribution
PY = sys.executable
OK = dict(load1=1.0, free_gb=64.0, max_load=8.0, min_free_gb=8.0, ok=True)
BUSY = dict(load1=440.0, free_gb=2.0, max_load=8.0, min_free_gb=8.0, ok=False)
HEAD_A, HEAD_B = "a" * 40, "b" * 40
CLEAN = dict(git_head=HEAD_A, dirty=False, dirty_sha256="")

EXPECTED_ORDER = ["decisions", "inputs", "extract", "marginals", "pseudotime", "g1_summary", "pin_inputs", "freeze_F1",
                  "sim_cond", "sim_leadlag", "sim_motifs", "sim_assoc", "freeze_F2", "unitstats", "blockstats",
                  "cond_app", "leadlag_app", "motifs_app", "assoc_gate", "assoc_app", "legacy", "sensitivity",
                  "paper_assets", "release"]
IMPLEMENTED_STAGES = ["decisions", "inputs", "extract", "marginals", "pseudotime", "g1_summary", "pin_inputs",
                      "paper_assets"]


def _names(sel):
    return [s.name for s in sel]


def _stage(name, *, group="setup", module="sagmb.decisions", **kw):
    kw.setdefault("status", IMPLEMENTED)
    return Stage(name, ((module, name),), group, **kw)


@pytest.fixture
def sandbox(tmp_path, monkeypatch, tmp_log):
    """Tables, outputs and configs in tmp_path; no freeze; machine idle; every module found; subprocess mocked;
    a clean git tree at HEAD_A (``git.seq``: states returned by the next calls of ``common.git_state``, each
    a (state, changed paths) pair), whatever the real working tree holds."""
    tables = tmp_path / "tables"
    tables.mkdir()
    monkeypatch.setattr(common, "TABLES", tables)
    monkeypatch.setattr(common, "OUT", tmp_path / "out")
    monkeypatch.setattr(common, "CONFIGS", tmp_path / "configs")
    monkeypatch.delenv("SAGMB_ALLOW_DIRTY", raising=False)
    status = SimpleNamespace(seq=[], calls=0)

    def fake_status(*a, **k):
        status.calls += 1
        return dict(status.seq.pop(0) if status.seq else OK)
    monkeypatch.setattr(common, "machine_status", fake_status)
    git = SimpleNamespace(seq=[], now=(CLEAN, []), calls=0)

    def fake_git_state():
        git.calls += 1
        if git.seq:
            git.now = git.seq.pop(0)
        return dict(git.now[0])
    monkeypatch.setattr(common, "git_state", fake_git_state)
    monkeypatch.setattr(RA, "worktree_changes", lambda root=None: list(git.now[1]))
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
                           sleeps=sleeps, git=git)


def _dirty(head=HEAD_A, paths=("src/sagmb/common.py",)):
    """A (git state, changed paths) pair of the sandbox's git: a tree with uncommitted ``paths``."""
    return dict(git_head=head, dirty=True, dirty_sha256="d" * 64), list(paths)


def _modules_run(sb):
    return [c["argv"][2] for c in sb.calls]


# ----------------------------------------------------------------------------- registry
def test_registry_is_consistent_and_in_dependency_order():
    assert ST.problems(ST.STAGES) == []
    assert _names(ST.STAGES) == EXPECTED_ORDER
    assert [s.name for s in ST.STAGES if s.status == IMPLEMENTED] == IMPLEMENTED_STAGES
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
    gate1 = Stage("freeze_F1", (("sagmb.decisions", "validate"),), "freeze", freeze="F1")
    tc = dict(tables_only=True, tables_commands=(("sagmb.x", "check"),))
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
        # frozen_after: a freeze level and tables commands, and full commands that can run before that freeze
        ([_stage("a", frozen_after="F1")], "frozen_after 'F1' needs a freeze level and tables_commands"),
        ([_stage("a", frozen_after="F3", **tc)], "frozen_after 'F3' needs a freeze level"),
        ([_stage("a", freeze="F1", frozen_after="F1", **tc)], "needs F1 but is frozen after F1, so its full commands"),
        ([_stage("a", freeze="F2", frozen_after="F1", **tc)], "needs F2 but is frozen after F1"),
        ([gate1, _stage("a", frozen_after="F1", **tc)], "frozen after F1 but comes after the gate freeze_F1"),
    ]
    for reg, word in bad:
        errs = ST.problems(reg)
        assert any(word in e for e in errs), (word, errs)
    assert ST.problems([gate, _stage("a", group="pairwise", freeze="F2", two_gene=True)]) == []
    assert ST.problems([_stage("a", frozen_after="F1", **tc), gate1, _stage("b", freeze="F1", frozen_after="F2", **tc),
                        gate]) == []


def test_s1_stage_records_declare_their_outputs():
    """C6: block_sums.h5 is declared; HDF5 outputs are compared by content; run records are never hashed."""
    by = ST.by_name()
    m, g1 = by["marginals"].outputs, by["g1_summary"].outputs
    assert "{OUT}/marginals/*/block_sums.h5" in m and "{OUT}/marginals/*/design/*.csv" in m
    for t in ST.MARGINALS_DESIGN_TABLES:
        assert f"{{TABLES}}/design_{t}.csv" in m and f"{{TABLES}}/design_{t}.csv" in g1, t
    pt = by["pseudotime"].outputs
    assert "{REPORTS}/g1_design_summary.md" in g1 and "{TABLES}/design_lineages.csv" in pt
    assert "{OUT}/pseudotime/*/halves/*.parquet" in pt and "{OUT}/pseudotime/*/*.parquet" in pt  # half placebos too
    assert "{OUT_EXT}/extract/*/counts_*.h5" in by["extract"].outputs
    assert not [o for n in ("extract", "marginals", "pseudotime", "g1_summary") for o in by[n].outputs
                if "meta.json" in o or "run_info" in o or o.endswith(("/*.json", "halves/*"))]   # timings
    assert RA.output_identity("x/counts_raw.h5") == RA.output_identity("b.HDF5") == "h5_content"
    assert RA.output_identity("cells.parquet") == "sha256"
    try:
        from sagmb.data import marginals
    except Exception as e:                              # noqa: BLE001 - the module may be mid-edit elsewhere
        pytest.skip(f"sagmb.data.marginals does not import: {e}")
    assert ST.MARGINALS_DESIGN_TABLES == tuple(marginals.DESIGN_TABLES)


def test_pin_inputs_stage_pins_before_f1_and_checks_on_the_tables_only_path():
    """sim.design_inputs: the pinning runs copy, then write, after g1_summary and before the F1 gate; write names the
    run of shared.s1_reference_run (--expect-run), so it refuses marginals and pseudotime outputs of another run before
    it writes the table.  Heavy, since copy reads the external drive (load guard, committed code only); the tables-only
    path runs the light check, and once F1 is written every run does (frozen_after F1), because copy and write refuse
    to overwrite then.  The outputs are the table and every copy, not the run record copy_meta.json, whose time stamp
    would make every repeat check differ."""
    names = _names(ST.STAGES)
    assert names.index("g1_summary") + 1 == names.index("pin_inputs") == names.index("freeze_F1") - 1
    pin = ST.by_name()["pin_inputs"]
    assert ST.S1_REFERENCE_RUN == "20261027_120053_112085"
    assert pin.commands == (("sagmb.data.pinning", "copy"),
                            ("sagmb.data.pinning", "write", "--expect-run", "20261027_120053_112085"))
    assert pin.commands_for(True) == (("sagmb.data.pinning", "check"),)
    assert (pin.status, pin.group, pin.freeze, pin.two_gene, pin.tables_only) == (IMPLEMENTED, "data", None, False,
                                                                                  True)
    assert pin.frozen_after == "F1" and [s.name for s in ST.STAGES if s.frozen_after] == ["pin_inputs"]
    assert pin.heavy_for(False) and not pin.heavy_for(True)
    assert pin.modules() == pin.modules(True) == ["sagmb.data.pinning"]
    assert "{TABLES}/sim_design_inputs.csv" in pin.outputs and not [o for o in pin.outputs if "meta" in o]
    # the table a run writes is a pipeline record, the module is code
    assert RA.code_changes(["data/sagmb/tables/sim_design_inputs.csv", "src/sagmb/data/pinning.py"]) == [
        "src/sagmb/data/pinning.py"]
    assert {"--force-busy", "--wait-busy", "--expect-run"} <= RA.module_options("sagmb.data.pinning")
    try:
        from sagmb.data import pinning
    except Exception as e:                              # noqa: BLE001 - the module may be mid-edit elsewhere
        pytest.skip(f"sagmb.data.pinning does not import: {e}")
    pats = [RA.resolve_pattern(o) for o in pin.outputs]
    for p in [pinning.table_path(), *pinning.copy_targets()]:      # paths only: no file is read
        hits = [q for q in pats if Path(p).match(q)]
        assert len(hits) == (p.name != pinning.COPY_META), (p, hits)


S1_RUN_TEXT = f"the S1 run after gate G1: run {ST.S1_REFERENCE_RUN} "    # how shared.s1_reference_run names its run


def test_pinning_run_is_the_run_of_shared_s1_reference_run():
    """The run that the write command of pin_inputs names is the one that shared.s1_reference_run calls the S1 run
    after gate G1 (not the earlier run whose extract layers that run reused).  An F1 key: checked here once it is in
    PRESPECIFIED, and on its drafted text before F1 (-m key_files)."""
    text = common.PRESPECIFIED["shared"].get("s1_reference_run")
    if text is None:
        pytest.skip("shared.s1_reference_run is not in PRESPECIFIED before F1 (-m key_files checks its drafted text)")
    assert S1_RUN_TEXT in json.dumps(text)


@pytest.mark.data
@pytest.mark.key_files
def test_pinning_run_is_the_run_of_the_drafted_shared_s1_reference_run(draft_key_files):
    files = draft_key_files
    sha = {p.name: common.sha256_file(p) for p in files}
    texts = [k["text"] for p in files for k in json.loads(p.read_text(encoding="utf-8"))["keys"]
             if k["key"] == "shared.s1_reference_run"]
    assert len(texts) == 1 and texts[0].startswith(S1_RUN_TEXT), f"shared.s1_reference_run in the key files {sha}"


def test_is_junk():
    for n in ("._counts_raw.h5", "._cells.parquet", ".DS_Store", "Thumbs.db", "._"):
        assert ST.is_junk(n), n
    for n in (".gitignore", "x._y", "_x.csv", "a.DS_Store", "counts_raw.h5", ".tmp"):
        assert not ST.is_junk(n), n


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
    assert f"implemented: {', '.join(IMPLEMENTED_STAGES)}; planned: " in out
    assert RA.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    for s in ST.STAGES:
        assert f"== {s.name} [" in out
    for cmd in ("python -m sagmb.decisions write s0", "python -m sagmb.decisions validate",
                "python -m sagmb.data.inputs verify", "python -m sagmb.make_paper_assets all",
                "python -m sagmb.data.pinning copy", "python -m sagmb.data.pinning write"):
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


# ----------------------------------------------------------------------------- git state and dirty guard (C2, C3)
def test_git_state_is_recorded_per_stage(sandbox):
    """C2: each stage records the head at its own start (the S1 run recorded the head read at the driver start,
    20 s before the code it ran was committed)."""
    sandbox.git.seq = [(CLEAN, []),                                   # the environment record at the start
                       _dirty(HEAD_A, ["src/sagmb/x.py"]),            # decisions: light, recorded, not refused
                       (dict(CLEAN, git_head=HEAD_B), [])]            # inputs, after a commit during the run
    assert RA.main(["--only", "decisions", "inputs"]) == 0
    rows = RA.read_timings()
    code = RA.code_sha256(["src/sagmb/x.py"])
    assert len(code) == 64
    assert [(r["stage"], r["git_head"], r["dirty_code"], r["code_sha256"], r["allow_dirty"]) for r in rows] == [
        ("decisions", HEAD_A[:12], "True", code, "False"), ("inputs", HEAD_B[:12], "False", "", "False")]
    assert "dirty" not in rows[0] and "dirty_sha256" not in rows[0]
    env = json.loads(RA.environment_path().read_text())
    assert (env["git_head"], env["git_dirty"], env["git_dirty_sha256"], env["git_dirty_code"],
            env["git_code_sha256"]) == (HEAD_A, False, "", False, "")
    assert env["run"]["run_id"] == rows[0]["run_id"] and env["run"]["mode"] == "full"
    st = env["run"]["stages"]
    assert [(s["stage"], s["repeat"], s["git_head"], s["dirty_code"], s["code_sha256"], s["n_code_paths"])
            for s in st] == [("decisions", 0, HEAD_A, True, code, 1), ("inputs", 0, HEAD_B, False, "", 0)]
    assert env["written"] == st[-1]["checked_at"] and "dirty" not in st[0]        # the time of the last write
    # the stages get the verdict of their own start (their own git_state sees the driver's records as changes)
    by_module = {c["argv"][2]: c["env"] for c in sandbox.calls}
    assert [by_module["sagmb.decisions"][v] for v in RA.STAGE_GIT_VARS] == [HEAD_A, "1", code]
    assert [by_module["sagmb.data.inputs"][v] for v in RA.STAGE_GIT_VARS] == [HEAD_B, "0", ""]
    # outside a git checkout: recorded empty, never refused
    sandbox.git.seq = [(dict(git_head="", dirty=None, dirty_sha256=""), [])]
    reg = (_stage("big", group="simulation", module="sagmb.sim.cond", heavy=True),)
    assert RA.main(["--only", "big"], registry=reg) == 0
    r = RA.read_timings()[-1]
    assert (r["git_head"], r["dirty_code"], r["code_sha256"]) == ("", "", "")
    assert [sandbox.calls[-1]["env"][v] for v in RA.STAGE_GIT_VARS] == ["", "", ""]


def test_recorded_run_on_committed_code_records_clean_code(sandbox, monkeypatch):
    """A real checkout: the driver's records are tracked files, so from the first environment write on git status
    lists them; the timing rows and run.stages still say the code was committed (C3)."""
    monkeypatch.setattr(common, "REPO", sandbox.path)               # the sandbox tables lie inside this "checkout"
    code = []                                                       # uncommitted code files, none at first

    def changed():                                                  # the records the run has written, and code
        return sorted([p.relative_to(sandbox.path).as_posix() for p in sandbox.tables.glob("pipeline_*")] + code)

    def fake_git_state():
        ch = changed()
        return dict(git_head=HEAD_A, dirty=bool(ch), dirty_sha256=("e" * 64 if ch else ""))
    monkeypatch.setattr(common, "git_state", fake_git_state)
    monkeypatch.setattr(RA, "worktree_changes", lambda root=None: changed())
    reg = (_stage("big", group="simulation", module="sagmb.sim.cond", heavy=True),
           _stage("big2", group="simulation", module="sagmb.sim.assoc", heavy=True))
    assert RA.main([], registry=reg) == 0
    assert common.git_state()["dirty"] is True                      # what a stage's own git_state sees
    rows = RA.read_timings()
    assert [(r["stage"], r["dirty_code"], r["code_sha256"]) for r in rows] == [("big", "False", ""),
                                                                               ("big2", "False", "")]
    env = json.loads(RA.environment_path().read_text())
    assert (env["git_dirty"], env["git_dirty_code"]) == (False, False)          # the driver start
    assert [(s["dirty_code"], s["code_sha256"]) for s in env["run"]["stages"]] == [(False, "")] * 2
    assert all(c["env"]["SAGMB_GIT_DIRTY_CODE"] == "0" for c in sandbox.calls)
    # an uncommitted code file: refused, and once allowed identified by its content
    (sandbox.path / "src").mkdir()
    (sandbox.path / "src" / "m.py").write_text("x = 1\n")
    code.append("src/m.py")
    assert RA.main(["--only", "big"], registry=reg) == RA.EXIT_DIRTY
    assert RA.main(["--only", "big", "--allow-dirty"], registry=reg) == 0
    first = RA.read_timings()[-1]["code_sha256"]
    (sandbox.path / "src" / "m.py").write_text("x = 2\n")                       # same name, other content
    assert RA.main(["--only", "big", "--allow-dirty"], registry=reg) == 0
    second = RA.read_timings()[-1]["code_sha256"]
    assert len(first) == len(second) == 64 and first != second


def test_code_sha256_identifies_the_content_of_the_code_paths(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "sub").mkdir()
    os.symlink("a.py", tmp_path / "link.py")
    paths = ["a.py", "gone.py", "sub", "link.py"]
    h = RA.code_sha256(paths, tmp_path)
    assert len(h) == 64 and RA.code_sha256([], tmp_path) == ""
    assert RA.code_sha256(list(reversed(paths)) + ["a.py"], tmp_path) == h            # order and repeats do not enter
    seen = {h}
    for change in (lambda: (tmp_path / "a.py").write_text("x = 2\n"),                 # content
                   lambda: (tmp_path / "gone.py").write_text(""),                     # deleted -> empty file
                   lambda: ((tmp_path / "link.py").unlink(), os.symlink("gone.py", tmp_path / "link.py"))):
        change()
        seen.add(RA.code_sha256(paths, tmp_path))
    seen.add(RA.code_sha256(paths[:3], tmp_path))                                    # a path fewer
    assert len(seen) == 5


def test_stage_git_state_inside_and_outside_a_run(sandbox, monkeypatch):
    """stage_git_state: the driver's verdict inside a run (what the timing row says), git_record outside one."""
    for v in (*RA.STAGE_GIT_VARS, "SAGMB_RUN_ID"):
        monkeypatch.delenv(v, raising=False)
    sandbox.git.now = _dirty(HEAD_B, ["src/sagmb/x.py"])
    want = dict(git_head=HEAD_B, dirty_code=True, code_sha256=RA.code_sha256(["src/sagmb/x.py"]), run_id="")
    assert RA.stage_git_state() == want
    assert RA.main(["--only", "decisions"]) == 0
    env = sandbox.calls[-1]["env"]
    for v in (*RA.STAGE_GIT_VARS, "SAGMB_RUN_ID"):
        monkeypatch.setenv(v, env[v])
    sandbox.git.now = (CLEAN, [])                                   # what git says now is not asked
    assert RA.stage_git_state() == dict(git_head=HEAD_B, dirty_code=True, code_sha256=env["SAGMB_GIT_CODE_SHA256"],
                                        run_id=RA.read_timings()[-1]["run_id"])
    monkeypatch.setenv("SAGMB_GIT_DIRTY_CODE", "")
    assert RA.stage_git_state()["dirty_code"] is None
    monkeypatch.setenv("SAGMB_GIT_HEAD", HEAD_A)                    # inherited values never reach a stage
    assert not set(RA.STAGE_GIT_VARS) & set(RA.child_env())


def test_dirty_guard_refuses_heavy_stages(sandbox, monkeypatch, capsys):
    """C3: heavy stages run on committed code only, unless --allow-dirty (or SAGMB_ALLOW_DIRTY=1) is given."""
    reg = (_stage("light"),
           _stage("big", group="simulation", module="sagmb.sim.cond", heavy=True, outputs=("data/x/*.csv",)),
           _stage("big2", group="simulation", module="sagmb.sim.assoc", heavy=True))
    sandbox.git.now = _dirty()
    assert RA.main([], registry=reg) == RA.EXIT_DIRTY                 # before any stage, also the light one
    out = capsys.readouterr().out
    assert "[pipeline] REFUSED: the working tree differs from aaaaaaaaaaaa in 1 file(s)" in out
    assert "src/sagmb/common.py" in out and "--allow-dirty" in out
    assert sandbox.calls == [] and not RA.timings_path().exists()
    assert RA.main(["--dry-run"], registry=reg) == 0
    assert "in 1 file(s) that are neither pipeline records nor stage outputs" in capsys.readouterr().out
    assert RA.main(["--dry-run", "--allow-dirty"], registry=reg) == 0
    assert "heavy stages would run (--allow-dirty)" in capsys.readouterr().out
    # light stages alone run on a dirty tree, and say so in their rows
    assert RA.main(["--only", "light"], registry=reg) == 0
    assert RA.read_timings()[-1]["dirty_code"] == "True" and RA.read_timings()[-1]["allow_dirty"] == "False"
    # the override: run, recorded, exported to the stages, the changed files in run.log
    assert RA.main(["--only", "big", "--allow-dirty"], registry=reg) == 0
    row = RA.read_timings()[-1]
    assert (row["stage"], row["allow_dirty"], row["dirty_code"], row["code_sha256"]) == (
        "big", "True", "True", RA.code_sha256(["src/sagmb/common.py"]))
    assert sandbox.calls[-1]["env"]["SAGMB_ALLOW_DIRTY"] == "1"
    assert "[big] --allow-dirty: the working tree differs" in capsys.readouterr().out
    assert "src/sagmb/common.py" in (RA.logs_root() / row["run_id"] / "run.log").read_text()
    monkeypatch.setenv("SAGMB_ALLOW_DIRTY", "1")
    assert RA.main(["--only", "big"], registry=reg) == 0 and RA.read_timings()[-1]["allow_dirty"] == "True"
    monkeypatch.delenv("SAGMB_ALLOW_DIRTY")
    # files the pipeline writes itself (declared outputs, the requirements lock) are not code
    sandbox.git.now = _dirty(paths=["data/x/r.csv", "requirements-sagmb.lock"])
    sandbox.calls.clear()
    assert RA.main(["--only", "big"], registry=reg) == 0
    row = RA.read_timings()[-1]
    assert (row["dirty_code"], row["code_sha256"], row["allow_dirty"]) == ("False", "", "False")
    assert "SAGMB_ALLOW_DIRTY" not in sandbox.calls[-1]["env"]
    # code changed during the run: the next heavy stage is refused, the first one ran and is recorded
    sandbox.calls.clear()
    sandbox.git.seq = [(CLEAN, [])] * 3 + [_dirty()]                  # start check, environment, big, big2
    assert RA.main(["--only", "big", "big2"], registry=reg) == RA.EXIT_DIRTY
    assert _modules_run(sandbox) == ["sagmb.sim.cond"] and RA.read_timings()[-1]["stage"] == "big"
    assert "[big2] REFUSED: the working tree differs" in capsys.readouterr().out
    # --repeat-check: the repeat run is checked too
    sandbox.calls.clear()
    sandbox.git.seq = [(CLEAN, [])] * 3 + [_dirty()]                  # start check, environment, run 1, run 2
    assert RA.main(["--only", "big", "--repeat-check"], registry=reg) == RA.EXIT_DIRTY
    assert len(sandbox.calls) == 1


def test_code_changes_leave_out_what_a_run_writes():
    """The real registry and paths: tables, records, requirements lock and paper assets are written by runs."""
    changed = ["src/sagmb/common.py", "tests/sagmb/test_x.py", "configs/sagmb/freeze.json", "paper/sagmb/main.tex",
               "data/sagmb/inputs/inputs_manifest.json", "notes.md", "data/sagmb/tables/design_qc.csv",
               "data/sagmb/tables/pipeline_stage_timings.csv", "data/sagmb/tables/pipeline_environment.json",
               "data/sagmb/tables/MANIFEST.sha256", "data/sagmb/tables/analysis_decisions.csv",
               "data/sagmb/tables/new_table.csv", "requirements-sagmb.lock", "paper/sagmb/numbers.tex",
               "paper/sagmb/tables/tab_x.tex", "paper/sagmb/figures/fig1.pdf", "paper/sagmb/references_x.tex"]
    assert RA.code_changes(changed) == changed[:6]
    assert "data/sagmb/tables" in RA.pipeline_written() and "requirements-sagmb.lock" in RA.pipeline_written()
    assert not [p for p in RA.pipeline_written() if p.startswith(("src", "configs", "tests", "/"))]
    assert RA._below("a/b/c.csv", "a/*") and RA._below("a/b/c.csv", "a/b/c.csv") and RA._below("a/b", "a")
    assert not RA._below("a/bc", "a/b") and not RA._below("a", "a/b") and not RA._below("x/a/b", "a/b")


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org",
                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


def test_worktree_changes_and_git_record_in_a_real_repository(tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("git not available")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    repo = tmp_path / "repo"
    for rel, txt in {".gitignore": "ignored.txt\n", "src/sagmb/a.py": "x = 1\n", "src/sagmb/b.py": "y = 2\n",
                     "data/sagmb/tables/t.csv": "a\n1\n", "old name.txt": "o\n"}.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(txt)
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    monkeypatch.setattr(common, "REPO", repo)
    monkeypatch.setattr(common, "TABLES", repo / "data" / "sagmb" / "tables")
    assert RA.worktree_changes() == []
    g = RA.git_record()
    assert len(g["git_head"]) == 40 and (g["dirty"], g["dirty_sha256"], g["dirty_code"], g["code_sha256"]) == (
        False, "", False, "")
    (repo / "data" / "sagmb" / "tables" / "t.csv").write_text("a\n2\n")                 # outputs only
    (repo / "data" / "sagmb" / "tables" / "new.csv").write_text("b\n")
    g = RA.git_record()
    assert g["dirty"] is True and len(g["dirty_sha256"]) == 64 and g["dirty_code"] is False and not g["code_paths"]
    assert g["code_sha256"] == ""
    (repo / "src" / "sagmb" / "a.py").write_text("x = 3\n")                               # code
    (repo / "src" / "sagmb" / "b.py").unlink()
    _git(repo, "mv", "old name.txt", "new name.txt")
    (repo / "src" / "sagmb" / "sub").mkdir()
    (repo / "src" / "sagmb" / "sub" / "new.py").write_text("z = 1\n")
    (repo / "ignored.txt").write_text("i\n")
    assert RA.worktree_changes() == ["data/sagmb/tables/new.csv", "data/sagmb/tables/t.csv", "new name.txt",
                                     "old name.txt", "src/sagmb/a.py", "src/sagmb/b.py", "src/sagmb/sub/new.py"]
    g = RA.git_record()
    assert g["dirty_code"] is True and g["code_paths"] == ["new name.txt", "old name.txt", "src/sagmb/a.py",
                                                           "src/sagmb/b.py", "src/sagmb/sub/new.py"]
    assert g["dirty_sha256"] == common.git_state()["dirty_sha256"]
    assert g["code_sha256"] == RA.code_sha256(g["code_paths"])
    # another edit of the same files: the porcelain digest is unchanged, the code digest is not
    (repo / "src" / "sagmb" / "a.py").write_text("x = 4\n")
    g2 = RA.git_record()
    assert g2["dirty_sha256"] == g["dirty_sha256"] and g2["code_sha256"] != g["code_sha256"]
    plain = tmp_path / "plain"                                                          # not a git checkout
    plain.mkdir()
    monkeypatch.setattr(common, "REPO", plain)
    assert RA.worktree_changes() is None
    assert RA.git_record() == dict(git_head="", dirty=None, dirty_sha256="", dirty_code=None, code_paths=[],
                                   code_sha256="")


# ----------------------------------------------------------------------------- timing table migration (C3)
def _old_rows():
    old = RA.OLD_TIMING_COLUMNS[0]
    a = dict(zip(old, ["20261027_003715_739039", "extract", "full", "0", "2026-10-27T00:50:16", "305.85", "2333.0",
                       "238.39", "35.26", "0", "7.01", "True", "False", "False", "", "506d6d45ce0f",
                       "python -m sagmb.data.extract all", "pipeline/logs/20261027_003715_739039/extract.log"]))
    b = dict(a, stage="toy", commands='python -m x "a, b" && python -m y', post_hoc="ph,1", log="")
    return old, [a, b]


def test_old_timing_table_is_migrated_keeping_its_values(sandbox):
    old, rows = _old_rows()
    assert old == [c for c in RA.TIMING_COLUMNS if c not in RA.GIT_COLUMNS]
    with open(RA.timings_path(), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=old, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    RA._check_timings_header(RA.timings_path())                      # accepted: it will be migrated
    assert RA.main(["--only", "decisions", "--no-record"]) == 0
    assert RA.timings_path().read_text().splitlines()[0] == ",".join(old)     # --no-record: untouched
    assert RA.main(["--only", "decisions"]) == 0
    got = RA.read_timings()
    assert list(got[0]) == RA.TIMING_COLUMNS and len(got) == 3
    for r, want in zip(got, rows):
        assert {c: r[c] for c in old} == want and all(r[c] == "" for c in RA.GIT_COLUMNS)
    assert got[2]["stage"] == "decisions" and got[2]["dirty_code"] == "False" and got[2]["git_head"] == HEAD_A[:12]
    assert RA.main(["--only", "decisions"]) == 0 and len(RA.read_timings()) == 4     # current header: appended
    other = RA.timings_path().with_name("other.csv")
    other.write_text("stage,wall\nx,1\n")
    with pytest.raises(RA.PipelineError, match="columns"):
        RA.append_timings([{}], other)
    assert other.read_text() == "stage,wall\nx,1\n"


def test_committed_timing_table_is_accepted():
    """The committed table predates the git-state columns: a recorded run migrates it instead of refusing it."""
    p = common.TABLES / "pipeline_stage_timings.csv"
    if not p.exists():
        pytest.skip("no committed timing table")
    with open(p, newline="") as fh:
        header = next(csv.reader(fh))
    assert header == RA.TIMING_COLUMNS or header in RA.OLD_TIMING_COLUMNS


# ----------------------------------------------------------------------------- stage arguments
def test_stage_args_reach_the_stage_commands(sandbox, capsys):
    reg = (_stage("light"),
           Stage("pt", (("sagmb.leadlag.pseudotime", "all"),), "data", tables_only=True,
                 tables_commands=(("sagmb.leadlag.pseudotime", "tables"),), status=IMPLEMENTED))
    argv = ["--stage-args", "pt=--restart-halves", "--stage-args", "pt=--halves 4"]
    assert RA.main(argv, registry=reg) == 0
    assert [c["argv"][2:] for c in sandbox.calls] == [
        ["sagmb.decisions", "light"], ["sagmb.leadlag.pseudotime", "all", "--restart-halves", "--halves", "4"]]
    assert RA.read_timings()[-1]["commands"] == "python -m sagmb.leadlag.pseudotime all --restart-halves --halves 4"
    assert reg[1].commands == (("sagmb.leadlag.pseudotime", "all"),)       # the registry is not changed
    assert RA.main(["--dry-run", "--tables-only", "--only", "pt", "--stage-args", "pt=--restart-halves"],
                   registry=reg) == 0
    assert "python -m sagmb.leadlag.pseudotime tables --restart-halves" in capsys.readouterr().out
    sandbox.calls.clear()
    for spec, word in (("pt", "expected STAGE=ARGS"), ("pt=", "expected STAGE=ARGS"), ("=--x", "expected"),
                       ("nope=--x", "unknown stage 'nope'"), ("light=--x", "stage light is not selected"),
                       ("pt=--force-busy", "--force-busy is an option of reproduce_all"),
                       ("pt=--wait-busy=5", "is an option of reproduce_all"), ("pt='open", "--stage-args"),
                       # abbreviations that the stage's argparse would expand to an option of the pipeline
                       ("pt=--force", "--force (which the stage reads as --force-busy) is an option of reproduce_all"),
                       ("pt=--wait 5", "--wait (which the stage reads as --wait-busy)"),
                       ("pt=--force-b", "reads as --force-busy"), ("pt=--w=5", "reads as --wait-busy")):
        assert RA.main(["--only", "pt", "--stage-args", spec], registry=reg) == RA.EXIT_USAGE, spec
        assert word in capsys.readouterr().err, spec
    assert sandbox.calls == []


def test_stage_owned_option_follows_the_stage_parser():
    """An abbreviation is refused unless the stage has an option of exactly that name (argparse's exact match)."""
    pt, ex, mg = (RA.module_options(f"sagmb.{m}") for m in ("leadlag.pseudotime", "data.extract", "data.marginals"))
    assert {"--restart-halves", "--force-busy", "--wait-busy"} <= pt and "--force" not in pt
    assert {"--force", "--force-busy"} <= ex and "--force" not in mg
    assert RA.module_options("sagmb.no_such_module") == frozenset()
    assert [RA.stage_owned_option(t, pt) for t in ("--force", "--wait=3", "--force-busy", "--restart-halves", "--",
                                                   "-f", "4", "--forced")] == [
        "--force-busy", "--wait-busy", "--force-busy", "", "", "", "", ""]
    assert RA.stage_owned_option("--force", ex) == "" and RA.stage_owned_option("--force", mg) == "--force-busy"
    assert RA.stage_owned_option("--force", frozenset()) == "--force-busy"       # module source not found


def test_s1_rerun_command_path(sandbox, capsys):
    """The S1 rerun after G1: the four S1 stages in order, pseudotime told to discard stale half-samples."""
    argv = ["--dry-run", "--only", "extract", "marginals", "pseudotime", "g1_summary", "--wait-busy", "600",
            "--stage-args", "pseudotime=--restart-halves"]
    assert RA.main(argv) == 0
    out = capsys.readouterr().out
    pos = [out.index(f"== {n} [") for n in ("extract", "marginals", "pseudotime", "g1_summary")]
    assert pos == sorted(pos) and "PLANNED" not in out
    for cmd in ("python -m sagmb.data.extract all", "python -m sagmb.data.marginals all",
                "python -m sagmb.leadlag.pseudotime all --restart-halves", "python -m sagmb.data.marginals tables"):
        assert f"    {cmd}\n" in out, cmd
    assert "no uncommitted code -> heavy stages would run" in out
    # extract has its own --force (re-extract complete layers); marginals would read --force as --force-busy
    assert RA.main(["--dry-run", "--only", "extract", "--stage-args", "extract=--force"]) == 0
    assert "    python -m sagmb.data.extract all --force\n" in capsys.readouterr().out
    assert RA.main(["--dry-run", "--only", "marginals", "--stage-args", "marginals=--force"]) == RA.EXIT_USAGE
    assert "which the stage reads as --force-busy" in capsys.readouterr().err


def test_pin_inputs_stage_runs_under_the_guards(sandbox, capsys):
    """Full path: copy, then write with the run of shared.s1_reference_run, after the load guard and on committed code
    only, the wait passed on to copy (which checks the guard again before each copy); a refused copy stops the stage
    before write.  Tables-only path: the check alone, light, also on a dirty tree."""
    write = ["sagmb.data.pinning", "write", "--expect-run", "20261027_120053_112085"]
    assert RA.main(["--only", "pin_inputs", "--wait-busy", "30"]) == 0
    assert [c["argv"][2:] for c in sandbox.calls] == [["sagmb.data.pinning", "copy"], write]
    assert all(c["env"]["SAGMB_WAIT_BUSY"] == "30" for c in sandbox.calls)
    row = RA.read_timings()[-1]
    assert (row["stage"], row["mode"], row["heavy"], row["dirty_code"]) == ("pin_inputs", "full", "True", "False")
    assert row["commands"] == ("python -m sagmb.data.pinning copy && "
                               "python -m sagmb.data.pinning write --expect-run 20261027_120053_112085")
    sandbox.calls.clear()
    sandbox.status.seq = [BUSY]
    assert RA.main(["--only", "pin_inputs", "--no-record"]) == RA.EXIT_BUSY and sandbox.calls == []
    sandbox.exit_codes["sagmb.data.pinning"] = 1                   # copy refuses (another extract, F1 written, ...)
    assert RA.main(["--only", "pin_inputs", "--no-record"]) == RA.EXIT_FAIL
    assert [c["argv"][2:] for c in sandbox.calls] == [["sagmb.data.pinning", "copy"]]
    del sandbox.exit_codes["sagmb.data.pinning"]
    sandbox.calls.clear()
    sandbox.git.now = _dirty(paths=["src/sagmb/data/pinning.py"])
    assert RA.main(["--only", "pin_inputs", "--no-record"]) == RA.EXIT_DIRTY and sandbox.calls == []
    assert "src/sagmb/data/pinning.py" in capsys.readouterr().out
    sandbox.status.calls = 0
    assert RA.main(["--tables-only", "--only", "pin_inputs", "--no-record"]) == 0
    assert [c["argv"][2:] for c in sandbox.calls] == [["sagmb.data.pinning", "check"]] and sandbox.status.calls == 0
    # the registry names the run: --stage-args cannot replace it, since copy, which has no such option, gets it too
    sandbox.git.now = (CLEAN, [])
    assert RA.main(["--dry-run", "--only", "pin_inputs", "--stage-args", "pin_inputs=--expect-run r1"]) == 0
    out = capsys.readouterr().out
    assert "    python -m sagmb.data.pinning copy --expect-run r1\n" in out
    assert RA.main(["--only", "pin_inputs", "--stage-args", "pin_inputs=--force"]) == RA.EXIT_USAGE
    assert "--force (which the stage reads as --force-busy)" in capsys.readouterr().err


def test_pin_inputs_runs_check_only_once_f1_is_written(sandbox, monkeypatch, capsys):
    """frozen_after F1: once F1 is written copy and write refuse to overwrite the pins (exit 1, which stopped every run
    at the stage), so every run of pin_inputs takes the light check, on the full path too (no load guard, also on a
    dirty tree), and the run goes on past the stage; the dry run, a repeat check and the timing row see the check,
    while the registry and --list keep copy and write.  On the full path a freeze file that cannot be read refuses a
    selection that holds the stage before anything runs (exit 2); the tables-only path (check anyway) reads none."""
    pin = ST.by_name()["pin_inputs"]
    assert RA.frozen_view(pin) is pin                                 # before F1: copy and write, heavy
    _write_f1(monkeypatch)
    check = ["sagmb.data.pinning", "check"]
    sandbox.git.now = _dirty(paths=["src/sagmb/data/pinning.py"])
    sandbox.status.seq = [BUSY] * 5
    assert RA.main(["--only", "pin_inputs", "paper_assets", "--no-record"]) == 0
    assert [c["argv"][2:] for c in sandbox.calls] == [check, ["sagmb.make_paper_assets", "all"]]
    assert sandbox.status.calls == 0
    sandbox.calls.clear()
    assert RA.main(["--only", "pin_inputs", "--repeat-check", "--no-record"]) == 0
    assert [c["argv"][2:] for c in sandbox.calls] == [check, check]
    sandbox.status.seq = []
    assert RA.main(["--only", "pin_inputs"]) == 0
    row = RA.read_timings()[-1]
    assert (row["stage"], row["mode"], row["heavy"], row["dirty_code"], row["allow_dirty"], row["commands"]) == (
        "pin_inputs", "full", "False", "True", "False", "python -m sagmb.data.pinning check")
    capsys.readouterr()
    assert RA.main(["--dry-run", "--only", "pin_inputs"]) == 0
    out = capsys.readouterr().out
    assert ("== pin_inputs [data; implemented; light; freeze -; tables-only yes]\n"
            "    python -m sagmb.data.pinning check\n"
            "    # freeze F1 is written: the stage's outputs are frozen, so the run takes its tables commands (light)\n"
            ) in out
    assert "python -m sagmb.data.pinning copy" not in out and "machine now" not in out and "would refuse" not in out
    assert RA.main(["--dry-run", "--tables-only", "--only", "pin_inputs"]) == 0
    out = capsys.readouterr().out
    assert "    python -m sagmb.data.pinning check\n" in out and "outputs are frozen" not in out
    assert RA.main(["--list"]) == 0
    assert (f"python -m sagmb.data.pinning copy && python -m sagmb.data.pinning write --expect-run "
            f"{ST.S1_REFERENCE_RUN}") in capsys.readouterr().out
    assert ST.by_name()["pin_inputs"] == pin and pin.heavy                 # the registry is not changed
    sandbox.calls.clear()
    for unreadable in (b"{not json", json.dumps({"F1": {"hash": "f" * 64, "date": "2026-10-27"}}).encode("utf-16")):
        common.FREEZE_FILE.write_bytes(unreadable)
        for argv in (["--only", "pin_inputs", "--no-record"], ["--dry-run", "--only", "pin_inputs"]):
            assert RA.main(argv) == RA.EXIT_USAGE, argv
            err = capsys.readouterr().err
            assert "pin_inputs: cannot tell whether freeze F1 is written: cannot read freeze.json: " in err, argv
            assert str(sandbox.path) not in err, argv                    # the file's name, not its path
    assert sandbox.calls == []
    assert RA.main(["--tables-only", "--only", "pin_inputs", "--no-record"]) == 0
    assert RA.main(["--only", "decisions", "--no-record"]) == 0         # a selection without the stage reads no freeze
    n = len(ST.by_name()["decisions"].commands)
    assert _modules_run(sandbox) == ["sagmb.data.pinning"] + ["sagmb.decisions"] * n


def test_frozen_view_takes_the_tables_commands_once_its_freeze_is_written(tmp_log, monkeypatch):
    """A stage frozen after L is itself until L is written, then a copy with its tables commands as the commands of
    both paths, light, every other field kept; a stage frozen after F2, or not frozen, stays itself at F1, and so does
    every stage of a tables-only run, which takes the tables commands anyway."""
    tc = (("sagmb.x", "check"),)
    st = _stage("a", group="data", heavy=True, tables_only=True, tables_commands=tc, frozen_after="F1",
                outputs=("{TABLES}/a.csv",))
    later = _stage("b", group="data", heavy=True, tables_only=True, tables_commands=tc, frozen_after="F2")
    plain = _stage("c", heavy=True)
    assert [RA.frozen_view(s) is s for s in (st, later, plain)] == [True] * 3
    assert not any(RA.stage_frozen(s) for s in (st, later, plain))
    _write_f1(monkeypatch)
    v = RA.frozen_view(st)
    assert RA.stage_frozen(st) and not RA.stage_frozen(later) and not RA.stage_frozen(plain)
    assert (v.commands_for(False), v.commands_for(True), v.heavy_for(False), v.heavy_for(True)) == (tc, tc, False,
                                                                                                    False)
    assert (v.name, v.group, v.outputs, v.tables_commands, v.tables_only, v.frozen_after, v.status) == (
        "a", "data", ("{TABLES}/a.csv",), tc, True, "F1", IMPLEMENTED)
    assert st.commands == (("sagmb.decisions", "a"),) and st.heavy                  # the stage itself is not changed
    assert RA.frozen_view(later) is later and RA.frozen_view(plain) is plain and RA.frozen_view(st, True) is st
    assert RA.with_stage_args(v, ("--x",)).commands_for(False) == (("sagmb.x", "check", "--x"),)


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
    assert [(r["output"], r["identity"], r["identical"]) for r in rows] == [
        (str(common.TABLES / "result.csv"), "sha256", "True")]
    assert "1 file(s) identical" in capsys.readouterr().out
    assert not RA.run_specific(common.TABLES / "result.csv") and RA.run_specific(RA.timings_path())


def _h5(path, variant):
    """The same CSR content and attributes written two ways: (a) lzf, large chunks, natural order; (b) gzip,
    small chunks, reverse creation order, a dataset grown and truncated (resume history), attributes reordered."""
    import h5py
    import numpy as np
    arrays = {"indptr": np.array([0, 2, 3], dtype=np.int64), "indices": np.array([0, 4, 1], dtype=np.int32),
              "data": np.array([5, 1, 2], dtype=np.int32)}
    attrs = {"shape": (2, 5), "layer": "decontx", "complete": True, "content_sha256": "c" * 64}
    with h5py.File(path, "w") as h:
        if variant == "a":
            for k, v in arrays.items():
                h.create_dataset(k, data=v, chunks=(2,), maxshape=(None,), compression="lzf")
            for k, v in attrs.items():
                h.attrs[k] = v
        else:
            for k in reversed(list(arrays)):
                v = arrays[k]
                ds = h.create_dataset(k, shape=(len(v) + 7,), maxshape=(None,), dtype=v.dtype, chunks=(1,),
                                      compression="gzip", compression_opts=9)
                ds[:] = np.arange(len(v) + 7, dtype=v.dtype)
                ds.resize((len(v),))
                ds[:] = v
            for k in reversed(list(attrs)):
                h.attrs[k] = attrs[k]
        g = h.create_group("meta")
        g.create_dataset("labels", data=np.array(["B cell", "plasma cell"], dtype=object),
                         dtype=h5py.string_dtype())
        g.create_dataset("n", data=np.int64(7))
        g.attrs["axes"] = "blocks"
        g.attrs["none"] = h5py.Empty("f8")
    return path


def test_h5_content_hash_ignores_layout_and_sees_content(tmp_path):
    import h5py
    a, b = _h5(tmp_path / "a.h5", "a"), _h5(tmp_path / "b.h5", "b")
    assert a.read_bytes() != b.read_bytes()
    assert RA.h5_content_sha256(a) == RA.h5_content_sha256(b) == RA.h5_content_sha256(a)
    txt = tmp_path / "x.txt"
    txt.write_text("x\n")
    assert RA.file_identity(a) == RA.h5_content_sha256(a) and RA.file_identity(txt) == common.sha256_file(txt)
    ref = RA.h5_content_sha256(a)

    def changed(edit):
        p = tmp_path / "c.h5"
        _h5(p, "b")
        with h5py.File(p, "r+") as h:
            edit(h)
        return RA.h5_content_sha256(p)
    assert changed(lambda h: h["data"].__setitem__(0, 6)) != ref                     # a value
    assert changed(lambda h: h.attrs.__setitem__("complete", False)) != ref          # an attribute
    assert changed(lambda h: h["meta"].attrs.__setitem__("axes", "genes")) != ref    # a group attribute
    assert changed(lambda h: h.create_dataset("extra", data=[1])) != ref             # a dataset
    assert changed(lambda h: h["data"].resize((2,))) != ref                         # a shape

    def as_int64(h):
        v = h["data"][:]
        del h["data"]
        h.create_dataset("data", data=v.astype("int64"))
    assert changed(as_int64) != ref                                                  # a dtype
    bad = tmp_path / "bad.h5"
    bad.write_text("not hdf5\n")
    with pytest.raises(OSError):
        RA.h5_content_sha256(bad)
    assert RA.file_identity(bad).startswith("unreadable (")


def test_repeat_check_compares_hdf5_outputs_by_content(sandbox, tmp_path, monkeypatch, capsys):
    """C6: the bytes of a count file depend on --target-nnz and the resume history, its content does not."""
    out = tmp_path / "res"
    n = []

    def writes_h5(argv, log, env, cwd):
        n.append(1)
        out.mkdir(exist_ok=True)
        _h5(out / "counts_decontx.h5", "a" if len(n) == 1 else "b")
        (out / "._counts_decontx.h5").write_bytes(os.urandom(64))      # AppleDouble debris, new bytes each run
        return dict(exit_code=0, wall_s=0.0, peak_rss_mib=1.0, cpu_user_s=0.0, cpu_sys_s=0.0)
    monkeypatch.setattr(RA, "run_command", writes_h5)
    reg = (_stage("toy", outputs=(str(out / "*.h5"), str(out))),)
    assert RA.main(["--repeat-check"], registry=reg) == 0
    assert "1 file(s) identical (1 HDF5 by content)" in capsys.readouterr().out
    rows = list(csv.DictReader(open(RA.logs_root() / RA.read_timings()[0]["run_id"] / "repeat_check.csv")))
    assert [(r["output"], r["identity"], r["identical"]) for r in rows] == [
        (str(out / "counts_decontx.h5"), "h5_content", "True")]
    assert rows[0]["sha256_run1"] == RA.h5_content_sha256(out / "counts_decontx.h5")

    def writes_garbage(argv, log, env, cwd):
        out.mkdir(exist_ok=True)
        (out / "counts_decontx.h5").write_text("not hdf5\n")
        return dict(exit_code=0, wall_s=0.0, peak_rss_mib=1.0, cpu_user_s=0.0, cpu_sys_s=0.0)
    monkeypatch.setattr(RA, "run_command", writes_garbage)
    assert RA.main(["--repeat-check", "--no-record"], registry=reg) == RA.EXIT_FAIL      # unreadable: never equal
    assert "OUTPUTS DIFFER" in capsys.readouterr().out


def test_junk_files_are_never_hashed_or_listed(sandbox, tmp_path):
    """C7: AppleDouble files ('._*') sit next to every file on the exFAT extract drive."""
    out = tmp_path / "res"
    (out / "sub").mkdir(parents=True)
    (out / "t.csv").write_text("x\n")
    for junk in ("._t.csv", ".DS_Store", "sub/._u.parquet", "._counts.h5", "Thumbs.db"):
        (out / junk).write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00")
    h = RA.output_hashes(_stage("toy", outputs=(str(out), str(out / "*.csv"), str(out / "*.h5"))))
    assert h == {str(out / "t.csv"): common.sha256_file(out / "t.csv"), str(out / "*.h5"): "missing"}
    t = _tree(tmp_path)
    (t.tables / "._a.csv").write_bytes(b"\x00\x05\x16\x07")
    (t.configs / "._freeze.json").write_bytes(b"\x00\x05\x16\x07")
    assert [p.relative_to(t.root).as_posix() for p in RA.manifest_files(**t.kw)] == COVERED
    d = tmp_path / "pkg"
    d.mkdir()
    (d / "mod.py").write_text("import numpy\n")
    (d / "._mod.py").write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X")         # not Python source
    assert RA._source_files([d]) == [d / "mod.py"] and RA.imported_modules([d]) == {"numpy"}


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
    (d / "helpers").mkdir()                                 # a sibling package, as tests/sagmb/sim_arithmetic
    (d / "helpers" / "__init__.py").write_text("")
    (d / "helpers" / "h.py").write_text("x = 1\n")
    (d / "use.py").write_text("from helpers import h\n")
    assert RA.imported_modules([d]) == {"numpy", "pandas", "helper", "helpers", "notapkg_zz9"}
    dists, missing = RA.imported_distributions([d])
    assert "numpy" in dists and "pandas" in dists and missing == ["notapkg_zz9"]
    assert not {"helper", "helpers"} & set(dists)           # local: neither looked up nor reported missing
    assert RA.module_distributions("numpy") == ["numpy"]                    # no top_level.txt in conda builds
    assert RA.module_distributions("notapkg_zz9") == []


# Every test that writes a lock takes tmp_log, so that the freeze file it reads is an empty temporary one: once the
# real configs/sagmb/freeze.json records F1, a test that overwrites its own lock would be refused (the lock is frozen)
PIN = RA.PINNED["memento-de"]
MEMENTO_COMMENT = f"# memento-de (cond.memento): wheel memento_de-0.1.3-py3-none-any.whl sha256={PIN['sha256']}"
WHEEL_URL = "https://files.example.org/memento_de-0.1.3-py3-none-any.whl"
# the runtime dependencies that memento-de 0.1.3 declares (Requires-Dist: anndata>=0.8, the others unversioned)
MEMENTO_DEPENDS = {"anndata", "joblib", "numpy", "pandas", "scikit-learn", "scipy", "statsmodels"}
DEPENDENCY_COMMENT = "  # declared dependency of memento-de"


def _memento(monkeypatch, version="0.1.3", direct_url=None, installed=True, requires=None, others=None):
    """importlib.metadata sees this memento-de: ``direct_url`` is the content of its dist-info's direct_url.json (a
    dict, a raw string, or None for an install that leaves none, from an index), ``requires`` its Requires-Dist
    entries (None: it declares none).  ``others`` = {name: version, or None for not installed} fakes further
    distributions, each declaring one that is not installed (a check past the first level would refuse); every
    other distribution is the installed one."""
    text = json.dumps(direct_url) if isinstance(direct_url, dict) else direct_url
    fake = SimpleNamespace(version=version, metadata={"Name": "memento-de"}, requires=requires,
                           read_text=lambda name: text if name == "direct_url.json" else None)
    others = {RA._canonical(n): (n, v) for n, v in (others or {}).items()}

    def distribution(name):
        c = RA._canonical(name)
        if c == "memento-de" and installed:
            return fake
        if c == "memento-de" or (c in others and others[c][1] is None):
            raise RA.md.PackageNotFoundError(name)
        if c in others:
            n, v = others[c]
            return SimpleNamespace(version=v, metadata={"Name": n}, requires=["second-level-zz9"],
                                   read_text=lambda name: None)
        return REAL_DISTRIBUTION(name)
    monkeypatch.setattr(RA.md, "distribution", distribution)


def test_requirements_lock_pins_imported_distributions(tmp_path, tmp_log):
    """The lock of this environment: one ``name==version`` line per distribution, sorted by name, memento-de
    (pinned whether or not a module imports it) among them after the comment that records its wheel and SHA-256,
    and every runtime dependency that memento-de declares once, at its installed version, with the dependency
    comment unless a module imports it."""
    assert RA.pinned_problems() == []                       # memento-de installed as pinned (README, Environment)
    deps, probs = RA.declared_dependencies()
    assert probs == [] and {RA._canonical(d) for d in deps} == MEMENTO_DEPENDS
    p = RA.write_requirements(tmp_path / "requirements-sagmb.lock")
    text = p.read_text()
    lines = text.splitlines()
    pins = [ln for ln in lines if ln and not ln.startswith("#")]
    assert pins and all(ln.count("==") == 1 for ln in pins)
    names = [ln.split("==")[0] for ln in pins]
    assert {"numpy", "pandas", "pytest", "memento-de"} <= {n.lower() for n in names}
    assert names == sorted(names, key=str.lower) and len(set(names)) == len(names)
    # every import of this tree is a local module or package (tests/sagmb/sim_arithmetic) or an installed distribution
    assert RA.imported_distributions()[1] == [] and "no installed distribution found" not in text
    assert lines[lines.index("memento-de==0.1.3") - 1] == MEMENTO_COMMENT
    assert [ln for ln in lines if "sha256=" in ln] == [MEMENTO_COMMENT]
    scanned = {RA._canonical(d) for d in RA.imported_distributions()[0]}
    for d, (v, by) in deps.items():                         # the line of the scan, or one with the comment
        assert by == ["memento-de"] and v == RA.md.version(d)
        assert [ln for ln in pins if RA._canonical(ln.split("==")[0]) == RA._canonical(d)] == [
            f"{d}=={v}" + ("" if RA._canonical(d) in scanned else DEPENDENCY_COMMENT)]
    assert {RA._canonical(n) for n, ln in zip(names, pins) if "#" in ln} == MEMENTO_DEPENDS - scanned
    assert "--hash" not in text and "file:" not in text     # pip would require a hash on every line; no URL
    for private in {sys.prefix, os.path.expanduser("~"), str(common.REPO)}:     # committed file: no local path
        assert private not in text, private
    assert RA.write_requirements(tmp_path / "again.lock").read_text() == text          # deterministic
    assert RA.requirements_path() == common.REPO / "requirements-sagmb.lock"


def test_pinned_memento_is_the_wheel_that_cond_memento_requires():
    """The version and wheel SHA-256 (the digest PyPI publishes) that cond.memento requires the lock to pin and the
    author_decision row memento_install to record."""
    assert RA.PINNED == {"memento-de": dict(version="0.1.3", wheel="memento_de-0.1.3-py3-none-any.whl",
                                            sha256="418c13d9607a4ab91e522fa16386fcbee176945050dfac4532c2c591ba9506a2",
                                            key="cond.memento")}
    for name, p in RA.PINNED.items():
        dist, version = p["wheel"].split("-")[:2]           # wheel file name: <name>-<version>-<tags>.whl
        assert p["wheel"].endswith(".whl") and RA._canonical(dist) == RA._canonical(name)
        assert version == p["version"]
        assert len(p["sha256"]) == 64 and set(p["sha256"]) <= set("0123456789abcdef")
        assert p["key"].split(".")[0] in common.FREEZE_SECTIONS["F1"]


def test_requirements_lock_pins_memento_with_its_wheel_hash(tmp_path, monkeypatch, tmp_log):
    """No module imports memento: 'memento-de==0.1.3' follows the comment with its wheel and SHA-256, for an
    install from that wheel and for one from an index (no direct_url.json).  Once a module imports memento, the
    pinned entry replaces the imported one."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "mod.py").write_text("import json\n")
    lock = tmp_path / "requirements-sagmb.lock"
    wheel = {"url": WHEEL_URL, "archive_info": {"hash": f"sha256={PIN['sha256']}",
                                                "hashes": {"sha256": PIN["sha256"]}}}       # as pip 25.3 writes it
    for direct_url in (wheel, None):
        _memento(monkeypatch, direct_url=direct_url)
        assert RA.pinned_problems() == []
        lines = RA.write_requirements(lock, roots=[pkg]).read_text().splitlines()
        assert lines[-2:] == [MEMENTO_COMMENT, "memento-de==0.1.3"]
        assert [ln for ln in lines if not ln.startswith("#")] == ["memento-de==0.1.3"]
        assert not [ln for ln in lines if "--hash" in ln or "example.org" in ln or "file:" in ln]
    (pkg / "sim.py").write_text("import memento\n")
    monkeypatch.setattr(RA, "_packages_distributions", lambda: {"memento": ["memento_de"]})   # a non-normal spelling
    assert RA.imported_distributions([pkg])[0] == {"memento_de": "0.1.3"}
    lines = RA.write_requirements(lock, roots=[pkg]).read_text().splitlines()
    assert lines[-2:] == [MEMENTO_COMMENT, "memento-de==0.1.3"]
    assert [ln for ln in lines if not ln.startswith("#")] == ["memento-de==0.1.3"]


def test_requirements_lock_pins_the_runtime_dependencies_that_memento_declares(tmp_path, monkeypatch, tmp_log):
    """memento-de's declared dependencies at their installed versions, first level only: a line with the dependency
    comment for each that the scan does not pin, none for one that it pins (also under another spelling).  An entry
    that needs an extra or whose marker is false here is skipped (neither is installed), one whose marker holds is
    kept; an installed pre-release satisfies the specifier, as in pip check."""
    requires = ["anndata>=0.8", "joblib", "numpy", "pandas", "scikit-learn", "scipy",
                'statsmodels; python_version >= "3.8"', 'pytest-zz9; extra == "test"', 'dask-zz9; python_version < "3"']
    _memento(monkeypatch, requires=requires,
             others={"anndata": "0.12.0rc1", "joblib": "1.5.3", "numpy": "1.26.4", "pandas": "2.3.3",
                     "scikit-learn": "1.7.2", "scipy": "1.15.2", "statsmodels": "0.14.6", "pytest-zz9": None,
                     "dask-zz9": None})
    scan = {m: [m] for m in ("anndata", "numpy", "pandas", "scipy")}       # module -> distributions providing it
    monkeypatch.setattr(RA, "_packages_distributions", lambda: scan)
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "mod.py").write_text("import anndata, numpy, pandas, scipy\n")
    deps, probs = RA.declared_dependencies()
    assert probs == [] and list(deps) == ["anndata", "joblib", "numpy", "pandas", "scikit-learn", "scipy",
                                          "statsmodels"]
    assert deps["joblib"] == ("1.5.3", ["memento-de"]) and deps["anndata"] == ("0.12.0rc1", ["memento-de"])
    lock = tmp_path / "requirements-sagmb.lock"
    lines = RA.write_requirements(lock, roots=[pkg]).read_text().splitlines()
    assert [ln for ln in lines if not ln.startswith("#")] == [
        "anndata==0.12.0rc1", "joblib==1.5.3" + DEPENDENCY_COMMENT, "memento-de==0.1.3", "numpy==1.26.4",
        "pandas==2.3.3", "scikit-learn==1.7.2" + DEPENDENCY_COMMENT, "scipy==1.15.2",
        "statsmodels==0.14.6" + DEPENDENCY_COMMENT]
    assert not [ln for ln in lines if "zz9" in ln]
    (pkg / "fit.py").write_text("import sklearn\n")
    scan["sklearn"] = ["Scikit_Learn"]                                     # the scan now pins it, spelled otherwise
    lines = RA.write_requirements(lock, roots=[pkg]).read_text().splitlines()
    assert [ln for ln in lines if ln.lower().startswith("scikit")] == ["Scikit_Learn==1.7.2"]


def _refused(tmp_path, monkeypatch, capsys, reason) -> str:
    """write_requirements refuses with ``reason``: nothing is written and an earlier lock is kept; the CLI exits 2
    with the reason.  Returns the message of the PipelineError."""
    lock = tmp_path / "requirements-sagmb.lock"
    lock.write_text("earlier lock\n")
    with pytest.raises(RA.PipelineError, match=re.escape(reason)) as e:
        RA.write_requirements(lock, roots=[tmp_path])
    assert lock.read_text() == "earlier lock\n" and [f.name for f in tmp_path.iterdir()] == [lock.name]
    monkeypatch.setattr(common, "REPO", tmp_path)          # the CLI writes requirements_path(), this lock
    assert RA.main(["--write-requirements"]) == RA.EXIT_USAGE
    err = capsys.readouterr().err
    assert err.startswith("reproduce_all: requirements lock not written: ") and reason in err
    assert lock.read_text() == "earlier lock\n"
    return str(e.value)


OTHER = "0" * 64


@pytest.mark.parametrize("memento, reason", [
    (dict(installed=False), "memento-de is not installed"),
    (dict(version="0.1.4"), "memento-de 0.1.4 is installed"),
    (dict(direct_url={"url": WHEEL_URL, "archive_info": {"hashes": {"sha256": OTHER}}}),
     f"memento-de was installed from an archive with sha256 {OTHER}"),
    (dict(direct_url={"url": WHEEL_URL, "archive_info": {"hash": f"sha256={OTHER}"}}),         # the older field
     f"memento-de was installed from an archive with sha256 {OTHER}"),
    (dict(direct_url={"url": WHEEL_URL, "archive_info": {"hash": f"sha256={PIN['sha256']}",
                                                         "hashes": {"sha256": OTHER}}}),       # one of two differs
     f"memento-de was installed from an archive with sha256 {OTHER};"),
    (dict(direct_url={"url": WHEEL_URL, "archive_info": {}}), "records no sha256 of its archive"),
    (dict(direct_url={"url": WHEEL_URL, "archive_info": {"hash": "md5=" + "0" * 32, "hashes": {"md5": "0" * 32}}}),
     "records no sha256 of its archive"),                   # pip's record of a URL with an '#md5=' fragment
    (dict(direct_url={"url": "file:///src/memento", "dir_info": {"editable": True}}),
     "memento-de was not installed from an archive"),
    (dict(direct_url="{not json"), "the direct_url.json of memento-de cannot be read"),
], ids=["not_installed", "other_version", "other_hash", "other_legacy_hash", "pinned_and_other_hash", "no_sha256",
        "md5_only", "not_an_archive", "unreadable"])
def test_requirements_lock_refuses_a_memento_other_than_the_pinned_one(tmp_path, monkeypatch, capsys, tmp_log, memento,
                                                                       reason):
    """Nothing is written and an earlier lock is kept; the CLI exits 2 with the reason; no recorded URL is quoted."""
    _memento(monkeypatch, **memento)
    msg = _refused(tmp_path, monkeypatch, capsys, reason)
    assert msg.endswith(f"the lock pins memento-de 0.1.3 (wheel memento_de-0.1.3-py3-none-any.whl, sha256 "
                        f"{PIN['sha256']}) for cond.memento")
    assert "example.org" not in msg and "file:" not in msg


@pytest.mark.parametrize("requires, others, reason", [
    (["anndata>=0.8", "joblib"], {"anndata": "0.11.4", "joblib": None},
     "joblib is not installed; memento-de 0.1.3 declares joblib"),
    (["anndata>=0.8", "joblib"], {"anndata": "0.7.8", "joblib": "1.5.3"},
     "anndata 0.7.8 is installed; memento-de 0.1.3 declares anndata>=0.8"),
    (["anndata>=0.8"], {"anndata": "unknown"},                                # not a PEP 440 version
     "anndata unknown is installed; memento-de 0.1.3 declares anndata>=0.8"),
    (["anndata>=0.8", "joblib (>=1"], {"anndata": "0.11.4"},
     "memento-de 0.1.3 declares a dependency that cannot be parsed: 'joblib (>=1'"),
], ids=["missing", "unsatisfied", "not_a_version", "unparseable"])
def test_requirements_lock_refuses_a_declared_dependency_that_is_missing_or_unsatisfied(tmp_path, monkeypatch,
                                                                                        capsys, tmp_log, requires,
                                                                                        others, reason):
    """A runtime dependency that memento-de declares is not installed, or its installed version does not satisfy
    the declared specifier: refused as a memento-de other than the pinned one is."""
    _memento(monkeypatch, requires=requires, others=others)
    _refused(tmp_path, monkeypatch, capsys, reason)


# ----------------------------------------------------------------------------- the lock after F1 (cond.memento)
F1_DAY = "2026-10-27"                                   # the date of the freeze that _write_f1 writes
LOCK_ROWS = [dict(id="lock_rewrite", date="2026-10-28", status="module_design", item="a module imports x", note=""),
             dict(id="lock_freeze_day", date=F1_DAY, status="author_decision", item="on the freeze day", note=""),
             dict(id="lock_before", date="2026-10-26", status="author_decision", item="before the freeze", note=""),
             dict(id="lock_old", date="2026-10-29", status="superseded", item="no longer in force", note="")]


def _lock_world(tmp_path, monkeypatch, freeze=True):
    """memento-de 0.1.3 installed as pinned (fake: no direct_url.json, no dependencies), a source tree that imports
    json only, the CLI's lock at ``tmp_path/repo/requirements-sagmb.lock``, the rows ``LOCK_ROWS`` in tmp_log's
    decision log and, with ``freeze``, F1 written on F1_DAY (``_write_f1``).  Returns the lock path and the source
    roots that the CLI scans."""
    _memento(monkeypatch)
    src = tmp_path / "src"
    (src / "sagmb").mkdir(parents=True)
    (src / "sagmb" / "mod.py").write_text("import json\n")
    (tmp_path / "repo").mkdir()
    monkeypatch.setattr(RA, "SRC", src)
    monkeypatch.setattr(common, "REPO", tmp_path / "repo")
    if freeze:
        _write_f1(monkeypatch)
    decisions.write_module_rows("t2", LOCK_ROWS)
    return RA.requirements_path(), [src / "sagmb"]


def test_lock_is_frozen_once_f1_is_written(tmp_path, monkeypatch, capsys, tmp_log):
    """cond.memento: the F1 freeze note cites the SHA-256 of the lock.  After F1 a missing lock is written without a
    row; an existing one is kept (PipelineError, nothing written, CLI exit 2) unless a row authorises the rewrite,
    whatever the environment would give."""
    lock, roots = _lock_world(tmp_path, monkeypatch)
    text = RA.write_requirements(lock, roots=roots).read_text()                # no lock yet: no row needed
    assert "after freeze" not in text.lower() and "--after-freeze-row" not in text
    assert [ln for ln in text.splitlines() if not ln.startswith("#")] == ["memento-de==0.1.3"]
    with pytest.raises(RA.PipelineError) as e:
        RA.write_requirements(lock, roots=roots)
    msg = str(e.value)
    assert msg.startswith(f"requirements lock not written: freeze F1 is written ({F1_DAY}) and its note cites the "
                          "SHA-256 of requirements-sagmb.lock (cond.memento), so the existing lock is kept")
    assert f"--after-freeze-row ROW_ID, the id of a decision-log row dated after {F1_DAY}" in msg
    assert lock.read_text() == text and not lock.with_name(lock.name + ".tmp").exists()
    assert RA.main(["--write-requirements"]) == RA.EXIT_USAGE
    assert capsys.readouterr().err == f"reproduce_all: {msg}\n" and lock.read_text() == text
    _memento(monkeypatch, version="0.1.4")                     # the frozen lock is refused before the environment
    with pytest.raises(RA.PipelineError, match=re.escape(msg)):
        RA.write_requirements(lock, roots=roots)


@pytest.mark.parametrize("at_f1", ["lock at F1\n", None], ids=["existing", "removed"])
@pytest.mark.parametrize("row, reason", [
    ("lock_missing", "--after-freeze-row 'lock_missing': no row with that id in analysis_decisions.csv"),
    ("lock_before", f"--after-freeze-row 'lock_before' is dated 2026-10-26, not after freeze F1 ({F1_DAY})"),
    ("lock_freeze_day", f"--after-freeze-row 'lock_freeze_day' is dated {F1_DAY}, not after freeze F1 ({F1_DAY})"),
    ("lock_old", "--after-freeze-row 'lock_old' is superseded (no longer in force)"),
    ("", "--after-freeze-row '' is not a row id"),
    ("a\nb", "--after-freeze-row 'a\\nb' is not a row id"),
    ("a\x0cb", "--after-freeze-row 'a\\x0cb' is not a row id"),
], ids=["missing", "before_freeze", "freeze_day", "superseded", "empty", "multi_line", "form_feed"])
def test_lock_rewrite_after_f1_needs_a_row_dated_after_the_freeze(tmp_path, monkeypatch, capsys, tmp_log, row,
                                                                   reason, at_f1):
    """A row that is missing, dated on or before the freeze day (a row of that day may predate the freeze) or no
    longer in force authorises nothing: refused, the lock of F1 kept, CLI exit 2.  A lock that was removed needs no
    row, but a row named for it all the same is checked as for an existing lock: refused, nothing written."""
    lock, roots = _lock_world(tmp_path, monkeypatch)
    if at_f1 is not None:
        lock.write_text(at_f1)
    with pytest.raises(RA.PipelineError, match=re.escape(reason)):
        RA.write_requirements(lock, roots=roots, after_freeze_row=row)
    assert (lock.read_text() if lock.exists() else None) == at_f1
    assert not lock.with_name(lock.name + ".tmp").exists()
    assert RA.main(["--write-requirements", "--after-freeze-row", row]) == RA.EXIT_USAGE
    assert reason in capsys.readouterr().err and (lock.read_text() if lock.exists() else None) == at_f1


def test_lock_rewrite_refuses_a_decision_log_that_cannot_be_read(tmp_path, monkeypatch, capsys, tmp_log):
    """A decision log without the log's columns, not UTF-8, empty or not a file shows no row: refused as an
    unreadable freeze file is (PipelineError, CLI exit 2), the lock of F1 kept.  The message names the exception
    type only, since the text of an OSError holds the path of the log on this machine."""
    lock, roots = _lock_world(tmp_path, monkeypatch)
    lock.write_text("lock at F1\n")
    log, _ = tmp_log
    for content, kind in ((b"module,id,date\nt2,lock_rewrite,2026-10-28\n", "KeyError"),
                          (log.read_text().encode("utf-16"), "UnicodeDecodeError"),
                          (b"", "EmptyDataError"),
                          (None, "IsADirectoryError")):
        if content is None:
            log.unlink()
            log.mkdir()
        else:
            log.write_bytes(content)
        reason = f"--after-freeze-row 'lock_rewrite': cannot read analysis_decisions.csv ({kind})"
        with pytest.raises(RA.PipelineError, match=re.escape(reason)) as e:
            RA.write_requirements(lock, roots=roots, after_freeze_row="lock_rewrite")
        assert str(tmp_path) not in str(e.value) and lock.read_text() == "lock at F1\n"
        assert RA.main(["--write-requirements", "--after-freeze-row", "lock_rewrite"]) == RA.EXIT_USAGE
        assert capsys.readouterr().err == f"reproduce_all: {e.value}\n" and lock.read_text() == "lock at F1\n"


# the line boundaries of str.splitlines, with which pip splits a requirements file
LINE_BOUNDARIES = ("\n", "\r", "\r\n", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029")


def test_lock_rewrite_row_id_is_one_line_as_pip_splits_the_file(tmp_path, monkeypatch, tmp_log):
    """The header records the row id on comment lines (the command and the rewrite line), so an id with any line
    boundary of pip's split would put a line that is not a comment into the lock, which pip then refuses to install:
    refused before the log is read, also for an existing row id followed by a boundary."""
    lock, _ = _lock_world(tmp_path, monkeypatch)
    lock.write_text("lock at F1\n")
    assert all(f"a{sep}b".splitlines() == ["a", "b"] for sep in LINE_BOUNDARIES)
    monkeypatch.setattr(RA, "read_log", lambda *a, **k: pytest.fail("the decision log was read"))
    for row in [f"a{sep}b" for sep in LINE_BOUNDARIES] + [f"lock_rewrite{sep}" for sep in LINE_BOUNDARIES]:
        with pytest.raises(RA.PipelineError, match=re.escape(f"--after-freeze-row {row!r} is not a row id")):
            RA.lock_rewrite_row(lock, row)
    assert lock.read_text() == "lock at F1\n"


def test_lock_rewrite_refuses_a_row_whose_status_is_not_a_log_status(tmp_path, monkeypatch, capsys, tmp_log):
    """A row dated after the freeze whose status is not one of the decision log's (decisions.validate rejects it)
    authorises nothing: the header records the status on a comment line, so a status with a line boundary would put
    a line that is not a comment into the lock (here one that starts with numpy==0.0.1 and that pip cannot parse).
    Refused, the lock of F1 kept, CLI exit 2; a row of any other status of the log but superseded is taken."""
    lock, roots = _lock_world(tmp_path, monkeypatch)
    lock.write_text("lock at F1\n")
    log, _ = tmp_log
    with open(log, "a") as fh:
        fh.write('t3,lock_split,2026-10-28,"module_design\nnumpy==0.0.1",x,\nt3,lock_draft,2026-10-28,draft,x,\n')
    for row, status in (("lock_split", "'module_design\\nnumpy==0.0.1'"), ("lock_draft", "'draft'")):
        reason = f"--after-freeze-row {row!r} has status {status}, not a status of the decision log"
        with pytest.raises(RA.PipelineError, match=re.escape(reason)):
            RA.write_requirements(lock, roots=roots, after_freeze_row=row)
        assert lock.read_text() == "lock at F1\n"
        assert RA.main(["--write-requirements", "--after-freeze-row", row]) == RA.EXIT_USAGE
        assert reason in capsys.readouterr().err and lock.read_text() == "lock at F1\n"
    others = sorted(decisions.STATUSES - {"superseded"})
    with open(log, "a") as fh:
        fh.writelines(f"t4,lock_{s},2026-10-28,{s},x,\n" for s in others)
    assert [RA.lock_rewrite_row(lock, f"lock_{s}")["status"] for s in others] == others


def test_lock_rewrite_after_f1_records_its_row(tmp_path, monkeypatch, capsys, tmp_log):
    """A row dated after the freeze day, of any status of the decision log but superseded, authorises the rewrite: the
    header records the row and the command that regenerates the file, and a rewrite under the same row gives the
    same bytes."""
    lock, roots = _lock_world(tmp_path, monkeypatch)
    lock.write_text("lock at F1\n")
    assert RA.lock_rewrite_row(lock, "lock_rewrite") == dict(id="lock_rewrite", module="t2", status="module_design",
                                                             date="2026-10-28", freeze="F1", freeze_date=F1_DAY)
    text = RA.write_requirements(lock, roots=roots, after_freeze_row="lock_rewrite").read_text()
    lines = text.splitlines()
    i = lines.index("# Generated by: PYTHONPATH=src python -m sagmb.reproduce_all --write-requirements "
                    "--after-freeze-row lock_rewrite")
    assert lines[i + 1] == (f"# Rewritten after freeze F1 ({F1_DAY}) under decision-log row lock_rewrite "
                            "(module_design, dated 2026-10-28); the F1 freeze note cites the SHA-256 of the lock at F1")
    assert [ln for ln in lines if "rewritten" in ln.lower()] == [lines[i + 1]]
    assert [ln for ln in lines if not ln.startswith("#")] == ["memento-de==0.1.3"]
    assert RA.write_requirements(lock, roots=roots, after_freeze_row="lock_rewrite").read_text() == text
    lock.write_text("lock at F1\n")
    assert RA.main(["--write-requirements", "--after-freeze-row", "lock_rewrite"]) == 0
    assert lock.read_text() == text and capsys.readouterr().out.strip() == str(lock)
    log, _ = tmp_log                                            # an id listed twice is no authorisation
    with open(log, "a") as fh:
        fh.write("t3,lock_rewrite,2026-10-30,module_design,again,\n")
    with pytest.raises(RA.PipelineError, match="'lock_rewrite': 2 rows with that id in analysis_decisions.csv"):
        RA.write_requirements(lock, roots=roots, after_freeze_row="lock_rewrite")
    assert lock.read_text() == text


def test_lock_removed_after_f1_records_a_row_named_for_it(tmp_path, monkeypatch, capsys, tmp_log):
    """After F1 a lock that does not exist needs no row (test_lock_is_frozen_once_f1_is_written), but a row named for
    it all the same is checked as for an existing lock (refusals: the test above) and recorded: the lock that the F1
    note cites was removed, and the header records the row under which it was replaced, in the bytes of a rewrite of
    the existing lock under that row.  Without the row the header records no replacement."""
    lock, roots = _lock_world(tmp_path, monkeypatch)
    lock.write_text("lock at F1\n")
    rewritten = RA.write_requirements(lock, roots=roots, after_freeze_row="lock_rewrite").read_text()
    lock.unlink()
    assert RA.lock_rewrite_row(lock, "lock_rewrite") == dict(id="lock_rewrite", module="t2", status="module_design",
                                                             date="2026-10-28", freeze="F1", freeze_date=F1_DAY)
    text = RA.write_requirements(lock, roots=roots, after_freeze_row="lock_rewrite").read_text()
    assert text == rewritten
    assert (f"# Rewritten after freeze F1 ({F1_DAY}) under decision-log row lock_rewrite (module_design, dated "
            "2026-10-28); the F1 freeze note cites the SHA-256 of the lock at F1") in text.splitlines()
    assert [ln for ln in text.splitlines() if not ln.startswith("#")] == ["memento-de==0.1.3"]
    lock.unlink()
    assert RA.main(["--write-requirements", "--after-freeze-row", "lock_rewrite"]) == 0
    assert lock.read_text() == text and capsys.readouterr().out.strip() == str(lock)
    lock.unlink()
    plain = RA.write_requirements(lock, roots=roots).read_text()
    assert "rewritten" not in plain.lower() and "--after-freeze-row" not in plain
    assert [ln for ln in plain.splitlines() if not ln.startswith("#")] == ["memento-de==0.1.3"]
    with pytest.raises(RA.PipelineError, match="so the existing lock is kept"):     # it exists again: a row is needed
        RA.lock_rewrite_row(lock, None)
    lock.unlink()
    assert RA.lock_rewrite_row(lock, None) is None


def test_lock_before_f1_takes_no_row(tmp_path, monkeypatch, capsys, tmp_log):
    """Before F1 the lock is rewritten without a row, and --after-freeze-row is refused (there is no frozen lock to
    rewrite), as is the option without --write-requirements; a freeze file that cannot be read refuses the lock."""
    lock, roots = _lock_world(tmp_path, monkeypatch, freeze=False)
    lock.write_text("earlier lock\n")
    text = RA.write_requirements(lock, roots=roots).read_text()
    assert text != "earlier lock\n" and "--after-freeze-row" not in text
    reason = "--after-freeze-row 'lock_rewrite' authorises a rewrite after freeze F1, which is not written"
    with pytest.raises(RA.PipelineError, match=re.escape(reason)):
        RA.write_requirements(lock, roots=roots, after_freeze_row="lock_rewrite")
    assert RA.main(["--write-requirements", "--after-freeze-row", "lock_rewrite"]) == RA.EXIT_USAGE
    assert reason in capsys.readouterr().err and lock.read_text() == text
    assert RA.main(["--list", "--after-freeze-row", "lock_rewrite"]) == RA.EXIT_USAGE
    assert "--after-freeze-row is an option of --write-requirements" in capsys.readouterr().err
    _, ff = tmp_log
    for content, reason in ((b"{not json", "cannot read freeze.json: "),
                            (json.dumps({"F1": {"hash": "f" * 64, "date": F1_DAY}}).encode("utf-16"),
                             "cannot read freeze.json: "),                    # not UTF-8
                            (json.dumps({"F1": {"date": F1_DAY}}).encode(), "freeze.json is malformed")):
        ff.write_bytes(content)
        with pytest.raises(RA.PipelineError, match=re.escape(f"whether freeze F1 is written: {reason}")) as e:
            RA.write_requirements(lock, roots=roots)
        assert str(tmp_path) not in str(e.value) and lock.read_text() == text      # the file's name, not its path
    ff.write_text(json.dumps({"F1": {"hash": "f" * 64, "date": "27 Oct 2026"}}))   # not a day: nothing follows it
    with pytest.raises(RA.PipelineError, match=re.escape("freeze F1 is dated '27 Oct 2026', not YYYY-MM-DD")):
        RA.write_requirements(lock, roots=roots, after_freeze_row="lock_rewrite")
    assert lock.read_text() == text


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
    gs = common.git_state()                                 # the git fields when built; no run outside a run
    assert env["git_head"] == gs["git_head"] and "run" not in env
    assert {"git_dirty", "git_dirty_sha256", "git_dirty_code", "git_code_sha256"} <= set(env)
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
    assert rows and all(r["status"] in ("module_design", "superseded") and r["id"].startswith("pipe_") for r in rows)
    log, _ = tmp_log
    decisions.write_module_rows("s0", decisions_s0.rows())
    df = decisions.write_module_rows("pipeline", rows)
    assert decisions.validate(df) == []
    before = log.read_bytes()
    decisions.write_module_rows("pipeline", decisions_pipeline.rows())
    assert log.read_bytes() == before


def test_pipeline_g1_rows_supersede_their_earlier_versions():
    """C2, C3, C6 and C7 each have a 2026-10-27 row; a changed row keeps its 2026-10-26 (S0) text as <id>~s0."""
    from sagmb import decisions_pipeline as DP
    by = {r["id"]: r for r in DP.rows()}
    for i in ("pipe_repeat_check", "pipe_timing_record", "pipe_git_state_per_stage", "pipe_dirty_guard",
              "pipe_junk_files", "pipe_stage_args"):
        assert by[i]["date"] == "2026-10-27" and by[i]["status"] == "module_design", i
        assert "decided after the full S1 run" in by[i]["note"], i
    for fix, i in (("C6", "pipe_repeat_check"), ("C2", "pipe_git_state_per_stage"), ("C3", "pipe_dirty_guard"),
                   ("C7", "pipe_junk_files")):
        assert f"code fix {fix}" in by[i]["note"], i
    for i in ("pipe_repeat_check", "pipe_timing_record"):
        old = by[f"{i}~s0"]
        assert old["status"] == "superseded" and old["date"] == "2026-10-26"
        assert old["note"].endswith(f"superseded on 2026-10-27 ({i})") and old["item"] != by[i]["item"]
    assert "h5_content_sha256" in by["pipe_repeat_check"]["item"] and "block_sums.h5" in by["pipe_repeat_check"]["item"]
    assert "AppleDouble" in by["pipe_junk_files"]["item"] and "--allow-dirty" in by["pipe_dirty_guard"]["item"]
    assert not [i for i in by if i.endswith("~g1")]                 # the suffix names the stage of the old row
    assert "code_sha256" in by["pipe_timing_record"]["item"] and "stage_git_state" in by["pipe_git_state_per_stage"][
        "item"] and "abbreviated" in by["pipe_stage_args"]["item"]
