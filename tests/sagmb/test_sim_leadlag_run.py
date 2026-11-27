"""Tests of the command line of the C2 simulation study (``sagmb.sim.leadlag.run``, ``python -m sagmb.sim.leadlag``).

Everything is written under ``tmp_path``; no test uses the default output root, the committed tables or a pinned
file.  The inputs are made up (``inputs.synthetic`` in place of ``inputs.load``).  The analysis of a replicate, the
building of a parameter file and the tables and rules modules are replaced by small stand-ins, except in one test
that calibrates tiny pools and runs one dataset of a one-factor design and of each cell of the global test through
the real modules.

* the order of the designs, the part sizes and the selection of designs;
* ``run``: the shards cover every replicate once and a second run does nothing; stored replicates are skipped;
  ``--limit``; refusal without a parameter file; a STOP file or an interrupt ends the run and the next run resumes;
  the machine is looked at before every dataset; the progress lines hold the store, the index and seconds only;
* the restart of a long process: the decision as a function of the replicates run and of the peak memory, the end
  of ``run`` between two part files, and the replacement of the process by the command line;
* ``calibrate``: the files in the order of their dependencies, an existing file kept, the line of a design, the
  in-degree report of the global test beside its parameter file;
* ``status`` and ``timing`` on hand-made stores; ``inputs --check`` on equal and on changed tables; ``tables`` and
  ``rules`` with and without ``--partial``: the outcomes of the rules wait for the designs that the rules read and
  for nothing else; a selection of designs needs a folder of its own and writes no outcome (with stand-ins, and
  with the real tables and rules modules on hand-made stores in a folder that already holds the tables and the
  outcomes of all designs); the exit status of each command.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_leadlag_run.py``
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sagmb import common
from sagmb.sim.leadlag import __main__ as M
from sagmb.sim.leadlag import design as D
from sagmb.sim.leadlag import inputs as INP
from sagmb.sim.leadlag import m10design, replicate_core, replicate_m10, replicate_mimic
from sagmb.sim.leadlag import run as X
from sagmb.sim.leadlag import tables as real_tables

import test_sim_leadlag_tables as records  # noqa: E402  (tests/sagmb is on sys.path under pytest): hand-made records

SYN = INP.synthetic()
TIER1 = ("m10", "ofat1", "ofat2", "ofat3", "ofat4", "ofat5", "ofat6", "ofat7", "ofat8", "ofat9", "core",
         "mimic_mono_macro", "mimic_B_plasma", "fullmimic_B_plasma")
CELLS = ("H0_null", "H0_late", "H0_select", "H1_002", "H1_005", "H1_010")
LABELS = [f"sim.leadlag.m10.{c}" for c in CELLS] + [f"sim.leadlag.{name}" for name in TIER1[1:]]
OUTCOMES = "sim_leadlag_switch_outcomes.csv"
SIZES = m10design.Sizes(targets=20, tf_sets=12, pool_sets=80, late_sets=20, pool_genes=120, candidates=60)
GIB = 2 ** 30


def block(name: str, cell: str | None = None) -> D.Block:
    return D.block(name, cell)


def plant(root, *names, seconds: float = 36.0) -> None:
    """Parameter files written by hand: an empty file and the record of a calibration beside it."""
    for name in names or TIER1:
        path = X.params_file(root, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        record = {"design": name, "sets": D.design(name).params, "tolerance": 0.002, "calibrated_genes": 40,
                  "at_bound": 3, "outside_tolerance": 1, "seconds": {"total": seconds},
                  "pools": {"ordering": {"genes": 40, "calibrated": True, "max_detection_error": 0.001,
                                         "max_r2_error": 0.0015},
                            "tf.pulse": {"genes": 8, "calibrated": False, "max_detection_error": 0.02,
                                         "max_r2_error": 0.03}}}
        path.with_suffix(".json").write_text(json.dumps(record))


def stored(root, b: D.Block, reps, wall: float | None = 2.0, peak: int = GIB) -> None:
    """Hand-made records of a block: one row per replicate, ``wall`` seconds and ``peak`` bytes each."""
    reps = list(reps)
    rows = [{"replicate": r, "method": "M3", "unit": "u", "status": "decided"} for r in reps[:3]]
    X.records(root, b).write(reps, rows, None if wall is None else {r: (wall, peak) for r in reps})


def cli(root, *args) -> int:
    return M.main([args[0], "--root", str(root), *args[1:]])


@pytest.fixture(autouse=True)
def scratch(monkeypatch, tmp_path):
    """An idle machine, the table of the design scalars under ``tmp_path``, made-up inputs in place of the pinned
    files, and a record of the calls of ``limit_threads`` in place of the cap."""
    seen = SimpleNamespace(threads=0)
    monkeypatch.setattr(common, "machine_status", lambda *a, **k: {"ok": True, "load1": 1.0, "free_gb": 32.0})
    monkeypatch.setattr(INP, "table_path", lambda: tmp_path / "tables" / INP.TABLE_NAME)
    monkeypatch.setattr(INP, "load", lambda: SYN)
    monkeypatch.setattr(X, "limit_threads", lambda: setattr(seen, "threads", seen.threads + 1))
    monkeypatch.setenv(X.RESTART_VAR, "0")              # no restart of this command yet; removed after the test
    return seen


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "sim" / "leadlag"


@pytest.fixture
def calls(monkeypatch):
    """Stand-ins for the preparation of a design and the analysis of a replicate; returns the record of their
    calls.  ``at(label, r)`` is called inside the analysis of a replicate."""
    seen = SimpleNamespace(analyse=[], prepared=[], at=None)

    def rows(label: str, r: int) -> list[dict]:
        seen.analyse.append((label, r))
        if seen.at is not None:
            seen.at(label, r)
        return [{"method": "M3", "unit": "p000", "status": "decided", "estimate": 0.5},
                {"method": "timing", "unit": "total", "status": "decided", "seconds": 0.25}]

    def prepare(design, inp, params_dir, **options):
        assert inp is SYN and options == {"threads": 2}
        seen.prepared.append((D.design(design).name, Path(params_dir)))
        return SimpleNamespace(label=D.design(design).label)

    def load(where):
        seen.prepared.append(("m10", Path(where)))
        return "the design of the global test"

    def analyse_m10(cell, r, des, inp):
        assert inp is SYN and des == "the design of the global test"
        return rows(D.block("m10", cell).label, r)

    for mod in (replicate_core, replicate_mimic):
        monkeypatch.setattr(mod, "prepare", prepare)
    monkeypatch.setattr(replicate_core, "analyse", lambda ctx, r: pd.DataFrame(rows(ctx.label, r)).assign(replicate=r))
    monkeypatch.setattr(replicate_mimic, "analyse", lambda ctx, r: rows(ctx.label, r))
    monkeypatch.setattr(m10design, "load", load)
    monkeypatch.setattr(replicate_m10, "analyse", analyse_m10)
    monkeypatch.setattr(X, "_M10", {})
    return seen


# ----------------------------------------------------------------------------- designs, order, parts
def test_the_designs_run_cheap_first_and_tier_2_only_when_named():
    assert sorted(X.RUN_ORDER) == sorted(D.DESIGNS)
    assert tuple(d.name for d in X.run_order(X.select())) == TIER1
    assert [d.name for d in X.run_order(D.designs())][len(TIER1):] == ["mimic_AT2_AT1", "core_n10000",
                                                                       "fullmimic_mono_macro"]
    assert [b.label for b in X.blocks_of(X.run_order(X.select()))] == LABELS
    assert {D.design(b.design).kind: X.batch_size(b) for b in X.blocks_of(D.designs())} == {
        "m10": 50, "ofat": 25, "core": 5, "mimic": 5, "fullmimic": 2}
    # the selection: Tier 1 by default, a tier, names of any tier, both tiers for status-like listings
    assert [d.name for d in X.select()] == list(D.TIER1) and [d.name for d in X.select(2)] == list(D.TIER2)
    assert [d.name for d in X.select(names=["core_n10000", "core"])] == ["core", "core_n10000"]
    assert [d.name for d in X.select(default_tier=None)] == list(D.DESIGNS)
    with pytest.raises(ValueError, match="not a design of the selection: core_n10000"):
        X.select(1, ["core_n10000"])
    with pytest.raises(ValueError, match="a tier is 1 or 2"):
        X.select(3)
    assert X.threads() == 2


def test_the_records_lie_under_a_root_named_leadlag(root, tmp_path):
    assert X.records(root, block("core")).path == root / "core.parquet"
    assert X.records(root, block("m10", "H1_0.02")).path == root / "m10" / "H1_002.parquet"
    assert X.params_file(root, "ofat3") == root / "params" / "ofat3.npz"
    assert X.default_root() == common.OUT / "sim" / "leadlag"
    with pytest.raises(ValueError, match="a folder named 'leadlag'"):
        X.store_root(tmp_path / "sim" / "elsewhere")
    assert X.tables_dir(root) == root / "tables" and X.tables_dir(root, tmp_path) == tmp_path
    assert X.tables_dir(X.default_root()) == common.TABLES == X.tables_dir(X.default_root() / ".." / "leadlag")


# ----------------------------------------------------------------------------- run
def test_the_shards_cover_every_replicate_once_and_a_second_run_does_nothing(root, calls, scratch, capsys):
    plant(root)
    assert cli(root, "run", "--shard", "0/3", "--limit", "7") == 0
    assert calls.analyse == [(label, r) for label in LABELS for r in (0, 3, 6)]      # the cheap designs first
    assert [name for name, _ in calls.prepared] == list(TIER1) and {where for _, where in calls.prepared} == {root}
    assert scratch.threads == 1
    said = capsys.readouterr().out
    lines = [line for line in said.splitlines() if " rep " in line]
    assert len(lines) == 57 and all(re.fullmatch(r"sim\.leadlag\.[\w.]+ rep \d+: \d+\.\d s", x) for x in lines)
    assert "sim.leadlag.core: 3 replicates run, 3 of 100 stored" in said and "57 replicates run in 19 stores" in said
    first = len(calls.analyse)
    assert cli(root, "run", "--shard", "1/3", "--limit", "7") == 0
    assert calls.analyse[first:] == [(label, r) for label in LABELS for r in (1, 4)]
    assert cli(root, "run", "--shard", "2/3", "--limit", "7") == 0
    for b in D.blocks(1):
        st = X.records(root, b)
        assert st.done() == set(range(7)) and sorted(set(st.read()["replicate"])) == list(range(7))
    # a part per shard here, and a part per two replicates in a full-size design
    assert len(X.records(root, block("m10", "H0_null")).parts()) == 3
    assert len(X.records(root, block("fullmimic_B_plasma")).parts()) == 4
    assert (root / "core.parquet").is_dir() and (root / "m10" / "H1_010.parquet").is_dir()
    n = len(calls.analyse)
    capsys.readouterr()
    assert [cli(root, "run", "--limit", "7", *more) for more in (("--shard", "0/3"), ("--shard", "2/3"), ())] == [0] * 3
    assert len(calls.analyse) == n and capsys.readouterr().out.count("0 replicates run in 19 stores") == 3
    # Tier 2 has not run; it runs when it is named and has its parameter file
    assert not X.records(root, block("core_n10000")).done()
    plant(root, "core_n10000")
    assert cli(root, "run", "--design", "core_n10000", "--limit", "2") == 0
    assert calls.analyse[n:] == [("sim.leadlag.core_n10000", 0), ("sim.leadlag.core_n10000", 1)]


def test_run_resumes_and_skips_the_stored_replicates(root, calls):
    plant(root, "ofat2", "m10")
    stored(root, block("ofat2"), [0, 1, 4])
    stored(root, block("m10", "H1_005"), range(200))                # a complete cell
    done = X.run(root, [D.design("ofat2")], limit=6, say=lambda _: None)
    assert calls.analyse == [("sim.leadlag.ofat2", r) for r in (2, 3, 5)]
    assert done == X.Ran({"sim.leadlag.ofat2": 3}, False, False)
    assert X.records(root, block("ofat2")).done() == set(range(6))
    done = X.run(root, [D.design("m10")], shard=(1, 2), limit=4, say=lambda _: None)
    assert done.replicates == {f"sim.leadlag.m10.{c}": (0 if c == "H1_005" else 2) for c in CELLS}
    assert [r for label, r in calls.analyse if label.endswith("H0_late")] == [1, 3]
    assert not any(label.endswith("H1_005") for label, _ in calls.analyse)


def test_limit_runs_only_the_first_replicate_indices(root, calls):
    plant(root, "core", "mimic_mono_macro")
    lines: list[str] = []
    done = X.run(root, [D.design("mimic_mono_macro"), D.design("core")], limit=2, say=lines.append)
    assert done == X.Ran({"sim.leadlag.core": 2, "sim.leadlag.mimic_mono_macro": 2}, False, False)
    assert list(done.replicates) == ["sim.leadlag.core", "sim.leadlag.mimic_mono_macro"]
    assert calls.analyse == [("sim.leadlag.core", 0), ("sim.leadlag.core", 1), ("sim.leadlag.mimic_mono_macro", 0),
                             ("sim.leadlag.mimic_mono_macro", 1)]
    assert lines[2] == "sim.leadlag.core: 2 replicates run, 2 of 100 stored"
    # a limit above R runs R replicates: no replicate index at or above the R of the design
    stored(root, block("mimic_mono_macro"), range(2, 48))
    assert X.run(root, [D.design("mimic_mono_macro")], limit=500, say=lambda _: None).replicates == {
        "sim.leadlag.mimic_mono_macro": 2}
    assert X.records(root, block("mimic_mono_macro")).done() == set(range(50))


def test_run_needs_the_parameter_file_of_every_design_with_replicates_to_run(root, calls, capsys):
    plant(root, "ofat1")
    with pytest.raises(X.Stop, match=r"2 designs with replicates to run have no parameter file \(first: .*m10\.npz"):
        X.run(root, X.select(names=["ofat1", "core", "m10"]), limit=2, say=lambda _: None)
    assert calls.analyse == [] and not X.records(root, block("ofat1")).done()      # nothing ran, not even ofat1
    assert cli(root, "run", "--design", "core", "ofat1", "--limit", "2") == 1
    assert "give the command 'calibrate' first" in capsys.readouterr().err and calls.analyse == []
    # a design whose replicates are all stored needs no file
    stored(root, block("core"), range(2))
    assert cli(root, "run", "--design", "core", "ofat1", "--limit", "2") == 0
    assert calls.analyse == [("sim.leadlag.ofat1", 0), ("sim.leadlag.ofat1", 1)]


def test_a_stop_file_or_an_interrupt_ends_the_run_and_the_next_run_resumes(root, calls, capsys):
    plant(root, "ofat1", "ofat2")
    calls.at = lambda label, r: (root / X.STOP_FILE).touch() if (label, r) == ("sim.leadlag.ofat1", 2) else None
    args = ("run", "--design", "ofat1", "ofat2", "--limit", "7", "--batch", "2")
    assert cli(root, *args) == M.STOPPED == 3
    assert X.records(root, block("ofat1")).done() == {0, 1, 2} and not X.records(root, block("ofat2")).done()
    said = capsys.readouterr().out                                  # the replicate in hand was finished and kept
    assert "stopped: the file" in said and "ofat2" not in said
    n = len(calls.analyse)
    assert cli(root, *args) == M.STOPPED and len(calls.analyse) == n
    (root / X.STOP_FILE).unlink()

    def interrupt(label, r):
        if (label, r) == ("sim.leadlag.ofat1", 5):
            raise KeyboardInterrupt
    calls.at = interrupt
    assert cli(root, *args) == 130
    assert calls.analyse[n:] == [("sim.leadlag.ofat1", r) for r in (3, 4, 5)]      # resumed at the next index
    assert X.records(root, block("ofat1")).done() == {0, 1, 2, 3, 4} and "interrupted" in capsys.readouterr().err
    calls.at = None
    assert cli(root, *args) == 0
    assert calls.analyse[n + 3:] == [("sim.leadlag.ofat1", r) for r in (5, 6)] + [("sim.leadlag.ofat2", r)
                                                                                  for r in range(7)]


def test_the_machine_is_looked_at_before_every_dataset(root, calls, monkeypatch):
    plant(root, "ofat1")
    looks: list[bool] = []
    answers = iter([False, False, True, True, True, True, True, True, True])

    def machine_status(*a, **k):
        looks.append(next(answers))
        return {"ok": looks[-1], "load1": 9.5, "free_gb": 3.0}
    slept: list[float] = []
    monkeypatch.setattr(common, "machine_status", machine_status)
    monkeypatch.setattr(X.time, "sleep", slept.append)
    lines: list[str] = []
    X.run(root, [D.design("ofat1")], limit=3, say=lines.append)
    assert looks == [False, False, True, True, True] and slept == [X.POLL_SECONDS] * 2       # one look per dataset
    assert lines[:2] == ["machine busy (load 9.5, free memory 3.0 GiB): waiting 60 s"] * 2
    X.run(root, [D.design("ofat1")], limit=6, wait=False, say=lines.append)                  # --force-busy
    assert len(looks) == 5 and len(calls.analyse) == 6
    # a busy machine is not waited for once the STOP file exists
    monkeypatch.setattr(common, "machine_status", lambda *a, **k: {"ok": False, "load1": 9.0, "free_gb": 1.0})
    X.wait_for_machine(lines.append, stop=lambda: True)
    assert len(slept) == 2


# ----------------------------------------------------------------------------- restart
def test_the_restart_is_decided_by_the_replicates_run_and_the_peak_memory():
    assert (X.RESTART_REPLICATES, X.RESTART_PEAK_GB) == (150, 6.0)
    cases = {(0, 0): False, (0, 9 * GIB): False,                    # a process that has run nothing goes on
             (1, 2 * GIB): False, (149, 6 * GIB): False,            # below both limits (6 GiB is not above 6 GiB)
             (150, 0): True, (151, GIB): True, (400, 9 * GIB): True,
             (1, 6 * GIB + 1): True, (149, 7.5 * GIB): True}
    for (n_run, peak), due in cases.items():
        assert X.restart_due(n_run, peak) is due, (n_run, peak)
    assert X.restart_due(4, 0, replicates=4) and not X.restart_due(3, 0, replicates=4)
    assert X.restart_due(1, 1.5 * GIB, peak_gb=1.0) and not X.restart_due(1, 0.5 * GIB, peak_gb=1.0)
    assert 10 * 2 ** 20 < X.peak_memory() < 64 * GIB                # bytes of this process


def test_run_ends_between_two_part_files_for_a_fresh_process(root, calls, monkeypatch):
    plant(root, "m10")
    due = X.restart_due
    monkeypatch.setattr(X, "restart_due", lambda n_run, peak: due(n_run, peak, replicates=4))
    m10 = [D.design("m10")]
    lines: list[str] = []
    done = X.run(root, m10, limit=5, batch=2, restart=True, say=lines.append)
    assert done == X.Ran({"sim.leadlag.m10.H0_null": 4}, False, True)       # two parts of two, then the end
    assert re.fullmatch(r"restart due: 4 replicates run by this process, peak memory \d+\.\d\d GiB \(a fresh "
                        r"process after 150 replicates or above 6 GiB\)", lines[-1])
    runs = [done]
    while runs[-1].restart:                                         # each call stands for a fresh process
        runs.append(X.run(root, m10, limit=5, batch=2, restart=True, say=lambda _: None))
    assert [sum(r.replicates.values()) for r in runs] == [4, 5, 5, 5, 5, 5, 1]
    assert calls.analyse == [(f"sim.leadlag.m10.{c}", r) for c in CELLS for r in range(5)]     # each once, in order
    assert not runs[-1].stopped and X.run(root, m10, limit=5, restart=True, say=lambda _: None).replicates == {
        f"sim.leadlag.m10.{c}": 0 for c in CELLS}
    # without the restart one call runs everything; the peak memory alone ends a call after its first part
    plant(root, "ofat1")
    assert X.run(root, [D.design("ofat1")], limit=9, batch=2, say=lambda _: None) == X.Ran(
        {"sim.leadlag.ofat1": 9}, False, False)
    monkeypatch.setattr(X, "restart_due", due)
    monkeypatch.setattr(X, "peak_memory", lambda: 7 * GIB)
    plant(root, "ofat2")
    assert X.run(root, [D.design("ofat2")], limit=9, batch=2, restart=True, say=lambda _: None) == X.Ran(
        {"sim.leadlag.ofat2": 2}, False, True)


def test_the_command_line_replaces_the_process_and_counts_the_restarts(root, calls, monkeypatch, capsys):
    plant(root, "ofat1")
    replaced: list = []
    monkeypatch.setattr(os, "execv", lambda path, argv: replaced.append((path, list(argv))))
    monkeypatch.setattr(X, "peak_memory", lambda: 7 * GIB)
    a = M.parser().parse_args(["run", "--design", "ofat1", "--limit", "5", "--batch", "2"])
    assert M.dispatch(a, root, X.select(names=a.design), X, own_process=True) == 0
    assert replaced == [(sys.executable, [sys.executable, *sys.orig_argv[1:]])] and os.environ[X.RESTART_VAR] == "1"
    said = capsys.readouterr().out
    assert "restart due: 2 replicates run by this process, peak memory 7.00 GiB" in said
    assert "restart 1: a fresh process takes the same command and resumes from the stores" in said
    assert M.dispatch(a, root, X.select(names=a.design), X, own_process=True) == 0
    assert len(replaced) == 2 and "restart 2:" in capsys.readouterr().out
    # --no-restart, and a command that is not the command line of the process, keep the process
    b = M.parser().parse_args(["run", "--design", "ofat1", "--limit", "9", "--batch", "2", "--no-restart"])
    assert M.dispatch(b, root, X.select(names=b.design), X, own_process=True) == 0
    assert X.records(root, block("ofat1")).done() == set(range(9)) and len(replaced) == 2
    plant(root, "ofat2")
    assert cli(root, "run", "--design", "ofat2", "--limit", "5", "--batch", "2") == 0 and len(replaced) == 2
    assert X.records(root, block("ofat2")).done() == set(range(5))


# ----------------------------------------------------------------------------- calibrate
def test_the_parameter_files_are_planned_in_the_order_of_their_dependencies(root):
    def plan(*names):
        return [d.name for d in X.calibration_plan(root, names)]
    assert plan(*D.TIER1) == list(D.TIER1) and plan(*D.TIER1)[0] == "core"
    assert plan("fullmimic_B_plasma", "ofat2", "m10") == ["mimic_B_plasma", "fullmimic_B_plasma", "core", "ofat2",
                                                          "m10"]
    assert plan(*D.TIER2) == ["core", "core_n10000", "mimic_AT2_AT1", "mimic_mono_macro", "fullmimic_mono_macro"]
    for name in D.DESIGNS:                                          # the file of the sets comes first
        order = plan(name)
        assert order[-1] == name and order[:-1] == ([] if D.design(name).params == name else [D.design(name).params])
    plant(root, "core", "fullmimic_B_plasma")
    assert plan("core", "ofat2", "m10") == ["ofat2", "m10"]
    assert plan("fullmimic_B_plasma") == []                         # an existing file needs nothing
    assert X.has_params(root, "core") and not X.has_params(root, "ofat2")


def test_calibrate_builds_the_missing_files_once_and_keeps_an_existing_one(root, monkeypatch, scratch, capsys):
    built: list[str] = []

    def build(design, inp, where, *, n_sets=D.N_SETS, sizes=None):
        d = D.design(design)
        assert inp is SYN and Path(where) == root and (n_sets, sizes) == (50, None)
        assert d.params == d.name or X.has_params(where, d.params)          # the file of its sets is there
        built.append(d.name)
        plant(where, d.name, seconds=1.5 * len(built))
    reports: list = []

    def write_indegree(where, inp):
        assert inp is SYN and X.has_params(where, "m10")                    # after the parameter file
        reports.append(Path(where))
        X.indegree_file(where).write_text(f"report {len(reports)}\n")
        return X.indegree_file(where)

    monkeypatch.setattr(X, "build_parameters", build)
    monkeypatch.setattr(X, "write_indegree", write_indegree)
    assert cli(root, "calibrate", "--design", "ofat2", "fullmimic_B_plasma") == 0
    assert built == ["core", "ofat2", "mimic_B_plasma", "fullmimic_B_plasma"] and scratch.threads == 1
    assert reports == []                                            # the global test is not among the designs
    said = capsys.readouterr().out.splitlines()
    assert said[0] == ("core: calibrated in 1.5 s; 40 sets calibrated under its law, 3 at a bound, 1 outside the "
                       "tolerance 0.002; 8 sets taken unchanged from core; largest error of detection 0.0200, of R2 "
                       "0.0300")
    assert said[1].startswith("ofat2: calibrated in 3.0 s; ") and said[-1] == "4 parameter files built"
    assert cli(root, "calibrate", "--design", "ofat2", "fullmimic_B_plasma") == 0 and len(built) == 4
    said = capsys.readouterr().out.splitlines()
    assert said[0].startswith("ofat2: parameter file exists, calibrated in 3.0 s; 40 sets calibrated")
    assert said[1].startswith("fullmimic_B_plasma: parameter file exists") and said[2] == "0 parameter files built"
    X.params_file(root, "ofat2").with_suffix(".json").unlink()
    assert X.calibration_line("ofat2", X.calibration_record(root, "ofat2"), built=False) == (
        "ofat2: parameter file exists (no record of its calibration)")
    # Tier 1 without a name, Tier 2 only when named; the STOP file ends the command before the next file
    assert cli(root, "calibrate") == 0
    assert built[4:] == [n for n in D.TIER1 if n not in ("core", "ofat2", "mimic_B_plasma", "fullmimic_B_plasma")]
    # the in-degree report of the global test: written once its parameter file is built, beside that file ...
    report = root / "params" / "m10.indegree.csv"
    assert X.indegree_file(root) == report and reports == [root] and report.read_text() == "report 1\n"
    assert f"written: {report}" in capsys.readouterr().out.splitlines()
    assert cli(root, "calibrate") == 0 and cli(root, "calibrate", "--design", "m10") == 0
    assert len(reports) == 1 and len(built) == 14                   # ... kept while it exists ...
    report.unlink()
    assert cli(root, "calibrate", "--design", "core", "m10") == 0   # ... and written again when it is missing,
    assert len(reports) == 2 and len(built) == 14 and report.read_text() == "report 2\n"       # the file kept
    said = capsys.readouterr().out.splitlines()
    assert said[-2:] == [f"written: {report}", "0 parameter files built"]
    report.unlink()
    assert cli(root, "calibrate", "--design", "core") == 0 and len(reports) == 2 and not report.exists()
    (root / X.STOP_FILE).touch()
    assert cli(root, "calibrate", "--tier", "2") == M.STOPPED and len(built) == 14
    (root / X.STOP_FILE).unlink()
    assert cli(root, "calibrate", "--tier", "2", "--force-busy") == 0
    assert built[14:] == ["core_n10000", "mimic_AT2_AT1", "fullmimic_mono_macro"]
    assert X.calibration_seconds({"seconds": {"total": 2.0, "m10_total": 40.0}}) == 40.0
    assert math.isnan(X.calibration_seconds(None))


def test_a_tiny_run_through_the_real_modules(root, capsys):
    designs = X.select(names=["ofat3", "m10"])
    done = X.calibrate(root, designs, n_sets=2, sizes=SIZES)
    assert done == X.Calibrated(["core", "ofat3", "m10"], False)
    said = capsys.readouterr().out.splitlines()
    assert re.fullmatch(r"core: calibrated in \d+\.\d s; \d+ sets calibrated under its law, \d+ at a bound, \d+ "
                        r"outside the tolerance 0\.002; largest error of detection 0\.\d{4}, of R2 \d\.\d{4}", said[0])
    assert "sets taken unchanged from core" in said[1] and said[2].startswith("m10: calibrated in ")
    record = X.calibration_record(root, "m10")
    assert X.calibration_seconds(record) == record["seconds"]["m10_total"] > 0
    summary = X.calibration_summary(record)
    assert summary["reused"] == SYN["B_plasma"].n_O and summary["calibrated"] == 12 + 80 + 20 + 3 * 12
    assert sorted(p.name for p in (root / "params").iterdir()) == [
        "core.json", "core.npz", "m10.indegree.csv", "m10.json", "m10.npz", "ofat3.json", "ofat3.npz"]
    # the in-degree report: the table of the design module for the graph of the parameter file, as plain CSV
    assert said[3] == f"written: {X.indegree_file(root)}"
    expected = m10design.in_degree_table(m10design.load(root).graph, SYN["B_plasma"])
    report = pd.read_csv(X.indegree_file(root))
    pd.testing.assert_frame_equal(report, expected, check_dtype=False)
    assert report["n_graph"].sum() == SIZES.targets and report["n_reference"].sum() == SYN["B_plasma"].n_target
    first = X.indegree_file(root).read_bytes()
    assert X.calibrate(root, designs, n_sets=2, sizes=SIZES).designs == []
    assert X.indegree_file(root).read_bytes() == first
    X.indegree_file(root).unlink()                                  # the parameter file exists, the report does not
    assert X.calibrate(root, designs, n_sets=2, sizes=SIZES).designs == []
    assert X.indegree_file(root).read_bytes() == first
    assert X.copy_indegree(root, root / "tables", say=lambda _: None).read_bytes() == first
    ran = X.run(root, designs, limit=1)
    assert ran == X.Ran({**{f"sim.leadlag.m10.{c}": 1 for c in CELLS}, "sim.leadlag.ofat3": 1}, False, False)
    one_factor = X.records(root, block("ofat3")).read(columns=["replicate", "method", "design", "mode"])
    assert set(one_factor["replicate"]) == {0} and {"M1", "M3", "M6", "estimate"} <= set(one_factor["method"])
    assert set(one_factor["design"]) == {"ofat3"}
    cell = X.records(root, block("m10", "H1_002")).read()
    assert set(cell["replicate"]) == {0} and {"M10", "M10_TF", "M10_pair", "M10u"} <= set(cell["method"])
    state = X.status(root, designs).set_index(["design", "cell"])
    assert state["stored"].tolist() == [1] * 7 and set(state["params"]) == {"yes"}
    assert state.loc[("m10", "H0_null"), "missing"] == 1084 and state.loc[("ofat3", ""), "missing"] == 99
    cost = X.timing(root, designs)
    wall = X.records(root, block("ofat3")).timing()["wall_seconds"].sum()
    row = cost.designs.set_index("design").loc["ofat3"]
    assert row["replicate_h"] == pytest.approx(wall / 3600) and row["to_run_h"] == pytest.approx(99 * wall / 3600)
    assert row["calibration_s"] == X.calibration_record(root, "ofat3")["seconds"]["total"]
    assert cost.blocks["peak_gb"].between(0.05, 64).all()


# ----------------------------------------------------------------------------- status, timing
def test_status_counts_the_replicates_and_the_parameter_files(root, capsys):
    plant(root, "core", "m10")
    stored(root, block("core"), range(100)), stored(root, block("m10", "H0_late"), [0, 5, 1084])
    stored(root, block("ofat1"), range(4)), stored(root, block("core_n10000"), range(2))
    state = X.status(root, X.select())
    assert state.columns.tolist() == X.STATUS_COLUMNS and state["design"].drop_duplicates().tolist() == list(TIER1)
    assert state.values.tolist()[:7] == [
        [1, "m10", "H0_null", 1085, 0, 1085, "yes"], [1, "m10", "H0_late", 1085, 3, 1082, "yes"],
        [1, "m10", "H0_select", 1085, 0, 1085, "yes"], [1, "m10", "H1_002", 200, 0, 200, "yes"],
        [1, "m10", "H1_005", 200, 0, 200, "yes"], [1, "m10", "H1_010", 200, 0, 200, "yes"],
        [1, "ofat1", "", 100, 4, 96, "no"]]
    assert state.set_index("design").loc["core"].tolist() == [1, "", 100, 100, 0, "yes"]
    assert int(state["R"].sum()) == 5255 == D.n_datasets(1)
    assert cli(root, "status") == 0
    said = capsys.readouterr().out
    assert "107 of 5255 replicates stored in 19 stores; 1 stores complete" in said and "core_n10000" not in said
    assert cli(root, "status", "--tier", "2") == 0
    said = capsys.readouterr().out
    assert "2 of 250 replicates stored in 3 stores; 0 stores complete" in said
    assert said.splitlines()[2].split() == ["2", "core_n10000", "50", "2", "48", "no"]
    assert cli(root, "status", "--design", "ofat1", "core_n10000") == 0
    assert "6 of 150 replicates stored in 2 stores" in capsys.readouterr().out


def test_timing_sums_the_recorded_seconds_and_projects_the_replicates_to_run(root, capsys):
    plant(root, "core", seconds=36.0), plant(root, "m10", seconds=72.0)
    stored(root, block("core"), range(100), wall=18.0, peak=3 * GIB)
    stored(root, block("m10", "H0_null"), range(85), wall=2.0, peak=2 * GIB)
    stored(root, block("m10", "H0_null"), range(85, 185), wall=4.0, peak=GIB)
    stored(root, block("m10", "H1_010"), range(200), wall=None)             # stored without timing
    stored(root, block("ofat3"), range(10), wall=9.0)
    stored(root, block("mimic_AT2_AT1"), range(100), wall=36.0)             # Tier 2: not in the Tier 1 sum
    t = X.timing(root, D.designs())
    assert t.blocks.columns.tolist() == X.BLOCK_COLUMNS and t.designs.columns.tolist() == X.DESIGN_COLUMNS
    blocks = t.blocks.set_index(["design", "cell"])
    null = blocks.loc[("m10", "H0_null")]
    assert (null["stored"], null["replicate_s"], null["peak_gb"], null["to_run"]) == (185, 570.0, 2.0, 900)
    assert null["s_per_replicate"] == pytest.approx(570 / 185) and null["hours"] == pytest.approx(570 / 3600)
    assert null["to_run_h"] == pytest.approx(900 * (570 / 185) / 3600)
    # a store without a timed replicate takes the mean of the stores of its kind of design and tier; none: missing
    assert blocks.loc[("m10", "H0_late"), "to_run_h"] == pytest.approx(1085 * (570 / 185) / 3600)
    assert blocks.loc[("m10", "H1_010"), "to_run_h"] == 0.0 and math.isnan(blocks.loc[("m10", "H1_010"), "peak_gb"])
    assert blocks.loc[("ofat1", ""), "to_run_h"] == pytest.approx(100 * 9.0 / 3600)
    assert blocks.loc[("ofat3", ""), "to_run_h"] == pytest.approx(90 * 9.0 / 3600)
    assert math.isnan(blocks.loc[("mimic_B_plasma", ""), "to_run_h"])           # not from a Tier 2 mimic design
    assert math.isnan(blocks.loc[("core_n10000", ""), "to_run_h"])              # ... nor Tier 2 from the core
    assert blocks.loc[("mimic_AT2_AT1", ""), "to_run_h"] == 0.0
    designs = t.designs.set_index("design")
    core = designs.loc["core"]
    assert (core["replicate_h"], core["calibration_s"], core["hours"], core["to_run_h"]) == (0.5, 36.0, 0.51, 0.0)
    m10 = designs.loc["m10"]
    assert (m10["R"], m10["stored"], m10["to_run"]) == (3855, 385, 3470) and m10["calibration_s"] == 72.0
    assert m10["hours"] == pytest.approx((570 + 72) / 3600) and math.isnan(designs.loc["ofat3", "calibration_s"])
    assert t.tier1_seconds == pytest.approx(100 * 18 + 36 + 570 + 72 + 90) and math.isnan(t.tier1_to_run_h)
    assert not t.tier1_complete
    lines = X.timing_lines(t)
    assert lines[-2] == ("Tier 1 recorded cost: 0.71 process-hours (replicates 0.68, calibration 0.03) in 14 of the "
                         "14 Tier 1 designs; replicates still to run, projected: -; recorded plus projected: -; "
                         "figure of the plan: 68.2 CPU-h (no gate, no reduction)")
    assert lines[-1].startswith("Tier 1 is not complete")
    # a selection whose designs all have a projection, and a complete one
    some = X.timing(root, X.select(names=["core", "ofat3"]))
    assert some.tier1_to_run_h == pytest.approx(90 * 9.0 / 3600) and not some.tier1_complete
    assert "projected: 0.23; recorded plus projected: 0.76;" in X.timing_lines(some)[-2]
    whole = X.timing(root, X.select(names=["core"]))
    assert whole.tier1_complete and X.timing_lines(whole)[-1] == "Tier 1 is complete"
    assert cli(root, "timing", "--design", "core") == 0 and "in 1 of the 14 Tier 1 designs" in capsys.readouterr().out
    assert cli(root, "timing") == 0 and "mimic_AT2_AT1" not in capsys.readouterr().out


# ----------------------------------------------------------------------------- inputs
def changed(table: pd.DataFrame, quantity: str, value) -> pd.DataFrame:
    """The table with the value of the first row of a quantity replaced (a function of the old text, or a text)."""
    out = table.copy()
    i = out.index[out["quantity"] == quantity][0]
    out.loc[i, "value"] = value(out.loc[i, "value"]) if callable(value) else value
    return out


def test_two_tables_of_design_scalars_are_compared_number_by_number():
    base = INP.rows(SYN)
    assert X.compare_tables(base, base.copy()) == []
    # a number within the relative tolerance of 1e-9 agrees, one outside it does not
    assert X.compare_tables(base, changed(base, "s_lib", lambda v: repr(float(v) * (1 + 1e-12)))) == []
    assert X.compare_tables(base, changed(base, "s_lib", lambda v: f"{float(v):.12e}")) == []       # another notation
    off = X.compare_tables(base, changed(base, "s_lib", lambda v: repr(float(v) * (1 + 1e-6))))
    assert len(off) == 1 and off[0].startswith("B_plasma s_lib: value ")
    assert X.compare_tables(base, changed(base, "s_lib", lambda v: repr(float(v) * (1 + 1e-6))), rel_tol=1e-5) == []
    # integers, flags and texts must be equal
    assert len(X.compare_tables(base, changed(base, "N_L", lambda v: str(int(v) + 1)))) == 1
    assert len(X.compare_tables(base, changed(base, "N_L", lambda v: v + ".0"))) == 0
    assert len(X.compare_tables(base, changed(base, "gap_flag", lambda v: "False" if v == "True" else "True"))) == 1
    assert len(X.compare_tables(base, changed(base, "dataset", "elsewhere"))) == 1
    assert len(X.compare_tables(base, changed(base, "q_tf", "nan"))) == 1
    other = base.copy()
    other.loc[other["quantity"] == "N_d", "sha256"] = "0" * 64
    assert len(X.compare_tables(base, other)) == int((base["quantity"] == "N_d").sum())
    # rows that one table lacks, rows in another order, other columns
    donor = base[(base["quantity"] == "N_d") & (base["lineage"] == "AT2_AT1")].iloc[0]
    assert X.compare_tables(base, base.drop(index=donor.name)) == [f"AT2_AT1 N_d[{donor['index']}]: in the table, "
                                                                   "not built"]
    assert X.compare_tables(base.drop(index=donor.name), base) == [f"AT2_AT1 N_d[{donor['index']}]: built, not in "
                                                                   "the table"]
    assert X.compare_tables(base, base.iloc[::-1].reset_index(drop=True)) == ["the rows are in another order"]
    assert X.compare_tables(base, base.rename(columns={"value": "v"}))[0].startswith("columns: ")
    assert X.compare_tables(base, pd.concat([base, base.iloc[:1]]))[0].endswith("occurs twice")


def test_inputs_writes_the_table_and_check_compares_it_with_a_fresh_build(capsys):
    path = INP.table_path()
    assert M.main(["inputs", "--check"]) == 1 and "give the command 'inputs' first" in capsys.readouterr().err
    assert M.main(["inputs"]) == 0 and path.is_file()
    assert capsys.readouterr().out == f"written: {path}\n"
    written = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert written.equals(INP.rows(SYN)) and M.main(["inputs", "--check"]) == 0
    said = capsys.readouterr().out
    assert f"{path.name}: agrees with the table built from the pinned files ({len(written)} rows" in said
    changed(written, "L_med", lambda v: repr(float(v) * (1 + 1e-11))).to_csv(path, index=False, lineterminator="\n")
    assert M.main(["inputs", "--check"]) == 0
    changed(written, "L_med", lambda v: repr(float(v) * 1.001)).to_csv(path, index=False, lineterminator="\n")
    assert M.main(["inputs", "--check"]) == 1
    said = capsys.readouterr().out
    assert "differs from the table built from the pinned files in 1 places" in said and "B_plasma L_med: value" in said


# ----------------------------------------------------------------------------- tables, rules
def stand_ins(monkeypatch, lacking=()):
    """Stand-ins for the tables module and the rules module; ``lacking``: the rows of ``tables.incomplete``."""
    T = SimpleNamespace(seen=[], lacking=list(lacking))
    R = SimpleNamespace(OUTCOMES="sim_leadlag_switch_outcomes", written=[])

    def build(root, designs=None):
        T.seen.append(("build", Path(root), designs))
        return {"incomplete": pd.DataFrame(T.lacking, columns=X.SHORT_COLUMNS)}

    def write_tables(root, out_dir=None, designs=None, *, built=None):
        assert set(built) == {"incomplete"}
        T.seen.append(("write", Path(root), Path(out_dir), designs, (Path(out_dir) / OUTCOMES).exists()))
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "sim_leadlag_core.csv").write_text("cell,n\nM_flat,3\n")
        return [Path(out_dir) / "sim_leadlag_core.csv"]

    def evaluate(found):
        return {4: SimpleNamespace(rule="leadlag.lambda_rule", app_key="app.leadlag_lambda", value=0.1,
                                   outcome="unevaluable"),
                5: SimpleNamespace(rule="leadlag.m7_calls_rule", app_key="app.leadlag_m7_calls", value="descriptive",
                                   outcome="evaluated"),
                6: SimpleNamespace(rule="leadlag.theta_s_rule", app_key="", value="tested", outcome="evaluated")}

    def write(results, path, note=None):
        R.written.append((Path(path), note))
        Path(path).write_text(f"{sorted(results)}\n{note}\n")
        return Path(path)

    T.build, T.write_tables, T.incomplete = build, write_tables, lambda built: built["incomplete"]
    R.read_tables, R.evaluate, R.write = lambda folder: {"folder": Path(folder)}, evaluate, write
    monkeypatch.setitem(sys.modules, "sagmb.sim.leadlag.tables", T)
    monkeypatch.setitem(sys.modules, "sagmb.sim.leadlag.rules", R)
    return T, R


REPORT = "sim_leadlag_m10_indegree.csv"
RULE_BLOCKS = [b for b in D.blocks(1) if b.design in ("m10", "mimic_B_plasma", "fullmimic_B_plasma")]


def plant_report(root) -> Path:
    """An in-degree report written by hand beside the parameter file of the global test."""
    path = X.indegree_file(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("in_degree,n_graph,share_graph,n_reference,share_reference\n1,2,1.0,5,0.5\n")
    return path


def test_tables_writes_the_tables_and_then_the_outcomes_of_the_rules_of_a_complete_run(root, tmp_path, monkeypatch,
                                                                                         capsys):
    T, R = stand_ins(monkeypatch)
    for b in D.blocks(1):
        stored(root, b, range(b.R), wall=None if b.design == "ofat9" else 1.0)
    report = plant_report(root)
    out = tmp_path / "out"
    lines: list[str] = []
    made = X.tables(root, None, out, say=lines.append)
    assert T.seen == [("build", root, None), ("write", root, out, None, False)]    # the tables first: no outcomes yet
    assert made.tables == [out / "sim_leadlag_core.csv", out / REPORT] and len(made.missing) == 0
    assert (out / REPORT).read_bytes() == report.read_bytes()       # the in-degree report, copied byte for byte
    assert sorted(made.outcomes) == [4, 5, 6]
    assert R.written == [(out / OUTCOMES, None)]
    assert lines == [f"written: {out / 'sim_leadlag_core.csv'}", f"written: {out / REPORT}",
                     "entry 4 (leadlag.lambda_rule): app.leadlag_lambda = 0.1 (unevaluable)",
                     "entry 5 (leadlag.m7_calls_rule): app.leadlag_m7_calls = descriptive (evaluated)",
                     "entry 6 (leadlag.theta_s_rule): tested (evaluated)", f"written: {out / OUTCOMES}"]
    # the timing file of every complete store, beside its records
    assert pd.read_csv(root / "core.timing.csv")["wall_seconds"].tolist() == [1.0] * 100
    assert len(pd.read_csv(root / "m10" / "H1_002.timing.csv")) == 200 and (root / "ofat9.timing.csv").exists()
    # the Tier 1 designs, named by their tier or one by one, are no selection: the same call
    assert cli(root, "tables", "--out-dir", str(out), "--tier", "1") == 0
    assert cli(root, "tables", "--out-dir", str(out), "--design", *TIER1) == 0
    assert T.seen[2:] == [("build", root, None), ("write", root, out, None, True)] * 2 and len(R.written) == 3
    assert "2 tables written; 0 designs or cells incomplete" in capsys.readouterr().out
    # the rules alone read the stores; a root other than the default one gets its own tables folder
    assert cli(root, "rules", "--out-dir", str(out)) == 0 and len(T.seen) == 6 and len(R.written) == 4
    assert cli(root, "tables") == 0 and T.seen[-1] == ("write", root, root / "tables", None, False)
    assert sorted(p.name for p in (root / "tables").iterdir()) == ["sim_leadlag_core.csv", REPORT, OUTCOMES]
    assert f"written: {root / 'tables' / OUTCOMES}" in capsys.readouterr().out


def test_the_outcomes_of_the_rules_wait_for_the_designs_that_the_rules_read(root, tmp_path, monkeypatch, capsys):
    assert [d.name for d in X.rule_designs()] == [n for n in D.DESIGNS if n in {b.design for b in RULE_BLOCKS}]
    assert len(RULE_BLOCKS) == 8                                    # six cells of the global test and two designs
    lacking = [("mimic_B_plasma", "", "sim.leadlag.mimic_B_plasma", 249, 250),
               ("ofat3", "", "sim.leadlag.ofat3", 99, 100),
               ("m10", "H1_002", "sim.leadlag.m10.H1_002", 0, 200)]
    T, R = stand_ins(monkeypatch, lacking)
    out = tmp_path / "out"
    lines: list[str] = []
    made = X.tables(root, None, out, say=lines.append)
    assert made.outcomes is None and R.written == [] and not (out / OUTCOMES).exists()
    assert made.tables == [out / "sim_leadlag_core.csv"] and made.tables[0].exists()        # the tables are written
    assert made.missing["label"].tolist() == [row[2] for row in lacking]
    assert lines == ["incomplete: sim.leadlag.mimic_B_plasma (249 of 250 replicates stored)",
                     "incomplete: sim.leadlag.ofat3 (99 of 100 replicates stored)",
                     "incomplete: sim.leadlag.m10.H1_002 (0 of 200 replicates stored)",
                     f"not written: {out / REPORT} (no {X.indegree_file(root)}: the command 'calibrate' writes it)",
                     f"written: {out / 'sim_leadlag_core.csv'}",
                     f"not written: {out / OUTCOMES} (2 designs or cells that the rules read are short of their "
                     "replicates; --partial writes it with a note in every row)"]
    assert cli(root, "tables", "--out-dir", str(out)) == M.INCOMPLETE == 4
    said = capsys.readouterr().out
    assert "1 tables written; 3 designs or cells incomplete" in said and "entry 4" not in said
    # --partial: the outcomes are written with a note for every row, which counts the designs that the rules read
    note = "written from an incomplete run: 2 designs or cells that the rules read are short of their replicates"
    assert cli(root, "tables", "--out-dir", str(out), "--partial") == 0 and R.written == [(out / OUTCOMES, note)]
    said = capsys.readouterr().out
    assert f"written: {out / OUTCOMES} ({note})" in said and "entry 6 (leadlag.theta_s_rule)" in said
    kept = (out / OUTCOMES).read_text()
    assert cli(root, "tables", "--out-dir", str(out)) == M.INCOMPLETE and (out / OUTCOMES).read_text() == kept
    # a design that no rule reads does not hold the outcomes back: they are written without a note, and the
    # command still lists the design and ends with 4 unless --partial
    T.lacking = [lacking[1]]
    capsys.readouterr()
    assert cli(root, "tables", "--out-dir", str(out)) == M.INCOMPLETE and R.written[-1] == (out / OUTCOMES, None)
    said = capsys.readouterr().out
    assert "incomplete: sim.leadlag.ofat3 (99 of 100 replicates stored)" in said and "not written" not in said.replace(
        f"not written: {out / REPORT}", "")
    assert f"written: {out / OUTCOMES}\n" in said and "1 tables written; 1 designs or cells incomplete" in said
    assert cli(root, "tables", "--out-dir", str(out), "--partial") == 0 and R.written[-1] == (out / OUTCOMES, None)
    # one cell of the global test short, everything else complete: no outcome
    T.lacking = [lacking[2]]
    n = len(R.written)
    capsys.readouterr()
    assert cli(root, "tables", "--out-dir", str(out)) == M.INCOMPLETE and len(R.written) == n
    assert "(1 designs or cells that the rules read are short of their replicates;" in capsys.readouterr().out


def test_the_rules_alone_judge_the_stores_of_the_designs_that_they_read(root, tmp_path, monkeypatch, capsys):
    T, R = stand_ins(monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    # nothing stored: every store of Tier 1 is listed, the eight that the rules read hold the outcomes back
    assert X.short(root)["label"].tolist() == [b.label for b in D.blocks(1)]
    assert cli(root, "rules", "--out-dir", str(out)) == M.INCOMPLETE and R.written == []
    said = capsys.readouterr().out
    assert said.count("incomplete: ") == 19 and "(8 designs or cells that the rules read are short" in said
    stored(root, block("ofat4"), range(99))
    assert X.short(root, ["ofat4", "core"]).values.tolist() == [["ofat4", "", "sim.leadlag.ofat4", 99, 100],
                                                                 ["core", "", "sim.leadlag.core", 0, 100]]
    # the designs that the rules read complete but for one replicate of one cell: --partial, with the note
    last = block("m10", "H1_010")
    for b in RULE_BLOCKS:
        stored(root, b, range(b.R - 1 if b.label == last.label else b.R))
    assert cli(root, "rules", "--out-dir", str(out)) == M.INCOMPLETE and R.written == []
    assert cli(root, "rules", "--out-dir", str(out), "--partial") == 0
    assert R.written == [(out / OUTCOMES, "written from an incomplete run: 1 designs or cells that the rules read "
                                          "are short of their replicates")]
    # ... and complete: the outcomes are written without a note whatever else is stored; the other designs are
    # still listed and still give the exit status 4 unless --partial
    stored(root, last, [last.R - 1])
    capsys.readouterr()
    assert cli(root, "rules", "--out-dir", str(out)) == M.INCOMPLETE and R.written[-1] == (out / OUTCOMES, None)
    said = capsys.readouterr().out
    assert said.count("incomplete: ") == 11 and "incomplete: sim.leadlag.ofat4 (99 of 100" in said
    assert "not written" not in said and f"written: {out / OUTCOMES}\n" in said
    assert cli(root, "rules", "--out-dir", str(out), "--partial") == 0 and R.written[-1] == (out / OUTCOMES, None)
    for b in D.blocks(1):
        if b not in RULE_BLOCKS:
            stored(root, b, range(99 if b.design == "ofat4" else 0, b.R))
    assert cli(root, "rules", "--out-dir", str(out)) == 0 and len(R.written) == 4 and T.seen == []


def test_a_selection_of_designs_needs_a_folder_of_its_own_and_writes_no_outcome(root, tmp_path, monkeypatch, capsys):
    T, R = stand_ins(monkeypatch)
    for b in D.blocks(1):
        stored(root, b, range(b.R))
    plant_report(root)
    core, m10 = D.design("core"), D.design("m10")
    # what a selection is: designs other than exactly the Tier 1 designs
    assert X.is_selection([core]) and X.is_selection(D.designs(2)) and X.is_selection(D.designs())
    assert X.is_selection(D.designs(1)[1:]) and X.is_selection(["core_n10000"])
    assert not X.is_selection(None) and not X.is_selection(D.designs(1)) and not X.is_selection(list(D.TIER1)[::-1])
    out, shared = tmp_path / "out", root / "tables"
    # the tables of a selection never go to the tables folder of the root, nor to the committed tables folder
    for folder in (None, shared, shared / ".." / "tables", common.TABLES):
        with pytest.raises(ValueError, match="need a folder of their own"):
            X.tables(root, [core], folder, say=lambda _: None)
        with pytest.raises(ValueError, match="need a folder of their own"):
            X.check_selection("tables", root, [core], folder)
    with pytest.raises(ValueError, match="without a selection of designs"):
        X.rules(root, [m10], out, say=lambda _: None)
    X.check_selection("tables", root, None), X.check_selection("rules", root, D.designs(1))      # no selection
    X.check_selection("tables", root, [core], out)
    for args in (["tables", "--design", "core"], ["tables", "--tier", "2"], ["tables", "--design", "m10", "--partial"],
                 ["tables", "--design", "core", "--out-dir", str(shared)],
                 ["rules", "--design", "m10", "--out-dir", str(out)], ["rules", "--tier", "2", "--partial"]):
        with pytest.raises(SystemExit) as stop:
            M.main([args[0], "--root", str(root), *args[1:]])
        assert stop.value.code == 2, args
    err = capsys.readouterr().err
    assert err.count("need a folder of their own (--out-dir)") == 4
    assert err.count("written from a call without a selection of designs") == 2
    assert T.seen == [] and R.written == [] and not shared.exists() and not out.exists()        # nothing was done
    # in a folder of its own: the tables of the selection, the in-degree report with the global test, no outcome;
    # an outcomes file that lies in the folder is left as it is
    out.mkdir()
    (out / OUTCOMES).write_text("kept\n")
    lines: list[str] = []
    made = X.tables(root, [m10, core], out, partial=True, say=lines.append)
    assert T.seen == [("build", root, ["m10", "core"]), ("write", root, out, ["m10", "core"], True)]
    assert made.outcomes is None and R.written == [] and (out / OUTCOMES).read_text() == "kept\n"
    assert made.tables == [out / "sim_leadlag_core.csv", out / REPORT]
    assert lines[-1] == "no outcome of a rule is written from a selection of designs (2 designs)"
    assert cli(root, "tables", "--design", "core", "--out-dir", str(out)) == 0
    assert T.seen[-1] == ("write", root, out, ["core"], True) and R.written == []
    assert "1 tables written; 0 designs or cells incomplete" in capsys.readouterr().out      # no report without m10
    # a selection short of its replicates: the exit status 4, 0 with --partial, and never an outcome
    T.lacking = [("core_n10000", "", "sim.leadlag.core_n10000", 0, 50)]
    assert cli(root, "tables", "--tier", "2", "--out-dir", str(out)) == M.INCOMPLETE
    assert cli(root, "tables", "--tier", "2", "--out-dir", str(out), "--partial") == 0
    assert R.written == [] and (out / OUTCOMES).read_text() == "kept\n"


def test_a_selection_leaves_the_tables_and_the_outcomes_of_all_designs_as_they_are(root, tmp_path, capsys):
    """The real tables and rules modules on hand-made stores: a folder that holds the tables and the outcomes of
    all designs, then calls with a selection."""
    mimic = records.mimic_rows("mimic_B_plasma", records.MIMIC_REPS, (D.ORACLE, D.GENE_SPLIT))
    records.put(root, "mimic_B_plasma", None, [(records.MIMIC_REPS, mimic)])
    full = [row for row in records.mimic_rows("fullmimic_B_plasma", (0, 1, 2), (D.GENE_SPLIT,), extras=False, seed=7)
            if row["method"] in ("M7", replicate_mimic.DATASET)]
    records.put(root, "fullmimic_B_plasma", None, [((0, 1, 2), full)])
    for name, n, seed in (("H0_null", 6, 3), ("H1_0.02", 4, 4)):
        records.put(root, "m10", name, [(tuple(range(n)), records.m10_rows(D.m10_cell(name), range(n), seed))])
    mono = [{"replicate": r, "method": replicate_mimic.DATASET, "unit": D.ORACLE, "status": "decided",
             "mode": D.ORACLE, "design": "mimic_mono_macro", "n_cells": 4700.0} for r in range(50)]
    records.put(root, "mimic_mono_macro", None, [(tuple(range(50)), mono)])      # a design that no rule reads
    plant_report(root)
    shared, names = root / "tables", [f"{n}.csv" for n in real_tables.TABLES]
    assert cli(root, "tables", "--partial") == 0
    before = {p.name: p.read_bytes() for p in shared.iterdir()}
    assert sorted(before) == sorted(names + [REPORT, OUTCOMES])
    outcomes = pd.read_csv(shared / OUTCOMES)
    note = "written from an incomplete run: 8 designs or cells that the rules read are short of their replicates"
    assert len(outcomes) > 20 and outcomes["note"].str.endswith(note).all()
    assert set(outcomes.loc[outcomes["entry"] == 5, "outcome"]) == {"evaluated"}
    diagnostics = pd.read_csv(shared / f"{real_tables.DIAGNOSTICS}.csv")
    assert set(diagnostics["design"]) == {"mimic_B_plasma", "fullmimic_B_plasma", "mimic_mono_macro", "m10"}
    pooled = pd.read_csv(shared / f"{real_tables.SWITCH_POOLED}.csv")
    assert set(pooled["design"]) == {"mimic_B_plasma", "fullmimic_B_plasma"}
    capsys.readouterr()
    # with a selection and no folder of its own, and for the rules with a selection: exit 2, and nothing changes
    own = tmp_path / "own"
    for args in (("tables", "--design", "mimic_mono_macro"), ("tables", "--design", "mimic_B_plasma", "--partial"),
                 ("tables", "--design", "mimic_mono_macro", "--out-dir", str(shared)), ("tables", "--tier", "2"),
                 ("rules", "--design", "mimic_mono_macro"), ("rules", "--design", "m10", "--partial"),
                 ("rules", "--design", "mimic_mono_macro", "--out-dir", str(own))):
        with pytest.raises(SystemExit) as stop:
            cli(root, *args)
        assert stop.value.code == 2, args
    assert {p.name: p.read_bytes() for p in shared.iterdir()} == before and not own.exists()
    capsys.readouterr()
    # in a folder of its own: the rows of the selection, every other table with its header only, no outcome, and
    # the folder of all designs as it was (the selection is complete: exit 0)
    assert cli(root, "tables", "--design", "mimic_mono_macro", "--out-dir", str(own)) == 0
    said = capsys.readouterr().out
    assert "no outcome of a rule is written from a selection of designs (1 designs)" in said and "entry 4" not in said
    assert sorted(p.name for p in own.iterdir()) == sorted(names)                # no outcomes, no in-degree report
    assert set(pd.read_csv(own / f"{real_tables.DIAGNOSTICS}.csv")["design"]) == {"mimic_mono_macro"}
    for name in (real_tables.SWITCH_INPUTS, real_tables.SWITCH_POOLED, real_tables.SWITCH_PAIRED, real_tables.MIMIC):
        assert (own / f"{name}.csv").read_text() == ",".join(real_tables.COLUMNS[name]) + "\n"
    assert {p.name: p.read_bytes() for p in shared.iterdir()} == before
    assert cli(root, "tables", "--design", "m10", "mimic_B_plasma", "--out-dir", str(own), "--partial") == 0
    assert sorted(p.name for p in own.iterdir()) == sorted(names + [REPORT])     # still no outcome
    assert set(pd.read_csv(own / f"{real_tables.SWITCH_POOLED}.csv")["design"]) == {"mimic_B_plasma"}
    assert {p.name: p.read_bytes() for p in shared.iterdir()} == before
    # the rules alone: judged on the stores of the designs that they read, here short of their replicates
    assert cli(root, "rules") == M.INCOMPLETE and {p.name: p.read_bytes() for p in shared.iterdir()} == before
    assert "(8 designs or cells that the rules read are short of their replicates;" in capsys.readouterr().out
    assert cli(root, "rules", "--partial") == 0
    assert (shared / OUTCOMES).read_bytes() == before[OUTCOMES]                  # the same tables, the same outcomes


# ----------------------------------------------------------------------------- arguments, exit status
def test_wrong_arguments_end_with_status_2(root, tmp_path, capsys):
    for args in (["run", "--root", str(tmp_path / "elsewhere")], ["run", "--root", str(root), "--shard", "2/2"],
                 ["run", "--root", str(root), "--shard", "a"], ["run", "--root", str(root), "--limit", "0"],
                 ["run", "--root", str(root), "--design", "no_design"], ["status", "--root", str(root), "--tier", "3"],
                 ["calibrate", "--root", str(root), "--tier", "1", "--design", "core_n10000"], ["pilot"], []):
        with pytest.raises(SystemExit) as stop:
            M.main(args)
        assert stop.value.code == 2, args
    capsys.readouterr()
    assert M.shard("1/2") == (1, 2) and M.positive("3") == 3
    with pytest.raises(argparse.ArgumentTypeError):
        M.shard("3/2")
    a = M.parser().parse_args(["run"])
    assert (a.shard, a.limit, a.batch, a.no_restart, a.force_busy, a.tier, a.design) == ((0, 1), None, None, False,
                                                                                         False, None, None)
    # without a selection the commands that compute take Tier 1 and the tables commands the module's default
    for command, expected in (("run", list(D.TIER1)), ("calibrate", list(D.TIER1)), ("status", list(D.TIER1)),
                              ("timing", list(D.TIER1)), ("tables", None), ("rules", None), ("inputs", None)):
        found = M.selection(M.parser().parse_args([command]), X)
        assert (None if found is None else [d.name for d in found]) == expected, command
    assert [d.name for d in M.selection(M.parser().parse_args(["tables", "--tier", "2"]), X)] == list(D.TIER2)


def test_the_commands_that_compute_start_again_with_the_thread_caps(monkeypatch):
    started: list = []
    monkeypatch.setattr(os, "execve", lambda path, argv, env: started.append((path, list(argv), env)))
    for v in common.THREAD_VARS:
        monkeypatch.setenv(v, "3")
    M.thread_caps()
    assert started == []                                            # every variable is set: nothing to do
    monkeypatch.delenv("NUMBA_NUM_THREADS")
    M.thread_caps()
    path, argv, env = started[0]
    assert (path, argv) == (sys.executable, [sys.executable, *sys.orig_argv[1:]])
    assert env["NUMBA_NUM_THREADS"] == "2" and env["OMP_NUM_THREADS"] == "3"       # a variable that is set is kept
    assert M.CAPPED == ("calibrate", "run", "tables") and (M.STOPPED, M.INCOMPLETE) == (3, 4)
    assert np.isclose(X.BUDGET_HOURS, 68.2) and X.CHECK_REL_TOL == 1e-9
