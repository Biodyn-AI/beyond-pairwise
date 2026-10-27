"""Single entry point of the SAGMB pipeline: every stage in dependency order, with guards, timings and checks.

Adapted from subproject 24 ``src/r2/reproduce_all.py``: the stage registry moved to ``sagmb.stages``
(declarative, one record per stage, with the freeze and outcome-blindness rules of this project); the input
tracing hook is self-contained here (a ``python -c`` bootstrap instead of a ``sitecustomize`` directory); the
supporting-archive builder lives in ``sagmb.release_check``; the recorded-runtime collector, the table-writer
audit and the refit check are not ported.  Nothing here changes an analysis: every stage runs the documented
commands of its modules, which keep their own seeds and checks.

Running
-------
Each command of a stage runs as ``python -m sagmb.<module> ...`` in a fresh subprocess, one at a time, with
cwd = the repository root, ``PYTHONPATH`` = ``repo/src`` and the thread caps of ``common.thread_env``.
The children also get ``SAGMB_OUT``, ``SAGMB_OUT_EXT``, ``SAGMB_RUN_ID``, with ``--post-hoc``
``SAGMB_POST_HOC``, and ``SAGMB_FORCE_BUSY=1`` (``--force-busy``) or ``SAGMB_WAIT_BUSY=<MIN>`` (``--wait-busy``)
for stages that check the load guard again inside the stage.  The run stops at the first failed or refused stage.

``--trace-inputs`` runs each command through a small bootstrap (``python -c TRACE_BOOTSTRAP <trace file>
<module> <args>``) that installs a ``sys.addaudithook`` hook and then runs the module with ``runpy`` as
``__main__``.  Every ``open`` / ``os.listdir`` / ``os.scandir`` of the process is appended to
``<run log dir>/trace/<NN>_<stage>.txt`` as ``R|W|L <tab> pid <tab> absolute path`` (NN = position in the run,
so file-name order is execution order; first run of a stage only).  ``sagmb.release_check --release-archive``
builds the supporting archive from these files.  Not traced: files opened by C libraries directly (HDF5 via
h5py, Arrow's own file system) and processes the module starts itself.

Guards
------
* Planned stages (``status == "planned"`` in the registry) refuse: a selection that contains one is refused
  before anything runs, as is an implemented stage whose module cannot be found.
* Before a stage with a freeze level: ``common.freeze_guard(level, post_hoc=--post-hoc)``.
* Before a heavy stage: ``common.machine_status()`` (1-minute load <= 8, free memory >= 8 GiB).  A busy
  machine refuses the stage (exit 75), or with ``--wait-busy MIN`` is polled every ``--busy-poll`` seconds
  for up to MIN minutes; ``--force-busy`` skips the guard (recorded in the timing row).

Records
-------
* ``data/sagmb/tables/pipeline_stage_timings.csv``: one appended row per executed stage run (run id, stage,
  mode, start, wall time, peak RSS = the largest ``ru_maxrss`` that ``os.wait4`` reports for the stage's
  command processes, CPU time, exit code, 1-minute load at the start).  ``--no-record`` skips it.
* ``data/sagmb/tables/pipeline_environment.json`` (``--write-environment``; also at the start of every
  recorded run): Python version and environment (kind, name, interpreter path relative to the environment
  prefix), platform, hardware, BLAS and thread settings, imported distributions.  The file is committed, so it
  holds no absolute path of the machine: the environment prefix and the home directory are written as
  ``<prefix>`` and ``~`` wherever they would appear.
* Logs: ``<common.OUT>/pipeline/logs/<run id>/<stage>.log`` and ``run.log``; with ``--repeat-check`` each
  selected stage runs twice and the sha256 of its declared outputs are compared (``repeat_check.csv``; a
  difference makes the run fail; the run-specific tables of ``stages.RUN_SPECIFIC_TABLES`` are never compared).
* ``data/sagmb/tables/MANIFEST.sha256`` (``--write-manifest`` / ``--check-manifest``): sha256 of
  ``data/sagmb/tables/*.csv``, ``configs/sagmb/*.json``, ``data/sagmb/inputs/inputs_manifest.json`` and
  ``paper/sagmb/numbers.tex``, paths relative to the repository root (``shasum -a 256 -c`` works from there).
  Lock and temporary files and the run-specific tables of ``stages.RUN_SPECIFIC_TABLES`` (the list
  ``sagmb.release_check`` uses) are left out, so ``--check-manifest`` after a rerun or a release check tests
  that the tables and the prose numbers were reproduced; ``numbers.tex`` must therefore hold no run-dependent
  macro (a pipeline wall time, say).  The check is stricter than ``shasum -c``: a path listed twice, a path not
  in normal form (``a/./b``, ``a//b``), an absolute path, a path outside the repository root (also through a
  symbolic link), a listed file the manifest does not cover and a covered file that is not listed are all
  problems.  The manifest is written only on request.
* ``requirements-sagmb.lock`` (``--write-requirements``): exact versions of the distributions imported by
  ``src/sagmb`` and ``tests/sagmb``.

Exit codes: 0 ok; 1 a stage failed, a freeze guard refused or a repeat check differed; 2 refused selection
(unknown or planned stage, missing module); 75 a heavy stage refused because the machine stayed busy.

Usage (from the repository root)::

    PYTHONPATH=src python -m sagmb.reproduce_all --list
    PYTHONPATH=src python -m sagmb.reproduce_all --dry-run [--tables-only]
    PYTHONPATH=src python -m sagmb.reproduce_all --only decisions inputs paper_assets     # the S0 stages
    PYTHONPATH=src python -m sagmb.reproduce_all --only decisions --repeat-check
    PYTHONPATH=src python -m sagmb.reproduce_all --tables-only [--trace-inputs]
    PYTHONPATH=src python -m sagmb.reproduce_all --from unitstats --wait-busy 120
    PYTHONPATH=src python -m sagmb.reproduce_all --write-manifest
    PYTHONPATH=src python -m sagmb.reproduce_all --check-manifest
    PYTHONPATH=src python -m sagmb.reproduce_all --write-requirements --write-environment
"""
from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import fcntl
import glob
import importlib.metadata as md
import importlib.util
import math
import os
import platform
import posixpath
import shlex
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

from . import common
from .stages import IMPLEMENTED, PLANNED, RUN_SPECIFIC_TABLES, STAGES, Stage, problems

SRC = Path(__file__).resolve().parents[1]            # repo/src: first entry of the children's PYTHONPATH
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_BUSY = 0, 1, 2, 75
TIMING_COLUMNS = ["run_id", "stage", "mode", "repeat", "started_at", "wall_s", "peak_rss_mib", "cpu_user_s",
                  "cpu_sys_s", "exit_code", "load1_start", "heavy", "forced_busy", "traced", "post_hoc", "git_head",
                  "commands", "log"]
# Single committed files the table manifest covers besides data/sagmb/tables/*.csv and configs/sagmb/*.json
MANIFEST_EXTRA = ("{INPUTS}/inputs_manifest.json", "{PAPER}/numbers.tex")
PLACEHOLDERS = ("REPO", "TABLES", "CONFIGS", "PAPER", "INPUTS", "OUT", "OUT_EXT", "REPORTS")


class PipelineError(Exception):
    """A selection the pipeline refuses before running anything (exit 2)."""


# Paths are read from ``common`` at call time, so that tests can redirect them.
def timings_path() -> Path:
    return common.TABLES / "pipeline_stage_timings.csv"


def environment_path() -> Path:
    return common.TABLES / "pipeline_environment.json"


def manifest_path() -> Path:
    return common.TABLES / "MANIFEST.sha256"


def requirements_path() -> Path:
    return common.REPO / "requirements-sagmb.lock"


def logs_root() -> Path:
    return common.OUT / "pipeline" / "logs"


# =============================================================================================
# Selection and preflight
# =============================================================================================


def select(registry, only=None, from_: str | None = None, skip=(), tables_only: bool = False) -> list[Stage]:
    """The stages to run, in registry order."""
    names = [s.name for s in registry]
    unknown = [n for n in [*(only or []), *([from_] if from_ else []), *(skip or [])] if n not in names]
    if unknown:
        raise PipelineError(f"unknown stage(s) {', '.join(unknown)}; stages: {', '.join(names)}")
    if only and from_:
        raise PipelineError("--only and --from exclude each other")
    if only:
        sel = [s for s in registry if s.name in set(only)]
    elif from_:
        sel = list(registry[names.index(from_):])
    else:
        sel = list(registry)
    sel = [s for s in sel if s.name not in set(skip or [])]
    if tables_only:
        off = [s.name for s in sel if not s.tables_only]
        if only and off:
            raise PipelineError(f"not on the tables-only path: {', '.join(off)}")
        sel = [s for s in sel if s.tables_only]
    if not sel:
        raise PipelineError("no stage selected")
    return sel


def module_missing(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is None
    except (ImportError, ValueError):
        return True


def preflight(sel: list[Stage], tables_only: bool) -> None:
    """Refuse planned stages and implemented stages whose modules are missing, before anything runs."""
    planned = [s for s in sel if s.status == PLANNED]
    if planned:
        impl = [s.name for s in sel if s.status == IMPLEMENTED]
        raise PipelineError(
            "refusing to run: planned stage(s), not implemented yet: "
            + "; ".join(f"{s.name} ({', '.join(s.modules(tables_only))})" for s in planned)
            + (f". The implemented stages of this selection: --only {' '.join(impl)}" if impl else ""))
    missing = [f"{s.name}: {m}" for s in sel for m in s.modules(tables_only) if module_missing(m)]
    if missing:
        raise PipelineError("refusing to run: module(s) not found: " + "; ".join(missing))


# =============================================================================================
# Running one stage
# =============================================================================================


# Run as ``python -c TRACE_BOOTSTRAP <trace file> <module> <args...>`` (--trace-inputs): record the files the
# process opens or lists, then run the module as ``python -m`` would.
TRACE_BOOTSTRAP = r"""
import os, runpy, sys
_out = open(sys.argv[1], "a", buffering=1)
_pid = str(os.getpid())
_WRITE = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC

def _hook(event, args):
    try:
        if event == "open":
            path, mode, flags = args
            write = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool((flags or 0) & _WRITE)
            kind = "W" if write else "R"
        elif event in ("os.listdir", "os.scandir"):
            path, kind = (args[0] if args and args[0] is not None else "."), "L"
        else:
            return
        if path is None or isinstance(path, int):
            return
        _out.write(kind + "\t" + _pid + "\t" + os.path.abspath(os.fsdecode(path)) + "\n")
    except Exception:
        pass

sys.addaudithook(_hook)
_mod = sys.argv[2]
sys.argv = [_mod] + sys.argv[3:]
runpy.run_module(_mod, run_name="__main__", alter_sys=True)
"""


def argv_for(cmd, trace: Path | None = None) -> list[str]:
    if trace is not None:
        return [sys.executable, "-c", TRACE_BOOTSTRAP, str(trace), *cmd]
    return [sys.executable, "-m", *cmd]


def display(cmd) -> str:
    return "python -m " + shlex.join(cmd)


def child_env(run_id: str = "", post_hoc: str | None = None, force_busy: bool = False,
              wait_busy: float = 0.0) -> dict:
    env = common.thread_env()
    rest = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(SRC)]
    env["PYTHONPATH"] = os.pathsep.join([str(SRC)] + rest)
    env["PYTHONUNBUFFERED"] = "1"
    env["SAGMB_OUT"] = str(common.OUT)
    env["SAGMB_OUT_EXT"] = str(common.OUT_EXT)
    env["SAGMB_RUN_ID"] = run_id
    if post_hoc:
        env["SAGMB_POST_HOC"] = post_hoc
    else:
        env.pop("SAGMB_POST_HOC", None)
    # stages that check the load guard again inside the stage (pseudotime, between half-samples) honour these
    env.pop("SAGMB_FORCE_BUSY", None)
    env.pop("SAGMB_WAIT_BUSY", None)
    if force_busy:
        env["SAGMB_FORCE_BUSY"] = "1"
    elif wait_busy:
        env["SAGMB_WAIT_BUSY"] = f"{wait_busy:g}"
    return env


def _maxrss_mib(ru_maxrss: int) -> float:
    # macOS reports ru_maxrss in bytes, Linux in KiB
    return ru_maxrss / 2**20 if sys.platform == "darwin" else ru_maxrss / 1024


def run_command(argv: list[str], log, env: dict, cwd: Path) -> dict:
    """Run one command in a fresh subprocess (stdout and stderr to the open file ``log``).

    ``os.wait4`` gives the exit status and the resource use of the process, including the descendants it
    waited for (peak RSS = the largest of them).
    """
    t0 = time.perf_counter()
    p = subprocess.Popen(argv, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        _, status, ru = os.wait4(p.pid, 0)
    except BaseException:
        p.kill()
        p.wait()
        raise
    p.returncode = os.waitstatus_to_exitcode(status)
    return dict(exit_code=p.returncode, wall_s=time.perf_counter() - t0, peak_rss_mib=_maxrss_mib(ru.ru_maxrss),
                cpu_user_s=ru.ru_utime, cpu_sys_s=ru.ru_stime)


def run_stage(stage: Stage, tables_only: bool, log_path: Path, env: dict, trace: Path | None = None) -> dict:
    """Run the commands of ``stage`` in order, stopping at the first non-zero exit; totals over the commands.

    ``trace``: file that receives the inputs and outputs of the commands (``--trace-inputs``).
    """
    common.ensure_dir(log_path.parent)
    if trace is not None:
        common.ensure_dir(trace.parent)
    started = dt.datetime.now()
    t0 = time.perf_counter()
    tot = dict(exit_code=0, peak_rss_mib=0.0, cpu_user_s=0.0, cpu_sys_s=0.0)
    with open(log_path, "a") as fh:
        for cmd in stage.commands_for(tables_only):
            fh.write(f"# {dt.datetime.now():%Y-%m-%d %H:%M:%S} {display(cmd)}"
                     + (f" (inputs traced to {trace})" if trace is not None else "") + "\n")
            fh.flush()
            r = run_command(argv_for(cmd, trace), fh, env, common.REPO)
            fh.write(f"# exit {r['exit_code']} after {r['wall_s']:.1f} s\n")
            fh.flush()
            tot["peak_rss_mib"] = max(tot["peak_rss_mib"], r["peak_rss_mib"])
            tot["cpu_user_s"] += r["cpu_user_s"]
            tot["cpu_sys_s"] += r["cpu_sys_s"]
            if r["exit_code"] != 0:
                tot["exit_code"] = r["exit_code"]
                break
    tot["wall_s"] = time.perf_counter() - t0
    tot["started_at"] = started.isoformat(timespec="seconds")
    return tot


def freeze_status(level: str, post_hoc: str | None = None) -> tuple[bool, str]:
    try:
        common.freeze_guard(level, post_hoc=post_hoc)
        return True, "ok"
    except common.FreezeError as e:
        return False, str(e)


def _busy_text(st: dict) -> str:
    return (f"load1 {st['load1']:.1f} (max {st['max_load']:g}), free memory {st['free_gb']:.1f} GiB "
            f"(min {st['min_free_gb']:g})")


def machine_guard(name: str, wait_min: float, poll_s: float, say) -> tuple[bool, dict]:
    """Poll ``common.machine_status`` until it is ok, at most ``wait_min`` minutes; (ok, last status)."""
    n = math.ceil(wait_min * 60 / poll_s) if wait_min > 0 else 0
    st: dict = {}
    for i in range(n + 1):
        st = common.machine_status()
        if st["ok"]:
            return True, st
        if i < n:
            say(f"[{name}] machine busy: {_busy_text(st)}; waiting {poll_s:g} s ({i + 1}/{n})")
            time.sleep(poll_s)
    return False, st


# =============================================================================================
# Outputs (repeat check) and the timing table
# =============================================================================================


def resolve_pattern(pattern: str) -> str:
    s = pattern.format(**{k: str(getattr(common, k)) for k in PLACEHOLDERS})
    p = Path(s)
    return str(p if p.is_absolute() else common.REPO / p)


def _rel(p: Path) -> str:
    for root in (common.REPO, common.OUT):
        try:
            return Path(p).relative_to(root).as_posix()
        except ValueError:
            continue
    return str(p)


def run_specific(p: Path) -> bool:
    """A table of ``stages.RUN_SPECIFIC_TABLES`` (rewritten by every run, never compared)."""
    return Path(p).parent == Path(common.TABLES) and Path(p).stem in RUN_SPECIFIC_TABLES


def output_hashes(stage: Stage) -> dict[str, str]:
    """sha256 of every file matched by the stage's output patterns (directories: every file below them)."""
    out: dict[str, str] = {}
    for pat in stage.outputs:
        hits = [Path(h) for h in sorted(glob.glob(resolve_pattern(pat)))]
        files = sorted({f for h in hits for f in ([h] if h.is_file() else h.rglob("*"))
                        if f.is_file() and not run_specific(f)})
        if not files:
            out[pat] = "missing"
        for f in files:
            out[_rel(f)] = common.sha256_file(f)
    return out


def _check_timings_header(path: Path) -> None:
    if path.exists() and path.stat().st_size:
        with open(path, newline="") as fh:
            header = next(csv.reader(fh), [])
        if header != TIMING_COLUMNS:
            raise PipelineError(f"{path}: columns {header} != {TIMING_COLUMNS}; move the old table away")


def append_timings(rows: list[dict], path: Path | None = None) -> Path:
    path = Path(path or timings_path())
    common.ensure_dir(path.parent)
    _check_timings_header(path)
    with open(path, "a", newline="") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            w = csv.DictWriter(fh, fieldnames=TIMING_COLUMNS, lineterminator="\n")
            if fh.tell() == 0:
                w.writeheader()
            for r in rows:
                w.writerow({c: r.get(c, "") for c in TIMING_COLUMNS})
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return path


def read_timings(path: Path | None = None) -> list[dict]:
    path = Path(path or timings_path())
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


# =============================================================================================
# Orchestration
# =============================================================================================


class _Say:
    """Progress lines to stdout and to ``run.log`` of the run."""

    def __init__(self, path: Path | None):
        self.path = path

    def __call__(self, msg: str) -> None:
        line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        print(line, flush=True)
        if self.path is not None:
            common.ensure_dir(self.path.parent)
            with open(self.path, "a") as fh:
                fh.write(line + "\n")


def dry_run(sel: list[Stage], a) -> int:
    mode = "tables-only" if a.tables_only else "full"
    caps = common.thread_env()
    print(f"# dry run ({mode}); cwd {common.REPO}; python -m with PYTHONPATH={SRC}; "
          f"threads {caps['OMP_NUM_THREADS']} per process; nothing is run")
    if any(s.heavy_for(a.tables_only) for s in sel) and not a.force_busy:
        st = common.machine_status()
        then = "would run" if st["ok"] else (f"would wait up to {a.wait_busy:g} min" if a.wait_busy else "would refuse")
        print(f"# machine now: {_busy_text(st)} -> heavy stages {then}")
    for s in sel:
        heavy = "heavy" if s.heavy_for(a.tables_only) else "light"
        fz = "-"
        if s.freeze:
            ok, msg = freeze_status(s.freeze, a.post_hoc)
            fz = f"{s.freeze} ({'ok' if ok else 'REFUSES: ' + msg.split(' (')[0]})"
        state = "PLANNED (a run refuses it)" if s.status == PLANNED else s.status
        if s.status == IMPLEMENTED and any(module_missing(m) for m in s.modules(a.tables_only)):
            state += ", MODULE MISSING"
        print(f"\n== {s.name} [{s.group}; {state}; {heavy}; freeze {fz}; "
              f"tables-only {'yes' if s.tables_only else 'no'}]")
        for c in s.commands_for(a.tables_only):
            print(f"    {display(c)}")
        if s.outputs:
            print(f"    outputs: {', '.join(s.outputs)}")
        if s.note:
            print(f"    # {s.note}")
    planned = [s.name for s in sel if s.status == PLANNED]
    if planned:
        print(f"\n# a run of this selection is refused: planned stages {', '.join(planned)}")
    return EXIT_OK


def list_stages(registry) -> None:
    print(f"{'#':>2}  {'stage':13s} {'status':11s} {'group':11s} {'heavy':5s} {'freeze':6s} {'tables':6s} commands")
    for i, s in enumerate(registry, 1):
        print(f"{i:2d}  {s.name:13s} {s.status:11s} {s.group:11s} {'yes' if s.heavy else 'no':5s} "
              f"{s.freeze or '-':6s} {'yes' if s.tables_only else 'no':6s} "
              + " && ".join(display(c) for c in s.commands))
    impl = [s.name for s in registry if s.status == IMPLEMENTED]
    print(f"implemented: {', '.join(impl) or 'none'}; planned: {sum(s.status == PLANNED for s in registry)}")


def run(a, registry=STAGES) -> int:
    probs = problems(registry)
    if probs:
        raise PipelineError("inconsistent stage registry:\n  " + "\n  ".join(probs))
    sel = select(registry, a.only, a.from_, a.skip, a.tables_only)
    if a.dry_run:
        return dry_run(sel, a)
    preflight(sel, a.tables_only)
    record = not a.no_record
    if record:
        _check_timings_header(timings_path())
    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_dir = logs_root() / run_id
    say = _Say(log_dir / "run.log")
    mode = "tables_only" if a.tables_only else "full"
    say(f"[pipeline] run {run_id} ({mode}): {', '.join(s.name for s in sel)}")
    if record:
        write_environment()
    env = child_env(run_id, a.post_hoc, force_busy=a.force_busy, wait_busy=a.wait_busy)
    head = common.git_head()[:12]
    trace_dir = log_dir / "trace" if a.trace_inputs else None
    if trace_dir is not None:
        say(f"[pipeline] input tracing on: {trace_dir}")
    rc = EXIT_OK
    repeat_rows: list[dict] = []
    for k, s in enumerate(sel, 1):
        if s.freeze:
            ok, msg = freeze_status(s.freeze, a.post_hoc)
            if not ok:
                say(f"[{s.name}] REFUSED by the freeze guard ({s.freeze}): {msg}")
                rc = rc or EXIT_FAIL
                break
        heavy = s.heavy_for(a.tables_only)
        forced = False
        if heavy and a.force_busy:
            forced = True
            say(f"[{s.name}] machine-load guard skipped (--force-busy)")
        elif heavy:
            ok, st = machine_guard(s.name, a.wait_busy, a.busy_poll, say)
            if not ok:
                say(f"[{s.name}] REFUSED: machine busy ({_busy_text(st)}); rerun later, wait with --wait-busy MIN, "
                    "or override with --force-busy")
                rc = rc or EXIT_BUSY
                break
        cmds = " && ".join(display(c) for c in s.commands_for(a.tables_only))
        hashes, failed = [], False
        for rep in range(2 if a.repeat_check else 1):
            lp = log_dir / (f"{s.name}.log" if rep == 0 else f"{s.name}.repeat{rep}.log")
            say(f"[{s.name}] {'repeat: ' if rep else ''}{cmds}")
            load1 = os.getloadavg()[0]
            trace = trace_dir / f"{k:02d}_{s.name}.txt" if (trace_dir is not None and rep == 0) else None
            res = run_stage(s, a.tables_only, lp, env, trace)
            say(f"[{s.name}] exit {res['exit_code']}, {res['wall_s']:.1f} s, peak RSS {res['peak_rss_mib']:.0f} MiB")
            if record:
                append_timings([dict(run_id=run_id, stage=s.name, mode=mode, repeat=rep, started_at=res["started_at"],
                                     wall_s=round(res["wall_s"], 2), peak_rss_mib=round(res["peak_rss_mib"], 1),
                                     cpu_user_s=round(res["cpu_user_s"], 2), cpu_sys_s=round(res["cpu_sys_s"], 2),
                                     exit_code=res["exit_code"], load1_start=round(load1, 2), heavy=heavy,
                                     forced_busy=forced, traced=trace is not None, post_hoc=a.post_hoc or "",
                                     git_head=head, commands=cmds,
                                     log=_rel(lp))])
            if res["exit_code"] != 0:
                say(f"[{s.name}] FAILED; see {lp}")
                rc = rc or EXIT_FAIL
                failed = True
                break
            if a.repeat_check:
                hashes.append(output_hashes(s))
        if failed:
            break
        if a.repeat_check:
            outs = sorted(set(hashes[0]) | set(hashes[1]))
            rows = [dict(stage=s.name, output=o, sha256_run1=hashes[0].get(o, "absent"),
                         sha256_run2=hashes[1].get(o, "absent"),
                         identical=hashes[0].get(o, "absent") == hashes[1].get(o, "absent")) for o in outs]
            repeat_rows += rows
            bad = [r["output"] for r in rows if not r["identical"]]
            absent = [r["output"] for r in rows if r["identical"] and r["sha256_run1"] == "missing"]
            if not rows:
                say(f"[{s.name}] repeat check: no declared outputs")
            elif bad:
                say(f"[{s.name}] repeat check: OUTPUTS DIFFER: {', '.join(bad)}")
                rc = rc or EXIT_FAIL
            else:
                say(f"[{s.name}] repeat check: {len(rows) - len(absent)} file(s) byte-identical"
                    + (f"; declared but not written: {', '.join(absent)}" if absent else ""))
    if a.repeat_check:
        p = log_dir / "repeat_check.csv"
        common.ensure_dir(p.parent)
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["stage", "output", "sha256_run1", "sha256_run2", "identical"],
                               lineterminator="\n")
            w.writeheader()
            w.writerows(repeat_rows)
        say(f"[pipeline] repeat check -> {p}")
    say(f"[pipeline] run {run_id} finished: exit {rc}")
    return rc


# =============================================================================================
# Manifest
# =============================================================================================


def _transient(name: str) -> bool:
    return name.startswith(".") or any(part in ("lock", "tmp") for part in name.split(".")[1:])


def _rel_in(p: Path, root: Path) -> str:
    """``p`` relative to ``root`` (posix); PipelineError when it lies outside ``root``, also through a link."""
    try:
        rel = Path(p).relative_to(root).as_posix()
        Path(p).resolve().relative_to(Path(root).resolve())
    except ValueError:
        raise PipelineError(f"{p} lies outside the repository root {root}") from None
    return rel


def manifest_files(root: Path | None = None, tables: Path | None = None, configs: Path | None = None,
                   extra=None) -> list[Path]:
    """The files the manifest covers, sorted by their path relative to ``root``.

    ``tables/*.csv`` without the run-specific tables, ``configs/*.json``, and the single files ``extra``
    (default: ``MANIFEST_EXTRA``) that exist; lock and temporary files never.
    """
    root, tables = Path(root or common.REPO), Path(tables or common.TABLES)
    extra = [Path(resolve_pattern(e)) for e in MANIFEST_EXTRA] if extra is None else [Path(e) for e in extra]
    files = [*tables.glob("*.csv"), *Path(configs or common.CONFIGS).glob("*.json"), *extra]
    keep = {p for p in files if p.is_file() and not _transient(p.name)
            and not (p.parent == tables and p.stem in RUN_SPECIFIC_TABLES)}
    return sorted(keep, key=lambda p: _rel_in(p, root))


def write_manifest(path: Path | None = None, root: Path | None = None, tables: Path | None = None,
                   configs: Path | None = None, extra=None) -> Path:
    path, root = Path(path or manifest_path()), Path(root or common.REPO)
    files = manifest_files(root, tables, configs, extra)
    lines = [f"{common.sha256_file(p)}  {_rel_in(p, root)}" for p in files]
    common.ensure_dir(path.parent)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(ln + "\n" for ln in lines))
    os.replace(tmp, path)
    return path


_HEX = frozenset("0123456789abcdef")


def _path_problem(rel: str, root: Path) -> str:
    """Why ``rel`` is not a path that ``write_manifest`` writes ('' when it is one)."""
    if rel.startswith("/"):
        return "absolute path"
    norm = posixpath.normpath(rel)
    if norm != rel:                                 # a/./b, a//b, a/../b, trailing slash: aliases of a path
        return f"path not in normal form (normal form {norm})"
    if rel == ".." or rel.startswith("../"):
        return "path outside the repository root"
    p = Path(root) / rel
    if p.exists():
        try:
            p.resolve().relative_to(Path(root).resolve())
        except ValueError:
            return "path outside the repository root (through a symbolic link)"
    return ""


def check_manifest(path: Path | None = None, root: Path | None = None, tables: Path | None = None,
                   configs: Path | None = None, extra=None) -> list[str]:
    """Problems (empty: the manifest lists every covered file exactly once, with its current checksum, and
    nothing else).

    Stricter than ``shasum -a 256 -c``, which accepts a path listed twice (keeping no single answer for it),
    aliases such as ``a/./b`` and paths outside the root.
    """
    path, root = Path(path or manifest_path()), Path(root or common.REPO)
    if not path.exists():
        return [f"{path} missing; write it with --write-manifest"]
    covered = {_rel_in(p, root) for p in manifest_files(root, tables, configs, extra)}
    listed: dict[str, tuple[int, str]] = {}
    probs = []
    for i, ln in enumerate(path.read_text().splitlines(), 1):
        if not ln.strip():
            continue
        h, sep, rel = ln.partition("  ")
        h = h.lower()
        if not sep or len(h) != 64 or not set(h) <= _HEX or not rel:
            probs.append(f"malformed line {i}: {ln!r}")
            continue
        bad = _path_problem(rel, root)
        if bad:
            probs.append(f"line {i}: {bad}: {rel}")
            continue
        if rel in listed:
            j, first = listed[rel]
            probs.append(f"line {i}: listed more than once: {rel} (first on line {j}"
                         + (", with a different checksum)" if h != first else ")"))
            continue
        listed[rel] = (i, h)
    for rel, (_, h) in listed.items():
        p = root / rel
        if not p.is_file():
            probs.append(f"missing: {rel}")
        elif rel not in covered:
            probs.append(f"not covered: {rel} (lock, temporary or run-specific file, or not among the covered "
                         "files)")
        elif common.sha256_file(p) != h:
            probs.append(f"checksum differs: {rel}")
    probs += [f"not in manifest: {rel}" for rel in sorted(covered - set(listed))]
    return probs


# =============================================================================================
# Requirements and environment
# =============================================================================================
IMPLICIT = {"pyarrow": ("read_parquet", "to_parquet")}   # used through pandas without an import


def _source_files(roots=None) -> list[Path]:
    roots = roots or [SRC / "sagmb", common.REPO / "tests" / "sagmb"]
    return sorted(f for r in roots if Path(r).is_dir() for f in Path(r).rglob("*.py"))


def imported_modules(roots=None) -> set[str]:
    """Top-level non-stdlib module names imported by the source files (absolute imports only)."""
    mods: set[str] = set()
    for f in _source_files(roots):
        try:
            tree = ast.parse(f.read_text())
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods.update(x.name.split(".")[0] for x in n.names)
            elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                mods.add(n.module.split(".")[0])
    return mods - set(sys.stdlib_module_names) - {"sagmb", "__future__"}


# import name -> distribution name where they differ and the distribution has no top_level.txt
ALIASES = {"PIL": "pillow", "sklearn": "scikit-learn", "yaml": "PyYAML", "skimage": "scikit-image",
           "Bio": "biopython", "umap": "umap-learn", "cv2": "opencv-python"}


@lru_cache(maxsize=1)
def _packages_distributions() -> dict:
    return md.packages_distributions()


def module_distributions(module: str) -> list[str]:
    """Installed distributions that provide the top-level ``module``.

    ``packages_distributions`` reads only top_level.txt on Python 3.10, which conda builds of numpy and pandas
    lack; then the distribution named like the module (or by ``ALIASES``) is used.  Scanning the file lists of
    every installed distribution instead takes minutes on a large environment.
    """
    dists = _packages_distributions().get(module)
    if dists:
        return sorted(set(dists))
    for name in dict.fromkeys(n for n in (ALIASES.get(module), module, module.replace("_", "-")) if n):
        try:
            return [md.distribution(name).metadata["Name"]]
        except md.PackageNotFoundError:
            continue
    return []


def imported_distributions(roots=None) -> tuple[dict[str, str], list[str]]:
    """({distribution: version}, imported modules that are neither installed distributions nor local files)."""
    local = {f.stem for f in _source_files(roots)}          # e.g. tests importing a sibling helper module
    out, missing = {}, []
    for m in sorted(imported_modules(roots) - local):
        dists = module_distributions(m)
        if not dists:
            missing.append(m)
        for d in dists:
            try:
                out[d] = md.version(d)
            except md.PackageNotFoundError:
                missing.append(m)
    me = Path(__file__).resolve()
    text = "".join(f.read_text(errors="replace") for f in _source_files(roots) if f.resolve() != me)
    for d, kws in IMPLICIT.items():
        if any(k in text for k in kws):
            try:
                out[d] = md.version(d)
            except md.PackageNotFoundError:
                pass
    return dict(sorted(out.items(), key=lambda kv: kv[0].lower())), sorted(set(missing))


def write_requirements(path: Path | None = None, roots=None) -> Path:
    path = Path(path or requirements_path())
    dists, missing = imported_distributions(roots)
    lines = ["# Exact versions of the distributions imported by src/sagmb and tests/sagmb (SAGMB pipeline).",
             "# Generated by: PYTHONPATH=src python -m sagmb.reproduce_all --write-requirements",
             f"# Python {platform.python_version()} ({platform.python_implementation()}), "
             f"{sys.platform}-{platform.machine()}",
             "# Install: python -m pip install -r requirements-sagmb.lock"]
    lines += [f"# imported but no installed distribution found: {m}" for m in missing]
    lines += [f"{d}=={v}" for d, v in dists.items()]
    common.ensure_dir(path.parent)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, path)
    return path


def _sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


BLAS_BUILD_KEYS = ("name", "found", "version", "detection method", "openblas configuration")   # no directories


def _blas_info() -> dict:
    info: dict = {}
    try:
        import numpy as np
        cfg = np.show_config(mode="dicts")
        info["numpy"] = np.__version__
        deps = cfg.get("Build Dependencies") or {}
        info["numpy_build"] = {k: {f: v for f, v in (deps.get(k) or {}).items() if f in BLAS_BUILD_KEYS}
                               for k in ("blas", "lapack")}
    except Exception as e:                          # older numpy: no dict mode
        info["numpy_build"] = f"unavailable ({e.__class__.__name__})"
    try:
        from threadpoolctl import threadpool_info
        info["runtime_orchestrator"] = [{k: d.get(k) for k in ("user_api", "internal_api", "version", "num_threads",
                                                                "threading_layer", "architecture")}
                                        for d in threadpool_info()]
    except ImportError:
        info["runtime_orchestrator"] = "threadpoolctl not installed"
    return info


def python_environment() -> dict:
    """Kind and name of the Python environment and the interpreter path relative to its prefix.

    Recorded instead of ``sys.executable`` / ``sys.prefix``, which hold the private home path.  A conda
    environment is named by its directory under ``envs/`` (``base`` for the root installation): running
    ``<env>/bin/python`` directly leaves ``CONDA_DEFAULT_ENV`` at the shell's environment.
    """
    prefix = Path(sys.prefix)
    if (prefix / "conda-meta").is_dir():
        kind, name = "conda", (prefix.name if prefix.parent.name == "envs" else "base")
    elif sys.prefix != sys.base_prefix:
        kind, name = "venv", prefix.name
    else:
        kind, name = "system", ""
    exe = Path(sys.executable)
    try:
        interpreter = exe.relative_to(prefix).as_posix()
    except ValueError:
        interpreter = exe.name
    return {"kind": kind, "name": name, "interpreter": interpreter, "python": platform.python_version()}


def scrub_paths(obj, subs=None):
    """``obj`` with the machine's private path prefixes replaced in every string (for committed records).

    Default ``subs``: the environment prefix -> ``<prefix>``, the base prefix -> ``<base_prefix>``, the
    repository root -> ``<repo>``, the home directory -> ``~``; the longest prefix is replaced first.
    """
    if subs is None:                                # later entries win when two prefixes are equal
        subs = {os.path.expanduser("~"): "~", str(common.REPO): "<repo>", sys.base_prefix: "<base_prefix>",
                sys.prefix: "<prefix>"}
        subs = {k: v for k, v in subs.items() if k and k not in ("/", "~")}
    order = sorted(subs, key=len, reverse=True)
    if isinstance(obj, str):
        for k in order:
            obj = obj.replace(k, subs[k])
        return obj
    if isinstance(obj, dict):
        return {scrub_paths(k, subs): scrub_paths(v, subs) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub_paths(v, subs) for v in obj]
    return obj


def environment_info() -> dict:
    info = {"written": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "git_head": common.git_head(),
            "python": platform.python_version(), "implementation": platform.python_implementation(),
            "python_environment": python_environment(), "platform": platform.platform(),
            "machine": platform.machine(), "cpu_count": os.cpu_count()}
    if sys.platform == "darwin":
        for k in ("machdep.cpu.brand_string", "hw.physicalcpu", "hw.perflevel0.physicalcpu",
                  "hw.perflevel1.physicalcpu", "hw.memsize"):
            info[k] = _sh(["sysctl", "-n", k])
        info["os"] = " ".join(_sh(["sw_vers", f"-{k}"]) for k in ("productName", "productVersion", "buildVersion"))
    env = child_env()
    info["threads_children"] = {v: env[v] for v in common.THREAD_VARS}
    info["max_heavy_processes"] = common.PRESPECIFIED["shared"]["max_heavy_processes"]
    info["execution"] = "one stage command at a time, each in a fresh subprocess"
    info["blas"] = _blas_info()
    try:
        info["machine_status"] = common.machine_status()
    except Exception as e:
        info["machine_status"] = f"unavailable ({e.__class__.__name__})"
    info["distributions"], info["imports_without_distribution"] = imported_distributions()
    return scrub_paths(info)


def write_environment(path: Path | None = None) -> Path:
    path = Path(path or environment_path())
    common.write_json(environment_info(), path)
    return path


# =============================================================================================
# CLI
# =============================================================================================


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m sagmb.reproduce_all", description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sel = ap.add_argument_group("selection")
    sel.add_argument("--only", nargs="+", metavar="STAGE", help="run only these stages (in pipeline order)")
    sel.add_argument("--from", dest="from_", metavar="STAGE", help="start at this stage")
    sel.add_argument("--skip", nargs="+", metavar="STAGE", default=[], help="leave out these stages")
    sel.add_argument("--tables-only", action="store_true",
                     help="only the stages that rebuild the tables from stored outputs (their tables commands)")
    run_ = ap.add_argument_group("running")
    run_.add_argument("--dry-run", action="store_true", help="print the plan, guards and commands; run nothing")
    run_.add_argument("--repeat-check", action="store_true",
                      help="run each selected stage twice and compare the sha256 of its declared outputs")
    run_.add_argument("--force-busy", action="store_true", help="skip the machine-load guard of heavy stages")
    run_.add_argument("--wait-busy", type=float, default=0.0, metavar="MIN",
                      help="wait up to MIN minutes for the machine-load guard (default 0: refuse at once)")
    run_.add_argument("--busy-poll", type=float, default=60.0, metavar="S", help="poll interval while waiting")
    run_.add_argument("--post-hoc", metavar="ROW_ID",
                      help="id of an existing post_hoc decision-log row; passed to freeze_guard and exported to the "
                           "stages as SAGMB_POST_HOC")
    run_.add_argument("--trace-inputs", action="store_true",
                      help="record the files every stage opens or lists (<run log dir>/trace/, for the supporting "
                           "archive of sagmb.release_check)")
    run_.add_argument("--no-record", action="store_true", help="do not write the timing table or the environment")
    ut = ap.add_argument_group("utilities (no stage is run)")
    ut.add_argument("--list", action="store_true", help="list every stage of the registry")
    ut.add_argument("--write-manifest", action="store_true")
    ut.add_argument("--check-manifest", action="store_true")
    ut.add_argument("--write-requirements", action="store_true")
    ut.add_argument("--write-environment", action="store_true")
    return ap


def main(argv=None, registry=None) -> int:
    a = build_parser().parse_args(argv)
    registry = STAGES if registry is None else registry
    try:
        if a.list or a.write_manifest or a.check_manifest or a.write_requirements or a.write_environment:
            return utilities(a, registry)
        return run(a, registry)
    except PipelineError as e:
        print(f"reproduce_all: {e}", file=sys.stderr)
        return EXIT_USAGE


def utilities(a, registry) -> int:
    rc = EXIT_OK
    if a.list:
        list_stages(registry)
    if a.write_requirements:
        print(write_requirements())
    if a.write_environment:
        print(write_environment())
    if a.write_manifest:
        p = write_manifest()
        print(f"{p}: {sum(1 for ln in p.read_text().splitlines() if ln)} files")
    if a.check_manifest:
        probs = check_manifest()
        print("manifest ok" if not probs else "\n".join(probs))
        rc = EXIT_FAIL if probs else rc
    return rc


if __name__ == "__main__":
    sys.exit(main())
