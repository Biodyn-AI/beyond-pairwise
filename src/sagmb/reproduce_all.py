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
``SAGMB_POST_HOC``, ``SAGMB_FORCE_BUSY=1`` (``--force-busy``) or ``SAGMB_WAIT_BUSY=<MIN>`` (``--wait-busy``)
for stages that check the load guard again inside the stage, ``SAGMB_ALLOW_DIRTY=1`` with ``--allow-dirty``, and
the dirty guard's state at the start of the stage run (``git_env``: ``SAGMB_GIT_HEAD``, ``SAGMB_GIT_DIRTY_CODE``,
``SAGMB_GIT_CODE_SHA256``), which ``stage_git_state`` returns to a stage that records the code it ran.  The run
stops at the first failed or refused stage.

``--stage-args STAGE=ARGS`` (repeatable) appends ARGS (split as a shell would) to every command of a selected
stage, e.g. ``pseudotime=--restart-halves`` to discard stored half-samples of another protocol, or
``extract=--force`` to re-extract complete layers in a repeat check.  The commands column of the timing rows and
the logs show the extended commands.  The machine-load options are the pipeline's own and are refused there, also
abbreviated: a prefix that the stage's argparse would expand to one (``--force`` for a stage without a
``--force`` option) is refused (``stage_owned_option``).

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
* Frozen stages: once the freeze that a stage is frozen after (``frozen_after``; pin_inputs after F1) is written,
  every run takes the stage's tables commands, light, on the full path too (``frozen_view``; the freeze file is read
  with ``common.read_freeze`` when the selection is made), because its full commands refuse to overwrite the frozen
  outputs.  The dry run, the preflight, the guards below and the timing rows all see these commands.  On the full
  path a freeze file that cannot be read refuses such a stage before anything runs (exit 2); the tables-only path,
  which takes the tables commands anyway, does not read it.
* Before a stage with a freeze level: ``common.freeze_guard(level, post_hoc=--post-hoc)``.
* Before a heavy stage: ``common.machine_status()`` (1-minute load <= 8, free memory >= 8 GiB).  A busy
  machine refuses the stage (exit 75), or with ``--wait-busy MIN`` is polled every ``--busy-poll`` seconds
  for up to MIN minutes; ``--force-busy`` skips the guard (recorded in the timing row).
* Dirty guard: a heavy stage runs only on committed code.  ``git_record`` reads the git state at the start of
  every stage run (after the other guards); the stage is refused (exit 3) when the working tree differs from
  the head in a file that counts as code (``code_changes``: any changed, deleted or untracked, not ignored file
  except those under ``data/sagmb/tables``, the requirements lock and the declared outputs of the registry
  inside the repository, which the pipeline itself writes).  The same test runs before anything else when the
  selection holds a heavy stage, so a dirty tree is refused before a light stage has run.  ``--allow-dirty`` or
  ``SAGMB_ALLOW_DIRTY=1`` overrides it (recorded in the timing row, the changed files listed in ``run.log``, the
  code that ran identified by the head and ``code_sha256``).  Outside a git checkout (a release copy) the state
  is unknown, recorded empty, and nothing is refused.

Records
-------
* ``data/sagmb/tables/pipeline_stage_timings.csv``: one appended row per executed stage run (run id, stage,
  mode, start, wall time, peak RSS = the largest ``ru_maxrss`` that ``os.wait4`` reports for the stage's
  command processes, CPU time, exit code, 1-minute load at the start, and the code at the start of the stage:
  ``git_head`` (12 characters) and the dirty guard's ``dirty_code``, ``code_sha256`` (a SHA-256 over the paths
  and content of the uncommitted code files, empty on committed code) and ``allow_dirty``).  The whole-tree state of
  ``common.git_state()`` (dirty flag, digest of ``git status --porcelain``) is not a column: inside a recorded
  run it always lists the driver's own records (the committed pipeline_environment.json is rewritten before the
  first stage, the timing table after each), whatever the code.  A table with the header of
  ``OLD_TIMING_COLUMNS`` (written before the git state columns) is migrated in place at the next append: the
  new columns are empty in its rows, every old value is kept.  ``--no-record`` skips the table.
* ``data/sagmb/tables/pipeline_environment.json`` (``--write-environment``; also at the start of every
  recorded run, and rewritten at the start of every stage run): Python version and environment (kind, name,
  interpreter path relative to the environment prefix), platform, hardware, BLAS and thread settings, imported
  distributions, ``written`` (the time of the last write), the git state when the record is built (``git_*``:
  ``git_record``; a run builds it once, at the driver start, before it has written anything), and for a run
  ``run.stages``: the head (full) and the dirty guard's state at the start of every stage run.  The file is
  committed, so it holds no absolute path of the machine: the environment prefix and the home directory are
  written as ``<prefix>`` and ``~`` wherever they would appear.
* Logs: ``<common.OUT>/pipeline/logs/<run id>/<stage>.log`` and ``run.log``; with ``--repeat-check`` each
  selected stage runs twice and the identities of its declared outputs are compared (``repeat_check.csv``; a
  difference makes the run fail; the run-specific tables of ``stages.RUN_SPECIFIC_TABLES`` and file-system
  debris (``stages.is_junk``) are never compared).  The identity of a file is the SHA-256 of its bytes; that of
  an HDF5 file (``.h5``, ``.hdf5``) is ``h5_content_sha256``, a hash of its datasets and attributes, because its
  bytes depend on chunking, compression and the write history (``--target-nnz``, resumed passes).  A stage
  that reuses complete outputs (extract) compares them with themselves unless it is told to recompute them
  (``--stage-args extract=--force``).
* ``data/sagmb/tables/MANIFEST.sha256`` (``--write-manifest`` / ``--check-manifest``): sha256 of
  ``data/sagmb/tables/*.csv``, ``configs/sagmb/*.json``, ``data/sagmb/inputs/inputs_manifest.json`` and
  ``paper/sagmb/numbers.tex``, paths relative to the repository root (``shasum -a 256 -c`` works from there).
  Lock and temporary files, file-system debris and the run-specific tables of ``stages.RUN_SPECIFIC_TABLES``
  (the lists ``sagmb.release_check`` uses) are left out, so ``--check-manifest`` after a rerun or a release
  check tests that the tables and the prose numbers were reproduced; ``numbers.tex`` must hold no run-dependent
  macro (a pipeline wall time, say).  The check is stricter than ``shasum -c``: a path listed twice, a path not
  in normal form (``a/./b``, ``a//b``), an absolute path, a path outside the repository root (also through a
  symbolic link), a listed file the manifest does not cover and a covered file that is not listed are all
  problems.  The manifest is written only on request.
* ``requirements-sagmb.lock`` (``--write-requirements``): exact versions (``name==version``, sorted by name) of
  the distributions imported by ``src/sagmb`` and ``tests/sagmb``, of those that a prespecified key pins
  whether or not a module imports them (``PINNED``: memento-de 0.1.3 for cond.memento), and of the runtime
  dependencies that a pinned distribution declares.  A pinned line follows a comment that records the wheel and
  its SHA-256 (``# memento-de (cond.memento): wheel memento_de-0.1.3-py3-none-any.whl sha256=<hex>``), a record
  that pip does not check (pip's ``--hash`` option would require a hash on every line; the lock holds no URL).
  Once a module imports a pinned distribution, the pinned entry replaces the imported one.  A declared
  dependency (``declared_dependencies``) is a Requires-Dist entry of the installed pinned distribution that
  needs no extra and whose environment marker, if any, holds in the running interpreter, first level only (not
  its own dependencies); it is pinned at its installed version, and when the lock does not already pin it its
  line ends with ``# declared dependency of memento-de``.  The lock is refused (exit 2, nothing written;
  ``pinned_problems``) when a pinned distribution is not installed, is installed at another version, or its
  ``direct_url.json`` (PEP 610) records an install from another archive, from an archive without a SHA-256 or
  from no archive (a directory, a VCS checkout); an install that leaves no ``direct_url.json`` (from an index,
  or by a tool that writes none) is checked by its version only.  It is also refused when a declared dependency
  is not installed or its installed version does not satisfy the declared specifier (``declared_dependencies``).
  The F1 freeze note cites the SHA-256 of the lock (cond.memento), so once ``configs/sagmb/freeze.json`` records F1
  (``common.read_freeze``) an existing lock is kept: it is overwritten only with ``--after-freeze-row ROW_ID``, the
  id (one line, as pip splits the file) of a decision-log row dated on a later day than the F1 freeze and not
  ``superseded`` (``lock_rewrite_row``), and the rewritten lock's header records the row (id, status, date, the
  freeze date) and the command.  Without the row, with a row that fails those tests or whose status is not one of
  the decision log's, with a row named before F1 and with an unreadable freeze file or decision log the lock is
  refused (exit 2, nothing written).  A lock that does not exist needs no row; one named all the same is checked
  as for an existing lock and recorded in the header (the lock that the F1 note cites was removed, and the header
  records the row under which it was replaced).

Exit codes: 0 ok; 1 a stage failed, a freeze guard refused or a repeat check differed; 2 refused selection
(unknown or planned stage, missing module, malformed ``--stage-args``, an unreadable freeze file for a frozen stage)
or a refused requirements lock; 3 a heavy stage refused on a working tree with uncommitted code; 75 a heavy stage
refused because the machine stayed busy.

Usage (from the repository root)::

    PYTHONPATH=src python -m sagmb.reproduce_all --list
    PYTHONPATH=src python -m sagmb.reproduce_all --dry-run [--tables-only]
    PYTHONPATH=src python -m sagmb.reproduce_all --only decisions inputs paper_assets     # the S0 stages
    PYTHONPATH=src python -m sagmb.reproduce_all --only extract marginals pseudotime g1_summary --wait-busy 600 \\
        --stage-args pseudotime=--restart-halves                                       # the S1 rerun after G1
    PYTHONPATH=src python -m sagmb.reproduce_all --only pin_inputs --wait-busy 600     # the pinning (after F1: check)
    PYTHONPATH=src python -m sagmb.reproduce_all --tables-only --only pin_inputs       # its check (light)
    PYTHONPATH=src python -m sagmb.reproduce_all --only decisions --repeat-check
    PYTHONPATH=src python -m sagmb.reproduce_all --tables-only [--trace-inputs]
    PYTHONPATH=src python -m sagmb.reproduce_all --from unitstats --wait-busy 120
    PYTHONPATH=src python -m sagmb.reproduce_all --write-manifest
    PYTHONPATH=src python -m sagmb.reproduce_all --check-manifest
    PYTHONPATH=src python -m sagmb.reproduce_all --write-requirements --write-environment
    PYTHONPATH=src python -m sagmb.reproduce_all --write-requirements --after-freeze-row ROW_ID    # after F1
"""
from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import fcntl
import fnmatch
import glob
import hashlib
import importlib.metadata as md
import importlib.util
import io
import json
import math
import os
import platform
import posixpath
import re
import shlex
import subprocess
import sys
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from . import common
from .decisions import STATUSES as LOG_STATUSES, read_log
from .stages import IMPLEMENTED, PLANNED, RUN_SPECIFIC_TABLES, STAGES, Stage, is_junk, problems

SRC = Path(__file__).resolve().parents[1]            # repo/src: first entry of the children's PYTHONPATH
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_DIRTY, EXIT_BUSY = 0, 1, 2, 3, 75
GIT_COLUMNS = ["dirty_code", "code_sha256", "allow_dirty"]              # after git_head (2026-10-27)
TIMING_COLUMNS = ["run_id", "stage", "mode", "repeat", "started_at", "wall_s", "peak_rss_mib", "cpu_user_s",
                  "cpu_sys_s", "exit_code", "load1_start", "heavy", "forced_busy", "traced", "post_hoc", "git_head",
                  *GIT_COLUMNS, "commands", "log"]
# headers of earlier versions of the timing table, migrated by append_timings (new columns empty in old rows)
OLD_TIMING_COLUMNS = ([c for c in TIMING_COLUMNS if c not in GIT_COLUMNS],)
# options of this driver that a stage also has; refused in --stage-args, so that the timing rows record them
PIPELINE_OWNED_ARGS = ("--force-busy", "--wait-busy")
# the dirty guard's state at the start of a stage run, exported to its subprocesses (git_env, stage_git_state)
STAGE_GIT_VARS = ("SAGMB_GIT_HEAD", "SAGMB_GIT_DIRTY_CODE", "SAGMB_GIT_CODE_SHA256")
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


@lru_cache(maxsize=None)
def module_options(module: str) -> frozenset[str]:
    """The option strings (``-x``, ``--name``) that the source of ``module`` passes to an ``add_argument`` call,
    read with ``ast`` (the module is not imported); empty when its source cannot be found or parsed."""
    try:
        tree = ast.parse(Path(importlib.util.find_spec(module).origin).read_text())
    except (ImportError, ValueError, AttributeError, TypeError, OSError, SyntaxError):
        return frozenset()
    return frozenset(a.value for n in ast.walk(tree)
                     if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument"
                     for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str)
                     and a.value.startswith("-"))


def stage_owned_option(token: str, stage_options) -> str:
    """The option of ``PIPELINE_OWNED_ARGS`` that the stage argument ``token`` would set ('' for none).

    The option itself (also as ``--opt=value``), or an abbreviation of it: the stages' parsers keep argparse's
    ``allow_abbrev``, so a prefix that is not itself one of ``stage_options`` reaches the stage as the owned option
    (``--force`` -> ``--force-busy`` in a stage without a ``--force`` option).
    """
    opt = token.split("=", 1)[0]
    if not opt.startswith("--") or len(opt) < 3:
        return ""
    if opt in PIPELINE_OWNED_ARGS:
        return opt
    if opt in stage_options:
        return ""
    return next((o for o in PIPELINE_OWNED_ARGS if o.startswith(opt)), "")


def parse_stage_args(specs, registry, sel: list[Stage]) -> dict[str, tuple[str, ...]]:
    """``--stage-args STAGE=ARGS`` values -> {stage: extra arguments}.

    ARGS is split as a shell would; several values for one stage are concatenated in the order given.  The
    stage must be in the selection; ``PIPELINE_OWNED_ARGS`` are refused (they are options of this driver), also
    abbreviated (``stage_owned_option``, against the options of the stage's modules, ``module_options``).
    """
    names, chosen = {s.name for s in registry}, {s.name: s for s in sel}
    out: dict[str, list[str]] = {}
    for spec in specs or []:
        name, eq, rest = spec.partition("=")
        try:
            args = shlex.split(rest)
        except ValueError as e:
            raise PipelineError(f"--stage-args {spec!r}: {e}") from None
        if not eq or not name or not args:
            raise PipelineError(f"--stage-args {spec!r}: expected STAGE=ARGS, e.g. pseudotime=--restart-halves")
        if name not in names:
            raise PipelineError(f"--stage-args {spec!r}: unknown stage {name!r}")
        if name not in chosen:
            raise PipelineError(f"--stage-args {spec!r}: stage {name} is not selected")
        s = chosen[name]
        opts = frozenset().union(*(module_options(m) for m in {*s.modules(False), *s.modules(True)}))
        own = [(x.split("=", 1)[0], o) for x in args for o in [stage_owned_option(x, opts)] if o]
        if own:
            what = ", ".join(t if t == o else f"{t} (which the stage reads as {o})" for t, o in own)
            raise PipelineError(f"--stage-args {spec!r}: {what} is an option of reproduce_all; give it there, so "
                                "that the timing rows record it")
        out.setdefault(name, []).extend(args)
    return {k: tuple(v) for k, v in out.items()}


def with_stage_args(stage: Stage, extra: tuple[str, ...]) -> Stage:
    """``stage`` with ``extra`` appended to each of its commands (full and tables-only)."""
    if not extra:
        return stage
    return replace(stage, commands=tuple(c + tuple(extra) for c in stage.commands),
                   tables_commands=tuple(c + tuple(extra) for c in stage.tables_commands))


def written_freezes(level: str, what: str = "") -> dict:
    """``common.read_freeze()``, the written freezes; PipelineError ``<what>cannot tell whether freeze <level> is
    written: <reason>`` when the freeze file cannot be read (the reason names the file, not its path on this
    machine)."""
    try:
        return common.read_freeze()
    except common.FreezeError as e:
        msg = str(e).replace(str(common.FREEZE_FILE), common.FREEZE_FILE.name)
        raise PipelineError(f"{what}cannot tell whether freeze {level} is written: {msg}") from None


def stage_frozen(stage: Stage) -> bool:
    """The freeze that ``stage`` is frozen after (``frozen_after``) is written; False for a stage without one.
    PipelineError when the freeze file cannot be read (``written_freezes``)."""
    if stage.frozen_after is None:
        return False
    return stage.frozen_after in written_freezes(stage.frozen_after, f"{stage.name}: ")


def frozen_view(stage: Stage, tables_only: bool = False) -> Stage:
    """``stage`` as a run takes it: once ``stage_frozen``, its tables commands, light, as the commands of both paths
    (pin_inputs after F1: ``pinning check``, since copy and write refuse to overwrite the frozen pins); else ``stage``
    itself.  A tables-only run takes the tables commands anyway, so it reads no freeze."""
    if tables_only or not stage_frozen(stage):
        return stage
    return replace(stage, commands=stage.tables_commands, heavy=False)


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
              wait_busy: float = 0.0, allow_dirty: bool = False) -> dict:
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
    # for a stage that checks the git state itself; the driver's own guard has already applied
    env.pop("SAGMB_ALLOW_DIRTY", None)
    if allow_dirty:
        env["SAGMB_ALLOW_DIRTY"] = "1"
    for v in STAGE_GIT_VARS:                            # set per stage run by git_env, never inherited
        env.pop(v, None)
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
# Git state and the dirty guard
# =============================================================================================


def worktree_changes(root: Path | None = None) -> list[str] | None:
    """Paths that ``git status --porcelain`` lists, relative to ``root`` (default the repository root), posix.

    Modified, staged and deleted files, both names of a rename or copy, and every untracked file that is not
    ignored (``--untracked-files=all``, so an untracked directory is listed file by file).  None outside a git
    checkout or when git fails.
    """
    root = Path(root or common.REPO)
    try:
        top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"], capture_output=True,
                             text=True, check=True).stdout.strip()
        out = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "-z", "--untracked-files=all"],
                             capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    toks = os.fsdecode(out).split("\0")
    paths, i = [], 0
    while i < len(toks):
        t = toks[i]
        i += 1
        if len(t) < 4:
            continue
        paths.append(t[3:])
        if "R" in t[:2] or "C" in t[:2]:            # -z: the source path of a rename or copy follows
            if i < len(toks) and toks[i]:
                paths.append(toks[i])
            i += 1
    here = Path(root).resolve()
    return sorted({Path(os.path.relpath(Path(top) / p, here)).as_posix() for p in paths})


def _below(rel: str, pattern: str) -> bool:
    """``rel`` matches the glob ``pattern`` component by component, or lies below a path that matches it."""
    a, b = rel.split("/"), pattern.split("/")
    return len(a) >= len(b) and all(fnmatch.fnmatchcase(x, y) for x, y in zip(a, b))


def pipeline_written(registry=STAGES) -> list[str]:
    """Repository paths (globs, relative to the root) that a run itself writes: ``data/sagmb/tables`` (every
    file there is script-generated: analysis tables, the decision log, the timing and environment records, the
    table manifest), the requirements lock and the declared outputs of ``registry`` inside the repository."""
    root = Path(common.REPO)
    pats = [common.TABLES, requirements_path(), *(resolve_pattern(p) for s in registry for p in s.outputs)]
    out = set()
    for p in pats:
        try:
            out.add(Path(p).relative_to(root).as_posix())
        except ValueError:
            continue
    return sorted(out)


def code_changes(paths, registry=STAGES) -> list[str]:
    """The changed ``paths`` (relative to the repository root) that count as code: all but ``pipeline_written``."""
    written = pipeline_written(registry)
    return [p for p in paths if not any(_below(p, q) for q in written)]


def _put(s, *parts: bytes) -> None:
    """Feed ``parts`` to the hash ``s``, each length-prefixed, so that no two sequences hash alike."""
    for b in parts:
        s.update(len(b).to_bytes(8, "little"))
        s.update(b)


CODE_HASH_TAG = b"sagmb.reproduce_all.code.v1"


def code_sha256(paths, root: Path | None = None) -> str:
    """SHA-256 of the working-tree content of ``paths`` (relative to ``root``, default the repository root); ''
    for no path.

    Each path in sorted order with the SHA-256 of its file's bytes, the target of a symbolic link, a mark for a
    directory (a submodule) or a mark for a path that no longer exists (deleted, the old name of a rename).
    With the head it identifies the code that ran; the digest of ``git status --porcelain``
    (``common.git_state``) holds only status codes and names, so two different edits of one file hash alike.
    """
    if not paths:
        return ""
    root = Path(root or common.REPO)
    s = hashlib.sha256(CODE_HASH_TAG)
    for rel in sorted(set(paths)):
        f = root / rel
        if f.is_symlink():
            kind, val = b"L", os.fsencode(os.readlink(f))
        elif f.is_file():
            kind, val = b"F", common.sha256_file(f).encode()
        else:
            kind, val = (b"D" if f.exists() else b"-"), b""
        _put(s, rel.encode(), kind, val)
    return s.hexdigest()


def git_record(registry=STAGES) -> dict:
    """The git state now: ``common.git_state()`` (git_head, dirty, dirty_sha256: the whole tree, the pipeline's own
    records included) plus the code verdict: ``dirty_code`` (the tree differs from the head in a file of
    ``code_changes``; None when git cannot tell), ``code_paths`` and ``code_sha256`` of them ('' when none)."""
    gs = common.git_state()
    changes = (worktree_changes() if gs["dirty"] else []) if gs["dirty"] is not None else None
    if changes is None:
        return {**gs, "dirty_code": None, "code_paths": [], "code_sha256": ""}
    code = code_changes(changes, registry)
    return {**gs, "dirty_code": bool(code), "code_paths": code, "code_sha256": code_sha256(code)}


def allow_dirty_requested(flag: bool) -> bool:
    """``--allow-dirty`` or ``SAGMB_ALLOW_DIRTY=1``."""
    return bool(flag) or os.environ.get("SAGMB_ALLOW_DIRTY", "") == "1"


def _dirty_text(g: dict, n: int = 8) -> str:
    paths = g["code_paths"]
    return (f"the working tree differs from {g['git_head'][:12]} in {len(paths)} file(s) that are neither pipeline "
            f"records nor stage outputs: {', '.join(paths[:n])}" + (" ..." if len(paths) > n else ""))


def _flag(v) -> str | bool:
    return "" if v is None else v


def git_env(g: dict) -> dict:
    """The dirty guard's state ``g`` (``git_record``) for a stage's subprocesses, read back by ``stage_git_state``:
    ``SAGMB_GIT_HEAD`` (full head), ``SAGMB_GIT_DIRTY_CODE`` (``1``, ``0``, or empty when unknown) and
    ``SAGMB_GIT_CODE_SHA256``."""
    dc = g["dirty_code"]
    return {"SAGMB_GIT_HEAD": g["git_head"], "SAGMB_GIT_DIRTY_CODE": "" if dc is None else str(int(bool(dc))),
            "SAGMB_GIT_CODE_SHA256": g["code_sha256"]}


def stage_git_state(registry=STAGES) -> dict:
    """The code a stage runs, for its meta: ``git_head``, ``dirty_code``, ``code_sha256`` and ``run_id``.

    Inside a run of this driver (``SAGMB_GIT_HEAD`` set by ``git_env``) these are the driver's values at the start
    of the stage run, the same as in its timing row, and ``run_id`` is ``SAGMB_RUN_ID``; otherwise ``git_record()``
    now and an empty ``run_id``.  ``common.git_state()`` cannot say this inside a run: its dirty flag and digest
    include the records the driver writes into data/sagmb/tables before the first stage, whatever the code.
    """
    env = os.environ
    if "SAGMB_GIT_HEAD" in env:
        dc = env.get("SAGMB_GIT_DIRTY_CODE", "")
        return {"git_head": env["SAGMB_GIT_HEAD"], "dirty_code": None if dc == "" else dc == "1",
                "code_sha256": env.get("SAGMB_GIT_CODE_SHA256", ""), "run_id": env.get("SAGMB_RUN_ID", "")}
    g = git_record(registry)
    return {"git_head": g["git_head"], "dirty_code": g["dirty_code"], "code_sha256": g["code_sha256"], "run_id": ""}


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


H5_SUFFIXES = (".h5", ".hdf5")
H5_HASH_TAG = b"sagmb.reproduce_all.h5_content.v1"
H5_READ_BYTES = 1 << 26                              # bytes of a large dataset per read


def output_identity(name: str) -> str:
    """How ``output_hashes`` identifies a file: ``h5_content`` (HDF5) or ``sha256`` (its bytes)."""
    return "h5_content" if name.lower().endswith(H5_SUFFIXES) else "sha256"


def _value_bytes(v) -> bytes:
    """Bytes of an attribute value or a block of dataset values: dtype, shape and data (little-endian, C order);
    object values (variable-length strings, ``h5py.Empty``) by their repr."""
    import numpy as np
    a = np.asarray(v)
    if a.dtype.kind == "O":
        return f"O{a.shape!r}{a.tolist()!r}".encode()
    shape = a.shape                                     # ascontiguousarray makes a scalar 1-d
    a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
    return f"{a.dtype.descr!r}{shape!r}".encode() + b"\0" + a.tobytes()


def h5_content_sha256(path: Path) -> str:
    """SHA-256 over the content of an HDF5 file, independent of how it was written.

    Every group and dataset in sorted path order: its kind and path, its attributes in sorted name order (name and
    value), and for a dataset its dtype, shape and values (read ``H5_READ_BYTES`` at a time along the first axis).
    Chunking, compression and other filters, free space left by resizes and truncations, object time stamps and
    the order in which objects were created do not enter, so two runs that write the same arrays and attributes
    hash equal whatever ``--target-nnz`` or the resume history were.  Raises OSError for an unreadable file.
    """
    import h5py
    import numpy as np
    s = hashlib.sha256(H5_HASH_TAG)

    def put(*parts: bytes) -> None:
        _put(s, *parts)

    with h5py.File(path, "r") as h:
        objs = [("", h)]
        h.visititems(lambda name, obj: objs.append((name, obj)))
        for name, obj in sorted(objs, key=lambda t: t[0]):
            ds = isinstance(obj, h5py.Dataset)
            put(b"D" if ds else b"G", name.encode())
            for k in sorted(obj.attrs):
                put(b"A", k.encode(), _value_bytes(obj.attrs[k]))
            if not ds:
                continue
            put(f"{obj.dtype.newbyteorder('<').descr!r}{obj.shape!r}".encode())
            if obj.shape is None:                       # null dataspace: no values
                continue
            if obj.ndim == 0:
                put(_value_bytes(obj[()]))
                continue
            row = max(1, obj.dtype.itemsize * int(np.prod(obj.shape[1:], dtype=np.int64)))
            step = max(1, H5_READ_BYTES // row)
            for a in range(0, obj.shape[0], step):
                put(_value_bytes(obj[a:a + step]))
    return s.hexdigest()


def file_identity(f: Path) -> str:
    """``h5_content_sha256`` of an HDF5 file (``unreadable (<error>)`` if it cannot be read), else the SHA-256."""
    if output_identity(f.name) == "h5_content":
        try:
            return h5_content_sha256(f)
        except OSError as e:
            return f"unreadable ({type(e).__name__})"
    return common.sha256_file(f)


def output_hashes(stage: Stage) -> dict[str, str]:
    """``file_identity`` of every file matched by the stage's output patterns (directories: every file below them),
    without the run-specific tables and file-system debris; a pattern that matches nothing maps to ``missing``."""
    out: dict[str, str] = {}
    for pat in stage.outputs:
        hits = [Path(h) for h in sorted(glob.glob(resolve_pattern(pat)))]
        files = sorted({f for h in hits for f in ([h] if h.is_file() else h.rglob("*"))
                        if f.is_file() and not run_specific(f) and not is_junk(f.name)})
        if not files:
            out[pat] = "missing"
        for f in files:
            out[_rel(f)] = file_identity(f)
    return out


def _timings_header(path: Path) -> list[str] | None:
    """Header of the timing table at ``path`` (None when it is missing or empty)."""
    if not (path.exists() and path.stat().st_size):
        return None
    with open(path, newline="") as fh:
        return next(csv.reader(fh), [])


def _check_timings_header(path: Path) -> None:
    """Refuse a timing table whose header is neither ``TIMING_COLUMNS`` nor one of ``OLD_TIMING_COLUMNS``."""
    header = _timings_header(Path(path))
    if header is not None and header != TIMING_COLUMNS and header not in OLD_TIMING_COLUMNS:
        raise PipelineError(f"{path}: columns {header} != {TIMING_COLUMNS}; move the old table away")


def append_timings(rows: list[dict], path: Path | None = None) -> Path:
    """Append ``rows`` to the timing table (under an exclusive lock).

    A table with an older header (``OLD_TIMING_COLUMNS``) is first rewritten under ``TIMING_COLUMNS``: its rows
    keep every value as written, the columns it lacks are empty.
    """
    path = Path(path or timings_path())
    common.ensure_dir(path.parent)
    _check_timings_header(path)
    with open(path, "a+", newline="") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.seek(0)
            text = fh.read()
            header = next(csv.reader(io.StringIO(text)), []) if text else []
            if text and header != TIMING_COLUMNS:
                if header not in OLD_TIMING_COLUMNS:            # changed since the check above
                    raise PipelineError(f"{path}: columns {header} != {TIMING_COLUMNS}; move the old table away")
                old = list(csv.DictReader(io.StringIO(text)))
                fh.seek(0)
                fh.truncate()
                m = csv.DictWriter(fh, fieldnames=TIMING_COLUMNS, restval="", lineterminator="\n")
                m.writeheader()
                m.writerows(old)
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


def dry_run(sel: list[Stage], a, registry=STAGES) -> int:
    mode = "tables-only" if a.tables_only else "full"
    caps = common.thread_env()
    print(f"# dry run ({mode}); cwd {common.REPO}; python -m with PYTHONPATH={SRC}; "
          f"threads {caps['OMP_NUM_THREADS']} per process; nothing is run")
    if any(s.heavy_for(a.tables_only) for s in sel) and not a.force_busy:
        st = common.machine_status()
        then = "would run" if st["ok"] else (f"would wait up to {a.wait_busy:g} min" if a.wait_busy else "would refuse")
        print(f"# machine now: {_busy_text(st)} -> heavy stages {then}")
    if any(s.heavy_for(a.tables_only) for s in sel):
        g = git_record(registry)
        if g["dirty_code"] is None:
            print("# git state unknown (not a git checkout) -> heavy stages would run")
        elif g["dirty_code"]:
            then = "would run (--allow-dirty)" if allow_dirty_requested(a.allow_dirty) else "would refuse"
            print(f"# {_dirty_text(g)} -> heavy stages {then}")
        else:
            print(f"# git {g['git_head'][:12]}, no uncommitted code -> heavy stages would run")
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
        if not a.tables_only and stage_frozen(s):
            print(f"    # freeze {s.frozen_after} is written: the stage's outputs are frozen, so the run takes its "
                  "tables commands (light)")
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
    # a stage frozen after a written freeze takes its tables commands: the dry run, guards and timing rows see them
    sel = [frozen_view(s, a.tables_only) for s in select(registry, a.only, a.from_, a.skip, a.tables_only)]
    extra = parse_stage_args(a.stage_args, registry, sel)
    sel = [with_stage_args(s, extra.get(s.name, ())) for s in sel]
    if a.dry_run:
        return dry_run(sel, a, registry)
    preflight(sel, a.tables_only)
    record = not a.no_record
    if record:
        _check_timings_header(timings_path())
    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_dir = logs_root() / run_id
    say = _Say(log_dir / "run.log")
    mode = "tables_only" if a.tables_only else "full"
    say(f"[pipeline] run {run_id} ({mode}): {', '.join(s.name for s in sel)}")
    allow_dirty = allow_dirty_requested(a.allow_dirty)
    heavy_names = [s.name for s in sel if s.heavy_for(a.tables_only)]
    if heavy_names and not allow_dirty:                 # refuse a dirty tree before any stage has run
        g = git_record(registry)
        if g["dirty_code"]:
            say(f"[pipeline] REFUSED: {_dirty_text(g)}; the heavy stage(s) {', '.join(heavy_names)} run on "
                "committed code only: commit first, or override with --allow-dirty (or SAGMB_ALLOW_DIRTY=1), which "
                "the timing rows record")
            return EXIT_DIRTY
    env_info = None
    if record:
        env_info = environment_info(registry)
        env_info["run"] = {"run_id": run_id, "mode": mode, "stages": []}
        write_environment(info=env_info)
    env = child_env(run_id, a.post_hoc, force_busy=a.force_busy, wait_busy=a.wait_busy, allow_dirty=allow_dirty)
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
        allowed = heavy and allow_dirty
        for rep in range(2 if a.repeat_check else 1):
            g = git_record(registry)                    # the code this stage run starts from
            if heavy and g["dirty_code"]:
                if not allowed:
                    say(f"[{s.name}] REFUSED: {_dirty_text(g)}; commit first, or override with --allow-dirty")
                    rc = rc or EXIT_DIRTY
                    failed = True
                    break
                say(f"[{s.name}] --allow-dirty: {_dirty_text(g)}")
            if env_info is not None:
                # the git_* fields stay those of the driver start; ``written`` is the time of this write
                now = dt.datetime.now().astimezone()
                env_info["written"] = now.isoformat(timespec="seconds")
                env_info["run"]["stages"].append(dict(
                    stage=s.name, repeat=rep, checked_at=now.isoformat(timespec="seconds"), git_head=g["git_head"],
                    dirty_code=g["dirty_code"], code_sha256=g["code_sha256"], n_code_paths=len(g["code_paths"]),
                    allow_dirty=allowed))
                write_environment(info=env_info)
            lp = log_dir / (f"{s.name}.log" if rep == 0 else f"{s.name}.repeat{rep}.log")
            say(f"[{s.name}] {'repeat: ' if rep else ''}{cmds}")
            load1 = os.getloadavg()[0]
            trace = trace_dir / f"{k:02d}_{s.name}.txt" if (trace_dir is not None and rep == 0) else None
            res = run_stage(s, a.tables_only, lp, {**env, **git_env(g)}, trace)
            say(f"[{s.name}] exit {res['exit_code']}, {res['wall_s']:.1f} s, peak RSS {res['peak_rss_mib']:.0f} MiB")
            if record:
                append_timings([dict(run_id=run_id, stage=s.name, mode=mode, repeat=rep, started_at=res["started_at"],
                                     wall_s=round(res["wall_s"], 2), peak_rss_mib=round(res["peak_rss_mib"], 1),
                                     cpu_user_s=round(res["cpu_user_s"], 2), cpu_sys_s=round(res["cpu_sys_s"], 2),
                                     exit_code=res["exit_code"], load1_start=round(load1, 2), heavy=heavy,
                                     forced_busy=forced, traced=trace is not None, post_hoc=a.post_hoc or "",
                                     git_head=g["git_head"][:12], dirty_code=_flag(g["dirty_code"]),
                                     code_sha256=g["code_sha256"], allow_dirty=allowed, commands=cmds,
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
            rows = []
            for o in outs:
                h1, h2 = hashes[0].get(o, "absent"), hashes[1].get(o, "absent")
                rows.append(dict(stage=s.name, output=o, identity=output_identity(o), sha256_run1=h1, sha256_run2=h2,
                                 identical=h1 == h2 and not h1.startswith("unreadable")))
            repeat_rows += rows
            bad = [r["output"] for r in rows if not r["identical"]]
            absent = [r["output"] for r in rows if r["identical"] and r["sha256_run1"] == "missing"]
            n_h5 = sum(r["identity"] == "h5_content" for r in rows if r["output"] not in absent)
            if not rows:
                say(f"[{s.name}] repeat check: no declared outputs")
            elif bad:
                say(f"[{s.name}] repeat check: OUTPUTS DIFFER: {', '.join(bad)}")
                rc = rc or EXIT_FAIL
            else:
                say(f"[{s.name}] repeat check: {len(rows) - len(absent)} file(s) identical"
                    + (f" ({n_h5} HDF5 by content)" if n_h5 else "")
                    + (f"; declared but not written: {', '.join(absent)}" if absent else ""))
    if a.repeat_check:
        p = log_dir / "repeat_check.csv"
        common.ensure_dir(p.parent)
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["stage", "output", "identity", "sha256_run1", "sha256_run2",
                                               "identical"], lineterminator="\n")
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
    (default: ``MANIFEST_EXTRA``) that exist; lock and temporary files and file-system debris never.
    """
    root, tables = Path(root or common.REPO), Path(tables or common.TABLES)
    extra = [Path(resolve_pattern(e)) for e in MANIFEST_EXTRA] if extra is None else [Path(e) for e in extra]
    files = [*tables.glob("*.csv"), *Path(configs or common.CONFIGS).glob("*.json"), *extra]
    keep = {p for p in files if p.is_file() and not _transient(p.name) and not is_junk(p.name)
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
# Distributions the lock pins whether or not a module imports them: the version, the wheel the pipeline environment
# was installed from (file name and SHA-256, equal to the digest PyPI publishes) and the prespecified key that
# requires the pin.  cond.memento: memento as the replicate-aware comparator, installed at the version and wheel
# SHA-256 that this lock pins and that the author_decision row memento_install records.
PINNED = {"memento-de": dict(version="0.1.3", wheel="memento_de-0.1.3-py3-none-any.whl",
                             sha256="418c13d9607a4ab91e522fa16386fcbee176945050dfac4532c2c591ba9506a2",
                             key="cond.memento")}
# The freeze whose note cites the SHA-256 of the lock (cond.memento); once it is written the lock is frozen
LOCK_FREEZE = "F1"
LOCK_REFUSED = "requirements lock not written: "


def _source_files(roots=None) -> list[Path]:
    roots = roots or [SRC / "sagmb", common.REPO / "tests" / "sagmb"]
    return sorted(f for r in roots if Path(r).is_dir() for f in Path(r).rglob("*.py") if not is_junk(f.name))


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
    """({distribution: version}, imported modules that are neither installed distributions nor local modules or
    packages)."""
    files = _source_files(roots)
    # sibling helper modules and package folders (tests importing a helper module, or a package: sim_arithmetic)
    local = {f.stem for f in files} | {f.parent.name for f in files if f.name == "__init__.py"}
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
    text = "".join(f.read_text(errors="replace") for f in files if f.resolve() != me)
    for d, kws in IMPLICIT.items():
        if any(k in text for k in kws):
            try:
                out[d] = md.version(d)
            except md.PackageNotFoundError:
                pass
    return dict(sorted(out.items(), key=lambda kv: kv[0].lower())), sorted(set(missing))


def _canonical(name: str) -> str:
    """The normal form of a distribution name (PEP 503): ``Memento_DE`` -> ``memento-de``."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _archive_sha256(info: dict) -> set[str]:
    """The SHA-256 values that a ``direct_url.json`` (PEP 610) records for the archive installed: ``hashes`` and
    the older ``hash`` field (``sha256=<hex>``); other algorithms are not read, so an md5-only record gives none."""
    a = info.get("archive_info")
    a = a if isinstance(a, dict) else {}
    hashes = a.get("hashes") if isinstance(a.get("hashes"), dict) else {}
    alg, _, legacy = str(a.get("hash") or "").partition("=")
    return {str(h).lower() for h in (hashes.get("sha256"), legacy if alg == "sha256" else "") if h}


def pinned_problems() -> list[str]:
    """Why the environment does not hold the distributions of ``PINNED`` as pinned (empty: it does).

    Each must be installed at its version and, when its dist-info holds a ``direct_url.json`` (PEP 610), from an
    archive whose recorded SHA-256 is the pinned one: a directory or VCS install is not the pinned wheel, and an
    archive recorded without a SHA-256 cannot be shown to be it (pip records the digest of a ``#md5=`` or
    ``#sha512=`` URL fragment instead of computing a SHA-256).  An install that leaves no ``direct_url.json``
    (from an index, or by a tool that writes none) can be checked by its version only.  The messages never quote
    the recorded URL, a path of the machine that installed it.
    """
    probs = []
    for name, p in PINNED.items():
        pin = f"the lock pins {name} {p['version']} (wheel {p['wheel']}, sha256 {p['sha256']}) for {p['key']}"
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            probs.append(f"{name} is not installed; {pin}")
            continue
        if dist.version != p["version"]:
            probs.append(f"{name} {dist.version} is installed; {pin}")
            continue
        text = dist.read_text("direct_url.json")
        if text is None:                                # an index install, or a tool that writes none
            continue
        try:
            info = json.loads(text)
        except ValueError:
            info = None
        recorded = _archive_sha256(info) if isinstance(info, dict) else set()
        if not isinstance(info, dict):
            probs.append(f"the direct_url.json of {name} cannot be read; {pin}")
        elif "archive_info" not in info:
            probs.append(f"{name} was not installed from an archive (direct_url.json); {pin}")
        elif not recorded:
            probs.append(f"the direct_url.json of {name} records no sha256 of its archive; {pin}")
        elif recorded != {p["sha256"]}:
            probs.append(f"{name} was installed from an archive with sha256 "
                         f"{', '.join(sorted(recorded - {p['sha256']}))}; {pin}")
    return probs


def declared_dependencies() -> tuple[dict[str, tuple[str, list[str]]], list[str]]:
    """({distribution: (installed version, [pinned distributions that declare it])}, problems): the runtime
    dependencies that the installed distributions of ``PINNED`` declare, first level only.

    A runtime dependency is a Requires-Dist entry that needs no extra and whose environment marker, if any, holds
    in the running interpreter: what pip installs with the distribution when no extra is asked for (its marker
    evaluated with ``extra`` empty).  A problem is a dependency that is not installed or whose installed version
    does not satisfy the declared specifier (an installed pre-release satisfies it, as in ``pip check``), or an
    entry that cannot be parsed.  A pinned distribution that is not installed is left to ``pinned_problems``.
    """
    from packaging.requirements import InvalidRequirement, Requirement     # needed to write the lock only
    from packaging.version import InvalidVersion
    found: dict[str, tuple[str, str, list[str]]] = {}            # normal name -> (name, version, declared by)
    probs = []
    for name in PINNED:
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            continue
        of = f"{name} {dist.version} declares"
        for raw in dist.requires or []:
            try:
                req = Requirement(raw.strip())
            except InvalidRequirement:
                probs.append(f"{of} a dependency that cannot be parsed: {raw.strip()!r}")
                continue
            if req.marker is not None and not req.marker.evaluate({"extra": ""}):
                continue                                         # needs an extra, or not for this interpreter
            spec = f"{req.name}{req.specifier}"
            try:
                dep = md.distribution(req.name)
            except md.PackageNotFoundError:
                probs.append(f"{req.name} is not installed; {of} {spec}")
                continue
            try:
                ok = not req.specifier or req.specifier.contains(dep.version, prereleases=True)
            except InvalidVersion:                               # not a PEP 440 version: satisfies no specifier
                ok = False
            if not ok:
                probs.append(f"{req.name} {dep.version} is installed; {of} {spec}")
                continue
            by = found.setdefault(_canonical(req.name), (dep.metadata["Name"], dep.version, []))[2]
            if name not in by:
                by.append(name)
    return {d: (v, by) for d, v, by in found.values()}, probs


def _day(value: str) -> dt.date | None:
    """A ``YYYY-MM-DD`` date, as the decision log and the freeze file write them (None for anything else)."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value)):
        return None
    try:
        return dt.date.fromisoformat(str(value))
    except ValueError:                                  # e.g. 2026-02-30
        return None


def lock_rewrite_row(path: Path | None = None, row_id: str | None = None) -> dict | None:
    """The decision-log row under which the lock at ``path`` (default ``requirements_path()``) is written after
    ``LOCK_FREEZE``, which an existing lock needs; None when no row is named and the write needs none (before F1, or
    after it for a lock that does not exist).

    cond.memento has the F1 freeze note cite the SHA-256 of the lock, so once ``configs/sagmb/freeze.json`` records
    F1 (``common.read_freeze``) an existing lock is overwritten only when ``row_id`` (``--after-freeze-row``) names a
    row of the decision log (``common.DECISION_LOG``) dated after the F1 freeze and not ``superseded`` (no longer in
    force); a row of any other status of the log (``decisions.STATUSES``) may authorise the rewrite.  Both dates are
    days, so a row dated on the day of the freeze, which may predate it, does not count.  A lock that does not exist
    needs no row; a row named for it all the same is checked as for an existing lock and returned, so that the header
    records it (the lock that the F1 note cites was removed, and the row is the one under which it was replaced).
    Returns the row's ``id``, ``module``, ``status`` and ``date`` with ``freeze`` and ``freeze_date``;
    ``write_requirements`` records all but ``module`` in the header (the id also in the Generated-by command).
    PipelineError (nothing is written) when F1 is written and the lock exists but no row is named; when the named id
    is blank or not one line (``str.splitlines``, as pip splits a requirements file: the header records the id on
    comment lines, and any line boundary in it would put a line that is not a comment into the lock); when the named
    row is missing, listed twice, superseded or not dated after the freeze, or its status is not one of the decision
    log's (``decisions.validate`` rejects such a row, and the header records the status on a comment line too); when
    a row is named before F1 (no frozen lock to rewrite: before F1 no note cites a lock, whether or not one exists);
    and when the freeze file or the decision log cannot be read (unreadable, not UTF-8, or without the log's columns;
    the message names the exception type only, since the text of an OSError holds the path of the log on this
    machine).
    """
    path = Path(path or requirements_path())
    fr = written_freezes(LOCK_FREEZE, LOCK_REFUSED).get(LOCK_FREEZE)
    named = f"--after-freeze-row {row_id!r}"
    if fr is None:
        if row_id is not None:
            raise PipelineError(f"{LOCK_REFUSED}{named} authorises a rewrite after freeze {LOCK_FREEZE}, which is not "
                                f"written; before {LOCK_FREEZE} the lock is written without it")
        return None
    fdate = str(fr["date"])
    if row_id is None:
        if not path.exists():
            return None
        raise PipelineError(f"{LOCK_REFUSED}freeze {LOCK_FREEZE} is written ({fdate}) and its note cites the SHA-256 "
                            f"of {path.name} (cond.memento), so the existing lock is kept; a rewrite needs "
                            f"--after-freeze-row ROW_ID, the id of a decision-log row dated after {fdate} that "
                            "authorises it")
    if not row_id.strip() or row_id.splitlines() != [row_id]:    # one comment line, as pip splits the file
        raise PipelineError(f"{LOCK_REFUSED}{named} is not a row id")
    try:
        log = read_log()
    except (OSError, ValueError, KeyError) as e:        # unreadable, not UTF-8, or without the log's columns
        raise PipelineError(f"{LOCK_REFUSED}{named}: cannot read {common.DECISION_LOG.name} "
                            f"({type(e).__name__})") from None
    hit = log[log["id"] == row_id]
    if len(hit) != 1:
        n = "no row" if hit.empty else f"{len(hit)} rows"
        raise PipelineError(f"{LOCK_REFUSED}{named}: {n} with that id in {common.DECISION_LOG.name}")
    r = hit.iloc[0]
    day, fday = _day(r["date"]), _day(fdate)
    if fday is None:
        raise PipelineError(f"{LOCK_REFUSED}freeze {LOCK_FREEZE} is dated {fdate!r}, not YYYY-MM-DD, so no row can be "
                            "shown to follow it")
    if day is None or day <= fday:
        raise PipelineError(f"{LOCK_REFUSED}{named} is dated {r['date']}, not after freeze {LOCK_FREEZE} ({fdate}); a "
                            "rewrite after the freeze needs a row dated on a later day (a row of the freeze day may "
                            "predate it)")
    if r["status"] not in LOG_STATUSES:                 # decisions.validate's; the header records it on a comment line
        raise PipelineError(f"{LOCK_REFUSED}{named} has status {r['status']!r}, not a status of the decision log")
    if r["status"] == "superseded":
        raise PipelineError(f"{LOCK_REFUSED}{named} is superseded (no longer in force)")
    return dict(id=str(r["id"]), module=str(r["module"]), status=str(r["status"]), date=str(r["date"]),
                freeze=LOCK_FREEZE, freeze_date=fdate)


def write_requirements(path: Path | None = None, roots=None, after_freeze_row: str | None = None) -> Path:
    """Write the lock: ``name==version`` of the imported distributions (``imported_distributions``), of ``PINNED``
    and of the runtime dependencies that a pinned distribution declares (``declared_dependencies``), sorted by
    name.  A pinned distribution's line follows a comment that records its wheel and the wheel's SHA-256, which
    pip does not check (pip's ``--hash`` option would require a hash on every line); it replaces the imported
    entry once a module imports the distribution.  A declared dependency that neither the scan nor ``PINNED``
    pins gets a line at its installed version that ends with ``# declared dependency of <pinned>`` (pip drops a
    ``#`` comment that follows whitespace).  After F1 an existing lock is overwritten only under the decision-log
    row ``after_freeze_row`` (``lock_rewrite_row``; a lock that does not exist needs none, and a row named for it is
    checked and recorded all the same), which the header records with the command that regenerates the file.
    Refused (PipelineError, nothing written) when ``lock_rewrite_row``, ``pinned_problems()`` or
    ``declared_dependencies()`` finds a problem."""
    path = Path(path or requirements_path())
    row = lock_rewrite_row(path, after_freeze_row)
    probs = pinned_problems()
    deps, dep_probs = declared_dependencies()
    probs += dep_probs
    if probs:
        raise PipelineError(LOCK_REFUSED + "; ".join(probs))
    dists, missing = imported_distributions(roots)
    pinned = {_canonical(d) for d in PINNED}
    entries = {d: [f"{d}=={v}"] for d, v in dists.items() if _canonical(d) not in pinned}
    entries.update((d, [f"# {d} ({p['key']}): wheel {p['wheel']} sha256={p['sha256']}", f"{d}=={p['version']}"])
                   for d, p in PINNED.items())
    have = {_canonical(d) for d in entries}
    entries.update((d, [f"{d}=={v}  # declared dependency of {', '.join(by)}"])
                   for d, (v, by) in deps.items() if _canonical(d) not in have)
    command = "PYTHONPATH=src python -m sagmb.reproduce_all --write-requirements"
    rewrite = []
    if row is not None:
        command += f" --after-freeze-row {shlex.quote(row['id'])}"
        fz = row["freeze"]
        rewrite = [f"# Rewritten after freeze {fz} ({row['freeze_date']}) under decision-log row {row['id']} "
                   f"({row['status']}, dated {row['date']}); the {fz} freeze note cites the SHA-256 of the lock "
                   f"at {fz}"]
    lines = ["# Exact versions (name==version) of the distributions of the SAGMB pipeline:",
             "# - those imported by src/sagmb and tests/sagmb;",
             "# - those that a prespecified key pins whether or not a module imports them; the comment above such",
             "#   a line records the wheel installed and its SHA-256, which pip does not check;",
             "# - the runtime dependencies that a pinned distribution declares (first level only), at their",
             "#   installed versions: a line that ends with '# declared dependency of <name>' for each that is",
             "#   not pinned otherwise.",
             f"# Generated by: {command}", *rewrite,
             f"# Python {platform.python_version()} ({platform.python_implementation()}), "
             f"{sys.platform}-{platform.machine()}",
             "# Install: python -m pip install -r requirements-sagmb.lock"]
    lines += [f"# imported but no installed distribution found: {m}" for m in missing]
    lines += [ln for d in sorted(entries, key=str.lower) for ln in entries[d]]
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


def environment_info(registry=STAGES) -> dict:
    """The environment record (paths scrubbed), with ``written`` and the git state when it is built: ``git_head``,
    ``git_dirty`` and ``git_dirty_sha256`` (``common.git_state()``, the whole tree), ``git_dirty_code`` and
    ``git_code_sha256`` (the dirty guard's verdict, ``git_record``).  A run builds it once, at the driver start,
    before it has written anything, and keeps these fields; each stage run's state goes to ``run.stages``."""
    g = git_record(registry)
    info = {"written": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "git_head": g["git_head"],
            "git_dirty": g["dirty"], "git_dirty_sha256": g["dirty_sha256"], "git_dirty_code": g["dirty_code"],
            "git_code_sha256": g["code_sha256"],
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


def write_environment(path: Path | None = None, info: dict | None = None) -> Path:
    """Write ``info`` (default: a fresh ``environment_info()``), its strings scrubbed of private paths."""
    path = Path(path or environment_path())
    common.write_json(scrub_paths(info if info is not None else environment_info()), path)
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
    run_.add_argument("--allow-dirty", action="store_true",
                      help="run heavy stages although the working tree holds uncommitted code (also "
                           "SAGMB_ALLOW_DIRTY=1; recorded in the timing rows)")
    run_.add_argument("--stage-args", action="append", default=[], metavar="STAGE=ARGS",
                      help="append ARGS (shell-split) to every command of a selected stage, e.g. "
                           "pseudotime=--restart-halves; repeatable")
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
    ut.add_argument("--after-freeze-row", metavar="ROW_ID",
                    help="with --write-requirements once F1 is written: the id of the decision-log row, dated after "
                         "the F1 freeze, under which the existing requirements-sagmb.lock is overwritten, or a removed "
                         "one written again (optional then; recorded in its header)")
    ut.add_argument("--write-environment", action="store_true")
    return ap


def main(argv=None, registry=None) -> int:
    a = build_parser().parse_args(argv)
    registry = STAGES if registry is None else registry
    try:
        if a.after_freeze_row is not None and not a.write_requirements:
            raise PipelineError("--after-freeze-row is an option of --write-requirements")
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
        print(write_requirements(after_freeze_row=a.after_freeze_row))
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
