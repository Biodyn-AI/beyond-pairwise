"""Command line of the C4 (association) simulation study: ``python -m sagmb.sim.assoc <command>``.

The commands, in the order of a run (the functions are in ``sagmb.sim.assoc.run``):

* ``inputs [--check]``: build the structure from the stored design files and write ``sim_assoc_structure.csv``
  into ``data/sagmb/tables``; with ``--check`` build it again and compare with the committed table, numbers to a
  relative tolerance of 1e-9 (exit 1 on a difference).
* ``calibrate [--redo]``: the calibrated values of every cell (sigma of arms A to G; lambda, sigma_M, sigma_L and
  the truths of arm H), written under ``params/`` of the output root, once and in one process (about 2 minutes
  and 5 GB on the real inputs).  A stored calibration is kept unless ``--redo``.
* ``run [--shard i/n] [--limit N] [--batch N]``: the replicates of the selected cells that are not stored yet,
  cell by cell, the cells without the bootstrap first.  Two processes run side by side with ``--shard 0/2`` and
  ``--shard 1/2``.  ``--limit N``: only the first N replicate indices of each cell (a trial run).  It needs the
  stored calibration (exit 1 without it).  One line per part file: the cell, its first and last replicate index
  and the wall seconds.
* ``status``: per cell the replicates planned, stored and missing and its rows with and without the status 'ok';
  the rows by arm and status word; whether the calibration is stored.  No value of a row is read or printed.
* ``timing``: the recorded wall seconds and peak memory per arm and in total, in process-hours, with a projection
  for the replicates still to run.
* ``tables [--out-dir DIR] [--partial]``: the summary tables, then ``sim_assoc_switch_inputs.csv`` and the
  outcomes of rules 10 to 13, ``sim_assoc_switch_outcomes.csv``.  The cells short of their R are listed; while
  one is short nothing is written and the command ends with 4.  With ``--partial`` the tables of the complete
  cells are written, the outcomes are withheld and the command ends with 0.  With a selection of cells the
  tables hold the rows of the selection only: the command then needs ``--out-dir`` with a folder other than the
  tables folder of the root (exit 2 without it) and writes no rule file.
* ``rules [--out-dir DIR]``: the rules alone, on the companion table ``sim_assoc_replicates.csv`` of the tables
  folder (exit 1 without it; exit 4 and nothing written while a cell is short of its R).  It takes no selection.

Cells are selected with ``--arm A ...`` and ``--cell <cell id> ...`` (``run``, ``status``, ``timing``,
``tables``); with both, the cells of the arms and the cells named.  Every command takes ``--root DIR`` (default
``<OUT>/sim/assoc``; a scratch folder named ``assoc`` for a trial run; ``inputs`` does not use it).  The tables
and the outcomes of the rules go to ``--out-dir``; without it to ``data/sagmb/tables`` for the default root and to
``<root>/tables`` for any other root, so a trial never writes into the committed tables folder.  ``calibrate``
and ``run`` wait while the machine is busy (1-minute load above 8 or less than 8 GiB of free memory;
``--force-busy`` runs at once; ``run`` looks before every part file) and stop, with what is finished written,
when the file ``STOP`` exists under the output root.  Started from a shell, ``calibrate``, ``run``, ``tables``
and ``rules`` run with the thread caps of ``shared.threads_per_process``: when the environment lacks one of the
thread variables the command starts itself again with ``common.thread_env()``, keeping the variables that are
set, before the numerical modules are loaded.

Exit status: 0; 1 when the output of an earlier command is missing (the message says which) or ``inputs --check``
finds a difference; 2 for a wrong argument (also an arm or a cell that the grid does not have, and ``tables``
with a selection of cells and no folder of its own); 3 when the STOP file ended the command; 4 when ``tables`` or
``rules`` found a cell short of its R and ``--partial`` was not given; 130 when interrupted (what is stored so
far is kept).
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

from sagmb import common

ARMS = ("A", "B", "C", "D", "E", "F", "G", "H")
CAPPED = ("calibrate", "run", "tables", "rules")       # the commands that compute: they run with the thread caps
FROM_INPUTS = ("run",)                                 # the selecting commands that load the design files
FROM_TABLE = ("status", "timing", "tables")            # ... and those that read the table of the structure
STOPPED = 3                                            # exit status when the STOP file ended a command
INCOMPLETE = 4                                         # ... when tables or rules found a cell short of its R


def shard(text: str) -> tuple[int, int]:
    """``'i/n'`` as (i, n): process i of n, 0 <= i < n."""
    try:
        i, n = (int(x) for x in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"a shard is written i/n, for example 0/2, not {text!r}") from None
    if not 0 <= i < n:
        raise argparse.ArgumentTypeError(f"a shard i/n needs 0 <= i < n, not {text!r}")
    return i, n


def positive(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"a count of at least 1, not {text!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"a count of at least 1, not {text!r}")
    return n


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(add_help=False)
    root.add_argument("--root", type=Path, default=None, metavar="DIR",
                      help="folder of the C4 simulation outputs (default: <OUT>/sim/assoc)")
    busy = argparse.ArgumentParser(add_help=False)
    busy.add_argument("--force-busy", action="store_true", help="do not wait while the machine is busy")
    pick = argparse.ArgumentParser(add_help=False)
    pick.add_argument("--arm", nargs="+", choices=ARMS, default=None, metavar="ARM", help="the cells of these arms")
    pick.add_argument("--cell", nargs="+", default=None, metavar="ID",
                      help="these cells, by cell id (for example arm=A,rho=0,rel_x=0.25,rel_y=0.25,omega=0)")
    ap = argparse.ArgumentParser(prog="python -m sagmb.sim.assoc", description="C4 simulation study, command by "
                                                                                "command")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inputs", parents=[root], help="write sim_assoc_structure.csv from the stored design files")
    p.add_argument("--check", action="store_true", help="build again and compare with the committed table")
    p = sub.add_parser("calibrate", parents=[root, busy], help="the calibration of the cells, when not stored yet")
    p.add_argument("--redo", action="store_true", help="compute the calibration again and replace the stored one")
    p = sub.add_parser("run", parents=[root, busy, pick], help="the replicates that are not stored yet")
    p.add_argument("--shard", type=shard, default=(0, 1), metavar="i/n",
                   help="this process takes part i of n of the work (default 0/1: all)")
    p.add_argument("--limit", type=positive, default=None, metavar="N",
                   help="only the replicate indices below N of each cell (a trial run)")
    p.add_argument("--batch", type=positive, default=None, metavar="N",
                   help="replicates per part file (default: 100 without the bootstrap, 20 with it, 10 in arms B "
                        "and H)")
    sub.add_parser("status", parents=[root, pick], help="replicates and rows by status word, per cell")
    sub.add_parser("timing", parents=[root, pick], help="recorded wall time and peak memory per arm")
    p = sub.add_parser("tables", parents=[root, pick], help="the summary tables, then the rules")
    p.add_argument("--partial", action="store_true",
                   help="write the tables of the complete cells of an incomplete run (no outcome of a rule)")
    p_rules = sub.add_parser("rules", parents=[root], help="rules 10 to 13 on the companion table")
    for q in (p, p_rules):
        q.add_argument("--out-dir", type=Path, default=None, metavar="DIR",
                       help="default: data/sagmb/tables for the default root, <root>/tables for another root; "
                            "needed with a selection of cells, which never writes into that folder")
    return ap


def thread_caps() -> None:
    """Start the command again with the thread caps of ``common.thread_env()`` when the environment lacks one of
    the thread variables (a cap only takes effect in a process that has not loaded the libraries yet).  A variable
    that is set keeps its value."""
    if all(v in os.environ for v in common.THREAD_VARS):
        return
    env = common.thread_env()
    env.update({v: os.environ[v] for v in common.THREAD_VARS if v in os.environ})
    sys.stdout.flush()
    os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], env)


def selection(a: argparse.Namespace, commands):
    """The cells that the arguments of a command select, in the order of the grid; None for a command that takes
    no cells.  ``run`` takes the grid on the loaded inputs, the other commands the grid on the table of the
    structure."""
    if a.command in FROM_INPUTS:
        cells = commands.cells_of_inputs(commands.load_inputs())
    elif a.command in FROM_TABLE:
        cells = commands.cells_of_table()
    else:
        return None
    return commands.select(cells, a.arm, a.cell)


def dispatch(a: argparse.Namespace, root: Path, cells, commands) -> int:
    """Run the command; the exit status."""
    if a.command == "inputs":
        if a.check:
            return 1 if commands.check_inputs() else 0
        commands.write_inputs()
    elif a.command == "calibrate":
        return STOPPED if commands.calibrate(root, redo=a.redo, wait=not a.force_busy).stopped else 0
    elif a.command == "run":
        done = commands.run(root, cells, shard=a.shard, limit=a.limit, batch=a.batch, wait=not a.force_busy)
        print(f"{sum(done.replicates.values())} replicates run in {len(done.replicates)} cells", flush=True)
        return STOPPED if done.stopped else 0
    elif a.command == "tables":
        made = commands.tables(root, cells, a.out_dir, partial=a.partial)
        print(f"{len(made.tables)} tables written; {len(made.missing)} cells incomplete", flush=True)
        return INCOMPLETE if len(made.missing) and not a.partial else 0
    elif a.command == "rules":
        return INCOMPLETE if len(commands.rules(root, a.out_dir).missing) else 0
    elif a.command == "status":
        print("\n".join(commands.status_lines(root, cells)), flush=True)
    elif a.command == "timing":
        print("\n".join(commands.timing_lines(commands.timing(root, cells))), flush=True)
    return 0


def main(argv=None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    if argv is None and a.command in CAPPED:
        thread_caps()
    commands = importlib.import_module("sagmb.sim.assoc.run")      # after the caps: it loads the numerical modules
    root = commands.default_root() if a.root is None else a.root
    try:
        try:
            commands.store_root(root)
            cells = selection(a, commands)
            if a.command == "tables":                  # what a selection of cells must not do
                commands.check_selection(root, commands.is_selection(cells, commands.cells_of_table()), a.out_dir)
        except ValueError as e:
            ap.error(str(e))
        return dispatch(a, root, cells, commands)
    except commands.Stop as e:
        print(f"stopped: {e}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("interrupted: what is stored so far is kept; give the command again to go on", file=sys.stderr,
              flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main())
