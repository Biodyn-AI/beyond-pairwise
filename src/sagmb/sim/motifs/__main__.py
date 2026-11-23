"""Command line of the C3 simulation study: ``python -m sagmb.sim.motifs <command>``.

The commands, in the order of a run (the functions are in ``sagmb.sim.motifs.run``):

* ``inputs [--check]``: build the real-design inputs from the pinned files and write ``sim_motifs_inputs.csv``
  into ``data/sagmb/tables``; with ``--check`` build them again and compare with the committed table (exit 1 on a
  difference).  Every other command reads the committed table.
* ``pilot``: the PIT pilot of each selected cell with N4 replicates, on its timing-only dataset ``timing0``; the
  outcome is stored under ``pilot/`` of the output root and a stored outcome is kept.
* ``run [--shard i/n] [--limit N] [--batch N]``: the replicates of the selected cells that are not stored yet.
  Two processes run side by side with ``--shard 0/2`` and ``--shard 1/2``.  ``--limit N``: only the replicate
  indices below N (a trial run).  A cell with a pilot needs its outcome.
* ``truth [--shard i/n]``: the truth units of the selected arm-A and arm-M cells whose replicates are stored, at
  the k values that the replicates realised; a unit whose file exists is not run again.
* ``tables [--out-dir DIR] [--partial]``: the summary tables, then the rules.  The tables written, the cells
  short of their R and the truths that are not complete (cell, score, k, what is missing) are listed.  While a
  cell or a truth of the selection is missing, the tables that have a row are written and
  ``sim_motifs_switch_outcomes.csv`` is not (exit 4); with ``--partial`` it is written with the note 'written
  from an incomplete run: <n> cells and <m> truths missing' in every row (exit 4 as well).
* ``rules [--out-dir DIR] [--partial]``: rules 7 to 9 and the coverage flag on the switch tables of the tables
  folder, written to ``sim_motifs_switch_outcomes.csv`` under the same condition; one line per rule with its
  value.
* ``status``: per cell, the replicates stored of R, what its pilot chose, the truth units done of those planned
  and the replicates without k values (which add no k to the truths).
* ``timing [--blocks arm|cell]``: wall seconds per cell and method block, process-hours per arm and tier, the
  Tier 1 cost next to the budget of the plan and the Tier 2 condition of ``sim.motifs_tier2``.

Cells are selected with ``--tier 1|2``, ``--arm ARM ...`` and ``--cell ARM.NAME ...`` (for example ``A.A1``).
Without any of them ``pilot``, ``run`` and ``truth`` take Tier 1 (Tier 2, arm O1, runs only when it is named),
``status`` and ``timing`` take both tiers, and ``tables`` and ``rules`` leave the cells to the tables module
(every cell of the design: when Tier 2 did not run, the final tables are those of ``--tier 1``).  Every command
takes ``--root DIR`` (default ``<OUT>/sim/motifs``; a scratch folder named ``motifs`` for a trial run; ``inputs``
does not use it).  The tables and the outcomes of the rules go to ``--out-dir``; without it to
``data/sagmb/tables`` for the default root and to ``<root>/tables`` for any other root, so a trial never writes
into the committed tables folder.  ``pilot``, ``run`` and ``truth`` wait while the machine is busy
(``--force-busy`` runs at once) and stop, with what is finished written, when the file ``STOP`` exists under the
output root.  Started from a shell, ``pilot``, ``run``, ``truth`` and ``tables`` run with the thread caps of
``shared.threads_per_process``: when the environment lacks one of the thread variables the command starts itself
again with ``common.thread_env()``, keeping the variables that are set, before the numerical modules are loaded.

Exit status: 0; 1 when the output of an earlier command is missing (the message says which) or ``inputs --check``
finds a difference; 2 for a wrong argument; 3 when the STOP file ended the command; 4 when ``tables`` or ``rules``
found a cell short of its R or a truth that is not complete (with or without ``--partial``); 130 when
interrupted (what is stored so far is kept).
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

from sagmb import common
from sagmb.sim.motifs import design as D

CAPPED = ("pilot", "run", "truth", "tables")   # the commands that compute: they run with the thread caps
SELECTING = ("pilot", "run", "truth", "tables", "rules", "status", "timing")
TIER_1_BY_DEFAULT = ("pilot", "run", "truth")
MODULE_DEFAULT = ("tables", "rules")           # without a selection: the cells that the tables module takes
STOPPED = 3                                    # exit status when the STOP file ended a command
INCOMPLETE = 4                                 # ... when tables or rules found a cell or a truth missing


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
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"a count of at least 1, not {text!r}")
    return n


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(add_help=False)
    root.add_argument("--root", type=Path, default=None, metavar="DIR",
                      help="folder of the C3 simulation outputs (default: <OUT>/sim/motifs)")
    busy = argparse.ArgumentParser(add_help=False)
    busy.add_argument("--force-busy", action="store_true", help="do not wait while the machine is busy")
    pick = argparse.ArgumentParser(add_help=False)
    pick.add_argument("--tier", type=int, choices=(1, 2), default=None, help="the cells of this tier")
    pick.add_argument("--arm", nargs="+", choices=D.ARMS, default=None, metavar="ARM",
                      help=f"the cells of these arms ({' '.join(D.ARMS)})")
    pick.add_argument("--cell", nargs="+", default=None, metavar="ARM.NAME", help="these cells, for example A.A1")
    part = argparse.ArgumentParser(add_help=False)
    part.add_argument("--shard", type=shard, default=(0, 1), metavar="i/n",
                      help="this process takes part i of n of the work (default 0/1: all)")
    out = argparse.ArgumentParser(add_help=False)
    out.add_argument("--out-dir", type=Path, default=None, metavar="DIR",
                     help="default: data/sagmb/tables for the default root, <root>/tables for another root")
    out.add_argument("--partial", action="store_true",
                     help="write the outcomes of the rules also from an incomplete run, with a note in every row")
    ap = argparse.ArgumentParser(prog="python -m sagmb.sim.motifs", description="C3 simulation study, command by "
                                                                                 "command")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inputs", parents=[root], help="write sim_motifs_inputs.csv from the pinned files")
    p.add_argument("--check", action="store_true", help="build again and compare with the committed table")
    sub.add_parser("pilot", parents=[root, busy, pick], help="the PIT pilots that are not stored yet")
    p = sub.add_parser("run", parents=[root, busy, pick, part], help="the replicates that are not stored yet")
    p.add_argument("--limit", type=positive, default=None, metavar="N",
                   help="only the replicate indices below N of each cell (a trial run)")
    p.add_argument("--batch", type=positive, default=None, metavar="N",
                   help="replicates per part file (default: 1 in arm A, 10 elsewhere)")
    sub.add_parser("truth", parents=[root, busy, pick, part], help="the truth units that are not stored yet")
    sub.add_parser("tables", parents=[root, pick, out], help="the summary tables, then the rules")
    sub.add_parser("rules", parents=[root, pick, out], help="rules 7 to 9 and the coverage flag on the switch tables")
    sub.add_parser("status", parents=[root, pick], help="replicates, pilots and truth units per cell")
    p = sub.add_parser("timing", parents=[root, pick], help="wall time per cell, method block, arm and tier")
    p.add_argument("--blocks", choices=("arm", "cell"), default="arm", help="the block seconds per arm or per cell")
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
    """The design cells that the arguments of a command select; None for a command without cells, and for
    ``tables`` and ``rules`` without a selection (the default of the tables module)."""
    if a.command not in SELECTING:
        return None
    if a.command in MODULE_DEFAULT and a.tier is None and not a.arm and not a.cell:
        return None
    return commands.select(a.tier, a.arm, a.cell, default_tier=1 if a.command in TIER_1_BY_DEFAULT else None)


def dispatch(a: argparse.Namespace, root: Path, cells, commands) -> int:
    """Run the command; the exit status."""
    if a.command == "inputs":
        if a.check:
            return 1 if commands.check_inputs() else 0
        commands.write_inputs()
    elif a.command == "pilot":
        done = commands.pilot(root, cells, wait=not a.force_busy)
        print(f"{len(done.cells)} pilots run", flush=True)
        return STOPPED if done.stopped else 0
    elif a.command == "run":
        done = commands.run(root, cells, shard=a.shard, limit=a.limit, batch=a.batch, wait=not a.force_busy)
        print(f"{sum(done.replicates.values())} replicates run in {len(done.replicates)} cells", flush=True)
        return STOPPED if done.stopped else 0
    elif a.command == "truth":
        done = commands.truth(root, cells, shard=a.shard, wait=not a.force_busy)
        print(f"{sum(done.units.values())} truth units run in {len(done.units)} cells; {len(done.not_ready)} cells "
              "without their replicates", flush=True)
        return STOPPED if done.stopped else 0
    elif a.command == "tables":
        made = commands.tables(root, cells, a.out_dir, partial=a.partial)
        print(f"{len(made.tables)} tables written; {len(made.missing.cells)} cells and {len(made.missing.truths)} "
              "truths incomplete", flush=True)
        return INCOMPLETE if made.missing.any else 0
    elif a.command == "rules":
        return INCOMPLETE if commands.rules(root, cells, a.out_dir, partial=a.partial).missing.any else 0
    elif a.command == "status":
        print("\n".join(commands.status_lines(root, cells)), flush=True)
    elif a.command == "timing":
        print("\n".join(commands.timing_lines(commands.timing(root, cells), by=a.blocks)), flush=True)
    return 0


def main(argv=None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    if argv is None and a.command in CAPPED:
        thread_caps()
    commands = importlib.import_module("sagmb.sim.motifs.run")     # after the caps: it loads the numerical modules
    root = commands.default_root() if a.root is None else a.root
    try:
        commands.store_root(root)
        cells = selection(a, commands)
    except ValueError as e:
        ap.error(str(e))
    try:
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
