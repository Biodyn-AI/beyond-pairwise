"""Command line of the C2 (lead-lag) simulation study: ``python -m sagmb.sim.leadlag <command>``.

The commands, in the order of a run (the functions are in ``sagmb.sim.leadlag.run``):

* ``inputs [--check]``: build the design scalars from the pinned files and write
  ``sim_leadlag_design_scalars.csv`` into ``data/sagmb/tables``; with ``--check`` build them again and compare with
  the committed table, numbers to a relative tolerance of 1e-9 (exit 1 on a difference).
* ``calibrate``: build the parameter file of each selected design under ``params/`` of the output root, once and
  in one process, a design after the design whose sets it takes; a file that exists is kept.  One line per design
  with its calibration time, the sets at a bound and the sets outside the tolerance.  Beside the parameter file of
  the global test it writes ``m10.indegree.csv``, the in-degrees of the simulated graph against those of all
  screened E2 targets (also when the parameter file exists and the report does not).
* ``run [--shard i/n] [--limit N] [--batch N] [--no-restart]``: the replicates of the selected designs that are
  not stored yet, the cheap designs first.  Two processes run side by side with ``--shard 0/2`` and
  ``--shard 1/2``.  ``--limit N``: only the replicate indices below N (a trial run).  A design with replicates to
  run needs its parameter file (exit 1 without it), so that two processes never build one at once.  After 150
  replicates, or when its peak resident memory has passed 6 GiB, the process finishes its part file and replaces
  itself with a fresh process that takes the same command and resumes from the stores (each restart is said);
  ``--no-restart`` keeps one process.
* ``tables [--out-dir DIR] [--partial]``: the summary tables (every table is written, one without a row with its
  header only), a copy of the in-degree report as ``sim_leadlag_m10_indegree.csv``, then the rules.  The designs
  and cells short of their R and the tables written are listed; while one is short the command ends with 4, and
  with 0 under ``--partial``.  ``sim_leadlag_switch_outcomes.csv`` is written when the designs that the rules read
  (the six cells of the global test, mimic_B_plasma, fullmimic_B_plasma) hold their R, whatever else is stored;
  while one of them is short it is not written, and with ``--partial`` it is written with the note 'written from
  an incomplete run: <n> designs or cells that the rules read are short of their replicates' in every row.
  With a selection of designs (``--design``, ``--tier 2``) the tables hold the rows of the selection only: the
  command then needs ``--out-dir`` with a folder other than the tables folder of the root (exit 2 without it) and
  writes no outcome of a rule.
* ``rules [--out-dir DIR] [--partial]``: rules 4 to 6 on the switch tables of the tables folder, written to
  ``sim_leadlag_switch_outcomes.csv`` under the same conditions; one line per rule with its value.  It takes no
  selection of designs (exit 2).
* ``status``: per design and per cell of the global test, the replicates planned, stored and missing, and whether
  the parameter file exists.
* ``timing``: the recorded wall time per store and per design in process-hours, with the calibration times, the
  Tier 1 total next to the figure of the plan (68.2 CPU-h; printed, nothing is gated) and a projection for the
  replicates still to run.

Designs are selected with ``--tier 1|2`` and ``--design NAME ...`` (``m10`` stands for the six cells of the global
test).  Without either, ``calibrate``, ``run``, ``status`` and ``timing`` take Tier 1 (Tier 2 runs only when it is
named), and ``tables`` and ``rules`` leave the designs to the tables module (every Tier 1 design; ``--tier 1``
alone is no selection).  Every command takes ``--root DIR`` (default ``<OUT>/sim/leadlag``; a scratch folder named
``leadlag`` for a trial run; ``inputs`` does not use it).  The tables and the outcomes of the rules go to
``--out-dir``; without it to
``data/sagmb/tables`` for the default root and to ``<root>/tables`` for any other root, so a trial never writes
into the committed tables folder.  ``calibrate`` and ``run`` wait while the machine is busy (``--force-busy`` runs
at once; ``run`` looks before every dataset) and stop, with what is finished written, when the file ``STOP``
exists under the output root.  Started from a shell, ``calibrate``, ``run`` and ``tables`` run with the thread
caps of ``shared.threads_per_process``: when the environment lacks one of the thread variables the command starts
itself again with ``common.thread_env()``, keeping the variables that are set, before the numerical modules are
loaded.

Exit status: 0; 1 when the output of an earlier command is missing (the message says which) or ``inputs --check``
finds a difference; 2 for a wrong argument (also ``tables`` with a selection of designs and no folder of its own,
and ``rules`` with a selection); 3 when the STOP file ended the command; 4 when ``tables`` or ``rules`` found a
design or a cell short of its R and ``--partial`` was not given; 130 when interrupted (what is stored so far is
kept).
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

from sagmb import common
from sagmb.sim.leadlag import design as D

CAPPED = ("calibrate", "run", "tables")        # the commands that compute: they run with the thread caps
SELECTING = ("calibrate", "run", "tables", "rules", "status", "timing")
MODULE_DEFAULT = ("tables", "rules")           # without a selection: the designs that the tables module takes
STOPPED = 3                                    # exit status when the STOP file ended a command
INCOMPLETE = 4                                 # ... when tables or rules found a design or a cell short of its R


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
                      help="folder of the C2 simulation outputs (default: <OUT>/sim/leadlag)")
    busy = argparse.ArgumentParser(add_help=False)
    busy.add_argument("--force-busy", action="store_true", help="do not wait while the machine is busy")
    pick = argparse.ArgumentParser(add_help=False)
    pick.add_argument("--tier", type=int, choices=(1, 2), default=None, help="the designs of this tier")
    pick.add_argument("--design", nargs="+", choices=D.DESIGNS, default=None, metavar="NAME",
                      help=f"these designs ({' '.join(D.DESIGNS)})")
    part = argparse.ArgumentParser(add_help=False)
    part.add_argument("--shard", type=shard, default=(0, 1), metavar="i/n",
                      help="this process takes part i of n of the work (default 0/1: all)")
    out = argparse.ArgumentParser(add_help=False)
    out.add_argument("--out-dir", type=Path, default=None, metavar="DIR",
                     help="default: data/sagmb/tables for the default root, <root>/tables for another root; needed "
                          "with a selection of designs, which never writes into that folder")
    out.add_argument("--partial", action="store_true",
                     help="write the outcomes of the rules also from an incomplete run, with a note in every row")
    ap = argparse.ArgumentParser(prog="python -m sagmb.sim.leadlag", description="C2 simulation study, command by "
                                                                                  "command")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inputs", parents=[root], help="write sim_leadlag_design_scalars.csv from the pinned files")
    p.add_argument("--check", action="store_true", help="build again and compare with the committed table")
    sub.add_parser("calibrate", parents=[root, busy, pick], help="the parameter files that do not exist yet")
    p = sub.add_parser("run", parents=[root, busy, pick, part], help="the replicates that are not stored yet")
    p.add_argument("--limit", type=positive, default=None, metavar="N",
                   help="only the replicate indices below N of each design or cell (a trial run)")
    p.add_argument("--batch", type=positive, default=None, metavar="N",
                   help="replicates per part file (default: 50 global test, 25 one-factor, 5 core and mimic, 2 "
                        "full-size)")
    p.add_argument("--no-restart", action="store_true",
                   help="keep one process: no fresh process after 150 replicates or above 6 GiB of peak memory")
    sub.add_parser("tables", parents=[root, pick, out], help="the summary tables, then the rules")
    sub.add_parser("rules", parents=[root, pick, out], help="rules 4 to 6 on the switch tables")
    sub.add_parser("status", parents=[root, pick], help="replicates and parameter files per design and cell")
    sub.add_parser("timing", parents=[root, pick], help="wall time per store and design, next to the plan's figure")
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
    """The designs that the arguments of a command select; None for a command without designs, and for ``tables``
    and ``rules`` without a selection (the default of the tables module)."""
    if a.command not in SELECTING:
        return None
    if a.command in MODULE_DEFAULT and a.tier is None and not a.design:
        return None
    return commands.select(a.tier, a.design, default_tier=1)


def dispatch(a: argparse.Namespace, root: Path, designs, commands, own_process: bool = False) -> int:
    """Run the command; the exit status.  ``own_process``: the command is the command line of this process, which
    ``run`` may then replace with a fresh one."""
    if a.command == "inputs":
        if a.check:
            return 1 if commands.check_inputs() else 0
        commands.write_inputs()
    elif a.command == "calibrate":
        done = commands.calibrate(root, designs, wait=not a.force_busy)
        print(f"{len(done.designs)} parameter files built", flush=True)
        return STOPPED if done.stopped else 0
    elif a.command == "run":
        done = commands.run(root, designs, shard=a.shard, limit=a.limit, batch=a.batch, wait=not a.force_busy,
                            restart=own_process and not a.no_restart)
        print(f"{sum(done.replicates.values())} replicates run in {len(done.replicates)} stores", flush=True)
        if done.restart:
            commands.restart_process()                 # does not return
        return STOPPED if done.stopped else 0
    elif a.command == "tables":
        made = commands.tables(root, designs, a.out_dir, partial=a.partial)
        print(f"{len(made.tables)} tables written; {len(made.missing)} designs or cells incomplete", flush=True)
        return INCOMPLETE if len(made.missing) and not a.partial else 0
    elif a.command == "rules":
        found = commands.rules(root, designs, a.out_dir, partial=a.partial)
        return INCOMPLETE if len(found.missing) and not a.partial else 0
    elif a.command == "status":
        print("\n".join(commands.status_lines(root, designs)), flush=True)
    elif a.command == "timing":
        print("\n".join(commands.timing_lines(commands.timing(root, designs))), flush=True)
    return 0


def main(argv=None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    if argv is None and a.command in CAPPED:
        thread_caps()
    commands = importlib.import_module("sagmb.sim.leadlag.run")    # after the caps: it loads the numerical modules
    root = commands.default_root() if a.root is None else a.root
    try:
        commands.store_root(root)
        designs = selection(a, commands)
        if a.command in MODULE_DEFAULT:                 # what a selection of designs must not do
            commands.check_selection(a.command, root, designs, a.out_dir)
    except ValueError as e:
        ap.error(str(e))
    try:
        return dispatch(a, root, designs, commands, own_process=argv is None)
    except commands.Stop as e:
        print(f"stopped: {e}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("interrupted: what is stored so far is kept; give the command again to go on", file=sys.stderr,
              flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main())
