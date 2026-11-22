"""Command line of the C1 simulation study: ``python -m sagmb.sim.cond <command>``.

The commands, in the order of ``sim.cond_sequencing`` (the functions are in ``sagmb.sim.cond.run``):

* ``calibrate [--step 1|3] [--only-truths] [--cells ID ...] [--redo]``: step 0 (gene calibration, tau
  calibration, reachability) and the truths of the step-1 cells, stored in ``sim_cond_calibration.csv`` under the
  output root.  A stored truth is kept, so the command can be given again after an interruption.  With
  ``--step 3``, after ``jstar``: S4b and S5 are prepared at the provisional J*, in one process, before their
  replicates run in two.
* ``run --step 1|3 [--scenario S ...] [--cells ID ...] [--shard i/n] [--limit N] [--batch N]``: the replicates
  of the selected cells that are not stored yet.  Two processes run side by side with ``--shard 0/2`` and
  ``--shard 1/2``.  Step 3 (S4b and S5) needs the provisional J* of ``jstar``.
* ``status [--step 1|3]``: per scenario, the cells complete, started and not started, the replicates done over
  the replicates planned, and the mean wall time per replicate.
* ``tables --step 1|3 [--out-dir DIR]``: the summary tables and the switch input rows of the complete cells, into
  ``data/sagmb/tables``; the cells left out are named.
* ``jstar``: the provisional J* of ``cond.j_min_rule`` from the stored S0 rule and check cells.
* ``timing [--scenario S ...]``: mean wall time per replicate and projected CPU-hours per scenario.

Every command takes ``--root DIR`` (default ``<OUT>/sim/cond``).  ``calibrate`` and ``run`` wait while the machine
is busy (``--force-busy`` runs at once).  Started from a shell, ``calibrate``, ``run`` and ``tables`` run with the
thread caps of ``shared.threads_per_process``: when the environment lacks one of the thread variables the command
starts itself again with ``common.thread_env()``, keeping the variables that are set.

Exit status: 0; 1 when the output of an earlier command is missing or not complete (the message says which); 2 for
a wrong argument; 130 when interrupted (the replicates and truths stored so far are kept).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from sagmb import common
from sagmb.sim.cond import design as D
from sagmb.sim.cond import run as commands

CAPPED = ("calibrate", "run", "tables")        # the commands that compute: they run with the thread caps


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
                      help="folder of the C1 simulation outputs (default: <OUT>/sim/cond)")
    busy = argparse.ArgumentParser(add_help=False)
    busy.add_argument("--force-busy", action="store_true", help="do not wait while the machine is busy")
    ap = argparse.ArgumentParser(prog="python -m sagmb.sim.cond", description="C1 simulation study, step by step "
                                                                               "(sim.cond_sequencing)")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("calibrate", parents=[root, busy], help="step 0 and the truths of the cells of a step")
    p.add_argument("--step", type=int, choices=sorted(D.STEPS), default=1,
                   help="the truths of this step (default 1; 3: S4b and S5 are prepared at the provisional J*)")
    p.add_argument("--only-truths", action="store_true",
                   help="never run step 0 (it runs when the output root holds no calibration table)")
    p.add_argument("--cells", nargs="+", metavar="ID", help="truths of these cells of the step only")
    p.add_argument("--redo", action="store_true", help="compute the stored truths of the selected cells again")
    p = sub.add_parser("run", parents=[root, busy], help="the replicates of a step that are not stored yet")
    p.add_argument("--step", type=int, choices=sorted(D.STEPS), required=True)
    p.add_argument("--scenario", nargs="+", metavar="S", help=f"scenarios of the step ({' '.join(D.SCENARIOS)})")
    p.add_argument("--cells", nargs="+", metavar="ID", help="cell ids (or cell labels) of the step")
    p.add_argument("--shard", type=shard, default=(0, 1), metavar="i/n",
                   help="this process takes the replicates r with r %% n == i (default 0/1: all)")
    p.add_argument("--limit", type=positive, default=None, metavar="N",
                   help="at most the first N replicates of each cell (a smoke run or a timing run)")
    p.add_argument("--batch", type=positive, default=commands.BATCH, metavar="N",
                   help=f"replicates per part file (default {commands.BATCH})")
    p = sub.add_parser("status", parents=[root], help="cells and replicates done, per scenario")
    p.add_argument("--step", type=int, choices=sorted(D.STEPS), default=None)
    p = sub.add_parser("tables", parents=[root], help="summary tables and switch input rows of the complete cells")
    p.add_argument("--step", type=int, choices=sorted(D.STEPS), required=True)
    p.add_argument("--out-dir", type=Path, default=None, metavar="DIR", help="default: data/sagmb/tables")
    sub.add_parser("jstar", parents=[root], help="the provisional J* from the stored S0 rule and check cells")
    p = sub.add_parser("timing", parents=[root], help="wall time per replicate and projected CPU-hours")
    p.add_argument("--scenario", nargs="+", metavar="S", help="scenarios (default: all)")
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


def selection(a: argparse.Namespace):
    """The design cells that the arguments of a command select (None: the default of the command)."""
    if a.command == "calibrate":
        return commands.select(a.step, ids=a.cells)
    if a.command == "run":
        return commands.select(a.step, a.scenario, a.cells)
    if a.command in ("status", "tables"):
        return commands.select(a.step)
    if a.command == "timing":
        return commands.select(None, a.scenario)
    return None


def dispatch(a: argparse.Namespace, root: Path, cells) -> None:
    if a.command == "calibrate":
        commands.calibrate(root, cells, only_truths=a.only_truths, redo=a.redo, wait=not a.force_busy)
    elif a.command == "run":
        done = commands.run(root, cells, shard=a.shard, limit=a.limit, batch=a.batch, wait=not a.force_busy)
        print(f"{sum(done.replicates.values())} replicates run in {len(done.replicates)} cells; "
              f"{len(done.unreachable)} cells unreachable and not run", flush=True)
    elif a.command == "status":
        print(commands.show(commands.status(root, cells)), flush=True)
    elif a.command == "tables":
        made = commands.tables(root, cells, a.out_dir, earlier=commands.select(1) if a.step == 3 else ())
        print(f"{len(made.tables)} tables written; {len(made.left_out)} cells left out", flush=True)
    elif a.command == "jstar":
        commands.jstar(root)
    elif a.command == "timing":
        print(commands.show(commands.timing(root, cells)), flush=True)


def main(argv=None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    root = commands.default_root() if a.root is None else a.root
    try:
        commands.store_root(root)
        cells = selection(a)
    except ValueError as e:
        ap.error(str(e))
    if argv is None and a.command in CAPPED:
        thread_caps()
    try:
        dispatch(a, root, cells)
    except commands.Stop as e:
        print(f"stopped: {e}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("interrupted: what is stored so far is kept; give the command again to go on", file=sys.stderr,
              flush=True)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
