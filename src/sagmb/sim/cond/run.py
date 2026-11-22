"""The C1 simulation study, command by command: the functions behind ``python -m sagmb.sim.cond <command>``.

The commands follow the order of ``sim.cond_sequencing``:

* :func:`calibrate` (step 0 and the truths of step 1): the gene calibration, the tau calibration and the
  reachability checks (``calibrate.run``), then the true estimands of every step-1 cell that ``truth.truth``
  covers, each stored in the calibration table as soon as it is computed, then the truths that a special scenario
  computes itself (S4a; with the cells of step 3, S4b and S5 at J*).  A truth already stored is kept, so the
  command can be given again after an interruption.
* :func:`run` (steps 1 and 3): for each selected cell, in the order of the design, the replicates that its record
  store does not hold yet: draw, analyse, store (``store.run``).  A cell recorded as unreachable is not run and is
  listed.  S4a, S4b, S5 and S6 go through their own modules (``prepare`` once per process, ``replicate`` per
  replicate; :func:`prepared`).  Step 3 runs at the provisional J* that :func:`jstar` wrote.
* :func:`jstar` (step 2): ``cond.j_min_rule`` on the count rows of the S0 rule and check cells, through
  ``rules.j_min``; the provisional J* goes to ``j_star.json``.
* :func:`tables`: the summary tables and the switch input rows of the cells whose replicates are complete
  (``tables.write_tables``; the rows of the special scenarios from their modules), the calibration table next to
  them, and the timing file of each of these cells; the cells left out are named.
* :func:`status` and :func:`timing`: counts of cells and replicates, and wall times from the record stores.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``sim.cond_sequencing``: the order of the steps, the scenarios of each step, the provisional J* from the S0
  count rows, S4b and S5 at J*, no cell's R depending on J*.
* ``sim.cond_generator`` and ``sim.streams``: every draw of replicate r comes from the cell's dataset label and
  its sub-streams, whatever the process and the order, so an interrupted cell resumes with the same draws and
  two processes may share a cell: process i of n takes the replicates r with r % n == i.
* ``sim.cond_truth``: a cell recorded as unreachable is not run; this is decided before its first replicate.
* ``sim.run_rules`` (ii): records per cell under ``<OUT>/sim/cond/<scenario>/<cell>.parquet``, resumable by
  replicate index; ``<cell>.timing.csv``.  While cells run, the progress lines hold the cell label and counts of
  replicates, never a rate, a failure count or a time.
* ``sim.cond_compute``, ``shared.max_heavy_processes``, ``shared.threads_per_process``: at most two processes
  with two threads each; the kernels are serial.  Its timing probe, cap and reductions are not implemented:
  :func:`timing` projects the cost from the wall times of the stored replicates instead.
* ``sim.cond_metrics``: the tables written into ``data/sagmb/tables``, ``sim_cond_calibration`` among them.

Folders.  ``root`` is ``<OUT>/sim/cond``: the calibration table ``root/sim_cond_calibration.csv``, the records
of a cell ``root/<scenario>/<cell id>.parquet`` (``root/<cell id>.parquet`` where the cell id begins with
``arm=``; :func:`records`), ``root/j_star.json``, and the working files of the special scenarios under
``root/work``.  The summary tables go to ``common.TABLES``.

Before a long piece of work (step 0, a truth, a cell) the commands look at ``common.machine_status()`` and wait
while the machine is busy (:func:`wait_for_machine`).

Readings, where the texts are silent: the truths, which the key lists under step 1, are computed by the command
of step 0, because an S3 cell cannot be drawn without the latent effect of its truth; the rule of step 2 reads
the count rows that the tables command writes, computed again from the stored records of the 150 cells; one
CPU-hour is 3,600 wall seconds of one process; a cell without a stored timing is projected at the mean of its
scenario.
"""
from __future__ import annotations

import dataclasses
import importlib
import io
import json
import math
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.sim import store
from sagmb.sim.cond import calibrate as C
from sagmb.sim.cond import design as D
from sagmb.sim.cond import generator as G
from sagmb.sim.cond import replicate as R
from sagmb.sim.cond import tables as T
from sagmb.sim.cond import truth as TR

SPECIAL = ("s4a", "s4b", "s5", "s6")   # scenarios with a module of their own: prepare, replicate, tables
TRUTHS = tuple(s for s in D.STEP_1 if s not in ("s4a", "dvar"))    # scenarios whose cells have a truth.truth
J_STAR = "j_star.json"
J_VALUES = tuple(D.J_MIN_RUNGS.values()) + (D.J_MIN_PROTECTED,)    # the values that cond.j_min_rule can give
SWITCH_ROWS = "switch_inputs"          # the name under which a special module returns its count rows
BATCH = 50                             # replicates per part file of a record store
POLL_SECONDS = 60.0                    # between two looks at a busy machine
COMPLETE, INCOMPLETE, UNREACHABLE, NO_TRUTH = ("complete", "replicates not complete", "unreachable, not run",
                                               "no stored truth")


class Stop(RuntimeError):
    """A command cannot go on because the output of an earlier command is missing or not complete.  The command
    line prints the message and exits with 1."""


def _say(message: str) -> None:
    print(message, flush=True)


# ----------------------------------------------------------------------------
# Folders, cells, calibration table
# ----------------------------------------------------------------------------


def default_root() -> Path:
    """The folder of the C1 simulation outputs, ``<OUT>/sim/cond``."""
    return common.OUT / "sim" / D.COMPONENT


def store_root(root) -> Path:
    """The folder that ``store.Store`` takes for the records under ``root``: a store adds the component folder
    itself, so ``root`` is a folder named ``cond`` and the stores start at its parent."""
    root = Path(root)
    if root.name != D.COMPONENT:
        raise ValueError(f"the output root is a folder named {D.COMPONENT!r} (<OUT>/sim/{D.COMPONENT}), not {root}")
    return root.parent


def records(root, cell) -> store.Store:
    """The record store of a cell: ``root/<scenario>/<cell id>.parquet``, or ``root/<cell id>.parquet`` where
    the cell id begins with ``arm=`` (``sim.run_rules`` (ii))."""
    return store.Store(store_root(root), cell.stem)


def n_stored(st: store.Store, n: int) -> int:
    """The number of replicates r < n that a store holds."""
    return sum(1 for r in st.done() if r < n)


def select(step: int | None = None, scenarios=None, ids=None) -> list:
    """The design cells of a sequencing step (of both steps without ``step``), in the order of the design,
    narrowed to ``scenarios`` (tokens) and to ``ids``: cell ids, or cell labels with or without ``sim.cond.``."""
    steps = tuple(D.STEPS) if step is None else (int(step),)
    cells = [c for s in steps for c in D.step_cells(s)]
    if scenarios:
        unknown = [s for s in scenarios if s not in D.SCENARIOS]
        if unknown:
            raise ValueError(f"not a scenario: {' '.join(unknown)} (the scenarios are {' '.join(D.SCENARIOS)})")
        outside = [s for s in scenarios if not any(s in D.STEPS[k] for k in steps)]
        if outside:
            raise ValueError(f"not a scenario of step {step}: {' '.join(outside)}")
        cells = [c for c in cells if c.scenario in scenarios]
    if ids:
        names = {name: c.stem for c in cells for name in (c.cell_id, C.cell_key(c), c.stem)}
        unknown = [i for i in ids if i not in names]
        if unknown:
            raise ValueError(f"not a cell of the selection: {' '.join(unknown)}")
        wanted = {names[i] for i in ids}
        cells = [c for c in cells if c.stem in wanted]
    return cells


def calibration_file(root) -> Path:
    return Path(root) / C.TABLE


def read_calibration(root) -> C.Calibration:
    """The calibration table under ``root``."""
    path = calibration_file(root)
    if not path.is_file():
        raise Stop(f"no calibration table {path}: give the command 'calibrate' first")
    return C.read(path)


def write_calibration(calibration: C.Calibration, root) -> Path:
    """Write the calibration table under ``root`` (to a temporary name of this process, then renamed: the table
    exists whole at any time)."""
    path = calibration_file(root)
    tmp = path.with_name(f"_tmp.{os.getpid()}.{path.name}")
    C.write(calibration, tmp)
    os.replace(tmp, path)
    return path


def unreachable(cell, calibration: C.Calibration) -> bool:
    """True for a cell that the calibration table records as unreachable (``sim.cond_truth``; the quantity
    ``reach.<cell>.unreachable``: an S3 cell, or cell B of S4a once the rows of its module are stored).  Such a
    cell is not run."""
    return calibration.get(f"reach.{C.cell_key(cell)}.unreachable", 0.0) == 1.0


def wait_for_machine(say: Callable[[str], None] = _say, poll: float = POLL_SECONDS) -> None:
    """Return when ``common.machine_status()`` is ok (1-minute load at most 8 and at least 8 GiB of free memory);
    until then look again every ``poll`` seconds."""
    while True:
        st = common.machine_status()
        if st["ok"]:
            return
        say(f"machine busy (load {st['load1']:.1f}, free memory {st['free_gb']:.1f} GiB): waiting {poll:.0f} s")
        time.sleep(poll)


# ----------------------------------------------------------------------------
# The modules of the special scenarios
# ----------------------------------------------------------------------------


def module(name: str):
    """A module of this package that is imported when a command needs it: that of a special scenario (``s4a``,
    ``s4b``, ``s5``, ``s6``), with its entry points ``prepare``, ``replicate`` and ``tables``, or ``rules``."""
    return importlib.import_module(f"{__package__}.{name}")


def _field(obj, name: str, *default):
    """A field of a context or of the result of a rule, given as a mapping or as an object."""
    if isinstance(obj, Mapping):
        return obj.get(name, *default) if default else obj[name]
    return getattr(obj, name, *default)


def _same(stored: float | None, value) -> bool:
    return stored is not None and (stored == float(value) or (math.isnan(stored) and math.isnan(float(value))))


def prepared(scenario: str, calibration: C.Calibration, root, j_star: int | None = None) -> tuple:
    """``(context, calibration table)`` of a special scenario: what ``prepare`` of its module returns (``j_star``
    goes to the scenarios of step 3 only), and the calibration table with the rows of the context.

    A context may hold ``rows`` for the calibration table (the truths that the scenario computes itself, as S4a
    does for its cell B) and ``unreachable``, the ids of its cells that are not run.  When the table lacks one of
    the rows they are added to the table on disk, which is read again first, so that two processes that prepare
    the same scenario write the same table.
    """
    context = module(scenario).prepare(calibration, root, j_star if scenario in D.STEP_3 else None)
    rows = _field(context, "rows", None)
    rows = [] if rows is None else pd.DataFrame(rows, columns=C.COLUMNS).to_dict("records")
    if any(not _same(calibration.get(x["quantity"]), x["value"]) for x in rows):
        calibration = read_calibration(root).add(rows)
        write_calibration(calibration, root)
    return context, calibration


def not_run(cell, context) -> bool:
    """True for a cell that the context of its special scenario names as unreachable."""
    return cell.cell_id in (_field(context, "unreachable", None) or ())


# ----------------------------------------------------------------------------
# Step 0 and the truths
# ----------------------------------------------------------------------------


def full_donor_cell(cell):
    """The full-donor S3 cell whose latent effect a half-donor cell applies (``sim.cond_s3``)."""
    return D.cell("s3", cell.cell_id.replace("arm=half", "arm=full"))


def truth_order(cells) -> list:
    """The cells of ``cells`` that have a truth of ``truth.truth``, in their order, each half-donor S3 cell after
    the full-donor cell that it reuses (which is added when it is not among ``cells``)."""
    out, seen = [], set()
    for cell in cells:
        if cell.scenario not in TRUTHS:
            continue
        group = [cell]
        if cell.scenario == "s3" and cell.value("arm") == "half":
            group.insert(0, full_donor_cell(cell))
        for c in group:
            if c.stem not in seen:
                seen.add(c.stem)
                out.append(c)
    return out


def without_truth(calibration: C.Calibration, cell) -> C.Calibration:
    """The calibration table without the rows of the stored truth of a cell."""
    stored = TR.from_rows(cell, calibration)
    if stored is None:
        return calibration
    names = {x["quantity"] for x in TR.rows(stored, cell)}
    return C.Calibration(calibration.rows[~calibration.rows["quantity"].isin(names)])


def _lacks_last_part(calibration: C.Calibration) -> bool:
    """Whether a table that holds the tau calibration lacks a piece of the last part of step 0 (``C.missing``);
    False for a table without the tau calibration, which ``C.complete`` cannot work on."""
    try:
        return any(C.missing(calibration))
    except KeyError:
        return False


def calibrate(root, cells=None, values: C.Values | None = None, sizes: C.Sizes = C.SIZES, only_truths: bool = False,
              redo: bool = False, wait: bool = True, say: Callable[[str], None] = _say) -> C.Calibration:
    """Step 0 of ``sim.cond_sequencing`` and the truths of ``sim.cond_truth``; returns the calibration table.

    Step 0 (``calibrate.run`` on the design values, ``calibrate.load_values()`` unless ``values`` are given) runs
    when ``root`` holds no calibration table (to run it again, remove the table: the stored truths rest on it),
    and never with ``only_truths``.  Then the truth of every cell of ``cells`` (default: the cells of step 1) that
    ``truth.truth`` covers and whose truth is not stored is computed and stored, the table being written after
    each.  Last, each special scenario with a cell among ``cells`` is prepared once (:func:`prepared`), which
    stores the truths that it computes itself: S4a with the cells of step 1, and S4b and S5 at the provisional J*
    when ``cells`` are those of step 3.  ``redo``: the stored truths of ``cells`` are computed again; a half-donor
    S3 cell is computed again with its full-donor cell only if it is among ``cells``, and what a special scenario
    computes itself is not reached (its module decides what it reads back).
    """
    selected = list(D.step_cells(1)) if cells is None else list(cells)
    j_star = read_j_star(root) if any(D.needs_j_star(c) for c in selected) else None
    path = calibration_file(root)
    if only_truths or path.is_file():
        calibration = read_calibration(root)
        say(f"step 0: read from {path}")
        if not only_truths and _lacks_last_part(calibration):
            # a table written before the last part of step 0 existed: the ceilings at their own pair's tau_lat
            # and the realised values of the laws that are not tau targets (no target is solved again)
            if wait:
                wait_for_machine(say)
            calibration = C.complete(calibration, sizes, save=lambda c: write_calibration(c, root))
            write_calibration(calibration, root)
            say(f"step 0: completed in {path}")
    else:
        if wait:
            wait_for_machine(say)
        calibration = C.run(C.load_values() if values is None else values, sizes,
                            save=lambda c: write_calibration(c, root))
        write_calibration(calibration, root)
        say(f"step 0: written to {path}")
    again = {c.stem for c in selected} if redo else set()
    order = truth_order(selected)
    todo = [c for c in order if c.stem in again or TR.from_rows(c, calibration) is None]
    say(f"truths: {len(order) - len(todo)} of {len(order)} stored")
    for i, cell in enumerate(todo, 1):
        if wait:
            wait_for_machine(say)
        calibration = without_truth(calibration, cell)
        calibration = TR.store(calibration, TR.truth(cell, calibration, sizes), cell)
        write_calibration(calibration, root)
        say(f"truth {i} of {len(todo)} stored: {cell.stem}")
    for scenario in dict.fromkeys(c.scenario for c in selected if c.scenario in SPECIAL):
        if wait:
            wait_for_machine(say)
        context, calibration = prepared(scenario, calibration, root, j_star)
        say(f"{scenario}: prepared, {len(_field(context, 'rows', None) or ())} rows for the calibration table")
    return calibration


# ----------------------------------------------------------------------------
# Replicates
# ----------------------------------------------------------------------------


class Ran(NamedTuple):
    """What :func:`run` did: ``replicates`` (cell label -> replicates run by this call, in the order of the
    cells) and ``unreachable`` (labels of the cells that are not run)."""
    replicates: dict
    unreachable: list


def read_j_star(root) -> int:
    """The provisional J* that :func:`jstar` wrote under ``root``."""
    path = Path(root) / J_STAR
    if not path.is_file():
        raise Stop(f"step 3 runs at the provisional J* and {path} does not exist: give the command 'jstar' when "
                   "the S0 rule and check cells of step 1 are complete")
    return int(json.loads(path.read_text())["j_star"])


def replicate_function(cell, calibration: C.Calibration, context=None) -> Callable[[int], object]:
    """The function r -> record rows of replicate r of a cell: ``replicate`` of the module of a special scenario
    with its ``context``, otherwise ``generator.draw`` and ``replicate.analyse`` with the parameters of the cell."""
    if cell.scenario in SPECIAL:
        replicate = module(cell.scenario).replicate
        return lambda r: replicate(cell, r, context)
    params = C.params(cell, calibration)
    return lambda r: R.analyse(cell, r, G.draw(cell, r, params))


def run(root, cells, shard: tuple[int, int] = (0, 1), limit: int | None = None, batch: int = BATCH,
        wait: bool = True, say: Callable[[str], None] = _say) -> Ran:
    """Run the replicates of ``cells`` that are not stored yet, cell by cell in the order given.

    ``shard = (i, n)``: this process takes the replicates r with r % n == i, so n processes with i = 0..n-1 run
    side by side and never write the same replicate.  ``limit``: at most the first ``limit`` replicates of each
    cell (a smoke run or a timing run; they are replicates like the others and are kept).  ``batch``: replicates
    per part file; a stopped process loses at most the replicates of one batch.  A cell recorded as unreachable
    (in the calibration table, or by the context of its special scenario) is not run.  Before each cell with
    work to do the machine is looked at (``wait``).  One line per cell: its label, the replicates run by this call
    and the replicates stored, and nothing else.
    """
    root, cells = Path(root), list(cells)
    calibration = read_calibration(root)
    j_star = read_j_star(root) if any(D.needs_j_star(c) for c in cells) else None
    skipped = [c.stem for c in cells if unreachable(c, calibration)]
    cells = [c for c in cells if c.stem not in skipped]
    no_effect = [c.stem for c in cells if c.scenario == "s3" and f"truth.{C.cell_key(c)}.Delta" not in calibration]
    if no_effect:
        raise Stop(f"the truths of {len(no_effect)} S3 cells are not stored (first: {no_effect[0]}): give the "
                   "command 'calibrate' first")
    i, n = shard
    contexts: dict = {}
    ran: dict = {}
    for cell in cells:
        last = cell.R if limit is None else min(int(limit), cell.R)
        st = records(root, cell)
        done = st.done()
        count = 0
        if any(r not in done for r in range(i, last, n)):
            if wait:
                wait_for_machine(say)
            context = None
            if cell.scenario in SPECIAL:
                if cell.scenario not in contexts:
                    contexts[cell.scenario], calibration = prepared(cell.scenario, calibration, root, j_star)
                context = contexts[cell.scenario]
                if not_run(cell, context):
                    skipped.append(cell.stem)
                    continue
            count = store.run(st, last, replicate_function(cell, calibration, context), shard=(i, n), batch=batch)
        ran[cell.stem] = count
        say(f"{cell.stem}: {count} replicates run, {n_stored(st, cell.R)} of {cell.R} stored")
    for stem in skipped:
        say(f"{stem}: unreachable, not run")
    return Ran(ran, skipped)


# ----------------------------------------------------------------------------
# Status and timing
# ----------------------------------------------------------------------------


def progress(root, cells) -> pd.DataFrame:
    """One row per cell: ``step``, ``scenario``, ``cell_id``, ``R``, ``unreachable``, ``stored`` (replicates
    r < R in its store), ``timed`` (those with a wall time) and ``wall`` (the sum of their wall seconds)."""
    calibration = C.read(calibration_file(root)) if calibration_file(root).is_file() else None
    rows = []
    for c in cells:
        t = records(root, c).timing()
        wall = t["wall_seconds"].to_numpy(dtype=float)[t["replicate"].to_numpy(dtype=float) < c.R]
        rows.append({"step": 3 if D.needs_j_star(c) else 1, "scenario": c.scenario, "cell_id": c.cell_id, "R": c.R,
                     "unreachable": calibration is not None and unreachable(c, calibration),
                     "stored": int(wall.size), "timed": int(np.isfinite(wall).sum()),
                     "wall": float(np.nansum(wall))})
    return pd.DataFrame(rows, columns=["step", "scenario", "cell_id", "R", "unreachable", "stored", "timed", "wall"])


def status(root, cells) -> pd.DataFrame:
    """Per scenario of ``cells``: the number of cells, of cells complete, started and not started, of cells
    recorded as unreachable (not run, and outside the other counts), the replicates done and planned, and the mean
    wall seconds per stored replicate."""
    rows = []
    for (step, scenario), g in progress(root, cells).groupby(["step", "scenario"], sort=False):
        run_ = g[~g["unreachable"]]
        timed = int(run_["timed"].sum())
        rows.append({"step": step, "scenario": scenario, "cells": len(g),
                     "complete": int((run_["stored"] == run_["R"]).sum()),
                     "started": int(((run_["stored"] > 0) & (run_["stored"] < run_["R"])).sum()),
                     "not_started": int((run_["stored"] == 0).sum()), "unreachable": int(g["unreachable"].sum()),
                     "replicates_done": int(run_["stored"].sum()), "replicates_planned": int(run_["R"].sum()),
                     "wall_s_per_replicate": float(run_["wall"].sum()) / timed if timed else math.nan})
    return pd.DataFrame(rows, columns=["step", "scenario", "cells", "complete", "started", "not_started",
                                       "unreachable", "replicates_done", "replicates_planned",
                                       "wall_s_per_replicate"])


def timing(root, cells) -> pd.DataFrame:
    """Per scenario of ``cells``, and for all of them (last row): the replicates planned, done and still to run,
    the mean wall seconds per stored replicate, and CPU-hours: spent on the stored replicates and projected for
    those still to run.

    A CPU-hour is 3,600 wall seconds of one process (the kernels are serial).  The replicates still to run of a
    cell are projected at the mean wall time of its stored replicates, and those of a cell without a stored
    timing at the mean of its scenario.  The first replicates of a cell run every method of its plan, so a
    projection from a run with ``limit`` is on the high side.  Cells recorded as unreachable are left out.
    """
    p = progress(root, cells)
    p = p[~p["unreachable"]]
    rows = []
    for scenario, g in p.groupby("scenario", sort=False):
        timed, wall = int(g["timed"].sum()), float(g["wall"].sum())
        mean = wall / timed if timed else math.nan
        own = (g["wall"] / g["timed"].where(g["timed"] > 0)).fillna(mean)
        to_run = g["R"] - g["stored"]
        rows.append({"scenario": scenario, "cells": len(g), "replicates_planned": int(g["R"].sum()),
                     "replicates_done": int(g["stored"].sum()), "replicates_to_run": int(to_run.sum()),
                     "wall_s_per_replicate": mean, "cpu_h_done": wall / 3600.0,
                     "cpu_h_to_run": float((to_run * own).sum(min_count=1)) / 3600.0 if to_run.sum() else 0.0})
    out = pd.DataFrame(rows, columns=["scenario", "cells", "replicates_planned", "replicates_done",
                                      "replicates_to_run", "wall_s_per_replicate", "cpu_h_done", "cpu_h_to_run"])
    if len(out):
        total = {c: out[c].sum() for c in out.columns[1:5]} | {"scenario": "all"}
        timed = int(p["timed"].sum())
        total |= {"wall_s_per_replicate": float(p["wall"].sum()) / timed if timed else math.nan,
                  "cpu_h_done": out["cpu_h_done"].sum(), "cpu_h_to_run": out["cpu_h_to_run"].sum(skipna=False)}
        out = pd.concat([out, pd.DataFrame([total])[list(out.columns)]], ignore_index=True)
    return out


def show(frame: pd.DataFrame) -> str:
    """A table of :func:`status` or :func:`timing` as text."""
    return frame.to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-")


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------


class Made(NamedTuple):
    """What :func:`tables` did: ``tables`` (table name -> path of the CSV file) and ``left_out``, one
    ``(cell label, replicates stored, R, reason)`` per cell whose rows are not in the tables."""
    tables: dict
    left_out: list


def cell_state(cell, root, calibration: C.Calibration) -> tuple[int, str]:
    """``(replicates stored, state)`` of a cell for the tables: 'complete', or the reason why it is left out."""
    if unreachable(cell, calibration):
        return 0, UNREACHABLE
    n = n_stored(records(root, cell), cell.R)
    if n < cell.R:
        return n, INCOMPLETE
    if cell.scenario in TRUTHS and cell.scenario not in SPECIAL and TR.from_rows(cell, calibration) is None:
        return n, NO_TRUTH
    return n, COMPLETE


def tables(root, cells, out_dir=None, earlier=(), say: Callable[[str], None] = _say) -> Made:
    """Write the summary tables of ``cells`` (the cells of one sequencing step) into ``out_dir`` (default
    ``common.TABLES``), from the cells whose replicates are complete; the others are named.

    The cell-level scenarios are summarised by ``tables.write_tables`` with their stored truths; the rows of S4a,
    S4b, S5 and S6 come from ``tables`` of their modules (after their ``prepare``) and are passed on as its
    ``extra``, their count rows into the switch input table.  ``earlier``: the cells of an earlier step; the count
    rows of those that are complete are written again, so that the switch input table of step 3 holds the rows of
    the entries of step 1 too (the tables of step 1, written again after those of step 3, leave it without the
    rows of step 3: a line says so).  The calibration table is written next to the summary tables
    (``sim.cond_metrics``), and ``<cell>.timing.csv`` beside the records of every complete cell
    (``sim.run_rules`` (ii)).
    """
    root, cells = Path(root), list(cells)
    out_dir = Path(common.TABLES if out_dir is None else out_dir)
    calibration = read_calibration(root)
    j_star = read_j_star(root) if any(D.needs_j_star(c) for c in cells) else None
    states = [(c,) + cell_state(c, root, calibration) for c in cells]
    ready = [c for c, _, state in states if state == COMPLETE]
    left_out = [(c.stem, n, c.R, state) for c, n, state in states if state != COMPLETE]
    extra: dict[str, list] = {}
    before = [c for c in earlier if c.scenario in T.SUMMARIES and any(x.roles for x in c.rows)
              and not unreachable(c, calibration) and n_stored(records(root, c), c.R) == c.R]
    if before:
        extra[T.SWITCH] = [T.switch_inputs(before, store_root(root))]
    for scenario in dict.fromkeys(c.scenario for c in ready if c.scenario in SPECIAL):
        context, calibration = prepared(scenario, calibration, root, j_star)
        got = module(scenario).tables([c for c in ready if c.scenario == scenario], root, context)
        for name, frame in got.items():
            extra.setdefault(T.SWITCH if name == SWITCH_ROWS else name, []).append(frame)
    frames = {name: [f for f in parts if len(f)] for name, parts in extra.items()}
    merged = {name: parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
              for name, parts in frames.items() if parts}
    written = T.write_tables([c for c in ready if c.scenario in T.SUMMARIES], store_root(root), out_dir,
                             calibration, None, merged)
    made = dict(written.tables)
    made[Path(C.TABLE).stem] = C.write(calibration, out_dir / C.TABLE)
    for c in ready:
        records(root, c).write_timing()
    for path in made.values():
        say(f"written: {path}")
    for stem, n, planned, why in left_out:
        say(f"left out: {stem} ({why}; {n} of {planned} replicates stored)")
    if j_star is None and (root / J_STAR).is_file():
        say(f"{T.SWITCH} now holds the count rows of step 1 only: give 'tables --step 3' again for those of step 3")
    return Made(made, left_out)


# ----------------------------------------------------------------------------
# The provisional J*
# ----------------------------------------------------------------------------


def plain(obj):
    """``obj`` in the types of JSON: tables as lists of rows, tuples and records as lists and mappings, numpy
    numbers as numbers, a missing value as null."""
    if isinstance(obj, pd.DataFrame):
        return [plain(row) for row in obj.to_dict("records")]
    if isinstance(obj, pd.Series):
        return plain(obj.to_dict())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return plain({f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)})
    if hasattr(obj, "_asdict"):
        return plain(obj._asdict())
    if isinstance(obj, Mapping):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset, np.ndarray)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if obj is None or obj is pd.NA or (isinstance(obj, float) and not math.isfinite(obj)):
        return None
    if isinstance(obj, (bool, int, float, str)):
        return obj
    if hasattr(obj, "__dict__") and vars(obj):
        return plain(vars(obj))
    return str(obj)


def jstar(root, cells=None, say: Callable[[str], None] = _say) -> dict:
    """Step 2 of ``sim.cond_sequencing``: ``cond.j_min_rule`` on the count rows of the S0 rule and check cells,
    giving the provisional J*, written with the result of the rule and its input rows to ``root/j_star.json``.

    ``cells``: the rule and check cells (default: the 150 of the design).  Every one of them must be complete.
    The count rows are those of the switch input table (``tables.switch_inputs``, entry 1), in the types in which
    the stored table is read; the rule is ``rules.j_min``, whose result holds the value under ``value``.  A result
    that the rule marks as not evaluated (a rung cell without a row) is not written.
    """
    root = Path(root)
    cells = list(D.rule_cells(D.J_MIN)) if cells is None else list(cells)
    short = [(c.stem, n, c.R) for c in cells for n in [n_stored(records(root, c), c.R)] if n < c.R]
    if short:
        stem, n, planned = short[0]
        raise Stop(f"{len(short)} of the {len(cells)} S0 rule and check cells are not complete (first: {stem}, "
                   f"{n} of {planned} replicates): J* is not computed")
    rows = T.switch_inputs(cells, store_root(root))
    rows = rows[rows["rule"] == D.J_MIN]
    rows = pd.read_csv(io.StringIO(rows.to_csv(index=False)))      # as the stored table is read
    result = module("rules").j_min(rows)
    if _field(result, "evaluated", True) is False:
        raise Stop("cond.j_min_rule is unevaluable on these cells (a rung cell has no count row): J* is not written")
    value = int(_field(result, "value"))
    if value not in J_VALUES:
        raise ValueError(f"cond.j_min_rule gives one of {J_VALUES}, not {value}")
    out = {"j_star": value, "key": D.J_MIN, "cells": len(cells), "result": plain(result), "inputs": plain(rows)}
    path = root / J_STAR
    tmp = path.with_name(f"_tmp.{path.name}")
    tmp.write_text(json.dumps(out, indent=1) + "\n")
    os.replace(tmp, path)
    say(f"provisional J* = {value}: written to {path}")       # the one outcome that the next step needs
    return out
