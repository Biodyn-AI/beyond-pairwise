"""The C3 simulation study, command by command: the functions behind ``python -m sagmb.sim.motifs <command>``.

The commands, in the order in which a run gives them:

* :func:`write_inputs`, :func:`check_inputs` (command ``inputs``): the real-design inputs are built from the pinned
  files and written to ``sim_motifs_inputs.csv``, or built again and compared with that table.  Every other
  command reads the table (:func:`read_inputs`) and never a real file.
* :func:`pilot`: the PIT pilot of each selected cell with N4 replicates, on its timing-only dataset ``timing0``
  (``replicate.pilot``), stored as ``pilot/<arm>_<cell>.json``.  A stored outcome is kept.  :func:`ranks_of` reads
  the ranking method of a cell ('pit' or 'exact') from it.
* :func:`run`: for each selected cell the replicates that its record store does not hold yet: generate, analyse
  with the ranking method of the cell's pilot, store (``replicate.analyse`` through ``store.run``).
* :func:`truth`: the truths of the arm-A and arm-M cells as units of work (``truth.units``), planned from the k
  values that the stored replicates realised (:func:`truth_ks`); a unit whose file exists is not run again.
* :func:`tables` and :func:`rules`: the summary tables (``tables.write_tables``), then rules 7 to 9 and the
  coverage flag on the switch tables (``rules.evaluate``), written to ``sim_motifs_switch_outcomes.csv``.  The
  cells short of their R and the truths that are not complete are listed (:func:`missing`), and while there is
  one the outcomes file is not written, unless ``partial``: then every row of the file carries a note.
* :func:`status` and :func:`timing`: replicates stored, pilot outcomes, truth units and replicates without k
  values per cell; wall seconds per cell and method block, and process-hours per arm and tier, next to the budget
  of the plan.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``sim.motifs_tier1``: the PIT pilot of ``motifs.n4`` (6) runs on the timing-only dataset ``timing0`` of every cell
  with N4 replicates before the cell's first replicate (:func:`run` stops when the outcome of a cell with work to
  do is missing); a pilot that fails sets exact midranks for every replicate of its cell.  The timing rule with its
  reductions is not implemented; the cost is measured (:func:`timing`) and reported next to the 95 CPU-h.
* ``sim.motifs_tier2``: Tier 2 is arm O1.  It runs if and only if the recorded Tier 1 cost (the summed wall
  seconds, in process-hours, of every Tier 1 replicate, pilot and truth unit) plus 8.2 is at most the budget:
  :func:`timing` gives the sum and the condition, with the cost rounded half up to 0.1 as ``sim.cut_order``
  compares a cost with a cap; the decision is not taken here, and the commands that compute take Tier 2 only
  when it is named.
* ``sim.motifs_truth``: arm A: truths at every k* realised in the cell, at the realised min(2k*, 50) on the
  replicates with the k member (A1 reps 0-39, A2) and, for S2, at the k* realised on A1 reps 0-39; arm M: per-rep
  truths at the rep's own k* on the replicates ``design.reps(cell, 'truth')``.
* ``sim.motifs_streams`` with ``sim.streams``: every draw of a replicate, a pilot or a truth unit comes from its
  own labels, whatever the process and the order, so an interrupted command resumes with the same draws and two
  processes share the work: process i of n takes the replicates r with r % n == i (``truth.shard`` for the units
  of a truth, which keeps the units of one large dataset in one process).
* ``sim.run_rules`` (ii): records per cell under ``<OUT>/sim/motifs/<arm>/<cell>.parquet``, resumable by replicate
  index; ``<cell>.timing.csv`` (written by :func:`tables` for the complete cells); (v): the pilot is read only to
  set the ranking method of its cell, and its outcome is kept per cell.  While replicates run, a progress line
  holds the cell, the replicate index and the wall seconds, never a decision, a label, an estimate or a rate.
* ``shared.max_heavy_processes``, ``shared.threads_per_process``: at most two processes with two threads each (the
  operator starts the shards; the command line sets the thread caps).

Folders.  ``root`` is ``<OUT>/sim/motifs`` (a scratch folder named ``motifs`` for a trial run): the records of a
cell ``root/<arm>/<cell>.parquet`` (:func:`records`), the pilot outcomes ``root/pilot/<arm>_<cell>.json``, the
truth units ``root/truth/<arm>_<cell>/<unit>.parquet`` with the wall seconds of each unit beside it
(``<unit>.seconds.json``).  The summary tables and the outcomes of the rules go to ``common.TABLES`` for the
default root and to ``root/tables`` for any other root (:func:`tables_dir`).

Before each batch of replicates, each pilot and each truth unit the commands look at ``common.machine_status()``
and wait while the machine is busy (:func:`wait_for_machine`), and they stop, with everything finished written,
when the file ``root/STOP`` exists.

Readings, where the texts are silent: the cells run in the order CLO, PSI, M, O1, A (the cheap arms first), in the
order of the design within an arm; a part file holds one replicate in arm A and ten elsewhere; the truths of an
arm-M cell are planned as soon as its replicates with a truth are stored, those of an arm-A cell when all its
replicates are; a replicate whose k values could not be computed adds no k to the truths; one process-hour is
3,600 wall seconds of one process; the replicates still to run are projected at the mean wall time of the stored
replicates of their cell (of their arm where the cell has none), which is on the high side after a run with
``limit``, because the first replicates of a cell run every method row.
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import math
import os
import time
from pathlib import Path
from typing import Callable, Iterable, NamedTuple

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.sim import store
from sagmb.sim.motifs import design as D
from sagmb.sim.motifs import inputs as INP
from sagmb.sim.motifs import replicate as REP
from sagmb.sim.motifs import truth as TR

RUN_ORDER = ("CLO", "PSI", "M", "O1", "A")     # the arms in the order in which they run: the cheap ones first
BATCH = {"A": 1}                       # replicates per part file: one in arm A (a replicate takes minutes)
BATCH_DEFAULT = 10                     # ... and ten in the other arms
POLL_SECONDS = 60.0                    # between two looks at a busy machine
STOP_FILE = "STOP"                     # a file of this name under the root stops the commands that compute
PILOT_FOLDER = "pilot"
SECONDS_SUFFIX = ".seconds.json"       # the wall seconds of a truth unit, beside its file
RANKS = ("pit", "exact")
NO_PILOT, MISSING = "none", "missing"  # the pilot of a cell in the status table, beside 'pit' and 'exact'
BUDGET_HOURS = 95.0                    # sim.motifs_tier1: the C3 simulation budget, in process-hours
TIER2_HOURS = 8.2                      # sim.motifs_tier2: the upper estimate of Tier 2
K_COLUMNS = ("k_star", "k_member")     # the columns of the 'dataset' rows that the truths are planned from
BLOCKS = ("generate", "observe", "k", "truth", "nulls", "n3b_kappa", "n4", "jackknife", "s2", "fit", "closure",
          "n4r", "n4r_nott", "n5", "n5_oracle", "variants", "total")
TABLES_FOLDER = "tables"               # the tables of a root other than the default one go to <root>/tables
PARTIAL_NOTE = "written from an incomplete run: {cells} cells and {truths} truths missing"
STATUS_COLUMNS = ["tier", "arm", "cell", "R", "stored", "pilot", "truth_done", "truth_planned", "no_k"]
CELL_COLUMNS = ["tier", "arm", "cell", "R", "stored", "replicate_s", "s_per_replicate", "peak_gb", "pilot_s",
                "truth_units", "truth_s", "hours", "to_run", "to_run_h"]
BLOCK_COLUMNS = ["arm", "cell", "block", "replicates", "seconds"]
ARM_COLUMNS = ["group", "cells", "replicates_planned", "replicates_done", "replicate_h", "pilot_h", "truth_h",
               "hours", "to_run_h"]


class Stop(RuntimeError):
    """A command cannot go on because the output of an earlier command is missing.  The command line prints the
    message and exits with 1."""


def _say(message: str) -> None:
    print(message, flush=True)


# ----------------------------------------------------------------------------
# Folders, cells, machine
# ----------------------------------------------------------------------------


def default_root() -> Path:
    """The folder of the C3 simulation outputs, ``<OUT>/sim/motifs``."""
    return common.OUT / "sim" / D.COMPONENT


def store_root(root) -> Path:
    """The folder that ``store.Store`` takes for the records under ``root``: a store adds the component folder
    itself, so ``root`` is a folder named ``motifs`` and the stores start at its parent."""
    root = Path(root)
    if root.name != D.COMPONENT:
        raise ValueError(f"the output root is a folder named {D.COMPONENT!r} (<OUT>/sim/{D.COMPONENT}), not {root}")
    return root.parent


def records(root, cell) -> store.Store:
    """The record store of a cell: ``root/<arm>/<cell name>.parquet`` (``sim.run_rules`` (ii))."""
    return store.Store(store_root(root), cell.label)


def n_stored(st: store.Store, n: int) -> int:
    """The number of replicates r < n that a store holds."""
    return sum(1 for r in st.done() if r < n)


def cell_name(cell) -> str:
    """``<arm>.<name>``: the name of a cell on the command line (``A.A1``, ``M.k03_phi000``)."""
    return f"{cell.arm}.{cell.name}"


def select(tier: int | None = None, arms=None, names=None, default_tier: int | None = None) -> list:
    """The design cells of a tier, narrowed to ``arms`` and to ``names`` (``<arm>.<name>`` or the cell label), in
    the order of the design.  With no argument at all the cells are those of ``default_tier`` (None: both tiers)."""
    if tier is None and not arms and not names:
        tier = default_tier
    if tier not in (None, 1, 2):
        raise ValueError(f"a tier is 1 or 2, not {tier!r}")
    cells = D.cells(tier)
    if arms:
        unknown = [a for a in arms if a not in D.ARMS]
        if unknown:
            raise ValueError(f"not an arm: {' '.join(unknown)} (the arms are {' '.join(D.ARMS)})")
        cells = [c for c in cells if c.arm in arms]
    if names:
        known = {key: c.label for c in cells for key in (cell_name(c), c.label)}
        unknown = [x for x in names if x not in known]
        if unknown:
            raise ValueError(f"not a cell of the selection: {' '.join(unknown)} (a cell is named <arm>.<name>, "
                             "for example A.A1)")
        wanted = {known[x] for x in names}
        cells = [c for c in cells if c.label in wanted]
    return cells


def run_order(cells: Iterable) -> list:
    """The cells in the order in which they run: by arm as ``RUN_ORDER`` (CLO, PSI, M, O1, A), then as given."""
    return sorted(cells, key=lambda c: RUN_ORDER.index(c.arm))


def batch_size(cell) -> int:
    """Replicates per part file of a cell: 1 in arm A, 10 in the other arms."""
    return BATCH.get(cell.arm, BATCH_DEFAULT)


def wait_for_machine(say: Callable[[str], None] = _say, poll: float = POLL_SECONDS) -> None:
    """Return when ``common.machine_status()`` is ok (1-minute load at most 8 and at least 8 GiB of free memory);
    until then look again every ``poll`` seconds."""
    while True:
        st = common.machine_status()
        if st["ok"]:
            return
        say(f"machine busy (load {st['load1']:.1f}, free memory {st['free_gb']:.1f} GiB): waiting {poll:.0f} s")
        time.sleep(poll)


def stop_requested(root) -> bool:
    """True when the file ``root/STOP`` exists: the commands that compute then finish what they are at, write it
    and return."""
    return (Path(root) / STOP_FILE).exists()


def _stop_line(root) -> str:
    return f"stopped: the file {Path(root) / STOP_FILE} exists; remove it and give the command again to go on"


def module(name: str):
    """A module of this package that is imported when a command needs it (``tables``, ``rules``)."""
    return importlib.import_module(f"{__package__}.{name}")


def _json(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not a JSON value: {value!r}")


def write_json(path, obj) -> Path:
    """Write ``obj`` as JSON to ``path`` (a temporary name of this process, then renamed: the file exists whole
    or not at all)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"_tmp.{os.getpid()}.{path.name}")
    tmp.write_text(json.dumps(obj, indent=1, default=_json) + "\n")
    os.replace(tmp, path)
    return path


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------


def read_inputs():
    """The real-design inputs from the committed table ``sim_motifs_inputs.csv`` (``inputs.read``)."""
    try:
        return INP.read()
    except FileNotFoundError:
        raise Stop(f"no inputs table {INP.table_path()}: give the command 'inputs' first") from None


def write_inputs(say: Callable[[str], None] = _say) -> Path:
    """Build the inputs from the pinned files (``inputs.build``) and write their table to ``inputs.table_path()``."""
    path = INP.write(INP.build(), INP.table_path())
    say(f"written: {path}")
    return path


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    return a == b


def check_inputs(say: Callable[[str], None] = _say) -> list[str]:
    """Build the inputs again from the pinned files and compare their table, byte for byte, with the committed
    one.  Returns what differs: an empty list when the two are equal, else the names of the fields of the inputs
    that differ (or why the committed table cannot be read)."""
    path = Path(INP.table_path())
    if not path.is_file():
        raise Stop(f"no inputs table {path}: give the command 'inputs' first")
    built = INP.build()
    if path.read_bytes() == INP.rows(built).to_csv(index=False, lineterminator="\n").encode():
        say(f"{path.name}: equal to the table of the inputs built from the pinned files")
        return []
    try:
        stored = INP.read(path)
    except ValueError as err:
        diff = [f"the table cannot be read: {err}"]
    else:
        diff = [f.name for f in dataclasses.fields(built)
                if not _same(getattr(built, f.name), getattr(stored, f.name))] or ["the bytes of the table"]
    say(f"{path.name}: differs from the table of the inputs built from the pinned files ({'; '.join(diff)})")
    return diff


# ----------------------------------------------------------------------------
# The PIT pilot of a cell
# ----------------------------------------------------------------------------


def pilot_file(root, cell) -> Path:
    """The outcome file of the pilot of a cell, ``root/pilot/<arm>_<cell name>.json``."""
    return Path(root) / PILOT_FOLDER / f"{cell.arm}_{cell.name}.json"


def pilot_outcome(root, cell) -> dict | None:
    """The stored outcome of the pilot of a cell (the dict of ``replicate.pilot``); None when there is none."""
    path = pilot_file(root, cell)
    return json.loads(path.read_text()) if path.is_file() else None


def ranks_of(root, cell) -> str:
    """The ranking method of the N4 replicates of a cell, 'pit' or 'exact': the field ``ranks`` of its pilot
    outcome.  A cell without N4 replicates has no pilot and gets 'pit', which is recorded and not used.  A cell
    with a pilot whose outcome is not stored stops the command."""
    if not REP.has_pilot(cell):
        return RANKS[0]
    found = pilot_outcome(root, cell)
    if found is None:
        raise Stop(f"no pilot outcome {pilot_file(root, cell)}: give the command 'pilot' first")
    if found.get("ranks") not in RANKS:
        raise ValueError(f"{pilot_file(root, cell)}: ranks is one of {RANKS}, not {found.get('ranks')!r}")
    return found["ranks"]


class Piloted(NamedTuple):
    """What :func:`pilot` did: ``cells`` (the labels of the cells whose pilot this call ran) and ``stopped`` (the
    STOP file ended the call)."""
    cells: list
    stopped: bool


def pilot(root, cells, wait: bool = True, say: Callable[[str], None] = _say) -> Piloted:
    """Run the PIT pilot of every cell of ``cells`` that has one and no stored outcome, and store each outcome as
    soon as it exists.  The line of a cell holds its label and the wall seconds; what the pilot chose is in its
    file and in the table of :func:`status`."""
    root = Path(root)
    store_root(root)
    inp, ran, stopped = None, [], False
    for cell in run_order(cells):
        if not REP.has_pilot(cell):
            say(f"{cell.label}: no N4 replicates, no pilot")
            continue
        if pilot_file(root, cell).is_file():
            say(f"{cell.label}: pilot outcome stored")
            continue
        if stop_requested(root):
            stopped = True
            break
        if wait:
            wait_for_machine(say)
        inp = read_inputs() if inp is None else inp
        start = time.monotonic()
        found = dict(REP.pilot(cell, inp))
        found.setdefault("seconds", time.monotonic() - start)
        write_json(pilot_file(root, cell), found)
        ran.append(cell.label)
        say(f"{cell.label}: pilot stored, {float(found['seconds']):.1f} s")
    if stopped:
        say(_stop_line(root))
    return Piloted(ran, stopped)


# ----------------------------------------------------------------------------
# Replicates
# ----------------------------------------------------------------------------


class Ran(NamedTuple):
    """What :func:`run` did: ``replicates`` (cell label -> replicates run by this call, in the order in which the
    cells ran) and ``stopped`` (the STOP file ended the call)."""
    replicates: dict
    stopped: bool


def replicate_function(cell, inp, ranks: str, say: Callable[[str], None] = _say) -> Callable[[int], list]:
    """The function r -> record rows of replicate r of a cell (``replicate.analyse`` with the inputs and the
    ranking method of the cell), which says the cell, r and the wall seconds when the replicate is done."""
    def fn(r: int) -> list:
        start = time.monotonic()
        rows = REP.analyse(cell, r, inp, ranks)
        say(f"{cell.label} rep {r}: {time.monotonic() - start:.1f} s")
        return rows
    return fn


def run(root, cells, shard: tuple[int, int] = (0, 1), limit: int | None = None, batch: int | None = None,
        wait: bool = True, say: Callable[[str], None] = _say) -> Ran:
    """Run the replicates of ``cells`` that are not stored yet, cell by cell in the order of :func:`run_order`.

    ``shard = (i, n)``: this process takes the replicates r with r % n == i, so n processes with i = 0..n-1 run
    side by side and never write the same replicate.  ``limit``: only the replicate indices below ``limit`` (a
    trial run; they are replicates like the others and are kept).  ``batch``: replicates per part file (default
    :func:`batch_size`); a killed process loses at most the replicates of one batch.  A cell with a pilot and with
    work to do needs its pilot outcome: when one is missing nothing runs.  Before each batch the machine is looked
    at (``wait``) and so is the STOP file, which is also looked at before each replicate.  Lines: one per
    replicate (cell, index, wall seconds) and one per cell (replicates run by this call, replicates stored).
    """
    root = Path(root)
    i, n = shard
    plan = []
    for cell in run_order(cells):
        last = cell.R if limit is None else min(int(limit), cell.R)
        st = records(root, cell)
        done = st.done()
        plan.append((cell, st, [r for r in range(i, last, n) if r not in done]))
    lacking = [c.label for c, _, todo in plan if todo and REP.has_pilot(c) and not pilot_file(root, c).is_file()]
    if lacking:
        raise Stop(f"{len(lacking)} cells with replicates to run have no pilot outcome (first: {lacking[0]}): "
                   "give the command 'pilot' first")
    inp = read_inputs() if any(todo for _, _, todo in plan) else None
    ran: dict = {}
    stopped = False
    for cell, st, todo in plan:
        count = 0
        if todo and not stopped:
            size = batch_size(cell) if batch is None else int(batch)
            fn = replicate_function(cell, inp, ranks_of(root, cell), say)
            for start in range(0, len(todo), size):
                chunk = todo[start:start + size]
                if stop_requested(root):
                    stopped = True
                    break
                if wait:
                    wait_for_machine(say)
                got = store.run(st, chunk[-1] + 1, fn, shard=(i, n), batch=size, stop=lambda: stop_requested(root))
                count += got
                if got < len(chunk) and stop_requested(root):
                    stopped = True
                    break
        ran[cell.label] = count
        say(f"{cell.label}: {count} replicates run, {n_stored(st, cell.R)} of {cell.R} stored")
    if stopped:
        say(_stop_line(root))
    return Ran(ran, stopped)


# ----------------------------------------------------------------------------
# Truths
# ----------------------------------------------------------------------------


def k_values(root, cell) -> pd.DataFrame:
    """k* and min(2k*, 50) of the stored replicates of a cell, by replicate (the index): the columns ``k_star``
    and ``k_member`` of its ``dataset`` rows, NaN where the k values of a replicate could not be computed.  Only
    these columns of the records are read."""
    frames = []
    for part in records(root, cell).iter_parts(columns=("replicate", "method") + K_COLUMNS):
        part = part[part["method"] == "dataset"]
        frames.append(part.reindex(columns=["replicate", *K_COLUMNS]))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["replicate", *K_COLUMNS])
    out = out.astype({"replicate": np.int64}).set_index("replicate").sort_index()
    return out.apply(pd.to_numeric, errors="coerce").astype(float)


def has_truth(cell) -> bool:
    """Whether the design gives the cell truths: the arm-A cells and the arm-M cells with per-rep truths."""
    return cell.arm in ("A", "M") and len(D.reps(cell, "truth")) > 0


def truth_reps(cell) -> range:
    """The replicates whose k values the truths of a cell are planned from: every replicate of an arm-A cell, the
    replicates with a per-rep truth of an arm-M cell."""
    return range(cell.R) if cell.arm == "A" else D.reps(cell, "truth")


class TruthKs(NamedTuple):
    """The k values of the truths of a cell.  Arm A: ``ks`` the sorted k of the S1 truths (every k* realised in
    the cell and the min(2k*, 50) realised on the replicates with the k member) and ``ks_s2`` those of the S2
    truths (the k* realised on the replicates with S2).  Arm M: ``ks`` maps each replicate with a truth to its
    k*, and ``ks_s2`` is empty.  ``without``: the replicates of :func:`truth_reps` without k values."""
    ks: object
    ks_s2: list
    without: list


def truth_ks(root, cell) -> TruthKs | None:
    """The k values that the truths of a cell need, read from its stored replicates (``sim.motifs_truth``); None
    while a replicate of :func:`truth_reps` is not stored."""
    need = truth_reps(cell)
    if not set(need) <= records(root, cell).done():
        return None
    k = k_values(root, cell)

    def realised(column: str, reps) -> dict:
        values = k[column].reindex(list(reps)).to_numpy(dtype=float)
        return {int(r): int(v) for r, v in zip(reps, values) if math.isfinite(v)}

    star = realised("k_star", need)
    without = [r for r in need if r not in star]
    if cell.arm == "M":
        return TruthKs(star, [], without)
    member = realised("k_member", D.reps(cell, "k_member"))
    s2 = realised("k_star", D.reps(cell, "s2"))
    return TruthKs(sorted(set(star.values()) | set(member.values())), sorted(set(s2.values())), without)


def truth_units(root, cell) -> list | None:
    """The units of work of the truths of a cell (``truth.units`` at the k values of :func:`truth_ks`); None
    while they cannot be planned."""
    found = truth_ks(root, cell)
    return None if found is None else TR.units(cell, found.ks, found.ks_s2)


def unit_seconds_file(root, unit) -> Path:
    """The file with the wall seconds of a truth unit, beside the file of the unit."""
    return TR.unit_path(root, unit).with_suffix(SECONDS_SUFFIX)


class Truths(NamedTuple):
    """What :func:`truth` did: ``units`` (cell label -> units run by this call), ``not_ready`` (the labels of the
    cells whose truths cannot be planned yet) and ``stopped`` (the STOP file ended the call)."""
    units: dict
    not_ready: list
    stopped: bool


def truth(root, cells, shard: tuple[int, int] = (0, 1), wait: bool = True,
          say: Callable[[str], None] = _say) -> Truths:
    """Run the truth units of the cells of ``cells`` that have truths and whose units can be planned, cell by cell
    in the order of :func:`run_order`.

    The units of a cell are split by ``truth.shard(units, i, n)`` (whole large datasets to one process); a unit
    whose file exists is not run.  Each unit is computed by ``truth.run_unit`` with the ranking method of the
    cell's pilot, and its wall seconds are written beside its file.  Before each unit the machine and the STOP
    file are looked at.  Lines: one per unit (its name and wall seconds) and one per cell (units run by this
    call, units done of those planned; or that its replicates are not all stored).  Nothing that the replicates
    found is printed: the replicates without k values, which add no k to the truths, are in :func:`status`.
    """
    root = Path(root)
    store_root(root)
    i, n = shard
    inp, stopped = None, False
    ran: dict = {}
    not_ready: list = []
    for cell in run_order(c for c in cells if has_truth(c)):
        found = truth_ks(root, cell)
        if found is None:
            not_ready.append(cell.label)
            say(f"{cell.label}: the replicates that its truths are planned from are not all stored; no unit run")
            continue
        work = TR.units(cell, found.ks, found.ks_s2)
        finished = TR.done(root)
        todo = [u for u in TR.shard(work, i, n) if u.name not in finished]
        count = 0
        if todo and not stopped:
            ranks = ranks_of(root, cell)
            inp = read_inputs() if inp is None else inp
            for unit in todo:
                if stop_requested(root):
                    stopped = True
                    break
                if wait:
                    wait_for_machine(say)
                start = time.monotonic()
                TR.run_unit(unit, inp, root, ranks)
                wall = time.monotonic() - start
                write_json(unit_seconds_file(root, unit), {"unit": unit.name, "seconds": wall})
                count += 1
                say(f"{unit.name}: {wall:.1f} s")
            finished = TR.done(root)
        ran[cell.label] = count
        say(f"{cell.label}: {count} truth units run, {sum(u.name in finished for u in work)} of {len(work)} done")
    if stopped:
        say(_stop_line(root))
    return Truths(ran, not_ready, stopped)


# ----------------------------------------------------------------------------
# Tables and rules
# ----------------------------------------------------------------------------


def tables_dir(root, out_dir=None) -> Path:
    """The folder of the summary tables and of the outcomes of the rules: ``out_dir`` where one is given; else
    ``common.TABLES`` (``data/sagmb/tables``) for the default output root and ``<root>/tables`` for any other
    root, so that a trial in a scratch root never writes into the committed tables folder."""
    if out_dir is not None:
        return Path(out_dir)
    root = Path(root)
    return Path(common.TABLES) if root.resolve() == default_root().resolve() else root / TABLES_FOLDER


class Missing(NamedTuple):
    """What a set of cells lacks for final tables: ``cells``, one ``(cell label, replicates stored, R)`` per cell
    short of its R, and ``truths``, one ``(cell label, replicate, score, k, statistic, what is missing)`` per
    truth that is not complete (the replicate of a per-rep truth, else None; k None and the statistic '' where
    the tables module gives none)."""
    cells: list
    truths: list

    @property
    def any(self) -> bool:
        """Whether a cell or a truth is missing."""
        return bool(self.cells or self.truths)

    @property
    def note(self) -> str:
        """The note of an outcomes file written all the same."""
        return PARTIAL_NOTE.format(cells=len(self.cells), truths=len(self.truths))

    def lines(self) -> list[str]:
        """One line per incomplete cell and per incomplete truth."""
        out = [f"incomplete: {label} ({stored} of {planned} replicates stored)"
               for label, stored, planned in self.cells]
        for label, rep, score, k, statistic, what in self.truths:
            names = [label] + ([] if rep is None else [f"rep {rep}"]) + [score, f"k = {'-' if k is None else k}"]
            out.append(f"incomplete truth: {', '.join(names + ([statistic] if statistic else []))}: {what}")
        return out


def missing(root, cells=None, tables_module=None) -> Missing:
    """The cells short of their R and the truths that are not complete, as the tables module lists them: its
    ``incomplete(root, cells)`` (columns ``cell``, ``stored``, ``R``) and ``incomplete_truths(root, cells)`` (one
    row per truth; columns ``cell``, ``score``, ``k``, ``missing`` and, where it has them, ``rep`` and
    ``statistic``); ``cells`` None: the default of that module."""
    T = module("tables") if tables_module is None else tables_module
    short = T.incomplete(root, cells)
    truths = T.incomplete_truths(root, cells)

    def text(value) -> str:
        return "" if pd.isna(value) else str(value)

    def number(value):
        return None if pd.isna(value) else int(value)

    def column(name: str) -> list:
        return truths[name].tolist() if name in truths.columns else [None] * len(truths)

    return Missing([(str(c), int(s), int(r)) for c, s, r in zip(short["cell"], short["stored"], short["R"])],
                   [(str(c), number(rep), text(s), number(k), text(stat), text(m))
                    for c, rep, s, k, stat, m in zip(truths["cell"], column("rep"), truths["score"], truths["k"],
                                                     column("statistic"), truths["missing"])])


class Ruled(NamedTuple):
    """What :func:`rules` did: ``outcomes`` (the results of the rules as ``rules.evaluate`` returns them; None
    when the outcomes file was not written) and ``missing`` (:class:`Missing`)."""
    outcomes: dict | None
    missing: Missing


def rules(root, cells=None, out_dir=None, partial: bool = False, say: Callable[[str], None] = _say,
          lacking: Missing | None = None) -> Ruled:
    """Rules 7 to 9 and the coverage flag on the switch tables of the tables folder (:func:`tables_dir`):
    ``rules.evaluate(rules.read_tables(folder))``, written to ``sim_motifs_switch_outcomes.csv`` in that folder,
    with one line per rule and its value.

    The outcomes are written only from a complete run: when a cell of ``cells`` is short of its R or a truth is
    not complete (:func:`missing`; listed, unless ``lacking`` passes a list already made and printed), the rules
    are not evaluated and no file is written (an existing file stays as it is), unless ``partial``: then the
    file is written with the note 'written from an incomplete run: <n> cells and <m> truths missing' in every
    row (``rules.write(results, path, note)``)."""
    root = Path(root)
    store_root(root)
    folder = tables_dir(root, out_dir)
    RU = module("rules")
    path = folder / f"{RU.OUTCOMES}.csv"
    if lacking is None:
        lacking = missing(root, cells)
        for line in lacking.lines():
            say(line)
    if lacking.any and not partial:
        say(f"not written: {path} ({len(lacking.cells)} cells and {len(lacking.truths)} truths are missing; "
            "--partial writes it with a note in every row)")
        return Ruled(None, lacking)
    results = RU.evaluate(RU.read_tables(folder))
    if lacking.any:
        RU.write(results, path, note=lacking.note)
    else:
        RU.write(results, path)
    for key, res in results.items():
        name = f"entry {key}" if isinstance(key, int) else str(key)
        setting = f"{res.app_key} = " if res.app_key else ""
        say(f"{name} ({res.rule}): {setting}{res.value} ({res.outcome})")
    say(f"written: {path}" + (f" ({lacking.note})" if lacking.any else ""))
    return Ruled(results, lacking)


class Made(NamedTuple):
    """What :func:`tables` did: ``tables`` (table name -> path of the CSV file), ``missing`` (:class:`Missing`:
    the cells short of their R and the truths that are not complete) and ``outcomes`` (the results of the rules;
    None when the outcomes file was not written)."""
    tables: dict
    missing: Missing
    outcomes: dict | None


def tables(root, cells=None, out_dir=None, partial: bool = False, say: Callable[[str], None] = _say) -> Made:
    """Write the summary tables (``tables.write_tables(root, folder, cells)``; ``cells`` None: the default of
    that module) into the tables folder (:func:`tables_dir`), then evaluate the rules on them (:func:`rules`).

    The tables written, the cells short of their R and the truths that are not complete are listed.  The tables
    module leaves an incomplete cell out and writes the tables that have a row; the outcomes of the rules are
    written only when nothing is missing, or with ``partial`` (then with a note in every row).
    ``<cell>.timing.csv`` is written beside the records of every complete cell (``sim.run_rules`` (ii))."""
    root = Path(root)
    store_root(root)
    folder = tables_dir(root, out_dir)
    T = module("tables")
    written = dict(T.write_tables(root, folder, cells))
    lacking = missing(root, cells, T)
    for c in (D.cells() if cells is None else cells):
        st = records(root, c)
        if n_stored(st, c.R) == c.R:
            st.write_timing()
    for name, path in written.items():
        say(f"written: {name} ({path})")
    for line in lacking.lines():
        say(line)
    return Made(written, lacking, rules(root, cells, folder, partial, say, lacking).outcomes)


# ----------------------------------------------------------------------------
# Status and timing
# ----------------------------------------------------------------------------


def _integers(values) -> pd.arrays.IntegerArray:
    return pd.array([None if v is None else int(v) for v in values], dtype="Int64")


def _status(root, cells) -> tuple[pd.DataFrame, list[str]]:
    """The table of :func:`status` and one line per cell with replicates without k values."""
    root = Path(root)
    finished = TR.done(root)
    rows, units_done, units_planned, no_k, notes = [], [], [], [], []
    for c in cells:
        done = planned = without = None
        if has_truth(c):
            found = truth_ks(root, c)
            if found is None:
                done = sum(name.startswith(f"{c.arm}_{c.name}/") for name in finished)
            else:
                work = TR.units(c, found.ks, found.ks_s2)
                planned, done, without = len(work), sum(u.name in finished for u in work), len(found.without)
                if without:
                    notes.append(f"{c.label}: no k values on {without} replicates (first: {found.without[0]}); "
                                 "they add no k to the truths")
        chose = NO_PILOT if not REP.has_pilot(c) else (pilot_outcome(root, c) or {}).get("ranks", MISSING)
        rows.append({"tier": c.tier, "arm": c.arm, "cell": c.name, "R": c.R,
                     "stored": n_stored(records(root, c), c.R), "pilot": chose})
        units_done.append(done)
        units_planned.append(planned)
        no_k.append(without)
    out = pd.DataFrame(rows, columns=STATUS_COLUMNS[:-3])
    out["truth_done"], out["truth_planned"], out["no_k"] = (_integers(v) for v in (units_done, units_planned, no_k))
    return out, notes


def status(root, cells) -> pd.DataFrame:
    """One row per cell: ``tier``, ``arm``, ``cell``, ``R``, ``stored`` (replicates r < R in its store), ``pilot``
    ('none' for a cell without a pilot, 'missing' while its outcome is not stored, else what it chose: 'pit' or
    'exact'), ``truth_done`` and ``truth_planned`` (the truth units with a file and the units planned) and
    ``no_k`` (the replicates among those that the truths are planned from whose k values could not be computed;
    they add no k to the truths).  The three are missing for a cell without truths; ``truth_planned`` and
    ``no_k`` are missing, and ``truth_done`` counts the files of the cell, while the replicates that the units are
    planned from are not all stored."""
    return _status(root, cells)[0]


def status_lines(root, cells) -> list[str]:
    """The report of the command ``status``: the table of :func:`status`, then one line per cell with replicates
    without k values (their number and the first index)."""
    table, notes = _status(root, cells)
    return [show(table), *notes]


def _complete(root, cells) -> bool:
    """Whether every cell of ``cells`` (at least one) has its R replicates, its pilot outcome where it has a
    pilot, and every truth unit of its plan where it has truths."""
    for c, row in zip(cells, status(root, cells).to_dict("records")):
        if row["stored"] < c.R or row["pilot"] == MISSING:
            return False
        if has_truth(c) and (row["truth_planned"] is pd.NA or row["truth_done"] != row["truth_planned"]):
            return False
    return bool(cells)


def block_seconds(root, cell) -> pd.DataFrame:
    """The seconds of the method blocks of a cell, from the ``timing`` rows of its stored replicates r < R: one
    row per block (the blocks ``n4.k<kk>`` together as ``n4``) with the replicates that have it and the summed
    seconds, in the order of ``BLOCKS``."""
    frames = []
    for part in records(root, cell).iter_parts(columns=("replicate", "method", "unit", "seconds")):
        part = part[(part["method"] == "timing") & (part["replicate"] < cell.R)]
        frames.append(part.reindex(columns=["replicate", "unit", "seconds"]))
    rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["replicate", "unit", "seconds"])
    rows = rows.assign(block=[str(u).split(".k")[0] if str(u).startswith("n4.k") else str(u) for u in rows["unit"]],
                       seconds=pd.to_numeric(rows["seconds"], errors="coerce").astype(float))
    found = rows.groupby("block", sort=False).agg(replicates=("replicate", "nunique"), seconds=("seconds", "sum"))
    order = [b for b in BLOCKS if b in found.index] + sorted(b for b in found.index if b not in BLOCKS)
    found = found.loc[order].reset_index()
    found.insert(0, "cell", cell.name)
    found.insert(0, "arm", cell.arm)
    return found[BLOCK_COLUMNS]


def unit_seconds(root, cell) -> tuple[int, float]:
    """``(units, seconds)``: the truth units of a cell with recorded wall seconds, and their sum."""
    files = sorted((TR.truth_dir(root) / f"{cell.arm}_{cell.name}").glob(f"*{SECONDS_SUFFIX}"))
    return len(files), math.fsum(float(json.loads(f.read_text())["seconds"]) for f in files)


class Timing(NamedTuple):
    """The recorded cost of a set of cells (:func:`timing`).

    ``cells``: one row per cell (``CELL_COLUMNS``): the replicates stored, their summed wall seconds
    (``replicate_s``) and mean, the largest peak memory of the process after a replicate (``peak_gb``, GiB), the
    seconds of the pilot (``pilot_s``; missing without a stored outcome), the truth units with recorded seconds
    and their sum, ``hours`` (the three sums in process-hours), the replicates still to run and their projected
    process-hours.  ``blocks``: one row per cell and method block
    (:func:`block_seconds`).  ``arms``: the sums per arm, then the rows 'Tier 1' and 'Tier 2' (``ARM_COLUMNS``).
    ``tier1_seconds``: the recorded cost of the Tier 1 cells, in seconds; ``tier1_hours``: the same in
    process-hours, rounded half up to one decimal (:func:`rounded_hours`).  ``tier1_complete``: every Tier 1 cell
    given has its R replicates, its pilot outcome and all its truth units.  ``tier2_condition``: ``tier1_hours``
    plus ``TIER2_HOURS`` is at most ``BUDGET_HOURS`` (:func:`tier2_condition`)."""
    cells: pd.DataFrame
    blocks: pd.DataFrame
    arms: pd.DataFrame
    tier1_seconds: float
    tier1_hours: float
    tier1_complete: bool
    tier2_condition: bool


def _tenths(seconds: float) -> int:
    """Seconds as tenths of an hour, rounded half up."""
    return math.floor(float(seconds) / 360.0 + 0.5)


def rounded_hours(seconds: float) -> float:
    """Wall seconds of one process as process-hours, rounded half up to one decimal: the precision at which a
    cost is compared with the budget (``sim.cut_order``)."""
    return _tenths(seconds) / 10.0


def tier2_condition(tier1_seconds: float) -> bool:
    """The condition of ``sim.motifs_tier2`` on a recorded Tier 1 cost: the cost in process-hours, rounded half
    up to one decimal, plus 8.2 is at most the budget of 95 (so it holds below 86.85 process-hours)."""
    return _tenths(tier1_seconds) + round(10 * TIER2_HOURS) <= round(10 * BUDGET_HOURS)


def _sum_row(group: str, g: pd.DataFrame) -> dict:
    to_run = g["to_run_h"].sum(skipna=False) if len(g) else 0.0
    return {"group": group, "cells": len(g), "replicates_planned": int(g["R"].sum()),
            "replicates_done": int(g["stored"].sum()), "replicate_h": g["replicate_s"].sum() / 3600.0,
            "pilot_h": g["pilot_s"].sum() / 3600.0, "truth_h": g["truth_s"].sum() / 3600.0,
            "hours": g["hours"].sum(), "to_run_h": to_run}


def timing(root, cells) -> Timing:
    """The recorded wall time of ``cells``: per cell, per method block, per arm and per tier (:class:`Timing`).

    Sources: the wall seconds that the record store keeps for each replicate, the ``timing`` rows of the
    replicates (seconds per block), the field ``seconds`` of each pilot outcome and the seconds file of each
    truth unit.  One process-hour is 3,600 wall seconds of one process.  The replicates still to run of a cell are
    projected at the mean wall time of its stored replicates, those of a cell without a stored replicate at the
    mean of the stored replicates of its arm (missing where the arm has none).
    """
    root, cells = Path(root), list(cells)
    rows, blocks = [], []
    for c in cells:
        t = records(root, c).timing()
        t = t[t["replicate"].to_numpy(dtype=float) < c.R]
        wall, peak = t["wall_seconds"].to_numpy(dtype=float), t["peak_rss"].to_numpy(dtype=float)
        timed = int(np.isfinite(wall).sum())
        replicate_s = float(np.nansum(wall))
        found = pilot_outcome(root, c) if REP.has_pilot(c) else None
        pilot_s = float(found.get("seconds", math.nan)) if found else math.nan
        units, truth_s = unit_seconds(root, c) if has_truth(c) else (0, 0.0)
        seconds = replicate_s + (0.0 if math.isnan(pilot_s) else pilot_s) + truth_s
        rows.append({"tier": c.tier, "arm": c.arm, "cell": c.name, "R": c.R, "stored": int(wall.size),
                     "replicate_s": replicate_s, "s_per_replicate": replicate_s / timed if timed else math.nan,
                     "peak_gb": float(np.nanmax(peak)) / 2 ** 30 if np.isfinite(peak).any() else math.nan,
                     "pilot_s": pilot_s, "truth_units": units, "truth_s": truth_s, "hours": seconds / 3600.0,
                     "to_run": c.R - int(wall.size), "seconds": seconds, "timed": timed})
        blocks.append(block_seconds(root, c))
    table = pd.DataFrame(rows, columns=CELL_COLUMNS[:-1] + ["seconds", "timed"])
    arm_mean = {arm: (g["replicate_s"].sum() / g["timed"].sum() if g["timed"].sum() else math.nan)
                for arm, g in table.groupby("arm", sort=False)}
    own = table["s_per_replicate"].fillna(table["arm"].map(arm_mean))
    table["to_run_h"] = np.array([0.0 if n == 0 else n * s / 3600.0 for n, s in zip(table["to_run"], own)],
                                 dtype=float)
    tier1_seconds = math.fsum(table.loc[table["tier"] == 1, "seconds"])
    table = table[CELL_COLUMNS]
    arms = [_sum_row(arm, table[table["arm"] == arm]) for arm in D.ARMS if (table["arm"] == arm).any()]
    arms += [_sum_row(f"Tier {tier}", table[table["tier"] == tier]) for tier in (1, 2)]
    return Timing(table, pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame(columns=BLOCK_COLUMNS),
                  pd.DataFrame(arms, columns=ARM_COLUMNS), tier1_seconds, rounded_hours(tier1_seconds),
                  _complete(root, [c for c in cells if c.tier == 1]), tier2_condition(tier1_seconds))


def show(frame: pd.DataFrame) -> str:
    """A table of :func:`status` or :func:`timing` as text; a missing value is '-'."""
    text = frame.copy()
    for col in text.columns:
        if isinstance(text[col].dtype, pd.Int64Dtype):
            text[col] = ["-" if v is pd.NA else str(int(v)) for v in text[col]]
    return text.to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-")


def timing_lines(t: Timing, by: str = "arm") -> list[str]:
    """The report of :func:`timing` as lines: the table of the cells, the seconds per method block (summed per
    arm, or per cell with ``by='cell'``), the sums per arm and tier, then the Tier 1 cost next to the budget of
    the plan and the Tier 2 condition of ``sim.motifs_tier2``."""
    blocks = t.blocks
    if by == "arm" and len(blocks):
        order = {b: i for i, b in enumerate(dict.fromkeys(blocks["block"]))}
        blocks = blocks.groupby(["arm", "block"], sort=False, as_index=False)[["replicates", "seconds"]].sum()
        blocks = blocks.sort_values("block", key=lambda s: s.map(lambda b: BLOCKS.index(b) if b in BLOCKS
                                                                 else len(BLOCKS) + order[b]), kind="stable")
        blocks = blocks.sort_values("arm", key=lambda s: s.map(D.ARMS.index), kind="stable")
    blocks = blocks.assign(s_per_replicate=blocks["seconds"].astype(float) / blocks["replicates"].astype(float))
    tiers = t.arms.set_index("group")
    one = tiers.loc["Tier 1"]
    hours = t.tier1_seconds / 3600.0
    ahead = "-" if pd.isna(one["to_run_h"]) else f"{one['to_run_h']:.2f}"
    lines = [show(t.cells), "", show(blocks), "", show(t.arms), "",
             f"Tier 1 recorded cost: {hours:.2f} process-hours (replicates {one['replicate_h']:.2f}, pilots "
             f"{one['pilot_h']:.2f}, truths {one['truth_h']:.2f}) in {int(one['cells'])} of the "
             f"{len(D.cells(1))} Tier 1 cells; replicates still to run, projected: {ahead}; budget of the plan: "
             f"{BUDGET_HOURS:g} process-hours",
             "Tier 1 is complete" if t.tier1_complete else
             "Tier 1 is not complete (replicates, pilots or truth units are missing): the recorded cost is a "
             "lower bound",
             f"Tier 2 condition (recorded Tier 1 cost, rounded half up to 0.1, + {TIER2_HOURS:g} <= "
             f"{BUDGET_HOURS:g} process-hours): {t.tier1_hours:.1f} + {TIER2_HOURS:g} = "
             f"{t.tier1_hours + TIER2_HOURS:.1f} {'<=' if t.tier2_condition else '>'} {BUDGET_HOURS:g}, "
             f"{'holds' if t.tier2_condition else 'does not hold'} on the recorded cost"]
    return lines
