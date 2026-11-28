"""Commands of the C4 (association) simulation study: inputs, calibration, replicates, status, timing, tables,
rules.  The command line is ``python -m sagmb.sim.assoc`` (``__main__.py``); the functions are here.

Keys followed (``PRESPECIFIED``):

* ``sim.run_rules`` (ii): the records of a cell lie in one store, resumable by replicate index, with the wall time
  and the peak memory of each replicate (``sagmb.sim.store``); ``<cell>.timing.csv`` is written beside the records
  of a complete cell by the command ``tables``.
* ``sim.streams``: a replicate draws from the streams of its own label, so the replicates of a cell can be run in
  any order, in several processes (shards) and after an interruption, with the same rows.
* ``sim.assoc_grid``: the cells and their R (``sagmb.sim.assoc.design``); ``sim.assoc_structure`` and
  ``sim.design_inputs``: the committed table of the structure (``sagmb.sim.assoc.inputs``).
* ``sim.assoc_dgp``: the calibration of the cells, once, before any replicate (``replicate.calibrate``).
* ``sim.assoc_metrics``: the summary tables are written once every cell has reached its R; the rules (register
  entries 10 to 13) read the companion table.

Folders.  The output root is a folder named ``assoc`` (default ``<OUT>/sim/assoc``): the store of a cell is
``<root>/<cell id>.parquet``, the calibration lies in ``<root>/params/``.  The summary tables and the outcomes of
the rules go to ``data/sagmb/tables`` for the default root and to ``<root>/tables`` for any other root, so a trial
run in a scratch root never writes into the committed tables folder.

Where the design comes from.  ``calibrate`` and ``run`` load the structure from the stored design files
(:func:`load_inputs`) and take the cells of the grid on it.  ``status``, ``timing``, ``tables`` and ``rules`` read
no design file: they take the sizes of the structures, and with them the cells of arm G, from the committed table
``sim_assoc_structure.csv`` (:func:`read_structure`), which the command ``inputs`` writes.

Readings, where the texts are silent: the cells run in the order of the grid, the cells without the bootstrap
first (a replicate of them takes a twentieth of a second, so a problem of the code shows within the first minute);
a part file holds 100 replicates of a point-only cell, 20 of a cell with the bootstrap and 10 in arms B and H
(about 5 to 20 seconds each); ``limit`` bounds the replicate index (the first N replicates of each cell, whatever
the shard); the machine is looked at before every part file and the STOP file before every replicate; one
process-hour is 3,600 wall seconds of one process; the replicates still to run are projected at the mean wall time
of the stored replicates of their cell and, where it has none, of the cells of the same arm with or without the
bootstrap.  No process restarts itself: a replicate keeps no memory.
"""
from __future__ import annotations

import importlib
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Mapping, NamedTuple, Sequence

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.sim import store
from sagmb.sim.assoc import design as D
from sagmb.sim.assoc import inputs as INP
from sagmb.sim.assoc import methods as MT
from sagmb.sim.assoc import replicate as RP

BATCH_POINT, BATCH_BOOT, BATCH_HEAVY = 100, 20, 10     # replicates per part file
HEAVY_ARMS = ("B", "H")                # arms whose replicate with the bootstrap takes about 2 s
POLL_SECONDS = 60.0                    # between two looks at a busy machine
STOP_FILE = "STOP"                     # a file of this name under the root stops the commands that compute
TABLES_FOLDER = "tables"               # the tables of a root other than the default one go to <root>/tables
CALIBRATION_TIMING = "calibration.timing.json"         # wall seconds and peak memory of the calibration
REPLICATES = "sim_assoc_replicates"    # the companion table, the input of the rules
SWITCH_INPUTS = "sim_assoc_switch_inputs"
OUTCOMES = "sim_assoc_switch_outcomes"
SELECTION_FOLDER = ("with a selection of cells the tables need a folder of their own (--out-dir): the tables folder "
                    "of the root and data/sagmb/tables hold the tables of every cell, which the rules read")
STATUS_COLUMNS = ["arm", "cell_id", "boot", "R", "stored", "missing", "rows", "rows_ok", "rows_not_ok"]
CELL_COLUMNS = ["arm", "cell_id", "boot", "R", "stored", "replicate_s", "s_per_replicate", "peak_gb", "to_run",
                "to_run_h"]
ARM_COLUMNS = ["arm", "cells", "R", "stored", "replicate_s", "s_per_replicate", "peak_gb", "hours", "to_run",
               "to_run_h"]
SHORT_COLUMNS = ["cell_id", "stored", "R"]


class Stop(RuntimeError):
    """A command cannot go on because the output of an earlier command is missing.  The command line prints the
    message and exits with 1."""


def _say(message: str) -> None:
    print(message, flush=True)


# ----------------------------------------------------------------------------
# Folders, design, machine
# ----------------------------------------------------------------------------


def default_root() -> Path:
    """The folder of the C4 simulation outputs, ``<OUT>/sim/assoc``."""
    return common.OUT / "sim" / D.COMPONENT


def store_root(root) -> Path:
    """The folder that ``store.Store`` takes for the records under ``root``: a store adds the component folder
    itself, so ``root`` is a folder named ``assoc`` and the stores start at its parent."""
    root = Path(root)
    if root.name != D.COMPONENT:
        raise ValueError(f"the output root is a folder named {D.COMPONENT!r} (<OUT>/sim/{D.COMPONENT}), not {root}")
    return root.parent


def records(root, cell: D.Cell) -> store.Store:
    """The record store of a cell: ``<root>/<cell id>.parquet`` (``sim.run_rules`` (ii))."""
    return store.Store(store_root(root), cell.label)


def n_stored(st: store.Store, n: int) -> int:
    """The number of replicates r < n that a store holds."""
    return sum(1 for r in st.done() if r < n)


def module(name: str):
    """A module of this package that is imported when a command needs it (``tables``, ``rules``)."""
    return importlib.import_module(f"{__package__}.{name}")


def load_inputs() -> INP.Inputs:
    """The inputs of the simulation with their arrays, from the stored design files (``inputs.load``, once per
    process)."""
    return INP.load()


def read_structure() -> pd.DataFrame:
    """The committed table of the structure, ``sim_assoc_structure.csv``, every column text."""
    path = INP.table_path()
    if not path.exists():
        raise Stop(f"{path} is missing: give the command 'inputs' first")
    return INP.read_table(path)


def grid_sizes(structure: pd.DataFrame) -> tuple[dict[int, int], int]:
    """(|E4(J)| at every J candidate, the J of the main structure) from the table of the structure (its rows
    'n_e4_pairs' and 'J_main')."""
    t = structure.astype(str)
    main = t.loc[t["quantity"] == "J_main", "value"]
    sizes = {int(J): int(v) for J, v in t.loc[t["quantity"] == "n_e4_pairs", ["J", "value"]].itertuples(index=False)}
    if len(main) != 1 or not sizes:
        raise ValueError("the table of the structure needs one row J_main and the rows n_e4_pairs")
    return sizes, int(main.iloc[0])


def grid(e4_sizes: Mapping[int, int], J_main: int) -> tuple[D.Cell, ...]:
    """The cells of the grid at these structure sizes (``design.cells``), in the order of the design."""
    return D.cells(dict(e4_sizes), int(J_main))


def cells_of_inputs(inp: INP.Inputs) -> tuple[D.Cell, ...]:
    """The cells of the grid on loaded inputs (arm G on the structures that the inputs hold)."""
    return tuple(c for c in grid(inp.e4_sizes, inp.J_main) if c.structure in inp.structures)


def cells_of_table(structure: pd.DataFrame | None = None) -> tuple[D.Cell, ...]:
    """The cells of the grid on the committed table of the structure (:func:`read_structure`)."""
    return grid(*grid_sizes(read_structure() if structure is None else structure))


def select(cells: Sequence[D.Cell], arms: Iterable[str] | None = None, ids: Iterable[str] | None = None
           ) -> list[D.Cell]:
    """The cells of ``arms`` and the cells named by ``ids`` (their union when both are given; all cells when
    neither is), in the order of ``cells``.  An arm or a cell id that the grid does not have is a ValueError."""
    arms, ids = set(arms or ()), set(ids or ())
    if not arms and not ids:
        return list(cells)
    unknown = sorted(arms - {c.arm for c in cells}) + sorted(ids - {c.cell_id for c in cells})
    if unknown:
        raise ValueError(f"not an arm or a cell of the grid: {' '.join(unknown)}")
    return [c for c in cells if c.arm in arms or c.cell_id in ids]


def is_selection(cells: Sequence[D.Cell], all_cells: Sequence[D.Cell]) -> bool:
    """Whether ``cells`` leaves out a cell of the grid."""
    return {c.cell_id for c in cells} != {c.cell_id for c in all_cells}


def run_order(cells: Iterable[D.Cell]) -> list[D.Cell]:
    """The cells in the order in which they run: those without the bootstrap first, each group in the order
    given (the order of the grid)."""
    return sorted(cells, key=lambda c: c.boot)                       # stable


def batch_size(cell: D.Cell) -> int:
    """Replicates per part file of a cell: 100 without the bootstrap, 20 with it, 10 in arms B and H."""
    if not cell.boot:
        return BATCH_POINT
    return BATCH_HEAVY if cell.arm in HEAVY_ARMS else BATCH_BOOT


def threads() -> int:
    """``shared.threads_per_process``."""
    return int(common.PRESPECIFIED["shared"]["threads_per_process"])


def limit_threads() -> None:
    """Cap the BLAS, OpenMP and numba pools of this process at :func:`threads` (they may already be loaded; a
    command started from the shell has the caps in its environment)."""
    n = threads()
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(n)
    except ImportError:
        pass
    try:
        import numba
        numba.set_num_threads(max(1, min(n, numba.config.NUMBA_NUM_THREADS)))
    except (ImportError, ValueError):
        pass


def stop_requested(root) -> bool:
    """True when the file ``root/STOP`` exists: the commands that compute then finish the replicate they are at,
    write what is finished and return."""
    return (Path(root) / STOP_FILE).exists()


def _stop_line(root) -> str:
    return f"stopped: the file {Path(root) / STOP_FILE} exists; remove it and give the command again to go on"


def wait_for_machine(say: Callable[[str], None] = _say, poll: float = POLL_SECONDS,
                     stop: Callable[[], bool] | None = None) -> None:
    """Return when ``common.machine_status()`` is ok (1-minute load at most 8 and at least 8 GiB of free memory)
    or ``stop()`` is true; until then look again every ``poll`` seconds."""
    while True:
        st = common.machine_status()
        if st["ok"] or (stop is not None and stop()):
            return
        say(f"machine busy (load {st['load1']:.1f}, free memory {st['free_gb']:.1f} GiB): waiting {poll:.0f} s")
        time.sleep(poll)


def peak_memory() -> int:
    """Peak resident memory of this process so far, in bytes."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------


def write_inputs(say: Callable[[str], None] = _say) -> Path:
    """Build the structure from the stored design files and write its table, ``sim_assoc_structure.csv``, into
    ``data/sagmb/tables`` (``inputs.write``)."""
    inp = load_inputs()
    path = INP.write(inp)
    say(f"written: {path} (main structure at J = {inp.J_main} with {inp.main.n} edges; "
        f"{len(cells_of_inputs(inp))} cells)")
    return path


def check_inputs(say: Callable[[str], None] = _say) -> list[str]:
    """Build the structure again and compare it with the committed table (``inputs.check``: rows matched by
    quantity, J, subset and index, numbers to a relative 1e-9).  Returns the differences, one line each."""
    if not INP.table_path().exists():
        raise Stop(f"{INP.table_path()} is missing: give the command 'inputs' first")
    lines = INP.check(load_inputs())
    for line in lines:
        say(f"differs: {line}")
    say(f"{INP.table_path()}: " + (f"{len(lines)} differences" if lines else "the same as a fresh build"))
    return lines


# ----------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------


class Calibrated(NamedTuple):
    """What :func:`calibrate` did: ``path`` (the JSON file of the calibration), ``built`` (False when a stored
    calibration was kept) and ``stopped`` (the STOP file ended the call before the calibration)."""
    path: Path
    built: bool
    stopped: bool = False


def has_calibration(root) -> bool:
    return RP.calibration_paths(root)[0].exists()


def calibration_seconds(root) -> float:
    """The wall seconds of the stored calibration (NaN when there is none)."""
    path = Path(root) / RP.PARAMS_DIR / CALIBRATION_TIMING
    return float(json.loads(path.read_text())["wall_seconds"]) if path.exists() else math.nan


def calibrate(root, redo: bool = False, wait: bool = True, say: Callable[[str], None] = _say) -> Calibrated:
    """The calibration of every cell on the loaded inputs (``replicate.calibrate``), stored under
    ``<root>/params/`` (``replicate.write_calibration``) with its wall seconds and peak memory beside it.  A
    stored calibration is kept unless ``redo``.  On the real inputs it takes about 2 minutes and 5 GB, so the
    machine is looked at first (``wait``).  One line says what was written and how many of its values did not
    reach their target."""
    root = Path(root)
    store_root(root)
    path = RP.calibration_paths(root)[0]
    if path.exists() and not redo:
        say(f"kept: {path} (--redo computes it again)")
        return Calibrated(path, False)
    if wait:
        wait_for_machine(say, stop=lambda: stop_requested(root))
    if stop_requested(root):
        say(_stop_line(root))
        return Calibrated(path, False, True)
    limit_threads()
    inp = load_inputs()
    t0 = time.monotonic()
    cal = RP.calibrate(inp)
    seconds = time.monotonic() - t0
    path, table = RP.write_calibration(cal, root)
    (path.parent / CALIBRATION_TIMING).write_text(json.dumps({"wall_seconds": seconds, "peak_rss": peak_memory()})
                                                  + "\n", encoding="utf-8")
    flags = cal.table()["flag"]
    say(f"written: {path} and {table.name} ({len(flags)} values in {seconds:.0f} s; "
        f"{int((flags == RP.NOT_REACHED).sum())} did not reach their target)")
    return Calibrated(path, True)


# ----------------------------------------------------------------------------
# Replicates
# ----------------------------------------------------------------------------


class Ran(NamedTuple):
    """What :func:`run` did: ``replicates`` (cell id -> replicates run by this call, in the order in which the
    cells ran; a cell that the call did not reach is absent) and ``stopped`` (the STOP file ended the call)."""
    replicates: dict
    stopped: bool


def run(root, cells: Sequence[D.Cell] | None = None, shard: tuple[int, int] = (0, 1), limit: int | None = None,
        batch: int | None = None, wait: bool = True, say: Callable[[str], None] = _say) -> Ran:
    """Run the replicates of ``cells`` (None: every cell of the grid on the loaded inputs) that are not stored
    yet, cell by cell in the order of :func:`run_order`, through ``store.run`` with ``replicate.prepare`` and
    ``replicate.analyse``.

    ``shard = (i, n)``: this process takes the replicates r with r % n == i, so n processes with i = 0..n-1 run
    side by side and never write the same replicate.  ``limit``: only the replicate indices below ``limit`` of
    each cell (a trial run; they are replicates like the others and are kept).  ``batch``: replicates per part
    file (default :func:`batch_size`); a killed process loses at most the replicates of one batch.  The stored
    calibration is needed (:class:`Stop` without it).  Before each part file the machine is looked at (``wait``)
    and before each replicate the STOP file.  Lines: one per part file (cell id, first and last replicate index,
    replicates, wall seconds) and one per cell reached (replicates run by this call, replicates stored); no line
    holds a value of a row.
    """
    root = Path(root)
    store_root(root)
    i, n = shard
    inp = load_inputs()
    cells = cells_of_inputs(inp) if cells is None else cells
    plan = []
    for cell in run_order(cells):
        last = cell.R if limit is None else min(int(limit), cell.R)
        st = records(root, cell)
        done = st.done()
        plan.append((cell, st, [r for r in range(i, last, n) if r not in done]))
    if any(todo for _, _, todo in plan) and not has_calibration(root):
        raise Stop(f"{RP.calibration_paths(root)[0]} is missing: give the command 'calibrate' first")
    calibration = None
    ran: dict = {}
    stopped = False
    for cell, st, todo in plan:
        count = 0
        if todo:
            size = batch_size(cell) if batch is None else int(batch)
            fn = None
            for start in range(0, len(todo), size):
                chunk = todo[start:start + size]
                if wait:
                    wait_for_machine(say, stop=lambda: stop_requested(root))
                if stop_requested(root):
                    stopped = True
                    break
                if fn is None:                           # the first replicate of the cell in this process
                    if calibration is None:
                        limit_threads()
                        calibration = RP.read_calibration(root)
                    fn = replicate_function(RP.prepare(cell, inp, calibration))
                t0 = time.monotonic()
                got = store.run(st, chunk[-1] + 1, fn, shard=(i, n), batch=size, stop=lambda: stop_requested(root))
                count += got
                if got:
                    say(f"{cell.cell_id}: replicates {chunk[0]} to {chunk[got - 1]} ({got}) in "
                        f"{time.monotonic() - t0:.1f} s")
                if got < len(chunk):                     # the STOP file appeared inside the batch
                    stopped = True
                    break
        ran[cell.cell_id] = count
        say(f"{cell.cell_id}: {count} replicates run, {n_stored(st, cell.R)} of {cell.R} stored")
        if stopped:
            break
    if stopped:
        say(_stop_line(root))
    return Ran(ran, stopped)


def replicate_function(context: RP.Context) -> Callable[[int], list]:
    """``fn(r)`` for ``store.run``: the record rows of replicate r of the context's cell."""
    def fn(r: int) -> list:
        return RP.analyse(context, r)
    return fn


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


def short(root, cells: Sequence[D.Cell]) -> pd.DataFrame:
    """The cells whose store does not hold their R replicates, one row per cell (``SHORT_COLUMNS``), read from
    the stores alone."""
    rows = []
    for c in cells:
        stored = n_stored(records(root, c), c.R)
        if stored != c.R:
            rows.append({"cell_id": c.cell_id, "stored": stored, "R": c.R})
    return pd.DataFrame(rows, columns=SHORT_COLUMNS)


def incomplete_lines(lacking: pd.DataFrame) -> list[str]:
    """One line per cell short of its R."""
    return [f"incomplete: {row['cell_id']} ({int(row['stored'])} of {int(row['R'])} replicates stored)"
            for row in lacking.to_dict("records")]


def check_selection(root, selected: bool, out_dir=None) -> None:
    """Refuse (ValueError) a table run of a selection of cells without a folder of its own: ``out_dir`` must be
    given and be neither the tables folder of the root (:func:`tables_dir`) nor ``common.TABLES``, where the
    tables of every cell lie and where the rules read them."""
    if not selected:
        return
    shared = {tables_dir(root).resolve(), Path(common.TABLES).resolve()}
    if out_dir is None or Path(out_dir).resolve() in shared:
        raise ValueError(SELECTION_FOLDER)


def _paths(written) -> list[Path]:
    """The files that ``tables.write_tables`` reports: a path, a sequence of paths or a mapping name -> path."""
    if written is None:
        return []
    if isinstance(written, (str, Path)):
        return [Path(written)]
    return [Path(p) for p in (written.values() if isinstance(written, Mapping) else written)]


def _rule_lines(results: Mapping) -> list[str]:
    lines = []
    for entry in sorted(results):
        res = results[entry]
        values = getattr(res, "values", None) or {getattr(res, "app_key", ""): getattr(res, "value", None)}
        outcomes = getattr(res, "outcomes", None) or {}
        for key, value in values.items():
            outcome = outcomes.get(key, (getattr(res, "outcome", ""),))[0]
            lines.append(f"entry {entry} ({getattr(res, 'rule', '')}): {key} = {value} ({outcome})")
    return lines


def companion_gaps(companion: pd.DataFrame, cells: Sequence[D.Cell]) -> list[str]:
    """One line per bootstrapped row (cell, pair, method; ``design.boot_rows``) of ``cells`` whose rows in the
    companion table are not exactly the replicates 0 to R - 1 of the cell; empty when the table holds every one."""
    held: dict[tuple[str, str, str], list[float]] = {}
    if len(companion):
        pair = companion["pair"].astype(object).where(companion["pair"].notna(), "").astype(str)
        keys = zip(companion["cell_id"].astype(str), pair, companion["method"].astype(str))
        reps = pd.to_numeric(companion["replicate"], errors="coerce").to_numpy(dtype=float)
        for key, r in zip(keys, reps):
            held.setdefault(key, []).append(r)
    lines = []
    for c in cells:
        for method, pair in D.boot_rows(c):
            got = np.sort(np.asarray(held.get((c.cell_id, pair, method), []), dtype=float))
            if not np.array_equal(got, np.arange(c.R, dtype=float)):
                lines.append(f"companion table: {D.unit_id(c.cell_id, pair)} ({method}) holds {len(got)} rows, not "
                             f"the replicates 0 to {c.R - 1}")
    return lines


def write_rules(folder, companion: pd.DataFrame, sizes, outcomes: bool = True, cells: Sequence[D.Cell] | None = None,
                say: Callable[[str], None] = _say) -> dict | None:
    """The rule files of a tables folder from the companion table: ``sim_assoc_switch_inputs.csv``
    (``rules.switch_inputs``) and, with ``outcomes``, ``sim_assoc_switch_outcomes.csv`` (``rules.evaluate`` at the
    structure sizes, ``rules.write``), with one line per app key and its value.  Returns the results of the
    rules, None without ``outcomes``.

    ``cells``: the cells of the grid.  With ``outcomes``, a companion table that does not hold every bootstrapped
    row of these cells at the replicates 0 to R - 1 (:func:`companion_gaps`; a table written before the last
    cells were complete) is refused (:class:`Stop`) before any file is written."""
    RU = module("rules")
    if outcomes and cells is not None:
        gaps = companion_gaps(companion, cells)
        if gaps:
            for line in gaps[:20]:
                say(line)
            raise Stop(f"the companion table {Path(folder) / (REPLICATES + '.csv')} does not hold every cell with "
                       f"the bootstrap at its R ({len(gaps)} bootstrapped rows incomplete): give the command "
                       "'tables' again")
    folder = common.ensure_dir(Path(folder))
    path = folder / f"{SWITCH_INPUTS}.csv"
    RU.switch_inputs(companion).to_csv(path, index=False, lineterminator="\n")
    say(f"written: {path}")
    if not outcomes:
        return None
    results = RU.evaluate(companion, sizes)
    path = RU.write(results, folder / f"{OUTCOMES}.csv")
    for line in _rule_lines(results):
        say(line)
    say(f"written: {path}")
    return results


class Made(NamedTuple):
    """What :func:`tables` or :func:`rules` did: ``tables`` (the paths of the summary tables written),
    ``missing`` (the cells short of their R) and ``outcomes`` (the results of the rules; None when the outcomes
    file was not written)."""
    tables: list
    missing: pd.DataFrame
    outcomes: dict | None


def tables(root, cells: Sequence[D.Cell] | None = None, out_dir=None, partial: bool = False,
           say: Callable[[str], None] = _say) -> Made:
    """The summary tables of ``cells`` (None: every cell of the grid), then the rules.

    The cells short of their R are listed (:func:`short`).  While one is short nothing is written, unless
    ``partial``: then the tables of the complete cells are written and the outcomes of the rules are withheld.
    Tables: ``tables.build(root, cells, sizes)`` and ``tables.write_tables(root, folder, cells, built=...)`` into
    the tables folder (:func:`tables_dir`), with ``sizes`` from the committed table of the structure
    (``rules.sizes_from_table``); ``<cell>.timing.csv`` is written beside the records of every complete cell.
    Rules (:func:`write_rules`): the switch-input table and, from a complete run, the outcomes, both from the
    companion table as it was written into the folder (``rules.read_tables``), so that the command ``rules``
    gives the same files; the outcomes are refused (:class:`Stop`) when that table does not hold every cell with
    the bootstrap at its R.  With a selection of cells the tables hold the rows of the selection only: ``out_dir``
    must then name a folder other than the tables folder of the root (:func:`check_selection`; ValueError), and
    no rule file is written."""
    root = Path(root)
    store_root(root)
    structure = read_structure()
    everything = cells_of_table(structure)
    cells = list(everything if cells is None else cells)
    selected = is_selection(cells, everything)
    check_selection(root, selected, out_dir)
    lacking = short(root, cells)
    for line in incomplete_lines(lacking):
        say(line)
    if len(lacking) and not partial:
        say(f"not written: the tables ({len(lacking)} of {len(cells)} cells are short of their replicates; "
            "--partial writes the tables of the complete cells)")
        return Made([], lacking, None)
    complete = [c for c in cells if c.cell_id not in set(lacking["cell_id"])]
    if not complete:
        say("not written: no cell holds its replicates")
        return Made([], lacking, None)
    folder = tables_dir(root, out_dir)
    sizes = module("rules").sizes_from_table(structure)
    T = module("tables")
    built = T.build(root, complete, sizes)
    written = _paths(T.write_tables(root, folder, complete, built=built))
    for path in written:
        say(f"written: {path}")
    for c in complete:
        records(root, c).write_timing()
    if selected:
        say(f"no rule file is written from a selection of cells ({len(cells)} of {len(everything)} cells)")
        return Made(written, lacking, None)
    if len(lacking):
        say(f"withheld: {folder / (OUTCOMES + '.csv')} ({len(lacking)} cells are short of their replicates)")
    companion = module("rules").read_tables(folder).get(REPLICATES)        # as the command 'rules' reads it
    if companion is None:
        raise Stop(f"the tables module wrote no {REPLICATES}.csv into {folder}")
    return Made(written, lacking, write_rules(folder, companion, sizes, outcomes=not len(lacking), cells=everything,
                                              say=say))


def rules(root, out_dir=None, say: Callable[[str], None] = _say) -> Made:
    """Rules 10 to 13 alone, on the companion table ``sim_assoc_replicates.csv`` of the tables folder
    (:func:`tables_dir`; ``rules.read_tables``): the switch-input table and the outcomes are written there
    (:func:`write_rules`).  The cells short of their R are listed; while one is short nothing is written.  A
    companion table that does not hold every cell with the bootstrap at its R (written by a run of ``tables``
    before the last cells were complete) is refused (:class:`Stop`): the command ``tables`` writes it again."""
    root = Path(root)
    store_root(root)
    structure = read_structure()
    everything = cells_of_table(structure)
    lacking = short(root, everything)
    for line in incomplete_lines(lacking):
        say(line)
    folder = tables_dir(root, out_dir)
    if len(lacking):
        say(f"not written: {folder / (OUTCOMES + '.csv')} ({len(lacking)} cells are short of their replicates)")
        return Made([], lacking, None)
    RU = module("rules")
    read = RU.read_tables(folder)
    if REPLICATES not in read:
        raise Stop(f"{folder / (REPLICATES + '.csv')} is missing: give the command 'tables' first")
    return Made([], lacking, write_rules(folder, read[REPLICATES], RU.sizes_from_table(structure), cells=everything,
                                         say=say))


# ----------------------------------------------------------------------------
# Status and timing
# ----------------------------------------------------------------------------


def status(root, cells: Sequence[D.Cell]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(cells, words).  ``cells``: one row per cell in the order in which they run (``STATUS_COLUMNS``): the
    replicates planned (``R``), stored (r < R) and missing, the record rows of the stored replicates and how many
    of them have the status 'ok' and another status.  ``words``: the rows by arm and status word (columns
    ``arm``, ``status``, ``rows``).  Only the columns ``replicate`` and ``status`` of the stores are read."""
    root = Path(root)
    rows, words = [], {}
    for c in run_order(cells):
        st = records(root, c)
        stored = n_stored(st, c.R)
        n_rows = ok = 0
        for part in st.iter_parts(columns=("replicate", "status")):
            part = part[part["replicate"] < c.R]
            for word, k in part["status"].value_counts().items():
                words[(c.arm, str(word))] = words.get((c.arm, str(word)), 0) + int(k)
                n_rows += int(k)
                ok += int(k) if word == MT.OK else 0
        rows.append({"arm": c.arm, "cell_id": c.cell_id, "boot": int(c.boot), "R": c.R, "stored": stored,
                     "missing": c.R - stored, "rows": n_rows, "rows_ok": ok, "rows_not_ok": n_rows - ok})
    by_word = pd.DataFrame([{"arm": a, "status": w, "rows": k} for (a, w), k in sorted(words.items())],
                           columns=["arm", "status", "rows"])
    return pd.DataFrame(rows, columns=STATUS_COLUMNS), by_word


def show(frame: pd.DataFrame) -> str:
    """A table of :func:`status` or :func:`timing` as text; a missing value is '-'."""
    return frame.to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-")


def status_lines(root, cells: Sequence[D.Cell]) -> list[str]:
    """The report of the command ``status``: the table of the cells, the rows by arm and status word, the sums
    and whether the calibration is stored."""
    table, words = status(root, cells)
    return [show(table), "", show(words) if len(words) else "no row is stored", "",
            f"{int(table['stored'].sum())} of {int(table['R'].sum())} replicates stored in {len(table)} cells; "
            f"{int((table['missing'] == 0).sum())} cells complete; {int(table['rows_not_ok'].sum())} of "
            f"{int(table['rows'].sum())} rows with a status other than 'ok'",
            f"calibration: {'stored' if has_calibration(root) else 'missing'}"]


class Timing(NamedTuple):
    """The recorded cost of a set of cells (:func:`timing`): ``cells`` (one row per cell, ``CELL_COLUMNS``),
    ``arms`` (one row per arm, ``ARM_COLUMNS``; ``hours`` = the recorded wall seconds in process-hours),
    ``seconds`` (the recorded wall seconds of all replicates), ``to_run_h`` (the projected process-hours of the
    replicates still to run; NaN where a projection is missing) and ``calibration_s`` (NaN without a stored
    calibration)."""
    cells: pd.DataFrame
    arms: pd.DataFrame
    seconds: float
    to_run_h: float
    calibration_s: float


def timing(root, cells: Sequence[D.Cell]) -> Timing:
    """The recorded wall time and peak memory of ``cells`` from the timing records of their stores, per cell and
    per arm.  A replicate still to run is projected at the mean wall time of the stored replicates of its cell
    and, where the cell has none, of the cells of the same arm with or without the bootstrap (missing where
    there is none)."""
    root = Path(root)
    rows = []
    for c in run_order(cells):
        t = records(root, c).timing()
        t = t[t["replicate"].to_numpy(dtype=float) < c.R]
        wall, peak = t["wall_seconds"].to_numpy(dtype=float), t["peak_rss"].to_numpy(dtype=float)
        timed = int(np.isfinite(wall).sum())
        seconds = float(np.nansum(wall))
        rows.append({"arm": c.arm, "cell_id": c.cell_id, "boot": int(c.boot), "R": c.R, "stored": int(wall.size),
                     "replicate_s": seconds, "s_per_replicate": seconds / timed if timed else math.nan,
                     "peak_gb": float(np.nanmax(peak)) / 2 ** 30 if np.isfinite(peak).any() else math.nan,
                     "to_run": c.R - int(wall.size), "timed": timed})
    table = pd.DataFrame(rows, columns=CELL_COLUMNS[:-1] + ["timed"])
    like = {key: (g["replicate_s"].sum() / g["timed"].sum() if g["timed"].sum() else math.nan)
            for key, g in table.groupby(["arm", "boot"], sort=False)}
    mean = table["s_per_replicate"].fillna(pd.Series([like[k] for k in zip(table["arm"], table["boot"])],
                                                     index=table.index, dtype=float))
    table["to_run_h"] = np.array([0.0 if k == 0 else k * s / 3600.0 for k, s in zip(table["to_run"], mean)],
                                 dtype=float)
    arms = []
    for arm, g in table.groupby("arm", sort=False):
        timed = int(g["timed"].sum())
        arms.append({"arm": arm, "cells": len(g), "R": int(g["R"].sum()), "stored": int(g["stored"].sum()),
                     "replicate_s": float(g["replicate_s"].sum()),
                     "s_per_replicate": float(g["replicate_s"].sum()) / timed if timed else math.nan,
                     "peak_gb": float(g["peak_gb"].max()), "hours": float(g["replicate_s"].sum()) / 3600.0,
                     "to_run": int(g["to_run"].sum()), "to_run_h": g["to_run_h"].sum(skipna=False)})
    by_arm = pd.DataFrame(arms, columns=ARM_COLUMNS).sort_values("arm", ignore_index=True)
    return Timing(table[CELL_COLUMNS], by_arm, float(table["replicate_s"].sum()),
                  float(table["to_run_h"].sum(skipna=False)) if len(table) else 0.0, calibration_seconds(root))


def timing_lines(t: Timing) -> list[str]:
    """The report of the command ``timing``: the table of the arms and the totals in process-hours."""
    recorded = t.seconds / 3600.0
    ahead = "-" if math.isnan(t.to_run_h) else f"{t.to_run_h:.2f}"
    total = "-" if math.isnan(t.to_run_h) else f"{recorded + t.to_run_h:.2f}"
    peak = t.cells["peak_gb"].max()
    calibration = "-" if math.isnan(t.calibration_s) else f"{t.calibration_s:.0f} s"
    return [show(t.arms), "",
            f"recorded: {recorded:.2f} process-hours in {int(t.cells['stored'].sum())} of {int(t.cells['R'].sum())} "
            f"replicates ({len(t.cells)} cells); largest peak memory "
            f"{'-' if math.isnan(peak) else f'{peak:.2f} GiB'}; calibration {calibration}",
            f"replicates still to run, projected: {ahead} process-hours; recorded plus projected: {total}"]
