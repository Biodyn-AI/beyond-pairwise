"""The C2 (lead-lag) simulation study, command by command: the functions behind
``python -m sagmb.sim.leadlag <command>``.

The commands, in the order in which a run gives them:

* :func:`write_inputs`, :func:`check_inputs` (command ``inputs``): the design scalars are built from the pinned
  files (``inputs.load``) and written to ``sim_leadlag_design_scalars.csv``, or built again and compared with that
  table (:func:`compare_tables`: text for text, numbers to a relative tolerance of 1e-9).
* :func:`calibrate`: the parameter file of each selected design, ``<root>/params/<design>.npz`` with the record of
  its calibration beside it, built once and in one process.  A file that exists is kept; a design that takes the
  sets of another design gets that design's file first (:func:`calibration_plan`).  Beside the parameter file of
  the global test it writes the in-degree report of ``sim.leadlag_m10`` (:func:`write_indegree`), also when the
  parameter file exists and the report does not.
* :func:`run`: for each selected design (for each of the six cells of the global test) the replicates that its
  record store does not hold yet: generate, analyse, store (``replicate_core``, ``replicate_mimic`` or
  ``replicate_m10`` through ``store.run``).  A design with replicates to run needs its parameter file.
* :func:`tables` and :func:`rules`: the summary tables (``tables.write_tables``, with a copy of the in-degree
  report), then rules 4 to 6 on the switch tables (``rules.evaluate``), written to
  ``sim_leadlag_switch_outcomes.csv``.  The designs and cells short of their R are listed.  The outcomes are
  written only from a call without a selection of designs, and while a design that the rules read (the six cells
  of the global test, mimic_B_plasma, fullmimic_B_plasma: :func:`rule_designs`) is short of its R they are not
  written, unless ``partial``: then every row of the file carries a note.  With a selection of designs
  (:func:`is_selection`) the tables go to a folder that the call names, never to the tables folder of the root,
  whose tables hold every Tier 1 design (:func:`check_selection`).
* :func:`status` and :func:`timing`: replicates planned, stored and missing per design and cell, and whether the
  parameter file exists; the recorded wall time in process-hours with the calibration times, next to the figure
  of the plan, and a projection for the replicates still to run.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``sim.leadlag_compute``: the machine-load guard (``common.machine_status``) is looked at before every dataset;
  replicate records are stored per dataset and resumed.  The timing probe and the reductions of the key are not
  implemented: the cost is measured (:func:`timing`) and printed next to the 68.2 CPU-h of the key, with no gate.
  The replicates run in two processes side by side (``shared.max_heavy_processes``), not in the one process of the
  key.
* ``sim.leadlag_streams`` with ``sim.streams``: every draw of a replicate comes from its own labels, whatever the
  process and the order, so an interrupted command resumes with the same draws and two processes share the work:
  process i of n takes the replicates r with r % n == i.
* ``sim.run_rules`` (ii): records per design under ``<OUT>/sim/leadlag/<design>.parquet`` and per cell of the global
  test under ``<OUT>/sim/leadlag/m10/<cell>.parquet``, resumable by replicate index; ``<design>.timing.csv``
  (written by :func:`tables` for the complete stores).  While replicates run, a progress line holds the store
  label, the replicate index and the wall seconds, never a decision, an estimate or a rate.
* ``sim.leadlag_tier2``: Tier 2 runs only when it is named (``tier=2`` or the name of a design).
* ``shared.max_heavy_processes``, ``shared.threads_per_process``: at most two processes with two threads each (the
  operator starts the shards; the command line sets the thread caps and :func:`limit_threads` caps the pools that
  are already loaded).

Folders.  ``root`` is ``<OUT>/sim/leadlag`` (a scratch folder named ``leadlag`` for a trial run): the records
``root/<design>.parquet`` and ``root/m10/<cell>.parquet`` (:func:`records`), the parameter files
``root/params/<design>.npz`` and ``.json``, and ``root/params/m10.indegree.csv``.  The summary tables and the
outcomes of the rules go to ``common.TABLES`` for the default root and to ``root/tables`` for any other root
(:func:`tables_dir`).  The commands that compute stop, with everything finished written, when the file
``root/STOP`` exists.

Memory.  The resident memory of a process that generates many datasets creeps up (memory that the allocator does
not give back).  :func:`run` therefore ends, between two part files, once the process has run
``RESTART_REPLICATES`` replicates or its peak resident memory has passed ``RESTART_PEAK_GB``
(:func:`restart_due`), and the command line replaces the process with a fresh one that takes the same command and
resumes from the stores (:func:`restart_process`).

Readings, where the texts are silent: the designs run in the order of ``RUN_ORDER`` (the cheap ones first, so that
an interrupted run leaves whole designs): the cells of the global test, the one-factor designs, the core,
mimic_mono_macro, mimic_B_plasma, fullmimic_B_plasma, then Tier 2; a part file holds 50 replicates of a cell of
the global test, 25 of a one-factor design, 5 of the core and of a mimic design and 2 of a full-size design; one
process-hour is 3,600 wall seconds of one process; the cost of a design is the wall time of its stored replicates
plus that of its calibration (the seconds that a process spends before its first replicate, on the inputs and on
the truths of the pools, are not recorded); the replicates still to run are projected at the mean wall time of the
stored replicates of their store, and of the stores of the same kind of design and tier where it has none, which
is on the high side for a mimic design after a run with ``limit``, because its first 100 datasets run more methods.
"""
from __future__ import annotations

import importlib
import json
import math
import os
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, NamedTuple

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.sim import store
from sagmb.sim.leadlag import design as D
from sagmb.sim.leadlag import dgp, m10design, replicate_core, replicate_m10, replicate_mimic
from sagmb.sim.leadlag import inputs as INP

# the designs in the order in which they run: the cheap ones first; Tier 2 after Tier 1
RUN_ORDER = (("m10",) + tuple(f"ofat{k}" for k in D.OFAT)
             + ("core", "mimic_mono_macro", "mimic_B_plasma", "fullmimic_B_plasma",
                "mimic_AT2_AT1", "core_n10000", "fullmimic_mono_macro"))
BATCH = {"m10": 50, "ofat": 25, "core": 5, "mimic": 5, "fullmimic": 2}     # replicates per part file, by kind
RESTART_REPLICATES = 150               # a process is replaced after this many replicates ...
RESTART_PEAK_GB = 6.0                  # ... or when its peak resident memory has passed this many GiB
RESTART_VAR = "SAGMB_SIM_LEADLAG_RESTARTS"     # counts the restarts of a command, for its log lines
POLL_SECONDS = 60.0                    # between two looks at a busy machine
STOP_FILE = "STOP"                     # a file of this name under the root stops the commands that compute
TABLES_FOLDER = "tables"               # the tables of a root other than the default one go to <root>/tables
OUTCOMES = "sim_leadlag_switch_outcomes"
M10 = "m10"                            # the global-test design
INDEGREE = "sim_leadlag_m10_indegree"  # the table of the in-degrees of its graph, in the tables folder
BUDGET_HOURS = 68.2                    # sim.leadlag_compute: the upper F1 estimate of C2 Tier 1, in CPU-h
CHECK_REL_TOL = 1e-9                   # inputs --check: relative tolerance of a number of the table
KEY_COLUMNS = ("lineage", "quantity", "index")     # what names a row of the table of the design scalars
PARTIAL_NOTE = ("written from an incomplete run: {n} designs or cells that the rules read are short of their "
                "replicates")
SELECTION_FOLDER = ("with a selection of designs the tables need a folder of their own (--out-dir): the tables "
                    "folder of the output root holds the tables of every Tier 1 design, and a selection would "
                    "replace them by its own rows")
SELECTION_RULES = ("the outcomes of the rules are written from a call without a selection of designs: the rules "
                   "read the six cells of the global test, mimic_B_plasma and fullmimic_B_plasma")
STATUS_COLUMNS = ["tier", "design", "cell", "R", "stored", "missing", "params"]
BLOCK_COLUMNS = ["tier", "design", "cell", "R", "stored", "replicate_s", "s_per_replicate", "peak_gb", "hours",
                 "to_run", "to_run_h"]
DESIGN_COLUMNS = ["tier", "design", "R", "stored", "replicate_h", "calibration_s", "hours", "to_run", "to_run_h"]
SHORT_COLUMNS = ["design", "cell", "label", "stored", "R"]


class Stop(RuntimeError):
    """A command cannot go on because the output of an earlier command is missing.  The command line prints the
    message and exits with 1."""


def _say(message: str) -> None:
    print(message, flush=True)


# ----------------------------------------------------------------------------
# Folders, designs, machine
# ----------------------------------------------------------------------------


def default_root() -> Path:
    """The folder of the C2 simulation outputs, ``<OUT>/sim/leadlag``."""
    return common.OUT / "sim" / D.COMPONENT


def store_root(root) -> Path:
    """The folder that ``store.Store`` takes for the records under ``root``: a store adds the component folder
    itself, so ``root`` is a folder named ``leadlag`` and the stores start at its parent."""
    root = Path(root)
    if root.name != D.COMPONENT:
        raise ValueError(f"the output root is a folder named {D.COMPONENT!r} (<OUT>/sim/{D.COMPONENT}), not {root}")
    return root.parent


def records(root, block: D.Block) -> store.Store:
    """The record store of a block (a design, or a cell of the global test): ``root/<design>.parquet`` or
    ``root/m10/<cell>.parquet`` (``sim.run_rules`` (ii))."""
    return store.Store(store_root(root), block.label)


def n_stored(st: store.Store, n: int) -> int:
    """The number of replicates r < n that a store holds."""
    return sum(1 for r in st.done() if r < n)


def select(tier: int | None = None, names=None, default_tier: int | None = 1) -> list[D.Design]:
    """The designs of a tier, narrowed to ``names``, in the order of the registry.  With no argument at all the
    designs are those of ``default_tier`` (None: both tiers); a name alone selects its design whatever its tier."""
    if tier is None and not names:
        tier = default_tier
    if tier not in (None, 1, 2):
        raise ValueError(f"a tier is 1 or 2, not {tier!r}")
    designs = list(D.designs(tier))
    if names:
        known = {d.name for d in designs}
        unknown = [x for x in names if x not in known]
        if unknown:
            raise ValueError(f"not a design of the selection: {' '.join(unknown)} (the designs are "
                             f"{' '.join(d.name for d in designs)})")
        designs = [d for d in designs if d.name in set(names)]
    return designs


def run_order(designs: Iterable) -> list[D.Design]:
    """The designs in the order in which they run (``RUN_ORDER``)."""
    return sorted((D.design(d) for d in designs), key=lambda d: RUN_ORDER.index(d.name))


def blocks_of(designs: Iterable) -> list[D.Block]:
    """The blocks (record stores) of the designs, in their order: one per design, and the six cells of the global
    test in the order of the design."""
    return [b for d in designs for b in D.blocks(name=D.design(d).name)]


def batch_size(block: D.Block) -> int:
    """Replicates per part file of a block: 50 for a cell of the global test, 25 for a one-factor design, 5 for
    the core and a mimic design, 2 for a full-size design."""
    return BATCH[D.design(block.design).kind]


def threads() -> int:
    """``shared.threads_per_process``."""
    return int(common.PRESPECIFIED["shared"]["threads_per_process"])


def limit_threads() -> None:
    """Cap the BLAS, OpenMP and numba pools of this process at :func:`threads` (``pseudotime.limit_threads``)."""
    from sagmb.leadlag import pseudotime
    pseudotime.limit_threads(threads())


def stop_requested(root) -> bool:
    """True when the file ``root/STOP`` exists: the commands that compute then finish what they are at, write it
    and return."""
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


def module(name: str):
    """A module of this package that is imported when a command needs it (``tables``, ``rules``)."""
    return importlib.import_module(f"{__package__}.{name}")


def load_inputs():
    """The inputs of the simulation with their arrays, from the pinned files (``inputs.load``, once per process)."""
    return INP.load()


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------


def write_inputs(say: Callable[[str], None] = _say) -> Path:
    """Build the inputs from the pinned files and write the table of their design scalars to
    ``inputs.table_path()``."""
    path = INP.write(load_inputs(), INP.table_path())
    say(f"written: {path}")
    return path


def _integer(text: str) -> bool:
    return text.lstrip("+-").isdigit()


def _same_value(a: str, b: str, rel_tol: float) -> bool:
    """Two values of the table: equal as text, or two numbers that are not both written as integers and agree to
    the relative tolerance."""
    if a == b:
        return True
    if _integer(a) and _integer(b):
        return False
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=rel_tol, abs_tol=0.0)


def compare_tables(committed: pd.DataFrame, built: pd.DataFrame, rel_tol: float = CHECK_REL_TOL) -> list[str]:
    """What differs between two tables of the design scalars (every column text), one line per difference; an
    empty list when they agree.  The rows are matched by lineage, quantity and index.  The ``value`` of a row
    agrees when the two texts are equal or are numbers within the relative tolerance ``rel_tol`` (two integers
    must be equal); every other column is compared as text.  Rows that only one table has, and matching rows in
    another order, are differences."""
    if list(committed.columns) != list(built.columns):
        return [f"columns: {list(committed.columns)} in the table, {list(built.columns)} built"]
    keys = [c for c in KEY_COLUMNS if c in committed.columns]
    if len(keys) != len(KEY_COLUMNS):
        return [f"columns: the table has no {', '.join(c for c in KEY_COLUMNS if c not in keys)}"]

    def by_key(frame: pd.DataFrame) -> dict:
        out: dict = {}
        for row in frame.astype(str).to_dict("records"):
            key = tuple(row[c] for c in keys)
            if key in out:
                raise ValueError(f"the row {' '.join(key).strip()} occurs twice")
            out[key] = row
        return out

    try:
        a, b = by_key(committed), by_key(built)
    except ValueError as err:
        return [str(err)]

    def name(key: tuple) -> str:
        return f"{key[0]} {key[1]}" + (f"[{key[2]}]" if key[2] else "")

    diff = [f"{name(k)}: in the table, not built" for k in a if k not in b]
    diff += [f"{name(k)}: built, not in the table" for k in b if k not in a]
    for key, row in a.items():
        other = b.get(key)
        if other is None:
            continue
        for col in committed.columns:
            same = _same_value(row[col], other[col], rel_tol) if col == "value" else row[col] == other[col]
            if not same:
                diff.append(f"{name(key)}: {col} {row[col]!r} in the table, {other[col]!r} built")
    if not diff and list(a) != list(b):
        diff.append("the rows are in another order")
    return diff


def check_inputs(say: Callable[[str], None] = _say, rel_tol: float = CHECK_REL_TOL) -> list[str]:
    """Build the inputs again from the pinned files and compare the table of their design scalars with the
    committed one (:func:`compare_tables`).  Returns the differences: an empty list when the two agree."""
    path = Path(INP.table_path())
    if not path.is_file():
        raise Stop(f"no table {path}: give the command 'inputs' first")
    committed = pd.read_csv(path, dtype=str, keep_default_na=False)
    diff = compare_tables(committed, INP.rows(load_inputs()), rel_tol)
    if not diff:
        say(f"{path.name}: agrees with the table built from the pinned files ({len(committed)} rows, numbers to a "
            f"relative tolerance of {rel_tol:g})")
        return []
    say(f"{path.name}: differs from the table built from the pinned files in {len(diff)} places")
    for line in diff:
        say(f"  {line}")
    return diff


# ----------------------------------------------------------------------------
# Parameter files
# ----------------------------------------------------------------------------


def params_file(root, design) -> Path:
    """``root/params/<design>.npz``: the parameter file of a design (``dgp.params_path``)."""
    return dgp.params_path(root, D.design(design))


def has_params(root, design) -> bool:
    """Whether the parameter file of a design exists."""
    return params_file(root, design).is_file()


def calibration_plan(root, designs: Iterable) -> list[D.Design]:
    """The designs whose parameter files are to be built, in the order of the building: each design of ``designs``
    without a file, and before it the design whose sets it takes (``Design.params``) when that one has no file
    either (the core before a one-factor design and before the global test, mimic_B_plasma before
    fullmimic_B_plasma)."""
    plan: dict[str, D.Design] = {}

    def add(d: D.Design) -> None:
        if d.name in plan or has_params(root, d):
            return
        if d.params != d.name:
            add(D.design(d.params))
        plan[d.name] = d

    for d in designs:
        add(D.design(d))
    return list(plan.values())


def build_parameters(design, inp, root, *, n_sets: int = D.N_SETS, sizes: m10design.Sizes | None = None) -> dgp.Params:
    """Draw and calibrate the parameter sets of a design and write its file under ``root`` (``dgp.build_params``
    and ``dgp.save``; the global test: ``m10design.build`` and ``m10design.save``).  A design that takes the sets
    of another design reads that design's file, which must exist.  ``n_sets`` (sets per focal pool) and ``sizes``
    (of the pools of the global test) are smaller only in tests."""
    d = D.design(design)
    base = dgp.load(root, d.params) if d.params != d.name else None
    if d.kind == "m10":
        des = m10design.build(inp, base, threads=threads(), **({} if sizes is None else {"sizes": sizes}))
        m10design.save(des, root)
        return des.params
    params = dgp.build_params(d, inp, base=base, n_sets=n_sets, threads=threads())
    dgp.save(params, root)
    return params


def calibration_record(root, design) -> dict | None:
    """The record of the calibration of a design, written beside its parameter file (``Params.report``); None
    when there is none."""
    path = params_file(root, design).with_suffix(".json")
    return json.loads(path.read_text()) if path.is_file() else None


def calibration_seconds(record: dict | None) -> float:
    """The wall seconds of the building of a parameter file, from its record (NaN without one)."""
    seconds = (record or {}).get("seconds", {})
    return float(seconds.get("m10_total", seconds.get("total", math.nan)))


def calibration_summary(record: dict) -> dict:
    """What the command ``calibrate`` says of a parameter file: ``seconds``; ``calibrated`` (parameter sets
    calibrated under the design's own law), of which ``at_bound`` and ``outside`` (outside the tolerance of
    ``sim.leadlag_dgp``, in detection or in R2); ``reused`` (sets taken unchanged from another design, which are
    held to no tolerance); the largest errors of detection and of R2 over every pool."""
    pools = list(record.get("pools", {}).values())
    return {"seconds": calibration_seconds(record), "calibrated": int(record.get("calibrated_genes", 0)),
            "at_bound": int(record.get("at_bound", 0)), "outside": int(record.get("outside_tolerance", 0)),
            "tolerance": float(record.get("tolerance", math.nan)),
            "reused": int(sum(p["genes"] for p in pools if not p["calibrated"])),
            "max_detection_error": max((float(p["max_detection_error"]) for p in pools), default=0.0),
            "max_r2_error": max((float(p["max_r2_error"]) for p in pools), default=0.0)}


def calibration_line(name: str, record: dict | None, built: bool = True) -> str:
    """The line of a design: its calibration time, the sets at a bound and the sets outside the tolerance."""
    if record is None:
        return f"{name}: parameter file exists (no record of its calibration)"
    head = f"{name}: " + ("calibrated" if built else "parameter file exists, calibrated")
    s = calibration_summary(record)
    taken = f"; {s['reused']} sets taken unchanged from {record.get('sets', name)}" if s["reused"] else ""
    return (f"{head} in {s['seconds']:.1f} s; {s['calibrated']} sets calibrated under its law, {s['at_bound']} at a "
            f"bound, {s['outside']} outside the tolerance {s['tolerance']:g}{taken}; largest error of detection "
            f"{s['max_detection_error']:.4f}, of R2 {s['max_r2_error']:.4f}")


def indegree_file(root) -> Path:
    """``root/params/m10.indegree.csv``: the in-degree report of the global test, beside its parameter file."""
    return params_file(root, M10).with_suffix(".indegree.csv")


def write_indegree(root, inp) -> Path:
    """Write the in-degree report of ``sim.leadlag_m10`` ('The in-degree distribution of the simulated graph is
    reported against that of all screened E2 pairs') to :func:`indegree_file` and return the path: the table
    ``m10design.in_degree_table`` of the graph in the parameter file of the global test and of the lineage of
    ``inp`` (plain CSV; a function of the parameter file and the inputs only)."""
    params = dgp.load(root, M10)
    graph = m10design.Graph(*(params.extra[name] for name in m10design.GRAPH_ARRAYS))
    table = m10design.in_degree_table(graph, inp[D.design(M10).lineage])
    path = indegree_file(root)
    table.to_csv(path, index=False, lineterminator="\n")
    return path


def copy_indegree(root, folder, say: Callable[[str], None] = _say) -> Path | None:
    """Copy the in-degree report of the global test (:func:`indegree_file`) to
    ``<folder>/sim_leadlag_m10_indegree.csv``, byte for byte, and return the path; None, with a line, when the
    command ``calibrate`` has not written the report."""
    source, target = indegree_file(root), Path(folder) / f"{INDEGREE}.csv"
    if not source.is_file():
        say(f"not written: {target} (no {source}: the command 'calibrate' writes it)")
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target


class Calibrated(NamedTuple):
    """What :func:`calibrate` did: ``designs`` (the names of the designs whose files this call built, in the
    order of the building) and ``stopped`` (the STOP file ended the call)."""
    designs: list
    stopped: bool


def calibrate(root, designs, wait: bool = True, say: Callable[[str], None] = _say, *, n_sets: int = D.N_SETS,
              sizes: m10design.Sizes | None = None) -> Calibrated:
    """Build the parameter files of ``designs`` that do not exist, one after the other in this process
    (:func:`calibration_plan`, :func:`build_parameters`), and say for each design its calibration time, the sets
    at a bound and the sets outside the tolerance (:func:`calibration_line`).  A file that exists is kept.  The
    machine and the STOP file are looked at before each file.  When the global test is among ``designs`` and has
    its parameter file, its in-degree report is written beside the file (:func:`write_indegree`): after the file
    was built by this call, and when the file exists and the report does not."""
    root = Path(root)
    store_root(root)
    designs = [D.design(d) for d in designs]
    plan = calibration_plan(root, designs)
    for d in designs:
        if has_params(root, d):
            say(calibration_line(d.name, calibration_record(root, d), built=False))
    built, stopped, inp = [], False, None
    for d in plan:
        if stop_requested(root):
            stopped = True
            break
        if wait:
            wait_for_machine(say)
        if inp is None:
            limit_threads()
            inp = load_inputs()
        build_parameters(d, inp, root, n_sets=n_sets, sizes=sizes)
        built.append(d.name)
        say(calibration_line(d.name, calibration_record(root, d)))
    if any(d.name == M10 for d in designs) and has_params(root, M10) and (
            M10 in built or not indegree_file(root).is_file()):
        say(f"written: {write_indegree(root, load_inputs() if inp is None else inp)}")
    if stopped:
        say(_stop_line(root))
    return Calibrated(built, stopped)


# ----------------------------------------------------------------------------
# Replicates
# ----------------------------------------------------------------------------

_M10: dict[str, m10design.M10Design] = {}      # the design of the global test of this process, by root


def analyser(block: D.Block, inp, root) -> Callable[[int], object]:
    """The function r -> record rows of replicate r of a block.  The parameter sets and the truths of the pools
    of a design are prepared once per process (``replicate_core.prepare``, ``replicate_mimic.prepare``; the
    design of the global test: ``m10design.load``), then each replicate is ``analyse`` of the design's module."""
    d = D.design(block.design)
    if d.kind == "m10":
        key = str(Path(root))
        if key not in _M10:
            _M10[key] = m10design.load(root)
        des = _M10[key]
        return lambda r: replicate_m10.analyse(block.cell, r, des, inp)
    rep = replicate_core if d.kind in replicate_core.KINDS else replicate_mimic
    ctx = rep.prepare(d, inp, Path(root), threads=threads())
    return lambda r: rep.analyse(ctx, r)


def replicate_function(block: D.Block, analyse: Callable[[int], object],
                       say: Callable[[str], None] = _say) -> Callable[[int], object]:
    """``analyse`` with a line when a replicate is done: the store label, r and the wall seconds."""
    def fn(r: int):
        start = time.monotonic()
        rows = analyse(r)
        say(f"{block.label} rep {r}: {time.monotonic() - start:.1f} s")
        return rows
    return fn


def peak_memory() -> int:
    """Peak resident memory of this process so far, in bytes (macOS reports bytes, Linux kilobytes)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024


def restart_due(n_run: int, peak_bytes: float, replicates: int = RESTART_REPLICATES,
                peak_gb: float = RESTART_PEAK_GB) -> bool:
    """Whether a process that has run ``n_run`` replicates and has a peak resident memory of ``peak_bytes`` is to
    be replaced by a fresh one: after ``replicates`` replicates, or with a peak above ``peak_gb`` GiB once it has
    run at least one replicate (so that every process adds to the stores)."""
    return n_run > 0 and (n_run >= replicates or peak_bytes > peak_gb * 2 ** 30)


class Ran(NamedTuple):
    """What :func:`run` did: ``replicates`` (store label -> replicates run by this call, in the order in which
    the blocks ran; a block that the call did not reach is absent), ``stopped`` (the STOP file ended the call) and
    ``restart`` (the call ended for a fresh process, with replicates still to run)."""
    replicates: dict
    stopped: bool
    restart: bool = False


def run(root, designs, shard: tuple[int, int] = (0, 1), limit: int | None = None, batch: int | None = None,
        wait: bool = True, restart: bool = False, say: Callable[[str], None] = _say) -> Ran:
    """Run the replicates of ``designs`` that are not stored yet, design by design in the order of
    :func:`run_order` (the six cells of the global test one after the other).

    ``shard = (i, n)``: this process takes the replicates r with r % n == i, so n processes with i = 0..n-1 run
    side by side and never write the same replicate.  ``limit``: only the replicate indices below ``limit`` (a
    trial run; they are replicates like the others and are kept).  ``batch``: replicates per part file (default
    :func:`batch_size`); a killed process loses at most the replicates of one batch.  A design with replicates to
    run needs its parameter file: when one is missing nothing runs (two processes must never build a file at
    once: the command ``calibrate`` builds them).  Before each replicate the STOP file and the machine (``wait``)
    are looked at.  ``restart``: between two part files the call ends when :func:`restart_due` says so (the
    command line then replaces the process).  Lines: one per replicate (store label, index, wall seconds) and one
    per block reached (replicates run by this call, replicates stored).
    """
    root = Path(root)
    i, n = shard
    plan = []
    for block in blocks_of(run_order(designs)):
        last = block.R if limit is None else min(int(limit), block.R)
        st = records(root, block)
        done = st.done()
        plan.append((block, st, [r for r in range(i, last, n) if r not in done]))
    lacking = list(dict.fromkeys(b.design for b, _, todo in plan if todo and not has_params(root, b.design)))
    if lacking:
        raise Stop(f"{len(lacking)} designs with replicates to run have no parameter file (first: "
                   f"{params_file(root, lacking[0])}): give the command 'calibrate' first")

    def before() -> bool:                                # asked by store.run before each replicate
        if stop_requested(root):
            return True
        if wait:
            wait_for_machine(say, stop=lambda: stop_requested(root))
        return stop_requested(root)

    ran: dict = {}
    stopped = restarting = False
    total, inp = 0, None
    for block, st, todo in plan:
        count = 0
        if todo:
            size = batch_size(block) if batch is None else int(batch)
            fn = None
            for start in range(0, len(todo), size):
                chunk = todo[start:start + size]
                if stop_requested(root):
                    stopped = True
                    break
                if restart and restart_due(total, peak_memory()):
                    restarting = True
                    break
                if fn is None:                           # the first replicate of the block in this process
                    if inp is None:
                        limit_threads()
                        inp = load_inputs()
                    fn = replicate_function(block, analyser(block, inp, root), say)
                got = store.run(st, chunk[-1] + 1, fn, shard=(i, n), batch=size, stop=before)
                count += got
                total += got
                if got < len(chunk) and stop_requested(root):
                    stopped = True
                    break
        ran[block.label] = count
        say(f"{block.label}: {count} replicates run, {n_stored(st, block.R)} of {block.R} stored")
        if stopped or restarting:
            break
    if stopped:
        say(_stop_line(root))
    elif restarting:
        say(f"restart due: {total} replicates run by this process, peak memory {peak_memory() / 2 ** 30:.2f} GiB "
            f"(a fresh process after {RESTART_REPLICATES} replicates or above {RESTART_PEAK_GB:g} GiB)")
    return Ran(ran, stopped, restarting)


def restart_process(say: Callable[[str], None] = _say) -> None:
    """Replace this process with a fresh one that runs the same command (``os.execv`` with the interpreter and
    the arguments of this process), which resumes from the stores.  The restarts of a command are counted in the
    environment and each one is said.  Does not return."""
    count = int(os.environ.get(RESTART_VAR, "0")) + 1
    os.environ[RESTART_VAR] = str(count)
    say(f"restart {count}: a fresh process takes the same command and resumes from the stores")
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])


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


def short(root, designs=None) -> pd.DataFrame:
    """The blocks of ``designs`` (None: every Tier 1 design) whose store does not hold their R replicates, one row
    per block (``SHORT_COLUMNS``: design, cell ('' outside the global test), label, stored, R): the list that
    ``tables.incomplete`` gives, read from the stores alone."""
    rows = []
    for b in blocks_of(D.designs(1) if designs is None else designs):
        stored = n_stored(records(root, b), b.R)
        if stored != b.R:
            rows.append({"design": b.design, "cell": b.cell or "", "label": b.label, "stored": stored, "R": b.R})
    return pd.DataFrame(rows, columns=SHORT_COLUMNS)


def incomplete_lines(lacking: pd.DataFrame) -> list[str]:
    """One line per design or cell short of its R."""
    return [f"incomplete: {row['label']} ({int(row['stored'])} of {int(row['R'])} replicates stored)"
            for row in lacking.to_dict("records")]


def rule_designs() -> list[D.Design]:
    """The designs whose records the three rules read (``design.rule_rows``): the global test (its six cells),
    mimic_B_plasma and fullmimic_B_plasma, in the order of the registry."""
    names = {row.design for row in D.rule_rows()}
    return [d for d in D.designs() if d.name in names]


def is_selection(designs) -> bool:
    """Whether ``designs`` is a selection: designs other than exactly the Tier 1 designs.  None (the default of
    the tables module) and the Tier 1 designs named one by one are no selection."""
    if designs is None:
        return False
    return {D.design(d).name for d in designs} != {d.name for d in D.designs(1)}


def check_selection(command: str, root, designs, out_dir=None) -> None:
    """Refuse (ValueError) what the command ``tables`` or ``rules`` must not do with a selection of designs
    (:func:`is_selection`); nothing without one.

    ``rules``: the rules read the switch tables of the designs of :func:`rule_designs` whatever is selected, so
    their outcomes are written from a call without a selection only.  ``tables``: the tables of a selection hold
    its rows only, so they need a folder of their own: ``out_dir`` must be given and be neither the tables folder
    of the root (:func:`tables_dir`) nor ``common.TABLES``, where the tables of every Tier 1 design lie and where
    the rules read them."""
    if not is_selection(designs):
        return
    if command == "rules":
        raise ValueError(SELECTION_RULES)
    shared = {tables_dir(root).resolve(), Path(common.TABLES).resolve()}
    if out_dir is None or Path(out_dir).resolve() in shared:
        raise ValueError(SELECTION_FOLDER)


class Ruled(NamedTuple):
    """What :func:`rules` did: ``outcomes`` (the results of the rules as ``rules.evaluate`` returns them; None
    when the outcomes file was not written) and ``missing`` (the Tier 1 designs and cells short of their R)."""
    outcomes: dict | None
    missing: pd.DataFrame


def rules(root, designs=None, out_dir=None, partial: bool = False, say: Callable[[str], None] = _say,
          lacking: pd.DataFrame | None = None) -> Ruled:
    """Rules 4 to 6 on the switch tables of the tables folder (:func:`tables_dir`):
    ``rules.evaluate(rules.read_tables(folder))``, written to ``sim_leadlag_switch_outcomes.csv`` in that folder,
    with one line per rule and its value.

    ``designs`` must not be a selection (:func:`check_selection`; ValueError).  The Tier 1 designs and cells short
    of their R are listed (:func:`short`; unless ``lacking`` passes the list already made and printed) and
    returned.  Whether the outcomes are written is judged on the designs that the rules read
    (:func:`rule_designs`), whatever else is stored: when one of them, or a cell of the global test, is short of
    its R, the rules are not evaluated and no file is written (an existing file stays as it is), unless
    ``partial``: then the file is written with the note 'written from an incomplete run: <n> designs or cells
    that the rules read are short of their replicates' in every row (``rules.write(results, path, note)``).  A
    design that no rule reads does not hold the outcomes back."""
    root = Path(root)
    store_root(root)
    check_selection("rules", root, designs)
    folder = tables_dir(root, out_dir)
    RU = module("rules")
    path = folder / f"{getattr(RU, 'OUTCOMES', OUTCOMES)}.csv"
    if lacking is None:
        lacking = short(root)
        for line in incomplete_lines(lacking):
            say(line)
    read = {d.name for d in rule_designs()}
    n = int(lacking["design"].isin(read).sum())
    if n and not partial:
        say(f"not written: {path} ({n} designs or cells that the rules read are short of their replicates; "
            "--partial writes it with a note in every row)")
        return Ruled(None, lacking)
    results = RU.evaluate(RU.read_tables(folder))
    note = PARTIAL_NOTE.format(n=n) if n else None
    if note:
        RU.write(results, path, note=note)
    else:
        RU.write(results, path)
    for key, res in results.items():
        name = f"entry {key}" if isinstance(key, int) else str(key)
        setting = f"{res.app_key} = " if getattr(res, "app_key", "") else ""
        say(f"{name} ({res.rule}): {setting}{res.value} ({res.outcome})")
    say(f"written: {path}" + (f" ({note})" if note else ""))
    return Ruled(results, lacking)


class Made(NamedTuple):
    """What :func:`tables` did: ``tables`` (the paths of the CSV files written: the tables of the tables module
    and the copy of the in-degree report), ``missing`` (the designs and cells short of their R, as
    ``tables.incomplete`` lists them) and ``outcomes`` (the results of the rules; None when the outcomes file was
    not written)."""
    tables: list
    missing: pd.DataFrame
    outcomes: dict | None


def tables(root, designs=None, out_dir=None, partial: bool = False, say: Callable[[str], None] = _say) -> Made:
    """Build the summary tables (``tables.build(root, designs)``; ``designs`` None: the default of that module,
    every Tier 1 design), list the designs and cells short of their R (``tables.incomplete``), write the tables
    into the tables folder (``tables.write_tables``; :func:`tables_dir`), copy the in-degree report of the global
    test beside them (:func:`copy_indegree`; when the global test is among the designs), then evaluate the rules
    on them (:func:`rules`).

    The tables module summarises a design from the replicates that are stored and writes every table, one
    without a row with its header only.  Without a selection the outcomes of the rules are written when the
    designs that the rules read are complete, or with ``partial`` (then with a note in every row).  With a
    selection of designs (:func:`is_selection`) the tables hold the rows of the selection only: ``out_dir`` must
    then name a folder other than the tables folder of the root (:func:`check_selection`; ValueError), and no
    outcome of a rule is written.  ``<design>.timing.csv`` is written beside the records of every complete store
    (``sim.run_rules`` (ii))."""
    root = Path(root)
    store_root(root)
    selected = is_selection(designs)
    check_selection("tables", root, designs, out_dir)
    if not selected:
        designs = None
    folder = tables_dir(root, out_dir)
    T = module("tables")
    names = None if designs is None else [D.design(d).name for d in designs]
    built = T.build(root, names)
    lacking = T.incomplete(built)
    for line in incomplete_lines(lacking):
        say(line)
    written = [Path(p) for p in T.write_tables(root, folder, names, built=built)]
    if names is None or M10 in names:
        written += [path for path in (copy_indegree(root, folder, say),) if path is not None]
    for path in written:
        say(f"written: {path}")
    for b in blocks_of(D.designs(1) if designs is None else designs):
        st = records(root, b)
        if n_stored(st, b.R) == b.R:
            st.write_timing()
    if selected:
        say(f"no outcome of a rule is written from a selection of designs ({len(names)} designs)")
        return Made(written, lacking, None)
    return Made(written, lacking, rules(root, None, folder, partial, say, lacking).outcomes)


# ----------------------------------------------------------------------------
# Status and timing
# ----------------------------------------------------------------------------


def status(root, designs) -> pd.DataFrame:
    """One row per design, and per cell of the global test (``STATUS_COLUMNS``), in the order in which they run:
    ``tier``, ``design``, ``cell`` ('' outside the global test), ``R`` (replicates planned), ``stored``
    (replicates r < R in its store), ``missing`` (R - stored) and ``params`` ('yes' when the parameter file of
    the design exists, else 'no')."""
    root = Path(root)
    rows = []
    for b in blocks_of(run_order(designs)):
        stored = n_stored(records(root, b), b.R)
        rows.append({"tier": b.tier, "design": b.design, "cell": b.cell or "", "R": b.R, "stored": stored,
                     "missing": b.R - stored, "params": "yes" if has_params(root, b.design) else "no"})
    return pd.DataFrame(rows, columns=STATUS_COLUMNS)


def status_lines(root, designs) -> list[str]:
    """The report of the command ``status``: the table of :func:`status` and its sums."""
    table = status(root, designs)
    return [show(table), "", f"{int(table['stored'].sum())} of {int(table['R'].sum())} replicates stored in "
                             f"{len(table)} stores; {int((table['missing'] == 0).sum())} stores complete"]


class Timing(NamedTuple):
    """The recorded cost of a set of designs (:func:`timing`).

    ``blocks``: one row per design and per cell of the global test (``BLOCK_COLUMNS``): the replicates stored,
    their summed wall seconds (``replicate_s``) and mean, the largest peak memory of the process after a replicate
    (``peak_gb``, GiB), ``hours`` (the wall seconds in process-hours), the replicates still to run and their
    projected process-hours (missing where no store of the same kind of design and tier holds a replicate).
    ``designs``: one row per design (``DESIGN_COLUMNS``) with the seconds of its calibration (missing without a
    parameter file) and ``hours`` = replicates plus calibration.  ``tier1_seconds``: the recorded cost of the Tier 1
    designs given, in seconds; ``tier1_to_run_h``: their projected process-hours still to run (NaN where a
    projection is missing); ``tier1_complete``: every Tier 1 design given has its R replicates."""
    blocks: pd.DataFrame
    designs: pd.DataFrame
    tier1_seconds: float
    tier1_to_run_h: float
    tier1_complete: bool


def timing(root, designs) -> Timing:
    """The recorded wall time of ``designs``: per store and per design (:class:`Timing`), in the order in which
    they run.

    Sources: the wall seconds and the peak memory that the record store keeps for each replicate, and the seconds
    of the building of each parameter file, from the record beside it.  One process-hour is 3,600 wall seconds of
    one process.  The replicates still to run of a store are projected at the mean wall time of its stored
    replicates, those of a store without a stored replicate at the mean of the stored replicates of the stores of
    the same kind of design and tier (the other cells of the global test, the other one-factor designs, the other
    mimic design; missing where there is none)."""
    root, designs = Path(root), run_order(designs)
    rows = []
    for b in blocks_of(designs):
        t = records(root, b).timing()
        t = t[t["replicate"].to_numpy(dtype=float) < b.R]
        wall, peak = t["wall_seconds"].to_numpy(dtype=float), t["peak_rss"].to_numpy(dtype=float)
        timed = int(np.isfinite(wall).sum())
        replicate_s = float(np.nansum(wall))
        rows.append({"tier": b.tier, "design": b.design, "cell": b.cell or "", "R": b.R, "stored": int(wall.size),
                     "replicate_s": replicate_s, "s_per_replicate": replicate_s / timed if timed else math.nan,
                     "peak_gb": float(np.nanmax(peak)) / 2 ** 30 if np.isfinite(peak).any() else math.nan,
                     "hours": replicate_s / 3600.0, "to_run": b.R - int(wall.size), "timed": timed,
                     "kind": D.design(b.design).kind})
    table = pd.DataFrame(rows, columns=BLOCK_COLUMNS[:-1] + ["timed", "kind"])
    kind_mean = {key: (g["replicate_s"].sum() / g["timed"].sum() if g["timed"].sum() else math.nan)
                 for key, g in table.groupby(["kind", "tier"], sort=False)}
    like = pd.Series([kind_mean[key] for key in zip(table["kind"], table["tier"])], index=table.index, dtype=float)
    own = table["s_per_replicate"].fillna(like)
    table["to_run_h"] = np.array([0.0 if k == 0 else k * s / 3600.0 for k, s in zip(table["to_run"], own)],
                                 dtype=float)
    per_design = []
    for d in designs:
        g = table[table["design"] == d.name]
        cal = calibration_seconds(calibration_record(root, d)) if has_params(root, d) else math.nan
        per_design.append({"tier": d.tier, "design": d.name, "R": int(g["R"].sum()), "stored": int(g["stored"].sum()),
                           "replicate_h": g["replicate_s"].sum() / 3600.0, "calibration_s": cal,
                           "hours": (g["replicate_s"].sum() + (0.0 if math.isnan(cal) else cal)) / 3600.0,
                           "to_run": int(g["to_run"].sum()), "to_run_h": g["to_run_h"].sum(skipna=False)})
    summary = pd.DataFrame(per_design, columns=DESIGN_COLUMNS)
    one = summary[summary["tier"] == 1]
    return Timing(table[BLOCK_COLUMNS], summary, float(one["hours"].sum() * 3600.0),
                  float(one["to_run_h"].sum(skipna=False)) if len(one) else 0.0,
                  bool(len(one)) and bool((one["to_run"] == 0).all()))


def show(frame: pd.DataFrame) -> str:
    """A table of :func:`status` or :func:`timing` as text; a missing value is '-'."""
    return frame.to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-")


def timing_lines(t: Timing) -> list[str]:
    """The report of :func:`timing` as lines: the table of the stores, the table of the designs, then the Tier 1
    cost (recorded, and with the projection of the replicates still to run) next to the figure of the plan.  The
    figure is printed for comparison: nothing is gated or reduced by it."""
    one = t.designs[t.designs["tier"] == 1]
    recorded = t.tier1_seconds / 3600.0
    calibration = float(one["calibration_s"].sum()) / 3600.0
    ahead = "-" if math.isnan(t.tier1_to_run_h) else f"{t.tier1_to_run_h:.2f}"
    total = "-" if math.isnan(t.tier1_to_run_h) else f"{recorded + t.tier1_to_run_h:.2f}"
    return [show(t.blocks), "", show(t.designs), "",
            f"Tier 1 recorded cost: {recorded:.2f} process-hours (replicates {float(one['replicate_h'].sum()):.2f}, "
            f"calibration {calibration:.2f}) in {len(one)} of the {len(D.designs(1))} Tier 1 designs; replicates "
            f"still to run, projected: {ahead}; recorded plus projected: {total}; figure of the plan: "
            f"{BUDGET_HOURS:g} CPU-h (no gate, no reduction)",
            "Tier 1 is complete" if t.tier1_complete else
            "Tier 1 is not complete (replicates are missing): the recorded cost is a lower bound"]
