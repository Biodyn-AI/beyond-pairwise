"""Tests of the command line of the C4 simulation (``sagmb.sim.assoc.run`` and ``__main__``).

Everything runs under ``tmp_path`` on made-up inputs (``inputs.synthetic``) and a grid cut down to four cells: a
tiny run through the real replicate module, and stand-ins for the analysis of a replicate, for the tables module
and for the rules module where only the control flow of a command is tested.
"""
from __future__ import annotations

import inspect
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from sagmb import common
from sagmb.sim import store
from sagmb.sim.assoc import __main__ as M
from sagmb.sim.assoc import design as D
from sagmb.sim.assoc import inputs as INP
from sagmb.sim.assoc import replicate as RP
from sagmb.sim.assoc import run as X

GIB = 2 ** 30
SYN = INP.synthetic(seed=3, n_tf=30, n_target=90, n_edges=320)
POINT = "arm=A,rho=0.3,rel_x=0.25,rel_y=0.25,omega=0.3"       # R = 500, no bootstrap
POINT_D = "arm=D,rho=0,rel_x=0.5,rel_y=0.5"                   # R = 500, no bootstrap
BOOT = "arm=C,rho=0.2,rel_x=0.5,rel_y=0.5"                    # R = 500, bootstrap
BOOT_H = "arm=H,rho=0.2,rel=0.5"                              # R = 500, bootstrap, two pairs
TINY = (BOOT, POINT, POINT_D, BOOT_H)
ORDER = [POINT, POINT_D, BOOT, BOOT_H]                        # the grid order, cells without the bootstrap first
_CAL: list = []
_CALIBRATE = RP.calibrate                                     # the function itself: the fixture replaces it


def small_calibration(inp=SYN):
    """The calibration of the made-up inputs with a few calibration replicates, computed once."""
    if not _CAL:
        _CAL.append(_CALIBRATE(inp, h_level_reps=4, h_cell_reps=3, h_truth_draws=6))
    return _CAL[0]


def cells(*ids) -> list[D.Cell]:
    by = {c.cell_id: c for c in D.cells(dict(SYN.e4_sizes), SYN.J_main)}
    return [by[i] for i in (ids or ORDER)]


def cli(root, *args) -> int:
    return M.main([args[0], "--root", str(root), *args[1:]])


def stub_row(r: int) -> list[dict]:
    return [{"replicate": r, "method": "P", "unit": "", "status": "ok" if r % 5 else "no finite rhohat"}]


def plant(root, cell_id: str, reps, wall: float = 2.0) -> None:
    reps = list(reps)
    X.records(root, cells(cell_id)[0]).write(reps, [row for r in reps for row in stub_row(r)],
                                             {r: (wall, GIB) for r in reps})


@pytest.fixture(autouse=True)
def scratch(monkeypatch, tmp_path):
    """An idle machine, the table of the structure under ``tmp_path``, made-up inputs in place of the design
    files, a grid of four cells, a short calibration and no thread cap."""
    seen = SimpleNamespace(calibrated=0)
    monkeypatch.setattr(common, "machine_status", lambda *a, **k: {"ok": True, "load1": 1.0, "free_gb": 32.0})
    monkeypatch.setattr(common, "TABLES", tmp_path / "committed")
    monkeypatch.setattr(INP, "table_path", lambda: tmp_path / "committed" / INP.TABLE_NAME)
    monkeypatch.setattr(INP, "load", lambda: SYN)
    monkeypatch.setattr(X, "grid", lambda sizes, J: tuple(c for c in D.cells(dict(sizes), int(J))
                                                           if c.cell_id in TINY))
    monkeypatch.setattr(X, "limit_threads", lambda: None)

    def calibrate(inp):
        seen.calibrated += 1
        return small_calibration(inp)

    monkeypatch.setattr(RP, "calibrate", calibrate)
    return seen


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "sim" / "assoc"


@pytest.fixture
def ready(root):
    """The table of the structure and the calibration are stored."""
    assert cli(root, "inputs") == 0
    RP.write_calibration(small_calibration(), root)
    return root


@pytest.fixture
def stubbed(monkeypatch):
    """A stand-in for the analysis of a replicate; ``at(cell id, r)`` is called inside it."""
    seen = SimpleNamespace(analysed=[], at=None)

    def analyse(context, r):
        seen.analysed.append((context.cell.cell_id, r))
        if seen.at is not None:
            seen.at(context.cell.cell_id, r)
        return stub_row(r)

    monkeypatch.setattr(RP, "analyse", analyse)
    return seen


# ----------------------------------------------------------------------------
# Arguments, order, folders
# ----------------------------------------------------------------------------


def test_wrong_arguments_end_with_status_2(ready, tmp_path, capsys):
    root = ready
    for args in (("run", "--shard", "2/2"), ("run", "--shard", "x"), ("run", "--limit", "0"), ("run", "--arm", "Z"),
                 ("run", "--cell", "arm=A,rho=0.7"), ("status", "--cell", "nothing"), ("rules", "--arm", "A"),
                 ("calibrate", "--arm", "A"), ("tables", "--cell", POINT),
                 ("tables", "--arm", "A", "--out-dir", str(root / "tables")),
                 ("tables", "--arm", "A", "--out-dir", str(tmp_path / "committed")), ("nothing",)):
        with pytest.raises(SystemExit) as stop:
            cli(root, *args)
        assert stop.value.code == 2, args
    with pytest.raises(SystemExit) as stop:
        M.main(["status", "--root", str(tmp_path / "elsewhere")])       # the root is a folder named assoc
    assert stop.value.code == 2 and "named 'assoc'" in capsys.readouterr().err
    assert M.ARMS == D.ARMS and (M.STOPPED, M.INCOMPLETE) == (3, 4)
    assert M.CAPPED == ("calibrate", "run", "tables", "rules")
    a = M.parser().parse_args(["run", "--shard", "1/3", "--limit", "7", "--batch", "4", "--arm", "A", "H",
                               "--cell", BOOT, "--force-busy"])
    assert (a.shard, a.limit, a.batch, a.arm, a.cell, a.force_busy) == ((1, 3), 7, 4, ["A", "H"], [BOOT], True)


def test_the_commands_that_compute_start_again_with_the_thread_caps(monkeypatch):
    started: list = []
    monkeypatch.setattr(os, "execve", lambda path, argv, env: started.append((path, list(argv), env)))
    for v in common.THREAD_VARS:
        monkeypatch.setenv(v, "3")
    M.thread_caps()
    assert started == []                                            # every variable is set: nothing to do
    monkeypatch.delenv("NUMBA_NUM_THREADS")
    M.thread_caps()
    path, argv, env = started[0]
    assert (path, argv) == (sys.executable, [sys.executable, *sys.orig_argv[1:]])
    assert env["NUMBA_NUM_THREADS"] == "2" and env["OMP_NUM_THREADS"] == "3"       # a variable that is set is kept


def test_cells_run_without_the_bootstrap_first_and_selections_are_unions(monkeypatch, root, tmp_path):
    monkeypatch.undo()                                              # the whole grid of the design
    sizes = {5: 9399, 8: 9390, 12: 8655, 16: 5119}
    grid = X.grid(sizes, 5)
    order = X.run_order(grid)
    n_point = sum(not c.boot for c in grid)
    assert len(grid) == 129 and n_point == 67 and not any(c.boot for c in order[:n_point])
    assert all(c.boot for c in order[n_point:]) and [c for c in order if c.boot] == [c for c in grid if c.boot]
    assert {X.batch_size(c) for c in grid if not c.boot} == {100}
    assert {c.arm: X.batch_size(c) for c in grid if c.boot} == {"A": 20, "B": 10, "C": 20, "E": 20, "F": 20, "G": 20,
                                                                "H": 10}
    picked = X.select(grid, ["H"], [POINT])
    assert [c.cell_id for c in picked] == [POINT] + [c.cell_id for c in grid if c.arm == "H"]
    assert X.select(grid) == list(grid) and X.is_selection(picked, grid) and not X.is_selection(grid, grid)
    with pytest.raises(ValueError, match="arm=Z"):
        X.select(grid, None, ["arm=Z"])
    table = INP.rows(SYN)
    assert X.grid_sizes(table) == (dict(SYN.e4_sizes), SYN.J_main)
    assert X.cells_of_table(table) == X.cells_of_inputs(SYN) == RP.cells_of(SYN)
    assert X.records(root, grid[0]).path == root / f"{grid[0].cell_id}.parquet"
    assert X.tables_dir(root) == root / "tables" and X.tables_dir(root, tmp_path / "t") == tmp_path / "t"
    assert X.tables_dir(X.default_root()) == Path(common.TABLES) and X.default_root().name == "assoc"
    with pytest.raises(ValueError):
        X.store_root(tmp_path / "leadlag")


def test_inputs_writes_the_table_and_check_compares_it_with_a_fresh_build(root, capsys):
    assert cli(root, "inputs", "--check") == 1 and "give the command 'inputs' first" in capsys.readouterr().err
    assert cli(root, "status") == 1                                 # no table of the structure yet
    assert cli(root, "inputs") == 0
    path = INP.table_path()
    assert path.exists() and f"written: {path}" in capsys.readouterr().out
    assert cli(root, "inputs", "--check") == 0 and "the same as a fresh build" in capsys.readouterr().out
    table = INP.read_table(path)
    table.loc[table["quantity"] == "kish_donors", "value"] = "3.5"
    table.to_csv(path, index=False, lineterminator="\n")
    assert cli(root, "inputs", "--check") == 1
    out = capsys.readouterr().out
    assert "differs: ('kish_donors'" in out and "1 differences" in out


# ----------------------------------------------------------------------------
# Calibration and replicates
# ----------------------------------------------------------------------------


def test_a_tiny_run_through_the_real_modules(root, scratch, capsys):
    assert cli(root, "inputs") == 0
    assert cli(root, "run", "--limit", "3", "--force-busy") == 1               # no calibration yet
    assert "give the command 'calibrate' first" in capsys.readouterr().err
    assert cli(root, "calibrate") == 0 and scratch.calibrated == 1
    path_json, path_csv = RP.calibration_paths(root)
    out = capsys.readouterr().out
    assert path_json.exists() and path_csv.exists() and f"written: {path_json}" in out
    assert "0 did not reach their target" in out and X.calibration_seconds(root) >= 0
    assert cli(root, "calibrate") == 0 and scratch.calibrated == 1 and "kept:" in capsys.readouterr().out
    assert cli(root, "calibrate", "--redo", "--force-busy") == 0 and scratch.calibrated == 2
    assert RP.read_calibration(root) == small_calibration()
    capsys.readouterr()

    assert cli(root, "run", "--limit", "3", "--batch", "2", "--shard", "0/2") == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    progress = [x for x in lines if " replicates " in x and " to " in x]
    assert [x.split(": ")[0] for x in progress] == ORDER             # one part file per cell, in the run order
    assert all(re.fullmatch(r".+: replicates 0 to 2 \(2\) in \d+\.\d s", x) for x in progress)
    assert f"{POINT}: 2 replicates run, 2 of 500 stored" in lines and lines[-1] == "8 replicates run in 4 cells"
    assert "rhohat" not in out and "truth" not in out
    assert all(X.records(root, c).done() == {0, 2} for c in cells())
    assert cli(root, "run", "--limit", "3", "--shard", "1/2", "--cell", BOOT, POINT) == 0
    assert "2 replicates run in 2 cells" in capsys.readouterr().out
    assert X.records(root, cells(BOOT)[0]).done() == {0, 1, 2} and X.records(root, cells(BOOT_H)[0]).done() == {0, 2}
    assert cli(root, "run", "--limit", "3", "--arm", "A", "C") == 0             # nothing left for these cells
    assert "0 replicates run in 2 cells" in capsys.readouterr().out

    # the stored rows are those of the replicate module, whatever the shard and the order
    context = RP.prepare(BOOT, SYN, small_calibration())
    back = RP.typed(X.records(root, context.cell).read())
    direct = RP.typed(RP.analyse(context, 1))
    got = back[back["replicate"] == 1].reset_index(drop=True)
    assert list(got["method"]) == sorted(direct["method"]) and set(RP.COLUMNS) <= set(back.columns)
    for method in ("P", "N1"):
        a, b = got[got["method"] == method].iloc[0], direct[direct["method"] == method].iloc[0]
        assert a["rhohat"] == b["rhohat"] and a["z_lo95"] == b["z_lo95"] and a["covered"] == b["covered"]
    assert int(got.loc[got["method"] == "P", "B"].iloc[0]) == 500
    assert len(X.records(root, cells(BOOT_H)[0]).read()) == 2 * 6

    assert cli(root, "status") == 0
    out = capsys.readouterr().out
    table, words = X.status(root, cells())
    assert list(table["cell_id"]) == ORDER and list(table["stored"]) == [3, 2, 3, 2]
    assert list(table["missing"]) == [497, 498, 497, 498] and list(table["rows"]) == [18, 10, 15, 12]
    assert int(table["rows_not_ok"].sum()) == 0 and set(words["status"]) == {"ok"}
    assert dict(zip(words["arm"], words["rows"])) == {"A": 18, "D": 10, "C": 15, "H": 12}
    assert "10 of 2000 replicates stored in 4 cells; 0 cells complete; 0 of 55 rows with a status other than 'ok'" \
        in out and "calibration: stored" in out and "rhohat" not in out
    assert cli(root, "status", "--arm", "H") == 0 and POINT not in capsys.readouterr().out

    assert cli(root, "timing") == 0
    out = capsys.readouterr().out
    t = X.timing(root, cells())
    assert list(t.arms["arm"]) == ["A", "C", "D", "H"] and list(t.arms["stored"]) == [3, 3, 2, 2]
    assert t.seconds > 0 and t.to_run_h > 0 and t.calibration_s >= 0 and (t.cells["peak_gb"] > 0).all()
    assert t.arms["hours"].sum() == pytest.approx(t.seconds / 3600.0)
    assert "process-hours in 10 of 2000 replicates (4 cells)" in out and "recorded plus projected" in out


def test_a_stop_file_or_an_interrupt_ends_the_run_and_the_next_run_resumes(ready, stubbed, capsys):
    root = ready
    stop = root / X.STOP_FILE
    stop.write_text("")
    assert cli(root, "run", "--limit", "4", "--force-busy") == M.STOPPED and stubbed.analysed == []
    assert cli(root, "calibrate", "--redo") == M.STOPPED
    assert f"stopped: the file {stop} exists" in capsys.readouterr().out
    stop.unlink()
    stubbed.at = lambda cell_id, r: stop.write_text("") if (cell_id, r) == (POINT, 1) else None
    assert cli(root, "run", "--limit", "4", "--batch", "4") == M.STOPPED       # the file appears inside a batch
    assert stubbed.analysed == [(POINT, 0), (POINT, 1)] and X.records(root, cells(POINT)[0]).done() == {0, 1}
    assert f"{POINT}: replicates 0 to 1 (2) in" in capsys.readouterr().out
    stop.unlink()
    stubbed.at = lambda cell_id, r: stop.write_text("") if (cell_id, r) == (POINT_D, 1) else None
    assert cli(root, "run", "--limit", "4", "--batch", "2") == M.STOPPED       # ... and between two part files
    assert stubbed.analysed[2:] == [(POINT, 2), (POINT, 3), (POINT_D, 0), (POINT_D, 1)]
    stop.unlink()

    def interrupt(cell_id, r):
        if (cell_id, r) == (BOOT, 1):
            raise KeyboardInterrupt

    stubbed.at = interrupt
    assert cli(root, "run", "--limit", "4", "--batch", "4") == 130
    assert "interrupted" in capsys.readouterr().err
    assert X.records(root, cells(POINT_D)[0]).done() == {0, 1, 2, 3} and X.records(root, cells(BOOT)[0]).done() == {0}
    stubbed.at = None
    assert cli(root, "run", "--limit", "4") == 0
    assert all(X.records(root, c).done() == {0, 1, 2, 3} for c in cells())
    assert sorted(stubbed.analysed).count((BOOT, 1)) == 2 and len(set(stubbed.analysed)) == 16
    assert "7 replicates run in 4 cells" in capsys.readouterr().out
    assert cli(root, "status") == 0                                # the status words are counted, nothing else
    out = capsys.readouterr().out
    assert "4 of 16 rows with a status other than 'ok'" in out and "no finite rhohat" in out


def test_the_machine_is_looked_at_before_every_part_file(ready, stubbed, monkeypatch):
    root = ready
    looks, sleeps = [], []

    def machine(*a, **k):
        looks.append(len(stubbed.analysed))
        busy = len(looks) in (1, 2, 4)
        return {"ok": not busy, "load1": 9.5 if busy else 1.0, "free_gb": 32.0}

    monkeypatch.setattr(common, "machine_status", machine)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    assert cli(root, "run", "--limit", "4", "--batch", "2", "--cell", POINT) == 0
    assert looks == [0, 0, 0, 2, 2] and sleeps == [X.POLL_SECONDS] * 3      # waits before part 1 and before part 2
    looks.clear()
    assert cli(root, "run", "--limit", "6", "--batch", "2", "--cell", POINT, "--force-busy") == 0 and looks == []
    monkeypatch.setattr(common, "machine_status", lambda *a, **k: {"ok": False, "load1": 20.0, "free_gb": 1.0})
    (root / X.STOP_FILE).write_text("")                             # a STOP file ends the wait
    assert cli(root, "run", "--limit", "8", "--cell", POINT) == M.STOPPED


# ----------------------------------------------------------------------------
# Tables and rules (stand-ins for the two modules)
# ----------------------------------------------------------------------------


def companion_of(cells_) -> pd.DataFrame:
    """A companion table with one row per replicate of every bootstrapped row of the cells."""
    return pd.DataFrame([{"cell_id": c.cell_id, "pair": pair, "method": m, "replicate": r}
                         for c in cells_ for m, pair in D.boot_rows(c) for r in range(c.R)],
                        columns=["cell_id", "pair", "method", "replicate"])


N_COMPANION = 500 + 2 * 500                     # the rows of BOOT (one row per replicate) and BOOT_H (two pairs)


def stand_ins(monkeypatch):
    """Stand-ins for the tables module and the rules module of the package; returns the record of their calls."""
    seen = SimpleNamespace(built=[], evaluated=[], sizes=[])

    def build(root, cells_, sizes):
        seen.built.append([c.cell_id for c in cells_])
        seen.sizes.append(sizes)
        return {X.REPLICATES: companion_of(cells_), "sim_assoc_metrics": pd.DataFrame({"quantity": ["x"]})}

    def write_tables(root, out_dir=None, cells_=None, *, built=None):
        folder = common.ensure_dir(Path(out_dir))
        paths = []
        for name, table in built.items():
            paths.append(folder / f"{name}.csv")
            table.to_csv(paths[-1], index=False)
        return paths

    def evaluate(replicates, sizes):
        seen.evaluated.append((len(replicates), sizes))
        return {10: SimpleNamespace(rule="assoc.reliability_floor_rule", values={"assoc_reliability_floor": 0.25},
                                    outcomes={"assoc_reliability_floor": ("evaluated", "")})}

    def write(results, path, note=None):
        Path(path).write_text(f"{sorted(results)}\n")
        return Path(path)

    def read_tables(directory):
        path = Path(directory) / f"{X.REPLICATES}.csv"
        return {X.REPLICATES: pd.read_csv(path)} if path.exists() else {}

    modules = {"tables": SimpleNamespace(build=build, write_tables=write_tables),
               "rules": SimpleNamespace(sizes_from_table=lambda table: ("sizes", len(table)), evaluate=evaluate,
                                        switch_inputs=lambda replicates: pd.DataFrame({"R": [len(replicates)]}),
                                        write=write, read_tables=read_tables)}
    monkeypatch.setattr(X, "module", modules.__getitem__)
    return seen


def test_tables_wait_for_every_cell_and_partial_withholds_the_outcomes(ready, tmp_path, monkeypatch, capsys):
    root = ready
    seen = stand_ins(monkeypatch)
    folder = root / "tables"
    names = lambda d: sorted(p.name for p in Path(d).glob("*.csv"))            # noqa: E731
    assert cli(root, "tables") == M.INCOMPLETE and cli(root, "tables", "--partial") == 0
    assert cli(root, "rules") == M.INCOMPLETE and not folder.exists() and seen.built == []
    out = capsys.readouterr().out
    assert f"incomplete: {POINT} (0 of 500 replicates stored)" in out and "no cell holds its replicates" in out
    for cell_id in (POINT, BOOT, BOOT_H):
        plant(root, cell_id, range(500))
    plant(root, POINT_D, range(499))

    assert cli(root, "tables") == M.INCOMPLETE and not folder.exists() and seen.built == []
    assert "1 of 4 cells are short of their replicates" in capsys.readouterr().out
    assert cli(root, "tables", "--partial") == 0
    assert seen.built == [[POINT, BOOT, BOOT_H]] and seen.sizes[0][0] == "sizes" and seen.evaluated == []
    assert names(folder) == ["sim_assoc_metrics.csv", "sim_assoc_replicates.csv", "sim_assoc_switch_inputs.csv"]
    out = capsys.readouterr().out
    assert f"withheld: {folder / 'sim_assoc_switch_outcomes.csv'}" in out and "2 tables written; 1 cells" in out
    assert (root / f"{POINT}.timing.csv").exists() and not (root / f"{POINT_D}.timing.csv").exists()

    # a selection of cells: a folder of its own, and no rule file
    other = tmp_path / "selection"
    assert cli(root, "tables", "--arm", "C", "H", "--out-dir", str(other)) == 0
    assert seen.built[-1] == [BOOT, BOOT_H] and names(other) == ["sim_assoc_metrics.csv", "sim_assoc_replicates.csv"]
    assert "no rule file is written from a selection of cells (2 of 4 cells)" in capsys.readouterr().out
    assert cli(root, "tables", "--cell", POINT_D, "--out-dir", str(other)) == M.INCOMPLETE

    # the complete run: the tables, the switch inputs and the outcomes of the rules
    plant(root, POINT_D, [499])
    assert cli(root, "tables") == 0
    assert seen.built[-1] == ORDER or sorted(seen.built[-1]) == sorted(ORDER)
    assert seen.evaluated == [(N_COMPANION, seen.sizes[0])]
    assert names(folder) == ["sim_assoc_metrics.csv", "sim_assoc_replicates.csv", "sim_assoc_switch_inputs.csv",
                             "sim_assoc_switch_outcomes.csv"]
    out = capsys.readouterr().out
    assert "entry 10 (assoc.reliability_floor_rule): assoc_reliability_floor = 0.25 (evaluated)" in out
    assert f"written: {folder / 'sim_assoc_switch_outcomes.csv'}" in out and "2 tables written; 0 cells" in out
    assert not (tmp_path / "committed" / "sim_assoc_metrics.csv").exists()      # a trial root keeps to itself

    # the rules alone read the companion table of the tables folder
    (folder / "sim_assoc_switch_outcomes.csv").unlink()
    assert cli(root, "rules") == 0 and seen.evaluated[-1] == (N_COMPANION, seen.sizes[0])
    assert (folder / "sim_assoc_switch_outcomes.csv").exists()
    assert cli(root, "rules", "--out-dir", str(tmp_path / "empty")) == 1
    assert "give the command 'tables' first" in capsys.readouterr().err

    # a companion table written before the last cells were complete is refused, and nothing is written
    complete = pd.read_csv(folder / "sim_assoc_replicates.csv", keep_default_na=False)
    stale = complete[(complete["cell_id"] != BOOT_H) | (complete["replicate"] < 499)]
    stale.to_csv(folder / "sim_assoc_replicates.csv", index=False)
    for name in ("sim_assoc_switch_outcomes.csv", "sim_assoc_switch_inputs.csv"):
        (folder / name).unlink()
    capsys.readouterr()
    assert cli(root, "rules") == 1 and len(seen.evaluated) == 2
    captured = capsys.readouterr()
    assert "does not hold every cell with the bootstrap at its R (2 bootstrapped rows incomplete)" in captured.err
    assert f"companion table: {BOOT_H}:CL (P) holds 499 rows, not the replicates 0 to 499" in captured.out
    assert not any((folder / f"sim_assoc_switch_{name}.csv").exists() for name in ("outcomes", "inputs"))
    # the command 'tables' refuses in the same way when the table it wrote back lacks rows
    monkeypatch.setattr(X, "companion_gaps", lambda companion, cells_: ["companion table: one row short"])
    assert cli(root, "tables") == 1 and len(seen.evaluated) == 2
    assert not (folder / "sim_assoc_switch_outcomes.csv").exists()


def test_companion_gaps_need_exactly_the_replicates_0_to_r_minus_1():
    boot, boot_h = cells(BOOT, BOOT_H)
    full = companion_of([boot, boot_h])
    assert X.companion_gaps(full, [boot, boot_h]) == [] and X.companion_gaps(full.iloc[::-1], [boot_h]) == []
    with_nan_pair = full.assign(pair=full["pair"].where(full["pair"] != "", None))   # an empty pair read as NaN
    assert X.companion_gaps(with_nan_pair, [boot]) == []
    twice = pd.concat([full, full.iloc[:1]])                                           # a replicate twice
    shifted = full.assign(replicate=full["replicate"] + (full["cell_id"] == BOOT))     # replicates 1 to 500
    assert X.companion_gaps(twice, [boot]) == [f"companion table: {BOOT} (P) holds 501 rows, not the replicates 0 "
                                               "to 499"]
    assert len(X.companion_gaps(shifted, [boot, boot_h])) == 1
    assert X.companion_gaps(full[full["pair"] != "LM"], [boot_h]) == [
        f"companion table: {BOOT_H}:LM (P) holds 0 rows, not the replicates 0 to 499"]
    assert X.companion_gaps(full.iloc[:0], [cells(POINT)[0]]) == []                    # no bootstrapped row


def test_the_rules_module_offers_what_the_commands_call():
    """The names and arguments of the rules module that ``run.tables`` and ``run.rules`` rely on."""
    RU = pytest.importorskip("sagmb.sim.assoc.rules")
    assert (RU.REPLICATES, RU.SWITCH_INPUTS, RU.OUTCOMES) == (X.REPLICATES, X.SWITCH_INPUTS, X.OUTCOMES)
    sizes = RU.sizes_from_table(INP.rows(SYN))
    assert {J: int(n) for J, n in sizes.e4.items()} == dict(SYN.e4_sizes) and sizes.J_main == SYN.J_main
    assert list(inspect.signature(RU.evaluate).parameters)[:2] == ["replicates", "sizes"]
    assert list(inspect.signature(RU.write).parameters)[:2] == ["results", "path"]
    assert callable(RU.switch_inputs) and callable(RU.read_tables)


def test_the_tables_module_offers_what_the_commands_call():
    """The same for the tables module (skipped while it is not there)."""
    T = pytest.importorskip("sagmb.sim.assoc.tables")
    assert list(inspect.signature(T.build).parameters)[:3] == ["root", "cells", "sizes"]
    assert list(inspect.signature(T.write_tables).parameters)[:3] == ["root", "out_dir", "cells"]
    assert "built" in inspect.signature(T.write_tables).parameters
