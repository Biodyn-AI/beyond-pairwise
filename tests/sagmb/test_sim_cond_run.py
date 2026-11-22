"""Tests of the command line of the C1 simulation study (``sagmb.sim.cond.run``, ``python -m sagmb.sim.cond``).

Everything is written under ``tmp_path``.  The modules of S4a, S4b, S5 and S6 and the rules module are replaced by
small stand-ins; the cell-level path runs once on a hand-made calibration with a few replicates of three tiny cells.

* ``run``: ``--limit`` stores the planned replicates and a second call adds nothing; two shards cover every
  replicate once; an interrupted run resumes; step 3 needs J* and passes it on; unreachable cells are listed;
  the progress lines hold counts only; the machine is waited for;
* ``calibrate``: the truths are stored once, a full-donor S3 cell before its half-donor cell;
* ``status``, ``timing``: counts and projections against the stores; ``tables``: the complete cells are written,
  the others named, the rows of a special module passed on; ``jstar``: the value of the rule, complete cells only;
* the selection of cells and the arguments.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_cond_run.py``
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sagmb import common
from sagmb.sim import store
from sagmb.sim.cond import __main__ as M
from sagmb.sim.cond import calibrate as C
from sagmb.sim.cond import design as D
from sagmb.sim.cond import generator as G
from sagmb.sim.cond import replicate as R
from sagmb.sim.cond import run as X
from sagmb.sim.cond import tables as T
from sagmb.sim.cond import truth as TR

VALUES = C.Values(S=3000.0, sd_lib=0.4, sd_eta=0.25, d=(0.5, 0.45), R=(0.45, 0.4),
                  pairs={"median": (0.5, 0.45), "low": (0.25, 0.2), "high": (0.7, 0.65)}, depth=(9000.0, 2000.0),
                  sd_lib_range=(0.8, 0.3), beta=((3.0, 2.5), (17.0, 29.0)), run_shares=(0.52, 0.6, 0.75, 0.9))
TINY = C.Sizes(tau_donors=10, tau_cells=300, run_cells=150, truth_donors=6, truth_donors_max=6, truth_cells=300)
S0_RUNG = "J=4,nbar=50,tau=0,rho0=0,pair=low"
S0_CHECK = "J=5,nbar=50,tau=0,rho0=0,pair=low"
S3_HALF = "arm=half,delta_1=0.15,J=8,nbar=200,tau=0.05"
S3_FULL = "arm=full,delta_1=0.15,J=8,nbar=200,tau=0.05"


def small(cell, n: int):
    """The cell with ``n`` replicates in every row: same label, same roles."""
    return dataclasses.replace(cell, R=n, rows=tuple(dataclasses.replace(x, n=min(n, x.n)) for x in cell.rows))


def contrasts(n: int, reject=()) -> list[dict]:
    """Hand-written records of the scale-O contrast of state 1, one per replicate."""
    return [{"replicate": r, "method": "M2-O", "unit": "state 1", "scale": "O", "analysis": "",
             "status": store.DECIDED, "decision": int(r in reject), "p_value": 0.01 if r in reject else 0.5,
             "testable": 1} for r in range(n)]


def stand_in(monkeypatch, scenario: str, context=None) -> SimpleNamespace:
    """Put a stand-in for the module of a special scenario in place; returns the record of its calls."""
    calls = SimpleNamespace(prepare=[], replicate=[], tables=[], stop_at=None, context=context or {"of": scenario})

    def prepare(calibration, root, j_star=None):
        calls.prepare.append((calibration, Path(root), j_star))
        return calls.context

    def replicate(cell, r, context):
        assert context is calls.context and cell.scenario == scenario
        calls.replicate.append((cell.cell_id, r))
        if (cell.cell_id, r) == calls.stop_at:
            raise KeyboardInterrupt
        return contrasts(r + 1)[-1:]

    def tables(cells, root, context):
        calls.tables.append([c.cell_id for c in cells])
        rows = [{"scenario": scenario, "cell_id": c.cell_id, "method": "M2-O", "R": c.R} for c in cells]
        count = {"entry": 3, "rule": D.FDR_CLAIM, "cell_id": cells[0].cell_id, "role": "named", "R": cells[0].R}
        return {D.TABLES[scenario]: pd.DataFrame(rows), "switch_inputs": pd.DataFrame([count])}

    monkeypatch.setitem(sys.modules, f"sagmb.sim.cond.{scenario}",
                        SimpleNamespace(prepare=prepare, replicate=replicate, tables=tables))
    return calls


@pytest.fixture(autouse=True)
def idle(monkeypatch):
    """The tests do not depend on the load of the machine."""
    monkeypatch.setattr(common, "machine_status", lambda *a, **k: {"ok": True, "load1": 1.0, "free_gb": 32.0})


@pytest.fixture
def root(tmp_path) -> Path:
    """An output root with a hand-made calibration table of one row."""
    out = tmp_path / "sim" / "cond"
    X.write_calibration(C.Calibration([C.row("S", 3000.0, "stated")]), out)
    return out


def cli(root, *args) -> int:
    return M.main([args[0], "--root", str(root), *args[1:]])


def same(a: C.Calibration, b: C.Calibration) -> bool:
    """Two calibration tables hold the same rows, in any order."""
    return a.rows.sort_values("quantity", ignore_index=True).equals(b.rows.sort_values("quantity", ignore_index=True))


# ----------------------------------------------------------------------------- run
def test_limit_stores_the_planned_replicates_and_a_second_call_adds_nothing(root, monkeypatch, capsys):
    calls = stand_in(monkeypatch, "s4a")
    assert cli(root, "run", "--step", "1", "--scenario", "s4a", "--limit", "3") == 0
    a, b = D.cells("s4a")
    assert calls.replicate == [(c, r) for c in "AB" for r in range(3)]
    assert [X.records(root, c).done() for c in (a, b)] == [{0, 1, 2}] * 2
    assert (root / "s4a" / "A.parquet").is_dir()                 # root/<scenario>/<cell id>.parquet
    (calibration, where, j_star), = calls.prepare                # once per process, without a J* in step 1
    assert calibration["S"] == 3000.0 and where == root and j_star is None
    assert "6 replicates run in 2 cells; 0 cells unreachable" in capsys.readouterr().out
    assert cli(root, "run", "--step", "1", "--scenario", "s4a", "--limit", "3") == 0
    assert len(calls.replicate) == 6 and len(calls.prepare) == 1       # nothing to do: not even prepared
    got = X.records(root, a).read()
    assert got["replicate"].tolist() == [0, 1, 2] and got["decision"].tolist() == [0, 0, 0]
    assert cli(root, "run", "--step", "1", "--cells", "A", "--limit", "5", "--batch", "1") == 0
    assert calls.replicate[6:] == [("A", 3), ("A", 4)] and X.records(root, b).done() == {0, 1, 2}


def test_two_shards_cover_every_replicate_once(root, monkeypatch):
    calls = stand_in(monkeypatch, "s4a")
    cells = [small(c, 7) for c in D.cells("s4a")]
    first = X.run(root, cells, shard=(0, 2), batch=2)
    assert calls.replicate == [(c, r) for c in "AB" for r in (0, 2, 4, 6)]
    assert first.replicates == {c.stem: 4 for c in cells} and X.records(root, cells[0]).done() == {0, 2, 4, 6}
    second = X.run(root, cells, shard=(1, 2), batch=2)
    assert calls.replicate[8:] == [(c, r) for c in "AB" for r in (1, 3, 5)]
    assert second.replicates == {c.stem: 3 for c in cells}
    for c in cells:
        st = X.records(root, c)
        assert st.done() == set(range(7)) and st.read()["replicate"].tolist() == list(range(7))
        assert len({p.name for p in st.parts()}) == 4               # two parts per shard, no name in common
    assert sum(X.run(root, cells, shard=(i, 2)).replicates[cells[0].stem] for i in (0, 1)) == 0
    assert len(calls.replicate) == 14 and len(calls.prepare) == 2   # one prepare per process with work to do


def test_an_interrupted_run_resumes(root, monkeypatch, capsys):
    calls = stand_in(monkeypatch, "s4a")
    calls.stop_at = ("A", 5)
    assert cli(root, "run", "--step", "1", "--scenario", "s4a", "--limit", "8", "--batch", "2") == 130
    a, b = D.cells("s4a")
    assert X.records(root, a).done() == {0, 1, 2, 3, 4} and X.records(root, b).done() == set()
    assert "interrupted" in capsys.readouterr().err
    calls.stop_at = None
    assert cli(root, "run", "--step", "1", "--scenario", "s4a", "--limit", "8", "--batch", "2") == 0
    assert calls.replicate[6:] == [("A", 5), ("A", 6), ("A", 7)] + [("B", r) for r in range(8)]
    assert X.records(root, a).read()["replicate"].tolist() == list(range(8))


def test_step_3_needs_j_star_and_passes_it_to_the_special_modules(root, monkeypatch, capsys):
    s4b, s5 = stand_in(monkeypatch, "s4b"), stand_in(monkeypatch, "s5")
    assert cli(root, "run", "--step", "3", "--limit", "1") == 1
    assert "jstar" in capsys.readouterr().err and not s4b.prepare and not (root / "s4b").exists()
    (root / X.J_STAR).write_text(json.dumps({"j_star": 8}))
    assert cli(root, "run", "--step", "3", "--limit", "1") == 0
    assert [c[2] for c in s4b.prepare + s5.prepare] == [8, 8]
    assert s4b.replicate == [(t, 0) for t in ("T0", "T1", "T2", "T3")]
    assert s5.replicate == [(f"arm={arm}", 0) for arm in ("null", "alt", "lung")]
    assert (root / "arm=null.parquet").is_dir() and (root / "s4b" / "T2.parquet").is_dir()


def test_progress_lines_hold_the_cell_and_counts_only(root, monkeypatch):
    stand_in(monkeypatch, "s4a")
    cells = [small(c, 5) for c in D.cells("s4a")]
    lines: list[str] = []
    X.run(root, cells, shard=(0, 2), limit=4, say=lines.append)
    X.run(root, cells, say=lines.append)
    assert len(lines) == 4
    counts = []
    for line, cell in zip(lines, cells * 2):
        assert line.startswith(cell.stem + ": ")
        m = re.fullmatch(r"(\d+) replicates run, (\d+) of (\d+) stored", line[len(cell.stem) + 2:])
        counts.append(tuple(int(x) for x in m.groups()))
    assert counts == [(2, 2, 5)] * 2 + [(3, 5, 5)] * 2


def test_unreachable_cells_are_not_run_and_a_missing_truth_stops(root, monkeypatch):
    calls = stand_in(monkeypatch, "s4a")
    s3 = small(D.cell("s3", S3_FULL), 2)
    cal = X.read_calibration(root).add([C.row(f"reach.{C.cell_key(s3)}.unreachable", 1, "stated"),
                                        C.row("reach.s4a.B.unreachable", 1, "stated"),
                                        C.row("reach.s4a.A.unreachable", 0, "stated")])
    X.write_calibration(cal, root)
    cells = [s3] + [small(c, 2) for c in D.cells("s4a")]
    lines: list[str] = []
    done = X.run(root, cells, say=lines.append)
    assert done.unreachable == [s3.stem, "sim.cond.s4a.B"] and done.replicates == {"sim.cond.s4a.A": 2}
    assert calls.replicate == [("A", 0), ("A", 1)] and lines[-2:] == [f"{s}: unreachable, not run" for s in
                                                                      done.unreachable]
    state = X.status(root, cells).set_index("scenario")
    assert state.loc["s3", ["cells", "unreachable", "not_started", "replicates_planned"]].tolist() == [1, 1, 0, 0]
    assert state.loc["s4a", ["complete", "unreachable", "replicates_done", "replicates_planned"]].tolist() == \
        [1, 1, 2, 2]
    other = small(D.cell("s3", S3_HALF), 2)                      # reachable, and its truth is not stored
    with pytest.raises(X.Stop, match="truths of 1 S3 cells are not stored"):
        X.run(root, [other])


def test_rows_and_unreachable_cells_of_a_context_and_the_truths_of_step_3(root, monkeypatch, capsys):
    rows = [C.row("truth.s4a.B.delta_1=0.15.beta", 0.61, "stated"), C.row("truth.s4a.B.mu_null", math.nan, "stated")]
    calls = stand_in(monkeypatch, "s4a", SimpleNamespace(rows=rows, unreachable=("B",)))
    cells = [small(c, 2) for c in D.cells("s4a")]
    lines: list[str] = []
    cal = X.calibrate(root, cells, only_truths=True, say=lines.append)       # S4a is prepared; its rows are stored
    assert lines[-2:] == ["truths: 0 of 0 stored", "s4a: prepared, 2 rows for the calibration table"]
    stored = X.read_calibration(root)
    assert stored["truth.s4a.B.delta_1=0.15.beta"] == 0.61 and math.isnan(stored["truth.s4a.B.mu_null"])
    assert same(stored, cal) and len(stored.rows) == 3
    stamp = X.calibration_file(root).stat().st_mtime_ns
    done = X.run(root, cells, say=lines.append)
    assert done.unreachable == [cells[1].stem] and calls.replicate == [("A", 0), ("A", 1)]
    assert lines[-1] == "sim.cond.s4a.B: unreachable, not run"
    assert X.calibration_file(root).stat().st_mtime_ns == stamp               # nothing new: not written again
    X.write_calibration(stored.add([C.row("of.another.process", 1.0, "stated")]), root)
    _, merged = X.prepared("s4a", C.Calibration([C.row("S", 3000.0, "stated")]), root)     # a table read earlier
    assert merged["of.another.process"] == 1.0 and merged["truth.s4a.B.delta_1=0.15.beta"] == 0.61
    # step 3: S4b and S5 are prepared at J*, once, before their replicates
    s4b, s5 = stand_in(monkeypatch, "s4b"), stand_in(monkeypatch, "s5", SimpleNamespace(rows=[C.row("s5.x", 2, "")]))
    assert cli(root, "calibrate", "--step", "3") == 1 and "jstar" in capsys.readouterr().err and not s5.prepare
    (root / X.J_STAR).write_text(json.dumps({"j_star": 5}))
    assert cli(root, "calibrate", "--step", "3") == 0
    assert [c[2] for c in s4b.prepare + s5.prepare] == [5, 5] and X.read_calibration(root)["s5.x"] == 2.0


def test_the_machine_is_waited_for(root, monkeypatch):
    stand_in(monkeypatch, "s4a")
    states = iter([False, False, True, True])
    monkeypatch.setattr(common, "machine_status", lambda: {"ok": next(states), "load1": 9.5, "free_gb": 3.0})
    naps: list[float] = []
    monkeypatch.setattr(X.time, "sleep", naps.append)
    lines: list[str] = []
    X.run(root, [small(c, 1) for c in D.cells("s4a")], say=lines.append)
    assert naps == [X.POLL_SECONDS] * 2 and [x.startswith("machine busy") for x in lines] == [True, True, False, False]
    monkeypatch.setattr(common, "machine_status", lambda: 1 / 0)   # not looked at without work, or with wait=False
    X.run(root, [small(c, 1) for c in D.cells("s4a")])
    assert X.run(root, [small(c, 2) for c in D.cells("s4a")], wait=False).replicates["sim.cond.s4a.A"] == 1


# ----------------------------------------------------------------------------- the cell-level path, on tiny cells
@pytest.fixture(scope="module")
def study(tmp_path_factory):
    """Step 0 on small design values with tiny sizes, and the truths of three tiny cells (one without a truth)."""
    root = tmp_path_factory.mktemp("study") / "sim" / "cond"
    cells = [small(D.cell("s0", S0_RUNG), 3), small(D.cell("s3", S3_HALF), 2),
             small(D.cell("dvar", "n=100,pair=median,rho=0.3"), 2)]
    lines: list[str] = []
    cal = X.calibrate(root, cells, values=VALUES, sizes=TINY, wait=False, say=lines.append)
    return SimpleNamespace(root=root, cells=cells, calibration=cal, lines=lines)


def test_calibrate_stores_each_truth_once_and_a_full_donor_cell_first(study, monkeypatch):
    cal, full = study.calibration, D.cell("s3", S3_FULL)
    assert study.lines[1:] == ["truths: 0 of 3 stored"] + [f"truth {i} of 3 stored: {stem}" for i, stem in enumerate(
        (study.cells[0].stem, full.stem, study.cells[1].stem), 1)]         # the full-donor cell is added, first
    assert X.truth_order(study.cells[::-1] + [full]) == [full, study.cells[1], study.cells[0]]     # no D-var truth
    assert cal["sigma.TF"] > 0 and f"taucal.{C.tau_id(0.05, 0.3, 'median')}.tau_lat" in cal      # step 0 ran
    half, effect = TR.from_rows(study.cells[1], cal), TR.from_rows(full, cal).latent["Delta"]
    assert half.latent["Delta"] == effect and half.latent["trials"] == 0
    assert TR.from_rows(study.cells[0], cal).how["O"] == "construction" and TR.from_rows(study.cells[2], cal) is None
    assert X.read_calibration(study.root).rows.equals(cal.rows)            # what was written is what is returned
    calls: list[str] = []
    real = TR.truth
    monkeypatch.setattr(TR, "truth", lambda cell, *a, **k: calls.append(cell.stem) or real(cell, *a, **k))
    again = X.calibrate(study.root, study.cells, values=VALUES, sizes=TINY, say=lambda _: None)
    assert calls == [] and again.rows.equals(cal.rows)                     # resumed: nothing is computed again
    redone = X.calibrate(study.root, study.cells[1:2], sizes=TINY, only_truths=True, redo=True, say=lambda _: None)
    assert calls[0] == study.cells[1].stem and set(calls) <= {study.cells[1].stem, full.stem}
    assert same(redone, cal)                                               # the same streams: the same truth
    with pytest.raises(X.Stop, match="no calibration table"):
        X.calibrate(study.root.parent / "other" / "cond", only_truths=True)


def test_cells_run_from_their_streams_and_tables_name_the_incomplete_cell(study, tmp_path, monkeypatch):
    root, cells, cal = study.root, study.cells, study.calibration
    X.run(root, cells, shard=(1, 2), wait=False, say=lambda _: None)
    state = X.status(root, cells)
    assert state["started"].tolist() == [1, 1, 1] and state["replicates_done"].tolist() == [1, 1, 1]
    X.run(root, cells[:2], wait=False, say=lambda _: None)                  # the D-var cell stays at 1 of 2
    s0 = cells[0]
    got = X.records(root, s0).read()
    direct = store.records(R.analyse(s0, 2, G.draw(s0, 2, C.params(s0, cal))))
    direct = direct.sort_values(["method", "unit"], kind="stable", ignore_index=True)
    stored = got[got["replicate"] == 2].reset_index(drop=True)
    assert stored[["method", "unit", "status"]].equals(direct[["method", "unit", "status"]])
    np.testing.assert_array_equal(stored["estimate"].to_numpy(float), direct["estimate"].to_numpy(float))
    calls = stand_in(monkeypatch, "s4a")
    a, b = (small(c, 2) for c in D.cells("s4a"))
    X.records(root, a).write(range(2), contrasts(2))
    X.records(root, b).write(range(1), contrasts(1))
    lines: list[str] = []
    made = X.tables(root, cells + [a, b], tmp_path / "tables", say=lines.append)
    assert made.left_out == [(cells[2].stem, 1, 2, X.INCOMPLETE), (b.stem, 1, 2, X.INCOMPLETE)]
    assert lines[-2:] == [f"left out: {c.stem} (replicates not complete; 1 of 2 replicates stored)"
                          for c in (cells[2], b)]
    assert sorted(made.tables) == ["sim_cond_calibration", "sim_cond_power", "sim_cond_size",
                                   "sim_cond_switch_inputs"]
    size = pd.read_csv(made.tables["sim_cond_size"])
    assert set(size["cell_id"]) == {S0_RUNG} and (size["R"].dropna() == 3).all()
    power = pd.read_csv(made.tables["sim_cond_power"])               # S3 by the tables module, S4a by its own
    assert power["scenario"].tolist() == ["s3"] * 6 + ["s4a"] and power["cell_id"].iloc[-1] == "A"
    assert calls.tables == [["A"]] and calls.prepare[0][2] is None
    switch = pd.read_csv(made.tables["sim_cond_switch_inputs"])
    assert switch[["entry", "role", "R"]].values.tolist() == [[1, "rung", 3], [3, "named", 2]]
    assert same(C.read(made.tables["sim_cond_calibration"]), cal)
    assert pd.read_csv(root / "s0" / f"{S0_RUNG}.timing.csv")["replicate"].tolist() == [0, 1, 2]
    assert not (root / "dvar" / "n=100,pair=median,rho=0.3.timing.csv").exists()
    # step 3: the count rows of the complete cells of step 1 are written again, before those of the special module
    stand_in(monkeypatch, "s4b")
    (root / X.J_STAR).write_text(json.dumps({"j_star": 12}))
    t0 = small(D.cell("s4b", "T0"), 1)
    X.records(root, t0).write(range(1), contrasts(1))
    later = X.tables(root, [t0], tmp_path / "tables3", earlier=cells, say=lambda _: None)
    switch = pd.read_csv(later.tables["sim_cond_switch_inputs"])
    assert switch[["entry", "cell_id"]].values.tolist() == [[1, S0_RUNG], [3, "T0"]] and not later.left_out
    assert sorted(later.tables) == ["sim_cond_calibration", "sim_cond_fdr", "sim_cond_switch_inputs"]
    X.tables(root, cells[:1], tmp_path / "tables3", say=lines.append)      # step 1 again, after step 3
    assert "give 'tables --step 3' again" in lines[-1]
    assert pd.read_csv(later.tables["sim_cond_switch_inputs"])["entry"].tolist() == [1]


# ----------------------------------------------------------------------------- status, timing
def test_status_and_timing_count_the_stores(root, monkeypatch):
    stand_in(monkeypatch, "s4a"), stand_in(monkeypatch, "s6")
    a, b = (small(c, 4) for c in D.cells("s4a"))
    six = [small(c, 5) for c in D.cells("s6")[:2]]
    X.run(root, [a, six[0]], say=lambda _: None)
    X.run(root, [b], limit=1, say=lambda _: None)
    state = X.status(root, [a, b] + six)
    assert state.columns.tolist() == ["step", "scenario", "cells", "complete", "started", "not_started",
                                      "unreachable", "replicates_done", "replicates_planned", "wall_s_per_replicate"]
    assert state.iloc[:, :9].values.tolist() == [[1, "s4a", 2, 1, 1, 0, 0, 5, 8], [1, "s6", 2, 1, 0, 1, 0, 5, 10]]
    wall = {c.stem: X.records(root, c).timing()["wall_seconds"].to_numpy() for c in (a, b, six[0])}
    assert state["wall_s_per_replicate"].tolist() == pytest.approx(
        [np.concatenate([wall[a.stem], wall[b.stem]]).mean(), wall[six[0].stem].mean()])
    cost = X.timing(root, [a, b] + six).set_index("scenario")
    assert cost.index.tolist() == ["s4a", "s6", "all"]
    assert cost["replicates_to_run"].tolist() == [3, 5, 8] and cost["replicates_planned"].tolist() == [8, 10, 18]
    # a started cell at its own mean, a cell without a timing at the mean of its scenario; 3,600 s per CPU-hour
    assert cost.loc["s4a", "cpu_h_to_run"] == pytest.approx(3 * wall[b.stem].mean() / 3600)
    assert cost.loc["s6", "cpu_h_to_run"] == pytest.approx(5 * wall[six[0].stem].mean() / 3600)
    assert cost.loc["all", "cpu_h_done"] == pytest.approx(sum(w.sum() for w in wall.values()) / 3600)
    assert cost.loc["all", "cpu_h_to_run"] == pytest.approx(cost["cpu_h_to_run"].iloc[:2].sum())
    none = X.timing(root, [small(D.cell("s6", D.cells("s6")[2].cell_id), 5)])
    assert math.isnan(none["cpu_h_to_run"].iloc[-1]) and none["cpu_h_done"].tolist() == [0.0, 0.0]
    assert "s6" in X.show(state) and cli(root, "status", "--step", "3") == 0 and cli(root, "timing") == 0


# ----------------------------------------------------------------------------- jstar
def test_jstar_writes_the_value_of_the_rule_and_needs_complete_cells(root, monkeypatch, capsys):
    cells = [small(D.cell("s0", S0_RUNG), 4), small(D.cell("s0", S0_CHECK), 4)]
    seen: list[pd.DataFrame] = []
    result = SimpleNamespace(value=np.int64(8), outcome="evaluated", detail={"rungs": {4: False, 8: True}},
                             rows=pd.DataFrame({"clause": ["rung J = 4"], "upper": [np.nan], "x": [1]}))
    monkeypatch.setitem(sys.modules, "sagmb.sim.cond.rules",
                        SimpleNamespace(j_min=lambda rows: seen.append(rows) or result))
    X.records(root, cells[0]).write(range(4), contrasts(4, reject=(1,)))
    X.records(root, cells[1]).write(range(3), contrasts(3))
    with pytest.raises(X.Stop, match="1 of the 2 S0 rule and check cells are not complete"):
        X.jstar(root, cells)
    assert not seen and not (root / X.J_STAR).exists()
    X.records(root, cells[1]).write([3], contrasts(4)[3:])
    out = X.jstar(root, cells, say=lambda _: None)
    assert out["j_star"] == 8 == X.read_j_star(root) and json.loads((root / X.J_STAR).read_text()) == out
    assert out["result"] == {"value": 8, "outcome": "evaluated", "detail": {"rungs": {"4": False, "8": True}},
                             "rows": [{"clause": "rung J = 4", "upper": None, "x": 1}]}
    rows, = seen                                                   # the count rows of entry 1, as the table stores them
    assert rows[["entry", "cell_id", "role", "candidate", "R", "n_decided", "n_events"]].values.tolist() == \
        [[1, S0_RUNG, "rung", 5, 4, 4, 1], [1, S0_CHECK, "check", 5, 4, 4, 0]]
    assert [x["cell_id"] for x in out["inputs"]] == [S0_RUNG, S0_CHECK] and out["cells"] == 2
    result.value = 7
    with pytest.raises(ValueError, match="one of"):
        X.jstar(root, cells)
    result.evaluated = False
    with pytest.raises(X.Stop, match="unevaluable"):
        X.jstar(root, cells)
    assert X.read_j_star(root) == 8                                # the file of the first call stays
    assert cli(root, "jstar") == 1 and "not complete" in capsys.readouterr().err    # the 150 cells of the design


def test_jstar_with_the_rules_module(root):
    rules = pytest.importorskip("sagmb.sim.cond.rules")
    cells = [small(c, 2) for c in D.rule_cells(D.J_MIN)]
    for c in cells:
        X.records(root, c).write(range(2), contrasts(2))
    with pytest.raises(X.Stop, match="unevaluable"):               # two cells are not the rule's cells
        X.jstar(root, cells[:2])
    out = X.jstar(root, cells, say=lambda _: None)                 # 0 events in 2 replicates: no rung can pass
    assert out["j_star"] == D.J_MIN_PROTECTED and out["cells"] == 150 and len(out["inputs"]) == 150
    assert getattr(rules.j_min(pd.DataFrame(out["inputs"])), "value") == out["j_star"]
    if "outcome" in out["result"]:
        assert out["result"]["outcome"] == "evaluated"             # every row that the rule reads was found


# ----------------------------------------------------------------------------- selection and arguments
def test_selection_of_cells():
    assert [len(X.select(s)) for s in (1, 3, None)] == [456, 7, 463] and X.select(1) == list(D.step_cells(1))
    assert [c.cell_id for c in X.select(1, ["s4a", "comp"])] == ["A", "B", "rho0=0", "rho0=0.3"]
    half = D.cell("s3", S3_HALF)
    for name in (S3_HALF, half.stem, C.cell_key(half)):
        assert X.select(1, ids=[name, "A"]) == [half, D.cell("s4a", "A")]          # in the order of the design
    assert X.select(None, ["s5"], ["arm=null"]) == [D.cell("s5", "arm=null")]
    for wrong, why in (((1, ["s9"]), "not a scenario: s9"), ((1, ["s4b"]), "not a scenario of step 1: s4b"),
                       ((3, None, ["A"]), "not a cell of the selection: A"), ((1, ["s0"], ["B"]), "not a cell")):
        with pytest.raises(ValueError, match=why):
            X.select(*wrong)
    assert X.TRUTHS == ("s0", "s1", "s2", "s2b", "s3", "s6", "comp", "run", "misspec")
    assert X.default_root() == common.OUT / "sim" / "cond" and X.store_root(X.default_root()) == common.OUT / "sim"


def test_arguments(root, tmp_path, monkeypatch, capsys):
    assert M.shard("1/2") == (1, 2)
    for wrong in ("2/2", "1", "a/b", "-1/2"):
        with pytest.raises(argparse.ArgumentTypeError):
            M.shard(wrong)
    for args in (("run", "--step", "1", "--shard", "2/2"), ("run", "--step", "2"), ("run", "--step", "1", "--limit",
                 "0"), ("run", "--step", "1", "--scenario", "s5"), ("timing", "--scenario", "nope")):
        with pytest.raises(SystemExit) as stop:
            cli(root, *args)
        assert stop.value.code == 2
    with pytest.raises(SystemExit):                                # the root is the folder <OUT>/sim/cond
        cli(tmp_path / "elsewhere", "status")
    capsys.readouterr()
    assert cli(tmp_path / "empty" / "cond", "run", "--step", "1", "--scenario", "s4a") == 1
    assert "no calibration table" in capsys.readouterr().err
    # thread caps: nothing happens when every variable is set; otherwise the command starts again with the caps
    started: list = []
    monkeypatch.setattr(M.os, "execve", lambda *a: started.append(a))
    for v in common.THREAD_VARS:
        monkeypatch.setenv(v, "3")
    M.thread_caps()
    assert not started
    monkeypatch.delenv("NUMBA_NUM_THREADS")
    M.thread_caps()
    (exe, argv, env), = started
    assert exe == argv[0] == sys.executable and env["OMP_NUM_THREADS"] == "3"
    assert env["NUMBA_NUM_THREADS"] == str(common.PRESPECIFIED["shared"]["threads_per_process"])


def test_plain_gives_json_types():
    @dataclasses.dataclass
    class Result:
        value: object
        rows: pd.DataFrame
        detail: dict

    frame = pd.DataFrame({"n": pd.array([1, None], dtype="Int64"), "rate": [0.5, np.nan], "cell": ["a", "b"]})
    got = X.plain(Result(np.int64(5), frame, {"rungs": {4: np.True_}, "labels": ("x",), "t": T.Written({}, [])}))
    assert got == {"value": 5, "rows": [{"n": 1, "rate": 0.5, "cell": "a"}, {"n": None, "rate": None, "cell": "b"}],
                   "detail": {"rungs": {"4": True}, "labels": ["x"], "t": {"tables": {}, "skipped": []}}}
    assert json.loads(json.dumps(got)) == got
