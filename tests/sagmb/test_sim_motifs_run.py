"""Tests of the command line of the C3 simulation study (``sagmb.sim.motifs.run``, ``python -m sagmb.sim.motifs``).

Everything is written under ``tmp_path``; no test uses the default output root, the committed inputs table or a
cell at its real size.  The cells are design cells with a few replicates (``dataclasses.replace``), the inputs are
made up (``inputs.synthetic`` in place of the reader), and ``replicate.analyse``, ``replicate.pilot``,
``truth.run_unit`` and the tables module are replaced by small stand-ins, except in one test that runs a tiny cell
through the real pilot and the real analysis on labels of this file.

* ``run``: two shards cover every replicate once and a second run does nothing; Tier 2 runs only when named; a
  STOP file or an interrupt ends the run and the next run resumes at the next index; ``--limit``; the machine is
  waited for before each batch; the progress lines hold the cell, the index and seconds only;
* ``pilot``: the outcome is required for a cell that has one, is stored as JSON and is not computed twice;
  ``ranks_of``;
* ``truth``: the k values collected from hand-written records against the planted ones (arm A with the k member
  and the S2 list, arm M per replicate); two shards cover each unit once, a large dataset in one process; its
  lines hold unit and cell names, counts of units and seconds only;
* ``tables`` calls the tables module, then writes the outcomes of the rules: from a complete run, and from an
  incomplete one (a cell short of its R, a truth not complete) only with ``--partial`` and a note, exit 4; the
  same for ``rules`` alone; the tables of a root other than the default one go to ``<root>/tables``;
* ``status`` (with the replicates without k values) and ``timing`` on hand-made stores (the Tier 1 sum and the
  Tier 2 condition just below and just above the bound); ``inputs --check``; the selection of cells and the
  arguments.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_motifs_run.py``
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sagmb import common
from sagmb.sim.motifs import __main__ as M
from sagmb.sim.motifs import design, replicate, truth
from sagmb.sim.motifs import inputs as inputs_mod
from sagmb.sim.motifs import run as X

SYN = inputs_mod.synthetic(1, n_tf=40, n_target=200)
REAL_READ, REAL_LABEL, REAL_PARTS = inputs_mod.read, design.dataset_label, design.parts
PREFIX = "test.sim_motifs_run."
K03 = replace(design.cell("M", "k03_none"), R=8)                   # per-rep truths on reps 0-4
PSI = replace(design.cell("PSI", "psi030"), name="t_psi", R=7)     # a pilot, no truth
CLO = replace(design.cell("CLO", "phi000"), name="t_clo", R=5)     # no pilot, no truth
A3 = replace(design.cell("A", "A3"), R=3)
A4 = replace(design.cell("A", "A4"), R=4)
O1 = replace(design.cell("O1", "k00_none"), name="t_o1", R=2)      # Tier 2
SMALL = [K03, PSI, CLO, A3, O1]
TINY = replace(design.cell("PSI", "psi030"), name="tiny_psi", n=300, n_tf=15, n_target=100, R=2)
OUTCOMES = "sim_motifs_switch_outcomes.csv"
TRUTH_COLUMNS = ["cell", "rep", "score", "k", "statistic", "datasets", "missing"]   # of tables.incomplete_truths


def rows_of(r: int, k_star: int = 3, k_member: int = 6, blocks=(("generate", 0.25), ("total", 1.5))) -> list[dict]:
    """Record rows of one replicate as the stand-in writes them: the dataset row, one other row, timing rows."""
    rows = [{"method": "dataset", "unit": "", "k_hat": 2, "k_ct": k_star, "k_star": k_star, "k_member": k_member,
             "ranks": "pit"}, {"method": "observed", "unit": "s1.kap100", "tri": 5}]
    rows += [{"method": "timing", "unit": block, "seconds": seconds} for block, seconds in blocks]
    return [{"replicate": r, "status": "decided", "design_row": "all", **row} for row in rows]


def stored(root, cell, ks=3, reps=None, wall=None, blocks=None) -> None:
    """Hand-made records of a cell: replicate r has k* = ``ks[r]`` (one value for all; None: its k values could
    not be computed) and the member min(2k*, 50); ``wall`` seconds per replicate; ``blocks(r)`` its timing rows."""
    reps = list(range(cell.R) if reps is None else reps)
    rows = []
    for r in reps:
        k = ks[r] if isinstance(ks, (list, dict)) else ks
        if k is None:
            rows.append({"replicate": r, "method": "dataset", "unit": "", "status": "failed: LinAlgError"})
        else:
            rows += rows_of(r, k, min(2 * k, 50), *(() if blocks is None else (blocks(r),)))
    X.records(root, cell).write(reps, rows, None if wall is None else {r: (wall, 10 ** 9) for r in reps})


def plant(root, cell, ranks: str = "exact", seconds: float = 1.0) -> None:
    """A pilot outcome written by hand."""
    X.write_json(X.pilot_file(root, cell), {"cell": cell.label, "ranks": ranks, "seconds": seconds})


def cli(root, *args) -> int:
    return M.main([args[0], "--root", str(root), *args[1:]])


@pytest.fixture(autouse=True)
def scratch(monkeypatch, tmp_path):
    """An idle machine, the inputs table under ``tmp_path`` and made-up inputs in place of the committed table."""
    monkeypatch.setattr(common, "machine_status", lambda *a, **k: {"ok": True, "load1": 1.0, "free_gb": 32.0})
    monkeypatch.setattr(inputs_mod, "table_path", lambda: tmp_path / "tables" / inputs_mod.TABLE_NAME)
    monkeypatch.setattr(inputs_mod, "read", lambda path=None: SYN if path is None else REAL_READ(path))


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "sim" / "motifs"


@pytest.fixture
def small_design(monkeypatch):
    """The command line selects among the small cells."""
    monkeypatch.setattr(design, "cells", lambda tier=None, arm=None: [c for c in SMALL if tier in (None, c.tier)
                                                                      and arm in (None, c.arm)])


@pytest.fixture
def calls(monkeypatch):
    """Stand-ins for the analysis of a replicate, the pilot and a truth unit; returns the record of their calls.
    ``at(cell, r)`` is called inside the analysis of a replicate; ``ranks`` is what the pilot chooses."""
    seen = SimpleNamespace(analyse=[], pilot=[], units=[], at=None, ranks="exact")

    def analyse(cell, r, inp, ranks):
        assert inp is SYN
        seen.analyse.append((cell.label, r, ranks))
        if seen.at is not None:
            seen.at(cell, r)
        return rows_of(r)

    def pilot(cell, inp):
        assert inp is SYN
        seen.pilot.append(cell.label)
        return {"cell": cell.label, "ranks": seen.ranks, "use_pit": seen.ranks == "pit",
                "rows": [{"K": np.int64(150), "mean": np.float64(0.001)}], "seconds": 1.5}

    def run_unit(unit, inp, where, ranks="pit", force=False):
        assert inp is SYN
        seen.units.append((unit.name, ranks))
        path = truth.unit_path(where, unit)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"tri": [1]}).to_parquet(path)

    monkeypatch.setattr(replicate, "analyse", analyse)
    monkeypatch.setattr(replicate, "pilot", pilot)
    monkeypatch.setattr(truth, "run_unit", run_unit)
    return seen


# ----------------------------------------------------------------------------- run
def test_two_shards_cover_every_replicate_once_and_a_second_run_does_nothing(root, calls, small_design, capsys):
    assert cli(root, "pilot") == 0                                  # Tier 1: not the O1 cell; CLO has no pilot
    assert calls.pilot == [c.label for c in (PSI, K03, A3)]
    order = ((CLO, "pit"), (PSI, "exact"), (K03, "exact"), (A3, "exact"))      # the cheap arms first
    assert cli(root, "run", "--shard", "0/2") == 0
    first = [(c.label, r, ranks) for c, ranks in order for r in range(0, c.R, 2)]
    assert calls.analyse == first
    assert X.records(root, PSI).done() == {0, 2, 4, 6} and not X.records(root, O1).done()
    assert cli(root, "run", "--shard", "1/2") == 0
    assert calls.analyse[len(first):] == [(c.label, r, ranks) for c, ranks in order for r in range(1, c.R, 2)]
    for c in (CLO, PSI, K03, A3):
        st = X.records(root, c)
        assert st.done() == set(range(c.R)) and sorted(set(st.read()["replicate"])) == list(range(c.R))
    # a part per replicate in arm A, a part per batch of ten elsewhere: one per shard here
    assert len(X.records(root, A3).parts()) == 3 and len(X.records(root, PSI).parts()) == 2
    assert (root / "A" / "A3.parquet").is_dir() and (root / "PSI" / "t_psi.parquet").is_dir()
    n = len(calls.analyse)
    capsys.readouterr()
    assert [cli(root, "run", *more) for more in (("--shard", "0/2"), ("--shard", "1/2"), ())] == [0, 0, 0]
    assert len(calls.analyse) == n and capsys.readouterr().out.count("0 replicates run in 4 cells") == 3
    # Tier 2 runs only when it is named, after its own pilot
    assert cli(root, "run", "--tier", "2") == 1 and "give the command 'pilot' first" in capsys.readouterr().err
    assert cli(root, "pilot", "--arm", "O1") == 0 and cli(root, "run", "--cell", "O1.t_o1") == 0
    assert X.records(root, O1).done() == {0, 1} and calls.pilot[-1] == O1.label


def test_a_stop_file_or_an_interrupt_ends_the_run_and_the_next_run_resumes(root, calls, small_design, capsys):
    plant(root, PSI)
    calls.at = lambda cell, r: (root / X.STOP_FILE).touch() if (cell.name, r) == ("t_psi", 2) else None
    assert cli(root, "run", "--arm", "CLO", "PSI", "--batch", "2") == M.STOPPED
    assert X.records(root, CLO).done() == set(range(5)) and X.records(root, PSI).done() == {0, 1, 2}
    assert "stopped: the file" in capsys.readouterr().out            # the replicate under way was finished and kept
    n = len(calls.analyse)
    assert cli(root, "run", "--arm", "CLO", "PSI") == M.STOPPED and len(calls.analyse) == n
    (root / X.STOP_FILE).unlink()

    def interrupt(cell, r):
        if (cell.name, r) == ("t_psi", 5):
            raise KeyboardInterrupt
    calls.at = interrupt
    assert cli(root, "run", "--arm", "CLO", "PSI", "--batch", "2") == 130
    assert calls.analyse[n:] == [(PSI.label, r, "exact") for r in (3, 4, 5)]      # resumed at the next index
    assert X.records(root, PSI).done() == {0, 1, 2, 3, 4} and "interrupted" in capsys.readouterr().err
    calls.at = None
    assert cli(root, "run", "--arm", "CLO", "PSI") == 0
    assert calls.analyse[n + 3:] == [(PSI.label, r, "exact") for r in (5, 6)]
    assert X.records(root, PSI).read()["replicate"].drop_duplicates().tolist() == list(range(7))


def test_limit_runs_only_the_first_replicate_indices(root, calls):
    plant(root, PSI), plant(root, A3, "pit")
    done = X.run(root, [A3, PSI], limit=2, say=lambda _: None)
    assert done == X.Ran({PSI.label: 2, A3.label: 2}, False) and list(done.replicates) == [PSI.label, A3.label]
    assert calls.analyse == [(PSI.label, 0, "exact"), (PSI.label, 1, "exact"), (A3.label, 0, "pit"),
                             (A3.label, 1, "pit")]
    assert X.run(root, [PSI], shard=(1, 2), limit=5, say=lambda _: None).replicates == {PSI.label: 1}
    assert calls.analyse[4:] == [(PSI.label, 3, "exact")]                 # 1 is stored, 5 is not below the limit
    X.run(root, [PSI, A3], limit=50, say=lambda _: None)                  # never a replicate r >= R
    assert [r for _, r, _ in calls.analyse[5:]] == [2, 4, 5, 6, 2]
    assert X.records(root, PSI).done() == set(range(7)) and X.records(root, A3).done() == set(range(3))


def test_the_machine_is_waited_for_before_each_batch_and_the_lines_hold_no_result(root, calls, monkeypatch):
    plant(root, PSI)
    states = iter([False, True, True, True])
    monkeypatch.setattr(common, "machine_status", lambda: {"ok": next(states), "load1": 9.5, "free_gb": 3.0})
    naps: list[float] = []
    monkeypatch.setattr(X.time, "sleep", naps.append)
    lines: list[str] = []
    X.run(root, [replace(PSI, R=5)], batch=2, say=lines.append)           # three batches: three looks, one busy
    assert naps == [X.POLL_SECONDS] and lines[0].startswith("machine busy") and next(states, None) is None
    for line, r in zip(lines[1:6], range(5)):
        assert re.fullmatch(rf"{re.escape(PSI.label)} rep {r}: \d+\.\d s", line)
    assert lines[6:] == [f"{PSI.label}: 5 replicates run, 5 of 5 stored"]
    monkeypatch.setattr(common, "machine_status", lambda: 1 / 0)          # not looked at without work, or wait=False
    X.run(root, [replace(PSI, R=5)], say=lines.append)
    assert X.run(root, [PSI], wait=False, say=lines.append).replicates == {PSI.label: 2}
    assert lines[-1] == f"{PSI.label}: 2 replicates run, 7 of 7 stored"


# ----------------------------------------------------------------------------- pilot
def test_the_pilot_outcome_is_required_and_is_not_computed_twice(root, calls, small_design, capsys):
    with pytest.raises(X.Stop, match="no pilot outcome"):
        X.ranks_of(root, PSI)
    assert X.ranks_of(root, CLO) == "pit"                           # no N4 replicates: no pilot, the value is unused
    with pytest.raises(X.Stop, match="1 cells with replicates to run have no pilot outcome"):
        X.run(root, [CLO, PSI])
    assert calls.analyse == [] and not X.records(root, CLO).done()  # nothing runs, also not the cell without a pilot
    assert cli(root, "run", "--arm", "PSI") == 1 and "give the command 'pilot' first" in capsys.readouterr().err
    lines: list[str] = []
    assert X.pilot(root, [A3, CLO, PSI], say=lines.append) == X.Piloted([PSI.label, A3.label], False)
    assert calls.pilot == [PSI.label, A3.label]
    assert lines == [f"{CLO.label}: no N4 replicates, no pilot", f"{PSI.label}: pilot stored, 1.5 s",
                     f"{A3.label}: pilot stored, 1.5 s"]
    assert X.pilot_file(root, PSI) == root / "pilot" / "PSI_t_psi.json"
    assert json.loads(X.pilot_file(root, PSI).read_text()) == X.pilot_outcome(root, PSI) == {
        "cell": PSI.label, "ranks": "exact", "use_pit": False, "rows": [{"K": 150, "mean": 0.001}], "seconds": 1.5}
    assert sorted(p.name for p in (root / "pilot").iterdir()) == ["A_A3.json", "PSI_t_psi.json"]
    calls.ranks = "pit"                                             # a stored outcome is kept
    assert X.pilot(root, [A3, CLO, PSI], say=lines.append).cells == [] and len(calls.pilot) == 2
    assert lines[-2:] == [f"{c.label}: pilot outcome stored" for c in (PSI, A3)]
    assert X.ranks_of(root, PSI) == "exact" == X.ranks_of(root, A3)
    X.run(root, [PSI], limit=1, say=lambda _: None)
    assert calls.analyse == [(PSI.label, 0, "exact")]               # the replicates take what the pilot chose
    X.write_json(X.pilot_file(root, PSI), {"ranks": "midranks"})
    with pytest.raises(ValueError, match="ranks is one of"):
        X.ranks_of(root, PSI)
    (root / X.STOP_FILE).touch()
    assert cli(root, "pilot", "--tier", "2") == M.STOPPED and len(calls.pilot) == 2


# ----------------------------------------------------------------------------- truth
def test_the_k_values_of_the_truths_are_those_of_the_stored_replicates(root):
    a1, a2 = replace(design.cell("A", "A1"), R=44), replace(design.cell("A", "A2"), R=6)
    # A1: k* 9 on reps 0-19, 10 on 20-39 and 11 on 40-43 (outside the k member and S2); rep 5 without k values
    stored(root, a1, [None if r == 5 else 9 if r < 20 else 10 if r < 40 else 11 for r in range(44)])
    found = X.truth_ks(root, a1)
    assert found == X.TruthKs([9, 10, 11, 18, 20], [9, 10], [5])    # 22 = 2 x 11 is not a k-member value of A1
    assert X.truth_units(root, a1) == truth.units(a1, [9, 10, 11, 18, 20], [9, 10])
    k = X.k_values(root, a1)
    assert k.index.tolist() == list(range(44)) and k.columns.tolist() == ["k_star", "k_member"]
    assert math.isnan(k.loc[5, "k_star"]) and k.loc[43].tolist() == [11.0, 22.0]
    stored(root, a2, [12, 12, 12, 13, 12, 12])                      # A2: the k member on every replicate, no S2
    assert X.truth_ks(root, a2) == X.TruthKs([12, 13, 24, 26], [], [])
    stored(root, A3, [9, 10, 9])                                    # A3: k* only
    assert X.truth_ks(root, A3) == X.TruthKs([9, 10], [], [])
    stored(root, A4, 9, reps=range(3))                              # arm A needs every replicate of the cell
    assert X.truth_ks(root, A4) is None and X.truth_units(root, A4) is None
    # arm M: the k* of each replicate with a truth; the other replicates are not needed and not read
    stored(root, K03, {0: 3, 1: 4, 2: 3, 3: 5}, reps=range(4))
    assert X.truth_ks(root, K03) is None
    stored(root, K03, {4: 3, 6: 7}, reps=(4, 6))
    assert X.truth_ks(root, K03) == X.TruthKs({0: 3, 1: 4, 2: 3, 3: 5, 4: 3}, [], [])
    assert X.truth_units(root, K03) == truth.units(K03, {0: 3, 1: 4, 2: 3, 3: 5, 4: 3})
    assert [X.has_truth(c) for c in (K03, PSI, CLO, A3, O1, design.cell("M", "k03_phi050"))] == \
        [True, False, False, True, False, False]
    assert X.truth_reps(K03) == range(5) and X.truth_reps(A3) == range(3)


def test_truth_units_are_split_between_two_shards_and_each_runs_once(root, calls, small_design, monkeypatch, capsys):
    stored(root, A3, [9, None, 10])                                 # rep 1 without k values: it adds no k
    stored(root, K03, {0: 3, 1: 4, 2: 3, 3: 5, 4: 3}, reps=range(5)), stored(root, PSI)
    plant(root, A3, "exact"), plant(root, K03, "pit")
    work = {c.label: X.truth_units(root, c) for c in (K03, A3)}
    planned = [u.name for units in work.values() for u in units]
    assert [len(units) for units in work.values()] == [10, 12]      # 5 x (batch, fit); 8 batches and 2 x 2 fits
    looks: list[int] = []
    monkeypatch.setattr(common, "machine_status", lambda: looks.append(1) or {"ok": True})
    assert cli(root, "truth", "--shard", "0/2") == 0
    first = [name for name, _ in calls.units]
    assert len(looks) == len(first) > 0                             # the machine is looked at before each unit
    assert cli(root, "truth", "--shard", "1/2") == 0
    names = [name for name, _ in calls.units]
    assert sorted(names) == sorted(planned) and len(set(names)) == 22        # each unit once
    assert names[:len(first)] == [n for n in first if n.startswith("M_")] + [n for n in first if n.startswith("A_")]
    assert {ranks for name, ranks in calls.units if name.startswith("A_A3/")} == {"exact"}
    assert {ranks for name, ranks in calls.units if name.startswith("M_k03_none/")} == {"pit"}
    for units in work.values():                                     # a large dataset lies in one shard
        mine = {u.name for u in truth.shard(units, 0, 2)}
        assert mine == {u.name for u in units} & set(first)
        assert all(len({u.name in mine for u in units if u.group == g}) == 1 for g in {u.group for u in units})
    assert truth.done(root) == set(planned)                         # the seconds files are not units
    for u in work[A3.label]:
        seconds = json.loads(X.unit_seconds_file(root, u).read_text())
        assert seconds["unit"] == u.name and seconds["seconds"] >= 0 and X.unit_seconds_file(root, u).parent == \
            truth.unit_path(root, u).parent
    # the lines: a unit with its seconds, a cell with its units run and done, the total; nothing of the replicates
    said = capsys.readouterr().out.splitlines()
    kinds = (r"[AM]_\S+/\S+: \d+\.\d s", r"sim\.motifs\.\S+: \d+ truth units run, \d+ of \d+ done",
             r"\d+ truth units run in 2 cells; 0 cells without their replicates")
    assert len(said) == 22 + 4 + 2 and all(any(re.fullmatch(kind, line) for kind in kinds) for line in said)
    assert X.status(root, [A3])["no_k"].tolist() == [1]             # the replicate without k values is in status
    assert X.status_lines(root, [K03, A3])[1:] == [f"{A3.label}: no k values on 1 replicates (first: 1); they add "
                                                   "no k to the truths"]
    assert cli(root, "truth") == 0 and len(calls.units) == 22       # a second run does nothing
    out = capsys.readouterr().out
    assert f"{A3.label}: 0 truth units run, 12 of 12 done" in out and "0 truth units run in 2 cells; 0 cells" in out
    lost = work[A3.label][-1]
    truth.unit_path(root, lost).unlink()
    (root / X.STOP_FILE).touch()
    assert cli(root, "truth") == M.STOPPED and len(calls.units) == 22
    (root / X.STOP_FILE).unlink()
    assert cli(root, "truth", "--cell", "A.A3") == 0 and calls.units[22:] == [(lost.name, "exact")]
    stored(root, A4, 9, reps=range(2))                              # a cell whose replicates are not all stored
    lines: list[str] = []
    assert X.truth(root, [A4, PSI], say=lines.append) == X.Truths({}, [A4.label], False)
    assert len(lines) == 1 and lines[0].startswith(f"{A4.label}: the replicates")


# ----------------------------------------------------------------------------- tables, rules
def stand_in_tables(monkeypatch, cells=(), truths=()) -> SimpleNamespace:
    """A stand-in for the tables module: ``write_tables`` writes one table and records its call in ``seen``;
    ``incomplete`` and ``incomplete_truths`` return the rows of ``cells`` and ``truths``."""
    mod = SimpleNamespace(seen=[], cells=list(cells), truths=list(truths))

    def write_tables(root, out_dir=None, cells=None):
        mod.seen.append((Path(root), Path(out_dir), cells, (Path(out_dir) / OUTCOMES).exists()))
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        path = Path(out_dir) / "sim_motifs_labels.csv"
        path.write_text("cell,n\nA1,3\n")
        return {"sim_motifs_labels": path}

    mod.write_tables = write_tables
    mod.incomplete = lambda root, cells=None: pd.DataFrame(mod.cells, columns=["cell", "stored", "R"])
    mod.incomplete_truths = lambda root, cells=None: pd.DataFrame(mod.truths, columns=TRUTH_COLUMNS)
    monkeypatch.setitem(sys.modules, "sagmb.sim.motifs.tables", mod)
    return mod


def test_tables_writes_the_tables_and_then_the_outcomes_of_the_rules_of_a_complete_run(root, tmp_path, small_design,
                                                                                         monkeypatch, capsys):
    stored(root, CLO, wall=2.0), stored(root, PSI, reps=range(3), wall=2.0)
    mod = stand_in_tables(monkeypatch)
    out = tmp_path / "out"
    lines: list[str] = []
    made = X.tables(root, [CLO, PSI], out, say=lines.append)
    assert mod.seen == [(root, out, [CLO, PSI], False)]             # called first: no outcomes file yet
    assert made.tables == {"sim_motifs_labels": out / "sim_motifs_labels.csv"}
    assert made.missing == X.Missing([], []) and not made.missing.any
    # the rules on a folder without switch tables: every rule unevaluable, at its protected value
    values = {key: (res.value, res.outcome) for key, res in made.outcomes.items()}
    assert values == {7: ("theta_cal", "unevaluable"), "coverage_flag": ("not evaluated", "unevaluable"),
                      8: ("label", "unevaluable"), 9: (100, "unevaluable")}
    written = pd.read_csv(out / OUTCOMES)
    assert sorted(set(written["entry"])) == [7, 8, 9] and set(written["outcome"]) == {"unevaluable"}
    assert "incomplete run" not in (out / OUTCOMES).read_text()
    assert lines == [f"written: sim_motifs_labels ({out / 'sim_motifs_labels.csv'})",
                     "entry 7 (motifs.primary_statistic_rule): app.motifs_primary_statistic = theta_cal "
                     "(unevaluable)", "coverage_flag (motifs.label_oc_rule): not evaluated (unevaluable)",
                     "entry 8 (motifs.s2_core_rule): app.motifs_s2_core = label (unevaluable)",
                     "entry 9 (motifs.b_fold_rule): app.motifs_b_fold_start = 100 (unevaluable)",
                     f"written: {out / OUTCOMES}"]
    # the timing file of a complete cell, beside its records
    assert pd.read_csv(root / "CLO" / "t_clo.timing.csv")["wall_seconds"].tolist() == [2.0] * 5
    assert not (root / "PSI" / "t_psi.timing.csv").exists()
    assert cli(root, "tables", "--out-dir", str(out), "--arm", "CLO") == 0 and mod.seen[-1] == (root, out, [CLO], True)
    assert "1 tables written; 0 cells and 0 truths incomplete" in capsys.readouterr().out
    assert cli(root, "rules", "--out-dir", str(out)) == 0 and capsys.readouterr().out.count("(unevaluable)") == 4
    # without --out-dir a root other than the default one gets its own tables folder, never the committed one
    assert X.tables_dir(root) == root / "tables" and X.tables_dir(root, out) == out
    assert X.tables_dir(X.default_root()) == common.TABLES == X.tables_dir(X.default_root() / ".." / "motifs")
    assert X.tables_dir(X.default_root(), out) == out
    assert cli(root, "tables") == 0 and mod.seen[-1] == (root, root / "tables", None, False)
    assert sorted(p.name for p in (root / "tables").iterdir()) == ["sim_motifs_labels.csv", OUTCOMES]
    (root / "tables" / OUTCOMES).unlink()
    assert cli(root, "rules") == 0 and (root / "tables" / OUTCOMES).exists()
    assert f"written: {root / 'tables' / OUTCOMES}" in capsys.readouterr().out


def test_an_incomplete_run_gets_its_tables_and_no_outcomes_of_the_rules_unless_partial(root, tmp_path, small_design,
                                                                                         monkeypatch, capsys):
    short = [("sim.motifs.A.A9", 1, 4)]
    unfinished = [("sim.motifs.A.A1", pd.NA, "s1", 9, "theta", 40, "1 of 2 large datasets"),
                  ("sim.motifs.M.k03_none", 2, "s1", np.nan, "theta_cal", 1, "no truth")]
    mod = stand_in_tables(monkeypatch, short, unfinished)
    notes: list = []                                                # the calls of rules.write: path and note

    def write(results, path, note=None):
        notes.append((Path(path), note))
        Path(path).write_text(f"{sorted(results, key=str)}\n{note}\n")
    monkeypatch.setattr(X.module("rules"), "write", write)
    out = tmp_path / "out"
    lines: list[str] = []
    made = X.tables(root, None, out, say=lines.append)
    assert made.outcomes is None and notes == [] and not (out / OUTCOMES).exists()
    assert made.tables == {"sim_motifs_labels": out / "sim_motifs_labels.csv"} and made.tables["sim_motifs_labels"] \
        .exists()                                                   # the tables that exist are written
    assert made.missing == X.Missing(short, [("sim.motifs.A.A1", None, "s1", 9, "theta", "1 of 2 large datasets"),
                                             ("sim.motifs.M.k03_none", 2, "s1", None, "theta_cal", "no truth")])
    assert lines == [f"written: sim_motifs_labels ({out / 'sim_motifs_labels.csv'})",
                     "incomplete: sim.motifs.A.A9 (1 of 4 replicates stored)",
                     "incomplete truth: sim.motifs.A.A1, s1, k = 9, theta: 1 of 2 large datasets",
                     "incomplete truth: sim.motifs.M.k03_none, rep 2, s1, k = -, theta_cal: no truth",
                     f"not written: {out / OUTCOMES} (1 cells and 2 truths are missing; --partial writes it with a "
                     "note in every row)"]
    few = SimpleNamespace(incomplete=mod.incomplete, incomplete_truths=lambda root, cells=None: pd.DataFrame(
        {"cell": ["sim.motifs.A.A2"], "score": ["s1"], "k": [0], "missing": ["no large dataset"]}))
    assert X.missing(root, None, few).lines()[1:] == ["incomplete truth: sim.motifs.A.A2, s1, k = 0: no large dataset"]
    assert cli(root, "tables", "--out-dir", str(out)) == M.INCOMPLETE == 4
    said = capsys.readouterr().out
    assert "1 tables written; 1 cells and 2 truths incomplete" in said and "entry 7" not in said
    assert cli(root, "rules", "--out-dir", str(out)) == M.INCOMPLETE and not (out / OUTCOMES).exists()
    said = capsys.readouterr().out.splitlines()                     # the rules alone: the same lists, no rule
    assert said == lines[1:]
    # --partial: the outcomes are written with a note for every row, and the exit status still says incomplete
    note = "written from an incomplete run: 1 cells and 2 truths missing"
    assert cli(root, "tables", "--out-dir", str(out), "--partial") == M.INCOMPLETE and notes == [(out / OUTCOMES, note)]
    said = capsys.readouterr().out
    assert f"written: {out / OUTCOMES} ({note})" in said and "entry 9 (motifs.b_fold_rule)" in said
    assert cli(root, "rules", "--out-dir", str(out), "--partial") == M.INCOMPLETE and notes[1:] == [(out / OUTCOMES,
                                                                                                    note)]
    kept = (out / OUTCOMES).read_text()
    for mod.cells, mod.truths, text in ((short, [], "1 cells and 0 truths"), ([], unfinished, "0 cells and 2 truths")):
        assert cli(root, "tables", "--out-dir", str(out), "--tier", "1") == M.INCOMPLETE and len(notes) == 2
        assert f"({text} are missing" in capsys.readouterr().out
        assert (out / OUTCOMES).read_text() == kept                 # a file of an earlier call stays as it is
    mod.cells, mod.truths = [], []                                  # complete: written without a note, exit 0
    assert cli(root, "rules", "--out-dir", str(out), "--tier", "1") == 0 and notes[2:] == [(out / OUTCOMES, None)]
    assert cli(root, "tables", "--out-dir", str(out), "--partial") == 0 and notes[3:] == [(out / OUTCOMES, None)]


# ----------------------------------------------------------------------------- status, timing
def touch_unit(root, name: str) -> None:
    path = truth.truth_dir(root) / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"tri": [1]}).to_parquet(path)


def test_status_counts_replicates_pilots_and_truth_units(root, small_design, capsys):
    stored(root, PSI, reps=range(2)), plant(root, PSI, "exact")
    stored(root, CLO), stored(root, A3, [9, None, 10])              # A3: rep 1 without k values
    stored(root, K03, reps=range(4))                                # rep 4 is missing: its truths are not planned
    work = X.truth_units(root, A3)
    for name in [u.name for u in work[:2]] + ["A_A3/big0.k30.s1", "M_k03_none/rep000.gen.b000"]:
        touch_unit(root, name)                                      # a unit of an earlier, longer list is not counted
    state = X.status(root, SMALL)
    assert state.columns.tolist() == X.STATUS_COLUMNS
    assert state.astype(object).where(state.notna(), None).values.tolist() == [
        [1, "M", "k03_none", 8, 4, "missing", 1, None, None], [1, "PSI", "t_psi", 7, 2, "exact", None, None, None],
        [1, "CLO", "t_clo", 5, 5, "none", None, None, None], [1, "A", "A3", 3, 3, "missing", 2, 12, 1],
        [2, "O1", "t_o1", 2, 0, "missing", None, None, None]]
    text = X.show(state)
    assert "<NA>" not in text and text.splitlines()[2].split() == ["1", "PSI", "t_psi", "7", "2", "exact"] + ["-"] * 3
    note = f"{A3.label}: no k values on 1 replicates (first: 1); they add no k to the truths"
    assert X.status_lines(root, SMALL) == [text, note]
    assert cli(root, "status") == 0 and capsys.readouterr().out.splitlines() == text.splitlines() + [note]
    assert cli(root, "status", "--tier", "2") == 0 and len(capsys.readouterr().out.splitlines()) == 2
    assert not X._complete(root, [A3]) and X._complete(root, [CLO]) and not X._complete(root, [])
    plant(root, A3)
    for u in work[2:]:
        touch_unit(root, u.name)
    assert X._complete(root, [CLO, A3]) and not X._complete(root, [CLO, A3, PSI])


def test_timing_sums_the_recorded_seconds_and_gives_the_tier_2_condition(root, small_design, capsys):
    stored(root, PSI, reps=range(4), wall=100.0,
           blocks=lambda r: (("generate", 1.0), (f"n4.k0{3 + 2 * (r % 2)}", 2.0), ("total", 4.0)))
    plant(root, PSI, seconds=30.0)
    stored(root, CLO, wall=10.0)
    stored(root, A3, [9, 10, 9], wall=1000.0), plant(root, A3, seconds=50.0)
    for unit, seconds in zip(X.truth_units(root, A3)[:2], (20.0, 40.0)):
        X.write_json(X.unit_seconds_file(root, unit), {"unit": unit.name, "seconds": seconds})
    stored(root, O1, wall=500.0), plant(root, O1, seconds=5.0)
    stored(root, K03, reps=range(2))                                # stored without wall times
    cells = [K03, PSI, CLO, A3, A4, O1]
    t = X.timing(root, cells)
    assert t.cells.columns.tolist() == X.CELL_COLUMNS and t.arms.columns.tolist() == X.ARM_COLUMNS
    c = t.cells.set_index("cell")
    assert c["stored"].tolist() == [2, 4, 5, 3, 0, 2] and c["to_run"].tolist() == [6, 3, 0, 0, 4, 0]
    assert c["replicate_s"].tolist() == [0.0, 400.0, 50.0, 3000.0, 0.0, 1000.0]
    assert c.loc["t_psi", ["s_per_replicate", "pilot_s", "truth_units", "truth_s"]].tolist() == [100.0, 30.0, 0, 0.0]
    assert c.loc["A3", ["pilot_s", "truth_units", "truth_s"]].tolist() == [50.0, 2, 60.0]
    assert math.isnan(c.loc["t_clo", "pilot_s"]) and math.isnan(c.loc["A4", "pilot_s"])
    assert c.loc["A3", "peak_gb"] == pytest.approx(1e9 / 2 ** 30) and math.isnan(c.loc["k03_none", "peak_gb"])
    assert c["hours"].tolist() == pytest.approx([0, 430 / 3600, 50 / 3600, 3110 / 3600, 0, 1005 / 3600])
    # still to run: at the mean of the cell, of its arm where the cell has no stored replicate, unknown otherwise
    assert c["to_run_h"].tolist()[1:] == pytest.approx([300 / 3600, 0, 0, 4000 / 3600, 0])
    assert math.isnan(c.loc["k03_none", "to_run_h"])
    psi = t.blocks[t.blocks["cell"] == "t_psi"]                      # the N4 blocks of every k together
    assert psi[["block", "replicates", "seconds"]].values.tolist() == [["generate", 4, 4.0], ["n4", 4, 8.0],
                                                                      ["total", 4, 16.0]]
    arms = t.arms.set_index("group")
    assert arms.index.tolist() == ["M", "PSI", "CLO", "A", "O1", "Tier 1", "Tier 2"]
    assert arms.loc["A", ["cells", "replicates_planned", "replicates_done"]].tolist() == [2, 7, 3]
    assert arms.loc["Tier 1", ["cells", "replicates_planned", "replicates_done"]].tolist() == [5, 27, 14]
    assert arms.loc["Tier 1", ["replicate_h", "pilot_h", "truth_h", "hours"]].tolist() == pytest.approx(
        [3450 / 3600, 80 / 3600, 60 / 3600, 3590 / 3600])
    assert arms.loc["Tier 2", "hours"] == pytest.approx(1005 / 3600) and math.isnan(arms.loc["Tier 1", "to_run_h"])
    assert (t.tier1_seconds, t.tier1_hours) == (3590.0, 1.0) and not t.tier1_complete and t.tier2_condition
    assert X.timing(root, [CLO]).tier1_complete and X.timing(root, []).tier1_seconds == 0.0
    # the Tier 2 condition: the recorded Tier 1 cost, rounded half up to 0.1 process-hours, + 8.2 <= 95; it holds
    # below 86.85 process-hours, that is 312,660 s
    for total, hours, holds in ((312_480.0, 86.8, True), (312_659.0, 86.8, True), (312_660.0, 86.9, False),
                                (312_661.0, 86.9, False)):
        plant(root, PSI, seconds=total - 3560.0)
        t = X.timing(root, cells)
        assert (t.tier1_seconds, t.tier1_hours, t.tier2_condition) == (total, hours, holds)
        last = X.timing_lines(t)[-1]
        assert f"{hours} + 8.2 = {hours + 8.2:.1f} {'<=' if holds else '>'} 95, " in last
        assert last.endswith(("does not hold", "holds")[holds] + " on the recorded cost")
    assert [X.rounded_hours(s) for s in (0.0, 179.0, 180.0, 3600.0)] == [0.0, 0.0, 0.1, 1.0] and X.tier2_condition(0)
    lines = X.timing_lines(t, by="cell")
    assert lines[-3].startswith("Tier 1 recorded cost: 86.85 process-hours (replicates 0.96, pilots 85.88, truths "
                                "0.02)")
    assert "budget of the plan: 95 process-hours" in lines[-3] and lines[-2].startswith("Tier 1 is not complete")
    assert "t_psi" in lines[2] and "t_psi" not in X.timing_lines(t)[2]      # block seconds per cell, or per arm
    assert cli(root, "timing") == 0
    text = capsys.readouterr().out
    assert "Tier 2 condition" in text and "in 4 of the 4 Tier 1 cells" in text and " n4 " in text


# ----------------------------------------------------------------------------- inputs
def test_inputs_writes_the_table_and_check_finds_a_changed_table(root, tmp_path, monkeypatch, capsys):
    path = inputs_mod.table_path()
    assert path.parent == tmp_path / "tables"
    monkeypatch.setattr(inputs_mod, "build", lambda *a, **k: SYN)
    assert cli(root, "inputs", "--check") == 1 and "give the command 'inputs' first" in capsys.readouterr().err
    assert cli(root, "inputs") == 0 and REAL_READ(path).equals(SYN)
    assert cli(root, "inputs", "--check") == 0 and "equal to the table" in capsys.readouterr().out
    whole = path.read_bytes()
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    i = table.index[table["quantity"] == "detection"][0]
    table.loc[i, "value"] = repr(float(table.loc[i, "value"]) / 2)
    table.to_csv(path, index=False, lineterminator="\n")
    assert cli(root, "inputs", "--check") == 1 and "differs" in (text := capsys.readouterr().out) and "det_tf" in text
    table.iloc[1:].to_csv(path, index=False, lineterminator="\n")   # a table that is not the table of any inputs
    assert X.check_inputs(say=lambda _: None)[0].startswith("the table cannot be read")
    assert cli(root, "inputs") == 0 and path.read_bytes() == whole and X.check_inputs(say=lambda _: None) == []
    assert X.read_inputs() is SYN                                   # the commands read the table, not the files
    path.unlink()
    monkeypatch.setattr(inputs_mod, "read", REAL_READ)
    with pytest.raises(X.Stop, match="no inputs table"):
        X.read_inputs()


# ----------------------------------------------------------------------------- a tiny cell, for real
def test_a_tiny_cell_through_the_real_pilot_and_analysis(root, monkeypatch):
    def scratch_label(label: str) -> str:
        return label if label.startswith(PREFIX) else PREFIX + label
    monkeypatch.setattr(design, "dataset_label", lambda *a, **k: scratch_label(REAL_LABEL(*a, **k)))
    monkeypatch.setattr(design, "parts", lambda *a, **k: design.Parts(**{
        name: scratch_label(v) for name, v in dataclasses.asdict(REAL_PARTS(*a, **k)).items()}))
    assert X.pilot(root, [TINY], say=lambda _: None).cells == [TINY.label]
    outcome = X.pilot_outcome(root, TINY)
    ranks = X.ranks_of(root, TINY)
    assert outcome["dataset"].startswith(PREFIX) and outcome["ranks"] == ranks and outcome["seconds"] > 0
    assert X.run(root, [TINY], say=lambda _: None) == X.Ran({TINY.label: 2}, False)
    direct = replicate.analyse(TINY, 1, SYN, ranks)
    row = next(x for x in direct if x["method"] == "dataset")
    assert X.k_values(root, TINY).loc[1].tolist() == [row["k_star"], row["k_member"]]
    got = X.records(root, TINY).read()
    got = got[(got["replicate"] == 1) & (got["method"] != "timing")]
    assert sorted(zip(got["method"], got["unit"])) == sorted((x["method"], x["unit"]) for x in direct
                                                             if x["method"] != "timing")
    tri = {x["unit"]: x["tri"] for x in direct if x["method"] == "observed"}
    assert got[got["method"] == "observed"].set_index("unit")["tri"].to_dict() == tri
    blocks = X.block_seconds(root, TINY).set_index("block")
    assert {"generate", "observe", "k", "nulls", "n4", "total"} <= set(blocks.index)
    assert blocks.loc["n4", "replicates"] == 2 and blocks.loc["total", "seconds"] > blocks.loc["n4", "seconds"] > 0
    t = X.timing(root, [TINY])
    assert t.tier1_complete and t.cells.loc[0, "pilot_s"] == outcome["seconds"]
    assert t.cells.loc[0, "replicate_s"] >= blocks.loc["total", "seconds"] > 0
    assert X.status(root, [TINY])[["stored", "pilot"]].values.tolist() == [[2, ranks]]


# ----------------------------------------------------------------------------- selection and arguments
def test_selection_of_cells_and_the_order_in_which_they_run(root, tmp_path):
    assert [len(X.select(tier)) for tier in (1, 2, None)] == [22, 9, 31]
    assert X.select(default_tier=1) == design.cells(1) and X.select() == design.cells()
    assert [c.name for c in X.select(arms=["A"])] == ["A1", "A2", "A3", "A4"]
    assert X.select(arms=["O1"], default_tier=1) == design.cells(2)          # an arm is named: no default tier
    a1, m = design.cell("A", "A1"), design.cell("M", "k03_none")
    assert X.select(names=["A.A1", "sim.motifs.M.k03_none"]) == [m, a1]      # in the order of the design
    assert X.select(1, ["A", "CLO"], ["CLO.phi100"]) == [design.cell("CLO", "phi100")]
    for wrong, why in (((1, None, ["O1.k00_none"]), "not a cell of the selection: O1.k00_none"),
                       ((None, ["Z"]), "not an arm: Z"), ((3,), "a tier is 1 or 2"),
                       ((None, ["A"], ["M.k03_none"]), "not a cell of the selection")):
        with pytest.raises(ValueError, match=why):
            X.select(*wrong)
    arms = [c.arm for c in X.run_order(design.cells())]
    assert arms == ["CLO"] * 2 + ["PSI"] + ["M"] * 15 + ["O1"] * 9 + ["A"] * 4
    assert [c.name for c in X.run_order(design.cells(arm="A") + [m])] == ["k03_none", "A1", "A2", "A3", "A4"]
    assert [X.batch_size(c) for c in (a1, m, PSI, CLO, O1)] == [1, 10, 10, 10, 10] and X.cell_name(a1) == "A.A1"
    assert X.default_root() == common.OUT / "sim" / "motifs" and X.store_root(root) == root.parent
    assert X.records(root, a1).path == root / "A" / "A1.parquet"
    with pytest.raises(ValueError, match="a folder named 'motifs'"):
        X.store_root(tmp_path / "elsewhere")


def test_arguments(root, tmp_path, monkeypatch, capsys):
    assert M.shard("1/2") == (1, 2)
    for wrong in ("2/2", "1", "a/b", "-1/2"):
        with pytest.raises(argparse.ArgumentTypeError):
            M.shard(wrong)
    parse = M.parser().parse_args
    a = parse(["run", "--tier", "1", "--arm", "A", "M", "--cell", "A.A1", "A.A2", "--shard", "1/2", "--limit", "2",
               "--force-busy"])
    assert (a.tier, a.arm, a.cell, a.shard, a.limit, a.batch, a.force_busy, a.root) == \
        (1, ["A", "M"], ["A.A1", "A.A2"], (1, 2), 2, None, True, None)
    assert parse(["truth"]).shard == (0, 1) and parse(["timing"]).blocks == "arm" and parse(["inputs"]).check is False
    assert [parse(args).partial for args in (["tables"], ["rules"], ["tables", "--partial"], ["rules", "--partial"])] \
        == [False, False, True, True] and parse(["rules", "--root", "x"]).out_dir is None
    assert M.selection(parse(["rules", "--tier", "1"]), X) == design.cells(1) and (M.STOPPED, M.INCOMPLETE) == (3, 4)
    # the cells of a command without a selection: Tier 1 for the commands that compute, both tiers for the reports
    for command, cells in (("pilot", design.cells(1)), ("run", design.cells(1)), ("truth", design.cells(1)),
                           ("status", design.cells()), ("timing", design.cells()), ("tables", None),
                           ("rules", None), ("inputs", None)):
        assert M.selection(parse([command]), X) == cells
    assert M.selection(parse(["tables", "--arm", "A"]), X) == design.cells(arm="A")
    assert M.selection(parse(["truth", "--tier", "2"]), X) == design.cells(2)
    for args in (("run", "--shard", "2/2"), ("run", "--limit", "0"), ("run", "--tier", "3"), ("status", "--arm", "Z"),
                 ("run", "--cell", "nope"), ("truth", "--tier", "1", "--cell", "O1.k00_none"), ("jstar",)):
        with pytest.raises(SystemExit) as stop:
            cli(root, *args)
        assert stop.value.code == 2
    with pytest.raises(SystemExit):                                 # the root is a folder named motifs
        cli(tmp_path / "elsewhere", "status")
    capsys.readouterr()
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
    assert env["NUMBA_NUM_THREADS"] == str(common.PRESPECIFIED["shared"]["threads_per_process"]) == "2"
    assert set(M.CAPPED) == {"pilot", "run", "truth", "tables"}
