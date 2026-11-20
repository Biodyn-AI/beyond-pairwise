"""Tests of the design-threshold checks of sim.replicate_policy (D) (sagmb.sim.design_thresholds).

* Clopper-Pearson pass and veto counts and the count boundaries the keys give: x <= 196 / 126 / 2 at 3,000 / 2,000 /
  100, veto from 22 / 44 / 49 events at 179 / 430 / 489 (the counts of sagmb.sim.intervals where it exists), the
  boundaries 2,061 (30 cells) and 2,003 (24 cells) of 3,000 and 1,051 (one pooled cell, 1,000-2,319);
* entry 1, the planning stream (the stream of the planning run that the key names, 2,000 replicates per cell): it
  reproduces the planning figures, as the stream's values and not the design's (its 200 equal-weight draws give df
  3.15-3.92 at J = 4, 4.30-5.27 at J = 5 and 7.63-8.77 at J = 8; its first J = 5 cells 0.945 / 0.955 / 0.9795 /
  0.777, the last the 0.777 that the key gives for the planning run; at its counts the check gives 2,331, 0.991 and
  0.997);
* entry 1, the recomputation (300,000 replicates per cell), asserted on its own: the draws and counts of the
  committed arithmetic test's computation of the same fractions (its seed label, its batches, compared in the
  source of both, the comparison rule's minimum);
  the J = 5 cell at nbar 200, tau 0 at 0.768 (95% 0.7667-0.7698: every value rounds to the printed low end 0.77,
  none to the 0.78 of the planning run's 0.777), its count 2,304.75; the closed-form df against the matrix formulas;
  the equal-weight df range at J = 4 over every design, 3.000-3.924 (the printed 3.00-3.92; 3.15-3.92 is the range
  of the planning stream's 200 drawn designs);
* entry 1, the record: both computations (on a synthetic recomputation that differs from the stream, so that the
  record's figure is seen to be the recomputation's), a recomputed cell by the whole 95% interval of its count
  (pass, fail, undecided), a check whose two verdicts differ 'undecided'; a count of exactly 2,061 passes, one
  below fails with its R (the larger of the two computations') and cost, and a decided fraction below 0.5 has no R:
  a check holding such a cell, alone or next to cells that an R restores, is not restorable and has no cost;
* entry 2: the planning fractions 0.9788 / 0.9585 / 0.9792 (counts 2,936 / 2,875 / 2,938), the veto counts
  179 / 430 / 489, the unit L-eligibility at a count of 50 (0.418 / 0.270 / 0.200), the restated figures (0.9974,
  0.9981, 0.9954, 0.024, 0.015 / 0.023 / 0.025, the licensing figure 0.971-0.980, 0.9987 without the 6 low-pair
  J = 8 cells); both detection pairs at the pooled planning unit L-eligibility 0.5325, as the entry states it, so
  that no veto cell is listed as not computed at its own pair; the 18 low-pair veto cells listed so, in the record
  and its summary line, when the low pair is given no value; a count of exactly 2,003 passes; veto cells below 50
  are listed as not read; named cells below every passing count (fewer than 48 L-testable replicates) give a
  failing, not restorable record;
* entry 3: the 0.0690 bound of the planning grid and the closed form 0.06935; the FDP SDs 0.055 / 0.055 / 0.058 /
  0.078 (T3 0.039 / 0.039 / 0.041 / 0.055) at the design effect 10, T2 0.995 / 0.995 / 0.991 / 0.892, the failure at
  J* = 16 with R = 128 (threshold 0.0785) and its cost, paid at whatever J* results: 0.024-0.049 CPU-h over every J*
  at the planning 0.5 ms per fit (0.024 / 0.049 at J* = 16 / 5), and 0.145-0.295 at the 3 ms sensitivity, under its
  own name; |E1| read through the pinned-input reader, and the committed table holds the stated S1 values;
* entry 6: 7,252 = ceil(1,051 x 6.9); R* = 252 / 284 / 324 at s = 0.45 / 0.40 / 0.35 with their costs; the integer
  proxy 0.937 / 0.906 / 0.857 and 0.8967 at 0.453, the continuous limit 0.90952 / 0.90492 at 0.453; s_F1 exactly
  0.453 does not trigger, a share just below does; the screen-pass shares on a fixture (integer detection rule, NaN
  R2_t, U, Lambert TF, TF != target, a gene without a row, the alternative TF average);
* entries 10, 11 and 13, on a report that the harness of the arithmetic test writes on synthetic texts: every figure
  of these entries with a flag role copied as the report holds it, with the report's SHA-256; one record per entry
  and list ('fail' with a miss, 'undecided' with a figure that straddles its threshold or has no flag, or with no
  figure, else 'pass'), the misses outside the flag lists and the listed cases that meet their threshold, the rules
  over the entry modules that name an entry or one of its figures (an id that two modules register: both figures
  kept, each named 'id (module)'), the threshold problems of the module that registers an entry's figures, and the
  count of its figures without a role; the refusals of a file that is not a report (or whose problem lists are not
  lists), of an earlier format, with other thresholds, without an entry's figures or with a malformed figure (a
  missing field, an id, module or role that is not text, an unknown role or flag, a figure twice for one module),
  before entry 1's Monte Carlo; the option --arithmetic-report and the entries it goes with, and the report's record
  of the code that ran copied into the run (none from a report written before the harness recorded its code files,
  which still reads);
* the reader: a refusal of the pinned-input reader, or no reader, raises InputRefused and the CLI writes nothing; so
  do a design_edge_sets.csv without a column or with an empty, non-integer or too small E1 count, and an entry-6
  input that the screen-pass shares refuse, before entry 1's Monte Carlo runs; the CLI on fixtures writes one record
  per check with the SHA-256 of every input, in public path form, and the module's SHA-256 as it was imported (a run
  does not hash its file again);
* marked ``data`` (deselected by default; run with ``-m data``): the real check on the pinned inputs, skipped when
  they or the CollecTRI reference are absent; the C4 records from the report that SAGMB_ARITHMETIC_REPORT names
  (written by the arithmetic test run before), skipped without it;
* marked ``data`` and ``key_files`` (run alone with ``-m key_files``): the drafted F1 key texts still hold the
  phrases the constants of the module come from, and the drafted register names the rule keys of the entries the
  module checks; skipped when the planning folder is absent.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_design_thresholds.py``
"""
from __future__ import annotations

import inspect
import json
import math
import os
import re
import sys
import types
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import brentq

import sagmb.data
from sagmb import common
from sagmb.sim import design_thresholds as DT
from sagmb.sim import intervals

# testable counts (of 2,000) of the J = 5 cells in the planning stream, the stream of the key's planning run, nbar x
# tau: the stream's values (the recomputation at 300,000 replicates per cell gives 0.768 at nbar 200, tau 0)
J5_TESTABLE = {(5, 50, 0): 1890, (5, 50, 0.05): 1910, (5, 50, 0.1): 1959, (5, 200, 0): 1554, (5, 200, 0.05): 1741,
               (5, 200, 0.1): 1960, (5, 800, 0): 1997, (5, 800, 0.05): 2000, (5, 800, 0.1): 2000}


def planning_run(j5=None, reps=2000, rest=2000) -> DT.CR2Run:
    """A planning-stream CR2Run with the J = 5 counts of the stream and ``rest`` testable replicates in every other
    cell (the whole stream gives 2,000 of 2,000 in every cell with J >= 8; half a minute to recompute, so not
    repeated here), and the equal-weight draws of the stream at J = 4 (its 200 designs, not every design)."""
    t = {(J, nbar, tau): rest for J in DT.CR2_JS for nbar in DT.NBARS for tau in DT.TAUS}
    t.update(J5_TESTABLE if j5 is None else j5)
    return DT.CR2Run(t, reps, {4: (3.15, 3.92, 0.0)}, DT.CR2_SEED)


def recomputed_run(j5=None, rest=DT.CR2_RECOMPUTATION_REPS) -> DT.CR2Run:
    """A synthetic recomputation at 300,000 replicates per cell: the planning stream's J = 5 fractions scaled to
    300,000 and lowered by 0.003 (synthetic counts, neither the stream's nor those of the recomputation, so that a
    record shows which computation a figure comes from: 0.774 and 2,322 at nbar 200, tau 0, against the stream's
    0.777 and 2,331), the counts ``j5`` in place of some of them, and ``rest`` testable replicates in every other
    cell; the real one is test_recomputation_at_300000_replicates."""
    reps = DT.CR2_RECOMPUTATION_REPS
    t = {(J, nbar, tau): rest for J in DT.CR2_JS for nbar in DT.NBARS for tau in DT.TAUS}
    t.update({k: v * (reps // 2000) - 900 for k, v in J5_TESTABLE.items()})
    t.update(j5 or {})
    return DT.CR2Run(t, reps, {}, common.seed_for(DT.CR2_RECOMPUTATION_LABEL), DT.CR2_RECOMPUTATION_LABEL)


def r3(x) -> float:
    return DT.half_up(x, 3)


def r4(x) -> float:
    return DT.half_up(x, 4)


# ----------------------------------------------------------------------------- Clopper-Pearson counts, boundaries
def test_pass_and_veto_counts():
    assert (DT.x_pass(3000), DT.x_pass(2000), DT.x_pass(100)) == (196, 126, 2)
    assert (DT.x_veto(179), DT.x_veto(430), DT.x_veto(489)) == (22, 44, 49)
    assert DT.cp_upper(196, 3000) <= 0.075 < DT.cp_upper(197, 3000)
    assert DT.cp_lower(21, 179) <= 0.075 < DT.cp_lower(22, 179)
    assert DT.x_pass(10) == -1 and DT.p_pass(10, 0.05) == 0.0 and DT.p_veto(0, 0.05) == 0.0
    assert r4(DT.p_pass(3000, 0.05)) == 0.9999 and r4(DT.p_veto(179, 0.075)) == 0.0155


def test_counts_agree_with_sim_intervals():
    """The pass and veto counts of the port are those of the shared.mc_interval helpers (skipped without them)."""
    iv = pytest.importorskip("sagmb.sim.intervals")
    if not all(hasattr(iv, f) for f in ("max_passing_count", "min_vetoing_count")):
        pytest.skip("sagmb.sim.intervals has no count helpers")
    ns = list(range(1, 300)) + [489, 1050, 1051, 1159, 2003, 2061, 2875, 2936, 3000]
    assert [iv.max_passing_count(n, 0.075) for n in ns] == [DT.x_pass(n) for n in ns]
    assert [iv.min_vetoing_count(n, 0.075) for n in ns] == [DT.x_veto(n) for n in ns]


def test_count_boundaries_of_the_keys():
    """'at every testable count from 2,061 of 3,000' (30 cells), '2,003' (24 cells), 1,051 for the pooled cell; the
    pass probability is not monotone in the count (the first count with P >= 0.90 is 2,003 for 30 cells)."""
    assert DT.count_boundary(30, 1500, 3000) == DT.ENTRY1_BOUNDARY == 2061
    assert DT.count_boundary(24, 1500, 3000) == DT.ENTRY2_BOUNDARY == 2003
    assert DT.count_boundary(1, 1000, 2319) == DT.THETA_S_NEFF_MIN == 1051
    p30 = {n: DT.p_pass(n, 0.05) ** 30 for n in (2003, 2004, 2010, 2060, 2061)}
    assert p30[2004] >= 0.90 > p30[2010] and p30[2061] >= 0.90
    assert r4(p30[2004]) == 0.9023 and r4(p30[2010]) == 0.8930
    assert r4(DT.p_pass(2061, 0.05) ** 30) == 0.9210 and r4(DT.p_pass(2004, 0.05) ** 24) == 0.9211
    assert DT.count_boundary(30, 2990, 3000) == 2990 and DT.count_boundary(30, 1000, 1500) == 1501


def test_expected_count_rounds_to_six_decimals():
    assert 3000 * (2004 / 3000) != 2004                     # a count equal to its boundary can miss it in binary
    assert DT.expected_count(3000, 2004 / 3000) == 2004.0
    assert DT.expected_count(3000, 2003 / 3000) == 2003.0 and DT.expected_count(3000, 2061 / 3000) == 2061.0
    assert DT.expected_count(3000, Fraction(1374, 2000)) == 2061.0
    assert DT.half_up(564.5) == 565 and DT.half_up(0.0155, 3) == 0.016 and DT.half_up(0.01546, 3) == 0.015


# ----------------------------------------------------------------------------- entry 1
def test_planning_stream_reproduces_the_stated_fractions():
    """The planning stream (seed 20261027, 2,000 replicates per cell) reproduces the planning figures, which are the
    stream's values: its 200 equal-weight draws give df 3.15-3.92 at J = 4 (none of them reaches df 4), 4.30-5.27 at
    J = 5 and 7.63-8.77 at J = 8, and its first J = 5 cells 0.945 / 0.955 / 0.9795 / 0.777 (the lowest, nbar 200 and
    tau 0: the 0.777 that the key gives for the planning run of 2,000 replicates per cell).  The design's own
    figures are those of the recomputation and of the enumeration (tests below), which the key prints (0.77 and df
    3.00-3.92)."""
    run = DT.cr2_testable_counts(n_cells=4)
    v = {J: (round(lo, 2), round(hi, 2), share) for J, (lo, hi, share) in run.validation.items()}
    assert v == {4: (3.15, 3.92, 0.0), 5: (4.30, 5.27, 1.0), 8: (7.63, 8.77, 1.0)}
    assert run.reps == 2000 and run.seed == 20261027 and run.label == ""
    assert run.testable == {k: J5_TESTABLE[k] for k in [(5, 50, 0), (5, 50, 0.05), (5, 50, 0.1), (5, 200, 0)]}
    assert run.fraction(5, 200, 0) == Fraction(777, 1000)


def test_recomputation_at_300000_replicates():
    """The recomputation (300,000 replicates per cell, the seed label of the arithmetic test) on the first four J = 5
    cells (about 5 s): nbar 200, tau 0 at 230,475 of 300,000 = 0.768 (95% 0.7667-0.7698), so that every value of
    its interval rounds to the printed low end 0.77 and none to 0.78, to which the planning run's 0.777 rounds; its
    expected testable count 2,304.75 passes 2,061 in its whole interval."""
    run = DT.cr2_recomputation(n_cells=4)
    assert run.reps == 300_000 and run.label == "arithmetic.shared.e01.cr2_testable"
    assert run.seed == common.seed_for(run.label) and run.validation == {}
    assert run.testable == {(5, 50, 0): 284580, (5, 50, 0.05): 287244, (5, 50, 0.1): 293665, (5, 200, 0): 230475}
    lo, hi = run.interval(5, 200, 0)
    assert r3(float(run.fraction(5, 200, 0))) == 0.768 and (r4(lo), r4(hi)) == (0.7667, 0.7698)
    assert 0.765 <= lo and hi < 0.775                        # values that round to 0.77: from 0.765, below 0.775
    assert DT.half_up(float(run.fraction(5, 200, 0)), 2) == 0.77
    assert DT.expected_count(3000, run.fraction(5, 200, 0)) == 2304.75
    assert DT.expected_count(3000, lo) > 2061 and DT.recomputed_cell_verdict(lo, hi) == "pass"
    assert min(run.testable, key=run.testable.get) == (5, 200, 0)


def test_recomputation_is_the_arithmetic_tests_computation():
    """The recomputation draws what the committed arithmetic test draws for the same fractions: the seed label is
    the one its entry module gives its shared computation, the replicate count the comparison rule's minimum, both
    split a cell into the same batches (at 2,000 replicates every cell is one batch, so the batch formula is compared
    in the source), and from that seed both give the same counts in every cell (here at 2,000 replicates per cell)."""
    H = pytest.importorskip("sim_arithmetic.harness")
    E01 = pytest.importorskip("sim_arithmetic.entries_e01")
    if not hasattr(E01, "testable_counts"):
        pytest.skip("the entry module of entry 1 has no testable_counts")
    assert DT.CR2_RECOMPUTATION_REPS == H.MIN_DRAWS
    label = DT.CR2_RECOMPUTATION_LABEL.removeprefix(f"arithmetic.{H.SHARED}.")
    assert label != DT.CR2_RECOMPUTATION_LABEL and f'ctx.shared("{label}"' in inspect.getsource(E01)
    # max(5,000, 2,000,000 // D^2) designs per batch: the batches change the 300,000-replicate stream, not the one
    # below; the module states the formula with its constants, the entry module with their values
    batch = "batch = max({}, {} // (D * D))"
    assert batch.format("CR2_BATCH_MIN", "CR2_BATCH_ENTRIES") in inspect.getsource(DT.cr2_recomputation)
    assert batch.format(DT.CR2_BATCH_MIN, f"{DT.CR2_BATCH_ENTRIES:_}") in inspect.getsource(E01.testable_counts)
    got = DT.cr2_recomputation(reps=2000).testable
    want = E01.testable_counts(np.random.default_rng(common.seed_for(DT.CR2_RECOMPUTATION_LABEL)), draws=2000,
                               pool_share=DT.DONOR_POOL_SHARE, cell_sd=DT.CELL_LOG_SD, n_min=DT.CELL_MIN,
                               n_cap=DT.CELL_MAX)
    assert got == want and len(got) == 36


def test_closed_form_df_and_its_check(monkeypatch):
    """The closed-form df equals the matrix formulas on drawn designs at every J; the check of the closed form
    refuses a difference (RuntimeError), which stops the recomputation."""
    rng = np.random.default_rng(7)
    for J in DT.CR2_JS:
        E, w = DT.draw_cr2_designs(J, 200, 0.05, rng, 20)
        assert E.shape == (20, math.ceil(J / 0.7), 4) and (E.sum(axis=1) == J).all()
        DT.check_closed_form(E, w)
        for i in range(3):
            units = np.argwhere(E[i])
            X = np.zeros((len(units), 4))
            X[np.arange(len(units)), units[:, 1]] = 1
            ref = DT.cr2_df(X, w[i][E[i]], units[:, 0], DT.CONTRAST)
            assert float(DT.cr2_df_closed(E[i], w[i])) == pytest.approx(ref, rel=1e-9)
    monkeypatch.setattr(DT, "cr2_df", lambda *a, **k: 1.0)
    with pytest.raises(RuntimeError, match="differs from the matrix value"):
        DT.cr2_recomputation(reps=10, n_cells=1)


def test_equal_weight_df_over_every_design():
    """Over every J = 4 design (each state on 4 of the 6 pool donors: 15^4 = 50,625 designs) the equal-weight df runs
    from 3.000 (every state on the same 4 donors) to 3.924, so that no J = 4 contrast reaches df 4: the printed
    3.00-3.92 (3.15-3.92 is the range of the planning stream's 200 drawn designs).  Larger enumerations are
    refused."""
    lo, hi = DT.equal_weight_df_range_every_design(4)
    assert (r3(lo), r3(hi)) == (3.0, 3.924) and hi < 4
    assert (DT.half_up(lo, 2), DT.half_up(hi, 2)) == (3.0, 3.92)
    E = np.zeros((1, 6, 4), dtype=bool)
    E[0, :4, :] = True                                       # the fully crossed design
    assert float(DT.cr2_df_closed(E, E.astype(float))[0]) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="designs, more than"):
        DT.equal_weight_df_range_every_design(5)


def test_cr2_df_equal_weights_below_four_at_j4():
    """No J = 4 contrast reaches df 4 with equal weights (sim.cond_j_min_size), every J = 5 contrast does."""
    rng = np.random.default_rng(1)
    d = [DT.cr2_df_draw(4, 200, 0, rng, equal=True) for _ in range(20)]
    assert max(d) < 4 < min(DT.cr2_df_draw(5, 200, 0, rng, equal=True) for _ in range(20))


def test_check_cells_and_ids():
    cells = DT.check_cells(5)
    assert len(cells) == 30 and len({c["cell"] for c in cells}) == 30
    assert cells[0]["cell"] == "J=5,nbar=50,tau=0,rho0=0,pair=median"
    assert "J=5,nbar=200,tau=0.1,rho0=0.3,pair=low" in {c["cell"] for c in cells}
    assert not any(c["pair"] == "low" and c["nbar"] == 800 for c in cells)
    assert DT.s1_cell_id("baseline", 0.6) == "factor=baseline,rho0=0.6"


def test_recomputed_cell_verdict():
    """A recomputed cell by the whole 95% interval of its expected count at R = 3,000 and of its fraction: 206,600
    of 300,000 (2,061.02-2,070.97) passes, 206,500 (2,060.02-2,069.97) straddles the boundary, 204,000
    (2,034.98-2,045.01) fails, and so does 150,000 (0.4982-0.5018, which no R restores); a lower limit of exactly
    2,061 / 3,000 passes."""
    for x, want in ((206_600, "pass"), (206_500, "undecided"), (204_000, "fail"), (150_000, "fail")):
        lo, hi = intervals.clopper_pearson(x, 300_000)
        assert DT.recomputed_cell_verdict(lo, hi) == want, x
    assert DT.recomputed_cell_verdict(2061 / 3000, 0.70) == "pass"
    assert DT.recomputed_cell_verdict(0.60, 2060.9999 / 3000) == "fail"
    assert DT.recomputed_cell_verdict(0.30, 0.49) == "fail"
    assert DT.restore_r(Fraction(2060, 3000)) == 3002 and DT.restore_r(Fraction(1300, 2000)) == 3171
    assert DT.restore_r(0.4982) is None and DT.restore_r(0.5) == 4122
    assert DT.check_verdict(["pass", "undecided", "fail"]) == "fail" and DT.check_verdict(["pass"]) == "pass"
    assert DT.check_verdict(["undecided", "pass"]) == "undecided"


def test_entry1_records_both_computations():
    """The record of each check holds both computations.  At the planning stream's counts the J = 5 check passes
    with the stream's figure 2,331 (nbar 200, tau 0) and 0.991 / 0.009, the J = 16 check with 3,000 and 0.997; the
    recomputation here is synthetic (2,322 at nbar 200, tau 0), and the figure of the record is the recomputation's,
    with its interval, not the stream's."""
    plan, rec = planning_run(), recomputed_run()
    j5, j16 = DT.check_entry1(plan, 5, rec), DT.check_entry1(plan, 16, rec)
    assert j5["verdict"] == j16["verdict"] == "pass" and j5["r_restore"] is None and j5["cost_cpu_h"] is None
    ps, rc = j5["computations"]["planning_stream"], j5["computations"]["recomputation"]
    assert (ps["verdict"], ps["figure"], ps["figure_cell"], ps["seed"], ps["reps_per_cell"]) == (
        "pass", 2331.0, "J=5,nbar=200,tau=0,rho0=0,pair=median", 20261027, 2000)
    assert (rc["verdict"], rc["seed_label"], rc["seed"], rc["reps_per_cell"], rc["undecided_cells"]) == (
        "pass", DT.CR2_RECOMPUTATION_LABEL, common.seed_for(DT.CR2_RECOMPUTATION_LABEL), 300_000, [])
    assert j5["figure"] == rc["figure"] == 2322.0 and j5["figure_interval"] == rc["figure_interval"]
    lo, hi = j5["figure_interval"]
    assert 2061 < lo < 2322 < hi < 2331 and j5["figure_cell"] == rc["figure_cell"] == ps["figure_cell"]
    assert sum(c["planning_stream"]["expected_count"] == 2331.0 for c in j5["cells"]) == 4      # both pairs x rho0
    assert sum(c["recomputation"]["expected_count"] == 2322.0 for c in j5["cells"]) == 4
    assert all(c["recomputation"]["verdict"] == "pass" for c in j5["cells"])
    oc = j5["operating_characteristic"]
    assert r3(oc["P(J = 5 check passes | size 0.05 in all 30), planning stream"]) == 0.991
    assert r3(oc["P('size not verified at J = 5' | nominal), planning stream"]) == 0.009
    assert r3(j16["operating_characteristic"]["P(J = 16 check passes | size 0.05 in all 30), planning stream"]) == 0.997
    lo_oc, hi_oc = oc["P(J = 5 check passes | size 0.05 in all 30), recomputation, range over the cells' 95% intervals"]
    assert lo_oc <= oc["P(J = 5 check passes | size 0.05 in all 30), recomputation"] <= hi_oc
    assert j16["figure"] == 3000.0 and j5["boundary"] == 2061
    line = DT._summary(DT._jsonable(j5))
    assert ": PASS (figure 2,322, 95% " in line
    assert line.endswith("at 300,000 replicates per cell: pass; planning stream 2,331: pass; boundary 2,061)")
    with pytest.raises(ValueError, match="fewer than 300,000"):
        DT.check_entry1(plan, 5, DT.CR2Run(plan.testable, 2000, {}, 0, "short"))


def test_entry1_verdicts_of_the_two_computations():
    """A check is 'undecided' when the two computations' verdicts differ: the planning stream fails a cell that the
    recomputation passes, or passes a cell whose recomputed interval straddles the boundary; the R of such a cell is
    that of the computation it does not pass, with its cost."""
    cell = (5, 200, 0)
    a = DT.check_entry1(planning_run({cell: 2060}, reps=3000, rest=3000), 5, recomputed_run({cell: 207_000}))
    comp = a["computations"]
    assert a["verdict"] == "undecided" and a["flag"] == ""
    assert (comp["planning_stream"]["verdict"], comp["recomputation"]["verdict"]) == ("fail", "pass")
    rs = [(r["R"], r["R_planning_stream"], "R_recomputation" in r) for r in a["r_restore"]]
    assert rs == [(3002, 3002, False)] * 4
    assert a["restorable"] is True
    assert a["cost_cpu_h"][0] == pytest.approx(4 * 2 * DT.replicate_seconds(5, 200, "O") / 3600)
    b = DT.check_entry1(planning_run(), 5, recomputed_run({cell: 206_500}))     # 2,060.02-2,069.97
    rc = b["computations"]["recomputation"]
    assert b["verdict"] == "undecided" and rc["verdict"] == "undecided" and len(rc["undecided_cells"]) == 4
    assert b["computations"]["planning_stream"]["verdict"] == "pass"
    assert b["figure_cell"] == "J=5,nbar=200,tau=0,rho0=0,pair=median" and b["figure"] == 2065.0
    rs = [(r["R"], "R_planning_stream" in r, r["R_recomputation"]) for r in b["r_restore"]]
    assert rs == [(3002, False, 3002)] * 4
    line = DT._summary(DT._jsonable(b))
    assert (": UNDECIDED (figure 2,065, 95% 2,060.02-2,069.97, at 300,000 replicates per cell: undecided; planning "
            "stream 2,331: pass; boundary 2,061); restore: ") in line


def test_entry1_boundary_count_and_failures():
    cell = (5, 200, 0)
    rec_ok = recomputed_run({cell: 207_000})                  # 0.69: 2,065.02-2,074.96, a pass in the whole interval
    ok = DT.check_entry1(planning_run({cell: 2061}, reps=3000, rest=3000), 5, rec_ok)
    assert ok["verdict"] == "pass" and ok["computations"]["planning_stream"]["figure"] == 2061.0
    ok2 = DT.check_entry1(planning_run({cell: 1374}), 5, rec_ok)                # 3,000 x 1,374 / 2,000 = 2,061
    assert ok2["verdict"] == "pass" and ok2["computations"]["planning_stream"]["figure"] == 2061.0
    # both computations fail: the planning stream at 2,060 of 3,000, the recomputation at 0.68 (2,034.98-2,045.01)
    bad = DT.check_entry1(planning_run({cell: 2060}, reps=3000, rest=3000), 5, recomputed_run({cell: 204_000}))
    assert bad["verdict"] == "fail" and bad["flag"] == "low-resolution" and bad["figure"] == 2040.0
    assert bad["computations"]["planning_stream"]["figure"] == 2060.0
    # the larger of ceil(2,061 / (2,060 / 3,000)) = 3,002 and ceil(2,061 / 0.678327), the recomputation's lower limit
    rs = [(r["R"], r["R_planning_stream"], r["R_recomputation"]) for r in bad["r_restore"]]
    assert rs == [(3039, 3002, 3039)] * 4
    sec = 39 * 4 * 5 * 1.0 * 1.92e-3 * 1.3
    assert bad["restorable"] is True and bad["cost_cpu_h"] == pytest.approx([4 * sec / 3600] * 2)
    assert ok["restorable"] is None and ok["cost_cpu_h"] is None
    low = DT.check_entry1(planning_run({cell: 900}), 5, recomputed_run({cell: 135_000}))     # decided fraction 0.45
    assert low["verdict"] == "fail" and all(r["R"] is None and "0.5" in r["reason"] for r in low["r_restore"])
    assert low["restorable"] is False and low["cost_cpu_h"] is None          # no R restores the check: no cost
    assert "no R restores the check" in DT._summary(DT._jsonable(low))
    # one cell that no R restores and one that R = 3,171 would (in the planning stream; the recomputation passes it):
    # still no R for the check, the cells keep theirs
    mixed = DT.check_entry1(planning_run({cell: 900, (5, 50, 0): 1300}), 5, recomputed_run({cell: 135_000}))
    assert mixed["verdict"] == "fail" and mixed["restorable"] is False and mixed["cost_cpu_h"] is None
    rs = {r["cell"]: r for r in mixed["r_restore"]}
    assert len(rs) == 8 and sorted(r["R"] or 0 for r in rs.values()) == [0] * 4 + [3171] * 4   # ceil(2,061 / 0.65)
    sec50 = 171 * 4 * 5 * 1.0 * 0.28e-3 * 1.3
    assert rs["J=5,nbar=50,tau=0,rho0=0,pair=low"]["cost_cpu_h"] == pytest.approx(sec50 / 3600)
    assert rs["J=5,nbar=200,tau=0,rho0=0.3,pair=median"]["R"] is None
    # the recomputation alone fails a cell whose interval reaches below 0.5 (0.4982-0.5018): no R restores it either
    half = DT.check_entry1(planning_run(), 5, recomputed_run({cell: 150_000}))
    assert half["verdict"] == "undecided" and half["restorable"] is False and half["cost_cpu_h"] is None
    assert all(r["R"] is None and r["R_recomputation"] is None for r in half["r_restore"])


# ----------------------------------------------------------------------------- entry 2
def test_entry2_planning_fractions_and_counts():
    q = DT.Q_UNIT
    assert q == pytest.approx(0.5325)
    f_b, f_i, f_ii = (DT.l_testable_fraction(DT.S1_STATE_Q[k]) for k in ("baseline", "i", "ii"))
    assert (r4(f_b), r4(f_i), r4(f_ii)) == (0.9788, 0.9585, 0.9792)
    assert [int(round(3000 * f)) for f in (f_b, f_i, f_ii)] == [2936, 2875, 2938]
    assert DT.l_testable_fraction(DT.S1_STATE_Q["iii"]) == f_b
    assert [int(500 * DT.l_testable_fraction([q] * 4, J)) for J in (8, 12, 16)] == [179, 430, 489]
    assert [r3(DT.q_at_count(J)) for J in (8, 12, 16)] == [0.418, 0.270, 0.200]
    assert r3(DT.l_testable_fraction([q] * 4, 5)) == 0.005
    assert DT.state_l_eligible(16, q) == pytest.approx(1 - stats.binom.cdf(4, 16, q))


def test_entry2_records_at_the_planning_values():
    named, veto = DT.check_entry2()
    assert len(named["cells"]) == 24 and len(veto["cells"]) == 42
    assert named["verdict"] == "pass" and veto["verdict"] == "pass" and veto["not_read"] == []
    assert named["figure_cell"].startswith("factor=i,") and int(named["figure"]) == 2875
    assert r4(named["operating_characteristic"]["P(24 named cells pass | size 0.05)"]) == 0.9974
    oc = veto["operating_characteristic"]
    assert r4(oc["P(no veto | size 0.05 in every cell read)"]) == 0.9981
    assert r4(oc["P(app.cond_l_inferential true | nominal)"]) == 0.9954
    assert r3(oc["P(true | one named cell at 0.075), largest over the named cells"]) == 0.024
    assert sorted({r3(v) for v in oc["P(veto | 0.075) of each veto cell read"].values()}) == [0.015, 0.023, 0.025]
    lo, hi = oc["licensing probability with one veto cell at 0.075 (smallest, largest)"]
    # key: 0.971-0.980 (0.97082 prints 0.971; the rounded named-cell factor 0.997 would give 0.97047, printed 0.970)
    assert (r4(lo), r4(hi)) == (0.9708, 0.9801) and (r3(lo), r3(hi)) == (0.971, 0.980)
    by_j = {}
    for c in veto["cells"]:
        by_j.setdefault((c["J"], c["pair"]), set()).add((c["n"], c["read"]))
    assert by_j == {(8, "median"): {(179, True)}, (8, "low"): {(179, True)}, (12, "median"): {(430, True)},
                    (12, "low"): {(430, True)}, (16, "low"): {(489, True)}}
    assert sum(c["J"] == 16 for c in veto["cells"]) == 6 and sum(c["pair"] == "low" for c in veto["cells"]) == 18
    # the entry states the pooled planning value 0.5325 for both detection pairs: every veto cell is computed at the
    # value of its own pair, no cell is listed, and the summary line is a plain pass
    assert DT.UNIT_L_ELIGIBILITY == {"median": DT.Q_UNIT, "low": DT.Q_UNIT}
    assert veto["unit_l_eligibility"] == {"median": DT.Q_UNIT, "low": DT.Q_UNIT}
    assert veto["not_computed_at_own_pair"] == [] and "not_computed_at_own_pair" not in veto["method"]
    assert "the pooled planning unit L-eligibility for both detection pairs" in veto["method"]
    line = DT._summary(DT._jsonable(veto))
    assert line.startswith("entry 2 (cond.l_scale_switch) veto cells: ")
    assert line.endswith(": PASS (figure 179.119, boundary 50)")
    # without the 6 low-pair J = 8 cells, at the planning counts (the key's 0.999)
    p36 = ((1 - DT.p_veto(179, 0.05)) ** 12 * (1 - DT.p_veto(430, 0.05)) ** 18 * (1 - DT.p_veto(489, 0.05)) ** 6)
    assert r4(p36) == 0.9987


def test_entry2_veto_cells_below_50_are_not_read():
    named, veto = DT.check_entry2({"median": DT.Q_UNIT, "low": 0.40})
    assert named["verdict"] == "pass"
    assert veto["verdict"] == "restated" and len(veto["not_read"]) == 6
    assert all(c.startswith("J=8,nbar=200,") and c.endswith("pair=low") for c in veto["not_read"])
    assert r4(veto["operating_characteristic"]["P(no veto | size 0.05 in every cell read)"]) == 0.9984
    assert veto["unit_l_eligibility"] == {"median": DT.Q_UNIT, "low": 0.40}
    assert veto["not_computed_at_own_pair"] == [] and "not_computed_at_own_pair" not in veto["method"]
    assert "pooled planning" not in veto["method"]                        # values given by hand, not the entry's
    assert "of the median pair" not in DT._summary(DT._jsonable(veto))
    _, all_low = DT.check_entry2({"median": 0.15, "low": 0.15})
    assert all_low["verdict"] == "restated" and len(all_low["not_read"]) == 42
    assert all_low["not_computed_at_own_pair"] == []                      # a low-pair value given, equal or not
    _, unstated = DT.check_entry2({"median": 0.40, "low": None})          # None: no value stated at that pair
    assert unstated["unit_l_eligibility"] == {"median": 0.40, "low": 0.40}
    assert len(unstated["not_computed_at_own_pair"]) == 18 and len(unstated["not_read"]) == 18   # every J = 8 cell
    assert "; not read: 18 cells; 18 low-pair cells at the unit L-eligibility of the median pair (no low-pair " \
        "value given; " in DT._summary(DT._jsonable(unstated))
    # the low pair without a value at the planning value of the median pair: the same counts as the stated values
    # give, with the 18 low-pair cells listed in the record, its method and its summary line
    _, listed = DT.check_entry2({"median": DT.Q_UNIT, "low": None})
    assert listed["verdict"] == "pass" and listed["figure"] == DT.check_entry2()[1]["figure"]
    assert listed["not_computed_at_own_pair"] == [c["cell"] for c in listed["cells"] if c["pair"] == "low"]
    assert "no value is given at the low pair" in listed["method"] and "pooled planning" not in listed["method"]
    assert DT._summary(DT._jsonable(listed)).endswith(
        ": PASS (figure 179.119, boundary 50); 18 low-pair cells at the unit L-eligibility of the median pair (no "
        "low-pair value given; not read below 0.418 / 0.270 / 0.200 at J = 8 / 12 / 16)")
    with pytest.raises(ValueError, match="of the median pair must be given"):
        DT.check_entry2({"median": None, "low": 0.5})
    lic = "licensing probability with one veto cell at 0.075 (smallest, largest)"
    assert all_low["operating_characteristic"][lic] is None


def test_entry2_boundary_count_and_failures(monkeypatch):
    monkeypatch.setattr(DT, "q_at_count", lambda J, *a, **k: 0.0)        # a constant fraction has no root
    monkeypatch.setattr(DT, "l_testable_fraction", lambda qs, J=16: 2003 / 3000)
    named, _ = DT.check_entry2()
    assert named["verdict"] == "pass" and named["figure"] == 2003.0
    monkeypatch.setattr(DT, "l_testable_fraction", lambda qs, J=16: 2002.9 / 3000)
    named, _ = DT.check_entry2()
    assert named["verdict"] == "fail" and {r["R"] for r in named["r_restore"]} == {3001}
    sec = 1 * 4 * 16 * 0.3 * 1.92e-3 * 1.3
    assert named["r_restore"][0]["cost_cpu_h"] == pytest.approx(sec / 3600)
    assert named["restorable"] is True
    assert named["cost_cpu_h"][0] == pytest.approx(sum(r["cost_cpu_h"] for r in named["r_restore"]))
    monkeypatch.setattr(DT, "l_testable_fraction", lambda qs, J=16: 0.4)
    named, _ = DT.check_entry2()
    assert named["verdict"] == "fail" and all(r["R"] is None for r in named["r_restore"])
    assert named["restorable"] is False and named["cost_cpu_h"] is None


@pytest.mark.parametrize("q", [0.10, 0.12])
def test_entry2_named_cells_below_every_passing_count(q):
    """At a unit L-eligibility of 0.10 or 0.12 the S0 named cells expect fewer than 48 L-testable replicates of
    3,000 (no event count passes there, P(pass) = 0): the check fails with its figure, no R and no cost, and the
    one-named-cell figure is 0 (the products without each cell multiplied out, not divided)."""
    assert DT.x_pass(47) == -1 and DT.x_pass(48) == 0
    named, veto = DT.check_entry2({"median": q, "low": q})
    s0 = [c for c in named["cells"] if c["design"] == "sim.cond_s0"]
    assert len(s0) == 12 and all(c["n"] < 48 and not c["pass"] for c in s0)
    assert all(c["pass"] for c in named["cells"] if c["design"] == "sim.cond_s1")      # q of S1 is the planning one
    assert named["verdict"] == "fail" and named["figure_cell"].startswith("J=16,") and named["figure"] < 48
    assert named["restorable"] is False and named["cost_cpu_h"] is None
    assert {r["cell"] for r in named["r_restore"]} == {c["cell"] for c in s0}
    assert named["operating_characteristic"]["P(24 named cells pass | size 0.05)"] == 0.0
    oc = veto["operating_characteristic"]
    assert veto["verdict"] == "restated" and len(veto["not_read"]) == 42
    assert oc["P(true | one named cell at 0.075), largest over the named cells"] == 0.0
    assert oc["P(no veto | size 0.05 in every cell read)"] == 1.0


def test_leave_one_out_products():
    assert DT.leave_one_out([0.5, 0.0, 0.8]) == [0.0, 0.4, 0.0]
    assert DT.leave_one_out([0.9, 0.8]) == pytest.approx([0.8, 0.9]) and DT.leave_one_out([]) == []
    assert DT.leave_one_out([0.7]) == [1.0]


# ----------------------------------------------------------------------------- entry 3
def test_entry3_threshold_of_the_fdp_sd():
    """0.0690: the largest SD with P(pass | FDR 0.05) >= 0.95 on the planning grid (0.01 to 0.2 by 0.0005); the
    closed form gives 0.06935; both print 0.069."""
    grid = np.arange(0.01, 0.2, 0.0005)
    s_grid = max(s for s in grid if DT.p_boot(100, 0.05, s) >= 0.95)
    assert round(s_grid, 4) == 0.0690
    thr = DT.sd_threshold()
    assert r4(thr) == 0.0694 and round(thr, 5) == 0.06935 and r3(thr) == r3(s_grid) == 0.069
    assert DT.p_boot(100, 0.05, thr) == pytest.approx(0.95)
    assert r3(DT.p_boot(100, 0.075, 0.05)) == 0.025
    assert r4(DT.sd_threshold(128)) == 0.0785 and DT.r_needed(0.0782) == 128 and DT.r_needed(0.05) <= 100


def test_entry3_at_every_j_star():
    recs = DT.check_entry3(DT.E1_STATED, {"design_edge_sets": {"path": "x", "sha256": "y"}})
    assert len(recs) == 8
    t = {(r["j_star"], r["cell"]): r for r in recs}
    assert [t[(J, "T2")]["design"]["nonnull_edges"] for J in DT.J_STARS] == [632, 630, 565, 311]
    assert [t[(J, "T3")]["design"]["nonnull_edges"] for J in DT.J_STARS] == [1264, 1260, 1129, 622]
    assert [t[(J, "T2")]["design"]["expected_calls"] for J in DT.J_STARS] == [158, 157.5, 141.25, 77.75]
    assert [r3(t[(J, "T2")]["figure"]) for J in DT.J_STARS] == [0.055, 0.055, 0.058, 0.078]
    assert [r3(t[(J, "T3")]["figure"]) for J in DT.J_STARS] == [0.039, 0.039, 0.041, 0.055]
    p2 = [t[(J, "T2")]["operating_characteristic"]["P(T2 passes | FDR 0.05) at R = 100"] for J in DT.J_STARS]
    assert [r3(p) for p in p2] == [0.995, 0.995, 0.991, 0.892]
    assert [t[k]["verdict"] for k in sorted(t)] == ["pass"] * 6 + ["fail", "pass"]   # (16, T2) fails
    f = t[(16, "T2")]
    assert f["flag"] == "low-resolution" and r3(f["design"]["design_effect_at_threshold"]) == 7.873
    (res,) = f["r_restore"]
    assert res["R"] == 128 and r4(res["sd_threshold_at_R"]) == 0.0785 and r3(res["p_pass_at_R"]) == 0.951
    # the raise is paid at whatever J* results: 0.024 / 0.049 CPU-h at J* = 16 / 5 at the planning 0.5 ms per fit (the
    # key's figures); the 3 ms fit cost is a sensitivity (6 x), under its own name and not the top of that range
    by_j = res["cost_cpu_h_at_each_j_star"]
    assert [r4(by_j[str(J)]) for J in DT.J_STARS] == [0.0491, 0.0490, 0.0439, 0.0242]
    assert by_j["16"] == pytest.approx(28 * 6222 * 0.5e-3 / 3600)
    assert by_j["5"] == pytest.approx(28 * 12638 * 0.5e-3 / 3600)
    assert f["cost_cpu_h"] == res["cost_cpu_h"] == [by_j["16"], by_j["5"]]
    assert [r3(c) for c in f["cost_cpu_h"]] == [0.024, 0.049] and [r4(c) for c in f["cost_cpu_h"]] == [0.0242, 0.0491]
    sens = res["cost_cpu_h_at_3ms_sensitivity"]
    assert sens == pytest.approx([6 * c for c in f["cost_cpu_h"]]) and [r4(c) for c in sens] == [0.1452, 0.2949]
    assert "cost_cpu_h_at_3ms_sensitivity" in f["method"] and "to the largest at 3 ms" not in f["method"]
    assert f["inputs"] == {"design_edge_sets": {"path": "x", "sha256": "y"}} and f["design"]["e1_stated"] == 6222
    de20 = {J: DT.fdp_sd(DT.E1_STATED[J], 0.05, 20)["sd"] for J in DT.J_STARS}
    assert [r3(DT.p_boot(100, 0.05, de20[J])) for J in DT.J_STARS] == [0.897, 0.896, 0.862, 0.619]


# ----------------------------------------------------------------------------- pinned-input reader
@pytest.fixture
def pinning(monkeypatch):
    """A stand-in for sagmb.data.pinning: ``pinned_path`` returns the path it is given and records it, and refuses
    the file names put in ``refuse``."""
    mod = types.ModuleType("sagmb.data.pinning")
    mod.calls, mod.refuse = [], set()

    def pinned_path(path):
        mod.calls.append(Path(path))
        if Path(path).name in mod.refuse:
            raise ValueError(f"{Path(path).name}: sha256 differs from sim_design_inputs.csv")
        return Path(path)

    mod.pinned_path = pinned_path
    monkeypatch.setitem(sys.modules, "sagmb.data.pinning", mod)
    monkeypatch.setattr(sagmb.data, "pinning", mod, raising=False)
    return mod


def _edge_sets(path: Path, e1=None) -> Path:
    e1 = DT.E1_STATED if e1 is None else e1
    rows = [{"dataset": "immune", "edge_set": "E1", "universe_threshold": 0.1, "j_min": J, "n_pairs": n}
            for J, n in e1.items()]
    rows += [{"dataset": "immune", "edge_set": "E1 any state", "universe_threshold": 0.1, "j_min": 5, "n_pairs": 1},
             {"dataset": "kidney", "edge_set": "E1", "universe_threshold": 0.1, "j_min": 5, "n_pairs": 2},
             {"dataset": "immune", "edge_set": "E_ref", "universe_threshold": 0.05, "j_min": None, "n_pairs": 3}]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_e1_sizes_through_the_reader(tmp_path, pinning):
    p = _edge_sets(tmp_path / "design_edge_sets.csv")
    e1, rec = DT.e1_sizes(p)
    assert e1 == DT.E1_STATED and pinning.calls == [p]
    assert rec == {"design_edge_sets": {"path": "design_edge_sets.csv", "sha256": common.sha256_file(p)}}
    q = _edge_sets(tmp_path / "short" / "design_edge_sets.csv", {5: 100, 8: 200, 12: 300})
    with pytest.raises(DT.InputRefused, match="0 rows 'E1' of immune at J = 16"):
        DT.e1_sizes(q)


def _set_cell(path: Path, col: str, value, J: int | None = 5, edge_set: str = "E1") -> Path:
    """Write ``value`` into column ``col`` of the immune row ``edge_set`` (at j_min = J unless J is None)."""
    df = pd.read_csv(path).astype(object)
    m = (df["dataset"] == "immune") & (df["edge_set"] == edge_set)
    if J is not None:
        m &= pd.to_numeric(df["j_min"], errors="coerce") == J
    assert int(m.sum()) == 1
    df.loc[m, col] = value
    df.to_csv(path, index=False)
    return path


def test_e1_sizes_refuses_a_malformed_table(tmp_path, pinning):
    """A table without a column, or whose E1 count is empty, not a number, not a positive integer or too small for a
    non-null edge in T2, is refused (InputRefused, not a KeyError or ValueError); a j_min or threshold that is not a
    number matches nothing, so an unrelated row with one is ignored and an E1 row with one is missing."""
    for col in ("j_min", "n_pairs", "universe_threshold"):
        p = _edge_sets(tmp_path / col / "design_edge_sets.csv")
        pd.read_csv(p).drop(columns=[col]).to_csv(p, index=False)
        with pytest.raises(DT.InputRefused, match=rf"design_edge_sets.csv: no column \['{col}'\]"):
            DT.e1_sizes(p)
    for name, value, msg in (("empty", None, "is empty or not a number"), ("text", "many", "is empty or not a number"),
                             ("half", 12638.5, "is not a positive integer count"),
                             ("zero", 0, "is not a positive integer count"),
                             ("negative", -5, "is not a positive integer count")):
        p = _set_cell(_edge_sets(tmp_path / name / "design_edge_sets.csv"), "n_pairs", value)
        with pytest.raises(DT.InputRefused, match=f"n_pairs of 'E1' at J = 5 {msg}"):
            DT.e1_sizes(p)
    p = _edge_sets(tmp_path / "nine" / "design_edge_sets.csv", {**DT.E1_STATED, 5: 9})
    with pytest.raises(DT.InputRefused, match=r"\|E1\| = 9 at J = 5 gives T2 no non-null edge"):
        DT.e1_sizes(p)                                               # 0.05 x 9 = 0.45 rounds to 0 edges
    p = _edge_sets(tmp_path / "ten" / "design_edge_sets.csv", {**DT.E1_STATED, 5: 10})
    assert DT.e1_sizes(p)[0][5] == 10                                # one non-null edge in T2 and in T3
    p = _set_cell(_edge_sets(tmp_path / "other" / "design_edge_sets.csv"), "universe_threshold", "x", None, "E_ref")
    assert DT.e1_sizes(p)[0] == DT.E1_STATED                         # a row that the check does not read
    p = _set_cell(_edge_sets(tmp_path / "own" / "design_edge_sets.csv"), "j_min", "eight", 8)
    with pytest.raises(DT.InputRefused, match="0 rows 'E1' of immune at J = 8"):
        DT.e1_sizes(p)


def test_the_reader_refuses(tmp_path, pinning, monkeypatch):
    p = _edge_sets(tmp_path / "design_edge_sets.csv")
    pinning.refuse.add("design_edge_sets.csv")
    with pytest.raises(DT.InputRefused, match="refused by the pinned-input reader.*sha256 differs"):
        DT.e1_sizes(p)
    with pytest.raises(DT.InputRefused, match="refused"):
        DT.run(entries=[3], tables=tmp_path)
    monkeypatch.setitem(sys.modules, "sagmb.data.pinning", None)          # no reader: import fails
    monkeypatch.delattr(sagmb.data, "pinning", raising=False)
    with pytest.raises(DT.InputRefused, match="no pinned-input reader"):
        DT.pinned_input(p)


def test_committed_edge_sets_hold_the_stated_e1_sizes():
    """The S1 values the key states (|E1| = 12,638 / 12,597 / 11,290 / 6,222) are the committed table's."""
    df = pd.read_csv(common.TABLES / "design_edge_sets.csv")
    m = (df["dataset"] == "immune") & (df["edge_set"] == "E1") & np.isclose(df["universe_threshold"], 0.1)
    got = {int(r.j_min): int(r.n_pairs) for r in df[m].itertuples()}
    assert got == DT.E1_STATED


# ----------------------------------------------------------------------------- entry 6
def test_entry6_raise_and_constant():
    assert DT.THETA_S_CONSTANT == math.ceil(1051 * 6.9) == 7252
    got = {s: DT.theta_s_restore(s) for s in (0.45, 0.40, 0.35)}
    assert [got[s]["R"] for s in got] == [252, 284, 324]
    assert [got[s]["extra_datasets"] for s in got] == [2, 34, 74]
    costs = [[DT.half_up(c, 2) for c in got[s]["cost_cpu_h"]] for s in got]
    assert costs == [[0.04, 0.09], [0.76, 1.54], [1.66, 3.36]]
    assert all(got[s]["n_eff_at_R"] >= 1051 and got[s]["p_pass_at_R_integer_proxy"] >= 0.90 for s in got)


def test_entry6_pass_probabilities():
    ne = {s: DT.pool_n_eff(250, s) for s in (0.5, 0.45, 0.40, 0.453, 0.4533)}
    assert round(ne[0.453], 2) == 1050.43 and round(ne[0.4533], 2) == 1051.13
    assert [r3(DT.pass_proxy(ne[s])) for s in (0.5, 0.45, 0.40)] == [0.937, 0.906, 0.857]
    assert r4(DT.pass_proxy(ne[0.453])) == 0.8967 and r4(DT.pass_proxy(ne[0.4533])) == 0.9177
    assert DT.half_up(DT.pass_continuous(ne[0.453], "normal"), 5) == 0.90952
    assert DT.half_up(DT.pass_continuous(ne[0.453], "beta"), 5) == 0.90492
    s90 = {law: brentq(lambda s: DT.pass_continuous(DT.pool_n_eff(250, s), law) - 0.90, 0.40, 0.50)
           for law in ("normal", "beta")}
    assert DT.half_up(s90["normal"], 5) == 0.43942 and DT.half_up(s90["beta"], 5) == 0.44539
    with pytest.raises(ValueError):
        DT.pass_continuous(1000, "uniform")


def _shares(q_tf, q_tgt, q_tf_e2=None):
    return {"q_tf": q_tf, "q_tgt": q_tgt, "q_tf_e2": q_tf if q_tf_e2 is None else q_tf_e2, "n_screened_tfs": 1,
            "n_e2_pairs": 1, "n_e2_tfs": 1, "n_e2_targets": 1, "n_eref_pairs": 1, "n_eref_pairs_detected": 1,
            "n_screened_genes": 2}


def test_entry6_trigger_boundary():
    at = DT.check_entry6(_shares(2 * 0.453, 1.0), {})
    assert at["figure"] == 0.453 and at["verdict"] == "pass" and at["r_restore"] is None   # not < 0.453
    below = DT.check_entry6(_shares(2 * 0.453 - 1e-9, 1.0), {})
    assert below["verdict"] == "fail" and below["r_restore"][0]["R"] == 251 and below["flag"].startswith("low-res")
    plan = DT.check_entry6(_shares(0.9, 1.0), {})            # the planning screen-pass share 0.9: s = 0.45
    assert plan["verdict"] == "fail" and plan["r_restore"][0]["R"] == 252
    assert [DT.half_up(c, 2) for c in plan["cost_cpu_h"]] == [0.04, 0.09]
    assert r3(plan["operating_characteristic"]["P(pass | 0.05) at R = 250, integer proxy"]) == 0.906
    alt = DT.check_entry6(_shares(0.98, 0.98, q_tf_e2=0.90), {})
    assert alt["verdict"] == "pass" and alt["reading"]["verdict_alternative"] == "fail"
    assert alt["reading"]["s_f1_alternative"] == pytest.approx(0.5 * 0.90 * 0.98)


def _fixture_genes():
    """dataset_genes (column order) and gene_temporal of a small lineage; see test_screen_pass_shares."""
    dg = pd.DataFrame({
        "col": range(9),
        "ensembl_id": [f"ENSG{i:02d}" for i in range(9)],
        "symbol": ["TFA", "TFB", "TGA", "TGB", "TGC", "TFC", "NOTF", "TGD", "TFD"],
        "feature_name": ["TFA", "TFB", "TGA", "TGB", "TGC", "TFC", "NOTF", "TGD", "TFD"],
        "is_tf": [True, True, False, False, False, True, False, False, True],
        "in_U_10pct": [True, True, True, True, False, True, True, True, True]})
    gt = pd.DataFrame({
        "ensembl_id": ["ENSG00", "ENSG01", "ENSG02", "ENSG03", "ENSG04", "ENSG05", "ENSG06", "ENSG08"],
        "is_tf": [True, True, False, False, False, True, False, True],
        "n_nonzero": [30, 10, 12, 9, 50, 40, 50, 60],
        "n_cells": [100] * 8,
        "detect_frac": [0.30, 0.10, 0.12, 0.09, 0.50, 0.40, 0.50, 0.60],
        "r2_t": [0.05, 0.011, 0.010, 0.2, 0.2, 0.02, 0.1, np.nan]})
    refs = pd.DataFrame([("TFA", "TGA"), ("TFA", "TGB"), ("TFB", "TGA"), ("TFB", "TFA"), ("TFA", "TFA"),
                         ("TFA", "TGC"), ("NOTF", "TGA"), ("TFA", "TGD"), ("TFD", "TGA"), ("TFA", "UNKNOWN")],
                        columns=["tf_symbol", "target_symbol"])
    return dg, gt, refs


def test_screen_pass_shares():
    """Screened: TFA, TFB (10 of 100: the integer rule), TGA (R2_t exactly 0.01), TGC (outside U), TFC, NOTF; not:
    TGB (9 of 100), TFD (NaN R2_t), TGD (no row).  E2 = TFA-TGA, TFB-TGA, TFB-TFA (TF != target; NOTF is not a
    Lambert TF; TGC outside U)."""
    dg, gt, refs = _fixture_genes()
    sh = DT.screen_pass_shares(gt, dg, refs)

    def phi(d, r):
        return stats.norm.cdf((d - 0.10) / 0.01) * stats.norm.cdf((r - 0.01) / 0.003)

    tfa, tfb, tfc, tga = phi(0.30, 0.05), phi(0.10, 0.011), phi(0.40, 0.02), phi(0.12, 0.010)
    assert sh["q_tf"] == pytest.approx((tfa + tfb + tfc) / 3)
    assert sh["q_tgt"] == pytest.approx((tga + tfa) / 2)
    assert sh["q_tf_e2"] == pytest.approx((tfa + tfb) / 2)
    assert (sh["n_screened_tfs"], sh["n_e2_pairs"], sh["n_e2_tfs"], sh["n_e2_targets"]) == (3, 3, 2, 2)
    assert (sh["n_eref_pairs"], sh["n_eref_pairs_detected"], sh["n_screened_genes"]) == (6, 4, 6)
    assert tfb == pytest.approx(0.5 * stats.norm.cdf(1 / 3))
    with pytest.raises(DT.InputRefused, match="column order"):
        DT.screen_pass_shares(gt, dg.iloc[::-1], refs)
    with pytest.raises(DT.InputRefused, match="twice"):
        DT.screen_pass_shares(pd.concat([gt, gt.iloc[:1]]), dg, refs)
    none = gt.assign(r2_t=0.0)
    with pytest.raises(DT.InputRefused, match="no screened TF"):
        DT.screen_pass_shares(none, dg, refs)


# ----------------------------------------------------------------------------- entries 10, 11 and 13
C4_TEXTS = {
    10: ("Candidate 0.15 passes with 0.95, candidate 0.10 with 0.19; one unit at 0.075 licenses floor <= 0.15 with "
         "0.88 and the veto fires with 0.02; P(none) is 0.004. Low resolution: candidate 0.10."),
    11: ("P(pi = 0.05) = 0.90 at a floor of 0.25, and 0.97 at 0.10; one unit leaves it at 0.94. Low-protection: one "
         "unit."),
    13: "P(testable) = 0.95 at a floor of 0.25. Low resolution at a floor of 0.25.",
    1: "P(rung passes) = 0.997.",
}


@pytest.fixture
def c4_report(tmp_path):
    """A report that the harness of the arithmetic test writes on synthetic texts (one entry module): entry 10 a
    nominal figure that meets and one that misses (a listed case), a protection figure that misses (not listed), one
    that meets and a figure without a role; entry 11 a nominal Monte Carlo figure that straddles 0.90, one whose
    recomputation raises and a protection figure that misses (listed); entry 13 a nominal figure that meets although
    its case is listed, and no protection figure; entry 1 a nominal figure."""
    H = pytest.importorskip("sim_arithmetic.harness")
    texts = {H.POLICY: "; ".join(dict.fromkeys(t.anchor for t in H.THRESHOLDS.values())),
             H.REGISTER: {"entries": [{"entry": e, "operating_characteristic": t} for e, t in C4_TEXTS.items()]}}
    reg = H.Registry("entries_c4toy")

    def fig(fid, entry, anchor, printed, value, role=None, case=None, kind="exact"):
        reg.figure(fid, key=H.REGISTER, field=H.entry_field(entry), anchor=anchor, printed=printed, kind=kind,
                   recompute=value if callable(value) else (lambda ctx, v=value: v), entry=entry, role=role,
                   case=case)

    def straddles(ctx):
        ctx.rng()
        return H.MonteCarlo(0.90, 0.899, 0.901, H.MIN_DRAWS, 0.0005, "synthetic")

    def raises(ctx):
        raise ZeroDivisionError("synthetic")

    fig("c10.n1", 10, "passes with 0.95", "0.95", 0.951, "nominal")
    fig("c10.n2", 10, "candidate 0.10 with 0.19", "0.19", 0.19, "nominal", "candidate 0.10")
    fig("c10.p1", 10, "floor <= 0.15 with 0.88", "0.88", 0.88, "one_cell", "one unit")
    fig("c10.p2", 10, "the veto fires with 0.02", "0.02", 0.02, "one_cell")
    fig("c10.other", 10, "P(none) is 0.004", "0.004", 0.004)
    fig("c11.n1", 11, "= 0.90 at a floor of 0.25", "0.90", straddles, "nominal", kind="monte_carlo")
    fig("c11.n2", 11, "and 0.97 at 0.10", "0.97", raises, "nominal")
    fig("c11.p1", 11, "leaves it at 0.94", "0.94", 0.94, "one_cell", "one unit")
    fig("c13.n1", 13, "P(testable) = 0.95", "0.95", 0.95, "nominal", "floor 0.25")
    fig("e1.n1", 1, "P(rung passes) = 0.997", "0.997", 0.997, "nominal")
    reg.flags(10, low_resolution={"candidate 0.10": "Low resolution: candidate 0.10"})
    reg.flags(11, low_protection={"one unit": "Low-protection: one unit"})
    reg.flags(13, low_resolution={"floor 0.25": "Low resolution at a floor of 0.25"})
    reg.flags(1)
    run = H.Run(H.KeySource("key_dir", texts, "synthetic", {"keys_toy.json": "0" * 64}))
    run.check(reg)
    return run.write(tmp_path / "report" / "arithmetic_report.json")


def test_c4_records_copy_the_report(c4_report):
    """Per entry one record of its nominal and one of its protection figures: each figure with a flag role copied as
    the report holds it (figures of other entries and without a role are not); 'fail' with a miss and the list's
    flag, 'undecided' with a straddling or unevaluated figure or without a figure, 'pass' when every figure meets;
    the misses outside the entry's flag lists and the listed cases that meet are named; no R."""
    rep = json.loads(c4_report.read_text())
    report, rec = DT.read_arithmetic_report(c4_report)
    assert report == rep and rec == {"path": "arithmetic_report.json", "sha256": common.sha256_file(c4_report)}
    recs = [r for e in DT.C4_ENTRIES for r in DT.check_c4(report, e, {"arithmetic_report": rec})]
    assert [(r["entry"], r["verdict"], r["flag"]) for r in recs] == [
        (10, "fail", "low-resolution"), (10, "fail", "low-protection"), (11, "undecided", ""),
        (11, "fail", "low-protection"), (13, "pass", ""), (13, "undecided", "")]
    assert [[f["id"] for f in r["figures"]] for r in recs] == [
        ["c10.n1", "c10.n2"], ["c10.p1", "c10.p2"], ["c11.n1", "c11.n2"], ["c11.p1"], ["c13.n1"], []]
    by_id = {r["id"]: r for r in rep["records"]}
    assert all(f == by_id[f["id"]] for r in recs for f in r["figures"])          # as the report holds them
    assert [(f["flag"], f["flag_check"]) for f in recs[0]["figures"] + recs[1]["figures"]] == [
        ("meets", "consistent"), ("misses", "consistent"), ("misses", "missing flag"), ("meets", "consistent")]
    k = [r["classification"] for r in recs]
    assert (k[0]["misses"], k[0]["meets"], k[0]["new_flags"]) == (["c10.n2"], ["c10.n1"], [])
    assert (k[1]["misses"], k[1]["new_flags"]) == (["c10.p1"], ["c10.p1"])
    assert (k[2]["undecided"], k[2]["not_classified"]) == (["c11.n1"], ["c11.n2"])
    assert k[2]["comparison"] == {"undecided": 1, "error": 1}
    assert k[2]["flag_check"] == {"undecided": 1, "not evaluated": 1}
    assert (k[3]["misses"], k[3]["new_flags"]) == (["c11.p1"], [])
    assert k[4]["listed_but_meets"] == ["c13.n1"] and k[5]["figures"] == 0
    assert [r["boundary"] for r in recs] == [{"nominal": 0.9}, {"one_cell": 0.1}] * 3
    assert [r["rule_key"] for r in recs[::2]] == ["assoc.reliability_floor_rule", "assoc.m_latent_rule",
                                                  "assoc.partial_rule"]
    assert recs[0]["flag_problems"] == recs[1]["flag_problems"] == [{
        "module": "entries_c4toy",
        "problem": "entry 10: c10.p1 misses the one_cell threshold 0.10 but case 'one unit' is not in low_protection"}]
    assert recs[4]["flag_problems"][0]["problem"].startswith("entry 13: low_resolution case 'floor 0.25' lists")
    assert recs[2]["flag_problems"] == [] and all(r["cross_module_problems"] == [] for r in recs)
    assert [x["entry_figures_without_role"] for x in k] == [1, 1, 0, 0, 0, 0]          # c10.other, counted only
    assert all(r["r_restore"] is None and r["restorable"] is None and r["cost_cpu_h"] is None for r in recs)
    assert all(r["figure"] is None and r["inputs"] == {"arithmetic_report": rec} for r in recs)
    assert recs[0]["operating_characteristic"] == {"c10.n1": [0.951], "c10.n2": [0.19]}
    line = DT._summary(DT._jsonable(recs[1]))
    assert line.startswith("entry 10 (assoc.reliability_floor_rule) protection figures of the C4 model")
    assert line.endswith(": FAIL (figures 2: misses 1, undecided 0, not classified 0; misses outside the entry's "
                         "flag lists 1); flag problems in the report: 1")
    assert "; listed cases that meet their threshold: 1; " in DT._summary(DT._jsonable(recs[4]))


def test_c4_records_name_the_cross_module_problems_of_the_entry(c4_report):
    """A rule over the entry modules goes to the records of the entry it names, or of the entry whose figure with a
    flag role two modules register (as the harness words it); a figure without a role, an id that only begins like
    one of the entry's, and the figures of other entries do not attach it.  When two modules register an id, the
    records keep both figures, each named 'id (module)' in their maps and lists; the other ids keep their names."""
    rep = json.loads(c4_report.read_text())
    probs = ["figure 'c10.n1' is registered by entries_c4toy and entries_other",
             "figure 'c10.n10' is registered by entries_a and entries_b",
             "figure 'c10.other' is registered by entries_c4toy and entries_other",
             "the flag lists of entry 11 are declared by entries_a and entries_b",
             "entry 13: figures with a role in ['entries_other'], its flag lists in entries_c4toy",
             "figure 'e1.n1' is registered by entries_a and entries_b"]
    rep["cross_module_problems"] = probs
    recs = {e: DT.check_c4(rep, e, {}) for e in DT.C4_ENTRIES}
    got = {e: [r["cross_module_problems"] for r in rs] for e, rs in recs.items()}
    assert got == {10: [probs[:1]] * 2, 11: [probs[3:4]] * 2, 13: [probs[4:5]] * 2}
    assert DT._summary(DT._jsonable(recs[11][0])).endswith("; cross-module problems in the report: 1")
    assert "cross-module" not in DT._summary(DT._jsonable(DT.check_c4(json.loads(c4_report.read_text()), 11, {})[0]))
    # c10.n1 of a second module without flag lists, as the harness writes it: 0.80 misses the nominal threshold
    c10 = next(r for r in rep["records"] if r["id"] == "c10.n1")
    rep["records"].append(dict(c10, module="entries_other", recomputed=[0.8], rounded=["0.80"], verdict="changed",
                               message="rounds to 0.80 at 0.01, printed 0.95", flag="misses",
                               flag_check="no flag lists"))
    nominal, protection = DT.check_c4(rep, 10, {})
    assert [(f["id"], f["module"], f["recomputed"]) for f in nominal["figures"]] == [
        ("c10.n1", "entries_c4toy", [0.951]), ("c10.n2", "entries_c4toy", [0.19]), ("c10.n1", "entries_other", [0.8])]
    assert nominal["operating_characteristic"] == {"c10.n1 (entries_c4toy)": [0.951], "c10.n2": [0.19],
                                                   "c10.n1 (entries_other)": [0.8]}
    k = nominal["classification"]
    assert (k["misses"], k["meets"], k["new_flags"]) == (
        ["c10.n2", "c10.n1 (entries_other)"], ["c10.n1 (entries_c4toy)"], ["c10.n1 (entries_other)"])
    assert nominal["verdict"] == "fail" and nominal["cross_module_problems"] == probs[:1]
    assert protection["operating_characteristic"] == {"c10.p1": [0.88], "c10.p2": [0.02]}
    assert protection["classification"]["new_flags"] == ["c10.p1"]


def test_c4_records_hold_the_threshold_problems_of_their_module(c4_report):
    """A threshold problem (the policy text does not state a threshold of the harness) goes to both records of every
    entry whose figures the module that reports it registers; one of another module, or whose module is not text,
    goes to none, and the latter raises nothing."""
    rep = json.loads(c4_report.read_text())
    mine = {"module": "entries_c4toy", "problem": "threshold: synthetic"}
    rep["flag_problems"] = [mine, {"module": "entries_other", "problem": "threshold: synthetic"},
                            {"module": ["entries_c4toy"], "problem": "threshold: synthetic"}]
    for e in DT.C4_ENTRIES:
        assert [r["flag_problems"] for r in DT.check_c4(rep, e, {})] == [[mine], [mine]], e


@pytest.mark.parametrize("check, new", [("missing flag", True), ("wrong list", True), ("no flag lists", True),
                                        ("consistent", False)])
def test_c4_new_flags_are_the_misses_their_list_does_not_hold(c4_report, check, new):
    """A miss is a new flag unless the entry's list of its kind holds its case ('consistent'): a case missing from the
    lists, listed in the other list, or an entry without lists; the verdict is 'fail' either way."""
    rep = json.loads(c4_report.read_text())
    rep["records"] = [dict(r, flag_check=check) if r["id"] == "c10.p1" else r for r in rep["records"]]
    _, protection = DT.check_c4(rep, 10, {})
    assert protection["verdict"] == "fail" and protection["classification"]["misses"] == ["c10.p1"]
    assert protection["classification"]["new_flags"] == (["c10.p1"] if new else [])


def _write(path: Path, obj) -> Path:
    path.write_text(obj if isinstance(obj, str) else json.dumps(obj))
    return path


def test_c4_report_refusals(tmp_path, c4_report):
    """A file that is not readable, not JSON or not a report (or whose problem lists are not lists), a report of
    format 1 (whose records may hold local paths), with other thresholds, without an entry's figures, with a figure
    without a field, with an id or module that is not text, with a role that is not text or not a flag role or with
    a flag the harness does not write, or with a figure that it holds twice for one module (the records could not
    tell the two apart), is refused (InputRefused), not left to raise a TypeError or to drop a figure."""
    rep = json.loads(c4_report.read_text())

    def edit(fid, f):
        return {**rep, "records": [f(r) if r["id"] == fid else r for r in rep["records"]]}

    cases = [
        (tmp_path / "absent.json", "absent.json: not readable"),
        (_write(tmp_path / "text.json", "no JSON"), "text.json: not a JSON file"),
        (_write(tmp_path / "list.json", [1]), "list.json: not a report of the arithmetic test"),
        (_write(tmp_path / "old.json", {**rep, "format": 1}), "report format 1; this module reads format 2 and later"),
        (_write(tmp_path / "lists.json", {**rep, "flag_problems": 5, "load_errors": {}}),
         "lists.json: not a report of the arithmetic test (not a list: flag_problems, load_errors)"),
        (_write(tmp_path / "thr.json", {**rep, "thresholds": {**rep["thresholds"], "nominal": "0.85"}}),
         "thresholds differ from sim.replicate_policy (D) as this module reads it: nominal '0.85' (here 0.9)"),
        (_write(tmp_path / "no13.json", {**rep, "records": [r for r in rep["records"] if r["entry"] != 13]}),
         "no figure of register entry 13 with a flag role (figures with a role: entries [1, 10, 11])"),
        (_write(tmp_path / "role.json", edit("c10.n1", lambda r: dict(r, role="other"))),
         "figure 'c10.n1' of entry 10 has the role 'other'"),
        (_write(tmp_path / "role_list.json", edit("c10.n1", lambda r: dict(r, role=["nominal"]))),
         "figure 'c10.n1' of entry 10 has the role ['nominal'], not one of"),
        (_write(tmp_path / "module.json", edit("c10.n2", lambda r: dict(r, module=["entries_c4toy"]))),
         "a figure of entry 10 has a non-text id or module ('c10.n2', ['entries_c4toy'])"),
        (_write(tmp_path / "id.json", edit("c11.p1", lambda r: dict(r, id=5))),
         "a figure of entry 11 has a non-text id or module (5, 'entries_c4toy')"),
        (_write(tmp_path / "field.json", edit("c11.p1", lambda r: {k: v for k, v in r.items() if k != "flag_check"})),
         "figure 'c11.p1' of entry 11 has no field ['flag_check']"),
        (_write(tmp_path / "flag.json", edit("c13.n1", lambda r: dict(r, flag="maybe"))),
         "figure 'c13.n1' of entry 13 has the flag 'maybe'"),
        (_write(tmp_path / "twice.json", {**rep, "records": rep["records"] + [
            dict(r, recomputed=[0.8]) for r in rep["records"] if r["id"] == "c10.n1"]}),
         "figure 'c10.n1' of entry 10 is in the report twice for entries_c4toy"),
    ]
    for path, msg in cases:
        with pytest.raises(DT.InputRefused, match=re.escape(msg)):
            report, rec = DT.read_arithmetic_report(path)
            for e in DT.C4_ENTRIES:
                DT.c4_figures(report, e, rec["path"])


# ----------------------------------------------------------------------------- run and CLI
@pytest.fixture
def fixture_inputs(tmp_path, monkeypatch, pinning):
    """Pinned inputs under a temporary TABLES and OUT, CollecTRI and both computations of entry 1 replaced."""
    from sagmb.data import inputs, marginals
    tables, out = tmp_path / "tables", tmp_path / "out"
    monkeypatch.setattr(common, "TABLES", tables)
    monkeypatch.setattr(common, "OUT", out)
    _edge_sets(tables / "design_edge_sets.csv")
    dg, gt, refs = _fixture_genes()
    (out / "pseudotime" / "B_plasma").mkdir(parents=True)
    (out / "marginals" / "immune").mkdir(parents=True)
    gt.to_parquet(out / "pseudotime" / "B_plasma" / "gene_temporal.parquet")
    dg.to_parquet(out / "marginals" / "immune" / "dataset_genes.parquet")
    ref_file = tmp_path / "inputs" / "collectri.parquet"
    ref_file.parent.mkdir()
    ref_file.write_bytes(b"x")
    monkeypatch.setattr(inputs, "checked_path", lambda key, path=None: ref_file)
    monkeypatch.setattr(inputs, "read_manifest", lambda path=None: {"references": {"collectri": {"sha256": "c" * 64}}})
    monkeypatch.setattr(marginals, "reference_pairs", lambda: refs)
    monkeypatch.setattr(DT, "cr2_testable_counts", lambda *a, **k: planning_run())
    monkeypatch.setattr(DT, "cr2_recomputation", lambda *a, **k: recomputed_run())
    return tables, out


FIELDS = {"entry", "rule_key", "check", "figure", "threshold", "boundary", "verdict", "flag", "r_restore",
          "restorable", "cost_cpu_h", "operating_characteristic", "method", "inputs"}


def test_cli_run_writes_one_record_per_check(tmp_path, fixture_inputs, pinning, capsys):
    tables, out = fixture_inputs
    dest = tmp_path / "res" / "design_thresholds.json"
    assert DT.main(["run", "--out", str(dest)]) == 0
    res = json.loads(dest.read_text())
    checks = res["checks"]
    assert [c["entry"] for c in checks] == [1, 1, 2, 2] + [3] * 8 + [6]
    assert all(FIELDS <= set(c) for c in checks) and {c["verdict"] for c in checks} <= set(DT.VERDICTS)
    # entry 3 at (16, T2) and entry 6 (s_F1 about 0.29 on the fixture) fail, and an R restores each
    assert [(c["entry"], c["restorable"]) for c in checks if c["verdict"] == "fail"] == [(3, True), (6, True)]
    assert all(c["restorable"] is None and c["cost_cpu_h"] is None for c in checks if c["verdict"] != "fail")
    assert res["entries"] == [1, 2, 3, 6] and res["code_sha256"] == common.sha256_file(Path(DT.__file__))
    cr2 = res["cr2"]
    assert (cr2["planning_stream"]["seed"], cr2["planning_stream"]["reps_per_cell"]) == (20261027, 2000)
    assert cr2["planning_stream"]["equal_weight_draws"]["4"] == {"designs": 200, "smallest_df": 3.15,
                                                                 "largest_df": 3.92, "share_df_at_least_4": 0.0}
    assert cr2["recomputation"] == {"seed_label": "arithmetic.shared.e01.cr2_testable",
                                    "seed": common.seed_for("arithmetic.shared.e01.cr2_testable"),
                                    "reps_per_cell": 300_000}
    every = cr2["equal_weight_df_every_design"]["4"]
    assert every["designs"] == 50_625 and (r3(every["smallest_df"]), r3(every["largest_df"])) == (3.0, 3.924)
    assert checks[0]["computations"].keys() == {"planning_stream", "recomputation"}
    gt_file = out / "pseudotime" / "B_plasma" / "gene_temporal.parquet"
    assert res["inputs"]["gene_temporal"] == {"path": "{OUT}/pseudotime/B_plasma/gene_temporal.parquet",
                                              "sha256": common.sha256_file(gt_file)}
    assert res["inputs"]["design_edge_sets"]["path"] == "{TABLES}/design_edge_sets.csv"
    assert res["inputs"]["dataset_genes"]["path"] == "{OUT}/marginals/immune/dataset_genes.parquet"
    assert res["inputs"]["collectri"]["sha256"] == "c" * 64
    assert set(pinning.calls) == {tables / "design_edge_sets.csv", gt_file,
                                  out / "marginals" / "immune" / "dataset_genes.parquet"}
    e6 = checks[-1]
    assert e6["inputs"].keys() == {"gene_temporal", "dataset_genes", "collectri"} and e6["shares"]["n_e2_pairs"] == 3
    assert checks[0]["inputs"] == {} and checks[4]["inputs"].keys() == {"design_edge_sets"}
    assert str(tmp_path) not in dest.read_text()                         # public paths only
    assert checks[3]["not_computed_at_own_pair"] == [] and checks[3]["verdict"] == "pass"
    e3_fail = [c for c in checks if c["entry"] == 3 and c["verdict"] == "fail"]
    assert [r4(x) for x in e3_fail[0]["cost_cpu_h"]] == [0.0242, 0.0491]           # 0.5 ms, J* = 16 to J* = 5
    assert [r4(x) for x in e3_fail[0]["r_restore"][0]["cost_cpu_h_at_3ms_sensitivity"]] == [0.1452, 0.2949]
    o = capsys.readouterr().out
    assert "13 checks: 11 pass, 2 fail, 0 restated, 0 undecided; " in o and "R = 128" in o
    assert "entry 3 (cond.fdr_claim_rule) J* = 16, T2" in o
    veto_line = next(x for x in o.splitlines() if x.startswith("entry 2 (cond.l_scale_switch) veto cells: "))
    assert veto_line.endswith(": PASS (figure 179.119, boundary 50)")


def test_cli_refusal_writes_nothing(tmp_path, fixture_inputs, pinning, capsys):
    pinning.refuse.add("gene_temporal.parquet")
    dest = tmp_path / "res.json"
    assert DT.main(["run", "--out", str(dest)]) == 1
    assert not dest.exists()
    assert "refused: {OUT}/pseudotime/B_plasma/gene_temporal.parquet" in capsys.readouterr().err


@pytest.mark.parametrize("edit, msg", [
    (lambda gt: pd.concat([gt, gt.iloc[:1]]), "gene_temporal: an ensembl_id occurs twice"),
    (lambda gt: gt.assign(r2_t=0.0), "no screened TF"),
])
def test_entry6_refusal_comes_before_the_monte_carlo(tmp_path, fixture_inputs, monkeypatch, capsys, edit, msg):
    """screen_pass_shares refuses an entry-6 input in the input phase of run: neither of entry 1's Monte Carlo
    computations starts, and the CLI writes nothing."""
    _, out = fixture_inputs
    gt_file = out / "pseudotime" / "B_plasma" / "gene_temporal.parquet"
    edit(pd.read_parquet(gt_file)).to_parquet(gt_file)
    calls = []
    monkeypatch.setattr(DT, "cr2_testable_counts", lambda *a, **k: calls.append(a) or planning_run())
    monkeypatch.setattr(DT, "cr2_recomputation", lambda *a, **k: calls.append(a) or recomputed_run())
    with pytest.raises(DT.InputRefused, match=msg):
        DT.run(entries=[1, 6])
    dest = tmp_path / "res.json"
    assert DT.main(["run", "--out", str(dest)]) == 1
    assert calls == [] and not dest.exists()
    assert f"refused: {msg}" in capsys.readouterr().err


def test_cli_refuses_a_malformed_edge_table(tmp_path, fixture_inputs, capsys):
    tables, _ = fixture_inputs
    p = tables / "design_edge_sets.csv"
    pd.read_csv(p).drop(columns=["j_min"]).to_csv(p, index=False)
    dest = tmp_path / "res.json"
    assert DT.main(["run", "--out", str(dest), "--entries", "3"]) == 1
    assert not dest.exists()
    assert "refused: {TABLES}/design_edge_sets.csv: no column ['j_min']; nothing written" in capsys.readouterr().err


def test_entries_1_and_2_need_no_reader(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sagmb.data.pinning", None)
    monkeypatch.delattr(sagmb.data, "pinning", raising=False)
    res = DT.run(entries=[2, 1], cr2=planning_run(), recomputation=recomputed_run())
    assert [c["entry"] for c in res["checks"]] == [1, 1, 2, 2] and res["inputs"] == {}
    assert res["cr2"]["planning_stream"]["seed"] == 20261027 and "arithmetic_report" not in res
    with pytest.raises(ValueError, match="only"):
        DT.run(entries=[4])
    with pytest.raises(ValueError, match="copied from the arithmetic test's report"):
        DT.run(entries=[1, 10], cr2=planning_run(), recomputation=recomputed_run())
    with pytest.raises(ValueError, match="entries 10, 11 and 13 only"):
        DT.run(entries=[1], arithmetic_report=tmp_path / "report.json")
    assert DT.default_entries() == (1, 2, 3, 6) and DT.default_entries("x") == (1, 2, 3, 6, 10, 11, 13)


def test_the_code_record_is_the_module_as_imported(monkeypatch):
    """code_sha256 is the SHA-256 of the module's file as it was imported: a run does not hash the file again, so that
    an edit made while it goes on (entry 1's computations take minutes) does not change the record."""
    want = DT.CODE_SHA256
    assert want == common.sha256_file(Path(DT.__file__))
    real, here = common.sha256_file, Path(DT.__file__).resolve()
    monkeypatch.setattr(common, "sha256_file",
                        lambda p, *a, **k: "0" * 64 if Path(p).resolve() == here else real(p, *a, **k))
    assert DT.run(entries=[2])["code_sha256"] == want


def test_cli_with_the_arithmetic_report(tmp_path, fixture_inputs, c4_report, monkeypatch, capsys):
    """--arithmetic-report adds entries 10, 11 and 13 to the default run, with the report's SHA-256 and what the run
    read of it (its key source without its location, the code that ran: its git state and the SHA-256 of every file
    of it, none for a report written before the harness recorded them); the C4 entries alone read no pinned input;
    the C4 entries without the report, or the report without them, are usage errors; a refused report (of an earlier
    format, or with a figure whose module is not text) stops the run before entry 1's Monte Carlo, and nothing is
    written."""
    dest = tmp_path / "res" / "all.json"
    assert DT.main(["run", "--out", str(dest), "--arithmetic-report", str(c4_report)]) == 0
    res = json.loads(dest.read_text())
    assert res["entries"] == [1, 2, 3, 6, 10, 11, 13]
    assert [c["entry"] for c in res["checks"]] == [1, 1, 2, 2] + [3] * 8 + [6] + [10, 10, 11, 11, 13, 13]
    assert all(FIELDS <= set(c) for c in res["checks"])
    sha = common.sha256_file(c4_report)
    assert res["inputs"]["arithmetic_report"] == {"path": "arithmetic_report.json", "sha256": sha}
    meta = res["arithmetic_report"]
    assert meta["format"] >= 2 and meta["thresholds"]["one_cell"] == "0.10"
    assert meta["source"] == {"kind": "key_dir", "keys": 2, "sha256": {"keys_toy.json": "0" * 64}}
    assert meta["counts"]["error"] == 1 and meta["load_errors"] == []
    rep = json.loads(c4_report.read_text())
    assert meta["code"] == rep["code"] and meta["code_files"] == rep["code_files"]
    assert "tests/sagmb/sim_arithmetic/harness.py" in meta["code_files"]
    assert str(tmp_path) not in dest.read_text()
    out = capsys.readouterr().out
    assert "19 checks: 12 pass, 5 fail, 0 restated, 2 undecided; " in out
    assert "entry 13 (assoc.partial_rule) protection figures of the C4 model" in out
    # the C4 entries alone: no pinned input, no Monte Carlo
    calls = []
    monkeypatch.setattr(DT, "cr2_testable_counts", lambda *a, **k: calls.append(a) or planning_run())
    monkeypatch.setitem(sys.modules, "sagmb.data.pinning", None)
    monkeypatch.delattr(sagmb.data, "pinning", raising=False)
    only = tmp_path / "res" / "c4.json"
    assert DT.main(["run", "--out", str(only), "--entries", "13", "10", "--arithmetic-report", str(c4_report)]) == 0
    res = json.loads(only.read_text())
    assert [c["entry"] for c in res["checks"]] == [10, 10, 13, 13] and calls == []
    assert res["inputs"] == {"arithmetic_report": {"path": "arithmetic_report.json", "sha256": sha}}
    # a report written before the harness recorded its code files (format 2 all the same) reads as before
    before = _write(tmp_path / "before.json", {k: v for k, v in rep.items() if k != "code_files"})
    assert DT.main(["run", "--out", str(only), "--entries", "13", "10", "--arithmetic-report", str(before)]) == 0
    res = json.loads(only.read_text())
    assert res["arithmetic_report"]["code_files"] is None and res["arithmetic_report"]["code"] == rep["code"]
    assert [c["entry"] for c in res["checks"]] == [10, 10, 13, 13] and calls == []
    for argv, msg in ((["--entries", "1", "10"], "are copied from the arithmetic test's report"),
                      (["--entries", "1", "--arithmetic-report", str(c4_report)], "entries 10, 11 and 13 only")):
        with pytest.raises(SystemExit) as e:
            DT.main(["run", "--out", str(tmp_path / "usage.json")] + argv)
        assert e.value.code == 2 and msg in capsys.readouterr().err
    # an earlier format, and a figure whose module is not text (which check_c4 would hash after the Monte Carlo)
    refused = {"old.json": ({**rep, "format": 1}, "refused: old.json: report format 1"),
               "module.json": ({**rep, "records": [dict(r, module=["x"]) if r["id"] == "c10.n1" else r
                                                   for r in rep["records"]]},
                               "refused: module.json: a figure of entry 10 has a non-text id or module")}
    for name, (obj, msg) in refused.items():
        assert DT.main(["run", "--out", str(tmp_path / "refused.json"), "--entries", "1", "10",
                        "--arithmetic-report", str(_write(tmp_path / name, obj))]) == 1
        assert calls == [] and not (tmp_path / "refused.json").exists() and not (tmp_path / "usage.json").exists()
        assert msg in capsys.readouterr().err


# ----------------------------------------------------------------------------- real inputs
@pytest.mark.data
def test_real_check_on_the_pinned_inputs(tmp_path):
    """The real check of entries 1, 2, 3 and 6 (entry 1's two computations take about two minutes).  Skipped unless
    the pinned-input reader, sim_design_inputs.csv, the files the checks read (the CollecTRI reference included) and
    the committed tables the test compares with are present; a present file that its reader refuses (changed since
    it was pinned or registered) fails the test."""
    pytest.importorskip("sagmb.data.pinning")
    from sagmb.data import inputs
    dataset = common.PRESPECIFIED["leadlag"]["lineages"]["B_plasma"]["dataset"]
    need = [common.TABLES / "sim_design_inputs.csv", common.TABLES / "design_edge_sets.csv",
            common.TABLES / "design_lineages.csv",
            common.OUT / "pseudotime" / "B_plasma" / "gene_temporal.parquet",
            common.OUT / "marginals" / dataset / "dataset_genes.parquet"]
    if not all(p.exists() for p in need):
        pytest.skip("pinned design inputs absent")
    try:
        inputs.checked_path("collectri")                # entry 6 reads it through the hash-checked registry
    except (KeyError, FileNotFoundError) as e:          # not registered or not fetched (a changed file raises)
        pytest.skip(f"CollecTRI reference input absent ({type(e).__name__}; python -m sagmb.data.inputs fetch)")
    dest = tmp_path / "design_thresholds.json"
    assert DT.main(["run", "--out", str(dest)]) == 0
    res = json.loads(dest.read_text())
    assert len(res["checks"]) == 13 and all(len(r["sha256"]) == 64 for r in res["inputs"].values())
    e1 = [c for c in res["checks"] if c["entry"] == 1]
    assert [c["verdict"] for c in e1] == ["pass", "pass"]
    # the planning stream reproduces the planning run's J = 5 figure (2,331 at its 0.777); the recomputation at
    # 300,000 replicates per cell, the record's figure, gives 2,304.75 (0.768 at nbar 200, tau 0, the printed 0.77)
    assert [c["computations"]["planning_stream"]["figure"] for c in e1] == [2331.0, 3000.0]
    assert [c["figure"] for c in e1] == [2304.75, 3000.0]
    assert e1[0]["figure_cell"] == "J=5,nbar=200,tau=0,rho0=0,pair=median"
    every = res["cr2"]["equal_weight_df_every_design"]["4"]
    assert (r3(every["smallest_df"]), r3(every["largest_df"])) == (3.0, 3.924)
    e3 = {(c["j_star"], c["cell"]): c for c in res["checks"] if c["entry"] == 3}
    assert all(c["design"]["e1"] == c["design"]["e1_stated"] for c in e3.values())
    assert e3[(16, "T2")]["verdict"] == "fail" and e3[(16, "T2")]["r_restore"][0]["R"] == 128
    e6 = res["checks"][-1]
    lin = pd.read_csv(common.TABLES / "design_lineages.csv").set_index("lineage").loc["B_plasma"]
    assert e6["shares"]["n_screened_tfs"] == int(lin["n_tf_screen"])
    es = pd.read_csv(common.TABLES / "design_edge_sets.csv")
    m = (es["edge_set"] == "E2 lineage detection") & (es["lineage"] == "B_plasma") & np.isclose(
        es["detection_threshold"], 0.1)
    assert e6["shares"]["n_eref_pairs_detected"] == int(es.loc[m, "n_pairs"].iloc[0])
    assert 0 < e6["figure"] <= 0.5 and e6["verdict"] in ("pass", "fail")


@pytest.mark.data
def test_real_c4_records_from_the_arithmetic_report(tmp_path):
    """Entries 10, 11 and 13 from the report that SAGMB_ARITHMETIC_REPORT names (written by the arithmetic test,
    -m arithmetic, run before; no pinned input needed): one record per entry and list, every figure of these entries
    with a flag role as the report holds it, the report's SHA-256.  Skipped without the report."""
    path = Path(os.environ.get("SAGMB_ARITHMETIC_REPORT", "").strip() or tmp_path / "absent")
    if not path.is_file():
        pytest.skip("no report of the arithmetic test (SAGMB_ARITHMETIC_REPORT)")
    dest = tmp_path / "c4.json"
    assert DT.main(["run", "--out", str(dest), "--entries", "10", "11", "13", "--arithmetic-report", str(path)]) == 0
    res = json.loads(dest.read_text())
    rep = json.loads(path.read_text())
    assert res["inputs"]["arithmetic_report"]["sha256"] == common.sha256_file(path)
    assert [(c["entry"], c["check"].split()[0]) for c in res["checks"]] == [
        (e, k) for e in DT.C4_ENTRIES for k in ("nominal", "protection")]
    want = [r for r in rep["records"] if r.get("entry") in DT.C4_ENTRIES and r.get("role") is not None]
    got = [f for c in res["checks"] for f in c["figures"]]
    assert sorted(got, key=json.dumps) == sorted(want, key=json.dumps)
    for c in res["checks"]:
        k = c["classification"]
        assert (c["verdict"] == "fail") == bool(k["misses"]) and set(k["new_flags"]) <= set(k["misses"])


# ----------------------------------------------------------------------------- drafted F1 key texts
# phrases of the drafted key texts that the module's constants and formulas come from
ANCHORS = (
    "at every testable count from 2,061 of 3,000",
    "the same 30 cells at J = 5 and at J = 16, scale O, R = 3,000",
    # the low end is the recomputation's (0.768 at nbar 200, tau 0), and the row names both computations
    "testable fractions are 1.000 at J >= 8 and 0.77-1.00 at J = 5 (lowest at nbar 200, tau 0)",
    "the low end 0.77 being the value at 300,000 replicates per cell (the planning run of 2,000 replicates per cell "
    "gave 0.777)",
    "P(J = 5 check passes | nominal) = 0.991",
    "no J = 4 contrast reaches df 4 (design arithmetic, equal weights: df 3.00-3.92)",
    "from a pool of D = ceil(J/0.7) donors",
    "round(nbar x LogNormal(0, 0.5))",
    "E[t] = 0.28 / 1.92 / 4.59 ms at nbar 50 / 200 / 800",
    "The scale weight w is 1 for O, 1 for D and 0.3 for L; the factor 1.3 covers the other methods",
    "at every L-testable count from 2,003 of 3,000 (fraction 0.668)",
    "computed from the design at its own detection pair",
    "a J = 8 veto cell falls below 50 at a unit L-eligibility of about 0.42, a J = 12 cell at about 0.27 and a "
    "J = 16 cell at about 0.20",
    "unit L-eligibility 0.5325 = 0.75 x 0.71, the planning shares of L-eligible units of the TF and of the target",
    "in the S1 cells of factors (i) and (ii) states 2-4 take 0.50 x 0.71, and state 1 of the factor (ii) cells takes "
    "0.80",
    "use the pooled planning unit L-eligibility 0.5325 for both detection pairs, the 18 low-pair veto cells included, "
    "because no design quantity gives a pair-specific value",
    "so the rule licenses scale L with 0.971-0.980 (direct",
    "(about 179 / 430 / 489 L-testable replicates of 500)",
    "named-cell fractions 0.958-0.979 give 0.997",
    "at every J* at the design effect 10 (threshold 0.069)",
    "|E1| = 12,638 / 12,597 / 11,290 / 6,222 edges",
    "T2 has 632 / 630 / 565 / 311 meaningful non-null edges (5% of E1; T3 10%: 1,264 / 1,260 / 1,129 / 622)",
    "an FDP SD <= 0.055 / 0.055 / 0.058 / 0.078 (T3 0.039 / 0.039 / 0.041 / 0.055)",
    "T2 at R = 128 would restore the threshold at J* = 16 and the design effect 10",
    "28 more replicates, 0.024 / 0.049 CPU-h if J* = 16 / 5, since no R depends on J*",
    "12,600 edges x 0.5 ms per compiled stage-2 fit (6.3 s per replicate)",
    "the 0.5 ms is an assumption that the timing probe measures; at 3 ms the arm costs 44.1 CPU-h",
    "both ends use the S4b stage-2 fit cost of 0.5 ms",
    "sensitivity: S4b stage-2 fit at 3 ms",
    "Phi((detect_frac - 0.10)/0.01) Phi((r2_t - 0.01)/0.003)",
    "q_TF (q_tgt) is the mean over L's screened TFs (screened E2 targets)",
    "a landmark share of 0.5",
    "s_F1 = 0.5 x q_TF x q_tgt",
    "if s_F1 < 0.453",
    "R* = ceil(7,252 / (64 s_F1))",
    "R* = 252, 284 or 324 at s_F1 = 0.45, 0.40 or 0.35",
    "150 x 80.65 s low",
    "150 x 163.45 s high",
    "N = 16,000 s pooled tests",
    "which is >= 0.90 for every s >= 0.454 (n_eff >= 1,051",
    "a rule whose first probability is below 0.90 is reported as low-resolution",
    "a rule whose second probability exceeds 0.10 as low-protection",
    "twice the nominal rate) is below 0.50",
)
# the rule keys of the register entries that the module checks or copies
RULE_KEYS = {1: "cond.j_min_rule", 2: "cond.l_scale_switch", 3: "cond.fdr_claim_rule", 6: "leadlag.theta_s_rule",
             **DT.C4_RULE_KEYS}


def _strings(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from _strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from _strings(v)
    elif isinstance(o, str):
        yield o


@pytest.mark.data
@pytest.mark.key_files
def test_drafted_key_texts_hold_the_anchors(draft_key_files):
    files = draft_key_files
    sha = {p.name: common.sha256_file(p) for p in files}
    blob = "\n".join(s for p in files for s in _strings(json.loads(p.read_text(encoding="utf-8"))))
    missing = [a for a in ANCHORS if a not in blob]
    assert missing == [], f"phrases not in the key files {sha}: {missing}"


@pytest.mark.data
@pytest.mark.key_files
def test_drafted_register_names_the_rule_keys(draft_key_files):
    """The drafted register (sim.switch_register) gives the entries that the module checks or copies the rule keys of
    its records."""
    files = draft_key_files
    texts = [it["text"] for p in files for it in json.loads(p.read_text(encoding="utf-8"))["keys"]
             if it["key"] == "sim.switch_register"]
    assert len(texts) == 1
    got = {e["entry"]: e["rule_key"] for e in texts[0]["entries"] if e["entry"] in RULE_KEYS}
    assert got == RULE_KEYS
