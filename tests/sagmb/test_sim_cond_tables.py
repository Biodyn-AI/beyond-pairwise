"""Tests of the summary tables of the cell-level scenarios (``sagmb.sim.cond.tables``).

Every record is written by hand or by a script with known counts; nothing is simulated, apart from three tiny
datasets that go through the store once.

* rates, limits and labels equal direct calls of ``sagmb.sim.intervals`` and ``sagmb.sim.summary``;
* tail rates, df quantiles, coverage and bias against a given truth, the scale-L columns;
* the predicted sizes of ``cond.size_formula``, the pooled run-split rate, the D-var ratios with their bootstrap;
* the paired difference of S2; the kind of rate and label of every scenario;
* the count rows of the two switching rules, a failed fit counted as a rejection;
* the tables written from a store, an incomplete cell skipped and named.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_cond_tables.py``
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from sagmb.cond import naive as N
from sagmb.sim import intervals as I
from sagmb.sim import store
from sagmb.sim import summary as S
from sagmb.sim.cond import design as D
from sagmb.sim.cond import replicate as R
from sagmb.sim.cond import tables as T

FAILED = "failed fit: a state with fewer than two rows"
S0 = "J=8,nbar=200,tau=0.05,rho0=0.3,pair=median"


def rec(r, method, unit, status=store.DECIDED, scale="O", analysis="", **fields) -> dict:
    return {"replicate": r, "method": method, "unit": unit, "scale": scale, "analysis": analysis,
            "status": status} | fields


def contrast(r, p=0.5, est=0.0, se=0.1, df=6.0, status=store.DECIDED, method="M2-O", unit="state 1", **fields):
    """A contrast record with the interval and the decisions that follow from its p-value."""
    out = rec(r, method, unit, status, scale=method[3:], estimate=est, se=se, df=df, testable=int(df >= 4),
              p_value=p, decision=int(p < 0.05), lo=est - 2 * se, hi=est + 2 * se, p_treat=min(1.0, 4 * p),
              mu=0.3 + est)
    return out | fields


def frame(rows) -> pd.DataFrame:
    return store.records(rows).sort_values(["replicate", "method", "unit"], kind="stable", ignore_index=True)


def small(cell, n: int):
    """The cell with ``n`` replicates in every row: same label, same roles."""
    return dataclasses.replace(cell, R=n, rows=tuple(dataclasses.replace(x, n=min(n, x.n)) for x in cell.rows))


def one(rows, method, unit=None, scale=None, analysis=None) -> dict:
    found = [x for x in rows if x["method"] == method and unit in (None, x["unit"]) and scale in (None, x["scale"])
             and analysis in (None, x.get("analysis"))]
    assert len(found) == 1, (method, unit, scale, len(found))
    return found[0]


# ----------------------------------------------------------------------------- rates and labels
def test_rate_row_equals_summary_and_intervals():
    status = [store.DECIDED] * 30 + [store.UNTESTABLE] * 6 + [FAILED] * 4
    sub = frame([rec(r, "M2-O", "state 1", s, decision=int(r < 7) if s == store.DECIDED else None)
                 for r, s in enumerate(status)])
    row = T.rate_row(sub, "C", T.SIZE)
    assert [row[k] for k in ("R", "n_decided", "n_untestable", "n_failed", "n_events", "n", "x")] == \
        [40, 34, 6, 4, 7, 30, 7]
    lo, hi = I.clopper_pearson(7, 30)
    assert (row["rate"], row["lo"], row["hi"]) == (7 / 30, lo, hi) and row["failures"] == "excluded"
    assert row["label"] == S.class_wording(S.bradley_label(lo, hi), "C", 30) == "anti-conservative"
    few = T.rate_row(sub.iloc[5:20], "C", T.SIZE)               # 2 events in 15 decided replicates
    assert (few["x"], few["n"], few["label"]) == (2, 15, "not resolved at R = 15")
    assert row["p_calibrated"] == S.p_calibrated(30) and row["label_kind"] == "Bradley"
    event = T.rate_row(sub, "D", T.SIZE, failures="event")                   # a failure counts as a rejection
    assert (event["x"], event["n"]) == S.rate_counts(7, 34, 4, "event") == (11, 34)
    assert (event["lo"], event["hi"]) == I.clopper_pearson(11, 34) and event["label"] == "anti-conservative"
    band = T.rate_row(sub, "P", T.ARTEFACT)
    assert band["label"] == S.band_label(lo, hi) == "above" and "p_calibrated" not in band
    assert T.rate_row(sub, "P", T.POWER)["label"] == ""
    big = frame([rec(r, "M0b", "state 1", decision=int(r < 50)) for r in range(1000)])
    assert T.rate_row(big, "C", T.SIZE)["label"] == "calibrated"
    assert T.rate_row(big, "P", T.SIZE)["label"] == "within the band at R = 1000"
    empty = T.rate_row(frame([]), "C", T.SIZE)
    assert empty["R"] == 0 and math.isnan(empty["rate"]) and empty["label"] == "none"


def test_kind_of_rate_by_scenario_scale_and_analysis():
    kind = {(s, c, scale, a): T.null_kind(D.cell(s, c), scale, a) for s, c, scale, a in (
        ("s0", S0, "L", ""), ("misspec", "arm=zip,J=8,rho0=0", "D", ""), ("run", "J=8,nbar=200,tau_run=0", "O", ""),
        ("comp", "rho0=0", "L", "lib_nondom"), ("comp", "rho0=0", "L", "lib_all"),
        ("s1", "factor=baseline,rho0=0", "O", ""), ("s1", "factor=i,rho0=0", "O", ""),
        ("s1", "factor=i,rho0=0", "raw", ""), ("s1", "factor=iii,rho0=0", "L", ""),
        ("s1", "factor=ii,rho0=0", "L2", ""), ("s1", "factor=iv,rho0=0", "L", ""), ("s2", "Delta_mix=0.5", "D", ""),
        ("s2", "Delta_mix=0.5", "L", ""), ("s2b", "Delta_sub=0.5,rho0=0,s_pi=0", "L", ""),
        ("s3", "arm=full,delta_1=0.05,J=4,nbar=50,tau=0.05", "O", ""))}
    assert list(kind.values()) == [T.SIZE] * 4 + [T.ARTEFACT, T.SIZE, T.ARTEFACT, T.ARTEFACT, T.SIZE, T.SIZE,
                                                  T.ARTEFACT, T.ARTEFACT, T.SIZE, T.ARTEFACT, T.POWER]


def test_truth_values_take_a_mapping_or_an_object():
    plain = {"O": {"mu": [0.3, 0.2], "delta": [0.1, -0.1], "se": [0.001, 0.002]},
             ("O", "lib_all"): {"mu": [0.5, 0.2], "delta": [0.3, -0.3]}}
    assert T.truth_values(plain, "O", "", 1) == (0.2, -0.1, 0.002) == T.truth_values(plain, "raw", "lib_nondom", 1)
    assert T.truth_values(plain, "O", "lib_all", 0)[:2] == (0.5, 0.3)
    assert all(math.isnan(x) for x in T.truth_values(plain, "L", "", 0) + T.truth_values(None, "O", "", 0))

    @dataclasses.dataclass
    class Truth:
        mu: dict
        delta: dict
        se: dict
        lib_all: object = None

        def of(self, analysis=""):
            return self.lib_all if analysis == "lib_all" and self.lib_all is not None else self

    both = Truth({"O": np.array([0.3, 0.2])}, {"O": np.array([0.1, -0.1])}, {"O": np.array([0.0, 0.0])},
                 Truth({"O": np.array([0.5, 0.2])}, {"O": np.array([0.3, -0.3])}, {}))
    assert T.truth_values(both, "O", "", 0) == (0.3, 0.1, 0.0)
    assert T.truth_values(both, "O", "lib_all", 0)[:2] == (0.5, 0.3)


def test_calibration_table_and_stored_truths_are_read():
    truth_module = pytest.importorskip("sagmb.sim.cond.truth")
    table = pytest.importorskip("test_sim_cond_calibrate").table     # a small calibration table, stated tau rows
    assert T.treat_range(0.1, 0.002, 0.03) == pytest.approx(truth_module.treat_boundary_range(0.1, 0.002, 0.03))
    cal = table()
    run = T.calibration_values(D.cell("run", "J=8,nbar=200,tau_run=0.02"), cal)
    assert (run["pair"], run["tau"], run["tau_run"]) == ("median", 0.05, 0.02) and run["tau_b"] == pytest.approx(0.035)
    assert (run["d_a"], run["d_b"]) == cal.pair("median") and run["sigma_a"] == cal["sigma.TF"]
    assert run["m_b"] == cal["m.median.target"] and set(run) <= set(T.CALIBRATION)
    low = T.calibration_values(D.cell("s0", "J=4,nbar=50,tau=0,rho0=0,pair=low"), cal)
    assert (low["pair"], low["tau"], low["d_a"], low["m_a"]) == ("low", 0.0, cal.pair("low")[0], cal["m.low.TF"])
    block = T.calibration_values(D.cell("dvar", "n=100,pair=0.05_0.5,rho=0.3"), cal)
    assert (block["d_a"], block["d_b"], block["pair"]) == (0.05, 0.5, "0.05_0.5") and "R_a" not in block
    block = T.calibration_values(D.cell("dvar", "n=50,pair=low,rho=0"), cal)       # no donor effect: its own m
    assert (block["d_a"], block["d_b"]) == cal.pair("low") and block["m_a"] != cal["m.low.TF"]
    for cell_id in ("factor=i,rho0=0.3", "factor=iv,rho0=0"):   # a factor changes a state, not the pair's values
        one_factor = T.calibration_values(D.cell("s1", cell_id), cal)
        assert (one_factor["m_a"], one_factor["sigma_a"], one_factor["d_a"]) == \
            (cal["m.median.TF"], cal["sigma.TF"], cal.pair("median")[0]) and one_factor["R_a"] == cal["R.median.TF"]
    cell = D.cell("s1", "factor=i,rho0=0.3")
    zero = np.zeros(4)
    stored = truth_module.Truth("s1", cell.cell_id, 4, mu={"O": np.array([0.2, 0.1, 0.1, 0.1])},
                                delta={"O": np.array([0.1, -0.1 / 3, -0.1 / 3, -0.1 / 3])}, se={"O": zero + 0.001},
                                se_mu={"O": zero}, how={"O": "Monte Carlo"}, n_donors=200)
    values, truth = T.cell_inputs(cell, truth_module.store(cal, stored, cell))
    assert T.truth_values(truth, "O", "", 0) == pytest.approx((0.2, 0.1, 0.001)) and values["tau"] == 0.05
    assert T.cell_inputs(cell, cal)[1] is None and T.cell_inputs(cell, None, {cell.stem: stored})[1] is stored


# ----------------------------------------------------------------------------- an S0 cell
def s0_records(cell, n):
    """Scripted records of an S0 cell: replicate r rejects on scale O when r < 3; replicate 5 is a failed fit."""
    rows = []
    for r in range(n):
        rows.append(rec(r, R.DATASET, "", scale="", redraws=r % 2, absent=0, n_units=32))
        for row in cell.rows_at(r):
            m = row.method
            if m.startswith("M2-"):
                p = 0.0005 * (r + 1) if r < 3 else 0.1 + 0.01 * r
                est = 0.01 * (r - 4)
                if r == 5:
                    rows.append(rec(r, m, "state 1", FAILED, scale=row.scale))
                else:
                    rows.append(contrast(r, p, est, 0.02 + 0.001 * r, 3.5 + r, method=m))
                rows.append(rec(r, m, R.OMNIBUS, store.UNTESTABLE if r % 4 == 0 else store.DECIDED, scale=row.scale,
                                decision=int(r == 1), p_value=0.01 if r == 1 else 0.6, df=5.0, testable=1))
                units = rec(r, m, R.UNITS, scale=row.scale, n_units=32, n_eligible=30, n_states=4, n_rows=30,
                            tau2=0.001 * r, donors_1=6 + r % 3, donors_2=8, donors_3=4, donors_4=12)
                if row.scale == "O":
                    units |= {"sum_z": 3.0 + 0.1 * r, "sum_z2": 0.6 + 0.05 * r} | {
                        f"sum_{c}": 0.2 + 0.01 * i + 0.002 * r for i, c in enumerate(R.DVAR_COLUMNS.values())}
                rows.append(units)
            else:
                unit = R.PAIR if m in T.PAIR_METHODS else R.OMNIBUS if m == "CWB" else "state 1"
                new = rec(r, m, unit, scale=row.scale, decision=int(r % 5 == 0), p_value=0.03 if r % 5 == 0 else 0.4)
                if m == "M0b":
                    new |= {"sf_within": 0.0004 + 1e-5 * r, "sf_run": 0.2, "sf_donor": 0.2, "sf_shared": 0.03}
                rows.append(new)
    return frame(rows)


def test_summary_of_an_s0_cell():
    n = 10
    cell = small(D.cell("s0", S0), n)
    records = s0_records(cell, n)
    calib = {"tau": 0.05, "tau_b": 0.03, "tau_lat": 0.4, "pair": "median", "sigma_a": 1.1, "R_a": 0.5, "other": 1.0}
    rows = T.summarise(cell, records, calib, {"O": {"mu": [0.31] * 4, "delta": [0.0] * 4, "se": [0.0] * 4}})
    names = [f"M2-{s} {t}" for s in "ODL" for t in ("contrast t", "TREAT", "omnibus")]
    names += ["M0", "M0b", "PB1", "HKSJ", "M3", "CWB", "M1", "memento"] + [f"D-var {e}" for e in D.DVAR_ESTIMATES]
    assert [x["method"] for x in rows] == names and all(x["cell_id"] == S0 and x["scenario"] == "s0" for x in rows)
    table = T.frame("sim_cond_size", rows)
    assert list(table.columns) == T.COLUMNS["sim_cond_size"] and str(table["n_events"].dtype) == "Int64"
    # the contrast t of scale O: a rule row, the failed fit counted as a rejection
    t = one(rows, "M2-O contrast t")
    assert (t["role"], t["class"], t["failures"], t["unit"]) == ("cond.j_min_rule:rung", "D", "event", "state 1")
    counts = ("R", "n_decided", "n_untestable", "n_failed", "n_events", "x", "n")
    assert [t[k] for k in counts] == [10, 10, 0, 1, 3, 4, 10]
    assert (t["rate"], t["lo"], t["hi"]) == (0.4,) + I.clopper_pearson(4, 10) and t["label"] == "anti-conservative"
    assert (t["x_01"], t["rate_01"], t["ratio_01"]) == (4, 0.4, 40.0)       # p < 0.01: r = 0, 1, 2, and the failure
    assert (t["x_001"], t["lo_001"], t["hi_001"]) == (2,) + I.clopper_pearson(2, 10) and t["ratio_001"] == 200.0
    df = np.array([3.5 + r for r in range(n) if r != 5])
    assert [t[f"df_q{q:02d}"] for q in (5, 25, 50, 75, 95)] == pytest.approx(np.quantile(df, T.QUANTILES).tolist())
    assert t["testable_fraction"] == 0.9 and t["n_any_df"] == 9 and t["rate_any_df"] == pytest.approx(3 / 9)
    assert t["rate_all_replicates"] == 0.3            # r = 1, 2 and the failure; r = 0 has df 3.5: not testable
    assert t["tau2_hat_mean"] == pytest.approx(0.0045) and (t["redraws"], t["absent"]) == (5, 0)
    assert (t["tau"], t["tau_b"], t["pair"], t["sigma_a"]) == (0.05, 0.03, "median", 1.1) and "other" not in t
    # TREAT: the application's reading of the same records, its own decision
    treat = one(rows, "M2-O TREAT")
    assert [treat[k] for k in ("n_decided", "n_untestable", "n_failed", "n_events", "n")] == [9, 1, 1, 2, 8]
    assert treat["failures"] == "excluded" and treat["role"] == "" and treat["x_01"] == 2      # r = 1, 2; not r = 0
    omnibus = one(rows, "M2-O omnibus")
    assert [omnibus[k] for k in ("n_decided", "n_untestable", "n_events")] == [7, 3, 1] and omnibus["unit"] == R.OMNIBUS
    assert one(rows, "CWB")["unit"] == R.OMNIBUS and one(rows, "M1")["unit"] == R.PAIR
    assert one(rows, "PB1")["true_delta"] == 0.0 and math.isnan(one(rows, "CWB")["true_delta"])
    assert (one(rows, "PB1")["n_any_df"], one(rows, "PB1")["rate_any_df"]) == (10, 0.2)
    assert "n_any_df" not in one(rows, "M3")
    # M0b: the predicted size of cond.size_formula from the stored design terms and the cell's tau and tau_b
    m0b = one(rows, "M0b")
    within = 0.0004 + 1e-5 * np.arange(n)
    extra = (0.05 ** 2 - 0.03 ** 2) * 0.2 + 0.03 ** 2 * 0.03
    size = {f: N.predicted_size(within, f * within + extra) for f in (1.0, 1.06)}
    band = N.prediction_band(size[1.06], size[1.0], size[1.06])
    assert (m0b["predicted"], m0b["band_lo"], m0b["band_hi"]) == pytest.approx((band.p_mean, band.lo, band.hi))
    assert m0b["agreement"] == N.agreement(m0b["rate"], m0b["lo"], m0b["hi"], band).label == N.CONSISTENT
    assert T.formula_columns(records[records["method"] == "M0b"], m0b, {"tau": 0.05}) == {"agreement": N.NOT_COMPUTED}
    # D-var on scale O: mean estimate over (the variance of z over units and replicates minus tau^2)
    units = records[(records["method"] == "M2-O") & (records["unit"] == R.UNITS)]
    for i, (name, column) in enumerate(R.DVAR_COLUMNS.items()):
        got = one(rows, f"D-var {name}")
        values = units[["n_eligible", "sum_z", "sum_z2", f"sum_{column}"]].to_numpy(float)
        tot = values.sum(axis=0)
        var = (tot[2] - tot[1] ** 2 / tot[0]) / (tot[0] - 1) - 0.05 ** 2
        assert got["ratio"] == pytest.approx(tot[3] / tot[0] / var) and got["mc_variance"] == pytest.approx(var)
        assert (got["ratio_lo"], got["ratio_hi"]) == S.bootstrap_interval(
            values, T.pooled_variance_ratio(0.05 ** 2), cell.mcboot("dvar"))
        assert got["ratio_lo"] < got["ratio"] < got["ratio_hi"] and got["label_kind"] == "ratio"
    bare = [x for x in T.summarise(cell, records) if x["method"].startswith("D-var")]       # no tau: no ratio
    assert len(bare) == 5 and all(math.isnan(x.get("ratio", math.nan)) for x in bare)


def test_coverage_width_and_bias_against_a_truth():
    cell = small(D.cell("misspec", "arm=gamma,J=8,rho0=0.3"), 5)
    est = [0.05, 0.12, 0.30, -0.02, 0.11]
    rows = [contrast(r, 0.2, e, 0.05, 6.0, method="M2-L", mu=0.4 + e) for r, e in enumerate(est)]
    rows[3]["status"] = store.UNTESTABLE                        # r = 3: no interval in the counted replicates
    truth = {"L": {"mu": [0.5, 0.4, 0.4, 0.4], "delta": [0.1, 0.0, 0.0, 0.0], "se": [0.001] * 4}}
    t = one(T.summarise(cell, frame(rows), None, truth), "M2-L contrast t")
    # intervals est +- 0.1: 0.1 is inside for r = 0, 1, 4 and outside for r = 2; r = 3 is not counted
    assert (t["coverage"], t["coverage_lo"], t["coverage_hi"]) == (0.75,) + I.clopper_pearson(3, 4)
    assert (t["width"], t["se_mean"], t["true_delta"], t["true_delta_se"]) == pytest.approx((0.2, 0.05, 0.1, 0.001))
    err = np.array(est) - 0.1                                   # the estimate exists in every replicate
    assert (t["bias_delta"], t["bias_delta_lo"], t["bias_delta_hi"]) == pytest.approx(I.mean_interval(err))
    assert (t["rmse_delta"], t["rmse_delta_lo"], t["rmse_delta_hi"]) == pytest.approx(I.rmse_interval(err))
    assert (t["bias_mu"], t["rmse_mu"]) == pytest.approx((np.mean(err), math.sqrt(np.mean(err ** 2))))
    assert (t["true_mu"], t["n_estimates"], t["label_kind"]) == (0.5, 5, "Bradley")
    assert t["mu_hat_mean"] == pytest.approx(0.4 + np.mean(est)) and t["delta_hat_mean"] == pytest.approx(np.mean(est))
    bare = one(T.summarise(cell, frame(rows)), "M2-L contrast t")       # no truth: the null is exact, delta = 0
    assert bare["true_delta"] == 0.0 and bare["coverage"] == 0.25 and "bias_mu" not in bare


def test_scale_l_columns():
    cell = small(D.cell("s0", "J=16,nbar=200,tau=0.05,rho0=0.3,pair=median"), 8)
    assert cell.row("M2-L").has_role(D.L_SCALE, "named")
    donors = [(5, 9, 3, 12), (6, 9, 9, 12), (7, 4, 4, 5), (8, 9, 9, 9), (11, 5, 5, 5), (12, 9, 9, 9), (16, 4, 9, 9),
              (4, 9, 9, 9)]
    rows = []
    for r, d in enumerate(donors):
        rows.append(rec(r, "M2-L", R.UNITS, scale="L", n_units=40, n_eligible=sum(d),
                        **{f"donors_{k + 1}": x for k, x in enumerate(d)}))
        status = store.UNTESTABLE if r == 7 else FAILED if r == 5 else store.DECIDED
        rows.append(contrast(r, 0.01 if r in (0, 3) else 0.5, status=status, method="M2-L"))
    t = one(T.summarise(cell, frame(rows)), "M2-L contrast t")
    assert (t["failures"], t["n"], t["x"]) == ("event", 7, 3) and t["l_elig_fraction"] == sum(map(sum, donors)) / 320
    eligible = [x for d in donors[:7] for x in d if x >= 5]     # states with 5 donors or more, testable replicates
    assert t["l_elig_donors_median"] == np.median(eligible) == 9.0
    assert [t[f"l_state1_donors_{q}"] for q in ("min", "q25", "median", "q75", "max")] == [5, 6.5, 8, 11.5, 16]
    assert [(t[f"n_{b}"], t[f"x_{b}"]) for b in ("5_7", "8_11", "12")] == [(3, 1), (2, 1), (2, 1)]
    assert t["rate_5_7"] == pytest.approx(1 / 3) and t["rate_12"] == 0.5            # the failure is an event here
    assert "l_elig_fraction" not in one(T.summarise(cell, frame(rows)), "M2-L TREAT")


# ----------------------------------------------------------------------------- the other tables
def test_mixture_rows_of_s2_and_s2b():
    cell = small(D.cell("s2", "Delta_mix=1.0"), 8)
    first, second = [0, 0, 1, 0, 0, 1, 0, 0], [1, 0, 1, 1, 1, 0, 1, 1]
    rows = []
    for r in range(8):
        rows.append(rec(r, "M0", "state 1", decision=first[r], p_value=0.5, e5a_pooled=0.3, e5a_w=0.2, e5a_d=0.1,
                        e5a_s=0.0))
        rows.append(rec(r, "M0", "state 2", store.UNTESTABLE if r == 7 else store.DECIDED, decision=second[r],
                        p_value=0.5, e5a_pooled=0.5, e5a_w=0.2, e5a_d=0.1, e5a_s=0.2 + 0.01 * r))
    truth = {"O": {"mu": [0.4, 0.2, 0.2, 0.2], "delta": [0.2, -0.0667, -0.0667, -0.0667]}}
    out = T.summarise(cell, frame(rows), None, truth)
    assert [x["unit"] for x in out if x["method"] == "M2-O contrast t"] == ["state 1", "state 2"]
    pair = one(out, T.PAIRED)
    want = S.paired_difference(pd.Series(second[:7], dtype=float), pd.Series(first[:7], dtype=float))
    assert (pair["rate"], pair["lo"], pair["hi"]) == (want.difference, want.lower, want.upper) == \
        pytest.approx(I.mean_interval(np.array(second[:7]) - np.array(first[:7])))
    assert pair["label"] == want.label == "contains"
    assert (pair["n"], pair["n_dropped"], pair["R"], pair["label_kind"], pair["scale"]) == (7, 1, 8, T.THREE_WAY, "O")
    m0 = one(out, "M0", "state 2")
    assert m0["r_s_mean"] == pytest.approx(0.23) and m0["r_pooled_mean"] == 0.5 and m0["true_delta"] == -0.0667
    assert (m0["label_kind"], m0["label"]) == ("band", S.band_label(*I.clopper_pearson(5, 7)))
    assert one(out, "M2-L contrast t", "state 2")["label_kind"] == "Bradley"        # on L the delta is 0
    assert list(T.frame("sim_cond_mixture", out).columns) == T.COLUMNS["sim_cond_mixture"]
    cell = small(D.cell("s2b", "Delta_sub=1.0,rho0=0,s_pi=1.0"), 4)
    rows = [rec(r, "M2-O", R.UNITS, tau2=0.004 + 0.002 * r, n_units=64, n_eligible=64) for r in range(4)]
    out = T.summarise(cell, frame(rows), {"tau": 0.05})
    assert one(out, "M2-O contrast t")["tau2_inflation"] == pytest.approx(0.007 / 0.0025)
    assert "tau2_inflation" not in one(out, "M2-D contrast t") and one(out, "M0b")["label_kind"] == "band"


def test_run_arm_rows():
    cell = small(D.cell("run", "J=8,nbar=200,tau_run=0.05"), 6)
    x, m, rows = [1, 0, 2, 0, 1, 0], [4, 3, 4, 0, 4, 2], []
    for r in range(6):
        for u in range(4):
            tested = u < m[r]
            rows.append(rec(r, D.RUN_SPLIT, f"donor {u} state 1", store.DECIDED if tested else store.UNTESTABLE,
                            decision=int(u < x[r]) if tested else None, n_run0=120 + 10 * u, n_run1=60 + r))
        rows.append(contrast(r, 0.5 if r else 0.01))
    out = T.summarise(cell, frame(rows), {"tau": 0.05, "tau_b": 0.03, "tau_run": 0.05})
    assert [o["method"] for o in out] == ["M0b", "M2-O contrast t", "M2-O TREAT", "M2-O omnibus", D.RUN_SPLIT]
    split, kg = one(out, D.RUN_SPLIT), I.korn_graubard(x, m)
    assert (split["rate"], split["lo"], split["hi"]) == (kg.rate, kg.lower, kg.upper) == (4 / 17, kg.lower, kg.upper)
    assert [split[k] for k in ("R", "n_decided", "n_untestable", "n_events", "n_tests", "clusters", "n", "x")] == \
        [6, 5, 1, 4, 17, 5, 17, 4]
    assert split["design_effect"] == kg.design_effect and split["p_calibrated"] == S.p_calibrated(kg.n_eff)
    assert split["label"] == S.class_wording(S.bradley_label(kg.lower, kg.upper), "C", 5) == "not resolved at R = 5"
    assert (split["boot_lo"], split["boot_hi"]) == S.bootstrap_interval(
        np.column_stack([x, m]), S.ratio_of_sums, cell.mcboot("run_split"))
    n0 = np.array([120 + 10 * u for r in range(6) for u in range(m[r])])
    n1 = np.array([60 + r for r in range(6) for u in range(m[r])])
    size = {f: N.run_split_size(n0, n1, 0.05 ** 2, f=f) for f in (1.0, 1.06)}
    assert (split["band_lo"], split["predicted"]) == pytest.approx((np.mean(size[1.0]), np.mean(size[1.06])))
    assert split["agreement"] == N.CONSISTENT
    t = one(out, "M2-O contrast t")                             # M2 is predicted at 0.05
    assert (t["predicted"], t["band_lo"], t["band_hi"], t["agreement"]) == (0.05, 0.05, 0.05, N.CONSISTENT)
    assert list(T.frame("sim_cond_run", out).columns) == T.COLUMNS["sim_cond_run"]


def test_dvar_table():
    cell = small(D.cell("dvar", "n=100,pair=low,rho=0"), 12)
    rng = np.random.default_rng(3)
    z, rows = 0.1 * rng.standard_normal(12), []
    for r in range(12):
        v = {c: 0.01 + 0.001 * i + 0.0005 * rng.random() for i, c in enumerate(R.DVAR_COLUMNS.values())}
        rows.append(rec(r, D.DVAR, R.BLOCK, estimate=z[r], se=0.1, n_cells=100, **v))
        rows.append(rec(r, D.DVAR, R.BLOCK, store.UNTESTABLE if r in (2, 9) else store.DECIDED, scale="L",
                        estimate=2 * z[r], **v))
    records = frame(rows)
    out = T.summarise(cell, records, {"pair": "low", "d_a": 0.05})
    assert [(o["scale"], o["method"]) for o in out] == [(s, e) for s in "ODL" for e in D.DVAR_ESTIMATES]
    for scale, keep in (("O", np.ones(12, bool)), ("L", ~np.isin(np.arange(12), (2, 9)))):
        sub = records[(records["scale"] == scale)].sort_values("replicate")
        got = one(out, "jackknife before floor", scale=scale)
        values = np.column_stack([sub["v_jackknife_raw"].to_numpy(float)[keep], sub["estimate"].to_numpy(float)[keep]])
        assert got["ratio"] == pytest.approx(values[:, 0].mean() / np.var(values[:, 1], ddof=1))
        assert (got["ratio_lo"], got["ratio_hi"]) == S.bootstrap_interval(values, T.variance_ratio, cell.mcboot())
        assert (got["R"], got["n_decided"], got["n_untestable"]) == (12, int(keep.sum()), int(12 - keep.sum()))
        assert got["mc_variance"] == pytest.approx(np.var(values[:, 1], ddof=1)) and got["class"] == "P"
    assert cell.mcboot() == "sim.cond.dvar.n=100,pair=low,rho=0.mcboot"            # the stream of the key
    empty = one(out, "jackknife", scale="D")                    # no record on scale D: a row without a ratio
    assert empty["R"] == 0 and math.isnan(empty["ratio"]) and empty["pair"] == "low"
    assert list(T.frame("sim_cond_varcal", out).columns) == T.COLUMNS["sim_cond_varcal"]


def test_power_and_compositional_rows():
    cell = small(D.cell("s3", "arm=boundary,delta_1=0.1,J=8,nbar=200,tau=0.05"), 6)
    rows = [contrast(r, 0.004 * (r + 1), 0.1, 0.03 + 0.002 * r, 7.0, method=m) for r in range(6)
            for m in ("M2-O", "M2-L")]
    truth = {"O": {"mu": [0.4, 0.3, 0.3, 0.3], "delta": [0.1, -0.03, -0.03, -0.03], "se": [0.0015] * 4}}
    out = T.summarise(cell, frame(rows), {"latent_delta": 0.21, "rho_1": 0.47, "ceiling_low": 0.3}, truth)
    treat, t = one(out, "M2-O TREAT"), one(out, "M2-O contrast t")
    assert (t["label_kind"], t["label"], t["class"]) == ("", "", "C") and t["n_events"] == 6        # a power
    assert treat["label_kind"] == "Bradley" and treat["n_events"] == 3                # p_treat = 4 p < 0.05: r < 3
    assert (treat["rate_implied_lo"], treat["rate_implied_hi"]) == T.treat_range(0.1, 0.0015, 0.035)
    assert treat["rate_implied_lo"] < 0.05 < treat["rate_implied_hi"]
    assert one(out, "M2-L TREAT")["label_kind"] == "" and "rate_implied_lo" not in one(out, "M2-L TREAT")
    assert (t["latent_delta"], t["rho_1"], t["ceiling_low"]) == (0.21, 0.47, 0.3)
    assert list(T.frame("sim_cond_power", out).columns) == T.COLUMNS["sim_cond_power"]
    cell = small(D.cell("comp", "rho0=0.3"), 5)
    rows = [contrast(r, 0.01 if r < a else 0.5, analysis=an) for an, a in (("lib_nondom", 1), ("lib_all", 4))
            for r in range(5)]
    out = T.summarise(cell, frame(rows), None, {("O", "lib_all"): {"mu": [0.5] * 4, "delta": [0.2, 0, 0, 0]}})
    nondom, all_ = (one(out, "M2-O contrast t", analysis=a) for a in ("lib_nondom", "lib_all"))
    assert (nondom["n_events"], nondom["label_kind"], nondom["true_delta"]) == (1, "Bradley", 0.0)
    assert (all_["n_events"], all_["label_kind"], all_["true_delta"]) == (4, "band", 0.2)
    table = T.frame("sim_cond_comp", out)
    assert list(table.columns) == T.COLUMNS["sim_cond_comp"] and set(table["analysis"]) == {"lib_nondom", "lib_all"}
    with pytest.raises(ValueError, match="no columns"):
        T.frame("sim_cond_size", out)                           # the size table has no column 'analysis'


# ----------------------------------------------------------------------------- switch inputs and files
def test_switch_count_rows():
    rung = small(D.cell("s0", "J=4,nbar=50,tau=0,rho0=0,pair=low"), 10)
    rows = [contrast(r, 0.01 if r in (1, 6) else 0.5, df=3.2) for r in range(10)]       # stored without the floor
    rows[4] = rec(4, "M2-O", "state 1", FAILED)
    records = frame(rows)
    row, = T.switch_rows(rung, records)
    assert row == {"entry": 1, "rule": "cond.j_min_rule", "cell_id": "J=4,nbar=50,tau=0,rho0=0,pair=low",
                   "role": "rung", "method": "M2-O contrast t", "candidate": 5, "decision": "rejection", "R": 10,
                   "n_decided": 10, "n_untestable": 0, "n_failed": 1, "n_events": 2, "replicates": "0-9"}
    x, n = S.rate_counts(row["n_events"], row["n_decided"], row["n_failed"], "event")
    t = one(T.summarise(rung, records), "M2-O contrast t")      # the summary row reads the same counts
    assert (x, n) == (3, 10) == (t["x"], t["n"]) and (t["lo"], t["hi"]) == I.clopper_pearson(3, 10)
    # in the application's reading only the failed fit is left: nine replicates lie below the df floor
    assert t["testable_fraction"] == 0.1 and one(T.summarise(rung, records), "M2-O TREAT")["n_untestable"] == 9
    # a veto cell reads scale L on its first 500 replicates; a cell may serve both rules
    veto = D.cell("s0", S0)
    rows = [contrast(r, 0.5, method="M2-L", status=store.UNTESTABLE if r % 3 else store.DECIDED) for r in range(6)]
    rows += [contrast(r, 0.5) for r in range(6)] + [contrast(700, 0.001, method="M2-L")]
    got = T.switch_rows(veto, frame(rows))
    assert [(g["entry"], g["role"], g["candidate"], g["replicates"]) for g in got] == \
        [(1, "rung", 8, "0-2999"), (2, "veto", "", "0-499")]
    assert [got[1][k] for k in ("R", "n_decided", "n_untestable", "n_events")] == [6, 2, 4, 0]     # r = 700: not read
    both = T.switch_rows(D.cell("s0", "J=16,nbar=800,tau=0.1,rho0=0,pair=median"), frame([]))
    assert [(g["entry"], g["role"], g["candidate"], g["method"]) for g in both] == \
        [(1, "check", 16, "M2-O contrast t"), (2, "named", "", "M2-L contrast t")]
    named, = T.switch_rows(D.cell("s1", "factor=iii,rho0=0.6"), frame([]))
    assert (named["entry"], named["role"], named["replicates"], named["R"]) == (2, "named", "0-2999", 0)
    assert T.switch_rows(D.cell("s2", "Delta_mix=0.5"), frame([])) == []


def test_tables_are_written_and_an_incomplete_cell_is_skipped(tmp_path):
    cells = [small(D.cell("s0", S0), 3), small(D.cell("s0", "J=4,nbar=50,tau=0,rho0=0,pair=low"), 3),
             small(D.cell("s3", "arm=full,delta_1=0.3,J=8,nbar=200,tau=0.05"), 3), D.cell("s4b", "T0")]
    for cell, n in zip(cells, (3, 2, 3)):                       # the second cell lacks its last replicate
        store.Store(tmp_path / "sim", cell.stem).write(range(n), s0_records(cell, n))
    calib = {cells[0].stem: {"tau": 0.05, "tau_b": 0.03}}
    extra = {"sim_cond_power": pd.DataFrame([{"scenario": "s4a", "cell_id": "A", "method": "M2-O", "rate": 0.04}]),
             "sim_cond_fdr": pd.DataFrame([{"cell_id": "T0", "rate": 0.03}])}
    done = T.write_tables(cells, tmp_path / "sim", tmp_path / "tables", calib, None, extra)
    assert done.skipped == [("sim.cond.s0.J=4,nbar=50,tau=0,rho0=0,pair=low", 2, 3)]
    assert sorted(done.tables) == ["sim_cond_fdr", "sim_cond_power", "sim_cond_size", "sim_cond_switch_inputs"]
    size = pd.read_csv(done.tables["sim_cond_size"])
    assert list(size.columns) == T.COLUMNS["sim_cond_size"] and set(size["cell_id"]) == {S0}
    assert size.equals(pd.read_csv(tmp_path / "tables" / "sim_cond_size.csv")) and len(size) == 22
    assert size["R"].tolist()[:3] == [3, 3, 3] and size.loc[size["method"] == "M0b", "tau"].item() == 0.05
    power = pd.read_csv(done.tables["sim_cond_power"])
    assert power["scenario"].tolist() == ["s3"] * 6 + ["s4a"] and power["rate"].iloc[-1] == 0.04
    switch = pd.read_csv(done.tables["sim_cond_switch_inputs"])
    assert switch[["entry", "role", "R", "replicates"]].values.tolist() == [[1, "rung", 3, "0-2"],
                                                                            [2, "veto", 3, "0-2"]]
    assert T.table("sim_cond_size", cells[:1], tmp_path / "sim", lambda c: calib[c.stem]).equals(
        T.table("sim_cond_size", cells[:1], tmp_path / "sim", calib))
    with pytest.raises(ValueError, match="no summary for the scenario"):
        T.summarise(cells[3], frame([]))


def test_records_of_the_analysis_give_every_table_row(tmp_path):
    from test_sim_cond_replicate import dataset                 # three tiny hand-built datasets
    cell = small(D.cell("s1", "factor=i,rho0=0.3"), 3)
    full = dataclasses.replace(cell, rows=tuple(x for x in cell.rows if x.method != "memento"))
    st = store.Store(tmp_path, full.stem)
    store.run(st, 3, lambda r: R.analyse(full, r, dataset(30 + r, J=6)))
    truth = {s: {"mu": [0.3, 0.25, 0.25, 0.25], "delta": [0.05, -0.0167, -0.0167, -0.0167]} for s in "ODL"}
    calib = {full.stem: {"tau": 0.05, "tau_b": 0.03, "R_a": 0.4, "R_b": 0.9}}
    table = T.table("sim_cond_scale", [full], tmp_path, calib, {full.stem: truth})
    assert table["method"].tolist() == [f"M2-{s} {t}" for s in ("O", "D", "L", "L2") for t in
                                        ("contrast t", "TREAT", "omnibus")] + ["M0b", "CWB"]
    assert (table["R"] == 3).all() and (table["n_decided"] + table["n_untestable"] == 3).all()
    first = table.iloc[0]
    assert first["e6_corr"] == pytest.approx(math.tanh(0.3) * 0.6) and first["label_kind"] == "band"
    assert table.loc[table["scale"] == "L", "label_kind"].tolist() == ["Bradley"] * 3
    assert table.loc[table["method"] == "M2-L contrast t", "role"].item() == "cond.l_scale_switch:named"
    assert table.loc[table["method"] == "M0b", "predicted"].between(0.05, 1.0).all()
