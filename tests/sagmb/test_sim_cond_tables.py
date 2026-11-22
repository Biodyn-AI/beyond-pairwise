"""Tests of the summary tables of the cell-level scenarios (``sagmb.sim.cond.tables``).

Every record is written by hand or by a script with known counts; nothing is simulated, apart from three tiny
datasets that go through the store once.

* rates, limits and labels equal direct calls of ``sagmb.sim.intervals`` and ``sagmb.sim.summary``; a failure is
  left out of the rate of every summary row and counted;
* tail rates, df quantiles, coverage and bias against a given truth with its Monte Carlo SE, the scale-L columns;
* the two readings of the df floor in the J = 4 cells: the application's and the rate at any df;
* the predicted sizes of ``cond.size_formula``, the pooled run-split rate, the D-var ratios of S0 per scale with
  the heterogeneity that each scale takes out, and their bootstrap;
* the calibration values of the states of a cell (S1 factors, misspecification arms) and the E6 curve at the
  reliabilities of state 1, against quadrature and the lognormal moments written in the test;
* the paired difference of S2; the kind of rate and label of every scenario (S1 (iv) on L2: a size);
* the count rows of the two switching rules, a failed fit counted as a rejection there and only there;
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


def test_s1_factor_iv_is_a_size_on_the_scale_whose_true_delta_is_zero():
    """``sim.cond_metrics``: 'a rejection rate at a latent null whose true delta on that scale is not 0 ... is an
    artefactual-conditionality rate ... never a Bradley label'.  Under factor (iv) state 1 has 2 sigma: rho_lambda
    depends on sigma, so the delta on L is not 0; the L2 estimand is the latent correlation itself, the same in
    every state, so its delta is 0 and the rate is a size."""
    sigma, rho, x, w = np.array([0.8, 0.9]), 0.3, *np.polynomial.hermite_e.hermegauss(40)
    w = w / w.sum()
    latent = np.tanh(math.atanh(rho) + 0.25 * x)                # the unit correlations of a state, tau_lat = 0.25

    def mean_z(scale: str, s) -> float:                         # the true state mean on L (rho_lambda) and on L2 (rho)
        r = latent if scale == "L2" else np.expm1(latent * s[0] * s[1]) / math.sqrt(math.expm1(s[0] ** 2)
                                                                                   * math.expm1(s[1] ** 2))
        return float(w @ np.arctanh(r))

    delta = {scale: mean_z(scale, 2 * sigma) - mean_z(scale, sigma) for scale in ("L", "L2")}
    assert delta["L2"] == 0.0 and abs(delta["L"]) > 0.01
    cell = D.cell("s1", "factor=iv,rho0=0.3")
    assert {s: T.null_kind(cell, s) for s in ("O", "D", "L", "L2")} == {"O": T.ARTEFACT, "D": T.ARTEFACT,
                                                                       "L": T.ARTEFACT, "L2": T.SIZE}
    rows = [contrast(r, 0.01 if r < 50 else 0.5, method=m) for r in range(1000) for m in ("M2-L", "M2-L2")]
    rows += [rec(r, m, R.OMNIBUS, scale=m[3:], decision=int(r < 50), p_value=0.5, df=6.0, testable=1)
             for r in range(1000) for m in ("M2-L", "M2-L2")]
    out = T.summarise(small(cell, 1000), frame(rows), None, {"L": {"mu": [0.4, 0.3, 0.3, 0.3],
                                                                   "delta": [0.1, -0.1 / 3, -0.1 / 3, -0.1 / 3]},
                                                             "L2": {"mu": [0.3] * 4, "delta": [0.0] * 4}})
    for kind in ("contrast t", "omnibus"):
        l2, l1 = one(out, f"M2-L2 {kind}"), one(out, f"M2-L {kind}")
        assert (l2["label_kind"], l2["label"], l2["p_calibrated"]) == ("Bradley", "calibrated", S.p_calibrated(1000))
        assert (l1["label_kind"], l1["label"]) == ("band", "within") and "p_calibrated" not in l1
    assert one(out, "M2-L2 contrast t")["true_delta"] == 0.0 and one(out, "M2-L contrast t")["true_delta"] == 0.1


def test_truth_values_take_a_mapping_or_an_object():
    plain = {"O": {"mu": [0.3, 0.2], "delta": [0.1, -0.1], "se": [0.001, 0.002], "se_mu": [0.004, 0.005]},
             ("O", "lib_all"): {"mu": [0.5, 0.2], "delta": [0.3, -0.3]}}
    assert T.truth_values(plain, "O", "", 1) == (0.2, -0.1, 0.002) == T.truth_values(plain, "raw", "lib_nondom", 1)
    assert T.truth_values(plain, "O", "lib_all", 0)[:2] == (0.5, 0.3)
    assert all(math.isnan(x) for x in T.truth_values(plain, "L", "", 0) + T.truth_values(None, "O", "", 0))
    assert T.truth_mu_se(plain, "O", "", 1) == 0.005 == T.truth_mu_se(plain, "raw", "", 1)
    assert all(math.isnan(T.truth_mu_se(t, "O", a, 0)) for t, a in ((plain, "lib_all"), (None, ""), ({}, "")))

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
    assert math.isnan(T.truth_mu_se(both, "O", "", 0))           # an object without se_mu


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
    cell = D.cell("s1", "factor=i,rho0=0.3")
    zero = np.zeros(4)
    stored = truth_module.Truth("s1", cell.cell_id, 4, mu={"O": np.array([0.2, 0.1, 0.1, 0.1])},
                                delta={"O": np.array([0.1, -0.1 / 3, -0.1 / 3, -0.1 / 3])}, se={"O": zero + 0.001},
                                se_mu={"O": zero + 0.004}, how={"O": "Monte Carlo"}, n_donors=200)
    values, truth = T.cell_inputs(cell, truth_module.store(cal, stored, cell))
    assert T.truth_values(truth, "O", "", 0) == pytest.approx((0.2, 0.1, 0.001)) and values["tau"] == 0.05
    assert T.truth_mu_se(truth, "O", "", 0) == 0.004 and math.isnan(T.truth_mu_se(truth, "L", "", 0))
    assert T.cell_inputs(cell, cal)[1] is None and T.cell_inputs(cell, None, {cell.stem: stored})[1] is stored


def test_calibration_values_are_those_of_the_states_of_the_cell():
    """``sim.cond_metrics``: 'the calibrated sigma_g and m_g and the detection pair of the cell'; ``cond.diagnostics``:
    the E6 curve corr_obs = rho_lambda sqrt(R_a R_b).  The detection and the reliability of each state are computed
    here from the laws that ``sim.cond_s1`` and ``sim.cond_misspec`` state, by adaptive quadrature and by the
    lognormal moments, with the design values of the calibration table of the calibration tests."""
    from scipy import integrate
    from scipy.stats import norm
    made = pytest.importorskip("test_sim_cond_calibrate")
    cal, v, sd_alpha = made.table(), made.VALUES, 0.3

    def detection(m, sigma, depth=v.S, sd_lib=v.sd_lib, zero_p=0.0):
        sd = math.sqrt(sigma ** 2 + sd_lib ** 2 + v.sd_eta ** 2 + sd_alpha ** 2)
        zero = integrate.quad(lambda x: math.exp(-math.exp(math.log(depth) + m + sd * x)) * norm.pdf(x), -12, 12,
                              epsabs=1e-12)[0]
        return (1.0 - zero_p) * (1.0 - zero)

    def reliability(m, sigma, depth=v.S, sd_lib=v.sd_lib):       # Var(lambda) / Var(Y / s) within a unit
        signal = math.exp(2 * m + 2 * sd_alpha ** 2 + sigma ** 2) * math.expm1(sigma ** 2)
        noise = math.exp(m + sigma ** 2 / 2 + sd_alpha ** 2 / 2) * math.exp((sd_lib ** 2 + v.sd_eta ** 2) / 2) / depth
        return signal / (signal + noise)

    sigma = {"a": cal["sigma.TF"], "b": cal["sigma.target"]}
    target = dict(zip("ab", cal.pair("median")))
    # per factor: the depth, the library spread and the sigma multiple of state 1 and of states 2 to 4
    laws = {"baseline": ({}, {}, 1.0), "ii": ({"depth": 9000.0}, {"depth": 2000.0}, 1.0),
            "iii": ({"sd_lib": 0.8}, {"sd_lib": 0.3}, 1.0), "iv": ({}, {}, 2.0), "i": ({}, {}, 1.0)}
    for factor, (first, other, multiple) in laws.items():
        got = T.calibration_values(D.cell("s1", f"factor={factor},rho0=0.3"), cal)
        assert set(got) <= set(T.CALIBRATION) and got["pair"] == "median"
        for x in "ab":
            for tag, law, k in ((T.STATE1, first, multiple), ("", other, 1.0)):
                m, s = got[f"m_{x}{tag}"], got[f"sigma_{x}{tag}"]
                assert s == pytest.approx(k * sigma[x], rel=1e-12), (factor, x, tag)
                assert got[f"d_{x}{tag}"] == pytest.approx(detection(m, s, **law), abs=5e-6), (factor, x, tag)
                assert got[f"R_{x}{tag}"] == pytest.approx(reliability(m, s, **law), rel=1e-9), (factor, x, tag)
        # what the key states of the factor: (i) TF detection 0.5 and 0.1; (ii), (iii) the same log-means in every
        # state; (iv) the detection kept at 2 sigma; no difference in the baseline
        want_a = {"i": (0.5, 0.1)}.get(factor, (target["a"], target["a"]))
        if factor in ("ii", "iii"):
            assert got["m_a_state1"] == got["m_a"] == cal["m.median.TF"] and got["R_a_state1"] != got["R_a"]
            assert abs(got["d_a_state1"] - got["d_a"]) > 0.005 and (factor == "iii" or got["d_a_state1"] > 0.7)
        else:
            assert (got["d_a_state1"], got["d_a"]) == pytest.approx(want_a, abs=1e-9)
            assert (got["d_b_state1"], got["d_b"]) == pytest.approx((target["b"], target["b"]), abs=1e-9)
        if factor == "baseline":
            assert all(got[f"{c}{T.STATE1}"] == got[c] for c in ("d_a", "m_a", "sigma_a", "R_a", "R_b"))
        if factor == "iv":
            assert got["m_a_state1"] != got["m_a"] == cal["m.median.TF"] and got["R_a_state1"] > 0.9 > got["R_a"]
    # E6 on the scale-O row of state 1: the reliabilities of state 1, not those of the median pair or of states 2-4
    cell = small(D.cell("s1", "factor=ii,rho0=0.3"), 3)
    calib = T.calibration_values(cell, cal)
    r_a, r_b = (reliability(cal[f"m.median.{g}"], cal[f"sigma.{g}"], depth=9000.0) for g in ("TF", "target"))
    truth = {"L": {"mu": [0.25, 0.25, 0.25, 0.25], "delta": [0.0] * 4}, "O": {"mu": [0.1] * 4, "delta": [0.03] * 4}}
    row = one(T.summarise(cell, frame([contrast(r) for r in range(3)]), calib, truth), "M2-O contrast t")
    assert row["e6_corr"] == pytest.approx(math.tanh(0.25) * math.sqrt(r_a * r_b), rel=1e-9)
    assert row["e6_z"] == pytest.approx(math.atanh(row["e6_corr"])) and row["e6_corr"] > 1.5 * math.tanh(0.25) * \
        math.sqrt(cal["R.median.TF"] * cal["R.median.target"])
    assert (row["R_a_state1"], row["R_b_state1"]) == pytest.approx((r_a, r_b), rel=1e-9) and row["R_a"] < 0.4 < r_a
    table = T.frame("sim_cond_scale", [row])
    assert {"d_a_state1", "m_b_state1", "sigma_a_state1", "R_b_state1", "e6_z"} <= set(table.columns)
    assert "e6_corr" not in one(T.summarise(cell, frame([contrast(0)]), {"R_a": 0.4, "R_b": 0.4}, truth),
                                "M2-O contrast t")               # no reliability of state 1: no curve
    # a misspecification arm prints the log-means solved for the arm: the detection target with its zeros
    for arm, zero_p in (("zip", 0.2), ("gamma", 0.0)):
        got = T.calibration_values(D.cell("misspec", f"arm={arm},J=8,rho0=0"), cal)
        assert (got["m_a"], got["m_b"]) == (cal[f"m.{arm}.TF"], cal[f"m.{arm}.target"]) and "R_a" not in got
        assert got["m_a"] > cal["m.median.TF"] and (got["d_a"], got["d_b"]) == pytest.approx(cal.pair("median"))
        if arm == "zip":
            assert detection(got["m_a"], got["sigma_a"], zero_p=zero_p) == pytest.approx(target["a"], abs=1e-6)


def test_tau_columns_follow_the_report_of_the_calibration(monkeypatch):
    """``sim.cond_taucal``: 'every table reports tau, tau_b, tau_lat, tau_run and tau_run,lat'.  They are the
    realised values that the calibration reports for the cell, with its flag where it gives one."""
    made = pytest.importorskip("test_sim_cond_calibrate")
    from sagmb.sim.cond import calibrate
    cal, real = made.table(), calibrate.params

    def stated(**entries):
        def params(cell, calibration, truth=None, effect=None):
            p = real(cell, calibration, truth, effect)
            for key in ("tau_calibrated", "tau_laws", "tau_states", "tau_b_states"):
                p.report.pop(key, None)
            p.report.update({"tau_real": 0.061, "tau_b": 0.04} | entries)
            return p
        return params

    cell = D.cell("s2", "Delta_mix=1.0")
    monkeypatch.setattr(calibrate, "params", stated())
    bare = T.calibration_values(cell, cal)
    assert (bare["tau"], bare["tau_b"], bare["tau_lat"]) == (0.061, 0.04, 0.3) and "tau_calibrated" not in bare
    monkeypatch.setattr(calibrate, "params", stated(tau_calibrated=False, tau_laws=("first", "other", "other", "other"),
                                                    tau_states=np.array([0.09, 0.061, 0.061, 0.061]),
                                                    tau_b_states=np.array([0.05, 0.04, 0.04, 0.04])))
    own = T.calibration_values(cell, cal)
    assert (own["tau_calibrated"], own["tau_state1"], own["tau_b_state1"], own["tau"]) == (0, 0.09, 0.05, 0.061)
    rows = T.summarise(small(cell, 2), frame([contrast(r) for r in range(2)]), own)
    table = T.frame("sim_cond_mixture", rows)
    assert table[["tau", "tau_b", "tau_state1", "tau_b_state1"]].drop_duplicates().values.tolist() == \
        [[0.061, 0.04, 0.09, 0.05]] and table["tau_calibrated"].tolist() == [0] * len(table)
    monkeypatch.setattr(calibrate, "params", stated(tau_calibrated=True, tau_laws=("one",) * 4, tau_real=math.nan,
                                                    tau_states=np.full(4, 0.061), tau_b_states=np.full(4, 0.04)))
    one_law = T.calibration_values(cell, cal)                    # one law: no state-1 column; no value: no column
    assert one_law["tau_calibrated"] == 1 and not {"tau_state1", "tau"} & set(one_law)
    rows = T.summarise(small(cell, 2), frame([rec(r, "M0b", "state 1", decision=0, sf_within=0.01, sf_run=0.1,
                                                  sf_donor=0.1, sf_shared=0.02) for r in range(2)]), one_law)
    assert one(rows, "M0b", "state 1")["agreement"] == N.NOT_COMPUTED       # no tau: no predicted size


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
                k = 1.0 + 0.1 * "ODL".index(row.scale)          # the sums of every scale, each with its own values
                units |= {"sum_z": 3.0 + 0.1 * r, "sum_z2": k * (0.6 + 0.05 * r)} | {
                    f"sum_{c}": k * (0.2 + 0.01 * i + 0.002 * r) for i, c in enumerate(R.DVAR_COLUMNS.values())}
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
    calib = {"tau": 0.05, "tau_b": 0.03, "tau_lat": 0.4, "pair": "median", "sigma_a": 1.1, "R_a": 0.5, "other": 1.0,
             "tau_D": 0.04, "tau_L": 0.1}
    truth = {"O": {"mu": [0.31] * 4, "delta": [0.0] * 4, "se": [0.0] * 4, "se_mu": [0.004] * 4}}
    rows = T.summarise(cell, records, calib, truth)
    names = [f"M2-{s} {t}" for s in "ODL" for t in ("contrast t", "TREAT", "omnibus")]
    names += ["M0", "M0b", "PB1", "HKSJ", "M3", "CWB", "M1", "memento"] + [f"D-var {e}" for e in D.DVAR_ESTIMATES] * 3
    assert [x["method"] for x in rows] == names and all(x["cell_id"] == S0 and x["scenario"] == "s0" for x in rows)
    assert [x["scale"] for x in rows[-15:]] == [s for s in "ODL" for _ in range(5)]
    table = T.frame("sim_cond_size", rows)
    assert list(table.columns) == T.COLUMNS["sim_cond_size"] and str(table["n_events"].dtype) == "Int64"
    # the contrast t of scale O, a row that a rule also reads.  shared.mc_interval: outside a switching rule n
    # counts the testable replicates 'in which the method returned a decision', and the failures are 'counted and
    # reported next to the rate': the failed fit of r = 5 is in n_failed, not in x and not in n
    t = one(rows, "M2-O contrast t")
    assert (t["role"], t["class"], t["failures"], t["unit"]) == ("cond.j_min_rule:rung", "D", "excluded", "state 1")
    counts = ("R", "n_decided", "n_untestable", "n_failed", "n_events", "x", "n")
    assert [t[k] for k in counts] == [10, 10, 0, 1, 3, 3, 9]
    lo, hi = I.clopper_pearson(3, 9)
    assert (t["rate"], t["lo"], t["hi"]) == (3 / 9, lo, hi) and t["label"] == S.class_wording(S.bradley_label(lo, hi),
                                                                                             "D", 9)
    assert (t["x_01"], t["rate_01"], t["ratio_01"]) == (3, 3 / 9, pytest.approx(100 / 3))       # p < 0.01: r = 0, 1, 2
    assert (t["x_001"], t["lo_001"], t["hi_001"]) == (1,) + I.clopper_pearson(1, 9)             # p < 0.001: r = 0
    assert t["ratio_001"] == pytest.approx(1000 / 9)
    assert all(x["failures"] == "excluded" for x in rows if "failures" in x)
    df = np.array([3.5 + r for r in range(n) if r != 5])
    assert [t[f"df_q{q:02d}"] for q in (5, 25, 50, 75, 95)] == pytest.approx(np.quantile(df, T.QUANTILES).tolist())
    # sim.cond_j_min_size: the testable count, the not-testable fraction and the rate with the not-testable
    # replicates counted as non-rejections; next to them the rate at any df.  r = 0 has df 3.5: not testable
    assert (t["n_testable"], t["testable_fraction"]) == (9, 0.9)            # the failed fit counts as testable
    assert t["rate_testable"] == 2 / 8 and t["rate_all_replicates"] == 2 / 9        # r = 1, 2; the failure left out
    assert (t["n_any_df"], t["rate_any_df"], t["lo_any_df"], t["hi_any_df"]) == (9, 3 / 9) + I.clopper_pearson(3, 9)
    assert t["tau2_hat_mean"] == pytest.approx(0.0045) and (t["redraws"], t["absent"]) == (5, 0)
    assert (t["tau"], t["tau_b"], t["pair"], t["sigma_a"]) == (0.05, 0.03, "median", 1.1) and "other" not in t
    assert not {"tau_D", "tau_L"} & set(t)                       # used by the D-var rows, not printed with the cell
    # the Monte Carlo SE of each truth next to the bias that is measured against it
    assert (t["true_mu"], t["true_mu_se"], t["true_delta"], t["true_delta_se"]) == (0.31, 0.004, 0.0, 0.0)
    position = {c: i for i, c in enumerate(table.columns)}
    assert position["true_mu_se"] == position["true_mu"] + 1 < position["bias_mu"]
    assert math.isnan(one(rows, "M2-D contrast t")["true_mu_se"])           # no truth on scale D: none
    # TREAT: the application's reading of the same records, its own decision
    treat = one(rows, "M2-O TREAT")
    assert [treat[k] for k in ("n_decided", "n_untestable", "n_failed", "n_events", "n")] == [9, 1, 1, 2, 8]
    assert treat["failures"] == "excluded" and treat["role"] == "" and treat["x_01"] == 2      # r = 1, 2; not r = 0
    assert (treat["n_any_df"], treat["rate_any_df"]) == (9, 3 / 9)          # r = 0, 1, 2: also below the floor
    assert (treat["lo_any_df"], treat["hi_any_df"]) == I.clopper_pearson(3, 9)
    omnibus = one(rows, "M2-O omnibus")
    assert [omnibus[k] for k in ("n_decided", "n_untestable", "n_events")] == [7, 3, 1] and omnibus["unit"] == R.OMNIBUS
    assert (omnibus["n_any_df"], omnibus["rate_any_df"]) == (10, 0.1) and omnibus["hi_any_df"] == \
        I.clopper_pearson(1, 10)[1]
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
    # D-var (sim.cond_s0: 'outputs per cell, scale and method ... D-var ratios'): on every scale the mean estimate
    # over (the variance of z over units and replicates minus the between-donor variance of the scale's z)
    for scale, tau in (("O", 0.05), ("D", 0.04), ("L", 0.1)):
        units = records[(records["method"] == f"M2-{scale}") & (records["unit"] == R.UNITS)]
        for name, column in R.DVAR_COLUMNS.items():
            got = one(rows, f"D-var {name}", scale=scale)
            values = units[["n_eligible", "sum_z", "sum_z2", f"sum_{column}"]].to_numpy(float)
            tot = values.sum(axis=0)
            total = (tot[2] - tot[1] ** 2 / tot[0]) / (tot[0] - 1)
            assert got["ratio"] == pytest.approx(tot[3] / tot[0] / (total - tau ** 2))
            assert (got["z_variance"], got["tau2_scale"], got["mc_variance"], got["mean_variance"]) == pytest.approx(
                (total, tau ** 2, total - tau ** 2, tot[3] / tot[0]))
            assert (got["ratio_lo"], got["ratio_hi"]) == S.bootstrap_interval(
                values, T.pooled_variance_ratio(tau ** 2), cell.mcboot("dvar"))
            assert got["ratio_lo"] < got["ratio"] < got["ratio_hi"] and got["label_kind"] == "ratio"
            assert (got["unit"], got["class"], got["R"]) == (R.UNITS, "", 10)
    ratios = {s: one(rows, "D-var jackknife", scale=s)["ratio"] for s in "ODL"}
    assert len({round(x, 6) for x in ratios.values()}) == 3      # each scale from its own sums
    # without the heterogeneity of a scale its rows hold the mean estimate and the variance of z, and no ratio
    bare = [x for x in T.summarise(cell, records, {"tau": 0.05}) if x["method"].startswith("D-var")]
    assert len(bare) == 15 and [math.isnan(x.get("ratio", math.nan)) for x in bare] == [False] * 5 + [True] * 10
    assert all(x["z_variance"] > 0 and x["mean_variance"] > 0 and "tau2_scale" not in x for x in bare[5:])
    assert all("ratio" not in x for x in T.summarise(cell, records) if x["method"].startswith("D-var"))


def test_heterogeneity_of_scales_l_and_d_for_the_d_var_rows_of_s0():
    """The between-donor SD of the true unit z that the S0 D-var rows take out.  Scale L: the SD over b + u ~
    N(0, tau_lat^2) of atanh(clip(rho_lambda(tanh(atanh(rho0) + b + u)))) (``sim.cond_truth``, the law of mu^L), here
    by adaptive quadrature.  Scale D: the variance over the truth donors of the 10,000-cell unit z, n_donors se_mu^2,
    less the sampling variance 1 / (n - 3) of such a unit."""
    from scipy import integrate
    from scipy.stats import norm
    sa, sb, rho0, tau_lat = 0.8, 0.9, 0.3, 0.25

    def z(x):
        r = math.expm1(math.tanh(math.atanh(rho0) + tau_lat * x) * sa * sb) / math.sqrt(math.expm1(sa ** 2)
                                                                                         * math.expm1(sb ** 2))
        return math.atanh(min(max(r, -0.99), 0.99))

    moment = [integrate.quad(lambda x: z(x) ** k * norm.pdf(x), -10, 10, epsabs=1e-13)[0] for k in (1, 2)]
    truth = {"D": {"mu": [0.2] * 4, "se_mu": [0.004] * 4}, "n_donors": 200}
    got = T.scale_heterogeneity(rho0, sa, sb, tau_lat, truth)
    assert got["tau_L"] == pytest.approx(math.sqrt(moment[1] - moment[0] ** 2), rel=1e-6) and 0.1 < got["tau_L"] < 0.25
    assert got["tau_D"] == pytest.approx(math.sqrt(200 * 0.004 ** 2 - 1 / 9997), rel=1e-12)
    assert T.scale_heterogeneity(rho0, sa, sb, 0.0, truth)["tau_L"] == pytest.approx(0.0, abs=1e-9)    # tau_lat = 0
    assert "tau_D" not in T.scale_heterogeneity(rho0, sa, sb, tau_lat)                 # no stored truth on D
    assert T.scale_heterogeneity(rho0, sa, sb, tau_lat, {"D": {"se_mu": [0.0005]}, "n_donors": 200})["tau_D"] == 0.0
    # through the calibration table and a stored truth: the values of an S0 cell, not printed with the cell
    truth_module = pytest.importorskip("sagmb.sim.cond.truth")
    cal = pytest.importorskip("test_sim_cond_calibrate").table()
    cell, zero = D.cell("s0", S0), np.zeros(4)
    stored = truth_module.Truth("s0", cell.cell_id, 4, mu={"D": zero + 0.2}, delta={"D": zero}, se={"D": zero},
                                se_mu={"D": zero + 0.006}, how={"D": "construction"}, n_donors=200)
    values, _ = T.cell_inputs(cell, truth_module.store(cal, stored, cell))
    assert values["tau_D"] == pytest.approx(math.sqrt(200 * 0.006 ** 2 - 1 / 9997))
    assert values["tau_L"] == T.scale_heterogeneity(0.3, cal["sigma.TF"], cal["sigma.target"], 0.3)["tau_L"] > 0
    assert not {"tau_D", "tau_L"} & set(T.CALIBRATION) and T.HETEROGENEITY == {"O": "tau", "D": "tau_D", "L": "tau_L"}
    assert "tau_L" not in T.calibration_values(D.cell("s1", "factor=baseline,rho0=0.3"), cal)


def test_coverage_width_and_bias_against_a_truth():
    cell = small(D.cell("misspec", "arm=gamma,J=8,rho0=0.3"), 5)
    est = [0.05, 0.12, 0.30, -0.02, 0.11]
    rows = [contrast(r, 0.2, e, 0.05, 6.0, method="M2-L", mu=0.4 + e) for r, e in enumerate(est)]
    rows[3]["status"] = store.UNTESTABLE                        # r = 3: no interval in the counted replicates
    truth = {"L": {"mu": [0.5, 0.4, 0.4, 0.4], "delta": [0.1, 0.0, 0.0, 0.0], "se": [0.001] * 4,
                   "se_mu": [0.007, 0.008, 0.008, 0.008]}}
    t = one(T.summarise(cell, frame(rows), None, truth), "M2-L contrast t")
    assert (t["true_mu_se"], t["true_delta_se"]) == (0.007, 0.001)          # the Monte Carlo error of each truth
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
    # a row that cond.l_scale_switch reads: its summary leaves the failed fit of r = 5 out of the rate and counts
    # it (shared.mc_interval, outside a switching rule); the count of the rule is the row of the switch inputs
    assert (t["failures"], t["n"], t["x"], t["n_failed"]) == ("excluded", 6, 2, 1)
    assert t["role"] == "cond.l_scale_switch:named" and t["l_elig_fraction"] == sum(map(sum, donors)) / 320
    eligible = [x for d in donors[:7] for x in d if x >= 5]     # states with 5 donors or more, testable replicates
    assert t["l_elig_donors_median"] == np.median(eligible) == 9.0
    assert [t[f"l_state1_donors_{q}"] for q in ("min", "q25", "median", "q75", "max")] == [5, 6.5, 8, 11.5, 16]
    assert [(t[f"n_{b}"], t[f"x_{b}"]) for b in ("5_7", "8_11", "12")] == [(3, 1), (2, 1), (1, 0)]
    assert t["rate_5_7"] == pytest.approx(1 / 3) and t["rate_12"] == 0.0            # 12 donors: r = 6; r = 5 failed
    switch, = [x for x in T.switch_rows(cell, frame(rows)) if x["entry"] == 2]
    assert [switch[k] for k in ("n_decided", "n_failed", "n_events")] == [7, 1, 2]  # the rule: x = 3 of n = 7
    assert "l_elig_fraction" not in one(T.summarise(cell, frame(rows)), "M2-L TREAT")


def test_j4_rows_print_the_rate_at_any_df_next_to_the_application_reading(tmp_path):
    """``sim.cond_j_min_size``: 'a replicate whose contrast has df < 4 is not testable and is left out of the
    numerator and the denominator (the testable count, the not-testable fraction and the rate with not-testable
    replicates counted as non-rejections are reported)'; the J = 4 exception is for the 30 rule cells.  Every
    scale-O contrast row of a J = 4 cell holds both readings: the application's and the rate at any df."""
    def scripted(free: bool):
        rows = []
        for r in range(20):                                     # df >= 4 in r = 18, 19; rejections in r = 0, 1, 18
            df = 4.1 if r >= 18 else 3.2
            status = store.DECIDED if free or df >= 4 else store.UNTESTABLE
            rows.append(contrast(r, 0.01 if r in (0, 1, 18) else 0.5, df=df, status=status))
            rows.append(rec(r, "M2-O", R.OMNIBUS, store.UNTESTABLE, decision=int(r == 3), p_value=0.5, df=1.2,
                            testable=0))
        return frame(rows)

    plain = D.cell("s0", "J=4,nbar=200,tau=0.2,rho0=0.3,pair=median")
    power = D.cell("s3", "arm=full,delta_1=0.15,J=4,nbar=50,tau=0.05")
    rule = D.cell("s0", "J=4,nbar=200,tau=0.05,rho0=0.3,pair=median")
    assert not plain.row("M2-O").roles and not power.row("M2-O").roles and rule.row("M2-O").has_role(D.J_MIN, "rung")
    any_df = (20, 3 / 20) + I.clopper_pearson(3, 20)
    for cell in (plain, power):                                 # outside the rule cells the floor holds
        out = T.summarise(small(cell, 20), scripted(free=False))
        t = one(out, "M2-O contrast t")
        assert [t[k] for k in ("R", "n_decided", "n_untestable", "n", "x")] == [20, 2, 18, 2, 1]
        assert (t["n_testable"], t["testable_fraction"], t["rate_testable"], t["rate"]) == (2, 0.1, 0.5, 0.5)
        assert t["rate_all_replicates"] == 1 / 20               # the 18 not-testable replicates as non-rejections
        assert (t["n_any_df"], t["rate_any_df"], t["lo_any_df"], t["hi_any_df"]) == any_df
        treat, omnibus = one(out, "M2-O TREAT"), one(out, "M2-O omnibus")
        assert (treat["n"], treat["x"]) == (2, 1) and (treat["n_any_df"], treat["rate_any_df"]) == (20, 3 / 20)
        assert (omnibus["n"], omnibus["n_any_df"], omnibus["rate_any_df"]) == (0, 20, 1 / 20)
    # a rule cell: the stored row is the rule's reading, at any df; the application's reading stands next to it
    t = one(T.summarise(small(rule, 20), scripted(free=True)), "M2-O contrast t")
    assert [t[k] for k in ("R", "n_decided", "n_untestable", "n", "x")] == [20, 20, 0, 20, 3]
    assert (t["rate"], t["lo"], t["hi"]) == (3 / 20,) + I.clopper_pearson(3, 20) == any_df[1:]
    assert (t["n_testable"], t["testable_fraction"], t["rate_testable"]) == (2, 0.1, 0.5)
    assert t["rate_all_replicates"] == 0.05
    assert (t["n_any_df"], t["rate_any_df"], t["lo_any_df"], t["hi_any_df"]) == any_df
    # the same from the records of the analysis: three hand-built datasets with 4 donors per state
    from test_sim_cond_replicate import dataset
    for cell, free in ((plain, False), (rule, True)):
        tiny = small(cell, 3)
        st = store.Store(tmp_path, tiny.stem)
        store.run(st, 3, lambda r: R.analyse(tiny, r, dataset(40 + r, J=4, donors=6)))
        table = T.table("sim_cond_size", [tiny], tmp_path, {tiny.stem: {"tau": 0.05, "tau_D": 0.05, "tau_L": 0.1}})
        t = table[table["method"] == "M2-O contrast t"].iloc[0]
        assert t["df_q95"] < 4 and (t["n_testable"], t["n_any_df"]) == (0, 3) and math.isnan(t["rate_testable"])
        assert (t["n_decided"], t["n_untestable"]) == ((3, 0) if free else (0, 3))
        assert t["rate_any_df"] in (0, 1 / 3, 2 / 3, 1) and (t["rate"] == t["rate_any_df"] if free
                                                           else math.isnan(t["rate"]))
        pb1 = table[table["method"] == "PB1"].iloc[0]           # PB1 keeps the floor in every cell
        assert (pb1["n_decided"], pb1["n_any_df"]) == (0, 3) and 0 <= pb1["lo_any_df"] <= pb1["hi_any_df"] <= 1
        dvar = table[table["method"].str.startswith("D-var")]   # the sums of S0 on every scale of the replicate
        assert dvar["scale"].tolist() == [s for s in "ODL" for _ in range(5)] and (dvar["R"] == 3).all()
        assert (dvar["mean_variance"] > 0).all() and (dvar["z_variance"] > 0).all()
        assert dvar["tau2_scale"].tolist() == pytest.approx([0.0025] * 10 + [0.01] * 5)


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
    assert (x, n) == (3, 10)                                    # the rule: a failed fit is a rejection
    # the summary row of the same test has the same counts and leaves the failure out of its rate
    t = one(T.summarise(rung, records), "M2-O contrast t")
    assert [t[k] for k in ("R", "n_decided", "n_untestable", "n_failed", "n_events")] == \
        [row[k] for k in ("R", "n_decided", "n_untestable", "n_failed", "n_events")]
    assert (t["x"], t["n"], t["failures"]) == (2, 9, "excluded") and (t["lo"], t["hi"]) == I.clopper_pearson(2, 9)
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
    assert size.equals(pd.read_csv(tmp_path / "tables" / "sim_cond_size.csv"))
    assert len(size) == 32 and size["method"].str.startswith("D-var").sum() == 15       # five per scale O, D, L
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
    calib = {full.stem: {"tau": 0.05, "tau_b": 0.03, "R_a": 0.1, "R_b": 0.9, "R_a_state1": 0.4, "R_b_state1": 0.9}}
    table = T.table("sim_cond_scale", [full], tmp_path, calib, {full.stem: truth})
    assert table["method"].tolist() == [f"M2-{s} {t}" for s in ("O", "D", "L", "L2") for t in
                                        ("contrast t", "TREAT", "omnibus")] + ["M0b", "CWB"]
    assert (table["R"] == 3).all() and (table["n_decided"] + table["n_untestable"] == 3).all()
    first = table.iloc[0]                                       # the E6 curve at the reliabilities of state 1
    assert first["e6_corr"] == pytest.approx(math.tanh(0.3) * 0.6) and first["label_kind"] == "band"
    assert first["e6_z"] == pytest.approx(math.atanh(math.tanh(0.3) * 0.6)) and first["R_a"] == 0.1
    assert table.loc[table["scale"] == "L", "label_kind"].tolist() == ["Bradley"] * 3
    assert table.loc[table["method"] == "M2-L contrast t", "role"].item() == "cond.l_scale_switch:named"
    assert table.loc[table["method"] == "M0b", "predicted"].between(0.05, 1.0).all()
