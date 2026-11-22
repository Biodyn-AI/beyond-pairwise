"""Summary tables of the cell-level scenarios of the C1 simulation study, from the stored replicate records.

``sim.cond_metrics`` names the tables: ``sim_cond_size`` (S0 and the misspecification arms), ``sim_cond_varcal``
(D-var), ``sim_cond_scale`` (S1), ``sim_cond_mixture`` (S2 and S2b), ``sim_cond_power`` (its S3 rows),
``sim_cond_comp`` (compositional arm) and ``sim_cond_run`` (run arm), each with one row per cell id, method and
scale, and ``sim_cond_switch_inputs`` (here the rows of ``sim.switch_register`` entries 1 and 2).  :func:`summarise`
gives the rows of one cell, :func:`table` one table of a list of cells, :func:`switch_inputs` the count rows of the
two switching rules, and :func:`write_tables` writes every table of the cells whose replicates are complete.  The
rows of S4a, S4b, S5 and S6 come from their own modules (:data:`SUMMARIES`; ``extra`` of :func:`write_tables`).

Keys followed (``PRESPECIFIED`` of ``sagmb.common``): ``sim.cond_metrics``; the metrics clauses of ``sim.cond_s0``,
``sim.cond_j_min_size``, ``sim.cond_s1``, ``sim.cond_s2``, ``sim.cond_s2b``, ``sim.cond_s3``, ``sim.cond_misspec``,
``sim.cond_compositional``, ``sim.cond_run`` and ``sim.cond_dvar``; ``sim.cond_truth`` (the TREAT boundary size with
the truth SE and the implied range); ``sim.cond_taucal`` ('every table reports tau, tau_b, tau_lat, tau_run and
tau_run,lat'); ``cond.size_formula`` and ``cond.diagnostics``; ``cond.j_min_rule`` and ``cond.l_scale_switch`` with
``sim.switch_rules`` (ii) and ``sim.switch_register`` (input tables, entries 1 and 2); ``shared.mc_interval``,
``shared.bradley_rule`` and ``sim.replicate_policy`` through ``sagmb.sim.summary`` and ``sagmb.sim.intervals``.

From records to table rows (record columns as ``sagmb.sim.cond.replicate`` writes them; a row reads the
replicates r < the R of its design row):

* method ``M2-<s> contrast t``, unit ``state <k>``: the record (M2-<s>, ``state <k>``).  Counts from ``status``
  and ``decision``; ``rate``, ``lo``, ``hi`` by Clopper-Pearson; tail rates from ``p_value`` < 0.01 and < 0.001 (S0);
  the testable fraction and the df quantiles from ``testable`` and ``df``; coverage and width from ``lo``, ``hi``
  and the true delta; bias and RMSE of delta-hat and mu-hat from ``estimate``, ``mu`` and the truths; the rate at
  any df from ``decision`` (kept below the floor); ``tau2_hat_mean`` and the scale-L columns (``l_elig_fraction``,
  ``l_elig_donors_median``, the distribution of state 1's eligible donors and the size by that number) from the
  record (M2-<s>, ``units``): ``tau2``, ``n_eligible``, ``n_units``, ``donors_<k>``.
* method ``M2-<s> TREAT``: the same record with the decision ``p_treat`` < alpha, testable when ``testable`` is 1.
* method ``M2-<s> omnibus``: the record (M2-<s>, ``omnibus``).
* ``M0``, ``M0b``, ``PB1``, ``HKSJ``, ``M3``, ``M1``, ``memento``, ``CWB``: their records (PB1 also with its rate
  at any df, from the decision kept below the floor).  M0b rows of S0, S1, S2 and the run arm add the size
  predicted by ``cond.size_formula`` from ``sf_within``, ``sf_run``, ``sf_donor`` and ``sf_shared`` of each decided
  replicate and the cell's tau, tau_b and tau_run (calibration); M0 rows of S2 add the means of the E5a
  components; the row ``M0 state 2 minus state 1`` is the paired difference of the two M0 decisions.
* ``run-split placebo``: the pooled rate over the unit records of every replicate, with the Korn-Graubard interval
  (the replicate is the cluster) and the prediction from ``n_run0``, ``n_run1`` and tau_run.
* ``D-var <estimate>`` (S0, scale O) and the rows of ``sim_cond_varcal``: the ratio of the mean variance estimate
  to the Monte Carlo variance of z, from the sums of the ``units`` record (S0) or the D-var records, with the
  replicate-bootstrap percentile interval on the cell's ``.mcboot`` stream.
* every row: the calibration values of its cell, and ``redraws`` and ``absent`` summed over the ``dataset``
  records.
* switch inputs: the counts of the record (M2-O, ``state 1``) in the rung and check cells of ``cond.j_min_rule``
  and of (M2-L, ``state 1``) in the named and veto cells of ``cond.l_scale_switch``, as stored: the J = 4 rung rows
  are stored without the df floor and scale L with its testability at 5 donors.

Rates.  Outside a switching rule a failure is left out of n and reported (``n_failed``); in a row that a rule
reads x = n_events + n_failed over n = n_decided (column ``failures``: 'excluded' or 'event').  Labels: a size (a
null with true delta 0 on the row's scale) takes the Bradley label with the wording of its class and the
probability of 'calibrated'; a rate at a latent null whose true delta is not 0 takes the band label; a power takes
none.  The calibration values and the truths of a cell are plain numbers (see :func:`summarise`); the objects of
``sagmb.sim.cond.calibrate`` and ``sagmb.sim.cond.truth`` are read through :func:`cell_inputs`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
import pandas as pd
from scipy import special

from sagmb import common
from sagmb.cond import naive as N
from sagmb.sim import intervals, labels, summary
from sagmb.sim.cond import design as D
from sagmb.sim.cond import replicate as R
from sagmb.sim.store import DECIDED, UNTESTABLE, Store

ALPHA = float(common.PRESPECIFIED["shared"]["alpha"])
M_FISHER_Z = float(common.PRESPECIFIED["shared"]["margins"]["cond_m_fisher_z"])
TAILS = ((0.01, "01"), (0.001, "001"))                    # sim.cond_metrics: tail rates of S0
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)                 # df quantiles
DONOR_BANDS = (("5_7", 5, 7), ("8_11", 8, 11), ("12", 12, math.inf))    # cond.l_scale_switch: size by donors
SIZE, ARTEFACT, POWER, THREE_WAY = "size", "artefact", "power", "three-way"
ENTRY = {D.J_MIN: 1, D.L_SCALE: 2}                        # sim.switch_register entries read from these scenarios
FORMULA_SCENARIOS = ("s0", "s1", "s2", "run")             # cond.size_formula: M0b in S0, S1, S2 and the run arm
PAIRED = "M0 state 2 minus state 1"
SWITCH = "sim_cond_switch_inputs"
SCENARIOS = ("s0", "misspec", "dvar", "s1", "s2", "s2b", "s3", "comp", "run")
PAIR_METHODS = ("HKSJ", "M3", "M1", "memento")

_ID = ["scenario", "cell_id", "method", "scale", "unit", "class", "role"]
_COUNTS = ["R", "n_decided", "n_untestable", "n_failed", "n_events", "failures", "n", "x"]
_RATE = ["rate", "lo", "hi", "label_kind", "label", "p_calibrated", "true_delta", "true_delta_se"]
_CONTRAST = ["testable_fraction", "rate_all_replicates", "n_any_df", "rate_any_df"] + \
    [f"df_q{int(100 * q):02d}" for q in QUANTILES] + \
    ["coverage", "coverage_lo", "coverage_hi", "width", "width_lo", "width_hi", "se_mean", "n_estimates",
     "delta_hat_mean", "bias_delta", "bias_delta_lo", "bias_delta_hi", "rmse_delta", "rmse_delta_lo",
     "rmse_delta_hi", "true_mu", "mu_hat_mean", "bias_mu", "bias_mu_lo", "bias_mu_hi", "rmse_mu", "rmse_mu_lo",
     "rmse_mu_hi", "tau2_hat_mean"]
_L = ["l_elig_fraction", "l_elig_donors_median"] + \
    [f"l_state1_donors_{q}" for q in ("min", "q25", "median", "q75", "max")] + \
    [f"{c}_{b}" for b, _, _ in DONOR_BANDS for c in ("n", "x", "rate")]
_TAIL = [f"{c}_{t}" for _, t in TAILS for c in ("x", "rate", "lo", "hi", "ratio")]
_FORMULA = ["predicted", "band_lo", "band_hi", "agreement", "observed_minus_predicted", "difference_lo",
            "difference_hi"]
_RATIO = ["ratio", "ratio_lo", "ratio_hi", "mean_variance", "mc_variance"]
_CELL = ["pair", "d_a", "d_b", "sigma_a", "sigma_b", "m_a", "m_b", "tau", "tau_b", "tau_lat", "tau_run",
         "tau_run_lat", "redraws", "absent"]
_BASE = _ID + _COUNTS + _RATE + _CONTRAST + _L
COLUMNS = {
    "sim_cond_size": _BASE + _TAIL + _FORMULA + _RATIO + _CELL,
    "sim_cond_varcal": _ID + ["R", "n_decided", "n_untestable"] + _RATIO + _CELL,
    "sim_cond_scale": _BASE + _FORMULA + ["e6_corr", "R_a", "R_b"] + _CELL,
    "sim_cond_mixture": _BASE + _FORMULA + ["r_pooled_mean", "r_w_mean", "r_d_mean", "r_s_mean", "tau2_inflation",
                                            "n_dropped"] + _CELL,
    "sim_cond_power": _BASE + ["rate_implied_lo", "rate_implied_hi", "latent_delta", "rho_1", "ceiling_low",
                               "ceiling_median", "ceiling_high"] + _CELL,
    "sim_cond_comp": _ID[:5] + ["analysis"] + _ID[5:] + _COUNTS + _RATE + _CONTRAST + _L + _CELL,
    "sim_cond_run": _ID + _COUNTS + _RATE + _CONTRAST + _FORMULA + ["n_tests", "clusters", "design_effect",
                                                                    "boot_lo", "boot_hi"] + _CELL,
    SWITCH: ["entry", "rule", "cell_id", "role", "method", "candidate", "decision", "R", "n_decided",
             "n_untestable", "n_failed", "n_events", "replicates"],
}
INTEGERS = ("R", "n_decided", "n_untestable", "n_failed", "n_events", "n", "x", "n_any_df", "n_estimates",
            "n_dropped", "n_tests", "clusters", "redraws", "absent", "entry") + \
    tuple(f"{c}_{b}" for b, _, _ in DONOR_BANDS for c in ("n", "x")) + tuple(f"x_{t}" for _, t in TAILS)
CALIBRATION = ("pair", "d_a", "d_b", "sigma_a", "sigma_b", "m_a", "m_b", "tau", "tau_b", "tau_lat", "tau_run",
               "tau_run_lat", "latent_delta", "rho_1", "ceiling_low", "ceiling_median", "ceiling_high", "R_a", "R_b")


# ----------------------------------------------------------------------------
# Truths, calibration values, kinds of rate
# ----------------------------------------------------------------------------


def null_kind(cell, scale: str, analysis: str = "") -> str:
    """What a rejection rate of a cell is on a scale: 'size' (a null whose true delta is 0 on that scale),
    'artefact' (a latent null whose true delta on the scale is not 0: the artefactual-conditionality rate of
    ``sim.cond_metrics``) or 'power' (S3).  ``raw``, the scale of memento, reads as scale O."""
    sc = cell.scenario
    latent = scale in ("L", "L2")
    if sc in ("s0", "misspec", "run"):
        return SIZE
    if sc == "comp":
        return ARTEFACT if analysis == R.LIB_ALL else SIZE
    if sc == "s1":
        factor = cell.value("factor")
        return SIZE if factor == "baseline" or (latent and factor != "iv") else ARTEFACT
    if sc == "s2":
        return SIZE if latent else ARTEFACT
    if sc == "s2b":
        return ARTEFACT
    if sc == "s3":
        return POWER
    raise ValueError(f"no rate in the scenario {sc!r}")


def truth_values(truth, scale: str, analysis: str, k: int) -> tuple[float, float, float]:
    """``(mu_k, delta_k, SE of delta_k)`` of state ``k`` (0-based) on a scale, NaN where the truth has none.

    ``truth``: None; a mapping ``{scale: {'mu': [...], 'delta': [...], 'se': [...]}}`` with the lib_all analysis
    of the compositional arm under the key ``(scale, 'lib_all')``; or an object with the dictionaries ``mu``,
    ``delta`` and ``se`` per scale and a method ``of(analysis)`` (``truth.Truth``)."""
    if truth is None:
        return math.nan, math.nan, math.nan
    scale = "O" if scale == D.RAW else scale
    if hasattr(truth, "of"):
        t = truth.of(analysis)
        entry = {name: getattr(t, name, {}).get(scale) for name in ("mu", "delta", "se")}
    else:
        entry = truth.get((scale, analysis)) if analysis == R.LIB_ALL else truth.get(scale)
    out = []
    for name in ("mu", "delta", "se"):
        x = None if entry is None else entry.get(name)
        out.append(float(x[k]) if x is not None and len(x) > k else math.nan)
    return out[0], out[1], out[2]


def calibration_values(cell, calibration, truth=None) -> dict:
    """The calibration values that the tables print for a cell, from the calibration table
    (``calibrate.Calibration``): its detection pair with the two detections, the calibrated sigma_g and the m_g
    solved at that pair, the implied reliabilities, the realised scale-O tau, tau_b and tau_run with their latent
    values, and for S3 the latent Delta, rho_1 and the attenuation ceilings.

    The values are those of the pair, not of a state: what a scenario changes in a state (the detection of S1 (i),
    the sigma of S1 (iv), the shift of S2, the log-means solved again for the misspecification arms) is in the
    calibration table under its own names.  A D-var block has no donor effect and its log-means are solved for
    the detection of the block itself, so it takes its own detections and log-means.
    """
    from sagmb.sim.cond import calibrate
    rep = calibrate.params(cell, calibration, truth).report
    pair = rep["pair"]
    m, det = np.atleast_2d(rep["m"])[-1], rep.get("detection")
    out = {"pair": pair, "tau": rep.get("tau_real", rep.get("tau")), "tau_b": rep.get("tau_b"),
           "tau_lat": rep.get("tau_lat"), "tau_run": rep.get("tau_run_real"), "tau_run_lat": rep.get("tau_run_lat"),
           "latent_delta": rep.get("Delta"), "rho_1": rep.get("rho_1")}
    for i, (g, x) in enumerate(zip(calibrate.GENES, "ab")):
        out[f"sigma_{x}"] = calibration.get(f"sigma.{g}")
        if det is not None:                             # D-var: the block's own values
            out[f"m_{x}"], out[f"d_{x}"] = float(m[i]), float(det[i])
            continue
        out[f"m_{x}"] = calibration.get(f"m.{pair}.{g}", float(m[i]))
        out[f"d_{x}"] = calibration.get(f"pair.{pair}.{g}", calibration.get(f"det.{pair}.{g}"))
        out[f"R_{x}"] = calibration.get(f"R.{pair}.{g}")
    if cell.scenario == "s3":
        tau = labels.value_token(cell.value("tau"))
        for name in ("low", "median", "high"):
            out[f"ceiling_{name}"] = calibration.get(f"reach.ceiling.tau={tau}.{name}")
    return {k: v for k, v in out.items() if v is not None}


def _of(source, cell):
    """The entry of a cell in ``source``: None, a function of the cell, or a mapping keyed by ``cell.stem``."""
    if source is None:
        return None
    return source(cell) if callable(source) else source.get(cell.stem)


def cell_inputs(cell, calibration=None, truths=None) -> tuple[dict | None, object]:
    """``(calibration values, truth)`` of a cell.  ``calibration``: a ``calibrate.Calibration`` (the values are
    then read by :func:`calibration_values`, and a truth that ``truths`` does not give is read from the table), a
    mapping ``cell.stem -> dict`` or a function of the cell; ``truths``: a mapping ``cell.stem -> truth`` or a
    function of the cell."""
    truth = _of(truths, cell)
    if hasattr(calibration, "rows") and hasattr(calibration, "pair"):
        if truth is None and cell.scenario != "dvar":
            from sagmb.sim.cond import truth as truth_module
            truth = truth_module.from_rows(cell, calibration)
        return calibration_values(cell, calibration, truth), truth
    return _of(calibration, cell), truth


# ----------------------------------------------------------------------------
# Rows of rates
# ----------------------------------------------------------------------------


def _num(frame: pd.DataFrame, column: str) -> np.ndarray:
    """A column as floats, NaN where missing or where the records have no such column."""
    if column not in frame.columns:
        return np.full(len(frame), np.nan)
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _mean(values) -> tuple[float, float, float]:
    """``intervals.mean_interval`` of the finite values, NaN with fewer than two."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return (float(v[0]) if v.size else math.nan), math.nan, math.nan
    return intervals.mean_interval(v)


def _rmse(errors) -> tuple[float, float, float]:
    e = np.asarray(errors, dtype=float)
    e = e[np.isfinite(e)]
    return intervals.rmse_interval(e) if e.size >= 2 else (math.nan, math.nan, math.nan)


def label_columns(kind: str, lower: float, upper: float, row_class: str, n: int) -> dict:
    """The label of a rate by its kind: the Bradley label in the wording of the row's class, with the probability
    that a method of size 0.05 is 'calibrated' at n (a size); the band label (an artefact rate); none (a power)."""
    if kind == SIZE:
        label = summary.class_wording(summary.bradley_label(lower, upper), row_class, int(n))
        return {"label_kind": "Bradley", "label": label, "p_calibrated": summary.p_calibrated(n)}
    if kind == ARTEFACT:
        return {"label_kind": "band", "label": summary.band_label(lower, upper)}
    return {"label_kind": "", "label": ""}


def rate_row(sub: pd.DataFrame, row_class: str, kind: str, failures: str = "excluded",
             column: str = "decision") -> dict:
    """Counts, rate, Clopper-Pearson limits and label of one test of a cell from its records ``sub`` (one row per
    replicate): the integer counts of ``summary.counts`` and the rate of ``summary.rate_interval`` under the
    failure reading ``failures``."""
    c = summary.counts(sub, by=[], decisions={"rejection": column}).iloc[0]
    counts = {k: int(c[k]) for k in ("R", "n_decided", "n_untestable", "n_failed", "n_events")}
    rate = summary.rate_interval(counts["n_events"], counts["n_decided"], counts["n_failed"], failures)
    out = counts | {"failures": failures, "n": rate.n, "x": rate.x, "rate": rate.rate, "lo": rate.lower,
                    "hi": rate.upper}
    return out | label_columns(kind, rate.lower, rate.upper, row_class, rate.n)


def application_reading(sub: pd.DataFrame) -> pd.DataFrame:
    """The records of a contrast with the df floor applied: a row whose ``testable`` is 0 is 'untestable', whatever
    its stored status (the J = 4 rung rows are stored without the floor)."""
    out = sub.copy()
    out["status"] = np.where(_num(sub, "testable") == 0, UNTESTABLE, sub["status"].astype(object))
    return out


def _indicator(values: np.ndarray, level: float) -> np.ndarray:
    """1.0 where a p-value is below ``level``, 0.0 where it is not, NaN where there is none."""
    return np.where(np.isfinite(values), (values < level).astype(float), np.nan)


def tail_columns(sub: pd.DataFrame, p_column: str, failures: str) -> dict:
    """Rejection rates at alpha = 0.01 and 0.001 with their Clopper-Pearson limits and their ratio to nominal."""
    out = {}
    for level, tag in TAILS:
        frame = sub.assign(_tail=_indicator(_num(sub, p_column), level))
        c = summary.counts(frame, by=[], decisions={"tail": "_tail"}).iloc[0]
        rate = summary.rate_interval(int(c["n_events"]), int(c["n_decided"]), int(c["n_failed"]), failures)
        out |= {f"x_{tag}": rate.x, f"rate_{tag}": rate.rate, f"lo_{tag}": rate.lower, f"hi_{tag}": rate.upper,
                f"ratio_{tag}": rate.rate / level}
    return out


def any_df_columns(sub: pd.DataFrame) -> dict:
    """The rejection rate over every replicate with a statistic, whatever its df (the decision is stored below
    the floor of 4 degrees of freedom too)."""
    decision = _num(sub, "decision")
    has = np.isfinite(decision)
    return {"n_any_df": int(has.sum()), "rate_any_df": float(decision[has].mean()) if has.any() else math.nan}


def contrast_columns(sub: pd.DataFrame, counted: np.ndarray, true_delta: float, true_mu: float,
                     failures: str = "excluded") -> dict:
    """What ``sim.cond_metrics`` asks for a contrast test next to its rate.

    ``sub``: the records of the contrast (one per replicate); ``counted``: the rows that enter the n of its rate.
    The testable fraction (df >= 4) and the rate with the not-testable replicates counted as non-rejections are
    those of the application's reading (a failure is a rejection there under ``failures='event'``); the rate at
    any df counts every replicate with a statistic; the df quantiles and the bias and RMSE of delta-hat and
    mu-hat use every replicate with a fit; coverage of the true delta, the mean width and the mean CR2 SE use the
    counted replicates.
    """
    status = sub["status"].astype(object).to_numpy()
    app = np.where(_num(sub, "testable") == 0, UNTESTABLE, status)
    decision, n_rows = _num(sub, "decision"), len(sub)
    lo, hi, est, mu, df = (_num(sub, c) for c in ("lo", "hi", "estimate", "mu", "df"))
    events = (app == DECIDED) & (decision == 1)
    if failures == "event":
        events = events | ((app != DECIDED) & (app != UNTESTABLE))
    out = {"testable_fraction": float(np.mean(app != UNTESTABLE)) if n_rows else math.nan,
           "rate_all_replicates": float(events.sum() / n_rows) if n_rows else math.nan} | any_df_columns(sub)
    has_df = np.isfinite(df)
    for q in QUANTILES:
        out[f"df_q{int(100 * q):02d}"] = float(np.quantile(df[has_df], q)) if has_df.any() else math.nan
    inside = counted & np.isfinite(lo) & np.isfinite(hi)
    if inside.any() and math.isfinite(true_delta):
        covered = int(np.sum((lo[inside] <= true_delta) & (true_delta <= hi[inside])))
        limits = intervals.clopper_pearson(covered, int(inside.sum()))
        out |= {"coverage": covered / int(inside.sum()), "coverage_lo": limits[0], "coverage_hi": limits[1]}
    out["width"], out["width_lo"], out["width_hi"] = _mean((hi - lo)[inside])
    out["se_mean"] = _mean(_num(sub, "se")[inside])[0]
    out["n_estimates"] = int(np.isfinite(est).sum())
    out["delta_hat_mean"], out["mu_hat_mean"] = _mean(est)[0], _mean(mu)[0]
    for name, values, true in (("delta", est, true_delta), ("mu", mu, true_mu)):
        if math.isfinite(true):
            out[f"bias_{name}"], out[f"bias_{name}_lo"], out[f"bias_{name}_hi"] = _mean(values - true)
            out[f"rmse_{name}"], out[f"rmse_{name}_lo"], out[f"rmse_{name}_hi"] = _rmse(values - true)
    return out


def l_columns(sub: pd.DataFrame, units: pd.DataFrame, K: int, failures: str) -> dict:
    """The scale-L columns of the contrast of state 1 (``sim.cond_metrics``, ``cond.l_scale_switch``): the share of
    L-eligible units; over the L-testable replicates, the median number of donors with an L-eligible unit per
    L-eligible state, the distribution of that number for state 1 and the rejection rate by it (5-7, 8-11, 12 or
    more; a failure counted as the row's rate counts it)."""
    out: dict = {}
    n_units, n_eligible = _num(units, "n_units"), _num(units, "n_eligible")
    if np.nansum(n_units) > 0:
        out["l_elig_fraction"] = float(np.nansum(n_eligible) / np.nansum(n_units))
    donors = pd.DataFrame({k: _num(units, f"donors_{k + 1}") for k in range(K)}, index=units["replicate"].to_numpy())
    status = pd.Series(sub["status"].astype(object).to_numpy(), index=sub["replicate"].to_numpy())
    decision = pd.Series(_num(sub, "decision"), index=status.index)
    testable = status.index[(status != UNTESTABLE).to_numpy()]
    d = donors.reindex(testable).to_numpy()
    if d.size:
        eligible = d[d >= R.L_MIN_DONORS]
        out["l_elig_donors_median"] = float(np.median(eligible)) if eligible.size else math.nan
        first = d[:, 0]
        names = ("min", "q25", "median", "q75", "max")
        out |= {f"l_state1_donors_{q}": float(x) for q, x in zip(names, np.quantile(first, (0, 0.25, 0.5, 0.75, 1)))}
        st, dec = status.reindex(testable).to_numpy(), decision.reindex(testable).to_numpy()
        failed, event = st != DECIDED, (st == DECIDED) & (dec == 1)
        for tag, low, high in DONOR_BANDS:
            band = (first >= low) & (first <= high)
            x, n = summary.rate_counts(int(event[band].sum()), int(band.sum()), int(failed[band].sum()), failures)
            out |= {f"n_{tag}": n, f"x_{tag}": x, f"rate_{tag}": x / n if n else math.nan}
    return out


def formula_columns(sub: pd.DataFrame, rate: dict, calib: dict | None) -> dict:
    """The size of M0b predicted by ``cond.size_formula`` in its shared-donor form, next to the observed one: the
    mean over the decided replicates of each replicate's predicted size with its realised design and the cell's
    scale-O tau, tau_b and tau_run; the band from f = 1 to f = 1.06 and the agreement label."""
    calib = calib or {}
    tau, tau_b, tau_run = (calib.get(k) for k in ("tau", "tau_b", "tau_run"))
    if tau is None or tau_b is None:
        return {"agreement": N.NOT_COMPUTED}
    decided = (sub["status"] == DECIDED).to_numpy()
    within, run, donor, shared = (_num(sub, c)[decided] for c in R.FORMULA_COLUMNS)
    extra = (tau_run or 0.0) ** 2 * run + (tau ** 2 - tau_b ** 2) * donor + tau_b ** 2 * shared
    size = {f: N.predicted_size(within, f * within + extra) for f in (N.F_INDEPENDENT, N.F_FIELLER)}
    band = N.prediction_band(size[N.F_FIELLER], size[N.F_INDEPENDENT], size[N.F_FIELLER])
    return _agreement(rate, band)


def _agreement(rate: dict, band: N.Band) -> dict:
    a = N.agreement(rate["rate"], rate["lo"], rate["hi"], band)
    return {"predicted": band.p_mean, "band_lo": band.lo, "band_hi": band.hi, "agreement": a.label,
            "observed_minus_predicted": a.difference, "difference_lo": a.lower, "difference_hi": a.upper}


def treat_range(delta: float, se_truth: float, mean_se: float, m: float = M_FISHER_Z,
                alpha: float = ALPHA) -> tuple[float, float]:
    """The TREAT rejection rates implied by a true delta of ``delta`` -+ 2 ``se_truth`` (``sim.cond_truth``):
    one-sided normal approximation Phi((|delta| - m) / mean_se - z_(1 - alpha)) with the cell's mean CR2 SE."""
    z = special.ndtri(1.0 - alpha)
    lo, hi = (float(special.ndtr((abs(delta) + s * 2.0 * se_truth - m) / mean_se - z)) for s in (-1.0, 1.0))
    return lo, hi


def ratio_row(values: np.ndarray, statistic: Callable, label: str) -> dict:
    """A ratio of replicate means with its replicate-bootstrap percentile interval (``shared.mc_interval``);
    ``values`` holds one row per replicate, in replicate order."""
    if len(values) < 2:
        return {"ratio": math.nan, "ratio_lo": math.nan, "ratio_hi": math.nan}
    ratio = statistic(values)
    lo, hi = summary.bootstrap_interval(values, statistic, label) if math.isfinite(ratio) else (math.nan, math.nan)
    return {"ratio": ratio, "ratio_lo": lo, "ratio_hi": hi}


def variance_ratio(values: np.ndarray) -> float:
    """Mean of the variance estimates (column 0) over the sample variance of z (column 1): the D-var ratio."""
    var = float(np.var(values[:, 1], ddof=1))
    return float(np.mean(values[:, 0])) / var if var > 0 else math.nan


def pooled_variance_ratio(tau2: float) -> Callable:
    """The D-var ratio of S0 from per-replicate sums (columns: units, sum z, sum z^2, sum of the variance
    estimates): the mean estimate over the variance of z over units and replicates minus the cell's tau^2."""
    def statistic(values: np.ndarray) -> float:
        n, sz, szz, sv = values.sum(axis=0)
        if n < 2:
            return math.nan
        within = (szz - sz * sz / n) / (n - 1.0) - tau2
        return float(sv / n / within) if within > 0 else math.nan
    return statistic


# ----------------------------------------------------------------------------
# The rows of one cell
# ----------------------------------------------------------------------------


class _Cell:
    """The records of one cell, split by (method, scale, analysis, unit), with its truths and calibration."""

    def __init__(self, cell, records: pd.DataFrame, calib: dict | None, truth) -> None:
        self.cell, self.calib, self.truth = cell, calib, truth
        rec = records.copy()
        for c in ("scale", "analysis", "unit"):
            rec[c] = rec[c].astype(object).where(rec[c].notna(), "") if c in rec.columns else ""
        self.columns = list(rec.columns)
        self.by_method = {m: g for m, g in rec.groupby("method", sort=False)}
        self.groups = {k: g for k, g in rec.groupby(["method", "scale", "analysis", "unit"], sort=False)}
        self.K = max([int(c.split("_")[1]) for c in rec.columns if c.startswith("donors_")] or [0])

    def get(self, row, unit: str) -> pd.DataFrame:
        """The records of a design row and unit on the replicates that the row reads, by replicate."""
        g = self.groups.get((row.method, row.scale, row.analysis, unit))
        if g is None:
            return pd.DataFrame(columns=self.columns)
        return g[g["replicate"] < row.n].sort_values("replicate", kind="stable")

    def ident(self, row, method: str, unit: str, role: bool = False) -> dict:
        out = {"scenario": self.cell.scenario, "cell_id": self.cell.cell_id, "method": method, "scale": row.scale,
               "unit": unit, "class": row.cls, "role": ""}
        if role:
            out["role"] = ";".join(f"{x.rule}:{x.role}" for x in row.roles)
        if self.cell.scenario == "comp":
            out["analysis"] = row.analysis
        return out

    def truth_columns(self, row, kind: str, k: int | None, pair: bool = False) -> tuple[dict, float, float]:
        """``true_delta`` (and its SE) of a row: of state ``k``, or mu_1 - mu_2 for a test of state 1 against
        state 2; 0 where the null is exact and no truth is given.  Also returns (true delta, true mu)."""
        mu = delta = se = math.nan
        if pair:
            mu_1, mu_2 = (truth_values(self.truth, row.scale, row.analysis, j)[0] for j in (0, 1))
            delta = mu_1 - mu_2
        elif k is not None:
            mu, delta, se = truth_values(self.truth, row.scale, row.analysis, k)
        if not math.isfinite(delta) and kind == SIZE and (pair or k is not None):
            delta, se = 0.0, 0.0
        return {"true_delta": delta, "true_delta_se": se}, delta, mu

    # -- M2 ---------------------------------------------------------------------------------------------------
    def m2(self, row) -> list[dict]:
        cell, out = self.cell, []
        kind = null_kind(cell, row.scale, row.analysis)
        units = self.get(row, R.UNITS)
        tau2_mean = _mean(_num(units, "tau2"))[0]
        boundary = cell.scenario == "s3" and cell.value("arm") == "boundary" and row.scale == "O"
        for k in R.TESTED_STATES.get(cell.scenario, (0,)):
            unit = R.state_unit(k)
            stored = self.get(row, unit)
            ruled = bool(row.roles) and k == 0
            failures = "event" if ruled else "excluded"
            truth, true_delta, true_mu = self.truth_columns(row, kind, k)
            # contrast t (m = 0): the stored status, which is the rule's reading in a row that a rule reads
            rate = rate_row(stored, row.cls, kind, failures)
            counted = (stored["status"] == DECIDED).to_numpy() if failures == "excluded" \
                else (stored["status"] != UNTESTABLE).to_numpy()
            t_row = self.ident(row, f"{row.method} contrast t", unit, role=ruled) | rate | truth
            t_row |= contrast_columns(stored, counted, true_delta, true_mu, failures)
            t_row |= {"true_mu": true_mu, "tau2_hat_mean": tau2_mean}
            if row.scale == "L" and k == 0:
                t_row |= l_columns(stored, units, self.K, failures)
            if cell.scenario == "s0":
                t_row |= tail_columns(stored, "p_value", failures)
            if cell.scenario == "run" and k == 0:
                t_row |= _agreement(rate, N.Band(*(N.M2_PREDICTED,) * 5))
            if cell.scenario == "s2b" and row.scale == "O" and (self.calib or {}).get("tau"):
                t_row["tau2_inflation"] = tau2_mean / self.calib["tau"] ** 2
            if cell.scenario == "s1" and row.scale == "O":
                t_row |= self.e6(k)
            out.append(t_row)
            # TREAT (m = 0.1): the application's reading of the same records
            app = application_reading(stored).assign(_treat=_indicator(_num(stored, "p_treat"), ALPHA))
            treat_kind = SIZE if boundary and k == 0 else kind
            rate = rate_row(app, row.cls, treat_kind, "excluded", "_treat")
            treat = self.ident(row, f"{row.method} TREAT", unit) | rate | truth
            if cell.scenario == "s0":
                treat |= tail_columns(app, "p_treat", "excluded")
            if boundary and k == 0:
                se_mean = _mean(_num(app, "se")[(app["status"] == DECIDED).to_numpy()])[0]
                if math.isfinite(true_delta) and math.isfinite(truth["true_delta_se"]) and se_mean > 0:
                    treat["rate_implied_lo"], treat["rate_implied_hi"] = treat_range(
                        true_delta, truth["true_delta_se"], se_mean)
            out.append(treat)
        omnibus = self.get(row, R.OMNIBUS)
        truth = {"true_delta": math.nan, "true_delta_se": math.nan}
        out.append(self.ident(row, f"{row.method} omnibus", R.OMNIBUS) | rate_row(omnibus, row.cls, kind) | truth)
        return out

    def e6(self, k: int) -> dict:
        """D-att of ``cond.diagnostics`` in S1: the E6 curve corr_obs = rho_lambda sqrt(R_a R_b) at the state's
        true scale-L correlation, next to the mean scale-O estimate of the row."""
        calib = self.calib or {}
        mu_l = truth_values(self.truth, "L", "", k)[0]
        r_a, r_b = calib.get("R_a"), calib.get("R_b")
        if r_a is None or r_b is None or not math.isfinite(mu_l):
            return {}
        return {"e6_corr": math.tanh(mu_l) * math.sqrt(r_a * r_b), "R_a": r_a, "R_b": r_b}

    # -- naive tests and comparators ----------------------------------------------------------------------------
    def naive(self, row) -> list[dict]:
        cell, out = self.cell, []
        kind = null_kind(cell, row.scale, row.analysis)
        for k in R.TESTED_STATES.get(cell.scenario, (0,)):
            unit = R.state_unit(k)
            sub = self.get(row, unit)
            rate = rate_row(sub, row.cls, kind)
            new = self.ident(row, row.method, unit) | rate | self.truth_columns(row, kind, k)[0]
            decided = (sub["status"] == DECIDED).to_numpy()
            if row.method == "M0b" and cell.scenario in FORMULA_SCENARIOS:
                new |= formula_columns(sub, rate, self.calib)
            if row.method == "M0" and cell.scenario == "s2":
                names = ("r_pooled_mean", "r_w_mean", "r_d_mean", "r_s_mean")
                new |= {n: _mean(_num(sub, c)[decided])[0] for n, c in zip(names, R.E5A_COLUMNS)}
            out.append(new)
        return out

    def paired(self, row) -> dict:
        """S2: the paired difference of the M0 rejection indicators, state 2 minus state 1, with its
        replicate-clustered interval and three-way label."""
        series = []
        for k in (1, 0):
            sub = self.get(row, R.state_unit(k))
            decided = (sub["status"] == DECIDED).to_numpy()
            values = np.where(decided, _num(sub, "decision"), np.nan)
            series.append(pd.Series(values, index=sub["replicate"].to_numpy()))
        p = summary.paired_difference(series[0], series[1])
        return self.ident(row, PAIRED, "") | {
            "R": int(max(len(series[0]), len(series[1]))), "n": p.n, "n_dropped": p.n_dropped, "rate": p.difference,
            "lo": p.lower, "hi": p.upper, "label_kind": THREE_WAY, "label": p.label}

    def comparator(self, row) -> dict:
        """PB1 (state 1), HKSJ, M3, M1 and memento (state 1 against state 2) and the CWB omnibus."""
        pair = row.method in PAIR_METHODS
        unit = R.PAIR if pair else R.OMNIBUS if row.method == "CWB" else R.state_unit(0)
        kind = null_kind(self.cell, row.scale, row.analysis)
        k = 0 if row.method == "PB1" else None
        sub = self.get(row, unit)
        out = self.ident(row, row.method, unit) | rate_row(sub, row.cls, kind)
        out |= self.truth_columns(row, kind, k, pair)[0]
        return out | (any_df_columns(sub) if row.method == "PB1" else {})      # PB1 has the df floor of M2

    def run_split(self, row) -> dict:
        """The simulated run-split placebo: the rate pooled over the units of every replicate with its
        Korn-Graubard interval (cluster: the replicate), the replicate bootstrap next to it, and the prediction of
        ``cond.size_formula`` as the mean over the tested units."""
        sub = self.by_method.get(row.method)
        sub = pd.DataFrame(columns=self.columns) if sub is None else sub[sub["replicate"] < row.n]
        per = summary.replicate_counts(sub, by=[]).sort_values("replicate")
        x, m = per["x"].to_numpy(), per["m"].to_numpy()
        kg = intervals.korn_graubard(x, m)
        lo, hi = (kg.lower, kg.upper) if kg.has_interval else (math.nan, math.nan)
        data = self.by_method.get(R.DATASET)                    # a replicate without a unit has no unit record
        n_read = max(len(per), 0 if data is None else int((data["replicate"] < row.n).sum()))
        rate = {"R": n_read, "n_decided": kg.clusters, "n_untestable": n_read - kg.clusters,
                "n_failed": int(per["n_failed"].sum()), "n_events": kg.events, "failures": "excluded",
                "n": kg.n_tests, "x": kg.events, "n_tests": kg.n_tests, "clusters": kg.clusters,
                "rate": math.nan if kg.rate is None else kg.rate, "lo": lo, "hi": hi,
                "design_effect": math.nan if kg.design_effect is None else kg.design_effect}
        rate |= {"label_kind": "Bradley", "label": summary.class_wording(summary.bradley_label(lo, hi), row.cls,
                                                                        kg.clusters),
                 "p_calibrated": summary.p_calibrated(kg.n_eff) if kg.n_eff else math.nan}
        if len(per):
            rate["boot_lo"], rate["boot_hi"] = summary.bootstrap_interval(
                np.column_stack([x, m]), summary.ratio_of_sums, self.cell.mcboot("run_split"))
        out = self.ident(row, row.method, "units") | rate | {"true_delta": 0.0, "true_delta_se": 0.0}
        tau_run = (self.calib or {}).get("tau_run")
        decided = (sub["status"] == DECIDED).to_numpy()
        if tau_run is not None and decided.any():
            n0, n1 = _num(sub, "n_run0")[decided], _num(sub, "n_run1")[decided]
            size = {f: N.run_split_size(n0, n1, tau_run ** 2, f=f) for f in (N.F_INDEPENDENT, N.F_FIELLER)}
            out |= _agreement(rate, N.prediction_band(size[N.F_FIELLER], size[N.F_INDEPENDENT], size[N.F_FIELLER]))
        else:
            out["agreement"] = N.NOT_COMPUTED
        return out

    # -- D-var --------------------------------------------------------------------------------------------------
    def dvar_s0(self, row) -> list[dict]:
        """The D-var ratios of an S0 cell on scale O: the mean of each variance estimate over the units, over the
        variance of z over units and replicates minus the cell's realised scale-O tau^2."""
        units = self.get(row, R.UNITS)
        tau = (self.calib or {}).get("tau")
        n, sz, szz = (_num(units, c) for c in ("n_eligible", "sum_z", "sum_z2"))
        out = []
        for name, column in R.DVAR_COLUMNS.items():
            new = self.ident(row, f"{D.DVAR} {name}", R.UNITS) | {"class": "", "R": int(len(units)),
                                                                  "label_kind": "ratio", "label": ""}
            values = np.column_stack([n, sz, szz, _num(units, f"sum_{column}")])
            if tau is not None and np.isfinite(values).all() and len(values):
                stat = pooled_variance_ratio(tau ** 2)
                new |= ratio_row(values, stat, self.cell.mcboot("dvar"))
                total = values.sum(axis=0)
                new["mean_variance"] = total[3] / total[0] if total[0] else math.nan
                new["mc_variance"] = new["mean_variance"] / new["ratio"] if new["ratio"] else math.nan
            out.append(new)
        return out

    def common(self) -> dict:
        """The columns of the cell: those of its calibration values that its table prints, and the unit redraws of
        its replicates."""
        printed = COLUMNS[D.TABLES[self.cell.scenario]]
        out = {k: v for k, v in (self.calib or {}).items() if k in CALIBRATION and k in printed}
        data = self.by_method.get(R.DATASET)
        if data is not None:
            for c in ("redraws", "absent"):
                v = _num(data, c)
                if np.isfinite(v).any():
                    out[c] = int(np.nansum(v))
        return out


def _cell_level(cell, records: pd.DataFrame, calib: dict | None, truth) -> list[dict]:
    s = _Cell(cell, records, calib, truth)
    out: list[dict] = []
    dvar: list[dict] = []
    for row in cell.rows:
        if row.method.startswith("M2-"):
            out += s.m2(row)
            if cell.scenario == "s0" and row.scale == "O":
                dvar = s.dvar_s0(row)
        elif row.method in ("M0", "M0b"):
            out += s.naive(row)
            if row.method == "M0" and cell.scenario == "s2":
                out.append(s.paired(row))
        elif row.method == D.RUN_SPLIT:
            out.append(s.run_split(row))
        else:
            out.append(s.comparator(row))
    out += dvar
    shared = s.common()
    return [row | {k: v for k, v in shared.items() if k not in row} for row in out]


def _dvar(cell, records: pd.DataFrame, calib: dict | None, truth) -> list[dict]:
    """``sim_cond_varcal``: per scale and variance estimate, the ratio of its mean to the Monte Carlo variance of
    z over the replicates in which the block is eligible on the scale."""
    s = _Cell(cell, records, calib, truth)
    out = []
    for row in cell.rows:
        sub = s.get(row, R.BLOCK)
        decided = (sub["status"] == DECIDED).to_numpy()
        z = _num(sub, "estimate")[decided]
        for name, column in R.DVAR_COLUMNS.items():
            v = _num(sub, column)[decided]
            new = s.ident(row, name, R.BLOCK) | {"R": int(len(sub)), "n_decided": int(decided.sum()),
                                                 "n_untestable": int(len(sub) - decided.sum())}
            new |= ratio_row(np.column_stack([v, z]), variance_ratio, cell.mcboot())
            if len(z) >= 2:
                new |= {"mean_variance": float(np.mean(v)), "mc_variance": float(np.var(z, ddof=1))}
            out.append(new)
    shared = s.common()
    return [row | {k: v for k, v in shared.items() if k not in row} for row in out]


# scenario token -> function (cell, records, calibration values, truth) -> rows; other modules add theirs
SUMMARIES: dict[str, Callable] = {s: _cell_level for s in SCENARIOS if s != "dvar"}
SUMMARIES["dvar"] = _dvar


def summarise(cell, records: pd.DataFrame, calibration: dict | None = None, truth=None) -> list[dict]:
    """The summary rows of one design cell from its replicate records (``Store.read()``).

    ``calibration``: the plain values of the cell that the tables print and use (keys among :data:`CALIBRATION`:
    ``tau``, ``tau_b`` and ``tau_run`` are the realised scale-O values that ``cond.size_formula`` and the S0 D-var
    ratios take).  ``truth``: the true state means and contrasts per scale (:func:`truth_values`).  Without them
    the rows hold the counts, rates and labels, and a true delta of 0 where the null is exact.
    """
    fn = SUMMARIES.get(cell.scenario)
    if fn is None:
        raise ValueError(f"no summary for the scenario {cell.scenario!r} in this module")
    return fn(cell, records, calibration, truth)


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------


def frame(name: str, rows: list[dict]) -> pd.DataFrame:
    """The table ``name`` of ``rows`` with its columns in their fixed order; counts are integers."""
    columns = COLUMNS[name]
    unknown = sorted({k for row in rows for k in row} - set(columns))
    if unknown:
        raise ValueError(f"{name} has no columns {unknown}")
    out = pd.DataFrame(rows, columns=columns)
    for c in INTEGERS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").round().astype("Int64")
    return out


def table(name: str, cells, root, calibration=None, truths=None) -> pd.DataFrame:
    """One summary table of ``sim.cond_metrics``: the rows of the cells of ``cells`` that belong to it, in their
    order, from their records under ``root`` (``Store``).  ``calibration`` and ``truths``: :func:`cell_inputs`."""
    rows: list[dict] = []
    for cell in cells:
        if D.TABLES.get(cell.scenario) == name and cell.scenario in SUMMARIES:
            calib, truth = cell_inputs(cell, calibration, truths)
            rows += summarise(cell, Store(root, cell.stem).read(), calib, truth)
    return frame(name, rows)


def switch_rows(cell, records: pd.DataFrame) -> list[dict]:
    """The count rows of ``sim.switch_register`` entries 1 and 2 that a cell gives: one per rule entry and role
    of its rows, with the integer counts of the decision that the rule reads (the contrast t of state 1) over the
    replicate range of the row.  ``decisions switches`` computes x = n_events + n_failed and the limits."""
    s = _Cell(cell, records, None, None)
    out = []
    for row in cell.rows:
        for role in row.roles:
            if role.rule not in ENTRY:
                continue
            c = summary.counts(s.get(row, R.state_unit(0)), by=[], decisions={"rejection": "decision"}).iloc[0]
            candidate = ""
            if role.rule == D.J_MIN:
                J = cell.value("J")
                candidate = D.J_MIN_RUNGS[J] if role.role == "rung" else J
            out.append({"entry": ENTRY[role.rule], "rule": role.rule, "cell_id": cell.cell_id, "role": role.role,
                        "method": f"{row.method} contrast t", "candidate": candidate, "decision": "rejection"}
                       | {k: int(c[k]) for k in ("R", "n_decided", "n_untestable", "n_failed", "n_events")}
                       | {"replicates": f"0-{row.n - 1}"})
    return out


def switch_inputs(cells, root) -> pd.DataFrame:
    """The rows of ``sim_cond_switch_inputs`` for entries 1 and 2, in the order of the entries and of the cells."""
    rows = [x for cell in cells if cell.scenario in SUMMARIES and any(r.roles for r in cell.rows)
            for x in switch_rows(cell, Store(root, cell.stem).read())]
    return frame(SWITCH, sorted(rows, key=lambda x: x["entry"]))


class Written(NamedTuple):
    """What :func:`write_tables` did: ``tables`` (name -> path of the CSV file) and ``skipped``, one
    ``(cell label, replicates stored, R)`` per cell whose replicates are not complete."""
    tables: dict
    skipped: list


def stored(cell, root) -> int:
    """The number of replicates r < R of a cell that its store holds."""
    done = Store(root, cell.stem).done()
    return sum(1 for r in range(cell.R) if r in done)


def write_tables(cells, root, out_dir, calibration=None, truths=None, extra: dict | None = None) -> Written:
    """Write every table of the cell-level cells of ``cells`` as plain CSV under ``out_dir``.

    A cell whose replicates are not all stored is skipped and named in ``skipped``; cells of scenarios without a
    summary in :data:`SUMMARIES` are passed over.  ``extra`` maps a table name to rows (a DataFrame) of other
    modules, appended after the rows of this one (S4a in ``sim_cond_power``, entry 3 in the switch inputs).
    Rows are in the order of ``cells``; a table without a row is not written.
    """
    cells = [c for c in cells if c.scenario in SUMMARIES]
    counts = [(c, stored(c, root)) for c in cells]
    complete = [c for c, n in counts if n == c.R]
    skipped = [(c.stem, n, c.R) for c, n in counts if n != c.R]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {}
    names = list(dict.fromkeys([D.TABLES[c.scenario] for c in complete] + [SWITCH] + list(extra or {})))
    for name in names:
        parts = []
        if name == SWITCH:
            parts.append(switch_inputs(complete, root))
        elif name in COLUMNS:
            parts.append(table(name, complete, root, calibration, truths))
        if extra and name in extra:
            parts.append(extra[name])
        parts = [x for x in parts if len(x)]
        if parts:
            tables[name] = out_dir / f"{name}.csv"
            made = parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
            made.to_csv(tables[name], index=False, lineterminator="\n")
    return Written(tables, skipped)
