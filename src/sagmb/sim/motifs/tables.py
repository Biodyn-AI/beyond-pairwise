"""Summary tables of the C3 simulation study, from the stored replicate records and the assembled truths.

:func:`build` reads the record store of every design cell whose replicates are complete and the truths of
``sagmb.sim.motifs.truth`` and returns the tables as frames; :func:`write_tables` writes them as plain CSV files.

What is left out, and where it is listed:

* A cell with fewer than R stored replicates is left out of every table and named in the frame ``incomplete``
  (also :func:`incomplete`).  A pooled row (an arm-level closure rate, the coverage over the four arm-A cells) is
  written only when every cell that it pools has its R replicates.
* Only a complete truth is read (the column ``complete`` of ``truth.assemble``: every unit that the design gives
  the truth is there).  A dataset whose truth is not complete, or has no row, has no truth: it is counted in
  ``n_no_truth`` and left out of bias and RMSE, its true label reads 'no truth', and its truth columns in the A4
  companion table are empty, so that the veto of rule 7 reads no partial limit.  A coverage row, of a cell or
  pooled over the arm-A cells, whose datasets include one with a finite interval and no complete truth has its
  counts and no rate, no limits and no label; the count rows of the coverage flag are then not written.  The
  truths that the records read and that are not complete are listed in the frame ``incomplete_truths`` (also
  :func:`incomplete_truths`), which is not written as a table.

Tables (``motifs.outputs``; long form, one row per cell and quantity, the column ``quantity`` names the kind of
row; integer counts stand next to every rate):

* ``sim_motifs_size_power``: per cell, test and side (two-sided, upper one-sided) the rejection rate at alpha =
  0.05 with its Clopper-Pearson limits: a size against H0_prog (regulation none) or H0_FFL (phi = 0), a power at
  phi > 0, and in arm PSI a 'rejection rate' (the null status of the paired cell is not a null for reciprocity).
  Tests: every stored unit of the graph nulls (B = 199 and the first 39), of the data-level nulls at each role of
  k (Tri, the calibrated ratio and M), of N4+R, N4+R_noTT and of N5 as a test.  A size carries its Bradley label
  in the wording of class X, the probability that a method of true size 0.05 is 'calibrated' at its n, and the
  one-sided statement of ``sim.motifs_metrics``.  Next to each rate: the mean observed statistic, the mean null
  expectation and the mean ratio; in the null cells, on the N3 and N3b triangle rows, the analytic expectation
  of ``motifs.size_formula`` and, on the N3b rows, its predicted size, Poisson form and agreement label; rows
  ``p_quantile`` hold the QQ data of the two-sided p-values in the null cells.
* ``sim_motifs_bias``: arm M (reps with per-rep truths): bias and RMSE of theta_hat and theta^cal_hat at k* with
  t intervals over the reps, the estimand gap theta_true,r(k*) - theta^oracle_r, and the cell-level oracle; arm
  A: bias and RMSE of every member, score and budget against the truth at the dataset's own k, over all datasets
  and per realised k, with the truth, its Monte Carlo error and the two other forms of the truth.
* ``sim_motifs_provenance``: the share of the triangles of the kappa = 10 network per provenance class and
  program sharing (mean over datasets, t interval over datasets) with the two flags.
* ``sim_motifs_closure``: per cell the rates of the closure test pooled over the tests or triangles of each
  dataset, with the Korn-Graubard interval (the dataset is the replicate), the design effect, the replicate
  bootstrap and the Fisher-z reference; the bias of the FFL-compatible share; and the four arm-level rows of
  ``sim.motifs_metrics`` with their cells per Bradley label.
* ``sim_motifs_labels`` (arm A): label counts and rates, true labels, the cross-table, coverage at both df
  with the label of ``shared.coverage_rule`` in two readings (over the finite intervals, and as the coverage
  flag counts), v_s, the flag shares and the distributions of k_hat and k*.
* ``sim_motifs_paired``: contrasts between procedures on the same datasets (exact McNemar test and Newcombe
  paired interval for rates, paired t interval for errors and estimates).
* ``sim_motifs_psi``: arm PSI against its paired arm-M cell, by replicate.
* ``sim_motifs_diagnostics`` (an addition under the registered name pattern): design and fit facts per cell.
* ``sim_motifs_switch_inputs``, ``sim_motifs_switch_a4_labels``, ``sim_motifs_switch_vs``: the count rows and
  the two companion tables that ``sagmb.sim.motifs.rules`` reads, in its layouts.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``): ``sim.motifs_metrics`` and ``motifs.outputs`` (the tables,
their rows and the columns that the macros read); ``shared.mc_interval`` (Clopper-Pearson limits; a method
failure is left out of n and counted; pooled rates with the Korn-Graubard interval, the design effect and the
replicate bootstrap; bias with mean +- 1.96 SD / sqrt(n) and RMSE from the interval of the squared errors);
``shared.bradley_rule``, ``shared.coverage_rule`` and ``sim.replicate_policy`` (labels and the wording of the row
classes: every row is class X except the arm-A rows that a rule reads); ``sim.motifs_truth`` (truths, oracles);
``sim.motifs_tier1``; ``motifs.size_formula``; ``motifs.label_oc_rule``, ``motifs.primary_statistic_rule``,
``motifs.s2_core_rule`` and ``motifs.b_fold_rule`` with ``sim.switch_register`` entries 7 to 9 (the count rows).

Readings, where the texts are silent:

* A rate outside a switching rule leaves failures out of n and reports them (``n_failed``).  Where a macro or a
  rule counts failures in another way the columns ``x_rule``, ``n_rule``, ``rate_rule``, ``lo_rule`` and
  ``hi_rule`` hold that count next to the first: a failure is an 'excess' and a decisive label, and a non-finite
  interval does not cover.
* The N4 rows are tests of Tri (unit ``theta``), of Tri / E_N3b[Tri | G] (``theta_cal``) and of M (``theta_m``).
* The predicted size of ``motifs.size_formula`` is written for the N3b triangle test, for which the key defines
  it: mu_w and sigma_w from the observed Tri of the cell's datasets, mu_0 as the mean analytic expectation and
  sigma_0 as the mean SD of Tri over the N3b graphs of the row; ``predicted_size_mc`` takes the mean Monte Carlo
  null mean as mu_0.  An N3 row has the analytic expectation next to the Monte Carlo mean and no prediction.
  The clique limit is evaluated in the arm-M null cells with programs at k = k0 programs and m = 0.3 p / k0, the
  expected number of genes that load on one program.
* The cell-level oracle takes the replicates that have N5 replicates, for both of its terms.
* The estimand gap is defined for theta only (the oracle is a triangle count ratio).
* The expected number of cells with the pooled label takes, per cell, the exact binomial probability of that
  label at size 0.05 and n = the cell's Korn-Graubard effective size rounded half up to an integer of at least 1.
* The wording 'at R = <R>' of a pooled rate prints the datasets with at least one decided test or triangle.
* A truth without a Monte Carlo error is left out of the coverage that excludes errors above delta / 10.
* Coverage as the flag counts it (``n_rule``): every dataset, a non-finite interval not covering whether or not
  it has a truth; ``coverage_label`` reads the limits over the finite intervals, ``coverage_label_rule`` those of
  the flag's count, each in the class wording at its own n.
* A complete truth whose value is not finite (a term without a value) is no truth for a dataset and is listed
  in ``incomplete_truths`` with that text.
* QQ data: for each level of :data:`QQ_LEVELS` the empirical quantile of the two-sided p-values (the smallest
  p-value whose empirical distribution function reaches the level) and the share of p-values at or below it.

Not in this module: content hashes, decision rows, the rule outcomes (``rules.write``), ``sim_motifs_inputs``.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import stats

from sagmb import common
from sagmb.motifs import labels as L
from sagmb.motifs import n4r
from sagmb.motifs import size_formula as SF
from sagmb.sim import intervals, labels, summary
from sagmb.sim.motifs import design, dsep, generator, replicate, rules, truth
from sagmb.sim.store import DECIDED, UNTESTABLE, Store

ALPHA = float(common.PRESPECIFIED["shared"]["alpha"])
SIZE_POWER, BIAS, PROVENANCE, CLOSURE, LABELS, PAIRED, PSI, DIAGNOSTICS = (
    f"sim_motifs_{name}" for name in ("size_power", "bias", "provenance", "closure", "labels", "paired", "psi",
                                      "diagnostics"))
SWITCH_INPUTS, A4_LABELS, VS = rules.SWITCH_INPUTS, rules.A4_LABELS, rules.VS
INCOMPLETE, INCOMPLETE_TRUTHS = "incomplete", "incomplete_truths"
TRUTH_COLUMNS = ["cell", "rep", "score", "k", "statistic", "datasets", "missing"]      # of incomplete_truths
NO_TRUTH_ROW = "no truth row: no N4 unit of this k and score has run"
NOT_COMPLETE = "not complete"
NOT_FINITE_TRUTH = "complete, without a finite value"
TABLES = (SIZE_POWER, BIAS, PROVENANCE, CLOSURE, LABELS, PAIRED, PSI, DIAGNOSTICS, SWITCH_INPUTS, A4_LABELS, VS)

SCORES = ("s1", "s2", "fadj", "lw")                     # score tokens of the units
NULLS = ("n1", "n1b", "n3", "n3b")
PROV_CLASSES = dsep.CLASSES                             # provenance classes of a triangle
C_MIN, C_MAX = n4r.C_MIN, n4r.C_MAX                     # motifs.n4_plus_r: the interval of the calibrated factor c
NULL_NAMES = {"n1": "N1", "n1b": "N1b", "n3": "N3", "n3b": "N3b", "n4": "N4", "n4w": "N4^W", "n4r": "N4+R",
              "n4r_nott": "N4+R_noTT", "n5": "N5"}
STATISTIC_NAMES = {"tri": "Tri", "m": "M", "ratio": "ratio"}
N4_TESTED = {"theta": "tri", "theta_cal": "ratio", "theta_m": "m"}     # the statistic that an N4 row tests
THETAS = ("theta", "theta_cal")
KAPPA = float(design.KAPPA_PRIMARY)
KAP = "kap100"                                          # the token of the primary budget
TWO_SIDED, UPPER = "two-sided", "upper"
SIDES = ((TWO_SIDED, "decision"), (UPPER, "decision_up"))
ANTI_BOUND, NOT_ANTI_BOUND = 0.075, 0.10                # the one-sided statements of sim.motifs_metrics
ANTI, NOT_ANTI = "anti-conservative", "not shown anti-conservative"
QQ_LEVELS = (0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99)
SIZE, POWER, RATE = "size", "power", "rejection rate"
DECISIVE = "decisive"                                   # 'excess' or 'deficit (null misfit)'
NO_TRUTH = "no truth"
TRUE_LABELS = L.LABELS + (NO_TRUTH,)
DATASET_LABELS = L.LABELS + (L.NOT_FINITE,)
SMALL_MC = "mc_error_le_delta_10"                       # datasets whose truth Monte Carlo error is <= delta / 10
ARM_SIZE, ARM_POWER = "arm_size", "arm_power"
POOLS = (("CLO", ARM_SIZE), ("M", ARM_SIZE), ("A", ARM_SIZE), ("power", ARM_POWER))
BRADLEY = ("anti-conservative", "conservative", "calibrated", "unclear")
T_INTERVAL, NORMAL_INTERVAL, PAIRED_T, KG = "t", "mean +- 1.96 SD / sqrt(n)", "paired t", "Korn-Graubard"
K0_PAIRS = ((0, 3), (0, 8), (3, 8))

_ID = ["arm", "cell", "class", "hypothesis", "k0", "phi"]
_COUNTS = ["R", "n_decided", "n_untestable", "n_failed", "n_events"]
_RATE = ["n", "x", "rate", "lo", "hi"]
_PAIR = ["arm", "cell", "cell_second", "contrast", "quantity", "first", "second", "side", "R", "n", "n_dropped",
         "both", "first_only", "second_only", "neither", "rate_first", "rate_second", "mean_first", "mean_second",
         "difference", "se", "lo", "hi", "interval", "mcnemar_p"]
COLUMNS = {
    SIZE_POWER: _ID + ["quantity", "method", "unit", "design_row", "test", "score", "kappa", "null", "statistic",
                       "role", "B", "side", "kind"] + _COUNTS + _RATE
    + ["label", "p_calibrated", "one_sided", "obs_mean", "null_mean", "ratio_mean", "formula_mean", "ratio_formula",
       "mu_w", "sigma_w", "sigma_0", "predicted_size", "poisson_size", "predicted_size_mc", "agreement", "clique_k",
       "clique_m", "clique_limit", "level", "p_quantile", "p_ecdf"],
    BIAS: _ID + ["quantity", "member", "score", "kappa", "statistic", "k", "R", "n", "n_failed", "n_no_truth",
                 "interval", "estimate_mean", "truth", "truth_se", "truth_mc_error", "truth_lower", "truth_log_mean",
                 "truth_mean_log", "truth_flagged", "bias", "bias_se", "bias_lo", "bias_hi", "rmse", "rmse_lo",
                 "rmse_hi", "bias_log_mean", "bias_mean_log", "oracle", "value", "se", "lo", "hi", "n_n5"],
    PROVENANCE: _ID + ["prov_class", "shares_program", "R", "n", "n_no_triangle", "n_tri", "mean_tri", "share",
                       "share_se", "share_lo", "share_hi", "pooled_share", "n_common_parent", "common_parent_share",
                       "n_outside_path", "outside_path_share"],
    CLOSURE: _ID + ["quantity", "pool", "given", "prov_class", "group", "kind", "datasets", "n_failed_datasets",
                    "n_untestable", "clusters", "n_tests", "n_failed", "x", "rate", "lo", "hi", "interval", "n_eff",
                    "design_effect", "boot_lo", "boot_hi", "label", "p_calibrated", "one_sided", "fisher_n",
                    "fisher_x", "fisher_rate", "fisher_lo", "fisher_hi", "share_mean", "true_share_mean",
                    "n_true_ffl", "bias", "bias_se", "bias_lo", "bias_hi", "fisher_bias", "n_cells",
                    "cells_same_label", "cells_expected", "cells_anti_conservative", "cells_conservative",
                    "cells_within_band", "cells_not_resolved", "cells_none", "cell_labels", "df"],
    LABELS: _ID + ["quantity", "member", "score", "kappa", "statistic", "unit", "label", "true_label", "error_kind",
                   "df_form", "subset", "value", "R", "n_decided", "n_failed", "n_no_truth"] + _RATE
    + ["x_rule", "n_rule", "rate_rule", "lo_rule", "hi_rule", "coverage_label", "coverage_label_rule", "n_k_equal",
       "mean", "min", "q25", "median", "q75", "q90", "max"],
    PAIRED: _PAIR,
    PSI: _PAIR + ["mean", "min", "max", "x"],
    DIAGNOSTICS: ["arm", "cell", "quantity", "item", "text", "R", "replicates", "n", "x", "rate", "lo", "hi", "mean",
                  "min", "max", "total", "hours"],
    SWITCH_INPUTS: list(rules.COUNT_COLUMNS),
    A4_LABELS: list(rules.A4_COLUMNS),
    VS: list(rules.VS_COLUMNS),
}
INTEGERS = ("R", "n_decided", "n_untestable", "n_failed", "n_events", "n", "x", "B", "k0", "k", "n_no_truth", "n_n5",
            "truth_flagged", "n_tri", "n_no_triangle", "n_common_parent", "n_outside_path", "datasets",
            "n_failed_datasets", "clusters", "n_tests", "fisher_n", "fisher_x", "n_true_ffl", "n_cells",
            "cells_same_label", "cells_anti_conservative", "cells_conservative", "cells_within_band",
            "cells_not_resolved", "cells_none", "x_rule", "n_rule", "n_k_equal", "n_dropped", "both", "first_only",
            "second_only", "neither", "replicates", "entry", "replicate", "failed", "k_star")
TEXT = ("arm", "cell", "class", "hypothesis", "quantity", "method", "unit", "design_row", "test", "score", "null",
        "statistic", "role", "side", "kind", "label", "one_sided", "agreement", "member", "interval", "prov_class",
        "shares_program", "pool", "given", "group", "cell_labels", "true_label", "error_kind", "df_form", "subset",
        "coverage_label", "coverage_label_rule", "cell_second", "contrast", "first", "second", "item", "text",
        "cell_id", "candidate", "missing")


# ----------------------------------------------------------------------------
# Units of the records
# ----------------------------------------------------------------------------

_KAP = re.compile(r"kap([0-9]{3})")
_B = re.compile(r"b([0-9]{3})")
_BLOCK = re.compile(r"[a-z0-9_]+")
_N4_BLOCK = re.compile(r"n4\.k([0-9]{2})")


def parse_unit(method: str, unit: str) -> dict:
    """The fields of the unit of a record row, by its method (the layout of ``sagmb.sim.motifs.replicate``).

    ``dataset`` (unit ''): no field.  ``observed`` ``<score>.kap<kkk>``: ``score``, ``kappa``.  ``graph_null``
    ``<score>.kap<kkk>.<null>.<tri|m>.b<BBB>``: ``score``, ``kappa``, ``null``, ``statistic``, ``B``.  ``n4``
    ``<score>.<role>.kap<kkk>.<theta|theta_cal|theta_m>``: ``score``, ``role``, ``kappa``, ``statistic``.  ``n4r``
    ('n4r', 'n4r_nott'): ``variant``.  ``n5`` ('test', 'oracle'): ``kind``.  ``label``
    ``<member>.<score>.kap<kkk>.<theta|theta_cal>``: ``member``, ``score``, ``kappa``, ``statistic``.
    ``closure_test`` ``<F|Fw>.<dsep|dcon>.<ffl|other>``: ``given``, ``dsep``, ``true_ffl``.  ``closure_triangle``
    ``<null|alt>.<class>.<prog|noprog>``: ``iu_null``, ``prov_class``, ``shares_program``.  ``closure_share``
    ('all', 'two_tf', 'three_tf'): ``group``.  ``provenance`` ``<class>.<prog|noprog>``: ``prov_class``,
    ``shares_program``.  ``timing``: ``block`` (the runs ``n4.k<kk>`` give the block 'n4' and ``k``).
    kappa is a float (``kap025`` is 2.5), flags are 0 or 1.  A unit outside these formats is refused.
    """
    bits = unit.split(".") if unit else []

    def refuse():
        raise ValueError(f"not a unit of the method {method!r}: {unit!r}")

    def pick(token: str, allowed) -> str:
        if token not in allowed:
            refuse()
        return token

    def number(pattern, token: str, scale: float = 1.0):
        m = pattern.fullmatch(token)
        if m is None:
            refuse()
        return int(m.group(1)) / scale if scale != 1.0 else int(m.group(1))

    def flag(token: str, yes: str, no: str) -> int:
        return int(pick(token, (yes, no)) == yes)

    n = len(bits)
    if method == "dataset" and n == 0:
        return {}
    if method == "observed" and n == 2:
        return {"score": pick(bits[0], SCORES), "kappa": number(_KAP, bits[1], 10.0)}
    if method == "graph_null" and n == 5:
        return {"score": pick(bits[0], SCORES), "kappa": number(_KAP, bits[1], 10.0), "null": pick(bits[2], NULLS),
                "statistic": pick(bits[3], ("tri", "m")), "B": number(_B, bits[4])}
    if method == "n4" and n == 4:
        return {"score": pick(bits[0], SCORES), "role": pick(bits[1], replicate.ROLES),
                "kappa": number(_KAP, bits[2], 10.0), "statistic": pick(bits[3], replicate.N4_STATISTICS)}
    if method == "n4r" and n == 1:
        return {"variant": pick(unit, ("n4r", "n4r_nott"))}
    if method == "n5" and n == 1:
        return {"kind": pick(unit, ("test", "oracle"))}
    if method == "label" and n == 4:
        return {"member": pick(bits[0], replicate.MEMBERS), "score": pick(bits[1], SCORES),
                "kappa": number(_KAP, bits[2], 10.0), "statistic": pick(bits[3], THETAS)}
    if method == "closure_test" and n == 3:
        return {"given": pick(bits[0], replicate.GIVEN), "dsep": flag(bits[1], "dsep", "dcon"),
                "true_ffl": flag(bits[2], "ffl", "other")}
    if method == "closure_triangle" and n == 3:
        return {"iu_null": flag(bits[0], "null", "alt"), "prov_class": pick(bits[1], PROV_CLASSES),
                "shares_program": flag(bits[2], "prog", "noprog")}
    if method == "closure_share" and n == 1:
        return {"group": pick(unit, replicate.CLOSURE_SHARES)}
    if method == "provenance" and n == 2:
        return {"prov_class": pick(bits[0], PROV_CLASSES), "shares_program": flag(bits[1], "prog", "noprog")}
    if method == "timing" and unit:
        m = _N4_BLOCK.fullmatch(unit)
        if m is not None:
            return {"block": "n4", "k": int(m.group(1))}
        if _BLOCK.fullmatch(unit):
            return {"block": unit}
    refuse()


# ----------------------------------------------------------------------------
# Small helpers: columns, means, intervals, labels
# ----------------------------------------------------------------------------


def _num(frame: pd.DataFrame, column: str) -> np.ndarray:
    """A column as floats, NaN where missing or where the records have no such column."""
    if column not in frame.columns:
        return np.full(len(frame), np.nan)
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _text(frame: pd.DataFrame, column: str) -> np.ndarray:
    """A column as strings, '' where missing or where the records have no such column."""
    if column not in frame.columns:
        return np.full(len(frame), "", dtype=object)
    col = frame[column].astype(object)
    return col.where(col.notna(), "").to_numpy()


def _decided(frame: pd.DataFrame) -> np.ndarray:
    return _text(frame, "status") == DECIDED


def _finite(values) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    return v[np.isfinite(v)]


def _fmean(values) -> float:
    v = _finite(values)
    return float(v.mean()) if v.size else math.nan


def _extremes(values) -> dict:
    """``n``, ``mean``, ``min`` and ``max`` of the finite values."""
    v = _finite(values)
    if not v.size:
        return {"n": 0, "mean": math.nan, "min": math.nan, "max": math.nan}
    return {"n": int(v.size), "mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


def t_interval(values, level: float = 0.95) -> tuple[float, float, float, float, int]:
    """``(mean, se, lower, upper, n)`` of the finite values: mean +- t_(n - 1) SD / sqrt(n), SD with n - 1; the SE
    and the limits are NaN with fewer than two values."""
    v = _finite(values)
    n = int(v.size)
    if n < 2:
        return (float(v[0]) if n else math.nan), math.nan, math.nan, math.nan, n
    mean, se = float(v.mean()), float(v.std(ddof=1)) / math.sqrt(n)
    half = float(stats.t.ppf(0.5 + level / 2.0, n - 1)) * se
    return mean, se, mean - half, mean + half, n


def one_sided(lower: float, upper: float) -> str:
    """The one-sided statement of ``sim.motifs_metrics`` on the Clopper-Pearson limits of a size:
    'anti-conservative' if the lower limit > 0.075, 'not shown anti-conservative' if the upper limit <= 0.10, ''
    otherwise."""
    if not (math.isfinite(lower) and math.isfinite(upper)):
        return ""
    return ANTI if lower > ANTI_BOUND else NOT_ANTI if upper <= NOT_ANTI_BOUND else ""


def bradley_columns(lower: float, upper: float, row_class: str, n: int, n_probability=None) -> dict:
    """The Bradley label of a size in the wording of its row class at ``n`` decided replicates, the probability
    that a method of true size 0.05 is 'calibrated' at ``n_probability`` (default ``n``) and the one-sided
    statement."""
    n_probability = n if n_probability is None else n_probability
    known = n_probability is not None and math.isfinite(n_probability)
    return {"label": summary.class_wording(summary.bradley_label(lower, upper), row_class, int(n)),
            "p_calibrated": _p_calibrated(float(n_probability)) if known else math.nan,
            "one_sided": one_sided(lower, upper)}


@lru_cache(maxsize=None)
def _p_calibrated(n: float) -> float:
    return summary.p_calibrated(n)


def count_columns(sub: pd.DataFrame, event) -> dict:
    """The integer counts of ``summary.counts`` for one test or label of a cell: ``sub`` holds one row per
    replicate and ``event`` its 0/1 indicator (read in the decided rows only)."""
    if not len(sub):
        return dict.fromkeys(_COUNTS, 0)
    frame = pd.DataFrame({"replicate": sub["replicate"].to_numpy(), "status": _text(sub, "status"),
                          "_event": np.asarray(event, dtype=float)})
    c = summary.counts(frame, by=[], decisions={"event": "_event"}).iloc[0]
    return {k: int(c[k]) for k in _COUNTS}


def rate_columns(counts: Mapping, failures: str = "excluded", suffix: str = "") -> dict:
    """``n``, ``x``, the rate and its Clopper-Pearson limits from integer counts (``summary.rate_interval``)."""
    r = summary.rate_interval(counts["n_events"], counts["n_decided"], counts["n_failed"], failures)
    return {f"n{suffix}": r.n, f"x{suffix}": r.x, f"rate{suffix}": r.rate, f"lo{suffix}": r.lower,
            f"hi{suffix}": r.upper}


def binomial_columns(x: int, n: int, suffix: str = "") -> dict:
    """x events among n with the Clopper-Pearson limits; NaN at n = 0."""
    lo, hi = intervals.clopper_pearson(x, n) if n else (math.nan, math.nan)
    return {f"n{suffix}": int(n), f"x{suffix}": int(x), f"rate{suffix}": x / n if n else math.nan,
            f"lo{suffix}": float(lo), f"hi{suffix}": float(hi)}


def mcnemar_exact(first_only: int, second_only: int) -> float:
    """The exact two-sided McNemar p-value of a paired table from its discordant counts: the binomial test of
    ``first_only`` among the discordant pairs at 1/2; 1 without a discordant pair."""
    n = int(first_only) + int(second_only)
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * stats.binom.cdf(min(int(first_only), int(second_only)), n, 0.5)))


def expected_cells(n_eff: Iterable[float], label: str) -> float:
    """The number of cells expected to carry the Bradley label ``label`` ('calibrated', 'anti-conservative',
    'conservative' or 'unclear') if every cell had size 0.05: the sum over the cells of the exact binomial
    probability of the label at n = the cell's Korn-Graubard effective size rounded half up to an integer of at
    least 1.  NaN for another label or when a cell has no effective size."""
    sizes = list(n_eff)
    if label not in BRADLEY or any(n is None or not math.isfinite(n) for n in sizes):
        return math.nan
    total = 0.0
    for n in sizes:
        k = max(1, int(intervals.round_half_up(n, 1)))
        total += intervals.bradley_probabilities(k, ALPHA, summary.BRADLEY_BAND)[label]
    return total


# ----------------------------------------------------------------------------
# The records and truths of one cell
# ----------------------------------------------------------------------------

_TRUTH_FIELDS = {"truth": "truth", "mc_error": "mc_error", "lower": "lower", "log_mean": "truth_log_mean",
                 "mean_log": "truth_mean_log", "gen_term": "gen_term", "gen_se": "gen_se", "n4_se": "n4_se"}


def _truth_index(table) -> tuple[dict, dict]:
    """The rows of ``truth.assemble`` by (rep or -1, score, kappa, k, statistic): ``(complete, known)``, the
    complete rows (column ``complete``; a table without that column has none) and, for every row, whether it is
    complete.  Only a complete row is read as a truth."""
    complete: dict = {}
    known: dict = {}
    if table is None or not len(table):
        return complete, known
    for row in pd.DataFrame(table).to_dict("records"):
        rep = row.get("rep")
        rep = -1 if rep is None or pd.isna(rep) else int(rep)
        key = (rep, str(row["score"]), float(row["kappa"]), int(row["k"]), str(row["statistic"]))
        done = row.get("complete", False)
        known[key] = bool(done) and not pd.isna(done)
        if known[key]:
            complete[key] = row
    return complete, known


class _Cell:
    """The records of one complete cell on its replicates r < R, split by method and unit, with its truths."""

    def __init__(self, cell, records: pd.DataFrame, truths=None) -> None:
        rec = records[records["replicate"] < cell.R] if len(records) else records
        self.cell = cell
        self.columns = list(rec.columns)
        self.groups = {}
        if len(rec):
            for key, g in rec.groupby(["method", "unit"], sort=True):
                self.groups[key] = g.sort_values("replicate", kind="stable").reset_index(drop=True)
        self.parsed = {key: parse_unit(*key) for key in self.groups}
        self.truths, self.truth_rows = _truth_index(truths)

    def has(self, method: str, unit: str) -> bool:
        return (method, unit) in self.groups

    def get(self, method: str, unit: str) -> pd.DataFrame:
        """The rows of a method and unit by replicate (an empty frame where the cell has none)."""
        g = self.groups.get((method, unit))
        return pd.DataFrame(columns=self.columns) if g is None else g

    def units(self, method: str) -> list[str]:
        return [u for m, u in self.groups if m == method]

    def ident(self, row_class: str = "X") -> dict:
        c = self.cell
        return {"arm": c.arm, "cell": c.name, "class": row_class, "hypothesis": c.null or "", "k0": c.k0,
                "phi": math.nan if c.phi is None else float(c.phi)}

    # -- series by replicate ------------------------------------------------------------------------------------
    def values(self, method: str, unit: str, column: str) -> pd.Series:
        """A numeric column of a unit by replicate (non-finite values as NaN)."""
        sub = self.get(method, unit)
        v = _num(sub, column)
        return pd.Series(np.where(np.isfinite(v), v, np.nan), index=sub["replicate"].to_numpy(dtype=np.int64))

    def decision(self, method: str, unit: str, column: str = "decision") -> pd.Series:
        """The 0/1 decision of a test by replicate, NaN where the row is not decided."""
        sub = self.get(method, unit)
        return pd.Series(np.where(_decided(sub), _num(sub, column), np.nan),
                         index=sub["replicate"].to_numpy(dtype=np.int64))

    def label_event(self, unit: str, name: str) -> pd.Series:
        """1 where the label of a ``label`` row is ``name`` ('decisive': 'excess' or 'deficit'), 0 where it is
        another label, NaN without a finite interval."""
        sub = self.get("label", unit)
        return pd.Series(_label_event(sub, name), index=sub["replicate"].to_numpy(dtype=np.int64))

    def error(self, method: str, unit: str, score: str, kappa: float, statistic: str) -> pd.Series:
        """Estimate minus the truth at the row's own k, by replicate."""
        sub = self.get(method, unit)
        est = _num(sub, "estimate")
        tr = self.truth_arrays(sub, score, kappa, statistic)
        e = np.where(np.isfinite(est), est, np.nan) - tr["truth"]
        return pd.Series(e, index=sub["replicate"].to_numpy(dtype=np.int64))

    # -- truths -------------------------------------------------------------------------------------------------
    def truth_arrays(self, sub: pd.DataFrame, score: str, kappa: float, statistic: str, k=None) -> dict:
        """Per row of ``sub`` the truth of ``statistic`` at the row's k (column ``k``, or the array ``k``): the
        fields ``truth``, ``mc_error``, ``lower``, ``log_mean`` and ``mean_log`` (the truth with both terms in one
        form), ``gen_term``, ``se`` (sqrt(gen_se^2 + n4_se^2)) and ``flagged``; NaN where no complete truth is
        assembled.  Arm M reads the truth of the row's replicate, arm A that of the cell."""
        ks = _num(sub, "k") if k is None else np.asarray(k, dtype=float)
        out = {name: np.full(len(sub), np.nan) for name in _TRUTH_FIELDS}
        flagged = np.zeros(len(sub), dtype=bool)
        per_rep = self.cell.arm != "A"
        for i, (r, kk) in enumerate(zip(sub["replicate"].to_numpy(), ks)):
            if not math.isfinite(kk):
                continue
            row = self.truths.get((int(r) if per_rep else -1, score, float(kappa), int(kk), statistic))
            if row is None:
                continue
            for name, column in _TRUTH_FIELDS.items():
                value = row.get(column)
                out[name][i] = math.nan if value is None or pd.isna(value) else float(value)
            flagged[i] = bool(row.get("flagged", False))
        out["se"] = np.sqrt(out.pop("gen_se") ** 2 + out.pop("n4_se") ** 2)
        out["flagged"] = flagged
        return out


def _label_event(sub: pd.DataFrame, name: str) -> np.ndarray:
    lab = _text(sub, "label")
    hit = np.isin(lab, L.DECISIVE) if name == DECISIVE else lab == name
    return np.where(_decided(sub), hit.astype(float), np.nan)


def _first_int(sub: pd.DataFrame, column: str):
    v = _finite(_num(sub, column))
    return int(v[0]) if v.size else None


def _design_row(sub: pd.DataFrame) -> str:
    rows = [r for r in dict.fromkeys(_text(sub, "design_row")) if r]
    return rows[0] if rows else ""


# ----------------------------------------------------------------------------
# sim_motifs_size_power
# ----------------------------------------------------------------------------


def rate_kind(cell) -> str:
    """What a rejection rate of a cell is: 'size against H0_prog' (regulation none), 'size against H0_FFL'
    (phi = 0), 'power' (phi > 0), and 'rejection rate' in arm PSI, whose paired cell's null status is not a null
    for reciprocity."""
    if cell.arm == "PSI":
        return RATE
    if cell.null is not None:
        return f"{SIZE} against {cell.null}"
    return POWER


def _test_fields(method: str, u: dict, sub: pd.DataFrame) -> dict:
    """The columns that name a test, and the columns of its observed statistic and null expectation."""
    if method == "graph_null":
        out = {"null": u["null"], "statistic": u["statistic"], "score": u["score"], "kappa": u["kappa"], "role": "",
               "B": u["B"]}
        obs, null = _num(sub, "obs"), _num(sub, "null_mean")
    elif method == "n4":
        out = {"null": "n4w" if u["score"] == "s2" else "n4", "statistic": N4_TESTED[u["statistic"]],
               "score": u["score"], "kappa": u["kappa"], "role": u["role"], "B": _first_int(sub, "B")}
        obs, null = _num(sub, "obs"), _num(sub, "rep_mean")
    elif method == "n4r":
        out = {"null": u["variant"], "statistic": "tri", "score": "s1", "kappa": KAPPA, "role": "kstar",
               "B": _first_int(sub, "B")}
        obs, null = _num(sub, "obs"), _num(sub, "rep_mean")
    else:
        out = {"null": "n5", "statistic": "tri", "score": "s1", "kappa": KAPPA, "role": "", "B": _first_int(sub, "B")}
        obs, null = _num(sub, "obs"), _num(sub, "n5_mean")
    out["test"] = f"{NULL_NAMES[out['null']]} {STATISTIC_NAMES[out['statistic']]}"
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(null > 0, obs / null, np.nan)
    out |= {"obs_mean": _fmean(obs), "null_mean": _fmean(null), "ratio_mean": _fmean(ratio)}
    return out


def formula_columns(cell, sub: pd.DataFrame, lower: float, upper: float, predict: bool = True) -> dict:
    """The figures of ``motifs.size_formula`` for a triangle test of N3 or N3b in a null cell, from its rows
    ``sub`` (one per dataset): the mean analytic expectation (``formula_mean``) and the mean ratio of Tri to it;
    in an arm-M cell with programs the clique limit at k = k0 and m = 0.3 p / k0.  With ``predict`` (the N3b
    test, for which the key defines the prediction) also mu_w and sigma_w, the mean and SD of the observed Tri
    over the datasets; sigma_0, the mean SD of Tri over the null graphs; the predicted two-sided size, its
    Poisson form, the same prediction at the mean Monte Carlo null mean, and the agreement label of the simulated
    size with limits ``(lower, upper)``."""
    obs, formula = _num(sub, "obs"), _num(sub, "formula")
    mu_0 = _fmean(formula)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(formula > 0, obs / formula, np.nan)
    out = {"formula_mean": mu_0, "ratio_formula": _fmean(ratio)}
    if predict:
        seen = _finite(obs)
        mu_w = float(seen.mean()) if seen.size else math.nan
        sigma_w = float(seen.std(ddof=1)) if seen.size > 1 else math.nan
        sigma_0 = _fmean(_num(sub, "null_sd"))
        predicted = SF.predicted_size(mu_w, sigma_w, mu_0, sigma_0)
        out |= {"mu_w": mu_w, "sigma_w": sigma_w, "sigma_0": sigma_0, "predicted_size": predicted,
                "poisson_size": SF.poisson_size(mu_w, sigma_w, mu_0) if mu_0 >= 0 else math.nan,
                "predicted_size_mc": SF.predicted_size(mu_w, sigma_w, _fmean(_num(sub, "null_mean")), sigma_0),
                "agreement": SF.agreement(lower, upper, predicted)}
    if cell.arm == "M" and cell.k0 > 0:
        m = generator.LOAD_P * cell.p / cell.k0
        out |= {"clique_k": cell.k0, "clique_m": m, "clique_limit": SF.clique_limit(cell.k0, m)}
    return out


def qq_rows(p_values, base: dict, R: int) -> list[dict]:
    """The QQ data of the p-values of one test: per level of :data:`QQ_LEVELS` the empirical quantile (the
    smallest p-value whose empirical distribution function reaches the level) and the share of p-values at or
    below the level."""
    p = np.sort(_finite(p_values))
    out = []
    for level in QQ_LEVELS:
        row = base | {"quantity": "p_quantile", "side": TWO_SIDED, "R": R, "n": int(p.size), "level": level}
        if p.size:
            row |= {"p_quantile": float(np.quantile(p, level, method="inverted_cdf")),
                    "p_ecdf": float(np.mean(p <= level + 1e-12))}
        out.append(row)
    return out


def _size_power(s: _Cell) -> list[dict]:
    cell, kind, rows = s.cell, rate_kind(s.cell), []
    is_size = kind.startswith(SIZE)
    for method in ("graph_null", "n4", "n4r", "n5"):
        for unit in s.units(method):
            u = s.parsed[(method, unit)]
            if method == "n5" and u["kind"] != "test":
                continue
            sub = s.get(method, unit)
            base = s.ident() | {"method": method, "unit": unit, "design_row": _design_row(sub), "kind": kind}
            base |= _test_fields(method, u, sub)
            formula = method == "graph_null" and is_size and u["statistic"] == "tri" and u["null"] in ("n3", "n3b")
            for side, column in SIDES:
                counts = count_columns(sub, _num(sub, column))
                row = base | {"quantity": "rejection_rate", "side": side} | counts | rate_columns(counts)
                if is_size:
                    row |= bradley_columns(row["lo"], row["hi"], "X", row["n"])
                if formula and side == TWO_SIDED:
                    row |= formula_columns(cell, sub, row["lo"], row["hi"], predict=u["null"] == "n3b")
                rows.append(row)
            if is_size:
                rows += qq_rows(_num(sub, "p_value")[_decided(sub)], base, len(sub))
    return rows


# ----------------------------------------------------------------------------
# sim_motifs_bias
# ----------------------------------------------------------------------------


def error_columns(estimate, tr: Mapping, t: bool) -> dict:
    """Bias and RMSE of estimates against their truths (``tr``: the arrays of ``_Cell.truth_arrays``).

    A non-finite estimate is left out and counted (``n_failed``), as is a finite estimate without a truth
    (``n_no_truth``).  Bias: the mean error with its Monte Carlo SE and mean +- 1.96 SD / sqrt(n), or with ``t``
    the t interval over the n values; RMSE: the square roots of the limits of the same interval of the squared
    errors, the lower one floored at 0.  ``truth``: the mean truth of the datasets counted, ``truth_se`` the mean
    of sqrt(gen_se^2 + n4_se^2), ``truth_mc_error`` the largest Monte Carlo error and ``truth_lower`` the
    smallest lower limit among them; ``bias_log_mean`` and ``bias_mean_log``: the bias against the two other
    forms of the truth."""
    est = np.asarray(estimate, dtype=float)
    has_est, has_truth = np.isfinite(est), np.isfinite(tr["truth"])
    keep = has_est & has_truth
    e = est[keep] - tr["truth"][keep]
    n = int(keep.sum())
    out = {"R": int(est.size), "n": n, "n_failed": int((~has_est).sum()),
           "n_no_truth": int((has_est & ~has_truth).sum()), "interval": T_INTERVAL if t else NORMAL_INTERVAL,
           "truth_flagged": int(tr["flagged"][keep].sum())}
    if not n:
        return out
    mc, low = _finite(tr["mc_error"][keep]), _finite(tr["lower"][keep])
    out |= {"estimate_mean": float(est[keep].mean()), "truth": float(tr["truth"][keep].mean()),
            "truth_se": _fmean(tr["se"][keep]), "truth_mc_error": float(mc.max()) if mc.size else math.nan,
            "truth_lower": float(low.min()) if low.size else math.nan,
            "truth_log_mean": _fmean(tr["log_mean"][keep]), "truth_mean_log": _fmean(tr["mean_log"][keep]),
            "bias_log_mean": _fmean(est[keep] - tr["log_mean"][keep]),
            "bias_mean_log": _fmean(est[keep] - tr["mean_log"][keep]), "bias": float(e.mean()),
            "rmse": math.sqrt(float(np.mean(e * e)))}
    if n >= 2:
        if t:
            _, se, lo, hi, _ = t_interval(e)
            _, _, lo2, hi2, _ = t_interval(e * e)
            rmse_lo, rmse_hi = math.sqrt(max(lo2, 0.0)), math.sqrt(max(hi2, 0.0))
        else:
            _, lo, hi = intervals.mean_interval(e)
            _, rmse_lo, rmse_hi = intervals.rmse_interval(e)
            se = float(e.std(ddof=1)) / math.sqrt(n)
        out |= {"bias_se": se, "bias_lo": lo, "bias_hi": hi, "rmse_lo": rmse_lo, "rmse_hi": rmse_hi}
    return out


def _oracle_statistic(values: np.ndarray) -> float:
    """log(mean Tri_obs) - log(mean Tri over the N5 replicates) from the rows (Tri_obs, sum of the N5 counts,
    number of N5 replicates) of the replicates; NaN when a mean is 0."""
    tri, total, number = float(values[:, 0].mean()), float(values[:, 1].sum()), float(values[:, 2].sum())
    if not (tri > 0 and total > 0 and number > 0):
        return math.nan
    return math.log(tri) - math.log(total / number)


def _n5(s: _Cell) -> pd.DataFrame:
    """The N5 rows of a cell (the test and the oracle-only rows), by replicate."""
    parts = [s.get("n5", unit) for unit in s.units("n5")]
    if not parts:
        return pd.DataFrame(columns=s.columns)
    return pd.concat(parts, ignore_index=True).sort_values("replicate", kind="stable", ignore_index=True)


def oracle_cell(s: _Cell) -> dict:
    """The cell-level oracle theta^oracle_cell = log(mean_r Tri_obs,r) - log(mean of Tri over the cell's N5
    replicates), mean_r over the replicates that have N5 replicates; 0 by definition without regulation.  The
    interval is the replicate-bootstrap percentile interval on the stream ``<cell label>.mcboot.oracle``."""
    cell = s.cell
    base = s.ident() | {"quantity": "oracle_cell", "member": "", "score": "s1", "kappa": KAPPA, "statistic": "theta"}
    if cell.regulation == "none":
        return base | {"R": 0, "n": 0, "n_n5": 0, "value": 0.0, "interval": "0 by definition"}
    sub = _n5(s)
    obs, mean, number = _num(sub, "obs"), _num(sub, "n5_mean"), _num(sub, "n5_n")
    keep = np.isfinite(obs) & np.isfinite(mean) & (number > 0)
    values = np.column_stack([obs, mean * number, number])[keep]
    out = base | {"R": int(len(sub)), "n": int(keep.sum()), "n_failed": int((~keep).sum()),
                  "n_n5": int(number[keep].sum()) if keep.any() else 0, "interval": "replicate bootstrap"}
    if len(values):
        out["value"] = _oracle_statistic(values)
        if math.isfinite(out["value"]) and len(values) > 1:
            out["lo"], out["hi"] = summary.bootstrap_interval(values, _oracle_statistic,
                                                              labels.mcboot_label(cell.label, "oracle"))
    return out


def _bias(s: _Cell) -> list[dict]:
    cell, rows = s.cell, []
    if cell.arm == "M":
        reps = design.reps(cell, "truth")
        if len(reps):
            for stat in THETAS:                             # the estimator error at k*, on the reps with truths
                sub = s.get("n4", f"s1.kstar.{KAP}.{stat}")
                sub = sub[sub["replicate"].isin(list(reps))]
                tr = s.truth_arrays(sub, "s1", KAPPA, stat)
                rows.append(s.ident() | {"quantity": "estimator_error", "member": "primary", "score": "s1",
                                         "kappa": KAPPA, "statistic": stat}
                            | error_columns(_num(sub, "estimate"), tr, t=True))
            rows.append(_estimand_gap(s, reps))
        rows.append(oracle_cell(s))
    elif cell.arm == "A":
        for unit in s.units("label"):
            u, sub = s.parsed[("label", unit)], s.get("label", unit)
            tr = s.truth_arrays(sub, u["score"], u["kappa"], u["statistic"])
            est, ks = _num(sub, "estimate"), _num(sub, "k")
            base = s.ident() | {"quantity": "estimator_error", "member": u["member"], "score": u["score"],
                                "kappa": u["kappa"], "statistic": u["statistic"]}
            rows.append(base | error_columns(est, tr, t=False))
            for k in sorted(set(_finite(ks).astype(int).tolist())):
                pick = ks == k
                rows.append(base | {"k": k} | error_columns(est[pick], {a: v[pick] for a, v in tr.items()}, t=False))
    return rows


def _estimand_gap(s: _Cell, reps) -> dict:
    """The per-rep gap theta_true,r(k*) - theta^oracle_r of an arm-M cell on its reps with truths, with the t
    interval over the reps; theta^oracle_r = the rep's generator term minus the log of the mean Tri of its N5
    replicates (0 without regulation)."""
    cell = s.cell
    data = s.get("dataset", "")
    data = data[data["replicate"].isin(list(reps))]
    tr = s.truth_arrays(data, "s1", KAPPA, "theta", k=_num(data, "k_star"))
    n5 = _n5(s)
    n5_mean = pd.Series(_num(n5, "n5_mean"), index=n5["replicate"].to_numpy(dtype=np.int64))
    oracle = np.full(len(data), np.nan)
    for i, r in enumerate(data["replicate"].to_numpy()):
        if not math.isfinite(tr["gen_term"][i]):
            continue
        mean = float(n5_mean.get(int(r), math.nan))
        oracle[i] = truth.oracle(cell, tr["gen_term"][i], [mean] if math.isfinite(mean) else None)
    gap = tr["truth"] - oracle
    mean, se, lo, hi, n = t_interval(gap)
    return s.ident() | {"quantity": "estimand_gap", "member": "primary", "score": "s1", "kappa": KAPPA,
                        "statistic": "theta", "R": int(len(data)), "n": n,
                        "n_no_truth": int((~np.isfinite(tr["truth"])).sum()), "interval": T_INTERVAL,
                        "truth": _fmean(tr["truth"][np.isfinite(gap)]), "oracle": _fmean(oracle[np.isfinite(gap)]),
                        "value": mean, "se": se, "lo": lo, "hi": hi}


# ----------------------------------------------------------------------------
# sim_motifs_provenance
# ----------------------------------------------------------------------------


def _provenance(s: _Cell) -> list[dict]:
    """Per provenance class and program sharing (and their margins, 'any') the share of the triangles of a
    dataset, as the mean over the datasets with a triangle and its t interval, the pooled share and the counts of
    the two flags."""
    units = s.units("provenance")
    if not units:
        return []
    reps = np.unique(np.concatenate([s.get("provenance", u)["replicate"].to_numpy(dtype=np.int64) for u in units]))
    names = ("n_tri", "n_common_parent", "n_outside_path")
    counts = {}
    for unit in units:
        sub = s.get("provenance", unit)
        index = sub["replicate"].to_numpy(dtype=np.int64)
        counts[unit] = {c: pd.Series(_num(sub, c), index=index).reindex(reps).fillna(0.0).to_numpy() for c in names}
    total = sum(c["n_tri"] for c in counts.values())
    groups = [(s.parsed[("provenance", u)]["prov_class"], "prog" if s.parsed[("provenance", u)]["shares_program"]
               else "noprog", [u]) for u in units]
    for name in PROV_CLASSES:
        members = [u for u in units if s.parsed[("provenance", u)]["prov_class"] == name]
        if members:
            groups.append((name, "any", members))
    for flag, token in ((1, "prog"), (0, "noprog")):
        members = [u for u in units if s.parsed[("provenance", u)]["shares_program"] == flag]
        if members:
            groups.append(("any", token, members))
    rows, seen = [], total > 0
    for prov_class, sharing, members in groups:
        tri, parent, path = (sum(counts[u][c] for u in members) for c in names)
        mean, se, lo, hi, n = t_interval(tri[seen] / total[seen])
        n_tri = int(tri.sum())
        rows.append(s.ident() | {
            "prov_class": prov_class, "shares_program": sharing, "R": int(reps.size), "n": n,
            "n_no_triangle": int((~seen).sum()), "n_tri": n_tri, "mean_tri": float(tri.mean()), "share": mean,
            "share_se": se, "share_lo": lo, "share_hi": hi,
            "pooled_share": n_tri / float(total.sum()) if total.sum() else math.nan,
            "n_common_parent": int(parent.sum()), "common_parent_share": parent.sum() / n_tri if n_tri else math.nan,
            "n_outside_path": int(path.sum()), "outside_path_share": path.sum() / n_tri if n_tri else math.nan})
    return rows


# ----------------------------------------------------------------------------
# sim_motifs_closure
# ----------------------------------------------------------------------------

_TEST_COUNTS = ("n_tests", "n_decided", "n_reject", "n_failed", "n_decided_fisher", "n_reject_fisher")
_TRIANGLE_COUNTS = ("n_tri", "n_called", "n_failed", "n_called_fisher", "n_failed_fisher")


class _Closure:
    """The closure counts of a cell per dataset: ``reps`` (the datasets on which the test was planned),
    ``ran`` (those with count rows), and the count rows of the tests and of the triangles in long form."""

    def __init__(self, s: _Cell) -> None:
        share = s.get("closure_share", "all")
        self.reps = share["replicate"].to_numpy(dtype=np.int64)
        self.tests = self._long(s, "closure_test", ("given", "dsep", "true_ffl"), _TEST_COUNTS)
        self.triangles = self._long(s, "closure_triangle", ("iu_null", "prov_class", "shares_program"),
                                    _TRIANGLE_COUNTS)
        ran = np.unique(self.tests["replicate"].to_numpy(dtype=np.int64)) if len(self.tests) else np.empty(0)
        self.n_failed_datasets = int(self.reps.size - np.isin(self.reps, ran).sum())
        self.df = _fmean(_num(share, "df"))

    @staticmethod
    def _long(s: _Cell, method: str, fields: tuple, counts: tuple) -> pd.DataFrame:
        parts = []
        for unit in s.units(method):
            sub, u = s.get(method, unit), s.parsed[(method, unit)]
            part = pd.DataFrame({"replicate": sub["replicate"].to_numpy(dtype=np.int64)})
            for f in fields:
                part[f] = u[f]
            for c in counts:
                part[c] = np.nan_to_num(_num(sub, c)).astype(np.int64)
            parts.append(part)
        if not parts:
            return pd.DataFrame(columns=["replicate", *fields, *counts])
        return pd.concat(parts, ignore_index=True)

    def sums(self, table: pd.DataFrame, mask: np.ndarray, columns: tuple) -> dict:
        """Per planned dataset the sums of the count columns over the rows of ``mask`` (0 without a row)."""
        if not len(table):
            return {c: np.zeros(self.reps.size, dtype=np.int64) for c in columns}
        g = table[mask].groupby("replicate")[list(columns)].sum().reindex(self.reps, fill_value=0)
        return {c: g[c].to_numpy(dtype=np.int64) for c in columns}

    def test_counts(self, mask: np.ndarray) -> dict:
        c = self.sums(self.tests, mask, _TEST_COUNTS)
        return {"x": c["n_reject"], "m": c["n_decided"], "failed": c["n_failed"], "fx": c["n_reject_fisher"],
                "fm": c["n_decided_fisher"]}

    def triangle_counts(self, mask: np.ndarray) -> dict:
        c = self.sums(self.triangles, mask, _TRIANGLE_COUNTS)
        return {"x": c["n_called"], "m": c["n_tri"] - c["n_failed"], "failed": c["n_failed"],
                "fx": c["n_called_fisher"], "fm": c["n_tri"] - c["n_failed_fisher"]}

    def size_counts(self) -> dict:
        """Triangles whose intersection-union null holds: FFL-compatible calls among those with a call."""
        return self.triangle_counts(self.triangles["iu_null"].to_numpy() == 1)

    def power_counts(self) -> dict:
        """True-FFL triangles: FFL-compatible calls among those with a call."""
        return self.triangle_counts(self.triangles["prov_class"].to_numpy() == "ffl")


def pooled_columns(x, m, boot: str | None = None) -> dict:
    """A rate pooled over the tests of each dataset, x_r events among m_r decided tests, with its Korn-Graubard
    interval (the dataset is the replicate), the effective size, the design effect N / n_eff and, with ``boot``
    a ``.mcboot`` stream label, the replicate-bootstrap percentile interval (``shared.mc_interval``)."""
    kg = intervals.korn_graubard(x, m)

    def value(v):
        return math.nan if v is None else float(v)

    out = {"clusters": kg.clusters, "n_tests": kg.n_tests, "x": kg.events, "rate": value(kg.rate),
           "lo": value(kg.lower), "hi": value(kg.upper), "interval": KG if kg.has_interval else "",
           "n_eff": value(kg.n_eff), "design_effect": value(kg.design_effect)}
    if boot is not None and kg.n_tests > 0:
        out["boot_lo"], out["boot_hi"] = summary.bootstrap_interval(
            np.column_stack([np.asarray(x, dtype=float), np.asarray(m, dtype=float)]), summary.ratio_of_sums, boot)
    return out


def _fisher_columns(c: Mapping) -> dict:
    kg = intervals.korn_graubard(c["fx"], c["fm"])
    return {"fisher_n": kg.n_tests, "fisher_x": kg.events, "fisher_rate": math.nan if kg.rate is None else kg.rate,
            "fisher_lo": math.nan if kg.lower is None else kg.lower,
            "fisher_hi": math.nan if kg.upper is None else kg.upper}


def _closure_row(s: _Cell, clo: _Closure, quantity: str, kind: str, counts: Mapping, **fields) -> dict:
    token = ".".join(str(v) for v in (quantity, *fields.values()) if v)
    row = s.ident() | {"quantity": quantity, "kind": kind, "datasets": int(clo.reps.size),
                       "n_failed_datasets": clo.n_failed_datasets, "n_failed": int(counts["failed"].sum()),
                       "df": clo.df} | fields
    row |= pooled_columns(counts["x"], counts["m"], labels.mcboot_label(s.cell.label, "closure", token))
    if kind == SIZE:
        row |= bradley_columns(row["lo"], row["hi"], "X", row["clusters"], row["n_eff"])
    return row | _fisher_columns(counts)


def _closure(s: _Cell) -> list[dict]:
    clo = _Closure(s)
    if not clo.reps.size:
        return []
    rows = []
    if len(clo.tests):
        given, dsep, ffl = (clo.tests[c].to_numpy() for c in ("given", "dsep", "true_ffl"))
        for g in (*replicate.GIVEN, "all"):
            of = np.ones(len(given), dtype=bool) if g == "all" else given == g
            rows.append(_closure_row(s, clo, "test_size", SIZE, clo.test_counts(of & (dsep == 1)), given=g))
            rows.append(_closure_row(s, clo, "test_nonffl_rate", "non-FFL rejection rate (not a size)",
                                     clo.test_counts(of & (dsep == 0) & (ffl == 0)), given=g))
            rows.append(_closure_row(s, clo, "test_ffl_rate", "rejection rate of the tests of true-FFL triangles",
                                     clo.test_counts(of & (dsep == 0) & (ffl == 1)), given=g))
    if len(clo.triangles):
        null, prov = clo.triangles["iu_null"].to_numpy() == 1, clo.triangles["prov_class"].to_numpy()
        rows.append(_closure_row(s, clo, "triangle_size", SIZE, clo.size_counts(), prov_class="all"))
        for name in PROV_CLASSES:
            rows.append(_closure_row(s, clo, "triangle_size", SIZE, clo.triangle_counts(null & (prov == name)),
                                     prov_class=name))
        rows.append(_closure_row(s, clo, "triangle_power", POWER, clo.power_counts(), prov_class="ffl"))
        rows.append(_closure_row(s, clo, "triangle_other_rate", "call rate (neither a size nor a power)",
                                 clo.triangle_counts(~null & (prov != "ffl")), prov_class="other"))
    for group in replicate.CLOSURE_SHARES:
        rows.append(_share_bias(s, clo, group))
    return rows


def _share_bias(s: _Cell, clo: _Closure, group: str) -> dict:
    """The bias of the FFL-compatible share of a group of triangles against the true-FFL share: the mean over the
    datasets with a share of the difference, with mean +- 1.96 SD / sqrt(n); the same for the Fisher-z reference."""
    sub = s.get("closure_share", group)
    status = _text(sub, "status")
    decided, untestable = status == DECIDED, status == UNTESTABLE
    share, true, fisher = (_num(sub, c) for c in ("estimate", "true_share", "share_fisher"))
    d = (share - true)[decided]
    d = d[np.isfinite(d)]
    row = s.ident() | {
        "quantity": "share_bias", "group": group, "kind": "bias", "datasets": int(len(sub)),
        "n_failed_datasets": int((~decided & ~untestable).sum()), "n_untestable": int(untestable.sum()),
        "clusters": int(d.size), "n_tests": int(np.nansum(_num(sub, "n_tri")[decided])),
        "x": int(np.nansum(_num(sub, "n_called")[decided])), "n_failed": int(np.nansum(_num(sub, "n_failed")[decided])),
        "n_true_ffl": int(np.nansum(_num(sub, "n_true_ffl")[decided])), "share_mean": _fmean(share[decided]),
        "true_share_mean": _fmean(true[decided]), "fisher_bias": _fmean((fisher - true)[decided]), "df": clo.df,
        "interval": NORMAL_INTERVAL}
    if d.size:
        row["bias"] = float(d.mean())
    if d.size >= 2:
        _, row["bias_lo"], row["bias_hi"] = intervals.mean_interval(d)
        row["bias_se"] = float(d.std(ddof=1)) / math.sqrt(d.size)
    return row


def _arm_rows(S: Mapping[str, _Cell]) -> list[dict]:
    """The arm-level closure rows of ``sim.motifs_metrics``: the pooled size over the triangles whose
    intersection-union null holds (pools CLO, M and A) and the pooled power over the true-FFL triangles (pool
    'power'), each with the dataset as the replicate; for a size, the cells of the pool per Bradley label, the
    number whose own label equals the pooled label and the number expected at size 0.05.  A pool with an
    incomplete cell has no row."""
    rows = []
    for name, quantity in POOLS:
        pool = [S.get(c.label) for c, _ in design.closure_pool(name)]
        if not pool or any(s is None for s in pool):
            continue
        power = quantity == ARM_POWER
        closures = [_Closure(s) for s in pool]
        if not any(c.reps.size for c in closures):
            continue
        parts = [c.power_counts() if power else c.size_counts() for c in closures]
        x, m = (np.concatenate([p[k] for p in parts]) for k in ("x", "m"))
        arm = pool[0].cell.arm
        stream = labels.mcboot_label(f"sim.{design.COMPONENT}.{arm}", "closure_power" if power else "closure_size")
        row = {"arm": arm, "cell": "+".join(s.cell.name for s in pool), "class": "X", "quantity": quantity,
               "pool": name, "prov_class": "ffl" if power else "all", "kind": POWER if power else SIZE,
               "datasets": int(sum(c.reps.size for c in closures)),
               "n_failed_datasets": int(sum(c.n_failed_datasets for c in closures)),
               "n_failed": int(sum(p["failed"].sum() for p in parts)), "n_cells": len(pool)}
        row |= pooled_columns(x, m, stream)
        row |= _fisher_columns({k: np.concatenate([p[k] for p in parts]) for k in ("fx", "fm")})
        if not power:
            row |= bradley_columns(row["lo"], row["hi"], "X", row["clusters"], row["n_eff"])
            own = [pooled_columns(p["x"], p["m"]) for p in parts]
            base = summary.bradley_label(row["lo"], row["hi"])
            cell_base = [summary.bradley_label(o["lo"], o["hi"]) for o in own]
            worded = [summary.class_wording(b, "X", int(o["clusters"])) for b, o in zip(cell_base, own)]
            row |= {"cells_same_label": sum(b == base for b in cell_base),
                    "cells_expected": expected_cells([o["n_eff"] for o in own], base),
                    "cells_anti_conservative": cell_base.count("anti-conservative"),
                    "cells_conservative": cell_base.count("conservative"),
                    "cells_within_band": cell_base.count("calibrated"),
                    "cells_not_resolved": cell_base.count("unclear"), "cells_none": cell_base.count(summary.NONE),
                    "cell_labels": "; ".join(f"{s.cell.name}: {w}" for s, w in zip(pool, worded))}
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# sim_motifs_labels (arm A)
# ----------------------------------------------------------------------------


def error_kind(cell, label: str) -> str:
    """What a label is in a cell (``sim.motifs_metrics``): a false 'excess' in A1, A2 and A3, a false 'deficit' in
    A1 and A2, and in A4 'explained' is a miss when the truth exceeds delta; '' otherwise."""
    if label == L.EXCESS and cell.null is not None:
        return "false 'excess'"
    if label == L.DEFICIT and cell.null == "H0_prog":
        return "false 'deficit'"
    if label == L.EXPLAINED and cell.null is None:
        return "'explained' (a miss when the truth exceeds delta)"
    return ""


def rule_read(u: Mapping) -> bool:
    """Whether a rule of ``sim.switch_register`` reads the label rows of a unit (class D): the primary analysis
    with S1 at kappa = 10, and the S2 labels at kappa = 10."""
    return u["member"] == "primary" and u["kappa"] == KAPPA


def coverage_parts(s: _Cell, unit: str) -> dict:
    """Per dataset of a ``label`` unit: ``truth`` (the dataset has a complete truth at its own k), ``small`` (the
    truth's Monte Carlo error is at most delta / 10) and, for the interval at df = floor(D_Kish) - 1 ('kish') and
    at D - 1 ('d1'), ``finite`` and ``covers`` (lower <= truth <= upper)."""
    u, sub = s.parsed[("label", unit)], s.get("label", unit)
    tr = s.truth_arrays(sub, u["score"], u["kappa"], u["statistic"])
    out = {"truth": np.isfinite(tr["truth"]), "small": tr["mc_error"] <= L.DELTA / 10.0}
    for form, lo, hi in (("kish", "lower", "upper"), ("d1", "lower_d1", "upper_d1")):
        lower, upper = _num(sub, lo), _num(sub, hi)
        finite = np.isfinite(lower) & np.isfinite(upper)
        with np.errstate(invalid="ignore"):
            covers = finite & out["truth"] & (lower <= tr["truth"]) & (tr["truth"] <= upper)
        out[form] = (finite, covers)
    return out


def coverage_rows(base: dict, parts: Mapping, rule: bool) -> list[dict]:
    """The coverage of the truth by the 95% interval at both df, over all datasets and over those whose truth
    Monte Carlo error is at most delta / 10.

    ``n`` and ``x``: the finite intervals with a truth and those of them that cover, with the Clopper-Pearson
    limits and the label of ``shared.coverage_rule`` in the wording of the row class (``coverage_label``).
    ``n_rule``, ``x_rule``: the same count as the coverage flag reads it, a non-finite interval counted
    (``n_failed``) and not covering, with its limits and its label (``coverage_label_rule``, worded at
    ``n_rule``).  A row whose datasets include one with a finite interval and no complete truth has no rate, no
    limits and no label, in either reading: its counts and ``n_no_truth`` (the datasets without a complete
    truth) stay."""
    rows = []
    for form in ("kish", "d1"):
        finite, covers = parts[form]
        open_truths = bool((finite & ~parts["truth"]).any())
        for subset in ("all", SMALL_MC):
            keep = parts["truth"] & parts["small"] if subset == SMALL_MC else parts["truth"] | ~finite
            n_all, n, x = int(keep.sum()), int((keep & finite).sum()), int((keep & covers).sum())
            row = base | {"quantity": "coverage", "df_form": form, "subset": subset, "R": int(keep.size),
                          "n_decided": n_all, "n_failed": n_all - n, "n_no_truth": int((~parts["truth"]).sum())}
            row_class = "D" if rule and form == "kish" and subset == "all" else "X"
            row["class"] = row_class
            if open_truths:
                row |= {"n": n, "x": x, "n_rule": n_all, "x_rule": x}
            else:
                row |= binomial_columns(x, n) | binomial_columns(x, n_all, "_rule")
                row["coverage_label"] = summary.class_wording(
                    summary.coverage_label(row["lo"], row["hi"]), row_class, n)
                row["coverage_label_rule"] = summary.class_wording(
                    summary.coverage_label(row["lo_rule"], row["hi_rule"]), row_class, n_all)
            rows.append(row)
    return rows


def _labels(s: _Cell) -> list[dict]:
    cell, rows = s.cell, []
    if cell.arm != "A":
        return rows
    for unit in s.units("label"):
        u, sub = s.parsed[("label", unit)], s.get("label", unit)
        rule = rule_read(u)
        base = s.ident("D" if rule else "X") | {"member": u["member"], "score": u["score"], "kappa": u["kappa"],
                                               "statistic": u["statistic"], "unit": unit}
        decided, lab, R = _decided(sub), _text(sub, "label"), len(sub)
        n_equal = int(np.nansum(_num(sub, "k_equal"))) if u["member"] == "kmember" else None
        for name in (*L.LABELS, DECISIVE):                  # label rates; the failures in their own column
            counts = count_columns(sub, _label_event(sub, name))
            row = base | {"quantity": "label_rate", "label": name, "error_kind": error_kind(cell, name),
                          "n_k_equal": n_equal} | counts | rate_columns(counts)
            if name in (L.EXCESS, DECISIVE):                # as a rule reads it: a failure is an event
                row |= rate_columns(counts, "event", "_rule")
            del row["n_untestable"], row["n_events"]
            rows.append(row)
        tr = s.truth_arrays(sub, u["score"], u["kappa"], u["statistic"])
        true = np.array([L.point_label(t) if math.isfinite(t) else NO_TRUTH for t in tr["truth"]], dtype=object)
        true = np.where(true == L.NOT_FINITE, NO_TRUTH, true)
        seen = np.where(decided, lab, L.NOT_FINITE)
        for b in TRUE_LABELS:
            rows.append(base | {"quantity": "true_label", "true_label": b, "R": R, "n": R, "x": int((true == b).sum())})
        for a in DATASET_LABELS:                            # the cross-table of dataset labels against true labels
            for b in TRUE_LABELS:
                rows.append(base | {"quantity": "cross_table", "label": a, "true_label": b, "R": R, "n": R,
                                    "x": int(((seen == a) & (true == b)).sum())})
        rows += coverage_rows(base, coverage_parts(s, unit), rule and u["score"] == "s1")
        v = _finite(_num(sub, "v"))
        row = base | {"quantity": "v_s", "R": R, "n": int(v.size), "n_failed": R - int(v.size)}
        if v.size:
            q = np.quantile(v, (0.25, 0.5, 0.75, 0.9))
            row |= {"mean": float(v.mean()), "min": float(v.min()), "q25": float(q[0]), "median": float(q[1]),
                    "q75": float(q[2]), "q90": float(q[3]), "max": float(v.max())}
        rows.append(row)
        for flag in ("flag_mc", "flag_budget"):             # V_MC + V_MC^g > V_J / 2; sqrt(V_MC) > delta / 4
            f = _num(sub, flag)
            has = np.isfinite(f)
            rows.append(base | {"quantity": flag, "R": R, "n_failed": R - int(has.sum())}
                        | binomial_columns(int((f[has] == 1).sum()), int(has.sum())))
    data = s.get("dataset", "")
    for column in ("k_hat", "k_star"):                      # the distributions of k_hat and k*: counts per value
        ks = _finite(_num(data, column)).astype(int)
        for k in sorted(set(ks.tolist())):
            rows.append(s.ident() | {"quantity": column, "value": k, "R": int(len(data)), "n": int(ks.size),
                                     "x": int((ks == k).sum())})
    return rows


def _pooled_coverage(S: Mapping[str, _Cell]) -> list[dict]:
    """The coverage over the datasets of the four arm-A cells (the pool of the coverage flag of
    ``motifs.label_oc_rule``) for the primary analysis with S1 at both budgets; no row unless the four cells are
    complete."""
    pool = [S.get(c.label) for c, _ in design.rule_rows(design.COVERAGE)]
    if not pool or any(s is None for s in pool):
        return []
    rows = []
    for kap, kappa in ((KAP, KAPPA), ("kap025", 2.5)):
        for stat in THETAS:
            unit = f"primary.s1.{kap}.{stat}"
            if not all(s.has("label", unit) for s in pool):
                continue
            each = [coverage_parts(s, unit) for s in pool]
            parts = {k: np.concatenate([p[k] for p in each]) for k in ("truth", "small")}
            for form in ("kish", "d1"):
                parts[form] = tuple(np.concatenate([p[form][i] for p in each]) for i in (0, 1))
            rule = kappa == KAPPA
            base = {"arm": "A", "cell": "+".join(s.cell.name for s in pool), "class": "D" if rule else "X",
                    "member": "primary", "score": "s1", "kappa": kappa, "statistic": stat, "unit": unit}
            rows += coverage_rows(base, parts, rule)
    return rows


# ----------------------------------------------------------------------------
# sim_motifs_paired and sim_motifs_psi
# ----------------------------------------------------------------------------


def _aligned(a: pd.Series, b: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """The values of two series on the replicates that both have, in replicate order."""
    index = a.index.intersection(b.index).sort_values()
    return a.reindex(index).to_numpy(dtype=float), b.reindex(index).to_numpy(dtype=float)


def paired_rate(a: pd.Series, b: pd.Series) -> dict:
    """The paired difference of two 0/1 indicators on the same datasets (series by replicate), first minus
    second: the 2 x 2 counts, the two rates, the Newcombe (1998) method 10 paired 95% interval and the exact
    McNemar p-value.  A dataset with a missing indicator on either side (a failure) is dropped and counted."""
    x, y = _aligned(a, b)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep] == 1, y[keep] == 1
    n = int(keep.sum())
    out = {"R": int(keep.size), "n": n, "n_dropped": int(keep.size) - n, "both": int((x & y).sum()),
           "first_only": int((x & ~y).sum()), "second_only": int((~x & y).sum()), "neither": int((~x & ~y).sum())}
    if n:
        p = rules.newcombe_paired(out["both"], out["first_only"], out["second_only"], out["neither"])
        out |= {"rate_first": float(x.mean()), "rate_second": float(y.mean()), "difference": p.difference,
                "lo": p.lower, "hi": p.upper, "interval": rules.NEWCOMBE,
                "mcnemar_p": mcnemar_exact(out["first_only"], out["second_only"])}
    return out


def paired_t(a: pd.Series, b: pd.Series) -> dict:
    """The paired difference of two values on the same datasets (series by replicate), first minus second, with
    its paired t interval; a dataset with a missing value on either side is dropped and counted."""
    x, y = _aligned(a, b)
    keep = np.isfinite(x) & np.isfinite(y)
    mean, se, lo, hi, n = t_interval((x - y)[keep])
    out = {"R": int(keep.size), "n": n, "n_dropped": int(keep.size) - n, "interval": PAIRED_T}
    if n:
        out |= {"mean_first": float(x[keep].mean()), "mean_second": float(y[keep].mean()), "difference": mean,
                "se": se, "lo": lo, "hi": hi}
    return out


class _Contrasts:
    """Rows of paired contrasts between a first and a second procedure (of one cell, or of two cells)."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def _add(self, s: _Cell, t: _Cell, contrast: str, quantity: str, first: tuple, second: tuple, side: str,
             found: dict) -> None:
        if not found["R"]:
            return
        self.rows.append({"arm": s.cell.arm, "cell": s.cell.name, "cell_second": t.cell.name, "contrast": contrast,
                          "quantity": quantity, "first": ":".join(first), "second": ":".join(second), "side": side}
                         | found)

    def tests(self, s: _Cell, t: _Cell, contrast: str, first: tuple, second: tuple) -> None:
        """The rejection rates of two tests, two-sided and upper one-sided."""
        if not (s.has(*first) and t.has(*second)):
            return
        for side, column in SIDES:
            self._add(s, t, contrast, "rejection", first, second, side,
                      paired_rate(s.decision(*first, column), t.decision(*second, column)))

    def labels(self, s: _Cell, contrast: str, first: str, second: str) -> None:
        """The rates of each label, and of a decisive label, of two ``label`` units of a cell."""
        if not (s.has("label", first) and s.has("label", second)):
            return
        for name in (*L.LABELS, DECISIVE):
            self._add(s, s, contrast, f"label {name}", ("label", first), ("label", second), "",
                      paired_rate(s.label_event(first, name), s.label_event(second, name)))

    def values(self, s: _Cell, t: _Cell, contrast: str, quantity: str, first: tuple, second: tuple, a: pd.Series,
               b: pd.Series) -> None:
        if s.has(*first) and t.has(*second):
            self._add(s, t, contrast, quantity, first, second, "", paired_t(a, b))

    def estimates(self, s: _Cell, t: _Cell, contrast: str, first: tuple, second: tuple) -> None:
        self.values(s, t, contrast, "estimate", first, second, s.values(*first, "estimate"),
                    t.values(*second, "estimate"))

    def errors(self, s: _Cell, t: _Cell, contrast: str, first: tuple, second: tuple) -> None:
        """The errors of two estimates, each against its own truth at the row's k (the difference of two biases)."""
        if not (s.has(*first) and t.has(*second)):
            return
        a, b = (c.error(*key, p["score"], p["kappa"], p["statistic"])
                for c, key, p in ((s, first, s.parsed[first]), (t, second, t.parsed[second])))
        self.values(s, t, contrast, "bias", first, second, a, b)


def _n4(role: str, stat: str, score: str = "s1", kap: str = KAP) -> tuple:
    return ("n4", f"{score}.{role}.{kap}.{stat}")


def _paired(S: Mapping[str, _Cell]) -> list[dict]:
    """The contrasts of ``sim.motifs_metrics`` between procedures on the same datasets: theta against theta^cal,
    N4 against N4+R, k* against k0, the three pairs of k0 at each regulation level (paired by rep) and S1 against
    S2.  Arm PSI against its paired cell is the table ``sim_motifs_psi``."""
    out = _Contrasts()
    for s in S.values():
        name = "theta vs theta_cal"
        for unit in s.units("n4"):
            u = s.parsed[("n4", unit)]
            if u["statistic"] != "theta":
                continue
            first, second = ("n4", unit), ("n4", f"{unit}_cal")
            out.tests(s, s, name, first, second)
            if s.cell.arm == "M" and u["role"] == "kstar" and s.truths:
                out.errors(s, s, name, first, second)
        for unit in s.units("label"):
            if s.parsed[("label", unit)]["statistic"] == "theta":
                out.labels(s, name, unit, f"{unit}_cal")
                out.errors(s, s, name, ("label", unit), ("label", f"{unit}_cal"))
        out.tests(s, s, "N4 vs N4+R", _n4("kstar", "theta"), ("n4r", "n4r"))
        out.estimates(s, s, "N4 vs N4+R", _n4("kstar", "theta"), ("n4r", "n4r"))
        for stat in replicate.N4_STATISTICS:
            out.tests(s, s, "k* vs k0", _n4("kstar", stat), _n4("k0", stat))
            out.estimates(s, s, "k* vs k0", _n4("kstar", stat), _n4("k0", stat))
        for stat in THETAS:                                 # S1 against S2, where the cell has S2 rows
            first, second = f"primary.s1.{KAP}.{stat}", f"primary.s2.{KAP}.{stat}"
            out.labels(s, "S1 vs S2", first, second)
            out.errors(s, s, "S1 vs S2", ("label", first), ("label", second))
        out.tests(s, s, "S1 vs S2", ("graph_null", f"s1.{KAP}.n3b.tri.b199"), ("graph_null", f"s2.{KAP}.n3b.tri.b199"))
        for stat in replicate.N4_STATISTICS:
            out.tests(s, s, "S1 vs S2", _n4("kstar", stat), _n4("kstar", stat, "s2"))

    tests = [("graph_null", f"s1.{KAP}.{null}.tri.b199") for null in NULLS]
    tests += [("graph_null", f"s1.{KAP}.{null}.m.b199") for null in ("n1", "n1b")]
    tests += [_n4("kstar", stat) for stat in replicate.N4_STATISTICS] + [("n4r", "n4r")]
    grid: dict = {}
    for s in S.values():                                    # the k0 contrasts of the two grids, by regulation
        if s.cell.arm in ("M", "O1"):
            grid.setdefault((s.cell.arm, s.cell.reg), {})[s.cell.k0] = s
    for by_k0 in grid.values():
        for ka, kb in K0_PAIRS:
            if ka in by_k0 and kb in by_k0:
                s, t, name = by_k0[ka], by_k0[kb], f"k0 = {ka} vs k0 = {kb}"
                for key in tests:
                    out.tests(s, t, name, key, key)
                if s.truths and t.truths:
                    for stat in THETAS:
                        out.errors(s, t, name, _n4("kstar", stat), _n4("kstar", stat))
    return out.rows


def _psi(S: Mapping[str, _Cell]) -> list[dict]:
    """Arm PSI against its paired arm-M cell, dataset r against rep r: M of the observed network and theta^M as
    paired t intervals, the N1 and N1b tests of M (at B = 199 and the first 39) and the N4 test of M as paired
    differences of rejection rates; and the realised number of reverse arcs and their rescaling factor c."""
    rows = []
    for s in S.values():
        if s.cell.arm != "PSI":
            continue
        data = s.get("dataset", "")
        base = {"arm": s.cell.arm, "cell": s.cell.name, "R": int(len(data))}
        rows.append(base | {"quantity": "n_mutual"} | _extremes(_num(data, "n_mutual")))
        rows.append(base | {"quantity": "psi_c", "x": int(np.nansum(_num(data, "psi_c_zero")))}
                    | _extremes(_num(data, "psi_c")))
        t = S.get(design.paired(s.cell).label)
        if t is None:
            continue
        out, name = _Contrasts(), "psi 0.3 vs paired M cell"
        observed, theta_m = ("observed", f"s1.{KAP}"), _n4("kstar", "theta_m")
        out.values(s, t, name, "M", observed, observed, s.values(*observed, "m"), t.values(*observed, "m"))
        out.estimates(s, t, name, theta_m, theta_m)
        for null in ("n1", "n1b"):
            for B in ("b199", "b039"):
                key = ("graph_null", f"s1.{KAP}.{null}.m.{B}")
                out.tests(s, t, name, key, key)
        out.tests(s, t, name, theta_m, theta_m)
        rows += out.rows
    return rows


# ----------------------------------------------------------------------------
# sim_motifs_diagnostics
# ----------------------------------------------------------------------------

_DATASET_FACTS = ("phi_hat", "F", "Fbar_0", "n_tt", "n_tn", "n_const", "zero_cells", "alpha_low", "alpha_high",
                  "d_kish")
_FOLD_FACTS = ("n_fold_failed", "fold_not_converged", "fold_iterations_max", "fold_heywood_max")


def _share(values, hit) -> dict:
    """x of the n finite values for which ``hit`` holds, with the Clopper-Pearson limits."""
    v = _finite(values)
    return binomial_columns(int(hit(v).sum()), int(v.size))


def _diagnostics(s: _Cell) -> list[dict]:
    """Design and fit facts of a cell (see the module docstring): realised phi_hat and the graphs short of their
    target, k_hat and k*, the ranking in force, the nulls repeated at a longer length, acceptance rates, the
    records of the fits and of the fold fits, the N4+R calibration, zero triangle counts, failures per method and
    the wall time per block."""
    rows: list[dict] = []
    ident = {"arm": s.cell.arm, "cell": s.cell.name}

    def add(quantity: str, item: str = "", **fields) -> None:
        rows.append(ident | {"quantity": quantity, "item": item} | fields)

    data = s.get("dataset", "")
    R = int(len(data))
    for column in _DATASET_FACTS:
        if np.isfinite(_num(data, column)).any():
            add(column, R=R, **_extremes(_num(data, column)))
    if "phi_short" in data.columns:
        add("phi_short", R=R, **_share(_num(data, "phi_short"), lambda v: v == 1))
    for column in ("k_hat", "k_star"):
        ks = _finite(_num(data, column)).astype(int)
        for k in sorted(set(ks.tolist())):
            add(column, str(k), R=R, n=int(ks.size), x=int((ks == k).sum()))
    ranks = _text(data, "ranks")
    for name in sorted(set(ranks) - {""}):
        add("ranks", name, R=R, n=R, x=int((ranks == name).sum()))

    for unit in s.units("graph_null"):
        u, sub = s.parsed[("graph_null", unit)], s.get("graph_null", unit)
        if u["statistic"] != "tri" or u["B"] != design.B_GRAPH:
            continue
        factor = _extremes(_num(sub, "factor"))
        add("null_repeated", unit, R=int(len(sub)), mean=factor["mean"], max=factor["max"],
            **_share(_num(sub, "repeated"), lambda v: v == 1))
        add("accept_rate", unit, R=int(len(sub)), **_extremes(_num(sub, "accept_rate")))

    fits = [(f"n4:{u['score']}.{u['role']}", s.get("n4", unit)) for unit in s.units("n4")
            for u in (s.parsed[("n4", unit)],) if u["statistic"] == "theta" and u["kappa"] == KAPPA]
    if s.has("closure_share", "all"):
        fits.append(("closure:all", s.get("closure_share", "all")))
    for item, sub in fits:
        if not np.isfinite(_num(sub, "fit_iterations")).any():
            continue
        n_rows = int(len(sub))
        add("fit_iterations", item, R=n_rows, **_extremes(_num(sub, "fit_iterations")))
        add("fit_not_converged", item, R=n_rows, **_share(_num(sub, "fit_converged"), lambda v: v == 0))
        for quantity, column in (("heywood", "n_heywood"), ("lower_clip", "n_lower_clip"),
                                 ("pi_clipped", "n_pi_clipped"), ("scaled", "n_scaled")):
            v = _num(sub, column)
            add(quantity, item, R=n_rows, x=int((_finite(v) > 0).sum()), **_extremes(v))
    folds = [(f"label:{unit}", s.get("label", unit)) for unit in s.units("label")
             if unit.endswith(f"{KAP}.theta")]
    if s.has("closure_share", "all"):
        folds.append(("closure:all", s.get("closure_share", "all")))
    for item, sub in folds:
        for column in _FOLD_FACTS:
            v = _num(sub, column)
            if np.isfinite(v).any():
                add(column, item, R=int(len(sub)), x=int((_finite(v) > 0).sum()), total=float(np.nansum(v)),
                    **_extremes(v))

    for unit in s.units("n4r"):
        sub, item = s.get("n4r", unit), f"n4r:{unit}"
        n_rows = int(len(sub))
        c, target, tau = (_num(sub, name) for name in ("c", "target", "pilot_tau"))
        low, high = _num(sub, "pilot_tau_min"), _num(sub, "pilot_tau_max")
        add("n4r_c", item, R=n_rows, **_extremes(c))
        add("n4r_c_at_end", item, R=n_rows, **_share(c, lambda v: (v <= C_MIN) | (v >= C_MAX)))
        add("n4r_evaluations", item, R=n_rows, **_extremes(_num(sub, "n_evaluations")))
        add("n4r_tau_gap", item, R=n_rows, **_extremes(tau - target))
        with np.errstate(divide="ignore", invalid="ignore"):
            add("n4r_tau_ratio", item, R=n_rows, **_extremes(np.where(target > 0, tau / target, np.nan)))
        both = np.isfinite(target) & np.isfinite(low) & np.isfinite(high)
        add("n4r_target_outside_pilots", item, R=n_rows,
            **binomial_columns(int(((target < low) | (target > high))[both].sum()), int(both.sum())))
        add("n4r_floor", item, R=n_rows, **_extremes(_num(sub, "mean_floor")))
        if np.isfinite(_num(sub, "accept_rate")).any():
            add("accept_rate", item, R=n_rows, **_extremes(_num(sub, "accept_rate")))

    for unit in s.units("observed"):
        sub = s.get("observed", unit)
        tri = _num(sub, "tri")
        add("zero_triangles", f"observed:{unit}", R=int(len(sub)), mean=_fmean(tri), **_share(tri, lambda v: v == 0))
    for method, column, units in (("n4", "rep_zero", [u for u in s.units("n4") if u.endswith(".theta")]),
                                  ("n5", "n5_zero", s.units("n5"))):
        for unit in units:
            v = _num(s.get(method, unit), column)
            add("zero_replicates", f"{method}:{unit}", R=int(v.size), mean=_fmean(v), max=_extremes(v)["max"],
                **_share(v, lambda w: w > 0))

    failures: dict = {}
    for (method, unit), sub in s.groups.items():
        if method == "timing":
            continue
        status, reps = _text(sub, "status"), sub["replicate"].to_numpy(dtype=np.int64)
        for row, st, r in zip(_text(sub, "design_row"), status, reps):
            entry = failures.setdefault((method, row), {"n": 0, "all": set(), "by": {}})
            entry["n"] += 1
            entry["all"].add(int(r))
            if st not in (DECIDED, UNTESTABLE):
                entry["by"].setdefault(st, []).append(int(r))
    for (method, row), entry in sorted(failures.items()):
        failed = [r for reps in entry["by"].values() for r in reps]
        add("failures", f"{method}:{row}", R=len(entry["all"]), n=entry["n"], x=len(failed),
            replicates=len(set(failed)))
        for st, reps in sorted(entry["by"].items()):
            add("failure_status", f"{method}:{row}", text=st, R=len(entry["all"]), n=entry["n"], x=len(reps),
                replicates=len(set(reps)))

    seconds: dict = {}
    for unit in s.units("timing"):
        sub = s.get("timing", unit)
        block = s.parsed[("timing", unit)]["block"]
        per = pd.Series(_num(sub, "seconds"), index=sub["replicate"].to_numpy(dtype=np.int64))
        seconds[block] = per if block not in seconds else seconds[block].add(per, fill_value=0.0)
    for block, per in sorted(seconds.items()):
        total = float(np.nansum(per.to_numpy()))
        add("seconds", block, R=R, total=total, hours=total / 3600.0, **_extremes(per.to_numpy()))
    return rows


# ----------------------------------------------------------------------------
# The switch tables (the layouts of sagmb.sim.motifs.rules)
# ----------------------------------------------------------------------------


def _count_row(entry: int, cell_id: str, role: str, candidate: str, R: int, n_failed: int, n_events: int) -> dict:
    """One row of ``sim_motifs_switch_inputs``: every arm-A dataset is testable, so n_decided = R."""
    return {"entry": entry, "cell_id": cell_id, "role": role, "candidate": candidate, "R": int(R),
            "n_decided": int(R), "n_untestable": 0, "n_failed": int(n_failed), "n_events": int(n_events)}


def _switch(S: Mapping[str, _Cell]) -> tuple[list[dict], list[dict], list[dict]]:
    """The rows of the three tables that the rules read: the integer counts per register entry, cell, role and
    statistic; per A4 dataset and statistic the label, the failure flag, k* and the truth with its Monte Carlo
    error and lower limit; per dataset of A1 to A3 and statistic v_s (NaN for a failed jackknife).

    Entry 7: 'excess' (A1) and 'explained' (A4) of the primary analysis (S1, kappa = 10), n_failed = the datasets
    without a finite interval; 'coverage' (A1 to A4): the datasets whose interval at df = floor(D_Kish) - 1 covers
    the truth at the dataset's k*, n_failed = the non-finite intervals, and 'coverage_d1' the same at df = D - 1;
    a cell in which a dataset with a finite interval has no truth has no coverage row.  Entry 8: 's2_decisive',
    the decisive S2 labels on the replicates of the S2 row of A1.  Entry 9: 'vs', n_failed = the non-finite v_s."""
    cells = {s.cell.name: s for s in S.values() if s.cell.arm == "A"}
    counts, a4, vs = [], [], []

    def of(entry) -> list[_Cell]:
        return [cells[c.name] for c, _ in design.rule_rows(entry) if c.name in cells]

    def unit(stat: str, score: str = "s1") -> str:
        return f"primary.{score}.{KAP}.{stat}"

    for s in of(7):                                         # A1: false 'excess'; A4: 'explained'
        role, name = (rules.ROLE_EXCESS, L.EXCESS) if s.cell.null is not None else (rules.ROLE_EXPLAINED, L.EXPLAINED)
        for stat in rules.STATISTICS:
            sub = s.get("label", unit(stat))
            if len(sub):
                decided = _decided(sub)
                counts.append(_count_row(7, s.cell.name, role, stat, len(sub), int((~decided).sum()),
                                         int(np.nansum(_label_event(sub, name)))))
    for role, form in ((rules.ROLE_COVERAGE, "kish"), (rules.ROLE_COVERAGE_D1, "d1")):
        for s in of(design.COVERAGE):
            for stat in rules.STATISTICS:
                if not s.has("label", unit(stat)):
                    continue
                parts = coverage_parts(s, unit(stat))
                finite, covers = parts[form]
                if (finite & ~parts["truth"]).any():
                    continue
                counts.append(_count_row(7, s.cell.name, role, stat, finite.size, int((~finite).sum()),
                                         int(covers.sum())))
    for s in of(8):
        reps = list(design.reps(s.cell, "s2"))
        for stat in rules.STATISTICS:
            sub = s.get("label", unit(stat, "s2"))
            sub = sub[sub["replicate"].isin(reps)]
            if len(sub):
                counts.append(_count_row(8, s.cell.name, rules.ROLE_S2, stat, len(sub), int((~_decided(sub)).sum()),
                                         int(np.nansum(_label_event(sub, DECISIVE)))))
    for s in of(9):
        for stat in rules.STATISTICS:
            sub = s.get("label", unit(stat))
            if not len(sub):
                continue
            v = _num(sub, "v")
            v = np.where(np.isfinite(v), v, np.nan)
            counts.append(_count_row(9, s.cell.name, rules.ROLE_VS, stat, len(sub), int(np.isnan(v).sum()), 0))
            vs += [{"cell_id": s.cell.name, "replicate": int(r), "statistic": stat, "v_s": float(x)}
                   for r, x in zip(sub["replicate"].to_numpy(), v)]

    for s in of(7):
        if s.cell.null is not None:
            continue
        for stat in rules.STATISTICS:                       # the companion table of the A4 labels
            sub = s.get("label", unit(stat))
            tr = s.truth_arrays(sub, "s1", KAPPA, stat)
            decided, lab, ks = _decided(sub), _text(sub, "label"), _num(sub, "k")
            for i, r in enumerate(sub["replicate"].to_numpy()):
                a4.append({"replicate": int(r), "statistic": stat, "label": lab[i] if decided[i] else L.NOT_FINITE,
                           "failed": int(not decided[i]), "k_star": int(ks[i]) if math.isfinite(ks[i]) else None,
                           "truth": tr["truth"][i], "truth_mc_error": tr["mc_error"][i],
                           "truth_lower": tr["lower"][i]})
    a4.sort(key=lambda row: (row["replicate"], row["statistic"]))
    vs.sort(key=lambda row: (row["cell_id"], row["replicate"], row["statistic"]))
    return counts, a4, vs


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------


def frame(name: str, rows: list[dict]) -> pd.DataFrame:
    """The table ``name`` of ``rows`` with its columns in their fixed order; counts are integers, a text column
    without a value is empty."""
    columns = COLUMNS[name]
    unknown = sorted({k for row in rows for k in row} - set(columns))
    if unknown:
        raise ValueError(f"{name} has no columns {unknown}")
    out = pd.DataFrame(rows, columns=columns)
    for c in columns:
        if c in INTEGERS:
            out[c] = pd.to_numeric(out[c], errors="coerce").round().astype("Int64")
        elif c in TEXT:
            col = out[c].astype(object)
            out[c] = col.where(col.notna(), "")
    return out


def records(root, cell) -> Store:
    """The record store of a cell under the output folder ``root`` of the C3 simulation (``<OUT>/sim/motifs``):
    ``root/<arm>/<cell name>.parquet``.  A store adds the component folder itself, so it starts at the parent."""
    root = Path(root)
    if root.name != design.COMPONENT:
        raise ValueError(f"the output root is a folder named {design.COMPONENT!r} (<OUT>/sim/{design.COMPONENT}), "
                         f"not {root}")
    return Store(root.parent, cell.label)


def stored(root, cell) -> int:
    """The number of replicates r < R of a cell that its store holds."""
    done = records(root, cell).done()
    return sum(1 for r in range(cell.R) if r in done)


def incomplete(root, cells=None) -> pd.DataFrame:
    """The cells whose replicates are not complete: ``cell`` (the cell label), ``stored`` (replicates r < R in
    the store) and ``R``.  No record is read."""
    cells = design.cells() if cells is None else list(cells)
    rows = [(c.label, stored(root, c), c.R) for c in cells]
    out = pd.DataFrame([row for row in rows if row[1] != row[2]], columns=["cell", "stored", "R"])
    return out.astype({"stored": np.int64, "R": np.int64})


def has_truths(cell) -> bool:
    """Whether the design gives a cell truths: arm A, and the arm-M cells with per-rep truths."""
    return cell.arm in ("A", "M") and len(design.reps(cell, "truth")) > 0


def _truths(root, cell):
    """The assembled truths of a cell (:func:`has_truths`); None elsewhere."""
    return truth.assemble(root, cell) if has_truths(cell) else None


def needed_truths(s: _Cell) -> dict[tuple, set]:
    """The truths that the records of a cell read: (rep or -1, score, kappa, k, statistic) -> the replicates that
    read it.  Arm A: the truth at the k of every ``label`` row that has a k (any member, score and budget; the
    cross-table reads the truth also where the interval is not finite).  Arm M: for each replicate with a per-rep
    truth, theta and theta_cal with S1 at kappa = 10 and the replicate's k*."""
    cell, need = s.cell, {}
    if not has_truths(cell):
        return need
    if cell.arm == "A":
        for unit in s.units("label"):
            u, sub = s.parsed[("label", unit)], s.get("label", unit)
            for r, k in zip(sub["replicate"].to_numpy(), _num(sub, "k")):
                if math.isfinite(k):
                    need.setdefault((-1, u["score"], u["kappa"], int(k), u["statistic"]), set()).add(int(r))
        return need
    data, reps = s.get("dataset", ""), set(design.reps(cell, "truth"))
    for r, k in zip(data["replicate"].to_numpy(), _num(data, "k_star")):
        if int(r) in reps and math.isfinite(k):
            for stat in THETAS:
                need[(int(r), "s1", KAPPA, int(k), stat)] = {int(r)}
    return need


def truth_gaps(s: _Cell, lacking=None) -> list[dict]:
    """The rows of ``incomplete_truths`` of one cell: per (rep, score, k, statistic) that its records read
    (:func:`needed_truths`; the budgets together) and that has no complete truth with a finite value, the number
    of datasets that read it and what is missing: the text of ``truth.incomplete`` (``lacking``) for a row that
    is not complete, :data:`NO_TRUTH_ROW` for a k without any truth row, :data:`NOT_FINITE_TRUTH` for a complete
    row whose truth has no value.  Rows by replicate, score, k and statistic."""
    notes = {}
    if lacking is not None and len(lacking):
        for row in pd.DataFrame(lacking).to_dict("records"):
            rep = row.get("rep")
            key = (-1 if rep is None or pd.isna(rep) else int(rep), str(row["score"]), float(row["kappa"]),
                   int(row["k"]), str(row["statistic"]))
            notes[key] = str(row.get("missing", "") or NOT_COMPLETE)
    found: dict = {}
    for key, reps in sorted(needed_truths(s).items()):
        row = s.truths.get(key)
        value = None if row is None else row.get("truth")
        if value is not None and not pd.isna(value) and math.isfinite(float(value)):
            continue
        text = NOT_FINITE_TRUTH if row is not None else notes.get(key, NOT_COMPLETE) if key in s.truth_rows \
            else NO_TRUTH_ROW
        rep, score, _, k, statistic = key
        entry = found.setdefault((rep, score, k, statistic), (set(), []))
        entry[0].update(reps)
        if text not in entry[1]:
            entry[1].append(text)
    return [{"cell": s.cell.label, "rep": None if rep < 0 else rep, "score": score, "k": k, "statistic": statistic,
             "datasets": len(reps), "missing": "; ".join(texts)}
            for (rep, score, k, statistic), (reps, texts) in sorted(found.items())]


def _truth_frame(rows: list[dict]) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=TRUTH_COLUMNS)
    for c in ("rep", "k", "datasets"):
        out[c] = pd.to_numeric(out[c], errors="coerce").round().astype("Int64")
    for c in ("cell", "score", "statistic", "missing"):
        out[c] = out[c].astype(object)
    return out


def incomplete_truths(root, cells=None) -> pd.DataFrame:
    """The truths that the records read and that are not complete, without building a table: one row per cell
    (``cell``, the cell label), ``rep`` (the replicate of a per-rep truth of arm M; empty in arm A), ``score``,
    ``k`` and ``statistic``, with ``datasets`` (the datasets that read the truth) and ``missing`` (what it lacks,
    :func:`truth_gaps`).  Only the k values of the records are read.  Cells whose replicates are not complete
    are not listed here (:func:`incomplete`); cells without truths in the design have no row.  Empty when every
    truth that the tables read is complete."""
    cells = design.cells() if cells is None else list(cells)
    left_out = set(incomplete(root, cells)["cell"])
    rows: list[dict] = []
    for c in cells:
        if c.label in left_out or not has_truths(c):
            continue
        parts = list(records(root, c).iter_parts(columns=("replicate", "method", "unit", "status", "k", "k_star")))
        rec = pd.concat(parts, ignore_index=True)
        rec = rec[rec["method"].isin(["label", "dataset"])]
        rows += truth_gaps(_Cell(c, rec, truth.assemble(root, c)), truth.incomplete(root, c))
    return _truth_frame(rows)


def build(root, cells=None) -> dict[str, pd.DataFrame]:
    """Every table of the module from the records and truths under ``root`` (the output folder of the C3
    simulation): table name without extension -> frame, in the order of :data:`TABLES`, then ``incomplete``
    (:func:`incomplete`) and ``incomplete_truths`` (:func:`incomplete_truths`).  ``cells``: the design cells to
    read (default: every cell of the design); a cell whose replicates are not complete is left out of every table
    and listed in ``incomplete``.  Only complete truths are read; the truths that the records of the complete
    cells read and that are not complete are listed in ``incomplete_truths``."""
    cells = design.cells() if cells is None else list(cells)
    short = incomplete(root, cells)
    left_out = set(short["cell"])
    S = {c.label: _Cell(c, records(root, c).read(), _truths(root, c)) for c in cells if c.label not in left_out}

    def per_cell(fn) -> list[dict]:
        return [row for s in S.values() for row in fn(s)]

    counts, a4, vs = _switch(S)
    rows = {SIZE_POWER: per_cell(_size_power), BIAS: per_cell(_bias), PROVENANCE: per_cell(_provenance),
            CLOSURE: per_cell(_closure) + _arm_rows(S), LABELS: per_cell(_labels) + _pooled_coverage(S),
            PAIRED: _paired(S), PSI: _psi(S), DIAGNOSTICS: per_cell(_diagnostics), SWITCH_INPUTS: counts,
            A4_LABELS: a4, VS: vs}
    out = {name: frame(name, rows[name]) for name in TABLES}
    out[INCOMPLETE] = short
    out[INCOMPLETE_TRUTHS] = _truth_frame([row for s in S.values() if has_truths(s.cell)
                                           for row in truth_gaps(s, truth.incomplete(root, s.cell))])
    return out


def write_tables(root, out_dir=None, cells=None, *,
                 built: Mapping[str, pd.DataFrame] | None = None) -> dict[str, Path]:
    """Write every table of :func:`build` that has a row as ``<name>.csv`` under ``out_dir`` (default
    ``common.TABLES``) and return table name -> path.  ``built``: the result of a :func:`build` already made (it
    is then not computed again).  The frames ``incomplete`` and ``incomplete_truths`` are not tables and are not
    written; the outcomes of the rules are written by ``sagmb.sim.motifs.rules``."""
    built = build(root, cells) if built is None else built
    out_dir = Path(common.TABLES if out_dir is None else out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for name in TABLES:
        table = built.get(name)
        if table is not None and len(table):
            written[name] = out_dir / f"{name}.csv"
            table.to_csv(written[name], index=False, lineterminator="\n")
    return written
