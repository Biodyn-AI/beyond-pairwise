"""Summary tables of the C2 simulation study, from the stored replicate records.

:func:`build` reads the record store of every selected design once (part by part, only the columns that a table
needs) and returns the tables as frames; :func:`write_tables` writes them as plain CSV files (a table without a
row with its header only); :func:`incomplete` lists the designs and cells whose replicates are not all stored.  A
table is a function of the stored rows only: no dataset is generated here.  A design or a cell of the global-test
design is summarised from the replicates r < R that its store holds, whatever their number (the column ``R`` of a
row is the number of datasets it read); a design without a stored replicate has no row.

Tables (long form: one row per cell and quantity; integer counts stand next to every rate):

* ``sim_leadlag_core`` and ``sim_leadlag_ofat`` (``sim.leadlag_core``, ``sim.leadlag_ofat``): per design, library
  (two in ofat9), cell (``profile``, ``mechanism``; profile 'pooled' on the row of both profiles of a mechanism,
  empty for M_flat), mode, method, estimand (the quantity of the record: theta_P, theta_S, Delta_half, r_res, the
  legacy score D, the statistic of M13), side, bandwidth ``h``, window ``Lambda``, pair set (screened or all) and
  ``quantity``: ``rejection`` (of the null 0 at 0.05, ``kind`` naming what the rate stands for),
  ``rejection_m11_theta``, ``rejection_m11_rres`` and ``rejection_m12_rres`` (the decisions of M11 and M12, which
  do not test theta = 0), ``non_coverage`` (of the truth by an interval; for theta the oriented truth),
  ``type_s`` and ``type_s_oriented``, ``s_differs``, ``screen_pass_share``, ``landmark_share``, ``bias``,
  ``rmse`` (against s_hat A*), ``bias_true``, ``rmse_true`` (against theta_true), ``smoothing_bias`` and the
  shifts between modes.  Rates are pooled over the pairs of each dataset and carry the Korn-Graubard interval
  (``lo``, ``hi``), the design effect ``deff``, the dataset-bootstrap interval (``boot_lo``, ``boot_hi``) and,
  for a size or a non-coverage, the label.  ``profile_dependent`` with ``diff``, ``diff_lo`` and ``diff_hi``
  follow the profile rule of ``sim.leadlag_core``.  The rejection rows of a test in a null cell hold the deciles
  of its p-values (``p_d10`` ... ``p_d90``).
* ``sim_leadlag_mimic`` (``sim.leadlag_mimic``): the same quantities for the half-sample procedures (each
  reference of M7), M6 and M3, per mechanism x profile cell and for the pools of the rules (``pool``: delay0,
  landmark; ``cell`` holds the cell id), with ``rejection_of_truth`` at levels 0.005 and 0.001,
  ``v_ratio_median`` and the rows of the two-group placebo (mode two-group, pool all).
* ``sim_leadlag_size_formula`` (``leadlag.size_formula`` (i)): predicted against simulated size of M3.
* ``sim_leadlag_m10`` (``sim.leadlag_m10``): per cell, mode, method, window and level the rejection rate with its
  Clopper-Pearson interval (one test per dataset), the coverage of the two intervals, the mean statistics and
  the evaluable share.
* ``sim_leadlag_diagnostics``: the per-dataset diagnostics of every design per mode, failures by status and the
  wall time, in long form.
* ``sim_leadlag_switch_inputs``, ``sim_leadlag_switch_pooled``, ``sim_leadlag_switch_paired``
  (``sim.leadlag_switch_inputs``): the counts that the rules of register entries 4 to 6 read.
* ``sim_leadlag_tier2``: the rows of a Tier 2 design; it has rows only when one is named.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``): ``sim.leadlag_metrics`` (the metrics and the tables);
``sim.leadlag_mc_ci`` with ``shared.mc_interval`` (the dataset is the replicate; Clopper-Pearson for one test per
dataset; for pooled tests the interval at the Korn-Graubard effective size, the design effect and the dataset
bootstrap on the stream ``<cell label>.mcboot.<table>``; the profile difference on
``<design>.mechanism=<m>.mcboot.<table>.profile_diff``; bias as mean +- 1.96 SD / sqrt(datasets) of the dataset
means and RMSE from the interval of the dataset mean squared errors); ``shared.bradley_rule``,
``shared.coverage_rule`` and ``sim.replicate_policy`` (labels in the wording of the row class);
``sim.leadlag_core`` (class X; the profile rule), ``sim.leadlag_ofat``, ``sim.leadlag_mimic``,
``sim.leadlag_m10`` (its metrics and the size claim), ``sim.leadlag_truth`` (which rates are sizes, call rates,
non-coverage and type-S rates); ``sim.leadlag_switch_inputs`` with entries 4 to 6 of ``sim.switch_register``
(the cells of each rule and their counts).

Readings, where the texts are silent:

* Outside a switch table a failure (a status other than 'decided' and 'untestable') is left out of the tests of
  a rate and counted in ``n_failed``; ``n_decided`` counts the datasets with at least one decided test,
  ``n_untestable`` those with neither a test nor a failed test of the row, and the label wording 'at R = <R>'
  prints ``n_decided``.  A row with the status 'untestable' (the method has no test or interval on the run by
  its definition) is neither a test nor a failure: its dataset counts in ``n_untestable``.
* A failed row is counted in ``n_failed`` of the table rows whose row filter it passes, and the filters differ.
  The planned rows of a mode whose full-data run failed have no screen outcome and no ``reported`` flag (in a
  mimic design also no truth columns), so they are failed tests of the rates over the pair set 'all' that need
  neither (in the core layout every rate but those of theta_S and Delta_half; in a mimic design the rejection
  of 0), and of no rate over the screened pair set, of theta_S or Delta_half or, in a mimic design, against a
  truth: there the dataset counts in ``n_untestable``.  A failed block of one method in a run that has its
  curves keeps these columns and is a failed test of every row of the method.  The diagnostics table counts
  every row with a status other than 'decided' by method and status, whatever its columns.
* In the switch tables a failed test is inside ``m`` and outside ``x``: a rule counts (x + n_failed) of m.  A
  dataset whose gene-split full-data run failed gives its delay-0 pairs, by design, as failed tests of the
  delay-0 pool (64, 8 per cell), and its delay-0 pairs with a pulse design TF as failed tests of the landmark
  pool (32, 8 per pulse cell).  A decided pair of a pool without a truth to be judged against (its
  ``not_covered`` is missing) is no test: it is outside ``m`` and counted in ``n_no_truth``.
* The rows of ``sim_leadlag_mimic`` that mirror a cell of register entries 5 and 6 (the non-coverage in the
  gene-split mode over the screened pairs, donor halves, donor-adjusted curves and the reference of the method,
  of the pools and cells of ``sim_leadlag_switch_pooled``) count failed tests as the switch table does, the
  tests of a failed run by design membership included: ``n_failed`` and ``n_untestable`` of such a row are those
  of the switch table, while its rate stays the rate over the decided tests.
* A Bradley label goes to the rejection rows of the null cells (M_ident, M_flat where its rates are sizes, the
  delay-0 links and M_unrel) for theta_P, theta_S, D and the statistic of M13; a coverage label, on the scale of
  the non-coverage, to the non-coverage rows.  Power, call rates, type-S rates and shares carry none.
* M11 (the position of the estimate in the law of surrogates without within-cell coupling) and the decision of
  M12 (0 outside the interval of r_res) have their null in M_unrel only: there the rate carries a Bradley label,
  elsewhere it is a rate under coupling without a label.  The metric of M12 is the non-coverage of the r_res
  truth.
* Type-S rates are formed where a truth of the same window exists: on the theta rows, and for M13 (a one-sided
  'TF leads' call, wrong where the truth of the pair is negative) with the truth joined from the pair's
  ``estimate`` row of the same dataset, mode, library and window.  M1 and M2 have no window and no type-S rate.
* theta_S and Delta_half rows are read for the pairs for which the application reports them; Delta_half is
  judged against its truth only where both truth curves are monotone; the bias of the peak lag is over the pairs
  with s_hat = s_true.
* A pair that is not estimable counts as an event in ``rejection_of_truth``, as it does in the non-coverage.
* A summary rate reads the rows that have a screen outcome and a truth: the planned rows of a mode whose
  full-data run failed are counted in the diagnostics table (failures by status) and in the switch tables, not
  in a pair set of ``sim_leadlag_core``, ``_ofat`` or ``_mimic`` that needs the screen.
* The pooled p-value deciles, medians and quantiles use numpy's linear rule.

Not in this module: the plasmode table, content hashes, decision rows and the outcomes of the rules.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pandas.api.types import union_categoricals

from sagmb import common
from sagmb.sim import intervals, labels, summary
from sagmb.sim import store as records_store
from sagmb.sim.leadlag import design as dsg
from sagmb.sim.leadlag import replicate_core as rc
from sagmb.sim.leadlag import replicate_m10 as r10
from sagmb.sim.leadlag import replicate_mimic as rmm
from sagmb.sim.store import DECIDED, UNTESTABLE, Store

ALPHA = float(common.PRESPECIFIED["shared"]["alpha"])
HOLM = ALPHA / 2.0                                      # sim.leadlag_m10: the Holm level of the power rows
ANTI_BOUND = 0.075                                      # the bound of the size claim of sim.leadlag_m10
COMPONENT = dsg.COMPONENT
TABLES_FOLDER = "tables"

CORE, OFAT, MIMIC, SIZE_FORMULA, M10, DIAGNOSTICS, TIER2, SWITCH_INPUTS, SWITCH_POOLED, SWITCH_PAIRED = (
    f"sim_leadlag_{name}" for name in ("core", "ofat", "mimic", "size_formula", "m10", "diagnostics", "tier2",
                                       "switch_inputs", "switch_pooled", "switch_paired"))
TABLES = (CORE, OFAT, MIMIC, SIZE_FORMULA, M10, DIAGNOSTICS, TIER2, SWITCH_INPUTS, SWITCH_POOLED, SWITCH_PAIRED)
INCOMPLETE = "incomplete"
INCOMPLETE_COLUMNS = ["design", "cell", "label", "stored", "R"]

SCREENED, ALL = "screened", "all"
PAIR_SETS = (SCREENED, ALL)
# values of the column quantity
REJECTION, NON_COVERAGE, TRUTH_REJECTION = "rejection", "non_coverage", "rejection_of_truth"
# M11 and M12 do not test theta = 0: their decisions have quantities of their own, (method, estimand) -> quantity
COUPLING = {("M11", rc.THETA_P): "rejection_m11_theta", ("M11", rc.R_RES): "rejection_m11_rres",
            ("M12", rc.R_RES): "rejection_m12_rres"}
UNCOUPLED = "M_unrel"                                   # the only mechanism without within-cell coupling
TYPE_S, TYPE_S_ORIENTED, S_DIFFERS = "type_s", "type_s_oriented", "s_differs"
SCREEN_SHARE, LANDMARK_SHARE = "screen_pass_share", "landmark_share"
BIAS, RMSE, SMOOTHING, V_RATIO = "bias", "rmse", "smoothing_bias", "v_ratio_median"
EXPECTED_NON_COVERAGE, EXPECTED_SIZE = "non_coverage_expected", "abs_theta_expected"
COVERAGE = {r10.PIGEONHOLE: "coverage_pigeonhole", r10.TARGETBOOT: "coverage_target_bootstrap"}
CELL_MEAN = "_cell_mean"
M10_MEANS = (("mean_T", "T"), ("mean_Theta_TF", "Theta_TF"), ("mean_Theta_decoy", "Theta_decoy"),
             ("mean_truth_T", "truth_T"))
EVALUABLE_SHARE, STATISTIC_SHARE = "evaluable_share", "statistic_share"
# kinds of label
BRADLEY, COVERS = "bradley", "coverage"
NOT_ANTI, ANTI = "not shown to be anti-conservative", "anti-conservative"

NULL_KINDS = {"M_ident": "size against H0_sym", "M_aff": "size against 'no delay'",
              "M_hill02": "size against 'no delay'", "M_hill08": "size against 'no delay'",
              "M_unrel": "size against the common driver"}
POWER, CALL_RATE, SIZE = "power", "call rate", "size"
MIMIC_METHODS = ("M7", "M7c", "M8", "M9", "M6", "M3")
HALF_METHODS = ("M7", "M7c", "M8", "M9")                # the half-sample procedures (reference t at D_Kish - 1)
M10_TESTS = tuple(r10.PERMUTATION) + (r10.UNMATCHED,)   # M10, M10_TF, M10_pair, M10u
DECILES = tuple(range(10, 100, 10))
SWITCH_DECISIONS = {4: "rejection of the global null by M10 at level 0.05",
                    5: "non-coverage of the oriented truth by the M7 95% interval (a pair that is not estimable "
                       "counts)",
                    6: "non-coverage of the oriented truth by the M8 95% interval (a pair that is not estimable "
                       "counts)"}

FACTORS = ("mode", "library", "curves", "method", "halves", "estimand", "side", "h", "Lambda")
CELL = ("pool", "profile", "mechanism")

_COUNTS = ["R", "n_decided", "n_untestable", "n_failed", "n_events", "n_tests"]
_RATE = ["rate", "lo", "hi", "deff", "n_eff", "boot_lo", "boot_hi", "label", "p_calibrated"]
_VALUE = ["n", "n_values", "value", "value_lo", "value_hi"]
_P = [f"p_d{q}" for q in DECILES]
_CORE = (["design", "library", "profile", "mechanism", "mode", "method", "estimand", "side", "h", "Lambda",
          "pair_set", "quantity", "kind", "class"] + _COUNTS + _RATE
         + ["profile_dependent", "diff", "diff_lo", "diff_hi"] + _VALUE + _P)
_MIMIC = (["design", "cell", "pool", "profile", "mechanism", "mode", "curves", "method", "halves", "reference",
           "estimand", "h", "Lambda", "pair_set", "quantity", "level", "kind", "class"] + _COUNTS
          + ["n_not_estimable"] + _RATE + _VALUE + _P)
COLUMNS = {
    CORE: _CORE,
    OFAT: _CORE,
    MIMIC: _MIMIC,
    SIZE_FORMULA: ["design", "mechanism", "profile", "curves", "h", "Lambda", "pred", "n_pred", "n_no_pred"]
    + _COUNTS + ["rate", "lo", "hi", "deff", "n_eff", "boot_lo", "boot_hi", "inside"],
    M10: ["cell", "mode", "method", "Lambda", "level", "quantity", "kind", "class", "R", "n_decided",
          "n_untestable", "n_failed", "n_events", "rate", "lo", "hi", "label", "p_calibrated", "claim", "n", "value",
          "value_lo", "value_hi"] + _P,
    DIAGNOSTICS: ["design", "cell", "mode", "library", "quantity", "item", "R", "n", "x", "mean", "sd", "min",
                  "median", "max", "total", "hours"],
    TIER2: _CORE + [c for c in _MIMIC if c not in _CORE],
    SWITCH_INPUTS: ["entry", "cell_id", "role", "method", "window", "decision", "R", "n_decided", "n_untestable",
                    "n_failed", "n_events", "n_tests", "first_replicate", "last_replicate"],
    SWITCH_POOLED: ["entry", "cell_id", "role", "design", "window", "replicate", "x", "m", "n_not_estimable",
                    "n_failed", "n_no_truth"],
    SWITCH_PAIRED: ["cell", "replicate", "window", "decision", "failed"],
}
INTEGERS = ("R", "n_decided", "n_untestable", "n_failed", "n_events", "n_tests", "n_not_estimable", "n", "n_values",
            "n_pred", "n_no_pred", "x", "m", "n_no_truth", "entry", "replicate", "decision", "failed",
            "first_replicate", "last_replicate", "stored")
TEXT = ("design", "library", "profile", "mechanism", "mode", "method", "estimand", "side", "pair_set", "quantity",
        "kind", "class", "label", "cell", "pool", "curves", "halves", "reference", "claim", "item", "cell_id", "role")
BOOLEANS = ("profile_dependent", "inside")
_TEXT_ONLY = {SWITCH_INPUTS: ("decision",)}             # a column that is text in one table and a count in others


# ----------------------------------------------------------------------------
# Folders and stores
# ----------------------------------------------------------------------------


def default_root() -> Path:
    """The folder of the C2 simulation outputs, ``<OUT>/sim/leadlag``."""
    return common.OUT / "sim" / COMPONENT


def store_root(root) -> Path:
    """The folder that ``store.Store`` takes for the records under ``root``: a store adds the component folder
    itself, so ``root`` is a folder named ``leadlag`` and the stores start at its parent."""
    root = Path(root)
    if root.name != COMPONENT:
        raise ValueError(f"the output root is a folder named {COMPONENT!r} (<OUT>/sim/{COMPONENT}), not {root}")
    return root.parent


def records(root, block: dsg.Block) -> Store:
    """The record store of a design, or of a cell of the global-test design (``design.block``):
    ``root/<design>.parquet`` and ``root/m10/<cell>.parquet`` (``sim.run_rules`` (ii))."""
    return Store(store_root(root), block.label)


def tables_dir(root, out_dir=None) -> Path:
    """The folder of the tables: ``out_dir`` where one is given; else ``common.TABLES`` for the default output
    root and ``<root>/tables`` for any other root, so that a trial in a scratch root never writes into the
    committed tables folder."""
    if out_dir is not None:
        return Path(out_dir)
    root = Path(root)
    return Path(common.TABLES) if root.resolve() == default_root().resolve() else root / TABLES_FOLDER


def stored(root, block: dsg.Block) -> np.ndarray:
    """The replicate indices r < R that the store of a block holds, in increasing order."""
    done = records(root, block).done()
    return np.array(sorted(r for r in done if r < block.R), dtype=np.int64)


def table_of(design) -> str:
    """The table that takes the pair rows of a design: its own in Tier 1, ``sim_leadlag_tier2`` in Tier 2."""
    d = dsg.design(design)
    if d.tier != 1:
        return TIER2
    return {"core": CORE, "ofat": OFAT, "mimic": MIMIC, "fullmimic": MIMIC, "m10": M10}[d.kind]


# ----------------------------------------------------------------------------
# Reading the records
# ----------------------------------------------------------------------------

_TEXT_COLUMNS = frozenset(("method", "unit", "status", "note", "design", "design_row", "mode", "library", "curves",
                           "halves", "mechanism", "profile", "cell", "quantity", "variant", "side", "statistic",
                           "ordering_status"))
_CORE_READ = ("replicate", "method", "status", "decision", "p_value", "estimate", "mode", "library", "mechanism",
              "profile", "pair", "quantity", "window", "bandwidth", "side", "curves", "covers", "screened",
              "primary_set", "landmark", "reported", "truth", "truth_oriented", "truth_sec", "truth_defined",
              "s_differs", "sign_error", "sign_error_oriented", "both_monotone_true", "rates_are_sizes", "seconds")
_MIMIC_PAIR = ("replicate", "method", "status", "decision", "p_value", "estimate", "design_row", "mode", "curves",
               "halves", "quantity", "window", "bandwidth", "pair", "mechanism", "profile", "delay0",
               "rates_are_sizes", "both_monotone_true", "screened", "primary_set", "landmark", "pool_delay0",
               "pool_landmark", "s_differs", "truth", "truth_oriented", "truth_sec", "truth_defined", "sign_error",
               "sign_error_oriented", "estimable", "not_covered", "reject_truth_005", "reject_truth_001",
               "peak_lag", "peak_lag_true", "peak_lag_true_sec", "v_ratio", "theta_expected",
               "not_covered_expected") + tuple(f"{name}_{ref}" for ref in rmm.COMPARATORS
                                               for name in ("decision", "not_covered"))
_MIMIC_ROWS = frozenset(rmm.PAIR_COLUMNS + rmm.RUN_COLUMNS + rmm.TRUTH_COLUMNS + rmm.INFERENCE_COLUMNS
                        + rmm.COMPARATOR_COLUMNS + rmm.PEAK_COLUMNS + rmm.M6_COLUMNS + rmm.M3_COLUMNS
                        + rmm.EXPECTED_COLUMNS + rmm.EXPECTED_TEST_COLUMNS + records_store.CORE + ("note",))
_RENAME = {"quantity": "estimand", "window": "Lambda", "bandwidth": "h"}


def _normal(part: pd.DataFrame) -> pd.DataFrame:
    """A part of a store with its text columns as categories ('' where missing) and every other column as floats
    (NaN where missing; a flag is 0 or 1), whatever the types of the part."""
    out = {}
    for name in part.columns:
        col = part[name]
        if name == "replicate":
            out[name] = col.to_numpy(dtype=np.int64)
        elif name in _TEXT_COLUMNS:
            values = col.astype(object)
            out[name] = pd.Categorical(values.where(values.notna(), ""))
        else:
            if isinstance(col.dtype, pd.CategoricalDtype):
                col = col.astype(object)
            out[name] = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return pd.DataFrame(out, copy=False)


def _stack(parts: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """One frame of normal parts: a column that a part lacks is '' (text) or NaN there; the categories of a text
    column are sorted, so that no order depends on how the replicates were split into parts."""
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame({"replicate": np.zeros(0, dtype=np.int64)})
    names = list(dict.fromkeys(c for p in parts for c in p.columns))
    out = {}
    for name in names:
        if name in _TEXT_COLUMNS:
            out[name] = union_categoricals([p[name].array if name in p.columns else pd.Categorical([""] * len(p))
                                            for p in parts], sort_categories=True)
        elif name == "replicate":
            out[name] = np.concatenate([p[name].to_numpy() for p in parts])
        else:
            out[name] = np.concatenate([p[name].to_numpy() if name in p.columns else np.full(len(p), np.nan)
                                        for p in parts])
    return pd.DataFrame(out, copy=False)


def _parts(st: Store, R: int, columns: Iterable[str] | None) -> Iterator[pd.DataFrame]:
    """The parts of a store in the normal form, with the rows of the replicates r < R."""
    for part in st.iter_parts(columns=columns, categories=True):
        part = part[part["replicate"].to_numpy() < R]
        if len(part):
            yield _normal(part)


def _read_core(st: Store, R: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The pair rows and the other rows (diagnostics, timing) of a design in the core layout."""
    pair, other = [], []
    for part in _parts(st, R, _CORE_READ):
        is_pair = part["pair"].to_numpy() >= 0
        pair.append(part[is_pair].drop(columns=["seconds"], errors="ignore"))
        other.append(part.loc[~is_pair, [c for c in ("replicate", "method", "status", "estimate", "mode", "library",
                                                     "quantity", "seconds") if c in part.columns]])
    return _stack(pair), _stack(other)


def _read_mimic(st: Store, R: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The pair rows and the ``dataset`` rows of a mimic design.  The columns of a ``dataset`` row are the
    columns of the store that no pair row has."""
    names = list(dict.fromkeys(c for path in st.parts() for c in pq.read_schema(path).names))
    extra = [c for c in names if c not in _MIMIC_ROWS and c not in _MIMIC_PAIR and c != "unit"]
    pair, data = [], []
    for part in _parts(st, R, _MIMIC_PAIR + tuple(extra)):
        is_data = (part["method"] == rmm.DATASET).to_numpy()
        pair.append(part.loc[~is_data, [c for c in _MIMIC_PAIR if c in part.columns]])
        data.append(part.loc[is_data, [c for c in ("replicate", "method", "status", "mode") + tuple(extra)
                                       if c in part.columns]])
    return _stack(pair), _stack(data)


def _read_all(st: Store, R: int) -> pd.DataFrame:
    """Every row and column of a small store (a cell of the global-test design)."""
    return _stack(list(_parts(st, R, None)))


# ----------------------------------------------------------------------------
# Small helpers: keys, groups, Monte Carlo intervals, labels
# ----------------------------------------------------------------------------


def _plain(value):
    """A key value as a plain value: a string, or a float (NaN where there is none)."""
    return value if isinstance(value, str) else float(value)


def _tag(*values) -> tuple:
    """A dictionary key of key values: NaN is None, so that two missing values are equal."""
    return tuple(None if isinstance(v, float) and math.isnan(v) else v for v in map(_plain, values))


def _split(keys: Mapping[str, object], n: int) -> Iterator[tuple[dict, np.ndarray]]:
    """The groups of ``n`` rows by key columns: each value of ``keys`` is an array of length n (floats, or a
    categorical with sorted categories) or one constant for every row.  Yields ``(key, positions)`` in the sorted
    order of the key values (NaN last), the positions in increasing order."""
    if n == 0:
        return
    code = np.zeros(n, dtype=np.int64)
    levels: list[tuple[str, np.ndarray]] = []
    for name, col in keys.items():
        if isinstance(col, (str, float, int)):
            continue
        c, u = pd.factorize(col, sort=True, use_na_sentinel=False)
        levels.append((name, np.asarray(u, dtype=object)))
        code = code * len(u) + c
    order = np.argsort(code, kind="stable")
    ordered = code[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], n]):
        g, found = int(ordered[a]), {}
        for name, u in reversed(levels):
            found[name] = u[g % len(u)]
            g //= len(u)
        yield {name: _plain(found[name] if name in found else keys[name]) for name in keys}, order[a:b]


def _tally(rep: np.ndarray, n: int, weights) -> np.ndarray:
    """Per dataset (index 0..n-1) the sum of ``weights`` over the rows of the dataset indices ``rep``."""
    return np.bincount(rep, weights=np.asarray(weights, dtype=float), minlength=n)[:n]


@lru_cache(maxsize=64)
def _resamples(label: str, n: int) -> np.ndarray:
    """The dataset bootstrap of ``summary.bootstrap_interval`` on the stream ``label`` as counts: row b holds how
    often each of the n datasets is in resample b (the same draws: one generator, resample b is
    ``integers(0, n, size=n)``).  Every row of a table that reads the same cell and datasets uses these."""
    B = summary.B_MCBOOT
    idx = common.rng(label).integers(0, n, size=(B, n))
    flat = (idx + n * np.arange(B)[:, None]).ravel()
    return np.bincount(flat, minlength=B * n).reshape(B, n).astype(float)


def _percentiles(stats: np.ndarray) -> tuple[float, float]:
    """The 0.025 and 0.975 quantiles of the resampled statistics; NaN when a resample has none."""
    if not np.all(np.isfinite(stats)):
        return math.nan, math.nan
    lower, upper = np.quantile(stats, [0.025, 0.975])
    return float(lower), float(upper)


def boot_ratio(x, m, label: str) -> tuple[float, float]:
    """The dataset-bootstrap percentile interval of the pooled rate sum x_r / sum m_r (each dataset's tests and
    events together; ``sim.leadlag_mc_ci``)."""
    C = _resamples(label, len(x))
    with np.errstate(divide="ignore", invalid="ignore"):
        return _percentiles((C @ np.asarray(x, dtype=float)) / (C @ np.asarray(m, dtype=float)))


def boot_difference(x1, m1, x2, m2, label: str) -> tuple[float, float]:
    """The dataset-bootstrap percentile interval of the difference of two pooled rates of the same datasets."""
    C = _resamples(label, len(x1))
    a, b, c, d = (C @ np.asarray(v, dtype=float) for v in (x1, m1, x2, m2))
    with np.errstate(divide="ignore", invalid="ignore"):
        return _percentiles(a / b - c / d)


def boot_median(values, rep, n: int, label: str, chunk: int = 256) -> tuple[float, float]:
    """The dataset-bootstrap percentile interval of the median of the values pooled over datasets: ``rep`` is the
    dataset index (0..n-1) of each value; a resample takes every value of a dataset as often as the dataset.
    The median of a resample is numpy's (the mean of the two middle values of an even number)."""
    values, rep = np.asarray(values, dtype=float), np.asarray(rep, dtype=np.int64)
    C = _resamples(label, n)
    order = np.argsort(values, kind="stable")
    v, d = values[order], rep[order]
    stats = np.full(C.shape[0], np.nan)
    for start in range(0, C.shape[0], chunk):
        cum = np.cumsum(C[start:start + chunk][:, d], axis=1)
        total = cum[:, -1]
        some = total > 0
        low = (cum <= np.floor((total - 1) / 2)[:, None]).sum(axis=1)       # 0-based ranks of the middle values
        high = (cum <= np.floor(total / 2)[:, None]).sum(axis=1)
        stats[start:start + chunk][some] = 0.5 * (v[low[some]] + v[high[some]])
    return _percentiles(stats)


def _value(v) -> float:
    return math.nan if v is None else float(v)


def pooled_columns(x, m, failed=None, label: str | None = None) -> dict:
    """The counts and the rate of tests pooled over the pairs of each dataset: ``x`` events among ``m`` decided
    tests per dataset, ``failed`` tests left out.  ``R`` datasets, ``n_decided`` those with a decided test,
    ``n_untestable`` those without a test, ``n_failed``, ``n_events`` and ``n_tests`` summed over datasets; the
    rate with its Korn-Graubard interval (the dataset is the replicate), the design effect N / n_eff and, with
    ``label`` a ``.mcboot`` stream, the dataset-bootstrap interval (``shared.mc_interval``)."""
    x, m = np.asarray(x, dtype=float), np.asarray(m, dtype=float)
    failed = np.zeros(x.shape) if failed is None else np.asarray(failed, dtype=float)
    kg = intervals.korn_graubard(x, m)
    out = {"R": int(x.size), "n_decided": int(np.count_nonzero(m >= 1)),
           "n_untestable": int(np.count_nonzero(m + failed == 0)), "n_failed": int(failed.sum()),
           "n_events": kg.events, "n_tests": kg.n_tests, "rate": _value(kg.rate), "lo": _value(kg.lower),
           "hi": _value(kg.upper), "deff": _value(kg.design_effect), "n_eff": _value(kg.n_eff),
           "boot_lo": math.nan, "boot_hi": math.nan}
    if label is not None and kg.n_tests > 0:
        out["boot_lo"], out["boot_hi"] = boot_ratio(x, m, label)
    return out


def mean_columns(values, root: bool = False) -> dict:
    """``n``, ``value`` and its limits for one value per dataset: mean +- 1.96 SD / sqrt(n); with ``root`` the
    square roots of the mean and of its limits, the lower one floored at 0 (the RMSE from mean squared errors).
    One value gives no limits."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    out = {"n": int(v.size), "value": math.nan, "value_lo": math.nan, "value_hi": math.nan}
    if v.size >= 2:
        out["value"], out["value_lo"], out["value_hi"] = intervals.mean_interval(v)
    elif v.size == 1:
        out["value"] = float(v[0])
    if root:
        for name in ("value", "value_lo", "value_hi"):
            out[name] = math.sqrt(max(out[name], 0.0)) if math.isfinite(out[name]) else math.nan
    return out


@lru_cache(maxsize=None)
def _p_calibrated_at(k: int) -> float:
    return summary.p_calibrated(k)


def p_calibrated(n) -> float:
    """P(a method of true size 0.05 is 'calibrated') at n decided replicates; a pooled rate passes its effective
    size, which is rounded half up to an integer.  NaN without an n."""
    if n is None or not math.isfinite(n):
        return math.nan
    return _p_calibrated_at(int(intervals.round_half_up(n, 1)))


def label_columns(lower: float, upper: float, kind: str, row_class: str, n: int, n_probability=None) -> dict:
    """The label of a rate from its Monte Carlo interval, in the wording of its row class at ``n`` decided
    datasets: the Bradley label of a size (``kind`` 'bradley'), or the label of ``shared.coverage_rule`` read on
    the non-coverage ('coverage'); next to it the probability that a rate of 0.05 is 'calibrated' at
    ``n_probability`` (default ``n``)."""
    if kind == BRADLEY:
        label = summary.bradley_label(lower, upper)
    elif kind == COVERS:
        label = summary.coverage_label(lower, upper, scale="non_coverage")
    else:
        raise ValueError(f"a label is of kind {BRADLEY!r} or {COVERS!r}, not {kind!r}")
    return {"label": summary.class_wording(label, row_class, int(n)),
            "p_calibrated": p_calibrated(n if n_probability is None else n_probability)}


def cell_id(pool: str, profile: str, mechanism: str) -> str:
    """The id of an analysis cell: ``profile=<p>,mechanism=<m>`` (``mechanism=M_flat``; profile 'pooled' for both
    profiles), and for a pool ``pool=delay0``, ``pool=landmark``, ``pool=landmark,profile=sigmoid`` or
    ``pool=all`` (every pair, on the two-group placebo)."""
    if pool == "all":
        return labels.cell_id([("pool", "all")])
    if pool:
        return dsg.pool_id(pool, "" if profile == dsg.POOLED else profile)
    return dsg.cell_id(mechanism, profile)


# ----------------------------------------------------------------------------
# The pair rows of one design in a common layout
# ----------------------------------------------------------------------------


class _Pairs:
    """The pair rows of the stored replicates of one design, core layout or mimic layout, under common names:
    ``estimand`` (the quantity of the record), ``Lambda``, ``h``, ``not_covered``; ``rep`` is the position of a
    row's dataset among the stored replicates ``reps``."""

    def __init__(self, design, reps: np.ndarray, frame: pd.DataFrame) -> None:
        self.design = dsg.design(design)
        self.mimic = self.design.kind in rmm.KINDS
        self.table, self.token = table_of(self.design), dsg.TABLE[self.design.name]
        self.reps, self.n = reps, int(reps.size)
        self.n_first = int(np.count_nonzero(reps < self.design.first))
        f = frame.rename(columns=_RENAME, copy=False)
        if not self.mimic:                              # 'curves' of a core row names the curves of a size formula
            f = f.rename(columns={"curves": "sf_curves"}, copy=False)
            f["not_covered"] = 1.0 - f["covers"].to_numpy() if "covers" in f.columns else np.nan
        self.f = f
        self.size = len(f)
        self.rep = np.searchsorted(reps, f["replicate"].to_numpy())
        self.ok = (f["status"] == DECIDED).to_numpy() if self.size else np.zeros(0, dtype=bool)
        # no test by the definition of the method: neither a test nor a failure
        self.untestable = (f["status"] == UNTESTABLE).to_numpy() if self.size else np.zeros(0, dtype=bool)
        self.failed = ~(self.ok | self.untestable)
        self.primary = self.num("primary_set") == 1
        self.first = self.eq("design_row", rmm.FIRST)
        self.methods = MIMIC_METHODS if self.mimic else dsg.CORE_METHODS
        self.intervals = HALF_METHODS + ("M6",) if self.mimic else ("M6", "M12")
        self.flat_sizes = bool(np.any(self.num("rates_are_sizes")[self.eq("mechanism", dsg.FLAT)] == 1))
        self.sigmoid = self.eq("profile", dsg.PROFILES[0])
        limited = self.isin("estimand", (rc.THETA_S, rc.DELTA_HALF))
        self.shown = ~limited | (self.num("reported") == 1) if not self.mimic else np.ones(self.size, dtype=bool)
        self.placebo = self.eq("mode", dsg.TWO_GROUP)
        self.passes = self._passes()

    # -- columns ------------------------------------------------------------------------------------------------
    def num(self, name: str) -> np.ndarray:
        """A numeric column as floats; NaN in every row where the records have no such column."""
        if name not in self.f.columns:
            return np.full(self.size, np.nan)
        return self.f[name].to_numpy()

    def eq(self, name: str, value: str) -> np.ndarray:
        """Rows whose text column equals ``value`` (a column that the records lack is '' in every row)."""
        if name not in self.f.columns:
            return np.full(self.size, value == "")
        return (self.f[name] == value).to_numpy()

    def isin(self, name: str, values: Iterable[str]) -> np.ndarray:
        if name not in self.f.columns:
            return np.full(self.size, "" in tuple(values))
        return self.f[name].isin(list(values)).to_numpy()

    def key(self, name: str, pos: np.ndarray):
        """A key column at the rows ``pos``: an array, or '' for a text column that the records lack."""
        if name not in self.f.columns:
            return ""
        col = self.f[name]
        return col.array[pos] if isinstance(col.dtype, pd.CategoricalDtype) else col.to_numpy()[pos]

    # -- cells --------------------------------------------------------------------------------------------------
    def _passes(self) -> list[tuple[np.ndarray, dict]]:
        """The ways in which rows are put into cells, as (rows, the key values fixed for them).  Core and
        one-factor designs: each profile x mechanism cell, then both profiles of a mechanism (profile 'pooled').
        Mimic designs: each cell; the delay-0 pool (for M8, whose pairs have a landmark-class TF, the landmark
        pool) and its landmark pairs with a sigmoid design TF; and every pair on the two-group placebo."""
        every = np.ones(self.size, dtype=bool)
        if not self.mimic:
            return [(every, {}), (~self.eq("mechanism", dsg.FLAT), {"profile": dsg.POOLED})]
        delay0 = (self.num("delay0") == 1) & ~self.placebo
        m8 = self.eq("method", "M8")
        pooled = {"profile": dsg.POOLED, "mechanism": ""}
        return [(~self.placebo, {}),
                (delay0 & ~m8, {"pool": "delay0", **pooled}),
                (delay0 & m8, {"pool": "landmark", **pooled}),
                (delay0 & m8 & self.sigmoid, {"pool": "landmark", "profile": dsg.PROFILES[0], "mechanism": ""}),
                (self.placebo, {"pool": "all", "profile": "", "mechanism": ""})]

    def datasets(self, idx: np.ndarray) -> int:
        """The number of datasets of a row group: those of the first-100 rule for its rows, else all."""
        return self.n_first if self.first[idx[0]] else self.n

    def ident(self, key: Mapping, reference: str | None = None) -> dict:
        """The factor columns of a table row from a group key."""
        if reference is None:
            reference = rmm.REFERENCE if self.mimic and key["method"] in HALF_METHODS else ""
        return {"design": self.design.name, "cell": cell_id(key["pool"], key["profile"], key["mechanism"]),
                "reference": reference, **key}

    def mcboot(self, key: Mapping) -> str:
        """The stream of the dataset bootstrap of the cell of a row: ``<cell label>.mcboot.<table>``."""
        return dsg.mcboot_label(self.design.name, cell_id(key["pool"], key["profile"], key["mechanism"]),
                                self.token)

    def row_class(self, key: Mapping, quantity: str = "", reference: str = "") -> str:
        """The class of ``sim.replicate_policy`` of a row: D for the non-coverage of a named or veto cell of
        register entries 5 and 6 (gene-split mode, screened pairs, the reference of the method), else the class
        of the design (X)."""
        d = self.design
        if not (self.mimic and quantity == NON_COVERAGE and key["pair_set"] == SCREENED
                and key["mode"] == dsg.GENE_SPLIT and reference in ("", rmm.REFERENCE)
                and key["curves"] == rmm.ADJUSTED):
            return d.row_class
        pool, profile, mechanism, method = key["pool"], key["profile"], key["mechanism"], key["method"]
        if pool == "all":
            return d.row_class
        if pool:
            cell = cell_id(pool, profile, mechanism)
        elif method == "M8" and profile == dsg.PROFILES[1] and mechanism in dsg.DELAY0:
            cell = dsg.pool_id("landmark", profile, mechanism)
        else:
            cell = dsg.cell_id(mechanism, profile)
        return dsg.row_class(d, key["mode"], method, cell)

    def rule_row(self, key: Mapping, quantity: str = "", reference: str = "") -> dsg.RuleRow | None:
        """The cell of register entries 5 and 6 that a table row mirrors, None for any other row: the
        non-coverage in the gene-split mode over the screened pairs, with donor-adjusted curves and the reference
        of the method, of a named, veto or reported cell of the design (a cell of ``sim_leadlag_switch_pooled``:
        the delay-0 pool and its 8 cells under M7; the landmark pool, its 4 pulse cells and its pairs with a
        sigmoid design TF under M8)."""
        if not (self.mimic and quantity == NON_COVERAGE and key["pair_set"] == SCREENED
                and key["mode"] == dsg.GENE_SPLIT and reference in ("", rmm.REFERENCE)
                and key["curves"] == rmm.ADJUSTED):
            return None
        pool, profile, mechanism, method = key["pool"], key["profile"], key["mechanism"], key["method"]
        if pool == "all":
            return None
        if pool:
            cell = cell_id(pool, profile, mechanism)
        elif method == "M8" and profile == dsg.PROFILES[1] and mechanism in dsg.DELAY0:
            cell = dsg.pool_id("landmark", profile, mechanism)
        else:
            cell = dsg.cell_id(mechanism, profile)
        for row in dsg.rule_rows():
            if row.entry != 4 and (row.design, row.method, row.cell) == (self.design.name, method, cell):
                return row
        return None


def _groups(P: _Pairs, mask: np.ndarray, sets: Sequence[str] = PAIR_SETS,
            override: Mapping | None = None) -> Iterator[tuple[dict, np.ndarray]]:
    """The row groups of a table among the rows ``mask``: for each way of forming cells and each pair set
    (screened: the primary pair set of the records; all), the groups by the factors and the cell.  Yields the
    key (factors, ``pool``, ``profile``, ``mechanism``, ``pair_set``) and the row positions."""
    for in_pass, cells in P.passes:
        chosen = mask & in_pass
        if not chosen.any():
            continue
        fixed = {**cells, **(override or {})}
        for pair_set in sets:
            pos = np.flatnonzero(chosen & P.primary if pair_set == SCREENED else chosen)
            keys = {name: fixed[name] if name in fixed else P.key(name, pos) for name in FACTORS + CELL}
            for key, idx in _split(keys, pos.size):
                key["pair_set"] = pair_set
                yield key, pos[idx]


# ----------------------------------------------------------------------------
# Rates and means of the pair rows
# ----------------------------------------------------------------------------


def _zero_kind(P: _Pairs, key: Mapping) -> tuple[str, str]:
    """What the rejection rate of the null 0 stands for in a cell ('labelled by its truth',
    ``sim.leadlag_metrics``) and the kind of its label: a size against H0_sym (M_ident), against H0_shuf (M_flat
    where its rates are sizes, else a call rate), against 'no delay' (the delay-0 links) or against the common
    driver (M_unrel) carries a Bradley label; the power of the delays and kinetics carries none."""
    if key["estimand"] in (rc.DELTA_HALF, rc.R_RES):
        return f"rejection rate of {key['estimand']} = 0", ""
    pool, mechanism = key["pool"], key["mechanism"]
    if pool == "all":
        if key["curves"] == rmm.UNADJUSTED:
            return "size on the two-group placebo (truth 0)", BRADLEY
        return "rejection rate on the two-group placebo", ""
    if pool:
        return "size against H0_sym and 'no delay' (the delay-0 pairs)", BRADLEY
    if mechanism == dsg.FLAT:
        return ("size against H0_shuf", BRADLEY) if P.flat_sizes else (CALL_RATE, "")
    if mechanism in NULL_KINDS:
        return NULL_KINDS[mechanism], BRADLEY
    return POWER, ""


def _coupling_kind(P: _Pairs, key: Mapping) -> tuple[str, str]:
    """What a decision of M11 or M12 stands for.  M11 places the estimate in the law of surrogates without
    within-cell coupling, and the interval of M12 leaves 0 out when r_res is called nonzero: neither tests
    theta = 0, and their null holds in M_unrel only, the one mechanism without within-cell coupling.  There the
    rate is a size with its Bradley label; in every other cell it is a rate under coupling, without a label."""
    if not key["pool"] and key["mechanism"] == UNCOUPLED:
        return "size against no within-cell coupling (M_unrel)", BRADLEY
    if key["method"] == "M12":
        return "call rate of r_res != 0 (within-cell coupling present)", ""
    return "rejection rate against the common-driver surrogate (within-cell coupling present)", ""


def _coverage_kind(P: _Pairs, key: Mapping) -> tuple[str, str]:
    """What a non-coverage rate stands for and the kind of its label: the label of ``shared.coverage_rule``,
    except for M_flat where its truth curves follow the library law (a call rate, ``sim.leadlag_truth``)."""
    if key["pool"] == "all":
        return "non-coverage of the truth of the two-group placebo", COVERS
    if not key["pool"] and key["mechanism"] == dsg.FLAT and not P.flat_sizes:
        return "call rate (the truth is 0 by convention)", ""
    if key["estimand"] in rc.ORIENTED:
        return "non-coverage of the oriented truth", COVERS
    return "non-coverage of the truth", COVERS


def _rates(P: _Pairs, mask: np.ndarray, event, quantity: str, kind, *, level: float = math.nan,
           reference: str | None = None, sets: Sequence[str] = PAIR_SETS, decided: bool = True,
           deciles: bool = False, blank: Sequence[str] = ()) -> list[dict]:
    """The rows of one rate: per group the events (``event`` = 1) among the tests (the decided rows with a 0/1
    ``event``) of each dataset, pooled.  A row that is neither decided nor 'untestable' is a failed test, left
    out and counted; a row with the status 'untestable' is no test and no failure (a group of such rows alone
    has a row without a rate); with ``decided=False`` the status is not read and a row is a test when it has an
    ``event``.  A row that mirrors a cell of register entries 5 and 6 (``_Pairs.rule_row``) takes its failed
    tests from :func:`pool_counts`, so that ``n_failed`` and ``n_untestable`` are those of the switch table (a
    failed run counts by design membership).  ``kind``: (text, label kind) or a function of the key that gives
    them.  ``deciles``: the deciles of the p-values of the tests, on the rows that carry a Bradley label.  In a
    core or one-factor design the rows of the two profiles of a mechanism and their pooled row carry the profile
    rule of ``sim.leadlag_core``: the difference of the two rates with its dataset-bootstrap interval,
    ``profile_dependent`` true when the interval leaves 0 out, and then no label on the pooled row."""
    event = np.asarray(event, dtype=float)
    tested = np.isfinite(event) & (P.ok if decided else True)
    failed = P.failed if decided else np.zeros(P.size, dtype=bool)
    idle = P.untestable if decided else np.zeros(P.size, dtype=bool)
    hit = tested & (event == 1)
    lost = tested & (P.num("estimable") == 0) if P.mimic else None
    p_value = P.num("p_value") if deciles else None
    rows: list[dict] = []
    tags: list[tuple] = []
    contrasts: dict[tuple, dict] = {}
    for key, idx in _groups(P, mask & (tested | failed | idle), sets):
        n, r = P.datasets(idx), P.rep[idx]
        tags.append(_tag(*(key[k] for k in FACTORS), key["mechanism"], key["pair_set"]))
        x, m, f = _tally(r, n, hit[idx]), _tally(r, n, tested[idx]), _tally(r, n, failed[idx])
        text, label_kind = kind(P, key) if callable(kind) else kind
        row = P.ident(key, reference)
        row_class = P.row_class(key, quantity, row["reference"])
        rule = P.rule_row(key, quantity, row["reference"])
        if rule is not None:                            # a cell of entry 5 or 6: failures as the switch table
            f = pool_counts(P, rule, key["Lambda"])["n_failed"]
        row |= {"quantity": quantity, "level": level, "kind": text, "class": row_class}
        row |= pooled_columns(x, m, f, P.mcboot(key))
        if lost is not None:
            row["n_not_estimable"] = int(np.count_nonzero(lost[idx]))
        if label_kind:
            row |= label_columns(row["lo"], row["hi"], label_kind, row_class, row["n_decided"], row["n_eff"])
        if deciles and label_kind == BRADLEY:
            p = p_value[idx][tested[idx]]
            p = p[np.isfinite(p)]
            if p.size:
                row |= dict(zip(_P, np.quantile(p, np.asarray(DECILES) / 100.0).tolist()))
        if not P.mimic and key["profile"] == dsg.POOLED:
            first = P.sigmoid[idx]
            x1, m1 = _tally(r, n, hit[idx] & first), _tally(r, n, tested[idx] & first)
            contrast = profile_contrast(x1, m1, x - x1, m - m1,
                                        dsg.contrast_label(P.design.name, key["mechanism"], P.token))
            contrasts[tags[-1]] = contrast
            if contrast["profile_dependent"] is not False and label_kind:
                row["label"], row["p_calibrated"] = "", math.nan
        for name in blank:
            row[name] = math.nan
        rows.append(row)
    for row, tag in zip(rows, tags):
        if row["profile"]:                              # the two profile rows and the pooled row of a mechanism
            row |= contrasts.get(tag, {})
    return rows


def profile_contrast(x1, m1, x2, m2, label: str) -> dict:
    """The profile rule of ``sim.leadlag_core``: ``diff`` = the pooled rate of the first profile minus that of
    the second, its dataset-bootstrap 95% interval (``diff_lo``, ``diff_hi``; stream ``label``) and
    ``profile_dependent``: True when the interval leaves 0 out, False when it holds 0, None without an interval
    (a profile without a test, in the data or in a resample)."""
    N1, N2 = float(np.sum(m1)), float(np.sum(m2))
    out = {"diff": math.nan, "diff_lo": math.nan, "diff_hi": math.nan, "profile_dependent": None}
    if N1 > 0 and N2 > 0:
        out["diff"] = float(np.sum(x1)) / N1 - float(np.sum(x2)) / N2
        out["diff_lo"], out["diff_hi"] = boot_difference(x1, m1, x2, m2, label)
        if math.isfinite(out["diff_lo"]):
            out["profile_dependent"] = bool(out["diff_lo"] > 0 or out["diff_hi"] < 0)
    return out


def _means(P: _Pairs, mask: np.ndarray, values, quantity: str, kind: str, *, root: bool = False,
           sets: Sequence[str] = PAIR_SETS, override: Mapping | None = None) -> list[dict]:
    """The rows of a mean of a value of the pairs: per group the mean over the pairs of each dataset (of the
    squares with ``root``), then the mean over datasets with mean +- 1.96 SD / sqrt(datasets) (``root``: its
    square roots, the RMSE).  ``n`` datasets with a value, ``n_values`` values."""
    values = np.asarray(values, dtype=float)
    rows = []
    for key, idx in _groups(P, mask & np.isfinite(values), sets, override):
        n, r = P.datasets(idx), P.rep[idx]
        v = values[idx] ** 2 if root else values[idx]
        total, count = _tally(r, n, v), _tally(r, n, np.ones(idx.size))
        row = P.ident(key) | {"quantity": quantity, "level": math.nan, "kind": kind, "class": P.row_class(key),
                              "R": n, "n_values": int(idx.size)}
        rows.append(row | mean_columns(total[count > 0] / count[count > 0], root))
    return rows


def _rejection(P: _Pairs) -> list[dict]:
    """``rejection``: the rejection rate of the null 0 at 0.05 by every test and interval of theta (an interval
    rejects when it leaves 0 out); in a mimic design also under each comparator reference of M7.  The decisions
    of M11 and M12 are not tests of theta = 0 and stand under ``rejection_m11_theta``, ``rejection_m11_rres``
    and ``rejection_m12_rres`` (:func:`_coupling_kind`)."""
    decision = P.num("decision")
    tests = P.isin("method", [m for m in P.methods if m not in ("M11", "M12")]) & P.shown
    rows = _rates(P, tests, decision, REJECTION, _zero_kind, level=ALPHA, deciles=True)
    for (method, estimand), quantity in COUPLING.items():
        rows += _rates(P, P.eq("method", method) & P.eq("estimand", estimand), decision, quantity, _coupling_kind,
                       level=ALPHA, deciles=True)
    if P.mimic:
        for ref in rmm.COMPARATORS:
            rows += _rates(P, P.eq("method", "M7"), P.num(f"decision_{ref}"), REJECTION, _zero_kind, level=ALPHA,
                           reference=ref)
    return rows


def _judged(P: _Pairs) -> np.ndarray:
    """Rows whose value is judged against a truth: the truth is defined, the application reports the quantity
    for the pair, and for Delta_half both truth curves are monotone."""
    return ((P.num("truth_defined") == 1) & P.shown
            & ~(P.eq("estimand", rc.DELTA_HALF) & (P.num("both_monotone_true") != 1)))


def _non_coverage(P: _Pairs) -> list[dict]:
    """``non_coverage``: the share of intervals that do not hold their truth (for theta the oriented truth
    s_hat A*; a pair that is not estimable is not covered), M6 and M12 in the core layout, M7 (each reference),
    M7c, M8, M9 and M6 in a mimic design."""
    judged = _judged(P)
    rows = _rates(P, P.isin("method", P.intervals) & judged, P.num("not_covered"), NON_COVERAGE, _coverage_kind,
                  level=ALPHA)
    if P.mimic:
        for ref in rmm.COMPARATORS:
            rows += _rates(P, P.eq("method", "M7") & judged, P.num(f"not_covered_{ref}"), NON_COVERAGE,
                           _coverage_kind, level=ALPHA, reference=ref)
    return rows


def _truth_rejection(P: _Pairs) -> list[dict]:
    """``rejection_of_truth`` (mimic designs): the rejection rate of the null theta = the oriented truth by the
    half-sample procedures at levels 0.005 and 0.001; a pair that is not estimable counts as an event, as it
    does at 0.05, where the rate is the non-coverage."""
    judged = P.isin("method", HALF_METHODS) & _judged(P)
    lost = P.num("estimable") == 0
    rows = []
    for token, level in rmm.LEVELS.items():
        if level < ALPHA:
            event = np.where(lost, 1.0, P.num(f"reject_truth_{token}"))
            rows += _rates(P, judged, event, TRUTH_REJECTION, ("rejection rate of the oriented truth", ""),
                           level=level)
    return rows


def _call_errors(P: _Pairs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The type-S outcome of the M13 rows, which carry no truth: ``(rows, error, error_oriented)``.  The
    one-sided test of M13 calls 'TF leads', so its call is wrong where theta_true of the pair is negative (and,
    for the oriented measure, where s_hat A* is).  The truth of a pair is taken from its ``estimate`` row of
    theta_P of the same dataset, mode, library and window (h = 0.05).  NaN where that truth is 0 or missing."""
    error, oriented = np.full(P.size, np.nan), np.full(P.size, np.nan)
    m13 = P.eq("method", "M13")
    source = P.eq("method", rc.ESTIMATE) & P.eq("estimand", rc.THETA_P)
    if P.mimic or not m13.any() or not source.any():
        return m13, error, oriented
    on = ["rep", "mode", "library", "pair", "Lambda"]

    def table(rows: np.ndarray, **more) -> pd.DataFrame:
        pos = np.flatnonzero(rows)
        out = pd.DataFrame({"rep": P.rep[pos], "pair": P.num("pair")[pos], "Lambda": P.num("Lambda")[pos], **{
            k: v[pos] for k, v in more.items()}})
        for name in ("mode", "library"):
            out[name] = np.asarray(P.key(name, pos), dtype=object)
        return out

    found = table(m13).merge(table(source, truth=P.num("truth"), oriented=P.num("truth_oriented")), on=on,
                             how="left", validate="many_to_one")
    for target, name in ((error, "truth"), (oriented, "oriented")):
        value = found[name].to_numpy()
        target[m13] = np.where(np.isfinite(value) & (value != 0), value < 0, np.nan)
    return m13, error, oriented


def _type_s(P: _Pairs) -> list[dict]:
    """``type_s`` and ``type_s_oriented``: among the rejections of theta = 0, the share whose estimate has the
    other sign than theta_true, and than s_hat A*.  A pair with a truth of exactly 0 has no outcome; ``n_tests``
    is the number of rejections with one.  Rows: the tests and intervals of theta_P and theta_S (not M11, whose
    rejections are not rejections of theta = 0), and M13 with the truth of the pair joined
    (:func:`_call_errors`).  M1 and M2 have no window, so no truth of the same window: no type-S rate."""
    m13, call, call_oriented = _call_errors(P)
    theta = P.isin("method", [m for m in P.methods if m not in ("M11", "M12")]) & P.isin("estimand", rc.ORIENTED)
    base = (theta | m13) & P.shown & P.ok & (P.num("decision") == 1)
    rows = []
    for quantity, column, joined, text in (
            (TYPE_S, "sign_error", call, "type-S rate against theta_true"),
            (TYPE_S_ORIENTED, "sign_error_oriented", call_oriented, "type-S rate against s_hat A*")):
        rows += _rates(P, base, np.where(m13, joined, P.num(column)), quantity, (text, ""), level=ALPHA,
                       decided=False)
    return rows


def _point_rows(P: _Pairs) -> np.ndarray:
    """The theta_P rows that carry the point estimate and the orientation of a pair: the ``estimate`` rows of
    the core layout, the M7 rows of a mimic design (not on the placebo)."""
    if P.mimic:
        return P.eq("method", "M7") & ~P.placebo
    return P.eq("method", rc.ESTIMATE) & P.eq("estimand", rc.THETA_P)


def _orientation(P: _Pairs) -> list[dict]:
    """``s_differs`` (the share of pairs with s_hat != s_true, per window), ``screen_pass_share`` and
    ``landmark_share`` (the share of the focal pairs that pass the screen, and whose TF has a landmark-class
    curve; one value per pair, so no window and no pair set)."""
    base = _point_rows(P)
    rows = _rates(P, base, P.num("s_differs"), S_DIFFERS, ("share of pairs with s_hat != s_true", ""),
                  decided=False)
    one = base & (P.num("Lambda") == dsg.LAMBDA_DEFAULT)
    for quantity, column, text in ((SCREEN_SHARE, "screened", "share of the focal pairs that pass the screen"),
                                   (LANDMARK_SHARE, "landmark", "share of the focal TFs of landmark class")):
        rows += _rates(P, one, P.num(column), quantity, (text, ""), sets=(ALL,), decided=False, blank=("Lambda",))
    return rows


def _error_rows(P: _Pairs, mask: np.ndarray, error: np.ndarray, suffix: str, against: str,
                override: Mapping | None = None) -> list[dict]:
    return (_means(P, mask, error, BIAS + suffix, f"bias against {against}", override=override)
            + _means(P, mask, error, RMSE + suffix, f"RMSE against {against}", root=True, override=override))


def _errors(P: _Pairs) -> list[dict]:
    """``bias`` and ``rmse`` of the estimates against the primary truth (theta_hat and theta_S against s_hat A*;
    ``bias_true`` and ``rmse_true`` against theta_true = s_true A*), and ``smoothing_bias``, the primary minus
    the secondary truth.  The dataset is the replicate: the mean over the pairs of a dataset first."""
    estimate, truth, oriented = P.num("estimate"), P.num("truth"), P.num("truth_oriented")
    same = P.num("s_differs") == 0
    base = P.isin("method", ("M7", "M8", "M9")) & ~P.placebo if P.mimic else P.eq("method", rc.ESTIMATE)
    judged = base & _judged(P)
    defined = judged & P.ok & ~(P.eq("estimand", rc.PEAK_LAG) & ~same)
    rows = _error_rows(P, defined, estimate - oriented, "", "the primary truth (theta: s_hat A*)")
    rows += _error_rows(P, defined & P.isin("estimand", rc.ORIENTED), estimate - truth, "_true",
                        "theta_true = s_true A*")
    smoothing = "primary minus secondary truth"
    rows += _means(P, judged, truth - P.num("truth_sec"), SMOOTHING, smoothing)
    if P.mimic:                                         # the peak lag is a set of columns of the M7 rows
        m7, lag = P.eq("method", "M7") & ~P.placebo, {"estimand": rc.PEAK_LAG}
        peak, peak_true = P.num("peak_lag"), P.num("peak_lag_true")
        rows += _error_rows(P, m7 & P.ok & same, peak - peak_true, "", "the primary truth", lag)
        rows += _means(P, m7, peak_true - P.num("peak_lag_true_sec"), SMOOTHING, smoothing, override=lag)
    return rows


def _shifts(P: _Pairs) -> list[dict]:
    """``shift_<a>_to_<b>``: the mean shift of theta_hat from mode a to mode b (oracle to gene-split, gene-split
    to in-sample), each mode with its own orientation: the pairs are joined on dataset, pair, window and
    library; the dataset is the replicate.  Screened: the pairs of the primary pair set in both modes."""
    method = "M7" if P.mimic else rc.ESTIMATE
    base = _point_rows(P) & P.ok & np.isfinite(P.num("estimate"))
    if not base.any():
        return []
    pos = np.flatnonzero(base)
    cols = pd.DataFrame({"rep": P.rep[pos], "pair": P.num("pair")[pos], "Lambda": P.num("Lambda")[pos],
                         "estimate": P.num("estimate")[pos], "primary": P.primary[pos]})
    for name in ("mode", "library", "mechanism", "profile"):
        col = P.key(name, pos)
        cols[name] = col if isinstance(col, str) else np.asarray(col, dtype=object)
    rows = []
    for a, b in ((dsg.ORACLE, dsg.GENE_SPLIT), (dsg.GENE_SPLIT, dsg.IN_SAMPLE)):
        j = cols[cols["mode"] == a].merge(cols[cols["mode"] == b], on=["rep", "pair", "Lambda", "library"],
                                          suffixes=("_a", "_b"))
        if not len(j):
            continue
        shift = (j["estimate_b"] - j["estimate_a"]).to_numpy()
        both, rep = (j["primary_a"] & j["primary_b"]).to_numpy(), j["rep"].to_numpy()
        mechanism = pd.Categorical(j["mechanism_a"], categories=sorted(set(j["mechanism_a"])))
        profile = pd.Categorical(j["profile_a"], categories=sorted(set(j["profile_a"])))
        delay0 = np.isin(j["mechanism_a"].to_numpy(), dsg.DELAY0)
        passes = [(np.ones(len(j), dtype=bool), {})]
        if P.mimic:
            passes.append((delay0, {"pool": "delay0", "profile": dsg.POOLED, "mechanism": ""}))
        else:
            passes.append(((j["mechanism_a"] != dsg.FLAT).to_numpy(), {"profile": dsg.POOLED}))
        fixed = {"mode": b, "curves": rmm.ADJUSTED if P.mimic else "", "method": method,
                 "halves": "donor" if P.mimic else "", "estimand": rc.THETA_P, "side": "", "h": float(dsg.H)}
        quantity = f"shift_{a}_to_{b}".replace("-", "_")
        for in_pass, cells in passes:
            for pair_set in PAIR_SETS:
                at = np.flatnonzero(in_pass & both if pair_set == SCREENED else in_pass)
                keys = {"library": j["library"].iloc[0] if j["library"].nunique() == 1
                        else pd.Categorical(j["library"], categories=sorted(set(j["library"])))[at],
                        "Lambda": j["Lambda"].to_numpy()[at], "pool": cells.get("pool", ""),
                        "profile": cells.get("profile", profile[at]),
                        "mechanism": cells.get("mechanism", mechanism[at])}
                for key, idx in _split(keys, at.size):
                    key = {**fixed, **key, "pair_set": pair_set}
                    r = rep[at[idx]]
                    total, count = _tally(r, P.n, shift[at[idx]]), _tally(r, P.n, np.ones(idx.size))
                    row = P.ident(key) | {"quantity": quantity, "level": math.nan,
                                          "kind": f"mean shift of theta_hat from {a} to {b}",
                                          "class": P.row_class(key), "R": P.n, "n_values": int(idx.size)}
                    rows.append(row | mean_columns(total[count > 0] / count[count > 0]))
    return rows


def _variance_ratio(P: _Pairs) -> list[dict]:
    """``v_ratio_median`` (mimic designs): the median over pairs and datasets of V_M7 / V_M6 of a pair, with its
    dataset-bootstrap percentile interval."""
    ratio = P.num("v_ratio")
    rows = []
    for key, idx in _groups(P, P.eq("method", "M6") & P.ok & np.isfinite(ratio)):
        n, r = P.datasets(idx), P.rep[idx]
        lower, upper = boot_median(ratio[idx], r, n, P.mcboot(key))
        rows.append(P.ident(key) | {"quantity": V_RATIO, "level": math.nan, "kind": "median V_M7 / V_M6",
                                    "class": P.row_class(key), "R": n, "n": int(np.unique(r).size),
                                    "n_values": int(idx.size), "value": float(np.median(ratio[idx])),
                                    "value_lo": lower, "value_hi": upper})
    return rows


def _expected(P: _Pairs) -> list[dict]:
    """The rows of the two-group placebo against the application's theta_expected (mimic designs):
    ``non_coverage_expected``, the share of M7 (M7c) intervals that do not hold theta_expected, and
    ``abs_theta_expected``, the mean of its absolute value."""
    half = P.placebo & P.isin("method", ("M7", "M7c"))
    rows = _rates(P, half, P.num("not_covered_expected"), EXPECTED_NON_COVERAGE,
                  ("non-coverage of theta_expected on the two-group placebo", COVERS), level=ALPHA)
    return rows + _means(P, half, np.abs(P.num("theta_expected")), EXPECTED_SIZE,
                         "mean absolute theta_expected on the two-group placebo")


def pair_rows(P: _Pairs) -> list[dict]:
    """The rows of the table of a design in the core or the mimic layout, with the columns of that table."""
    rows = _rejection(P) + _non_coverage(P)
    if P.mimic:
        rows += _truth_rejection(P)
    rows += _type_s(P) + _orientation(P) + _errors(P) + _shifts(P)
    if P.mimic:
        rows += _variance_ratio(P) + _expected(P)
    keep = set(COLUMNS[P.table])
    return [{k: v for k, v in row.items() if k in keep} for row in rows]


# ----------------------------------------------------------------------------
# The size formula (core, oracle mode)
# ----------------------------------------------------------------------------


def size_formula_rows(P: _Pairs) -> list[dict]:
    """``sim_leadlag_size_formula`` (``leadlag.size_formula`` (i)): per comparison (mechanism, profile, curves,
    h, Lambda) ``pred``, the mean predicted size of M3 over the pairs and replicates of the cell that have one
    (``n_pred``; ``n_no_pred`` pairs without), next to the simulated rejection rate of M3 in the oracle mode
    over the same pair set (the primary one) with its Monte Carlo interval, and ``inside``: whether ``pred``
    lies in [``lo``, ``hi``]."""
    oracle = P.eq("mode", dsg.ORACLE) & P.primary
    decision, estimate = P.num("decision"), P.num("estimate")

    def keys(pos: np.ndarray, *more: str) -> dict:
        return {name: P.key(name, pos) for name in ("mechanism", "profile", "h", "Lambda") + more}

    simulated = {}
    pos = np.flatnonzero(oracle & P.eq("method", "M3") & P.eq("estimand", rc.THETA_P))
    for key, idx in _split(keys(pos), pos.size):
        at = pos[idx]
        tested = P.ok[at] & np.isfinite(decision[at])
        simulated[_tag(*key.values())] = tuple(_tally(P.rep[at], P.n, w)
                                               for w in (tested & (decision[at] == 1), tested, ~P.ok[at]))
    rows = []
    pos = np.flatnonzero(oracle & P.eq("method", rc.SIZE_FORMULA))
    for key, idx in _split(keys(pos, "sf_curves"), pos.size):
        at = pos[idx]
        has = P.ok[at] & np.isfinite(estimate[at])
        row = {"design": P.design.name, "mechanism": key["mechanism"], "profile": key["profile"],
               "curves": key["sf_curves"], "h": key["h"], "Lambda": key["Lambda"],
               "pred": float(estimate[at][has].mean()) if has.any() else math.nan,
               "n_pred": int(has.sum()), "n_no_pred": int((~has).sum()), "inside": None}
        found = simulated.get(_tag(key["mechanism"], key["profile"], key["h"], key["Lambda"]))
        if found is not None:
            label = dsg.mcboot_label(P.design.name, dsg.cell_id(key["mechanism"], key["profile"]),
                                     SIZE_FORMULA.removeprefix("sim_leadlag_"))
            row |= {k: v for k, v in pooled_columns(*found, label).items() if k in COLUMNS[SIZE_FORMULA]}
            if math.isfinite(row["pred"]) and math.isfinite(row["lo"]):
                row["inside"] = bool(row["lo"] <= row["pred"] <= row["hi"])
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# The global-test design
# ----------------------------------------------------------------------------


def single_columns(replicate, status, event) -> dict:
    """The counts and the rate of one test per dataset (``summary.counts``, ``summary.rate_interval``): a
    failure is left out of the rate and counted; the Clopper-Pearson interval."""
    frame = pd.DataFrame({"replicate": np.asarray(replicate), "status": np.asarray(status, dtype=object),
                          "_event": np.asarray(event, dtype=float)})
    c = summary.counts(frame, by=[], decisions={"event": "_event"}).iloc[0]
    rate = summary.rate_interval(c["n_events"], c["n_decided"], c["n_failed"])
    return {**{k: int(c[k]) for k in ("R", "n_decided", "n_untestable", "n_failed", "n_events")},
            "rate": rate.rate, "lo": rate.lower, "hi": rate.upper}


def m10_rows(cell: dsg.M10Cell, f: pd.DataFrame) -> list[dict]:
    """The rows of ``sim_leadlag_m10`` of one cell from its records (``sim.leadlag_m10``): per mode and window

    * ``rejection`` of each test (M10, M10_TF, M10_pair, M10u) at level 0.05 (the stored decision) and at
      0.025 (from the stored p-value): a size in a null cell, with its Bradley label at 0.05, the size claim
      ('not shown to be anti-conservative' when the lower limit is <= 0.075) and the deciles of the p-values; a
      power in an alternative cell;
    * ``coverage_pigeonhole`` and ``coverage_target_bootstrap``: the coverage of each dataset's DiD truth by the
      interval of M10 (a decided interval without a truth is not counted), with the label of
      ``shared.coverage_rule``; ``..._cell_mean``: the coverage of the mean truth over the cell's datasets
      (``value``);
    * ``mean_T``, ``mean_Theta_TF``, ``mean_Theta_decoy``, ``mean_truth_T``, ``evaluable_share`` (screened
      pairs / pairs of the graph) and ``statistic_share`` (pairs in the statistic / pairs): means over datasets
      with mean +- 1.96 SD / sqrt(n)."""
    rows: list[dict] = []
    method, mode, window = f["method"], f["mode"], f["window"].to_numpy()
    status = f["status"].astype(object).to_numpy()
    decided = status == DECIDED

    def num(name: str) -> np.ndarray:
        return f[name].to_numpy() if name in f.columns else np.full(len(f), np.nan)

    kind = SIZE if cell.null else POWER
    for mode_name in (m for m in r10.MODES if (mode == m).any()):
        row_class = dsg.row_class(r10.DESIGN, mode_name)
        for lam in r10.WINDOWS:
            at = (mode == mode_name).to_numpy() & (window == lam)
            base = {"cell": cell.key_name, "mode": mode_name, "Lambda": lam, "class": row_class}
            for name in M10_TESTS:
                sub = np.flatnonzero(at & (method == name).to_numpy())
                if not sub.size:
                    continue
                p = num("p_value")[sub]
                for level, event in ((ALPHA, num("decision")[sub]),
                                     (HOLM, np.where(np.isfinite(p), p <= HOLM, np.nan))):
                    row = base | {"method": name, "level": level, "quantity": REJECTION, "kind": kind}
                    row |= single_columns(f["replicate"].to_numpy()[sub], status[sub], event)
                    if cell.null and level == ALPHA:
                        n = row["n_decided"] - row["n_failed"]
                        row |= label_columns(row["lo"], row["hi"], BRADLEY, row_class, n)
                        if math.isfinite(row["lo"]):
                            row["claim"] = NOT_ANTI if row["lo"] <= ANTI_BOUND else ANTI
                        finite = p[decided[sub] & np.isfinite(p)]
                        if finite.size:
                            row |= dict(zip(_P, np.quantile(finite, np.asarray(DECILES) / 100.0).tolist()))
                    rows.append(row)
            m10 = np.flatnonzero(at & (method == "M10").to_numpy())
            truth = num("truth_T")[m10]
            truth = truth[np.isfinite(truth)]
            centre = float(truth.mean()) if truth.size else math.nan
            base = base | {"method": "M10", "level": math.nan}
            for name, quantity in COVERAGE.items():
                sub = np.flatnonzero(at & (method == name).to_numpy())
                if not sub.size:
                    continue
                lower, upper, ok = num("lower")[sub], num("upper")[sub], decided[sub]
                with np.errstate(invalid="ignore"):
                    mean_covered = np.where(np.isfinite(lower) & np.isfinite(upper) & math.isfinite(centre),
                                            (lower <= centre) & (centre <= upper), np.nan)
                for suffix, event, value in (("", num("covers")[sub], math.nan), (CELL_MEAN, mean_covered, centre)):
                    state = np.where(ok & ~np.isfinite(event), UNTESTABLE, status[sub])
                    row = base | {"quantity": quantity + suffix, "kind": "coverage of the DiD truth"
                                  + (" (mean over the cell's datasets)" if suffix else " of each dataset")}
                    row |= single_columns(f["replicate"].to_numpy()[sub], state, event)
                    n = row["n_decided"] - row["n_failed"]
                    row |= {"label": summary.class_wording(summary.coverage_label(row["lo"], row["hi"]), row_class,
                                                           n), "p_calibrated": p_calibrated(n), "value": value}
                    rows.append(row)
            if not m10.size:
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                shares = ((EVALUABLE_SHARE, num("n_screened")[m10] / num("n_pairs")[m10]),
                          (STATISTIC_SHARE, num("J")[m10] / num("n_pairs")[m10]))
            for quantity, values in tuple((q, num(c)[m10]) for q, c in M10_MEANS) + shares:
                rows.append(base | {"quantity": quantity, "kind": "mean over datasets", "R": int(m10.size)}
                            | mean_columns(values))
    return rows


# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------


def _summary(base: Mapping, quantity: str, item: str, values, R: int) -> dict:
    """One row of the diagnostics table: a value per dataset summarised over the datasets that have one."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    row = {**base, "quantity": quantity, "item": item, "R": int(R), "n": int(v.size)}
    if v.size:
        row |= {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else math.nan,
                "min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}
    if quantity in ("seconds", "wall_seconds"):
        row |= {"total": float(v.sum()), "hours": float(v.sum()) / 3600.0}
    return row


def _long_rows(base: Mapping, long: pd.DataFrame, R: int) -> list[dict]:
    """The diagnostics rows of a long frame (``mode``, ``library``, ``quantity``, ``item``, ``value``): one row
    per quantity, in sorted order."""
    rows = []
    if not len(long):
        return rows
    for (mode, library, quantity, item), g in long.groupby(["mode", "library", "quantity", "item"], sort=True):
        rows.append(_summary({**base, "mode": mode, "library": library}, quantity, item, g["value"].to_numpy(), R))
    return rows


def _status_rows(base: Mapping, f: pd.DataFrame, R: int) -> list[dict]:
    """Failures by status: per mode, library, method and status other than 'decided' the number of rows (``x``)
    and of datasets with such a row (``n``)."""
    if not len(f):
        return []
    bad = f[(f["status"] != DECIDED).to_numpy()]
    rows = []
    if not len(bad):
        return rows
    cols = pd.DataFrame({"replicate": bad["replicate"].to_numpy()})
    for name in ("mode", "library", "method", "status"):
        cols[name] = bad[name].astype(object).to_numpy() if name in bad.columns else ""
    for (mode, library, method, status), g in cols.groupby(["mode", "library", "method", "status"], sort=True):
        rows.append({**base, "mode": mode, "library": library, "quantity": "status", "item": f"{method}: {status}",
                     "R": int(R), "n": int(g["replicate"].nunique()), "x": int(len(g))})
    return rows


def _text_rows(base: Mapping, data: pd.DataFrame, name: str, R: int) -> list[dict]:
    """Per mode and value of the text column ``name`` of one row per dataset and mode: the number of rows
    (``x``) and of datasets (``n``).  Rows without a value are left out."""
    cols = pd.DataFrame({"replicate": data["replicate"].to_numpy(), "mode": data["mode"].astype(object).to_numpy(),
                         "value": data[name].astype(object).to_numpy()})
    return [{**base, "mode": mode, "library": "", "quantity": name, "item": value, "R": int(R),
             "n": int(g["replicate"].nunique()), "x": int(len(g))}
            for (mode, value), g in cols[cols["value"] != ""].groupby(["mode", "value"], sort=True)]


def _wide(data: pd.DataFrame, skip: Iterable[str] = ()) -> pd.DataFrame:
    """The numeric columns of one row per dataset and mode as a long frame, one row per value; a column
    ``seconds_<block>`` is the quantity 'seconds' of the item <block>.  A row without a value in a column (a
    mode that does not have the quantity) gives no row."""
    out = []
    mode = data["mode"].astype(object).to_numpy() if "mode" in data.columns else np.full(len(data), "", dtype=object)
    for name in data.columns:
        if name in _TEXT_COLUMNS or name in skip or name == "replicate":
            continue
        values = data[name].to_numpy()
        has = np.isfinite(values)
        if not has.any():
            continue
        timed = name == "seconds" or name.startswith("seconds_")
        out.append(pd.DataFrame({"mode": mode[has], "library": "", "quantity": "seconds" if timed else name,
                                 "item": (name[len("seconds_"):] or "mode") if timed else "",
                                 "value": values[has]}))
    if not out:
        return pd.DataFrame(columns=["mode", "library", "quantity", "item", "value"])
    return pd.concat(out, ignore_index=True)


def _store_timing(base: Mapping, st: Store, reps: np.ndarray) -> list[dict]:
    """The wall time and the peak memory (bytes) of whole replicates, as the store keeps them; no row for a
    store written without them."""
    t = st.timing()
    t = t[t["replicate"].isin(reps.tolist())]
    base = {**base, "mode": "", "library": ""}
    rows = [_summary(base, name, "replicate", t[name].to_numpy(dtype=float), reps.size)
            for name in ("wall_seconds", "peak_rss")]
    return [row for row in rows if row["n"]]


def diagnostics_rows(design, cell: str, R: int, records_: pd.DataFrame, other: pd.DataFrame,
                     n_first: int | None = None) -> list[dict]:
    """The rows of ``sim_leadlag_diagnostics`` of a design (of a cell of the global-test design): per mode (and
    library) each per-dataset diagnostic summarised over datasets (``n`` with a value, mean, SD, minimum, median,
    maximum; a flag or share reads as its mean), the wall seconds of each block (``total``, ``hours``) and the
    failures by status.  ``records_``: the rows whose status is counted; ``other``: the rows that hold the
    diagnostics, in the layout of the design (core: one row per quantity, and ``timing`` rows; mimic: the
    ``dataset`` rows; global test: the ``diagnostics`` and ``timing`` rows).  ``R`` is the number of datasets
    read; ``n_first``: the datasets of the first-100 rule among them, which is the ``R`` of the rows of the
    two-group placebo (only those datasets have it)."""
    d = dsg.design(design)
    base = {"design": d.name, "cell": cell}
    if not len(other) or "method" not in other.columns:
        long = pd.DataFrame(columns=["mode", "library", "quantity", "item", "value"])
    elif d.kind in rc.KINDS:
        method = other["method"].astype(object).to_numpy()
        library = other["library"].astype(object).to_numpy()
        quantity = other["quantity"].astype(object).to_numpy()
        timing = method == rc.TIMING
        long = pd.DataFrame({"mode": other["mode"].astype(object).to_numpy(), "library": library,
                             "quantity": np.where(timing, "seconds", quantity),
                             "item": np.where(timing, quantity, ""),
                             "value": np.where(timing, other["seconds"].to_numpy() if "seconds" in other.columns
                                               else np.nan, other["estimate"].to_numpy())})
    elif d.kind in rmm.KINDS:
        long = _wide(other)
    else:
        is_timing = (other["method"] == r10.TIMING).to_numpy()
        timing = other[is_timing]
        blocks = pd.DataFrame({"mode": timing["mode"].astype(object).to_numpy(), "library": "",
                               "quantity": "seconds", "item": timing["quantity"].astype(object).to_numpy(),
                               "value": timing["seconds"].to_numpy()}) if len(timing) else None
        wide = _wide(other[(other["method"] == r10.DIAGNOSTICS).to_numpy()],
                     skip=("decision", "p_value", "estimate", "se", "df", "window"))
        long = wide if blocks is None else pd.concat([wide, blocks], ignore_index=True)
    rows = _long_rows(base, long, R)
    if "ordering_status" in other.columns:              # the status of the full-data ordering, by value
        rows += _text_rows(base, other, "ordering_status", R)
    for frame_ in (records_, other):
        rows += _status_rows(base, frame_, R)
    if n_first is not None:
        for row in rows:
            if row["mode"] == dsg.TWO_GROUP:
                row["R"] = int(n_first)
    return rows


# ----------------------------------------------------------------------------
# The switch tables (sim.leadlag_switch_inputs)
# ----------------------------------------------------------------------------


def windows() -> tuple[float, ...]:
    """The three candidate windows as floats (0.05, 0.1, 0.2)."""
    return tuple(float(w) for w in dsg.WINDOWS)


def switch_cell_id(row: dsg.RuleRow) -> str:
    """The cell id of a rule row in the switch tables.  Entry 4: the name of the keys (``H0_null``, ...,
    ``H1_0.10``).  Entry 5: ``pool`` (the screened delay-0 pairs of mimic_B_plasma), ``<mechanism>.<profile>``
    for its 8 cells and ``fullmimic`` (the same pool in fullmimic_B_plasma).  Entry 6: ``landmark_pool``,
    ``<mechanism>.pulse`` for its 4 cells and ``landmark_sigmoid`` (the reported row)."""
    if row.entry == 4:
        return dsg.m10_cell(row.cell).key_name
    factors = dict(labels.parse_cell_id(row.cell))
    if "mechanism" in factors:
        return f"{factors['mechanism']}.{factors['profile']}"
    if factors["pool"] == "delay0":
        return "fullmimic" if dsg.design(row.design).kind == "fullmimic" else "pool"
    return "landmark_sigmoid" if "profile" in factors else "landmark_pool"


def pool_counts(P: _Pairs, row: dsg.RuleRow, window: float) -> dict[str, np.ndarray]:
    """Per stored dataset of a mimic design the counts of a pooled cell of entry 5 or 6 at one window, in the
    gene-split mode on donor halves with the reference of the method: ``m`` the tests of the cell (the pairs of
    the pool with a decision and a truth, and the failed ones), ``x`` the events among those with a decision (the
    interval does not hold the oriented truth; a pair that is not estimable counts), ``n_not_estimable``,
    ``n_failed`` and ``n_no_truth``.  The pool of entry 5: the screened delay-0 pairs (M7); of entry 6: those
    whose TF has an estimated landmark-class curve (M8).  A dataset whose full-data run failed has no screen
    outcome: its delay-0 pairs (entry 6: those with a pulse design TF) are failed tests of the cell.  A decided
    pair of the pool without a truth (its ``not_covered`` is missing, as where ``truth_defined`` is 0) cannot be
    covered or not covered: it is no test, outside ``m``, and counted in ``n_no_truth``."""
    factors = dict(labels.parse_cell_id(row.cell))
    member = np.ones(P.size, dtype=bool)
    for name in ("mechanism", "profile"):
        if name in factors:
            member &= P.eq(name, factors[name])
    here = (P.eq("mode", dsg.GENE_SPLIT) & (P.num("Lambda") == window) & (P.num("delay0") == 1) & member
            & P.eq("curves", rmm.ADJUSTED))
    flag = "pool_delay0" if row.entry == 5 else "pool_landmark"
    in_pool = here & P.eq("method", row.method) & (P.num(flag) == 1)
    no_run = here & P.eq("method", "M7") & ~P.ok & np.isnan(P.num("pool_delay0"))
    if row.entry == 6:
        no_run &= P.eq("profile", dsg.PROFILES[1])
    judged = np.isfinite(P.num("not_covered"))
    ok, failed = in_pool & P.ok & judged, (in_pool & ~P.ok) | no_run
    counts = {"x": ok & (P.num("not_covered") == 1), "m": ok | failed,
              "n_not_estimable": ok & (P.num("estimable") == 0), "n_failed": failed,
              "n_no_truth": in_pool & P.ok & ~judged}
    return {name: _tally(P.rep, P.n, w).astype(np.int64) for name, w in counts.items()}


def pooled_switch_rows(P: _Pairs) -> tuple[list[dict], list[dict]]:
    """The rows of ``sim_leadlag_switch_pooled`` and of ``sim_leadlag_switch_inputs`` that a mimic design gives
    (entries 5 and 6): per rule cell, stored dataset and window the counts of :func:`pool_counts` (every dataset
    has a row; ``n_no_truth`` is a column of the pooled table only), and per cell and window their sums with
    ``R`` datasets, ``n_decided`` those with m >= 1 and ``n_untestable`` those with m = 0."""
    pooled, inputs = [], []
    for order, row in enumerate(dsg.rule_rows()):
        if row.entry == 4 or row.design != P.design.name or not P.n:
            continue
        ident = {"entry": row.entry, "cell_id": switch_cell_id(row), "role": row.role}
        counts = {lam: pool_counts(P, row, lam) for lam in windows()}
        for i, r in enumerate(P.reps.tolist()):
            for lam, c in counts.items():
                pooled.append({**ident, "design": row.design, "window": lam, "replicate": int(r),
                               **{name: int(v[i]) for name, v in c.items()}})
        for lam, c in counts.items():
            inputs.append({**ident, "method": row.method, "window": lam, "decision": SWITCH_DECISIONS[row.entry],
                           "R": P.n, "n_decided": int(np.count_nonzero(c["m"] >= 1)),
                           "n_untestable": int(np.count_nonzero(c["m"] == 0)), "n_failed": int(c["n_failed"].sum()),
                           "n_events": int(c["x"].sum()), "n_tests": int(c["m"].sum()),
                           "first_replicate": int(P.reps[0]), "last_replicate": int(P.reps[-1]), "_order": order})
    return pooled, inputs


def paired_switch_rows(cell: dsg.M10Cell, f: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """The rows of ``sim_leadlag_switch_paired`` and of ``sim_leadlag_switch_inputs`` that a cell of the
    global-test design gives (entry 4): per dataset and window the M10 decision of the gene-split mode (missing
    when the test failed) and the failure flag; per window the counts with ``R`` = ``n_decided`` datasets (every
    dataset is decided), ``n_failed`` the datasets whose test is not decided and ``n_events`` the rejections of
    the others.  A named row per cell, and a veto row for a null cell."""
    sub = f[((f["method"] == "M10") & (f["mode"] == dsg.GENE_SPLIT)).to_numpy()]
    sub = sub.sort_values(["replicate", "window"], kind="stable")
    failed = (sub["status"] != DECIDED).to_numpy()
    decision = np.where(failed, np.nan, sub["decision"].to_numpy()) if len(sub) else np.zeros(0)
    replicate, window = sub["replicate"].to_numpy(), sub["window"].to_numpy()
    paired = [{"cell": cell.key_name, "replicate": int(r), "window": float(w),
               "decision": None if math.isnan(d) else int(d), "failed": int(bad)}
              for r, w, d, bad in zip(replicate, window, decision, failed)]
    inputs = []
    for order, row in enumerate(dsg.rule_rows(4)):
        if dsg.m10_cell(row.cell).name != cell.name:
            continue
        for lam in windows():
            at = window == lam
            if not at.any():
                continue
            inputs.append({"entry": 4, "cell_id": cell.key_name, "role": row.role, "method": row.method,
                           "window": lam, "decision": SWITCH_DECISIONS[4], "R": int(at.sum()),
                           "n_decided": int(at.sum()), "n_untestable": 0, "n_failed": int(failed[at].sum()),
                           "n_events": int(np.nansum(decision[at])), "n_tests": None,
                           "first_replicate": int(replicate[at].min()), "last_replicate": int(replicate[at].max()),
                           "_order": order})
    return paired, inputs


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------


def frame(name: str, rows: list[dict]) -> pd.DataFrame:
    """The table ``name`` of ``rows`` with its columns in their fixed order; counts are integers, a text column
    without a value is empty, a flag is True, False or missing."""
    columns = COLUMNS[name]
    unknown = sorted({k for row in rows for k in row} - set(columns))
    if unknown:
        raise ValueError(f"{name} has no columns {unknown}")
    out = pd.DataFrame(rows, columns=columns)
    text = set(TEXT) | set(_TEXT_ONLY.get(name, ()))
    for c in columns:
        if c in text:
            col = out[c].astype(object)
            out[c] = col.where(col.notna(), "")
        elif c in INTEGERS:
            out[c] = pd.to_numeric(out[c], errors="coerce").round().astype("Int64")
        elif c in BOOLEANS:
            out[c] = out[c].astype("boolean")
        else:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    return out


def _selected(designs) -> list[dsg.Design]:
    """The designs to read, in the order of the registry: every Tier 1 design by default."""
    if designs is None:
        return list(dsg.designs(tier=1))
    names = {dsg.design(x).name for x in ([designs] if isinstance(designs, (str, dsg.Design)) else designs)}
    return [d for d in dsg.designs() if d.name in names]


def _short(root, designs: Sequence[dsg.Design]) -> pd.DataFrame:
    rows = []
    for d in designs:
        for b in dsg.blocks(name=d.name):
            n = int(stored(root, b).size)
            if n != b.R:
                rows.append({"design": b.design, "cell": b.cell or "", "label": b.label, "stored": n, "R": b.R})
    out = pd.DataFrame(rows, columns=INCOMPLETE_COLUMNS)
    return out.astype({"stored": np.int64, "R": np.int64})


def build(root, designs=None) -> dict[str, pd.DataFrame]:
    """Every table of the module from the records under ``root`` (the output folder of the C2 simulation, a
    folder named ``leadlag``): table name without extension -> frame, in the order of :data:`TABLES`, then
    ``incomplete`` (:func:`incomplete`).  ``designs``: names of the designs to read (default: every Tier 1
    design; ``m10`` stands for its six cells).  Each store is read once, with the columns that the tables need.
    A design is summarised from its stored replicates r < R; one without a stored replicate has no row."""
    chosen = _selected(designs)
    rows: dict[str, list[dict]] = {name: [] for name in TABLES}
    for d in chosen:
        for block in dsg.blocks(name=d.name):
            reps = stored(root, block)
            if not reps.size:
                continue
            st = records(root, block)
            if d.kind == "m10":
                cell = dsg.m10_cell(block.cell)
                f = _read_all(st, block.R)
                is_method = f["method"].isin(list(r10.METHODS)).to_numpy()
                rows[M10] += m10_rows(cell, f[is_method])
                paired, inputs = paired_switch_rows(cell, f[is_method])
                rows[SWITCH_PAIRED] += paired
                rows[SWITCH_INPUTS] += inputs
                rows[DIAGNOSTICS] += diagnostics_rows(d, cell.key_name, reps.size, f[is_method], f[~is_method])
                rows[DIAGNOSTICS] += _store_timing({"design": d.name, "cell": cell.key_name}, st, reps)
                continue
            pair, other = (_read_mimic if d.kind in rmm.KINDS else _read_core)(st, block.R)
            P = _Pairs(d, reps, pair)
            rows[P.table] += pair_rows(P)
            if d.name == "core":
                rows[SIZE_FORMULA] += size_formula_rows(P)
            if P.mimic:
                pooled, inputs = pooled_switch_rows(P)
                rows[SWITCH_POOLED] += pooled
                rows[SWITCH_INPUTS] += inputs
            rows[DIAGNOSTICS] += diagnostics_rows(d, "", reps.size, P.f, other, P.n_first if P.mimic else None)
            rows[DIAGNOSTICS] += _store_timing({"design": d.name, "cell": ""}, st, reps)
            del P, pair, other
    _resamples.cache_clear()
    order = {c.key_name: i for i, c in enumerate(dsg.M10_CELLS)}
    rows[SWITCH_PAIRED].sort(key=lambda row: order[row["cell"]])                        # stable: replicate, window
    rows[SWITCH_POOLED].sort(key=lambda row: row["entry"])
    rows[SWITCH_INPUTS].sort(key=lambda row: (row["entry"], row["_order"], row["window"]))
    rows[SWITCH_INPUTS] = [{k: v for k, v in row.items() if k != "_order"} for row in rows[SWITCH_INPUTS]]
    out = {name: frame(name, rows[name]) for name in TABLES}
    out[INCOMPLETE] = _short(root, chosen)
    return out


def incomplete(built: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """The designs, and the cells of the global-test design, whose replicates are not all stored, among those
    that :func:`build` was asked for: ``design``, ``cell`` (the stored name of a cell of m10, else ''),
    ``label`` (the label of the store), ``stored`` (replicates r < R in the store; 0 for a design without any)
    and ``R`` (planned)."""
    return built[INCOMPLETE]


def write_tables(root, out_dir=None, designs=None, *, built: Mapping[str, pd.DataFrame] | None = None) -> list[Path]:
    """Write every table of :func:`build` as ``<name>.csv`` (canonical CSV) and return the paths in the order of
    :data:`TABLES`.  A table without a row is written with its header only, so that a file of an earlier call
    never stays in place of a table that this call found empty.  The folder is ``out_dir``, else
    ``data/sagmb/tables`` for the default root and ``<root>/tables`` for any other root (:func:`tables_dir`).
    ``built``: the result of a :func:`build` already made.  The frame ``incomplete`` is not a table and is not
    written; the outcomes of the rules are written by ``sagmb.sim.leadlag.rules``."""
    built = build(root, designs) if built is None else built
    folder = tables_dir(root, out_dir)
    written = []
    for name in TABLES:
        table = built.get(name)
        if table is not None:
            folder.mkdir(parents=True, exist_ok=True)
            written.append(folder / f"{name}.csv")
            table.to_csv(written[-1], index=False, lineterminator="\n")
    return written
