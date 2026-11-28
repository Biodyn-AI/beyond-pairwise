"""Summary tables of the C4 (association) simulation study, from the stored replicate records.

:func:`build` reads the record store of every complete cell once and returns the tables as frames;
:func:`write_tables` writes them as plain CSV files (a table without a row with its header only);
:func:`incomplete` lists the cells whose store does not hold their R replicates.  A table is a function of the
stored rows, of the design and, for the design-expected counts, of the sizes of the structures: no dataset is
generated here.  A cell short of its R is left out of every table, and a row of the summary table is written only
when every cell that its quantity reads is complete.

Tables:

* ``sim_assoc_replicates`` (the companion table, the input of the rules of register entries 10 to 13): the record
  rows of the bootstrapped methods P, P-latent and P-partial-half of every cell with the bootstrap, one row per
  replicate, method and, in arm H, pair, with the columns ``COLUMNS[REPLICATES]``; sorted by cell id, pair,
  replicate and method (code-point order of the texts).  Floats are written in their shortest round-trip form:
  :func:`read_replicates` reads the file back as it was built.
* ``sim_assoc_metrics``: one row per cell id, pair, method, quantity and floor candidate (empty for a quantity
  without one), in the order of the cells given, with the class of the cell, the counts ``R`` (rows of the method
  and pair), ``n`` (the rows a value is taken over), ``x`` (events of a rate), ``n_failed`` (rows left out for a
  status other than 'ok') and, in every rate row, ``n_no_decision`` (the 'ok' rows that the rate may read without a
  value of its decision), ``value``, ``lo``, ``hi``, the kind of ``interval``, ``label`` and ``p_calibrated``.
  The quantities are listed below.
* ``sim_assoc_summary``: the five quantities that the paper's sentences read (``orth_rate``,
  ``claim_band_eq_rate`` and ``bias_max_hi`` per floor candidate, ``shared_rel_diff``, ``shared_rho_diff``), with
  the columns quantity, candidate, cell, n, x, value, lo, hi, label and status ('complete' in every row written).
* ``sim_assoc_calibration``: the calibration table stored under ``<root>/params/``, copied with its columns.

The integer-count table of the rules (``sim_assoc_switch_inputs``) is made from the companion table by
``sagmb.sim.assoc.rules.switch_inputs``, not here.

Quantities of ``sim_assoc_metrics`` (a value is taken over the rows with status 'ok' that hold it; the rows with
another status are counted in ``n_failed``):

* ``mean_rhohat`` and ``bias`` (rhohat against the truth of the row), mean +- 1.96 SD / sqrt(n); ``rmse_z`` (z^
  against atanh(truth); the roots of the limits of the mean squared error) and ``sd_z`` (divisor n - 1, no
  interval): every method but P-pig50, whose estimate is that of P.
* ``failure``: the share of rows with a status other than 'ok', every method.
* ``non_coverage`` (of atanh(truth) by the 95% interval) and ``assoc_claim``: the bootstrapped methods, P-pig50,
  N1 and N3; ``eq_claim_01``, ``eq_claim_02``, ``eq_claim_03`` (equivalence claims at Delta = 0.1, 0.2, 0.3) and
  ``eq_claim_a3`` (Delta = 0.2 at level alpha / 3): the bootstrapped methods, P-pig50, N2 and N3;
  ``orthogonal``: N1; ``clipped``: the estimator rows and MoM.  n = the 'ok' rows with the decision.
* ``mean_rel_x``, ``mean_rel_y``, ``mean_deff``, ``mean_se_0`` (the pilot quantities): the estimator rows.
* ``rms_se`` (the root mean square of SE^boot, for N3 of its own standard error; the roots of the limits of the
  mean-square interval) and ``se_sd_ratio`` = RMS(SE) / SD(z^) over the rows with both, with the
  replicate-bootstrap percentile interval: the bootstrapped methods, P-pig50 and N3.
* ``mean_rel_star_x``, ``mean_rel_star_y`` (the mean rel* over all bootstrap replicates in which it is defined)
  and ``rel_star_diff_x``, ``rel_star_diff_y`` (the mean of rel* - rel^ of the replicate): the bootstrapped
  methods.
* per floor candidate r, the bootstrapped methods: ``not_assessable`` (share of all rows), ``not_assessable_rel``
  (a split-averaged rel^ below its threshold or missing) and ``not_assessable_relstar`` (more than 25 bootstrap
  replicates with a rel* <= 0); ``non_coverage_assessable``, ``assoc_claim_assessable``,
  ``eq_claim_01_assessable``, ``eq_claim_02_assessable``, ``eq_claim_03_assessable`` and
  ``eq_claim_a3_assessable``: the rates over the rows assessable at r, an 'ok' row without a decision being in n
  and an event, as the rules count it.
* per floor candidate r <= the design level, the estimator of every rho = 0 cell with the bootstrap of arms A, E,
  F, G and H (the cells of ``assoc.kappa_se_rule``): ``expected_count`` (the design-expected assessable count),
  ``assessable_count`` (the rows assessable at r) and ``kappa_ratio`` = max{SD(u), RMS(v)}, u = z^ / SE^0 and
  v = SE^boot / SE^0 over the assessable 'ok' rows with both.  The same three for every level pool of the rule
  at r (``rules.level_pools``: a design level at which some cell has E_c < 50), with the pool label
  ``pool=<method>,level=<l>`` as the cell id, the summed E_c, the summed assessable count and the ratio over the
  values of all its cells; the P-latent pools are those of every prevalence (the cells at pi >= 0.05).  The 97.5%
  limit of the ratio and the power projected with it are printed with the outcome of the rule.
* per floor candidate r, every bootstrapped method of a rho = 0 cell with the bootstrap (P, with P-partial-half in
  arm B; P-latent in arm E): ``tost_power_realised`` (the rate of the equivalence claim at level alpha / 3 over the
  rows assessable at r, as the outcome file of the rules counts it: a failure is in n and is no claim) and
  ``tost_power_projected`` (the mean over the assessable 'ok' rows of the power that ``sagmb.assoc.gate``
  projects from the row's own SE^0 at factor 1).  ``eq_claim_a3_assessable`` is the same rate with the failures
  left out of n.

Assessable at a candidate r (``sagmb.sim.assoc.rules.assessable``): both split-averaged rel^ >= r and at most 25
bootstrap replicates with a rel* <= 0; for P-latent rel^_X >= max(r, 0.25) and the tetrachoric rel^_M >=
max(r, 0.50); for P-partial-half both residualised rel^ >= max(r, 0.25).

Intervals and labels.  Every rate carries its Clopper-Pearson 95% interval.  A rate with nominal level 0.05
carries the label of ``shared.bradley_rule`` on that interval, in the wording of ``sim.replicate_policy`` for the
class of the cell (class D may print 'calibrated'; 'unclear' reads 'not resolved at R = <n>' below 1,000 rows and
in class P; 'calibrated' reads 'within the band at R = <n>' in class P), with the probability that a rate of 0.05
is 'calibrated' at its n next to it: every non-coverage; the association-claim rate in a cell at rho = 0; the
equivalence-claim rate at Delta in a cell at rho = Delta; in arm B only for the partial methods, the truth of
the other methods being the marginal correlation.  Other rows have no label.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``): ``sim.assoc_metrics`` (the quantities, the companion table
and the summary tables; not its macro paragraphs); ``shared.mc_interval`` (Clopper-Pearson, mean +- 1.96 SD /
sqrt(n), the RMSE interval, the replicate bootstrap on the stream ``<cell label>.mcboot``, 2,000 resamples);
``shared.bradley_rule`` and ``sim.replicate_policy`` (labels by class and count); ``sim.assoc_grid`` (cells,
classes, cell ids); ``assoc.reliability_floor_rule`` (criterion (iv), for ``claim_band_eq_rate``);
``assoc.kappa_se_rule`` (the design-expected count, u and v); ``assoc.gate`` (the projected power).

Readings, where the texts are silent:

* A row with a status other than 'ok' enters no mean and no rate of these tables but ``tost_power_realised``; it
  is counted in ``n_failed``.  The rules count such a row as an event of an error rate (their counts are in the
  switch-input table) and as no claim in the realised power, which ``tost_power_realised`` follows.
* An 'ok' row without a value of a decision (an interval that could not be formed: B' < 39, or an N3 row without
  a standard error) is counted in ``n_no_decision``.  In a rate over all rows it is left out of n; in a rate among
  the assessable rows it is in n and is an event, as the rules count it, so that such a rate and the count of the
  rule agree on the same rows.
* The rho = 0 cells of arm H are null cells for the association label, and their rho = 0.2 cells nominal cells
  for the equivalence label, as the rules read them; the truth of an arm-H row is a Monte Carlo value close to
  the rho of the cell.
* Every replicate-bootstrap interval of a cell uses the stream ``sim.assoc.<cell id>.mcboot``; a row resamples
  the replicates it is taken over, in increasing replicate order.
* ``bias_max_hi`` reads every cell with the bootstrap of arms A and F, at any rho; a tie goes to the first cell
  id in code-point order; a cell with fewer than 2 assessable estimates has no value.
* ``n`` of ``shared_rel_diff`` and ``shared_rho_diff`` is the number of arm-D cells in the mean.

The companion table is written with every float in its shortest round-trip form, which a reader with
round-trip parsing (:func:`read_replicates`, ``float_precision='round_trip'`` of pandas) gives back exactly.
pandas' default float parser cannot produce every double from any decimal text: it reads about half of them
some units in the last place away (a relative error below 1e-12).

Not in this module: content hashes, the status 'deferred', the macros of the paper, the outcomes of the rules.
"""
from __future__ import annotations

import dataclasses
import math
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.assoc import gate
from sagmb.sim import c4_model, intervals, summary
from sagmb.sim.assoc import design as D
from sagmb.sim.assoc import replicate as RP
from sagmb.sim.assoc import rules
from sagmb.sim.store import Store

COMPONENT = D.COMPONENT
TABLES_FOLDER = "tables"
REPLICATES, METRICS, SUMMARY, CALIBRATION = (f"sim_assoc_{name}" for name in ("replicates", "metrics", "summary",
                                                                              "calibration"))
TABLES = (REPLICATES, METRICS, SUMMARY, CALIBRATION)
INCOMPLETE = "incomplete"
INCOMPLETE_COLUMNS = ["cell_id", "label", "stored", "R"]

OK = "ok"
NONE = "none"
COMPLETE = "complete"
PIG50 = "P-pig50"
ESTIMATORS = ("P", "P-latent", "P-RIN", "P-partial-half", "P-partial-full")
# the smallest thresholds of the two rel^ of a bootstrapped method, and the register entry that reads the method
REL_MIN = {"P": (0.0, 0.0), "P-latent": (0.25, 0.50), "P-partial-half": (0.25, 0.25)}
ENTRY_OF = {"P": 10, "P-latent": 11, "P-partial-half": 13}
MAX_EXCLUDED = 25                       # assessable: at most 25 bootstrap replicates with a rel* <= 0
E_C_MIN = 50                            # a design-expected count enters at >= 50, rounded to six decimals
KAPPA_ARMS = ("A", "E", "F", "G", "H")  # the arms of assoc.kappa_se_rule
POOL_PI_MIN = D.PREVALENCES[0]          # the P-latent level pools of the metrics table: every prevalence
BIAS_ARMS = ("A", "F")
ORTH_CELL = "arm=A,rho=0.2,rel_x=0.25,rel_y=0.25,omega=0"
SHARED_RHO_AT = 0.5                     # rho of the arm-D cells of shared_rho_diff
CLASS_OF_POOL = "D"                     # wording of the label of claim_band_eq_rate
# equivalence margins: (Delta, quantity, record column)
MARGINS = ((0.1, "eq_claim_01", "eq_claim_01"), (0.2, "eq_claim_02", "eq_claim"), (0.3, "eq_claim_03", "eq_claim_03"))
NON_COVERAGE, ASSOC, EQ_A3, ASSESSABLE = "non_coverage", "assoc_claim", "eq_claim_a3", "_assessable"
ORTH_RATE, CLAIM_BAND, BIAS_MAX_HI = "orth_rate", "claim_band_eq_rate", "bias_max_hi"
SHARED_REL, SHARED_RHO = "shared_rel_diff", "shared_rho_diff"
# kinds of interval
CP, KG = D.CLOPPER_PEARSON, D.KORN_GRAUBARD
MEAN, ROOT, BOOT = "mean +- 1.96 MC SE", "roots of the mean-square interval", "replicate bootstrap"

COLUMNS = {
    REPLICATES: ["cell_id", "pair", "method", "replicate", "status", "truth", "rhohat", "z_hat", "clipped", "rel_x",
                 "rel_y", "rel_x_unres", "rel_y_unres", "B", "n_relstar_x", "n_relstar_y", "n_relstar_any", "covered",
                 "eq_claim", "eq_claim_a3", "se_boot", "se_0", "deff", "p_half"],
    METRICS: ["cell_id", "pair", "method", "quantity", "candidate", "class", "R", "n", "x", "n_failed",
              "n_no_decision", "value", "lo", "hi", "interval", "label", "p_calibrated"],
    SUMMARY: ["quantity", "candidate", "cell", "n", "x", "value", "lo", "hi", "label", "status"],
    CALIBRATION: list(RP.CALIBRATION_COLUMNS),
}
TEXT = ("cell_id", "pair", "method", "status", "quantity", "class", "interval", "label", "cell")
INTEGERS = ("R", "n", "x", "n_failed", "n_no_decision", "B", "n_relstar_x", "n_relstar_y", "n_relstar_any", "stored")
FLAGS = ("clipped", "covered", "eq_claim", "eq_claim_a3")
_KEPT = ["replicate", "method", "status", "rhohat", "rel_x", "rel_y", "orthogonal"]     # read by the summary table


# ----------------------------------------------------------------------------
# Folders and stores
# ----------------------------------------------------------------------------


def default_root() -> Path:
    """The folder of the C4 simulation outputs, ``<OUT>/sim/assoc``."""
    return common.OUT / "sim" / COMPONENT


def store_root(root) -> Path:
    """The folder that ``store.Store`` takes for the records under ``root``: a store adds the component folder
    itself, so ``root`` is a folder named ``assoc`` and the stores start at its parent."""
    root = Path(root)
    if root.name != COMPONENT:
        raise ValueError(f"the output root is a folder named {COMPONENT!r} (<OUT>/sim/{COMPONENT}), not {root}")
    return root.parent


def records(root, cell: D.Cell) -> Store:
    """The record store of a cell, ``<root>/<cell id>.parquet``."""
    return Store(store_root(root), cell.label)


def tables_dir(root, out_dir=None) -> Path:
    """The folder of the tables: ``out_dir`` where one is given; else ``common.TABLES`` for the default output
    root and ``<root>/tables`` for any other root, so that a trial in a scratch root never writes into the
    committed tables folder."""
    if out_dir is not None:
        return Path(out_dir)
    root = Path(root)
    return Path(common.TABLES) if root.resolve() == default_root().resolve() else root / TABLES_FOLDER


def stored(root, cell: D.Cell) -> int:
    """The number of replicates r < R that the store of a cell holds."""
    return sum(1 for r in records(root, cell).done() if r < cell.R)


def incomplete(root, cells: Iterable[D.Cell]) -> pd.DataFrame:
    """The cells whose store does not hold their R replicates: ``cell_id``, ``label`` (of the store), ``stored``
    (replicates r < R in the store) and ``R``; one row per such cell, in the order given."""
    rows = []
    for c in cells:
        n = stored(root, c)
        if n != c.R:
            rows.append({"cell_id": c.cell_id, "label": c.label, "stored": n, "R": c.R})
    return pd.DataFrame(rows, columns=INCOMPLETE_COLUMNS).astype({"stored": np.int64, "R": np.int64})


def read_cell(root, cell: D.Cell) -> pd.DataFrame:
    """The record rows of the replicates r < R of a cell, one type per column (``replicate.typed``)."""
    f = RP.typed(records(root, cell).read())
    return f[f["replicate"] < cell.R].reset_index(drop=True)


# ----------------------------------------------------------------------------
# Values with their intervals
# ----------------------------------------------------------------------------


def _numbers(column) -> np.ndarray:
    """A column as floats, a missing count or flag as NaN."""
    return pd.Series(column).to_numpy(dtype=float, na_value=np.nan)


def _finite(values) -> np.ndarray:
    v = np.asarray(values, dtype=float).ravel()
    return v[np.isfinite(v)]


def rate_columns(event, ok, use=None, undecided_events: bool = False) -> dict:
    """The columns of a rate.  ``event``: 1, 0 or NaN (no decision) per row; ``ok``: the row has status 'ok';
    ``use``: the rows the rate may read (all by default).  n = the rows of ``use`` with status 'ok' and a
    decision, x = their events, ``n_failed`` = the rows of ``use`` with another status, ``n_no_decision`` = the
    'ok' rows of ``use`` without a decision; value = x / n with its Clopper-Pearson 95% interval (NaN at n = 0).
    With ``undecided_events`` (the rates among the assessable rows) an 'ok' row without a decision is in n and is
    an event, as the rules count it."""
    event, ok = np.asarray(event, dtype=float), np.asarray(ok, dtype=bool)
    use = np.ones(event.shape, dtype=bool) if use is None else np.asarray(use, dtype=bool)
    decided = use & ok & np.isfinite(event)
    undecided = use & ok & ~np.isfinite(event)
    x, n = int(np.count_nonzero(event[decided] == 1)), int(decided.sum())
    if undecided_events:
        x, n = x + int(undecided.sum()), n + int(undecided.sum())
    r = summary.rate_interval(x, n)
    return {"n": r.n, "x": r.x, "n_failed": int((use & ~ok).sum()), "n_no_decision": int(undecided.sum()),
            "value": r.rate, "lo": r.lower, "hi": r.upper, "interval": CP if r.n else ""}


def power_columns(claim, ok, use) -> dict:
    """The columns of a realised TOST power as the outcome file of the rules counts it: n = the rows of ``use``,
    a row with a status other than 'ok' (counted in ``n_failed``) or without a decision being no claim; x = the
    'ok' rows of ``use`` with a claim; value = x / n with its Clopper-Pearson 95% interval (NaN at n = 0)."""
    claim, ok, use = np.asarray(claim, dtype=float), np.asarray(ok, dtype=bool), np.asarray(use, dtype=bool)
    r = summary.rate_interval(int(np.count_nonzero(use & ok & (claim == 1))), int(use.sum()))
    return {"n": r.n, "x": r.x, "n_failed": int((use & ~ok).sum()),
            "n_no_decision": int((use & ok & ~np.isfinite(claim)).sum()), "value": r.rate, "lo": r.lower,
            "hi": r.upper, "interval": CP if r.n else ""}


def share_columns(flag) -> dict:
    """The columns of the share of rows with ``flag`` among all rows given, with its Clopper-Pearson interval."""
    flag = np.asarray(flag, dtype=bool)
    r = summary.rate_interval(int(flag.sum()), int(flag.size))
    return {"n": r.n, "x": r.x, "n_no_decision": 0, "value": r.rate, "lo": r.lower, "hi": r.upper,
            "interval": CP if r.n else ""}


def mean_columns(values) -> dict:
    """n, the mean of the finite ``values`` and mean +- 1.96 SD / sqrt(n) (SD with n - 1; no limits at n = 1)."""
    v = _finite(values)
    out = {"n": int(v.size), "value": math.nan, "lo": math.nan, "hi": math.nan, "interval": ""}
    if v.size >= 2:
        out["value"], out["lo"], out["hi"] = intervals.mean_interval(v)
        out["interval"] = MEAN
    elif v.size == 1:
        out["value"] = float(v[0])
    return out


def rms_columns(values) -> dict:
    """n and the root mean square of the finite ``values`` with the roots of the limits of the mean-square
    interval, the lower one floored at 0 (the RMSE interval of ``shared.mc_interval``)."""
    v = _finite(values)
    out = {"n": int(v.size), "value": math.nan, "lo": math.nan, "hi": math.nan, "interval": ""}
    if v.size >= 2:
        out["value"], out["lo"], out["hi"] = intervals.rmse_interval(v)
        out["interval"] = ROOT
    elif v.size == 1:
        out["value"] = abs(float(v[0]))
    return out


def sd_columns(values) -> dict:
    """n and the standard deviation (divisor n - 1) of the finite ``values``; no interval."""
    v = _finite(values)
    return {"n": int(v.size), "value": float(np.std(v, ddof=1)) if v.size >= 2 else math.nan, "lo": math.nan,
            "hi": math.nan, "interval": ""}


def rms_over_sd(values: np.ndarray) -> float:
    """RMS of column 0 over the SD (divisor n - 1) of column 1 of the rows ``values``; NaN below 2 rows or at an
    SD of 0."""
    values = np.asarray(values, dtype=float)
    if values.shape[0] < 2:
        return math.nan
    sd = float(np.std(values[:, 1], ddof=1))
    return float(np.sqrt(np.mean(np.square(values[:, 0]))) / sd) if sd > 0 else math.nan


def ratio_columns(se, z, label: str) -> dict:
    """n and RMS(``se``) / SD(``z``) over the rows with both finite (given in increasing replicate order), with
    the replicate-bootstrap percentile interval of ``shared.mc_interval`` on the stream ``label``."""
    se, z = np.asarray(se, dtype=float), np.asarray(z, dtype=float)
    both = np.isfinite(se) & np.isfinite(z)
    values = np.column_stack([se[both], z[both]])
    out = {"n": int(values.shape[0]), "value": rms_over_sd(values), "lo": math.nan, "hi": math.nan, "interval": ""}
    if math.isfinite(out["value"]):
        out["lo"], out["hi"] = summary.bootstrap_interval(values, rms_over_sd, label)
        out["interval"] = BOOT
    return out


def kappa_ratio(z, se_boot, se_0) -> tuple[float, int]:
    """max{SD(u), RMS(v)} with u = z^ / SE^0 and v = SE^boot / SE^0 over the rows where both are finite (SD with
    n - 1), and the number of such rows; NaN below 2."""
    with np.errstate(invalid="ignore", divide="ignore"):
        u, v = np.asarray(z, dtype=float) / se_0, np.asarray(se_boot, dtype=float) / se_0
    both = np.isfinite(u) & np.isfinite(v)
    n = int(both.sum())
    if n < 2:
        return math.nan, n
    return max(float(np.std(u[both], ddof=1)), float(np.sqrt(np.mean(np.square(v[both]))))), n


@lru_cache(maxsize=None)
def p_calibrated(n: int) -> float:
    """P(a rate of true value 0.05 receives 'calibrated') at n rows; NaN at n = 0."""
    return summary.p_calibrated(n)


def label_columns(lower: float, upper: float, row_class: str, n: int) -> dict:
    """The label of ``shared.bradley_rule`` on the interval of a rate with nominal level 0.05, in the wording of
    its row class at n rows ('none' without an interval), and the probability of 'calibrated' at that n."""
    return {"label": summary.class_wording(summary.bradley_label(lower, upper), row_class, int(n)),
            "p_calibrated": p_calibrated(int(n))}


# ----------------------------------------------------------------------------
# The companion table
# ----------------------------------------------------------------------------


def companion_rows(cell: D.Cell, f: pd.DataFrame) -> pd.DataFrame:
    """The rows of a cell in the companion table (``COLUMNS[REPLICATES]``): the record rows ``f`` of its
    bootstrapped methods (``design.boot_rows``), the unit of a record as the pair; no row for a cell without the
    bootstrap."""
    keep = np.zeros(len(f), dtype=bool)
    for method, pair in D.boot_rows(cell):
        keep |= ((f["method"] == method) & (f["unit"] == pair)).to_numpy()
    out = f.loc[keep].rename(columns={"unit": "pair"}).reset_index(drop=True)
    out.insert(0, "cell_id", cell.cell_id)
    return out[COLUMNS[REPLICATES]]


def read_replicates(path) -> pd.DataFrame:
    """The companion table of a file written by :func:`write_tables`, with the types of :func:`frame` and every
    float as it was written (round-trip parsing); an empty pair is ''."""
    columns = COLUMNS[REPLICATES]
    numeric = [c for c in columns if c not in TEXT]
    kinds = {c: str if c in TEXT else np.int64 if c == "replicate" else "Int64" if c in INTEGERS
             else "Int8" if c in FLAGS else np.float64 for c in columns}
    return pd.read_csv(path, dtype=kinds, keep_default_na=False, na_values={c: [""] for c in numeric},
                       float_precision="round_trip")[columns]


# ----------------------------------------------------------------------------
# The metrics table
# ----------------------------------------------------------------------------


def targets_rho(cell: D.Cell, method: str) -> bool:
    """True when the truth of the method's rows is the rho of the cell by design: every row outside arm B, and
    the partial methods in arm B (the other methods of arm B are compared with the marginal correlation)."""
    return cell.arm != "B" or method in RP.RHO_METHODS


def decisions_of(cell: D.Cell, pair: str, method: str) -> list[tuple[str, str, bool]]:
    """The rates of a method's decisions: (quantity, record column, the rate has nominal level 0.05)."""
    tested = (method, pair) in D.boot_rows(cell) or method == PIG50
    target = targets_rho(cell, method)
    out: list[tuple[str, str, bool]] = []
    if tested or method in ("N1", "N3"):
        out += [(NON_COVERAGE, "covered", True), (ASSOC, "assoc_claim", target and cell.rho == 0)]
    if tested or method in ("N2", "N3"):
        out += [(name, column, target and abs(cell.rho - delta) < 1e-9) for delta, name, column in MARGINS]
        out.append((EQ_A3, "eq_claim_a3", False))
    return out


def method_rows(cell: D.Cell, pair: str, method: str, g: pd.DataFrame, sizes=None) -> list[dict]:
    """The rows of the metrics table for one method and pair of a cell, from its record rows ``g`` (one per
    replicate).  ``sizes``: the sizes of the structures for ``rules.expected_count``; without them the rows
    ``expected_count`` are not written."""
    g = g.sort_values("replicate", kind="stable")
    cache: dict[str, np.ndarray] = {}

    def num(column: str) -> np.ndarray:
        if column not in cache:
            cache[column] = _numbers(g[column])
        return cache[column]

    ok = (g["status"] == OK).to_numpy()
    failed = {"n_failed": int((~ok).sum())}
    base = {"cell_id": cell.cell_id, "pair": pair, "method": method, "class": cell.cls, "R": len(g)}
    rows: list[dict] = []

    def add(quantity: str, columns: Mapping, candidate: float = math.nan) -> None:
        rows.append({**base, "quantity": quantity, "candidate": candidate, **columns})

    def rate(column: str, nominal: bool, use=None) -> dict:
        event = 1.0 - num(column) if column == "covered" else num(column)
        out = rate_columns(event, ok, use, undecided_events=use is not None)
        return {**out, **label_columns(out["lo"], out["hi"], cell.cls, out["n"])} if nominal else out

    boot = (method, pair) in D.boot_rows(cell)
    truth = num("truth")
    if method != PIG50:
        use = ok & np.isfinite(num("rhohat"))
        add("mean_rhohat", {**mean_columns(num("rhohat")[use]), **failed})
        add("bias", {**mean_columns(num("rhohat")[use] - truth[use]), **failed})
        use = ok & np.isfinite(num("z_hat"))
        add("rmse_z", {**rms_columns(num("z_hat")[use] - np.arctanh(truth[use])), **failed})
        add("sd_z", {**sd_columns(num("z_hat")[use]), **failed})
    add("failure", share_columns(~ok))
    decisions = decisions_of(cell, pair, method)
    for quantity, column, nominal in decisions:
        add(quantity, rate(column, nominal))
    if method == "N1":
        add("orthogonal", rate("orthogonal", False))
    if method in ESTIMATORS or method == "MoM":
        add("clipped", rate("clipped", False))
    if method in ESTIMATORS:
        for name in ("rel_x", "rel_y", "deff", "se_0"):
            add(f"mean_{name}", {**mean_columns(num(name)[ok]), **failed})
    if boot or method in (PIG50, "N3"):
        se = num("se_z" if method == "N3" else "se_boot")
        add("rms_se", {**rms_columns(se[ok]), **failed})
        add("se_sd_ratio", {**ratio_columns(se[ok], num("z_hat")[ok], D.mcboot_label(cell)), **failed})
    if not boot:
        return rows
    for axis in ("x", "y"):
        add(f"mean_rel_star_{axis}", {**mean_columns(num(f"rel_star_{axis}_all")[ok]), **failed})
        add(f"rel_star_diff_{axis}", {**mean_columns((num(f"rel_star_{axis}_all") - num(f"rel_{axis}"))[ok]),
                                      **failed})
    kappa_cell = cell.rho == 0 and cell.arm in KAPPA_ARMS and method == cell.estimator
    for r in D.FLOOR_CANDIDATES:
        a = np.asarray(rules.assessable(g, ENTRY_OF[method], r), dtype=bool)
        with np.errstate(invalid="ignore"):          # a missing rel^ is counted under the reliability reason
            below = ~(num("rel_x") >= max(r, REL_MIN[method][0])) | ~(num("rel_y") >= max(r, REL_MIN[method][1]))
            excluded = num("n_relstar_any") > MAX_EXCLUDED
        add("not_assessable", share_columns(~a), r)
        add("not_assessable_rel", share_columns(below), r)
        add("not_assessable_relstar", share_columns(excluded), r)
        for quantity, column, nominal in decisions:
            add(quantity + ASSESSABLE, rate(column, nominal, a), r)
        if kappa_cell and cell.level >= r - 1e-9:
            expected = None if sizes is None else rules.expected_count(cell, r, sizes)
            if expected is not None:
                add("expected_count", {"value": float(expected)}, r)
            add("assessable_count", {"n": int(a.sum()), "n_failed": int((a & ~ok).sum()), "value": float(a.sum())}, r)
            use = a & ok
            ratio, n = kappa_ratio(num("z_hat")[use], num("se_boot")[use], num("se_0")[use])
            add("kappa_ratio", {"n": n, "n_failed": int((a & ~ok).sum()), "value": ratio}, r)
        if cell.rho == 0:
            add("tost_power_realised", power_columns(num("eq_claim_a3"), ok, a), r)
            with np.errstate(invalid="ignore"):
                use = a & ok & (num("se_0") > 0)
            add("tost_power_projected", {**mean_columns(gate.tost_power(num("se_0")[use])),
                                         "n_failed": int((a & ~ok).sum())}, r)
    return rows


def metrics_rows(cell: D.Cell, f: pd.DataFrame, sizes=None) -> list[dict]:
    """The rows of the metrics table for a cell, from its record rows ``f``: pair by pair, the methods in their
    stored order (``design.rows``); a method without a row is left out."""
    groups = {key: g for key, g in f.groupby(["method", "unit"], sort=False)}
    rows: list[dict] = []
    for method, pair in D.rows(cell):
        g = groups.get((method, pair))
        if g is not None:
            rows += method_rows(cell, pair, method, g, sizes)
    return rows


def kappa_sets(r: float, cells: Iterable[D.Cell], sizes) -> tuple[tuple[D.Unit, ...], ...]:
    """The units of ``assoc.kappa_se_rule`` at candidate ``r``, one set per estimator: P (the rho = 0 boot cells of
    arms A, F, G and H, each arm-H pair) and P-latent (the rho = 0 arm-E boot cells, every prevalence); a unit
    holds the cell object given in ``cells`` where one has its id (its R enters E_c)."""
    s = rules.as_sizes(sizes)
    given = {c.cell_id: c for c in cells}
    out = []
    for units in (D.kappa_cells(r, s.e4, s.J_main), D.kappa_latent_cells(r, POOL_PI_MIN)):
        out.append(tuple(dataclasses.replace(u, cell=given.get(u.cell.cell_id, u.cell)) for u in units))
    return tuple(out)


def pool_rows(companion: pd.DataFrame, cells: Iterable[D.Cell], complete: Iterable[str], sizes) -> list[dict]:
    """The rows of the metrics table for the level pools of ``assoc.kappa_se_rule``, per candidate r and estimator
    (:func:`kappa_sets`): every pool of ``rules.level_pools`` (a design level at which some cell has E_c < 50, with
    every cell of that level), whose cells are all complete.  Cell id: the pool label; ``expected_count``: the sum
    of the unrounded E_c; ``assessable_count``: the replicates assessable at r summed over the pool's units (an
    arm-H cell counts once per pair), with the failures among them; ``kappa_ratio``: max{SD(u), RMS(v)} over the
    values u, v of all its units (``rules.kappa_values``: assessable, 'ok', both finite), SD with n - 1.  R is the
    number of rows of the pool's units.  No row without ``sizes``."""
    if sizes is None:
        return []
    cells, complete = list(cells), set(complete)
    table, rows = None, []
    for r in D.FLOOR_CANDIDATES:
        for units in kappa_sets(r, cells, sizes):
            expected = [(u, rules.expected_count(u.cell, r, sizes)) for u in units]
            for pool in rules.level_pools(expected):
                if any(u.cell.cell_id not in complete for u in pool.members):
                    continue
                table = rules.as_table(companion) if table is None else table
                values = [rules.kappa_values(table, u, r) for u in pool.members]
                u = np.concatenate([v.u[v.has] for v in values])
                v = np.concatenate([v.v[v.has] for v in values])
                n = int(u.size)
                ratio = (max(float(np.std(u, ddof=1)), float(np.sqrt(np.mean(np.square(v))))) if n >= 2
                         else math.nan)
                base = {"cell_id": pool.label, "pair": "", "method": pool.members[0].method,
                        "class": pool.members[0].cell.cls, "R": sum(val.R for val in values), "candidate": r}
                failed = sum(val.n_failed for val in values)
                n_a = sum(val.n_assessable for val in values)
                rows += [{**base, "quantity": "expected_count", "value": float(pool.expected)},
                         {**base, "quantity": "assessable_count", "n": n_a, "n_failed": failed, "value": float(n_a)},
                         {**base, "quantity": "kappa_ratio", "n": n, "n_failed": failed, "value": ratio}]
    return rows


# ----------------------------------------------------------------------------
# The summary table
# ----------------------------------------------------------------------------


def _partner(cell: D.Cell) -> D.Cell:
    """The arm-A cell with the rho and the reliabilities of an arm-D cell at omega = 0."""
    return next(a for a in D.cells() if a.arm == "A" and a.omega == 0
                and (a.rho, a.rel_x, a.rel_y) == (cell.rho, cell.rel_x, cell.rel_y))


def summary_cells() -> frozenset[str]:
    """The ids of the cells whose point rows the summary table reads beyond the companion table: the cell of
    ``orth_rate``, the arm-D cells and their arm-A cells."""
    arm_d = [c for c in D.cells() if c.arm == "D"]
    return frozenset([ORTH_CELL] + [c.cell_id for c in arm_d] + [_partner(c).cell_id for c in arm_d])


def enters(expected) -> bool:
    """A design-expected count, rounded half up to six decimals (``c4_model.round_count``), is >= 50; False
    without a count."""
    return expected is not None and c4_model.round_count(expected) >= E_C_MIN


def bias_hi(rows: pd.DataFrame, rho: float, r: float) -> tuple[float, int]:
    """|mean(rhohat) - rho| + 1.96 SD / sqrt(n) over the rows of P of one cell (companion table) that are
    assessable at candidate ``r``, have status 'ok' and a finite rhohat, and that n; NaN below 2 rows."""
    use = np.asarray(rules.assessable(rows, 10, r), dtype=bool) & (rows["status"] == OK).to_numpy()
    v = _finite(_numbers(rows["rhohat"])[use])
    if v.size < 2:
        return math.nan, int(v.size)
    return abs(float(v.mean()) - rho) + intervals.Z_MEAN * float(v.std(ddof=1)) / math.sqrt(v.size), int(v.size)


def shared_difference(pairs: Sequence[tuple[np.ndarray, np.ndarray]]) -> dict:
    """The mean over the cell pairs (values of an arm-D cell, values of its arm-A cell) of the difference of
    the two means, with lo and hi = the mean -+ 1.96 sqrt(sum of the squared MC SEs of all means) / the number
    of pairs (MC SE = SD / sqrt(n), SD with n - 1); n = the number of pairs; NaN when a cell has fewer than 2
    values."""
    k = len(pairs)
    out = {"n": k, "value": math.nan, "lo": math.nan, "hi": math.nan}
    cells = [_finite(v) for pair in pairs for v in pair]
    if not k or any(v.size < 2 for v in cells):
        return out
    differences = [float(cells[2 * i].mean() - cells[2 * i + 1].mean()) for i in range(k)]
    half = intervals.Z_MEAN * math.sqrt(math.fsum(float(v.var(ddof=1)) / v.size for v in cells)) / k
    out["value"] = math.fsum(differences) / k
    out["lo"], out["hi"] = out["value"] - half, out["value"] + half
    return out


def orth_rows(kept: Mapping[str, pd.DataFrame], complete: Iterable[str]) -> list[dict]:
    """``orth_rate``: N1's 'orthogonal' rate in :data:`ORTH_CELL` with its Clopper-Pearson interval."""
    if ORTH_CELL not in complete:
        return []
    g = kept[ORTH_CELL]
    g = g[g["method"] == "N1"]
    c = rate_columns(_numbers(g["orthogonal"]), (g["status"] == OK).to_numpy())
    return [{"quantity": ORTH_RATE, "cell": ORTH_CELL, "n": c["n"], "x": c["x"], "value": c["value"], "lo": c["lo"],
             "hi": c["hi"], "status": COMPLETE}]


def claim_band_rows(companion: pd.DataFrame, complete: Iterable[str]) -> list[dict]:
    """``claim_band_eq_rate``, one row per candidate r whose pool is complete: the pooled equivalence-claim rate
    of criterion (iv) of ``assoc.reliability_floor_rule`` over the replicates assessable at r, as the rule reads
    it (``rules.claim_band``: a failure counts as an event; Korn-Graubard limits when the pool holds arm-H units,
    Clopper-Pearson otherwise), with the label of ``shared.bradley_rule`` ('not resolved at R = <n>' in place of
    'unclear' below 1,000; 'none' without limits).  value, lo and hi are NaN at n = 0."""
    complete, rows = set(complete), []
    for r in D.FLOOR_CANDIDATES:
        pool = next(p for p in D.floor_pools(r) if p.criterion == "iv")
        ids = {u.cell.cell_id for u in pool.units}
        if not ids <= complete:
            continue
        read = rules.claim_band(companion[companion["cell_id"].isin(ids)], r).columns
        n = int(read["n"])
        value, lo, hi = ((float(read[k]) for k in ("rate", "lower", "upper")) if n else (math.nan,) * 3)
        rows.append({"quantity": CLAIM_BAND, "candidate": r, "n": n, "x": int(read["x"]), "value": value, "lo": lo,
                     "hi": hi, "label": summary.class_wording(summary.bradley_label(lo, hi), CLASS_OF_POOL, n),
                     "status": COMPLETE})
    return rows


def bias_rows(companion: pd.DataFrame, cells: Iterable[D.Cell], complete: Iterable[str], sizes) -> list[dict]:
    """``bias_max_hi``, one row per candidate r: the largest :func:`bias_hi` over the cells with the bootstrap of
    arms A and F whose design min(rel_X, rel_Y) >= r and whose design-expected assessable count at r
    (``rules.expected_count``), rounded to six decimals, is >= 50, each over its replicates assessable at r; the
    cell at which it is attained in ``cell`` (the first cell id in code-point order on a tie) and the n of that
    cell.  NaN and 'none' when no cell qualifies or has a value.  A candidate with a qualifying cell that is not
    complete has no row; without ``sizes`` there is no row."""
    if sizes is None:
        return []
    complete, given = set(complete), {c.cell_id: c for c in cells}
    grid = sorted((given.get(c.cell_id, c) for c in D.cells() if c.boot and c.arm in BIAS_ARMS),
                  key=lambda c: c.cell_id)
    p_rows = companion[companion["method"] == "P"]
    by_cell = {cid: g for cid, g in p_rows[p_rows["cell_id"].isin({c.cell_id for c in grid})].groupby("cell_id")}
    rows = []
    for r in D.FLOOR_CANDIDATES:
        qualifying = [c for c in grid if c.level >= r - 1e-9 and enters(rules.expected_count(c, r, sizes))]
        if any(c.cell_id not in complete for c in qualifying):
            continue
        best, at, n_at = math.nan, NONE, None
        for c in qualifying:
            value, n = bias_hi(by_cell[c.cell_id], c.rho, r) if c.cell_id in by_cell else (math.nan, 0)
            if math.isfinite(value) and not value <= best:      # the first cell keeps a tie
                best, at, n_at = value, c.cell_id, n
        rows.append({"quantity": BIAS_MAX_HI, "candidate": r, "cell": at, "n": n_at, "value": best,
                     "status": COMPLETE})
    return rows


def shared_rows(kept: Mapping[str, pd.DataFrame], complete: Iterable[str]) -> list[dict]:
    """``shared_rel_diff`` (the mean rel^_Y of P in each of the 6 arm-D cells against its arm-A cell) and
    ``shared_rho_diff`` (the mean rhohat of P over the replicates with both rel^ > 0, in the 2 arm-D cells at
    rho = 0.5), by :func:`shared_difference`; a quantity with a cell that is not complete has no row."""
    complete = set(complete)

    def rel_y(g: pd.DataFrame) -> np.ndarray:
        return _numbers(g["rel_y"])[(g["status"] == OK).to_numpy()]

    def rhohat(g: pd.DataFrame) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            use = (g["status"] == OK).to_numpy() & (_numbers(g["rel_x"]) > 0) & (_numbers(g["rel_y"]) > 0)
        return _numbers(g["rhohat"])[use]

    arm_d = [c for c in D.cells() if c.arm == "D"]
    rows = []
    for quantity, chosen, values in ((SHARED_REL, arm_d, rel_y),
                                     (SHARED_RHO, [c for c in arm_d if c.rho == SHARED_RHO_AT], rhohat)):
        pairs = [(c.cell_id, _partner(c).cell_id) for c in chosen]
        if not pairs or any(i not in complete for pair in pairs for i in pair):
            continue
        of = {i: kept[i][kept[i]["method"] == "P"] for pair in pairs for i in pair}
        rows.append({"quantity": quantity, **shared_difference([(values(of[d]), values(of[a])) for d, a in pairs]),
                     "status": COMPLETE})
    return rows


def summary_rows(companion: pd.DataFrame, kept: Mapping[str, pd.DataFrame], cells: Iterable[D.Cell],
                 complete: Iterable[str], sizes=None) -> list[dict]:
    """The rows of the summary table: ``companion`` the companion table of the complete cells, ``kept`` the
    record rows of P and N1 of the cells of :func:`summary_cells`, ``complete`` the ids of the complete cells."""
    complete = set(complete)
    return (orth_rows(kept, complete) + claim_band_rows(companion, complete)
            + bias_rows(companion, cells, complete, sizes) + shared_rows(kept, complete))


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------


def frame(name: str, rows) -> pd.DataFrame:
    """The table ``name`` of ``rows`` (a list of dicts or a frame) with its columns in their fixed order: a text
    without a value is empty, counts and flags are nullable integers, ``replicate`` an integer, every other
    column a float.  The calibration table is text as it was stored."""
    columns = COLUMNS[name]
    given = list(rows.columns) if isinstance(rows, pd.DataFrame) else sorted({k for row in rows for k in row})
    unknown = [c for c in given if c not in columns]
    if unknown:
        raise ValueError(f"{name} has no columns {unknown}")
    out = rows.reindex(columns=columns) if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, columns=columns)
    out = out.reset_index(drop=True)
    for c in columns:
        if c in TEXT or name == CALIBRATION:
            col = out[c].astype(object)
            out[c] = col.where(col.notna(), "").astype(str)
        elif c == "replicate":
            out[c] = out[c].astype(np.int64)
        elif c in INTEGERS or c in FLAGS:
            out[c] = pd.to_numeric(out[c], errors="coerce").round().astype("Int8" if c in FLAGS else "Int64")
        else:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    return out


def calibration(root) -> pd.DataFrame:
    """The calibration table stored under ``<root>/params/`` (``replicate.write_calibration``), every value as
    the text of the file; without the file a table without rows."""
    _, path = RP.calibration_paths(root)
    if not path.exists():
        return frame(CALIBRATION, [])
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def build(root, cells: Iterable[D.Cell], sizes=None) -> dict[str, pd.DataFrame]:
    """Every table of the module from the records under ``root`` (the output folder of the C4 simulation, a
    folder named ``assoc``): table name without extension -> frame, in the order of :data:`TABLES`, then
    ``incomplete`` (:func:`incomplete`).

    ``cells``: the cells of the grid to read (``design.cells`` on the sizes of the structures).  A cell short of
    its R is in no table.  ``sizes``: the sizes of the structures as ``rules.expected_count`` takes them
    (``rules.Sizes``, or J -> (|E4(J)|, P_T, P_G)); without them the rows ``expected_count``, the level pools
    and ``bias_max_hi`` are not written.  Each store is read once; the metrics rows of the cells come first, in
    the order of ``cells``, then those of the level pools."""
    cells = list(cells)
    lacking = incomplete(root, cells)
    short = set(lacking["cell_id"])
    done = [c for c in cells if c.cell_id not in short]
    wanted = summary_cells()
    parts, metric_rows, kept = [], [], {}
    for c in done:
        f = read_cell(root, c)
        parts.append(companion_rows(c, f))
        metric_rows += metrics_rows(c, f, sizes)
        if c.cell_id in wanted:
            kept[c.cell_id] = f.loc[f["method"].isin(("P", "N1")), _KEPT].reset_index(drop=True)
    parts = [p for p in parts if len(p)]
    companion = frame(REPLICATES, pd.concat(parts, ignore_index=True) if parts else [])
    companion = companion.sort_values(["cell_id", "pair", "replicate", "method"], kind="stable", ignore_index=True)
    complete = {c.cell_id for c in done}
    metric_rows += pool_rows(companion, cells, complete, sizes)
    return {REPLICATES: companion, METRICS: frame(METRICS, metric_rows),
            SUMMARY: frame(SUMMARY, summary_rows(companion, kept, cells, complete, sizes)),
            CALIBRATION: calibration(root), INCOMPLETE: lacking}


def write_tables(root, out_dir=None, cells: Iterable[D.Cell] | None = None, *, sizes=None,
                 built: Mapping[str, pd.DataFrame] | None = None) -> list[Path]:
    """Write every table of :func:`build` as ``<name>.csv`` (plain CSV, line feed line ends, floats in shortest
    round-trip form) and return the paths in the order of :data:`TABLES`.  A table without a row is written with
    its header only.  The folder is ``out_dir``, else ``data/sagmb/tables`` for the default root and
    ``<root>/tables`` for any other root (:func:`tables_dir`).  ``built``: the result of a :func:`build` already
    made (``cells`` and ``sizes`` are then not read); otherwise ``build(root, cells, sizes)``.  The frame
    ``incomplete`` is not a table and is not written."""
    if built is None:
        if cells is None:
            raise ValueError("write_tables needs the cells to read, or the tables already built")
        built = build(root, cells, sizes)
    folder = tables_dir(root, out_dir)
    written = []
    for name in TABLES:
        table = built.get(name)
        if table is not None:
            folder.mkdir(parents=True, exist_ok=True)
            written.append(folder / f"{name}.csv")
            table.to_csv(written[-1], index=False, lineterminator="\n")
    return written
