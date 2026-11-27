"""The three switching rules of the C2 simulation study, as functions of the switch tables.

The frozen plan fixes three settings of the real-data analysis of component C2 from the simulation results
(``sim.switch_register`` entries 4 to 6), applied in this order:

4. :func:`lambda_window`, ``app.leadlag_lambda`` in {0.05, 0.1, 0.2} (``leadlag.lambda_rule``; protected value
   0.1, the window planned first).  A candidate L' in {0.05, 0.2} qualifies only if, in the gene-split cells of
   the global-test design, (a) the 2.5% percentile of [the minimum over H1_0.02, H1_0.05 and H1_0.10 of M10's
   power at L' minus the same minimum at 0.1] over 2,000 paired resamples of the datasets is > 0, (b) in each of
   H0_null, H0_late and H0_select the 97.5% percentile of [M10's rejection rate at L' minus that at 0.1] over the
   same resamples is < 0.025, and no null cell vetoes: a Clopper-Pearson 95% lower limit > 0.075 of the rejection
   rate at L'.  If both candidates qualify, the one with the larger lower limit in (a) is chosen, a tie going to
   0.05.
5. :func:`m7_calls`, ``app.leadlag_m7_calls`` for B_plasma in {'calls', 'descriptive'} (``leadlag.m7_calls_rule``;
   protected value 'descriptive').  'calls' only if (i) the lineage passes ``leadlag.donor_rule`` in the reference
   run (B_plasma does, a constant here; mono_macro and AT2_AT1 do not and are 'descriptive' by this clause), (ii)
   the non-coverage of the oriented truth by the M7 95% interval, pooled over the screened delay-0 pairs of
   mimic_B_plasma, has a Korn-Graubard 95% upper limit <= 0.075, and (iii) no veto cell has a Korn-Graubard 95%
   lower limit > 0.075: the 8 mechanism x profile cells of that pool and the same pool in fullmimic_B_plasma.
6. :func:`theta_s_role`, ``app.leadlag_theta_s_role`` for B_plasma in {'tested', 'descriptive'}
   (``leadlag.theta_s_rule``; protected value 'descriptive').  'tested' only if rule 5 gives 'calls', (i) the
   non-coverage of the oriented theta_S truth by the M8 95% interval, pooled over the landmark pool of
   mimic_B_plasma, has a Korn-Graubard 95% upper limit <= 0.075, and (ii) none of the 4 pulse-profile cells of
   that pool has a Korn-Graubard 95% lower limit > 0.075.  Its cells are evaluated and written whatever rule 5
   gives; the landmark pairs with a sigmoid design TF are a reported row.

Rules 5 and 6 read only the rows at the window that rule 4 gives (0.1 when rule 4 is unevaluable).

Counting (``sim.switch_rules`` (ii), ``shared.mc_interval``).  Rule 4 compares the candidate with the default on
a power gain and on a difference of error rates, so a dataset whose M10 failed at a window counts against the
candidate (:func:`coded`): a failure at L' is a rejection in a null cell and a non-rejection in an alternative
cell; a failure at 0.1 is a non-rejection in a null cell and a rejection in an alternative cell.  The veto reads
the rate at L' alone: x = rejections + failures over all datasets.  Rules 5 and 6: per dataset x_r = the pairs
not covered (a pair that is not estimable counts as not covered) plus the failed pairs, among the m_r tests of
the cell in the dataset (failed pairs included); the rate is sum x_r / sum m_r with the Korn-Graubard interval
(``sagmb.sim.intervals.korn_graubard``, the dataset as the replicate).  The rates without the failed pairs and
without the pairs that are not estimable are printed next to it.  A veto cell without an interval (no test, or
fewer than 2 datasets with a test) does not veto.

The paired resampling of rule 4 (:func:`resampled_sums`).  One generator per candidate, from the stream
``switch.leadlag_lambda.<L'>.mcboot`` (:func:`stream`: ``switch.leadlag_lambda.0.05.mcboot`` and
``switch.leadlag_lambda.0.2.mcboot``).  Resample b = 0, ..., 1,999, in this order: for each cell in the order
H0_null, H0_late, H0_select, H1_0.02, H1_0.05, H1_0.10, n indices ``integers(0, n, size=n)`` into its n datasets
sorted by replicate, drawn with replacement.  The datasets a resample draws in a cell serve both windows of a
paired difference, and resample b serves conditions (a) and (b).  A power or rate is the sum of the coded
decisions over the drawn datasets divided by n; the limits are the 0.025 and 0.975 quantiles of the 2,000 values
by numpy's default linear rule.

Unevaluable entries (``sim.switch_register`` r_check, ``sim.leadlag_metrics``).  An entry keeps its protected
value with the outcome 'unevaluable' and the reason when a named or veto cell that it reads has no row in the
tables (rule 4: a cell without rows at one of the three windows, or whose datasets differ between the windows),
or when a named cell has n_decided below half its R (the decided-fraction clause; veto cells are exempt).  The
rows that could be computed keep their counts, limits and pass.  No rule raises on missing rows or tables.  Rule
6 is evaluated on its own cells also when rule 5 is unevaluable (its value is then 'descriptive').

Tables read, as the summary-table stage writes them.

``sim_leadlag_switch_paired`` (:data:`PAIRED_COLUMNS`): one row per ``cell`` (H0_null, H0_late, H0_select,
H1_0.02, H1_0.05, H1_0.10), ``replicate`` and ``window`` (0.05, 0.1, 0.2) with the M10 ``decision`` (0 or 1;
empty when failed) and ``failed`` (0 or 1), gene-split mode.  A row without a decision counts as failed.

``sim_leadlag_switch_pooled`` (:data:`POOLED_COLUMNS`): one row per ``entry`` (5 or 6), ``cell_id``, ``role``,
``design``, ``window`` and ``replicate`` with ``x`` (the pairs with a decision that are not covered, a pair that
is not estimable counted), ``m`` (the tests: pairs with a decision plus failed pairs), ``n_not_estimable`` and
``n_failed``; a dataset without a test has a row with m = 0.  The table also holds ``n_no_truth``, the decided
pairs of the pool without a truth to be judged against: they are no tests, they are outside ``m``, and no rule
reads the column.

=====  ==========================================================  ========  ==================
entry  cell_id                                                     role      design
=====  ==========================================================  ========  ==================
5      pool                                                        named     mimic_B_plasma
5      <mechanism>.<profile>, 8 cells (M_ident.sigmoid, ...)       veto      mimic_B_plasma
5      fullmimic                                                   veto      fullmimic_B_plasma
6      landmark_pool                                               named     mimic_B_plasma
6      <mechanism>.pulse, 4 cells                                  veto      mimic_B_plasma
6      landmark_sigmoid                                            reported  mimic_B_plasma
=====  ==========================================================  ========  ==================

``sim_leadlag_switch_inputs`` (:data:`INPUT_COLUMNS`): one row per ``entry``, ``cell_id``, ``role``, ``method``,
``window`` and ``decision`` with the integer counts.  Every count and limit of a rule is recomputed from the
companion tables; of this table a rule reads only ``R`` of a named or veto cell, as the number of datasets when
it exceeds the number of datasets in the companion table (optional: without the table R is that number).

Each rule is a pure function of the tables it is given and returns a :class:`Result`: the value, the protected
value, the outcome word and its reason, the rows read with their counts and limits, and the
operating-characteristic figures that are a function of the counts as run, by binomial arithmetic
(``Result.oc``).  Rule 4: per null cell P(veto | size 0.05) and P('calibrated' | size 0.05) at its datasets
(6.2e-9 and 0.909 at 1,085).  Rules 5 and 6, at the Korn-Graubard effective sizes as run, rounded half up to an
integer (:func:`effective_count`): P(pooled pass) at a non-coverage of 0.05 and of 0.075, P(no veto) and their
product (0.9986, 0.021 and 0.998 for rule 5 and 0.937 for rule 6 at the effective sizes that the register
plans).  The figures of entry 4 that rest on the law of the two windows' decisions are not recomputed; the
decision correlation phi of each null cell, which indexes them, is printed in the note of its row of condition
(b).  :func:`evaluate` applies the rules in order and :func:`write` writes ``sim_leadlag_switch_outcomes.csv``
(:data:`COLUMNS`): one row per clause, candidate and cell, every row with the value, the outcome and the reason
of its rule.  ``role`` is 'named' or 'veto' on the rows of the cells that a criterion reads and empty elsewhere;
on a veto row ``pass`` reads 'fail' when the cell vetoes.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``): ``leadlag.lambda_rule``, ``leadlag.m7_calls_rule``,
``leadlag.theta_s_rule``; ``sim.switch_register`` (entries 4 to 6, input and companion tables, outputs);
``sim.leadlag_switch_inputs``; ``sim.leadlag_mc_ci`` (the limits that the rules compute); ``sim.switch_rules``
(ii), (iii) and (v); ``shared.mc_interval``; ``sim.leadlag_metrics`` (the columns that its macros read).

Not in this module: content hashes, decision-log rows, the comparison of R with the register, the check that a
row of another window is not read, the reading of the donor-rule outcome from a file.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from sagmb import common
from sagmb.sim import intervals, labels, summary
from sagmb.sim.leadlag import design as D

# the tables read and written (names of sim.leadlag_switch_inputs) and the columns read from each
SWITCH_INPUTS, POOLED, PAIRED = "sim_leadlag_switch_inputs", "sim_leadlag_switch_pooled", "sim_leadlag_switch_paired"
OUTCOMES = "sim_leadlag_switch_outcomes"
INPUT_COLUMNS = ("entry", "cell_id", "role", "window", "R")
POOLED_COLUMNS = ("entry", "cell_id", "role", "design", "window", "replicate", "x", "m", "n_not_estimable",
                  "n_failed")
PAIRED_COLUMNS = ("cell", "replicate", "window", "decision", "failed")

BOUND = 0.075                       # the bound of the three rules: 1.5 times the nominal rate 0.05
MARGIN = 0.025                      # leadlag.lambda_rule (b): the rate at L' exceeds that at 0.1 by less than this
ALPHA = 0.05                        # the nominal size of M10 and the nominal non-coverage of a 95% interval
DECIDED_MIN = 0.5                   # sim.switch_rules (ii): a named cell below this decided fraction is not read

WINDOWS = tuple(float(w) for w in D.WINDOWS)                            # 0.05, 0.1, 0.2
DEFAULT = float(D.LAMBDA_DEFAULT)                                       # the protected value of entry 4
CANDIDATES = tuple(w for w in WINDOWS if w != DEFAULT)                  # L': 0.05, then 0.2
M10 = "m10"                                                             # the global-test design
NULL_CELLS = tuple(c.key_name for c in D.M10_CELLS if c.null)           # H0_null, H0_late, H0_select
ALT_CELLS = tuple(c.key_name for c in D.M10_CELLS if not c.null)        # H1_0.02, H1_0.05, H1_0.10
M10_CELLS = NULL_CELLS + ALT_CELLS                                      # the order of the draws of a resample

# cell ids of the pooled table
POOL, FULLMIMIC = "pool", "fullmimic"
LANDMARK_POOL, LANDMARK_SIGMOID = "landmark_pool", "landmark_sigmoid"
M7_VETO_CELLS = tuple(f"{m}.{p}" for p in D.PROFILES for m in D.DELAY0) + (FULLMIMIC,)
PULSE_CELLS = tuple(f"{m}.pulse" for m in D.DELAY0)
NAMED, VETO, REPORTED = "named", "veto", "reported"                     # roles of the switch tables

# register entry -> (rule key, app key); the protected value of each entry
ENTRY = {4: (D.RULES[4], "app.leadlag_lambda"), 5: (D.RULES[5], "app.leadlag_m7_calls"),
         6: (D.RULES[6], "app.leadlag_theta_s_role")}
CALLS, TESTED, DESCRIPTIVE = "calls", "tested", "descriptive"
PROTECTED = {4: DEFAULT, 5: DESCRIPTIVE, 6: DESCRIPTIVE}
LINEAGE = "B_plasma"                # the lineage for which rules 5 and 6 are evaluated
# leadlag.m7_calls_rule (i), the donor-rule outcome of the reference run: (passes, donors that meet the rule, donors)
DONOR_RULE = {"B_plasma": (True, 11, 16), "mono_macro": (False, 6, 12), "AT2_AT1": (False, 2, 4)}

EVALUATED, UNEVALUABLE = "evaluated", "unevaluable"                     # outcome words of sim.switch_register
PASS, FAIL = "pass", "fail"
ABSENT = "no row in the tables"
CP, KG, BOOT = "Clopper-Pearson", "Korn-Graubard, dataset clusters", "paired dataset bootstrap"

# clauses (the column 'clause' of the outcomes table)
C_ENTRY, C_CANDIDATE, C_A, C_B, C_VETO, C_REPORTED = "entry", "candidate", "(a)", "(b)", "veto", "reported"
C_OC = "operating characteristic"
C_DONOR, C_POOLED_M7, C_VETO_M7 = "(i)", "(ii)", "(iii)"                # entry 5
C_CALLS, C_POOLED_M8, C_VETO_M8 = "rule 5", "(i)", "(ii)"               # entry 6

# the operating-characteristic figures, by name (the column 'decision' of their rows)
OC_VETO = "P(veto | size 0.05)"
OC_CALIBRATED = "P('calibrated' | size 0.05)"
OC_POOLED_NOMINAL = "P(pooled pass | non-coverage 0.05)"
OC_POOLED_BOUND = "P(pooled pass | non-coverage 0.075)"
OC_NO_VETO = "P(no veto | non-coverage 0.05 in every veto cell)"
OC_CALLS_NOMINAL = "P('calls' | non-coverage 0.05 in every cell)"
OC_CALLS_BOUND = "P('calls' | non-coverage 0.075 in every cell)"
OC_TESTED_NOMINAL = "P('tested' | 'calls', non-coverage 0.05 in every cell)"

COLUMNS = ["entry", "rule", "app_key", "clause", "candidate", "design", "cell_id", "role", "decision", "window", "R",
           "n_decided", "n_untestable", "n_tests", "n_failed", "n_events", "n_not_estimable", "x", "n",
           "decided_fraction", "rate", "rate_without_failures", "rate_without_not_estimable", "estimate", "interval",
           "lower", "upper", "n_eff", "design_effect", "criterion", "pass", "status", "note",
           "operating_characteristic", "value", "outcome", "reason"]
INTEGERS = ("entry", "R", "n_decided", "n_untestable", "n_tests", "n_failed", "n_events", "n_not_estimable", "x", "n")
FLOATS = ("window", "decided_fraction", "rate", "rate_without_failures", "rate_without_not_estimable", "estimate",
          "lower", "upper", "n_eff", "design_effect", "operating_characteristic")
TEXT = ("clause", "candidate", "design", "cell_id", "role", "decision", "interval", "criterion", "pass", "status",
        "note")


@dataclass(frozen=True, eq=False)
class Result:
    """The outcome of one rule.

    ``value``: the setting (entry 4: the float 0.05, 0.1 or 0.2; entry 5: 'calls' or 'descriptive' for B_plasma;
    entry 6: 'tested' or 'descriptive' for B_plasma; ``detail['members']`` holds the value of every lineage).
    ``protected``: the value that an unevaluable rule takes.  ``outcome``: 'evaluated' or 'unevaluable' (then
    ``value`` is the protected one and ``reason`` says why; ``detail['missing']`` lists the reasons).  ``rows``:
    the rows read and the clauses, with the columns :data:`COLUMNS`.  ``detail``: the counts, limits and clause
    results by name (see each rule).  ``oc``: the operating-characteristic figures by name, at the counts as run.
    """
    entry: int
    rule: str
    app_key: str
    value: object
    protected: object
    outcome: str
    reason: str
    rows: pd.DataFrame = field(repr=False)
    detail: dict = field(default_factory=dict)
    oc: dict = field(default_factory=dict)

    @property
    def evaluated(self) -> bool:
        return self.outcome == EVALUATED


# ----------------------------------------------------------------------------
# Reading tables; rows of the outcomes table
# ----------------------------------------------------------------------------


def _frame(table, columns: Sequence[str], name: str) -> pd.DataFrame | None:
    """A table as a DataFrame; None when it is not given or has no row.  A table without one of the columns
    read is an error."""
    if table is None:
        return None
    t = table if isinstance(table, pd.DataFrame) else pd.DataFrame(table)
    if not len(t):
        return None
    lacking = [c for c in columns if c not in t.columns]
    if lacking:
        raise ValueError(f"{name} lacks the columns {lacking}")
    return t


def _number(column: pd.Series) -> np.ndarray:
    return pd.to_numeric(column, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _at(t: pd.DataFrame, window: float) -> np.ndarray:
    """The rows of a table at a window."""
    return np.isclose(_number(t["window"]), float(window), rtol=0.0, atol=1e-9)


def _flags(values) -> np.ndarray:
    """A 0/1 column as booleans (1, True and 'true' are set; a missing value is not)."""
    text = pd.Series(values).astype(str).str.strip().str.lower()
    return text.isin(("true", "1", "1.0")).to_numpy()


def _counts(column: pd.Series, name: str) -> np.ndarray:
    """A column of counts as integers; a missing, negative or fractional value is an error."""
    v = _number(column)
    if not np.all(np.isfinite(v)) or np.any(v < 0) or np.any(v != np.round(v)):
        raise ValueError(f"{name} holds a value that is not a count")
    return v.astype(np.int64)


def _num(value) -> str:
    """A window as the tables print it: '0.05', '0.1', '0.2'."""
    return repr(float(value))


def value_text(value) -> str:
    """A value as the outcomes table prints it: a window as '0.05', '0.1' or '0.2', a word as it stands."""
    return value if isinstance(value, str) else _num(value)


def window_of(value) -> float:
    """One of the three windows, from a number or from the :class:`Result` of rule 4."""
    v = value.value if isinstance(value, Result) else value
    for w in WINDOWS:
        if math.isclose(float(v), w, rel_tol=0.0, abs_tol=1e-9):
            return w
    raise ValueError(f"a window is one of {WINDOWS}, not {v!r}")


def _stated_R(counts, entry: int, cell_id: str, role: str, window: float) -> int:
    """``R`` of the row of a cell in the input table; 0 when the table or the row is absent."""
    t = _frame(counts, INPUT_COLUMNS, SWITCH_INPUTS)
    if t is None:
        return 0
    keep = ((_number(t["entry"]) == entry) & (t["cell_id"].astype(str) == cell_id).to_numpy()
            & (t["role"].astype(str) == role).to_numpy() & _at(t, window))
    R = _number(t.loc[keep, "R"])
    R = R[np.isfinite(R)]
    return int(R.max()) if R.size else 0


def _pass(ok: bool | None) -> str:
    return "" if ok is None else PASS if ok else FAIL


def _row(entry: int, clause: str, **fields) -> dict:
    rule, app = ENTRY[entry]
    return {"entry": entry, "rule": rule, "app_key": app, "clause": clause} | fields


def _oc_rows(entry: int, figures: Mapping[str, float], **fields) -> list[dict]:
    return [_row(entry, C_OC, decision=name, operating_characteristic=p, **fields) for name, p in figures.items()]


def _table(rows: list[dict], value, outcome: str, reason: str = "") -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=COLUMNS[:-3])
    for c in INTEGERS:
        table[c] = pd.to_numeric(table[c], errors="coerce").round().astype("Int64")
    for c in FLOATS:
        table[c] = pd.to_numeric(table[c], errors="coerce").astype(float)
    for c in TEXT:
        table[c] = table[c].astype(object).where(table[c].notna(), "")
    table["value"], table["outcome"], table["reason"] = value_text(value), outcome, reason
    return table


def _result(entry: int, rows: list[dict], value, reasons: list[str], detail: dict, oc: dict | None = None) -> Result:
    """The result of an entry from its rows: the protected value and 'unevaluable' when ``reasons`` is not empty
    (the candidate rows and the entry row then read 'unevaluable' in ``status``)."""
    outcome = EVALUATED
    if reasons:
        value, outcome = PROTECTED[entry], UNEVALUABLE
    reason = "; ".join(reasons)
    table = _table(rows, value, outcome, reason)
    if reasons:
        table.loc[table["clause"].isin((C_ENTRY, C_CANDIDATE)), "status"] = UNEVALUABLE
    rule, app = ENTRY[entry]
    return Result(entry, rule, app, value, PROTECTED[entry], outcome, reason, table,
                  detail | {"missing": tuple(reasons)}, dict(oc or {}))


def _low(name: str, n_decided: int, R: int) -> list[str]:
    """The reason of the decided-fraction clause for a named cell, or none: n_decided below half of R."""
    if 2 * n_decided < R:
        return [f"{name}: n_decided {n_decided} of R {R} (decided fraction below {DECIDED_MIN})"]
    return []


# ----------------------------------------------------------------------------
# Binomial arithmetic of the operating characteristics
# ----------------------------------------------------------------------------


def effective_count(n_eff: float) -> int:
    """An effective size as the integer n of the binomial arithmetic: rounded half up."""
    return int(math.floor(float(n_eff) + 0.5))


def p_pass(n_eff: float, rate: float, bound: float = BOUND) -> float:
    """P(a rate passes an upper-limit criterion) when its true value is ``rate``: P(Bin(n, rate) <= the largest
    count whose Clopper-Pearson upper limit is <= ``bound``), n = :func:`effective_count` of ``n_eff``."""
    n = effective_count(n_eff)
    x = intervals.max_passing_count(n, bound)
    return float(stats.binom.cdf(x, n, rate)) if x >= 0 else 0.0


def p_veto(n_eff: float, rate: float, bound: float = BOUND) -> float:
    """P(a cell vetoes) when its true rate is ``rate``: P(Bin(n, rate) >= the smallest count whose
    Clopper-Pearson lower limit is > ``bound``), n = :func:`effective_count` of ``n_eff``; 0 at n = 0."""
    n = effective_count(n_eff)
    if n <= 0:
        return 0.0
    x = intervals.min_vetoing_count(n, bound)
    return float(stats.binom.sf(x - 1, n, rate))


# ----------------------------------------------------------------------------
# Rule 4: the lag window (leadlag.lambda_rule)
# ----------------------------------------------------------------------------


class Datasets(NamedTuple):
    """The M10 decisions of one cell of the global-test design, its datasets sorted by replicate."""
    name: str                          # the name of the keys: H0_null, ..., H1_0.10
    null: bool
    replicates: np.ndarray
    reject: dict                       # window -> bool per dataset: a rejection, in a dataset without a failure
    failed: dict                       # window -> bool per dataset: M10 failed at the window
    R: int                             # datasets counted: those listed, or the R of the input table when larger

    @property
    def n(self) -> int:
        return int(self.replicates.size)


def stream(candidate: float) -> str:
    """The stream of the paired resampling of a candidate window (``leadlag.lambda_rule``):
    ``switch.leadlag_lambda.0.05.mcboot`` and ``switch.leadlag_lambda.0.2.mcboot``."""
    return labels.switch_label("leadlag_lambda", window_of(candidate))


def datasets(paired, counts=None) -> tuple[dict[str, Datasets], dict[str, str]]:
    """``(cells, absent)``: the six cells of the global-test design that the paired table holds at the three
    windows on the same datasets, by name, and for each other cell why it cannot be read ('no row in the
    tables', 'no row at window 0.2', 'the datasets differ between the windows').

    A row whose ``failed`` is set, or without a decision, is a failure; a decision other than 0 or 1 and two
    rows for one cell, dataset and window are errors.  ``counts``: the input table (optional), read for R.
    """
    t = _frame(paired, PAIRED_COLUMNS, PAIRED)
    cells: dict[str, Datasets] = {}
    absent: dict[str, str] = {}
    names = None if t is None else t["cell"].astype(str).to_numpy()
    for c in D.M10_CELLS:
        name = c.key_name
        sub = None if t is None else t[(names == c.key_name) | (names == c.name)]
        if sub is None or not len(sub):
            absent[name] = ABSENT
            continue
        reject: dict[float, np.ndarray] = {}
        failed: dict[float, np.ndarray] = {}
        reps: dict[float, np.ndarray] = {}
        for w in WINDOWS:
            at = sub[_at(sub, w)].sort_values("replicate", kind="stable")
            if at["replicate"].duplicated().any():
                raise ValueError(f"{PAIRED}: more than one row per dataset of {name} at window {_num(w)}")
            decision = _number(at["decision"])
            failed[w] = _flags(at["failed"]) | np.isnan(decision)
            if np.any(~failed[w] & (decision != 0) & (decision != 1)):
                raise ValueError(f"{PAIRED}: a decision of {name} at window {_num(w)} is not 0 or 1")
            reject[w] = (decision == 1) & ~failed[w]
            reps[w] = _counts(at["replicate"], f"{PAIRED}: replicate")
        empty = [w for w in WINDOWS if not reps[w].size]
        if empty:
            absent[name] = "no row at window " + ", ".join(_num(w) for w in empty)
        elif any(not np.array_equal(reps[w], reps[DEFAULT]) for w in CANDIDATES):
            absent[name] = "the datasets differ between the windows (" + ", ".join(
                f"{reps[w].size} at {_num(w)}" for w in WINDOWS) + ")"
        else:
            R = max([reps[DEFAULT].size] + [_stated_R(counts, 4, name, NAMED, w) for w in WINDOWS])
            cells[name] = Datasets(name, c.null, reps[DEFAULT], reject, failed, int(R))
    return cells, absent


def coded(cell: Datasets, window: float, candidate: bool) -> np.ndarray:
    """The 0/1 decisions of a cell at a window as rule 4 counts them, a failure counting against the candidate
    (``leadlag.lambda_rule``, ``sim.switch_rules`` (ii)).

    ``candidate``: the window is read as the candidate L' (True) or as the default (False).  A failure at L' is a
    rejection in a null cell and a non-rejection in an alternative cell; a failure at the default is a
    non-rejection in a null cell and a rejection in an alternative cell.
    """
    as_rejection = cell.null == bool(candidate)
    return (cell.reject[window] | (cell.failed[window] & as_rejection)).astype(np.int64)


def resampled_sums(values: Sequence[np.ndarray], label: str, B: int = summary.B_MCBOOT) -> np.ndarray:
    """Sums of per-dataset values over paired resamples of the datasets within each cell.

    ``values``: per cell an integer array of shape (n_c, k), one row per dataset in replicate order, whose k
    columns stay together (the two windows of a paired difference).  One generator ``common.rng(label)``; for
    resample b = 0, ..., B - 1 and then for each cell in the order given, ``integers(0, n_c, size=n_c)`` draws
    n_c datasets with replacement.  Returns the sums of the drawn rows, shape (B, cells, k).
    """
    values = [np.asarray(v, dtype=np.int64) for v in values]
    if not values or any(v.ndim != 2 or v.shape[0] == 0 or v.shape[1] != values[0].shape[1] for v in values):
        raise ValueError("a paired resampling needs, per cell, an array (datasets, k) with at least one dataset")
    g = common.rng(label)
    out = np.empty((int(B), len(values), values[0].shape[1]), dtype=np.int64)
    for b in range(int(B)):
        for c, v in enumerate(values):
            out[b, c] = v[g.integers(0, v.shape[0], size=v.shape[0])].sum(axis=0)
    return out


def _phi(a: np.ndarray, b: np.ndarray) -> tuple[tuple[int, int, int, int], float]:
    """The paired counts (both, first only, second only, neither) of two 0/1 series and their correlation phi
    (NaN when a margin is 0)."""
    a, b = a.astype(bool), b.astype(bool)
    both, first, second, neither = (int(v.sum()) for v in (a & b, a & ~b, ~a & b, ~a & ~b))
    margins = (both + first) * (second + neither) * (both + second) * (first + neither)
    phi = (both * neither - first * second) / math.sqrt(margins) if margins > 0 else math.nan
    return (both, first, second, neither), phi


class Candidate(NamedTuple):
    """A candidate window L' under ``leadlag.lambda_rule``."""
    window: float
    stream: str
    power: dict                        # alternative cell -> (power at L', power at the default), as counted
    gain: float                        # the minimum power at L' minus the minimum power at the default
    gain_lower: float                  # its 2.5% percentile over the resamples: the lower limit of (a)
    gain_upper: float                  # its 97.5% percentile (reported)
    increase: dict                     # null cell -> (rate at L' minus rate at the default, 2.5%, 97.5%)
    veto_rate: dict                    # null cell -> summary.Rate of the rejection rate at L' (failures: events)
    a: bool                            # (a): gain_lower > 0
    b: dict                            # null cell -> the 97.5% percentile of the increase is < 0.025
    vetoes: dict                       # null cell -> the Clopper-Pearson lower limit at L' is > 0.075

    @property
    def qualifies(self) -> bool:
        return bool(self.a and all(self.b.values()) and not any(self.vetoes.values()))


def veto_rate(cell: Datasets, window: float) -> summary.Rate:
    """The rejection rate of M10 at a candidate window in a null cell, as the veto reads it: x = rejections +
    failures over all datasets, with its Clopper-Pearson interval."""
    failed = int(cell.failed[window].sum())
    return summary.rate_interval(int(cell.reject[window].sum()), cell.n, failed, "event")


def lambda_candidate(cells: Mapping[str, Datasets], candidate: float, B: int = summary.B_MCBOOT) -> Candidate:
    """Conditions (a) and (b) and the veto of ``leadlag.lambda_rule`` for one candidate window.

    ``cells``: the six cells (:func:`datasets`).  The resamples come from :func:`resampled_sums` on
    :func:`stream` with the cells in the order of :data:`M10_CELLS` and, per dataset, the pair (decision at L',
    decision at the default) of :func:`coded`.  A power or rate of a resample is its sum divided by the number of
    datasets of the cell; the gain of a resample is the minimum power over the alternative cells at L' minus the
    minimum at the default; the increase in a null cell is (sum at L' - sum at the default) / n.
    """
    w = window_of(candidate)
    label = stream(w)
    pairs = {name: np.column_stack([coded(cells[name], w, True), coded(cells[name], DEFAULT, False)])
             for name in M10_CELLS}
    sums = resampled_sums([pairs[name] for name in M10_CELLS], label, B)
    n = {name: cells[name].n for name in M10_CELLS}
    k0 = len(NULL_CELLS)
    alt_n = np.array([n[name] for name in ALT_CELLS], dtype=float)
    power = sums[:, k0:, :] / alt_n[None, :, None]                      # (B, alternative cells, 2)
    gains = power[:, :, 0].min(axis=1) - power[:, :, 1].min(axis=1)
    observed = {name: (int(pairs[name][:, 0].sum()) / n[name], int(pairs[name][:, 1].sum()) / n[name])
                for name in ALT_CELLS}
    gain = min(p[0] for p in observed.values()) - min(p[1] for p in observed.values())
    gain_lower, gain_upper = (float(q) for q in np.quantile(gains, [0.025, 0.975]))
    increase, veto, b, vetoes = {}, {}, {}, {}
    for j, name in enumerate(NULL_CELLS):
        diffs = (sums[:, j, 0] - sums[:, j, 1]) / n[name]
        lower, upper = (float(q) for q in np.quantile(diffs, [0.025, 0.975]))
        increase[name] = (int(pairs[name][:, 0].sum() - pairs[name][:, 1].sum()) / n[name], lower, upper)
        b[name] = bool(upper < MARGIN)
        veto[name] = veto_rate(cells[name], w)
        vetoes[name] = bool(veto[name].lower > BOUND)
    return Candidate(w, label, observed, gain, gain_lower, gain_upper, increase, veto, bool(gain_lower > 0), b,
                     vetoes)


def _rate_columns(cell: Datasets, window: float, as_rejection: bool) -> dict:
    """The printed counts of a cell at a window: R, the datasets, the failures, the rejections without them, and
    the rate with a failure counted as a rejection or as none, with its Clopper-Pearson interval."""
    failed, events = int(cell.failed[window].sum()), int(cell.reject[window].sum())
    rate = summary.rate_interval(events, cell.n, failed, "event" if as_rejection else "non_event")
    return {"design": M10, "cell_id": cell.name, "window": window, "R": cell.R, "n_decided": cell.n,
            "n_untestable": cell.R - cell.n, "n_failed": failed, "n_events": events, "x": rate.x, "n": rate.n,
            "decided_fraction": cell.n / cell.R, "rate": rate.rate,
            "rate_without_failures": events / (cell.n - failed) if cell.n > failed else math.nan,
            "interval": CP, "lower": rate.lower, "upper": rate.upper}


def _candidate_rows(cells: Mapping[str, Datasets], w: float, found: Candidate | None, why: str) -> list[dict]:
    """The rows of one candidate window: the candidate, condition (a), condition (b) and the veto per null cell.
    ``found`` None: the resampling was not made (``why``), and only the veto rows of the cells present hold
    numbers."""
    L, d = _num(w), _num(DEFAULT)
    rows = []
    if found is None:
        rows.append(_row(4, C_CANDIDATE, candidate=L, window=w, note=f"not computed: {why}"))
    else:
        parts = [f"(a) {_pass(found.a)}", f"(b) {sum(found.b.values())} of {len(found.b)} null cells pass",
                 "veto: " + (", ".join(c for c, v in found.vetoes.items() if v) or "none")]
        rows.append(_row(4, C_CANDIDATE, candidate=L, window=w, criterion="(a), (b) in every null cell, no veto",
                         note="; ".join(parts), **{"pass": _pass(found.qualifies)}))
    base = _row(4, C_A, candidate=L, design=M10, cell_id="+".join(ALT_CELLS), role=NAMED, window=w,
                decision=f"minimum power of M10 at {L} minus at {d}", interval=BOOT, criterion="lower limit > 0")
    present = [cells[c] for c in ALT_CELLS if c in cells]
    if present:
        base |= {"R": sum(c.R for c in present), "n_decided": sum(c.n for c in present),
                 "n_untestable": sum(c.R - c.n for c in present),
                 "n_failed": sum(int(c.failed[w].sum()) for c in present),
                 "decided_fraction": sum(c.n for c in present) / sum(c.R for c in present)}
    if found is None:
        rows.append(base | {"note": f"not computed: {why}"})
    else:
        at_default = sum(int(cells[c].failed[DEFAULT].sum()) for c in ALT_CELLS)
        rows.append(base | {
            "estimate": found.gain, "lower": found.gain_lower, "upper": found.gain_upper, "pass": _pass(found.a),
            "note": f"stream {found.stream}; minimum power {min(p[0] for p in found.power.values()):.6g} at {L} "
                    f"and {min(p[1] for p in found.power.values()):.6g} at {d}; failures at {L} "
                    f"(non-rejections): {base['n_failed']}, at {d} (rejections): {at_default}"})
    for name in NULL_CELLS:
        base = _row(4, C_B, candidate=L, design=M10, cell_id=name, role=NAMED, window=w, interval=BOOT,
                    decision=f"rejection rate of M10 at {L} minus at {d}", criterion=f"upper limit < {MARGIN!r}")
        cell = cells.get(name)
        if cell is None:
            rows.append(base | {"note": ABSENT})
            continue
        base |= {"R": cell.R, "n_decided": cell.n, "n_untestable": cell.R - cell.n,
                 "n_failed": int(cell.failed[w].sum()), "decided_fraction": cell.n / cell.R}
        if found is None:
            rows.append(base | {"note": f"not computed: {why}"})
            continue
        table, phi = _phi(coded(cell, w, True), coded(cell, DEFAULT, False))
        estimate, lower, upper = found.increase[name]
        rows.append(base | {
            "estimate": estimate, "lower": lower, "upper": upper, "pass": _pass(found.b[name]),
            "note": f"both {table[0]}, {L} only {table[1]}, {d} only {table[2]}, neither {table[3]}; phi "
                    f"{phi:.3f}; failures at {L} (rejections): {base['n_failed']}, at {d} (non-rejections): "
                    f"{int(cell.failed[DEFAULT].sum())}"})
    for name in NULL_CELLS:
        base = _row(4, C_VETO, candidate=L, design=M10, cell_id=name, role=VETO, window=w,
                    decision=f"rejection by M10 at {L}", criterion=f"vetoes if lower limit > {BOUND!r}")
        cell = cells.get(name)
        if cell is None:
            rows.append(base | {"note": ABSENT})
            continue
        vetoes = bool(veto_rate(cell, w).lower > BOUND)
        rows.append(base | _rate_columns(cell, w, True) | {"pass": _pass(not vetoes), "note": "veto" * vetoes})
    return rows


def lambda_window(paired, counts=None, B: int = summary.B_MCBOOT) -> Result:
    """``app.leadlag_lambda``: a candidate L' in {0.05, 0.2} replaces the default 0.1 only if it qualifies:
    (a), (b) in each null cell, and no veto (:func:`lambda_candidate`).  If both qualify, the one with the larger
    lower limit in (a); a tie goes to 0.05.  Otherwise 0.1, the protected value (``leadlag.lambda_rule``).

    ``paired``: the paired companion table (:data:`PAIRED_COLUMNS`).  ``counts``: the input table (optional; R).
    ``B``: the resamples per candidate.  The rule is 'unevaluable' (0.1) when one of the six cells cannot be read
    at the three windows (:func:`datasets`; the resampling is then not made) or has n_decided below half its R.

    ``detail``: ``candidates`` {L': :class:`Candidate`}, ``qualifies`` {L': bool}, ``streams`` {L': label},
    ``failures`` {(cell, window): datasets whose M10 failed}, ``cells`` {cell: (R, n_decided)}.  ``oc``:
    {figure: {null cell: probability}} at the datasets of each null cell.
    """
    cells, absent = datasets(paired, counts)
    reasons = [f"{name}: {why}" for name, why in absent.items()]
    for name in M10_CELLS:
        if name in cells:
            reasons += _low(name, cells[name].n, cells[name].R)
    why = "a cell that the rule reads is absent" if absent else ""
    found = {} if absent else {w: lambda_candidate(cells, w, B) for w in CANDIDATES}
    qualifying = [w for w in CANDIDATES if w in found and found[w].qualifies]
    first, second = CANDIDATES
    value, note = DEFAULT, f"no candidate qualifies: {_num(DEFAULT)} stays"
    if len(qualifying) == 2:
        larger = found[second].gain_lower > found[first].gain_lower
        tie = found[second].gain_lower == found[first].gain_lower
        value = second if larger else first
        note = (f"both candidates qualify with equal lower limits in (a): the tie goes to {_num(first)}" if tie
                else f"both candidates qualify: {_num(value)} has the larger lower limit in (a)")
    elif qualifying:
        value, note = qualifying[0], f"{_num(qualifying[0])} qualifies and replaces {_num(DEFAULT)}"
    if reasons:
        value, note = DEFAULT, "unevaluable: the protected value"

    rows = [_row(4, C_ENTRY, candidate=_num(value), window=value, note=note)]
    for w in CANDIDATES:
        rows += _candidate_rows(cells, w, found.get(w), why)
    failures: dict[tuple, int] = {}
    for name in M10_CELLS:                              # the counts per cell and window, as the rule counts them
        base = _row(4, C_REPORTED, design=M10, cell_id=name, decision="rejection by M10")
        cell = cells.get(name)
        if cell is None:
            rows.append(base | {"note": absent[name]})
            continue
        for w in WINDOWS:
            as_rejection = cell.null == (w != DEFAULT)
            failures[(name, w)] = int(cell.failed[w].sum())
            rows.append(base | _rate_columns(cell, w, as_rejection)
                        | {"note": "a failure counts as a " + ("rejection" if as_rejection else "non-rejection")})
    oc: dict = {OC_VETO: {}, OC_CALIBRATED: {}}
    for name in NULL_CELLS:
        if name not in cells:
            continue
        n = cells[name].n
        oc[OC_VETO][name] = p_veto(n, ALPHA)
        oc[OC_CALIBRATED][name] = intervals.bradley_probabilities(n, ALPHA, summary.BRADLEY_BAND)["calibrated"]
        x_veto = intervals.min_vetoing_count(n, BOUND)
        rows.append(_row(4, C_OC, design=M10, cell_id=name, decision=OC_VETO, n=n, x=x_veto,
                         operating_characteristic=oc[OC_VETO][name],
                         criterion=f"a null cell vetoes at x >= {x_veto} of {n}"))
        rows.append(_row(4, C_OC, design=M10, cell_id=name, decision=OC_CALIBRATED, n=n,
                         operating_characteristic=oc[OC_CALIBRATED][name],
                         criterion="the Clopper-Pearson interval lies in [0.025, 0.075]"))
    detail = {"candidates": dict(found), "qualifies": {w: w in qualifying for w in CANDIDATES},
              "streams": {w: stream(w) for w in CANDIDATES}, "failures": failures,
              "cells": {name: (c.R, c.n) for name, c in cells.items()}}
    return _result(4, rows, value, reasons, detail, {k: v for k, v in oc.items() if v})


# ----------------------------------------------------------------------------
# Pooled cells (rules 5 and 6)
# ----------------------------------------------------------------------------


class Pooled(NamedTuple):
    """One cell of the pooled table at a window: the printed columns and the pooled rate with its interval."""
    columns: dict
    rate: intervals.PooledRate
    R: int                             # datasets
    n_decided: int                     # datasets with at least one test

    @property
    def passes(self) -> bool:
        """A named cell: the Korn-Graubard upper limit is <= 0.075 (False without an interval)."""
        return bool(self.rate.has_interval and self.rate.upper <= BOUND)

    @property
    def vetoes(self) -> bool:
        """A veto cell: the Korn-Graubard lower limit is > 0.075 (False without an interval)."""
        return bool(self.rate.has_interval and self.rate.lower > BOUND)


def pooled_cell(pooled, entry: int, cell_id: str, role: str, window: float, counts=None) -> Pooled | None:
    """The rows of a cell of the pooled table at a window as a pooled rate; None when there is no row.

    Per dataset the events are ``x + n_failed`` (pairs not covered, a pair that is not estimable counted, plus
    failed pairs) among ``m`` tests (failed pairs included); the rate is their ratio of sums with the
    Korn-Graubard interval, the dataset as the replicate (``shared.mc_interval``).  R is the number of datasets
    listed (or the R of the input table ``counts`` when larger) and n_decided the datasets with m >= 1.

    ``columns``: design, cell_id, window, R, n_decided, n_untestable, n_tests (sum of m), n_failed, n_events (sum
    of x), n_not_estimable, x and n (the events and tests of the rate), decided_fraction, rate,
    rate_without_failures ((x - failed) / (n - failed)), rate_without_not_estimable ((x - not estimable) / (n -
    not estimable)), interval, lower, upper, n_eff and design_effect (n_tests / n_eff).
    """
    t = _frame(pooled, POOLED_COLUMNS, POOLED)
    if t is None:
        return None
    keep = ((_number(t["entry"]) == entry) & (t["cell_id"].astype(str) == cell_id).to_numpy()
            & (t["role"].astype(str) == role).to_numpy() & _at(t, window))
    rows = t[keep].sort_values("replicate", kind="stable")
    if not len(rows):
        return None
    where = f"{POOLED}: entry {entry}, {cell_id}, window {_num(window)}"
    if rows["replicate"].duplicated().any():
        raise ValueError(f"{where}: more than one row per dataset")
    x, m, lost, failed = (_counts(rows[c], f"{where}: {c}") for c in ("x", "m", "n_not_estimable", "n_failed"))
    if np.any(x + failed > m) or np.any(lost > x):
        raise ValueError(f"{where}: counts need n_not_estimable <= x <= m - n_failed")
    kg = intervals.korn_graubard(x + failed, m)
    N, X, F, E = kg.n_tests, kg.events, int(failed.sum()), int(lost.sum())
    R = max(len(rows), _stated_R(counts, entry, cell_id, role, window))
    decided = int(np.count_nonzero(m))
    nan = math.nan
    columns = {"design": str(rows["design"].iloc[0]), "cell_id": cell_id, "window": window, "R": R,
               "n_decided": decided, "n_untestable": R - decided, "n_tests": N, "n_failed": F, "n_events": X - F,
               "n_not_estimable": E, "x": X, "n": N, "decided_fraction": decided / R,
               "rate": nan if kg.rate is None else kg.rate,
               "rate_without_failures": (X - F) / (N - F) if N > F else nan,
               "rate_without_not_estimable": (X - E) / (N - E) if N > E else nan, "interval": KG,
               "lower": nan if kg.lower is None else kg.lower, "upper": nan if kg.upper is None else kg.upper,
               "n_eff": nan if kg.n_eff is None else kg.n_eff,
               "design_effect": nan if kg.design_effect is None else kg.design_effect}
    return Pooled(columns, kg, R, decided)


class _Read(NamedTuple):
    rows: list
    reasons: list
    named: Pooled | None
    veto: dict                         # veto cell -> Pooled (the cells present)


def _pool_rule(entry: int, pooled, counts, w: float, named_id: str, veto_ids: Sequence[str], clauses: tuple,
               decision: str) -> _Read:
    """The named pooled cell and the veto cells of rule 5 or 6 at a window: their rows and what makes the rule
    unevaluable (an absent named or veto cell; a named cell with n_decided below half its R)."""
    rows: list[dict] = []
    reasons: list[str] = []
    base = _row(entry, clauses[0], candidate=LINEAGE, cell_id=named_id, role=NAMED, window=w, decision=decision,
                criterion=f"upper limit <= {BOUND!r}")
    named = pooled_cell(pooled, entry, named_id, NAMED, w, counts)
    if named is None:
        reasons.append(f"{named_id}: no row at window {_num(w)}")
        rows.append(base | {"note": ABSENT})
    else:
        low = _low(named_id, named.n_decided, named.R)
        reasons += low
        notes = [f"no interval: {named.rate.reason}"] * (not named.rate.has_interval)
        notes += [f"decided fraction below {DECIDED_MIN}"] * bool(low)
        rows.append(base | named.columns | {"pass": _pass(named.passes), "note": "; ".join(notes)})
    veto: dict[str, Pooled] = {}
    for cell_id in veto_ids:
        base = _row(entry, clauses[1], candidate=LINEAGE, cell_id=cell_id, role=VETO, window=w, decision=decision,
                    criterion=f"vetoes if lower limit > {BOUND!r}")
        cell = pooled_cell(pooled, entry, cell_id, VETO, w, counts)
        if cell is None:
            reasons.append(f"{cell_id} (veto): no row at window {_num(w)}")
            rows.append(base | {"note": ABSENT})
            continue
        veto[cell_id] = cell
        note = "veto" if cell.vetoes else cell.rate.reason and f"no veto: {cell.rate.reason}"
        rows.append(base | cell.columns | {"pass": _pass(not cell.vetoes), "note": note})
    return _Read(rows, reasons, named, veto)


def _pool_oc(read: _Read) -> tuple[dict, int | None]:
    """P(pooled pass) at non-coverages 0.05 and 0.075 and P(no veto) at both, at the effective sizes as run
    (a veto cell without an interval does not veto); empty when the named cell has no interval."""
    if read.named is None or not read.named.rate.has_interval:
        return {}, None
    n = effective_count(read.named.rate.n_eff)
    sizes = [c.rate.n_eff for c in read.veto.values() if c.rate.has_interval]
    quiet = {r: math.prod(1.0 - p_veto(s, r) for s in sizes) for r in (ALPHA, BOUND)}
    return {"pass": {ALPHA: p_pass(n, ALPHA), BOUND: p_pass(n, BOUND)}, "no_veto": quiet}, n


# ----------------------------------------------------------------------------
# Rule 5: per-pair M7 calls (leadlag.m7_calls_rule)
# ----------------------------------------------------------------------------


def m7_calls(pooled, window=DEFAULT, counts=None) -> Result:
    """``app.leadlag_m7_calls`` for B_plasma: 'calls' only if (i) the lineage passes the donor rule in the
    reference run (it does: :data:`DONOR_RULE`), (ii) the pooled M7 non-coverage of the cell 'pool' has a
    Korn-Graubard upper limit <= 0.075 and (iii) none of the 9 veto cells has a Korn-Graubard lower limit >
    0.075; otherwise 'descriptive', the protected value (``leadlag.m7_calls_rule``).

    ``pooled``: the pooled companion table; the rows of entry 5 at ``window`` (the value of rule 4, as a number
    or its :class:`Result`) are read, and no other.  ``counts``: the input table (optional; R).  A veto cell is
    read over its datasets with a test and is exempt from the decided-fraction clause; without an interval it
    does not veto.  The rule is 'unevaluable' when the named cell or a veto cell has no row at the window, or the
    named cell has n_decided below half its R.

    ``detail``: ``window``, ``precondition`` (True), ``pooled_pass`` (None when the named cell is absent),
    ``vetoing`` (cell ids), ``named`` and ``veto`` (:class:`Pooled` by cell), ``members`` (the value per
    lineage).  ``oc``: at the effective sizes as run.
    """
    w = window_of(window)
    read = _pool_rule(5, pooled, counts, w, POOL, M7_VETO_CELLS, (C_POOLED_M7, C_VETO_M7),
                      "non-coverage of the oriented truth by the M7 95% interval")
    donors = []
    for lineage, (ok, met, total) in DONOR_RULE.items():
        donors.append(_row(5, C_DONOR, candidate=lineage, decision="leadlag.donor_rule in the reference run",
                           criterion="the lineage passes the donor rule", **{"pass": _pass(ok)},
                           note=f"{met} of {total} donors" + ("" if ok else f": under M7c, '{DESCRIPTIVE}' by "
                                                              "this clause")))
    pooled_pass = None if read.named is None else read.named.passes
    vetoing = tuple(c for c, cell in read.veto.items() if cell.vetoes)
    calls = bool(DONOR_RULE[LINEAGE][0] and pooled_pass and not vetoing and not read.reasons)
    value = CALLS if calls else DESCRIPTIVE
    failing = ["(ii)"] * (pooled_pass is False) + ["(iii): " + ", ".join(vetoing)] * bool(vetoing)
    note = ("unevaluable: the protected value" if read.reasons else "(i), (ii) and (iii) hold" if calls
            else "fails " + "; ".join(failing))
    head = [_row(5, C_ENTRY, candidate=LINEAGE, window=w, note=note)]
    figures, n = _pool_oc(read)
    oc: dict = {}
    if figures:
        oc = {OC_POOLED_NOMINAL: figures["pass"][ALPHA], OC_POOLED_BOUND: figures["pass"][BOUND],
              OC_NO_VETO: figures["no_veto"][ALPHA],
              OC_CALLS_NOMINAL: figures["pass"][ALPHA] * figures["no_veto"][ALPHA],
              OC_CALLS_BOUND: figures["pass"][BOUND] * figures["no_veto"][BOUND]}
    oc_rows = _oc_rows(5, oc, candidate=LINEAGE, window=w, n=n,
                       criterion="binomial arithmetic at the effective sizes as run, rounded half up")
    members = {lineage: value if lineage == LINEAGE else DESCRIPTIVE for lineage in DONOR_RULE}
    detail = {"window": w, "precondition": DONOR_RULE[LINEAGE][0], "pooled_pass": pooled_pass, "vetoing": vetoing,
              "named": read.named, "veto": dict(read.veto), "members": members}
    return _result(5, head + donors + read.rows + oc_rows, value, read.reasons, detail, oc)


# ----------------------------------------------------------------------------
# Rule 6: the role of theta_S (leadlag.theta_s_rule)
# ----------------------------------------------------------------------------


def theta_s_role(pooled, window=DEFAULT, calls=DESCRIPTIVE, counts=None) -> Result:
    """``app.leadlag_theta_s_role`` for B_plasma: 'tested' only if rule 5 gives 'calls', (i) the pooled M8
    non-coverage of the cell 'landmark_pool' has a Korn-Graubard upper limit <= 0.075 and (ii) none of the 4
    pulse-profile cells has a Korn-Graubard lower limit > 0.075 (a cell without tests does not veto); otherwise
    'descriptive', the protected value (``leadlag.theta_s_rule``).

    ``pooled``: the pooled companion table; the rows of entry 6 at ``window`` (the value of rule 4) are read, and
    no other.  ``calls``: the value of rule 5, as a word or its :class:`Result`.  ``counts``: the input table
    (optional; R).  The named and veto cells are evaluated and written whatever rule 5 gives, and the outcome is
    'unevaluable' only for the rule's own cells: the named cell or a veto cell without a row at the window, or
    the named cell with n_decided below half its R.  The landmark pairs with a sigmoid design TF
    ('landmark_sigmoid') are printed with their number and non-coverage and read by no clause.

    ``detail``: ``window``, ``calls`` (rule 5 gives 'calls'), ``pooled_pass``, ``vetoing``, ``named``, ``veto``,
    ``reported`` (:class:`Pooled` of the sigmoid row, or None), ``members``.  ``oc``: at the effective sizes as
    run.
    """
    w = window_of(window)
    word = calls.value if isinstance(calls, Result) else calls
    if word not in (CALLS, DESCRIPTIVE):
        raise ValueError(f"the value of rule 5 is '{CALLS}' or '{DESCRIPTIVE}', not {word!r}")
    with_calls = word == CALLS
    decision = "non-coverage of the oriented theta_S truth by the M8 95% interval"
    read = _pool_rule(6, pooled, counts, w, LANDMARK_POOL, PULSE_CELLS, (C_POOLED_M8, C_VETO_M8), decision)
    pooled_pass = None if read.named is None else read.named.passes
    vetoing = tuple(c for c, cell in read.veto.items() if cell.vetoes)
    tested = bool(with_calls and pooled_pass and not vetoing and not read.reasons)
    value = TESTED if tested else DESCRIPTIVE
    failing = ([f"rule 5 gives '{DESCRIPTIVE}'"] * (not with_calls) + ["(i)"] * (pooled_pass is False)
               + ["(ii): " + ", ".join(vetoing)] * bool(vetoing))
    note = ("unevaluable: the protected value" if read.reasons else "rule 5 gives 'calls'; (i) and (ii) hold"
            if tested else "fails " + "; ".join(failing))
    head = [_row(6, C_ENTRY, candidate=LINEAGE, window=w, note=note),
            _row(6, C_CALLS, candidate=LINEAGE, decision="app.leadlag_m7_calls", criterion=f"rule 5 gives '{CALLS}'",
                 note=f"rule 5 gives '{word}'", **{"pass": _pass(with_calls)})]
    base = _row(6, C_REPORTED, candidate=LINEAGE, cell_id=LANDMARK_SIGMOID, window=w, decision=decision)
    reported = pooled_cell(pooled, 6, LANDMARK_SIGMOID, REPORTED, w, counts)
    tail = [base | ({"note": ABSENT} if reported is None else reported.columns
                    | {"note": "landmark pairs with a sigmoid design TF: in the pooled cell, read by no clause"})]
    figures, n = _pool_oc(read)
    oc: dict = {}
    if figures:
        oc = {OC_POOLED_NOMINAL: figures["pass"][ALPHA], OC_POOLED_BOUND: figures["pass"][BOUND],
              OC_NO_VETO: figures["no_veto"][ALPHA],
              OC_TESTED_NOMINAL: figures["pass"][ALPHA] * figures["no_veto"][ALPHA]}
    oc_rows = _oc_rows(6, oc, candidate=LINEAGE, window=w, n=n,
                       criterion="binomial arithmetic at the effective sizes as run, rounded half up")
    members = {lineage: value if lineage == LINEAGE else DESCRIPTIVE for lineage in DONOR_RULE}
    detail = {"window": w, "calls": with_calls, "pooled_pass": pooled_pass, "vetoing": vetoing, "named": read.named,
              "veto": dict(read.veto), "reported": reported, "members": members}
    return _result(6, head + read.rows + tail + oc_rows, value, read.reasons, detail, oc)


# ----------------------------------------------------------------------------
# The rules in order; files
# ----------------------------------------------------------------------------


def evaluate(tables: Mapping[str, pd.DataFrame], B: int = summary.B_MCBOOT) -> dict[int, Result]:
    """The rules in the order of ``sim.switch_register``: ``{4: ..., 5: ..., 6: ...}``.

    ``tables``: 'sim_leadlag_switch_paired', 'sim_leadlag_switch_pooled' and 'sim_leadlag_switch_inputs'; a table
    that is not given makes the rules that need it 'unevaluable' (the input table is optional).  Rules 5 and 6
    read the rows at the window that rule 4 gives (0.1 when it is unevaluable); rule 6 reads the value of rule 5.
    """
    counts = tables.get(SWITCH_INPUTS)
    four = lambda_window(tables.get(PAIRED), counts, B)
    five = m7_calls(tables.get(POOLED), four, counts)
    return {4: four, 5: five, 6: theta_s_role(tables.get(POOLED), four, five, counts)}


_DTYPES = {SWITCH_INPUTS: {"cell_id": str, "role": str, "method": str, "decision": str},
           POOLED: {"cell_id": str, "role": str, "design": str}, PAIRED: {"cell": str}}


def read_tables(directory) -> dict[str, pd.DataFrame]:
    """The tables that :func:`evaluate` reads, from the CSV files of ``directory`` that exist (cell names as
    text, so that 'H1_0.10' stays as written)."""
    out = {}
    for name, dtypes in _DTYPES.items():
        path = Path(directory) / f"{name}.csv"
        if path.exists():
            out[name] = pd.read_csv(path, dtype=dtypes)
    return out


def write(results: Mapping, path, note: str | None = None) -> Path:
    """Write the rows of the rules as one plain CSV file, ``sim_leadlag_switch_outcomes.csv`` (columns
    :data:`COLUMNS`: every row holds the value, the outcome and the reason of its rule), in the order of the
    entries; returns the path.

    ``note``: a text appended to the ``note`` of every row (after '; ' where the row has a note), by which a
    caller marks a file written from incomplete inputs, so that no row of it reads as final.  The results
    themselves are not changed."""
    order = [k for k in sorted(ENTRY) if k in results]
    table = (pd.concat([results[k].rows for k in order], ignore_index=True) if order
             else pd.DataFrame(columns=COLUMNS))
    if note:
        table["note"] = [f"{old}; {note}" if old else note for old in table["note"].astype(object)]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    return path
