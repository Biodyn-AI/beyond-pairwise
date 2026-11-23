"""The three switching rules of the C3 simulation study and the coverage flag, as functions of the switch tables.

The frozen plan fixes three settings of the real-data analysis of component C3 from the arm-A simulation results
(``sim.switch_register`` entries 7 to 9), and one reporting flag:

7. :func:`primary_statistic`, ``app.motifs_primary_statistic`` in {'theta_cal', 'theta'}
   (``motifs.primary_statistic_rule`` with the statuses of ``motifs.label_oc_rule``; protected value 'theta_cal').
   A statistic passes when the Clopper-Pearson 95% upper limit of its false-'excess' count over the A1 datasets is
   <= 0.10, fails when the lower limit exceeds 0.05 and is undetermined otherwise (:func:`label_oc_status`).
   theta replaces theta^cal only if theta passes and either (a) theta^cal does not pass, or (b) theta^cal also
   passes and the Newcombe (1998) method 10 paired 95% interval of the false-'explained' rate of theta^cal minus
   that of theta over the A4 datasets lies above 0 (:func:`newcombe_paired`); (b) is evaluable only if the lower
   95% limit of the truth exceeds delta for both statistics at every k* realised in A4, and otherwise it does not
   license the switch.  When theta^cal stays it carries the flag 'label rule not calibrated in simulation' if it
   fails and 'label rule not resolved in simulation' if it is undetermined.
8. :func:`s2_core`, ``app.motifs_s2_core`` in {'label', 'ratio_only'} (``motifs.s2_core_rule``; protected value
   'label'): a defect test.  'ratio_only' only if the Clopper-Pearson lower limit of x_S2 / n exceeds 0.05, x_S2
   the A1 datasets (replicates 0-39) whose S2 label of the statistic chosen by rule 7 is 'excess' or 'deficit'.
9. :func:`b_fold_start`, ``app.motifs_b_fold_start`` = B_0 (``motifs.b_fold_rule``; protected value 100): the
   smallest B in {10, 20, 50, 100} for which, for both statistics, the k-th order statistic of sqrt(v_s / B) over
   the N0 arm-A null datasets (A1, A2, A3) is <= delta/4, k the smallest integer with P(Bin(N0, 0.9) <= k - 1) >=
   0.95 (:func:`order_index`; 188 at N0 = 200), the distribution-free 95% upper confidence limit of the 90th
   percentile; 100 if no B qualifies.  delta/4 uses the exact delta = ln 1.10.

* :func:`coverage_flag` and :func:`coverage` (``motifs.label_oc_rule``): flagged if the Clopper-Pearson upper
  limit of x_cov / n is < 0.95, x_cov the arm-A datasets (A1 to A4) whose interval of the primary statistic covers
  its truth.  When rule 7 is unevaluable the flag reads 'not evaluated' (``sim.motifs_metrics``).

Counting (``sim.switch_rules`` (ii), ``shared.mc_interval``).  A1 rates of rule 7 and the decisive rate of rule
8: x = n_events + n_failed over n = n_decided (a failed fit or a non-finite interval is an event: a false
'excess', a decisive label).  Clause (b) of rule 7 compares the two statistics on a difference of error rates, so
a failure counts against the less protected option: as a false 'explained' of theta and as none of theta^cal.
Rule 9: a non-finite v_s counts as +infinity.  Coverage: a non-finite interval does not cover.

Each rule is a pure function of the tables it is given and returns a :class:`Result`: the value, the protected
value, the outcome word, the rows read with their counts and limits, and the operating-characteristic figures
that the keys ask to print with the outcome, computed by binomial arithmetic at the n of the rows as run
(``oc``: P(pass) of a statistic at false-'excess' rates 0.025 and 0.0375 for rule 7, 0.919 and 0.705 at 120
datasets; P('ratio_only') at decisive rates 0.05 and 0.10 for rule 8, 0.206 at 0.10 and 40 datasets; for rule 9
the coverage of the 90th percentile and P(one statistic passes) at shares 0.05 and 0.10, 0.796 at 0.05 and 200
datasets, which bounds P(a candidate B passes) from above).  :func:`evaluate` applies them in the order of the
register (rule 8 and the coverage flag read the value of rule 7) and :func:`write` writes
``sim_motifs_switch_outcomes.csv``, with an optional note on every row for a file written from incomplete inputs.
In that file the row of clause (b) of rule 7 holds the Newcombe difference and its limits only when the clause
is read, that is when both statistics pass (``sim.motifs_metrics``).

Tables read (the summary-table stage writes them in these layouts).

``sim_motifs_switch_inputs`` (:data:`COUNT_COLUMNS`): integer counts, one row per entry, cell, role and
candidate; ``candidate`` is the statistic, 'theta_cal' or 'theta'.

=====  =================  ==============  =========================================================================
entry  cell_id            role            n_events; n_failed
=====  =================  ==============  =========================================================================
7      A1                 excess          datasets labelled 'excess'; failed fits and non-finite intervals
7      A4                 explained       datasets labelled 'explained'; failed fits and non-finite intervals
7      A1, A2, A3, A4     coverage        datasets whose interval covers the truth; non-finite intervals
7      A1, A2, A3, A4     coverage_d1     the same at df = D - 1 (optional; reported, read by no rule)
8      A1                 s2_decisive     reps 0-39 with S2 label 'excess' or 'deficit'; non-finite S2 intervals
9      A1, A2, A3         vs              0; datasets with a non-finite v_s
=====  =================  ==============  =========================================================================

``sim_motifs_switch_a4_labels`` (:data:`A4_COLUMNS`): one row per A4 ``replicate`` and ``statistic`` with the
``label`` of ``sagmb.motifs.labels``, ``failed`` (1 for a failed fit or a non-finite interval), ``k_star``, the
``truth`` at k*, ``truth_mc_error`` and ``truth_lower``, the lower 95% limit of the truth.
``sim_motifs_switch_vs`` (:data:`VS_COLUMNS`): one row per ``cell_id`` (A1, A2, A3), ``replicate`` and
``statistic`` with ``v_s`` = B_fold V_MC at B_fold = 10 (empty or non-finite when the jackknife failed).

A rule reads the replicates r < R of its count rows in the companion tables.  A count row or a companion row that
a rule reads and that is absent makes it 'unevaluable': the value is the protected one and ``detail['missing']``
and the column ``reason`` name what is absent.  For rule 9 a dataset counted in R without a row in the companion
table counts as a non-finite v_s.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``): ``motifs.primary_statistic_rule``, ``motifs.label_oc_rule``,
``motifs.s2_core_rule``, ``motifs.b_fold_rule``; ``sim.switch_rules`` (ii), (iii) and (v); ``sim.switch_register``
(entries 7 to 9, input and companion tables, the outcome columns); ``shared.mc_interval``; ``shared.margins``.

Not in this module: content hashes, decision-log rows, the comparison of R with the register, the application's
extension of B_fold.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from sagmb.motifs import labels as L
from sagmb.sim import intervals, summary

# the tables read and written (names of sim.switch_register) and the columns read from each
SWITCH_INPUTS, A4_LABELS, VS = "sim_motifs_switch_inputs", "sim_motifs_switch_a4_labels", "sim_motifs_switch_vs"
OUTCOMES = "sim_motifs_switch_outcomes"
COUNT_COLUMNS = ("entry", "cell_id", "role", "candidate", "R", "n_decided", "n_untestable", "n_failed", "n_events")
A4_COLUMNS = ("replicate", "statistic", "label", "failed", "k_star", "truth", "truth_mc_error", "truth_lower")
VS_COLUMNS = ("cell_id", "replicate", "statistic", "v_s")

THETA_CAL, THETA = "theta_cal", "theta"                 # the values of app.motifs_primary_statistic
STATISTICS = (THETA_CAL, THETA)
A1, A2, A3, A4 = "A1", "A2", "A3", "A4"                 # the arm-A cells of sim.motifs_tier1
NULL_CELLS, ARM_A = (A1, A2, A3), (A1, A2, A3, A4)
ROLE_EXCESS, ROLE_EXPLAINED, ROLE_S2, ROLE_VS = "excess", "explained", "s2_decisive", "vs"
ROLE_COVERAGE, ROLE_COVERAGE_D1 = "coverage", "coverage_d1"

# register entry -> (rule key, app key); the protected value of each entry
ENTRY = {7: ("motifs.primary_statistic_rule", "app.motifs_primary_statistic"),
         8: ("motifs.s2_core_rule", "app.motifs_s2_core"), 9: ("motifs.b_fold_rule", "app.motifs_b_fold_start")}
LABEL_OC = "motifs.label_oc_rule"
S2_LABEL, S2_RATIO_ONLY = "label", "ratio_only"         # the values of app.motifs_s2_core
B_CANDIDATES = (10, 20, 50, 100)                        # motifs.b_fold_rule
PROTECTED = {7: THETA_CAL, 8: S2_LABEL, 9: 100}

PASS_BOUND = 0.10                   # motifs.label_oc_rule: a statistic passes if its upper limit is <= this
FAIL_BOUND = 0.05                   # ... and fails if its lower limit exceeds this
NOMINAL_EXCESS = 0.025              # the nominal rate of a one-sided label error, shared.alpha / 2
ONE_HALF_EXCESS = 0.0375            # 1.5 times it, the alternative of the operating characteristic
DEFECT_BOUND = 0.05                 # motifs.s2_core_rule: the nominal rate of a decisive S2 label under the null
NOMINAL_COVERAGE = 0.95             # motifs.label_oc_rule: the coverage flag reads the nominal coverage itself
DECIDED_MIN = 0.5                   # sim.switch_rules (ii): a named cell below this decided fraction does not pass
PERCENTILE, LIMIT_LEVEL = 0.9, 0.95  # motifs.b_fold_rule: the 95% upper confidence limit of the 90th percentile
TARGET_SHARE = 0.10                 # ... whose target share of datasets above delta/4 is 1 - 0.9
THRESHOLD = L.DELTA / 4.0           # delta/4 with the exact delta = ln 1.10 (0.0238 is its rounding)

PASS, UNDETERMINED, FAIL = "pass", "undetermined", "fail"               # statuses of motifs.label_oc_rule
EVALUATED, UNEVALUABLE = "evaluated", "unevaluable"                     # outcome words of sim.switch_register
FLAGGED, NOT_FLAGGED, NOT_EVALUATED = "flagged", "not flagged", "not evaluated"     # the row coverage_flag
MET, NOT_MET, NONE = "met", "not met", "none"                           # entry 9: whether a candidate B qualified
ABSENT = "no row in the tables"
SEVEN_UNEVALUABLE = "entry 7 unevaluable"               # why the coverage flag is then not evaluated
ROW_CLASS = "D"                     # sim.motifs_tier1: the arm-A rows that a register entry reads are class D
CP, NEWCOMBE = "Clopper-Pearson", "Newcombe method 10"

# the operating-characteristic figures, by name (the column 'decision' of their rows)
OC_PASS_NOMINAL = "P(pass | false-'excess' rate 0.025)"
OC_PASS_ONE_HALF = "P(pass | false-'excess' rate 0.0375)"
OC_RATIO_ONLY_NOMINAL = "P('ratio_only' | decisive rate 0.05)"
OC_RATIO_ONLY_TWICE = "P('ratio_only' | decisive rate 0.10)"
OC_PERCENTILE_COVERAGE = "P(the limit covers the 90th percentile)"
OC_B_HALF = "P(one statistic passes | share 0.05)"
OC_B_TARGET = "P(one statistic passes | share 0.10)"

# clauses (the column 'clause' of the outcomes table)
C_ENTRY, C_CANDIDATE, C_A, C_B, C_B_COUNT, C_B_TRUTH, C_B_VETO = (
    "entry", "candidate", "(a)", "(b)", "(b) false 'explained'", "(b) truth", "(b) evaluable")
C_CELL, C_REPORTED, C_B_FOLD, C_OC = "named cell", "reported", "candidate B", "operating characteristic"
C_COVERAGE, C_COVERAGE_D1 = "coverage_flag", "coverage at df = D - 1 (reported)"

COLUMNS = ["entry", "rule", "app_key", "clause", "candidate", "statistic", "cell_id", "role", "decision", "R",
           "n_decided", "n_untestable", "n_failed", "n_events", "x", "n", "decided_fraction", "rate",
           "rate_without_failures", "estimate", "interval", "lower", "upper", "criterion", "pass", "status", "note",
           "operating_characteristic", "value", "flag", "outcome", "reason"]
INTEGERS = ("entry", "R", "n_decided", "n_untestable", "n_failed", "n_events", "x", "n")
FLOATS = ("decided_fraction", "rate", "rate_without_failures", "estimate", "lower", "upper",
          "operating_characteristic")
TEXT = ("clause", "candidate", "statistic", "cell_id", "role", "decision", "interval", "criterion", "pass", "status",
        "note")


@dataclass(frozen=True, eq=False)
class Result:
    """The outcome of one rule.

    ``value``: the setting ('theta_cal' or 'theta'; 'label' or 'ratio_only'; B_0 as an int; for the coverage flag
    'flagged', 'not flagged' or 'not evaluated').  ``protected``: the value that an unevaluable rule takes.
    ``outcome``: 'evaluated' or 'unevaluable' (then ``value`` is the protected one and ``detail['missing']`` names
    the absent rows).  ``rows``: the rows read and the clauses, with the columns :data:`COLUMNS`.  ``detail``:
    the counts, limits and clause results by name (see each rule).  ``oc``: the operating-characteristic figures
    by name, at the n of the rows as run.
    """
    entry: int
    rule: str
    app_key: str
    value: object
    protected: object
    outcome: str
    rows: pd.DataFrame = field(repr=False)
    detail: dict = field(default_factory=dict)
    oc: dict = field(default_factory=dict)

    @property
    def evaluated(self) -> bool:
        return self.outcome == EVALUATED


# ----------------------------------------------------------------------------
# Reading count rows; rows of the outcomes table
# ----------------------------------------------------------------------------


def _text(v) -> str:
    """A table cell as a token: '' when missing, a whole number without a decimal point ('7' for 7 and 7.0)."""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return ""
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def _index(rows, entry: int) -> dict[tuple, dict]:
    """The count rows of one register entry by (cell id, role, candidate).  ``rows``: a DataFrame, a list of dict
    rows or None."""
    records = [] if rows is None else rows.to_dict("records") if isinstance(rows, pd.DataFrame) else list(rows)
    out: dict[tuple, dict] = {}
    for row in records:
        if _text(row.get("entry")) != str(entry):
            continue
        key = (_text(row.get("cell_id")), _text(row.get("role")), _text(row.get("candidate")))
        if key in out:
            raise ValueError(f"two count rows of entry {entry} for {key}")
        out[key] = dict(row)
    return out


def _cell(counts: Mapping, failures: str = "event") -> dict:
    """The printed columns of one count row: the integers of ``sim.switch_register`` (input tables), the rate x / n
    with its Clopper-Pearson interval and the rate without the failures.  ``failures``: 'event' (x = n_events +
    n_failed, the default count of a switching rule) or 'non_event' (x = n_events; the protected option in a
    comparison of error rates, and a coverage); n = n_decided in both."""
    R, n, failed, events = (int(counts[k]) for k in ("R", "n_decided", "n_failed", "n_events"))
    rate = summary.rate_interval(events, n, failed, failures)
    untestable = counts.get("n_untestable")
    return {"R": R, "n_decided": n, "n_untestable": R - n if _text(untestable) == "" else int(untestable),
            "n_failed": failed, "n_events": events, "x": rate.x, "n": rate.n,
            "decided_fraction": n / R if R else math.nan, "rate": rate.rate,
            "rate_without_failures": events / (n - failed) if n > failed else math.nan,
            "interval": CP, "lower": rate.lower, "upper": rate.upper}


def _pass(ok: bool | None) -> str:
    return "" if ok is None else PASS if ok else FAIL


def _row(entry: int, clause: str, **fields) -> dict:
    rule, app = ENTRY[entry]
    return {"entry": entry, "rule": rule, "app_key": app, "clause": clause} | fields


def _oc_rows(entry: int, figures: Mapping[str, float], n: int, **fields) -> list[dict]:
    return [_row(entry, C_OC, decision=name, n=n, operating_characteristic=p, **fields)
            for name, p in figures.items()]


def _table(rows: list[dict], value, outcome: str, reason: str = "", flag: str = "") -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=COLUMNS)
    for c in INTEGERS:
        table[c] = pd.to_numeric(table[c], errors="coerce").round().astype("Int64")
    for c in FLOATS:
        table[c] = pd.to_numeric(table[c], errors="coerce").astype(float)
    for c in TEXT:
        table[c] = table[c].astype(object).where(table[c].notna(), "")
    table["value"], table["flag"], table["outcome"], table["reason"] = str(value), flag, outcome, reason
    return table


def _result(entry: int, rows: list[dict], value, missing: list[str], detail: dict, oc: dict | None = None,
            flag: str = "") -> Result:
    """The result of an entry from its rows: the protected value and 'unevaluable' when a row it reads is absent."""
    outcome = EVALUATED
    if missing:
        value, outcome = PROTECTED[entry], UNEVALUABLE
    rule, app = ENTRY[entry]
    table = _table(rows, value, outcome, "; ".join(missing), flag)
    return Result(entry, rule, app, value, PROTECTED[entry], outcome, table,
                  detail | {"missing": tuple(missing), "flag": flag}, dict(oc or {}))


def _statistic(primary) -> str:
    """A statistic name from a name or from the result of rule 7."""
    name = primary.value if isinstance(primary, Result) else primary
    if name not in STATISTICS:
        raise ValueError(f"a statistic is one of {STATISTICS}, not {name!r}")
    return name


# ----------------------------------------------------------------------------
# The statuses of motifs.label_oc_rule
# ----------------------------------------------------------------------------


class Status(NamedTuple):
    """A statistic under ``motifs.label_oc_rule`` at x false-'excess' labels (failures included) of n datasets."""
    status: str                        # 'pass', 'undetermined' or 'fail'
    x: int
    n: int
    rate: float
    lower: float                       # Clopper-Pearson two-sided 95% limits of x / n
    upper: float
    x_pass: int                        # the largest count that passes at n (-1: none)
    x_fail: int                        # the smallest count that fails at n (n + 1: none)
    p_pass: dict                       # {0.025: P(pass), 0.0375: P(pass)} at n, by binomial arithmetic

    @property
    def passes(self) -> bool:
        return self.status == PASS


def p_pass(n: int, rate: float, bound: float = PASS_BOUND) -> float:
    """P(a statistic whose false-'excess' rate is ``rate`` passes at n datasets): P(Bin(n, rate) <= the largest
    count whose upper limit is <= ``bound``)."""
    x = intervals.max_passing_count(int(n), bound)
    return float(stats.binom.cdf(x, int(n), rate)) if x >= 0 else 0.0


def label_oc_status(x: int, n: int, pass_bound: float = PASS_BOUND, fail_bound: float = FAIL_BOUND) -> Status:
    """The status of a statistic with ``x`` false-'excess' labels among ``n`` A1 datasets, a dataset whose
    interval is not finite counting as 'excess' (``motifs.label_oc_rule``): 'pass' if the Clopper-Pearson
    two-sided 95% upper limit of x / n is <= 0.10 (x <= 5 at n = 120), 'fail' if the lower limit exceeds 0.05
    (x >= 12), 'undetermined' otherwise (it counts as not passing).  The pass condition is read first; the two
    cannot hold together at n = 120."""
    x, n = int(x), int(n)
    lower, upper = intervals.clopper_pearson(x, n)
    status = PASS if upper <= pass_bound else FAIL if lower > fail_bound else UNDETERMINED
    rates = (NOMINAL_EXCESS, ONE_HALF_EXCESS)
    return Status(status, x, n, x / n, lower, upper, intervals.max_passing_count(n, pass_bound),
                  intervals.min_vetoing_count(n, fail_bound), {r: p_pass(n, r, pass_bound) for r in rates})


# ----------------------------------------------------------------------------
# Newcombe's paired interval
# ----------------------------------------------------------------------------


class Paired(NamedTuple):
    difference: float                  # p1 - p2 = (first_only - second_only) / n
    lower: float
    upper: float
    both: int
    first_only: int
    second_only: int
    neither: int

    @property
    def n(self) -> int:
        return self.both + self.first_only + self.second_only + self.neither


def _wilson(x: int, n: int, z: float) -> tuple[float, float]:
    """The Wilson score interval of x / n without continuity correction."""
    centre, half = 2.0 * x + z * z, z * math.sqrt(z * z + 4.0 * x * (n - x) / n)
    return (centre - half) / (2.0 * (n + z * z)), (centre + half) / (2.0 * (n + z * z))


def newcombe_paired(both: int, first_only: int, second_only: int, neither: int, level: float = 0.95) -> Paired:
    """The interval of the difference p1 - p2 of two proportions measured on the same n units, by method 10 of
    Newcombe (1998, Statistics in Medicine 17, 2635-2650): the score-based interval with the continuity-corrected
    phi.

    ``both``: the units with both events; ``first_only`` and ``second_only``: with one; ``neither``.  With (l1,
    u1) and (l2, u2) the Wilson score intervals of p1 and p2, the limits are p1 - p2 - sqrt(dl1^2 - 2 phi dl1 du2
    + du2^2) and p1 - p2 + sqrt(du1^2 - 2 phi du1 dl2 + dl2^2), dl = p - l and du = u - p.  phi is the correlation
    of the two indicators with the numerator ad - bc reduced by n/2 when it exceeds n/2, set to 0 between 0 and
    n/2 and kept below 0; phi = 0 when a margin is 0.
    """
    a, b, c, d = (int(v) for v in (both, first_only, second_only, neither))
    n = a + b + c + d
    if min(a, b, c, d) < 0 or n == 0:
        raise ValueError("a paired table needs non-negative counts and at least one unit")
    z = float(stats.norm.ppf(0.5 + level / 2.0))
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = _wilson(a + b, n, z)
    l2, u2 = _wilson(a + c, n, z)
    margins = (a + b) * (c + d) * (a + c) * (b + d)
    num = a * d - b * c
    num = num - n / 2.0 if num > n / 2.0 else 0.0 if num >= 0 else float(num)
    phi = num / math.sqrt(margins) if margins > 0 else 0.0
    dl1, du1, dl2, du2 = p1 - l1, u1 - p1, p2 - l2, u2 - p2
    down = math.sqrt(max(dl1 * dl1 - 2.0 * phi * dl1 * du2 + du2 * du2, 0.0))
    up = math.sqrt(max(du1 * du1 - 2.0 * phi * du1 * dl2 + dl2 * dl2, 0.0))
    return Paired(p1 - p2, p1 - p2 - down, p1 - p2 + up, a, b, c, d)


# ----------------------------------------------------------------------------
# Rule 7: the primary statistic (motifs.primary_statistic_rule, motifs.label_oc_rule)
# ----------------------------------------------------------------------------


def _flags(values) -> np.ndarray:
    """A 0/1 column as booleans (1, True and 'true' are set; a missing value is not)."""
    s = pd.Series(values)
    text = s.astype(str).str.strip().str.lower()
    return (text.isin(("true", "1", "1.0"))).to_numpy()


def _a4_rows(a4, R: int | None) -> tuple[pd.DataFrame | None, str]:
    """The rows of the A4 companion table on the replicates r < R, by replicate and statistic, with the columns
    ``is_failed`` (the failure flag, or a label 'not finite') and ``is_explained`` (labelled 'explained' without a
    failure); or None and what is absent when a dataset lacks one of the two statistics."""
    if a4 is None or not len(a4):
        return None, f"{A4_LABELS}: no rows"
    t = pd.DataFrame(a4).copy()
    lacking = [c for c in A4_COLUMNS if c not in t.columns]
    if lacking:
        raise ValueError(f"{A4_LABELS} lacks the columns {lacking}")
    t["statistic"] = t["statistic"].astype(str)
    t = t[t["statistic"].isin(STATISTICS)]
    if R is not None:
        t = t[pd.to_numeric(t["replicate"]) < R]
    if t.duplicated(["replicate", "statistic"]).any():
        raise ValueError(f"{A4_LABELS}: more than one row per replicate and statistic")
    per = t.groupby("replicate")["statistic"].nunique()
    paired = int((per == 2).sum())
    if paired == 0 or paired != len(per) or (R is not None and paired != R):
        return None, f"{A4_LABELS}: {paired} datasets with both statistics" + ("" if R is None else f" of {R}")
    t = t.sort_values(["replicate", "statistic"], kind="stable").reset_index(drop=True)
    label = t["label"].astype(str)
    t["is_failed"] = _flags(t["failed"]) | (label == L.NOT_FINITE).to_numpy()
    t["is_explained"] = (label == L.EXPLAINED).to_numpy() & ~t["is_failed"].to_numpy()
    return t, ""


def primary_statistic(counts, a4) -> Result:
    """``app.motifs_primary_statistic``: 'theta' only if theta passes and either (a) theta^cal does not pass or
    (b) both pass and the Newcombe interval of the false-'explained' difference (theta^cal minus theta) over the
    A4 datasets lies above 0 while clause (b) is evaluable; otherwise 'theta_cal', the protected value.

    ``counts``: the count rows of entry 7 (:data:`COUNT_COLUMNS`): cell A1, role 'excess', and cell A4, role
    'explained', each for both candidates.  A pass of a statistic whose decided fraction n_decided / R is below
    0.5 reads 'undetermined'.  ``a4``: the companion table (:data:`A4_COLUMNS`), read on the replicates r < R of
    the A4 rows.  The false-'explained' indicator of a dataset is its label 'explained'; a failure (the flag, or a
    label 'not finite') is a false 'explained' of theta and none of theta^cal.  Clause (b) is evaluable only if
    every row read has a finite ``truth_lower`` above delta.

    ``detail``: ``status`` {statistic: 'pass', 'undetermined' or 'fail'}, ``statuses`` {statistic:
    :class:`Status`}, ``clause_a``, ``clause_b`` (both pass, evaluable and the lower limit above 0), ``evaluable``,
    ``read_b`` (clause (b) is read: both statistics pass and no row is absent), ``paired`` (:class:`Paired`: both,
    theta^cal only, theta only, neither), ``truth_lower_min`` {statistic: the smallest lower limit}, ``flag`` (the
    flag that the primary statistic carries, '' for none).  The row of clause (b) holds the difference and its
    Newcombe limits only when the clause is read; otherwise these cells are empty and its note says why
    (``sim.motifs_metrics``).  An absent row makes the rule 'unevaluable': 'theta_cal' with the flag 'label rule
    not evaluated in simulation'.
    """
    found = _index(counts, 7)
    rows: list[dict] = []
    missing: list[str] = []
    status: dict[str, Status] = {}
    read: dict[str, str] = {}
    for s in STATISTICS:                                # the A1 statuses
        base = _row(7, C_CANDIDATE, candidate=s, statistic=s, cell_id=A1, role="named",
                    decision="false 'excess' label",
                    criterion=f"pass: upper limit <= {PASS_BOUND!r}; fail: lower limit > {FAIL_BOUND!r}")
        row = found.get((A1, ROLE_EXCESS, s))
        if row is None or int(row["n_decided"]) == 0:
            missing.append(f"{A1} {ROLE_EXCESS} {s}" + ("" if row is None else ": no decided replicate"))
            rows.append(base | ({"note": ABSENT} if row is None else _cell_counts(row)))
            continue
        cell = _cell(row)
        status[s] = label_oc_status(cell["x"], cell["n"])
        low = status[s].passes and cell["decided_fraction"] < DECIDED_MIN
        read[s] = UNDETERMINED if low else status[s].status
        rows.append(base | cell | {"status": read[s], "pass": _pass(read[s] == PASS),
                                   "note": f"decided fraction below {DECIDED_MIN}: a pass reads undetermined" * low})

    R4 = None                                           # the A4 count rows and the companion table
    for s in STATISTICS:
        row = found.get((A4, ROLE_EXPLAINED, s))
        if row is None:
            missing.append(f"{A4} {ROLE_EXPLAINED} {s}")
        else:
            R4 = int(row["R"]) if R4 is None else min(R4, int(row["R"]))
    table, reason = _a4_rows(a4, R4)
    if table is None:
        missing.append(reason)

    detail: dict = {"status": dict(read), "statuses": dict(status)}
    paired = None
    evaluable = False
    if table is not None:
        event: dict[str, np.ndarray] = {}
        for s in STATISTICS:
            sub = table[table["statistic"] == s]
            failed, explained = sub["is_failed"].to_numpy(), sub["is_explained"].to_numpy()
            event[s] = explained | failed if s == THETA else explained
            n, x = len(sub), int(event[s].sum())
            lower, upper = intervals.clopper_pearson(x, n)
            rows.append(_row(7, C_B_COUNT, candidate=s, statistic=s, cell_id=A4, role="named",
                             decision="false 'explained' label", R=n if R4 is None else R4, n_decided=n,
                             n_untestable=0, n_failed=int(failed.sum()), n_events=int(explained.sum()), x=x, n=n,
                             decided_fraction=1.0, rate=x / n, interval=CP, lower=lower, upper=upper,
                             rate_without_failures=(int(explained.sum()) / int((~failed).sum())
                                                    if (~failed).any() else math.nan),
                             note="a failure counts as a false 'explained'" if s == THETA
                             else "a failure counts as no false 'explained'"))
        cal, theta = event[THETA_CAL], event[THETA]
        paired = newcombe_paired(int((cal & theta).sum()), int((cal & ~theta).sum()), int((~cal & theta).sum()),
                                 int((~cal & ~theta).sum()))
        lowest: dict[str, float] = {}
        for s in STATISTICS:                            # the evaluability of clause (b): the truth limits
            sub = table[table["statistic"] == s]
            low = pd.to_numeric(sub["truth_lower"], errors="coerce").to_numpy(dtype=float)
            lowest[s] = float(np.min(low)) if np.all(np.isfinite(low)) else math.nan
            for k, grp in sub.groupby("k_star", dropna=False, sort=True):
                lo = pd.to_numeric(grp["truth_lower"], errors="coerce").to_numpy(dtype=float)
                ok = bool(np.all(np.isfinite(lo)) and np.all(lo > L.DELTA))
                truth = pd.to_numeric(grp["truth"], errors="coerce").to_numpy(dtype=float)
                rows.append(_row(7, C_B_TRUTH, candidate=s, statistic=s, cell_id=A4, n=len(grp),
                                 decision=f"truth at k* = {_text(k) or 'none'}", estimate=float(np.mean(truth)),
                                 lower=float(np.min(lo)) if np.all(np.isfinite(lo)) else math.nan,
                                 interval="lower 95% limit of the truth", criterion=f"lower limit > delta = "
                                 f"{L.DELTA:.6f}", **{"pass": _pass(ok)}))
        evaluable = all(math.isfinite(v) and v > L.DELTA for v in lowest.values())
        detail |= {"paired": paired, "truth_lower_min": lowest}

    passes = {s: read.get(s) == PASS for s in STATISTICS}
    clause_a = passes[THETA] and not passes[THETA_CAL]
    above = paired is not None and paired.lower > 0
    read_b = passes[THETA] and passes[THETA_CAL] and not missing
    clause_b = read_b and evaluable and above
    value = THETA if (clause_a or clause_b) and not missing else THETA_CAL
    if missing:
        flag = L.FLAG_NOT_EVALUATED
    elif value == THETA_CAL:
        flag = {FAIL: L.FLAG_NOT_CALIBRATED, UNDETERMINED: L.FLAG_NOT_RESOLVED}.get(read[THETA_CAL], "")
    else:
        flag = ""
    detail |= {"clause_a": bool(clause_a), "clause_b": bool(clause_b), "evaluable": bool(evaluable),
               "read_b": bool(read_b)}

    head = [_row(7, C_ENTRY, candidate=value, statistic=value, status=UNEVALUABLE if missing else read[value],
                 note="unevaluable: the protected value" if missing else "switch by clause (a)" if clause_a
                 else "switch by clause (b)" if clause_b else "theta_cal stays primary")]
    clauses = [_row(7, C_A, note="theta passes and theta_cal does not pass", **{"pass": _pass(bool(clause_a))})]
    if paired is not None:
        clauses.append(_row(7, C_B_VETO, cell_id=A4, criterion=f"every truth lower limit > delta = {L.DELTA:.6f}",
                            note="" if evaluable else "clause (b) does not license the switch",
                            **{"pass": _pass(evaluable)}))
        b_row = _row(7, C_B, cell_id=A4, role="named", decision="false 'explained' rate, theta_cal minus theta",
                     n=paired.n, interval=NEWCOMBE, criterion="both pass, evaluable, lower limit > 0")
        if read_b:
            b_row |= {"estimate": paired.difference, "lower": paired.lower, "upper": paired.upper,
                      "pass": _pass(bool(clause_b)),
                      "note": f"both {paired.both}, theta_cal only {paired.first_only}, theta only "
                              f"{paired.second_only}, neither {paired.neither}"}
        else:                                           # not computed: no difference and no limits are printed
            failing = [s for s in (THETA, THETA_CAL) if not passes[s]]
            b_row["note"] = "not read: " + ("the entry is unevaluable" if missing
                                            else " and ".join(failing) + (" does" if len(failing) == 1 else " do")
                                            + " not pass")
        clauses.append(b_row)
    oc: dict = {}
    if THETA in status:                                 # at the n of the A1 row of theta, the less protected option
        st = status[THETA]
        oc = {OC_PASS_NOMINAL: st.p_pass[NOMINAL_EXCESS], OC_PASS_ONE_HALF: st.p_pass[ONE_HALF_EXCESS]}
        clauses += _oc_rows(7, oc, st.n, cell_id=A1, x=st.x_pass,
                            criterion=f"a statistic passes at x <= {st.x_pass} of {st.n}")
    result = _result(7, head + rows[:len(STATISTICS)] + clauses[:1] + rows[len(STATISTICS):] + clauses[1:], value,
                     missing, detail, oc, flag)
    if missing:                                         # 'unevaluable' for every candidate of the app key
        result.rows.loc[result.rows["clause"] == C_CANDIDATE, "status"] = UNEVALUABLE
    return result


def _cell_counts(row: Mapping) -> dict:
    """The integers of a count row without a decided replicate (no rate, no interval)."""
    R, n, failed, events = (int(row[k]) for k in ("R", "n_decided", "n_failed", "n_events"))
    return {"R": R, "n_decided": n, "n_untestable": R - n, "n_failed": failed, "n_events": events,
            "note": "no decided replicate"}


# ----------------------------------------------------------------------------
# Rule 8: S2 in the robustness core set (motifs.s2_core_rule)
# ----------------------------------------------------------------------------


def p_ratio_only(n: int, rate: float, bound: float = DEFECT_BOUND) -> float:
    """P('ratio_only' | decisive rate ``rate``) at n datasets: P(Bin(n, rate) >= the smallest count whose lower
    limit exceeds ``bound``)."""
    x = intervals.min_vetoing_count(int(n), bound)
    return float(stats.binom.sf(x - 1, int(n), rate))


def s2_core(counts, primary=THETA_CAL, bound: float = DEFECT_BOUND) -> Result:
    """``app.motifs_s2_core``: 'ratio_only' only if the Clopper-Pearson two-sided 95% lower limit of x_S2 / n
    exceeds 0.05 (x_S2 >= 6 at n = 40); otherwise 'label', the protected value (``motifs.s2_core_rule``).

    ``counts``: the count rows of entry 8: cell A1, role 's2_decisive', one row per candidate; the row of
    ``primary`` (the value of rule 7, as a name or its :class:`Result`) is read, with x_S2 = n_events + n_failed
    (a non-finite S2 interval counts as decisive) over n = n_decided.  The row of the other statistic is printed
    when present.  The test reads a lower limit, so no decided-fraction clause applies.  ``detail``: ``statistic``,
    ``x``, ``n``, ``lower``, ``upper``, ``x_min`` (the smallest count that gives 'ratio_only' at n).  An absent row,
    or one without a decided replicate, makes the rule 'unevaluable' ('label').
    """
    s = _statistic(primary)
    found = _index(counts, 8)
    cells: list[dict] = []
    oc_rows: list[dict] = []
    missing: list[str] = []
    detail: dict = {"statistic": s}
    oc: dict = {}
    value = S2_LABEL
    for cand in (s,) + tuple(c for c in STATISTICS if c != s):
        primary_row = cand == s
        base = _row(8, C_CELL if primary_row else C_REPORTED, candidate=cand, statistic=cand, cell_id=A1,
                    role="named" if primary_row else "", decision="decisive S2 label ('excess' or 'deficit')",
                    criterion=f"'ratio_only' if lower limit > {bound!r}")
        row = found.get((A1, ROLE_S2, cand))
        if row is None or int(row["n_decided"]) == 0:
            if primary_row:
                missing.append(f"{A1} {ROLE_S2} {cand}" + ("" if row is None else ": no decided replicate"))
                cells.append(base | ({"note": ABSENT} if row is None else _cell_counts(row)))
            continue
        cell = _cell(row)
        defect = bool(cell["lower"] > bound)
        cells.append(base | cell | {"pass": _pass(not defect), "note": "" if primary_row else "not read"})
        if primary_row:
            n = cell["n"]
            value = S2_RATIO_ONLY if defect else S2_LABEL
            x_min = intervals.min_vetoing_count(n, bound)
            detail |= {"x": cell["x"], "n": n, "lower": cell["lower"], "upper": cell["upper"], "x_min": x_min}
            oc = {OC_RATIO_ONLY_NOMINAL: p_ratio_only(n, DEFECT_BOUND, bound),
                  OC_RATIO_ONLY_TWICE: p_ratio_only(n, 2 * DEFECT_BOUND, bound)}
            oc_rows = _oc_rows(8, oc, n, cell_id=A1, x=x_min, criterion=f"'ratio_only' at x >= {x_min} of {n}")
    head = [_row(8, C_ENTRY, candidate=PROTECTED[8] if missing else value, statistic=s,
                 note="unevaluable: the protected value" if missing else "the defect test of the S2 label"
                 + ("" if value == S2_LABEL else ": the lower limit exceeds the bound"))]
    return _result(8, head + cells + oc_rows, value, missing, detail, oc)


# ----------------------------------------------------------------------------
# Rule 9: the starting number of fold replicates (motifs.b_fold_rule)
# ----------------------------------------------------------------------------


def order_index(n: int, q: float = PERCENTILE, level: float = LIMIT_LEVEL) -> int | None:
    """k = the smallest integer in 1..n with P(Bin(n, q) <= k - 1) >= ``level``: the k-th order statistic of n
    independent values is a distribution-free upper confidence limit of their q quantile at that level (188 at n =
    200, coverage 0.968).  None when no order statistic qualifies (n < 29 at q = 0.9 and level 0.95)."""
    n = int(n)
    cdf = stats.binom.cdf(np.arange(n), n, q)           # index k - 1 = 0, ..., n - 1
    ok = np.nonzero(cdf >= level)[0]
    return int(ok[0]) + 1 if ok.size else None


def _vs_frame(vs) -> pd.DataFrame:
    """The companion table of v_s with the columns :data:`VS_COLUMNS` ('cell' is read as 'cell_id'), restricted to
    the arm-A null cells and the two statistics."""
    if vs is None:
        return pd.DataFrame(columns=list(VS_COLUMNS))
    t = pd.DataFrame(vs).copy()
    if "cell_id" not in t.columns and "cell" in t.columns:
        t = t.rename(columns={"cell": "cell_id"})
    lacking = [c for c in VS_COLUMNS if c not in t.columns]
    if lacking:
        raise ValueError(f"{VS} lacks the columns {lacking}")
    t["cell_id"], t["statistic"] = t["cell_id"].astype(str), t["statistic"].astype(str)
    t = t[t["cell_id"].isin(NULL_CELLS) & t["statistic"].isin(STATISTICS)]
    if t.duplicated(["cell_id", "replicate", "statistic"]).any():
        raise ValueError(f"{VS}: more than one row per cell, replicate and statistic")
    return t


def b_fold_start(vs, counts=None, candidates: tuple[int, ...] = B_CANDIDATES) -> Result:
    """``app.motifs_b_fold_start`` = B_0: the smallest candidate B for which, for both statistics, the k-th order
    statistic of sqrt(v_s / B) over the N0 arm-A null datasets is <= delta/4 (:func:`order_index`); 100, the
    protected value, if no candidate qualifies (``motifs.b_fold_rule``).

    ``vs``: the companion table (:data:`VS_COLUMNS`) of v_s per dataset of A1, A2 and A3 and statistic; a v_s that
    is not finite (or negative) counts as +infinity.  ``counts``: the count rows of entry 9 (cell A1, A2, A3; role
    'vs'; both candidates); when given, each cell is read on its replicates r < R and a dataset of R without a row
    in ``vs`` counts as +infinity; when None, every row of ``vs`` is read.  A cell without a count row or without
    any row of v_s for a statistic makes the rule 'unevaluable' (100).  When N0 is too small for an order
    statistic to qualify, the limit is infinite and no candidate qualifies.

    ``detail``: ``N0`` and ``k`` {statistic: value}, ``limits`` {(B, statistic): the order statistic of sqrt(v_s /
    B)}, ``exceed`` {(B, statistic): datasets above delta/4}, ``passes`` {B: both statistics}, ``met`` (a candidate
    qualified), ``threshold`` (delta/4).  The pass column of the entry row reads 'met', 'not met' or 'none'
    (unevaluable).
    """
    table = _vs_frame(vs)
    found = None if counts is None else _index(counts, 9)
    cells: list[dict] = []
    missing: list[str] = []
    values: dict[str, np.ndarray] = {}
    for s in STATISTICS:
        parts = []
        for cell_id in NULL_CELLS:
            sub = table[(table["cell_id"] == cell_id) & (table["statistic"] == s)]
            base = _row(9, C_CELL, candidate=s, statistic=s, cell_id=cell_id, role="named", decision="v_s")
            if found is None:
                R = len(sub)
            else:
                row = found.get((cell_id, ROLE_VS, s))
                R = 0 if row is None else int(row["R"])
                sub = sub[pd.to_numeric(sub["replicate"]) < R]
            if R == 0 or len(sub) == 0:                 # no count row, or no row of v_s for the cell
                missing.append(f"{cell_id} {ROLE_VS} {s}" if R == 0 else f"{VS}: {cell_id} {s}")
                cells.append(base | {"note": ABSENT})
                continue
            v = pd.to_numeric(sub["v_s"], errors="coerce").to_numpy(dtype=float)
            v = np.where(np.isfinite(v) & (v >= 0), v, np.inf)
            absent = max(R - len(v), 0)
            parts.append(np.concatenate([v, np.full(absent, np.inf)]))
            cells.append(base | {"R": R, "n_decided": R, "n_untestable": 0, "n_failed": int(np.isinf(parts[-1]).sum()),
                                 "n_events": 0, "n": R,
                                 "note": f"{absent} datasets without a row count as +infinity" * (absent > 0)})
        values[s] = np.sort(np.concatenate(parts)) if parts else np.empty(0)

    detail: dict = {"threshold": THRESHOLD}
    rows: list[dict] = []
    oc: dict = {}
    value, met = PROTECTED[9], False
    if not missing:
        N0 = {s: int(values[s].size) for s in STATISTICS}
        k = {s: order_index(N0[s]) for s in STATISTICS}
        limits, exceed, passes = {}, {}, {}
        for B in candidates:
            for s in STATISTICS:
                root = np.sqrt(values[s] / B)
                limits[(B, s)] = float(root[k[s] - 1]) if k[s] is not None else math.inf
                exceed[(B, s)] = int((root > THRESHOLD).sum())
                rows.append(_row(9, C_B_FOLD, candidate=str(B), statistic=s, x=exceed[(B, s)], n=N0[s],
                                 decision="sqrt(v_s / B) above delta/4", rate=exceed[(B, s)] / N0[s],
                                 interval="no order statistic qualifies" if k[s] is None
                                 else f"order statistic {k[s]} of {N0[s]}", upper=limits[(B, s)],
                                 criterion=f"upper limit <= delta/4 = {THRESHOLD:.6f}",
                                 **{"pass": _pass(limits[(B, s)] <= THRESHOLD)}))
            passes[B] = all(limits[(B, s)] <= THRESHOLD for s in STATISTICS)
        first = next((B for B in candidates if passes[B]), None)
        met = first is not None
        value = first if met else PROTECTED[9]
        detail |= {"N0": N0, "k": k, "limits": limits, "exceed": exceed, "passes": passes}
        n0, k0 = N0[THETA_CAL], k[THETA_CAL]
        if k0 is not None and N0[THETA] == n0:          # one statistic passes when at most N0 - k datasets exceed
            oc = {OC_PERCENTILE_COVERAGE: float(stats.binom.cdf(k0 - 1, n0, PERCENTILE)),
                  OC_B_HALF: float(stats.binom.cdf(n0 - k0, n0, TARGET_SHARE / 2)),
                  OC_B_TARGET: float(stats.binom.cdf(n0 - k0, n0, TARGET_SHARE))}
            rows += _oc_rows(9, oc, n0, x=n0 - k0,
                             criterion=f"a statistic passes when at most {n0 - k0} of {n0} datasets exceed")
    detail["met"] = met
    note = ("unevaluable: the protected value" if missing else "the smallest candidate B that qualifies"
            if met else "no candidate B qualifies: the protected value")
    head = [_row(9, C_ENTRY, candidate=str(value), note=note,
                 criterion=f"order statistic of sqrt(v_s / B) <= delta/4 = {THRESHOLD:.6f}, both statistics",
                 **{"pass": NONE if missing else MET if met else NOT_MET})]
    return _result(9, head + cells + rows, value, missing, detail, oc)


# ----------------------------------------------------------------------------
# The coverage flag (motifs.label_oc_rule)
# ----------------------------------------------------------------------------


class Coverage(NamedTuple):
    flagged: bool                      # the Clopper-Pearson upper limit of x_cov / n is < 0.95
    status: str                        # 'flagged' or 'not flagged'
    x: int
    n: int
    rate: float
    lower: float
    upper: float
    flag: str                          # the flag text that every interval then carries ('' when not flagged)


def coverage_flag(x_cov: int, n: int, nominal: float = NOMINAL_COVERAGE) -> Coverage:
    """The coverage flag of ``motifs.label_oc_rule``: with ``x_cov`` of the ``n`` arm-A datasets covering their
    truth (a non-finite interval does not cover), flagged if the Clopper-Pearson two-sided 95% upper limit of
    x_cov / n is < 0.95 (x_cov <= 220 at n = 240); every interval then carries the flag 'coverage below nominal
    in simulation'."""
    x_cov, n = int(x_cov), int(n)
    lower, upper = intervals.clopper_pearson(x_cov, n)
    flagged = bool(upper < nominal)
    return Coverage(flagged, FLAGGED if flagged else NOT_FLAGGED, x_cov, n, x_cov / n, lower, upper,
                    L.FLAG_COVERAGE_BELOW if flagged else "")


def _pooled(found: Mapping, role: str, s: str) -> tuple[dict | None, list[str]]:
    """The four arm-A count rows of a role and statistic summed, or None and the absent rows."""
    rows = {c: found.get((c, role, s)) for c in ARM_A}
    absent = [f"{c} {role} {s}" for c, row in rows.items() if row is None]
    if absent:
        return None, absent
    total = {k: sum(int(row[k]) for row in rows.values()) for k in ("R", "n_decided", "n_failed", "n_events")}
    return total, []


def coverage(counts, primary=THETA_CAL) -> Result:
    """The row coverage_flag of entry 7: the coverage flag of the primary statistic over the arm-A datasets.

    ``counts``: the count rows of entry 7 with role 'coverage', one per cell A1 to A4 and candidate; the rows of
    ``primary`` (the value of rule 7) are summed: x_cov = n_events, n = n_decided, n_failed = the non-finite
    intervals, which do not cover.  ``value``: 'flagged', 'not flagged', or 'not evaluated' when a cell has no
    row (or no dataset); ``detail['flag']``: the flag text that the intervals of ``motifs.jackknife`` then carry
    ('coverage below nominal in simulation', '' or 'coverage not evaluated in simulation').  Rows of role
    'coverage_d1' (the intervals at df = D - 1) are printed when present and read by no rule.  The row carries no
    app key; its limits are those of x_cov / n, and the label of ``shared.coverage_rule`` for these limits is in
    its note, in the wording of a class-D row at n (``summary.class_wording``: 'not resolved at R = 240' where it
    would read 'unclear').

    When ``primary`` is the :class:`Result` of rule 7 and that rule is unevaluable, the flag is not computed:
    'not evaluated' with the reason 'entry 7 unevaluable', also when the coverage rows exist (``sim.motifs_metrics``
    declares an unevaluable entry 7 with an evaluated flag impossible).  A statistic given by name is read as it
    is.
    """
    s = _statistic(primary)
    found = _index(counts, 7)
    base = {"entry": 7, "rule": LABEL_OC, "app_key": "", "candidate": s, "statistic": s,
            "cell_id": "+".join(ARM_A), "decision": "the interval covers the truth"}
    if isinstance(primary, Result) and not primary.evaluated:
        total, missing = None, [SEVEN_UNEVALUABLE]
    else:
        total, missing = _pooled(found, ROLE_COVERAGE, s)
        if total is not None and total["n_decided"] == 0:
            total, missing = None, [f"{ROLE_COVERAGE} {s}: no decided replicate"]
    rows: list[dict] = []
    detail: dict = {"statistic": s}
    if total is None:
        value, flag = NOT_EVALUATED, L.FLAG_COVERAGE_NOT_EVALUATED
        rows.append(base | {"clause": C_COVERAGE, "status": NOT_EVALUATED,
                            "note": SEVEN_UNEVALUABLE if missing == [SEVEN_UNEVALUABLE] else ABSENT})
    else:
        cell = _cell(total, "non_event")
        cov = coverage_flag(cell["x"], cell["n"])
        value, flag = cov.status, cov.flag
        rows.append(base | {"clause": C_COVERAGE} | cell | {
            "status": cov.status, "criterion": f"flagged if upper limit < {NOMINAL_COVERAGE!r}",
            "note": "shared.coverage_rule: "
                    + summary.class_wording(summary.coverage_label(cov.lower, cov.upper), ROW_CLASS, cov.n)})
        detail |= {"coverage": cov}
        other, _ = _pooled(found, ROLE_COVERAGE_D1, s)
        if other is not None and other["n_decided"] > 0:
            rows.append(base | {"clause": C_COVERAGE_D1} | _cell(other, "non_event") | {"note": "read by no rule"})
    outcome = UNEVALUABLE if missing else EVALUATED
    table = _table(rows, value, outcome, "; ".join(missing), flag)
    return Result(7, LABEL_OC, "", value, NOT_EVALUATED, outcome, table,
                  detail | {"missing": tuple(missing), "flag": flag})


# ----------------------------------------------------------------------------
# The rules in order; files
# ----------------------------------------------------------------------------


def evaluate(tables: Mapping[str, pd.DataFrame]) -> dict:
    """The rules in the order of ``sim.switch_register``: ``{7: ..., 'coverage_flag': ..., 8: ..., 9: ...}``.

    ``tables``: 'sim_motifs_switch_inputs' (the count rows of every entry), 'sim_motifs_switch_a4_labels' and
    'sim_motifs_switch_vs'; a table that is not given makes the rules that read it 'unevaluable'.  Rule 8 and the
    coverage flag read the statistic that rule 7 chooses.  When rule 7 is unevaluable, rule 8 reads the protected
    'theta_cal' and the coverage flag reads 'not evaluated'.
    """
    counts = tables.get(SWITCH_INPUTS)
    counts = [] if counts is None else counts
    seven = primary_statistic(counts, tables.get(A4_LABELS))
    return {7: seven, "coverage_flag": coverage(counts, seven), 8: s2_core(counts, seven),
            9: b_fold_start(tables.get(VS), counts)}


def read_tables(directory) -> dict[str, pd.DataFrame]:
    """The tables that :func:`evaluate` reads, from the CSV files of ``directory`` that exist."""
    out = {}
    for name in (SWITCH_INPUTS, A4_LABELS, VS):
        path = Path(directory) / f"{name}.csv"
        if path.exists():
            out[name] = pd.read_csv(path, dtype={"cell_id": str, "role": str, "candidate": str, "statistic": str,
                                                 "label": str})
    return out


def write(results: Mapping, path, note: str | None = None) -> pd.DataFrame:
    """Write the rows of the rules as one plain CSV file, ``sim_motifs_switch_outcomes.csv`` (columns
    :data:`COLUMNS`: every row holds the value, the flag, the outcome and the reason of its rule), in the order
    entry 7, the row coverage_flag, entry 8, entry 9; returns the table written.

    ``note``: a text appended to the ``note`` of every row (after '; ' where the row has a note), by which a
    caller marks a file written from incomplete inputs, so that no row of it reads as final.  The results
    themselves are not changed."""
    order = [k for k in (7, "coverage_flag", 8, 9) if k in results]
    table = pd.concat([results[k].rows for k in order], ignore_index=True)
    if note:
        table["note"] = [f"{old}; {note}" if old else note for old in table["note"].astype(object)]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    return table
