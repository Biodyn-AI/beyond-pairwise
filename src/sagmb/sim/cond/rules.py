"""The three switching rules of the C1 simulation study, as functions of the switch input rows and companion tables.

The frozen plan fixes three settings of the real-data analysis of component C1 from the simulation results, so that
no setting is chosen after a look at real data (``sim.switch_register`` entries 1 to 3):

1. :func:`j_min`, ``app.cond_j_min``: the donor minimum J_min of ``cond.j_min_rule`` as ``sim.cond_j_min_size``
   reads it.  A rung is the 30 rule cells of ``sim.cond_s0`` at J = 4, 8 or 12; it passes when every cell passes.
   The first passing rung gives J_min = 5, 8 or 12, otherwise J_min = 16.  The 30 cells at J = 5 and at J = 16 are
   checks: they enter no rung and set the labels 'size not verified at J = 5' (if J_min = 5 and the J = 5 check
   fails) and 'size not verified at J = 16' (if J_min = 16 and the J = 16 check fails).  A rung above the chosen
   value that fails is reported.
2. :func:`l_scale`, ``app.cond_l_inferential``: whether scale L carries inferential output (``cond.l_scale_switch``).
   True only if (a) each of the 24 named cells passes and (b) no veto cell vetoes.  A veto cell whose expected
   L-testable count among its first 500 replicates, from its design, is below 50 is listed as not read and does not
   veto (:func:`veto_expected_counts`).
3. :func:`fdr_claim`, ``app.cond_fdr_claim``: the pair of values meaningful and point_null
   (``cond.fdr_claim_rule``).  meaningful is true only if (i) the FWER of meaningful calls in the S4b cells T0 and
   T1 and the realised FDR (the mean of FDP_r) in T2 and T3 have an upper limit <= 0.075, (ii) the pooled S5
   null-arm non-coverage of the M2-O contrast interval has a profile-clustered Korn-Graubard upper limit <= 0.075,
   and (iii) no 'size not verified' label of rule 1 applies.  point_null is true only if the FWER of the point-null
   family in T0 and its realised FDR in T1, T2 and T3 have an upper limit <= 0.075, (ii) and (iii) hold, and the
   veto does not apply: a profile-clustered Korn-Graubard lower limit above 0.075 of the S5 null-arm non-coverage
   of the HTZ region, read over its testable replicates at every effective count.

Each function is a pure function of the tables it is given and returns a :class:`Result`: the value of the setting,
the outcome word and the rows it read with their counts, limits and pass or fail.  :func:`evaluate` applies the
three in the order of the register (rule 3 reads the labels of rule 1) and :func:`write` writes their rows as one
CSV file.  :func:`j_min` reads the rows of entry 1 only, so it gives the provisional J* of ``sim.cond_sequencing``
as soon as the S0 rows exist.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``): ``cond.j_min_rule``, ``sim.cond_j_min_size``,
``cond.l_scale_switch``, ``cond.fdr_claim_rule``; ``sim.switch_rules`` (i) to (v); ``sim.switch_register`` (entries
1 to 3, input and companion tables, the outcome values of its outputs and of its R clause); ``shared.mc_interval``;
``sim.replicate_policy`` (a rule reads the replicates r < R of its rows); ``sim.cond_s4b``, ``sim.cond_s5`` and
``sim.cond_metrics`` (the companion tables and the macros that read the outcomes).

Criteria (``sim.switch_rules`` (ii) and (iii), ``shared.mc_interval``; the bound 0.075 is 1.5 times the nominal
rate):

* one count per cell: x = n_events + n_failed over n = n_decided (a testable replicate with a failed fit or a
  non-finite statistic counts as an event), with the two-sided 95% Clopper-Pearson interval.  A named or check cell
  passes when its upper limit is <= 0.075, it has a testable replicate and its decided fraction n_decided / R is at
  least 0.5.  A veto cell vetoes when its lower limit is > 0.075; it is exempt from the decided-fraction clause and
  does not veto without a testable replicate.
* a realised FDR (a mean of FDP_r, a failed replicate counting as FDP_r = 1): the replicate-bootstrap 95%
  percentile upper limit, 2,000 resamples on the stream ``switch.cond_fdr_claim.<quantity>.mcboot``
  (:func:`stream`; the draw order and the quantile rule of ``sagmb.sim.summary.bootstrap_interval``).
* a rate of the S5 null arm: the Korn-Graubard interval with the profile as the cluster (its replicates pooled);
  without an interval (no test, or fewer than 2 profiles with a test) a named cell fails and the veto does not
  apply.

Tables read.  Count rows (``sim_cond_switch_inputs``, as ``sagmb.sim.cond.tables.switch_rows`` writes them):
columns ``entry``, ``cell_id``, ``role``, ``candidate``, ``R``, ``n_decided``, ``n_failed``, ``n_events`` (and
``n_untestable``, ``method``, ``decision``, ``replicates``, which are printed).  Entry 1: role 'rung' or 'check';
entry 2: role 'named' or 'veto'; entry 3: the rows of T0 and T1 with role 'named' and the family ('meaningful',
'point_null') in ``candidate``.  The cells of each entry are those of the design registry
(``sagmb.sim.cond.design.rule_rows``).  ``sim_cond_s4b_fdp`` (:data:`FDP_COLUMNS`): one row per ``cell_id`` (T1,
T2, T3), ``family`` and ``replicate`` with ``FDP_r`` and ``status`` ('decided' or a failure reason).
``sim_cond_s5_pooled`` (:data:`POOLED_COLUMNS`): one row per ``replicate`` of ``cell_id`` 'arm=null' with
``profile``, ``m_r``, ``x_r``, ``htz_testable``, ``htz_noncoverage`` (0 or 1) and ``status``.

Replicates read by rule 3 in the companion tables: r < 2,000 in T1 and in the S5 null arm; r < 255 in T2 and
r < 128 in T3, the R that decision row sim_cap_01 of the decision log sets for both families in place of 100.  Its
outcome therefore reads 'restated by sim_cap_01' (``sim.switch_register``, R clause).  The count rows of T0 and T1
are read as the stage wrote them.

Outcome words: 'evaluated'; 'restated by sim_cap_01' (evaluated at the R that the row restates); 'unevaluable'
when a named or veto row that the rule reads is absent from the tables, in which case the value is the protected
one (J_min = 16; false; both members false) and ``detail['missing']`` names the rows.  An absent check cell fails
its check and leaves the rule evaluated.

Not in this module: content hashes, the comparison of replicate counts with the R of the register, the operating
characteristic and the flags of an entry, decision-log rows.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from sagmb.sim import design_thresholds, intervals, labels, summary
from sagmb.sim.cond import design as D
from sagmb.sim.store import DECIDED, UNTESTABLE

LIMIT = 0.075                       # 1.5 x the nominal rate 0.05: the bound of every criterion of the three rules
DECIDED_MIN = 0.5                   # sim.switch_rules (ii): a named or check cell below this decided fraction fails
VETO_MIN_COUNT = 50                 # sim.switch_rules (iii): a veto cell is read from this expected count on

# the tables read (names of sim.cond_metrics) and the columns read from each
SWITCH_INPUTS, S4B_FDP, S5_POOLED = "sim_cond_switch_inputs", "sim_cond_s4b_fdp", "sim_cond_s5_pooled"
COUNT_COLUMNS = ("entry", "cell_id", "role", "candidate", "R", "n_decided", "n_failed", "n_events")
FDP_COLUMNS = ("cell_id", "family", "replicate", "FDP_r", "status")
POOLED_COLUMNS = ("cell_id", "replicate", "profile", "m_r", "x_r", "htz_testable", "htz_noncoverage", "status")

# register entry -> (rule key, app key); the protected value of each entry
ENTRY = {1: (D.J_MIN, "app.cond_j_min"), 2: (D.L_SCALE, "app.cond_l_inferential"),
         3: (D.FDR_CLAIM, "app.cond_fdr_claim")}
FAMILIES = ("meaningful", "point_null")                 # the two members of app.cond_fdr_claim
PROTECTED = {1: D.J_MIN_PROTECTED, 2: False, 3: dict.fromkeys(FAMILIES, False)}

EVALUATED, UNEVALUABLE = "evaluated", "unevaluable"     # outcome words of sim.switch_register (outputs)
RESTATED = "restated by sim_cap_01"                     # entry 3: T2 and T3 at the R of that decision row

RUNGS = tuple(D.J_MIN_RUNGS)                            # (4, 8, 12), in the order of cond.j_min_rule
SIZE_LABELS = {J: f"size not verified at J = {J}" for J in D.J_MIN_CHECKS}

FWER_CELLS = {"meaningful": ("T0", "T1"), "point_null": ("T0",)}            # every hypothesis of the family null
FDP_CELLS = {"meaningful": ("T2", "T3"), "point_null": ("T1", "T2", "T3")}  # realised FDR = the mean of FDP_r
S5_NULL = "arm=null"
# replicates r < R that rule 3 reads in the companion tables; T2 and T3 at the R of decision row sim_cap_01
READ_R = {"T1": 2000, "T2": 255, "T3": 128, S5_NULL: 2000}

CP, BOOT, KG = "Clopper-Pearson", "replicate bootstrap", "Korn-Graubard, profile clusters"
PRINTED_ROLE = {"rung": "named", "check": "check"}      # entry 1: a rung cell is a named cell of the register
ABSENT = "no row in the tables"
COLUMNS = ["entry", "rule", "app_key", "clause", "candidate", "cell_id", "role", "method", "decision", "replicates",
           "R", "n_decided", "n_untestable", "n_tests", "n_failed", "n_events", "x", "n", "decided_fraction",
           "clusters", "n_eff", "design_effect", "expected_count", "rate", "rate_without_failures", "estimate",
           "interval", "lower", "upper", "criterion", "pass", "note", "value", "outcome"]
INTEGERS = ("entry", "R", "n_decided", "n_untestable", "n_tests", "n_failed", "n_events", "x", "n", "clusters")
TEXT = ("clause", "candidate", "cell_id", "role", "method", "decision", "replicates", "interval", "criterion",
        "pass", "note")
FLOATS = ("decided_fraction", "n_eff", "design_effect", "expected_count", "rate", "rate_without_failures",
          "estimate", "lower", "upper")


@dataclass(frozen=True, eq=False)
class Result:
    """The outcome of one switching rule.

    ``value``: the setting, typed as its register entry states it: an int (J_min: 5, 8, 12 or 16), a bool (scale L
    inferential) or a dict of the two bools 'meaningful' and 'point_null' (the FDR statements).  ``outcome``:
    'evaluated', 'restated by sim_cap_01' or 'unevaluable' (then ``value`` is the protected value).  ``rows``: the
    rows read, one per clause and per cell, with the columns :data:`COLUMNS`; ``pass`` is 'pass' or 'fail' under
    the row's criterion (on a veto row 'fail' means that the cell vetoes) and empty where no criterion is read.
    ``detail``: what the rule decided on, by name (see each rule).
    """
    entry: int
    rule: str
    app_key: str
    value: object
    outcome: str
    rows: pd.DataFrame = field(repr=False)
    detail: dict = field(default_factory=dict)

    @property
    def evaluated(self) -> bool:
        return self.outcome != UNEVALUABLE


class Judged(NamedTuple):
    """One cell under its criterion: the printed columns, whether it passes (a veto cell: whether it does not
    veto) and the reasons of a fail ('no testable replicate', 'decided fraction', 'upper limit', 'veto')."""
    columns: dict
    ok: bool
    reasons: tuple[str, ...]


# ----------------------------------------------------------------------------
# Reading count rows; one cell under its criterion
# ----------------------------------------------------------------------------


def _text(v) -> str:
    """A table cell as a token: '' when missing, a whole number without a decimal point ('5' for 5 and 5.0)."""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return ""
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def _index(rows, entry: int, candidate: bool = False) -> dict[tuple, dict]:
    """The count rows of one register entry by (cell id, role), or by (cell id, role, candidate).  ``rows``: a
    DataFrame, a list of dict rows (``tables.switch_rows``) or None."""
    records = [] if rows is None else rows.to_dict("records") if isinstance(rows, pd.DataFrame) else list(rows)
    out: dict[tuple, dict] = {}
    for row in records:
        if _text(row.get("entry")) != str(entry):
            continue
        key = (_text(row.get("cell_id")), _text(row.get("role")))
        key += (_text(row.get("candidate")),) if candidate else ()
        if key in out:
            raise ValueError(f"two count rows of entry {entry} for {key}")
        out[key] = dict(row)
    return out


def _pass(ok: bool | None) -> str:
    return "" if ok is None else "pass" if ok else "fail"


def _printed(counts: Mapping) -> dict:
    """The columns of a count row that are printed as they are."""
    return {k: _text(counts.get(k)) for k in ("method", "decision", "replicates")}


def judge(counts: Mapping, read: str = "upper", limit: float = LIMIT, fraction: bool = True) -> Judged:
    """One count row under the criterion of a named or check cell (``read='upper'``) or of a veto cell
    (``read='lower'``).

    ``counts`` holds the integers ``R``, ``n_decided``, ``n_failed`` and ``n_events`` of ``sim.switch_register``
    (input tables).  The rate is x / n with x = n_events + n_failed and n = n_decided, with its Clopper-Pearson
    interval; the rate without the failures, n_events / (n_decided - n_failed), is printed next to it.  'upper':
    the cell passes when its upper limit is <= ``limit``, it has a testable replicate and (``fraction``) its
    decided fraction n_decided / R is at least 0.5.  'lower': the cell vetoes when its lower limit is > ``limit``;
    no decided-fraction clause, and no veto without a testable replicate.
    """
    R, n, failed, events = (int(counts[k]) for k in ("R", "n_decided", "n_failed", "n_events"))
    rate = summary.rate_interval(events, n, failed, "event")
    untestable = counts.get("n_untestable")
    columns = {"R": R, "n_decided": n, "n_untestable": R - n if _text(untestable) == "" else int(untestable),
               "n_failed": failed, "n_events": events, "x": rate.x, "n": rate.n,
               "decided_fraction": n / R if R else math.nan, "rate": rate.rate,
               "rate_without_failures": events / (n - failed) if n > failed else math.nan,
               "interval": CP, "lower": rate.lower, "upper": rate.upper}
    reasons: list[str] = []
    if read == "upper":
        columns["criterion"] = f"upper limit <= {limit!r}" + (f", decided fraction >= {DECIDED_MIN}" * fraction)
        if n == 0:
            reasons.append("no testable replicate")
        if fraction and n > 0 and n / R < DECIDED_MIN:
            reasons.append("decided fraction")
        if n > 0 and not rate.upper <= limit:
            reasons.append("upper limit")
    elif read == "lower":
        columns["criterion"] = f"vetoes if lower limit > {limit!r}"
        if n > 0 and rate.lower > limit:
            reasons.append("veto")
    else:
        raise ValueError(f"read is 'upper' or 'lower', not {read!r}")
    columns |= {"pass": _pass(not reasons), "note": "; ".join(reasons)}
    return Judged(columns, not reasons, tuple(reasons))


def _row(entry: int, clause: str, **fields) -> dict:
    rule, app = ENTRY[entry]
    return {"entry": entry, "rule": rule, "app_key": app, "clause": clause} | fields


def value_text(value) -> str:
    """A value as the tables print it: 'true' or 'false', an integer, or 'meaningful=...;point_null=...'."""
    if isinstance(value, Mapping):
        return ";".join(f"{k}={value_text(v)}" for k, v in value.items())
    return str(value).lower() if isinstance(value, (bool, np.bool_)) else str(value)


def _result(entry: int, rows: list[dict], value, missing: list[str], detail: dict,
            outcome: str = EVALUATED) -> Result:
    """The result of an entry from its rows: the protected value and 'unevaluable' when a row it reads is absent."""
    if missing:
        value, outcome = PROTECTED[entry], UNEVALUABLE
        value = dict(value) if isinstance(value, dict) else value
    table = pd.DataFrame(rows, columns=COLUMNS)
    for c in INTEGERS:
        table[c] = pd.to_numeric(table[c], errors="coerce").round().astype("Int64")
    for c in FLOATS:
        table[c] = pd.to_numeric(table[c], errors="coerce").astype(float)
    for c in TEXT:
        table[c] = table[c].astype(object).where(table[c].notna(), "")
    table["value"], table["outcome"] = value_text(value), outcome
    rule, app = ENTRY[entry]
    return Result(entry, rule, app, value, outcome, table, detail | {"missing": tuple(missing)})


def _share(oks: list) -> str:
    return f"{sum(bool(x) for x in oks)} of {len(oks)} cells pass"


# ----------------------------------------------------------------------------
# Rule 1: the donor minimum (cond.j_min_rule, sim.cond_j_min_size)
# ----------------------------------------------------------------------------


def j_min(switch_rows, limit: float = LIMIT) -> Result:
    """``app.cond_j_min``: J_min = 5 if every rule cell with J = 4 passes, otherwise 8 if every cell with J = 8
    passes, otherwise 12 if every cell with J = 12 passes, otherwise 16 (``cond.j_min_rule``; the order G1 of
    ``sim.switch_register`` entry 1).

    ``switch_rows``: the count rows of the S0 cells (entry 1; other rows are not read), of the M2-O contrast t of
    state 1 on scale O.  The J = 4 rows are stored without the df floor, so their decided fraction is 1; nothing
    here treats them apart.  A cell passes by :func:`judge` (upper limit, a testable replicate, decided fraction).
    The J = 5 and J = 16 check cells are judged by the same criterion and enter no rung.

    ``detail``: ``rungs`` {4, 8, 12: pass}, ``checks`` {5, 16: pass}, ``labels`` (the 'size not verified' labels
    that apply), ``rung_above`` ('pass' or 'fail' when the value is 5 or 8: whether a rung above the value fails;
    'none' otherwise) and ``failed_rungs_above`` (their J).  An absent rung cell makes the rule 'unevaluable'
    (value 16); an absent check cell fails its check.
    """
    found = _index(switch_rows, 1)
    cells: list[dict] = []
    oks: dict[int, list] = {}
    missing: list[str] = []
    for J in RUNGS + D.J_MIN_CHECKS:
        role = "rung" if J in D.J_MIN_RUNGS else "check"
        oks[J] = []
        for cell in D.j_min_cells(J):
            base = _row(1, f"{role} J = {J}", candidate=D.J_MIN_RUNGS.get(J, J), cell_id=cell.cell_id,
                        role=PRINTED_ROLE[role])
            counts = found.get((cell.cell_id, role))
            if counts is None:                          # a rung row: unevaluable; a check row: the check fails
                missing += [cell.cell_id] if role == "rung" else []
                cells.append(base | {"pass": "" if role == "rung" else "fail", "note": ABSENT})
                oks[J].append(False)
                continue
            judged = judge(counts, "upper", limit)
            cells.append(base | _printed(counts) | judged.columns)
            oks[J].append(judged.ok)
    passes = {J: all(v) for J, v in oks.items()}
    value = next((D.J_MIN_RUNGS[J] for J in RUNGS if passes[J]), D.J_MIN_PROTECTED)
    if missing:
        value = D.J_MIN_PROTECTED
    applied = tuple(SIZE_LABELS[J] for J in D.J_MIN_CHECKS if value == J and not passes[J])
    above = [J for J in RUNGS if J > value] if not missing and value in (5, 8) else []
    failed_above = tuple(J for J in above if not passes[J])
    rung_above = "none" if not above else "fail" if failed_above else "pass"
    head = [_row(1, f"rung J = {J}", candidate=D.J_MIN_RUNGS[J], note=_share(oks[J])) | {"pass": _pass(passes[J])}
            for J in RUNGS]
    head.append(_row(1, "no rung passes", candidate=D.J_MIN_PROTECTED, note="the terminal value"))
    head += [_row(1, f"check J = {J}", candidate=J, role="check", note=_share(oks[J])) | {"pass": _pass(passes[J])}
             for J in D.J_MIN_CHECKS]
    head.append(_row(1, "rungs above the value", note=", ".join(f"J = {J}" for J in failed_above))
                | {"pass": "" if rung_above == "none" else rung_above})
    head.append(_row(1, "labels", note="; ".join(applied) or "none"))
    detail = {"rungs": {J: passes[J] for J in RUNGS}, "checks": {J: passes[J] for J in D.J_MIN_CHECKS},
              "labels": applied, "rung_above": rung_above, "failed_rungs_above": failed_above}
    return _result(1, head + cells, value, missing, detail)


# ----------------------------------------------------------------------------
# Rule 2: scale L (cond.l_scale_switch)
# ----------------------------------------------------------------------------


def veto_expected_counts() -> dict[str, float]:
    """The expected L-testable count of each of the 42 veto cells among its first 500 replicates, computed from
    its design at its detection pair by the planning model of ``sagmb.sim.design_thresholds`` (register entry 2:
    about 179, 430 and 489 at J = 8, 12 and 16, at the pooled planning unit L-eligibility for both pairs)."""
    T = design_thresholds
    return {c["cell"]: T.expected_count(T.VETO_REPLICATES, T.l_testable_fraction([c["q"]] * T.N_STATES, c["J"]))
            for c in T.veto_cells()}


def l_scale(switch_rows, expected_counts: Mapping[str, float] | None = None, limit: float = LIMIT) -> Result:
    """``app.cond_l_inferential``: true only if (a) every one of the 24 named cells passes and (b) no veto cell
    vetoes (``cond.l_scale_switch``); otherwise false, the protected value (scale L descriptive).

    ``switch_rows``: the count rows of entry 2, of the M2-L contrast t of state 1 over the L-testable replicates
    (named cells: every replicate; veto cells: the first 500).  A named cell passes by :func:`judge` with the
    decided-fraction clause, a failed fit counting as a rejection.  A veto cell is read when its expected
    L-testable count is at least 50 and then vetoes when its Clopper-Pearson lower limit is > ``limit``, without
    a decided-fraction clause; below 50 it is listed as 'not read (expected count < 50)', does not veto, and its
    counts and limits are still printed.  ``expected_counts`` (cell id -> count) replaces the design values of
    :func:`veto_expected_counts` for the cells it names.

    ``detail``: ``named`` (clause (a) holds), ``veto`` (a veto cell vetoes), ``vetoing`` and ``not_read`` (cell
    ids), and ``failed``, the failed parts among 'upper limit' (a named cell above the bound), 'decided fraction'
    (a named cell with fewer than half of its replicates testable, or none) and 'veto'.
    """
    found = _index(switch_rows, 2)
    expected = veto_expected_counts() | dict(expected_counts or {})
    cells: list[dict] = []
    named: list = []
    reasons: set[str] = set()
    missing: list[str] = []
    for cell, _ in D.rule_rows(D.L_SCALE, "named"):
        base = _row(2, "(a) named cells", cell_id=cell.cell_id, role="named")
        counts = found.get((cell.cell_id, "named"))
        if counts is None:
            missing.append(cell.cell_id)
            cells.append(base | {"note": ABSENT})
            named.append(False)
            continue
        judged = judge(counts, "upper", limit)
        cells.append(base | _printed(counts) | judged.columns)
        named.append(judged.ok)
        reasons |= {"decided fraction" if r == "no testable replicate" else r for r in judged.reasons}
    vetoing: list[str] = []
    not_read: list[str] = []
    veto_cells = [cell for cell, _ in D.rule_rows(D.L_SCALE, "veto")]
    for cell in veto_cells:
        count = expected[cell.cell_id]
        read = count >= VETO_MIN_COUNT
        base = _row(2, "(b) veto cells", cell_id=cell.cell_id, role="veto", expected_count=count)
        counts = found.get((cell.cell_id, "veto"))
        if not read:
            not_read.append(cell.cell_id)
        if counts is None:
            missing += [cell.cell_id] if read else []
            cells.append(base | {"note": ABSENT if read else f"not read (expected count < {VETO_MIN_COUNT})"})
            continue
        judged = judge(counts, "lower", limit, fraction=False)
        if read:
            vetoing += [] if judged.ok else [cell.cell_id]
            cells.append(base | _printed(counts) | judged.columns)
        else:
            cells.append(base | _printed(counts) | judged.columns
                         | {"pass": "", "note": f"not read (expected count < {VETO_MIN_COUNT})"})
    if vetoing:
        reasons.add("veto")
    head = [_row(2, "(a) named cells", note=_share(named)) | {"pass": _pass(all(named))},
            _row(2, "(b) veto cells", note=f"{len(vetoing)} of {len(veto_cells) - len(not_read)} cells read veto; "
                                           f"{len(not_read)} not read (expected count < {VETO_MIN_COUNT})")
            | {"pass": _pass(not vetoing)}]
    detail = {"named": all(named), "veto": bool(vetoing), "vetoing": tuple(vetoing), "not_read": tuple(not_read),
              "failed": tuple(r for r in ("upper limit", "decided fraction", "veto") if r in reasons)}
    return _result(2, head + cells, all(named) and not vetoing, missing, detail)


# ----------------------------------------------------------------------------
# Rule 3: the FDR statements (cond.fdr_claim_rule)
# ----------------------------------------------------------------------------


def stream(family: str, cell: str) -> str:
    """The stream of the rule's own resampling of a truth cell (``cond.fdr_claim_rule``):
    ``switch.cond_fdr_claim.T2.mcboot`` for the meaningful family, ``switch.cond_fdr_claim.point_null_T2.mcboot``
    for the point-null family."""
    return labels.switch_label("cond_fdr_claim", cell if family == "meaningful" else f"point_null_{cell}")


def _status(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """``(untestable, failed)`` of the rows of a companion table by its column ``status`` ('decided',
    'untestable', or a failure reason; ``sagmb.sim.store``).  Without the column every row is decided."""
    if "status" not in frame.columns:
        return np.zeros(len(frame), dtype=bool), np.zeros(len(frame), dtype=bool)
    status = frame["status"].astype(object).to_numpy()
    untestable = status == UNTESTABLE
    return untestable, ~(untestable | (status == DECIDED))


def _replicates(table: pd.DataFrame | None, cell: str, family: str | None = None) -> pd.DataFrame | None:
    """The rows of a cell (and family) in a companion table on the replicates that rule 3 reads, by replicate;
    None when there is none."""
    if table is None or not len(table):
        return None
    keep = table["replicate"].to_numpy() < READ_R[cell]
    if "cell_id" in table.columns:
        keep &= (table["cell_id"].astype(str) == cell).to_numpy()
    if family is not None:
        keep &= (table["family"].astype(str) == family).to_numpy()
    rows = table[keep].sort_values("replicate", kind="stable")
    if rows["replicate"].duplicated().any():
        raise ValueError(f"more than one row per replicate of {cell}" + (f", {family}" if family else ""))
    return rows if len(rows) else None


def mean_fdp(fdp: pd.DataFrame | None, family: str, cell: str, limit: float = LIMIT,
             B: int = summary.B_MCBOOT) -> Judged | None:
    """The realised FDR of a family in a truth cell where not every hypothesis is null: the mean over the decided
    replicates of FDP_r (``sim_cond_s4b_fdp``; a replicate whose analysis failed counts as FDP_r = 1), with the
    replicate-bootstrap 95% percentile interval on :func:`stream`.  The cell passes when the upper limit is <=
    ``limit`` (and at least half of its replicates are decided).  None when the table holds no row of the cell."""
    rows = _replicates(fdp, cell, family)
    if rows is None:
        return None
    untestable, failed = _status(rows)
    values = np.where(failed, 1.0, pd.to_numeric(rows["FDP_r"], errors="coerce").to_numpy(dtype=float))[~untestable]
    R, n = len(rows), len(values)
    label = stream(family, cell)
    lower, upper = summary.bootstrap_interval(values, np.mean, label, B) if n else (math.nan, math.nan)
    reasons = ["no testable replicate"] * (n == 0) + ["decided fraction"] * (0 < n < DECIDED_MIN * R)
    reasons += ["upper limit"] * (n > 0 and not upper <= limit)
    columns = {"decision": "mean FDP", "replicates": f"0-{READ_R[cell] - 1}", "R": R, "n_decided": n,
               "n_untestable": R - n, "n_failed": int(failed.sum()), "n": n, "decided_fraction": n / R,
               "estimate": float(values.mean()) if n else math.nan, "interval": BOOT, "lower": lower, "upper": upper,
               "criterion": f"upper limit <= {limit!r}, decided fraction >= {DECIDED_MIN}",
               "pass": _pass(not reasons), "note": "; ".join(reasons + [f"stream {label}"])}
    return Judged(columns, not reasons, tuple(reasons))


def _clustered(x, m, rows: pd.DataFrame, **columns) -> tuple[intervals.PooledRate, dict]:
    """The Korn-Graubard interval of a rate of the S5 null arm with the profile as the cluster (the named
    exception (1) of ``shared.mc_interval``): events ``x`` and tests ``m`` per replicate, summed within profiles."""
    kg = intervals.korn_graubard(*summary.cluster_sums(x, m, rows["profile"].to_numpy()))
    R, decided = len(rows), int(np.count_nonzero(m))
    nan = math.nan
    columns |= {"replicates": f"0-{READ_R[S5_NULL] - 1}", "R": R, "n_decided": decided, "n_untestable": R - decided,
                "n_tests": kg.n_tests, "decided_fraction": decided / R, "clusters": kg.clusters,
                "n_eff": nan if kg.n_eff is None else kg.n_eff, "interval": KG,
                "design_effect": nan if kg.design_effect is None else kg.design_effect,
                "rate": nan if kg.rate is None else kg.rate, "lower": nan if kg.lower is None else kg.lower,
                "upper": nan if kg.upper is None else kg.upper}
    return kg, columns


def pooled_noncoverage(pooled: pd.DataFrame | None, limit: float = LIMIT) -> Judged | None:
    """Clause (ii) of ``cond.fdr_claim_rule``: the non-coverage of the M2-O contrast interval for its true
    scale-O contrast, pooled over the testable contrasts of the S5 null-arm replicates (x_r of m_r;
    ``sim_cond_s5_pooled``), with the profile-clustered Korn-Graubard interval.  A replicate whose analysis failed
    (a failure reason in ``status``) counts as a non-coverage of each of its m_r contrasts.  The cell passes when
    the upper limit is <= ``limit`` and at least half of its replicates have a testable contrast; without an
    interval it fails.  None without rows."""
    rows = _replicates(pooled, S5_NULL)
    if rows is None:
        return None
    _, failed = _status(rows)
    m = rows["m_r"].to_numpy(dtype=np.int64)
    x = np.where(failed, m, rows["x_r"].to_numpy(dtype=np.int64))
    kg, columns = _clustered(x, m, rows, decision="non-coverage", n_failed=int(m[failed].sum()),
                             n_events=int(x[~failed].sum()))
    reasons = [f"no interval: {kg.reason}"] * (not kg.has_interval)
    reasons += ["decided fraction"] * (columns["decided_fraction"] < DECIDED_MIN)
    reasons += ["upper limit"] * (kg.has_interval and not kg.upper <= limit)
    columns |= {"criterion": f"upper limit <= {limit!r}, decided fraction >= {DECIDED_MIN}",
                "pass": _pass(not reasons), "note": "; ".join(reasons)}
    return Judged(columns, not reasons, tuple(reasons))


def region_veto(pooled: pd.DataFrame | None, limit: float = LIMIT) -> Judged | None:
    """The veto of the point_null member: the non-coverage of the HTZ region for the profile edge's true scale-O
    contrasts, one decision per S5 null-arm replicate, over the HTZ-testable replicates, with the
    profile-clustered Korn-Graubard interval.  It applies when the lower limit is > ``limit``, at every effective
    count and without a decided-fraction clause; without an interval it does not apply.  An HTZ-testable replicate
    whose analysis failed counts as a non-coverage (the stage writes a failed fit as testable).  ``ok`` is False
    when the veto applies; the columns hold the testable replicates, the profiles with one (``clusters``), the
    design effect and the effective count (``n_eff``).  None without rows."""
    rows = _replicates(pooled, S5_NULL)
    if rows is None:
        return None
    _, failed = _status(rows)
    testable = pd.to_numeric(rows["htz_testable"], errors="coerce").to_numpy(dtype=float) == 1
    outside = testable & ((pd.to_numeric(rows["htz_noncoverage"], errors="coerce").to_numpy(dtype=float) == 1)
                          | failed)
    kg, columns = _clustered(outside.astype(np.int64), testable.astype(np.int64), rows,
                             decision="region non-coverage", n_failed=int((testable & failed).sum()),
                             n_events=int((outside & ~failed).sum()))
    vetoes = bool(kg.has_interval and kg.lower > limit)
    columns |= {"criterion": f"vetoes if lower limit > {limit!r}", "pass": _pass(not vetoes),
                "note": "veto" if vetoes else kg.reason and f"no veto: {kg.reason}"}
    return Judged(columns, not vetoes, ("veto",) * vetoes)


def fdr_claim(switch_rows, fdp: pd.DataFrame | None, pooled: pd.DataFrame | None,
              size_labels: Iterable[str], limit: float = LIMIT, B: int = summary.B_MCBOOT) -> Result:
    """``app.cond_fdr_claim``: the members meaningful and point_null, each false (no FDR statement) unless
    licensed (``cond.fdr_claim_rule``).

    ``switch_rows``: the count rows of entry 3 for the cells whose realised FDR is the FWER (T0 and T1 for the
    meaningful family, T0 for the point-null family; role 'named', the family in ``candidate``), read by
    :func:`judge` (a replicate whose analysis failed counts as one with a false call).  ``fdp``: the companion
    table ``sim_cond_s4b_fdp`` (:func:`mean_fdp`: T2 and T3 for the meaningful family, T1, T2 and T3 for the
    point-null family).  ``pooled``: the companion table ``sim_cond_s5_pooled`` (:func:`pooled_noncoverage`,
    clause (ii); :func:`region_veto`).  ``size_labels``: the 'size not verified' labels that rule 1 gives
    (``j_min(...).detail['labels']``); clause (iii) holds when there is none.

    ``detail``: ``clauses`` {member: {'i', 'ii', 'iii' and, for point_null, 'veto': holds}} ('veto': the veto does
    not apply), ``failed`` {member: the clauses that fail}, ``labels`` and ``streams`` (the labels of the rule's
    resamplings).  An absent row of a cell that the rule reads makes it 'unevaluable' (both members false);
    otherwise the outcome is 'restated by sim_cap_01', T2 and T3 being read at the R of that decision row.
    """
    found = _index(switch_rows, 3, candidate=True)
    size_labels = tuple(size_labels)
    cells: list[dict] = []
    missing: list[str] = []
    holds: dict[str, dict] = {family: {} for family in FAMILIES}
    streams: dict[str, str] = {}

    def add(base: dict, judged: Judged | None, printed: dict | None = None) -> bool:
        if judged is None:
            missing.append(" ".join(t for t in (_text(base.get(k)) for k in ("cell_id", "candidate", "decision")) if t))
            cells.append(base | {"note": ABSENT})
            return False
        cells.append(base | (printed or {}) | judged.columns)
        return bool(judged.ok)

    for family in FAMILIES:                             # (i): the S4b truth cells of each family
        oks = []
        for cell in FWER_CELLS[family]:
            base = _row(3, f"(i) {family}", candidate=family, cell_id=cell, role="named", decision="false call")
            counts = found.get((cell, "named", family))
            oks.append(add(base, None if counts is None else judge(counts, "upper", limit),
                           None if counts is None else _printed(counts)))
        for cell in FDP_CELLS[family]:
            base = _row(3, f"(i) {family}", candidate=family, cell_id=cell, role="named", decision="mean FDP")
            oks.append(add(base, mean_fdp(fdp, family, cell, limit, B)))
            streams[f"{family} {cell}"] = stream(family, cell)
        holds[family]["i"] = all(oks)
    two = add(_row(3, "(ii)", cell_id=S5_NULL, role="named", decision="non-coverage"),
              pooled_noncoverage(pooled, limit))
    three = not size_labels
    cells.append(_row(3, "(iii)", note="; ".join(size_labels) or "no 'size not verified' label")
                 | {"pass": _pass(three)})
    no_veto = add(_row(3, "veto", candidate="point_null", cell_id=S5_NULL, role="veto",
                       decision="region non-coverage"), region_veto(pooled, limit))
    for family in FAMILIES:
        holds[family] |= {"ii": two, "iii": three}
    holds["point_null"]["veto"] = no_veto
    value = {family: all(holds[family].values()) for family in FAMILIES}
    failed = {family: tuple(k for k, ok in holds[family].items() if not ok) for family in FAMILIES}
    head = [_row(3, family, candidate=family, note=", ".join(failed[family]) and "fails: " + ", ".join(failed[family]))
            | {"pass": _pass(value[family] and not missing)} for family in FAMILIES]
    detail = {"clauses": holds, "failed": failed, "labels": size_labels, "streams": streams}
    return _result(3, head + cells, value, missing, detail, RESTATED)


# ----------------------------------------------------------------------------
# The three rules in order; files
# ----------------------------------------------------------------------------


def evaluate(tables: Mapping[str, pd.DataFrame], expected_counts: Mapping[str, float] | None = None,
             limit: float = LIMIT) -> dict[int, Result]:
    """The three rules in the order of ``sim.switch_register`` (entries 1, 2, 3), by entry number.

    ``tables``: 'sim_cond_switch_inputs' (the count rows of every entry), 'sim_cond_s4b_fdp' and
    'sim_cond_s5_pooled'; a table that is not given makes the rules that read it 'unevaluable'.  Rule 3 reads the
    labels of rule 1.  ``expected_counts``: see :func:`l_scale`.
    """
    switch = tables.get(SWITCH_INPUTS)
    first = j_min(switch, limit)
    second = l_scale(switch, expected_counts, limit)
    third = fdr_claim(switch, tables.get(S4B_FDP), tables.get(S5_POOLED), first.detail["labels"], limit)
    return {1: first, 2: second, 3: third}


def read_tables(directory) -> dict[str, pd.DataFrame]:
    """The tables that :func:`evaluate` reads, from the CSV files of ``directory`` that exist (the profile id of
    ``sim_cond_s5_pooled`` as text)."""
    out = {}
    for name in (SWITCH_INPUTS, S4B_FDP, S5_POOLED):
        path = Path(directory) / f"{name}.csv"
        if path.exists():
            out[name] = pd.read_csv(path, dtype={"profile": str})
    return out


def write(results: Mapping[int, Result], path) -> pd.DataFrame:
    """Write the rows of the rules, in the order of their entries, as one plain CSV file (columns
    :data:`COLUMNS`: every row holds the value and the outcome of its rule); returns the table written."""
    table = pd.concat([results[k].rows for k in sorted(results)], ignore_index=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    return table
