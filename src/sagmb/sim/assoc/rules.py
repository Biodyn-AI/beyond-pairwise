"""The four switching rules of the C4 simulation study, as functions of the companion table.

The frozen plan fixes six settings of the real-data analysis of component C4 from the simulation results
(``sim.switch_register`` entries 10 to 13), applied in this order, each at the values the earlier ones gave:

10. :func:`reliability_floor`, ``app.assoc_reliability_floor`` in {0.10, 0.15, 0.25, 0.50, 0.80, 'none'}
    (``assoc.reliability_floor_rule``).  Candidate r passes when, over the replicates assessable at r, (i) the
    non-coverage pooled over every unit and the equivalence-claim rate pooled over every rho = 0.2 unit, (ii) the
    non-coverage of the arm-A units of level <= r, (iii) the non-coverage of the arm-F and arm-H units at their
    lowest level >= r (not at 0.80) and (iv) the claim rate of the rho = 0.2 units of level >= max(r, 0.50) each
    have an upper limit <= 0.075, and (v) no unit has a lower limit > 0.075 for its non-coverage or, at rho = 0.2,
    for its claim rate.  The floor is the smallest passing candidate, also when a larger one fails; 'none' when
    none passes.
11. :func:`m_latent`, ``app.assoc_m_pi_min`` in {0.05, 0.10, 0.25, 'none'} and ``app.assoc_m_assessable``
    (``assoc.m_latent_rule``), on the arm-E units that qualify at the floor: a prevalence pi passes when (i) the
    units with prevalence >= pi (non-coverage, and the claim rate of their rho = 0.2 units) and (ii) the units
    with prevalence = pi (non-coverage) have upper limits <= 0.075 and (iii) no unit with prevalence >= pi vetoes;
    the smallest passing pi is chosen.
12. :func:`kappa_se`, ``app.assoc_kappa_se`` and ``app.assoc_kappa_se_m`` (``assoc.kappa_se_rule``): the largest,
    over the units of the maximum, of the 97.5% percentile of ratio = max{SD(u), RMS(v)} over 2,000 resamples of
    the unit's assessable replicates, u = z^ / SE^0 and v = SE^boot / SE^0, rounded up to two decimals.
13. :func:`partial`, ``app.assoc_partial_testable`` (``assoc.partial_rule``), on the arm-B units that qualify at
    the floor: (i) pooled, (ii) the band of the lowest design reliability, (iii) veto.

Input (:class:`Table`).  ``sim_assoc_replicates``: one row per replicate, pair and bootstrapped method of every
cell with the bootstrap, with the columns :data:`REPLICATE_COLUMNS`.  ``rel_x`` and ``rel_y`` are the
split-averaged rel^ that a rule conditions on (the tetrachoric rel^_M as ``rel_y`` in arm E, the residualised
rel^ of P-partial-half); ``covered``, ``eq_claim`` and ``eq_claim_a3`` are 0, 1 or missing; ``status`` is 'ok' or
a failure reason.  The unit sets and pools come from ``sagmb.sim.assoc.design``.

Counting (``sim.switch_rules`` (ii), ``shared.mc_interval``; :func:`assessable`).  A replicate is assessable when
its two rel^ reach the thresholds of the entry (:func:`thresholds`) and ``n_relstar_any`` <= 25; a row whose rel^
is missing is not assessable, and a row without the count is assessable only when its status is not 'ok' (a
bootstrap run that failed), so that the failure is read.  n = the assessable replicates; an assessable replicate
whose status is not 'ok' is a failure and an event of every rate (x = n_events + n_failed), and the rate without
failures is printed next to it.  An assessable 'ok' row without a decision value (an interval that could not be
formed) is counted as an event and listed (``detail['undecided']``).  The decided-fraction clause does not apply
to these entries; a unit without an assessable replicate contributes nothing and does not veto.

Limits (:func:`judge`).  A pool without arm-H units: Clopper-Pearson on the pooled counts.  A pool with arm-H
units: Korn-Graubard, an arm-H replicate being one cluster (x_r events among its m_r assessable pairs) and every
other replicate a cluster of size 1 (the array form ``sagmb.sim.intervals.kg_limits`` of
``intervals.korn_graubard``).  A pool with no assessable replicate has upper limit 1 and fails; a Korn-Graubard
pool without an interval (fewer than 2 clusters) never licenses and prints no limit.  The veto reads each unit by
its own Clopper-Pearson limits, with no count filter.  A unit whose non-coverage upper limit is below 0.025 is
marked 'conservative'.

Operating characteristics at the realised assessable counts (:func:`event_draws`).  For entry 10: P(each candidate
passes) and the law of the floor when every unit has non-coverage 0.05 and every rho = 0.2 unit of level >= 0.50
an equivalence-claim rate of 0.05 (0 below that level: the nominal case of the register).  One generator from the
stream ``switch.assoc_reliability_floor.oc.mcboot`` draws 2,000 sets of events in blocks of at most 500 draws;
within a block of d draws, for each unit in the order of ``design.floor_units()``: ``random((d, n)) < 0.05`` for
the non-coverage of its n replicates assessable at the candidate 0.10 (in replicate order), then, where the unit
has a positive claim rate, ``random((d, n)) < 0.05`` for its claims.  The two pairs of an arm-H replicate are
independent, and the event of a replicate serves every candidate at which it is assessable.  The criteria
function of the rule (:func:`judge`) is applied to each draw.  Entries 11 and 13 do the same on the streams
``switch.assoc_m_pi_min.oc.mcboot`` and ``switch.assoc_partial_testable.oc.mcboot`` over their units at the floor,
with a claim rate of 0.05 in every rho = 0.2 unit.

Entry 12 (:func:`kappa_se`).  Cells: the rho = 0 boot cells with min(rel) >= the floor, for P in arms A, F, G and
H (each pair) and for P-latent in arm E with pi >= ``app.assoc_m_pi_min``.  Values: the replicates assessable at
the floor (as in entry 10, for P-latent as in entry 11) with status 'ok'.  The design-expected count E_c of a
cell comes from ``sagmb.sim.c4_model.expected_count`` at the sizes of the structures as built
(:func:`expected_count`).  Units (:func:`kappa_units`): every cell whose E_c, rounded half up to six decimals, is
>= 50, and, at each design level with a cell below 50, the level pool of every cell of that level when the sum of
their E_c, rounded once, is >= 50.  Resampling (:func:`kappa_limit`): one generator per unit from
``switch.assoc_kappa_se.<unit>.mcboot``; for each cell of the unit in the order of the design, one call
``integers(0, k, size=(B, k))`` over its k replicates with a value, so that a pool is stratified by cell and the
two pairs of an arm-H replicate are drawn together; SD with the divisor n - 1; the 97.5% percentile by numpy's
default linear rule.  A unit with fewer than 2 values does not enter.  Every cell and every level pool is printed
with E_c, its realised count, ratio and limit, entering or not.  The realised TOST power of every bootstrapped
method of every rho = 0 boot cell (P, and P-partial-half too in arm B; the rate of ``eq_claim_a3`` over the
replicates assessable at the floor, n = those replicates, a failure counted as no claim) is printed next to the
projected one: the mean over the cell's assessable 'ok' replicates of
``sagmb.assoc.gate.tost_power(kappa x SE^0)``, each replicate with its own SE^0.

Unevaluable entries.  An app key keeps its protected value with the outcome 'unevaluable' when a unit or cell
that it reads has no row in the table (an incomplete run); the rows that could be computed keep their counts.
A later entry is evaluated at the value written by the earlier one ('none' gives 'none' and false); when that
value is the protected value of an unevaluable entry, the later app key is 'unevaluable' too, with its own
protected value (:func:`evaluate`).

:func:`evaluate` applies the rules in order; :func:`write` writes ``sim_assoc_switch_outcomes.csv``
(:data:`COLUMNS`), every row with the value, the outcome and the reason of its app key; :func:`switch_inputs` is
the integer-count table ``sim_assoc_switch_inputs.csv``.  For the tables: :func:`expected_count` and
:func:`claim_band`.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``): ``assoc.reliability_floor_rule``, ``assoc.m_latent_rule``,
``assoc.kappa_se_rule``, ``assoc.partial_rule``; ``sim.switch_register`` (entries 10 to 13, input and companion
tables, outputs); ``sim.switch_rules`` (ii), (iii) and (v); ``shared.mc_interval``; ``sim.assoc_metrics`` (the
companion table and the switch-input table); ``sim.streams`` (the ``switch.*`` family); ``assoc.gate`` (the
projected power).

Not in this module: content hashes, decision-log rows, the comparison of R with the register, the figures of the
register's operating characteristics at other counts.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.assoc import gate
from sagmb.sim import c4_model, intervals, labels
from sagmb.sim.assoc import design as D

# tables read and written
REPLICATES, STRUCTURE = "sim_assoc_replicates", "sim_assoc_structure"
SWITCH_INPUTS, OUTCOMES = "sim_assoc_switch_inputs", "sim_assoc_switch_outcomes"
REPLICATE_COLUMNS = ("cell_id", "pair", "method", "replicate", "status", "rel_x", "rel_y", "n_relstar_any", "covered",
                     "eq_claim", "eq_claim_a3", "z_hat", "se_boot", "se_0")
INPUT_COLUMNS = ["entry", "cell_id", "pair", "method", "candidate", "decision", "R", "n_decided", "n_untestable",
                 "n_failed", "n_events"]

BOUND = 0.075                       # an upper limit <= 0.075 licenses, a lower limit > 0.075 vetoes
CONSERVATIVE = 0.025                # a non-coverage upper limit below it: 'conservative'
ALPHA = 0.05                        # nominal non-coverage and nominal false-claim rate
MAX_EXCLUDED = 25                   # assessable: n_relstar_any <= 25 of the B = 500
X_MIN_M, M_MIN = 0.25, 0.50         # entry 11: rel^_X >= max(floor, 0.25), tetrachoric rel^_M >= max(floor, 0.50)
X_MIN_B = 0.25                      # entry 13: both residualised rel^ >= max(floor, 0.25)
E_C_MIN = 50                        # entry 12: a cell enters alone at E_c >= 50 ...
E_C_RESOLUTION = "0.000001"         # ... after rounding half up to six decimals
KAPPA_Q = 0.975                     # the percentile of entry 12
B_SWITCH = 2000                     # resamples and draws of a switching rule (sim.streams)
OC_BLOCK = 500                      # draws per block of an operating characteristic (part of the draw order)
OK = "ok"
NONE = "none"

FLOOR, PI_MIN, M_ASSESSABLE = "app.assoc_reliability_floor", "app.assoc_m_pi_min", "app.assoc_m_assessable"
KAPPA, KAPPA_M, PARTIAL = "app.assoc_kappa_se", "app.assoc_kappa_se_m", "app.assoc_partial_testable"
ENTRY = {10: ("assoc.reliability_floor_rule", (FLOOR,)), 11: ("assoc.m_latent_rule", (PI_MIN, M_ASSESSABLE)),
         12: ("assoc.kappa_se_rule", (KAPPA, KAPPA_M)), 13: ("assoc.partial_rule", (PARTIAL,))}
PROTECTED = {FLOOR: NONE, PI_MIN: NONE, M_ASSESSABLE: False, KAPPA: NONE, KAPPA_M: NONE, PARTIAL: False}
M_OC_MCBOOT = labels.switch_label("assoc_m_pi_min", "oc")               # the draws of entry 11
PARTIAL_OC_MCBOOT = labels.switch_label("assoc_partial_testable", "oc")  # the draws of entry 13

EVALUATED, UNEVALUABLE = "evaluated", "unevaluable"
PASS, FAIL = "pass", "fail"
NAMED, VETO = "named", "veto"
ABSENT = "no row in the table"
CP, KG = "Clopper-Pearson", "Korn-Graubard, replicate clusters"
BOOT = "replicate bootstrap, 97.5% percentile"
DECISION = {D.NONCOVERAGE: "non-coverage", D.EQ_CLAIM: "equivalence claim"}
RATIO = "ratio = max{SD(u), RMS(v)}"
POWER = "equivalence claim at Delta = 0.2, TOST at level alpha/3"
C_ENTRY, C_CANDIDATE, C_OC = "entry", "candidate", "operating characteristic"
C_CELL, C_POOL, C_POWER = "cell", "level pool", "TOST power"

COLUMNS = ["entry", "rule", "app_key", "clause", "candidate", "cell_id", "role", "method", "decision", "R",
           "n_decided", "n_untestable", "n_failed", "n_events", "x", "n", "rate", "rate_without_failures", "estimate",
           "interval", "lower", "upper", "n_eff", "design_effect", "expected_count", "criterion", "pass", "status",
           "note", "operating_characteristic", "value", "outcome", "reason"]
INTEGERS = ("entry", "R", "n_decided", "n_untestable", "n_failed", "n_events", "x", "n")
FLOATS = ("rate", "rate_without_failures", "estimate", "lower", "upper", "n_eff", "design_effect", "expected_count",
          "operating_characteristic")
TEXT = ("clause", "candidate", "cell_id", "role", "method", "decision", "interval", "criterion", "pass", "status",
        "note")


@dataclass(frozen=True, eq=False)
class Result:
    """The outcome of one rule.

    ``values``: app key -> value (the floor or a prevalence as a float, a factor as a float with two decimals,
    'none', True or False); ``value`` is that of the first app key, ``app_key``.  ``outcomes``: app key ->
    (outcome, reason), 'evaluated' or 'unevaluable' (the value is then the protected one); ``outcome`` and
    ``reason`` are those of the first app key.  ``rows``: the rows read and the clauses, with the columns
    :data:`COLUMNS`.  ``detail``: counts, limits and clause results by name (see each rule).  ``oc``: the
    operating-characteristic figures by name, at the assessable counts as run.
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
    values: dict = field(default_factory=dict)
    outcomes: dict = field(default_factory=dict)

    @property
    def evaluated(self) -> bool:
        return self.outcome == EVALUATED


# ----------------------------------------------------------------------------
# The companion table by unit
# ----------------------------------------------------------------------------


class Rows(NamedTuple):
    """The rows of one unit (cell, pair, method), sorted by replicate.  The two pairs of an arm-H cell share one
    replicate index (``replicate``); ``present`` marks the replicates for which the pair has a row."""
    replicate: np.ndarray               # int (L,)
    present: np.ndarray                 # bool (L,)
    ok: np.ndarray                      # bool: status 'ok'
    rel_x: np.ndarray
    rel_y: np.ndarray
    n_any: np.ndarray                   # n_relstar_any (NaN when missing)
    covered: np.ndarray                 # 1, 0 or NaN
    eq: np.ndarray                      # eq_claim
    eq_a3: np.ndarray                   # eq_claim_a3
    z: np.ndarray                       # z_hat
    se_boot: np.ndarray
    se_0: np.ndarray

    @property
    def R(self) -> int:
        """Replicates with a row."""
        return int(self.present.sum())


_FLOAT_FIELDS = (("rel_x", "rel_x"), ("rel_y", "rel_y"), ("n_any", "n_relstar_any"), ("covered", "covered"),
                 ("eq", "eq_claim"), ("eq_a3", "eq_claim_a3"), ("z", "z_hat"), ("se_boot", "se_boot"),
                 ("se_0", "se_0"))


def _number(column) -> np.ndarray:
    """A column as floats, NaN where a value is missing; a flag written as text ('True', 'False') reads 1 or 0."""
    c = pd.Series(column)
    if c.dtype == object:
        text = c.astype(str).str.lower()
        c = c.where(~text.isin(("true", "false")), (text == "true").astype(float))
    return pd.to_numeric(c, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _blank(replicate: np.ndarray) -> Rows:
    n = replicate.size
    nan = np.full(n, np.nan)
    return Rows(replicate, np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), *(nan.copy() for _ in _FLOAT_FIELDS))


class Table:
    """The companion table ``sim_assoc_replicates`` by unit.

    ``rows(cell_id, pair, method)`` gives the :class:`Rows` of a unit (no replicate when the unit is absent).  A
    unit listed twice at one replicate is an error."""

    def __init__(self, frame: pd.DataFrame):
        lacking = [c for c in REPLICATE_COLUMNS if c not in frame.columns]
        if lacking:
            raise ValueError(f"{REPLICATES} lacks the columns {lacking}")
        cell = frame["cell_id"].astype(str).to_numpy()
        pair = frame["pair"].astype(object).where(frame["pair"].notna(), "").astype(str).to_numpy()
        method = frame["method"].astype(str).to_numpy()
        rep = _number(frame["replicate"])
        if not np.all(np.isfinite(rep)) or np.any(rep != np.round(rep)) or np.any(rep < 0):
            raise ValueError(f"{REPLICATES}: replicate holds a value that is not an index")
        rep = rep.astype(np.int64)
        ok = (frame["status"].astype(str) == OK).to_numpy()
        values = {name: _number(frame[column]) for name, column in _FLOAT_FIELDS}
        keys = pd.DataFrame({"cell": cell, "method": method, "pair": pair})
        self._units: dict[tuple[str, str, str], Rows] = {}
        self._index: dict[tuple[str, str], np.ndarray] = {}
        for (c, m), group in keys.groupby(["cell", "method"], sort=False):
            index = np.unique(rep[group.index.to_numpy()])
            self._index[(c, m)] = index
            for p, sub in group.groupby("pair", sort=False):
                i = sub.index.to_numpy()
                at = np.searchsorted(index, rep[i])
                if np.unique(at).size != at.size:
                    raise ValueError(f"{REPLICATES}: {D.unit_id(c, p)} ({m}) has more than one row at a replicate")
                rows = _blank(index)
                rows.present[at] = True
                rows.ok[at] = ok[i]
                for name, _ in _FLOAT_FIELDS:
                    getattr(rows, name)[at] = values[name][i]
                self._units[(c, p, m)] = rows

    def has(self, cell_id: str, pair: str, method: str) -> bool:
        return (cell_id, pair, method) in self._units

    def rows(self, cell_id: str, pair: str, method: str) -> Rows:
        found = self._units.get((cell_id, pair, method))
        if found is None:               # absent: aligned with the other pair of its cell, if that one has rows
            found = _blank(self._index.get((cell_id, method), np.zeros(0, dtype=np.int64)))
        return found

    def of(self, unit: D.Unit) -> Rows:
        return self.rows(unit.cell.cell_id, unit.pair, unit.method)

    def holds(self, unit: D.Unit) -> bool:
        return self.has(unit.cell.cell_id, unit.pair, unit.method)


def as_table(replicates) -> Table:
    """A :class:`Table` from the companion table as a DataFrame (or the table itself)."""
    return replicates if isinstance(replicates, Table) else Table(pd.DataFrame(replicates))


# ----------------------------------------------------------------------------
# Values, floors and assessability
# ----------------------------------------------------------------------------


def is_none(value) -> bool:
    """True for the value 'none' (the string, or None)."""
    return value is None or (isinstance(value, str) and value == NONE)


def floor_of(value) -> float | None:
    """A floor as one of the candidates of entry 10, None for 'none'; from a number, 'none' or the
    :class:`Result` of entry 10."""
    v = value.value if isinstance(value, Result) else value
    if is_none(v):
        return None
    for candidate in D.FLOOR_CANDIDATES:
        if abs(float(v) - candidate) < 1e-9:
            return candidate
    raise ValueError(f"a floor is one of {D.FLOOR_CANDIDATES} or 'none', not {v!r}")


def two(value) -> str:
    """A candidate or a factor with two decimals ('0.10', '1.07')."""
    return f"{float(value):.2f}"


def value_text(value) -> str:
    """A value as the outcomes table prints it: 'none', 'True' or 'False', or a number with two decimals."""
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    return two(value)


def round_up(value: float, decimals: int = 2) -> float:
    """``value`` rounded up to ``decimals`` decimals, from its shortest decimal form (1.2301 gives 1.24, 1.23
    stays)."""
    return float(Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_CEILING))


def thresholds(entry: int, floor, method: str = "P") -> tuple[float, float] | None:
    """The thresholds (for rel^_X, for rel^_Y) of an assessable replicate: entry 10 at candidate r: (r, r);
    entry 11: (max(floor, 0.25), max(floor, 0.50)); entry 13: max(floor, 0.25) for both residualised rel^; entry
    12: those of entry 10 at the floor, and of entry 11 for a P-latent row.  None for the floor 'none'."""
    f = floor_of(floor)
    if f is None:
        return None
    if entry == 12:
        entry = 11 if method == "P-latent" else 10
    if entry == 10:
        return f, f
    if entry == 11:
        return max(f, X_MIN_M), max(f, M_MIN)
    if entry == 13:
        return max(f, X_MIN_B), max(f, X_MIN_B)
    raise ValueError(f"not an entry of the C4 rules: {entry!r}")


def _flags(rel_x, rel_y, n_any, ok, limits: tuple[float, float]) -> np.ndarray:
    """Both rel^ reach their thresholds and the exclusion count is at most 25; a row whose status is not 'ok' and
    whose count is missing (a bootstrap run that failed) meets the count condition, so that its failure is read."""
    with np.errstate(invalid="ignore"):
        counted = (n_any <= MAX_EXCLUDED) | (~ok & np.isnan(n_any))
        return (rel_x >= limits[0]) & (rel_y >= limits[1]) & counted


def _assessable(rows: Rows, limits: tuple[float, float] | None) -> np.ndarray:
    if limits is None:
        return np.zeros(rows.present.size, dtype=bool)
    return rows.present & _flags(rows.rel_x, rows.rel_y, rows.n_any, rows.ok, limits)


def assessable(rows: pd.DataFrame, entry: int, floor) -> np.ndarray:
    """bool, one value per row of a companion table: the replicate is assessable under the conditions of an entry
    at a candidate (entry 10) or at the floor (entries 11, 12 and 13): ``rel_x`` and ``rel_y`` reach
    :func:`thresholds` and ``n_relstar_any`` <= 25.  A row with a missing rel^ is not assessable, nor is an 'ok'
    row with a missing count; a row whose ``status`` is not 'ok' and whose count is missing (a bootstrap run that
    failed) is assessable when its rel^ reach the thresholds, and is then a failure of every rate.  No row is
    assessable at the floor 'none'.  Entry 12 reads the ``method`` column (the thresholds of entry 11 for a
    P-latent row, of entry 10 otherwise)."""
    rel_x, rel_y, n_any = (_number(rows[c]) for c in ("rel_x", "rel_y", "n_relstar_any"))
    ok = (rows["status"].astype(str) == OK).to_numpy()
    methods = rows["method"].astype(str).to_numpy() if entry == 12 else np.full(len(rows), "P")
    out = np.zeros(len(rows), dtype=bool)
    for method in np.unique(methods):
        limits = thresholds(entry, floor, method)
        if limits is not None:
            out |= (methods == method) & _flags(rel_x, rel_y, n_any, ok, limits)
    return out


# ----------------------------------------------------------------------------
# The criteria of a candidate: pools and vetoes
# ----------------------------------------------------------------------------


@dataclass(eq=False)
class State:
    """One unit at one candidate.  ``a``: bool (L,), the assessable replicates; ``failed``: bool (L,), those
    whose status is not 'ok'; ``events[decision]``: bool (draws, L), True where the replicate is an event of the
    decision (a failure and a missing decision included; read only where ``a`` holds).  The realised table has
    one draw."""
    unit: D.Unit
    R: int
    a: np.ndarray
    failed: np.ndarray
    events: dict[str, np.ndarray]

    def __post_init__(self):
        self.n = int(self.a.sum())
        self.n_failed = int(self.failed.sum())
        self.x = {d: (e & self.a).sum(axis=1) for d, e in self.events.items()}


def realised(unit: D.Unit, rows: Rows, limits: tuple[float, float] | None) -> State:
    """The state of a unit from its rows of the table, at thresholds ``limits``."""
    a = _assessable(rows, limits)
    events = {D.NONCOVERAGE: ~(rows.ok & (rows.covered == 1))[None, :],
              D.EQ_CLAIM: ~(rows.ok & (rows.eq == 0))[None, :]}
    return State(unit, rows.R, a, a & ~rows.ok, events)


class Pooled(NamedTuple):
    """A pooled criterion: N assessable replicates, x events per draw, its limits (NaN without an interval; the
    upper limit is 1 at N = 0) and whether it licenses."""
    pool: D.Pool
    n: int
    x: np.ndarray
    clusters: int
    lower: np.ndarray
    upper: np.ndarray
    n_eff: np.ndarray
    passes: np.ndarray


class Vetoed(NamedTuple):
    """One unit of a veto: its counts, Clopper-Pearson limits (NaN at n = 0) and whether it vetoes."""
    pool: D.Pool
    unit: D.Unit
    n: int
    x: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    vetoes: np.ndarray


class Judged(NamedTuple):
    pooled: tuple[Pooled, ...]
    vetoed: tuple[Vetoed, ...]
    passes: np.ndarray                  # bool (draws,): every pool licenses and no unit vetoes


def _pooled(pool: D.Pool, states: Mapping[str, State]) -> Pooled:
    decision = pool.decision
    members = [states[u.unit_id] for u in pool.units]
    draws = members[0].x[decision].shape[0]
    kg = pool.has_arm_h
    single = [s for s in members if s.unit.arm != "H"] if kg else members
    n_s = sum(s.n for s in single)
    x_s = sum((s.x[decision] for s in single), start=np.zeros(draws, dtype=np.int64))
    nan = np.full(draws, np.nan)
    if not kg:
        if n_s == 0:
            return Pooled(pool, 0, x_s, 0, nan, np.ones(draws), nan, np.zeros(draws, dtype=bool))
        lower, upper = intervals.clopper_pearson(x_s, n_s)
        return Pooled(pool, n_s, x_s, n_s, lower, upper, nan, upper <= BOUND)
    cells: dict[str, list[State]] = {}
    for s in members:
        if s.unit.arm == "H":
            cells.setdefault(s.unit.cell.cell_id, []).append(s)
    n, x, clusters, parts = n_s, x_s.copy(), n_s, []
    for group in cells.values():        # an arm-H replicate: one cluster of its assessable pairs
        m = sum(s.a.astype(np.int64) for s in group)
        e = sum((s.events[decision] & s.a).astype(np.int64) for s in group)
        keep = m >= 1
        n, x, clusters = n + int(m.sum()), x + e.sum(axis=1), clusters + int(keep.sum())
        parts.append((m[keep], e[:, keep]))
    if n == 0:
        return Pooled(pool, 0, x, 0, nan, np.ones(draws), nan, np.zeros(draws, dtype=bool))
    p = x / n
    ss = x_s * (1.0 - p) ** 2 + (n_s - x_s) * p ** 2
    for m, e in parts:
        ss = ss + ((e - p[:, None] * m[None, :]) ** 2).sum(axis=1)
    lower, upper, n_eff = (np.atleast_1d(v) for v in intervals.kg_limits(n, x, clusters, ss))
    with np.errstate(invalid="ignore"):
        return Pooled(pool, n, x, clusters, lower, upper, n_eff, upper <= BOUND)


def _vetoed(pool: D.Pool, states: Mapping[str, State]) -> list[Vetoed]:
    out = []
    for u in pool.units:
        s = states[u.unit_id]
        x = s.x[pool.decision]
        if s.n == 0:
            nan = np.full(x.shape, np.nan)
            out.append(Vetoed(pool, u, 0, x, nan, nan, np.zeros(x.shape, dtype=bool)))
        else:
            lower, upper = intervals.clopper_pearson(x, s.n)
            out.append(Vetoed(pool, u, s.n, x, lower, upper, lower > BOUND))
    return out


def judge(pools: Sequence[D.Pool], states: Mapping[str, State]) -> Judged:
    """The criteria of one candidate on the states of its units (unit id -> :class:`State`), for every draw of
    the states at once: a pooled criterion licenses when its upper limit is <= 0.075 (Clopper-Pearson, or
    Korn-Graubard with the arm-H replicate as the cluster where the pool holds arm-H units; never without an
    interval), a unit vetoes when its Clopper-Pearson lower limit is > 0.075, and the candidate passes when
    every pooled criterion licenses and no unit vetoes."""
    pooled = tuple(_pooled(p, states) for p in pools if not p.veto)
    vetoed = tuple(v for p in pools if p.veto for v in _vetoed(p, states))
    draws = next(iter(states.values())).x[D.NONCOVERAGE].shape[0]
    passes = np.ones(draws, dtype=bool)
    for z in pooled:
        passes &= z.passes
    for v in vetoed:
        passes &= ~v.vetoes
    return Judged(pooled, vetoed, passes)


def event_draws(units: Sequence[D.Unit], base: Mapping[str, np.ndarray], rates: Mapping[str, tuple], label: str,
                B: int = B_SWITCH) -> Iterator[dict[str, dict[str, np.ndarray]]]:
    """Blocks of drawn events for an operating characteristic at the realised assessable counts.

    ``base[unit id]``: bool (L,), the replicates of the unit that are assessable at the lowest threshold read;
    ``rates[unit id]`` = (non-coverage rate, claim rate or None).  One generator ``common.rng(label)``; blocks of
    at most :data:`OC_BLOCK` draws; in a block of d draws, for each unit in the order given, ``random((d, n)) <
    rate`` over its n base replicates for the non-coverage, then for the claim where its rate is positive.  Each
    block maps unit id -> decision -> bool (d, L)."""
    rng = common.rng(label)
    for start in range(0, int(B), OC_BLOCK):
        d = min(OC_BLOCK, int(B) - start)
        block = {}
        for u in units:
            a = base[u.unit_id]
            n = int(a.sum())
            events = {}
            for decision, rate in zip((D.NONCOVERAGE, D.EQ_CLAIM), rates[u.unit_id]):
                full = np.zeros((d, a.size), dtype=bool)
                if rate and n:
                    full[:, a] = rng.random((d, n)) < rate
                events[decision] = full
            block[u.unit_id] = events
        yield block


def _drawn(units: Sequence[D.Unit], table: Table, masks: Mapping[str, np.ndarray], block: Mapping) -> dict[str, State]:
    return {u.unit_id: State(u, table.of(u).R, masks[u.unit_id], np.zeros_like(masks[u.unit_id]), block[u.unit_id])
            for u in units}


# ----------------------------------------------------------------------------
# Rows of the outcomes table
# ----------------------------------------------------------------------------


def _pass(ok: bool | None) -> str:
    return "" if ok is None else PASS if ok else FAIL


def _row(entry: int, app_key: str, clause: str, **fields) -> dict:
    return {"entry": entry, "rule": ENTRY[entry][0], "app_key": app_key, "clause": clause} | fields


def _counts(R: int, n: int, failed: int, x: int) -> dict:
    nan = math.nan
    return {"R": R, "n_decided": n, "n_untestable": R - n, "n_failed": failed, "n_events": x - failed, "x": x, "n": n,
            "rate": x / n if n else nan, "rate_without_failures": (x - failed) / (n - failed) if n > failed else nan}


class PoolRead(NamedTuple):
    """A pooled criterion as run: the columns of its row and its pass."""
    criterion: str
    decision: str
    units: tuple[str, ...]
    columns: dict
    passes: bool

    @property
    def n(self) -> int:
        return self.columns["n"]

    @property
    def x(self) -> int:
        return self.columns["x"]

    @property
    def upper(self) -> float:
        return self.columns["upper"]


def _pool_read(z: Pooled, states: Mapping[str, State]) -> PoolRead:
    members = [states[u.unit_id] for u in z.pool.units]
    kg = z.pool.has_arm_h
    n_eff = float(z.n_eff[0])
    columns = _counts(sum(s.R for s in members), z.n, sum(s.n_failed for s in members), int(z.x[0]))
    notes = [f"{len(members)} units"]
    if kg:
        notes.append(f"{z.clusters} clusters")
    if z.n == 0:
        notes.append("no assessable replicate: upper limit 1")
    elif not np.isfinite(z.upper[0]):
        notes.append("no interval (fewer than 2 clusters): does not license")
    columns |= {"interval": KG if kg else CP, "lower": float(z.lower[0]), "upper": float(z.upper[0]), "n_eff": n_eff,
                "design_effect": z.n / n_eff if np.isfinite(n_eff) and n_eff > 0 else math.nan,
                "note": "; ".join(notes)}
    return PoolRead(z.pool.criterion, z.pool.decision, tuple(u.unit_id for u in z.pool.units), columns,
                    bool(z.passes[0]))


def _candidate_rows(entry: int, app_key: str, candidate: str, judged: Judged, states: Mapping[str, State]
                    ) -> tuple[list[dict], dict, list[str]]:
    """The rows of the pooled criteria and of the veto of one candidate; the :class:`PoolRead` by (criterion,
    decision); the ids of the vetoing units."""
    rows, reads, vetoing = [], {}, []
    for z in judged.pooled:
        read = _pool_read(z, states)
        reads[z.pool.key] = read
        rows.append(_row(entry, app_key, f"({z.pool.criterion})", candidate=candidate, cell_id=f"pool={z.pool.name}",
                         role=NAMED, method=z.pool.units[0].method, decision=DECISION[z.pool.decision],
                         criterion=f"upper limit <= {BOUND!r}", **{"pass": _pass(read.passes)}, **read.columns))
    for v in judged.vetoed:
        s = states[v.unit.unit_id]
        veto = bool(v.vetoes[0])
        upper = float(v.upper[0])
        if veto:
            vetoing.append(f"{v.unit.unit_id} ({DECISION[v.pool.decision]})")
        note = "veto" if veto else "" if s.n else "no assessable replicate: contributes nothing, does not veto"
        if not s.R:
            note = ABSENT
        rows.append(_row(entry, app_key, f"({v.pool.criterion})", candidate=candidate, cell_id=v.unit.unit_id,
                         role=VETO, method=v.unit.method, decision=DECISION[v.pool.decision], interval=CP,
                         lower=float(v.lower[0]), upper=upper, criterion=f"vetoes if lower limit > {BOUND!r}",
                         status="conservative" if v.pool.decision == D.NONCOVERAGE and upper < CONSERVATIVE else "",
                         note=note, **{"pass": _pass(not veto)}, **_counts(s.R, s.n, s.n_failed, int(v.x[0]))))
    return rows, reads, vetoing


def _failing(judged: Judged, vetoing: Sequence[str], veto_clause: str) -> str:
    """What a candidate fails, for the note of its row."""
    failed = list(dict.fromkeys(f"({z.pool.criterion})" for z in judged.pooled if not z.passes[0]))
    if vetoing:
        failed.append(f"({veto_clause}): " + ", ".join(vetoing))
    return "every criterion holds" if not failed else "fails " + "; ".join(failed)


def _undecided(table: Table, states: Mapping[str, State], decisions: Mapping[str, Sequence[str]]) -> list[tuple]:
    """(unit id, decision, replicate) of the assessable 'ok' rows without a value of a decision the unit is read
    for: counted as events."""
    out = []
    for uid, s in states.items():
        rows = table.of(s.unit)
        for decision in decisions[uid]:
            value = rows.covered if decision == D.NONCOVERAGE else rows.eq
            for r in rows.replicate[s.a & rows.ok & np.isnan(value)]:
                out.append((uid, DECISION[decision], int(r)))
    return out


def _decisions(units: Sequence[D.Unit]) -> dict[str, tuple[str, ...]]:
    return {u.unit_id: (D.NONCOVERAGE, D.EQ_CLAIM) if u.claim else (D.NONCOVERAGE,) for u in units}


def _short(table: Table, units: Sequence[D.Unit]) -> dict[str, tuple[int, int]]:
    """unit id -> (replicates in the table, R of the design) where the first is below the second."""
    return {u.unit_id: (table.of(u).R, u.R) for u in units if 0 < table.of(u).R < u.R}


def _oc_rows(entry: int, app_key: str, figures: Mapping[str, Mapping], label: str, B: int, nominal: str) -> list[dict]:
    return [_row(entry, app_key, C_OC, candidate=candidate, decision=name, operating_characteristic=p, n=B,
                 criterion=f"{nominal}; {B} draws of the events at the assessable counts as run",
                 note=f"stream {label}")
            for name, by_candidate in figures.items() for candidate, p in by_candidate.items()]


def _table(rows: list[dict], values: Mapping, outcomes: Mapping) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=COLUMNS[:-3])
    for c in INTEGERS:
        table[c] = pd.to_numeric(table[c], errors="coerce").round().astype("Int64")
    for c in FLOATS:
        table[c] = pd.to_numeric(table[c], errors="coerce").astype(float)
    for c in TEXT:
        table[c] = table[c].astype(object).where(table[c].notna(), "")
    return _marked(table, values, outcomes)


def _marked(table: pd.DataFrame, values: Mapping, outcomes: Mapping) -> pd.DataFrame:
    """The columns value, outcome and reason of every row from its app key; the status 'unevaluable' on the entry
    and candidate rows of an unevaluable app key."""
    keys = table["app_key"].to_numpy()
    table["value"] = [value_text(values[k]) for k in keys]
    table["outcome"] = [outcomes[k][0] for k in keys]
    table["reason"] = [outcomes[k][1] for k in keys]
    unevaluable = (table["outcome"] == UNEVALUABLE) & table["clause"].isin((C_ENTRY, C_CANDIDATE))
    table.loc[unevaluable, "status"] = UNEVALUABLE
    return table


def _result(entry: int, rows: list[dict], values: dict, reasons: Mapping[str, Sequence[str]], detail: dict,
            oc: dict | None = None) -> Result:
    """The result of an entry from its rows: an app key with reasons takes its protected value and reads
    'unevaluable'."""
    rule, keys = ENTRY[entry]
    values, outcomes = dict(values), {}
    for key in keys:
        why = list(reasons.get(key, ()))
        if why:
            values[key] = PROTECTED[key]
        outcomes[key] = (UNEVALUABLE if why else EVALUATED, "; ".join(why))
    first = keys[0]
    missing = tuple(dict.fromkeys(w for k in keys for w in reasons.get(k, ())))
    return Result(entry, rule, first, values[first], PROTECTED[first], outcomes[first][0], outcomes[first][1],
                  _table(rows, values, outcomes), detail | {"missing": missing}, dict(oc or {}), values, outcomes)


def _absent(table: Table, units: Sequence[D.Unit]) -> list[str]:
    return [f"{u.unit_id} ({u.method}): {ABSENT}" for u in units if not table.holds(u)]


# ----------------------------------------------------------------------------
# Entry 10: the reliability floor (assoc.reliability_floor_rule)
# ----------------------------------------------------------------------------


def floor_states(table: Table, r: float) -> dict[str, State]:
    """The states of the 39 units of entry 10 at candidate ``r``."""
    return {u.unit_id: realised(u, table.of(u), thresholds(10, r)) for u in D.floor_units()}


def nominal_floor_rates() -> dict[str, tuple]:
    """The nominal case of register entry 10: non-coverage 0.05 in every unit; equivalence-claim rate 0.05 in the
    rho = 0.2 units of level >= 0.50 and 0 in those below it; no claim rate in the other units."""
    return {u.unit_id: (ALPHA, (ALPHA if u.level >= D.CLAIM_LEVEL_MIN else 0.0) if u.claim else None)
            for u in D.floor_units()}


def floor_oc_passes(replicates, B: int = B_SWITCH) -> np.ndarray:
    """bool (B, 5): whether each candidate passes in each draw of the events at the realised assessable counts,
    under :func:`nominal_floor_rates`, on the stream ``switch.assoc_reliability_floor.oc.mcboot``."""
    table = as_table(replicates)
    units = D.floor_units()
    masks = {r: {u.unit_id: _assessable(table.of(u), thresholds(10, r)) for u in units} for r in D.FLOOR_CANDIDATES}
    pools = {r: D.floor_pools(r) for r in D.FLOOR_CANDIDATES}
    out = []
    for block in event_draws(units, masks[D.FLOOR_CANDIDATES[0]], nominal_floor_rates(), D.FLOOR_OC_MCBOOT, B):
        out.append(np.column_stack([judge(pools[r], _drawn(units, table, masks[r], block)).passes
                                    for r in D.FLOOR_CANDIDATES]))
    return np.concatenate(out) if out else np.zeros((0, len(D.FLOOR_CANDIDATES)), dtype=bool)


def floor_law(passes: np.ndarray) -> dict[str, dict[str, float]]:
    """The figures of a pass matrix (draws, 5): P(candidate passes), P(floor = candidate), P(floor <= 0.15),
    P(floor <= 0.25) and P(none); the floor of a draw is its smallest passing candidate."""
    passes = np.asarray(passes, dtype=bool)
    first = np.where(passes.any(axis=1), passes.argmax(axis=1), -1)
    names = [two(r) for r in D.FLOOR_CANDIDATES]
    at = {name: float(np.mean(first == k)) for k, name in enumerate(names)}
    return {"P(candidate passes | nominal)": {name: float(passes[:, k].mean()) for k, name in enumerate(names)},
            "P(floor = candidate | nominal)": at,
            "P(floor <= candidate | nominal)": {name: float(np.mean((first >= 0) & (first <= k)))
                                                for k, name in enumerate(names[:3]) if k},
            "P(floor = 'none' | nominal)": {"": float(np.mean(first < 0))}}


def reliability_floor(replicates, B: int = B_SWITCH, oc: bool = True) -> Result:
    """``app.assoc_reliability_floor``: the smallest candidate r in {0.10, 0.15, 0.25, 0.50, 0.80} that passes
    criteria (i) to (v) of ``assoc.reliability_floor_rule`` over the replicates assessable at r, also when a
    larger candidate fails; 'none' when none passes (the protected value).

    ``replicates``: the companion table (DataFrame or :class:`Table`); the rows of method P of the 39 units are
    read.  'unevaluable' when a unit has no row.  ``oc``: also the operating characteristic at the assessable
    counts as run (``B`` draws; not for an unevaluable rule).

    ``detail``: ``passes`` (candidate -> bool), ``pools`` (candidate -> (criterion, decision) ->
    :class:`PoolRead`), ``vetoing`` (candidate -> unit ids), ``undecided``, ``short`` (units with fewer replicates
    than their design R).  ``oc``: :func:`floor_law`.
    """
    table = as_table(replicates)
    units = D.floor_units()
    reasons = _absent(table, units)
    rows, passes, pools, vetoes, undecided = [], {}, {}, {}, []
    for r in D.FLOOR_CANDIDATES:
        states = floor_states(table, r)
        judged = judge(D.floor_pools(r), states)
        body, reads, vetoing = _candidate_rows(10, FLOOR, two(r), judged, states)
        passes[r], pools[r], vetoes[r] = bool(judged.passes[0]), reads, tuple(vetoing)
        rows.append(_row(10, FLOOR, C_CANDIDATE, candidate=two(r), note=_failing(judged, vetoing, "v"),
                         criterion="(i) to (v) over the replicates assessable at the candidate",
                         **{"pass": _pass(passes[r])}))
        rows += body
        if r == D.FLOOR_CANDIDATES[0]:
            undecided = _undecided(table, states, _decisions(units))
    passing = [r for r in D.FLOOR_CANDIDATES if passes[r]]
    value = passing[0] if passing else NONE
    short = _short(table, units)
    notes = ["unevaluable: the protected value" if reasons else
             f"the smallest passing candidate; passing: {', '.join(map(two, passing))}" if passing else
             "no candidate passes"]
    notes += [f"{len(undecided)} assessable 'ok' rows without a decision counted as events"] * bool(undecided)
    notes += [f"{len(short)} units with fewer replicates than their design R"] * bool(short)
    figures: dict = {}
    oc_rows: list[dict] = []
    if oc and B and not reasons:
        figures = floor_law(floor_oc_passes(table, B))
        oc_rows = _oc_rows(10, FLOOR, figures, D.FLOOR_OC_MCBOOT, int(B),
                           "non-coverage 0.05 in every unit; claim rate 0.05 in the rho = 0.2 units of level >= 0.50, "
                           "0 below")
    head = [_row(10, FLOOR, C_ENTRY, note="; ".join(notes))]
    detail = {"passes": passes, "pools": pools, "vetoing": vetoes, "undecided": undecided, "short": short}
    return _result(10, head + rows + oc_rows, {FLOOR: value}, {FLOOR: reasons}, detail, figures)


def claim_band(replicates, r: float) -> PoolRead:
    """The pooled equivalence-claim rate of criterion (iv) of entry 10 at candidate ``r``, as the rule reads it:
    the rho = 0.2 units of level >= max(r, 0.50) over their replicates assessable at r, with the limits of the
    pool (Korn-Graubard where it holds arm-H units).  ``columns`` holds n, x, rate, lower, upper, interval, n_eff
    and design_effect; at n = 0 the rate and the lower limit are NaN and the upper limit is the 1 of the rule."""
    table = as_table(replicates)
    states = floor_states(table, r)
    pool = next(p for p in D.floor_pools(r) if p.criterion == "iv")
    return _pool_read(_pooled(pool, states), states)


# ----------------------------------------------------------------------------
# Entries 11 and 13: one set of units at the floor (assoc.m_latent_rule, assoc.partial_rule)
# ----------------------------------------------------------------------------


def _at_floor(entry: int, table: Table, units: Sequence[D.Unit], floor: float) -> dict[str, State]:
    return {u.unit_id: realised(u, table.of(u), thresholds(entry, floor)) for u in units}


def _oc_at_floor(entry: int, table: Table, units: Sequence[D.Unit], floor: float, pools: Sequence[Sequence[D.Pool]],
                 label: str, B: int) -> np.ndarray:
    """bool (B, candidates): the pass of each set of pools in each draw, non-coverage 0.05 in every unit and a
    claim rate of 0.05 in every rho = 0.2 unit, at the counts assessable at the floor."""
    masks = {u.unit_id: _assessable(table.of(u), thresholds(entry, floor)) for u in units}
    rates = {u.unit_id: (ALPHA, ALPHA if u.claim else None) for u in units}
    out = []
    for block in event_draws(units, masks, rates, label, B):
        states = _drawn(units, table, masks, block)
        out.append(np.column_stack([judge(p, states).passes for p in pools]))
    return np.concatenate(out) if out else np.zeros((0, len(pools)), dtype=bool)


_NOMINAL_AT_FLOOR = "non-coverage 0.05 in every unit; claim rate 0.05 in every rho = 0.2 unit"


def m_latent(replicates, floor, B: int = B_SWITCH, oc: bool = True) -> Result:
    """``app.assoc_m_pi_min`` and ``app.assoc_m_assessable`` (``assoc.m_latent_rule``) at the floor of entry 10.

    Units: the arm-E P-latent boot cells whose latent min(rel) >= the floor.  Assessable: rel^_X >= max(floor,
    0.25), tetrachoric rel^_M >= max(floor, 0.50), n_relstar_any <= 25.  A prevalence pi in {0.05, 0.10, 0.25}
    passes criteria (i) to (iii); ``app.assoc_m_pi_min`` is the smallest passing pi, also when a larger one
    fails, and ``app.assoc_m_assessable`` is true when some pi passes.  'none' and false when no pi passes, when
    the floor is 'none' or when no unit qualifies (a floor of 0.80); 'unevaluable' when a unit has no row.

    ``detail``: ``floor``, ``passes`` (pi -> bool), ``pools``, ``vetoing``, ``undecided``, ``short``.  ``oc``:
    P(pi passes), P(pi_min = pi) and P(assessable) at the assessable counts as run.
    """
    table = as_table(replicates)
    f = floor_of(floor)
    units = D.m_latent_units(f)
    values = {PI_MIN: NONE, M_ASSESSABLE: False}
    if not units:
        why = "the floor is 'none'" if f is None else f"no unit qualifies at a floor of {two(f)}"
        head = [_row(11, key, C_ENTRY, note=why) for key in ENTRY[11][1]]
        return _result(11, head, values, {}, {"floor": f, "passes": {}, "pools": {}, "vetoing": {}, "undecided": [],
                                              "short": {}})
    reasons = _absent(table, units)
    states = _at_floor(11, table, units, f)
    rows, passes, pools, vetoes = [], {}, {}, {}
    for pi in D.PREVALENCES:
        judged = judge(D.m_latent_pools(f, pi), states)
        body, reads, vetoing = _candidate_rows(11, PI_MIN, two(pi), judged, states)
        passes[pi], pools[pi], vetoes[pi] = bool(judged.passes[0]), reads, tuple(vetoing)
        rows.append(_row(11, PI_MIN, C_CANDIDATE, candidate=two(pi), note=_failing(judged, vetoing, "iii"),
                         criterion=f"(i) to (iii) over the replicates assessable at the floor {two(f)}",
                         **{"pass": _pass(passes[pi])}))
        rows += body
    passing = [pi for pi in D.PREVALENCES if passes[pi]]
    if passing:
        values = {PI_MIN: passing[0], M_ASSESSABLE: True}
    undecided, short = _undecided(table, states, _decisions(units)), _short(table, units)
    notes = ["unevaluable: the protected value" if reasons else
             f"the smallest passing prevalence at the floor {two(f)}; passing: {', '.join(map(two, passing))}"
             if passing else f"no prevalence passes at the floor {two(f)}"]
    notes += [f"{len(undecided)} assessable 'ok' rows without a decision counted as events"] * bool(undecided)
    notes += [f"{len(short)} units with fewer replicates than their design R"] * bool(short)
    figures: dict = {}
    oc_rows: list[dict] = []
    if oc and B and not reasons:
        drawn = _oc_at_floor(11, table, units, f, [D.m_latent_pools(f, pi) for pi in D.PREVALENCES], M_OC_MCBOOT, B)
        first = np.where(drawn.any(axis=1), drawn.argmax(axis=1), -1)
        names = [two(pi) for pi in D.PREVALENCES]
        figures = {"P(prevalence passes | nominal)": {n: float(drawn[:, k].mean()) for k, n in enumerate(names)},
                   "P(app.assoc_m_pi_min = prevalence | nominal)": {n: float(np.mean(first == k))
                                                                    for k, n in enumerate(names)},
                   "P(app.assoc_m_assessable | nominal)": {"": float(np.mean(first >= 0))}}
        oc_rows = _oc_rows(11, PI_MIN, figures, M_OC_MCBOOT, int(B), _NOMINAL_AT_FLOOR)
    head = [_row(11, PI_MIN, C_ENTRY, note="; ".join(notes)),
            _row(11, M_ASSESSABLE, C_ENTRY, note="true when some prevalence passes")]
    detail = {"floor": f, "passes": passes, "pools": pools, "vetoing": vetoes, "undecided": undecided, "short": short}
    return _result(11, head + rows + oc_rows, values, {PI_MIN: reasons, M_ASSESSABLE: reasons}, detail, figures)


def partial(replicates, floor, B: int = B_SWITCH, oc: bool = True) -> Result:
    """``app.assoc_partial_testable`` (``assoc.partial_rule``) at the floor of entry 10.

    Units: the arm-B P-partial-half boot cells with min(rel) >= the floor.  Assessable: both residualised rel^
    >= max(floor, 0.25), n_relstar_any <= 25.  True when (i) the pooled non-coverage and the pooled claim rate
    of the rho = 0.2 units, (ii) the non-coverage of the units at the lowest design reliability among them have
    upper limits <= 0.075 and (iii) no unit vetoes.  False otherwise, and when the floor is 'none' or no unit
    qualifies; 'unevaluable' when a unit has no row.

    ``detail``: ``floor``, ``pools``, ``vetoing``, ``undecided``, ``short``.  ``oc``: P(testable) at the
    assessable counts as run.
    """
    table = as_table(replicates)
    f = floor_of(floor)
    units = D.partial_units(f)
    if not units:
        why = "the floor is 'none'" if f is None else f"no unit qualifies at a floor of {two(f)}"
        return _result(13, [_row(13, PARTIAL, C_ENTRY, note=why)], {PARTIAL: False}, {},
                       {"floor": f, "pools": {}, "vetoing": (), "undecided": [], "short": {}})
    reasons = _absent(table, units)
    states = _at_floor(13, table, units, f)
    pools = D.partial_pools(f)
    judged = judge(pools, states)
    rows, reads, vetoing = _candidate_rows(13, PARTIAL, two(f), judged, states)
    testable = bool(judged.passes[0])
    undecided, short = _undecided(table, states, _decisions(units)), _short(table, units)
    notes = ["unevaluable: the protected value" if reasons else
             f"at the floor {two(f)}: {_failing(judged, vetoing, 'iii')}"]
    notes += [f"{len(undecided)} assessable 'ok' rows without a decision counted as events"] * bool(undecided)
    notes += [f"{len(short)} units with fewer replicates than their design R"] * bool(short)
    figures: dict = {}
    oc_rows: list[dict] = []
    if oc and B and not reasons:
        drawn = _oc_at_floor(13, table, units, f, [pools], PARTIAL_OC_MCBOOT, B)
        figures = {"P(app.assoc_partial_testable | nominal)": {two(f): float(drawn[:, 0].mean())}}
        oc_rows = _oc_rows(13, PARTIAL, figures, PARTIAL_OC_MCBOOT, int(B), _NOMINAL_AT_FLOOR)
    head = [_row(13, PARTIAL, C_ENTRY, candidate=two(f), note="; ".join(notes), **{"pass": _pass(testable)})]
    detail = {"floor": f, "pools": reads, "vetoing": tuple(vetoing), "undecided": undecided, "short": short}
    return _result(13, head + rows + oc_rows, {PARTIAL: testable}, {PARTIAL: reasons}, detail, figures)


# ----------------------------------------------------------------------------
# Structure sizes and the design-expected count E_c
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Sizes:
    """The sizes of the structures as built: ``structures[J]`` = (|E4(J)|, P_T, P_G) for every structure held
    (the main one and those of arm G), the J of the main structure, and ``e4_sizes``, |E4(J)| at every J
    candidate (None: those of ``structures``, which then hold every J candidate)."""
    structures: Mapping[int, tuple[float, float, float]]
    J_main: int = D.J_MAIN
    e4_sizes: Mapping[int, float] | None = None

    @property
    def e4(self) -> dict[int, float]:
        """J -> |E4(J)| at every J candidate, the argument of ``design.cells``."""
        if self.e4_sizes is not None:
            return {int(J): float(n) for J, n in self.e4_sizes.items()}
        return {J: s[0] for J, s in self.structures.items()}

    def deff(self, J: int | None = None, shares: Sequence[float] = D.SHARES) -> float:
        """1 + (P_T / n) s_T^2 + (P_G / n) s_G^2 of a structure (the main one by default)."""
        n, p_t, p_g = self.structures[self.J_main if J is None else J]
        return 1.0 + p_t / n * shares[0] ** 2 + p_g / n * shares[1] ** 2

    def n_c(self, J: int | None = None, shares: Sequence[float] = D.SHARES) -> float:
        """n / deff of a structure: the effective number of edges."""
        return self.structures[self.J_main if J is None else J][0] / self.deff(J, shares)


def as_sizes(sizes, J_main: int | None = None) -> Sizes:
    """:class:`Sizes` from itself or from a mapping J -> (|E4(J)|, P_T, P_G) (a triple, or a mapping with the
    keys 'n_edges', 'P_T' and 'P_G')."""
    if isinstance(sizes, Sizes):
        return sizes
    out = {}
    for J, s in sizes.items():
        triple = (s["n_edges"], s["P_T"], s["P_G"]) if isinstance(s, Mapping) else tuple(s)
        if len(triple) != 3:
            raise ValueError(f"the sizes of a structure are (|E4|, P_T, P_G), not {s!r}")
        out[int(J)] = tuple(float(v) for v in triple)
    return Sizes(out, D.J_MAIN if J_main is None else int(J_main))


def sizes_from_table(structure: pd.DataFrame) -> Sizes:
    """:class:`Sizes` from the committed structure table of ``sagmb.sim.assoc.inputs``: its row 'J_main', per
    structure held the rows 'n_edges', 'P_T' and 'P_G' of the lineage-set class 'all', and |E4(J)| of every J
    candidate from the rows 'n_e4_pairs' (a structure with |E4(J)| < 200 is not held, but its size decides the
    cells of arm G)."""
    t = structure.astype(str)
    main = t.loc[t["quantity"] == "J_main", "value"]
    if len(main) != 1:
        raise ValueError("the structure table needs one row J_main")
    out: dict[int, dict[str, float]] = {}
    for q in ("n_edges", "P_T", "P_G"):
        for J, v in t.loc[(t["quantity"] == q) & (t["subset"] == "all"), ["J", "value"]].itertuples(index=False):
            out.setdefault(int(J), {})[q] = float(v)
    e4 = {int(J): float(v) for J, v in t.loc[t["quantity"] == "n_e4_pairs", ["J", "value"]].itertuples(index=False)}
    sizes = as_sizes(out, int(main.iloc[0]))
    return replace(sizes, e4_sizes=e4) if e4 else sizes


def expected_count(cell: D.Cell, floor, sizes) -> float | None:
    """The design-expected assessable count E_c = R_c s_c of ``assoc.kappa_se_rule`` for a boot cell of arms A,
    F, G or H (P) or of arm E (P-latent) at a floor, at the sizes of the structures as built; unrounded; None for
    a cell below the floor or the floor 'none'.  It does not depend on rho, omega or the pair.

    ``sagmb.sim.c4_model.expected_count`` with n_eff = n / deff of the main structure at the shares (0.2, 0.1);
    arm F takes n_eff deff / (1 + 4 (deff - 1)) there, arm G its own n / deff over that of the main structure,
    arm E the thresholds of entry 11 and the tetrachoric factor of its prevalence."""
    f = floor_of(floor)
    if f is None:
        return None
    s = as_sizes(sizes)
    deff, n_eff = s.deff(), s.n_c()
    if cell.arm == "E":
        model = c4_model.KappaCell("P-latent", "E", cell.rel_x, cell.rel_y, cell.R, pi=cell.pi)
        return c4_model.expected_count(model, f, n_eff)
    if cell.arm not in ("A", "F", "G", "H"):
        raise ValueError(f"no design-expected count is defined for a cell of arm {cell.arm}")
    size = s.n_c(cell.structure) / n_eff if cell.arm == "G" else 1.0
    model = c4_model.KappaCell("P", cell.arm, cell.rel_x, cell.rel_y, cell.R, size, J=cell.J, omega=cell.omega)
    return c4_model.expected_count(model, f, n_eff, deff=deff)


def enters(expected: float) -> bool:
    """E_c (or a pool sum) >= 50 after rounding half up to six decimals."""
    return intervals.round_half_up(expected, E_C_RESOLUTION) >= E_C_MIN


# ----------------------------------------------------------------------------
# Entry 12: the factor of the projected standard error (assoc.kappa_se_rule)
# ----------------------------------------------------------------------------


class KappaUnit(NamedTuple):
    """A unit of the maximum: kind 'cell' or 'pool', its label (a unit id or ``pool=<method>,level=<l>``), its
    design level, its member cells and E_c (the unrounded sum for a pool)."""
    kind: str
    label: str
    level: float
    members: tuple[D.Unit, ...]
    expected: float


def level_pools(expected: Sequence[tuple[D.Unit, float]]) -> list[KappaUnit]:
    """The level pool of every design level at which some cell has E_c < 50: every cell of that level, with the
    sum of their unrounded E_c (entering or not)."""
    out = []
    for level, members in D.by_level([u for u, _ in expected]).items():
        counts = [e for u, e in expected if u.level == level]
        if any(not enters(e) for e in counts):
            out.append(KappaUnit("pool", D.pool_label(members[0].method, level), level, members, math.fsum(counts)))
    return out


def kappa_units(expected: Sequence[tuple[D.Unit, float]]) -> list[KappaUnit]:
    """The units of the maximum for the cells of one estimator, given (cell, E_c): every cell with E_c >= 50,
    then every level pool whose summed E_c is >= 50 (:func:`enters`, :func:`level_pools`)."""
    cells = [KappaUnit("cell", u.unit_id, u.level, (u,), e) for u, e in expected if enters(e)]
    return cells + [p for p in level_pools(expected) if enters(p.expected)]


class Values(NamedTuple):
    """The values of one cell of entry 12: per replicate of the aligned index, u = z^ / SE^0 and v = SE^boot /
    SE^0 where ``has`` (assessable at the floor, status 'ok', both finite)."""
    unit: D.Unit
    R: int
    n_assessable: int
    n_failed: int
    n_no_value: int
    has: np.ndarray
    u: np.ndarray
    v: np.ndarray

    @property
    def n(self) -> int:
        return int(self.has.sum())


def kappa_values(table: Table, unit: D.Unit, floor) -> Values:
    """The values of a cell at the floor (:class:`Values`)."""
    rows = table.of(unit)
    a = _assessable(rows, thresholds(12, floor, unit.method))
    with np.errstate(invalid="ignore", divide="ignore"):
        u, v = rows.z / rows.se_0, rows.se_boot / rows.se_0
    has = a & rows.ok & np.isfinite(u) & np.isfinite(v)
    return Values(unit, rows.R, int(a.sum()), int((a & ~rows.ok).sum()), int((a & rows.ok & ~has).sum()), has,
                  np.where(has, u, 0.0), np.where(has, v, 0.0))


class Stratum(NamedTuple):
    """One design cell of a unit, by replicate with a value: the number m of its values (1; 1 or 2 in an arm-H
    cell of a pool) and their sums of u, u^2 and v^2."""
    m: np.ndarray
    su: np.ndarray
    suu: np.ndarray
    svv: np.ndarray


def strata(values: Sequence[Values]) -> list[Stratum]:
    """The strata of a unit from the values of its member cells: one per design cell, in the order given; the
    pairs of an arm-H cell share the stratum of their cell."""
    by_cell: dict[str, list[Values]] = {}
    for val in values:
        by_cell.setdefault(val.unit.cell.cell_id, []).append(val)
    out = []
    for group in by_cell.values():
        m = sum(val.has.astype(np.int64) for val in group)
        keep = m >= 1
        out.append(Stratum(m[keep], sum(val.u for val in group)[keep], sum(val.u ** 2 for val in group)[keep],
                           sum(val.v ** 2 for val in group)[keep]))
    return out


def _ratio(n, s_u, s_uu, s_vv):
    """(SD(u), RMS(v), their maximum) from the sums of n values; NaN below 2 values."""
    n = np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = np.sqrt(np.maximum(s_uu - s_u ** 2 / n, 0.0) / (n - 1.0))
        rms = np.sqrt(s_vv / n)
    sd, rms = np.where(n >= 2, sd, np.nan), np.where(n >= 2, rms, np.nan)
    return sd, rms, np.maximum(sd, rms)


class Kappa(NamedTuple):
    """ratio = max{SD(u), RMS(v)} of a unit over its n values, and its 97.5% bootstrap percentile ``kappa`` (NaN
    below 2 values)."""
    n: int
    sd_u: float
    rms_v: float
    ratio: float
    kappa: float

    @property
    def excess(self) -> float:
        return self.kappa / self.ratio if self.ratio > 0 else math.nan


def kappa_limit(parts: Sequence[Stratum], label: str, B: int = B_SWITCH) -> Kappa:
    """The point ratio of a unit and the 97.5% percentile of the ratio over ``B`` resamples of its replicates.

    One generator ``common.rng(label)``; for each stratum in order, one call ``integers(0, k, size=(B, k))`` over
    its k replicates with a value (row b is resample b); the values of the drawn replicates of every stratum are
    put together and the ratio is recomputed; the percentile is numpy's default (linear) quantile."""
    n = int(sum(int(s.m.sum()) for s in parts))
    sd, rms, ratio = (float(v) for v in _ratio(n, *(math.fsum(float(v) for s in parts for v in getattr(s, name))
                                                    for name in ("su", "suu", "svv"))))
    if n < 2:
        return Kappa(n, math.nan, math.nan, math.nan, math.nan)
    rng = common.rng(label)
    tot = np.zeros((4, int(B)))
    for s in parts:
        k = s.m.size
        if k:
            idx = rng.integers(0, k, size=(int(B), k))
            for j, name in enumerate(("m", "su", "suu", "svv")):
                tot[j] += getattr(s, name)[idx].sum(axis=1)
    return Kappa(n, sd, rms, ratio, float(np.quantile(_ratio(*tot)[2], KAPPA_Q)))


def _kappa_side(table: Table, app_key: str, cells: Sequence[D.Unit], floor: float, sizes: Sizes, B: int
                ) -> tuple[list[dict], object, list[str], dict]:
    """One estimator of entry 12: the rows of its cells and level pools, the value of its app key, the reasons
    that make it unevaluable and its detail."""
    method = cells[0].method
    reasons = _absent(table, cells)
    values = {u.unit_id: kappa_values(table, u, floor) for u in cells}
    expected = [(u, expected_count(u.cell, floor, sizes)) for u in cells]
    units = kappa_units(expected)
    alone = {k.label for k in units if k.kind == "cell"}
    pooled = {u.unit_id for k in units if k.kind == "pool" for u in k.members}
    entering = {k.label for k in units}
    rows, found = [], {}
    listed = [KappaUnit("cell", u.unit_id, u.level, (u,), e) for u, e in expected] + level_pools(expected)
    for k in listed:
        member = [values[u.unit_id] for u in k.members]
        stream = D.kappa_mcboot_label(k.label if k.kind == "pool" else k.members[0])
        kap = kappa_limit(strata(member), stream, B)
        found[k.label] = kap
        if k.kind == "pool":
            status = ("enters" if k.label in entering else f"does not enter (summed E_c < {E_C_MIN})")
        else:
            status = ("enters alone" if k.label in alone else "enters through its level pool"
                      if k.label in pooled else f"does not enter (E_c < {E_C_MIN}, level pool below {E_C_MIN})")
        if k.label in entering and kap.n < 2:
            status = "does not enter (fewer than 2 assessable replicates)"
        note = [f"SD(u) = {kap.sd_u:.6g}", f"RMS(v) = {kap.rms_v:.6g}", f"excess kappa / ratio = {kap.excess:.6g}",
                f"stream {stream}"] if kap.n >= 2 else ["fewer than 2 assessable replicates with a value"]
        note += [f"{len(k.members)} cells"] * (k.kind == "pool")
        n_no_value = sum(v.n_no_value for v in member)
        note += [f"{n_no_value} assessable 'ok' replicates without a finite value"] * bool(n_no_value)
        note += [ABSENT] * (k.kind == "cell" and not table.holds(k.members[0]))
        R, n_a, failed = (sum(getattr(v, name) for v in member) for name in ("R", "n_assessable", "n_failed"))
        rows.append(_row(12, app_key, C_CELL if k.kind == "cell" else C_POOL, candidate=two(floor), cell_id=k.label,
                         role=NAMED, method=method, decision=RATIO, R=R, n_decided=n_a, n_untestable=R - n_a,
                         n_failed=failed, n=kap.n, estimate=kap.ratio, interval=BOOT if kap.n >= 2 else "",
                         upper=kap.kappa, expected_count=k.expected, criterion=f"enters at E_c >= {E_C_MIN}",
                         status=status, note="; ".join(note)))
    used = {k.label: found[k.label] for k in units if found[k.label].n >= 2}
    value: object = NONE
    note = "no unit enters"
    if used:
        top = max(used, key=lambda label: used[label].kappa)
        point = max(used, key=lambda label: used[label].ratio)
        value = round_up(used[top].kappa)
        note = (f"max kappa_unit = {used[top].kappa:.6g} at {top}, rounded up to 2 decimals; point maximum of ratio "
                f"= {used[point].ratio:.6g} at {point}; excess = {used[top].kappa / used[point].ratio:.6g}; "
                f"{len(used)} units")
    if reasons:
        note = "unevaluable: the protected value"
    head = [_row(12, app_key, C_ENTRY, candidate=two(floor), method=method, note=note)]
    detail = {"cells": {u.unit_id: found[u.unit_id] for u in cells}, "expected": {u.unit_id: e for u, e in expected},
              "units": units, "kappa": found, "entering": tuple(used), "values": values}
    return head + rows, value, reasons, detail


def _power_rows(table: Table, floor: float, sizes: Sizes, kappa: Mapping[str, object]) -> tuple[list[dict], dict]:
    """The realised and the projected TOST power of every bootstrapped method of every rho = 0 boot cell (P, and
    P-partial-half too in arm B; P-latent in arm E), see the module docstring.  Each method is read at the
    thresholds of the entry that reads it (P: entry 10, P-latent: entry 11, P-partial-half: entry 13) and
    projected with the factor of its estimator (``app.assoc_kappa_se_m`` for P-latent, ``app.assoc_kappa_se``
    otherwise)."""
    rows, out = [], {}
    read_by = {"P": (10, KAPPA), "P-latent": (11, KAPPA_M), "P-partial-half": (13, KAPPA)}
    for c, method, pair in ((c, m, pair) for c in D.cells(sizes.e4, sizes.J_main)
                            if c.boot and c.rho == 0 and c.arm != "C" for m, pair in D.boot_rows(c)):
        entry, key = read_by[method]
        k = kappa[key]
        r = table.rows(c.cell_id, pair, method)
        a = _assessable(r, thresholds(entry, floor))
        n, failed = int(a.sum()), int((a & ~r.ok).sum())
        x = int((a & r.ok & (r.eq_a3 == 1)).sum())
        lower, upper = intervals.clopper_pearson(x, n) if n else (math.nan, math.nan)
        use = a & r.ok & np.isfinite(r.se_0) & (r.se_0 > 0)
        projected, median = math.nan, math.nan
        if use.any() and not is_none(k):
            projected = float(np.mean(gate.tost_power(float(k) * r.se_0[use])))
            median = float(gate.tost_power(float(k) * float(np.median(r.se_0[use]))))
        uid = D.unit_id(c.cell_id, pair)
        out[(uid, method)] = {"n": n, "x": x, "realised": x / n if n else math.nan, "projected": projected}
        note = ("factor 'none': no projection" if is_none(k) else
                f"estimate: mean over {int(use.sum())} replicates of the power projected with factor {two(k)} "
                f"and the replicate's own SE^0; at the median SE^0: {median:.6g}")
        rows.append(_row(12, key, C_POWER, candidate=two(floor), cell_id=uid, method=method, decision=POWER,
                         R=r.R, n_decided=n, n_untestable=r.R - n, n_failed=failed, n_events=x, x=x, n=n,
                         rate=x / n if n else math.nan, estimate=projected, interval=CP if n else "",
                         lower=lower, upper=upper, note=note if r.R else ABSENT))
    return rows, out


def kappa_se(replicates, sizes, floor, pi_min=NONE, m_assessable: bool | None = None, B: int = B_SWITCH) -> Result:
    """``app.assoc_kappa_se`` and ``app.assoc_kappa_se_m`` (``assoc.kappa_se_rule``) at the floor of entry 10 and
    the prevalence of entry 11.

    ``sizes``: the sizes of the structures as built (:class:`Sizes`, or a mapping J -> (|E4(J)|, P_T, P_G) with
    J = 5 the main structure), for the arm-G cells and for E_c.  ``pi_min`` and ``m_assessable``: the values of
    entry 11 (``m_assessable`` defaults to whether ``pi_min`` is a prevalence).  Each value is the largest
    :class:`Kappa` limit over the units of its estimator that enter with at least 2 values, rounded up to two
    decimals.  ``app.assoc_kappa_se`` is 'none' when the floor is 'none' or no P unit enters;
    ``app.assoc_kappa_se_m`` is 'none' when ``app.assoc_m_assessable`` is false or no P-latent unit enters.  An
    app key is 'unevaluable' when a cell of its set has no row.

    ``detail``: ``floor``, ``pi_min``, and per estimator ('P', 'P-latent') a dict with ``cells`` (unit id ->
    :class:`Kappa`), ``expected`` (unit id -> E_c), ``units`` (:class:`KappaUnit`), ``kappa`` (label ->
    :class:`Kappa`, cells and level pools), ``entering`` and ``values``; ``power`` ((unit id, method) -> realised
    and projected TOST power).
    """
    table = as_table(replicates)
    s = as_sizes(sizes)
    f = floor_of(floor)
    if m_assessable is None:
        m_assessable = not is_none(pi_min)
    values: dict = {KAPPA: NONE, KAPPA_M: NONE}
    reasons: dict[str, list[str]] = {}
    detail: dict = {"floor": f, "pi_min": None if is_none(pi_min) else float(pi_min), "power": {}}
    rows: list[dict] = []
    if f is None:
        rows.append(_row(12, KAPPA, C_ENTRY, note="the floor is 'none'"))
    else:
        cells = D.kappa_cells(f, s.e4, s.J_main)
        body, values[KAPPA], reasons[KAPPA], detail["P"] = _kappa_side(table, KAPPA, cells, f, s, B)
        rows += body
    latent = D.kappa_latent_cells(f, pi_min) if m_assessable else ()
    if not latent:
        why = ("the floor is 'none'" if f is None else "app.assoc_m_assessable is false" if not m_assessable
               else "no P-latent cell at the floor")
        rows.append(_row(12, KAPPA_M, C_ENTRY, note=why))
    else:
        body, values[KAPPA_M], reasons[KAPPA_M], detail["P-latent"] = _kappa_side(table, KAPPA_M, latent, f, s, B)
        rows += body
    if f is not None:
        shown = {key: PROTECTED[key] if reasons.get(key) else values[key] for key in (KAPPA, KAPPA_M)}
        power, detail["power"] = _power_rows(table, f, s, shown)
        rows += power
    return _result(12, rows, values, reasons, detail)


# ----------------------------------------------------------------------------
# The rules in order; tables and files
# ----------------------------------------------------------------------------


def evaluate(replicates, sizes, B: int = B_SWITCH, oc: bool = True) -> dict[int, Result]:
    """The rules in the order of ``sim.switch_register``: ``{10: ..., 11: ..., 12: ..., 13: ...}``, each at the
    values the earlier ones gave (entries 11 to 13 at the floor of entry 10, entry 12 also at the prevalence of
    entry 11).  ``replicates``: the companion table; ``sizes``: the sizes of the structures (:class:`Sizes`,
    :func:`sizes_from_table`); ``B``: resamples of entry 12 and draws of the operating characteristics.

    An app key whose value is computed from the value of an unevaluable earlier entry is 'unevaluable' too, with
    its protected value (:func:`inherit`): entries 11 and 13 and ``app.assoc_kappa_se`` read the floor of entry
    10, ``app.assoc_kappa_se_m`` also the prevalence of entry 11."""
    table = as_table(replicates)
    ten = reliability_floor(table, B, oc)
    eleven = m_latent(table, ten.value, B, oc)
    twelve = kappa_se(table, sizes, ten.value, eleven.values[PI_MIN], bool(eleven.values[M_ASSESSABLE]), B)
    thirteen = partial(table, ten.value, B, oc)
    floor_lost = [_inherited(10)] if not ten.evaluated else []
    pi_lost = floor_lost + ([_inherited(11)] if eleven.outcomes[PI_MIN][0] == UNEVALUABLE else [])
    eleven = inherit(eleven, {PI_MIN: floor_lost, M_ASSESSABLE: floor_lost})
    twelve = inherit(twelve, {KAPPA: floor_lost, KAPPA_M: pi_lost})
    thirteen = inherit(thirteen, {PARTIAL: floor_lost})
    return {10: ten, 11: eleven, 12: twelve, 13: thirteen}


def _inherited(entry: int) -> str:
    return f"evaluated at the protected value of entry {entry}, which is unevaluable"


def inherit(result: Result, reasons: Mapping[str, Sequence[str]]) -> Result:
    """``result`` with every app key that has a reason in ``reasons`` (app key -> reasons) 'unevaluable' at its
    protected value, the reasons before its own; the other app keys are kept.  The rows keep their counts; their
    value, outcome, reason and status columns follow (``detail['missing']`` lists the new reasons too)."""
    if not any(reasons.get(key) for key in result.values):
        return result
    values, outcomes = dict(result.values), dict(result.outcomes)
    added: list[str] = []
    for key in values:
        why = list(reasons.get(key, ()))
        if not why:
            continue
        values[key] = PROTECTED[key]
        outcomes[key] = (UNEVALUABLE, "; ".join(why + [w for w in [outcomes[key][1]] if w]))
        added += why
    first = result.app_key
    missing = tuple(dict.fromkeys(added + list(result.detail.get("missing", ()))))
    return replace(result, value=values[first], outcome=outcomes[first][0], reason=outcomes[first][1],
                   rows=_marked(result.rows.copy(), values, outcomes), detail=result.detail | {"missing": missing},
                   values=values, outcomes=outcomes)


def switch_inputs(replicates) -> pd.DataFrame:
    """The integer-count table ``sim_assoc_switch_inputs`` (:data:`INPUT_COLUMNS`): one row per entry (10, 11,
    13), unit (cell id and pair), method, candidate and decision ('non-coverage'; 'equivalence claim' too in a
    rho = 0.2 unit), with R (the replicates of the unit in the table), n_decided (assessable at the candidate),
    n_untestable = R - n_decided, n_failed (assessable with a status other than 'ok') and n_events (events among
    the assessable replicates without a failure; a rule reads x = n_events + n_failed).  Entry 10: every unit at
    every candidate r.  Entries 11 and 13: every unit at every floor candidate at which it qualifies (the floor is
    not known when the table is written).  A unit without rows has R = 0."""
    table = as_table(replicates)
    rows = []
    plan = [(10, D.floor_units()), (11, D.m_latent_units()), (13, D.partial_units())]
    for entry, units in plan:
        for u in units:
            for r in D.FLOOR_CANDIDATES:
                if entry != 10 and u.level < r:
                    continue
                s = realised(u, table.of(u), thresholds(entry, r))
                for decision in _decisions([u])[u.unit_id]:
                    x = int(s.x[decision][0])
                    rows.append({"entry": entry, "cell_id": u.cell.cell_id, "pair": u.pair, "method": u.method,
                                 "candidate": r, "decision": DECISION[decision], "R": s.R, "n_decided": s.n,
                                 "n_untestable": s.R - s.n, "n_failed": s.n_failed, "n_events": x - s.n_failed})
    out = pd.DataFrame(rows, columns=INPUT_COLUMNS)
    for c in ("entry", "R", "n_decided", "n_untestable", "n_failed", "n_events"):
        out[c] = out[c].astype("int64")
    return out


_TEXT_COLUMNS = {REPLICATES: ("cell_id", "pair", "method", "status"), SWITCH_INPUTS: ("cell_id", "pair", "method",
                                                                                      "decision")}


def read_tables(directory) -> dict[str, pd.DataFrame]:
    """The tables of ``directory`` that exist, by name: 'sim_assoc_replicates' (the input of :func:`evaluate`),
    'sim_assoc_switch_inputs' and 'sim_assoc_structure' (every column text; :func:`sizes_from_table`).  Ids and
    the pair are read as text, an empty pair as ''; floats with round-trip parsing, so that every value is the
    one the tables module wrote (its shortest round-trip form)."""
    out = {}
    for name, text in _TEXT_COLUMNS.items():
        path = Path(directory) / f"{name}.csv"
        if path.exists():
            t = pd.read_csv(path, dtype={c: str for c in text}, float_precision="round_trip")
            for c in text:
                t[c] = t[c].astype(object).where(t[c].notna(), "")
            out[name] = t
    path = Path(directory) / f"{STRUCTURE}.csv"
    if path.exists():
        out[STRUCTURE] = pd.read_csv(path, dtype=str, keep_default_na=False)
    return out


def write(results: Mapping, path, note: str | None = None) -> Path:
    """Write the rows of the rules as one plain CSV file, ``sim_assoc_switch_outcomes.csv`` (columns
    :data:`COLUMNS`: every row holds the value, the outcome and the reason of its app key), in the order of the
    entries; returns the path.

    ``note``: a text appended to the ``note`` of every row (after '; ' where the row has a note), by which a
    caller marks a file written from incomplete inputs.  The results themselves are not changed."""
    order = [k for k in sorted(ENTRY) if k in results]
    table = (pd.concat([results[k].rows for k in order], ignore_index=True) if order
             else pd.DataFrame(columns=COLUMNS))
    if note:
        table["note"] = [f"{old}; {note}" if old else note for old in table["note"].astype(object)]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    return path
