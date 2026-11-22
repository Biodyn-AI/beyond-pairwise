"""What every simulation summary table needs: counts, the interval of each kind of rate, and labels.

The limits themselves are in ``sagmb.sim.intervals`` (Clopper-Pearson, Korn-Graubard, mean and RMSE intervals,
half-up rounding).  This module adds the parts of ``shared.mc_interval``, ``shared.bradley_rule``,
``shared.coverage_rule`` and ``sim.replicate_policy`` that sit between the replicate records (``sagmb.sim.store``)
and a table row.

Counts (``sim.switch_register``, input tables; ``shared.mc_interval``)

* :func:`counts`: per group (method, unit, ...) and named decision the integers ``R`` (replicates read),
  ``n_decided`` (replicates that the testability rule leaves testable; ``n_decided + n_untestable = R``),
  ``n_untestable``, ``n_failed`` (decided replicates with a method failure) and ``n_events`` (decided replicates
  with an event among those without a failure).  One test per replicate and group.
* :func:`rate_counts`, :func:`rate_interval`: x events in n replicates with the Clopper-Pearson interval.  Outside
  a switching rule n counts the replicates in which the method returned a decision, n = n_decided - n_failed and
  x = n_events (``failures='excluded'``; untestable replicates and failures are reported next to the rate).  In a
  switching rule n = n_decided and each failure is an event, x = n_events + n_failed (``'event'``,
  ``sim.switch_rules`` (ii)).  ``'non_event'`` is only for the rates that a criterion compares between two
  options, where a failure counts against the less protected option: x = n_events over n_decided for a power of the
  less protected option and for an error rate of the protected one.  An untestable replicate never enters n.
* :func:`replicate_counts`: for a rate pooled over the several tests of a replicate, x_r events among the m_r
  decided tests per replicate, the input of ``intervals.korn_graubard``; :func:`cluster_sums` pools replicates into
  the cluster of a named exception (the profile, the donor).

Intervals that resample replicates (``shared.mc_interval``, ``sim.leadlag_mc_ci``)

* :func:`bootstrap_interval`: the replicate-bootstrap percentile interval, 2,000 resamples of the replicates
  drawn in a fixed order from ``common.rng(label)``, limits by numpy's default (linear) quantiles: for a mean of
  bounded skewed replicate values, a ratio of replicate means (:func:`ratio_of_sums`) and, next to its
  Korn-Graubard interval, a pooled rate (each replicate's tests and events together).
* :func:`realised_fdr`: the mean over replicates of FDP = V / max(D, 1); where every hypothesis is null the FDP is
  0 or 1 and the interval is Clopper-Pearson over replicates, otherwise the replicate bootstrap.
* :func:`paired_difference`: the difference of two analyses of the same replicates, with the replicate-clustered
  interval mean +- 1.96 SD / sqrt(R) of the per-replicate differences (``sim.cond_metrics``) or the replicate
  bootstrap of the difference (``sim.leadlag_mc_ci``), and the three-way label against 0.

Labels

* :func:`bradley_label` (``shared.bradley_rule``), :func:`coverage_label` (``shared.coverage_rule``),
  :func:`band_label` and :func:`three_way_label` (``sim.cond_metrics``), and :func:`class_wording`
  (``sim.replicate_policy``): 'unclear' reads 'not resolved at R = <R>' in classes P and X and in any row with fewer
  than 1,000 decided replicates, 'calibrated' reads 'within the band at R = <R>' in classes P and X, and
  'calibrated' is printed only for class C and D rows.  :func:`p_calibrated` is the probability, printed next to
  each Bradley label, that a method of true size 0.05 receives 'calibrated' at the row's n, and
  :func:`expected_label_counts` the number of cells per label expected at that size.
"""
from __future__ import annotations

import math
import operator
from collections.abc import Callable, Iterable, Mapping
from typing import NamedTuple

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.sim import intervals
from sagmb.sim.store import DECIDED, UNTESTABLE

BRADLEY_BAND = (0.025, 0.075)          # shared.bradley_rule
COVERAGE_BAND = (0.925, 0.975)         # shared.coverage_rule
RESOLVED_FROM = 1000                   # sim.replicate_policy: 'unclear' is printed from 1,000 decided replicates
B_MCBOOT = 2000                        # shared.mc_interval: resamples of a replicate bootstrap
CLASSES = ("C", "D", "P", "X")         # sim.replicate_policy
FAILURES = ("excluded", "event", "non_event")
NONE = "none"                          # the label of a row without an interval


# ----------------------------------------------------------------------------
# Labels
# ----------------------------------------------------------------------------


def _band(lower, upper, band, inside: str, above: str, below: str, otherwise: str) -> str:
    lower, upper = float(lower), float(upper)
    if math.isnan(lower) or math.isnan(upper):
        return NONE
    if lower > upper:
        raise ValueError(f"interval limits out of order: [{lower}, {upper}]")
    lo, hi = band
    if lo <= lower and upper <= hi:
        return inside
    if lower > hi:
        return above
    if upper < lo:
        return below
    return otherwise


def bradley_label(lower, upper) -> str:
    """``shared.bradley_rule`` on the Monte Carlo 95% interval ``[lower, upper]`` of a size: 'calibrated' if it lies
    in [0.025, 0.075], 'anti-conservative' if its lower limit > 0.075, 'conservative' if its upper limit < 0.025,
    'unclear' otherwise; 'none' without an interval (NaN limits)."""
    return _band(lower, upper, BRADLEY_BAND, "calibrated", "anti-conservative", "conservative", "unclear")


def coverage_label(lower, upper, scale: str = "coverage") -> str:
    """``shared.coverage_rule`` on the Monte Carlo 95% interval of a coverage: 'calibrated' if it lies in
    [0.925, 0.975], 'under-covering' if its upper limit < 0.925, 'over-covering' if its lower limit > 0.975,
    'unclear' otherwise.  With ``scale='non_coverage'`` the interval is that of the non-coverage 1 - coverage, the
    scale of an error rate: 'calibrated' in [0.025, 0.075], 'under-covering' if its lower limit > 0.075,
    'over-covering' if its upper limit < 0.025."""
    if scale == "coverage":
        return _band(lower, upper, COVERAGE_BAND, "calibrated", "over-covering", "under-covering", "unclear")
    if scale == "non_coverage":
        return _band(lower, upper, BRADLEY_BAND, "calibrated", "under-covering", "over-covering", "unclear")
    raise ValueError(f"scale is 'coverage' or 'non_coverage', not {scale!r}")


def band_label(lower, upper) -> str:
    """The band label of ``sim.cond_metrics`` for a rejection rate that is not a size: 'within' for an interval
    inside [0.025, 0.075], 'above' with lower limit above 0.075, 'below' with upper limit below 0.025,
    'unresolved' otherwise.  It takes no class wording."""
    return _band(lower, upper, BRADLEY_BAND, "within", "above", "below", "unresolved")


def three_way_label(lower, upper, value: float = 0.0) -> str:
    """The three-way label of an interval against ``value``: 'below' if its upper limit < value, 'above' if its
    lower limit > value, 'contains' otherwise; 'none' without an interval."""
    return _band(lower, upper, (value, value), "contains", "above", "below", "contains")


def class_wording(label: str, row_class: str, n: int, symbol: str = "R") -> str:
    """The Bradley or coverage label as ``sim.replicate_policy`` prints it for a row of class C, D, P or X.

    ``n`` is the row's count of decided replicates, the n of its interval (for a pooled rate, the decided
    replicates summed over what it pools); it is written without a separator.  'unclear' reads
    'not resolved at R = <n>' in classes P and X and wherever n < 1,000; 'calibrated' reads
    'within the band at R = <n>' in classes P and X.  Every other label is returned as it is.  ``symbol='n'``
    writes 'not resolved at n = <n>', the wording for a real-data placebo rate over n draws.
    """
    if row_class not in CLASSES:
        raise ValueError(f"a row class is one of {CLASSES}, not {row_class!r}")
    n = operator.index(n)
    low = row_class in ("P", "X")
    if label == "unclear" and (low or n < RESOLVED_FROM):
        return f"not resolved at {symbol} = {n}"
    if label == "calibrated" and low:
        return f"within the band at {symbol} = {n}"
    return label


def p_calibrated(n, size: float = 0.05) -> float:
    """P(a method of true size ``size`` receives 'calibrated' at n decided replicates) under
    ``shared.bradley_rule``; a non-integer n (the effective size of a pooled rate) is rounded half up; NaN at
    n < 1."""
    k = int(intervals.round_half_up(n, 1))
    if k < 1:
        return math.nan
    return intervals.bradley_probabilities(k, size, BRADLEY_BAND)["calibrated"]


def expected_label_counts(ns: Iterable[int], size: float = 0.05) -> dict[str, float]:
    """The number of cells expected to carry each label of ``shared.bradley_rule`` if every cell had size exactly
    ``size``, for cells with ``ns`` decided replicates (0.125 'unclear' per cell at n = 1,000): the figure that a
    statement over several cells reports next to the number of cells with the label it states."""
    total = dict.fromkeys(("calibrated", "anti-conservative", "conservative", "unclear"), 0.0)
    for n in ns:
        for name, p in intervals.bradley_probabilities(operator.index(n), size, BRADLEY_BAND).items():
            total[name] += p
    return total


# ----------------------------------------------------------------------------
# Counts from replicate records
# ----------------------------------------------------------------------------


def _status(records: pd.DataFrame, status: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    st = records[status].astype(object).to_numpy()
    decided, untestable = st == DECIDED, st == UNTESTABLE
    return decided, untestable, ~(decided | untestable)


def _events(records: pd.DataFrame, column: str, decided: np.ndarray) -> np.ndarray:
    d = pd.to_numeric(records[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if np.any(decided & ~((d == 0) | (d == 1))):
        raise ValueError(f"a decided row has no 0/1 value in {column!r}; it would count as a non-event")
    return decided & (d == 1)


def _sums(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    if not by:
        return frame.sum().astype(int).to_frame().T
    return frame.groupby(by, sort=True, observed=True, dropna=False).sum().astype(int).reset_index()


def counts(records: pd.DataFrame, by: Iterable[str] = ("method", "unit"),
           decisions: Mapping[str, str] | Iterable[str] | None = None, status: str = "status") -> pd.DataFrame:
    """Integer counts per group and named decision from the replicate records of one cell.

    ``records`` holds one row per replicate and group (``by``); the caller selects the rows that the table row
    reads (a scale, an analysis cell, the replicates r < R).  ``decisions`` maps the name of a decision (a test
    at a level, a non-covering interval, a false label) to the column with its 0/1 indicator; the default is the
    column ``decision`` under its own name.  ``status`` names the status column: 'decided', 'untestable', or a
    failure reason.  The indicator of a row that is not decided is ignored; a decided row without one is refused.

    Returns the columns ``by``, ``decision``, ``R``, ``n_decided``, ``n_untestable``, ``n_failed`` and ``n_events``
    as the input tables of the switching rules define them, sorted by group, the decisions in their order.
    """
    by = [by] if isinstance(by, str) else list(by)
    if decisions is None:
        decisions = {"decision": "decision"}
    elif not isinstance(decisions, Mapping):
        decisions = {c: c for c in ([decisions] if isinstance(decisions, str) else decisions)}
    if records.duplicated(subset=by + ["replicate"]).any():
        raise ValueError(f"more than one row per replicate and {by}: a pooled rate (see replicate_counts)")
    decided, untestable, failed = _status(records, status)
    out = []
    for name, column in decisions.items():
        frame = records[by].copy()
        frame["R"] = 1
        frame["n_decided"] = ~untestable
        frame["n_untestable"] = untestable
        frame["n_failed"] = failed
        frame["n_events"] = _events(records, column, decided)
        tab = _sums(frame, by)
        tab.insert(len(by), "decision", name)
        out.append(tab)
    res = pd.concat(out, ignore_index=True)
    return res.sort_values(by, kind="stable", ignore_index=True) if by else res


def replicate_counts(records: pd.DataFrame, by: Iterable[str] = ("method",), decision: str = "decision",
                     status: str = "status", failures: str = "excluded") -> pd.DataFrame:
    """Per group and replicate the counts of a rate pooled over the tests of a replicate (edges, pairs, contrasts).

    Returns the columns ``by``, ``replicate``, ``n_tests`` (rows), ``m`` (decided tests), ``x`` (events),
    ``n_untestable`` and ``n_failed``.  With ``failures='excluded'`` m counts the tests with a decision; with
    ``'event'`` a failed test enters m and x (a switching rule); with ``'non_event'`` it enters m only.  A
    replicate without a row of the group is not listed.  ``x`` and ``m`` are the x_r and m_r of
    ``intervals.korn_graubard``.
    """
    if failures not in FAILURES:
        raise ValueError(f"failures is one of {FAILURES}, not {failures!r}")
    by = [by] if isinstance(by, str) else list(by)
    decided, untestable, failed = _status(records, status)
    event = _events(records, decision, decided)
    frame = records[by + ["replicate"]].copy()
    frame["n_tests"] = 1
    frame["m"] = decided if failures == "excluded" else decided | failed
    frame["x"] = event | failed if failures == "event" else event
    frame["n_untestable"] = untestable
    frame["n_failed"] = failed
    return _sums(frame, by + ["replicate"])


def cluster_sums(x, m, cluster) -> tuple[np.ndarray, np.ndarray]:
    """``(x_c, m_c)``: events and decided tests summed within clusters, in the order of the sorted cluster ids.

    For the named exceptions of ``shared.mc_interval`` in which the cluster of a pooled rate is not the replicate
    (the profile with its replicates pooled, the donor)."""
    x, m = np.asarray(x), np.asarray(m)
    _, inverse = np.unique(np.asarray(cluster), return_inverse=True)
    if not (x.shape == m.shape == inverse.shape):
        raise ValueError("x, m and cluster need the same length")
    k = int(inverse.max()) + 1 if inverse.size else 0
    return (np.bincount(inverse, weights=x, minlength=k).astype(np.int64),
            np.bincount(inverse, weights=m, minlength=k).astype(np.int64))


# ----------------------------------------------------------------------------
# Rates
# ----------------------------------------------------------------------------


class Rate(NamedTuple):
    rate: float | np.ndarray           # x / n; NaN at n = 0
    lower: float | np.ndarray          # Clopper-Pearson limits; NaN at n = 0 (no interval)
    upper: float | np.ndarray
    x: int | np.ndarray
    n: int | np.ndarray


def rate_counts(n_events, n_decided, n_failed=0, failures: str = "excluded"):
    """``(x, n)`` of a rate from the integer counts of :func:`counts` (scalars or arrays).

    'excluded' (outside a switching rule): x = n_events, n = n_decided - n_failed.  'event' (the default count
    of a switching rule): x = n_events + n_failed, n = n_decided.  'non_event' (the comparison clause of
    ``sim.switch_rules`` (ii) only): x = n_events, n = n_decided."""
    if failures not in FAILURES:
        raise ValueError(f"failures is one of {FAILURES}, not {failures!r}")
    e, d, f = np.broadcast_arrays(np.asarray(n_events), np.asarray(n_decided), np.asarray(n_failed))
    if np.any(e < 0) or np.any(f < 0) or np.any(e + f > d):
        raise ValueError("counts need 0 <= n_events + n_failed <= n_decided")
    x = e + f if failures == "event" else e
    n = d - f if failures == "excluded" else d
    return (int(x), int(n)) if x.ndim == 0 else (np.array(x), np.array(n))


def rate_interval(n_events, n_decided, n_failed=0, failures: str = "excluded") -> Rate:
    """The rate x / n with its two-sided 95% Clopper-Pearson interval (``shared.mc_interval``), x and n by
    :func:`rate_counts`; scalars give floats, arrays give arrays; NaN where n = 0."""
    x, n = rate_counts(n_events, n_decided, n_failed, failures)
    scalar = np.ndim(x) == 0
    x, n = np.atleast_1d(x), np.atleast_1d(n)
    rate, lower, upper = (np.full(n.shape, np.nan) for _ in range(3))
    ok = n > 0
    if ok.any():
        rate[ok] = x[ok] / n[ok]
        lower[ok], upper[ok] = intervals.clopper_pearson(x[ok], n[ok])
    if scalar:
        return Rate(float(rate[0]), float(lower[0]), float(upper[0]), int(x[0]), int(n[0]))
    return Rate(rate, lower, upper, x, n)


# ----------------------------------------------------------------------------
# Replicate bootstrap
# ----------------------------------------------------------------------------


def bootstrap_interval(values_by_replicate, statistic: Callable[[np.ndarray], float], label: str,
                       B: int = B_MCBOOT) -> tuple[float, float]:
    """The replicate-bootstrap percentile interval ``(lower, upper)`` of ``statistic`` (``shared.mc_interval``).

    ``values_by_replicate`` has one entry (a value, or a row of values that stay together) per replicate, in
    increasing replicate order.  One generator ``common.rng(label)`` draws the resamples in order: resample b,
    b = 0, ..., B - 1, is ``integers(0, n, size=n)``, n indices with replacement.  The limits are the 0.025 and
    0.975 quantiles of the B values of ``statistic(values[indices])`` by numpy's default linear rule.  If a
    resample gives a non-finite statistic the limits are NaN (no resample is dropped).  ``label`` is the
    ``.mcboot`` stream of the cell and table (``labels.mcboot_label``, ``labels.switch_label``).
    """
    values = np.asarray(values_by_replicate)
    if values.ndim == 0 or values.shape[0] == 0:
        raise ValueError("a replicate bootstrap needs at least one replicate")
    n = values.shape[0]
    g = common.rng(label)
    stats = np.empty(int(B))
    for b in range(int(B)):
        stats[b] = statistic(values[g.integers(0, n, size=n)])
    if not np.all(np.isfinite(stats)):
        return math.nan, math.nan
    lower, upper = np.quantile(stats, [0.025, 0.975])
    return float(lower), float(upper)


def ratio_of_sums(values: np.ndarray) -> float:
    """``sum(values[:, 0]) / sum(values[:, 1])``: a pooled rate from the rows (x_r, m_r), or a ratio of replicate
    means from the rows (numerator, denominator); NaN at a zero denominator."""
    num, den = float(np.sum(values[:, 0])), float(np.sum(values[:, 1]))
    return num / den if den != 0 else math.nan


def fdp(v, d) -> np.ndarray:
    """Per-replicate false discovery proportion V / max(D, 1) from the false calls V and the calls D (0 in a
    replicate without discoveries)."""
    v, d = np.asarray(v, dtype=float), np.asarray(d, dtype=float)
    if v.shape != d.shape or np.any(v < 0) or np.any(v > d):
        raise ValueError("fdp needs 0 <= V <= D per replicate")
    return v / np.maximum(d, 1.0)


def realised_fdr(v, d, all_null: bool, label: str | None = None, B: int = B_MCBOOT) -> tuple[float, float, float]:
    """``(FDR, lower, upper)``: the realised FDR, the mean of the per-replicate FDP over the decided replicates
    passed, with the interval that ``shared.mc_interval`` gives it.

    ``all_null``: every hypothesis of the family is null in the truth cell, so each call is false, the FDP is 0
    or 1 and the realised FDR is the FWER, x replicates with a false call among n, with its Clopper-Pearson
    interval.  Otherwise the interval is the replicate-bootstrap percentile interval on the stream ``label``.
    """
    f = fdp(v, d)
    if f.size == 0:
        return math.nan, math.nan, math.nan
    if all_null:
        if np.any(np.asarray(v) != np.asarray(d)):
            raise ValueError("with every hypothesis null each call is a false call (V = D)")
        x = int(np.count_nonzero(f))
        lower, upper = intervals.clopper_pearson(x, f.size)
        return x / f.size, lower, upper
    if label is None:
        raise ValueError("the replicate bootstrap needs its stream label")
    lower, upper = bootstrap_interval(f, np.mean, label, B)
    return float(f.mean()), lower, upper


# ----------------------------------------------------------------------------
# Paired differences within replicates
# ----------------------------------------------------------------------------


class Paired(NamedTuple):
    difference: float                  # mean of the per-replicate differences a - b
    lower: float
    upper: float
    label: str                         # three-way label of the interval against 0; 'none' without an interval
    n: int                             # replicates with both values
    n_dropped: int                     # replicates with one of the two values missing


def _values(a) -> np.ndarray:
    return pd.to_numeric(pd.Series(a), errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def paired_difference(a, b, mcboot: str | None = None, B: int = B_MCBOOT) -> Paired:
    """The paired difference ``a - b`` of two analyses of the same replicates (two rejection indicators, two
    estimates), with its interval and three-way label against 0 (below, contains, above).

    ``a`` and ``b`` are aligned per replicate: two pandas Series indexed by replicate are matched on the index,
    arrays position by position.  A replicate in which either value is missing (untestable, failed, not run) is
    left out and counted in ``n_dropped``; a missing decision is never read as a non-event.  The interval is
    the replicate-clustered interval mean +- 1.96 SD / sqrt(R) of the per-replicate differences
    (``sim.cond_metrics``; SD with R - 1), or, with ``mcboot`` a stream label, the replicate-bootstrap percentile
    interval of the mean difference (``sim.leadlag_mc_ci``).  Fewer than 2 pairs give no interval.
    """
    if isinstance(a, pd.Series) and isinstance(b, pd.Series):
        a, b = a.align(b, join="outer")
        a, b = a.sort_index(), b.sort_index()
    x, y = _values(a), _values(b)
    if x.shape != y.shape:
        raise ValueError("a and b need one value per replicate each")
    keep = np.isfinite(x) & np.isfinite(y)
    diff = x[keep] - y[keep]
    n, dropped = int(diff.size), int((~keep).sum())
    if n < 2:
        return Paired(float(diff.mean()) if n else math.nan, math.nan, math.nan, NONE, n, dropped)
    if mcboot is None:
        mean, lower, upper = intervals.mean_interval(diff)
    else:
        mean = float(diff.mean())
        lower, upper = bootstrap_interval(diff, np.mean, mcboot, B)
    return Paired(mean, lower, upper, three_way_label(lower, upper), n, dropped)
