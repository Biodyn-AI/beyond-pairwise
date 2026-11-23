"""Decision labels of a C3 interval against the margin delta, the flag texts and the delta sensitivity grid.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``): ``motifs.labels`` (the four labels, the flags printed with a
label, the delta grid), ``shared.margins`` (``motifs_delta_log_ratio`` = log 1.10), and the flag conditions of
``motifs.jackknife`` and ``motifs.b_fold_rule`` that are a function of one interval.

A label reads the 95% interval (L, U) of ``motifs.jackknife``: 'explained' if -delta < L and U < delta; 'excess'
if L > delta; 'deficit (null misfit)' if U < -delta; 'inconclusive' otherwise.  An interval with a non-finite
limit has no label and reads 'not finite'; the rules that count labels state how such a dataset counts.
Thresholds use the exact delta = ln 1.10 (0.0953 is its rounding).
"""
from __future__ import annotations

import math

DELTA = math.log(1.10)                                  # shared.margins.motifs_delta_log_ratio
DELTA_GRID = (math.log(1.05), math.log(1.20))           # the delta sensitivity grid of motifs.labels

EXPLAINED = "explained"
EXCESS = "excess"
DEFICIT = "deficit (null misfit)"
INCONCLUSIVE = "inconclusive"
NOT_FINITE = "not finite"                               # no label: a limit of the interval is not finite
LABELS = (EXPLAINED, EXCESS, DEFICIT, INCONCLUSIVE)
DECISIVE = (EXCESS, DEFICIT)                            # the labels that state a departure from the null world

# flags printed with a label (motifs.labels)
FLAG_MC_BUDGET = "MC budget not met"                                    # motifs.b_fold_rule
FLAG_COVERAGE_BELOW = "coverage below nominal in simulation"            # motifs.label_oc_rule
FLAG_COVERAGE_NOT_EVALUATED = "coverage not evaluated in simulation"
FLAG_NOT_CALIBRATED = "label rule not calibrated in simulation"         # motifs.primary_statistic_rule
FLAG_NOT_RESOLVED = "label rule not resolved in simulation"
FLAG_NOT_EVALUATED = "label rule not evaluated in simulation"
FLAGS = (FLAG_MC_BUDGET, FLAG_COVERAGE_BELOW, FLAG_COVERAGE_NOT_EVALUATED, FLAG_NOT_CALIBRATED, FLAG_NOT_RESOLVED,
         FLAG_NOT_EVALUATED)


def label(lower: float, upper: float, delta: float = DELTA) -> str:
    """The label of the interval ``(lower, upper)`` against ``delta`` (``motifs.labels``); 'not finite' when a
    limit is not finite.  The inequalities are strict: an interval that touches +-delta is not 'explained', and a
    limit equal to delta is neither 'excess' nor 'deficit'."""
    lower, upper = float(lower), float(upper)
    if not delta > 0:
        raise ValueError(f"delta is positive, not {delta!r}")
    if not (math.isfinite(lower) and math.isfinite(upper)):
        return NOT_FINITE
    if lower > upper:
        raise ValueError(f"interval limits out of order: ({lower}, {upper})")
    if -delta < lower and upper < delta:
        return EXPLAINED
    if lower > delta:
        return EXCESS
    if upper < -delta:
        return DEFICIT
    return INCONCLUSIVE


def point_label(value: float, delta: float = DELTA) -> str:
    """The label of a point against ``delta``, the true label of a truth: the label of the interval (value,
    value), so 'explained' inside (-delta, delta), 'excess' above delta and 'deficit (null misfit)' below -delta.
    A value exactly at +-delta reads 'inconclusive' and a non-finite value 'not finite'."""
    return label(value, value, delta)


def grid_labels(lower: float, upper: float) -> dict[float, str]:
    """The labels of one interval on the delta sensitivity grid {log 1.05, log 1.20} (recomputed from the same
    interval; not a core-set member), by delta."""
    return {delta: label(lower, upper, delta) for delta in DELTA_GRID}


def is_decisive(name: str) -> bool:
    """Whether a label is 'excess' or 'deficit (null misfit)'."""
    return name in DECISIVE


def mc_budget_not_met(V_MC: float, delta: float = DELTA) -> bool:
    """The condition of the flag 'MC budget not met' (``motifs.b_fold_rule``): sqrt(V_MC) > delta/4, V_MC the
    Monte Carlo component of ``motifs.jackknife`` at the fold replicates used.  A non-finite V_MC counts as not
    met."""
    V_MC = float(V_MC)
    return not (math.isfinite(V_MC) and V_MC >= 0 and math.sqrt(V_MC) <= delta / 4.0)
