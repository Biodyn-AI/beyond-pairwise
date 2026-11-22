"""C1 multiplicity: the two-stage interval-null screen, its BY variant, the point-null family and false-call counts.

Keys followed: ``cond.screen_multiplicity`` and the C1 clauses of ``shared.multiplicity``; the null of each count
is the one ``sim.cond_s4b`` and ``cond.fdr_claim_rule`` name.

One family is a dataset x scale x pair set.  Its hypotheses are the testable edge-state contrasts of its edges
(``cond.stage2``; the two contrasts of an edge with two states are one test), each with the TREAT p-value of the
interval null |delta_ek| <= m.

* Stage 1 tests, per edge, the intersection of its interval nulls, max_k |delta_ek| <= m, by the Bonferroni
  union-intersection p-value p_e = min(1, K'_e min_k p_ek) over its K'_e testable contrasts, with BH at q over the
  edges with K'_e >= 1 (|E| of them; R1 selections).  The sensitivity takes BY in place of BH.
* Stage 2 applies, within each selected edge, Holm to its testable contrasts at level q R1 / |E| (the stage-wise
  procedure of Heller et al. 2009).  Holm's first step is the stage-1 Bonferroni test at that level, so every
  selected edge has at least one call; the comparisons are written so that this also holds in floating point.
* The point-null family is BH at q over the HTZ omnibus p-values of a pair set.

A p-value handed to these functions is a number in [0, 1]; NaN raises ``ValueError``, except in
:func:`point_null`, where NaN marks an edge outside the family.  How a failed fit is counted is the caller's rule
(``cond.fdr_claim_rule``: the replicate is an event), not a p-value.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from ..common import PRESPECIFIED

Q_FDR = 0.05                                                              # q of cond.screen_multiplicity
M_FISHER_Z = float(PRESPECIFIED["shared"]["margins"]["cond_m_fisher_z"])  # the margin m of the interval null
NULL_TOL = 1e-12        # |delta| within this of m is on the boundary of the interval null, hence null


def _p_values(p, name: str = "p") -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if p.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if p.size and not (np.all(np.isfinite(p)) and p.min() >= 0 and p.max() <= 1):
        raise ValueError(f"{name} must hold p-values in [0, 1] (no NaN)")
    return p


def _level(q: float, name: str = "q") -> float:
    q = float(q)
    if not 0 < q < 1:
        raise ValueError(f"{name} must lie in (0, 1), not {q}")
    return q


def _step_up(p: np.ndarray, q: float, c: float) -> np.ndarray:
    """Step-up procedure: with p_(1) <= ... <= p_(n), the hypotheses of the i* smallest p-values are called,
    i* the largest i with p_(i) <= q i / (n c)."""
    n = p.size
    out = np.zeros(n, dtype=bool)
    if n == 0:
        return out
    order = np.argsort(p, kind="stable")
    below = np.flatnonzero(p[order] <= q * np.arange(1, n + 1) / n / c)
    if below.size:
        out[order[:below[-1] + 1]] = True
    return out


def bh(p, q: float = Q_FDR) -> np.ndarray:
    """Benjamini-Hochberg at level ``q``: a bool array, True for the hypotheses called."""
    return _step_up(_p_values(p), _level(q), 1.0)


def by(p, q: float = Q_FDR) -> np.ndarray:
    """Benjamini-Yekutieli at level ``q``: BH with the thresholds divided by sum_{i <= n} 1/i."""
    p = _p_values(p)
    return _step_up(p, _level(q), float(np.sum(1.0 / np.arange(1, p.size + 1))) if p.size else 1.0)


def holm(p, level: float) -> np.ndarray:
    """Holm's step-down procedure at ``level``: with p_(1) <= ... <= p_(n), the hypothesis of p_(i) is called
    while (n - i + 1) p_(i) <= level, and none after the first that fails.  A level of 0 calls only p = 0."""
    p = _p_values(p)
    level = float(level)
    if not 0 <= level < 1:
        raise ValueError(f"the level must lie in [0, 1), not {level}")
    n = p.size
    out = np.zeros(n, dtype=bool)
    order = np.argsort(p, kind="stable")
    passed = (n - np.arange(n)) * p[order] <= level
    n_called = n if passed.all() else int(np.argmin(passed))
    out[order[:n_called]] = True
    return out


def _edge_ptr(edge_ptr, n: int) -> np.ndarray:
    ptr = np.asarray(edge_ptr)
    if ptr.ndim != 1 or ptr.size < 1 or ptr.dtype.kind not in "iu":
        raise ValueError("edge_ptr must be a one-dimensional integer array")
    if ptr[0] != 0 or ptr[-1] != n or np.any(np.diff(ptr) < 0):
        raise ValueError("edge_ptr must rise from 0 to the number of hypotheses")
    return ptr.astype(np.int64)


@dataclass(frozen=True, eq=False)
class Screen:
    """Outcome of the two-stage screen of one family: ``p_edge`` the stage-1 Bonferroni p-value per edge (NaN for
    an edge without a testable contrast, which is outside the family), ``selected`` the stage-1 selections per
    edge, ``calls`` the stage-2 calls, aligned with the p-values given, and ``level2`` = q R1 / |E| (NaN for an
    empty family)."""

    p_edge: np.ndarray
    selected: np.ndarray
    calls: np.ndarray
    level2: float

    @property
    def n_family(self) -> int:
        """|E|, the edges with at least one testable contrast."""
        return int(np.sum(~np.isnan(self.p_edge)))

    @property
    def n_selected(self) -> int:
        """R1, the stage-1 selections."""
        return int(np.sum(self.selected))


def screen(p_treat, edge_ptr, q: float = Q_FDR, stage1: str = "BH") -> Screen:
    """The two-stage interval-null screen of ``cond.screen_multiplicity`` on one family.

    ``p_treat`` holds the TREAT p-values of the testable contrasts only, edge by edge (the single test of an edge
    with two states once); the tests of edge i are ``p_treat[edge_ptr[i]:edge_ptr[i + 1]]``, and an edge with none
    is outside the family.  ``stage1`` is "BH" or, for the sensitivity, "BY"; stage 2 is Holm within each
    selected edge at level q R1 / |E| in both.
    """
    p = _p_values(p_treat, "p_treat")
    ptr = _edge_ptr(edge_ptr, p.size)
    q = _level(q)
    if stage1 not in ("BH", "BY"):
        raise ValueError(f"stage1 must be 'BH' or 'BY', not {stage1!r}")
    k = np.diff(ptr)
    inside = k > 0
    n_family = int(inside.sum())
    p_edge = np.full(k.size, np.nan)
    selected = np.zeros(k.size, dtype=bool)
    calls = np.zeros(p.size, dtype=bool)
    if n_family == 0:
        return Screen(p_edge, selected, calls, math.nan)
    # consecutive starts of the edges inside the family delimit their own tests (the others are empty)
    p_edge[inside] = np.minimum(1.0, k[inside] * np.minimum.reduceat(p, ptr[:-1][inside]))
    selected[inside] = bh(p_edge[inside], q) if stage1 == "BH" else by(p_edge[inside], q)
    level2 = q * int(selected.sum()) / n_family
    for e in np.flatnonzero(selected):
        calls[ptr[e]:ptr[e + 1]] = holm(p[ptr[e]:ptr[e + 1]], level2)
    return Screen(p_edge, selected, calls, level2)


def point_null(p_omnibus, q: float = Q_FDR) -> np.ndarray:
    """The point-null family of ``cond.screen_multiplicity``: BH at ``q`` over the HTZ omnibus p-values of a
    pair set, reported as 'any between-state difference'.  NaN marks an edge outside the family (no testable
    omnibus, or no testable contrast); the result is aligned with the input and False there."""
    p = np.asarray(p_omnibus, dtype=float)
    if p.ndim != 1:
        raise ValueError("p_omnibus must be one-dimensional")
    inside = ~np.isnan(p)
    out = np.zeros(p.size, dtype=bool)
    out[inside] = bh(p[inside], q)
    return out


# ----------------------------------------------------------------------------
# Truth flags and false-call counts (simulation)
# ----------------------------------------------------------------------------


class Counts(NamedTuple):
    """False calls V, calls D and the false-discovery proportion V / max(D, 1) of one family in one dataset."""

    V: int
    D: int
    fdp: float


def interval_null(delta, m: float = M_FISHER_Z) -> np.ndarray:
    """Truth flag of the meaningful hypothesis of each contrast: True when the true |delta| <= m (the interval
    null, boundary included; a value within ``NULL_TOL`` of m, such as 0.3 / 3 against 0.1, is on it)."""
    return np.abs(np.asarray(delta, dtype=float)) <= float(m) + NULL_TOL


def edge_null(null, edge_ptr) -> np.ndarray:
    """Truth flag of the stage-1 hypothesis of each edge: True when every hypothesis listed for the edge is null
    (the intersection that stage 1 tests, over the contrasts in the family); True for an edge without any."""
    null = np.asarray(null, dtype=bool)
    ptr = _edge_ptr(edge_ptr, null.size)
    alt = np.concatenate(([0], np.cumsum(~null)))
    return alt[ptr[1:]] == alt[ptr[:-1]]


def false_calls(calls, null) -> Counts:
    """V (calls on true nulls), D (calls) and FDP = V / max(D, 1), from the calls of a family and the truth flag
    of each of its hypotheses (``sim.cond_s4b``).  With every hypothesis null, V > 0 is the family-wise error."""
    calls = np.asarray(calls, dtype=bool)
    null = np.asarray(null, dtype=bool)
    if calls.shape != null.shape:
        raise ValueError("calls and null must have the same shape")
    v, d = int(np.sum(calls & null)), int(np.sum(calls))
    return Counts(v, d, v / max(d, 1))
