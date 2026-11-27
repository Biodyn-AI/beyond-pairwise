"""C4 decisions from the kept bootstrap values: intervals, the two tests, SE^boot, Holm, outcomes and stability.

Keys followed (``PRESPECIFIED``): ``assoc.decision`` (order-statistic intervals, p_A and p_E, Holm over a family,
the outcome codes and their printed labels, the Monte Carlo stability label), ``assoc.bootstrap`` (the intervals
and p-values come from the B' kept replicates; SE^boot; a pair with more than 25 excluded replicates is not
assessable), ``assoc.kappa_se_rule`` (SE^boot is the half-width of the 90% percentile interval on z over 1.645)
and the application conditions of ``assoc.partial_rule`` (when the partial pair is tested).

Every function is a pure function of z*_b = fisher_z(rhohat*_b).  ``z`` is a one-dimensional array of the kept
values, or an array with the bootstrap replicates on the last axis and NaN for a replicate that is left out of the
pair's intervals (rel*_X <= 0 or rel*_Y <= 0, or an unusable lineage); B' is the number of values that are not
NaN.  A one-dimensional input gives scalars, a batch gives arrays over the leading axes.

* Intervals.  With z*_(i) the i-th order statistic of the B' kept values, the (1 - 2 alpha) interval is
  [z*_(k), z*_(B'+1-k)] with k = floor(alpha (B' + 1)) and the (1 - alpha) interval uses
  k' = floor(alpha (B' + 1) / 2) (k = 25 and k' = 12 at B' = 500).  The ranks are computed in integer arithmetic.
  A rank of 0 gives no interval (NaN limits).
* Tests.  p_A = min(1, 2 (1 + min(b_-, b_+)) / (B' + 1)) with b_- = #{z* <= 0} and b_+ = #{z* >= 0};
  p_E = (1 + max(#{z* <= -a}, #{z* >= a})) / (B' + 1) with a = atanh(Delta).  A claim is p <= level: association
  at alpha, equivalence at alpha and at alpha / 3.  Then p_E <= alpha exactly when the (1 - 2 alpha) interval lies
  inside (-a, a), and p_A <= alpha exactly when the (1 - alpha) interval excludes 0.
* SE^boot = (z*_(B'+1-k) - z*_(k)) / (2 x 1.645): the two limits of the (1 - 2 alpha) interval at alpha = 0.05 and
  the divisor as the keys print it.
* Holm over the pairs of a family, separately for the association and for the equivalence p-values; a pair that is
  not assessable enters with p = 1.
* Monte Carlo stability.  The deciding tail count of a test (min(b_-, b_+) or the larger equivalence tail, out of
  B') has a Clopper-Pearson 95% interval [l, u] for the tail probability; the p-value range is [l, u] for the TOST
  and [min(1, 2 l), min(1, 2 u)] for the association test (the p-value that B -> infinity would give).  A pair
  whose Holm decision at the lower end of the range of one of its two p-values differs from the decision at the
  upper end, the other pairs' p-values kept, is 'Monte Carlo-unstable'.

A p-value is a ratio of small integers, so two different values of a comparison differ by far more than
``P_TOL``; every comparison p <= level allows this tolerance, which makes the floating-point comparison agree with
the exact one (3 x (1 / 60) against 0.05).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

import numpy as np

from ..common import PRESPECIFIED
from ..sim.intervals import clopper_pearson

ALPHA = float(PRESPECIFIED["shared"]["alpha"])                           # 0.05
DELTA = float(PRESPECIFIED["shared"]["margins"]["assoc_Delta_rho"])      # 0.2, the primary equivalence margin
DELTAS = (0.1, DELTA, 0.3)             # the margins reported (0.1 and 0.3 lie outside the families)
Z_SE_BOOT = 1.645                      # SE^boot = (z*_(0.95) - z*_(0.05)) / (2 x 1.645), as printed
MAX_EXCLUDED = 25                      # more than 5% of the 500 replicates excluded: the pair is not assessable
PARTIAL_REL_MIN = 0.25                 # assoc.partial_rule: the smallest reliability simulated in arm B
STABILITY_LEVEL = 0.95                 # Clopper-Pearson level of the Monte Carlo stability range
P_TOL = 1e-12                          # see the module docstring

CODES = ("associated", "equivalent", "associated_within", "inconclusive", "not_assessable", "reported_untested")
LABELS = {
    "associated": "associated",
    "equivalent": "equivalent within +-Delta",
    "associated_within": "associated but within +-Delta",
    "inconclusive": "inconclusive",
    "not_assessable": "not assessable",
    "reported_untested": "reported, not tested",
}
STABLE, UNSTABLE, NO_TEST = "stable", "Monte Carlo-unstable", "none"


def _batch(z) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    if z.ndim == 0:
        raise ValueError("z needs the bootstrap replicates on its last axis")
    return z


def _out(a: np.ndarray, like: np.ndarray):
    """A scalar for a one-dimensional input ``like``, the array otherwise."""
    return a.item() if like.ndim == 1 else a


def leq(p, level):
    """p <= level for p-values that are ratios of small integers (tolerance ``P_TOL``)."""
    return np.asarray(p, dtype=float) <= np.asarray(level, dtype=float) + P_TOL


# ----------------------------------------------------------------------------
# Order-statistic intervals
# ----------------------------------------------------------------------------


def n_kept(z):
    """B', the number of kept bootstrap values (not NaN) on the last axis."""
    z = _batch(z)
    return _out(np.sum(~np.isnan(z), axis=-1), z)


def ranks(n, alpha: float = ALPHA):
    """``(k, k')`` = (floor(alpha (B' + 1)), floor(alpha (B' + 1) / 2)) for B' = ``n``, in integer arithmetic
    (alpha is read at its shortest decimal form, 0.05 = 1/20)."""
    a = Fraction(repr(float(alpha)))
    if not 0 < a < 1:
        raise ValueError(f"alpha must lie in (0, 1), not {alpha}")
    na = np.asarray(n)
    if na.dtype.kind not in "iu":
        raise ValueError("B' is an integer count")
    m = (na.astype(np.int64) + 1) * a.numerator
    k, k2 = m // a.denominator, m // (2 * a.denominator)
    return (int(k), int(k2)) if na.ndim == 0 else (k, k2)


def _sorted(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The values sorted on the last axis (NaN last) and B'."""
    return np.sort(z, axis=-1), np.sum(~np.isnan(z), axis=-1)


def _limits(zs: np.ndarray, n: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """z*_(k) and z*_(B'+1-k) from sorted values; NaN where k = 0."""
    ok = k >= 1
    lo_i = np.where(ok, k - 1, 0)[..., None]
    hi_i = np.where(ok, n - k, 0)[..., None]
    if zs.shape[-1] == 0:
        nan = np.full(n.shape, np.nan)
        return nan, nan.copy()
    lo = np.take_along_axis(zs, lo_i, axis=-1)[..., 0]
    hi = np.take_along_axis(zs, hi_i, axis=-1)[..., 0]
    return np.where(ok, lo, np.nan), np.where(ok, hi, np.nan)


def interval_tost(z, alpha: float = ALPHA):
    """The (1 - 2 alpha) interval ``(lo, hi)`` on the z scale: [z*_(k), z*_(B'+1-k)], k = floor(alpha (B' + 1));
    (NaN, NaN) when k = 0.  ``np.tanh`` of the limits is the printed interval of rho (90% at alpha = 0.05)."""
    z = _batch(z)
    zs, n = _sorted(z)
    lo, hi = _limits(zs, n, np.asarray(ranks(n, alpha)[0]))
    return _out(lo, z), _out(hi, z)


def interval_assoc(z, alpha: float = ALPHA):
    """The (1 - alpha) interval ``(lo, hi)`` on the z scale: [z*_(k'), z*_(B'+1-k')], k' = floor(alpha (B' + 1) / 2);
    (NaN, NaN) when k' = 0 (95% at alpha = 0.05)."""
    z = _batch(z)
    zs, n = _sorted(z)
    lo, hi = _limits(zs, n, np.asarray(ranks(n, alpha)[1]))
    return _out(lo, z), _out(hi, z)


def se_boot(z):
    """SE^boot = (z*_(B'+1-k) - z*_(k)) / (2 x 1.645) with the limits of the 90% interval (``interval_tost`` at
    alpha = 0.05); NaN without an interval."""
    lo, hi = interval_tost(z, ALPHA)
    return (hi - lo) / (2 * Z_SE_BOOT)


# ----------------------------------------------------------------------------
# Tail counts and p-values
# ----------------------------------------------------------------------------


def tail_counts(z, delta: float = DELTA):
    """``(B', c_A, c_E)``: the kept count, min(b_-, b_+) with b_- = #{z* <= 0} and b_+ = #{z* >= 0}, and
    max(#{z* <= -a}, #{z* >= a}) with a = atanh(delta): the deciding tail counts of the two tests."""
    z = _batch(z)
    a = _margin(delta)
    n = np.sum(~np.isnan(z), axis=-1)
    with np.errstate(invalid="ignore"):
        c_a = np.minimum(np.sum(z <= 0, axis=-1), np.sum(z >= 0, axis=-1))
        c_e = np.maximum(np.sum(z <= -a, axis=-1), np.sum(z >= a, axis=-1))
    return _out(n, z), _out(c_a, z), _out(c_e, z)


def _margin(delta: float) -> float:
    delta = float(delta)
    if not 0 < delta < 1:
        raise ValueError(f"the margin Delta must lie in (0, 1), not {delta}")
    return float(np.arctanh(delta))


def p_assoc_from_count(c, n):
    """p_A = min(1, 2 (1 + c) / (B' + 1)) for the tail count c = min(b_-, b_+) (c may be a non-integer bound)."""
    return np.minimum(1.0, 2.0 * (1.0 + np.asarray(c, dtype=float)) / (np.asarray(n, dtype=float) + 1.0))


def p_equiv_from_count(c, n):
    """p_E = (1 + c) / (B' + 1) for the larger equivalence tail count c."""
    return (1.0 + np.asarray(c, dtype=float)) / (np.asarray(n, dtype=float) + 1.0)


def p_assoc(z):
    """The association p-value p_A (null rho = 0) of the kept values."""
    zb = _batch(z)
    n, c_a, _ = tail_counts(zb)
    return _out(np.asarray(p_assoc_from_count(c_a, n)), zb)


def p_equiv(z, delta: float = DELTA):
    """The TOST p-value p_E (null |rho| >= delta) of the kept values."""
    zb = _batch(z)
    n, _, c_e = tail_counts(zb, delta)
    return _out(np.asarray(p_equiv_from_count(c_e, n)), zb)


# ----------------------------------------------------------------------------
# One pair: everything a record row needs
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class BootSummary:
    """Intervals and tests of one pair (or of a batch) from its kept bootstrap values.

    ``z_lo95``, ``z_hi95``: the (1 - alpha) interval on the z scale; ``z_lo90``, ``z_hi90``: the (1 - 2 alpha)
    interval; ``p_equiv`` has the margins ``deltas`` on its last axis.  Limits are NaN without an interval."""

    alpha: float
    deltas: tuple
    n_kept: np.ndarray | int
    z_lo95: np.ndarray | float
    z_hi95: np.ndarray | float
    z_lo90: np.ndarray | float
    z_hi90: np.ndarray | float
    p_assoc: np.ndarray | float
    p_equiv: np.ndarray
    se_boot: np.ndarray | float

    @property
    def lo95(self):
        """Lower limit of the (1 - alpha) interval of rho (tanh of the z limit)."""
        return np.tanh(self.z_lo95)

    @property
    def hi95(self):
        return np.tanh(self.z_hi95)

    @property
    def lo90(self):
        """Lower limit of the (1 - 2 alpha) interval of rho."""
        return np.tanh(self.z_lo90)

    @property
    def hi90(self):
        return np.tanh(self.z_hi90)

    def covered(self, z_truth):
        """True when the closed (1 - alpha) interval contains ``z_truth`` = atanh(truth); False without an
        interval."""
        zt = np.asarray(z_truth, dtype=float)
        with np.errstate(invalid="ignore"):
            out = (np.asarray(self.z_lo95) <= zt) & (zt <= np.asarray(self.z_hi95))
        return bool(out) if out.ndim == 0 else out

    def p_equiv_at(self, delta: float = DELTA):
        """p_E at one of the margins of ``deltas``."""
        i = [j for j, d in enumerate(self.deltas) if abs(d - float(delta)) < 1e-12]
        if not i:
            raise ValueError(f"the margin {delta} was not computed (margins {self.deltas})")
        return self.p_equiv[..., i[0]]

    def claim_assoc(self, level: float | None = None):
        """Association claim: p_A <= level (alpha by default)."""
        out = leq(self.p_assoc, self.alpha if level is None else level)
        return bool(out) if out.ndim == 0 else out

    def claim_equiv(self, delta: float = DELTA, level: float | None = None):
        """Equivalence claim at the margin ``delta``: p_E <= level (alpha by default; alpha / 3 for the first
        Holm step)."""
        out = leq(self.p_equiv_at(delta), self.alpha if level is None else level)
        return bool(out) if out.ndim == 0 else out


def summarise(z, alpha: float = ALPHA, deltas: Sequence[float] = DELTAS) -> BootSummary:
    """Intervals, p_A, p_E at every margin of ``deltas`` and SE^boot of the kept values ``z`` (one sort)."""
    zb = _batch(z)
    zs, n = _sorted(zb)
    k, k2 = ranks(n, alpha)
    lo90, hi90 = _limits(zs, n, np.asarray(k))
    lo95, hi95 = _limits(zs, n, np.asarray(k2))
    if abs(float(alpha) - ALPHA) < 1e-15:
        lo_se, hi_se = lo90, hi90
    else:
        lo_se, hi_se = _limits(zs, n, np.asarray(ranks(n, ALPHA)[0]))
    with np.errstate(invalid="ignore"):
        c_a = np.minimum(np.sum(zb <= 0, axis=-1), np.sum(zb >= 0, axis=-1))
        p_e = []
        for d in deltas:
            a = _margin(d)
            p_e.append(p_equiv_from_count(np.maximum(np.sum(zb <= -a, axis=-1), np.sum(zb >= a, axis=-1)), n))
    return BootSummary(alpha=float(alpha), deltas=tuple(float(d) for d in deltas), n_kept=_out(n, zb),
                       z_lo95=_out(lo95, zb), z_hi95=_out(hi95, zb), z_lo90=_out(lo90, zb), z_hi90=_out(hi90, zb),
                       p_assoc=_out(np.asarray(p_assoc_from_count(c_a, n)), zb), p_equiv=np.stack(p_e, axis=-1),
                       se_boot=_out((hi_se - lo_se) / (2 * Z_SE_BOOT), zb))


# ----------------------------------------------------------------------------
# Assessability conditions that the decision adds to those of the pilot
# ----------------------------------------------------------------------------


def exclusions_ok(n_relstar_any, n_lineage=0):
    """True when neither exclusion count of ``assoc.bootstrap`` exceeds 25 (5% of the 500 replicates)."""
    out = (np.asarray(n_relstar_any) <= MAX_EXCLUDED) & (np.asarray(n_lineage) <= MAX_EXCLUDED)
    return bool(out) if out.ndim == 0 else out


def partial_tested(partial_testable: bool, rel_x_resid: float, rel_y_resid: float, floor) -> bool:
    """Whether the partial (C, L) is tested (``assoc.partial_rule``): app.assoc_partial_testable is true and both
    residualised rel^ are >= max(app.assoc_reliability_floor, 0.25).  A floor of 'none' (or None) tests nothing."""
    if floor is None or (isinstance(floor, str) and floor == "none") or not bool(partial_testable):
        return False
    bound = max(float(floor), PARTIAL_REL_MIN)
    return bool(rel_x_resid >= bound and rel_y_resid >= bound)        # NaN compares False


# ----------------------------------------------------------------------------
# Holm, outcome codes, Monte Carlo stability
# ----------------------------------------------------------------------------


def holm_adjust(p) -> np.ndarray:
    """Holm-adjusted p-values: with p_(1) <= ... <= p_(m), that of p_(i) is the maximum over k <= i of
    min(1, (m - k + 1) p_(k)); the hypothesis is called when its adjusted p-value is <= the level."""
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or np.any(np.isnan(p)) or np.any(p < 0) or np.any(p > 1):
        raise ValueError("Holm needs a one-dimensional array of p-values in [0, 1]")
    m = p.size
    order = np.argsort(p, kind="stable")
    stepped = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = stepped
    return out


def outcome_code(assoc: bool, equiv: bool, assessable: bool = True, tested: bool = True) -> str:
    """The outcome code of a pair from its two Holm decisions (``assoc.decision``).

    A pair that is not assessable is 'not_assessable'; an assessable pair that is not tested (the partial (C, L)
    only) is 'reported_untested' and never takes one of the four tested codes."""
    if not assessable:
        return "not_assessable"
    if not tested:
        return "reported_untested"
    if assoc and equiv:
        return "associated_within"
    if assoc:
        return "associated"
    if equiv:
        return "equivalent"
    return "inconclusive"


def p_range(count, n, kind: str, level: float = STABILITY_LEVEL) -> tuple[float, float]:
    """The p-value range of a deciding tail count: with [l, u] the Clopper-Pearson interval of ``count`` out of
    ``n`` = B', (l, u) for the TOST (``kind`` = 'equiv') and (min(1, 2 l), min(1, 2 u)) for the association test
    (``kind`` = 'assoc')."""
    if kind not in ("assoc", "equiv"):
        raise ValueError(f"kind must be 'assoc' or 'equiv', not {kind!r}")
    lo, hi = clopper_pearson(count, n, level)
    if kind == "assoc":
        return min(1.0, 2.0 * lo), min(1.0, 2.0 * hi)
    return float(lo), float(hi)


@dataclass(frozen=True)
class FamilyOutcome:
    """The outcomes of the pairs of one Holm family, in the order given.

    ``p_assoc`` and ``p_tost``: the p-values that enter Holm (1 for a pair that is not assessable or not tested);
    ``p_assoc_holm`` and ``p_tost_holm``: the adjusted ones; ``assoc`` and ``equiv``: adjusted p <= alpha;
    ``code``, ``label`` and ``stability`` per pair."""

    alpha: float
    n_kept: np.ndarray
    p_assoc: np.ndarray
    p_tost: np.ndarray
    p_assoc_holm: np.ndarray
    p_tost_holm: np.ndarray
    assoc: np.ndarray
    equiv: np.ndarray
    code: tuple
    label: tuple
    stability: tuple


def _holm_call(p: np.ndarray, i: int, value: float, alpha: float) -> bool:
    """The Holm decision of hypothesis i when its p-value is ``value`` and the others stay."""
    q = p.copy()
    q[i] = min(1.0, max(0.0, value))
    return bool(leq(holm_adjust(q)[i], alpha))


def family_outcomes(z_pairs: Sequence, assessable: Sequence[bool], tested: Sequence[bool] | None = None,
                    alpha: float = ALPHA, delta: float = DELTA) -> FamilyOutcome:
    """Holm over the pairs of one family and the outcome of each pair (``assoc.decision``).

    ``z_pairs``: per pair, the bootstrap values z* (one-dimensional, NaN for a replicate left out; ignored, and
    may be None, for a pair that is not assessable); ``assessable``: per pair; ``tested``: per pair, False for a
    pair that is assessable but not tested (the partial (C, L) alone, as a family of one pair; True by default).
    Holm is applied to the association p-values and, separately, to the TOST p-values at the margin ``delta``,
    over all the pairs given; a pair that is not assessable, or not tested, enters with p = 1.

    Stability of a tested pair: for each of its two tests, the range of its p-value (:func:`p_range`) is put in
    place of the p-value, the other pairs' p-values kept; the pair is 'Monte Carlo-unstable' when the Holm
    decision of one of its tests at the lower end differs from that at the upper end, 'stable' otherwise, and
    'none' when it has no test."""
    m = len(z_pairs)
    if len(assessable) != m or (tested is not None and len(tested) != m):
        raise ValueError("one flag per pair")
    tested = [True] * m if tested is None else [bool(t) for t in tested]
    in_test = [bool(a) and t for a, t in zip(assessable, tested)]
    n = np.zeros(m, dtype=np.int64)
    c_a = np.zeros(m, dtype=np.int64)
    c_e = np.zeros(m, dtype=np.int64)
    p_a = np.ones(m)
    p_e = np.ones(m)
    for i in range(m):
        if not in_test[i]:
            continue
        z = np.asarray(z_pairs[i], dtype=float)
        if z.ndim != 1:
            raise ValueError("the bootstrap values of a pair are one-dimensional")
        n[i], c_a[i], c_e[i] = tail_counts(z, delta)
        if n[i] == 0:
            raise ValueError("a tested pair needs kept bootstrap values")
        p_a[i] = p_assoc_from_count(c_a[i], n[i])
        p_e[i] = p_equiv_from_count(c_e[i], n[i])
    adj_a, adj_e = holm_adjust(p_a), holm_adjust(p_e)
    sig_a = leq(adj_a, alpha) & np.asarray(in_test)
    sig_e = leq(adj_e, alpha) & np.asarray(in_test)
    codes, stab = [], []
    for i in range(m):
        codes.append(outcome_code(bool(sig_a[i]), bool(sig_e[i]), bool(assessable[i]), tested[i]))
        if not in_test[i]:
            stab.append(NO_TEST)
            continue
        unstable = False
        for p, c, kind in ((p_a, c_a[i], "assoc"), (p_e, c_e[i], "equiv")):
            lo, hi = p_range(int(c), int(n[i]), kind)
            unstable = unstable or (_holm_call(p, i, lo, alpha) != _holm_call(p, i, hi, alpha))
        stab.append(UNSTABLE if unstable else STABLE)
    return FamilyOutcome(alpha=float(alpha), n_kept=n, p_assoc=p_a, p_tost=p_e, p_assoc_holm=adj_a,
                         p_tost_holm=adj_e, assoc=sig_a, equiv=sig_e, code=tuple(codes),
                         label=tuple(LABELS[c] for c in codes), stability=tuple(stab))
