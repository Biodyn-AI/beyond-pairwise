"""Half-sample inference of component C2 (M7, M7c, M8 and M9) as pure functions of half estimates.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``): ``leadlag.m7`` (variance, reference, interval, p-value,
estimability, calls, M7c, reference sensitivities), ``leadlag.theta_s`` (M8), ``leadlag.secondary_estimands`` (M9),
``leadlag.half_samples`` and ``sim.leadlag_pseudotime_modes`` (which halves are stored), ``leadlag.donor_rule`` (the
M7c fallback), ``leadlag.confirmatory`` (BH within a lineage), ``sim.leadlag_methods`` (the comparator references),
``sim.leadlag_truth`` (coverage of a truth and the test of the null theta = truth) and ``shared.alpha``.

Nothing here reads a file, builds a stream label or draws a random number.  The inputs are arrays that other
modules produce: the full-data estimate of every pair, its estimates on the stored halves of one kind (donor halves
or cell halves), NaN where a half's estimate is undefined, and the factor r_h of every half.

Notation.  S stored halves of the kind in use; theta_h the estimate on half h (the caller gives it the pair's
full-data orientation); S' the halves with a finite theta_h and theta_bar their mean; theta_hat the full-data
estimate; n_d the cells of donor d with a finite full-data pseudotime.

* Factor (:func:`half_factor`).  A donor half that holds D_h of the D donors has r_h = D_h / (D - D_h), which is 1
  for even D; a cell half (M7c) with n_h of the run's n cells has r_h = n_h / (n - n_h).  For a statistic that is
  the mean of D donor values with sample variance s^2 (divisor D - 1), the mean of r_h (theta_h - theta_hat)^2 over
  all halves of one size is s^2 / D, the usual variance of that mean: the delete-half jackknife.
* Variance (:func:`half_variance`).  V = (1/S') sum_h r_h (theta_h - theta_bar)^2 over the halves with a finite
  theta_h.
* Estimability (:func:`min_finite_halves`).  A pair with S' < 0.9 S is 'not estimable': it gets no interval, no
  p-value and no call, and a flag.  The rules that count such a pair as not covered do so from the flag.
* References (:func:`reference_df`).  The reference of M7 is t with df = D_Kish - 1, D_Kish = (sum_d n_d)^2 /
  sum_d n_d^2; the comparators are t with D - 1 df, t with the Satterthwaite df (sum_d n_d^2)^2 / sum_d n_d^4 - 1,
  and the normal.  Every t df is floored at 1.
* Interval and tests (:func:`infer`).  theta_hat +- t_(df, 1 - alpha/2) sqrt(V); the two-sided p-value of
  theta = 0, 2 P(t_df > |theta_hat| / sqrt(V)); the p-value of any other null value (a truth) and whether the
  interval covers it, for every reference in one call.  A test rejects when p <= alpha, and an interval covers a
  value exactly when the test of that value at the same level does not reject it.
* Calls (:func:`bh_calls`).  BH at q = 0.05 over a family of pairs in which a pair that is not estimable enters
  with p = 1; 'lead' for a significant pair with theta_hat > 0, 'lag' for one with theta_hat < 0, 'undetermined'
  otherwise.  Calls use the reference of M7 only, and M7c is never called: both are the caller's to keep.
* M8 and M9 are this procedure applied to other arrays: :func:`infer` on the theta_S estimates is M8, on the
  Delta_half estimates it is M9, each with the half-sample variance of its own statistic and the df and reference
  of M7.  Nothing in this module is specific to theta_P.
* Design helpers: the number of distinct balanced donor halves of D donors and of the halves a design stores
  (:func:`n_balanced_halves`, :func:`n_design_halves`), the membership matrix of a list of donor halves, its check
  for complementary balanced pairs (:func:`half_design_problems`) and the factors of a design.

Arrays.  Halves are on axis 0 of the half estimates (or on the axis that ``half_axis`` names); the remaining axes
(pairs, or pairs x windows) are kept as they are, and the results of :func:`infer` that depend on the reference
carry the references on a new last axis.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy import special

from ..common import PRESPECIFIED
from ..cond.multiplicity import bh

ALPHA = float(PRESPECIFIED["shared"]["alpha"])      # two-sided tests at 0.05, intervals at 1 - ALPHA
Q_BH = 0.05                                         # leadlag.m7: 'BH at q = 0.05'
MIN_SHARE = (9, 10)                                 # leadlag.m7: a pair with S' < 0.9 S is not estimable
DF_FLOOR = 1.0                                      # leadlag.m7: 'df is floored at 1'
REFERENCES = ("kish", "donors", "satterthwaite", "normal")      # the first is the reference of M7, M8 and M9
KINDS = ("donor", "cell")
M7C_LABEL = "cell halves; donor-level variance not included"    # the label of M7c in leadlag.m7
LABELS = ("lead", "lag", "undetermined")


def _whole(x, name: str) -> np.ndarray:
    """``x`` as int64; a float is accepted when it holds whole numbers."""
    a = np.asarray(x)
    if a.dtype.kind in "iu":
        return a.astype(np.int64)
    if a.dtype.kind != "f" or not np.all(np.isfinite(a)) or np.any(a != np.round(a)):
        raise ValueError(f"{name} must hold whole numbers")
    return a.astype(np.int64)


# ----------------------------------------------------------------------------
# Factors r_h
# ----------------------------------------------------------------------------


def half_factor(size, total):
    """r_h = size / (total - size) of a half that holds ``size`` of ``total`` units (``leadlag.m7``).

    For a donor half the units are donors (D_h of D); for a cell half they are cells (n_h of the run's n cells:
    the cells that the half design splits, as the stored half summaries count them).  Exactly 1 for a half that
    holds half of the units.  Scalars give a float, arrays (broadcast) an array.
    """
    s, t = np.broadcast_arrays(_whole(size, "size"), _whole(total, "total"))
    if np.any(s <= 0) or np.any(s >= t):
        raise ValueError("a half holds at least one unit and leaves at least one out (0 < size < total)")
    out = s / (t - s)
    return float(out) if out.ndim == 0 else out


def factors_of_kind(kind: str, *, donors_half=None, donors=None, cells_half=None, cells=None):
    """The factors of halves of one ``kind``: 'donor' reads D_h and D, 'cell' reads n_h and n."""
    if kind == "donor":
        return half_factor(donors_half, donors)
    if kind == "cell":
        return half_factor(cells_half, cells)
    raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")


# ----------------------------------------------------------------------------
# Variance and estimability
# ----------------------------------------------------------------------------


def min_finite_halves(n_stored: int) -> int:
    """The smallest S' that leaves a pair estimable among S stored halves: the smallest integer >= 0.9 S (in
    exact integers), and at least 1, since V needs a half."""
    num, den = MIN_SHARE
    return max(1, -(-num * int(n_stored) // den))


class HalfVariance(NamedTuple):
    """V of ``leadlag.m7`` with its parts; arrays have the shape of the half estimates without the axis of the
    halves."""

    variance: np.ndarray        # V; NaN without a finite half
    mean: np.ndarray            # theta_bar, the mean of the finite half estimates
    n_finite: np.ndarray        # S'
    n_stored: int               # S
    enough: np.ndarray          # S' >= 0.9 S


def half_variance(theta_half, r, n_stored: int | None = None, half_axis: int = 0) -> HalfVariance:
    """V = (1/S') sum_h r_h (theta_h - theta_bar)^2 over the S' halves with a finite theta_h (``leadlag.m7``).

    ``theta_half``: the estimates on the halves of one kind, halves on axis ``half_axis`` (0; -1 for arrays of
    shape (pairs, halves)), NaN (or an infinite value) where the half's estimate is undefined; ``r``: one factor
    per half.  ``n_stored`` is S, the number of stored halves of the kind in use; by default the number of halves
    given.
    """
    t = np.asarray(theta_half, dtype=float)
    if t.ndim < 1:
        raise ValueError("theta_half needs an axis of halves")
    t = np.moveaxis(t, half_axis, 0)
    rr = np.asarray(r, dtype=float)
    if rr.shape != t.shape[:1]:
        raise ValueError("r must hold one factor per half")
    if rr.size and not (np.all(np.isfinite(rr)) and np.all(rr > 0)):
        raise ValueError("the factors r_h must be positive and finite")
    stored = t.shape[0] if n_stored is None else int(n_stored)
    if stored < t.shape[0]:
        raise ValueError("n_stored cannot be below the number of halves given")
    ok = np.isfinite(t)
    n = ok.sum(axis=0)
    low = np.min(np.where(ok, t, np.inf), axis=0, initial=np.inf)
    high = np.max(np.where(ok, t, -np.inf), axis=0, initial=-np.inf)
    with np.errstate(invalid="ignore", divide="ignore"):
        # equal half estimates have that value as their mean, so that their V is exactly 0 and not a rounding error
        mean = np.where(low == high, low, np.where(ok, t, 0.0).sum(axis=0) / n)
        dev = np.where(ok, t - mean, 0.0)
        var = np.tensordot(rr, dev * dev, axes=(0, 0)) / n
    return HalfVariance(np.asarray(var), np.asarray(mean), np.asarray(n), stored,
                        np.asarray(n >= min_finite_halves(stored)))


# ----------------------------------------------------------------------------
# References: Kish df, the comparator dfs and the normal
# ----------------------------------------------------------------------------


def donor_counts(donor, finite=None) -> np.ndarray:
    """n_d: the cells per donor, over the cells flagged in ``finite`` (those with a finite full-data pseudotime;
    all cells when it is None).  Donors in the sorted order of their ids; a donor without such a cell has no
    entry."""
    d = np.asarray(donor)
    if finite is not None:
        f = np.asarray(finite, dtype=bool)
        if f.shape != d.shape:
            raise ValueError("finite must flag every cell of donor")
        d = d[f]
    return np.unique(d, return_counts=True)[1].astype(np.int64)


def _positive_counts(counts) -> list[int]:
    c = _whole(counts, "counts").ravel().tolist()
    if any(x < 0 for x in c) or sum(c) <= 0:
        raise ValueError("donor cell counts are non-negative with a positive total")
    return [x for x in c if x > 0]


def kish_donors(counts) -> float:
    """D_Kish = (sum_d n_d)^2 / sum_d n_d^2 from the cells per donor (integer sums, one division)."""
    c = _positive_counts(counts)
    return sum(c) ** 2 / sum(x * x for x in c)


def satterthwaite_donors(counts) -> float:
    """(sum_d n_d^2)^2 / sum_d n_d^4 from the cells per donor; the Satterthwaite df is this minus 1."""
    c = _positive_counts(counts)
    return sum(x * x for x in c) ** 2 / sum(x ** 4 for x in c)


def floored_df(df: float) -> float:
    """``df`` floored at 1 (``leadlag.m7``)."""
    df = float(df)
    if math.isnan(df):
        raise ValueError("df is not a number")
    return max(df, DF_FLOOR)


def kish_df(d_kish: float) -> float:
    """The df of M7 from a Kish number of donors: D_Kish - 1, floored at 1 (8.07 gives 7.07)."""
    return floored_df(float(d_kish) - 1.0)


def reference_df(counts) -> dict[str, float]:
    """The df of every reference from the cells per donor, keyed by ``REFERENCES``: 'kish' D_Kish - 1 (M7, M8,
    M9), 'donors' D - 1 with D the donors that have a cell, 'satterthwaite' (sum n_d^2)^2 / sum n_d^4 - 1, each
    floored at 1, and 'normal' (infinite df)."""
    c = _positive_counts(counts)
    return {"kish": kish_df(kish_donors(c)), "donors": floored_df(len(c) - 1),
            "satterthwaite": floored_df(satterthwaite_donors(c) - 1.0), "normal": math.inf}


def _df(df) -> np.ndarray:
    d = np.asarray(df, dtype=float)
    if np.any(np.isnan(d)) or np.any(d <= 0):
        raise ValueError("a df is a positive number or infinite (the normal reference)")
    return np.maximum(d, DF_FLOOR)


def critical_value(df, alpha: float = ALPHA):
    """t_(df, 1 - alpha/2): the half-width of the interval in units of sqrt(V).  An infinite df is the normal
    reference; a finite df is floored at 1.  A scalar df gives a float, an array an array."""
    d = _df(df)
    tail = float(alpha) / 2.0
    if not 0 < tail < 0.5:
        raise ValueError(f"alpha must lie in (0, 1), not {alpha}")
    fin = np.isfinite(d)
    dt = np.where(fin, d, 1.0)
    c = special.stdtrit(dt, 1.0 - tail)
    # the library quantile is good to about 1e-11; two Newton steps on the upper tail bring it to rounding error
    log_const = special.gammaln((dt + 1) / 2) - special.gammaln(dt / 2) - 0.5 * np.log(dt * np.pi)
    for _ in range(2):
        c = c + (special.stdtr(dt, -c) - tail) / np.exp(log_const - (dt + 1) / 2 * np.log1p(c * c / dt))
    out = np.where(fin, c, special.ndtri(1.0 - tail))
    return float(out) if out.ndim == 0 else out


def two_sided_p(t, df):
    """2 P(T_df > |t|) for a t statistic (the normal law at an infinite df); broadcast over ``t`` and ``df``."""
    a = -np.abs(np.asarray(t, dtype=float))
    d = _df(df)
    fin = np.isfinite(d)
    out = 2.0 * np.where(fin, special.stdtr(np.where(fin, d, 1.0), a), special.ndtr(a))
    return float(out) if out.ndim == 0 else out


# ----------------------------------------------------------------------------
# Intervals, p-values, coverage
# ----------------------------------------------------------------------------


class Reference(NamedTuple):
    """The results of :func:`infer` under one reference (no reference axis)."""

    name: str
    df: float
    crit: float
    lower: np.ndarray
    upper: np.ndarray
    p: np.ndarray
    reject: np.ndarray
    p_null: np.ndarray | None
    reject_null: np.ndarray | None
    covers: np.ndarray | None


@dataclass(frozen=True, eq=False)
class Inference:
    """Half-sample inference of a batch of pairs (:func:`infer`).

    Arrays without a reference axis have the shape of ``estimate``: ``variance`` (V), ``se`` (sqrt V),
    ``mean_half`` (theta_bar), ``n_finite`` (S'), ``enough`` (S' >= 0.9 S) and ``estimable``.  Arrays with the
    references on the last axis, in the order of ``references``: ``lower`` and ``upper`` (the 1 - alpha interval),
    ``p`` (two-sided, of theta = 0), ``reject`` (p <= alpha) and, when a null value was given, ``p_null``,
    ``reject_null`` and ``covers``.  For a pair that is not estimable the limits and p-values are NaN and
    ``reject``, ``reject_null`` and ``covers`` are False; the same holds for ``p_null``, ``reject_null`` and
    ``covers`` where the null value is NaN.  ``df`` and ``crit`` hold one value per reference.
    """

    references: tuple[str, ...]
    alpha: float
    df: np.ndarray
    crit: np.ndarray
    estimate: np.ndarray
    variance: np.ndarray
    se: np.ndarray
    mean_half: np.ndarray
    n_finite: np.ndarray
    n_stored: int
    enough: np.ndarray
    estimable: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    p: np.ndarray
    reject: np.ndarray
    null: np.ndarray | None = None
    p_null: np.ndarray | None = None
    reject_null: np.ndarray | None = None
    covers: np.ndarray | None = None

    @property
    def no_estimate(self) -> np.ndarray:
        """Pairs without a finite full-data estimate: nothing to infer on (a failed full-data fit, or a pair to
        which the statistic does not apply), which is not the 'not estimable' of ``leadlag.m7``."""
        return ~np.isfinite(self.estimate)

    @property
    def not_estimable(self) -> np.ndarray:
        """Pairs that are 'not estimable' in the sense of ``leadlag.m7``: a finite full-data estimate with
        S' < 0.9 S, or with V = 0 at an estimate of 0."""
        return np.isfinite(self.estimate) & ~self.estimable

    def ref(self, reference: str | None = None) -> Reference:
        """The results under one reference; by default the first, the reference of the procedure."""
        k = 0 if reference is None else self.references.index(reference)

        def pick(a):
            return None if a is None else a[..., k]

        return Reference(self.references[k], float(self.df[k]), float(self.crit[k]), self.lower[..., k],
                         self.upper[..., k], self.p[..., k], self.reject[..., k], pick(self.p_null),
                         pick(self.reject_null), pick(self.covers))


def _references(df) -> tuple[tuple[str, ...], np.ndarray]:
    if isinstance(df, Mapping):
        names = tuple(str(k) for k in df)
        if not names:
            raise ValueError("df names no reference")
        return names, _df([df[k] for k in df])
    return REFERENCES[:1], _df([df])


def _p_of_value(diff: np.ndarray, se: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Two-sided p-values of the null 'the estimand equals the value', ``diff`` = estimate - value, with the
    references on a new last axis.  A difference of exactly 0 has p = 1 and a nonzero difference at V = 0 has
    p = 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.abs(diff) / se
    t = np.where(diff == 0, 0.0, t)
    return two_sided_p(t[..., None], df)


def infer(estimate, theta_half, r, df, *, null=None, alpha: float = ALPHA, n_stored: int | None = None,
          half_axis: int = 0) -> Inference:
    """The half-sample procedure of ``leadlag.m7`` for a batch of pairs, under every reference at once.

    ``estimate``: the full-data estimates theta_hat, any shape.  ``theta_half``: the estimates on the stored
    halves of one kind, of shape (halves,) + ``estimate.shape``, NaN where undefined; with ``half_axis`` = -1 of
    shape ``estimate.shape`` + (halves,).  ``r``: the factor of each half (:func:`half_factor`).  ``df``: a
    mapping from a reference name to its df, as :func:`reference_df` returns (an infinite df is the normal
    reference), or one number, the df of the reference of M7; a finite df is floored at 1.  ``null``: a value per
    pair (broadcast to ``estimate``), for instance the oriented truth s_hat A*, whose test and coverage are
    returned; NaN where a pair has none.  ``alpha``: the level of the tests; the interval has level 1 - alpha.
    ``n_stored``: S, by default the number of halves given.

    A pair is estimable when S' >= 0.9 S, its full-data estimate is finite, and it is not the degenerate case
    V = 0 with theta_hat = 0.  With V = 0 and a nonzero estimate the interval has width 0 and p = 0.  A pair
    whose full-data estimate is not finite has no result here; whether that is a failure of the full-data fit is
    read from ``estimate`` by the caller, and ``enough`` holds the rule S' >= 0.9 S alone.

    The same function is M8 on theta_S estimates and M9 on Delta_half estimates (``leadlag.theta_s``,
    ``leadlag.secondary_estimands``).
    """
    est = np.asarray(estimate, dtype=float)
    hv = half_variance(theta_half, r, n_stored, half_axis)
    if hv.variance.shape != est.shape:
        raise ValueError("theta_half must have the shape of estimate with one more axis, that of the halves")
    alpha = float(alpha)
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must lie in (0, 1), not {alpha}")
    names, dfs = _references(df)
    crit = np.atleast_1d(critical_value(dfs, alpha))
    var = hv.variance
    with np.errstate(invalid="ignore"):
        se = np.sqrt(var)
    estimable = hv.enough & np.isfinite(est) & np.isfinite(var) & ~((var == 0) & (est == 0))
    e = estimable[..., None]
    half_width = crit * se[..., None]
    lower = np.where(e, est[..., None] - half_width, np.nan)
    upper = np.where(e, est[..., None] + half_width, np.nan)
    p = np.where(e, _p_of_value(est, se, dfs), np.nan)
    with np.errstate(invalid="ignore"):
        reject = p <= alpha
    value = p_null = reject_null = covers = None
    if null is not None:
        value = np.array(np.broadcast_to(np.asarray(null, dtype=float), est.shape))
        tested = e & np.isfinite(value)[..., None]
        p_null = np.where(tested, _p_of_value(est - value, se, dfs), np.nan)
        with np.errstate(invalid="ignore"):
            reject_null = p_null <= alpha
        covers = tested & ~reject_null
    return Inference(names, alpha, dfs, crit, est, var, se, hv.mean, hv.n_finite, hv.n_stored, hv.enough,
                     estimable, lower, upper, p, reject, value, p_null, reject_null, covers)


# ----------------------------------------------------------------------------
# Calls
# ----------------------------------------------------------------------------


class Calls(NamedTuple):
    """BH calls of one family: ``significant`` (bool), ``label`` ('lead', 'lag' or 'undetermined'), ``p_family``
    (the p-values that entered BH, 1 for a pair that is not estimable) and ``n_family`` (the family size)."""

    significant: np.ndarray
    label: np.ndarray
    p_family: np.ndarray
    n_family: int


def bh_calls(p, estimate, estimable, q: float = Q_BH) -> Calls:
    """BH at ``q`` over one family of pairs, with the labels of ``leadlag.m7``.

    The family is every pair given (for M7 the lineage's evaluable pairs, for M8 its landmark pairs): a pair that
    is not estimable enters with p = 1, so the family size is the number of pairs given.  ``p``: the two-sided
    p-values of theta = 0 under the reference of M7 (ignored where ``estimable`` is False); ``estimate``: the
    full-data estimates, whose sign names a significant pair 'lead' (> 0) or 'lag' (< 0).  Every other pair,
    and every pair that is not estimable, is 'undetermined'.
    """
    pv = np.asarray(p, dtype=float)
    est = np.asarray(estimate, dtype=float)
    ok = np.asarray(estimable, dtype=bool)
    if pv.ndim != 1 or est.shape != pv.shape or ok.shape != pv.shape:
        raise ValueError("p, estimate and estimable must be one-dimensional and of one length")
    p_family = np.where(ok, pv, 1.0)
    if np.any(np.isnan(p_family)):
        raise ValueError("an estimable pair needs a p-value")
    significant = bh(p_family, q) & ok
    label = np.full(pv.shape, LABELS[2], dtype="<U12")
    label[significant & (est > 0)] = LABELS[0]
    label[significant & (est < 0)] = LABELS[1]
    return Calls(significant, label, p_family, int(pv.size))


# ----------------------------------------------------------------------------
# Half designs
# ----------------------------------------------------------------------------


def n_balanced_halves(n_donors: int) -> int:
    """The number of distinct balanced donor halves of D donors: the subsets of floor(D/2) donors and their
    complements, C(D, D/2) for even D and 2 C(D, (D - 1)/2) for odd D; 0 below two donors."""
    d = int(n_donors)
    if d < 2:
        return 0
    return math.comb(d, d // 2) * (1 if d % 2 == 0 else 2)


def n_design_halves(n_donors: int, n_halves: int) -> int:
    """The number of donor halves that a design of ``n_halves`` halves in complementary pairs stores
    (``leadlag.half_samples``: S = 200; ``sim.leadlag_pseudotime_modes``: 100): all distinct halves when no more
    than ``n_halves`` exist, otherwise ``n_halves`` (an odd request loses its last half)."""
    n = n_balanced_halves(n_donors)
    return n if n <= int(n_halves) else 2 * (int(n_halves) // 2)


def half_membership(halves: Sequence, donors: Sequence) -> np.ndarray:
    """The bool matrix (halves, donors) of a list of donor halves: True where the half holds the donor, columns
    in the order of ``donors``.  A half is a collection of donor ids or a mapping with the key 'donors'."""
    ids = list(donors)
    col = {d: j for j, d in enumerate(ids)}
    if len(col) != len(ids):
        raise ValueError("the donor ids must be distinct")
    out = np.zeros((len(halves), len(ids)), dtype=bool)
    for i, h in enumerate(halves):
        members = list(h["donors"] if isinstance(h, Mapping) else h)
        if len(set(members)) != len(members):
            raise ValueError(f"half {i} names a donor twice")
        for d in members:
            if d not in col:
                raise ValueError(f"half {i} holds an unknown donor {d!r}")
            out[i, col[d]] = True
    return out


def half_design_problems(halves: Sequence, donors: Sequence) -> list[str]:
    """What keeps a list of donor halves from being balanced halves in distinct complementary pairs; empty when
    nothing does.

    The halves are read in the order of the design, half a of a pair followed by its half b.  Checked per pair:
    the two halves are disjoint and together hold every donor; half a holds floor(D/2) donors; the pair occurs
    once (for even D a pair and its mirror image are one pair).
    """
    m = half_membership(halves, donors)
    n_halves, n_donors = m.shape
    problems = []
    if n_halves % 2:
        problems.append("an odd number of halves: the last half has no complement")
    seen: dict[frozenset, int] = {}
    for pair in range(n_halves // 2):
        a, b = m[2 * pair], m[2 * pair + 1]
        if (a & b).any() or not (a | b).all():
            problems.append(f"pair {pair}: the halves are not complementary")
        if int(a.sum()) != n_donors // 2 or int(b.sum()) != n_donors - n_donors // 2:
            problems.append(f"pair {pair}: not balanced (half a holds floor(D/2) donors)")
        key = frozenset((a.tobytes(), b.tobytes()))
        if key in seen:
            problems.append(f"pair {pair}: the same halves as pair {seen[key]}")
        else:
            seen[key] = pair
    return problems


def donor_design_factors(halves: Sequence, donors: Sequence) -> np.ndarray:
    """r_h = D_h / (D - D_h) of every half of a donor half design, in the order of ``halves``."""
    m = half_membership(halves, donors)
    return np.asarray(half_factor(m.sum(axis=1), m.shape[1]), dtype=float).reshape(m.shape[0])


def cell_design_factors(masks_a) -> np.ndarray:
    """r_h = n_h / (n - n_h) of the cell halves of a design given by the membership masks of its halves a, of
    shape (pairs, cells): the halves in the order a, b of pair 0, then a, b of pair 1 and so on (half b holds the
    cells outside half a), n the number of cells of the masks."""
    m = np.asarray(masks_a, dtype=bool)
    if m.ndim != 2:
        raise ValueError("masks_a must have the shape (pairs, cells)")
    n_a = m.sum(axis=1)
    sizes = np.column_stack([n_a, m.shape[1] - n_a]).ravel()
    return np.asarray(half_factor(sizes, m.shape[1]), dtype=float).reshape(sizes.size)
