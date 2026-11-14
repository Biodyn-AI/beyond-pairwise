"""Monte Carlo intervals of ``shared.mc_interval``, its count tables and half-up decimal rounding.

``shared.mc_interval`` fixes the 95% interval of every simulated or real-data rate.  This module implements its
interval clauses; the simulation stages, ``decisions switches`` and the committed arithmetic test
(``tests/sagmb/test_sim_arithmetic.py``) share it.

* :func:`clopper_pearson`: x events in n independent replicates or draws take the two-sided interval
  [B(0.025; x, n - x + 1), B(0.975; x + 1, n - x)], B(q; a, b) the q quantile of the Beta(a, b) law, with lower
  limit 0 at x = 0 and upper limit 1 at x = n.  x and n may be non-integer (the Korn-Graubard x_eff and n_eff).
* :func:`max_passing_count` and :func:`min_vetoing_count`: per n, the largest count whose upper limit is <= a
  threshold (the pass of a named cell, sim.switch_rules (iii)) and the smallest count whose lower limit exceeds it
  (a veto); -1 and n + 1 when there is none (n = 0 has no interval, so neither); :func:`passing_table` and
  :func:`vetoing_table` give them for n = 0, ..., n_max.
* :func:`korn_graubard`: a rate pooled over the tests of each replicate (x_r events among its m_r decided tests),
  p_hat = sum_r x_r / N with N = sum_r m_r, takes the Clopper-Pearson interval at the effective size
  n_eff = min(N, p_hat (1 - p_hat) / v_hat), v_hat = R_+/(R_+ - 1) sum_r (x_r - p_hat m_r)^2 / N^2 over the R_+
  replicates (draws, clusters) with m_r >= 1, at x_eff = p_hat n_eff; n_eff = min(N, R_+) when p_hat is 0 or 1;
  no interval when N = 0 or R_+ < 2 (such a veto cell does not veto).  The design effect N / n_eff is reported next
  to it.  :func:`kg_effective_size` and :func:`kg_limits` are the same rule on arrays of pools, for Monte Carlo
  draws of many pools at once, from N, sum x_r, R_+ and sum_r (x_r - p_hat m_r)^2.
* :func:`kg_df_factor`: the Korn-Graubard degrees-of-freedom correction (z_0.975 / t_(0.975, C - 1))^2 of named
  exception (3), a pooled real-data placebo rate with C = R_+ < 30 clusters (``df_correction=True``); the
  uncorrected interval is kept next to the corrected one.  No other pooled interval takes it.
* :func:`bradley_probabilities`: the probability of each label of ``shared.bradley_rule`` for a method of a given
  true size at n decided replicates (the 'P(calibrated | size 0.05)' that every simulation table prints).
* :func:`mean_interval` and :func:`rmse_interval`: mean +- 1.96 SD / sqrt(n) (bias, mean interval width) and the
  square roots of the limits of that interval of the squared errors, its lower limit floored at 0 (RMSE).
* :func:`round_half_up` and :func:`half_up_interval`: decimal rounding of an unrounded value, ties away from zero,
  never ``round()`` on a float, and the set of values that round to a printed figure.

The replicate-bootstrap percentile intervals of the key (``.mcboot`` streams) are not implemented here: they need
the stream grammar of ``sim.streams`` and belong to the stages that resample.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from numbers import Integral, Rational

import numpy as np
from scipy import special, stats

LEVEL = 0.95
DF_CLUSTER_LIMIT = 30          # exception (3): the df correction applies to C < 30 clusters
Z_MEAN = 1.96                  # 'mean +- 1.96 SD / sqrt(n)' as the key writes it


def _quantiles(level: float) -> tuple[float, float]:
    """(lower, upper) Beta quantile levels of a two-sided interval; exact decimals (0.025 and 0.975 at 95%)."""
    lev = Fraction(repr(float(level)))
    if not 0 < lev < 1:
        raise ValueError(f"level must be in (0, 1), not {level}")
    q = (1 - lev) / 2
    return float(q), float(1 - q)


def _out(a: np.ndarray, scalar: bool):
    return float(a) if scalar else a


# ----------------------------------------------------------------------------
# Clopper-Pearson
# ----------------------------------------------------------------------------


def clopper_pearson(x, n, level: float = LEVEL):
    """Two-sided Clopper-Pearson interval ``(lower, upper)`` of x events in n trials by Beta quantiles.

    Lower limit 0 at x = 0 and upper limit 1 at x = n; non-integer x and n are allowed (Korn-Graubard).  Scalars
    give floats, arrays (broadcast) give arrays.  n must be positive and 0 <= x <= n: a cell with n = 0 has no
    interval, and the caller states it as such.
    """
    scalar = np.ndim(x) == 0 and np.ndim(n) == 0
    xa, na = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(n, dtype=float))
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(na))):
        raise ValueError("clopper_pearson needs finite x and n")
    if np.any(na <= 0):
        raise ValueError("clopper_pearson needs n > 0 (n = 0 has no interval)")
    if np.any(xa < 0) or np.any(xa > na):
        raise ValueError("clopper_pearson needs 0 <= x <= n")
    q_lo, q_hi = _quantiles(level)
    pos, below = xa > 0, xa < na
    lower = np.where(pos, special.betaincinv(np.where(pos, xa, 1.0), na - xa + 1.0, q_lo), 0.0)
    upper = np.where(below, special.betaincinv(xa + 1.0, np.where(below, na - xa, 1.0), q_hi), 1.0)
    return _out(lower, scalar), _out(upper, scalar)


def _counts(n) -> tuple[np.ndarray, bool]:
    na = np.asarray(n)
    if na.dtype.kind not in "iu":
        if not np.all(np.isfinite(na)) or np.any(na != np.round(na)):
            raise ValueError("count tables need integer n")
        na = na.astype(np.int64)
    if np.any(na < 0):
        raise ValueError("count tables need n >= 0")
    return na.astype(np.int64), na.ndim == 0


def max_passing_count(n, threshold: float, level: float = LEVEL):
    """The largest x in [0, n] whose Clopper-Pearson upper limit is <= ``threshold``; -1 when none (n = 0 too).

    The upper limit increases with x, so a bisection over x finds the boundary for every n at once.
    """
    na, scalar = _counts(n)
    lo = np.full(na.shape, -1, dtype=np.int64)          # invariant: x <= lo passes (lo = -1: none checked yet)
    hi = np.where(na > 0, na + 1, 0)                    # invariant: x >= hi fails (n = 0: nothing to search)
    while True:
        act = hi - lo > 1
        if not act.any():
            break
        mid = (lo + hi) // 2
        _, up = clopper_pearson(mid[act], na[act], level)
        ok = np.zeros(na.shape, dtype=bool)
        ok[act] = np.asarray(up) <= threshold
        lo = np.where(act & ok, mid, lo)
        hi = np.where(act & ~ok, mid, hi)
    return int(lo) if scalar else lo


def min_vetoing_count(n, threshold: float, level: float = LEVEL):
    """The smallest x in [0, n] whose Clopper-Pearson lower limit is > ``threshold``; n + 1 when none (n = 0 too)."""
    na, scalar = _counts(n)
    lo = np.where(na > 0, -1, na)                       # invariant: x <= lo does not veto
    hi = na + 1                                         # invariant: x >= hi vetoes
    while True:
        act = hi - lo > 1
        if not act.any():
            break
        mid = (lo + hi) // 2
        low, _ = clopper_pearson(mid[act], na[act], level)
        veto = np.zeros(na.shape, dtype=bool)
        veto[act] = np.asarray(low) > threshold
        hi = np.where(act & veto, mid, hi)
        lo = np.where(act & ~veto, mid, lo)
    return int(hi) if scalar else hi


def passing_table(n_max: int, threshold: float, level: float = LEVEL) -> np.ndarray:
    """``max_passing_count`` for n = 0, ..., n_max (index n)."""
    return max_passing_count(np.arange(int(n_max) + 1), threshold, level)


def vetoing_table(n_max: int, threshold: float, level: float = LEVEL) -> np.ndarray:
    """``min_vetoing_count`` for n = 0, ..., n_max (index n)."""
    return min_vetoing_count(np.arange(int(n_max) + 1), threshold, level)


def bradley_probabilities(n: int, size: float, band: tuple[float, float], level: float = LEVEL) -> dict:
    """P(label | true size ``size``) at n decided replicates under ``shared.bradley_rule`` with the calibration band
    ``band`` = (lo, hi): 'calibrated' if the interval lies in [lo, hi], 'anti-conservative' if its lower limit is
    > hi, 'conservative' if its upper limit is < lo, 'unclear' otherwise (exact binomial sum over the counts)."""
    n = int(n)
    if n <= 0:
        raise ValueError("bradley_probabilities needs n > 0")
    b_lo, b_hi = band
    x = np.arange(n + 1)
    low, up = clopper_pearson(x, n, level)
    pmf = stats.binom.pmf(x, n, size)
    cal = (low >= b_lo) & (up <= b_hi)
    anti = low > b_hi
    cons = up < b_lo
    out = {"calibrated": float(pmf[cal].sum()), "anti-conservative": float(pmf[anti].sum()),
           "conservative": float(pmf[cons].sum())}
    out["unclear"] = float(pmf[~(cal | anti | cons)].sum())
    return out


# ----------------------------------------------------------------------------
# Korn-Graubard pooled rates
# ----------------------------------------------------------------------------


def kg_df_factor(clusters, level: float = LEVEL):
    """(z_q / t_(q, C - 1))^2 at q = 0.975 (95%): the df correction of exception (3); C >= 2 clusters."""
    ca = np.asarray(clusters, dtype=float)
    if np.any(ca < 2) or not np.all(np.isfinite(ca)):
        raise ValueError("kg_df_factor needs C >= 2 clusters (no interval below 2)")
    _, q = _quantiles(level)
    f = (stats.norm.ppf(q) / stats.t.ppf(q, ca - 1.0)) ** 2
    return float(f) if ca.ndim == 0 else f


def kg_effective_size(n_tests, events, clusters, sum_sq):
    """Korn-Graubard n_eff of pooled rates (arrays broadcast), NaN where there is no interval (N = 0 or R_+ < 2).

    ``n_tests`` = N = sum_r m_r, ``events`` = sum_r x_r, ``clusters`` = R_+ (replicates with m_r >= 1) and
    ``sum_sq`` = sum_r (x_r - p_hat m_r)^2 over them.  n_eff = min(N, p_hat (1 - p_hat) / v_hat) with
    v_hat = R_+/(R_+ - 1) sum_sq / N^2 (N where v_hat = 0), and min(N, R_+) where p_hat is 0 or 1.
    """
    N, X, R, S = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (n_tests, events, clusters, sum_sq)))
    ok = (N > 0) & (R >= 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(N > 0, X / np.where(N > 0, N, 1.0), np.nan)
        v = np.where(R >= 2, R / np.where(R >= 2, R - 1.0, 1.0) * S / np.where(N > 0, N, 1.0) ** 2, np.nan)
        inner = np.where(v > 0, p * (1.0 - p) / np.where(v > 0, v, 1.0), np.inf)
        n_eff = np.where((p == 0) | (p == 1), np.minimum(N, R), np.minimum(N, inner))
    n_eff = np.where(ok, n_eff, np.nan)
    return float(n_eff) if n_eff.ndim == 0 else n_eff


def kg_limits(n_tests, events, clusters, sum_sq, level: float = LEVEL, df_correction: bool = False):
    """``(lower, upper, n_eff)`` of pooled rates (arrays broadcast; NaN where there is no interval).

    With ``df_correction`` (exception (3)) every pool with R_+ < 30 takes n_eff (z / t_(R_+ - 1))^2; the returned
    n_eff is the one of the interval in force.  x_eff = p_hat n_eff (non-integer Beta arguments).
    """
    n_eff = np.asarray(kg_effective_size(n_tests, events, clusters, sum_sq), dtype=float)
    N, X, R = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (n_tests, events, clusters)))
    N, X, R = (np.broadcast_to(a, n_eff.shape) for a in (N, X, R))
    ok = np.isfinite(n_eff)
    if df_correction:
        small = ok & (R < DF_CLUSTER_LIMIT)
        if small.any():
            n_eff = n_eff.copy()
            n_eff[small] = n_eff[small] * np.asarray(kg_df_factor(R[small], level))
    lower = np.full(n_eff.shape, np.nan)
    upper = np.full(n_eff.shape, np.nan)
    if ok.any():
        p = X[ok] / N[ok]
        lo, up = clopper_pearson(p * n_eff[ok], n_eff[ok], level)
        lower[ok], upper[ok] = lo, up
    if n_eff.ndim == 0:
        return float(lower), float(upper), float(n_eff)
    return lower, upper, n_eff


@dataclass(frozen=True)
class PooledRate:
    """A rate pooled over the tests of each replicate, with its Korn-Graubard interval (``shared.mc_interval``)."""
    n_tests: int                        # N = sum_r m_r
    events: int                         # sum_r x_r
    clusters: int                       # R_+: replicates, draws or clusters with m_r >= 1
    rate: float | None                  # p_hat (None at N = 0)
    n_eff: float | None                 # effective size of the interval in force (None: no interval)
    x_eff: float | None
    lower: float | None
    upper: float | None
    design_effect: float | None         # N / n_eff of the uncorrected Korn-Graubard size
    df_factor: float                    # (z / t_(C - 1))^2 under exception (3), else 1
    n_eff_uncorrected: float | None
    lower_uncorrected: float | None
    upper_uncorrected: float | None
    reason: str                         # why there is no interval ('' when there is one)

    @property
    def has_interval(self) -> bool:
        return self.lower is not None


def korn_graubard(x_r, m_r, level: float = LEVEL, df_correction: bool = False) -> PooledRate:
    """The pooled rate of replicates with ``x_r`` events among ``m_r`` decided tests, with its interval.

    Replicates with m_r = 0 are allowed and do not count in R_+.  ``df_correction`` applies named exception (3)
    (a pooled real-data placebo rate, C = R_+ < 30): the interval in force uses the corrected n_eff, and the
    uncorrected interval is kept next to it.
    """
    x = np.asarray(x_r, dtype=float).ravel()
    m = np.asarray(m_r, dtype=float).ravel()
    if x.shape != m.shape:
        raise ValueError("x_r and m_r need the same length")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(m))) or np.any(x != np.round(x)) or \
            np.any(m != np.round(m)):
        raise ValueError("x_r and m_r are counts")
    if np.any(x < 0) or np.any(x > m):
        raise ValueError("korn_graubard needs 0 <= x_r <= m_r")
    N, X = int(m.sum()), int(x.sum())
    used = m >= 1
    R = int(used.sum())
    if N == 0:
        return PooledRate(N, X, R, None, None, None, None, None, None, 1.0, None, None, None,
                          "no tests (N = 0)")
    p = X / N
    if R < 2:
        return PooledRate(N, X, R, p, None, None, None, None, None, 1.0, None, None, None,
                          f"fewer than 2 replicates with a test (R_+ = {R})")
    ss = float(np.sum((x[used] - p * m[used]) ** 2))
    n0 = float(kg_effective_size(N, X, R, ss))
    lo0, up0 = clopper_pearson(p * n0, n0, level)
    factor = kg_df_factor(R, level) if df_correction and R < DF_CLUSTER_LIMIT else 1.0
    n1 = n0 * factor
    lo1, up1 = clopper_pearson(p * n1, n1, level) if factor != 1.0 else (lo0, up0)
    return PooledRate(N, X, R, p, n1, p * n1, lo1, up1, N / n0, factor, n0, lo0, up0, "")


# ----------------------------------------------------------------------------
# Means of replicate values
# ----------------------------------------------------------------------------


def mean_interval(values) -> tuple[float, float, float]:
    """``(mean, lower, upper)`` = mean +- 1.96 SD / sqrt(n) of replicate values (SD with n - 1; n >= 2)."""
    v = np.asarray(values, dtype=float).ravel()
    if v.size < 2 or not np.all(np.isfinite(v)):
        raise ValueError("mean_interval needs at least 2 finite values")
    mu = float(v.mean())
    half = Z_MEAN * float(v.std(ddof=1)) / math.sqrt(v.size)
    return mu, mu - half, mu + half


def rmse_interval(errors) -> tuple[float, float, float]:
    """``(rmse, lower, upper)``: the square roots of the MSE and of the limits of its mean interval (the squared
    errors' mean +- 1.96 SD / sqrt(n)), the lower limit floored at 0."""
    mse, lo, up = mean_interval(np.square(np.asarray(errors, dtype=float)))
    return math.sqrt(mse), math.sqrt(max(lo, 0.0)), math.sqrt(up)


# ----------------------------------------------------------------------------
# Half-up decimal rounding
# ----------------------------------------------------------------------------


def as_fraction(value) -> Fraction:
    """The exact rational value of an unrounded number.

    Integers, ``Fraction`` and ``Decimal`` are exact; a float is read at its shortest round-trip decimal
    (``repr``), the decimal that identifies it, so that a computed 0.125 or 31/2000 rounds as the decimal it
    prints; a string is a decimal literal (thousands commas allowed).  Booleans and non-finite values are refused.
    """
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("a boolean is not a number to round")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (Integral, np.integer)):
        return Fraction(int(value))
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"cannot round {value}")
        return Fraction(value)
    if isinstance(value, Rational):
        return Fraction(value.numerator, value.denominator)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        if not math.isfinite(f):
            raise ValueError(f"cannot round {f}")
        return Fraction(Decimal(repr(f)))
    if isinstance(value, str):
        d = Decimal(value.strip().replace(",", ""))
        if not d.is_finite():
            raise ValueError(f"cannot round {value!r}")
        return Fraction(d)
    raise TypeError(f"cannot round a {type(value).__name__}")


def as_resolution(resolution) -> Decimal:
    """A positive resolution as a ``Decimal`` (a float at its repr; a fraction only with a finite decimal)."""
    if isinstance(resolution, Decimal):
        r = resolution
    elif isinstance(resolution, Fraction):
        r = Decimal(resolution.numerator) / Decimal(resolution.denominator)
        if Fraction(r) != resolution:
            raise ValueError(f"resolution {resolution} has no finite decimal")
    elif isinstance(resolution, (float, np.floating)):
        r = Decimal(repr(float(resolution)))
    else:
        r = Decimal(str(resolution).strip().replace(",", ""))
    if not r.is_finite() or r <= 0:
        raise ValueError(f"a resolution must be positive, not {resolution!r}")
    return r


def round_half_up(value, resolution) -> Decimal:
    """``value`` rounded to the nearest multiple of ``resolution`` (e.g. ``'0.01'``, ``1``, ``100``), ties away from
    zero (``decimal.ROUND_HALF_UP``), in exact rational arithmetic on the unrounded value (:func:`as_fraction`).

    0.125 -> 0.13 at 0.01 (``round`` gives 0.12); a value is rounded once, from its unrounded form, never from an
    earlier rounding (0.01546 -> 0.015 at 0.001, not 0.0155 -> 0.016).
    """
    r = as_resolution(resolution)
    q = as_fraction(value) / Fraction(r)
    k = math.floor(q + Fraction(1, 2)) if q >= 0 else -math.floor(-q + Fraction(1, 2))
    return Decimal(k) * r


def half_up_interval(printed, resolution) -> tuple[Fraction, Fraction, bool, bool]:
    """``(lo, hi, lo_closed, hi_closed)``: the values that :func:`round_half_up` maps to ``printed``.

    [p - r/2, p + r/2) for p > 0, (p - r/2, p + r/2] for p < 0 and (-r/2, r/2) for p = 0; ``printed`` must be a
    multiple of the resolution.
    """
    p = as_fraction(printed)
    r = Fraction(as_resolution(resolution))
    if (p / r).denominator != 1:
        raise ValueError(f"{printed} is not a multiple of the resolution {resolution}")
    h = r / 2
    if p > 0:
        return p - h, p + h, True, False
    if p < 0:
        return p - h, p + h, False, True
    return -h, h, False, False
