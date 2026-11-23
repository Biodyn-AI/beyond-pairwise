"""The leave-one-donor-out jackknife interval of a C3 statistic: Kish number, variance components, interval.

Pure functions of arrays; the pipeline supplies the fold estimates and the null terms.  Key followed
(``PRESPECIFIED`` of ``sagmb.common``): ``motifs.jackknife``; the two statistics are the estimands E2 and E3 of
``motifs.estimands``.

Notation.  D donors, fold -d = the cells without donor d.  theta_hat is the full-data estimate, theta_(-d) the
estimate of fold -d and theta_bar the mean of the D fold estimates.  The data-level null (N4) is simulated with
common random numbers: replicate b uses one draw in every fold, so the Monte Carlo errors of the D fold estimates
are correlated, and the part of the jackknife sum that is Monte Carlo noise is estimated from the replicates.

* Null term y_bd of replicate b in fold d (:func:`y_theta_cal`, :func:`y_theta`).  theta^cal: y = log(Tri* /
  E_N3b[Tri | G*]), whose mean over b is the null part of the estimate.  theta: y = Tri* / (the mean over b of
  Tri*), a ratio and not a log, because the null part of theta is the log of a mean: by the delta method the
  variance of log(mean_b Tri*_b) is the variance of this ratio divided by the number of replicates.
* V_J = (D - 1)/D sum_d (theta_(-d) - theta_bar)^2 (:func:`v_jackknife`).
* V_MC = (D - 1)/D x [1 / (B_fold (B_fold - 1))] x sum_b sum_d (r_bd - mean over d of r_bd)^2, with r_bd = y_bd -
  the mean over b of y_bd (:func:`v_mc`); v = B_fold V_MC, the per-dataset budget quantity that does not depend
  on B_fold.
* V_MC^g = (D - 1)^2/D x mean_d (c_d^2 / B_g,d), theta^cal only (:func:`v_mc_graph`): c_d^2 is the variance of
  Tri_g / mean_g Tri_g over the fold's B_g,d graph-null graphs, whose streams differ between folds.
* V = max(V_J - V_MC - V_MC^g, V_J/2) + s_y^2/B_full + c_0^2/B_g,0, with s_y^2 the variance of the null term y_b
  over the B_full full-data replicates and c_0^2/B_g,0 the graph-null term of the full data (theta^cal only).
  The interval is flagged when V_MC + V_MC^g > V_J/2, that is when the floor V_J/2 is in force.
* 95% interval theta_hat +- t_(df, 0.975) sqrt(V), df = floor(D_Kish) - 1, D_Kish = 1 / sum_d w_d^2 over the donor
  cell shares w_d (:func:`kish`, :func:`df_kish`); the interval at df = D - 1 is returned next to it for
  comparison.

Variances over replicates or graphs (s_y^2, c^2) are sample variances with divisor one less than their number.
A non-finite input (a zero triangle count under a log, a failed fold) gives a non-finite interval and no
exception; a wrong shape is an error.
"""
from __future__ import annotations

import math
import operator
from collections.abc import Iterable
from fractions import Fraction
from typing import NamedTuple

import numpy as np
from scipy import stats

LEVEL = 0.95


# ----------------------------------------------------------------------------
# Kish effective number of donors
# ----------------------------------------------------------------------------


def _count(value) -> int:
    if isinstance(value, (float, np.floating)):
        if not float(value).is_integer():
            raise ValueError(f"a cell count is an integer, not {value!r}")
        return int(value)
    return operator.index(value)


def kish(counts: Iterable) -> Fraction:
    """D_Kish = 1 / sum_d w_d^2 over the donor cell shares w_d = n_d / n, from the cells per donor ``counts``, in
    exact rational arithmetic: n^2 / sum_d n_d^2.  A donor without cells adds nothing."""
    c = [_count(x) for x in np.asarray(counts).ravel().tolist()]
    if any(x < 0 for x in c) or sum(c) <= 0:
        raise ValueError("kish needs non-negative cell counts with a positive total")
    return Fraction(sum(c) ** 2, sum(x * x for x in c))


def df_kish(counts: Iterable) -> int:
    """The degrees of freedom of the interval, floor(D_Kish) - 1."""
    return math.floor(kish(counts)) - 1


# ----------------------------------------------------------------------------
# Null terms
# ----------------------------------------------------------------------------


def y_theta(tri) -> np.ndarray:
    """The null term of theta: Tri*_b / (the mean over b of Tri*_b).  ``tri``: the replicate triangle counts,
    ``(B,)`` for the full data or ``(B, D)`` for the folds (replicates in rows; the mean is taken within each
    fold).  A zero mean gives non-finite values."""
    t = np.asarray(tri, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return t / t.mean(axis=0)


def y_theta_cal(tri, null_mean) -> np.ndarray:
    """The null term of theta^cal: log(Tri*_b / E_N3b[Tri | G*_b]), with ``null_mean`` the mean of Tri over the
    inner graph-null graphs of each replicate network; arrays ``(B,)`` or ``(B, D)``.  A zero count gives a
    non-finite value."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.asarray(tri, dtype=float) / np.asarray(null_mean, dtype=float))


# ----------------------------------------------------------------------------
# Variance components
# ----------------------------------------------------------------------------


def v_jackknife(theta_fold) -> float:
    """V_J = (D - 1)/D sum_d (theta_(-d) - theta_bar)^2 over the D fold estimates."""
    t = np.asarray(theta_fold, dtype=float).ravel()
    D = t.size
    if D < 2:
        raise ValueError("a jackknife needs at least 2 folds")
    with np.errstate(invalid="ignore"):
        return float((D - 1) / D * np.sum((t - t.mean()) ** 2))


def v_mc(y_fold) -> float:
    """The Monte Carlo component under common random numbers, V_MC = (D - 1)/D x [1 / (B (B - 1))] x sum_b sum_d
    (r_bd - mean over d of r_bd)^2 with r_bd = y_bd - the mean over b of y_bd.  ``y_fold``: ``(B, D)``, replicates
    in rows and folds in columns."""
    y = np.asarray(y_fold, dtype=float)
    if y.ndim != 2 or y.shape[0] < 2 or y.shape[1] < 2:
        raise ValueError("y_fold has shape (B_fold, D) with B_fold >= 2 and D >= 2")
    B, D = y.shape
    with np.errstate(invalid="ignore"):
        r = y - y.mean(axis=0, keepdims=True)
        e = r - r.mean(axis=1, keepdims=True)
        return float((D - 1) / D * np.sum(e * e) / (B * (B - 1)))


def v_mc_graph(c2_fold, Bg_fold) -> float:
    """The graph-null component of theta^cal, V_MC^g = (D - 1)^2/D x mean_d (c_d^2 / B_g,d).  ``c2_fold``: the
    variance of Tri_g / mean_g Tri_g over the graph-null graphs of each fold, ``(D,)``; ``Bg_fold``: their number
    per fold (a scalar or ``(D,)``)."""
    c2 = np.asarray(c2_fold, dtype=float).ravel()
    D = c2.size
    if D < 2:
        raise ValueError("a jackknife needs at least 2 folds")
    with np.errstate(divide="ignore", invalid="ignore"):
        return float((D - 1) ** 2 / D * np.mean(c2 / np.broadcast_to(np.asarray(Bg_fold, dtype=float), c2.shape)))


# ----------------------------------------------------------------------------
# The interval
# ----------------------------------------------------------------------------


class Interval(NamedTuple):
    """The jackknife interval of one statistic with its reported components (``motifs.jackknife``)."""
    estimate: float                    # theta_hat, the full-data estimate
    lower: float                       # theta_hat - t_(df, 0.975) sqrt(V)
    upper: float
    se: float                          # sqrt(V)
    df: float                          # floor(D_Kish) - 1, as given
    V: float
    V_J: float
    V_MC: float
    V_MC_g: float                      # 0 without a graph-null term (theta)
    v: float                           # B_fold V_MC
    flag_mc: bool                      # V_MC + V_MC^g > V_J/2
    lower_d1: float                    # the same interval at df = D - 1 (comparison)
    upper_d1: float
    mc_full: float = math.nan          # s_y^2 / B_full, the full-data Monte Carlo term
    mc_g_full: float = 0.0             # c_0^2 / B_g,0, the full-data graph-null term (theta^cal only)
    D: int = 0                         # folds
    B_fold: int = 0                    # fold replicates

    @property
    def finite(self) -> bool:
        return bool(math.isfinite(self.lower) and math.isfinite(self.upper))


def _t(q: float, df: float) -> float:
    return float(stats.t.ppf(q, df)) if df > 0 else math.nan


def interval(theta_hat: float, theta_fold, y_fold, y_full, df: float, B_full: int | None = None,
             graph: tuple | None = None, level: float = LEVEL) -> Interval:
    """The interval of ``motifs.jackknife`` for one statistic, score and edge budget.

    ``theta_hat``: the full-data estimate.  ``theta_fold``: the fold estimates theta_(-d), ``(D,)``.  ``y_fold``:
    the null terms y_bd of the fold replicates, ``(B_fold, D)`` (:func:`y_theta_cal` or :func:`y_theta`).
    ``y_full``: the null terms of the full-data replicates, ``(B_full,)``; s_y^2 is their variance and ``B_full``
    its divisor (the length of ``y_full`` when not given).  ``df``: floor(D_Kish) - 1 (:func:`df_kish`).
    ``graph``, for theta^cal only: ``(c2_fold (D,), Bg_fold (D,) or scalar, c2_full, Bg_full)``, the variance of
    Tri_g / mean_g Tri_g over the graph-null graphs of each fold and of the full data with the numbers of graphs.

    V = max(V_J - V_MC - V_MC^g, V_J/2) + s_y^2/B_full + c_0^2/B_g,0.  Any non-finite input gives non-finite
    limits; ``df <= 0`` gives none either.
    """
    t = np.asarray(theta_fold, dtype=float).ravel()
    y = np.asarray(y_fold, dtype=float)
    y0 = np.asarray(y_full, dtype=float).ravel()
    D = t.size
    if y.ndim != 2 or y.shape[1] != D:
        raise ValueError(f"y_fold has shape (B_fold, D) with D = {D} folds, not {y.shape}")
    if y0.size < 2:
        raise ValueError("y_full needs at least 2 full-data replicates")
    B_fold = y.shape[0]
    n_full = y0.size if B_full is None else operator.index(B_full)
    if n_full < 1:
        raise ValueError("B_full is positive")
    V_J, V_MC = v_jackknife(t), v_mc(y)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        mc_full = float(np.var(y0, ddof=1)) / n_full
        if graph is None:
            V_g, g_full = 0.0, 0.0
        else:
            c2_fold, bg_fold, c2_full, bg_full = graph
            if np.asarray(c2_fold).size != D:
                raise ValueError(f"the graph-null variances are given per fold ({D} folds)")
            V_g = v_mc_graph(c2_fold, bg_fold)
            g_full = float(np.float64(c2_full) / np.float64(bg_full))
        V = float(np.maximum(V_J - V_MC - V_g, V_J / 2.0) + mc_full + g_full)
    se = math.sqrt(V) if V >= 0 else math.nan
    q = 0.5 + level / 2.0
    half, half_d1 = _t(q, float(df)) * se, _t(q, D - 1) * se
    est = float(theta_hat)
    return Interval(est, est - half, est + half, se, df, V, V_J, V_MC, V_g, B_fold * V_MC,
                    bool(V_MC + V_g > V_J / 2.0), est - half_d1, est + half_d1, mc_full, g_full, D, B_fold)
