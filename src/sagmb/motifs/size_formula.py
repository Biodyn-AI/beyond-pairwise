"""Analytic triangle expectations under the degree nulls and a size prediction for the N3b triangle test.

Descriptive figures reported next to the Monte Carlo graph-null results; no rule reads them.  Key followed
(``PRESPECIFIED`` of ``sagmb.common``): ``motifs.size_formula``.

A network here has TFs (the set T) and non-TF genes; an edge joins a TF to a TF or to a non-TF gene, never two
non-TF genes, so a triangle has three TFs (T3) or two TFs and one non-TF gene (T2).

* N3, the support-constrained configuration model (:func:`n3_expectation`): E[Tri] ~ (<d^2> - <d>)^3 / (6 <d>^3),
  the means over the nodes of V (Newman 2003).
* N3b, the two-block configuration model (:func:`n3b_expectation`): with dTT_a and dTN_a the TF-TF and TF-non-TF
  degrees of TF a, x_a = dTT_a dTN_a, d_c the degree of non-TF gene c, M the TF-TF and E_TN the TF-non-TF edge
  count,
  E[T3] ~ [sum_a dTT_a (dTT_a - 1)]^3 / (6 (2M)^3) and
  E[T2] ~ [sum_c d_c (d_c - 1) / E_TN^2] x [(sum_a x_a)^2 - sum_a x_a^2] / (4M); mu_0 = E[T2] + E[T3].
* The predicted two-sided size of the N3b triangle test at level 0.05 in a null world with mean mu_w and SD
  sigma_w of Tri (:func:`predicted_size`): Phi((mu_w - mu_0 - 1.96 sigma_0) / sigma_w) + Phi((mu_0 - 1.96 sigma_0
  - mu_w) / sigma_w), sigma_0 the SD of Tri over the N3b null graphs; its Poisson form takes sigma_0 = sqrt(mu_0)
  (:func:`poisson_size`).  mu_0 and sigma_0 are averages over the graphs of the null world, which the caller
  takes.
* The clique limit (:func:`clique_limit`): for k equal cliques of size m the ratio of the triangle count to its
  degree-null expectation is k m (m - 1) / (m - 2)^2.
* The agreement label of a simulated or placebo size against the prediction (:func:`agreement`).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy import special

Z = 1.96                               # the normal quantile as the key writes it
CONSISTENT = "consistent"
UNDER = "formula under-predicts"
OVER = "formula over-predicts"
NOT_COMPUTED = "not computed"


class Degrees(NamedTuple):
    deg: np.ndarray                    # degree of every node of V, (p,)
    d_tt: np.ndarray                   # TF-TF degree of each TF, (n_tf,)
    d_tn: np.ndarray                   # TF-non-TF degree of each TF, (n_tf,)
    d_c: np.ndarray                    # degree of each non-TF gene, (p - n_tf,)


class N3b(NamedTuple):
    t3: float                          # E[T3], triangles of three TFs
    t2: float                          # E[T2], triangles of two TFs and one non-TF gene
    mu: float                          # mu_0 = E[T2] + E[T3]


def degrees(edges, n_tf: int, p: int) -> Degrees:
    """The degree sequences of an edge list ``(K, 2)`` with rows (a, b), a a TF (a < ``n_tf``) and a < b < ``p``:
    b < n_tf is a TF-TF edge, otherwise a TF-non-TF edge."""
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    a, b = e[:, 0], e[:, 1]
    if e.size and (a.min() < 0 or a.max() >= n_tf or b.max() >= p or np.any(a >= b)):
        raise ValueError("an edge is (a, b) with a < n_tf and a < b < p")
    tt = b < n_tf
    d_tt = np.bincount(a[tt], minlength=n_tf) + np.bincount(b[tt], minlength=n_tf)
    d_tn = np.bincount(a[~tt], minlength=n_tf)
    d_c = np.bincount(b[~tt] - n_tf, minlength=p - n_tf)
    return Degrees(np.concatenate([d_tt + d_tn, d_c]), d_tt, d_tn, d_c)


def n3_expectation(deg) -> float:
    """E[Tri] under N3, (<d^2> - <d>)^3 / (6 <d>^3) with the means over all nodes whose degrees are given (nodes
    without an edge included); NaN for a graph without an edge."""
    d = np.asarray(deg, dtype=float).ravel()
    m1 = float(d.mean()) if d.size else 0.0
    if not m1 > 0:
        return math.nan
    m2 = float(np.mean(d * d))
    return (m2 - m1) ** 3 / (6.0 * m1 ** 3)


def n3b_expectation(d_tt, d_tn, d_c) -> N3b:
    """``(E[T3], E[T2], mu_0)`` under N3b from the TF-TF degrees ``d_tt`` and the TF-non-TF degrees ``d_tn`` of
    the TFs (same order) and the degrees ``d_c`` of the non-TF genes.  Without a TF-TF edge there is no triangle
    and both expectations are 0; without a TF-non-TF edge E[T2] = 0."""
    tt = np.asarray(d_tt, dtype=float).ravel()
    tn = np.asarray(d_tn, dtype=float).ravel()
    dc = np.asarray(d_c, dtype=float).ravel()
    if tt.shape != tn.shape:
        raise ValueError("d_tt and d_tn hold one value per TF each")
    two_m = float(tt.sum())                             # 2M: every TF-TF edge is counted at both ends
    e_tn = float(tn.sum())
    if abs(e_tn - float(dc.sum())) > 0.5:
        raise ValueError("the TF-non-TF degrees of the TFs and of the non-TF genes count the same edges")
    if two_m == 0:
        return N3b(0.0, 0.0, 0.0)
    t3 = float(np.sum(tt * (tt - 1.0))) ** 3 / (6.0 * two_m ** 3)
    if e_tn == 0:
        return N3b(t3, 0.0, t3)
    x = tt * tn
    t2 = float(np.sum(dc * (dc - 1.0))) / e_tn ** 2 * (float(x.sum()) ** 2 - float(np.sum(x * x))) / (2.0 * two_m)
    return N3b(t3, t2, t2 + t3)


def predicted_size(mu_w, sigma_w, mu_0, sigma_0):
    """The predicted two-sided size at level 0.05, Phi((mu_w - mu_0 - 1.96 sigma_0) / sigma_w) + Phi((mu_0 - 1.96
    sigma_0 - mu_w) / sigma_w); NaN when ``sigma_w`` or ``sigma_0`` is 0 or an input is not finite (the agreement
    label then reads 'not computed').  Scalars give a float, arrays (broadcast) an array."""
    scalar = all(np.ndim(v) == 0 for v in (mu_w, sigma_w, mu_0, sigma_0))
    mw, sw, m0, s0 = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (mu_w, sigma_w, mu_0, sigma_0)))
    ok = np.isfinite(mw) & np.isfinite(m0) & np.isfinite(sw) & np.isfinite(s0) & (sw > 0) & (s0 > 0)
    sw1 = np.where(ok, sw, 1.0)
    with np.errstate(invalid="ignore"):
        size = special.ndtr((mw - m0 - Z * s0) / sw1) + special.ndtr((m0 - Z * s0 - mw) / sw1)
    size = np.where(ok, size, np.nan)
    return float(size) if scalar else size


def poisson_size(mu_w, sigma_w, mu_0):
    """The Poisson form of :func:`predicted_size`, with sigma_0 = sqrt(mu_0): the closed-form approximation."""
    with np.errstate(invalid="ignore"):
        s0 = np.sqrt(np.asarray(mu_0, dtype=float))
    return predicted_size(mu_w, sigma_w, mu_0, s0 if np.ndim(s0) else float(s0))


def clique_limit(k, m) -> float:
    """k m (m - 1) / (m - 2)^2: the triangle count of k disjoint cliques of size m divided by its degree-null
    expectation (m - 2)^3 / 6.  ``m`` may be a mean size (not an integer); NaN for m <= 2."""
    k, m = float(k), float(m)
    if not (m > 2 and math.isfinite(m) and math.isfinite(k)):
        return math.nan
    return k * m * (m - 1.0) / (m - 2.0) ** 2


def agreement(lower: float, upper: float, predicted: float) -> str:
    """The agreement label of a rate with Clopper-Pearson 95% interval ``(lower, upper)`` against the predicted
    size: 'consistent' if the interval contains it, 'formula under-predicts' if the interval lies above it,
    'formula over-predicts' if it lies below it, and 'not computed' if the prediction is not finite (or the rate
    has no interval)."""
    lower, upper, predicted = float(lower), float(upper), float(predicted)
    if not (math.isfinite(predicted) and math.isfinite(lower) and math.isfinite(upper)):
        return NOT_COMPUTED
    if lower > predicted:
        return UNDER
    if upper < predicted:
        return OVER
    return CONSISTENT
