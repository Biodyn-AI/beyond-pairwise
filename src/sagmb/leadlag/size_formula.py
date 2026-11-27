"""The Bartlett variance of theta_P and the predicted size of the shuffle test M3 (component C2, lead-lag).

Keys followed (``PRESPECIFIED`` of ``sagmb.common``): ``leadlag.size_formula`` (the lag weights, V_shape, the
prediction for unrelated and for related curves, the lineage-level mean, the agreement label of its comparison
(ii)), ``leadlag.theta_p`` and ``leadlag.grid_lags`` (the statistic, its grid and its lags), ``leadlag.naive_methods``
(M3, whose shuffle draws give V_null and whose shuffle curves give R*; M6, whose variance is V_samp along u),
``leadlag.placebo_details`` (iii) (V_samp and mu on a two-group placebo ordering), ``sim.leadlag_metrics`` (the
columns pred and inside of ``sim_leadlag_size_formula.csv``) and ``shared.alpha``.

Pure functions on arrays: nothing here reads a file, builds a stream label or draws a random number.  Descriptive
figures reported next to the simulated and the real-data sizes of M3; no rule reads them.

* Lag weights (:func:`lag_weights`).  c_tau = sign(tau) / n_+ over the lags of a window, n_+ the number of
  positive lags and c_0 = 0, so that the unoriented asymmetry is A = sum_tau c_tau rho_P(tau) and theta_P = s A.
* ACF (:func:`acf`, :func:`mean_acf`).  R(l) = sum_j c_j c_(j+l) / sum_j c_j^2 for a curve on the 2,001-point
  lattice of [0, 1], c the curve minus its mean over the lattice, the sum over the lattice points j with j + l on
  the lattice (no wrap), l = 0..2000 lattice steps; R(-l) = R(l).  R* of a gene is the mean of the ACFs of its
  first 20 shuffle curves of M3.
* V_shape (:func:`v_shape`), the Bartlett variance of A for two independent stationary curves:
  V_shape = (1/G) sum_{k = -(G-1)}^{G-1} (1 - |k|/G) sum_{tau, tau' in T} c_tau c_tau'
  R_X(k Delta - (tau - tau')/2) R_Y(k Delta + (tau - tau')/2), G = 101 and Delta = (1 - Lambda)/(G - 1).  All the
  lags are lattice lags: k Delta is k times ``window(lam).step`` lattice steps and (tau - tau')/2 is
  ``window(lam).shift`` lattice steps per 0.01 of tau - tau'; the largest is 2,000.  The sum is taken in a
  regrouped form that holds the same terms: the pairs (tau, tau') with the same difference d = 100 (tau - tau')
  share their two ACF values, so they enter once with the weight sum of c_tau c_tau' over them (an integer count
  over n_+^2); and the term (-k, -d) equals the term (k, d), so k runs over 0..G-1 with the terms of k > 0 counted
  twice.  That is 101 x 81 terms per pair at the widest window in place of 201 x 41 x 41.
* Unrelated curves (:func:`unrelated_prediction`).  mu = 0 and DE = V_shape / V_shape*, V_shape on the ACFs of the
  pair's estimated curves and V_shape* the same sum on R*_X and R*_Y; the predicted size is 2 Phi(-z / sqrt(DE)),
  z = z_(1 - alpha/2) (:func:`size_from_de`).
* Related curves and the general form (:func:`predicted_size`).  Phi((mu - z sqrt(V_null)) / sqrt(V_tot)) +
  Phi((-mu - z sqrt(V_null)) / sqrt(V_tot)), with V_tot = V_samp.  Along u the caller passes mu = 0, V_samp = the
  M6 variance and V_null = the variance of the pair's shuffle draws of theta_P (:func:`draw_variance`).  On a
  two-group placebo ordering (:func:`two_group_prediction`) V_samp is the variance of theta_P over the
  within-group reorderings, mu = theta_expected and V_null the mean of the pair's shuffle variances over the stored
  orderings.
* A prediction needs two positive finite variances; otherwise it is NaN and the pair has no prediction.
* Summaries.  The prediction of a cell or of a lineage is the mean of the pair predictions, the pairs without a
  prediction left out and counted (:func:`mean_prediction`); ``inside`` of the simulation table (:func:`inside`);
  the agreement label of a lineage (:func:`agreement`).

Arrays.  ACFs have the lag on axis 0, as curves have the lattice: ``acf`` of shape (2001, genes) or
(2001, genes, *batch), row l the lag of l lattice steps.  A batch of pairs is two index arrays into the gene axis;
results have the pairs on axis 0 and then the batch axes.  Draws of a statistic are on the last axis.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy import fft as sp_fft
from scipy import special

from ..common import PRESPECIFIED
from .theta import N_GRID, N_LATTICE, window

ALPHA = float(PRESPECIFIED["shared"]["alpha"])      # the level of M3: two-sided at 0.05
N_SHUFFLE_ACF = 20                                  # leadlag.size_formula: 'its first 20 M3 shuffle curves'
CONSISTENT = "consistent"
UNDER = "under"                                     # the formula under-predicts
OVER = "over"                                       # the formula over-predicts
NOT_COMPUTED = "not computed"
LABELS = (CONSISTENT, UNDER, OVER, NOT_COMPUTED)
RELATED = "related"                                 # the column curves of the simulation table
UNRELATED = "unrelated"

_NFFT = sp_fft.next_fast_len(2 * N_LATTICE - 1, real=True)
_ACF_BYTES = 32 << 20                               # cap of one block of padded curves in :func:`acf`
_TERM_ELEMENTS = 2_000_000                          # cap of one block of gathered ACF values in :func:`v_shape`


class Unrelated(NamedTuple):
    """The unrelated-curves prediction of a batch of pairs; arrays of shape (pairs, *batch)."""

    size: np.ndarray                   # 2 Phi(-z / sqrt(DE)); NaN without a prediction
    de: np.ndarray                     # V_shape / V_shape*
    v_shape: np.ndarray                # the Bartlett variance on the ACFs of the estimated curves
    v_shape_star: np.ndarray           # the same sum on the mean ACFs of the shuffle curves


class Related(NamedTuple):
    """The related-curves prediction on a two-group placebo ordering; arrays of shape (pairs,)."""

    size: np.ndarray                   # the general form; NaN without a prediction
    mu: np.ndarray                     # theta_expected
    v_samp: np.ndarray                 # variance of theta_P over the within-group reorderings
    v_null: np.ndarray                 # mean of the shuffle variances over the stored orderings


class MeanPrediction(NamedTuple):
    pred: float                        # mean of the pair predictions; NaN when no pair has one
    n: int                             # pairs with a prediction
    n_missing: int                     # pairs without one (left out of the mean)


# ----------------------------------------------------------------------------
# Lag weights and autocorrelation functions
# ----------------------------------------------------------------------------


def lag_weights(lam: float) -> np.ndarray:
    """c_tau = sign(tau) / n_+ over the lags of ``window(lam)``, in the order of its ``lags``; c_0 = 0.

    ``lag_weights(lam) @ rho`` is the unoriented asymmetry of correlations ``rho`` over those lags.
    """
    win = window(lam)
    return np.sign(win.lag_steps).astype(np.float64) / win.n_half


def acf(m, *, lattice_last: bool = False) -> np.ndarray:
    """The sample autocorrelation function of every demeaned lattice curve, at the lattice lags 0..2000.

    ``m``: curves with the 2,001 lattice points on axis 0, of any trailing shape, e.g. (2001, genes) or
    (2001, genes, draws); with ``lattice_last`` the lattice is the last axis.  Returns an array of the shape of
    ``m`` whose lattice axis holds the lags: R(l) = sum_j c_j c_(j+l) / sum_j c_j^2 over the overlapping points,
    c the curve minus its mean over the lattice; R(0) = 1.  A curve whose values are all equal, or with a value
    that is not finite, has no ACF: NaN at every lag.
    """
    a = np.asarray(m, dtype=np.float64)
    if a.ndim < 1:
        raise ValueError("curves need a lattice axis")
    rows = a if lattice_last else np.moveaxis(a, 0, -1)
    if rows.shape[-1] != N_LATTICE:
        raise ValueError(f"the lattice axis needs {N_LATTICE} points, not {rows.shape[-1]}")
    flat = np.ascontiguousarray(rows).reshape(-1, N_LATTICE)
    out = np.empty_like(flat)
    block = max(1, _ACF_BYTES // (_NFFT * 8))
    for r0 in range(0, flat.shape[0], block):
        x = flat[r0:r0 + block]
        ok = np.isfinite(x).all(axis=1) & (x != x[:, :1]).any(axis=1)
        c = np.where(ok[:, None], x, 0.0)
        c -= c.mean(axis=1, keepdims=True)
        ss = np.einsum("ij,ij->i", c, c)
        ok &= ss > 0.0
        f = sp_fft.rfft(c, _NFFT, axis=1)
        r = sp_fft.irfft(f.real ** 2 + f.imag ** 2, _NFFT, axis=1)[:, :N_LATTICE]
        r /= np.where(ok, ss, 1.0)[:, None]
        r[:, 0] = 1.0
        r[~ok] = np.nan
        out[r0:r0 + block] = r
    out = out.reshape(rows.shape)
    return out if lattice_last else np.ascontiguousarray(np.moveaxis(out, -1, 0))


def mean_acf(m, n_first: int = N_SHUFFLE_ACF, *, lattice_last: bool = False) -> np.ndarray:
    """R*: every gene's mean ACF over its first ``n_first`` curves of a batch of draws (the shuffle curves of M3).

    ``m``: (2001, genes, draws), or (genes, draws, 2001) with ``lattice_last``; the draws in the order in which
    they were made.  Each curve's ACF is normalised by its own sum of squares before the mean, so R*(0) = 1.
    Returns (2001, genes), the lag on axis 0 in both layouts; NaN for a gene with a curve without an ACF.
    """
    a = np.asarray(m, dtype=np.float64)
    if a.ndim != 3:
        raise ValueError("the curves need three axes: lattice, genes and draws")
    n_first = int(n_first)
    n_draws = a.shape[1] if lattice_last else a.shape[2]
    if n_first < 1 or n_draws < n_first:
        raise ValueError(f"the mean is over the first {n_first} draws; the batch holds {n_draws}")
    total = None
    for d in range(n_first):
        r = acf(a[:, d, :] if lattice_last else a[:, :, d], lattice_last=lattice_last)
        total = r if total is None else np.add(total, r, out=total)
    total /= n_first
    return np.ascontiguousarray(total.T) if lattice_last else total


# ----------------------------------------------------------------------------
# The Bartlett variance
# ----------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _terms(lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The terms of V_shape at a window: lattice lags of R_X and of R_Y and the weight of each term (read-only).

    Term (k, d), k = 0..G-1 and d = 100 (tau - tau') = -2 n_+..2 n_+: lags |k step - shift d| and
    |k step + shift d|, weight (1 or 2) (G - k) N_d / (G^2 n_+^2), N_d the sum of sign(tau) sign(tau') over the
    pairs with that difference, and 2 for k > 0 (the terms of -k).  Terms of weight 0 are dropped.
    """
    win = window(lam)
    sign = np.sign(win.lag_steps)
    n_d = np.correlate(sign, sign, "full")                              # d = -2 n_+ .. 2 n_+
    d = np.arange(-2 * win.n_half, 2 * win.n_half + 1)
    k = np.arange(N_GRID)
    count = np.where(k == 0, 1, 2) * (N_GRID - k)
    weight = (count[:, None] * n_d[None, :]) / float(N_GRID ** 2 * win.n_half ** 2)
    lag_x = np.abs(k[:, None] * win.step - win.shift * d[None, :])
    lag_y = np.abs(k[:, None] * win.step + win.shift * d[None, :])
    if max(int(lag_x.max()), int(lag_y.max())) > N_LATTICE - 1:
        raise ValueError(f"window {lam}: a lag of the Bartlett sum is longer than the lattice")
    keep = weight != 0.0
    out = (lag_x[keep], lag_y[keep], weight[keep])
    for a in out:
        a.setflags(write=False)
    return out


def _acf_arg(a, name: str) -> tuple[np.ndarray, tuple[int, ...]]:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim < 2 or a.shape[0] != N_LATTICE:
        raise ValueError(f"{name} needs the {N_LATTICE} lattice lags on axis 0 and a gene axis, not shape {a.shape}")
    if 0 in a.shape[2:]:
        raise ValueError(f"the batch of {name} is empty")
    return a.reshape(N_LATTICE, a.shape[1], -1), a.shape[2:]


def _index(i, n_genes: int, name: str) -> np.ndarray:
    a = np.asarray(i)
    if a.ndim != 1 or (a.size and a.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a 1-d integer array of gene indices")
    a = a.astype(np.int64)
    if a.size and (a.min() < 0 or a.max() >= n_genes):
        raise ValueError(f"{name} holds an index outside the gene axis (0..{n_genes - 1})")
    return a


def v_shape(acf, ix, iy, lam: float, *, acf_y=None) -> np.ndarray:
    """V_shape of ``leadlag.size_formula`` for a batch of pairs at one window.

    ``acf``: ACFs of the genes, (2001, genes) or (2001, genes, *batch), row l the lag of l lattice steps (as
    :func:`acf` and :func:`mean_acf` return them); ``ix``, ``iy``: gene indices of X and Y; ``acf_y``: the ACFs
    that ``iy`` indexes when they are not ``acf`` (its own gene axis; the batch of ``acf``, or one of the two
    without a batch).  Returns (pairs, *batch).  NaN for a pair with a gene without an ACF.  V_shape is the same
    when X and Y are exchanged.
    """
    ax, batch_x = _acf_arg(acf, "acf")
    ay, batch_y = (ax, batch_x) if acf_y is None else _acf_arg(acf_y, "acf_y")
    if ax.shape[2] > 1 and ay.shape[2] > 1 and batch_x != batch_y:
        raise ValueError(f"the batches of acf {batch_x} and acf_y {batch_y} differ")
    batch = batch_x if (ax.shape[2] > 1 or ay.shape[2] == 1) else batch_y
    ix = _index(ix, ax.shape[1], "ix")
    iy = _index(iy, ay.shape[1], "iy")
    if ix.size != iy.size:
        raise ValueError("ix and iy must have the same length")
    lag_x, lag_y, weight = _terms(window(lam).lam)
    n_draws = max(ax.shape[2], ay.shape[2])
    out = np.empty((ix.size, n_draws))
    chunk = max(1, _TERM_ELEMENTS // (weight.size * n_draws))
    for p0 in range(0, ix.size, chunk):                 # a gene's values are gathered once per block of pairs
        gx, kx = np.unique(ix[p0:p0 + chunk], return_inverse=True)
        gy, ky = np.unique(iy[p0:p0 + chunk], return_inverse=True)
        rx = np.ascontiguousarray(ax[:, gx].transpose(1, 2, 0))[:, :, lag_x]        # (genes, draws, terms)
        ry = np.ascontiguousarray(ay[:, gy].transpose(1, 2, 0))[:, :, lag_y]
        out[p0:p0 + chunk] = np.matmul(rx[kx] * ry[ky], weight)
    return out.reshape((ix.size,) + batch)


# ----------------------------------------------------------------------------
# Predicted sizes
# ----------------------------------------------------------------------------


def _z(alpha: float) -> float:
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    return float(special.ndtri(1.0 - alpha / 2.0))


def design_effect(v_tot, v_null):
    """DE = V_tot / V_null (V_shape / V_shape* for unrelated curves); NaN unless both are finite and positive."""
    scalar = np.ndim(v_tot) == 0 and np.ndim(v_null) == 0
    vt, vn = np.broadcast_arrays(np.asarray(v_tot, dtype=np.float64), np.asarray(v_null, dtype=np.float64))
    ok = np.isfinite(vt) & np.isfinite(vn) & (vt > 0.0) & (vn > 0.0)
    de = np.where(ok, vt / np.where(ok, vn, 1.0), np.nan)
    return float(de) if scalar else de


def size_from_de(de, alpha: float = ALPHA):
    """The predicted size at mu = 0, 2 Phi(-z_(1 - alpha/2) / sqrt(DE)); NaN unless DE is finite and positive.

    It is ``alpha`` at DE = 1 and rises with DE.  A scalar gives a float, an array an array.
    """
    z = _z(alpha)
    d = np.asarray(de, dtype=np.float64)
    ok = np.isfinite(d) & (d > 0.0)
    size = np.where(ok, 2.0 * special.ndtr(-z / np.sqrt(np.where(ok, d, 1.0))), np.nan)
    return float(size) if np.ndim(de) == 0 else size


def predicted_size(mu, v_tot, v_null, alpha: float = ALPHA):
    """The predicted size of M3 at level ``alpha`` in the general form of ``leadlag.size_formula``.

    Phi((mu - z sqrt(V_null)) / sqrt(V_tot)) + Phi((-mu - z sqrt(V_null)) / sqrt(V_tot)), z = z_(1 - alpha/2):
    ``mu`` and ``v_tot`` are the mean and the variance of the pair's theta_P under the law of the comparison and
    ``v_null`` the variance of its shuffle draws.  Related curves: ``v_tot`` = V_samp (along u the M6 variance,
    with ``mu`` = 0).  At ``mu`` = 0 it equals ``size_from_de(v_tot / v_null)``.  NaN unless the three inputs are
    finite and both variances positive.  Scalars give a float, arrays (broadcast) an array.
    """
    z = _z(alpha)
    scalar = all(np.ndim(v) == 0 for v in (mu, v_tot, v_null))
    m, vt, vn = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (mu, v_tot, v_null)))
    ok = np.isfinite(m) & np.isfinite(vt) & np.isfinite(vn) & (vt > 0.0) & (vn > 0.0)
    sd = np.sqrt(np.where(ok, vt, 1.0))
    cut = z * np.sqrt(np.where(ok, vn, 1.0))
    mean = np.where(ok, m, 0.0)
    size = np.where(ok, special.ndtr((mean - cut) / sd) + special.ndtr((-mean - cut) / sd), np.nan)
    return float(size) if scalar else size


def unrelated_prediction(acf, acf_star, ix, iy, lam: float, *, alpha: float = ALPHA, acf_y=None,
                         acf_star_y=None) -> Unrelated:
    """The unrelated-curves prediction of ``leadlag.size_formula`` for a batch of pairs at one window.

    ``acf``: the ACFs of the estimated curves of the run, (2001, genes) or (2001, genes, *batch) (:func:`acf`);
    ``acf_star``: every gene's mean ACF over its first 20 shuffle curves of M3 on the same run, in the same layout
    and with the same gene axis (:func:`mean_acf`); ``ix``, ``iy``: gene indices of X and Y; ``acf_y`` and
    ``acf_star_y``: the two arrays of the Y genes when ``iy`` indexes another gene axis.  Returns
    :class:`Unrelated` with arrays (pairs, *batch): DE = V_shape / V_shape* and the size 2 Phi(-z / sqrt(DE)).
    A pair has no prediction (NaN) when a curve is constant or V_shape or V_shape* is not positive.
    """
    v = v_shape(acf, ix, iy, lam, acf_y=acf_y)
    v_star = v_shape(acf_star, ix, iy, lam, acf_y=acf_star_y)
    de = design_effect(v, v_star)
    return Unrelated(np.asarray(size_from_de(de, alpha)), np.asarray(de), v, v_star)


def draw_variance(draws, axis: int = -1) -> np.ndarray:
    """The variance of the draws of a statistic along ``axis`` with divisor n - 1, over the finite draws.

    V_null of a pair is this variance of its shuffle draws of theta_P, V_samp on a two-group placebo that of
    theta_P over the within-group reorderings.  NaN with fewer than two finite draws.
    """
    d = np.asarray(draws, dtype=np.float64)
    ok = np.isfinite(d)
    n = ok.sum(axis=axis)
    mean = np.where(ok, d, 0.0).sum(axis=axis) / np.maximum(n, 1)
    dev = np.where(ok, d - np.expand_dims(mean, axis), 0.0)
    ss = (dev * dev).sum(axis=axis)
    return np.where(n >= 2, ss / np.maximum(n - 1, 1), np.nan)


def two_group_prediction(theta_reordered, theta_expected, shuffle_variance, alpha: float = ALPHA) -> Related:
    """The related-curves prediction on a two-group placebo ordering (``leadlag.placebo_details`` (iii)).

    ``theta_reordered``: theta_P of every pair on each within-group reordering of the full data, (pairs, K) with
    K = 100; ``theta_expected``: theta_P of the pair's mean curves over those reorderings, (pairs,) or a scalar
    (0 for unadjusted curves); ``shuffle_variance``: the variance of the pair's shuffle draws of theta_P on each
    stored two-group ordering, (pairs, orderings) with 20 orderings (:func:`draw_variance` of the draws).
    V_samp = the variance over the reorderings, mu = ``theta_expected``, V_null = the mean of the shuffle variances
    over the orderings on which the pair has one.  Returns :class:`Related` with arrays (pairs,).
    """
    v_samp = draw_variance(theta_reordered, axis=-1)
    sv = np.asarray(shuffle_variance, dtype=np.float64)
    ok = np.isfinite(sv)
    n = ok.sum(axis=-1)
    v_null = np.where(n > 0, np.where(ok, sv, 0.0).sum(axis=-1) / np.maximum(n, 1), np.nan)
    mu = np.broadcast_to(np.asarray(theta_expected, dtype=np.float64), v_samp.shape)
    return Related(np.asarray(predicted_size(mu, v_samp, v_null, alpha)), mu, v_samp, v_null)


# ----------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------


def mean_prediction(size, include=None) -> MeanPrediction:
    """The prediction of a cell of the simulation or of a lineage: the mean of the pair predictions.

    ``size``: pair predictions of any shape (pairs, or pairs and replicates); ``include``: optional boolean array
    of the same shape, the pairs of the rate that the prediction is compared with (the screened pairs of a cell,
    the evaluable pairs of a lineage).  A pair without a prediction (NaN) is left out of the mean and counted.
    """
    s = np.asarray(size, dtype=np.float64)
    if include is not None:
        keep = np.asarray(include)
        if keep.dtype != bool or keep.shape != s.shape:
            raise ValueError("include must be a boolean array of the shape of size")
        s = s[keep]
    s = s.ravel()
    have = np.isfinite(s)
    n = int(have.sum())
    return MeanPrediction(float(s[have].mean()) if n else math.nan, n, int(s.size - n))


def inside(lower: float, upper: float, predicted: float) -> bool:
    """``inside`` of ``sim_leadlag_size_formula.csv``: the prediction lies in the Monte Carlo interval
    [``lower``, ``upper``] of the simulated rate (limits included).  False when a value is missing."""
    lower, upper, predicted = float(lower), float(upper), float(predicted)
    return bool(lower <= predicted <= upper)


def agreement(lower: float, upper: float, predicted: float) -> str:
    """The agreement label of ``leadlag.size_formula`` (ii) for a lineage-level prediction and the Monte Carlo
    interval [``lower``, ``upper``] of M3's pooled rejection rate on the two-group orderings: 'consistent' if the
    prediction lies inside the interval (limits included), 'under' if it lies below the lower limit, 'over' if it
    lies above the upper limit, 'not computed' if the prediction or a limit is missing."""
    lower, upper, predicted = float(lower), float(upper), float(predicted)
    if not (math.isfinite(predicted) and math.isfinite(lower) and math.isfinite(upper)):
        return NOT_COMPUTED
    if predicted < lower:
        return UNDER
    if predicted > upper:
        return OVER
    return CONSISTENT
