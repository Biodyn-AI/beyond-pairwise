"""Estimator of the association among per-edge properties: split-half reliabilities, cross-fitted correlations and
the disattenuated correlation, with the transforms and the correlation coefficients they are built from.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``assoc.estimator``: the rank-inverse-normal (RIN) transform of a continuous half-score over the edges where it
  is defined, average ranks, Phi^-1((rank - 1/2) / n) (:func:`rin`); per split rel_X,r = the Pearson correlation of
  the two halves' RIN scores, or the tetrachoric correlation of the two halves of a 0/1 property (thresholds from
  each half's prevalence, the bivariate-normal likelihood of the 2 x 2 table maximised over rho), and the
  cross-fitted r^x_XY,r = [corr(X^(1), Y^(2)) + corr(X^(2), Y^(1))] / 2 over the edges with both scores, Pearson for
  two continuous properties and the biserial correlation r_pb sqrt(p (1 - p)) / phi(Phi^-1(p)) when one is 0/1
  (:func:`split_quantities`); the split averages on the z scale, tanh(mean_r fisher_z(.)) with
  ``common.fisher_z`` and its clip 0.999 (:func:`z_average`); rhohat = r^x / sqrt(rel_X rel_Y) when both rel > 0,
  clipped to [-0.999, 0.999] with a flag, and z^ = atanh(rhohat) (:func:`disattenuate`); a split in which a half
  has prevalence 0 or 1 contributes no quantity of the 0/1 property; the share of edges missing per property and
  split, its mean and the 10% flag (:func:`missing_share`).  :func:`evaluate_block` gives all of it for a block of
  splits or of bootstrap replicates.
* ``assoc.estimand``: continuous properties on the RIN scale, the 0/1 property on its latent-Gaussian scale (the
  tetrachoric and biserial coefficients).
* ``assoc.score_m``, part 1: the motif property of the primary family is 0/1 and is never transformed.
* ``assoc.bootstrap`` (5): the RIN is never weighted; the Pearson, tetrachoric and biserial correlations take
  non-negative edge weights (``weights``), and the split averages and rhohat* follow from them unchanged.
* ``assoc.sensitivities``, method of moments: rho = [cov(C^f, L^f) - mean_e c_e] / sqrt[(var C^f - mean_e v^C_e)
  (var L^f - mean_e v^L_e)] from the raw full-data scores and the raw half-scores (:func:`method_of_moments`).
* ``sim.assoc_methods``: P (:func:`evaluate_block`), P-split, the per-split ratio averaged on z
  (:func:`p_split`), P-latent (the 0/1 form: ``binary_x`` or ``binary_y``), P-RIN (:func:`rin` on a score with
  ties), MoM; 'RIN is computed by a single sort with precomputed normal scores (average ranks where ties exist)'.

Conventions.  Edges are on axis 0 and a batch of halves, splits or bootstrap replicates on the last axis; NaN marks
a score that is not defined for an edge.  The correlation functions take finite or NaN scores (an infinite score
gives NaN).  A 0/1 property holds 0.0, 1.0 or NaN.  Half-scores come already transformed: the caller applies
:func:`rin` once per column.  Weights have shape (n,) or (n, G): without ``crossed``, G divides the number R of
column pairs and weight column g serves the R / G consecutive column pairs g R / G, ..., (g + 1) R / G - 1 (the
splits of one bootstrap replicate are adjacent columns); with ``crossed=True`` every weight column is combined
with every column pair (fixed half-scores under many reweightings) and the result has shape (G, R).

What 'not defined' means for each quantity (NaN, never an error): a correlation over no edge, with zero total
weight or with a variance of zero; a tetrachoric or biserial correlation when the 0/1 column has prevalence 0 or 1
over the edges used; rhohat when a reliability is not positive.  The only failure is a tetrachoric maximisation
that does not converge (NaN and a flag).  A maximum of the tetrachoric likelihood at the boundary of
[-0.999, 0.999] (always so when a cell of the table is empty) is returned as -0.999 or 0.999 and is no failure.

Numerical notes.

* The tetrachoric correlation.  With the thresholds fixed at Phi^-1 of the two prevalences, the log-likelihood of
  the table is a strictly concave function of the cell probability pi_11 = Phi_2(a, b; rho) with its maximum at
  the observed share of the (1, 1) cell, and pi_11 increases strictly in rho.  The maximiser over
  [-0.999, 0.999] is therefore the root of Phi_2(a, b; rho) = p_11, or the nearer end when the root lies outside.
  The root is found by a bracketed Newton iteration with the exact derivative phi_2(a, b; rho) that ends in
  bisections, so that it always converges within the default number of iterations; Phi_2 comes from Owen's T
  function (:func:`bvn_cdf`).
* Weighted sums are accumulated about a value of the column (the first edge used), so that a common offset of the
  scores costs no precision; the sums of a 0/1 column are taken about 0 and are exact for integer weights.
* The transform sorts each column once: a two-pass radix sort on a 24-bit key that is monotone in the value,
  completed by an insertion pass on the values themselves; a column on which that pass would be long (extreme
  outliers) or whose range is not finite is sorted by a merge sort instead.  The result does not depend on the
  route.  The kernels run in parallel over columns (``numba``, ``prange``) and every column is computed by one
  thread, so results do not depend on the number of threads.  A plain reference is in the tests.

No function of this module draws a random number or reads a file.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from numba import njit, prange
from scipy.special import ndtr, ndtri, owens_t

from sagmb.common import fisher_z

CLIP = 0.999                   # the clip of rhohat and of the tetrachoric correlation (that of common.fisher_z)
MISSING_FLAG = Fraction(1, 10)     # a property missing for more than this share of the edges is flagged
MAX_ITER = 100                 # iterations of the tetrachoric maximisation before it counts as not converged
RHO_TOL = 1e-12                # its stopping step in rho
_NEWTON_ITERS = 40             # after these, bisections only: 41 halvings bring the step below RHO_TOL
BINARY_TOL = 1e-9              # relative tolerance of the check that a 0/1 column holds only 0 and 1
VAR_TOL = 1e-14                # a variance below this share of the raw second moment is taken as zero

_DIGIT_BITS = 12               # the radix sort: two digits of 12 bits
_N_BUCKETS = 1 << _DIGIT_BITS
_KEY_MAX = float((1 << (2 * _DIGIT_BITS)) - 1)
_FIX_MOVES = 8                 # insertion moves per value before a column goes to the merge sort
_COPY_BLOCK = 32               # columns copied together from a row-major array
_TABLE_BYTES = 1 << 26         # memory of the normal-score tables of one kernel call
_CROSS_BYTES = 1 << 26         # memory of the moment matrix of one matrix product (crossed weights)
_ONE = np.ones((1, 1))


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------


def _as_scores(x, name: str) -> tuple[np.ndarray, bool]:
    """A float64 array (n, H) for the kernels and whether the input had one axis."""
    a = np.asarray(x)
    if a.dtype != np.float64:
        a = a.astype(np.float64)
    elif not a.flags.writeable:
        a = a.copy()
    one = a.ndim == 1
    if one:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{name} must have shape (n,) or (n, H), not {a.shape}")
    return a, one


def _as_weights(weights, n: int) -> np.ndarray | None:
    """Edge weights as a float64 array (n, G), or None; negative and NaN weights are refused."""
    if weights is None:
        return None
    w = np.asarray(weights)
    if w.dtype != np.float64:
        w = w.astype(np.float64)
    elif not w.flags.writeable:
        w = w.copy()
    if w.ndim == 1:
        w = w[:, None]
    if w.ndim != 2 or w.shape[0] != n or w.shape[1] == 0:
        raise ValueError(f"weights must have shape (n,) or (n, G) with n = {n}, not {np.shape(weights)}")
    if w.size and not w.min() >= 0.0:
        raise ValueError("edge weights must be non-negative")
    return w


def _same_shape(*arrays: np.ndarray) -> None:
    if any(a.shape != arrays[0].shape for a in arrays[1:]):
        raise ValueError(f"the score arrays must have one shape, not {[a.shape for a in arrays]}")


# ----------------------------------------------------------------------------
# 1. Rank-inverse-normal transform
# ----------------------------------------------------------------------------


@lru_cache(maxsize=256)
def _normal_scores(count: int) -> np.ndarray:
    """t[k] = Phi^-1(k / (2 count)), k = 0..2 count: an untied value of rank i (from 1) reads t[2 i - 1] =
    Phi^-1((i - 1/2) / count), and a block of tied values at the sorted places a..b (from 0) reads t[a + b + 1],
    the score of its average rank."""
    return ndtri(np.arange(2 * count + 1) / (2.0 * count))


@njit("void(float64[:, :], int64[::1])", cache=True, parallel=True)
def _count_defined(x, counts):  # pragma: no cover - compiled
    n, ncol = x.shape
    for j in prange(ncol):
        m = 0
        for i in range(n):
            v = x[i, j]
            if v == v:
                m += 1
        counts[j] = m


@njit("void(float64[:, :], float64[:, :])", cache=True, parallel=True)
def _copy_columns(x, out):  # pragma: no cover - compiled
    """out = x, written in blocks of columns so that a row-major x is read along its rows."""
    n, ncol = x.shape
    for g in prange((ncol + _COPY_BLOCK - 1) // _COPY_BLOCK):
        j0 = g * _COPY_BLOCK
        j1 = min(ncol, j0 + _COPY_BLOCK)
        for i in range(n):
            for j in range(j0, j1):
                out[i, j] = x[i, j]


@njit("void(float64[:, :], float64[:, :], int64[::1], float64[:, ::1], int64[::1])", cache=True, parallel=True)
def _rin_kernel(x, out, cols, tab, tab_row):  # pragma: no cover - compiled
    """Column j of ``cols``: the defined values are sorted once and each takes the entry of row ``tab_row[j]`` of
    ``tab`` that belongs to its (average) rank; undefined entries stay NaN.  ``out`` may be ``x``."""
    n = x.shape[0]
    low = np.uint64(0xFFFFFFFF)
    digit = np.uint64(_N_BUCKETS - 1)
    for q in prange(cols.shape[0]):
        j = cols[q]
        t = tab[tab_row[j]]
        cv = np.empty(n, np.float64)                # the defined values, in edge order
        ci = np.empty(n, np.int64)                  # their edges
        a = np.empty(n, np.uint64)                  # key << 32 | place in cv; after the sort: the order
        b = np.empty(n, np.uint64)
        h0 = np.zeros(_N_BUCKETS, np.int64)
        h1 = np.zeros(_N_BUCKETS, np.int64)
        m = 0
        lo = np.inf
        hi = -np.inf
        for i in range(n):
            v = x[i, j]
            if v == v:
                cv[m] = v
                ci[m] = i
                m += 1
                if v < lo:
                    lo = v
                if v > hi:
                    hi = v
            else:
                out[i, j] = np.nan
        if m == 0:
            continue
        width = hi - lo
        scale = 0.0
        radix = width > 0.0 and width < np.inf
        if radix:
            scale = _KEY_MAX / width
            radix = scale < np.inf
        if radix:
            # the key floor((v - lo) scale) never decreases in v; values with one key are ordered afterwards
            for p in range(m):
                kf = (cv[p] - lo) * scale
                if kf > _KEY_MAX:
                    kf = _KEY_MAX
                k = np.uint64(kf)
                a[p] = (k << np.uint64(32)) | np.uint64(p)
                h0[k & digit] += 1
                h1[k >> np.uint64(_DIGIT_BITS)] += 1
            s0 = 0
            s1 = 0
            for d in range(_N_BUCKETS):
                c0 = h0[d]
                h0[d] = s0
                s0 += c0
                c1 = h1[d]
                h1[d] = s1
                s1 += c1
            for p in range(m):
                e = a[p]
                d = (e >> np.uint64(32)) & digit
                b[h0[d]] = e
                h0[d] += 1
            for p in range(m):
                e = b[p]
                d = e >> np.uint64(32 + _DIGIT_BITS)
                a[h1[d]] = e
                h1[d] += 1
            budget = _FIX_MOVES * m + 64
            moves = 0
            for p in range(1, m):
                e = a[p]
                v = cv[e & low]
                r = p - 1
                while r >= 0 and cv[a[r] & low] > v:
                    a[r + 1] = a[r]
                    r -= 1
                a[r + 1] = e
                moves += p - 1 - r
                if moves > budget:
                    radix = False
                    break
        if not radix:
            order = np.argsort(cv[:m], kind="mergesort")
            for p in range(m):
                a[p] = np.uint64(order[p])
        p = 0
        while p < m:
            v = cv[a[p] & low]
            e = p + 1
            while e < m and cv[a[e] & low] == v:
                e += 1
            score = t[p + e]                        # places p..e-1 are tied: (p + (e - 1)) + 1
            for r in range(p, e):
                out[ci[a[r] & low], j] = score
            p = e


def rin(x, out: np.ndarray | None = None) -> np.ndarray:
    """Rank-inverse-normal transform of each column: Phi^-1((rank - 1/2) / n_j) with average ranks over the edges
    where the column is defined and n_j their number (``assoc.estimator``); NaN stays NaN.  Never weighted
    (``assoc.bootstrap`` (5)).

    ``x``: (n,) or (n, H), any real type and memory layout; -inf and +inf are values (the smallest and the
    largest).  Returns a float64 array of the shape of ``x``, stored column by column (Fortran order), the layout
    in which the correlation functions of this module read it fastest.  ``out``: a float64 array of the shape of
    ``x`` to write into instead; it may be ``x`` itself (in place).
    """
    a, one = _as_scores(x, "x")
    n, ncol = a.shape
    if n >= 1 << 31:
        raise ValueError("rin handles fewer than 2^31 edges")
    if out is None:
        res = np.empty((n, ncol), order="F")
    else:
        if not isinstance(out, np.ndarray) or out.dtype != np.float64 or out.shape != np.shape(x):
            raise ValueError("out must be a float64 array of the shape of x")
        res = out[:, None] if one else out
    if n and ncol:
        if a.strides[0] != a.itemsize and res.strides[0] == res.itemsize and not np.may_share_memory(a, res):
            _copy_columns(a, res)                   # the columns of x are not contiguous: sort them in res
            a = res
        counts = np.empty(ncol, dtype=np.int64)
        _count_defined(a, counts)
        distinct, row = np.unique(counts, return_inverse=True)
        row = np.ascontiguousarray(row, dtype=np.int64)
        width = 2 * n + 1
        per_call = max(1, _TABLE_BYTES // (8 * width))
        for first in range(0, distinct.size, per_call):
            part = distinct[first:first + per_call]
            tab = np.zeros((part.size, width))
            for k, count in enumerate(part):
                if count:
                    tab[k, :2 * count + 1] = _normal_scores(int(count))
            if distinct.size <= per_call:
                cols = np.arange(ncol, dtype=np.int64)
            else:
                cols = np.flatnonzero((row >= first) & (row < first + per_call)).astype(np.int64)
            _rin_kernel(a, res, cols, tab, row - first)
    if out is not None:
        return out
    return res[:, 0] if one else res


# ----------------------------------------------------------------------------
# 2. Weighted sums of a pair of columns; Pearson
# ----------------------------------------------------------------------------


@njit("void(float64[:, :], float64[:, :], float64[:, :], int64[::1], boolean, boolean, boolean, float64[:, ::1], "
      "float64[:, ::1])", cache=True, parallel=True)
def _sums_kernel(u, v, w, wcol, weighted, centre_u, centre_v, sums, shift):  # pragma: no cover - compiled
    """For column pair c, over the edges where u and v are defined: sums[:, c] = sum w, sum w u', sum w v',
    sum w u'^2, sum w v'^2, sum w u' v', with u' = u - shift[0, c], v' = v - shift[1, c] and w = w[:, wcol[c]] (1
    when not ``weighted``).  The shift of a centred column is its value at the first such edge, otherwise 0."""
    n, npair = u.shape
    for c in prange(npair):
        su = 0.0
        sv = 0.0
        if centre_u or centre_v:
            for i in range(n):
                a = u[i, c]
                b = v[i, c]
                if a == a and b == b:
                    if centre_u:
                        su = a
                    if centre_v:
                        sv = b
                    break
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        s4 = 0.0
        s5 = 0.0
        k = wcol[c]
        for i in range(n):
            a = u[i, c]
            b = v[i, c]
            if a == a and b == b:
                ww = 1.0
                if weighted:
                    ww = w[i, k]
                a -= su
                b -= sv
                wa = ww * a
                wb = ww * b
                s0 += ww
                s1 += wa
                s2 += wb
                s3 += wa * a
                s4 += wb * b
                s5 += wa * b
        sums[0, c] = s0
        sums[1, c] = s1
        sums[2, c] = s2
        sums[3, c] = s3
        sums[4, c] = s4
        sums[5, c] = s5
        shift[0, c] = su
        shift[1, c] = sv


def _crossed_sums(u: np.ndarray, v: np.ndarray, w: np.ndarray, centre_u: bool, centre_v: bool) -> np.ndarray:
    """The six sums of every column pair under every weight column, shape (6, G, R): one matrix product of the
    weights with the columns u', v', u'^2, v'^2, u' v' (and the indicator of the edges used when a score is
    missing), u' and v' taken about the unweighted mean of the column over the edges used."""
    n, npair = u.shape
    g = w.shape[1]
    s = np.empty((6, g, npair))
    total = w.sum(axis=0)
    step = max(1, _CROSS_BYTES // (48 * max(n, 1)))
    for c0 in range(0, npair, step):
        uc = u[:, c0:c0 + step]
        vc = v[:, c0:c0 + step]
        r = uc.shape[1]
        used = ~(np.isnan(uc) | np.isnan(vc))
        full = bool(used.all())
        count = np.maximum(used.sum(axis=0), 1)
        a = uc if full else np.where(used, uc, 0.0)
        b = vc if full else np.where(used, vc, 0.0)
        if centre_u:
            a = a - a.sum(axis=0) / count
        if centre_v:
            b = b - b.sum(axis=0) / count
        if not full:
            a = np.where(used, a, 0.0)
            b = np.where(used, b, 0.0)
        parts = [a, b, a * a, b * b, a * b]
        if not full:
            parts.append(used.astype(np.float64))
        prod = w.T @ np.concatenate(parts, axis=1)
        s[1:, :, c0:c0 + r] = prod[:, :5 * r].reshape(g, 5, r).transpose(1, 0, 2)
        s[0, :, c0:c0 + r] = total[:, None] if full else prod[:, 5 * r:]
    return s


def _sums(u: np.ndarray, v: np.ndarray, w: np.ndarray | None, crossed: bool, centre_u: bool,
          centre_v: bool) -> np.ndarray:
    """sum w, sum w u', sum w v', sum w u'^2, sum w v'^2, sum w u' v' over the edges where both columns are
    defined: shape (6, R), or (6, G, R) with ``crossed``.  An uncentred column has u' = u."""
    _same_shape(u, v)
    npair = u.shape[1]
    g = 1 if w is None else w.shape[1]
    if crossed and g > 1:
        return _crossed_sums(u, v, w, centre_u, centre_v)
    if npair % g:
        raise ValueError(f"{g} weight columns do not divide {npair} column pairs (crossed=True combines every "
                         "weight column with every pair)")
    sums = np.empty((6, npair))
    shift = np.empty((2, npair))
    wcol = np.repeat(np.arange(g, dtype=np.int64), npair // g)
    _sums_kernel(u, v, _ONE if w is None else w, wcol, w is not None, centre_u, centre_v, sums, shift)
    return sums[:, None, :] if crossed else sums


def _corr_from_sums(s: np.ndarray) -> np.ndarray:
    """Pearson correlation from the six sums; NaN without weight or without variance."""
    tot, su, sv, suu, svv, suv = s
    with np.errstate(divide="ignore", invalid="ignore"):
        cuv = suv - su * sv / tot
        vu = suu - su * su / tot
        vv = svv - sv * sv / tot
        r = cuv / np.sqrt(vu * vv)
        ok = (tot > 0) & (vu > VAR_TOL * suu) & (vv > VAR_TOL * svv)
    return np.where(ok, np.clip(r, -1.0, 1.0), np.nan)


def _result(a: np.ndarray, one: bool):
    """Drop the axis of the column pairs when the scores had one axis."""
    if not one:
        return a
    a = a[..., 0]
    return a[()] if a.ndim == 0 else a


def pearson(x, y, weights=None, *, crossed: bool = False):
    """Pearson correlation of x and y column by column over the edges where both are defined, with weights:
    sum w (x - mx)(y - my) / sqrt(sum w (x - mx)^2 sum w (y - my)^2), mx and my the weighted means.

    ``x``, ``y``: (n,) or (n, R).  ``weights``: None, (n,) or (n, G), non-negative (module docstring: G divides R,
    or ``crossed``).  Returns (R,), a float for scores with one axis, or (G, R) and (G,) with ``crossed``.  NaN
    where no edge has weight or a variance is zero.
    """
    u, one = _as_scores(x, "x")
    v, _ = _as_scores(y, "y")
    w = _as_weights(weights, u.shape[0])
    return _result(_corr_from_sums(_sums(u, v, w, crossed, True, True)), one)


# ----------------------------------------------------------------------------
# 3. Tetrachoric correlation
# ----------------------------------------------------------------------------


def _phi(x):
    return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)


def bvn_cdf(a, b, rho):
    """P(Z_1 <= a, Z_2 <= b) of a standard bivariate normal pair with correlation rho, |rho| < 1, by Owen's T
    function: Phi(a) / 2 + Phi(b) / 2 - T(a, (b - rho a) / (a s)) - T(b, (a - rho b) / (b s)) - beta, s =
    sqrt(1 - rho^2), beta = 0 when a b > 0 or (a b = 0 and a + b >= 0) and 1/2 otherwise (Owen 1956).  Arrays
    broadcast."""
    a, b, rho = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                                    np.asarray(rho, dtype=float))
    s = np.sqrt((1.0 - rho) * (1.0 + rho))
    with np.errstate(divide="ignore", invalid="ignore"):
        # T(0, +-inf) = +-1/4: the limit of the first argument at 0 has the sign of the other threshold
        ta = np.where(a == 0, 0.25 * np.sign(b), owens_t(a, (b - rho * a) / (a * s)))
        tb = np.where(b == 0, 0.25 * np.sign(a), owens_t(b, (a - rho * b) / (b * s)))
    ab = a * b
    beta = np.where((ab > 0) | ((ab == 0) & (a + b >= 0)), 0.0, 0.5)
    out = 0.5 * ndtr(a) + 0.5 * ndtr(b) - ta - tb - beta
    out = np.where((a == 0) & (b == 0), 0.25 + np.arcsin(rho) / (2.0 * np.pi), out)
    return out[()] if out.ndim == 0 else out


def _bvn_pdf(a, b, rho):
    """The standard bivariate normal density at (a, b): the derivative of :func:`bvn_cdf` in rho."""
    om = (1.0 - rho) * (1.0 + rho)
    return np.exp(-(a * a - 2.0 * rho * a * b + b * b) / (2.0 * om)) / (2.0 * np.pi * np.sqrt(om))


def _solve_rho(a: np.ndarray, b: np.ndarray, p11: np.ndarray, max_iter: int) -> tuple[np.ndarray, np.ndarray]:
    """rho in [-CLIP, CLIP] with Phi_2(a, b; rho) = p11, the nearer end when the root is outside; vectors.
    Returns (rho, converged).  Newton steps inside a bracket that every evaluation narrows; a bisection whenever
    the Newton step leaves the bracket or does not halve the previous step, and only bisections after
    ``_NEWTON_ITERS`` iterations, so that ``MAX_ITER`` iterations always suffice."""
    m = a.size
    rho = np.full(m, np.nan)
    conv = np.ones(m, dtype=bool)
    below = bvn_cdf(a, b, -CLIP) >= p11
    above = bvn_cdf(a, b, CLIP) <= p11
    rho[above] = CLIP
    rho[below] = -CLIP
    act = np.flatnonzero(~(below | above))
    if act.size == 0:
        return rho, conv
    a, b, p11 = a[act], b[act], p11[act]
    lo = np.full(act.size, -CLIP)
    hi = np.full(act.size, CLIP)
    r = np.clip((p11 - ndtr(a) * ndtr(b)) / (_phi(a) * _phi(b)), -0.9, 0.9)     # first-order start at rho = 0
    last = np.full(act.size, 2.0 * CLIP)                                         # the size of the previous step
    todo = np.arange(act.size)
    for it in range(max_iter):
        at, bt, rt = a[todo], b[todo], r[todo]
        f = bvn_cdf(at, bt, rt) - p11[todo]
        d = _bvn_pdf(at, bt, rt)
        lt = np.where(f < 0, rt, lo[todo])
        ht = np.where(f > 0, rt, hi[todo])
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = rt - f / d
            bisect = ~((newton > lt) & (newton < ht)) | (np.abs(2.0 * f) > np.abs(last[todo] * d))
        new = np.where(bisect | (it >= _NEWTON_ITERS), 0.5 * (lt + ht), newton)
        new = np.where(f == 0, rt, new)
        step = np.abs(new - rt)
        lo[todo], hi[todo], r[todo], last[todo] = lt, ht, new, step
        todo = todo[step > RHO_TOL]
        if todo.size == 0:
            break
    conv_act = np.ones(act.size, dtype=bool)
    conv_act[todo] = False
    rho[act] = r
    conv[act] = conv_act
    return rho, conv


def tetrachoric_table(n11, n10, n01, n00, *, max_iter: int = MAX_ITER):
    """Tetrachoric correlation of 2 x 2 tables of (weighted) counts, n_ab the count of (first = a, second = b):
    thresholds from the two margins, then the bivariate-normal likelihood of the table maximised over rho in
    [-0.999, 0.999] (``assoc.estimator``; module docstring).  Arrays broadcast.

    Returns ``(rho, failed)``.  A table with an empty cell has its maximum at the boundary: 0.999 when (1, 0) or
    (0, 1) is empty, -0.999 when (1, 1) or (0, 0) is.  NaN without a failure when a margin is 0 or the table is
    empty (a prevalence of 0 or 1); NaN with ``failed`` when the maximisation did not converge in ``max_iter``
    iterations.
    """
    n11, n10, n01, n00 = np.broadcast_arrays(*(np.asarray(t, dtype=float) for t in (n11, n10, n01, n00)))
    if (n11 < 0).any() or (n10 < 0).any() or (n01 < 0).any() or (n00 < 0).any():
        raise ValueError("the cells of a table must be non-negative")
    tot = n11 + n10 + n01 + n00
    with np.errstate(divide="ignore", invalid="ignore"):
        p1 = (n11 + n10) / tot
        p2 = (n11 + n01) / tot
        p11 = n11 / tot
        ok = (tot > 0) & (p1 > 0) & (p1 < 1) & (p2 > 0) & (p2 < 1)
    rho = np.full(tot.shape, np.nan)
    failed = np.zeros(tot.shape, dtype=bool)
    upper = ok & ((n10 == 0) | (n01 == 0))
    lower = ok & ((n11 == 0) | (n00 == 0))
    rho[upper] = CLIP
    rho[lower] = -CLIP
    inner = ok & ~upper & ~lower
    if inner.any():
        r, conv = _solve_rho(ndtri(p1[inner]), ndtri(p2[inner]), p11[inner], max_iter)
        rho[inner] = np.where(conv, r, np.nan)
        failed[inner] = ~conv
    return (rho[()], failed[()]) if rho.ndim == 0 else (rho, failed)


def _check_binary(s: np.ndarray, first: bool, second: bool) -> None:
    """A column of 0 and 1 has sum w m^2 = sum w m."""
    for flag, k in ((first, 1), (second, 2)):
        if flag and not np.allclose(s[k + 2], s[k], rtol=BINARY_TOL, atol=0.0, equal_nan=True):
            raise ValueError("a 0/1 property must hold 0, 1 or NaN")


def _tetrachoric_from_sums(s: np.ndarray, max_iter: int) -> tuple[np.ndarray, np.ndarray]:
    """The table of two uncentred 0/1 columns from their sums, then :func:`tetrachoric_table`."""
    _check_binary(s, True, True)
    tot, s1, s2, _, _, s12 = s
    n10 = np.maximum(s1 - s12, 0.0)
    n01 = np.maximum(s2 - s12, 0.0)
    n00 = np.maximum(tot - s1 - s2 + s12, 0.0)
    return tetrachoric_table(s12, n10, n01, n00, max_iter=max_iter)


def tetrachoric(m1, m2, weights=None, *, crossed: bool = False, max_iter: int = MAX_ITER):
    """Tetrachoric correlation of two 0/1 arrays column by column, over the edges where both are defined: the
    (weighted) 2 x 2 table of each column pair, then :func:`tetrachoric_table`.

    ``m1``, ``m2``: (n,) or (n, R) of 0, 1 and NaN.  ``weights`` and ``crossed`` as in :func:`pearson`.  Returns
    ``(rho, failed)`` of shape (R,), scalars for one axis, (G, R) or (G,) with ``crossed``.
    """
    u, one = _as_scores(m1, "m1")
    v, _ = _as_scores(m2, "m2")
    w = _as_weights(weights, u.shape[0])
    rho, failed = _tetrachoric_from_sums(_sums(u, v, w, crossed, False, False), max_iter)
    return _result(rho, one), _result(failed, one)


# ----------------------------------------------------------------------------
# 4. Biserial correlation
# ----------------------------------------------------------------------------


def _biserial_from_sums(s: np.ndarray) -> np.ndarray:
    """r_pb sqrt(p (1 - p)) / phi(Phi^-1(p)) from the sums of a continuous first and an uncentred 0/1 second
    column; p = the weighted prevalence over the edges used.  NaN when p is 0 or 1."""
    _check_binary(s, False, True)
    r_pb = _corr_from_sums(s)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = s[2] / s[0]
        ok = (p > 0) & (p < 1)
    q = np.where(ok, p, 0.5)
    return np.where(ok, r_pb * np.sqrt(q * (1.0 - q)) / _phi(ndtri(q)), np.nan)


def biserial(x, m, weights=None, *, crossed: bool = False):
    """Biserial correlation of a continuous array x with a 0/1 array m column by column: r_pb sqrt(p (1 - p)) /
    phi(Phi^-1(p)), r_pb the (weighted) Pearson correlation of x with m and p the (weighted) prevalence of m, both
    over the edges where x and m are defined (``assoc.estimator``).  It is not confined to [-1, 1].

    Shapes, ``weights`` and ``crossed`` as in :func:`pearson`.  NaN where p is 0 or 1.
    """
    u, one = _as_scores(x, "x")
    v, _ = _as_scores(m, "m")
    w = _as_weights(weights, u.shape[0])
    return _result(_biserial_from_sums(_sums(u, v, w, crossed, True, False)), one)


# ----------------------------------------------------------------------------
# 5. to 7. The quantities of a split, the split averages, rhohat
# ----------------------------------------------------------------------------


class SplitQuantities(NamedTuple):
    """Per split: the two reliabilities and the cross-fitted correlation; NaN where a quantity is not defined.
    Shape (R,), or (G, R) with crossed weights."""

    rel_x: np.ndarray
    rel_y: np.ndarray
    r_cross: np.ndarray
    failed: np.ndarray           # bool: a tetrachoric maximisation of the split did not converge


def _split_quantities(x1, x2, y1, y2, binary_x: bool, binary_y: bool, w, crossed: bool,
                      max_iter: int) -> SplitQuantities:
    _same_shape(x1, x2, y1, y2)
    if binary_x and binary_y:
        raise ValueError("at most one property of a pair is 0/1")
    if binary_x:
        rel_x, failed = _tetrachoric_from_sums(_sums(x1, x2, w, crossed, False, False), max_iter)
    else:
        rel_x = _corr_from_sums(_sums(x1, x2, w, crossed, True, True))
    if binary_y:
        rel_y, failed = _tetrachoric_from_sums(_sums(y1, y2, w, crossed, False, False), max_iter)
    else:
        rel_y = _corr_from_sums(_sums(y1, y2, w, crossed, True, True))
    if binary_y:                 # corr(X^(1), Y^(2)) and corr(X^(2), Y^(1)), the continuous column first
        c12 = _biserial_from_sums(_sums(x1, y2, w, crossed, True, False))
        c21 = _biserial_from_sums(_sums(x2, y1, w, crossed, True, False))
    elif binary_x:
        c12 = _biserial_from_sums(_sums(y2, x1, w, crossed, True, False))
        c21 = _biserial_from_sums(_sums(y1, x2, w, crossed, True, False))
    else:
        c12 = _corr_from_sums(_sums(x1, y2, w, crossed, True, True))
        c21 = _corr_from_sums(_sums(x2, y1, w, crossed, True, True))
        failed = np.zeros(rel_x.shape, dtype=bool)
    return SplitQuantities(rel_x, rel_y, 0.5 * (c12 + c21), failed)


def split_quantities(x1, x2, y1, y2, *, binary_x: bool = False, binary_y: bool = False, weights=None,
                     crossed: bool = False, max_iter: int = MAX_ITER) -> SplitQuantities:
    """rel_X,r, rel_Y,r and the cross-fitted r^x_XY,r of each split (``assoc.estimator``).

    ``x1``, ``x2``, ``y1``, ``y2``: (n, R), the half-1 and half-2 scores of X and of Y in R splits, column r of
    the four arrays being one split; a continuous property already RIN-transformed, a 0/1 property as 0, 1, NaN
    with its flag ``binary_x`` or ``binary_y`` set (at most one).  ``weights`` and ``crossed``: module docstring.

    A continuous property has rel = the Pearson correlation of its two halves, a 0/1 property the tetrachoric
    correlation.  r^x = [corr(X^(1), Y^(2)) + corr(X^(2), Y^(1))] / 2, Pearson, or biserial with the prevalence of
    the 0/1 half that enters the term; it is NaN when either term is.  Every correlation is over the edges where
    its two columns are defined.  Returns arrays of shape (R,), or (G, R) with ``crossed``.
    """
    a1, _ = _as_scores(x1, "x1")
    a2, _ = _as_scores(x2, "x2")
    b1, _ = _as_scores(y1, "y1")
    b2, _ = _as_scores(y2, "y2")
    w = _as_weights(weights, a1.shape[0])
    return _split_quantities(a1, a2, b1, b2, binary_x, binary_y, w, crossed, max_iter)


def z_average(values, axis: int = -1) -> tuple[np.ndarray, np.ndarray]:
    """tanh(mean fisher_z(values)) along ``axis`` over the entries that are not NaN (``common.fisher_z``, clip
    0.999), and their number.  NaN where no entry contributes."""
    z = fisher_z(values)
    ok = ~np.isnan(z)
    count = ok.sum(axis=axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(count > 0, np.where(ok, z, 0.0).sum(axis=axis) / count, np.nan)
    return np.tanh(mean), count


def disattenuate(r_cross, rel_x, rel_y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """rhohat = r^x / sqrt(rel_X rel_Y) when both rel > 0, clipped to [-0.999, 0.999]; whether it was clipped;
    z^ = atanh(rhohat).  NaN (no estimate) when a reliability is not positive or a quantity is NaN."""
    r, rx, ry = np.broadcast_arrays(np.asarray(r_cross, dtype=float), np.asarray(rel_x, dtype=float),
                                    np.asarray(rel_y, dtype=float))
    ok = (rx > 0) & (ry > 0) & ~np.isnan(r)
    raw = np.full(r.shape, np.nan)
    raw[ok] = r[ok] / np.sqrt(rx[ok] * ry[ok])
    with np.errstate(invalid="ignore"):
        clipped = ok & (np.abs(raw) > CLIP)
    rhohat = np.clip(raw, -CLIP, CLIP)
    return rhohat, clipped, np.arctanh(rhohat)


class PairBlock(NamedTuple):
    """The estimates of a pair for B replicates of S splits each.  Fields of shape (B,); ``split`` holds the
    per-split quantities with shape (B, S)."""

    rel_x: np.ndarray            # split-averaged reliabilities and cross-fitted correlation (z scale)
    rel_y: np.ndarray
    r_cross: np.ndarray
    rhohat: np.ndarray           # NaN when a reliability is not positive
    clipped: np.ndarray          # bool: rhohat was clipped to +-0.999
    z: np.ndarray                # atanh(rhohat)
    n_rel_x: np.ndarray          # int: the splits that contribute to each average
    n_rel_y: np.ndarray
    n_cross: np.ndarray
    failed: np.ndarray           # bool: a tetrachoric maximisation did not converge in a split of the replicate
    split: SplitQuantities


def evaluate_block(x1, x2, y1, y2, *, binary_x: bool = False, binary_y: bool = False, weights=None,
                   splits_per_replicate: int | None = None, crossed: bool = False,
                   max_iter: int = MAX_ITER) -> PairBlock:
    """The estimator of a pair on a block of splits: per-split reliabilities and cross-fitted correlations
    (:func:`split_quantities`), their averages on the z scale over the splits of each replicate
    (:func:`z_average`), rhohat with its clip flag and z^ (:func:`disattenuate`).

    ``x1``, ``x2``, ``y1``, ``y2``: (n, R) half-scores as in :func:`split_quantities`.

    * Without ``crossed``: the R columns are B replicates of S = ``splits_per_replicate`` adjacent splits (column
      b S + s is split s of replicate b); S defaults to R / G for weights with G columns, to R otherwise (one
      replicate: the point estimate).  ``weights``: None, (n,), or (n, B), one weight column per replicate (the
      weighted moments of ``assoc.bootstrap`` (5)).
    * With ``crossed=True``: the R columns are the S = R splits of fixed half-scores and each of the B = G
      columns of ``weights`` (n, G) gives one replicate (reweighting without recomputed half-scores).

    A split whose quantity is NaN is left out of that quantity's average and the counts say how many entered.
    Returns a :class:`PairBlock` with fields of shape (B,) and per-split arrays (B, S).
    """
    a1, _ = _as_scores(x1, "x1")
    a2, _ = _as_scores(x2, "x2")
    b1, _ = _as_scores(y1, "y1")
    b2, _ = _as_scores(y2, "y2")
    w = _as_weights(weights, a1.shape[0])
    nsplit = a1.shape[1]
    g = 1 if w is None else w.shape[1]
    if crossed:
        if splits_per_replicate not in (None, nsplit):
            raise ValueError("with crossed weights every replicate has all the splits")
        shape = (g, nsplit)
    else:
        per = splits_per_replicate if splits_per_replicate is not None else (nsplit // g if nsplit % g == 0 else 0)
        if per <= 0 or nsplit % per or g not in (1, nsplit // per):
            raise ValueError(f"{nsplit} splits, {g} weight columns and splits_per_replicate = "
                             f"{splits_per_replicate} do not form replicates")
        shape = (nsplit // per, per)
    sq = _split_quantities(a1, a2, b1, b2, binary_x, binary_y, w, crossed, max_iter)
    sq = SplitQuantities(*(q.reshape(shape) for q in sq))
    rel_x, n_x = z_average(sq.rel_x)
    rel_y, n_y = z_average(sq.rel_y)
    r_cross, n_c = z_average(sq.r_cross)
    rhohat, clipped, z = disattenuate(r_cross, rel_x, rel_y)
    return PairBlock(rel_x, rel_y, r_cross, rhohat, clipped, z, n_x, n_y, n_c, sq.failed.any(axis=1), sq)


# ----------------------------------------------------------------------------
# 8. P-split
# ----------------------------------------------------------------------------


class PSplit(NamedTuple):
    """The per-split ratio averaged on z."""

    rho: np.ndarray              # tanh of the mean z; NaN when no split contributes
    z: np.ndarray
    n_used: np.ndarray           # int: the splits in the average
    n_nonpositive: np.ndarray    # int: the splits left out for a reliability <= 0


def p_split(rel_x, rel_y, r_cross, axis: int = -1) -> PSplit:
    """The comparator P-split of ``sim.assoc_methods``: tanh(mean_r fisher_z(r^x_r / sqrt(rel_X,r rel_Y,r))) over
    the splits along ``axis``.  A split with a reliability <= 0 is left out and counted; a split with a quantity
    that is NaN is left out too.  The clip 0.999 of ``common.fisher_z`` applies to each ratio."""
    r, rx, ry = np.broadcast_arrays(np.asarray(r_cross, dtype=float), np.asarray(rel_x, dtype=float),
                                    np.asarray(rel_y, dtype=float))
    with np.errstate(invalid="ignore"):
        nonpos = (rx <= 0) | (ry <= 0)
        ok = (rx > 0) & (ry > 0) & ~np.isnan(r)
    ratio = np.full(r.shape, np.nan)
    ratio[ok] = r[ok] / np.sqrt(rx[ok] * ry[ok])
    rho, used = z_average(ratio, axis=axis)
    return PSplit(rho, np.arctanh(rho), used, nonpos.sum(axis=axis))


# ----------------------------------------------------------------------------
# 9. Method of moments
# ----------------------------------------------------------------------------


class MomEstimate(NamedTuple):
    """The method-of-moments estimate and its three corrected moments."""

    rho: float                   # NaN when a corrected variance is not positive
    cov: float                   # cov(X^f, Y^f) - mean_e c_e
    var_x: float                 # var X^f - mean_e v^X_e
    var_y: float
    n_edges: int


def _row_mean(a: np.ndarray) -> np.ndarray:
    """Mean of each row over its entries that are not NaN; NaN for a row without one."""
    ok = ~np.isnan(a)
    count = ok.sum(axis=1)
    return np.where(count > 0, np.where(ok, a, 0.0).sum(axis=1) / np.maximum(count, 1), np.nan)


def method_of_moments(xf, yf, x1, x2, y1, y2) -> MomEstimate:
    """The method-of-moments estimate of ``assoc.sensitivities`` for two continuous properties on the raw scale:
    rho = [cov(X^f, Y^f) - mean_e c_e] / sqrt[(var X^f - mean_e v^X_e)(var Y^f - mean_e v^Y_e)], with
    v^X_e = mean_r (X^(1)_e,r - X^(2)_e,r)^2 / 4 and c_e = mean_r (X^(1)_e,r - X^(2)_e,r)(Y^(1)_e,r - Y^(2)_e,r) / 4.

    ``xf``, ``yf``: (n,) raw full-data scores; ``x1``, ``x2``, ``y1``, ``y2``: (n, R) raw half-scores of the R
    splits.  The mean over r of an edge runs over the splits where the differences are defined; the edges used are
    those with both full-data scores and all three per-edge terms; cov and var have the divisor n - 1.  The
    estimate is not clipped.  NaN when a corrected variance is not positive or fewer than two edges are used.
    """
    xf = np.asarray(xf, dtype=float)
    yf = np.asarray(yf, dtype=float)
    a1, _ = _as_scores(x1, "x1")
    a2, _ = _as_scores(x2, "x2")
    b1, _ = _as_scores(y1, "y1")
    b2, _ = _as_scores(y2, "y2")
    _same_shape(a1, a2, b1, b2)
    if xf.shape != (a1.shape[0],) or yf.shape != xf.shape:
        raise ValueError("the full-data scores must have shape (n,)")
    dx = a1 - a2
    dy = b1 - b2
    vx = _row_mean(dx * dx) / 4.0
    vy = _row_mean(dy * dy) / 4.0
    ce = _row_mean(dx * dy) / 4.0
    use = ~(np.isnan(xf) | np.isnan(yf) | np.isnan(vx) | np.isnan(vy) | np.isnan(ce))
    n = int(use.sum())
    if n < 2:
        return MomEstimate(float("nan"), float("nan"), float("nan"), float("nan"), n)
    xc = xf[use] - xf[use].mean()
    yc = yf[use] - yf[use].mean()
    cov = float(xc @ yc / (n - 1) - ce[use].mean())
    var_x = float(xc @ xc / (n - 1) - vx[use].mean())
    var_y = float(yc @ yc / (n - 1) - vy[use].mean())
    rho = cov / np.sqrt(var_x * var_y) if var_x > 0 and var_y > 0 else float("nan")
    return MomEstimate(float(rho), cov, var_x, var_y, n)


# ----------------------------------------------------------------------------
# 10. Missing shares
# ----------------------------------------------------------------------------


class MissingShare(NamedTuple):
    """The share of edges on which a property is missing."""

    per_split: np.ndarray        # (R,): edges without the score in at least one half of the split
    per_half: np.ndarray         # (2, R): edges without the score in half 1 and in half 2
    mean: float                  # the mean of ``per_split`` over the splits
    flagged: bool                # the mean exceeds 10%


def missing_share(x1, x2) -> MissingShare:
    """The share of the edges on which a property is not defined, per split, its mean over the splits and the flag
    'missing for more than 10% of the edges' (``assoc.estimator``).

    ``x1``, ``x2``: (n, R) half-scores (NaN = not defined) over the whole edge set.  An edge is missing in a split
    when either half lacks the score: it then leaves the split's reliability.
    """
    a1, _ = _as_scores(x1, "x1")
    a2, _ = _as_scores(x2, "x2")
    _same_shape(a1, a2)
    m1 = np.isnan(a1)
    m2 = np.isnan(a2)
    either = m1 | m2
    if either.size == 0:
        return MissingShare(either.mean(axis=0), np.stack([m1.mean(axis=0), m2.mean(axis=0)]), float("nan"), False)
    share = Fraction(int(either.sum()), either.size)             # exact: 10% itself is not 'more than 10%'
    return MissingShare(either.mean(axis=0), np.stack([m1.mean(axis=0), m2.mean(axis=0)]), float(share),
                        share > MISSING_FLAG)
