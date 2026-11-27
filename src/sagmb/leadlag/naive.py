"""Naive and diagnostic methods of the lead-lag component (C2): M1, M2, M3, M4, M5, M5z, M6 and M13.

Keys followed (``PRESPECIFIED``): ``leadlag.naive_methods`` (the definitions), ``sim.leadlag_methods`` (which
method runs where, with its B, and 'p-values of null draws are (1 + b)/(B + 1)'), ``shared.p_value_empirical``,
``sim.leadlag_pseudotime_modes`` (the time of M1 and M2), ``leadlag.size_formula`` (what it takes from M3 and M6),
``leadlag.tier_a`` (M1 and M2 'as in the legacy implementation'), ``leadlag.theta_p`` and
``shared.pair_orientation`` (one orientation for the data, every shuffle and every resample).

Every method takes arrays and a ``numpy.random.Generator`` and computes all pairs and all draws of a dataset with
array operations.  ``X`` is the matrix of the evaluated genes (cells x genes; dense or scipy sparse; the values
x = log1p(1e4 Y / lib) that the caller computes), pairs are two index arrays ``ix`` (the TF) and ``iy`` (the
target) into its gene axis, and only the genes of the pairs are worked on.  A window-dependent result is a dict
keyed by the window (0.05, 0.1, 0.2).  The orientation ``s`` of theta_P is an argument: None takes the sign of
rho_P(0) of the curves on the data at each window (+1 at 0), which is the full-data orientation when the method
is given the full data; a mapping ``{window: array (pairs,)}`` passes it in.

* **M1**, the legacy replica (:func:`m1`): a DPT-scale time t (the caller's: tau in the oracle mode, the DPT
  scaled to [0, 1] otherwise, a placebo's u on a placebo); 50 equal-width bins between the smallest and the
  largest time, an empty bin has mean 0; r(l) = the Spearman correlation of the TF's bin means 1..50 - l with the
  target's l + 1..50 at lags l = -10..10 bins; D = s (mean of r over l > 0 - mean over l < 0) with s the reference
  sign of the pair; the peak-lag rule l* > 0 with s r(l*) > 0, l* the first lag of the largest s r(l); a cell-level
  shuffle of the times (B draws, one permutation of the cells per draw for all pairs); the one-sided 'TF leads'
  p from the draws with D* >= D and the two-sided p from |D*| >= |D|.  The formulas are those of the legacy code
  (:func:`legacy_bins`, :func:`lagged_spearman`, :func:`directionality`, :func:`peak_rule`).
* **M2** (:func:`m2`): M1 with both series of bin means replaced by their velocity proxy, the central difference
  of the Gaussian smooth with sigma = 2 bins (:func:`velocity_proxy`).
* **M3** (:func:`m3`): theta_P with a cell-level shuffle.  The u of the run's cells are permuted over them, the
  curves are fitted again with the run's donor effects, B draws, two-sided, the three windows from the same
  shuffles.  It also returns the variance of each pair's draws per window and, per gene, the mean autocorrelation
  function of its first 20 shuffle curves (:func:`lattice_acf`; ``leadlag.size_formula``).
* **M4** (:func:`m4`): circular shift of the target's lattice curve on the 2,000-point period by
  k ~ U{Lambda + 0.01, ..., 1 - Lambda - 0.01} in lattice steps; each window has its own draws.
* **M5** (:func:`m5`): IAAFT surrogates of the target's lattice curve on the 2,000-point period (:func:`iaaft`):
  from a random shuffle, at most 100 iterations (``IAAFT_MAX_ITER``) of the spectrum step and the rank step; the
  rank step is last, so a surrogate holds the values of the curve exactly.  It is the costly method: about 52 s
  for 88 pairs and B = 200, against about 1 s for each of the others; ``max_iter`` trades time for the fit of the
  spectrum.
* **M5z** (:func:`m5z`): the zero-cross-phase surrogate of the two lattice curves (:func:`zero_phase_surrogates`).
* **M6** (:func:`m6`): Poisson(1) cell weights with the ordering fixed; the percentile interval and the variance
  of theta_P (V_M6), and the same for theta_S and Delta_half.
* **M13** (:func:`m13`): the LEAP-style statistic, the largest Pearson correlation of the TF's values at ordered
  positions 1..n - l with the target's at l + 1..n over the lags l = round(i n / 100) cells (half up),
  i = 0..100 Lambda; null: permutations of the target's values over the cells; one-sided.

Null draws.  A p-value is (1 + b) / (B + 1) (:func:`empirical_p`), b the number of draws at least as extreme as
the value on the data; a draw that is not finite is left out and counted, so that B is the number of finite draws.
Variances have the divisor B - 1; percentile intervals are the 2.5% and 97.5% percentiles by linear
interpolation.  The order in which a method takes its draws from the generator is fixed and written in its
docstring, so that an explicit loop with the same generator gives the same numbers.

M3 and M6 call ``curves.Run.reorder`` and ``Run.reweight`` once per draw and ``theta`` once per block of draws;
M4, M5 and M5z work on lattice curves, a block of pairs at a time; the kernels of M1, M2, M13 and of the rank step
of M5 are numba functions that run serially and draw no random number.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping, Sequence

import numba
import numpy as np
import scipy.sparse as sp
from scipy import fft as sp_fft
from scipy.ndimage import gaussian_filter1d

from sagmb.leadlag import curves as cv
from sagmb.leadlag import theta as th

LAMBDAS = th.LAMBDAS
N_LATTICE = cv.N_LATTICE
N_PERIOD = N_LATTICE - 1                   # the lattice points 0..0.9995 are one period; the point 1 closes it
LEVEL = 0.95

# B of leadlag.naive_methods (the application); every method runs with B = 200 in the simulation
B_M1 = 500                                 # 'the legacy B; 200 in simulation' (M2 as M1)
B_M3 = 200
B_M4 = 500
B_M5 = 200                                 # simulation only
B_M5Z = 500
B_M6 = 200
B_M13 = 200
B_SIMULATION = 200

# M1 and M2: constants of the legacy code
LEGACY_BINS = 50
LEGACY_MAX_LAG = 10
LEGACY_MIN_LENGTH = 5                      # a lag with fewer bins has correlation 0
LEGACY_EDGE_PAD = 1e-10                    # added to the largest time for the upper edge of the last bin
LEGACY_EXPRESSED = 0.01                    # the legacy code analyses a pair when both largest bin means reach it
VELOCITY_SIGMA = 2.0                       # bins

N_ACF = 20                                 # M3: shuffle curves in a gene's mean ACF (leadlag.size_formula)
SHIFT_MARGIN = Fraction(1, 100)            # M4: the shift stays Lambda + 0.01 away from 0 and from 1
IAAFT_MAX_ITER = 100                       # M5: iterations of the two projections (spectrum, then ranks)
LEAP_STEPS = 100                           # M13: lags are multiples of n / 100 cells

_FULL_SORTS = 2                            # M5: iterations sorted from scratch; later ones start from the last order
_INSERTION_MOVES = 64                      # M5: moves per value after which a Shell sort finishes the row
_SHELL_GAPS = (701, 301, 132, 57, 23, 10, 4)
_ACF_NFFT = 4096                           # >= 2 * 2001 - 1: no wrap in the autocorrelation
_BLOCK_BYTES = 48 << 20                    # cap of one block of curves (genes or pairs, draws, 2001)
_DENSE_BYTES = 256 << 20                   # the genes of the pairs are held dense up to this size
_SUM_NNZ = 4_000_000                       # M1: cells x draws of one sparse product


# ----------------------------------------------------------------------------
# Shared pieces
# ----------------------------------------------------------------------------


def empirical_p(null, observed, *, two_sided: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """p = (1 + b) / (B + 1) (``shared.p_value_empirical``).

    ``null`` (..., B): the draws of a statistic; ``observed`` (...): its value on the data.  b counts the draws
    with |draw| >= |observed| (``two_sided``) or with draw >= observed.  A draw that is not finite is left out and
    B is the number of finite draws.  Returns (p, B); p is NaN when the observed value is not finite or no draw is.
    """
    null = np.asarray(null, dtype=np.float64)
    obs = np.asarray(observed, dtype=np.float64)
    ok = np.isfinite(null)
    n = ok.sum(axis=-1)
    a, o = (np.abs(null), np.abs(obs)) if two_sided else (null, obs)
    with np.errstate(invalid="ignore"):
        b = (ok & (a >= o[..., None])).sum(axis=-1)
    p = np.where(np.isfinite(obs) & (n > 0), (1.0 + b) / (n + 1.0), np.nan)
    return p, n


def draw_variance(draws) -> np.ndarray:
    """Variance of the finite draws along the last axis with divisor n - 1; NaN with fewer than two."""
    d = np.asarray(draws, dtype=np.float64)
    ok = np.isfinite(d)
    n = ok.sum(axis=-1)
    mean = np.where(ok, d, 0.0).sum(axis=-1) / np.maximum(n, 1)
    dev = np.where(ok, d - mean[..., None], 0.0)
    return np.where(n >= 2, (dev * dev).sum(axis=-1) / np.maximum(n - 1, 1), np.nan)


def percentile_interval(draws, level: float = LEVEL) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper): the (1 - level)/2 and (1 + level)/2 percentiles of the finite draws along the last axis, by
    linear interpolation between order statistics (the default rule of ``numpy.percentile``); NaN without draws."""
    lev = Fraction(repr(float(level)))
    if not 0 < lev < 1:
        raise ValueError(f"level must be in (0, 1), not {level}")
    d = np.sort(np.asarray(draws, dtype=np.float64), axis=-1)              # NaN sorts last
    n = np.isfinite(d).sum(axis=-1)
    out = []
    for q in (float((1 - lev) / 2), float((1 + lev) / 2)):
        pos = np.maximum(n - 1, 0) * q
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, np.maximum(n - 1, 0))
        a = np.take_along_axis(d, lo[..., None], axis=-1)[..., 0]
        b = np.take_along_axis(d, hi[..., None], axis=-1)[..., 0]
        out.append(np.where(n > 0, a + (b - a) * (pos - lo), np.nan))
    return out[0], out[1]


def _lams(lams: Sequence[float]) -> tuple[float, ...]:
    out = tuple(sorted({th.window(lam).lam for lam in lams}))
    if not out:
        raise ValueError("no window")
    return out


def _pair_index(ix, iy, n_genes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(genes, jx, jy): the genes of the pairs, sorted, and the pairs as indices into them."""
    ix, iy = np.asarray(ix), np.asarray(iy)
    if ix.ndim != 1 or ix.shape != iy.shape or ix.size == 0:
        raise ValueError("ix and iy must be 1-d index arrays of one length, at least one pair")
    if ix.dtype.kind not in "iu" or iy.dtype.kind not in "iu":
        raise ValueError("ix and iy must hold integer gene indices")
    both = np.concatenate([ix, iy]).astype(np.int64)
    if both.min() < 0 or both.max() >= n_genes:
        raise ValueError(f"a pair holds an index outside the gene axis (0..{n_genes - 1})")
    genes, inv = np.unique(both, return_inverse=True)
    inv = inv.astype(np.int64).ravel()
    return genes, np.ascontiguousarray(inv[:ix.size]), np.ascontiguousarray(inv[ix.size:])


def _dense(X, genes: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """The columns ``genes`` (and the rows ``rows``) of X as a dense float64 array."""
    if sp.issparse(X):
        sub = X.tocsc()[:, genes]
        if rows is not None:
            sub = sub.tocsr()[rows]
        return np.ascontiguousarray(sub.toarray(), dtype=np.float64)
    A = np.asarray(X)
    if A.ndim != 2:
        raise ValueError("X must be cells x genes")
    sub = A[:, genes] if rows is None else A[np.ix_(rows, genes)]
    return np.ascontiguousarray(sub, dtype=np.float64)


def _run_matrix(run: cv.Run, X, genes: np.ndarray):
    """The columns of X that the pairs use, for ``Run.sums``: dense unless that is large and X is sparse."""
    if X.ndim != 2 or X.shape[0] != run.n_total:
        raise ValueError("X must be cells x genes with the run's cells on axis 0")
    if sp.issparse(X) and run.n_total * genes.size * 8 > _DENSE_BYTES:
        return X.tocsc()[:, genes].tocsr()
    return _dense(X, genes)


def _full_curves(run: cv.Run, Xs, fit: cv.CurveFit | None, genes: np.ndarray, n_genes: int) -> np.ndarray:
    """Lattice curves (2001, genes of the pairs) on the data: those of ``fit`` (a fit of every column of X on
    this run) when it is given, a new fit otherwise."""
    if fit is None:
        return run.fit(Xs).m
    if fit.m.shape != (N_LATTICE, n_genes):
        raise ValueError("the fit is not a fit of the columns of X")
    return np.ascontiguousarray(fit.m[:, genes])


def _orientation(s, lams: tuple[float, ...]):
    if s is None:
        return None
    given = {th.window(k).lam: v for k, v in s.items()}
    return {lam: np.asarray(given[lam], dtype=np.float64) for lam in lams}


def _draw_block(n_rows: int, n_draws: int) -> int:
    """Draws per block of curves (rows, draws, 2001) under the memory cap."""
    return int(max(1, min(n_draws, _BLOCK_BYTES // (n_rows * N_LATTICE * 8))))


@dataclass(frozen=True)
class NullTest:
    """theta_P of every pair at one window with the draws of a null method.

    ``estimate`` (pairs,): theta_P on the data with the orientation ``s`` (pairs,; +1, -1 or NaN); ``p`` (pairs,):
    the two-sided p = (1 + b) / (B + 1) with b = #{|draw| >= |estimate|}; ``variance`` (pairs,): the variance of
    the draws, divisor B - 1; ``n_draws`` (pairs,): the finite draws (B); ``draws`` (pairs, B), with ``s``.
    """
    lam: float
    estimate: np.ndarray
    s: np.ndarray
    p: np.ndarray
    variance: np.ndarray
    n_draws: np.ndarray
    draws: np.ndarray


def _null_test(lam: float, obs: th.PairStats, draws: np.ndarray) -> NullTest:
    p, n = empirical_p(draws, obs.theta_p, two_sided=True)
    return NullTest(lam=lam, estimate=obs.theta_p, s=obs.s, p=p, variance=draw_variance(draws), n_draws=n,
                    draws=draws)


# ----------------------------------------------------------------------------
# M1 and M2: the legacy replica
# ----------------------------------------------------------------------------


def legacy_bins(t, n_bins: int = LEGACY_BINS) -> np.ndarray:
    """The bin of every cell as the legacy code cuts them: ``n_bins`` equal-width bins from the smallest finite
    time to the largest plus 1e-10; -1 for a cell without a finite time."""
    t = np.asarray(t, dtype=np.float64)
    valid = np.isfinite(t)
    if not valid.any():
        raise ValueError("no cell has a finite time")
    tv = t[valid]
    edges = np.linspace(tv.min(), tv.max() + LEGACY_EDGE_PAD, n_bins + 1)
    out = np.full(t.shape, -1, dtype=np.int64)
    out[valid] = np.clip(np.digitize(tv, edges) - 1, 0, n_bins - 1)
    return out


def velocity_proxy(bin_means, axis: int = -1) -> np.ndarray:
    """The velocity proxy of the legacy code along ``axis`` (the bins): the gradient (central differences, one-sided
    at the two ends) of the Gaussian smooth with sigma = 2 bins and the reflecting edge of the library."""
    b = np.asarray(bin_means, dtype=np.float64)
    return np.gradient(gaussian_filter1d(b, sigma=VELOCITY_SIGMA, axis=axis), axis=axis)


def _bin_means(Xv: np.ndarray, idx: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Means of the columns of ``Xv`` (cells, genes) over the bins ``idx`` (draws, cells) of every draw:
    (draws, genes, bins), 0 for an empty bin."""
    n_draws, n = idx.shape
    n_genes, n_bins = Xv.shape[1], counts.size
    out = np.empty((n_draws, n_genes, n_bins))
    step = max(1, _SUM_NNZ // max(n, 1))
    den = np.where(counts > 0, counts, 1).astype(np.float64)[None, :, None]
    for d0 in range(0, n_draws, step):
        part = idx[d0:d0 + step]
        k = part.shape[0]
        cols = (part.astype(np.int64) + n_bins * np.arange(k)[:, None]).T.ravel()   # per cell: its bin in each draw
        member = sp.csr_matrix((np.ones(cols.size), cols, np.arange(0, cols.size + 1, k)), shape=(n, k * n_bins))
        sums = np.asarray(member.T @ Xv).reshape(k, n_bins, n_genes)
        out[d0:d0 + k] = (sums / den).transpose(0, 2, 1)
    return out


@numba.njit(cache=True)
def _window_ranks(v, max_lag, pre, pre_ss, suf, suf_ss):
    """Centred average ranks of v[:n - k] (``pre[k, :n - k]``) and of v[k:] (``suf[k, :n - k]``), k = 0..max_lag,
    with their sums of squares.  The ranks of a shorter window follow from the longer one by taking out the value
    that leaves it; all sums are half-integers and exact."""
    n = v.size
    for i in range(n):
        less = 0
        equal = 0
        for j in range(n):
            if v[j] < v[i]:
                less += 1
            elif v[j] == v[i]:
                equal += 1
        r = less + 0.5 * (equal + 1)
        pre[0, i] = r
        suf[0, i] = r
    for k in range(1, max_lag + 1):
        m = n - k
        gone = v[m]                                   # leaves the prefix
        for i in range(m):
            r = pre[k - 1, i]
            if gone < v[i]:
                r -= 1.0
            elif gone == v[i]:
                r -= 0.5
            pre[k, i] = r
        gone = v[k - 1]                               # leaves the suffix
        for i in range(m):
            r = suf[k - 1, i + 1]
            x = v[k + i]
            if gone < x:
                r -= 1.0
            elif gone == x:
                r -= 0.5
            suf[k, i] = r
    for k in range(max_lag + 1):
        m = n - k
        mean = 0.5 * (m + 1)
        a = 0.0
        b = 0.0
        for i in range(m):
            x = pre[k, i] - mean
            pre[k, i] = x
            a += x * x
            x = suf[k, i] - mean
            suf[k, i] = x
            b += x * x
        pre_ss[k] = a
        suf_ss[k] = b


@numba.njit(cache=True)
def _rank_corr(a, ssa, b, ssb, m, min_len):
    """Correlation of two centred rank series of length m; 0 for a short or a constant series (the legacy rule)."""
    if m < min_len or ssa == 0.0 or ssb == 0.0:
        return 0.0
    s = 0.0
    for i in range(m):
        s += a[i] * b[i]
    return s / np.sqrt(ssa * ssb)


@numba.njit(cache=True)
def _legacy_kernel(series, jx, jy, max_lag, min_len, out):
    """``out[d, p, max_lag + l]`` = the Spearman correlation of the TF's series 1..n - l with the target's
    l + 1..n (l >= 0; the two exchanged for l < 0) for the draws ``series`` (draws, genes, n)."""
    n_draws, n_genes, n = series.shape
    pre = np.empty((n_genes, max_lag + 1, n))
    suf = np.empty((n_genes, max_lag + 1, n))
    pre_ss = np.empty((n_genes, max_lag + 1))
    suf_ss = np.empty((n_genes, max_lag + 1))
    for d in range(n_draws):
        for g in range(n_genes):
            _window_ranks(series[d, g], max_lag, pre[g], pre_ss[g], suf[g], suf_ss[g])
        for p in range(jx.size):
            a = jx[p]
            b = jy[p]
            for k in range(max_lag + 1):
                m = n - k
                out[d, p, max_lag + k] = _rank_corr(pre[a, k], pre_ss[a, k], suf[b, k], suf_ss[b, k], m, min_len)
                if k > 0:
                    out[d, p, max_lag - k] = _rank_corr(suf[a, k], suf_ss[a, k], pre[b, k], pre_ss[b, k], m,
                                                        min_len)


def lagged_spearman(series, ix, iy, max_lag: int = LEGACY_MAX_LAG) -> np.ndarray:
    """The lagged Spearman correlations of the legacy code.

    ``series``: (bins, genes) or (bins, genes, draws).  Returns r of shape (2 max_lag + 1, pairs) or
    (2 max_lag + 1, pairs, draws), lags -max_lag..max_lag: for l >= 0 the correlation (average ranks) of the TF's
    values 1..n - l with the target's l + 1..n, for l < 0 of the TF's -l + 1..n with the target's 1..n + l; 0 when
    fewer than 5 values are left or one side is constant.
    """
    a = np.asarray(series, dtype=np.float64)
    if a.ndim not in (2, 3):
        raise ValueError("series must be (bins, genes) or (bins, genes, draws)")
    genes, jx, jy = _pair_index(ix, iy, a.shape[1])
    b = a[:, genes].reshape(a.shape[0], genes.size, -1)
    out = np.empty((b.shape[2], jx.size, 2 * max_lag + 1))
    _legacy_kernel(np.ascontiguousarray(b.transpose(2, 1, 0)), jx, jy, max_lag, LEGACY_MIN_LENGTH, out)
    return out.transpose(2, 1, 0).reshape((2 * max_lag + 1, jx.size) + a.shape[2:])


def directionality(r, sign=1.0) -> np.ndarray:
    """D = mean over l > 0 of s r(l) - mean over l < 0 of s r(l); ``r`` has the lags on axis 0 (lag 0 in the
    middle) and ``sign`` broadcasts against its other axes."""
    r = np.asarray(r, dtype=np.float64)
    j = (r.shape[0] - 1) // 2
    return np.asarray(sign) * (r[j + 1:].mean(axis=0) - r[:j].mean(axis=0))


def peak_rule(r, sign=1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The peak-lag rule of the legacy code: l* = the first lag at which s r(l) is largest; the pair is
    'directionally consistent' when l* > 0 and s r(l*) > 0.  Returns (l* in bins, r(l*), consistent)."""
    r = np.asarray(r, dtype=np.float64)
    j = (r.shape[0] - 1) // 2
    sr = np.asarray(sign) * r
    k = np.argmax(sr, axis=0)
    top = np.take_along_axis(sr, k[None], axis=0)[0]
    return k - j, np.take_along_axis(r, k[None], axis=0)[0], (k > j) & (top > 0)


@dataclass(frozen=True)
class LegacyResult:
    """M1 (or M2) of every pair.

    ``d`` (pairs,): the directionality score D; ``p_leads``: the one-sided 'TF leads' p, b = #{D* >= D};
    ``p_two_sided``: b = #{|D*| >= |D|}; ``peak_lag`` (bins), ``peak_corr`` and ``consistent``: the peak-lag rule;
    ``expressed``: both largest bin means reach 0.01 (the pairs the legacy code analyses); ``corr``
    (21, pairs): r(l), l = -10..10; ``sign`` (pairs,): the reference sign; ``draws`` (pairs, B): D of the
    shuffles; ``n_draws`` (pairs,); ``n_cells``: the cells with a finite time; ``empty_bins``: bins without a cell.
    """
    d: np.ndarray
    p_leads: np.ndarray
    p_two_sided: np.ndarray
    peak_lag: np.ndarray
    peak_corr: np.ndarray
    consistent: np.ndarray
    expressed: np.ndarray
    corr: np.ndarray
    sign: np.ndarray
    draws: np.ndarray
    n_draws: np.ndarray
    n_cells: int
    empty_bins: int


def m1(t, X, ix, iy, rng: np.random.Generator, *, B: int = B_M1, sign=None, velocity: bool = False) -> LegacyResult:
    """M1, the legacy replica (``leadlag.naive_methods``, ``leadlag.tier_a``); with ``velocity`` M2.

    ``t`` (cells,): the DPT-scale time, NaN for a cell outside the run; ``X`` (cells x genes); ``ix``, ``iy``:
    the pairs; ``sign`` (pairs,): the reference sign of each pair, +1 (activation; the default, and the
    simulation's) or -1 (repression).  Draws: for b = 1..B one ``rng.permutation(n)`` over the n cells with a
    finite time, in sequence; cell i then has the time of cell ``perm[i]``, for all genes.
    """
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1 or X.ndim != 2 or X.shape[0] != t.size:
        raise ValueError("t needs one value per row of X")
    genes, jx, jy = _pair_index(ix, iy, X.shape[1])
    sgn = np.ones(jx.size) if sign is None else np.asarray(sign, dtype=np.float64)
    if sgn.shape != (jx.size,) or not np.all(np.abs(sgn) == 1.0):
        raise ValueError("sign must hold +1 or -1 for every pair")
    valid = np.flatnonzero(np.isfinite(t))
    bins = legacy_bins(t)[valid]
    counts = np.bincount(bins, minlength=LEGACY_BINS)
    Xv = _dense(X, genes, valid)
    idx = np.empty((B + 1, valid.size), dtype=np.int16)
    idx[0] = bins
    for b in range(B):
        idx[b + 1] = bins[rng.permutation(valid.size)]
    means = _bin_means(Xv, idx, counts)                                        # (1 + B, genes, bins)
    top = means[0].max(axis=1)
    series = velocity_proxy(means, axis=-1) if velocity else means
    corr = np.empty((B + 1, jx.size, 2 * LEGACY_MAX_LAG + 1))
    _legacy_kernel(np.ascontiguousarray(series), jx, jy, LEGACY_MAX_LAG, LEGACY_MIN_LENGTH, corr)
    d = directionality(corr.transpose(2, 1, 0), sgn[:, None])                  # (pairs, 1 + B)
    obs, draws = d[:, 0], np.ascontiguousarray(d[:, 1:])
    lag, peak, consistent = peak_rule(corr[0].T, sgn)
    p_one, n = empirical_p(draws, obs, two_sided=False)
    p_two, _ = empirical_p(draws, obs, two_sided=True)
    return LegacyResult(d=obs, p_leads=p_one, p_two_sided=p_two, peak_lag=lag, peak_corr=peak, consistent=consistent,
                        expressed=(top[jx] >= LEGACY_EXPRESSED) & (top[jy] >= LEGACY_EXPRESSED),
                        corr=np.ascontiguousarray(corr[0].T), sign=sgn, draws=draws, n_draws=n,
                        n_cells=int(valid.size), empty_bins=int((counts == 0).sum()))


def m2(t, X, ix, iy, rng: np.random.Generator, *, B: int = B_M1, sign=None) -> LegacyResult:
    """M2: M1 on the velocity proxy of both series of bin means (the velocity-velocity score of the legacy code).
    ``expressed`` is still read on the bin means.  Arguments and draws as :func:`m1`."""
    return m1(t, X, ix, iy, rng, B=B, sign=sign, velocity=True)


# ----------------------------------------------------------------------------
# M3: theta_P with a cell-level shuffle
# ----------------------------------------------------------------------------


def lattice_acf(m) -> np.ndarray:
    """The sample autocorrelation function of lattice curves at the lattice lags 0..2000.

    ``m`` (2001, ...).  Returns an array of the same shape with the lag on axis 0:
    R(l) = sum_j c_j c_(j+l) / sum_j c_j^2 over the overlapping lattice points (no wrap), c the curve minus its
    mean over the lattice; R(0) = 1.  NaN for a curve that is constant or holds a value that is not finite.
    """
    a = np.asarray(m, dtype=np.float64)
    if a.ndim < 1 or a.shape[0] != N_LATTICE:
        raise ValueError(f"curves need {N_LATTICE} lattice points on axis 0")
    rows = np.ascontiguousarray(a.reshape(N_LATTICE, -1).T)
    ok = np.isfinite(rows).all(axis=1) & (rows != rows[:, :1]).any(axis=1)
    c = np.where(ok[:, None], rows, 0.0)
    c -= c.mean(axis=1, keepdims=True)
    ss = np.einsum("ij,ij->i", c, c)
    ok &= ss > 0.0
    f = sp_fft.rfft(c, _ACF_NFFT, axis=1)
    r = sp_fft.irfft(f.real ** 2 + f.imag ** 2, _ACF_NFFT, axis=1)[:, :N_LATTICE]
    r = r / np.where(ok, ss, 1.0)[:, None]
    r[:, 0] = 1.0
    r[~ok] = np.nan
    return np.ascontiguousarray(r.T).reshape(a.shape)


@dataclass(frozen=True)
class M3Result:
    """M3 of every pair: ``windows[lam]`` is a :class:`NullTest` (``variance`` is V_null of
    ``leadlag.size_formula``).  ``acf`` (2001, genes of X): each gene's mean autocorrelation function over its
    first ``n_acf`` shuffle curves, the lag in lattice steps 0..2000 on axis 0, every curve's ACF divided by its
    own lag-0 term before the mean (so row 0 is 1); NaN for a gene of no pair and for a gene with a constant
    shuffle curve."""
    windows: dict[float, NullTest]
    acf: np.ndarray
    n_acf: int


def m3(run: cv.Run, X, ix, iy, rng: np.random.Generator, *, B: int = B_M3, lams: Sequence[float] = LAMBDAS,
       s: Mapping[float, object] | None = None, fit: cv.CurveFit | None = None, n_acf: int = N_ACF) -> M3Result:
    """M3: theta_P with a cell-level shuffle of the ordering (``leadlag.naive_methods``), two-sided.

    ``run``: the run of the data (its bandwidth, weights and donor adjustment are those of every shuffle);
    ``X`` (cells x genes); ``ix``, ``iy``: the pairs; ``s``: the orientation per window (None: that of the run's
    own curves); ``fit``: the fit of every column of X on ``run``, when the caller has it.  Draws: for b = 1..B
    one ``rng.permutation(n)`` over the n cells of the run in increasing position, in sequence; cell
    ``rows[i]`` then has the u of cell ``rows[perm[i]]``.  Cells sit at their bin centres in the curves, so the
    bins are what is permuted.  The windows share the shuffles.
    """
    lams = _lams(lams)
    genes, jx, jy = _pair_index(ix, iy, X.shape[1])
    Xs = _run_matrix(run, X, genes)
    obs = th.pair_statistics_windows(_full_curves(run, Xs, fit, genes, X.shape[1]), jx, jy, lams,
                                     s=_orientation(s, lams), spearman=False)
    s_used = {lam: obs[lam].s for lam in lams}
    rows = np.flatnonzero(run.in_run)
    centre = (run.bin[rows] + 0.5) / cv.N_BINS
    u = np.full(run.n_total, np.nan)
    draws = {lam: np.empty((jx.size, B)) for lam in lams}
    n_acf = int(min(n_acf, B))
    acf = np.zeros((N_LATTICE, genes.size))
    step = _draw_block(genes.size, B)
    block = np.empty((genes.size, step, N_LATTICE))
    for d0 in range(0, B, step):
        k = min(step, B - d0)
        for d in range(k):
            u[rows] = centre[rng.permutation(rows.size)]
            shuffled = run.reorder(u)
            m = shuffled.fit_sums(shuffled.sums(Xs)).m
            block[:, d, :] = m.T
            if d0 + d < n_acf:
                acf += lattice_acf(m)
        st = th.pair_statistics_windows(block[:, :k], jx, jy, lams, s=s_used, spearman=False, lattice_last=True)
        for lam in lams:
            draws[lam][:, d0:d0 + k] = st[lam].theta_p.reshape(jx.size, k)
    acf_all = np.full((N_LATTICE, X.shape[1]), np.nan)
    if n_acf > 0:
        acf_all[:, genes] = acf / n_acf
    return M3Result(windows={lam: _null_test(lam, obs[lam], draws[lam]) for lam in lams}, acf=acf_all, n_acf=n_acf)


# ----------------------------------------------------------------------------
# M4, M5 and M5z: surrogates of lattice curves
# ----------------------------------------------------------------------------


def _pair_curves(m, ix, iy) -> tuple[np.ndarray, np.ndarray]:
    """The lattice curves of the pairs as (pairs, 2001): X and Y."""
    m = np.asarray(m, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != N_LATTICE:
        raise ValueError(f"m must be lattice curves of shape ({N_LATTICE}, genes)")
    ix, iy = np.asarray(ix), np.asarray(iy)
    _pair_index(ix, iy, m.shape[1])
    return np.ascontiguousarray(m[:, ix].T), np.ascontiguousarray(m[:, iy].T)


def _surrogate_tests(m, ix, iy, lams: tuple[float, ...], s, B: int, make, per_window: bool) -> dict[float, NullTest]:
    """theta_P of the pairs on the data and on surrogates.

    ``make(p0, p1, lam)`` returns the surrogates of the pairs p0..p1-1 as (X or None, Y): arrays
    (pairs, B, 2001), None for the TF's curve when it is kept.  With ``per_window`` the surrogates are made anew
    for every window, the windows in increasing order; otherwise once, for all windows.
    """
    obs = th.pair_statistics_windows(m, np.asarray(ix), np.asarray(iy), lams, s=_orientation(s, lams),
                                     spearman=False)
    mx, _ = _pair_curves(m, ix, iy)
    n_pairs = mx.shape[0]
    draws = {lam: np.empty((n_pairs, B)) for lam in lams}
    step = int(max(1, _BLOCK_BYTES // (B * N_LATTICE * 8)))
    for group in ([(lam,) for lam in lams] if per_window else [lams]):
        for p0 in range(0, n_pairs, step):
            p1 = min(p0 + step, n_pairs)
            sx, sy = make(p0, p1, group[0])
            idx = np.arange(p1 - p0)
            st = th.pair_statistics_windows(mx[p0:p1] if sx is None else sx, idx, idx, group,
                                            s={lam: obs[lam].s[p0:p1] for lam in group}, spearman=False, m_y=sy,
                                            lattice_last=True)
            for lam in group:
                draws[lam][p0:p1] = st[lam].theta_p.reshape(p1 - p0, B)
    return {lam: _null_test(lam, obs[lam], draws[lam]) for lam in lams}


def shift_range(lam: float) -> tuple[int, int]:
    """The smallest and the largest shift of M4 in lattice steps: Lambda + 0.01 and 1 - Lambda - 0.01 (120 and
    1,880 at 0.05, 220 and 1,780 at 0.10, 420 and 1,580 at 0.20)."""
    q = Fraction(repr(th.window(lam).lam))
    lo, hi = (q + SHIFT_MARGIN) * N_PERIOD, (1 - q - SHIFT_MARGIN) * N_PERIOD
    if lo.denominator != 1 or hi.denominator != 1 or lo > hi:
        raise ValueError(f"window {lam}: the shift bounds are not lattice steps")
    return int(lo), int(hi)


def circular_shift(y, k) -> np.ndarray:
    """Curves shifted on the period [0, 1): ``y`` (pairs, 2001), ``k`` (pairs, B) in lattice steps.  Returns
    (pairs, B, 2001) with y*(u) = y(u - k / 2000 mod 1) at the points 0..0.9995; the point 1 takes the value of
    the point 0."""
    y = np.asarray(y, dtype=np.float64)
    k = np.asarray(k, dtype=np.int64)
    period = y[:, :N_PERIOD]
    win = np.lib.stride_tricks.sliding_window_view(np.concatenate([period, period], axis=1), N_PERIOD, axis=1)
    out = np.empty(k.shape + (N_LATTICE,))
    out[..., :N_PERIOD] = win[np.arange(y.shape[0])[:, None], (-k) % N_PERIOD]
    out[..., N_PERIOD] = out[..., 0]
    return out


def m4(m, ix, iy, rng: np.random.Generator, *, B: int = B_M4, lams: Sequence[float] = LAMBDAS,
       s: Mapping[float, object] | None = None) -> dict[float, NullTest]:
    """M4: circular shift of the target's lattice curve (``leadlag.naive_methods``), two-sided.

    ``m`` (2001, genes): the lattice curves of the data; ``ix``, ``iy``: the pairs.  The TF's curve is kept.
    Draws: for each window in increasing order one call
    ``rng.integers(lo, hi, size=(pairs, B), endpoint=True)`` with (lo, hi) = :func:`shift_range`: a shift per pair
    and draw.  Returns ``{window: NullTest}``.
    """
    lams = _lams(lams)
    _, my = _pair_curves(m, ix, iy)
    shifts = {}
    for lam in lams:
        lo, hi = shift_range(lam)
        shifts[lam] = rng.integers(lo, hi, size=(my.shape[0], B), endpoint=True)

    def make(p0, p1, lam):
        return None, circular_shift(my[p0:p1], shifts[lam][p0:p1])

    return _surrogate_tests(m, ix, iy, lams, s, B, make, per_window=True)


@numba.njit(cache=True)
def _gap_pass(keys, idx, gap, budget):
    """One insertion pass with a gap over ``keys`` (ascending), ``idx`` carried along.  With ``budget`` >= 0 the
    pass stops after that many moves and returns False; the arrays then hold a permutation of what they held."""
    n = keys.size
    moves = 0
    for a in range(gap, n):
        x = keys[a]
        b = a - gap
        if keys[b] > x:
            k = idx[a]
            while b >= 0 and keys[b] > x:
                keys[b + gap] = keys[b]
                idx[b + gap] = idx[b]
                b -= gap
                moves += 1
            keys[b + gap] = x
            idx[b + gap] = k
            if 0 <= budget < moves:
                return False
    return True


@numba.njit(cache=True)
def _rank_remap(z, order, sorted_values, budget, out, changed):
    """The rank step of IAAFT, row by row: ``order[i]`` becomes the argsort of ``z[i]`` and
    ``out[i, order[i, j]] = sorted_values[j]``; ``changed[i]`` says whether the order changed.

    ``order[i]`` holds a permutation on entry, the order of the last iteration.  An insertion sort started from it
    is close to linear when little has changed; when it needs more than ``budget`` moves, the row is finished by a
    Shell sort (the gaps of ``_SHELL_GAPS``, then 1).
    """
    n_rows, n = z.shape
    keys = np.empty(n)
    idx = np.empty(n, dtype=np.int64)
    for i in range(n_rows):
        zi = z[i]
        o = order[i]
        for a in range(n):
            idx[a] = o[a]
            keys[a] = zi[o[a]]
        if not _gap_pass(keys, idx, 1, budget):
            for gap in _SHELL_GAPS:
                if gap < n:
                    _gap_pass(keys, idx, gap, -1)
            _gap_pass(keys, idx, 1, -1)
        differs = False
        for a in range(n):
            if o[a] != idx[a]:
                differs = True
                o[a] = idx[a]
            out[i, idx[a]] = sorted_values[a]
        changed[i] = differs


def iaaft(y, rng: np.random.Generator, n_surrogates: int, max_iter: int = IAAFT_MAX_ITER) -> np.ndarray:
    """Iterative amplitude-adjusted Fourier transform surrogates of one series.

    ``y`` (N,).  Returns (n_surrogates, N).  Start: ``rng.permuted(tile(y, (n_surrogates, 1)), axis=1)``, a random
    shuffle of the values per surrogate.  An iteration gives the series the amplitude spectrum of ``y`` with its
    own phases, then replaces its values by the values of ``y`` in the same rank order.  It stops for a surrogate
    whose rank order no longer changes, and after ``max_iter`` iterations.  The rank step is last, so every
    surrogate holds exactly the values of ``y``; its spectrum is that of ``y`` approximately.
    """
    y = np.ascontiguousarray(y, dtype=np.float64)
    if y.ndim != 1 or y.size < 2:
        raise ValueError("y must be a series")
    n = y.size
    values = np.sort(y)
    amplitude = np.abs(sp_fft.rfft(y))
    r = rng.permuted(np.tile(y, (n_surrogates, 1)), axis=1)
    out = np.empty_like(r)
    active = np.arange(n_surrogates)
    order = np.empty((n_surrogates, n), dtype=np.int64)
    for it in range(int(max_iter)):
        f = sp_fft.rfft(r, axis=1)
        mag = np.abs(f)
        zero = mag == 0.0
        if zero.any():                                  # no phase to keep: phase 0
            f[zero] = 1.0
            mag[zero] = 1.0
        f *= amplitude / mag
        z = sp_fft.irfft(f, n=n, axis=1)
        changed = np.ones(active.size, dtype=np.bool_)
        r = np.empty_like(z)
        if it < _FULL_SORTS:
            new = np.argsort(z, axis=1)
            if it > 0:
                changed = (new != order).any(axis=1)
            order = new
            np.put_along_axis(r, order, np.broadcast_to(values, z.shape), axis=1)
        else:
            _rank_remap(z, order, values, _INSERTION_MOVES * n, r, changed)
        if not changed.all():
            out[active[~changed]] = r[~changed]
            active, r, order = active[changed], r[changed], order[changed]
            if active.size == 0:
                break
    out[active] = r
    return out


def m5(m, ix, iy, rng: np.random.Generator, *, B: int = B_M5, lams: Sequence[float] = LAMBDAS,
       s: Mapping[float, object] | None = None, max_iter: int = IAAFT_MAX_ITER) -> dict[float, NullTest]:
    """M5: IAAFT surrogates of the target's lattice curve on the 2,000-point period (``leadlag.naive_methods``:
    simulation only), two-sided.  The TF's curve is kept; the point 1 of a surrogate takes the value of its
    point 0; the windows share the surrogates.

    Draws: for each pair in order, the draws of ``iaaft(y, rng, B, max_iter)`` with y the target's curve at the
    points 0..0.9995.  Returns ``{window: NullTest}``.
    """
    lams = _lams(lams)
    _, my = _pair_curves(m, ix, iy)

    def make(p0, p1, lam):
        sy = np.empty((p1 - p0, B, N_LATTICE))
        for i in range(p1 - p0):
            sy[i, :, :N_PERIOD] = iaaft(my[p0 + i, :N_PERIOD], rng, B, max_iter)
        sy[:, :, N_PERIOD] = sy[:, :, 0]
        return None, sy

    return _surrogate_tests(m, ix, iy, lams, s, B, make, per_window=False)


def zero_phase_surrogates(x, y, phase) -> tuple[np.ndarray, np.ndarray]:
    """Zero-cross-phase surrogates of pairs of series.

    ``x``, ``y`` (pairs, N) with N even; ``phase`` (pairs, B, N/2 + 1): uniform numbers in [0, 1).  Both series
    lose their mean and are Fourier transformed.  A surrogate gives both the phase 2 pi ``phase`` at each
    frequency, keeps both amplitude spectra, and adds pi to the phase of y where the co-spectrum of the data
    (the real part of the cross-spectrum) is negative, so that the cross-phase is 0 or pi at every frequency.  At
    the Nyquist frequency the phase is 0 (``phase`` < 1/2) or pi.  The means are added back.  Returns (x*, y*),
    each (pairs, B, N).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.shape[1]
    mean_x, mean_y = x.mean(axis=1), y.mean(axis=1)
    fx = sp_fft.rfft(x - mean_x[:, None], axis=1)
    fy = sp_fft.rfft(y - mean_y[:, None], axis=1)
    amp_x, amp_y = np.abs(fx), np.abs(fy)
    amp_x[:, 0] = 0.0
    amp_y[:, 0] = 0.0
    amp_y = amp_y * np.where((fx * np.conj(fy)).real < 0.0, -1.0, 1.0)
    phase = np.asarray(phase, dtype=np.float64)
    angle = 2.0 * np.pi * phase
    e = np.empty(angle.shape, dtype=np.complex128)
    e.real = np.cos(angle)
    e.imag = np.sin(angle)
    e[..., -1] = np.where(phase[..., -1] < 0.5, 1.0, -1.0)
    sx = sp_fft.irfft(amp_x[:, None, :] * e, n=n, axis=-1) + mean_x[:, None, None]
    sy = sp_fft.irfft(amp_y[:, None, :] * e, n=n, axis=-1) + mean_y[:, None, None]
    return sx, sy


def m5z(m, ix, iy, rng: np.random.Generator, *, B: int = B_M5Z, lams: Sequence[float] = LAMBDAS,
        s: Mapping[float, object] | None = None) -> dict[float, NullTest]:
    """M5z: zero-cross-phase surrogates of the two lattice curves of a pair on the 2,000-point period
    (``leadlag.naive_methods``), two-sided.  The point 1 of a surrogate takes the value of its point 0; the
    windows share the surrogates.

    Draws: ``rng.random((B, 1001))`` for each pair in order (:func:`zero_phase_surrogates`).  Returns
    ``{window: NullTest}``.
    """
    lams = _lams(lams)
    mx, my = _pair_curves(m, ix, iy)

    def make(p0, p1, lam):
        phase = rng.random((p1 - p0, B, N_PERIOD // 2 + 1))
        sx = np.empty((p1 - p0, B, N_LATTICE))
        sy = np.empty((p1 - p0, B, N_LATTICE))
        sx[..., :N_PERIOD], sy[..., :N_PERIOD] = zero_phase_surrogates(mx[p0:p1, :N_PERIOD], my[p0:p1, :N_PERIOD],
                                                                         phase)
        sx[..., N_PERIOD] = sx[..., 0]
        sy[..., N_PERIOD] = sy[..., 0]
        return sx, sy

    return _surrogate_tests(m, ix, iy, lams, s, B, make, per_window=False)


# ----------------------------------------------------------------------------
# M6: Poisson(1) cell weights
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Interval:
    """A statistic of every pair with the percentile interval of its resamples: ``estimate`` (pairs,) on the
    data, ``lower`` and ``upper`` (the 2.5% and 97.5% percentiles of the finite draws at level 0.95),
    ``variance`` (divisor B - 1), ``n_draws`` (the finite draws) and ``draws`` (pairs, B)."""
    estimate: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    variance: np.ndarray
    n_draws: np.ndarray
    draws: np.ndarray


def _interval(estimate: np.ndarray, draws: np.ndarray, level: float) -> Interval:
    lower, upper = percentile_interval(draws, level)
    return Interval(estimate=estimate, lower=lower, upper=upper, variance=draw_variance(draws),
                    n_draws=np.isfinite(draws).sum(axis=-1), draws=draws)


@dataclass(frozen=True)
class M6Result:
    """M6 of every pair: ``theta_p[lam]`` and ``theta_s[lam]`` are :class:`Interval` (``theta_p[lam].variance``
    is V_M6), ``delta_half`` is the interval of q_Y - q_X (NaN where a half-rise position is undefined) and
    ``s[lam]`` the orientation used."""
    theta_p: dict[float, Interval]
    theta_s: dict[float, Interval]
    delta_half: Interval
    s: dict[float, np.ndarray]
    level: float


def m6(run: cv.Run, X, ix, iy, rng: np.random.Generator, *, B: int = B_M6, lams: Sequence[float] = LAMBDAS,
       s: Mapping[float, object] | None = None, fit: cv.CurveFit | None = None, spearman=True,
       level: float = LEVEL) -> M6Result:
    """M6: Poisson(1) cell weights with the ordering fixed (``leadlag.naive_methods``); the percentile intervals
    and variances of theta_P, theta_S and Delta_half (``sim.leadlag_methods``).

    Arguments as :func:`m3`.  ``spearman``: True, False or a mask over pairs (theta_S is NaN for the others, and
    costs time only for the genes of the pairs it is asked for).  The estimates and the orientation are those of
    the curves without weights.  Delta_half is given for every pair; the selection of the pairs with two
    monotone genes is the caller's.  Draws: for b = 1..B one ``rng.poisson(1.0, n)`` over the n cells of the run
    in increasing position, in sequence.  The weights enter the curves as ``curves.Run.reweight`` puts them: bin
    weights, sums and donor centring.  A draw on which the run cannot be fitted is not finite and is left out.
    """
    lams = _lams(lams)
    genes, jx, jy = _pair_index(ix, iy, X.shape[1])
    Xs = _run_matrix(run, X, genes)
    m_obs = _full_curves(run, Xs, fit, genes, X.shape[1])
    obs = th.pair_statistics_windows(m_obs, jx, jy, lams, s=_orientation(s, lams), spearman=spearman)
    s_used = {lam: obs[lam].s for lam in lams}
    rows = np.flatnonzero(run.in_run)
    draws_p = {lam: np.empty((jx.size, B)) for lam in lams}
    draws_s = {lam: np.empty((jx.size, B)) for lam in lams}
    q = np.empty((genes.size, B))
    step = _draw_block(genes.size, B)
    block = np.empty((genes.size, step, N_LATTICE))
    for d0 in range(0, B, step):
        k = min(step, B - d0)
        for d in range(k):
            w = np.zeros(run.n_total)
            w[rows] = rng.poisson(1.0, rows.size)
            try:
                weighted = run.reweight(w)
                m = weighted.fit_sums(weighted.sums(Xs)).m
            except ValueError:
                m = np.full((N_LATTICE, genes.size), np.nan)
            block[:, d, :] = m.T
            q[:, d0 + d] = cv.half_rise_position(m)
        st = th.pair_statistics_windows(block[:, :k], jx, jy, lams, s=s_used, spearman=spearman, lattice_last=True)
        for lam in lams:
            draws_p[lam][:, d0:d0 + k] = st[lam].theta_p.reshape(jx.size, k)
            draws_s[lam][:, d0:d0 + k] = st[lam].theta_s.reshape(jx.size, k)
    return M6Result(theta_p={lam: _interval(obs[lam].theta_p, draws_p[lam], level) for lam in lams},
                    theta_s={lam: _interval(obs[lam].theta_s, draws_s[lam], level) for lam in lams},
                    delta_half=_interval(th.delta_half(cv.half_rise_position(m_obs), jx, jy),
                                         th.delta_half(q, jx, jy), level),
                    s=s_used, level=float(level))


# ----------------------------------------------------------------------------
# M13: the LEAP-style statistic
# ----------------------------------------------------------------------------


def leap_lags(n: int, lam: float) -> np.ndarray:
    """The lags of M13 in cells: round(i n / 100), half up, for i = 0, 1, ..., 100 Lambda."""
    i = np.arange(th.window(lam).n_half + 1, dtype=np.int64)
    return (2 * i * int(n) + LEAP_STEPS) // (2 * LEAP_STEPS)


@numba.njit(cache=True)
def _leap_kernel(xval, xpos, xptr, sx, sxx, Y, ky, perms, lags, out):
    """``out[d, p, k]``: the Pearson correlation of x[0:n - l] with y*[l:n], l = ``lags[k]``, y* = y[perms[d]].

    The TF's values come as their nonzero entries per pair (``xval``, ``xpos`` in increasing position, ``xptr``)
    with the sums ``sx``, ``sxx`` (pairs, lags) of x and x^2 over the positions below n - l; ``Y`` (targets, n)
    holds the targets in the order of the cells and ``ky`` the target of each pair.  NaN where a side is constant.
    """
    n_draws = perms.shape[0]
    n_targets, n = Y.shape
    n_lags = lags.size
    ystar = np.empty((n_targets, n))
    sy = np.empty((n_targets, n_lags))
    syy = np.empty((n_targets, n_lags))
    for d in range(n_draws):
        for t in range(n_targets):
            tot = 0.0
            tot2 = 0.0
            for i in range(n):
                v = Y[t, perms[d, i]]
                ystar[t, i] = v
                tot += v
                tot2 += v * v
            a = 0.0
            a2 = 0.0
            pos = 0
            for k in range(n_lags):                    # sums over the positions from the lag on
                while pos < lags[k]:
                    v = ystar[t, pos]
                    a += v
                    a2 += v * v
                    pos += 1
                sy[t, k] = tot - a
                syy[t, k] = tot2 - a2
        for p in range(xptr.size - 1):
            t = ky[p]
            for k in range(n_lags):
                lag = lags[k]
                m = n - lag
                acc = 0.0
                for j in range(xptr[p], xptr[p + 1]):
                    pos = xpos[j]
                    if pos >= m:
                        break
                    acc += xval[j] * ystar[t, pos + lag]
                vx = sxx[p, k] - sx[p, k] * sx[p, k] / m
                vy = syy[t, k] - sy[t, k] * sy[t, k] / m
                if m >= 3 and vx > 1e-12 * sxx[p, k] and vy > 1e-12 * syy[t, k]:
                    r = (acc - sx[p, k] * sy[t, k] / m) / np.sqrt(vx * vy)
                    out[d, p, k] = min(1.0, max(-1.0, r))
                else:
                    out[d, p, k] = np.nan


@dataclass(frozen=True)
class LeapTest:
    """M13 of every pair at one window: ``estimate`` (pairs,), the largest correlation over the lags; ``lag``
    (pairs,), the first lag in cells at which it is reached (-1 when undefined); ``p`` (pairs,), one-sided,
    b = #{draw >= estimate}; ``n_draws``; ``draws`` (pairs, B); ``lags``: the lags in cells."""
    lam: float
    estimate: np.ndarray
    lag: np.ndarray
    p: np.ndarray
    n_draws: np.ndarray
    draws: np.ndarray
    lags: np.ndarray


def m13(u, X, ix, iy, rng: np.random.Generator, *, B: int = B_M13,
        lams: Sequence[float] = LAMBDAS) -> dict[float, LeapTest]:
    """M13, a LEAP-style statistic with its permutation null (``leadlag.naive_methods``), one-sided for the
    TF-leading direction.

    ``u`` (cells,): the ordering, NaN for a cell outside the run; the n cells with a u are ordered by u, ties by
    cell position.  The values are those of ``X``, without donor adjustment.  The statistic is the largest, over
    the lags of :func:`leap_lags`, of the Pearson correlation of the TF's values at ordered positions 1..n - l
    with the target's at l + 1..n; it is NaN when a correlation is undefined.  The lag sets of the windows are
    nested, so the windows share the correlations and the permutations.  Draws: for b = 1..B one
    ``rng.permutation(n)``, in sequence; the target's value at ordered position i is then its value at
    ``perm[i]``, for all targets.  Returns ``{window: LeapTest}``.
    """
    lams = _lams(lams)
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 1 or X.ndim != 2 or X.shape[0] != u.size:
        raise ValueError("u needs one value per row of X")
    genes, jx, jy = _pair_index(ix, iy, X.shape[1])
    rows = np.flatnonzero(np.isfinite(u))
    order = rows[np.argsort(u[rows], kind="stable")]
    n = order.size
    if n < 3:
        raise ValueError("M13 needs at least 3 cells with a u")
    Xo = _dense(X, genes, order)                                               # (n, genes) in the order of u
    lags = leap_lags(n, lams[-1])
    xp = np.ascontiguousarray(Xo[:, jx].T)                                     # (pairs, n)
    cum = np.cumsum(xp, axis=1)
    cum2 = np.cumsum(xp * xp, axis=1)
    last = n - lags - 1
    nz = xp != 0.0
    xptr = np.concatenate([[0], np.cumsum(nz.sum(axis=1))]).astype(np.int64)
    targets, ky = np.unique(jy, return_inverse=True)
    perms = np.empty((B + 1, n), dtype=np.int32)
    perms[0] = np.arange(n)
    for b in range(B):
        perms[b + 1] = rng.permutation(n)
    corr = np.empty((B + 1, jx.size, lags.size))
    _leap_kernel(xp[nz], np.nonzero(nz)[1].astype(np.int64), xptr, np.ascontiguousarray(cum[:, last]),
                 np.ascontiguousarray(cum2[:, last]), np.ascontiguousarray(Xo[:, targets].T),
                 ky.astype(np.int64).ravel(), perms, lags, corr)
    best = np.maximum.accumulate(corr, axis=2)                                 # NaN from the first undefined lag on
    out = {}
    for lam in lams:
        k = th.window(lam).n_half
        est = best[0, :, k]
        draws = np.ascontiguousarray(best[1:, :, k].T)
        p, nd = empirical_p(draws, est, two_sided=False)
        first = np.where(np.isnan(est), -1, lags[np.argmax(np.nan_to_num(corr[0, :, :k + 1], nan=-np.inf), axis=1)])
        out[lam] = LeapTest(lam=lam, estimate=est, lag=first, p=p, n_draws=nd, draws=draws, lags=lags[:k + 1])
    return out
