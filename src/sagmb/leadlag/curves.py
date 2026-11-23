"""Curves of the lead-lag component (C2): the smoother on the lattice, donor effects, R2_t and curve summaries.

Keys followed (``PRESPECIFIED``): ``leadlag.curves``, ``leadlag.temporal_r2``, ``leadlag.monotonicity_class``,
``leadlag.half_rise_position`` and ``leadlag.evaluability_screen``; the half-rise category of ``leadlag.matching``
('no net change'); the unadjusted curves and the donor x tissue effects of ``leadlag.sensitivities`` (a flag, and
group codes that the caller builds); the cell weights of M6 (``leadlag.naive_methods``); the primary and the
secondary truth curve of ``sim.leadlag_truth``.  The lattice holds every position of ``leadlag.grid_lags``.

**A run** (:class:`Run`) is one ordering of one set of cells: the quantile time ``u`` of each cell (NaN = the cell
is not in the run), a group code per cell (the donor; donor x tissue is a coding of the caller), a bandwidth,
optional non-negative cell weights and whether donor effects are fitted.  Cells sit at the centre of their bin of
u (400 equal bins, ``pseudotime._bins``).  The run holds the bin counts by donor, the 400 x 400 local-linear
Gaussian-kernel smoother at the bin centres (``pseudotime.smoother_matrix``, the same arithmetic) and the
evaluator of the same smoother on the lattice u = 0, 0.0005, ..., 1 (2,001 points).  An empty bin has weight 0;
nothing is zero-filled, and a curve value whose local design is singular is NaN.

**A fit** (:meth:`Run.fit`) of a matrix ``X`` (cells x genes, dense or scipy CSR, the values
log1p(1e4 Y / lib) that the caller computes) is a linear map of three sets of sums of X: by bin, by donor and of
the squares.  One sparse product gives the first two (:meth:`Run.sums`); they do not depend on the bandwidth, so
the runs of one ordering at several bandwidths share them (:meth:`Run.at_bandwidth`).  The donor effects follow
``pseudotime.temporal_r2``: backfitting from alpha = 0, 10 rounds of an m-step and an alpha-step with
sum_d n_d alpha_d = 0, then a final m-step.  A round is the affine map alpha -> a0 + T alpha with
T = P diag(1/n_d) C' L C (C the bin-by-donor counts, L the bin smoother, P the centring), so ten rounds from 0 are
alpha = (I + T + ... + T^9) a0: a D x D matrix computed once per run and applied to all genes at once.  With
weights every count and every sum is a weighted one (weights w_i on the cells; integer weights equal replicated
cells).  R2_t = 1 - RSS/TSS of the donor-adjusted values and the unadjusted R2 (alpha = 0) are those of
``pseudotime.temporal_r2``; a gene that is constant over the run's cells has R2 = NaN, is flagged, and its curve
is set to that constant exactly (what the smoother returns in exact arithmetic).

**Summaries of a lattice curve** (functions of ``m`` with the lattice on axis 0 and any trailing axes): the
isotonic R2 under an increasing and a decreasing fit (:func:`isotonic_r2`; pool-adjacent-violators written here)
and the class, monotone at >= 0.90 and landmark otherwise (:func:`monotonicity_class`); the half-rise position q,
the first lattice point at which (m(u) - m(0)) / (m(1) - m(0)) >= 1/2 (:func:`half_rise_position`); the
net-change category, |m(1) - m(0)| >= 0.5 (max m - min m) (:func:`net_change`); the variance over given lattice
positions (:func:`curve_variance`; exactly 0 when the values are all equal).  A curve without variation (or with a
NaN) has no class, no q and no net change (:func:`flat`).

**Truth curves** (``sim.leadlag_truth``): :func:`truth_smoothed` applies the smoother with equal bin weights and
no donor term to truth values at the 400 bin centres (primary truth); :func:`truth_interpolated` interpolates the
402 values at u = 0, the bin centres and u = 1 linearly to the lattice (secondary truth).

**Screen** (``leadlag.evaluability_screen``): :func:`detected` is the exact integer rule of
``pseudotime._at_least``; :func:`evaluable` adds R2_t >= 0.01; :func:`pairs_evaluable` is the rule of a pair.

Cost on two threads (measured; the numba kernels compiled): a run of 8,000 cells and 16 donors is built in about
3 ms; 200 genes are fitted on it in about 9 ms; 2,500 genes on 3,000 cells in about 80 ms (of which the lattice
product is 45 ms and the sums of a CSR matrix 15 ms); a shuffle of u (:meth:`Run.reorder`) with the fit of 176
genes takes about 7 ms and new weights (:meth:`Run.reweight`) with that fit about 9 ms; the class of 2,500 curves
takes about 70 ms and all their summaries about 100 ms.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numba
import numpy as np
import scipy.sparse as sp

from sagmb import common
from sagmb.leadlag import pseudotime as pt

N_BINS = pt.R2_BINS                        # 400 equal bins of u (leadlag.temporal_r2)
BANDWIDTH = pt.R2_BANDWIDTH                # h = 0.05
BANDWIDTHS = (0.025, 0.05, 0.10)           # leadlag.curves: 0.025 and 0.10 are the core-set variants
BACKFIT_ROUNDS = pt.R2_BACKFIT_ITERS       # 10 rounds, then a final m-step
N_LATTICE = 2001                           # u = 0, 0.0005, ..., 1
BIN_CENTRES = (np.arange(N_BINS) + 0.5) / N_BINS
LATTICE = np.arange(N_LATTICE) / (N_LATTICE - 1)
BIN_CENTRES.setflags(write=False)
LATTICE.setflags(write=False)

MONOTONE_MIN_R2 = 0.90                     # leadlag.monotonicity_class
HALF_RISE_LEVEL = 0.5                      # leadlag.half_rise_position
NET_CHANGE_MIN = 0.5                       # leadlag.matching, half-rise bin
MONOTONE, LANDMARK, UNDEFINED = 1, 0, -1   # class codes; UNDEFINED = a curve without variation or with a NaN
CLASS_NAMES = {MONOTONE: "monotone", LANDMARK: "landmark", UNDEFINED: "undefined"}
FLAT_RTOL = 1e-12                          # a curve whose range is below this share of its largest |value| is flat

DETECTION_PRIMARY = pt.SCREEN_DETECTION    # 0.10 (leadlag.evaluability_screen)
DETECTION_SENSITIVITY = common.PRESPECIFIED["leadlag"]["evaluability_screen"]["detection_sensitivity"]    # 0.05
R2_MIN = pt.SCREEN_R2                      # 0.01


# ----------------------------------------------------------------------------
# The local-linear smoother
# ----------------------------------------------------------------------------


def _local_linear(diff: np.ndarray, K: np.ndarray, Kd: np.ndarray, Kdd: np.ndarray,
                  n_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the local-linear smoother, in the operation order of ``pseudotime.smoother_matrix``.

    ``diff[a, b]`` = c_b - t_a, ``K`` the Gaussian kernel of diff / h, ``Kd`` = K diff, ``Kdd`` = K diff^2.  Returns
    (S, ok): S[a, b] = K (s2 - s1 diff) / det and the rows whose local design is regular; the other rows are 0.
    """
    s0, s1, s2 = K @ n_b, Kd @ n_b, Kdd @ n_b
    det = s0 * s2 - s1 ** 2
    ok = det > 1e-12 * np.maximum(s0 * s2, np.finfo(float).tiny)
    S = s1[:, None] * diff
    np.subtract(s2[:, None], S, out=S)
    S *= K
    with np.errstate(divide="ignore", invalid="ignore"):
        S /= det[:, None]
    if not ok.all():
        S[~ok] = 0.0
    return S, ok


def local_linear_matrix(points, n_b, h: float) -> tuple[np.ndarray, np.ndarray]:
    """The local-linear Gaussian-kernel smoother of ``leadlag.temporal_r2`` evaluated at any ``points`` of [0, 1].

    m(t_a) = sum_b S[a, b] * (sum of y in bin b), with the cells of bin b at its centre (b + 1/2) / B and ``n_b``
    the B bin counts (or bin weights).  Returns (S, ok): S of shape (points, B); ``ok`` marks the points with a
    regular local design, and the rows of the other points are NaN.  At the bin centres S is
    ``pseudotime.smoother_matrix(n_b, h)``.
    """
    n_b = np.asarray(n_b, dtype=float)
    t = np.atleast_1d(np.asarray(points, dtype=float))
    c = (np.arange(n_b.size) + 0.5) / n_b.size
    diff = c[None, :] - t[:, None]
    K = np.exp(-0.5 * (diff / h) ** 2)
    S, ok = _local_linear(diff, K, K * diff, K * diff ** 2, n_b)
    S[~ok] = np.nan
    return S, ok


@lru_cache(maxsize=2)
def _diff(lattice: bool) -> np.ndarray:
    d = BIN_CENTRES[None, :] - (LATTICE if lattice else BIN_CENTRES)[:, None]
    d.setflags(write=False)
    return d


@lru_cache(maxsize=8)
def _kernel(h: float, lattice: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(K, K diff, K diff^2) of a bandwidth at the lattice or at the bin centres; they depend on no data."""
    diff = _diff(lattice)
    K = np.exp(-0.5 * (diff / h) ** 2)
    out = (K, K * diff, K * diff ** 2)
    for a in out:
        a.setflags(write=False)
    return out


def lattice_index(u) -> np.ndarray:
    """Index on the lattice of positions that are multiples of 0.0005 in [0, 1] (``ValueError`` otherwise)."""
    x = np.asarray(u, dtype=float) * (N_LATTICE - 1)
    k = np.rint(x)
    if not np.all(np.abs(x - k) < 1e-6) or np.any(k < 0) or np.any(k > N_LATTICE - 1):
        raise ValueError("position outside the lattice u = 0, 0.0005, ..., 1")
    return k.astype(np.int64)


# ----------------------------------------------------------------------------
# A run and its fits
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class BinSums:
    """Sums of the columns of a matrix over the cells of a run (weighted when the run is): ``bin`` (400, genes),
    ``donor`` (donors, genes) and ``sq`` (genes,), the sums of squares.  They do not depend on the bandwidth."""
    bin: np.ndarray
    donor: np.ndarray
    sq: np.ndarray


@dataclass
class CurveFit:
    """Curves of the genes of one fit.

    ``m`` (2001, genes): the lattice curve; ``m_bins`` (400, genes): the curve at the bin centres; ``alpha``
    (donors, genes): the donor effects in the order of ``Run.donor_levels`` (zeros in an unadjusted fit);
    ``r2`` (genes,): R2_t of the fit (donor-adjusted when ``adjusted``); ``r2_unadjusted`` (genes,); ``constant``
    (genes,): the gene is constant over the run's cells (R2 = NaN, the curve is that constant).
    """
    m: np.ndarray
    m_bins: np.ndarray
    alpha: np.ndarray
    r2: np.ndarray
    r2_unadjusted: np.ndarray
    constant: np.ndarray
    adjusted: bool


def _r2(sq, sx, Sd, N, nd, nf, alpha, M, Yadj) -> tuple[np.ndarray, np.ndarray]:
    """1 - RSS/TSS of y = x - alpha_d on the curve M at the bin centres, from the sums (``pseudotime.temporal_r2``);
    also the genes whose TSS is positive.  ``alpha`` None is alpha = 0."""
    if alpha is None:
        sy2, sy = sq, sx
    else:
        sy2 = sq - 2.0 * np.einsum("dg,dg->g", alpha, Sd) + nd @ alpha ** 2
        sy = sx - nd @ alpha
    rss = sy2 - 2.0 * np.einsum("bg,bg->g", M, Yadj) + N @ M ** 2
    tss = sy2 - sy ** 2 / nf
    ok = tss > 1e-10 * np.maximum(sy2, 1e-300)
    out = np.full(tss.shape, np.nan)
    out[ok] = 1.0 - rss[ok] / tss[ok]
    return out, ok


class Run:
    """One ordering of one set of cells and the linear map from expression to curves (``leadlag.curves``).

    Parameters: ``u`` (cells,), the quantile time in [0, 1], NaN for a cell outside the run; ``donor`` (cells,),
    integer group codes (any codes; the levels are those of the run's cells, sorted); ``h``, the bandwidth;
    ``weights`` (cells,), non-negative cell weights (None = 1; the Poisson(1) weights of M6); ``adjust``, whether
    donor effects are fitted (False = the unadjusted curves).

    Attributes: ``h``, ``adjust``, ``n_total`` (length of u), ``n_cells`` (cells with a finite u),
    ``weight_total`` (their summed weight; n_cells without weights), ``in_run`` (cells,) bool, ``bin`` (cells,)
    and ``donor_index`` (cells,) with -1 outside the run (``donor_index`` points into ``donor_levels``),
    ``weights`` (cells,) with 0 outside the run, ``counts`` (400, donors), ``n_bin`` (400,), ``n_donor``
    (donors,), ``smoother`` (400, 400), ``evaluator`` (2001, 400), ``bins_ok`` (400,) and ``lattice_ok`` (2001,):
    the points with a regular local design (elsewhere a curve is NaN).  The arrays of a run are not to be
    written to: runs derived from one another share them.  A run holds about 8 MB (the evaluator).

    A run needs at least 3 cells of positive weight, and a regular local design at every occupied bin
    (``ValueError`` otherwise, as ``pseudotime.smoother_matrix``).
    """

    def __init__(self, u, donor, h: float = BANDWIDTH, *, weights=None, adjust: bool = True):
        self._donor = np.asarray(donor)
        self._weights_in = None if weights is None else np.asarray(weights, dtype=float)
        self.adjust = bool(adjust)
        self._smoothed = None
        self._set_cells(u)
        self._set_weights()
        self._set_bandwidth(h)

    # -- construction ---------------------------------------------------------------------------------------------

    def _set_cells(self, u) -> None:
        u = np.asarray(u, dtype=float)
        if u.ndim != 1 or self._donor.shape != u.shape:
            raise ValueError("u and donor must be vectors of one length")
        fin = np.isfinite(u)
        rows = np.flatnonzero(fin)
        ur = u[rows]
        if ur.size and (ur.min() < 0.0 or ur.max() > 1.0):
            raise ValueError("u must lie in [0, 1]")
        levels, dc = np.unique(self._donor[rows], return_inverse=True)
        self.n_total = int(u.size)
        self.n_cells = int(rows.size)
        self.in_run = fin
        self.donor_levels = levels
        self._rows = rows
        self._b = pt._bins(ur, N_BINS).astype(np.int64)
        self._dc = dc.astype(np.int64).ravel()
        self.bin = np.full(u.size, -1, dtype=np.int64)
        self.bin[rows] = self._b
        self.donor_index = np.full(u.size, -1, dtype=np.int64)
        self.donor_index[rows] = self._dc

    def _set_weights(self) -> None:
        rows, b, dc, D = self._rows, self._b, self._dc, self.donor_levels.size
        if self._weights_in is None:
            w = np.ones(rows.size)
        else:
            if self._weights_in.shape != (self.n_total,):
                raise ValueError("weights must have one value per cell")
            w = self._weights_in[rows]
            if not np.all(np.isfinite(w)) or np.any(w < 0):
                raise ValueError("weights must be finite and non-negative")
        if int((w > 0).sum()) < 3:
            raise ValueError("a run needs at least 3 cells of positive weight with a finite u")
        self.weights = np.zeros(self.n_total)
        self.weights[rows] = w
        self.weight_total = float(w.sum())
        self.counts = np.bincount(b * D + dc, weights=w, minlength=N_BINS * D).reshape(N_BINS, D)
        self.n_bin = np.bincount(b, weights=w, minlength=N_BINS)
        self.n_donor = np.bincount(dc, weights=w, minlength=D)
        # rows 0..399: the bins; rows 400..: the donors; one product with X gives both sets of sums
        self._agg = sp.csr_matrix((np.concatenate([w, w]), (np.concatenate([b, N_BINS + dc]),
                                                             np.concatenate([rows, rows]))),
                                  shape=(N_BINS + D, self.n_total))
        self._backfit_maps = None

    def _set_bandwidth(self, h: float) -> None:
        h = float(h)
        if not h > 0:
            raise ValueError("the bandwidth must be positive")
        self.h = h
        self._backfit_maps = None
        if self._smoothed is not None and self._smoothed[0] == h and np.array_equal(self._smoothed[1], self.n_bin):
            return                             # the smoother depends on the bandwidth and the bin weights only
        self.smoother, self.bins_ok = _local_linear(_diff(False), *_kernel(h, False), self.n_bin)
        if np.any(~self.bins_ok & (self.n_bin > 0)):
            raise ValueError("singular local-linear design at an occupied bin")
        self.evaluator, self.lattice_ok = _local_linear(_diff(True), *_kernel(h, True), self.n_bin)
        if not self.lattice_ok.all():
            self.evaluator[~self.lattice_ok] = np.nan
        self._smoothed = (h, self.n_bin)

    def _copy(self) -> "Run":
        new = object.__new__(Run)
        new.__dict__.update(self.__dict__)
        return new

    def at_bandwidth(self, h: float) -> "Run":
        """The same cells, weights and flag at another bandwidth (the cell coding and the sums are shared)."""
        new = self._copy()
        new._set_bandwidth(h)
        return new

    def reweight(self, weights) -> "Run":
        """The same cells, bandwidth and flag with other cell weights (None = 1); the ordering is kept fixed."""
        new = self._copy()
        new._weights_in = None if weights is None else np.asarray(weights, dtype=float)
        new._set_weights()
        new._set_bandwidth(self.h)
        return new

    def reorder(self, u) -> "Run":
        """The same donors, weights, bandwidth and flag along another ``u`` (cells,).  When the bin weights are
        those of this run (a permutation of u over the run's cells, without weights), the smoother and the
        evaluator are reused and only the bin-by-donor counts are formed."""
        new = self._copy()
        new._set_cells(u)
        new._set_weights()
        new._set_bandwidth(self.h)
        return new

    def _backfit(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(1/n_d, C' L, I + T + ... + T^(rounds - 1), L C): the backfitting of ``pseudotime.temporal_r2`` as a
        linear map of the sums.  A donor of zero weight has no effect on anything (its row of 1/n_d is 0)."""
        if self._backfit_maps is None:
            C, L, nd = self.counts, self.smoother, self.n_donor
            inv = np.divide(1.0, nd, out=np.zeros_like(nd), where=nd > 0)
            G = C.T @ L
            T = inv[:, None] * (G @ C)
            T -= (nd @ T) / self.weight_total
            eye = np.eye(nd.size)
            S = eye.copy()
            for _ in range(BACKFIT_ROUNDS - 1):
                S = eye + T @ S
            self._backfit_maps = (inv, G, S, L @ C)
        return self._backfit_maps

    # -- fits -----------------------------------------------------------------------------------------------------

    def sums(self, X) -> BinSums:
        """Bin sums, donor sums and sums of squares of the columns of ``X`` (cells x genes; dense or scipy sparse,
        finite values) over the run's cells, weighted by the run's weights; float64 whatever the type of X."""
        if not sp.issparse(X):
            X = np.asarray(X)
        if X.ndim != 2 or X.shape[0] != self.n_total:
            raise ValueError("X must be cells x genes with the run's cells on axis 0")
        if sp.issparse(X):
            X = X.tocsr()
            if not X.has_canonical_format:
                X = X.copy()
                X.sum_duplicates()
            P = (self._agg @ X).toarray()
            d = X.data.astype(np.float64)
            sq = np.asarray(sp.csr_matrix((d * d, X.indices, X.indptr), shape=X.shape).T @ self.weights).ravel()
        else:
            Xf = X.astype(np.float64, copy=False)
            P = self._agg @ Xf
            sq = np.einsum("i,ij,ij->j", self.weights, Xf, Xf)
        return BinSums(bin=np.ascontiguousarray(P[:N_BINS]), donor=np.ascontiguousarray(P[N_BINS:]), sq=sq)

    def fit_sums(self, sums: BinSums, adjust: bool | None = None) -> CurveFit:
        """Curves, donor effects and R2 of the genes of ``sums`` (of this run's cells and weights; any bandwidth).

        ``adjust`` overrides the run's flag: False gives the unadjusted curves from the same sums.
        """
        adjust = self.adjust if adjust is None else bool(adjust)
        Ys, Sd, sq = sums.bin, sums.donor, sums.sq
        N, nd, nf, C = self.n_bin, self.n_donor, self.weight_total, self.counts
        if Ys.shape[0] != N_BINS or Sd.shape[0] != nd.size:
            raise ValueError("the sums are not those of this run's cells")
        sx = Ys.sum(axis=0)
        M = self.smoother @ Ys
        r2u, varies = _r2(sq, sx, Sd, N, nd, nf, None, M, Ys)
        if adjust:
            inv, G, S, LC = self._backfit()
            a0 = inv[:, None] * (Sd - G @ Ys)
            a0 -= (nd @ a0) / nf
            alpha = S @ a0
            alpha[nd <= 0] = 0.0
            Yadj = Ys - C @ alpha
            M -= LC @ alpha
            r2, _ = _r2(sq, sx, Sd, N, nd, nf, alpha, M, Yadj)
        else:
            alpha, Yadj, r2 = np.zeros((nd.size, Ys.shape[1])), Ys, r2u.copy()
        m = self.evaluator @ Yadj
        const = ~varies
        if const.any():                       # the smoother returns the constant; make it exact
            level = sx[const] / nf
            m[:, const] = level
            M[:, const] = level
            alpha[:, const] = 0.0
            r2[const] = np.nan
            if not self.lattice_ok.all():
                m[~self.lattice_ok] = np.nan
        if not self.bins_ok.all():
            M[~self.bins_ok] = np.nan
        return CurveFit(m=m, m_bins=M, alpha=alpha, r2=r2, r2_unadjusted=r2u, constant=const, adjusted=adjust)

    def fit(self, X, adjust: bool | None = None) -> CurveFit:
        """Curves of the columns of ``X`` (cells x genes; dense or scipy CSR; the values log1p(1e4 Y / lib))."""
        return self.fit_sums(self.sums(X), adjust)

    def fitted(self, fit: CurveFit, genes=None) -> np.ndarray:
        """The fitted value of each cell: the curve at the centre of the cell's bin plus its donor effect.

        (cells, genes) for the columns ``genes`` of the fit (all by default); NaN rows for the cells outside the
        run.  x - fitted is the cell residual of the backfitting.
        """
        g = slice(None) if genes is None else np.asarray(genes)
        Mb, al = fit.m_bins[:, g], fit.alpha[:, g]
        out = np.full((self.n_total, Mb.shape[1]), np.nan)
        out[self._rows] = Mb[self._b] + al[self._dc]
        return out


# ----------------------------------------------------------------------------
# Truth curves (sim.leadlag_truth)
# ----------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _truth_matrix(h: float, lattice: bool) -> np.ndarray:
    S, ok = _local_linear(_diff(lattice), *_kernel(h, lattice), np.ones(N_BINS))
    if not ok.all():                                   # not reachable with 400 occupied bins and h > 0.0013
        raise ValueError("singular local-linear design with equal bin weights")
    S.setflags(write=False)
    return S


def _lead(a: np.ndarray, n: int, what: str) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim == 0 or a.shape[0] != n:
        raise ValueError(f"{what} must have {n} values on axis 0")
    return a


def truth_smoothed(m_centres, h: float, *, at_centres: bool = False) -> np.ndarray:
    """Primary truth of ``sim.leadlag_truth``: the smoother of ``leadlag.curves`` at bandwidth ``h``, with equal
    bin weights and no donor term, applied to truth values at the 400 bin centres.

    ``m_centres`` (400, ...) gives the lattice curve (2001, ...); ``at_centres`` gives the smoothed truth at the
    400 bin centres instead (400, ...).
    """
    v = _lead(m_centres, N_BINS, "m_centres")
    S = _truth_matrix(float(h), not at_centres)
    return (S @ v.reshape(N_BINS, -1)).reshape((S.shape[0],) + v.shape[1:])


def truth_interpolated(m_centres, m0, m1) -> np.ndarray:
    """Secondary truth of ``sim.leadlag_truth``: linear interpolation to the lattice of the 402 truth values at
    u = 0 (``m0``), the 400 bin centres (``m_centres``, (400, ...)) and u = 1 (``m1``).  Returns (2001, ...)."""
    v = _lead(m_centres, N_BINS, "m_centres")
    ends = [np.broadcast_to(np.asarray(e, dtype=float), v.shape[1:])[None] for e in (m0, m1)]
    vals = np.concatenate([ends[0], v, ends[1]], axis=0)
    knots = np.concatenate([[0.0], BIN_CENTRES, [1.0]])
    i = np.clip(np.searchsorted(knots, LATTICE, side="right") - 1, 0, N_BINS)
    t = ((LATTICE - knots[i]) / (knots[i + 1] - knots[i])).reshape((N_LATTICE,) + (1,) * (v.ndim - 1))
    return vals[i] * (1.0 - t) + vals[i + 1] * t


# ----------------------------------------------------------------------------
# Isotonic regression (pool adjacent violators)
# ----------------------------------------------------------------------------


@numba.njit(cache=True)
def _pava(y, start, step, n, sums, size):
    """Blocks of the increasing isotonic fit of y[start], y[start + step], ... (n values, equal weights): block
    sums and sizes in order; returns the number of blocks."""
    top = 0
    for i in range(n):
        s = y[start + i * step]
        c = 1
        while top > 0 and sums[top - 1] * c > s * size[top - 1]:
            top -= 1
            s += sums[top]
            c += size[top]
        sums[top] = s
        size[top] = c
        top += 1
    return top


@numba.njit(cache=True)
def _iso_fit_rows(Y, increasing, out):
    """Isotonic fit of each row of Y (increasing, or decreasing as the increasing fit of the reversed row)."""
    G, n = Y.shape
    sums = np.empty(n)
    size = np.empty(n, dtype=np.int64)
    start, step = (0, 1) if increasing else (n - 1, -1)
    for g in range(G):
        top = _pava(Y[g], start, step, n, sums, size)
        pos = start
        for k in range(top):
            v = sums[k] / size[k]
            for _ in range(size[k]):
                out[g, pos] = v
                pos += step


@numba.njit(cache=True)
def _iso_r2_rows(Y, r2):
    """r2[g] = (R2 of the increasing fit, R2 of the decreasing fit) of row g of Y; NaN without variance."""
    G, n = Y.shape
    sums = np.empty(n)
    size = np.empty(n, dtype=np.int64)
    y = np.empty(n)
    for g in range(G):
        mean = 0.0
        for i in range(n):
            mean += Y[g, i]
        mean /= n
        tss = 0.0
        for i in range(n):
            y[i] = Y[g, i] - mean
            tss += y[i] * y[i]
        if not tss > 0.0:
            r2[g, 0] = np.nan
            r2[g, 1] = np.nan
            continue
        for d in range(2):
            start, step = (0, 1) if d == 0 else (n - 1, -1)
            top = _pava(y, start, step, n, sums, size)
            rss = 0.0
            pos = start
            for k in range(top):
                v = sums[k] / size[k]
                for _ in range(size[k]):
                    e = y[pos] - v
                    rss += e * e
                    pos += step
            r2[g, d] = 1.0 - rss / tss


def _columns(m) -> tuple[np.ndarray, tuple]:
    """A curve array as (points, curves) with the trailing shape to restore."""
    m = np.asarray(m, dtype=float)
    if m.ndim == 0:
        raise ValueError("a curve needs its points on axis 0")
    return m.reshape(m.shape[0], -1), m.shape[1:]


def isotonic_fit(y, increasing: bool = True) -> np.ndarray:
    """Least-squares isotonic fit along axis 0 (equal weights), non-decreasing or non-increasing; same shape."""
    Y, shape = _columns(y)
    rows = np.ascontiguousarray(Y.T)
    out = np.empty_like(rows)
    _iso_fit_rows(rows, bool(increasing), out)
    return np.ascontiguousarray(out.T).reshape((Y.shape[0],) + shape)


# ----------------------------------------------------------------------------
# Summaries of a lattice curve
# ----------------------------------------------------------------------------


def flat(m, index=None, rtol: float = FLAT_RTOL) -> np.ndarray:
    """True for a curve without variation over its points (or over the lattice positions ``index``): its range is
    at most ``rtol`` times its largest absolute value, or it holds a NaN.  Such a curve has no class and no q."""
    M, shape = _columns(m if index is None else np.asarray(m)[index])
    rng = M.max(axis=0) - M.min(axis=0)
    return ~(rng > rtol * np.abs(M).max(axis=0)).reshape(shape)


def curve_variance(m, index=None) -> np.ndarray:
    """Variance (divisor = the number of points) of each curve over the lattice positions ``index`` (an integer
    array whose axis 0 runs over the positions; all points by default).  Exactly 0 when the values are all equal:
    the curve 'has zero variance over the u_g of a Lambda' (``leadlag.curves``).  NaN when a value is NaN."""
    v = np.asarray(m, dtype=float)
    if index is not None:
        v = v[np.asarray(index)]
    d = v - v[0]
    d = d - d.mean(axis=0)
    return (d * d).mean(axis=0)


def isotonic_r2(m) -> tuple[np.ndarray, np.ndarray]:
    """Isotonic R2 of each curve under an increasing and a decreasing fit, 1 - RSS / sum (m - mean m)^2 over the
    points of axis 0.  Returns (r2_increasing, r2_decreasing); NaN for a flat curve."""
    M, shape = _columns(m)
    r2 = np.empty((M.shape[1], 2))
    _iso_r2_rows(np.ascontiguousarray(M.T), r2)
    r2[flat(M)] = np.nan
    return r2[:, 0].reshape(shape), r2[:, 1].reshape(shape)


def class_of_r2(r2) -> np.ndarray:
    """``leadlag.monotonicity_class``: MONOTONE at an isotonic R2 >= 0.90, LANDMARK below, UNDEFINED at NaN."""
    r2 = np.asarray(r2, dtype=float)
    cls = np.where(r2 >= MONOTONE_MIN_R2, MONOTONE, LANDMARK).astype(np.int8)
    cls[np.isnan(r2)] = UNDEFINED
    return cls


def monotonicity_class(m) -> tuple[np.ndarray, np.ndarray]:
    """(class, R2) of each lattice curve: R2 is the larger of the two isotonic R2 (``leadlag.monotonicity_class``)."""
    inc, dec = isotonic_r2(m)
    r2 = np.maximum(inc, dec)
    return class_of_r2(r2), r2


def half_rise_position(m) -> np.ndarray:
    """q = inf{u: (m(u) - m(0)) / (m(1) - m(0)) >= 1/2} over the points of the lattice curve
    (``leadlag.half_rise_position``): the first lattice point that reaches half of the net change.  NaN when
    m(1) = m(0) or the curve is flat or holds a NaN."""
    M, shape = _columns(m)
    den = M[-1] - M[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        hit = (M - M[0]) / den >= HALF_RISE_LEVEL
    q = hit.argmax(axis=0) / (M.shape[0] - 1)
    q[(den == 0) | flat(M)] = np.nan
    return q.reshape(shape)


def net_change(m) -> np.ndarray:
    """False for the category 'no net change' of ``leadlag.matching``: |m(1) - m(0)| < 0.5 (max m - min m) over
    the lattice (also for a flat curve); True otherwise."""
    M, shape = _columns(m)
    rng = M.max(axis=0) - M.min(axis=0)
    return ((np.abs(M[-1] - M[0]) >= NET_CHANGE_MIN * rng) & ~flat(M)).reshape(shape)


def curve_features(m) -> dict[str, np.ndarray]:
    """The curve-level matching variables of ``leadlag.matching`` and what they are made of, per curve:
    ``iso_r2_increasing``, ``iso_r2_decreasing``, ``iso_r2`` (the larger), ``cls`` (class code), ``q`` (half-rise
    position), ``net_change`` (bool), ``m0``, ``m1`` and ``range`` (max - min over the lattice)."""
    M, shape = _columns(m)
    inc, dec = isotonic_r2(M)
    r2 = np.maximum(inc, dec)
    out = {"iso_r2_increasing": inc, "iso_r2_decreasing": dec, "iso_r2": r2, "cls": class_of_r2(r2),
           "q": half_rise_position(M), "net_change": net_change(M), "m0": M[0].copy(), "m1": M[-1].copy(),
           "range": M.max(axis=0) - M.min(axis=0)}
    return {k: v.reshape(shape) for k, v in out.items()}


# ----------------------------------------------------------------------------
# Evaluability screen (leadlag.evaluability_screen)
# ----------------------------------------------------------------------------


def n_nonzero(X, cells=None) -> np.ndarray:
    """Number of cells with a nonzero value per column of ``X`` (dense or scipy sparse), over the rows ``cells``
    (a mask or indices; all rows by default)."""
    if cells is not None:
        X = X[np.asarray(cells)]
    if sp.issparse(X):
        X = X.tocsr()
        return np.bincount(X.indices[X.data != 0], minlength=X.shape[1]).astype(np.int64)
    return np.count_nonzero(np.asarray(X), axis=0).astype(np.int64)


def detected(n_nonzero, n_cells, frac=DETECTION_PRIMARY) -> np.ndarray:
    """n_nonzero >= frac * n_cells in whole numbers (``pseudotime._at_least``; ``frac`` is read by its decimal
    text): 0.10 in the primary screen, 0.05 and 0.20 in the detection sensitivities."""
    return pt._at_least(n_nonzero, n_cells, frac)


def evaluable(n_nonzero, n_cells, r2_t, *, detection=DETECTION_PRIMARY, r2_min: float = R2_MIN) -> np.ndarray:
    """The screen of a gene: detection >= ``detection`` and R2_t >= 0.01 (a NaN R2_t fails)."""
    with np.errstate(invalid="ignore"):
        return detected(n_nonzero, n_cells, detection) & (np.asarray(r2_t, dtype=float) >= r2_min)


def pairs_evaluable(gene_ok, tf, target) -> np.ndarray:
    """'Both genes of a pair pass': ``gene_ok`` (genes,) at the index arrays ``tf`` and ``target``."""
    gene_ok = np.asarray(gene_ok, dtype=bool)
    return gene_ok[np.asarray(tf)] & gene_ok[np.asarray(target)]
