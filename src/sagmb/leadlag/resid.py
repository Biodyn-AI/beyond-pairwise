"""Residual correlation of a pair (r_res, E6) with its donor-cluster bootstrap (M12) and the common-driver
surrogate (M11) of the lead-lag component (C2).

Keys followed (``PRESPECIFIED``): ``leadlag.secondary_estimands`` (E6 r_res with M12; M11), ``sim.leadlag_methods``
(M11 with B = 200; M12 'from donor-level sufficient statistics with the full-data curves fixed', B = 200),
``shared.p_value_empirical``, ``leadlag.curves`` (the residual of a cell), ``leadlag.theta_p`` and
``shared.pair_orientation`` (the orientation of the data on every surrogate).

* **Residuals.**  The residual of a cell is e_i = x_i - m(u_i) - alpha_d(i) with the curve at the centre of the
  cell's bin, what the backfitting leaves (``curves.Run.fitted``; :func:`cell_residuals`).
* **r_res** (:func:`r_res`): the Pearson correlation of e_X and e_Y over the run's cells after each is regressed
  by least squares on log lib with an intercept.  It is a function of sums over cells
  (:func:`partial_correlation`): with C_ab the centred cross-products of a, b in {e_X, e_Y, l}, l = log lib,
  r_res = (C_xy - C_xl C_yl / C_ll) / sqrt((C_xx - C_xl^2 / C_ll)(C_yy - C_yl^2 / C_ll)).
* **M12** (:func:`m12`): donors are resampled with replacement, as many as the run has; the cells of a resample
  are the cells of its donors, a donor drawn twice counting twice.  The curves and donor effects stay those of
  the data, so the residuals of the cells are fixed and r_res of a resample (the regression on log lib fitted on
  the resample) follows from the sums of each donor (:func:`donor_sums`); the interval is the percentile
  interval of the B values.  A run with fewer than two donors has no donor-cluster bootstrap (every resample is
  the data): the estimate is returned without an interval.
* **M11** (:func:`m11`): y* = m_Y(u_i) + alpha_Y,d(i) + the residuals of Y permuted within each (u decile x
  donor) cell (:func:`strata`, :func:`permute_within`).  For every draw the curve and the donor effects of y*
  are fitted again; r_res of (X, y*) and theta_P of the lattice curves of X (kept) and of y* give the two nulls,
  each with a two-sided p = (1 + b) / (B + 1).

All pairs and all draws are computed with array operations; the generator is an argument and the order of its
draws is written in each docstring.  Cells are those of the run (a finite u); the donors are the run's.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import scipy.sparse as sp

from sagmb.leadlag import curves as cv
from sagmb.leadlag import naive as nv
from sagmb.leadlag import pseudotime as pt
from sagmb.leadlag import theta as th

LAMBDAS = th.LAMBDAS
LEVEL = nv.LEVEL
B_M11 = 500                                # leadlag.secondary_estimands (the application); 200 in the simulation
B_M12 = 500
M12_MIN_DONORS = 2                         # M12: with fewer donors every resample is the data, so no interval
N_DECILES = pt.N_DECILES                   # the u deciles of the strata of M11
_REL_TOL = 1e-12                           # a sum of squares below this share of its raw sum is no variation


# ----------------------------------------------------------------------------
# Residuals and their sums
# ----------------------------------------------------------------------------


def cell_residuals(run: cv.Run, X, genes=None, fit: cv.CurveFit | None = None) -> np.ndarray:
    """Residuals x_i - m(u_i) - alpha_d(i) of the run's cells, in increasing cell position: (cells of the run,
    genes).  ``genes``: the columns of X (all by default); ``fit``: the fit of every column of X on ``run`` (it is
    made when not given)."""
    genes = np.arange(X.shape[1]) if genes is None else np.asarray(genes, dtype=np.int64)
    return _prepare(run, X, genes, fit)[2]


def _prepare(run: cv.Run, X, genes: np.ndarray, fit: cv.CurveFit | None):
    """(rows of the run, fitted values, residuals, lattice curves) of the columns ``genes``."""
    if X.ndim != 2 or X.shape[0] != run.n_total:
        raise ValueError("X must be cells x genes with the run's cells on axis 0")
    rows = np.flatnonzero(run.in_run)
    if fit is None:
        fit = run.fit(nv._run_matrix(run, X, genes))
        fitted = run.fitted(fit)[rows]
        m = fit.m
    else:
        if fit.m.shape != (cv.N_LATTICE, X.shape[1]):
            raise ValueError("the fit is not a fit of the columns of X")
        fitted = run.fitted(fit, genes)[rows]
        m = np.ascontiguousarray(fit.m[:, genes])
    return rows, fitted, nv._dense(X, genes, rows) - fitted, m


def _log_lib(run: cv.Run, lib, rows: np.ndarray) -> np.ndarray:
    """log lib of the run's cells minus its mean (the regression has an intercept)."""
    lib = np.asarray(lib, dtype=np.float64)
    if lib.shape != (run.n_total,):
        raise ValueError("lib needs one value per cell")
    v = lib[rows]
    if not np.all(np.isfinite(v)) or np.any(v <= 0):
        raise ValueError("the library of a cell of the run must be positive")
    lg = np.log(v)
    return lg - lg.mean()


def partial_correlation(n, sl, sll, sx, sxl, sxx, sy, syl, syy, sxy) -> np.ndarray:
    """The Pearson correlation of the residuals of x and of y after each is regressed on l with an intercept,
    from sums over n cells: of l and l^2, of x, x l and x^2, of y, y l and y^2, and of x y (arrays that
    broadcast).  Without variation in l only the intercept is fitted.  NaN when a residual has no variation."""
    n = np.asarray(n, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        cll = sll - sl * sl / n
        cxl, cyl = sxl - sx * sl / n, syl - sy * sl / n
        slope = cll > _REL_TOL * sll
        gain = np.where(slope, 1.0 / np.where(slope, cll, 1.0), 0.0)
        rxx = sxx - sx * sx / n - cxl * cxl * gain
        ryy = syy - sy * sy / n - cyl * cyl * gain
        rxy = sxy - sx * sy / n - cxl * cyl * gain
        ok = (n > 2) & (rxx > _REL_TOL * sxx) & (ryy > _REL_TOL * syy)
        r = rxy / np.sqrt(np.where(ok, rxx * ryy, 1.0))
    return np.where(ok, np.clip(r, -1.0, 1.0), np.nan)


@dataclass(frozen=True)
class DonorSums:
    """Sums over the cells of each donor (donors on axis 0): ``n`` (donors,), ``sl`` and ``sll`` (donors,) of
    l = log lib (centred over the run) and l^2; ``se``, ``sel`` and ``see`` (donors, genes) of the residual e of
    each gene, of e l and of e^2; ``sxy`` (donors, pairs) of e_X e_Y.  They are sufficient for r_res of any
    resample of donors."""
    n: np.ndarray
    sl: np.ndarray
    sll: np.ndarray
    se: np.ndarray
    sel: np.ndarray
    see: np.ndarray
    sxy: np.ndarray


def donor_sums(e, loglib, donor_index, n_donors: int, jx, jy) -> DonorSums:
    """The sums of :class:`DonorSums`: ``e`` (cells, genes) residuals, ``loglib`` (cells,), ``donor_index``
    (cells,) in 0..n_donors - 1, and the pairs ``jx``, ``jy`` as columns of ``e``."""
    e = np.asarray(e, dtype=np.float64)
    lg = np.asarray(loglib, dtype=np.float64)
    d = np.asarray(donor_index, dtype=np.int64)
    member = sp.csr_matrix((np.ones(d.size), (d, np.arange(d.size))), shape=(n_donors, d.size))
    return DonorSums(n=np.bincount(d, minlength=n_donors).astype(np.float64),
                     sl=np.bincount(d, weights=lg, minlength=n_donors),
                     sll=np.bincount(d, weights=lg * lg, minlength=n_donors),
                     se=member @ e, sel=member @ (e * lg[:, None]), see=member @ (e * e),
                     sxy=member @ (e[:, jx] * e[:, jy]))


def r_res_from_sums(sums: DonorSums, jx, jy, counts=None) -> np.ndarray:
    """r_res of every pair from donor sums.  ``counts``: None (every donor once: the data) or (..., donors), how
    often each donor is in a resample.  Returns (pairs,) or (..., pairs)."""
    c = np.ones(sums.n.size) if counts is None else np.asarray(counts, dtype=np.float64)
    n, sl, sll = (c @ sums.n)[..., None], (c @ sums.sl)[..., None], (c @ sums.sll)[..., None]
    se, sel, see = c @ sums.se, c @ sums.sel, c @ sums.see
    return partial_correlation(n, sl, sll, se[..., jx], sel[..., jx], see[..., jx], se[..., jy], sel[..., jy],
                               see[..., jy], c @ sums.sxy)


def _pair_sums(run: cv.Run, X, ix, iy, lib, fit):
    genes, jx, jy = nv._pair_index(ix, iy, X.shape[1])
    rows, fitted, e, m = _prepare(run, X, genes, fit)
    lg = _log_lib(run, lib, rows)
    sums = donor_sums(e, lg, run.donor_index[rows], run.donor_levels.size, jx, jy)
    return genes, jx, jy, rows, fitted, e, m, lg, sums


def r_res(run: cv.Run, X, ix, iy, lib, *, fit: cv.CurveFit | None = None) -> np.ndarray:
    """E6: r_res of every pair (``leadlag.secondary_estimands``), shape (pairs,).

    ``run``: the run of the data; ``X`` (cells x genes); ``ix``, ``iy``: the pairs; ``lib`` (cells,): the library
    of each cell (log lib is taken here); ``fit``: the fit of every column of X on ``run``, when the caller has it.
    """
    _, jx, jy, *_, sums = _pair_sums(run, X, ix, iy, lib, fit)
    return r_res_from_sums(sums, jx, jy)


# ----------------------------------------------------------------------------
# M12: the donor-cluster bootstrap of r_res
# ----------------------------------------------------------------------------


def m12(run: cv.Run, X, ix, iy, lib, rng: np.random.Generator, *, B: int = B_M12,
        fit: cv.CurveFit | None = None, level: float = LEVEL) -> nv.Interval:
    """M12: r_res with the percentile interval of a donor-cluster bootstrap, the curves of the data fixed
    (``leadlag.secondary_estimands``, ``sim.leadlag_methods``).

    Arguments as :func:`r_res`.  Draws: one call ``rng.integers(0, D, size=(B, D))``, D the number of donors of
    the run; row b holds the donors of resample b as positions in ``run.donor_levels``.  Returns an
    ``Interval``: ``estimate`` (pairs,) r_res, ``lower``, ``upper``, ``variance``, ``n_draws`` and ``draws``
    (pairs, B).

    A run with fewer than ``M12_MIN_DONORS`` donors has no interval: every resample of one donor is the data, and
    an interval of width 0 would say nothing of the donors.  Then the estimate is returned with NaN limits, a
    NaN variance, ``n_draws`` 0 and NaN ``draws``, and the generator is not used (:func:`m12_has_interval`).
    """
    _, jx, jy, *_, sums = _pair_sums(run, X, ix, iy, lib, fit)
    n_donors = sums.n.size
    if n_donors < M12_MIN_DONORS:
        none = np.full(jx.size, np.nan)
        return nv.Interval(estimate=r_res_from_sums(sums, jx, jy), lower=none, upper=none.copy(),
                           variance=none.copy(), n_draws=np.zeros(jx.size, dtype=np.int64),
                           draws=np.full((jx.size, B), np.nan))
    drawn = rng.integers(0, n_donors, size=(B, n_donors))
    counts = np.bincount((drawn + n_donors * np.arange(B)[:, None]).ravel(),
                         minlength=B * n_donors).reshape(B, n_donors)
    draws = np.ascontiguousarray(r_res_from_sums(sums, jx, jy, counts).T)
    return nv._interval(r_res_from_sums(sums, jx, jy), draws, level)


def m12_has_interval(run: cv.Run) -> bool:
    """Whether M12 gives an interval on ``run``: it needs at least ``M12_MIN_DONORS`` donors with a cell."""
    return int(run.donor_levels.size) >= M12_MIN_DONORS


# ----------------------------------------------------------------------------
# M11: the common-driver surrogate
# ----------------------------------------------------------------------------


def strata(run: cv.Run) -> np.ndarray:
    """The (u decile x donor) cell of every cell of the run, in increasing cell position: decile * D + the
    donor's position in ``run.donor_levels``.  The decile is that of the cell's bin of u (40 bins per decile)."""
    rows = np.flatnonzero(run.in_run)
    return (run.bin[rows] // (cv.N_BINS // N_DECILES)) * run.donor_levels.size + run.donor_index[rows]


def permute_within(codes, keys) -> np.ndarray:
    """A permutation within strata: ``perm`` such that the cells of each stratum, taken in increasing position,
    receive the values of the stratum's cells taken in increasing order of their ``keys``; value of cell i after
    the permutation = value of cell ``perm[i]``."""
    codes = np.asarray(codes)
    base = np.argsort(codes, kind="stable")
    perm = np.empty(codes.size, dtype=np.int64)
    perm[base] = np.lexsort((np.asarray(keys), codes))
    return perm


@dataclass(frozen=True)
class M11Result:
    """M11 of every pair: ``r_res`` (pairs,) on the data, ``p_r_res`` its two-sided p against the surrogates,
    ``draws_r_res`` (pairs, B) and ``n_draws_r_res``; ``theta[lam]``: a ``NullTest`` of theta_P at each window
    (the estimate on the data, the two-sided p, the variance and the draws of theta_P of (X, y*))."""
    r_res: np.ndarray
    p_r_res: np.ndarray
    draws_r_res: np.ndarray
    n_draws_r_res: np.ndarray
    theta: dict[float, nv.NullTest]


def m11(run: cv.Run, X, ix, iy, lib, rng: np.random.Generator, *, B: int = B_M11,
        lams: Sequence[float] = LAMBDAS, s: Mapping[float, object] | None = None,
        fit: cv.CurveFit | None = None) -> M11Result:
    """M11, the common-driver surrogate (``leadlag.secondary_estimands``): the null of r_res and of theta_P
    without coupling within a (u decile x donor) cell.

    Arguments as :func:`r_res`; ``lams`` and ``s`` (the orientation per window; None: that of the run's own
    curves) as in ``naive.m3``.  Draws: for b = 1..B one ``rng.random(n)`` over the n cells of the run in
    increasing position, in sequence; they are the keys of :func:`permute_within` on :func:`strata`, and one
    permutation serves all targets.  For each draw the curve and the donor effects of every y* are fitted on the
    run, r_res is computed from the residuals of X (those of the data) and of y* (from its own fit), and theta_P
    from the lattice curve of X on the data and that of y*.
    """
    lams = nv._lams(lams)
    genes, jx, jy, rows, fitted, e, m, lg, sums = _pair_sums(run, X, ix, iy, lib, fit)
    observed = r_res_from_sums(sums, jx, jy)
    obs = th.pair_statistics_windows(m, jx, jy, lams, s=nv._orientation(s, lams), spearman=False)
    s_used = {lam: obs[lam].s for lam in lams}
    n = rows.size
    targets, ky = np.unique(jy, return_inverse=True)
    ky = ky.astype(np.int64).ravel()
    fit_y, e_y = fitted[:, targets], e[:, targets]
    e_x = np.ascontiguousarray(e[:, jx])
    sx, sxl, sxx = e_x.sum(axis=0), lg @ e_x, np.einsum("ip,ip->p", e_x, e_x)
    sl, sll = lg.sum(), lg @ lg
    codes = strata(run)
    mx = np.ascontiguousarray(m.T)
    draws_r = np.empty((jx.size, B))
    draws_t = {lam: np.empty((jx.size, B)) for lam in lams}
    step = nv._draw_block(targets.size, B)
    block = np.empty((targets.size, step, cv.N_LATTICE))
    full = np.zeros((run.n_total, targets.size))
    for d0 in range(0, B, step):
        k = min(step, B - d0)
        for d in range(k):
            ystar = fit_y + e_y[permute_within(codes, rng.random(n))]
            full[rows] = ystar
            refit = run.fit_sums(run.sums(full))
            block[:, d, :] = refit.m.T
            es = ystar - run.fitted(refit)[rows]
            draws_r[:, d0 + d] = partial_correlation(
                n, sl, sll, sx, sxl, sxx, es.sum(axis=0)[ky], (lg @ es)[ky], np.einsum("it,it->t", es, es)[ky],
                np.einsum("ip,ip->p", e_x, es[:, ky]))
        st = th.pair_statistics_windows(mx, jx, ky, lams, s=s_used, spearman=False, m_y=block[:, :k],
                                        lattice_last=True)
        for lam in lams:
            draws_t[lam][:, d0:d0 + k] = st[lam].theta_p.reshape(jx.size, k)
    p, nd = nv.empirical_p(draws_r, observed, two_sided=True)
    return M11Result(r_res=observed, p_r_res=p, draws_r_res=draws_r, n_draws_r_res=nd,
                     theta={lam: nv._null_test(lam, obs[lam], draws_t[lam]) for lam in lams})
