"""theta_P, theta_S, the orientation, the peak lag and Delta_half on lattice curves (component C2, lead-lag).

Keys followed: ``leadlag.grid_lags`` (the grid u_g and the lag set T of a window Lambda), ``leadlag.theta_p``
(rho_P over lags, the asymmetry, the orientation, properties P1 to P5), ``leadlag.theta_s`` (the same with the
Spearman correlation and the orientation of theta_P), ``leadlag.secondary_estimands`` (E3 the peak lag, E4
Delta_half), ``shared.pair_orientation`` (own sign of rho(0)), ``leadlag.curves`` (the 2,001-point lattice; a curve
with zero variance over the u_g of a Lambda is not evaluable), ``sim.leadlag_truth`` (ranks on truth curves; the
unoriented asymmetry A*) and ``leadlag.direction_controls`` (time reversal is a code test, :func:`reverse_time`).

Definitions.  A curve is the smoothed mean m of a gene on the lattice u = 0, 0.0005, ..., 1.  For a window Lambda
the grid is u_g = Lambda/2 + (1 - Lambda)(g - 1)/100, g = 1..101, and the lags are T = {-Lambda, -Lambda + 0.01, ...,
Lambda}.  rho_P(tau) is the Pearson correlation over g of m_X(u_g - tau/2) and m_Y(u_g + tau/2); rho_S(tau) is the
Spearman correlation (average ranks) of the same 101 pairs of values.  The unoriented asymmetry is
A = mean of rho over tau > 0 minus the mean over tau < 0; the orientation is s = sign(rho_P(0)), +1 at exactly 0;
theta_P = s A_P and theta_S = s A_S with the same s.  The peak lag is the argmax over T of s rho_P(tau), ties to the
smallest |tau| and then to tau > 0, flagged at the boundary when |tau| = Lambda.

Every position u_g -+ tau/2 is a lattice point: with j = 100 tau, the lattice index of u_g + tau/2 is
1000 Lambda + 20 (1 - Lambda)(g - 1) + 10 j, an integer for the three windows (:func:`window` checks it in exact
rational arithmetic).  So the Y values of lag j and the X values of lag -j are the same kind of object, a *window*
of 101 lattice values that starts at 1000 Lambda + 10 j and advances by 20 (1 - Lambda) lattice steps, and
rho(tau_j) of a pair is the correlation of window -j of X with window j of Y.  The code computes the centred
windows (and their centred average ranks) once per gene and takes dot products per pair and lag.

Layout (the fastest one measured).  The public functions take curves as the other modules make them, lattice on
axis 0: ``m`` of shape (2001, genes) or (2001, genes, *batch).  The kernels read one curve at a time, so they want
the 2,001 values of a curve next to each other: internally the curves of the genes in use are copied, a block of
draws at a time, to (genes, draws, 2001).  A caller that can build its curves as ``np.moveaxis(m, 0, -1)``, that is
(genes, 2001) or (genes, *batch, 2001), C-contiguous, passes them with ``lattice_last=True`` and saves the copy.
Pairs are two index arrays into the gene axis; results have shape (pairs, *batch), and correlations over lags
(n_lags, pairs, *batch).  A caller with 200 shuffles or 100 halves makes one call; the three windows are computed
from the same curves in one pass (:func:`pair_statistics_windows`).  ``m_y`` gives the Y curves their own array
(its own gene axis; a batch that equals that of ``m``, or one of the two without a batch), for surrogates of the
target's curve with the TF's curve fixed.

Exactness.  Sums over the grid add the terms g and 102 - g first, and the asymmetry adds the differences
rho(tau) - rho(-tau), so that the swap of X and Y (P1) and the reversal of time (P2) change the sign of theta_P and
of theta_S exactly, bit for bit, for any curves, and leave rho_P(0) and s unchanged.  Rank sums are exact
(half-integers), so a strictly increasing image gives theta_S = 0 exactly (P5).

Undefined values.  A window with zero variance (all 101 values equal) has no correlation.  A pair is ``evaluable``
at a window when neither curve has zero variance over the u_g (lag 0); its values are NaN whenever any correlation
over T is undefined, which covers every pair that is not evaluable and a curve that is constant on a shifted copy
of the grid.  Non-finite curve values give NaN as well, and such a pair is not evaluable.

The kernels are numba functions that run serially and draw no random number.  Work arrays of small calls are kept
per thread and used again (:func:`_work`); nothing else is remembered between calls but the cached windows.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Mapping, Sequence

import numpy as np
from numba import njit

N_LATTICE = 2001                      # leadlag.curves: u = 0, 0.0005, ..., 1
N_GRID = 101                          # leadlag.grid_lags: G = 101
LAG_STEP = Fraction(1, 100)           # lags are multiples of 0.01
LAMBDAS = (0.05, 0.10, 0.20)          # the candidate windows
TRUTH_TIE_TOL = 1e-9                  # sim.leadlag_truth: ranks on truth curves, relative to the curve's range

_HALF = (N_GRID - 1) // 2             # index of the middle grid point (0-based)
_SS_RANKS = float(N_GRID * (N_GRID * N_GRID - 1) // 12)   # sum of squares of 101 centred ranks, no ties
_WINDOW_BYTES = 256 << 20             # cap of one buffer of centred windows (genes x lags x 101 doubles)
_GATHER_BYTES = 64 << 20              # cap of one block of curves copied to (genes, draws, 2001)
_RHO_BYTES = 64 << 20                 # cap of one block of correlations (draws x pairs x lags doubles)
_KEEP_BYTES = 16 << 20                # work arrays up to this size are kept per thread and used again


# ----------------------------------------------------------------------------
# Grid, lags and lattice positions of a window
# ----------------------------------------------------------------------------


def lattice() -> np.ndarray:
    """The 2,001 lattice points u = 0, 0.0005, ..., 1 (``leadlag.curves``)."""
    return np.arange(N_LATTICE) / (N_LATTICE - 1)


@dataclass(frozen=True, eq=False)
class Window:
    """Grid, lags and lattice positions of one window Lambda (``leadlag.grid_lags``).

    ``lags[k]`` = ``lag_steps[k] / 100`` for ``lag_steps`` = -J..J with J = 100 Lambda; ``index_x[k, g]`` and
    ``index_y[k, g]`` are the lattice indices of u_g - tau_k/2 and u_g + tau_k/2, so that
    ``m[index_x[k], x]`` and ``m[index_y[k], y]`` are the two series that rho(tau_k) correlates.  The arrays are
    read-only; :func:`window` returns one object per window, and two windows are equal when they are that object.
    """

    lam: float
    n_half: int                # J: the number of positive lags
    base: int                  # lattice index of u_1 = Lambda / 2
    step: int                  # lattice steps between neighbouring grid points
    shift: int                 # lattice steps of tau/2 per lag step (10)
    lag_steps: np.ndarray      # (n_lags,) int: j = 100 tau
    lags: np.ndarray           # (n_lags,) tau
    grid: np.ndarray           # (101,) u_g
    grid_index: np.ndarray     # (101,) lattice index of u_g
    index_x: np.ndarray        # (n_lags, 101) lattice index of u_g - tau/2
    index_y: np.ndarray        # (n_lags, 101) lattice index of u_g + tau/2

    @property
    def n_lags(self) -> int:
        return 2 * self.n_half + 1

    @property
    def token(self) -> str:
        """``L005``, ``L010`` or ``L020``: the window in hundredths, three digits."""
        return f"L{self.n_half:03d}"


def _exact(lam: float) -> Fraction:
    return Fraction(repr(float(lam)))


@lru_cache(maxsize=None)
def _window(lam: float) -> Window:
    q = _exact(lam)
    if not 0 < q < 1:
        raise ValueError(f"the window must lie in (0, 1), not {lam}")
    n_half = q / LAG_STEP
    if n_half.denominator != 1:
        raise ValueError(f"the window {lam} is not a multiple of the lag step 0.01")
    n_half = int(n_half)
    steps = range(-n_half, n_half + 1)
    grid = [q / 2 + (1 - q) * Fraction(g, N_GRID - 1) for g in range(N_GRID)]

    def index(u: Fraction) -> int:
        k = u * (N_LATTICE - 1)
        if k.denominator != 1 or not 0 <= k <= N_LATTICE - 1:
            raise ValueError(f"window {lam}: the position {float(u)} is not a point of the lattice on [0, 1]")
        return int(k)

    grid_index = np.array([index(u) for u in grid], dtype=np.int64)
    index_x = np.array([[index(u - j * LAG_STEP / 2) for u in grid] for j in steps], dtype=np.int64)
    index_y = np.array([[index(u + j * LAG_STEP / 2) for u in grid] for j in steps], dtype=np.int64)
    base, step = int(grid_index[0]), int(grid_index[1] - grid_index[0])
    shift = int(index_y[n_half + 1, 0] - grid_index[0])
    j = np.arange(-n_half, n_half + 1, dtype=np.int64)
    g = np.arange(N_GRID, dtype=np.int64)
    if not (np.array_equal(index_y, base + shift * j[:, None] + step * g[None, :])
            and np.array_equal(index_x, index_y[::-1])):
        raise ValueError(f"window {lam}: the positions are not evenly spaced on the lattice")
    arrays = dict(lag_steps=j, lags=j / 100.0, grid=np.array([float(u) for u in grid]), grid_index=grid_index,
                  index_x=index_x, index_y=index_y)
    for a in arrays.values():
        a.setflags(write=False)
    return Window(lam=float(q), n_half=n_half, base=base, step=step, shift=shift, **arrays)


def window(lam: float) -> Window:
    """The grid, the lag set and their lattice positions for a window Lambda (cached).

    The positions are computed as exact fractions; a window whose positions u_g -+ tau/2 are not all lattice
    points of [0, 1] raises ``ValueError`` (0.05, 0.10 and 0.20 have 11, 21 and 41 lags, all on the lattice).
    """
    return _window(float(lam))


# ----------------------------------------------------------------------------
# Kernels
# ----------------------------------------------------------------------------


@njit(cache=True)
def _gather_curves(m3, genes, d0, out):
    """``out[k, d, :] = m3[:, genes[k], d0 + d]``: curves to lattice-last storage, 64 lattice rows at a time."""
    n = m3.shape[0]
    nd = out.shape[1]
    for k in range(genes.size):
        g = genes[k]
        for r0 in range(0, n, 64):
            r1 = min(r0 + 64, n)
            for d in range(nd):
                for r in range(r0, r1):
                    out[k, d, r] = m3[r, g, d0 + d]


@njit(cache=True)
def _sort_pairs(sv, perm, full):
    """Sort ``sv`` ascending and carry ``perm`` along: a Shell sort (``full``) or one insertion pass.

    The insertion pass is linear for an order that is nearly sorted, which is the case for a window started from
    the order of a neighbouring one (:func:`_slots`).
    """
    n = sv.size
    for h in (40, 13, 4, 1):
        if h > 1 and not full:
            continue
        for i in range(h, n):
            x = sv[i]
            k = i - h
            if sv[k] > x:
                p = perm[i]
                while k >= 0 and sv[k] > x:
                    sv[k + h] = sv[k]
                    perm[k + h] = perm[k]
                    k -= h
                sv[k + h] = x
                perm[k + h] = p


@njit(cache=True)
def _fill_windows(curve, start, stride, prev, qshift, exact, do_rank, tol, v, sv, moved, perms, has, cp, ssp, cr,
                  ssr):
    """Centred values, and centred average ranks, of every window of one curve.

    Window t holds ``curve[start[t] + stride[t] * g]``, g = 0..100.  ``cp[t]`` gets the values minus their mean
    and ``ssp[t]`` the sum of squares; ``ssp[t]`` is 0 for a constant window and NaN for one with a non-finite
    value.  With ``do_rank``, ``cr[t]`` gets the average ranks minus 51 and ``ssr[t]`` their sum of squares (exact
    half-integers).  Sorted values are ties when they are equal or, with ``tol`` > 0, while each differs from its
    predecessor by less than ``tol`` times the range of the whole curve.  Sums add the terms g and 100 - g first.

    Ranks are found in one of two ways, which give the same numbers.  (a) By sorting the window.  The sort starts
    from the order of window ``prev[t]`` with its grid indices lowered by ``qshift[t]`` >= 0 (the two windows
    hold nearly the same values, so one insertion pass is close to linear), or from scratch when ``prev[t]`` < 0
    or that window was not sorted.  (b) With ``exact[t]``, window t holds the values of window ``prev[t]`` moved by
    ``qshift[t]`` grid positions, the first ``qshift[t]`` dropped and as many new ones added: when neither window
    has ties, the ranks of the shared values are the old ones corrected by counts against the dropped and the
    new values.  Way (b) is not used with ``tol`` > 0.  ``v``, ``sv``, ``moved``, ``perms`` and ``has`` are scratch
    arrays.
    """
    n_slots = start.size
    last = N_GRID - 1
    tol_abs = 0.0
    if do_rank and tol > 0.0:
        lo = np.inf
        hi = -np.inf
        for i in range(curve.size):                   # the range of the finite values of the lattice curve
            x = curve[i]
            if x - x == 0.0:
                if x < lo:
                    lo = x
                if x > hi:
                    hi = x
        if hi > lo:
            tol_abs = tol * (hi - lo)
    for t in range(n_slots):
        st = start[t]
        sp = stride[t]
        first = curve[st]
        varies = False
        a0 = 0.0
        a1 = 0.0
        i0 = st
        i1 = st + sp * last
        for g in range(0, _HALF, 2):
            x = curve[i0]
            y = curve[i1]
            v[g] = x
            v[last - g] = y
            a0 += x + y
            varies |= (x != first) | (y != first)
            x = curve[i0 + sp]
            y = curve[i1 - sp]
            v[g + 1] = x
            v[last - 1 - g] = y
            a1 += x + y
            varies |= (x != first) | (y != first)
            i0 += 2 * sp
            i1 -= 2 * sp
        x = curve[st + sp * _HALF]
        v[_HALF] = x
        varies |= x != first
        mean = (a0 + a1 + x) / N_GRID
        has[t] = False
        if not (mean - mean == 0.0):                  # NaN or infinite
            ssp[t] = np.nan
            if do_rank:
                ssr[t] = np.nan
            continue
        if not varies:
            ssp[t] = 0.0
            if do_rank:
                ssr[t] = 0.0
            continue
        c = cp[t]
        a0 = 0.0
        a1 = 0.0
        for g in range(0, _HALF, 2):
            x = v[g] - mean
            y = v[last - g] - mean
            c[g] = x
            c[last - g] = y
            a0 += x * x + y * y
            x = v[g + 1] - mean
            y = v[last - 1 - g] - mean
            c[g + 1] = x
            c[last - 1 - g] = y
            a1 += x * x + y * y
        x = v[_HALF] - mean
        c[_HALF] = x
        ssp[t] = a0 + a1 + x * x
        if not do_rank:
            continue
        r_out = cr[t]
        tp = prev[t]
        if exact[t] and tol_abs == 0.0 and ssr[tp] == _SS_RANKS:
            q = qshift[t]
            n_old = N_GRID - q
            before = cr[tp]
            for g in range(n_old):
                moved[g] = 0
            for e in range(q):
                gone = curve[start[tp] + stride[tp] * e]
                new = v[n_old + e]
                for g in range(n_old):
                    moved[g] += (new < v[g]) - (gone < v[g])
            total = 0
            for g in range(n_old):
                r_out[g] = before[g + q] + moved[g]
                total += moved[g]
            for g in range(q):                        # the old ranks of the dropped values leave the sum
                total -= int(before[g])
            for e in range(q):
                new = v[n_old + e]
                below = 0
                for g in range(N_GRID):
                    below += v[g] < new
                r_out[n_old + e] = below - _HALF
                total += below - _HALF
            if total == 0:                            # no ties: the ranks are a permutation of 1..101
                ssr[t] = _SS_RANKS
                continue
        perm = perms[t]
        full = tp < 0 or not has[tp]
        if full:
            for g in range(N_GRID):
                perm[g] = g
                sv[g] = v[g]
        else:
            q = qshift[t]
            before_p = perms[tp]
            k = 0
            for i in range(N_GRID):
                g = before_p[i] - q
                if g >= 0:
                    perm[k] = g
                    sv[k] = v[g]
                    k += 1
                    if g == last - q:                 # the new positions follow it on the curve: put them next to it
                        for h in range(N_GRID - q, N_GRID):
                            perm[k] = h
                            sv[k] = v[h]
                            k += 1
        _sort_pairs(sv, perm, full)
        has[t] = True
        ties = tol_abs > 0.0
        if not ties:
            r_out[perm[0]] = -_HALF
            for i in range(1, N_GRID):
                r_out[perm[i]] = i - _HALF
                ties |= sv[i] == sv[i - 1]
        if not ties:
            ssr[t] = _SS_RANKS
            continue
        s2 = 0.0
        i = 0
        while i < N_GRID:
            j = i + 1
            while j < N_GRID and (sv[j] - sv[j - 1] < tol_abs or sv[j] == sv[j - 1]):
                j += 1
            r = 0.5 * (i + j - N_GRID)                # the mean of the ranks i + 1 .. j, minus 51
            for k in range(i, j):
                r_out[perm[k]] = r
            s2 += (j - i) * r * r
            i = j
        ssr[t] = s2


@njit(cache=True)
def _dot(a, b):
    """Sum of a[g] b[g] over the 101 grid points, the terms g and 100 - g added first."""
    s0 = 0.0
    s1 = 0.0
    for g in range(0, _HALF, 2):
        s0 += a[g] * b[g] + a[N_GRID - 1 - g] * b[N_GRID - 1 - g]
        s1 += a[g + 1] * b[g + 1] + a[N_GRID - 2 - g] * b[N_GRID - 2 - g]
    return s0 + s1 + a[_HALF] * b[_HALF]


@njit(cache=True)
def _corr(a, ssa, b, ssb):
    den = ssa * ssb
    if den > 0.0:
        r = _dot(a, b) / math.sqrt(den)
        if r > 1.0:
            r = 1.0
        elif r < -1.0:
            r = -1.0
        return r
    return np.nan


@njit(cache=True)
def _kernel(cx, gx, x0, x_var, cy, gy, y0, y_var, same, ix, iy, want_s, rrx, rry, start, stride, mirror, prev,
            qshift, exact, grid_slot, tol, bp_x, br_x, bp_y, br_y, rho_p, rho_s, ok_x, ok_y):
    """Correlations over lag slots for a block of draws.

    ``cx`` (genes, draws, 2001) holds the X curves; gene k of the block is row ``gx[k]``, and draw d is column
    ``x0 + d`` when ``x_var``, else column ``x0``.  The same for Y, or ``same`` when Y reads the X arrays.  ``ix``,
    ``iy`` index the genes of the block.  Slot t is the window ``start[t] + stride[t] g``; ``mirror[t]`` is the slot
    of the opposite lag, which X uses; ``prev``, ``qshift`` and ``exact`` as in :func:`_fill_windows`.  ``rrx[k]``
    >= 0 is the row of gene k in the rank buffer (-1: no ranks); ``want_s[p]`` says whether pair p gets rho_S.
    ``bp_x`` (genes, slots, 101) and ``br_x`` (genes with ranks or 1, slots, 101) are work arrays for the centred
    windows and ranks of X, ``bp_y`` and ``br_y`` those of Y (the same arrays when ``same``).  Outputs: ``rho_p`` and
    ``rho_s`` (draws, pairs, slots), and ``ok_x[d, k, w]``: the curve has a finite, non-zero variance over the grid
    of window w (slot ``grid_slot[w]``).
    """
    n_draws = rho_p.shape[0]
    n_pairs = ix.size
    n_slots = start.size
    n_win = grid_slot.size
    kx = gx.size
    ky = gy.size
    sp_x = np.empty((kx, n_slots))
    sr_x = np.empty((br_x.shape[0], n_slots))
    if same:
        sp_y = sp_x
        sr_y = sr_x
    else:
        sp_y = np.empty((ky, n_slots))
        sr_y = np.empty((br_y.shape[0], n_slots))
    v = np.empty(N_GRID)
    sv = np.empty(N_GRID)
    moved = np.empty(N_GRID, dtype=np.int64)
    perms = np.empty((n_slots, N_GRID), dtype=np.int64)
    has = np.zeros(n_slots, dtype=np.bool_)
    for d in range(n_draws):
        if d == 0 or x_var:
            dx = d if x_var else 0
            for k in range(kx):
                r = rrx[k]
                rr = r if r >= 0 else 0
                _fill_windows(cx[gx[k], x0 + dx], start, stride, prev, qshift, exact, r >= 0, tol, v, sv, moved,
                              perms, has, bp_x[k], sp_x[k], br_x[rr], sr_x[rr])
                for w in range(n_win):
                    ok_x[dx, k, w] = sp_x[k, grid_slot[w]] > 0.0
        if (not same) and (d == 0 or y_var):
            dy = d if y_var else 0
            for k in range(ky):
                r = rry[k]
                rr = r if r >= 0 else 0
                _fill_windows(cy[gy[k], y0 + dy], start, stride, prev, qshift, exact, r >= 0, tol, v, sv, moved,
                              perms, has, bp_y[k], sp_y[k], br_y[rr], sr_y[rr])
                for w in range(n_win):
                    ok_y[dy, k, w] = sp_y[k, grid_slot[w]] > 0.0
        for p in range(n_pairs):
            a = ix[p]
            b = iy[p]
            for t in range(n_slots):
                tm = mirror[t]
                rho_p[d, p, t] = _corr(bp_x[a, tm], sp_x[a, tm], bp_y[b, t], sp_y[b, t])
            if want_s[p]:
                ra = rrx[a]
                rb = rry[b]
                for t in range(n_slots):
                    tm = mirror[t]
                    rho_s[d, p, t] = _corr(br_x[ra, tm], sr_x[ra, tm], br_y[rb, t], sr_y[rb, t])
            elif rho_s.shape[0] > 0:
                for t in range(n_slots):
                    rho_s[d, p, t] = np.nan


# ----------------------------------------------------------------------------
# Curves, pairs and blocks
# ----------------------------------------------------------------------------


_KEPT = threading.local()


def _work(name: str, shape: tuple[int, ...], local: dict) -> np.ndarray:
    """An uninitialised float64 work array of a run of :func:`_blocks`.

    The first use of fresh memory costs more than the kernels on a small call.  So an array is taken from
    ``local`` (the arrays of this run) when the shape is the same; arrays up to ``_KEEP_BYTES`` are kept per thread
    under ``name`` between calls; a larger one is made once per run.  A work array is filled and read inside the
    run and never returned to a caller.
    """
    a = local.get(name)
    if a is not None and a.shape == shape:
        return a
    if int(np.prod(shape)) * 8 > _KEEP_BYTES:
        a = local[name] = np.empty(shape)
        return a
    kept = _KEPT.__dict__.setdefault("arrays", {})
    a = kept.get(name)
    if a is None or a.shape != shape:
        a = kept[name] = np.empty(shape)
    return a


class _Curves:
    """Curves as a 3-d float64 array with one batch axis, in either layout."""

    def __init__(self, m, lattice_last: bool):
        a = np.asarray(m, dtype=np.float64)
        if a.ndim < 2:
            raise ValueError("curves need a lattice axis and a gene axis")
        self.lattice_last = bool(lattice_last)
        if self.lattice_last:
            if a.shape[-1] != N_LATTICE:
                raise ValueError(f"lattice-last curves need {N_LATTICE} points on the last axis, not {a.shape[-1]}")
            self.n_genes, self.batch = a.shape[0], a.shape[1:-1]
            self.arr = np.ascontiguousarray(a).reshape(self.n_genes, -1, N_LATTICE)
            self.n_draws = self.arr.shape[1]
        else:
            if a.shape[0] != N_LATTICE:
                raise ValueError(f"curves need {N_LATTICE} lattice points on axis 0, not {a.shape[0]}")
            self.n_genes, self.batch = a.shape[1], a.shape[2:]
            self.arr = a.reshape(N_LATTICE, self.n_genes, -1)
            self.n_draws = self.arr.shape[2]
        if self.n_draws == 0:
            raise ValueError("the batch of curves is empty")
        self.varies = self.n_draws > 1

    def block(self, genes: np.ndarray, d0: int, d1: int, name: str, local: dict):
        """(lattice-last array, rows of ``genes`` in it, column of draw ``d0``) for the draws d0..d1-1."""
        if self.lattice_last:
            return self.arr, genes, d0
        out = _work(name, (genes.size, d1 - d0, N_LATTICE), local)
        _gather_curves(self.arr, genes, d0, out)
        return out, np.arange(genes.size, dtype=np.int64), 0


def _index(i, n_genes: int, name: str) -> np.ndarray:
    a = np.asarray(i)
    if a.ndim != 1 or (a.size and a.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a 1-d integer array of gene indices")
    a = a.astype(np.int64)
    if a.size and (a.min() < 0 or a.max() >= n_genes):
        raise ValueError(f"{name} holds an index outside the gene axis (0..{n_genes - 1})")
    return a


@dataclass(frozen=True)
class _Slots:
    """The lag slots of a list of windows, as the kernel reads them (see :func:`_slots`)."""

    start: np.ndarray          # (slots,) lattice index of the first value of the window
    stride: np.ndarray         # (slots,) lattice steps between its values
    mirror: np.ndarray         # (slots,) the slot of the opposite lag of the same window
    prev: np.ndarray           # (slots,) an earlier slot of the window with nearly or exactly the same values, or -1
    qshift: np.ndarray         # (slots,) the grid positions by which that slot is ahead
    exact: np.ndarray          # (slots,) bool: that slot holds exactly the same lattice points, moved by ``qshift``
    grid_slot: np.ndarray      # (windows,) the lag-0 slot of every window
    ranges: tuple              # the slot range of every window


@lru_cache(maxsize=None)
def _slots(wins: tuple[Window, ...]) -> _Slots:
    """The lag slots of a tuple of windows, for the kernel (cached).

    Slot t of a window is the series ``start + stride * g``, g = 0..100, that Y contributes at lag t and X at the
    opposite lag (``mirror``).  ``prev``, ``qshift`` and ``exact`` name an earlier slot of the same window for the
    ranks (:func:`_fill_windows`): the nearest one whose positions are a whole number of grid steps away, if there
    is one (0.20: 8 lags back, 5 grid steps; 0.10: 9 lags back; 0.05: none); otherwise the slot, up to four lags
    back, whose positions are closest to a whole number of grid steps away; -1 for the first lag.
    """
    start, stride, mirror, prev, qshift, exact, grid_slot, ranges = [], [], [], [], [], [], [], []
    n = 0
    for w in wins:
        start.append(w.index_y[:, 0])
        stride.append(np.full(w.n_lags, w.step, dtype=np.int64))
        mirror.append(n + np.arange(w.n_lags - 1, -1, -1, dtype=np.int64))
        whole = [back for back in range(1, w.n_lags) if back * w.shift % w.step == 0
                 and back * w.shift // w.step <= _HALF // 2]
        for k in range(w.n_lags):
            if whole and k >= whole[0]:
                best = (n + k - whole[0], whole[0] * w.shift // w.step, True)
            else:
                best, off_best = (-1, 0, False), w.step + 1
                for back in range(1, min(k, 4) + 1):
                    q = int(round(back * w.shift / w.step))
                    off = abs(back * w.shift - q * w.step)
                    if off < off_best:
                        best, off_best = (n + k - back, q, False), off
            prev.append(best[0])
            qshift.append(best[1])
            exact.append(best[2])
        grid_slot.append(n + w.n_half)
        ranges.append(slice(n, n + w.n_lags))
        n += w.n_lags
    return _Slots(start=np.concatenate(start).astype(np.int64), stride=np.concatenate(stride),
                  mirror=np.concatenate(mirror), prev=np.array(prev, dtype=np.int64),
                  qshift=np.array(qshift, dtype=np.int64), exact=np.array(exact, dtype=np.bool_),
                  grid_slot=np.array(grid_slot, dtype=np.int64), ranges=tuple(ranges))


def _blocks(m, ix, iy, wins: Sequence[Window], want_s: np.ndarray, tie_tol: float, m_y, lattice_last: bool):
    """Run the kernel block by block.

    Yields ``(pairs, draws, rho_p, rho_s, evaluable)`` per block: two slices, the correlations as
    (draws, pairs, slots) (``rho_s`` is None when no pair asks for it) and ``evaluable`` (pairs, draws, windows).
    The first item is the header ``(n_pairs, n_draws, batch shape, slot ranges)``.
    """
    xc = _Curves(m, lattice_last)
    yc = xc if m_y is None else _Curves(m_y, lattice_last)
    same = m_y is None
    ix = _index(ix, xc.n_genes, "ix")
    iy = _index(iy, yc.n_genes, "iy")
    if ix.size != iy.size:
        raise ValueError("ix and iy must have the same length")
    if xc.varies and yc.varies and xc.batch != yc.batch:
        raise ValueError(f"the batches of m {xc.batch} and m_y {yc.batch} differ")
    batch = xc.batch if (xc.varies or not yc.varies) else yc.batch
    n_draws = max(xc.n_draws, yc.n_draws)
    n_pairs = ix.size
    sl = _slots(tuple(wins))
    n_slots = sl.start.size
    any_s = bool(want_s.any())
    tie_tol = float(tie_tol)
    if not tie_tol >= 0.0:
        raise ValueError("the tie tolerance must be >= 0")
    yield n_pairs, n_draws, batch, sl.ranges

    # Blocks.  The centred windows of the genes of a block are held at once, so a pair list with more genes than
    # the cap allows is cut into runs of pairs (a gene is then worked on again in every run that uses it); the
    # correlations of a block of draws and the curves copied for it are capped as well.
    gene_cap = max(2, _WINDOW_BYTES // (n_slots * N_GRID * 8))
    used_x = np.unique(np.concatenate([ix, iy])).size if same else np.unique(ix).size
    used_y = used_x if same else np.unique(iy).size
    pair_block = n_pairs if max(used_x, used_y) <= gene_cap else gene_cap // 2
    pair_block = max(1, min(pair_block, _RHO_BYTES // (n_slots * 8)))
    local: dict = {}
    rows_x = max(1, min(used_x, 2 * pair_block if same else pair_block))
    rows_y = max(1, min(used_y, pair_block))
    bp_x_all = _work("windows_x", (rows_x, n_slots, N_GRID), local)
    br_x_all = _work("ranks_x", (rows_x if any_s else 1, n_slots, N_GRID), local)
    bp_y_all = bp_x_all if same else _work("windows_y", (rows_y, n_slots, N_GRID), local)
    br_y_all = br_x_all if same else _work("ranks_y", (rows_y if any_s else 1, n_slots, N_GRID), local)
    for p0 in range(0, n_pairs, pair_block):
        p1 = min(p0 + pair_block, n_pairs)
        ws = want_s[p0:p1]
        if same:
            gx, inv = np.unique(np.concatenate([ix[p0:p1], iy[p0:p1]]), return_inverse=True)
            kx_i, ky_i = inv[:p1 - p0], inv[p1 - p0:]
            gy = gx
        else:
            gx, kx_i = np.unique(ix[p0:p1], return_inverse=True)
            gy, ky_i = np.unique(iy[p0:p1], return_inverse=True)
        kx_i = np.ascontiguousarray(kx_i, dtype=np.int64)
        ky_i = np.ascontiguousarray(ky_i, dtype=np.int64)
        need_x = np.zeros(gx.size, dtype=bool)
        need_y = need_x if same else np.zeros(gy.size, dtype=bool)
        need_x[kx_i[ws]] = True
        need_y[ky_i[ws]] = True
        rrx = np.where(need_x, np.cumsum(need_x) - 1, -1).astype(np.int64)
        rry = rrx if same else np.where(need_y, np.cumsum(need_y) - 1, -1).astype(np.int64)

        draw_block = max(1, _RHO_BYTES // ((p1 - p0) * n_slots * 8))
        if not lattice_last:
            widest = max(gx.size if xc.varies else 0, 0 if same or not yc.varies else gy.size, 1)
            draw_block = min(draw_block, max(1, _GATHER_BYTES // (widest * N_LATTICE * 8)))
        bp_x, br_x = bp_x_all[:gx.size], br_x_all[:max(1, int(need_x.sum()))]
        bp_y, br_y = bp_y_all[:gy.size], br_y_all[:max(1, int(need_y.sum()))]
        fixed_x = None if xc.varies else xc.block(gx, 0, 1, "curves_x", local)
        fixed_y = None if (same or yc.varies) else yc.block(gy, 0, 1, "curves_y", local)
        for d0 in range(0, n_draws, draw_block):
            d1 = min(d0 + draw_block, n_draws)
            cx, rx, x0 = xc.block(gx, d0, d1, "curves_x", local) if xc.varies else fixed_x
            if same:
                cy, ry, y0 = cx, rx, x0
            else:
                cy, ry, y0 = yc.block(gy, d0, d1, "curves_y", local) if yc.varies else fixed_y
            rho_p = np.empty((d1 - d0, p1 - p0, n_slots))
            rho_s = np.empty((d1 - d0 if any_s else 0, p1 - p0, n_slots))
            ok_x = np.zeros((d1 - d0 if xc.varies else 1, gx.size, len(wins)), dtype=np.bool_)
            ok_y = ok_x if same else np.zeros((d1 - d0 if yc.varies else 1, gy.size, len(wins)), dtype=np.bool_)
            _kernel(cx, rx, x0, xc.varies, cy, ry, y0, yc.varies, same, kx_i, ky_i, ws, rrx, rry, sl.start, sl.stride,
                    sl.mirror, sl.prev, sl.qshift, sl.exact, sl.grid_slot, tie_tol, bp_x, br_x, bp_y, br_y, rho_p,
                    rho_s, ok_x, ok_y)
            ev = ok_x[:, kx_i, :] & ok_y[:, ky_i, :]                       # (draws or 1, pairs, windows)
            ev = np.broadcast_to(ev, (d1 - d0, p1 - p0, len(wins))).transpose(1, 0, 2)
            yield slice(p0, p1), slice(d0, d1), rho_p, (rho_s if any_s else None), ev


def _want(spearman, n_pairs: int) -> np.ndarray:
    if isinstance(spearman, (bool, np.bool_)):
        return np.full(n_pairs, bool(spearman))
    w = np.asarray(spearman)
    if w.dtype != bool or w.shape != (n_pairs,):
        raise ValueError("spearman must be a bool or a boolean array with one entry per pair")
    return np.ascontiguousarray(w)


# ----------------------------------------------------------------------------
# Correlations over lags
# ----------------------------------------------------------------------------


def lag_correlations(m, ix, iy, lam: float, *, spearman=True, tie_tol: float = 0.0, m_y=None,
                     lattice_last: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    """rho_P(tau) and rho_S(tau) over the lag set of a window, for a batch of pairs.

    ``m``: curves (2001, genes) or (2001, genes, *batch) (``lattice_last``: (genes, 2001) or
    (genes, *batch, 2001)); ``ix``, ``iy``: gene indices of X (the TF or decoy) and Y (the target or control);
    ``m_y``: the curves that ``iy`` indexes when they are not ``m``.  ``spearman``: a bool, or a boolean array
    over pairs (rho_S is NaN for the others); ``tie_tol``: tie tolerance of the ranks relative to the range of
    the lattice curve (0 = equal values only; :data:`TRUTH_TIE_TOL` on truth curves).

    Returns ``(rho_p, rho_s)`` of shape (n_lags, pairs, *batch), ordered as ``window(lam).lags``; ``rho_s`` is
    None with ``spearman=False``.  A correlation with a constant or non-finite window is NaN.
    """
    win = window(lam)
    want_s = _want(spearman, np.asarray(ix).shape[0])
    it = _blocks(m, ix, iy, [win], want_s, tie_tol, m_y, lattice_last)
    n_pairs, n_draws, batch, _ = next(it)
    rho_p = np.empty((win.n_lags, n_pairs, n_draws))
    rho_s = np.empty((win.n_lags, n_pairs, n_draws)) if want_s.any() else None
    for ps, ds, rp, rs, _ in it:
        rho_p[:, ps, ds] = rp.transpose(2, 1, 0)
        if rho_s is not None:
            rho_s[:, ps, ds] = rs.transpose(2, 1, 0)
    shape = (win.n_lags, n_pairs) + batch
    return rho_p.reshape(shape), (None if rho_s is None else rho_s.reshape(shape))


def asymmetry(rho: np.ndarray) -> np.ndarray:
    """Unoriented asymmetry A: the mean of rho over tau > 0 minus the mean over tau < 0.

    ``rho`` has the lags on axis 0 in increasing order (an odd number, lag 0 in the middle).  The differences
    rho(tau) - rho(-tau) are averaged, so that exchanging the two sides changes the sign of A exactly.  NaN when
    any correlation at a non-zero lag is NaN.
    """
    rho = np.asarray(rho, dtype=np.float64)
    n = rho.shape[0]
    if n < 3 or n % 2 == 0:
        raise ValueError("the lag axis needs an odd number of lags, at least 3")
    j = (n - 1) // 2
    return (rho[j + 1:] - rho[j - 1::-1]).sum(axis=0) / j


def orientation(rho0) -> np.ndarray:
    """s = sign(rho_P(0)), +1 at exactly 0 (``leadlag.theta_p``, ``shared.pair_orientation``); NaN stays NaN."""
    r = np.asarray(rho0, dtype=np.float64)
    return np.where(np.isnan(r), np.nan, np.where(r < 0.0, -1.0, 1.0))


def peak_lag(rho_p: np.ndarray, s, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """E3: tau_hat = argmax over T of s rho_P(tau), ties to the smallest |tau| and then to tau > 0.

    ``rho_p`` (n_lags, ...) over the lags of ``window(lam)``; ``s``: one value, or an array with one axis for
    each axis of ``rho_p`` after the lags, of the same length or of length 1 (for ``rho_p`` of shape (n_lags,
    pairs, draws): (pairs, draws), or (pairs, 1) for one orientation per pair).  An array with fewer axes is
    refused: numpy would pair an orientation of shape (pairs,) with the last axis, the draws, and give wrong
    lags without an error whenever the two numbers are equal.
    Returns ``(tau_hat, at_boundary)``: the lag (NaN when any s rho_P(tau) is NaN) and whether |tau_hat| = Lambda.
    """
    win = window(lam)
    rho_p = np.asarray(rho_p, dtype=np.float64)
    if rho_p.shape[0] != win.n_lags:
        raise ValueError(f"rho_p has {rho_p.shape[0]} lags, the window {lam} has {win.n_lags}")
    s = np.asarray(s, dtype=np.float64)
    trailing = rho_p.shape[1:]
    if s.ndim and (s.ndim != len(trailing) or any(k not in (1, n) for k, n in zip(s.shape, trailing))):
        raise ValueError(f"the orientation needs one value or one axis per axis of rho_p after the lags (shape "
                         f"{trailing}, an axis may have length 1), not the shape {s.shape}")
    order = np.empty(win.n_lags, dtype=np.int64)               # lag 0, +1, -1, +2, -2, ...
    order[0] = win.n_half
    order[1::2] = win.n_half + np.arange(1, win.n_half + 1)
    order[2::2] = win.n_half - np.arange(1, win.n_half + 1)
    w = rho_p[order] * s
    bad = np.isnan(w).any(axis=0)
    step = win.lag_steps[order[np.argmax(w, axis=0)]]
    tau = np.where(bad, np.nan, step / 100.0)
    return tau, (np.abs(step) == win.n_half) & ~bad


# ----------------------------------------------------------------------------
# Estimates of a pair at a window
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class PairStats:
    """Estimates of a batch of pairs at one window; every array has shape (pairs, *batch).

    ``theta_p`` = ``s * a_p`` and ``theta_s`` = ``s * a_s`` carry the orientation ``s`` (the one passed in, or
    sign(rho_P(0)) of the same curves, +1 at 0); ``a_p`` and ``a_s`` are unoriented.  Values are NaN when a
    correlation over the lag set is undefined; ``a_s`` and ``theta_s`` are also NaN for pairs without rho_S.
    """

    lam: float
    a_p: np.ndarray            # unoriented asymmetry of rho_P
    rho0: np.ndarray           # rho_P(0)
    s: np.ndarray              # orientation: +1.0, -1.0 or NaN
    theta_p: np.ndarray
    a_s: np.ndarray            # unoriented asymmetry of rho_S
    theta_s: np.ndarray
    peak_lag: np.ndarray       # tau_hat (E3), NaN when undefined
    at_boundary: np.ndarray    # bool: |tau_hat| = Lambda
    evaluable: np.ndarray      # bool: neither curve has zero variance over the grid u_g


def _orientation_arg(s, n_pairs: int, n_draws: int, batch: tuple) -> np.ndarray:
    a = np.asarray(s, dtype=np.float64)
    if a.shape == (n_pairs,):
        a = np.broadcast_to(a[:, None], (n_pairs, n_draws))
    elif a.shape == (n_pairs,) + batch:
        a = a.reshape(n_pairs, n_draws)
    else:
        raise ValueError(f"the orientation needs shape ({n_pairs},) or {(n_pairs,) + batch}, not {a.shape}")
    if not np.all(np.isnan(a) | (np.abs(a) == 1.0)):
        raise ValueError("an orientation is +1, -1 or NaN")
    return a


def pair_statistics_windows(m, ix, iy, lams: Sequence[float] = LAMBDAS, *, s: Mapping[float, object] | None = None,
                            spearman=True, tie_tol: float = 0.0, m_y=None,
                            lattice_last: bool = False) -> dict[float, PairStats]:
    """The estimates of a batch of pairs at several windows, from the same curves in one pass.

    Arguments as :func:`lag_correlations`.  ``s``: None (each pair and draw takes the sign of its own rho_P(0)
    at that window) or a mapping from the window to an orientation array of shape (pairs,) or (pairs, *batch),
    the full-data orientation that a half, a shuffle or a resample reuses.  Returns ``{lam: PairStats}`` with the
    keys of ``lams`` as floats.
    """
    wins = [window(lam) for lam in lams]
    if len({w.lam for w in wins}) != len(wins):
        raise ValueError("a window is listed twice")
    want_s = _want(spearman, np.asarray(ix).shape[0])
    it = _blocks(m, ix, iy, wins, want_s, tie_tol, m_y, lattice_last)
    n_pairs, n_draws, batch, ranges = next(it)
    s_in = None
    if s is not None:
        given = {window(k).lam: v for k, v in s.items()}
        if any(w.lam not in given for w in wins):
            raise ValueError("the orientation mapping lacks a window")
        s_in = [_orientation_arg(given[w.lam], n_pairs, n_draws, batch) for w in wins]
    names = ("a_p", "rho0", "s", "theta_p", "a_s", "theta_s", "peak_lag")
    out = [{k: np.full((n_pairs, n_draws), np.nan) for k in names} for _ in wins]
    flags = [{k: np.zeros((n_pairs, n_draws), dtype=bool) for k in ("at_boundary", "evaluable")} for _ in wins]
    for ps, ds, rp, rs, ev in it:
        for i, (win, span) in enumerate(zip(wins, ranges)):
            o, f = out[i], flags[i]
            r = rp[:, :, span].transpose(2, 1, 0)                          # (n_lags, pairs, draws)
            rho0 = r[win.n_half]
            sign = orientation(rho0) if s_in is None else s_in[i][ps, ds]
            a_p = asymmetry(r)
            o["a_p"][ps, ds], o["rho0"][ps, ds], o["s"][ps, ds], o["theta_p"][ps, ds] = a_p, rho0, sign, sign * a_p
            o["peak_lag"][ps, ds], f["at_boundary"][ps, ds] = peak_lag(r, sign, win.lam)
            f["evaluable"][ps, ds] = ev[:, :, i]
            if rs is not None:
                a_s = asymmetry(rs[:, :, span].transpose(2, 1, 0))
                o["a_s"][ps, ds], o["theta_s"][ps, ds] = a_s, sign * a_s
    shape = (n_pairs,) + batch
    return {w.lam: PairStats(lam=w.lam, **{k: v.reshape(shape) for k, v in o.items()},
                             **{k: v.reshape(shape) for k, v in f.items()})
            for w, o, f in zip(wins, out, flags)}


def pair_statistics(m, ix, iy, lam: float, *, s=None, spearman=True, tie_tol: float = 0.0, m_y=None,
                    lattice_last: bool = False) -> PairStats:
    """The estimates of a batch of pairs at one window (``leadlag.theta_p``, ``leadlag.theta_s``, E3).

    ``m``: curves (2001, genes) or (2001, genes, *batch); ``ix``, ``iy``: gene indices of X and Y.  ``s``: None,
    or the orientation to use, of shape (pairs,) or (pairs, *batch).  The other arguments as
    :func:`lag_correlations`.  Returns a :class:`PairStats` with arrays of shape (pairs, *batch).
    """
    lam = window(lam).lam
    return pair_statistics_windows(m, ix, iy, (lam,), s=None if s is None else {lam: s}, spearman=spearman,
                                   tie_tol=tie_tol, m_y=m_y, lattice_last=lattice_last)[lam]


# ----------------------------------------------------------------------------
# Delta_half and time reversal
# ----------------------------------------------------------------------------


def delta_half(q, ix, iy, monotone=None) -> np.ndarray:
    """E4: Delta_half = q_Y - q_X from the half-rise positions of ``leadlag.half_rise_position``.

    ``q``: positions per gene, (genes,) or (genes, *batch), NaN where a gene has none; ``ix``, ``iy``: gene
    indices of X and Y.  ``monotone``: optional boolean array like ``q`` (or (genes,)); a pair whose two genes
    are not both of monotone class gets NaN, as E4 is defined for such pairs only.  Shape (pairs, *batch).
    """
    q = np.asarray(q, dtype=np.float64)
    ix = _index(ix, q.shape[0], "ix")
    iy = _index(iy, q.shape[0], "iy")
    d = q[iy] - q[ix]
    if monotone is not None:
        mono = np.asarray(monotone)
        if mono.dtype != bool or mono.shape[0] != q.shape[0]:
            raise ValueError("monotone must be a boolean array over the gene axis")
        mono = mono.reshape(mono.shape + (1,) * (q.ndim - mono.ndim))
        d = np.where(mono[ix] & mono[iy], d, np.nan)
    return d


def reverse_time(m, lattice_last: bool = False) -> np.ndarray:
    """The curves of reversed time, m(1 - u), as a new array (P2; the code test of ``leadlag.direction_controls``)."""
    a = np.asarray(m)
    n = a.shape[-1] if lattice_last else a.shape[0]
    if n != N_LATTICE:
        raise ValueError(f"the lattice axis needs {N_LATTICE} points, not {n}")
    return np.ascontiguousarray(a[..., ::-1] if lattice_last else a[::-1])
