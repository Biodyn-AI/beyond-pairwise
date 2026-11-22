"""C1 naive cell-level tests (M0, M0b and the two-sample test to which they reduce in a placebo), the formula that
predicts their size, the E5a split of a pooled rank correlation and the donor-replication count.

The procedure of C1 works on donor-state values (``sagmb.cond.stage2``).  The procedures of this module pool the
cells of all donors of a state and test at the cell level.  The paper compares their size with the nominal level
by a formula, by simulation and on the placebos.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``cond.naive_methods``, ``sim.cond_methods``, ``shared.corr_method``: z_k = atanh of the cell-level Spearman
  correlation (Pearson correlation of midranks, clip 0.999) over the pooled cells of state k.  M0 compares it with
  the same statistic over the pooled cells of the other states, Z = (z_k - z_-k) / sqrt(1 / (n_k - 3) +
  1 / (n_-k - 3)); M0b compares it with the mean of the other states' z, Z = (z_k - mean_{l != k} z_l) /
  sqrt(1 / (n_k - 3) + (K_e - 1)^-2 sum_{l != k} 1 / (n_l - 3)); both are referred to the normal law
  (:func:`pool_statistics`, :func:`m0`, :func:`m0b`).  In a placebo both are the two-sample cell-level test of
  pseudo-state A against B (:func:`two_sample`), with the variances 1 / (n - 3), 1.06 / (n - 3) (Fieller) and the
  grouped jackknife of the pooled cells (``cond.unit_variance``).
* ``sim.cond_run``: the simulated run-split placebo, run 1 against run 2 in each unit with the 1 / (n - 3) test
  (:func:`run_split`), under the rules of ``cond.placebo_run_split`` (both runs hold >= 50 cells and pass
  ``shared.block_gene_detection`` for both genes).
* ``cond.size_formula``, ``sim.cond_taucal``, ``sim.cond_s0``, ``sim.cond_metrics``: predicted size =
  2 Phi(-z_0.975 sqrt(V_test / V_true)), V_true = sum over the pseudo-states of f / (n_s - 3) + tau_run^2 W_run,s +
  tau_tissue^2 W_tissue,s + tau_donor^2 W_donor,s, W the sum of the squared cell shares of the pseudo-state's
  runs, donor-tissues or donors; a level shared by A and B contributes 0; the shared-donor form for M0b,
  tau_u^2 [sum_j c_jA^2 + (K_e - 1)^-2 sum_{l != k} sum_j c_jl^2] + tau_b^2 sum_j (c_jA - (K_e - 1)^-1
  sum_{l != k} c_jl)^2 with tau_u^2 = tau_donor^2 - tau_b^2 (:class:`Design`, :func:`variances`,
  :func:`predicted_size`, :func:`two_sample_size`, :func:`m0b_size`, :func:`run_split_size`); the summaries P_mean,
  P25 and P75, the band [min(P25, P_mean), max(P75, P_mean)] and the agreement label
  (:func:`prediction_band`, :func:`agreement`).  M2 is predicted at 0.05 (:data:`M2_PREDICTED`).
* ``cond.decompositions`` (E5a), ``sim.cond_s2``: the exact law-of-total-covariance split of the covariance of the
  pooled midranks (1 / N moments) into within-unit, between-unit-within-state and between-state terms, each divided
  by sd_a sd_b of the pooled midranks, so that r_pooled = r_W + r_D + r_S; the same split of the comparator pool
  of M0 for each state (:func:`pool_statistics`, :func:`e5a`).
* ``cond.lung``, ``sim.cond_s5``: the donor-replication count, from the per-donor cell-level contrast of a state
  against the mean of the donor's other states with 1 / (n - 3) variances at alpha 0.05, replicated when it has
  the same sign and is significant in >= 3 of the 4 donors (:func:`donor_replication`).
* ``shared.alpha``, ``shared.fisher_z_variance``.

The pooled Spearman correlation is the scale-O statistic of ``cond.scales`` on the pooled cells:
x = log1p(1e4 Y / lib) of the decontX counts, midranks over the cells of the pool.  The ranks come from
``sagmb.cond.stats``: one sort of each gene over all cells at hand gives its tie runs, and the midranks of any
sub-pool follow from the number of the pool's cells in each run, which are the midranks that re-ranking the pool
gives.  The compiled kernels are serial and draw no random number; a numpy and scipy reference of each stays here
(``compiled=False``), and the tests compare the two to 1e-10.

Not in this module: E5b of ``cond.decompositions``, which is computed on the real data only; the BH step and the
legacy reproduction of ``cond.naive_methods`` and the false-call shares of ``cond.placebo_reporting``, which belong
to the application; the tau^2 estimates of ``cond.variance_components``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, NamedTuple, Sequence

import numpy as np
from numba import njit
from scipy import special
from scipy.stats import rankdata

from sagmb.common import PRESPECIFIED, fisher_z_var
from sagmb.cond import stats as S
from sagmb.cond import unit as U

ALPHA = float(PRESPECIFIED["shared"]["alpha"])        # two-sided level of the naive tests and of the formula
SCALE = "O"                                           # the pooled statistic is the scale-O statistic of the pool
F_INDEPENDENT = 1.0                                   # cond.size_formula: f under independence
F_FIELLER = float(fisher_z_var(4.0, "fieller"))       # 1.06: f at moderate correlation; the Fieller test variance
M0_MIN_CELLS = 50                                     # cond.naive_methods: an M0 edge-state needs >= 50 cells
RUN_MIN_CELLS = 50                                    # cond.placebo_run_split: cells of each 10X run of a split
REPLICATION_DONORS = 3                                # cond.lung: significant with one sign in >= 3 of 4 donors
VARIANCES = ("inv_n3", "fieller", "jackknife")        # the three variances of the two-sample test
LEVELS = ("run", "tissue", "donor")                   # shared.nested_levels above the cell
PLACEBO_SHARED = {"cell": LEVELS, "run": ("tissue", "donor"), "donor": ()}    # levels that A and B share
E5A = ("r_pooled", "r_W", "r_D", "r_S")               # columns of an E5a row
CONSISTENT, UNDER, OVER, NOT_COMPUTED = "consistent", "formula under-predicts", "formula over-predicts", "not computed"
M2_PREDICTED = ALPHA                                  # cond.size_formula: 'M2 is predicted at 0.05'
_TEST_FACTOR = {"inv_n3": 1.0, "fieller": F_FIELLER}  # V_test as a multiple of sum_s w_s^2 / (n_s - 3)


# ----------------------------------------------------------------------------
# Containers
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Cells:
    """The pooled in-cap cells of one state or pseudo-state, for one gene pair.

    ``ya``, ``yb`` (n,): decontX counts of the two genes; ``lib`` (n,): the library of the analysis
    (lib_decontx_nondom); ``donor`` (n,): integer code of each cell's donor; ``unit`` (n,): integer code of each
    cell's unit (donor x tissue x state, ``cond.unit_statistic``), None when a donor has one unit in the state;
    ``groups`` (n,): the jackknife group 0..19 of each cell, for the jackknife variant of :func:`two_sample`.
    The arrays are not copied.
    """
    ya: np.ndarray
    yb: np.ndarray
    lib: np.ndarray
    donor: np.ndarray | None = None
    unit: np.ndarray | None = None
    groups: np.ndarray | None = None

    def __post_init__(self) -> None:
        shape = np.shape(self.ya)
        if len(shape) != 1:
            raise ValueError("Cells needs 1-D arrays, one entry per cell")
        for name in ("yb", "lib", "donor", "unit", "groups"):
            value = getattr(self, name)
            if value is not None and np.shape(value) != shape:
                raise ValueError(f"{name} must have one entry per cell ({shape[0]})")

    @property
    def n_cells(self) -> int:
        return int(np.shape(self.ya)[0])

    @property
    def units(self) -> np.ndarray:
        """The unit of each cell: ``unit``, else the donor, else one unit for all cells."""
        code = self.unit if self.unit is not None else self.donor
        return np.zeros(self.n_cells, dtype=np.int64) if code is None else np.asarray(code, dtype=np.int64)


class ZTest(NamedTuple):
    """A normal test of a difference of Fisher z values (scalars or arrays of one shape)."""
    estimate: np.ndarray               # the difference of z
    se: np.ndarray                     # square root of the test variance
    stat: np.ndarray                   # Z = estimate / se
    p: np.ndarray                      # two-sided normal p-value; NaN where not tested
    reject: np.ndarray                 # p < alpha; False where not tested
    tested: np.ndarray                 # the statistic exists and the method's own cell-count rule holds


class Pools(NamedTuple):
    """Pooled scale-O Spearman correlations of K states (:func:`pool_statistics`)."""
    n: np.ndarray                      # (K,) cells of each state
    r: np.ndarray                      # (K,) over the state's own cells; NaN where a gene has no variance
    r_other: np.ndarray                # (K,) over the pooled cells of the other states (the comparator of M0)
    e5a_other: np.ndarray              # (K, 4) columns E5A of each comparator pool, re-ranked within the pool
    e5a: np.ndarray                    # (4,) columns E5A of the cells of all K states pooled

    @property
    def n_other(self) -> np.ndarray:
        return self.n.sum() - self.n


# ----------------------------------------------------------------------------
# Compiled kernels: midranks of the parts of a partition from the tie runs of all cells
# ----------------------------------------------------------------------------


@njit(cache=True)
def _sort_by_run(run, n_runs):
    """Counting sort of the cells by tie run: the cells of run u are ``order[start[u]:start[u + 1]]``."""
    n = run.shape[0]
    start = np.zeros(n_runs + 1, np.int64)
    for i in range(n):
        start[run[i] + 1] += 1
    for u in range(n_runs):
        start[u + 1] += start[u]
    fill = start[:n_runs].copy()
    order = np.empty(n, np.int64)
    for i in range(n):
        u = run[i]
        order[fill[u]] = i
        fill[u] += 1
    return order, start


@njit(cache=True)
def _part_midranks(order, start, part, size, mid):
    """Write to ``mid`` the midrank of every cell among the cells of its part, minus the part's mean midrank
    (size + 1) / 2.  ``part[i]`` < 0: the cell is in no part and its entry is left as it is.  Half-integers, hence
    exact."""
    n_parts = size.shape[0]
    below = np.zeros(n_parts, np.int64)                 # cells of each part in the runs passed so far
    count = np.zeros(n_parts, np.int64)                 # cells of each part in the current run
    for u in range(start.shape[0] - 1):
        lo = start[u]
        hi = start[u + 1]
        if hi - lo == 1:                                # a run of one cell, the common case above the zeros
            i = order[lo]
            p = part[i]
            if p >= 0:
                mid[i] = below[p] + 1.0 - 0.5 * (size[p] + 1)
                below[p] += 1
            continue
        for q in range(lo, hi):
            p = part[order[q]]
            if p >= 0:
                count[p] += 1
        for q in range(lo, hi):
            i = order[q]
            p = part[i]
            if p >= 0:
                mid[i] = below[p] + 0.5 * (count[p] + 1) - 0.5 * (size[p] + 1)
        for q in range(lo, hi):
            p = part[order[q]]
            if p >= 0 and count[p] > 0:
                below[p] += count[p]
                count[p] = 0


@njit(cache=True)
def _partition_kernel(run_a, n_runs_a, run_b, n_runs_b, part, n_parts):
    """``(r, size)`` per part: the Pearson correlation of the two genes' midranks, re-ranked within the part."""
    n = part.shape[0]
    size = np.zeros(n_parts, np.int64)
    for i in range(n):
        if part[i] >= 0:
            size[part[i]] += 1
    mid_a = np.zeros(n)
    mid_b = np.zeros(n)
    order, start = _sort_by_run(run_a, n_runs_a)
    _part_midranks(order, start, part, size, mid_a)
    order, start = _sort_by_run(run_b, n_runs_b)
    _part_midranks(order, start, part, size, mid_b)
    sums = np.zeros((n_parts, 3))
    for i in range(n):
        p = part[i]
        if p >= 0:
            sums[p, 0] += mid_a[i] * mid_a[i]
            sums[p, 1] += mid_b[i] * mid_b[i]
            sums[p, 2] += mid_a[i] * mid_b[i]
    r = np.full(n_parts, np.nan)
    for p in range(n_parts):
        if sums[p, 0] > 0.0 and sums[p, 1] > 0.0:      # both genes vary in the part
            r[p] = sums[p, 2] / np.sqrt(sums[p, 0] * sums[p, 1])
    return r, size


@njit(cache=True)
def _naive_kernel(run_a, n_runs_a, run_b, n_runs_b, state, n_states, unit, n_units):
    """Pooled correlations of every state and of every comparator pool, with the E5a terms of each comparator pool
    and of all cells.

    Returns ``(r, rows, n_state)``: ``r`` (2, K), row 0 over the cells of state k and row 1 over the cells of the
    other states; ``rows`` (K + 1, 4), row k the columns r_pooled, r_W, r_D, r_S of the comparator pool of state k
    and row K those of all cells.  ``unit`` codes are distinct between states.
    """
    n = state.shape[0]
    order_a, start_a = _sort_by_run(run_a, n_runs_a)
    order_b, start_b = _sort_by_run(run_b, n_runs_b)
    n_state = np.zeros(n_states, np.int64)
    for i in range(n):
        n_state[state[i]] += 1
    r = np.full((2, n_states), np.nan)
    rows = np.full((n_states + 1, 4), np.nan)
    part = np.empty(n, np.int64)
    size = np.empty(2, np.int64)
    mid_a = np.empty(n)
    mid_b = np.empty(n)
    unit_a = np.empty(n_units)
    unit_b = np.empty(n_units)
    unit_n = np.empty(n_units, np.int64)
    state_a = np.empty(n_states)
    state_b = np.empty(n_states)
    for k in range(n_states + 1):                       # k = K: no state is set apart, part 0 holds every cell
        for i in range(n):
            part[i] = 1 if state[i] == k else 0
        size[1] = n_state[k] if k < n_states else 0
        size[0] = n - size[1]
        _part_midranks(order_a, start_a, part, size, mid_a)
        _part_midranks(order_b, start_b, part, size, mid_b)
        unit_a[:] = 0.0
        unit_b[:] = 0.0
        unit_n[:] = 0
        state_a[:] = 0.0
        state_b[:] = 0.0
        own_aa = 0.0
        own_bb = 0.0
        own_ab = 0.0
        saa = 0.0
        sbb = 0.0
        sab = 0.0
        for i in range(n):
            da = mid_a[i]
            db = mid_b[i]
            if part[i] == 1:
                own_aa += da * da
                own_bb += db * db
                own_ab += da * db
            else:
                saa += da * da
                sbb += db * db
                sab += da * db
                u = unit[i]
                unit_a[u] += da
                unit_b[u] += db
                unit_n[u] += 1
                state_a[state[i]] += da
                state_b[state[i]] += db
        if k < n_states and own_aa > 0.0 and own_bb > 0.0:
            r[0, k] = own_ab / np.sqrt(own_aa * own_bb)
        if saa > 0.0 and sbb > 0.0:
            den = np.sqrt(saa * sbb)
            units = 0.0                                 # N x covariance of the unit means about the pool mean
            for u in range(n_units):
                if unit_n[u] > 0:
                    units += unit_a[u] * unit_b[u] / unit_n[u]
            states = 0.0                                # N x covariance of the state means about the pool mean
            for s in range(n_states):
                if s != k and n_state[s] > 0:
                    states += state_a[s] * state_b[s] / n_state[s]
            rows[k, 0] = sab / den
            rows[k, 1] = (sab - units) / den
            rows[k, 2] = (units - states) / den
            rows[k, 3] = states / den
            if k < n_states:
                r[1, k] = rows[k, 0]
    return r, rows, n_state


# ----------------------------------------------------------------------------
# Reference implementations (numpy, scipy)
# ----------------------------------------------------------------------------


def e5a_reference(rank_a, rank_b, unit, state) -> np.ndarray:
    """The E5a row (r_pooled, r_W, r_D, r_S) of ``cond.decompositions`` from the pooled midranks of the two genes
    and the unit and state of each cell, by the definitions: with 1 / N moments, the covariance of the midranks is
    the mean within-unit covariance plus the covariance of the unit means about their state mean plus the
    covariance of the state means about the pool mean; each term is divided by sd_a sd_b of the pooled midranks.
    Units are nested in states (a unit code occurs in one state).  NaN when a gene has no variance in the pool.
    """
    ra, rb = np.asarray(rank_a, dtype=float), np.asarray(rank_b, dtype=float)
    out = np.full(4, np.nan)
    if ra.size == 0:
        return out
    da, db = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((da @ da) * (db @ db))
    if not den > 0:
        return out
    _, iu = np.unique(np.asarray(unit), return_inverse=True)
    _, js = np.unique(np.asarray(state), return_inverse=True)
    nu, ns = np.bincount(iu), np.bincount(js)
    ua, ub = np.bincount(iu, ra) / nu, np.bincount(iu, rb) / nu           # unit means
    sa, sb = np.bincount(js, ra) / ns, np.bincount(js, rb) / ns           # state means
    within = (ra - ua[iu]) @ (rb - ub[iu])
    between_units = (ua[iu] - sa[js]) @ (ub[iu] - sb[js])
    between_states = (sa[js] - ra.mean()) @ (sb[js] - rb.mean())
    out[:] = (da @ db) / den, within / den, between_units / den, between_states / den
    return out


def _spearman_reference(xa: np.ndarray, xb: np.ndarray) -> float:
    if xa.size < 2:
        return np.nan
    da, db = rankdata(xa) - 0.5 * (xa.size + 1), rankdata(xb) - 0.5 * (xb.size + 1)
    den = np.sqrt((da @ da) * (db @ db))
    return float(da @ db / den) if den > 0 else np.nan


def _partition_reference(xa, xb, part, n_parts: int) -> tuple[np.ndarray, np.ndarray]:
    r = np.full(n_parts, np.nan)
    size = np.bincount(part[part >= 0], minlength=n_parts).astype(np.int64)
    for p in np.flatnonzero(size):
        r[p] = _spearman_reference(xa[part == p], xb[part == p])
    return r, size


def _naive_reference(xa, xb, state, n_states: int, unit) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = np.full((2, n_states), np.nan)
    e5a_rows = np.full((n_states + 1, 4), np.nan)
    for k in range(n_states + 1):
        own = state == k
        if k < n_states:
            r[0, k] = _spearman_reference(xa[own], xb[own])
        if (~own).any():
            e5a_rows[k] = e5a_reference(rankdata(xa[~own]), rankdata(xb[~own]), unit[~own], state[~own])
        if k < n_states:
            r[1, k] = e5a_rows[k, 0]
    return r, e5a_rows, np.bincount(state, minlength=n_states).astype(np.int64)


# ----------------------------------------------------------------------------
# Pooled correlations
# ----------------------------------------------------------------------------


def _x(y, lib) -> np.ndarray:
    """x = log1p(1e4 Y / lib) of ``cond.scales`` (scale O), as ``sagmb.cond.stats`` computes it."""
    return np.ascontiguousarray(np.log1p(S.LOG_SCALE * np.asarray(y, dtype=float) / np.asarray(lib, dtype=float)))


def _tie_runs(x: np.ndarray) -> tuple[np.ndarray, int]:
    """Tie-run index of every cell (runs in increasing order of x) and the number of runs, by ``stats._tie_runs``."""
    run = np.empty(x.shape[0], dtype=np.int64)
    return run, int(S._tie_runs(x, run))


def _stack(cells: Sequence[Cells]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x_a, x_b, state) of the cells of all states in turn; ``state`` is the index of each cell's state."""
    lib = np.concatenate([np.asarray(c.lib, dtype=float) for c in cells])
    xa = _x(np.concatenate([np.asarray(c.ya, dtype=float) for c in cells]), lib)
    xb = _x(np.concatenate([np.asarray(c.yb, dtype=float) for c in cells]), lib)
    return xa, xb, np.repeat(np.arange(len(cells), dtype=np.int64), [c.n_cells for c in cells])


def _unit_codes(cells: Sequence[Cells]) -> tuple[np.ndarray, int]:
    """Unit code of every cell, distinct between states (a unit lies in one state), and the number of codes."""
    out, offset = [], 0
    for c in cells:
        u = c.units
        if u.size:
            if u.min() < 0 or u.max() >= 4 * u.size + 64:        # sparse or negative codes: make them dense
                u = np.unique(u, return_inverse=True)[1]
            out.append(u + offset)
            offset += int(u.max()) + 1
    return (np.concatenate(out) if out else np.zeros(0, dtype=np.int64)), offset


def partition_r(ya, yb, lib, part, n_parts: int, compiled: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """``(r, n)`` per part, arrays (n_parts,): the scale-O Spearman correlation of the cells of each part of a
    partition, with midranks among the cells of the part, and the number of its cells.

    ``part`` (n_cells,): the part 0..n_parts-1 of each cell, or a negative value for a cell in no part.  ``r`` is
    NaN for a part in which a gene has no variance (or without cells) and is not clipped.
    """
    part = np.ascontiguousarray(part, dtype=np.int64)
    if part.shape != np.shape(ya) or part.ndim != 1:
        raise ValueError("part must give the part of each cell")
    if part.size and part.max() >= n_parts:
        raise ValueError("part must lie below n_parts")
    if part.size == 0:
        return np.full(n_parts, np.nan), np.zeros(n_parts, dtype=np.int64)
    xa, xb = _x(ya, lib), _x(yb, lib)
    if not compiled:
        return _partition_reference(xa, xb, part, n_parts)
    run_a, n_a = _tie_runs(xa)
    run_b, n_b = _tie_runs(xb)
    return _partition_kernel(run_a, n_a, run_b, n_b, part, n_parts)


def pool_statistics(states: Sequence[Cells], compiled: bool = True) -> Pools:
    """The pooled correlations that M0, M0b and E5a need, from the cells of each state of one gene pair.

    ``states``: the pooled in-cap cells of each state (for M0b and E5a the edge's eligible states; in simulation
    the four states).  For each state k: the Spearman correlation of its own cells and that of the pooled cells
    of the other states, each with midranks among the cells of its pool; the E5a row of each of these comparator
    pools and of all cells pooled (``cond.decompositions``; the unit of a cell is ``Cells.units``, the states of a
    comparator pool are the other states).  With one state the comparator pools are empty (NaN).
    """
    cells = list(states)
    if not cells or sum(c.n_cells for c in cells) == 0:
        raise ValueError("pool_statistics needs the cells of at least one state")
    xa, xb, state = _stack(cells)
    unit, n_units = _unit_codes(cells)
    if compiled:
        run_a, n_a = _tie_runs(xa)
        run_b, n_b = _tie_runs(xb)
        r, rows, n = _naive_kernel(run_a, n_a, run_b, n_b, state, len(cells), unit, n_units)
    else:
        r, rows, n = _naive_reference(xa, xb, state, len(cells), unit)
    return Pools(n=n, r=r[0], r_other=r[1], e5a_other=rows[:-1], e5a=rows[-1])


def e5a(states: Sequence[Cells], compiled: bool = True) -> np.ndarray:
    """E5a of ``cond.decompositions`` for the cells of ``states`` pooled: the row (r_pooled, r_W, r_D, r_S) with
    r_pooled = r_W + r_D + r_S, the within-unit, between-unit-within-state and between-state parts of the pooled
    midrank correlation.  The split of the comparator of M0 is this function on the comparator's states, or
    ``pool_statistics(states).e5a_other``."""
    return pool_statistics(states, compiled).e5a


# ----------------------------------------------------------------------------
# Tests: M0, M0b, the two-sample test and its variants, the run split
# ----------------------------------------------------------------------------


def _inv_n3(n, method: str = "pearson") -> np.ndarray:
    """1 / (n - 3) (``method='fieller'``: 1.06 / (n - 3)) by ``common.fisher_z_var``; NaN where n <= 3."""
    n = np.asarray(n, dtype=float)
    ok = n > 3
    return np.where(ok, fisher_z_var(np.where(ok, n, 4.0), method), np.nan)


def z_test(estimate, variance, alpha: float = ALPHA, tested=None) -> ZTest:
    """The two-sided normal test of ``estimate`` with test variance ``variance``: Z = estimate / sqrt(variance),
    p = 2 Phi(-|Z|), a rejection when p < alpha.  Not tested where Z is not finite or ``tested`` is False."""
    est, var = np.broadcast_arrays(np.asarray(estimate, dtype=float), np.asarray(variance, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(var)
        stat = est / se
    ok = np.isfinite(stat)
    if tested is not None:
        ok = ok & np.asarray(tested, dtype=bool)
    p = np.where(ok, 2.0 * special.ndtr(-np.abs(np.where(ok, stat, 0.0))), np.nan)
    return ZTest(est[()], se[()], stat[()], p[()], (ok & (p < alpha))[()], ok[()])


def m0(pools: Pools, alpha: float = ALPHA) -> ZTest:
    """M0 of ``cond.naive_methods`` for every state: Z = (z_k - z_-k) / sqrt(1 / (n_k - 3) + 1 / (n_-k - 3)), z_-k
    over the pooled cells of the other states; tested when the state has >= 50 cells.  Arrays (K,).  The BH step
    of the application is the caller's."""
    diff = S.fisher_z(pools.r, SCALE) - S.fisher_z(pools.r_other, SCALE)
    return z_test(diff, _inv_n3(pools.n) + _inv_n3(pools.n_other), alpha, tested=pools.n >= M0_MIN_CELLS)


def m0b(pools: Pools, alpha: float = ALPHA) -> ZTest:
    """M0b of ``cond.naive_methods`` for every state: Z = (z_k - mean_{l != k} z_l) / sqrt(1 / (n_k - 3) +
    (K_e - 1)^-2 sum_{l != k} 1 / (n_l - 3)) over the K_e states of ``pools``.  Arrays (K,); not tested when the
    correlation of any state is undefined, or with one state."""
    k = len(pools.n)
    z, v = S.fisher_z(pools.r, SCALE), _inv_n3(pools.n)
    if k < 2:
        return z_test(np.full(k, np.nan), np.full(k, np.nan), alpha)
    return z_test(z - (z.sum() - z) / (k - 1), v + (v.sum() - v) / (k - 1) ** 2, alpha)


def two_sample(a: Cells, b: Cells, alpha: float = ALPHA, compiled: bool = True) -> dict[str, ZTest]:
    """The two-sample cell-level test of pseudo-state A against B, to which M0 and M0b reduce in a placebo.

    The estimate is z_A - z_B, each z from the pooled cells of its pseudo-state.  Returns one test per variance:
    ``'inv_n3'``, 1 / (n_A - 3) + 1 / (n_B - 3) (M0/M0b); ``'fieller'``, 1.06 times that; ``'jackknife'``, v_A + v_B
    with v the grouped jackknife variance of ``cond.unit_variance`` of each pooled z (20 groups, its floor
    1 / (n - 3) included), present when both ``a.groups`` and ``b.groups`` are given.  M0 of one state against any
    comparator cell set is the ``'inv_n3'`` test of the state's cells against that set.
    """
    n_a = a.n_cells
    r, n = partition_r(np.concatenate([a.ya, b.ya]), np.concatenate([a.yb, b.yb]), np.concatenate([a.lib, b.lib]),
                       np.repeat(np.array([0, 1]), [n_a, b.n_cells]), 2, compiled)
    z = S.fisher_z(r, SCALE)
    diff = z[0] - z[1]
    out = {"inv_n3": z_test(diff, _inv_n3(n).sum(), alpha),
           "fieller": z_test(diff, _inv_n3(n, "fieller").sum(), alpha)}
    if a.groups is not None and b.groups is not None:
        v = np.full(2, np.nan)
        for i, c in enumerate((a, b)):
            if c.n_cells > 3:
                jk = U.pair_z(c.ya, c.yb, c.lib, c.groups, do_d=False, do_l=False)[0]
                if jk[U.ELIGIBLE] > 0:
                    v[i] = jk[U.V]
        out["jackknife"] = z_test(diff, v.sum(), alpha)
    return out


class RunSplit(NamedTuple):
    """The run-split placebo tests of the units of one dataset (:func:`run_split`)."""
    unit: np.ndarray                   # (U,) unit codes, increasing
    n: np.ndarray                      # (U, 2) cells of run 0 and run 1 of each unit
    test: ZTest                        # arrays (U,): z of run 0 minus z of run 1, the 1 / (n - 3) test
    x: int                             # rejections among the tested units
    m: int                             # tested units


def run_split(cells: Cells, run, alpha: float = ALPHA, min_cells: int = RUN_MIN_CELLS, detection: bool = True,
              compiled: bool = True) -> RunSplit:
    """The simulated run-split placebo of ``sim.cond_run``: in each unit, run 0 against run 1 by the cell-level
    test with variance 1 / (n_0 - 3) + 1 / (n_1 - 3).

    ``cells``: cells of any number of units (``Cells.units``); ``run`` (n,): 0 or 1, the 10X run of each cell
    within its unit.  A unit is tested when both runs hold >= ``min_cells`` cells and, with ``detection``, both
    genes pass ``shared.block_gene_detection`` on the cells of each run (the rules of ``cond.placebo_run_split``).
    ``x`` and ``m`` are the rejections and the tested units of the dataset: the size of the placebo is the pooled
    rate sum x / sum m over the replicates of a cell, with the replicate as the cluster of its interval
    (``shared.mc_interval``).
    """
    run = np.asarray(run, dtype=np.int64)
    if run.shape != (cells.n_cells,) or (run.size and (run.min() < 0 or run.max() > 1)):
        raise ValueError("run must be 0 or 1 for each cell")
    units, index = np.unique(cells.units, return_inverse=True)
    part = 2 * index + run
    r, n = partition_r(cells.ya, cells.yb, cells.lib, part, 2 * len(units), compiled)
    ok = n >= min_cells
    if detection:
        for y in (cells.ya, cells.yb):
            nz = np.bincount(part, weights=np.asarray(y) > 0, minlength=2 * len(units))
            ok &= (nz >= S.DETECTION["min_nonzero"]) & (nz >= S.DETECTION["min_fraction"] * n)
    z, n, ok = S.fisher_z(r, SCALE).reshape(-1, 2), n.reshape(-1, 2), ok.reshape(-1, 2)
    test = z_test(z[:, 0] - z[:, 1], _inv_n3(n).sum(axis=1), alpha, tested=ok.all(axis=1))
    return RunSplit(units, n, test, int(test.reject.sum()), int(test.tested.sum()))


# ----------------------------------------------------------------------------
# Size formula (cond.size_formula)
# ----------------------------------------------------------------------------


def _group_sums(keys, n) -> tuple[np.ndarray, np.ndarray]:
    """Distinct values of ``keys`` (1-D, increasing) and the sum of ``n`` over the entries of each."""
    groups, index = np.unique(keys, return_inverse=True)
    return groups, np.bincount(index, weights=n, minlength=len(groups))


def _joint_codes(*labels) -> np.ndarray:
    """One integer code per entry that is equal exactly where every array of ``labels`` is equal."""
    code = np.zeros(np.shape(labels[0]), dtype=np.int64)
    for values in labels:
        distinct, index = np.unique(values, return_inverse=True)
        code = code * len(distinct) + index
    return code


@dataclass(frozen=True)
class Design:
    """The design of one pseudo-state (or state) in ``cond.size_formula``: the cells of each of its 10X runs in the
    pooled statistic, with the donor and the tissue of each run.

    ``n`` (R,): cells per run; ``donor`` (R,): donor code of each run; ``tissue`` (R,): tissue code of each run
    (the donor-tissue of a run is the pair of its donor and tissue), None when each donor has one tissue.  A
    design without runs below the unit gives one entry per unit; in the simulation without the run arm that is
    one entry per donor.  The shares and their sums of squares are computed once, at construction.
    """
    n: np.ndarray
    donor: np.ndarray
    tissue: np.ndarray | None = None

    def __post_init__(self) -> None:
        n = np.atleast_1d(np.asarray(self.n, dtype=float))
        donor = np.atleast_1d(np.asarray(self.donor))
        if n.ndim != 1 or donor.shape != n.shape or n.size == 0 or np.any(n <= 0):
            raise ValueError("Design needs the positive cell count and the donor of each run")
        total = float(n.sum())
        donors, cells = _group_sums(donor, n)
        w = {"run": float(np.sum((n / total) ** 2)), "donor": float(np.sum((cells / total) ** 2))}
        w["tissue"] = w["donor"]
        if self.tissue is not None:
            tissue = np.atleast_1d(np.asarray(self.tissue))
            if tissue.shape != n.shape:
                raise ValueError("tissue must have one entry per run")
            object.__setattr__(self, "tissue", tissue)
            w["tissue"] = float(np.sum((_group_sums(_joint_codes(donor, tissue), n)[1] / total) ** 2))
        for name, value in (("n", n), ("donor", donor), ("_total", total), ("_w", w),
                            ("_donor_shares", (donors, cells / total))):
            object.__setattr__(self, name, value)

    @classmethod
    def from_cells(cls, donor, tissue=None, run=None) -> "Design":
        """The design of the pooled cells with these labels: ``donor``, and optionally ``tissue`` and ``run``, of
        each cell (a run is identified within its donor and tissue)."""
        labels = [np.asarray(c) for c in (donor, tissue, run) if c is not None]
        _, first, counts = np.unique(_joint_codes(*labels), return_index=True, return_counts=True)
        return cls(n=counts, donor=labels[0][first], tissue=None if tissue is None else labels[1][first])

    @property
    def n_cells(self) -> float:
        return self._total

    def donor_shares(self) -> tuple[np.ndarray, np.ndarray]:
        """``(donors, c)``: the donors of the pseudo-state and each donor's share of its cells."""
        return self._donor_shares

    def w(self, level: str) -> float:
        """W_level: the sum of the squared cell shares of the pseudo-state's runs (``'run'``), donor-tissues
        (``'tissue'``) or donors (``'donor'``); 1 / R, 1 / T and 1 / J for equal shares."""
        if level not in self._w:
            raise ValueError(f"level is one of {LEVELS}, not {level!r}")
        return self._w[level]


def variances(designs: Sequence[Design], weights, *, tau2_run: float = 0.0, tau2_tissue: float = 0.0,
              tau2_donor: float = 0.0, tau2_b: float = 0.0, f: float = F_FIELLER, variance: str = "inv_n3",
              shared: Collection[str] = ()) -> tuple[float, float]:
    """``(V_test, V_true)`` of ``cond.size_formula`` for the cell-level test of sum_s w_s z_s, z_s the pooled
    statistic of pseudo-state s (two pseudo-states: weights 1 and -1; M0b: 1 for state k and -(K_e - 1)^-1 for
    each other state).

    V_test = sum_s w_s^2 / (n_s - 3), times 1.06 for ``variance='fieller'``.  V_true = f sum_s w_s^2 / (n_s - 3)
    + tau_run^2 sum_s w_s^2 W_run,s + tau_tissue^2 sum_s w_s^2 W_tissue,s + (tau_donor^2 - tau_b^2) sum_s w_s^2
    W_donor,s + tau_b^2 sum_j (sum_s w_s c_js)^2, with c_js donor j's cell share in pseudo-state s and tau_b^2 the
    part of tau_donor^2 that a donor's states share (``sim.cond_taucal``).  With tau_b^2 = 0, or with donors that
    lie in one pseudo-state each, the donor term is tau_donor^2 sum_s w_s^2 W_donor,s.  A level named in
    ``shared`` (the same block in the run split, the same units in the cell split; :data:`PLACEBO_SHARED`)
    contributes 0.  The tau^2 are variances of z on scale O (``cond.variance_components``; in simulation the
    cell's tau^2, tau_b^2 and tau_run^2).
    """
    if variance not in _TEST_FACTOR:
        raise ValueError(f"the formula covers the variances {tuple(_TEST_FACTOR)}, not {variance!r}")
    if any(level not in LEVELS for level in shared):
        raise ValueError(f"shared levels are among {LEVELS}")
    if min(tau2_run, tau2_tissue, tau2_b) < 0 or tau2_b > tau2_donor * (1 + 1e-12):
        raise ValueError("the formula needs tau2_run, tau2_tissue >= 0 and 0 <= tau2_b <= tau2_donor")
    w = np.asarray(weights, dtype=float)
    if w.shape != (len(designs),):
        raise ValueError("one weight per pseudo-state")
    n = np.array([d.n_cells for d in designs])
    if np.any(n <= 3):
        raise ValueError("the formula needs more than 3 cells in every pseudo-state")
    within = float(np.sum(w ** 2 / (n - 3.0)))
    v_true = f * within
    for level, tau2 in (("run", tau2_run), ("tissue", tau2_tissue), ("donor", tau2_donor - tau2_b)):
        if level not in shared and tau2 > 0:
            v_true += tau2 * float(sum(ws ** 2 * d.w(level) for ws, d in zip(w, designs)))
    if "donor" not in shared and tau2_b > 0:
        shares = [d.donor_shares() for d in designs]
        donors = np.concatenate([s[0] for s in shares])
        signed = np.concatenate([ws * s[1] for ws, s in zip(w, shares)])
        v_true += tau2_b * float(np.sum(_group_sums(donors, signed)[1] ** 2))
    return _TEST_FACTOR[variance] * within, v_true


def predicted_size(v_test, v_true, alpha: float = ALPHA):
    """Predicted size 2 Phi(-z_(1 - alpha / 2) sqrt(V_test / V_true)) of ``cond.size_formula`` (scalars or
    arrays)."""
    ratio = np.asarray(v_test, dtype=float) / np.asarray(v_true, dtype=float)
    return (2.0 * special.ndtr(-special.ndtri(1.0 - alpha / 2.0) * np.sqrt(ratio)))[()]


def two_sample_size(a: Design, b: Design, alpha: float = ALPHA, **components) -> float:
    """Predicted size of the two-sample cell-level test of pseudo-states A and B; ``components`` are the keyword
    arguments of :func:`variances` (the tau^2, ``f``, ``variance``, ``shared``)."""
    return float(predicted_size(*variances((a, b), (1.0, -1.0), **components), alpha))


def m0b_size(states: Sequence[Design], k: int, alpha: float = ALPHA, **components) -> float:
    """Predicted size of M0b for state ``k`` of ``states`` (the K_e states of the test) in its shared-donor form:
    A = state k, B = the unweighted mean of the other states; ``components`` as in :func:`variances`, with
    ``tau2_donor`` the tau^2 of the donor-state z and ``tau2_b`` its part shared by a donor's states."""
    if len(states) < 2:
        raise ValueError("M0b needs at least 2 states")
    weights = np.full(len(states), -1.0 / (len(states) - 1))
    weights[k] = 1.0
    return float(predicted_size(*variances(states, weights, **components), alpha))


def run_split_size(n_a, n_b, tau2_run: float, f: float = F_FIELLER, variance: str = "inv_n3",
                   alpha: float = ALPHA):
    """Predicted size of the run-split test of one unit (arrays over units): the two runs share their donor and
    tissue, which contribute 0, and each is one run, so V_true = f (1 / (n_a - 3) + 1 / (n_b - 3)) + 2 tau_run^2.
    Equal to :func:`two_sample_size` with ``shared=PLACEBO_SHARED['run']``."""
    within = _inv_n3(n_a) + _inv_n3(n_b)
    return predicted_size(_TEST_FACTOR[variance] * within, f * within + 2.0 * tau2_run, alpha)


class Band(NamedTuple):
    """Point prediction and band of ``cond.size_formula``."""
    p_mean: float
    p25: float
    p75: float
    lo: float                          # min(P25, P_mean)
    hi: float                          # max(P75, P_mean)


def prediction_band(size_own, size_q25, size_q75) -> Band:
    """P_mean, P25, P75 and the band [min(P25, P_mean), max(P75, P_mean)] of ``cond.size_formula``.

    Each argument holds the predicted size of every tested unit of the pooled observed size (edge-state x split
    in a placebo; replicate or replicate x unit in a simulation cell), so that the mean weighs the units as the
    pooled observed size does (``cond.placebo_reporting``): ``size_own`` with each unit's own tau^2 and f = 1.06,
    ``size_q25`` with every tau^2 at its 25th percentile and f = 1, ``size_q75`` with every tau^2 at its 75th
    percentile and f = 1.06.  In a simulation cell the tau^2 are those of the cell, so the call is
    ``prediction_band(size_f106, size_f1, size_f106)`` and the band runs from the prediction at f = 1 to that at
    f = 1.06 (``sim.cond_metrics``).  NaN without units.
    """
    means = [float(np.mean(s)) if np.size(s) else np.nan for s in (size_own, size_q25, size_q75)]
    p_mean, p25, p75 = means
    if np.isnan(means).any():
        return Band(p_mean, p25, p75, np.nan, np.nan)
    return Band(p_mean, p25, p75, min(p25, p_mean), max(p75, p_mean))


class Agreement(NamedTuple):
    """Agreement of an observed size with the band of ``cond.size_formula``."""
    label: str                         # CONSISTENT, UNDER, OVER or NOT_COMPUTED
    difference: float                  # observed minus predicted (P_mean)
    lower: float                       # the limits of the observed size interval minus P_mean
    upper: float


def agreement(observed: float, lower: float, upper: float, band: Band) -> Agreement:
    """The agreement label of ``cond.size_formula``: 'consistent' when the observed size interval
    ``[lower, upper]`` overlaps the band (a common end point counts), 'formula under-predicts' when its lower
    limit exceeds the band, 'formula over-predicts' when its upper limit is below it; 'not computed' without an
    interval or a band.  With it, observed minus P_mean and the interval of the observed size shifted by P_mean
    (the band ignores the estimation error of tau)."""
    if np.isnan([observed, lower, upper, band.lo, band.hi, band.p_mean]).any():
        return Agreement(NOT_COMPUTED, np.nan, np.nan, np.nan)
    label = UNDER if lower > band.hi else OVER if upper < band.lo else CONSISTENT
    return Agreement(label, float(observed - band.p_mean), float(lower - band.p_mean), float(upper - band.p_mean))


# ----------------------------------------------------------------------------
# Donor-replication count (cond.lung)
# ----------------------------------------------------------------------------


class Replication(NamedTuple):
    """Per-donor cell-level contrasts of the states of one pair and their replication (:func:`donor_replication`)."""
    donors: np.ndarray                 # (J,) donor codes, increasing
    test: ZTest                        # arrays (J, K): the contrast of donor j and state k
    n_pos: np.ndarray                  # (K,) donors with a significant positive contrast
    n_neg: np.ndarray                  # (K,) donors with a significant negative contrast
    replicated: np.ndarray             # (K,) max(n_pos, n_neg) >= need


def donor_replication(states: Sequence[Cells], need: int = REPLICATION_DONORS, alpha: float = ALPHA,
                      compiled: bool = True) -> Replication:
    """The donor-replication count of ``cond.lung`` for the states of one pair.

    For donor j and state k: z_jk = the Fisher z of the Spearman correlation over the donor's pooled cells of the
    state; the contrast is z_jk minus the mean of z_jl over the donor's other states, with variance
    1 / (n_jk - 3) + (K_j - 1)^-2 sum_{l != k} 1 / (n_jl - 3), K_j the donor's states with a statistic (at least
    2), tested two-sided at ``alpha`` against the normal law.  State k is replicated when at least ``need`` donors
    (3 of the 4 lung donors) have a significant contrast of one sign.  The count of the key is the number of
    replicated edge-states; with two states the two contrasts of a donor are equal and opposite.
    """
    cells = list(states)
    if any(c.donor is None for c in cells):
        raise ValueError("donor_replication needs the donor of each cell")
    k = len(cells)
    donors, index = np.unique(np.concatenate([np.asarray(c.donor) for c in cells]), return_inverse=True)
    state = np.repeat(np.arange(k), [c.n_cells for c in cells])
    r, n = partition_r(np.concatenate([c.ya for c in cells]), np.concatenate([c.yb for c in cells]),
                       np.concatenate([c.lib for c in cells]), index * k + state, len(donors) * k, compiled)
    z, v = S.fisher_z(r, SCALE).reshape(-1, k), _inv_n3(n).reshape(-1, k)
    has = np.isfinite(z) & np.isfinite(v)
    k_j = has.sum(axis=1, keepdims=True)
    z, v = np.where(has, z, 0.0), np.where(has, v, 0.0)
    others = np.maximum(k_j - 1, 1)
    estimate = z - (z.sum(axis=1, keepdims=True) - z) / others
    variance = v + (v.sum(axis=1, keepdims=True) - v) / others ** 2
    ok = has & (k_j >= 2)
    test = z_test(np.where(ok, estimate, np.nan), np.where(ok, variance, np.nan), alpha)
    n_pos = (test.reject & (test.stat > 0)).sum(axis=0)
    n_neg = (test.reject & (test.stat < 0)).sum(axis=0)
    return Replication(donors, test, n_pos, n_neg, np.maximum(n_pos, n_neg) >= need)
