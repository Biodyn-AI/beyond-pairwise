"""The lead-lag analysis (C2) of one run as blocks that the simulation and the application compose.

A block takes plain arrays (cells on axis 0): the ordering expression, the matrix ``X`` of the evaluated genes
(cells x genes, x = log1p(1e4 Y / lib); dense or scipy CSR), the donor codes 0..D-1, pseudo-state masks and pairs
as two index arrays into the gene axis of ``X``.  No block reads or writes a file, builds a stream label or knows
a simulation design; every random draw comes from a ``numpy.random.Generator`` that the caller passes, and the
thread pools are the caller's (``pseudotime.limit_threads``).

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``leadlag.dpt``, ``leadlag.ordering_library``, ``sim.leadlag_pseudotime_modes``, ``sim.leadlag_root``: the
  orderings.  Oracle: u = (midrank(u*) - 1/2) / n (:func:`oracle_ordering`).  Gene-split:
  the ordering expression log1p(1e4 Y_O / lib_O) with lib_O the per-cell sum of the ordering counts
  (:func:`ordering_expression`) and the DPT protocol of ``pseudotime.run_ordering`` with the root and terminal
  (pseudo-)state masks (:func:`dpt_ordering`); in-sample: the same with further genes appended, which also enter
  the library.  Cells with a library <= 0 and cells with a non-finite DPT are left out and counted; the AUC flag
  and the component flag of the run are kept.
* ``leadlag.half_samples``, ``leadlag.half_state_min``: balanced donor halves in complementary pairs and cell
  halves (:func:`donor_halves`, :func:`cell_halves`, from the design functions of the pseudotime stage); every
  half re-estimates its ordering on its own rows, the DPT with the root jitter; an oracle half re-ranks u* within
  the half; the composition and the flags of a half (:func:`half_statistics`, column list in :class:`HalfStats`).
* ``leadlag.placebo_orderings`` (two_group), ``leadlag.placebo_details`` (ii): one two-group placebo ordering per
  call, of a run or of a half (:func:`two_group_ordering`): the root-state cells first, the others after, each
  group in uniformly random order; the order is redrawn within each half.
* ``leadlag.curves``, ``leadlag.temporal_r2``, ``leadlag.evaluability_screen``, ``leadlag.monotonicity_class``,
  ``leadlag.half_rise_position``, ``leadlag.grid_lags``, ``leadlag.theta_p``, ``leadlag.theta_s``,
  ``leadlag.secondary_estimands`` (E3, E4), ``shared.pair_orientation``: the statistics of one run
  (:func:`run_statistics`): the curve fit at a bandwidth, donor-adjusted or not; the screen of each gene; class
  and half-rise position; and at each window theta_P, theta_S, the orientation, the peak lag and whether the pair
  is evaluable; Delta_half.  A half, a shuffle or a resample takes the orientation of the full data.
* ``leadlag.m7`` with ``leadlag.theta_s`` (M8) and ``leadlag.secondary_estimands`` (M9, the range of the peak
  lags), ``sim.leadlag_methods``, ``sim.leadlag_truth``: the half-sample block (:func:`m7_block` =
  :func:`half_statistics` + :func:`half_inference`): the statistics of every half with the full-data orientation,
  then ``halfsample.infer`` for theta_P (M7 on donor halves, M7c on cell halves), theta_S and Delta_half under
  every reference, the test and the coverage of a value passed in, the estimability flag, the 2.5% and 97.5%
  quantiles of the peak lags over the halves and the number of AUC-flagged halves.
* ``leadlag.donor_rule``, ``leadlag.gap_flag``, ``leadlag.diagnostics``, ``sim.leadlag_metrics``: the design
  quantities of a run (:func:`run_diagnostics`): the donor table and the donor rule with a per-tertile minimum
  that the simulation scales by n / N_L, Cramer's V of donor x u decile, Spearman(lib, u), the gap statistic.

Conventions.  An :class:`Ordering` always has one u per cell of the dataset, NaN for a cell outside the run (a
cell outside the half, a cell without an ordering library, a cell with a non-finite DPT, every cell of a run that
failed), which is what ``curves.Run`` reads.  Donors are integer codes; where the stage functions want strings the
name of code k is ``d`` + k zero-padded to two digits, so that string order is code order.  A window-dependent
result is a dict keyed by the window (0.05, 0.1, 0.2) or an array with the windows on the last axis, in the order
of ``RunStats.lams``.  A source of orderings is an object with ``full(rng)`` and ``half(half, rng)``
(:class:`OracleOrderings`, :class:`DPTOrderings`, :class:`TwoGroupOrderings`, :class:`KeptOrderings`); the
half-sample block asks it for one half at a time and gets the generator of each half from the caller's
``rng_for(kind, half_id)``, so that the caller owns the labels.

Memory.  A ``curves.Run`` holds about 8 MB.  The half-sample block builds the run of one half, keeps the
statistics of the half (a few kB) and drops the run before the next half.

Cost on two threads (measured on synthetic negative-binomial counts along a latent time: 3,000 ordering genes of
which the DPT uses 2,000, mean detection 0.15, 16 donors, 100 pairs among 200 evaluated genes; the machine was
busy with other work).  A full gene-split ordering of 3,000 cells takes 0.4 s and of 7,900 cells 1.0 s; the first
DPT of a process adds about 4 s of compilation.  The statistics of a full-data run (three windows, screen,
classes) take 30 ms.  A donor half of the 7,900-cell dataset takes 0.5 s, of which the PCA of the protocol
(arpack on the centred sparse matrix) is 0.37 s, the neighbours and the diffusion map 0.09 s, the HVGs 0.02 s,
and the curves and the statistics 0.02 s; so 100 donor halves with their own DPT take 52 to 57 s.  The block on
100 oracle halves, or on 100 two-group halves, takes 2.1 s.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sagmb import common
from sagmb.data import extracted
from sagmb.leadlag import curves as cv
from sagmb.leadlag import halfsample as hs
from sagmb.leadlag import pseudotime as pt
from sagmb.leadlag import theta as th

ORACLE, DPT, TWO_GROUP = "oracle", "dpt", "two_group"      # kinds of an ordering
OK = "ok"                                                  # status of a run that gave an ordering
LAMBDAS = th.LAMBDAS                                       # the three windows; every statistic at each
BANDWIDTH = cv.BANDWIDTH                                   # h = 0.05, also the bandwidth of the screen's R2_t
HALF_STATE_MIN = pt.HALF_STATE_MIN                         # leadlag.half_state_min: 20 cells of every state
ROOT, TERMINAL = "root", "terminal"                        # the two pseudo-states of sim.leadlag_root
LANDMARK_PAIRS, ALL_PAIRS = "landmark", "all"              # which pairs get theta_S on the halves
PEAK_LAG_QUANTILES = (0.025, 0.975)                        # E3: the descriptive range over the stored halves
METHOD_OF_KIND = {"donor": "M7", "cell": "M7c"}            # leadlag.m7: cell halves are M7c

RngFor = Callable[[str, int], np.random.Generator]         # (kind of the half, half id) -> generator


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------


def _cell_index(cells, n: int) -> np.ndarray:
    """Positions of a set of cells among the ``n`` cells of the dataset, sorted (the dataset's cell order is the
    order of every run); ``cells`` is None (all), a boolean mask or an index array."""
    if cells is None:
        return np.arange(n, dtype=np.int64)
    c = np.asarray(cells)
    if c.dtype == bool:
        if c.shape != (n,):
            raise ValueError("a cell mask needs one flag per cell")
        return np.flatnonzero(c).astype(np.int64)
    if c.ndim != 1 or (c.size and c.dtype.kind not in "iu"):
        raise ValueError("cells are given as a boolean mask or a 1-d integer index")
    c = np.unique(c.astype(np.int64))
    if c.size and (c[0] < 0 or c[-1] >= n):
        raise ValueError("a cell index lies outside the dataset")
    return c


def _codes(donor) -> np.ndarray:
    d = np.asarray(donor)
    if d.ndim != 1 or d.dtype.kind not in "iu" or (d.size and d.min() < 0):
        raise ValueError("donors are non-negative integer codes, one per cell")
    return d.astype(np.int64)


def _name_width(codes: np.ndarray) -> int:
    return max(2, len(str(int(codes.max())))) if codes.size else 2


def donor_names(donor, width: int | None = None) -> np.ndarray:
    """The name of each donor code where a stage function wants a string: ``d`` + the code zero-padded to two
    digits (more when a code has more), so that the string order is the code order."""
    d = _codes(donor)
    w = _name_width(d) if width is None else int(width)
    return np.char.add("d", np.char.zfill(d.astype(str), w))


def evaluation_expression(Y, lib) -> sp.csr_matrix:
    """x = log1p(1e4 Y / lib) of the evaluated genes (``leadlag.curves``; CSR float32, as the pseudotime stage
    computes its expression).  ``Y``: counts (cells x genes), ``lib``: the positive library of each cell."""
    return extracted.log1p_cp10k(sp.csr_matrix(Y), lib)


# ----------------------------------------------------------------------------
# Orderings
# ----------------------------------------------------------------------------


@dataclass
class Ordering:
    """One ordering of one set of cells.

    ``kind``: 'oracle', 'dpt' or 'two_group'.  ``u`` (cells of the dataset,): the quantile time of the run, NaN for
    a cell outside it.  ``cells``: the sorted positions of the cells the ordering was made on (all cells, or those
    of a half).  ``status``: 'ok', or why the DPT gave no ordering (the statuses of ``pseudotime.run_dpt``; u is
    then NaN everywhere).  ``dpt`` (cells of the dataset,) of a DPT run: the DPT, inf for a cell outside the
    root's component, NaN for a cell outside the run; None otherwise.  Counts of a DPT run: ``n_excluded`` (cells
    of ``cells`` without a positive ordering library), ``n_nonfinite`` (cells with a non-finite DPT).  Root
    diagnostics of a DPT run (``leadlag.dpt.root``): ``auc`` (DC1 AUC of terminal against root-state cells),
    ``auc_flag`` (AUC < 0.75 or undefined), ``n_components`` and ``components_flag`` (more than one component of
    the kNN graph), ``root`` and ``medoid`` (positions among the cells of the dataset, -1 without one),
    ``n_root_candidates`` (the members of the extreme set among which the root was drawn; 1 without jitter),
    ``n_hvg``, ``seconds`` (wall time of the run) and ``info`` (the root record of the stage).
    """
    kind: str
    u: np.ndarray
    cells: np.ndarray
    status: str = OK
    dpt: np.ndarray | None = None
    n_excluded: int = 0
    n_nonfinite: int = 0
    auc: float = float("nan")
    auc_flag: bool = False
    n_components: int = 0
    components_flag: bool = False
    root: int = -1
    medoid: int = -1
    n_root_candidates: int = 0
    n_hvg: int = 0
    seconds: float = 0.0
    info: dict = field(default_factory=dict)

    @property
    def n_total(self) -> int:
        """Cells of the dataset."""
        return int(self.u.size)

    @property
    def finite(self) -> np.ndarray:
        """(cells,) bool: the cells of the run, those with a u."""
        return np.isfinite(self.u)

    @property
    def n_finite(self) -> int:
        return int(np.isfinite(self.u).sum())

    @property
    def ok(self) -> bool:
        """The run gave an ordering that curves can be fitted on (status 'ok' and at least 3 cells)."""
        return self.status == OK and self.n_finite >= 3


def oracle_ordering(u_star, cells=None) -> Ordering:
    """The oracle ordering of ``sim.leadlag_pseudotime_modes``: u = (midrank(u*) - 1/2) / n over the dataset's
    cells; with ``cells`` (a half) u* is re-ranked within those cells, n their number.  ``u_star``: any time whose
    ranks are wanted (u*, or tau, which has the same ranks); a NaN is a cell outside the run."""
    t = np.asarray(u_star, dtype=float)
    if t.ndim != 1:
        raise ValueError("u_star holds one value per cell")
    idx = _cell_index(cells, t.size)
    u = np.full(t.size, np.nan)
    u[idx] = pt.quantile_time(t[idx])
    return Ordering(ORACLE, u, idx)


def ordering_expression(Y_O, extra=None, in_library=None) -> tuple[sp.csr_matrix, np.ndarray]:
    """The ordering expression log1p(1e4 Y_O / lib_O) and its library (``leadlag.ordering_library``).

    ``Y_O``: counts of the ordering genes (cells x genes; dense or scipy sparse).  ``extra``: counts of further
    genes appended to the matrix (the in-sample mode of ``sim.leadlag_pseudotime_modes``: the focal genes become
    HVG candidates and their counts enter the library).  ``in_library`` (one flag per column, the appended ones
    included): the genes whose counts lib_O sums (the genes of shared.library_genes in the application); all by
    default.  Returns ``(x, lib)``: CSR float32 (cells x genes) with a zero row where lib <= 0, and lib (cells,).
    A cell is kept in the ordering when ``lib > 0``.
    """
    Y = sp.csr_matrix(Y_O)
    if extra is not None:
        Y = sp.hstack([Y, sp.csr_matrix(extra)], format="csr")
    flags = np.ones(Y.shape[1], dtype=bool) if in_library is None else np.asarray(in_library, dtype=bool)
    lib = pt.ordering_library(Y, flags)
    return pt.ordering_expression(Y, lib), lib


def dpt_ordering(x, keep, root_mask, terminal_mask, *, cells=None, rng: np.random.Generator | None = None,
                 genes=None) -> Ordering:
    """The DPT protocol of ``leadlag.dpt`` on an ordering expression (``pseudotime.run_ordering``, as it is).

    ``x``: the ordering expression (cells x ordering genes, CSR); ``keep`` (cells,): the cells with a positive
    ordering library; ``root_mask``, ``terminal_mask`` (cells,): the root- and terminal-state cells (the
    pseudo-states of ``sim.leadlag_root``, labels of the full dataset).  ``cells``: run the protocol on these rows
    only (a half: HVGs, PCA, kNN, diffusion map and DPT are those of the half).  ``rng``: when given, the root is
    jittered by ``leadlag.half_samples.root_jitter`` with this generator (one draw); a full-data run passes none.
    ``genes``: names of the columns (the column numbers by default).
    """
    x = sp.csr_matrix(x)
    n = x.shape[0]
    keep = np.asarray(keep, dtype=bool)
    root_mask = np.asarray(root_mask, dtype=bool)
    terminal_mask = np.asarray(terminal_mask, dtype=bool)
    if not keep.shape == root_mask.shape == terminal_mask.shape == (n,):
        raise ValueError("keep and the state masks need one value per cell of x")
    idx = _cell_index(cells, n)
    names = np.arange(x.shape[1]) if genes is None else genes
    kw = {} if rng is None else {"jitter_frac": pt.ROOT_JITTER_FRAC, "root_rng": rng}
    sub = cells is not None
    res = pt.run_ordering(x[idx] if sub else x, names, keep[idx], root_mask[idx], terminal_mask[idx], **kw)
    u, t = np.full(n, np.nan), np.full(n, np.nan)
    u[idx], t[idx] = res.u, res.dpt
    ri = res.root_info
    return Ordering(DPT, u, idx, status=res.status, dpt=t, n_excluded=int(res.n_excluded),
                    n_nonfinite=int(res.n_nonfinite), auc=float(ri.get("dc1_auc", np.nan)),
                    auc_flag=bool(ri.get("auc_flag", False)), n_components=int(res.n_components),
                    components_flag=bool(ri.get("components_flag", False)),
                    root=int(idx[res.root]) if res.root >= 0 else -1,
                    medoid=int(idx[res.medoid]) if res.medoid >= 0 else -1,
                    n_root_candidates=int(res.n_root_candidates), n_hvg=len(res.hvg), seconds=float(res.seconds),
                    info=dict(ri))


def two_group_ordering(root_mask, rng: np.random.Generator, cells=None) -> Ordering:
    """One two-group placebo ordering (``leadlag.placebo_orderings.two_group``): the root-state cells first and
    all other cells after, each group in uniformly random order; u = (position - 1/2) / n over the run's cells.

    ``rng`` gives a permutation of the root-state cells and then one of the others, as the pseudotime stage
    draws them.  With ``cells`` (a half) the order is drawn within those cells and n is their number; the states
    are those of the full dataset.  No DPT is involved, so every cell of the run has a u.
    """
    root = np.asarray(root_mask, dtype=bool)
    if root.ndim != 1:
        raise ValueError("root_mask holds one flag per cell")
    if rng is None:
        raise ValueError("a two-group ordering needs a generator")
    idx = _cell_index(cells, root.size)
    a, b = np.flatnonzero(root[idx]), np.flatnonzero(~root[idx])
    order = np.r_[rng.permutation(a), rng.permutation(b)]
    v = np.empty(idx.size)
    v[order] = (np.arange(idx.size) + 0.5) / idx.size
    u = np.full(root.size, np.nan)
    u[idx] = v
    return Ordering(TWO_GROUP, u, idx)


def state_labels(root_mask, terminal_mask) -> tuple[np.ndarray, tuple[str, str]]:
    """State labels of the cells from the two pseudo-state masks of ``sim.leadlag_root``: 'root', 'terminal' and
    '' for a cell in neither; and the states that the composition of a half counts, ('root', 'terminal')."""
    root = np.asarray(root_mask, dtype=bool)
    term = np.asarray(terminal_mask, dtype=bool)
    if root.shape != term.shape or np.any(root & term):
        raise ValueError("the root and the terminal mask have one shape and share no cell")
    return np.where(root, ROOT, np.where(term, TERMINAL, "")), (ROOT, TERMINAL)


# ----------------------------------------------------------------------------
# Halves
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Half:
    """One half-sample: ``kind`` ('donor' or 'cell'), ``half_id`` (2 x pair for half a, + 1 for half b),
    ``pair_id``, ``side`` ('a' or 'b'), ``cells`` (sorted positions of its cells), ``donors`` (the donor codes it
    holds: for a cell half every donor with a cell in it) and the factor ``r`` of ``leadlag.m7``: D_h / (D - D_h)
    for a donor half, n_h / (n - n_h) for a cell half."""
    kind: str
    half_id: int
    pair_id: int
    side: str
    cells: np.ndarray
    donors: tuple[int, ...]
    r: float

    @property
    def n_cells(self) -> int:
        return int(self.cells.size)


def donor_halves(donor, n_halves: int, rng: np.random.Generator) -> list[Half]:
    """Balanced donor halves in complementary pairs (``leadlag.half_samples``; ``pseudotime.donor_half_design``).

    ``donor`` (cells,): donor codes; ``n_halves``: S (200 in the application, 100 in the simulation).  Half a of a
    pair holds floor(D/2) donors and half b the others.  All distinct halves when no more than S exist (in
    lexicographic order of the donor codes; ``rng`` is then not used), otherwise S/2 distinct pairs drawn from
    ``rng``.  The list is in design order: a and b of pair 0, then of pair 1, and so on; empty for one donor.
    """
    d = _codes(donor)
    levels = np.unique(d)
    design = pt.donor_half_design(donor_names(levels), int(n_halves), rng)
    out = []
    for rec in design:
        codes = np.array([int(str(s)[1:]) for s in rec["donors"]], dtype=np.int64)
        out.append(Half("donor", int(rec["half_id"]), int(rec["pair_id"]), str(rec["side"]),
                        np.flatnonzero(np.isin(d, codes)), tuple(int(c) for c in codes),
                        float(hs.half_factor(codes.size, levels.size))))
    return out


def cell_halves(donor, n_halves: int, rng: np.random.Generator) -> list[Half]:
    """Cell halves in complementary pairs, the halves of M7c (``pseudotime.cell_half_design``): each donor's cells
    are halved at random, an odd cell going to a random side; ``n_halves`` // 2 pairs, in the order a, b of pair
    0, then of pair 1.  n of the factor is the number of cells of ``donor``."""
    d = _codes(donor)
    masks = pt.cell_half_design(donor_names(d), int(n_halves) // 2, rng)
    out = []
    for pid, m in enumerate(masks):
        for side, mm in (("a", m), ("b", ~m)):
            cells = np.flatnonzero(mm)
            out.append(Half("cell", 2 * pid + (side == "b"), pid, side, cells,
                            tuple(int(c) for c in np.unique(d[cells])), float(hs.half_factor(cells.size, d.size))))
    return out


def _half_cells(half, n: int) -> np.ndarray:
    return _cell_index(half.cells if isinstance(half, Half) else half, n)


class OracleOrderings:
    """Oracle orderings of a dataset: ``full()`` ranks u* over all cells and ``half(half)`` within a half."""
    draws = False

    def __init__(self, u_star):
        self.u_star = np.asarray(u_star, dtype=float)

    def full(self, rng: np.random.Generator | None = None) -> Ordering:
        return oracle_ordering(self.u_star)

    def half(self, half, rng: np.random.Generator | None = None) -> Ordering:
        return oracle_ordering(self.u_star, _half_cells(half, self.u_star.size))


class DPTOrderings:
    """DPT orderings of a dataset (the gene-split mode, or the in-sample mode with a wider expression).

    ``x``: the ordering expression of :func:`ordering_expression`, kept here and read row-wise by every half;
    ``lib``: its library (a cell with lib <= 0 is left out of every ordering); ``root_mask``, ``terminal_mask``:
    the (pseudo-)states.  ``full()`` is the full-data run (no jitter); ``half(half, rng)`` re-estimates HVGs, PCA,
    kNN, the diffusion map and the DPT on the rows of the half, with the root jitter drawn from ``rng``.
    """
    draws = True

    def __init__(self, x, lib, root_mask, terminal_mask, genes=None):
        self.x = sp.csr_matrix(x)
        self.keep = np.asarray(lib, dtype=float) > 0
        self.root_mask = np.asarray(root_mask, dtype=bool)
        self.terminal_mask = np.asarray(terminal_mask, dtype=bool)
        self.genes = np.arange(self.x.shape[1]) if genes is None else genes

    def full(self, rng: np.random.Generator | None = None) -> Ordering:
        return dpt_ordering(self.x, self.keep, self.root_mask, self.terminal_mask, genes=self.genes)

    def half(self, half, rng: np.random.Generator | None) -> Ordering:
        if rng is None:
            raise ValueError("the DPT of a half needs the generator of its root jitter")
        return dpt_ordering(self.x, self.keep, self.root_mask, self.terminal_mask,
                            cells=_half_cells(half, self.x.shape[0]), rng=rng, genes=self.genes)


class TwoGroupOrderings:
    """Two-group placebo orderings of a dataset: ``full(rng)`` is one placebo ordering of all cells and
    ``half(half, rng)`` redraws the order within each group among the cells of a half."""
    draws = True

    def __init__(self, root_mask):
        self.root_mask = np.asarray(root_mask, dtype=bool)

    def full(self, rng: np.random.Generator) -> Ordering:
        return two_group_ordering(self.root_mask, rng)

    def half(self, half, rng: np.random.Generator) -> Ordering:
        return two_group_ordering(self.root_mask, rng, _half_cells(half, self.root_mask.size))


class KeptOrderings:
    """Orderings of halves that exist already (computed by :func:`half_orderings`, or read from a store), so that
    several curve variants are fitted on the same halves without a second DPT.  ``orders``: one ordering per half
    of ``halves``, in the same order."""
    draws = False

    def __init__(self, halves: Sequence[Half], orders: Sequence[Ordering]):
        if len(halves) != len(orders):
            raise ValueError("one ordering per half")
        self._by = {(h.kind, h.half_id): o for h, o in zip(halves, orders)}

    def half(self, half: Half, rng: np.random.Generator | None = None) -> Ordering:
        return self._by[(half.kind, half.half_id)]


def _half_rng(source, half: Half, rng_for: RngFor | None) -> np.random.Generator | None:
    if not getattr(source, "draws", True) or rng_for is None:
        return None
    return rng_for(half.kind, half.half_id)


def half_orderings(source, halves: Sequence[Half], rng_for: RngFor | None = None) -> KeptOrderings:
    """The ordering of every half, kept (one u vector per half): ``source.half(half, rng_for(kind, half_id))``
    for each half in turn.  ``rng_for`` is not called for a source that draws nothing (the oracle)."""
    return KeptOrderings(halves, [source.half(h, _half_rng(source, h, rng_for)) for h in halves])


# ----------------------------------------------------------------------------
# Statistics of one run
# ----------------------------------------------------------------------------


@dataclass
class RunStats:
    """Statistics of the genes and pairs of one run (:func:`run_statistics`).

    The run: ``u`` (cells,) as given, ``h``, ``adjusted``, ``n_cells`` (cells with a u), ``lams`` (the windows).
    Genes (columns of X): ``q`` (half-rise position on the lattice curve, NaN when undefined), ``constant`` (bool:
    constant over the run's cells); with ``classes``: ``cls`` (int8 codes of ``curves``: 1 monotone, 0 landmark,
    -1 undefined) and ``iso_r2`` (the larger isotonic R2); with ``screen``: ``n_nonzero``, ``n_detection_cells``,
    ``r2_t`` (the donor-adjusted R2_t at h = 0.05 along this u) and ``screened`` (bool: detection >= 10% and
    R2_t >= 0.01).  Pairs: ``ix``, ``iy``; ``windows``: ``{window: theta.PairStats}`` with arrays (pairs,):
    a_p, rho0, s, theta_p, a_s, theta_s, peak_lag, at_boundary, evaluable; ``delta_half`` (pairs,): q_Y - q_X of
    every pair (NaN where a q is undefined); with ``classes``: ``landmark`` (the TF is of landmark class: theta_S
    is reported) and ``both_monotone`` (Delta_half is reported); with ``screen``: ``pair_screened`` (both genes
    pass).  ``run`` and ``fit`` (``curves.Run``, ``curves.CurveFit``) are kept unless ``keep=False``.
    """
    u: np.ndarray
    h: float
    adjusted: bool
    n_cells: int
    lams: tuple[float, ...]
    ix: np.ndarray
    iy: np.ndarray
    windows: dict[float, th.PairStats]
    q: np.ndarray
    delta_half: np.ndarray
    constant: np.ndarray
    cls: np.ndarray | None = None
    iso_r2: np.ndarray | None = None
    landmark: np.ndarray | None = None
    both_monotone: np.ndarray | None = None
    n_nonzero: np.ndarray | None = None
    n_detection_cells: int = 0
    r2_t: np.ndarray | None = None
    screened: np.ndarray | None = None
    pair_screened: np.ndarray | None = None
    run: cv.Run | None = None
    fit: cv.CurveFit | None = None

    def stack(self, name: str) -> np.ndarray:
        """A field of ``theta.PairStats`` at every window: (pairs, windows), in the order of ``lams``."""
        return np.stack([getattr(self.windows[lam], name) for lam in self.lams], axis=-1)

    def orientation(self) -> dict[float, np.ndarray]:
        """``{window: s}``: the orientation of every pair, to pass to a half, a shuffle or a resample."""
        return {lam: self.windows[lam].s for lam in self.lams}

    @property
    def theta_s_landmark(self) -> np.ndarray:
        """theta_S (pairs, windows) of the pairs whose TF is of landmark class, NaN for the others."""
        self._need_classes()
        return np.where(self.landmark[:, None], self.stack("theta_s"), np.nan)

    @property
    def delta_half_monotone(self) -> np.ndarray:
        """Delta_half (pairs,) of the pairs with both genes of monotone class, NaN for the others (E4)."""
        self._need_classes()
        return np.where(self.both_monotone, self.delta_half, np.nan)

    def _need_classes(self) -> None:
        if self.cls is None:
            raise ValueError("these statistics were computed without the classes")


def _run_input(ordering, n: int) -> tuple[np.ndarray, np.ndarray | None]:
    if isinstance(ordering, Ordering):
        if ordering.n_total != n:
            raise ValueError("the ordering and X have different numbers of cells")
        return ordering.u, (None if ordering.cells.size == n else ordering.cells)
    u = np.asarray(ordering, dtype=float)
    if u.shape != (n,):
        raise ValueError("u needs one value per row of X")
    return u, None


def _orientation(s, lams: Sequence[float]):
    if s is None:
        return None
    if isinstance(s, RunStats):
        s = s.orientation()
    return {lam: s[lam] for lam in lams}


def run_statistics(ordering, donor, X, ix, iy, *, h: float = BANDWIDTH, adjust: bool = True, weights=None, s=None,
                   lams: Sequence[float] = LAMBDAS, spearman=True, screen: bool = True, classes: bool = True,
                   keep: bool = True) -> RunStats:
    """The curves and the pair statistics of one run (``leadlag.curves``, ``leadlag.theta_p``, ``leadlag.theta_s``,
    ``leadlag.secondary_estimands``).

    ``ordering``: an :class:`Ordering`, or a vector u (cells,) with NaN outside the run.  ``donor`` (cells,):
    donor codes.  ``X`` (cells x genes; dense or scipy CSR): x = log1p(1e4 Y / lib) of the evaluated genes.
    ``ix``, ``iy``: gene indices of X (the TF or decoy) and of Y (the target or control) of each pair.  ``h``: the
    bandwidth of the curves; ``adjust``: donor effects by backfitting (False: the unadjusted curves);
    ``weights``: cell weights of a resample.  ``s``: the orientation to use, ``{window: array (pairs,)}`` or the
    :class:`RunStats` of the full data; None on the full data, where every pair takes the sign of its own
    rho_P(0) at each window (+1 at 0).  ``lams``: the windows.  ``spearman``: True, False or a mask over pairs
    (theta_S is NaN for the others).

    ``screen`` (``leadlag.evaluability_screen``): detection is counted in whole numbers over the cells the
    ordering was made on (all cells of the dataset for a full-data run, with or without a u), and R2_t is the
    donor-adjusted R2 at h = 0.05 along this u, whatever the bandwidth and the adjustment of the curves.
    ``classes``: the monotonicity class of every gene from its lattice curve at ``h`` (the half-rise position is
    always computed).  ``keep``: keep the run and the fit in the result (about 8 MB and 16 kB per gene).

    Raises ``ValueError`` when the ordering has fewer than 3 cells or the local design is singular at an occupied
    bin (``curves.Run``).
    """
    u, cells = _run_input(ordering, X.shape[0])
    run = cv.Run(u, donor, h, weights=weights, adjust=adjust)
    return _statistics(run, u, cells, X, ix, iy, s, lams, spearman, screen, classes, keep)


def _statistics(run: cv.Run, u: np.ndarray, cells: np.ndarray | None, X, ix, iy, s, lams, spearman, screen: bool,
                classes: bool, keep: bool) -> RunStats:
    """The statistics of :func:`run_statistics` on a run that exists (``cells``: the cells over which detection
    is counted, None for all rows of X)."""
    h, adjust = run.h, run.adjust
    lams = tuple(th.window(lam).lam for lam in lams)
    sums = run.sums(X)
    fit = run.fit_sums(sums)
    ix = np.asarray(ix, dtype=np.int64)
    iy = np.asarray(iy, dtype=np.int64)
    windows = th.pair_statistics_windows(fit.m, ix, iy, lams, s=_orientation(s, lams), spearman=spearman)
    q = cv.half_rise_position(fit.m)
    out = RunStats(u=u, h=float(h), adjusted=bool(adjust), n_cells=run.n_cells, lams=lams, ix=ix, iy=iy,
                   windows=windows, q=q, delta_half=th.delta_half(q, ix, iy), constant=fit.constant)
    if classes:
        out.cls, out.iso_r2 = cv.monotonicity_class(fit.m)
        out.landmark = out.cls[ix] == cv.LANDMARK
        out.both_monotone = (out.cls[ix] == cv.MONOTONE) & (out.cls[iy] == cv.MONOTONE)
    if screen:
        primary = adjust and abs(float(h) - BANDWIDTH) < 1e-12
        out.r2_t = fit.r2 if primary else run.at_bandwidth(BANDWIDTH).fit_sums(sums, adjust=True).r2
        out.n_nonzero = cv.n_nonzero(X, cells)
        out.n_detection_cells = int(X.shape[0] if cells is None else cells.size)
        out.screened = cv.evaluable(out.n_nonzero, out.n_detection_cells, out.r2_t)
        out.pair_screened = cv.pairs_evaluable(out.screened, ix, iy)
    if keep:
        out.run, out.fit = run, fit
    return out


# ----------------------------------------------------------------------------
# The half-sample block (M7, M7c, M8, M9)
# ----------------------------------------------------------------------------

HALF_COLUMNS = ("kind", "half_id", "pair_id", "side", "r", "n_cells", "n_donors", "kish_donors", "state_min",
                "state_flag", "status", "n_finite", "n_excluded", "n_nonfinite", "auc", "auc_flag", "n_components",
                "components_flag", "spearman_full")


@dataclass
class HalfStats:
    """Statistics of every half of one kind (:func:`half_statistics`), halves on axis 0 in the order of the list.

    ``theta_p``, ``theta_s`` and ``peak_lag`` (halves, pairs, windows), with the full-data orientation; NaN where
    the half's value is undefined (also for every pair of a half whose ordering or curves failed);
    ``delta_half`` (halves, pairs): q_Y - q_X on the half's curves; ``at_boundary`` and ``evaluable`` (halves,
    pairs, windows) bool; ``r`` (halves,): the factors r_h.  ``table``: one row per half with the columns of
    ``HALF_COLUMNS``: the design (kind, half_id, pair_id, side, r, n_cells, n_donors, kish_donors: the Kish number
    of donors over the half's cells), the composition (state_min: the smallest number of cells of a state;
    state_flag: below ``leadlag.half_state_min``; NaN and False without states), the run (status, n_finite,
    n_excluded: cells without an ordering library, n_nonfinite: cells with a non-finite DPT, auc, auc_flag,
    n_components, components_flag) and spearman_full, the Spearman correlation of the half's u with the
    full-data u over the half's cells.  ``theta_s_pairs``: the pairs with a theta_S on the halves ('landmark' or
    'all').
    """
    kind: str
    lams: tuple[float, ...]
    theta_p: np.ndarray
    theta_s: np.ndarray
    delta_half: np.ndarray
    peak_lag: np.ndarray
    at_boundary: np.ndarray
    evaluable: np.ndarray
    r: np.ndarray
    table: pd.DataFrame
    theta_s_pairs: str = LANDMARK_PAIRS

    @property
    def n_halves(self) -> int:
        return int(self.r.size)


def half_composition(half: Half, state, donor, states: Sequence[str], state_min: int = HALF_STATE_MIN) -> dict:
    """The composition of one half (``pseudotime.half_composition``): the cells per state, their minimum, the flag
    of ``leadlag.half_state_min`` (a state with fewer than ``state_min`` cells), the donors and their Kish number.
    ``state`` (cells,): the state label of each cell of the dataset; ``states``: the states that are counted."""
    prim = pd.DataFrame({"state": np.asarray(state).astype(str), "donor": donor_names(donor)})
    return _composition(prim, half, states, state_min)


def _composition(prim: pd.DataFrame | None, half: Half, states, state_min: int) -> dict:
    if prim is None or "state" not in prim:
        names = np.asarray(prim["donor"])[half.cells] if prim is not None else np.empty(0, dtype=str)
        return {"n_by_state": {}, "state_min": float("nan"), "state_flag": False,
                "n_donors": int(np.unique(names).size), "kish_donors": pt.kish_n(names)}
    out = pt.half_composition(prim, half.cells, list(states))
    out["state_flag"] = bool(out["state_min"] < state_min) if out["n_by_state"] else True
    return out


def _half_row(half: Half, order: Ordering, full_u: np.ndarray, comp: dict) -> dict:
    return {"kind": half.kind, "half_id": half.half_id, "pair_id": half.pair_id, "side": half.side, "r": half.r,
            "n_cells": half.n_cells, "n_donors": comp["n_donors"], "kish_donors": comp["kish_donors"],
            "state_min": comp["state_min"], "state_flag": comp["state_flag"], "status": order.status,
            "n_finite": order.n_finite, "n_excluded": order.n_excluded, "n_nonfinite": order.n_nonfinite,
            "auc": order.auc, "auc_flag": order.auc_flag, "n_components": order.n_components,
            "components_flag": order.components_flag,
            "spearman_full": pt._spearman(order.u[half.cells], full_u[half.cells])}


def _one_kind(halves: Sequence[Half]) -> str:
    kinds = {h.kind for h in halves}
    if len(kinds) > 1:
        raise ValueError("the halves of one block are of one kind (donor halves or cell halves)")
    return kinds.pop() if kinds else "donor"


def half_statistics(X, donor, ix, iy, full: RunStats, halves: Sequence[Half], source, rng_for: RngFor | None = None,
                    *, state=None, states: Sequence[str] | None = None, state_min: int = HALF_STATE_MIN,
                    theta_s_pairs: str = LANDMARK_PAIRS) -> HalfStats:
    """The statistics of every half with the full-data orientation (``leadlag.m7``, estimates).

    For each half in turn: its ordering from ``source.half(half, rng_for(kind, half_id))``; its own curves (the
    half's cells, its own u, donor effects of its donors) at the bandwidth and the adjustment of ``full``; theta_P
    and the peak lag at every window of ``full`` with the orientation of ``full``; theta_S for the pairs whose TF
    is of landmark class on the full data (``theta_s_pairs='landmark'``, as ``leadlag.theta_s`` reports it) or for
    every pair ('all'); Delta_half.  One run is in memory at a time.  A half whose ordering failed, has fewer
    than 3 cells, or whose curves cannot be fitted keeps NaN for every pair and its status says why.

    ``state`` (cells,) with ``states``: the state label of every cell and the states counted for the composition
    of a half (:func:`state_labels` for the simulation); without them the table has no state minimum.
    """
    kind = _one_kind(halves)
    if theta_s_pairs not in (LANDMARK_PAIRS, ALL_PAIRS):
        raise ValueError(f"theta_s_pairs is {LANDMARK_PAIRS!r} or {ALL_PAIRS!r}")
    if theta_s_pairs == LANDMARK_PAIRS:
        full._need_classes()
    want_s = full.landmark if theta_s_pairs == LANDMARK_PAIRS else True
    lams, n_pairs, n_halves = full.lams, full.ix.size, len(halves)
    shape = (n_halves, n_pairs, len(lams))
    theta_p, theta_s, peak = (np.full(shape, np.nan) for _ in range(3))
    boundary, evaluable = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    delta = np.full((n_halves, n_pairs), np.nan)
    prim = pd.DataFrame({"donor": donor_names(donor)})
    if state is not None:
        if states is None:
            raise ValueError("the states to count are named with the state labels")
        prim["state"] = np.asarray(state).astype(str)
    orient = full.orientation()
    rows = []
    for k, half in enumerate(halves):
        order = source.half(half, _half_rng(source, half, rng_for))
        row = _half_row(half, order, full.u, _composition(prim, half, states, state_min))
        run = None
        if order.ok:
            try:
                run = cv.Run(order.u, donor, full.h, adjust=full.adjusted)
            except ValueError as err:                     # no curve on this half: every pair is undefined on it
                row["status"] = f"curves: {err}"
        elif order.status == OK:
            row["status"] = "too_few_cells"
        if run is not None:
            st = _statistics(run, order.u, order.cells, X, ix, iy, orient, lams, want_s, False, False, False)
            theta_p[k], theta_s[k], peak[k] = st.stack("theta_p"), st.stack("theta_s"), st.stack("peak_lag")
            boundary[k], evaluable[k] = st.stack("at_boundary"), st.stack("evaluable")
            delta[k] = st.delta_half
        rows.append(row)
    return HalfStats(kind=kind, lams=lams, theta_p=theta_p, theta_s=theta_s, delta_half=delta, peak_lag=peak,
                     at_boundary=boundary, evaluable=evaluable, r=np.array([h.r for h in halves], dtype=float),
                     table=pd.DataFrame(rows, columns=list(HALF_COLUMNS)), theta_s_pairs=theta_s_pairs)


def reference_df(donor, u) -> dict[str, float]:
    """The df of every reference of ``halfsample`` ('kish', 'donors', 'satterthwaite', 'normal') from the cells
    per donor with a finite full-data u (``leadlag.m7``: D_Kish - 1 is the reference of M7, M8 and M9)."""
    return hs.reference_df(hs.donor_counts(_codes(donor), np.isfinite(np.asarray(u, dtype=float))))


@dataclass
class M7Result:
    """Half-sample inference of one run on the halves of one kind (:func:`half_inference`, :func:`m7_block`).

    ``method``: 'M7' on donor halves, 'M7c' on cell halves (``label`` then holds the label of ``leadlag.m7``);
    ``full`` and ``halves``: the statistics it was made from; ``df``: the df of every reference.  ``theta_p``
    (M7 or M7c), ``theta_s`` (M8) and ``delta_half`` (M9): ``halfsample.Inference`` objects, the first two with
    arrays (pairs, windows) and the third (pairs,); with the references on a last axis where a result depends on
    one.  Each holds the estimate, V, S', the estimability flag (``estimable``, ``not_estimable``,
    ``no_estimate``), the interval, the p-value and the rejection of 0 and, when a value was passed in,
    ``p_null``, ``reject_null`` and ``covers`` for it (non-coverage as the rules count it is ``~covers``, which
    includes a pair that is not estimable).  theta_S is inferred for the pairs whose TF is of landmark class and
    Delta_half for the pairs with both genes monotone (full-data classes); the other pairs have no estimate.
    ``peak_lag_low``, ``peak_lag_high`` (pairs, windows): the 2.5% and 97.5% quantiles of the peak lags of the
    halves in use with a defined peak lag, ``peak_lag_n`` their number.  Counts over the halves given:
    ``n_halves``, ``n_used`` (the halves in the inference), ``n_failed`` (no ordering or no curves),
    ``n_auc_flagged``, ``n_state_flagged``.
    """
    method: str
    kind: str
    label: str
    full: RunStats
    halves: HalfStats
    df: dict[str, float]
    theta_p: hs.Inference
    theta_s: hs.Inference
    delta_half: hs.Inference
    peak_lag_low: np.ndarray
    peak_lag_high: np.ndarray
    peak_lag_n: np.ndarray
    n_halves: int
    n_used: int
    n_failed: int
    n_auc_flagged: int
    n_state_flagged: int
    nulls: dict
    alpha: float
    dropped_auc_flagged: bool = False

    def without_auc_flagged(self) -> "M7Result | None":
        """The same inference without the AUC-flagged halves (the sensitivity of ``leadlag.m7``); None when no
        half is flagged."""
        if self.n_auc_flagged == 0:
            return None
        return half_inference(self.full, self.halves, self.df, drop_auc_flagged=True, alpha=self.alpha, **self.nulls)


def half_inference(full: RunStats, halves: HalfStats, df: Mapping[str, float] | float, *, null_theta_p=None,
                   null_theta_s=None, null_delta_half=None, drop_auc_flagged: bool = False,
                   alpha: float = hs.ALPHA) -> M7Result:
    """``halfsample.infer`` on the statistics of a run and of its halves (``leadlag.m7``; M8 and M9 are the same
    procedure on theta_S and on Delta_half, each with its own half-sample variance).

    ``df``: the df of every reference (:func:`reference_df`), or one number.  ``null_theta_p``, ``null_theta_s``
    (pairs, windows) and ``null_delta_half`` (pairs,): values whose test and coverage are wanted, already
    oriented by the caller (for instance s_hat A* with s_hat = ``full.stack('s')``; NaN where a pair has none).
    ``drop_auc_flagged``: leave the AUC-flagged halves out; S is then the number of halves that remain.
    """
    full._need_classes()
    use = np.ones(halves.n_halves, dtype=bool)
    flagged = halves.table["auc_flag"].to_numpy(dtype=bool)
    if drop_auc_flagged:
        use &= ~flagged
    r = halves.r[use]
    est_s = full.theta_s_landmark if halves.theta_s_pairs == LANDMARK_PAIRS else full.stack("theta_s")
    m7 = hs.infer(full.stack("theta_p"), halves.theta_p[use], r, df, null=null_theta_p, alpha=alpha)
    m8 = hs.infer(est_s, halves.theta_s[use], r, df, null=null_theta_s, alpha=alpha)
    m9 = hs.infer(full.delta_half_monotone, halves.delta_half[use], r, df, null=null_delta_half, alpha=alpha)
    peak = halves.peak_lag[use]
    n_peak = np.isfinite(peak).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)           # a pair without a peak lag on any half
        low, high = (np.nanquantile(peak, PEAK_LAG_QUANTILES, axis=0) if peak.shape[0]
                     else np.full((2,) + peak.shape[1:], np.nan))
    status = halves.table["status"].to_numpy()
    names = dict(df) if isinstance(df, Mapping) else {hs.REFERENCES[0]: float(df)}
    return M7Result(method=METHOD_OF_KIND[halves.kind], kind=halves.kind,
                    label=hs.M7C_LABEL if halves.kind == "cell" else "", full=full, halves=halves, df=names,
                    theta_p=m7, theta_s=m8, delta_half=m9, peak_lag_low=low, peak_lag_high=high, peak_lag_n=n_peak,
                    n_halves=halves.n_halves, n_used=int(use.sum()), n_failed=int((status != OK).sum()),
                    n_auc_flagged=int(flagged.sum()),
                    n_state_flagged=int(halves.table["state_flag"].to_numpy(dtype=bool).sum()),
                    nulls={"null_theta_p": null_theta_p, "null_theta_s": null_theta_s,
                           "null_delta_half": null_delta_half},
                    alpha=float(alpha), dropped_auc_flagged=bool(drop_auc_flagged))


def m7_block(X, donor, ix, iy, full, halves: Sequence[Half], source, rng_for: RngFor | None = None, *,
             h: float = BANDWIDTH, adjust: bool = True, null_theta_p=None, null_theta_s=None, null_delta_half=None,
             state=None, states: Sequence[str] | None = None, state_min: int = HALF_STATE_MIN,
             theta_s_pairs: str = LANDMARK_PAIRS, alpha: float = hs.ALPHA) -> M7Result:
    """The half-sample block of one run: M7 (donor halves) or M7c (cell halves) for theta_P, M8 for theta_S and
    M9 for Delta_half, at every window (``leadlag.m7``, ``leadlag.theta_s``, ``leadlag.secondary_estimands``).

    ``full``: the :class:`RunStats` of the full data (its bandwidth, adjustment, windows, orientation and classes
    are used on every half), or the full-data :class:`Ordering`, from which they are computed here with ``h`` and
    ``adjust``.  ``halves``: the halves of one kind (:func:`donor_halves` or :func:`cell_halves`).  ``source``:
    the orderings of the halves (:class:`DPTOrderings`, :class:`OracleOrderings`, :class:`TwoGroupOrderings`,
    :class:`KeptOrderings`); ``rng_for(kind, half_id)``: the generator of a half (its root jitter, or its
    two-group order).  The values ``null_*`` are tested and their coverage is given (:func:`half_inference`);
    since they carry the full-data orientation, a caller that passes one computes ``full`` first.  The reference
    df come from the donors' cells with a finite full-data u.  The other arguments as
    :func:`half_statistics`.
    """
    if isinstance(full, Ordering):
        full = run_statistics(full, donor, X, ix, iy, h=h, adjust=adjust)
    stats = half_statistics(X, donor, ix, iy, full, halves, source, rng_for, state=state, states=states,
                            state_min=state_min, theta_s_pairs=theta_s_pairs)
    return half_inference(full, stats, reference_df(donor, full.u), null_theta_p=null_theta_p,
                          null_theta_s=null_theta_s, null_delta_half=null_delta_half, alpha=alpha)


# ----------------------------------------------------------------------------
# Design quantities of a run
# ----------------------------------------------------------------------------


def run_diagnostics(ordering, donor, lib=None, *, time=None, n_lineage: int | None = None) -> dict:
    """The design quantities of one run (``leadlag.diagnostics``, ``sim.leadlag_metrics``).

    ``ordering``: an :class:`Ordering` (or a vector u); ``donor`` (cells,): donor codes; ``lib`` (cells,): the
    library of the evaluated genes; ``time`` (cells,): the time of the gap statistic (the DPT of the ordering by
    default; a caller in the oracle mode passes tau).  ``n_lineage``: N_L of the lineage that a simulated dataset
    takes its inputs from; the per-tertile minimum of ``leadlag.donor_rule`` is then 20 n / N_L, not rounded,
    with n the cells the ordering was made on (None: the 20 cells of the key).

    Returns a dict: ``n_cells``, ``n_finite``, ``n_excluded``, ``n_nonfinite``, ``status``, ``auc``,
    ``auc_flag``, ``n_components``, ``components_flag`` (the run); ``n_donors``, ``d_kish`` and
    ``top_donor_share`` over the cells with a u; ``donor_table`` (``pseudotime.donor_table``: per donor the cells
    per tertile of u, ``meets_rule``, the decile coverage and the quantiles of u; donors named ``d<code>``);
    ``donor_rule`` (``pseudotime.donor_rule``: ``n_donors_meeting``, ``min_donors``, ``pass``, ``fallback``, with
    ``min_cells_per_tertile`` the minimum in use and ``min_cells_key`` the 20 of the key); ``cramers_v_donor``
    (donor x decile of u, no bias correction); ``spearman_lib_u``; ``gap`` and ``gap_flag``
    (``leadlag.gap_flag``; NaN and False without a time).
    """
    if not isinstance(ordering, Ordering):
        u = np.asarray(ordering, dtype=float)
        ordering = Ordering("", u, np.arange(u.size, dtype=np.int64))
    u, cells = ordering.u, ordering.cells
    d = _codes(donor)
    if d.shape != u.shape:
        raise ValueError("one donor code per cell")
    fin = np.isfinite(u)
    rule_key = int(common.PRESPECIFIED["leadlag"]["donor_rule"]["min_cells_per_tertile"])
    min_cells = rule_key if n_lineage is None else rule_key * cells.size / float(n_lineage)
    dtab = pt.donor_table(donor_names(d)[cells], u[cells], min_cells)
    rule = pt.donor_rule(dtab) | {"min_cells_per_tertile": min_cells, "min_cells_key": rule_key}
    counts = hs.donor_counts(d, fin) if fin.any() else np.zeros(0, dtype=np.int64)
    t = ordering.dpt if time is None else np.asarray(time, dtype=float)
    gap = pt.gap_statistic(t) if t is not None else float("nan")
    return {
        "n_cells": int(cells.size), "n_finite": int(fin.sum()), "n_excluded": ordering.n_excluded,
        "n_nonfinite": ordering.n_nonfinite, "status": ordering.status, "auc": ordering.auc,
        "auc_flag": ordering.auc_flag, "n_components": ordering.n_components,
        "components_flag": ordering.components_flag, "n_donors": int(counts.size),
        "d_kish": hs.kish_donors(counts) if counts.size else float("nan"),
        "top_donor_share": float(counts.max() / counts.sum()) if counts.size else float("nan"),
        "donor_table": dtab, "donor_rule": rule,
        "cramers_v_donor": pt.cramers_v(d[fin], pt._bins(u[fin], pt.N_DECILES)) if fin.any() else float("nan"),
        "spearman_lib_u": pt._spearman(lib, u) if lib is not None else float("nan"),
        "gap": gap, "gap_flag": bool(gap > pt.GAP_THRESHOLD),
    }
