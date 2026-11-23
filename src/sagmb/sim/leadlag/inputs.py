"""Pinned inputs of the C2 (lead-lag) simulation, the scalars derived from them and the table that holds the
scalars (``sim_leadlag_design_scalars.csv``).

One-gene and design quantities of the three lineages (B_plasma, mono_macro, AT2_AT1) only: no count matrix is
opened, no half-sample file and no plasmode file is read, and no statistic of two genes is read (the reference
pairs are a list of gene pairs, not a statistic).  :func:`build` is the only function that reads real files.

Keys followed:

* ``sim.leadlag_inputs``: per lineage, from the pseudotime-stage files ``cells.parquet``, ``gene_split.csv`` and
  ``gene_temporal.parquet``, the dataset-level gene table of the marginals stage, the committed tables
  ``design_lineages.csv`` and ``design_libraries.csv`` and the CollecTRI pairs of the inputs manifest: the lineage
  cells N_d of each donor; L_med and s_lib (the median and the standard deviation of log lib_decontx_nondom);
  the medians of detect_frac and of r2_t over the TFs and over the E2 targets that pass the screen; the u range
  of the gap window; the expected screen-pass shares of the mimic focal draws; the number J_L of evaluable E2
  pairs; and the values that the committed tables hold (N_L, D_L, D_Kish, n_O, rho_lib, the non-library
  fractions, the pseudo-state shares).  They are written, each with the files it comes from and their SHA-256,
  to the table of :func:`rows`;
* ``sim.leadlag_root``: q_root and q_term = the root- and terminal-state cell shares of the lineage;
* ``sim.leadlag_dgp``: the pool of (detect_frac, r2_t) of the lineage's E_extra genes, which the ordering genes
  copy; L_med, s_lib and n_O;
* ``sim.leadlag_mechanisms``: the screened TFs and the screened E2 targets with their (detect_frac, r2_t), from
  which the mimic focal sets are drawn, and the medians r_TF and r_tgt of the core and one-factor designs;
* ``sim.leadlag_mimic``: n = N_L / 4 rounded to hundreds, its largest-remainder allocation over the donors, the
  per-cell (donor, u, dpt, lib_decontx_nondom) that a mimic cell copies, the empirical quantile function of the
  full-data DPT scaled to [0, 1], and q_TF and q_tgt, the means over the screened TFs and over the screened E2
  targets of Phi((detect_frac - 0.10)/0.01) Phi((r2_t - 0.01)/0.003);
* ``sim.leadlag_m10``: the screened E2 pair list (TF, target), from which the graph of the M10 design is drawn;
* ``sim.leadlag_ofat``: rho_lib (item 8) and the non-library fractions of the root and the terminal state in
  the dataset's 10x 3' stratum (item 9);
* ``leadlag.pair_sets``, ``leadlag.evaluability_screen``: screened = detected in >= 10% of the lineage cells (by
  the integer rule of the pseudotime stage) with R2_t >= 0.01; E2 = the CollecTRI non-complex pairs with a listed
  TF, TF != target and both genes in the dataset's universe, whose two genes are screened.  E2 and the shares are
  built with the functions of ``sagmb.sim.design_thresholds.screen_pass_shares``, which gives q_TF, q_tgt and J_L;
* ``leadlag.gap_flag``: the gap window is the widest interval between two DPT order statistics whose open
  interior holds fewer than 0.5% of the cells with a finite DPT;
* ``sim.design_inputs``: the real files are opened through ``sagmb.data.pinning.pinned_path`` (one call per file
  and :func:`build`), the reference through the hash-checked loader.

The table (:func:`rows`, :func:`write`, :func:`read`) is long, one row per value, every column text: ``lineage``,
``quantity``, ``index`` (a donor, a state, 'lo' or 'hi', else empty), ``value`` (an integer as an integer, a float
in its shortest round-trip decimal), ``source``, ``sha256`` (several files joined by '; ') and ``derivation``.
It holds the scalars and the per-donor counts; the per-cell and per-gene arrays are read from the pinned files
by :func:`build` and are not in the table.  :func:`read` gives the scalars of the table (:class:`Scalars`);
:func:`build` and :func:`synthetic` give them with the arrays (:class:`Lineage`).

Readings, where the texts are silent: the lineage cells are the cells with a finite full-data DPT; donors are
coded 0..D-1 in the code-point order of their ids (TSP1, TSP10, TSP14, ..., TSP2, ...), which is also the order
of the remainder ties of the mimic allocation; L_med is the exponential of the median of log lib (the geometric
mean of the two middle libraries); s_lib has the divisor n - 1; the DPT is divided by its largest finite value;
the quantile function interpolates the sorted DPT linearly between the positions (k - 1/2)/n and is constant
beyond the first and the last; the u range of the gap window is the pair of quantile times of the two order
statistics that bound it (the first window at a tie), and a position is inside when it lies in the closed range;
the pools are in Ensembl-id order; the E_extra pool holds the E_extra genes with a finite R2_t; the values of the
committed tables are taken as the tables write them, not rounded to the three decimals that the keys print.
"""
from __future__ import annotations

import dataclasses
import math
import os
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Iterator, NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from sagmb import common
from sagmb.sim import intervals
from sagmb.sim.motifs.inputs import largest_remainder

LINEAGES = ("B_plasma", "mono_macro", "AT2_AT1")
STRATUM = "3p"                          # the 10x 3' stratum of design_libraries.csv (sim.leadlag_ofat, item 9)
MIMIC_DIVISOR = 4                       # n = N_L / 4 ...
MIMIC_RESOLUTION = 100                  # ... rounded to hundreds, half up (sim.leadlag_mimic)
FLAT_R2 = 0.01                          # an ordering gene with r_g < 0.01 is flat (sim.leadlag_dgp)
EXTRA_SET = "E_extra"                   # the evaluation genes that are not forced (leadlag.gene_split)
ORDERING_SET = "O"                      # the ordering genes of the gene split
TABLE_NAME = "sim_leadlag_design_scalars.csv"
COLUMNS = ("lineage", "quantity", "index", "value", "source", "sha256", "derivation")
ROLES = ("lineages", "libraries", "cells", "gene_temporal", "gene_split", "genes", "reference")
SOURCE_JOIN = "; "
CELL_COLUMNS = ["donor", "lib_decontx_nondom", "dpt", "u"]
TEMPORAL_COLUMNS = ["ensembl_id", "set", "is_tf", "n_nonzero", "n_cells", "detect_frac", "r2_t"]
SPLIT_COLUMNS = ["ensembl_id", "set"]
# the files of the pseudotime stage that are read, per lineage (never halves.parquet or plasmode.parquet)
LINEAGE_FILES = {"cells": "cells.parquet", "gene_temporal": "gene_temporal.parquet", "gene_split": "gene_split.csv"}

# quantity -> (the files it is derived from, its derivation); the order of the rows of a lineage
QUANTITIES = {
    "dataset": (("lineages",), "dataset of the lineage"),
    "N_L": (("lineages", "cells"), "lineage cells with a finite full-data DPT: the rows of cells.parquet with a "
                                   "finite dpt, equal to n_cells - n_lib_O_excluded - n_nonfinite"),
    "D_L": (("lineages", "cells"), "donors of the lineage cells, equal to n_donors"),
    "D_Kish": (("lineages",), "kish_donors: (sum N_d)^2 / sum N_d^2, as the table writes it"),
    "n_O": (("lineages", "gene_split"), "n_O, equal to the genes of set O of gene_split.csv"),
    "q_root": (("lineages",), "n_root_state / n_cells; index: the root state"),
    "q_term": (("lineages",), "cells of the terminal state (cells_by_state) / n_cells; index: the terminal state"),
    "gap": (("lineages",), "gap: the gap statistic of leadlag.gap_flag, as the table writes it"),
    "gap_flag": (("lineages",), "gap_flag: the statistic exceeds the threshold of leadlag.gap_flag"),
    "rho_lib": (("lineages",), "libsize_placebo_spearman"),
    "f_nonlib_root": (("lineages", "libraries"), "nonlibrary_fraction_median of the root state in the 10x 3' "
                                                 "stratum of the lineage's dataset; index: the state"),
    "f_nonlib_term": (("lineages", "libraries"), "nonlibrary_fraction_median of the terminal state in the 10x 3' "
                                                 "stratum of the lineage's dataset; index: the state"),
    "n_donors_rule": (("lineages",), "n_donors_rule: donors that meet leadlag.donor_rule"),
    "donor_rule_pass": (("lineages",), "donor_rule_pass"),
    "plasmode_spearman": (("lineages",), "plasmode_spearman"),
    "N_d": (("cells",), "lineage cells with a finite DPT of the donor; index: the donor, in the code-point order "
                        "of the ids (donor code 0, 1, ...)"),
    "L_med": (("cells",), "exp(median of log lib_decontx_nondom) over the cells with a finite DPT (the geometric "
                          "mean of the two middle libraries)"),
    "s_lib": (("cells",), "standard deviation (divisor n - 1) of log lib_decontx_nondom over the cells with a "
                          "finite DPT"),
    "dpt_max": (("cells",), "largest finite DPT; the DPT of the quantile function and of the gap window is "
                            "divided by it"),
    "gap_dpt": (("cells",), "scaled DPT of the two order statistics that bound the gap window of leadlag.gap_flag "
                            "(the widest interval whose open interior holds fewer than window_cell_frac of the "
                            "cells; the first one at a tie); index: lo, hi"),
    "gap_u": (("cells",), "u range of the gap window: the quantile times u of the two order statistics that bound "
                          "it; index: lo, hi; a position is inside when lo <= u <= hi"),
    "n_mimic": (("cells",), f"cells of the lineage's mimic design: N_L / {MIMIC_DIVISOR} rounded to a multiple of "
                            f"{MIMIC_RESOLUTION}, half up"),
    "n_mimic_d": (("cells",), "cells of the donor in the mimic design: n_mimic N_d / N_L by largest remainder, "
                              "ties in the code-point order of the donor ids; index: the donor"),
    "n_E_extra": (("gene_temporal",), "E_extra genes with a finite r2_t: the pool whose (detect_frac, r2_t) the "
                                      "ordering genes copy"),
    "n_E_extra_flat": (("gene_temporal",), f"genes of that pool with r2_t < {FLAT_R2} (flat ordering genes)"),
    "n_screened_tfs": (("gene_temporal",), "TFs that pass leadlag.evaluability_screen: detected in >= 10% of the "
                                           "lineage cells (n_nonzero against n_cells, in integers) and r2_t >= "
                                           "0.01"),
    "n_e2_targets": (("gene_temporal", "genes", "reference"), "distinct targets of the E2 pairs"),
    "J_L": (("gene_temporal", "genes", "reference"),
            "E2 pairs: CollecTRI non-complex pairs mapped to genes (symbol, else feature name; TF != target) with "
            "the TF a listed TF, both genes in the dataset's universe and both genes screened"),
    "median_detect_tf": (("gene_temporal",), "median detect_frac of the screened TFs"),
    "median_r2_tf": (("gene_temporal",), "median r2_t of the screened TFs (r_TF)"),
    "median_detect_tgt": (("gene_temporal", "genes", "reference"), "median detect_frac of the E2 targets"),
    "median_r2_tgt": (("gene_temporal", "genes", "reference"), "median r2_t of the E2 targets (r_tgt)"),
    "q_tf": (("gene_temporal",), "mean over the screened TFs of Phi((detect_frac - 0.10)/0.01) "
                                 "Phi((r2_t - 0.01)/0.003)"),
    "q_tgt": (("gene_temporal", "genes", "reference"), "mean over the E2 targets of Phi((detect_frac - 0.10)/0.01) "
                                                       "Phi((r2_t - 0.01)/0.003)"),
    "q_pass": (("gene_temporal", "genes", "reference"), "q_tf x q_tgt, the expected screen-pass share of a mimic "
                                                        "focal pair"),
}


# ----------------------------------------------------------------------------
# The inputs
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Scalars:
    """The design scalars of one lineage: what ``sim_leadlag_design_scalars.csv`` holds.

    From the committed design tables (S1 values): ``N_L`` lineage cells with a finite full-data DPT, ``D_L``
    donors, ``D_kish`` (Kish effective number of donors), ``n_O`` ordering genes, ``q_root`` and ``q_term`` (the
    cell shares of ``root_state`` and ``terminal_state``), ``gap`` and ``gap_flag`` (leadlag.gap_flag), ``rho_lib``
    (libsize_placebo_spearman), ``f_nonlib_root`` and ``f_nonlib_term`` (the median non-library fractions of the
    two states, 10x 3'), ``n_donors_rule`` and ``donor_rule_pass`` (leadlag.donor_rule), ``plasmode_spearman``.
    From the lineage cells: ``donors`` (ids in code-point order; the position is the donor code) and ``N_d``
    (int, ``(D_L,)``); ``L_med`` and ``s_lib``; ``dpt_max``; ``gap_dpt`` and ``gap_u`` ((lo, hi) of the gap window
    in scaled DPT and in u).  From the gene tables and the reference: ``n_extra`` genes of the E_extra pool,
    ``n_extra_flat`` of them with r2_t < 0.01; ``n_tf`` screened TFs, ``n_target`` screened E2 targets, ``J_L`` E2
    pairs; the medians of detect_frac and r2_t over the screened TFs and over the E2 targets; ``q_tf`` and
    ``q_tgt``.  ``sources``: (role, listed path, SHA-256) of each file read, roles ``ROLES``.
    """
    lineage: str
    dataset: str
    root_state: str
    terminal_state: str
    N_L: int
    D_L: int
    D_kish: float
    n_O: int
    q_root: float
    q_term: float
    gap: float
    gap_flag: bool
    rho_lib: float
    f_nonlib_root: float
    f_nonlib_term: float
    n_donors_rule: int
    donor_rule_pass: bool
    plasmode_spearman: float
    donors: tuple[str, ...]
    N_d: np.ndarray
    L_med: float
    s_lib: float
    dpt_max: float
    gap_dpt: tuple[float, float]
    gap_u: tuple[float, float]
    n_extra: int
    n_extra_flat: int
    n_tf: int
    n_target: int
    J_L: int
    med_detect_tf: float
    med_r2_tf: float
    med_detect_tgt: float
    med_r2_tgt: float
    q_tf: float
    q_tgt: float
    sources: tuple[tuple[str, str, str], ...]

    _INT = ("N_L", "D_L", "n_O", "n_donors_rule", "n_extra", "n_extra_flat", "n_tf", "n_target", "J_L")
    _FLOAT = ("D_kish", "q_root", "q_term", "gap", "rho_lib", "f_nonlib_root", "f_nonlib_term",
              "plasmode_spearman", "L_med", "s_lib", "dpt_max", "med_detect_tf", "med_r2_tf", "med_detect_tgt",
              "med_r2_tgt", "q_tf", "q_tgt")

    def __post_init__(self):
        for name in ("lineage", "dataset", "root_state", "terminal_state"):
            object.__setattr__(self, name, str(getattr(self, name)))
        for name in self._INT:
            object.__setattr__(self, name, int(getattr(self, name)))
        for name in self._FLOAT:
            object.__setattr__(self, name, float(getattr(self, name)))
        for name in ("gap_flag", "donor_rule_pass"):
            object.__setattr__(self, name, bool(getattr(self, name)))
        for name in ("gap_dpt", "gap_u"):
            lo, hi = getattr(self, name)
            object.__setattr__(self, name, (float(lo), float(hi)))
        object.__setattr__(self, "donors", tuple(str(d) for d in self.donors))
        n_d = np.array(self.N_d, dtype=np.int64)
        n_d.setflags(write=False)
        object.__setattr__(self, "N_d", n_d)
        object.__setattr__(self, "sources", tuple((str(r), str(p), str(h)) for r, p, h in self.sources))
        if (n_d.shape != (self.D_L,) or len(self.donors) != self.D_L or int(n_d.sum()) != self.N_L
                or list(self.donors) != sorted(set(self.donors)) or (n_d < 1).any()
                or tuple(r for r, _, _ in self.sources) != ROLES):
            raise ValueError(f"{self.lineage}: the fields of the design scalars do not fit each other")

    @property
    def log_L_med(self) -> float:
        """log L_med, the median of the log library."""
        return math.log(self.L_med)

    @property
    def r_tf(self) -> float:
        """r_TF of sim.leadlag_mechanisms: the median R2_t of the screened TFs."""
        return self.med_r2_tf

    @property
    def r_tgt(self) -> float:
        """r_tgt of sim.leadlag_mechanisms: the median R2_t of the screened E2 targets."""
        return self.med_r2_tgt

    @property
    def q_pass(self) -> float:
        """q_TF q_tgt: the expected screen-pass share of a mimic focal pair (sim.leadlag_mimic)."""
        return self.q_tf * self.q_tgt

    @property
    def n_mimic(self) -> int:
        """Cells of the lineage's mimic design, round(N_L / 4, -2) (:func:`mimic_cells`)."""
        return mimic_cells(self.N_L)

    def allocation(self, n: int) -> np.ndarray:
        """Cells per donor of a design of ``n`` cells, int ``(D_L,)``: n N_d / N_L by largest remainder, ties in
        the order of the donor codes.  ``allocation(n_mimic)`` is the mimic design, ``allocation(N_L)`` is N_d."""
        return largest_remainder(self.N_d.tolist(), int(n))

    def in_gap(self, u) -> np.ndarray:
        """True where ``u`` lies in the closed u range of the gap window."""
        u = np.asarray(u, dtype=float)
        return (u >= self.gap_u[0]) & (u <= self.gap_u[1])

    def scalars(self) -> "Scalars":
        """The scalars alone (the object that :func:`read` gives)."""
        return Scalars(**{f.name: getattr(self, f.name) for f in dataclasses.fields(Scalars)})

    def equals(self, other: "Scalars") -> bool:
        """True when the two objects have the same type and every field is the same, floats bit for bit."""
        if type(self) is not type(other):
            return False
        for f in dataclasses.fields(self):
            a, b = getattr(self, f.name), getattr(other, f.name)
            same = (a.dtype == b.dtype and np.array_equal(a, b)) if isinstance(a, np.ndarray) else a == b
            if not same:
                return False
        return True


@dataclass(frozen=True, eq=False)
class Lineage(Scalars):
    """The inputs of one lineage: the scalars and the arrays (read-only) that the generator draws from.

    Cells, ``(N_L,)`` each, the cells with a finite DPT in the row order of cells.parquet: ``cell_donor`` (int
    donor code), ``cell_u`` (quantile time), ``cell_dpt`` (DPT / ``dpt_max``), ``cell_lib`` (lib_decontx_nondom);
    ``dpt_sorted``: ``cell_dpt`` in increasing order (:meth:`dpt_quantile`).
    Gene pools, each in Ensembl-id order with (detect_frac, r2_t): ``extra_*`` ``(n_extra,)`` the E_extra genes
    with a finite r2_t; ``tf_*`` ``(n_tf,)`` the screened TFs; ``target_*`` ``(n_target,)`` the screened E2
    targets.  A gene that is a screened TF and an E2 target is in both pools.
    E2 pairs, ``(J_L,)`` each, sorted by TF id, then target id: ``e2_tf`` (position in the TF pool) and
    ``e2_target`` (position in the target pool).
    """
    cell_donor: np.ndarray
    cell_u: np.ndarray
    cell_dpt: np.ndarray
    cell_lib: np.ndarray
    dpt_sorted: np.ndarray
    extra_ids: tuple[str, ...]
    extra_detect: np.ndarray
    extra_r2: np.ndarray
    tf_ids: tuple[str, ...]
    tf_detect: np.ndarray
    tf_r2: np.ndarray
    target_ids: tuple[str, ...]
    target_detect: np.ndarray
    target_r2: np.ndarray
    e2_tf: np.ndarray
    e2_target: np.ndarray

    def __post_init__(self):
        super().__post_init__()
        for name, dtype in (("cell_donor", np.int64), ("cell_u", np.float64), ("cell_dpt", np.float64),
                            ("cell_lib", np.float64), ("dpt_sorted", np.float64), ("extra_detect", np.float64),
                            ("extra_r2", np.float64), ("tf_detect", np.float64), ("tf_r2", np.float64),
                            ("target_detect", np.float64), ("target_r2", np.float64), ("e2_tf", np.int64),
                            ("e2_target", np.int64)):
            a = np.array(getattr(self, name), dtype=dtype)
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        for name in ("extra_ids", "tf_ids", "target_ids"):
            object.__setattr__(self, name, tuple(str(x) for x in getattr(self, name)))
        shapes = {"cell_donor": self.N_L, "cell_u": self.N_L, "cell_dpt": self.N_L, "cell_lib": self.N_L,
                  "dpt_sorted": self.N_L, "extra_detect": self.n_extra, "extra_r2": self.n_extra,
                  "tf_detect": self.n_tf, "tf_r2": self.n_tf, "target_detect": self.n_target,
                  "target_r2": self.n_target, "e2_tf": self.J_L, "e2_target": self.J_L}
        if (any(getattr(self, k).shape != (n,) for k, n in shapes.items())
                or (len(self.extra_ids), len(self.tf_ids), len(self.target_ids))
                != (self.n_extra, self.n_tf, self.n_target)
                or not np.array_equal(np.bincount(self.cell_donor, minlength=self.D_L), self.N_d)
                or (self.J_L and (self.e2_tf.min() < 0 or self.e2_tf.max() >= self.n_tf
                                  or self.e2_target.min() < 0 or self.e2_target.max() >= self.n_target))):
            raise ValueError(f"{self.lineage}: the arrays of the inputs do not fit the design scalars")

    def dpt_quantile(self, p) -> np.ndarray:
        """The empirical quantile function of the scaled full-data DPT at ``p`` (:func:`quantile_function`): the
        latent time tau of a mimic cell at its u* (sim.leadlag_mimic)."""
        return quantile_function(self.dpt_sorted, p)

    def donor_cells(self, code: int) -> np.ndarray:
        """Positions (increasing) of the cells of the donor with this code in the cell arrays."""
        return np.flatnonzero(self.cell_donor == int(code))


@dataclass(frozen=True, eq=False)
class Inputs:
    """The inputs of the C2 simulation: one :class:`Lineage` (or, read from the table, one :class:`Scalars`) per
    lineage; ``inputs['B_plasma']`` gives a lineage."""
    lineages: tuple[Scalars, ...]

    def __post_init__(self):
        object.__setattr__(self, "lineages", tuple(self.lineages))
        if len(set(self.names)) != len(self.lineages):
            raise ValueError("a lineage occurs twice")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(s.lineage for s in self.lineages)

    def __getitem__(self, lineage: str) -> "Lineage | Scalars":
        for s in self.lineages:
            if s.lineage == lineage:
                return s
        raise KeyError(f"no inputs of the lineage {lineage!r} (held: {', '.join(self.names)})")

    def __iter__(self) -> Iterator[Scalars]:
        return iter(self.lineages)

    def __len__(self) -> int:
        return len(self.lineages)

    def scalars(self) -> "Inputs":
        """The same lineages with the scalars alone."""
        return Inputs(tuple(s.scalars() for s in self.lineages))

    def equals(self, other: "Inputs") -> bool:
        return len(self) == len(other) and all(a.equals(b) for a, b in zip(self.lineages, other.lineages))


# ----------------------------------------------------------------------------
# Cells: mimic size, libraries, quantile function, gap window
# ----------------------------------------------------------------------------


def mimic_cells(N_L: int) -> int:
    """n of a mimic design: N_L / 4 rounded to a multiple of 100, half up (sim.leadlag_mimic: 7,900 for N_L =
    31,779 and 4,700 for N_L = 18,641)."""
    return int(intervals.round_half_up(Fraction(int(N_L), MIMIC_DIVISOR), MIMIC_RESOLUTION))


def library_scalars(lib) -> tuple[float, float]:
    """(L_med, s_lib) of sim.leadlag_inputs: L_med = the exponential of the median of log lib, computed as the
    geometric mean of the two middle libraries (the middle one for an odd number of cells); s_lib = the standard
    deviation of log lib with the divisor n - 1.  Sums are correctly rounded (``math.fsum``)."""
    lib = np.asarray(lib, dtype=float)
    n = lib.size
    if n < 2 or not (np.isfinite(lib).all() and (lib > 0).all()):
        raise ValueError("L_med and s_lib need at least two cells with a positive library")
    s = np.sort(lib)
    l_med = math.sqrt(float(s[(n - 1) // 2]) * float(s[n // 2]))
    logs = [math.log(x) for x in lib.tolist()]
    mean = math.fsum(logs) / n
    return l_med, math.sqrt(math.fsum((x - mean) ** 2 for x in logs) / (n - 1))


def quantile_function(sorted_values, p) -> np.ndarray:
    """The empirical quantile function of ``sorted_values`` (n values in increasing order) at ``p``: the linear
    interpolation of the values at the positions (k - 1/2)/n, k = 1..n, constant below the first and above the
    last position.  At the quantile time u = (midrank - 1/2)/n of a cell it returns the cell's own value (tied
    cells share their u, which lies between positions that hold their common value)."""
    v = np.asarray(sorted_values, dtype=float)
    if v.ndim != 1 or v.size < 1:
        raise ValueError("the quantile function needs a one-dimensional array of values")
    return np.interp(np.asarray(p, dtype=float), (np.arange(v.size) + 0.5) / v.size, v)


class GapWindow(NamedTuple):
    """The gap window of a set of times: the gap statistic, and the positions (in the array given) of the two
    cells that bound it."""
    statistic: float
    lo: int
    hi: int


def gap_cell_frac() -> Fraction:
    """window_cell_frac of leadlag.gap_flag as an exact fraction (1/200)."""
    return Fraction(str(common.PRESPECIFIED["leadlag"]["gap_flag"]["window_cell_frac"]))


def gap_window(t, frac: float | str | Fraction | None = None) -> GapWindow:
    """The gap window of leadlag.gap_flag over the times ``t`` (all finite): with m = ceil(frac n) - 1, the
    largest number of cells below frac n, the widest interval (t_(i), t_(i+m+1)) between two order statistics,
    whose open interior holds m cells; the first one at a tie.  ``statistic`` = its width over the range of t (the
    value that ``pseudotime.gap_statistic`` gives); ``lo`` and ``hi`` are the positions in ``t`` of the two
    bounding cells (among cells of equal time, the order of ``t`` decides, and their time and quantile time are
    the same)."""
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all():
        raise ValueError("the gap window needs a one-dimensional array of finite times")
    order = np.argsort(t, kind="stable")
    s = t[order]
    n = s.size
    if n < 2 or s[-1] == s[0]:
        raise ValueError("the gap window needs two distinct times")
    f = gap_cell_frac() if frac is None else Fraction(str(frac))
    step = min(max(math.ceil(f * n) - 1, 0) + 1, n - 1)
    i = int(np.argmax(s[step:] - s[:-step]))
    return GapWindow(float((s[i + step] - s[i]) / (s[-1] - s[0])), int(order[i]), int(order[i + step]))


def cell_values(cells: pd.DataFrame) -> dict:
    """The quantities of the lineage cells table (columns donor, lib_decontx_nondom, dpt, u), over the cells with
    a finite dpt, in the row order of the table: ``donors`` (code-point order) and ``N_d``; the per-cell arrays
    ``cell_donor`` (code), ``cell_u``, ``cell_dpt`` (dpt / ``dpt_max``), ``cell_lib`` and ``dpt_sorted``; ``L_med``
    and ``s_lib`` (:func:`library_scalars`); ``gap_statistic``, ``gap_dpt`` and ``gap_u`` (:func:`gap_window`)."""
    dpt = cells["dpt"].to_numpy(dtype=float)
    keep = np.isfinite(dpt)
    names = cells["donor"].astype(str).to_numpy()[keep]
    u = cells["u"].to_numpy(dtype=float)[keep]
    lib = cells["lib_decontx_nondom"].to_numpy(dtype=float)[keep]
    dpt = dpt[keep]
    if not len(dpt) or not (np.isfinite(u).all() and (u > 0).all() and (u < 1).all()):
        raise ValueError("the lineage cells need a finite DPT in at least one cell and a u in (0, 1) wherever the "
                         "DPT is finite")
    dpt_max = float(dpt.max())
    if not (dpt_max > 0 and dpt.min() >= 0):
        raise ValueError("the DPT of the lineage cells is not in [0, max] with a positive max")
    donors = tuple(sorted(set(names.tolist())))
    code = {d: k for k, d in enumerate(donors)}
    cell_donor = np.fromiter((code[d] for d in names.tolist()), dtype=np.int64, count=len(names))
    scaled = dpt / dpt_max
    win = gap_window(scaled)
    l_med, s_lib = library_scalars(lib)
    return {"donors": donors, "N_d": np.bincount(cell_donor, minlength=len(donors)), "cell_donor": cell_donor,
            "cell_u": u, "cell_dpt": scaled, "cell_lib": lib, "dpt_sorted": np.sort(scaled), "L_med": l_med,
            "s_lib": s_lib, "dpt_max": dpt_max, "gap_statistic": win.statistic,
            "gap_dpt": (float(scaled[win.lo]), float(scaled[win.hi])), "gap_u": (float(u[win.lo]), float(u[win.hi]))}


# ----------------------------------------------------------------------------
# The committed design tables
# ----------------------------------------------------------------------------


def _flag(x) -> np.ndarray:
    """A true/false column of a stored table as a boolean array (True only for True or the text 'True')."""
    s = pd.Series(x)
    if s.dtype == bool:
        return s.to_numpy()
    return s.astype(str).str.strip().str.lower().eq("true").to_numpy()


def design_values(lineages_table: pd.DataFrame, libraries: pd.DataFrame, lineage: str) -> dict:
    """The values of one lineage that the committed design tables hold (the S1 values that the sim keys quote).

    From the lineage's row of design_lineages.csv: ``dataset``; ``N_L`` = n_cells - n_lib_O_excluded -
    n_nonfinite; ``D_L`` = n_donors; ``D_kish`` = kish_donors; ``n_O``; ``root_state`` and ``terminal_state`` with
    ``q_root`` = n_root_state / n_cells and ``q_term`` = the terminal state's cells (cells_by_state) / n_cells;
    ``gap`` and ``gap_flag``; ``rho_lib`` = libsize_placebo_spearman; ``n_donors_rule`` and ``donor_rule_pass``;
    ``plasmode_spearman``.  From design_libraries.csv: ``f_nonlib_root`` and ``f_nonlib_term``, the
    nonlibrary_fraction_median of the two states in the 10x 3' stratum of the dataset.
    """
    hit = lineages_table[lineages_table["lineage"].astype(str) == lineage]
    if len(hit) != 1:
        raise ValueError(f"design_lineages.csv: {len(hit)} rows of the lineage {lineage!r} (one expected)")
    r = hit.iloc[0]
    dataset, root, term = str(r["dataset"]), str(r["root_state"]), str(r["terminal_state"])
    n_cells = int(r["n_cells"])
    by_state = dict(item.rsplit("=", 1) for item in str(r["cells_by_state"]).split(";"))
    lib = libraries[(libraries["dataset"].astype(str) == dataset).to_numpy()
                    & (libraries["stratum"].astype(str) == STRATUM).to_numpy()]
    fractions = {}
    for state in (root, term):
        row = lib[lib["state"].astype(str) == state]
        if len(row) != 1:
            raise ValueError(f"design_libraries.csv: {len(row)} rows of {dataset}, {STRATUM}, {state!r} (one expected)")
        fractions[state] = float(row["nonlibrary_fraction_median"].iloc[0])
    return {"dataset": dataset, "root_state": root, "terminal_state": term,
            "N_L": n_cells - int(r["n_lib_O_excluded"]) - int(r["n_nonfinite"]), "D_L": int(r["n_donors"]),
            "D_kish": float(r["kish_donors"]), "n_O": int(r["n_O"]),
            "q_root": int(r["n_root_state"]) / n_cells, "q_term": int(by_state[term]) / n_cells,
            "gap": float(r["gap"]), "gap_flag": bool(_flag([r["gap_flag"]])[0]),
            "rho_lib": float(r["libsize_placebo_spearman"]),
            "f_nonlib_root": fractions[root], "f_nonlib_term": fractions[term],
            "n_donors_rule": int(r["n_donors_rule"]), "donor_rule_pass": bool(_flag([r["donor_rule_pass"]])[0]),
            "plasmode_spearman": float(r["plasmode_spearman"])}


# ----------------------------------------------------------------------------
# Gene pools and E2 (one-gene columns and the reference pair list)
# ----------------------------------------------------------------------------


def universe_column() -> str:
    """The column of the dataset-level gene table that flags the universe U at shared.universe_detection."""
    from sagmb.data import marginals                # lazy: only the pools need the marginals module
    return f"in_U_{marginals.tlabel(marginals.thresholds()[0])}"


def gene_pools(gene_temporal: pd.DataFrame, dataset_genes: pd.DataFrame, ref_pairs: pd.DataFrame) -> dict:
    """The gene pools of one lineage, its E2 pairs and its screen-pass shares.

    ``gene_temporal``: one row per evaluation gene (ensembl_id, set, is_tf, n_nonzero, n_cells, detect_frac,
    r2_t); ``dataset_genes``: the genes of the lineage's dataset in column order (col, ensembl_id, symbol,
    feature_name, is_tf, the universe column); ``ref_pairs``: the reference symbol pairs (tf_symbol,
    target_symbol).  Screened = detected in >= 10% of the lineage cells, from the integers n_nonzero and n_cells
    (``marginals.lineage_detected``), with r2_t >= 0.01 (a missing r2_t is not screened).  E2 = the reference
    pairs mapped to genes (``marginals.map_reference_pairs``) with the TF a listed TF, both genes in U and both
    genes screened: the construction of ``design_thresholds.screen_pass_shares``, whose q_tf and q_tgt are
    returned as ``q_tf`` and ``q_tgt`` and whose counts the lists built here must equal.

    Returns, each pool in Ensembl-id order: ``extra_ids``, ``extra_detect``, ``extra_r2`` (the E_extra genes with
    a finite r2_t); ``tf_ids``, ``tf_detect``, ``tf_r2`` (the screened TFs); ``target_ids``, ``target_detect``,
    ``target_r2`` (the distinct targets of E2); ``e2_tf`` and ``e2_target`` (positions in the two pools of each E2
    pair, pairs sorted by TF id, then target id); the four medians ``med_detect_tf``, ``med_r2_tf``,
    ``med_detect_tgt``, ``med_r2_tgt``; ``q_tf``, ``q_tgt``; ``shares`` (the whole record of screen_pass_shares).
    """
    from sagmb.data import marginals                # lazy: these modules are large and read PRESPECIFIED texts
    from sagmb.leadlag import pseudotime as ptime
    from sagmb.sim import design_thresholds
    shares = design_thresholds.screen_pass_shares(gene_temporal, dataset_genes, ref_pairs)
    raw_ids = gene_temporal["ensembl_id"].astype(str).tolist()
    gt = gene_temporal.iloc[sorted(range(len(raw_ids)), key=raw_ids.__getitem__)].reset_index(drop=True)
    ids = gt["ensembl_id"].astype(str)
    names = ids.to_numpy()
    detect, r2 = gt["detect_frac"].to_numpy(dtype=float), gt["r2_t"].to_numpy(dtype=float)
    screened = marginals.lineage_detected(gt, ids, ptime.SCREEN_DETECTION) & (r2 >= ptime.SCREEN_R2)
    extra = (gt["set"].astype(str) == EXTRA_SET).to_numpy() & np.isfinite(r2)
    tf = _flag(gt["is_tf"]) & screened

    dg = dataset_genes.reset_index(drop=True)
    a, b, _ = marginals.map_reference_pairs(ref_pairs, dg)
    in_u = _flag(dg[universe_column()])
    dg_ids = dg["ensembl_id"].astype(str).to_numpy()
    screened_ids = set(names[screened].tolist())
    screened_dg = np.fromiter((x in screened_ids for x in dg_ids.tolist()), dtype=bool, count=len(dg_ids))
    e2 = _flag(dg["is_tf"])[a] & in_u[a] & in_u[b] & screened_dg[a] & screened_dg[b]
    pairs = sorted(zip(dg_ids[a[e2]].tolist(), dg_ids[b[e2]].tolist()))
    target_ids = sorted({y for _, y in pairs})
    tf_pos = {g: k for k, g in enumerate(names[tf].tolist())}
    target_pos = {g: k for k, g in enumerate(target_ids)}
    if any(x not in tf_pos for x, _ in pairs):
        raise ValueError("the TF of an E2 pair is not a screened TF of the gene table of the lineage")
    target = np.fromiter((x in target_pos for x in names.tolist()), dtype=bool, count=len(names))
    if (int(tf.sum()), len(target_ids), len(pairs)) != (shares["n_screened_tfs"], shares["n_e2_targets"],
                                                         shares["n_e2_pairs"]):
        raise ValueError("the screened TFs, E2 targets or E2 pairs differ from those of screen_pass_shares")
    return {"extra_ids": tuple(names[extra].tolist()), "extra_detect": detect[extra], "extra_r2": r2[extra],
            "tf_ids": tuple(names[tf].tolist()), "tf_detect": detect[tf], "tf_r2": r2[tf],
            "target_ids": tuple(target_ids), "target_detect": detect[target], "target_r2": r2[target],
            "e2_tf": np.array([tf_pos[x] for x, _ in pairs], dtype=np.int64),
            "e2_target": np.array([target_pos[y] for _, y in pairs], dtype=np.int64),
            "med_detect_tf": float(np.median(detect[tf])), "med_r2_tf": float(np.median(r2[tf])),
            "med_detect_tgt": float(np.median(detect[target])), "med_r2_tgt": float(np.median(r2[target])),
            "q_tf": float(shares["q_tf"]), "q_tgt": float(shares["q_tgt"]), "shares": shares}


# ----------------------------------------------------------------------------
# One lineage from its tables; build from the real files
# ----------------------------------------------------------------------------


def lineage_inputs(lineage: str, lineages_table: pd.DataFrame, libraries: pd.DataFrame, cells: pd.DataFrame,
                   gene_temporal: pd.DataFrame, gene_split: pd.DataFrame, dataset_genes: pd.DataFrame,
                   ref_pairs: pd.DataFrame, sources: tuple) -> Lineage:
    """The inputs of one lineage from its tables (:func:`design_values`, :func:`cell_values`,
    :func:`gene_pools`).  The cells table and the gene split must be those of the design table: the cells with a
    finite DPT and their donors number N_L and D_L, and the gene split has n_O genes of set O."""
    dv = design_values(lineages_table, libraries, lineage)
    cv = cell_values(cells)
    gp = gene_pools(gene_temporal, dataset_genes, ref_pairs)
    n_ordering = int((gene_split["set"].astype(str) == ORDERING_SET).sum())
    found = (len(cv["cell_u"]), len(cv["donors"]), n_ordering)
    if found != (dv["N_L"], dv["D_L"], dv["n_O"]):
        raise ValueError(f"{lineage}: the cells and the gene split give (N_L, D_L, n_O) = {found}, "
                         f"design_lineages.csv states {(dv['N_L'], dv['D_L'], dv['n_O'])}")
    return Lineage(
        lineage=lineage, **dv,
        **{k: cv[k] for k in ("donors", "N_d", "L_med", "s_lib", "dpt_max", "gap_dpt", "gap_u", "cell_donor",
                              "cell_u", "cell_dpt", "cell_lib", "dpt_sorted")},
        n_extra=len(gp["extra_ids"]), n_extra_flat=int((gp["extra_r2"] < FLAT_R2).sum()),
        n_tf=len(gp["tf_ids"]), n_target=len(gp["target_ids"]), J_L=len(gp["e2_tf"]),
        **{k: gp[k] for k in ("med_detect_tf", "med_r2_tf", "med_detect_tgt", "med_r2_tgt", "q_tf", "q_tgt",
                              "extra_ids", "extra_detect", "extra_r2", "tf_ids", "tf_detect", "tf_r2",
                              "target_ids", "target_detect", "target_r2", "e2_tf", "e2_target")},
        sources=sources)


@dataclass(frozen=True)
class Sources:
    """Where the real files are: the folder of the design tables, the output folder that holds
    ``pseudotime/<lineage>/`` and ``marginals/<dataset>/``, and (tests) reference pairs that replace the pinned
    reference table.  ``pinned``: the files are opened through ``pinning.pinned_path``."""
    tables: Path
    out: Path
    reference: pd.DataFrame | None = None
    pinned: bool = True


def sources(tables: Path | None = None, out: Path | None = None, reference: pd.DataFrame | None = None) -> Sources:
    """The default locations (``common.TABLES``, ``common.OUT``, the pinned reference), each replaceable; the
    files of a replaced location are read as they are, without the pinned-input reader."""
    return Sources(tables=Path(tables) if tables is not None else common.TABLES,
                   out=Path(out) if out is not None else common.OUT,
                   reference=reference, pinned=tables is None and out is None)


def lineage_dataset(lineage: str) -> str:
    """The dataset of a lineage (leadlag.lineages)."""
    return str(common.PRESPECIFIED["leadlag"]["lineages"][lineage]["dataset"])


def _file(src: Sources, role: str, lineage: str, opened: dict) -> tuple[Path, tuple[str, str, str]]:
    """The file of a role and its record (role, listed path, SHA-256 of its bytes); a file is opened through the
    pinned-input reader once per build (``opened``: listed path -> (path, SHA-256))."""
    if role in ("lineages", "libraries"):
        name = f"design_{role}.csv"
        path, listed = src.tables / name, f"{{TABLES}}/{name}"
    elif role == "genes":
        dataset = lineage_dataset(lineage)
        path = src.out / "marginals" / dataset / "dataset_genes.parquet"
        listed = f"{{OUT}}/marginals/{dataset}/dataset_genes.parquet"
    else:
        name = LINEAGE_FILES[role]
        path, listed = src.out / "pseudotime" / lineage / name, f"{{OUT}}/pseudotime/{lineage}/{name}"
    if listed not in opened:
        if src.pinned:
            from sagmb.data import pinning          # lazy: the simulator reads the arrays, not the pin table
            path = pinning.pinned_path(path)
        opened[listed] = (path, common.sha256_file(path))
    path, sha = opened[listed]
    return path, (role, listed, sha)


def _reference(src: Sources) -> tuple[pd.DataFrame, tuple[str, str, str]]:
    """The reference pairs and their record: the table that the inputs manifest pins by its SHA-256 (read by the
    hash-checked loader), or the pairs supplied with the sources."""
    if src.reference is not None:
        return src.reference, ("reference", "supplied reference pairs", "")
    from sagmb.data import inputs as reference_inputs
    from sagmb.data import marginals
    pairs = marginals.reference_pairs()             # inputs.load_collectri: refuses a file whose hash differs
    entry = reference_inputs.read_manifest()["references"]["collectri"]
    return pairs, ("reference", f"{{INPUTS}}/{entry['file']}", str(entry["sha256"]))


def build(src: Sources | None = None, lineages: tuple[str, ...] = LINEAGES) -> Inputs:
    """The inputs of ``lineages`` from the pinned files: design_lineages.csv, design_libraries.csv, the lineage's
    cells.parquet, gene_temporal.parquet and gene_split.csv, the dataset-level gene table of its dataset and the
    reference pairs.  No half-sample file, no plasmode file and no count file is opened."""
    src = src or sources()
    opened: dict = {}
    frames: dict = {}

    def table(role: str, lineage: str, reader) -> tuple[pd.DataFrame, tuple[str, str, str]]:
        path, record = _file(src, role, lineage, opened)
        if record[1] not in frames:
            frames[record[1]] = reader(path)
        return frames[record[1]], record

    reference, reference_record = _reference(src)
    out = []
    for lineage in lineages:
        records = {"reference": reference_record}
        lin, records["lineages"] = table("lineages", lineage, pd.read_csv)
        lib, records["libraries"] = table("libraries", lineage, pd.read_csv)
        cells, records["cells"] = table("cells", lineage, lambda p: pd.read_parquet(p, columns=CELL_COLUMNS))
        gt, records["gene_temporal"] = table("gene_temporal", lineage,
                                             lambda p: pd.read_parquet(p, columns=TEMPORAL_COLUMNS))
        gs, records["gene_split"] = table("gene_split", lineage, lambda p: pd.read_csv(p, usecols=SPLIT_COLUMNS))
        dg, records["genes"] = table(
            "genes", lineage, lambda p: pd.read_parquet(p, columns=["col", "ensembl_id", "symbol", "feature_name",
                                                                    "is_tf", universe_column()]))
        out.append(lineage_inputs(lineage, lin, lib, cells, gt, gs, dg, reference,
                                  tuple(records[r] for r in ROLES)))
    return Inputs(tuple(out))


@lru_cache(maxsize=1)
def load() -> Inputs:
    """:func:`build` on the default sources and the three lineages, once per process (each pinned file is then
    opened and hashed once)."""
    return build()


# ----------------------------------------------------------------------------
# The table
# ----------------------------------------------------------------------------


def table_path() -> Path:
    """``data/sagmb/tables/sim_leadlag_design_scalars.csv``."""
    return common.TABLES / TABLE_NAME


def fmt(v) -> str:
    """A value as the table writes it: a text as it is, a flag as True or False, an integer as an integer, a
    float in its shortest decimal that reads back to the same float (``repr``)."""
    if isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return "True" if v else "False"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"not a finite value: {v!r}")
    return repr(f)


def rows(inp: Inputs) -> pd.DataFrame:
    """The table of the design scalars: one row per value, columns ``COLUMNS``, every column text; the lineages
    in the order of ``inp``, the quantities of a lineage in the order of ``QUANTITIES``."""
    out: list[tuple] = []
    for s in inp:
        files = {role: (path, sha) for role, path, sha in s.sources}

        def add(quantity: str, value, index: str = "") -> None:
            roles, derivation = QUANTITIES[quantity]
            out.append((s.lineage, quantity, index, fmt(value), SOURCE_JOIN.join(files[r][0] for r in roles),
                        SOURCE_JOIN.join(files[r][1] for r in roles), derivation))

        alloc = s.allocation(s.n_mimic)
        values = {
            "dataset": [("", s.dataset)], "N_L": [("", s.N_L)], "D_L": [("", s.D_L)], "D_Kish": [("", s.D_kish)],
            "n_O": [("", s.n_O)], "q_root": [(s.root_state, s.q_root)], "q_term": [(s.terminal_state, s.q_term)],
            "gap": [("", s.gap)], "gap_flag": [("", s.gap_flag)], "rho_lib": [("", s.rho_lib)],
            "f_nonlib_root": [(s.root_state, s.f_nonlib_root)],
            "f_nonlib_term": [(s.terminal_state, s.f_nonlib_term)],
            "n_donors_rule": [("", s.n_donors_rule)], "donor_rule_pass": [("", s.donor_rule_pass)],
            "plasmode_spearman": [("", s.plasmode_spearman)],
            "N_d": list(zip(s.donors, s.N_d.tolist())),
            "L_med": [("", s.L_med)], "s_lib": [("", s.s_lib)], "dpt_max": [("", s.dpt_max)],
            "gap_dpt": list(zip(("lo", "hi"), s.gap_dpt)), "gap_u": list(zip(("lo", "hi"), s.gap_u)),
            "n_mimic": [("", s.n_mimic)], "n_mimic_d": list(zip(s.donors, alloc.tolist())),
            "n_E_extra": [("", s.n_extra)], "n_E_extra_flat": [("", s.n_extra_flat)],
            "n_screened_tfs": [("", s.n_tf)], "n_e2_targets": [("", s.n_target)], "J_L": [("", s.J_L)],
            "median_detect_tf": [("", s.med_detect_tf)], "median_r2_tf": [("", s.med_r2_tf)],
            "median_detect_tgt": [("", s.med_detect_tgt)], "median_r2_tgt": [("", s.med_r2_tgt)],
            "q_tf": [("", s.q_tf)], "q_tgt": [("", s.q_tgt)], "q_pass": [("", s.q_pass)],
        }
        for quantity in QUANTITIES:
            for index, value in values[quantity]:
                add(quantity, value, index)
    return pd.DataFrame(out, columns=list(COLUMNS))


def write(inp: Inputs, path: Path) -> Path:
    """Write the table of :func:`rows` to ``path`` (LF line ends, no index); the bytes are a function of the
    design scalars alone."""
    path = Path(path)
    common.ensure_dir(path.parent)
    tmp = Path(str(path) + ".tmp")
    rows(inp).to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)
    return path


def read(path: Path | None = None) -> Inputs:
    """The design scalars from the table alone (default: :func:`table_path`): an :class:`Inputs` of
    :class:`Scalars`, without the per-cell and per-gene arrays (those come from :func:`build`).  A file that is
    not the table :func:`rows` writes from the scalars it holds (other columns, a missing quantity, rows changed,
    added or out of place) raises ``ValueError``."""
    path = Path(path) if path is not None else table_path()
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(t.columns) != COLUMNS:
        raise ValueError(f"{path.name}: columns {list(t.columns)} != {list(COLUMNS)}")
    out = []
    for lineage, g in t.groupby("lineage", sort=False):
        by = {q: h for q, h in g.groupby("quantity", sort=False)}
        missing = [q for q in QUANTITIES if q not in by]
        if missing:
            raise ValueError(f"{path.name}: {lineage} has no row of {missing}")

        def one(quantity: str) -> str:
            if len(by[quantity]) != 1:
                raise ValueError(f"{path.name}: {lineage} needs one row of {quantity!r}")
            return by[quantity]["value"].iloc[0]

        def pair(quantity: str) -> tuple[float, float]:
            h = by[quantity]
            if tuple(h["index"]) != ("lo", "hi"):
                raise ValueError(f"{path.name}: {lineage} needs the rows lo and hi of {quantity!r}")
            return float(h["value"].iloc[0]), float(h["value"].iloc[1])

        files = {}
        for quantity, (roles, _) in QUANTITIES.items():
            h = by[quantity]
            paths, shas = h["source"].iloc[0].split(SOURCE_JOIN), h["sha256"].iloc[0].split(SOURCE_JOIN)
            if len(paths) != len(roles) or len(shas) != len(roles):
                raise ValueError(f"{path.name}: the sources of {quantity!r} are not those of its derivation")
            for role, p, sha in zip(roles, paths, shas):
                files.setdefault(role, (role, p, sha))
        out.append(Scalars(
            lineage=lineage, dataset=one("dataset"), root_state=by["q_root"]["index"].iloc[0],
            terminal_state=by["q_term"]["index"].iloc[0], N_L=int(one("N_L")), D_L=int(one("D_L")),
            D_kish=float(one("D_Kish")), n_O=int(one("n_O")), q_root=float(one("q_root")),
            q_term=float(one("q_term")), gap=float(one("gap")), gap_flag=one("gap_flag") == "True",
            rho_lib=float(one("rho_lib")), f_nonlib_root=float(one("f_nonlib_root")),
            f_nonlib_term=float(one("f_nonlib_term")), n_donors_rule=int(one("n_donors_rule")),
            donor_rule_pass=one("donor_rule_pass") == "True", plasmode_spearman=float(one("plasmode_spearman")),
            donors=tuple(by["N_d"]["index"]), N_d=[int(v) for v in by["N_d"]["value"]],
            L_med=float(one("L_med")), s_lib=float(one("s_lib")), dpt_max=float(one("dpt_max")),
            gap_dpt=pair("gap_dpt"), gap_u=pair("gap_u"), n_extra=int(one("n_E_extra")),
            n_extra_flat=int(one("n_E_extra_flat")), n_tf=int(one("n_screened_tfs")),
            n_target=int(one("n_e2_targets")), J_L=int(one("J_L")), med_detect_tf=float(one("median_detect_tf")),
            med_r2_tf=float(one("median_r2_tf")), med_detect_tgt=float(one("median_detect_tgt")),
            med_r2_tgt=float(one("median_r2_tgt")), q_tf=float(one("q_tf")), q_tgt=float(one("q_tgt")),
            sources=tuple(files[r] for r in ROLES)))
    inp = Inputs(tuple(out))
    again = rows(inp)
    if again.shape != t.shape or not bool((again.to_numpy(dtype=object) == t.to_numpy(dtype=object)).all()):
        raise ValueError(f"{path.name} is not the table of the scalars it holds (rows changed, added or reordered)")
    return inp


# ----------------------------------------------------------------------------
# Synthetic inputs (tests of other modules)
# ----------------------------------------------------------------------------

SYNTHETIC_SHARES = {2: (0.6, 0.4), 3: (0.39, 0.18, 0.43)}      # state shares of a synthetic lineage, root first
SYNTHETIC_DPT_MAX = 0.8                                         # largest synthetic DPT (the real one is 1)


def _six(x: float) -> float:
    """A value as a design table writes it: six significant digits."""
    return float(f"{float(x):.6g}")


def _synthetic_cells(g: np.random.Generator, k: int, states: list[str], n_donors: int,
                     cells_per_donor: int) -> pd.DataFrame:
    """A made-up lineage cells table: unequal donors whose cells lie at donor-dependent places of a latent time;
    a DPT in [0, 0.8] with a few ties, two infinite and one missing value; in the first lineage (k = 0) a sparse
    window of the DPT; u = the quantile time of the finite DPT; a library that depends on the donor and, with a
    slope that differs between lineages, on the time."""
    donors = [f"S{i + 1}" for i in range(n_donors)]
    n_d = np.maximum(np.rint(cells_per_donor * np.clip(g.lognormal(0.0, 0.5, n_donors), 0.35, 3.0)), 90).astype(int)
    n = int(n_d.sum())
    perm = g.permutation(n)
    donor = np.repeat(np.arange(n_donors), n_d)[perm]
    t = stats.norm.cdf(stats.norm.ppf(g.beta(0.9, 1.1, n)) + g.normal(0.0, 0.4, n_donors)[donor])
    if k == 0:                                      # a window of the DPT that holds 0.3% of the cells
        sparse = g.random(n) < 0.003
        t = np.where(sparse, g.uniform(0.40, 0.70, n), np.where(t < 0.5, 0.8 * t, 0.70 + 0.6 * (t - 0.5)))
    dpt = SYNTHETIC_DPT_MAX * ((t - t.min()) / (t.max() - t.min()))
    inner = np.flatnonzero((dpt > 0) & (dpt < SYNTHETIC_DPT_MAX))      # the first and the last cell keep 0 and 0.8
    tied = g.choice(inner, size=10, replace=False)
    dpt[tied[:5]] = dpt[tied[5:]]
    shares = SYNTHETIC_SHARES[len(states)]
    rank = np.argsort(np.argsort(t + g.normal(0.0, 0.04, n), kind="stable"), kind="stable")
    cuts = np.rint(np.cumsum(shares)[:-1] * n).astype(int)
    state = np.array(states, dtype=object)[np.searchsorted(cuts, rank, side="right")]
    slope = (1.0, -0.3, 0.0)[k % 3]
    log_lib = (math.log(5000.0) + g.normal(0.0, 0.25, n_donors)[donor] + slope * (t - 0.5) + g.normal(0.0, 0.6, n))
    lost = g.choice(inner, size=3, replace=False)
    dpt[lost[:2]] = np.inf                          # cells outside the root's component
    dpt[lost[2]] = np.nan                           # a cell left out of the ordering
    finite = np.isfinite(dpt)
    u = np.full(n, np.nan)
    u[finite] = (stats.rankdata(dpt[finite], method="average") - 0.5) / finite.sum()
    return pd.DataFrame({"row": np.cumsum(g.integers(1, 5, n)), "donor": np.array(donors, dtype=object)[donor],
                         "state": state, "lib_decontx_nondom": np.maximum(np.rint(np.exp(log_lib)), 50.0),
                         "dpt": dpt, "u": u, "finite": finite, "is_root": dpt == 0.0, "root_state": state == states[0]})


def _synthetic_genes(g: np.random.Generator, n_O: int, n_extra: int, n_tf: int, n_target: int) -> pd.DataFrame:
    """A made-up dataset-level gene table, in gene column order with ids in another order: ordering genes (O and
    O2), E_extra genes and forced genes (``n_tf`` TFs and ``n_target`` others), a few genes that are not
    expressed; a ``set`` column for the gene split; five forced genes are mapped by their feature name."""
    sets = ([ORDERING_SET] * n_O + ["O2"] * (n_O // 2) + [EXTRA_SET] * n_extra + ["E_forced"] * (n_tf + n_target)
            + ["not_expressed"] * 20)
    is_tf = np.zeros(len(sets), dtype=bool)
    first_forced = n_O + n_O // 2 + n_extra
    is_tf[first_forced: first_forced + n_tf] = True
    perm = g.permutation(len(sets))
    number = g.permutation(len(sets))
    symbol = np.array([f"SG{i}" for i in range(len(sets))], dtype=object)
    feature = symbol.copy()
    symbol[first_forced + n_tf: first_forced + n_tf + 5] = [f"ALT{i}" for i in range(5)]
    return pd.DataFrame({"col": np.arange(len(sets)), "ensembl_id": [f"SYNG{number[i]:06d}" for i in perm],
                         "symbol": symbol[perm], "feature_name": feature[perm], "is_tf": is_tf[perm],
                         universe_column(): g.random(len(sets)) < 0.85,
                         "set": np.array(sets, dtype=object)[perm], "source_index": perm})


def _synthetic_gene_tables(g: np.random.Generator, genes: pd.DataFrame,
                           n_cells: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(gene_temporal, gene_split) of a made-up lineage with ``n_cells`` cells: per gene the detection (as a
    count of cells) and R2_t (about 40% below 0.01, some negative, a few missing); four TFs sit at the bounds of
    the screen (detection exactly at and one cell below 10%, R2_t exactly at and just below 0.01)."""
    n = len(genes)
    nnz = np.clip(np.rint((0.03 + 0.9 * g.beta(1.2, 1.8, n)) * n_cells), 1, n_cells).astype(np.int64)
    r2 = np.where(g.random(n) < 0.4, g.uniform(-0.003, 0.0099, n), 0.01 + 0.6 * g.beta(0.8, 4.0, n))
    tfs = np.flatnonzero(genes["is_tf"].to_numpy())
    others = np.flatnonzero((genes["set"] == "E_forced").to_numpy() & ~genes["is_tf"].to_numpy())
    extras = np.flatnonzero((genes["set"] == EXTRA_SET).to_numpy())
    at_bound = -(-n_cells // 10)                    # the smallest count detected in >= 10% of the cells
    nnz[tfs[0]], r2[tfs[0]] = at_bound, 0.3
    nnz[tfs[1]], r2[tfs[1]] = at_bound - 1, 0.3
    nnz[tfs[2]], r2[tfs[2]] = n_cells // 2, 0.01
    nnz[tfs[3]], r2[tfs[3]] = n_cells // 2, 0.0099
    r2[others[:2]] = np.nan
    r2[extras[0]] = np.nan
    split = pd.DataFrame({"col": genes["col"], "ensembl_id": genes["ensembl_id"], "symbol": genes["symbol"],
                          "is_tf": genes["is_tf"], "n_nonzero": nnz, "n_cells": n_cells,
                          "detect_frac": nnz / n_cells, "set": genes["set"]})
    e = split[split["set"].isin([EXTRA_SET, "E_forced"]).to_numpy()]
    temporal = pd.DataFrame({"ensembl_id": e["ensembl_id"], "symbol": e["symbol"], "set": e["set"],
                             "is_tf": e["is_tf"], "n_nonzero": e["n_nonzero"], "n_cells": e["n_cells"],
                             "detect_frac": e["detect_frac"], "r2_t": r2[e.index.to_numpy()]})
    return temporal.iloc[g.permutation(len(temporal))].reset_index(drop=True), split


def _synthetic_reference(g: np.random.Generator, genes: pd.DataFrame, n_pairs: int) -> pd.DataFrame:
    """Made-up reference pairs (tf_symbol, target_symbol) between the forced genes, TFs of unequal degree, with
    pairs that E2 leaves out: an unknown symbol, a TF paired with itself, a 'TF' that is not a listed TF and a
    target that is an ordering gene."""
    by_source = genes.sort_values("source_index")
    name = by_source["feature_name"].to_numpy()            # the reference names the genes by this symbol
    tfs = np.flatnonzero(by_source["is_tf"].to_numpy())
    forced = np.flatnonzero((by_source["set"] == "E_forced").to_numpy())
    others = np.setdiff1d(forced, tfs)
    weight = g.gamma(0.6, size=len(tfs)) + 0.02
    a = g.choice(tfs, size=n_pairs, p=weight / weight.sum())
    b = g.choice(forced, size=n_pairs)
    pairs = pd.DataFrame({"tf_symbol": name[a], "target_symbol": name[b]})
    extra = pd.DataFrame({"tf_symbol": [name[tfs[0]], name[tfs[0]], name[others[0]], name[tfs[2]]],
                          "target_symbol": ["UNKNOWN1", name[tfs[0]], name[others[1]], name[0]]})
    return pd.concat([pairs, extra]).drop_duplicates().reset_index(drop=True)


def synthetic_frames(seed: int = 0, lineages: tuple[str, ...] = LINEAGES, n_donors: tuple[int, ...] = (10, 6, 4),
                     cells_per_donor: int = 300, n_extra: int = 300, n_tf: int = 80, n_target: int = 500,
                     n_pairs: int = 2500, n_O: int = 300) -> dict:
    """Made-up tables with the columns of the real ones, drawn on the stream
    ``sim.leadlag.inputs.synthetic.<seed>``: ``lineages`` and ``libraries`` (the design tables), ``reference``
    (the pairs), ``genes`` (dataset -> dataset-level gene table) and, per lineage, ``cells``, ``gene_temporal``
    and ``gene_split``.  Lineage i has ``n_donors[i]`` donors of about ``cells_per_donor`` cells (unequal); the
    first lineage has a sparse DPT window (its gap is flagged) and passes the donor rule at the default sizes."""
    from sagmb.leadlag import pseudotime as ptime   # lazy: the design values are computed as the S1 stage does
    g = common.rng(f"sim.leadlag.inputs.synthetic.{int(seed)}")
    spec = common.PRESPECIFIED["leadlag"]["lineages"]
    out: dict = {"genes": {}, "cells": {}, "gene_temporal": {}, "gene_split": {}}
    for lineage in lineages:
        if lineage_dataset(lineage) not in out["genes"]:
            out["genes"][lineage_dataset(lineage)] = _synthetic_genes(g, n_O, n_extra, n_tf, n_target)
    out["reference"] = _synthetic_reference(g, next(iter(out["genes"].values())), n_pairs)
    design, libraries = [], []
    for k, lineage in enumerate(lineages):
        dataset, states, root = lineage_dataset(lineage), list(spec[lineage]["states"]), spec[lineage]["root"]
        states = [root] + [s for s in states if s != root]
        cells = _synthetic_cells(g, k, states, n_donors[k], cells_per_donor)
        temporal, split = _synthetic_gene_tables(g, out["genes"][dataset], len(cells))
        out["cells"][lineage], out["gene_temporal"][lineage], out["gene_split"][lineage] = cells, temporal, split
        fin = cells[cells["finite"]]
        rule = ptime.donor_rule(ptime.donor_table(fin["donor"], fin["u"]))
        gap = ptime.gap_statistic(cells["dpt"].to_numpy())
        counts = cells["state"].value_counts()
        design.append({
            "lineage": lineage, "dataset": dataset, "root_state": root, "terminal_state": states[-1],
            "n_cells": len(cells), "n_donors": fin["donor"].nunique(), "kish_donors": _six(ptime.kish_n(fin["donor"])),
            "n_O": n_O, "n_E_extra": n_extra, "n_nonfinite": int(np.isinf(cells["dpt"]).sum()),
            "n_lib_O_excluded": int(cells["dpt"].isna().sum()), "gap": _six(gap),
            "gap_flag": bool(gap > ptime.GAP_THRESHOLD), "n_donors_rule": rule["n_donors_meeting"],
            "donor_rule_pass": rule["pass"], "fallback": rule["fallback"] or "",
            "plasmode_spearman": _six(0.9 - 0.2 * k),
            "libsize_placebo_spearman": _six(stats.spearmanr(fin["lib_decontx_nondom"], fin["u"])[0]),
            "n_root_state": int(counts[root]), "cells_by_state": ";".join(f"{s}={int(counts[s])}" for s in states)})
        for j, state in enumerate(states):
            q = np.quantile(cells.loc[cells["state"] == state, "lib_decontx_nondom"], [0.25, 0.5, 0.75])
            for stratum, shift in ((STRATUM, 0.0), ("5p", 0.05)):
                f = 0.2 + 0.07 * k + 0.15 * j / (len(states) - 1) + shift
                libraries.append({"dataset": dataset, "stratum": stratum, "state": state, "regime_eligible": True,
                                  "n_cells": int(counts[state]), "lib_decontx_nondom_q25": q[0],
                                  "lib_decontx_nondom_median": q[1], "lib_decontx_nondom_q75": q[2],
                                  "nonlibrary_fraction_q25": _six(f - 0.04), "nonlibrary_fraction_median": _six(f),
                                  "nonlibrary_fraction_q75": _six(f + 0.04)})
    out["lineages"], out["libraries"] = pd.DataFrame(design), pd.DataFrame(libraries)
    out["genes"] = {d: t.drop(columns=["set", "source_index"]) for d, t in out["genes"].items()}
    return out


@lru_cache(maxsize=8)
def synthetic(seed: int = 0, lineages: tuple[str, ...] = LINEAGES, n_donors: tuple[int, ...] = (10, 6, 4),
              cells_per_donor: int = 300, n_extra: int = 300, n_tf: int = 80, n_target: int = 500,
              n_pairs: int = 2500, n_O: int = 300) -> Inputs:
    """Made-up inputs with the structure of the real ones, for tests, never for a simulation result: the tables
    of :func:`synthetic_frames` passed through :func:`lineage_inputs`, the function that :func:`build` applies to
    the real tables, so every scalar follows from the arrays by the rules of this module.  No file is read.  The
    object is cached (its arrays are read-only)."""
    fr = synthetic_frames(seed, lineages, n_donors, cells_per_donor, n_extra, n_tf, n_target, n_pairs, n_O)
    made_up = tuple((role, f"synthetic.{int(seed)}", "") for role in ROLES)
    return Inputs(tuple(lineage_inputs(lineage, fr["lineages"], fr["libraries"], fr["cells"][lineage],
                                       fr["gene_temporal"][lineage], fr["gene_split"][lineage],
                                       fr["genes"][lineage_dataset(lineage)], fr["reference"], made_up)
                        for lineage in lineages))
