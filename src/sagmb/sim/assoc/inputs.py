"""The structure of the C4 simulation as arrays, and the table that documents it (``sim_assoc_structure.csv``).

The C4 simulation draws no cells: it draws per-edge population values and per-donor errors on the real bipartite
TF-target graph of E4.  This module holds that graph and the design quantities that go with it.  Only design and
one-gene quantities enter (``sagmb.assoc.design`` reads the files); no statistic of two genes of the analysis data
and no pilot edge structure.

Keys followed:

* ``sim.assoc_structure``: the main structure, E4 at J* (or at J = 5 when |E4(J*)| < 500), and the arm-G
  structures, E4 at every other J candidate with |E4(J)| >= 200 (:class:`Inputs`); for arm H the eligible states
  of each edge, per state the donors with an eligible unit, and the donor-state in-cap cell counts n_jk; the 20
  analysis donors with their weights and the state counts of the split rule; the six design covariates per edge
  and Z_e (:class:`Structure`);
* ``sim.design_inputs``: the simulation reads application data only through the design tables, the one-gene and
  design outputs of the earlier stages and the edge sets; :func:`load` is the one entry to them;
* ``assoc.splits``: the 50 application splits with their half weights (the splits on which sigma is calibrated);
* ``assoc.e4``: the sizes that the key lists, in the table.

The design effect of a structure at the variance shares (s_T, s_G) of the TF and target components is
deff = 1 + (P_T / n) s_T^2 + (P_G / n) s_G^2 (:func:`design_effect`), and n / deff the effective number of edges.

The table (:func:`rows`, :func:`write`, :func:`check`) is long, one row per value, every column text:
``quantity``, ``J`` (empty for a value that belongs to no J), ``subset`` (a lineage-set class of the edges, a
lineage, or the variance shares of a design effect), ``index`` (a donor, a donor and a state term, a split or a
half of a split, a number of eligible states, a statistic of a degree distribution), ``value`` (an integer as an
integer, a float in shortest round-trip decimal) and ``derivation``.  It lets a reader check the structure
without the source files: the sizes of every structure, the donors with their cells and weights, the state counts
of the split rule and the 50 application splits.  It does not hold the graph: the edges come from :func:`load`.

:func:`synthetic` gives made-up inputs of the same shapes for the tests of the other modules, never for a result.
"""
from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.assoc import design as e4
from sagmb.assoc import splits as sp
from sagmb.sim.assoc import design as grid

TABLE_NAME = "sim_assoc_structure.csv"
COLUMNS = ("quantity", "J", "subset", "index", "value", "derivation")
SHARES = (grid.SHARES[:2], grid.SHARES_F[:2])       # (s_T, s_G) of the main arms and of arm F
FLOAT_REL_TOL = 1e-9                                # :func:`check` compares a float within this relative error
N_COV = len(e4.COVARIATES)


def design_effect(n: int, P_T: int, P_G: int, s_T: float, s_G: float) -> float:
    """deff = 1 + (P_T / n) s_T^2 + (P_G / n) s_G^2: the variance inflation of the mean cross-product of two
    independent properties over the n edges of a structure, when a share s_T of the variance of each property is
    carried by the TF of the edge and a share s_G by its target (two edges that share a TF then have
    cross-products with correlation s_T^2, and P_T counts the ordered pairs of such edges)."""
    return 1.0 + P_T / n * s_T ** 2 + P_G / n * s_G ** 2


# ----------------------------------------------------------------------------
# The objects
# ----------------------------------------------------------------------------


def _frozen(a, dtype) -> np.ndarray:
    out = np.array(a, dtype=dtype)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class Structure:
    """E4 at one J as arrays (read-only), with the design quantities of the simulation.

    ``n`` edges; ``tf`` and ``tg``: int64 ``(n,)``, the TF index in 0..n_T-1 and the target index in 0..n_G-1
    (every index has an edge); ``P_T`` = sum_a n_a (n_a - 1) and ``P_G`` = sum_c n_c (n_c - 1).  ``D`` donors,
    coded 0..D-1 in the string order of their ids ``donors``; ``w``: float ``(D,)``, the donor weights (sum 1);
    ``N_state``: int64 ``(D, S)``, the state counts of the split rule, with the names ``state_names`` of its S
    terms.  For arm H: ``K``: int64 ``(n,)``, the eligible states of each edge; ``elig``: bool ``(n, S_a, D)``,
    edge x analysis state x donor: the state is eligible for the edge at this J and the donor has an eligible unit
    of it for the edge; ``n_jk``: int64 ``(D, S_a)``, the in-cap cells of each donor in each analysis state
    (``analysis_states``).  ``cov``: float ``(n, 6)`` in the order log mean TF, detection TF, log mean target,
    detection target, TF out-degree, target in-degree; ``Z``: float ``(n,)``.  ``lineage``: bool ``(n, L)``, the
    lineage set of each edge (the simulation does not use it; the table of sizes does).
    """
    J: int
    tf: np.ndarray
    tg: np.ndarray
    n_T: int
    n_G: int
    donors: tuple[str, ...]
    w: np.ndarray
    N_state: np.ndarray
    state_names: tuple[str, ...]
    K: np.ndarray
    elig: np.ndarray
    n_jk: np.ndarray
    analysis_states: tuple[str, ...]
    cov: np.ndarray
    Z: np.ndarray
    lineage: np.ndarray
    n: int = field(init=False)
    D: int = field(init=False)
    P_T: int = field(init=False)
    P_G: int = field(init=False)

    def __post_init__(self):
        for name, dtype in (("tf", np.int64), ("tg", np.int64), ("w", np.float64), ("N_state", np.int64),
                            ("K", np.int64), ("elig", bool), ("n_jk", np.int64), ("cov", np.float64),
                            ("Z", np.float64), ("lineage", bool)):
            object.__setattr__(self, name, _frozen(getattr(self, name), dtype))
        for name in ("donors", "state_names", "analysis_states"):
            object.__setattr__(self, name, tuple(str(x) for x in getattr(self, name)))
        for name in ("J", "n_T", "n_G"):
            object.__setattr__(self, name, int(getattr(self, name)))
        n, D, S_a = len(self.tf), len(self.donors), len(self.analysis_states)
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "D", D)
        if (n < 1 or self.tg.shape != (n,) or self.w.shape != (D,) or self.K.shape != (n,)
                or self.N_state.shape != (D, len(self.state_names)) or self.elig.shape != (n, S_a, D)
                or self.n_jk.shape != (D, S_a) or self.cov.shape != (n, N_COV) or self.Z.shape != (n,)
                or self.lineage.ndim != 2 or len(self.lineage) != n):
            raise ValueError("the arrays of a structure do not fit each other")
        if (self.tf.min() < 0 or self.tg.min() < 0 or np.bincount(self.tf, minlength=self.n_T).min() < 1
                or np.bincount(self.tg, minlength=self.n_G).min() < 1 or self.tf.max() >= self.n_T
                or self.tg.max() >= self.n_G or len(np.unique(self.tf * self.n_G + self.tg)) != n):
            raise ValueError("a structure needs distinct edges, and an edge for every TF and target index")
        if not (np.isfinite(self.w).all() and (self.w >= 0).all() and abs(self.w.sum() - 1.0) < 1e-12):
            raise ValueError("the donor weights are non-negative and sum to 1")
        if (not np.array_equal(self.K, self.elig.any(axis=2).sum(axis=1))
                or (self.elig & (self.n_jk.T == 0)[None, :, :]).any()):
            raise ValueError("K counts the eligible states of an edge, and a donor has an eligible unit only in a "
                             "state in which it has cells")
        if (self.N_state < 0).any() or (self.n_jk < 0).any() or not np.isfinite(self.cov).all() \
                or not np.isfinite(self.Z).all():
            raise ValueError("counts are non-negative and covariates finite")
        object.__setattr__(self, "P_T", e4.pair_counts(self.tf))
        object.__setattr__(self, "P_G", e4.pair_counts(self.tg))

    @property
    def tf_degree(self) -> np.ndarray:
        """Edges of each TF, int64 ``(n_T,)``."""
        return np.bincount(self.tf, minlength=self.n_T)

    @property
    def tg_degree(self) -> np.ndarray:
        """Edges of each target, int64 ``(n_G,)``."""
        return np.bincount(self.tg, minlength=self.n_G)

    def deff(self, s_T: float, s_G: float) -> float:
        """The design effect at the variance shares (s_T, s_G) (:func:`design_effect`)."""
        return design_effect(self.n, self.P_T, self.P_G, s_T, s_G)

    def n_eff(self, s_T: float, s_G: float) -> float:
        """n / deff, the effective number of edges at the variance shares (s_T, s_G), unrounded."""
        return self.n / self.deff(s_T, s_G)


@dataclass(frozen=True, eq=False)
class Inputs:
    """The design inputs of the C4 simulation.

    ``structures``: {J: :class:`Structure`}, the main structure and E4 at every other J candidate with at least
    ``g_min_size`` edges (200); ``J_main``: the J of the main structure; ``j_star``: the J_min outcome of the
    first component; ``e4_sizes``: {J: |E4(J)|} at every J candidate, also those without a structure.  The
    donor design is that of every structure and is repeated here: ``donors``, ``cells`` (int64 ``(D,)``, the
    in-cap analysis cells of each donor), ``w``, ``N_state`` with ``state_names`` (the count matrix of the split
    rule), ``n_jk`` with ``analysis_states``.  The application splits: ``split_order`` int64 ``(R, D)`` (the
    donors of split r in the order taken), ``split_half`` int8 ``(R, D)`` (1 or 2) and ``split_W`` float
    ``(R, 2)`` (the half weights).  ``design_rows``: rows (quantity, J, subset, index, value) of the table that
    the arrays do not carry (the sizes of E_ref, E1 and E2 and the screen counts of the real design).
    ``source``: 'design' for the real structure, ``synthetic.<seed>`` otherwise.
    """
    structures: Mapping[int, Structure]
    J_main: int
    j_star: int
    e4_sizes: Mapping[int, int]
    donors: tuple[str, ...]
    cells: np.ndarray
    w: np.ndarray
    N_state: np.ndarray
    state_names: tuple[str, ...]
    n_jk: np.ndarray
    analysis_states: tuple[str, ...]
    split_order: np.ndarray
    split_half: np.ndarray
    split_W: np.ndarray
    design_rows: tuple[tuple[str, str, str, str, str], ...] = ()
    g_min_size: int = grid.G_MIN_SIZE
    source: str = "design"

    def __post_init__(self):
        for name, dtype in (("cells", np.int64), ("w", np.float64), ("N_state", np.int64), ("n_jk", np.int64),
                            ("split_order", np.int64), ("split_half", np.int8), ("split_W", np.float64)):
            object.__setattr__(self, name, _frozen(getattr(self, name), dtype))
        object.__setattr__(self, "structures", MappingProxyType({int(J): s for J, s in
                                                                 sorted(self.structures.items())}))
        object.__setattr__(self, "e4_sizes", MappingProxyType({int(J): int(v) for J, v in
                                                               sorted(self.e4_sizes.items())}))
        D, R = len(self.donors), len(self.split_order)
        if self.J_main not in self.structures:
            raise ValueError("the main structure is not among the structures")
        for J, s in self.structures.items():
            if (s.J != J or s.n != self.e4_sizes.get(J) or s.donors != tuple(self.donors)
                    or not np.array_equal(s.w, self.w) or not np.array_equal(s.N_state, self.N_state)
                    or not np.array_equal(s.n_jk, self.n_jk) or s.state_names != tuple(self.state_names)):
                raise ValueError(f"the structure at J = {J} does not carry the donor design of the inputs")
        if (self.cells.shape != (D,) or self.split_order.shape != (R, D) or self.split_half.shape != (R, D)
                or self.split_W.shape != (R, 2) or not np.array_equal(self.cells, self.n_jk.sum(axis=1))):
            raise ValueError("the donor design and the splits of the inputs do not fit each other")

    @property
    def main(self) -> Structure:
        """The main structure."""
        return self.structures[self.J_main]

    @property
    def D(self) -> int:
        return len(self.donors)

    @property
    def n_splits(self) -> int:
        return len(self.split_order)

    @property
    def arm_g(self) -> tuple[int, ...]:
        """The J of the arm-G structures: every J candidate other than the main one with a structure."""
        return tuple(J for J in self.structures if J != self.J_main)

    def structure(self, J: int | None = None) -> Structure:
        """The structure at ``J`` (the main one without it)."""
        return self.structures[self.J_main if J is None else int(J)]


# ----------------------------------------------------------------------------
# From the real design
# ----------------------------------------------------------------------------


def _structure(d: e4.Design, es: e4.EdgeSet) -> Structure:
    return Structure(J=es.J, tf=es.tf, tg=es.tg, n_T=es.n_T, n_G=es.n_G, donors=d.donors, w=d.w,
                     N_state=d.split_counts, state_names=d.split_states, K=es.K, elig=es.elig, n_jk=d.n_jk,
                     analysis_states=d.states, cov=es.cov, Z=es.Z, lineage=es.lineage)


def _design_rows(d: e4.Design, held: tuple[int, ...]) -> tuple[tuple[str, str, str, str, str], ...]:
    """The rows of the table that only the design object holds."""
    out = [("n_eref_pairs", "", "", "", fmt(d.n_eref))]
    for J, (pairs, tfs, targets) in d.e1.items():
        out += [("n_e1_pairs", str(J), "", "", fmt(pairs)), ("n_e1_tfs", str(J), "", "", fmt(tfs)),
                ("n_e1_targets", str(J), "", "", fmt(targets))]
    for lin, counts in d.screen.items():
        out += [(k if k.startswith("n_e2_") else f"screen_{k}", "", lin, "", fmt(v)) for k, v in counts.items()]
    out += [("n_e2_pairs", "", "any_lineage", "", fmt(d.e2_union)),
            ("n_e2_pairs", "", "both_lineages", "", fmt(d.e2_both))]
    for J, es in d.e4.items():
        if J not in held:                               # a structure below the size of arm G: its sizes only
            out += _size_rows(J, es.tf, es.tg, es.lineage)
    return tuple(out)


def from_design(d: e4.Design) -> Inputs:
    """The inputs of the simulation from the design object of ``sagmb.assoc.design``: the main structure is E4 at
    J* (at J = 5 when |E4(J*)| < 500), and every other J candidate with |E4(J)| >= 200 gives an arm-G
    structure."""
    sizes = d.e4_sizes
    J_main = grid.main_structure(d.j_star, sizes)
    held = tuple(J for J in sizes if J == J_main or sizes[J] >= grid.G_MIN_SIZE)
    return Inputs(structures={J: _structure(d, d.e4[J]) for J in held}, J_main=J_main, j_star=d.j_star,
                  e4_sizes=sizes, donors=d.donors, cells=d.cells, w=d.w, N_state=d.split_counts,
                  state_names=d.split_states, n_jk=d.n_jk, analysis_states=d.states,
                  split_order=d.splits.order, split_half=d.splits.half, split_W=d.splits.W,
                  design_rows=_design_rows(d, held))


def build(src: e4.Sources | None = None) -> Inputs:
    """:func:`from_design` of ``sagmb.assoc.design.build`` on the given sources (default: the stored files)."""
    return from_design(e4.build(src))


@lru_cache(maxsize=1)
def load() -> Inputs:
    """The inputs from the stored files, once per process (each pinned file is opened and hashed once)."""
    return build()


# ----------------------------------------------------------------------------
# The table
# ----------------------------------------------------------------------------

DERIVATIONS = {
    "j_star": "J_min outcome of the first component's simulation (entry 1 of sim_cond_switch_outcomes.csv)",
    "J_main": "J of the main structure: J*, or 5 when |E4(J*)| < 500",
    "n_eref_pairs": "E_ref pairs of the stored membership list",
    "n_e1_pairs": "E_ref pairs with at least 2 states in which at least J donors have a passing label block",
    "n_e1_tfs": "distinct TFs of E1",
    "n_e1_targets": "distinct targets of E1",
    "screen_n_tf_detected": "listed TFs among the evaluation genes of the lineage with n_nonzero x 10 >= n_cells",
    "screen_n_tf_kept": "... of them with R2_t >= 0.01",
    "screen_n_gene_detected": "evaluation genes of the lineage with n_nonzero x 10 >= n_cells",
    "screen_n_gene_kept": "... of them with R2_t >= 0.01",
    "n_e2_pairs": "E_ref pairs whose two genes pass the screen of the lineage (its E2); any_lineage: of at least "
                  "one primary lineage; both_lineages: of both",
    "n_e2_tfs": "distinct TFs of the E2 of the lineage",
    "n_e2_targets": "distinct targets of the E2 of the lineage",
    "n_e4_pairs": "|E4(J)| = E1(J) pairs in the E2 of a primary lineage",
    "n_edges": "edges of E4(J) in the lineage-set class",
    "n_tfs": "distinct TFs of those edges",
    "n_targets": "distinct targets of those edges",
    "P_T": "sum over the TFs of n_a (n_a - 1), n_a the edges of the TF among those edges",
    "P_G": "sum over the targets of n_c (n_c - 1), n_c the edges of the target among those edges",
    "tf_out_degree": "edges per TF among those edges (quantiles linear between order statistics)",
    "target_in_degree": "edges per target among those edges (quantiles linear between order statistics)",
    "deff": "1 + (P_T / n) s_T^2 + (P_G / n) s_G^2 at the variance shares (s_T, s_G) of the subset column",
    "n_eff": "n / deff",
    "n_edges_K": "edges of E4(J) with K eligible states at J",
    "n_edge_states": "eligible edge-states of E4(J): sum of K over the edges",
    "n_edge_state_donors": "(edge, state, donor) triples of E4(J): donors with an eligible unit of an eligible "
                           "state",
    "n_donors": "donors with an eligible, regime-eligible 10x 3' block (design_blocks.csv)",
    "donor_cells": "in-cap cells of the donor's eligible, regime-eligible 10x 3' blocks",
    "donor_weight": "donor_cells over their total",
    "kish_donors": "1 / sum of the squared donor weights",
    "max_donor_weight": "largest donor weight",
    "state_cells": "count of the donor in a state term of the split rule: in-cap cells of an analysis state, "
                   "lineage cells of a lineage state (zero counts are not listed)",
    "n_splits_with_tie": "application splits in which an exact tie of the imbalance placed a donor other than "
                         "the first of the order",
    "split_order": "donors of the split in the order taken (stream assoc.split.r<rr>)",
    "split_half": "half (1 or 2) of each donor, the donors in the string order of their ids",
    "half_weight": "share of the in-cap analysis cells in the half's donors",
}


def table_path() -> Path:
    """``data/sagmb/tables/sim_assoc_structure.csv``."""
    return common.TABLES / TABLE_NAME


def fmt(v) -> str:
    """A value as the table writes it: a text as it is, an integer as an integer, a float in its shortest decimal
    that reads back to the same float (``repr``)."""
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)):
        return str(int(v))
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"not a finite value: {v!r}")
    return repr(f)


def _size_rows(J: int, tf: np.ndarray, tg: np.ndarray, lineage: np.ndarray) -> list[tuple[str, str, str, str, str]]:
    """The size rows of E4(J) by lineage-set class."""
    out = []
    for name in e4.SUBSETS:
        keep = e4.lineage_subset(lineage, name)
        s = e4.sizes(tf[keep], tg[keep])
        out += [(k, str(J), name, "", fmt(s[k])) for k in ("n_edges", "n_tfs", "n_targets", "P_T", "P_G")]
        for side in ("tf_out_degree", "target_in_degree"):
            out += [(side, str(J), name, stat, fmt(v)) for stat, v in s[side].items()]
    return out


def split_ties(inp: Inputs) -> np.ndarray:
    """int ``(R,)``: per application split, the donors other than the first of its order that an exact tie of the
    imbalance placed (recomputed by the exact rule; the stored halves must be those of the rule)."""
    out = []
    for order, half in zip(inp.split_order, inp.split_half):
        steps: list = []
        if not np.array_equal(sp.split_reference(order, inp.N_state, steps=steps), half):
            raise ValueError("a stored split is not the split of its donor order")
        out.append(sum(reason in (sp.TIE_DRAWS, sp.TIE_HALF1) for _, _, reason in steps[1:]))
    return np.array(out, dtype=np.int64)


def rows(inp: Inputs) -> pd.DataFrame:
    """The table of the inputs: one row per value, columns ``COLUMNS``, every column text.  Order: J* and the J of
    the main structure; the sizes of E_ref, E1 and E2 and the screen counts (real design); |E4(J)| at every J
    candidate; per structure its sizes by lineage-set class, its design effects and effective sizes at the shares
    (0.2, 0.1) and (0.4, 0.2), and the edges by number of eligible states; the donors with cells and weights; the
    state counts of the split rule; the application splits with their half weights."""
    out: list[tuple[str, str, str, str, str]] = [("j_star", "", "", "", fmt(inp.j_star)),
                                                 ("J_main", "", "", "", fmt(inp.J_main))]
    out += list(inp.design_rows)
    out += [("n_e4_pairs", str(J), "", "", fmt(n)) for J, n in inp.e4_sizes.items()]
    for J, s in inp.structures.items():
        out += _size_rows(J, s.tf, s.tg, s.lineage)
        for s_T, s_G in SHARES:
            shares = f"shares={fmt(s_T)},{fmt(s_G)}"
            out += [("deff", str(J), shares, "", fmt(s.deff(s_T, s_G))),
                    ("n_eff", str(J), shares, "", fmt(s.n_eff(s_T, s_G)))]
        counts = np.bincount(s.K)
        out += [("n_edges_K", str(J), "", str(k), fmt(counts[k])) for k in range(len(counts)) if counts[k]]
        out += [("n_edge_states", str(J), "", "", fmt(s.K.sum())),
                ("n_edge_state_donors", str(J), "", "", fmt(s.elig.sum()))]
    out.append(("n_donors", "", "", "", fmt(inp.D)))
    out += [("donor_cells", "", "", d, fmt(v)) for d, v in zip(inp.donors, inp.cells)]
    out += [("donor_weight", "", "", d, fmt(v)) for d, v in zip(inp.donors, inp.w)]
    out += [("kish_donors", "", "", "", fmt(e4.kish(inp.w))), ("max_donor_weight", "", "", "", fmt(inp.w.max()))]
    for j, d in enumerate(inp.donors):
        out += [("state_cells", "", "", f"{d}{e4.TERM_JOIN}{name}", fmt(inp.N_state[j, k]))
                for k, name in enumerate(inp.state_names) if inp.N_state[j, k]]
    out.append(("n_splits_with_tie", "", "", "", fmt(int((split_ties(inp) > 0).sum()))))
    width = max(2, len(str(inp.n_splits - 1)))
    for r in range(inp.n_splits):
        tag = f"r{r:0{width}d}"
        out.append(("split_order", "", "", tag, ";".join(inp.donors[j] for j in inp.split_order[r])))
        out.append(("split_half", "", "", tag, "".join(str(int(h)) for h in inp.split_half[r])))
        out += [("half_weight", "", "", f"{tag}.h{h + 1}", fmt(inp.split_W[r, h])) for h in range(2)]
    frame = pd.DataFrame(out, columns=list(COLUMNS[:-1]))
    frame["derivation"] = [DERIVATIONS[q] for q in frame["quantity"]]
    return frame


def write(inp: Inputs, path: Path | None = None) -> Path:
    """Write the table of :func:`rows` to ``path`` (default: :func:`table_path`; LF line ends, no index); the
    bytes are a function of the inputs alone."""
    path = Path(path) if path is not None else table_path()
    common.ensure_dir(path.parent)
    tmp = Path(str(path) + ".tmp")
    rows(inp).to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)
    return path


def read_table(path: Path | None = None) -> pd.DataFrame:
    """The table as text."""
    return pd.read_csv(Path(path) if path is not None else table_path(), dtype=str, keep_default_na=False)


def _same_value(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=FLOAT_REL_TOL, abs_tol=0.0)
    except ValueError:
        return False


def check(inp: Inputs, path: Path | None = None) -> list[str]:
    """The differences between the table at ``path`` and the table of ``inp``, one line each (empty: the same).

    Rows are matched by (quantity, J, subset, index).  A value is the same when its text is, or when both read as
    numbers that agree within a relative 1e-9 (a table written on another platform).  The derivation column is a
    comment and is not compared.
    """
    want, got = rows(inp), read_table(path)
    if tuple(got.columns) != COLUMNS:
        return [f"columns {list(got.columns)} != {list(COLUMNS)}"]
    key = list(COLUMNS[:4])
    a = {tuple(r[:4]): r[4] for r in want.itertuples(index=False, name=None)}
    b = {tuple(r[:4]): r[4] for r in got.itertuples(index=False, name=None)}
    out = []
    if len(b) != len(got):
        out.append(f"the table repeats a row of the same ({', '.join(key)})")
    out += [f"missing from the table: {k}" for k in a if k not in b]
    out += [f"not a row of the inputs: {k}" for k in b if k not in a]
    out += [f"{k}: table {b[k]}, inputs {a[k]}" for k in a if k in b and not _same_value(a[k], b[k])]
    return out


# ----------------------------------------------------------------------------
# Synthetic inputs (tests of other modules)
# ----------------------------------------------------------------------------


def _synthetic_graph(g: np.random.Generator, n_tf: int, n_target: int, n_edges: int) -> tuple[np.ndarray, np.ndarray]:
    """A random bipartite graph with unequal degrees: every TF and every target has an edge, and the other edges
    are drawn without replacement with probability proportional to the product of two node propensities."""
    a = g.lognormal(0.0, 1.2, n_tf)
    c = g.lognormal(0.0, 0.8, n_target)
    chosen = np.zeros((n_tf, n_target), dtype=bool)
    chosen[g.choice(n_tf, size=n_target, p=a / a.sum()), np.arange(n_target)] = True
    lone = np.flatnonzero(~chosen.any(axis=1))
    chosen[lone, g.choice(n_target, size=len(lone), p=c / c.sum())] = True
    p = np.where(chosen, 0.0, np.outer(a, c)).ravel()
    extra = g.choice(p.size, size=n_edges - int(chosen.sum()), replace=False, p=p / p.sum())
    chosen.ravel()[extra] = True
    tf, tg = np.nonzero(chosen)                         # sorted by TF, then target
    return tf.astype(np.int64), tg.astype(np.int64)


def _synthetic_counts(g: np.random.Generator, n_donors: int, n_states: int) -> np.ndarray:
    """Donor x state cell counts with unequal donors, three states that nearly every donor has and some empty
    donor-state groups."""
    donor_w = g.gamma(0.7, size=n_donors) + 0.03
    state_w = 0.8 ** np.arange(n_states) * g.uniform(0.8, 1.25, n_states)
    present = g.random((n_donors, n_states)) < 0.72
    present[:, :min(3, n_states)] = True
    present[g.integers(0, n_donors), 1 % n_states] = False
    for k in range(n_states):                           # every state has cells of at least 6 donors
        short = max(0, min(6, n_donors) - int(present[:, k].sum()))
        if short:
            present[g.choice(np.flatnonzero(~present[:, k]), size=short, replace=False), k] = True
    x = np.outer(donor_w, state_w) * g.lognormal(0.0, 0.5, (n_donors, n_states))
    return np.where(present, np.maximum(np.rint(150_000 * x / x.sum()), 25.0), 0.0).astype(np.int64)


def synthetic(seed: int = 0, n_tf: int = 40, n_target: int = 150, n_edges: int = 600, n_donors: int = 20,
              n_states: int = 10, n_splits: int = 50, min_size: int = grid.G_MIN_SIZE) -> Inputs:
    """Made-up inputs with the shapes of the real ones, drawn on the stream ``sim.assoc.inputs.synthetic.<seed>``:
    for tests, never for a simulation result.

    A random bipartite graph of ``n_edges`` edges with unequal degrees on ``n_tf`` TFs and ``n_target`` targets
    (n_tf + n_target <= n_edges <= n_tf x n_target); ``n_donors`` donors with unequal weights and ``n_states``
    analysis states with some empty donor-state groups; per edge and state the donors with an eligible unit,
    drawn so that every edge has 2 to ``n_states`` eligible states at J = 5; two made-up lineages with 2 and 3
    states for the state terms of the split rule; ``n_splits`` splits by the split rule.  The main structure is
    at J = 5 with all ``n_edges`` edges; E4 at J = 8, 12 and 16 are the nested subsets of the edges that keep 2
    eligible states there, each a structure when it has at least ``min_size`` edges (and re-indexed TFs and
    targets).
    """
    if not (n_tf >= 1 and n_target >= 1 and n_tf + n_target <= n_edges <= n_tf * n_target):
        raise ValueError("synthetic inputs need n_tf + n_target <= n_edges <= n_tf x n_target")
    if n_donors < 6 or n_states < 2:
        raise ValueError("synthetic inputs need at least 6 donors and 2 states")
    g = common.rng(f"sim.assoc.inputs.synthetic.{int(seed)}")
    tf, tg = _synthetic_graph(g, n_tf, n_target, n_edges)
    n_jk = _synthetic_counts(g, n_donors, n_states)
    cells = n_jk.sum(axis=1)
    has_cells = n_jk > 0                                                            # (D, S_a)

    # per edge and state: the genes are in the universe of the state, then each donor with cells passes or not
    breadth = g.beta(1.2, 1.0, n_edges)
    in_universe = g.random((n_edges, n_states)) < breadth[:, None]
    q = g.beta(8.0, 1.0, (n_edges, n_states, 1))
    passes = (g.random((n_edges, n_states, n_donors)) < q) & has_cells.T[None, :, :] & in_universe[:, :, None]
    J_main = 5
    top = np.argsort(-has_cells.sum(axis=0), kind="stable")[:2]                     # the two fullest states
    short = (passes.sum(axis=2) >= J_main).sum(axis=1) < 2
    passes[np.ix_(short, top)] = has_cells.T[top][None, :, :]

    donors = tuple(f"S{j + 1:02d}" for j in range(n_donors))
    states = tuple(f"state {chr(97 + k % 26)}{k // 26 or ''}" for k in range(n_states))
    lineage_counts = []
    for cols in ((0, n_states - 1), (1 % n_states, 2 % n_states, 0)):               # a 2-state and a 3-state lineage
        keep = g.random(n_donors) < 0.7
        keep[np.argmax(cells)] = True
        lineage_counts.append(np.where(keep[:, None], g.binomial(n_jk[:, list(cols)], 0.6), 0))
    names = [f"{e4.ANALYSIS}{e4.TERM_JOIN}{s}" for s in states]
    names += [f"L1{e4.TERM_JOIN}{states[k]}" for k in (0, n_states - 1)]
    names += [f"L2{e4.TERM_JOIN}{states[k]}" for k in (1 % n_states, 2 % n_states, 0)]
    N_state = np.concatenate([n_jk] + lineage_counts, axis=1)

    gene_tf = np.column_stack([g.uniform(0.05, 2.5, n_tf), g.uniform(0.1, 0.95, n_tf)])
    gene_tg = np.column_stack([g.uniform(0.02, 3.0, n_target), g.uniform(0.1, 1.0, n_target)])
    ref_out = np.bincount(tf, minlength=n_tf) + g.poisson(3.0, n_tf)                # degrees over a larger reference
    ref_in = np.bincount(tg, minlength=n_target) + g.poisson(1.0, n_target)
    lineage = np.array([(True, False), (False, True), (True, True)])[g.choice(3, size=n_edges, p=(0.2, 0.38, 0.42))]
    w = e4.donor_weights(cells)

    structures, sizes = {}, {}
    for J in e4.J_CANDIDATES:
        eligible = passes.sum(axis=2) >= J                                          # (n, S_a)
        member = eligible.sum(axis=1) >= e4.MIN_STATES
        sizes[J] = int(member.sum())
        if not (J == J_main or sizes[J] >= min_size) or not sizes[J]:
            continue
        a, c = tf[member], tg[member]
        ids_a, code_a = np.unique(a, return_inverse=True)
        ids_c, code_c = np.unique(c, return_inverse=True)
        cov = np.column_stack([gene_tf[a], gene_tg[c], ref_out[a], ref_in[c]]).astype(float)
        elig = passes[member] & eligible[member][:, :, None]
        structures[J] = Structure(J=J, tf=code_a, tg=code_c, n_T=len(ids_a), n_G=len(ids_c), donors=donors, w=w,
                                  N_state=N_state, state_names=tuple(names), K=eligible[member].sum(axis=1),
                                  elig=elig, n_jk=n_jk, analysis_states=states, cov=cov,
                                  Z=e4.standardised_sum(cov[:, 0], cov[:, 2]), lineage=lineage[member])
    order = np.array([sp.draw_order(g, n_donors) for _ in range(n_splits)])
    half = sp.split_batch(order, N_state)
    return Inputs(structures=structures, J_main=J_main, j_star=J_main, e4_sizes=sizes, donors=donors, cells=cells,
                  w=w, N_state=N_state, state_names=tuple(names), n_jk=n_jk, analysis_states=states,
                  split_order=order, split_half=half, split_W=sp.half_weights(half, cells), g_min_size=int(min_size),
                  source=f"synthetic.{int(seed)}")
