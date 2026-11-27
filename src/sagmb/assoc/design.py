"""The edge set E4 and the design quantities of C4 (the design-only part of stage assoc_design).

One-gene and design quantities of the immune 10x 3' data only.  No count matrix is opened and no statistic of two
genes is computed: a pair enters E4 through the reference list and through one-gene indicators (the block
detection behind an eligible edge-state, the lineage detection and the temporal R2 of each gene).  :func:`build`
is the only function that reads files; every other function takes tables or arrays.

Keys followed:

* ``assoc.e4`` and ``shared.edge_sets``: E4 = E1 intersected with E2, at every J candidate (5, 8, 12, 16).  E1(J) =
  the E_ref pairs with at least 2 eligible states, an edge-state being eligible when at least J donors have a
  passing label block (:func:`edge_state_donors`, :func:`e1_members`).  E2 = the union over the primary lineages
  (B_plasma, mono_macro) of the E_ref pairs whose two genes pass the evaluability screen on the lineage's cells:
  detection >= 0.10, by the integer rule n_nonzero x 10 >= n_cells of the pseudotime stage, and R2_t >= 0.01
  (:func:`screen`).  The lineage set of an edge = the primary lineages whose screen it passes.  For each edge:
  its eligible states and, per state, the donors with an eligible unit (a passing label block) for the edge.
  The sizes the key lists (:func:`sizes`, :func:`size_table`): |E4|, its TFs and targets, the TF out-degree and
  target in-degree distributions, P_T = sum_a n_a (n_a - 1) and P_G = sum_c n_c (n_c - 1), at every J and by the
  lineage set; |E2| per lineage and the screen counts;
* ``assoc.splits``: the 20 analysis donors in the string order of their ids, the state counts of the split rule
  (one term per analysis state and one per state of each primary lineage, :func:`split_counts`), and the 50
  splits with their half weights, the donor order of split r from the generator of ``assoc.split.r<rr>``
  (:func:`application_splits`);
* ``sim.assoc_structure``: the donor weights w_j = the donor's in-cap cells in the eligible, regime-eligible 10x
  3' blocks of the analysis states over their total, the donor x state counts n_jk (:func:`donor_design`), the
  per-edge covariates (log mean and detection of TF and target over the immune analysis cells, the TF out-degree
  and target in-degree over E_ref) and Z_e (:func:`standardised_sum`); J* from the outcome table of the first
  component (:func:`read_j_star`).

Files read by :func:`build` (through ``pinning.pinned_path`` where the design-input table lists them, each once):

* ``{TABLES}/design_blocks.csv`` (donors, weights, n_jk);
* ``{OUT}/design_sets/membership.parquet`` and ``{OUT}/design_sets/immune/{blocks, edge_states,
  edge_state_blocks}.parquet`` (E_ref, E1 and the passing blocks of every edge-state);
* ``{OUT}/pseudotime/<lineage>/gene_temporal.parquet`` (the screen) and ``cells.parquet`` (columns donor and
  state: the lineage-state counts of the split rule), for the two primary lineages;
* ``{OUT}/marginals/immune/dataset_genes.parquet`` (columns ensembl_id, detection, mean_x);
* ``{TABLES}/sim_cond_switch_outcomes.csv`` (J*).

Readings, where the texts leave a choice:

* the stored membership list holds no E2: E2 is built here, from the E_ref rows of the list and the screen of each
  lineage; E1(J) is recomputed from the passing blocks of the edge-states and must equal the E1 rows of the list;
* 'log mean' is the column ``mean_x`` of the dataset-level gene table (the mean over the in-cap analysis cells of
  log1p of the counts per 10,000);
* Z_e: the log mean of the TF and that of the target are each standardised over the edges of the set (every
  edge counts once; mean and SD with divisor n), summed, and the sum is standardised the same way;
* the degrees of an edge subset are those of its own subgraph; quantiles are linear between order statistics;
* the lineage states are those of ``leadlag.lineages``, in its order; a lineage cell of a donor that is not an
  analysis donor is refused (there is none);
* a state term of the split rule is named ``analysis|<state>`` or ``<lineage>|<state>``.

Not built here (application stage): the per-half pseudotimes, the lineage usability of the splits, the E4 of the
DoRothEA and TRRUST sensitivities, and the stored tables of the stage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.assoc import splits as sp
from sagmb.assoc import streams

DATASET = "immune"
STRATUM = "3p"                              # the 10x 3' stratum of design_blocks.csv
J_CANDIDATES = (5, 8, 12, 16)               # the J_min candidates of cond.j_min_rule
MIN_STATES = 2                              # a pair is in E1 with at least 2 eligible states
LINEAGES = streams.LINEAGES                 # the primary lineages, in the order of leadlag.lineages
N_SPLITS = streams.N_SPLITS
E_REF, E1 = "E_ref", "E1"                   # set names of the stored membership list
ANALYSIS = "analysis"                       # prefix of the analysis-state terms of the split rule
TERM_JOIN = "|"
COVARIATES = ("log_mean_tf", "detection_tf", "log_mean_target", "detection_target", "tf_out_degree",
              "target_in_degree")
SUBSETS = ("all", "one_lineage", "both_lineages") + tuple(f"{lin}_only" for lin in LINEAGES)
DEGREE_STATS = ("min", "q25", "median", "q75", "q90", "max", "mean")
_SCREEN = common.PRESPECIFIED["leadlag"]["evaluability_screen"]
SCREEN_DETECTION = Fraction(str(_SCREEN["detection_primary"]))      # 1/10: n_nonzero x 10 >= n_cells
SCREEN_R2 = float(_SCREEN["r2_t_min"])                              # 0.01

BLOCK_COLUMNS = ["dataset", "donor", "state", "stratum", "n_in_cap", "eligible", "regime_eligible"]
TEMPORAL_COLUMNS = ["ensembl_id", "is_tf", "n_nonzero", "n_cells", "r2_t"]
CELL_COLUMNS = ["donor", "state"]
GENE_COLUMNS = ["ensembl_id", "detection", "mean_x"]


# ----------------------------------------------------------------------------
# Objects
# ----------------------------------------------------------------------------


def _frozen(a, dtype) -> np.ndarray:
    out = np.array(a, dtype=dtype)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class EdgeSet:
    """E4 at one J candidate (arrays are read-only; n edges, L primary lineages, S_a analysis states, D donors).

    ``edge``: int64 ``(n,)``, the row of each pair in the E_ref list (ascending, so the pairs are sorted by TF id,
    then target id).  ``tf_id`` and ``target_id``: the Ensembl ids, ``(n,)``.  ``tf`` and ``tg``: int64 ``(n,)``,
    the position of the TF in ``tf_ids`` and of the target in ``target_ids`` (the distinct ids of the set, each
    in code-point order).  ``lineage``: bool ``(n, L)``, the lineage set of each edge.  ``K``: int64 ``(n,)``,
    the eligible states at this J.  ``elig``: bool ``(n, S_a, D)``: the state is eligible for the edge at this J
    and the donor has a passing label block of it for the edge.  ``cov``: float ``(n, 6)`` in the order of
    :data:`COVARIATES`; ``Z``: float ``(n,)``.
    """
    J: int
    edge: np.ndarray
    tf_id: np.ndarray
    target_id: np.ndarray
    tf: np.ndarray
    tg: np.ndarray
    tf_ids: tuple[str, ...]
    target_ids: tuple[str, ...]
    lineage: np.ndarray
    K: np.ndarray
    elig: np.ndarray
    cov: np.ndarray
    Z: np.ndarray

    def __post_init__(self):
        for name, dtype in (("edge", np.int64), ("tf", np.int64), ("tg", np.int64), ("K", np.int64),
                            ("tf_id", object), ("target_id", object), ("lineage", bool), ("elig", bool),
                            ("cov", np.float64), ("Z", np.float64)):
            object.__setattr__(self, name, _frozen(getattr(self, name), dtype))

    @property
    def n(self) -> int:
        return len(self.edge)

    @property
    def n_T(self) -> int:
        return len(self.tf_ids)

    @property
    def n_G(self) -> int:
        return len(self.target_ids)

    def subset(self, name: str) -> np.ndarray:
        """bool ``(n,)``: the edges of a lineage-set class of :data:`SUBSETS`."""
        return lineage_subset(self.lineage, name)

    def sizes(self, name: str = "all") -> dict:
        """:func:`sizes` of the edges of a lineage-set class."""
        keep = self.subset(name)
        return sizes(self.tf[keep], self.tg[keep])


@dataclass(frozen=True, eq=False)
class Splits:
    """The application splits: ``order`` int64 ``(R, D)`` (the donors of each split in the order taken),
    ``half`` int8 ``(R, D)`` (1 or 2), ``W`` float ``(R, 2)`` (the half weights) and ``ties`` int64 ``(R,)``, the
    donors of each split, other than the first of its order, that an exact tie of the imbalance placed (the first
    donor always ties, and goes to half 1)."""
    order: np.ndarray
    half: np.ndarray
    W: np.ndarray
    ties: np.ndarray

    def __post_init__(self):
        for name, dtype in (("order", np.int64), ("half", np.int8), ("W", np.float64), ("ties", np.int64)):
            object.__setattr__(self, name, _frozen(getattr(self, name), dtype))


@dataclass(frozen=True, eq=False)
class Design:
    """The design quantities of C4 (arrays are read-only).

    ``donors``: the analysis donors in the string order of their ids (the code of a donor is its position);
    ``states``: the analysis states, sorted; ``cells``: int64 ``(D,)``, the in-cap analysis cells of each donor;
    ``w`` = cells / their total; ``n_jk``: int64 ``(D, S_a)``.  ``lineage_states`` and ``lineage_counts``: per
    primary lineage its states and the int64 ``(D, S_l)`` cells of each donor in them.  ``split_counts``: int64
    ``(D, S)``, the count matrix of the split rule, with the names ``split_states`` of its S state terms (the
    analysis states, then the states of each lineage).  ``n_eref``: the E_ref pairs; ``e1``: per J the pairs, TFs
    and targets of E1; ``screen``: per lineage the counts of :func:`screen` and the pairs, TFs and targets of its
    E2; ``e2_union`` and ``e2_both``: the E_ref pairs in the E2 of a lineage and of both.  ``e4``: per J the
    :class:`EdgeSet`.  ``j_star``: the J_min outcome of the first component.  ``splits``: the application splits.
    ``files``: (role, listed path) of each file read.
    """
    donors: tuple[str, ...]
    states: tuple[str, ...]
    cells: np.ndarray
    w: np.ndarray
    n_jk: np.ndarray
    lineages: tuple[str, ...]
    lineage_states: tuple[tuple[str, ...], ...]
    lineage_counts: tuple[np.ndarray, ...]
    split_states: tuple[str, ...]
    split_counts: np.ndarray
    n_eref: int
    e1: dict
    screen: dict
    e2_union: int
    e2_both: int
    e4: dict
    j_star: int
    splits: Splits
    files: tuple[tuple[str, str], ...] = field(default=())

    def __post_init__(self):
        for name, dtype in (("cells", np.int64), ("w", np.float64), ("n_jk", np.int64), ("split_counts", np.int64)):
            object.__setattr__(self, name, _frozen(getattr(self, name), dtype))
        object.__setattr__(self, "lineage_counts", tuple(_frozen(c, np.int64) for c in self.lineage_counts))

    @property
    def D(self) -> int:
        return len(self.donors)

    @property
    def e4_sizes(self) -> dict[int, int]:
        """|E4(J)| at every J candidate."""
        return {J: es.n for J, es in self.e4.items()}


# ----------------------------------------------------------------------------
# Donors, weights and state counts (assoc.splits, sim.assoc_structure)
# ----------------------------------------------------------------------------


def _flag(x) -> np.ndarray:
    """A true/false column of a stored table as a boolean array (True only for True or the text 'True')."""
    s = pd.Series(x)
    if s.dtype == bool:
        return s.to_numpy()
    return s.astype(str).str.strip().str.lower().eq("true").to_numpy()


def _count_table(rows: np.ndarray, cols: np.ndarray, values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape, dtype=np.int64)
    np.add.at(out, (rows, cols), values)
    return out


def donor_design(blocks: pd.DataFrame, dataset: str = DATASET) -> tuple[tuple[str, ...], tuple[str, ...], np.ndarray]:
    """(donors, states, n_jk) from the rows of design_blocks.csv: the eligible, regime-eligible 10x 3' blocks of
    ``dataset``; the donors and the states with such a block, each in code-point order; n_jk = the in-cap cells
    of donor j in state k, int64 ``(D, S_a)``."""
    keep = ((blocks["dataset"] == dataset).to_numpy() & (blocks["stratum"] == STRATUM).to_numpy()
            & _flag(blocks["eligible"]) & _flag(blocks["regime_eligible"]))
    b = blocks[keep]
    if not len(b):
        raise ValueError(f"{dataset}: design_blocks.csv has no eligible, regime-eligible 10x 3' block")
    donor, state = b["donor"].astype(str).to_numpy(), b["state"].astype(str).to_numpy()
    donors, states = tuple(sorted(set(donor.tolist()))), tuple(sorted(set(state.tolist())))
    d_code, s_code = {d: i for i, d in enumerate(donors)}, {s: i for i, s in enumerate(states)}
    n_jk = _count_table(np.array([d_code[d] for d in donor]), np.array([s_code[s] for s in state]),
                        b["n_in_cap"].to_numpy(np.int64), (len(donors), len(states)))
    return donors, states, n_jk


def donor_weights(cells) -> np.ndarray:
    """w_j = the donor's cells over their total."""
    c = np.asarray(cells, dtype=np.int64)
    if (c < 0).any() or c.sum() <= 0:
        raise ValueError("donor weights need non-negative cell counts with a positive total")
    return c / c.sum()


def kish(w) -> float:
    """The Kish effective number of donors, (sum w)^2 / sum w^2."""
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / (w ** 2).sum())


def lineage_state_counts(cells: pd.DataFrame, donors: tuple[str, ...], states: tuple[str, ...]) -> np.ndarray:
    """The donor x lineage-state counts of the split rule: the rows of a lineage's cell table (columns donor,
    state) per analysis donor and lineage state, int64 ``(D, S_l)``.  A row of another state, or of a donor that
    is not an analysis donor, is refused."""
    donor, state = cells["donor"].astype(str).to_numpy(), cells["state"].astype(str).to_numpy()
    d_code, s_code = {d: i for i, d in enumerate(donors)}, {s: i for i, s in enumerate(states)}
    other = sorted(set(donor.tolist()) - set(d_code))
    if other:
        raise ValueError(f"lineage cells of donors that are not analysis donors: {other}")
    unknown = sorted(set(state.tolist()) - set(s_code))
    if unknown:
        raise ValueError(f"lineage cells of states that the lineage does not have: {unknown}")
    return _count_table(np.array([d_code[d] for d in donor], dtype=np.int64),
                        np.array([s_code[s] for s in state], dtype=np.int64),
                        np.ones(len(donor), dtype=np.int64), (len(donors), len(states)))


def split_counts(states: tuple[str, ...], n_jk: np.ndarray, lineages: tuple[str, ...],
                 lineage_states: tuple[tuple[str, ...], ...], lineage_counts: tuple[np.ndarray, ...]
                 ) -> tuple[tuple[str, ...], np.ndarray]:
    """(names, counts) of the state terms of the split rule: one term per analysis state (``analysis|<state>``)
    and one per state of each primary lineage (``<lineage>|<state>``), a state in both lists entering twice, each
    with its own counts; counts int64 ``(D, S)``."""
    names = [f"{ANALYSIS}{TERM_JOIN}{s}" for s in states]
    for lin, sts in zip(lineages, lineage_states):
        names += [f"{lin}{TERM_JOIN}{s}" for s in sts]
    return tuple(names), np.concatenate([np.asarray(n_jk, dtype=np.int64)]
                                        + [np.asarray(c, dtype=np.int64) for c in lineage_counts], axis=1)


def application_splits(counts: np.ndarray, cells: np.ndarray, n_splits: int = N_SPLITS) -> Splits:
    """The application splits r = 0..n_splits-1 (``assoc.splits``): the donor order of split r is drawn from the
    generator of ``assoc.split.r<rr>`` (the donors in the string order of their ids, permuted), the donors are
    split by the exact rule on the state counts ``counts`` ``(D, S)``, and W_h is the half's share of ``cells``,
    the in-cap analysis cells of each donor."""
    D = np.asarray(counts).shape[0]
    order, half, ties = [], [], []
    for r in range(n_splits):
        o = sp.draw_order(common.rng(streams.split(r)), D)
        steps: list = []
        half.append(sp.split_reference(o, counts, steps=steps))
        order.append(o)
        ties.append(sum(reason in (sp.TIE_DRAWS, sp.TIE_HALF1) for _, _, reason in steps[1:]))
    half = np.array(half, dtype=np.int8)
    return Splits(order=np.array(order), half=half, W=sp.half_weights(half, np.asarray(cells, dtype=np.int64)),
                  ties=np.array(ties))


# ----------------------------------------------------------------------------
# E1: the edge-states and their donors (shared.edge_sets)
# ----------------------------------------------------------------------------


def reference_pairs(membership: pd.DataFrame, dataset: str = DATASET) -> tuple[np.ndarray, np.ndarray]:
    """(tf, target): the Ensembl ids of the E_ref pairs of ``dataset`` in the order of the stored membership list;
    an *edge* is a row of this list."""
    m = membership[(membership["dataset"] == dataset).to_numpy() & (membership["set"] == E_REF).to_numpy()]
    tf, target = m["tf"].astype(str).to_numpy(object), m["target"].astype(str).to_numpy(object)
    if not len(tf) or len(set(zip(tf.tolist(), target.tolist()))) != len(tf):
        raise ValueError(f"{dataset}: the membership list needs distinct E_ref pairs, and at least one")
    return tf, target


def listed_e1(membership: pd.DataFrame, J: int, dataset: str = DATASET) -> set[tuple[str, str]]:
    """The pairs of E1 at J_min = J in the stored membership list."""
    j_min = pd.to_numeric(membership["j_min"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    m = membership[(membership["dataset"] == dataset).to_numpy() & (membership["set"] == E1).to_numpy()
                   & (j_min == J)]
    return set(zip(m["tf"].astype(str).tolist(), m["target"].astype(str).tolist()))


def edge_state_donors(edge_states: pd.DataFrame, edge_state_blocks: pd.DataFrame, set_blocks: pd.DataFrame,
                      donors: tuple[str, ...], states: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(es_edge, es_state, has): per stored edge-state its edge (row of the E_ref list), the code of its state in
    ``states`` and, bool ``(n_es, D)``, the donors with a passing label block.

    The passing blocks of edge-state i are the rows ``block_start`` to ``block_start + n_blocks`` of
    ``edge_state_blocks``; a block belongs to the donor and state that ``set_blocks`` (columns block, donor_id,
    state) gives it.  Refused: a block of an unknown donor, or of another state than its edge-state.
    """
    d_code, s_code = {d: i for i, d in enumerate(donors)}, {s: i for i, s in enumerate(states)}
    es_edge = edge_states["edge"].to_numpy(np.int64)
    es_names = edge_states["state"].astype(str).tolist()
    if set(es_names) - set(s_code):
        raise ValueError(f"edge-states of states that are not analysis states: {sorted(set(es_names) - set(s_code))}")
    es_state = np.array([s_code[s] for s in es_names], dtype=np.int64)
    start, n_blocks = edge_states["block_start"].to_numpy(np.int64), edge_states["n_blocks"].to_numpy(np.int64)
    listed = edge_state_blocks["block"].to_numpy(np.int64)
    if len(start) and ((start < 0).any() or (start + n_blocks).max() > len(listed)):
        raise ValueError("the edge-states point outside the list of their passing blocks")
    block = set_blocks["block"].to_numpy(np.int64)
    size = int(max(block.max(initial=-1), listed.max(initial=-1))) + 1
    block_donor, block_state = np.full(size, -1, dtype=np.int64), np.full(size, -1, dtype=np.int64)
    block_donor[block] = [d_code.get(d, -1) for d in set_blocks["donor_id"].astype(str)]
    block_state[block] = [s_code.get(s, -1) for s in set_blocks["state"].astype(str)]
    row = np.repeat(np.arange(len(es_edge)), n_blocks)
    passing = listed[np.repeat(start, n_blocks) + np.arange(len(row)) - np.repeat(np.cumsum(n_blocks) - n_blocks,
                                                                                 n_blocks)]
    if (block_donor[passing] < 0).any():
        raise ValueError("a passing block of an edge-state belongs to no analysis donor")
    if (block_state[passing] != es_state[row]).any():
        raise ValueError("a passing block of an edge-state is a block of another state")
    has = np.zeros((len(es_edge), len(donors)), dtype=bool)
    has[row, block_donor[passing]] = True
    return es_edge, es_state, has


def e1_members(n_edges: int, es_edge: np.ndarray, has: np.ndarray, J: int) -> tuple[np.ndarray, np.ndarray]:
    """(member, eligible) at J_min = J: per edge-state, at least J donors have a passing block; per edge, at least
    2 eligible states (E1).  bool ``(n_edges,)`` and bool ``(n_es,)``."""
    eligible = has.sum(axis=1) >= int(J)
    return np.bincount(es_edge[eligible], minlength=n_edges) >= MIN_STATES, eligible


# ----------------------------------------------------------------------------
# E2: the evaluability screen of a lineage (assoc.e4)
# ----------------------------------------------------------------------------


def screen(gene_temporal: pd.DataFrame) -> tuple[set[str], dict[str, int]]:
    """The genes that pass the evaluability screen of a lineage, and the screen counts.

    ``gene_temporal``: one row per evaluation gene of the lineage (ensembl_id, is_tf, n_nonzero, n_cells, r2_t).
    A gene is detected when n_nonzero / n_cells >= 0.10, compared in integers (n_nonzero x 10 >= n_cells), and
    passes the screen when it is detected and r2_t >= 0.01 (a missing r2_t does not pass).  Counts:
    ``n_tf_detected``, ``n_tf_kept`` (listed TFs), ``n_gene_detected``, ``n_gene_kept`` (all evaluation genes).
    """
    ids = gene_temporal["ensembl_id"].astype(str).to_numpy()
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("the gene table of a lineage needs distinct Ensembl ids")
    nz, nc = gene_temporal["n_nonzero"].to_numpy(np.int64), gene_temporal["n_cells"].to_numpy(np.int64)
    detected = (nc > 0) & (nz * SCREEN_DETECTION.denominator >= SCREEN_DETECTION.numerator * nc)
    with np.errstate(invalid="ignore"):
        kept = detected & (gene_temporal["r2_t"].to_numpy(dtype=float) >= SCREEN_R2)
    tf = _flag(gene_temporal["is_tf"])
    return set(ids[kept].tolist()), {"n_tf_detected": int((detected & tf).sum()), "n_tf_kept": int((kept & tf).sum()),
                                     "n_gene_detected": int(detected.sum()), "n_gene_kept": int(kept.sum())}


def e2_members(ref_tf: np.ndarray, ref_target: np.ndarray, kept: set[str]) -> np.ndarray:
    """bool per E_ref pair: both genes pass the screen of the lineage (a product of two one-gene indicators)."""
    return (np.fromiter((g in kept for g in ref_tf.tolist()), dtype=bool, count=len(ref_tf))
            & np.fromiter((g in kept for g in ref_target.tolist()), dtype=bool, count=len(ref_target)))


# ----------------------------------------------------------------------------
# Sizes and covariates
# ----------------------------------------------------------------------------


def _codes(ids: np.ndarray) -> tuple[tuple[str, ...], np.ndarray]:
    """The distinct ids in code-point order and the position of each entry among them."""
    names = tuple(sorted(set(ids.tolist())))
    pos = {g: i for i, g in enumerate(names)}
    return names, np.array([pos[g] for g in ids.tolist()], dtype=np.int64)


def pair_counts(codes) -> int:
    """sum over the nodes of n (n - 1), n the number of edges of the node: P_T for TF codes, P_G for target
    codes (the ordered pairs of distinct edges that share the node)."""
    n = np.bincount(np.asarray(codes, dtype=np.int64))
    return int((n * (n - 1)).sum())


def lineage_subset(lineage: np.ndarray, name: str) -> np.ndarray:
    """bool ``(n,)``: the edges of a lineage-set class: ``all``; ``one_lineage`` and ``both_lineages`` (the size
    of the lineage set); ``<lineage>_only`` (in the order of :data:`LINEAGES`)."""
    lineage = np.asarray(lineage, dtype=bool)
    size = lineage.sum(axis=1)
    if name == "all":
        return np.ones(len(lineage), dtype=bool)
    if name == "one_lineage":
        return size == 1
    if name == "both_lineages":
        return size == 2
    for i, lin in enumerate(LINEAGES):
        if name == f"{lin}_only":
            return lineage[:, i] & (size == 1)
    raise ValueError(f"a lineage-set class is one of {SUBSETS}, not {name!r}")


def degree_summary(degree) -> dict[str, float]:
    """min, q25, median, q75, q90, max and mean of the degrees of the nodes with an edge (:data:`DEGREE_STATS`;
    quantiles linear between order statistics); empty for no node."""
    d = np.asarray(degree, dtype=float)
    d = d[d > 0]
    if not len(d):
        return {}
    q = np.quantile(d, [0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
    return dict(zip(DEGREE_STATS, [float(v) for v in q] + [float(d.mean())]))


def sizes(tf, tg) -> dict:
    """The sizes of an edge set given the TF and target code of each edge: ``n_edges``, ``n_tfs``, ``n_targets``,
    ``P_T``, ``P_G``, and the summaries ``tf_out_degree`` and ``target_in_degree`` (:func:`degree_summary`) of
    the degrees within the set."""
    tf, tg = np.asarray(tf, dtype=np.int64), np.asarray(tg, dtype=np.int64)
    out_deg, in_deg = np.bincount(tf), np.bincount(tg)          # empty for an empty set
    return {"n_edges": int(len(tf)), "n_tfs": int((out_deg > 0).sum()), "n_targets": int((in_deg > 0).sum()),
            "P_T": pair_counts(tf), "P_G": pair_counts(tg),
            "tf_out_degree": degree_summary(out_deg), "target_in_degree": degree_summary(in_deg)}


def size_table(design: Design) -> pd.DataFrame:
    """The sizes of ``assoc.e4``: one row per J candidate and lineage-set class (:data:`SUBSETS`), with the columns
    J, subset, n_edges, n_tfs, n_targets, P_T, P_G and ``tf_out_degree_<stat>``, ``target_in_degree_<stat>`` for
    the statistics of :data:`DEGREE_STATS`."""
    rows = []
    for J, es in design.e4.items():
        for name in SUBSETS:
            s = es.sizes(name)
            row = {"J": J, "subset": name, **{k: s[k] for k in ("n_edges", "n_tfs", "n_targets", "P_T", "P_G")}}
            for side in ("tf_out_degree", "target_in_degree"):
                row.update({f"{side}_{stat}": s[side].get(stat, np.nan) for stat in DEGREE_STATS})
            rows.append(row)
    return pd.DataFrame(rows)


def standardise(x) -> np.ndarray:
    """(x - mean) / SD over the entries of ``x``, SD with divisor n; zeros when the SD is 0."""
    x = np.asarray(x, dtype=float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def standardised_sum(log_mean_tf, log_mean_target) -> np.ndarray:
    """Z_e of ``sim.assoc_structure``: the log mean of the TF and that of the target, each standardised over the
    edges of the set (:func:`standardise`), summed, and the sum standardised over the edges."""
    return standardise(standardise(log_mean_tf) + standardise(log_mean_target))


def edge_set(J: int, ref_tf: np.ndarray, ref_target: np.ndarray, in_e2: np.ndarray, es_edge: np.ndarray,
             es_state: np.ndarray, has: np.ndarray, n_states: int, genes: pd.DataFrame) -> EdgeSet:
    """E4 at J_min = J with its design quantities.

    ``ref_tf``, ``ref_target``: the E_ref pairs; ``in_e2``: bool ``(n_ref, L)``, the pair passes the screen of
    each primary lineage; ``es_edge``, ``es_state``, ``has``: :func:`edge_state_donors`; ``n_states``: the number
    of analysis states; ``genes``: the dataset-level gene table (ensembl_id, detection, mean_x).  The out- and
    in-degree covariates are counted over all E_ref pairs.
    """
    n_ref = len(ref_tf)
    in_e1, eligible = e1_members(n_ref, es_edge, has, J)
    member = in_e1 & in_e2.any(axis=1)
    edge = np.flatnonzero(member)
    pos = np.full(n_ref, -1, dtype=np.int64)
    pos[edge] = np.arange(len(edge))
    keep = eligible & member[es_edge]
    elig = np.zeros((len(edge), n_states, has.shape[1]), dtype=bool)
    elig[pos[es_edge[keep]], es_state[keep]] = has[keep]
    tf_ids, tf = _codes(ref_tf[edge])
    target_ids, tg = _codes(ref_target[edge])

    g = genes.assign(ensembl_id=genes["ensembl_id"].astype(str)).drop_duplicates("ensembl_id").set_index("ensembl_id")
    missing = sorted((set(tf_ids) | set(target_ids)) - set(g.index))
    if missing:
        raise ValueError(f"{len(missing)} genes of E4 are not in the dataset-level gene table (first: {missing[0]})")
    all_tf, all_tf_code = _codes(ref_tf)
    all_tg, all_tg_code = _codes(ref_target)
    out_degree = dict(zip(all_tf, np.bincount(all_tf_code).tolist()))
    in_degree = dict(zip(all_tg, np.bincount(all_tg_code).tolist()))
    a, c = ref_tf[edge].tolist(), ref_target[edge].tolist()
    cov = np.column_stack([g["mean_x"].reindex(a).to_numpy(float), g["detection"].reindex(a).to_numpy(float),
                           g["mean_x"].reindex(c).to_numpy(float), g["detection"].reindex(c).to_numpy(float),
                           np.array([out_degree[x] for x in a], dtype=float),
                           np.array([in_degree[x] for x in c], dtype=float)]).reshape(len(edge), len(COVARIATES))
    if not np.isfinite(cov).all():
        raise ValueError("a covariate of an E4 edge is missing")
    return EdgeSet(J=int(J), edge=edge, tf_id=ref_tf[edge], target_id=ref_target[edge], tf=tf, tg=tg, tf_ids=tf_ids,
                   target_ids=target_ids, lineage=in_e2[edge], K=elig.any(axis=2).sum(axis=1), elig=elig, cov=cov,
                   Z=standardised_sum(cov[:, 0], cov[:, 2]) if len(edge) else np.zeros(0))


# ----------------------------------------------------------------------------
# J* of the first component (sim.assoc_structure)
# ----------------------------------------------------------------------------


def read_j_star(path: Path) -> int:
    """J*: the value of entry 1 (the J_min rule) in the outcome table of the first component's simulation."""
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    values = sorted(set(t.loc[t["entry"] == "1", "value"]))
    if len(values) != 1 or not values[0].isdigit() or int(values[0]) not in J_CANDIDATES:
        raise ValueError(f"{Path(path).name}: entry 1 does not give one J_min among {J_CANDIDATES} (found {values})")
    return int(values[0])


# ----------------------------------------------------------------------------
# Build from the stored files
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Sources:
    """Where the files are: the folder of the committed tables (design_blocks.csv, sim_cond_switch_outcomes.csv)
    and the output folder that holds ``design_sets/``, ``pseudotime/<lineage>/`` and ``marginals/immune/``.
    ``pinned``: the files that the design-input table lists are opened through ``pinning.pinned_path``."""
    tables: Path
    out: Path
    pinned: bool = True


def sources(tables: Path | None = None, out: Path | None = None) -> Sources:
    """The default locations (``common.TABLES``, ``common.OUT``), each replaceable; the files of a replaced
    location are read as they are, without the pinned-input reader."""
    return Sources(tables=Path(tables) if tables is not None else common.TABLES,
                   out=Path(out) if out is not None else common.OUT, pinned=tables is None and out is None)


# role -> (root, path under the root with {lineage}, listed in the design-input table)
FILES = {
    "blocks": ("TABLES", "design_blocks.csv", True),
    "outcomes": ("TABLES", "sim_cond_switch_outcomes.csv", False),
    "genes": ("OUT", f"marginals/{DATASET}/dataset_genes.parquet", True),
    "gene_temporal": ("OUT", "pseudotime/{lineage}/gene_temporal.parquet", True),
    "cells": ("OUT", "pseudotime/{lineage}/cells.parquet", True),
    "membership": ("OUT", "design_sets/membership.parquet", False),
    "set_blocks": ("OUT", f"design_sets/{DATASET}/blocks.parquet", False),
    "edge_states": ("OUT", f"design_sets/{DATASET}/edge_states.parquet", False),
    "edge_state_blocks": ("OUT", f"design_sets/{DATASET}/edge_state_blocks.parquet", False),
}


def _file(src: Sources, role: str, lineage: str = "") -> tuple[Path, tuple[str, str]]:
    """The file of a role and its record (role, listed path)."""
    root, rel, listed = FILES[role]
    rel = rel.format(lineage=lineage)
    path = (src.tables if root == "TABLES" else src.out) / rel
    if listed and src.pinned:
        from sagmb.data import pinning              # lazy: only a build on the stored files needs it
        path = pinning.pinned_path(path)
    return path, (role + (f".{lineage}" if lineage else ""), f"{{{root}}}/{rel}")


def build(src: Sources | None = None, n_splits: int = N_SPLITS) -> Design:
    """The design quantities of C4 from the stored files (module docstring), each file opened once."""
    src = src or sources()
    files: list[tuple[str, str]] = []

    def table(role: str, reader, lineage: str = ""):
        path, record = _file(src, role, lineage)
        files.append(record)
        return reader(path)

    donors, states, n_jk = donor_design(table("blocks", lambda p: pd.read_csv(p, usecols=BLOCK_COLUMNS)))
    cells = n_jk.sum(axis=1)

    membership = table("membership", pd.read_parquet)
    ref_tf, ref_target = reference_pairs(membership)
    set_blocks = table("set_blocks", lambda p: pd.read_parquet(p, columns=["block", "donor_id", "state", "n_in_cap"]))
    stored = donor_design(pd.DataFrame({"dataset": DATASET, "stratum": STRATUM, "eligible": True,
                                        "regime_eligible": True, "donor": set_blocks["donor_id"],
                                        "state": set_blocks["state"], "n_in_cap": set_blocks["n_in_cap"]}))
    if stored[:2] != (donors, states) or not np.array_equal(stored[2], n_jk):
        raise ValueError("the blocks of the stored edge sets are not the eligible, regime-eligible 10x 3' blocks "
                         "of design_blocks.csv")
    edge_states = table("edge_states", lambda p: pd.read_parquet(
        p, columns=["edge", "tf", "target", "state", "n_donors", "n_blocks", "block_start"]))
    es_edge, es_state, has = edge_state_donors(
        edge_states, table("edge_state_blocks", pd.read_parquet), set_blocks, donors, states)
    if ((es_edge < 0).any() or (es_edge >= len(ref_tf)).any()
            or not np.array_equal(ref_tf[es_edge], edge_states["tf"].astype(str).to_numpy(object))
            or not np.array_equal(ref_target[es_edge], edge_states["target"].astype(str).to_numpy(object))
            or not np.array_equal(has.sum(axis=1), edge_states["n_donors"].to_numpy(np.int64))):
        raise ValueError("the stored edge-states do not fit the E_ref list or their passing blocks")

    lineage_states = tuple(tuple(common.PRESPECIFIED["leadlag"]["lineages"][lin]["states"]) for lin in LINEAGES)
    in_e2 = np.zeros((len(ref_tf), len(LINEAGES)), dtype=bool)
    screens: dict = {}
    counts = []
    for i, lin in enumerate(LINEAGES):
        kept, screens[lin] = screen(table("gene_temporal", lambda p: pd.read_parquet(p, columns=TEMPORAL_COLUMNS),
                                          lin))
        in_e2[:, i] = e2_members(ref_tf, ref_target, kept)
        screens[lin].update(n_e2_pairs=int(in_e2[:, i].sum()), n_e2_tfs=len(set(ref_tf[in_e2[:, i]].tolist())),
                            n_e2_targets=len(set(ref_target[in_e2[:, i]].tolist())))
        counts.append(lineage_state_counts(table("cells", lambda p: pd.read_parquet(p, columns=CELL_COLUMNS), lin),
                                           donors, lineage_states[i]))

    genes = table("genes", lambda p: pd.read_parquet(p, columns=GENE_COLUMNS))
    e1, e4 = {}, {}
    for J in J_CANDIDATES:
        member, _ = e1_members(len(ref_tf), es_edge, has, J)
        pairs = set(zip(ref_tf[member].tolist(), ref_target[member].tolist()))
        if pairs != listed_e1(membership, J):
            raise ValueError(f"E1 at J_min = {J}, recomputed from the passing blocks, is not the stored list")
        e1[J] = (int(member.sum()), len(set(ref_tf[member].tolist())), len(set(ref_target[member].tolist())))
        e4[J] = edge_set(J, ref_tf, ref_target, in_e2, es_edge, es_state, has, len(states), genes)

    names, matrix = split_counts(states, n_jk, LINEAGES, lineage_states, tuple(counts))
    j_star = table("outcomes", read_j_star)
    return Design(donors=donors, states=states, cells=cells, w=donor_weights(cells), n_jk=n_jk, lineages=LINEAGES,
                  lineage_states=lineage_states, lineage_counts=tuple(counts), split_states=names,
                  split_counts=matrix, n_eref=len(ref_tf), e1=e1, screen=screens,
                  e2_union=int(in_e2.any(axis=1).sum()), e2_both=int(in_e2.all(axis=1).sum()), e4=e4, j_star=j_star,
                  splits=application_splits(matrix, cells, n_splits), files=tuple(files))
