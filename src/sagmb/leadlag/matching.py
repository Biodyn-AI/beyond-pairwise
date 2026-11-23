"""Matched controls of targets and decoys of TFs for the lead-lag global test.

Keys followed: ``leadlag.matching`` (reference set, bins, pools, the ladder, shortfalls, what is reported),
``leadlag.control_pools`` (the joint bin), ``leadlag.direction_controls`` (the decoys are the direction controls:
there is no separate draw), ``shared.control_permutation_unit`` (matching is gene-level: one matched set per target
gene, used in all of its pairs), ``shared.control_exclusion_references`` (the excluded reference targets of a TF,
which the caller passes), ``shared.control_matching`` (the level of every unit and the re-use of a gene across
units are recorded), the half-rise sensitivity of ``leadlag.sensitivities`` and the sentences of
``sim.leadlag_m10`` on controls and decoys of a simulated dataset.

Everything here is a pure function of tables.  Nothing reads a file or builds a stream label: the caller passes
one ``numpy.random.Generator`` for the controls and one for the decoys.

Input
-----
* The per-gene table of the **reference set** of one analysis: every E gene that passes the evaluability screen
  of the analysis, TFs included (the caller applies the screen).  A ``pandas.DataFrame`` or any mapping of column
  name to array, with the columns ``ensembl_id`` (text; it breaks every tie), ``is_tf``, ``detect_frac``,
  ``mean_log``, ``r2_t``, ``cls`` (the monotonicity class: the codes 1 = monotone, 0 = landmark, -1 = undefined,
  or the labels 'monotone', 'landmark', 'undefined', or booleans with True = monotone), ``q`` (the half-rise
  position; read only where the gene has a net change) and ``net_change`` (False = the category 'no net
  change').  The last three come from the full-data lattice curve of the gene.  The class is matched as a
  category at every level, so a gene of undefined class (a flat lattice curve, which the R2_t screen leaves out)
  could only be matched with genes of undefined class.
* The analysed pair set: TF ids and target ids, both genes in the table.
* For every TF of the pair set, the ids of its reference targets that pools exclude (in a simulation: its targets
  in the simulated graph).  Ids outside the table are ignored.

Definitions
-----------
* **Ranks and bins.**  The ordinal rank of a variable over the reference set is the position 0..N-1 in the order
  by (value, gene id).  The k-quantile bin is ``(k * rank) // N`` (k = 10, 5, 3), so bins differ in size by at
  most one gene.  The half-rise bin is -1 for 'no net change' and otherwise the same bin of q cut over the
  reference-set genes with a net change.
* **Pools.**  The pool of a target g: the non-TF reference-set genes other than g outside the excluded reference
  targets of every TF of g in the pair set.  The pool of a TF a: the non-TF reference-set genes (other than a)
  outside a's excluded reference targets and outside the matched sets (the target and its controls) of a's
  targets in the pair set.  Another target can be a control or a decoy when no rule above excludes it.
* **Ladder.**  A target gets ``m`` controls and a TF ``r`` decoys from the finest level that holds enough pool
  genes:

  - level 0: the joint bin of detection decile, mean decile, R2_t decile and monotonicity class; decoys also the
    half-rise bin (decile form);
  - level 1 and level 2: the same with quintiles and with terciles (the half-rise bin of the decoys is coarsened
    with the other variables);
  - level 3: the monotonicity class (decoys: also the two-valued half-rise category, net change or not), with the
    m (r) pool genes nearest in the L1 distance of percentile ranks, that is the sum over detection, mean and
    R2_t of |rank difference| / N, ties by gene id.

  At levels 0 to 2 the genes are drawn uniformly without replacement; level 3 takes no draw.  A unit with fewer
  than m (r) pool genes at level 3 takes all of them; with none, its pairs leave the global test and are counted.
  A unit with fewer than 5 pool genes at level 0 is flagged.
* **Half-rise sensitivity** (``halfrise_controls=True``): the controls are also matched on the target's half-rise
  category in its quintile form (no net change, or the quintile of q) at every level, level 3 included.  The
  decoys are unchanged.

Order of the draws
------------------
A result is a function of the tables and of the two generators alone.  Targets are visited in ascending gene id;
each target matched at level 0, 1 or 2 takes exactly one call ``rng_controls.choice(c, size=m, replace=False)``,
c being its number of candidates at that level and the drawn positions counting the candidates in ascending gene
id.  A target at level 3 takes no call.  Then the TFs are visited in ascending gene id with ``rng_decoys`` in the
same way.  The decoys depend on the controls through the pools, so the controls are always drawn first.

Output
------
:func:`match` returns a :class:`Matching`: per target its controls, level and flags; per TF its decoys, level and
flags; per pair whether it stays in the global test; counts; the distribution of levels and the standardised mean
differences of the matching variables (targets against controls, TFs against decoys).  Gene indices in the output
are row numbers of the input table; matched genes are listed in ascending gene id and padded with -1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import sparse

COL_ID = "ensembl_id"
COL_TF = "is_tf"
COL_DETECTION = "detect_frac"
COL_MEAN = "mean_log"
COL_R2 = "r2_t"
COL_CLASS = "cls"
COL_Q = "q"
COL_NET = "net_change"
RANK_COLUMNS = (COL_DETECTION, COL_MEAN, COL_R2)     # the three ranked variables, in the order of every (N, 3) array

MONOTONE, LANDMARK, UNDEFINED = 1, 0, -1          # class codes, those of the curve module
CLASS_NAMES = {MONOTONE: "monotone", LANDMARK: "landmark", UNDEFINED: "undefined"}
N_CLASSES = len(CLASS_NAMES)

K_LEVELS = (10, 5, 3)          # deciles, quintiles, terciles: levels 0, 1, 2 of the ladder
N_LEVELS = 4
HALFRISE_K = 5                 # the quintile form of the half-rise category (half-rise sensitivity)
NO_NET_CHANGE = -1             # half-rise bin of a gene with 'no net change'
M_CONTROLS = 3                 # controls per target (20 in the literature row)
R_DECOYS = 3                   # decoys per TF
FEW_POOL = 5                   # flag: fewer pool genes than this at level 0


# ----------------------------------------------------------------------------
# Ranks and bins
# ----------------------------------------------------------------------------


def _ids(gene_id) -> np.ndarray:
    return np.asarray(gene_id).astype(str)


def _rank_in_order(values: np.ndarray, by_id: np.ndarray) -> np.ndarray:
    """Ordinal ranks of ``values`` with ties in the order ``by_id`` (the rows in ascending gene id)."""
    by_value = by_id[np.argsort(values[by_id], kind="stable")]
    rank = np.empty(values.size, dtype=np.int64)
    rank[by_value] = np.arange(values.size)
    return rank


def ordinal_rank(values, gene_id) -> np.ndarray:
    """Ordinal ranks 0..N-1 of ``values`` (N,), ties by gene id in text order.  Returns int64 (N,)."""
    v = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(v)):
        raise ValueError("ordinal_rank needs finite values")
    return _rank_in_order(v, np.argsort(_ids(gene_id), kind="stable"))


def quantile_bin(rank, n: int, k: int) -> np.ndarray:
    """Bin 0..k-1 of an ordinal rank 0..n-1: ``(k * rank) // n`` (deciles k = 10, quintiles 5, terciles 3)."""
    return (k * np.asarray(rank, dtype=np.int64)) // int(n)


def class_codes(values) -> np.ndarray:
    """Monotonicity classes as int8 codes (1 monotone, 0 landmark, -1 undefined) from codes, labels or booleans."""
    a = np.asarray(values)
    if a.dtype == bool:
        return np.where(a, MONOTONE, LANDMARK).astype(np.int8)
    if a.dtype.kind in "iu":
        if not np.all(np.isin(a, list(CLASS_NAMES))):
            raise ValueError(f"class codes must be among {sorted(CLASS_NAMES)}")
        return a.astype(np.int8)
    if a.dtype.kind in "OUS":
        labels = a.astype(str)
        codes = np.full(labels.shape, -2, dtype=np.int8)
        for code, name in CLASS_NAMES.items():
            codes[labels == name] = code
        if np.any(codes == -2):
            raise ValueError(f"class labels must be among {sorted(CLASS_NAMES.values())}")
        return codes
    raise ValueError("the monotonicity class must be given as codes, labels or booleans")


@dataclass(frozen=True)
class Bins:
    """Ranks and bins of a reference set of N genes, in the row order of its table.

    ``order`` (N,): the rows in ascending gene id.  ``rank`` (N, 3): ordinal ranks of detection, mean and R2_t.
    ``bins[k]`` (N, 3) for k = 10, 5, 3: their k-quantile bins.  ``half_rise[k]`` (N,): the half-rise bin, -1 for
    'no net change'.  ``cls`` (N,) int8 class codes.  ``net_change``, ``is_tf`` (N,) bool.  ``gene_id`` (N,) str.
    """

    gene_id: np.ndarray
    order: np.ndarray
    rank: np.ndarray
    bins: dict
    half_rise: dict
    cls: np.ndarray
    net_change: np.ndarray
    is_tf: np.ndarray

    @property
    def n(self) -> int:
        return int(self.order.size)

    @property
    def monotone(self) -> np.ndarray:
        """(N,) bool: the gene is of the monotone class."""
        return self.cls == MONOTONE

    @property
    def decile(self) -> np.ndarray:
        return self.bins[10]

    @property
    def quintile(self) -> np.ndarray:
        return self.bins[5]

    @property
    def tercile(self) -> np.ndarray:
        return self.bins[3]

    def frame(self) -> pd.DataFrame:
        """The matching table, one row per gene in ascending gene id: integers and labels only."""
        cols: dict = {COL_ID: self.gene_id, COL_TF: self.is_tf}
        for j, name in enumerate(RANK_COLUMNS):
            cols[f"rank_{name}"] = self.rank[:, j]
            for k in K_LEVELS:
                cols[f"bin{k}_{name}"] = self.bins[k][:, j]
        cols[COL_CLASS] = np.array([CLASS_NAMES[int(c)] for c in self.cls], dtype=object)
        cols[COL_NET] = self.net_change
        for k in K_LEVELS:
            cols[f"bin{k}_{COL_Q}"] = self.half_rise[k]
        return pd.DataFrame(cols).iloc[self.order].reset_index(drop=True)


def reference_bins(table) -> Bins:
    """Ranks, deciles, quintiles, terciles and half-rise bins of the reference set (``leadlag.matching``).

    ``table``: the per-gene table of the module docstring (N rows).  Raises ``ValueError`` for repeated gene ids,
    a non-finite detection, mean or R2_t, or a non-finite half-rise position of a gene with a net change.
    """
    ids = _ids(table[COL_ID])
    n = ids.size
    by_id = np.argsort(ids, kind="stable")
    if n > 1 and np.any(ids[by_id][1:] == ids[by_id][:-1]):
        raise ValueError("gene ids of the reference set must be unique")
    values = np.column_stack([np.asarray(table[c], dtype=float) for c in RANK_COLUMNS]).reshape(n, 3)
    if not np.all(np.isfinite(values)):
        raise ValueError("detection, mean and R2_t of the reference set must be finite")
    net = np.asarray(table[COL_NET]).astype(bool)
    q = np.asarray(table[COL_Q], dtype=float)
    if not np.all(np.isfinite(q[net])):
        raise ValueError("a gene with a net change needs a finite half-rise position")

    rank = np.column_stack([_rank_in_order(values[:, j], by_id) for j in range(3)]).reshape(n, 3)
    bins = {k: quantile_bin(rank, n, k) for k in K_LEVELS}
    half = {k: np.full(n, NO_NET_CHANGE, dtype=np.int64) for k in K_LEVELS}
    moving = np.flatnonzero(net)
    if moving.size:
        q_rank = _rank_in_order(q[moving], np.argsort(ids[moving], kind="stable"))
        for k in K_LEVELS:
            half[k][moving] = quantile_bin(q_rank, moving.size, k)
    return Bins(gene_id=ids, order=by_id, rank=rank, bins=bins, half_rise=half,
                cls=class_codes(table[COL_CLASS]), net_change=net, is_tf=np.asarray(table[COL_TF]).astype(bool))


def level_codes(bins: Bins, role: str, halfrise_controls: bool = False) -> np.ndarray:
    """Integer code of the matching cell of every gene at the four levels: int64 (4, N).

    Two genes can be matched at a level if and only if their codes at that level are equal.  ``role`` is
    'control' (matching of targets) or 'decoy' (matching of TFs).  Levels 0 to 2: detection, mean and R2_t bins
    (deciles, quintiles, terciles) and the class; for decoys also the half-rise bin at the same resolution; for
    controls under ``halfrise_controls`` also the quintile form of the half-rise category.  Level 3: the class;
    for decoys also net change or not; for controls under ``halfrise_controls`` also the quintile form.
    """
    if role not in ("control", "decoy"):
        raise ValueError("role must be 'control' or 'decoy'")
    cls = bins.cls.astype(np.int64) - UNDEFINED          # 0, 1, 2
    out = np.empty((N_LEVELS, bins.n), dtype=np.int64)
    for level, k in enumerate(K_LEVELS):
        b = bins.bins[k]
        code = ((b[:, 0] * k + b[:, 1]) * k + b[:, 2]) * N_CLASSES + cls
        if role == "decoy":
            code = code * (k + 1) + (bins.half_rise[k] + 1)
        elif halfrise_controls:
            code = code * (HALFRISE_K + 1) + (bins.half_rise[HALFRISE_K] + 1)
        out[level] = code
    if role == "decoy":
        out[3] = cls * 2 + bins.net_change
    elif halfrise_controls:
        out[3] = cls * (HALFRISE_K + 1) + (bins.half_rise[HALFRISE_K] + 1)
    else:
        out[3] = cls
    return out


# ----------------------------------------------------------------------------
# Pools
# ----------------------------------------------------------------------------


def _incidence(rows, cols, shape) -> sparse.csr_matrix:
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=shape)


def exclusion_matrix(gene_id, tf_ids, excluded: Mapping[str, Iterable[str]]) -> sparse.csr_matrix:
    """(A, N) sparse matrix: entry (i, j) > 0 where gene j is an excluded reference target of TF ``tf_ids[i]``.

    ``excluded`` maps a TF id to the ids of its reference targets; ids that are not in ``gene_id`` are ignored.
    Raises ``ValueError`` when a TF has no entry (an empty collection says 'no reference target').
    """
    ids = _ids(gene_id)
    missing = [t for t in tf_ids if t not in excluded]
    if missing:
        raise ValueError(f"{len(missing)} TFs of the pair set have no entry in the excluded reference targets, "
                         f"for example {missing[0]}")
    lists = [list(excluded[t]) for t in tf_ids]
    lengths = np.fromiter((len(x) for x in lists), dtype=np.int64, count=len(lists))
    flat = [g for x in lists for g in x]
    cols = pd.Index(ids).get_indexer(np.asarray(flat, dtype=object)) if flat else np.zeros(0, dtype=np.int64)
    rows = np.repeat(np.arange(len(lists)), lengths)
    keep = cols >= 0
    return _incidence(rows[keep], cols[keep], (len(lists), ids.size))


def target_pools(is_tf, targets, pair_tf, pair_target, excl) -> np.ndarray:
    """Pool of every target: bool (G, N).

    ``is_tf`` (N,); ``targets`` (G,) gene index of each target; ``pair_tf`` and ``pair_target`` (P,): for each
    pair the row of its TF in ``excl`` and the position of its target in ``targets``; ``excl`` (A, N), dense or
    sparse: the excluded reference targets of each TF.  Pool of g: non-TF genes other than g that are excluded
    for no TF of g.
    """
    targets = np.asarray(targets, dtype=np.int64)
    excl = sparse.csr_matrix(excl, dtype=np.int32)
    inc = _incidence(pair_target, pair_tf, (targets.size, excl.shape[0]))
    pool = ~((inc @ excl).toarray() > 0) & ~np.asarray(is_tf, dtype=bool)[None, :]
    pool[np.arange(targets.size), targets] = False
    return pool


def tf_pools(is_tf, tfs, targets, pair_tf, pair_target, excl, controls) -> np.ndarray:
    """Pool of every TF: bool (A, N).

    ``tfs`` (A,) gene index of each TF (row order of ``excl``); ``controls`` (G, m) gene indices of the controls
    of each target, -1 where there is none; the other arguments as in :func:`target_pools`.  Pool of a: non-TF
    genes other than a, outside a's excluded reference targets and outside the matched set (the target and its
    controls) of every target of a.
    """
    tfs = np.asarray(tfs, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    is_tf = np.asarray(is_tf, dtype=bool)
    excl = sparse.csr_matrix(excl, dtype=np.int32)
    sets = np.column_stack([targets, np.asarray(controls, dtype=np.int64)])
    rows = np.repeat(np.arange(targets.size), sets.shape[1])
    cols = sets.ravel()
    have = cols >= 0
    members = _incidence(rows[have], cols[have], (targets.size, is_tf.size))
    inc = _incidence(pair_tf, pair_target, (tfs.size, targets.size))
    pool = ~((excl + inc @ members).toarray() > 0) & ~is_tf[None, :]
    pool[np.arange(tfs.size), tfs] = False
    return pool


# ----------------------------------------------------------------------------
# The ladder
# ----------------------------------------------------------------------------


def ladder(units, pool, codes, rank, size: int, rng: np.random.Generator):
    """Matched genes of every unit by the ladder of ``leadlag.matching``.

    ``units`` (G,): gene index of each unit (target or TF); the draws are made in the order of this array.
    ``pool`` (G, N) bool.  ``codes`` (4, N): :func:`level_codes`.  ``rank`` (N, 3): ordinal ranks of the three
    ranked variables.  ``size``: m or r.  Ties and the order of candidates follow the gene index, so the caller
    numbers the genes in ascending gene id.

    Returns ``(members, n, level, n_level)``: ``members`` (G, size) gene indices in ascending order, -1 beyond
    ``n``; ``n`` (G,) the number of matched genes; ``level`` (G,) the level used, 3 also for a unit that ends
    with fewer than ``size`` genes or none; ``n_level`` (G, 4) the pool genes of the unit's cell at each level.

    Levels 0 to 2: one call ``rng.choice(c, size=size, replace=False)`` per unit, positions in the candidates
    in ascending gene index.  Level 3: the ``size`` candidates of smallest (L1 rank distance, gene index); the
    distance is in rank units, which orders the genes as percentile ranks do.
    """
    units = np.asarray(units, dtype=np.int64)
    pool = np.asarray(pool, dtype=bool)
    codes = np.asarray(codes)
    n_units, n_genes = pool.shape
    size = int(size)
    if size < 1:
        raise ValueError("the number of matched genes per unit must be at least 1")

    n_level = np.zeros((n_units, N_LEVELS), dtype=np.int64)
    for lev in range(N_LEVELS):
        n_level[:, lev] = (pool & (codes[lev][None, :] == codes[lev][units][:, None])).sum(axis=1)
    enough = n_level[:, :3] >= size
    level = np.where(enough.any(axis=1), enough.argmax(axis=1), 3).astype(np.int64)

    members = np.full((n_units, size), -1, dtype=np.int64)
    n = np.zeros(n_units, dtype=np.int64)
    for i in np.flatnonzero(level < 3):
        code = codes[level[i]]
        cand = np.flatnonzero(pool[i] & (code == code[units[i]]))
        members[i] = cand[np.sort(rng.choice(cand.size, size=size, replace=False))]
        n[i] = size

    last = np.flatnonzero(level == 3)
    if last.size:
        u = units[last]
        cand = pool[last] & (codes[3][None, :] == codes[3][u][:, None])
        dist = np.zeros((last.size, n_genes), dtype=np.int64)
        for j in range(rank.shape[1]):
            dist += np.abs(rank[:, j][None, :] - rank[u, j][:, None])
        big = np.iinfo(np.int64).max
        key = np.where(cand, dist * n_genes + np.arange(n_genes)[None, :], big)
        take = min(size, n_genes)
        if take < n_genes:
            nearest = np.argpartition(key, take - 1, axis=1)[:, :take]
        else:
            nearest = np.broadcast_to(np.arange(n_genes), (last.size, n_genes))
        found = np.take_along_axis(key, nearest, axis=1) < big
        picked = np.sort(np.where(found, nearest, n_genes), axis=1)
        picked[picked == n_genes] = -1
        members[last, :take] = picked
        n[last] = found.sum(axis=1)
    return members, n, level, n_level


# ----------------------------------------------------------------------------
# Result
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class MatchedSide:
    """The matched genes of the targets (their controls) or of the TFs (their decoys); G units in gene-id order.

    ``gene`` (G,): table row of each unit.  ``members`` (G, size): table rows of its matched genes in ascending
    gene id, -1 beyond ``n``.  ``n`` (G,): m_g or r_a.  ``level`` (G,): the level used (3 also when n < size).
    ``pool`` (G, N) bool: the pool of each unit, one column per table row.  ``n_level`` (G, 4): pool genes of the
    unit's cell at each level.  ``few_level0`` (G,): fewer than 5 pool genes at level 0.  ``size``: m or r.
    """

    gene: np.ndarray
    members: np.ndarray
    n: np.ndarray
    level: np.ndarray
    pool: np.ndarray
    n_level: np.ndarray
    few_level0: np.ndarray
    size: int

    @property
    def n_pool(self) -> np.ndarray:
        """(G,) pool size of each unit."""
        return self.pool.sum(axis=1)

    @property
    def shortfall(self) -> np.ndarray:
        """(G,) bool: fewer matched genes than asked, none included."""
        return self.n < self.size

    @property
    def none(self) -> np.ndarray:
        """(G,) bool: no matched gene (the pairs of the unit leave the global test)."""
        return self.n == 0

    def sets(self) -> np.ndarray:
        """(G, 1 + size) table rows: the unit, then its matched genes (-1 beyond ``n``)."""
        return np.column_stack([self.gene, self.members])

    def level_counts(self) -> np.ndarray:
        """(4,) number of units at each level."""
        return np.bincount(self.level, minlength=N_LEVELS)

    def frame(self, gene_id) -> pd.DataFrame:
        """One row per unit: gene id, level, n, pool sizes, flags and the matched ids joined by ';'."""
        ids = _ids(gene_id)
        matched = [";".join(ids[row[row >= 0]]) for row in self.members]
        out = {"gene": ids[self.gene], "level": self.level, "n": self.n, "n_pool": self.n_pool}
        for lev in range(N_LEVELS):
            out[f"n_level{lev}"] = self.n_level[:, lev]
        out["few_level0"] = self.few_level0
        out["matched"] = matched
        return pd.DataFrame(out)


@dataclass(frozen=True)
class Matching:
    """Controls and decoys of one analysis.

    ``targets`` and ``tfs``: :class:`MatchedSide` of the G distinct targets (controls) and of the A distinct TFs
    (decoys).  ``pair_tf_index`` and ``pair_target_index`` (P,): position of each pair's TF in ``tfs`` and of its
    target in ``targets``, pairs in the caller's order.  ``pair_kept`` (P,) bool: m_g >= 1 and r_a >= 1.  ``counts``:
    integers (see :func:`match`).  ``levels``: side -> (4,) units per level.  ``balance``: one dict per side and
    matching variable (:func:`standardised_difference`).
    """

    bins: Bins
    targets: MatchedSide
    tfs: MatchedSide
    pair_tf_index: np.ndarray
    pair_target_index: np.ndarray
    pair_kept: np.ndarray
    counts: dict
    levels: dict
    balance: list

    def pair_controls(self) -> np.ndarray:
        """(P, m) table rows of the controls of each pair's target (-1 beyond m_g)."""
        return self.targets.members[self.pair_target_index]

    def pair_decoys(self) -> np.ndarray:
        """(P, r) table rows of the decoys of each pair's TF (-1 beyond r_a)."""
        return self.tfs.members[self.pair_tf_index]

    def levels_frame(self) -> pd.DataFrame:
        """The distribution of levels: one row per side and level, with the shortfalls of level 3."""
        rows = []
        for side, s in (("targets", self.targets), ("tfs", self.tfs)):
            for lev in range(N_LEVELS):
                at = s.level == lev
                rows.append({"side": side, "level": lev, "n_units": int(at.sum()),
                             "n_complete": int((at & ~s.shortfall).sum()),
                             "n_shortfall": int((at & s.shortfall & ~s.none).sum()),
                             "n_none": int((at & s.none).sum())})
        return pd.DataFrame(rows)

    def balance_frame(self) -> pd.DataFrame:
        """The standardised mean differences as a table."""
        return pd.DataFrame(self.balance)


# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------


def standardised_difference(x, side: MatchedSide, valid=None) -> dict:
    """Standardised mean difference of one variable, units against their matched genes.

    ``x`` (N,) by table row.  The first group is the units with at least one matched gene, each with weight 1.
    The second group is their matched genes, a gene counted once per unit that uses it, with weight 1 / n of the
    unit, so that every matched set weighs the same.  With ``valid`` (N,) bool, both groups keep only the genes
    where it holds (the half-rise position is compared among the genes with a net change).  The difference of the
    two weighted means is divided by sqrt((v1 + v2) / 2), v the weighted variance of a group with the sum of
    weights as divisor (p (1 - p) for an indicator).  A difference of exactly 0 gives 0 also when both variances
    are 0; an empty group gives NaN.  The matched mean is formed from the per-unit sums divided by n, so that a
    variable on which every unit equals its matched genes (the class) has a difference of exactly 0.

    Returns ``n_units``, ``n_matched`` (genes counted with multiplicity), ``mean_units``, ``mean_matched``,
    ``sd_pooled`` and ``smd``.
    """
    x = np.asarray(x, dtype=float)
    has = side.n >= 1
    units = side.gene[has]
    mem = side.members[has]
    n = side.n[has].astype(float)[:, None]
    rows = np.where(mem >= 0, mem, 0)
    in_m = mem >= 0
    in_u = np.ones(units.size, dtype=bool)
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        in_m = in_m & valid[rows]
        in_u = valid[units]
    xm = np.where(in_m, x[rows], 0.0)
    xu = x[units][in_u]
    out = {"n_units": int(in_u.sum()), "n_matched": int(in_m.sum()), "mean_units": np.nan,
           "mean_matched": np.nan, "sd_pooled": np.nan, "smd": np.nan}
    if out["n_units"] == 0 or out["n_matched"] == 0:
        return out
    weight = float((in_m.sum(axis=1, keepdims=True) / n).sum())
    mean_u = float(xu.sum() / xu.size)
    var_u = float(((xu - mean_u) ** 2).sum() / xu.size)
    mean_m = float((xm.sum(axis=1, keepdims=True) / n).sum() / weight)
    var_m = float((np.where(in_m, (xm - mean_m) ** 2, 0.0).sum(axis=1, keepdims=True) / n).sum() / weight)
    sd = float(np.sqrt((var_u + var_m) / 2.0))
    diff = mean_u - mean_m
    with np.errstate(divide="ignore"):
        smd = 0.0 if diff == 0 else float(np.divide(diff, sd))
    out.update(mean_units=mean_u, mean_matched=mean_m, sd_pooled=sd, smd=smd)
    return out


def balance(table, bins: Bins, targets: MatchedSide, tfs: MatchedSide) -> list:
    """Standardised mean differences of the matching variables, targets against controls and TFs against decoys.

    Variables: detection, mean, R2_t, the indicator of the monotone class, the indicator of a net change and the
    half-rise position among the genes with a net change.  One dict per side and variable, with the keys
    ``side``, ``variable`` and those of :func:`standardised_difference`.
    """
    variables = [(c, np.asarray(table[c], dtype=float), None) for c in RANK_COLUMNS]
    variables.append((CLASS_NAMES[MONOTONE], bins.monotone.astype(float), None))
    variables.append((COL_NET, bins.net_change.astype(float), None))
    variables.append((COL_Q, np.asarray(table[COL_Q], dtype=float), bins.net_change))
    rows = []
    for side, s in (("targets", targets), ("tfs", tfs)):
        for name, x, valid in variables:
            rows.append({"side": side, "variable": name, **standardised_difference(x, s, valid)})
    return rows


def _reuse(members: np.ndarray, n_genes: int) -> tuple[int, int, int]:
    """Distinct matched genes, those matched to more than one unit, and the largest number of units of a gene."""
    used = np.bincount(members[members >= 0], minlength=n_genes)
    return int((used > 0).sum()), int((used > 1).sum()), int(used.max()) if used.size else 0


# ----------------------------------------------------------------------------
# One analysis
# ----------------------------------------------------------------------------


def match(table, pair_tf, pair_target, excluded: Mapping[str, Iterable[str]], rng_controls: np.random.Generator,
          rng_decoys: np.random.Generator, m: int = M_CONTROLS, r: int = R_DECOYS,
          halfrise_controls: bool = False) -> Matching:
    """Controls of every target and decoys of every TF of one analysis (``leadlag.matching``).

    ``table``: the per-gene table of the reference set (module docstring).  ``pair_tf`` and ``pair_target`` (P,):
    the ids of the analysed pairs, each pair once, both genes in the table.  ``excluded``: TF id -> ids of its
    excluded reference targets, an entry for every TF of the pair set.  ``rng_controls`` and ``rng_decoys``: the
    generators of the two draws, consumed in the order that the module docstring states.  ``m`` controls per
    target and ``r`` decoys per TF.  ``halfrise_controls``: the half-rise sensitivity.

    ``counts`` of the result: ``n_genes``, ``n_pairs``, ``n_pairs_kept``, ``n_pairs_no_control`` (m_g = 0),
    ``n_pairs_no_decoy`` (r_a = 0), ``n_pairs_no_control_no_decoy`` (both), and for each side (``targets``,
    ``tfs``) ``n_<side>``, ``n_<side>_shortfall`` (0 < n < asked), ``n_<side>_none``, ``n_<side>_few_level0``;
    for the controls and the decoys ``n_<kind>_genes`` (distinct genes), ``n_<kind>_genes_reused`` (matched to
    more than one unit) and ``max_<kind>_reuse``.
    """
    bins = reference_bins(table)
    ids, order, n_genes = bins.gene_id, bins.order, bins.n
    position = np.empty(n_genes, dtype=np.int64)          # table row -> position in ascending gene id
    position[order] = np.arange(n_genes)

    tf_ids = _ids(pair_tf)
    target_ids = _ids(pair_target)
    if tf_ids.shape != target_ids.shape or tf_ids.ndim != 1:
        raise ValueError("pair_tf and pair_target must be two arrays of the same length")
    index = pd.Index(ids)
    tf_row = index.get_indexer(tf_ids)
    target_row = index.get_indexer(target_ids)
    if np.any(tf_row < 0) or np.any(target_row < 0):
        raise ValueError(f"{int(((tf_row < 0) | (target_row < 0)).sum())} pairs have a gene outside the reference "
                         "set; the pair set must be screened first")
    if np.unique(tf_row * n_genes + target_row).size != tf_row.size:
        raise ValueError("the pair set holds a pair more than once")

    # From here on a gene is its position in ascending gene id, so every tie and every order is by gene id.
    targets, pair_t = np.unique(position[target_row], return_inverse=True)
    tfs, pair_a = np.unique(position[tf_row], return_inverse=True)
    is_tf = bins.is_tf[order]
    rank = bins.rank[order]
    excl = exclusion_matrix(ids[order], ids[order][tfs].tolist(), excluded)

    pool_t = target_pools(is_tf, targets, pair_a, pair_t, excl)
    codes_t = level_codes(bins, "control", halfrise_controls)[:, order]
    controls, m_g, level_t, n_level_t = ladder(targets, pool_t, codes_t, rank, m, rng_controls)

    pool_a = tf_pools(is_tf, tfs, targets, pair_a, pair_t, excl, controls)
    codes_a = level_codes(bins, "decoy")[:, order]
    decoys, r_a, level_a, n_level_a = ladder(tfs, pool_a, codes_a, rank, r, rng_decoys)

    def side(units, members, n, level, pool, n_level, size) -> MatchedSide:
        rows = np.where(members >= 0, order[np.maximum(members, 0)], -1)
        return MatchedSide(gene=order[units], members=rows, n=n, level=level, pool=pool[:, position],
                           n_level=n_level, few_level0=n_level[:, 0] < FEW_POOL, size=int(size))

    side_t = side(targets, controls, m_g, level_t, pool_t, n_level_t, m)
    side_a = side(tfs, decoys, r_a, level_a, pool_a, n_level_a, r)
    no_control = m_g[pair_t] == 0
    no_decoy = r_a[pair_a] == 0
    kept = ~no_control & ~no_decoy

    counts = {"n_genes": n_genes, "n_pairs": int(kept.size), "n_pairs_kept": int(kept.sum()),
              "n_pairs_no_control": int(no_control.sum()), "n_pairs_no_decoy": int(no_decoy.sum()),
              "n_pairs_no_control_no_decoy": int((no_control & no_decoy).sum())}
    for name, s in (("targets", side_t), ("tfs", side_a)):
        counts[f"n_{name}"] = int(s.gene.size)
        counts[f"n_{name}_shortfall"] = int((s.shortfall & ~s.none).sum())
        counts[f"n_{name}_none"] = int(s.none.sum())
        counts[f"n_{name}_few_level0"] = int(s.few_level0.sum())
    for name, s in (("control", side_t), ("decoy", side_a)):
        distinct, reused, most = _reuse(s.members, n_genes)
        counts[f"n_{name}_genes"] = distinct
        counts[f"n_{name}_genes_reused"] = reused
        counts[f"max_{name}_reuse"] = most

    return Matching(bins=bins, targets=side_t, tfs=side_a, pair_tf_index=pair_a, pair_target_index=pair_t,
                    pair_kept=kept,
                    counts=counts, levels={"targets": side_t.level_counts(), "tfs": side_a.level_counts()},
                    balance=balance(table, bins, side_t, side_a))
