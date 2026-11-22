"""Membership lists of the edge sets and the label blocks of their edge-states (design_sets stage, the C1 part).

The marginals stage counts the edge sets (``design_edge_sets.csv``) and stores no list.  This module builds the
lists by the same rule, from the same stored one-gene and design quantities, and stores for every eligible
edge-state the label blocks in which both genes pass block detection.  It reads no count matrix and computes no
statistic of two genes: a pair enters a set through the reference list and through products of one-gene indicators
(universe membership and, per label block, each gene's detection indicator).

Keys followed:

* ``shared.edge_sets``: E_ref = the reference pairs mapped to extract genes with the TF a listed TF in U and the
  target in U; E1 at each J_min candidate = the E_ref pairs with at least 2 eligible states; the stored list has the
  columns dataset, set, j_min, lineage, tf, target;
* ``cond.eligibility`` with ``shared.block``, ``shared.block_min_cells``, ``shared.block_gene_detection`` and
  ``shared.regime_eligibility``: an edge-state (e, k) is eligible when both genes are in U_k and at least J_min
  donors have an eligible label block of k in which each gene passes block detection on the in-cap decontX counts; a
  donor contributes its label blocks that pass for both genes;
* ``cond.lung``: the lung pairs = the lung E_ref pairs with at least 2 lung states in which all 4 donors have a
  passing block;
* ``cond.j_min_rule``: the J_min candidates 5, 8, 12 and 16 (``marginals.J_MIN_CANDIDATES``);
* ``shared.universe_detection``, ``shared.tf_list``, ``shared.reference_primary``, ``shared.gene_set``: through the
  marginals outputs and ``marginals.reference_pairs``.

The rule is that of ``marginals.edge_set_rows``, whose functions are reused (``reference_pairs``,
``map_reference_pairs``, ``analysis_states``, ``read_block_sums``, ``block_detected``); ``check`` compares every
count with ``design_edge_sets.csv``.

Not built here: E2 (per lineage), E4 and the matched sets, decoys and direction controls of the lead-lag component
belong to a later component.  The ``lineage`` column of the list is empty for the sets built here.

Inputs (per dataset, under ``common.OUT / "marginals" / <dataset>``): ``blocks.parquet``, ``genes.parquet``,
``dataset_genes.parquet`` and the arrays ``n_cells`` and ``n_nonzero`` of the in-cap group of ``block_sums.h5``; and
the reference pairs.

Outputs, under ``common.OUT / "design_sets"``:

``membership.parquet``
    dataset, set, j_min, lineage, tf, target (Ensembl ids), sorted by tf and target within a set.  Sets: ``E_ref``
    (immune and lung; j_min missing), ``E1`` (immune, one copy per J_min candidate) and ``lung_pairs`` (lung;
    j_min missing, since 'all 4 donors' is not a J_min candidate).
``<dataset>/blocks.parquet``
    the eligible 10x 3' label blocks of the analysis states: ``block`` (the row of the marginals block index),
    block_id, donor_id, tissue_in_publication, cell_type (the source label), state, unit (donor|tissue|state),
    n_qc, n_in_cap, n_10X_runs.
``<dataset>/edge_states.parquet``
    one row per edge-state with at least the smallest donor threshold of the dataset (5 immune, 4 lung): dataset,
    ``edge`` (the row of the pair among the dataset's E_ref rows of the list), tf, target, state, n_donors (donors
    with a passing block), n_blocks, block_start, and one flag per donor threshold (``in_E1_j<J>`` or
    ``in_lung_pairs``): the edge-state is eligible at that threshold and its pair is in the set.  Sorted by edge and
    state.
``<dataset>/edge_state_blocks.parquet``
    column ``block``: the passing label blocks of every edge-state, concatenated in the order of
    ``edge_states.parquet``; the blocks of an edge-state are the rows ``block_start`` to ``block_start + n_blocks``.
    The passing blocks, and so the donors and units of an edge-state, do not depend on J_min.
``design_sets_meta.json``
    date and sizes.

    PYTHONPATH=src python -m sagmb.data.design_sets build      # writes the outputs
    PYTHONPATH=src python -m sagmb.data.design_sets check      # rebuilds in memory, compares with the design table

Options: ``--out DIR`` (default ``OUT/design_sets``), ``--marginals-dir DIR`` (default ``OUT/marginals``),
``--tables-dir DIR`` (default ``common.TABLES``; ``check``).  ``check`` exits 1 when a count differs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import common
from . import marginals as mg
from . import states as st

PRIMARY = "immune"
LUNG = "lung"
DATASETS = (PRIMARY, LUNG)
E_REF = "E_ref"
E1 = "E1"
LUNG_PAIRS = "lung_pairs"
MIN_STATES = 2                 # a pair is in E1 (a lung pair) with at least 2 eligible states
VERSION = "1"
MEMBERSHIP_COLUMNS = ["dataset", "set", "j_min", "lineage", "tf", "target"]
BLOCK_COLUMNS = ["block", "block_id", "donor_id", "tissue_in_publication", "cell_type", "state", "unit", "n_qc",
                 "n_in_cap", "n_10X_runs"]
COUNT_COLUMNS = ["dataset", "edge_set", "state", "j_min", "n_pairs", "n_tfs", "n_targets", "n_symbols",
                 "n_symbols_unmapped"]
COMPARED = ("n_pairs", "n_tfs", "n_targets", "n_symbols", "n_symbols_unmapped")


def donor_thresholds(dataset: str) -> tuple[int, ...]:
    """The donor counts at which an edge-state of ``dataset`` is eligible: the J_min candidates of
    ``cond.j_min_rule`` for the primary dataset, and for lung the donor count of its rule 'all 4 donors'
    (``shared.regime_eligibility``, ``cond.eligibility``)."""
    if dataset == PRIMARY:
        return tuple(int(j) for j in mg.J_MIN_CANDIDATES)
    rule = st.regime_rule(dataset)
    if rule is None or rule["kind"] != "all":
        raise ValueError(f"{dataset}: no 'all donors' rule, so no edge-state rule")
    return (int(rule["min_donors"]),)


def member_set(dataset: str) -> str:
    """The name of the set of pairs with at least 2 eligible states: E1 (immune) or the lung pairs."""
    return E1 if dataset == PRIMARY else LUNG_PAIRS


def flag(dataset: str, j: int) -> str:
    """The column of ``edge_states.parquet`` that marks the eligible edge-states of the set at donor threshold j."""
    return f"in_E1_j{int(j)}" if dataset == PRIMARY else f"in_{LUNG_PAIRS}"


def paths(out: Path | None = None, dataset: str | None = None) -> dict:
    root = Path(out) if out is not None else common.OUT / "design_sets"
    p = {"dir": root, "membership": root / "membership.parquet", "meta": root / "design_sets_meta.json"}
    if dataset is not None:
        p.update(blocks=root / dataset / "blocks.parquet", edge_states=root / dataset / "edge_states.parquet",
                 edge_state_blocks=root / dataset / "edge_state_blocks.parquet")
    return p


@dataclass(frozen=True)
class EdgeSets:
    """E_ref of one dataset and its edge-states with their passing label blocks.

    ``tf`` and ``target`` are the Ensembl ids of the E_ref pairs, sorted by tf and target (the order of the
    membership list; an *edge* is a row of this list).  The edge-states with at least ``min(thresholds)`` donors
    are held in compressed rows, sorted by edge and state: edge-state i is the pair ``es_edge[i]`` in state
    ``states[es_state[i]]``, with ``es_donors[i]`` donors that have a passing block, and its passing blocks are
    ``es_blocks[es_ptr[i]:es_ptr[i + 1]]`` (values of the column ``block`` of ``blocks``, ascending).

    ``in_uk`` ({state: edges with both genes in U_k}) and ``reference`` (the mapping counts of the reference) exist
    only on sets built from the marginals outputs, not on sets read back from the stored files.
    """
    dataset: str
    tf: np.ndarray
    target: np.ndarray
    states: tuple[str, ...]
    thresholds: tuple[int, ...]
    blocks: pd.DataFrame
    es_edge: np.ndarray
    es_state: np.ndarray
    es_donors: np.ndarray
    es_ptr: np.ndarray
    es_blocks: np.ndarray
    in_uk: dict | None = None
    reference: dict | None = None

    @property
    def n_edges(self) -> int:
        return len(self.tf)

    def eligible(self, j: int) -> np.ndarray:
        """bool per edge-state: at least j donors have a label block that passes for both genes."""
        if int(j) < min(self.thresholds):
            raise ValueError(f"{self.dataset}: edge-states below {min(self.thresholds)} donors are not held")
        return self.es_donors >= int(j)

    def n_states(self, j: int) -> np.ndarray:
        """Per edge, the number of its eligible states at donor threshold j."""
        return np.bincount(self.es_edge[self.eligible(j)], minlength=self.n_edges)

    def members(self, j: int, min_states: int = MIN_STATES) -> np.ndarray:
        """bool per edge: in E1 at J_min = j (in the lung pairs), i.e. at least ``min_states`` eligible states."""
        return self.n_states(j) >= min_states

    def blocks_of(self, i: int) -> np.ndarray:
        """The passing label blocks (column ``block`` of ``blocks``) of edge-state i."""
        return self.es_blocks[self.es_ptr[i]:self.es_ptr[i + 1]]

    def donors_of(self, i: int) -> list[str]:
        """The donors of edge-state i with a passing label block, sorted."""
        d = self.blocks.set_index("block")["donor_id"]
        return sorted(set(d.loc[self.blocks_of(i)].astype(str)))


# ----------------------------------------------------------------------------
# Building the sets from the marginals outputs
# ----------------------------------------------------------------------------


def analysis_blocks(blocks: pd.DataFrame, dataset: str) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """The eligible 10x 3' label blocks of the analysis states of ``dataset`` (rows of the marginals block index)
    and those states, sorted: the blocks over which ``marginals.edge_set_rows`` counts donors."""
    states = tuple(mg.analysis_states(st.regime_eligibility(blocks, dataset), dataset))
    b = blocks[blocks["eligible"].astype(bool) & (blocks["stratum"] == st.ELIGIBILITY_STRATUM)
               & blocks["state"].isin(states)]
    return b, states


def _block_frame(b: pd.DataFrame) -> pd.DataFrame:
    out = b.rename(columns={"row": "block"}).copy()
    out["unit"] = (out["donor_id"].astype(str) + "|" + out["tissue_in_publication"].astype(str) + "|"
                   + out["state"].astype(str))
    for c in ("block", "n_qc", "n_in_cap", "n_10X_runs"):
        out[c] = out[c].astype(np.int64)
    return out[BLOCK_COLUMNS].sort_values("block", kind="mergesort").reset_index(drop=True)


def _take_rows(ptr: np.ndarray, values: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compressed rows (ptr, values) with the rows in the order ``order``."""
    lens = np.diff(ptr)[order]
    new_ptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    src = np.repeat(ptr[:-1][order] - new_ptr[:-1], lens) + np.arange(new_ptr[-1])
    return new_ptr, values[src]


def build_sets(dataset: str, marginals_dir: Path | None = None, ref_pairs: pd.DataFrame | None = None) -> EdgeSets:
    """E_ref of ``dataset`` and its edge-states, from the stored marginals outputs.

    As ``marginals.edge_set_rows``: E_ref = the mapped reference pairs with the TF a listed TF in U and the target
    in U; per analysis state k, the pairs with both genes in U_k, and per donor the indicator that one of its
    eligible label blocks of k passes block detection for each gene (the product of two one-gene indicators of the
    same block).  Every edge-state with at least the smallest donor threshold of the dataset is kept with its
    passing blocks.  ``ref_pairs`` (``marginals.reference_pairs`` format) replaces the reference (tests).
    """
    po = mg.paths(dataset, marginals_dir)
    blocks = pd.read_parquet(po["blocks"])
    genes = pd.read_parquet(po["genes"])
    dg = pd.read_parquet(po["dataset_genes"])
    if not np.array_equal(dg["col"].to_numpy(), np.arange(len(genes))):
        raise ValueError(f"{dataset}: dataset_genes is not in gene column order")
    t0 = mg.thresholds()[0]
    a, b, stats = mg.map_reference_pairs(mg.reference_pairs() if ref_pairs is None else ref_pairs, genes)
    reference = {**stats, "mapped_pairs": int(len(a)), "mapped_tfs": int(len(np.unique(a))),
                 "mapped_targets": int(len(np.unique(b)))}
    is_tf = genes["is_tf"].astype(bool).to_numpy()
    excluded = genes["gene_class"].astype(str).isin(
        set(common.PRESPECIFIED["shared"]["universe_excluded_classes"])).to_numpy()
    in_u = dg[f"in_U_{mg.tlabel(t0)}"].to_numpy(bool)
    m = is_tf[a] & in_u[a] & in_u[b]
    ids = np.asarray(genes["ensembl_id"].astype(str).to_numpy(), dtype=str)
    order = np.lexsort((ids[b[m]], ids[a[m]]))                     # the order of the membership list
    ea, eb = a[m][order], b[m][order]
    thresholds = donor_thresholds(dataset)
    floor = min(thresholds)
    elb, states = analysis_blocks(blocks, dataset)
    edge, state_code, n_donors, n_blocks, block_rows, in_uk = [], [], [], [], [], {}
    for k, state in enumerate(states):
        bs = elb[elb["state"] == state]
        r = bs["row"].to_numpy()
        if not np.array_equal(r, np.arange(r[0], r[-1] + 1)):
            raise RuntimeError(f"{dataset}: eligible blocks of {state} are not contiguous rows")
        arr = mg.read_block_sums(po["sums"], rows=slice(int(r[0]), int(r[-1]) + 1), names=("n_cells", "n_nonzero"))
        det = mg.block_detected(arr["n_nonzero"], arr["n_cells"])                     # blocks x genes, one gene each
        uk = (arr["n_nonzero"].sum(axis=0) / float(arr["n_cells"].sum()) >= t0) & ~excluded
        idx = np.flatnonzero(uk[ea] & uk[eb])
        in_uk[state] = idx
        both = det[:, ea[idx]] & det[:, eb[idx]]                  # each gene's indicator, same block
        donors = bs["donor_id"].astype(str).to_numpy()
        nd = np.zeros(len(idx), dtype=np.int32)
        for d in sorted(set(donors)):
            nd += both[donors == d].any(axis=0)
        keep = nd >= floor
        e_loc, b_loc = np.nonzero(both[:, keep].T)                # edge-major, blocks ascending
        edge.append(idx[keep])
        state_code.append(np.full(int(keep.sum()), k, dtype=np.int32))
        n_donors.append(nd[keep])
        n_blocks.append(np.bincount(e_loc, minlength=int(keep.sum())))
        block_rows.append(r[b_loc])
    edge = np.concatenate(edge) if edge else np.zeros(0, np.int64)
    state_code = np.concatenate(state_code) if state_code else np.zeros(0, np.int32)
    n_donors = np.concatenate(n_donors) if n_donors else np.zeros(0, np.int32)
    lens = np.concatenate(n_blocks) if n_blocks else np.zeros(0, np.int64)
    values = np.concatenate(block_rows).astype(np.int32) if block_rows else np.zeros(0, np.int32)
    by_edge = np.lexsort((state_code, edge))
    ptr, values = _take_rows(np.concatenate([[0], np.cumsum(lens)]).astype(np.int64), values, by_edge)
    return EdgeSets(dataset=dataset, tf=ids[ea], target=ids[eb], states=states, thresholds=thresholds,
                    blocks=_block_frame(elb), es_edge=edge[by_edge].astype(np.int64),
                    es_state=state_code[by_edge], es_donors=n_donors[by_edge].astype(np.int32), es_ptr=ptr,
                    es_blocks=values, in_uk=in_uk, reference=reference)


# ----------------------------------------------------------------------------
# Tables: the membership list, the stored edge-states and the set sizes
# ----------------------------------------------------------------------------


def _members(s: EdgeSets, name: str, j, sel: np.ndarray) -> pd.DataFrame:
    n = int(sel.sum())
    return pd.DataFrame({"dataset": s.dataset, "set": name, "j_min": pd.array([j] * n, dtype="Int64"),
                         "lineage": "", "tf": s.tf[sel], "target": s.target[sel]}, columns=MEMBERSHIP_COLUMNS)


def membership(sets: dict) -> pd.DataFrame:
    """The membership list of ``shared.edge_sets`` for the sets built here: per dataset E_ref, then E1 at every
    J_min candidate (immune) or the lung pairs (lung); the pairs of a set are in the order of E_ref."""
    frames = []
    for dataset in [d for d in DATASETS if d in sets] + sorted(set(sets) - set(DATASETS)):
        s = sets[dataset]
        frames.append(_members(s, E_REF, pd.NA, np.ones(s.n_edges, dtype=bool)))
        for j in s.thresholds:
            frames.append(_members(s, member_set(dataset), j if dataset == PRIMARY else pd.NA, s.members(j)))
    return pd.concat(frames, ignore_index=True)


def edge_state_frames(s: EdgeSets) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two stored tables of the edge-states of ``s`` (module docstring)."""
    es = pd.DataFrame({"dataset": s.dataset, "edge": s.es_edge.astype(np.int32), "tf": s.tf[s.es_edge],
                       "target": s.target[s.es_edge], "state": np.array(s.states, dtype=object)[s.es_state],
                       "n_donors": s.es_donors.astype(np.int32), "n_blocks": np.diff(s.es_ptr).astype(np.int32),
                       "block_start": s.es_ptr[:-1].astype(np.int64)})
    for j in s.thresholds:
        es[flag(s.dataset, j)] = s.eligible(j) & s.members(j)[s.es_edge]
    return es, pd.DataFrame({"block": s.es_blocks.astype(np.int32)})


def set_counts(s: EdgeSets) -> pd.DataFrame:
    """Set sizes in the layout of the marginals edge-set table (edge_set, state, j_min, pairs, TFs, targets).

    Built sets give every row of ``marginals.edge_set_rows`` at the primary universe threshold; the lung rows
    'lung_pairs edge-states' and 'lung_pairs' have no counterpart in the marginals table.
    """
    rows = []

    def row(edge_set: str, sel, state: str = "", j=pd.NA, **kw) -> None:
        r = {c: pd.NA for c in COUNT_COLUMNS}
        if sel is not None:
            kw = {"n_pairs": int(len(sel)), "n_tfs": int(len(np.unique(s.tf[sel]))),
                  "n_targets": int(len(np.unique(s.target[sel]))), **kw}
        r.update(dataset=s.dataset, edge_set=edge_set, state=state, j_min=j, **kw)
        rows.append(r)

    if s.reference is not None:
        ref = s.reference
        row("CollecTRI", None, n_pairs=ref["n_pairs"], n_tfs=ref["n_tfs"], n_targets=ref["n_targets"],
            n_symbols=ref["n_symbols"], n_symbols_unmapped=ref["n_symbols_unmapped"])
        row("CollecTRI mapped", None, n_pairs=ref["mapped_pairs"], n_tfs=ref["mapped_tfs"],
            n_targets=ref["mapped_targets"])
    row(E_REF, np.arange(s.n_edges))
    name = member_set(s.dataset)
    for k, state in enumerate(s.states):
        if s.in_uk is not None:
            row("E_ref in U_k", s.in_uk[state], state=state)
        for j in s.thresholds:
            row(f"{name} edge-states", s.es_edge[(s.es_state == k) & s.eligible(j)], state=state, j=j)
    for j in s.thresholds:
        if s.dataset == PRIMARY:
            row(f"{name} any state", np.flatnonzero(s.members(j, 1)), j=j)
        row(name, np.flatnonzero(s.members(j)), j=j)
    df = pd.DataFrame(rows, columns=COUNT_COLUMNS)
    for c in ("j_min",) + COMPARED:
        df[c] = df[c].astype("Int64")
    return df


# ----------------------------------------------------------------------------
# Stored outputs
# ----------------------------------------------------------------------------


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    common.ensure_dir(Path(path).parent)
    tmp = Path(str(path) + ".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def write(sets: dict, out: Path | None = None) -> dict:
    """Write the membership list and, per dataset, the blocks and edge-states; returns the meta."""
    p = paths(out)
    mem = membership(sets)
    _write_parquet(mem, p["membership"])
    meta = {"version": VERSION, "created": dt.datetime.now().isoformat(timespec="seconds"),
            "membership_rows": int(len(mem)), "datasets": {}}
    for dataset, s in sets.items():
        pf = paths(out, dataset)
        es, eb = edge_state_frames(s)
        _write_parquet(s.blocks, pf["blocks"])
        _write_parquet(es, pf["edge_states"])
        _write_parquet(eb, pf["edge_state_blocks"])
        meta["datasets"][dataset] = {
            "states": list(s.states), "donor_thresholds": list(s.thresholds), "blocks": int(len(s.blocks)),
            "E_ref": int(s.n_edges), "edge_states_stored": int(len(es)), "edge_state_blocks": int(len(eb)),
            member_set(dataset): {str(j): {"pairs": int(s.members(j).sum()),
                                           "edge_states": int((s.eligible(j) & s.members(j)[s.es_edge]).sum())}
                                  for j in s.thresholds}}
    common.write_json(meta, p["meta"])
    return meta


def read_membership(out: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet(paths(out)["membership"])


def members(dataset: str, name: str, j_min: int | None = None, out: Path | None = None) -> pd.DataFrame:
    """The pairs (tf, target) of one set of the stored membership list, in list order; ``j_min`` for E1."""
    m = read_membership(out)
    sel = (m["dataset"] == dataset) & (m["set"] == name)
    sel &= m["j_min"].isna() if j_min is None else (m["j_min"] == int(j_min)).fillna(False)
    return m.loc[sel, ["tf", "target"]].reset_index(drop=True)


def read_sets(dataset: str, out: Path | None = None) -> EdgeSets:
    """The stored sets of ``dataset`` as ``EdgeSets`` (without ``in_uk`` and ``reference``)."""
    p = paths(out, dataset)
    ref = members(dataset, E_REF, out=out)
    blocks = pd.read_parquet(p["blocks"])
    es = pd.read_parquet(p["edge_states"])
    eb = pd.read_parquet(p["edge_state_blocks"])
    states = tuple(sorted(set(blocks["state"].astype(str))))
    code = {s: k for k, s in enumerate(states)}
    ptr = np.concatenate([es["block_start"].to_numpy(np.int64), [len(eb)]]).astype(np.int64)
    if not np.array_equal(np.diff(ptr), es["n_blocks"].to_numpy()):
        raise ValueError(f"{dataset}: edge_states.parquet and edge_state_blocks.parquet do not fit together")
    return EdgeSets(dataset=dataset, tf=ref["tf"].to_numpy(object), target=ref["target"].to_numpy(object),
                    states=states, thresholds=donor_thresholds(dataset), blocks=blocks,
                    es_edge=es["edge"].to_numpy(np.int64),
                    es_state=es["state"].map(code).to_numpy(np.int32),
                    es_donors=es["n_donors"].to_numpy(np.int32), es_ptr=ptr, es_blocks=eb["block"].to_numpy(np.int32))


def same_frame(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Same columns, rows and values, read as text (a stored table against a rebuilt one)."""
    return (list(a.columns) == list(b.columns) and len(a) == len(b)
            and all(np.array_equal(a[c].astype(str).to_numpy(), b[c].astype(str).to_numpy()) for c in a.columns))


def same_sets(a: EdgeSets, b: EdgeSets) -> list[str]:
    """The fields in which two ``EdgeSets`` of one dataset differ (empty: the same sets and blocks)."""
    out = []
    for f in ("tf", "target", "es_edge", "es_state", "es_donors", "es_ptr", "es_blocks"):
        if not np.array_equal(getattr(a, f), getattr(b, f)):
            out.append(f)
    if a.states != b.states:
        out.append("states")
    if not same_frame(a.blocks, b.blocks):
        out.append("blocks")
    return out


# ----------------------------------------------------------------------------
# Check against the committed design table
# ----------------------------------------------------------------------------


def compare_counts(sets: dict, tables_dir: Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Every count of the built sets against ``design_edge_sets.csv``.

    Returns the comparison (one line per row of the design table that the sets cover, with the built counts, and
    the built rows that the table does not hold) and the differences.  The table's rows at the sensitivity
    universe thresholds and its lineage rows are not built here and are left out.
    """
    t0 = mg.thresholds()[0]
    tab = pd.read_csv((Path(tables_dir) if tables_dir is not None else common.TABLES) / "design_edge_sets.csv",
                      keep_default_na=False, na_values=[""])
    tab["state"] = tab["state"].fillna("")
    built = pd.concat([set_counts(s) for s in sets.values()], ignore_index=True)
    names = set(built["edge_set"])
    tab = tab[tab["dataset"].isin(set(sets)) & tab["edge_set"].isin(names)
              & (tab["universe_threshold"].isna() | np.isclose(tab["universe_threshold"].fillna(t0), t0))]

    def key(r) -> tuple:
        return r["dataset"], r["edge_set"], r["state"], None if pd.isna(r["j_min"]) else int(r["j_min"])

    have = {key(r): r for _, r in built.iterrows()}
    lines, diffs, seen = [], [], set()
    for _, r in tab.iterrows():
        k = key(r)
        seen.add(k)
        line = {"dataset": k[0], "edge_set": k[1], "state": k[2], "j_min": k[3], "in_table": True}
        if k not in have:
            diffs.append(f"{k}: in design_edge_sets.csv, not built")
        for c in COMPARED:
            want = None if pd.isna(r[c]) else int(r[c])
            got = None if k not in have or pd.isna(have[k][c]) else int(have[k][c])
            line[c], line[f"{c}_table"] = got, want
            if k in have and want is not None and got != want:
                diffs.append(f"{k}: {c} built {got}, design_edge_sets.csv {want}")
        lines.append(line)
    for k, r in have.items():
        if k not in seen:
            lines.append({"dataset": k[0], "edge_set": k[1], "state": k[2], "j_min": k[3], "in_table": False,
                          **{c: None if pd.isna(r[c]) else int(r[c]) for c in COMPARED}})
            if k[0] == PRIMARY or k[1] in (E_REF, "CollecTRI", "CollecTRI mapped"):
                diffs.append(f"{k}: built, not in design_edge_sets.csv")
    return pd.DataFrame(lines), diffs


def _summary(sets: dict) -> list[str]:
    out = []
    for dataset, s in sets.items():
        out.append(f"{dataset}: E_ref {s.n_edges} pairs, {len(s.states)} analysis states, {len(s.blocks)} eligible "
                   f"label blocks, {len(s.es_edge)} edge-states stored ({len(s.es_blocks)} passing blocks)")
        for j in s.thresholds:
            mem = s.members(j)
            n_es = int((s.eligible(j) & mem[s.es_edge]).sum())
            out.append(f"  {member_set(dataset)} at {j} donors: {int(mem.sum())} pairs, {n_es} eligible edge-states")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sagmb.data.design_sets", description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["build", "check"])
    ap.add_argument("--out", type=Path, default=None, help="output directory (default OUT/design_sets)")
    ap.add_argument("--marginals-dir", type=Path, default=None, help="marginals outputs (default OUT/marginals)")
    ap.add_argument("--tables-dir", type=Path, default=None, help="committed design tables (check)")
    a = ap.parse_args(argv)
    sets = {d: build_sets(d, a.marginals_dir) for d in DATASETS}
    print("\n".join(_summary(sets)))
    if a.cmd == "build":
        meta = write(sets, a.out)
        print(f"written: {meta['membership_rows']} membership rows and the edge-states of {len(sets)} datasets "
              f"under {paths(a.out)['dir'].name}/")
        return 0
    table, diffs = compare_counts(sets, a.tables_dir)
    by = table[table["in_table"]].groupby("dataset", sort=False).size()
    print(f"compared with design_edge_sets.csv: {int(by.sum())} rows ("
          + ", ".join(f"{d} {n}" for d, n in by.items()) + "; pairs, TFs and targets of each)")
    extra = table[~table["in_table"]]
    for _, r in extra[extra["state"] == ""].iterrows():
        print(f"  not in the table, no comparison: {r['dataset']} {r['edge_set']}: {r['n_pairs']} pairs, "
              f"{r['n_tfs']} TFs, {r['n_targets']} targets")
    if (extra["state"] != "").any():
        print(f"  not in the table, no comparison: {int((extra['state'] != '').sum())} per-state rows of "
              + ", ".join(sorted(set(extra.loc[extra["state"] != "", "dataset"]))))
    stored = []
    if paths(a.out)["membership"].exists():
        if not same_frame(read_membership(a.out), membership(sets)):
            stored.append("membership.parquet differs from the rebuilt list")
        for d, s in sets.items():
            stored += [f"{d}: stored {f} differs from the rebuilt sets" for f in same_sets(read_sets(d, a.out), s)]
        print("stored outputs: " + ("identical to the rebuilt sets" if not stored else "DIFFER"))
    else:
        print("stored outputs: none (build not run)")
    for d in diffs + stored:
        print(f"  DIFFERENCE {d}")
    print("check: pass" if not diffs and not stored else f"check: {len(diffs) + len(stored)} differences")
    return 0 if not diffs and not stored else 1


if __name__ == "__main__":
    sys.exit(main())
