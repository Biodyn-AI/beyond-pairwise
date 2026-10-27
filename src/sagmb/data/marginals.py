"""Marginal and design quantities of the extracted data (stage S1, outcome-blind).

Reads the extracts of ``sagmb.data.extracted`` (``common.OUT_EXT/extract/<dataset>/``) and writes, per dataset, to
``common.OUT/marginals/<dataset>/``:

``block_sums.h5``
    per block sufficient statistics, in two groups: ``cap<block_cap>`` (the ``in_cap`` analysis cells) and
    ``cap<block_cap_sensitivity>`` (every extracted cell; the cap sensitivity).  Rows in the order of
    ``blocks.parquet``, gene columns in the order of ``genes.parquet``; attribute ``axes``:

    ==================  ========  ============  ===================================================================
    ``n_cells``         int32     blocks        cells of the block
    ``sum_loglib``      float64   blocks        sum of l = log(lib_decontx_nondom), the depth covariate
    ``sumsq_loglib``    float64   blocks        sum of l^2
    ``n_nonzero``       int32     blocks,genes  cells with decontX count > 0
    ``sum_x``           float64   blocks,genes  sum of x = log1p_cp10k(decontX, lib_decontx_nondom)
    ``sumsq_x``         float64   blocks,genes  sum of x^2
    ``sum_x_loglib``    float64   blocks,genes  sum of x * l (per-gene depth slopes)
    ``sum_counts``      float64   blocks,genes  sum of decontX counts
    ``n_nonzero_raw``   int32     blocks,genes  cells with raw count > 0
    ``sum_yt``          float64   blocks,genes  sum of y~ = Y / s, raw counts, s = size_factors(lib_raw_nondom)
    ``sumsq_yt``        float64   blocks,genes  sum of y~^2
    ``sum_y_s2``        float64   blocks,genes  sum of Y / s^2 (Poisson: V = var(y~) - mean(Y / s^2), R = V / var)
    ==================  ========  ============  ===================================================================

    Scales: the x moments are **log-scale** moments, not rank-scale.  The Spearman-midrank scale O and the
    depth-residualised scale D need within-block midranks, which no sum gives (they are computed with the pairwise
    statistics after F2); ``sum_x_loglib`` with the l sums gives each gene's pooled within-block slope of x on
    log lib (a one-gene quantity, for simulators and plasmodes).  The scale-L moments use the raw counts.  The
    all-gene size-factor sensitivity (``shared.size_factor_sensitivity``) is not covered; ``lib_*_all`` is in
    ``cells.parquet``.
``blocks.parquet``, ``genes.parquet``
    the block index (``row``, ``block_id``, donor, tissue, source label, ``state``, ``stratum``, ``lineage``,
    ``n_qc``, ``n_extracted``, ``n_in_cap``, ``n_10X_runs``, ``eligible``, ``regime_eligible``) and the gene index
    (the extract's ``genes.parquet``).
``state_genes.parquet``
    one row per (stratum, state with an eligible block, gene): moments pooled over the state's eligible blocks
    (in_cap cells): ``detection``, ``mean_x``, ``var_x`` (over cells), ``var_x_within`` (pooled within-block),
    ``depth_slope_x`` (pooled within-block slope of x on log lib), ``R_hat`` (pooled within-block moments),
    ``R_hat_total`` (moments over cells), ``n_donors_detected`` (donors with an eligible block where the gene has
    >= 5 nonzero cells and >= 5% nonzero), and, for 3p, the universe membership ``in_U_<t>pct`` per threshold.
``dataset_genes.parquet``
    one row per gene, pooled over the eligible 3p blocks of the dataset's analysis states (regime-eligible states;
    for kidney, which has no regime rule, every state with an eligible 3p block), with ``n_states_<t>pct``
    (analysis states k with the gene in U_k) and ``in_U_<t>pct`` (U = union of U_k).
``design/*.csv``, ``marginals_meta.json``
    this dataset's rows of the design tables, and provenance (extract hashes, PRESPECIFIED keys, timings; paths
    relative to the repository or to EXT/BW).  Design tables: ``qc`` (cells by selection step), ``blocks`` (every
    block of candidate cells), ``states`` (fate of every source label), ``state_review`` (per state: manual-
    annotation share, broad_cell_class mix, tissues, source-label blocks per donor x tissue, lexical nesting),
    ``universe`` (U_k and U sizes), ``edge_sets``, ``donors``, ``libraries`` and ``runs`` (QC, extracted and
    in_cap cells per 10X run of every eligible block).

Edge-set sizes (``edge_sets``) combine the reference with one-gene quantities only.  E_ref = CollecTRI
non-complex pairs with the TF a Lambert TF in U and the target in U (TF != target).  For the primary dataset an
edge-state (e, k) is E1-eligible when both genes are in U_k and >= J_min donors have an eligible block of k in
which *each* gene passes ``block_detected`` (two one-gene indicators; no cell-level co-detection), for J_min in
``J_MIN_CANDIDATES``; E1 = edges with >= 2 eligible states.  ``tables`` adds the E2 lineage-detection counts: E_ref
pairs with both genes detected in >= 10% (sensitivity 5%) of a lineage's cells, read from pseudotime's
``gene_split.csv`` (before the R2_t screen, which is not computed yet).

``tables`` combines the per-dataset rows into ``common.TABLES/design_{qc,blocks,states,state_review,universe,
edge_sets,donors,libraries,runs}.csv`` (small, no outcome information) and writes
``common.REPORTS/g1_design_summary.md`` from those tables and, when they exist, pseudotime's
``design_lineages.csv`` and per-lineage ``tissue_state_counts.csv`` / ``donors.csv`` / ``gene_split.csv``.  The
pseudotime stage runs after this one, so rerun ``tables`` after it for the lineage sections and the E2 counts.

Outcome blindness (plan section 4): nothing here involves two genes of the data.  Every array has at most one gene
axis and every table at most one gene column; ``check`` (and the end of each dataset run and of ``tables``)
verifies the stored outputs.

    PYTHONPATH=src python -m sagmb.data.marginals all            # immune, lung, kidney, then tables
    PYTHONPATH=src python -m sagmb.data.marginals kidney         # one dataset (also immune, lung)
    PYTHONPATH=src python -m sagmb.data.marginals tables         # design tables + G1 summary from stored outputs
    PYTHONPATH=src python -m sagmb.data.marginals check          # outcome-blindness check of the stored outputs
    PYTHONPATH=src python -m sagmb.data.marginals immune_subset_20000 --extract-root DIR   # smoke runs only

Cost (smoke runs, 2 threads): the 20k subset (13,495 extracted cells, 375 blocks) takes 25-30 s and 1.5 GiB peak
RSS; memory grows with blocks x genes (the decontX pass holds five accumulators over the blocks plus the
blocks above the cap, about 36 B per row and gene) and with ``--nnz-per-chunk`` (about 80 B per chunk nonzero).
Each count file is opened once and read sequentially.

Options: ``--extract-root DIR`` (default ``OUT_EXT/extract``), ``--out DIR`` (default ``OUT/marginals``),
``--tables-dir DIR`` (default ``common.TABLES``), ``--reports-dir DIR`` (default ``common.REPORTS``),
``--pseudotime-dir DIR`` (default ``OUT/pseudotime``), ``--lineages-table FILE`` (default
``<tables-dir>/design_lineages.csv``), ``--datasets ...`` and ``--allow-missing`` (``tables``/``all``),
``--force-busy`` / ``--wait-busy MIN`` (machine-load guard of a direct run; under ``sagmb.reproduce_all``, which
sets ``SAGMB_RUN_ID``, the pipeline's guard applies).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import resource
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp

from .. import common
from . import extracted as ex
from . import inputs
from . import states as st

DATASETS = ex.DATASETS
BUSY_EXIT = 75                                   # exit code for a busy machine (as extract, pseudotime, reproduce_all)
SMOKE_DATASETS = ("immune_subset_20000",)        # tests and smoke runs only; never in the committed tables by default
# gene detection within a block (decontX): PRESPECIFIED shared.block_gene_detection
BLOCK_GENE_DETECTION = dict(common.PRESPECIFIED["shared"]["block_gene_detection"])
# J_min candidates of the F2 switching rule (PLAN_DRAFT 4.1: 5, else 8, else 16); decision row marg_edge_sets
J_MIN_CANDIDATES = (5, 8, 16)
# E2 evaluability detection in a lineage's cells: PRESPECIFIED leadlag.evaluability_screen (primary, sensitivity)
E2_LINEAGE_DETECTION = (common.PRESPECIFIED["leadlag"]["evaluability_screen"]["detection_primary"],
                        common.PRESPECIFIED["leadlag"]["evaluability_screen"]["detection_sensitivity"])
BLOCK_VECTORS = ("n_cells", "sum_loglib", "sumsq_loglib")
DECONTX_ARRAYS = ("n_nonzero", "sum_x", "sumsq_x", "sum_x_loglib", "sum_counts")
RAW_ARRAYS = ("n_nonzero_raw", "sum_yt", "sumsq_yt", "sum_y_s2")
SUM_ARRAYS = DECONTX_ARRAYS + RAW_ARRAYS
INT_ARRAYS = frozenset({"n_nonzero", "n_nonzero_raw"})
NNZ_PER_CHUNK = 2_000_000                 # peak memory grows by about 80 B per chunk nonzero
CHUNK_CACHE_BYTES = 32 * 2**20            # h5py chunk cache: a chunk shared by two row ranges is decompressed once
DESIGN_TABLES = ("qc", "blocks", "states", "state_review", "universe", "edge_sets", "donors", "libraries", "runs")
EDGE_SETS = {
    "CollecTRI": "CollecTRI non-complex pairs (OmniPath 2026-10-07), unique symbol pairs",
    "CollecTRI mapped": "pairs of extract genes (symbol, else feature_name; TF != target)",
    "E_ref": "mapped pairs with the TF a Lambert TF in U and the target in U",
    "E_ref in U_k": "E_ref pairs with both genes in U_k (state k)",
    "E1 edge-states": "E_ref pairs with both genes in U_k and >= J_min donors with an eligible block of k in which "
                      "each gene passes block detection",
    "E1 any state": "E_ref pairs with >= 1 E1-eligible state",
    "E1": "E_ref pairs with >= 2 E1-eligible states",
    "E2 lineage detection": "E_ref pairs with both genes detected in >= the threshold of the lineage's cells "
                            "(pseudotime gene_split.csv; before the R2_t screen)",
}
EDGE_COLUMNS = ["dataset", "edge_set", "state", "lineage", "universe_threshold", "detection_threshold", "j_min",
                "n_pairs", "n_tfs", "n_targets", "n_symbols", "n_symbols_unmapped"]
SUMS_FILE = "block_sums.h5"
REPORT_NAME = "g1_design_summary.md"
PRESPECIFIED_USED = ("block", "block_min_cells", "block_cap", "block_cap_sensitivity", "gene_set",
                     "dominant_gene_regex", "universe_excluded_classes", "universe_detection",
                     "universe_detection_sensitivity", "regime_eligibility", "state_definition", "state_map",
                     "excluded_states", "extract_strata", "log_transform", "counts_log_scale", "counts_scale_L",
                     "nested_levels", "dedup_rule", "datasets")
MIN_FREE_GB = 20.0
# column names that would signal a statistic of two genes (outcome-blindness check)
_PAIR_COLUMNS = {"gene_a", "gene_b", "gene_1", "gene_2", "gene1", "gene2", "tf", "target", "target_gene", "tf_gene",
                 "pair", "edge", "pair_id", "edge_id"}
_PAIR_TOKENS = {"corr", "cor", "cov", "rho", "spearman", "pearson", "coexp", "codet", "codetection", "motif",
                "motifs", "triangle", "lead", "lag", "leadlag"}


def _shared() -> dict:
    return common.PRESPECIFIED["shared"]


def cap_groups() -> dict:
    """{group name: kind}: ``cap<block_cap>`` holds the in_cap cells, ``cap<block_cap_sensitivity>`` every cell."""
    return {f"cap{_shared()['block_cap']}": "in_cap", f"cap{_shared()['block_cap_sensitivity']}": "extracted"}


def primary_group() -> str:
    return f"cap{_shared()['block_cap']}"


def thresholds() -> list[float]:
    """Universe detection thresholds, primary first."""
    return [float(_shared()["universe_detection"])] + [float(t) for t in _shared()["universe_detection_sensitivity"]]


def tlabel(t: float) -> str:
    return f"{int(round(100 * t))}pct"


def paths(dataset: str, out: Path | None = None) -> dict:
    d = (Path(out) if out is not None else common.OUT / "marginals") / dataset
    return {"dir": d, "sums": d / SUMS_FILE, "blocks": d / "blocks.parquet", "genes": d / "genes.parquet",
            "state_genes": d / "state_genes.parquet", "dataset_genes": d / "dataset_genes.parquet",
            "design": d / "design", "meta": d / "marginals_meta.json"}


def _extract_base(dataset: str, extract_root: Path | None) -> Path | None:
    return None if extract_root is None else Path(extract_root) / dataset


def _say(msg: str) -> None:
    print(f"[marginals {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    common.ensure_dir(Path(path).parent)
    tmp = Path(str(path) + ".tmp")
    df.to_csv(tmp, index=False, lineterminator="\n", float_format="%.10g")
    os.replace(tmp, path)


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    common.ensure_dir(Path(path).parent)
    tmp = Path(str(path) + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _peak_rss_mib() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


def display_path(p: Path) -> str:
    """A machine-neutral path for reports and metas: relative to the repository, else ``EXT/...`` or ``BW/...``
    (``inputs._display_path``), else ``.../<name>``."""
    p = Path(p)
    try:
        return p.resolve().relative_to(common.REPO.resolve()).as_posix()
    except (ValueError, OSError):
        pass
    d = inputs._display_path(p)
    return d if d != str(p) else f".../{p.name}"


def _role(dataset: str) -> str:
    return str(_shared()["datasets"].get(st.RULE_ALIASES.get(dataset, dataset), ""))


# ----------------------------------------------------------------------------
# Validation and the block index
# ----------------------------------------------------------------------------


def validate_extract(cells: pd.DataFrame, genes: pd.DataFrame, dataset: str) -> None:
    """The extract contract (``extracted`` docstring) plus the rules marginals relies on; raises ValueError."""
    miss = [c for c in ex.CELL_COLUMNS if c not in cells.columns]
    if miss:
        raise ValueError(f"{dataset}: cells.parquet lacks columns {miss}")
    gmiss = [c for c in ex.GENE_COLUMNS if c not in genes.columns]
    if gmiss:
        raise ValueError(f"{dataset}: genes.parquet lacks columns {gmiss}")
    if not np.array_equal(cells["row"].to_numpy(), np.arange(len(cells))):
        raise ValueError(f"{dataset}: cells.parquet 'row' is not 0..n-1")
    if not np.array_equal(genes["col"].to_numpy(), np.arange(len(genes))):
        raise ValueError(f"{dataset}: genes.parquet 'col' is not 0..p-1")
    bad = set(cells["stratum"].astype(str)) - set(_shared()["extract_strata"])
    if bad:
        raise ValueError(f"{dataset}: unknown strata {sorted(bad)}")
    rank = cells["cap_rank"].to_numpy()
    if not np.array_equal(cells["in_cap"].astype(bool).to_numpy(), rank < _shared()["block_cap"]):
        raise ValueError(f"{dataset}: in_cap differs from cap_rank < block_cap")
    if rank.max(initial=-1) >= _shared()["block_cap_sensitivity"]:
        raise ValueError(f"{dataset}: cap_rank >= block_cap_sensitivity in the extract")
    for c in ("lib_decontx_nondom", "lib_raw_nondom"):
        n = int((cells[c].to_numpy() <= 0).sum())
        if n:
            raise ValueError(f"{dataset}: {n} cells with {c} <= 0 (normalisation undefined)")
    if dataset in ("lung", "kidney"):
        n = int((cells["compartment"].astype(str).str.lower() == "immune").sum())
        if n:
            raise ValueError(f"{dataset}: {n} immune-compartment cells in the extract (dedup_rule: they belong to "
                             "the immune dataset)")


def build_blocks(cells: pd.DataFrame, dataset: str) -> tuple[pd.DataFrame, np.ndarray]:
    """The block index (one row per block_id, sorted) and the block row of every cell.

    Blocks are sorted by stratum, state (no state last), eligibility (eligible first), donor, tissue and id, so the
    eligible blocks of a (stratum, state) are contiguous rows of the arrays.
    """
    c = cells[["block_id", "donor_id", "tissue_in_publication", "cell_type", "stratum", "block_n_qc",
               "block_eligible", "in_cap", "10X_run"]].copy()
    c["state"] = st.cell_states(c["cell_type"]).fillna("").to_numpy()
    g = c.groupby("block_id", sort=True)
    chk = g.agg(n_donor=("donor_id", "nunique"), n_tissue=("tissue_in_publication", "nunique"),
                n_stratum=("stratum", "nunique"), n_nqc=("block_n_qc", "nunique"),
                n_el=("block_eligible", "nunique"), n_state=("state", "nunique"))
    bad = chk[(chk > 1).any(axis=1)]
    if len(bad):
        raise ValueError(f"{dataset}: blocks that are not constant in donor/tissue/stratum/n_qc/eligible/state: "
                         f"{bad.index[:5].tolist()}")
    b = g.agg(donor_id=("donor_id", "first"), tissue_in_publication=("tissue_in_publication", "first"),
              stratum=("stratum", "first"), state=("state", "first"),
              cell_type=("cell_type", lambda s: "; ".join(sorted(set(map(str, s))))),
              n_qc=("block_n_qc", "first"), eligible=("block_eligible", "first"),
              n_extracted=("block_id", "size"), n_in_cap=("in_cap", "sum")).reset_index()
    runs = c[c["in_cap"].astype(bool)].groupby("block_id")["10X_run"].nunique()
    b["n_10X_runs"] = b["block_id"].map(runs).fillna(0).astype(int)
    b["eligible"] = b["eligible"].astype(bool)
    b["n_in_cap"] = b["n_in_cap"].astype(int)
    b["n_qc"] = b["n_qc"].astype(int)
    b["_nostate"] = b["state"] == ""
    b["_inel"] = ~b["eligible"]
    b = b.sort_values(["stratum", "_nostate", "state", "_inel", "donor_id", "tissue_in_publication", "block_id"],
                      kind="mergesort").drop(columns=["_nostate", "_inel"]).reset_index(drop=True)
    b["state"] = b["state"].where(b["state"] != "", None)
    lin = st.lineage_of_state(dataset)
    b["lineage"] = b["state"].map(lambda s: lin.get(s, "") if s is not None else "")
    b.insert(0, "row", np.arange(len(b)))
    el = st.regime_eligibility(b, dataset)
    b["regime_eligible"] = b["state"].isin(set(el.loc[el["eligible"].astype(bool), "state"]))
    row_of = dict(zip(b["block_id"], b["row"]))
    cell_block = cells["block_id"].map(row_of).to_numpy(np.int64)
    return b, cell_block


# ----------------------------------------------------------------------------
# Block sums (one sequential pass per layer)
# ----------------------------------------------------------------------------


def _row_chunks(indptr: np.ndarray, budget: int, max_rows: int = 200_000) -> list[tuple[int, int]]:
    """Half-open row ranges of at most ``budget`` nonzeros (at least one row each)."""
    n = len(indptr) - 1
    out, a = [], 0
    while a < n:
        b = int(np.searchsorted(indptr, indptr[a] + budget, side="right")) - 1
        b = min(max(b, a + 1), n, a + max_rows)
        out.append((a, b))
        a = b
    return out


def _accumulate(path: Path, group: np.ndarray, n_groups: int, n_genes: int, per_cell, names: tuple[str, ...],
                nnz_per_chunk: int) -> dict:
    """Sum per-cell sparse statistics over groups of cells: {name: (n_groups, n_genes) array}.

    The count file is opened once; ``indptr`` is read once and each row range slices ``indices`` and ``data``
    directly (one sequential pass, no per-chunk reopening or reindexing).
    """
    with h5py.File(path, "r", rdcc_nbytes=CHUNK_CACHE_BYTES) as h:
        if not bool(h.attrs.get("complete", False)):
            raise RuntimeError(f"{path} is incomplete (extraction not finished)")
        shape = tuple(int(x) for x in h.attrs["shape"])
        if shape != (len(group), n_genes):
            raise ValueError(f"{path}: shape {shape} != ({len(group)}, {n_genes})")
        indptr = h["indptr"][:]
        ind_ds, dat_ds = h["indices"], h["data"]
        acc = {nm: np.zeros((n_groups, n_genes), dtype=np.int32 if nm in INT_ARRAYS else np.float64)
               for nm in names}
        for a, b in _row_chunks(indptr, nnz_per_chunk):
            lo, hi = int(indptr[a]), int(indptr[b])
            X = sp.csr_matrix((dat_ds[lo:hi], ind_ds[lo:hi], indptr[a:b + 1] - lo), shape=(b - a, n_genes))
            X.eliminate_zeros()
            A = sp.csr_matrix((np.ones(b - a), (group[a:b], np.arange(b - a))), shape=(n_groups, b - a))
            for nm, M in per_cell(X, a, b).items():
                S = (A @ M).tocoo()
                if nm in INT_ARRAYS:
                    acc[nm][S.row, S.col] += np.rint(S.data).astype(np.int32)
                else:
                    acc[nm][S.row, S.col] += S.data
    return acc


def _fold(arr: np.ndarray, n_blocks: int, over: np.ndarray, kind: str) -> np.ndarray:
    """Rows < n_blocks hold the in_cap cells; row n_blocks + i the other extracted cells of block ``over[i]``."""
    val = arr[:n_blocks].copy()
    if kind == "extracted" and len(over):
        val[over] += arr[n_blocks:]
    return val


def _write_group_arrays(h: h5py.File, acc: dict, n_blocks: int, over: np.ndarray) -> None:
    for gname, kind in cap_groups().items():
        grp = h.require_group(gname)
        grp.attrs["cells"] = kind
        for nm, arr in acc.items():
            val = _fold(arr, n_blocks, over, kind)
            if nm in grp:
                del grp[nm]
            ch = (max(1, min(n_blocks, 64)), max(1, min(val.shape[1], 2048)))
            ds = grp.create_dataset(nm, data=val, chunks=ch, compression="gzip", compression_opts=4, shuffle=True)
            ds.attrs["axes"] = "blocks,genes"


def _hash_list(xs) -> str:
    return hashlib.sha256("\n".join(map(str, xs)).encode()).hexdigest()


def cell_groups(cells: pd.DataFrame, blocks: pd.DataFrame, cell_block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Accumulator row of every cell and the blocks above the cap.

    An in_cap cell goes to its block's row; any other extracted cell to row ``n_blocks + i`` of its block
    ``over[i]`` (only blocks with cells beyond the cap get such a row).
    """
    B = len(blocks)
    in_cap = cells["in_cap"].astype(bool).to_numpy()
    over = np.flatnonzero(blocks["n_extracted"].to_numpy() > blocks["n_in_cap"].to_numpy())
    slot = np.full(B, -1, dtype=np.int64)
    slot[over] = np.arange(len(over))
    oc = slot[cell_block[~in_cap]]
    if np.any(oc < 0):
        raise RuntimeError("a cell beyond the cap belongs to a block whose n_extracted equals n_in_cap")
    group = cell_block.astype(np.int64).copy()
    group[~in_cap] = B + oc
    return group, over


def block_sums(dataset: str, cells: pd.DataFrame, genes: pd.DataFrame, blocks: pd.DataFrame,
               cell_block: np.ndarray, extract_base: Path | None, dest: Path,
               nnz_per_chunk: int = NNZ_PER_CHUNK) -> dict:
    """Stream both count layers once and write ``block_sums.h5`` (atomically); returns attributes written."""
    B, G = len(blocks), len(genes)
    group, over = cell_groups(cells, blocks, cell_block)
    n_groups = B + len(over)
    lib_dx = cells["lib_decontx_nondom"].to_numpy(float)
    loglib = np.log(lib_dx)
    lib_raw = cells["lib_raw_nondom"].to_numpy(float)
    sf_median = float(np.median(lib_raw))
    s = ex.size_factors(lib_raw)
    p = ex.paths(dataset, extract_base)
    tmp = Path(str(dest) + ".tmp")
    common.ensure_dir(dest.parent)
    if tmp.exists():
        tmp.unlink()

    def like(X, data):                      # same sparsity pattern, shared index arrays
        return sp.csr_matrix((data, X.indices, X.indptr), shape=X.shape)

    def decontx_stats(X, a, b):
        y = X.data.astype(np.float64)
        x = ex.log1p_cp10k(X, lib_dx[a:b])
        if not (np.array_equal(x.indices, X.indices) and np.array_equal(x.indptr, X.indptr)):
            raise RuntimeError("log1p_cp10k changed the sparsity pattern")
        xd = x.data.astype(np.float64)
        ll = np.repeat(loglib[a:b], np.diff(X.indptr))
        return {"n_nonzero": like(X, np.ones_like(y)), "sum_x": like(X, xd), "sumsq_x": like(X, xd ** 2),
                "sum_x_loglib": like(X, xd * ll), "sum_counts": like(X, y)}

    def raw_stats(X, a, b):
        y = X.data.astype(np.float64)
        inv = np.repeat(1.0 / s[a:b], np.diff(X.indptr))
        yt = y * inv
        return {"n_nonzero_raw": like(X, np.ones_like(y)), "sum_yt": like(X, yt), "sumsq_yt": like(X, yt ** 2),
                "sum_y_s2": like(X, y * inv ** 2)}

    vec = {"n_cells": np.bincount(group, minlength=n_groups).astype(np.float64),
           "sum_loglib": np.bincount(group, weights=loglib, minlength=n_groups),
           "sumsq_loglib": np.bincount(group, weights=loglib ** 2, minlength=n_groups)}
    timing = {}
    with h5py.File(tmp, "w") as h:
        for gname, kind in cap_groups().items():
            grp = h.require_group(gname)
            grp.attrs["cells"] = kind
            for nm, v in vec.items():
                val = _fold(v, B, over, kind)
                if nm == "n_cells":
                    val = np.rint(val).astype(np.int32)
                    exp = blocks["n_in_cap" if kind == "in_cap" else "n_extracted"].to_numpy(np.int32)
                    if not np.array_equal(val, exp):
                        raise RuntimeError(f"{dataset}: cells per block of {gname} differ from the block index")
                grp.create_dataset(nm, data=val).attrs["axes"] = "blocks"
        for layer, fn, names in (("decontx", decontx_stats, DECONTX_ARRAYS), ("raw", raw_stats, RAW_ARRAYS)):
            t0 = time.time()
            acc = _accumulate(p[layer], group, n_groups, G, fn, names, nnz_per_chunk)
            _write_group_arrays(h, acc, B, over)
            del acc
            timing[layer] = round(time.time() - t0, 2)
            _say(f"{dataset}: {layer} sums of {B} blocks x {G} genes in {timing[layer]:.1f} s")
        attrs = {"dataset": dataset, "n_blocks": B, "n_genes": G, "n_blocks_over_cap": int(len(over)),
                 "blocks_sha256": _hash_list(blocks["block_id"]), "genes_sha256": _hash_list(genes["ensembl_id"]),
                 "size_factor_median_raw": sf_median,
                 "x": "log1p_cp10k(decontX counts, lib_decontx_nondom); log-scale moments, not rank-scale",
                 "l": "log(lib_decontx_nondom)",
                 "L": "y~ = raw counts / s, s = lib_raw_nondom / median(lib_raw_nondom) over the dataset's extracted "
                      "cells; V = var(y~) - mean(Y / s^2), R = V / var(y~)",
                 "complete": True}
        for k, v in attrs.items():
            h.attrs[k] = v
    os.replace(tmp, dest)
    return {**attrs, "timing_s": timing}


def read_block_sums(path: Path, group: str | None = None, rows: slice | None = None,
                    names: tuple[str, ...] | None = None) -> dict:
    """Arrays of one group of ``block_sums.h5`` (rows: a slice of blocks; names: default every array)."""
    g = group or primary_group()
    with h5py.File(path, "r") as h:
        if not bool(h.attrs.get("complete", False)):
            raise RuntimeError(f"{path} is incomplete")
        grp = h[g]
        sl = rows if rows is not None else slice(None)
        return {nm: grp[nm][sl] for nm in (names or BLOCK_VECTORS + SUM_ARRAYS)}


# ----------------------------------------------------------------------------
# Pooled per-gene moments (one gene at a time; no gene pair)
# ----------------------------------------------------------------------------


def _ss_within(sq: np.ndarray, s: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Within-block sum of squares, summed over blocks: sum_b (sumsq_b - sum_b^2 / n_b)."""
    nn = np.where(n > 0, n, 1).astype(float)[:, None]
    return np.clip(sq - s ** 2 / nn, 0.0, None).sum(axis=0)


def _depth_within(a: dict) -> tuple[np.ndarray, float]:
    """Within-block cross products of x with l = log lib, summed over blocks (per gene), and the within-block
    sum of squares of l: sum_b sum_i (x - xbar_b)(l - lbar_b) and sum_b sum_i (l - lbar_b)^2."""
    n = a["n_cells"].astype(float)
    nn = np.where(n > 0, n, 1.0)
    lbar = a["sum_loglib"] / nn
    cp = (a["sum_x_loglib"] - a["sum_x"] * lbar[:, None]).sum(axis=0)
    ssl = float(np.clip(a["sumsq_loglib"] - a["sum_loglib"] ** 2 / nn, 0.0, None).sum())
    return cp, ssl


MOMENT_COLUMNS = ("detection", "mean_x", "var_x", "var_x_within", "depth_slope_x", "mean_counts", "mean_yt",
                  "var_yt", "var_yt_within", "mean_y_s2", "V_hat", "R_hat", "R_hat_total")


def pooled_moments(a: dict) -> dict:
    """Per-gene moments pooled over the blocks of ``a`` (arrays of ``read_block_sums`` restricted to them).

    ``var_*`` is over the pooled cells (1/(N-1)); ``var_*_within`` is the pooled within-block variance
    (1/(N-B)); ``depth_slope_x`` the pooled within-block least-squares slope of x on log lib;
    ``R_hat`` = (var_yt_within - mean(Y/s^2)) / var_yt_within; ``R_hat_total`` the same with var_yt.
    """
    n = a["n_cells"].astype(float)
    N, k = float(n.sum()), int((n > 0).sum())
    G = a["sum_x"].shape[1]
    nan = np.full(G, np.nan)
    if N < 2:
        return {"n_cells": int(N), "n_blocks": k, "n_nonzero": a["n_nonzero"].sum(axis=0).astype(np.int64),
                **{c: nan.copy() for c in MOMENT_COLUMNS}}
    nz = a["n_nonzero"].sum(axis=0).astype(np.int64)
    sx, sxx = a["sum_x"].sum(axis=0), a["sumsq_x"].sum(axis=0)
    sy, syy = a["sum_yt"].sum(axis=0), a["sumsq_yt"].sum(axis=0)
    mx, my = sx / N, sy / N
    var_x = np.clip(sxx - N * mx ** 2, 0.0, None) / (N - 1)
    var_y = np.clip(syy - N * my ** 2, 0.0, None) / (N - 1)
    dfw = N - k
    var_xw = _ss_within(a["sumsq_x"], a["sum_x"], n) / dfw if dfw > 0 else nan.copy()
    var_yw = _ss_within(a["sumsq_yt"], a["sum_yt"], n) / dfw if dfw > 0 else nan.copy()
    cp, ssl = _depth_within(a)
    corr = a["sum_y_s2"].sum(axis=0) / N
    with np.errstate(invalid="ignore", divide="ignore"):
        V = var_yw - corr
        R = np.where(var_yw > 0, V / var_yw, np.nan)
        Rt = np.where(var_y > 0, (var_y - corr) / var_y, np.nan)
    return {"n_cells": int(N), "n_blocks": k, "n_nonzero": nz, "detection": nz / N, "mean_x": mx, "var_x": var_x,
            "var_x_within": var_xw, "depth_slope_x": cp / ssl if ssl > 0 else nan.copy(),
            "mean_counts": a["sum_counts"].sum(axis=0) / N, "mean_yt": my, "var_yt": var_y,
            "var_yt_within": var_yw, "mean_y_s2": corr, "V_hat": V, "R_hat": R, "R_hat_total": Rt}


def block_detected(n_nonzero: np.ndarray, n_cells: np.ndarray) -> np.ndarray:
    """(blocks x genes) bool: the gene has >= min_nonzero nonzero cells and >= min_fraction nonzero in the block."""
    n = np.asarray(n_cells, dtype=float)[:, None]
    return (n_nonzero >= BLOCK_GENE_DETECTION["min_nonzero"]) & (n_nonzero >= BLOCK_GENE_DETECTION["min_fraction"] * n)


def _donor_any(det: np.ndarray, donors: np.ndarray) -> tuple[np.ndarray, list]:
    """(donors x genes) bool: any block of the donor passes."""
    uniq = sorted(set(donors.tolist()))
    out = np.zeros((len(uniq), det.shape[1]), dtype=bool)
    for i, d in enumerate(uniq):
        out[i] = det[donors == d].any(axis=0)
    return out, uniq


def analysis_states(eligibility: pd.DataFrame, dataset: str) -> list[str]:
    """Regime-eligible states; for a dataset without a regime rule, every state with an eligible 3p block."""
    if st.regime_rule(dataset) is None:
        return sorted(eligibility.loc[eligibility["n_eligible_blocks"] > 0, "state"].tolist())
    return sorted(eligibility.loc[eligibility["eligible"].astype(bool), "state"].tolist())


def gene_tables(sums_path: Path, blocks: pd.DataFrame, genes: pd.DataFrame, dataset: str,
                eligibility: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(state_genes, dataset_genes, design_universe rows) from the in_cap block sums."""
    G = len(genes)
    excluded = genes["gene_class"].astype(str).isin(set(_shared()["universe_excluded_classes"])).to_numpy()
    is_tf = genes["is_tf"].astype(bool).to_numpy()
    ths = thresholds()
    an_states = set(analysis_states(eligibility, dataset))
    gcols = genes[["col", "ensembl_id", "symbol"]].reset_index(drop=True)
    tot = None                                  # running dataset-level sums over the analysis states (3p)
    donor_det: dict = {}
    n_states = {t: np.zeros(G, dtype=np.int32) for t in ths}
    state_rows, uni_rows = [], []
    el = blocks[blocks["eligible"] & blocks["state"].notna()]
    for (stratum, state), bs in el.groupby(["stratum", "state"], sort=True):
        r = bs["row"].to_numpy()
        if not np.array_equal(r, np.arange(r[0], r[-1] + 1)):
            raise RuntimeError(f"{dataset}: eligible blocks of {stratum}/{state} are not contiguous rows")
        a = read_block_sums(sums_path, rows=slice(int(r[0]), int(r[-1]) + 1))
        m = pooled_moments(a)
        det_b = block_detected(a["n_nonzero"], a["n_cells"])
        dany, dlist = _donor_any(det_b, bs["donor_id"].astype(str).to_numpy())
        df = gcols.copy()
        df.insert(0, "state", state)
        df.insert(0, "stratum", stratum)
        df["regime_eligible"] = state in set(eligibility.loc[eligibility["eligible"].astype(bool), "state"])
        df["n_blocks"] = m["n_blocks"]
        df["n_cells"] = m["n_cells"]
        for c in ("n_nonzero",) + MOMENT_COLUMNS:
            df[c] = m[c]
        df["n_donors"] = len(dlist)
        df["n_donors_detected"] = dany.sum(axis=0).astype(np.int32)
        if stratum == st.ELIGIBILITY_STRATUM:
            urow = {"dataset": dataset, "state": state, "regime_eligible": bool(df["regime_eligible"].iloc[0]),
                    "analysis_state": state in an_states, "n_blocks": m["n_blocks"], "n_donors": len(dlist),
                    "n_cells": m["n_cells"]}
            for t in ths:
                inu = (m["detection"] >= t) & ~excluded
                df[f"in_U_{tlabel(t)}"] = inu
                urow[f"n_genes_{tlabel(t)}"] = int(inu.sum())
                urow[f"n_tfs_{tlabel(t)}"] = int((inu & is_tf).sum())
                if state in an_states:
                    n_states[t] += inu.astype(np.int32)
            uni_rows.append(urow)
            if state in an_states:
                part = {nm: a[nm].sum(axis=0) for nm in SUM_ARRAYS}
                part["ssw_x"] = _ss_within(a["sumsq_x"], a["sum_x"], a["n_cells"])
                part["ssw_yt"] = _ss_within(a["sumsq_yt"], a["sum_yt"], a["n_cells"])
                part["cp_xl"], part["ss_l"] = _depth_within(a)
                part["N"] = float(a["n_cells"].sum())
                part["k"] = int((a["n_cells"] > 0).sum())
                tot = part if tot is None else {kk: tot[kk] + part[kk] for kk in tot}
                for d, row in zip(dlist, dany):
                    donor_det[d] = donor_det[d] | row if d in donor_det else row.copy()
        else:
            for t in ths:
                df[f"in_U_{tlabel(t)}"] = pd.array([pd.NA] * G, dtype="boolean")
        state_rows.append(df)
    cols_u = [f"in_U_{tlabel(t)}" for t in ths]
    if state_rows:
        sg = pd.concat(state_rows, ignore_index=True)
        for c in cols_u:
            sg[c] = sg[c].astype("boolean")
    else:
        sg = pd.DataFrame(columns=["stratum", "state", "col", "ensembl_id", "symbol"])
    dg = genes[["col", "ensembl_id", "symbol", "feature_name", "gene_class", "is_tf"]].reset_index(drop=True).copy()
    dg["universe_excluded_class"] = excluded
    dg["n_analysis_states"] = len(an_states)
    if tot is not None:
        N, k = tot["N"], tot["k"]
        mx, my = tot["sum_x"] / N, tot["sum_yt"] / N
        corr = tot["sum_y_s2"] / N
        dg["n_cells"] = int(N)
        dg["n_nonzero"] = tot["n_nonzero"].astype(np.int64)
        dg["detection"] = tot["n_nonzero"] / N
        dg["mean_x"] = mx
        dg["var_x"] = np.clip(tot["sumsq_x"] - N * mx ** 2, 0, None) / max(N - 1, 1)
        dg["var_x_within"] = tot["ssw_x"] / (N - k) if N > k else np.nan
        dg["depth_slope_x"] = tot["cp_xl"] / tot["ss_l"] if tot["ss_l"] > 0 else np.nan
        dg["mean_counts"] = tot["sum_counts"] / N
        var_y = np.clip(tot["sumsq_yt"] - N * my ** 2, 0, None) / max(N - 1, 1)
        var_yw = tot["ssw_yt"] / (N - k) if N > k else np.full(G, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            dg["R_hat"] = np.where(var_yw > 0, (var_yw - corr) / var_yw, np.nan)
            dg["R_hat_total"] = np.where(var_y > 0, (var_y - corr) / var_y, np.nan)
        dd = np.vstack(list(donor_det.values())) if donor_det else np.zeros((0, G), bool)
        dg["n_donors"] = len(donor_det)
        dg["n_donors_detected"] = dd.sum(axis=0).astype(np.int32)
    else:
        for c in ("n_cells", "n_nonzero", "detection", "mean_x", "var_x", "var_x_within", "depth_slope_x",
                  "mean_counts", "R_hat", "R_hat_total", "n_donors", "n_donors_detected"):
            dg[c] = np.nan
    for t in ths:
        dg[f"n_states_{tlabel(t)}"] = n_states[t]
        dg[f"in_U_{tlabel(t)}"] = n_states[t] > 0
    dg["in_U"] = dg[f"in_U_{tlabel(ths[0])}"]
    union = {"dataset": dataset, "state": "U (union of the analysis states)", "regime_eligible": pd.NA,
             "analysis_state": pd.NA, "n_blocks": int(sum(r["n_blocks"] for r in uni_rows if r["analysis_state"])),
             "n_donors": int(len(donor_det)), "n_cells": int(tot["N"]) if tot is not None else 0}
    for t in ths:
        inu = dg[f"in_U_{tlabel(t)}"].to_numpy(bool)
        union[f"n_genes_{tlabel(t)}"] = int(inu.sum())
        union[f"n_tfs_{tlabel(t)}"] = int((inu & is_tf).sum())
    uni = pd.DataFrame(uni_rows + [union])
    return sg, dg, uni


# ----------------------------------------------------------------------------
# Edge-set sizes (reference pairs and one-gene indicators; no statistic of two genes)
# ----------------------------------------------------------------------------


def reference_pairs() -> pd.DataFrame:
    """CollecTRI non-complex pairs (``inputs.load_collectri``, hash-checked) as unique upper-case symbol pairs
    ``tf_symbol``, ``target_symbol``."""
    c = inputs.load_collectri(columns=["source_genesymbol", "target_genesymbol"])
    df = pd.DataFrame({"tf_symbol": c["source_genesymbol"].astype(str).str.upper(),
                       "target_symbol": c["target_genesymbol"].astype(str).str.upper()})
    return df.drop_duplicates().reset_index(drop=True)


def map_reference_pairs(pairs: pd.DataFrame, genes: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    """Gene columns (tf, target) of the reference pairs, unique, TF != target, and mapping counts.

    A symbol maps to the extract genes with that ``symbol`` (HGNC-approved), else to those with that
    ``feature_name`` (upper case); an unmatched symbol drops its pairs.
    """
    pairs = pairs[["tf_symbol", "target_symbol"]].drop_duplicates()
    cols = genes["col"].to_numpy(np.int64)
    by = {"symbol": {}, "feature_name": {}}
    for key, d in by.items():
        for v, c in zip(genes[key].astype(str).str.upper(), cols):
            d.setdefault(v, []).append(int(c))
    syms = sorted(set(pairs["tf_symbol"]) | set(pairs["target_symbol"]))
    lut = {v: by["symbol"].get(v) or by["feature_name"].get(v) or [] for v in syms}
    a, b = [], []
    for u, v in zip(pairs["tf_symbol"], pairs["target_symbol"]):
        for i in lut[u]:
            for j in lut[v]:
                if i != j:
                    a.append(i)
                    b.append(j)
    ab = np.unique(np.array([a, b], dtype=np.int64).T.reshape(-1, 2), axis=0)
    stats = {"n_pairs": int(len(pairs)), "n_tfs": int(pairs["tf_symbol"].nunique()),
             "n_targets": int(pairs["target_symbol"].nunique()), "n_symbols": len(syms),
             "n_symbols_unmapped": int(sum(not x for x in lut.values()))}
    return ab[:, 0], ab[:, 1], stats


def _edge_row(dataset: str, edge_set: str, a: np.ndarray, b: np.ndarray, **kw) -> dict:
    r = {c: pd.NA for c in EDGE_COLUMNS}
    r.update(dataset=dataset, edge_set=edge_set, state="", lineage="", n_pairs=int(len(a)),
             n_tfs=int(len(np.unique(a))), n_targets=int(len(np.unique(b))))
    r.update(kw)
    return r


def _edge_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=EDGE_COLUMNS)
    for c in ("j_min", "n_pairs", "n_tfs", "n_targets", "n_symbols", "n_symbols_unmapped"):
        df[c] = df[c].astype("Int64")
    for c in ("universe_threshold", "detection_threshold"):
        df[c] = df[c].astype("Float64")
    return df


def edge_set_rows(sums_path: Path, blocks: pd.DataFrame, genes: pd.DataFrame, dataset: str,
                  eligibility: pd.DataFrame, dataset_genes: pd.DataFrame, ref_pairs: pd.DataFrame) -> pd.DataFrame:
    """Sizes of E_ref (every dataset) and of the E1 edge-states and E1 at each J_min (primary dataset).

    Only one-gene quantities enter: U membership and, per block, each gene's ``block_detected`` indicator; an
    edge-state counts the donors with a block in which each of the two indicators is true.
    """
    if not np.array_equal(dataset_genes["col"].to_numpy(), np.arange(len(genes))):
        raise ValueError(f"{dataset}: dataset_genes is not in gene column order")
    a, b, stats = map_reference_pairs(ref_pairs, genes)
    is_tf = genes["is_tf"].astype(bool).to_numpy()
    excluded = genes["gene_class"].astype(str).isin(set(_shared()["universe_excluded_classes"])).to_numpy()
    ths = thresholds()
    rows = [_edge_row(dataset, "CollecTRI", [], [], **stats), _edge_row(dataset, "CollecTRI mapped", a, b)]
    for t in ths:
        inu = dataset_genes[f"in_U_{tlabel(t)}"].to_numpy(bool)
        m = is_tf[a] & inu[a] & inu[b]
        rows.append(_edge_row(dataset, "E_ref", a[m], b[m], universe_threshold=t))
    if _role(dataset) != "primary":
        return _edge_frame(rows)
    t0 = ths[0]
    inu = dataset_genes[f"in_U_{tlabel(t0)}"].to_numpy(bool)
    m = is_tf[a] & inu[a] & inu[b]
    ea, eb = a[m], b[m]
    n_ok = {J: np.zeros(len(ea), dtype=np.int32) for J in J_MIN_CANDIDATES}
    el = blocks[blocks["eligible"] & (blocks["stratum"] == st.ELIGIBILITY_STRATUM)]
    for state in analysis_states(eligibility, dataset):
        bs = el[el["state"] == state]
        if not len(bs):
            continue
        r = bs["row"].to_numpy()
        if not np.array_equal(r, np.arange(r[0], r[-1] + 1)):
            raise RuntimeError(f"{dataset}: eligible blocks of {state} are not contiguous rows")
        arr = read_block_sums(sums_path, rows=slice(int(r[0]), int(r[-1]) + 1), names=("n_cells", "n_nonzero"))
        det = block_detected(arr["n_nonzero"], arr["n_cells"])
        uk = (arr["n_nonzero"].sum(axis=0) / float(arr["n_cells"].sum()) >= t0) & ~excluded
        idx = np.flatnonzero(uk[ea] & uk[eb])
        rows.append(_edge_row(dataset, "E_ref in U_k", ea[idx], eb[idx], state=state, universe_threshold=t0))
        donors = bs["donor_id"].astype(str).to_numpy()
        nd = np.zeros(len(idx), dtype=np.int32)
        for d in sorted(set(donors)):
            dd = det[donors == d]
            nd += (dd[:, ea[idx]] & dd[:, eb[idx]]).any(axis=0)      # each gene's indicator, same block
        for J in J_MIN_CANDIDATES:
            ok = idx[nd >= J]
            n_ok[J][ok] += 1
            rows.append(_edge_row(dataset, "E1 edge-states", ea[ok], eb[ok], state=state, universe_threshold=t0,
                                  j_min=J))
    for J in J_MIN_CANDIDATES:
        for name, k in (("E1 any state", 1), ("E1", 2)):
            sel = n_ok[J] >= k
            rows.append(_edge_row(dataset, name, ea[sel], eb[sel], universe_threshold=t0, j_min=J))
    return _edge_frame(rows)


def e2_rows(datasets: list[str], out: Path | None, pt: dict, ref_pairs: pd.DataFrame | None = None) -> pd.DataFrame:
    """E2 lineage-detection counts: E_ref pairs (primary U) with both genes detected in >= each threshold of
    ``E2_LINEAGE_DETECTION`` of a lineage's cells (pseudotime ``gene_split.csv``, column ``detect_frac``)."""
    rows = []
    t0 = thresholds()[0]
    lins = common.PRESPECIFIED["leadlag"]["lineages"]
    for lineage, f in sorted((pt or {}).get("gene_split", {}).items()):
        for d in datasets:
            if st.RULE_ALIASES.get(d, d) != lins[lineage]["dataset"]:
                continue
            dg = pd.read_parquet(paths(d, out)["dataset_genes"])
            gs = pd.read_csv(f, usecols=["ensembl_id", "detect_frac"]).drop_duplicates("ensembl_id")
            det = dg["ensembl_id"].map(gs.set_index("ensembl_id")["detect_frac"]).to_numpy(float)
            if ref_pairs is None:
                ref_pairs = reference_pairs()
            a, b, _ = map_reference_pairs(ref_pairs, dg)
            inu = dg[f"in_U_{tlabel(t0)}"].to_numpy(bool)
            m = dg["is_tf"].astype(bool).to_numpy()[a] & inu[a] & inu[b]
            with np.errstate(invalid="ignore"):
                for thr in E2_LINEAGE_DETECTION:
                    mm = m & (det[a] >= thr) & (det[b] >= thr)
                    rows.append(_edge_row(d, "E2 lineage detection", a[mm], b[mm], lineage=lineage,
                                          universe_threshold=t0, detection_threshold=thr))
    return _edge_frame(rows)


# ----------------------------------------------------------------------------
# Design tables (per dataset)
# ----------------------------------------------------------------------------


STRATA_COUNTED = ("3p", "5p", "other")         # strata of the extract's selection counts ("total" is their sum)


def _strata_rows(counts: dict, step: str, dataset: str, order: int, source: str) -> list[dict]:
    rows = []
    for s in STRATA_COUNTED:
        v = counts.get(s)
        if isinstance(v, (int, np.integer)) and (s != "other" or v):
            rows.append({"dataset": dataset, "stratum": s, "order": order, "step": step, "n_cells": int(v),
                         "source": source})
    return rows


def design_qc(cells: pd.DataFrame, blocks: pd.DataFrame, meta_ex: dict, dataset: str) -> pd.DataFrame:
    """Cells by selection step: the steps the extract records (``extract_meta.json`` selection) and the analysis
    subsets of marginals (``cells.parquet``)."""
    rows, order = [], 0
    sel = meta_ex.get("selection") or {}
    for r in sel.get("steps") or []:
        rows += _strata_rows(r, str(r["step"]), dataset, order, "extract_meta.selection.steps")
        order += 1
    for grp in ("qc_failed", "extraction_set_by_reason"):
        for k, v in (sel.get(grp) or {}).items():
            if isinstance(v, dict):
                rows += _strata_rows(v, f"{grp}: {k}", dataset, order, f"extract_meta.selection.{grp}")
                order += 1
    regime = set(blocks.loc[blocks["regime_eligible"], "state"])
    an = set(analysis_states(st.regime_eligibility(blocks, dataset), dataset))
    state = st.cell_states(cells["cell_type"])
    el_block = cells["block_eligible"].astype(bool)
    cap = cells["in_cap"].astype(bool)
    steps = [("extracted", None), ("extracted, eligible blocks", el_block),
             ("extracted, lineage cells of ineligible blocks", ~el_block), ("in_cap", cap),
             ("in_cap, eligible blocks", cap & el_block),
             ("in_cap, eligible blocks, with a state", cap & el_block & state.notna()),
             ("in_cap, eligible blocks, regime-eligible state", cap & el_block & state.isin(regime)),
             ("in_cap, eligible blocks, analysis state", cap & el_block & state.isin(an))]
    for name, mask in steps:
        for s in ("3p", "5p"):
            m = cells["stratum"].astype(str) == s
            if mask is not None:
                m = m & mask
            rows.append({"dataset": dataset, "stratum": s, "order": order, "step": f"marginals: {name}",
                         "n_cells": int(m.sum()), "source": "cells.parquet"})
        order += 1
    return pd.DataFrame(rows, columns=["dataset", "stratum", "order", "step", "n_cells", "source"])


EXTRACT_BLOCK_COLUMNS = ["block_id", "donor_id", "tissue_in_publication", "cell_type", "stratum", "state",
                         "lineage_state", "n_candidates", "n_qc", "eligible", "n_extracted", "n_in_cap"]


def read_extract_blocks(dataset: str, extract_base: Path | None) -> pd.DataFrame | None:
    """The extract's ``blocks.parquet`` (every block of candidate cells, extracted or not), or None if absent."""
    p = ex.paths(dataset, extract_base)["dir"] / "blocks.parquet"
    if not p.exists():
        return None
    b = pd.read_parquet(p)
    miss = [c for c in EXTRACT_BLOCK_COLUMNS if c not in b.columns]
    if miss:
        raise ValueError(f"{dataset}: {p} lacks columns {miss}")
    return b


def check_extract_blocks(xb: pd.DataFrame, blocks: pd.DataFrame, dataset: str) -> None:
    """The extract's block table must agree with the blocks derived from cells.parquet (and with states.py)."""
    if not xb["block_id"].is_unique:
        raise ValueError(f"{dataset}: the extract's blocks.parquet repeats block ids")
    x = xb.set_index("block_id")
    miss = sorted(set(blocks["block_id"]) - set(x.index))
    if miss:
        raise ValueError(f"{dataset}: extracted blocks missing from the extract's blocks.parquet: {miss[:5]}")
    gone = x[(x["n_extracted"] > 0) & ~x.index.isin(blocks["block_id"])]
    if len(gone):
        raise ValueError(f"{dataset}: blocks.parquet lists extracted blocks without cells: {gone.index[:5].tolist()}")
    b = blocks.set_index("block_id")
    for c in ("n_qc", "eligible", "n_extracted", "n_in_cap"):
        bad = b.index[x.loc[b.index, c].to_numpy() != b[c].to_numpy()]
        if len(bad):
            raise ValueError(f"{dataset}: {c} differs between blocks.parquet and cells.parquet: {bad[:5].tolist()}")
    mine = xb["cell_type"].map(st.state_of)
    theirs = xb["state"].where(xb["state"].notna(), None)
    bad = xb.loc[[a != b_ for a, b_ in zip(mine, theirs)], "cell_type"].unique()
    if len(bad):
        raise ValueError(f"{dataset}: the extract's state differs from states.state_of for {list(bad)[:5]}")


def _step_count(meta_ex: dict, step: str, stratum: str) -> int | None:
    for r in (meta_ex.get("selection") or {}).get("steps") or []:
        if r.get("step") == step and isinstance(r.get(stratum), (int, np.integer)):
            return int(r[stratum])
    return None


def design_states(cells: pd.DataFrame, blocks: pd.DataFrame, xblocks: pd.DataFrame | None, meta_ex: dict,
                  dataset: str) -> pd.DataFrame:
    """Fate of every source label (``states.label_fates``) with its 3p cell counts.

    ``n_cells`` are the label's QC cells in 10x 3' v3 (from the extract's block table; without it, the extracted
    cells).  Labels the extract drops before QC appear as one aggregated row each: the excluded states and, for
    lung and kidney, the immune compartment (counts from the selection steps).
    """
    s3 = st.ELIGIBILITY_STRATUM
    lab = cells["cell_type"].astype(str)
    m3 = cells["stratum"].astype(str) == s3
    n_ext = lab[m3].value_counts()
    n_cap = lab[m3 & cells["in_cap"].astype(bool)].value_counts()
    if xblocks is not None:
        x3 = xblocks[xblocks["stratum"].astype(str) == s3]
        g = x3.groupby("cell_type")
        labels = pd.DataFrame({"label": sorted(set(xblocks["cell_type"].astype(str)))})
        labels["n_candidates"] = labels["label"].map(g["n_candidates"].sum()).fillna(0).astype(int)
        labels["n_cells"] = labels["label"].map(g["n_qc"].sum()).fillna(0).astype(int)
        labels["n_label_blocks_eligible"] = labels["label"].map(g["eligible"].sum()).fillna(0).astype(int)
        src = "QC cells of the label in the source (3p)"
    else:
        labels = pd.DataFrame({"label": sorted(set(lab))})
        labels["n_candidates"] = pd.NA
        labels["n_cells"] = labels["label"].map(n_ext).fillna(0).astype(int)
        labels["n_label_blocks_eligible"] = labels["label"].map(
            blocks[blocks["stratum"] == s3].groupby("cell_type")["eligible"].sum()).fillna(0).astype(int)
        src = "extracted cells of the label (3p)"
    labels["n_cells_extracted"] = labels["label"].map(n_ext).fillna(0).astype(int)
    labels["n_cells_in_cap"] = labels["label"].map(n_cap).fillna(0).astype(int)
    labels["excluded_dedup"] = False
    labels["n_cells_source"] = src
    extra = []
    a, b = _step_count(meta_ex, "compartment_rule", s3), _step_count(meta_ex, "excluded_states_dropped", s3)
    if a is not None and b is not None:
        extra.append({"label": "(excluded states: " + "; ".join(_shared()["excluded_states"]) + ")",
                      "n_cells": a - b, "excluded_dedup": False,
                      "n_cells_source": "3p cells dropped by the extract (steps compartment_rule - "
                                        "excluded_states_dropped)"})
    a, b = _step_count(meta_ex, "assay_extracted", s3), _step_count(meta_ex, "compartment_rule", s3)
    if dataset in ("lung", "kidney") and a is not None and b is not None:
        extra.append({"label": "(immune compartment)", "n_cells": a - b, "excluded_dedup": True,
                      "n_cells_source": "3p cells dropped by the extract (steps assay_extracted - compartment_rule)"})
    fates_in = pd.concat([labels, pd.DataFrame(extra)], ignore_index=True) if extra else labels
    if xblocks is not None:                    # every candidate block (eligible blocks are all extracted)
        xs = xblocks.assign(state=xblocks["cell_type"].map(st.state_of))
        el = st.regime_eligibility(xs[xs["n_qc"] > 0], dataset)
    else:
        el = st.regime_eligibility(blocks, dataset)
    fates = st.label_fates(fates_in[["label", "n_cells", "excluded_dedup"]], el, dataset)
    ex_lab = fates["label"].str.startswith("(excluded states")
    fates.loc[ex_lab, "fate"] = "excluded_anucleate"
    fates.loc[ex_lab, "state"] = None
    fates.loc[ex_lab, "reason"] = "anucleate states (shared.excluded_states), dropped by the extract before QC"
    cols = ["n_candidates", "n_label_blocks_eligible", "n_cells_extracted", "n_cells_in_cap", "n_cells_source"]
    out = fates.join(fates_in.set_index("label")[cols], on="label")
    for c in ("n_candidates", "n_label_blocks_eligible", "n_cells_extracted", "n_cells_in_cap"):
        out[c] = out[c].astype("Int64")
    return out


def design_blocks(blocks: pd.DataFrame, xblocks: pd.DataFrame | None, dataset: str) -> pd.DataFrame:
    """Every block of candidate cells (extract's block table; without it, the extracted blocks)."""
    b = blocks.rename(columns={"donor_id": "donor", "tissue_in_publication": "tissue"})
    cols = ["block_id", "donor", "tissue", "cell_type", "state", "stratum", "lineage", "n_candidates", "n_qc",
            "n_extracted", "n_in_cap", "n_10X_runs", "eligible", "regime_eligible", "extracted"]
    if xblocks is None:
        t = b.copy()
        t["n_candidates"] = pd.NA
    else:
        t = xblocks.rename(columns={"donor_id": "donor", "tissue_in_publication": "tissue"}).copy()
        t["state"] = t["cell_type"].map(st.state_of)
        info = b.set_index("block_id")[["n_10X_runs"]]
        t = t.join(info, on="block_id")
        lin = st.lineage_of_state(dataset)
        t["lineage"] = t["state"].map(lambda s: lin.get(s, "") if s is not None else "")
        reg = set(blocks.loc[blocks["regime_eligible"], "state"])
        t["regime_eligible"] = t["state"].isin(reg)
    t["extracted"] = t["n_extracted"] > 0
    t["n_10X_runs"] = t["n_10X_runs"].astype("Int64")
    t["n_candidates"] = t["n_candidates"].astype("Int64")
    t = t[cols].copy()
    t.insert(1, "dataset", dataset)
    return t


def read_extract_block_runs(dataset: str, extract_base: Path | None, blocks: pd.DataFrame) -> pd.DataFrame | None:
    """QC cells per (block, 10X run) from the extract's optional ``block_runs.parquet`` (``block_id``, ``10X_run``,
    ``n_qc``), checked against the block index; None when the extract does not write it."""
    p = ex.paths(dataset, extract_base)["dir"] / "block_runs.parquet"
    if not p.exists():
        return None
    r = pd.read_parquet(p)
    miss = [c for c in ("block_id", "10X_run", "n_qc") if c not in r.columns]
    if miss:
        raise ValueError(f"{dataset}: {p} lacks columns {miss}")
    r = r[["block_id", "10X_run", "n_qc"]].copy()
    r["10X_run"] = r["10X_run"].astype(str)
    if r.duplicated(["block_id", "10X_run"]).any():
        raise ValueError(f"{dataset}: {p} repeats (block_id, 10X_run)")
    tot = r.groupby("block_id")["n_qc"].sum()
    b = blocks.set_index("block_id")["n_qc"]
    if len(b.index.difference(tot.index)) or not np.array_equal(tot.reindex(b.index).to_numpy(), b.to_numpy()):
        raise ValueError(f"{dataset}: {p} QC counts per run do not sum to the blocks' n_qc")
    return r


def design_runs(c: pd.DataFrame, blocks: pd.DataFrame, block_runs: pd.DataFrame | None,
                dataset: str) -> pd.DataFrame:
    """Cells per 10X run of every eligible block: ``n_qc`` (QC cells: exact when the block has <=
    block_cap_sensitivity QC cells, since all are extracted; else from the extract's block_runs table, NA without
    it), ``n_extracted`` and ``n_in_cap``.  ``n_runs`` counts the runs of the in_cap cells (as ``n_10X_runs``)."""
    cap_s = int(_shared()["block_cap_sensitivity"])
    elb = blocks[blocks["eligible"]].set_index("block_id")
    e = c[c["block_id"].isin(elb.index)].copy()
    e["10X_run"] = e["10X_run"].astype(str)
    e["in_cap"] = e["in_cap"].astype(bool)
    t = (e.groupby(["block_id", "10X_run"], sort=True).agg(n_extracted=("in_cap", "size"), n_in_cap=("in_cap", "sum"))
         .reset_index().rename(columns={"10X_run": "run"}))
    if block_runs is not None:
        br = block_runs.rename(columns={"10X_run": "run", "n_qc": "n_qc_extract"})
        br = br[br["block_id"].isin(elb.index)]
        t = t.merge(br, on=["block_id", "run"], how="outer")
        t[["n_extracted", "n_in_cap"]] = t[["n_extracted", "n_in_cap"]].fillna(0)
    t["n_extracted"] = t["n_extracted"].astype(int)
    t["n_in_cap"] = t["n_in_cap"].astype(int)
    t["dataset"] = dataset
    for col, src in (("donor", "donor_id"), ("tissue", "tissue_in_publication"), ("state", "state"),
                     ("stratum", "stratum"), ("n_qc_block", "n_qc"), ("n_runs", "n_10X_runs")):
        t[col] = t["block_id"].map(elb[src])
    known = (t["n_qc_block"] <= cap_s).to_numpy()
    t["n_qc"] = pd.array(np.where(known, t["n_extracted"], 0), dtype="Int64")
    if block_runs is not None:
        got = t["n_qc_extract"].astype("Int64")
        if (known & got.notna().to_numpy() & (got.fillna(-1).to_numpy() != t["n_extracted"].to_numpy())).any():
            raise ValueError(f"{dataset}: block_runs n_qc differs from the extracted cells of an uncapped block")
        if (got.fillna(10**9).to_numpy() < t["n_extracted"].to_numpy()).any():
            raise ValueError(f"{dataset}: block_runs n_qc is below the extracted cells of a run")
        t.loc[~known, "n_qc"] = got[~known]
    else:
        t.loc[~known, "n_qc"] = pd.NA
    cols = ["block_id", "dataset", "donor", "tissue", "state", "stratum", "n_qc_block", "n_runs", "run", "n_qc",
            "n_extracted", "n_in_cap"]
    return t[cols].sort_values(["block_id", "run"], kind="mergesort").reset_index(drop=True)


def _as_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _mix(s: pd.Series, top: int = 4) -> str:
    """'a=0.90; b=0.08; other=0.02' (shares of the most frequent values, ties by name)."""
    if not len(s):
        return ""
    vc = s.astype(str).value_counts().sort_index().sort_values(ascending=False, kind="mergesort") / len(s)
    parts = [f"{k}={v:.2f}" for k, v in vc.head(top).items()]
    if len(vc) > top:
        parts.append(f"other={vc.iloc[top:].sum():.2f}")
    return "; ".join(parts)


STATE_REVIEW_COLUMNS = [
    "dataset", "stratum", "state", "regime_eligible", "analysis_state", "n_source_labels", "source_labels", "n_qc",
    "n_eligible_blocks", "n_donors", "n_cells", "manually_annotated_share", "n_broad_classes",
    "broad_cell_class_mix", "n_tissues", "largest_tissue", "largest_tissue_share", "n_donor_tissue_units",
    "n_units_multi_label", "max_label_blocks_per_unit", "n_units_over_cap", "lexical_parents"]


def design_state_review(cells: pd.DataFrame, blocks: pd.DataFrame, xblocks: pd.DataFrame | None,
                        dataset: str) -> pd.DataFrame:
    """Per state with a 3p block of QC cells: its source labels and their QC cells, and over the analysis cells
    (in_cap cells of eligible 3p blocks) the manual-annotation share, the broad_cell_class mix and the tissues;
    per donor x tissue unit the number of source-label blocks and the units whose pooled in_cap cells exceed
    block_cap; the kept labels that name-nest it (``states.lexical_parents``)."""
    s3 = st.ELIGIBILITY_STRATUM
    cap = int(_shared()["block_cap"])
    src = xblocks if xblocks is not None else blocks
    xs = src[src["stratum"].astype(str) == s3][["cell_type", "n_qc"]].copy()
    xs["state"] = xs["cell_type"].map(st.state_of)
    xs = xs[xs["state"].notna() & (xs["n_qc"] > 0)]
    regime = set(blocks.loc[blocks["regime_eligible"], "state"])
    an = set(analysis_states(st.regime_eligibility(blocks, dataset), dataset))
    nested = st.lexical_parents(sorted(set(xs["state"])))
    c = cells[(cells["stratum"].astype(str) == s3) & cells["in_cap"].astype(bool)
              & cells["block_eligible"].astype(bool)]
    cst = st.cell_states(c["cell_type"]).to_numpy()
    eb_all = blocks[(blocks["stratum"] == s3) & blocks["eligible"] & blocks["state"].notna()]
    rows = []
    for state, xb in xs.groupby("state", sort=True):
        lab = xb.groupby("cell_type")["n_qc"].sum().sort_index()
        d = c[cst == state]
        eb = eb_all[eb_all["state"] == state]
        units = eb.groupby(["donor_id", "tissue_in_publication"]).agg(n=("block_id", "size"), m=("n_in_cap", "sum"))
        tis = d["tissue_in_publication"].astype(str).value_counts().sort_index()
        tis = tis.sort_values(ascending=False, kind="mergesort")
        rows.append({
            "dataset": dataset, "stratum": s3, "state": state, "regime_eligible": state in regime,
            "analysis_state": state in an, "n_source_labels": int(len(lab)),
            "source_labels": "; ".join(f"{k} ({int(v)})" for k, v in lab.items()), "n_qc": int(lab.sum()),
            "n_eligible_blocks": int(len(eb)), "n_donors": int(eb["donor_id"].nunique()), "n_cells": int(len(d)),
            "manually_annotated_share": float(_as_bool(d["manually_annotated"]).mean()) if len(d) else np.nan,
            "n_broad_classes": int(d["broad_cell_class"].astype(str).nunique()),
            "broad_cell_class_mix": _mix(d["broad_cell_class"]), "n_tissues": int(len(tis)),
            "largest_tissue": str(tis.index[0]) if len(tis) else "",
            "largest_tissue_share": float(tis.iloc[0] / len(d)) if len(d) else np.nan,
            "n_donor_tissue_units": int(len(units)), "n_units_multi_label": int((units["n"] >= 2).sum()),
            "max_label_blocks_per_unit": int(units["n"].max()) if len(units) else 0,
            "n_units_over_cap": int((units["m"] > cap).sum()),
            "lexical_parents": "; ".join(nested.get(state, []))})
    return pd.DataFrame(rows, columns=STATE_REVIEW_COLUMNS)


def design_tables(cells: pd.DataFrame, blocks: pd.DataFrame, xblocks: pd.DataFrame | None, universe: pd.DataFrame,
                  meta_ex: dict, dataset: str, edge_sets: pd.DataFrame | None = None,
                  block_runs: pd.DataFrame | None = None) -> dict:
    """This dataset's rows of every design table (outcome-free: labels, cells, donors, libraries, set sizes)."""
    c = cells[["block_id", "donor_id", "tissue_in_publication", "cell_type", "stratum", "sex", "development_stage",
               "10X_run", "in_cap", "block_eligible", "lib_decontx_all", "lib_decontx_nondom"]].copy()
    c["state"] = st.cell_states(c["cell_type"])
    ana = c[c["in_cap"].astype(bool) & c["block_eligible"].astype(bool) & c["state"].notna()]
    regime = set(blocks.loc[blocks["regime_eligible"], "state"])
    # donors
    rows = []
    for (donor, stratum), d in ana.groupby(["donor_id", "stratum"], sort=True):
        rows.append({"dataset": dataset, "donor": donor, "stratum": stratum,
                     "sex": "; ".join(sorted(set(d["sex"].astype(str)))),
                     "development_stage": "; ".join(sorted(set(d["development_stage"].astype(str)))),
                     "n_cells": int(len(d)), "n_blocks": int(d["block_id"].nunique()),
                     "n_states": int(d["state"].nunique()),
                     "n_regime_states": int(d.loc[d["state"].isin(regime), "state"].nunique()),
                     "n_tissues": int(d["tissue_in_publication"].nunique())})
    t_donors = pd.DataFrame(rows)
    # libraries
    rows = []
    for (stratum, state), d in ana.groupby(["stratum", "state"], sort=True):
        lib = d["lib_decontx_nondom"].to_numpy(float)
        dom = 1.0 - lib / d["lib_decontx_all"].to_numpy(float)
        q = np.quantile(lib, [0.25, 0.5, 0.75])
        qd = np.quantile(dom, [0.25, 0.5, 0.75])
        rows.append({"dataset": dataset, "stratum": stratum, "state": state, "regime_eligible": state in regime,
                     "n_cells": int(len(d)), "lib_decontx_nondom_q25": q[0], "lib_decontx_nondom_median": q[1],
                     "lib_decontx_nondom_q75": q[2], "dominant_fraction_q25": qd[0],
                     "dominant_fraction_median": qd[1], "dominant_fraction_q75": qd[2]})
    t_lib = pd.DataFrame(rows)
    t_runs = design_runs(c, blocks, block_runs, dataset)
    return {"qc": design_qc(cells, blocks, meta_ex, dataset), "blocks": design_blocks(blocks, xblocks, dataset),
            "states": design_states(cells, blocks, xblocks, meta_ex, dataset),
            "state_review": design_state_review(cells, blocks, xblocks, dataset), "universe": universe,
            "edge_sets": edge_sets if edge_sets is not None else _edge_frame([]),
            "donors": t_donors, "libraries": t_lib, "runs": t_runs}


# ----------------------------------------------------------------------------
# Outcome-blindness check
# ----------------------------------------------------------------------------


def table_violations(p: Path) -> list[str]:
    """Signs of a two-gene statistic in one stored table (parquet or CSV): pair columns, association-like column
    names, or a gene that occurs twice within (stratum, state)."""
    out = []
    p = Path(p)
    columns = list(pq.read_schema(p).names) if p.suffix == ".parquet" else list(pd.read_csv(p, nrows=0).columns)
    cols = [str(c).lower() for c in columns]
    pair = sorted(set(cols) & _PAIR_COLUMNS)
    if pair:
        out.append(f"{p.name}: pair columns {pair}")
    tok = [c for c in cols if set(re.split(r"[^a-z0-9]+", c)) & _PAIR_TOKENS]
    if tok:
        out.append(f"{p.name}: association-like columns {tok}")
    if "ensembl_id" in columns:
        keys = [c for c in ("stratum", "state") if c in columns] + ["ensembl_id"]
        df = pd.read_parquet(p, columns=keys) if p.suffix == ".parquet" else pd.read_csv(p, usecols=keys)
        if df.duplicated(keys).any():
            out.append(f"{p.name}: a gene occurs twice within {keys[:-1] or 'the table'}")
    return out


def two_gene_violations(out_dir: Path) -> list[str]:
    """Signs of a two-gene statistic in stored marginals outputs (empty list if none).

    An HDF5 array may have at most one gene axis (declared ``axes`` in {blocks; blocks,genes}); a table may have
    at most one gene-identifier kind per row (``table_violations``).
    """
    out = []
    root = Path(out_dir)
    for p in sorted(root.rglob("*.h5")):
        with h5py.File(p, "r") as h:
            n_genes = int(h.attrs.get("n_genes", -1))

            def visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    axes = str(obj.attrs.get("axes", ""))
                    if axes not in ("blocks", "blocks,genes"):
                        out.append(f"{p.name}:{name}: undeclared axes {axes!r}")
                    if obj.ndim > 2 or (obj.ndim == 2 and n_genes >= 0 and list(obj.shape).count(n_genes) > 1):
                        out.append(f"{p.name}:{name}: shape {obj.shape} has more than one gene axis")
            h.visititems(visit)
    for p in sorted(list(root.rglob("*.parquet")) + list(root.rglob("*.csv"))):
        out += table_violations(p)
    return out


# ----------------------------------------------------------------------------
# One dataset
# ----------------------------------------------------------------------------


def _prespecified_used() -> dict:
    return {k: _shared()[k] for k in PRESPECIFIED_USED}


def check_block_counts(blocks: pd.DataFrame, dataset: str) -> None:
    """Every block has min(n_qc, block_cap_sensitivity) extracted and min(n_qc, block_cap) in_cap cells (the
    extract keeps every QC cell below the sensitivity cap), so per-run QC counts of uncapped blocks are exact."""
    sh = _shared()
    n = blocks["n_qc"].to_numpy()
    bad = blocks.loc[(blocks["n_extracted"].to_numpy() != np.minimum(n, sh["block_cap_sensitivity"]))
                     | (blocks["n_in_cap"].to_numpy() != np.minimum(n, sh["block_cap"])), "block_id"]
    if len(bad):
        raise ValueError(f"{dataset}: blocks whose extracted / in_cap cells differ from the caps of n_qc: "
                         f"{bad.tolist()[:5]}")


def run_dataset(dataset: str, extract_root: Path | None = None, out: Path | None = None,
                nnz_per_chunk: int = NNZ_PER_CHUNK, ref_pairs: pd.DataFrame | None = None) -> dict:
    """Block sums, gene tables and design rows of one dataset; returns its meta.

    ``ref_pairs`` (``reference_pairs`` format) replaces the CollecTRI pairs of the edge-set sizes (tests).
    """
    t0 = time.time()
    base = _extract_base(dataset, extract_root)
    pe = ex.paths(dataset, base)
    for k in ("cells", "genes", "decontx", "raw", "meta"):
        if not pe[k].exists():
            raise FileNotFoundError(f"{dataset}: extract file missing: {pe[k]}")
    meta_ex = ex.read_meta(dataset, base)
    if meta_ex.get("status", "complete") != "complete":
        raise RuntimeError(f"{dataset}: extract status is {meta_ex.get('status')!r}, not 'complete'")
    cells = ex.read_cells(dataset, base)
    genes = ex.read_genes(dataset, base)
    validate_extract(cells, genes, dataset)
    blocks, cell_block = build_blocks(cells, dataset)
    check_block_counts(blocks, dataset)
    xblocks = read_extract_blocks(dataset, base)
    if xblocks is not None:
        check_extract_blocks(xblocks, blocks, dataset)
    block_runs = read_extract_block_runs(dataset, base, blocks)
    ref_source = "supplied by the caller"
    if ref_pairs is None:
        ref_pairs, ref_source = reference_pairs(), "CollecTRI non-complex pairs (inputs.load_collectri)"
    po = paths(dataset, out)
    common.ensure_dir(po["dir"])
    n_rows = len(blocks) + int((blocks["n_extracted"] > blocks["n_in_cap"]).sum())
    est_gb = 2 * len(blocks) * len(genes) * (7 * 8 + 2 * 4) / 2**30
    common.check_free_space(po["dir"], MIN_FREE_GB + est_gb)
    _say(f"{dataset}: {len(cells)} cells, {len(blocks)} blocks ({n_rows} accumulator rows), {len(genes)} genes "
         f"(<= {est_gb:.2f} GiB of sums)")
    attrs = block_sums(dataset, cells, genes, blocks, cell_block, base, po["sums"], nnz_per_chunk)
    eligibility = st.regime_eligibility(blocks, dataset)
    sg, dg, uni = gene_tables(po["sums"], blocks, genes, dataset, eligibility)
    edges = edge_set_rows(po["sums"], blocks, genes, dataset, eligibility, dg, ref_pairs)
    _write_parquet(blocks, po["blocks"])
    _write_parquet(genes.reset_index(drop=True), po["genes"])
    _write_parquet(sg, po["state_genes"])
    _write_parquet(dg, po["dataset_genes"])
    design = design_tables(cells, blocks, xblocks, uni, meta_ex, dataset, edges, block_runs)
    for name, df in design.items():
        _write_csv(df, po["design"] / f"{name}.csv")
    viol = two_gene_violations(po["dir"])
    if viol:
        raise RuntimeError(f"{dataset}: outcome-blindness check failed: {viol}")
    files = {p.relative_to(po["dir"]).as_posix(): common.sha256_file(p)
             for p in sorted(po["dir"].rglob("*")) if p.is_file() and p.name != po["meta"].name}
    source = {k: v for k, v in (meta_ex.get("source") or {}).items() if k != "path"}
    meta = {"dataset": dataset, "created": dt.datetime.now().isoformat(timespec="seconds"),
            "git_head": common.git_head(), "extract_dir": display_path(pe["dir"]),
            "extract_meta_sha256": common.sha256_file(pe["meta"]),
            "extract_source": source,
            "extract_selection_sha256": (meta_ex.get("selection") or {}).get("selection_sha256"),
            "extract_block_table": xblocks is not None,
            "extract_block_runs": block_runs is not None,
            "ig_tr_diagnostic": meta_ex.get("ig_tr_diagnostic"),
            "n_cells": int(len(cells)), "n_genes": int(len(genes)), "n_blocks": int(len(blocks)),
            "block_sums": {k: v for k, v in attrs.items() if k not in ("x", "l", "L")},
            "analysis_states": analysis_states(eligibility, dataset),
            "regime_rule": st.regime_rule(dataset),
            "block_gene_detection": BLOCK_GENE_DETECTION,
            "j_min_candidates": list(J_MIN_CANDIDATES),
            "reference_pairs": {"source": ref_source, "n_pairs": int(len(ref_pairs)),
                                "sha256": _hash_list(ref_pairs["tf_symbol"] + "|" + ref_pairs["target_symbol"])},
            "prespecified_used": _prespecified_used(),
            "prespecified_used_sha256": hashlib.sha256(common.canonical_json(_prespecified_used()).encode())
            .hexdigest(),
            "two_gene_check": "passed", "wall_s": round(time.time() - t0, 2),
            "peak_rss_mib": round(_peak_rss_mib(), 1), "outputs_sha256": files}
    common.write_json(meta, po["meta"])
    _say(f"{dataset}: done in {meta['wall_s']:.1f} s (peak RSS {meta['peak_rss_mib']:.0f} MiB)")
    return meta


# ----------------------------------------------------------------------------
# Committed tables and the G1 summary
# ----------------------------------------------------------------------------


def _sort_table(name: str, df: pd.DataFrame) -> pd.DataFrame:
    keys = {"qc": ["dataset", "order"], "blocks": ["dataset", "block_id"], "states": ["dataset", "label"],
            "state_review": ["dataset", "stratum", "state"], "universe": ["dataset"], "edge_sets": ["dataset"],
            "donors": ["dataset", "donor", "stratum"], "libraries": ["dataset", "stratum", "state"],
            "runs": ["dataset", "block_id", "run"]}[name]
    return df.sort_values(keys, kind="mergesort").reset_index(drop=True)


def stored_datasets(out: Path | None = None) -> list[str]:
    return [d for d in DATASETS + SMOKE_DATASETS if (paths(d, out)["design"] / "blocks.csv").exists()]


def read_pseudotime(pseudotime_dir: Path | None = None, lineages_table: Path | None = None,
                    tables_dir: Path | None = None) -> dict:
    """Outputs of ``sagmb.leadlag.pseudotime`` that the G1 summary shows, where present: ``design_lineages.csv``
    and, per lineage, ``tissue_state_counts.csv``, ``donors.csv`` and the path of ``gene_split.csv``."""
    pdir = Path(pseudotime_dir) if pseudotime_dir is not None else common.OUT / "pseudotime"
    lt = Path(lineages_table) if lineages_table is not None else \
        Path(tables_dir if tables_dir is not None else common.TABLES) / "design_lineages.csv"
    pt = {"dir": pdir, "display": display_path(pdir), "lineages_display": display_path(lt), "lineages": None,
          "tissue_state_counts": {}, "donors": {}, "gene_split": {}}
    if lt.exists():
        pt["lineages"] = pd.read_csv(lt, keep_default_na=False, na_values=[""])
    for lin in common.PRESPECIFIED["leadlag"]["lineages"]:
        d = pdir / lin
        for key in ("tissue_state_counts", "donors"):
            if (d / f"{key}.csv").exists():
                pt[key][lin] = pd.read_csv(d / f"{key}.csv", keep_default_na=False, na_values=[""])
        if (d / "gene_split.csv").exists():
            pt["gene_split"][lin] = d / "gene_split.csv"
    return pt


def write_tables(datasets: list[str], out: Path | None = None, tables_dir: Path | None = None,
                 reports_dir: Path | None = None, pseudotime_dir: Path | None = None,
                 lineages_table: Path | None = None, ref_pairs: pd.DataFrame | None = None) -> dict:
    """Combine the per-dataset design rows into ``design_*.csv`` (plus the E2 counts from pseudotime's gene split)
    and write the G1 summary; returns the paths."""
    td = Path(tables_dir) if tables_dir is not None else common.TABLES
    rd = Path(reports_dir) if reports_dir is not None else common.REPORTS
    pt = read_pseudotime(pseudotime_dir, lineages_table, td)
    tabs = {}
    for name in DESIGN_TABLES:
        parts = []
        for d in datasets:
            p = paths(d, out)["design"] / f"{name}.csv"
            if not p.exists():
                raise FileNotFoundError(f"{d}: {p} missing; run python -m sagmb.data.marginals {d}")
            parts.append(pd.read_csv(p, keep_default_na=False, na_values=[""]))
        if name == "edge_sets":
            e2 = e2_rows(datasets, out, pt, ref_pairs)
            parts = [_edge_frame(x.to_dict("records")) for x in parts + ([e2] if len(e2) else [])]
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        tabs[name] = _sort_table(name, df) if len(df) else df
    written = {}
    for name, df in tabs.items():
        p = td / f"design_{name}.csv"
        _write_csv(df, p)
        written[name] = p
    viol = [v for p in written.values() for v in table_violations(p)]
    if viol:
        raise RuntimeError(f"outcome-blindness check of the design tables failed: {viol}")
    rep = rd / REPORT_NAME
    common.ensure_dir(rd)
    metas = {d: json.loads(paths(d, out)["meta"].read_text()) for d in datasets if paths(d, out)["meta"].exists()}
    rep.write_text(g1_summary(tabs, datasets, td, metas, pt))
    written["report"] = rep
    return written


def _fmt(v) -> str:
    if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        if float(v).is_integer() or abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.4g}" if abs(v) >= 1 else f"{v:.3g}"
    return str(v).replace("|", "/")


def _md(df: pd.DataFrame, cols: list[str] | None = None) -> str:
    if df is None or not len(df):
        return "_(none)_\n"
    d = df[[c for c in cols if c in df.columns]] if cols else df
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    body = ["| " + " | ".join(_fmt(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep] + body) + "\n"


def _lineage_cells(blocks: pd.DataFrame) -> pd.DataFrame:
    """Lineage-state cells of the block table (3p, in_cap, any block size) per state; no tissue rule (the rule
    is applied by the pseudotime stage)."""
    rows = []
    for name, lin in common.PRESPECIFIED["leadlag"]["lineages"].items():
        for ds in sorted(blocks["dataset"].unique()):
            if st.RULE_ALIASES.get(ds, ds) != lin["dataset"]:
                continue
            bl = blocks[(blocks["dataset"] == ds) & (blocks["stratum"] == st.ELIGIBILITY_STRATUM)
                        & blocks["state"].isin(lin["states"])]
            for s in lin["states"]:
                b = bl[bl["state"] == s]
                rows.append({"lineage": name, "dataset": ds, "role": lin["role"], "state": s,
                             "root": s == lin["root"], "n_cells_in_cap": int(b["n_in_cap"].sum()),
                             "n_donors": int(b.loc[b["n_in_cap"] > 0, "donor"].nunique()),
                             "n_tissues": int(b.loc[b["n_in_cap"] > 0, "tissue"].nunique()),
                             "n_eligible_blocks": int(_as_bool(b["eligible"]).sum())})
    return pd.DataFrame(rows, columns=["lineage", "dataset", "role", "state", "root", "n_cells_in_cap", "n_donors",
                                       "n_tissues", "n_eligible_blocks"])


def _report_date(metas: dict) -> str:
    days = sorted(str((m or {}).get("created", ""))[:10] for m in metas.values() if (m or {}).get("created"))
    return f"(marginals runs of {days[-1]})" if days else "(no marginals run date recorded)"


def g1_summary(tabs: dict, datasets: list[str], tables_dir: Path, metas: dict | None = None,
               pt: dict | None = None) -> str:
    """The G1 design summary (markdown); every number is read from ``tabs``, the dataset metas and the pseudotime
    outputs ``pt`` (``read_pseudotime``).  Paths are machine-neutral and the date is that of the runs."""
    sh = _shared()
    metas = metas or {}
    pt = pt or {"display": "(not given)", "lineages": None, "tissue_state_counts": {}, "donors": {},
                "gene_split": {}}
    ths = thresholds()
    L = []
    w = L.append
    w("# G1 design summary (stage S1, outcome-blind)\n")
    w(f"Generated by `python -m sagmb.data.marginals tables` {_report_date(metas)} from the design tables in "
      f"`{display_path(tables_dir)}` (`design_*.csv`) and the pseudotime outputs in `{pt['display']}` (section 7). "
      "Every number below is read from those files; thresholds are quoted from PRESPECIFIED or the module constants. "
      "Only marginal and design quantities exist at this stage: no statistic involving two genes of the data was "
      "computed (the edge-set sizes of section 5 combine the reference with one-gene indicators).\n")
    w(f"Datasets: {', '.join(datasets)}. Block = {sh['block']} (stratum separate), eligible with >= "
      f"{sh['block_min_cells']} QC cells; analysis cap {sh['block_cap']} cells per block, cap sensitivity "
      f"{sh['block_cap_sensitivity']}.\n")
    qc, bl, sts, uni = tabs["qc"], tabs["blocks"], tabs["states"], tabs["universe"]
    don, lib, runs = tabs["donors"], tabs["libraries"], tabs["runs"]
    es, sr = tabs["edge_sets"], tabs["state_review"]

    w("## 1. Cell selection\n")
    w("Steps of the extract (counted in the source file) followed by the analysis subsets of marginals "
      "(counted in the extract); cells per stratum.\n")
    for d in datasets:
        q = qc[qc["dataset"] == d]
        if len(q):
            pv = q.pivot_table(index=["order", "step", "source"], columns="stratum", values="n_cells",
                               aggfunc="first").reset_index().sort_values("order")
            w(f"**{d}**\n")
            w(_md(pv, ["step"] + list(STRATA_COUNTED) + ["source"]))

    w("## 2. Eligible regimes and donors\n")
    for d in datasets:
        rule = st.regime_rule(d)
        w(f"**{d}**: rule: {rule['text'] if rule else 'none (no regime_eligibility rule for this dataset)'}.\n")
        b3 = bl[(bl["dataset"] == d) & (bl["stratum"] == st.ELIGIBILITY_STRATUM) & bl["state"].notna()]
        el = b3[_as_bool(b3["eligible"])]
        tab = (el.groupby("state").agg(n_donors_with_eligible_block=("donor", "nunique"),
                                       n_eligible_blocks=("block_id", "size"), n_cells_in_cap=("n_in_cap", "sum"))
               .reset_index())
        reg = b3.groupby("state")["regime_eligible"].first()
        tab["regime_eligible"] = _as_bool(tab["state"].map(reg).fillna(False))
        tab = tab.sort_values(["regime_eligible", "n_donors_with_eligible_block"], ascending=False)
        n_reg = int(tab["regime_eligible"].sum())
        donors_reg = el.loc[_as_bool(el["regime_eligible"]), "donor"].nunique()
        w(f"{n_reg} regime-eligible states; {donors_reg} donors have an eligible 3p block of a regime-eligible "
          f"state; {el['donor'].nunique()} donors have any eligible 3p block.\n")
        w(_md(tab, ["state", "regime_eligible", "n_donors_with_eligible_block", "n_eligible_blocks",
                    "n_cells_in_cap"]))
        dd = don[(don["dataset"] == d)]
        if len(dd):
            w(f"Donors ({d}):\n")
            w(_md(dd, ["donor", "stratum", "sex", "development_stage", "n_cells", "n_blocks", "n_states",
                       "n_regime_states", "n_tissues"]))

    w("## 3. Blocks and the cap\n")
    rows = []
    for (d, s), b in bl.groupby(["dataset", "stratum"], sort=True):
        e = b[_as_bool(b["eligible"])]
        qe, ie = int(e["n_qc"].sum()), int(e["n_in_cap"].sum())
        rows.append({"dataset": d, "stratum": s, "blocks": len(b), "eligible_blocks": len(e),
                     "extracted_blocks": int(_as_bool(b["extracted"]).sum()),
                     "eligible_blocks_without_state": int(e["state"].isna().sum()),
                     "median_n_qc_eligible": float(e["n_qc"].median()) if len(e) else np.nan,
                     f"eligible_blocks_over_cap_{sh['block_cap']}": int((e["n_qc"] > sh["block_cap"]).sum()),
                     f"eligible_blocks_over_cap_{sh['block_cap_sensitivity']}":
                         int((e["n_qc"] > sh["block_cap_sensitivity"]).sum()),
                     "qc_cells_eligible_blocks": qe, "extracted_eligible_blocks": int(e["n_extracted"].sum()),
                     "in_cap_eligible_blocks": ie, "in_cap_share_of_qc": ie / qe if qe else np.nan,
                     "cells_extracted": int(b["n_extracted"].sum()), "cells_in_cap": int(b["n_in_cap"].sum())})
    w(_md(pd.DataFrame(rows)))

    w("## 4. Gene universe\n")
    w(f"U_k = protein-coding genes outside the classes {sh['universe_excluded_classes']} detected (decontX count > 0) "
      f"in >= {ths[0]:g} of state k's in_cap 3p cells of eligible blocks (sensitivities "
      f"{', '.join(f'{t:g}' for t in ths[1:])}); U = union over the analysis states (regime-eligible states; for "
      "a dataset without a regime rule, every state with an eligible block). n_tfs = Lambert TFs in the set.\n")
    ucols = ["dataset", "state", "regime_eligible", "analysis_state", "n_donors", "n_cells"] + \
        [f"n_genes_{tlabel(t)}" for t in ths] + [f"n_tfs_{tlabel(t)}" for t in ths]
    w(_md(uni, ucols))

    w("## 5. Edge-set sizes\n")
    w(f"Reference pairs counted with one-gene quantities only (no statistic of two genes). Block detection: >= "
      f"{BLOCK_GENE_DETECTION['min_nonzero']} nonzero cells and >= {BLOCK_GENE_DETECTION['min_fraction']:g} "
      f"nonzero decontX counts among a block's in_cap cells. J_min candidates {list(J_MIN_CANDIDATES)} (the F2 "
      f"switching rule chooses one); U at {ths[0]:g} unless stated; E1 only for the primary dataset.\n")
    for key, text in EDGE_SETS.items():
        w(f"- **{key}**: {text}.")
    w("")
    for d in datasets:
        e = es[es["dataset"] == d] if len(es) else es
        if not len(e):
            continue
        w(f"**{d}**\n")
        w(_md(e[e["edge_set"].isin(["CollecTRI", "CollecTRI mapped", "E_ref"])],
              ["edge_set", "universe_threshold", "n_pairs", "n_tfs", "n_targets", "n_symbols", "n_symbols_unmapped"]))
        e1 = e[e["edge_set"].isin(["E1 any state", "E1"])]
        if len(e1):
            w(_md(e1, ["edge_set", "j_min", "n_pairs", "n_tfs", "n_targets"]))
        ek = e[e["edge_set"] == "E1 edge-states"]
        if len(ek):
            pv = (ek.assign(n=ek["n_pairs"].astype(float))
                  .pivot_table(index="state", columns="j_min", values="n", aggfunc="first"))
            uk = e[e["edge_set"] == "E_ref in U_k"].set_index("state")["n_pairs"]
            tab = pd.DataFrame({"state": pv.index, "E_ref_in_U_k": uk.reindex(pv.index).to_numpy()})
            for J in pv.columns:
                tab[f"E1_edge_states_J{int(J)}"] = pv[J].to_numpy()
            w("E1 edge-states per analysis state:\n")
            w(_md(tab))
        e2 = e[e["edge_set"] == "E2 lineage detection"]
        if len(e2):
            w("E2 lineage-detection counts (before the R2_t screen):\n")
            w(_md(e2, ["lineage", "detection_threshold", "n_pairs", "n_tfs", "n_targets"]))
    if not len(es) or not (es["edge_set"] == "E2 lineage detection").any():
        w("E2 lineage-detection counts: no pseudotime gene split found in "
          f"`{pt['display']}`; rerun `python -m sagmb.data.marginals tables` after the pseudotime stage.\n")

    w("## 6. State review\n")
    w(f"Per state, over its analysis cells (in_cap cells of eligible 3p blocks): the manual-annotation share, the "
      "broad_cell_class mix, the tissues and the share of the largest; per donor x tissue unit, the number of "
      f"source-label blocks and the units whose pooled in_cap cells exceed block_cap ({sh['block_cap']}; source "
      "labels merged into one state keep their own blocks and caps). Lexical parents are kept labels whose words "
      "occur, in order, in the state's name: a proxy for the Cell Ontology parent, which the extract does not "
      "carry (it misses, e.g., regulatory T cell under CD4-positive, alpha-beta T cell).\n")
    nested_all = []
    for d in datasets:
        r = sr[sr["dataset"] == d] if len(sr) else sr
        if not len(r):
            continue
        a = r[_as_bool(r["analysis_state"])]
        w(f"**{d}**: {len(a)} analysis states.\n")
        w(_md(a, ["state", "regime_eligible", "n_cells", "n_donors", "manually_annotated_share",
                  "broad_cell_class_mix", "n_tissues", "largest_tissue", "largest_tissue_share", "n_source_labels",
                  "n_donor_tissue_units", "n_units_multi_label", "max_label_blocks_per_unit", "n_units_over_cap",
                  "lexical_parents"]))
        sh_m = a["manually_annotated_share"].astype(float).dropna()
        if len(sh_m) >= 2:
            lo = sh_m.idxmin()
            rest = sh_m.drop(lo)
            w(f"Lowest manual-annotation share: {a.at[lo, 'state']} {sh_m[lo]:.2f} (other analysis states "
              f"{rest.min():.2f}-{rest.max():.2f}).\n")
        multi = r[r["n_source_labels"].astype(int) >= 2]
        if len(multi):
            w("States with >= 2 source labels (QC cells per label, 3p):\n")
            w(_md(multi, ["state", "regime_eligible", "source_labels", "n_donor_tissue_units",
                          "n_units_multi_label", "n_units_over_cap"]))
        nest = r[r["lexical_parents"].fillna("").astype(str) != ""]
        nested_all.append(nest)
        if len(nest):
            reg = dict(zip(r["state"], _as_bool(r["regime_eligible"])))
            nest = nest.assign(parents_regime_eligible=[
                "; ".join("yes" if reg.get(p, False) else "no" for p in str(x).split("; "))
                for x in nest["lexical_parents"]])
            w("Kept labels nested by name in another kept label:\n")
            w(_md(nest, ["state", "regime_eligible", "n_qc", "n_donors", "lexical_parents",
                         "parents_regime_eligible"]))

    w("## 7. Lineages (pseudotime)\n")
    ll = common.PRESPECIFIED["leadlag"]
    w(f"Lineage cells: {ll['lineage_cells']}. Tissue rule: {ll['lineage_tissue_rule']} (applied by "
      "`sagmb.leadlag.pseudotime`). Lineage-state cells of the block table (3p, in_cap, any block size; before the "
      "tissue rule):\n")
    w(_md(_lineage_cells(bl)))
    lt = pt.get("lineages")
    if lt is not None and len(lt):
        w(f"Design quantities of the pseudotime stage (`{pt['lineages_display']}`; one column per lineage):\n")
        w(_md(lt.set_index("lineage").T.reset_index().rename(columns={"index": "field"})))
    for lin, tsc in sorted(pt.get("tissue_state_counts", {}).items()):
        w(f"**{lin}**: cells per tissue and state (`{pt['display']}/{lin}/tissue_state_counts.csv`).\n")
        w(_md(tsc))
    dr = ll["donor_rule"]
    for lin, dn in sorted(pt.get("donors", {}).items()):
        meet = int(_as_bool(dn["meets_rule"]).sum()) if "meets_rule" in dn.columns else 0
        w(f"**{lin}** donor coverage (`{pt['display']}/{lin}/donors.csv`): {meet} of {len(dn)} donors have >= "
          f"{dr['min_cells_per_tertile']} cells in each tertile of u (the donor rule needs {dr['min_donors']}).\n")
        w(_md(dn, ["donor", "n_cells", "n_t1", "n_t2", "n_t3", "meets_rule", "coverage_deciles"]))
    if lt is None and not pt.get("tissue_state_counts"):
        w(f"Pseudotime outputs not found in `{pt['display']}`; rerun `python -m sagmb.data.marginals tables` after "
          "the pseudotime stage.\n")

    w("## 8. State-map fates\n")
    w(f"State definition: {sh['state_definition']}. n_cells = {', '.join(sorted(set(sts['n_cells_source'])))}.\n")
    cnt = sts.groupby(["dataset", "fate"]).agg(labels=("label", "size"), n_cells=("n_cells", "sum")).reset_index()
    w(_md(cnt))
    for fate in ("merged", "dropped_generic", "excluded_anucleate", "excluded_dedup"):
        f = sts[sts["fate"] == fate]
        if len(f):
            w(f"**{fate}**\n")
            w(_md(f, ["dataset", "label", "state", "n_cells", "reason"]))
    inel = sts[sts["fate"] == "ineligible"].sort_values("n_cells", ascending=False)
    if len(inel):
        w("**ineligible** (largest first)\n")
        w(_md(inel.head(25), ["dataset", "label", "state", "n_cells", "n_donors_with_eligible_block", "reason"]))

    w("## 9. Library composition\n")
    w("lib = decontX library over non-dominant genes; dominant fraction = 1 - lib_decontx_nondom / lib_decontx_all "
      "(Ig, haemoglobin, MT, RP genes over all source genes), in_cap cells of eligible blocks.\n")
    for d, m in metas.items():
        ig = (m or {}).get("ig_tr_diagnostic") or {}
        if "n_ig_tr_biotype" in ig:
            w(f"{d}: {ig['n_not_caught']} of {ig['n_ig_tr_biotype']} IG_*/TR_* biotype source genes are not "
              "classed as dominant by the regex (diagnostic only; they stay in the non-dominant library).\n")
    if len(lib):
        lb = lib.sort_values(["dataset", "stratum", "dominant_fraction_median"], ascending=[True, True, False])
        w(_md(lb, ["dataset", "stratum", "state", "regime_eligible", "n_cells", "lib_decontx_nondom_q25",
                   "lib_decontx_nondom_median", "lib_decontx_nondom_q75", "dominant_fraction_q25",
                   "dominant_fraction_median", "dominant_fraction_q75"]))

    w("## 10. 10X runs and the cap\n")
    w(f"Per eligible block and 10X run: n_qc = QC cells of the run (exact for blocks with <= "
      f"{sh['block_cap_sensitivity']} QC cells, every one of which is extracted; for larger blocks from the "
      f"extract's block_runs table, blank without it), n_extracted (cap {sh['block_cap_sensitivity']}) and "
      f"n_in_cap (cap {sh['block_cap']}); shares are within the block.\n")
    for d in datasets:
        r = runs[runs["dataset"] == d] if len(runs) else runs
        if not len(r):
            continue
        per = r.groupby("block_id").agg(n_runs=("n_runs", "first"), n_in_cap=("n_in_cap", "sum"))
        w(f"**{d}**: {len(per)} eligible blocks; {int((per['n_runs'] >= 2).sum())} with >= 2 10X runs among the "
          f"in_cap cells; {int(r['n_qc'].isna().sum())} block-runs without a QC count.\n")
        if d == "kidney" or len(r) <= 30:
            rr = r.copy()
            tot_cap = rr.groupby("block_id")["n_in_cap"].transform("sum")
            rr["share_qc"] = rr["n_qc"].astype(float) / rr["n_qc_block"].astype(float)
            rr["share_in_cap"] = rr["n_in_cap"] / tot_cap.where(tot_cap > 0)
            w(_md(rr, ["block_id", "state", "stratum", "n_qc_block", "run", "n_qc", "share_qc", "n_extracted",
                       "n_in_cap", "share_in_cap"]))

    w("## 11. Open decisions at G1\n")
    sm = sh["state_map"]
    merged = sts[sts["fate"] == "merged"]
    w("- **State map review.** Merges applied: " + "; ".join(f"{k} -> {v}" for k, v in sm["merge"].items()) +
      ". Cells per merged label are in section 8. Approve, change, or add merges.")
    if len(merged):
        w(f"  Merged labels present: {merged['label'].nunique()} ({int(merged['n_cells'].sum()):,} cells).")
    if len(sr):
        a = sr[_as_bool(sr["analysis_state"])]
        w(f"- **Source-label blocks.** {int((a['n_source_labels'].astype(int) >= 2).sum())} analysis states pool >= 2 "
          f"source labels; {int(a['n_units_multi_label'].astype(int).sum())} of their donor x tissue units have >= 2 "
          f"source-label blocks and {int(a['n_units_over_cap'].astype(int).sum())} exceed block_cap pooled "
          "(section 6). Choose block = donor x tissue x state with one cap, or source-label blocks nested in the "
          "state.")
        nest = pd.concat(nested_all) if nested_all else sr.iloc[0:0]
        w(f"- **Nested kept labels.** {len(nest)} kept labels are nested by name in another kept label (section 6; "
          "lexical proxy). Merge, keep, or check against the Cell Ontology.")
    gen = sts[sts["fate"] == "dropped_generic"]
    w("- **Generic labels.** Dropped: " + ", ".join(sm["generic_dropped"]) +
      f". Present in the data: {gen['label'].nunique()} labels, {int(gen['n_cells'].sum()):,} cells "
      "(section 8). Decide whether any should be kept as a state or re-annotated (free_annotation).")
    exc = sts[sts["fate"] == "excluded_anucleate"]
    w(f"- **Excluded states** ({', '.join(sh['excluded_states'])}): {int(exc['n_cells'].sum()):,} cells.")
    for d in datasets:
        rule = st.regime_rule(d)
        if rule is None:
            continue
        b3 = bl[(bl["dataset"] == d) & _as_bool(bl["regime_eligible"])]
        w(f"- **Regimes ({d}).** {b3['state'].nunique()} regime-eligible states under '{rule['text']}': "
          + ", ".join(sorted(b3['state'].dropna().unique())) + ".")
    if lt is not None and len(lt) and "tissues_kept" in lt.columns:
        w("- **Lineage tissues.** Tissues kept by the lineage tissue rule (pseudotime): " +
          "; ".join(f"{r.lineage}: {r.tissues_kept}" for r in lt.itertuples()) + ".")
    for d in datasets:
        b = bl[(bl["dataset"] == d) & _as_bool(bl["eligible"])]
        if _role(d) == "run_split_placebo" and len(b):
            w(f"- **Cap ({d}).** {int(b['n_qc'].sum()):,} QC cells in eligible blocks, {int(b['n_extracted'].sum()):,} "
              f"extracted, {int(b['n_in_cap'].sum()):,} in the analysis cap (sections 3 and 10).")
    w(f"- **Universe threshold.** Sizes at each detection threshold are in section 4; confirm the primary "
      f"threshold {ths[0]:g}.")
    w(f"- **Edge sets.** J_min is set at F2 from {list(J_MIN_CANDIDATES)} (section 5); the E2 detection thresholds "
      f"{list(E2_LINEAGE_DETECTION)} are PRESPECIFIED leadlag.evaluability_screen.")
    w("- **5' stratum.** Reported separately; confirm it stays a sensitivity stratum (sections 1-3).")
    w("")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def machine_guard(force: bool, wait_min: float, poll_s: float = 60.0) -> dict:
    """Wait (at most ``wait_min`` minutes) until ``common.machine_status`` is ok; raise SystemExit if it never is.

    Skipped under ``sagmb.reproduce_all`` (``SAGMB_RUN_ID`` set), which applies the guard before the stage.
    """
    if force or "SAGMB_RUN_ID" in os.environ:
        return {"skipped": True}
    deadline = time.time() + 60 * max(wait_min, 0.0)
    while True:
        s = common.machine_status()
        if s["ok"]:
            return s
        if time.time() >= deadline:
            _say(f"machine busy (load1 {s['load1']:.1f} > {s['max_load']:g} or free memory {s['free_gb']:.1f} GiB "
                 f"< {s['min_free_gb']:g}); rerun later, wait with --wait-busy MIN or override with --force-busy")
            raise SystemExit(BUSY_EXIT)
        _say(f"machine busy (load1 {s['load1']:.1f}, free {s['free_gb']:.1f} GiB); waiting {poll_s:g} s")
        time.sleep(poll_s)


def _limit_threads() -> None:
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(int(_shared()["threads_per_process"]))
    except ImportError:
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sagmb.data.marginals", description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("all",) + DATASETS + SMOKE_DATASETS + ("tables", "check"))
    ap.add_argument("--extract-root", type=Path, default=None, help="directory holding <dataset>/ extracts")
    ap.add_argument("--out", type=Path, default=None, help="marginals output root (default OUT/marginals)")
    ap.add_argument("--tables-dir", type=Path, default=None, help="design tables (default common.TABLES)")
    ap.add_argument("--reports-dir", type=Path, default=None, help="G1 summary (default common.REPORTS)")
    ap.add_argument("--pseudotime-dir", type=Path, default=None,
                    help="pseudotime outputs, <lineage>/ subdirectories (default OUT/pseudotime)")
    ap.add_argument("--lineages-table", type=Path, default=None,
                    help="pseudotime's design_lineages.csv (default <tables-dir>/design_lineages.csv)")
    ap.add_argument("--datasets", nargs="+", default=None, help="datasets of 'tables'/'all'/'check'")
    ap.add_argument("--allow-missing", action="store_true", help="skip datasets without an extract / outputs")
    ap.add_argument("--nnz-per-chunk", type=int, default=NNZ_PER_CHUNK)
    ap.add_argument("--force-busy", action="store_true")
    ap.add_argument("--wait-busy", type=float, default=0.0, help="minutes to wait for the machine-load guard")
    a = ap.parse_args(argv)
    _limit_threads()
    if a.cmd == "check":
        ds = a.datasets or stored_datasets(a.out)
        bad = {d: two_gene_violations(paths(d, a.out)["dir"]) for d in ds}
        for d, v in bad.items():
            print(f"{d}: {'ok' if not v else v}")
        return 1 if any(bad.values()) else 0
    if a.cmd == "tables":
        ds = a.datasets or ([d for d in DATASETS if d in stored_datasets(a.out)] if a.allow_missing else list(DATASETS))
        w = write_tables(ds, a.out, a.tables_dir, a.reports_dir, a.pseudotime_dir, a.lineages_table)
        for k, p in w.items():
            _say(f"wrote {k}: {display_path(p)}")
        return 0
    ds = (a.datasets or list(DATASETS)) if a.cmd == "all" else [a.cmd]
    todo = []
    for d in ds:
        if ex.paths(d, _extract_base(d, a.extract_root))["meta"].exists():
            todo.append(d)
        elif a.allow_missing:
            _say(f"{d}: no extract, skipped (--allow-missing)")
        else:
            raise SystemExit(f"{d}: no extract at {ex.paths(d, _extract_base(d, a.extract_root))['dir']}")
    if not todo:
        raise SystemExit("no dataset to process")
    machine_guard(a.force_busy, a.wait_busy)
    for d in todo:
        run_dataset(d, a.extract_root, a.out, a.nnz_per_chunk)
    if a.cmd == "all":
        w = write_tables(todo, a.out, a.tables_dir, a.reports_dir, a.pseudotime_dir, a.lineages_table)
        for k, p in w.items():
            _say(f"wrote {k}: {display_path(p)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
