"""Marginal and design quantities of the extracted data (stage S1, outcome-blind).

Reads the extracts of ``sagmb.data.extracted`` (``common.OUT_EXT/extract/<dataset>/``) and writes, per dataset, to
``common.OUT/marginals/<dataset>/``:

``block_sums.h5``
    per block sufficient statistics, in nested groups: ``cap<block_cap>`` (the ``in_cap`` analysis cells,
    cap_rank < block_cap), ``cap<block_cap_sensitivity>`` (cap_rank < block_cap_sensitivity; the cap sensitivity)
    and, for a dataset extracted without a cap (PRESPECIFIED ``shared.extract_cells_by_dataset``: kidney),
    ``all`` (every extracted cell, i.e. every QC cell of its eligible blocks).  Rows in the order of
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
    log lib (a one-gene quantity, for simulators and plasmodes).  The scale-L moments use the raw counts.
    Libraries: ``lib_<layer>_nondom`` of the extract is the library of PRESPECIFIED ``shared.library_genes`` (the
    kept protein-coding genes outside the dominant classes of ``shared.dominant_gene_regex``); ``lib_<layer>_all``
    (all source genes) serves only the extract's QC and log-scale check and the all-gene size-factor sensitivity
    (``shared.size_factor_sensitivity``), which the sums do not cover.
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
    this dataset's rows of the design tables, and provenance (run-specific: the extract's timestamp-free
    ``identity``, the PRESPECIFIED keys read and their hash, ``common.git_state`` and ``common.stage_code_state``
    (``code_state``: inside a ``reproduce_all`` run the driver's code state), timings; paths relative to the
    repository or to EXT/BW).  Design tables: ``qc`` (cells by selection step), ``blocks`` (every block of
    candidate cells), ``states`` (fate of every source label), ``state_review`` (per state: manual-annotation
    share, broad_cell_class mix, tissues, source-label blocks per donor x tissue, lexical nesting), ``universe``
    (U_k and U sizes), ``edge_sets``, ``donors``, ``libraries``, ``runs`` (QC, extracted and in_cap cells per 10X
    run of every eligible block) and ``run_ladder`` (for a dataset extracted without a cap, the nested ladder of
    ``shared.extract_cells_by_dataset`` per eligible block and 10X run: in_cap, cap_rank <
    block_cap_sensitivity, the first block_cap_sensitivity cells of each run in cap_rank order, all cells; empty
    for the other datasets).

Staleness: the stored outputs of a dataset are current while the module ``VERSION``, the hash of exactly the
PRESPECIFIED keys a dataset run reads or depends on (``DATASET_KEYS``) and, where the extract is present, its
``identity`` are unchanged (``stale_reasons``); ``tables`` refuses stale outputs.  The keys only ``tables`` reads
(``TABLES_KEYS``) are recorded in the run-specific ``g1_design_summary_run.json`` next to the summary.  Stale
pseudotime outputs are marked, not refused (``pseudotime_stale``: the version, PRESPECIFIED hashes and extract
identity of each row of ``design_lineages.csv`` against the current ones; a full rerun runs ``marginals all``
before the pseudotime stage): a STALE line in sections 7 and 11 of the summary, the lineage's E2 rows flagged in
section 5, a printed warning and ``pseudotime_stale`` in the run record.

Edge-set sizes (``edge_sets``) combine the reference with one-gene quantities only.  E_ref = CollecTRI
non-complex pairs with the TF a Lambert TF in U and the target in U (TF != target).  For the primary dataset an
edge-state (e, k) is E1-eligible when both genes are in U_k and >= J_min donors have an eligible block of k in
which *each* gene passes ``block_detected`` (two one-gene indicators; no cell-level co-detection), for J_min in
``J_MIN_CANDIDATES`` (read from PRESPECIFIED cond.j_min_rule at import, a key of ``DATASET_KEYS``); E1 = edges
with >= 2 eligible states.  ``tables`` adds the E2 lineage-detection counts: E_ref pairs with both genes detected
in >= 10% (sensitivity 5%) of a lineage's cells, from the integer ``n_nonzero`` and ``n_cells`` of pseudotime's
``gene_split.csv`` compared exactly (never its rounded ``detect_frac``; before the R2_t screen, which is not
computed yet).

``tables`` combines the per-dataset rows into ``common.TABLES/design_{qc,blocks,states,state_review,universe,
edge_sets,donors,libraries,runs,run_ladder}.csv`` (small, no outcome information) and writes
``common.REPORTS/g1_design_summary.md`` from those tables, the dataset metas and, when they exist, pseudotime's
``design_lineages.csv`` and per-lineage ``tissue_state_counts.csv`` / ``donors.csv`` / ``gene_split.csv``
(section 7 shows the gate-G1 quantities of ``design_lineages.csv`` by topic, ``PSEUDOTIME_G1_TABLES``: A5 root
diagnostics, ordering libraries, placebos, half-samples; then each lineage's flags and every column).  The
summary holds no run-specific bytes (no date, no git head, no code state): a rerun of ``tables`` on the same
inputs reproduces it, and the run itself is recorded in ``g1_design_summary_run.json``.  The pseudotime stage
runs after this one, so rerun ``tables`` after it for the lineage sections and the E2 counts.

Outcome blindness (plan section 4): nothing here involves two genes of the data.  Every array has at most one gene
axis and every table at most one gene column, and every stored file, table column, HDF5 group, array and
attribute (scalars only) and top-level meta key must be on the dataset's allowlist of ``allowed_outputs`` (so a
two-gene statistic cannot hide under an innocuous one-gene name; the ``all`` group only for a dataset extracted
without a cap); ``check`` (and the end of each dataset run and, before anything is moved into the tables
directory, of ``tables``) verifies the stored outputs.

    PYTHONPATH=src python -m sagmb.data.marginals all            # immune, lung, kidney, then tables
    PYTHONPATH=src python -m sagmb.data.marginals kidney         # one dataset (also immune, lung)
    PYTHONPATH=src python -m sagmb.data.marginals tables         # design tables + G1 summary from stored outputs
    PYTHONPATH=src python -m sagmb.data.marginals check          # outcome-blindness check of the stored outputs
    PYTHONPATH=src python -m sagmb.data.marginals immune_subset_20000 --extract-root DIR   # smoke runs only

Cost (smoke runs, 2 threads): the 20k subset (13,495 extracted cells, 375 blocks) takes 25-30 s and 1.5 GiB peak
RSS; memory grows with blocks x genes (the decontX pass holds five accumulators over the blocks plus one row
per block with cells above each cap, about 36 B per row and gene) and with ``--nnz-per-chunk`` (about 80 B per
chunk nonzero).  Each count file is opened once and read sequentially.

Options: ``--extract-root DIR`` (default ``OUT_EXT/extract``; ``tables`` also checks the extract identity of the
stored outputs against it, or against the canonical extract when the outputs were made from it and it is
present), ``--out DIR`` (default ``OUT/marginals``),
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
import tempfile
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
VERSION = "2"                                    # stored outputs of another version are stale (stale_reasons)
BUSY_EXIT = 75                                   # exit code for a busy machine (as extract, pseudotime, reproduce_all)
SMOKE_DATASETS = ("immune_subset_20000",)        # tests and smoke runs only; never in the committed tables by default
# gene detection within a block (decontX): PRESPECIFIED shared.block_gene_detection
BLOCK_GENE_DETECTION = dict(common.PRESPECIFIED["shared"]["block_gene_detection"])


def _j_min_candidates(text: str) -> tuple[int, ...]:
    """The J_min candidates of PRESPECIFIED cond.j_min_rule ("J_min = 5 if ...; otherwise 8 if J = 8 passes;
    otherwise 12 if J = 12 passes; otherwise 16; ..."), in order; the module stops at import when the text no
    longer has this form."""
    m = re.match(r"J_min = (\d+) if [^;]+; ((?:otherwise \d+ if J = \d+ passes; )*)otherwise (\d+);", str(text))
    steps = re.findall(r"otherwise (\d+) if J = (\d+) passes; ", m.group(2)) if m else []
    out = (int(m.group(1)), *(int(a) for a, _ in steps), int(m.group(3))) if m else ()
    if not out or any(a != b for a, b in steps) or list(out) != sorted(set(out)):
        raise RuntimeError("PRESPECIFIED cond.j_min_rule: no 'J_min = N if ...; otherwise N if J = N passes; ...; "
                           "otherwise N;' rule with increasing candidates; the text and sagmb.data.marginals disagree")
    return out


# J_min candidates of the F2 switching rule, read from PRESPECIFIED cond.j_min_rule (5, else 8, else 12, else 16;
# J = 12 added at gate G1, decision row marg_g1_j_min_12); the E1 counts of a dataset run use them, so the key is
# in DATASET_KEYS
J_MIN_CANDIDATES = _j_min_candidates(common.PRESPECIFIED["cond"]["j_min_rule"])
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
DESIGN_TABLES = ("qc", "blocks", "states", "state_review", "universe", "edge_sets", "donors", "libraries", "runs",
                 "run_ladder")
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
REPORT_RUN_NAME = "g1_design_summary_run.json"   # run-specific record of a 'tables' run (date, git state, hashes)
# columns of pseudotime's gene_split.csv that the E2 counts read (integer detection counts, not detect_frac)
GENE_SPLIT_READ = ("ensembl_id", "n_nonzero", "n_cells")
# PRESPECIFIED keys a dataset run reads or whose rule its outputs embody (the extract's selection, genes, TF
# flags, symbols and libraries, the reference of the edge-set sizes and the J_min candidates of the E1 counts);
# their hash is the staleness key of the stored outputs (stale_reasons).  shared.threads_per_process (thread count
# only) is read but cannot change an output.
DATASET_KEYS = {
    "shared": ("block", "block_min_cells", "block_cap", "block_cap_sensitivity", "block_gene_detection",
               "extract_cells", "extract_cells_by_dataset", "extract_strata", "gene_set", "dominant_gene_regex",
               "library_genes", "log_transform", "size_factor_excluded_genes", "counts_log_scale", "counts_scale_L",
               "universe_excluded_classes", "universe_detection", "universe_detection_sensitivity",
               "regime_eligibility", "state_map", "excluded_states", "dedup_rule", "datasets", "tf_list",
               "gene_id_table", "reference_primary"),
    "leadlag": ("lineages",),
    "cond": ("j_min_rule",),
}
# keys read only by 'tables' (texts and thresholds of the design tables and the G1 summary); 'tables' always
# rebuilds from the stored outputs, so they are recorded in REPORT_RUN_NAME and never make the outputs stale
TABLES_KEYS = {
    "shared": ("state_definition", "assay_sensitivity"),
    "leadlag": ("evaluability_screen", "lineage_cells", "lineage_tissue_rule", "donor_rule"),
}
# gate G1, state map default (a) (shared.state_definition): kept labels nested in a kept parent that stay their
# own states, and generic labels dropped by definition although populous; the summary reports their fate
G1_SEPARATE_LABELS = ("tissue-resident macrophage", "colon macrophage", "microglial cell")
G1_GENERIC_BY_DEFINITION = ("monocyte", "mononuclear phagocyte")
# shared.extract_cells_by_dataset texts that marginals implements (anything else raises: extraction_cap)
_UNCAPPED = re.compile(r"^every QC cell of the eligible blocks is extracted \(no cap\b")
MIN_FREE_GB = 20.0
# column names that would signal a statistic of two genes (outcome-blindness check)
_PAIR_COLUMNS = {"gene_a", "gene_b", "gene_1", "gene_2", "gene1", "gene2", "tf", "target", "target_gene", "tf_gene",
                 "pair", "edge", "pair_id", "edge_id"}
_PAIR_TOKENS = {"corr", "cor", "cov", "rho", "spearman", "pearson", "coexp", "codet", "codetection", "motif",
                "motifs", "triangle", "lead", "lag", "leadlag"}


def _shared() -> dict:
    return common.PRESPECIFIED["shared"]


def extraction_cap(dataset: str) -> int | None:
    """The extraction cap of ``dataset``: ``block_cap_sensitivity`` (``shared.extract_cells``), or None for a
    dataset of ``shared.extract_cells_by_dataset`` whose eligible blocks are extracted whole (kidney); an
    unrecognised per-dataset text raises, so a change of the rule cannot pass silently."""
    by = _shared().get("extract_cells_by_dataset") or {}
    key = st.RULE_ALIASES.get(dataset, dataset)
    if key not in by:
        return int(_shared()["block_cap_sensitivity"])
    if _UNCAPPED.match(str(by[key]).strip()):
        return None
    raise ValueError(f"extract_cells_by_dataset[{key!r}] = {by[key]!r} is not a rule marginals implements")


# accumulator tiers of a cell, by cap_rank: 0 = in_cap, 1 = [block_cap, block_cap_sensitivity), 2 = beyond
TIERS = ("in_cap", "cap_sensitivity", "beyond_cap_sensitivity")


def cap_groups(dataset: str | None = None) -> dict:
    """{group name: kind} of ``block_sums.h5``, nested: ``cap<block_cap>`` (kind ``in_cap``: cap_rank <
    block_cap), ``cap<block_cap_sensitivity>`` (``cap_sensitivity``: cap_rank < block_cap_sensitivity) and, for a
    dataset extracted without a cap (``extraction_cap`` None), ``all`` (every extracted cell)."""
    g = {f"cap{_shared()['block_cap']}": "in_cap", f"cap{_shared()['block_cap_sensitivity']}": "cap_sensitivity"}
    if dataset is not None and extraction_cap(dataset) is None:
        g["all"] = "all"
    return g


def _group_tiers(kind: str) -> int:
    """Number of tiers (``TIERS``) a group of ``kind`` sums."""
    return {"in_cap": 1, "cap_sensitivity": 2, "all": 3}[kind]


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
    cap = extraction_cap(dataset)
    if cap is not None and rank.max(initial=-1) >= cap:
        raise ValueError(f"{dataset}: cap_rank >= block_cap_sensitivity in the extract")
    if (rank < 0).any() or (rank >= cells["block_n_qc"].to_numpy()).any():
        raise ValueError(f"{dataset}: cap_rank outside 0..block_n_qc - 1")
    if cells.duplicated(["block_id", "cap_rank"]).any():
        raise ValueError(f"{dataset}: a cap_rank occurs twice within a block")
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
                nnz_per_chunk: int, content_sha256: str | None = None) -> dict:
    """Sum per-cell sparse statistics over groups of cells: {name: (n_groups, n_genes) array}.

    The count file is opened once; ``indptr`` is read once and each row range slices ``indices`` and ``data``
    directly (one sequential pass, no per-chunk reopening or reindexing).  A file whose ``content_sha256``
    attribute differs from ``content_sha256`` (the extract identity) is refused.
    """
    with h5py.File(path, "r", rdcc_nbytes=CHUNK_CACHE_BYTES) as h:
        if not bool(h.attrs.get("complete", False)):
            raise RuntimeError(f"{path} is incomplete (extraction not finished)")
        got = h.attrs.get("content_sha256")
        if content_sha256 is not None and got is not None and str(got) != str(content_sha256):
            raise RuntimeError(f"{path}: content_sha256 differs from the extract identity")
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


def _fold(arr: np.ndarray, n_blocks: int, over: list[np.ndarray], kind: str) -> np.ndarray:
    """The rows of a group of ``kind`` from the accumulator rows (``cell_groups``): rows < n_blocks hold the
    in_cap cells; the rows of each further tier the group sums are added to their blocks ``over[t - 1]``."""
    val = arr[:n_blocks].copy()
    off = n_blocks
    for t, rows in enumerate(over, start=1):
        if t < _group_tiers(kind) and len(rows):
            val[rows] += arr[off:off + len(rows)]
        off += len(rows)
    return val


def _write_group_arrays(h: h5py.File, acc: dict, n_blocks: int, over: list[np.ndarray], groups: dict) -> None:
    for gname, kind in groups.items():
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


def cell_tiers(cells: pd.DataFrame) -> np.ndarray:
    """The tier (index into ``TIERS``) of every cell, by cap_rank: 0 below block_cap (in_cap), 1 below
    block_cap_sensitivity, 2 beyond it (only in a dataset extracted without a cap)."""
    rank = cells["cap_rank"].to_numpy()
    return np.where(rank < _shared()["block_cap"], 0, np.where(rank < _shared()["block_cap_sensitivity"], 1, 2))


def cell_groups(cells: pd.DataFrame, blocks: pd.DataFrame,
                cell_block: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Accumulator row of every cell and, per tier above the first, the blocks with cells in that tier.

    An in_cap cell goes to its block's row; a cell of tier t >= 1 (``cell_tiers``) to the row of its block among
    the blocks ``over[t - 1]`` with cells in that tier, after the rows of the lower tiers (only blocks with such
    cells get a row).  A dataset extracted with the cap has no tier-2 cell, so its rows are those of the in_cap
    cells and of the blocks above block_cap, in block order.
    """
    B = len(blocks)
    tier = cell_tiers(cells)
    if not np.array_equal(tier == 0, cells["in_cap"].astype(bool).to_numpy()):
        raise RuntimeError("in_cap differs from cap_rank < block_cap")
    group = cell_block.astype(np.int64).copy()
    over, off = [], B
    for t in (1, 2):
        m = tier == t
        rows = np.unique(cell_block[m]).astype(np.int64)
        slot = np.full(B, -1, dtype=np.int64)
        slot[rows] = np.arange(len(rows))
        group[m] = off + slot[cell_block[m]]
        over.append(rows)
        off += len(rows)
    return group, over


def block_sums(dataset: str, cells: pd.DataFrame, genes: pd.DataFrame, blocks: pd.DataFrame,
               cell_block: np.ndarray, extract_base: Path | None, dest: Path,
               nnz_per_chunk: int = NNZ_PER_CHUNK, content_sha256: dict | None = None) -> dict:
    """Stream both count layers once and write ``block_sums.h5`` (atomically); returns attributes written.

    ``content_sha256`` ({layer: hash}, the extract identity's ``counts_content_sha256``) is checked against each
    count file as it is opened."""
    B, G = len(blocks), len(genes)
    groups = cap_groups(dataset)
    group, over = cell_groups(cells, blocks, cell_block)
    n_groups = B + sum(len(o) for o in over)
    if len(over[1]) and "all" not in groups:
        raise RuntimeError(f"{dataset}: cells beyond block_cap_sensitivity in a dataset extracted with the cap")
    tier = cell_tiers(cells)
    expected = {kind: np.bincount(cell_block[tier < _group_tiers(kind)], minlength=B).astype(np.int32)
                for kind in groups.values()}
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
        for gname, kind in groups.items():
            grp = h.require_group(gname)
            grp.attrs["cells"] = kind
            for nm, v in vec.items():
                val = _fold(v, B, over, kind)
                if nm == "n_cells":
                    val = np.rint(val).astype(np.int32)
                    if not np.array_equal(val, expected[kind]):
                        raise RuntimeError(f"{dataset}: cells per block of {gname} differ from the cap ranks")
                grp.create_dataset(nm, data=val).attrs["axes"] = "blocks"
        for layer, fn, names in (("decontx", decontx_stats, DECONTX_ARRAYS), ("raw", raw_stats, RAW_ARRAYS)):
            t0 = time.time()
            acc = _accumulate(p[layer], group, n_groups, G, fn, names, nnz_per_chunk,
                              (content_sha256 or {}).get(layer))
            _write_group_arrays(h, acc, B, over, groups)
            del acc
            timing[layer] = round(time.time() - t0, 2)
            _say(f"{dataset}: {layer} sums of {B} blocks x {G} genes in {timing[layer]:.1f} s")
        attrs = {"dataset": dataset, "n_blocks": B, "n_genes": G, "n_blocks_over_cap": int(len(over[0])),
                 "n_blocks_over_cap_sensitivity": int(len(over[1])),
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
    return {**attrs, "groups": groups, "timing_s": timing}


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


def lineage_detected(gene_split: pd.DataFrame, ensembl_ids: pd.Series, frac) -> np.ndarray:
    """bool per gene of ``ensembl_ids``: detected in >= ``frac`` of the lineage's cells, from the integer
    ``n_nonzero`` and ``n_cells`` of pseudotime's gene split, compared exactly (``pseudotime._at_least``: frac as
    the fraction of its decimal text), never from the rounded ``detect_frac`` of the CSV; a gene without a row is
    not detected."""
    from ..leadlag import pseudotime as ptime          # lazy: only 'tables' needs the pseudotime module
    gs = gene_split.drop_duplicates("ensembl_id").set_index("ensembl_id")
    nz, nc = ensembl_ids.map(gs["n_nonzero"]), ensembl_ids.map(gs["n_cells"])
    have = (nz.notna() & nc.notna()).to_numpy()
    nz, nc = nz.fillna(0).to_numpy(np.int64), nc.fillna(0).to_numpy(np.int64)
    return have & (nc > 0) & ptime._at_least(nz, nc, frac)


def e2_rows(datasets: list[str], out: Path | None, pt: dict, ref_pairs: pd.DataFrame | None = None) -> pd.DataFrame:
    """E2 lineage-detection counts: E_ref pairs (primary U) with both genes detected in >= each threshold of
    ``E2_LINEAGE_DETECTION`` of a lineage's cells (pseudotime ``gene_split.csv``, its integer columns
    ``n_nonzero`` and ``n_cells``: ``lineage_detected``).  A gene split without them (an earlier pseudotime
    version; ``read_pseudotime`` lists it under ``gene_split_unusable``) gives no rows."""
    rows = []
    t0 = thresholds()[0]
    lins = common.PRESPECIFIED["leadlag"]["lineages"]
    for lineage, f in sorted((pt or {}).get("gene_split", {}).items()):
        for d in datasets:
            if st.RULE_ALIASES.get(d, d) != lins[lineage]["dataset"]:
                continue
            dg = pd.read_parquet(paths(d, out)["dataset_genes"])
            gs = pd.read_csv(f, usecols=list(GENE_SPLIT_READ))
            if ref_pairs is None:
                ref_pairs = reference_pairs()
            a, b, _ = map_reference_pairs(ref_pairs, dg)
            inu = dg[f"in_U_{tlabel(t0)}"].to_numpy(bool)
            m = dg["is_tf"].astype(bool).to_numpy()[a] & inu[a] & inu[b]
            for thr in E2_LINEAGE_DETECTION:
                det = lineage_detected(gs, dg["ensembl_id"], thr)
                mm = m & det[a] & det[b]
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
    return pd.DataFrame(rows, columns=QC_COLUMNS)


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


DESIGN_BLOCK_COLUMNS = ["block_id", "donor", "tissue", "cell_type", "state", "stratum", "lineage", "n_candidates",
                        "n_qc", "n_extracted", "n_in_cap", "n_10X_runs", "eligible", "regime_eligible", "extracted"]


def design_blocks(blocks: pd.DataFrame, xblocks: pd.DataFrame | None, dataset: str) -> pd.DataFrame:
    """Every block of candidate cells (extract's block table; without it, the extracted blocks)."""
    b = blocks.rename(columns={"donor_id": "donor", "tissue_in_publication": "tissue"})
    cols = DESIGN_BLOCK_COLUMNS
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


RUN_COLUMNS = ["block_id", "dataset", "donor", "tissue", "state", "stratum", "n_qc_block", "n_runs", "run", "n_qc",
               "n_extracted", "n_in_cap"]


def design_runs(c: pd.DataFrame, blocks: pd.DataFrame, block_runs: pd.DataFrame | None,
                dataset: str) -> pd.DataFrame:
    """Cells per 10X run of every eligible block: ``n_qc`` (QC cells: exact when every QC cell of the block is
    extracted, i.e. the block has <= block_cap_sensitivity QC cells or the dataset is extracted without a cap
    (``extraction_cap``); else from the extract's block_runs table, NA without it), ``n_extracted`` and
    ``n_in_cap``.  ``n_runs`` counts the runs of the in_cap cells (as ``n_10X_runs``)."""
    cap_x = extraction_cap(dataset)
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
    known = (t["n_qc_block"] <= cap_x).to_numpy() if cap_x is not None else np.ones(len(t), dtype=bool)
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
    return t[RUN_COLUMNS].sort_values(["block_id", "run"], kind="mergesort").reset_index(drop=True)


LADDER_COLUMNS = ["dataset", "block_id", "state", "stratum", "run", "rung_order", "rung", "definition", "n_cells",
                  "n_cells_block", "share_of_block"]


def ladder_rungs() -> list[tuple[str, str]]:
    """(rung, definition) of the nested run-split ladder of ``shared.extract_cells_by_dataset``, smallest first."""
    cap, cap_s = int(_shared()["block_cap"]), int(_shared()["block_cap_sensitivity"])
    return [("in_cap", f"cap_rank < {cap} (block_cap; the comparison with the immune run split)"),
            (f"cap_rank_lt_{cap_s}", f"cap_rank < {cap_s} (block_cap_sensitivity)"),
            (f"run_first_{cap_s}", f"the first {cap_s} cells of each 10X run in cap_rank order"),
            ("all", "every QC cell of the block")]


def design_run_ladder(c: pd.DataFrame, blocks: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Cells of every eligible block and 10X run on each rung of the run-split ladder (``ladder_rungs``), for a
    dataset extracted without a cap (every QC cell known); empty (``LADDER_COLUMNS``) for the other datasets.

    The rungs are nested (in_cap within cap_rank < block_cap_sensitivity within the first block_cap_sensitivity
    cells of each run within all cells: the cells of a run below the sensitivity cap are its lowest cap ranks);
    ``share_of_block`` is the run's share of the block's cells on that rung.  Labels and cap ranks only.
    """
    if extraction_cap(dataset) is not None:
        return pd.DataFrame(columns=LADDER_COLUMNS)
    cap, cap_s = int(_shared()["block_cap"]), int(_shared()["block_cap_sensitivity"])
    elb = blocks[blocks["eligible"]].set_index("block_id")
    e = c[c["block_id"].isin(elb.index)][["block_id", "10X_run", "cap_rank"]].copy()
    e["10X_run"] = e["10X_run"].astype(str)
    e = e.sort_values(["block_id", "10X_run", "cap_rank"], kind="mergesort")
    pos = e.groupby(["block_id", "10X_run"]).cumcount().to_numpy()
    rank = e["cap_rank"].to_numpy()
    masks = [rank < cap, rank < cap_s, pos < cap_s, np.ones(len(e), dtype=bool)]
    for a, b in zip(masks[:-1], masks[1:]):
        if (a & ~b).any():
            raise RuntimeError(f"{dataset}: the run-split ladder is not nested")
    rows = []
    for i, ((rung, text), m) in enumerate(zip(ladder_rungs(), masks)):
        n = e[m].groupby(["block_id", "10X_run"]).size()
        for (bid, run), v in e.groupby(["block_id", "10X_run"]).size().items():
            rows.append({"dataset": dataset, "block_id": bid, "state": elb.at[bid, "state"],
                         "stratum": elb.at[bid, "stratum"], "run": run, "rung_order": i, "rung": rung,
                         "definition": text, "n_cells": int(n.get((bid, run), 0))})
    t = pd.DataFrame(rows, columns=LADDER_COLUMNS[:-2])
    t["n_cells_block"] = t.groupby(["block_id", "rung_order"])["n_cells"].transform("sum").astype(int)
    t["share_of_block"] = t["n_cells"] / t["n_cells_block"].where(t["n_cells_block"] > 0)
    return t[LADDER_COLUMNS].sort_values(["block_id", "rung_order", "run"], kind="mergesort").reset_index(drop=True)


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


DONOR_COLUMNS = ["dataset", "donor", "stratum", "sex", "development_stage", "n_cells", "n_blocks", "n_states",
                 "n_regime_states", "n_tissues"]
LIBRARY_COLUMNS = ["dataset", "stratum", "state", "regime_eligible", "n_cells", "lib_decontx_nondom_q25",
                   "lib_decontx_nondom_median", "lib_decontx_nondom_q75", "nonlibrary_fraction_q25",
                   "nonlibrary_fraction_median", "nonlibrary_fraction_q75"]


def design_tables(cells: pd.DataFrame, blocks: pd.DataFrame, xblocks: pd.DataFrame | None, universe: pd.DataFrame,
                  meta_ex: dict, dataset: str, edge_sets: pd.DataFrame | None = None,
                  block_runs: pd.DataFrame | None = None) -> dict:
    """This dataset's rows of every design table (outcome-free: labels, cells, donors, libraries, set sizes).

    ``libraries``: per state, quantiles of lib_decontx_nondom (the library of shared.library_genes) and of the
    non-library fraction 1 - lib_decontx_nondom / lib_decontx_all (the share of the decontX counts outside the
    library genes: dominant classes and every non-protein-coding source gene), over the analysis cells.
    """
    c = cells[["block_id", "donor_id", "tissue_in_publication", "cell_type", "stratum", "sex", "development_stage",
               "10X_run", "cap_rank", "in_cap", "block_eligible", "lib_decontx_all", "lib_decontx_nondom"]].copy()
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
    t_donors = pd.DataFrame(rows, columns=DONOR_COLUMNS)
    # libraries
    rows = []
    for (stratum, state), d in ana.groupby(["stratum", "state"], sort=True):
        lib = d["lib_decontx_nondom"].to_numpy(float)
        nonlib = 1.0 - lib / d["lib_decontx_all"].to_numpy(float)
        q = np.quantile(lib, [0.25, 0.5, 0.75])
        qd = np.quantile(nonlib, [0.25, 0.5, 0.75])
        rows.append({"dataset": dataset, "stratum": stratum, "state": state, "regime_eligible": state in regime,
                     "n_cells": int(len(d)), "lib_decontx_nondom_q25": q[0], "lib_decontx_nondom_median": q[1],
                     "lib_decontx_nondom_q75": q[2], "nonlibrary_fraction_q25": qd[0],
                     "nonlibrary_fraction_median": qd[1], "nonlibrary_fraction_q75": qd[2]})
    t_lib = pd.DataFrame(rows, columns=LIBRARY_COLUMNS)
    t_runs = design_runs(c, blocks, block_runs, dataset)
    return {"qc": design_qc(cells, blocks, meta_ex, dataset), "blocks": design_blocks(blocks, xblocks, dataset),
            "states": design_states(cells, blocks, xblocks, meta_ex, dataset),
            "state_review": design_state_review(cells, blocks, xblocks, dataset), "universe": universe,
            "edge_sets": edge_sets if edge_sets is not None else _edge_frame([]),
            "donors": t_donors, "libraries": t_lib, "runs": t_runs,
            "run_ladder": design_run_ladder(c, blocks, dataset)}


def broad_class_pooling(cells: pd.DataFrame, blocks: pd.DataFrame) -> dict:
    """How the broad_cell_class (coarser) state sensitivity pools the per-label capped subsamples, per stratum.

    As in the sensitivity (decision row extract_broad_class_sensitivity), a pooled broad block is donor x tissue x
    broad_cell_class x stratum over the in_cap cells of every extracted label block: the eligible blocks and the
    lineage blocks below block_min_cells.  A pooled block counts when its extracted label blocks hold >=
    block_min_cells QC cells together (the block rule applied to the pooled block).  Its in-cap label mix is
    compared with the QC-proportional mix over the extracted labels, in which label block b weighs n_qc(b) times
    the share of b's in_cap cells that fall in the broad block (exact when a label block lies in one broad class);
    ``tv_*`` summarise the total-variation distance over the pooled blocks with >= 2 labels, ``n_over_block_cap``
    counts the pooled blocks with more in_cap cells than block_cap.  Labels and cell counts only.  The labels the
    extraction leaves out (QC cells of blocks below block_min_cells that are not lineage blocks) are in neither
    mix; the extract's ``design_for_g1.broad_class_coverage`` counts them.
    """
    cap, n_min = int(_shared()["block_cap"]), int(_shared()["block_min_cells"])
    c = cells[cells["in_cap"].astype(bool)]
    c = c[["block_id", "donor_id", "tissue_in_publication", "broad_cell_class", "cell_type", "stratum"]].astype(str)
    out = {}
    nq = blocks.set_index("block_id")["n_qc"]
    ni = c.groupby("block_id").size()
    for s in ("3p", "5p"):
        d = c[c["stratum"] == s]
        if not len(d):
            continue
        g = d.groupby(["donor_id", "tissue_in_publication", "broad_cell_class", "block_id", "cell_type"]).size()
        g = g.rename("n_in_cap").reset_index()
        g["w_qc"] = g["block_id"].map(nq).to_numpy(float) * g["n_in_cap"] / g["block_id"].map(ni).to_numpy(float)
        key = ["donor_id", "tissue_in_publication", "broad_cell_class"]
        lab = g.groupby(key + ["cell_type"])[["n_in_cap", "w_qc"]].sum().reset_index()
        tot = lab.groupby(key)[["n_in_cap", "w_qc"]].transform("sum")
        lab["d"] = (lab["n_in_cap"] / tot["n_in_cap"] - lab["w_qc"] / tot["w_qc"]).abs()
        per = lab.groupby(key).agg(n_labels=("cell_type", "size"), n_in_cap=("n_in_cap", "sum"), tv=("d", "sum"))
        bq = g.drop_duplicates("block_id")
        bq = bq.assign(n_qc=bq["block_id"].map(nq).to_numpy(float)).groupby(key)["n_qc"].sum()
        per = per[bq.reindex(per.index).to_numpy() >= n_min]
        if not len(per):
            continue
        per["tv"] = per["tv"] / 2
        multi = per[per["n_labels"] >= 2]
        tv = multi["tv"].to_numpy(float)
        out[s] = {"n_broad_blocks": int(len(per)), "n_multi_label": int(len(multi)),
                  "tv_median": float(np.median(tv)) if len(tv) else None,
                  "tv_q90": float(np.quantile(tv, 0.9)) if len(tv) else None,
                  "tv_max": float(tv.max()) if len(tv) else None,
                  "n_over_block_cap": int((per["n_in_cap"] > cap).sum()), "max_in_cap": int(per["n_in_cap"].max())}
    return out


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


BLOCK_INDEX_COLUMNS = ["row", "block_id", "donor_id", "tissue_in_publication", "stratum", "state", "cell_type",
                       "n_qc", "eligible", "n_extracted", "n_in_cap", "n_10X_runs", "lineage", "regime_eligible"]
STATE_GENE_COLUMNS = (["stratum", "state", "col", "ensembl_id", "symbol", "regime_eligible", "n_blocks", "n_cells",
                       "n_nonzero"] + list(MOMENT_COLUMNS) + ["n_donors", "n_donors_detected"])
DATASET_GENE_COLUMNS = ["col", "ensembl_id", "symbol", "feature_name", "gene_class", "is_tf", "universe_excluded_class",
                        "n_analysis_states", "n_cells", "n_nonzero", "detection", "mean_x", "var_x", "var_x_within",
                        "depth_slope_x", "mean_counts", "R_hat", "R_hat_total", "n_donors", "n_donors_detected"]
QC_COLUMNS = ["dataset", "stratum", "order", "step", "n_cells", "source"]
STATES_COLUMNS = ["dataset", "label", "state", "fate", "n_cells", "n_donors_with_eligible_block", "eligible",
                  "reason", "n_candidates", "n_label_blocks_eligible", "n_cells_extracted", "n_cells_in_cap",
                  "n_cells_source"]
UNIVERSE_COLUMNS = ["dataset", "state", "regime_eligible", "analysis_state", "n_blocks", "n_donors", "n_cells"]
META_FILE = "marginals_meta.json"
# top-level keys of a dataset's marginals_meta.json (run_dataset) and the attributes of block_sums.h5
META_KEYS = ("dataset", "version", "created", "git_head", "git_state", "code_state", "extract_dir",
             "extract_canonical", "extract_identity", "extract_source", "extract_selection_sha256", "extraction_cap",
             "extract_block_table", "extract_block_runs", "ig_tr_diagnostic", "tf_by_alternative_id", "broad_class",
             "n_cells", "n_genes", "n_blocks", "block_sums", "analysis_states", "regime_rule", "block_gene_detection",
             "j_min_candidates", "reference_pairs", "prespecified_used", "prespecified_used_sha256", "two_gene_check",
             "wall_s", "peak_rss_mib", "outputs_sha256")
H5_ATTRS = {"root": ("dataset", "n_blocks", "n_genes", "n_blocks_over_cap", "n_blocks_over_cap_sensitivity",
                     "blocks_sha256", "genes_sha256", "size_factor_median_raw", "x", "l", "L", "complete"),
            "group": ("cells",), "array": ("axes",)}


def allowed_outputs(dataset: str | None = None) -> dict:
    """The allowlist of the outcome-blindness check: {path relative to a dataset's output directory: permitted
    table columns}, for ``block_sums.h5`` {group: permitted arrays} and the permitted attributes (``H5_ATTRS``:
    root, group, array; every attribute scalar), and the top-level keys of ``marginals_meta.json``
    (``META_KEYS``).

    The groups are those of ``dataset`` (``cap_groups``): ``all`` only for a dataset extracted without a cap, and
    never when ``dataset`` is None (the tables need no dataset).  Every column is a block, state, label,
    gene-identifier or one-gene (or design) quantity; a file, column, group, array, attribute or meta key outside
    the list is a violation, so a two-gene statistic cannot be stored under an innocuous one-gene name.
    ``design/<name>.csv`` also covers the combined ``design_<name>.csv`` of the tables directory.
    """
    tl = [tlabel(t) for t in thresholds()]
    in_u = [f"in_U_{x}" for x in tl]
    design = {"qc": QC_COLUMNS, "blocks": ["dataset"] + DESIGN_BLOCK_COLUMNS, "states": STATES_COLUMNS,
              "state_review": STATE_REVIEW_COLUMNS,
              "universe": UNIVERSE_COLUMNS + [f"n_genes_{x}" for x in tl] + [f"n_tfs_{x}" for x in tl],
              "edge_sets": EDGE_COLUMNS, "donors": DONOR_COLUMNS, "libraries": LIBRARY_COLUMNS, "runs": RUN_COLUMNS,
              "run_ladder": LADDER_COLUMNS}
    if set(design) != set(DESIGN_TABLES):
        raise RuntimeError("allowed_outputs does not list every design table")
    groups = cap_groups(dataset)
    return {"tables": {"blocks.parquet": BLOCK_INDEX_COLUMNS, "genes.parquet": list(ex.GENE_COLUMNS),
                       "state_genes.parquet": STATE_GENE_COLUMNS + in_u,
                       "dataset_genes.parquet": DATASET_GENE_COLUMNS + [f"n_states_{x}" for x in tl] + in_u
                       + ["in_U"],
                       **{f"design/{k}.csv": v for k, v in design.items()}},
            "h5": {SUMS_FILE: {g: list(BLOCK_VECTORS + SUM_ARRAYS) for g in sorted(groups)}},
            "h5_attrs": {k: list(v) for k, v in H5_ATTRS.items()},
            "meta": {META_FILE: list(META_KEYS)},
            "other": [META_FILE]}


def _columns(p: Path) -> list[str]:
    return list(pq.read_schema(p).names) if p.suffix == ".parquet" else list(pd.read_csv(p, nrows=0).columns)


def column_violations(p: Path, allowed: list[str] | None) -> list[str]:
    """Columns of the table ``p`` outside ``allowed`` (None: the file itself is not on the allowlist)."""
    p = Path(p)
    if allowed is None:
        return [f"{p.name}: not an output on the allowlist"]
    extra = [c for c in _columns(p) if c not in set(allowed)]
    return [f"{p.name}: columns not on the allowlist {extra}"] if extra else []


def meta_violations(meta: dict, name: str = META_FILE) -> list[str]:
    """Top-level keys of a dataset meta outside ``META_KEYS``."""
    extra = [k for k in meta if k not in set(META_KEYS)]
    return [f"{name}: keys not on the allowlist {extra}"] if extra else []


def _attr_violations(where: str, attrs, allowed) -> list[str]:
    out = [f"{where}: attribute {k!r} not on the allowlist" for k in attrs if k not in set(allowed)]
    return out + [f"{where}: attribute {k!r} is not a scalar" for k in attrs if np.ndim(attrs[k]) > 0]


def two_gene_violations(out_dir: Path, dataset: str | None = None) -> list[str]:
    """Signs of a two-gene statistic in the stored marginals outputs of ``dataset`` (default: the ``dataset``
    attribute of ``block_sums.h5``, else the directory name); empty list if none.

    Structure: an HDF5 array may have at most one gene axis (declared ``axes`` in {blocks; blocks,genes}); a
    table may have at most one gene-identifier kind per row (``table_violations``).  Allowlist
    (``allowed_outputs`` of the dataset): every file, table column, HDF5 group, array and attribute (scalars
    only) and every top-level meta key must be listed; a ``dataset`` attribute that differs from ``dataset`` is a
    violation.  AppleDouble files (``._*``, file-system metadata on exFAT drives) are skipped.
    """
    out = []
    root = Path(out_dir)
    sums = root / SUMS_FILE
    stored = None
    if sums.exists():
        with h5py.File(sums, "r") as h:
            stored = h.attrs.get("dataset")
    stored = None if stored is None else str(stored)
    if dataset is not None and stored is not None and stored != dataset:
        out.append(f"{SUMS_FILE}: dataset attribute {stored!r} != {dataset!r}")
    allow = allowed_outputs(dataset or stored or root.name)
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("._"))
    for p in files:
        rel = p.relative_to(root).as_posix()
        if rel not in allow["tables"] and rel not in allow["h5"] and rel not in allow["other"]:
            out.append(f"{rel}: not an output on the allowlist")
    ha = allow["h5_attrs"]
    for p in (q for q in files if q.suffix == ".h5"):
        groups = allow["h5"].get(p.relative_to(root).as_posix(), {})
        with h5py.File(p, "r") as h:
            n_genes = int(h.attrs.get("n_genes", -1))
            out += _attr_violations(p.name, h.attrs, ha["root"])

            def visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    out.extend(_attr_violations(f"{p.name}:{name}", obj.attrs, ha["array"]))
                    axes = str(obj.attrs.get("axes", ""))
                    if axes not in ("blocks", "blocks,genes"):
                        out.append(f"{p.name}:{name}: undeclared axes {axes!r}")
                    if obj.ndim > 2 or (obj.ndim == 2 and n_genes >= 0 and list(obj.shape).count(n_genes) > 1):
                        out.append(f"{p.name}:{name}: shape {obj.shape} has more than one gene axis")
                    grp, _, arr = name.rpartition("/")
                    if arr not in groups.get(grp, ()):
                        out.append(f"{p.name}:{name}: array not on the allowlist")
                elif isinstance(obj, h5py.Group):
                    out.extend(_attr_violations(f"{p.name}:{name}", obj.attrs, ha["group"]))
                    if name not in groups:
                        out.append(f"{p.name}:{name}: group not on the allowlist")
            h.visititems(visit)
    for p in (q for q in files if q.suffix in (".parquet", ".csv")):
        out += table_violations(p)
        rel = p.relative_to(root).as_posix()
        if rel in allow["tables"]:
            out += column_violations(p, allow["tables"][rel])
    for p in (q for q in files if q.relative_to(root).as_posix() in allow["meta"]):
        try:
            meta = json.loads(p.read_text())
        except ValueError as e:
            out.append(f"{p.name}: not JSON ({e})")
            continue
        out += meta_violations(meta if isinstance(meta, dict) else {"<not an object>": None}, p.name)
    return out


# ----------------------------------------------------------------------------
# One dataset
# ----------------------------------------------------------------------------


def prespecified_used(keys: dict | None = None) -> dict:
    """The PRESPECIFIED keys of ``keys`` (default ``DATASET_KEYS``) as {"<section>.<key>": value}, and their
    canonical hash: the staleness key of a dataset's stored outputs (``TABLES_KEYS``: the record of a 'tables'
    run).  A key of another section or a key not listed never changes the hash."""
    keys = DATASET_KEYS if keys is None else keys
    used = {f"{sec}.{k}": common.PRESPECIFIED[sec][k] for sec, ks in keys.items() for k in ks}
    return {"keys": used, "hash": hashlib.sha256(common.canonical_json(used).encode()).hexdigest()}


def extract_identity(dataset: str, extract_base: Path | None, meta_ex: dict | None = None) -> dict:
    """The timestamp-free identity of the extract a dataset run reads (never the SHA-256 of extract_meta.json,
    which holds timestamps and timings): the meta's ``identity`` (``extracted.read_identity``: selection, source,
    cells, genes, count contents, library rule), or, for an extract written before that field, the selection
    hash and the count files' ``content_sha256`` (from the meta's layers, else from the files' attributes;
    ``fallback``).  ``block_sums`` checks the attribute of each count file it streams against this identity."""
    meta_ex = meta_ex if meta_ex is not None else ex.read_meta(dataset, extract_base)
    ident = meta_ex.get("identity")
    if isinstance(ident, dict) and ident:
        return dict(ident)
    sel = (meta_ex.get("selection") or {}).get("selection_sha256")
    counts = {}
    for layer in ex.LAYERS:
        c = ((meta_ex.get("layers") or {}).get(layer) or {}).get("content_sha256")
        if c is None:
            with h5py.File(ex.paths(dataset, extract_base)[layer], "r") as h:
                c = h.attrs.get("content_sha256")
        counts[layer] = None if c is None else str(c)
    return {"selection_sha256": sel, "counts_content_sha256": counts, "fallback": True}


def stale_reasons(meta: dict, dataset: str, extract_base: Path | None = None, check_extract: bool = False) -> list[str]:
    """Why a dataset's stored outputs (its ``marginals_meta.json``) are not current (empty list: they are).

    Always: the module ``VERSION`` and the hash of ``DATASET_KEYS`` (a key outside it, e.g. any cond key other
    than j_min_rule, or an unlisted key never makes the outputs stale).  With ``check_extract``: the extract at
    ``extract_base`` (default the canonical one) must still have the recorded identity; an absent extract is not
    checked, so a release copy without the external data can rebuild the tables.
    """
    r = []
    if str(meta.get("version")) != VERSION:
        r.append(f"module version {meta.get('version')!r} != {VERSION!r}")
    if meta.get("prespecified_used_sha256") != prespecified_used()["hash"]:
        r.append("PRESPECIFIED keys read by the dataset run changed since the run")
    if check_extract and ex.paths(dataset, extract_base)["meta"].exists():
        try:
            now = extract_identity(dataset, extract_base)
        except (OSError, ValueError) as e:
            r.append(f"extract identity cannot be read ({e})")
        else:
            if common.canonical_json(now) != common.canonical_json(meta.get("extract_identity")):
                r.append("the extract changed since the run (identity differs)")
    return r


def check_block_counts(blocks: pd.DataFrame, dataset: str) -> None:
    """Every block has min(n_qc, block_cap_sensitivity) extracted cells, or all n_qc for a dataset extracted
    without a cap (``extraction_cap``), and min(n_qc, block_cap) in_cap cells; so the per-run QC counts of a block
    whose QC cells are all extracted are exact."""
    sh = _shared()
    n = blocks["n_qc"].to_numpy()
    cap_x = extraction_cap(dataset)
    n_ext = n if cap_x is None else np.minimum(n, cap_x)
    bad = blocks.loc[(blocks["n_extracted"].to_numpy() != n_ext)
                     | (blocks["n_in_cap"].to_numpy() != np.minimum(n, sh["block_cap"])), "block_id"]
    if len(bad):
        raise ValueError(f"{dataset}: blocks whose extracted / in_cap cells differ from the caps of n_qc: "
                         f"{bad.tolist()[:5]}")


def _same_path(a: Path, b: Path) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return False


def tf_by_alternative_id(genes: pd.DataFrame, meta_ex: dict, tfs: frozenset | None = None) -> list[dict]:
    """The genes that are Lambert TFs only by the consortium ensembl_id column: ``is_tf`` (the extract's flag,
    true when the var index or the ensembl_id column is in the list) while the var index (the gene's
    ``ensembl_id`` here) is not in ``tfs`` (default ``common.lambert_tfs()``, a reference input).

    The test covers every gene of the extract, so it does not depend on the extract meta's
    ``genes.index_differs_from_ensembl_id_column``, which lists at most 20 differing source genes; that list only
    supplies the alternative id (``ensembl_id``, empty when the gene is not listed; ``listed`` says which).  A
    listed alternative id outside ``tfs``, or a var index in ``tfs`` without ``is_tf``, contradicts the extract's
    rule and raises."""
    tfs = common.lambert_tfs() if tfs is None else tfs
    diff = ((meta_ex.get("genes") or {}).get("index_differs_from_ensembl_id_column")) or []
    alt = {str(d.get("index", "")): str(d.get("ensembl_id", "")) for d in diff}
    idx = genes["ensembl_id"].astype(str)
    in_list = idx.isin(tfs).to_numpy()
    is_tf = genes["is_tf"].astype(bool).to_numpy()
    if (in_list & ~is_tf).any():
        raise ValueError(f"is_tf is false for Lambert TFs: {sorted(idx[in_list & ~is_tf])[:5]}")
    out = []
    for i, sym in zip(idx[is_tf & ~in_list], genes["symbol"].astype(str)[is_tf & ~in_list]):
        a = alt.get(i, "")
        if a and a not in tfs:
            raise ValueError(f"{i}: is_tf, but neither its var index nor its ensembl_id column id {a} is a Lambert TF")
        out.append({"symbol": sym, "index": i, "ensembl_id": a, "listed": bool(a)})
    return sorted(out, key=lambda r: r["symbol"])


def run_dataset(dataset: str, extract_root: Path | None = None, out: Path | None = None,
                nnz_per_chunk: int = NNZ_PER_CHUNK, ref_pairs: pd.DataFrame | None = None) -> dict:
    """Block sums, gene tables and design rows of one dataset; returns its meta.

    ``ref_pairs`` (``reference_pairs`` format) replaces the CollecTRI pairs of the edge-set sizes (tests).  The
    meta's ``git_state`` and ``code_state`` (``common.stage_code_state``) are taken before anything is written;
    neither enters a staleness key or a compared output.
    """
    t0 = time.time()
    git = common.git_state()
    code = common.stage_code_state()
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
    ident = extract_identity(dataset, base, meta_ex)
    po = paths(dataset, out)
    common.ensure_dir(po["dir"])
    # the meta of an earlier run describes the outputs this run replaces (and may hold keys of an earlier version,
    # which the allowlist check below would refuse); without it a failed run leaves its outputs stale
    po["meta"].unlink(missing_ok=True)
    n_rows = len(blocks) + int((blocks["n_extracted"] > blocks["n_in_cap"]).sum())
    est_gb = 2 * len(blocks) * len(genes) * (7 * 8 + 2 * 4) / 2**30
    common.check_free_space(po["dir"], MIN_FREE_GB + est_gb)
    _say(f"{dataset}: {len(cells)} cells, {len(blocks)} blocks (>= {n_rows} accumulator rows), {len(genes)} genes "
         f"(<= {est_gb:.2f} GiB of sums)")
    attrs = block_sums(dataset, cells, genes, blocks, cell_block, base, po["sums"], nnz_per_chunk,
                       ident.get("counts_content_sha256"))
    eligibility = st.regime_eligibility(blocks, dataset)
    sg, dg, uni = gene_tables(po["sums"], blocks, genes, dataset, eligibility)
    edges = edge_set_rows(po["sums"], blocks, genes, dataset, eligibility, dg, ref_pairs)
    _write_parquet(blocks, po["blocks"])
    _write_parquet(genes[ex.GENE_COLUMNS].reset_index(drop=True), po["genes"])
    _write_parquet(sg, po["state_genes"])
    _write_parquet(dg, po["dataset_genes"])
    design = design_tables(cells, blocks, xblocks, uni, meta_ex, dataset, edges, block_runs)
    for name, df in design.items():
        _write_csv(df, po["design"] / f"{name}.csv")
    viol = two_gene_violations(po["dir"], dataset)
    if viol:
        raise RuntimeError(f"{dataset}: outcome-blindness check failed: {viol}")
    files = {p.relative_to(po["dir"]).as_posix(): common.sha256_file(p)
             for p in sorted(po["dir"].rglob("*")) if p.is_file() and p.name != po["meta"].name}
    source = {k: v for k, v in (meta_ex.get("source") or {}).items() if k != "path"}
    used = prespecified_used()
    meta = {"dataset": dataset, "version": VERSION, "created": dt.datetime.now().isoformat(timespec="seconds"),
            "git_head": git["git_head"], "git_state": git, "code_state": code, "extract_dir": display_path(pe["dir"]),
            "extract_canonical": _same_path(pe["dir"], ex.extract_dir(dataset)),
            "extract_identity": ident, "extract_source": source,
            "extract_selection_sha256": (meta_ex.get("selection") or {}).get("selection_sha256"),
            "extraction_cap": extraction_cap(dataset),
            "extract_block_table": xblocks is not None,
            "extract_block_runs": block_runs is not None,
            "ig_tr_diagnostic": meta_ex.get("ig_tr_diagnostic"),
            "tf_by_alternative_id": tf_by_alternative_id(genes, meta_ex),
            "broad_class": {"coverage": (meta_ex.get("design_for_g1") or {}).get("broad_class_coverage"),
                            "pooling": broad_class_pooling(cells, blocks)},
            "n_cells": int(len(cells)), "n_genes": int(len(genes)), "n_blocks": int(len(blocks)),
            "block_sums": {k: v for k, v in attrs.items() if k not in ("x", "l", "L")},
            "analysis_states": analysis_states(eligibility, dataset),
            "regime_rule": st.regime_rule(dataset),
            "block_gene_detection": BLOCK_GENE_DETECTION,
            "j_min_candidates": list(J_MIN_CANDIDATES),
            "reference_pairs": {"source": ref_source, "n_pairs": int(len(ref_pairs)),
                                "sha256": _hash_list(ref_pairs["tf_symbol"] + "|" + ref_pairs["target_symbol"])},
            "prespecified_used": used["keys"], "prespecified_used_sha256": used["hash"],
            "two_gene_check": "passed", "wall_s": round(time.time() - t0, 2),
            "peak_rss_mib": round(_peak_rss_mib(), 1), "outputs_sha256": files}
    viol = meta_violations(meta)
    if viol:
        raise RuntimeError(f"{dataset}: outcome-blindness check failed: {viol}")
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
            "runs": ["dataset", "block_id", "run"], "run_ladder": ["dataset", "block_id", "rung_order", "run"]}[name]
    return df.sort_values(keys, kind="mergesort").reset_index(drop=True)


def stored_datasets(out: Path | None = None) -> list[str]:
    return [d for d in DATASETS + SMOKE_DATASETS if (paths(d, out)["design"] / "blocks.csv").exists()]


def _text(v) -> str:
    """A stored value as text ('' when blank; an integral float without '.0')."""
    if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def _lineage_extract_identity(dataset: str) -> dict | None:
    """``pseudotime.extract_identity`` of the canonical extract of ``dataset`` (its meta and the content hashes of
    the cell and gene columns the pseudotime stage reads; no count is read), None when that extract is absent (a
    release copy without the external data) and {} when it cannot be read."""
    from ..leadlag import pseudotime as ptime
    if not ex.paths(dataset)["meta"].exists():
        return None
    try:
        return ptime.extract_identity(dataset)
    except (OSError, ValueError) as e:
        _say(f"WARNING: the {dataset} extract identity cannot be read ({e}); its lineages are marked stale")
        return {}


def pseudotime_stale(lt: pd.DataFrame | None) -> dict:
    """{lineage: [field, ...]} for the rows of pseudotime's ``design_lineages.csv`` that are not current, by the
    checks of ``pseudotime.diagnostics_problems``: ``version`` against ``pseudotime.VERSION``,
    ``prespecified_<section>_sha256`` against ``pseudotime.prespecified_hashes()`` and, for a row made from the
    canonical extract of its dataset while that extract is present, ``extract_<key>`` against
    ``pseudotime.extract_identity`` (``EXTRACT_ID_KEYS``); a missing column or value differs, and a lineage that
    PRESPECIFIED does not name is stale by ``lineage``.  Empty: every row is current (or there is no table).

    Nothing is refused: in a full rerun the driver runs ``marginals all`` (and its ``tables``) before the pseudotime
    stage, so the G1 summary marks a stale row (sections 5, 7 and 11) and the run record lists it."""
    from ..leadlag import pseudotime as ptime
    if lt is None or not len(lt) or "lineage" not in lt.columns:
        return {}
    lins = common.PRESPECIFIED["leadlag"]["lineages"]
    want = {"version": ptime.VERSION} | {f"prespecified_{s}_sha256": h for s, h in ptime.prespecified_hashes().items()}
    idents, out = {}, {}
    for _, r in lt.iterrows():
        lin = _text(r["lineage"])
        diff = [c for c, v in want.items() if _text(r.get(c)) != v]
        if lin not in lins:
            diff.insert(0, "lineage")
        elif _flag(r, "extract_canonical"):
            ds = lins[lin]["dataset"]
            if ds not in idents:
                idents[ds] = _lineage_extract_identity(ds)
            if idents[ds] is not None:
                diff += [f"extract_{k}" for k in ptime.EXTRACT_ID_KEYS
                         if _text(r.get(f"extract_{k}")) != _text(idents[ds].get(k))]
        if diff:
            out[lin] = diff
    return out


def _lineage_id_columns() -> list[str]:
    """The columns of ``design_lineages.csv`` that ``pseudotime_stale`` compares."""
    from ..leadlag import pseudotime as ptime
    return (["version"] + [f"prespecified_{s}_sha256" for s in ptime.prespecified_hashes()]
            + [f"extract_{k}" for k in ptime.EXTRACT_ID_KEYS])


def read_pseudotime(pseudotime_dir: Path | None = None, lineages_table: Path | None = None,
                    tables_dir: Path | None = None) -> dict:
    """Outputs of ``sagmb.leadlag.pseudotime`` that the G1 summary shows, where present: ``design_lineages.csv``
    and, per lineage, ``tissue_state_counts.csv``, ``donors.csv`` and the path of ``gene_split.csv``; ``stale``:
    the rows of the lineage table that are not current (``pseudotime_stale``); ``gene_split_unusable``: the gene
    splits without the integer columns the E2 counts read (an earlier pseudotime version; no E2 rows);
    ``gene_split_unchecked``: lineages with a gene split but no row in the lineage table."""
    pdir = Path(pseudotime_dir) if pseudotime_dir is not None else common.OUT / "pseudotime"
    lt = Path(lineages_table) if lineages_table is not None else \
        Path(tables_dir if tables_dir is not None else common.TABLES) / "design_lineages.csv"
    pt = {"dir": pdir, "display": display_path(pdir), "lineages_display": display_path(lt), "lineages": None,
          "tissue_state_counts": {}, "donors": {}, "gene_split": {}, "gene_split_unusable": {}}
    if lt.exists():
        # identity columns as text, so a hash or version is compared as written
        pt["lineages"] = pd.read_csv(lt, keep_default_na=False, na_values=[""],
                                     dtype={c: str for c in _lineage_id_columns()})
    for lin in common.PRESPECIFIED["leadlag"]["lineages"]:
        d = pdir / lin
        for key in ("tissue_state_counts", "donors"):
            if (d / f"{key}.csv").exists():
                pt[key][lin] = pd.read_csv(d / f"{key}.csv", keep_default_na=False, na_values=[""])
        if (d / "gene_split.csv").exists():
            miss = [c for c in GENE_SPLIT_READ if c not in _columns(d / "gene_split.csv")]
            if miss:
                pt["gene_split_unusable"][lin] = f"gene_split.csv without the integer columns {', '.join(miss)}"
            else:
                pt["gene_split"][lin] = d / "gene_split.csv"
    tab = pt["lineages"]
    pt["stale"] = pseudotime_stale(tab)
    listed = set(tab["lineage"].astype(str)) if tab is not None and "lineage" in tab.columns else set()
    pt["gene_split_unchecked"] = sorted(set(pt["gene_split"]) - listed)
    return pt


def write_tables(datasets: list[str], out: Path | None = None, tables_dir: Path | None = None,
                 reports_dir: Path | None = None, pseudotime_dir: Path | None = None,
                 lineages_table: Path | None = None, ref_pairs: pd.DataFrame | None = None,
                 extract_root: Path | None = None) -> dict:
    """Combine the per-dataset design rows into ``design_*.csv`` (plus the E2 counts from pseudotime's gene split)
    and write the G1 summary and its run record; returns the paths.

    Refuses (RuntimeError, nothing written) when a dataset's stored outputs have no meta or are stale
    (``stale_reasons``); the extract identity is checked against ``extract_root`` when given, else against the
    canonical extract when the outputs were made from it.  The combined tables are checked against the allowlist
    in a staging directory and moved into ``tables_dir`` only when every one passes (a violation also writes
    nothing).  The run record's ``git_state`` and ``code_state`` (``common.stage_code_state``: inside a
    ``reproduce_all`` run the driver's code state, which ``git_state`` cannot give there) are taken before anything
    is written, so they describe the code and not the stage's own outputs in the tracked tables directory.  Stale
    pseudotime outputs are not refused but marked (``pseudotime_stale``): in the summary, by a printed warning and
    under ``pseudotime_stale`` in the run record.
    """
    git = common.git_state()
    code = common.stage_code_state()
    td = Path(tables_dir) if tables_dir is not None else common.TABLES
    rd = Path(reports_dir) if reports_dir is not None else common.REPORTS
    metas, problems = {}, []
    for d in datasets:
        mp = paths(d, out)["meta"]
        if not mp.exists():
            problems.append(f"{d}: no {mp.name}")
            continue
        metas[d] = json.loads(mp.read_text())
        base = _extract_base(d, extract_root)
        check = extract_root is not None or bool(metas[d].get("extract_canonical"))
        problems += [f"{d}: {x}" for x in stale_reasons(metas[d], d, base, check_extract=check)]
    if problems:
        raise RuntimeError("refusing to write the design tables: " + "; ".join(problems)
                           + f" (rerun python -m sagmb.data.marginals <dataset>)")
    pt = read_pseudotime(pseudotime_dir, lineages_table, td)
    if pt["stale"]:
        _say("WARNING: stale pseudotime outputs (marked in the G1 summary; rerun the pseudotime stage, then "
             "'tables'): " + "; ".join(f"{k} ({', '.join(v)})" for k, v in pt["stale"].items()))
    for lin, why in sorted(pt["gene_split_unusable"].items()):
        _say(f"WARNING: no E2 counts for {lin}: {why} (an earlier pseudotime version)")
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
        parts = [x for x in parts if len(x)] or parts[:1]
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        tabs[name] = _sort_table(name, df) if len(df) else df
    allow = allowed_outputs()["tables"]
    common.ensure_dir(td)
    with tempfile.TemporaryDirectory(prefix=".design_staging_", dir=td) as tmp:
        staged = {}
        for name, df in tabs.items():
            staged[name] = Path(tmp) / f"design_{name}.csv"
            _write_csv(df, staged[name])
        viol = [v for n, p in staged.items()
                for v in table_violations(p) + column_violations(p, allow[f"design/{n}.csv"])]
        if viol:
            raise RuntimeError(f"outcome-blindness check of the design tables failed: {viol}")
        written = {}
        for name, p in staged.items():
            written[name] = td / p.name
            os.replace(p, written[name])
    rep = rd / REPORT_NAME
    common.ensure_dir(rd)
    rep.write_text(g1_summary(tabs, datasets, td, metas, pt))
    written["report"] = rep
    used = prespecified_used(TABLES_KEYS)
    run = {"created": dt.datetime.now().isoformat(timespec="seconds"), "version": VERSION,
           "git_state": git, "code_state": code, "report": display_path(rep),
           "report_sha256": common.sha256_file(rep), "tables_dir": display_path(td), "pseudotime": pt["display"],
           "lineages_table": pt["lineages_display"], "pseudotime_stale": pt["stale"],
           "pseudotime_gene_split_unusable": pt["gene_split_unusable"],
           "pseudotime_gene_split_unchecked": pt["gene_split_unchecked"],
           "prespecified_used": used["keys"], "prespecified_used_sha256": used["hash"],
           "datasets": {d: {k: m.get(k) for k in ("created", "git_head", "git_state", "code_state",
                                                  "prespecified_used_sha256", "extract_identity", "extract_dir")}
                        for d, m in metas.items()}}
    common.write_json(run, rd / REPORT_RUN_NAME)
    written["report_run"] = rd / REPORT_RUN_NAME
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


def _fmt_median(v: pd.Series) -> str:
    """The median of counts as text: an integer, or one decimal when it is the mean of two middle values."""
    if not len(v):
        return ""
    m = float(pd.Series(v).astype(float).median())
    return f"{m:,.0f}" if m.is_integer() else f"{m:,.1f}"


def _pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:.2f}%" if b else "n/a"


def _broad_class_lines(dataset: str, bc: dict) -> list[str]:
    """The broad_cell_class sensitivity sentences of one dataset from its meta (``broad_class``: the extract's
    coverage counts and ``broad_class_pooling``)."""
    cov, pool = bc.get("coverage") or {}, bc.get("pooling") or {}
    n_min, cap = cov.get("block_min_cells", _shared()["block_min_cells"]), _shared()["block_cap"]
    out = []
    for s in ("3p", "5p"):
        c, q = cov.get(s), pool.get(s)
        if not c and not q:
            continue
        txt = f"Broad-class sensitivity ({dataset}, {s}): "
        if c:
            miss, qc = int(c["of_which_not_in_extraction_set"]), int(c["qc_cells_in_eligible_broad_blocks"])
            txt += (f"{miss:,} of the {qc:,} QC cells ({_pct(miss, qc)}) of eligible broad-class blocks (donor x "
                    f"tissue x broad_cell_class with >= {n_min} QC cells; {int(c['broad_blocks_eligible']):,} blocks) "
                    f"are absent from the coarser sensitivity because they belong to source-label blocks with fewer "
                    f"than {n_min} cells. ")
        if q:
            txt += (f"The coarser blocks pool the per-label capped subsamples, so they are not capped at {cap} "
                    f"and their label mix can depart from the broad class's: of the {q['n_broad_blocks']:,} pooled "
                    f"blocks (in_cap cells of every extracted label block, lineage blocks below {n_min} cells "
                    f"included; pooled blocks whose label blocks hold >= {n_min} QC cells), "
                    f"{q['n_over_block_cap']:,} hold more than {cap} in_cap cells (max {q['max_in_cap']:,})")
            if q.get("n_multi_label"):
                txt += (f", and the {q['n_multi_label']:,} with >= 2 labels differ from the QC-proportional mix of "
                        f"their extracted labels by a total-variation distance of median {q['tv_median']:.3f} (90th "
                        f"percentile {q['tv_q90']:.3f}, max {q['tv_max']:.3f})")
            txt += "."
        out.append(txt.rstrip() + "\n")
    return out


def _donors_by_state(bl: pd.DataFrame, dataset: str, stratum: str) -> pd.Series:
    """Donors with an eligible block of each state (stratum ``stratum``), most first."""
    b = bl[(bl["dataset"] == dataset) & (bl["stratum"] == stratum) & bl["state"].notna() & _as_bool(bl["eligible"])]
    n = b.groupby("state")["donor"].nunique()
    return n.sort_index().sort_values(ascending=False, kind="mergesort")


def _j_min_reach(bl: pd.DataFrame, dataset: str) -> list[str]:
    """Which analysis states can reach each J_min candidate (donors with an eligible 3p block >= J)."""
    reg = set(bl.loc[(bl["dataset"] == dataset) & _as_bool(bl["regime_eligible"]), "state"].dropna())
    n = _donors_by_state(bl, dataset, st.ELIGIBILITY_STRATUM)
    n = n[n.index.isin(reg)]
    out = [f"States that can reach each J_min candidate ({dataset}; analysis states by donors with an eligible 3p "
           "block; an E1 edge needs >= 2 such states):"]
    for J in J_MIN_CANDIDATES:
        ok = n[n >= J]
        if len(ok) == len(n):
            out.append(f"- J_min = {J}: all {len(n)} analysis states.")
        else:
            out.append(f"- J_min = {J}: {len(ok)} of {len(n)} analysis states"
                       + (": " + ", ".join(f"{k} ({int(v)})" for k, v in ok.items()) if len(ok) else "") + ".")
    return out


def _label_fates_text(sts: pd.DataFrame, labels) -> str:
    parts = []
    for lab in labels:
        f = sts[sts["label"] == lab]
        if not len(f):
            parts.append(f"{lab} (not in the data)")
            continue
        parts.append(f"{lab} (" + "; ".join(f"{r.dataset}: {r.fate}, {int(r.n_cells):,} QC cells"
                                            for r in f.itertuples()) + ")")
    return "; ".join(parts)


def _generic_text(sts: pd.DataFrame, bl: pd.DataFrame, labels, datasets: list[str]) -> str:
    """Generic labels dropped by definition: their QC cells and, per dataset with a regime rule, the donors with an
    eligible 3p block of the label and whether the label would pass the rule as a state of its own."""
    parts = []
    for lab in labels:
        f = sts[(sts["label"] == lab) & (sts["fate"] == "dropped_generic")]
        if not len(f):
            parts.append(f"{lab} (not in the data)")
            continue
        bits = []
        for r in f.itertuples():
            rule = st.regime_rule(r.dataset) if r.dataset in datasets else None
            b = bl[(bl["dataset"] == r.dataset) & (bl["cell_type"] == lab) & (bl["stratum"] == st.ELIGIBILITY_STRATUM)
                   & _as_bool(bl["eligible"])]
            t = f"{r.dataset}: {int(r.n_cells):,} QC cells, {b['donor'].nunique()} donors with an eligible 3p block"
            if rule is not None:
                t += (" (would pass" if b["donor"].nunique() >= rule["min_donors"] else " (would not pass") + \
                     f" the regime rule '{rule['text']}' as a state)"
            bits.append(t)
        parts.append(f"{lab} (" + "; ".join(bits) + ")")
    return "; ".join(parts)


def _ladder_text(ladder: pd.DataFrame | None, dataset: str) -> str:
    if ladder is None or not len(ladder):
        return ""
    lad = ladder[ladder["dataset"] == dataset]
    if not len(lad):
        return ""
    tot = lad.groupby(["rung_order", "rung"])["n_cells"].sum().reset_index().sort_values("rung_order")
    return "; run-split ladder: " + ", ".join(f"{r.rung} {int(r.n_cells):,}" for r in tot.itertuples())


def _five_prime_lines(bl: pd.DataFrame, datasets: list[str]) -> list[str]:
    """The 5' stratum: descriptive only, restricted to the 3'-regime-eligible states; donors with 5' cells and the
    most donors with an eligible 5' block of one 3'-regime-eligible state, against the regime rule (a state that
    is not eligible in 3' never enters, whatever its 5' donors); a dataset without a regime rule counts every
    state."""
    out = []
    for d in datasets:
        b5 = bl[(bl["dataset"] == d) & (bl["stratum"] == "5p") & (bl["n_qc"].astype(float) > 0)]
        if not len(b5):
            continue
        rule = st.regime_rule(d)
        n = _donors_by_state(bl, d, "5p")
        if rule is not None:
            n = n[n.index.isin(set(bl.loc[(bl["dataset"] == d) & _as_bool(bl["regime_eligible"]), "state"].dropna()))]
        top = int(n.iloc[0]) if len(n) else 0
        states = ", ".join(k for k, v in n.items() if int(v) == top) if top else "none"
        t = (f"- **5' stratum ({d}).** {_shared()['assay_sensitivity']}: descriptive only"
             + (", restricted to the 3'-regime-eligible states" if rule is not None else "")
             + f". {b5['donor'].nunique()} donors have 5' QC cells; at most {top} donors have an eligible 5' block of "
             + ("one of these states" if rule is not None else "one state") + f" ({states})")
        if rule is not None:
            t += (", so no regime is eligible in 5' alone" if top < rule["min_donors"] else
                  ", which would meet the regime rule, but 5' stays descriptive") + f" (rule: '{rule['text']}')"
        out.append(t + ".")
    return out or ["- **5' stratum.** No 5' blocks in these datasets."]


# Section 7: the gate-G1 quantities of pseudotime's design_lineages.csv (root rule A5 = D5, B4 half placebos = D6,
# ordering libraries = D7, two-group placebo = D9), one table per topic with one column per lineage; a column the
# table lacks is left out and a topic without any of its columns is skipped.  The flags are read as stored (the
# thresholds are pseudotime's, from the PRESPECIFIED keys named in each title).
PSEUDOTIME_G1_TABLES = (
    ("Root rule A5 and the full-data ordering (leadlag.dpt.root, leadlag.gap_flag; flagged runs are kept)",
     ["root_state", "terminal_state", "n_root_state", "n_root_extreme", "root_dc1_auc", "root_auc_flag",
      "root_dc1_rank", "root_share_beyond", "n_components", "components_flag", "n_nonfinite", "gap", "gap_flag",
      "plasmode_dc1_auc", "plasmode_auc_flag"]),
    ("Ordering libraries (leadlag.ordering_library): lib_O and lib_O2 (cells with a library <= 0 are excluded from "
     "that ordering), the E-gene share of lib_decontx_nondom, and the Spearman of each sensitivity ordering (lib_nonE, "
     "the shared library lib_decontx_nondom, all tissues) and of the plasmode with the primary u; O and O2 genes of a "
     "dominant class (ig) stay ordering features but are outside lib_O and lib_O2 (n_O_outside_library, "
     "n_O2_outside_library)",
     ["n_lib_O_excluded", "lib_O_min", "lib_O_q05", "lib_O_median", "n_lib_O2_excluded", "lib_O2_min", "lib_O2_q05",
      "lib_O2_median", "lib_E_share_median", "lib_E_share_q90", "lib_nonE_spearman", "shared_lib_spearman",
      "sensitivity_spearman", "plasmode_spearman", "n_hvg", "n_hvg_plasmode", "hvg_all_of_O2", "n_O_outside_library",
      "n_O2_outside_library"]),
    ("Placebo orderings (leadlag.placebo_orderings): Spearman with the primary u of the random projections (median "
     "|rho|), the library-size rank and the two-group orderings; the full-data B4 identity (minimum Spearman of the "
     "B4 construction with the stored projection placebo, largest relative score error); B4 stability in the halves "
     "(Spearman of each half's placebo with the full-data placebo on the half's cells)",
     ["proj_placebo_abs_spearman_median", "libsize_placebo_spearman", "n_two_group", "two_group_spearman_median",
      "b4_full_spearman_min", "b4_full_max_rel_error", "donor_half_proj_placebo_spearman_median",
      "donor_half_proj_placebo_spearman_min", "donor_half_libsize_placebo_spearman_median",
      "cell_half_proj_placebo_spearman_median", "cell_half_proj_placebo_spearman_min"]),
    ("Half-samples (leadlag.half_samples, leadlag.donor_rule, leadlag.half_state_min): Spearman of each half's u "
     "with the full-data u, Kish effective donors, and the halves flagged for a small state, for the DC1 AUC of the "
     "half's own A5 root or for a disconnected kNN graph (all kept)",
     ["n_donors_rule", "donor_rule_pass", "fallback", "donor_halves_design", "donor_halves_done",
      "donor_half_spearman_min", "donor_half_spearman_median", "donor_half_kish_min", "donor_half_kish_median",
      "donor_halves_state_flagged", "donor_halves_auc_flagged", "donor_halves_components_flagged",
      "cell_halves_done", "cell_half_spearman_min", "cell_half_spearman_median", "cell_halves_state_flagged",
      "cell_halves_auc_flagged", "cell_halves_components_flagged"]),
)


def _by_lineage(lt: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """``cols`` of the lineage table, one row per field and one column per lineage."""
    return lt.set_index("lineage")[cols].T.reset_index().rename(columns={"index": "field"})


def _count(v) -> int:
    """A stored count, 0 when blank."""
    v = pd.to_numeric(pd.Series([v]), errors="coerce").iloc[0]
    return 0 if pd.isna(v) else int(v)


def _flag(r: pd.Series, col: str) -> bool:
    return col in r.index and bool(_as_bool(pd.Series([r[col]])).iloc[0])


def _pseudotime_flags(r: pd.Series) -> list[str]:
    """The flags of one lineage row of design_lineages.csv as phrases (empty: nothing flagged)."""
    out = []
    if _flag(r, "root_auc_flag"):
        out.append(f"full-data DC1 AUC {_fmt(r['root_dc1_auc'])} flagged by leadlag.dpt.root (an orientation caveat)")
    if _flag(r, "components_flag"):
        out.append(f"full-data kNN graph with {_fmt(r.get('n_components'))} connected components")
    if _count(r.get("n_nonfinite")):
        out.append(f"{_fmt(r['n_nonfinite'])} cells with non-finite DPT excluded")
    if _flag(r, "gap_flag"):
        out.append(f"gap {_fmt(r['gap'])} flagged by leadlag.gap_flag")
    if _flag(r, "plasmode_auc_flag"):
        out.append(f"plasmode DC1 AUC {_fmt(r['plasmode_dc1_auc'])} flagged")
    for lib, text in (("O", "the O ordering"), ("O2", "the plasmode ordering")):
        if _count(r.get(f"n_lib_{lib}_excluded")):
            out.append(f"{_fmt(r[f'n_lib_{lib}_excluded'])} cells with lib_{lib} <= 0 excluded from {text}")
    if str(r.get("donor_rule_pass", "")) not in ("", "nan", "None") and not _flag(r, "donor_rule_pass"):
        why = [f"{_fmt(r['n_donors_rule'])} donors meet it"] if _fmt(r.get("n_donors_rule")) else []
        why += [f"fallback: {r['fallback']}"] if _fmt(r.get("fallback")) not in ("", "nan") else []
        out.append("donor rule not met" + (f" ({'; '.join(why)})" if why else ""))
    for kind in ("donor", "cell"):
        done = _count(r.get(f"{kind}_halves_done"))
        for col, text in (("auc_flagged", "AUC-flagged"), ("components_flagged", "with a disconnected kNN graph")):
            k = _count(r.get(f"{kind}_halves_{col}"))
            if k:
                out.append(f"{k:,} of {done:,} {kind} halves {text}")
        k = _count(r.get(f"{kind}_halves_state_flagged"))
        if k:
            n = _count(r.get("donor_halves_design")) if kind == "donor" else done
            out.append(f"{k:,} of {n:,} {kind} halves with a state below leadlag.half_state_min"
                       + (" (whole design)" if kind == "donor" else ""))
    return out


def _stale_text(stale: dict) -> str:
    """'B_plasma (version, prespecified_leadlag_sha256); mono_macro (...)' (``pseudotime_stale``, table order)."""
    return "; ".join(f"{lin} ({', '.join(fields)})" for lin, fields in stale.items())


def _e2_lineage_label(lineage: str, pt: dict) -> str:
    """The lineage of an E2 row as the summary shows it: marked when its pseudotime run is stale or unchecked."""
    if lineage in (pt.get("stale") or {}):
        return f"{lineage} (STALE)"
    return f"{lineage} (not checked)" if lineage in (pt.get("gene_split_unchecked") or ()) else lineage


def _e2_flag_lines(lineages: list[str], pt: dict) -> list[str]:
    """Why E2 rows are marked (``_e2_lineage_label``); empty when none is."""
    stale = [x for x in lineages if x in (pt.get("stale") or {})]
    unchecked = [x for x in lineages if x not in stale and x in (pt.get("gene_split_unchecked") or ())]
    out = []
    if stale:
        out.append(f"**STALE** E2 rows ({', '.join(stale)}): from the gene split of a pseudotime run that is not "
                   "current (section 7); rerun the pseudotime stage, then `python -m sagmb.data.marginals tables`.\n")
    if unchecked:
        out.append(f"E2 rows not checked ({', '.join(unchecked)}): the lineage has a gene split but no row in "
                   f"`{pt.get('lineages_display', 'design_lineages.csv')}`, so the currency of its pseudotime run is "
                   "unknown.\n")
    return out


def _pseudotime_lines(lt: pd.DataFrame) -> list[str]:
    """The G1 tables of section 7 (``PSEUDOTIME_G1_TABLES``) and the flags of each lineage."""
    out = []
    for title, cols in PSEUDOTIME_G1_TABLES:
        have = [c for c in cols if c in lt.columns]
        if have:
            out += [f"{title}:\n", _md(_by_lineage(lt, have))]
    if out:
        out.append("Flags of the pseudotime stage (read from the table; every flagged run is kept):")
        out += [f"- **{r['lineage']}**: " + ("; ".join(_pseudotime_flags(r)) or "nothing flagged") + "."
                for _, r in lt.iterrows()]
        out.append("")
    return out


def g1_summary(tabs: dict, datasets: list[str], tables_dir: Path, metas: dict | None = None,
               pt: dict | None = None) -> str:
    """The G1 design summary (markdown); every number is read from ``tabs``, the dataset metas and the pseudotime
    outputs ``pt`` (``read_pseudotime``).  Paths are machine-neutral and no run-specific value (date, git head,
    timing) enters, so the same inputs give the same bytes; the run is recorded in ``REPORT_RUN_NAME``."""
    sh = _shared()
    metas = metas or {}
    pt = pt or {"display": "(not given)", "lineages": None, "tissue_state_counts": {}, "donors": {},
                "gene_split": {}}
    ths = thresholds()
    L = []
    w = L.append
    w("# G1 design summary (stage S1, outcome-blind)\n")
    w(f"Generated by `python -m sagmb.data.marginals tables` from the design tables in "
      f"`{display_path(tables_dir)}` (`design_*.csv`) and the pseudotime outputs in `{pt['display']}` (section 7). "
      "Every number below is read from those files; thresholds are quoted from PRESPECIFIED or the module constants. "
      "Only marginal and design quantities exist at this stage: no statistic involving two genes of the data was "
      "computed (the edge-set sizes of section 5 combine the reference with one-gene indicators).\n")
    uncapped = [d for d in datasets if extraction_cap(d) is None]
    w(f"Datasets: {', '.join(datasets)}. Block = {sh['block']} (stratum separate), eligible with >= "
      f"{sh['block_min_cells']} QC cells; analysis cap {sh['block_cap']} cells per block, cap sensitivity "
      f"{sh['block_cap_sensitivity']}"
      + (f"; {', '.join(uncapped)}: every QC cell of the eligible blocks is extracted "
         "(shared.extract_cells_by_dataset), with the caps as nested subsets" if uncapped else "") + ".\n")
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
          f"state; {el['donor'].nunique()} donors have an eligible 3p block with a state.\n")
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
                     "median_n_qc_eligible": _fmt_median(e["n_qc"]),
                     f"eligible_blocks_over_cap_{sh['block_cap']}": int((e["n_qc"] > sh["block_cap"]).sum()),
                     f"eligible_blocks_over_cap_{sh['block_cap_sensitivity']}":
                         int((e["n_qc"] > sh["block_cap_sensitivity"]).sum()),
                     "qc_cells_eligible_blocks": qe, "extracted_eligible_blocks": int(e["n_extracted"].sum()),
                     "in_cap_eligible_blocks": ie, "in_cap_share_of_qc": ie / qe if qe else np.nan,
                     "cells_extracted": int(b["n_extracted"].sum()), "cells_in_cap": int(b["n_in_cap"].sum())})
    w(_md(pd.DataFrame(rows)))
    for d in datasets:
        bc = ((metas.get(d) or {}).get("broad_class")) or {}
        for line in _broad_class_lines(d, bc):
            w(line)

    w("## 4. Gene universe\n")
    w(f"U_k = protein-coding genes outside the classes {sh['universe_excluded_classes']} detected (decontX count > 0) "
      f"in >= {ths[0]:g} of state k's in_cap 3p cells of eligible blocks (sensitivities "
      f"{', '.join(f'{t:g}' for t in ths[1:])}); U = union over the analysis states (regime-eligible states; for "
      "a dataset without a regime rule, every state with an eligible block). n_tfs = Lambert TFs in the set "
      "(the extract's is_tf, matched by the var index or by the consortium ensembl_id column).\n")
    ucols = ["dataset", "state", "regime_eligible", "analysis_state", "n_donors", "n_cells"] + \
        [f"n_genes_{tlabel(t)}" for t in ths] + [f"n_tfs_{tlabel(t)}" for t in ths]
    w(_md(uni, ucols))
    for d in datasets:
        alt = (metas.get(d) or {}).get("tf_by_alternative_id") or []
        if alt:
            w(f"{d}: " + "; ".join(f"{r['symbol']} ({r['index']}) is a TF of the Lambert list only by its "
                                   + (f"ensembl_id-column id {r['ensembl_id']}" if r.get("ensembl_id") else
                                      "ensembl_id-column id (not among the ids the extract meta lists)")
                                   for r in alt) + ".\n")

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
        if _role(d) == "primary":
            for line in _j_min_reach(bl, d):
                w(line)
            w("")
        e2 = e[e["edge_set"] == "E2 lineage detection"]
        if len(e2):
            w("E2 lineage-detection counts (before the R2_t screen):\n")
            w(_md(e2.assign(lineage=[_e2_lineage_label(x, pt) for x in e2["lineage"]]),
                  ["lineage", "detection_threshold", "n_pairs", "n_tfs", "n_targets"]))
            for line in _e2_flag_lines(sorted(set(e2["lineage"])), pt):
                w(line)
    unusable = pt.get("gene_split_unusable") or {}
    if unusable:
        w("E2 lineage-detection counts not computed for " + "; ".join(f"{k} ({v})" for k, v in sorted(unusable.items()))
          + ": an earlier pseudotime version; rerun the pseudotime stage, then `python -m sagmb.data.marginals "
          "tables`.\n")
    elif not len(es) or not (es["edge_set"] == "E2 lineage detection").any():
        w("E2 lineage-detection counts: no pseudotime gene split found in "
          f"`{pt['display']}`; rerun `python -m sagmb.data.marginals tables` after the pseudotime stage.\n")

    w("## 6. State review\n")
    w(f"Per state, over its analysis cells (in_cap cells of eligible 3p blocks): the manual-annotation share, the "
      "broad_cell_class mix, the tissues and the share of the largest; per donor x tissue unit, the number of "
      f"source-label blocks and the units whose pooled in_cap cells exceed block_cap ({sh['block_cap']}; source "
      "labels merged into one state keep their own blocks and caps). Lexical parents are kept labels whose words "
      "occur, in order, in the state's name: a proxy for the Cell Ontology parent, which the extract does not "
      "carry (it misses the nestings that the names do not show).\n")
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
    stale = pt.get("stale") or {}
    if stale:
        w(f"**STALE**: the stored pseudotime outputs of {_stale_text(stale)} differ from the current pseudotime "
          "module version, the hashes of the PRESPECIFIED keys the stage reads or the extract it read (the fields "
          "named are columns of the lineage table); the quantities below, the flags in section 11 and the E2 rows "
          "of these lineages in section 5 are those of the stored run. Rerun the pseudotime stage, then "
          "`python -m sagmb.data.marginals tables`.\n")
    ll = common.PRESPECIFIED["leadlag"]
    w(f"Lineage cells: {ll['lineage_cells']}. Tissue rule: {ll['lineage_tissue_rule']} (applied by "
      "`sagmb.leadlag.pseudotime`). Lineage-state cells of the block table (3p, in_cap, any block size; before the "
      "tissue rule):\n")
    w(_md(_lineage_cells(bl)))
    lt = pt.get("lineages")
    if lt is not None and len(lt):
        w(f"Gate-G1 quantities of the pseudotime stage (`{pt['lineages_display']}`; one column per lineage):\n")
        for line in _pseudotime_lines(lt):
            w(line)
        w(f"Every column of `{pt['lineages_display']}` (one column per lineage):\n")
        w(_md(_by_lineage(lt, [c for c in lt.columns if c != "lineage"])))
    listed = set(lt["lineage"].astype(str)) if lt is not None and len(lt) and "lineage" in lt.columns else set()
    unlisted = sorted((set(pt.get("tissue_state_counts", {})) | set(pt.get("donors", {}))) - listed)
    if unlisted:
        w(f"Lineage files of {', '.join(unlisted)} are shown without a row in "
          f"`{pt.get('lineages_display', 'design_lineages.csv')}`, so their currency is not checked.\n")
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
    w("lib = lib_decontx_nondom, the decontX library of shared.library_genes (the kept protein-coding genes "
      "outside the dominant classes Ig, haemoglobin, MT and RP); non-library fraction = 1 - lib_decontx_nondom / "
      "lib_decontx_all, the share of the counts over all source genes that lies outside the library genes "
      "(dominant classes and every non-protein-coding gene); in_cap cells of eligible blocks.\n")
    for d, m in metas.items():
        ig = (m or {}).get("ig_tr_diagnostic") or {}
        if "n_ig_tr_biotype" in ig:
            w(f"{d}: {ig['n_not_caught']} of {ig['n_ig_tr_biotype']} IG_*/TR_* biotype source genes are not "
              "classed as dominant by the regex (diagnostic only; none is protein-coding, so none is a library "
              "gene).\n")
    if len(lib):
        lb = lib.sort_values(["dataset", "stratum", "nonlibrary_fraction_median"], ascending=[True, True, False])
        w(_md(lb, ["dataset", "stratum", "state", "regime_eligible", "n_cells", "lib_decontx_nondom_q25",
                   "lib_decontx_nondom_median", "lib_decontx_nondom_q75", "nonlibrary_fraction_q25",
                   "nonlibrary_fraction_median", "nonlibrary_fraction_q75"]))

    w("## 10. 10X runs and the cap\n")
    w(f"Per eligible block and 10X run: n_qc = QC cells of the run (exact when every QC cell of the block is "
      f"extracted: blocks with <= {sh['block_cap_sensitivity']} QC cells, and every block of a dataset extracted "
      "without a cap; for larger blocks from the extract's block_runs table, blank without it), n_extracted (cap "
      f"{sh['block_cap_sensitivity']}, none for a dataset extracted without a cap) and n_in_cap (cap "
      f"{sh['block_cap']}); shares are within the block.\n")
    ladder = tabs.get("run_ladder")
    for d in datasets:
        r = runs[runs["dataset"] == d] if len(runs) else runs
        if not len(r):
            continue
        per = r.groupby("block_id").agg(n_runs=("n_runs", "first"), n_in_cap=("n_in_cap", "sum"))
        w(f"**{d}**: {len(per)} eligible blocks; {int((per['n_runs'] >= 2).sum())} with >= 2 10X runs among the "
          f"in_cap cells; {int(r['n_qc'].isna().sum())} block-runs without a QC count.\n")
        if _role(d) == "run_split_placebo" or len(r) <= 30:
            rr = r.copy()
            tot_cap = rr.groupby("block_id")["n_in_cap"].transform("sum")
            rr["share_qc"] = rr["n_qc"].astype(float) / rr["n_qc_block"].astype(float)
            rr["share_in_cap"] = rr["n_in_cap"] / tot_cap.where(tot_cap > 0)
            w(_md(rr, ["block_id", "state", "stratum", "n_qc_block", "run", "n_qc", "share_qc", "n_extracted",
                       "n_in_cap", "share_in_cap"]))
        lad = ladder[ladder["dataset"] == d] if ladder is not None and len(ladder) else None
        if lad is not None and len(lad):
            w(f"Run-split ladder ({d}; shared.extract_cells_by_dataset): cells per 10X run on each nested rung; "
              "the in_cap rung is the comparison with the immune run split; no segment labels exist, so a run "
              "difference may be compositional.\n")
            w(_md(lad, ["block_id", "state", "rung", "definition", "run", "n_cells", "n_cells_block",
                        "share_of_block"]))

    w("## 11. Decisions at G1\n")
    w("The choices below were made at gate G1 on the design quantities of the full S1 run; PRESPECIFIED and the "
      "decision log hold them, and the numbers are those of this run.\n")
    if stale:
        w(f"- **STALE pseudotime outputs.** {_stale_text(stale)}: not current (section 7); the lineage tissues, the "
          "pseudotime flags and the E2 rows of these lineages are those of the stored run.")
    sm = sh["state_map"]
    merged = sts[sts["fate"] == "merged"]
    w("- **State map** (shared.state_definition). Merges made: only "
      + "; ".join(f"{k} -> {v}" for k, v in sm["merge"].items()) + ". Cells per merged label are in section 8.")
    if len(merged):
        w(f"  Merged labels present: {merged['label'].nunique()} ({int(merged['n_cells'].sum()):,} cells).")
    w("  Kept as their own states although nested in a kept parent: " + _label_fates_text(sts, G1_SEPARATE_LABELS)
      + ".")
    w("  Dropped by definition although populous: " + _generic_text(sts, bl, G1_GENERIC_BY_DEFINITION, datasets)
      + ".")
    if len(sr):
        a = sr[_as_bool(sr["analysis_state"])]
        w(f"- **Source-label blocks** (shared.block kept). {int((a['n_source_labels'].astype(int) >= 2).sum())} "
          f"analysis states pool >= 2 source labels; {int(a['n_units_multi_label'].astype(int).sum())} of their "
          f"donor x tissue units have >= 2 source-label blocks and {int(a['n_units_over_cap'].astype(int).sum())} "
          "exceed block_cap pooled (section 6); a unit combines its label blocks (cond.unit_statistic).")
        nest = pd.concat(nested_all) if nested_all else sr.iloc[0:0]
        w(f"- **Nested kept labels.** {len(nest)} kept labels are nested by name in another kept label (section 6; "
          "lexical proxy); they stay their own states.")
    gen = sts[sts["fate"] == "dropped_generic"]
    w("- **Generic labels.** Dropped: " + ", ".join(sm["generic_dropped"]) +
      f". Present in the data: {gen['label'].nunique()} labels, {int(gen['n_cells'].sum()):,} cells (section 8).")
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
    if lt is not None and len(lt) and any(c in lt.columns for _, cols in PSEUDOTIME_G1_TABLES for c in cols):
        w("- **Pseudotime (A5 root, ordering libraries, two-group and B4 placebos).** Flags of the stored "
          "pseudotime run (section 7): " + "; ".join(f"{r['lineage']}: " + (", ".join(_pseudotime_flags(r)) or "none")
                                            for _, r in lt.iterrows()) + ".")
    for d in datasets:
        b = bl[(bl["dataset"] == d) & _as_bool(bl["eligible"])]
        if _role(d) == "run_split_placebo" and len(b):
            cap_text = ("all extracted (shared.extract_cells_by_dataset)" if extraction_cap(d) is None
                        else f"{int(b['n_extracted'].sum()):,} extracted")
            w(f"- **Cap ({d}).** {int(b['n_qc'].sum()):,} QC cells in eligible blocks, {cap_text}, "
              f"{int(b['n_in_cap'].sum()):,} in the analysis cap" + _ladder_text(ladder, d)
              + " (sections 3 and 10).")
    w(f"- **Universe threshold.** {ths[0]:g} (sizes at each detection threshold in section 4).")
    w(f"- **Edge sets.** J_min is set at F2 from {list(J_MIN_CANDIDATES)} by cond.j_min_rule (section 5 lists the "
      f"states that can reach each candidate); the E2 detection thresholds {list(E2_LINEAGE_DETECTION)} are "
      "PRESPECIFIED leadlag.evaluability_screen.")
    for line in _five_prime_lines(bl, datasets):
        w(line)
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
        bad = {d: two_gene_violations(paths(d, a.out)["dir"], d) for d in ds}
        for d, v in bad.items():
            print(f"{d}: {'ok' if not v else v}")
        return 1 if any(bad.values()) else 0
    if a.cmd == "tables":
        ds = a.datasets or ([d for d in DATASETS if d in stored_datasets(a.out)] if a.allow_missing else list(DATASETS))
        w = write_tables(ds, a.out, a.tables_dir, a.reports_dir, a.pseudotime_dir, a.lineages_table,
                         extract_root=a.extract_root)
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
        w = write_tables(todo, a.out, a.tables_dir, a.reports_dir, a.pseudotime_dir, a.lineages_table,
                         extract_root=a.extract_root)
        for k, p in w.items():
            _say(f"wrote {k}: {display_path(p)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
