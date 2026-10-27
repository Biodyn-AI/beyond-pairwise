"""Streaming extraction of the Tabula Sapiens count layers (pipeline stage ``extract``, stage S1).

Writes, per dataset, the extracted-data format of :mod:`sagmb.data.extracted` in
``common.OUT_EXT/extract/<dataset>/`` (``cells.parquet``, ``genes.parquet``, ``counts_decontx.h5``,
``counts_raw.h5``, ``extract_meta.json``), plus ``blocks.parquet`` (one row per block of candidate cells, design
counts only), ``block_runs.parquet`` (QC cells per block x 10X run: ``block_id``, ``10X_run``, ``n_qc``) and
``_work/`` (the decontX QC pass and the checkpoints).  ``all`` also writes ``cross_extract_dedup.json`` next to
the dataset directories (observation_joinid intersections of the three extracts, all 0; run-specific).

    PYTHONPATH=src python -m sagmb.data.extract all                      # immune, lung, kidney; both layers
    PYTHONPATH=src python -m sagmb.data.extract kidney --layer decontx   # one dataset, one layer
    PYTHONPATH=src python -m sagmb.data.extract immune --resume          # continue after an interruption
    PYTHONPATH=src python -m sagmb.data.extract immune --dry-run         # selection counts (obs + indptr only)
    PYTHONPATH=src python -m sagmb.data.extract all --dry-run            # ... and candidate joinid overlaps
    PYTHONPATH=src python -m sagmb.data.extract kidney --verify-only     # re-compare random cells with the source
    PYTHONPATH=src python -m sagmb.data.extract immune_subset_20000      # smoke tests only (not part of all)

Run with the thread caps of ``common.thread_env`` (2 threads).  Streaming refuses on a busy machine
(``common.machine_status``; exit 75) unless ``--force-busy`` is given or ``reproduce_all`` (``SAGMB_RUN_ID``)
has already applied its guard.

Selection (PRESPECIFIED ``shared``; counts of every step by stratum in the meta)
1. obs (h5py, categoricals decoded): assay in ``extract_strata`` (``3p`` primary, ``5p`` stratum; Smart-seq
   dropped); lung and kidney keep compartment != Immune (``dedup_rule``); ``excluded_states`` dropped.
2. Dedup, before any pass (obs only; nothing is written on failure): the candidates' observation_joinid must be
   unique and disjoint from the candidate cells of the other analysis source files (immune, lung, kidney; the
   subset only against lung and kidney) and from the cells.parquet of their extracts present; checked again on
   the extracted cells at the end.  An overlap raises ``DedupError``.
3. QC (``cell_qc``): decontX total over all source genes >= 500 and >= 200 genes with decontX count > 0.
4. Blocks ``donor|tissue|<label>|stratum`` of the QC cells.  ``<label>`` is the third factor of PRESPECIFIED
   ``block`` (``block_key``): ``cell_type`` = the source label; ``state`` = ``state_map`` of it (a label without a
   state keeps its own label), so the merged source labels of a donor x tissue are nested in one block.
   ``block_n_qc``; ``block_eligible`` = block_n_qc >= ``block_min_cells``; ``lineage_state`` = the state of the
   cell type is a state of a leadlag lineage of the dataset (``immune_subset_20000`` uses the immune lineages).
5. ``cap_rank``: the cell's position in a permutation of its block's QC cells (source order) drawn from
   ``common.rng("extract.cap.<dataset>.<block_id>")``; extracted = (eligible or lineage) and cap_rank <
   ``block_cap_sensitivity`` (``extract_cells``), except for a dataset that ``extract_cells_by_dataset`` names
   (kidney: every QC cell of the eligible blocks, no cap; ``extraction_uncapped``); ``in_cap`` = cap_rank <
   ``block_cap``, and in_cap, cap_rank < block_cap_sensitivity and the extracted cells are nested by construction.

For the author's gate G1 the meta (and the dry run) also hold ``design_for_g1``: the design counts of both
block keys (blocks, eligible blocks, extracted and in-cap cells, donor x tissue x state units holding several
blocks, merged-label cells dropped although their pooled state unit is eligible) and the coverage of the
``broad_cell_class`` state sensitivity (QC cells of eligible broad-class blocks that the extraction leaves out).

Libraries (PRESPECIFIED ``library_genes``): ``lib_<layer>_nondom`` = the sum of the counts of the kept
protein-coding genes with empty ``gene_class`` (outside the classes of ``dominant_gene_regex``), i.e. a row sum of
the count file over those columns (``extracted.library_from_counts`` recomputes it from the extract alone);
``lib_<layer>_all`` = the sum over all source genes (cell QC, the log-scale check, the all-genes size-factor
sensitivity, descriptive library shares such as the IG_/TR_ biotype diagnostic of the meta); ``ngenes_<layer>`` =
source genes of any biotype with count > 0.  ``library_rule`` hashes the keys that define the library and the gene
classes; each layer records the hash its library column follows.

Verification after streaming (``verify_sample``): a seeded random sample of ``--verify`` cells is re-read from
the source (kept-gene counts and the three per-cell columns of both layers, each recomputed from the full source
row), and the source X rows of those cells are compared with ``extracted.log1p_cp10k(decontX row,
lib_decontx_all)`` over all source genes (the stored X is normalised by the all-gene total); the 99th percentile
of |difference| over the nonzero entries of either must not exceed PRESPECIFIED ``log_check_tolerance_p99``.
Count files carry ``content_sha256`` (SHA-256 over shape, indptr, indices and data): their identity, because the
file bytes depend on ``--target-nnz`` and on the resume history.  ``extract_meta.json`` holds ``identity``
(``extract_identity``: selection, source, cells, genes and count contents, library rule; no timestamps), which
the later stages use to identify an extract, ``git`` (``common.git_state``: the whole-tree state, which inside a
``reproduce_all`` run reports a dirty tree whatever the code, because the driver writes its records into
data/sagmb/tables first) and ``code_state`` (``common.stage_code_state``: git head, dirty_code, code_sha256 and
run_id of the code the stage ran, inside a driver run the values of its timing row, outside one the tree state
at the start of the stage; ``run_state`` takes both once, before any source pass).  These top-level records
describe the latest run, which writes the parquet files and the meta; the code that wrote a count file is
``layers.<layer>.code_state`` (kept when a rerun reuses the file; ``resumed_code_states`` lists the runs that
wrote its rows before a resume), a recomputed library column's is ``layers.<layer>.library_recomputed.code_state``
and the QC cache's is ``qc_pass.code_state``.  An item written before these records existed has ``code_state``
None and ``previous_run``: the top-level git_head, git and code_state of the meta the first rerun found (the run
that wrote the item or reused it).  No git record enters the identity, the selection or a staleness check;
``cross_extract_dedup.json`` holds ``git`` and ``code_state`` as well.

Passes over the source: at most two per layer.  The cap ranks need each block's QC set, i.e. every cell's
decontX total over all genes, before any row can be kept or dropped.
* decontX pass 1 reads only ``data`` (and ``indptr``) of the row spans that hold candidate cells and keeps the
  per-cell totals and detected-gene counts (``_work/qc_decontx.h5``).  For the immune file ``data`` is 0.94 GB
  of the 3.6 GB compressed layer, so this pass costs about a quarter of a full one.
* Pass 2 per layer (decontX, raw) reads ``data`` and ``indices`` of the row spans that hold selected cells, in
  source order and blocks of about ``--target-nnz`` (1e7) source nnz, keeps the selected rows and the
  protein-coding columns (indices remapped), computes ``lib_<layer>_all`` and ``ngenes_<layer>`` over the full
  source row and ``lib_<layer>_nondom`` over the kept block, and appends to ``extracted.CSRWriter``.  After every
  block the writer is flushed and ``_work/checkpoint_<layer>.json`` records the source row reached and the writer
  state; ``--resume`` continues from it (source, selection, kept-gene and library-rule hashes checked, so a
  resumed layer never mixes two gene sets or two library rules).  decontX pass 2 re-derives the QC
  totals and must equal pass 1; the raw layer must be integer-valued and ``raw/var`` must equal ``var``.

Reruns: with an unchanged selection and source, a layer whose count file is complete (content hash, source
layer, gene count and kept genes as recorded: ``genes_sha256`` = ``extracted.genes_sha256`` of genes.parquet, for
a file that predates the attribute that of the previous genes.parquet) is not streamed again and its
``lib_<layer>_all`` / ``ngenes_<layer>`` are reused; its ``lib_<layer>_nondom`` is reused only while the layer's
recorded library-rule hash equals the current one, and is otherwise recomputed from the count file (no source
pass; the count file is unchanged).  A count file of another kept-gene set is removed and streamed again.  Each
complete layer records ``lib_nondom_check`` (cells with ``lib_<layer>_nondom == 0``, which shared.log_transform
cannot normalise; a nonzero count is printed as a warning, not raised).

Outcome blindness (plan section 4): nothing here combines two genes; outputs are per-cell library sizes and
detected-gene counts, per-gene annotations and design counts (``test_extract`` checks the sources and outputs).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .. import common
from . import extracted, inputs

TARGETS = ("immune", "lung", "kidney", "immune_subset_20000")
ANALYSIS = extracted.DATASETS                          # disjoint by the dedup rule
ALL = ("immune", "lung", "kidney")                     # what ``all`` runs
RULES = {                                              # dataset rule: dropped compartments, lineage dataset
    "immune": {"drop_compartments": (), "lineage_dataset": "immune"},
    "immune_subset_20000": {"drop_compartments": (), "lineage_dataset": "immune"},
    "lung": {"drop_compartments": ("Immune",), "lineage_dataset": "lung"},
    "kidney": {"drop_compartments": ("Immune",), "lineage_dataset": "kidney"},
}
OBS_COLUMNS = ["observation_joinid", "donor_id", "tissue_in_publication", "cell_type", "assay", "10X_run",
               "sample_id", "sex", "development_stage", "compartment", "manually_annotated", "free_annotation",
               "broad_cell_class", "_scvi_batch"]
# every shared key the stage reads or whose meaning its outputs embody (prespecified_used hashes them)
SHARED_KEYS = ("seed", "datasets", "dedup_rule", "assay_primary", "assay_sensitivity", "counts_log_scale",
               "counts_scale_L", "log_transform", "log_check_tolerance_p99", "size_factor_excluded_genes",
               "size_factor_sensitivity", "excluded_states", "state_definition", "state_map", "state_sensitivities",
               "block", "block_min_cells", "block_cap", "block_cap_sensitivity", "cell_qc", "extract_strata",
               "extract_cells", "extract_cells_by_dataset", "extract_layers", "gene_set", "dominant_gene_regex",
               "library_genes")
# the keys that define lib_<layer>_nondom and the gene classes (library_rule; a change recomputes the libraries)
LIBRARY_KEYS = ("library_genes", "dominant_gene_regex", "gene_set", "log_transform", "size_factor_excluded_genes",
                "extract_layers")
LEADLAG_KEYS = ("lineages",)
LIB_COLUMNS = {"decontx": ("lib_decontx_all", "lib_decontx_nondom", "ngenes_decontx"),
               "raw": ("lib_raw_all", "lib_raw_nondom", "ngenes_raw")}
# cell_type = the block's label (the source label, or the state under block_key 'state'); source_labels = the
# source cell_type labels of its candidate cells ('; '-joined)
BLOCK_COLUMNS = ["block_id", "donor_id", "tissue_in_publication", "cell_type", "stratum", "state", "lineage_state",
                 "n_candidates", "n_qc", "eligible", "n_extracted", "n_in_cap", "source_labels", "n_source_labels"]
BLOCK_KEYS = ("cell_type", "state")
_BLOCK_TEXT = re.compile(r"^donor_id x tissue_in_publication x (cell_type|state)\b")
_UNCAPPED_TEXT = re.compile(r"^every QC cell of the eligible blocks is extracted \(no cap\b")
CSR_HASH_TAG = b"sagmb.extract.csr.v1"
TARGET_NNZ = 10_000_000
MIN_FREE_GB = 20.0
VERIFY_N = 100
BUSY_EXIT = 75


class DedupError(RuntimeError):
    """An observation_joinid occurs twice in a dataset or in two extracted analysis datasets."""


class SourceError(RuntimeError):
    """The source file is unregistered, changed since registration or malformed."""


class IntegrityError(RuntimeError):
    """A recomputed quantity differs from the stored one (QC pass, verification sample, resume state)."""


def _hook(event: str, phase: str, n: int) -> None:
    """Test seam, called after each appended block (``appended``) and after each checkpoint (``checkpoint``)."""


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _sha_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def csr_content_sha256(h: h5py.Group, shape: tuple[int, int] | None = None, chunk: int = 1 << 24) -> str:
    """SHA-256 over the content of an extract CSR file (shape, indptr as int64, indices and data as int32).

    Independent of the HDF5 layout (chunking, free space left by resizes and truncations on resume), so it
    identifies the matrix where the file SHA-256 does not.
    """
    shape = tuple(int(x) for x in (shape if shape is not None else h.attrs["shape"]))
    s = hashlib.sha256(CSR_HASH_TAG)
    s.update(np.asarray(shape, dtype="<i8").tobytes())
    for name, dt_ in (("indptr", "<i8"), ("indices", "<i4"), ("data", "<i4")):
        ds = h[name]
        n = int(ds.shape[0])
        s.update(name.encode() + np.int64(n).astype("<i8").tobytes())
        for a in range(0, n, chunk):
            s.update(np.ascontiguousarray(ds[a:min(a + chunk, n)], dtype=dt_).tobytes())
    return s.hexdigest()


def content_sha256(path: Path) -> str:
    """``csr_content_sha256`` of a complete count file, recomputed from its datasets."""
    with h5py.File(path, "r") as h:
        return csr_content_sha256(h)


# ----------------------------------------------------------------------------
# Parameters (PRESPECIFIED)
# ----------------------------------------------------------------------------


def block_key(text: str) -> str:
    """The block label named by PRESPECIFIED ``shared.block``: ``cell_type`` (the source label) or ``state``.

    The text must start with ``donor_id x tissue_in_publication x cell_type`` or ``... x state``; anything may
    follow (a clarification), any other wording raises.
    """
    m = _BLOCK_TEXT.match(str(text).strip())
    if not m:
        raise ValueError(f"PRESPECIFIED shared.block = {text!r}: expected 'donor_id x tissue_in_publication x "
                         f"cell_type' or 'donor_id x tissue_in_publication x state' (optionally followed by a note)")
    return m.group(1)


def extraction_uncapped(dataset: str) -> bool:
    """Whether PRESPECIFIED ``shared.extract_cells_by_dataset`` extracts every QC cell of ``dataset``'s eligible
    blocks (no extraction cap); False for a dataset it does not name (the cap of ``shared.extract_cells``).

    A named dataset's text must start with ``every QC cell of the eligible blocks is extracted (no cap``; any
    other wording raises.
    """
    text = common.PRESPECIFIED["shared"].get("extract_cells_by_dataset", {}).get(dataset)
    if text is None:
        return False
    if not _UNCAPPED_TEXT.match(str(text).strip()):
        raise ValueError(f"PRESPECIFIED shared.extract_cells_by_dataset[{dataset!r}] = {text!r}: expected 'every QC "
                         f"cell of the eligible blocks is extracted (no cap ...' (optionally followed by a note)")
    return True


def params(dataset: str) -> dict:
    """The selection parameters of ``dataset``, all from PRESPECIFIED."""
    sh, ll = common.PRESPECIFIED["shared"], common.PRESPECIFIED["leadlag"]
    lin = RULES[dataset]["lineage_dataset"]
    return {"min_lib": int(sh["cell_qc"]["min_decontx_total"]), "min_genes": int(sh["cell_qc"]["min_detected_genes"]),
            "strata": {assay: s for s, assay in sh["extract_strata"].items()},
            "excluded_states": list(sh["excluded_states"]),
            "drop_compartments": list(RULES[dataset]["drop_compartments"]),
            "block_key": block_key(sh["block"]),
            "block_min_cells": int(sh["block_min_cells"]), "block_cap": int(sh["block_cap"]),
            "block_cap_sensitivity": int(sh["block_cap_sensitivity"]),
            "extract_uncapped": extraction_uncapped(dataset),
            "merge": dict(sh["state_map"]["merge"]), "generic_dropped": list(sh["state_map"]["generic_dropped"]),
            "lineage_states": sorted({s for v in ll["lineages"].values() if v["dataset"] == lin for s in v["states"]}),
            "layers": dict(sh["extract_layers"]),
            "log_check_tolerance_p99": float(sh["log_check_tolerance_p99"])}


def prespecified_used() -> dict:
    """The PRESPECIFIED keys this stage reads, as {"<section>.<key>": value}, and their canonical hash."""
    used = {f"shared.{k}": common.PRESPECIFIED["shared"][k] for k in SHARED_KEYS}
    used.update({f"leadlag.{k}": common.PRESPECIFIED["leadlag"][k] for k in LEADLAG_KEYS})
    return {"keys": used, "hash": hashlib.sha256(common.canonical_json(used).encode()).hexdigest()}


def library_rule() -> dict:
    """The PRESPECIFIED keys that define ``lib_<layer>_nondom`` and the gene classes (``LIBRARY_KEYS``) and their
    canonical hash; the library column of a layer is current only while its recorded hash equals this one."""
    used = {f"shared.{k}": common.PRESPECIFIED["shared"][k] for k in LIBRARY_KEYS}
    return {"keys": sorted(used), "sha256": hashlib.sha256(common.canonical_json(used).encode()).hexdigest()}


def state_of(cell_type, prm: dict):
    """The state of a cell type (PRESPECIFIED state_map): merged subtypes -> parent, generic labels -> None.

    Excluded states never reach this function (they are dropped before QC); ``test_extract`` checks that it
    agrees with ``states.state_of`` on every other label.
    """
    if cell_type is None or (isinstance(cell_type, float) and np.isnan(cell_type)):
        return None
    if cell_type in prm["generic_dropped"]:
        return None
    return prm["merge"].get(cell_type, cell_type)


def block_label(cell_type, prm: dict):
    """The label of a cell type's block: itself (block_key cell_type) or its state (a label without one keeps
    its own label)."""
    if prm.get("block_key", "cell_type") == "cell_type":
        return cell_type
    s = state_of(cell_type, prm)
    return cell_type if s is None else s


# ----------------------------------------------------------------------------
# Source file
# ----------------------------------------------------------------------------


def source_check(dataset: str, path: Path) -> dict:
    """Manifest SHA-256 of the source plus a size/mtime check (the file is not rehashed)."""
    path = Path(path)
    e = inputs.read_manifest().get("h5ad", {}).get(dataset)
    if not e or not e.get("exists"):
        raise SourceError(f"{dataset} is not registered in {common.INPUTS_MANIFEST}; run: python -m sagmb.data.inputs h5ad")
    st = path.stat()
    if st.st_size != e.get("bytes") or inputs._mtime(st) != e.get("mtime"):
        raise SourceError(f"{dataset}: {path} changed since registration (bytes {st.st_size} vs {e.get('bytes')}, "
                          f"mtime {inputs._mtime(st)} vs {e.get('mtime')}); re-register and rehash it")
    if not e.get("sha256"):
        raise SourceError(f"{dataset}: no recorded sha256; run: python -m sagmb.data.inputs h5ad --only {dataset} --hash")
    want = common.TS_DATASET_VERSIONS.get("immune" if dataset == "immune_subset_20000" else dataset)
    if want and e.get("dataset_version_id") and e["dataset_version_id"] != want:
        raise SourceError(f"{dataset}: dataset version {e['dataset_version_id']} != {want}")
    return {"path": str(path), "display_path": inputs._display_path(path), "bytes": st.st_size,
            "mtime": inputs._mtime(st), "sha256": e["sha256"], "dataset_version_id": e.get("dataset_version_id"),
            "check": "manifest sha256 with a size/mtime check (file not rehashed)"}


def _str_values(ds: h5py.Dataset) -> np.ndarray:
    if h5py.check_string_dtype(ds.dtype) is not None:
        return ds.asstr()[:].astype(object)
    v = ds[:]
    return np.array([x.decode() if isinstance(x, bytes) else x for x in v], dtype=object) if v.dtype.kind in "OS" else v


def read_column(g: h5py.Group, name: str) -> pd.Series:
    """One AnnData dataframe column: a categorical group (codes -1 = missing) or a plain dataset."""
    node = g[name]
    if isinstance(node, h5py.Group):
        cats = _str_values(node["categories"])
        codes = node["codes"][:].astype(np.int64)
        return pd.Series(pd.Categorical.from_codes(codes, categories=pd.Index(cats)), name=name)
    return pd.Series(_str_values(node), name=name)


def read_frame(g: h5py.Group, columns) -> pd.DataFrame:
    idx = g.attrs.get("_index", "_index")
    idx = idx.decode() if isinstance(idx, bytes) else str(idx)
    missing = [c for c in columns if c not in g]
    if missing:
        raise SourceError(f"{g.file.filename}:{g.name} lacks columns {missing}")
    df = pd.DataFrame({c: read_column(g, c) for c in columns})
    df.index = pd.Index(_str_values(g[idx]) if isinstance(g[idx], h5py.Dataset) else read_column(g, idx))
    return df


def _as_bool(s: pd.Series, name: str) -> np.ndarray:
    if s.dtype == bool:
        return s.to_numpy()
    v = s.astype(object).map(lambda x: {"True": True, "False": False, True: True, False: False}.get(x))
    if v.isna().any():
        raise SourceError(f"{name}: values other than True/False: {sorted(set(s.astype(str)) - {'True', 'False'})}")
    return v.to_numpy(dtype=bool)


def read_obs(f: h5py.File) -> pd.DataFrame:
    obs = read_frame(f["obs"], OBS_COLUMNS)
    obs["manually_annotated"] = _as_bool(obs["manually_annotated"], "manually_annotated")
    return obs.reset_index(drop=True)


def read_var(f: h5py.File) -> pd.DataFrame:
    cols = [c for c in ("ensembl_id", "feature_name", "feature_type") if c in f["var"]]
    var = read_frame(f["var"], cols)
    var.index = var.index.astype(str)
    if "raw" in f and "var" in f["raw"]:
        rv = _str_values(f["raw"]["var"]["_index"]).astype(str)
        if not np.array_equal(rv, var.index.to_numpy()):
            raise SourceError(f"{f.filename}: raw/var order differs from var; raw counts cannot be column-aligned")
    return var


# ----------------------------------------------------------------------------
# Genes
# ----------------------------------------------------------------------------


def gene_table(var: pd.DataFrame) -> dict:
    """genes.parquet rows, the source -> kept column map, the dominant-gene mask over all source genes, the
    library genes of PRESPECIFIED ``shared.library_genes`` (over the source genes and over the kept columns) and
    the IG_/TR_ biotype diagnostic.

    Dominant classes come from ``gene_class(feature_name)`` for every source gene; genes.parquet uses the same
    classes.  The library genes are the kept (protein-coding) genes with empty ``gene_class``, so
    ``lib_<layer>_nondom`` is a row sum of the count file over the genes.parquet rows with ``gene_class == ''``.
    """
    ens = pd.Index(var.index.astype(str)).str.split(".").str[0]
    # the var index is the CELLxGENE feature id; the consortium's ensembl_id column differs for a few genes
    # re-identified in later GENCODE releases, and HGNC / Lambert use either id, so lookups try both
    alt = var["ensembl_id"].astype(str).str.split(".").str[0].to_numpy() if "ensembl_id" in var else ens.to_numpy()
    fname = var["feature_name"].astype(str).to_numpy()
    ftype = var["feature_type"].astype(str).to_numpy()
    cls = np.array([extracted.gene_class(n) for n in fname], dtype=object)
    pc = ftype == "protein_coding"
    src_cols = np.flatnonzero(pc)
    colmap = np.full(len(var), -1, dtype=np.int64)
    colmap[src_cols] = np.arange(src_cols.size)
    hgnc, tfs = common.ensembl_to_symbol(), common.lambert_tfs()
    e_pc, a_pc, f_pc = ens.to_numpy()[src_cols], alt[src_cols], fname[src_cols]
    hg = [hgnc.get(e, hgnc.get(a)) for e, a in zip(e_pc, a_pc)]
    mapped = np.array([h is not None for h in hg])
    sym = np.array([h if h is not None else f for h, f in zip(hg, f_pc)], dtype=object)
    differs = np.flatnonzero(ens.to_numpy() != alt)
    # a symbol carried by several kept genes stays with the gene HGNC maps to it; the others get their Ensembl id
    up = pd.Series(sym).str.upper()
    dup = up.duplicated(keep=False).to_numpy()
    replaced = dup & ~mapped
    keepers = pd.Series(np.where(dup & mapped, up, None)).dropna()
    if keepers.duplicated().any():
        raise SourceError(f"HGNC maps one symbol to several kept genes: {sorted(set(keepers[keepers.duplicated()]))}")
    sym[replaced] = e_pc[replaced]
    genes = pd.DataFrame({"col": np.arange(src_cols.size, dtype=np.int64), "source_col": src_cols.astype(np.int64),
                          "ensembl_id": e_pc.astype(object), "symbol": sym.astype(object),
                          "feature_name": f_pc.astype(object), "gene_class": cls[src_cols].astype(object),
                          "is_tf": np.array([e in tfs or a in tfs for e, a in zip(e_pc, a_pc)], dtype=bool)})
    if genes["ensembl_id"].duplicated().any():
        raise SourceError("duplicated Ensembl ids among protein-coding genes")
    igtr = np.char.startswith(ftype.astype(str), "IG_") | np.char.startswith(ftype.astype(str), "TR_")
    uncaught = igtr & (cls != "ig")
    by_type = {}
    for t in sorted(set(ftype[igtr])):
        m = ftype == t
        by_type[t] = {"n": int(m.sum()), "caught_ig": int((m & (cls == "ig")).sum()),
                      "not_caught": int((m & (cls != "ig")).sum()),
                      "examples_not_caught": sorted(fname[m & (cls != "ig")].tolist())[:8]}
    sym_cls = np.array([extracted.gene_class(s) for s in sym], dtype=object)
    diag = {
        "n_source_genes": int(len(var)), "n_protein_coding": int(src_cols.size),
        "n_index_differs_from_ensembl_id_column": int(differs.size),
        "index_differs_from_ensembl_id_column": [
            {"index": str(ens[i]), "ensembl_id": str(alt[i]), "feature_name": str(fname[i]), "feature_type": str(ftype[i])}
            for i in differs[:20]],
        "n_symbol_hgnc": int(mapped.sum()), "n_symbol_feature_name": int((~mapped & ~replaced).sum()),
        "n_symbol_replaced_by_ensembl_id": int(replaced.sum()),
        "symbols_replaced": sorted(set(up[replaced].tolist())), "n_tf": int(genes["is_tf"].sum()),
        "dominant_classes_all_source_genes": {k: int((cls == k).sum()) for k in ("ig", "hb", "mt", "rp")},
        "dominant_classes_protein_coding": {k: int((cls[src_cols] == k).sum()) for k in ("ig", "hb", "mt", "rp")},
        "dominant_by_feature_type": {f"{k}:{t}": int(((cls == k) & (ftype == t)).sum())
                                     for k in ("ig", "hb", "mt", "rp") for t in sorted(set(ftype[cls == k]))},
        "n_class_symbol_differs_from_feature_name": int((sym_cls != cls[src_cols]).sum()),
        "class_symbol_differs": sorted(f"{f}->{s}" for f, s, a, b in zip(f_pc, sym, cls[src_cols], sym_cls) if a != b)[:20],
    }
    igdiag = {"note": "IG_/TR_ biotype genes the dominant_gene_regex does not class as 'ig' (diagnostic only; "
                      "they are not protein-coding, so they enter lib_*_all but not lib_*_nondom "
                      "(shared.library_genes))", "n_ig_tr_biotype": int(igtr.sum()),
              "n_not_caught": int(uncaught.sum()), "by_feature_type": by_type}
    library = pc & (cls == "")
    diag["n_library_genes"] = int(library.sum())
    return {"genes": genes, "colmap": colmap, "dominant": cls != "", "library": library,
            "library_kept": library[src_cols], "igtr_uncaught": uncaught, "diag": diag, "ig_tr": igdiag}


# ----------------------------------------------------------------------------
# Selection
# ----------------------------------------------------------------------------


def _by_stratum(mask: np.ndarray, stratum: np.ndarray) -> dict:
    out = {s: int((mask & (stratum == s)).sum()) for s in ("3p", "5p")}
    out["other"] = int((mask & (stratum == "")).sum())
    out["total"] = int(mask.sum())
    return out


def candidates(obs: pd.DataFrame, prm: dict) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """(stratum per cell, '' when the assay is not extracted; candidate mask; selection steps before QC)."""
    stratum = obs["assay"].astype(object).map(prm["strata"]).fillna("").to_numpy(dtype=object)
    assay_ok = stratum != ""
    comp_ok = ~obs["compartment"].astype(object).isin(prm["drop_compartments"]).to_numpy()
    state_ok = ~obs["cell_type"].astype(object).isin(prm["excluded_states"]).to_numpy()
    allm = np.ones(len(obs), dtype=bool)
    steps = [{"step": "source", **_by_stratum(allm, stratum)},
             {"step": "assay_extracted", **_by_stratum(assay_ok, stratum)},
             {"step": "compartment_rule", **_by_stratum(assay_ok & comp_ok, stratum)},
             {"step": "excluded_states_dropped", **_by_stratum(assay_ok & comp_ok & state_ok, stratum)}]
    return stratum, assay_ok & comp_ok & state_ok, steps


def _select_arrays(obs: pd.DataFrame, stratum: np.ndarray, cand: np.ndarray, lib: np.ndarray, ngenes: np.ndarray,
                   dataset: str, prm: dict) -> dict:
    """Per source cell: QC, block id, cap rank, block size and eligibility, lineage, extraction and cap masks.

    extracted (``take``) = extraction set and cap_rank < block_cap_sensitivity, or the whole extraction set when
    ``prm["extract_uncapped"]`` (``extraction_uncapped``); in_cap = extracted and cap_rank < block_cap.
    """
    n = len(obs)
    lib_ok, genes_ok = lib >= prm["min_lib"], ngenes >= prm["min_genes"]
    qc = cand & lib_ok & genes_ok
    ct = obs["cell_type"].astype(object).to_numpy()
    labs = pd.unique(ct)
    st_of = {c: state_of(c, prm) for c in labs}
    lab_of = {c: block_label(c, prm) for c in labs}
    lineage = np.array([st_of[c] in prm["lineage_states"] for c in ct], dtype=bool)
    state = np.array([st_of[c] for c in ct], dtype=object)
    bid = np.full(n, "", dtype=object)
    ci = np.flatnonzero(cand)
    donor, tissue = (obs[c].astype(object).to_numpy() for c in ("donor_id", "tissue_in_publication"))
    bid[ci] = [extracted.block_id(d, t, lab_of[c], s) for d, t, c, s in zip(donor[ci], tissue[ci], ct[ci], stratum[ci])]
    rank = np.full(n, -1, dtype=np.int64)
    qi = np.flatnonzero(qc)
    for b, pos in pd.Series(bid[qi]).groupby(bid[qi], sort=True).indices.items():
        rows = qi[pos]                                       # ascending source rows
        perm = common.rng(f"extract.cap.{dataset}.{b}").permutation(rows.size)
        r = np.empty(rows.size, dtype=np.int64)
        r[perm] = np.arange(rows.size)
        rank[rows] = r
    n_qc_b = pd.Series(qc[ci]).groupby(bid[ci]).sum()
    n_qc = pd.Series(n_qc_b).reindex(bid).fillna(0).to_numpy(dtype=np.int64)
    eligible = n_qc >= prm["block_min_cells"]
    in_set = qc & (eligible | lineage)
    take = in_set.copy() if prm.get("extract_uncapped", False) else in_set & (rank < prm["block_cap_sensitivity"])
    in_cap = take & (rank < prm["block_cap"])
    return {"qc": qc, "lib_ok": lib_ok, "genes_ok": genes_ok, "ci": ci, "cell_type": ct, "label": lab_of,
            "state": state, "lineage": lineage, "donor": donor, "tissue": tissue, "bid": bid, "rank": rank,
            "n_qc": n_qc, "eligible": eligible, "in_set": in_set, "take": take, "in_cap": in_cap}


def select(obs: pd.DataFrame, stratum: np.ndarray, cand: np.ndarray, lib: np.ndarray, ngenes: np.ndarray,
           dataset: str, prm: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Cells to extract (cells.parquet without the library columns), blocks.parquet and the selection counts."""
    return _select(obs, stratum, cand, lib, ngenes, dataset, prm)[:3]


def _select(obs, stratum, cand, lib, ngenes, dataset, prm):
    a = _select_arrays(obs, stratum, cand, lib, ngenes, dataset, prm)
    qc, lib_ok, genes_ok, ci, bid, rank = a["qc"], a["lib_ok"], a["genes_ok"], a["ci"], a["bid"], a["rank"]
    lineage, n_qc, eligible, in_set, take, in_cap = (a[k] for k in ("lineage", "n_qc", "eligible", "in_set", "take",
                                                                    "in_cap"))
    ct = a["cell_type"]
    cdf = pd.DataFrame({"block_id": bid[ci], "qc": qc[ci], "lineage": lineage[ci], "donor_id": a["donor"][ci],
                        "tissue_in_publication": a["tissue"][ci], "cell_type": [a["label"][c] for c in ct[ci]],
                        "source_label": ct[ci], "state": a["state"][ci], "stratum": stratum[ci]})
    g = cdf.groupby("block_id", sort=True)
    blocks = g.agg(n_candidates=("qc", "size"), n_qc=("qc", "sum"), lineage_state=("lineage", "first"),
                   donor_id=("donor_id", "first"), tissue_in_publication=("tissue_in_publication", "first"),
                   cell_type=("cell_type", "first"), stratum=("stratum", "first"),
                   n_source_labels=("source_label", "nunique"))
    blocks["source_labels"] = g["source_label"].agg(lambda s: "; ".join(sorted(set(map(str, s)))))
    blocks["eligible"] = blocks["n_qc"] >= prm["block_min_cells"]
    run = obs["10X_run"].astype(object).to_numpy()[ci]
    a["block_runs"] = (pd.DataFrame({"block_id": bid[ci], "10X_run": [("" if r is None or r != r else str(r))
                                                                         for r in run], "qc": qc[ci]})
                       .groupby(["block_id", "10X_run"], sort=True)["qc"].sum().astype(np.int64)
                       .rename("n_qc").reset_index())
    rows = np.flatnonzero(take)
    cells = obs.iloc[rows].reset_index(drop=True).copy()
    for c in OBS_COLUMNS:
        if c != "manually_annotated":
            cells[c] = cells[c].astype(object).where(cells[c].notna(), None)
    cells.insert(0, "source_row", rows.astype(np.int64))
    cells.insert(0, "row", np.arange(rows.size, dtype=np.int64))
    cells["stratum"] = stratum[rows]
    cells["block_id"] = bid[rows]
    cells["block_n_qc"] = n_qc[rows]
    cells["block_eligible"] = eligible[rows]
    cells["lineage_state"] = lineage[rows]
    cells["cap_rank"] = rank[rows]
    cells["in_cap"] = in_cap[rows]
    ext = pd.Series(take[ci]).groupby(bid[ci]).sum()
    cap = pd.Series(in_cap[ci]).groupby(bid[ci]).sum()
    blocks["n_extracted"] = ext.reindex(blocks.index).astype(np.int64)
    blocks["n_in_cap"] = cap.reindex(blocks.index).astype(np.int64)
    blocks = blocks.reset_index()
    blocks["state"] = blocks["cell_type"].map(lambda c: state_of(c, prm))
    blocks = blocks[BLOCK_COLUMNS]
    for c in ("n_candidates", "n_qc", "n_extracted", "n_in_cap", "n_source_labels"):
        blocks[c] = blocks[c].astype(np.int64)
    blocks["lineage_state"] = blocks["lineage_state"].astype(bool)
    has_qc = blocks["n_qc"] > 0
    uncapped = bool(prm.get("extract_uncapped", False))
    steps = [{"step": "qc_passed", **_by_stratum(qc, stratum)},
             {"step": "extraction_set", **_by_stratum(in_set, stratum)},
             {"step": "extracted", **_by_stratum(take, stratum)},
             {"step": "in_cap", **_by_stratum(in_cap, stratum)}]
    counts = {
        "steps": steps,
        "qc_failed": {"lib_only": _by_stratum(cand & ~lib_ok & genes_ok, stratum),
                      "genes_only": _by_stratum(cand & lib_ok & ~genes_ok, stratum),
                      "both": _by_stratum(cand & ~lib_ok & ~genes_ok, stratum)},
        "extraction_set_by_reason": {"eligible_block": _by_stratum(qc & eligible, stratum),
                                     "lineage_state_only": _by_stratum(qc & ~eligible & lineage, stratum)},
        "blocks": {s: {"with_qc_cells": int((has_qc & (blocks["stratum"] == s)).sum()),
                       "eligible": int((blocks["eligible"] & (blocks["stratum"] == s)).sum()),
                       "lineage": int((has_qc & blocks["lineage_state"] & (blocks["stratum"] == s)).sum()),
                       "lineage_ineligible": int((has_qc & blocks["lineage_state"] & ~blocks["eligible"]
                                                  & (blocks["stratum"] == s)).sum()),
                       "capped_at_sensitivity": 0 if uncapped else
                       int(((blocks["n_qc"] > prm["block_cap_sensitivity"])
                            & (blocks["eligible"] | blocks["lineage_state"]) & (blocks["stratum"] == s)).sum())}
                   for s in ("3p", "5p")},
        "block_key": prm.get("block_key", "cell_type"),
        "extraction_cap": None if uncapped else int(prm["block_cap_sensitivity"]),
        "extraction_rule": ("shared.extract_cells_by_dataset: every QC cell of the extraction set, no cap"
                            if uncapped else "shared.extract_cells: cap_rank < block_cap_sensitivity"),
        "selection_sha256": _sha_array(rows.astype("<i8")),
        "n_cells": int(rows.size), "n_in_cap": int(in_cap.sum()),
    }
    return cells, blocks, counts, a


# ----------------------------------------------------------------------------
# Design counts for gate G1 (cells, blocks, labels only)
# ----------------------------------------------------------------------------


def _units(a: dict, stratum: np.ndarray) -> np.ndarray:
    """donor|tissue|state|stratum of every candidate with a state ('' elsewhere)."""
    u = np.full(len(stratum), "", dtype=object)
    m = np.zeros(len(stratum), dtype=bool)
    m[a["ci"]] = True
    m &= np.array([s is not None for s in a["state"]], dtype=bool)
    i = np.flatnonzero(m)
    u[i] = [extracted.block_id(d, t, s, x) for d, t, s, x in zip(a["donor"][i], a["tissue"][i], a["state"][i],
                                                                 stratum[i])]
    return u


def _key_summary(a: dict, stratum: np.ndarray, unit: np.ndarray, prm: dict) -> dict:
    out = {}
    for s in ("3p", "5p"):
        m = stratum == s
        has_u = unit != ""
        t = a["take"] & m & has_u
        g = pd.DataFrame({"unit": unit[t], "bid": a["bid"][t], "cap": a["in_cap"][t]}).groupby("unit").agg(
            n_blocks=("bid", "nunique"), n_in_cap=("cap", "sum"))
        multi = g[g["n_blocks"] > 1]
        q = a["qc"] & m & has_u
        unit_nqc = pd.Series(unit[q]).value_counts()
        pooled_ok = pd.Series(unit).map(unit_nqc).fillna(0).to_numpy() >= prm["block_min_cells"]
        drop = q & ~a["in_set"] & pooled_ok
        out[s] = {"blocks_with_qc_cells": int(pd.unique(a["bid"][a["qc"] & m]).size),
                  "eligible_blocks": int(pd.unique(a["bid"][a["qc"] & m & a["eligible"]]).size),
                  "extraction_set": int((a["in_set"] & m).sum()), "extracted": int((a["take"] & m).sum()),
                  "in_cap": int((a["in_cap"] & m).sum()),
                  "state_units_extracted": int(len(g)),
                  "state_units_with_several_blocks": int(len(multi)),
                  "in_cap_cells_in_those_units": int(multi["n_in_cap"].sum()),
                  "state_units_in_cap_above_block_cap": int((g["n_in_cap"] > prm["block_cap"]).sum()),
                  "in_cap_cells_above_block_cap": int((g["n_in_cap"] - prm["block_cap"]).clip(lower=0).sum()),
                  "qc_cells_dropped_in_eligible_state_units": int(drop.sum()),
                  "blocks_of_those_cells": int(pd.unique(a["bid"][drop]).size)}
    return out


def block_key_comparison(obs: pd.DataFrame, stratum: np.ndarray, cand: np.ndarray, lib: np.ndarray,
                         ngenes: np.ndarray, dataset: str, prm: dict, active: dict) -> dict:
    """Design counts of the selection under both block keys (the author's G1 decision on PRESPECIFIED block).

    A state unit is donor x tissue x state x stratum.  Under ``cell_type`` a unit can hold several extracted
    blocks (a parent label and a merged subtype), each with its own cap, and the QC cells of a merged label whose
    own block is below block_min_cells are dropped although the pooled unit is eligible; under ``state`` neither
    occurs.  Cells, blocks and labels only.
    """
    arrs = {prm["block_key"]: active}
    for k in BLOCK_KEYS:
        if k not in arrs:
            arrs[k] = _select_arrays(obs, stratum, cand, lib, ngenes, dataset, {**prm, "block_key": k})
    unit = _units(active, stratum)
    out = {"active": prm["block_key"], "prespecified_block": common.PRESPECIFIED["shared"]["block"],
           "unit": "donor_id x tissue_in_publication x state x stratum",
           "by_key": {k: _key_summary(arrs[k], stratum, unit, prm) for k in BLOCK_KEYS}}
    A, B = arrs["cell_type"], arrs["state"]
    out["differences"] = {s: {"extracted_cell_type_only": int((A["take"] & ~B["take"] & (stratum == s)).sum()),
                              "extracted_state_only": int((B["take"] & ~A["take"] & (stratum == s)).sum()),
                              "in_cap_cell_type_only": int((A["in_cap"] & ~B["in_cap"] & (stratum == s)).sum()),
                              "in_cap_state_only": int((B["in_cap"] & ~A["in_cap"] & (stratum == s)).sum())}
                          for s in ("3p", "5p")}
    return out


def broad_class_coverage(obs: pd.DataFrame, stratum: np.ndarray, a: dict, prm: dict) -> dict:
    """How far the extraction covers the broad_cell_class (coarser) state sensitivity.

    A broad block is donor x tissue x broad_cell_class x stratum of the QC cells; it is eligible with >=
    block_min_cells QC cells.  Its cells outside the extraction set belong to blocks below block_min_cells that are
    not lineage blocks; the sensitivity pools the extracted blocks of each broad block (decision row
    extract_broad_class_sensitivity), and these counts show what that leaves out.
    """
    bc = obs["broad_cell_class"].astype(object).to_numpy()
    out = {"rule": "pool the extracted blocks within donor x tissue x broad_cell_class x stratum",
           "block_min_cells": prm["block_min_cells"]}
    for s in ("3p", "5p"):
        q = a["qc"] & (stratum == s)
        i = np.flatnonzero(q)
        key = pd.Series([f"{d}|{t}|{b}" for d, t, b in zip(a["donor"][i], a["tissue"][i], bc[i])], index=i)
        n = key.map(key.value_counts())
        el = (n >= prm["block_min_cells"]).to_numpy()
        ie = i[el]
        miss = ie[~a["in_set"][ie]]
        out[s] = {"broad_blocks_eligible": int(key[el].nunique()), "qc_cells_in_eligible_broad_blocks": int(ie.size),
                  "of_which_extracted": int(a["take"][ie].sum()),
                  "of_which_in_extraction_set_beyond_cap": int((a["in_set"][ie] & ~a["take"][ie]).sum()),
                  "of_which_not_in_extraction_set": int(miss.size),
                  "broad_blocks_with_cells_left_out": int(key.loc[miss].nunique()) if miss.size else 0,
                  "blocks_left_out": int(pd.unique(a["bid"][miss]).size)}
    return out


def design_for_g1(obs, stratum, cand, lib, ngenes, dataset, prm, active) -> dict:
    return {"block_key_comparison": block_key_comparison(obs, stratum, cand, lib, ngenes, dataset, prm, active),
            "broad_class_coverage": broad_class_coverage(obs, stratum, active, prm)}


# ----------------------------------------------------------------------------
# Dedup
# ----------------------------------------------------------------------------


def dedup_targets(dataset: str) -> tuple[str, ...]:
    if dataset in ANALYSIS:
        return tuple(d for d in ANALYSIS if d != dataset)
    return tuple(d for d in ANALYSIS if d != "immune")          # the subset is a strict subset of immune


_CANDIDATE_CACHE: dict = {}


def source_candidates(dataset: str, path: Path | None = None) -> np.ndarray | None:
    """observation_joinid of the candidate cells of a source file (obs only; None when the file is absent).

    Cached per process by path, size and mtime, so ``all`` reads each obs at most once more.
    """
    path = Path(path) if path is not None else Path(common.TS_H5AD.get(dataset, ""))
    if not str(path) or not path.is_file():
        return None
    st = path.stat()
    k = (dataset, str(path), st.st_size, st.st_mtime_ns)
    if k not in _CANDIDATE_CACHE:
        with h5py.File(path, "r") as f:
            obs = read_frame(f["obs"], ["observation_joinid", "assay", "compartment", "cell_type"])
        obs = obs.reset_index(drop=True)
        _, cand, _ = candidates(obs, params(dataset))
        _CANDIDATE_CACHE[k] = obs["observation_joinid"].astype(str).to_numpy()[cand]
    return _CANDIDATE_CACHE[k]


def check_dedup(dataset: str, joinids, root: Path, sources: bool = False) -> dict:
    """Assert the joinids are unique and disjoint from the cells.parquet of the other extracted analysis datasets
    present and, with ``sources``, from the candidate cells of their source files (obs only)."""
    ids = pd.Index(pd.Series(joinids, dtype=object).astype(str))
    if ids.has_duplicates:
        d = ids[ids.duplicated()].unique()[:5].tolist()
        raise DedupError(f"{dataset}: {int(ids.duplicated().sum())} duplicated observation_joinid, e.g. {d}")
    arr = ids.to_numpy(dtype=str)
    checked, absent, src_checked, src_absent = {}, [], {}, []
    for o in dedup_targets(dataset):
        if sources:
            other = source_candidates(o)
            if other is None:
                src_absent.append(o)
            else:
                both = np.intersect1d(arr, other)
                if both.size:
                    raise DedupError(f"{dataset} and {o}: {both.size} candidate cells share observation_joinid in "
                                     f"the source files (dedup rule), e.g. {both[:5].tolist()}")
                src_checked[o] = int(other.size)
        p = extracted.paths(o, Path(root) / o)["cells"]
        if not p.exists():
            absent.append(o)
            continue
        other = pd.read_parquet(p, columns=["observation_joinid"])["observation_joinid"].astype(str)
        both = np.intersect1d(arr, other.to_numpy(dtype=str))
        if both.size:
            raise DedupError(f"{dataset} and {o} share {both.size} observation_joinid (dedup rule), e.g. "
                             f"{both[:5].tolist()}")
        checked[o] = int(other.size)
    out = {"rule": common.PRESPECIFIED["shared"]["dedup_rule"], "n": int(ids.size), "unique": True,
           "checked_against": checked, "not_present": absent, "overlap": 0}
    if sources:
        out.update({"sources_checked_against": src_checked, "sources_not_present": src_absent})
    return out


def run_state() -> dict:
    """The git records of a stage run, taken once at its start, before any source pass or write: ``git_head``,
    ``git`` (``common.git_state``: the whole tree) and ``code_state`` (``common.stage_code_state``: the code the
    stage runs; inside a ``reproduce_all`` run the driver's values at the start of the stage run, outside it the
    tree state at the start of the stage).  ``main`` takes it once for every dataset and the cross-extract record."""
    git = common.git_state()
    return {"git_head": git["git_head"], "git": git, "code_state": common.stage_code_state()}


def _code_states(prev: dict | None, code_state) -> list:
    """The code states of the runs that wrote a pass's rows: those its checkpoint lists (the interrupted runs it
    continues) and this run's, each once."""
    out = list(prev.get("code_states") or []) if prev else []
    return out if code_state in out else out + [code_state]


def _unattributed(prev_rec: dict | None, prev_run: dict) -> dict:
    """The code fields of an item reused from a run that recorded no code state for it: ``code_state`` None and
    ``previous_run``, the top-level git_head, git and code_state of the meta that run left (the run that wrote
    the item, or one that reused it), or the ``previous_run`` an earlier rerun carried; None when the previous
    meta did not hold the item."""
    if prev_rec is None:
        return {"code_state": None, "previous_run": None}
    return {"code_state": None, "previous_run": prev_rec.get("previous_run", prev_run)}


CROSS_DEDUP_FILE = "cross_extract_dedup.json"


def cross_extract_dedup(root: Path | None = None, datasets=ALL, state: dict | None = None) -> dict:
    """Pipeline-level dedup record after the extracts exist: observation_joinid intersections of every pair of
    the extracts' cells.parquet, written to ``<root>/cross_extract_dedup.json`` (run-specific: it holds the date,
    the whole-tree git state ``git`` and the stage code state ``code_state`` of ``state``, ``run_state()`` taken
    by ``main`` before the first dataset or else here; outside the committed tables).  The per-dataset records
    only check against the extracts present when that dataset ran, so the first one (immune in ``all``) shows
    ``checked_against`` {}; this record covers every pair.  An overlap raises ``DedupError`` after the record is
    written."""
    state = state or run_state()
    root = Path(root) if root is not None else common.OUT_EXT / "extract"
    ids, absent = {}, []
    for d in datasets:
        p = extracted.paths(d, root / d)["cells"]
        if p.exists():
            ids[d] = pd.read_parquet(p, columns=["observation_joinid"])["observation_joinid"].astype(str).to_numpy()
        else:
            absent.append(d)
    names = list(ids)
    pairs = {f"{a}|{b}": int(np.intersect1d(ids[a], ids[b]).size) for i, a in enumerate(names) for b in names[i + 1:]}
    dup = {d: int(pd.Index(v).duplicated().sum()) for d, v in ids.items()}
    out = {"rule": common.PRESPECIFIED["shared"]["dedup_rule"], "level": "extracted cells, after every extract",
           "n_cells": {d: int(v.size) for d, v in ids.items()}, "duplicated_within": dup, "intersections": pairs,
           "not_present": absent, "ok": not any(pairs.values()) and not any(dup.values()), "created": _now(),
           "git": state["git"], "code_state": state["code_state"]}
    common.ensure_dir(root)
    common.write_json(out, root / CROSS_DEDUP_FILE)
    if not out["ok"]:
        raise DedupError(f"extracts share or repeat observation_joinid: {pairs} {dup}")
    return out


# ----------------------------------------------------------------------------
# Streaming helpers
# ----------------------------------------------------------------------------


def row_blocks(indptr: np.ndarray, start: int, target_nnz: int) -> list[tuple[int, int]]:
    """Consecutive source-row ranges [a, b) from ``start`` holding about ``target_nnz`` nnz each (>= 1 row)."""
    n = len(indptr) - 1
    if start >= n:
        return []
    t = np.arange(int(indptr[start]) + target_nnz, int(indptr[-1]) + target_nnz, target_nnz, dtype=np.int64)
    cuts = np.unique(np.clip(np.searchsorted(indptr, t, side="left"), start + 1, n))
    edges = np.r_[start, cuts]
    if edges[-1] != n:
        edges = np.r_[edges, n]
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


def _span(mask: np.ndarray, a: int, b: int) -> tuple[int, int] | None:
    """The smallest [a', b') inside [a, b) that holds every True row of ``mask``."""
    r = np.flatnonzero(mask[a:b])
    return None if r.size == 0 else (a + int(r[0]), a + int(r[-1]) + 1)


def _row_sums(values: np.ndarray, lip: np.ndarray) -> np.ndarray:
    cs = np.zeros(values.size + 1, dtype=np.int64)
    np.cumsum(values, dtype=np.int64, out=cs[1:])
    return cs[lip[1:]] - cs[lip[:-1]]


def _read_span(src: h5py.Group, indptr: np.ndarray, a: int, b: int, with_indices: bool, layer: str):
    lo, hi = int(indptr[a]), int(indptr[b])
    d = src["data"][lo:hi]
    if d.dtype.kind == "f":
        if not np.all(np.isfinite(d)) or not np.array_equal(d, np.round(d)):
            bad = int((~np.isfinite(d) | (d != np.round(d))).sum())
            raise IntegrityError(f"{layer}: {bad} non-integer values in source rows [{a}, {b})")
    d = d.astype(np.int64)
    if d.size and d.min() < 0:
        raise IntegrityError(f"{layer}: negative counts in source rows [{a}, {b})")
    ind = src["indices"][lo:hi].astype(np.int64) if with_indices else None
    return d, ind, indptr[a:b + 1] - lo


def _layer_info(src: h5py.Group) -> dict:
    out = {}
    for k in ("data", "indices"):
        ds = src[k]
        out[k] = {"dtype": str(ds.dtype), "nnz": int(ds.shape[0]), "chunks": ds.chunks, "compression": ds.compression,
                  "stored_bytes": int(ds.id.get_storage_size())}
    return out


def _throughput(nnz: int, wall: float, info: dict, keys=("data", "indices")) -> dict:
    total = info["data"]["nnz"]
    uncompressed = sum(nnz * np.dtype(info[k]["dtype"]).itemsize for k in keys)
    stored = sum(info[k]["stored_bytes"] * nnz / max(total, 1) for k in keys)
    w = max(wall, 1e-9)
    return {"wall_s": round(wall, 2), "source_nnz_read": int(nnz), "fraction_of_layer": round(nnz / max(total, 1), 4),
            "mb_read_uncompressed": round(uncompressed / 1e6, 1), "mb_read_stored_est": round(stored / 1e6, 1),
            "mb_per_s_uncompressed": round(uncompressed / 1e6 / w, 1), "mb_per_s_stored_est": round(stored / 1e6 / w, 1)}


def _layer_group(f: h5py.File, layer: str, prm: dict, n_obs: int, n_var: int) -> h5py.Group:
    key = prm["layers"][layer]
    if key not in f:
        raise SourceError(f"{f.filename}: no {key}")
    g = f[key]
    shape = tuple(int(x) for x in g.attrs.get("shape", (0, 0)))
    if shape != (n_obs, n_var):
        raise SourceError(f"{f.filename}:{key} has shape {shape}, expected {(n_obs, n_var)}")
    return g


# ----------------------------------------------------------------------------
# decontX pass 1: QC totals
# ----------------------------------------------------------------------------


def qc_pass(f: h5py.File, cand: np.ndarray, work: Path, source_sha: str, prm: dict, n_var: int,
            target_nnz: int = TARGET_NNZ, resume: bool = False, force: bool = False,
            code_state: dict | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """decontX total and detected genes (count > 0) over all genes for every candidate cell (-1 elsewhere).

    Reads ``data`` only, of the row spans that hold candidates; cached in ``_work/qc_decontx.h5`` (reused while
    the source and the candidate set are unchanged) and checkpointed in ``_work/checkpoint_qc.json``.  The cached
    info holds ``code_state``, the code of the run that completed the pass, and after a resume
    ``resumed_code_states``, those of the runs that wrote the rows before it (None for a checkpoint that predates
    the record); a reused cache keeps them.
    """
    n = cand.size
    path, ck = work / "qc_decontx.h5", work / "checkpoint_qc.json"
    cand_sha = _sha_array(np.packbits(cand))
    ident = {"source_sha256": source_sha, "candidates_sha256": cand_sha, "n_obs": n}
    if path.exists() and not force:
        with h5py.File(path, "r") as h:
            if bool(h.attrs.get("complete", False)) and all(h.attrs.get(k) == v for k, v in ident.items()):
                return h["lib"][:], h["ngenes"][:], json.loads(h.attrs["info"])
    common.ensure_dir(work)
    src = _layer_group(f, "decontx", prm, n, n_var)
    indptr = src["indptr"][:].astype(np.int64)
    start, prev = 0, None
    if resume and ck.exists() and path.exists() and not force:
        prev = json.loads(ck.read_text())
        if {k: prev.get(k) for k in ident} != ident:
            raise IntegrityError(f"{ck}: checkpoint is for another source or candidate set; rerun without --resume")
        start = int(prev["source_row"])
        h = h5py.File(path, "r+")
        if any(h.attrs.get(k) != v for k, v in ident.items()):
            h.close()
            raise IntegrityError(f"{path}: QC cache does not match its checkpoint; rerun without --resume")
    else:
        h = h5py.File(path, "w")
        h.create_dataset("lib", data=np.full(n, -1, dtype=np.int64))
        h.create_dataset("ngenes", data=np.full(n, -1, dtype=np.int64))
        for k, v in ident.items():
            h.attrs[k] = v
        h.attrs["complete"] = False
    t0, nnz, k = time.time(), int(prev["nnz_read"]) if prev else 0, 0
    wall0 = float(prev["wall_s"]) if prev else 0.0
    cs = _code_states(prev, code_state)
    try:
        for a0, b0 in row_blocks(indptr, start, target_nnz):
            sp_ = _span(cand, a0, b0)
            if sp_ is not None:
                a, b = sp_
                d, _, lip = _read_span(src, indptr, a, b, False, "decontx")
                lib = _row_sums(d, lip)
                ng = _row_sums(d > 0, lip)
                m = ~cand[a:b]
                lib[m], ng[m] = -1, -1
                h["lib"][a:b], h["ngenes"][a:b] = lib, ng
                nnz += d.size
            h.flush()
            k += 1
            common.write_json({**ident, "source_row": b0, "nnz_read": nnz, "code_states": cs,
                               "wall_s": wall0 + time.time() - t0, "updated": _now()}, ck)
            _hook("checkpoint", "qc", k)
        info = {"pass": "decontX data only (QC totals)", "resumed_from_row": start, "code_state": code_state,
                **_throughput(nnz, wall0 + time.time() - t0, _layer_info(src), keys=("data",))}
        if prev is not None:
            info["resumed_code_states"] = prev.get("code_states")
        lib, ng = h["lib"][:], h["ngenes"][:]
        info["content_sha256"] = hashlib.sha256(lib.astype("<i8").tobytes() + ng.astype("<i8").tobytes()).hexdigest()
        h.attrs["info"] = json.dumps(info)
        h.attrs["content_sha256"] = info["content_sha256"]
        h.attrs["complete"] = True
    finally:
        h.close()
    ck.unlink(missing_ok=True)
    return lib, ng, info


def qc_approx(f: h5py.File, cand: np.ndarray, prm: dict, n_var: int) -> tuple[np.ndarray, np.ndarray]:
    """Dry run without the data pass: detected genes from indptr (stored entries; the source has no explicit
    zeros), and the library criterion not applied (lib set to +inf)."""
    src = _layer_group(f, "decontx", prm, cand.size, n_var)
    ng = np.diff(src["indptr"][:].astype(np.int64))
    return np.where(cand, np.iinfo(np.int64).max, -1), np.where(cand, ng, -1)


# ----------------------------------------------------------------------------
# Pass 2: one layer
# ----------------------------------------------------------------------------


def stream_layer(f: h5py.File, layer: str, cells: pd.DataFrame, gt: dict, out: Path, work: Path, ident: dict,
                 prm: dict, target_nnz: int = TARGET_NNZ, resume: bool = False,
                 qc_lib: np.ndarray | None = None, qc_ngenes: np.ndarray | None = None,
                 code_state: dict | None = None) -> dict:
    """Write the selected rows x protein-coding genes of one source layer and their per-cell libraries.

    ``lib_all``, ``ngenes`` (and the IG_/TR_ diagnostic) are sums over the full source row; ``lib_nondom`` is the
    row sum of the kept block over the library genes (``gt["library_kept"]``), i.e. exactly what
    ``extracted.library_from_counts`` recomputes from the written file.  ``ident`` (dataset, source, selection,
    kept genes ``genes_sha256``, library rule ``library_rule_sha256``, n_obs, n_selected) is stored in every
    checkpoint, and ``resume`` continues only from a checkpoint with the same ident and layer, so a resumed file
    never mixes rows of two gene sets or ``lib_nondom`` values of two library rules.  The info holds
    ``code_state``, the code of the run that completed the file, and after a resume ``resumed_code_states``, those
    of the runs that wrote the rows before it (the checkpoints list them outside ``ident``, since other code may
    resume a layer; None for a checkpoint that predates the list).
    """
    n_obs, n_var = int(ident["n_obs"]), len(gt["colmap"])
    src = _layer_group(f, layer, prm, n_obs, n_var)
    indptr = src["indptr"][:].astype(np.int64)
    rows = cells["source_row"].to_numpy(dtype=np.int64)
    sel = np.zeros(n_obs, dtype=bool)
    sel[rows] = True
    colmap, lib_kept, igtr = gt["colmap"], gt["library_kept"], gt["igtr_uncaught"]
    keep_col = colmap >= 0
    p = int(keep_col.sum())
    ck, lp = work / f"checkpoint_{layer}.json", work / f"libs_{layer}.h5"
    ident = {**ident, "layer": layer}
    start, k, prev = 0, 0, None
    if resume and ck.exists() and out.exists() and lp.exists():
        prev = json.loads(ck.read_text())
        if {kk: prev.get(kk) for kk in ident} != ident:
            raise IntegrityError(f"{ck}: checkpoint is for another source, selection, gene set, library rule or "
                                 f"layer; rerun without --resume")
        w = extracted.CSRWriter(out, p, layer, resume=prev["writer"])
        lh = h5py.File(lp, "r+")
        start, k = int(prev["source_row"]), int(prev["out_rows"])
        if k != w.rows:
            raise IntegrityError(f"{ck}: out_rows {k} != writer rows {w.rows}")
    else:
        common.ensure_dir(work)
        w = extracted.CSRWriter(out, p, layer)
        lh = h5py.File(lp, "w")
        for name in ("lib_all", "lib_nondom", "ngenes", "igtr_uncaught"):
            lh.create_dataset(name, data=np.full(rows.size, -1, dtype=np.int64))
    t0 = time.time()
    nnz = int(prev["nnz_read"]) if prev else 0
    wall0 = float(prev["wall_s"]) if prev else 0.0
    cs = _code_states(prev, code_state)
    nb = 0
    try:
        for a0, b0 in row_blocks(indptr, start, target_nnz):
            spn = _span(sel, a0, b0)
            if spn is not None:
                a, b = spn
                d, ind, lip = _read_span(src, indptr, a, b, True, layer)
                nnz += d.size
                selm = sel[a:b]
                stats = {"lib_all": _row_sums(d, lip), "ngenes": _row_sums(d > 0, lip),
                         "igtr_uncaught": _row_sums(np.where(igtr[ind], d, 0), lip)}
                keep_el = np.repeat(selm, np.diff(lip)) & keep_col[ind]
                kept = _row_sums(keep_el, lip)[selm]
                ip = np.zeros(kept.size + 1, dtype=np.int64)
                np.cumsum(kept, out=ip[1:])
                kd, kc = d[keep_el], colmap[ind[keep_el]]
                block = sp.csr_matrix((kd.astype(np.int32), kc.astype(np.int32), ip), shape=(kept.size, p))
                m = kept.size
                lib_nd = _row_sums(np.where(lib_kept[kc], kd, 0), ip)
                if layer == "decontx" and qc_lib is not None:
                    r = np.flatnonzero(selm) + a
                    if not (np.array_equal(stats["lib_all"][selm], qc_lib[r])
                            and np.array_equal(stats["ngenes"][selm], qc_ngenes[r])):
                        raise IntegrityError(f"decontx rows [{a}, {b}): totals differ from the QC pass")
                w.append(block)
                for name, v in stats.items():
                    lh[name][k:k + m] = v[selm]
                lh["lib_nondom"][k:k + m] = lib_nd
                k += m
                _hook("appended", layer, nb + 1)
            w.flush()
            lh.flush()
            nb += 1
            common.write_json({**ident, "source_row": b0, "out_rows": k, "writer": w.state(), "nnz_read": nnz,
                               "code_states": cs, "wall_s": wall0 + time.time() - t0, "updated": _now()}, ck)
            _hook("checkpoint", layer, nb)
        if k != rows.size:
            raise IntegrityError(f"{layer}: wrote {k} rows, expected {rows.size}")
        libs = {name: lh[name][:] for name in ("lib_all", "lib_nondom", "ngenes", "igtr_uncaught")}
        w.flush()
        th = time.time()
        csha = csr_content_sha256(w.h, (w.rows, w.n_cols))
        hash_s = time.time() - th
        w.close({"source_sha256": ident["source_sha256"], "selection_sha256": ident["selection_sha256"],
                 "source_layer": prm["layers"][layer], "dataset": ident["dataset"], "content_sha256": csha,
                 "genes_sha256": ident["genes_sha256"]})
    finally:
        if w.h.id.valid:
            w.h.close()
        lh.close()
    wall = wall0 + time.time() - t0 - hash_s
    info = {"source_layer": prm["layers"][layer], "genes_sha256": ident["genes_sha256"], "resumed_from_row": start,
            "code_state": code_state, "n_rows": int(k), "n_cols": p,
            "nnz_written": int(w.nnz), "content_sha256": csha, "content_hash_s": round(hash_s, 2),
            **_throughput(nnz, wall, _layer_info(src))}
    if prev is not None:
        info["resumed_code_states"] = prev.get("code_states")
    tot = libs["lib_all"].sum()
    frac = libs["igtr_uncaught"] / np.maximum(libs["lib_all"], 1)
    info["ig_tr_not_caught_counts"] = {"fraction_of_all_counts": float(libs["igtr_uncaught"].sum() / max(tot, 1)),
                                       "per_cell_fraction_median": float(np.median(frac)) if frac.size else None,
                                       "per_cell_fraction_p99": float(np.quantile(frac, 0.99)) if frac.size else None}
    if layer == "decontx" and qc_lib is not None:
        info["integrity"] = "lib_decontx_all and ngenes_decontx equal the QC pass for every row"
    if layer == "raw":
        info["integrity"] = "every value read is integer-valued; raw/var order equals var"
    ck.unlink(missing_ok=True)
    lp.unlink(missing_ok=True)
    return {"libs": libs, "info": info}


# ----------------------------------------------------------------------------
# Outputs
# ----------------------------------------------------------------------------


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    common.ensure_dir(Path(path).parent)
    tmp = Path(str(path) + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _cells_frame(cells: pd.DataFrame, libs: dict) -> pd.DataFrame:
    out = cells.copy()
    for layer, cols in LIB_COLUMNS.items():
        for c in cols:
            v = libs.get(c)
            out[c] = pd.array(v, dtype="Int64") if v is not None else pd.array([pd.NA] * len(out), dtype="Int64")
    if all(out[c].notna().all() for cols in LIB_COLUMNS.values() for c in cols):
        for cols in LIB_COLUMNS.values():
            for c in cols:
                out[c] = out[c].astype(np.int64)
    return out[extracted.CELL_COLUMNS]


IDENTITY_NOTE = ("sha256 = SHA-256 of the file bytes; for the .h5 files the identity is content_sha256 (counts: "
                 "shape, indptr, indices, data; QC cache: lib, ngenes), because their bytes depend on --target-nnz "
                 "and on the resume history; the extract as a whole is identified by the key identity of this "
                 "file, not by this file's SHA-256 (it holds timestamps)")


def _output_hashes(P: dict) -> dict:
    files = [P["cells"], P["genes"], P["dir"] / "blocks.parquet", P["dir"] / "block_runs.parquet", P["decontx"],
             P["raw"], P["dir"] / "_work" / "qc_decontx.h5"]
    out = {}
    for p in files:
        if not p.exists():
            continue
        e = {"sha256": common.sha256_file(p), "bytes": p.stat().st_size}
        if p.suffix == ".h5":
            with h5py.File(p, "r") as h:
                c = h.attrs.get("content_sha256")
            if c is not None:
                e.update({"content_sha256": str(c), "identity": "content_sha256"})
        out[str(p.relative_to(P["dir"]))] = e
    return out


def frame_content_sha256(df: pd.DataFrame) -> str:
    """SHA-256 over the column names and values of a table (int64 for integer and boolean columns without NA,
    else the values as strings with None for missing); independent of the parquet bytes."""
    s = hashlib.sha256(b"sagmb.extract.frame.v1")
    for c in df.columns:
        v = df[c]
        s.update(b"\x1e" + str(c).encode())
        if (pd.api.types.is_integer_dtype(v) or pd.api.types.is_bool_dtype(v)) and not v.isna().any():
            s.update(b"i" + np.asarray(v, dtype="<i8").tobytes())
        else:
            s.update(b"s" + "\x1f".join("\x00" if x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NA
                                          else str(x) for x in v.astype(object)).encode())
    return s.hexdigest()


def extract_identity(meta: dict, cells: pd.DataFrame, genes: pd.DataFrame) -> dict:
    """The timestamp-free identity of an extract (``extract_meta.json`` key ``identity``; contract in
    ``sagmb.data.extracted``): equal for two runs that wrote the same cells, genes and counts under the same
    library rule, whatever --target-nnz, the resume history or the run date."""
    out = {"selection_sha256": meta["selection"]["selection_sha256"], "source_sha256": meta["source"]["sha256"],
           "counts_content_sha256": {l: (meta["layers"].get(l, {}).get("content_sha256")
                                         if meta["layers"].get(l, {}).get("complete") else None)
                                     for l in extracted.LAYERS},
           "cells_content_sha256": frame_content_sha256(cells), "genes_content_sha256": frame_content_sha256(genes),
           "library_rule_sha256": meta["library"]["sha256"]}
    out["sha256"] = hashlib.sha256(common.canonical_json(out).encode()).hexdigest()
    return out


def _count_genes_sha(P: dict, meta: dict, layer: str, prev_genes_sha: str | None) -> str | None:
    """The kept-gene identity (``extracted.genes_sha256``) of the existing count file of ``layer``: its
    ``genes_sha256`` attribute, else the meta's record, else (a file written before either was recorded) that of
    the genes.parquet of the previous run, ``prev_genes_sha``, which was written together with it."""
    with h5py.File(P[layer], "r") as h:
        a = h.attrs.get("genes_sha256")
    return str(a) if a is not None else meta.get("layers", {}).get(layer, {}).get("genes_sha256", prev_genes_sha)


def lib_nondom_check(lib: np.ndarray) -> dict:
    """Extracted cells with ``lib_<layer>_nondom == 0`` (shared.log_transform needs a positive library; cell QC
    tests the all-gene total only), and the minimum and 1st percentile of the column: per-cell sums of one
    column, no statistic of two genes."""
    lib = np.asarray(lib, dtype=np.int64)
    return {"n_cells": int(lib.size), "n_zero": int((lib == 0).sum()),
            "min": int(lib.min()) if lib.size else None,
            "p01": float(np.quantile(lib, 0.01)) if lib.size else None}


def _layer_complete(P: dict, meta: dict, layer: str, sel_sha: str, prm: dict | None = None,
                    n_cols: int | None = None, genes_sha: str | None = None,
                    prev_genes_sha: str | None = None) -> bool:
    """The count file of ``layer`` is complete for this selection: its content hash equals the meta's and, when
    given, its source layer is ``prm``'s, it has ``n_cols`` columns and its columns are the kept genes
    ``genes_sha`` (``_count_genes_sha``).  Says nothing about the library column, which follows ``library_rule``
    (``_library_current``)."""
    e = meta.get("layers", {}).get(layer, {})
    if not e.get("complete") or not e.get("content_sha256") or not P[layer].exists():
        return False
    with h5py.File(P[layer], "r") as h:
        ok = (bool(h.attrs.get("complete", False)) and h.attrs.get("selection_sha256") == sel_sha
              and h.attrs.get("content_sha256") == e["content_sha256"])
        if ok and prm is not None:
            ok = h.attrs.get("source_layer") == prm["layers"][layer]
        if ok and n_cols is not None:
            ok = int(h.attrs["shape"][1]) == int(n_cols)
    if ok and genes_sha is not None:
        ok = _count_genes_sha(P, meta, layer, prev_genes_sha) == genes_sha
    return bool(ok)


def _library_current(meta: dict, layer: str, rule_sha: str) -> bool:
    """The stored lib_<layer>_nondom follows the current library rule (an extract written before the rule was
    recorded never does)."""
    return meta.get("layers", {}).get(layer, {}).get("library_rule_sha256") == rule_sha


def _drop_stale(P: dict, sel_sha: str) -> None:
    """Remove count files written for another selection (their rows would not match cells.parquet)."""
    for layer in extracted.LAYERS:
        if P[layer].exists():
            with h5py.File(P[layer], "r") as h:
                stale = h.attrs.get("selection_sha256") != sel_sha
            if stale:
                print(f"[extract] removing {P[layer]} (written for another selection)", flush=True)
                P[layer].unlink()


def _drop_other_genes(P: dict, meta: dict, genes_sha: str, prev_genes_sha: str | None) -> None:
    """Remove count files whose columns are other kept genes than ``genes_sha`` (``_count_genes_sha``): their
    columns would not match the genes.parquet this run writes, and once it is overwritten nothing would tell."""
    for layer in extracted.LAYERS:
        if P[layer].exists() and _count_genes_sha(P, meta, layer, prev_genes_sha) not in (None, genes_sha):
            print(f"[extract] removing {P[layer]} (written for another kept-gene set)", flush=True)
            P[layer].unlink()


def _estimate_gb(cells: pd.DataFrame, layer: str) -> float:
    nnz = float(cells["ngenes_decontx_qc"].sum()) * (1.1 if layer == "raw" else 1.0)
    return nnz * 8 / 2**30


def _read_rows(g: h5py.Group, rows, n_var: int, dtype) -> sp.csr_matrix:
    """Rows (in the order given) of an AnnData CSR group, read one row at a time."""
    ip = g["indptr"]
    data, ind, ptr = [], [], [0]
    for r in np.asarray(rows, dtype=np.int64):
        lo, hi = int(ip[r]), int(ip[r + 1])
        data.append(g["data"][lo:hi].astype(dtype))
        ind.append(g["indices"][lo:hi].astype(np.int64))
        ptr.append(ptr[-1] + hi - lo)
    cat = (lambda v, t: np.concatenate(v) if v else np.zeros(0, dtype=t))
    return sp.csr_matrix((cat(data, dtype), cat(ind, np.int64), np.asarray(ptr, dtype=np.int64)),
                         shape=(len(ptr) - 1, n_var))


def log_scale_check(f: h5py.File, source_rows, prm: dict, n_var: int, lib=None) -> dict:
    """The stored X of ``source_rows`` against ``extracted.log1p_cp10k`` of their decontX rows (plan section 2).

    The library is the decontX total over all source genes (the stored X is normalised by it, not by the
    non-dominant total of the analysis); ``lib``, when given, must equal it.  |difference| is taken over the
    union of the nonzero entries of both (a pattern mismatch counts with its full value); ``ok`` = its 99th
    percentile <= PRESPECIFIED shared.log_check_tolerance_p99.  One gene at a time, no statistic of two genes.
    """
    tol = float(prm.get("log_check_tolerance_p99", common.PRESPECIFIED["shared"]["log_check_tolerance_p99"]))
    rows = np.asarray(source_rows, dtype=np.int64)
    base = {"n_cells": int(rows.size), "tolerance_p99": tol, "reference": "source X (log1p CP10k of decontX)",
            "computed": "extracted.log1p_cp10k(decontX row, decontX total over all source genes)"}
    if "X" not in f or not isinstance(f["X"], h5py.Group) or "indptr" not in f["X"]:
        return {**base, "ok": False, "reason": "the source has no CSR X"}
    dec = _layer_group(f, "decontx", prm, int(f[prm["layers"]["decontx"]].attrs["shape"][0]), n_var)
    shape = tuple(int(x) for x in f["X"].attrs.get("shape", (0, 0)))
    if shape != tuple(int(x) for x in dec.attrs["shape"]):
        return {**base, "ok": False, "reason": f"X has shape {shape}, decontXcounts {tuple(dec.attrs['shape'])}"}
    Y = _read_rows(dec, rows, n_var, np.int64)
    Xs = _read_rows(f["X"], rows, n_var, np.float64)
    tot = np.asarray(Y.sum(axis=1)).ravel().astype(np.int64)
    if lib is not None and not np.array_equal(np.asarray(lib, dtype=np.int64), tot):
        raise IntegrityError("log-scale check: lib_decontx_all differs from the source row totals")
    pos = tot > 0
    x = extracted.log1p_cp10k(Y[pos], tot[pos]).astype(np.float64)
    Xp = Xs[pos]
    nz_x, nz_s = (x != 0).astype(np.int8), (Xp != 0).astype(np.int8)
    n_union = int((nz_x + nz_s).nnz)
    n_both = int(nz_x.multiply(nz_s).nnz)
    d = abs(x - Xp).tocsr()
    d = d.data[d.data != 0]
    full = np.zeros(n_union, dtype=np.float64)
    full[:d.size] = d
    zero_rows_nonzero_x = int(Xs[~pos].nnz)
    p99 = float(np.quantile(full, 0.99)) if n_union else 0.0
    ok = bool(p99 <= tol and zero_rows_nonzero_x == 0)
    return {**base, "n_cells_zero_total": int((~pos).sum()), "n_entries": n_union,
            "n_pattern_mismatch": n_union - n_both, "p99_abs_diff": p99,
            "max_abs_diff": float(full.max()) if n_union else 0.0,
            "mean_abs_diff": float(full.mean()) if n_union else 0.0,
            "x_nonzero_in_zero_total_rows": zero_rows_nonzero_x, "ok": ok}


def verify_sample(dataset: str, n: int = VERIFY_N, root: Path | None = None, src_path: Path | None = None,
                  layers=extracted.LAYERS) -> dict:
    """Compare ``n`` random extracted cells with the source rows: counts of the kept genes and the per-cell
    columns of each layer, each recomputed from the full source row (``lib_<layer>_all`` over all source genes,
    ``lib_<layer>_nondom`` over the library genes of shared.library_genes, ``ngenes_<layer>``), and (with the
    decontX layer) the log-scale check of the source X (``log_scale_check``)."""
    root = Path(root) if root is not None else common.OUT_EXT / "extract"
    base = root / dataset
    cells = extracted.read_cells(dataset, base)
    genes = extracted.read_genes(dataset, base)
    src_path = Path(src_path or common.TS_H5AD[dataset])
    prm = params(dataset)
    pick = np.sort(common.rng(f"extract.verify.{dataset}").choice(len(cells), size=min(n, len(cells)), replace=False))
    out = {"n_cells": int(pick.size), "layers": {}}
    P = extracted.paths(dataset, base)
    with h5py.File(src_path, "r") as f:
        gt = gene_table(read_var(f))
        if not gt["genes"][extracted.GENE_COLUMNS].equals(genes[extracted.GENE_COLUMNS]):
            raise IntegrityError(f"{dataset}: genes.parquet differs from the gene table of the source")
        n_var = len(gt["colmap"])
        for layer in layers:
            if not P[layer].exists():
                continue
            X = extracted.read_counts(dataset, layer, rows=pick, base=base)
            src = _layer_group(f, layer, prm, int(f[prm["layers"][layer]].attrs["shape"][0]), n_var)
            ip = src["indptr"]
            bad = 0
            for j, r in enumerate(pick):
                s = int(cells["source_row"].iloc[r])
                lo, hi = int(ip[s]), int(ip[s + 1])
                d, ind = src["data"][lo:hi].astype(np.int64), src["indices"][lo:hi].astype(np.int64)
                dense = np.zeros(n_var, dtype=np.int64)
                dense[ind] = d
                ok = np.array_equal(X[j].toarray().ravel(), dense[genes["source_col"].to_numpy()])
                c_all, c_nd, c_ng = LIB_COLUMNS[layer]
                ok &= int(cells[c_all].iloc[r]) == int(dense.sum())
                ok &= int(cells[c_nd].iloc[r]) == int(dense[gt["library"]].sum())
                ok &= int(cells[c_ng].iloc[r]) == int((dense > 0).sum())
                bad += not ok
            out["layers"][layer] = {"n_mismatch": bad, "ok": bad == 0}
        if "decontx" in out["layers"]:
            out["log_scale"] = log_scale_check(f, cells["source_row"].to_numpy()[pick], prm, n_var,
                                               lib=cells["lib_decontx_all"].to_numpy()[pick])
    out["ok"] = all(v["ok"] for v in out["layers"].values()) and out.get("log_scale", {}).get("ok", True)
    return out


# ----------------------------------------------------------------------------
# One dataset
# ----------------------------------------------------------------------------


def _prepare(f: h5py.File, dataset: str, prm: dict) -> dict:
    obs = read_obs(f)
    var = read_var(f)
    gt = gene_table(var)
    stratum, cand, steps = candidates(obs, prm)
    return {"obs": obs, "var": var, "gt": gt, "stratum": stratum, "cand": cand, "steps": steps}


def dry_run(dataset: str, src_path: Path | None = None, root: Path | None = None, prm: dict | None = None) -> dict:
    """Selection counts from obs and indptr only (exact when the QC pass is cached); nothing is written."""
    root = Path(root) if root is not None else common.OUT_EXT / "extract"
    src_path = Path(src_path or common.TS_H5AD[dataset])
    prm = prm or params(dataset)
    src = source_check(dataset, src_path)
    with h5py.File(src_path, "r") as f:
        pr = _prepare(f, dataset, prm)
        qp = root / dataset / "_work" / "qc_decontx.h5"
        mode = "approx: detected genes from indptr, library criterion not applied (needs the decontX data pass)"
        lib = ng = None
        if qp.exists():
            with h5py.File(qp, "r") as h:
                if bool(h.attrs.get("complete", False)) and h.attrs.get("source_sha256") == src["sha256"] \
                        and h.attrs.get("candidates_sha256") == _sha_array(np.packbits(pr["cand"])):
                    lib, ng, mode = h["lib"][:], h["ngenes"][:], "exact (cached QC pass)"
        if lib is None:
            lib, ng = qc_approx(f, pr["cand"], prm, len(pr["var"]))
        cells, blocks, sel, arr = _select(pr["obs"], pr["stratum"], pr["cand"], lib, ng, dataset, prm)
        g1 = design_for_g1(pr["obs"], pr["stratum"], pr["cand"], lib, ng, dataset, prm, arr)
        ip = _layer_group(f, "decontx", prm, len(pr["obs"]), len(pr["var"]))["indptr"][:].astype(np.int64)
        nnz_sel = int(np.diff(ip)[cells["source_row"].to_numpy()].sum()) if len(cells) else 0
    return {"dataset": dataset, "qc_mode": mode, "source": src, "selection": {"steps": pr["steps"] + sel["steps"],
            **{k: v for k, v in sel.items() if k != "steps"}},
            "estimate": {"selected_source_nnz_decontx": nnz_sel,
                         "layer_nnz_decontx": int(ip[-1]),
                         "extract_gb_per_layer_upper": round(nnz_sel * 8 / 2**30, 2)},
            "n_blocks_with_candidates": int(len(blocks)), "design_for_g1": g1,
            "genes": pr["gt"]["diag"], "ig_tr": pr["gt"]["ig_tr"],
            "candidate_joinids": pr["obs"]["observation_joinid"].astype(str).to_numpy()[pr["cand"]].tolist()}


def extract_dataset(dataset: str, layers=extracted.LAYERS, resume: bool = False, force: bool = False,
                    root: Path | None = None, src_path: Path | None = None, target_nnz: int = TARGET_NNZ,
                    min_free_gb: float = MIN_FREE_GB, verify_n: int = VERIFY_N, prm: dict | None = None,
                    state: dict | None = None) -> dict:
    """Select, stream the requested layers, verify a sample and write extract_meta.json; returns the meta.

    ``state`` (``run_state()``, taken by ``main`` before the first dataset, else here before any source pass)
    gives the top-level git records and the code state of every count file streamed and every library column
    recomputed in this run.
    """
    if dataset not in TARGETS:
        raise ValueError(f"unknown dataset {dataset!r}; one of {TARGETS}")
    state = state or run_state()
    code = state["code_state"]
    root = Path(root) if root is not None else common.OUT_EXT / "extract"
    P = extracted.paths(dataset, root / dataset)
    work = P["dir"] / "_work"
    src_path = Path(src_path or common.TS_H5AD[dataset])
    t_start = time.time()
    src = source_check(dataset, src_path)
    default = params(dataset)
    prm = prm or default
    meta_prev = json.loads(P["meta"].read_text()) if P["meta"].exists() else {}
    # the run that left this meta: the writer (or a reuser) of a reused item that records no code state of its own
    prev_run = {k: meta_prev.get(k) for k in ("git_head", "git", "code_state")}
    prev_qc = meta_prev.get("qc_pass") or {}
    with h5py.File(src_path, "r") as f:
        pr = _prepare(f, dataset, prm)
        obs, gt = pr["obs"], pr["gt"]
        # before any pass: candidates against the other source files and the other extracts (nothing written yet)
        pre = check_dedup(dataset, obs["observation_joinid"].to_numpy()[pr["cand"]], root, sources=True)
        lib, ng, qinfo = qc_pass(f, pr["cand"], work, src["sha256"], prm, len(pr["var"]), target_nnz, resume, force,
                                 code_state=code)
        if "code_state" not in qinfo:                   # a QC cache written before the pass recorded its code
            same_qc = prev_qc.get("content_sha256") is not None \
                and prev_qc.get("content_sha256") == qinfo.get("content_sha256")
            qinfo = {**qinfo, **_unattributed(prev_qc if same_qc else None, prev_run)}
        cells, blocks, sel, arr = _select(obs, pr["stratum"], pr["cand"], lib, ng, dataset, prm)
        g1 = design_for_g1(obs, pr["stratum"], pr["cand"], lib, ng, dataset, prm, arr)
        dedup = check_dedup(dataset, cells["observation_joinid"], root)
        sel_sha = sel["selection_sha256"]
        rule = library_rule()
        same = meta_prev.get("selection", {}).get("selection_sha256") == sel_sha \
            and meta_prev.get("source", {}).get("sha256") == src["sha256"]
        if not same:
            meta_prev = {}
            _drop_stale(P, sel_sha)
        # the kept genes of this run, and those of the genes.parquet the previous run wrote with its count files
        genes_sha = extracted.genes_sha256(gt["genes"])
        prev_genes_sha = extracted.genes_sha256(pd.read_parquet(P["genes"], columns=["source_col"])) \
            if same and P["genes"].exists() else None
        if same:
            _drop_other_genes(P, meta_prev, genes_sha, prev_genes_sha)
        # reuse (C1): a complete count file of the same kept genes keeps lib_all and ngenes; lib_nondom only under
        # the same library rule, otherwise it is recomputed from the count file (the counts depend on the kept
        # genes only, which genes_sha256 checks, not on the library rule)
        libs, kept, stale = {}, {}, []
        n_kept = len(gt["genes"])
        if same and P["cells"].exists():
            old = pd.read_parquet(P["cells"])
            if not np.array_equal(old["source_row"].to_numpy(), cells["source_row"].to_numpy()):
                raise IntegrityError(f"{P['cells']}: selection differs from the stored one with the same hash")
            for layer, cols in LIB_COLUMNS.items():
                if _layer_complete(P, meta_prev, layer, sel_sha, prm, n_kept, genes_sha, prev_genes_sha) \
                        and old[list(cols)].notna().all().all():
                    libs.update({c: old[c].to_numpy(dtype=np.int64) for c in cols})
                    kept[layer] = {**meta_prev["layers"][layer], "genes_sha256": genes_sha}
                    if "code_state" not in kept[layer]:     # streamed before the layers recorded their code
                        kept[layer].update(_unattributed(meta_prev["layers"][layer], prev_run))
                    if not _library_current(meta_prev, layer, rule["sha256"]):
                        stale.append(layer)
        for layer in stale:
            if force and layer in layers:
                continue                                   # streamed again below
            t0 = time.time()
            libs[LIB_COLUMNS[layer][1]] = extracted.library_from_counts(dataset, layer, path=P[layer],
                                                                        genes=gt["genes"])
            kept[layer]["library_recomputed"] = {
                "from": "count file: row sums over the genes.parquet rows with empty gene_class",
                "previous_library_rule_sha256": kept[layer].get("library_rule_sha256"), "at": _now(),
                "code_state": code, "wall_s": round(time.time() - t0, 2)}
            kept[layer]["library_rule_sha256"] = rule["sha256"]
            print(f"[extract] {dataset} {layer}: library rule changed; lib_{layer}_nondom recomputed from the count "
                  f"file ({kept[layer]['library_recomputed']['wall_s']} s)", flush=True)
        cells["ngenes_decontx_qc"] = ng[cells["source_row"].to_numpy()]
        meta = {
            "dataset": dataset, "role": common.PRESPECIFIED["shared"]["datasets"].get(dataset),
            "module": "sagmb.data.extract", "format": "sagmb.data.extracted", "created": meta_prev.get("created", _now()),
            # git: the whole tree; code_state: the code of this run, which writes the parquet files and this meta
            # (layers.<layer>.code_state: the code that streamed the count file); none enters identity or a reuse check
            "updated": _now(), "git_head": state["git_head"], "git": state["git"], "code_state": code,
            "status": "selected",
            "source": src,
            "prespecified": {**prespecified_used(), "params": prm, "params_from_prespecified": prm == default},
            "library": {**rule, "definition": common.PRESPECIFIED["shared"]["library_genes"],
                        "n_library_genes": gt["diag"]["n_library_genes"]},
            "selection": {"steps": pr["steps"] + sel["steps"], **{k: v for k, v in sel.items() if k != "steps"}},
            "design_for_g1": g1, "genes": gt["diag"], "ig_tr_diagnostic": gt["ig_tr"],
            "dedup_precheck": {**pre, "level": "candidate cells, before any pass"}, "dedup": dedup, "qc_pass": qinfo,
            "layers": kept,
            "passes": "decontX: pass 1 (data only, QC totals) + pass 2; raw: pass 2 only",
            "machine_status": common.machine_status(), "target_nnz": int(target_nnz),
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "h5py": h5py.__version__,
                         "pandas": pd.__version__},
        }
        _write_parquet(gt["genes"], P["genes"])
        _write_parquet(blocks, P["dir"] / "blocks.parquet")
        _write_parquet(arr["block_runs"], P["dir"] / "block_runs.parquet")
        _write_parquet(_cells_frame(cells.drop(columns=["ngenes_decontx_qc"]), libs), P["cells"])
        common.write_json(meta, P["meta"])
        ident = {"dataset": dataset, "source_sha256": src["sha256"], "selection_sha256": sel_sha,
                 "genes_sha256": genes_sha, "library_rule_sha256": rule["sha256"],
                 "n_obs": int(len(obs)), "n_selected": int(len(cells))}
        for layer in layers:
            if not force and layer in kept:
                print(f"[extract] {dataset} {layer}: complete, skipped", flush=True)
                continue
            if (work / f"checkpoint_{layer}.json").exists() and not resume:
                print(f"[extract] {dataset} {layer}: an earlier run left a checkpoint; starting over "
                      f"(pass --resume to continue it)", flush=True)
            need = _estimate_gb(cells, layer) + min_free_gb
            free = common.check_free_space(P["dir"], need)
            print(f"[extract] {dataset} {layer}: streaming {len(cells)} cells (free {free:.0f} GiB, need {need:.1f})",
                  flush=True)
            res = stream_layer(f, layer, cells, gt, P[layer], work, ident, prm, target_nnz, resume,
                               lib if layer == "decontx" else None, ng if layer == "decontx" else None,
                               code_state=code)
            c_all, c_nd, c_ng = LIB_COLUMNS[layer]
            libs.update({c_all: res["libs"]["lib_all"], c_nd: res["libs"]["lib_nondom"], c_ng: res["libs"]["ngenes"]})
            _write_parquet(_cells_frame(cells.drop(columns=["ngenes_decontx_qc"]), libs), P["cells"])
            meta["layers"][layer] = {"complete": True, "finished": _now(), "free_gb_before": round(free, 1),
                                     "library_rule_sha256": rule["sha256"], **res["info"]}
            meta["updated"] = _now()
            common.write_json(meta, P["meta"])
            print(f"[extract] {dataset} {layer}: {res['info']['wall_s']} s, "
                  f"{res['info']['mb_per_s_uncompressed']} MB/s uncompressed", flush=True)
    if not np.array_equal(pd.read_parquet(P["cells"], columns=["source_row"])["source_row"].to_numpy(),
                          cells["source_row"].to_numpy()):
        raise IntegrityError(f"{P['cells']}: rows changed during the run")
    meta["dedup"] = check_dedup(dataset, cells["observation_joinid"], root)
    done = [l for l in extracted.LAYERS if meta["layers"].get(l, {}).get("complete")]
    if verify_n and done:
        meta["verify"] = verify_sample(dataset, verify_n, root, src_path, layers=done)
        if not meta["verify"]["ok"]:
            meta["status"] = "verification_failed"
            common.write_json(meta, P["meta"])
            ls = meta["verify"].get("log_scale", {})
            what = (f"log-scale check failed (p99 |x - X| {ls.get('p99_abs_diff')} > {ls.get('tolerance_p99')}"
                    f"{'; ' + ls['reason'] if 'reason' in ls else ''})" if not ls.get("ok", True)
                    else "verification sample differs from the source")
            raise IntegrityError(f"{dataset}: {what}: {meta['verify']}")
    meta["status"] = "complete" if set(done) == set(extracted.LAYERS) else "partial"
    cf = pd.read_parquet(P["cells"])
    for layer in done:
        meta["layers"][layer]["lib_nondom_check"] = lib_nondom_check(cf[LIB_COLUMNS[layer][1]].to_numpy(np.int64))
        if meta["layers"][layer]["lib_nondom_check"]["n_zero"]:
            print(f"[extract] WARNING {dataset} {layer}: {meta['layers'][layer]['lib_nondom_check']['n_zero']} "
                  f"extracted cells have lib_{layer}_nondom == 0 (no count in a library gene); the size factors "
                  f"and log1p_cp10k of shared.log_transform are undefined for them", flush=True)
    meta["outputs"] = _output_hashes(P)
    meta["outputs_identity"] = IDENTITY_NOTE
    meta["identity"] = extract_identity(meta, cf, gt["genes"])
    meta["wall_s_total_this_run"] = round(time.time() - t_start, 1)
    meta["updated"] = _now()
    common.write_json(meta, P["meta"])
    return meta


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def _summary(meta: dict) -> str:
    s = {r["step"]: r for r in meta["selection"]["steps"]}
    ext = s["extracted"]
    return (f"{meta['dataset']}: {meta.get('status', 'dry_run')}; blocks by {meta['selection'].get('block_key')}; "
            f"extracted 3p {ext['3p']} / 5p {ext['5p']} cells, in_cap {s['in_cap']['total']}; "
            f"QC passed {s['qc_passed']['total']} of {s['excluded_states_dropped']['total']}")


def _overlaps(runs: dict) -> dict:
    out = {}
    names = list(runs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = np.intersect1d(np.array(runs[a]["candidate_joinids"], dtype=str),
                                  np.array(runs[b]["candidate_joinids"], dtype=str))
            out[f"{a}|{b}"] = int(both.size)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sagmb.data.extract",
                                 description="Stream the Tabula Sapiens count layers into the extract format.")
    ap.add_argument("target", choices=("all",) + TARGETS, help="'all' = immune, lung, kidney (not the 20k subset)")
    ap.add_argument("--layer", choices=("decontx", "raw", "both"), default="both")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted pass from its checkpoint")
    ap.add_argument("--dry-run", action="store_true", help="selection counts from obs and indptr only; writes nothing")
    ap.add_argument("--force", action="store_true", help="redo the QC pass and every requested layer")
    ap.add_argument("--force-busy", action="store_true", help="stream even when common.machine_status() is not ok")
    ap.add_argument("--verify", type=int, default=VERIFY_N, metavar="N",
                    help=f"random cells compared with the source after streaming (default {VERIFY_N}; 0 = none)")
    ap.add_argument("--verify-only", action="store_true", help="only compare a random sample with the source")
    ap.add_argument("--target-nnz", type=int, default=TARGET_NNZ, help="source nnz per block and checkpoint")
    ap.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB, help="free space that must remain (GiB)")
    ap.add_argument("--root", type=Path, default=None, help="directory of the dataset directories "
                                                             "(default common.OUT_EXT/extract)")
    ap.add_argument("--json", type=Path, default=None, help="dry run: write the summary (without joinids) here")
    a = ap.parse_args(argv)
    names = ALL if a.target == "all" else (a.target,)
    layers = extracted.LAYERS if a.layer == "both" else (a.layer,)
    if a.dry_run:
        runs = {n: dry_run(n, root=a.root) for n in names}
        rep = {n: {k: v for k, v in r.items() if k != "candidate_joinids"} for n, r in runs.items()}
        if len(runs) > 1:
            rep["candidate_joinid_overlaps"] = _overlaps(runs)
        txt = json.dumps(rep, indent=1, default=str)
        print(txt)
        if a.json:
            common.ensure_dir(a.json.parent)
            a.json.write_text(txt + "\n")
        return 0 if not any(rep.get("candidate_joinid_overlaps", {}).values()) else 1
    if a.verify_only:
        ok = True
        for n in names:
            v = verify_sample(n, a.verify or VERIFY_N, a.root)
            print(json.dumps({n: v}))
            ok &= v["ok"]
        return 0 if ok else 1
    if not a.force_busy and not os.environ.get("SAGMB_RUN_ID"):
        st = common.machine_status()
        if not st["ok"]:
            print(f"[extract] machine busy (load {st['load1']:.1f} > {st['max_load']} or free "
                  f"{st['free_gb']:.1f} < {st['min_free_gb']} GiB); retry later or pass --force-busy", file=sys.stderr)
            return BUSY_EXIT
    state = run_state()                                  # once, before the first dataset: the code of this run
    for n in names:
        meta = extract_dataset(n, layers=layers, resume=a.resume, force=a.force, root=a.root,
                               target_nnz=a.target_nnz, min_free_gb=a.min_free_gb, verify_n=a.verify, state=state)
        print(f"[extract] {_summary(meta)}", flush=True)
    if a.target == "all":
        cx = cross_extract_dedup(a.root, state=state)
        print(f"[extract] cross-extract dedup: {cx['intersections']} ({CROSS_DEDUP_FILE})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
