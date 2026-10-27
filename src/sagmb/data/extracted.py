"""Format, writer and readers of the extracted expression data (stage S1 contract).

The ``extract`` stage streams the Tabula Sapiens h5ad files once per count layer and writes, per dataset
(``immune``, ``lung``, ``kidney``), a directory ``common.OUT_EXT/extract/<dataset>/`` with

``cells.parquet``
    one row per extracted cell, in the row order of the count files.  Columns (all required):

    ========================  ===================================================================
    ``row``                   0..n-1, the row in the count files
    ``source_row``            row in the source h5ad (cells are in increasing ``source_row``)
    ``observation_joinid``    CELLxGENE cell id (unique across all datasets; dedup rule)
    ``donor_id``, ``tissue_in_publication``, ``cell_type``, ``assay``, ``10X_run``, ``sample_id``,
    ``sex``, ``development_stage``, ``compartment``, ``manually_annotated``, ``free_annotation``,
    ``broad_cell_class``, ``_scvi_batch``   copied from obs (strings; booleans for manually_annotated)
    ``stratum``               ``3p`` or ``5p`` (PRESPECIFIED shared.extract_strata)
    ``block_id``              ``<donor_id>|<tissue_in_publication>|<label>|<stratum>``; ``<label>`` is the
                              third factor of PRESPECIFIED shared.block (the cell_type, or its state)
    ``block_n_qc``            QC cells of the block in the source file (before the cap)
    ``block_eligible``        block_n_qc >= block_min_cells
    ``lineage_state``         the cell's state is a state of a PRESPECIFIED leadlag lineage
    ``cap_rank``              seeded random rank of the cell within its block (0 = first)
    ``in_cap``                cap_rank < block_cap (the analysis subsample; nested in the extraction)
    ``lib_decontx_all``       total decontX count over all genes of the source row
    ``lib_decontx_nondom``    the same without the dominant genes (PRESPECIFIED dominant_gene_regex)
    ``ngenes_decontx``        genes with decontX count > 0 (all genes)
    ``lib_raw_all``, ``lib_raw_nondom``, ``ngenes_raw``   the same for the raw counts
    ========================  ===================================================================

    The ``lib_<layer>_*`` and ``ngenes_<layer>`` columns are nullable Int64 (NA) while that layer is not yet
    streamed, and int64 once both layers are complete.

``genes.parquet``
    one row per kept gene (protein-coding), in column order: ``col`` (0..p-1), ``source_col``,
    ``ensembl_id`` (without version), ``symbol`` (HGNC-approved where mapped, else feature_name),
    ``feature_name``, ``gene_class`` (``ig``, ``hb``, ``mt``, ``rp`` or empty), ``is_tf`` (Lambert).

``counts_decontx.h5`` and ``counts_raw.h5``
    CSR matrices (cells x kept genes) with datasets ``indptr`` (int64), ``indices`` (int32, sorted within a
    row) and ``data`` (int32), and attributes ``shape``, ``layer``, ``source_sha256``, ``complete`` (the extract
    adds ``content_sha256``, ``selection_sha256``, ``source_layer`` and ``dataset``; the content hash, not the
    file bytes, identifies a count file, because the bytes depend on the chunking and the resume history).
    Raw counts are integer-valued in the source and stored as int32 (the writer checks integrality).

``blocks.parquet`` and ``block_runs.parquet``
    one row per block of candidate cells (``block_id``, ``donor_id``, ``tissue_in_publication``, ``cell_type``
    = the block label, ``stratum``, ``state``, ``lineage_state``, ``n_candidates``, ``n_qc``, ``eligible``,
    ``n_extracted``, ``n_in_cap``, ``source_labels``, ``n_source_labels``), and the QC cells of every block per
    10X run (``block_id``, ``10X_run``, ``n_qc``).  Design counts only.

``_work/qc_decontx.h5``
    the decontX QC pass: per source row ``lib`` and ``ngenes`` (-1 for rows that are not candidates), with a
    content hash; reused when the selection changes.

``extract_meta.json``
    source file, its manifest SHA-256 and size/mtime check, the PRESPECIFIED keys used and their hash,
    counts of cells by stage of the selection, per-layer timing, and the SHA-256 of every output file.

Readers in this module never load a whole matrix unless asked; ``read_counts`` takes row and gene
selections.  ``log1p_cp10k`` and ``size_factors`` implement the normalisation of PRESPECIFIED
``shared.log_transform`` (lib from non-dominant genes).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .. import common

CELL_COLUMNS = [
    "row", "source_row", "observation_joinid", "donor_id", "tissue_in_publication", "cell_type", "assay",
    "10X_run", "sample_id", "sex", "development_stage", "compartment", "manually_annotated", "free_annotation",
    "broad_cell_class", "_scvi_batch", "stratum", "block_id", "block_n_qc", "block_eligible", "lineage_state",
    "cap_rank", "in_cap", "lib_decontx_all", "lib_decontx_nondom", "ngenes_decontx", "lib_raw_all",
    "lib_raw_nondom", "ngenes_raw",
]
GENE_COLUMNS = ["col", "source_col", "ensembl_id", "symbol", "feature_name", "gene_class", "is_tf"]
LAYERS = ("decontx", "raw")
DATASETS = ("immune", "lung", "kidney")


def extract_dir(dataset: str, base: Path | None = None) -> Path:
    return Path(base) if base is not None else common.OUT_EXT / "extract" / dataset


def paths(dataset: str, base: Path | None = None) -> dict:
    d = extract_dir(dataset, base)
    return {"dir": d, "cells": d / "cells.parquet", "genes": d / "genes.parquet",
            "decontx": d / "counts_decontx.h5", "raw": d / "counts_raw.h5", "meta": d / "extract_meta.json"}


def block_id(donor, tissue, cell_type, stratum) -> str:
    return f"{donor}|{tissue}|{cell_type}|{stratum}"


# ----------------------------------------------------------------------------
# Genes
# ----------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _dominant_patterns() -> dict:
    return {k: re.compile(v) for k, v in common.PRESPECIFIED["shared"]["dominant_gene_regex"].items()}


def gene_class(symbol: str) -> str:
    """``ig``, ``hb``, ``mt``, ``rp`` for dominant genes (PRESPECIFIED dominant_gene_regex), else ''."""
    s = str(symbol).upper()
    for k, pat in _dominant_patterns().items():
        if pat.search(s):
            return k
    return ""


# ----------------------------------------------------------------------------
# CSR writer (appendable, resumable)
# ----------------------------------------------------------------------------


class CSRWriter:
    """Append CSR row blocks to an HDF5 file; ``state()`` / ``CSRWriter(..., resume=state)`` resume after a crash.

    The file holds ``indptr`` (int64), ``indices`` (int32) and ``data`` (int32), all resizable.  ``state()``
    returns the committed (rows, nnz); a resumed writer truncates anything written after that state, so a
    checkpoint taken after ``flush()`` is always consistent.
    """

    def __init__(self, path: Path, n_cols: int, layer: str, resume: dict | None = None,
                 chunk: int = 1 << 18, compression: str | None = "lzf"):
        self.path = Path(path)
        self.n_cols = int(n_cols)
        common.ensure_dir(self.path.parent)
        if resume is None:
            self.h = h5py.File(self.path, "w")
            kw = dict(chunks=(chunk,), compression=compression)
            self.h.create_dataset("indptr", shape=(1,), maxshape=(None,), dtype="int64", data=[0],
                                  chunks=(chunk,))
            self.h.create_dataset("indices", shape=(0,), maxshape=(None,), dtype="int32", **kw)
            self.h.create_dataset("data", shape=(0,), maxshape=(None,), dtype="int32", **kw)
            self.h.attrs["layer"] = layer
            self.h.attrs["complete"] = False
            self.rows, self.nnz = 0, 0
        else:
            self.h = h5py.File(self.path, "r+")
            self.rows, self.nnz = int(resume["rows"]), int(resume["nnz"])
            self.h["indptr"].resize((self.rows + 1,))
            if int(self.h["indptr"][self.rows]) != self.nnz:
                raise ValueError(f"{self.path}: resume state does not match indptr")
            self.h["indices"].resize((self.nnz,))
            self.h["data"].resize((self.nnz,))
            self.h.attrs["complete"] = False

    def append(self, block: sp.csr_matrix) -> None:
        block = sp.csr_matrix(block)
        if block.shape[1] != self.n_cols:
            raise ValueError(f"block has {block.shape[1]} columns, expected {self.n_cols}")
        block.sort_indices()
        data = block.data
        if data.dtype.kind == "f":
            if not np.all(np.isfinite(data)) or not np.array_equal(data, np.round(data)):
                raise ValueError("non-integer counts")
        if data.size and (data.min() < 0 or data.max() > np.iinfo(np.int32).max):
            raise ValueError("counts out of int32 range")
        n, m = block.shape[0], block.nnz
        ip = self.h["indptr"]
        ip.resize((self.rows + n + 1,))
        ip[self.rows + 1:] = self.nnz + block.indptr[1:].astype(np.int64)
        for name, arr in (("indices", block.indices.astype(np.int32)), ("data", data.astype(np.int32))):
            ds = self.h[name]
            ds.resize((self.nnz + m,))
            if m:
                ds[self.nnz:] = arr
        self.rows += n
        self.nnz += m

    def flush(self) -> None:
        self.h.flush()

    def state(self) -> dict:
        return {"rows": self.rows, "nnz": self.nnz}

    def close(self, attrs: dict | None = None, complete: bool = True) -> None:
        self.h.attrs["shape"] = (self.rows, self.n_cols)
        for k, v in (attrs or {}).items():
            self.h.attrs[k] = v
        self.h.attrs["complete"] = bool(complete)
        self.h.close()


def write_csr(path: Path, X: sp.spmatrix, layer: str, attrs: dict | None = None) -> None:
    """Write a whole CSR matrix in the extract format (fixtures, small datasets)."""
    X = sp.csr_matrix(X)
    w = CSRWriter(path, X.shape[1], layer)
    w.append(X)
    w.close(attrs)


# ----------------------------------------------------------------------------
# Readers
# ----------------------------------------------------------------------------


def read_cells(dataset: str, base: Path | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_parquet(paths(dataset, base)["cells"], columns=columns)
    return df


def read_genes(dataset: str, base: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet(paths(dataset, base)["genes"])


def read_meta(dataset: str, base: Path | None = None) -> dict:
    return json.loads(paths(dataset, base)["meta"].read_text())


def _runs(rows: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of consecutive integers in a sorted array, as half-open (start, stop) pairs."""
    if rows.size == 0:
        return []
    br = np.flatnonzero(np.diff(rows) != 1) + 1
    starts = np.r_[rows[0], rows[br]]
    stops = np.r_[rows[br - 1] + 1, rows[-1] + 1] if br.size else np.array([rows[-1] + 1])
    return list(zip(starts.tolist(), stops.tolist()))


def read_counts(dataset: str, layer: str, rows=None, genes=None, base: Path | None = None,
                path: Path | None = None) -> sp.csr_matrix:
    """Counts (int32 CSR) for the selected rows (positions, any order) and gene columns (positions).

    Rows are returned in the order given; reading groups them into contiguous runs of the file.
    """
    if layer not in LAYERS:
        raise ValueError(f"layer must be one of {LAYERS}")
    p = Path(path) if path is not None else paths(dataset, base)[layer]
    with h5py.File(p, "r") as h:
        if not bool(h.attrs.get("complete", False)):
            raise RuntimeError(f"{p} is incomplete (extraction not finished)")
        n, ncol = (int(x) for x in h.attrs["shape"])
        indptr = h["indptr"][:]
        if rows is None:
            order = np.arange(n)
        else:
            order = np.asarray(rows, dtype=np.int64)
            if order.size and (order.min() < 0 or order.max() >= n):
                raise IndexError("row out of range")
        srt = np.unique(order)
        parts = []
        for a, b in _runs(srt):
            lo, hi = int(indptr[a]), int(indptr[b])
            ind = h["indices"][lo:hi]
            dat = h["data"][lo:hi]
            parts.append(sp.csr_matrix((dat, ind, indptr[a:b + 1] - lo), shape=(b - a, ncol)))
    X = sp.vstack(parts, format="csr") if parts else sp.csr_matrix((0, ncol), dtype=np.int32)
    if rows is not None:
        pos = np.searchsorted(srt, order)
        X = X[pos]
    if genes is not None:
        X = X[:, np.asarray(genes, dtype=np.int64)]
    X.sort_indices()
    return X


# ----------------------------------------------------------------------------
# Normalisation (PRESPECIFIED shared.log_transform)
# ----------------------------------------------------------------------------


def size_factors(lib) -> np.ndarray:
    lib = np.asarray(lib, dtype=float)
    if np.any(lib <= 0):
        raise ValueError("library sizes must be positive")
    return lib / np.median(lib)


def log1p_cp10k(counts: sp.spmatrix, lib) -> sp.csr_matrix:
    """x = log1p(1e4 * Y / lib) per cell (sparse; zeros stay zero), as float32."""
    X = sp.csr_matrix(counts, dtype=np.float64, copy=True)
    lib = np.asarray(lib, dtype=float)
    if lib.shape[0] != X.shape[0] or np.any(lib <= 0):
        raise ValueError("lib must be positive with one value per row")
    X.data *= np.repeat(1e4 / lib, np.diff(X.indptr))
    np.log1p(X.data, out=X.data)
    return X.astype(np.float32)
