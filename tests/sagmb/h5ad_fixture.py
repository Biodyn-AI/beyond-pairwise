"""Synthetic Tabula Sapiens-like h5ad files for the tests of the data layer (shared by every S1 test module).

``build_h5ad(path, spec)`` writes a small file with the AnnData on-disk encoding of the CELLxGENE schema 7
files: categorical obs columns as groups (``codes`` / ``categories``), ``observation_joinid`` as a plain string
dataset, ``var`` with ``_index`` (Ensembl id without version), ``ensembl_id`` (with version), ``feature_name``
and ``feature_type``, ``layers/decontXcounts`` (int32 CSR), ``raw/X`` (float32 CSR, integer-valued, decontX
plus ambient counts) with ``raw/var``, ``X`` (float32 log1p CP10k of decontX by the all-gene total, as in the
real files; ``x_mode`` builds wrong X for the tests of the log-scale check) and the ``uns`` strings that
``sagmb.data.inputs`` parses.  ``anndata.read_h5ad`` reads it.

A ``spec`` is a list of blocks (``Block``): donor, tissue, cell type, assay, compartment, number of cells and the
number of cells built to fail the cell QC by library size only (``fail_lib``: 210 genes with count 1), by
detected genes only (``fail_genes``: 150 genes with count 10), or to sit exactly on both thresholds (``edge``:
200 genes, total 500, kept).  Cells are shuffled in the source order.  The gene list contains every dominant
class (Ig, haemoglobin, MT, RP), uncaught IG_/TR_ biotypes, a duplicated protein-coding feature name, an
unmapped gene and a gene whose HGNC symbol differs from its feature name.

``install(monkeypatch, tmp_path, {...})`` builds several files, registers them in a temporary inputs manifest
(bytes, mtime, SHA-256, dataset version) and points ``common.TS_H5AD``, ``common.INPUTS_MANIFEST``,
``common.OUT_EXT``, ``common.ensembl_to_symbol`` and ``common.lambert_tfs`` at them, so that a stage runs on
the fixtures exactly as on the real files.  Datasets not built point at absent files, so no test reads a real
source file by accident.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

V3, V2, SS2 = "10x 3' v3", "10x 5' v2", "Smart-seq2"
CITATION = ("Publication: https://doi.org/10.1126/science.abl4896 Dataset Version: "
            "https://datasets.cellxgene.cziscience.com/{uuid}.h5ad curated and distributed by CZ CELLxGENE "
            "Discover in Collection: https://cellxgene.cziscience.com/collections/e5f58829-1a66-40b5-a624-9046778e74f5")
VERSIONS = {"immune": "e62b0182-368f-4875-8ac1-f49e3d5eda60", "lung": "40f8b1a3-9f76-4ac4-8761-32078555ed4e",
            "kidney": "65ca6e36-73b0-4c88-b0f3-7b23b48844ad",
            "immune_subset_20000": "e62b0182-368f-4875-8ac1-f49e3d5eda60"}
TITLES = {"immune": "Tabula Sapiens - Immune", "lung": "Tabula Sapiens - Lung", "kidney": "Tabula Sapiens - Kidney",
          "immune_subset_20000": "Tabula Sapiens - Immune"}


@dataclasses.dataclass
class Block:
    donor: str
    tissue: str
    cell_type: str
    n: int
    assay: str = V3
    compartment: str = "Immune"
    fail_lib: int = 0
    fail_genes: int = 0
    edge: int = 0
    manually_annotated: bool = True


def immune_spec() -> list[Block]:
    """Blocks that exercise every selection rule (block_min_cells 50, caps 500 / 1000)."""
    return [
        Block("D1", "Blood", "B cell", 1100, fail_lib=4, fail_genes=3, edge=2),   # capped at 1000 / 500
        Block("D2", "Blood", "B cell", 60),                                         # eligible
        Block("D3", "Spleen", "plasma cell", 20),                                   # lineage, ineligible: kept
        Block("D1", "Spleen", "CD4-positive, alpha-beta T cell", 70),
        Block("D2", "Spleen", "naive thymus-derived CD4-positive, alpha-beta T cell", 30),  # ineligible: dropped
        Block("D1", "Blood", "T cell", 55),                                         # generic label, eligible
        Block("D1", "Blood", "erythrocyte", 60),                                    # excluded state
        Block("D2", "Blood", "platelet", 55),                                       # excluded state
        Block("D1", "Blood", "CD4-positive, alpha-beta T cell", 60, assay=V2),      # 5p stratum
        Block("D1", "Blood", "B cell", 30, assay=SS2),                              # Smart-seq: dropped
        Block("D3", "Blood", "classical monocyte", 80, fail_lib=6, fail_genes=4),
        Block("D2", "Blood", "macrophage", 45),                                     # lineage, ineligible: kept
        Block("D3", "Spleen", "natural killer cell", 52, fail_lib=3),               # 49 QC cells: dropped
        Block("D2", "Blood", "B cell", 12, assay=V2),                               # 5p lineage, ineligible: kept
        # merged labels sharing a donor x tissue with their parent (block_key cell_type vs state)
        Block("D1", "Spleen", "activated CD4-positive, alpha-beta T cell", 25),     # own block < 50; state unit 95
        Block("D3", "Blood", "CD8-positive, alpha-beta T cell", 60),
        Block("D3", "Blood", "naive thymus-derived CD8-positive, alpha-beta T cell", 55),   # two eligible blocks
    ]


def lung_spec() -> list[Block]:
    return [
        Block("L1", "Lung", "pulmonary alveolar type 2 cell", 90, compartment="Epithelium", fail_lib=2),
        Block("L1", "Lung", "pulmonary alveolar type 1 cell", 15, compartment="Epithelium"),   # lineage
        Block("L2", "Lung", "capillary endothelial cell", 70, compartment="Endothelium"),
        Block("L2", "Lung", "fibroblast", 20, compartment="Stromal"),                          # ineligible
        Block("L1", "Lung", "macrophage", 80, compartment="Immune"),                           # immune: dropped
        Block("L2", "Lung", "pulmonary alveolar type 2 cell", 40, compartment="Epithelium", assay=SS2),
    ]


def kidney_spec() -> list[Block]:
    return [
        Block("K1", "Kidney", "kidney epithelial cell", 120, compartment="Epithelium", fail_genes=2),
        Block("K1", "Kidney", "endothelial cell", 55, compartment="Endothelium"),
        Block("K1", "Kidney", "B cell", 60, compartment="Immune"),                             # immune: dropped
    ]


# ----------------------------------------------------------------------------
# Genes
# ----------------------------------------------------------------------------
# (feature_name, feature_type, hgnc symbol or None for unmapped, is_tf)
# ALT_ID_GENES: the consortium ensembl_id column holds an older id than the var index, and HGNC and Lambert
# know the gene only under the older id (as HOMEZ in the real files)
ALT_ID_GENES = {"HOMEZ"}
SPECIAL_GENES = [
    ("HOMEZ", "protein_coding", "HOMEZ", True),
    ("STAT1", "protein_coding", "STAT1", True), ("GATA3", "protein_coding", "GATA3", True),
    ("PAX5", "protein_coding", "PAX5", True), ("CD19", "protein_coding", "CD19", False),
    ("MS4A1", "protein_coding", "MS4A1", False), ("ACTB", "protein_coding", "ACTB", False),
    ("JCHAIN", "protein_coding", "JCHAIN", False), ("HBB", "protein_coding", "HBB", False),
    ("HBA1", "protein_coding", "HBA1", False), ("MT-CO1", "protein_coding", "MT-CO1", False),
    ("RPL13A", "protein_coding", "RPL13A", False), ("RPS4X", "protein_coding", "RPS4X", False),
    ("IGKC", "IG_C_gene", "IGKC", False), ("IGHM", "IG_C_gene", "IGHM", False),
    ("IGHV3-23", "IG_V_gene", "IGHV3-23", False), ("IGHV1-12", "IG_V_pseudogene", None, False),
    ("IGHEP1", "IG_C_pseudogene", None, False), ("TRAV1-2", "TR_V_gene", "TRAV1-2", False),
    ("TRBC1", "TR_C_gene", "TRBC1", False), ("MALAT1", "lncRNA", "MALAT1", False),
    ("NEAT1", "lncRNA", "NEAT1", False), ("MT-TA", "Mt_tRNA", "MT-TA", False),
    ("DUPG", "protein_coding", "DUPG", False), ("DUPG", "protein_coding", None, False),
    ("C4orf99", "protein_coding", None, False), ("OLDHB", "protein_coding", "HBQ1", False),
]
N_FILLER_PC, N_FILLER_LNC = 230, 30
DOMINANT_RATE = {"JCHAIN": 30.0, "IGKC": 60.0, "IGHM": 20.0, "HBB": 5.0, "MT-CO1": 15.0, "RPL13A": 12.0,
                 "RPS4X": 10.0, "TRBC1": 4.0}


def gene_table(n_pc: int = N_FILLER_PC, n_lnc: int = N_FILLER_LNC) -> tuple[pd.DataFrame, dict, frozenset]:
    """var (index = Ensembl id without version), the HGNC map (Ensembl id -> symbol) and the TF set."""
    rows = list(SPECIAL_GENES)
    rows += [(f"PCG{i:03d}", "protein_coding", f"PCG{i:03d}", i < 10) for i in range(n_pc)]
    rows += [(f"LNC{i:03d}", "lncRNA", None, False) for i in range(n_lnc)]
    ens = [f"ENSG9{i:010d}" for i in range(len(rows))]
    alt = [f"ENSG8{i:010d}" if r[0] in ALT_ID_GENES else e for i, (e, r) in enumerate(zip(ens, rows))]
    var = pd.DataFrame({"ensembl_id": [f"{a}.{1 + i % 7}" for i, a in enumerate(alt)],
                        "feature_name": [r[0] for r in rows], "feature_type": [r[1] for r in rows]},
                       index=pd.Index(ens, name=None))
    hgnc = {a: r[2].upper() for a, r in zip(alt, rows) if r[2] is not None}
    tfs = frozenset(a for a, r in zip(alt, rows) if r[3])
    return var, hgnc, tfs


# ----------------------------------------------------------------------------
# Counts
# ----------------------------------------------------------------------------


def _counts(spec: list[Block], var: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """obs (in block order, before shuffling) and dense decontX / raw counts."""
    rs = np.random.default_rng(seed)
    p = len(var)
    names = var["feature_name"].to_numpy()
    base = rs.lognormal(0.0, 0.8, p)
    dom_idx = {i: DOMINANT_RATE[n] for i, n in enumerate(names) if n in DOMINANT_RATE}
    cells, Y = [], []
    for b in spec:
        kinds = (["lib"] * b.fail_lib + ["genes"] * b.fail_genes + ["edge"] * b.edge
                 + ["ok"] * (b.n - b.fail_lib - b.fail_genes - b.edge))
        if len(kinds) != b.n:
            raise ValueError(f"block {b}: failures exceed n")
        for k in kinds:
            y = np.zeros(p, dtype=np.int64)
            if k == "ok":
                on = rs.choice(p, size=int(rs.integers(225, p)), replace=False)
                y[on] = 2 + rs.poisson(base[on] * rs.uniform(1.0, 4.0))
                for i, r in dom_idx.items():
                    y[i] += rs.poisson(r)
                y[on[0]] += max(0, 600 - int(y.sum()))          # never near the QC thresholds
            elif k == "lib":
                y[rs.choice(p, size=210, replace=False)] = 1
            elif k == "genes":
                y[rs.choice(p, size=150, replace=False)] = 10
            else:
                on = rs.choice(p, size=200, replace=False)
                y[on[:100]] = 1
                y[on[100:]] = 4
            Y.append(y)
            cells.append(dict(donor_id=b.donor, tissue_in_publication=b.tissue, cell_type=b.cell_type,
                              assay=b.assay, compartment=b.compartment, kind=k,
                              manually_annotated=b.manually_annotated))
    D = np.vstack(Y)
    R = D + rs.poisson(0.15, D.shape)
    return pd.DataFrame(cells), D, R


def _obs_frame(cells: pd.DataFrame, joinids: list[str], rs: np.random.Generator) -> pd.DataFrame:
    obs = cells.copy()
    is10x = obs["assay"].str.startswith("10x")
    tag = np.where(obs["assay"] == V2, "_5prime", "")
    obs["10X_run"] = np.where(is10x, obs["donor_id"] + "_" + obs["tissue_in_publication"] + "_10X_1_"
                              + (1 + rs.integers(0, 2, len(obs))).astype(str) + tag, "nan")
    obs["sample_id"] = np.where(is10x, obs["10X_run"], obs["donor_id"] + "_" + obs["tissue_in_publication"] + "_SS2")
    obs["sex"] = np.where(obs["donor_id"].str.endswith(("1", "3")), "female", "male")
    obs["development_stage"] = obs["donor_id"].map(lambda d: f"{40 + int(d[1:])}-year-old stage")
    obs["free_annotation"] = obs["cell_type"] + np.where(rs.random(len(obs)) < 0.5, " a", " b")
    obs["broad_cell_class"] = obs["cell_type"].str.split().str[-1]
    obs["_scvi_batch"] = obs["donor_id"].str[1:]
    obs["n_genes_by_counts"] = 0
    obs["observation_joinid"] = joinids
    obs.index = pd.Index([f"cell{i}" for i in range(len(obs))])
    return obs


@dataclasses.dataclass
class Fixture:
    path: Path
    obs: pd.DataFrame            # source order; includes the build-only column ``kind``
    var: pd.DataFrame
    decontx: sp.csr_matrix       # int32
    raw: sp.csr_matrix           # float32, integer-valued
    hgnc: dict
    tfs: frozenset


# ----------------------------------------------------------------------------
# AnnData encoding
# ----------------------------------------------------------------------------
STR = h5py.string_dtype("utf-8")
CATEGORICAL = ("donor_id", "tissue_in_publication", "cell_type", "assay", "compartment", "10X_run", "sample_id",
               "sex", "development_stage", "free_annotation", "broad_cell_class", "_scvi_batch",
               "manually_annotated")


def _enc(node, kind: str, version: str) -> None:
    node.attrs["encoding-type"] = kind
    node.attrs["encoding-version"] = version


def _strings(g, name: str, values) -> None:
    ds = g.create_dataset(name, data=np.array([str(v) for v in values], dtype=object), dtype=STR)
    _enc(ds, "string-array", "0.2.0")


def _categorical(g, name: str, values) -> None:
    cat = pd.Categorical([str(v) for v in values])
    grp = g.create_group(name)
    _enc(grp, "categorical", "0.2.0")
    grp.attrs["ordered"] = False
    _strings(grp, "categories", cat.categories)
    codes = grp.create_dataset("codes", data=cat.codes.astype(np.int8 if len(cat.categories) < 127 else np.int16))
    _enc(codes, "array", "0.2.0")


def _frame(g, df: pd.DataFrame, categorical=()) -> None:
    _enc(g, "dataframe", "0.2.0")
    g.attrs["_index"] = "_index"
    g.attrs.create("column-order", [str(c) for c in df.columns], dtype=STR)
    _strings(g, "_index", df.index)
    for c in df.columns:
        v = df[c]
        if c in categorical:
            _categorical(g, c, v)
        elif v.dtype == object:
            _strings(g, c, v)
        else:
            ds = g.create_dataset(c, data=v.to_numpy())
            _enc(ds, "array", "0.2.0")


def _csr(g, name: str, X: sp.csr_matrix, index_dtype, compression, chunk: int) -> None:
    grp = g.create_group(name)
    _enc(grp, "csr_matrix", "0.1.0")
    grp.attrs["shape"] = np.array(X.shape, dtype=np.int64)
    kw = dict(compression=compression, chunks=(min(chunk, max(X.nnz, 1)),)) if compression else {}
    grp.create_dataset("data", data=X.data, **kw)
    grp.create_dataset("indices", data=X.indices.astype(index_dtype), **kw)
    grp.create_dataset("indptr", data=X.indptr.astype(index_dtype))


def build_h5ad(path: Path, spec: list[Block] | None = None, *, seed: int = 0, joinid_prefix: str = "j",
               index_dtype=np.int64, compression: str | None = "gzip", chunk: int = 4096,
               dataset: str = "immune", raw_noninteger: bool = False, raw_var_permuted: bool = False,
               write_x: bool = True, x_mode: str = "decontx") -> Fixture:
    """Write a synthetic h5ad file; ``raw_noninteger`` / ``raw_var_permuted`` build broken files for the tests.

    ``x_mode``: ``decontx`` (log1p(1e4 Y / all-gene total) of decontX, the real files' X), ``nondom`` (the same
    normalised by the non-dominant total), ``raw`` (from the raw counts) or ``offset`` (correct X plus 0.02 on
    every stored entry).
    """
    path = Path(path)
    spec = immune_spec() if spec is None else spec
    var, hgnc, tfs = gene_table()
    cells, D, R = _counts(spec, var, seed)
    rs = np.random.default_rng(seed + 1)
    order = rs.permutation(len(cells))
    cells, D, R = cells.iloc[order].reset_index(drop=True), D[order], R[order]
    obs = _obs_frame(cells, [f"{joinid_prefix}{i:07d}" for i in range(len(cells))], rs)
    decontx = sp.csr_matrix(D.astype(np.int32))
    Rf = R.astype(np.float32)
    if raw_noninteger:
        Rf[np.unravel_index(int(np.flatnonzero(Rf)[3]), Rf.shape)] += 0.5
    raw = sp.csr_matrix(Rf)
    dom = np.array([gene_class_of(n) != "" for n in var["feature_name"]])
    if x_mode == "raw":
        Xd = np.log1p(1e4 * R / np.maximum(R.sum(1, keepdims=True), 1))
    elif x_mode == "nondom":
        Xd = np.log1p(1e4 * D / np.maximum(D[:, ~dom].sum(1, keepdims=True), 1))
    elif x_mode in ("decontx", "offset"):
        Xd = np.log1p(1e4 * D / np.maximum(D.sum(1, keepdims=True), 1))
    else:
        raise ValueError(f"unknown x_mode {x_mode!r}")
    X = sp.csr_matrix(Xd.astype(np.float32))
    if x_mode == "offset":
        X.data += np.float32(0.02)
    with h5py.File(path, "w") as f:
        _enc(f, "anndata", "0.1.0")
        _frame(f.create_group("obs"), obs.drop(columns=["kind"]), CATEGORICAL)
        _frame(f.create_group("var"), var, ("feature_name", "feature_type"))
        layers = f.create_group("layers")
        _enc(layers, "dict", "0.1.0")
        _csr(layers, "decontXcounts", decontx, index_dtype, compression, chunk)
        if write_x:
            _csr(f, "X", X, index_dtype, compression, chunk)
        rawg = f.create_group("raw")
        _enc(rawg, "raw", "0.1.0")
        _csr(rawg, "X", raw, index_dtype, compression, chunk)
        rv = var.iloc[np.random.default_rng(seed + 2).permutation(len(var))] if raw_var_permuted else var
        _frame(rawg.create_group("var"), rv, ("feature_name", "feature_type"))
        _enc(rawg.create_group("varm"), "dict", "0.1.0")
        for k in ("obsm", "varm", "obsp", "varp"):
            _enc(f.create_group(k), "dict", "0.1.0")
        uns = f.create_group("uns")
        _enc(uns, "dict", "0.1.0")
        for k, v in {"schema_version": "7.0.0", "title": TITLES.get(dataset, "Tabula Sapiens - Immune"),
                     "organism": "Homo sapiens",
                     "citation": CITATION.format(uuid=VERSIONS.get(dataset, VERSIONS["immune"]))}.items():
            ds = uns.create_dataset(k, data=v, dtype=STR)
            _enc(ds, "string", "0.2.0")
    return Fixture(path, obs, var, decontx, raw, hgnc, tfs)


# ----------------------------------------------------------------------------
# Registration (temporary manifest and patched common)
# ----------------------------------------------------------------------------


def gene_class_of(name: str) -> str:
    from sagmb.data import extracted
    return extracted.gene_class(name)


def manifest_entry(path: Path, dataset: str) -> dict:
    from sagmb import common
    from sagmb.data import inputs
    st = Path(path).stat()
    return {"path": str(path), "exists": True, "bytes": st.st_size, "mtime": inputs._mtime(st),
            "dataset_version_id": VERSIONS.get(dataset), "sha256": common.sha256_file(path),
            "hashed_on": "2026-10-26", "hashed_by": "h5ad_fixture"}


def install(monkeypatch, tmp_path: Path, files: dict | None = None) -> dict:
    """Build fixture files ``{dataset: build_h5ad kwargs}`` and point the pipeline at them; {dataset: Fixture}."""
    from sagmb import common
    files = {"immune": {}} if files is None else files
    src = Path(tmp_path) / "src"
    src.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, kw in files.items():
        kw = dict(kw)
        kw.setdefault("dataset", name)
        kw.setdefault("joinid_prefix", f"{name[:2]}")
        if "spec" not in kw:
            kw["spec"] = {"lung": lung_spec, "kidney": kidney_spec}.get(name, immune_spec)()
        out[name] = build_h5ad(src / f"{name}.h5ad", **kw)
    man = {"about": "fixture", "references": {}, "h5ad": {n: manifest_entry(f.path, n) for n, f in out.items()}}
    mpath = Path(tmp_path) / "inputs_manifest.json"
    mpath.write_text(json.dumps(man, indent=1))
    monkeypatch.setattr(common, "INPUTS_MANIFEST", mpath)
    ts = {n: src / f"absent_{n}.h5ad" for n in common.TS_H5AD}         # never a real source file
    ts.update({n: f.path for n, f in out.items()})
    monkeypatch.setattr(common, "TS_H5AD", ts)
    monkeypatch.setattr(common, "OUT_EXT", Path(tmp_path) / "out_ext")
    some = next(iter(out.values())) if out else None
    if some is not None:
        monkeypatch.setattr(common, "ensembl_to_symbol", lambda: some.hgnc)
        monkeypatch.setattr(common, "lambert_tfs", lambda: some.tfs)
    return out


def refresh_manifest(fx: dict) -> None:
    """Re-register the fixture files after a test changed one of them on purpose."""
    from sagmb import common
    man = json.loads(Path(common.INPUTS_MANIFEST).read_text())
    for n, f in fx.items():
        man["h5ad"][n] = manifest_entry(f.path, n)
    Path(common.INPUTS_MANIFEST).write_text(json.dumps(man, indent=1))
