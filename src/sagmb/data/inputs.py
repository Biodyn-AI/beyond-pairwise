"""Reference inputs and source-file registry of the SAGMB analysis (pipeline stage ``inputs``).

Adapted from subproject 24 ``src/r2/build_annotators.py`` (frozen raw-input manifest, portable copies,
SHA-256-checked loading) and ``src/r2/build_cohorts.py`` (HGNC provenance).

References (``REFERENCES``)
---------------------------
Five licensed files live in ``data/sagmb/inputs/`` (``common.INPUTS``) and are kept out of git:

=========  ===============================================  ==============================================
key        file                                             content
=========  ===============================================  ==============================================
collectri  collectri_omnipath_2026-10-07.parquet            CollecTRI from the OmniPath web service
dorothea   dorothea_omnipath_AD_2026-01-08.parquet          DoRothEA levels A-D from OmniPath
trrust     trrust_rawdata.human.tsv                         TRRUST v2 raw human file
lambert    humantfs_lambert2018.csv                         Lambert et al. (2018) human TF list
hgnc       hgnc_complete_set_full.tsv                       HGNC complete set (with ensembl_gene_id)
=========  ===============================================  ==============================================

Each reference has two recorded hashes (fixed below in ``REFERENCES``):

* ``sha256``: the bytes of the reference copy (the subproject 24 file; cross-checked against subproject 24's
  ``data/r2/MANIFEST.sha256`` when that file is present);
* ``content_sha256``: the table it loads to (``table_sha256``: SHA-256 of a canonical CSV of the normalised table,
  columns and rows sorted, every cell as text).  It does not depend on the file format, the pandas / pyarrow
  version that wrote the file, or the row order, so a file obtained another way can still be checked.

``fetch`` installs each missing file from the first source that has it: the directories given with ``--from-dir``
(for example an extracted supporting archive), then the subproject 24 cache (``common.SP24_INPUTS``), then, with
``--download``, the upstream URL (urllib).  A file is installed when its bytes match ``sha256``
(``verified_by: sha256``) or, failing that, its table matches ``content_sha256`` (``verified_by: content``).  The
CollecTRI and DoRothEA downloads are TSV responses that are converted to zstd parquet (as subproject 24 did);
another pandas / pyarrow version writes other bytes than the reference copy, so these are accepted by content
(pyarrow 14.0.2 here, 22.0.0 in subproject 24).  The raw CollecTRI response is also compared with the raw TSV
that subproject 24 downloaded (``upstream_raw``); for DoRothEA the recorded raw file is the omnipath client's
pickle of that same TSV, so only the content check applies.  A
download that matches neither hash is kept as ``<file>.mismatch`` (``<file>.mismatch.tsv`` for the raw OmniPath
response) and not installed: OmniPath and HGNC serve their current release, so the recorded copies are needed to
reproduce the analysis; adopting a newer release is a post hoc change (new entry here plus a decision-log row).
Everything is recorded in ``inputs_manifest.json`` (``common.INPUTS_MANIFEST``, in git): file, sha256,
content_sha256, verified_by, bytes, n_rows, columns, upstream url, access date, how and from where it was obtained,
licence note, and its role in ``PRESPECIFIED['shared']``.  ``export`` writes the checked copies and a
``SHA256SUMS`` file to a directory (for a supporting archive, where the providers' terms allow).

Tabula Sapiens files (``common.TS_H5AD``)
-----------------------------------------
``h5ad`` registers each file: path, bytes, schema version, title, citation, the CELLxGENE dataset-version id
parsed from ``uns/citation``, n_obs and n_vars.  It reads only ``uns`` strings and the shapes of the ``obs`` /
``var`` indices (h5py), never ``X``.  SHA-256 is computed for files below 5 GB; larger files (the 19.8 GB immune
file) get ``"deferred_to": "extract"`` unless ``--hash`` is given; ``record_h5ad_sha256`` lets a later stage fill
the hash in.  A recorded hash is kept while the file's size and mtime are unchanged (``--rehash`` recomputes).

Checks and loaders
------------------
``verify`` recomputes the SHA-256 of every present reference (and, with ``--h5ad``, of every hashed h5ad file),
compares it with the manifest and exits non-zero on a mismatch or a stale entry (one that disagrees with
``REFERENCES`` or ``PRESPECIFIED``); it is what the ``inputs`` pipeline stage runs.  ``--content`` also recomputes
each table's content hash.  ``load_collectri``, ``load_dorothea``, ``load_trrust``, ``load_lambert``,
``load_hgnc``, ``lambert_tfs`` and ``ensembl_to_symbol`` assert the file hash against the manifest, and the
manifest entry against ``REFERENCES``, before reading.

Usage (from ``repo/``)::

    PYTHONPATH=src python -m sagmb.data.inputs fetch                      # copy from subproject 24, check, record
    PYTHONPATH=src python -m sagmb.data.inputs fetch --from-dir DIR       # ... from DIR first (e.g. an archive)
    PYTHONPATH=src python -m sagmb.data.inputs fetch --download           # also download files still missing
    PYTHONPATH=src python -m sagmb.data.inputs export --dest DIR          # checked copies + SHA256SUMS into DIR
    PYTHONPATH=src python -m sagmb.data.inputs h5ad                       # register TS files; sha256 below 5 GB
    PYTHONPATH=src python -m sagmb.data.inputs h5ad --hash                # sha256 of every file (immune: 19.8 GB)
    PYTHONPATH=src python -m sagmb.data.inputs verify                     # sha256 of every present reference
    PYTHONPATH=src python -m sagmb.data.inputs verify --content --h5ad    # ... + table hashes + hashed h5ad files
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from .. import common

OBTAINED_COPY = "copied from subproject 24 cache"
OBTAINED_DIR = "copied from a local directory (fetch --from-dir)"
OBTAINED_DOWNLOAD = "downloaded"
OBTAINED_PRESENT = "present in data/sagmb/inputs before fetch"
VERIFIED_BYTES = "sha256"            # bytes identical to the reference copy
VERIFIED_CONTENT = "content"         # other bytes, identical table (content_sha256)
H5AD_HASH_LIMIT = 5_000_000_000          # bytes; larger h5ad files are hashed with --hash or by the extract stage
ABOUT = ("Reference inputs and Tabula Sapiens source files of the SAGMB analysis. Written by "
         "'python -m sagmb.data.inputs fetch' and '... h5ad', checked by '... verify'. The reference files "
         "themselves are not in git (see README.md); paths starting with BW/ or EXT/ are relative to "
         "common.BW and common.EXT.")

# ----------------------------------------------------------------------------
# Reference specifications
# ----------------------------------------------------------------------------
# Upstream URLs as recorded by subproject 24 (OmniPath queries exactly as issued there)
COLLECTRI_URL = ("https://omnipathdb.org/interactions?datasets=collectri&genesymbols=1"
                 "&fields=sources,references,curation_effort,evidences,extra_attrs"
                 "&license=academic&organisms=9606")
DOROTHEA_URL = ("https://omnipathdb.org/interactions?datasets=dorothea&dorothea_levels=A%2CB%2CC%2CD"
                "&fields=curation_effort%2Cdorothea_chipseq%2Cdorothea_coexp%2Cdorothea_curated"
                "%2Cdorothea_level%2Cdorothea_tfbs%2Cevidences%2Creferences%2Csources"
                "&format=tsv&genesymbols=1&license=academic&organisms=9606")
TRRUST_URL = "https://www.grnpedia.org/trrust/data/trrust_rawdata.human.tsv"
HGNC_URL = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
# not recorded by subproject 24: the HumanTFs site's download link of the database extract v1.01
LAMBERT_URL = "http://humantfs.ccbr.utoronto.ca/download/v_1.01/DatabaseExtract_v_1.01.csv"

_OMNIPATH_LICENCE = ("OmniPath web service queried with license=academic (only records of resources whose licences "
                     "allow academic use); {res} and the resources it integrates keep their own terms. "
                     "Not redistributed in this repository.")

TRRUST_COLUMNS = ["tf", "target", "mode", "pmids"]   # the raw file has no header
OMNIPATH_FLAGS = ("is_directed", "is_stimulation", "is_inhibition", "consensus_direction",
                  "consensus_stimulation", "consensus_inhibition")
DOROTHEA_FLAGS = ("dorothea_curated", "dorothea_chipseq", "dorothea_tfbs", "dorothea_coexp")
DOROTHEA_LEVELS = ("A", "B", "C", "D")

# One spec per reference.  ``sha256``/``bytes``: the subproject 24 copy (data/r2/MANIFEST.sha256 there);
# ``content_sha256``: table_sha256 of what the loaders read (after _normalise with ``flags``); ``source``: path
# below common.SP24_INPUTS; ``reader``: how the loaders parse it; ``download``: how a fresh download is turned
# into the stored format; ``role_key``: path into PRESPECIFIED['shared'].
REFERENCES: dict[str, dict] = {
    "collectri": dict(
        file="collectri_omnipath_2026-10-07.parquet",
        source="annotator_raw/collectri_omnipath_2026-10-07.parquet",
        reader="parquet", format="parquet", flags=OMNIPATH_FLAGS,
        sha256="7961f048851df913f5f6e3407efd41db7b23e75181af8315cb547a56438b41a0", bytes=7548013,
        content_sha256="2cfe8597416b8d4dc2554718590a85e1d75cb436984ef36e8cc53850b576f20d",
        url=COLLECTRI_URL, access_date="2026-10-07", download="parquet_from_tsv",
        role_key=("reference_primary",),
        licence=_OMNIPATH_LICENCE.format(res="CollecTRI (Mueller-Dott et al. 2023)"),
        derivation=("zstd parquet export by subproject 24 (pandas 2.3.3, pyarrow 22.0.0) of the raw OmniPath TSV "
                    "in upstream_raw; loads to the identical table (object nulls as NaN). The raw TSV read with "
                    "pd.read_csv(sep='\\t', low_memory=False) has the same content_sha256 (checked 2026-10-26, "
                    "pandas 2.3.3, pyarrow 14.0.2)"),
        upstream_raw=dict(file="collectri_omnipath_2026-10-07.tsv", format="tsv", bytes=130888770,
                          sha256="1da794df613d7848397aed4383f272af5fe002f0ed5e81c380952a1dfd7a6870",
                          obtained="HTTP GET (urllib) by subproject 24 on 2026-10-07; server omnipath-server 0.1.5"),
    ),
    "dorothea": dict(
        file="dorothea_omnipath_AD_2026-01-08.parquet",
        source="annotator_raw/dorothea_omnipath_AD_2026-01-08.parquet",
        reader="parquet", format="parquet", flags=OMNIPATH_FLAGS + DOROTHEA_FLAGS,
        sha256="7b2c57600375332874d549b2d728de28163d1db55b504715da630d9729a183a6", bytes=4787900,
        content_sha256="c4bb71a372f465e12e96603a0833cd6484c77f48012b3b1f26c6c22a298584aa",
        url=DOROTHEA_URL, access_date="2026-01-08", download="parquet_from_tsv",
        role_key=("reference_sensitivities", 0),
        licence=_OMNIPATH_LICENCE.format(res="DoRothEA (Garcia-Alonso et al. 2019)"),
        derivation=("zstd parquet export by subproject 24 (pandas 2.3.3, pyarrow 22.0.0) of the pandas pickle in "
                    "upstream_raw; loads to the identical table (object nulls as NaN). The pickle, and a TSV written "
                    "from it and parsed as a download is, have the same content_sha256 (checked 2026-10-26, pandas "
                    "2.3.3, pyarrow 14.0.2)"),
        upstream_raw=dict(file="dorothea_omnipath_AD_2026-01-08.pickle", format="pickle", bytes=157206058,
                          sha256="9458b0c756cf9b7ea0bce0f6d6f3c45a2d28cccaa67f99cb2021db479f5f4319",
                          obtained=("omnipath Python client 1.0.12 cache entry of the request URL (cache key = md5 "
                                    "of the URL), file dated 2026-01-08"),
                          tsv_equivalent=("the client caches pd.read_csv(sep='\\t', header=0, low_memory=False) of "
                                          "the TSV served for the URL, before any dtype conversion (omnipath 1.0.12 "
                                          "Downloader.maybe_download), so a TSV download of the URL is checked by "
                                          "content_sha256; no raw TSV bytes were recorded")),
        note="levels A-D are also used to exclude known pairs from the matched controls (plan section 2)",
    ),
    "trrust": dict(
        file="trrust_rawdata.human.tsv", source="annotator_raw/trrust_rawdata.human.tsv",
        reader="trrust", format="tsv", flags=(),
        sha256="9b909319ccc8e36588b5a1bd3640e0dfba03936c6fc154cc4304d742bec11bed", bytes=297659,
        content_sha256="a3e4a944a132549bc2e234675923c5f5dede7237a55fd3a8fa3c4ef391918150",
        url=TRRUST_URL,
        access_date=("on or before 2026-01-11 (file mtime); remote file unchanged on 2026-10-07 (HTTP HEAD: "
                     "Last-Modified 2018-04-16, same length)"),
        download="bytes", role_key=("reference_sensitivities", 1),
        licence=("TRRUST v2 (Han et al. 2018), www.grnpedia.org/trrust; free for academic use per the site, no "
                 "open licence stated. Not redistributed in this repository."),
        note="byte copy of the TRRUST v2 raw file; no header (columns named tf, target, mode, pmids by the loader)",
    ),
    "lambert": dict(
        file="humantfs_lambert2018.csv", source="humantfs_lambert2018.csv",
        reader="csv", format="csv", flags=(),
        sha256="5438940ddef71b6fb8017af609e7599338159f47e2e03ca0439dc0711a8d4cc9", bytes=2107299,
        content_sha256="6b71b2a748b8b1ca87b64ae6151a30bc6d5c8e3d45c8446d61c1ec7ddb780919",
        url=LAMBERT_URL, access_date="on or before 2026-10-07 (mtime of the subproject 24 copy)",
        download="bytes", role_key=("tf_list",),
        licence=("Lambert et al. (2018) Cell 172:650-665, HumanTFs database extract v1.01 "
                 "(humantfs.ccbr.utoronto.ca); no open licence stated. Not redistributed in this repository."),
        note=("unnamed leading index column and CRLF line ends (a pandas to_csv of the extract); the loader and "
              "content_sha256 drop a leading unnamed column, so a download without it is checked by content. "
              "Byte identity with the file at the upstream URL has not been checked"),
    ),
    "hgnc": dict(
        file="hgnc_complete_set_full.tsv", source="hgnc_complete_set_full.tsv",
        reader="tsv_str", format="tsv", flags=(),
        sha256="b15593c3cd6ea098a61514cfbf8e950562df91e19dde09d14792b22ca16fed4c", bytes=17010315,
        content_sha256="fa86c8bab9168c81a32eb54d6da9a05f185778a89f742a2e93683373efa9988b",
        url=HGNC_URL,
        access_date=("2026-02-17 (download date recorded by subproject 24; latest date_modified in the file "
                     "2026-02-17)"),
        download="bytes", role_key=None,
        role_text=("gene identifiers: Ensembl gene id -> HGNC-approved symbol (common.ensembl_to_symbol), for "
                   "display and for joining the symbol-based references; no PRESPECIFIED key"),
        licence=("HGNC complete set (genenames.org); HGNC data are freely available (HGNC terms of use). Kept out "
                 "of git with the other inputs (17 MB)."),
    ),
}

TS_LICENCE = "CC BY 4.0 (Tabula Sapiens, distributed by CZ CELLxGENE Discover)"
H5AD_NOTES = {
    "immune_subset_20000": ("strict subset of the immune file (same uns and citation), not a CELLxGENE dataset "
                            "version of its own; unit-test fixtures and legacy reproductions only"),
}

_DATASET_VERSION = re.compile(r"Dataset Version:\s*(https?://datasets\.cellxgene\.cziscience\.com/"
                              r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\.h5ad)")
_COLLECTION = re.compile(r"collections/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})")
_DOI = re.compile(r"Publication:\s*https?://doi\.org/(\S+)")


class InputError(RuntimeError):
    """A reference could not be obtained or does not match its recorded hash."""


class InputHashError(ValueError):
    """A file's SHA-256 differs from the one in the manifest."""


# ----------------------------------------------------------------------------
# Manifest
# ----------------------------------------------------------------------------


def _manifest_path(path: Path | None = None) -> Path:
    return Path(path) if path is not None else common.INPUTS_MANIFEST


def read_manifest(path: Path | None = None) -> dict:
    p = _manifest_path(path)
    if not p.exists():
        return {"about": ABOUT, "references": {}, "h5ad": {}}
    return json.loads(p.read_text())


def _ordered(man: dict) -> dict:
    """Stable key order: the order of REFERENCES / TS_H5AD, then any other entries sorted."""
    def order(d: dict, first) -> dict:
        keys = [k for k in first if k in d] + sorted(k for k in d if k not in first)
        return {k: d[k] for k in keys}
    return {"about": ABOUT, "references": order(man.get("references", {}), REFERENCES),
            "h5ad": order(man.get("h5ad", {}), common.TS_H5AD)}


@contextmanager
def _manifest_update(path: Path | None = None):
    """Read-modify-write the manifest under an exclusive lock; written atomically when the block succeeds."""
    p = _manifest_path(path)
    common.ensure_dir(p.parent)
    with open(p.with_name(p.name + ".lock"), "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            man = read_manifest(p)
            yield man
            common.write_json(_ordered(man), p)
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _display_path(p: Path) -> str:
    """``EXT/...`` or ``BW/...`` (relative to common.EXT / common.BW) so that the manifest is machine-neutral."""
    p = Path(p)
    for label, root in (("EXT", common.EXT), ("BW", common.BW)):
        try:
            return f"{label}/{p.relative_to(root)}"
        except ValueError:
            pass
    return str(p)


def _role(spec: dict) -> dict:
    key = spec.get("role_key")
    if key is None:
        return {"prespecified_key": None, "value": spec["role_text"]}
    name, *idx = key
    value, label = common.PRESPECIFIED["shared"][name], f"shared.{name}"
    for i in idx:
        value, label = value[i], f"{label}[{i}]"
    return {"prespecified_key": label, "value": value}


def _h5ad_role(name: str) -> dict:
    return {"prespecified_key": f"shared.datasets.{name}",
            "value": common.PRESPECIFIED["shared"]["datasets"].get(name)}


# ----------------------------------------------------------------------------
# Parsing helpers shared by fetch and the loaders
# ----------------------------------------------------------------------------


def _to_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).astype(float) != 0
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def _normalise(df: pd.DataFrame, flags=()) -> pd.DataFrame:
    """Object-column nulls as NaN (parquet stores None) and OmniPath flag columns as bool."""
    df = df.reset_index(drop=True)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].where(df[c].notna(), np.nan)
    for f in flags:
        if f in df.columns:
            df[f] = _to_bool(df[f])
    return df


def _read_raw(spec: dict, path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    r = spec["reader"]
    if r == "parquet":
        return pd.read_parquet(path, columns=columns)
    if r == "trrust":
        return pd.read_csv(path, sep="\t", header=None, names=TRRUST_COLUMNS, dtype=str)
    if r == "csv":                        # a leading unnamed column is a pandas index (Lambert copy)
        df = pd.read_csv(path)
        if len(df.columns) and str(df.columns[0]).startswith("Unnamed: 0"):
            df = df.drop(columns=df.columns[0])
        return df
    if r == "tsv_str":
        return pd.read_csv(path, sep="\t", dtype=str, usecols=columns)
    raise ValueError(f"unknown reader {r!r}")


def _read_omnipath_tsv(path: Path) -> pd.DataFrame:
    """An OmniPath TSV response as subproject 24 (and the omnipath client) parsed it; object nulls as NaN."""
    return _normalise(pd.read_csv(path, sep="\t", header=0, low_memory=False))


def _cell(v) -> str:
    """Canonical text of one cell: missing -> '', bool -> '0'/'1', integral numbers without a decimal point."""
    if v is None or v is pd.NA or v is pd.NaT:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if f != f:
            return ""
        return str(int(f)) if f.is_integer() else repr(f)
    return str(v)


def table_sha256(df: pd.DataFrame) -> str:
    """SHA-256 of a canonical CSV of ``df``: header of the sorted column names, then every row (cells as in
    ``_cell``, columns in that order) with the rows sorted; csv module, minimal quoting, '\\n' line ends.

    The hash identifies the table, not the file: it is the same for a parquet, TSV or pickle that load to the
    same values, whatever wrote them and in whatever row order.
    """
    names = [str(c) for c in df.columns]
    if len(set(names)) != len(names):
        raise ValueError("duplicate column names")
    cols = sorted(names)
    pos = {n: i for i, n in enumerate(names)}
    values = [[_cell(v) for v in df.iloc[:, pos[c]].tolist()] for c in cols]
    rows = sorted(zip(*values)) if values else []
    h, buf = hashlib.sha256(), io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for i, row in enumerate(rows, 1):
        w.writerow(row)
        if i % 20000 == 0:
            h.update(buf.getvalue().encode("utf-8"))
            buf.seek(0)
            buf.truncate()
    h.update(buf.getvalue().encode("utf-8"))
    return h.hexdigest()


def _content_sha256(spec: dict, path: Path) -> str:
    """``table_sha256`` of reference file ``path`` as its loader reads it (flags as bool, object nulls as NaN)."""
    return table_sha256(_normalise(_read_raw(spec, path), spec.get("flags", ())))


def noncomplex_mask(df: pd.DataFrame) -> pd.Series:
    """True for OmniPath records whose source and target are single proteins (UniProt field not 'COMPLEX:...')."""
    m = pd.Series(True, index=df.index)
    for c in ("source", "target"):
        if c in df.columns:
            m &= ~df[c].astype(str).str.startswith("COMPLEX:")
    return m


def best_level(levels: pd.Series) -> pd.Series:
    """Best (alphabetically first) DoRothEA confidence level of each record; 'B;D' -> 'B'."""
    return levels.astype(str).str.split(";").map(lambda xs: min(x.strip() for x in xs))


def _summary(key: str, df: pd.DataFrame) -> dict:
    """Small marginal counts of a reference, recorded in the manifest and re-checked by the data tests."""
    if key == "collectri":
        nc = df[noncomplex_mask(df)]
        return {"n_noncomplex_rows": int(len(nc)),
                "n_noncomplex_symbol_pairs": int(len(nc[["source_genesymbol", "target_genesymbol"]].drop_duplicates()))}
    if key == "dorothea":
        d = _normalise(df[["dorothea_level", "dorothea_coexp"]], DOROTHEA_FLAGS)
        b = best_level(d["dorothea_level"])
        return {"n_rows_by_best_level": {k: int(v) for k, v in b.value_counts().sort_index().items()},
                "n_rows_coexp_flag_by_best_level": {k: int(v) for k, v in
                                                    b[d["dorothea_coexp"]].value_counts().sort_index().items()}}
    if key == "trrust":
        return {"n_symbol_pairs": int(len(df[["tf", "target"]].drop_duplicates()))}
    if key == "lambert":
        return {"n_is_tf_yes": int((df["Is TF?"].astype(str).str.strip().str.lower() == "yes").sum())}
    if key == "hgnc":
        return {"n_with_ensembl_gene_id": int(df["ensembl_gene_id"].notna().sum())}
    return {}


# ----------------------------------------------------------------------------
# fetch
# ----------------------------------------------------------------------------


def sp24_recorded_hashes() -> dict:
    """SHA-256 per path below common.SP24_INPUTS as recorded in subproject 24's data/r2/MANIFEST.sha256
    and in the ``portable`` entries of its annotator_raw_inputs.json ({} when neither is present)."""
    out: dict[str, set] = {}
    man = common.SP24_INPUTS.parent / "MANIFEST.sha256"
    if man.exists():
        for line in man.read_text().splitlines():
            parts = line.split(None, 1)
            if len(parts) == 2 and parts[1].strip().startswith("inputs/"):
                out.setdefault(parts[1].strip()[len("inputs/"):], set()).add(parts[0])
    js = common.SP24_INPUTS / "annotator_raw_inputs.json"
    if js.exists():
        for e in json.loads(js.read_text()).get("inputs", {}).values():
            port = e.get("portable") or {}
            if port.get("path", "").startswith("data/r2/inputs/"):
                out.setdefault(port["path"][len("data/r2/inputs/"):], set()).add(port["sha256"])
    return out


def _verify_file(spec: dict, path: Path) -> str:
    """How ``path`` matches the reference copy (VERIFIED_BYTES or VERIFIED_CONTENT); InputError when it does not."""
    h = common.sha256_file(path)
    if h == spec["sha256"]:
        return VERIFIED_BYTES
    try:
        c = _content_sha256(spec, path)
    except Exception as err:                    # not readable in the stored format
        raise InputError(f"sha256 {h[:12]} != recorded {spec['sha256'][:12]} and the file is not readable as "
                         f"{spec['format']} ({err!r})") from err
    if c == spec["content_sha256"]:
        return VERIFIED_CONTENT
    raise InputError(f"sha256 {h[:12]} != recorded {spec['sha256'][:12]} and table content_sha256 {c[:12]} != "
                     f"recorded {spec['content_sha256'][:12]}")


def _install(key: str, spec: dict, src: Path, dst: Path) -> str:
    """Copy ``src`` to ``dst`` when its bytes or its table match the reference copy; return how it matched."""
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    try:
        how = _verify_file(spec, tmp)
    except InputError as err:
        tmp.unlink()
        raise InputError(f"{key}: {src} not installed: {err}") from err
    os.replace(tmp, dst)
    return how


def _download(url: str, dest: Path) -> dict:
    """Stream ``url`` into ``dest``; return the response metadata.  Replaced by a stub in the tests."""
    import urllib.request
    tmp = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=1800) as r, open(tmp, "wb") as fh:
            shutil.copyfileobj(r, fh, 1 << 20)
            info = {"status": r.status, "last_modified": r.headers.get("Last-Modified"),
                    "content_length": r.headers.get("Content-Length")}
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, dest)
    return info


def _download_checked(key: str, spec: dict, dst: Path) -> dict:
    """Download ``spec['url']``, check it and install it as ``dst``; return the download record.

    An OmniPath TSV response (``parquet_from_tsv``) is compared byte for byte with ``upstream_raw`` when that was
    a TSV, parsed as subproject 24 parsed it and accepted when its table matches ``content_sha256``; it is then
    stored as zstd parquet and the stored file is checked again.  Any other download is installed as served when
    its bytes or its table match.  A failing download is kept as ``<file>.mismatch`` (the raw OmniPath response as
    ``<file>.mismatch.tsv``) and not installed.
    """
    raw = dst.with_name(dst.name + ".download")
    info = {"url": spec["url"], "date": dt.date.today().isoformat(), **_download(spec["url"], raw)}
    info.update(raw_sha256=common.sha256_file(raw), raw_bytes=raw.stat().st_size)
    if spec["download"] != "parquet_from_tsv":
        try:
            info["verified_by"] = _verify_file(spec, raw)
        except InputError as err:
            bad = dst.with_name(dst.name + ".mismatch")
            os.replace(raw, bad)
            raise InputError(f"{key}: the download does not match the reference copy ({err}); kept as {bad.name} "
                             "and not installed (the service now serves a different file; the recorded copy is "
                             "needed to reproduce the analysis)") from err
        os.replace(raw, dst)
        return info
    import pyarrow
    up = spec.get("upstream_raw") or {}
    info["raw_matches_upstream_raw"] = (info["raw_sha256"] == up.get("sha256")) if up.get("format") == "tsv" else None
    bad = dst.with_name(dst.name + ".mismatch.tsv")
    try:
        df = _read_omnipath_tsv(raw)
        c = table_sha256(_normalise(df, spec.get("flags", ())))
    except Exception as err:
        os.replace(raw, bad)
        raise InputError(f"{key}: the download is not a readable TSV ({err!r}); kept as {bad.name}") from err
    info.update(n_rows=int(len(df)), content_sha256=c)
    if c != spec["content_sha256"]:
        os.replace(raw, bad)
        raise InputError(f"{key}: the downloaded table ({len(df)} rows, content_sha256 {c[:12]}) differs from the "
                         f"recorded one ({spec['content_sha256'][:12]}); raw response kept as {bad.name} and not "
                         "installed (the service now serves another release; the recorded copy is needed to "
                         "reproduce the analysis)")
    cand = dst.with_name(dst.name + ".candidate")
    try:
        df.to_parquet(cand, index=False, compression="zstd")
        info["verified_by"] = _verify_file(spec, cand)     # the stored parquet, read back
    except Exception as err:
        cand.unlink(missing_ok=True)
        os.replace(raw, bad)
        raise InputError(f"{key}: the parquet written from the download does not read back to the recorded "
                         f"table ({err}); raw response kept as {bad.name}") from err
    info["converted"] = f"zstd parquet (pandas {pd.__version__}, pyarrow {pyarrow.__version__})"
    raw.unlink()
    os.replace(cand, dst)
    return info


def _fetch_one(key: str, spec: dict, download: bool, recorded: dict,
               from_dirs: tuple[Path, ...] = ()) -> tuple[str, dict]:
    """Make reference ``key`` present and verified; return (action, origin record)."""
    rec = recorded.get(spec["source"], set())
    if rec and rec != {spec["sha256"]}:
        raise InputError(f"{key}: subproject 24 records {sorted(h[:12] for h in rec)} for {spec['source']}, this "
                         f"module {spec['sha256'][:12]}; update REFERENCES deliberately")
    dst = common.INPUTS / spec["file"]
    if dst.exists():
        try:
            how = _verify_file(spec, dst)
        except InputError as err:
            raise InputError(f"{key}: {dst.name} does not match the reference copy ({err}); remove it and rerun "
                             "fetch") from err
        return "present", {"verified_by": how}
    common.ensure_dir(dst.parent)
    sources = [(Path(d) / name, OBTAINED_DIR) for d in from_dirs
               for name in dict.fromkeys([spec["file"], Path(spec["source"]).name])]
    sources.append((common.SP24_INPUTS / spec["source"], OBTAINED_COPY))
    for src, obtained in sources:
        if src.is_file():
            how = _install(key, spec, src, dst)
            access = spec["access_date"]
            return "copied", {"obtained": obtained, "source": _display_path(src), "access_date": access,
                              "verified_by": how}
    if not download:
        raise InputError(f"{key}: {spec['file']} is missing and there is no copy at "
                         f"{', '.join(str(s) for s, _ in sources)}; rerun with --from-dir DIR or --download")
    info = _download_checked(key, spec, dst)
    return "downloaded", {"obtained": OBTAINED_DOWNLOAD, "source": spec["url"], "access_date": info["date"],
                          "verified_by": info["verified_by"], "download": info}


def _reference_entry(key: str, spec: dict, prev: dict | None, action: str, origin: dict) -> dict:
    path = common.INPUTS / spec["file"]
    sha = common.sha256_file(path)
    df = _read_raw(spec, path)
    content = table_sha256(_normalise(df, spec.get("flags", ())))
    same = bool(prev) and prev.get("sha256") == sha
    today = dt.date.today().isoformat()
    if action == "present":                     # keep where an unchanged file came from
        keep = ("obtained", "source", "access_date", "download")
        origin = ({**{k: prev[k] for k in keep if k in prev}, **origin} if same else
                  {"obtained": OBTAINED_PRESENT, "source": None, "access_date": spec["access_date"], **origin})
    e = {"file": spec["file"], "sha256": sha, "content_sha256": content, "verified_by": origin["verified_by"],
         "bytes": path.stat().st_size, "n_rows": int(len(df)), "format": spec["format"],
         "columns": [str(c) for c in df.columns], "url": spec["url"], "access_date": origin["access_date"],
         "obtained": origin["obtained"], "source": origin.get("source"),
         "sha256_recorded_by_sp24": spec["sha256"], "content_sha256_recorded": spec["content_sha256"],
         "licence": spec["licence"], "role": _role(spec), "summary": _summary(key, df)}
    if content != spec["content_sha256"]:
        # only possible for byte-identical files: the bytes decide, the note records the parse difference
        e["content_note"] = (f"table content_sha256 differs from REFERENCES under pandas {pd.__version__}; the "
                             "bytes are identical to the reference copy")
    for k in ("derivation", "upstream_raw", "note"):
        if spec.get(k):
            e[k] = spec[k]
    if origin.get("download"):
        e["download"] = origin["download"]
    e["registered"] = prev.get("registered", today) if same else today
    return e


def fetch(download: bool = False, keys=None, from_dirs=()) -> list[dict]:
    """Install (copy or download) every reference, check it and record it; one result row per reference."""
    recorded = sp24_recorded_hashes()
    dirs = tuple(Path(d) for d in from_dirs)
    results = []
    with _manifest_update() as man:
        refs = man.setdefault("references", {})
        for key in keys or REFERENCES:
            spec = REFERENCES[key]
            try:
                action, origin = _fetch_one(key, spec, download, recorded, dirs)
                e = _reference_entry(key, spec, refs.get(key), action, origin)
                refs[key] = e
                detail = f"{action} (verified by {e['verified_by']}): {spec['file']}"
                results.append({"key": key, "status": "ok",
                                "detail": detail + ("; " + e["content_note"] if "content_note" in e else "")})
            except (InputError, OSError) as err:
                results.append({"key": key, "status": "failed", "detail": str(err)})
    return results


def export(dest: Path, keys=None) -> list[dict]:
    """Copy the checked reference files to ``dest`` and write ``dest/SHA256SUMS`` (``sha256sum -c`` format).

    For a supporting archive; ``fetch --from-dir`` installs from such a directory.  Whether a file may be
    deposited depends on its provider's terms (``licence`` in REFERENCES); this function does not decide that.
    """
    dest = common.ensure_dir(Path(dest))
    results, sums = [], {}
    for key in keys or REFERENCES:
        spec = REFERENCES[key]
        try:
            p = checked_path(key)
            sha = read_manifest()["references"][key]["sha256"]
            q = dest / spec["file"]
            if q.exists() and common.sha256_file(q) != sha:
                raise InputError(f"{q} exists with other content; not overwritten")
            if not q.exists():
                tmp = q.with_name(q.name + ".part")
                shutil.copyfile(p, tmp)
                os.replace(tmp, q)
            sums[spec["file"]] = sha
            results.append({"key": key, "status": "ok", "detail": f"{q.name} sha256 {sha[:12]}"})
        except (InputError, InputHashError, KeyError, OSError) as err:
            results.append({"key": key, "status": "failed", "detail": str(err)})
    old = dest / "SHA256SUMS"
    if old.exists():                            # keep the sums of files exported earlier
        for line in old.read_text().splitlines():
            parts = line.split(None, 1)
            if len(parts) == 2 and parts[1].strip() not in sums:
                sums[parts[1].strip()] = parts[0]
    lines = [f"{h}  {f}" for f, h in sorted(sums.items())]
    tmp = old.with_name(old.name + ".part")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""))
    os.replace(tmp, old)
    return results


# ----------------------------------------------------------------------------
# Tabula Sapiens h5ad registry
# ----------------------------------------------------------------------------


def parse_citation(citation: str) -> dict:
    """CELLxGENE dataset-version id and URL, collection id and publication DOI from an ``uns/citation`` string."""
    m = _DATASET_VERSION.search(citation or "")
    if m is None:
        raise ValueError(f"no CELLxGENE 'Dataset Version' URL in citation {citation!r}")
    c, d = _COLLECTION.search(citation), _DOI.search(citation)
    return {"dataset_version_id": m.group(2), "dataset_version_url": m.group(1),
            "collection_id": c.group(1) if c else None, "publication_doi": d.group(1) if d else None}


def _h5_str(node) -> str | None:
    v = node[()]
    if isinstance(v, np.ndarray):
        v = v.item() if v.size == 1 else v.tolist()
    if isinstance(v, bytes):
        v = v.decode("utf-8")
    return None if v is None else str(v)


def _index_len(group) -> int:
    """Number of rows of an AnnData obs/var dataframe from the shape of its index (no data read)."""
    import h5py
    if isinstance(group, h5py.Dataset):        # legacy structured-array encoding
        return int(group.shape[0])
    idx = group.attrs.get("_index", "_index")
    idx = idx.decode() if isinstance(idx, bytes) else str(idx)
    node = group[idx]
    if isinstance(node, h5py.Group):            # categorical index
        node = node["codes"]
    return int(node.shape[0])


def h5ad_metadata(path: Path) -> dict:
    """uns strings, obs/var sizes, layer names and the parsed citation of an h5ad file; ``X`` is never opened."""
    import h5py
    with h5py.File(path, "r") as f:
        uns = f["uns"]
        meta = {k: (_h5_str(uns[k]) if k in uns else None)
                for k in ("schema_version", "title", "citation", "organism")}
        meta["n_obs"] = _index_len(f["obs"])
        meta["n_vars"] = _index_len(f["var"])
        meta["raw_n_vars"] = _index_len(f["raw"]["var"]) if "raw" in f and "var" in f["raw"] else None
        meta["layers"] = sorted(f["layers"].keys()) if "layers" in f else []
    meta.update(parse_citation(meta["citation"]))
    return meta


def _mtime(st: os.stat_result) -> str:
    """mtime in UTC, so that the unchanged-file test does not depend on the machine's time zone."""
    return dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc).isoformat(timespec="seconds")


def _h5ad_entry(name: str, p: Path, prev: dict | None, hash_all: bool, rehash: bool, hash_limit: int) -> dict:
    st = p.stat()
    meta = h5ad_metadata(p)
    if meta["collection_id"] != common.CELLXGENE_COLLECTION:
        raise ValueError(f"{name}: collection {meta['collection_id']} != {common.CELLXGENE_COLLECTION}")
    if meta["publication_doi"] != common.TS_PUBLICATION_DOI:
        raise ValueError(f"{name}: publication DOI {meta['publication_doi']} != {common.TS_PUBLICATION_DOI}")
    same = bool(prev) and prev.get("bytes") == st.st_size and prev.get("mtime") == _mtime(st)
    today = dt.date.today().isoformat()
    e = {"path": _display_path(p), "exists": True, "bytes": st.st_size, "mtime": _mtime(st),
         "schema_version": meta["schema_version"], "title": meta["title"], "citation": meta["citation"],
         "dataset_version_id": meta["dataset_version_id"], "dataset_version_url": meta["dataset_version_url"],
         "collection_id": meta["collection_id"], "publication_doi": meta["publication_doi"],
         "organism": meta["organism"], "n_obs": meta["n_obs"], "n_vars": meta["n_vars"],
         "raw_n_vars": meta["raw_n_vars"], "layers": meta["layers"], "role": _h5ad_role(name),
         "licence": TS_LICENCE}
    if name in H5AD_NOTES:
        e["note"] = H5AD_NOTES[name]
    had = same and bool(prev.get("sha256"))
    if had and not rehash:
        e.update(sha256=prev["sha256"], hashed_on=prev.get("hashed_on"), hashed_by=prev.get("hashed_by"))
    elif hash_all or st.st_size < hash_limit or had:
        e.update(sha256=common.sha256_file(p), hashed_on=today, hashed_by="sagmb.data.inputs h5ad")
    else:
        e.update(sha256=None, deferred_to="extract")
    e["registered"] = prev.get("registered", today) if same else today
    return e


def register_h5ad(names=None, hash_all: bool = False, rehash: bool = False,
                  hash_limit: int = H5AD_HASH_LIMIT) -> list[dict]:
    """Register the Tabula Sapiens files of common.TS_H5AD; a missing file keeps its earlier entry."""
    results = []
    with _manifest_update() as man:
        reg = man.setdefault("h5ad", {})
        for name in names or common.TS_H5AD:
            p = Path(common.TS_H5AD[name])
            prev = reg.get(name)
            if not p.exists():
                if prev is None:
                    reg[name] = {"path": _display_path(p), "exists": False, "role": _h5ad_role(name)}
                results.append({"key": name, "status": "missing",
                                "detail": f"{p} not found" + ("; earlier entry kept" if prev else "")})
                continue
            try:
                e = _h5ad_entry(name, p, prev, hash_all, rehash, hash_limit)
                reg[name] = e
                results.append({"key": name, "status": "ok",
                                "detail": f"{e['dataset_version_id']} n_obs={e['n_obs']} sha256="
                                          f"{(e['sha256'] or 'deferred')[:12]}"})
            except (OSError, KeyError, ValueError) as err:
                results.append({"key": name, "status": "failed", "detail": repr(err)})
    return results


def record_h5ad_sha256(name: str, sha256: str, hashed_by: str = "extract") -> dict:
    """Fill in a deferred h5ad hash (e.g. computed by the extract stage); the file must be unchanged since
    registration, and an existing different hash is an error."""
    p = Path(common.TS_H5AD[name])
    with _manifest_update() as man:
        e = man.get("h5ad", {}).get(name)
        if not e or not e.get("exists"):
            raise KeyError(f"{name} is not registered; run: python -m sagmb.data.inputs h5ad")
        st = p.stat()
        if st.st_size != e["bytes"] or _mtime(st) != e["mtime"]:
            raise InputHashError(f"{name}: file changed since registration (size/mtime); re-register it first")
        if e.get("sha256") and e["sha256"] != sha256:
            raise InputHashError(f"{name}: recorded sha256 {e['sha256'][:12]} != {sha256[:12]}")
        e.pop("deferred_to", None)
        e.update(sha256=sha256, hashed_on=dt.date.today().isoformat(), hashed_by=hashed_by)
    return e


# ----------------------------------------------------------------------------
# verify
# ----------------------------------------------------------------------------
FAILING = {"mismatch", "stale", "unregistered"}


def _entry_problem(spec: dict, e: dict) -> str | None:
    """Why manifest entry ``e`` no longer describes reference ``spec`` (None when it does).

    An entry verified by bytes must carry the reference copy's sha256; one verified by content (other bytes,
    e.g. a converted download) must carry the recorded content_sha256.
    """
    if e.get("file") != spec["file"]:
        return f"manifest file {e.get('file')} != REFERENCES {spec['file']}"
    how = e.get("verified_by", VERIFIED_BYTES)
    if how == VERIFIED_BYTES:
        if e.get("sha256") != spec["sha256"]:
            return f"manifest sha256 {str(e.get('sha256'))[:12]} != REFERENCES {spec['sha256'][:12]}"
    elif how == VERIFIED_CONTENT:
        if e.get("content_sha256") != spec["content_sha256"]:
            return (f"manifest content_sha256 {str(e.get('content_sha256'))[:12]} != REFERENCES "
                    f"{spec['content_sha256'][:12]}")
    else:
        return f"unknown verified_by {how!r}"
    return None


def verify(h5ad: bool = False, require_all: bool = False, content: bool = False) -> dict:
    """Recompute the SHA-256 of every present reference (and hashed h5ad file) and compare with the manifest.

    ``content`` also recomputes each reference's table hash and compares it with REFERENCES.  Row statuses: ok,
    mismatch, stale (manifest disagrees with REFERENCES or PRESPECIFIED), unregistered, missing (fails only with
    ``require_all``), deferred (h5ad without a recorded hash).
    """
    man = read_manifest()
    rows = []
    refs = man.get("references", {})
    for key, spec in REFERENCES.items():
        e = refs.get(key)
        if e is None:
            rows.append(("reference", key, "unregistered", "not in the manifest; run fetch"))
            continue
        why = _entry_problem(spec, e)
        if why:
            rows.append(("reference", key, "stale", why + "; rerun fetch"))
            continue
        if e.get("role") != _role(spec):
            rows.append(("reference", key, "stale", "role differs from PRESPECIFIED; rerun fetch"))
            continue
        p = common.INPUTS / e["file"]
        how = e.get("verified_by", VERIFIED_BYTES)
        if not p.exists():
            rows.append(("reference", key, "missing", f"{e['file']} not present"))
        elif p.stat().st_size != e["bytes"]:
            rows.append(("reference", key, "mismatch", f"{p.stat().st_size} bytes != {e['bytes']}"))
        else:
            h = common.sha256_file(p)
            if h != e["sha256"]:
                rows.append(("reference", key, "mismatch", f"sha256 {h[:12]} != {e['sha256'][:12]}"))
                continue
            detail = f"sha256 {h[:12]} (verified by {how})"
            if content:
                c = _content_sha256(spec, p)
                if c != spec["content_sha256"]:
                    rows.append(("reference", key, "mismatch",
                                 f"{detail}; content_sha256 {c[:12]} != {spec['content_sha256'][:12]}"))
                    continue
                detail += f"; content_sha256 {c[:12]}"
            rows.append(("reference", key, "ok", detail))
    for key in sorted(set(refs) - set(REFERENCES)):
        rows.append(("reference", key, "stale", "in the manifest but not in REFERENCES"))
    if h5ad:
        reg = man.get("h5ad", {})
        for name in common.TS_H5AD:
            e = reg.get(name)
            if e is None or not e.get("exists"):
                rows.append(("h5ad", name, "unregistered", "not registered; run h5ad"))
                continue
            if e.get("role") != _h5ad_role(name):
                rows.append(("h5ad", name, "stale", "role differs from PRESPECIFIED['shared']['datasets']"))
                continue
            p = Path(common.TS_H5AD[name])
            if not p.exists():
                rows.append(("h5ad", name, "missing", f"{p} not found"))
            elif p.stat().st_size != e["bytes"]:
                rows.append(("h5ad", name, "mismatch", f"{p.stat().st_size} bytes != {e['bytes']}"))
            elif not e.get("sha256"):
                rows.append(("h5ad", name, "deferred", f"no recorded sha256 (deferred_to {e.get('deferred_to')})"))
            else:
                h = common.sha256_file(p)
                rows.append(("h5ad", name, "ok" if h == e["sha256"] else "mismatch",
                             f"sha256 {h[:12]}" + ("" if h == e["sha256"] else f" != {e['sha256'][:12]}")))
    out = [dict(kind=k, key=n, status=s, detail=d) for k, n, s, d in rows]
    bad = FAILING | ({"missing"} if require_all else set())
    return {"ok": not any(r["status"] in bad for r in out), "rows": out}


# ----------------------------------------------------------------------------
# Hash-checked loaders
# ----------------------------------------------------------------------------


def checked_path(key: str, path: Path | None = None) -> Path:
    """Path of reference ``key`` (default ``common.INPUTS / <manifest file>``) after asserting its SHA-256 against
    the manifest and the manifest entry against REFERENCES."""
    e = read_manifest().get("references", {}).get(key)
    if e is None:
        raise KeyError(f"{key!r} is not in {common.INPUTS_MANIFEST.name}; run: python -m sagmb.data.inputs fetch")
    spec = REFERENCES.get(key)
    why = _entry_problem(spec, e) if spec is not None else "not in REFERENCES"
    if why:
        raise InputHashError(f"{key}: stale manifest entry ({why}); run: python -m sagmb.data.inputs fetch")
    p = Path(path) if path is not None else common.INPUTS / e["file"]
    if p.name != e["file"]:
        raise InputHashError(f"{key}: {p.name} is not the registered file {e['file']}")
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run: python -m sagmb.data.inputs fetch")
    h = common.sha256_file(p)
    if h != e["sha256"]:
        raise InputHashError(f"{key}: {p.name} has sha256 {h[:12]} != manifest {e['sha256'][:12]}")
    return p


def load_collectri(non_complex: bool = True, columns: list[str] | None = None) -> pd.DataFrame:
    """CollecTRI records (OmniPath 2026-10-07), flags as bool; ``non_complex`` drops 'COMPLEX:' endpoints.

    Records, not pairs: a symbol pair can occur on several records (UniProt isoforms of the target).
    """
    p = checked_path("collectri")
    read = None if columns is None else list(dict.fromkeys([*columns, *(("source", "target") if non_complex else ())]))
    df = _normalise(_read_raw(REFERENCES["collectri"], p, read), OMNIPATH_FLAGS)
    if non_complex:
        df = df[noncomplex_mask(df)].reset_index(drop=True)
    return df if columns is None else df[list(columns)]


def load_dorothea(levels=DOROTHEA_LEVELS, exclude_coexp: bool = False,
                  columns: list[str] | None = None) -> pd.DataFrame:
    """DoRothEA records (OmniPath 2026-01-08) whose best confidence level is in ``levels``.

    Adds ``dorothea_best_level``; ``exclude_coexp`` drops every record with the ``dorothea_coexp`` flag.
    """
    lv = {str(x).strip().upper() for x in levels}
    if not lv or not lv <= set(DOROTHEA_LEVELS):
        raise ValueError(f"levels must be a non-empty subset of {DOROTHEA_LEVELS}, got {levels!r}")
    p = checked_path("dorothea")
    read = None if columns is None else list(dict.fromkeys([*columns, "dorothea_level", "dorothea_coexp"]))
    df = _normalise(_read_raw(REFERENCES["dorothea"], p, read), OMNIPATH_FLAGS + DOROTHEA_FLAGS)
    df["dorothea_best_level"] = best_level(df["dorothea_level"])
    keep = df["dorothea_best_level"].isin(lv)
    if exclude_coexp:
        keep &= ~df["dorothea_coexp"]
    df = df[keep].reset_index(drop=True)
    return df if columns is None else df[list(dict.fromkeys([*columns, "dorothea_best_level"]))]


def load_trrust() -> pd.DataFrame:
    """TRRUST v2 raw human rows: tf, target, mode (Activation / Repression / Unknown), pmids (';'-separated)."""
    return _read_raw(REFERENCES["trrust"], checked_path("trrust"))


def load_lambert() -> pd.DataFrame:
    """The Lambert et al. (2018) table (leading index column dropped)."""
    return _read_raw(REFERENCES["lambert"], checked_path("lambert", common.LAMBERT_TF))


def load_hgnc(usecols: list[str] | None = None) -> pd.DataFrame:
    """HGNC complete set, all columns as str."""
    return _read_raw(REFERENCES["hgnc"], checked_path("hgnc", common.HGNC_FULL), usecols)


def lambert_tfs() -> frozenset:
    """``common.lambert_tfs()`` (Ensembl ids of 'Is TF?' == 'Yes') after the hash check of its file."""
    checked_path("lambert", common.LAMBERT_TF)
    return common.lambert_tfs()


def ensembl_to_symbol() -> dict:
    """``common.ensembl_to_symbol()`` after the hash check of its file."""
    checked_path("hgnc", common.HGNC_FULL)
    return common.ensembl_to_symbol()


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def _print(rows: list[dict]) -> None:
    for r in rows:
        print(f"{r['status']:<12} {r.get('kind', ''):<9} {r['key']:<20} {r['detail']}", flush=True)


def main(argv=None) -> int:
    for v in common.THREAD_VARS:     # takes effect for libraries loaded later (pyarrow)
        os.environ.setdefault(v, str(common.PRESPECIFIED["shared"]["threads_per_process"]))
    ap = argparse.ArgumentParser(prog="python -m sagmb.data.inputs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="install the references (--from-dir, subproject 24 cache, --download), "
                                     "check sha256 or table content, record")
    f.add_argument("--from-dir", nargs="+", default=[], metavar="DIR",
                   help="directories searched first for the reference files (e.g. an extracted supporting archive)")
    f.add_argument("--download", action="store_true", help="download files still missing (urllib)")
    f.add_argument("--only", nargs="+", choices=list(REFERENCES))
    x = sub.add_parser("export", help="copy the checked reference files and a SHA256SUMS file to a directory")
    x.add_argument("--dest", required=True, type=Path)
    x.add_argument("--only", nargs="+", choices=list(REFERENCES))
    h = sub.add_parser("h5ad", help="register the Tabula Sapiens files (never reads X)")
    h.add_argument("--hash", action="store_true", help=f"hash every file (default: below {H5AD_HASH_LIMIT} bytes)")
    h.add_argument("--rehash", action="store_true", help="recompute hashes even if size and mtime are unchanged")
    h.add_argument("--only", nargs="+", choices=list(common.TS_H5AD))
    v = sub.add_parser("verify", help="recompute sha256 and compare with the manifest")
    v.add_argument("--h5ad", action="store_true", help="also the hashed h5ad files")
    v.add_argument("--content", action="store_true", help="also recompute each table's content_sha256")
    v.add_argument("--require-all", action="store_true", help="a missing file is a failure")
    a = ap.parse_args(argv)
    if a.cmd in ("fetch", "export", "h5ad"):
        if a.cmd == "fetch":
            res = fetch(download=a.download, keys=a.only, from_dirs=a.from_dir)
        elif a.cmd == "export":
            res = export(a.dest, keys=a.only)
        else:
            res = register_h5ad(names=a.only, hash_all=a.hash, rehash=a.rehash)
        _print(res)
        return 0 if all(r["status"] == "ok" for r in res) else 1
    if a.cmd == "verify":
        res = verify(h5ad=a.h5ad, require_all=a.require_all, content=a.content)
        _print(res["rows"])
        print("inputs OK" if res["ok"] else "inputs FAILED", flush=True)
        return 0 if res["ok"] else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
