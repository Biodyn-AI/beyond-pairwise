"""Decision-log rows of the reference-input registry (module ``inputs``, ``sagmb.data.inputs``): implementation
choices that do not depend on any result.

    python -m sagmb.decisions write inputs
"""
from __future__ import annotations

DATE = "2026-10-26"
SRC = "src/sagmb/data/inputs.py"

DESIGN = [
    ("inputs_copies_out_of_git", "The five reference files (CollecTRI, DoRothEA A-D, TRRUST v2, Lambert TF list, "
     "HGNC complete set) are copied from the subproject 24 cache into data/sagmb/inputs/ and kept out of git; "
     "data/sagmb/inputs/inputs_manifest.json (in git) records file, SHA-256, bytes, rows, upstream URL, access "
     "date, origin, licence note and PRESPECIFIED role of each",
     f"{SRC} fetch; plan section 5; g0_repository"),
    ("inputs_sha256_lock", "Every installed reference is checked against REFERENCES: by the SHA-256 of the "
     "subproject 24 copy (data/r2/MANIFEST.sha256 there) or, when its bytes differ, by content_sha256 (SHA-256 of a "
     "canonical sorted CSV of the normalised table, table_sha256); every loader asserts the file hash against the "
     "manifest and the manifest entry against REFERENCES before reading; the 'inputs' pipeline stage recomputes all "
     "file hashes (verify; --content also the table hashes) and fails on a mismatch",
     f"{SRC} verify, checked_path, table_sha256"),
    ("inputs_download_mismatch", "fetch --download installs a download only when its bytes match sha256 or its table "
     "matches content_sha256; OmniPath TSV responses are converted to zstd parquet, whose bytes depend on the "
     "pandas/pyarrow version, so they are accepted by content, and the raw CollecTRI response is also compared with "
     "upstream_raw; any other download is kept as <file>.mismatch (<file>.mismatch.tsv for OmniPath) and never "
     "installed; adopting a newer release of a reference needs a new REFERENCES entry and a post_hoc row",
     "OmniPath and HGNC serve their current release; review finding 2026-10-26: a byte-only check could never "
     "install a converted download"),
    ("inputs_collectri_noncomplex", "CollecTRI 'non-complex' = OmniPath records whose source and target UniProt "
     "fields do not start with 'COMPLEX:'; loaders return records, not pairs (a symbol pair can occur on several "
     "records through UniProt isoforms)", f"{SRC} load_collectri, noncomplex_mask"),
    ("inputs_dorothea_best_level", "A DoRothEA record with several confidence levels (e.g. 'B;D') takes its best "
     "level; a level filter keeps a record when its best level is in the set. For the level sets used (A/B, A-D) "
     "this is the same as keeping a record when any of its levels is in the set",
     f"{SRC} load_dorothea, best_level"),
    ("inputs_dorothea_coexp", "'DoRothEA A/B without co-expression evidence' drops every record with the "
     "dorothea_coexp flag (load_dorothea(levels=('A', 'B'), exclude_coexp=True)), whatever its other evidence",
     "PRESPECIFIED['shared']['reference_sensitivities'][0]"),
    ("inputs_h5ad_metadata_only", "Tabula Sapiens files are registered from uns strings and the shapes of the "
     "obs/var indices only (h5py, X never read); the CELLxGENE dataset-version id is parsed from uns/citation and "
     "the collection id and publication DOI must equal common.CELLXGENE_COLLECTION and common.TS_PUBLICATION_DOI",
     f"{SRC} h5ad"),
    ("inputs_h5ad_hash_deferral", "SHA-256 of h5ad files below 5 GB is computed at registration; larger files "
     "(the 19.8 GB immune file) are marked deferred_to=extract and hashed by h5ad --hash or by the extract stage "
     "(record_h5ad_sha256); a recorded hash is kept while size and mtime are unchanged",
     f"{SRC} h5ad; immune file hashed with h5ad --only immune --hash on 2026-10-26"),
]


def rows() -> list[dict]:
    return [dict(id=i, date=DATE, status="module_design", item=it, note=n) for i, it, n in DESIGN]
