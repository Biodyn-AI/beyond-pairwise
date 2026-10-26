# Reference inputs and source files

This directory holds the regulatory references and gene tables of the SAGMB analysis. It also holds
`inputs_manifest.json`, the registry of those files and of the Tabula Sapiens h5ad files. Only this README and
the manifest are in git. The reference files are licensed by their providers, so they are not redistributed
here.

Each reference has two recorded checksums. `sha256` is the SHA-256 of the file's bytes. `content_sha256` is the
SHA-256 of the table the file loads to (see "Content hash" below). A copy obtained elsewhere can be checked
byte for byte against the first, and a copy in another format, or written by another pandas or pyarrow version,
against the second.

The code is `src/sagmb/data/inputs.py`. Run it from `repo/`:

```bash
PYTHONPATH=src python -m sagmb.data.inputs fetch                     # install from the subproject 24 cache, check, record
PYTHONPATH=src python -m sagmb.data.inputs fetch --from-dir DIR      # look in DIR first (e.g. an extracted archive)
PYTHONPATH=src python -m sagmb.data.inputs fetch --download          # also download files that are still missing
PYTHONPATH=src python -m sagmb.data.inputs export --dest DIR         # checked copies and a SHA256SUMS file into DIR
PYTHONPATH=src python -m sagmb.data.inputs h5ad                      # register the Tabula Sapiens files; sha256 below 5 GB
PYTHONPATH=src python -m sagmb.data.inputs h5ad --hash               # sha256 of every file (immune: 19.8 GB)
PYTHONPATH=src python -m sagmb.data.inputs verify                    # recompute sha256 of every present reference
PYTHONPATH=src python -m sagmb.data.inputs verify --content --h5ad   # ... and the table hashes and hashed h5ad files
```

Tests: `python -m pytest -q tests/sagmb/test_inputs.py`. The `data` tests check the real files and are skipped
when a file is absent.

## References

| Key | File | Upstream | Accessed | Role (`PRESPECIFIED['shared']`) |
|---|---|---|---|---|
| `collectri` | `collectri_omnipath_2026-10-07.parquet` | OmniPath web service, `datasets=collectri`, `license=academic`, human | 2026-10-07 | `reference_primary`: CollecTRI (OmniPath), non-complex |
| `dorothea` | `dorothea_omnipath_AD_2026-01-08.parquet` | OmniPath, `datasets=dorothea`, levels A-D, `license=academic`, human | 2026-01-08 | `reference_sensitivities[0]`: DoRothEA A/B without co-expression evidence. A-D also excludes known pairs from the controls |
| `trrust` | `trrust_rawdata.human.tsv` | `https://www.grnpedia.org/trrust/data/trrust_rawdata.human.tsv` | on or before 2026-01-11. The remote file was unchanged on 2026-10-07 | `reference_sensitivities[1]`: TRRUST v2 |
| `lambert` | `humantfs_lambert2018.csv` | HumanTFs database extract v1.01 (Lambert et al. 2018) | on or before 2026-10-07 | `tf_list`: Lambert et al. (2018), Is TF? == Yes |
| `hgnc` | `hgnc_complete_set_full.tsv` | HGNC complete set TSV (genenames.org, Google Cloud bucket) | 2026-02-17 | No key. Ensembl gene id to HGNC symbol, for display and for joining references |

The manifest gives the full upstream URLs, both checksums, byte sizes, row counts, columns and licence notes.

**Origin.** All five files are byte copies of the files collected for the author's other SAGMB paper
(subproject 24, `data/r2/inputs/`). `fetch` checks each copy against the SHA-256 that subproject 24 recorded in
its `data/r2/MANIFEST.sha256`. The same values, and the content hashes, are fixed in `REFERENCES` in
`inputs.py`, so a fresh clone can check its files without subproject 24.

**Format of the OmniPath files.** The CollecTRI and DoRothEA files are zstd parquet exports made by subproject
24 with pandas 2.3.3 and pyarrow 22.0.0. CollecTRI was exported from the raw OmniPath TSV, and DoRothEA from the
omnipath Python client's cached pickle. Both load to the identical tables. The raw files are named, with their
SHA-256, under `upstream_raw` in the manifest. On 2026-10-26 the raw CollecTRI TSV and the DoRothEA pickle were
checked to give the recorded `content_sha256`. The pickle is the client's `pd.read_csv` parse of the TSV
response, cached before any type conversion (omnipath 1.0.12). A TSV download of the same DoRothEA query is
therefore checked against the same table hash.

**Lambert TF list.** The copy has an unnamed leading index column and CRLF line ends, as written by pandas
`to_csv`. The loader and the content hash drop a leading unnamed column. Whether the copy is byte-identical to
the file at the HumanTFs download link has not been checked.

### Content hash

`table_sha256` in `inputs.py` defines `content_sha256`. It is the SHA-256 of a canonical CSV of the table:

1. the table as the loader reads it, with object nulls as NaN and the OmniPath flag columns as bool;
2. every cell as text: missing values as an empty string, booleans as `0` or `1`, integral numbers without a
   decimal point, other floats in Python's shortest round-trip form, strings unchanged;
3. a header of the sorted column names, then the rows (columns in that order), sorted;
4. written with Python's `csv` module (minimal quoting, `\n` line ends) and encoded as UTF-8.

The hash identifies the table, not the file. It does not depend on the file format, on the pandas or pyarrow
version that wrote the file, or on the row order. An empty string and a missing value hash alike, as do `True`
and `1`.

## Fetching on a fresh clone

`fetch` installs each missing file from the first source that has it:

1. the directories given with `--from-dir`, for example the reference copies in an extracted supporting archive
   (`export --dest DIR` writes such a directory, with a `SHA256SUMS` file);
2. the subproject 24 cache;
3. with `--download`, the upstream URL, fetched with `urllib`.

A file is installed when its bytes match `sha256`, recorded as `verified_by: sha256`. Failing that, it is
installed when its table matches `content_sha256`, recorded as `verified_by: content`. Otherwise it is not
installed. A file already present in this directory is accepted by the same rule.

The OmniPath downloads (CollecTRI, DoRothEA) are TSV responses. They are parsed as subproject 24 parsed them and
stored as zstd parquet. Another pandas or pyarrow version writes other parquet bytes than subproject 24's copy
(pyarrow 14.0.2 here, 22.0.0 there), so such files are accepted by content. For CollecTRI, the raw response is
also compared with the raw TSV that subproject 24 downloaded, and the result is recorded as
`download.raw_matches_upstream_raw`. For DoRothEA the recorded raw file is a pickle, so this field is `null` and
only the content check applies. A data test runs the CollecTRI case on the recorded raw response, with the
download stubbed: the parquet written here differs in bytes, is installed by content and loads to the recorded
41,212 non-complex pairs.

A download that matches neither checksum is not installed, and `fetch` exits non-zero. It is kept as
`<file>.mismatch`. For OmniPath, the raw response is kept as `<file>.mismatch.tsv`. OmniPath and HGNC serve
their current release, so a later download of CollecTRI, DoRothEA or HGNC may not match; this has not been
tried. The TRRUST file still had its 2018 Last-Modified date and length on 2026-10-07. To reproduce the analysis exactly, use the recorded copies: from the supporting
archive where the providers' terms allow their deposit, otherwise from the author. Moving to a newer release is
a post hoc change: it needs a new `REFERENCES` entry and a `post_hoc` row in
`data/sagmb/tables/analysis_decisions.csv`.

## Licence notes

These notes are short summaries. Check the provider's terms before you redistribute any file.

- **CollecTRI and DoRothEA.** Queried from OmniPath with `license=academic`, which returns only records from
  resources whose licences allow academic use. CollecTRI (Mueller-Dott et al. 2023), DoRothEA (Garcia-Alonso et
  al. 2019) and the resources they integrate keep their own terms.
- **TRRUST v2** (Han et al. 2018). Free for academic use according to the site. No open licence is stated.
- **Lambert et al. (2018), HumanTFs.** No open licence is stated.
- **HGNC.** HGNC states that its data are freely available. The file is kept out of git like the other inputs
  (17 MB).
- **Tabula Sapiens** (h5ad, not stored here). CC BY 4.0, distributed by CZ CELLxGENE Discover.

## Tabula Sapiens files

`h5ad` registers each file in `common.TS_H5AD` under `h5ad` in the manifest. Paths start with `EXT/` or `BW/`,
meaning relative to `common.EXT` or `common.BW`. Each entry records:

- size and mtime (UTC);
- CELLxGENE schema version and title;
- the `uns/citation` string, with the dataset-version id, collection id and publication DOI parsed from it;
- `n_obs`, `n_vars` and `raw_n_vars`;
- layer names;
- the dataset's role in `PRESPECIFIED['shared']['datasets']`.

Only `uns` strings and the shapes of the `obs`/`var` indices are read; `X` is never opened.

| Dataset | CELLxGENE dataset version | Cells | Role |
|---|---|---|---|
| immune | `e62b0182-368f-4875-8ac1-f49e3d5eda60` | 592,317 | primary |
| lung | `40f8b1a3-9f76-4ac4-8761-32078555ed4e` | 65,847 | descriptive |
| kidney | `65ca6e36-73b0-4c88-b0f3-7b23b48844ad` | 11,376 | run-split placebo |
| immune_subset_20000 | same as immune: a strict subset, not a dataset version of its own | 20,000 | tests and legacy only |

All four files come from collection `e5f58829-1a66-40b5-a624-9046778e74f5`, CELLxGENE schema 7.0.0.

**Hashes.** SHA-256 is computed at registration for files below 5 GB. Larger files are marked
`"deferred_to": "extract"`; `h5ad --hash` computes their hash, or the extract stage records it through
`inputs.record_h5ad_sha256`. The SHA-256 of all four files is recorded. The immune file (19.8 GB, on the
external drive) was hashed with `h5ad --only immune --hash` on 2026-10-26, in 46 s. A recorded hash is kept while
the file's size and mtime are unchanged; `--rehash` recomputes it.

## Loaders

Use these functions in place of reading the files directly. Each one checks the file's SHA-256 against the
manifest, and the manifest entry against `REFERENCES`, before reading it.

- `load_collectri(non_complex=True, columns=None)`. Returns CollecTRI records with the OmniPath flags as bool.
  "Non-complex" means that neither endpoint's UniProt field starts with `COMPLEX:`.
- `load_dorothea(levels=("A", "B", "C", "D"), exclude_coexp=False, columns=None)`. A record is kept when its
  best confidence level is in `levels`. `exclude_coexp` drops every record with the `dorothea_coexp` flag.
- `load_trrust()`. Returns the columns `tf`, `target`, `mode`, `pmids`.
- `load_lambert()` and `lambert_tfs()`. `load_lambert()` drops a leading unnamed index column.
  `lambert_tfs()` wraps `common.lambert_tfs`.
- `load_hgnc(usecols=None)` and `ensembl_to_symbol()`. `ensembl_to_symbol()` wraps `common.ensembl_to_symbol`.

The loaders return records, not pairs. In CollecTRI, one symbol pair can occur on several records, because a
target can have several UniProt isoforms.
