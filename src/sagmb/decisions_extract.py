"""Decision-log rows of the streaming extraction (module ``extract``, ``sagmb.data.extract``): implementation
choices that do not depend on any result (no statistic of two genes exists at this stage).

    python -m sagmb.decisions write extract

``DESIGN`` (2026-10-26) and ``DESIGN_FIX`` (after the S1 review) are the S1 rows; ``DESIGN_G1`` implements the
author's gate-G1 decisions and the code fixes of the G1 validation (2026-10-27).  A row that ``DESIGN_G1``
replaces stays in the log as ``<id>~s1`` with status ``superseded`` (``SUPERSEDED``), as in ``decisions_s1``.
"""
from __future__ import annotations

DATE = "2026-10-26"
DATE_FIX = "2026-10-27"              # rows added or changed after the S1 review (no statistic of two genes exists)
DATE_G1 = "2026-10-27"               # gate G1: author decisions and validation fixes (before any two-gene statistic)
SRC = "src/sagmb/data/extract.py"
POST_LOOK = "made on design quantities seen after the full-data run"

DESIGN = [
    ("extract_two_passes", "decontX is read twice and raw once: pass 1 reads only the decontX data (and indptr) of "
     "the row spans holding candidate cells, to get every cell's total and detected genes over all source genes; "
     "pass 2 per layer reads data and indices of the row spans holding selected cells and writes them. The cap "
     "ranks need each block's QC set, so no row can be kept or dropped before every candidate's total is known; "
     "for the immune file decontX data is 0.94 GB of the 3.6 GB compressed layer",
     f"{SRC} qc_pass, stream_layer; PRESPECIFIED shared.cell_qc, extract_cells"),
    ("extract_cap_rank", "cap_rank = position of the cell in a permutation of its block's QC cells (in source "
     "order) drawn from common.rng('extract.cap.<dataset>.<block_id>'); the permutation covers every QC cell of "
     "the block whether or not the block is extracted, so block_cap (in_cap) is nested in block_cap_sensitivity "
     "(extracted) and both are fixed by the seed and the QC set alone",
     f"{SRC} select; PRESPECIFIED shared.seed, block_cap, block_cap_sensitivity"),
    ("extract_lineage_state", "lineage_state = state_map(cell_type) (merge map; generic labels have no state) is a "
     "state of a PRESPECIFIED leadlag lineage of the dataset; lineage cells of both strata are extracted whatever "
     "the block size (leadlag.lineage_cells later keeps the 10x 3' v3 ones); immune_subset_20000 uses the immune "
     "lineages", f"{SRC} select, state_of; PRESPECIFIED leadlag.lineages, shared.state_map"),
    ("extract_generic_labels_kept", "blocks of generic cell-type labels (state_map.generic_dropped) are extracted "
     "when eligible: the extraction applies no state filter beyond excluded_states, so the state map can be "
     "revised at gate G1 without a new streaming pass", f"{SRC} select"),
    ("extract_gene_ids", "genes are keyed by the var index (the CELLxGENE feature id, without version); the "
     "consortium ensembl_id column differs for 5 genes re-identified in later GENCODE releases (3 protein-coding: "
     "SOD2, PAXX, HOMEZ), and HGNC and the Lambert list use either id, so the HGNC symbol and is_tf are looked up "
     "by the var index first and by the ensembl_id column second; the differing genes are listed in the meta",
     f"{SRC} gene_table; found on the kidney file"),
    ("extract_duplicate_symbols", "symbol = HGNC-approved symbol where either id maps, else feature_name "
     "(verbatim); a symbol (case-insensitive) carried by several kept genes stays with the gene HGNC maps to it "
     "and the others get their Ensembl id as symbol, so symbols are unique and never join a reference wrongly; "
     "the replaced symbols are listed in the meta (8 in the Tabula Sapiens files)",
     f"{SRC} gene_table; PRESPECIFIED shared.gene_set"),
    ("extract_dominant_classes", "dominant classes (lib_*_nondom and genes.parquet gene_class) come from "
     "gene_class(feature_name) of every source gene, so the library and the gene table agree; the meta reports "
     "the genes whose class by HGNC symbol differs, the IG_/TR_ biotype genes the regex does not catch (TR genes "
     "are not dominant by PRESPECIFIED; diagnostic only) and the classes by feature_type (the rp pattern also "
     "matches RPL/RPS pseudogenes such as RPL21P28, which therefore leave lib_*_nondom)",
     f"{SRC} gene_table; PRESPECIFIED shared.dominant_gene_regex, size_factor_excluded_genes"),
    ("extract_qc_inclusive", "cell QC keeps a cell with decontX total >= min_decontx_total and >= "
     "min_detected_genes genes with decontX count > 0 (both inclusive), counted over all source genes",
     f"{SRC} select; PRESPECIFIED shared.cell_qc"),

    ("extract_checkpoints", "pass 1 and pass 2 checkpoint after every block of about 1e7 source nnz (JSON in "
     "_work/: source row reached, writer state, rows written); --resume continues only when the source SHA-256, "
     "the selection SHA-256 and the layer match, and CSRWriter truncates rows appended after the checkpoint",
     f"{SRC} qc_pass, stream_layer"),

    ("extract_source_check", "the source file is identified by the SHA-256 recorded in "
     "data/sagmb/inputs/inputs_manifest.json, with a size and mtime check and the CELLxGENE dataset version; the "
     "19.8 GB file is not rehashed by this stage", f"{SRC} source_check"),
    ("extract_free_space", "before each layer the free space on the output disk must exceed an upper bound of the "
     "layer's size (8 bytes per source nnz of the selected cells) plus 20 GiB", f"{SRC} extract_dataset"),
]

# added or reworded after the S1 review (2026-10-27)
DESIGN_FIX = [
    ("extract_dedup", "observation_joinid must be unique within a dataset and disjoint from the other analysis "
     "datasets (immune, lung, kidney): before any pass (obs only, nothing written) the candidate cells are checked "
     "against the candidate cells of the other source files and against the cells.parquet of the other extracts "
     "present, and after streaming the extracted cells are checked again; an overlap raises; immune_subset_20000 (a "
     "strict subset of immune) is checked against lung and kidney only", f"{SRC} check_dedup, source_candidates; "
     "PRESPECIFIED shared.dedup_rule; S1 review (the check ran after the QC pass, and immune was checked against "
     "no other file)"),
    ("extract_integrity", "decontX pass 2 recomputes every selected cell's total and detected genes and must equal "
     "pass 1; every raw value read must be integer-valued and raw/var must equal var; after streaming a seeded "
     "random sample of 100 cells is re-read from the source and its kept-gene counts and libraries compared, and "
     "the log-scale check (extract_log_scale_check) runs on the same cells", f"{SRC} stream_layer, verify_sample"),
    ("extract_log_scale_check", "plan section 2 check of the log scale: the source X rows of the verification "
     "cells are compared with extracted.log1p_cp10k(decontX row, lib_decontx_all), i.e. normalised by the decontX "
     "total over all source genes, because the stored X is normalised by it (the analysis library of "
     "shared.log_transform is the non-dominant one); |difference| over the union of the nonzero entries of both; "
     "p99 and max in the meta; p99 > shared.log_check_tolerance_p99 (0.01) raises after the outputs are written "
     "(status verification_failed). On the source files the X library differs from the integer decontX total by "
     "up to about 2%, so 100-cell p99 values are 0.003-0.009", f"{SRC} log_scale_check, verify_sample; "
     "PRESPECIFIED shared.log_check_tolerance_p99; S1 review"),
    ("extract_content_hash", "count files carry content_sha256 = SHA-256 over the shape, indptr (int64), indices "
     "and data (int32); it is the identity of a count file in the meta (outputs[...].identity), because the file "
     "bytes depend on --target-nnz and on the resume history (resizes and truncations leave free space); the "
     "file SHA-256 is kept as well; a layer counts as complete only when its file's content_sha256 equals the "
     "meta's; the QC cache carries a content hash of lib and ngenes", f"{SRC} csr_content_sha256, stream_layer, "
     "_output_hashes; S1 review"),
    ("extract_blocks_table", "blocks.parquet (one row per block of candidate cells: block label as cell_type, "
     "state, stratum, candidates, QC cells, eligibility, lineage, extracted and in-cap counts, and the source labels "
     "of its cells in source_labels / n_source_labels) is written next to the contract files; design counts only",
     f"{SRC} select; S1 review (source labels added for block_key state)"),
    ("extract_block_stratum", "the stratum (3p, 5p) is part of the block id, so a donor x tissue x label has one "
     "block per stratum; blocks are never pooled over strata (shared.assay_sensitivity) and regime eligibility "
     "uses the 3p blocks", f"{SRC} _select_arrays; extracted.block_id; S1 review"),
    ("extract_block_key", "the block label is the third factor of PRESPECIFIED shared.block, parsed by block_key: "
     "'cell_type' = the source label, 'state' = state_map(cell_type), a label without a state keeping its own "
     "label (the source labels are then nested in the block; blocks.parquet lists them in source_labels); any "
     "other wording raises. With the current text the key is cell_type: a donor x tissue unit can hold a parent "
     "and a merged-subtype block of one state, each with its own block_min_cells test and its own caps, and the "
     "QC cells of a merged label whose own block is below block_min_cells are dropped although the pooled unit is "
     "eligible. The meta and the dry run report both keys' design counts (design_for_g1.block_key_comparison); "
     "the author's choice is a PRESPECIFIED clarification of shared.block, needed before the full immune pass "
     "(the cap ranks depend on it; a change re-runs pass 2 only, the QC cache is kept)",
     f"{SRC} block_key, block_label, block_key_comparison; PRESPECIFIED shared.block, state_map; S1 review "
     "(pending author decision at G1)"),
    ("extract_broad_class_sensitivity", "the state sensitivity 'broad_cell_class (coarser)' is formed by pooling the "
     "extracted blocks of each donor x tissue x broad_cell_class x stratum: QC cells of blocks below "
     "block_min_cells that are not lineage blocks are not extracted and the caps stay per block, so the coarser "
     "blocks are not the blocks a broad_cell_class key would give; extracting them would need a second cap rank "
     "(a change of the extracted.py contract). The meta reports what this leaves out "
     "(design_for_g1.broad_class_coverage: QC cells of broad blocks with >= block_min_cells QC cells outside the "
     "extraction set); the alternative is an author decision before the full immune pass",
     f"{SRC} broad_class_coverage; PRESPECIFIED shared.state_sensitivities; S1 review (pending author decision "
     "at G1)"),
]


# gate G1 (2026-10-27): the author approved the recommendations of the G1 decision memo; the rows marked
# POST_LOOK implement choices made after the full S1 run had been seen (design and one-gene quantities only)
DESIGN_G1 = [
    ("extract_dominant_classes", "gene classes (genes.parquet gene_class: ig, hb, mt, rp or empty) come from "
     "gene_class(feature_name) of every source gene; the library genes of shared.library_genes are the kept "
     "protein-coding genes with empty gene_class, so lib_<layer>_nondom is the row sum of the count file over the "
     "genes.parquet rows with gene_class '' (computed on the kept rows and columns during pass 2; "
     "extracted.library_from_counts recomputes it from the extract alone, without the source); lib_<layer>_all is "
     "the sum over all source genes of every biotype (cell QC, the log-scale check, the all-genes size-factor "
     "sensitivity) and ngenes_<layer> counts the source genes of every biotype with count > 0, both unchanged; "
     "RPL/RPS pseudogenes, TR genes and the IG_* biotype genes the ig pattern misses are not protein-coding, so "
     "they enter lib_<layer>_all only; verify_sample recomputes the three columns from the full source rows of "
     "the verification cells", f"{SRC} gene_table, stream_layer, verify_sample; extracted.library_from_counts; "
     f"PRESPECIFIED shared.library_genes, dominant_gene_regex, gene_set; author's choice at G1 (protein-coding "
     f"non-dominant library), {POST_LOOK}"),
    ("extract_library_rerun", "a rerun applies a changed library rule: library_rule hashes the PRESPECIFIED keys "
     "that define the library and the gene classes (shared.library_genes, dominant_gene_regex, gene_set, "
     "log_transform, size_factor_excluded_genes, extract_layers) and every layer records the hash its "
     "lib_<layer>_nondom follows (layers.<layer>.library_rule_sha256); with an unchanged selection and source a "
     "count file counts as complete when its content hash, source layer, number of kept genes and kept genes "
     "(genes_sha256 = SHA-256 of the genes.parquet source_col, a count-file attribute; for a file written before "
     "the attribute, the previous genes.parquet) match, and its lib_<layer>_all and ngenes_<layer> are reused, but "
     "lib_<layer>_nondom is reused only under the same hash and is otherwise recomputed from the count file "
     "(layers.<layer>.library_recomputed; no source pass, the count file and its content_sha256 unchanged); a "
     "count file of another kept-gene set is removed and streamed again; an extract that recorded no hash is "
     "recomputed; keys the stage does not read change nothing", f"{SRC} library_rule, _layer_complete, "
     "_count_genes_sha, _drop_other_genes, _library_current, extract_dataset; extracted.genes_sha256; G1 "
     "validation (the old reuse kept the library columns of any complete layer, so a changed library rule alone "
     "was never applied, and it compared only the number of kept genes)"),
    ("extract_checkpoints", "pass 1 and pass 2 checkpoint after every block of about 1e7 source nnz (JSON in "
     "_work/: source row reached, writer state, rows written); --resume continues only when the source SHA-256, "
     "the selection SHA-256, the kept genes (genes_sha256), the library-rule hash and the layer match, so a "
     "resumed count file never mixes two gene sets and a resumed lib_<layer>_nondom never mixes two library "
     "rules; a checkpoint written before the kept genes and the rule were recorded is refused; CSRWriter "
     "truncates rows appended after the checkpoint", f"{SRC} qc_pass, stream_layer, extract_dataset; G1 "
     "validation (the checkpoint did not record the library rule, so a resume across a rule change mixed both "
     "rules in lib_<layer>_nondom)"),
    ("extract_lib_nondom_check", "every complete layer records layers.<layer>.lib_nondom_check: the number of "
     "extracted cells with lib_<layer>_nondom == 0, its minimum and 1st percentile; cell QC tests the decontX "
     "total over all source genes, and the protein-coding non-dominant library of shared.library_genes is "
     "narrower, so a QC cell could have no count in a library gene, for which the size factors and log1p_cp10k "
     "of shared.log_transform are undefined; a nonzero count is printed as a warning and left to the analysis "
     "stages (it is not raised, so the extraction does not depend on a downstream rule); per-cell sums of one "
     "column, no statistic of two genes", f"{SRC} lib_nondom_check, extract_dataset; PRESPECIFIED "
     "shared.library_genes, log_transform; G1 validation"),
    ("extract_cap_rank", "cap_rank = position of the cell in a permutation of its block's QC cells (in source "
     "order) drawn from common.rng('extract.cap.<dataset>.<block_id>'); the permutation covers every QC cell of "
     "the block whether or not the block is extracted, so in_cap (cap_rank < block_cap) is nested in cap_rank < "
     "block_cap_sensitivity and both are fixed by the seed and the QC set alone; the extracted cells are the "
     "cap_rank < block_cap_sensitivity cells of the extraction set, or the whole extraction set for a dataset of "
     "shared.extract_cells_by_dataset (extract_kidney_uncapped), which leaves the ranks unchanged",
     f"{SRC} _select_arrays; PRESPECIFIED shared.seed, block_cap, block_cap_sensitivity, extract_cells, "
     f"extract_cells_by_dataset; kidney exception: author's choice at G1 (D4), {POST_LOOK}"),
    ("extract_kidney_uncapped", "shared.extract_cells_by_dataset is read by extraction_uncapped (a dataset's text "
     "must start with 'every QC cell of the eligible blocks is extracted (no cap'; other wording raises): for "
     "kidney every QC cell of the eligible blocks is extracted (kidney has no lineage state), cap_rank is drawn as "
     "for every dataset and runs up to block_n_qc - 1, and in_cap and cap_rank < block_cap_sensitivity are nested "
     "subsets (so the shared-cap extraction is exactly the subset cap_rank < block_cap_sensitivity); "
     "selection.extraction_cap records the rule applied (None = no cap); immune, lung and immune_subset_20000 "
     "keep the cap of shared.extract_cells (selection unchanged); the G1 design counts give 9,227 kidney QC cells "
     "in 2 eligible blocks (1,101 extracted under the shared cap)", f"{SRC} extraction_uncapped, params, "
     f"_select_arrays; PRESPECIFIED shared.extract_cells_by_dataset; author's choice at G1 (kidney cap), "
     f"{POST_LOOK}"),
    ("extract_block_key", "the block label is the third factor of PRESPECIFIED shared.block, parsed by block_key: "
     "'cell_type' = the source label, 'state' = state_map(cell_type), a label without a state keeping its own "
     "label (the source labels are then nested in the block; blocks.parquet lists them in source_labels); any "
     "other wording raises. With the current text the key is cell_type: a donor x tissue unit can hold a parent "
     "and a merged-subtype block of one state, each with its own block_min_cells test and its own caps, and the "
     "QC cells of a merged label whose own block is below block_min_cells are not extracted although the pooled "
     "unit is eligible; the meta and the dry run report both keys' design counts "
     "(design_for_g1.block_key_comparison)", f"{SRC} block_key, block_label, block_key_comparison; PRESPECIFIED "
     f"shared.block, state_map; author's choice at G1: cell_type key; source-label blocks nested in the C1 unit "
     f"(donor, tissue, state); combining rule cond.unit_statistic at F1; {POST_LOOK}"),
    ("extract_identity", "extract_meta.json holds identity: the selection SHA-256, the source SHA-256, the "
     "content_sha256 of each count file (None while not streamed), SHA-256 over the column names and values of "
     "cells.parquet and of genes.parquet, the library-rule hash, and the SHA-256 of their canonical JSON; it "
     "holds no timestamp, so two runs that wrote the same extract under the same rule agree whatever "
     "--target-nnz, the resume history or the date; the later stages identify an extract by it instead of the "
     "SHA-256 of extract_meta.json (which holds timings)", f"{SRC} extract_identity, frame_content_sha256; "
     "extracted.read_identity; G1 validation"),
    ("extract_git_state", "extract_meta.json records common.git_state() (git head, dirty flag, SHA-256 of git "
     "status --porcelain: the state of the whole tree) under git, next to git_head, and "
     "common.stage_code_state() (git_head, dirty_code, code_sha256, run_id: the code the stage ran) under "
     "code_state, both taken once at the start of the stage, before any source pass (run_state; in 'all' one "
     "record for the three datasets and cross_extract_dedup.json, which records both); inside a reproduce_all "
     "run code_state holds the driver's values at the start of the stage run, the same as in its timing row, "
     "while git reports a dirty tree whatever the code, because the driver writes its records into "
     "data/sagmb/tables before the first stage. These top-level records describe the latest run, which writes "
     "the parquet files and the meta. Each count file records the code of the run that completed it "
     "(layers.<layer>.code_state, with resumed_code_states for the runs that wrote its rows before a resume), "
     "and a rerun that reuses the file keeps that record; a lib_<layer>_nondom recomputed from the count file "
     "records its own (library_recomputed.code_state), and the QC cache records the code that wrote it "
     "(qc_pass.code_state). An item written before these records (the S1 extracts) gets code_state None and "
     "previous_run, the top-level git_head, git and code_state of the meta the first rerun found (the run that "
     "wrote the item or one that reused it), and keeps it on later reruns. No git record enters the identity, "
     "the selection or any reuse check, so the code that wrote each file of an extract is identified without "
     "file mtimes (for an item older than the records, only up to that previous run) and other code that "
     "writes the same extract leaves its identity unchanged",
     f"{SRC} run_state, extract_dataset, qc_pass, stream_layer, cross_extract_dedup; common.stage_code_state; "
     f"G1 validation and its review (git alone could not tell a code change from the driver's own records; the "
     f"top-level record alone lost the writer of a reused count file)"),
    ("extract_cross_dedup", "after the three extracts of 'all' exist, cross_extract_dedup writes "
     "cross_extract_dedup.json next to the dataset directories (run-specific; not a committed table): the "
     "observation_joinid intersections of every pair of extracted cell sets and duplicates within each; any "
     "nonzero count raises; the per-dataset records check only the extracts present when that dataset ran (in the "
     "first S1 run immune, extracted first, showed checked_against {}; in the S1 rerun each record checks the "
     "other two)", f"{SRC} cross_extract_dedup, main; PRESPECIFIED "
     "shared.dedup_rule; G1 validation"),
    ("extract_broad_class_sensitivity", "the state sensitivity 'broad_cell_class (coarser)' pools the extracted "
     "label blocks of each donor x tissue x broad_cell_class x stratum, and the caps stay per label block (no "
     "rule change at G1). In the immune 3' stratum, 4,727 of the 490,814 QC cells (0.96%) of eligible "
     "broad-class blocks (donor x tissue x broad_cell_class with >= 50 QC cells; 373 blocks) are absent from "
     "the coarser sensitivity because they belong to source-label blocks with fewer than 50 cells (5': 897 of "
     "60,254, 1.5%; lung 0.9%). The coarser blocks pool the per-label capped subsamples, so they are not "
     "capped at 500 (136 of the 363 pooled 3' blocks hold more than 500 in-cap cells, at most 2,413), and their "
     "label mix departs from the QC-proportional mix of the extracted labels mostly in a tail (total-variation "
     "distance over the 224 pooled blocks with two or more labels: median 0.002, 90th percentile 0.30, maximum "
     "0.56)", f"{SRC} broad_class_coverage; PRESPECIFIED "
     "shared.state_sensitivities; author's choice at G1 (D13 wording; no rule change); values of the S1 rerun "
     "20261027_120053_112085 (design_for_g1.broad_class_coverage and the marginals broad_class pooling; the "
     "reworded mix clause confirmed by the author on 2026-10-27, g1_d13_broad_class); "
     f"{POST_LOOK}"),
]
# S1 rows replaced by a DESIGN_G1 row of the same id (kept as <id>~s1, superseded)
SUPERSEDED = ("extract_dominant_classes", "extract_cap_rank", "extract_block_key", "extract_checkpoints",
              "extract_broad_class_sensitivity")


def rows() -> list[dict]:
    out = []
    for date, design in ((DATE, DESIGN), (DATE_FIX, DESIGN_FIX)):
        for i, it, n in design:
            if i in SUPERSEDED:
                out.append(dict(id=f"{i}~s1", date=date, status="superseded", item=it,
                                note=f"{n}; superseded on {DATE_G1} ({i})"))
            else:
                out.append(dict(id=i, date=date, status="module_design", item=it, note=n))
    return out + [dict(id=i, date=DATE_G1, status="module_design", item=it, note=n) for i, it, n in DESIGN_G1]
