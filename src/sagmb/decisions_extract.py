"""Decision-log rows of the streaming extraction (module ``extract``, ``sagmb.data.extract``): implementation
choices that do not depend on any result (no statistic of two genes exists at this stage).

    python -m sagmb.decisions write extract

Not registered in ``decisions.ROW_MODULES`` yet (requested in the S1 report).
"""
from __future__ import annotations

DATE = "2026-10-26"
DATE_FIX = "2026-10-27"              # rows added or changed after the S1 review (no statistic of two genes exists)
SRC = "src/sagmb/data/extract.py"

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


def rows() -> list[dict]:
    return ([dict(id=i, date=DATE, status="module_design", item=it, note=n) for i, it, n in DESIGN]
            + [dict(id=i, date=DATE_FIX, status="module_design", item=it, note=n) for i, it, n in DESIGN_FIX])
