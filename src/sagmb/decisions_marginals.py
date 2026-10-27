"""Decision-log rows of the marginals stage (module ``marginals``, ``sagmb.data.marginals`` and
``sagmb.data.states``): implementation choices of the outcome-blind data layer that do not depend on any result.

    python -m sagmb.decisions write marginals

Only per-gene and design quantities are involved; no row refers to a statistic of two genes.  ``DESIGN`` holds the
rows of 2026-10-26; ``G1`` the rows added or revised on 2026-10-27 for gate G1 (the author's decisions D4 and D12,
made on design quantities seen after the full-data run, and the code fixes C4, C5, C9, C10, C14 and C17 of the G1
memo and of its implementation review).  A revised row keeps its 2026-10-26 text as ``<id>~s1`` (superseded).
"""
from __future__ import annotations

DATE = "2026-10-26"
DATE_G1 = "2026-10-27"
SRC = "src/sagmb/data/marginals.py"
STATES = "src/sagmb/data/states.py"
AFTER_RUN = "made on design quantities seen after the full-data run"

DESIGN = [
    ("marg_block_gene_detection", "A gene passes block-level detection when it has >= 5 nonzero cells and >= 5% "
     "nonzero decontX counts among the block's in_cap cells (n_donors_detected counts donors with such a block of "
     "the state); value from plan annex section 3.7 (E1 rule), requested as PRESPECIFIED shared key",
     f"{SRC} BLOCK_GENE_DETECTION, block_detected"),
    ("marg_cap_groups", "Block sums are written for the in_cap cells (cap_rank < block_cap, group cap500) and for "
     "every extracted cell (cap_rank < block_cap_sensitivity, group cap1000) from one sequential pass per layer; "
     "cap1000 = cap500 + the other extracted cells", f"{SRC} block_sums"),
    ("marg_scale_L_size_factor", "Scale L uses y~ = raw counts / s with s = lib_raw_nondom / median(lib_raw_nondom) "
     "over all extracted cells of the dataset (both strata); the median is stored in block_sums.h5 "
     "(size_factor_median_raw); V = var(y~) - mean(Y / s^2) and R = V / var(y~) do not depend on the median",
     f"{SRC} block_sums; plan annex 4.1 scale L"),
    ("marg_log_scale", "x = extracted.log1p_cp10k(decontX counts, lib_decontx_nondom) (float32 values, summed in "
     "float64)", f"{SRC} block_sums; PRESPECIFIED shared.log_transform"),
    ("marg_pooled_moments", "Per-state gene tables pool the in_cap cells of the state's eligible blocks of a stratum: "
     "detection, mean_x, var_x over the pooled cells (1/(N-1)), var_x_within pooled within blocks (1/(N-B)); R_hat "
     "from the pooled within-block moments (the scale of the within-block analyses), R_hat_total from the moments "
     "over cells", f"{SRC} pooled_moments, gene_tables"),
    ("marg_analysis_states", "The universe and the dataset gene table pool the regime-eligible states; a dataset "
     "without a regime rule (kidney, run-split placebo) uses every state with an eligible 3p block, descriptively",
     f"{SRC} analysis_states"),
    ("marg_universe_cells", "U_k detection is computed over the in_cap cells of the state's eligible 3p blocks; "
     "lineage cells of ineligible blocks do not enter U_k; universe_excluded_classes are taken from the extract's "
     "gene_class column (dominant_gene_regex); Ig genes stay in the universe", f"{SRC} gene_tables"),
    ("marg_design_cells", "design_donors and design_libraries count the in_cap cells of eligible blocks with a state; "
     "design_runs gives, per eligible block and 10X run, the QC cells (exact for blocks with <= "
     "block_cap_sensitivity QC cells, all of which are extracted; for larger blocks from the extract's optional "
     "block_runs.parquet, else NA), the extracted cells and the in_cap cells; design_blocks lists every block of "
     "candidate cells of the extract's block table (n_10X_runs only for extracted blocks)",
     f"{SRC} design_tables, design_runs"),
    ("marg_depth_sums", "block_sums.h5 also holds, per block, sum log(lib_decontx_nondom) and its square, and per "
     "block and gene sum x * log(lib_decontx_nondom), giving each gene's pooled within-block least-squares slope of x "
     "on log lib (depth_slope_x; one-gene, for simulators and plasmodes). The x moments are log-scale, not "
     "rank-scale: scale O and scale D need within-block midranks and are computed after F2; the all-gene "
     "size-factor sensitivity is not covered by the sums", f"{SRC} block_sums, pooled_moments"),
    ("marg_edge_sets", "Edge-set sizes for G1 (no statistic of two genes): E_ref = CollecTRI non-complex pairs "
     "mapped to extract genes (symbol, else feature_name, upper case; TF != target) with the TF a Lambert TF in U and "
     "the target in U, at each universe threshold; for the primary dataset only, an edge-state (e, k) is E1-eligible "
     "when both genes are in U_k and >= J_min donors have an eligible block of k in which each gene passes "
     "block_detected (two one-gene indicators of the same block), for J_min in (5, 8, 16), the candidates of the F2 "
     "switching rule; E1 = edges with >= 2 eligible states", f"{SRC} edge_set_rows, map_reference_pairs"),
    ("marg_e2_detection", "E2 lineage-detection counts = E_ref pairs (primary U) with both genes detected in >= 10% "
     "(sensitivity 5%) of a lineage's cells, read from pseudotime's gene_split.csv (detect_frac); counted before the "
     "R2_t screen, which is not computed in S1; written by 'tables', so the G1 summary needs a 'tables' run after the "
     "pseudotime stage; thresholds from design-leadlag section 3, requested as a PRESPECIFIED key",
     f"{SRC} e2_rows, write_tables"),
    ("marg_state_review", "design_state_review gives, per state with a 3p block, its source labels with QC cells and, "
     "over the analysis cells (in_cap cells of eligible 3p blocks), the manually_annotated share, the "
     "broad_cell_class mix, the number of tissues and the share of the largest; per donor x tissue unit of eligible "
     "blocks, the number of source-label blocks and the units whose pooled in_cap cells exceed block_cap; and the "
     "lexical parents (states.lexical_parents: kept labels whose words occur in order in the label; a proxy for the "
     "Cell Ontology parent, which the extract does not carry)", f"{SRC} design_state_review; {STATES} lexical_parents"),
    ("marg_source_label_blocks", "marginals uses the extract's blocks, which are keyed by the source cell_type label: "
     "a merged label (e.g. naive CD4 T) keeps its own blocks, block eligibility and cap, and pools into its parent "
     "state only at the state level (regime eligibility, U_k, gene tables); the G1 summary reports the source-label "
     "blocks per donor x tissue and the units over the cap for the author's choice at G1",
     f"{SRC} build_blocks, design_state_review"),
    ("marg_g1_report", "The G1 summary is built from the design tables, the dataset metas and pseudotime's "
     "design_lineages.csv, tissue_state_counts.csv and donors.csv (the lineage tissue rule is read, not recomputed); "
     "paths are written relative to the repository or as EXT/BW paths and the date is that of the latest marginals "
     "run, so a rerun of 'tables' reproduces the file", f"{SRC} write_tables, g1_summary, display_path"),
    ("marg_dropped_label_rows", "Labels the extract drops before QC appear in design_states as aggregated rows with "
     "counts from the selection steps: '(excluded states: ...)' (compartment_rule - excluded_states_dropped, 3p) and, "
     "for lung and kidney, '(immune compartment)' (assay_extracted - compartment_rule, 3p)",
     f"{SRC} design_states"),
    ("marg_extract_consistency", "marginals refuses an extract whose status is not complete, whose in_cap differs "
     "from cap_rank < block_cap, with nonpositive non-dominant libraries, with immune-compartment cells in lung or "
     "kidney, with a block whose extracted (in_cap) cells differ from min(n_qc, block_cap_sensitivity) "
     "(min(n_qc, block_cap)), or whose blocks.parquet (block_runs.parquet) disagrees with cells.parquet or with "
     "states.state_of", f"{SRC} validate_extract, check_block_counts, check_extract_blocks, read_extract_block_runs"),
    ("marg_outcome_blind_check", "Every stored array declares its axes (blocks or blocks,genes) and has at most one "
     "gene axis; no table has pair columns or association-like column names, and a gene occurs once per (stratum, "
     "state); the check runs after every dataset and as 'marginals check'", f"{SRC} two_gene_violations"),
    ("marg_machine_guard", "A direct run of a dataset waits for common.machine_status (or --force-busy); under "
     "reproduce_all (SAGMB_RUN_ID set) the pipeline's guard applies", f"{SRC} machine_guard"),
    ("states_fates", "Each source label gets one fate: kept, merged (into the state_map parent), dropped_generic, "
     "excluded_anucleate, excluded_dedup, or ineligible (a kept or merged label whose state is not regime-eligible); "
     "kidney labels are kept but no state is regime-eligible (no rule)", f"{STATES} label_fates"),
    ("states_rule_parsing", "regime_eligibility texts are parsed as 'at least N donors ...' or 'all N donors ...' "
     "(eligible: >= N donors with an eligible 3p block); other wording raises; immune_subset_20000 (smoke runs "
     "only) takes the immune rule", f"{STATES} regime_rule"),
]


# (id, status, item, note); a row whose id is in DESIGN supersedes that row
G1 = [
    ("marg_cap_groups", "module_design", "Block sums are written for nested groups of each block's cells by "
     "cap_rank, from one sequential pass per layer: cap500 (cap_rank < block_cap, the in_cap cells), cap1000 "
     "(cap_rank < block_cap_sensitivity) and, for a dataset of shared.extract_cells_by_dataset that is extracted "
     "without a cap (kidney), 'all' (every extracted cell); the accumulator holds the in_cap rows plus one row per "
     "block with cells in each further tier, so a dataset extracted with the cap (immune, lung) has the groups, "
     "rows and sums it had before; U_k and every state and dataset gene table use cap500",
     f"{SRC} cap_groups, cell_groups, block_sums, extraction_cap; G1 decision D4"),
    ("marg_edge_sets", "module_design", "Edge-set sizes for G1 (no statistic of two genes): E_ref = CollecTRI "
     "non-complex pairs mapped to extract genes (symbol, else feature_name, upper case; TF != target) with the TF a "
     "Lambert TF in U and the target in U, at each universe threshold; for the primary dataset only, an edge-state "
     "(e, k) is E1-eligible when both genes are in U_k and >= J_min donors have an eligible block of k in which each "
     "gene passes block_detected (two one-gene indicators of the same block), for J_min in (5, 8, 12, 16), the "
     "candidates of cond.j_min_rule; E1 = edges with >= 2 eligible states; the module reads the candidates from "
     "the text of cond.j_min_rule at import (it stops when the text no longer has the form 'J_min = N if ...; "
     "otherwise N if J = N passes; ...; otherwise N;'), and since a dataset run computes the E1 counts, "
     "cond.j_min_rule is one of the keys whose change makes the stored outputs stale (DATASET_KEYS)",
     f"{SRC} J_MIN_CANDIDATES, _j_min_candidates, edge_set_rows, map_reference_pairs; review of the G1 "
     "implementation (the candidates were a literal repeating the text)"),
    ("marg_design_cells", "module_design", "design_donors and design_libraries count the in_cap cells of eligible "
     "blocks with a state; design_libraries reports lib_decontx_nondom (the library of shared.library_genes) and the "
     "non-library fraction 1 - lib_decontx_nondom / lib_decontx_all (counts outside the library genes: dominant "
     "classes and every non-protein-coding source gene); design_runs gives, per eligible block and 10X run, the QC "
     "cells (exact when every QC cell of the block is extracted: <= block_cap_sensitivity QC cells, or a dataset "
     "extracted without a cap; else from the extract's optional block_runs.parquet, else NA), the extracted cells "
     "and the in_cap cells; design_run_ladder gives the run-split ladder of a dataset extracted without a cap; "
     "design_blocks lists every block of candidate cells of the extract's block table (n_10X_runs only for "
     "extracted blocks)", f"{SRC} design_tables, design_runs, design_run_ladder; G1 decisions D1 and D4"),
    ("marg_extract_consistency", "module_design", "marginals refuses an extract whose status is not complete, whose "
     "in_cap differs from cap_rank < block_cap, whose cap_rank lies outside 0..block_n_qc - 1 or repeats within a "
     "block, with cap_rank >= block_cap_sensitivity in a dataset extracted with the cap, with nonpositive library "
     "columns, with immune-compartment cells in lung or kidney, with a block whose extracted cells differ from "
     "min(n_qc, block_cap_sensitivity) (n_qc for a dataset extracted without a cap) or whose in_cap cells differ "
     "from min(n_qc, block_cap), with a count file whose content_sha256 differs from the extract identity, or whose "
     "blocks.parquet (block_runs.parquet) disagrees with cells.parquet or with states.state_of; an unrecognised "
     "shared.extract_cells_by_dataset text raises",
     f"{SRC} validate_extract, extraction_cap, check_block_counts, check_extract_blocks, read_extract_block_runs, "
     "_accumulate"),
    ("marg_g1_report", "module_design", "The G1 summary is built from the design tables, the dataset metas and "
     "pseudotime's design_lineages.csv (every column shown, so added columns need no change), tissue_state_counts.csv "
     "and donors.csv (the lineage tissue rule is read, not recomputed); paths are written relative to the repository "
     "or as EXT/BW paths, and no run-specific value (date, git head, timing) enters, so a rerun of 'tables' on the "
     "same inputs reproduces the file byte for byte; the run itself (date, common.git_state, "
     "common.stage_code_state, hashes of the summary and of the keys only 'tables' reads, the stale pseudotime "
     "rows, the dataset runs) goes to the run-specific g1_design_summary_run.json; the git and code state of a "
     "run (dataset or tables) are taken before it writes anything, so they describe the code and not the stage's "
     "own outputs",
     f"{SRC} write_tables, g1_summary, display_path; G1 memo fix C4"),
    ("marg_outcome_blind_check", "module_design", "Every stored array declares its axes (blocks or blocks,genes) and "
     "has at most one gene axis; no table has pair columns or association-like column names, and a gene occurs "
     "once per (stratum, state); in addition every output file, table column, HDF5 group, HDF5 array and HDF5 "
     "attribute (root, group and array attributes, scalars only) and every top-level key of marginals_meta.json "
     "must be on the dataset's allowlist of allowed_outputs (the columns each producer writes; the block-sum group "
     "'all' only for a dataset extracted without a cap), so a two-gene statistic stored under an innocuous one-gene "
     "name is caught; the check runs after every dataset (on the meta before it is written), on the combined design "
     "tables in a staging directory before they are moved into the tables directory, and as 'marginals check'",
     f"{SRC} two_gene_violations, allowed_outputs, column_violations, meta_violations; G1 memo fix C9"),
    ("marg_g1_kidney_ladder", "author_decision", "Kidney (run-split placebo) is extracted whole "
     "(shared.extract_cells_by_dataset): marginals adds the block-sum group 'all', keeps U_k on the in_cap cells, "
     "and reports per eligible block and 10X run the nested ladder in_cap (cap_rank < 500), cap_rank < 1000, the "
     "first 1000 cells of each run in cap_rank order and all cells (design_run_ladder and G1 summary section 10); "
     "the in_cap rung is the comparison with the immune run split, and no segment labels exist, so a run difference "
     "may be compositional; immune and lung outputs are unchanged by the code change",
     f"author decision at gate G1 (D4, option d), {AFTER_RUN}; it restores the n of the planned kidney design; "
     f"{SRC} design_run_ladder, cap_groups"),
    ("marg_g1_j_min_12", "author_decision", "J = 12 is added to the J_min candidates (5, 8, 12, 16): the G1 "
     "summary reports E1 at J_min = 12 and lists, per candidate, the analysis states with that many donors with an "
     "eligible 3p block, so the step from J_min = 8 (all analysis states) to 16 (two states) has a rung in between",
     f"author decision at gate G1 (D12, option b); J = 12 was added after the per-state donor counts were seen, "
     f"{AFTER_RUN}; the simulation budget is confirmed with the sim keys at F1; {SRC} J_MIN_CANDIDATES, "
     "_j_min_reach"),
    ("marg_prespecified_keys", "module_design", "The meta records exactly the PRESPECIFIED keys a dataset run reads "
     "or whose rule its outputs embody (DATASET_KEYS: shared block, caps, block_gene_detection, extract_cells, "
     "extract_cells_by_dataset, extract_strata, gene_set, dominant_gene_regex, library_genes, log_transform, "
     "size_factor_excluded_genes, counts_log_scale, counts_scale_L, universe keys, regime_eligibility, state_map, "
     "excluded_states, dedup_rule, datasets, and tf_list, gene_id_table and reference_primary, the rules of the "
     "TF flags, symbols and edge-set reference; leadlag lineages; cond j_min_rule, the J_min candidates of the E1 "
     "counts) and their hash; the keys only 'tables' reads "
     "(TABLES_KEYS: shared state_definition and assay_sensitivity; leadlag evaluability_screen, lineage_cells, "
     "lineage_tissue_rule, donor_rule) go to the run record; stored outputs are stale when the module VERSION, that "
     "hash or (where the extract is present) the extract identity changed, and 'tables' refuses stale outputs; an "
     "unlisted key (e.g. any other cond key) never makes them stale",
     f"{SRC} DATASET_KEYS, TABLES_KEYS, prespecified_used, stale_reasons, write_tables; G1 memo fix C17"),
    ("marg_extract_identity", "module_design", "The meta identifies the extract by its timestamp-free identity "
     "(extract_meta.json 'identity': selection, source, cells, genes and count contents, library rule; for an older "
     "extract the selection hash and the count files' content_sha256), never by the SHA-256 of extract_meta.json, "
     "which holds timestamps and timings; each count file's content_sha256 is checked against it when streamed; "
     "the meta (run-specific) also records common.git_state (head, dirty flag, digest of git status) and "
     "common.stage_code_state (code_state: git head, whether the code differs from it, digest of the changed code "
     "and run id; inside a reproduce_all run the driver's values, since git_state there reports a dirty tree "
     "whatever the code); neither enters a staleness key or a compared output",
     f"{SRC} extract_identity, run_dataset, META_KEYS; G1 memo fixes C5 and C3"),
    ("marg_g1_summary_text", "module_design", "G1 summary texts after gate G1, every number computed from the "
     "tables or metas: the states that can reach each J_min candidate; 'an eligible 3p block with a state'; the "
     "genes that are Lambert TFs only by their consortium ensembl_id column id (is_tf while the var index is not in "
     "the Lambert list, tested over every extract gene; the alternative id from the extract meta's list of genes "
     "whose ids differ, marked when the gene is not on it; e.g. HOMEZ); the "
     "lexical-parent proxy without a Cell Ontology example; the median QC cells of eligible blocks with one decimal "
     "when it is the mean of two values; the state map of default (a) (only the naive and activated CD4/CD8 "
     "merges; tissue-resident macrophage, colon macrophage and microglial cell separate, with their fate; "
     "'monocyte' and 'mononuclear phagocyte' dropped by definition, with their donors against the regime rule); the "
     "broad-class sensitivity sentence (QC cells left out, from the extract's design_for_g1.broad_class_coverage, "
     "and the pooled blocks' size and label mix); the 5' stratum as descriptive only, restricted to the "
     "3'-regime-eligible states, with its donor counts over those states only; in section 7, before every column of "
     "pseudotime's design_lineages.csv, its gate-G1 quantities by topic (the A5 root diagnostics and flags, lib_O and "
     "lib_O2 with their exclusions, the lib_nonE, shared-library and all-tissues Spearman, the random-projection, "
     "library-size and two-group placebos, the full-data B4 identity and the B4 stability of the half placebos, the "
     "half-sample flags) and each lineage's flags as stored, repeated in section 11",
     f"{SRC} g1_summary, PSEUDOTIME_G1_TABLES, _pseudotime_flags; G1 memo fix C14, decisions D3, D5, D6, D7, D9, "
     "D13, D14"),
    ("marg_e2_detection", "module_design", "E2 lineage-detection counts = E_ref pairs (primary U) with both "
     "genes detected in >= 10% (sensitivity 5%) of a lineage's cells (leadlag.evaluability_screen), from the "
     "integer n_nonzero and n_cells of pseudotime's gene_split.csv compared exactly (n_nonzero x denominator >= "
     "numerator x n_cells, the threshold as the fraction of its decimal text, as the pseudotime stage compares "
     "it), never from detect_frac, which the CSV stores rounded to 6 significant digits (200,000 nonzero of "
     "2,000,001 cells, 0.09999995, reads 0.1); a gene split without these columns (an earlier pseudotime "
     "version) gives no E2 rows and the G1 summary says so; counted before the R2_t screen, which is not computed "
     "in S1; written by 'tables', so the G1 summary needs a 'tables' run after the pseudotime stage",
     f"{SRC} e2_rows, lineage_detected, read_pseudotime; G1 memo fix C10"),
    ("marg_pseudotime_stale", "module_design", "'tables' compares each row of pseudotime's design_lineages.csv "
     "with the current pseudotime stage as the stage itself does: the module version, the hashes of the "
     "PRESPECIFIED leadlag and shared keys it reads and, for a row made from the canonical extract while that "
     "extract is present, the extract identity (selection, decontX count content, cell and gene columns read; no "
     "count is read); a stale row is marked, not refused, because a full rerun runs 'marginals all' before the "
     "pseudotime stage: a STALE line at the top of section 7 and in section 11 of the G1 summary naming the "
     "lineages and the differing fields, the E2 rows of these lineages flagged in section 5 (no column is added to "
     "design_edge_sets.csv), a printed warning and pseudotime_stale in g1_design_summary_run.json; E2 rows of a "
     "lineage with a gene split but no row in the table are marked as not checked; missing pseudotime outputs are "
     "reported as missing",
     f"{SRC} pseudotime_stale, read_pseudotime, write_tables, g1_summary; review of the G1 implementation"),
    ("marg_broad_class_pooling", "module_design", "broad_class_pooling: a pooled broad block is donor x tissue x "
     "broad_cell_class x stratum over the in_cap cells of every extracted label block (the eligible blocks and the "
     "lineage blocks below block_min_cells, as the sensitivity pools them), counted when its label blocks hold >= "
     "block_min_cells QC cells together; its in-cap label mix is compared by total-variation distance with the "
     "QC-proportional mix over the extracted labels (label block b weighs n_qc(b) times the share of its in_cap "
     "cells in the broad block; exact when a label block lies in one broad class), over the blocks with >= 2 "
     "labels; also counted: pooled blocks above block_cap in_cap cells; the labels the extraction leaves out are in "
     "neither mix (the extract's coverage counts them); labels and cell counts only",
     f"{SRC} broad_class_pooling; G1 decision D13"),
]


def rows() -> list[dict]:
    revised = {r[0] for r in G1}
    out = []
    for i, it, n in DESIGN:
        if i in revised:
            out.append(dict(id=f"{i}~s1", date=DATE, status="superseded", item=it,
                            note=f"{n}; superseded on {DATE_G1} ({i})"))
        else:
            out.append(dict(id=i, date=DATE, status="module_design", item=it, note=n))
    out += [dict(id=i, date=DATE_G1, status=stt, item=it, note=n) for i, stt, it, n in G1]
    return out
