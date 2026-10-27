"""Decision-log rows of the marginals stage (module ``marginals``, ``sagmb.data.marginals`` and
``sagmb.data.states``): implementation choices of the outcome-blind data layer that do not depend on any result.

    python -m sagmb.decisions write marginals      # once the module is registered in decisions.ROW_MODULES

Only per-gene and design quantities are involved; no row refers to a statistic of two genes.
"""
from __future__ import annotations

DATE = "2026-10-26"
SRC = "src/sagmb/data/marginals.py"
STATES = "src/sagmb/data/states.py"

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


def rows() -> list[dict]:
    return [dict(id=i, date=DATE, status="module_design", item=it, note=n) for i, it, n in DESIGN]
