"""Decision-log rows of the pseudotime stage (module ``leadlag``, ``sagmb.leadlag.pseudotime``): implementation
choices where PRESPECIFIED ``leadlag`` is silent.  None depends on a pair outcome; scanpy defaults are used where
the protocol is silent, and every such default is recorded here.  Rows dated 2026-10-27 were added or revised after
the S1 review (TF forcing, library caveat, R2_t, half composition, canonical outputs, load guard); the 20k-subset
smoke runs looked at design quantities and ordering-gene DPTs only.

The rows of gate G1 (``G1``, also dated 2026-10-27) implement the G1 decisions on the root rule (A5), the ordering
libraries, the placebo halves (B4) and the two-group placebo; those choices were made on design quantities seen
after the full-data S1 run, and each such row says so.  A row whose rule G1 replaced is kept as superseded: under
its own id when the new rule has another id (``pt_library_caveat``), as ``<id>~s1`` when the new row keeps the id
(``pt_root``, ``pt_hvg``, ``pt_quantile_time``), as the ``pre.*`` rows of ``decisions_s1`` do.  The implementation
review of 2026-10-27 (before the rerun) corrected ``pt_ordering_library`` in place (ig genes of O and O2 are outside
lib_O and lib_O2), took the descriptive shared.state_definition out of the keys read (``pt_prespecified_keys``),
added the code state to run_info.json, taken before any computation (``pt_run_info``), made the stage refuse an
extract of another library rule (``pt_extract_library_rule``) and made --no-halves refuse stored halves of another
design (``pt_half_resume``); no real-data output of the earlier G1 wording exists (module version 3; the rerun
restarts every half).

    python -m sagmb.decisions write leadlag
"""
from __future__ import annotations

DATE = "2026-10-26"
REVISED = "2026-10-27"
G1 = "2026-10-27"
SRC = "src/sagmb/leadlag/pseudotime.py"
POST_LOOK = "made on design quantities seen after the full-data run"

# (id, item, note[, date[, status]])
DESIGN = [
    ("pt_lineage_states", "Lineage states are cell_type labels mapped by sagmb.data.states.state_of (shared.state_map "
     "and shared.excluded_states: merged into the parent, generic labels dropped), the same function as the "
     "marginals; the run stops when the extract's lineage_state flag disagrees with it for any label (so the state "
     "rules of extract, states and pseudotime cannot diverge silently); the extract rows are re-checked against "
     "shared.cell_qc and cells with lib_decontx_nondom <= 0 are excluded, both counted in diagnostics.json",
     f"{SRC} lineage_cells, lineage_flag_mismatches", REVISED),
    ("pt_tissue_rule_counts", "The tissue rule counts lineage cells (10x 3' v3, in_cap, QC) per tissue x state, "
     "pooled over donors; the all-tissues sensitivity reuses the gene split of the primary cells and runs the "
     "full-data DPT only (no plasmode, placebo or half-samples)", f"{SRC} tissue_rule, run_lineage"),
    ("pt_split_marginals", "Detection (count > 0) and mean log1p_cp10k expression of each gene are computed over the "
     "primary (tissue-restricted) lineage cells; they are per-gene marginals; the mean uses lib_decontx_nondom "
     "(shared.library_genes), so the D1 library moved 38 / 30 / 50 genes across a decile boundary and the "
     "seeded split of the S1 rerun relabels 2,170 / 2,216 / 2,417 split genes of B_plasma / mono_macro / "
     "AT2_AT1 (set sizes and forced status unchanged)", f"{SRC} run_lineage"),
    ("pt_forced_mapping", "Reference symbols (CollecTRI with complexes split into member genes, DoRothEA A/B, "
     "TRRUST and the literature subset; TFs and targets) map to the extract gene of the HGNC-approved symbol and to every extract gene whose "
     "symbol or feature_name equals the symbol; a symbol matched by neither maps to every extract gene that has it "
     "as an HGNC previous or alias symbol, and a still unmatched non-complex symbol with an OmniPath copy suffix "
     "(e.g. C4B_2) to the gene of its prefix (conservative: forcing only removes genes from O and O2); unmapped "
     "symbols are listed in gene_split_unmapped.csv", f"{SRC} reference_symbols, forced_genes", REVISED),
    ("pt_split_tf_forced", "Every Lambert TF of the extract (genes.is_tf) is forced into the evaluation set (E_forced, "
     "forced_via lambert_tf when no reference names it), in addition to the reference genes of "
     "leadlag.gene_split.forced_evaluation: the TFs are the nodes of the C3 network (TFs x U) and the regulators of "
     "C2, so with no TF in O or O2 no edge of C2 or C3 enters the HVG/PCA/kNN/diffusion computations before F2 "
     "(review finding: the subset's O held 5 TFs and O2 3); conservative, it only removes genes from O and O2; "
     "now part of PRESPECIFIED leadlag.gene_split.forced_evaluation", f"{SRC} gene_split", REVISED),
    ("pt_split_excluded_classes", "Expressed genes of shared.universe_excluded_classes (mt, rp, hb) that are not "
     "forced are in none of O, O2, E_extra (set excluded_class): they are outside the gene universe and would make "
     "the ordering follow technical axes", f"{SRC} gene_split"),
    ("pt_split_allocation", "Deciles of mean log-expression among the split candidates by ordinal rank (ties by "
     "Ensembl id); within each decile the genes sorted by Ensembl id are permuted with stream "
     "leadlag.gene_split.<lineage> and labelled O, O2, O, E_extra in turn (counts within 1 of 1/2, 1/4, 1/4)",
     f"{SRC} gene_split"),
    ("pt_library_caveat", "Caveat: the ordering expression x_O = log1p(1e4 Y_O / lib_decontx_nondom) (also O2 and "
     "every half) uses the shared library, which sums the counts of every non-dominant gene, the E genes included; "
     "the pseudotime therefore sees the E genes' noise through this one per-cell sum (design-leadlag section 4 "
     "says it never sees it).  Sensitivity: the full-data DPT with lib_nonE = lib_decontx_nondom minus the counts "
     "of the non-dominant E genes (gene_class empty, the classes of lib_*_nondom; cells with lib_nonE <= 0 "
     "excluded and counted), sensitivity_lib_nonE.parquet; its Spearman with the primary u and the median E-gene "
     "share of the library are in design_lineages.csv (lib_nonE_spearman, lib_E_share_median)",
     f"{SRC} run_lineage; superseded on {G1} by PRESPECIFIED leadlag.ordering_library (pt_ordering_library): the "
     "shared library is now a sensitivity", REVISED, "superseded"),
    ("pt_temporal_r2", "Temporal R2_t of every E gene (E_forced and E_extra), one gene at a time, on the full-data "
     "u (cells with a finite DPT): y = x - alpha_d with x the log1p_cp10k value; m = local-linear Gaussian-kernel "
     "smoother (h = 0.05) on 400 equal bins of u (cells at their bin centre); donor fixed effects by backfitting "
     "from alpha = 0, 10 rounds of an m-step and an alpha-step (alpha_d = mean over donor d of x - m, centred so "
     "that sum_d n_d alpha_d = 0), then a final m-step; R2_t = 1 - sum (y - m(u))^2 / sum (y - mean y)^2, computed "
     "exactly from bin and donor sums; r2_t_unadjusted uses alpha = 0.  The E2 evaluability screen (detection >= "
     "10% of the lineage cells and R2_t >= 0.01; design-leadlag section 3) is counted per gene (n_E_screen, "
     "n_tf_screen).  Implements the curve estimator of design-leadlag section 3 for one gene (PRESPECIFIED "
     "leadlag.temporal_r2 and leadlag.evaluability_screen)", f"{SRC} temporal_r2, smoother_matrix", REVISED),
    ("pt_hvg~s1", "scanpy highly_variable_genes(flavor='seurat', n_top_genes=2000) on the log1p_cp10k values of the "
     "ordering genes only (scanpy defaults otherwise: 20 mean bins); when the ordering set has <= 2000 genes, every "
     "gene with a normalised dispersion is used (hvg_all_of_O in design_lineages.csv)",
     f"{SRC} run_dpt; superseded on {G1} (pt_hvg): the ordering expression has its own library (pt_ordering_library)",
     DATE, "superseded"),
    ("pt_hvg", "scanpy highly_variable_genes(flavor='seurat', n_top_genes=2000) on the ordering expression only: "
     "x_O = log1p(1e4 Y_O / lib_O) of the O genes, x_O2 = log1p(1e4 Y_O2 / lib_O2) of the O2 genes for the plasmode "
     "(PRESPECIFIED leadlag.ordering_library; scanpy defaults otherwise: 20 mean bins); when the ordering set has "
     "<= 2000 genes, every gene with a normalised dispersion is used.  Protocol asymmetry: O has more than 2000 "
     "genes, so the primary ordering uses 2000 HVGs of O, while O2 has fewer and the plasmode uses every O2 gene; "
     "recorded in design_lineages.csv (n_hvg and hvg_all_of_O for O, n_hvg_plasmode and hvg_all_of_O2 for O2)",
     f"G1 decision D7 (iii) (the ordering library), {POST_LOOK}; {SRC} run_dpt, run_lineage", G1),
    ("pt_pca", "Zero-centred PCA of the HVG log-expression without scaling to unit variance (scanpy pp.pca default, "
     "as in the legacy sp29 pipeline), svd_solver='arpack', random_state=0, 30 components (fewer only when the "
     "HVGs or cells are fewer); each PC's sign is set so that its largest-|loading| gene is positive",
     f"{SRC} run_dpt"),
    ("pt_knn", "Exact kNN: scanpy pp.neighbors(transformer='sklearn'), i.e. sklearn KNeighborsTransformer with "
     "algorithm='brute', Euclidean distance on the 30 PCs; n_neighbors = 15 counts the cell itself (scanpy "
     "convention); connectivities method 'umap' (scanpy default)", f"{SRC} run_dpt"),
    ("pt_diffmap_dpt", "scanpy tl.diffmap(n_comps=10, random_state=0) and tl.dpt(n_dcs=10, n_branchings=0) as "
     "implemented in scanpy 1.10 (the stationary component is included; DPT scaled to a maximum of 1 over finite "
     "values); cells outside the root's connected component have infinite DPT and are excluded from u and counted",
     f"{SRC} run_dpt"),
    ("pt_root~s1", "Root = the root-state cell nearest (Euclidean, 30 PCs of the run) the mean of the root-state "
     "cells' PCs, ties to the lowest position; root jitter in a half: k = ceil(0.10 x root-state cells of the half) "
     "nearest candidates, one drawn uniformly with stream leadlag.half_root.<lineage>.<kind>.h<id>",
     f"{SRC} choose_root (rule A1 of design-leadlag section 4); superseded on {G1} (pt_root)", DATE, "superseded"),
    ("pt_root", "Root rule A5 (PRESPECIFIED leadlag.dpt.root), chosen after the diffusion map of each run (full data, "
     "plasmode, sensitivities, every half): DC1 = the column of X_diffmap with the largest eigenvalue below 0.9994 "
     "(scanpy's comparison on the stored float32 value; ties to the lowest index), multiplied by -1 when its median "
     "over the terminal-state cells (the last state of the lineage) is below its median over the root-state cells "
     "(equal medians keep the sign; a run without terminal-state cells keeps it and is flagged); extreme set = the "
     "ceil(0.10 n_root) root-state cells with the smallest oriented DC1 (ceil computed exactly; ties to the lowest "
     "position); DPT space = the components with eigenvalue < 0.9994, each times lambda/(1 - lambda) in float64 "
     "(the weighted part of scanpy 1.10's Neighbors._get_dpt_row, whose unweighted stationary term is left out); "
     "root = the medoid (smallest sum of Euclidean distances to the other members; ties to the lowest position), "
     "deterministic on the full data; in a half the half's own extreme set and medoid, then a uniform draw among "
     "the ceil(0.10 x extreme-set size) members nearest the medoid (the medoid included) with stream "
     "leadlag.half_root.<lineage>.<kind>.h<iii>; positions are the run's cell order (cells.parquet row order).  "
     "Recorded per run: DC1 index, eigenvalue and sign, the AUC of oriented DC1 of terminal against root-state "
     "cells (Mann-Whitney, ties 1/2), auc_flag when AUC < 0.75 or undefined (flagged runs are kept), the root's "
     "rank among the root-state cells on oriented DC1 (1 = smallest) and the share of root-state cells beyond it, "
     "the medoid row, connected components (flagged when > 1; cells outside the root's component have infinite "
     "DPT and are excluded and counted)",
     "A dated deviation from design-leadlag section 4 (root-type cell nearest the root-type PCA centroid, rule A1), "
     f"{POST_LOOK}: the rule was chosen on half-sample stability of application halves (no pair outcome); the 1% "
     f"jitter width and the 0.75 AUC flag were set after the look; {SRC} choose_root, dpt_space, run_dpt", G1),
    ("pt_quantile_time~s1", "u = (midrank(t) - 1/2) / n with average ranks over the finite DPT values of the run; "
     "the placebo orderings and the library-size rank use the cells with a finite full-data DPT",
     f"{SRC} quantile_time; superseded on {G1} (pt_quantile_time): placebos in the halves and two-group placebos",
     DATE, "superseded"),
    ("pt_quantile_time", "u = (midrank(t) - 1/2) / n with average ranks over the finite DPT values of the run; the "
     "projection and library-size placebos rank over the cells with a finite DPT of their own run (the full-data "
     "placebos over the cells with a finite full-data DPT, the B4 and library-size placebos of a half over the "
     "half's cells with a finite half DPT); the two-group placebos involve no DPT: u = (position - 1/2) / n over "
     "every lineage cell of the run (the full data or the half)",
     f"G1 decisions D6 and D9, {POST_LOOK}; {SRC} quantile_time, projection_placebo, library_placebo, "
     "two_group_orderings", G1),
    ("pt_donor_halves", "Donors = every donor with a primary lineage cell; half a holds floor(D/2) donors and half "
     "b the rest; when 2 x (distinct pairs) <= S all pairs are listed in lexicographic order (even D: the halves "
     "containing the first donor), otherwise S/2 distinct pairs are drawn in sequence with stream "
     "leadlag.halves.<lineage>.donor; --halves N runs the first N halves of the same design",
     f"{SRC} donor_half_design"),
    ("pt_cell_halves", "When the donor rule fails (M7c) donor halves are still run and S cell halves (S/2 "
     "complementary pairs) are added: each donor's cells are halved (an odd cell to a random side) with stream "
     "leadlag.halves.<lineage>.cell", f"{SRC} cell_half_design"),
    ("pt_half_composition", "Every half of the design records its cells per lineage state, flagged (state_flag) when "
     "a state has fewer than 20 cells (the donor rule's per-tertile minimum), its donors and its Kish effective "
     "number of donors (sum n_d)^2 / sum n_d^2 (critique M-10: donor-weighted effective df); design_lineages.csv "
     "gives the lineage's Kish number and top-donor share, the minimum and median Kish number over the donor halves "
     "and the number of flagged halves of the whole design (independent of --halves); flagged halves are kept",
     f"{SRC} half_composition, _half_summary", REVISED),
    ("pt_donor_rule_tertiles", "Tertiles of the full-data u: [0, 1/3), [1/3, 2/3), [2/3, 1]; a donor meets the rule "
     "with >= 20 cells in each", f"{SRC} donor_table, donor_rule"),
    ("pt_placebo", "Random projections: v_j = z_j / |z_j| with z_j ~ N(0, I_30) from stream "
     "leadlag.placebo.<lineage>.proj<jj> (j = 00..19), ordering = u of (PCs of the full-data O run) v_j; "
     "library-size placebo = u of lib_decontx_nondom (shared.library_genes, not the ordering library), both over "
     "the cells with a finite full-data DPT", f"{SRC} placebo_orderings", REVISED),
    ("pt_gap", "Gap = max_i (t_(i+m+1) - t_(i)) / (t_max - t_min) over the sorted finite DPT values with m = "
     "ceil(window_cell_frac n) - 1 computed exactly (window_cell_frac = 0.005 of PRESPECIFIED leadlag.gap_flag), "
     "i.e. the widest interval whose open interior holds fewer than 0.5% of the cells; gap_flag when > "
     "leadlag.gap_flag.threshold (0.2)", f"{SRC} gap_statistic", REVISED),
    ("pt_donor_diagnostics", "Cramer's V without bias correction of donor (and of tissue) x u decile; donor "
     "coverage = fraction of the 10 u deciles holding >= 1 cell of the donor, with the 5%-95% u range per donor; "
     "half-sample stability = Spearman of each half's u with the full-data u on the half's cells",
     f"{SRC} cramers_v, donor_table"),
    ("pt_half_resume", "Each half is stored as <kind>_h<id>.parquet and <kind>_h<id>_placebo.parquet plus a .json "
     "record (written last); stored halves are reused only when halves/design.json (fingerprint of the ordering "
     "matrix with lib_O and the cells in the ordering, cells, donors, states, lib_decontx_nondom, O genes, the "
     "hashes of the PRESPECIFIED keys the stage reads and the module version, plus the design) matches and the "
     "recomputed full-data placebo equals the placebo.parquet the stored halves were made with: its SHA-256 "
     "(column names, rows, u, NaN positions) is kept in halves/placebo_ref.json, written before the first half of "
     "a placebo is computed; otherwise the run stops (StaleHalves; the CLI exits 1 with the reason; --no-halves "
     "also refuses to summarise such halves, whether their design record or their placebo differs) unless "
     "--restart-halves, which discards the refused halves (matching halves are resumed with or without the flag); "
     "placebo.parquet and the reference are written only after the check has passed, so a refused run leaves both "
     "as they were and its repetition is refused again; --no-halves rewrites halves.parquet and halves_summary.csv "
     "from the halves it summarises and removes both when there are none, so assembled halves never outlive the "
     "design they were made for; module version 3 (G1) refuses every half of the earlier protocol",
     f"{SRC} run_halves, prepare_halves_dir, _design_problem, check_halves_placebo, placebo_sha256, run_lineage; "
     "the --no-halves refusal of another design record and the removal of its assembled halves were added in the "
     "implementation review of 2026-10-27, before the rerun (a check of stored outputs, not a design choice)", G1),
    ("pt_load_guard", "common.machine_status is checked before each lineage and before every half; while busy it "
     "polls every 60 s for at most --wait-busy MIN minutes (default 0, or SAGMB_WAIT_BUSY), then the CLI exits 75 "
     "(the exit code of extract and reproduce_all for a busy machine; stored halves are kept and a rerun resumes); "
     "--force-busy or SAGMB_FORCE_BUSY=1 (exported by reproduce_all --force-busy) skips it.  The checks also run "
     "under reproduce_all (SAGMB_RUN_ID), whose guard covers only the start of the stage",
     f"{SRC} wait_for_machine, main", REVISED),
    ("pt_canonical_outputs", "A run whose extract is not OUT_EXT/extract/<dataset> of the lineage, or whose "
     "extract_meta.json names another dataset (the 20k subset, a fixture), is refused unless --out (and, from the "
     "CLI, --tables-dir) point outside the defaults; design_lineages.csv rows carry the extract dataset, whether it "
     "is canonical, the extract identity (pt_extract_identity), the hashes of the PRESPECIFIED keys read "
     "(pt_prespecified_keys) and the module version; build_design_table refuses (writes nothing) when a stored "
     "lineage has a stale version or hash, and for common.TABLES also when its extract is not canonical or the "
     "canonical extract changed since the run (checked when that extract is present)", f"{SRC} check_targets, "
     "diagnostics_problems, build_design_table", G1),
    ("pt_run_info", "Run-specific values are written to run_info.json and the per-half .json records only: timings, "
     "the git head, code_state = common.stage_code_state() (the code the stage ran: git_head, dirty_code, "
     "code_sha256 and run_id; inside a reproduce_all run the driver's values at the start of the stage, as in its "
     "timing row) and git_state = common.git_state() (head, dirty flag, SHA-256 of git status --porcelain of the "
     "whole working tree, the pipeline's own records included, so it is dirty inside every driver run whatever the "
     "code); both are taken once before any computation (main takes them for every lineage of the process, so that "
     "an edit of the working tree during a run is never recorded as the code a lineage ran); neither enters an "
     "identity or staleness hash (the half fingerprint, the PRESPECIFIED hashes); diagnostics.json, "
     "halves_summary.csv, the parquet outputs, halves/design.json and design_lineages.csv hold none of them, so "
     "that a repeat run gives byte-identical files", f"{SRC} code_records, run_lineage, main", G1),
    ("pt_threads_io", "Thread pools are capped at run time (threadpoolctl, numba, scanpy n_jobs) to "
     "shared.threads_per_process; counts are read from the extract in contiguous windows of 10,000 rows",
     f"{SRC} limit_threads, read_lineage_counts"),
    ("pt_outcome_blind", "Only the columns of O (O2 for the plasmode) enter HVG selection, PCA, kNN, the diffusion "
     "map and the ordering library; no TF and no gene of a C2 pair set is in O or O2 (genes named only by DoRothEA "
     "C/D may be: they enter the control-exclusion rule, never an evaluated pair, and with no TF in O no O x O "
     "covariance is a C1-C4 reference edge; non-edge pair controls (C1 N2) can have both genes in an ordering set, "
     "and their pool rule is written at F1); R2_t, detection and mean are one-gene quantities; no "
     "in-sample or all-gene pseudotime and no PCA over evaluation genes is computed before F2; no PCA spectrum or "
     "loading is written (the full-data loadings W of the B4 placebos are recomputed in every run, only the "
     "diffusion eigenvalues are stored); every run checks its outputs (two_gene_violations: every table a permitted "
     "output with permitted columns only, an allowlist per file; no pair columns, no association-like column names, "
     "one gene per row) and design_lineages.csv holds design quantities only (no run times)",
     f"{SRC} two_gene_violations, OUTPUT_COLUMNS; plan section 4", G1),
]

# gate G1 (2026-10-27)
G1_ROWS = [
    ("pt_ordering_library", "Ordering libraries (PRESPECIFIED leadlag.ordering_library): x_O = log1p(1e4 Y_O / lib_O) "
     "for the O ordering (full data, every half and its B4 placebos, the all-tissues sensitivity) and x_O2 = "
     "log1p(1e4 Y_O2 / lib_O2) for the plasmode, lib_O / lib_O2 = per-cell sums of the decontX counts of the "
     "lineage's O / O2 genes of shared.library_genes (gene_class empty in gene_split.csv; cells.parquet lib_O, "
     "plasmode.parquet lib_O2, the lib_O of cells_all_tissues.parquet); O and O2 genes of a class of "
     "shared.dominant_gene_regex (ig: expressed, non-forced genes, which gene_split does not exclude, since only "
     "shared.universe_excluded_classes mt, rp and hb are excluded; on the data none occurs) stay ordering "
     "features (columns of x_O and x_O2, HVG candidates) but are outside lib_O and lib_O2, so both are partial sums "
     "of lib_decontx_nondom (the run stops otherwise); their numbers are reported (n_O_outside_library, "
     "n_O2_outside_library); every half takes the full-data x_O rows and lib_O > 0 flags of its cells (lib_O is a "
     "per-cell sum; the stored column is never read back); cells with a library <= 0 keep a zero row (also when "
     "they hold ig counts), are left out of that ordering (dpt and u NaN) and counted; R2_t and the evaluation "
     "genes keep "
     "log1p(1e4 Y / lib_decontx_nondom); sensitivities on the full data: lib_nonE = lib_decontx_nondom minus the "
     "counts of the non-dominant E genes (sensitivity_lib_nonE.parquet) and the shared library lib_decontx_nondom "
     "(sensitivity_shared_lib.parquet); reported: the E-gene share of lib_decontx_nondom (median, q90), the "
     "quantiles of lib_O and lib_O2 and their exclusions, and the Spearman of each sensitivity ordering with the "
     "primary (lib_nonE_spearman, shared_lib_spearman)",
     f"G1 decision D7 (iii), {POST_LOOK}; supersedes pt_library_caveat; the memo premise ('O and O2 hold only "
     "protein-coding non-dominant genes') is not guaranteed by the rule for ig (expressed, non-forced ig genes "
     "would enter O, O2 or E_extra) and the libraries were made to exclude them in the implementation review "
     "before the rerun; on the data none occurs (the 3 ig-class genes of the extracts, IGLL1, JCHAIN and IGLL5, "
     "are reference-forced; n_O_outside_library = n_O2_outside_library = 0 in the S1 rerun), "
     f"{POST_LOOK} (PRESPECIFIED leadlag.ordering_library reworded on 2026-10-27); {SRC} library_columns, "
     "ordering_library, ordering_expression, run_ordering, run_lineage"),
    ("pt_placebo_halves", "B4 placebos in every half (PRESPECIFIED leadlag.placebo_orderings.half_samples): "
     "projection j = u of X_h W_h W_h^T g_j, computed as (half PCs) (W_h^T g_j) with the half's sign-fixed loadings "
     "W_h on its HVGs and g_j = W v_j (W the sign-fixed loadings of the full-data O run, in memory only), g_j "
     "restricted to the half's HVGs and 0 for a half HVG outside the full-data HVGs; u over the half's cells with "
     "a finite half DPT; library-size placebo = u of lib_decontx_nondom over those cells; stored per half in "
     "halves/<kind>_h<iii>_placebo.parquet (float32 u, exact in ranks) with the two-group orderings; each half "
     "record holds the Spearman of every placebo with the full-data placebo on the half's cells next to that of "
     "the real ordering; the fixed-direction sensitivity (u of x g_j within the half) equals the full-data "
     "placebo restricted to the half in ranks and is not stored; the full-data identity is checked in every run on "
     "the scores: the run stops when max |PCs W^T W v_j - PCs v_j| / max |PCs v_j| over j and the finite cells "
     "exceeds 1e-3 (a module tolerance: W^T W = I holds to the float32 rounding of the loadings, about 1e-6, while a "
     "construction error gives an error of order 1); recorded as b4_full_max_rel_error, with the minimum Spearman "
     "of the B4 and stored full-data u (b4_full_spearman_min, below 1 only by swaps of near-tied cells); a resumed "
     "half run refuses to continue unless the recomputed full-data placebo equals the placebo.parquet the stored "
     "halves were made with (pt_half_resume)",
     f"G1 decision D6 (B4 primary, B1 = B2 the zero-ordering-error sensitivity, half PCs times v_j (B3) not used), "
     f"{POST_LOOK}; {SRC} projection_placebo, b4_identity_error, run_halves, check_halves_placebo"),
    ("pt_placebo_two_group", "Two-group placebo orderings (PRESPECIFIED leadlag.placebo_orderings.two_group): 20 per "
     "lineage; ordering j puts the root-state cells first and all other lineage cells after, each group in "
     "uniformly random order (one generator per ordering: a permutation of the root-state positions, then one of "
     "the others), u = (position - 1/2) / n over all lineage cells of the run (no DPT); streams "
     "leadlag.placebo_two_group.<lineage>.<jj> on the full data (placebo_two_group.parquet) and "
     "leadlag.placebo_two_group.<lineage>.<jj>.<kind>.h<iii> in each half (the half's placebo parquet); j has two "
     "digits and the half id three, as the other streams; one-ordering quantities only",
     f"G1 decision D9 (c), {POST_LOOK} (after the placebo-u correlations were seen); {SRC} two_group_orderings"),
    ("pt_prespecified_keys", "Staleness is judged on the PRESPECIFIED keys the stage reads, not on whole sections: "
     "PSEUDOTIME_KEYS (leadlag lineages, lineage_cells, lineage_tissue_rule, lineage_tissue_sensitivity, "
     "gene_split, dpt, half_samples, donor_rule, placebo_orderings, plasmode_ordering, gap_flag, literature_subset, "
     "temporal_r2, evaluability_screen, half_state_min, ordering_library) and SHARED_KEYS (seed, assay_primary, "
     "extract_strata, cell_qc, block_cap, counts_log_scale, log_transform, library_genes, "
     "size_factor_excluded_genes, excluded_states, state_map, dominant_gene_regex, universe_excluded_classes, "
     "tf_list, gene_id_table, reference_primary, reference_sensitivities; not the descriptive state_definition, "
     "which no part of the stage reads: sagmb.data.states reads state_map and excluded_states); their hashes "
     "(prespecified_leadlag_sha256, prespecified_shared_sha256) are stored in diagnostics.json and "
     "design_lineages.csv and enter the half fingerprint; keys this stage does not read (the C2 analysis keys of F1, "
     "cond, sim) leave the stored lineages and halves current; the literals of the module (tissue minimum, 1% "
     "detection, root-rule and jitter fractions, eigenvalue threshold, AUC flag, R2_t constants, gap window, "
     "literature SHA-256, placebo counts) are read from these texts at import, which stops on a text that no "
     "longer holds them; module version 3",
     f"review finding C16 of the G1 decision memo (with C8); {SRC} prespecified_hashes, prespecified_used, "
     "diagnostics_problems, _fingerprint"),
    ("pt_split_integer_counts", "gene_split.csv and gene_temporal.parquet store the integer n_nonzero (lineage cells "
     "with a count > 0) and n_cells next to detect_frac; the expressed rule (>= 1%) and the E2 detection screen "
     "(>= 10%) compare n_nonzero x denominator >= numerator x n_cells in integers (the fractions of the decimal "
     "texts), so that no threshold depends on the rounding of a stored fraction",
     f"review finding C10 of the G1 decision memo; {SRC} gene_split, _screen_counts"),
    ("pt_extract_identity", "The extract a lineage read is identified by extract_meta.json selection.selection_sha256 "
     "and layers.decontx.content_sha256 (the content hash of the count file read) plus content hashes of the "
     "cells.parquet and genes.parquet columns the stage reads (libraries included), not by the SHA-256 of "
     "extract_meta.json, which holds timestamps and timings; diagnostics.json and design_lineages.csv "
     "(extract_selection_sha256, extract_counts_decontx_content_sha256, extract_cells_content_sha256, "
     "extract_genes_content_sha256) hold no run-specific bytes",
     f"review finding C5 of the G1 decision memo; {SRC} extract_identity, frame_content_sha256"),
    ("pt_extract_library_rule", "The stage reads lib_decontx_nondom (cells.parquet) and gene_class (genes.parquet: "
     "which O and O2 genes count towards lib_O and lib_O2, the split's excluded classes) as the extract wrote them, "
     "under the library rule of its run (sagmb.data.extract.library_rule: the PRESPECIFIED keys that define "
     "lib_<layer>_nondom and the gene classes, shared.library_genes and dominant_gene_regex among them); a run "
     "refuses an extract whose extract_meta.json layers.decontx.library_rule_sha256 is absent or not the current "
     "rule's hash, or whose gene_class differs from the class the current shared.dominant_gene_regex gives the "
     "gene's feature_name (StaleExtract, before anything is written; the CLI checks every target lineage up front "
     "and exits 1), and build_design_table refuses such a canonical extract for common.TABLES; after a change of "
     "the rule the extract is rerun first (it recomputes its libraries from the count files)",
     "implementation review of 2026-10-27, before the rerun (a check of the inputs, not a design choice; without "
     "it a run after a change of shared.dominant_gene_regex recorded the new hash while lib_O and lib_O2 followed "
     f"the classes of the old one); {SRC} library_rule_problems, check_library_rule, diagnostics_problems, main"),
]


def rows() -> list[dict]:
    out = []
    for r in DESIGN + G1_ROWS:
        out.append(dict(id=r[0], date=r[3] if len(r) > 3 else (G1 if r in G1_ROWS else DATE),
                        status=r[4] if len(r) > 4 else "module_design", item=r[1], note=r[2]))
    return out
