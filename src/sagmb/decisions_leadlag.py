"""Decision-log rows of the pseudotime stage (module ``leadlag``, ``sagmb.leadlag.pseudotime``): implementation
choices where PRESPECIFIED ``leadlag`` is silent.  None depends on a result; scanpy defaults are used where the
protocol is silent, and every such default is recorded here.  Rows dated 2026-10-27 were added or revised after
the S1 review (TF forcing, library caveat, R2_t, half composition, canonical outputs, load guard); the 20k-subset
smoke runs looked at design quantities and ordering-gene DPTs only.

    python -m sagmb.decisions write leadlag
"""
from __future__ import annotations

DATE = "2026-10-26"
REVISED = "2026-10-27"
SRC = "src/sagmb/leadlag/pseudotime.py"

# (id, item, note[, date])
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
     "primary (tissue-restricted) lineage cells; they are per-gene marginals", f"{SRC} run_lineage"),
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
     f"{SRC} run_lineage", REVISED),
    ("pt_temporal_r2", "Temporal R2_t of every E gene (E_forced and E_extra), one gene at a time, on the full-data "
     "u (cells with a finite DPT): y = x - alpha_d with x the log1p_cp10k value; m = local-linear Gaussian-kernel "
     "smoother (h = 0.05) on 400 equal bins of u (cells at their bin centre); donor fixed effects by backfitting "
     "from alpha = 0, 10 rounds of an m-step and an alpha-step (alpha_d = mean over donor d of x - m, centred so "
     "that sum_d n_d alpha_d = 0), then a final m-step; R2_t = 1 - sum (y - m(u))^2 / sum (y - mean y)^2, computed "
     "exactly from bin and donor sums; r2_t_unadjusted uses alpha = 0.  The E2 evaluability screen (detection >= "
     "10% of the lineage cells and R2_t >= 0.01; design-leadlag section 3) is counted per gene (n_E_screen, "
     "n_tf_screen).  Implements the curve estimator of design-leadlag section 3 for one gene (PRESPECIFIED "
     "leadlag.temporal_r2 and leadlag.evaluability_screen)", f"{SRC} temporal_r2, smoother_matrix", REVISED),
    ("pt_hvg", "scanpy highly_variable_genes(flavor='seurat', n_top_genes=2000) on the log1p_cp10k values of the "
     "ordering genes only (scanpy defaults otherwise: 20 mean bins); when the ordering set has <= 2000 genes, every "
     "gene with a normalised dispersion is used (hvg_all_of_O in design_lineages.csv)", f"{SRC} run_dpt"),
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
    ("pt_root", "Root = the root-state cell nearest (Euclidean, 30 PCs of the run) the mean of the root-state "
     "cells' PCs, ties to the lowest position; root jitter in a half: k = ceil(0.10 x root-state cells of the half) "
     "nearest candidates, one drawn uniformly with stream leadlag.half_root.<lineage>.<kind>.h<id>",
     f"{SRC} choose_root"),
    ("pt_quantile_time", "u = (midrank(t) - 1/2) / n with average ranks over the finite DPT values of the run; the "
     "placebo orderings and the library-size rank use the cells with a finite full-data DPT", f"{SRC} quantile_time"),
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
     "library-size placebo = u of lib_decontx_nondom", f"{SRC} placebo_orderings"),
    ("pt_gap", "Gap = max_i (t_(i+m+1) - t_(i)) / (t_max - t_min) over the sorted finite DPT values with m = "
     "ceil(0.005 n) - 1, i.e. the widest interval holding fewer than 0.5% of the cells; gap_flag when > "
     "leadlag.gap_flag", f"{SRC} gap_statistic"),
    ("pt_donor_diagnostics", "Cramer's V without bias correction of donor (and of tissue) x u decile; donor "
     "coverage = fraction of the 10 u deciles holding >= 1 cell of the donor, with the 5%-95% u range per donor; "
     "half-sample stability = Spearman of each half's u with the full-data u on the half's cells",
     f"{SRC} cramers_v, donor_table"),
    ("pt_half_resume", "Each half is stored as <kind>_h<id>.parquet plus a .json record (written last); stored halves "
     "are reused only when halves/design.json (fingerprint of the ordering matrix, cells, donors, states, O genes, "
     "PRESPECIFIED leadlag and the module version, plus the design) matches, otherwise the run stops unless "
     "--restart-halves", f"{SRC} run_halves, prepare_halves_dir", REVISED),
    ("pt_load_guard", "common.machine_status is checked before each lineage and before every half; while busy it "
     "polls every 60 s for at most --wait-busy MIN minutes (default 0, or SAGMB_WAIT_BUSY), then the CLI exits 75 "
     "(the exit code of extract and reproduce_all for a busy machine; stored halves are kept and a rerun resumes); "
     "--force-busy or SAGMB_FORCE_BUSY=1 (exported by reproduce_all --force-busy) skips it.  The checks also run "
     "under reproduce_all (SAGMB_RUN_ID), whose guard covers only the start of the stage",
     f"{SRC} wait_for_machine, main", REVISED),
    ("pt_canonical_outputs", "A run whose extract is not OUT_EXT/extract/<dataset> of the lineage, or whose "
     "extract_meta.json names another dataset (the 20k subset, a fixture), is refused unless --out (and, from the "
     "CLI, --tables-dir) point outside the defaults; design_lineages.csv rows carry the extract dataset, whether it "
     "is canonical, the SHA-256 of its extract_meta.json, the PRESPECIFIED leadlag and shared hashes and the module "
     "version; build_design_table refuses (writes nothing) when a stored lineage has a stale version or hash, and "
     "for common.TABLES also when its extract is not canonical or the canonical extract_meta.json changed since "
     "the run (checked when that extract is present)", f"{SRC} check_targets, diagnostics_problems, "
     "build_design_table", REVISED),
    ("pt_run_info", "Run-specific values (timings, git head) are written to run_info.json and the per-half .json "
     "records only; diagnostics.json, halves_summary.csv, the parquet outputs and design_lineages.csv hold none, so "
     "that a repeat run gives byte-identical files", f"{SRC} run_lineage", REVISED),
    ("pt_threads_io", "Thread pools are capped at run time (threadpoolctl, numba, scanpy n_jobs) to "
     "shared.threads_per_process; counts are read from the extract in contiguous windows of 10,000 rows",
     f"{SRC} limit_threads, read_lineage_counts"),
    ("pt_outcome_blind", "Only the columns of O (O2 for the plasmode) enter HVG selection, PCA, kNN and the diffusion "
     "map; no TF and no gene of a C2 pair set is in O or O2 (genes named only by DoRothEA C/D may be: they enter the "
     "control-exclusion rule, never an evaluated pair, and with no TF in O no O x O covariance is a C1-C4 reference "
     "edge; non-edge pair controls (C1 N2) can have both genes in an ordering set, and their pool rule is written "
     "at F1); R2_t, detection and mean are one-gene quantities; no "
     "in-sample or all-gene pseudotime and no PCA over evaluation genes is computed before F2; every run checks its "
     "outputs (two_gene_violations: no pair columns, no association-like column names, one gene per row) and "
     "design_lineages.csv holds design quantities only (no run times)", f"{SRC}; plan section 4", REVISED),
]


def rows() -> list[dict]:
    return [dict(id=r[0], date=r[3] if len(r) > 3 else DATE, status="module_design", item=r[1], note=r[2])
            for r in DESIGN]
