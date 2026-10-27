"""Decision-log rows of gate G1 (module ``g1``): the author's decisions of 2026-10-27 on the G1 decision memo
(checklist items C-a to C-c, D1-D15, F and L) and one ``pre.<section>.<key>`` row per PRESPECIFIED key that these
decisions changed or added.

    python -m sagmb.decisions write g1

As in ``decisions_s0`` and ``decisions_s1``, the ``pre`` items are literal snapshots (canonical JSON) of the values
decided on 2026-10-27, so a later change of one of these keys makes ``test_decisions`` fail until it is recorded
with a new dated row.  A key that had a row before keeps it in its own module under a distinct id, marked
``superseded``: ``pre.shared.<key>~s0`` (module s0), ``pre.<section>.<key>~s1`` (the 2026-10-26 rows of module s1)
and ``pre.leadlag.literature_subset~s1r`` (the 2026-10-27 row of the S1 review).

The decisions were taken after the full S1 run (20261027_003715_739039) and its G1 design summary, on design,
per-cell, ordering-gene and one-gene quantities only (``look_s1_full_run`` and the ``look_g1_*`` rows of module
s1); no statistic of two genes existed.  A row whose choice was made on those quantities says so in its note
(``AFTER``, rule 5.3 of the memo).  The sections sim, cond, leadlag, motifs and assoc stay in
``PRESPECIFIED['pending_f1']``: their rows here record the G1 decisions only, and the rest of those sections is
written at F1.  Numbers that a methods text takes from the S1 rerun are those of run
20261027_120053_112085 (code a03b3bc), filled after its re-validation (look_g1_rerun_validation).
"""
from __future__ import annotations

DATE = "2026-10-27"
MEMO = "G1 decision memo"
AFTER = "made on design quantities seen after the full-data run"
F1 = "section pending F1: this row records a G1 decision, the rest of the section is written at F1"
NO_S1 = "read by no S1 stage"
# the S1 stages that hash the library keys (extract.SHARED_KEYS, marginals.DATASET_KEYS, pseudotime.SHARED_KEYS)
LIB_READERS = "read by the extract, marginals and pseudotime stages"

# (id, item, note); the item starts with the checklist code of the memo (section 6) where it has one
AUTHOR = [
    ("g1_approval", "Gate G1: every recommended choice of the G1 decision memo (checklist C-a to C-c, D1-D15, F "
     "and L) is approved; D3 takes its stated default (a) because no Cell Ontology release was supplied before the "
     "rerun; the rows below record each item",
     f"author {DATE}; the memo covers branch sagmb at commit 506d6d4 and S1 run 20261027_003715_739039; its "
     "evidence is design, per-cell, ordering-gene and one-gene quantities (look_s1_full_run, look_g1_*), no "
     "statistic of two genes"),
    ("g1_ca_rp_regex", "C-a: the corrected rp pattern of shared.dominant_gene_regex (row of 2026-10-27) is "
     "confirmed: it also catches the canonical ribosomal proteins RPLP0, RPLP1, RPLP2, RPSA and RPL36AL",
     f"author {DATE}, {MEMO} 2.1; exactly these 5 protein-coding genes changed class; in the 5,801 cells of the "
     "library probe they move state-median libraries by at most 1.8% and leave within-state ranks unchanged "
     "(Spearman >= 0.9996)"),
    ("g1_dominant_gene_regex", "shared.dominant_gene_regex is confirmed as written, as its row of 2026-10-27 asks: "
     "the RPL/RPS pseudogenes stay in the rp class, and the 9 protein-coding RP-like paralogs the pattern matches "
     "(RPL10L, RPL22L1, RPL26L1, RPL39L, RPL3L, RPL7L1, RPS27L, RPS4Y1, RPS4Y2) stay dominant",
     "the rp class matches 1,106 non-coding RPL/RPS genes of the source (1,105 pseudogenes, 1 lncRNA); they leave "
     f"the library under shared.library_genes in any case; author {DATE}, {MEMO} 2.1 and D1"),
    ("g1_cb_forced_evaluation", "C-b: the forced evaluation set of leadlag.gene_split (row of 2026-10-27) is "
     "confirmed: every gene of a pair set evaluated in C2 (CollecTRI with complexes split into members, DoRothEA "
     "A/B, TRRUST, the literature subset; TFs and targets) and every Lambert TF",
     f"author {DATE}, {MEMO} 2.2; follows design-leadlag section 4 (curated pair genes in E, controls drawn from "
     "E); on the full data no TF and no gene of an evaluated C2 pair set is in O, O2 or E_extra; that most genes "
     "of O are named by DoRothEA only at confidence C/D is stated in the methods (g1_d15_methods)"),
    ("g1_cc_new_keys", "C-c: the five keys added on 2026-10-27 after the S1 review are confirmed: "
     "shared.block_gene_detection, leadlag.literature_subset, leadlag.temporal_r2, leadlag.evaluability_screen and "
     "leadlag.half_state_min; leadlag.literature_subset is reworded to its 56 rows with 54 unique TF-Target pairs "
     "(pre.leadlag.literature_subset, module g1)",
     f"author {DATE}, {MEMO} 2.3 and D15; the rewording changes no pair and is written before the S1 rerun, "
     "because the pseudotime stage reads the key"),
    ("g1_d1_library_genes", "D1: library gene set, option (c): lib_<layer>_nondom, the CP10k denominator and size "
     "factor, sums the counts of the kept protein-coding genes outside the dominant classes (shared.library_genes; "
     "shared.log_transform and shared.size_factor_excluded_genes reworded to match); lib_<layer>_all serves only "
     "cell QC, the log-scale check and the all-genes sensitivity; the RP-pseudogene and TR questions are moot "
     "(none of those genes is protein-coding); no deconvolution size factors and no gene excluded by name",
     f"author {DATE}, {MEMO} D1; a reading of plan v1 section 2 ('a frozen list of non-dominant genes') that "
     "removes from the library single non-coding genes with large, cell-variable shares (MALAT1; the Ig "
     "pseudogene IGHGP in plasma cells) and matches the protein-coding analysed gene set; the S1 extract summed "
     "every non-dominant source gene; needs extract pass 2 of every dataset after code fixes C1 and C17; " + AFTER),
    ("g1_d2_block_key", "D2: block key, option (a'): shared.block keeps the cell_type key; the source-label blocks "
     "of a C1 unit (donor, tissue, state) are combined by their QC-count-weighted Fisher z (cond.unit_statistic); "
     "the state-pooled CD4/CD8 correlation and a fixed-effect inverse-variance combination of the tissues of a "
     "donor are named sensitivities outside the core set; the core-set 'block definition' stays donor x cell_type "
     "pooling tissues (cond.block_definition_sensitivity)",
     f"author {DATE}, {MEMO} D2; an estimand choice: the composition-weighted within-subtype correlation keeps the "
     "between-subtype mean component (design-conditionality section 1, mixture null S2b) out of the primary "
     "CD4/CD8 rows and the blocks homogeneous (design-shared 1.3); no extract change; 356 QC cells of 20 label "
     "blocks below block_min_cells and the 2 units that only a state key would make eligible stay out (S1); "
     + AFTER),
    ("g1_d3_state_map", "D3: state map, default (a): no Cell Ontology release was fetched and shared.state_map is "
     "unchanged; shared.state_definition is rewritten to list the merges made (naive and activated CD4-positive "
     "and CD8-positive alpha-beta T cell labels into their parents); merging into the parent is confirmed as a "
     "dated deviation from the leaf rule of plan v1 section 2, allowed by critique M-16; tissue-resident "
     "macrophage, colon macrophage and microglial cell stay separate, ineligible states; regulatory T cell, "
     "gamma-delta T cell, mature NK T cell, the thymocytes and the progenitors stay their own states (the "
     "thymocytes as developing cells, whatever their ontology parent); the generic labels 'monocyte' and "
     "'mononuclear phagocyte' stay dropped by definition, although 'monocyte' would pass the immune regime rule",
     f"author {DATE}, {MEMO} D3; text only, no extract change; the Cell Ontology parents considered in the memo "
     "were not verified (no ontology copy); " + AFTER),
    ("g1_d4_kidney_cap", "D4: kidney cap, option (d): every kidney QC cell of the eligible blocks is extracted "
     "(1,101 -> 9,227 cells at S1; shared.extract_cells_by_dataset); the run-split placebo is reported on the "
     "nested ladder in_cap, cap_rank < 1000, 1000 cells per run, all cells, with the in_cap rung as the comparison "
     "with the immune run split; the caveat that a run difference may be compositional (no segment labels) is "
     "stated",
     f"author {DATE}, {MEMO} D4; restores the n that the synthesis draft (X13) planned for plan v1 section 2's "
     "run-split placebo; uncapped, the cell-level SE is 4.3 times smaller, so smaller run effects show; kidney "
     "extract and marginals are rerun with the per-dataset cap code; " + AFTER),
    ("g1_d5_dpt_root", "D5: DPT root, rule A5: the DPT-space medoid of the 10% root-state cells with the smallest "
     "oriented DC1, with exact tie, DC1, AUC-flag (0.75) and connected-component rules (leadlag.dpt.root); in each "
     "half the root is re-estimated and jittered among the 10% of the half's extreme set nearest its medoid, about "
     "1% of its root-state cells (leadlag.half_samples.root_jitter); the C2 simulation applies the same rule with "
     "latent-time pseudo-states (sim.leadlag_root); a named C2 sensitivity outside the core set masks the "
     "root-state segment (option m1, leadlag.root_segment_sensitivity); the module row pt_root is rewritten to "
     "match",
     f"author {DATE}, {MEMO} D5; a dated deviation from design-leadlag section 4 (root nearest the root-type PCA "
     "centroid, the S1 rule A1, which folds the root state), consistent with the annex's simulation root at the "
     "early extreme of latent time (design-leadlag section 5); built iteratively on application halves with "
     "half-sample stability as the criterion and no pair outcome (look_g1_p_root_placebo); the 1% jitter width "
     "was chosen after the 10% jitter gave bad draws and the 0.75 AUC flag after every probed DC1 AUC was >= "
     "0.818; the donor-rule outcome under A5 was deliberately not computed; " + AFTER),
    ("g1_d6_placebo_halves", "D6: placebos in half-samples, option B4: random-projection placebo j of a half is "
     "the fixed full-data gene direction g_j = W v_j taken through the half's own PC subspace; the fixed-direction "
     "placebo (B1 = B2) is the zero-ordering-error sensitivity; half PCs times v_j (B3) are not used; the "
     "library-size placebo ranks lib_<layer>_nondom on the full data and in every half; the full-data loadings W "
     "are recomputed in every run, not stored, and a resumed half run checks them against placebo.parquet "
     "(leadlag.placebo_orderings)",
     f"author {DATE}, {MEMO} D6; makes the call rates of the placebo orderings of plan v1 C2 comparable with the "
     "real ordering's (B4's half-sample Spearman with the full data is close to that of the A5 ordering); no PCA "
     "loadings are stored before F2 (fix C13); " + AFTER),
    ("g1_d7_ordering_library", "D7: ordering library, option (iii): the O ordering (and every half, placebo and "
     "all-tissues run built from its PCs) is normalised by lib_O and the plasmode ordering by lib_O2, the per-cell "
     "sums of the counts of their own genes; lib_nonE and the shared library lib_<layer>_nondom are reported "
     "sensitivities; the evaluated genes keep lib_<layer>_nondom (leadlag.ordering_library)",
     f"author {DATE}, {MEMO} D7; the only option under which u never sees the noise of an evaluated gene "
     "(design-leadlag section 4) and the plasmode ordering is independent of the analysis ordering (plan v1 C2, "
     "critique M-18); at S1 the E genes held 65-75% of the shared ordering library (74-79% of the D1 library in the S1 "
     "rerun); replaces the caveat of the "
     "module row pt_library_caveat; " + AFTER),
    ("g1_d8_confirmatory", "D8: mono_macro and the confirmatory family: the lineage tissue rule is kept, and a "
     "lineage that fails the donor rule gets M7c (no per-pair calls); the donor rule is applied to the u of the S1 "
     "rerun with the G1 protocol, and its outcome stands, pass or fail; the confirmatory family is M10 Theta of "
     "B_plasma and mono_macro, Holm over these 2 tests; AT2_AT1 is descriptive; the lineage-stratified pooled "
     "Theta of the two primary lineages is secondary (leadlag.confirmatory)",
     f"author {DATE}, {MEMO} D8; the family follows plan v1 sections 2 and C2 (two inferential lineages, lung "
     "descriptive) instead of design-leadlag Tier B (Holm over 4 lineages); no alternative tissue rule could be "
     "shown to pass without a rerun; decided after the donor rule failed for mono_macro (7 of 12 donors) and "
     "AT2_AT1 (2 of 4) in the S1 run; outcome on the u of the S1 rerun (run 20261027_120053_112085): B_plasma passes "
     "(11 "
     "of 16 donors meet the rule), mono_macro (6 of 12) and AT2_AT1 (2 of 4) fail and get M7c; " + AFTER),
    ("g1_d9_real_data_null", "D9: C2 real-data null, option (c): the two-group placebo (root-state cells first, "
     "the other lineage cells after, each group in seeded random order; 20 draws per lineage, redrawn in every "
     "half) gives the real-data size of the shuffle-null pipeline, M7 and M10; the random-projection and "
     "library-size placebos are reported as call rates next to their Spearman correlation with u, with a "
     "descriptive regression on |rho| read at rho = 0; the plasmode is judged against theta_true by Monte Carlo; "
     "no u-orthogonalised projections (leadlag.placebo_orderings two_group, leadlag.placebo_reporting)",
     f"author {DATE}, {MEMO} D9; a framing decision: plan v1 section 1 (item 3) and C2 take the projection "
     "placebos as null by construction, but they are partial copies of u, so the real-data size that C2 reports "
     "as its primary quantity is measured on the two-group placebo, where theta_P = 0 for every pair (unadjusted "
     "curves); decided after the placebo-u correlations were seen; " + AFTER),
    ("g1_d10_control_pools", "D10: control pools: N2 = 500 random immune non-TF pairs from the quantified pool, "
     "with the sensitivities 'without flagged pairs' and 'flagged against unflagged among pairs of two non-forced "
     "genes', and no lung N2 (cond.n2_pool); C4 controls from U intersected with the E set of the lineage used for "
     "L_e (assoc.c4_control_pool); C2 matched controls, decoy TFs and direction controls from the non-TF genes of "
     "E (leadlag.control_pools); M10u in simulation and Tier A only; keys for the monotonicity class and the "
     "half-rise position (leadlag.monotonicity_class, leadlag.half_rise_position); the module row "
     "pt_outcome_blind is reworded (fix C12)",
     f"author {DATE}, {MEMO} D10; writes the pools that design-conditionality section 4 (N2), design-shared 1.6 and "
     "design-leadlag section 3 leave open; restricting N2 to genes never in an ordering set would make it mostly "
     "reference-named genes, so the overlap is disclosed and handled by sensitivities; decided after the N2 "
     "exposure to the ordering sets was seen (set membership only); " + AFTER),
    ("g1_d11_universe", "D11: universe threshold: shared.universe_detection = 0.10 is confirmed, with the "
     "sensitivities 0.05 and 0.20 unchanged",
     f"author {DATE}, {MEMO} D11; the value was fixed in the design annex before any look; no rule change"),
    ("g1_d12_j_min", "D12: J_min candidates, option (b): J = 12 is added to the C1 switching rule (candidates 5, 8, "
     "12, 16) and to the C1 S0 simulation grid; the criterion is the Monte Carlo 95% upper limit of the size, not "
     "the point estimate; the offset J = 4 in simulation for J_min = 5 is confirmed, a deviation from critique "
     "m-16 (which asks for identical J in simulation and application); the simulation budget for "
     "the added J is confirmed when the sim keys are written at F1, and keeping (5, 8, 16) would then be an "
     "explicit author decision (cond.j_min_rule)",
     f"author {DATE}, {MEMO} D12; extends the rule of the synthesis draft (section 4.1) and states it on Monte "
     "Carlo limits as plan v1 section 4 requires; at J = 16 only CD8-positive alpha-beta T cell and macrophage "
     "remain, at J = 12 9 of the 10 immune regimes (all but mast cell; E1 at J = 12: 11,290 pairs, 354 TFs, "
     "2,591 targets; S1 rerun 20261027_120053_112085); J = 12 added after the per-state donor counts were seen; "
     "" + AFTER),
    ("g1_d13_broad_class", "D13: wording of the broad-class sensitivity (methods, and the module row "
     "extract_broad_class_sensitivity): 'In the immune 3' stratum, 4,727 of the 490,814 QC cells (0.96%) of "
     "eligible broad-class blocks (donor x tissue x broad_cell_class with >= 50 QC cells; 373 blocks) are absent "
     "from the coarser sensitivity because they belong to source-label blocks with fewer than 50 cells (5': 897 "
     "of 60,254, 1.5%; lung 0.9%). The coarser blocks pool the per-label capped subsamples, so they are not "
     "capped at 500 (136 of the 363 pooled 3' blocks hold more than 500 in-cap cells, at most 2,413), and "
     "their label mix departs from the QC-proportional mix of the extracted labels mostly in a tail "
     "(total-variation distance over the 224 pooled blocks with two or more labels: median 0.002, 90th "
     "percentile 0.30, maximum 0.56).'",
     f"author {DATE}, {MEMO} D13; values of the S1 rerun 20261027_120053_112085 (G1 summary section 3, marginals "
     "broad_class); the mix clause is measured as marg_broad_class_pooling defines it (in-cap cells of every "
     "extracted label block against the QC-proportional mix of the extracted labels; 363 pooled blocks); the "
     "memo's median 0.06 over 302 blocks used the QC mix of all labels over the 373 blocks, with 8 blocks "
     "without in-cap cells at 0.5, and so counted the label loss of the first sentence a second time; the "
     "reworded mix clause ('not capped at 500 ... departs ... mostly in a tail') was confirmed by the author on "
     "2026-10-27, after the rerun; no rule change"),
    ("g1_d14_five_prime", "D14: the 5' stratum: 10x 5' v2 stays a separate stratum, descriptive only and "
     "restricted to the 3'-regime-eligible states; shared.assay_sensitivity is unchanged; the donors with both "
     "chemistries support a descriptive within-donor comparison",
     "5' v2: descriptive only, restricted to 3'-regime-eligible states; no regime is eligible in 5' alone (5 "
     "donors have 5' QC cells, TSP11, TSP14, TSP2, TSP21 and TSP25, and at most 5 have an eligible 5' block of "
     "one 3'-regime-eligible state, CD4-positive alpha-beta T cell and plasma cell; S1 rerun 20261027_120053_112085); "
     f"author {DATE}, {MEMO} D14"),
    ("g1_d15_confirmations", "D15: confirmed without a rule change: the excluded anucleate states (erythrocyte, "
     "platelet); the 10 immune regimes (B cell, CD4-positive and CD8-positive alpha-beta T cell, classical "
     "monocyte, macrophage, mast cell, mature NK T cell, NK cell, neutrophil, plasma cell); neutrophil, the "
     "analysis state with the lowest manual-annotation share, stays a regime, and a state that loses eligibility "
     "under the sensitivity 'manually_annotated == True only' is reported, not dropped "
     "(cond.annotation_subset_reporting); the 8 lung regimes; the B_plasma tissues (17 kept) and the AT2_AT1 "
     "tissue (lung)",
     f"author {DATE}, {MEMO} D15; counts of the S1 run, unchanged in the S1 rerun 20261027_120053_112085 (neutrophil "
     "manual-annotation share 0.485); plan v1 section 2 planned "
     "with 11 immune states"),
    ("g1_d15_c2_reporting", "D15: C2 reporting sentences, corrected: the B_plasma gap statistic is the widest DPT "
     "window holding fewer than 0.5% of the lineage cells (0.215 of the DPT range; the window holds 158 cells, "
     "71 B and 87 plasma), so transitional cells are sparse, not absent, and the annex's expectation that the "
     "IRF4 -> PRDM1 -> XBP1 cascade is undetermined (design-leadlag section 6, positive control 3) is stated as a "
     "hypothesis about low cell density in the window, which the DPT-scale ESS-mask sensitivity masks; the "
     "mono_macro gap statistic (0.172) is the widest window holding fewer than 0.5% of the cells (93 "
     "macrophages in DPT 0.828-1.0), and no single cell sets the DPT scale; AT2_AT1 stays descriptive and its "
     "donor axis is stated: within AT2, u sorts the donors (donor medians of u: TSP1 0.089, TSP25 0.310, TSP2 "
     "0.394, TSP14 0.629), the A5 root falls in TSP1 (the 200 lowest-u AT2 cells are all TSP1 cells), the "
     "within-AT2 order reverses in 2 of the 6 donor halves (within-AT2 Spearman with the full-data u -0.853 and "
     "-0.786) and in the plasmode ordering (within-AT2 Spearman -0.820, overall 0.247), and no A5 flag catches "
     "this (DC1 AUC >= 0.926 in every half)",
     f"author {DATE}, {MEMO} D15; values of the S1 rerun 20261027_120053_112085; the AT2 donor-root clause is a "
     "finding of the rerun's re-validation (look_g1_rerun_validation), reporting only; the gap sentences "
     "correct two earlier validation notes (transitional cells 'not sampled'; the mono_macro DPT maximum set by "
     "one cell), which the cell counts contradict"),
    ("g1_d15_methods", "D15: methods sentences to be written: (1) most ordering genes O (92-94%) are genes that "
     "DoRothEA names only at confidence C/D, putative low-confidence targets of the TFs under evaluation (none of "
     "those records has its TF in O); (2) cell_qc never binds (the minimum candidate decontX total is 2,485 / "
     "2,499 / 2,562 over the three datasets, against 500); (3) the mono_macro gap sentence of "
     "g1_d15_c2_reporting; (4) HOMEZ is a TF by its Lambert alias id; (5) the protocol asymmetry: the plasmode "
     "ordering uses all O2 genes (fewer than 2,000, so its HVG step is vacuous) and the primary ordering 2,000 "
     "HVGs of O, and the PC sign fix leaves DPT unchanged but fixes the projection placebos",
     f"author {DATE}, {MEMO} D15; values of the S1 rerun 20261027_120053_112085"),
    ("g1_d15_annex", "D15: design-annex corrections: B -> plasma has 16 primary donors, not 23; 63% of the AT1 "
     "cells (500 of 794) come from donor TSP14, not 90%; Holm runs over the 2 primary lineages, not 4 (D8); lung "
     "has 11 states with all 4 donors at >= 30 QC cells and 8 at >= 50, against the expected 20 or more (likely "
     "because the dedup rule moves the lung immune cells to the immune file)",
     f"author {DATE}, {MEMO} D15; S1 counts"),
    ("g1_f_code_fixes", "F: the code fixes C1-C17 of the G1 validation are approved: first C16 (the pseudotime "
     "stage hashes only the PRESPECIFIED keys it reads), C1 (library columns are recomputed when the library rule "
     "changes) and C17 (the library, per-dataset cap and block-detection keys enter the stage hashes); before the "
     "rerun C2-C5 and C12 (C2: the 4 S1 timing rows and pipeline_environment.json corrected to the head that ran, "
     "506d6d4 instead of ac2a121, and the git head recorded per stage; C3: a dirty-tree digest recorded per stage "
     "and heavy stages refused on a dirty tree unless forced; C4: no run date in the G1 summary; C5: the extract "
     "identified by its selection and count-content hashes; C12: pt_outcome_blind reworded); with the rerun "
     "C6-C11, C13 and C14 (content hashes in the repeat check, AppleDouble files kept out of archives, pseudotime "
     "literals derived from PRESPECIFIED, column allowlists of "
     "the outcome-blind check, integer counts in gene_split.csv, a cross-extract dedup record, no PCA spectra or "
     "loadings before F2, the G1 summary corrections); C15 is disclosed (look_g1_v_extract)",
     f"author {DATE}, {MEMO} section 4; code and provenance fixes found by the validators and the memo reviews, "
     "not analysis choices; only finding P1 (fix C12) went through adversarial verification; each fix is recorded "
     "in the rows of the module that implements it (C2 and C3 in module pipeline)"),
    ("g1_l_disclosure", "L: the disclosure rows are approved: the 11 pre_freeze_look rows of the full S1 run, its "
     "validation, the G1 probes and the G1 memo (look_s1_full_run, look_g1_*), the rewordings of "
     "look_s1_obs_probes, look_s1_smoke_pseudotime and look_c2_curves, and the rule that a choice made after the "
     "full-data design look says so in its decision row",
     f"author {DATE}, {MEMO} section 5; the look rows are in modules s0 and s1; the G1 rows of such choices say "
     f"'{AFTER}'"),
]

# Literal snapshot (canonical JSON of each value) of the PRESPECIFIED keys decided at G1 on 2026-10-27.
PRE = {
    "shared": {
        'library_genes': '"lib_<layer>_nondom = sum of the counts of the kept protein-coding genes (shared.gene_set) outside the classes of shared.dominant_gene_regex (gene_class empty); lib_<layer>_all = sum over all source genes, used only for cell_qc, the log-scale check against the stored X (shared.log_check_tolerance_p99), shared.size_factor_sensitivity and descriptive library shares (the non-library fraction 1 - lib_<layer>_nondom / lib_<layer>_all and the IG_/TR_ biotype diagnostic of the extract meta)"',
        'log_transform': '"log1p(1e4 * Y / lib), lib = lib_<layer>_nondom of shared.library_genes"',
        'size_factor_excluded_genes': '"the genes outside shared.library_genes: every non-protein-coding gene and the protein-coding genes of the classes of shared.dominant_gene_regex"',
        'state_definition': '"cell_type mapped by state_map: naive and activated CD4-positive and CD8-positive alpha-beta T cell labels are merged into their parents (merge into the parent, a dated deviation from plan v1 section 2\'s leaf rule allowed by critique M-16); every other kept label is its own state, including tissue-resident macrophage, colon macrophage and microglial cell (separate, ineligible states); generic labels without a subtype are dropped even when populous (\'monocyte\' would pass the immune regime rule with 11 donors); the author reviewed the map at G1 on 2026-10-27"',
        'extract_cells_by_dataset': '{"kidney":"every QC cell of the eligible blocks is extracted (no cap; this overrides the extraction cap of shared.extract_cells for kidney only); cap_rank as for the other datasets; in_cap (cap_rank < block_cap) and cap_rank < block_cap_sensitivity are nested subsets; the run-split placebo is reported per eligible block on the nested ladder in_cap, cap_rank < 1000, the first 1000 cells of each 10X run of the block in cap_rank order, all cells; the in_cap rung is the comparison with the immune run split; no segment labels exist, so a run difference may be compositional"}',
    },
    "sim": {
        'leadlag_root': '"the C2 simulation applies leadlag.dpt.root and leadlag.half_samples.root_jitter to its re-estimated diffusion map, with pseudo-states root = the cells whose tau is below the q_root quantile of the simulated cells\' tau and terminal = the cells whose tau is above its (1 - q_term) quantile, where q_root and q_term are the root- and terminal-state cell shares of the real lineage the design mimics (B_plasma 0.597 / 0.403; mono_macro 0.389 / 0.431; AT2_AT1 0.716 / 0.284)"',
    },
    "cond": {
        'unit_statistic': '"the statistic of unit r = (donor j, tissue t, state k) is zeta_r = sum_l w_l zeta_rl over its eligible source-label blocks l, w_l = n_qc,l / sum_l\' n_qc,l\' (QC cells, not in-cap cells), v_r = sum_l w_l^2 v_rl; a unit with one eligible label block uses that block; caps and eligibility stay per label block (shared.block); on every scale (O, D, L); sensitivities: (i) CD4/CD8 state-pooled correlation on QC-proportional subsamples of the extracted label blocks; (ii) fixed-effect inverse-variance combination of the tissues of a donor"',
        'block_definition_sensitivity': '"the robustness core-set \'block definition\' is the tissue-pooled block of design-shared 1.3, donor_id x cell_type pooling the tissues of a donor (critique M-16); the two sensitivities of cond.unit_statistic are named sensitivities outside the core set"',
        'n2_pool': '"500 random pairs of distinct genes from the immune non-TF (Lambert list) protein-coding genes outside the classes mt, rp and hb with dataset-level detection >= 0.05 (marginals dataset_genes.detection; 8,893 genes at S1), stream cond.n2; N2 pairs pass the same per-state eligibility as E1 edges; a pair whose two genes share an ordering set (O or O2 of one lineage) is flagged by set membership; sensitivities: (i) N2 without flagged pairs; (ii) among N2 pairs of two lineage-expressed non-forced genes, flagged against unflagged pairs (a contrast randomised by the seeded gene split); disclosure: the S1 pseudotime PCA used the covariance of such pairs internally, no pair-level value was stored or shown; no N2 for lung (descriptive)"',
        'j_min_rule': '"J_min = 5 if the Monte Carlo 95% upper limit of the size of M2-O is <= 0.075 in all S0 cells with J = 4 and tau <= 0.10; otherwise 8 if J = 8 passes; otherwise 12 if J = 12 passes; otherwise 16; at J_min = 16 E1 holds only edges eligible in CD8-positive, alpha-beta T cell and macrophage (the two analysis states with >= 16 donors), which is stated with the result"',
        'annotation_subset_reporting': '"under the state sensitivity \'manually_annotated == True only\' a state that loses regime eligibility is listed in that sensitivity with its eligible donor count instead of being omitted; its primary-analysis result is unaffected"',
    },
    "leadlag": {
        'dpt': '{"hvg_flavor":"seurat","hvg_from":"O only","hvg_n":2000,"knn":"exact (brute force)","n_branchings":0,"n_dcs":10,"n_neighbors":15,"n_pcs":30,"nonfinite":"excluded and counted","root":"root = the DPT-space medoid of the run\'s extreme set. DC1 = the diffusion component with the largest eigenvalue below 0.9994 (X_diffmap[:, 1] when the kNN graph is connected and its second eigenvalue is below 0.9994), oriented so that its median over the terminal-state cells (the last state of lineages.<lineage>.states) exceeds its median over the root-state cells (equal medians keep the sign of X_diffmap; a run without terminal-state cells keeps it, has an undefined AUC and is flagged as an AUC < 0.75 run). Extreme set = the ceil(0.10 n_root) root-state cells with the smallest oriented DC1 (n_root = the run\'s root-state cells in its ordering, i.e. those with a positive ordering library; the AUC is taken over the run\'s terminal- and root-state cells in its ordering). DPT space = the diffusion components with eigenvalue < 0.9994, each multiplied by lambda/(1 - lambda) (the weighted non-stationary part of scanpy\'s DPT distance, which also adds an unweighted term for components with eigenvalue >= 0.9994). Medoid = the member of the extreme set with the smallest sum of DPT-space Euclidean distances to the other members. Ties in DC1 and in the medoid sum are broken by the lowest position in the run\'s cell order (cells.parquet row order). Each run records the DC1 AUC of terminal-state against root-state cells, the oriented-DC1 rank of the root among the root-state cells (1 = smallest) and the share of root-state cells with a smaller oriented DC1 than the root; a run with AUC < 0.75 is flagged and kept (no half is dropped; the number of flagged halves is reported with M7; a flagged full-data run is reported as an orientation caveat of its lineage). A run whose kNN graph has more than one connected component is flagged; its cells outside the root\'s component have non-finite DPT and are excluded and counted.","time":"quantile scale u = (midrank(t) - 1/2) / n"}',
        'half_samples': '{"S":200,"design":"balanced donor halves in complementary pairs; all distinct halves when fewer than S exist","reestimated":"HVG, PCA, kNN, diffusion map, DPT","root_jitter":"the half\'s own leadlag.dpt.root (extreme set and medoid re-estimated in the half), then uniform among the ceil(0.10 x size of the half\'s extreme set) members of that set nearest its medoid in the half\'s DPT space, ties by the lowest position in the half\'s cell order (about 1% of the half\'s root-state cells), stream leadlag.half_root.<lineage>.<kind>.h<iii> (half id zero-padded to 3 digits)"}',
        'placebo_orderings': '{"half_samples":"in each half-sample, random-projection placebo j is the u of X_h W_h W_h^T g_j: the half-centred HVG expression X_h of the half projected on its own PC subspace (W_h = the sign-fixed PC loadings of the half\'s O run on its HVGs) along the fixed full-data gene direction g_j = W v_j (W = the sign-fixed PC loadings of the full-data O run on its HVGs, recomputed in each run and not stored; g_j restricted to the half\'s HVGs, 0 for a half HVG outside the full-data HVGs); on the full data this equals the stored placebo ordering up to floating-point rounding (checked in every run on the scores); the library-size placebo of a half is the u of lib_<layer>_nondom over the half\'s cells with a finite half DPT; sensitivity: the fixed-direction placebo (u of x g_j within the half, identical in ranks to the full-data placebo restricted to the half); half PCs multiplied by v_j are not used; a resumed half run recomputes W from the full-data O run and refuses to continue unless the recomputed full-data placebo u equals the placebo.parquet the stored halves were made with (its SHA-256 is stored with the halves)","library_size_rank":"u of lib_<layer>_nondom (shared.library_genes) over the run\'s cells with a finite DPT","projection":"rank of the O-gene PCs times a random unit vector v_j (stream as stored)","random_projections":20,"two_group":"20 placebo orderings per lineage: the root-state cells first and all other lineage cells after, each group in uniformly random order (stream leadlag.placebo_two_group.<lineage>.<jj>, j zero-padded to 2 digits); in every half-sample the order within each group is redrawn (stream leadlag.placebo_two_group.<lineage>.<jj>.<kind>.h<iii>); u = the quantile time of this order over all lineage cells of the run (or half)"}',
        'gap_flag': '{"statistic":"the largest interval between DPT order statistics whose open interior holds fewer than window_cell_frac of the lineage cells with finite DPT, divided by the DPT range; the lineage is flagged when it exceeds threshold","threshold":0.2,"window_cell_frac":0.005}',
        'literature_subset': '"the 56 rows (54 unique TF-Target pairs; 2 pairs are listed for two lineages) of the legacy sp29 directionality_results.csv (columns TF, Target; SHA-256 7395e315daa03fc0a34164cb8208993866e3a12fea3f099e28a78d5bb4df0385)"',
        'ordering_library': '"the ordering expression of the O ordering (full data, every half, every placebo built from its PCs, the all-tissues sensitivity) is log1p(1e4 Y_O / lib_O), and that of the plasmode ordering is log1p(1e4 Y_O2 / lib_O2); lib_O and lib_O2 = the per-cell sums of the counts (layer as for x) of the lineage\'s O and O2 genes of shared.library_genes (gene_class empty; gene_split.csv); O and O2 genes of a class of shared.dominant_gene_regex (ig) stay ordering features but are outside lib_O and lib_O2; cells with lib_O <= 0 or lib_O2 <= 0 are excluded from that ordering and counted; the expression of the evaluation genes (R2_t, the C2 curves) stays log1p(1e4 Y / lib_<layer>_nondom) of shared.library_genes; sensitivities: (a) lib_nonE = the sum of the counts of the genes of shared.library_genes outside the lineage\'s E set (E_forced or E_extra), i.e. lib_<layer>_nondom minus the counts of the non-dominant E genes; (b) the shared library lib_<layer>_nondom; the E-gene share of lib_<layer>_nondom, the distributions of lib_O and lib_O2, and the Spearman of each sensitivity ordering with the primary are reported"',
        'root_segment_sensitivity': '"C2 sensitivity (not in the robustness core set): the evaluation grid restricted to u above the 95th percentile of the root-state cells\' u"',
        'confirmatory': '"M10 Theta per primary lineage (B_plasma, mono_macro), Holm over these 2 tests (plan v1 sections 2 and C2); AT2_AT1 is descriptive and outside the family; the lineage-stratified pooled Theta over the two primary lineages is secondary, reported with its interval and not tested; per-pair M7 calls (BH q = 0.05 within lineage) only for a lineage that passes leadlag.donor_rule on the u of the protocol approved at G1 (the S1 rerun after gate G1), otherwise M7c (flagged, no per-pair calls); the donor-rule outcome of that rerun stands and is not a reason to change the protocol"',
        'placebo_reporting': '"real-data size of the shuffle-null pipeline, M7 and M10: their rejection rates on the two-group placebo orderings (theta_P = 0 for every pair by P3 for unadjusted curves; for the donor-adjusted curves, theta of the expected curves is computed by Monte Carlo on the analysis scale and reported); M10 is reported as rejections out of the 20 draws per lineage with a binomial interval; random-projection and library-size placebos: rejection rates of all three reported next to the placebo\'s Spearman correlation with u, as call rates along orderings without temporal meaning, with a descriptive regression on |rho(placebo, u)| read at rho = 0; plasmode spike-ins (generated along the O2 ordering, analysed along u): theta_true(delta) per spike-in by Monte Carlo on the analysis scale (log1p CP10k) along the analysis u, M7 reported as the rejection rate of H0: theta = theta_true and the coverage of theta_true; the rejection rate of theta = 0 at delta = 0 is reported as a call rate with mean theta_true next to it; the minimal detectable delay is a lower bound"',
        'control_pools': '"matched controls, decoy TFs and direction controls are non-TF genes of E (E_forced or E_extra) outside the TF\'s reference targets (shared.control_exclusion_references), matched on the joint bin of detection decile, mean log-expression decile, R2_t decile and monotonicity class (decoys also on the half-rise position); M10u is used in simulation and Tier A only"',
        'monotonicity_class': '"the larger of the isotonic R2 of the gene\'s donor-adjusted grid curve under increasing and decreasing fits; monotone if >= 0.90 (the annex\'s landmark threshold), otherwise landmark"',
        'half_rise_position': '"q = inf{u: (m(u) - m(0)) / (m(1) - m(0)) >= 1/2} of the gene\'s donor-adjusted grid curve (annex E4); m is evaluated by the leadlag.temporal_r2 smoother, and m(0) and m(1) are its values at u = 0 and u = 1"',
    },
    "assoc": {
        'c4_control_pool': '"the controls of an E4 edge are drawn from U intersected with the E set of the lineage used for L_e, outside the TF\'s reference targets (shared.control_exclusion_references)"',
    },
}

# what each key decides, the memo item, the plan or annex section it implements or deviates from
NOTES = {
    "shared.library_genes": f"{MEMO} D1 (option c): the library (CP10k denominator and size factor) sums the kept "
    "protein-coding genes outside the dominant classes; lib_<layer>_all serves cell QC, the log-scale check and the "
    "all-genes sensitivity only; a reading of plan v1 section 2 ('a frozen list of non-dominant genes') that keeps "
    "single non-coding genes with large, cell-variable shares (MALAT1, IGHGP) out of the size factor (the S1 "
    "extract summed every non-dominant source gene); " + LIB_READERS + "; " + AFTER,
    "shared.log_transform": f"{MEMO} D1: names the library of x (shared.library_genes) instead of 'lib and size "
    "factors from non-dominant genes'; plan v1 section 2 (log scale x = log1p(CP10k) from counts); " + LIB_READERS
    + "; " + AFTER,
    "shared.size_factor_excluded_genes": f"{MEMO} D1: the excluded genes follow from shared.library_genes; the S0 "
    "list named classes by symbol prefix (HB*, IGH*, RPL*, RPS*), which disagreed with shared.dominant_gene_regex "
    "in both directions; plan v1 section 2 (no Ig, haemoglobin, MT or RP); " + LIB_READERS + "; " + AFTER,
    "shared.state_definition": f"{MEMO} D3, default (a): lists the merges state_map makes (state_map unchanged, no "
    "Cell Ontology release); merging into the parent is a dated deviation from plan v1 section 2 (leaf labels, a "
    "parent dropped when its children are eligible) allowed by critique M-16; read by the extract stage and by the "
    "marginals tables; " + AFTER,
    "shared.extract_cells_by_dataset": f"{MEMO} D4 (option d): kidney is extracted without a cap (1,101 -> 9,227 "
    "cells at S1), with nested subsamples from the existing cap ranks; restores the n that the synthesis draft "
    "(X13) planned for plan v1 section 2's run-split placebo; read by the extract and marginals stages; " + AFTER,
    "sim.leadlag_root": f"{MEMO} D5: the simulated size and coverage of M7 transfer to the application only if the "
    "C2 simulation roots its re-estimated pseudotime by the application rule; replaces the annex simulation root "
    "(design-leadlag section 5: the cell nearest the centroid of the cells with tau < 0.05) by the A5 rule on "
    "latent-time pseudo-states; " + NO_S1 + "; " + AFTER + "; " + F1,
    "cond.unit_statistic": f"{MEMO} D2 (option a'): with the cell_type key of shared.block a C1 unit can hold "
    "several source-label blocks; their Fisher z are combined with QC-count weights, so the target is the "
    "composition-weighted within-subtype correlation and the per-label caps do not distort the label mix; "
    "implements the unit r = (j, t, k) of design-conditionality section 1 with the homogeneous blocks of "
    "design-shared 1.3; " + NO_S1 + "; " + AFTER + "; " + F1,
    "cond.block_definition_sensitivity": f"{MEMO} D2: the core-set 'block definition' of plan v1 section 4 stays "
    "the annex's tissue-pooled block (design-shared 1.3, critique M-16) and is not redefined by the cell_type key; "
    + NO_S1 + "; " + AFTER + "; " + F1,
    "cond.n2_pool": f"{MEMO} D10: the pool of the C1 non-edge control N2 (design-conditionality section 4: 500 "
    "random non-TF pairs with >= 5% detection), with sensitivities by ordering-set membership; decided after the "
    "N2 exposure to the ordering sets was seen (an expected 39-67 of 500 immune pairs with both genes in one "
    "ordering set, from set membership only); " + NO_S1 + "; " + AFTER + "; " + F1,
    "cond.j_min_rule": f"{MEMO} D12 (option b): adds J = 12 to the switching rule of the synthesis draft (section "
    "4.1: 5, 8, 16), states it on the Monte Carlo 95% upper limit (plan v1 section 4, shared.bradley_rule) and "
    "keeps the offset J = 4 for J_min = 5, confirmed by the author as a deviation from critique m-16 (which asks "
    "for identical J in simulation and application); the simulation budget is confirmed at F1; J = 12 added "
    "after the per-state donor counts were seen; read by the marginals stage (its E1 counts use the candidates 5, "
    "8, 12 and 16, which marginals.J_MIN_CANDIDATES reads from this text at import); " + AFTER + "; " + F1,
    "cond.annotation_subset_reporting": f"{MEMO} D15 (neutrophil annotation): the annotation subset is in the C1 "
    "robustness core set of plan v1 section 4, and neutrophil, the analysis state with the lowest "
    "manual-annotation share (0.49 at S1), could lose eligibility in it; prompted by the G1 summary; " + NO_S1
    + "; " + AFTER + "; " + F1,
    "leadlag.dpt": f"{MEMO} D5: root rule A5 (the DPT-space medoid of the 10% root-state cells with the most "
    "extreme oriented DC1) with the DC1-AUC flag at 0.75 and the connected-component flag; the other dpt entries "
    "are unchanged; a dated deviation from design-leadlag section 4 (root nearest the root-type PCA centroid, the "
    "S1 rule A1, which folds the root state) and the application analogue of the annex simulation root "
    "(design-leadlag section 5); built on application halves with half-sample stability as the criterion and no "
    "pair outcome (look_g1_p_root_placebo); the 0.75 AUC flag was set after every probed DC1 AUC was >= 0.818; "
    "read by the pseudotime stage; " + AFTER,
    "leadlag.half_samples": f"{MEMO} D5: a half re-estimates its own A5 root and jitters it among the 10% of its "
    "extreme set nearest the medoid, about 1% of its root-state cells (was the 10% root-state cells nearest the "
    "centroid; ties by the lowest position in the half's cell order); the 1% jitter width was chosen after the "
    "10% jitter gave bad draws; the other half_samples "
    "entries are unchanged; design-leadlag section 4 (root jitter plus re-estimation in each half; the M7 row of "
    "section 3 jittered among the 10% most central root-type cells); read by the pseudotime stage; " + AFTER,
    "leadlag.placebo_orderings": f"{MEMO} D6 and D9: half-sample projection placebos B4 (the fixed full-data gene "
    "direction through the half's own PC subspace; W recomputed, not stored) with the fixed-direction placebo as "
    "sensitivity; the library-size placebo names its library (lib_<layer>_nondom of shared.library_genes); the "
    "two-group placebo (D9 option c), null by construction for the curve-based tests, added as the real-data "
    "null of plan v1 C2; random_projections and projection unchanged in substance; D9 decided after the "
    "placebo-u correlations were seen; read by the pseudotime stage; " + AFTER,
    "leadlag.gap_flag": f"{MEMO} fix C8: records the window of the annex's gap diagnostic (design-leadlag section "
    "4: the largest DPT gap containing less than 0.5% of the cells), until now only the module constant "
    "pseudotime.GAP_CELL_FRAC, and states the statistic; the threshold 0.2 is unchanged; no rule changes; read by "
    "the pseudotime stage",
    "leadlag.literature_subset": f"{MEMO} C-c and D15: reworded (the file has 56 rows but 54 unique TF-Target "
    "pairs); the pair set is unchanged; design-leadlag sections 3 and 7 (secondary pair set, K = 20 controls); "
    "read by the pseudotime stage",
    "leadlag.ordering_library": f"{MEMO} D7 (option iii): each ordering is normalised by the counts of its own "
    "genes, so u never sees the noise of an evaluated gene (design-leadlag section 4) and the plasmode ordering "
    "is independent of the analysis ordering (plan v1 C2, critique M-18); the S1 shared library (65-75% E-gene "
    "counts at S1, 74-79% of the D1 library in the S1 rerun) and lib_nonE are reported sensitivities; replaces the "
    "caveat of the module row pt_library_caveat; "
    "O and O2 genes of the dominant class ig would stay ordering features but are outside lib_O and lib_O2, as D1 "
    "keeps the dominant classes out of every library (the memo's premise that O and O2 hold only non-dominant "
    "genes is not guaranteed by the rule, since gene_split excludes only shared.universe_excluded_classes; found "
    "in the G1 implementation review, before the rerun; on the data no ig gene is in O or O2: the 3 ig-class "
    "genes of the extracts, IGLL1, JCHAIN and IGLL5, are reference-forced); read by the pseudotime stage; " + AFTER,
    "leadlag.root_segment_sensitivity": f"{MEMO} D5 (option m1): the 95th percentile of the root-state cells' u "
    "was 0.567-0.685 at S1 (A1 root), so a named sensitivity masks the within-root-state part of the grid; "
    "outside the C2 robustness core set of plan v1 section 4; " + NO_S1 + "; " + AFTER + "; " + F1,
    "leadlag.confirmatory": f"{MEMO} D8: the confirmatory family of plan v1 sections 2 and C2 (two inferential "
    "lineages, lung descriptive), a deviation from design-leadlag Tier B (M10 per lineage, 4 tests, Holm) with "
    "the pooled Theta of design-leadlag E5 as a secondary quantity; the commitment that the donor-rule outcome of "
    "the rerun stands was decided after the donor rule failed for mono_macro (7 of 12 donors) and AT2_AT1 (2 of "
    "4) in the S1 run; the lineage tissue rule is unchanged; " + NO_S1 + "; " + AFTER + "; " + F1,
    "leadlag.placebo_reporting": f"{MEMO} D9 (option c): the projection and library-size placebos are partial "
    "copies of u, so their rejection rates are call rates, not sizes; the two-group placebo gives the real-data "
    "size that plan v1 C2 makes its primary quantity; the plasmode is judged against theta_true, as the annex "
    "simulation is (design-leadlag section 5, 'Truth'); decided after the placebo-u correlations were seen; "
    + NO_S1 + "; " + AFTER + "; " + F1,
    "leadlag.control_pools": f"{MEMO} D10: one pool rule for the C2 matched controls (design-leadlag section 3: "
    "the evaluation gene set minus every reference target of the TF), the M10 decoy of plan v1 C2 (no pool "
    "written there) and the direction controls; M10u (random expressed pairs, design-leadlag section 3) only in "
    "simulation and Tier A; decided after the N2 exposure was seen; " + NO_S1 + "; " + AFTER + "; " + F1,
    "leadlag.monotonicity_class": f"{MEMO} D10: the matching variable 'monotonicity class' of design-leadlag "
    "section 3, with the annex's landmark threshold (isotonic R2 < 0.90, design-leadlag sections 2 and 7); "
    "computed by the C2 stage from one-gene curves; " + NO_S1 + "; " + AFTER + "; " + F1,
    "leadlag.half_rise_position": f"{MEMO} D10: the half-rise position q of design-leadlag E4, a matching variable "
    "of the M10 decoy (plan v1 C2); computed by the C2 stage from one-gene curves; " + NO_S1 + "; " + AFTER + "; "
    + F1,
    "assoc.c4_control_pool": f"{MEMO} D10: a control whose L_e is computed along a lineage's pseudotime is drawn "
    "from that lineage's E set, never from its ordering genes; specialises the shared control rule (design-shared "
    "1.6: U minus every reference target of the TF); decided after the N2 exposure was seen; " + NO_S1 + "; "
    + AFTER + "; " + F1,
}


def rows() -> list[dict]:
    out = [dict(id=i, date=DATE, status="author_decision", item=it, note=n) for i, it, n in AUTHOR]
    for sec, items in PRE.items():
        for k, v in items.items():
            out.append(dict(id=f"pre.{sec}.{k}", date=DATE, status="prespecified", item=f"{k} = {v}",
                            note=NOTES[f"{sec}.{k}"]))
    return out
