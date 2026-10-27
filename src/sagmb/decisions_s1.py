"""Decision-log rows of stage S1 (module ``s1``): the data-layer and pseudotime-protocol keys of PRESPECIFIED,
fixed on 2026-10-26 before any statistic that involves two genes was computed.

    python -m sagmb.decisions write s1

As in ``decisions_s0``, the items are literal snapshots of the values: a later change of one of these keys
makes ``test_decisions`` fail until it is recorded with a new dated row (the old row superseded).
The 2026-10-26 ``pre.shared.state_definition`` replaced the S0 wording (kept as ``pre.shared.state_definition~s0``,
superseded): nested subtypes are merged into a populous parent label instead of dropping the parent.

``REVISED`` holds the keys changed or added on 2026-10-27 after the review of the S1 modules, still before any
two-gene statistic: a changed key keeps its 2026-10-26 row as ``pre.<section>.<key>~s1`` (superseded).  The
author's decisions at gate G1 (module ``g1``, 2026-10-27) replaced state_definition, leadlag.dpt,
leadlag.half_samples, leadlag.placebo_orderings and leadlag.gap_flag the same way (``SUPERSEDED``), and the
REVISED literature_subset, whose 2026-10-27 row is kept as ``pre.leadlag.literature_subset~s1r``
(``REVISED_SUPERSEDED``).  ``LOOKS`` discloses the looks at application files made while building and reviewing
the S1 modules; ``LOOKS_G1`` those of the full S1 run and of its validation, the G1 design probes and the G1
decision memo (2026-10-27).
"""
from __future__ import annotations

DATE = "2026-10-26"
PLAN = "SAGMB reframe plan v1"

SHARED = {
    'state_map': '{"generic_dropped":["T cell","monocyte","mononuclear phagocyte","myeloid leukocyte","leukocyte","hematopoietic cell","granulocyte","thymocyte"],"merge":{"activated CD4-positive, alpha-beta T cell":"CD4-positive, alpha-beta T cell","activated CD8-positive, alpha-beta T cell":"CD8-positive, alpha-beta T cell","naive thymus-derived CD4-positive, alpha-beta T cell":"CD4-positive, alpha-beta T cell","naive thymus-derived CD8-positive, alpha-beta T cell":"CD8-positive, alpha-beta T cell"}}',
    'cell_qc': '{"consortium_qc":"kept as distributed","min_decontx_total":500,"min_detected_genes":200}',
    'extract_strata': '{"3p":"10x 3\' v3","5p":"10x 5\' v2"}',
    'extract_cells': '"QC cells of blocks with >= block_min_cells QC cells, plus every QC cell of the lineage states (whatever the block size); per block a seeded random rank; ranks below block_cap_sensitivity are extracted and ranks below block_cap form the nested analysis subsample"',
    'extract_layers': '{"decontx":"layers/decontXcounts","raw":"raw/X"}',
    'gene_set': '"var feature_type == protein_coding; Ensembl ids; a duplicated symbol keeps the Ensembl id HGNC maps to it"',
    'dominant_gene_regex': '{"hb":"^HB(A1|A2|B|D|E1|G1|G2|M|Q1|Z)$","ig":"^(IG[HKL][VDJ][0-9A-Z-]*|IGH[AGMDE][0-9]?|IGKC|IGLC[0-9]+|IGLL[0-9]+|JCHAIN)$","mt":"^MT-","rp":"^RP[LS][0-9]+[A-Z]?[0-9]*$"}',
    'universe_excluded_classes': '["mt","rp","hb"]',
    'universe_detection': '0.1',
    'universe_detection_sensitivity': '[0.05,0.2]',
    'regime_eligibility': '{"immune":"at least 8 donors with an eligible block of the state","lung":"all 4 donors with an eligible block of the state"}',
    'state_definition': '"cell_type mapped by state_map: subtypes nested in a populous parent label are merged into it, unsubtyped generic labels are dropped, other labels are kept; the author reviews the map at gate G1"',
}
LEADLAG = {
    'lineages': '{"AT2_AT1":{"dataset":"lung","role":"descriptive","root":"pulmonary alveolar type 2 cell","states":["pulmonary alveolar type 2 cell","pulmonary alveolar type 1 cell"]},"B_plasma":{"dataset":"immune","role":"primary","root":"B cell","states":["B cell","plasma cell"]},"mono_macro":{"dataset":"immune","role":"primary","root":"classical monocyte","states":["classical monocyte","intermediate monocyte","macrophage"]}}',
    'lineage_cells': '"10x 3\' v3 QC cells of the lineage states within the block_cap analysis subsample"',
    'lineage_tissue_rule': '"tissues in which every state of the lineage has >= 50 cells (pooled over donors)"',
    'lineage_tissue_sensitivity': '"all tissues"',
    'gene_split': '{"expressed":"detected (count > 0) in >= 1% of the lineage cells","forced_evaluation":"every gene of a reference pair (CollecTRI, DoRothEA A-D, TRRUST; TFs and targets)","other_genes":"random split stratified by lineage mean log-expression decile: 1/2 ordering set O, 1/4 plasmode ordering set O2, 1/4 evaluation set","seed_label":"leadlag.gene_split.<lineage>"}',
    'dpt': '{"hvg_flavor":"seurat","hvg_from":"O only","hvg_n":2000,"knn":"exact (brute force)","n_branchings":0,"n_dcs":10,"n_neighbors":15,"n_pcs":30,"nonfinite":"excluded and counted","root":"root-state cell nearest the root-state centroid in PCA space","time":"quantile scale u = (midrank(t) - 1/2) / n"}',
    'half_samples': '{"S":200,"design":"balanced donor halves in complementary pairs; all distinct halves when fewer than S exist","reestimated":"HVG, PCA, kNN, diffusion map, DPT","root_jitter":"uniform among the 10% root-state cells nearest the root-state centroid"}',
    'donor_rule': '{"fallback":"cell halves (M7c), flagged; no per-pair calls","min_cells_per_tertile":20,"min_donors":8}',
    'placebo_orderings': '{"library_size_rank":true,"projection":"rank of the O-gene PCs times a random unit vector","random_projections":20}',
    'plasmode_ordering': '"DPT with the same protocol on O2"',
    'gap_flag': '0.2',
}

DATE_REVISED = "2026-10-27"
REVISED = {
    "shared": {
        'dominant_gene_regex': '{"hb":"^HB(A1|A2|B|D|E1|G1|G2|M|Q1|Z)$","ig":"^(IG[HKL][VDJ][0-9A-Z-]*|IGH[AGMDE][0-9]?|IGKC|IGLC[0-9]+|IGLL[0-9]+|JCHAIN)$","mt":"^MT-","rp":"^(RP[LS][0-9]+[A-Z]?[0-9]*|RPLP[0-2]|RPSA|RPL36AL)$"}',
        'block_gene_detection': '{"min_fraction":0.05,"min_nonzero":5}',
    },
    "leadlag": {
        'gene_split': '{"excluded_classes":"genes of shared.universe_excluded_classes enter neither O, O2 nor the extra evaluation genes","expressed":"detected (count > 0) in >= 1% of the lineage cells","forced_evaluation":"every gene of a pair set evaluated in C2 (CollecTRI, DoRothEA A/B, TRRUST, literature subset; TFs and targets, CollecTRI complexes split into members) and every Lambert TF (genes.is_tf)","other_genes":"random split stratified by lineage mean log-expression decile: 1/2 ordering set O, 1/4 plasmode ordering set O2, 1/4 evaluation set","seed_label":"leadlag.gene_split.<lineage>"}',
        'literature_subset': '"the 56 curated pairs of the legacy sp29 directionality_results.csv (columns TF, Target; SHA-256 7395e315daa03fc0a34164cb8208993866e3a12fea3f099e28a78d5bb4df0385)"',
        'temporal_r2': '"cell-level R2 of one gene\'s log1p_cp10k expression on the full-data u: local-linear Gaussian kernel smoother, h = 0.05, on 400 equal bins of u; donor fixed effects by backfitting (10 iterations, sum_d n_d alpha_d = 0); R2_t = 1 - RSS/TSS of the donor-adjusted values; computed for the evaluation genes in the pseudotime stage, before F2; unadjusted R2 as sensitivity"',
        'evaluability_screen': '{"detection_primary":0.1,"detection_sensitivity":0.05,"r2_t_min":0.01,"rule":"both genes of a pair pass, on the lineage cells"}',
        'half_state_min': '20',
    },
}
# keys whose 2026-10-26 row is replaced, with the replacing module: s1 (a REVISED row) or g1 (gate G1)
SUPERSEDED = {("shared", "dominant_gene_regex"): "s1", ("leadlag", "gene_split"): "s1",
              ("shared", "state_definition"): "g1", ("leadlag", "dpt"): "g1", ("leadlag", "half_samples"): "g1",
              ("leadlag", "placebo_orderings"): "g1", ("leadlag", "gap_flag"): "g1"}
# REVISED keys replaced in turn at gate G1 by module g1 (their 2026-10-27 row is kept as pre.<section>.<key>~s1r)
REVISED_SUPERSEDED = {("leadlag", "literature_subset")}

REVISED_NOTES = {
    "dominant_gene_regex": "S1 review: the rp pattern missed RPLP0, RPLP1, RPLP2, RPSA and RPL36AL (about 1% of "
                           "the non-dominant library); RPL/RPS pseudogenes stay dominant as before; the author "
                           "confirms the pseudogene rule at G1 (confirmed on 2026-10-27: g1_ca_rp_regex, "
                           "g1_dominant_gene_regex)",
    "block_gene_detection": "annex section 3.7 (E1 rule); was the module constant marginals.BLOCK_GENE_DETECTION",
    "gene_split": "S1 review: forcing every DoRothEA A-D gene left 175 ordering genes in the 20k-subset B_plasma "
                  "lineage; the forced set now follows design-leadlag section 4 (the genes of the C2 pair sets, "
                  "matched controls drawn from E), and every Lambert TF is forced so that no TF x gene covariance "
                  "of C3 enters the ordering; the control-exclusion references are unchanged",
    "literature_subset": "design-leadlag sections 3 and 7 (secondary pair set, K = 20 controls)",
    "temporal_r2": "design-leadlag section 3 (curve estimator); was the module design row pt_temporal_r2",
    "evaluability_screen": "design-leadlag section 3 (evaluability screen); was the module constants "
                           "pseudotime.SCREEN_DETECTION / SCREEN_R2 and marginals.E2_LINEAGE_DETECTION",
    "half_state_min": "tied to donor_rule.min_cells_per_tertile; was the module design row pt_half_composition",
}

LOOKS = [
    ("look_s1_obs_probes", "Obs-only probes of the immune, lung and kidney files while building and reviewing S1: "
     "cell_type labels, donors, tissues, 10X runs, assays, manual-annotation share, observation_joinid overlaps, "
     "dry-run block and cap counts; timing reads of 3 x 1e7 nonzeros each of layers/decontXcounts and raw/X of the "
     "immune source (extract timing probe; values not analysed); the indptr of layers/decontXcounts in the immune "
     "dry run (detected genes per cell)", "design quantities only; the count values read for timing were not "
     "analysed (wording completed on 2026-10-27)"),
    ("look_s1_smoke_extracts", "Smoke extractions of the kidney file and the 20k immune subset with the S1 rules, "
     "verified against the source (counts, libraries, log1p(CP10k) check)", "one-gene and per-cell quantities only"),
    ("look_s1_smoke_marginals", "Smoke marginals on the kidney and 20k-subset extracts (block sums, universe, "
     "reliability, edge-set sizes from one-gene detection indicators); one diagnostic run treated every state with "
     "an eligible block as an analysis state to exercise the E1 counting", "one-gene quantities only; the "
     "diagnostic outputs were deleted"),
    ("look_s1_smoke_pseudotime", "Smoke pseudotime of B_plasma on the 20k-subset extract: gene split, DPT on the "
     "ordering genes, root-jitter and half-sample Spearman with the full ordering, one-gene R2_t of the evaluation "
     "genes, placebo and library-size orderings, the lib_nonE ordering and the evaluation-gene share of the "
     "library (median 0.88; lib_nonE Spearman 0.70)", "no statistic of two evaluation genes; informed the S1 review "
     "of gene_split and dpt.root (wording completed on 2026-10-27)"),
]

AFTER_RUN = ("seen after the full S1 run; a choice made on it says so in its decision row (made on design quantities "
             "seen after the full-data run)")

LOOKS_G1 = [
    ("look_s1_full_run", "The full S1 run on the complete immune, lung and kidney files (run 20261027_003715_739039, "
     "code of commit 506d6d4; the driver recorded the parent commit because the commit was made 20 s after the run "
     "started from the same tree) and its G1 design summary: selection and block counts; U, E_ref, E1 and E2 sizes "
     "from one-gene indicators; library quantiles; the pseudotime design quantities (donor rule B_plasma 11 of 16, "
     "mono_macro 7 of 12, AT2_AT1 2 of 4 donors; gap 0.298; Cramer's V of donor and u decile; R2_t screen counts; "
     "half-sample, plasmode, placebo, all-tissues and lib_nonE Spearman with the primary ordering)",
     "design and one-gene quantities only, seen while sim, cond, the C2 analysis keys of leadlag, motifs and assoc "
     "were pending F1; they are the inputs of the G1 decisions"),
    ("look_g1_v_extract", "Independent validation of the extracts: the source obs (all rows, 14 columns) and var of "
     "the three files; layers/decontXcounts of the sources in full (per-row totals and detected genes); source "
     "decontX and raw rows of 1,750 / 2,000 / 1,101 sampled cells; source X of 300 cells per dataset against "
     "log1p(CP10k); a structural pass over the six count files (per-cell protein-coding library share); all "
     "extract tables", "per-cell and one-gene quantities only; the first version of one validator script (the "
     "dedup check) ran outside the heavy-process slot for about 12.5 CPU-minutes at machine load 15-20; outputs "
     "were not affected (G1 memo fix C15)"),
    ("look_g1_v_marginals", "Independent validation of the marginals: the extract counts read in full to form "
     "per-block x per-gene nonzero counts, per-cell kept-gene sums and per-lineage detection fractions; the E1 "
     "edge-state set sizes recomputed from one-gene block-detection indicators",
     "one-gene indicators; only set sizes were examined"),
    ("look_g1_v_pseudotime", "Independent validation of the pseudotime stage: the lineage counts (all genes) read "
     "about 4 times for an independent DPT on O, the plasmode DPT on O2 and 3-4 half-sample DPTs per lineage; the "
     "O-gene PCA root-to-end axis and radial distance; lib_nonE; R2_t of 20 random evaluation genes per lineage "
     "(B_plasma values printed); cell-level summaries (gap composition, Spearman of library and u, u by donor and "
     "tissue, within-state half-sample Spearman); a module rerun compared bytewise only (R2_t of every evaluation "
     "gene); the column names of the legacy sp29 directionality_results.csv printed once, including the legacy "
     "result names Peak_Corr and Zero_Lag_Corr", "ordering-gene computations allowed by pt_outcome_blind and "
     "one-gene R2_t; legacy result column names seen, no result value read"),
    ("look_g1_v_protocol", "Independent protocol audit: the extract and stage metas; B_plasma diagnostics.json "
     "(including the placebo Spearman values); every output schema; the gene split cross-tabulated with the "
     "references; the exposure of the C1 N2 control to the ordering sets (set membership only); the cell overlap "
     "of the lineages with the C1 analysis cells; the header of the legacy sp28 edge_summary.csv (result columns "
     "not read)", "set membership and design quantities"),
    ("look_g1_verify_p1", "Two verifications of the N2-exposure finding of the protocol audit: pair counts from set "
     "membership, detection quartiles of the N2 pools and the cell overlap; printed the stored summary of B_plasma "
     "donor half h000 (Spearman with the full ordering 0.7775) and parts of B_plasma diagnostics.json (gap, "
     "Cramer's V, the first diffusion eigenvalues, state medians)", "set membership and ordering quantities"),
    ("look_g1_p_root_placebo", "G1 probe of the DPT root and the placebo orderings: full-data and half-sample "
     "HVG/PCA/kNN/diffusion/DPT on O under root rules A1-A5 with and without root jitter (B_plasma 20 donor "
     "halves; mono_macro 20 donor and 20 cell halves; AT2_AT1 6 donor and 20 cell halves); placebo constructions "
     "B1-B5; PCA loading cosines and principal angles between halves; the variance and eigenvalue ratios of the "
     "O-HVG PCA printed", "ordering-gene computations only; the PCA spectra are O x O information on the lineage "
     "cells and inform no C3 choice; the root rule was built iteratively on these halves (A1-A4 with 10% jitter, "
     "then jitter widths, A4L and A5, then full-data A5) with half-sample stability as the criterion and no pair "
     "outcome; the 1% jitter was chosen after the 10% jitter gave bad draws and the 0.75 DC1-AUC flag after every "
     "probed AUC was >= 0.818; the probed halves are the first 20 (6) stored designs, which M7 reuses; "
     + AFTER_RUN),
    ("look_g1_p_states_caps", "G1 probe of the block key, state map and caps: the source obs of the three files "
     "(including cell_type_ontology_term_id, free_annotation, broad_cell_class and sample_id); block, unit and cap "
     "counts under both block keys and the merge scenarios; kidney cells per run; broad-block coverage and label "
     "mix; mono_macro tertile counts from the stored u (exact) and from re-ranked proxies for alternative tissue "
     "rules, after the donor rule had failed", "design quantities; shared.block, state_map and the kidney cap are "
     "decided after this look, and keeping the tissue rule was recommended knowing the donor-rule outcome; "
     + AFTER_RUN),
    ("look_g1_p_library", "G1 probe of the library gene set: the full source rows (60,606 genes, decontX and raw) "
     "of 5,801 sampled in-cap cells; per-cell sums over 20 gene sets; per state and gene the mean share and "
     "detection of RP pseudogenes, TR, uncaught IG and non-coding genes; Spearman and within-block correlations "
     "between library variants (per-cell totals); the Ig-class share of the 14 plasma cells with a high "
     "uncaught-IG share against the other plasma cells; the tail of the pseudotime log (AT2_AT1 cell-half "
     "Spearman)", "per-cell and one-gene quantities; the plasma-cell comparison involves two gene-set shares, both "
     "outside the universe; " + AFTER_RUN),
    ("look_g1_memo", "Gate G1 decision memo, draft and final: the G1 summary, the decision log, PRESPECIFIED, the "
     "plan and design annex, the validation and probe outputs, the pipeline logs and the extract metas; its own "
     "checks read the lineage cells.parquet (DPT and state: cells in and around the gap windows, consecutive DPT "
     "gaps, the largest DPT values), design_blocks.csv (macrophage donors and subtype blocks, lung donors per "
     "state), the stored half-sample summaries and diagnostics, and the CollecTRI records whose target is an "
     "RP-class gene (reference data)", "design, per-cell, ordering and one-gene quantities; no two-gene statistic"),
    ("look_g1_memo_review", "Three reviews of the G1 memo (numbers, statistics, completeness): the G1 summary, the "
     "design tables, the extract metas, immune genes.parquet, the pseudotime diagnostics, gene_split.csv, "
     "run_info.json and cells.parquet (DPT and state, gap windows, AT2_AT1 donor x state counts, B_plasma donors); "
     "the probe outputs, including kidney MALAT1 detection by state and 10X run; the validation outputs; the "
     "CollecTRI RP-target records; design arithmetic", "design, ordering and one-gene quantities; no two-gene "
     "statistic"),
    ("look_g1_impl_tests", "Data-marked unit tests run by accident while the G1 decisions were implemented (before "
     "the post-G1 rerun): test_real_kidney_dry_run and test_real_kidney_log_scale_check (4 runs; the kidney obs and "
     "indptr, and for 100 seeded rows the decontX counts and the stored X, compared by assertion), "
     "test_real_extract[kidney] (1 run; the kidney extract meta, cells and genes tables, stopped by the block-count "
     "check of the uncapped rule), test_state_rules_agree_on_every_real_label (the cell_type labels of the three "
     "files) and test_reference_symbols_real_inputs (reference tables); since then data tests are deselected by "
     "default (pytest.ini, -m data to run them)", "pass/fail only, nothing printed or stored; per-cell and "
     "one-gene quantities; no two-gene statistic"),
    ("look_g1_rerun_validation", "Re-validation of the S1 rerun after gate G1 (run 20261027_120053_112085, code "
     "a03b3bc; the extract libraries and the kidney re-extract come from run 20261027_115532_609901, code ab80801, "
     "which stopped in marginals) and its skeptic checks, against the pre-rerun copies and the committed S1 design "
     "tables: the three extract metas, cells.parquet (every column) and genes.parquet; the six count files in full "
     "(per-cell sums over the library genes and the four dominant classes; content hashes) and 2,000 seeded cells "
     "per dataset read directly; the kidney source file (obs, var feature_type, both count layers on the kept "
     "genes compared entry by entry with the extract; the stored X of all 9,227 cells against log1p(CP10k), and "
     "500 seeded 100-cell resamples of that check); source obs observation_joinid and compartment for the dedup; "
     "the design tables, marginals metas, immune dataset_genes detection (N2 pool size) and the G1 summary against "
     "its pre-rerun copy; the kidney run ladder and the broad-class label mixes recomputed from the immune obs "
     "labels and in_cap flags; the lineage cells, plasmode, half, placebo and sensitivity orderings and the "
     "diagnostics, design and run records (Spearman between orderings overall and within state, u by donor and "
     "state, donor tertile tables, gap windows, root and medoid donors, Cramer's V, AUC of u by state, root-state "
     "u percentiles); gene_split.csv before and after (detection, mean_log, deciles, set labels; the split replayed "
     "on both mean_log; AT2_AT1 mean_log recomputed from the lung counts); N2 pair counts by O, O2 and HVG "
     "membership and the DoRothEA C/D share of O (set membership); the data-marked tests (pass/fail)",
     "per-cell, one-gene, ordering, label and design quantities and set-membership pair counts only; no statistic "
     "of two genes; the rerun orderings, its donor-rule outcome (B_plasma 11 of 16 donors, mono_macro 6 of 12, "
     "AT2_AT1 2 of 4) and the AT2_AT1 donor axis were seen after the G1 decisions, while sim, cond, the C2 "
     "analysis keys of leadlag, motifs and assoc were pending F1; a choice made on them says so in its row"),
]

NOTES = {
    "state_definition": "provisional rule from the label list of the immune file; reviewed by the author at G1",
    "state_map": "provisional; the annex rule (drop a parent when a child is eligible) would drop the 81k-cell "
                 "CD4 T state because naive CD4 T is eligible; reviewed by the author at G1 and kept unchanged "
                 "(g1_d3_state_map)",
    "extract_cells": f"{PLAN}, sections 2 and 3 (stage S1); except kidney (shared.extract_cells_by_dataset, gate G1, "
                     "2026-10-27)",
    "universe_detection": f"{PLAN}, sections 2 and 3 (stage S1); confirmed at G1 on 2026-10-27 (g1_d11_universe)",
    "lineage_tissue_rule": "critique m-7 (pseudotime confounded with tissue for monocyte -> macrophage)",
    "gene_split": "plan v1: a third gene set O2 gives the plasmode an ordering independent of the analysis "
                  "pseudotime (critique M-18)",
}


def rows() -> list[dict]:
    out = []
    for sec, items in (("shared", SHARED), ("leadlag", LEADLAG)):
        for k, v in items.items():
            note = NOTES.get(k, f"{PLAN}, sections 2 and 3 (stage S1)")
            by = SUPERSEDED.get((sec, k))
            if by == "s1":
                out.append(dict(id=f"pre.{sec}.{k}~s1", date=DATE, status="superseded", item=f"{k} = {v}",
                                note=f"{note}; superseded on {DATE_REVISED} (pre.{sec}.{k})"))
            elif by == "g1":
                out.append(dict(id=f"pre.{sec}.{k}~s1", date=DATE, status="superseded", item=f"{k} = {v}",
                                note=f"{note}; superseded at gate G1 on {DATE_REVISED} by module g1 (pre.{sec}.{k})"))
            else:
                out.append(dict(id=f"pre.{sec}.{k}", date=DATE, status="prespecified", item=f"{k} = {v}", note=note))
    for sec, items in REVISED.items():
        for k, v in items.items():
            if (sec, k) in REVISED_SUPERSEDED:
                out.append(dict(id=f"pre.{sec}.{k}~s1r", date=DATE_REVISED, status="superseded", item=f"{k} = {v}",
                                note=f"{REVISED_NOTES[k]}; superseded at gate G1 on {DATE_REVISED} by module g1 "
                                     f"(pre.{sec}.{k})"))
            else:
                out.append(dict(id=f"pre.{sec}.{k}", date=DATE_REVISED, status="prespecified", item=f"{k} = {v}",
                                note=REVISED_NOTES[k]))
    out += [dict(id=i, date=DATE_REVISED, status="pre_freeze_look", item=it, note=n) for i, it, n in LOOKS + LOOKS_G1]
    return out
