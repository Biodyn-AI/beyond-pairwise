"""Decision-log rows of stage S1 (module ``s1``): the data-layer and pseudotime-protocol keys of PRESPECIFIED,
fixed on 2026-10-26 before any statistic that involves two genes was computed.

    python -m sagmb.decisions write s1

As in ``decisions_s0``, the items are literal snapshots of the values: a later change of one of these keys
makes ``test_decisions`` fail until it is recorded with a new dated row (the old row superseded).
``pre.shared.state_definition`` replaces the S0 wording (kept as ``pre.shared.state_definition~s0``,
superseded): nested subtypes are merged into a populous parent label instead of dropping the parent.

``REVISED`` holds the keys changed or added on 2026-10-27 after the review of the S1 modules, still before any
two-gene statistic: a changed key keeps its 2026-10-26 row as ``pre.<section>.<key>~s1`` (superseded).  ``LOOKS``
discloses the looks at application files made while building and reviewing the S1 modules.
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
# keys whose 2026-10-26 row is replaced by a REVISED row
SUPERSEDED = {("shared", "dominant_gene_regex"), ("leadlag", "gene_split")}

REVISED_NOTES = {
    "dominant_gene_regex": "S1 review: the rp pattern missed RPLP0, RPLP1, RPLP2, RPSA and RPL36AL (about 1% of "
                           "the non-dominant library); RPL/RPS pseudogenes stay dominant as before; the author "
                           "confirms the pseudogene rule at G1",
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
     "dry-run block and cap counts", "design quantities only; no count matrix read"),
    ("look_s1_smoke_extracts", "Smoke extractions of the kidney file and the 20k immune subset with the S1 rules, "
     "verified against the source (counts, libraries, log1p(CP10k) check)", "one-gene and per-cell quantities only"),
    ("look_s1_smoke_marginals", "Smoke marginals on the kidney and 20k-subset extracts (block sums, universe, "
     "reliability, edge-set sizes from one-gene detection indicators); one diagnostic run treated every state with "
     "an eligible block as an analysis state to exercise the E1 counting", "one-gene quantities only; the "
     "diagnostic outputs were deleted"),
    ("look_s1_smoke_pseudotime", "Smoke pseudotime of B_plasma on the 20k-subset extract: gene split, DPT on the "
     "ordering genes, root-jitter and half-sample Spearman with the full ordering, one-gene R2_t of the evaluation "
     "genes, placebo and library-size orderings", "no statistic of two evaluation genes; informed the S1 review "
     "of gene_split and dpt.root"),
]

NOTES = {
    "state_definition": "provisional rule from the label list of the immune file; reviewed by the author at G1",
    "state_map": "provisional; the annex rule (drop a parent when a child is eligible) would drop the 81k-cell "
                 "CD4 T state because naive CD4 T is eligible; reviewed by the author at G1",
    "lineage_tissue_rule": "critique m-7 (pseudotime confounded with tissue for monocyte -> macrophage)",
    "gene_split": "plan v1: a third gene set O2 gives the plasmode an ordering independent of the analysis "
                  "pseudotime (critique M-18)",
}


def rows() -> list[dict]:
    out = []
    for sec, items in (("shared", SHARED), ("leadlag", LEADLAG)):
        for k, v in items.items():
            note = NOTES.get(k, f"{PLAN}, sections 2 and 3 (stage S1)")
            if (sec, k) in SUPERSEDED:
                out.append(dict(id=f"pre.{sec}.{k}~s1", date=DATE, status="superseded", item=f"{k} = {v}",
                                note=f"{note}; superseded on {DATE_REVISED} (pre.{sec}.{k})"))
            else:
                out.append(dict(id=f"pre.{sec}.{k}", date=DATE, status="prespecified", item=f"{k} = {v}", note=note))
    for sec, items in REVISED.items():
        for k, v in items.items():
            out.append(dict(id=f"pre.{sec}.{k}", date=DATE_REVISED, status="prespecified", item=f"{k} = {v}",
                            note=REVISED_NOTES[k]))
    out += [dict(id=i, date=DATE_REVISED, status="pre_freeze_look", item=it, note=n) for i, it, n in LOOKS]
    return out
