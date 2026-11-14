"""Shared paths, prespecified constants and helpers for the SAGMB analysis.

Every stage of the pipeline imports this module, so that locations, the
analysis decisions fixed in advance (``PRESPECIFIED``), seeds, thread caps and
the freeze guard are defined in exactly one place.

Conventions
-----------
* Genes are Ensembl gene ids without version internally; HGNC-approved
  upper-case symbols are used only for display and for joining references.
* An *edge* is an ordered pair ``(tf, target)`` with ``tf`` a Lambert et al.
  (2018) human transcription factor and ``tf != target``.
* Small manuscript tables are CSV under ``data/sagmb/tables/`` (in git); large
  intermediates go to ``outputs/sagmb/`` on the internal disk (simulation and
  summary outputs) or on the external drive (expression extracts).
* An analysis choice that could be tuned on application data is fixed in
  ``PRESPECIFIED`` and logged in ``analysis_decisions.csv`` before the freeze
  that covers it (F1: data layer, simulation designs and switching rules;
  F2: application keys).  See ``planning/SAGMB_REFRAME_PLAN.md``.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# Locations
# ----------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[2]                   # git repository root
SP = REPO.parent                                             # subproject root (not in git)
BW = SP.parent                                               # biodyn-work root
EXT = Path(os.environ.get(
    "SAGMB_EXT", "/Volumes/Crucial X6/MacBook/biomechinterp/biodyn-work"))

DATA = REPO / "data" / "sagmb"
INPUTS = DATA / "inputs"             # reference inputs (licensed files gitignored; manifest in git)
TABLES = DATA / "tables"             # script-generated analysis tables (CSV, in git)
CONFIGS = REPO / "configs" / "sagmb"
PAPER = REPO / "paper" / "sagmb"
DECISION_LOG = TABLES / "analysis_decisions.csv"
# decisions that name people, other manuscripts or private paths stay outside the public repository
PRIVATE_DECISION_LOG = SP / "planning" / "private_decisions.csv"
FREEZE_FILE = CONFIGS / "freeze.json"
INPUTS_MANIFEST = INPUTS / "inputs_manifest.json"

OUT = Path(os.environ.get("SAGMB_OUT", str(SP / "outputs" / "sagmb")))   # internal disk
OUT_EXT = Path(os.environ.get(
    "SAGMB_OUT_EXT", str(EXT / "subproject_merged_D_beyond_pairwise" / "outputs" / "sagmb")))
REPORTS = OUT / "reports"

# Tabula Sapiens source files (CELLxGENE schema 7.0.0; X = log1p(CP10k) of
# decontX counts, layers['decontXcounts'] = ambient-corrected counts,
# .raw = raw counts).
_TS_RAW_EXT = EXT / "single_cell_mechinterp" / "data" / "raw"
TS_H5AD = {
    "immune": _TS_RAW_EXT / "tabula_sapiens_immune.h5ad",
    "lung": _TS_RAW_EXT / "tabula_sapiens_lung.h5ad",
    "kidney": BW / "single_cell_mechinterp" / "data" / "raw" / "tabula_sapiens_kidney.h5ad",
    # strict subset of the immune file; unit-test fixtures and legacy reproductions only
    "immune_subset_20000": _TS_RAW_EXT / "tabula_sapiens_immune_subset_20000.h5ad",
}
CELLXGENE_COLLECTION = "e5f58829-1a66-40b5-a624-9046778e74f5"
# dataset versions of the files analysed (from uns/citation; checked by sagmb.data.inputs h5ad)
TS_DATASET_VERSIONS = {
    "immune": "e62b0182-368f-4875-8ac1-f49e3d5eda60",
    "lung": "40f8b1a3-9f76-4ac4-8761-32078555ed4e",
    "kidney": "65ca6e36-73b0-4c88-b0f3-7b23b48844ad",
}
TS_PUBLICATION_DOI = "10.1126/science.abl4896"

# Legacy analyses (reference only; reproduced in the supplement, never reused as results)
LEGACY = {
    "sp28": BW / "subproject_28_cell_state_conditional_circuits" / "implementation",
    "sp29": BW / "subproject_29_pseudotime_directionality_audit" / "implementation",
    "sp34": BW / "subproject_34_higher_order_motif_recovery" / "implementation",
}
# Local copies of the regulatory references, collected for the author's
# subproject 24 (OmniPath accesses dated in its inputs manifest)
SP24_INPUTS = BW / "subproject_24_multireference_latent_truth_model" / "data" / "r2" / "inputs"
R_LIB = SP / "r_lib"                 # separate R library: clubSandwich, wildmeta, metafor (test fixtures only)

# ----------------------------------------------------------------------------
# Prespecified analysis decisions
# ----------------------------------------------------------------------------
# Each top-level key of every section needs a row ``pre.<section>.<key>`` in the
# decision log, dated on or before the freeze that covers it
# (tests/sagmb/test_decisions.py).
#   * ``shared``, ``sim`` and the component sections ``cond``, ``leadlag``,
#     ``motifs``, ``assoc`` hold the data layer, the simulation designs, the
#     component designs (grids, bandwidths, nulls, lineages) and the switching
#     rules; they are frozen at F1, before any simulation runs.  F1 cannot be
#     written while a section is listed in ``pending_f1`` or is empty.
#   * ``app`` holds the application keys, set by applying the F1 switching
#     rules to the simulation output by script; frozen at F2, before any
#     application statistic.
SEED = 20261026

PRESPECIFIED = {
    "shared": {
        "seed": SEED,
        "datasets": {"immune": "primary", "lung": "descriptive", "kidney": "run_split_placebo",
                     "immune_subset_20000": "tests_and_legacy_only"},
        "dedup_rule": "each observation_joinid belongs to at most one analysis dataset; lung and kidney "
                      "use their non-immune compartments (their immune cells are in the immune file)",
        "assay_primary": "10x 3' v3",
        "assay_sensitivity": "10x 5' v2 (separate stratum, never pooled); Smart-seq excluded",
        "counts_log_scale": "decontXcounts",
        "counts_scale_L": "raw",
        "log_transform": "log1p(1e4 * Y / lib), lib = lib_<layer>_nondom of shared.library_genes",
        "log_check_tolerance_p99": 0.01,
        "size_factor_excluded_genes": "the genes outside shared.library_genes: every non-protein-coding gene and the "
                                      "protein-coding genes of the classes of shared.dominant_gene_regex",
        "size_factor_sensitivity": "all genes",
        "excluded_states": ["erythrocyte", "platelet"],
        "state_definition": "cell_type mapped by state_map: naive and activated CD4-positive and CD8-positive "
                            "alpha-beta T cell labels are merged into their parents (merge into the parent, a dated "
                            "deviation from plan v1 section 2's leaf rule allowed by critique M-16); every other kept "
                            "label is its own state, including tissue-resident macrophage, colon macrophage and "
                            "microglial cell (separate, ineligible states); generic labels without a subtype are "
                            "dropped even when populous ('monocyte' would pass the immune regime rule with 11 "
                            "donors); the author reviewed the map at G1 on 2026-10-27",
        "state_map": {
            "merge": {
                "naive thymus-derived CD4-positive, alpha-beta T cell": "CD4-positive, alpha-beta T cell",
                "activated CD4-positive, alpha-beta T cell": "CD4-positive, alpha-beta T cell",
                "naive thymus-derived CD8-positive, alpha-beta T cell": "CD8-positive, alpha-beta T cell",
                "activated CD8-positive, alpha-beta T cell": "CD8-positive, alpha-beta T cell",
            },
            "generic_dropped": ["T cell", "monocyte", "mononuclear phagocyte", "myeloid leukocyte", "leukocyte",
                                "hematopoietic cell", "granulocyte", "thymocyte"],
        },
        "state_sensitivities": ["manually_annotated == True only", "free_annotation (finer)",
                                "broad_cell_class (coarser)"],
        "block": "donor_id x tissue_in_publication x cell_type",
        "block_min_cells": 50,
        "block_cap": 500,
        "block_cap_sensitivity": 1000,
        "tissue_weights": "equal per tissue within a donor",
        "resampling_unit": "donor_id",
        "nested_levels": ["cell", "10X_run", "tissue_in_publication", "donor_id"],
        "tf_list": "Lambert et al. (2018), Is TF? == Yes",
        "gene_id_table": "HGNC complete set (ensembl_gene_id -> approved symbol)",
        "reference_primary": "CollecTRI (OmniPath), non-complex",
        "reference_sensitivities": ["DoRothEA A/B without co-expression evidence", "TRRUST v2",
                                    "ChIP (ReMap, ENCODE)"],
        "control_exclusion_references": ["CollecTRI", "DoRothEA A-D", "TRRUST v2"],
        "pair_orientation": "own sign of rho(0) for every curated and control pair",
        "control_permutation_unit": "gene (a control replaces a target in all of that target's pairs; "
                                    "the target is a member of its own matched set)",
        "p_value_empirical": "(1 + b) / (B + 1)",
        "alpha": 0.05,
        "margins": {"cond_m_fisher_z": 0.1, "motifs_delta_log_ratio": "log(1.10)", "assoc_Delta_rho": 0.2},
        "bradley_rule": "calibrated if the Monte Carlo 95% CI lies in [0.025, 0.075]; anti-conservative if "
                        "its lower limit > 0.075; conservative if its upper limit < 0.025; unclear otherwise",
        "max_heavy_processes": 2,
        "threads_per_process": 2,
        # ---- stage S1 (data layer; logged 2026-10-26 before any pairwise statistic) ----
        "cell_qc": {"min_decontx_total": 500, "min_detected_genes": 200, "consortium_qc": "kept as distributed"},
        "extract_strata": {"3p": "10x 3' v3", "5p": "10x 5' v2"},
        "extract_cells": "QC cells of blocks with >= block_min_cells QC cells, plus every QC cell of the lineage "
                         "states (whatever the block size); per block a seeded random rank; ranks below "
                         "block_cap_sensitivity are extracted and ranks below block_cap form the nested analysis "
                         "subsample",
        "extract_layers": {"decontx": "layers/decontXcounts", "raw": "raw/X"},
        "gene_set": "var feature_type == protein_coding; Ensembl ids; a duplicated symbol keeps the Ensembl id HGNC "
                    "maps to it",
        "dominant_gene_regex": {"ig": r"^(IG[HKL][VDJ][0-9A-Z-]*|IGH[AGMDE][0-9]?|IGKC|IGLC[0-9]+|IGLL[0-9]+|JCHAIN)$",
                                "hb": r"^HB(A1|A2|B|D|E1|G1|G2|M|Q1|Z)$", "mt": r"^MT-",
                                "rp": r"^(RP[LS][0-9]+[A-Z]?[0-9]*|RPLP[0-2]|RPSA|RPL36AL)$"},
        "universe_excluded_classes": ["mt", "rp", "hb"],
        "universe_detection": 0.10,
        "universe_detection_sensitivity": [0.05, 0.20],
        "regime_eligibility": {"immune": "at least 8 donors with an eligible block of the state",
                               "lung": "all 4 donors with an eligible block of the state"},
        # ---- stage S1 review (logged 2026-10-27, before any pairwise statistic) ----
        "block_gene_detection": {"min_nonzero": 5, "min_fraction": 0.05},
        # ---- gate G1 (author decisions of 2026-10-27, made on design quantities seen after the full S1 run) ----
        "library_genes": "lib_<layer>_nondom = sum of the counts of the kept protein-coding genes (shared.gene_set) "
                         "outside the classes of shared.dominant_gene_regex (gene_class empty); lib_<layer>_all = sum "
                         "over all source genes, used only for cell_qc, the log-scale check against the stored X "
                         "(shared.log_check_tolerance_p99), shared.size_factor_sensitivity and descriptive library "
                         "shares (the "
                         "non-library fraction 1 - lib_<layer>_nondom / lib_<layer>_all and the IG_/TR_ biotype "
                         "diagnostic of the extract meta)",
        "extract_cells_by_dataset": {
            "kidney": "every QC cell of the eligible blocks is extracted (no cap; this overrides the extraction cap of "
                      "shared.extract_cells for kidney only); cap_rank as for the other datasets; in_cap (cap_rank < "
                      "block_cap) and cap_rank < block_cap_sensitivity are nested subsets; the run-split placebo is "
                      "reported per eligible block on the nested ladder in_cap, cap_rank < 1000, the first 1000 cells "
                      "of each 10X run of the block in cap_rank order, all cells; the in_cap rung is the comparison "
                      "with the immune run split; no "
                      "segment labels exist, so a run difference may be compositional"},
    },
    "sim": {
        # ---- gate G1 (2026-10-27); the remaining simulation designs are written at F1 ----
        "leadlag_root": "the C2 simulation applies leadlag.dpt.root and leadlag.half_samples.root_jitter to its "
                        "re-estimated diffusion map, with pseudo-states root = the cells whose tau is below the q_root "
                        "quantile of the simulated cells' tau and terminal = the cells whose tau is above its "
                        "(1 - q_term) quantile, where q_root and q_term are the root- and "
                        "terminal-state cell shares of the real lineage the design mimics (B_plasma 0.597 / 0.403; "
                        "mono_macro 0.389 / 0.431; AT2_AT1 0.716 / 0.284)",
    },
    "cond": {
        # ---- gate G1 (2026-10-27); the remaining C1 keys are written at F1 ----
        "unit_statistic": "the statistic of unit r = (donor j, tissue t, state k) is zeta_r = sum_l w_l zeta_rl over "
                          "its eligible source-label blocks l, w_l = n_qc,l / sum_l' n_qc,l' (QC cells, not in-cap "
                          "cells), v_r = sum_l w_l^2 v_rl; a unit with one eligible label block uses that block; caps "
                          "and eligibility stay per label block (shared.block); on every scale (O, D, L); "
                          "sensitivities: (i) CD4/CD8 state-pooled correlation on QC-proportional subsamples of the "
                          "extracted label blocks; (ii) fixed-effect inverse-variance combination of the tissues of a "
                          "donor",
        "block_definition_sensitivity": "the robustness core-set 'block definition' is the tissue-pooled block of "
                                        "design-shared 1.3, donor_id x cell_type pooling the tissues of a donor "
                                        "(critique M-16); the two sensitivities of cond.unit_statistic are named "
                                        "sensitivities outside the core set",
        "n2_pool": "500 random pairs of distinct genes from the immune non-TF (Lambert list) protein-coding genes "
                   "outside the classes mt, rp and hb with dataset-level detection >= 0.05 (marginals "
                   "dataset_genes.detection; 8,893 genes at S1), stream cond.n2; N2 pairs pass the same per-state "
                   "eligibility as E1 edges; a pair whose two genes share an ordering set (O or O2 of one lineage) is "
                   "flagged by set membership; sensitivities: (i) N2 without flagged pairs; (ii) among N2 pairs of two "
                   "lineage-expressed non-forced genes, flagged against unflagged pairs (a contrast randomised by the "
                   "seeded gene split); disclosure: the S1 pseudotime PCA used the covariance of such pairs "
                   "internally, no pair-level value was stored or shown; no N2 for lung (descriptive)",
        "j_min_rule": "J_min = 5 if the Monte Carlo 95% upper limit of the size of M2-O is <= 0.075 in all S0 cells "
                      "with J = 4 and tau <= 0.10; otherwise 8 if J = 8 passes; otherwise 12 if J = 12 passes; "
                      "otherwise 16; at J_min = 16 E1 holds only edges eligible in CD8-positive, alpha-beta T cell "
                      "and macrophage (the two analysis states with >= 16 donors), which is stated with the result",
        "annotation_subset_reporting": "under the state sensitivity 'manually_annotated == True only' a state that "
                                       "loses regime eligibility is listed in that sensitivity with its eligible "
                                       "donor count instead of being omitted; its primary-analysis result is "
                                       "unaffected",
    },
    "leadlag": {
        # ---- stage S1 (pseudotime protocol; outcome-blind: ordering genes only) ----
        "lineages": {
            "B_plasma": {"dataset": "immune", "states": ["B cell", "plasma cell"], "root": "B cell",
                         "role": "primary"},
            "mono_macro": {"dataset": "immune",
                           "states": ["classical monocyte", "intermediate monocyte", "macrophage"],
                           "root": "classical monocyte", "role": "primary"},
            "AT2_AT1": {"dataset": "lung",
                        "states": ["pulmonary alveolar type 2 cell", "pulmonary alveolar type 1 cell"],
                        "root": "pulmonary alveolar type 2 cell", "role": "descriptive"},
        },
        "lineage_cells": "10x 3' v3 QC cells of the lineage states within the block_cap analysis subsample",
        "lineage_tissue_rule": "tissues in which every state of the lineage has >= 50 cells (pooled over donors)",
        "lineage_tissue_sensitivity": "all tissues",
        "gene_split": {
            "expressed": "detected (count > 0) in >= 1% of the lineage cells",
            "forced_evaluation": "every gene of a pair set evaluated in C2 (CollecTRI, DoRothEA A/B, TRRUST, "
                                 "literature "
                                 "subset; TFs and targets, CollecTRI complexes split into members) and every Lambert "
                                 "TF "
                                 "(genes.is_tf)",
            "excluded_classes": "genes of shared.universe_excluded_classes enter neither O, O2 nor the extra "
                                "evaluation "
                                "genes",
            "other_genes": "random split stratified by lineage mean log-expression decile: 1/2 ordering set O, "
                           "1/4 plasmode ordering set O2, 1/4 evaluation set",
            "seed_label": "leadlag.gene_split.<lineage>",
        },
        "dpt": {"hvg_n": 2000, "hvg_flavor": "seurat", "hvg_from": "O only", "n_pcs": 30, "n_neighbors": 15,
                "knn": "exact (brute force)", "n_dcs": 10, "n_branchings": 0,
                "root": "root = the DPT-space medoid of the run's extreme set. DC1 = the diffusion component with "
                        "the largest eigenvalue below 0.9994 (X_diffmap[:, 1] when the kNN graph is connected and its "
                        "second eigenvalue is below 0.9994), oriented so that its median over the terminal-state "
                        "cells (the last state of lineages.<lineage>.states) exceeds its median over the root-state "
                        "cells (equal medians keep the sign of X_diffmap; a run without terminal-state cells keeps "
                        "it, has an undefined AUC and is flagged as an AUC < 0.75 run). Extreme set = the "
                        "ceil(0.10 n_root) root-state cells with the smallest oriented DC1 (n_root = the run's "
                        "root-state cells in its ordering, i.e. those with a positive ordering library; the AUC is "
                        "taken over the run's terminal- and root-state cells in its ordering). DPT space = the "
                        "diffusion "
                        "components with eigenvalue < 0.9994, each multiplied by lambda/(1 - lambda) (the weighted "
                        "non-stationary part of scanpy's DPT distance, which also adds an unweighted term for "
                        "components with eigenvalue >= 0.9994). Medoid = the member of the extreme set with the "
                        "smallest sum of DPT-space Euclidean distances to the other members. Ties in DC1 and in the "
                        "medoid sum are broken by the lowest position in the run's cell order (cells.parquet row "
                        "order). Each run records the DC1 AUC of terminal-state against root-state cells, the "
                        "oriented-DC1 rank of the root among the root-state cells (1 = smallest) and the share of "
                        "root-state cells with a smaller oriented DC1 than the root; a run with AUC < "
                        "0.75 is flagged and kept (no half is dropped; the number of flagged halves is reported with "
                        "M7; a flagged full-data run is reported as an orientation caveat of its lineage). A run "
                        "whose kNN graph has more than one connected component is flagged; its cells outside the "
                        "root's component have non-finite DPT and are excluded and counted.",
                "time": "quantile scale u = (midrank(t) - 1/2) / n", "nonfinite": "excluded and counted"},
        "half_samples": {"S": 200, "design": "balanced donor halves in complementary pairs; all distinct halves "
                         "when fewer than S exist",
                         "root_jitter": "the half's own leadlag.dpt.root (extreme set and medoid re-estimated in the "
                                        "half), then uniform among the ceil(0.10 x size of the half's extreme set) "
                                        "members of that set nearest its medoid in the half's DPT space, ties by the "
                                        "lowest position in the half's cell order (about 1% of the half's root-state "
                                        "cells), stream leadlag.half_root.<lineage>.<kind>.h<iii> (half id "
                                        "zero-padded to 3 digits)",
                         "reestimated": "HVG, PCA, kNN, diffusion map, DPT"},
        "donor_rule": {"min_donors": 8, "min_cells_per_tertile": 20,
                       "fallback": "cell halves (M7c), flagged; no per-pair calls"},
        "placebo_orderings": {
            "random_projections": 20,
            "projection": "rank of the O-gene PCs times a random unit vector v_j (stream as stored)",
            "library_size_rank": "u of lib_<layer>_nondom (shared.library_genes) over the run's cells with a finite "
                                 "DPT",
            "half_samples": "in each half-sample, random-projection placebo j is the u of X_h W_h W_h^T g_j: the "
                            "half-centred HVG expression X_h of the half projected on its own PC subspace (W_h = the "
                            "sign-fixed PC loadings of the half's O run on its HVGs) along the fixed full-data gene "
                            "direction g_j = W v_j (W = the sign-fixed PC loadings of the full-data O run on its HVGs, "
                            "recomputed in each run and not stored; g_j restricted to the half's HVGs, 0 for a half "
                            "HVG outside the full-data HVGs); on the full data this equals the stored placebo "
                            "ordering up to floating-point rounding (checked in every run on the scores); the "
                            "library-size placebo of a half is the u of lib_<layer>_nondom over the half's cells "
                            "with a finite half DPT; sensitivity: the fixed-direction placebo (u of x g_j within the "
                            "half, "
                            "identical in ranks to the full-data placebo restricted to the half); half PCs multiplied "
                            "by v_j are not used; a resumed half run recomputes W from the full-data O run and "
                            "refuses to continue unless the recomputed full-data placebo u equals the placebo.parquet "
                            "the stored halves were made with (its SHA-256 is stored with the halves)",
            "two_group": "20 placebo orderings per lineage: the root-state cells first and all other lineage cells "
                         "after, each group in uniformly random order (stream "
                         "leadlag.placebo_two_group.<lineage>.<jj>, "
                         "j zero-padded to 2 digits); in every half-sample the order within each group is redrawn "
                         "(stream leadlag.placebo_two_group.<lineage>.<jj>.<kind>.h<iii>); u = the quantile time of "
                         "this order over all lineage cells of the run (or half)",
        },
        "plasmode_ordering": "DPT with the same protocol on O2",
        "gap_flag": {"threshold": 0.2, "window_cell_frac": 0.005,
                     "statistic": "the largest interval between DPT order statistics whose open interior holds fewer "
                                  "than window_cell_frac of the lineage cells with finite DPT, divided by the DPT "
                                  "range; the lineage is flagged when it exceeds threshold"},
        # ---- stage S1 review (logged 2026-10-27) ----
        "literature_subset": "the 56 rows (54 unique TF-Target pairs; 2 pairs are listed for two lineages) of the "
                             "legacy sp29 directionality_results.csv (columns TF, Target; SHA-256 "
                             "7395e315daa03fc0a34164cb8208993866e3a12fea3f099e28a78d5bb4df0385)",
        "temporal_r2": "cell-level R2 of one gene's log1p_cp10k expression on the full-data u: local-linear Gaussian "
                       "kernel smoother, h = 0.05, on 400 equal bins of u; donor fixed effects by backfitting "
                       "(10 iterations, sum_d n_d alpha_d = 0); R2_t = 1 - RSS/TSS of the donor-adjusted values; "
                       "computed for the evaluation genes in the pseudotime stage, before F2; unadjusted R2 as "
                       "sensitivity",
        "evaluability_screen": {"detection_primary": 0.10, "detection_sensitivity": 0.05, "r2_t_min": 0.01,
                                "rule": "both genes of a pair pass, on the lineage cells"},
        "half_state_min": 20,
        # ---- gate G1 (author decisions of 2026-10-27, made on design quantities seen after the full S1 run) ----
        "ordering_library": "the ordering expression of the O ordering (full data, every half, every placebo built "
                            "from its PCs, the all-tissues sensitivity) is log1p(1e4 Y_O / lib_O), and that of the "
                            "plasmode ordering is log1p(1e4 Y_O2 / lib_O2); lib_O and lib_O2 = the per-cell sums of "
                            "the counts (layer as for x) of the lineage's O and O2 genes of shared.library_genes "
                            "(gene_class empty; gene_split.csv); O and O2 genes of a class of "
                            "shared.dominant_gene_regex (ig) stay ordering features but are outside lib_O and lib_O2; "
                            "cells with "
                            "lib_O <= 0 or lib_O2 <= 0 are excluded from that ordering and counted; the expression of "
                            "the evaluation genes (R2_t, the C2 curves) stays log1p(1e4 Y / lib_<layer>_nondom) of "
                            "shared.library_genes; sensitivities: (a) lib_nonE = the sum of the counts of the genes of "
                            "shared.library_genes outside the lineage's E set (E_forced or E_extra), i.e. "
                            "lib_<layer>_nondom minus the counts of the non-dominant E genes; (b) the shared library "
                            "lib_<layer>_nondom; the E-gene share of lib_<layer>_nondom, the distributions of lib_O "
                            "and "
                            "lib_O2, and the Spearman of each sensitivity ordering with the primary are reported",
        # read by no S1 stage (C2 analysis keys decided at G1; the remaining C2 keys are written at F1)
        "root_segment_sensitivity": "C2 sensitivity (not in the robustness core set): the evaluation grid restricted "
                                    "to u above the 95th percentile of the root-state cells' u",
        "confirmatory": "M10 Theta per primary lineage (B_plasma, mono_macro), Holm over these 2 tests (plan v1 "
                        "sections 2 and C2); AT2_AT1 is descriptive and outside the family; the lineage-stratified "
                        "pooled Theta over the two primary lineages is secondary, reported with its interval and not "
                        "tested; per-pair M7 calls (BH q = 0.05 within lineage) only for a lineage that passes "
                        "leadlag.donor_rule on the u of the protocol approved at G1 (the S1 rerun after gate G1), "
                        "otherwise M7c (flagged, no per-pair calls); the donor-rule outcome of that rerun stands and "
                        "is "
                        "not a reason to change the protocol",
        "placebo_reporting": "real-data size of the shuffle-null pipeline, M7 and M10: their rejection rates on the "
                             "two-group placebo orderings (theta_P = 0 for every pair by P3 for unadjusted curves; for "
                             "the donor-adjusted curves, theta of the expected curves is computed by Monte Carlo on "
                             "the analysis scale and reported); M10 is reported as rejections out of the 20 draws per "
                             "lineage with a binomial interval; random-projection and library-size placebos: "
                             "rejection rates of all three reported next to the placebo's Spearman correlation with "
                             "u, as call rates along orderings without temporal meaning, with a descriptive "
                             "regression on |rho(placebo, u)| read at rho = 0; plasmode spike-ins (generated along the "
                             "O2 ordering, analysed along u): theta_true(delta) per spike-in by Monte Carlo on the "
                             "analysis scale (log1p CP10k) along the analysis u, M7 reported as the rejection rate of "
                             "H0: theta = theta_true and the coverage of theta_true; the rejection rate of theta = 0 "
                             "at delta = 0 is reported as a call rate with mean theta_true next to it; the minimal "
                             "detectable delay is a lower bound",
        "control_pools": "matched controls, decoy TFs and direction controls are non-TF genes of E (E_forced or "
                         "E_extra) outside the TF's reference targets (shared.control_exclusion_references), matched "
                         "on the joint bin of detection decile, mean log-expression decile, R2_t decile and "
                         "monotonicity class (decoys also on the half-rise position); M10u is used in simulation and "
                         "Tier A only",
        "monotonicity_class": "the larger of the isotonic R2 of the gene's donor-adjusted grid curve under increasing "
                              "and decreasing fits; monotone if >= 0.90 (the annex's landmark threshold), otherwise "
                              "landmark",
        "half_rise_position": "q = inf{u: (m(u) - m(0)) / (m(1) - m(0)) >= 1/2} of the gene's donor-adjusted grid "
                              "curve (annex E4); m is evaluated by the leadlag.temporal_r2 smoother, and m(0) and m(1) "
                              "are its values at u = 0 and u = 1",
    },
    "motifs": {},
    "assoc": {
        # ---- gate G1 (2026-10-27); the remaining C4 keys are written at F1 ----
        "c4_control_pool": "the controls of an E4 edge are drawn from U intersected with the E set of the lineage "
                           "used for L_e, outside the TF's reference targets (shared.control_exclusion_references)",
    },
    "app": {},
    "pending_f1": ["sim", "cond", "leadlag", "motifs", "assoc"],
}

# Sections covered by each freeze level (F2 includes everything F1 covers)
FREEZE_SECTIONS = {
    "F1": ("shared", "sim", "cond", "leadlag", "motifs", "assoc"),
    "F2": ("shared", "sim", "cond", "leadlag", "motifs", "assoc", "app"),
}


def canonical_json(obj) -> str:
    """Deterministic JSON (sorted keys, no whitespace) used for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def prespecified_hash(sections=None) -> str:
    """SHA-256 of the canonical JSON of the selected PRESPECIFIED sections."""
    keys = sorted(sections) if sections is not None else sorted(k for k in PRESPECIFIED if k != "pending_f1")
    return hashlib.sha256(canonical_json({k: PRESPECIFIED[k] for k in keys}).encode()).hexdigest()


# ----------------------------------------------------------------------------
# Seeds
# ----------------------------------------------------------------------------


def seed_for(label: str, base: int = SEED) -> int:
    """A reproducible 63-bit seed derived from ``base`` and a string label.

    Stages and replicates name their streams (e.g. ``"sim.cond.S0.rep17"``), so
    adding a stream never changes the numbers drawn by another one.
    """
    h = hashlib.sha256(f"{base}:{label}".encode()).digest()
    return int.from_bytes(h[:8], "big") & ((1 << 63) - 1)


def rng(label: str, base: int = SEED) -> np.random.Generator:
    return np.random.default_rng(seed_for(label, base))


# ----------------------------------------------------------------------------
# Threads, machine load, disk space
# ----------------------------------------------------------------------------
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")


def thread_env(n: int | None = None, base: dict | None = None) -> dict:
    """Environment for a pipeline subprocess with every BLAS/OpenMP/numba pool capped at ``n``.

    The caps only take effect in a process that has not loaded the libraries
    yet, so stages run as subprocesses with this environment.
    """
    n = int(n or PRESPECIFIED["shared"]["threads_per_process"])
    env = dict(os.environ if base is None else base)
    for v in THREAD_VARS:
        env[v] = str(n)
    return env


def _free_memory_gb() -> float:
    """Free plus inactive memory in GiB (macOS vm_stat; psutil elsewhere)."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
        page = 4096
        first = out.splitlines()[0]
        if "page size of" in first:
            page = int(first.split("page size of")[1].split()[0])
        pages = {}
        for line in out.splitlines()[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                pages[k.strip()] = int(v.strip().rstrip("."))
        free = pages.get("Pages free", 0) + pages.get("Pages inactive", 0) + pages.get("Pages speculative", 0)
        return free * page / 2**30
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        import psutil
        return psutil.virtual_memory().available / 2**30


def machine_status(max_load: float = 8.0, min_free_gb: float = 8.0) -> dict:
    """1-minute load average and free memory, with ``ok`` False when a heavy stage should wait."""
    load1 = os.getloadavg()[0]
    free = _free_memory_gb()
    return {"load1": load1, "free_gb": free, "max_load": max_load, "min_free_gb": min_free_gb,
            "ok": bool(load1 <= max_load and free >= min_free_gb)}


def check_free_space(path: Path, min_free_gb: float) -> float:
    """Raise if the disk holding ``path`` has less than ``min_free_gb`` GiB free; return free GiB."""
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    free = shutil.disk_usage(p).free / 2**30
    if free < min_free_gb:
        raise RuntimeError(f"only {free:.1f} GiB free on the disk of {path}; need >= {min_free_gb} GiB")
    return free


# ----------------------------------------------------------------------------
# Freeze guard
# ----------------------------------------------------------------------------


class FreezeError(RuntimeError):
    pass


def read_freeze() -> dict:
    """The written freezes ({level: entry}); a corrupt file raises FreezeError."""
    if not FREEZE_FILE.exists():
        return {}
    try:
        fr = json.loads(FREEZE_FILE.read_text())
    except (OSError, ValueError) as e:                     # ValueError: JSON or text decoding
        raise FreezeError(f"cannot read {FREEZE_FILE}: {e}") from e
    if not isinstance(fr, dict) or any(not isinstance(v, dict) or not {"hash", "date"} <= set(v)
                                       for v in fr.values()):
        raise FreezeError(f"{FREEZE_FILE} is malformed (each level needs 'hash' and 'date')")
    return fr


def freeze_guard(level: str, post_hoc: str | None = None, allow_env: bool = False) -> None:
    """Refuse to run a stage unless freeze ``level`` is written and PRESPECIFIED still matches it.

    A written freeze is always required.  ``post_hoc`` names a ``post_hoc`` row
    of the decision log dated on or after the freeze; it excuses a hash
    mismatch (a documented change after the freeze), nothing else.  With
    ``allow_env`` a stage module may take the id from ``SAGMB_POST_HOC`` (set
    by ``reproduce_all --post-hoc``); the override is reported on stderr.
    """
    if level not in FREEZE_SECTIONS:
        raise ValueError(f"unknown freeze level {level!r}")
    if post_hoc is None and allow_env and os.environ.get("SAGMB_POST_HOC"):
        post_hoc = os.environ["SAGMB_POST_HOC"]
        import sys
        print(f"freeze_guard({level}): post_hoc override from SAGMB_POST_HOC={post_hoc}", file=sys.stderr)
    fr = read_freeze().get(level)
    if fr is None:
        raise FreezeError(f"freeze {level} has not been written ({FREEZE_FILE}); run the freeze step first")
    now = prespecified_hash(FREEZE_SECTIONS[level])
    if fr["hash"] == now:
        return
    if post_hoc is None:
        raise FreezeError(f"PRESPECIFIED changed since freeze {level} ({fr['date']}): {fr['hash'][:12]} != "
                          f"{now[:12]}; log a post_hoc row and pass its id")
    from .decisions import read_log
    log = read_log()
    row = log[(log["id"] == post_hoc) & (log["status"] == "post_hoc")]
    if row.empty:
        raise FreezeError(f"post_hoc {post_hoc!r}: no post_hoc row with that id in {DECISION_LOG.name}")
    if str(row["date"].iloc[0]) < fr["date"]:
        raise FreezeError(f"post_hoc {post_hoc!r} is dated {row['date'].iloc[0]}, before freeze {level} "
                          f"({fr['date']}); a change after a freeze needs a row dated on or after it")


# ----------------------------------------------------------------------------
# Statistical helpers shared by the components
# ----------------------------------------------------------------------------


def fisher_z(r, clip: float = 0.999):
    """atanh of a correlation clipped to [-clip, clip]."""
    r = np.clip(np.asarray(r, dtype=float), -clip, clip)
    return np.arctanh(r)


def fisher_z_var(n, method: str = "fieller", r=None):
    """Large-sample variance of atanh(r) for a correlation from ``n`` observations.

    ``pearson``: 1/(n-3); ``fieller``: 1.06/(n-3) for Spearman (Fieller,
    Hartley and Pearson 1957); ``bonett_wright``: (1 + r^2/2)/(n-3) for
    Spearman (Bonett and Wright 2000).  None of these accounts for ties or for
    dependence between cells; C1 uses a grouped jackknife instead.
    """
    n = np.asarray(n, dtype=float)
    d = n - 3.0
    if np.any(d <= 0):
        raise ValueError("fisher_z_var needs n > 3")
    if method == "pearson":
        return 1.0 / d
    if method == "fieller":
        return 1.06 / d
    if method == "bonett_wright":
        if r is None:
            raise ValueError("bonett_wright needs r")
        return (1.0 + np.asarray(r, dtype=float) ** 2 / 2.0) / d
    raise ValueError(f"unknown method {method!r}")


# ----------------------------------------------------------------------------
# Genes
# ----------------------------------------------------------------------------
LAMBERT_TF = INPUTS / "humantfs_lambert2018.csv"
HGNC_FULL = INPUTS / "hgnc_complete_set_full.tsv"


@lru_cache(maxsize=1)
def lambert_tfs() -> frozenset:
    """Human TFs (Lambert et al. 2018, 'Is TF?' == 'Yes') as Ensembl gene ids (file hash checked)."""
    import pandas as pd
    from .data.inputs import checked_path
    df = pd.read_csv(checked_path("lambert", LAMBERT_TF))
    df = df[df["Is TF?"].astype(str).str.strip().str.lower() == "yes"]
    return frozenset(df["Ensembl ID"].astype(str).str.split(".").str[0])


@lru_cache(maxsize=1)
def ensembl_to_symbol() -> dict:
    """Map Ensembl gene ids (without version) to HGNC-approved upper-case symbols (file hash checked)."""
    import pandas as pd
    from .data.inputs import checked_path
    df = pd.read_csv(checked_path("hgnc", HGNC_FULL), sep="\t", dtype=str, usecols=["symbol", "ensembl_gene_id"]).dropna()
    return dict(zip(df["ensembl_gene_id"].str.split(".").str[0], df["symbol"].str.upper()))


# ----------------------------------------------------------------------------
# Small IO helpers
# ----------------------------------------------------------------------------


def ensure_dir(p: Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(obj, path: Path) -> None:
    ensure_dir(Path(path).parent)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def git_head() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def git_state() -> dict:
    """The git head and whether the working tree differs from it.

    ``dirty_sha256`` is the SHA-256 of ``git status --porcelain`` (untracked files included), empty for a clean
    tree; a stage records this dict so that the code that produced an output can be identified without mtimes.
    Outside a git checkout every field is empty and ``dirty`` is None.
    """
    head = git_head()
    if not head:
        return {"git_head": "", "dirty": None, "dirty_sha256": ""}
    try:
        st = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True,
                            check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"git_head": head, "dirty": None, "dirty_sha256": ""}
    return {"git_head": head, "dirty": bool(st.strip()),
            "dirty_sha256": hashlib.sha256(st.encode()).hexdigest() if st.strip() else ""}


def stage_code_state() -> dict:
    """The code a stage runs, for its meta: ``sagmb.reproduce_all.stage_git_state`` (``git_head``, ``dirty_code``,
    ``code_sha256``, ``run_id``).  Inside a driver run these are the driver's values at the start of the stage run,
    the same as in its timing row; ``git_state()`` there reports a dirty tree whatever the code, because the driver
    writes its records into data/sagmb/tables before the first stage."""
    from . import reproduce_all          # lazy: reproduce_all imports this module
    return reproduce_all.stage_git_state()
