"""Pinned inputs of the simulations: ``data/sagmb/tables/sim_design_inputs.csv`` and its internal-disk copies.

``sim.design_inputs`` (an F1 key): a simulation reads application data only through (a) the committed design
tables, (b) the one-gene and design outputs of the marginals and pseudotime stages, (c) eleven per-cell design
columns of the extract cell tables and (d) the outputs of the design_sets and assoc_design stages (written after F1;
not rows, see below), and before F1 a script writes ``sim_design_inputs.csv`` (path, content SHA-256, rows) for every
file of (a)-(c) that a simulation or the design_sets stage reads, with internal-disk copies of the per-cell columns
of the analysis subsample and of the decontX counts of each lineage's screened E genes (one copy that serves both
one-gene count reads of ``shared.outcome_blindness_rule``); the stages read the copies, never the external drive, and
refuse an input whose hash differs.  This module is that script and the reader the stages use.

The table
    one row per required input (``REQUIRED``; each with the keys that make a stage read it), columns ``path``,
    ``sha256`` and ``rows``, sorted by path, LF line ends, no index (``canonical_bytes``), so that the SHA-256 the
    F1 freeze note cites is a function of the pinned files alone.  Paths carry the placeholders ``{TABLES}``
    (``common.TABLES``) and ``{OUT}`` (``common.OUT``, the internal disk); a path that resolves outside the
    repository and ``OUT``, under the external drive (``common.EXT``, ``common.OUT_EXT``) or outside its own root
    is refused (``resolve``), so no machine path enters the table.  Rows (43):

    * (a) the committed design tables that a key names as an input: ``design_{blocks,edge_sets,libraries,lineages,
      runs,states,universe}.csv`` (no key reads design_donors, design_qc, design_run_ladder or design_state_review);
    * (b) ``{OUT}/marginals/<dataset>/{block_sums.h5,blocks.parquet,genes.parquet,state_genes.parquet,
      dataset_genes.parquet}`` for immune and lung (the lung-like arm of sim.cond_s5 and the lung E_ref of the
      AT2_AT1 pair sets; no simulation reads kidney) and ``{OUT}/pseudotime/<lineage>/{cells.parquet,
      gene_split.csv,gene_temporal.parquet,plasmode.parquet,halves.parquet,halves_summary.csv}`` for every lineage
      of PRESPECIFIED leadlag.lineages (sim.leadlag_inputs), pinned in place on the internal disk;
    * (c) the copies below.

    Not rows: the outputs of design_sets and assoc_design (written after F1, read by the content SHA-256 in their
    stage meta), the extract files on the external drive (the stages read the copies), the run-specific metas
    (``extract_meta.json``, ``marginals_meta.json``, ``run_info.json``, ``copy_meta.json``) and the reference inputs,
    which ``data/sagmb/inputs/inputs_manifest.json`` pins (``inputs.checked_path`` refuses a changed file).

Identity (``identity``) and rows (``count_rows``) per file type
    =========================================  ================================  ==================================
    file                                       ``sha256``                        ``rows``
    =========================================  ================================  ==================================
    ``.csv`` (design tables, pseudotime)       SHA-256 of the bytes              data records (header excluded)
    ``.parquet`` (marginals, pseudotime, the   SHA-256 of the bytes              ``num_rows`` of the file metadata
    per-cell copies, the gene indexes)
    ``block_sums.h5`` (marginals)              SHA-256 of the bytes              its ``n_blocks`` attribute
    ``counts_decontx_screened_E.h5`` (copies)  ``extract.content_sha256``        the screened genes (``shape[0]``)
    =========================================  ================================  ==================================

    The bytes identity is the one the existing records of these files hold (``MANIFEST.sha256`` for the committed
    tables, ``outputs_sha256`` of ``marginals_meta.json`` for the marginals outputs, block_sums.h5 included); a count
    copy is a CSR file of ``sagmb.data.extracted``, which is identified by its content hash (shape, indptr, indices,
    data), not by its bytes, and carries it as its ``content_sha256`` attribute, as the extract's count files do.

The copies (``copy``; the only step that reads the external drive), under ``{OUT}/pinned/``
    ``<dataset>/cells_design.parquet`` (immune, lung)
        the in_cap rows (cap_rank < shared.block_cap: the analysis subsample of shared.extract_cells, both
        strata) with exactly the columns ``CELL_COPY_COLUMNS`` (row, donor_id, block_id, 10X_run, in_cap,
        cap_rank, lineage_state and the four library columns), read with ``extracted.read_cells(columns=...)``, so
        observation_joinid is never copied (the extract identity checks read it with the other columns, only to
        hash them).
    ``<lineage>/counts_decontx_screened_E.h5`` and ``<lineage>/genes_screened_E.parquet`` (every lineage)
        the decontX counts of the lineage's screened E genes on its cells, copied unchanged and stored gene-major:
        one CSR row per gene (the gene index: ``ensembl_id``, ``extract_col``, in extract column order), one column
        per lineage cell (in the row order of the lineage's pseudotime cells.parquet, whose 'row' column holds the
        extract rows), so that each of the one-gene reads of shared.outcome_blindness_rule (exception (b), the
        design_sets curves; exception (a), the plasmode TFs) is one contiguous slice
        (``extracted.read_counts(path=..., rows=[i])``).  Screened = an E gene of gene_temporal.parquet that passes
        leadlag.evaluability_screen at its smaller detection threshold (detection_sensitivity 0.05, which holds the
        primary 0.10 screen; integer counts compared exactly, as the pseudotime stage does) and r2_t >= r2_t_min,
        so the one copy also serves the detection-0.05 matched sets that design_sets draws; every screened TF is a
        screened E gene.  Attributes: ``layer``, ``shape``, ``complete``, ``axes`` ("genes,cells"), ``dataset``,
        ``lineage``, ``content_sha256``, the SHA-256 of the bytes of the gene index and of the pseudotime
        cells.parquet and gene_temporal.parquet the copy follows (hashed from the bytes it parsed, so a file
        replaced while the copy is read fails the allowlist), the extract identity it was read from and the screen
        thresholds (``COUNT_ATTRS``).
    ``copy_meta.json``
        run-specific record (date, code state, the verified extract identities, each with ``identity_sha256``, the
        ``sha256`` of its extract meta's ``identity``, sizes); not a row of the table.

    Before the copy reads anything, ``copy`` checks that every ``{OUT}`` row resolves on the internal disk
    (``out_problems``: ``OUT`` set on the external drive is refused, not copied to), that the pseudotime outputs of
    every lineage give the design values of the committed ``design_lineages.csv`` (``lineage_problems``) and then the
    extract of each dataset (``extract_check``): its ``pseudotime.extract_identity`` (selection, decontX count
    content, the cell and gene columns the pseudotime stage read) against the ``extract_*`` columns that
    design_lineages.csv records for its lineages; the ``complete``, ``content_sha256`` and ``selection_sha256``
    attributes of its decontX count file against that identity; the content hash of every column of its cells.parquet
    against the ``identity`` of its extract_meta.json; and that identity against the ``extract_identity`` of the
    dataset's marginals_meta.json, so that every copied column (block_id, 10X_run, cap_rank and the raw libraries
    included) is the one the pinned marginals outputs were computed from.  It refuses any difference: the copies must
    come from the extract of the S1 reference run (shared.s1_reference_run; ``write --expect-run`` checks the run that
    wrote those marginals and pseudotime outputs).  The extract is checked again after the copies, and ``copy``
    refuses when that check finds a problem or another identity than the first one (``identity_sha256`` or a
    ``pseudotime.extract_identity`` field): the copies were then read from an extract that changed during the run.
    copy_meta.json is removed before the first copy is written and written only after that second check, so a run that
    the check refuses, or that is interrupted, leaves no record vouching for its copies, and ``write`` refuses them
    (``copy_meta.json: missing``).  The copy computes no statistic on any count: the bytes of the selected rows and
    columns are copied (the writer's integer and int32-range format checks aside), and the content hash of the written
    file must equal that of the selection; the step is recorded as pinning, not as a count read of
    shared.outcome_blindness_rule (whose two one-gene reads use the copy later).  Every written copy is checked
    against an allowlist (``copy_problems``: design columns only, no observation_joinid, one gene axis, attributes
    listed, consistent with the pinned pseudotime files).  The load guard (``common.machine_status``) is checked
    before the first extract check and before each copy (not before the second check, so that a busy machine cannot
    discard finished copies): while busy, ``copy`` polls every 60 s for at most ``--wait-busy MIN`` minutes (default
    ``SAGMB_WAIT_BUSY`` or 0) and then exits 75; ``--force-busy`` or ``SAGMB_FORCE_BUSY=1`` skips it.  Files are
    written to ``.tmp`` and renamed, so an interrupted copy never leaves a partial file; a rerun rewrites every copy.

Write, check and the reader
    ``write`` refuses an ``{OUT}`` row that ``resolve`` refuses (``out_problems``; before any file is read), copies
    that fail the allowlist, a missing or unreadable required file, a marginals output whose bytes differ from the
    ``outputs_sha256`` of its ``marginals_meta.json`` (or that has no meta), copies read from another extract than the
    one that meta records (the ``identity_sha256`` of copy_meta.json), a lineage without ``diagnostics.json`` (an
    unfinished pseudotime run) or whose cells.parquet and gene_temporal.parquet give other design values than the
    committed design_lineages.csv (``lineage_problems``) and, with ``--expect-run RUN_ID``, outputs whose stage
    records name another ``reproduce_all`` run; it then writes the table and prints its SHA-256 for the F1 note.  Once
    F1 is written (``common.read_freeze``, the reader the decisions module uses), ``write`` refuses to overwrite an
    existing table and ``copy`` an existing copy.  ``check`` recomputes every row and lists each difference (identity,
    rows, missing, unreadable or extra rows, non-canonical bytes, copy allowlist; with an ``{OUT}`` row refused, every
    refused row and no copy read).  ``pinned_path(path)`` returns the resolved path of a listed file only after its
    identity and rows equal the table's, and raises otherwise (``PinMismatch``, also for a listed file that can no
    longer be read, ``FileNotFoundError``, ``UnlistedInput``, ``PinError``); every stage reads its pinned inputs
    through it, as do the design-threshold checks of sim.replicate_policy (D) (``sagmb.sim.design_thresholds``).  A
    file-system ``path`` is expressed against its root as written (``input_key``), so a folder of ``OUT`` linked
    elsewhere inside ``OUT`` gives the listed path, as the placeholder form does, while ``resolve`` still refuses a
    link that leads outside the root.

    PYTHONPATH=src python -m sagmb.data.pinning copy [--wait-busy MIN | --force-busy]   # reads the external drive
    PYTHONPATH=src python -m sagmb.data.pinning write [--expect-run RUN_ID]           # data/sagmb/tables/...csv
    PYTHONPATH=src python -m sagmb.data.pinning check                                # exit 1 on any difference

Exit codes: 0 ok; 1 refused or a difference found; 75 the machine stayed busy (copy).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import posixpath
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp

from .. import common
from . import extracted

TABLE_NAME = "sim_design_inputs.csv"
COLUMNS = ("path", "sha256", "rows")
PLACEHOLDERS = ("TABLES", "OUT")                 # the roots a listed path may start from
COPIES_DIR = "pinned"                            # {OUT}/pinned
CELL_COPY = "cells_design.parquet"
COUNT_COPY = "counts_decontx_screened_E.h5"
GENE_INDEX = "genes_screened_E.parquet"
COPY_META = "copy_meta.json"
# sim.design_inputs (c): the per-cell design columns of the extract cell tables (no observation_joinid)
CELL_COPY_COLUMNS = ("row", "donor_id", "block_id", "10X_run", "in_cap", "cap_rank", "lineage_state",
                     "lib_decontx_nondom", "lib_raw_nondom", "lib_decontx_all", "lib_raw_all")
CELL_COPY_INT = ("row", "cap_rank", "lib_decontx_nondom", "lib_raw_nondom", "lib_decontx_all", "lib_raw_all")
CELL_COPY_BOOL = ("in_cap", "lineage_state")
GENE_INDEX_COLUMNS = ("ensembl_id", "extract_col")
COUNT_LAYER = "decontx"
COUNT_AXES = "genes,cells"
# attributes of a count copy (every one required; all scalars except shape)
COUNT_ATTRS = ("layer", "shape", "complete", "axes", "dataset", "lineage", "content_sha256", "genes_sha256",
               "cells_sha256", "gene_temporal_sha256", "source_selection_sha256", "source_counts_content_sha256",
               "screen_detection", "screen_r2_t_min")
COPY_META_KEYS = ("created", "code_state", "extract_identity", "screen", "cells", "counts", "note")
# attribute of the extract's decontX count file -> the pseudotime.extract_identity field it must equal
COUNT_FILE_ATTRS = {"content_sha256": "counts_decontx_content_sha256", "selection_sha256": "selection_sha256"}
# design_lineages.csv column -> pseudotime._screen_counts field (gene_temporal.parquet); n_cells: rows of cells.parquet
LINEAGE_SCREEN_COLUMNS = {"n_E_detect10": "n_detect10", "n_E_screen": "n_screen", "n_tf_detect10": "n_tf_detect10",
                          "n_tf_screen": "n_tf_screen"}
UNREADABLE = (OSError, ValueError, KeyError, csv.Error)   # a file that cannot be parsed (pyarrow, h5py, csv, json)
COPY_WINDOW = 5_000              # extract rows read per contiguous request (bounds the memory of one window)
MIN_FREE_GB = 10.0
POLL_SECONDS = 60.0
BUSY_EXIT = 75

_LINEAGE_SPECS = common.PRESPECIFIED["leadlag"]["lineages"]
LINEAGES = {lin: spec["dataset"] for lin, spec in _LINEAGE_SPECS.items()}   # lineage -> extract dataset
CELL_COPY_DATASETS = ("immune", "lung")          # immune: every design arm; lung: the lung-like arm of sim.cond_s5
IDENTITY_DATASETS = tuple(sorted(set(CELL_COPY_DATASETS) | set(LINEAGES.values())))


@dataclass(frozen=True)
class Required:
    """A row of the table: the path (placeholder form) and the keys that make a stage read the file (the first
    names it most directly; ``sim.design_inputs`` requires every row).  The readers are the simulation stages,
    design_sets, assoc_design, 'decisions switches', the C2 recomputation of the matching table and the
    design-threshold checks of sim.replicate_policy (D) (``sagmb.sim.design_thresholds``: |E1(J*)| for register
    entry 3, the pool share of mimic_B_plasma for entry 6).  A key is listed when its text names the file for one of
    these readers, as the source of the S1 values it quotes too (the set sizes that shared.edge_sets and assoc.e4
    quote from design_edge_sets.csv, the screen counts that assoc.e4 quotes from design_lineages.csv), when the file
    is an axis of a file it names (blocks.parquet and genes.parquet for block_sums.h5), when it uses a quantity that
    the files it names lack (the regime-eligible states of sim.cond_run; the lineage cells and genes of
    sim.leadlag_truth, sim.leadlag_m10 and sim.leadlag_metrics, which name no file; U_k for the E1 edge-states and U
    for E2) or when another key names the file as its source (sim.design_inputs for sim.cond_s5 and
    sim.leadlag_root, shared.outcome_blindness_rule for sim.leadlag_plasmode and leadlag.matching on the count
    copies).  A key whose text names a file only for the real-data application is not listed (motifs.objects and
    leadlag.m7 quote S1 values of the real network objects and lineages; the simulations that apply them compute
    those quantities on their own datasets).  A clause that only bounds the inputs of a stage, or of every simulation,
    by the classes of sim.design_inputs names no file and puts its key on no row: sim.cond_sequencing, whose 'inputs:
    only the committed design tables, the marginals and extract design outputs pinned by sim_design_inputs.csv' bounds
    sim_cond, is on none (the keys of the stage's steps name its files: sim.cond_s5 both per-cell copies, the lung one
    for its lung-like arm), and the keys whose clauses bound every simulation's inputs, shared.outcome_blindness_rule
    (iii) and sim.design_inputs, are listed only on the copies that their count-read exceptions and their pinning
    clause name.  A set that a step builds (E2, the E1 edge-states) puts the key of that step on the files it is built
    from, not each key that only draws from the built set: sim.leadlag_mechanisms and sim.leadlag_m10 draw from the E2
    that the first step of sim.leadlag_inputs builds."""
    path: str
    keys: tuple[str, ...]


# (a) committed design tables named as inputs by the keys (design_<name>.csv).  sim.design_inputs names the sources
# of sim.cond_s5 ('blocks and n_r (design_blocks)') and of sim.leadlag_root ('q_root and q_term (design_lineages,
# ...)': the root- and terminal-state shares of cells_by_state); sim.cond_s4b reads 'the marginals edge-set and block
# tables' (design_edge_sets, design_blocks); design_runs marks no regime-eligible state, so sim.cond_run takes the
# immune analysis states from design_libraries, as the other C1 keys do; sim.leadlag_metrics scales the donor-rule
# minimum by n/N_L and sets its fidelity diagnostics against the real lineage values (n_cells, cramers_v_donor,
# libsize_placebo_spearman and the half Spearman columns of leadlag.diagnostics), which no scalar of
# sim.leadlag_inputs holds; the design-threshold check of register entry 3 (sim.replicate_policy (D): the
# per-replicate FDP SD of the S4b cells T2 and T3) takes |E1(J*)| from design_edge_sets, where the entry states it
DESIGN_TABLE_KEYS = {
    "blocks": ("sim.motifs_real_design_inputs", "sim.assoc_structure", "assoc.splits", "sim.cond_s5", "sim.cond_s4b"),
    "edge_sets": ("sim.leadlag_inputs", "sim.switch_register", "assoc.e4", "sim.cond_s4b", "sim.replicate_policy",
                  "shared.edge_sets"),
    "libraries": ("sim.cond_generator", "sim.cond_s1", "sim.cond_compositional", "sim.cond_metrics",
                  "sim.leadlag_inputs", "sim.leadlag_ofat", "sim.motifs_real_design_inputs", "sim.cond_run"),
    "lineages": ("sim.leadlag_inputs", "sim.leadlag_switch_inputs", "sim.leadlag_dgp", "sim.leadlag_mimic",
                 "sim.leadlag_plasmode", "sim.leadlag_ofat", "sim.leadlag_tier2", "sim.switch_register", "assoc.e4",
                 "sim.leadlag_root", "sim.leadlag_metrics"),
    "runs": ("sim.cond_run",),
    "states": ("sim.cond_metrics",),
    "universe": ("sim.motifs_real_design_inputs", "sim.motifs_tier1"),
}
# (b) marginals outputs per dataset (OUT/marginals/<dataset>/<file>, sagmb.data.marginals.paths).  The rows of
# block_sums.h5 are those of blocks.parquet (state, donor, eligibility) and its gene columns those of genes.parquet,
# so every reader of the sums reads the block index, and every reader of a gene array the gene index too: the
# per-gene detection of sim.cond_s4b, the E1 edge-states of sim.cond_generator (one-gene block indicators,
# sim.cond_sequencing; the design_sets membership lists hold no state) and assoc.e4 (stage assoc_design), which
# writes each E4 edge's eligible states and donors and rebuilds E1 and E2 for the DoRothEA and TRRUST references
# from the same one-gene indicators.  U_k and U are read where shared.edge_sets takes them, the in_U_10pct columns of
# state_genes.parquet and dataset_genes.parquet (the files that motifs.objects and sim.motifs_real_design_inputs
# name for them): the eligible edge-states of every E1 edge of sim.cond_generator, sim.cond_s4b and sim.cond_s5 need
# U_k as well as the block indicators, and E2 (leadlag.pair_sets) needs the U of the lineage's dataset wherever a
# step builds it: design_sets (shared.edge_sets), assoc_design (assoc.e4), the first step of sim_leadlag
# (sim.leadlag_inputs: J_L, the E2-target medians and the screen-pass shares of sim_leadlag_design_scalars.csv;
# AT2_AT1's E2 is on the lung U) and the entry-6 design-threshold check of sim.replicate_policy (D); C4 is not
# performed in lung.  A reader that builds E_ref or E2 maps the reference symbols to genes (col, symbol,
# feature_name) and takes the Lambert TFs (is_tf) from that same dataset_genes.parquet, as marginals.e2_rows and the
# entry-6 check do, so genes.parquet is read only as the gene axis of block_sums.h5 (in lung by sim.cond_s5 alone:
# design_sets builds no lung E1)
MARGINALS_KEYS = {
    "immune": {"block_sums.h5": ("sim.cond_generator", "sim.cond_s1", "sim.cond_s4b", "sim.cond_s5",
                                 "shared.edge_sets", "assoc.e4"),
               "blocks.parquet": ("sim.cond_s4b", "sim.cond_s5", "shared.edge_sets", "sim.cond_generator",
                                  "sim.cond_s1", "assoc.e4"),
               "genes.parquet": ("sim.cond_s5", "shared.edge_sets", "sim.cond_s4b", "sim.cond_generator", "assoc.e4"),
               "state_genes.parquet": ("sim.cond_generator", "sim.cond_s5", "shared.edge_sets", "assoc.e4",
                                       "sim.cond_s4b"),
               "dataset_genes.parquet": ("sim.motifs_real_design_inputs", "sim.assoc_structure", "shared.edge_sets",
                                         "assoc.e4", "sim.leadlag_inputs", "sim.replicate_policy")},
    "lung": {"block_sums.h5": ("sim.cond_s5",),
             "blocks.parquet": ("sim.cond_s5",),
             "genes.parquet": ("sim.cond_s5",),
             "state_genes.parquet": ("sim.cond_s5",),
             "dataset_genes.parquet": ("sim.cond_s5", "shared.edge_sets", "sim.leadlag_inputs")},
}
# (b) pseudotime outputs per lineage (OUT/pseudotime/<lineage>/<file>).  Every lineage is mimicked (B_plasma and
# mono_macro in Tier 1, AT2_AT1 in Tier 2: sim.leadlag_tier2): the truths of its mimic designs take the libraries
# and the DPT quantile function of its real cells (sim.leadlag_truth), and sim.leadlag_metrics sets the detection
# and R2_t deciles of the simulated ordering genes against the real ones of its E_extra genes, whose values they
# copy (sim.leadlag_dgp).  Every lineage has a plasmode on its cells, O2 ordering and stored halves, and has its E2
# and its matched sets (detection sensitivities included) built by design_sets from its one-gene outputs; the
# primary lineages also enter C4: assoc.splits balances the halves on their lineage-state cells, the per-half
# pseudotimes of the 50 C4 splits (assoc.score_l, stage assoc_design) re-run leadlag.dpt on the O genes of
# gene_split.csv over the lineage cells of each half's donors, and assoc.e4 screens E2 on their R2_t
PSEUDOTIME_FILES = {
    "cells.parquet": ("sim.leadlag_inputs", "leadlag.matching", "sim.leadlag_mimic", "sim.leadlag_plasmode",
                      "sim.leadlag_truth"),
    "gene_split.csv": ("sim.leadlag_inputs", "leadlag.matching", "leadlag.sensitivities"),
    "gene_temporal.parquet": ("sim.leadlag_inputs", "sim.leadlag_dgp", "sim.leadlag_mechanisms", "leadlag.matching",
                              "shared.edge_sets", "sim.leadlag_metrics"),
    "plasmode.parquet": ("sim.leadlag_inputs", "sim.leadlag_plasmode"),
    "halves.parquet": ("sim.leadlag_inputs", "sim.leadlag_plasmode"),
    "halves_summary.csv": ("sim.leadlag_inputs",),
}
PRIMARY_LINEAGE_KEYS = {"cells.parquet": ("assoc.splits", "assoc.score_l"), "gene_split.csv": ("assoc.score_l",),
                        "gene_temporal.parquet": ("assoc.e4",)}
# B_plasma gives the inputs of the core, one-factor and M10 designs (sim.leadlag_dgp); sim.leadlag_m10 draws the
# (p, r) of its TFs and responders from B_plasma's screened TFs and E2 targets, and the entry-6 design-threshold check
# of sim.replicate_policy (D) takes the pool share of mimic_B_plasma (0.5 q_TF q_tgt, with the screen-pass shares of
# sim.leadlag_mimic) from the same genes, E2 on the immune U of dataset_genes.parquet
CORE_LINEAGE = "B_plasma"
CORE_LINEAGE_KEYS = {"gene_temporal.parquet": ("sim.leadlag_m10", "sim.replicate_policy")}
# (c) the internal-disk copies.  Every per-cell copy has the same keys: S5 reads both inside sim_cond (sim.cond_s5:
# the block_id, 10X_run, in_cap and libraries of its profiles' cells, as sim.design_inputs states for C1 S5; the lung
# copy in its lung-like arm), and sim.cond_sequencing, whose inputs clause bounds sim_cond to 'the marginals and
# extract design outputs pinned by sim_design_inputs.csv', is on no row (Required).  The count copy and its gene
# index serve the two count reads of shared.outcome_blindness_rule: (a) the real TF counts of sim.leadlag_plasmode,
# read by sim.leadlag_inputs, and (b) the full-data curves whose monotonicity class and half-rise bin
# leadlag.matching draws on (design_sets), which the C2 stage recomputes after F2 from the same pinned inputs
CELL_COPY_KEYS = ("sim.design_inputs", "sim.cond_s5")
COUNT_COPY_KEYS = ("sim.design_inputs", "shared.outcome_blindness_rule", "sim.leadlag_inputs", "sim.leadlag_plasmode",
                   "leadlag.matching")


def _required() -> tuple[Required, ...]:
    out = [Required(f"{{TABLES}}/design_{t}.csv", k) for t, k in DESIGN_TABLE_KEYS.items()]
    for ds, files in MARGINALS_KEYS.items():
        out += [Required(f"{{OUT}}/marginals/{ds}/{f}", k) for f, k in files.items()]
    for lin in LINEAGES:
        extra = PRIMARY_LINEAGE_KEYS if _LINEAGE_SPECS[lin].get("role") == "primary" else {}
        core = CORE_LINEAGE_KEYS if lin == CORE_LINEAGE else {}
        out += [Required(f"{{OUT}}/pseudotime/{lin}/{f}", k + extra.get(f, ()) + core.get(f, ()))
                for f, k in PSEUDOTIME_FILES.items()]
    out += [Required(f"{{OUT}}/{COPIES_DIR}/{ds}/{CELL_COPY}", CELL_COPY_KEYS) for ds in CELL_COPY_DATASETS]
    for lin in LINEAGES:
        out += [Required(f"{{OUT}}/{COPIES_DIR}/{lin}/{f}", COUNT_COPY_KEYS) for f in (COUNT_COPY, GENE_INDEX)]
    return tuple(sorted(out, key=lambda r: r.path))


REQUIRED = _required()


class PinError(ValueError):
    """A path or pinned file that may not be read: outside the permitted roots, unlisted, or changed."""


class UnlistedInput(PinError):
    """The path is not a row of sim_design_inputs.csv."""


class PinMismatch(PinError):
    """The file's identity or rows differ from the row of sim_design_inputs.csv."""


class CopyError(RuntimeError):
    """The copy step refused: the extract is not the recorded one, an input is inconsistent, or a copy fails the
    allowlist."""


class FrozenPins(RuntimeError):
    """F1 is written: the table and the copies it pins are not overwritten."""


class MachineBusy(RuntimeError):
    """The machine stayed busy longer than ``--wait-busy`` allows (the CLI exits 75)."""


def _say(msg: str) -> None:
    print(f"[pinning {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------


def table_path() -> Path:
    return common.TABLES / TABLE_NAME


def copies_root() -> Path:
    return common.OUT / COPIES_DIR


def cells_copy_path(dataset: str) -> Path:
    return copies_root() / dataset / CELL_COPY


def count_copy_paths(lineage: str) -> dict:
    d = copies_root() / lineage
    return {"counts": d / COUNT_COPY, "genes": d / GENE_INDEX}


def _under(p: Path, root: Path) -> bool:
    try:
        p.relative_to(root)
        return True
    except ValueError:
        return False


def _real(p: Path) -> Path:
    return Path(p).expanduser().resolve()


def _lexical(p: Path) -> list[Path]:
    """``[p]`` made absolute, symbolic links not followed, or ``[]`` when ``p`` has a ``..`` part:
    ``os.path.abspath`` drops a ``..`` together with the part before it, which names another folder when that part
    is a symbolic link."""
    return [Path(os.path.abspath(p))] if ".." not in Path(p).parts else []


_KEY = re.compile(r"^\{([A-Z_]+)\}/(.+)$")


def resolve(key: str) -> Path:
    """The resolved path of a listed path ``{TABLES}/...`` or ``{OUT}/...``; ``PinError`` for another placeholder,
    a path that is not in normal form, or one that resolves (symbolic links followed) outside its root, outside the
    repository and ``OUT``, or under the external drive (``common.EXT``, ``common.OUT_EXT``)."""
    m = _KEY.match(str(key))
    if m is None or m.group(1) not in PLACEHOLDERS:
        raise PinError(f"{key!r}: a pinned path starts with " + " or ".join(f"{{{p}}}/" for p in PLACEHOLDERS))
    rel = m.group(2)
    parts = rel.split("/")
    if posixpath.normpath(rel) != rel or rel.startswith("/") or any(x in ("", ".", "..") for x in parts):
        raise PinError(f"{key!r}: not a normalised relative path")
    root = _real(getattr(common, m.group(1)))
    p = _real(root / rel)
    if not _under(p, root):
        raise PinError(f"{key!r} resolves outside {{{m.group(1)}}}")
    if not (_under(p, _real(common.REPO)) or _under(p, _real(common.OUT))):
        raise PinError(f"{key!r} resolves outside the repository and OUT")
    for name in ("EXT", "OUT_EXT"):
        if _under(p, _real(getattr(common, name))):
            raise PinError(f"{key!r} resolves under the external drive ({name})")
    return p


def input_key(path) -> str:
    """The listed form of ``path``: a ``{TABLES}/...`` or ``{OUT}/...`` string as given, or a file-system path
    expressed against ``common.TABLES`` / ``common.OUT``.  The path is taken as written first, symbolic links not
    followed, so that a folder of a root that is a link elsewhere inside it keeps the listed path a stage builds: a
    path whose parts begin with those of a root as written, with no ``..`` part after them, is expressed against that
    root part by part (it names that root's file whatever links and ``..`` parts the root holds).  Otherwise the path
    made absolute (only when it has no ``..`` part, ``_lexical``) and then the path resolved are matched against each
    root made absolute (only when the root has no ``..`` part either) and resolved.  The key must pass ``resolve``, so
    every refusal of a listed path applies to the path form as well (a link that leads outside its root, the external
    drive); ``PinError`` for a path under neither root."""
    s = str(path)
    if s.startswith("{"):
        resolve(s)
        return s
    q = Path(path).expanduser()
    bases = {name: Path(getattr(common, name)).expanduser() for name in PLACEHOLDERS}
    for name, base in bases.items():
        rest = q.parts[len(base.parts):]
        if base.parts and q.parts[:len(base.parts)] == base.parts and rest and ".." not in rest:
            key = f"{{{name}}}/{'/'.join(rest)}"
            resolve(key)
            return key
    for p in _lexical(q) + [_real(q)]:
        for name, base in bases.items():
            for root in _lexical(base) + [_real(base)]:
                if _under(p, root):
                    key = f"{{{name}}}/{p.relative_to(root).as_posix()}"
                    resolve(key)
                    return key
    raise PinError(f"{path}: not under {{TABLES}} or {{OUT}}; only those files are pinned")


def out_problems() -> list[str]:
    """``resolve``'s refusal of each ``{OUT}`` row (empty list: none), from the paths alone: ``OUT`` set on the
    external drive, or a folder of ``OUT`` that a symbolic link takes outside it.  ``copy`` and ``write`` raise on it
    before they read or write a file (``_refuse_out``), and ``check`` lists it and reads no copy, so that no copy is
    written, read or vouched for on the external drive."""
    out = []
    for r in REQUIRED:
        if r.path.startswith("{OUT}/"):
            try:
                resolve(r.path)
            except PinError as e:
                out.append(str(e))
    return out


def _refuse_out(action: str) -> None:
    """``PinError`` (``action``: the first refusal of ``out_problems``) when an ``{OUT}`` row is refused."""
    bad = out_problems()
    if bad:
        more = f" (and {len(bad) - 1} more {{OUT}} rows)" if len(bad) > 1 else ""
        raise PinError(f"{action}: {bad[0]}{more}")


def _display(p: Path) -> str:
    """``{TABLES}/...``, ``{OUT}/...``, ``OUT_EXT/...`` or ``EXT/...`` where possible (messages and records)."""
    p = Path(p)
    for label, root in (("{TABLES}", common.TABLES), ("{OUT}", common.OUT), ("OUT_EXT", common.OUT_EXT),
                        ("EXT", common.EXT)):
        try:
            return f"{label}/{p.relative_to(root).as_posix()}"
        except ValueError:
            pass
    return str(p)


# ----------------------------------------------------------------------------
# Identity and rows
# ----------------------------------------------------------------------------


def is_count_copy(key: str) -> bool:
    return str(key).startswith(f"{{OUT}}/{COPIES_DIR}/") and str(key).endswith(f"/{COUNT_COPY}")


def identity(key: str, path: Path) -> str:
    """The ``sha256`` of a listed file: ``extract.content_sha256`` (shape, indptr, indices, data) of a count copy,
    the SHA-256 of the bytes of every other file."""
    if is_count_copy(key):
        from . import extract            # lazy: only the count copies need the extract module
        return extract.content_sha256(path)
    return common.sha256_file(path)


def count_rows(key: str, path: Path) -> int:
    """``rows`` of a listed file: CSV data records (header excluded), the parquet ``num_rows``, the ``shape[0]`` of a
    CSR file (a count copy: its genes) or the ``n_blocks`` attribute of block_sums.h5."""
    p = Path(path)
    if p.suffix == ".csv":
        with open(p, newline="") as fh:
            return max(sum(1 for rec in csv.reader(fh) if rec) - 1, 0)
    if p.suffix == ".parquet":
        return int(pq.ParquetFile(p).metadata.num_rows)
    if p.suffix == ".h5":
        with h5py.File(p, "r") as h:
            if "shape" in h.attrs:
                return int(np.asarray(h.attrs["shape"])[0])
            if "n_blocks" in h.attrs:
                return int(h.attrs["n_blocks"])
        raise PinError(f"{key}: an HDF5 file with neither a shape nor an n_blocks attribute")
    raise PinError(f"{key}: no row rule for {p.suffix!r} files")


def canonical_bytes(df: pd.DataFrame) -> bytes:
    """The table as written: columns ``COLUMNS``, rows sorted by path, LF line ends, no index."""
    out = df[list(COLUMNS)].sort_values("path", kind="mergesort").reset_index(drop=True)
    return out.to_csv(index=False, lineterminator="\n").encode()


def read_table(path: Path | None = None) -> pd.DataFrame:
    """The committed table as text (``FileNotFoundError`` when it is missing, ``PinError`` for other columns)."""
    p = Path(path) if path is not None else table_path()
    if not p.exists():
        raise FileNotFoundError(f"{_display(p)} missing; run: python -m sagmb.data.pinning write")
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    if tuple(df.columns) != COLUMNS:
        raise PinError(f"{_display(p)}: columns {list(df.columns)} != {list(COLUMNS)}")
    return df


def _unreadable(key: str, e: BaseException) -> str:
    """The message for a file that cannot be parsed (the exception type only: its text may hold a machine path)."""
    return str(e) if isinstance(e, PinError) else f"{key}: unreadable ({type(e).__name__})"


def pinned_path(path) -> Path:
    """The resolved path of a file listed in sim_design_inputs.csv, after checking that its identity and rows equal
    the listed ones.  ``path`` is the listed form (``{OUT}/marginals/immune/state_genes.parquet``) or a file-system
    path under ``common.TABLES`` / ``common.OUT``, expressed against its root as written (``input_key``: a folder
    linked elsewhere inside the root keeps the listed path).  Raises ``UnlistedInput``, ``FileNotFoundError`` (the
    file or the table missing), ``PinMismatch`` (also for a file that can no longer be read) or ``PinError`` (a path
    outside the permitted roots)."""
    key = input_key(path)
    tab = read_table()
    hit = tab[tab["path"] == key]
    if hit.empty:
        raise UnlistedInput(f"{key} is not listed in {TABLE_NAME}; a stage reads only pinned inputs")
    if len(hit) > 1:
        raise PinMismatch(f"{key} is listed {len(hit)} times in {TABLE_NAME}")
    p = resolve(key)
    if not p.exists():
        raise FileNotFoundError(f"{key}: pinned file missing")
    want = hit.iloc[0]
    try:
        got = identity(key, p)
        if got != want["sha256"]:
            raise PinMismatch(f"{key}: sha256 {got[:12]} != pinned {want['sha256'][:12]} ({TABLE_NAME}); the file "
                              "changed after the pinning")
        n = count_rows(key, p)
    except PinError:
        raise
    except UNREADABLE as e:
        raise PinMismatch(f"{_unreadable(key, e)}; the file changed after the pinning") from e
    if str(n) != want["rows"]:
        raise PinMismatch(f"{key}: {n} rows != pinned {want['rows']}")
    return p


# ----------------------------------------------------------------------------
# Extract identity, screen, load guard
# ----------------------------------------------------------------------------


def _lineage_table(columns) -> pd.DataFrame:
    """The committed design_lineages.csv as text (``CopyError`` when one of ``columns`` is missing)."""
    p = common.TABLES / "design_lineages.csv"
    if not p.exists():
        raise FileNotFoundError(f"{_display(p)} missing: the design values of the reference run are not recorded")
    tab = pd.read_csv(p, dtype=str, keep_default_na=False)
    miss = [c for c in columns if c not in tab.columns]
    if miss:
        raise CopyError(f"{_display(p)} has no columns {miss}")
    return tab


def _text(v) -> str:
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)


def _int_text(v) -> int | None:
    try:
        return int(_text(v))
    except ValueError:
        return None


def lineage_problems() -> list[str]:
    """Why the pseudotime outputs of a lineage are not those whose design values the committed design_lineages.csv
    holds (empty list: they may be).  The pseudotime stage writes n_cells = the rows of cells.parquet and the
    evaluability-screen counts n_E_detect10, n_E_screen, n_tf_detect10 and n_tf_screen of gene_temporal.parquet
    (``pseudotime._screen_counts``, recomputed here with the stage's own rule); a later run on other cells or other
    genes changes them.  Integer design values of one-gene quantities only; reads no count."""
    from ..leadlag import pseudotime as ptime
    try:
        tab = _lineage_table(["lineage", "n_cells", *LINEAGE_SCREEN_COLUMNS])
    except (FileNotFoundError, CopyError) as e:
        return [str(e)]
    except UNREADABLE as e:
        return [_unreadable("{TABLES}/design_lineages.csv", e)]
    out = []
    for lin in LINEAGES:
        hit = tab[tab["lineage"] == lin]
        if len(hit) != 1:
            out.append(f"{lin}: {len(hit)} rows in design_lineages.csv (one expected)")
            continue
        d = ptime.lineage_dir(lin)
        try:
            got = {"n_cells": int(pq.ParquetFile(d / "cells.parquet").metadata.num_rows)}
            sc = ptime._screen_counts(pd.read_parquet(d / "gene_temporal.parquet",
                                                      columns=["is_tf", "n_nonzero", "n_cells", "r2_t"]))
        except UNREADABLE as e:
            out.append(f"{lin}: pseudotime outputs unreadable ({type(e).__name__})")
            continue
        got |= {c: int(sc[f]) for c, f in LINEAGE_SCREEN_COLUMNS.items()}
        r = hit.iloc[0]
        diff = [f"{c} {v} != {_text(r[c])!r}" for c, v in got.items() if _int_text(r[c]) != v]
        if diff:
            out.append(f"{lin}: the pseudotime outputs are not those whose design values design_lineages.csv "
                       f"records ({'; '.join(diff)})")
    return out


def _count_file_problems(dataset: str, cur: dict) -> list[str]:
    """The extract's decontX count file is complete and carries the content and selection hashes of the identity
    ``cur`` (``COUNT_FILE_ATTRS``; attributes only, as ``extract._layer_complete`` reads them; no count read):
    ``pseudotime.extract_identity`` takes the count hash from extract_meta.json and never opens the file."""
    p = extracted.paths(dataset)[COUNT_LAYER]
    if not p.exists():
        return [f"{dataset}: no decontX count file at {_display(p)}"]
    try:
        with h5py.File(p, "r") as h:
            attrs = {k: h.attrs.get(k) for k in ("complete", *COUNT_FILE_ATTRS)}
    except UNREADABLE as e:
        return [f"{dataset}: {_display(p)} unreadable ({type(e).__name__})"]
    out = [] if bool(attrs["complete"]) else [f"{dataset}: {_display(p)} is incomplete"]
    for a, k in COUNT_FILE_ATTRS.items():
        if not _text(attrs[a]) or _text(attrs[a]) != _text(cur.get(k)):
            out.append(f"{dataset}: the {a} attribute of {_display(p)} is not the {k} of the extract identity "
                       "(another count file)")
    return out


def _full_identity_problems(dataset: str, cur: dict) -> list[str]:
    """The extract's cells.parquet has the content (every column, ``extract.frame_content_sha256``) that the
    ``identity`` of its extract_meta.json records (``extracted.read_identity``), and that identity is the
    ``extract_identity`` of the dataset's marginals_meta.json, i.e. the extract the pinned marginals outputs were
    computed from.  Covers the copied columns outside the pseudotime identity (block_id, 10X_run, cap_rank,
    lib_raw_*).  Sets ``cur["identity_sha256"]``.  Reads every column of cells.parquet (observation_joinid only to
    hash it)."""
    from . import extract, marginals
    try:
        full = extracted.read_identity(dataset)
    except KeyError:
        return [f"{dataset}: its extract_meta.json has no identity (an extract written before the field), so the "
                "copied columns cannot be verified"]
    if not isinstance(full, dict):
        return [f"{dataset}: the identity of its extract_meta.json is not an object"]
    cur["identity_sha256"] = _text(full.get("sha256"))
    out = []
    got = extract.frame_content_sha256(pd.read_parquet(extracted.paths(dataset)["cells"]))
    if got != _text(full.get("cells_content_sha256")):
        out.append(f"{dataset}: cells.parquet differs from the identity of its extract_meta.json "
                   "(cells_content_sha256 over every column)")
    mp = marginals.paths(dataset)["meta"]
    if not mp.exists():
        return out + [f"{dataset}: {_display(mp)} missing: the extract of the pinned marginals is not recorded"]
    rec = json.loads(mp.read_text())
    if not isinstance(rec, dict) or common.canonical_json(full) != common.canonical_json(rec.get("extract_identity")):
        out.append(f"{dataset}: the extract identity differs from the extract_identity of {_display(mp)} (the "
                   "marginals run read another extract)")
    return out


def extract_check(datasets=IDENTITY_DATASETS) -> tuple[list[str], dict]:
    """(problems, {dataset: identity}) of the canonical extract of each dataset: ``pseudotime.extract_identity``
    against the ``extract_*`` columns of every committed ``design_lineages.csv`` row of that dataset (and its
    ``extract_dataset`` and ``extract_canonical``), the decontX count file's attributes against that identity
    (``_count_file_problems``) and every column of cells.parquet against the full identity of the extract meta and
    of the marginals meta (``_full_identity_problems``; it adds ``identity_sha256`` to the identity).  Reads
    extract_meta.json, marginals_meta.json, the count file's attributes and the cell and gene tables (no count)."""
    from ..leadlag import pseudotime as ptime
    tab = _lineage_table(["lineage", "dataset", "extract_dataset", "extract_canonical",
                          *(f"extract_{k}" for k in ptime.EXTRACT_ID_KEYS)])
    problems, idents = [], {}
    for ds in datasets:
        rows = tab[tab["dataset"] == ds]
        if rows.empty:
            problems.append(f"{ds}: no row of design_lineages.csv records its extract identity")
            continue
        if not extracted.paths(ds)["meta"].exists():
            problems.append(f"{ds}: no extract at {_display(extracted.extract_dir(ds))}")
            continue
        try:
            cur = ptime.extract_identity(ds)
        except UNREADABLE as e:
            problems.append(f"{ds}: the extract at {_display(extracted.extract_dir(ds))} is unreadable "
                            f"({type(e).__name__})")
            continue
        idents[ds] = cur
        if not cur.get("canonical"):
            problems.append(f"{ds}: the extract at {_display(extracted.extract_dir(ds))} is not the canonical one")
        for _, r in rows.iterrows():
            lin = _text(r["lineage"])
            if _text(r["extract_dataset"]) != ds or _text(r["extract_canonical"]).lower() != "true":
                problems.append(f"{ds}: design_lineages.csv row {lin} records the extract of "
                                f"{_text(r['extract_dataset'])!r} (canonical {_text(r['extract_canonical'])})")
            diff = [k for k in ptime.EXTRACT_ID_KEYS if _text(r[f"extract_{k}"]) != _text(cur.get(k))]
            if diff:
                problems.append(f"{ds}: the extract differs from the one design_lineages.csv records for {lin} "
                                f"({', '.join(diff)})")
        problems += _count_file_problems(ds, cur)
        try:
            problems += _full_identity_problems(ds, cur)
        except UNREADABLE as e:
            problems.append(f"{ds}: the extract or marginals meta is unreadable ({type(e).__name__})")
    return problems, idents


def screen_thresholds() -> dict:
    """The thresholds of the gene copy: the smaller detection threshold of leadlag.evaluability_screen (the
    detection-0.05 sensitivity holds the primary screen) and its r2_t_min."""
    s = common.PRESPECIFIED["leadlag"]["evaluability_screen"]
    return {"detection": min(s["detection_primary"], s["detection_sensitivity"]), "r2_t_min": s["r2_t_min"]}


def screened(gene_temporal: pd.DataFrame) -> np.ndarray:
    """bool per row of gene_temporal.parquet: the E gene passes the screen of ``screen_thresholds`` (detection from
    the integer n_nonzero and n_cells, compared exactly as ``pseudotime._at_least``; R2_t >= r2_t_min, NaN fails).
    One-gene quantities only."""
    from ..leadlag import pseudotime as ptime
    th = screen_thresholds()
    nz = gene_temporal["n_nonzero"].to_numpy(np.int64)
    nc = gene_temporal["n_cells"].to_numpy(np.int64)
    r2 = gene_temporal["r2_t"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        return (nc > 0) & ptime._at_least(nz, nc, th["detection"]) & (r2 >= th["r2_t_min"])


def env_force_busy() -> bool:
    return os.environ.get("SAGMB_FORCE_BUSY", "") == "1"


def env_wait_busy() -> float:
    try:
        return max(float(os.environ.get("SAGMB_WAIT_BUSY", "") or 0.0), 0.0)
    except ValueError:
        return 0.0


def wait_for_machine(force_busy: bool = False, wait_min: float = 0.0, poll: float = POLL_SECONDS,
                     log: Callable[[str], None] = _say) -> dict | None:
    """Return the status once ``common.machine_status`` is ok, polling every ``poll`` s for at most ``wait_min``
    minutes; raise ``MachineBusy`` after that.  ``force_busy`` skips the check (returns None)."""
    if force_busy:
        return None
    n_wait = int(math.ceil(60.0 * max(float(wait_min), 0.0) / poll)) if poll > 0 else 0
    for k in range(n_wait + 1):
        st = common.machine_status()
        if st["ok"]:
            return st
        busy = (f"machine busy (load1 {st['load1']:.1f} > {st['max_load']:g} or free {st['free_gb']:.1f} GiB < "
                f"{st['min_free_gb']:g})")
        if k == n_wait:
            raise MachineBusy(f"{busy} after waiting {wait_min:g} min; rerun later, wait with --wait-busy MIN or "
                              "override with --force-busy")
        log(f"{busy}; waiting {poll:.0f} s ({k + 1}/{n_wait})")
        time.sleep(poll)
    return None


def f1_written() -> bool:
    """F1 is recorded in configs/sagmb/freeze.json (``common.read_freeze``; a corrupt file raises)."""
    return "F1" in common.read_freeze()


# ----------------------------------------------------------------------------
# Copies
# ----------------------------------------------------------------------------


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    common.ensure_dir(Path(path).parent)
    tmp = Path(str(path) + ".tmp")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def copy_cells(dataset: str) -> dict:
    """The per-cell copy of ``dataset``: the ``CELL_COPY_COLUMNS`` of its in_cap rows (only these columns are read
    here; observation_joinid is never copied)."""
    cells = extracted.read_cells(dataset, columns=list(CELL_COPY_COLUMNS))
    if list(cells.columns) != list(CELL_COPY_COLUMNS):
        raise CopyError(f"{dataset}: the extract cell table has columns {list(cells.columns)}")
    na = [c for c in CELL_COPY_COLUMNS if cells[c].isna().any()]
    if na:
        raise CopyError(f"{dataset}: missing values in {na} (an extract layer not yet streamed?)")
    cells = cells[cells["in_cap"].astype(bool).to_numpy()].reset_index(drop=True)
    _write_parquet(cells, cells_copy_path(dataset))
    return {"rows": int(len(cells))}


def _read_hashed(path: Path, columns: list[str]) -> tuple[pd.DataFrame, str]:
    """``columns`` of a parquet file and the SHA-256 of the bytes they were parsed from (one read: the hash a count
    copy records is that of the file it follows, even when the file is replaced while the copy is read)."""
    data = Path(path).read_bytes()
    return pd.read_parquet(io.BytesIO(data), columns=columns), hashlib.sha256(data).hexdigest()


def _lineage_rows(lineage: str) -> tuple[np.ndarray, str]:
    """The extract rows of a lineage's pseudotime cells.parquet and the SHA-256 of the bytes read."""
    from ..leadlag import pseudotime as ptime
    cells, sha = _read_hashed(ptime.lineage_dir(lineage) / "cells.parquet", ["row"])
    rows = cells["row"].to_numpy(np.int64)
    if rows.size == 0 or np.any(np.diff(rows) <= 0) or rows[0] < 0:
        raise CopyError(f"{lineage}: the rows of its pseudotime cells.parquet are not strictly increasing extract rows")
    return rows, sha


def _screened_genes(lineage: str) -> tuple[pd.DataFrame, str]:
    """The gene index of a lineage's count copy (its screened E genes with their extract columns, in column order)
    and the SHA-256 of the gene_temporal.parquet bytes read."""
    from ..leadlag import pseudotime as ptime
    gt, sha = _read_hashed(ptime.lineage_dir(lineage) / "gene_temporal.parquet",
                           ["ensembl_id", "n_nonzero", "n_cells", "r2_t"])
    ens = gt.loc[screened(gt), "ensembl_id"].astype(str)
    if ens.duplicated().any():
        raise CopyError(f"{lineage}: a gene occurs twice in gene_temporal.parquet")
    genes = extracted.read_genes(LINEAGES[lineage])[["col", "ensembl_id"]]
    if genes["ensembl_id"].duplicated().any():
        raise CopyError(f"{LINEAGES[lineage]}: an Ensembl id occurs twice in the extract genes.parquet")
    col = ens.map(genes.set_index("ensembl_id")["col"])
    if col.isna().any():
        raise CopyError(f"{lineage}: screened genes not in the extract: {list(ens[col.isna()][:5])}")
    gi = pd.DataFrame({"ensembl_id": ens.to_numpy(), "extract_col": col.to_numpy(np.int64)})
    return gi.sort_values("extract_col", kind="mergesort").reset_index(drop=True), sha


def _read_cells_by_genes(dataset: str, rows: np.ndarray, cols: np.ndarray, window: int = COPY_WINDOW) -> sp.csr_matrix:
    """decontX counts of the extract rows ``rows`` (sorted) at the columns ``cols`` (cells x genes), read in
    contiguous windows of the count file, as the pseudotime stage reads its lineage."""
    parts, i = [], 0
    while i < rows.size:
        lo = int(rows[i])
        j = int(np.searchsorted(rows, lo + window, side="left"))
        hi = int(rows[j - 1]) + 1
        block = extracted.read_counts(dataset, COUNT_LAYER, rows=np.arange(lo, hi), genes=cols)
        parts.append(block[rows[i:j] - lo])
        i = j
    return sp.vstack(parts, format="csr")


def copy_counts(lineage: str, ident: dict) -> dict:
    """The count copy of ``lineage``: the decontX counts of its screened E genes on its cells, one CSR row per gene.

    The bytes are copied (``extracted.read_counts`` of the selected rows and columns, transposed); the content hash
    of the written file must equal that of the selection.  ``ident`` is the verified extract identity; the hashes
    of the pseudotime files are those of the bytes the rows and genes were parsed from."""
    from . import extract
    ds = LINEAGES[lineage]
    rows, cells_sha = _lineage_rows(lineage)
    gi, gene_temporal_sha = _screened_genes(lineage)
    if gi.empty:
        raise CopyError(f"{lineage}: no gene passes the screen")
    X = _read_cells_by_genes(ds, rows, gi["extract_col"].to_numpy(np.int64))
    XT = sp.csr_matrix(X.T)
    XT.sort_indices()
    del X
    want = extract.csr_content_sha256({"indptr": XT.indptr, "indices": XT.indices, "data": XT.data}, shape=XT.shape)
    cp = count_copy_paths(lineage)
    _write_parquet(gi, cp["genes"])
    th = screen_thresholds()
    attrs = {"axes": COUNT_AXES, "dataset": ds, "lineage": lineage, "content_sha256": want,
             "genes_sha256": common.sha256_file(cp["genes"]), "cells_sha256": cells_sha,
             "gene_temporal_sha256": gene_temporal_sha,
             "source_selection_sha256": _text(ident.get("selection_sha256")),
             "source_counts_content_sha256": _text(ident.get("counts_decontx_content_sha256")),
             "screen_detection": float(th["detection"]), "screen_r2_t_min": float(th["r2_t_min"])}
    tmp = Path(str(cp["counts"]) + ".tmp")
    try:
        extracted.write_csr(tmp, XT, COUNT_LAYER, attrs)
        got = extract.content_sha256(tmp)
        if got != want:
            raise CopyError(f"{lineage}: the written count copy differs from the selection ({got[:12]} != {want[:12]})")
        os.replace(tmp, cp["counts"])
    finally:
        tmp.unlink(missing_ok=True)
    return {"dataset": ds, "n_genes": int(XT.shape[0]), "n_cells": int(XT.shape[1]), "content_sha256": want,
            "cells_sha256": attrs["cells_sha256"], "gene_temporal_sha256": attrs["gene_temporal_sha256"]}


def copy_targets() -> list[Path]:
    """Every file the copy step writes."""
    out = [cells_copy_path(ds) for ds in CELL_COPY_DATASETS]
    for lin in LINEAGES:
        out += list(count_copy_paths(lin).values())
    return out + [copies_root() / COPY_META]


def copy(force_busy: bool = False, wait_min: float = 0.0, log: Callable[[str], None] = _say) -> dict:
    """Write every copy under ``{OUT}/pinned`` from the canonical extracts (see the module docstring); returns the
    record written to copy_meta.json.  Refuses (nothing read or written) when an ``{OUT}`` row resolves off the
    internal disk (``out_problems``), and (nothing written) after F1 when a copy exists, when the pseudotime outputs
    do not give the design values of design_lineages.csv (``lineage_problems``) and when an extract differs from the
    recorded identities (``extract_check``); refuses without writing copy_meta.json (removed before the first copy)
    when the extract check after the copies finds a problem or another identity than the first."""
    from ..leadlag import pseudotime as ptime
    _refuse_out("refusing to copy")                     # OUT on the external drive: no copy is read or written there
    if f1_written() and any(p.exists() for p in copy_targets()):
        raise FrozenPins("F1 is written: the pinned copies are not overwritten (a change needs a dated row)")
    miss = [_display(ptime.lineage_dir(lin) / f) for lin in LINEAGES for f in ("cells.parquet", "gene_temporal.parquet")
            if not (ptime.lineage_dir(lin) / f).exists()]
    if miss:
        raise CopyError(f"refusing to copy: pseudotime outputs missing {miss}")
    bad = lineage_problems()                            # internal disk only
    if bad:
        raise CopyError("refusing to copy: " + "; ".join(bad) + " (the count copies follow the pseudotime outputs of "
                        "the S1 reference run)")
    wait_for_machine(force_busy, wait_min, log=log)     # before the first read of the external drive
    bad, idents = extract_check()
    if bad:
        raise CopyError("refusing to copy: " + "; ".join(bad) + " (the copies must come from the extract of the S1 "
                        "reference run)")
    common.check_free_space(common.ensure_dir(copies_root()), MIN_FREE_GB)
    # the record of an earlier run would vouch for the copies this run replaces: as the marginals stage removes its
    # meta, a refused or interrupted run leaves none, and write refuses its copies (copy_meta.json: missing)
    (copies_root() / COPY_META).unlink(missing_ok=True)
    rec = {"cells": {}, "counts": {}}
    for ds in CELL_COPY_DATASETS:
        wait_for_machine(force_busy, wait_min, log=log)
        rec["cells"][ds] = copy_cells(ds)
        log(f"{ds}: {rec['cells'][ds]['rows']} in_cap cells -> {_display(cells_copy_path(ds))}")
    for lin, ds in LINEAGES.items():
        wait_for_machine(force_busy, wait_min, log=log)
        rec["counts"][lin] = copy_counts(lin, idents[ds])
        log(f"{lin}: {rec['counts'][lin]['n_genes']} screened genes x {rec['counts'][lin]['n_cells']} cells -> "
            f"{_display(count_copy_paths(lin)['counts'])}")
    # the extract may not change while the copies are read: checked again, it must give the same identities
    id_keys = ("dataset", "canonical", *ptime.EXTRACT_ID_KEYS, "identity_sha256")
    bad, again = extract_check()
    for ds in sorted(idents):
        diff = [k for k in id_keys if _text(again.get(ds, {}).get(k)) != _text(idents[ds].get(k))]
        if diff:
            bad.append(f"{ds}: {', '.join(diff)} changed")
    if bad:
        raise CopyError("the extract or its records changed while the copies were read: " + "; ".join(bad)
                        + " (no copy_meta.json written; rerun copy)")
    meta = {"created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "code_state": common.stage_code_state(),
            "extract_identity": {ds: {k: idents[ds].get(k) for k in id_keys} for ds in sorted(idents)},
            "screen": screen_thresholds() | {"key": "leadlag.evaluability_screen"},
            "cells": rec["cells"], "counts": rec["counts"],
            "note": "bytes copied from the extract (counts stored one row per gene); no statistic computed"}
    common.write_json(meta, copies_root() / COPY_META)
    bad = copy_problems(require_all=True)
    if bad:
        raise CopyError("the copies fail the allowlist: " + "; ".join(bad))
    return meta


# ----------------------------------------------------------------------------
# Allowlist of the copies
# ----------------------------------------------------------------------------


def _cells_copy_problems(rel: str, p: Path) -> list[str]:
    schema = pq.read_schema(p)
    if tuple(schema.names) != CELL_COPY_COLUMNS:
        return [f"{rel}: columns {schema.names} are not the design columns {list(CELL_COPY_COLUMNS)}"]
    out = []
    for c in CELL_COPY_INT:
        if not pa.types.is_integer(schema.field(c).type):
            out.append(f"{rel}: column {c} is {schema.field(c).type}, not an integer")
    for c in CELL_COPY_BOOL:
        if not pa.types.is_boolean(schema.field(c).type):
            out.append(f"{rel}: column {c} is {schema.field(c).type}, not boolean")
    if out:
        return out
    df = pd.read_parquet(p, columns=["row", "in_cap"])
    if not df["in_cap"].all():
        out.append(f"{rel}: rows outside the analysis subsample (in_cap False)")
    if np.any(np.diff(df["row"].to_numpy(np.int64)) <= 0):
        out.append(f"{rel}: rows are not strictly increasing")
    return out


def _count_copy_problems(lineage: str) -> list[str]:
    from ..leadlag import pseudotime as ptime
    cp = count_copy_paths(lineage)
    rel = f"{lineage}/{COUNT_COPY}"
    out = []
    with h5py.File(cp["counts"], "r") as h:
        members = sorted(h.keys())
        if members != ["data", "indices", "indptr"] or not all(isinstance(h[k], h5py.Dataset) for k in members):
            out.append(f"{rel}: members {members} are not the CSR datasets indptr, indices, data")
        for k in members:
            if isinstance(h[k], h5py.Dataset) and (h[k].ndim != 1 or len(h[k].attrs)):
                out.append(f"{rel}:{k}: not a plain one-dimensional dataset")
        attrs = {k: h.attrs[k] for k in h.attrs}
    extra = sorted(set(attrs) - set(COUNT_ATTRS))
    miss = sorted(set(COUNT_ATTRS) - set(attrs))
    if extra or miss:
        out.append(f"{rel}: attributes not on the allowlist {extra}, missing {miss}")
        return out
    shape = tuple(int(x) for x in np.asarray(attrs["shape"]).ravel())
    out += [f"{rel}: attribute {k} is not a scalar" for k in COUNT_ATTRS if k != "shape" and np.ndim(attrs[k]) > 0]
    want = {"layer": COUNT_LAYER, "axes": COUNT_AXES, "lineage": lineage, "dataset": LINEAGES[lineage]}
    out += [f"{rel}: {k} = {_text(attrs[k])!r}, expected {v!r}" for k, v in want.items() if _text(attrs[k]) != v]
    if not bool(attrs["complete"]):
        out.append(f"{rel}: incomplete")
    if len(shape) != 2:
        out.append(f"{rel}: shape {shape} is not two-dimensional")
        return out
    grel = f"{lineage}/{GENE_INDEX}"
    if not cp["genes"].exists():
        return out + [f"{grel}: missing (the gene axis of {rel})"]
    try:
        gschema = pq.read_schema(cp["genes"])
        gi = pd.read_parquet(cp["genes"]) if tuple(gschema.names) == GENE_INDEX_COLUMNS else None
    except UNREADABLE as e:
        return out + [_unreadable(grel, e)]
    if gi is None:
        return out + [f"{grel}: columns {gschema.names} != {list(GENE_INDEX_COLUMNS)}"]
    if len(gi) != shape[0]:
        out.append(f"{rel}: {shape[0]} gene rows, gene index {len(gi)}")
    if gi["ensembl_id"].duplicated().any():
        out.append(f"{grel}: a gene occurs twice")
    if np.any(np.diff(gi["extract_col"].to_numpy(np.int64)) <= 0):
        out.append(f"{grel}: extract columns are not strictly increasing")
    if _text(attrs["genes_sha256"]) != common.sha256_file(cp["genes"]):
        out.append(f"{rel}: genes_sha256 is not the SHA-256 of {grel}")
    pdir = ptime.lineage_dir(lineage)
    cells_p, gt_p = pdir / "cells.parquet", pdir / "gene_temporal.parquet"
    if cells_p.exists():           # the pseudotime files are parsed only when they are the ones the copy followed
        if _text(attrs["cells_sha256"]) != common.sha256_file(cells_p):
            out.append(f"{rel}: made from another {_display(cells_p)} (cells_sha256)")
        elif shape[1] != (n_cells := pq.ParquetFile(cells_p).metadata.num_rows):
            out.append(f"{rel}: {shape[1]} cell columns, {_display(cells_p)} {n_cells} rows")
    if gt_p.exists():
        if _text(attrs["gene_temporal_sha256"]) != common.sha256_file(gt_p):
            out.append(f"{rel}: made from another {_display(gt_p)} (gene_temporal_sha256)")
        else:
            gt = pd.read_parquet(gt_p, columns=["ensembl_id", "n_nonzero", "n_cells", "r2_t"])
            if set(gt.loc[screened(gt), "ensembl_id"].astype(str)) != set(gi["ensembl_id"].astype(str)):
                out.append(f"{grel}: not the screened E genes of {_display(gt_p)}")
    th = screen_thresholds()
    if (float(attrs["screen_detection"]), float(attrs["screen_r2_t_min"])) != (float(th["detection"]),
                                                                                float(th["r2_t_min"])):
        out.append(f"{rel}: screened with other thresholds than leadlag.evaluability_screen")
    return out


def copy_problems(require_all: bool = False) -> list[str]:
    """Violations of the copies' allowlist under ``{OUT}/pinned`` (empty list: none): a file that is not one of the
    copies (file-system debris aside), a per-cell copy with other than the design columns ``CELL_COPY_COLUMNS`` (no
    observation_joinid) or with rows outside in_cap, a count copy with other members or attributes than the CSR
    datasets and ``COUNT_ATTRS``, with more than one gene axis, or inconsistent with its gene index and with the
    pinned pseudotime cells.parquet and gene_temporal.parquet, a copy_meta.json with other keys, and a copy that
    cannot be read.  ``require_all``: a missing copy is a violation too."""
    from ..stages import is_junk
    root = copies_root()
    want = {f"{ds}/{CELL_COPY}": ("cells", ds) for ds in CELL_COPY_DATASETS}
    for lin in LINEAGES:
        want[f"{lin}/{COUNT_COPY}"] = ("counts", lin)
        want[f"{lin}/{GENE_INDEX}"] = ("genes", lin)
    want[COPY_META] = ("meta", None)
    out = []
    if root.exists():
        out += [f"{p.relative_to(root).as_posix()}: not a permitted copy" for p in sorted(root.rglob("*"))
                if p.is_file() and not is_junk(p.name) and p.relative_to(root).as_posix() not in want]
    for rel, (kind, name) in want.items():
        p = root / rel
        if not p.exists():
            if require_all:
                out.append(f"{rel}: missing")
            continue
        try:
            if kind == "cells":
                out += _cells_copy_problems(rel, p)
            elif kind == "counts":
                out += _count_copy_problems(name)
            elif kind == "meta":
                out += _copy_meta_problems(rel, p)
        except UNREADABLE as e:
            out.append(_unreadable(rel, e))
    return out


def _copy_meta_problems(rel: str, p: Path) -> list[str]:
    try:
        meta = json.loads(p.read_text())
    except ValueError as e:
        return [f"{rel}: not JSON ({e})"]
    extra = sorted(set(meta) - set(COPY_META_KEYS)) if isinstance(meta, dict) else ["<not an object>"]
    return [f"{rel}: keys not on the allowlist {extra}"] if extra else []


def _copied_identities() -> dict:
    """{dataset: identity_sha256} of copy_meta.json: the extract each dataset's copies were read from ({} when the
    record is missing or unreadable; ``copy_problems`` reports that)."""
    try:
        rec = json.loads((copies_root() / COPY_META).read_text())
    except UNREADABLE:
        return {}
    ids = rec.get("extract_identity") if isinstance(rec, dict) else None
    return {ds: _text(v.get("identity_sha256")) for ds, v in ids.items() if isinstance(v, dict)} \
        if isinstance(ids, dict) else {}


# ----------------------------------------------------------------------------
# Write and check
# ----------------------------------------------------------------------------


def _count_identity_problems(pins: dict) -> list[str]:
    """A count copy whose identity is not its own ``content_sha256`` attribute."""
    out = []
    for key, sha in pins.items():
        if is_count_copy(key):
            try:
                with h5py.File(resolve(key), "r") as h:
                    rec = _text(h.attrs.get("content_sha256"))
            except UNREADABLE as e:
                out.append(_unreadable(key, e))
                continue
            if rec != sha:
                out.append(f"{key}: content {sha[:12]} != its content_sha256 attribute {rec[:12]}")
    return out


def _read_record(p: Path) -> dict:
    rec = json.loads(Path(p).read_text())
    if not isinstance(rec, dict):
        raise ValueError(f"{_display(p)} is not a JSON object")
    return rec


def provenance_problems(pins: dict, expect_run: str | None = None) -> list[str]:
    """Why the pinned stage outputs may not be those of a finished stage run of the reference outputs (empty list:
    they may).

    A marginals output must have the bytes that the ``outputs_sha256`` of its dataset's ``marginals_meta.json``
    records (the meta is removed when a run starts and written last), and the copies of the dataset must have been
    read from the extract that the meta's ``extract_identity`` names (``identity_sha256`` of copy_meta.json); a
    pseudotime lineage must have its ``diagnostics.json`` (written last) and give the design values of the committed
    design_lineages.csv (``lineage_problems``, always).  With ``expect_run``, the ``code_state.run_id`` of each
    marginals meta and of each lineage's ``run_info.json`` must be that ``reproduce_all`` run.  ``pins``: {listed
    path: sha256}."""
    from ..leadlag import pseudotime as ptime
    from . import marginals
    out = []
    copied = _copied_identities()
    for ds in sorted(set(MARGINALS_KEYS) | set(IDENTITY_DATASETS)):
        mp = marginals.paths(ds)["meta"]
        if not mp.exists():
            out.append(f"{_display(mp)} missing (an unfinished marginals run?)")
            continue
        try:
            meta = _read_record(mp)
        except UNREADABLE as e:
            out.append(_unreadable(_display(mp), e))
            continue
        rec = meta.get("outputs_sha256") or {}
        for f in MARGINALS_KEYS.get(ds, {}):
            key = f"{{OUT}}/marginals/{ds}/{f}"
            if key in pins and rec.get(f) != pins[key]:
                out.append(f"{key}: bytes differ from the outputs_sha256 of {_display(mp)}")
        if ds in IDENTITY_DATASETS:
            want = _text((meta.get("extract_identity") or {}).get("sha256"))
            if not want or copied.get(ds) != want:
                out.append(f"{_display(copies_root() / COPY_META)}: the copies of {ds} were not read from the "
                           f"extract that {_display(mp)} records (identity_sha256)")
        rid = _text((meta.get("code_state") or {}).get("run_id"))
        if expect_run is not None and rid != expect_run:
            out.append(f"{_display(mp)}: written by run {rid!r}, not {expect_run!r}")
    for lin in LINEAGES:
        d = ptime.lineage_dir(lin)
        if not (d / ptime.DIAGNOSTICS).exists():
            out.append(f"{_display(d / ptime.DIAGNOSTICS)} missing (an unfinished pseudotime run?)")
        if expect_run is not None:
            ri = d / ptime.RUN_INFO
            try:
                rid = _text((_read_record(ri).get("code_state") or {}).get("run_id")) if ri.exists() else ""
            except UNREADABLE as e:
                out.append(_unreadable(_display(ri), e))
                continue
            if rid != expect_run:
                out.append(f"{_display(ri)}: written by run {rid!r}, not {expect_run!r}")
    return out + lineage_problems()


def _write_bytes(data: bytes, path: Path) -> None:
    common.ensure_dir(Path(path).parent)
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write(expect_run: str | None = None) -> pd.DataFrame:
    """Hash every required input and write sim_design_inputs.csv (canonical bytes); returns the table.

    Refuses (nothing read or written) when an ``{OUT}`` row resolves off the internal disk (``out_problems``), and
    (nothing written) after F1 when the table exists, when a copy fails the allowlist, a required file is missing or
    unreadable, or ``provenance_problems`` / ``_count_identity_problems`` find a problem."""
    _refuse_out("refusing to pin")
    p = table_path()
    if p.exists() and f1_written():
        raise FrozenPins(f"F1 is written: {_display(p)} is not overwritten (a change needs a dated row)")
    bad = copy_problems(require_all=True)
    if bad:
        raise PinError("the copies fail the allowlist: " + "; ".join(bad))
    rows, missing, unreadable = [], [], []
    for r in REQUIRED:
        f = resolve(r.path)
        if not f.exists():
            missing.append(r.path)
            continue
        try:
            rows.append({"path": r.path, "sha256": identity(r.path, f), "rows": count_rows(r.path, f)})
        except UNREADABLE as e:
            unreadable.append(_unreadable(r.path, e))
    if missing:
        raise FileNotFoundError(f"required inputs missing: {missing}")
    pins = {r["path"]: r["sha256"] for r in rows}
    bad = unreadable + _count_identity_problems(pins) + provenance_problems(pins, expect_run)
    if bad:
        raise PinError("refusing to pin: " + "; ".join(bad))
    df = pd.DataFrame(rows, columns=list(COLUMNS))
    _write_bytes(canonical_bytes(df), p)
    return df


def check() -> list[str]:
    """Every difference between the committed table and the files (empty list: none): non-canonical bytes, a
    required path not listed or a listed path not required, a path refused by ``resolve``, a missing or unreadable
    file, another identity or row count, a count copy whose identity is not its content_sha256 attribute, and the
    allowlist violations of the copies (not read when an ``{OUT}`` row is refused: every refused row is listed
    instead, ``out_problems``).  A file that cannot be parsed is listed, never raised."""
    p = table_path()
    try:
        tab = read_table(p)
        raw = p.read_bytes()
    except (FileNotFoundError, PinError) as e:
        return [str(e)]
    except UNREADABLE as e:
        return [_unreadable(TABLE_NAME, e)]
    out = []
    if canonical_bytes(tab) != raw:
        out.append(f"{TABLE_NAME}: not in canonical form (sorted by path, LF line ends, columns {list(COLUMNS)})")
    listed = list(tab["path"])
    out += [f"{x}: listed {listed.count(x)} times" for x in sorted(set(listed)) if listed.count(x) > 1]
    req = [r.path for r in REQUIRED]
    out += [f"{x}: required but not listed" for x in req if x not in listed]
    out += [f"{x}: listed but not a required input" for x in sorted(set(listed) - set(req))]
    pins = {}
    for _, r in tab.iterrows():
        key = r["path"]
        try:
            f = resolve(key)
        except PinError as e:
            out.append(str(e))
            continue
        if not f.exists():
            out.append(f"{key}: missing")
            continue
        try:
            got = identity(key, f)
        except UNREADABLE as e:
            out.append(_unreadable(key, e))
            continue
        if got != r["sha256"]:
            out.append(f"{key}: sha256 {got[:12]} != listed {r['sha256'][:12]}")
        else:
            pins[key] = got
        try:
            n = count_rows(key, f)            # a changed file is still counted, when it can be parsed
        except UNREADABLE as e:
            out.append(_unreadable(key, e))
            continue
        if str(n) != r["rows"]:
            out.append(f"{key}: {n} rows != listed {r['rows']}")
    refused = out_problems()            # the listed rows' refusals are in out already; the unlisted ones are added
    copies = [b for b in refused if b not in out] if refused else copy_problems()
    return out + _count_identity_problems(pins) + copies


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def _limit_threads() -> None:
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(int(common.PRESPECIFIED["shared"]["threads_per_process"]))
    except ImportError:
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sagmb.data.pinning", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("copy", help="write the internal-disk copies from the canonical extracts (external drive)")
    c.add_argument("--force-busy", action="store_true", help="skip the machine-load guard (also SAGMB_FORCE_BUSY=1)")
    c.add_argument("--wait-busy", type=float, default=None, metavar="MIN",
                   help="minutes to wait for the machine-load guard before exiting 75 (default SAGMB_WAIT_BUSY or 0)")
    w = sub.add_parser("write", help=f"hash every required input and write data/sagmb/tables/{TABLE_NAME}")
    w.add_argument("--expect-run", default=None, metavar="RUN_ID",
                   help="refuse unless the marginals and pseudotime outputs were written by this reproduce_all run")
    sub.add_parser("check", help=f"recompute every row of {TABLE_NAME} and list the differences")
    a = ap.parse_args(argv)
    _limit_threads()
    try:
        if a.cmd == "copy":
            meta = copy(force_busy=a.force_busy or env_force_busy(),
                        wait_min=a.wait_busy if a.wait_busy is not None else env_wait_busy())
            _say(f"copies written: {len(meta['cells'])} cell tables, {len(meta['counts'])} count copies "
                 f"({_display(copies_root())})")
            return 0
        if a.cmd == "write":
            df = write(expect_run=a.expect_run)
            _say(f"wrote {_display(table_path())}: {len(df)} rows, sha256 {common.sha256_file(table_path())}")
            return 0
        bad = check()
        for b in bad:
            print(b)
        print(f"{TABLE_NAME} OK" if not bad else f"{TABLE_NAME}: {len(bad)} differences", flush=True)
        return 1 if bad else 0
    except MachineBusy as e:
        print(f"[pinning] {e}", file=sys.stderr)
        return BUSY_EXIT
    except (PinError, CopyError, FrozenPins, FileNotFoundError, common.FreezeError) as e:
        print(f"[pinning] refused: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
