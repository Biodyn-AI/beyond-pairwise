"""Pseudotime of the lead-lag lineages (stage S1; outcome-blind: ordering genes only).

Implements PRESPECIFIED ``leadlag`` (lineages, lineage_cells, lineage_tissue_rule, gene_split, dpt, half_samples,
donor_rule, placebo_orderings, plasmode_ordering, gap_flag, ordering_library, temporal_r2, evaluability_screen,
half_state_min; the keys of ``PSEUDOTIME_KEYS``); design annex ``design-leadlag.md`` sections 3 and 4, with the
root rule, the ordering libraries and the placebo halves decided at gate G1.  For each lineage:

1. **cells**: 10x 3' v3 QC cells of the lineage states (``sagmb.data.states.state_of``) in the block_cap subsample
   of the lineage's extract (``sagmb.data.extracted``), restricted to the tissues in which every state has >= 50
   cells (pooled over donors).  The all-tissues cell set is a second ordering, flagged ``sensitivity``.  The
   extract's ``lineage_state`` flag must agree with the state rule (else the run stops);
2. **expression**: x = log1p_cp10k(decontX counts, lib_decontx_nondom) for the gene split, R2_t and every
   evaluation gene; the ordering expression has its own library (step 4);
3. **gene split**: expressed = detected in >= 1% of the lineage cells (integer nonzero counts); every gene of a
   pair set evaluated in C2 (CollecTRI, DoRothEA A/B, TRRUST, the sp29 literature subset) and every Lambert TF
   (``genes.is_tf``) is forced into the evaluation set E; the other expressed genes are split at random within
   deciles of mean log-expression into O (1/2), O2 (1/4) and E_extra (1/4).  O and O2 hold no TF, so no edge of
   C2 or C3 enters any computation of this stage.  Only the classes of shared.universe_excluded_classes (mt, rp,
   hb) are kept out of the split, so O and O2 could hold expressed non-forced genes of the ig class (on the data
   none: the 3 ig-class genes of the extracts are reference-forced);
4. **DPT** on O (PRESPECIFIED leadlag.ordering_library): x_O = log1p(1e4 Y_O / lib_O) with lib_O the per-cell sum
   of the counts of the O genes of shared.library_genes (gene_class empty, ``ordering_library``): an O gene of a
   class of shared.dominant_gene_regex (ig) stays a column of x_O but adds nothing to lib_O, which is therefore a
   partial sum of lib_decontx_nondom (checked); cells with lib_O <= 0 are excluded and counted (their x_O row is
   zero); seurat HVGs (top 2,000 within O), PCA 30,
   exact kNN 15, diffusion map 10, DPT without branchings; the root (leadlag.dpt.root, rule A5) is chosen after
   the diffusion map: DC1 = the component with the largest eigenvalue below 0.9994, oriented towards the terminal
   state; extreme set = the 10% root-state cells with the smallest oriented DC1; root = its medoid in the weighted
   DPT space (``choose_root``); non-finite DPT excluded and counted; quantile time u = (midrank(t) - 1/2) / n;
5. **temporal R2_t** of every E gene, one gene at a time, on the full-data u: local-linear Gaussian smoother
   (h = 0.05, 400 bins of u) with donor fixed effects by backfitting (10 iterations); the E2 evaluability screen
   (detection >= 10%, R2_t >= 0.01) is counted per gene;
6. **plasmode ordering**: the same protocol on O2, with x_O2 = log1p(1e4 Y_O2 / lib_O2) and lib_O2 the sum over the
   O2 genes of shared.library_genes (as lib_O).  O has more than 2,000
   genes and O2 fewer, so the plasmode's HVG step keeps every O2 gene (``hvg_all_of_O2``; a protocol asymmetry the
   methods state);
7. **placebo orderings**: 20 random projections of the O-gene PCs (u of PCs v_j), the library-size rank (u of
   lib_decontx_nondom) and 20 two-group orderings (root-state cells first, the other lineage cells after, each
   group in seeded random order; ``two_group_orderings``);
8. **sensitivity orderings** (full-data DPT only): all tissues (with lib_O of those cells), the ordering library
   without the E genes (lib_nonE = lib_decontx_nondom minus the counts of the non-dominant E genes) and the shared
   library lib_decontx_nondom;
9. **half-samples**: balanced donor halves in complementary pairs (S = 200, or all distinct halves), each
   re-running HVG, PCA, kNN, diffusion map and DPT with the half's own A5 root, jittered uniformly among the 10% of
   its extreme set nearest its medoid; when the donor rule fails (< 8 donors with >= 20 cells in each tertile of u)
   the lineage is flagged for the M7c fallback and cell halves are added.  In every half the placebos are formed
   again: projection j = u of X_h W_h W_h^T g_j with the fixed full-data gene direction g_j = W v_j (B4,
   ``projection_placebo``; W, the full-data loadings, is recomputed in each run and never stored), the
   library-size rank over the half's cells and the two-group orderings redrawn within the half.  A half takes
   the rows of the full-data x_O and lib_O > 0 flags of its cells (lib_O is a per-cell sum, the same in every
   half; computed in the run, never read back from the stored lib_O column).  Every half
   records its cells per state (flagged when a state has < 20 cells), its Kish effective number of donors, its
   root diagnostics and the Spearman of its orderings with the full-data ones;
10. **diagnostics**: cells, donors (Kish effective number), tissues, states, root diagnostics (DC1 AUC of terminal
    against root-state cells, flagged below 0.75; rank of the root; connected components), gap statistic,
    Cramer's V of donor (and tissue) x u decile, donor coverage, ordering libraries, half-sample stability, state
    composition along u.

Outcome blindness (plan section 4): the only multi-gene computations (HVG, PCA, kNN, diffusion map, the per-cell
ordering library) see the columns of O (O2 for the plasmode).  No gene of a reference pair and no TF is ever in O
or O2; R2_t, detection and mean are one-gene quantities; nothing involving two evaluation genes is computed or
written, and no PCA spectrum or loading is written (only the diffusion eigenvalues); ``two_gene_violations`` checks
the outputs of every run against a per-file allowlist of columns (``OUTPUT_COLUMNS``).

Outputs under ``<out>/<lineage>/`` (``<out>`` = ``--out``, default ``common.OUT/pseudotime``): ``cells.parquet``
(row, observation_joinid, donor, tissue, state, lib_decontx_nondom, lib_O, dpt, u, finite, is_root, root_state),
``cells_all_tissues.parquet`` (sensitivity, when a tissue is dropped), ``sensitivity_lib_nonE.parquet`` (row,
lib_nonE, dpt, u), ``sensitivity_shared_lib.parquet`` (row, dpt, u), ``gene_split.csv`` (with the integer
n_nonzero and n_cells), ``gene_split_unmapped.csv``, ``gene_temporal.parquet`` (one row per E gene: ensembl_id,
symbol, set, is_tf, n_nonzero, n_cells, detect_frac, mean_log, r2_t, r2_t_unadjusted), ``hvg.txt``,
``hvg_plasmode.txt``, ``plasmode.parquet`` (row, lib_O2, dpt, u), ``placebo.parquet`` (row, u_proj00..19,
u_libsize), ``placebo_two_group.parquet`` (row, u_two_group00..19), ``halves/`` (design.json and per half
``<kind>_h<id>.parquet``, ``<kind>_h<id>_placebo.parquet`` (row, u_proj00..19, u_libsize, u_two_group00..19;
float32) and a .json record, ``placebo_ref.json`` (SHA-256 of the full-data placebo the halves were made with);
resumable), ``halves.parquet`` (kind, half_id, pair_id, row, dpt, u),
``halves_summary.csv``, ``donors.csv``, ``state_by_decile.csv``, ``tissue_by_decile.csv``,
``tissue_state_counts.csv``, ``diagnostics.json`` (no run-specific values) and ``run_info.json`` (timings;
``code_state`` = ``common.stage_code_state()``, the code the stage ran: inside a ``reproduce_all`` run the driver's
git_head, dirty_code, code_sha256 and run_id; ``git_state`` = ``common.git_state()``, the state of the whole working
tree, the pipeline's own records included, so it reports a dirty tree inside every driver run whatever the code;
both taken once before any computation, by ``main`` for every lineage of the process (``code_records``), so that a
later edit of the working tree is never recorded as the code a lineage ran; neither enters an identity or
staleness hash or a byte-stable output); one row per lineage in
``common.TABLES/design_lineages.csv`` (design quantities, the extract identity and the hashes of the PRESPECIFIED
keys read; no run times).

    PYTHONPATH=src python -m sagmb.leadlag.pseudotime all                     # every lineage, then the table
    PYTHONPATH=src python -m sagmb.leadlag.pseudotime all --restart-halves    # the same; stale stored halves recomputed
    PYTHONPATH=src python -m sagmb.leadlag.pseudotime B_plasma                # one lineage (also mono_macro, AT2_AT1)
    PYTHONPATH=src python -m sagmb.leadlag.pseudotime tables                  # design_lineages.csv from stored outputs
    PYTHONPATH=src python -m sagmb.leadlag.pseudotime B_plasma --halves 4 --force-busy \
        --extract-dir <OUT_EXT>/extract/immune_subset_20000 --out <scratch>/pseudotime --tables-dir <scratch>/tables

Staleness (``prespecified_hashes``): the stored diagnostics and halves carry the hashes of the PRESPECIFIED keys
this stage reads (``PSEUDOTIME_KEYS`` of leadlag, ``SHARED_KEYS`` of shared), not of the whole sections, so a key
that this stage does not read (the C2 analysis keys of F1, the cond and sim keys) leaves the stored outputs
current.
Stored halves of other inputs, another protocol (module VERSION) or another full-data placebo (the recomputed
placebo's SHA-256 against ``halves/placebo_ref.json``) are refused (``StaleHalves``; the CLI exits 1 with the
reason) unless ``--restart-halves``, which discards them; halves of the same inputs are always resumed, with or
without the flag.  A refused run leaves ``placebo.parquet`` and the reference as they were, so repeating it is
refused again.  ``--no-halves`` refuses to summarise such halves in the same way (with ``--restart-halves`` it
discards them) and rewrites ``halves.parquet`` and ``halves_summary.csv`` from the halves it summarises, removing
both when there are none, so assembled halves never outlive the design they were made for.

Library rule (``library_rule_problems``): the stage reads lib_decontx_nondom and gene_class (which O and O2 genes
count towards lib_O and lib_O2) as the extract wrote them, under the library rule of its run
(``sagmb.data.extract.library_rule``: shared.library_genes, dominant_gene_regex, ...).  A run refuses an extract
whose ``layers.decontx.library_rule_sha256`` is not the current rule's hash or whose gene_class differs from the
class the current shared.dominant_gene_regex gives the gene's feature_name (``StaleExtract``, before anything is
written; the CLI checks every target lineage up front and exits 1), and ``build_design_table`` refuses such a
canonical extract for ``common.TABLES``: after a change of the rule the extract is rerun first (it recomputes its
libraries from the count files).

Smoke runs on another extract (the 20k subset, a fixture) must name ``--out`` and ``--tables-dir`` outside the
defaults: a run whose extract is not ``OUT_EXT/extract/<dataset>`` of the lineage (or whose meta names another
dataset) is refused otherwise, and ``build_design_table`` refuses to write a row into ``common.TABLES`` unless its
extract is the canonical one, unchanged since the run (selection, count content, cell and gene columns read), and
its PRESPECIFIED hashes and module version are current.

Machine-load guard (``common.machine_status``): checked before each lineage and before each half; while busy it
polls every 60 s for at most ``--wait-busy MIN`` minutes (default 0, or ``SAGMB_WAIT_BUSY``), then exits 75
(stored halves are kept; a rerun resumes).  ``--force-busy`` or ``SAGMB_FORCE_BUSY=1`` (set by ``reproduce_all
--force-busy``) skips it.

Cost (smoke run, 2 threads, before gate G1): B_plasma on the 20k subset (2,439 cells, 8 halves) takes 9.5 s and
1.8 GB peak RSS; R2_t takes about 2 s for 20k cells x 18k genes; one full-data DPT 3-4 s (numba JIT included), one
half < 0.1 s.  The G1 additions (one more sensitivity DPT, the placebos of every half) were not timed on real data.

Options: ``--no-halves``; ``--halves N`` (first N halves of the S-half design); ``--out DIR``; ``--tables-dir DIR``;
``--extract-dir DIR`` (the extract directory of one lineage's dataset); ``--force-busy``; ``--wait-busy MIN``;
``--restart-halves`` (discard stored halves that are refused); ``--threads N``.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import sys
import time
import warnings
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from .. import common
from ..data import extracted, states

VERSION = "3"                    # part of the half-sample fingerprint; bump when a half's output changes meaning
LINEAGES = tuple(common.PRESPECIFIED["leadlag"]["lineages"])
# PRESPECIFIED keys this stage reads (directly or through sagmb.data.states and the reference loaders); only these
# enter the staleness hashes of diagnostics.json, design_lineages.csv and the half fingerprint.  Keys that no S1
# stage reads (leadlag root_segment_sensitivity, confirmatory, placebo_reporting, control_pools,
# monotonicity_class, half_rise_position; every cond and sim key) are deliberately absent, as is the descriptive
# shared.state_definition (sagmb.data.states reads state_map and excluded_states).
PSEUDOTIME_KEYS = ("lineages", "lineage_cells", "lineage_tissue_rule", "lineage_tissue_sensitivity", "gene_split",
                   "dpt", "half_samples", "donor_rule", "placebo_orderings", "plasmode_ordering", "gap_flag",
                   "literature_subset", "temporal_r2", "evaluability_screen", "half_state_min", "ordering_library")
SHARED_KEYS = ("seed", "assay_primary", "extract_strata", "cell_qc", "block_cap", "counts_log_scale", "log_transform",
               "library_genes", "size_factor_excluded_genes", "excluded_states", "state_map", "dominant_gene_regex",
               "universe_excluded_classes", "tf_list", "gene_id_table", "reference_primary", "reference_sensitivities")
EXTRACT_ID_KEYS = ("selection_sha256", "counts_decontx_content_sha256", "cells_content_sha256", "genes_content_sha256")
CELL_ID_COLUMNS = ("row", "observation_joinid", "donor_id", "tissue_in_publication", "cell_type", "stratum", "in_cap",
                   "lineage_state", "lib_decontx_all", "lib_decontx_nondom", "ngenes_decontx")
GENE_ID_COLUMNS = ("col", "ensembl_id", "symbol", "feature_name", "gene_class", "is_tf")


def _text_value(text: str, pattern: str, key: str) -> str:
    """The first group of ``pattern`` in a PRESPECIFIED text; the module stops at import when the text no longer
    holds the value it implements."""
    m = re.search(pattern, str(text))
    if m is None:
        raise RuntimeError(f"PRESPECIFIED {key}: no match of {pattern!r}; the text and sagmb.leadlag.pseudotime "
                           "disagree")
    return m.group(1)


def _frac(text: str) -> Fraction:
    return Fraction(str(text))


_LL0 = common.PRESPECIFIED["leadlag"]
# values of the PRESPECIFIED texts, read from them (tests/sagmb/test_pseudotime.py checks them against the text too)
TISSUE_MIN_CELLS = int(_text_value(_LL0["lineage_tissue_rule"], r">= (\d+) cells", "leadlag.lineage_tissue_rule"))
EXPRESSED_MIN_FRAC = _frac(_text_value(_LL0["gene_split"]["expressed"], r">= (\d+(?:\.\d+)?)% of the lineage cells",
                                       "leadlag.gene_split.expressed")) / 100
FORCED_REFERENCES = ("CollecTRI", "DoRothEA A/B", "TRRUST", "literature subset")
FORCED_DOROTHEA_LEVELS = ("A", "B")
LITERATURE_FILE = ("sp29", "directionality_results.csv")
LITERATURE_SHA256 = _text_value(_LL0["literature_subset"], r"SHA-256 ([0-9a-f]{64})", "leadlag.literature_subset")
SPLIT_PATTERN = ("O", "O2", "O", "E_extra")      # 1/2, 1/4, 1/4 within each decile of a seeded permutation
SPLIT_SETS = ("O", "O2", "E_extra", "E_forced", "excluded_class", "not_expressed")
EVAL_SETS = ("E_forced", "E_extra")
_ROOT_TEXT = _LL0["dpt"]["root"]
DC_STATIONARY_EVAL = float(_text_value(_ROOT_TEXT, r"the largest eigenvalue below (0\.\d+)", "leadlag.dpt.root"))
EXTREME_FRAC = _frac(_text_value(_ROOT_TEXT, r"the ceil\((0\.\d+) n_root\) root-state cells", "leadlag.dpt.root"))
ROOT_AUC_FLAG = float(_text_value(_ROOT_TEXT, r"a run with AUC < (0\.\d+) is flagged", "leadlag.dpt.root"))
ROOT_JITTER_FRAC = _frac(_text_value(_LL0["half_samples"]["root_jitter"],
                                     r"ceil\((0\.\d+) x size of the half's extreme set\)",
                                     "leadlag.half_samples.root_jitter"))
GAP_THRESHOLD = float(_LL0["gap_flag"]["threshold"])
B4_IDENTITY_RTOL = 1e-3          # module literal: largest relative score error of the full-data B4 identity
GAP_CELL_FRAC = float(_LL0["gap_flag"]["window_cell_frac"])
N_DECILES = 10
N_PROJECTIONS = int(_LL0["placebo_orderings"]["random_projections"])
N_TWO_GROUP = int(_text_value(_LL0["placebo_orderings"]["two_group"], r"^(\d+) placebo orderings per lineage",
                              "leadlag.placebo_orderings.two_group"))
# temporal R2_t: PRESPECIFIED leadlag.temporal_r2
R2_BANDWIDTH = float(_text_value(_LL0["temporal_r2"], r"h = (0\.\d+)", "leadlag.temporal_r2"))
R2_BINS = int(_text_value(_LL0["temporal_r2"], r"on (\d+) equal bins of u", "leadlag.temporal_r2"))
R2_BACKFIT_ITERS = int(_text_value(_LL0["temporal_r2"], r"backfitting \((\d+) iterations", "leadlag.temporal_r2"))
SCREEN_DETECTION = _LL0["evaluability_screen"]["detection_primary"]
SCREEN_R2 = _LL0["evaluability_screen"]["r2_t_min"]
HALF_STATE_MIN = _LL0["half_state_min"]          # a half with fewer cells of a state is flagged
READ_WINDOW = 10_000             # rows of the extract read per contiguous request
POLL_SECONDS = 60.0
BUSY_EXIT = 75
STALE_EXIT = 1                   # CLI exit code when stored halves are refused (rerun with --restart-halves)
DIAGNOSTICS = "diagnostics.json"
RUN_INFO = "run_info.json"


def _split_shares_match() -> bool:
    """SPLIT_PATTERN gives the shares of PRESPECIFIED leadlag.gene_split.other_genes."""
    m = re.search(r"(\d+)/(\d+) ordering set O, (\d+)/(\d+) plasmode ordering set O2, (\d+)/(\d+) evaluation set",
                  _LL0["gene_split"]["other_genes"])
    if m is None:
        return False
    want = [Fraction(int(m.group(i)), int(m.group(i + 1))) for i in (1, 3, 5)]
    have = [Fraction(SPLIT_PATTERN.count(s), len(SPLIT_PATTERN)) for s in ("O", "O2", "E_extra")]
    return want == have


if not _split_shares_match():
    raise RuntimeError("PRESPECIFIED leadlag.gene_split.other_genes: shares differ from SPLIT_PATTERN")


def _ceil_frac(frac: Fraction, n: int) -> int:
    """ceil(frac * n), exact (no floating-point product)."""
    frac = Fraction(frac)
    return int(-((-frac.numerator * int(n)) // frac.denominator))


def _ll() -> dict:
    return common.PRESPECIFIED["leadlag"]


def _shared() -> dict:
    return common.PRESPECIFIED["shared"]


def prespecified_used() -> dict:
    """The PRESPECIFIED keys this stage reads, as {"<section>.<key>": value}, and their canonical hash (as
    ``sagmb.data.extract.prespecified_used``)."""
    used = {f"leadlag.{k}": _ll()[k] for k in PSEUDOTIME_KEYS}
    used.update({f"shared.{k}": _shared()[k] for k in SHARED_KEYS})
    return {"keys": used, "hash": hashlib.sha256(common.canonical_json(used).encode()).hexdigest()}


def prespecified_hashes() -> dict:
    """{"leadlag": SHA-256 of the canonical JSON of the PSEUDOTIME_KEYS of leadlag, "shared": the same for
    SHARED_KEYS}: the staleness hashes of diagnostics.json, design_lineages.csv and the half fingerprint."""
    return {sec: hashlib.sha256(common.canonical_json({k: common.PRESPECIFIED[sec][k] for k in keys}).encode())
            .hexdigest() for sec, keys in (("leadlag", PSEUDOTIME_KEYS), ("shared", SHARED_KEYS))}


def _log(msg: str) -> None:
    print(f"[pseudotime] {msg}", flush=True)


def primary_stratum() -> str:
    """Extract stratum of the primary assay (``3p``)."""
    sh = _shared()
    return next(k for k, v in sh["extract_strata"].items() if v == sh["assay_primary"])


def default_root() -> Path:
    return common.OUT / "pseudotime"


def lineage_dir(lineage: str, out: Path | None = None) -> Path:
    """Output directory of a lineage: ``<out>/<lineage>`` (``out`` defaults to ``common.OUT/pseudotime``)."""
    return Path(out if out is not None else default_root()) / lineage


def _same_path(a, b) -> bool:
    return Path(a).expanduser().resolve() == Path(b).expanduser().resolve()


def _display(p: Path) -> str:
    """``OUT_EXT/...``, ``OUT/...``, ``EXT/...`` or ``BW/...`` where possible, so that outputs are machine-neutral."""
    p = Path(p)
    for label, root in (("OUT_EXT", common.OUT_EXT), ("OUT", common.OUT), ("EXT", common.EXT), ("BW", common.BW)):
        try:
            return f"{label}/{p.relative_to(root)}"
        except ValueError:
            pass
    return str(p)


# ----------------------------------------------------------------------------
# Small statistics
# ----------------------------------------------------------------------------


def quantile_time(t) -> np.ndarray:
    """u = (midrank(t) - 1/2) / n over the finite values (n = their number); NaN elsewhere."""
    t = np.asarray(t, dtype=float)
    u = np.full(t.shape, np.nan)
    f = np.isfinite(t)
    if f.any():
        u[f] = (stats.rankdata(t[f], method="average") - 0.5) / f.sum()
    return u


def gap_statistic(t, frac: float = GAP_CELL_FRAC) -> float:
    """PRESPECIFIED leadlag.gap_flag.statistic: the largest interval between DPT order statistics whose open
    interior holds fewer than ``frac`` (window_cell_frac) of the n cells with finite DPT, over the DPT range.

    With m = ceil(frac * n) - 1 (the largest integer < frac * n, computed exactly), the gap is
    max_i (t_(i+m+1) - t_(i)): the open interval holds m cells.
    """
    t = np.sort(np.asarray(t, dtype=float)[np.isfinite(t)])
    n = t.size
    if n < 2 or t[-1] == t[0]:
        return float("nan")
    step = max(_ceil_frac(_frac(frac), n) - 1, 0) + 1
    if step >= n:
        return 1.0
    return float((t[step:] - t[:-step]).max() / (t[-1] - t[0]))


def cramers_v(a, b) -> float:
    """Cramer's V (no bias correction) of two label vectors; NaN when either has fewer than two levels."""
    tab = pd.crosstab(pd.Series(np.asarray(a)), pd.Series(np.asarray(b)))
    tab = tab.loc[tab.sum(axis=1) > 0, tab.sum(axis=0) > 0]
    k = min(tab.shape) - 1
    if k < 1:
        return float("nan")
    chi2 = stats.chi2_contingency(tab.to_numpy(), correction=False)[0]
    return float(np.sqrt(chi2 / (tab.to_numpy().sum() * k)))


def kish_n(labels) -> float:
    """Kish effective number of groups, (sum_g n_g)^2 / sum_g n_g^2, of a label vector; NaN when it is empty."""
    _, n = np.unique(np.asarray(labels).astype(str), return_counts=True)
    if n.size == 0:
        return float("nan")
    n = n.astype(float)
    return float(n.sum() ** 2 / (n ** 2).sum())


def _bins(u, k: int) -> np.ndarray:
    return np.minimum((np.asarray(u, dtype=float) * k).astype(int), k - 1)


def _spearman(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    return float(stats.spearmanr(a[m], b[m])[0])


def _nanq(v, q: float) -> float | None:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.quantile(v, q)) if v.size else None


def _distribution(v) -> dict:
    """Quantiles of a per-cell quantity (a library) over its finite values."""
    return {k: _nanq(v, q) for k, q in (("min", 0.0), ("q01", 0.01), ("q05", 0.05), ("q25", 0.25), ("median", 0.5),
                                        ("q75", 0.75), ("q95", 0.95), ("max", 1.0))}


def _at_least(n_nonzero, n_cells, frac) -> np.ndarray:
    """n_nonzero >= frac * n_cells in integers (frac as an exact fraction of its decimal text)."""
    f = _frac(frac)
    return np.asarray(n_nonzero, dtype=np.int64) * f.denominator >= f.numerator * np.asarray(n_cells, dtype=np.int64)


# ----------------------------------------------------------------------------
# Temporal R2 of one gene (evaluability screen and C2 matching variable)
# ----------------------------------------------------------------------------


def smoother_matrix(n_b, h: float = R2_BANDWIDTH) -> np.ndarray:
    """Local-linear Gaussian-kernel smoother on B equal bins of u: m(c_a) = sum_b L[a, b] * (sum of y in bin b).

    Cells sit at their bin centre c_b = (b + 1/2) / B; ``n_b`` are the bin counts.  Rows whose local design is
    singular are zero (only possible far from the data; an occupied bin with a singular row raises).
    """
    n_b = np.asarray(n_b, dtype=float)
    B = n_b.size
    c = (np.arange(B) + 0.5) / B
    diff = c[None, :] - c[:, None]                    # [evaluation bin a, data bin b] = c_b - c_a
    K = np.exp(-0.5 * (diff / h) ** 2)
    s0, s1, s2 = K @ n_b, (K * diff) @ n_b, (K * diff ** 2) @ n_b
    det = s0 * s2 - s1 ** 2
    ok = det > 1e-12 * np.maximum(s0 * s2, np.finfo(float).tiny)
    if np.any(~ok & (n_b > 0)):
        raise ValueError("singular local-linear design at an occupied bin")
    L = np.zeros((B, B))
    L[ok] = K[ok] * (s2[ok, None] - s1[ok, None] * diff[ok]) / det[ok, None]
    return L


def temporal_r2(x: sp.spmatrix, u, donor, cols=None, *, h: float = R2_BANDWIDTH, n_bins: int = R2_BINS,
                iters: int = R2_BACKFIT_ITERS, chunk: int = 5000) -> tuple[np.ndarray, np.ndarray, int]:
    """Cell-level temporal R2 of each gene (column) of ``x`` on the quantile time ``u``; one gene at a time.

    Over the cells with a finite u: m = local-linear smoother of y = x - alpha_d (``smoother_matrix``) and
    alpha_d = mean over donor d of (x - m), centred so that sum_d n_d alpha_d = 0, by backfitting from alpha = 0
    (``iters`` rounds of an m-step and an alpha-step, then a final m-step).  R2_t = 1 - sum (y - m(u))^2 /
    sum (y - mean y)^2; the unadjusted R2 uses alpha = 0.  Computed exactly from bin and donor sufficient
    statistics.  Returns (r2_t, r2_t_unadjusted, n_cells); NaN for a gene that is constant over the cells.
    """
    x = sp.csr_matrix(x)
    n, p = x.shape
    u = np.asarray(u, dtype=float)
    fin = np.isfinite(u)
    nf = int(fin.sum())
    sel = np.arange(p) if cols is None else np.asarray(cols, dtype=np.int64)
    if nf < 3:
        return np.full(sel.size, np.nan), np.full(sel.size, np.nan), nf
    dlev, dcode = np.unique(np.asarray(donor).astype(str)[fin], return_inverse=True)
    D = dlev.size
    bfull = np.full(n, -1, dtype=np.int64)
    dfull = np.full(n, -1, dtype=np.int64)
    bfull[fin] = _bins(u[fin], n_bins)
    dfull[fin] = dcode
    Ys, Sd, s2 = np.zeros((n_bins, p)), np.zeros((D, p)), np.zeros(p)
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        bb, dd = bfull[lo:hi], dfull[lo:hi]
        rows = np.flatnonzero(bb >= 0)
        if rows.size == 0:
            continue
        xc = x[lo:hi].astype(np.float64)
        one = np.ones(rows.size)
        Ys += (sp.csr_matrix((one, (bb[rows], rows)), shape=(n_bins, hi - lo)) @ xc).toarray()
        Sd += (sp.csr_matrix((one, (dd[rows], rows)), shape=(D, hi - lo)) @ xc).toarray()
        xc.data **= 2
        s2 += np.asarray(xc[rows].sum(axis=0)).ravel()
    Ys, Sd, s2 = Ys[:, sel], Sd[:, sel], s2[sel]
    b, dc = bfull[fin], dfull[fin]
    N = np.bincount(b, minlength=n_bins).astype(float)
    nd = np.bincount(dc, minlength=D).astype(float)
    C = np.zeros((n_bins, D))
    np.add.at(C, (b, dc), 1.0)
    L = smoother_matrix(N, h)
    sx = Ys.sum(axis=0)

    def r2(alpha: np.ndarray, M: np.ndarray, Yadj: np.ndarray) -> np.ndarray:
        sy2 = s2 - 2.0 * (alpha * Sd).sum(axis=0) + (nd[:, None] * alpha ** 2).sum(axis=0)
        sy = sx - nd @ alpha
        rss = sy2 - 2.0 * (M * Yadj).sum(axis=0) + (N[:, None] * M ** 2).sum(axis=0)
        tss = sy2 - sy ** 2 / nf
        out = np.full(tss.shape, np.nan)
        ok = tss > 1e-10 * np.maximum(sy2, 1e-300)
        out[ok] = 1.0 - rss[ok] / tss[ok]
        return out

    r2u = r2(np.zeros((D, sel.size)), L @ Ys, Ys)
    alpha = np.zeros((D, sel.size))
    for _ in range(int(iters)):
        M = L @ (Ys - C @ alpha)
        alpha = (Sd - C.T @ M) / nd[:, None]
        alpha -= (nd @ alpha) / nf
    Yadj = Ys - C @ alpha
    return r2(alpha, L @ Yadj, Yadj), r2u, nf


# ----------------------------------------------------------------------------
# Lineage cells
# ----------------------------------------------------------------------------


def lineage_flag_mismatches(cells: pd.DataFrame, dataset: str) -> list[str]:
    """Labels whose extract flag ``lineage_state`` disagrees with ``sagmb.data.states.state_of`` (the state rule of
    the extract and of this module must be the same; any label returned stops the run)."""
    lin_states = set(states.lineage_of_state(dataset))
    mine = states.cell_states(cells["cell_type"]).isin(lin_states).to_numpy()
    flag = cells["lineage_state"].astype(bool).to_numpy()
    return sorted(set(cells["cell_type"].astype(str).to_numpy()[mine != flag]))


def lineage_cells(cells: pd.DataFrame, lineage: str) -> tuple[pd.DataFrame, dict]:
    """The lineage cells of an extract (PRESPECIFIED leadlag.lineage_cells), all tissues, in row order.

    States come from ``sagmb.data.states``.  Cells of the extract are QC cells by construction; the cell_qc
    thresholds are re-checked and cells without a positive non-dominant library are excluded (both counted).
    """
    spec = _ll()["lineages"][lineage]
    qc = _shared()["cell_qc"]
    st = states.cell_states(cells["cell_type"])
    in_state = st.isin(spec["states"]).to_numpy()
    strat = (cells["stratum"].astype(str) == primary_stratum()).to_numpy()
    in_cap = cells["in_cap"].astype(bool).to_numpy()
    qc_ok = ((cells["lib_decontx_all"] >= qc["min_decontx_total"])
             & (cells["ngenes_decontx"] >= qc["min_detected_genes"])).to_numpy()
    lib_ok = (cells["lib_decontx_nondom"] > 0).to_numpy()
    sel = in_state & strat & in_cap
    keep = sel & qc_ok & lib_ok
    counts = {
        "n_state_cells_extract": int(in_state.sum()),
        "n_state_cells_by_stratum": {str(k): int(v) for k, v in
                                     cells.loc[in_state, "stratum"].astype(str).value_counts().sort_index().items()},
        "n_primary_stratum_in_cap": int(sel.sum()),
        "n_qc_fail": int((sel & ~qc_ok).sum()),
        "n_lib_nondom_nonpositive": int((sel & qc_ok & ~lib_ok).sum()),
    }
    df = pd.DataFrame({
        "row": cells["row"].to_numpy(np.int64)[keep],
        "observation_joinid": cells["observation_joinid"].astype(str).to_numpy()[keep],
        "donor": cells["donor_id"].astype(str).to_numpy()[keep],
        "tissue": cells["tissue_in_publication"].astype(str).to_numpy()[keep],
        "state": st.to_numpy()[keep].astype(str),
        "lib_decontx_nondom": cells["lib_decontx_nondom"].to_numpy(float)[keep],
    }).sort_values("row", kind="mergesort").reset_index(drop=True)
    counts["n_all_tissues"] = int(len(df))
    return df, counts


def tissue_rule(lin: pd.DataFrame, states_, min_cells: int = TISSUE_MIN_CELLS) -> tuple[list, list, pd.DataFrame]:
    """Tissues in which every lineage state has >= ``min_cells`` cells (pooled over donors); kept, dropped, table."""
    tab = pd.crosstab(lin["tissue"], lin["state"]).reindex(columns=list(states_), fill_value=0)
    ok = (tab >= min_cells).all(axis=1)
    return sorted(tab.index[ok]), sorted(tab.index[~ok]), tab


def read_lineage_counts(dataset: str, rows, base: Path | None = None, window: int = READ_WINDOW) -> sp.csr_matrix:
    """decontX counts of the given extract rows (in the given order), read in contiguous windows of the file."""
    rows = np.asarray(rows, dtype=np.int64)
    order = np.argsort(rows, kind="stable")
    srt = rows[order]
    if srt.size and np.any(np.diff(srt) == 0):
        raise ValueError("duplicate rows")
    parts, i = [], 0
    while i < srt.size:
        lo = int(srt[i])
        j = int(np.searchsorted(srt, lo + window, side="left"))
        hi = int(srt[j - 1]) + 1
        block = extracted.read_counts(dataset, "decontx", rows=np.arange(lo, hi), base=base)
        parts.append(block[srt[i:j] - lo])
        i = j
    if not parts:
        p = extracted.read_genes(dataset, base).shape[0]
        return sp.csr_matrix((0, p), dtype=np.int32)
    X = sp.vstack(parts, format="csr")
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    return X[inv]


# ----------------------------------------------------------------------------
# Gene split
# ----------------------------------------------------------------------------


def literature_pairs() -> pd.DataFrame:
    """PRESPECIFIED leadlag.literature_subset: the 56 curated (TF, Target) pairs of the legacy sp29 table."""
    p = common.LEGACY[LITERATURE_FILE[0]] / LITERATURE_FILE[1]
    if common.sha256_file(p) != LITERATURE_SHA256:
        raise RuntimeError(f"literature subset {p.name}: SHA-256 differs from PRESPECIFIED leadlag.literature_subset")
    return pd.read_csv(p, usecols=["TF", "Target"]).drop_duplicates().reset_index(drop=True)


def reference_symbols() -> pd.DataFrame:
    """Upper-case symbols of every gene of a CollecTRI (complexes split into members), DoRothEA A/B, TRRUST or
    literature-subset pair, with the references naming them (``symbol``, ``references``)."""
    from ..data import inputs
    cols = ["source", "target", "source_genesymbol", "target_genesymbol"]
    c = inputs.load_collectri(non_complex=False, columns=cols)
    d = inputs.load_dorothea(levels=FORCED_DOROTHEA_LEVELS, columns=cols)
    t = inputs.load_trrust()
    lit = literature_pairs()
    parts = []
    for ref, df in (("CollecTRI", c), ("DoRothEA A/B", d)):
        for end in ("source", "target"):
            cx = df[end].astype(str).str.startswith("COMPLEX:").to_numpy()
            parts.append((ref, df[f"{end}_genesymbol"], cx))
    parts += [("TRRUST", t["tf"], None), ("TRRUST", t["target"], None)]
    parts += [("literature subset", lit["TF"], None), ("literature subset", lit["Target"], None)]
    recs = []
    for ref, s, cx in parts:
        cx = np.zeros(len(s), bool) if cx is None else cx
        pairs = pd.DataFrame({"v": s.astype(str).to_numpy(), "cx": cx})[s.notna().to_numpy()].drop_duplicates()
        for v, is_cx in zip(pairs["v"], pairs["cx"]):
            for sym in (v.split("_") if is_cx else [v]):         # only complexes join member symbols with '_'
                if sym.strip():
                    recs.append((sym.strip().upper(), ref))
    df = pd.DataFrame(recs, columns=["symbol", "reference"]).drop_duplicates()
    return (df.groupby("symbol")["reference"].agg(lambda x: ";".join(r for r in FORCED_REFERENCES if r in set(x)))
            .rename("references").reset_index())


def forced_genes(genes: pd.DataFrame, refs: pd.DataFrame | None = None,
                 hgnc: pd.DataFrame | None = None) -> tuple[dict, pd.DataFrame]:
    """Extract genes forced into the evaluation set by the references: {ensembl_id: via} and the unmapped symbols.

    A reference symbol maps to the extract gene of its HGNC-approved symbol and to every extract gene whose symbol
    or feature_name equals it; a symbol matched by neither maps to every extract gene that has it as an HGNC
    previous or alias symbol, and a still unmatched symbol with an OmniPath copy suffix (``C4B_2``) to the gene of
    its prefix (conservative: forcing only removes genes from the ordering sets).  Lambert TFs are forced in
    ``gene_split``.
    """
    if refs is None:
        refs = reference_symbols()
    if hgnc is None:
        from ..data import inputs
        hgnc = inputs.load_hgnc(["symbol", "ensembl_gene_id", "prev_symbol", "alias_symbol"])
    in_ext = set(genes["ensembl_id"].astype(str))
    approved_any = set(hgnc["symbol"].astype(str).str.upper())
    h = hgnc[hgnc["ensembl_gene_id"].notna()].copy()
    h["ens"] = h["ensembl_gene_id"].astype(str).str.split(".").str[0]
    approved = dict(zip(h["symbol"].astype(str).str.upper(), h["ens"]))
    by_ext: dict[str, set] = {}
    for col in ("symbol", "feature_name"):
        for s, e in zip(genes[col].astype(str).str.upper(), genes["ensembl_id"].astype(str)):
            by_ext.setdefault(s, set()).add(e)
    prev_alias: dict[str, set] = {}
    for col in ("prev_symbol", "alias_symbol"):
        if col in h.columns:
            for v, e in zip(h[col], h["ens"]):
                if isinstance(v, str):
                    for s in v.split("|"):
                        prev_alias.setdefault(s.strip().upper(), set()).add(e)
    forced: dict[str, str] = {}
    unmapped = []
    for sym, rs in zip(refs["symbol"].astype(str).str.upper(), refs["references"]):
        hits = []
        if approved.get(sym) in in_ext:
            hits.append((approved[sym], "hgnc_approved"))
        hits += [(e, "extract_symbol") for e in sorted(by_ext.get(sym, ()))]
        if not hits:
            hits = [(e, "hgnc_prev_alias") for e in sorted(prev_alias.get(sym, set()) & in_ext)]
        if not hits and "_" in sym:                   # OmniPath copy suffix, e.g. C4B_2 -> C4B
            pre = sym.split("_")[0]
            hits = sorted({(e, "symbol_prefix") for e in ([approved.get(pre)] + sorted(by_ext.get(pre, ())))
                           if e in in_ext})
        for e, via in hits:
            forced.setdefault(e, via)
        if not hits:
            why = "approved_not_in_extract" if sym in approved_any else "no_hgnc_match"
            unmapped.append((sym, rs, why))
    return forced, pd.DataFrame(unmapped, columns=["symbol", "references", "reason"])


def gene_split(genes: pd.DataFrame, n_nonzero, n_cells: int, mean_log, forced: Mapping[str, str],
               lineage: str) -> pd.DataFrame:
    """PRESPECIFIED leadlag.gene_split: one row per extract gene with its set (``SPLIT_SETS``).

    ``n_nonzero`` are the integer counts of lineage cells with a nonzero count of each gene and ``n_cells`` the
    number of lineage cells; detection decisions use these integers (detect_frac = n_nonzero / n_cells is kept for
    readers).  Forced genes (the reference genes in ``forced`` and every Lambert TF, ``genes.is_tf``, via
    ``lambert_tf``) are ``E_forced`` (expressed or not).  Other genes: ``not_expressed`` below 1% detection,
    ``excluded_class`` for the classes of shared.universe_excluded_classes, otherwise split within deciles of mean
    log-expression (ordinal ranks, ties by Ensembl id): genes sorted by Ensembl id, a seeded permutation, labels O,
    O2, O, E_extra in turn.
    """
    g = genes[["col", "ensembl_id", "symbol", "gene_class", "is_tf"]].copy().reset_index(drop=True)
    g["gene_class"] = g["gene_class"].fillna("").astype(str)
    g["is_tf"] = g["is_tf"].astype(bool)
    nz = np.asarray(n_nonzero)
    if nz.dtype.kind not in "iu" or np.any(nz < 0) or np.any(nz > int(n_cells)):
        raise ValueError("n_nonzero must be integer counts between 0 and n_cells")
    g["n_nonzero"] = nz.astype(np.int64)
    g["n_cells"] = np.int64(n_cells)
    g["detect_frac"] = g["n_nonzero"] / float(n_cells) if n_cells else np.nan
    g["mean_log"] = np.asarray(mean_log, dtype=float)
    g["expressed"] = _at_least(g["n_nonzero"], g["n_cells"], EXPRESSED_MIN_FRAC)
    via = {str(k): str(v) for k, v in dict(forced).items()}
    for e in g.loc[g["is_tf"], "ensembl_id"].astype(str):
        via.setdefault(e, "lambert_tf")
    g["forced"] = g["ensembl_id"].isin(set(via))
    g["forced_via"] = g["ensembl_id"].map(via).fillna("")
    excl = g["gene_class"].isin(_shared()["universe_excluded_classes"])
    g["set"] = ""
    g.loc[g["forced"], "set"] = "E_forced"
    g.loc[~g["forced"] & ~g["expressed"], "set"] = "not_expressed"
    g.loc[~g["forced"] & g["expressed"] & excl, "set"] = "excluded_class"
    cand = g[~g["forced"] & g["expressed"] & ~excl].sort_values(["mean_log", "ensembl_id"], kind="mergesort")
    m = len(cand)
    g["decile"] = -1
    if m:
        g.loc[cand.index, "decile"] = (np.arange(m) * N_DECILES) // m
    r = common.rng(_ll()["gene_split"]["seed_label"].replace("<lineage>", lineage))
    for k in range(N_DECILES):
        ids = g.index[g["decile"] == k]
        ids = g.loc[ids].sort_values("ensembl_id", kind="mergesort").index.to_numpy()
        perm = ids[r.permutation(ids.size)]
        g.loc[perm, "set"] = [SPLIT_PATTERN[i % len(SPLIT_PATTERN)] for i in range(perm.size)]
    assert (g["set"] != "").all()
    if g.loc[g["set"].isin(["O", "O2"]), "is_tf"].any():
        raise AssertionError("a TF is in an ordering set")
    return g


# ----------------------------------------------------------------------------
# DPT protocol
# ----------------------------------------------------------------------------


@dataclass
class DPTRun:
    status: str                       # "ok" or the reason of a failure
    dpt: np.ndarray                   # inf: outside the root's component; NaN: not in the ordering (or a failure)
    u: np.ndarray
    root: int = -1
    n_root_candidates: int = 0
    hvg: list = field(default_factory=list)
    n_pcs: int = 0
    evals: list = field(default_factory=list)
    n_components: int = 0
    seconds: float = 0.0
    pcs: np.ndarray | None = None
    loadings: np.ndarray | None = None    # sign-fixed PC loadings on ``hvg`` (genes x PCs); in memory, never stored
    signs: np.ndarray | None = None       # the PC signs applied to scanpy's loadings and PCs
    medoid: int = -1
    root_info: dict = field(default_factory=dict)
    n_excluded: int = 0                   # cells left out of the ordering (library <= 0)

    @property
    def finite(self) -> np.ndarray:
        return np.isfinite(self.dpt)

    @property
    def n_nonfinite(self) -> int:
        return int(np.isinf(self.dpt).sum())


def dpt_space(diffmap, evals) -> tuple[np.ndarray, np.ndarray]:
    """PRESPECIFIED leadlag.dpt.root: the diffusion components with eigenvalue < DC_STATIONARY_EVAL, each multiplied
    by lambda / (1 - lambda) (float64), and the boolean mask of those components.

    scanpy 1.10.4 (``Neighbors._get_dpt_row`` in scanpy/neighbors/__init__.py of the bio_mech_interp environment,
    read for this module) computes the DPT distance of cell i to every cell from ``X_diffmap`` (phi) and
    ``diffmap_evals`` (lambda; both float32, the stationary component included) as
    sqrt(sum_{j: lambda_j < 0.9994} (lambda_j / (1 - lambda_j) * (phi_ij - phi_.j))^2
    + sum_{k: lambda_k >= 0.9994} (phi_ik - phi_.k)^2), with the comparison ``eigen_values[j] < 0.9994`` made on
    the float32 eigenvalue and an infinite distance to cells outside i's connected component.  This space is the
    first (weighted, non-stationary) part; the unweighted second term is left out, as the key says.  The
    comparison below is scanpy's, element by element on the stored float32 values.
    """
    ev = np.asarray(evals)
    keep = np.array([bool(ev[j] < DC_STATIONARY_EVAL) for j in range(ev.size)], dtype=bool)
    lam = ev[keep].astype(np.float64)
    return np.asarray(diffmap, dtype=np.float64)[:, keep] * (lam / (1.0 - lam)), keep


def dc1_auc(dc, terminal_mask, root_mask) -> float:
    """AUC of the oriented DC1 of terminal-state against root-state cells (Mann-Whitney, ties counted 1/2); NaN
    when either group is empty."""
    dc = np.asarray(dc, dtype=float)
    a, b = dc[np.asarray(terminal_mask, bool)], dc[np.asarray(root_mask, bool)]
    if not a.size or not b.size:
        return float("nan")
    r = stats.rankdata(np.r_[a, b])
    return float((r[:a.size].sum() - a.size * (a.size + 1) / 2.0) / (a.size * b.size))


def choose_root(diffmap, evals, root_mask, terminal_mask, jitter_frac: Fraction | None = None,
                rng: np.random.Generator | None = None) -> tuple[int, int, dict]:
    """PRESPECIFIED leadlag.dpt.root (rule A5) and, with ``jitter_frac``, leadlag.half_samples.root_jitter.

    DC1 = the diffusion component with the largest eigenvalue below DC_STATIONARY_EVAL (ties: lowest index; scanpy
    stores the eigenvalues in decreasing order, so this is X_diffmap[:, 1] when the kNN graph is connected and its
    second eigenvalue is below the threshold), multiplied by -1 when its median over the terminal-state cells is
    below its median over the root-state cells (equal medians keep the sign of X_diffmap; without terminal-state
    cells the sign is kept, the AUC is undefined and the run is flagged as an AUC < ROOT_AUC_FLAG run).  Extreme
    set = the ceil(EXTREME_FRAC n_root) root-state cells with the smallest oriented DC1 (ties: lowest position);
    medoid = the member with the smallest sum of Euclidean distances to the other members in ``dpt_space`` (ties:
    lowest position).  Without jitter the root is the medoid; with it, a uniform draw from ``rng`` among the
    ceil(jitter_frac x size of the extreme set) members nearest the medoid in that space (the medoid included;
    ties: lowest position).  Positions are rows of the run's matrix, i.e. the run's cell order.

    Returns (root, medoid, info) with info: dc1 (component index), dc1_eval, dc1_sign, dc1_auc (terminal against
    root-state cells, oriented DC1), auc_flag (AUC < ROOT_AUC_FLAG or undefined), orientation, n_root_state,
    n_terminal_state, n_extreme, n_root_candidates, root_dc1_rank (1 = the smallest oriented DC1 among the
    root-state cells; ties share the lowest rank) and root_share_beyond (share of root-state cells with a smaller
    oriented DC1 than the root).  Raises ValueError without root-state cells or without a component below the
    threshold.
    """
    from scipy.spatial.distance import cdist

    root_mask = np.asarray(root_mask, dtype=bool)
    terminal_mask = np.asarray(terminal_mask, dtype=bool)
    idx = np.flatnonzero(root_mask)
    if idx.size == 0:
        raise ValueError("no root-state cells")
    ev = np.asarray(evals)
    below = [j for j in range(ev.size) if bool(ev[j] < DC_STATIONARY_EVAL)]
    if not below:
        raise ValueError(f"no diffusion component with eigenvalue below {DC_STATIONARY_EVAL}")
    j1 = min(below, key=lambda j: (-float(ev[j]), j))
    dc = np.asarray(diffmap, dtype=np.float64)[:, j1]
    term = np.flatnonzero(terminal_mask)
    if term.size:
        sign = -1.0 if np.median(dc[term]) < np.median(dc[idx]) else 1.0
        orientation = "terminal_median_above_root_median"
    else:
        sign, orientation = 1.0, "undefined_no_terminal_cells"
    dc = sign * dc
    auc = dc1_auc(dc, terminal_mask, root_mask)
    m = _ceil_frac(EXTREME_FRAC, idx.size)
    ext = idx[np.lexsort((idx, dc[idx]))[:m]]
    Z, _ = dpt_space(diffmap, evals)
    dist = cdist(Z[ext], Z[ext])
    mi = int(np.lexsort((ext, dist.sum(axis=1)))[0])
    medoid = int(ext[mi])
    if jitter_frac is None:
        root, k = medoid, 1
    else:
        k = _ceil_frac(jitter_frac, ext.size)
        near = ext[np.lexsort((ext, dist[mi]))[:k]]
        root = int(near[int(rng.integers(k))])
    n_beyond = int((dc[idx] < dc[root]).sum())
    info = {"dc1": int(j1), "dc1_eval": float(ev[j1]), "dc1_sign": int(sign), "dc1_auc": auc,
            "auc_flag": bool(not np.isfinite(auc) or auc < ROOT_AUC_FLAG), "orientation": orientation,
            "n_root_state": int(idx.size), "n_terminal_state": int(term.size), "n_extreme": int(m),
            "n_root_candidates": int(k), "root_dc1_rank": n_beyond + 1, "root_share_beyond": n_beyond / idx.size}
    return int(root), medoid, info


def _failed(n: int, why: str, t0: float) -> DPTRun:
    return DPTRun(why, np.full(n, np.nan), np.full(n, np.nan), seconds=time.perf_counter() - t0)


def run_dpt(x: sp.spmatrix, genes, root_mask, terminal_mask, *, jitter_frac: Fraction | None = None,
            root_rng: np.random.Generator | None = None, keep_pcs: bool = False) -> DPTRun:
    """PRESPECIFIED leadlag.dpt on one ordering matrix (cells x ordering genes, log1p values of the ordering).

    seurat HVGs among the given genes, zero-centred PCA (arpack, no scaling; PC signs fixed so the largest
    |loading| is positive), exact kNN (scanpy transformer 'sklearn' = brute force, k counting the cell itself),
    umap connectivities, diffusion map, then the root (``choose_root`` on the diffusion map, with the run's root-
    and terminal-state cells; ``root_rng`` with ``jitter_frac`` jitters it) and DPT (scanpy).  With ``keep_pcs`` the
    run also returns its sign-fixed PCs, loadings and signs (held in memory for the placebos; never written).
    """
    import anndata as ad
    import scanpy as sc
    from scipy.sparse.csgraph import connected_components

    t0 = time.perf_counter()
    p = _ll()["dpt"]
    x = sp.csr_matrix(x, dtype=np.float32)
    n = x.shape[0]
    root_mask = np.asarray(root_mask, dtype=bool)
    terminal_mask = np.asarray(terminal_mask, dtype=bool)
    if root_mask.sum() == 0:
        return _failed(n, "no_root_state_cells", t0)
    if n < max(p["n_neighbors"], p["n_dcs"]) + 2:
        return _failed(n, "too_few_cells", t0)
    sc.settings.verbosity = 0
    a = ad.AnnData(X=x, obs=pd.DataFrame(index=np.arange(n).astype(str)),
                   var=pd.DataFrame(index=pd.Index([str(g) for g in genes])))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.pp.highly_variable_genes(a, flavor=p["hvg_flavor"], n_top_genes=p["hvg_n"])
        hv = a.var["highly_variable"].to_numpy(bool)
        if hv.sum() < 3:
            return _failed(n, "too_few_hvg", t0)
        b = ad.AnnData(X=a.X[:, np.flatnonzero(hv)], obs=a.obs.copy(), var=pd.DataFrame(index=a.var_names[hv]))
        k = int(min(p["n_pcs"], b.n_vars - 1, n - 1))
        sc.pp.pca(b, n_comps=k, zero_center=True, svd_solver="arpack", random_state=0, mask_var=None)
        load = np.asarray(b.varm["PCs"])
        sgn = np.sign(load[np.abs(load).argmax(axis=0), np.arange(k)])
        sgn[sgn == 0] = 1.0
        pcs = (np.asarray(b.obsm["X_pca"], dtype=np.float64) * sgn).astype(np.float32)
        b.obsm["X_pca"] = pcs
        sc.pp.neighbors(b, n_neighbors=p["n_neighbors"], n_pcs=k, use_rep="X_pca", transformer="sklearn",
                        random_state=0)
        sc.tl.diffmap(b, n_comps=p["n_dcs"], random_state=0)
        try:
            root, medoid, info = choose_root(b.obsm["X_diffmap"], b.uns["diffmap_evals"], root_mask, terminal_mask,
                                             jitter_frac, root_rng)
        except ValueError:
            return _failed(n, "no_diffusion_component_below_threshold", t0)
        b.uns["iroot"] = int(root)
        sc.tl.dpt(b, n_dcs=p["n_dcs"], n_branchings=p["n_branchings"])
    t = b.obs["dpt_pseudotime"].to_numpy(dtype=float)
    t[~np.isfinite(t)] = np.inf
    n_comp = int(connected_components(b.obsp["connectivities"])[0])
    info |= {"n_components": n_comp, "components_flag": bool(n_comp > 1)}
    return DPTRun("ok", t, quantile_time(t), int(root), int(info["n_root_candidates"]), list(b.var_names), k,
                  [float(v) for v in np.asarray(b.uns["diffmap_evals"])], n_comp, time.perf_counter() - t0,
                  pcs if keep_pcs else None,
                  (load.astype(np.float64) * sgn) if keep_pcs else None, sgn.astype(np.float64) if keep_pcs else None,
                  int(medoid), info)


def run_ordering(x: sp.spmatrix, genes, keep, root_mask, terminal_mask, **kw) -> DPTRun:
    """``run_dpt`` on the cells ``keep`` (those with a positive library of the ordering, PRESPECIFIED
    leadlag.ordering_library), expanded back to every row: dpt and u are NaN (pcs NaN) for the cells left out,
    which are counted in ``n_excluded``; root and medoid are positions among all rows."""
    keep = np.asarray(keep, dtype=bool)
    pos = np.flatnonzero(keep)
    n = keep.size
    res = run_dpt(sp.csr_matrix(x)[pos], genes, np.asarray(root_mask, bool)[pos], np.asarray(terminal_mask, bool)[pos],
                  **kw)
    dpt, u = np.full(n, np.nan), np.full(n, np.nan)
    dpt[pos], u[pos] = res.dpt, res.u
    res.dpt, res.u = dpt, u
    res.root = int(pos[res.root]) if res.root >= 0 else -1
    res.medoid = int(pos[res.medoid]) if res.medoid >= 0 else -1
    if res.pcs is not None:
        P = np.full((n, res.pcs.shape[1]), np.nan, dtype=np.float32)
        P[pos] = res.pcs
        res.pcs = P
    res.n_excluded = int(n - pos.size)
    return res


def library_columns(genes: pd.DataFrame) -> np.ndarray:
    """Which rows of a gene table are genes of shared.library_genes: gene_class empty (the extract's
    lib_<layer>_nondom sums the kept protein-coding genes outside the classes of shared.dominant_gene_regex)."""
    return genes["gene_class"].fillna("").astype(str).eq("").to_numpy()


def ordering_library(Y: sp.spmatrix, in_library) -> np.ndarray:
    """lib_O (lib_O2) of PRESPECIFIED leadlag.ordering_library: the per-cell sums of the counts of the ordering's
    genes of shared.library_genes, i.e. of the columns of ``Y`` (cells x ordering genes) flagged ``in_library``
    (``library_columns`` of the ordering's gene_split rows).  An ordering gene of a dominant class (ig) stays a
    column of the ordering expression but adds nothing to its library."""
    Y = sp.csr_matrix(Y)
    m = np.asarray(in_library, dtype=bool)
    if m.shape != (Y.shape[1],):
        raise ValueError("one library flag per ordering gene")
    return _row_sums(Y[:, np.flatnonzero(m)])


def ordering_expression(Y: sp.spmatrix, lib) -> sp.csr_matrix:
    """log1p(1e4 Y / lib) of an ordering's counts with its own per-cell library (PRESPECIFIED
    leadlag.ordering_library); a cell with lib <= 0 keeps a zero row (it may still hold counts of ordering genes
    outside the library, ig) and is left out of the ordering by ``run_ordering``."""
    lib = np.asarray(lib, dtype=float)
    x = extracted.log1p_cp10k(Y, np.where(lib > 0, lib, 1.0))
    if np.any(lib <= 0):
        x.data[np.repeat(lib <= 0, np.diff(x.indptr))] = 0.0
        x.eliminate_zeros()
    return x


def placebo_vectors(lineage: str, k: int) -> np.ndarray:
    """The random unit vectors v_j (j = 0..N_PROJECTIONS-1, rows) of the projection placebos in R^k, stream
    ``leadlag.placebo.<lineage>.proj<jj>``."""
    vecs = []
    for j in range(N_PROJECTIONS):
        z = common.rng(f"leadlag.placebo.{lineage}.proj{j:02d}").standard_normal(int(k))
        vecs.append(z / np.linalg.norm(z))
    return np.array(vecs)


def placebo_orderings(pcs, lib, finite, lineage: str) -> tuple[pd.DataFrame, np.ndarray]:
    """PRESPECIFIED leadlag.placebo_orderings on the full data: u of 20 random unit projections of the PCs
    (``placebo_vectors``) and of the library size (lib_decontx_nondom), over the cells with a finite DPT."""
    po = _ll()["placebo_orderings"]
    pcs = np.asarray(pcs, dtype=float)
    finite = np.asarray(finite, dtype=bool)
    vecs = placebo_vectors(lineage, pcs.shape[1])
    out = {}
    for j, v in enumerate(vecs):
        s = pcs @ v
        s[~finite] = np.nan
        out[f"u_proj{j:02d}"] = quantile_time(s)
    if po["library_size_rank"]:
        out["u_libsize"] = library_placebo(lib, finite)
    return pd.DataFrame(out), vecs


def library_placebo(lib, finite) -> np.ndarray:
    """u of the library (lib_decontx_nondom, shared.library_genes) over the cells with a finite DPT of the run."""
    lb = np.asarray(lib, dtype=float).copy()
    lb[~np.asarray(finite, dtype=bool)] = np.nan
    return quantile_time(lb)


def projection_directions(loadings, vecs) -> np.ndarray:
    """The fixed full-data gene directions g_j = W v_j (HVGs x projections), W the sign-fixed loadings."""
    return np.asarray(loadings, dtype=np.float64) @ np.asarray(vecs, dtype=np.float64).T


def projection_scores(pcs, loadings, hvg, directions, direction_hvg) -> np.ndarray:
    """The B4 scores X_h W_h W_h^T g_j (cells x projections) of ``projection_placebo``, before ranking."""
    G = np.asarray(directions, dtype=np.float64)
    at = {str(g): i for i, g in enumerate(direction_hvg)}
    Gh = np.zeros((len(hvg), G.shape[1]))
    for i, g in enumerate(hvg):
        if str(g) in at:
            Gh[i] = G[at[str(g)]]
    return np.asarray(pcs, dtype=np.float64) @ (np.asarray(loadings, dtype=np.float64).T @ Gh)


def projection_placebo(pcs, loadings, hvg, directions, direction_hvg, finite) -> np.ndarray:
    """PRESPECIFIED leadlag.placebo_orderings.half_samples (B4): u of X_h W_h W_h^T g_j per projection j (columns).

    ``pcs`` = X_h W_h (the run's centred HVG expression times its sign-fixed loadings ``loadings`` = W_h on its HVGs
    ``hvg``), ``directions`` = g_j on the full-data HVGs ``direction_hvg``; g_j is restricted to the run's HVGs (0
    for a run HVG outside the full-data HVGs).  u over the cells with a finite DPT of the run.  On the full data
    (W_h = W, W^T W = I) this is the u of PCs v_j, the stored placebo ordering (``b4_identity_error``).
    """
    S = projection_scores(pcs, loadings, hvg, directions, direction_hvg)
    S[~np.asarray(finite, dtype=bool)] = np.nan
    return np.column_stack([quantile_time(S[:, j]) for j in range(S.shape[1])]) if S.shape[1] else S


def b4_identity_error(pcs, loadings, hvg, vecs, finite) -> float:
    """The full-data B4 identity of PRESPECIFIED leadlag.placebo_orderings.half_samples ("on the full data this
    equals the stored placebo ordering"), checked on the scores: max |PCs W^T W v_j - PCs v_j| / max |PCs v_j| over
    every projection j and the cells with a finite DPT.  It is 0 up to the float32 rounding of the loadings
    (W^T W = I to about 1e-6; ranks of near-tied cells may still swap, so the u are compared through
    ``b4_full_spearman_min``); a construction error (loadings not orthonormal, HVGs misaligned) gives an error of
    order 1, and ``run_lineage`` stops when it exceeds ``B4_IDENTITY_RTOL``."""
    fin = np.asarray(finite, dtype=bool)
    P = np.asarray(pcs, dtype=np.float64)[fin]
    S = P @ np.asarray(vecs, dtype=np.float64).T
    Sb = projection_scores(P, loadings, hvg, projection_directions(loadings, vecs), hvg)
    scale = float(np.max(np.abs(S))) if S.size else 0.0
    return float(np.max(np.abs(Sb - S)) / scale) if scale > 0 else 0.0


def two_group_label(lineage: str, j: int, kind: str | None = None, half_id: int | None = None) -> str:
    """Stream of two-group placebo j: ``leadlag.placebo_two_group.<lineage>.<jj>`` on the full data and
    ``... .<jj>.<kind>.h<iii>`` in a half (j two digits, the half id three, as the other streams)."""
    lab = f"leadlag.placebo_two_group.{lineage}.{j:02d}"
    return lab if kind is None else f"{lab}.{kind}.h{int(half_id):03d}"


def two_group_orderings(root_mask, lineage: str, kind: str | None = None, half_id: int | None = None) -> np.ndarray:
    """PRESPECIFIED leadlag.placebo_orderings.two_group: N_TWO_GROUP orderings (columns) of the run's cells, the
    root-state cells first and all other lineage cells after, each group in uniformly random order (one stream per
    ordering, ``two_group_label``: a permutation of the root-state positions, then one of the others); u = the
    quantile time of the order, (position - 1/2) / n.  No DPT is involved."""
    root_mask = np.asarray(root_mask, dtype=bool)
    n = root_mask.size
    a, b = np.flatnonzero(root_mask), np.flatnonzero(~root_mask)
    out = np.empty((n, N_TWO_GROUP))
    for j in range(N_TWO_GROUP):
        r = common.rng(two_group_label(lineage, j, kind, half_id))
        order = np.r_[r.permutation(a), r.permutation(b)]
        out[order, j] = (np.arange(n) + 0.5) / n
    return out


def _u_columns(prefix: str, n: int) -> list[str]:
    return [f"u_{prefix}{j:02d}" for j in range(n)]


# ----------------------------------------------------------------------------
# Donors along the trajectory
# ----------------------------------------------------------------------------


def donor_table(donor, u, min_cells: int | None = None) -> pd.DataFrame:
    """Per donor: cells, cells per tertile of u, the donor-rule check, decile coverage and u quantiles."""
    if min_cells is None:
        min_cells = int(_ll()["donor_rule"]["min_cells_per_tertile"])
    df = pd.DataFrame({"donor": np.asarray(donor).astype(str), "u": np.asarray(u, dtype=float)})
    df = df[np.isfinite(df["u"])]
    df["tertile"] = _bins(df["u"], 3)
    df["decile"] = _bins(df["u"], N_DECILES)
    rows = []
    for d, g in df.groupby("donor", sort=True):
        nt = [int((g["tertile"] == k).sum()) for k in range(3)]
        rows.append(dict(donor=d, n_cells=len(g), n_t1=nt[0], n_t2=nt[1], n_t3=nt[2],
                         meets_rule=bool(min(nt) >= min_cells),
                         coverage_deciles=g["decile"].nunique() / N_DECILES,
                         u_min=g["u"].min(), u_q05=g["u"].quantile(0.05), u_median=g["u"].median(),
                         u_q95=g["u"].quantile(0.95), u_max=g["u"].max()))
    return pd.DataFrame(rows, columns=["donor", "n_cells", "n_t1", "n_t2", "n_t3", "meets_rule", "coverage_deciles",
                                       "u_min", "u_q05", "u_median", "u_q95", "u_max"])


def donor_rule(dtab: pd.DataFrame) -> dict:
    r = _ll()["donor_rule"]
    n_ok = int(dtab["meets_rule"].sum())
    ok = n_ok >= int(r["min_donors"])
    return {"n_donors_meeting": n_ok, "min_donors": int(r["min_donors"]),
            "min_cells_per_tertile": int(r["min_cells_per_tertile"]), "pass": bool(ok),
            "fallback": None if ok else "M7c"}


# ----------------------------------------------------------------------------
# Half-sample designs
# ----------------------------------------------------------------------------


def n_distinct_pairs(n_donors: int) -> int:
    """Complementary pairs of balanced donor halves (floor(D/2) and ceil(D/2) donors)."""
    D = int(n_donors)
    if D < 2:
        return 0
    c = math.comb(D, D // 2)
    return c // 2 if D % 2 == 0 else c


def donor_half_design(donors, S: int, rng: np.random.Generator) -> list[dict]:
    """Balanced donor halves in complementary pairs (PRESPECIFIED leadlag.half_samples).

    Half a holds floor(D/2) donors, half b the others.  When 2 x (distinct pairs) <= S every pair is listed (in
    lexicographic order; for even D the halves a containing the first donor); otherwise S/2 distinct pairs are
    drawn in sequence, so the first N halves do not depend on S.  half_id = 2 pair_id (a) and 2 pair_id + 1 (b).
    """
    donors = sorted(str(d) for d in donors)
    D = len(donors)
    P = n_distinct_pairs(D)
    if P == 0:
        return []
    k = D // 2
    pairs: list[tuple] = []
    if 2 * P <= S:
        for c in itertools.combinations(range(D), k):
            if D % 2 == 0 and 0 not in c:
                continue
            pairs.append(c)
    else:
        seen = set()
        while len(pairs) < S // 2:
            c = tuple(sorted(int(i) for i in rng.choice(D, size=k, replace=False)))
            key = c if (D % 2 or 0 in c) else tuple(sorted(set(range(D)) - set(c)))
            if key in seen:
                continue
            seen.add(key)
            pairs.append(c)
    out = []
    for pid, c in enumerate(pairs):
        a = [donors[i] for i in c]
        b = [d for d in donors if d not in set(a)]
        out.append(dict(half_id=2 * pid, pair_id=pid, side="a", donors=a))
        out.append(dict(half_id=2 * pid + 1, pair_id=pid, side="b", donors=b))
    return out


def cell_half_design(donor, n_pairs: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Membership masks of half a of ``n_pairs`` complementary cell halves (M7c), split within each donor (each
    donor's cells halved, an odd cell to a random side)."""
    donor = np.asarray(donor).astype(str)
    groups = [np.flatnonzero(donor == d) for d in sorted(set(donor))]
    masks = []
    for _ in range(int(n_pairs)):
        m = np.zeros(donor.size, dtype=bool)
        for idx in groups:
            perm = rng.permutation(idx)
            na = idx.size // 2 + (int(rng.integers(2)) if idx.size % 2 else 0)
            m[perm[:na]] = True
        masks.append(m)
    return masks


def half_composition(prim: pd.DataFrame, idx, lineage_states) -> dict:
    """Design quantities of one half: cells per lineage state (flagged when one has < HALF_STATE_MIN), donors and
    the Kish effective number of donors."""
    idx = np.asarray(idx, dtype=np.int64)
    st = prim["state"].astype(str).to_numpy()[idx]
    by = {s: int((st == s).sum()) for s in lineage_states}
    don = prim["donor"].astype(str).to_numpy()[idx]
    return {"n_by_state": by, "state_min": int(min(by.values())) if by else 0,
            "state_flag": bool(min(by.values()) < HALF_STATE_MIN) if by else True,
            "n_donors": int(np.unique(don).size), "kish_donors": kish_n(don)}


# ----------------------------------------------------------------------------
# Machine-load guard, extract identity, IO
# ----------------------------------------------------------------------------


class MachineBusy(RuntimeError):
    """The machine stayed busy longer than ``--wait-busy`` allows (the CLI exits 75; stored halves are kept)."""


def env_force_busy() -> bool:
    return os.environ.get("SAGMB_FORCE_BUSY", "") == "1"


def env_wait_busy() -> float:
    try:
        return max(float(os.environ.get("SAGMB_WAIT_BUSY", "") or 0.0), 0.0)
    except ValueError:
        return 0.0


def wait_for_machine(force_busy: bool = False, log: Callable[[str], None] = _log, wait_min: float = 0.0,
                     poll: float = POLL_SECONDS, max_load: float = 8.0, min_free_gb: float = 8.0) -> dict | None:
    """Return the status once ``common.machine_status`` is ok, polling every ``poll`` s for at most ``wait_min``
    minutes; raise ``MachineBusy`` after that.  ``force_busy`` skips the check (returns None)."""
    if force_busy:
        return None
    n_wait = int(math.ceil(60.0 * max(float(wait_min), 0.0) / poll)) if poll > 0 else 0
    for k in range(n_wait + 1):
        st = common.machine_status(max_load=max_load, min_free_gb=min_free_gb)
        if st["ok"]:
            return st
        busy = (f"machine busy (load1 {st['load1']:.1f} > {max_load:g} or free {st['free_gb']:.1f} GiB < "
                f"{min_free_gb:g})")
        if k == n_wait:
            raise MachineBusy(f"{busy} after waiting {wait_min:g} min; rerun later (stored halves are kept), wait "
                              "with --wait-busy MIN or override with --force-busy")
        log(f"{busy}; waiting {poll:.0f} s ({k + 1}/{n_wait})")
        time.sleep(poll)
    return None


def canonical_extract_dir(dataset: str) -> Path:
    return common.OUT_EXT / "extract" / dataset


def frame_content_sha256(df: pd.DataFrame, columns) -> str | None:
    """SHA-256 over the named columns of a table, in row order (column name, then int64 / float64 bytes or the
    strings joined by U+001F; a missing column hashes as absent).  None for an absent table."""
    if df is None:
        return None
    h = hashlib.sha256()
    for c in columns:
        h.update(f"\x1e{c}\x1d".encode())
        if c not in df.columns:
            h.update(b"<absent>")
            continue
        v = df[c]
        if pd.api.types.is_bool_dtype(v) or pd.api.types.is_integer_dtype(v):
            arr = v.astype("Int64").fillna(np.iinfo(np.int64).min).to_numpy(dtype=np.int64)   # NA of nullable ints
            h.update(np.ascontiguousarray(arr).astype("<i8").tobytes())
        elif pd.api.types.is_float_dtype(v):
            h.update(np.ascontiguousarray(v.to_numpy(dtype=np.float64)).astype("<f8").tobytes())
        else:
            h.update("\x1f".join(v.astype(str).tolist()).encode())
    return h.hexdigest()


def extract_identity(dataset: str, extract_dir: Path | None = None, content: bool = True) -> dict:
    """Identity of the extract a lineage reads, without run-specific bytes: the dataset its meta names, whether it
    is the canonical ``OUT_EXT/extract/<dataset>`` of that dataset and (``content``) the ``EXTRACT_ID_KEYS``: the
    meta's selection.selection_sha256 and layers.decontx.content_sha256 (the content hash of the count file this
    stage reads) and the content hashes of the cells.parquet and genes.parquet columns it reads
    (``CELL_ID_COLUMNS``, ``GENE_ID_COLUMNS``; they hold the libraries).  extract_meta.json itself is not hashed:
    it holds timestamps and timings."""
    p = extracted.paths(dataset, extract_dir)
    if not p["meta"].exists():
        raise FileNotFoundError(f"no extract of {dataset} at {p['dir']}; run python -m sagmb.data.extract {dataset}")
    meta = json.loads(p["meta"].read_text())
    src = meta.get("source") if isinstance(meta.get("source"), dict) else {}
    layers = meta.get("layers") if isinstance(meta.get("layers"), dict) else {}
    out = {"dataset": str(meta.get("dataset", "")),
           "canonical": bool(_same_path(p["dir"], canonical_extract_dir(dataset)) and meta.get("dataset") == dataset),
           "dir": _display(p["dir"]), "source": src.get("display_path"), "source_sha256": src.get("sha256")}
    if content:
        def cols(path: Path, want) -> pd.DataFrame | None:
            if not path.exists():
                return None
            import pyarrow.parquet as pq
            have = set(pq.read_schema(path).names)
            return pd.read_parquet(path, columns=[c for c in want if c in have])

        out |= {"selection_sha256": (meta.get("selection") or {}).get("selection_sha256"),
                "counts_decontx_content_sha256": (layers.get("decontx") or {}).get("content_sha256"),
                "cells_content_sha256": frame_content_sha256(cols(p["cells"], CELL_ID_COLUMNS), CELL_ID_COLUMNS),
                "genes_content_sha256": frame_content_sha256(cols(p["genes"], GENE_ID_COLUMNS), GENE_ID_COLUMNS)}
    return out


class StaleExtract(RuntimeError):
    """The extract's libraries or gene classes do not follow the current library rule (``library_rule_problems``);
    the CLI exits 1 with the reason.  Rerun the extract first."""


def library_rule_problems(dataset: str, extract_dir: Path | None = None) -> list[str]:
    """Why an extract's libraries and gene classes do not follow the current library rule (empty list: they do).

    The stage reads lib_decontx_nondom of cells.parquet (the evaluation expression, the library-size placebo,
    lib_nonE) and gene_class of genes.parquet (which O and O2 genes count towards lib_O and lib_O2, PRESPECIFIED
    leadlag.ordering_library, and the split's excluded classes) as the extract wrote them, under the library rule
    of its run (``sagmb.data.extract.library_rule``: the PRESPECIFIED keys that define lib_<layer>_nondom and the
    gene classes, shared.library_genes and dominant_gene_regex among them).  They follow the current rule only
    while extract_meta.json records its hash for the decontX layer (``layers.decontx.library_rule_sha256``; an
    extract that records none never does) and every gene_class is the class shared.dominant_gene_regex gives the
    gene's feature_name (``extracted.gene_class``, as the extract computes it).
    """
    from ..data import extract as extract_stage          # lazy, as the reference loaders
    p = extracted.paths(dataset, extract_dir)
    meta = json.loads(p["meta"].read_text())
    layer = (meta.get("layers") or {}).get("decontx") or {}
    rec, cur = layer.get("library_rule_sha256"), extract_stage.library_rule()["sha256"]
    out = []
    if rec != cur:
        out.append(f"its lib_decontx_nondom follows {'no recorded' if rec is None else 'another'} library rule "
                   f"(layers.decontx.library_rule_sha256 {str(rec)[:12]}, current {cur[:12]})")
    genes = pd.read_parquet(p["genes"], columns=["feature_name", "gene_class"])
    have = np.asarray(genes["gene_class"].fillna("").astype(str), dtype=object)
    want = np.array([extracted.gene_class(f) for f in genes["feature_name"]], dtype=object)
    bad = np.flatnonzero(have != want)
    if bad.size:
        eg = "; ".join(f"{genes['feature_name'].iloc[i]} {have[i]!r} -> {want[i]!r}" for i in bad[:5])
        out.append(f"{bad.size} gene_class values of genes.parquet are not the classes of the current "
                   f"shared.dominant_gene_regex ({eg})")
    return out


def check_library_rule(lineage: str, extract_dir: Path | None = None) -> None:
    """Raise ``StaleExtract`` when the lineage's extract does not follow the current library rule."""
    dataset = _ll()["lineages"][lineage]["dataset"]
    why = library_rule_problems(dataset, extract_dir)
    if why:
        where = _display(extracted.paths(dataset, extract_dir)["dir"])
        raise StaleExtract(f"{lineage}: the {dataset} extract at {where} does not follow the current library rule "
                           f"({'; '.join(why)}); rerun python -m sagmb.data.extract {dataset} first")


def code_records() -> dict:
    """The records of run_info.json that identify the code: ``code_state`` = ``common.stage_code_state()`` (the code
    the stage ran; inside a ``reproduce_all`` run the driver's git_head, dirty_code, code_sha256 and run_id) and
    ``git_state`` = ``common.git_state()`` (the whole working tree, the pipeline's own records included).  Taken once
    before any computation (``main`` passes the same records to every lineage of the process); never part of a hash
    or a byte-stable output."""
    return {"code_state": common.stage_code_state(), "git_state": common.git_state()}


def check_targets(ident: dict, out: Path | None = None, tables_dir: Path | None = None,
                  check_tables: bool = False) -> None:
    """Refuse the default output root (and, with ``check_tables``, the default tables directory) for a run on a
    non-canonical extract (a smoke-test subset, a fixture)."""
    if ident["canonical"]:
        return
    why = (f"the extract {ident['dir']} (dataset {ident['dataset']!r}) is not the canonical "
           "OUT_EXT/extract/<dataset> of the lineage")
    if out is None or _same_path(out, default_root()):
        raise ValueError(f"{why}: pass --out to a scratch directory (not the default {default_root()})")
    if check_tables and (tables_dir is None or _same_path(tables_dir, common.TABLES)):
        raise ValueError(f"{why}: pass --tables-dir to a scratch directory (not {common.TABLES})")


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    common.ensure_dir(Path(path).parent)
    tmp = Path(str(path) + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _write_csv(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    common.ensure_dir(Path(path).parent)
    tmp = Path(str(path) + ".tmp")
    df.to_csv(tmp, index=index, lineterminator="\n", float_format="%.6g")
    os.replace(tmp, path)


def _write_lines(lines, path: Path) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text("".join(f"{s}\n" for s in lines))
    os.replace(tmp, path)


def _fingerprint(lineage: str, xO: sp.csr_matrix, prim: pd.DataFrame, O_ids, okO) -> str:
    """Identity of everything a half-sample depends on: the ordering matrix (with lib_O, PRESPECIFIED
    leadlag.ordering_library) and the cells in the ordering, cells, donors, states, the library of the
    library-size placebo, genes, the hashes of the PRESPECIFIED keys read (``prespecified_hashes``, not the whole
    sections) and the module version."""
    h = hashlib.sha256()
    h.update(common.canonical_json({"version": VERSION, "lineage": lineage, "seed": common.SEED,
                                    "prespecified": prespecified_hashes(), "O": list(map(str, O_ids))}).encode())
    xO = sp.csr_matrix(xO)
    for arr in (xO.indptr.astype(np.int64), xO.indices.astype(np.int32), xO.data.astype(np.float32),
                prim["row"].to_numpy(np.int64), np.asarray(okO, dtype=np.uint8),
                prim["lib_decontx_nondom"].to_numpy(np.float64)):
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update("\n".join(prim["donor"].astype(str) + "|" + prim["state"].astype(str)).encode())
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Outcome-blindness check of the stored outputs
# ----------------------------------------------------------------------------
_PAIR_COLUMNS = {"gene_a", "gene_b", "gene_1", "gene_2", "gene1", "gene2", "tf", "target", "target_gene", "tf_gene",
                 "source", "pair", "edge", "edge_id", "ensembl_id_a", "ensembl_id_b"}
_PAIR_TOKENS = {"corr", "cor", "cov", "rho", "coexp", "codet", "codetection", "motif", "triangle", "lead", "lag",
                "leadlag", "theta", "ccf"}
CELL_COLUMNS = ["row", "observation_joinid", "donor", "tissue", "state", "lib_decontx_nondom", "lib_O", "dpt", "u",
                "finite", "is_root", "root_state"]
GENE_SPLIT_COLUMNS = ["col", "ensembl_id", "symbol", "gene_class", "is_tf", "n_nonzero", "n_cells", "detect_frac",
                      "mean_log", "expressed", "forced", "forced_via", "set", "decile"]
GENE_TEMPORAL_COLUMNS = ["ensembl_id", "symbol", "set", "is_tf", "n_nonzero", "n_cells", "detect_frac", "mean_log",
                         "r2_t", "r2_t_unadjusted"]
DONOR_COLUMNS = ["donor", "n_cells", "n_t1", "n_t2", "n_t3", "meets_rule", "coverage_deciles", "u_min", "u_q05",
                 "u_median", "u_q95", "u_max"]
HALF_COLUMNS = ["kind", "half_id", "pair_id", "row", "dpt", "u"]
HALF_SUMMARY_COLUMNS = ["kind", "half_id", "pair_id", "side", "n_donors", "n_cells", "state_min", "state_flag",
                        "kish_donors", "status", "n_nonfinite", "n_lib_O_excluded", "root_row", "medoid_row",
                        "n_root_extreme", "n_root_candidates", "root_dc1_auc", "root_auc_flag", "root_dc1_rank",
                        "root_share_beyond", "n_hvg", "n_pcs", "n_components", "components_flag", "spearman_full",
                        "placebo_proj_spearman_median", "placebo_proj_spearman_min", "placebo_libsize_spearman_full",
                        "cells_by_state", "donors"]
_U_PLACEBO = (r"u_proj\d{2}", "u_libsize")
_U_TWO_GROUP = (r"u_two_group\d{2}",)
# permitted columns of every table the stage writes (file-name pattern -> column patterns); "<states>" stands for
# the lineage states, "<tissues>" for the tissues of the lineage's tissue_state_counts.csv
OUTPUT_COLUMNS = (
    (r"cells\.parquet", tuple(CELL_COLUMNS)),
    (r"cells_all_tissues\.parquet", tuple(CELL_COLUMNS) + ("ordering",)),
    (r"sensitivity_lib_nonE\.parquet", ("row", "lib_nonE", "dpt", "u")),
    (r"sensitivity_shared_lib\.parquet", ("row", "dpt", "u")),
    (r"plasmode\.parquet", ("row", "lib_O2", "dpt", "u")),
    (r"placebo\.parquet", ("row",) + _U_PLACEBO),
    (r"placebo_two_group\.parquet", ("row",) + _U_TWO_GROUP),
    (r"halves\.parquet|(donor|cell)_h\d{3}\.parquet", tuple(HALF_COLUMNS)),
    (r"(donor|cell)_h\d{3}_placebo\.parquet", ("row",) + _U_PLACEBO + _U_TWO_GROUP),
    (r"gene_split\.csv", tuple(GENE_SPLIT_COLUMNS)),
    (r"gene_split_unmapped\.csv", ("symbol", "references", "reason")),
    (r"gene_temporal\.parquet", tuple(GENE_TEMPORAL_COLUMNS)),
    (r"donors\.csv", tuple(DONOR_COLUMNS)),
    (r"halves_summary\.csv", tuple(HALF_SUMMARY_COLUMNS)),
    (r"state_by_decile\.csv", ("u_decile", "<states>")),
    (r"tissue_by_decile\.csv", ("u_decile", "<tissues>")),
    (r"tissue_state_counts\.csv", ("tissue", "<states>")),
)


def _permitted(name: str, labels: dict) -> list[str] | None:
    """Regular expressions of the permitted columns of an output file (None: the file is not a permitted output)."""
    for pat, cols in OUTPUT_COLUMNS:
        if re.fullmatch(pat, name):
            out = []
            for c in cols:
                out += [re.escape(x) for x in labels[c]] if c in labels else [c]
            return out
    return None


def two_gene_violations(d: Path) -> list[str]:
    """Signs of a statistic of two genes in a lineage's outputs (empty if none).

    Every table must be a permitted output with permitted columns only (``OUTPUT_COLUMNS``: an allowlist per file,
    so that no two-gene statistic can hide under an innocuous column name); in addition a table may name genes in
    one column kind only (no pair columns, no association-like column names), one gene per row; a gene list
    (``*.txt``) holds each gene once.  Spearman correlations between orderings and Cramer's V of labels are not
    gene statistics.  JSON records are not tables and are not checked here.
    """
    import pyarrow.parquet as pq
    out = []
    root = Path(d)
    lin = _ll()["lineages"].get(root.name)
    st = lin["states"] if lin else sorted({s for v in _ll()["lineages"].values() for s in v["states"]})
    tsc = root / "tissue_state_counts.csv"
    tis = pd.read_csv(tsc, usecols=["tissue"])["tissue"].astype(str).tolist() if tsc.exists() else []
    labels = {"<states>": list(st), "<tissues>": tis}
    for p in sorted(list(root.rglob("*.parquet")) + list(root.rglob("*.csv"))):
        cols = list(pq.read_schema(p).names) if p.suffix == ".parquet" else list(pd.read_csv(p, nrows=0).columns)
        ok = _permitted(p.name, labels)
        if ok is None:
            out.append(f"{p.name}: not a permitted output")
        else:
            bad = [c for c in cols if not any(re.fullmatch(r, str(c)) for r in ok)]
            if bad:
                out.append(f"{p.name}: columns not permitted {bad}")
        low = [str(c).lower() for c in cols]
        pair = sorted(set(low) & _PAIR_COLUMNS)
        if pair:
            out.append(f"{p.name}: pair columns {pair}")
        tok = [c for c in low if set(re.split(r"[^a-z0-9]+", c)) & _PAIR_TOKENS]
        if tok:
            out.append(f"{p.name}: association-like columns {tok}")
        if "ensembl_id" in cols:
            ids = (pd.read_parquet(p, columns=["ensembl_id"]) if p.suffix == ".parquet"
                   else pd.read_csv(p, usecols=["ensembl_id"]))["ensembl_id"]
            if ids.duplicated().any():
                out.append(f"{p.name}: a gene occurs twice")
    for p in sorted(root.glob("*.txt")):
        g = p.read_text().split()
        if len(g) != len(set(g)):
            out.append(f"{p.name}: a gene occurs twice")
    return out


# ----------------------------------------------------------------------------
# Half-samples
# ----------------------------------------------------------------------------


def half_design(lineage: str, prim: pd.DataFrame, fallback: bool) -> dict:
    """Donor halves (always) and, under the M7c fallback, cell halves: {kind: [half records with positions]}."""
    S = int(_ll()["half_samples"]["S"])
    lin_states = _ll()["lineages"][lineage]["states"]
    donors = sorted(prim["donor"].astype(str).unique())
    dh = donor_half_design(donors, S, common.rng(f"leadlag.halves.{lineage}.donor"))
    don = prim["donor"].astype(str).to_numpy()
    design = {"donor": []}
    for r in dh:
        idx = np.flatnonzero(np.isin(don, r["donors"]))
        design["donor"].append(dict(r, idx=idx, **half_composition(prim, idx, lin_states)))
    design["donor_meta"] = {"n_donors": len(donors), "n_pairs_distinct": n_distinct_pairs(len(donors)),
                            "enumerated": bool(2 * n_distinct_pairs(len(donors)) <= S)}
    if fallback:
        masks = cell_half_design(don, S // 2, common.rng(f"leadlag.halves.{lineage}.cell"))
        cells = []
        for pid, m in enumerate(masks):
            for side, mm in (("a", m), ("b", ~m)):
                idx = np.flatnonzero(mm)
                cells.append(dict(half_id=2 * pid + (side == "b"), pair_id=pid, side=side, idx=idx,
                                  **half_composition(prim, idx, lin_states)))
        design["cell"] = cells
    return design


def _design_record(design: dict, prim: pd.DataFrame, fingerprint: str) -> dict:
    rows = prim["row"].to_numpy(np.int64)
    rec = {"fingerprint": fingerprint, "version": VERSION, "S": int(_ll()["half_samples"]["S"]),
           "donor_meta": design["donor_meta"], "kinds": {}}
    for kind in ("donor", "cell"):
        if kind in design:
            rec["kinds"][kind] = [
                {k: v for k, v in r.items() if k != "idx"}
                | {"n_cells": int(r["idx"].size),
                   "rows_sha256": hashlib.sha256(rows[r["idx"]].tobytes()).hexdigest()} for r in design[kind]]
    return rec


PLACEBO_REF = "placebo_ref.json"     # in halves/: SHA-256 of the full-data placebo the stored halves were made with


def _half_paths(hdir: Path, kind: str, half_id: int) -> tuple[Path, Path, Path]:
    """The ordering parquet, the placebo parquet and the record (.json, written last) of one half."""
    stem = f"{kind}_h{half_id:03d}"
    return hdir / f"{stem}.parquet", hdir / f"{stem}_placebo.parquet", hdir / f"{stem}.json"


class StaleHalves(RuntimeError):
    """Stored half-samples that may not be resumed (or, with ``--no-halves``, summarised): made from other inputs,
    under another protocol (module VERSION, PRESPECIFIED keys read) or with another full-data placebo ordering.  The
    CLI exits STALE_EXIT; ``--restart-halves`` discards them."""


def _design_problem(hdir: Path, rec: dict) -> str | None:
    """Why the halves stored in ``hdir`` were not made for the design record ``rec`` (fingerprint of the inputs,
    module version, design); None without a stored design.json or when it equals ``rec``."""
    dfile = hdir / "design.json"
    if not dfile.exists():
        return None
    old = json.loads(dfile.read_text())
    if old == json.loads(json.dumps(rec, default=str)):
        return None
    return (f"made from other inputs, another protocol or another design (fingerprint "
            f"{str(old.get('fingerprint'))[:12]} != {rec['fingerprint'][:12]}, module version {old.get('version')!r} "
            f"-> {rec['version']!r})")


def prepare_halves_dir(hdir: Path, rec: dict, restart: bool, log: Callable[[str], None] = _log) -> None:
    """Check stored halves against the design record (fingerprint); discard them only with ``restart``."""
    dfile = hdir / "design.json"
    why = _design_problem(hdir, rec)
    if why is not None:
        if not restart:
            raise StaleHalves(f"{hdir}: stored half-samples were {why}; rerun with --restart-halves to discard them")
        log(f"discarding stored half-samples in {hdir} (--restart-halves)")
        shutil.rmtree(hdir)
    common.ensure_dir(hdir)
    if not dfile.exists():
        common.write_json(rec, dfile)


def _stored_halves(hdir: Path, design: dict) -> list[dict]:
    """Records of the halves of ``design`` stored in ``hdir`` (complete: their .json exists)."""
    out = []
    for kind in ("donor", "cell"):
        for r in design.get(kind, []):
            js = _half_paths(hdir, kind, r["half_id"])[2]
            if js.exists():
                out.append(json.loads(js.read_text()))
    return out


def placebo_sha256(plac: pd.DataFrame) -> str:
    """SHA-256 of a full-data placebo frame (placebo.parquet: column names, rows and u, NaN positions included);
    u = (midrank - 1/2) / n, so two frames have the same hash exactly when their ranks are equal."""
    h = hashlib.sha256(common.canonical_json([str(c) for c in plac.columns]).encode())
    for c in plac.columns:
        v = plac[c].to_numpy(dtype=np.float64)
        nan = np.isnan(v)
        h.update(nan.astype(np.uint8).tobytes())
        h.update(np.where(nan, 0.0, v).tobytes())
    return h.hexdigest()


def _placebo_problem(hdir: Path, design: dict, sha: str) -> str | None:
    """Why the stored halves of ``design`` may not be resumed with the recomputed full-data placebo of hash
    ``sha`` (None: no stored half, or the halves were made with this placebo, ``halves/placebo_ref.json``)."""
    if not _stored_halves(hdir, design):
        return None
    ref = hdir / PLACEBO_REF
    if not ref.exists():
        return f"no {PLACEBO_REF} records the full-data placebo the stored halves were made with"
    if json.loads(ref.read_text()).get("placebo_sha256") != sha:
        return "the recomputed full-data placebo differs from the placebo.parquet the stored halves were made with"
    return None


def check_halves_placebo(hdir: Path, design: dict, sha: str, restart: bool, rec: dict,
                         log: Callable[[str], None] = _log) -> None:
    """PRESPECIFIED leadlag.placebo_orderings.half_samples: a resumed half run recomputes W from the full-data O run
    and continues only when the recomputed full-data placebo u (hash ``sha``, ``placebo_sha256``) equals the
    placebo.parquet the stored halves were made with, whose hash ``halves/placebo_ref.json`` holds; otherwise
    StaleHalves, or with ``restart`` the stored halves are discarded.  The reference is (re)written only once the
    check has passed, before any half is computed, so a refused run changes neither it nor placebo.parquet (which
    ``run_lineage`` writes after this check) and a repeat of the refused run is refused again."""
    why = _placebo_problem(hdir, design, sha)
    if why is not None:
        if not restart:
            raise StaleHalves(f"{hdir}: refusing to resume the stored half-samples ({why}: the full-data loadings W "
                              "were not reproduced); rerun with --restart-halves to discard them")
        log(f"discarding stored half-samples in {hdir} ({why}; --restart-halves)")
        shutil.rmtree(hdir)
        prepare_halves_dir(hdir, rec, restart, log)
    common.write_json({"placebo_sha256": sha}, hdir / PLACEBO_REF)


HALF_DESIGN_KEYS = ("n_by_state", "state_min", "state_flag", "kish_donors")


def run_halves(lineage: str, hdir: Path, design: dict, xO: sp.csr_matrix, okO: np.ndarray, O_ids,
               prim: pd.DataFrame, root_mask: np.ndarray, terminal_mask: np.ndarray, full_u: np.ndarray,
               placebo: dict, n_limit: int, force_busy: bool = False, wait_busy: float = 0.0,
               log: Callable[[str], None] = _log) -> list[dict]:
    """Run (or load) the first ``n_limit`` halves of each kind; return their records.

    Each half re-runs the O protocol on its cells with lib_O > 0 (the rows of the full-data ``xO`` and ``okO`` of
    ``run_lineage``, made with lib_O of shared.library_genes; lib_O is a per-cell sum, so a half's library is the
    full-data one, and the stored lib_O column is never read back), its own A5 root jittered with stream
    ``leadlag.half_root.<lineage>.<kind>.h<iii>``, and forms its placebos: B4 projections (``projection_placebo``
    with the full-data directions ``placebo['directions']`` on ``placebo['hvg']``), the library-size rank over its
    cells and the two-group orderings redrawn within it.  The record holds the Spearman of the half's u with the
    full-data u and of each placebo with the full-data placebo, on the half's cells.
    """
    rows = prim["row"].to_numpy(np.int64)
    lib = prim["lib_decontx_nondom"].to_numpy(float)
    recs = []
    for kind in ("donor", "cell"):
        for r in design.get(kind, []):
            if r["half_id"] >= n_limit:
                continue
            pq_, ppq, js = _half_paths(hdir, kind, r["half_id"])
            if js.exists():
                recs.append(json.loads(js.read_text()))
                continue
            wait_for_machine(force_busy, log, wait_busy)
            t0 = time.perf_counter()
            idx = r["idx"]
            rr = common.rng(f"leadlag.half_root.{lineage}.{kind}.h{r['half_id']:03d}")
            res = run_ordering(xO[idx], O_ids, okO[idx], root_mask[idx], terminal_mask[idx],
                               jitter_frac=ROOT_JITTER_FRAC, root_rng=rr, keep_pcs=True)
            fin = res.finite
            up = (projection_placebo(res.pcs, res.loadings, res.hvg, placebo["directions"], placebo["hvg"], fin)
                  if res.status == "ok" else np.full((idx.size, N_PROJECTIONS), np.nan))
            ul = library_placebo(lib[idx], fin)
            ug = two_group_orderings(root_mask[idx], lineage, kind, int(r["half_id"]))
            _write_parquet(pd.DataFrame({"kind": kind, "half_id": np.int32(r["half_id"]),
                                         "pair_id": np.int32(r["pair_id"]), "row": rows[idx], "dpt": res.dpt,
                                         "u": res.u}), pq_)
            plac = pd.DataFrame(np.column_stack([up, ul, ug]).astype(np.float32),
                                columns=_u_columns("proj", N_PROJECTIONS) + ["u_libsize"]
                                + _u_columns("two_group", N_TWO_GROUP))
            plac.insert(0, "row", rows[idx])
            _write_parquet(plac, ppq)
            sp_proj = [_spearman(up[:, j], placebo["u_proj"][idx, j]) for j in range(N_PROJECTIONS)]
            ri = res.root_info
            rec = {"kind": kind, "half_id": int(r["half_id"]), "pair_id": int(r["pair_id"]), "side": r["side"],
                   "n_donors": int(r["n_donors"]), "n_cells": int(idx.size),
                   **{k: r[k] for k in HALF_DESIGN_KEYS},
                   "status": res.status, "n_nonfinite": res.n_nonfinite if res.status == "ok" else int(idx.size),
                   "n_lib_O_excluded": int(res.n_excluded),
                   "root_row": int(rows[idx][res.root]) if res.root >= 0 else -1,
                   "medoid_row": int(rows[idx][res.medoid]) if res.medoid >= 0 else -1,
                   "n_root_extreme": ri.get("n_extreme"), "n_root_candidates": int(res.n_root_candidates),
                   "root_dc1_auc": ri.get("dc1_auc"), "root_auc_flag": ri.get("auc_flag"),
                   "root_dc1_rank": ri.get("root_dc1_rank"), "root_share_beyond": ri.get("root_share_beyond"),
                   "n_hvg": len(res.hvg), "n_pcs": int(res.n_pcs), "n_components": int(res.n_components),
                   "components_flag": ri.get("components_flag"), "spearman_full": _spearman(res.u, full_u[idx]),
                   "placebo_proj_spearman_full": sp_proj, "placebo_proj_spearman_median": _nanq(sp_proj, 0.5),
                   "placebo_proj_spearman_min": _nanq(sp_proj, 0.0),
                   "placebo_libsize_spearman_full": _spearman(ul, placebo["u_libsize"][idx]),
                   "seconds": round(time.perf_counter() - t0, 3)}
            if kind == "donor":
                rec["donors"] = r["donors"]
            common.write_json(rec, js)
            log(f"{lineage} {kind} half {r['half_id']:03d}: {idx.size} cells, {res.status}, spearman with full "
                f"{rec['spearman_full']:.3f}, {rec['seconds']:.1f} s")
            recs.append(rec)
    return recs


def _assemble_halves(d: Path, hdir: Path, recs: list[dict]) -> None:
    parts = [pd.read_parquet(_half_paths(hdir, r["kind"], r["half_id"])[0]) for r in recs]
    if parts:
        _write_parquet(pd.concat(parts, ignore_index=True), d / "halves.parquet")
        summ = pd.DataFrame([r | {"cells_by_state": ";".join(f"{s}={n}" for s, n in r["n_by_state"].items()),
                                  "donors": ";".join(r.get("donors", []))} for r in recs])
        _write_csv(summ.reindex(columns=HALF_SUMMARY_COLUMNS), d / "halves_summary.csv")
    else:
        for f in ("halves.parquet", "halves_summary.csv"):
            (d / f).unlink(missing_ok=True)


def _half_summary(recs: list[dict], design: dict, n_limit: int) -> dict:
    """Per kind: design size, halves run, Spearman with the full u (halves run), root diagnostics (AUC-flagged
    halves and halves with more than one connected component, both kept), the Spearman of the B4 projection and
    library-size placebos with the full-data placebos, and the design quantities of the whole design (states
    flagged, Kish effective donors), which do not depend on ``n_limit``."""
    out = {}
    for kind in ("donor", "cell"):
        if kind not in design:
            continue
        rk = [r for r in recs if r["kind"] == kind]
        ok = [r for r in rk if r["status"] == "ok"]
        sp_ = np.array([r["spearman_full"] for r in ok], dtype=float)
        prj = np.array([v for r in ok for v in r.get("placebo_proj_spearman_full", [])], dtype=float)
        kish = np.array([r["kish_donors"] for r in design[kind]], dtype=float)
        out[kind] = {"n_design": len(design[kind]), "n_target": int(min(n_limit, len(design[kind]))),
                     "n_done": len(rk), "n_failed": int(sum(r["status"] != "ok" for r in rk)),
                     "n_nonfinite_total": int(sum(r["n_nonfinite"] for r in rk)),
                     "n_lib_O_excluded_total": int(sum(r.get("n_lib_O_excluded", 0) for r in rk)),
                     "spearman_min": _nanq(sp_, 0.0), "spearman_q05": _nanq(sp_, 0.05),
                     "spearman_median": _nanq(sp_, 0.5),
                     "n_auc_flagged": int(sum(bool(r.get("root_auc_flag")) for r in ok)),
                     "n_components_flagged": int(sum(bool(r.get("components_flag")) for r in ok)),
                     "root_dc1_auc_min": _nanq([r.get("root_dc1_auc") for r in ok if r.get("root_dc1_auc")
                                                is not None], 0.0),
                     "placebo_proj_spearman_min": _nanq(prj, 0.0), "placebo_proj_spearman_median": _nanq(prj, 0.5),
                     "placebo_libsize_spearman_median": _nanq([r.get("placebo_libsize_spearman_full") for r in ok
                                                               if r.get("placebo_libsize_spearman_full") is not None],
                                                              0.5),
                     "n_state_flagged_design": int(sum(r["state_flag"] for r in design[kind])),
                     "n_state_flagged_done": int(sum(r["state_flag"] for r in rk)),
                     "state_min_design": int(min(r["state_min"] for r in design[kind])) if design[kind] else None,
                     "kish_donors_min": _nanq(kish, 0.0), "kish_donors_median": _nanq(kish, 0.5)}
    return out


# ----------------------------------------------------------------------------
# One lineage
# ----------------------------------------------------------------------------


def _cells_frame(df: pd.DataFrame, res: DPTRun, root_state: str, lib_O, sensitivity: bool = False) -> pd.DataFrame:
    out = df[["row", "observation_joinid", "donor", "tissue", "state", "lib_decontx_nondom"]].copy()
    out["lib_O"] = np.asarray(lib_O, dtype=float)
    out["dpt"] = res.dpt
    out["u"] = res.u
    out["finite"] = res.finite
    out["is_root"] = np.arange(len(df)) == res.root
    out["root_state"] = (df["state"] == root_state).to_numpy()
    if sensitivity:
        out["ordering"] = "sensitivity_all_tissues"
    return out


def _run_summary(res: DPTRun, df: pd.DataFrame) -> dict:
    """Design quantities of one ordering run: cells (left out by the library rule, non-finite), HVGs, PCs,
    connected components (flagged when > 1), diffusion eigenvalues, the root and the medoid, the root diagnostics
    of PRESPECIFIED leadlag.dpt.root (``root_rule``) and the gap statistic.  No PCA spectrum or loading."""
    root, med = int(res.root), int(res.medoid)
    return {"status": res.status, "n_cells": int(len(df)), "n_lib_excluded": int(res.n_excluded),
            "n_nonfinite": res.n_nonfinite, "n_hvg": len(res.hvg), "n_pcs": int(res.n_pcs),
            "n_components": int(res.n_components), "components_flag": bool(res.n_components > 1),
            "diffmap_evals": res.evals,
            "root_row": int(df["row"].iloc[root]) if root >= 0 else -1,
            "root_observation_joinid": str(df["observation_joinid"].iloc[root]) if root >= 0 else "",
            "medoid_row": int(df["row"].iloc[med]) if med >= 0 else -1,
            "root_rule": res.root_info, "gap": gap_statistic(res.dpt)}


def _screen_counts(gt: pd.DataFrame) -> dict:
    det = pd.Series(_at_least(gt["n_nonzero"], gt["n_cells"], SCREEN_DETECTION), index=gt.index)
    scr = det & (gt["r2_t"] >= SCREEN_R2)
    tf = gt["is_tf"].astype(bool)
    return {"n_genes": int(len(gt)), "n_detect10": int(det.sum()), "n_screen": int(scr.sum()),
            "n_tf": int(tf.sum()), "n_tf_detect10": int((det & tf).sum()), "n_tf_screen": int((scr & tf).sum()),
            "r2_t_median_detect10": _nanq(gt.loc[det, "r2_t"], 0.5),
            "r2_t_q90_detect10": _nanq(gt.loc[det, "r2_t"], 0.9),
            "n_r2_nan": int(gt["r2_t"].isna().sum())}


def _row_sums(Y: sp.spmatrix) -> np.ndarray:
    return np.asarray(sp.csr_matrix(Y).sum(axis=1, dtype=np.float64)).ravel()


def run_lineage(lineage: str, *, extract_dir: Path | None = None, out: Path | None = None,
                n_halves: int | None = None, no_halves: bool = False, force_busy: bool = False,
                wait_busy: float = 0.0, restart_halves: bool = False, forced: Mapping[str, str] | None = None,
                code: Mapping | None = None, log: Callable[[str], None] = _log) -> dict:
    """Every step of the module for one lineage; returns the diagnostics (also written to diagnostics.json).

    ``out`` is the output root (default ``common.OUT/pseudotime``; required for a non-canonical extract).  The
    design table is written by ``build_design_table``.  An extract that does not follow the current library rule
    raises ``StaleExtract`` before anything is written; stored halves that may not be resumed (or, with
    ``no_halves``, summarised) raise ``StaleHalves`` unless ``restart_halves``.  ``code``: the ``code_records`` of
    run_info.json, taken by the caller before any computation (``main``); taken here, before any computation,
    when None.
    """
    if lineage not in LINEAGES:
        raise ValueError(f"unknown lineage {lineage!r}; one of {LINEAGES}")
    ll = _ll()
    spec = ll["lineages"][lineage]
    dataset = spec["dataset"]
    ident = extract_identity(dataset, extract_dir)
    check_targets(ident, out)
    check_library_rule(lineage, extract_dir)
    code = dict(code) if code is not None else code_records()
    t_start = time.perf_counter()
    wait_for_machine(force_busy, log, wait_busy)
    d = common.ensure_dir(lineage_dir(lineage, out))
    (d / DIAGNOSTICS).unlink(missing_ok=True)          # written last: a partial run never leaves stale diagnostics
    cells = extracted.read_cells(dataset, extract_dir)
    genes = extracted.read_genes(dataset, extract_dir)
    bad = lineage_flag_mismatches(cells, dataset)
    if bad:
        raise RuntimeError(f"{lineage}: the extract's lineage_state flag disagrees with sagmb.data.states for the "
                           f"labels {bad[:10]}; the state rules of extract and states have diverged")

    # (1) cells
    lin_all, sel = lineage_cells(cells, lineage)
    del cells
    kept, dropped, ts_tab = tissue_rule(lin_all, spec["states"])
    _write_csv(ts_tab.rename_axis("tissue").reset_index(), d / "tissue_state_counts.csv")
    pmask = lin_all["tissue"].isin(kept).to_numpy()
    prim = lin_all[pmask].reset_index(drop=True)
    if len(prim) == 0:
        raise RuntimeError(f"{lineage}: no tissue has >= {TISSUE_MIN_CELLS} cells of every state {spec['states']}")
    log(f"{lineage}: {len(prim)} cells ({len(lin_all)} over all tissues), {prim['donor'].nunique()} donors, "
        f"tissues kept {kept}, dropped {dropped}")

    # (2) counts and the expression of the evaluation genes (shared library lib_decontx_nondom)
    t0 = time.perf_counter()
    Y_all = read_lineage_counts(dataset, lin_all["row"], extract_dir)
    lib_all = lin_all["lib_decontx_nondom"].to_numpy(float)
    Y = Y_all if pmask.all() else Y_all[pmask]
    x = extracted.log1p_cp10k(Y, lib_all[pmask])
    t_read = time.perf_counter() - t0

    # (3) gene split (per-gene marginals only; integer detection counts)
    n_nonzero = np.asarray((Y > 0).sum(axis=0)).ravel().astype(np.int64)
    mean_log = np.asarray(x.sum(axis=0, dtype=np.float64)).ravel() / x.shape[0]
    unmapped = pd.DataFrame(columns=["symbol", "references", "reason"])
    if forced is None:
        forced, unmapped = forced_genes(genes)
    split = gene_split(genes, n_nonzero, x.shape[0], mean_log, forced, lineage)
    _write_csv(split, d / "gene_split.csv")
    _write_csv(unmapped, d / "gene_split_unmapped.csv")
    O = split[split["set"] == "O"].sort_values("col")
    O2 = split[split["set"] == "O2"].sort_values("col")
    O_cols, O2_cols = O["col"].to_numpy(np.int64), O2["col"].to_numpy(np.int64)
    O_ids, O2_ids = O["ensembl_id"].tolist(), O2["ensembl_id"].tolist()
    O_lib, O2_lib = library_columns(O), library_columns(O2)
    e_set = split["set"].isin(EVAL_SETS).to_numpy()
    # library without the evaluation genes (sensitivity (a); per-cell sums over the genes of lib_*_nondom)
    lib_E_all = Y_all @ (e_set & library_columns(split)).astype(np.float64)
    YO_all = Y_all[:, O_cols].tocsr()
    YO2 = Y[:, O2_cols].tocsr()
    del Y_all, Y
    lib_nonE_all = lib_all - lib_E_all
    if np.any(lib_nonE_all < 0):
        raise RuntimeError(f"{lineage}: lib_decontx_nondom is below the non-dominant E-gene counts of some cells")
    # ordering libraries (PRESPECIFIED leadlag.ordering_library): per-cell sums of the counts of the O (O2) genes of
    # shared.library_genes; O and O2 genes of a dominant class (ig) stay columns of x_O and x_O2.  Every half, the
    # placebos built from the O PCs and the all-tissues sensitivity use these libraries (never the stored column).
    libO_all = ordering_library(YO_all, O_lib)
    YO = YO_all if pmask.all() else YO_all[pmask]
    libO, libO2 = libO_all[pmask], ordering_library(YO2, O2_lib)
    if np.any(libO_all > lib_all) or np.any(libO2 > lib_all[pmask]):
        raise RuntimeError(f"{lineage}: lib_O or lib_O2 exceeds lib_decontx_nondom for some cells; the ordering "
                           "libraries are not partial sums over the genes of shared.library_genes")
    okO, okO2 = libO > 0, libO2 > 0
    xO, xO2 = ordering_expression(YO, libO), ordering_expression(YO2, libO2)
    del YO2
    root_state, terminal_state = spec["root"], spec["states"][-1]
    root_mask = (prim["state"] == root_state).to_numpy()
    terminal_mask = (prim["state"] == terminal_state).to_numpy()
    log(f"{lineage}: gene split O {len(O_ids)} ({int((~O_lib).sum())} outside lib_O), O2 {len(O2_ids)} "
        f"({int((~O2_lib).sum())} outside lib_O2), E_extra {(split['set'] == 'E_extra').sum()}, "
        f"E_forced expressed {(split['forced'] & split['expressed']).sum()}; cells with lib_O <= 0: "
        f"{int((~okO).sum())}, lib_O2 <= 0: {int((~okO2).sum())}")

    # (4) DPT on O (A5 root, deterministic on the full data)
    full = run_ordering(xO, O_ids, okO, root_mask, terminal_mask, keep_pcs=True)
    if full.status != "ok":
        raise RuntimeError(f"{lineage}: full-data DPT failed ({full.status})")
    log(f"{lineage}: full-data DPT {full.seconds:.1f} s, {full.n_nonfinite} non-finite, {len(full.hvg)} HVGs, "
        f"DC1 AUC {full.root_info['dc1_auc']:.3f}")
    _write_parquet(_cells_frame(prim, full, root_state, libO), d / "cells.parquet")
    _write_lines(full.hvg, d / "hvg.txt")
    u = full.u

    # (5) temporal R2_t of every evaluation gene (one gene at a time) on the full-data u
    t0 = time.perf_counter()
    E = split[e_set].sort_values("col")
    r2a, r2u, n_r2 = temporal_r2(x, u, prim["donor"], cols=E["col"].to_numpy(np.int64))
    del x
    gt = E[["ensembl_id", "symbol", "set", "is_tf", "n_nonzero", "n_cells", "detect_frac", "mean_log"]]
    gt = gt.reset_index(drop=True)
    gt["r2_t"] = r2a
    gt["r2_t_unadjusted"] = r2u
    _write_parquet(gt, d / "gene_temporal.parquet")
    t_r2 = time.perf_counter() - t0

    # (6) plasmode ordering on O2, with its own library lib_O2
    plas = run_ordering(xO2, O2_ids, okO2, root_mask, terminal_mask)
    del xO2
    log(f"{lineage}: plasmode DPT {plas.seconds:.1f} s, status {plas.status}")
    _write_parquet(pd.DataFrame({"row": prim["row"].to_numpy(), "lib_O2": libO2, "dpt": plas.dpt, "u": plas.u}),
                   d / "plasmode.parquet")
    _write_lines(plas.hvg, d / "hvg_plasmode.txt")

    # (7) placebo orderings: projections and library size (placebo.parquet is written at step 9, once the stored
    # halves are known to have been made with this placebo), and the two-group orderings
    lib_p = prim["lib_decontx_nondom"].to_numpy(float)
    plac, vecs = placebo_orderings(full.pcs, lib_p, full.finite, lineage)
    plac.insert(0, "row", prim["row"].to_numpy())
    plac_sha = placebo_sha256(plac)
    proj_cols = _u_columns("proj", N_PROJECTIONS)
    directions = projection_directions(full.loadings, vecs)
    b4_full = projection_placebo(full.pcs, full.loadings, full.hvg, directions, full.hvg, full.finite)
    b4_err = b4_identity_error(full.pcs, full.loadings, full.hvg, vecs, full.finite)
    if not b4_err <= B4_IDENTITY_RTOL:
        raise RuntimeError(f"{lineage}: the B4 placebo on the full data does not reproduce the stored placebo "
                           f"ordering (relative score error {b4_err:.3g} > {B4_IDENTITY_RTOL:g}); the full-data "
                           "loadings W are not orthonormal or not aligned with the HVGs")
    placebo = {"hvg": list(full.hvg), "directions": directions, "u_proj": plac[proj_cols].to_numpy(float),
               "u_libsize": plac["u_libsize"].to_numpy(float)}
    tg = pd.DataFrame(two_group_orderings(root_mask, lineage), columns=_u_columns("two_group", N_TWO_GROUP))
    tg.insert(0, "row", prim["row"].to_numpy())
    _write_parquet(tg, d / "placebo_two_group.parquet")

    # (8) sensitivity orderings (full-data DPT only): all tissues, lib_nonE and the shared library
    sens = None
    sens_file = d / "cells_all_tissues.parquet"
    if dropped:
        root_all = (lin_all["state"] == root_state).to_numpy()
        term_all = (lin_all["state"] == terminal_state).to_numpy()
        sens = run_ordering(ordering_expression(YO_all, libO_all), O_ids, libO_all > 0, root_all, term_all)
        _write_parquet(_cells_frame(lin_all, sens, root_state, libO_all, sensitivity=True), sens_file)
        log(f"{lineage}: all-tissues sensitivity DPT {sens.seconds:.1f} s, status {sens.status}")
    elif sens_file.exists():
        sens_file.unlink()
    del YO_all
    lib_nonE = lib_nonE_all[pmask]
    okL = lib_nonE > 0
    resL = run_ordering(ordering_expression(YO, lib_nonE), O_ids, okL, root_mask, terminal_mask)
    _write_parquet(pd.DataFrame({"row": prim["row"].to_numpy(), "lib_nonE": lib_nonE, "dpt": resL.dpt,
                                 "u": resL.u}), d / "sensitivity_lib_nonE.parquet")
    log(f"{lineage}: lib_nonE sensitivity DPT {resL.seconds:.1f} s, status {resL.status}")
    resS = run_ordering(extracted.log1p_cp10k(YO, lib_p), O_ids, np.ones(len(prim), bool), root_mask, terminal_mask)
    _write_parquet(pd.DataFrame({"row": prim["row"].to_numpy(), "dpt": resS.dpt, "u": resS.u}),
                   d / "sensitivity_shared_lib.parquet")
    log(f"{lineage}: shared-library sensitivity DPT {resS.seconds:.1f} s, status {resS.status}")
    del YO

    # (10) diagnostics on the full-data ordering
    fin = full.finite
    dtab = donor_table(prim["donor"], u)
    _write_csv(dtab, d / "donors.csv")
    rule = donor_rule(dtab)
    dec = pd.Series(np.where(fin, _bins(np.nan_to_num(u), N_DECILES), -1))
    for name, col in (("state_by_decile.csv", "state"), ("tissue_by_decile.csv", "tissue")):
        tab = pd.crosstab(dec[fin].rename("u_decile"), prim.loc[fin, col])
        _write_csv(tab.reset_index(), d / name)
    state_u = {s: float(np.nanmedian(u[(prim["state"] == s).to_numpy() & fin])) for s in spec["states"]
               if ((prim["state"] == s).to_numpy() & fin).any()}
    don_counts = prim["donor"].value_counts()
    e_share = (lib_p - lib_nonE) / lib_p
    ph = prespecified_hashes()
    gap = gap_statistic(full.dpt)
    diag = {
        "lineage": lineage, "dataset": dataset, "role": spec["role"], "states": spec["states"], "root": root_state,
        "terminal": terminal_state, "version": VERSION,
        "prespecified_leadlag_sha256": ph["leadlag"], "prespecified_shared_sha256": ph["shared"],
        "prespecified_keys": {"leadlag": list(PSEUDOTIME_KEYS), "shared": list(SHARED_KEYS)},
        "extract": ident,
        "selection": sel | {"tissues_kept": kept, "tissues_dropped": dropped, "n_cells": int(len(prim))},
        "cells": {"n_cells": int(len(prim)), "n_donors": int(prim["donor"].nunique()),
                  "kish_donors": kish_n(prim["donor"]), "top_donor_share": float(don_counts.iloc[0] / len(prim)),
                  "n_tissues": len(kept), "n_states": int(prim["state"].nunique()),
                  "by_state": {k: int(v) for k, v in prim["state"].value_counts().sort_index().items()},
                  "by_tissue": {k: int(v) for k, v in prim["tissue"].value_counts().sort_index().items()},
                  "n_root_state": int(root_mask.sum()), "n_terminal_state": int(terminal_mask.sum())},
        "genes": {"n_genes": int(len(split)), "n_expressed": int(split["expressed"].sum()),
                  "n_forced": int(split["forced"].sum()),
                  "n_forced_expressed": int((split["forced"] & split["expressed"]).sum()),
                  "n_tf": int(split["is_tf"].sum()),
                  "n_forced_by_tf_rule_only": int((split["forced_via"] == "lambert_tf").sum()),
                  "by_set": {s: int((split["set"] == s).sum()) for s in SPLIT_SETS},
                  "by_decile_set": {str(k): {s: int(((split["decile"] == k) & (split["set"] == s)).sum())
                                             for s in ("O", "O2", "E_extra")} for k in range(N_DECILES)},
                  "forced_via": {k: int(v) for k, v in split.loc[split["forced"], "forced_via"].value_counts()
                                 .sort_index().items()},
                  "n_unmapped_reference_symbols": int(len(unmapped)),
                  "unmapped_by_reason": {k: int(v) for k, v in unmapped["reason"].value_counts().sort_index().items()},
                  # protocol asymmetry: the primary ordering takes hvg_n HVGs of O, the plasmode every gene of O2
                  "hvg_n": int(ll["dpt"]["hvg_n"]), "n_hvg": len(full.hvg),
                  "hvg_all_of_ordering_set": bool(len(O_ids) <= int(ll["dpt"]["hvg_n"])),
                  "n_hvg_plasmode": len(plas.hvg),
                  "hvg_all_of_plasmode_set": bool(len(O2_ids) <= int(ll["dpt"]["hvg_n"]))},
        "ordering_library": {"lib_O": _distribution(libO), "lib_O2": _distribution(libO2),
                             # O / O2 genes of a dominant class: ordering features outside lib_O / lib_O2
                             "n_O_outside_library": int((~O_lib).sum()),
                             "n_O2_outside_library": int((~O2_lib).sum()),
                             "outside_library_by_class": {
                                 s: {k: int(v) for k, v in g.loc[~m, "gene_class"].value_counts().sort_index().items()}
                                 for s, g, m in (("O", O, O_lib), ("O2", O2, O2_lib))},
                             "n_lib_O_nonpositive": int((~okO).sum()), "n_lib_O2_nonpositive": int((~okO2).sum()),
                             "lib_O_share_median": _nanq(libO / lib_p, 0.5),
                             "lib_O2_share_median": _nanq(libO2 / lib_p, 0.5),
                             "lib_E_share_median": _nanq(e_share, 0.5), "lib_E_share_q90": _nanq(e_share, 0.9)},
        "full": _run_summary(full, prim) | {
            "gap_flag": bool(gap > GAP_THRESHOLD),
            "cramers_v_donor": cramers_v(prim.loc[fin, "donor"], dec[fin]),
            "cramers_v_tissue": cramers_v(prim.loc[fin, "tissue"], dec[fin]),
            "state_median_u": state_u},
        "temporal_r2": {"definition": {"bandwidth": R2_BANDWIDTH, "bins": R2_BINS, "backfit_iterations":
                                       R2_BACKFIT_ITERS, "screen_detection": SCREEN_DETECTION,
                                       "screen_r2": SCREEN_R2, "time": "full-data u"},
                        "n_cells": int(n_r2)} | _screen_counts(gt),
        "plasmode": _run_summary(plas, prim) | {"spearman_with_full": _spearman(plas.u, u)},
        "placebo": {"n_random_projections": int(vecs.shape[0]),
                    "spearman_with_full": {c: _spearman(plac[c], u) for c in plac.columns if c != "row"},
                    "vectors": vecs.round(8).tolist(),
                    "b4_full_spearman_min": _nanq([_spearman(b4_full[:, j], placebo["u_proj"][:, j])
                                                   for j in range(N_PROJECTIONS)], 0.0),
                    "b4_full_max_rel_error": b4_err, "b4_identity_rtol": B4_IDENTITY_RTOL,
                    "n_two_group": N_TWO_GROUP,
                    "two_group_spearman_with_full": [_spearman(tg[c], u) for c in tg.columns if c != "row"]},
        "sensitivity_all_tissues": None if sens is None else _run_summary(sens, lin_all) | {
            "spearman_with_full_shared_cells": _spearman(sens.u[pmask], u)},
        "sensitivity_lib_nonE": _run_summary(resL, prim) | {
            "n_lib_nonE_nonpositive": int((~okL).sum()), "spearman_with_full": _spearman(resL.u, u),
            "lib_E_share_median": _nanq(e_share, 0.5), "lib_E_share_q90": _nanq(e_share, 0.9)},
        "sensitivity_shared_lib": _run_summary(resS, prim) | {"spearman_with_full": _spearman(resS.u, u)},
        "donor_rule": rule,
        "donor_coverage": {"median": float(dtab["coverage_deciles"].median()) if len(dtab) else None,
                           "n_full_coverage": int((dtab["coverage_deciles"] == 1).sum())},
    }
    # run-specific records (run_info.json only; never in a hash or a byte-stable output): the code the stage ran
    # (inside reproduce_all the driver's git_head, dirty_code, code_sha256 and run_id) and the whole-tree git state
    # (dirty inside every driver run: it counts the pipeline's own records), both taken before any computation
    run_info = {"lineage": lineage, "git_head": code["git_state"]["git_head"], "code_state": code["code_state"],
                "git_state": code["git_state"],
                "timing": {"read_seconds": round(t_read, 3), "r2_seconds": round(t_r2, 3),
                           "dpt_seconds": {"full": round(full.seconds, 3), "plasmode": round(plas.seconds, 3),
                                           "sensitivity_all_tissues": None if sens is None else round(sens.seconds, 3),
                                           "sensitivity_lib_nonE": round(resL.seconds, 3),
                                           "sensitivity_shared_lib": round(resS.seconds, 3)}}}

    # (9) half-samples
    n_limit = int(ll["half_samples"]["S"]) if n_halves is None else int(n_halves)
    hdir = d / "halves"
    design = half_design(lineage, prim, fallback=not rule["pass"])
    rec = _design_record(design, prim, _fingerprint(lineage, xO, prim, O_ids, okO))
    if no_halves:
        # stored halves are summarised only when a run with halves would resume them (design record and full-data
        # placebo); others are refused (discarded with restart_halves), and halves.parquet and halves_summary.csv
        # are rewritten from the halves summarised (removed without any), so they never outlive their design
        dfile = hdir / "design.json"
        why = _design_problem(hdir, rec) or (_placebo_problem(hdir, design, plac_sha) if dfile.exists() else None)
        if why is not None:
            if not restart_halves:
                raise StaleHalves(f"{hdir}: the stored half-samples may not be summarised ({why}); rerun with "
                                  "--restart-halves to discard them")
            log(f"discarding stored half-samples in {hdir} ({why}; --restart-halves)")
            shutil.rmtree(hdir)
        recs = _stored_halves(hdir, design) if dfile.exists() else []
        _write_parquet(plac, d / "placebo.parquet")
        _assemble_halves(d, hdir, recs)
        diag["halves"] = {"run": False} | _half_summary(recs, design, n_limit)
    else:
        prepare_halves_dir(hdir, rec, restart_halves, log)
        check_halves_placebo(hdir, design, plac_sha, restart_halves, rec, log)
        _write_parquet(plac, d / "placebo.parquet")
        recs = run_halves(lineage, hdir, design, xO, okO, O_ids, prim, root_mask, terminal_mask, u, placebo,
                          n_limit, force_busy, wait_busy, log)
        _assemble_halves(d, hdir, recs)
        diag["halves"] = {"run": True} | _half_summary(recs, design, n_limit)
    diag["halves"]["donor_meta"] = design["donor_meta"]
    run_info["timing"]["halves"] = {k: {"n": int(sum(r["kind"] == k for r in recs)),
                                        "seconds_median": _nanq([r["seconds"] for r in recs if r["kind"] == k], 0.5),
                                        "seconds_total": round(float(sum(r["seconds"] for r in recs
                                                                         if r["kind"] == k)), 3)}
                                    for k in ("donor", "cell") if k in design}
    run_info["timing"]["total_seconds"] = round(time.perf_counter() - t_start, 3)
    viol = two_gene_violations(d)
    if viol:
        raise RuntimeError(f"{lineage}: outcome-blindness check failed: {viol}")
    common.write_json(run_info, d / RUN_INFO)
    common.write_json(diag, d / DIAGNOSTICS)
    return diag


# ----------------------------------------------------------------------------
# design_lineages.csv
# ----------------------------------------------------------------------------

DESIGN_COLUMNS = [
    "lineage", "dataset", "role", "states", "root_state", "n_cells", "n_donors", "kish_donors", "top_donor_share",
    "n_tissues", "tissues_kept", "tissues_dropped", "cells_by_state", "n_cells_all_tissues", "n_genes_expressed",
    "n_forced_expressed", "n_tf", "n_forced_by_tf_rule_only", "n_O", "n_O2", "n_E_extra", "n_excluded_class",
    "n_unmapped_reference_symbols", "n_hvg", "hvg_all_of_O", "n_nonfinite", "gap", "gap_flag", "cramers_v_donor",
    "cramers_v_tissue", "state_median_u", "n_donors_rule", "donor_rule_pass", "fallback", "plasmode_spearman",
    "libsize_placebo_spearman", "sensitivity_spearman", "lib_nonE_spearman", "lib_E_share_median",
    "n_E_detect10", "n_E_screen", "n_tf_detect10", "n_tf_screen", "donor_halves_design", "donor_halves_done",
    "donor_half_spearman_min", "donor_half_spearman_median", "donor_half_kish_min", "donor_half_kish_median",
    "donor_halves_state_flagged", "cell_halves_done", "cell_half_spearman_median", "cell_halves_state_flagged",
    # gate G1: root rule A5, ordering libraries, placebos (two-group; B4 in the halves), protocol asymmetry
    "terminal_state", "n_root_state", "n_root_extreme", "root_dc1_auc", "root_auc_flag", "root_dc1_rank",
    "root_share_beyond", "n_components", "components_flag", "n_lib_O_excluded", "lib_O_min", "lib_O_q05",
    "lib_O_median", "n_lib_O2_excluded", "lib_O2_min", "lib_O2_q05", "lib_O2_median", "lib_E_share_q90",
    "shared_lib_spearman", "n_hvg_plasmode", "hvg_all_of_O2", "plasmode_dc1_auc", "plasmode_auc_flag",
    "proj_placebo_abs_spearman_median", "b4_full_spearman_min", "b4_full_max_rel_error", "n_two_group", "two_group_spearman_median",
    "donor_halves_auc_flagged", "donor_halves_components_flagged", "donor_half_proj_placebo_spearman_median",
    "donor_half_proj_placebo_spearman_min", "donor_half_libsize_placebo_spearman_median", "cell_half_spearman_min",
    "cell_halves_auc_flagged", "cell_halves_components_flagged", "cell_half_proj_placebo_spearman_median",
    "cell_half_proj_placebo_spearman_min",
    # implementation review of G1: ordering genes of a dominant class (ig), features outside lib_O / lib_O2
    "n_O_outside_library", "n_O2_outside_library",
    "extract_dataset", "extract_canonical", "extract_selection_sha256", "extract_counts_decontx_content_sha256",
    "extract_cells_content_sha256", "extract_genes_content_sha256", "prespecified_leadlag_sha256",
    "prespecified_shared_sha256", "version",
]


def design_row(diag: dict) -> dict:
    c, g, f, h = diag["cells"], diag["genes"], diag["full"], diag.get("halves", {})
    hd, hc = h.get("donor", {}), h.get("cell", {})
    sens = diag.get("sensitivity_all_tissues") or {}
    sl, tr, ex_ = diag["sensitivity_lib_nonE"], diag["temporal_r2"], diag["extract"]
    ol, fr, pl = diag["ordering_library"], f["root_rule"], diag["placebo"]
    pr = diag["plasmode"].get("root_rule") or {}
    proj = [v for k, v in pl["spearman_with_full"].items() if k.startswith("u_proj")]
    return {
        "lineage": diag["lineage"], "dataset": diag["dataset"], "role": diag["role"],
        "states": ";".join(diag["states"]), "root_state": diag["root"], "n_cells": c["n_cells"],
        "n_donors": c["n_donors"], "kish_donors": c["kish_donors"], "top_donor_share": c["top_donor_share"],
        "n_tissues": c["n_tissues"],
        "tissues_kept": ";".join(diag["selection"]["tissues_kept"]),
        "tissues_dropped": ";".join(diag["selection"]["tissues_dropped"]),
        "cells_by_state": ";".join(f"{k}={v}" for k, v in c["by_state"].items()),
        "n_cells_all_tissues": diag["selection"]["n_all_tissues"], "n_genes_expressed": g["n_expressed"],
        "n_forced_expressed": g["n_forced_expressed"], "n_tf": g["n_tf"],
        "n_forced_by_tf_rule_only": g["n_forced_by_tf_rule_only"], "n_O": g["by_set"]["O"], "n_O2": g["by_set"]["O2"],
        "n_E_extra": g["by_set"]["E_extra"], "n_excluded_class": g["by_set"]["excluded_class"],
        "n_unmapped_reference_symbols": g["n_unmapped_reference_symbols"], "n_hvg": g["n_hvg"],
        "hvg_all_of_O": g["hvg_all_of_ordering_set"], "n_nonfinite": f["n_nonfinite"], "gap": f["gap"],
        "gap_flag": f["gap_flag"], "cramers_v_donor": f["cramers_v_donor"], "cramers_v_tissue": f["cramers_v_tissue"],
        "state_median_u": ";".join(f"{k}={v:.4f}" for k, v in f["state_median_u"].items()),
        "n_donors_rule": diag["donor_rule"]["n_donors_meeting"], "donor_rule_pass": diag["donor_rule"]["pass"],
        "fallback": diag["donor_rule"]["fallback"] or "",
        "plasmode_spearman": diag["plasmode"]["spearman_with_full"],
        "libsize_placebo_spearman": pl["spearman_with_full"].get("u_libsize"),
        "sensitivity_spearman": sens.get("spearman_with_full_shared_cells"),
        "lib_nonE_spearman": sl["spearman_with_full"], "lib_E_share_median": sl["lib_E_share_median"],
        "n_E_detect10": tr["n_detect10"], "n_E_screen": tr["n_screen"], "n_tf_detect10": tr["n_tf_detect10"],
        "n_tf_screen": tr["n_tf_screen"],
        "donor_halves_design": hd.get("n_design"), "donor_halves_done": hd.get("n_done"),
        "donor_half_spearman_min": hd.get("spearman_min"), "donor_half_spearman_median": hd.get("spearman_median"),
        "donor_half_kish_min": hd.get("kish_donors_min"), "donor_half_kish_median": hd.get("kish_donors_median"),
        "donor_halves_state_flagged": hd.get("n_state_flagged_design"),
        "cell_halves_done": hc.get("n_done"), "cell_half_spearman_median": hc.get("spearman_median"),
        "cell_halves_state_flagged": hc.get("n_state_flagged_design"),
        "terminal_state": diag["terminal"], "n_root_state": c["n_root_state"], "n_root_extreme": fr["n_extreme"],
        "root_dc1_auc": fr["dc1_auc"], "root_auc_flag": fr["auc_flag"], "root_dc1_rank": fr["root_dc1_rank"],
        "root_share_beyond": fr["root_share_beyond"], "n_components": f["n_components"],
        "components_flag": f["components_flag"], "n_lib_O_excluded": ol["n_lib_O_nonpositive"],
        "lib_O_min": ol["lib_O"]["min"], "lib_O_q05": ol["lib_O"]["q05"], "lib_O_median": ol["lib_O"]["median"],
        "n_lib_O2_excluded": ol["n_lib_O2_nonpositive"], "lib_O2_min": ol["lib_O2"]["min"],
        "lib_O2_q05": ol["lib_O2"]["q05"], "lib_O2_median": ol["lib_O2"]["median"],
        "lib_E_share_q90": ol["lib_E_share_q90"],
        "shared_lib_spearman": diag["sensitivity_shared_lib"]["spearman_with_full"],
        "n_hvg_plasmode": g["n_hvg_plasmode"], "hvg_all_of_O2": g["hvg_all_of_plasmode_set"],
        "plasmode_dc1_auc": pr.get("dc1_auc"), "plasmode_auc_flag": pr.get("auc_flag"),
        "proj_placebo_abs_spearman_median": _nanq(np.abs(np.asarray(proj, dtype=float)), 0.5),
        "b4_full_spearman_min": pl["b4_full_spearman_min"], "b4_full_max_rel_error": pl["b4_full_max_rel_error"],
        "n_two_group": pl["n_two_group"],
        "two_group_spearman_median": _nanq(pl["two_group_spearman_with_full"], 0.5),
        "donor_halves_auc_flagged": hd.get("n_auc_flagged"),
        "donor_halves_components_flagged": hd.get("n_components_flagged"),
        "donor_half_proj_placebo_spearman_median": hd.get("placebo_proj_spearman_median"),
        "donor_half_proj_placebo_spearman_min": hd.get("placebo_proj_spearman_min"),
        "donor_half_libsize_placebo_spearman_median": hd.get("placebo_libsize_spearman_median"),
        "cell_half_spearman_min": hc.get("spearman_min"), "cell_halves_auc_flagged": hc.get("n_auc_flagged"),
        "cell_halves_components_flagged": hc.get("n_components_flagged"),
        "cell_half_proj_placebo_spearman_median": hc.get("placebo_proj_spearman_median"),
        "cell_half_proj_placebo_spearman_min": hc.get("placebo_proj_spearman_min"),
        "n_O_outside_library": ol.get("n_O_outside_library"), "n_O2_outside_library": ol.get("n_O2_outside_library"),
        "extract_dataset": ex_["dataset"], "extract_canonical": ex_["canonical"],
        "extract_selection_sha256": ex_.get("selection_sha256"),
        "extract_counts_decontx_content_sha256": ex_.get("counts_decontx_content_sha256"),
        "extract_cells_content_sha256": ex_.get("cells_content_sha256"),
        "extract_genes_content_sha256": ex_.get("genes_content_sha256"),
        "prespecified_leadlag_sha256": diag["prespecified_leadlag_sha256"],
        "prespecified_shared_sha256": diag["prespecified_shared_sha256"], "version": diag["version"],
    }


def diagnostics_problems(diag: dict, lineage: str, canonical: bool) -> list[str]:
    """Why a lineage's stored diagnostics may not enter the design table (empty list: it may).

    Always: the lineage, the module version and the hashes of the PRESPECIFIED keys read (``prespecified_hashes``)
    must be current; a change of any other key (a C2 analysis key of F1, a cond or sim key) does not make the
    lineage stale.  For the committed table (``canonical``): the extract must be the canonical one of the lineage's
    dataset and, when that extract is present, unchanged since the run (``EXTRACT_ID_KEYS``: selection, decontX
    count content, cell and gene columns read; the timestamps of extract_meta.json do not count) and current under
    the library rule (``library_rule_problems``).
    """
    p = []
    spec = _ll()["lineages"][lineage]
    if diag.get("lineage") != lineage:
        p.append(f"diagnostics of lineage {diag.get('lineage')!r}")
    if str(diag.get("version")) != VERSION:
        p.append(f"module version {diag.get('version')!r} != {VERSION!r}")
    ph = prespecified_hashes()
    for sec in ("leadlag", "shared"):
        if diag.get(f"prespecified_{sec}_sha256") != ph[sec]:
            p.append(f"PRESPECIFIED {sec} keys read by the stage changed since the run")
    ex_ = diag.get("extract") or {}
    if canonical:
        if ex_.get("dataset") != spec["dataset"] or not ex_.get("canonical"):
            p.append(f"extract {ex_.get('dir')!r} (dataset {ex_.get('dataset')!r}) is not the canonical extract of "
                     f"{spec['dataset']}")
        elif extracted.paths(spec["dataset"])["meta"].exists():
            cur = extract_identity(spec["dataset"])
            diff = [k for k in EXTRACT_ID_KEYS if cur.get(k) != ex_.get(k)]
            if diff:
                p.append(f"the canonical {spec['dataset']} extract changed since the run ({', '.join(diff)})")
            p += [f"the canonical {spec['dataset']} extract does not follow the current library rule ({w})"
                  for w in library_rule_problems(spec["dataset"])]
    return p


def build_design_table(out: Path | None = None, tables_dir: Path | None = None) -> pd.DataFrame:
    """One row per lineage with stored diagnostics under ``out`` -> ``<tables>/design_lineages.csv``.

    Refuses (RuntimeError, nothing written) when any stored lineage fails ``diagnostics_problems``; rows of a
    non-canonical extract may only go to a tables directory other than ``common.TABLES``.
    """
    td = Path(tables_dir) if tables_dir is not None else common.TABLES
    canonical = _same_path(td, common.TABLES)
    rows, problems = [], []
    for lin in LINEAGES:
        f = lineage_dir(lin, out) / DIAGNOSTICS
        if f.exists():
            diag = json.loads(f.read_text())
            pr = diagnostics_problems(diag, lin, canonical)
            problems += [f"{lin}: {x}" for x in pr]
            if not pr:
                rows.append(design_row(diag))
    if problems:
        raise RuntimeError(f"refusing to write {td / 'design_lineages.csv'}: " + "; ".join(problems)
                           + " (rerun the lineage, or write smoke outputs with --out and --tables-dir elsewhere)")
    df = pd.DataFrame(rows, columns=DESIGN_COLUMNS)
    _write_csv(df, td / "design_lineages.csv")
    return df


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def limit_threads(n: int) -> None:
    """Cap the BLAS/OpenMP and numba pools of this process at ``n`` threads (they may already be loaded)."""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(int(n))
    except ImportError:
        pass
    try:
        import numba
        numba.set_num_threads(max(1, min(int(n), numba.config.NUMBA_NUM_THREADS)))
    except (ImportError, ValueError):
        pass
    import scanpy as sc
    sc.settings.n_jobs = int(n)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sagmb.leadlag.pseudotime", description=__doc__.split("\n")[0])
    ap.add_argument("target", choices=("all", "tables", *LINEAGES))
    ap.add_argument("--no-halves", action="store_true", help="skip the half-sample DPTs")
    ap.add_argument("--halves", type=int, default=None, metavar="N", help="run the first N halves of the design")
    ap.add_argument("--out", type=Path, default=None, help="output root (default OUT/pseudotime)")
    ap.add_argument("--tables-dir", type=Path, default=None, help="directory of design_lineages.csv")
    ap.add_argument("--extract-dir", type=Path, default=None, help="extract directory (one lineage only)")
    ap.add_argument("--force-busy", action="store_true", help="skip the machine-load guard (also SAGMB_FORCE_BUSY=1)")
    ap.add_argument("--wait-busy", type=float, default=None, metavar="MIN",
                    help="minutes to wait for the machine-load guard before exiting 75 (default SAGMB_WAIT_BUSY or 0)")
    ap.add_argument("--restart-halves", action="store_true",
                    help="discard stored halves that may not be resumed (other inputs, protocol or placebo); halves "
                         "of the same inputs are resumed either way")
    ap.add_argument("--threads", type=int, default=int(_shared()["threads_per_process"]))
    a = ap.parse_args(argv)
    if a.target == "tables":
        df = build_design_table(out=a.out, tables_dir=a.tables_dir)
        _log(f"design_lineages.csv: {len(df)} lineages")
        return 0
    if a.extract_dir is not None and a.target == "all":
        ap.error("--extract-dir needs a single lineage")
    if a.halves is not None and a.halves < 0:
        ap.error("--halves must be >= 0")
    targets = LINEAGES if a.target == "all" else (a.target,)
    for lin in targets:                                 # refuse a smoke run into the default locations up front
        try:
            ident = extract_identity(_ll()["lineages"][lin]["dataset"], a.extract_dir, content=False)
        except FileNotFoundError as e:
            print(f"[pseudotime] {lin}: {e}", file=sys.stderr, flush=True)
            return 1
        try:
            check_targets(ident, a.out, a.tables_dir, check_tables=True)
        except ValueError as e:
            ap.error(f"{lin}: {e}")
        try:                                            # and an extract of another library rule, before any lineage
            check_library_rule(lin, a.extract_dir)
        except StaleExtract as e:
            print(f"[pseudotime] {e}", file=sys.stderr, flush=True)
            return 1
    # the code this process runs, once for every lineage and before any computation (run_info.json only)
    code = code_records()
    for v in common.THREAD_VARS:
        os.environ.setdefault(v, str(a.threads))
    limit_threads(a.threads)
    force_busy = bool(a.force_busy or env_force_busy())
    wait_busy = env_wait_busy() if a.wait_busy is None else max(float(a.wait_busy), 0.0)
    try:
        for lin in targets:
            run_lineage(lin, extract_dir=a.extract_dir, out=a.out, n_halves=a.halves, no_halves=a.no_halves,
                        force_busy=force_busy, wait_busy=wait_busy, restart_halves=a.restart_halves, code=code)
    except MachineBusy as e:
        print(f"[pseudotime] {e}", file=sys.stderr, flush=True)
        return BUSY_EXIT
    except StaleHalves as e:
        print(f"[pseudotime] {e}", file=sys.stderr, flush=True)
        return STALE_EXIT
    build_design_table(out=a.out, tables_dir=a.tables_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
