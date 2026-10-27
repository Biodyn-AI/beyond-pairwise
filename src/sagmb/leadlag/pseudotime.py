"""Pseudotime of the lead-lag lineages (stage S1; outcome-blind: ordering genes only).

Implements PRESPECIFIED ``leadlag`` (lineages, lineage_cells, lineage_tissue_rule, gene_split, dpt, half_samples,
donor_rule, placebo_orderings, plasmode_ordering, gap_flag); design annex ``design-leadlag.md`` sections 3 and 4.
For each lineage:

1. **cells**: 10x 3' v3 QC cells of the lineage states (``sagmb.data.states.state_of``) in the block_cap subsample
   of the lineage's extract (``sagmb.data.extracted``), restricted to the tissues in which every state has >= 50
   cells (pooled over donors).  The all-tissues cell set is a second ordering, flagged ``sensitivity``.  The
   extract's ``lineage_state`` flag must agree with the state rule (else the run stops);
2. **expression**: x = log1p_cp10k(decontX counts, lib_decontx_nondom);
3. **gene split**: expressed = detected in >= 1% of the lineage cells; every gene of a pair set evaluated in C2
   (CollecTRI, DoRothEA A/B, TRRUST, the sp29 literature subset) and every Lambert TF (``genes.is_tf``) is forced
   into the evaluation set E; the other expressed genes
   are split at random within deciles of mean log-expression into O (1/2), O2 (1/4) and E_extra (1/4).  O and O2
   hold no TF, so no edge of C2 or C3 enters any computation of this stage;
4. **DPT** on O: seurat HVGs (top 2,000 within O), PCA 30, exact kNN 15, diffusion map 10, DPT without branchings,
   root = root-state cell nearest the root-state centroid; non-finite DPT excluded and counted; quantile time
   u = (midrank(t) - 1/2) / n;
5. **temporal R2_t** of every E gene, one gene at a time, on the full-data u: local-linear Gaussian smoother
   (h = 0.05, 400 bins of u) with donor fixed effects by backfitting (10 iterations); the E2 evaluability screen
   (detection >= 10%, R2_t >= 0.01) is counted per gene;
6. **plasmode ordering**: the same protocol on O2;
7. **placebo orderings**: 20 random projections of the O-gene PCs and the library-size rank;
8. **sensitivity orderings** (full-data DPT only): all tissues, and the ordering library without the E genes
   (lib_nonE = lib_decontx_nondom minus the counts of the non-dominant E genes);
9. **half-samples**: balanced donor halves in complementary pairs (S = 200, or all distinct halves), each
   re-running HVG, PCA, kNN, diffusion map and DPT with root jitter; when the donor rule fails (< 8 donors with
   >= 20 cells in each tertile of u) the lineage is flagged for the M7c fallback and cell halves are added.  Every
   half records its cells per state (flagged when a state has < 20 cells) and its Kish effective number of donors;
10. **diagnostics**: cells, donors (Kish effective number), tissues, states, gap statistic, Cramer's V of donor
    (and tissue) x u decile, donor coverage, half-sample stability, state composition along u.

Outcome blindness (plan section 4): the only multi-gene computations (HVG, PCA, kNN, diffusion map) see the columns
of O (O2 for the plasmode).  No gene of a reference pair and no TF is ever in O or O2; R2_t, detection and mean are
one-gene quantities; nothing involving two evaluation genes is computed or written (``two_gene_violations`` checks
the outputs of every run).  The ordering library still includes the E genes' counts (a per-cell sum; decision row
``pt_library_caveat``), hence the lib_nonE sensitivity ordering.

Outputs under ``<out>/<lineage>/`` (``<out>`` = ``--out``, default ``common.OUT/pseudotime``): ``cells.parquet``
(row, observation_joinid, donor, tissue, state, lib_decontx_nondom, dpt, u, finite, is_root, root_state),
``cells_all_tissues.parquet`` (sensitivity, when a tissue is dropped), ``sensitivity_lib_nonE.parquet`` (row,
lib_nonE, dpt, u), ``gene_split.csv``, ``gene_split_unmapped.csv``, ``gene_temporal.parquet`` (one row per E gene:
ensembl_id, symbol, set, is_tf, detect_frac, mean_log, r2_t, r2_t_unadjusted), ``hvg.txt``, ``hvg_plasmode.txt``,
``plasmode.parquet``, ``placebo.parquet``, ``halves/`` (design.json and one parquet + json per half; resumable),
``halves.parquet`` (kind, half_id, pair_id, row, dpt, u), ``halves_summary.csv``, ``donors.csv``,
``state_by_decile.csv``, ``tissue_by_decile.csv``, ``tissue_state_counts.csv``, ``diagnostics.json`` (no
run-specific values) and ``run_info.json`` (timings, git head); one row per lineage in
``common.TABLES/design_lineages.csv`` (design quantities and the extract and PRESPECIFIED identities; no run times).

    PYTHONPATH=src python -m sagmb.leadlag.pseudotime all                     # every lineage, then the table
    PYTHONPATH=src python -m sagmb.leadlag.pseudotime B_plasma                # one lineage (also mono_macro, AT2_AT1)
    PYTHONPATH=src python -m sagmb.leadlag.pseudotime tables                  # design_lineages.csv from stored outputs
    PYTHONPATH=src python -m sagmb.leadlag.pseudotime B_plasma --halves 4 --force-busy \
        --extract-dir <OUT_EXT>/extract/immune_subset_20000 --out <scratch>/pseudotime --tables-dir <scratch>/tables

Smoke runs on another extract (the 20k subset, a fixture) must name ``--out`` and ``--tables-dir`` outside the
defaults: a run whose extract is not ``OUT_EXT/extract/<dataset>`` of the lineage (or whose meta names another
dataset) is refused otherwise, and ``build_design_table`` refuses to write a row into ``common.TABLES`` unless its
extract is the canonical one, unchanged since the run, and its PRESPECIFIED hashes and module version are current.

Machine-load guard (``common.machine_status``): checked before each lineage and before each half; while busy it
polls every 60 s for at most ``--wait-busy MIN`` minutes (default 0, or ``SAGMB_WAIT_BUSY``), then exits 75
(stored halves are kept; a rerun resumes).  ``--force-busy`` or ``SAGMB_FORCE_BUSY=1`` (set by ``reproduce_all
--force-busy``) skips it.

Cost (smoke run, 2 threads): B_plasma on the 20k subset (2,439 cells, 8 halves) takes 9.5 s and 1.8 GB peak RSS;
R2_t takes about 2 s for 20k cells x 18k genes; one full-data DPT 3-4 s (numba JIT included), one half < 0.1 s.

Options: ``--no-halves``; ``--halves N`` (first N halves of the S-half design); ``--out DIR``; ``--tables-dir DIR``;
``--extract-dir DIR`` (the extract directory of one lineage's dataset); ``--force-busy``; ``--wait-busy MIN``;
``--restart-halves`` (discard stored halves whose fingerprint differs); ``--threads N``.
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
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from .. import common
from ..data import extracted, states

VERSION = "2"                    # part of the half-sample fingerprint; bump when a half's output changes meaning
LINEAGES = tuple(common.PRESPECIFIED["leadlag"]["lineages"])
# literal values of the PRESPECIFIED strings (tests/sagmb/test_pseudotime.py checks them against the text)
TISSUE_MIN_CELLS = 50
EXPRESSED_MIN_FRAC = 0.01
FORCED_REFERENCES = ("CollecTRI", "DoRothEA A/B", "TRRUST", "literature subset")
FORCED_DOROTHEA_LEVELS = ("A", "B")
LITERATURE_FILE = ("sp29", "directionality_results.csv")
LITERATURE_SHA256 = "7395e315daa03fc0a34164cb8208993866e3a12fea3f099e28a78d5bb4df0385"
SPLIT_PATTERN = ("O", "O2", "O", "E_extra")      # 1/2, 1/4, 1/4 within each decile of a seeded permutation
SPLIT_SETS = ("O", "O2", "E_extra", "E_forced", "excluded_class", "not_expressed")
EVAL_SETS = ("E_forced", "E_extra")
ROOT_JITTER_FRAC = 0.10
GAP_CELL_FRAC = 0.005
N_DECILES = 10
# temporal R2_t: PRESPECIFIED leadlag.temporal_r2 (tests/sagmb/test_pseudotime.py checks the literals against the text)
R2_BANDWIDTH = 0.05
R2_BINS = 400
R2_BACKFIT_ITERS = 10
SCREEN_DETECTION = common.PRESPECIFIED["leadlag"]["evaluability_screen"]["detection_primary"]
SCREEN_R2 = common.PRESPECIFIED["leadlag"]["evaluability_screen"]["r2_t_min"]
HALF_STATE_MIN = common.PRESPECIFIED["leadlag"]["half_state_min"]   # a half with fewer cells of a state is flagged
READ_WINDOW = 10_000             # rows of the extract read per contiguous request
POLL_SECONDS = 60.0
BUSY_EXIT = 75
DIAGNOSTICS = "diagnostics.json"
RUN_INFO = "run_info.json"


def _ll() -> dict:
    return common.PRESPECIFIED["leadlag"]


def _shared() -> dict:
    return common.PRESPECIFIED["shared"]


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
    """Largest interval between DPT order statistics holding fewer than ``frac`` of the cells, over the range.

    With m = ceil(frac * n) - 1 (the largest integer < frac * n), the gap is max_i (t_(i+m+1) - t_(i)): the open
    interval holds m cells.
    """
    t = np.sort(np.asarray(t, dtype=float)[np.isfinite(t)])
    n = t.size
    if n < 2 or t[-1] == t[0]:
        return float("nan")
    step = max(int(math.ceil(frac * n)) - 1, 0) + 1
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


def gene_split(genes: pd.DataFrame, detect, mean_log, forced: Mapping[str, str], lineage: str) -> pd.DataFrame:
    """PRESPECIFIED leadlag.gene_split: one row per extract gene with its set (``SPLIT_SETS``).

    Forced genes (the reference genes in ``forced`` and every Lambert TF, ``genes.is_tf``, via ``lambert_tf``) are
    ``E_forced`` (expressed or not).  Other genes: ``not_expressed`` below 1% detection, ``excluded_class`` for the
    classes of shared.universe_excluded_classes, otherwise split within deciles of mean log-expression (ordinal
    ranks, ties by Ensembl id): genes sorted by Ensembl id, a seeded permutation, labels O, O2, O, E_extra in turn.
    """
    g = genes[["col", "ensembl_id", "symbol", "gene_class", "is_tf"]].copy().reset_index(drop=True)
    g["gene_class"] = g["gene_class"].fillna("").astype(str)
    g["is_tf"] = g["is_tf"].astype(bool)
    g["detect_frac"] = np.asarray(detect, dtype=float)
    g["mean_log"] = np.asarray(mean_log, dtype=float)
    g["expressed"] = g["detect_frac"] >= EXPRESSED_MIN_FRAC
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
    dpt: np.ndarray
    u: np.ndarray
    root: int = -1
    n_root_candidates: int = 0
    hvg: list = field(default_factory=list)
    n_pcs: int = 0
    evals: list = field(default_factory=list)
    n_components: int = 0
    seconds: float = 0.0
    pcs: np.ndarray | None = None

    @property
    def finite(self) -> np.ndarray:
        return np.isfinite(self.dpt)

    @property
    def n_nonfinite(self) -> int:
        return int((~self.finite).sum())


def choose_root(pcs, root_mask, jitter_frac: float | None = None, rng: np.random.Generator | None = None
                ) -> tuple[int, int]:
    """Root cell (position) and the number of candidates: the root-state cell nearest the root-state centroid in
    PCA space (ties: lowest position) or, with ``jitter_frac``, a uniform draw among the ceil(frac * n_root)
    root-state cells nearest it."""
    idx = np.flatnonzero(np.asarray(root_mask, dtype=bool))
    if idx.size == 0:
        raise ValueError("no root-state cells")
    P = np.asarray(pcs, dtype=float)[idx]
    dist = np.sqrt(((P - P.mean(axis=0)) ** 2).sum(axis=1))
    order = np.lexsort((idx, dist))
    if jitter_frac is None:
        return int(idx[order[0]]), 1
    k = max(1, int(math.ceil(jitter_frac * idx.size)))
    return int(idx[order[int(rng.integers(k))]]), k


def _failed(n: int, why: str, t0: float) -> DPTRun:
    return DPTRun(why, np.full(n, np.nan), np.full(n, np.nan), seconds=time.perf_counter() - t0)


def run_dpt(x: sp.spmatrix, genes, root_mask, *, jitter_frac: float | None = None,
            root_rng: np.random.Generator | None = None, keep_pcs: bool = False) -> DPTRun:
    """PRESPECIFIED leadlag.dpt on one ordering matrix (cells x ordering genes, log1p_cp10k values).

    seurat HVGs among the given genes, zero-centred PCA (arpack, no scaling; PC signs fixed so the largest
    |loading| is positive), exact kNN (scanpy transformer 'sklearn' = brute force, k counting the cell itself),
    umap connectivities, diffusion map and DPT (scanpy).  ``root_rng`` with ``jitter_frac`` jitters the root.
    """
    import anndata as ad
    import scanpy as sc
    from scipy.sparse.csgraph import connected_components

    t0 = time.perf_counter()
    p = _ll()["dpt"]
    x = sp.csr_matrix(x, dtype=np.float32)
    n = x.shape[0]
    root_mask = np.asarray(root_mask, dtype=bool)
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
        root, n_cand = choose_root(pcs, root_mask, jitter_frac, root_rng)
        sc.pp.neighbors(b, n_neighbors=p["n_neighbors"], n_pcs=k, use_rep="X_pca", transformer="sklearn",
                        random_state=0)
        sc.tl.diffmap(b, n_comps=p["n_dcs"], random_state=0)
        b.uns["iroot"] = int(root)
        sc.tl.dpt(b, n_dcs=p["n_dcs"], n_branchings=p["n_branchings"])
    t = b.obs["dpt_pseudotime"].to_numpy(dtype=float)
    t[~np.isfinite(t)] = np.inf
    return DPTRun("ok", t, quantile_time(t), int(root), int(n_cand), list(b.var_names), k,
                  [float(v) for v in np.asarray(b.uns["diffmap_evals"])],
                  int(connected_components(b.obsp["connectivities"])[0]), time.perf_counter() - t0,
                  pcs if keep_pcs else None)


def placebo_orderings(pcs, lib, finite, lineage: str) -> tuple[pd.DataFrame, np.ndarray]:
    """PRESPECIFIED leadlag.placebo_orderings: u of 20 random unit projections of the PCs (stream
    ``leadlag.placebo.<lineage>.proj<jj>``) and of the library size, over the cells with a finite DPT."""
    po = _ll()["placebo_orderings"]
    pcs = np.asarray(pcs, dtype=float)
    finite = np.asarray(finite, dtype=bool)
    out, vecs = {}, []
    for j in range(int(po["random_projections"])):
        z = common.rng(f"leadlag.placebo.{lineage}.proj{j:02d}").standard_normal(pcs.shape[1])
        v = z / np.linalg.norm(z)
        s = pcs @ v
        s[~finite] = np.nan
        out[f"u_proj{j:02d}"] = quantile_time(s)
        vecs.append(v)
    if po["library_size_rank"]:
        lb = np.asarray(lib, dtype=float).copy()
        lb[~finite] = np.nan
        out["u_libsize"] = quantile_time(lb)
    return pd.DataFrame(out), np.array(vecs)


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


def extract_identity(dataset: str, extract_dir: Path | None = None) -> dict:
    """Identity of the extract a lineage reads: the dataset its meta names, whether it is the canonical
    ``OUT_EXT/extract/<dataset>`` of that dataset, and the SHA-256 of its extract_meta.json."""
    p = extracted.paths(dataset, extract_dir)
    if not p["meta"].exists():
        raise FileNotFoundError(f"no extract of {dataset} at {p['dir']}; run python -m sagmb.data.extract {dataset}")
    meta = json.loads(p["meta"].read_text())
    src = meta.get("source") if isinstance(meta.get("source"), dict) else {}
    return {"dataset": str(meta.get("dataset", "")),
            "canonical": bool(_same_path(p["dir"], canonical_extract_dir(dataset)) and meta.get("dataset") == dataset),
            "dir": _display(p["dir"]), "meta_sha256": common.sha256_file(p["meta"]),
            "status": meta.get("status"), "source": src.get("display_path"), "source_sha256": src.get("sha256"),
            "selection_sha256": (meta.get("selection") or {}).get("selection_sha256")}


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


def _fingerprint(lineage: str, xO: sp.csr_matrix, prim: pd.DataFrame, O_ids) -> str:
    """Identity of everything a half-sample depends on (ordering matrix, cells, donors, states, genes, protocol)."""
    h = hashlib.sha256()
    h.update(common.canonical_json({"version": VERSION, "lineage": lineage, "seed": common.SEED,
                                    "leadlag": common.prespecified_hash(["leadlag"]),
                                    "O": list(map(str, O_ids))}).encode())
    xO = sp.csr_matrix(xO)
    for arr in (xO.indptr.astype(np.int64), xO.indices.astype(np.int32), xO.data.astype(np.float32),
                prim["row"].to_numpy(np.int64)):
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


def two_gene_violations(d: Path) -> list[str]:
    """Signs of a statistic of two genes in a lineage's outputs (empty if none).

    A table may name genes in one column kind only (no pair columns, no association-like column names), one gene
    per row; a gene list (``*.txt``) holds each gene once.  Spearman correlations between orderings and Cramer's V
    of labels are not gene statistics.
    """
    import pyarrow.parquet as pq
    out = []
    root = Path(d)
    for p in sorted(list(root.rglob("*.parquet")) + list(root.rglob("*.csv"))):
        cols = list(pq.read_schema(p).names) if p.suffix == ".parquet" else list(pd.read_csv(p, nrows=0).columns)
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


def _half_paths(hdir: Path, kind: str, half_id: int) -> tuple[Path, Path]:
    stem = f"{kind}_h{half_id:03d}"
    return hdir / f"{stem}.parquet", hdir / f"{stem}.json"


def prepare_halves_dir(hdir: Path, rec: dict, restart: bool, log: Callable[[str], None] = _log) -> None:
    """Check stored halves against the design record (fingerprint); discard them only with ``restart``."""
    dfile = hdir / "design.json"
    if dfile.exists():
        old = json.loads(dfile.read_text())
        if old != json.loads(json.dumps(rec, default=str)):
            if not restart:
                raise RuntimeError(f"{hdir}: stored half-samples were made from other inputs or another design "
                                   f"(fingerprint {str(old.get('fingerprint'))[:12]} != {rec['fingerprint'][:12]}); "
                                   "rerun with --restart-halves to discard them")
            log(f"discarding stored half-samples in {hdir} (--restart-halves)")
            shutil.rmtree(hdir)
    common.ensure_dir(hdir)
    if not dfile.exists():
        common.write_json(rec, dfile)


HALF_DESIGN_KEYS = ("n_by_state", "state_min", "state_flag", "kish_donors")


def run_halves(lineage: str, hdir: Path, design: dict, xO: sp.csr_matrix, O_ids, prim: pd.DataFrame,
               root_mask: np.ndarray, full_u: np.ndarray, n_limit: int, force_busy: bool = False,
               wait_busy: float = 0.0, log: Callable[[str], None] = _log) -> list[dict]:
    """Run (or load) the first ``n_limit`` halves of each kind; return their records."""
    rows = prim["row"].to_numpy(np.int64)
    recs = []
    for kind in ("donor", "cell"):
        for r in design.get(kind, []):
            if r["half_id"] >= n_limit:
                continue
            pq_, js = _half_paths(hdir, kind, r["half_id"])
            if pq_.exists() and js.exists():
                recs.append(json.loads(js.read_text()))
                continue
            wait_for_machine(force_busy, log, wait_busy)
            idx = r["idx"]
            rr = common.rng(f"leadlag.half_root.{lineage}.{kind}.h{r['half_id']:03d}")
            res = run_dpt(xO[idx], O_ids, root_mask[idx], jitter_frac=ROOT_JITTER_FRAC, root_rng=rr)
            _write_parquet(pd.DataFrame({"kind": kind, "half_id": np.int32(r["half_id"]),
                                         "pair_id": np.int32(r["pair_id"]), "row": rows[idx], "dpt": res.dpt,
                                         "u": res.u}), pq_)
            rec = {"kind": kind, "half_id": int(r["half_id"]), "pair_id": int(r["pair_id"]), "side": r["side"],
                   "n_donors": int(r["n_donors"]), "n_cells": int(idx.size),
                   **{k: r[k] for k in HALF_DESIGN_KEYS},
                   "status": res.status, "n_nonfinite": res.n_nonfinite if res.status == "ok" else int(idx.size),
                   "root_row": int(rows[idx][res.root]) if res.root >= 0 else -1,
                   "n_root_candidates": res.n_root_candidates, "n_hvg": len(res.hvg), "n_pcs": res.n_pcs,
                   "n_components": res.n_components, "spearman_full": _spearman(res.u, full_u[idx]),
                   "seconds": round(res.seconds, 3)}
            if kind == "donor":
                rec["donors"] = r["donors"]
            common.write_json(rec, js)
            log(f"{lineage} {kind} half {r['half_id']:03d}: {idx.size} cells, {res.status}, spearman with full "
                f"{rec['spearman_full']:.3f}, {res.seconds:.1f} s")
            recs.append(rec)
    return recs


def _assemble_halves(d: Path, hdir: Path, recs: list[dict]) -> None:
    parts = [pd.read_parquet(_half_paths(hdir, r["kind"], r["half_id"])[0]) for r in recs]
    if parts:
        _write_parquet(pd.concat(parts, ignore_index=True), d / "halves.parquet")
        summ = pd.DataFrame([{k: v for k, v in r.items() if k not in ("donors", "seconds", "n_by_state")}
                             | {"cells_by_state": ";".join(f"{s}={n}" for s, n in r["n_by_state"].items()),
                                "donors": ";".join(r.get("donors", []))} for r in recs])
        _write_csv(summ, d / "halves_summary.csv")
    else:
        for f in ("halves.parquet", "halves_summary.csv"):
            (d / f).unlink(missing_ok=True)


def _half_summary(recs: list[dict], design: dict, n_limit: int) -> dict:
    """Per kind: design size, halves run, Spearman with the full u (halves run), and the design quantities of the
    whole design (states flagged, Kish effective donors), which do not depend on ``n_limit``."""
    out = {}
    for kind in ("donor", "cell"):
        if kind not in design:
            continue
        rk = [r for r in recs if r["kind"] == kind]
        sp_ = np.array([r["spearman_full"] for r in rk if r["status"] == "ok"], dtype=float)
        kish = np.array([r["kish_donors"] for r in design[kind]], dtype=float)
        out[kind] = {"n_design": len(design[kind]), "n_target": int(min(n_limit, len(design[kind]))),
                     "n_done": len(rk), "n_failed": int(sum(r["status"] != "ok" for r in rk)),
                     "n_nonfinite_total": int(sum(r["n_nonfinite"] for r in rk)),
                     "spearman_min": _nanq(sp_, 0.0), "spearman_q05": _nanq(sp_, 0.05),
                     "spearman_median": _nanq(sp_, 0.5),
                     "n_state_flagged_design": int(sum(r["state_flag"] for r in design[kind])),
                     "n_state_flagged_done": int(sum(r["state_flag"] for r in rk)),
                     "state_min_design": int(min(r["state_min"] for r in design[kind])) if design[kind] else None,
                     "kish_donors_min": _nanq(kish, 0.0), "kish_donors_median": _nanq(kish, 0.5)}
    return out


# ----------------------------------------------------------------------------
# One lineage
# ----------------------------------------------------------------------------


def _cells_frame(df: pd.DataFrame, res: DPTRun, root_state: str, sensitivity: bool = False) -> pd.DataFrame:
    out = df[["row", "observation_joinid", "donor", "tissue", "state", "lib_decontx_nondom"]].copy()
    out["dpt"] = res.dpt
    out["u"] = res.u
    out["finite"] = res.finite
    out["is_root"] = np.arange(len(df)) == res.root
    out["root_state"] = (df["state"] == root_state).to_numpy()
    if sensitivity:
        out["ordering"] = "sensitivity_all_tissues"
    return out


def _run_summary(res: DPTRun, df: pd.DataFrame) -> dict:
    root = int(res.root)
    return {"status": res.status, "n_cells": int(len(df)), "n_nonfinite": res.n_nonfinite, "n_hvg": len(res.hvg),
            "n_pcs": res.n_pcs, "n_components": res.n_components, "diffmap_evals": res.evals,
            "root_row": int(df["row"].iloc[root]) if root >= 0 else -1,
            "root_observation_joinid": str(df["observation_joinid"].iloc[root]) if root >= 0 else "",
            "gap": gap_statistic(res.dpt)}


def _screen_counts(gt: pd.DataFrame) -> dict:
    det = gt["detect_frac"] >= SCREEN_DETECTION
    scr = det & (gt["r2_t"] >= SCREEN_R2)
    tf = gt["is_tf"].astype(bool)
    return {"n_genes": int(len(gt)), "n_detect10": int(det.sum()), "n_screen": int(scr.sum()),
            "n_tf": int(tf.sum()), "n_tf_detect10": int((det & tf).sum()), "n_tf_screen": int((scr & tf).sum()),
            "r2_t_median_detect10": _nanq(gt.loc[det, "r2_t"], 0.5),
            "r2_t_q90_detect10": _nanq(gt.loc[det, "r2_t"], 0.9),
            "n_r2_nan": int(gt["r2_t"].isna().sum())}


def run_lineage(lineage: str, *, extract_dir: Path | None = None, out: Path | None = None,
                n_halves: int | None = None, no_halves: bool = False, force_busy: bool = False,
                wait_busy: float = 0.0, restart_halves: bool = False, forced: Mapping[str, str] | None = None,
                log: Callable[[str], None] = _log) -> dict:
    """Every step of the module for one lineage; returns the diagnostics (also written to diagnostics.json).

    ``out`` is the output root (default ``common.OUT/pseudotime``; required for a non-canonical extract).  The
    design table is written by ``build_design_table``.
    """
    if lineage not in LINEAGES:
        raise ValueError(f"unknown lineage {lineage!r}; one of {LINEAGES}")
    ll = _ll()
    spec = ll["lineages"][lineage]
    dataset = spec["dataset"]
    ident = extract_identity(dataset, extract_dir)
    check_targets(ident, out)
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

    # (2) counts and expression of the primary cells
    t0 = time.perf_counter()
    Y_all = read_lineage_counts(dataset, lin_all["row"], extract_dir)
    lib_all = lin_all["lib_decontx_nondom"].to_numpy(float)
    x = extracted.log1p_cp10k(Y_all if pmask.all() else Y_all[pmask], lib_all[pmask])
    t_read = time.perf_counter() - t0

    # (3) gene split (per-gene marginals only)
    detect = np.asarray((x > 0).sum(axis=0)).ravel() / x.shape[0]
    mean_log = np.asarray(x.sum(axis=0, dtype=np.float64)).ravel() / x.shape[0]
    unmapped = pd.DataFrame(columns=["symbol", "references", "reason"])
    if forced is None:
        forced, unmapped = forced_genes(genes)
    split = gene_split(genes, detect, mean_log, forced, lineage)
    _write_csv(split, d / "gene_split.csv")
    _write_csv(unmapped, d / "gene_split_unmapped.csv")
    O = split[split["set"] == "O"].sort_values("col")
    O2 = split[split["set"] == "O2"].sort_values("col")
    O_cols, O2_cols = O["col"].to_numpy(np.int64), O2["col"].to_numpy(np.int64)
    O_ids, O2_ids = O["ensembl_id"].tolist(), O2["ensembl_id"].tolist()
    xO, xO2 = x[:, O_cols].tocsr(), x[:, O2_cols].tocsr()
    e_set = split["set"].isin(EVAL_SETS).to_numpy()
    # ordering library without the evaluation genes (sensitivity; per-cell sums, the classes of lib_*_nondom)
    lib_E_all = Y_all @ (e_set & (split["gene_class"] == "").to_numpy()).astype(np.float64)
    YO_all = Y_all[:, O_cols].tocsr()
    del Y_all
    lib_nonE_all = lib_all - lib_E_all
    if np.any(lib_nonE_all < 0):
        raise RuntimeError(f"{lineage}: lib_decontx_nondom is below the non-dominant E-gene counts of some cells")
    root_state = spec["root"]
    root_mask = (prim["state"] == root_state).to_numpy()
    log(f"{lineage}: gene split O {len(O_ids)}, O2 {len(O2_ids)}, E_extra {(split['set'] == 'E_extra').sum()}, "
        f"E_forced expressed {(split['forced'] & split['expressed']).sum()}")

    # (4) DPT on O
    full = run_dpt(xO, O_ids, root_mask, keep_pcs=True)
    if full.status != "ok":
        raise RuntimeError(f"{lineage}: full-data DPT failed ({full.status})")
    log(f"{lineage}: full-data DPT {full.seconds:.1f} s, {full.n_nonfinite} non-finite, {len(full.hvg)} HVGs")
    cells_out = _cells_frame(prim, full, root_state)
    _write_parquet(cells_out, d / "cells.parquet")
    _write_lines(full.hvg, d / "hvg.txt")
    u = full.u

    # (5) temporal R2_t of every evaluation gene (one gene at a time) on the full-data u
    t0 = time.perf_counter()
    E = split[e_set].sort_values("col")
    r2a, r2u, n_r2 = temporal_r2(x, u, prim["donor"], cols=E["col"].to_numpy(np.int64))
    del x
    gt = E[["ensembl_id", "symbol", "set", "is_tf", "detect_frac", "mean_log"]].reset_index(drop=True)
    gt["r2_t"] = r2a
    gt["r2_t_unadjusted"] = r2u
    _write_parquet(gt, d / "gene_temporal.parquet")
    t_r2 = time.perf_counter() - t0

    # (6) plasmode ordering on O2
    plas = run_dpt(xO2, O2_ids, root_mask)
    log(f"{lineage}: plasmode DPT {plas.seconds:.1f} s, status {plas.status}")
    _write_parquet(pd.DataFrame({"row": prim["row"].to_numpy(), "dpt": plas.dpt, "u": plas.u}), d / "plasmode.parquet")
    _write_lines(plas.hvg, d / "hvg_plasmode.txt")

    # (7) placebo orderings
    plac, vecs = placebo_orderings(full.pcs, prim["lib_decontx_nondom"].to_numpy(), full.finite, lineage)
    plac.insert(0, "row", prim["row"].to_numpy())
    _write_parquet(plac, d / "placebo.parquet")

    # (8) sensitivity orderings (full-data DPT only): all tissues, and the library without the E genes
    sens = None
    sens_file = d / "cells_all_tissues.parquet"
    if dropped:
        root_all = (lin_all["state"] == root_state).to_numpy()
        sens = run_dpt(extracted.log1p_cp10k(YO_all, lib_all), O_ids, root_all)
        _write_parquet(_cells_frame(lin_all, sens, root_state, sensitivity=True), sens_file)
        log(f"{lineage}: all-tissues sensitivity DPT {sens.seconds:.1f} s, status {sens.status}")
    elif sens_file.exists():
        sens_file.unlink()
    YO = YO_all if pmask.all() else YO_all[pmask]
    del YO_all
    lib_p, lib_nonE = lib_all[pmask], lib_nonE_all[pmask]
    okL = lib_nonE > 0
    resL = run_dpt(extracted.log1p_cp10k(YO[okL], lib_nonE[okL]), O_ids, root_mask[okL])
    dptL, uL = np.full(len(prim), np.nan), np.full(len(prim), np.nan)
    dptL[okL], uL[okL] = resL.dpt, resL.u
    _write_parquet(pd.DataFrame({"row": prim["row"].to_numpy(), "lib_nonE": lib_nonE, "dpt": dptL, "u": uL}),
                   d / "sensitivity_lib_nonE.parquet")
    log(f"{lineage}: lib_nonE sensitivity DPT {resL.seconds:.1f} s, status {resL.status}")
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
    diag = {
        "lineage": lineage, "dataset": dataset, "role": spec["role"], "states": spec["states"], "root": root_state,
        "version": VERSION, "prespecified_leadlag_sha256": common.prespecified_hash(["leadlag"]),
        "prespecified_shared_sha256": common.prespecified_hash(["shared"]),
        "extract": ident,
        "selection": sel | {"tissues_kept": kept, "tissues_dropped": dropped, "n_cells": int(len(prim))},
        "cells": {"n_cells": int(len(prim)), "n_donors": int(prim["donor"].nunique()),
                  "kish_donors": kish_n(prim["donor"]), "top_donor_share": float(don_counts.iloc[0] / len(prim)),
                  "n_tissues": len(kept), "n_states": int(prim["state"].nunique()),
                  "by_state": {k: int(v) for k, v in prim["state"].value_counts().sort_index().items()},
                  "by_tissue": {k: int(v) for k, v in prim["tissue"].value_counts().sort_index().items()},
                  "n_root_state": int(root_mask.sum())},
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
                  "hvg_n": int(ll["dpt"]["hvg_n"]), "n_hvg": len(full.hvg),
                  "hvg_all_of_ordering_set": bool(len(O_ids) <= int(ll["dpt"]["hvg_n"]))},
        "full": _run_summary(full, prim) | {
            "gap_flag": bool(gap_statistic(full.dpt) > float(ll["gap_flag"])),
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
                    "vectors": vecs.round(8).tolist()},
        "sensitivity_all_tissues": None if sens is None else _run_summary(sens, lin_all) | {
            "spearman_with_full_shared_cells": _spearman(sens.u[pmask], u)},
        "sensitivity_lib_nonE": _run_summary(resL, prim[okL].reset_index(drop=True)) | {
            "n_lib_nonE_nonpositive": int((~okL).sum()), "spearman_with_full": _spearman(uL, u),
            "lib_E_share_median": _nanq(e_share, 0.5), "lib_E_share_q90": _nanq(e_share, 0.9)},
        "donor_rule": rule,
        "donor_coverage": {"median": float(dtab["coverage_deciles"].median()) if len(dtab) else None,
                           "n_full_coverage": int((dtab["coverage_deciles"] == 1).sum())},
    }
    run_info = {"lineage": lineage, "git_head": common.git_head(),
                "timing": {"read_seconds": round(t_read, 3), "r2_seconds": round(t_r2, 3),
                           "dpt_seconds": {"full": round(full.seconds, 3), "plasmode": round(plas.seconds, 3),
                                           "sensitivity_all_tissues": None if sens is None else round(sens.seconds, 3),
                                           "sensitivity_lib_nonE": round(resL.seconds, 3)}}}

    # (9) half-samples
    n_limit = int(ll["half_samples"]["S"]) if n_halves is None else int(n_halves)
    hdir = d / "halves"
    design = half_design(lineage, prim, fallback=not rule["pass"])
    rec = _design_record(design, prim, _fingerprint(lineage, xO, prim, O_ids))
    if no_halves:
        recs = []
        if (hdir / "design.json").exists() and json.loads((hdir / "design.json").read_text()) == \
                json.loads(json.dumps(rec, default=str)):
            for kind in ("donor", "cell"):
                for r in design.get(kind, []):
                    js = _half_paths(hdir, kind, r["half_id"])[1]
                    if js.exists():
                        recs.append(json.loads(js.read_text()))
        diag["halves"] = {"run": False} | _half_summary(recs, design, n_limit)
    else:
        prepare_halves_dir(hdir, rec, restart_halves, log)
        recs = run_halves(lineage, hdir, design, xO, O_ids, prim, root_mask, u, n_limit, force_busy, wait_busy, log)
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
    "extract_dataset", "extract_canonical", "extract_meta_sha256", "prespecified_leadlag_sha256",
    "prespecified_shared_sha256", "version",
]


def design_row(diag: dict) -> dict:
    c, g, f, h = diag["cells"], diag["genes"], diag["full"], diag.get("halves", {})
    hd, hc = h.get("donor", {}), h.get("cell", {})
    sens = diag.get("sensitivity_all_tissues") or {}
    sl, tr, ex_ = diag["sensitivity_lib_nonE"], diag["temporal_r2"], diag["extract"]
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
        "libsize_placebo_spearman": diag["placebo"]["spearman_with_full"].get("u_libsize"),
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
        "extract_dataset": ex_["dataset"], "extract_canonical": ex_["canonical"],
        "extract_meta_sha256": ex_["meta_sha256"], "prespecified_leadlag_sha256": diag["prespecified_leadlag_sha256"],
        "prespecified_shared_sha256": diag["prespecified_shared_sha256"], "version": diag["version"],
    }


def diagnostics_problems(diag: dict, lineage: str, canonical: bool) -> list[str]:
    """Why a lineage's stored diagnostics may not enter the design table (empty list: it may).

    Always: the lineage, the module version and the PRESPECIFIED leadlag and shared hashes must be current.  For
    the committed table (``canonical``): the extract must be the canonical one of the lineage's dataset and, when
    that extract is present, unchanged since the run (SHA-256 of its extract_meta.json).
    """
    p = []
    spec = _ll()["lineages"][lineage]
    if diag.get("lineage") != lineage:
        p.append(f"diagnostics of lineage {diag.get('lineage')!r}")
    if str(diag.get("version")) != VERSION:
        p.append(f"module version {diag.get('version')!r} != {VERSION!r}")
    for sec in ("leadlag", "shared"):
        if diag.get(f"prespecified_{sec}_sha256") != common.prespecified_hash([sec]):
            p.append(f"PRESPECIFIED {sec} changed since the run")
    ex_ = diag.get("extract") or {}
    if canonical:
        if ex_.get("dataset") != spec["dataset"] or not ex_.get("canonical"):
            p.append(f"extract {ex_.get('dir')!r} (dataset {ex_.get('dataset')!r}) is not the canonical extract of "
                     f"{spec['dataset']}")
        else:
            meta = extracted.paths(spec["dataset"])["meta"]
            if meta.exists() and common.sha256_file(meta) != ex_.get("meta_sha256"):
                p.append(f"the canonical {spec['dataset']} extract changed since the run (extract_meta.json differs)")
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
    ap.add_argument("--restart-halves", action="store_true", help="discard stored halves of other inputs")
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
            ident = extract_identity(_ll()["lineages"][lin]["dataset"], a.extract_dir)
        except FileNotFoundError as e:
            print(f"[pseudotime] {lin}: {e}", file=sys.stderr, flush=True)
            return 1
        try:
            check_targets(ident, a.out, a.tables_dir, check_tables=True)
        except ValueError as e:
            ap.error(f"{lin}: {e}")
    for v in common.THREAD_VARS:
        os.environ.setdefault(v, str(a.threads))
    limit_threads(a.threads)
    force_busy = bool(a.force_busy or env_force_busy())
    wait_busy = env_wait_busy() if a.wait_busy is None else max(float(a.wait_busy), 0.0)
    try:
        for lin in targets:
            run_lineage(lin, extract_dir=a.extract_dir, out=a.out, n_halves=a.halves, no_halves=a.no_halves,
                        force_busy=force_busy, wait_busy=wait_busy, restart_halves=a.restart_halves)
    except MachineBusy as e:
        print(f"[pseudotime] {e}", file=sys.stderr, flush=True)
        return BUSY_EXIT
    build_design_table(out=a.out, tables_dir=a.tables_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
