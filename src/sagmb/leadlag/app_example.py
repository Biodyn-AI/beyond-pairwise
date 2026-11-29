"""The real-data example of the lead-lag component: the B cell to plasma cell lineage of the immune data.

A faithful smaller version of the lead-lag application of ``PRESPECIFIED['leadlag']``, computed from the
internal-disk copies of the pseudotime stage and of the pinned screened counts only (no ``.h5ad`` file, no external
drive).  The settings are those of the committed simulation rule outcomes (``sim_leadlag_switch_outcomes.csv``):
the lag window ``app.leadlag_lambda`` (0.10; windows 0.05 and 0.20 as robustness), per-pair calls in B_plasma
(``app.leadlag_m7_calls``) and the rank-based statistic theta_S tested (``app.leadlag_theta_s_role``); the module
reads them from that table and refuses to run when the table says otherwise than it can follow.

What is computed per lineage (keys of ``PRESPECIFIED['leadlag']`` in brackets):

* the evaluated pair set E2 [``pair_sets``, ``shared.edge_sets``]: the CollecTRI non-complex pairs with a Lambert
  TF, TF != target, both genes outside ``shared.universe_excluded_classes`` and both passing the evaluability
  screen on the lineage's cells (detection >= 0.10 in integer counts, R2_t >= 0.01) [``evaluability_screen``];
  the counts of every step and of the pairs that fail (by reason) are kept.  The reference sensitivities
  (DoRothEA A/B without co-expression evidence, TRRUST v2) and the detection-0.05 screen are built the same way.
  Departure: the dataset universe U (a gene list of the marginals stage, not on the internal copies) is not
  applied; the rebuild is compared with the committed count of ``design_edge_sets.csv``.
* the curves [``curves``], theta_P and theta_S [``theta_p``, ``theta_s``], the monotonicity class
  [``monotonicity_class``], the half-rise position, the peak lag and Delta_half [``secondary_estimands``] on the
  full-data u of the pseudotime stage, at h = 0.05 and the three windows;
* M7 on the 200 stored donor halves of the pseudotime stage (their own u; no DPT is re-run), M8 for the landmark
  pairs and M9 for the pairs with two monotone genes [``m7``], with BH calls at q = 0.05 within the lineage where
  the rule outcomes allow them; the bandwidth variants 0.025 and 0.10 and the unadjusted curves as sensitivities;
* the matched controls (m = 3) and decoy TFs (r = 3) [``matching``, ``control_pools``] and M10 [``m10``]: T with
  B = 10,000 gene-level permutations and the pigeonhole interval (B = 2,000), Theta_TF and Theta_decoy, at the
  three windows and the bandwidths 0.025 and 0.10 [``robustness_core_set`` (i), (ii)]; the reference sensitivities,
  the detection-0.05 screen and the half-rise control sensitivity [``sensitivities``]; Holm over the lineages run
  [``confirmatory``];
* the naive comparators on the same pairs [``naive_methods``]: M1 (legacy replica, B = 500), M3 (B = 200), M4
  (B = 500), M5z (B = 500), M6 (B = 200) and M13 (LEAP-style, B = 200);
* the placebo orderings [``placebo_orderings``, ``placebo_reporting``, ``placebo_details``]: the 20 stored two-group
  orderings (M1, M3, M7 against theta_expected and against 0, M10, and M13 on the first ``N_M13_PLACEBO`` of them),
  the 20 stored random projections and the library-size placebo (M1, M3, M7 and M10 call rates), and up to 980
  further two-group draws for M10 alone with Besag-Clifford stopping (h = 20, B_max = 9,999).

Randomness comes only from ``common.rng(label)`` with labels starting ``app.leadlag.`` (``LABEL``); a method that
is split over blocks of pairs takes a fresh generator from the same label for every block, so that every block
sees the same permutations and the result equals the unsplit call.

Command line (run from ``repo/`` with ``PYTHONPATH=src``)::

    python -m sagmb.leadlag.app_example run [--lineage B_plasma] [--parts primary placebo extra] [--force]
    python -m sagmb.leadlag.app_example tables

``run`` writes raw results under ``outputs/sagmb/app/leadlag_example/<lineage>/`` (each part to its own files, a
part whose files exist is skipped unless ``--force``; the extra two-group draws resume by chunk); ``tables`` writes
``data/sagmb/tables/app_leadlag_*.csv`` from those files.  ``--quick`` (tests and timing probes) runs everything
with small B, few halves and few placebos into another folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from sagmb import common
from sagmb.data import extracted, inputs, pinning
from sagmb.data import marginals as mg
from sagmb.leadlag import curves as cv
from sagmb.leadlag import halfsample as hs
from sagmb.leadlag import m10, matching, naive
from sagmb.leadlag import pipeline as pl
from sagmb.leadlag import pseudotime as ptime
from sagmb.leadlag import theta as th

PRE = common.PRESPECIFIED
LL = PRE["leadlag"]
LABEL = "app.leadlag"
LINEAGES = ("B_plasma", "mono_macro")
OUT_DIR = common.OUT / "app" / "leadlag_example"
QUICK_DIR = common.OUT / "app" / "leadlag_example_quick"
TABLE_PREFIX = "app_leadlag_"
SWITCH_TABLE = common.TABLES / "sim_leadlag_switch_outcomes.csv"

ALPHA = float(PRE["shared"]["alpha"])
Q_BH = hs.Q_BH
WINDOWS = th.LAMBDAS                                    # 0.05, 0.10, 0.20
H = cv.BANDWIDTH                                        # 0.05
H_VARIANTS = (0.025, 0.10)                              # robustness_core_set (i)
DETECTION = float(LL["evaluability_screen"]["detection_primary"])
DETECTION_SENS = float(LL["evaluability_screen"]["detection_sensitivity"])
R2_MIN = float(LL["evaluability_screen"]["r2_t_min"])
EXCLUDED_CLASSES = tuple(PRE["shared"]["universe_excluded_classes"])
M_CONTROLS, R_DECOYS = matching.M_CONTROLS, matching.R_DECOYS
B_PERM, B_BOOT = m10.B_PERMUTATION, m10.B_BOOTSTRAP     # 10,000 and 2,000
B_EXTRA_MAX, H_STOP = 9_999, m10.H_STOP                 # placebo_details (iv): Besag-Clifford on draws 0020-0999
N_REORDER = 100                                         # placebo_details (iii)
N_TWO_GROUP, N_PROJ = 20, int(LL["placebo_orderings"]["random_projections"])
N_EXTRA = 980                                           # draws 0020-0999
N_M13_PLACEBO = 5                                       # M13 on the first 5 stored two-group orderings (departure)
EXTRA_CHUNK = 20
PAIR_BLOCK = 1000                                       # pairs per block of M1 and M13 (memory)


@dataclass(frozen=True)
class Budget:
    """Draws and sizes of one run: the application's (``FULL``) or a quick probe's (``QUICK``)."""
    b_perm: int = B_PERM
    b_boot: int = B_BOOT
    b_m1: int = naive.B_M1
    b_m3: int = naive.B_M3
    b_m4: int = naive.B_M4
    b_m5z: int = naive.B_M5Z
    b_m6: int = naive.B_M6
    b_m13: int = naive.B_M13
    n_halves: int | None = None                         # None: every stored half
    n_two_group: int = N_TWO_GROUP
    n_proj: int = N_PROJ
    n_m13_placebo: int = N_M13_PLACEBO
    n_reorder: int = N_REORDER
    n_extra: int = N_EXTRA
    b_extra: int = B_EXTRA_MAX


FULL = Budget()
QUICK = Budget(b_perm=199, b_boot=99, b_m1=19, b_m3=9, b_m4=19, b_m5z=19, b_m6=9, b_m13=9, n_halves=10,
               n_two_group=2, n_proj=2, n_m13_placebo=1, n_reorder=3, n_extra=4, b_extra=199)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rng(*parts) -> np.random.Generator:
    """The generator of one draw family: ``common.rng('app.leadlag.<parts joined by .>')``."""
    return common.rng(".".join((LABEL,) + tuple(str(p) for p in parts)))


# ----------------------------------------------------------------------------
# Settings from the committed rule outcomes
# ----------------------------------------------------------------------------


def rule_outcomes(path: Path = SWITCH_TABLE) -> dict:
    """``{'lambda': float, 'm7_calls': {lineage: 'calls'|'descriptive'}, 'theta_s_role': {...}}`` from the entry
    rows and clause (i) of the committed switch outcomes (rule entries 4, 5 and 6)."""
    t = pd.read_csv(path)
    t = t[t["outcome"] == "evaluated"]
    lam = t[(t["entry"] == 4) & (t["clause"] == "entry")]["value"]
    calls = t[(t["entry"] == 5) & (t["clause"] == "entry")]
    passes = t[(t["entry"] == 5) & (t["clause"] == "(i)")].set_index("candidate")["pass"]
    srole = t[(t["entry"] == 6) & (t["clause"] == "entry")]
    if lam.size != 1 or calls.empty or srole.empty:
        raise ValueError(f"{path.name}: the entry rows of rules 4, 5 and 6 are missing")
    m7 = {lin: "descriptive" for lin in LL["lineages"]}
    for _, row in calls.iterrows():
        m7[str(row["candidate"])] = str(row["value"])
    for lin, ok in passes.items():
        if str(ok) != "pass":
            m7[str(lin)] = "descriptive"
    role = {lin: "descriptive" for lin in LL["lineages"]}
    for _, row in srole.iterrows():
        role[str(row["candidate"])] = str(row["value"]) if m7.get(str(row["candidate"])) == "calls" else \
            "descriptive"
    return {"lambda": float(lam.iloc[0]), "m7_calls": m7, "theta_s_role": role}


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class Lineage:
    """The data of one lineage as the analysis reads it.  Cells in the row order of the pseudotime stage's
    ``cells.parquet`` (the column order of the pinned counts): ``donor`` (codes in sorted donor-name order),
    ``u`` (the full-data quantile time), ``dpt``, ``root`` (root-state cells), ``state`` (labels), ``tissue``,
    ``lib``; ``X`` (cells x pinned genes, CSR float32): x = log1p(1e4 Y / lib_decontx_nondom); ``genes`` (one row
    per column of X): ensembl_id, symbol, is_tf, gene_class, n_nonzero, n_cells, detect_frac, mean_log, r2_t (the
    stage's donor-adjusted R2_t); ``gene_split``: the stage's whole gene table; ``inputs``: file -> SHA-256."""
    name: str
    cells: pd.DataFrame
    donor: np.ndarray
    donor_names: np.ndarray
    u: np.ndarray
    dpt: np.ndarray
    root: np.ndarray
    state: np.ndarray
    states: list
    X: sp.csr_matrix
    genes: pd.DataFrame
    gene_split: pd.DataFrame
    r2_all: pd.Series
    pt_dir: Path
    inputs: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.u.size)


def load(lineage: str) -> Lineage:
    """Read the internal copies of one lineage, each pinned file through ``pinning.pinned_path`` (its identity is
    checked against ``sim_design_inputs.csv``)."""
    pt_dir = common.OUT / "pseudotime" / lineage
    pin_dir = common.OUT / "pinned" / lineage
    rec = {}

    def pinned(p: Path) -> Path:
        q = pinning.pinned_path(p)
        rec[str(p.relative_to(common.OUT))] = "pinned"
        return q

    cells = pd.read_parquet(pinned(pt_dir / "cells.parquet"))
    gs = pd.read_csv(pinned(pt_dir / "gene_split.csv"))
    gt = pd.read_parquet(pinned(pt_dir / "gene_temporal.parquet"))
    gidx = pd.read_parquet(pinned(pin_dir / "genes_screened_E.parquet"))
    Y = extracted.read_counts(lineage, "decontx", path=pinned(pin_dir / "counts_decontx_screened_E.h5"))
    if Y.shape != (len(gidx), len(cells)):
        raise ValueError(f"{lineage}: the count copy has shape {Y.shape}, not genes x cells")
    lib = cells["lib_decontx_nondom"].to_numpy(float)
    X = pl.evaluation_expression(sp.csr_matrix(Y.T), lib)
    del Y
    if not cells["finite"].all():
        raise ValueError(f"{lineage}: cells without a finite u; the analysis expects none")
    names, donor = np.unique(cells["donor"].astype(str).to_numpy(), return_inverse=True)
    g = gidx[["ensembl_id"]].merge(gs[["ensembl_id", "symbol", "is_tf", "gene_class", "n_nonzero", "n_cells",
                                        "detect_frac", "mean_log", "set"]], how="left", on="ensembl_id")
    g = g.merge(gt[["ensembl_id", "r2_t", "r2_t_unadjusted"]], how="left", on="ensembl_id")
    if g["symbol"].isna().any() or g["r2_t"].isna().any() or len(g) != len(gidx):
        raise ValueError(f"{lineage}: a pinned gene has no row in gene_split.csv or gene_temporal.parquet")
    g["gene_class"] = g["gene_class"].fillna("").astype(str)
    states = list(LL["lineages"][lineage]["states"])
    return Lineage(name=lineage, cells=cells, donor=donor.astype(np.int64), donor_names=names,
                   u=cells["u"].to_numpy(float), dpt=cells["dpt"].to_numpy(float),
                   root=cells["root_state"].to_numpy(bool), state=cells["state"].astype(str).to_numpy(),
                   states=states, X=X, genes=g, gene_split=gs,
                   r2_all=gt.drop_duplicates("ensembl_id").set_index("ensembl_id")["r2_t"], pt_dir=pt_dir, inputs=rec)


# ----------------------------------------------------------------------------
# Pair sets
# ----------------------------------------------------------------------------

REFERENCES = ("collectri", "dorothea_ab", "trrust")


def reference_symbol_pairs(name: str) -> pd.DataFrame:
    """Unique upper-case symbol pairs ``tf_symbol``, ``target_symbol`` of one reference, with ``sign`` for
    CollecTRI (-1 when every record of the pair is an inhibition without a stimulation, else +1; the reference
    sign of M1).  'collectri': the non-complex pairs (``marginals.reference_pairs``); 'dorothea_ab': DoRothEA A/B
    without co-expression evidence; 'trrust': TRRUST v2; 'exclusion': the union of CollecTRI (complexes split into
    members), DoRothEA A-D and TRRUST v2 (``shared.control_exclusion_references``)."""
    if name == "collectri":
        return collectri_signs(inputs.load_collectri(columns=["source_genesymbol", "target_genesymbol",
                                                               "is_stimulation", "is_inhibition"]))
    if name == "dorothea_ab":
        d = inputs.load_dorothea(levels=("A", "B"), exclude_coexp=True,
                                 columns=["source_genesymbol", "target_genesymbol"])
        tf, tg = d["source_genesymbol"], d["target_genesymbol"]
    elif name == "trrust":
        t = inputs.load_trrust()
        tf, tg = t["tf"], t["target"]
    elif name == "exclusion":
        c = inputs.load_collectri(non_complex=False, columns=["source_genesymbol", "target_genesymbol"])
        rows = []
        for a, b in zip(c["source_genesymbol"].astype(str), c["target_genesymbol"].astype(str)):
            for s in a.split("_"):
                rows.append((s.upper(), b.upper()))
        d = inputs.load_dorothea(columns=["source_genesymbol", "target_genesymbol"])
        t = inputs.load_trrust()
        rows += list(zip(d["source_genesymbol"].astype(str).str.upper(), d["target_genesymbol"].astype(str).str.upper()))
        rows += list(zip(t["tf"].astype(str).str.upper(), t["target"].astype(str).str.upper()))
        return pd.DataFrame(rows, columns=["tf_symbol", "target_symbol"]).drop_duplicates().reset_index(drop=True)
    else:
        raise ValueError(f"unknown reference {name!r}")
    df = pd.DataFrame({"tf_symbol": tf.astype(str).str.upper(), "target_symbol": tg.astype(str).str.upper()})
    df = df.drop_duplicates().reset_index(drop=True)
    df["sign"] = 1.0
    return df


def collectri_signs(records: pd.DataFrame) -> pd.DataFrame:
    """Unique upper-case symbol pairs of CollecTRI records with the reference sign of M1: -1 when every record of
    the pair is an inhibition without a stimulation, +1 otherwise; pairs in the order of their first record."""
    df = pd.DataFrame({"tf_symbol": records["source_genesymbol"].astype(str).str.upper(),
                       "target_symbol": records["target_genesymbol"].astype(str).str.upper(),
                       "inh": records["is_inhibition"].astype(bool) & ~records["is_stimulation"].astype(bool)})
    out = df.groupby(["tf_symbol", "target_symbol"], sort=False)["inh"].all().reset_index()
    out["sign"] = np.where(out["inh"], -1.0, 1.0)
    return out[["tf_symbol", "target_symbol", "sign"]]


def symbol_index(gene_split: pd.DataFrame) -> dict:
    """Upper-case approved symbol -> the Ensembl ids of the lineage's gene table with that symbol."""
    out: dict = {}
    for s, e in zip(gene_split["symbol"].astype(str).str.upper(), gene_split["ensembl_id"].astype(str)):
        out.setdefault(s, []).append(e)
    return out


def map_pairs(sym: pd.DataFrame, index: dict) -> pd.DataFrame:
    """Ensembl pairs ``tf``, ``target`` (with ``sign``) of symbol pairs; an unmatched symbol drops its pairs, a
    symbol with several genes gives one pair per gene, TF == target is dropped, each pair once."""
    rows = []
    for a, b, s in zip(sym["tf_symbol"], sym["target_symbol"], sym.get("sign", pd.Series(1.0, index=sym.index))):
        for i in index.get(a, ()):
            for j in index.get(b, ()):
                if i != j:
                    rows.append((i, j, float(s)))
    df = pd.DataFrame(rows, columns=["tf", "target", "sign"])
    return df.drop_duplicates(["tf", "target"]).reset_index(drop=True)


def gene_screen(gene_split: pd.DataFrame, r2: pd.Series, detection: float) -> pd.DataFrame:
    """Per Ensembl id of the gene table: ``detected`` (integer counts, ``pseudotime._at_least``), ``r2_ok``
    (R2_t >= r2_t_min; False without an R2_t), ``excluded_class``, ``is_tf`` and ``screened`` (detected and r2_ok
    and not excluded)."""
    gs = gene_split.drop_duplicates("ensembl_id").set_index("ensembl_id")
    det = ptime._at_least(gs["n_nonzero"].to_numpy(np.int64), gs["n_cells"].to_numpy(np.int64), detection)
    rr = r2.reindex(gs.index)
    r2_ok = (rr >= R2_MIN).fillna(False).to_numpy(bool)
    excl = gs["gene_class"].fillna("").astype(str).isin(EXCLUDED_CLASSES).to_numpy()
    return pd.DataFrame({"detected": det, "r2_ok": r2_ok, "excluded_class": excl,
                         "is_tf": gs["is_tf"].astype(bool).to_numpy(), "screened": det & r2_ok & ~excl},
                        index=gs.index)


def _set_row(lineage, pair_set, step, df) -> dict:
    return {"lineage": lineage, "pair_set": pair_set, "step": step, "n_pairs": int(len(df)),
            "n_tfs": int(df["tf"].nunique()) if len(df) else 0,
            "n_targets": int(df["target"].nunique()) if len(df) else 0}


def build_pair_set(lin: Lineage, ref: pd.DataFrame, name: str, detection: float) -> tuple[pd.DataFrame, list]:
    """The screened pair set of one reference: ``(pairs, steps)``.  ``pairs``: tf, target, sign (Ensembl ids);
    ``steps``: rows with the counts after each step and the not-evaluable pairs by reason."""
    scr = gene_screen(lin.gene_split, lin.r2_all, detection)
    df = map_pairs(ref, symbol_index(lin.gene_split))
    steps = [_set_row(lin.name, name, "mapped", df)]
    df = df[scr["is_tf"].reindex(df["tf"]).fillna(False).to_numpy(bool)].reset_index(drop=True)
    steps.append(_set_row(lin.name, name, "TF a Lambert TF", df))
    ex = scr["excluded_class"]
    df = df[~(ex.reindex(df["tf"]).to_numpy(bool) | ex.reindex(df["target"]).to_numpy(bool))].reset_index(drop=True)
    steps.append(_set_row(lin.name, name, "outside excluded classes", df))
    det = scr["detected"]
    dt, dg = det.reindex(df["tf"]).to_numpy(bool), det.reindex(df["target"]).to_numpy(bool)
    steps.append(_set_row(lin.name, name, "lineage detection", df[dt & dg]))
    ok = scr["screened"]
    st_, sg = ok.reindex(df["tf"]).to_numpy(bool), ok.reindex(df["target"]).to_numpy(bool)
    for reason, m in (("fails: TF only", ~st_ & sg), ("fails: target only", st_ & ~sg), ("fails: both", ~st_ & ~sg)):
        steps.append(_set_row(lin.name, name, reason, df[m]))
    for reason, m in (("fails detection", ~(dt & dg)), ("fails R2_t only", (dt & dg) & ~(st_ & sg))):
        steps.append(_set_row(lin.name, name, reason, df[m]))
    df = df[st_ & sg].reset_index(drop=True)
    steps.append(_set_row(lin.name, name, "screened (evaluable)", df))
    return df, steps


def exclusions(lin: Lineage, tfs) -> dict:
    """TF Ensembl id -> the Ensembl ids of its targets in the exclusion references, for every TF in ``tfs``."""
    df = map_pairs(reference_symbol_pairs("exclusion"), symbol_index(lin.gene_split))
    grouped = df.groupby("tf")["target"].apply(lambda s: np.asarray(s, dtype=str))
    return {t: grouped.get(t, np.zeros(0, dtype=str)) for t in tfs}


# ----------------------------------------------------------------------------
# Runs, halves and the half-sample block
# ----------------------------------------------------------------------------


class StoredHalves:
    """The stored donor halves of the pseudotime stage as a source of orderings: ``halves`` (``pipeline.Half``
    in design order) and ``half(half)``, the half's own u (column ``u`` of halves.parquet, or a placebo column of
    ``halves/donor_h<iii>_placebo.parquet``)."""
    draws = False

    def __init__(self, lin: Lineage, n_halves: int | None = None, *, pinned: bool = True):
        self.lin = lin
        design = json.loads((lin.pt_dir / "halves" / "design.json").read_text())
        recs = design["kinds"]["donor"]
        if n_halves is not None:
            recs = recs[:n_halves]
        path = lin.pt_dir / "halves.parquet"
        hv = pd.read_parquet(pinning.pinned_path(path) if pinned else path, columns=["kind", "half_id", "row", "u"])
        hv = hv[hv["kind"] == "donor"]
        pos = pd.Series(np.arange(lin.n), index=lin.cells["row"].to_numpy())
        self.pos = pos
        code = {str(n): i for i, n in enumerate(lin.donor_names)}
        D = len(lin.donor_names)
        self.u: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.halves = []
        for rec in recs:
            h = int(rec["half_id"])
            part = hv[hv["half_id"] == h]
            cells = pos.reindex(part["row"].to_numpy()).to_numpy()
            if np.isnan(cells).any():
                raise ValueError(f"half {h}: a row outside the lineage's cells")
            cells = cells.astype(np.int64)
            order = np.argsort(cells)
            self.u[h] = (cells[order], part["u"].to_numpy(float)[order])
            donors = tuple(sorted(code[str(d)] for d in rec["donors"]))
            self.halves.append(pl.Half("donor", h, int(rec["pair_id"]), str(rec["side"]), cells[order], donors,
                                       float(hs.half_factor(len(donors), D))))
        self.column = "u"
        self._placebo: dict[int, np.ndarray] = {}

    def with_column(self, column: str) -> "StoredHalves":
        """The same halves with the placebo column ``column`` (``u_two_group<jj>``, ``u_proj<jj>``, ``u_libsize``)
        read from each half's placebo file; ``u`` for the half's own pseudotime."""
        other = object.__new__(StoredHalves)
        other.__dict__.update(self.__dict__)
        other.column = column
        other._placebo = {}
        return other

    def half(self, half: pl.Half, rng_: np.random.Generator | None = None) -> pl.Ordering:
        cells, u_h = self.u[half.half_id]
        if self.column != "u":
            f = self.lin.pt_dir / "halves" / f"donor_h{half.half_id:03d}_placebo.parquet"
            p = pd.read_parquet(f, columns=["row", self.column])
            c = self.pos.reindex(p["row"].to_numpy()).to_numpy().astype(np.int64)
            o = np.argsort(c)
            if not np.array_equal(c[o], cells):
                raise ValueError(f"half {half.half_id}: the placebo file holds other cells than the half")
            u_h = p[self.column].to_numpy(float)[o]
        u = np.full(self.lin.n, np.nan)
        u[cells] = u_h
        return pl.Ordering(pl.DPT, u, cells)


def full_stats(lin: Lineage, u, ix, iy, *, h: float = H, adjust: bool = True, spearman=True,
               donor=None) -> pl.RunStats:
    """The full-data statistics of every pair (and the curves of every gene of X) on the ordering u."""
    return pl.run_statistics(np.asarray(u, dtype=float), lin.donor if donor is None else donor, lin.X, ix, iy,
                             h=h, adjust=adjust, lams=WINDOWS, spearman=spearman)


def m7_block(lin: Lineage, full: pl.RunStats, halves: StoredHalves, *, null=None, theta_s: bool = True,
             donor=None) -> pl.M7Result:
    """M7 (and M8, M9 when ``theta_s``) on the stored halves, with the full-data orientation of ``full``; df from
    the donors' cells with a finite full-data u.  ``null``: values of theta_P (pairs, windows) to test."""
    if not theta_s:
        full = pl.RunStats(**{**full.__dict__, "landmark": np.zeros_like(full.landmark)})
    d = lin.donor if donor is None else donor
    st = pl.half_statistics(lin.X, d, full.ix, full.iy, full, halves.halves, halves, state=lin.state,
                            states=lin.states)
    return pl.half_inference(full, st, pl.reference_df(lin.donor, full.u), null_theta_p=null)


def m7_frame(res: pl.M7Result, pair_ids: np.ndarray, analysis: str) -> pd.DataFrame:
    """Long table of M7 (theta_P), M8 (theta_S) and M9 (Delta_half): one row per pair, statistic and window."""
    rows = []
    for stat, inf, windows in (("theta_P", res.theta_p, WINDOWS), ("theta_S", res.theta_s, WINDOWS),
                               ("Delta_half", res.delta_half, (math.nan,))):
        for w, lam in enumerate(windows):
            sl = (slice(None), w) if inf.estimate.ndim == 2 else (slice(None),)
            ref = {name: inf.ref(name) for name in inf.references}
            frame = pd.DataFrame({
                "pair": pair_ids, "analysis": analysis, "statistic": stat, "window": lam,
                "estimate": inf.estimate[sl], "se": inf.se[sl], "n_finite": inf.n_finite[sl],
                "estimable": inf.estimable[sl], "lower": ref["kish"].lower[sl], "upper": ref["kish"].upper[sl],
                "p": ref["kish"].p[sl], "p_donors": ref["donors"].p[sl], "p_normal": ref["normal"].p[sl],
                "p_null": ref["kish"].p_null[sl] if ref["kish"].p_null is not None else np.nan})
            rows.append(frame[np.isfinite(frame["estimate"].to_numpy(float))])
    out = pd.concat(rows, ignore_index=True)
    out.attrs["df"] = float(res.df["kish"])
    return out


# ----------------------------------------------------------------------------
# M10
# ----------------------------------------------------------------------------


def match_table(lin: Lineage, full: pl.RunStats, reference: np.ndarray, r2_t=None) -> dict:
    """The per-gene table of the reference set (``matching`` module docstring) for the columns ``reference`` of
    X: detection and mean log-expression of gene_split.csv, R2_t (the stage's, or ``r2_t`` along another
    ordering), and the class, half-rise position and net change of the full-data lattice curves of ``full``."""
    g = lin.genes.iloc[reference]
    r2 = g["r2_t"].to_numpy(float) if r2_t is None else np.asarray(r2_t, dtype=float)[reference]
    return {matching.COL_ID: g["ensembl_id"].to_numpy(str), matching.COL_TF: g["is_tf"].to_numpy(bool),
            matching.COL_DETECTION: (g["n_nonzero"] / g["n_cells"]).to_numpy(float),
            matching.COL_MEAN: g["mean_log"].to_numpy(float), matching.COL_R2: r2,
            matching.COL_CLASS: full.cls[reference], matching.COL_Q: full.q[reference],
            matching.COL_NET: cv.net_change(full.fit.m)[reference]}


def do_match(lin, full, reference, pairs: pd.DataFrame, excluded: dict, analysis: str, *, r2_t=None,
             halfrise: bool = False) -> matching.Matching:
    table = match_table(lin, full, reference, r2_t)
    return matching.match(table, pairs["tf"].to_numpy(str), pairs["target"].to_numpy(str), excluded,
                          rng("controls", lin.name, analysis), rng("decoys", lin.name, analysis),
                          m=M_CONTROLS, r=R_DECOYS, halfrise_controls=halfrise)


def m10_rows(m, found: matching.Matching, reference: np.ndarray, analysis: str, lineage: str, budget: Budget, *,
             h: float = H, boot: bool = True, h_stop: int | None = None, b: int | None = None) -> list[dict]:
    """M10 at the three windows from the lattice curves ``m`` (2001, genes of X) and one matching: T, T_tfw,
    Theta_TF and Theta_decoy with their permutation p-values (the same draws) and, with ``boot``, their
    pigeonhole intervals; the counts of the layout."""
    con = m10.contributions(m, found, WINDOWS, gene_col=reference)
    B = budget.b_perm if b is None else b
    perm = m10.permutation_test(con, rng("m10", lineage, analysis), ("T", "T_tfw", "Theta_TF", "Theta_decoy"),
                                B=B, h=h_stop)
    ints = m10.pigeonhole_interval(con, rng("m10_boot", lineage, analysis), budget.b_boot) if boot else None
    rows = []
    for lam in WINDOWS:
        s = con[lam].summary()
        r = {"lineage": lineage, "analysis": analysis, "h": h, "Lambda": lam, **{k: s[k] for k in s}}
        for name in ("T", "T_tfw", "Theta_TF", "Theta_decoy"):
            res = perm[lam][name]
            r[f"p_{name}"] = res.p
            r[f"draws_{name}"] = res.draws
        if ints is not None:
            for name in m10.EDGE_STATISTICS:
                r[f"lo_{name}"], r[f"hi_{name}"] = ints[lam][name].lo, ints[lam][name].hi
        r["B"] = B
        rows.append(r)
    return rows


def matching_frames(found: matching.Matching, ids: np.ndarray, analysis: str, lineage: str) -> dict:
    lev = found.levels_frame().assign(lineage=lineage, analysis=analysis)
    bal = found.balance_frame().assign(lineage=lineage, analysis=analysis)
    cnt = pd.DataFrame([{"lineage": lineage, "analysis": analysis, **found.counts}])
    return {"levels": lev, "balance": bal, "counts": cnt}


# ----------------------------------------------------------------------------
# Naive methods
# ----------------------------------------------------------------------------


def _blocks(n: int, size: int = PAIR_BLOCK):
    for a in range(0, n, size):
        yield a, min(n, a + size)


def naive_frames(lin: Lineage, full: pl.RunStats, sel: np.ndarray, sign: np.ndarray, t_m1, u_m13, budget: Budget,
                 ordering: str, methods=("M1", "M3", "M4", "M5z", "M6", "M13")) -> pd.DataFrame:
    """The naive methods on the pairs ``sel`` (a mask over the pairs of ``full``), long format: pair index,
    method, test, window, estimate, p (and for M6 the interval).  ``t_m1``: the time of M1 (the DPT scaled to
    [0, 1], or a placebo's u); ``u_m13``: the ordering of M13."""
    ix, iy = full.ix[sel], full.iy[sel]
    pid = np.flatnonzero(sel)
    s = {lam: full.windows[lam].s[sel] for lam in WINDOWS}
    out = []
    tick = time.perf_counter()
    if "M1" in methods:
        parts = []
        for a, b in _blocks(ix.size):
            r = naive.m1(t_m1, lin.X, ix[a:b], iy[a:b], rng("m1", lin.name, ordering), B=budget.b_m1,
                         sign=sign[a:b])
            parts.append(pd.DataFrame({"pair": pid[a:b], "d": r.d, "p_leads": r.p_leads, "p_two": r.p_two_sided,
                                       "consistent": r.consistent, "expressed": r.expressed}))
        r1 = pd.concat(parts, ignore_index=True)
        out.append(pd.DataFrame({"pair": r1["pair"], "method": "M1", "test": "tf_leads", "window": np.nan,
                                 "estimate": r1["d"], "p": r1["p_leads"], "consistent": r1["consistent"],
                                 "expressed": r1["expressed"]}))
        out.append(pd.DataFrame({"pair": r1["pair"], "method": "M1", "test": "two_sided", "window": np.nan,
                                 "estimate": r1["d"], "p": r1["p_two"], "consistent": r1["consistent"],
                                 "expressed": r1["expressed"]}))
        _log(f"  {ordering} M1 {time.perf_counter() - tick:.0f}s")
    if "M3" in methods:
        tick = time.perf_counter()
        r3 = naive.m3(full.run, lin.X, ix, iy, rng("m3", lin.name, ordering), B=budget.b_m3, s=s, fit=full.fit,
                      n_acf=0)
        for lam in WINDOWS:
            t_ = r3.windows[lam]
            out.append(pd.DataFrame({"pair": pid, "method": "M3", "test": "two_sided", "window": lam,
                                     "estimate": t_.estimate, "p": t_.p, "variance": t_.variance}))
        _log(f"  {ordering} M3 {time.perf_counter() - tick:.0f}s")
    m_lat = full.fit.m
    for name, fn, B in (("M4", naive.m4, budget.b_m4), ("M5z", naive.m5z, budget.b_m5z)):
        if name in methods:
            tick = time.perf_counter()
            res = fn(m_lat, ix, iy, rng(name.lower(), lin.name), B=B, s=s)
            for lam in WINDOWS:
                out.append(pd.DataFrame({"pair": pid, "method": name, "test": "two_sided", "window": lam,
                                         "estimate": res[lam].estimate, "p": res[lam].p}))
            _log(f"  {ordering} {name} {time.perf_counter() - tick:.0f}s")
    if "M6" in methods:
        tick = time.perf_counter()
        r6 = naive.m6(full.run, lin.X, ix, iy, rng("m6", lin.name), B=budget.b_m6, s=s, fit=full.fit,
                      spearman=False)
        for lam in WINDOWS:
            iv = r6.theta_p[lam]
            rej = (iv.lower > 0) | (iv.upper < 0)
            out.append(pd.DataFrame({"pair": pid, "method": "M6", "test": "two_sided", "window": lam,
                                     "estimate": iv.estimate, "p": np.where(rej, 0.0, 1.0), "lower": iv.lower,
                                     "upper": iv.upper, "variance": iv.variance}))
        _log(f"  {ordering} M6 {time.perf_counter() - tick:.0f}s")
    if "M13" in methods:
        tick = time.perf_counter()
        parts = {lam: [] for lam in WINDOWS}
        for a, b in _blocks(ix.size):
            r13 = naive.m13(u_m13, lin.X, ix[a:b], iy[a:b], rng("m13", lin.name, ordering), B=budget.b_m13)
            for lam in WINDOWS:
                parts[lam].append(pd.DataFrame({"pair": pid[a:b], "estimate": r13[lam].estimate, "p": r13[lam].p}))
        for lam in WINDOWS:
            f = pd.concat(parts[lam], ignore_index=True)
            out.append(f.assign(method="M13", test="tf_leads", window=lam))
        _log(f"  {ordering} M13 {time.perf_counter() - tick:.0f}s")
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------
# Parts of a run
# ----------------------------------------------------------------------------


@dataclass
class Prepared:
    lin: Lineage
    sets: dict                     # name -> pairs DataFrame (tf, target, sign)
    steps: pd.DataFrame
    union: pd.DataFrame            # every analysed pair once: tf, target, sign, ix, iy, in_<set>
    full: pl.RunStats              # the full-data statistics of the union pairs on u
    reference: dict                # name -> columns of X of the reference set of that screen
    excluded: dict


SETS = {"e2": ("collectri", DETECTION), "e2_det005": ("collectri", DETECTION_SENS),
        "dorothea_ab": ("dorothea_ab", DETECTION), "trrust": ("trrust", DETECTION)}


def prepare(lineage: str) -> Prepared:
    lin = load(lineage)
    _log(f"{lineage}: {lin.n} cells, {lin.X.shape[1]} pinned genes")
    sets, steps = {}, []
    for name, (ref, det) in SETS.items():
        df, st = build_pair_set(lin, reference_symbol_pairs(ref), name, det)
        sets[name] = df
        steps += st
    col = pd.Series(np.arange(len(lin.genes)), index=lin.genes["ensembl_id"].to_numpy())
    union = pd.concat([d[["tf", "target", "sign"]] for d in sets.values()]).drop_duplicates(["tf", "target"])
    union = union.reset_index(drop=True)
    for name, d in sets.items():
        key = set(zip(d["tf"], d["target"]))
        union[f"in_{name}"] = [(a, b) in key for a, b in zip(union["tf"], union["target"])]
    sign_e2 = sets["e2"].set_index(["tf", "target"])["sign"]
    union["sign"] = [sign_e2.get((a, b), s) for a, b, s in zip(union["tf"], union["target"], union["sign"])]
    if not (union["tf"].isin(col.index).all() and union["target"].isin(col.index).all()):
        raise ValueError(f"{lineage}: an evaluable pair has a gene outside the pinned count copy")
    union["ix"] = col.reindex(union["tf"]).to_numpy(np.int64)
    union["iy"] = col.reindex(union["target"]).to_numpy(np.int64)
    tick = time.perf_counter()
    full = full_stats(lin, lin.u, union["ix"].to_numpy(), union["iy"].to_numpy())
    _log(f"{lineage}: full-data statistics of {len(union)} pairs in {time.perf_counter() - tick:.1f}s")
    r2 = lin.genes["r2_t"].to_numpy(float)
    if np.nanmax(np.abs(full.r2_t - r2)) > 1e-8:
        raise ValueError(f"{lineage}: R2_t along u differs from gene_temporal.parquet")
    n_det = lin.genes["n_nonzero"].to_numpy(np.int64)
    if not np.array_equal(full.n_nonzero, n_det):
        raise ValueError(f"{lineage}: detection on the count copy differs from gene_split.csv")
    ref = {}
    for name, (_, det) in (("primary", ("", DETECTION)), ("det005", ("", DETECTION_SENS))):
        ok = ptime._at_least(n_det, lin.genes["n_cells"].to_numpy(np.int64), det) & (r2 >= R2_MIN) & \
            ~lin.genes["gene_class"].isin(EXCLUDED_CLASSES).to_numpy()
        ref[name] = np.flatnonzero(ok)
    tfs = sorted(set(union["tf"]))
    return Prepared(lin, sets, pd.DataFrame(steps), union, full, ref, exclusions(lin, tfs))


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _sel(prep: Prepared, name: str) -> np.ndarray:
    return prep.union[f"in_{name}"].to_numpy(bool)


def m10_analysis(prep: Prepared, full: pl.RunStats, name: str, analysis: str, budget: Budget, *, r2_t=None,
                 reference: str = "primary", halfrise: bool = False, variants: bool = False, boot: bool = True,
                 h_stop=None, b=None) -> tuple[list, dict]:
    """M10 of one pair set along one ordering (``full``), with the matched sets drawn on that ordering; with
    ``variants`` also at the bandwidths 0.025 and 0.10 with the same matched sets."""
    lin = prep.lin
    ref = prep.reference[reference]
    pairs = prep.union[_sel(prep, name)]
    found = do_match(lin, full, ref, pairs, prep.excluded, analysis, r2_t=r2_t, halfrise=halfrise)
    rows = m10_rows(full.fit.m, found, ref, analysis, lin.name, budget, boot=boot, h_stop=h_stop, b=b)
    frames = matching_frames(found, lin.genes["ensembl_id"].to_numpy(str)[ref], analysis, lin.name)
    if variants:
        for h in H_VARIANTS:
            run_h = full.run.at_bandwidth(h)
            m_h = run_h.fit(lin.X).m
            rows += m10_rows(m_h, found, ref, f"{analysis}.h{str(h).replace('.', '')}", lin.name, budget, h=h,
                             boot=boot)
    return rows, frames


def part_primary(prep: Prepared, root: Path, budget: Budget, rules: dict) -> None:
    lin, full = prep.lin, prep.full
    tick = time.perf_counter()
    halves = StoredHalves(lin, budget.n_halves)
    frames = []
    res = m7_block(lin, full, halves)
    frames.append(m7_frame(res, np.arange(len(prep.union)), "primary"))
    htab = res.halves.table.assign(analysis="primary")
    _log(f"{lin.name}: M7/M8/M9 on {len(halves.halves)} halves in {time.perf_counter() - tick:.0f}s")
    for h in H_VARIANTS:
        tick = time.perf_counter()
        fh = full_stats(lin, lin.u, full.ix, full.iy, h=h)
        frames.append(m7_frame(m7_block(lin, fh, halves), np.arange(len(prep.union)), f"h{str(h).replace('.', '')}"))
        _log(f"{lin.name}: M7 at h = {h} in {time.perf_counter() - tick:.0f}s")
    tick = time.perf_counter()
    fu = full_stats(lin, lin.u, full.ix, full.iy, adjust=False)
    frames.append(m7_frame(m7_block(lin, fu, halves), np.arange(len(prep.union)), "unadjusted"))
    _log(f"{lin.name}: M7 unadjusted in {time.perf_counter() - tick:.0f}s")
    m7 = pd.concat(frames, ignore_index=True)
    m7.attrs = {}
    _write(m7, root / "m7.parquet")
    _write(htab, root / "halves.parquet")
    # pairs and genes
    pairs = prep.union.copy()
    for lam in WINDOWS:
        w = full.windows[lam]
        tok = f"{int(round(lam * 100)):03d}"
        for k in ("a_p", "rho0", "s", "theta_p", "theta_s", "peak_lag", "at_boundary", "evaluable"):
            pairs[f"{k}_L{tok}"] = getattr(w, k)
    pairs["landmark"] = full.landmark
    pairs["both_monotone"] = full.both_monotone
    pairs["delta_half"] = full.delta_half
    g = lin.genes.copy()
    g["cls"], g["iso_r2"], g["q"] = full.cls, full.iso_r2, full.q
    g["net_change"] = cv.net_change(full.fit.m)
    g["r2_t_run"] = full.r2_t
    g["in_reference"] = False
    g.loc[g.index[prep.reference["primary"]], "in_reference"] = True
    sym = lin.genes.set_index("ensembl_id")["symbol"]
    pairs["tf_symbol"] = sym.reindex(pairs["tf"]).to_numpy()
    pairs["target_symbol"] = sym.reindex(pairs["target"]).to_numpy()
    _write(pairs, root / "pairs.parquet")
    _write(g, root / "genes.parquet")
    _write(prep.steps, root / "pair_sets.parquet")
    # M10 and its variants
    tick = time.perf_counter()
    rows, mframes = m10_analysis(prep, full, "e2", "e2.u", budget, variants=True)
    allf = {k: [v] for k, v in mframes.items()}
    for name, analysis, kw in (("e2_det005", "e2_det005.u", {"reference": "det005"}),
                               ("dorothea_ab", "dorothea_ab.u", {}), ("trrust", "trrust.u", {}),
                               ("e2", "e2_halfrise.u", {"halfrise": True})):
        r_, f_ = m10_analysis(prep, full, name, analysis, budget, **kw)
        rows += r_
        for k, v in f_.items():
            allf[k].append(v)
    _write(pd.DataFrame(rows), root / "m10.parquet")
    for k, v in allf.items():
        _write(pd.concat(v, ignore_index=True), root / f"matching_{k}.parquet")
    _log(f"{lin.name}: M10 and its variants in {time.perf_counter() - tick:.0f}s")
    # naive methods on E2
    sel = _sel(prep, "e2")
    t_m1 = lin.dpt / np.nanmax(lin.dpt)
    nv = naive_frames(lin, full, sel, prep.union["sign"].to_numpy(float)[sel], t_m1, lin.u, budget, "u")
    _write(nv, root / "naive.parquet")


def placebo_orderings(lin: Lineage, budget: Budget) -> list[tuple[str, str, np.ndarray]]:
    """(kind, name, u) of the stored placebo orderings: two-group 00-19, random projections 00-19, library
    size; u over the lineage's cells in their order."""
    pos = pd.Series(np.arange(lin.n), index=lin.cells["row"].to_numpy())
    out = []
    tg = pd.read_parquet(lin.pt_dir / "placebo_two_group.parquet")
    pr = pd.read_parquet(lin.pt_dir / "placebo.parquet")
    for frame in (tg, pr):
        if not np.array_equal(pos.reindex(frame["row"].to_numpy()).to_numpy(), np.arange(lin.n)):
            raise ValueError("a placebo file is not in the cell order of cells.parquet")
    for j in range(budget.n_two_group):
        out.append(("two_group", f"two_group{j:02d}", tg[f"u_two_group{j:02d}"].to_numpy(float)))
    for j in range(budget.n_proj):
        out.append(("random_projection", f"proj{j:02d}", pr[f"u_proj{j:02d}"].to_numpy(float)))
    out.append(("library_size", "libsize", pr["u_libsize"].to_numpy(float)))
    return out


def expected_two_group(prep: Prepared, budget: Budget, root: Path) -> pd.DataFrame:
    """theta_expected of every E2 pair (``placebo_details`` (iii)): the unoriented asymmetry of the mean, over
    ``n_reorder`` within-group reorderings of the full data, of the donor-adjusted curves, at each window; the
    variance of theta_P over the reorderings is kept (unoriented)."""
    path = root / "placebo" / "expected.parquet"
    if path.exists():
        return pd.read_parquet(path)
    from sagmb.sim.leadlag import truth as sim_truth
    lin, full = prep.lin, prep.full
    sel = _sel(prep, "e2")
    ix, iy = full.ix[sel], full.iy[sel]
    genes, inv = np.unique(np.r_[ix, iy], return_inverse=True)
    jx, jy = inv[:ix.size], inv[ix.size:]
    Xg = lin.X[:, genes]
    orders = np.column_stack([sim_truth.two_group_orders(rng("placebo_expected", lin.name, f"{k:03d}"), lin.root, 1)
                              for k in range(budget.n_reorder)])
    run = cv.Run(orders[:, 0], lin.donor, H)
    total = None
    a_each = []
    for k in range(orders.shape[1]):
        mk = (run if k == 0 else run.reorder(orders[:, k])).fit(Xg).m
        total = mk if total is None else total + mk
        stk = th.pair_statistics_windows(mk, jx, jy, WINDOWS, spearman=False)
        a_each.append(np.stack([stk[lam].a_p for lam in WINDOWS], axis=-1))
    mean = total / orders.shape[1]
    st = th.pair_statistics_windows(mean, jx, jy, WINDOWS, spearman=False)
    a_each = np.stack(a_each)
    out = pd.DataFrame({"pair": np.flatnonzero(sel)})
    for w, lam in enumerate(WINDOWS):
        tok = f"{int(round(lam * 100)):03d}"
        out[f"a_expected_L{tok}"] = st[lam].a_p
        out[f"var_reorder_L{tok}"] = a_each[:, :, w].var(axis=0, ddof=1) if a_each.shape[0] > 1 else np.nan
    _write(out, path)
    return out


def _count(p, alpha: float = ALPHA) -> tuple[int, int]:
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    return int(ok.sum()), int((p[ok] <= alpha).sum())


def part_placebo(prep: Prepared, root: Path, budget: Budget, which: str = "all") -> None:
    """Every stored placebo ordering (``which``: 'two_group', 'other' or 'all'), each to its own file."""
    lin, full = prep.lin, prep.full
    sel = _sel(prep, "e2")
    exp = expected_two_group(prep, budget, root) if which in ("two_group", "all") else None
    halves = StoredHalves(lin, budget.n_halves)
    sign = prep.union["sign"].to_numpy(float)[sel]
    n_tg = 0
    for kind, name, u_p in placebo_orderings(lin, budget):
        if which == "two_group" and kind != "two_group" or which == "other" and kind == "two_group":
            continue
        path = root / "placebo" / f"{name}.parquet"
        if kind == "two_group":
            n_tg += 1
        if path.exists():
            continue
        tick = time.perf_counter()
        fp = full_stats(lin, u_p, full.ix[sel], full.iy[sel], spearman=False)
        rows = []
        base = {"lineage": lin.name, "placebo": kind, "ordering": name,
                "spearman_u": ptime._spearman(u_p, lin.u)}
        # M7 (donor halves; the halves' own placebo orderings)
        null = None
        if kind == "two_group":
            s_hat = fp.stack("s")
            a_e = np.column_stack([exp[f"a_expected_L{int(round(lam * 100)):03d}"].to_numpy(float) for lam in WINDOWS])
            null = np.where(a_e == 0, 0.0, s_hat * a_e)
        res = m7_block(lin, fp, halves.with_column(f"u_{name}" if kind != "library_size" else "u_libsize"),
                       null=null, theta_s=False)
        ref = res.theta_p.ref()
        for w, lam in enumerate(WINDOWS):
            est_ok = res.theta_p.estimable[:, w]
            decided = np.isfinite(res.theta_p.estimate[:, w])
            ne = int((~est_ok & decided).sum())
            x = int((est_ok & (ref.p[:, w] <= ALPHA)).sum())
            rows.append({**base, "method": "M7", "test": "theta_zero", "window": lam, "n_tests": int(decided.sum()),
                         "n_events": x, "n_not_estimable": ne})
            if null is not None:
                x = int((est_ok & (ref.p_null[:, w] <= ALPHA)).sum())
                rows.append({**base, "method": "M7", "test": "theta_expected", "window": lam,
                             "n_tests": int(decided.sum()), "n_events": x, "n_not_estimable": ne,
                             "mean_abs_theta_expected": float(np.nanmean(np.abs(null[:, w])))})
        # naive methods
        methods = ("M1", "M3") + (("M13",) if kind == "two_group" and n_tg <= budget.n_m13_placebo else ())
        nv = naive_frames(lin, fp, np.ones(int(sel.sum()), dtype=bool), sign, u_p, u_p, budget, name,
                          methods=methods)
        for (method, test, lam), grp in nv.groupby(["method", "test", "window"], dropna=False):
            n, x = _count(grp["p"])
            rows.append({**base, "method": method, "test": test, "window": lam, "n_tests": n, "n_events": x})
        # M10 along the placebo (matched sets redrawn on the placebo's one-gene quantities)
        m10r, _ = m10_analysis(prep, fp, "e2", f"e2.{name}", budget, r2_t=fp.r2_t, boot=False)
        for r in m10r:
            rows.append({**base, "method": "M10", "test": "two_sided", "window": r["Lambda"], "n_tests": 1,
                         "n_events": int(r["p_T"] <= ALPHA), "T": r["T"], "p": r["p_T"], "J": r["J"]})
        _write(pd.DataFrame(rows), path)
        _log(f"{lin.name}: placebo {name} in {time.perf_counter() - tick:.0f}s")


def part_extra(prep: Prepared, root: Path, budget: Budget) -> None:
    """M10 on further two-group draws 0020..(19 + n_extra) of ``placebo_details`` (iv), full data only, with
    Besag-Clifford stopping; one file per chunk of draws, so that a run resumes."""
    lin, full = prep.lin, prep.full
    sel = _sel(prep, "e2")
    first = N_TWO_GROUP
    for c0 in range(first, first + budget.n_extra, EXTRA_CHUNK):
        path = root / "placebo_extra" / f"draws_{c0:04d}.parquet"
        if path.exists():
            continue
        tick = time.perf_counter()
        rows = []
        for j in range(c0, min(first + budget.n_extra, c0 + EXTRA_CHUNK)):
            o = pl.two_group_ordering(lin.root, rng("placebo_two_group_app", lin.name, f"{j:04d}"))
            fp = full_stats(lin, o.u, full.ix[sel], full.iy[sel], spearman=False)
            r10, _ = m10_analysis(prep, fp, "e2", f"e2.two_group{j:04d}", budget, r2_t=fp.r2_t, boot=False,
                                  h_stop=H_STOP, b=budget.b_extra)
            for r in r10:
                rows.append({"lineage": lin.name, "draw": j, "window": r["Lambda"], "T": r["T"], "p": r["p_T"],
                             "draws": r["draws_T"], "J": r["J"]})
        _write(pd.DataFrame(rows), path)
        _log(f"{lin.name}: extra two-group draws {c0}-{j} in {time.perf_counter() - tick:.0f}s")


def part_m10_only(prep: Prepared, root: Path, budget: Budget) -> None:
    """A lineage without per-pair calls (mono_macro): M10 with its variants, the pair sets and the genes only."""
    rows, frames = m10_analysis(prep, prep.full, "e2", "e2.u", budget, variants=True)
    _write(pd.DataFrame(rows), root / "m10.parquet")
    for k, v in frames.items():
        _write(v, root / f"matching_{k}.parquet")
    _write(prep.steps, root / "pair_sets.parquet")
    g = prep.lin.genes.copy()
    g["cls"], g["q"] = prep.full.cls, prep.full.q
    g["in_reference"] = False
    g.loc[g.index[prep.reference["primary"]], "in_reference"] = True
    _write(g, root / "genes.parquet")
    pairs = prep.union.copy()
    pairs["landmark"], pairs["both_monotone"] = prep.full.landmark, prep.full.both_monotone
    _write(pairs, root / "pairs.parquet")


def run(lineage: str, parts, *, force: bool = False, quick: bool = False) -> Path:
    rules = rule_outcomes()
    code_sha = _sha256(Path(__file__))
    if abs(rules["lambda"] - 0.10) > 1e-12:
        raise ValueError(f"the rule outcomes set Lambda = {rules['lambda']}; this module reports 0.10 as primary")
    budget = QUICK if quick else FULL
    root = (QUICK_DIR if quick else OUT_DIR) / lineage
    root.mkdir(parents=True, exist_ok=True)
    status = common.machine_status()
    _log(f"machine: load {status['load1']:.1f}, free {status['free_gb']:.1f} GiB")
    if not status["ok"] and not quick:
        raise RuntimeError(f"the machine is busy ({status}); run later")
    start = time.perf_counter()
    prep = prepare(lineage)
    calls = rules["m7_calls"].get(lineage) == "calls"
    meta_path = root / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    for part in parts:
        tick = time.perf_counter()
        if part == "primary":
            if not calls:
                if force or not (root / "m10.parquet").exists():
                    part_m10_only(prep, root, budget)
            elif force or not (root / "naive.parquet").exists():
                part_primary(prep, root, budget, rules)
        elif part in ("placebo", "placebo_two_group", "placebo_other"):
            if calls:
                part_placebo(prep, root, budget, {"placebo": "all", "placebo_two_group": "two_group",
                                                  "placebo_other": "other"}[part])
        elif part == "extra":
            if calls:
                part_extra(prep, root, budget)
        else:
            raise ValueError(f"unknown part {part!r}")
        meta.setdefault("seconds", {})[part] = meta.get("seconds", {}).get(part, 0.0) + time.perf_counter() - tick
    meta.update({"lineage": lineage, "rules": rules, "quick": quick, "inputs": prep.lin.inputs,
                 "unpinned_inputs": {f: _sha256(prep.lin.pt_dir / f) for f in
                                     ("placebo_two_group.parquet", "placebo.parquet", "halves/design.json")},
                 "code_sha256": code_sha, "last_run": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "budget": budget.__dict__, "total_seconds_last": time.perf_counter() - start})
    meta_path.write_text(json.dumps(meta, indent=1, default=str))
    return root


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------


def _rate_row(x_r, m_r, pooled: bool) -> dict:
    """Rate and Monte Carlo interval of a placebo pool: Korn-Graubard with its df correction over the draws
    (``placebo_details`` (vii)) for a pooled per-pair rate, Clopper-Pearson for one test per draw (M10)."""
    from sagmb.sim import intervals as ivl
    x_r, m_r = np.asarray(x_r, dtype=float), np.asarray(m_r, dtype=float)
    N, X = int(m_r.sum()), int(x_r.sum())
    out = {"n_draws": int(m_r.size), "n_tests": N, "n_events": X, "rate": X / N if N else math.nan,
           "lo": math.nan, "hi": math.nan, "lo_uncorrected": math.nan, "hi_uncorrected": math.nan, "deff": math.nan}
    if N == 0:
        return out
    if pooled:
        kg = ivl.korn_graubard(x_r, m_r, df_correction=True)
        if kg.has_interval:
            out.update(lo=kg.lower, hi=kg.upper, lo_uncorrected=kg.lower_uncorrected,
                       hi_uncorrected=kg.upper_uncorrected, deff=kg.design_effect)
    else:
        lo, hi = ivl.clopper_pearson(X, N)
        out.update(lo=lo, hi=hi, lo_uncorrected=lo, hi_uncorrected=hi)
    return out


def _label(lo, hi) -> str:
    from sagmb.sim.summary import bradley_label
    lab = bradley_label(lo, hi)
    return "of unclear calibration" if lab == "unclear" else lab


def _holm(p: dict) -> dict:
    keys = [k for k, v in p.items() if np.isfinite(v)]
    if not keys:
        return {k: math.nan for k in p}
    _, adj = m10.holm(np.array([p[k] for k in keys]))
    out = {k: math.nan for k in p}
    out.update({k: float(a) for k, a in zip(keys, adj)})
    return out


def tables(root_dir: Path = OUT_DIR, out_dir: Path = common.TABLES, *, design_dir: Path = common.TABLES,
           pt_root: Path = common.OUT / "pseudotime", switch_table: Path = SWITCH_TABLE) -> list[Path]:
    """The ``app_leadlag_*.csv`` tables from the raw outputs of every lineage that has them (``design_dir``: the
    committed design tables; ``pt_root``: the pseudotime stage's outputs, for the donor structure of u)."""
    rules = rule_outcomes(switch_table)
    lam0 = rules["lambda"]
    written = []

    def save(df: pd.DataFrame, name: str) -> None:
        p = out_dir / f"{TABLE_PREFIX}{name}.csv"
        df.to_csv(p, index=False, lineterminator="\n")
        written.append(p)

    lins = [lin for lin in LINEAGES if (root_dir / lin / "m10.parquet").exists()]
    if "B_plasma" not in lins:
        raise FileNotFoundError(f"no outputs of B_plasma under {root_dir}")
    # pair sets, with the committed design count next to the rebuild
    design = pd.read_csv(design_dir / "design_edge_sets.csv")
    rows = []
    for lin in lins:
        ps = pd.read_parquet(root_dir / lin / "pair_sets.parquet")
        for _, r in ps.iterrows():
            d = {**r.to_dict(), "design_n_pairs": math.nan}
            if r["step"] == "lineage detection" and r["pair_set"] in ("e2", "e2_det005"):
                thr = DETECTION if r["pair_set"] == "e2" else DETECTION_SENS
                hit = design[(design["edge_set"] == "E2 lineage detection") & (design["lineage"] == lin) &
                             np.isclose(design["detection_threshold"].astype(float), thr)]
                if len(hit) == 1:
                    d["design_n_pairs"] = int(hit["n_pairs"].iloc[0])
            rows.append(d)
    save(pd.DataFrame(rows), "pair_sets")

    # M10 (all lineages) with Holm over the lineages within each analysis variant
    m10t = pd.concat([pd.read_parquet(root_dir / lin / "m10.parquet") for lin in lins], ignore_index=True)
    m10t["variant"] = m10t["analysis"].str.replace(r"^e2\.u$", "primary", regex=True)
    m10t.loc[m10t["Lambda"] != lam0, "variant"] = m10t["variant"] + "|Lambda" + m10t["Lambda"].astype(str)
    m10t["p_holm"] = math.nan
    family = m10t["analysis"].str.match(r"^e2\.u(\.h\d+)?$")
    for _, idx in m10t[family].groupby(["analysis", "Lambda"]).groups.items():
        sub = m10t.loc[idx]
        adj = _holm(dict(zip(sub.index, sub["p_T"])))
        m10t.loc[list(adj), "p_holm"] = list(adj.values())
    m10t["decision"] = np.where(m10t["p_holm"].notna(), m10t["p_holm"] <= ALPHA, m10t["p_T"] <= ALPHA)
    save(m10t, "m10")

    # robustness label per lineage (computed members; the in-sample pseudotime is not computed)
    rob = []
    for lin in lins:
        sub = m10t[(m10t["lineage"] == lin) & family]

        def lab(analysis, lam):
            r = sub[(sub["analysis"] == analysis) & np.isclose(sub["Lambda"], lam)]
            if r.empty or not np.isfinite(r["p_holm"].iloc[0]):
                return None
            rej = bool(r["p_holm"].iloc[0] <= ALPHA)
            return (rej, float(np.sign(r["T"].iloc[0])) if rej else 0.0)

        prim = lab("e2.u", lam0)
        members = [("the bandwidth 0.025", "e2.u.h0025", lam0), ("the bandwidth 0.10", "e2.u.h01", lam0)]
        members += [(f"the lag window {lv:.2f}", "e2.u", lv) for lv in WINDOWS if abs(lv - lam0) > 1e-12]
        changed, missing = [], ["the in-sample pseudotime"]
        mrows = [{"lineage": lin, "member": "primary", "computed": prim is not None,
                  "decision": prim[0] if prim else math.nan, "sign": prim[1] if prim else math.nan,
                  "changes": math.nan}]
        for nm, an, lv in members:
            v = lab(an, lv)
            ch = math.nan if (v is None or prim is None) else float(v != prim)
            if v is None:
                missing.append(nm)
            elif v != prim:
                changed.append(nm)
            mrows.append({"lineage": lin, "member": nm, "computed": v is not None,
                          "decision": v[0] if v else math.nan, "sign": v[1] if v else math.nan, "changes": ch})
        mrows.append({"lineage": lin, "member": "the in-sample pseudotime", "computed": False, "decision": math.nan,
                      "sign": math.nan, "changes": math.nan})

        def join(names):
            return names[0] if len(names) == 1 else (" and ".join(names) if len(names) == 2 else
                                                     ", ".join(names[:-1]) + " and " + names[-1])
        if prim is None:
            label = "not computed"
        elif changed:
            label = f"sensitive to {join(changed)}; {join(missing)} not computed"
        else:
            label = f"robust except {join(missing)} (not computed)"
        for r in mrows:
            r["label"] = label
        rob += mrows
    save(pd.DataFrame(rob), "robustness")

    # B_plasma only below (per-pair calls, naive methods, placebos)
    root = root_dir / "B_plasma"
    pairs = pd.read_parquet(root / "pairs.parquet")
    m7 = pd.read_parquet(root / "m7.parquet")
    nv = pd.read_parquet(root / "naive.parquet")
    e2 = pairs.index[pairs["in_e2"]].to_numpy()
    n_e2 = int(e2.size)

    # calls (M7, M8) per analysis and window, and the methods table (naive vs calibrated on the same pairs)
    calls, methods = [], []
    for (analysis, stat, lam), grp in m7[m7["statistic"].isin(["theta_P", "theta_S"])].groupby(
            ["analysis", "statistic", "window"]):
        for set_name in ("e2", "e2_det005", "dorothea_ab", "trrust"):
            member = pairs.loc[grp["pair"], f"in_{set_name}"].to_numpy(bool)
            g = grp[member]                 # theta_S rows exist for the landmark pairs of their own run only
            if g.empty:
                continue
            c = hs.bh_calls(g["p"].fillna(1.0).to_numpy(float), g["estimate"].to_numpy(float),
                            g["estimable"].to_numpy(bool))
            role_ok = rules["m7_calls"]["B_plasma"] == "calls" if stat == "theta_P" else \
                rules["theta_s_role"]["B_plasma"] == "tested"
            row = {"lineage": "B_plasma", "method": "M7" if stat == "theta_P" else "M8", "statistic": stat,
                   "pair_set": set_name, "analysis": analysis, "window": lam, "n_pairs": c.n_family,
                   "n_not_estimable": int((~g["estimable"]).sum()),
                   "n_rej05": int(((g["p"] <= ALPHA) & g["estimable"]).sum()),
                   "n_lead": int((c.label == "lead").sum()) if role_ok else math.nan,
                   "n_lag": int((c.label == "lag").sum()) if role_ok else math.nan,
                   "n_undetermined": int((c.label == "undetermined").sum()) if role_ok else math.nan,
                   "p_min": float(g.loc[g["estimable"], "p"].min()) if g["estimable"].any() else math.nan,
                   "bh_first_threshold": Q_BH / c.n_family, "df": m7.attrs.get("df", math.nan)}
            calls.append(row)
            if set_name == "e2" and analysis == "primary":
                methods.append({"method": row["method"], "kind": "calibrated", "statistic": stat, "side": "two-sided",
                                "window": lam, "n_pairs": c.n_family, "n_tested": int(g["estimable"].sum()),
                                "n_rej05": row["n_rej05"], "n_bh": int(c.significant.sum()),
                                "n_bh_lead": row["n_lead"], "n_bh_lag": row["n_lag"], "p_min": row["p_min"],
                                "n_rej05_positive": int(((g["p"] <= ALPHA) & g["estimable"] &
                                                         (g["estimate"] > 0)).sum())})
    calls = pd.DataFrame(calls)
    calls["df"] = hs.kish_df(_kish(design_dir))
    save(calls, "calls")
    for (method, test, lam), g in nv.groupby(["method", "test", "window"], dropna=False):
        p = g["p"].to_numpy(float)
        ok = np.isfinite(p)
        est = g["estimate"].to_numpy(float)
        bh = np.zeros(p.size, dtype=bool)
        if method != "M6":
            bh[ok] = hs.bh(p[ok], Q_BH)
        lead = bh & (est > 0) if test != "tf_leads" else bh
        lag = bh & (est < 0) if test != "tf_leads" else np.zeros_like(bh)
        if method == "M1" and test == "tf_leads":
            lead = bh & g["consistent"].to_numpy(bool)
        methods.append({"method": method, "kind": "naive", "statistic": {"M1": "D", "M13": "leap"}.get(method,
                        "theta_P"), "side": "one-sided" if test == "tf_leads" else "two-sided", "window": lam,
                        "n_pairs": int(p.size), "n_tested": int(ok.sum()), "n_rej05": int((p[ok] <= ALPHA).sum()),
                        "n_bh": int(bh.sum()) if method != "M6" else math.nan,
                        "n_bh_lead": int(lead.sum()) if method != "M6" else math.nan,
                        "n_bh_lag": int(lag.sum()) if method != "M6" else math.nan,
                        "n_rej05_positive": int(((p <= ALPHA) & (est > 0)).sum()),
                        "p_min": float(np.nanmin(p)) if ok.any() else math.nan})
    mt = pd.DataFrame(methods)
    mt["rate05"] = mt["n_rej05"] / mt["n_tested"]
    mt["n_e2"] = n_e2
    save(mt, "methods")

    # placebo sizes and call rates
    pfiles = sorted((root / "placebo").glob("*.parquet"))
    pl_rows = pd.concat([pd.read_parquet(f) for f in pfiles if f.name != "expected.parquet"], ignore_index=True)
    out = []
    for (kind, method, test, lam), g in pl_rows.groupby(["placebo", "method", "test", "window"], dropna=False):
        r = {"lineage": "B_plasma", "placebo": kind, "draw_set": "stored", "method": method, "test": test,
             "window": lam, "halves": "donor" if method == "M7" else "",
             **_rate_row(g["n_events"], g["n_tests"], pooled=method != "M10"),
             "abs_spearman_u_median": float(np.median(np.abs(g["spearman_u"])))}
        size_row = kind == "two_group" and ((method in ("M1", "M13") and test == "tf_leads") or
                                            (method in ("M3", "M10") and test == "two_sided") or
                                            (method == "M7" and test == "theta_expected"))
        r["label"] = (_label(r["lo"], r["hi"]) if r["n_tests"] else "none") if size_row else ""
        if "mean_abs_theta_expected" in g:
            r["mean_abs_theta_expected"] = float(g["mean_abs_theta_expected"].mean())
        out.append(r)
    extra = sorted((root / "placebo_extra").glob("*.parquet"))
    draws = pl_rows[pl_rows["method"] == "M10"][["lineage", "placebo", "ordering", "window", "T", "p", "J"]]
    draws = draws.assign(draw_set="stored")
    if extra:
        ex = pd.concat([pd.read_parquet(f) for f in extra], ignore_index=True)
        draws = pd.concat([draws, ex.assign(placebo="two_group", ordering=[f"two_group{d:04d}" for d in ex["draw"]],
                                            draw_set="extra")[draws.columns]], ignore_index=True)
        stored = pl_rows[(pl_rows["placebo"] == "two_group") & (pl_rows["method"] == "M10")]
        for lam in WINDOWS:
            a = stored[np.isclose(stored["window"], lam)]["p"].to_numpy(float)
            b = ex[np.isclose(ex["window"], lam)]["p"].to_numpy(float)
            allp = np.r_[a, b]
            r = {"lineage": "B_plasma", "placebo": "two_group", "draw_set": "all", "method": "M10",
                 "test": "two_sided", "window": lam, "halves": "",
                 **_rate_row((allp <= ALPHA).astype(int), np.ones(allp.size), pooled=False)}
            r["label"] = _label(r["lo"], r["hi"])
            out.append(r)
    save(pd.DataFrame(out), "placebo")
    save(draws, "placebo_m10_draws")

    # diagnostics and named pairs
    save(_diagnostics(root_dir, lins, design_dir, pt_root), "diagnostics")
    save(_named_pairs(pairs, m7, lam0), "pairs_named")
    bal = pd.concat([pd.read_parquet(root_dir / lin / "matching_balance.parquet") for lin in lins], ignore_index=True)
    lev = pd.concat([pd.read_parquet(root_dir / lin / "matching_levels.parquet") for lin in lins], ignore_index=True)
    save(bal, "matching_balance")
    save(lev, "matching_levels")
    return written


def _kish(design_dir: Path) -> float:
    d = pd.read_csv(design_dir / "design_lineages.csv").set_index("lineage")
    return float(d.loc["B_plasma", "kish_donors"])


def _diagnostics(root_dir: Path, lins, design_dir: Path, pt_root: Path) -> pd.DataFrame:
    rows = []
    design = pd.read_csv(design_dir / "design_lineages.csv").set_index("lineage")
    for lin in lins:
        g = pd.read_parquet(root_dir / lin / "genes.parquet")
        p = pd.read_parquet(root_dir / lin / "pairs.parquet")
        e2 = p[p["in_e2"]]
        cls = g.set_index("ensembl_id")["cls"]
        tf_cls, tg_cls = cls.reindex(e2["tf"]).to_numpy(), cls.reindex(e2["target"]).to_numpy()
        q = {"n_cells": design.loc[lin, "n_cells"], "n_donors": design.loc[lin, "n_donors"],
             "kish_donors": design.loc[lin, "kish_donors"], "n_donors_rule": design.loc[lin, "n_donors_rule"],
             "donor_rule_pass": float(bool(design.loc[lin, "donor_rule_pass"])),
             "donor_half_spearman_median": design.loc[lin, "donor_half_spearman_median"],
             "donor_half_spearman_min": design.loc[lin, "donor_half_spearman_min"],
             "proj_placebo_abs_spearman_median": design.loc[lin, "proj_placebo_abs_spearman_median"],
             "libsize_placebo_spearman": design.loc[lin, "libsize_placebo_spearman"],
             "gap": design.loc[lin, "gap"], "gap_flag": float(bool(design.loc[lin, "gap_flag"])),
             "n_e2": len(e2), "n_e2_tfs": e2["tf"].nunique(), "n_e2_targets": e2["target"].nunique(),
             "monotone_tf_pair_share": float(np.mean(tf_cls == cv.MONOTONE)) if len(e2) else math.nan,
             "landmark_tf_pair_share": float(np.mean(e2["landmark"])) if len(e2) else math.nan,
             "both_monotone_pair_share": float(np.mean(e2["both_monotone"])) if len(e2) else math.nan,
             "monotone_target_pair_share": float(np.mean(tg_cls == cv.MONOTONE)) if len(e2) else math.nan,
             "n_reference_genes": int(g["in_reference"].sum())}
        ref = g[g["in_reference"]]
        q["monotone_share_tfs"] = float(np.mean(ref.loc[ref["is_tf"], "cls"] == cv.MONOTONE))
        q["monotone_share_nontf"] = float(np.mean(ref.loc[~ref["is_tf"], "cls"] == cv.MONOTONE))
        for k, v in q.items():
            rows.append({"lineage": lin, "state": "all", "quantity": k, "value": float(v)})
        cells = pd.read_parquet(pt_root / lin / "cells.parquet", columns=["donor", "state", "u"])
        for state, c in cells.groupby("state"):
            rk = stats.rankdata(c["u"].to_numpy())
            dm = pd.Series(rk).groupby(c["donor"].to_numpy()).transform("mean").to_numpy()
            tot = float(((rk - rk.mean()) ** 2).sum())
            share = float(((dm - rk.mean()) ** 2).sum() / tot) if tot > 0 else math.nan
            rows.append({"lineage": lin, "state": state, "quantity": "donor_share", "value": share})
            rows.append({"lineage": lin, "state": state, "quantity": "n_cells", "value": float(len(c))})
    return pd.DataFrame(rows)


NAMED = (("IRF4", "PRDM1"), ("PRDM1", "XBP1"), ("IRF4", "XBP1"), ("PRDM1", "PAX5"), ("PAX5", "PRDM1"),
         ("PRDM1", "BCL6"), ("BCL6", "PRDM1"), ("BACH2", "PRDM1"), ("IRF4", "BCL6"), ("BCL6", "IRF4"),
         ("XBP1", "PRDM1"))


def _named_pairs(pairs: pd.DataFrame, m7: pd.DataFrame, lam0: float) -> pd.DataFrame:
    """The B cell to plasma cell regulators of ``leadlag.diagnostics`` (IRF4, PRDM1, XBP1) and their usual
    partners, where they are E2 pairs, and every BH-significant M7 pair at the primary window."""
    prim = m7[(m7["analysis"] == "primary") & np.isclose(m7["window"].fillna(-1), lam0)]
    tp = prim[prim["statistic"] == "theta_P"].set_index("pair")
    ts = prim[prim["statistic"] == "theta_S"].set_index("pair")
    e2 = pairs[pairs["in_e2"]]
    tp = tp.reindex(e2.index)
    c = hs.bh_calls(tp["p"].fillna(1.0).to_numpy(float), tp["estimate"].to_numpy(float),
                    tp["estimable"].fillna(False).to_numpy(bool))
    lab = pd.Series(c.label, index=e2.index)
    pick = set(e2.index[c.significant])
    named = {(a, b) for a, b in NAMED}
    for i, r in e2.iterrows():
        if (r["tf_symbol"], r["target_symbol"]) in named:
            pick.add(i)
    rows = []
    tok = f"{int(round(lam0 * 100)):03d}"
    for i in sorted(pick):
        r = e2.loc[i]
        row = {"tf": r["tf_symbol"], "target": r["target_symbol"], "named": (r["tf_symbol"], r["target_symbol"])
               in named, "theta_p": tp.loc[i, "estimate"], "lo": tp.loc[i, "lower"], "hi": tp.loc[i, "upper"],
               "p": tp.loc[i, "p"], "call": lab.loc[i], "rho0": r[f"rho0_L{tok}"], "peak_lag": r[f"peak_lag_L{tok}"],
               "landmark": bool(r["landmark"]), "both_monotone": bool(r["both_monotone"])}
        if i in ts.index:
            row.update(theta_s=ts.loc[i, "estimate"], lo_s=ts.loc[i, "lower"], hi_s=ts.loc[i, "upper"],
                       p_s=ts.loc[i, "p"])
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sagmb.leadlag.app_example", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="compute the raw results of one lineage")
    r.add_argument("--lineage", default="B_plasma", choices=LINEAGES)
    r.add_argument("--parts", nargs="+", default=["primary", "placebo"],
                   choices=["primary", "placebo", "placebo_two_group", "placebo_other", "extra"])
    r.add_argument("--force", action="store_true", help="recompute the primary part even when its files exist")
    r.add_argument("--quick", action="store_true", help="small B, few halves and placebos, another folder")
    t = sub.add_parser("tables", help="write data/sagmb/tables/app_leadlag_*.csv from the raw results")
    t.add_argument("--root", type=Path, default=OUT_DIR)
    t.add_argument("--out-dir", type=Path, default=common.TABLES)
    a = ap.parse_args(argv)
    if a.command == "run":
        run(a.lineage, a.parts, force=a.force, quick=a.quick)
        return 0
    for p in tables(a.root, a.out_dir):
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
