"""Tests of ``sagmb.leadlag.pseudotime`` on synthetic extracts: counts simulated along a latent time with donors,
tissues and the lineage states of PRESPECIFIED leadlag (no network; the ``data`` tests read local files only)."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import itertools
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sagmb import common
from sagmb.data import extract as E
from sagmb.data import extracted as ex
from sagmb.data import states
from sagmb.leadlag import pseudotime as pt

SRC = Path(__file__).resolve().parents[2] / "src"
LL = common.PRESPECIFIED["leadlag"]
N_LOW = 20
FORCED = slice(N_LOW, N_LOW + 60)
TFS = slice(100, 106)                       # Lambert TFs that no reference names (forced by the TF rule)
IG_COL0 = 200                               # first column of the ig-class genes of make_extract(ig=...)
IG_SYMBOLS = ("IGKC", "JCHAIN", "IGHA1", "IGHG1", "IGHM", "IGLC2", "IGHA2", "IGHG3", "IGLC1", "IGHD", "IGKV1-5",
              "IGHV3-23")


@pytest.fixture(scope="module", autouse=True)
def _threads():
    pt.limit_threads(2)


# ----------------------------------------------------------------------------
# Synthetic extract
# ----------------------------------------------------------------------------


def make_extract(d: Path, n_donors: int = 10, per_donor: int = 100, p: int = 400, seed: int = 0,
                 dataset: str = "immune", ig: tuple = ()) -> dict:
    """An extract directory in the format of ``sagmb.data.extracted`` holding a B -> plasma lineage.

    Tissues T1 and T2 hold both states; T3 holds only B cells (dropped by the tissue rule).  Extra rows that the
    lineage rule must exclude: 5' cells, cells outside the cap, a non-lineage label, a generic label and one cell
    below the QC library threshold.  Genes 100-105 are TFs; the last three genes are of dominant classes.  ``ig``:
    symbols of the ig class given to the genes from column IG_COL0 on (expressed, not forced, 20 times higher in
    plasma cells; outside lib_decontx_nondom, as every dominant-class gene).
    """
    rng = np.random.default_rng(seed)
    ens = [f"ENSG9{i:07d}" for i in range(p)]
    sym = [f"G{i:04d}" for i in range(p)]
    sym[p - 1], sym[p - 2], sym[p - 3] = "MT-FAKE1", "MT-FAKE2", "RPL99"
    sym[IG_COL0:IG_COL0 + len(ig)] = list(ig)
    is_tf = np.zeros(p, bool)
    is_tf[TFS] = True
    genes = pd.DataFrame({"col": np.arange(p), "source_col": np.arange(p), "ensembl_id": ens, "symbol": sym,
                          "feature_name": sym, "gene_class": [ex.gene_class(s) for s in sym], "is_tf": is_tf})
    recs = []

    def add(donor, tissue, cell_type, tau, stratum="3p", in_cap=True, n=1):
        for _ in range(n):
            recs.append(dict(donor_id=donor, tissue_in_publication=tissue, cell_type=cell_type, stratum=stratum,
                             in_cap=in_cap, tau=float(tau() if callable(tau) else tau)))

    for k in range(n_donors):
        don = f"D{k:02d}"
        for tissue in ("T1", "T2"):
            add(don, tissue, "B cell", lambda: rng.uniform(0.0, 0.6), n=int(per_donor * 0.3))
            add(don, tissue, "plasma cell", lambda: rng.uniform(0.6, 1.0), n=int(per_donor * 0.2))
        add(don, "T3", "B cell", lambda: rng.uniform(0.0, 0.6), n=6)
        add(don, "T1", "B cell", lambda: rng.uniform(0.0, 0.6), stratum="5p", n=3)
        add(don, "T1", "plasma cell", lambda: rng.uniform(0.6, 1.0), in_cap=False, n=2)
        add(don, "T1", "CD8-positive, alpha-beta T cell", 0.5, n=3)
        add(don, "T1", "T cell", 0.5, n=2)
    cells = pd.DataFrame(recs)
    n = len(cells)
    tau = cells["tau"].to_numpy()
    a = rng.uniform(0.3, 2.0, p)
    b = rng.uniform(-2.0, 2.5, p)
    c = rng.uniform(0.0, 1.0, p)
    donor_eff = {f"D{k:02d}": rng.normal(0, 0.1) for k in range(n_donors)}
    de = cells["donor_id"].map(donor_eff).to_numpy()
    mu = np.exp(a + b / (1.0 + np.exp(-(tau[:, None] - c) / 0.08)) + de[:, None])
    mu[:, :N_LOW] = 0.002                                   # genes detected in well under 1% of cells
    mu[cells["cell_type"].str.contains("T cell").to_numpy()] *= 0.5
    if ig:                                                  # no draw: the fixture without ig genes is unchanged
        mu[:, IG_COL0:IG_COL0 + len(ig)] *= np.where(cells["cell_type"].eq("plasma cell").to_numpy(), 20.0,
                                                     1.0)[:, None]
    Y = rng.poisson(mu).astype(np.int32)
    Y[0] = 0
    Y[0, N_LOW:N_LOW + 210] = 1                             # a B cell below the QC library threshold
    dom = genes["gene_class"].to_numpy() != ""
    cells["row"] = np.arange(n)
    cells["source_row"] = np.arange(n) * 3
    cells["observation_joinid"] = [f"obs{i:05d}" for i in range(n)]
    cells["assay"] = np.where(cells["stratum"] == "3p", "10x 3' v3", "10x 5' v2")
    for col in ("10X_run", "sample_id", "sex", "development_stage", "compartment", "free_annotation",
                "broad_cell_class", "_scvi_batch"):
        cells[col] = "x"
    cells["manually_annotated"] = True
    cells["block_id"] = [ex.block_id(r.donor_id, r.tissue_in_publication, r.cell_type, r.stratum)
                         for r in cells.itertuples()]
    cells["block_n_qc"] = cells.groupby("block_id")["row"].transform("size")
    cells["block_eligible"] = cells["block_n_qc"] >= 50
    cells["lineage_state"] = cells["cell_type"].isin(["B cell", "plasma cell"])
    cells["cap_rank"] = cells.groupby("block_id").cumcount()
    cells["lib_decontx_all"] = Y.sum(axis=1)
    cells["lib_decontx_nondom"] = Y[:, ~dom].sum(axis=1) + rng.integers(0, 50, n)   # + non-coding source genes
    cells["ngenes_decontx"] = (Y > 0).sum(axis=1)
    cells["lib_raw_all"] = cells["lib_decontx_all"]
    cells["lib_raw_nondom"] = cells["lib_decontx_nondom"]
    cells["ngenes_raw"] = cells["ngenes_decontx"]
    paths = ex.paths(dataset, d)
    common.ensure_dir(d)
    cells[ex.CELL_COLUMNS].to_parquet(paths["cells"], index=False)
    genes[ex.GENE_COLUMNS].to_parquet(paths["genes"], index=False)
    ex.write_csr(paths["decontx"], sp.csr_matrix(Y), "decontx", {"source_sha256": "synthetic"})
    # the library rule the classes and lib_decontx_nondom follow (as the extract records it per layer)
    common.write_json({"source": {"display_path": "synthetic", "sha256": "synthetic"}, "dataset": dataset,
                       "layers": {"decontx": {"library_rule_sha256": E.library_rule()["sha256"]}}}, paths["meta"])
    forced = {e: "hgnc_approved" for e in ens[FORCED]}
    return {"dir": d, "cells": cells, "genes": genes, "Y": Y, "forced": forced, "tau": tau}


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    return make_extract(tmp_path_factory.mktemp("extract") / "immune")


@pytest.fixture(scope="module")
def fx_ig(tmp_path_factory):
    """The synthetic lineage with expressed ig-class genes (they enter the gene split, unlike mt, rp and hb)."""
    return make_extract(tmp_path_factory.mktemp("extract_ig") / "immune", ig=IG_SYMBOLS)


@pytest.fixture
def out(tmp_path, monkeypatch):
    """Default locations moved into tmp (OUT, OUT_EXT, TABLES), so that no test can write the real ones."""
    monkeypatch.setattr(common, "OUT", tmp_path / "out")
    monkeypatch.setattr(common, "OUT_EXT", tmp_path / "out_ext")
    monkeypatch.setattr(common, "TABLES", tmp_path / "committed_tables")
    return tmp_path


def _run(fx, out, sub: str = "pt", **kw):
    kw.setdefault("n_halves", 0)
    return pt.run_lineage("B_plasma", extract_dir=fx["dir"], out=out / sub, forced=fx["forced"], force_busy=True,
                          log=lambda m: None, **kw)


# ----------------------------------------------------------------------------
# PRESPECIFIED literals and small statistics
# ----------------------------------------------------------------------------


def test_constants_match_the_prespecified_text():
    from fractions import Fraction
    assert f">= {pt.TISSUE_MIN_CELLS} cells" in LL["lineage_tissue_rule"] and pt.TISSUE_MIN_CELLS == 50
    assert ">= 1%" in LL["gene_split"]["expressed"] and pt.EXPRESSED_MIN_FRAC == Fraction(1, 100)
    assert "(" + ", ".join(pt.FORCED_REFERENCES) + ";" in LL["gene_split"]["forced_evaluation"]
    assert "1/2 ordering set O, 1/4 plasmode ordering set O2, 1/4 evaluation set" in LL["gene_split"]["other_genes"]
    lab = pt.SPLIT_PATTERN
    assert lab.count("O") / len(lab) == 0.5 and lab.count("O2") / len(lab) == 0.25 == lab.count("E_extra") / len(lab)
    assert pt._split_shares_match()
    root = LL["dpt"]["root"]
    assert pt.DC_STATIONARY_EVAL == 0.9994 and "largest eigenvalue below 0.9994" in root
    assert "eigenvalue < 0.9994" in root and "multiplied by lambda/(1 - lambda)" in root
    assert pt.EXTREME_FRAC == Fraction(1, 10) and "ceil(0.10 n_root)" in root
    assert pt.ROOT_AUC_FLAG == 0.75 and "AUC < 0.75 is flagged and kept" in root
    assert "the last state of lineages.<lineage>.states" in root and "cells.parquet row order" in root
    # the wording choose_root implements (orientation, flags, rank and share, the connected-graph case)
    assert "(equal medians keep the sign of X_diffmap; a run without terminal-state cells keeps it, has an " \
           "undefined AUC and is flagged as an AUC < 0.75 run)" in root
    assert "(X_diffmap[:, 1] when the kNN graph is connected and its second eigenvalue is below 0.9994)" in root
    assert "the oriented-DC1 rank of the root among the root-state cells (1 = smallest)" in root
    assert "the share of root-state cells with a smaller oriented DC1 than the root" in root
    assert pt.ROOT_JITTER_FRAC == Fraction(1, 10)
    jit = LL["half_samples"]["root_jitter"]
    assert "ceil(0.10 x size of the half's extreme set)" in jit
    assert "ties by the lowest position in the half's cell order" in jit
    assert "stream leadlag.half_root.<lineage>.<kind>.h<iii> (half id zero-padded to 3 digits)" in jit
    assert (pt.GAP_THRESHOLD, pt.GAP_CELL_FRAC) == (LL["gap_flag"]["threshold"], LL["gap_flag"]["window_cell_frac"])
    assert (pt.GAP_THRESHOLD, pt.GAP_CELL_FRAC) == (0.2, 0.005)
    assert pt.N_PROJECTIONS == 20 and pt.N_TWO_GROUP == 20
    po = LL["placebo_orderings"]
    assert po["two_group"].startswith("20 placebo orderings per lineage")
    assert "(stream leadlag.placebo_two_group.<lineage>.<jj>, j zero-padded to 2 digits)" in po["two_group"]
    assert "(stream leadlag.placebo_two_group.<lineage>.<jj>.<kind>.h<iii>)" in po["two_group"]
    assert "over all lineage cells of the run (or half)" in po["two_group"]
    assert po["library_size_rank"] == ("u of lib_<layer>_nondom (shared.library_genes) over the run's cells with a "
                                       "finite DPT")
    assert "the library-size placebo of a half is the u of lib_<layer>_nondom over the half's cells with a finite " \
           "half DPT" in po["half_samples"]
    assert "up to floating-point rounding (checked in every run on the scores)" in po["half_samples"]
    assert "(its SHA-256 is stored with the halves)" in po["half_samples"]
    assert "O and O2 genes of a class of shared.dominant_gene_regex (ig) stay ordering features but are outside " \
           "lib_O and lib_O2" in LL["ordering_library"]
    assert "O and O2 genes of shared.library_genes (gene_class empty; gene_split.csv)" in LL["ordering_library"]
    assert LL["dpt"]["time"] == "quantile scale u = (midrank(t) - 1/2) / n"
    assert pt.primary_stratum() == "3p"
    assert set(pt.LINEAGES) == {"B_plasma", "mono_macro", "AT2_AT1"}
    assert pt.HALF_STATE_MIN == LL["donor_rule"]["min_cells_per_tertile"]
    txt = LL["temporal_r2"]
    assert (pt.R2_BANDWIDTH, pt.R2_BINS, pt.R2_BACKFIT_ITERS) == (0.05, 400, 10)
    assert "h = 0.05" in txt and "on 400 equal bins of u" in txt and "backfitting (10 iterations" in txt
    assert pt.LITERATURE_SHA256 in LL["literature_subset"]
    assert "log1p(1e4 Y_O / lib_O)" in LL["ordering_library"] and "log1p(1e4 Y_O2 / lib_O2)" in LL["ordering_library"]


def test_prespecified_keys_read_exist_and_exclude_the_f1_keys():
    assert set(pt.PSEUDOTIME_KEYS) <= set(LL) and set(pt.SHARED_KEYS) <= set(common.PRESPECIFIED["shared"])
    not_read = {"root_segment_sensitivity", "confirmatory", "placebo_reporting", "control_pools",
                "monotonicity_class", "half_rise_position"}
    assert not_read <= set(LL) and not set(pt.PSEUDOTIME_KEYS) & not_read
    # every key the S1 stage reads is in the tuple; every other leadlag key is one of the G1 keys above, which
    # no S1 stage reads, or a key of the F1 write (the F1 write adds no key that an S1 stage reads)
    from sagmb import decisions_f1
    f1 = decisions_f1.PRE
    assert set(LL) - set(pt.PSEUDOTIME_KEYS) == not_read | set(f1["leadlag"])
    assert not set(pt.PSEUDOTIME_KEYS) & set(f1["leadlag"]) and not set(pt.SHARED_KEYS) & set(f1["shared"])
    # the state rule reads shared.state_map and shared.excluded_states (sagmb.data.states); the descriptive
    # shared.state_definition is read by no part of this stage
    assert {"state_map", "excluded_states", "dominant_gene_regex", "library_genes"} <= set(pt.SHARED_KEYS)
    assert "state_definition" not in pt.SHARED_KEYS
    used = pt.prespecified_used()
    assert set(used["keys"]) == {f"leadlag.{k}" for k in pt.PSEUDOTIME_KEYS} | {f"shared.{k}" for k in pt.SHARED_KEYS}
    h = pt.prespecified_hashes()
    assert set(h) == {"leadlag", "shared"} and h["leadlag"] != common.prespecified_hash(["leadlag"])


def test_prespecified_hashes_follow_only_the_keys_read(monkeypatch):
    h0 = pt.prespecified_hashes()
    monkeypatch.setitem(LL, "confirmatory", "changed at F1")
    monkeypatch.setitem(LL, "new_c2_key_of_f1", "x")
    monkeypatch.setitem(common.PRESPECIFIED["cond"], "unit_statistic", "changed")
    monkeypatch.setitem(common.PRESPECIFIED["sim"], "leadlag_root", "changed")
    monkeypatch.setitem(common.PRESPECIFIED["shared"], "alpha", 0.01)
    monkeypatch.setitem(common.PRESPECIFIED["shared"], "state_definition", "reworded (descriptive, not read)")
    assert pt.prespecified_hashes() == h0
    monkeypatch.setitem(LL, "gap_flag", dict(LL["gap_flag"], threshold=0.3))
    assert pt.prespecified_hashes()["leadlag"] != h0["leadlag"]
    # the dominant classes decide the gene classes, hence lib_O and lib_O2 (and the split's excluded classes; that
    # the libraries follow the classes of the current regex: test_libraries_follow_the_current_library_rule)
    sh = common.PRESPECIFIED["shared"]
    regex0 = sh["dominant_gene_regex"]
    monkeypatch.setitem(sh, "dominant_gene_regex", dict(regex0, ig=r"^(IGKC|JCHAIN)$"))
    assert pt.prespecified_hashes()["shared"] != h0["shared"]
    monkeypatch.setitem(sh, "dominant_gene_regex", regex0)
    assert pt.prespecified_hashes()["shared"] == h0["shared"]                   # each key on its own
    monkeypatch.setitem(sh, "library_genes", "other")
    assert pt.prespecified_hashes()["shared"] != h0["shared"]


def test_quantile_time_formula():
    u = pt.quantile_time([0.1, 0.3, 0.3, 0.9, np.inf, np.nan])
    np.testing.assert_allclose(u[:4], [0.125, 0.5, 0.5, 0.875])
    assert np.isnan(u[4:]).all()
    v = pt.quantile_time(np.random.default_rng(1).normal(size=1001))
    assert abs(v.mean() - 0.5) < 1e-12 and v.min() == 0.5 / 1001


def test_gap_statistic():
    t = np.r_[np.linspace(0, 0.4, 500), np.linspace(0.7, 1.0, 500)]
    assert pt.gap_statistic(t) == pytest.approx(0.3, abs=0.01)
    t2 = np.r_[t, np.full(4, 0.55)]                 # 4 cells inside: fewer than 0.5% of 1004 (= 5.02)
    assert pt.gap_statistic(t2) == pytest.approx(0.3, abs=0.01)
    t3 = np.r_[t, np.full(6, 0.55)]                 # 6 cells: no longer a gap of 0.3
    assert pt.gap_statistic(t3) < 0.2
    assert pt.gap_statistic(np.linspace(0, 1, 1000)) < 0.01
    assert math.isnan(pt.gap_statistic([1.0, 1.0]))
    # window_cell_frac x n an exact integer (0.005 x 600 = 3): fewer than 3 cells, i.e. m = 2 (exact arithmetic)
    t4 = np.r_[np.linspace(0, 0.4, 297), np.full(3, 0.55), np.linspace(0.7, 1.0, 300)]
    assert pt.gap_statistic(t4) < 0.2
    t5 = np.r_[np.linspace(0, 0.4, 298), np.full(2, 0.55), np.linspace(0.7, 1.0, 300)]
    assert pt.gap_statistic(t5) == pytest.approx(0.3, abs=0.01)
    assert all(pt._ceil_frac(pt._frac(0.1), n) == -(-n // 10) for n in range(1, 3000))
    assert all(pt._ceil_frac(pt._frac(0.005), n) == -(-n // 200) for n in range(1, 3000))
    assert pt._ceil_frac(pt._frac(0.07), 100) == 7 and math.ceil(0.07 * 100) == 8      # where a float product errs


def test_cramers_v_and_kish():
    a = np.repeat(["x", "y"], 100)
    assert pt.cramers_v(a, a) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert pt.cramers_v(rng.integers(0, 3, 5000), rng.integers(0, 10, 5000)) < 0.05
    assert math.isnan(pt.cramers_v(np.zeros(10), np.arange(10)))
    assert pt.kish_n(np.repeat(["a", "b", "c", "d"], 25)) == pytest.approx(4.0)
    assert pt.kish_n(np.repeat(["a", "b"], [90, 10])) == pytest.approx(100 ** 2 / (90 ** 2 + 10 ** 2))
    assert math.isnan(pt.kish_n([]))


def _diffmap_case(n=300, seed=0):
    """A diffusion map with a stationary component (1.0), a near-stationary one (0.9995, not below the threshold)
    and DC1 at column 2 (0.9); root-state cells sit at large DC1, terminal cells at small (orientation flips)."""
    rng = np.random.default_rng(seed)
    root = np.zeros(n, bool)
    root[: n // 2] = True
    term = ~root
    dm = np.c_[np.full(n, 0.05), rng.normal(size=n), np.where(root, 1.0, -1.0) + rng.normal(0, 0.3, n),
               rng.normal(size=n), rng.normal(0, 0.1, n)].astype(np.float32)
    ev = np.array([1.0, 0.9995, 0.9, 0.6, -0.2], dtype=np.float32)
    return dm, ev, root, term


def _brute_root(dm, ev, root, term, frac=0.10):
    dc = dm[:, 2].astype(float)
    if np.median(dc[term]) < np.median(dc[root]):
        dc = -dc
    idx = np.flatnonzero(root)
    m = -(-idx.size // 10)
    ext = sorted(idx, key=lambda i: (dc[i], i))[:m]
    keep = ev < 0.9994
    w = ev[keep].astype(float) / (1 - ev[keep].astype(float))
    Z = dm[:, keep].astype(float) * w
    sums = {i: sum(np.linalg.norm(Z[i] - Z[j]) for j in ext) for i in ext}
    med = min(ext, key=lambda i: (sums[i], i))
    near = sorted(ext, key=lambda i: (np.linalg.norm(Z[i] - Z[med]), i))
    return dc, ext, med, near


def test_choose_root_a5_rule():
    dm, ev, root, term = _diffmap_case()
    r, med, info = pt.choose_root(dm, ev, root, term)
    dc, ext, med_b, _ = _brute_root(dm, ev, root, term)
    assert r == med == med_b and root[r]
    assert info["dc1"] == 2 and info["dc1_sign"] == -1 and info["n_extreme"] == len(ext) == 15
    assert info["orientation"] == "terminal_median_above_root_median" and info["n_root_candidates"] == 1
    assert info["dc1_auc"] == pytest.approx(pt.dc1_auc(dc, term, root)) and info["dc1_auc"] > 0.9
    assert not info["auc_flag"]
    assert info["root_dc1_rank"] == 1 + int((dc[root] < dc[r]).sum()) <= 15
    assert info["root_share_beyond"] == pytest.approx((info["root_dc1_rank"] - 1) / root.sum())
    # the eigenvalue threshold is scanpy's (< 0.9994 on the stored float32 value): the 0.9995 component is skipped
    assert pt.dpt_space(dm, ev)[1].tolist() == [False, False, True, True, True]
    # deterministic: the same inputs give the same root
    assert pt.choose_root(dm, ev, root, term)[0] == r


def test_choose_root_jitter_draws_near_the_medoid():
    dm, ev, root, term = _diffmap_case(n=600, seed=3)
    _, ext, med, near = _brute_root(dm, ev, root, term)
    k = -(-len(ext) // 10)                                     # ceil(0.10 x 30) = 3
    picks = set()
    for s in range(200):
        r, m, info = pt.choose_root(dm, ev, root, term, pt.ROOT_JITTER_FRAC, np.random.default_rng(s))
        assert m == med and info["n_root_candidates"] == k == 3
        picks.add(r)
    assert picks == set(near[:k]) and med in picks


def test_choose_root_ties_flags_and_failures():
    n = 40
    root = np.r_[np.ones(20, bool), np.zeros(20, bool)]
    dm = np.zeros((n, 3), np.float32)
    dm[:, 0] = 0.1
    dm[20:, 1] = 1.0                                          # DC1 ties within the root state: lowest positions win
    ev = np.array([1.0, 0.5, 0.2], np.float32)
    r, med, info = pt.choose_root(dm, ev, root, ~root)
    assert r == med == 0 and info["n_extreme"] == 2 and info["root_dc1_rank"] == 1 and info["dc1_auc"] == 1.0
    # no terminal-state cells: the sign is kept, the AUC is undefined and the run flagged
    r2, _, info2 = pt.choose_root(dm, ev, root, np.zeros(n, bool))
    assert info2["orientation"] == "undefined_no_terminal_cells" and info2["auc_flag"] and math.isnan(info2["dc1_auc"])
    # an AUC below 0.75 is flagged (kept)
    dmx = dm.copy()
    dmx[:, 1] = np.random.default_rng(0).normal(size=n)
    infx = pt.choose_root(dmx, ev, root, ~root)[2]
    assert infx["auc_flag"] is (infx["dc1_auc"] < 0.75)
    with pytest.raises(ValueError):
        pt.choose_root(dm, ev, np.zeros(n, bool), ~root)
    with pytest.raises(ValueError, match="below"):
        pt.choose_root(dm, np.array([1.0, 0.9999, 0.9995], np.float32), root, ~root)


def test_choose_root_equal_medians_keep_the_sign():
    """leadlag.dpt.root: DC1 is multiplied by -1 only when its terminal-state median is below its root-state median;
    equal medians keep the sign of X_diffmap, so the extreme set holds the root-state cells of smallest raw DC1."""
    n = 40
    root = np.r_[np.ones(20, bool), np.zeros(20, bool)]
    dm = np.zeros((n, 3), np.float32)
    dm[:, 0] = 0.1
    dm[:20, 1] = np.arange(20) - 9.5                           # root-state cells: median 0
    dm[20:, 1] = 2 * (np.arange(20) - 9.5)                     # terminal-state cells: median 0 as well
    ev = np.array([1.0, 0.5, 0.2], np.float32)
    assert np.median(dm[20:, 1]) == np.median(dm[:20, 1]) == 0.0
    r, med, info = pt.choose_root(dm, ev, root, ~root)
    assert info["dc1"] == 1 and info["dc1_sign"] == 1 and info["n_extreme"] == 2
    assert r == med == 0 and info["root_dc1_rank"] == 1 and info["root_share_beyond"] == 0.0   # DC1 unchanged
    assert info["dc1_auc"] == pytest.approx(0.5) and info["auc_flag"]
    # a terminal median just below the root median flips the sign: the extreme set is then the largest raw DC1
    dm2 = dm.copy()
    dm2[20:, 1] -= 0.25
    r2, med2, info2 = pt.choose_root(dm2, ev, root, ~root)
    assert info2["dc1_sign"] == -1 and r2 == med2 == 18 and info2["root_dc1_rank"] == 2


def test_dpt_space_is_scanpys_weighted_part():
    """scanpy's DPT of the root = sqrt(weighted part (dpt_space) + unweighted stationary part), rescaled to max 1."""
    import anndata as ad
    import scanpy as sc
    rng = np.random.default_rng(4)
    t = np.sort(rng.uniform(size=300))
    X = np.c_[np.sin(3 * t), np.cos(3 * t), t] + rng.normal(0, 0.05, (300, 3))
    b = ad.AnnData(X=X.astype(np.float32))
    sc.pp.neighbors(b, n_neighbors=15, use_rep="X", transformer="sklearn", random_state=0)
    sc.tl.diffmap(b, n_comps=10, random_state=0)
    b.uns["iroot"] = 0
    sc.tl.dpt(b, n_dcs=10)
    Z, keep = pt.dpt_space(b.obsm["X_diffmap"], b.uns["diffmap_evals"])
    stat = np.asarray(b.obsm["X_diffmap"], float)[:, ~keep]
    d = np.sqrt(((Z - Z[0]) ** 2).sum(axis=1) + ((stat - stat[0]) ** 2).sum(axis=1))
    np.testing.assert_allclose(d / d.max(), b.obs["dpt_pseudotime"].to_numpy(), rtol=1e-4, atol=1e-5)
    assert keep.sum() == 9 and not keep[0]


def test_run_ordering_excludes_cells_without_an_ordering_library():
    rng = np.random.default_rng(0)
    n, p = 220, 40
    tau = np.sort(rng.uniform(size=n))
    Y = rng.poisson(np.exp(1 + 2 * np.outer(tau, rng.uniform(-1, 1, p)))).astype(np.int32)
    Y[[5, 100]] = 0                                           # two cells with lib_O = 0
    lib = Y.sum(axis=1)
    x = pt.ordering_expression(sp.csr_matrix(Y), lib)
    root, term = tau < 0.4, tau >= 0.7
    res = pt.run_ordering(x, [f"g{i}" for i in range(p)], lib > 0, root, term)
    assert res.status == "ok" and res.n_excluded == 2 and res.n_nonfinite == 0
    assert np.isnan(res.dpt[[5, 100]]).all() and np.isnan(res.u[[5, 100]]).all()
    assert np.isfinite(res.u[lib > 0]).all() and res.u[lib > 0].max() < 1 and root[res.root]
    np.testing.assert_allclose(np.sort(res.u[lib > 0]), (np.arange(n - 2) + 0.5) / (n - 2))
    with pytest.raises(ValueError):
        ex.log1p_cp10k(sp.csr_matrix(Y), lib)                # the shared helper refuses lib = 0


def test_ordering_library_leaves_out_dominant_class_genes():
    """leadlag.ordering_library: lib_O sums only the O genes of shared.library_genes (gene_class empty); an ig gene
    stays a column of x_O, and a cell whose O counts are all of ig genes has lib_O = 0, a zero row and is excluded."""
    genes = pd.DataFrame({"gene_class": ["", "ig", "", "ig", np.nan]})
    m = pt.library_columns(genes)
    assert m.tolist() == [True, False, True, False, True]
    Y = sp.csr_matrix(np.array([[1, 5, 2, 0, 0], [0, 3, 0, 4, 0], [2, 0, 0, 0, 1]], dtype=np.int32))
    lib = pt.ordering_library(Y, m)
    assert lib.tolist() == [3.0, 0.0, 3.0] and lib.dtype == np.float64
    x = pt.ordering_expression(Y, lib)
    assert x.shape == (3, 5) and x.dtype == np.float32
    np.testing.assert_allclose(x[0].toarray().ravel(), np.log1p(1e4 * np.array([1, 5, 2, 0, 0]) / 3), rtol=1e-6)
    assert x[1].nnz == 0                                     # ig counts only: lib_O = 0, a zero row
    with pytest.raises(ValueError, match="one library flag"):
        pt.ordering_library(Y, m[:4])
    # an expressed, non-forced ig gene is split like any other gene (only mt, rp and hb are excluded classes)
    g, nz, mean, forced = _genes()
    g.loc[250, ["symbol", "gene_class"]] = ["IGKC", ex.gene_class("IGKC")]
    s = pt.gene_split(g, nz, N_CELLS, mean, forced, "B_plasma")
    assert s.loc[250, "gene_class"] == "ig" and s.loc[250, "set"] in ("O", "O2", "E_extra")
    assert not pt.library_columns(s.loc[[250]])[0] and pt.library_columns(s.loc[[251]])[0]


def test_placebo_orderings():
    rng = np.random.default_rng(0)
    pcs = rng.normal(size=(300, 30))
    fin = np.ones(300, bool)
    fin[:5] = False
    lib = rng.integers(500, 5000, 300)
    df, vecs = pt.placebo_orderings(pcs, lib, fin, "B_plasma")
    assert list(df.columns) == [f"u_proj{j:02d}" for j in range(20)] + ["u_libsize"]
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0)
    assert df.iloc[:5].isna().all().all() and df.iloc[5:].notna().all().all()
    np.testing.assert_allclose(df["u_libsize"].iloc[5:], pt.quantile_time(lib[5:]))
    df2, vecs2 = pt.placebo_orderings(pcs, lib, fin, "B_plasma")
    np.testing.assert_array_equal(vecs, vecs2)
    assert not np.allclose(vecs, pt.placebo_orderings(pcs, lib, fin, "mono_macro")[1])


def test_b4_projection_placebo():
    rng = np.random.default_rng(1)
    n, g, k = 400, 60, 8
    X = rng.normal(size=(n, g)) @ np.diag(np.linspace(3, 0.2, g))
    X -= X.mean(axis=0)
    W = np.linalg.svd(X, full_matrices=False)[2][:k].T          # orthonormal loadings (genes x PCs)
    pcs = X @ W
    hvg = [f"g{i}" for i in range(g)]
    fin = np.ones(n, bool)
    fin[:3] = False
    df, vecs = pt.placebo_orderings(pcs, np.arange(n), fin, "B_plasma")
    G = pt.projection_directions(W, vecs)
    # on the full data (W_h = W) the B4 placebo is the stored placebo ordering
    b4 = pt.projection_placebo(pcs, W, hvg, G, hvg, fin)
    np.testing.assert_allclose(b4, df[[f"u_proj{j:02d}" for j in range(20)]].to_numpy(), atol=1e-12)
    # in a half: the half's own PCs and loadings; g_j restricted to the half's HVGs (0 outside the full HVGs)
    idx = np.sort(rng.choice(n, 200, replace=False))
    Xh = X[idx][:, 10:] - X[idx][:, 10:].mean(axis=0)
    hvg_h = hvg[10:] + ["new_gene"]
    Xh = np.c_[Xh, rng.normal(size=200)]
    Wh = np.linalg.svd(Xh, full_matrices=False)[2][:k].T
    uh = pt.projection_placebo(Xh @ Wh, Wh, hvg_h, G, hvg, fin[idx])
    Gh = np.r_[G[10:], np.zeros((1, 20))]
    want = Xh @ Wh @ Wh.T @ Gh
    for j in range(20):
        np.testing.assert_allclose(uh[fin[idx], j], pt.quantile_time(want[fin[idx], j]), atol=1e-12)
    assert np.isnan(uh[~fin[idx]]).all()
    np.testing.assert_allclose(pt.library_placebo(np.arange(n), fin)[fin], pt.quantile_time(np.arange(n)[fin]))


def test_b4_identity_error_detects_a_broken_construction():
    rng = np.random.default_rng(2)
    n, g, k = 300, 40, 6
    X = rng.normal(size=(n, g)) @ np.diag(np.linspace(3, 0.2, g))
    X -= X.mean(axis=0)
    W = np.linalg.svd(X, full_matrices=False)[2][:k].T
    pcs = X @ W
    hvg = [f"g{i}" for i in range(g)]
    fin = np.ones(n, bool)
    fin[:5] = False
    vecs = pt.placebo_vectors("B_plasma", k)
    assert pt.b4_identity_error(pcs, W, hvg, vecs, fin) < 1e-12
    # float32 loadings (as scanpy returns them): within the tolerance
    W32 = W.astype(np.float32).astype(np.float64)
    assert pt.b4_identity_error(pcs.astype(np.float32), W32, hvg, vecs, fin) < 1e-5 < pt.B4_IDENTITY_RTOL
    # loadings that are not orthonormal (scaled by the singular values): far above it
    sv = np.linalg.svd(X, full_matrices=False)[1][:k]
    assert pt.b4_identity_error(pcs, W * sv, hvg, vecs, fin) > 0.1
    # non-finite cells do not enter
    pcs_nan = pcs.copy()
    pcs_nan[:5] = np.nan
    assert pt.b4_identity_error(pcs_nan, W, hvg, vecs, fin) < 1e-12


def test_two_group_orderings():
    root = np.zeros(50, bool)
    root[[1, 4, 9, 10, 30]] = True
    u = pt.two_group_orderings(root, "B_plasma")
    assert u.shape == (50, 20)
    for j in range(20):
        assert u[root, j].max() < u[~root, j].min()                 # root-state cells first
        np.testing.assert_allclose(np.sort(u[:, j]), (np.arange(50) + 0.5) / 50)
    assert len({tuple(np.argsort(u[:, j])) for j in range(20)}) == 20
    np.testing.assert_array_equal(u, pt.two_group_orderings(root, "B_plasma"))            # seeded
    h = pt.two_group_orderings(root, "B_plasma", "donor", 3)
    assert not np.array_equal(h, u) and (h[root].max(axis=0) < h[~root].min(axis=0)).all()
    assert pt.two_group_label("B_plasma", 7) == "leadlag.placebo_two_group.B_plasma.07"
    assert pt.two_group_label("B_plasma", 7, "cell", 12) == "leadlag.placebo_two_group.B_plasma.07.cell.h012"
    r = common.rng("leadlag.placebo_two_group.B_plasma.00")
    order = np.r_[r.permutation(np.flatnonzero(root)), r.permutation(np.flatnonzero(~root))]
    np.testing.assert_array_equal(np.argsort(u[:, 0]), order)


# ----------------------------------------------------------------------------
# Temporal R2_t (one gene at a time)
# ----------------------------------------------------------------------------


def _brute_r2(xcol, u, donor, h=0.05, B=400, iters=10):
    """Per-cell reference: weighted least squares at each occupied bin centre, backfitting cell by cell."""
    f = np.isfinite(u)
    x, u, donor = np.asarray(xcol, float)[f], u[f], np.asarray(donor)[f]
    b = np.minimum((u * B).astype(int), B - 1)
    c = (b + 0.5) / B
    _, dc = np.unique(donor, return_inverse=True)
    nd = np.bincount(dc).astype(float)

    def smooth(y):
        m = np.zeros(B)
        for a in np.unique(b):
            dd = c - (a + 0.5) / B
            w = np.exp(-0.5 * (dd / h) ** 2)
            X = np.c_[np.ones_like(dd), dd]
            m[a] = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))[0]
        return m[b]

    def r2(y, m):
        return 1 - ((y - m) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    alpha = np.zeros(nd.size)
    for _ in range(iters):
        mi = smooth(x - alpha[dc])
        alpha = np.bincount(dc, weights=x - mi) / nd
        alpha -= (nd @ alpha) / x.size
    y = x - alpha[dc]
    return r2(y, smooth(y)), r2(x, smooth(x))


def _r2_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.uniform(size=n)
    donor = rng.choice(["a", "b", "c"], n)
    off = {"a": 0.0, "b": 0.8, "c": -0.5}
    x = np.c_[np.sin(2 * np.pi * u) + rng.normal(0, 0.5, n),             # temporal signal
              rng.normal(0, 1, n),                                         # noise
              np.vectorize(off.get)(donor) + rng.normal(0, 0.3, n),        # donor only
              np.where(rng.uniform(size=n) < 0.3, rng.poisson(2, n), 0)]   # sparse counts
    u[:7] = np.nan
    return x, u, donor


def test_temporal_r2_matches_a_per_cell_reference():
    x, u, donor = _r2_data()
    r2a, r2u, n = pt.temporal_r2(sp.csr_matrix(x), u, donor, chunk=97)
    assert n == 393
    for j in range(x.shape[1]):
        ba, bu = _brute_r2(x[:, j], u, donor)
        assert r2a[j] == pytest.approx(ba, abs=1e-9) and r2u[j] == pytest.approx(bu, abs=1e-9)
    assert r2a[0] > 0.5 and r2a[1] < 0.15 and r2a[2] < 0.15


def test_temporal_r2_donor_adjustment_removes_donor_composition():
    # donors sit at different times: a donor-only gene looks temporal unadjusted, not after the donor effects
    rng = np.random.default_rng(5)
    u = np.sort(rng.uniform(size=900))
    donor = np.repeat(["a", "b", "c"], 300)
    x = np.c_[np.repeat([0.0, 1.0, 2.0], 300) + rng.normal(0, 0.3, 900),
              np.sin(2 * np.pi * u) + rng.normal(0, 0.3, 900)]
    donor = np.where(rng.uniform(size=900) < 0.2, rng.choice(["a", "b", "c"], 900), donor)
    x[:, 0] = np.vectorize({"a": 0.0, "b": 1.0, "c": 2.0}.get)(donor) + rng.normal(0, 0.3, 900)
    r2a, r2u, _ = pt.temporal_r2(sp.csr_matrix(x), u, donor)
    assert r2u[0] > 0.4 and r2a[0] < 0.1
    assert r2a[1] > 0.5


def test_temporal_r2_is_one_gene_and_reversal_invariant():
    x, u, donor = _r2_data(seed=1)
    base = pt.temporal_r2(sp.csr_matrix(x), u, donor)[0]
    other = x.copy()
    other[:, 1:] = np.random.default_rng(9).normal(size=(x.shape[0], x.shape[1] - 1))   # other genes changed
    np.testing.assert_allclose(pt.temporal_r2(sp.csr_matrix(other), u, donor)[0][0], base[0], rtol=1e-12)
    np.testing.assert_allclose(pt.temporal_r2(sp.csr_matrix(x), u, donor, cols=[3, 0])[0], base[[3, 0]],
                               rtol=1e-12)
    np.testing.assert_allclose(pt.temporal_r2(sp.csr_matrix(x), 1.0 - u, donor)[0], base, rtol=1e-8)
    const = np.ones((x.shape[0], 1))
    assert np.isnan(pt.temporal_r2(sp.csr_matrix(const), u, donor)[0][0])


def test_smoother_reproduces_linear_functions():
    rng = np.random.default_rng(2)
    nb = rng.integers(0, 5, 400).astype(float)
    L = pt.smoother_matrix(nb)
    c = (np.arange(400) + 0.5) / 400
    for f in (np.ones(400), 0.3 + 2.0 * c):
        np.testing.assert_allclose((L @ (nb * f))[nb > 0], f[nb > 0], rtol=1e-8)


# ----------------------------------------------------------------------------
# Gene split
# ----------------------------------------------------------------------------


def _genes(p=500, seed=0):
    rng = np.random.default_rng(seed)
    sym = [f"S{i}" for i in range(p)]
    sym[:3] = ["MT-ND1", "RPS3", "HBB"]
    g = pd.DataFrame({"col": np.arange(p), "ensembl_id": [f"ENSG{i:011d}" for i in rng.permutation(p)],
                      "symbol": sym})
    g["gene_class"] = [ex.gene_class(s) for s in sym]
    g["is_tf"] = False
    g.loc[300:309, "is_tf"] = True
    nz = rng.integers(10, 500, p)                              # nonzero cells out of N_CELLS = 1000
    nz[3:40] = 5
    mean = rng.gamma(1.0, 1.0, p)
    forced = {e: "hgnc_approved" for e in g["ensembl_id"].iloc[40:200]}
    forced[g["ensembl_id"].iloc[1]] = "hgnc_approved"          # a forced gene of an excluded class stays forced
    forced[g["ensembl_id"].iloc[300]] = "hgnc_approved"        # a TF that a reference also names
    return g, nz, mean, forced


N_CELLS = 1000


def test_gene_split_invariants_and_strata_balance():
    g, nz, mean, forced = _genes()
    s = pt.gene_split(g, nz, N_CELLS, mean, forced, "B_plasma")
    assert set(s["set"]) <= set(pt.SPLIT_SETS)
    assert not s.loc[s["forced"], "set"].isin(["O", "O2", "E_extra"]).any()
    assert (s.loc[s["forced"], "set"] == "E_forced").all()
    assert s.loc[0, "set"] == "excluded_class" and s.loc[1, "set"] == "E_forced" and s.loc[2, "set"] == "excluded_class"
    assert (s.loc[3:39, "set"] == "not_expressed").all()
    cand = s[s["set"].isin(["O", "O2", "E_extra"])]
    assert (cand["decile"] >= 0).all() and (s.loc[~s.index.isin(cand.index), "decile"] == -1).all()
    for k, grp in cand.groupby("decile"):
        m = len(grp)
        for lab, share in (("O", 0.5), ("O2", 0.25), ("E_extra", 0.25)):
            assert abs((grp["set"] == lab).sum() - share * m) <= 1, (k, lab)
    # deciles follow mean log-expression
    assert cand.groupby("decile")["mean_log"].max().is_monotonic_increasing
    assert cand["decile"].value_counts().max() - cand["decile"].value_counts().min() <= 1
    assert (s["n_cells"] == N_CELLS).all() and (s["n_nonzero"] == nz).all()
    np.testing.assert_allclose(s["detect_frac"], nz / N_CELLS)


def test_gene_split_detection_uses_integer_counts():
    g, nz, mean, forced = _genes()
    nz = nz.copy()
    nz[250:253] = [10, 9, 11]                                   # 10 / 1000 is exactly 1%
    s = pt.gene_split(g, nz, N_CELLS, mean, {}, "B_plasma")
    assert s.loc[250, "expressed"] and not s.loc[251, "expressed"] and s.loc[252, "expressed"]
    assert pt._at_least([10, 9], [100, 100], 0.10).tolist() == [True, False]
    with pytest.raises(ValueError):
        pt.gene_split(g, nz / N_CELLS, N_CELLS, mean, {}, "B_plasma")    # fractions are refused


def test_gene_split_forces_every_tf_into_e():
    g, nz, mean, forced = _genes()
    s = pt.gene_split(g, nz, N_CELLS, mean, forced, "B_plasma")
    tf = s["is_tf"]
    assert tf.sum() == 10 and (s.loc[tf, "set"] == "E_forced").all()
    assert not s.loc[s["set"].isin(["O", "O2"]), "is_tf"].any()
    assert s.loc[300, "forced_via"] == "hgnc_approved"            # a reference mapping keeps its own label
    assert (s.loc[301:309, "forced_via"] == "lambert_tf").all()
    with pytest.raises(KeyError):                                 # genes.parquet must carry is_tf
        pt.gene_split(g.drop(columns="is_tf"), nz, N_CELLS, mean, forced, "B_plasma")


def test_gene_split_is_seeded_and_order_invariant():
    g, nz, mean, forced = _genes()
    s1 = pt.gene_split(g, nz, N_CELLS, mean, forced, "B_plasma")
    s2 = pt.gene_split(g, nz, N_CELLS, mean, forced, "B_plasma")
    pd.testing.assert_frame_equal(s1, s2)
    perm = np.random.default_rng(3).permutation(len(g))
    s3 = pt.gene_split(g.iloc[perm].reset_index(drop=True), nz[perm], N_CELLS, mean[perm], forced, "B_plasma")
    a = s1.set_index("ensembl_id")["set"]
    b = s3.set_index("ensembl_id")["set"].loc[a.index]
    pd.testing.assert_series_equal(a, b)
    s4 = pt.gene_split(g, nz, N_CELLS, mean, forced, "mono_macro")
    assert not s4["set"].equals(s1["set"])


def test_forced_genes_mapping():
    genes = pd.DataFrame({"ensembl_id": ["E1", "E2", "E3", "E4", "E5"],
                          "symbol": ["AAA", "BBB", "CCC", "DDD", "EEE"],
                          "feature_name": ["AAA", "BBB-OLD", "CCC", "DDD", "EEE"]})
    hgnc = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC", "LNC1", "NOENS"],
                         "ensembl_gene_id": ["E1.2", "E2", "E3", "E9", np.nan],
                         "prev_symbol": [np.nan, np.nan, "OLDC", np.nan, np.nan],
                         "alias_symbol": [np.nan, np.nan, np.nan, np.nan, "NOENS1"]})
    refs = pd.DataFrame({"symbol": ["AAA", "BBB-OLD", "OLDC", "LNC1", "ZZZ", "NOENS", "DDD_2"],
                         "references": ["CollecTRI"] * 7})
    forced, unmapped = pt.forced_genes(genes, refs, hgnc)
    assert forced == {"E1": "hgnc_approved", "E2": "extract_symbol", "E3": "hgnc_prev_alias", "E4": "symbol_prefix"}
    assert dict(zip(unmapped["symbol"], unmapped["reason"])) == {
        "LNC1": "approved_not_in_extract", "ZZZ": "no_hgnc_match", "NOENS": "approved_not_in_extract"}


@pytest.mark.data
def test_reference_symbols_real_inputs():
    try:
        refs = pt.reference_symbols()
    except (FileNotFoundError, KeyError) as e:
        pytest.skip(f"reference inputs missing: {e}")
    s = set(refs["symbol"])
    assert {"TP53", "JUN", "JUNB", "JUND", "FOS", "FOSL2"} <= s
    assert "C4B_2" in s and "2" not in s                 # a non-complex symbol with '_' is kept whole
    r = dict(zip(refs["symbol"], refs["references"]))
    assert set(r["TP53"].split(";")) <= set(pt.FORCED_REFERENCES) and "CollecTRI" in r["TP53"]


# ----------------------------------------------------------------------------
# Cells, state rule and IO
# ----------------------------------------------------------------------------


def test_lineage_cells_and_tissue_rule(fx):
    lin, counts = pt.lineage_cells(ex.read_cells("immune", fx["dir"]), "B_plasma")
    c = fx["cells"]
    assert set(lin["state"]) == {"B cell", "plasma cell"}
    assert counts["n_qc_fail"] == 1
    want = ((c["stratum"] == "3p") & c["in_cap"] & c["cell_type"].isin(["B cell", "plasma cell"])).sum() - 1
    assert len(lin) == want == counts["n_all_tissues"]
    assert lin["row"].is_monotonic_increasing
    kept, dropped, tab = pt.tissue_rule(lin, ["B cell", "plasma cell"])
    assert kept == ["T1", "T2"] and dropped == ["T3"]
    assert tab.loc["T3", "plasma cell"] == 0
    assert pt.lineage_flag_mismatches(ex.read_cells("immune", fx["dir"]), "immune") == []


def _labels_to_check(extra=()) -> list[str]:
    sm = common.PRESPECIFIED["shared"]["state_map"]
    labs = set(sm["merge"]) | set(sm["merge"].values()) | set(sm["generic_dropped"])
    labs |= {s for lin in LL["lineages"].values() for s in lin["states"]}
    labs |= {"B cell", "CD8-positive, alpha-beta T cell", "T cell", "regulatory T cell", "naive B cell"}
    return sorted(labs | set(extra))


def _assert_state_rules_agree(labels) -> None:
    from sagmb.data import extract
    excluded = set(common.PRESPECIFIED["shared"]["excluded_states"])
    prm = extract.params("immune")
    for lab in labels:
        want = states.state_of(lab)
        if lab not in excluded:                       # extract drops excluded states before its state rule
            assert extract.state_of(lab, prm) == want, lab
    lin_states = {s for lin in LL["lineages"].values() if lin["dataset"] == "immune" for s in lin["states"]}
    assert set(prm["lineage_states"]) == lin_states == set(states.lineage_of_state("immune"))


def test_state_rule_is_the_states_module_and_agrees_with_extract(fx):
    assert pt.states is states
    _assert_state_rules_agree(_labels_to_check(fx["cells"]["cell_type"].unique()))


@pytest.mark.data
def test_state_rules_agree_on_every_real_label():
    import h5py
    labels = set()
    for name, path in common.TS_H5AD.items():
        if not Path(path).exists():
            continue
        with h5py.File(path, "r") as h:
            ct = h["obs"]["cell_type"]
            cats = ct["categories"][:] if isinstance(ct, h5py.Group) else np.unique(ct[:])
            labels |= {v.decode() if isinstance(v, bytes) else str(v) for v in cats}
    if not labels:
        pytest.skip("no Tabula Sapiens file present")
    _assert_state_rules_agree(_labels_to_check(labels))


def test_lineage_flag_disagreement_stops_the_run(fx, out, tmp_path):
    d = tmp_path / "bad" / "immune"
    shutil.copytree(fx["dir"], d)
    cells = pd.read_parquet(d / "cells.parquet")
    cells.loc[cells["cell_type"] == "plasma cell", "lineage_state"] = False
    cells.to_parquet(d / "cells.parquet", index=False)
    assert pt.lineage_flag_mismatches(cells, "immune") == ["plasma cell"]
    with pytest.raises(RuntimeError, match="lineage_state"):
        pt.run_lineage("B_plasma", extract_dir=d, out=out / "pt", forced=fx["forced"], force_busy=True,
                       n_halves=0, log=lambda m: None)


def test_read_lineage_counts_windows(fx):
    rows = np.random.default_rng(0).choice(len(fx["cells"]), 300, replace=False)
    X = pt.read_lineage_counts("immune", rows, fx["dir"], window=37)
    np.testing.assert_array_equal(X.toarray(), fx["Y"][rows])
    with pytest.raises(ValueError):
        pt.read_lineage_counts("immune", [1, 1], fx["dir"])


# ----------------------------------------------------------------------------
# Half-sample designs
# ----------------------------------------------------------------------------


def _check_pairs(des, donors):
    by = {}
    for r in des:
        by.setdefault(r["pair_id"], []).append(r)
    for pid, (a, b) in by.items():
        assert a["half_id"] == 2 * pid and b["half_id"] == 2 * pid + 1 and (a["side"], b["side"]) == ("a", "b")
        assert not set(a["donors"]) & set(b["donors"]) and set(a["donors"]) | set(b["donors"]) == set(donors)
        assert len(a["donors"]) == len(donors) // 2 and len(b["donors"]) == len(donors) - len(donors) // 2
    halves = [frozenset(r["donors"]) for r in des]
    assert len(set(halves)) == len(halves)


@pytest.mark.parametrize("D,n_halves", [(2, 2), (3, 6), (4, 6), (5, 20), (8, 70), (9, 200), (10, 200), (21, 200)])
def test_donor_half_design_counts_and_complementarity(D, n_halves):
    donors = [f"d{i}" for i in range(D)]
    des = pt.donor_half_design(donors, 200, common.rng("test"))
    assert len(des) == n_halves
    _check_pairs(des, donors)
    if 2 * pt.n_distinct_pairs(D) <= 200:             # every distinct half is listed
        assert len(des) == 2 * pt.n_distinct_pairs(D)
        if D % 2 == 0:
            assert len(des) == math.comb(D, D // 2)


def test_donor_half_design_few_donors_enumerates_all_halves():
    des = pt.donor_half_design(["TSP1", "TSP14", "TSP2", "TSP25"], 200, common.rng("x"))
    assert {frozenset(r["donors"]) for r in des} == {frozenset(c) for c in
                                                     itertools.combinations(["TSP1", "TSP14", "TSP2", "TSP25"], 2)}
    assert pt.donor_half_design(["a"], 200, common.rng("x")) == []


def test_donor_half_design_prefix_is_stable():
    donors = [f"d{i:02d}" for i in range(16)]
    big = pt.donor_half_design(donors, 200, common.rng("leadlag.halves.B_plasma.donor"))
    small = pt.donor_half_design(donors, 10, common.rng("leadlag.halves.B_plasma.donor"))
    assert small == big[:10]
    assert pt.donor_half_design(list(reversed(donors)), 200, common.rng("leadlag.halves.B_plasma.donor")) == big


def test_cell_half_design_within_donor_balance():
    donor = np.repeat(["a", "b", "c"], [11, 20, 7])
    masks = pt.cell_half_design(donor, 30, common.rng("cells"))
    assert len(masks) == 30
    for m in masks:
        for d, n in (("a", 11), ("b", 20), ("c", 7)):
            assert m[donor == d].sum() in (n // 2, n - n // 2)
    assert len({m.tobytes() for m in masks}) == 30


def test_half_composition_flags_a_half_without_terminal_cells():
    # donor d0 holds every plasma cell: the donor halves without d0 have no plasma cells
    prim = pd.DataFrame({"donor": np.repeat([f"d{i}" for i in range(4)], [60, 40, 40, 40]),
                         "state": ["plasma cell"] * 30 + ["B cell"] * 150, "row": np.arange(180)})
    des = pt.half_design("B_plasma", prim, fallback=False)
    for r in des["donor"]:
        has_d0 = "d0" in r["donors"]
        assert r["n_by_state"]["plasma cell"] == (30 if has_d0 else 0)
        assert r["state_flag"] is (not has_d0) and r["n_donors"] == 2
        assert r["kish_donors"] == pytest.approx(pt.kish_n(prim["donor"].to_numpy()[r["idx"]]))
    summ = pt._half_summary([], des, n_limit=2)["donor"]
    assert summ["n_state_flagged_design"] == 3 and summ["state_min_design"] == 0
    assert summ["kish_donors_min"] == pytest.approx(100 ** 2 / (60 ** 2 + 40 ** 2))


# ----------------------------------------------------------------------------
# Machine-load guard
# ----------------------------------------------------------------------------


def _statuses(monkeypatch, oks):
    it = iter([{"ok": ok, "load1": 2.0 if ok else 60.0, "free_gb": 12.0} for ok in oks])
    monkeypatch.setattr(common, "machine_status", lambda **kw: next(it))


def test_wait_for_machine_waits_at_most_wait_busy(monkeypatch):
    slept, msgs = [], []
    monkeypatch.setattr(pt.time, "sleep", slept.append)
    _statuses(monkeypatch, [False, False, True])
    st = pt.wait_for_machine(False, msgs.append, wait_min=1.0, poll=20)
    assert st["ok"] and slept == [20, 20] and len(msgs) == 2
    slept.clear()
    _statuses(monkeypatch, [False] * 10)
    with pytest.raises(pt.MachineBusy, match="--wait-busy"):
        pt.wait_for_machine(False, msgs.append, wait_min=1.0, poll=20)
    assert slept == [20, 20, 20]                                 # ceil(60 / 20) polls, then refuse
    _statuses(monkeypatch, [False])
    with pytest.raises(pt.MachineBusy):                          # default: no wait
        pt.wait_for_machine(False, msgs.append)
    monkeypatch.setattr(common, "machine_status", lambda **kw: pytest.fail("must not be called"))
    assert pt.wait_for_machine(True) is None


def test_cli_exits_75_on_a_busy_machine_and_honours_the_env(fx, out, monkeypatch):
    seen = []

    def busy(lin, **kw):
        seen.append((kw["force_busy"], kw["wait_busy"]))
        raise pt.MachineBusy("busy")

    monkeypatch.setattr(pt, "run_lineage", busy)
    monkeypatch.setattr(pt, "limit_threads", lambda n: None)
    args = ["B_plasma", "--extract-dir", str(fx["dir"]), "--out", str(out / "pt"), "--tables-dir", str(out / "t")]
    monkeypatch.delenv("SAGMB_FORCE_BUSY", raising=False)
    monkeypatch.setenv("SAGMB_WAIT_BUSY", "7.5")
    assert pt.main(args) == pt.BUSY_EXIT == 75
    assert pt.main(args + ["--wait-busy", "2"]) == 75
    monkeypatch.setenv("SAGMB_FORCE_BUSY", "1")
    assert pt.main(args) == 75
    assert seen == [(False, 7.5), (False, 2.0), (True, 7.5)]
    assert not (out / "t" / "design_lineages.csv").exists()


def test_load_guard_is_checked_between_halves(fx, out, monkeypatch):
    seen = []
    monkeypatch.setattr(pt, "wait_for_machine", lambda *a, **kw: seen.append(a))
    _run(fx, out, n_halves=3)
    assert len(seen) == 1 + 3                                  # before the lineage and before each half


def test_busy_during_halves_keeps_stored_halves_and_resumes(fx, out, monkeypatch):
    _statuses(monkeypatch, [True, True, True, False])           # lineage, halves 0 and 1 ok, then busy
    with pytest.raises(pt.MachineBusy):
        pt.run_lineage("B_plasma", extract_dir=fx["dir"], out=out / "pt", forced=fx["forced"], n_halves=4,
                       log=lambda m: None)
    d = pt.lineage_dir("B_plasma", out / "pt")
    assert sorted(p.name for p in (d / "halves").glob("*.json")) == ["design.json", "donor_h000.json",
                                                                    "donor_h001.json", pt.PLACEBO_REF]
    assert not (d / pt.DIAGNOSTICS).exists() and (d / "placebo.parquet").exists()
    diag = _run(fx, out, n_halves=4)
    assert diag["halves"]["donor"]["n_done"] == 4


# ----------------------------------------------------------------------------
# Canonical extract, smoke-run guard, design table
# ----------------------------------------------------------------------------


def test_smoke_runs_need_scratch_out_and_tables(fx, out):
    ident = pt.extract_identity("immune", fx["dir"])
    assert ident["canonical"] is False and ident["dataset"] == "immune"
    with pytest.raises(ValueError, match="--out"):
        pt.run_lineage("B_plasma", extract_dir=fx["dir"], forced=fx["forced"], force_busy=True, log=lambda m: None)
    with pytest.raises(ValueError, match="--out"):
        pt.run_lineage("B_plasma", extract_dir=fx["dir"], out=pt.default_root(), forced=fx["forced"],
                       force_busy=True, log=lambda m: None)
    for extra in ([], ["--out", str(out / "pt")], ["--out", str(out / "pt"), "--tables-dir", str(common.TABLES)]):
        with pytest.raises(SystemExit) as e:
            pt.main(["B_plasma", "--extract-dir", str(fx["dir"]), "--force-busy"] + extra)
        assert e.value.code == 2
    assert not pt.default_root().exists() and not common.TABLES.exists()


def test_canonical_extract_and_design_table_refusals(fx, out, monkeypatch):
    canon = pt.canonical_extract_dir("immune")
    shutil.copytree(fx["dir"], canon)
    assert pt.extract_identity("immune")["canonical"] is True
    pt.run_lineage("B_plasma", forced=fx["forced"], force_busy=True, n_halves=0, log=lambda m: None)
    tab = pt.build_design_table()
    assert (common.TABLES / "design_lineages.csv").exists() and tab["extract_canonical"].tolist() == [True]
    assert "extract_meta_sha256" not in tab.columns and tab["version"].astype(str).tolist() == [pt.VERSION]
    ident = pt.extract_identity("immune")
    assert tab["extract_selection_sha256"].tolist() == [ident["selection_sha256"]]
    assert tab["extract_cells_content_sha256"].tolist() == [ident["cells_content_sha256"]]
    assert tab["prespecified_leadlag_sha256"].iloc[0] == pt.prespecified_hashes()["leadlag"]
    # timestamps of extract_meta.json do not identify the extract (C5): still current
    meta = json.loads((canon / "extract_meta.json").read_text())
    common.write_json(meta | {"updated": "later", "wall_s_total_this_run": 3.0}, canon / "extract_meta.json")
    assert len(pt.build_design_table()) == 1
    # the canonical extract no longer follows the library rule (an extract of another rule): refused for the
    # committed table, and only for this reason
    common.write_json(meta | {"layers": {"decontx": {**meta["layers"]["decontx"], "library_rule_sha256": "old"}}},
                      canon / "extract_meta.json")
    with pytest.raises(RuntimeError, match="does not follow the current library rule") as e:
        pt.build_design_table()
    assert "changed since the run" not in str(e.value)
    # the canonical extract changed since the run (selection or counts): refused for the committed table only
    common.write_json(meta | {"selection": {"selection_sha256": "other"}}, canon / "extract_meta.json")
    with pytest.raises(RuntimeError, match="changed since the run.*selection_sha256"):
        pt.build_design_table()
    common.write_json(meta | {"layers": {"decontx": {"content_sha256": "other"}}}, canon / "extract_meta.json")
    with pytest.raises(RuntimeError, match="counts_decontx_content_sha256"):
        pt.build_design_table()
    assert len(pt.build_design_table(tables_dir=out / "scratch_tables")) == 1
    # a changed library column of cells.parquet (same selection and counts) is a changed extract too
    common.write_json(meta, canon / "extract_meta.json")
    cells = pd.read_parquet(canon / "cells.parquet")
    cells.loc[0, "lib_decontx_nondom"] += 1
    cells.to_parquet(canon / "cells.parquet", index=False)
    with pytest.raises(RuntimeError, match="cells_content_sha256"):
        pt.build_design_table()
    # a subset extract copied into the canonical place is still not canonical (its meta names another dataset)
    common.write_json(meta | {"dataset": "immune_subset_20000"}, canon / "extract_meta.json")
    assert pt.extract_identity("immune")["canonical"] is False
    # smoke rows never enter the committed table
    _run(fx, out, sub="smoke")
    with pytest.raises(RuntimeError, match="not the canonical extract"):
        pt.build_design_table(out=out / "smoke")
    smoke = pt.build_design_table(out=out / "smoke", tables_dir=out / "smoke_tables")
    assert smoke["extract_canonical"].tolist() == [False]
    # a stale PRESPECIFIED hash or module version is refused everywhere
    f = pt.lineage_dir("B_plasma", out / "smoke") / pt.DIAGNOSTICS
    diag = json.loads(f.read_text())
    common.write_json(diag | {"version": "0"}, f)
    with pytest.raises(RuntimeError, match="module version"):
        pt.build_design_table(out=out / "smoke", tables_dir=out / "smoke_tables")
    common.write_json(diag | {"prespecified_leadlag_sha256": "x"}, f)
    with pytest.raises(RuntimeError, match="PRESPECIFIED leadlag"):
        pt.build_design_table(out=out / "smoke", tables_dir=out / "smoke_tables")


def test_extract_identity_has_no_run_specific_bytes(fx, tmp_path):
    d = tmp_path / "immune"
    shutil.copytree(fx["dir"], d)
    meta = json.loads((d / "extract_meta.json").read_text())
    meta |= {"selection": {"selection_sha256": "s1"}, "layers": {"decontx": {"content_sha256": "c1"}}}
    common.write_json(meta, d / "extract_meta.json")
    a = pt.extract_identity("immune", d)
    common.write_json(meta | {"updated": "2026-10-28T00:00:00", "wall_s_total_this_run": 9.9}, d / "extract_meta.json")
    b = pt.extract_identity("immune", d)
    assert a == b and "meta_sha256" not in a
    assert (a["selection_sha256"], a["counts_decontx_content_sha256"]) == ("s1", "c1")
    assert set(pt.EXTRACT_ID_KEYS) <= set(a) and a["cells_content_sha256"] and a["genes_content_sha256"]
    assert set(pt.extract_identity("immune", d, content=False)) & set(pt.EXTRACT_ID_KEYS) == set()
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    assert pt.frame_content_sha256(df, ["a", "b"]) != pt.frame_content_sha256(df.iloc[::-1], ["a", "b"])
    assert pt.frame_content_sha256(df, ["a", "c"]) != pt.frame_content_sha256(df, ["a"])


def test_two_gene_violations(tmp_path):
    d = tmp_path / "B_plasma"
    (d / "halves").mkdir(parents=True)
    pd.DataFrame({"ensembl_id": ["a", "b"], "r2_t": [0.1, 0.2]}).to_parquet(d / "gene_temporal.parquet")
    tsc = pd.DataFrame({"tissue": ["Lung"], "B cell": [3], "plasma cell": [4]})
    tsc.to_csv(d / "tissue_state_counts.csv", index=False)
    pd.DataFrame({"u_decile": [0], "Lung": [3]}).to_csv(d / "tissue_by_decile.csv", index=False)
    pd.DataFrame({"row": [1], "u_proj00": [0.5], "u_libsize": [0.5], "u_two_group19": [0.5]}).to_parquet(
        d / "halves" / "donor_h007_placebo.parquet")
    assert pt.two_gene_violations(d) == []
    pd.DataFrame({"tf": ["a"], "target": ["b"], "x": [1]}).to_csv(d / "pairs.csv", index=False)
    pd.DataFrame({"ensembl_id": ["a", "a"], "rho_x": [1, 2]}).to_parquet(d / "gene_temporal.parquet")
    pd.DataFrame({"u_decile": [0], "GAPDH": [3]}).to_csv(d / "tissue_by_decile.csv", index=False)
    pd.DataFrame({"row": [1], "u_proj00": [0.5], "loading_pc1": [0.2]}).to_parquet(d / "placebo.parquet")
    (d / "hvg.txt").write_text("a\na\n")
    v = " ".join(pt.two_gene_violations(d))
    assert "pairs.csv: not a permitted output" in v and "pairs.csv: pair columns" in v
    assert "gene_temporal.parquet: association-like" in v and "gene_temporal.parquet: columns not permitted" in v
    assert "gene_temporal.parquet: a gene occurs twice" in v and "hvg.txt" in v
    # an innocuous-looking column outside the allowlist is caught (a label that is no tissue, a PCA loading)
    assert "tissue_by_decile.csv: columns not permitted ['GAPDH']" in v
    assert "placebo.parquet: columns not permitted ['loading_pc1']" in v


# ----------------------------------------------------------------------------
# End to end on the synthetic lineage
# ----------------------------------------------------------------------------


def test_run_lineage_outputs_and_outcome_blindness(fx, out, monkeypatch):
    calls = []
    real = pt.run_dpt

    xs, order = [], []

    def spy(x, genes, root_mask, terminal_mask, **kw):
        calls.append(list(genes))
        xs.append(sp.csr_matrix(x))
        order.append("dpt")
        assert x.shape[1] == len(genes) and root_mask.shape == terminal_mask.shape == (x.shape[0],)
        return real(x, genes, root_mask, terminal_mask, **kw)

    monkeypatch.setattr(pt, "run_dpt", spy)
    code = {"git_head": "head-sentinel-01", "dirty_code": True, "code_sha256": "code-sentinel-01",
            "run_id": "run-sentinel-01"}
    monkeypatch.setattr(common, "stage_code_state", lambda: (order.append("code_state"), dict(code))[1])
    real_gs = common.git_state
    monkeypatch.setattr(common, "git_state", lambda: (order.append("git_state"), real_gs())[1])
    # the streams the run asks for, and the generator each choose_root call gets (None: no jitter)
    labels, root_rngs = [], []
    real_rng, real_root = common.rng, pt.choose_root
    monkeypatch.setattr(common, "rng", lambda label, *a, **k: (labels.append(label), real_rng(label, *a, **k))[1])

    def root_spy(dm, ev, root_mask, terminal_mask, jitter_frac=None, rng=None):
        root_rngs.append(None if rng is None else rng.bit_generator.state)
        return real_root(dm, ev, root_mask, terminal_mask, jitter_frac, rng)

    monkeypatch.setattr(pt, "choose_root", root_spy)
    diag = _run(fx, out, n_halves=2)
    # the code records are taken once, before any computation (the first DPT)
    assert order[:2] == ["code_state", "git_state"] and order.count("code_state") == order.count("git_state") == 1
    # leadlag.half_samples.root_jitter: half h draws its root with stream leadlag.half_root.<lineage>.<kind>.h<iii>
    assert [s for s in root_rngs if s is not None] == [real_rng(f"leadlag.half_root.B_plasma.donor.h{h:03d}")
                                                        .bit_generator.state for h in (0, 1)]
    assert root_rngs[:2] == [None, None]                       # full data and plasmode: the deterministic medoid
    half_root = [lab for lab in labels if lab.startswith("leadlag.half_root.")]
    assert half_root == ["leadlag.half_root.B_plasma.donor.h000", "leadlag.half_root.B_plasma.donor.h001"]
    # placebo_orderings.two_group: leadlag.placebo_two_group.<lineage>.<jj> and ...<jj>.<kind>.h<iii>
    two = [lab for lab in labels if lab.startswith("leadlag.placebo_two_group.")]
    assert two == ([f"leadlag.placebo_two_group.B_plasma.{j:02d}" for j in range(20)]
                   + [f"leadlag.placebo_two_group.B_plasma.{j:02d}.donor.h{h:03d}" for h in (0, 1) for j in range(20)])
    assert all(re.fullmatch(r"leadlag\.placebo_two_group\.B_plasma\.\d{2}(\.donor\.h\d{3})?", lab) for lab in two)
    d = pt.lineage_dir("B_plasma", out / "pt")
    split = pd.read_csv(d / "gene_split.csv")
    O = set(split.loc[split["set"] == "O", "ensembl_id"])
    O2 = set(split.loc[split["set"] == "O2", "ensembl_id"])
    forced = set(fx["forced"])
    tfs = set(fx["genes"].loc[fx["genes"]["is_tf"], "ensembl_id"])
    assert forced | tfs == set(split.loc[split["forced"], "ensembl_id"])
    assert not (forced | tfs) & (O | O2) and not O & O2
    assert not split.loc[split["set"].isin(["O", "O2"]), "is_tf"].any()
    assert (split.loc[split["ensembl_id"].isin(tfs), "forced_via"] == "lambert_tf").all()
    hvg = set((d / "hvg.txt").read_text().split())
    assert hvg and hvg <= O
    assert set((d / "hvg_plasmode.txt").read_text().split()) <= O2
    # every multi-gene computation sees only ordering genes
    assert calls and all(set(c) <= O or set(c) <= O2 for c in calls)
    assert set(calls[0]) == O and set(calls[1]) == O2
    assert split.loc[split["symbol"].isin(["MT-FAKE1", "MT-FAKE2", "RPL99"]), "set"].eq("excluded_class").all()
    assert (split.loc[split["detect_frac"] < 0.01, "set"].isin(["not_expressed", "E_forced"])).all()
    assert pt.two_gene_violations(d) == []

    cells = pd.read_parquet(d / "cells.parquet")
    assert list(cells.columns) == pt.CELL_COLUMNS == ["row", "observation_joinid", "donor", "tissue", "state",
                                                      "lib_decontx_nondom", "lib_O", "dpt", "u", "finite", "is_root",
                                                      "root_state"]
    assert set(cells["tissue"]) == {"T1", "T2"} and cells["is_root"].sum() == 1
    assert cells.loc[cells["is_root"], "state"].iloc[0] == "B cell"
    # ordering libraries (leadlag.ordering_library): x_O = log1p(1e4 Y_O / lib_O), x_O2 with lib_O2
    Yp = fx["Y"][cells["row"].to_numpy()]
    O_cols = split.loc[split["set"] == "O", "col"].sort_values().to_numpy()
    O2_cols = split.loc[split["set"] == "O2", "col"].sort_values().to_numpy()
    np.testing.assert_array_equal(cells["lib_O"], Yp[:, O_cols].sum(axis=1))
    want_xO = ex.log1p_cp10k(sp.csr_matrix(Yp[:, O_cols]), Yp[:, O_cols].sum(axis=1))
    np.testing.assert_allclose(xs[0].toarray(), want_xO.toarray(), rtol=1e-6)
    want_xO2 = ex.log1p_cp10k(sp.csr_matrix(Yp[:, O2_cols]), Yp[:, O2_cols].sum(axis=1))
    np.testing.assert_allclose(xs[1].toarray(), want_xO2.toarray(), rtol=1e-6)
    plas_lib = pd.read_parquet(d / "plasmode.parquet")["lib_O2"]
    np.testing.assert_array_equal(plas_lib, Yp[:, O2_cols].sum(axis=1))
    lo = diag["ordering_library"]
    assert lo["n_lib_O_nonpositive"] == 0 and lo["lib_O"]["median"] == float(np.median(Yp[:, O_cols].sum(axis=1)))
    assert lo["n_O_outside_library"] == lo["n_O2_outside_library"] == 0           # no ig gene in this fixture
    # A5 root of the full data: deterministic medoid of the extreme set (no jitter), recorded with its diagnostics
    rr = diag["full"]["root_rule"]
    assert rr["n_root_candidates"] == 1 and diag["full"]["medoid_row"] == diag["full"]["root_row"]
    assert rr["n_extreme"] == -(-int((cells["state"] == "B cell").sum()) // 10) and rr["dc1_auc"] > 0.9
    assert not rr["auc_flag"] and rr["n_components"] == 1 and not diag["full"]["components_flag"]
    # a connected kNN graph whose second eigenvalue is below 0.9994: DC1 is X_diffmap[:, 1]
    ev = np.asarray(diag["full"]["diffmap_evals"], dtype=np.float32)
    assert ev[0] >= pt.DC_STATIONARY_EVAL > ev[1] and rr["dc1"] == 1 and rr["dc1_eval"] == float(ev[1])
    assert 1 <= rr["root_dc1_rank"] <= rr["n_extreme"]
    assert diag["plasmode"]["root_rule"]["n_root_candidates"] == 1
    np.testing.assert_allclose(cells["u"], pt.quantile_time(cells["dpt"]))
    tau = fx["tau"][cells["row"].to_numpy()]
    assert pd.Series(cells["u"]).corr(pd.Series(tau), method="spearman") > 0.8
    assert diag["full"]["state_median_u"]["B cell"] < diag["full"]["state_median_u"]["plasma cell"]
    assert diag["selection"]["tissues_dropped"] == ["T3"] and diag["selection"]["n_qc_fail"] == 1
    assert diag["genes"]["hvg_all_of_ordering_set"] is True
    assert diag["genes"]["n_forced_by_tf_rule_only"] == len(tfs)
    assert diag["donor_rule"]["pass"] and diag["donor_rule"]["fallback"] is None
    assert diag["halves"]["donor"]["n_design"] == 200 and diag["halves"]["donor"]["n_done"] == 2
    assert diag["cells"]["kish_donors"] == pytest.approx(pt.kish_n(cells["donor"]))
    assert "cell" not in diag["halves"]
    assert "timing" not in diag and "git_head" not in diag and "seconds" not in json.dumps(diag)
    assert "git_state" not in diag and "dirty" not in json.dumps(diag) and "meta_sha256" not in json.dumps(diag)
    info = json.loads((d / pt.RUN_INFO).read_text())
    assert {"git_head", "code_state", "git_state", "timing"} <= set(info) and info["timing"]["halves"]["donor"]["n"] == 2
    assert set(info["git_state"]) == {"git_head", "dirty", "dirty_sha256"}
    # the code state (common.stage_code_state; the driver's values inside reproduce_all) is a run record only
    assert info["code_state"] == code and "code_state" not in diag
    for f in [d / pt.DIAGNOSTICS, *sorted((d / "halves").glob("*.json"))]:
        assert "sentinel-01" not in f.read_text(), f.name
    assert diag["prespecified_keys"] == {"leadlag": list(pt.PSEUDOTIME_KEYS), "shared": list(pt.SHARED_KEYS)}
    # protocol asymmetry: 2,000 HVGs of O for the primary ordering, every O2 gene for the plasmode
    assert diag["genes"]["hvg_all_of_plasmode_set"] is True and diag["genes"]["n_hvg_plasmode"] == len(O2)

    # temporal R2_t: one row per E gene, recomputed from the counts on the full-data u
    gt = pd.read_parquet(d / "gene_temporal.parquet")
    E = split[split["set"].isin(pt.EVAL_SETS)]
    assert list(gt["ensembl_id"]) == list(E.sort_values("col")["ensembl_id"]) and not set(gt["ensembl_id"]) & O
    assert list(gt.columns) == pt.GENE_TEMPORAL_COLUMNS and (gt["n_cells"] == len(cells)).all()
    np.testing.assert_array_equal(gt["n_nonzero"], (Yp[:, E.sort_values("col")["col"].to_numpy()] > 0).sum(axis=0))
    assert list(split.columns) == pt.GENE_SPLIT_COLUMNS
    np.testing.assert_array_equal(split["n_nonzero"], (Yp > 0).sum(axis=0))
    x = ex.log1p_cp10k(sp.csr_matrix(Yp), cells["lib_decontx_nondom"].to_numpy())
    want = pt.temporal_r2(x, cells["u"].to_numpy(), cells["donor"], cols=E.sort_values("col")["col"].to_numpy())
    np.testing.assert_allclose(gt["r2_t"], want[0], rtol=1e-10, equal_nan=True)
    np.testing.assert_allclose(gt["r2_t_unadjusted"], want[1], rtol=1e-10, equal_nan=True)
    assert diag["temporal_r2"]["n_screen"] == int(((10 * gt["n_nonzero"] >= gt["n_cells"]) & (gt["r2_t"] >= 0.01))
                                                  .sum())
    # ordering library without the E genes
    sl = pd.read_parquet(d / "sensitivity_lib_nonE.parquet")
    e_nondom = split["set"].isin(pt.EVAL_SETS).to_numpy() & split["gene_class"].fillna("").eq("").to_numpy()
    np.testing.assert_array_equal(sl["lib_nonE"], cells["lib_decontx_nondom"] - Yp[:, e_nondom].sum(axis=1))
    assert (sl["row"] == cells["row"]).all() and sl["u"].notna().all()
    assert diag["sensitivity_lib_nonE"]["spearman_with_full"] > 0.5
    # the shared-library sensitivity: x = log1p(1e4 Y_O / lib_decontx_nondom), the pre-G1 ordering expression
    ss = pd.read_parquet(d / "sensitivity_shared_lib.parquet")
    assert list(ss.columns) == ["row", "dpt", "u"] and (ss["row"] == cells["row"]).all()
    want_xS = ex.log1p_cp10k(sp.csr_matrix(Yp[:, O_cols]), cells["lib_decontx_nondom"].to_numpy())
    assert any(xx.shape == want_xS.shape and np.allclose(xx.toarray(), want_xS.toarray(), rtol=1e-6) for xx in xs)
    assert diag["sensitivity_shared_lib"]["spearman_with_full"] > 0.5

    sens = pd.read_parquet(d / "cells_all_tissues.parquet")
    assert set(sens["tissue"]) == {"T1", "T2", "T3"} and (sens["ordering"] == "sensitivity_all_tissues").all()
    np.testing.assert_array_equal(sens["lib_O"], fx["Y"][sens["row"].to_numpy()][:, O_cols].sum(axis=1))
    plas = pd.read_parquet(d / "plasmode.parquet")
    assert list(plas.columns) == ["row", "lib_O2", "dpt", "u"] and (plas["row"] == cells["row"]).all()
    plac = pd.read_parquet(d / "placebo.parquet")
    assert plac.shape[1] == 22 and (plac["row"] == cells["row"]).all()
    assert diag["placebo"]["b4_full_spearman_min"] == pytest.approx(1.0)        # B4 on the full data = placebo
    assert 0 <= diag["placebo"]["b4_full_max_rel_error"] < 1e-5 and diag["placebo"]["b4_identity_rtol"] == 1e-3
    tg = pd.read_parquet(d / "placebo_two_group.parquet")
    assert list(tg.columns) == ["row"] + [f"u_two_group{j:02d}" for j in range(20)]
    assert (tg["row"] == cells["row"]).all()
    rmask = cells["root_state"].to_numpy()
    assert (tg.iloc[:, 1:].to_numpy()[rmask].max(axis=0) < tg.iloc[:, 1:].to_numpy()[~rmask].min(axis=0)).all()
    halves = pd.read_parquet(d / "halves.parquet")
    assert list(halves.columns) == ["kind", "half_id", "pair_id", "row", "dpt", "u"]
    # half placebos (B4 projections, library size, two-group redrawn), next to the real ordering's stability
    hp = pd.read_parquet(d / "halves" / "donor_h000_placebo.parquet")
    assert list(hp.columns) == (["row"] + [f"u_proj{j:02d}" for j in range(20)] + ["u_libsize"]
                                + [f"u_two_group{j:02d}" for j in range(20)])
    assert hp["row"].tolist() == halves.loc[halves["half_id"] == 0, "row"].tolist()
    h0rec = json.loads((d / "halves" / "donor_h000.json").read_text())
    pu = plac.set_index("row").loc[hp["row"]]
    for j in (0, 7):
        assert h0rec["placebo_proj_spearman_full"][j] == pytest.approx(
            pt._spearman(hp[f"u_proj{j:02d}"], pu[f"u_proj{j:02d}"]), abs=1e-6)
    assert h0rec["placebo_libsize_spearman_full"] == pytest.approx(1.0)
    hroot = hp["row"].isin(cells.loc[rmask, "row"]).to_numpy()
    assert hp.loc[hroot, "u_two_group05"].max() < hp.loc[~hroot, "u_two_group05"].min()
    assert h0rec["n_root_candidates"] == -(-h0rec["n_root_extreme"] // 10)
    assert cells.set_index("row").loc[h0rec["root_row"], "state"] == "B cell"
    h0 = set(halves.loc[halves["half_id"] == 0, "row"])
    h1 = set(halves.loc[halves["half_id"] == 1, "row"])
    assert not h0 & h1 and h0 | h1 == set(cells["row"])
    hs = pd.read_csv(d / "halves_summary.csv")
    assert "seconds" not in hs.columns and {"cells_by_state", "state_flag", "kish_donors"} <= set(hs.columns)
    assert list(hs.columns) == pt.HALF_SUMMARY_COLUMNS and not hs["root_auc_flag"].any()
    for f in ("donors.csv", "state_by_decile.csv", "tissue_by_decile.csv", "tissue_state_counts.csv",
              "halves_summary.csv", "gene_split_unmapped.csv", "diagnostics.json"):
        assert (d / f).exists(), f
    tab = pt.build_design_table(out=out / "pt", tables_dir=out / "tables")
    tab = pd.read_csv(out / "tables" / "design_lineages.csv")
    assert list(tab.columns) == pt.DESIGN_COLUMNS and tab["lineage"].tolist() == ["B_plasma"]
    assert not any("second" in c or "time" in c for c in tab.columns)
    assert "sentinel-01" not in (out / "tables" / "design_lineages.csv").read_text()
    assert int(tab["n_O_outside_library"].iloc[0]) == int(tab["n_O2_outside_library"].iloc[0]) == 0
    assert int(tab["n_O"].iloc[0]) == len(O) and int(tab["donor_halves_done"].iloc[0]) == 2
    assert tab["extract_dataset"].tolist() == ["immune"] and not tab["extract_canonical"].iloc[0]
    assert int(tab["n_tf"].iloc[0]) == len(tfs) and tab["kish_donors"].iloc[0] > 9
    r = tab.iloc[0]
    assert r["terminal_state"] == "plasma cell" and not r["root_auc_flag"] and r["root_dc1_auc"] > 0.9
    assert int(r["donor_halves_auc_flagged"]) == 0 and int(r["n_lib_O_excluded"]) == 0 and bool(r["hvg_all_of_O2"])
    assert r["lib_O_median"] == lo["lib_O"]["median"] and int(r["n_two_group"]) == 20
    assert r["b4_full_spearman_min"] == pytest.approx(1.0) and 0 < r["donor_half_proj_placebo_spearman_median"] <= 1
    assert r["b4_full_max_rel_error"] == pytest.approx(diag["placebo"]["b4_full_max_rel_error"], rel=1e-6, abs=1e-15)
    assert r["shared_lib_spearman"] == pytest.approx(diag["sensitivity_shared_lib"]["spearman_with_full"], abs=1e-5)


def test_run_lineage_is_deterministic_and_byte_stable(fx, out, monkeypatch):
    # two runs under different code states (as two reproduce_all runs): only run_info.json may differ
    for sub in ("a", "b"):
        monkeypatch.setattr(common, "stage_code_state", lambda s=sub: {"git_head": f"head-{s}", "dirty_code": s == "b",
                                                                      "code_sha256": f"code-{s}", "run_id": f"run-{s}"})
        _run(fx, out, sub=sub, n_halves=2)
    da, db = pt.lineage_dir("B_plasma", out / "a"), pt.lineage_dir("B_plasma", out / "b")
    assert [json.loads((x / pt.RUN_INFO).read_text())["code_state"]["run_id"] for x in (da, db)] == ["run-a", "run-b"]
    stable = sorted(p.name for p in da.iterdir() if p.is_file() and p.name != pt.RUN_INFO)
    assert {"cells.parquet", "gene_temporal.parquet", "halves.parquet", "diagnostics.json"} <= set(stable)
    # the halves' parquet files (orderings, B4 / library-size / two-group placebos), the design and the placebo
    # reference too; the per-half .json records hold run times
    halves = sorted(f"halves/{p.name}" for p in (da / "halves").iterdir()
                    if p.suffix == ".parquet" or p.name in ("design.json", pt.PLACEBO_REF))
    assert {"halves/donor_h000_placebo.parquet", "halves/donor_h001.parquet", "halves/design.json",
            f"halves/{pt.PLACEBO_REF}"} <= set(halves)
    assert sorted(p.name for p in (db / "halves").iterdir()) == sorted(p.name for p in (da / "halves").iterdir())
    for f in stable + halves:
        assert (da / f).read_bytes() == (db / f).read_bytes(), f
    pt.build_design_table(out=out / "a", tables_dir=out / "ta")
    pt.build_design_table(out=out / "b", tables_dir=out / "tb")
    assert (out / "ta" / "design_lineages.csv").read_bytes() == (out / "tb" / "design_lineages.csv").read_bytes()


def test_ordering_libraries_leave_out_the_ig_genes_of_o_and_o2(fx_ig, out, monkeypatch):
    """leadlag.ordering_library on a lineage whose O and O2 hold expressed ig genes: lib_O and lib_O2 (full data,
    the all-tissues sensitivity, the stored columns, the diagnostics, every half) sum only the genes of
    shared.library_genes, while the ig genes stay columns of x_O and x_O2."""
    seen = []
    real = pt.run_dpt

    def spy(x, genes, root_mask, terminal_mask, **kw):
        seen.append((list(genes), sp.csr_matrix(x), kw.get("jitter_frac")))
        return real(x, genes, root_mask, terminal_mask, **kw)

    monkeypatch.setattr(pt, "run_dpt", spy)
    diag = _run(fx_ig, out, n_halves=2)
    d = pt.lineage_dir("B_plasma", out / "pt")
    split = pd.read_csv(d / "gene_split.csv")
    ig = split["gene_class"].fillna("").eq("ig")
    assert sorted(split.loc[ig, "symbol"]) == sorted(IG_SYMBOLS)
    assert split.loc[ig, "set"].isin(["O", "O2", "E_extra"]).all()          # ig is not an excluded class
    O = split[split["set"] == "O"].sort_values("col")
    O2 = split[split["set"] == "O2"].sort_values("col")
    outO, outO2 = ~pt.library_columns(O), ~pt.library_columns(O2)
    assert outO.sum() >= 1 and outO2.sum() >= 1 and set(O.loc[outO, "gene_class"]) == {"ig"}
    cells = pd.read_parquet(d / "cells.parquet")
    Yp = fx_ig["Y"][cells["row"].to_numpy()]
    YO, YO2 = Yp[:, O["col"].to_numpy()], Yp[:, O2["col"].to_numpy()]
    libO, libO2 = YO[:, ~outO].sum(axis=1).astype(float), YO2[:, ~outO2].sum(axis=1).astype(float)
    # the stored libraries leave the ig counts out (they are large in the plasma cells)
    np.testing.assert_array_equal(cells["lib_O"], libO)
    assert (YO[:, outO].sum(axis=1) > 0).mean() > 0.5 and (cells["lib_O"] < YO.sum(axis=1)).any()
    np.testing.assert_array_equal(pd.read_parquet(d / "plasmode.parquet")["lib_O2"], libO2)
    assert (libO <= cells["lib_decontx_nondom"]).all() and (libO2 <= cells["lib_decontx_nondom"]).all()
    sens = pd.read_parquet(d / "cells_all_tissues.parquet")
    Ys = fx_ig["Y"][sens["row"].to_numpy()][:, O["col"].to_numpy()]
    np.testing.assert_array_equal(sens["lib_O"], Ys[:, ~outO].sum(axis=1))
    # the ig genes stay ordering features: every O (O2) gene is a column of x_O (x_O2), on lib_O (lib_O2)
    (g0, x0, j0), (g1, x1, j1), (g2, x2, j2) = seen[:3]
    assert j0 is j1 is j2 is None
    assert g0 == O["ensembl_id"].tolist() and g1 == O2["ensembl_id"].tolist() and g2 == g0
    ok, ok2 = libO > 0, libO2 > 0
    np.testing.assert_allclose(x0.toarray(), ex.log1p_cp10k(sp.csr_matrix(YO[ok]), libO[ok]).toarray(), rtol=1e-6)
    np.testing.assert_allclose(x1.toarray(), ex.log1p_cp10k(sp.csr_matrix(YO2[ok2]), libO2[ok2]).toarray(),
                               rtol=1e-6)
    oks = Ys[:, ~outO].sum(axis=1) > 0
    np.testing.assert_allclose(x2.toarray(), ex.log1p_cp10k(sp.csr_matrix(Ys[oks]),
                                                             Ys[oks][:, ~outO].sum(axis=1)).toarray(), rtol=1e-6)
    # every half takes the rows of the full-data x_O (the corrected library), not a stored column
    want = pt.ordering_expression(sp.csr_matrix(YO), libO).toarray()
    halves = pd.read_parquet(d / "halves.parquet")
    hx = [x for _, x, j in seen if j is not None]
    assert len(hx) == 2
    for h, xh in enumerate(hx):
        pos = np.searchsorted(cells["row"].to_numpy(), halves.loc[halves["half_id"] == h, "row"].to_numpy())
        np.testing.assert_allclose(xh.toarray(), want[pos[ok[pos]]], rtol=1e-6)
    # diagnostics and the design table: distributions, shares and counts of the genes outside the libraries
    lo = diag["ordering_library"]
    assert lo["n_O_outside_library"] == int(outO.sum()) and lo["n_O2_outside_library"] == int(outO2.sum())
    assert lo["outside_library_by_class"] == {"O": {"ig": int(outO.sum())}, "O2": {"ig": int(outO2.sum())}}
    assert lo["lib_O"] == pt._distribution(libO) and lo["lib_O2"] == pt._distribution(libO2)
    assert lo["lib_O_share_median"] == pytest.approx(float(np.median(libO / cells["lib_decontx_nondom"])))
    tab = pt.build_design_table(out=out / "pt", tables_dir=out / "t")
    assert int(tab["n_O_outside_library"].iloc[0]) == int(outO.sum()) and tab["lib_O_median"].iloc[0] == \
        float(np.median(libO))
    assert pt.two_gene_violations(d) == []


def test_libraries_follow_the_current_library_rule(fx_ig, out, monkeypatch, tmp_path):
    """lib_O and lib_O2 sum the O and O2 genes whose stored gene_class is empty, and the extract wrote gene_class and
    lib_decontx_nondom under the library rule of its run: after a change of shared.dominant_gene_regex the stage
    refuses the extract of the old rule (before writing anything; the CLI exits 1), and on the extract rerun under
    the new rule lib_O follows the new classes."""
    d = tmp_path / "immune"
    shutil.copytree(fx_ig["dir"], d)
    P = ex.paths("immune", d)
    sh = common.PRESPECIFIED["shared"]
    kw = dict(extract_dir=d, out=out / "pt", forced=fx_ig["forced"], force_busy=True, n_halves=0, log=lambda m: None)
    args = ["B_plasma", "--extract-dir", str(d), "--out", str(out / "pt"), "--tables-dir", str(out / "t"),
            "--force-busy", "--no-halves"]
    monkeypatch.setattr(pt, "limit_threads", lambda n: None)
    assert pt.library_rule_problems("immune", d) == []
    try:
        monkeypatch.setitem(sh, "dominant_gene_regex", dict(sh["dominant_gene_regex"], ig=r"^(IGKC|JCHAIN)$"))
        ex._dominant_patterns.cache_clear()
        why = pt.library_rule_problems("immune", d)
        assert len(why) == 2 and "follows another library rule" in why[0]
        assert why[1].startswith(f"{len(IG_SYMBOLS) - 2} gene_class values") and "IGHA1 'ig' -> ''" in why[1]
        with pytest.raises(pt.StaleExtract, match="rerun python -m sagmb.data.extract immune first"):
            pt.run_lineage("B_plasma", **kw)
        assert not (out / "pt").exists()
        assert pt.main(args) == 1 and not (out / "pt").exists() and not (out / "t").exists()
        # an extract that records no rule never follows one; the recorded rule alone is not enough either
        meta = json.loads(P["meta"].read_text())
        common.write_json(meta | {"layers": {"decontx": {}}}, P["meta"])
        assert "follows no recorded library rule" in pt.library_rule_problems("immune", d)[0]
        common.write_json(meta | {"layers": {"decontx": {"library_rule_sha256": E.library_rule()["sha256"]}}},
                          P["meta"])
        why = pt.library_rule_problems("immune", d)
        assert len(why) == 1 and "gene_class values" in why[0]
        # the extract rerun under the new rule: gene classes and lib_decontx_nondom recomputed (the genes that left
        # the ig class join the library), then the stage runs and lib_O follows the new classes
        genes = pd.read_parquet(P["genes"])
        old_dom = genes["gene_class"].ne("").to_numpy()
        genes["gene_class"] = [ex.gene_class(f) for f in genes["feature_name"]]
        new_dom = genes["gene_class"].ne("").to_numpy()
        joined = set(genes.loc[old_dom & ~new_dom, "symbol"])
        assert joined == set(IG_SYMBOLS) - {"IGKC", "JCHAIN"}
        genes.to_parquet(P["genes"], index=False)
        cells = pd.read_parquet(P["cells"])
        cells["lib_decontx_nondom"] += fx_ig["Y"][:, old_dom & ~new_dom].sum(axis=1)
        cells.to_parquet(P["cells"], index=False)
        assert pt.library_rule_problems("immune", d) == []
        pt.run_lineage("B_plasma", **kw)
        dd = pt.lineage_dir("B_plasma", out / "pt")
        split = pd.read_csv(dd / "gene_split.csv")
        O = split[split["set"] == "O"].sort_values("col")
        inO = pt.library_columns(O)
        assert set(O.loc[~inO, "symbol"]) <= {"IGKC", "JCHAIN"} and set(O.loc[inO, "symbol"]) & joined
        cp = pd.read_parquet(dd / "cells.parquet")
        np.testing.assert_array_equal(cp["lib_O"], fx_ig["Y"][cp["row"].to_numpy()][:, O.loc[inO, "col"].to_numpy()]
                                      .sum(axis=1))
        assert json.loads((dd / pt.DIAGNOSTICS).read_text())["prespecified_shared_sha256"] == \
            pt.prespecified_hashes()["shared"]
    finally:
        monkeypatch.undo()
        ex._dominant_patterns.cache_clear()


def test_halves_resume_and_fingerprint(fx, out, monkeypatch):
    _run(fx, out, n_halves=2)
    d = pt.lineage_dir("B_plasma", out / "pt")
    calls = []
    real = pt.run_dpt
    monkeypatch.setattr(pt, "run_dpt", lambda *a, **k: (calls.append(k.get("jitter_frac")), real(*a, **k))[1])
    # (the spy counts DPT runs with a jittered root, i.e. halves)
    diag = _run(fx, out, n_halves=4)
    assert sum(c is not None for c in calls) == 2              # halves 0 and 1 were loaded, 2 and 3 computed
    assert diag["halves"]["donor"]["n_done"] == 4
    resumed = pd.read_parquet(d / "halves.parquet")
    monkeypatch.setattr(pt, "run_dpt", real)
    _run(fx, out, sub="fresh", n_halves=4)
    pd.testing.assert_frame_equal(resumed, pd.read_parquet(pt.lineage_dir("B_plasma", out / "fresh")
                                                           / "halves.parquet"))
    # other inputs (another forced set changes O): refused, then discarded with restart
    other = dict(fx["forced"])
    other.pop(next(iter(other)))
    kw = dict(extract_dir=fx["dir"], out=out / "pt", forced=other, force_busy=True, log=lambda m: None)
    with pytest.raises(pt.StaleHalves, match="restart-halves"):
        pt.run_lineage("B_plasma", n_halves=2, **kw)
    diag = pt.run_lineage("B_plasma", n_halves=2, restart_halves=True, **kw)
    assert diag["halves"]["donor"]["n_done"] == 2
    assert not (d / "halves" / "donor_h003.json").exists()
    # --no-halves keeps and summarises the stored halves (halves.parquet holds exactly those)
    diag = pt.run_lineage("B_plasma", no_halves=True, **kw)
    assert diag["halves"]["run"] is False and diag["halves"]["donor"]["n_done"] == 2
    assert sorted(set(pd.read_parquet(d / "halves.parquet")["half_id"])) == [0, 1]
    # halves of other inputs (another design record): --no-halves refuses to summarise them too, and leaves the
    # stored and assembled halves as they were
    other2 = dict(other)
    other2.pop(next(iter(other2)))
    kw2 = dict(kw, forced=other2)
    assembled = {f: (d / f).read_bytes() for f in ("halves.parquet", "halves_summary.csv")}
    with pytest.raises(pt.StaleHalves, match=r"may not be summarised \(made from other inputs.*fingerprint"):
        pt.run_lineage("B_plasma", no_halves=True, **kw2)
    assert {f: (d / f).read_bytes() for f in assembled} == assembled and (d / "halves" / "donor_h001.json").exists()
    # with --restart-halves they are discarded, and no assembled halves outlive them
    diag = pt.run_lineage("B_plasma", no_halves=True, restart_halves=True, **kw2)
    assert diag["halves"]["run"] is False and diag["halves"]["donor"]["n_done"] == 0
    assert not (d / "halves").exists() and not (d / "halves.parquet").exists()
    assert not (d / "halves_summary.csv").exists() and (d / "placebo.parquet").exists()
    # a later run with halves starts a fresh design
    assert pt.run_lineage("B_plasma", n_halves=1, **kw2)["halves"]["donor"]["n_done"] == 1


def test_halves_of_the_old_protocol_are_refused_and_restarted(fx, out, monkeypatch, capsys):
    _run(fx, out, n_halves=2)
    hdir = pt.lineage_dir("B_plasma", out / "pt") / "halves"
    rec = json.loads((hdir / "design.json").read_text())
    common.write_json(rec | {"version": "2", "fingerprint": "old"}, hdir / "design.json")   # a pre-G1 run
    with pytest.raises(pt.StaleHalves, match="module version '2' -> '3'"):
        _run(fx, out, n_halves=2)
    # the CLI (reproduce_all's command 'all' included) exits STALE_EXIT with the reason, nothing written
    monkeypatch.setattr(pt, "limit_threads", lambda n: None)
    # Give the CLI the same synthetic gene split as _run without loading licensed references.
    unmapped = pd.DataFrame(columns=["symbol", "references", "reason"])
    monkeypatch.setattr(pt, "forced_genes", lambda genes: (fx["forced"], unmapped))
    args = ["B_plasma", "--extract-dir", str(fx["dir"]), "--out", str(out / "pt"), "--tables-dir", str(out / "t"),
            "--force-busy", "--halves", "2"]
    assert pt.main(args) == pt.STALE_EXIT == 1
    assert "--restart-halves" in capsys.readouterr().err and not (out / "t" / "design_lineages.csv").exists()
    assert pt.main(args + ["--restart-halves"]) == 0
    assert json.loads((hdir / "design.json").read_text())["version"] == pt.VERSION
    assert (out / "t" / "design_lineages.csv").exists()
    # with matching halves --restart-halves discards nothing: they are resumed
    calls = []
    real = pt.run_dpt
    monkeypatch.setattr(pt, "run_dpt", lambda *a, **k: (calls.append(k.get("jitter_frac")), real(*a, **k))[1])
    assert pt.main(args + ["--restart-halves"]) == 0
    assert sum(c is not None for c in calls) == 0


def _other_placebo(monkeypatch):
    """Make every later run recompute another full-data placebo (as if W had not been reproduced)."""
    real = pt.placebo_orderings

    def other(*a, **k):
        df, vecs = real(*a, **k)
        df["u_proj03"] = df["u_proj03"].to_numpy()[::-1]
        return df, vecs
    monkeypatch.setattr(pt, "placebo_orderings", other)
    return real


def test_resumed_halves_need_the_same_full_data_placebo(fx, out, monkeypatch):
    _run(fx, out, n_halves=2)
    d = pt.lineage_dir("B_plasma", out / "pt")
    hdir = d / "halves"
    plac_bytes, ref_bytes = (d / "placebo.parquet").read_bytes(), (hdir / pt.PLACEBO_REF).read_bytes()
    plac = pd.read_parquet(d / "placebo.parquet")
    assert json.loads(ref_bytes)["placebo_sha256"] == pt.placebo_sha256(plac)
    real = _other_placebo(monkeypatch)
    # refused, and refused again on a plain repeat: the refused run leaves placebo.parquet and the reference alone
    for _ in range(2):
        with pytest.raises(pt.StaleHalves, match="differs from the placebo.parquet the stored halves were made with"):
            _run(fx, out, n_halves=2)
        assert (d / "placebo.parquet").read_bytes() == plac_bytes
        assert (hdir / pt.PLACEBO_REF).read_bytes() == ref_bytes
    # --no-halves refuses to summarise them too, and an intermediate --no-halves run changes nothing
    with pytest.raises(pt.StaleHalves, match="may not be summarised"):
        _run(fx, out, no_halves=True)
    assert (d / "placebo.parquet").read_bytes() == plac_bytes
    with pytest.raises(pt.StaleHalves, match="restart-halves"):
        _run(fx, out, n_halves=2)
    # with --restart-halves the halves are recomputed with the new placebo, which is then the reference
    diag = _run(fx, out, n_halves=2, restart_halves=True)
    assert diag["halves"]["donor"]["n_done"] == 2
    new = pd.read_parquet(d / "placebo.parquet")
    assert not new.equals(plac) and np.array_equal(new["u_proj03"], plac["u_proj03"].to_numpy()[::-1])
    assert json.loads((hdir / pt.PLACEBO_REF).read_text())["placebo_sha256"] == pt.placebo_sha256(new)
    # back to the reproduced W: the halves of the other placebo are refused in turn
    monkeypatch.setattr(pt, "placebo_orderings", real)
    with pytest.raises(pt.StaleHalves):
        _run(fx, out, n_halves=2)
    _run(fx, out, n_halves=2, restart_halves=True)
    assert (d / "placebo.parquet").read_bytes() == plac_bytes


def test_missing_placebo_files_and_the_reference(fx, out):
    _run(fx, out, n_halves=2)
    d = pt.lineage_dir("B_plasma", out / "pt")
    hdir = d / "halves"
    plac_bytes = (d / "placebo.parquet").read_bytes()
    # a missing placebo.parquet: the reference still identifies the halves' placebo, so they are resumed
    (d / "placebo.parquet").unlink()
    diag = _run(fx, out, n_halves=2)
    assert diag["halves"]["donor"]["n_done"] == 2 and (d / "placebo.parquet").read_bytes() == plac_bytes
    # stored halves without a reference are refused (and a repeat is refused again)
    (hdir / pt.PLACEBO_REF).unlink()
    for _ in range(2):
        with pytest.raises(pt.StaleHalves, match=f"no {pt.PLACEBO_REF}"):
            _run(fx, out, n_halves=2)
        assert not (hdir / pt.PLACEBO_REF).exists()
    diag = _run(fx, out, n_halves=2, restart_halves=True)
    assert diag["halves"]["donor"]["n_done"] == 2 and (hdir / pt.PLACEBO_REF).exists()
    # with no stored half there is nothing to protect: a run writes the reference of its own placebo
    shutil.rmtree(hdir)
    _run(fx, out, n_halves=0)
    assert json.loads((hdir / pt.PLACEBO_REF).read_text())["placebo_sha256"] == pt.placebo_sha256(
        pd.read_parquet(d / "placebo.parquet"))


def test_placebo_sha256_follows_ranks_nans_and_columns():
    a = pd.DataFrame({"row": [3, 4, 5], "u_proj00": [0.5, np.nan, 0.25]})
    assert pt.placebo_sha256(a) == pt.placebo_sha256(a.copy())
    assert pt.placebo_sha256(a) != pt.placebo_sha256(a.assign(u_proj00=[0.25, np.nan, 0.5]))
    assert pt.placebo_sha256(a) != pt.placebo_sha256(a.assign(u_proj00=[0.5, 0.0, 0.25]))      # NaN is not 0
    assert pt.placebo_sha256(a) != pt.placebo_sha256(a.rename(columns={"u_proj00": "u_proj01"}))
    assert pt.placebo_sha256(a) != pt.placebo_sha256(a.assign(row=[3, 4, 6]))


def test_full_data_b4_identity_is_enforced(fx, out, monkeypatch):
    real = pt.run_dpt

    def scaled(*a, **k):
        res = real(*a, **k)
        if k.get("keep_pcs") and k.get("jitter_frac") is None and res.loadings is not None:
            res.loadings = res.loadings * 2.0                    # loadings no longer orthonormal
        return res
    monkeypatch.setattr(pt, "run_dpt", scaled)
    with pytest.raises(RuntimeError, match="B4 placebo on the full data"):
        _run(fx, out)
    d = pt.lineage_dir("B_plasma", out / "pt")
    assert not (d / "placebo.parquet").exists() and not (d / pt.DIAGNOSTICS).exists()


def test_unrelated_keys_leave_lineages_and_halves_current(fx, out, monkeypatch):
    _run(fx, out, n_halves=2)
    calls = []
    real = pt.run_dpt
    monkeypatch.setattr(pt, "run_dpt", lambda *a, **k: (calls.append(k.get("jitter_frac")), real(*a, **k))[1])
    # keys this stage does not read: an F1 leadlag key, a new C2 key, cond, sim and an unread shared key
    monkeypatch.setitem(LL, "confirmatory", "Holm over 2 lineages (reworded at F1)")
    monkeypatch.setitem(LL, "placebo_reporting", "reworded")
    monkeypatch.setitem(LL, "c2_new_key", {"a": 1})
    monkeypatch.setitem(common.PRESPECIFIED["cond"], "j_min_rule", "reworded")
    monkeypatch.setitem(common.PRESPECIFIED["sim"], "leadlag_root", "reworded")
    monkeypatch.setitem(common.PRESPECIFIED["shared"], "margins", {"cond_m_fisher_z": 0.2})
    monkeypatch.setitem(common.PRESPECIFIED["shared"], "state_definition", "reworded (descriptive)")
    assert len(pt.build_design_table(out=out / "pt", tables_dir=out / "t")) == 1        # stored lineage current
    diag = _run(fx, out, n_halves=2)                                                    # stored halves resumed
    assert sum(c is not None for c in calls) == 0 and diag["halves"]["donor"]["n_done"] == 2
    # a key the stage reads makes both stale
    gap0, qc0 = dict(LL["gap_flag"]), dict(common.PRESPECIFIED["shared"]["cell_qc"])
    monkeypatch.setitem(common.PRESPECIFIED["shared"], "cell_qc", dict(qc0, consortium_qc="reworded"))
    with pytest.raises(RuntimeError, match="PRESPECIFIED shared keys read"):
        pt.build_design_table(out=out / "pt", tables_dir=out / "t")
    monkeypatch.setitem(common.PRESPECIFIED["shared"], "cell_qc", qc0)
    monkeypatch.setitem(LL, "gap_flag", dict(gap0, threshold=0.25))
    with pytest.raises(RuntimeError, match="PRESPECIFIED leadlag keys read by the stage changed"):
        pt.build_design_table(out=out / "pt", tables_dir=out / "t")
    with pytest.raises(pt.StaleHalves, match="restart-halves"):
        _run(fx, out, n_halves=2)


def test_few_donors_fallback_adds_cell_halves(tmp_path, out):
    f4 = make_extract(tmp_path / "x4" / "immune", n_donors=4, per_donor=150, seed=4)
    diag = _run(f4, out, n_halves=2)
    assert diag["donor_rule"]["pass"] is False and diag["donor_rule"]["fallback"] == "M7c"
    assert diag["halves"]["donor"]["n_design"] == 6 and diag["halves"]["donor_meta"]["enumerated"]
    assert diag["halves"]["cell"]["n_design"] == 200 and diag["halves"]["cell"]["n_done"] == 2
    assert diag["halves"]["donor"]["kish_donors_median"] == pytest.approx(2.0, abs=0.01)
    assert diag["halves"]["cell"]["n_state_flagged_design"] == 0
    h = pd.read_parquet(pt.lineage_dir("B_plasma", out / "pt") / "halves.parquet")
    assert set(h["kind"]) == {"donor", "cell"}
    c0, c1 = (set(h.loc[(h["kind"] == "cell") & (h["half_id"] == k), "row"]) for k in (0, 1))
    assert not c0 & c1
    tab = pt.build_design_table(out=out / "pt", tables_dir=out / "tables")
    tab = pd.read_csv(out / "tables" / "design_lineages.csv")
    assert tab["fallback"].iloc[0] == "M7c" and int(tab["cell_halves_done"].iloc[0]) == 2


def test_tables_cli_rebuilds_from_diagnostics(fx, out):
    _run(fx, out)
    assert pt.main(["tables", "--out", str(out / "pt"), "--tables-dir", str(out / "t2")]) == 0
    tab = pd.read_csv(out / "t2" / "design_lineages.csv")
    assert tab["lineage"].tolist() == ["B_plasma"]
    with pytest.raises(RuntimeError, match="not the canonical"):          # smoke rows never reach common.TABLES
        pt.main(["tables", "--out", str(out / "pt")])


def test_cli_rejects_extract_dir_with_all(capsys):
    with pytest.raises(SystemExit):
        pt.main(["all", "--extract-dir", "/nonexistent"])


def test_cli_missing_extract_exits_1(out, capsys):
    assert pt.main(["AT2_AT1", "--force-busy"]) == 1
    assert "no extract of lung" in capsys.readouterr().err


def _subprocess_run(fx, base: Path, threads: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    o = base / f"out{threads}"
    code = (f"import sys; sys.path.insert(0, {str(SRC)!r}); from sagmb.leadlag import pseudotime as pt; "
            f"pt.limit_threads({threads}); import json; "
            f"forced = json.load(open({str(base / 'forced.json')!r})); "
            f"pt.run_lineage('B_plasma', extract_dir={str(fx['dir'])!r}, out={str(o)!r}, forced=forced, "
            f"force_busy=True, n_halves=2, log=lambda m: None)")
    env = common.thread_env(threads)
    env["SAGMB_OUT"] = str(base / "unused_out")
    subprocess.run([sys.executable, "-c", code], check=True, env=env, timeout=600)
    d = o / "B_plasma"
    return pd.concat([pd.read_parquet(d / "cells.parquet")[["row", "dpt", "u"]],
                      pd.read_parquet(d / "plasmode.parquet")[["dpt", "u"]].add_prefix("p_")], axis=1), \
        pd.read_parquet(d / "halves.parquet")


def test_determinism_across_thread_counts(fx, tmp_path):
    (tmp_path / "forced.json").write_text(json.dumps(fx["forced"]))
    c1, h1 = _subprocess_run(fx, tmp_path, 1)
    c2, h2 = _subprocess_run(fx, tmp_path, 2)
    np.testing.assert_array_equal(c1["row"], c2["row"])
    for col in ("dpt", "p_dpt"):
        np.testing.assert_allclose(c1[col], c2[col], rtol=1e-4, atol=1e-6)
    for col in ("u", "p_u"):
        assert np.nanmax(np.abs(c1[col] - c2[col])) <= 2.0 / len(c1)
    np.testing.assert_allclose(h1["u"], h2["u"], atol=2.0 / len(c1))
    assert not (tmp_path / "unused_out").exists()


def test_cli_all_runs_every_lineage_and_honours_force_busy_env(tmp_path, out, monkeypatch):
    seen, codes, checked = [], [], []
    monkeypatch.setattr(pt, "run_lineage", lambda lin, **kw: (seen.append((lin, kw["force_busy"], kw["n_halves"],
                                                                          kw["no_halves"])), codes.append(kw["code"])))
    monkeypatch.setattr(pt, "limit_threads", lambda n: None)
    monkeypatch.setattr(pt, "extract_identity",
                        lambda ds, d=None, content=True: {"canonical": True, "dataset": ds, "dir": "x"})
    monkeypatch.setattr(pt, "check_library_rule", lambda lin, d=None: checked.append(lin))
    n_code = []
    monkeypatch.setattr(common, "stage_code_state", lambda: (n_code.append(1), {"run_id": "r"})[1])
    monkeypatch.setenv("SAGMB_FORCE_BUSY", "1")
    assert pt.main(["all", "--halves", "6", "--tables-dir", str(tmp_path / "t")]) == 0
    assert seen == [(lin, True, 6, False) for lin in pt.LINEAGES]
    # every target's extract is checked against the library rule up front; the code records are taken once, before
    # the first lineage, and handed to every lineage
    assert checked == list(pt.LINEAGES) and len(n_code) == 1
    assert all(c is codes[0] for c in codes) and codes[0]["code_state"] == {"run_id": "r"}
    monkeypatch.delenv("SAGMB_FORCE_BUSY")
    seen.clear()
    assert pt.main(["AT2_AT1", "--no-halves", "--tables-dir", str(tmp_path / "t")]) == 0
    assert seen == [("AT2_AT1", False, None, True)]
    assert (tmp_path / "t" / "design_lineages.csv").exists()


# ----------------------------------------------------------------------------
# Decision rows
# ----------------------------------------------------------------------------


def test_decision_rows_validate_and_do_not_clash(tmp_log):
    import importlib
    from sagmb import decisions, decisions_leadlag
    rows = decisions_leadlag.rows()
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) and all(i.startswith("pt_") for i in ids)
    assert {"pt_split_tf_forced", "pt_library_caveat", "pt_temporal_r2", "pt_half_composition", "pt_load_guard",
            "pt_canonical_outputs", "pt_run_info", "pt_root", "pt_root~s1", "pt_ordering_library",
            "pt_placebo_halves", "pt_placebo_two_group", "pt_prespecified_keys", "pt_split_integer_counts",
            "pt_extract_identity", "pt_extract_library_rule"} <= set(ids)
    by = {r["id"]: r for r in rows}
    assert by["pt_library_caveat"]["status"] == by["pt_root~s1"]["status"] == "superseded"
    assert "superseded on 2026-10-27 (pt_root)" in by["pt_root~s1"]["note"]
    assert "pt_ordering_library" in by["pt_library_caveat"]["note"]
    post_look = "made on design quantities seen after the full-data run"
    for i in ("pt_root", "pt_ordering_library", "pt_placebo_halves", "pt_placebo_two_group"):
        assert by[i]["date"] == "2026-10-27" and by[i]["status"] == "module_design" and post_look in by[i]["note"], i
    # the implementation review of G1: ig genes outside the ordering libraries, the keys read, the code state
    ol = by["pt_ordering_library"]
    assert "genes of shared.library_genes" in ol["item"] and "outside lib_O and lib_O2" in ol["item"]
    assert ("the memo premise ('O and O2 hold only protein-coding non-dominant genes') is not guaranteed by the "
            "rule for ig" in ol["note"] and "in the implementation review before the rerun" in ol["note"]
            and "on the data none occurs" in ol["note"] and post_look in ol["note"])
    assert "state_definition, state_map" not in by["pt_prespecified_keys"]["item"]
    assert "not the descriptive state_definition" in by["pt_prespecified_keys"]["item"]
    assert "common.stage_code_state()" in by["pt_run_info"]["item"]
    assert "taken once before any computation" in by["pt_run_info"]["item"]
    elr = by["pt_extract_library_rule"]
    assert elr["date"] == "2026-10-27" and "layers.decontx.library_rule_sha256" in elr["item"]
    assert "shared.dominant_gene_regex" in elr["item"] and "StaleExtract" in elr["item"]
    hr = by["pt_half_resume"]["item"]
    assert "--no-halves also refuses to summarise such halves, whether their design record or their placebo" in hr
    assert "removes both when there are none" in hr
    assert "1%" in by["pt_root"]["note"] and "0.75" in by["pt_root"]["note"]
    assert "design-leadlag section 4" in by["pt_root"]["note"] and "deviation" in by["pt_root"]["note"]
    assert all(r["status"] in ("module_design", "superseded") for r in rows)
    df = decisions.write_module_rows("leadlag", rows)
    assert decisions.validate(df) == []
    for m in ("s0", "s1", "extract", "marginals", "inputs", "paper_assets", "pipeline"):
        try:
            other = importlib.import_module(f"sagmb.decisions_{m}").rows()
        except ImportError:
            continue
        assert not set(ids) & {r["id"] for r in other}, m
