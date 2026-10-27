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
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sagmb import common
from sagmb.data import extracted as ex
from sagmb.data import states
from sagmb.leadlag import pseudotime as pt

SRC = Path(__file__).resolve().parents[2] / "src"
LL = common.PRESPECIFIED["leadlag"]
N_LOW = 20
FORCED = slice(N_LOW, N_LOW + 60)
TFS = slice(100, 106)                       # Lambert TFs that no reference names (forced by the TF rule)


@pytest.fixture(scope="module", autouse=True)
def _threads():
    pt.limit_threads(2)


# ----------------------------------------------------------------------------
# Synthetic extract
# ----------------------------------------------------------------------------


def make_extract(d: Path, n_donors: int = 10, per_donor: int = 100, p: int = 400, seed: int = 0,
                 dataset: str = "immune") -> dict:
    """An extract directory in the format of ``sagmb.data.extracted`` holding a B -> plasma lineage.

    Tissues T1 and T2 hold both states; T3 holds only B cells (dropped by the tissue rule).  Extra rows that the
    lineage rule must exclude: 5' cells, cells outside the cap, a non-lineage label, a generic label and one cell
    below the QC library threshold.  Genes 100-105 are TFs; the last three genes are of dominant classes.
    """
    rng = np.random.default_rng(seed)
    ens = [f"ENSG9{i:07d}" for i in range(p)]
    sym = [f"G{i:04d}" for i in range(p)]
    sym[p - 1], sym[p - 2], sym[p - 3] = "MT-FAKE1", "MT-FAKE2", "RPL99"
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
    common.write_json({"source": {"display_path": "synthetic", "sha256": "synthetic"}, "dataset": dataset},
                      paths["meta"])
    forced = {e: "hgnc_approved" for e in ens[FORCED]}
    return {"dir": d, "cells": cells, "genes": genes, "Y": Y, "forced": forced, "tau": tau}


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    return make_extract(tmp_path_factory.mktemp("extract") / "immune")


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
    assert f">= {pt.TISSUE_MIN_CELLS} cells" in LL["lineage_tissue_rule"]
    assert ">= 1%" in LL["gene_split"]["expressed"] and pt.EXPRESSED_MIN_FRAC == 0.01
    assert "(" + ", ".join(pt.FORCED_REFERENCES) + ";" in LL["gene_split"]["forced_evaluation"]
    assert "1/2 ordering set O, 1/4 plasmode ordering set O2, 1/4 evaluation set" in LL["gene_split"]["other_genes"]
    lab = pt.SPLIT_PATTERN
    assert lab.count("O") / len(lab) == 0.5 and lab.count("O2") / len(lab) == 0.25 == lab.count("E_extra") / len(lab)
    assert "10%" in LL["half_samples"]["root_jitter"] and pt.ROOT_JITTER_FRAC == 0.10
    assert LL["dpt"]["time"] == "quantile scale u = (midrank(t) - 1/2) / n"
    assert pt.primary_stratum() == "3p"
    assert set(pt.LINEAGES) == {"B_plasma", "mono_macro", "AT2_AT1"}
    assert pt.HALF_STATE_MIN == LL["donor_rule"]["min_cells_per_tertile"]
    if "temporal_r2" in LL:                      # once the requested key exists, the constants must match it
        txt = json.dumps(LL["temporal_r2"])
        assert "0.05" in txt and "400" in txt and "10" in txt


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


def test_cramers_v_and_kish():
    a = np.repeat(["x", "y"], 100)
    assert pt.cramers_v(a, a) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert pt.cramers_v(rng.integers(0, 3, 5000), rng.integers(0, 10, 5000)) < 0.05
    assert math.isnan(pt.cramers_v(np.zeros(10), np.arange(10)))
    assert pt.kish_n(np.repeat(["a", "b", "c", "d"], 25)) == pytest.approx(4.0)
    assert pt.kish_n(np.repeat(["a", "b"], [90, 10])) == pytest.approx(100 ** 2 / (90 ** 2 + 10 ** 2))
    assert math.isnan(pt.kish_n([]))


def test_choose_root_rule_and_jitter():
    rng = np.random.default_rng(0)
    pcs = rng.normal(size=(200, 5))
    mask = np.zeros(200, bool)
    mask[50:150] = True
    root, k = pt.choose_root(pcs, mask)
    c = pcs[mask].mean(axis=0)
    dist = np.linalg.norm(pcs - c, axis=1)
    dist[~mask] = np.inf
    assert root == int(np.argmin(dist)) and k == 1
    cand = set(np.argsort(dist)[:10])
    picks = {pt.choose_root(pcs, mask, 0.10, np.random.default_rng(s))[0] for s in range(200)}
    assert picks <= cand and len(picks) >= 8
    assert pt.choose_root(pcs, mask, 0.10, np.random.default_rng(0))[1] == 10
    tie = np.zeros((4, 2))
    assert pt.choose_root(tie, np.array([False, True, True, True]))[0] == 1
    with pytest.raises(ValueError):
        pt.choose_root(pcs, np.zeros(200, bool))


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
    detect = rng.uniform(0, 0.5, p)
    detect[3:40] = 0.005
    mean = rng.gamma(1.0, 1.0, p)
    forced = {e: "hgnc_approved" for e in g["ensembl_id"].iloc[40:200]}
    forced[g["ensembl_id"].iloc[1]] = "hgnc_approved"          # a forced gene of an excluded class stays forced
    forced[g["ensembl_id"].iloc[300]] = "hgnc_approved"        # a TF that a reference also names
    return g, detect, mean, forced


def test_gene_split_invariants_and_strata_balance():
    g, detect, mean, forced = _genes()
    s = pt.gene_split(g, detect, mean, forced, "B_plasma")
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


def test_gene_split_forces_every_tf_into_e():
    g, detect, mean, forced = _genes()
    s = pt.gene_split(g, detect, mean, forced, "B_plasma")
    tf = s["is_tf"]
    assert tf.sum() == 10 and (s.loc[tf, "set"] == "E_forced").all()
    assert not s.loc[s["set"].isin(["O", "O2"]), "is_tf"].any()
    assert s.loc[300, "forced_via"] == "hgnc_approved"            # a reference mapping keeps its own label
    assert (s.loc[301:309, "forced_via"] == "lambert_tf").all()
    with pytest.raises(KeyError):                                 # genes.parquet must carry is_tf
        pt.gene_split(g.drop(columns="is_tf"), detect, mean, forced, "B_plasma")


def test_gene_split_is_seeded_and_order_invariant():
    g, detect, mean, forced = _genes()
    s1 = pt.gene_split(g, detect, mean, forced, "B_plasma")
    s2 = pt.gene_split(g, detect, mean, forced, "B_plasma")
    pd.testing.assert_frame_equal(s1, s2)
    perm = np.random.default_rng(3).permutation(len(g))
    s3 = pt.gene_split(g.iloc[perm].reset_index(drop=True), detect[perm], mean[perm], forced, "B_plasma")
    a = s1.set_index("ensembl_id")["set"]
    b = s3.set_index("ensembl_id")["set"].loc[a.index]
    pd.testing.assert_series_equal(a, b)
    s4 = pt.gene_split(g, detect, mean, forced, "mono_macro")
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
                                                                    "donor_h001.json"]
    assert not (d / pt.DIAGNOSTICS).exists()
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
    meta_sha = common.sha256_file(canon / "extract_meta.json")
    assert tab["extract_meta_sha256"].tolist() == [meta_sha] and tab["version"].astype(str).tolist() == [pt.VERSION]
    assert tab["prespecified_leadlag_sha256"].iloc[0] == common.prespecified_hash(["leadlag"])
    # the canonical extract changed since the run: refused for the committed table, allowed elsewhere
    meta = json.loads((canon / "extract_meta.json").read_text())
    common.write_json(meta | {"updated": "later"}, canon / "extract_meta.json")
    with pytest.raises(RuntimeError, match="changed since the run"):
        pt.build_design_table()
    assert len(pt.build_design_table(tables_dir=out / "scratch_tables")) == 1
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


def test_two_gene_violations(tmp_path):
    d = tmp_path / "lin"
    d.mkdir()
    pd.DataFrame({"ensembl_id": ["a", "b"], "r2_t": [0.1, 0.2]}).to_parquet(d / "ok.parquet")
    assert pt.two_gene_violations(d) == []
    pd.DataFrame({"tf": ["a"], "target": ["b"], "x": [1]}).to_csv(d / "pairs.csv", index=False)
    pd.DataFrame({"ensembl_id": ["a", "a"], "rho_x": [1, 2]}).to_parquet(d / "dup.parquet")
    (d / "hvg.txt").write_text("a\na\n")
    v = " ".join(pt.two_gene_violations(d))
    assert "pairs.csv: pair columns" in v and "dup.parquet: association-like" in v
    assert "dup.parquet: a gene occurs twice" in v and "hvg.txt" in v


# ----------------------------------------------------------------------------
# End to end on the synthetic lineage
# ----------------------------------------------------------------------------


def test_run_lineage_outputs_and_outcome_blindness(fx, out, monkeypatch):
    calls = []
    real = pt.run_dpt

    def spy(x, genes, root_mask, **kw):
        calls.append(list(genes))
        assert x.shape[1] == len(genes)
        return real(x, genes, root_mask, **kw)

    monkeypatch.setattr(pt, "run_dpt", spy)
    diag = _run(fx, out, n_halves=2)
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
    assert list(cells.columns) == ["row", "observation_joinid", "donor", "tissue", "state", "lib_decontx_nondom",
                                   "dpt", "u", "finite", "is_root", "root_state"]
    assert set(cells["tissue"]) == {"T1", "T2"} and cells["is_root"].sum() == 1
    assert cells.loc[cells["is_root"], "state"].iloc[0] == "B cell"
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
    info = json.loads((d / pt.RUN_INFO).read_text())
    assert {"git_head", "timing"} <= set(info) and info["timing"]["halves"]["donor"]["n"] == 2

    # temporal R2_t: one row per E gene, recomputed from the counts on the full-data u
    gt = pd.read_parquet(d / "gene_temporal.parquet")
    E = split[split["set"].isin(pt.EVAL_SETS)]
    assert list(gt["ensembl_id"]) == list(E.sort_values("col")["ensembl_id"]) and not set(gt["ensembl_id"]) & O
    Yp = fx["Y"][cells["row"].to_numpy()]
    x = ex.log1p_cp10k(sp.csr_matrix(Yp), cells["lib_decontx_nondom"].to_numpy())
    want = pt.temporal_r2(x, cells["u"].to_numpy(), cells["donor"], cols=E.sort_values("col")["col"].to_numpy())
    np.testing.assert_allclose(gt["r2_t"], want[0], rtol=1e-10, equal_nan=True)
    np.testing.assert_allclose(gt["r2_t_unadjusted"], want[1], rtol=1e-10, equal_nan=True)
    assert diag["temporal_r2"]["n_screen"] == int(((gt["detect_frac"] >= 0.10) & (gt["r2_t"] >= 0.01)).sum())
    # ordering library without the E genes
    sl = pd.read_parquet(d / "sensitivity_lib_nonE.parquet")
    e_nondom = split["set"].isin(pt.EVAL_SETS).to_numpy() & split["gene_class"].fillna("").eq("").to_numpy()
    np.testing.assert_array_equal(sl["lib_nonE"], cells["lib_decontx_nondom"] - Yp[:, e_nondom].sum(axis=1))
    assert (sl["row"] == cells["row"]).all() and sl["u"].notna().all()
    assert diag["sensitivity_lib_nonE"]["spearman_with_full"] > 0.5

    sens = pd.read_parquet(d / "cells_all_tissues.parquet")
    assert set(sens["tissue"]) == {"T1", "T2", "T3"} and (sens["ordering"] == "sensitivity_all_tissues").all()
    plas = pd.read_parquet(d / "plasmode.parquet")
    assert list(plas.columns) == ["row", "dpt", "u"] and (plas["row"] == cells["row"]).all()
    plac = pd.read_parquet(d / "placebo.parquet")
    assert plac.shape[1] == 22 and (plac["row"] == cells["row"]).all()
    halves = pd.read_parquet(d / "halves.parquet")
    assert list(halves.columns) == ["kind", "half_id", "pair_id", "row", "dpt", "u"]
    h0 = set(halves.loc[halves["half_id"] == 0, "row"])
    h1 = set(halves.loc[halves["half_id"] == 1, "row"])
    assert not h0 & h1 and h0 | h1 == set(cells["row"])
    hs = pd.read_csv(d / "halves_summary.csv")
    assert "seconds" not in hs.columns and {"cells_by_state", "state_flag", "kish_donors"} <= set(hs.columns)
    for f in ("donors.csv", "state_by_decile.csv", "tissue_by_decile.csv", "tissue_state_counts.csv",
              "halves_summary.csv", "gene_split_unmapped.csv", "diagnostics.json"):
        assert (d / f).exists(), f
    tab = pt.build_design_table(out=out / "pt", tables_dir=out / "tables")
    tab = pd.read_csv(out / "tables" / "design_lineages.csv")
    assert list(tab.columns) == pt.DESIGN_COLUMNS and tab["lineage"].tolist() == ["B_plasma"]
    assert not any("second" in c or "time" in c for c in tab.columns)
    assert int(tab["n_O"].iloc[0]) == len(O) and int(tab["donor_halves_done"].iloc[0]) == 2
    assert tab["extract_dataset"].tolist() == ["immune"] and not tab["extract_canonical"].iloc[0]
    assert int(tab["n_tf"].iloc[0]) == len(tfs) and tab["kish_donors"].iloc[0] > 9


def test_run_lineage_is_deterministic_and_byte_stable(fx, out):
    _run(fx, out, sub="a", n_halves=2)
    _run(fx, out, sub="b", n_halves=2)
    da, db = pt.lineage_dir("B_plasma", out / "a"), pt.lineage_dir("B_plasma", out / "b")
    stable = sorted(p.name for p in da.iterdir() if p.is_file() and p.name != pt.RUN_INFO)
    assert {"cells.parquet", "gene_temporal.parquet", "halves.parquet", "diagnostics.json"} <= set(stable)
    for f in stable:
        assert (da / f).read_bytes() == (db / f).read_bytes(), f
    pt.build_design_table(out=out / "a", tables_dir=out / "ta")
    pt.build_design_table(out=out / "b", tables_dir=out / "tb")
    assert (out / "ta" / "design_lineages.csv").read_bytes() == (out / "tb" / "design_lineages.csv").read_bytes()


def test_halves_resume_and_fingerprint(fx, out, monkeypatch):
    _run(fx, out, n_halves=2)
    d = pt.lineage_dir("B_plasma", out / "pt")
    calls = []
    real = pt.run_dpt
    monkeypatch.setattr(pt, "run_dpt", lambda *a, **k: (calls.append(k.get("jitter_frac")), real(*a, **k))[1])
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
    with pytest.raises(RuntimeError, match="restart-halves"):
        pt.run_lineage("B_plasma", n_halves=2, **kw)
    diag = pt.run_lineage("B_plasma", n_halves=2, restart_halves=True, **kw)
    assert diag["halves"]["donor"]["n_done"] == 2
    assert not (d / "halves" / "donor_h003.json").exists()
    # --no-halves keeps and summarises the stored halves
    diag = pt.run_lineage("B_plasma", no_halves=True, **kw)
    assert diag["halves"]["run"] is False and diag["halves"]["donor"]["n_done"] == 2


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
    seen = []
    monkeypatch.setattr(pt, "run_lineage", lambda lin, **kw: seen.append((lin, kw["force_busy"], kw["n_halves"],
                                                                         kw["no_halves"])))
    monkeypatch.setattr(pt, "limit_threads", lambda n: None)
    monkeypatch.setattr(pt, "extract_identity", lambda ds, d=None: {"canonical": True, "dataset": ds, "dir": "x"})
    monkeypatch.setenv("SAGMB_FORCE_BUSY", "1")
    assert pt.main(["all", "--halves", "6", "--tables-dir", str(tmp_path / "t")]) == 0
    assert seen == [(lin, True, 6, False) for lin in pt.LINEAGES]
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
            "pt_canonical_outputs", "pt_run_info"} <= set(ids)
    df = decisions.write_module_rows("leadlag", rows)
    assert decisions.validate(df) == []
    for m in ("s0", "s1", "extract", "marginals", "inputs", "paper_assets", "pipeline"):
        try:
            other = importlib.import_module(f"sagmb.decisions_{m}").rows()
        except ImportError:
            continue
        assert not set(ids) & {r["id"] for r in other}, m
