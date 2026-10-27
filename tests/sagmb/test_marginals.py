from __future__ import annotations

import json
import os
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sagmb import common
from sagmb.data import extracted as ex
from sagmb.data import marginals as mg
from sagmb.data import states as st

CD4 = "CD4-positive, alpha-beta T cell"
NAIVE_CD4 = "naive thymus-derived CD4-positive, alpha-beta T cell"
SYMBOLS = ["MT-CO1", "RPL13A", "HBB", "JCHAIN", "STAT1", "SPI1", "IGLL5"] + [f"GENE{i}" for i in range(24)]
TFS = {"STAT1", "SPI1"}

# (donor, tissue, cell_type, stratum, n_qc); extracted rows = min(n_qc, block_cap_sensitivity)
IMMUNE_BLOCKS = (
    [(f"D{j}", "Blood", "B cell", "3p", 60) for j in range(9)]
    + [("D0", "Spleen", "B cell", "3p", 520), ("D1", "Blood", "B cell", "5p", 55)]
    + [(f"D{j}", "Blood", CD4, "3p", 50) for j in range(3)]
    + [(f"D{j}", "Blood", NAIVE_CD4, "3p", 50) for j in range(3, 9)]
    + [(f"D{j}", "Spleen", "plasma cell", "3p", 20) for j in range(4)]
    + [(f"D{j}", "Blood", "T cell", "3p", 60) for j in range(2)]
)
KIDNEY_BLOCKS = [("TSP2", "Kidney", "kidney epithelial cell", "3p", 120),
                 ("TSP2", "Kidney", "endothelial cell", "3p", 55)]
# synthetic reference (reference_pairs format): TF->TF pairs, a self pair, an unmapped TF, an excluded target, a
# non-TF source and a repeated pair
REF_PAIRS = pd.DataFrame(
    [("STAT1", f"GENE{i}") for i in range(10)] + [("SPI1", f"GENE{i}") for i in range(5, 15)]
    + [("SPI1", "STAT1"), ("STAT1", "SPI1"), ("STAT1", "STAT1"), ("FOO", "GENE1"), ("STAT1", "HBB"),
       ("GENE3", "GENE4"), ("STAT1", "GENE0")], columns=["tf_symbol", "target_symbol"])


@pytest.fixture(autouse=True)
def _synthetic_reference(request, monkeypatch):
    """Tests use REF_PAIRS instead of the CollecTRI file (data tests keep the real reference)."""
    if request.node.get_closest_marker("data") is None:
        monkeypatch.setattr(mg, "reference_pairs", lambda: REF_PAIRS.copy())


def make_extract(base: Path, blocks=IMMUNE_BLOCKS, seed: int = 0, compartment: str = "Immune",
                 meta_extra: dict | None = None, block_table: bool = True, unextracted=()) -> Path:
    """A synthetic extract in the format of sagmb.data.extracted plus the extract's blocks.parquet and selection
    counts (cells scattered over the file rows); ``unextracted``: (donor, tissue, label, stratum, n_qc) blocks the
    extract did not keep."""
    rng = np.random.default_rng(seed)
    p = len(SYMBOLS)
    rows = []
    for b, (donor, tissue, ct, stratum, n_qc) in enumerate(blocks):
        n = min(n_qc, common.PRESPECIFIED["shared"]["block_cap_sensitivity"])
        ranks = rng.permutation(n)
        for i in range(n):
            rows.append({"donor_id": donor, "tissue_in_publication": tissue, "cell_type": ct, "stratum": stratum,
                         "block_n_qc": n_qc, "cap_rank": int(ranks[i]), "_b": b})
    cells = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(cells)
    rate = rng.gamma(0.6, 1.5, size=p)
    shift = rng.lognormal(0.0, 0.5, size=(len(blocks), p))
    depth = rng.lognormal(0.0, 0.4, size=n)
    Y = rng.poisson(rate[None, :] * shift[cells["_b"].to_numpy()] * depth[:, None])
    R = Y + rng.poisson(0.3, size=Y.shape)
    dom = np.array([ex.gene_class(s) != "" for s in SYMBOLS])
    extra_dom = rng.poisson(20, n)                      # dominant genes that are not protein-coding (IG_* biotypes)
    extra_nondom = rng.poisson(200, n) + 1
    cells["row"] = np.arange(n)
    cells["source_row"] = np.arange(n) * 3 + 1
    cells["observation_joinid"] = [f"j{i}" for i in range(n)]
    cells["assay"] = np.where(cells["stratum"] == "3p", "10x 3' v3", "10x 5' v2")
    cells["10X_run"] = [f"{d}_run{r % 2}" for d, r in zip(cells["donor_id"], cells["cap_rank"])]
    cells["sample_id"] = cells["donor_id"] + "_s"
    cells["sex"] = np.where(cells["donor_id"].str[-1].astype(int) % 2 == 0, "female", "male")
    cells["development_stage"] = "50-year-old stage"
    cells["compartment"] = compartment
    cells["manually_annotated"] = True
    cells["free_annotation"] = cells["cell_type"]
    cells["broad_cell_class"] = "cell"
    cells["_scvi_batch"] = "b0"
    cells["block_id"] = [ex.block_id(*t) for t in zip(cells["donor_id"], cells["tissue_in_publication"],
                                                      cells["cell_type"], cells["stratum"])]
    cells["block_eligible"] = cells["block_n_qc"] >= common.PRESPECIFIED["shared"]["block_min_cells"]
    lin = set(st.lineage_of_state("immune"))
    cells["lineage_state"] = st.cell_states(cells["cell_type"]).isin(lin)
    cells["in_cap"] = cells["cap_rank"] < common.PRESPECIFIED["shared"]["block_cap"]
    cells["lib_decontx_all"] = Y.sum(1) + extra_dom + extra_nondom
    cells["lib_decontx_nondom"] = Y[:, ~dom].sum(1) + extra_nondom
    cells["ngenes_decontx"] = (Y > 0).sum(1) + 50
    cells["lib_raw_all"] = R.sum(1) + extra_dom + extra_nondom
    cells["lib_raw_nondom"] = R[:, ~dom].sum(1) + extra_nondom
    cells["ngenes_raw"] = (R > 0).sum(1) + 50
    cells = cells[ex.CELL_COLUMNS]
    genes = pd.DataFrame({"col": np.arange(p), "source_col": np.arange(p) * 2, "ensembl_id":
                          [f"ENSG{i:011d}" for i in range(p)], "symbol": SYMBOLS, "feature_name": SYMBOLS,
                          "gene_class": [ex.gene_class(s) for s in SYMBOLS], "is_tf": [s in TFS for s in SYMBOLS]})
    common.ensure_dir(base)
    cells.to_parquet(base / "cells.parquet", index=False)
    genes.to_parquet(base / "genes.parquet", index=False)
    ex.write_csr(base / "counts_decontx.h5", sp.csr_matrix(Y.astype(np.int32)), "decontx", {"source_sha256": "x"})
    ex.write_csr(base / "counts_raw.h5", sp.csr_matrix(R.astype(np.int32)), "raw", {"source_sha256": "x"})
    n3 = int((cells["stratum"] == "3p").sum())
    n5 = n - n3

    def step(name, a3, a5, other=0):
        return {"step": name, "3p": a3, "5p": a5, "other": other, "total": a3 + a5 + other}
    meta = {"status": "complete", "source": {"sha256": "synthetic"},
            "selection": {"steps": [step("source", n3 + 40, n5, 9), step("assay_extracted", n3 + 40, n5),
                                    step("compartment_rule", n3 + 30, n5), step("excluded_states_dropped", n3 + 20, n5),
                                    step("qc_passed", n3 + 10, n5), step("extracted", n3, n5)],
                          "qc_failed": {"lib_only": {"3p": 6, "5p": 0, "other": 0, "total": 6}},
                          "selection_sha256": "s"},
            "ig_tr_diagnostic": {"n_ig_tr_biotype": 7, "n_not_caught": 3}}
    meta.update(meta_extra or {})
    (base / "extract_meta.json").write_text(json.dumps(meta))
    if block_table:
        g = cells.groupby("block_id")
        xb = pd.DataFrame({"block_id": list(g.groups)})
        first = g.first()
        for c in ("donor_id", "tissue_in_publication", "cell_type", "stratum"):
            xb[c] = xb["block_id"].map(first[c])
        xb["state"] = xb["cell_type"].map(st.state_of)
        xb["lineage_state"] = xb["block_id"].map(first["lineage_state"]).astype(bool)
        xb["n_qc"] = xb["block_id"].map(first["block_n_qc"]).astype(np.int64)
        xb["n_candidates"] = xb["n_qc"] + 2
        xb["eligible"] = xb["n_qc"] >= common.PRESPECIFIED["shared"]["block_min_cells"]
        xb["n_extracted"] = xb["block_id"].map(g.size()).astype(np.int64)
        xb["n_in_cap"] = xb["block_id"].map(g["in_cap"].sum()).astype(np.int64)
        extra = [{"block_id": ex.block_id(*u[:4]), "donor_id": u[0], "tissue_in_publication": u[1], "cell_type": u[2],
                  "stratum": u[3], "state": st.state_of(u[2]), "lineage_state": False, "n_candidates": u[4] + 1,
                  "n_qc": u[4], "eligible": False, "n_extracted": 0, "n_in_cap": 0} for u in unextracted]
        xb = pd.concat([xb, pd.DataFrame(extra)], ignore_index=True) if extra else xb
        xb[mg.EXTRACT_BLOCK_COLUMNS].to_parquet(base / "blocks.parquet", index=False)
    return base


def dense(base: Path, layer: str) -> np.ndarray:
    return ex.read_counts("d", layer, path=base / f"counts_{layer}.h5").toarray()


@pytest.fixture(scope="module")
def immune(tmp_path_factory):
    root = tmp_path_factory.mktemp("ex")
    make_extract(root / "immune")
    out = tmp_path_factory.mktemp("out")
    meta = mg.run_dataset("immune", extract_root=root, out=out, nnz_per_chunk=300, ref_pairs=REF_PAIRS)
    return {"root": root, "out": out, "meta": meta, "base": root / "immune"}


def _brute(base: Path):
    cells = ex.read_cells("d", base)
    Y = dense(base, "decontx").astype(float)
    R = dense(base, "raw").astype(float)
    x = ex.log1p_cp10k(sp.csr_matrix(Y), cells["lib_decontx_nondom"].to_numpy(float)).toarray().astype(float)
    s = ex.size_factors(cells["lib_raw_nondom"].to_numpy(float))
    yt = R / s[:, None]
    return cells, Y, R, x, s, yt


# ----------------------------------------------------------------------------
# Block sums
# ----------------------------------------------------------------------------


def test_block_sums_match_brute_force(immune):
    po = mg.paths("immune", immune["out"])
    blocks = pd.read_parquet(po["blocks"])
    cells, Y, R, x, s, yt = _brute(immune["base"])
    for gname, kind in mg.cap_groups().items():
        a = mg.read_block_sums(po["sums"], gname)
        for b in blocks.itertuples():
            m = (cells["block_id"] == b.block_id).to_numpy()
            if kind == "in_cap":
                m &= cells["in_cap"].to_numpy()
            assert a["n_cells"][b.row] == m.sum()
            ll = np.log(cells["lib_decontx_nondom"].to_numpy(float))[m]
            np.testing.assert_allclose(a["sum_loglib"][b.row], ll.sum(), rtol=1e-12)
            np.testing.assert_allclose(a["sumsq_loglib"][b.row], (ll ** 2).sum(), rtol=1e-12)
            np.testing.assert_allclose(a["sum_x_loglib"][b.row], (x[m] * ll[:, None]).sum(0), rtol=1e-10)
            np.testing.assert_array_equal(a["n_nonzero"][b.row], (Y[m] > 0).sum(0))
            np.testing.assert_array_equal(a["n_nonzero_raw"][b.row], (R[m] > 0).sum(0))
            np.testing.assert_allclose(a["sum_counts"][b.row], Y[m].sum(0))
            np.testing.assert_allclose(a["sum_x"][b.row], x[m].sum(0), rtol=1e-10)
            np.testing.assert_allclose(a["sumsq_x"][b.row], (x[m] ** 2).sum(0), rtol=1e-10)
            np.testing.assert_allclose(a["sum_yt"][b.row], yt[m].sum(0), rtol=1e-10)
            np.testing.assert_allclose(a["sumsq_yt"][b.row], (yt[m] ** 2).sum(0), rtol=1e-10)
            np.testing.assert_allclose(a["sum_y_s2"][b.row], (R[m] / s[m, None] ** 2).sum(0), rtol=1e-10)
    with h5py.File(po["sums"], "r") as h:
        assert h.attrs["complete"] and h.attrs["n_blocks"] == len(blocks)
        np.testing.assert_allclose(h.attrs["size_factor_median_raw"], np.median(cells["lib_raw_nondom"]))
        assert h.attrs["n_blocks_over_cap"] == int((blocks["n_extracted"] > blocks["n_in_cap"]).sum()) == 1
        assert "not rank-scale" in h.attrs["x"]
        for g in mg.cap_groups():
            for nm in mg.BLOCK_VECTORS:
                assert h[g][nm].attrs["axes"] == "blocks" and h[g][nm].shape == (len(blocks),)


def test_count_files_are_opened_once(tmp_path, monkeypatch):
    make_extract(tmp_path / "ex" / "immune")
    real, opened = h5py.File, []

    def spy(name, *a, **k):
        opened.append(Path(name).name)
        return real(name, *a, **k)
    monkeypatch.setattr(h5py, "File", spy)
    mg.run_dataset("immune", extract_root=tmp_path / "ex", out=tmp_path / "out", nnz_per_chunk=50)
    assert opened.count("counts_decontx.h5") == 1 and opened.count("counts_raw.h5") == 1


def test_chunking_does_not_change_the_sums(immune, tmp_path):
    mg.run_dataset("immune", extract_root=immune["root"], out=tmp_path, nnz_per_chunk=10**9)
    for g in mg.cap_groups():
        a = mg.read_block_sums(mg.paths("immune", immune["out"])["sums"], g)
        b = mg.read_block_sums(mg.paths("immune", tmp_path)["sums"], g)
        for k in a:
            np.testing.assert_allclose(a[k], b[k], rtol=1e-12)


def test_cap_groups_are_nested(immune):
    po = mg.paths("immune", immune["out"])
    blocks = pd.read_parquet(po["blocks"]).set_index("block_id")
    big = blocks.loc[ex.block_id("D0", "Spleen", "B cell", "3p")]
    assert big["n_qc"] == 520 and big["n_extracted"] == 520 and big["n_in_cap"] == 500
    c500 = mg.read_block_sums(po["sums"], "cap500")
    c1000 = mg.read_block_sums(po["sums"], "cap1000")
    assert c500["n_cells"][big["row"]] == 500 and c1000["n_cells"][big["row"]] == 520
    assert (c1000["n_nonzero"] >= c500["n_nonzero"]).all()
    small = blocks["n_extracted"] <= 500
    np.testing.assert_array_equal(c500["sum_x"][blocks.loc[small, "row"]], c1000["sum_x"][blocks.loc[small, "row"]])


def test_block_index(immune):
    b = pd.read_parquet(mg.paths("immune", immune["out"])["blocks"])
    assert b["row"].tolist() == list(range(len(b))) and b["block_id"].is_unique
    assert len(b) == len(IMMUNE_BLOCKS)
    by = b.set_index("block_id")
    naive = by.loc[ex.block_id("D5", "Blood", NAIVE_CD4, "3p")]
    assert naive["state"] == CD4 and naive["regime_eligible"]          # 3 + 6 donors through the merge
    pl = by.loc[ex.block_id("D0", "Spleen", "plasma cell", "3p")]
    assert not pl["eligible"] and pl["lineage"] == "B_plasma" and not pl["regime_eligible"]
    assert by.loc[ex.block_id("D0", "Blood", "T cell", "3p"), "state"] is None
    assert (b["n_10X_runs"] == 2).all()
    # eligible blocks of a (stratum, state) are contiguous rows
    for _, g in b[b["eligible"] & b["state"].notna()].groupby(["stratum", "state"]):
        assert g["row"].diff().dropna().eq(1).all()


# ----------------------------------------------------------------------------
# Pooled gene tables and the universe
# ----------------------------------------------------------------------------


def _pooled_ref(cells, x, yt, R, s, mask):
    c = cells[mask]
    xb, yb, Rb, sb = x[mask], yt[mask], R[mask], s[mask]
    N = mask.sum()
    ssw_x = sum(((xb[(c["block_id"] == bid).to_numpy()] - xb[(c["block_id"] == bid).to_numpy()].mean(0)) ** 2).sum(0)
                for bid in c["block_id"].unique())
    ssw_y = sum(((yb[(c["block_id"] == bid).to_numpy()] - yb[(c["block_id"] == bid).to_numpy()].mean(0)) ** 2).sum(0)
                for bid in c["block_id"].unique())
    k = c["block_id"].nunique()
    ll = np.log(c["lib_decontx_nondom"].to_numpy(float))
    cp, ssl = np.zeros(xb.shape[1]), 0.0
    for bid in c["block_id"].unique():
        mb = (c["block_id"] == bid).to_numpy()
        lc = ll[mb] - ll[mb].mean()
        cp += ((xb[mb] - xb[mb].mean(0)) * lc[:, None]).sum(0)
        ssl += (lc ** 2).sum()
    corr = (Rb / sb[:, None] ** 2).mean(0)
    vyw = ssw_y / (N - k)
    vy = yb.var(0, ddof=1)
    return {"detection": (Rb * 0 + (x[mask] > 0)).mean(0), "mean_x": xb.mean(0), "var_x": xb.var(0, ddof=1),
            "var_x_within": ssw_x / (N - k), "depth_slope_x": cp / ssl, "R_hat": (vyw - corr) / vyw,
            "R_hat_total": (vy - corr) / vy, "n_cells": N}


def test_state_moments_match_brute_force(immune):
    po = mg.paths("immune", immune["out"])
    sg = pd.read_parquet(po["state_genes"])
    cells, Y, R, x, s, yt = _brute(immune["base"])
    state = st.cell_states(cells["cell_type"])
    for name in ("B cell", CD4):
        mask = ((state == name) & cells["in_cap"] & cells["block_eligible"] & (cells["stratum"] == "3p")).to_numpy()
        ref = _pooled_ref(cells, x, yt, R, s, mask)
        t = sg[(sg["stratum"] == "3p") & (sg["state"] == name)].sort_values("col")
        assert len(t) == len(SYMBOLS) and (t["n_cells"] == ref["n_cells"]).all()
        for k in ("detection", "mean_x", "var_x", "var_x_within", "depth_slope_x", "R_hat", "R_hat_total"):
            np.testing.assert_allclose(t[k].to_numpy(), ref[k], rtol=1e-8, atol=1e-12, err_msg=f"{name} {k}")
        # donors with a block where the gene has >= 5 nonzero cells and >= 5% nonzero
        c = cells[mask]
        nd = np.zeros(len(SYMBOLS), int)
        for d in c["donor_id"].unique():
            ok = np.zeros(len(SYMBOLS), bool)
            for bid in c.loc[c["donor_id"] == d, "block_id"].unique():
                mb = mask & (cells["block_id"] == bid).to_numpy()
                nz = (Y[mb] > 0).sum(0)
                ok |= (nz >= 5) & (nz >= 0.05 * mb.sum())
            nd += ok
        np.testing.assert_array_equal(t["n_donors_detected"].to_numpy(), nd)
        assert (t["n_donors"] == c["donor_id"].nunique()).all()


def test_state_table_has_one_gene_axis(immune):
    po = mg.paths("immune", immune["out"])
    sg = pd.read_parquet(po["state_genes"])
    n_states = sg.groupby(["stratum", "state"]).ngroups
    assert len(sg) == n_states * len(SYMBOLS)
    assert not sg.duplicated(["stratum", "state", "ensembl_id"]).any()
    assert set(sg["state"]) == {"B cell", CD4}                   # states with an eligible block
    assert sg.loc[sg["stratum"] == "5p", "in_U_10pct"].isna().all()


def test_universe(immune):
    po = mg.paths("immune", immune["out"])
    sg = pd.read_parquet(po["state_genes"])
    dg = pd.read_parquet(po["dataset_genes"])
    excl = dg["gene_class"].isin(common.PRESPECIFIED["shared"]["universe_excluded_classes"])
    an = immune["meta"]["analysis_states"]
    assert an == sorted(["B cell", CD4])
    for t in mg.thresholds():
        lab = f"in_U_{mg.tlabel(t)}"
        s3 = sg[sg["stratum"] == "3p"]
        exp = (s3["detection"] >= t) & ~s3["symbol"].isin(dg.loc[excl, "symbol"])
        np.testing.assert_array_equal(s3[lab].to_numpy(bool), exp.to_numpy())
        u = s3[s3["state"].isin(an) & s3[lab].astype(bool)]["ensembl_id"].unique()
        assert set(dg.loc[dg[lab], "ensembl_id"]) == set(u)
        assert not (dg[lab] & excl).any()            # MT, RP, HB genes never in U
    assert dg["in_U"].equals(dg["in_U_10pct"])
    # IG genes are dominant for the size factors but not excluded from the universe
    assert "ig" not in common.PRESPECIFIED["shared"]["universe_excluded_classes"]
    uni = pd.read_csv(po["design"] / "universe.csv")
    union = uni[uni["state"].str.startswith("U (")].iloc[0]
    assert union["n_genes_10pct"] == int(dg["in_U_10pct"].sum())
    assert union["n_tfs_10pct"] == int((dg["in_U_10pct"] & dg["is_tf"]).sum())
    assert union["n_genes_5pct"] >= union["n_genes_10pct"] >= union["n_genes_20pct"]


def test_dataset_moments_pool_analysis_states(immune):
    po = mg.paths("immune", immune["out"])
    dg = pd.read_parquet(po["dataset_genes"]).sort_values("col")
    cells, Y, R, x, s, yt = _brute(immune["base"])
    state = st.cell_states(cells["cell_type"])
    mask = (state.isin(["B cell", CD4]) & cells["in_cap"] & cells["block_eligible"]
            & (cells["stratum"] == "3p")).to_numpy()
    ref = _pooled_ref(cells, x, yt, R, s, mask)
    for k in ("detection", "mean_x", "var_x", "var_x_within", "depth_slope_x", "R_hat", "R_hat_total"):
        np.testing.assert_allclose(dg[k].to_numpy(), ref[k], rtol=1e-8, atol=1e-12, err_msg=k)
    assert (dg["n_cells"] == mask.sum()).all() and (dg["n_donors"] == 9).all()


def test_pooled_moments_degenerate():
    a = {k: np.zeros((1, 3)) for k in mg.SUM_ARRAYS}
    a.update(n_cells=np.array([1]), sum_loglib=np.zeros(1), sumsq_loglib=np.zeros(1))
    m = mg.pooled_moments(a)
    assert m["n_cells"] == 1 and np.isnan(m["R_hat"]).all() and np.isnan(m["depth_slope_x"]).all()
    a = {k: np.ones((2, 3)) for k in mg.SUM_ARRAYS}
    a.update(n_cells=np.array([2, 3]), sum_loglib=np.array([2.0, 3.0]), sumsq_loglib=np.array([2.0, 3.0]))
    assert np.isnan(mg.pooled_moments(a)["depth_slope_x"]).all()          # no within-block variation of l


def test_row_chunks():
    indptr = np.array([0, 5, 5, 12, 30, 31])
    ch = mg._row_chunks(indptr, 10)
    assert ch[0][0] == 0 and ch[-1][1] == 5
    assert all(b > a for a, b in ch) and all(ch[i][1] == ch[i + 1][0] for i in range(len(ch) - 1))
    assert all(indptr[b] - indptr[a] <= 10 or b == a + 1 for a, b in ch)


# ----------------------------------------------------------------------------
# Design tables, report, CLI
# ----------------------------------------------------------------------------


def test_design_rows(immune):
    d = mg.paths("immune", immune["out"])["design"]
    states = pd.read_csv(d / "states.csv").set_index("label")
    assert states.loc["B cell", "fate"] == "kept" and bool(states.loc["B cell", "eligible"])
    assert states.loc[NAIVE_CD4, "fate"] == "merged" and states.loc[NAIVE_CD4, "state"] == CD4
    assert states.loc["T cell", "fate"] == "dropped_generic"
    assert states.loc["plasma cell", "fate"] == "ineligible"
    assert states.loc["B cell", "n_cells_extracted"] == 9 * 60 + 520
    qc = pd.read_csv(d / "qc.csv")
    assert {"extract_meta.selection.steps", "extract_meta.selection.qc_failed", "cells.parquet"} == set(qc["source"])
    q = qc.set_index(["step", "stratum"])["n_cells"]
    assert q[("extracted", "3p")] == q[("marginals: extracted", "3p")]   # the extract's count and the cells agree
    assert q[("source", "other")] == 9 and ("assay_extracted", "other") not in q.index
    assert qc["order"].is_monotonic_increasing
    runs = pd.read_csv(d / "runs.csv")
    assert (runs.groupby("block_id")["n_in_cap"].sum() <= 500).all() and (runs["n_runs"] == 2).all()
    assert (runs["n_qc"] == runs["n_extracted"]).all()              # every block has <= 1000 QC cells
    big = runs[runs["block_id"] == ex.block_id("D0", "Spleen", "B cell", "3p")]
    assert big["n_qc"].sum() == 520 and big["n_in_cap"].sum() == 500 and (big["n_qc_block"] == 520).all()
    lib = pd.read_csv(d / "libraries.csv")
    assert ((lib["dominant_fraction_median"] > 0) & (lib["dominant_fraction_median"] < 1)).all()
    don = pd.read_csv(d / "donors.csv")
    assert set(don["donor"]) == {f"D{j}" for j in range(9)}
    assert don.loc[(don["donor"] == "D0") & (don["stratum"] == "3p"), "n_blocks"].iloc[0] == 3   # B x2, CD4


def test_unextracted_blocks_and_label_counts(tmp_path):
    un = [("D0", "Blood", "mast cell", "3p", 12), ("D1", "Blood", "mast cell", "3p", 30),
          ("D2", "Marrow", "B cell", "3p", 7)]
    make_extract(tmp_path / "ex" / "immune", unextracted=un)
    mg.run_dataset("immune", extract_root=tmp_path / "ex", out=tmp_path / "out")
    d = mg.paths("immune", tmp_path / "out")["design"]
    s = pd.read_csv(d / "states.csv").set_index("label")
    assert s.loc["mast cell", "n_cells"] == 42 and s.loc["mast cell", "fate"] == "ineligible"
    assert s.loc["mast cell", "n_cells_extracted"] == 0
    assert s.loc["B cell", "n_cells"] == 9 * 60 + 520 + 7                 # QC cells of every 3p block of the label
    exc = s.loc[s.index.str.startswith("(excluded states")].iloc[0]
    assert exc["fate"] == "excluded_anucleate" and exc["n_cells"] == 10   # compartment_rule - excluded_states_dropped
    b = pd.read_csv(d / "blocks.csv")
    assert len(b) == len(IMMUNE_BLOCKS) + len(un) and (~b["extracted"]).sum() == len(un)
    assert b.loc[~b["extracted"], "n_10X_runs"].isna().all()


def test_without_extract_block_table(tmp_path):
    make_extract(tmp_path / "ex" / "immune", block_table=False)
    mg.run_dataset("immune", extract_root=tmp_path / "ex", out=tmp_path / "out")
    d = mg.paths("immune", tmp_path / "out")["design"]
    s = pd.read_csv(d / "states.csv").set_index("label")
    assert s.loc["B cell", "n_cells"] == 9 * 60 + 520 and s.loc["B cell", "n_cells_source"].startswith("extracted")
    assert len(pd.read_csv(d / "blocks.csv")) == len(IMMUNE_BLOCKS)


def test_extract_block_table_must_agree(tmp_path):
    base = make_extract(tmp_path / "ex" / "immune")
    xb = pd.read_parquet(base / "blocks.parquet")
    xb.loc[0, "n_in_cap"] += 1
    xb.to_parquet(base / "blocks.parquet", index=False)
    with pytest.raises(ValueError, match="n_in_cap differs"):
        mg.run_dataset("immune", extract_root=tmp_path / "ex", out=tmp_path / "out")
    base = make_extract(tmp_path / "ex2" / "immune", meta_extra={"status": "partial"})
    with pytest.raises(RuntimeError, match="partial"):
        mg.run_dataset("immune", extract_root=tmp_path / "ex2", out=tmp_path / "out")


def test_kidney_without_regime_rule(tmp_path):
    make_extract(tmp_path / "ex" / "kidney", blocks=KIDNEY_BLOCKS, compartment="Epithelium")
    meta = mg.run_dataset("kidney", extract_root=tmp_path / "ex", out=tmp_path / "out")
    assert meta["regime_rule"] is None
    assert meta["analysis_states"] == ["endothelial cell", "kidney epithelial cell"]
    po = mg.paths("kidney", tmp_path / "out")
    b = pd.read_parquet(po["blocks"])
    assert not b["regime_eligible"].any() and b["eligible"].all()
    dg = pd.read_parquet(po["dataset_genes"])
    assert dg["in_U"].any() and (dg["n_donors"] == 1).all()


def test_dedup_and_validation_errors(tmp_path):
    make_extract(tmp_path / "a" / "lung", blocks=KIDNEY_BLOCKS, compartment="Immune")
    with pytest.raises(ValueError, match="dedup_rule"):
        mg.run_dataset("lung", extract_root=tmp_path / "a", out=tmp_path / "o")
    base = make_extract(tmp_path / "b" / "kidney", blocks=KIDNEY_BLOCKS, compartment="Epithelium")
    c = pd.read_parquet(base / "cells.parquet")
    c.loc[0, "lib_raw_nondom"] = 0
    c.to_parquet(base / "cells.parquet", index=False)
    with pytest.raises(ValueError, match="lib_raw_nondom"):
        mg.run_dataset("kidney", extract_root=tmp_path / "b", out=tmp_path / "o")
    base = make_extract(tmp_path / "c" / "kidney", blocks=KIDNEY_BLOCKS, compartment="Epithelium")
    c = pd.read_parquet(base / "cells.parquet")
    c.loc[c["cap_rank"] == 0, "in_cap"] = False
    c.to_parquet(base / "cells.parquet", index=False)
    with pytest.raises(ValueError, match="in_cap"):
        mg.run_dataset("kidney", extract_root=tmp_path / "c", out=tmp_path / "o")


def test_cli_all_writes_only_to_the_given_directories(tmp_path, monkeypatch):
    make_extract(tmp_path / "ex" / "immune")
    make_extract(tmp_path / "ex" / "kidney", blocks=KIDNEY_BLOCKS, compartment="Epithelium", seed=1)
    real = {p: p.stat().st_mtime for p in common.TABLES.glob("design_*.csv")}
    monkeypatch.delenv("SAGMB_RUN_ID", raising=False)
    args = ["--extract-root", str(tmp_path / "ex"), "--out", str(tmp_path / "out"), "--tables-dir",
            str(tmp_path / "tables"), "--reports-dir", str(tmp_path / "rep"), "--pseudotime-dir",
            str(tmp_path / "no_pseudotime"), "--force-busy"]
    assert mg.main(["all", "--allow-missing"] + args) == 0
    for name in mg.DESIGN_TABLES:
        t = pd.read_csv(tmp_path / "tables" / f"design_{name}.csv")
        assert set(t["dataset"]) == {"immune", "kidney"}, name
    assert {p: p.stat().st_mtime for p in common.TABLES.glob("design_*.csv")} == real
    rep = (tmp_path / "rep" / mg.REPORT_NAME).read_text()
    heads = re.findall(r"^## (\d+)\. (.+)$", rep, flags=re.M)
    assert [h for _, h in heads] == ["Cell selection", "Eligible regimes and donors", "Blocks and the cap",
                                     "Gene universe", "Edge-set sizes", "State review", "Lineages (pseudotime)",
                                     "State-map fates", "Library composition", "10X runs and the cap",
                                     "Open decisions at G1"]
    assert [int(n) for n, _ in heads] == list(range(1, 12))
    assert "2 regime-eligible states" in rep and NAIVE_CD4 in rep
    assert "Pseudotime outputs not found" in rep and "no pseudotime gene split found" in rep
    assert mg.table_violations(tmp_path / "tables" / "design_edge_sets.csv") == []
    # 'tables' alone rebuilds the same tables from the stored outputs
    before = {n: (tmp_path / "tables" / f"design_{n}.csv").read_bytes() for n in mg.DESIGN_TABLES}
    assert mg.main(["tables", "--datasets", "immune", "kidney"] + args[2:-1]) == 0
    assert before == {n: (tmp_path / "tables" / f"design_{n}.csv").read_bytes() for n in mg.DESIGN_TABLES}
    assert mg.main(["check", "--datasets", "immune", "kidney", "--out", str(tmp_path / "out")]) == 0
    with pytest.raises(SystemExit):
        mg.main(["lung"] + args)                   # no lung extract


def test_report_numbers_come_from_tables(immune, tmp_path):
    w = mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "x")
    rep = w["report"].read_text()
    uni = pd.read_csv(w["universe"])
    union = uni[uni["state"].str.startswith("U (")].iloc[0]
    assert f"| {union['n_genes_10pct']} |" in rep or f"| {union['n_genes_10pct']:,} |" in rep


def test_machine_guard(monkeypatch, capsys):
    monkeypatch.delenv("SAGMB_RUN_ID", raising=False)
    monkeypatch.setattr(common, "machine_status", lambda: {"ok": False, "load1": 99.0, "max_load": 8.0,
                                                           "free_gb": 1.0, "min_free_gb": 8.0})
    with pytest.raises(SystemExit) as e:
        mg.machine_guard(force=False, wait_min=0)
    assert e.value.code == mg.BUSY_EXIT == 75 and "machine busy" in capsys.readouterr().out
    assert mg.machine_guard(force=True, wait_min=0) == {"skipped": True}
    monkeypatch.setenv("SAGMB_RUN_ID", "r1")
    assert mg.machine_guard(force=False, wait_min=0) == {"skipped": True}


# ----------------------------------------------------------------------------
# Outcome blindness
# ----------------------------------------------------------------------------


def test_outputs_have_no_gene_pair_dimension(immune):
    d = mg.paths("immune", immune["out"])["dir"]
    assert mg.two_gene_violations(d) == []
    G = len(SYMBOLS)
    with h5py.File(d / mg.SUMS_FILE, "r") as h:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                assert obj.ndim <= 2 and list(obj.shape).count(G) <= 1, name
        h.visititems(visit)


def test_checker_flags_two_gene_outputs(tmp_path):
    d = tmp_path / "fake"
    d.mkdir()
    with h5py.File(d / "x.h5", "w") as h:
        h.attrs["n_genes"] = 7
        h.create_dataset("cor", data=np.zeros((7, 7))).attrs["axes"] = "genes,genes"
    pd.DataFrame({"gene_a": ["a"], "gene_b": ["b"], "rho_block": [0.1]}).to_parquet(d / "p.parquet")
    pd.DataFrame({"state": ["s", "s"], "ensembl_id": ["E1", "E1"]}).to_csv(d / "t.csv", index=False)
    v = mg.two_gene_violations(d)
    assert any("undeclared axes" in x for x in v) and any("more than one gene axis" in x for x in v)
    assert any("pair columns" in x for x in v) and any("association-like" in x for x in v)
    assert any("occurs twice" in x for x in v)


FORBIDDEN = [r"corrcoef", r"np\.cov\b", r"spearmanr", r"pearsonr", r"kendalltau", r"\.T\s*@", r"@\s*\w+\.T\b",
             r"\.T\.dot", r"\.dot\(\s*\w+\.T", r"rankdata", r"pdist", r"cdist"]


@pytest.mark.parametrize("module", [mg, st])
def test_source_has_no_pairwise_operation(module):
    src = Path(module.__file__).read_text()
    for pat in FORBIDDEN:
        assert not re.search(pat, src), f"{module.__name__} contains {pat}"


# ----------------------------------------------------------------------------
# Real extracts (smoke; skipped when absent)
# ----------------------------------------------------------------------------


def _real_root() -> Path:
    return Path(os.environ.get("SAGMB_TEST_EXTRACT_ROOT", str(common.OUT_EXT / "extract")))


@pytest.mark.data
@pytest.mark.parametrize("dataset", ["kidney"])
def test_real_extract(dataset, tmp_path):
    root = _real_root()
    if not (root / dataset / "extract_meta.json").exists():
        pytest.skip(f"no {dataset} extract under {root}")
    meta = mg.run_dataset(dataset, extract_root=root, out=tmp_path)
    po = mg.paths(dataset, tmp_path)
    dg = pd.read_parquet(po["dataset_genes"])
    assert meta["n_blocks"] >= 1 and dg["in_U"].sum() > 1000
    assert ((dg["detection"] >= 0) & (dg["detection"] <= 1)).all()
    assert (dg["R_hat"].dropna() <= 1 + 1e-9).all()
    assert mg.two_gene_violations(po["dir"]) == []


def test_decision_rows():
    import importlib

    from sagmb import decisions, decisions_marginals
    rows = decisions_marginals.rows()
    df = pd.DataFrame([{"module": "marginals", **r} for r in rows])[decisions.COLUMNS]
    assert decisions.validate(df) == []
    assert set(df["status"]) == {"module_design"} and "marg_block_gene_detection" in set(df["id"])
    others = set()
    for m in decisions.ROW_MODULES:
        if m != "marginals":
            others |= {r["id"] for r in importlib.import_module(f"sagmb.decisions_{m}").rows()}
    assert not set(df["id"]) & others
    assert str(mg.BLOCK_GENE_DETECTION["min_nonzero"]) in rows[0]["item"]


def test_lineage_cells_without_tissue_rule():
    rows = []
    for ds in ("immune", "immune_subset_20000"):
        for state, tissue, n in (("B cell", "Spleen", 60), ("plasma cell", "Spleen", 50), ("B cell", "Blood", 300),
                                 ("plasma cell", "Blood", 49)):
            rows.append({"dataset": ds, "stratum": "3p", "state": state, "tissue": tissue, "donor": "D1",
                         "n_in_cap": n, "eligible": n >= 50, "block_id": f"D1|{tissue}|{state}|3p"})
    lin = mg._lineage_cells(pd.DataFrame(rows))
    assert set(lin["lineage"]) == {"B_plasma", "mono_macro"}              # no lung rows without a lung dataset
    b = lin[(lin["dataset"] == "immune") & (lin["state"] == "B cell")].iloc[0]
    assert b["root"] and b["n_cells_in_cap"] == 360 and b["n_tissues"] == 2 and b["n_eligible_blocks"] == 2
    p = lin[(lin["dataset"] == "immune_subset_20000") & (lin["state"] == "plasma cell")].iloc[0]
    assert p["n_cells_in_cap"] == 99 and p["n_eligible_blocks"] == 1    # the subset takes the immune lineages
    assert not hasattr(mg, "_lineage_summary")                           # the tissue rule belongs to pseudotime


# ----------------------------------------------------------------------------
# Edge-set sizes (reference x one-gene indicators)
# ----------------------------------------------------------------------------


def _ref_cols(genes: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    col = dict(zip(genes["symbol"], genes["col"]))
    ab = {(col[a], col[b]) for a, b in zip(REF_PAIRS["tf_symbol"], REF_PAIRS["target_symbol"])
          if a in col and b in col and a != b}
    ab = np.array(sorted(ab))
    return ab[:, 0], ab[:, 1]


def test_reference_mapping():
    genes = pd.DataFrame({"col": [0, 1, 2], "symbol": ["A", "B", "ENSG9"], "feature_name": ["A", "B", "CC"]})
    pairs = pd.DataFrame({"tf_symbol": ["A", "A", "A", "Z", "CC"], "target_symbol": ["B", "B", "A", "B", "A"]})
    a, b, stats = mg.map_reference_pairs(pairs, genes)
    assert list(zip(a, b)) == [(0, 1), (2, 0)]                          # repeat, self pair, unmapped dropped
    assert stats["n_symbols"] == 4 and stats["n_symbols_unmapped"] == 1 and stats["n_pairs"] == 4   # unique pairs


def test_edge_sets_match_brute_force(immune):
    po = mg.paths("immune", immune["out"])
    es = pd.read_csv(po["design"] / "edge_sets.csv", keep_default_na=False, na_values=[""])
    dg = pd.read_parquet(po["dataset_genes"]).sort_values("col")
    cells, Y, R, x, s, yt = _brute(immune["base"])
    a, b = _ref_cols(dg)
    tf = dg["is_tf"].to_numpy(bool)
    for t in mg.thresholds():
        inu = dg[f"in_U_{mg.tlabel(t)}"].to_numpy(bool)
        m = tf[a] & inu[a] & inu[b]
        row = es[(es["edge_set"] == "E_ref") & np.isclose(es["universe_threshold"], t)].iloc[0]
        assert row["n_pairs"] == m.sum() and row["n_tfs"] == len(set(a[m]))
    mapped = es[es["edge_set"] == "CollecTRI mapped"].iloc[0]
    assert mapped["n_pairs"] == len(a) and es[es["edge_set"] == "CollecTRI"].iloc[0]["n_symbols_unmapped"] == 1
    inu = dg["in_U_10pct"].to_numpy(bool)
    m = tf[a] & inu[a] & inu[b]
    ea, eb = a[m], b[m]
    excl = dg["gene_class"].isin(common.PRESPECIFIED["shared"]["universe_excluded_classes"]).to_numpy()
    state = st.cell_states(cells["cell_type"])
    n_ok = {J: np.zeros(len(ea), int) for J in mg.J_MIN_CANDIDATES}
    for k in immune["meta"]["analysis_states"]:
        mask = ((state == k) & cells["in_cap"] & cells["block_eligible"] & (cells["stratum"] == "3p")).to_numpy()
        uk = ((Y[mask] > 0).mean(0) >= 0.10) & ~excl
        both_u = uk[ea] & uk[eb]
        donors = {}
        for bid in cells.loc[mask, "block_id"].unique():
            mb = mask & (cells["block_id"] == bid).to_numpy()
            nz = (Y[mb] > 0).sum(0)
            det = (nz >= 5) & (nz >= 0.05 * mb.sum())
            d = bid.split("|")[0]
            donors[d] = donors.get(d, np.zeros(len(ea), bool)) | (det[ea] & det[eb])
        nd = np.sum(list(donors.values()), axis=0) * both_u
        row = es[(es["edge_set"] == "E_ref in U_k") & (es["state"] == k)].iloc[0]
        assert row["n_pairs"] == both_u.sum()
        for J in mg.J_MIN_CANDIDATES:
            ok = both_u & (nd >= J)
            n_ok[J] += ok
            r = es[(es["edge_set"] == "E1 edge-states") & (es["state"] == k) & (es["j_min"] == J)].iloc[0]
            assert r["n_pairs"] == ok.sum(), (k, J)
    for J in mg.J_MIN_CANDIDATES:
        for name, kk in (("E1 any state", 1), ("E1", 2)):
            r = es[(es["edge_set"] == name) & (es["j_min"] == J)].iloc[0]
            assert r["n_pairs"] == (n_ok[J] >= kk).sum(), (name, J)
    assert es.loc[es["edge_set"] == "E1 edge-states", "n_pairs"].max() > 0     # the fixture exercises the rule
    assert mg.table_violations(po["design"] / "edge_sets.csv") == []


def test_e1_reads_only_detection_counts(immune, monkeypatch):
    """Outcome blindness of E1: only per-block, per-gene detection counts enter (no expression moments)."""
    po = mg.paths("immune", immune["out"])
    seen, real = [], mg.read_block_sums

    def spy(path, group=None, rows=None, names=None):
        seen.append(tuple(names or ()))
        return real(path, group, rows, names)
    monkeypatch.setattr(mg, "read_block_sums", spy)
    blocks = pd.read_parquet(po["blocks"])
    genes = pd.read_parquet(po["genes"])
    dg = pd.read_parquet(po["dataset_genes"])
    el = st.regime_eligibility(blocks, "immune")
    es = mg.edge_set_rows(po["sums"], blocks, genes, "immune", el, dg, REF_PAIRS)
    assert seen and all(set(n) == {"n_cells", "n_nonzero"} for n in seen)
    stored = pd.read_csv(po["design"] / "edge_sets.csv")
    assert es["edge_set"].tolist() == stored["edge_set"].tolist()
    assert es["n_pairs"].tolist() == stored["n_pairs"].tolist()


def test_edge_sets_only_e_ref_outside_the_primary_dataset(tmp_path):
    make_extract(tmp_path / "ex" / "kidney", blocks=KIDNEY_BLOCKS, compartment="Epithelium")
    mg.run_dataset("kidney", extract_root=tmp_path / "ex", out=tmp_path / "out")
    es = pd.read_csv(mg.paths("kidney", tmp_path / "out")["design"] / "edge_sets.csv")
    assert set(es["edge_set"]) == {"CollecTRI", "CollecTRI mapped", "E_ref"}


def _write_pseudotime(root: Path, tables: Path, genes: pd.DataFrame, seed: int = 3) -> np.ndarray:
    d = common.ensure_dir(root / "B_plasma")
    det = np.round(np.random.default_rng(seed).uniform(0, 0.3, len(genes)), 4)
    pd.DataFrame({"col": genes["col"], "ensembl_id": genes["ensembl_id"], "symbol": genes["symbol"],
                  "detect_frac": det, "set": "E_forced"}).to_csv(d / "gene_split.csv", index=False)
    pd.DataFrame({"tissue": ["Spleen", "Blood"], "B cell": [400, 30], "plasma cell": [80, 2]}).to_csv(
        d / "tissue_state_counts.csv", index=False)
    pd.DataFrame({"donor": ["D0", "D1"], "n_cells": [300, 30], "n_t1": [100, 5], "n_t2": [100, 10], "n_t3": [100, 15],
                  "meets_rule": [True, False], "coverage_deciles": [10, 4]}).to_csv(d / "donors.csv", index=False)
    common.ensure_dir(tables)
    pd.DataFrame({"lineage": ["B_plasma"], "dataset": ["immune"], "role": ["primary"], "n_cells": [482],
                  "n_O": [4321], "n_O2": [2160], "tissues_kept": ["Spleen"], "donor_rule_pass": [False]}).to_csv(
        tables / "design_lineages.csv", index=False)
    return det


def test_e2_counts_and_lineage_sections(immune, tmp_path):
    dg = pd.read_parquet(mg.paths("immune", immune["out"])["dataset_genes"]).sort_values("col")
    det = _write_pseudotime(tmp_path / "pt", tmp_path / "t", dg)
    w = mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "pt")
    es = pd.read_csv(w["edge_sets"])
    a, b = _ref_cols(dg)
    inu = dg["in_U_10pct"].to_numpy(bool)
    m = dg["is_tf"].to_numpy(bool)[a] & inu[a] & inu[b]
    e2 = es[es["edge_set"] == "E2 lineage detection"]
    assert len(e2) == len(mg.E2_LINEAGE_DETECTION) and set(e2["lineage"]) == {"B_plasma"}
    for thr in mg.E2_LINEAGE_DETECTION:
        r = e2[np.isclose(e2["detection_threshold"], thr)].iloc[0]
        assert r["n_pairs"] == (m & (det[a] >= thr) & (det[b] >= thr)).sum()
    assert (tmp_path / "t" / "design_lineages.csv").exists()               # pseudotime's table is not touched
    rep = w["report"].read_text()
    sec = rep[rep.index("## 7. Lineages"):rep.index("## 8.")]
    assert "| n_O | 4,321 |" in sec and "| Spleen | 400 | 80 |" in sec
    assert "1 of 2 donors have >= 20 cells in each tertile" in sec
    assert "Tissues kept by the lineage tissue rule (pseudotime): B_plasma: Spleen" in rep
    assert "E2 lineage-detection counts (before the R2_t screen)" in rep


# ----------------------------------------------------------------------------
# State review, runs and the cap
# ----------------------------------------------------------------------------

REVIEW_BLOCKS = [("D0", "Blood", CD4, "3p", 300), ("D0", "Blood", NAIVE_CD4, "3p", 300),
                 ("D1", "Spleen", CD4, "3p", 60),
                 ("D0", "Blood", "macrophage", "3p", 60), ("D1", "Lung", "tissue-resident macrophage", "3p", 60),
                 ("D2", "Lung", "alveolar macrophage", "3p", 55), ("D0", "Blood", "naive B cell", "3p", 60),
                 ("D1", "Blood", "B cell", "3p", 60)]


def test_state_review(tmp_path):
    base = make_extract(tmp_path / "ex" / "immune", blocks=REVIEW_BLOCKS)
    c = pd.read_parquet(base / "cells.parquet")
    mac = (c["cell_type"] == "macrophage").to_numpy()
    c.loc[mac & (c["cap_rank"] < 15).to_numpy(), "manually_annotated"] = False
    c["broad_cell_class"] = np.where(c["cell_type"].str.contains("macrophage"), "myeloid", "lymphoid")
    c.loc[(c["cell_type"] == NAIVE_CD4).to_numpy() & (c["cap_rank"] < 30).to_numpy(), "broad_cell_class"] = "t cell"
    c.to_parquet(base / "cells.parquet", index=False)
    mg.run_dataset("immune", extract_root=tmp_path / "ex", out=tmp_path / "out")
    r = pd.read_csv(mg.paths("immune", tmp_path / "out")["design"] / "state_review.csv",
                    keep_default_na=False, na_values=[""]).set_index("state")
    cd4 = r.loc[CD4]
    assert cd4["n_source_labels"] == 2 and cd4["n_qc"] == 660 and cd4["n_cells"] == 660
    assert cd4["source_labels"] == f"{CD4} (360); {NAIVE_CD4} (300)"
    assert (cd4["n_donor_tissue_units"], cd4["n_units_multi_label"], cd4["max_label_blocks_per_unit"],
            cd4["n_units_over_cap"]) == (2, 1, 2, 1)                       # D0 Blood: 300 + 300 in_cap > 500
    assert cd4["largest_tissue"] == "Blood" and np.isclose(cd4["largest_tissue_share"], 600 / 660)
    assert cd4["broad_cell_class_mix"] == "lymphoid=0.95; t cell=0.05" and cd4["n_broad_classes"] == 2
    assert np.isclose(r.loc["macrophage", "manually_annotated_share"], 45 / 60)
    assert r.loc["tissue-resident macrophage", "lexical_parents"] == "macrophage"
    assert r.loc["alveolar macrophage", "lexical_parents"] == "macrophage"
    assert r.loc["naive B cell", "lexical_parents"] == "B cell"
    assert pd.isna(r.loc["B cell", "lexical_parents"]) and pd.isna(r.loc[CD4, "lexical_parents"])
    assert not r["regime_eligible"].any()                                 # < 8 donors everywhere
    w = mg.write_tables(["immune"], tmp_path / "out", tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "x")
    rep = w["report"].read_text()
    sec = rep[rep.index("## 6. State review"):rep.index("## 7.")]
    assert "Kept labels nested by name in another kept label" in sec and "tissue-resident macrophage" in sec
    assert f"{CD4} (360); {NAIVE_CD4} (300)" in sec


def test_runs_qc_counts_and_block_runs(tmp_path):
    blocks = [("TSP2", "Kidney", "kidney epithelial cell", "3p", 1100),
              ("TSP2", "Kidney", "endothelial cell", "3p", 55)]
    base = make_extract(tmp_path / "ex" / "kidney", blocks=blocks, compartment="Epithelium")
    big = ex.block_id("TSP2", "Kidney", "kidney epithelial cell", "3p")
    mg.run_dataset("kidney", extract_root=tmp_path / "ex", out=tmp_path / "o1")
    r = pd.read_csv(mg.paths("kidney", tmp_path / "o1")["design"] / "runs.csv").set_index(["block_id", "run"])
    assert r.loc[big, "n_qc"].isna().all() and r.loc[big, "n_extracted"].sum() == 1000
    assert r.loc[big, "n_in_cap"].sum() == 500 and (r.loc[big, "n_qc_block"] == 1100).all()
    small = r.drop(index=big, level=0)
    assert (small["n_qc"] == small["n_extracted"]).all() and small["n_qc"].sum() == 55
    c = pd.read_parquet(base / "cells.parquet")
    br = c.groupby(["block_id", "10X_run"]).size().rename("n_qc").reset_index()
    br.loc[br["block_id"] == big, "n_qc"] = [560, 540]
    br.to_parquet(base / "block_runs.parquet", index=False)
    meta = mg.run_dataset("kidney", extract_root=tmp_path / "ex", out=tmp_path / "o2")
    assert meta["extract_block_runs"]
    r = pd.read_csv(mg.paths("kidney", tmp_path / "o2")["design"] / "runs.csv").set_index(["block_id", "run"])
    assert r.loc[big, "n_qc"].tolist() == [560, 540]
    w = mg.write_tables(["kidney"], tmp_path / "o2", tmp_path / "t", tmp_path / "rep", pseudotime_dir=tmp_path / "x")
    rep = w["report"].read_text()
    sec = rep[rep.index("## 10. 10X runs"):rep.index("## 11.")]
    assert "| 1,100 | TSP2_run0 | 560 | 0.509 | 500 | 250 | 0.5 |" in sec
    assert "- **Cap (kidney).** 1,155 QC cells in eligible blocks, 1,055 extracted, 555 in the analysis cap" in rep
    br.loc[0, "n_qc"] += 1
    br.to_parquet(base / "block_runs.parquet", index=False)
    with pytest.raises(ValueError, match="do not sum"):
        mg.run_dataset("kidney", extract_root=tmp_path / "ex", out=tmp_path / "o3")


def test_block_counts_must_follow_the_caps(tmp_path):
    base = make_extract(tmp_path / "ex" / "kidney", blocks=KIDNEY_BLOCKS, compartment="Epithelium")
    c = pd.read_parquet(base / "cells.parquet")
    c.loc[c["cell_type"] == "endothelial cell", "block_n_qc"] = 56           # one QC cell not extracted
    c.to_parquet(base / "cells.parquet", index=False)
    xb = pd.read_parquet(base / "blocks.parquet")
    xb.loc[xb["cell_type"] == "endothelial cell", "n_qc"] = 56
    xb.to_parquet(base / "blocks.parquet", index=False)
    with pytest.raises(ValueError, match="caps of n_qc"):
        mg.run_dataset("kidney", extract_root=tmp_path / "ex", out=tmp_path / "o")


def test_report_and_meta_are_machine_neutral(immune, tmp_path):
    w1 = mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "x")
    rep = w1["report"].read_text()
    assert str(tmp_path) not in rep and "/Users/" not in rep and "/private/" not in rep
    assert f"(marginals runs of {immune['meta']['created'][:10]}) from the design tables" in rep
    assert "`.../t`" in rep
    w2 = mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "x")
    assert w2["report"].read_text() == rep
    meta = json.loads(mg.paths("immune", immune["out"])["meta"].read_text())
    assert str(immune["root"]) not in json.dumps(meta) and meta["extract_dir"] == ".../immune"
    assert "path" not in meta["extract_source"]
    assert mg.display_path(common.TABLES) == "data/sagmb/tables"
    assert mg.display_path(common.EXT / "a" / "b.h5ad") == "EXT/a/b.h5ad"
