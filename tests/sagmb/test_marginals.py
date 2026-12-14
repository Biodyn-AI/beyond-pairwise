from __future__ import annotations

import copy
import json
import os
import re
import shutil
from fractions import Fraction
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
# the synthetic Lambert list: the var-index ids (make_extract) of the TFS genes
TF_IDS = frozenset(f"ENSG{SYMBOLS.index(s):011d}" for s in TFS)
_REAL_LAMBERT_TFS = common.lambert_tfs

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


@pytest.fixture(autouse=True, scope="module")
def _synthetic_lambert():
    """The synthetic extracts flag their TFs by var-index ids, so the Lambert list is TF_IDS (module scope, so
    that the module fixtures see it; data tests restore the real list in ``_synthetic_reference``)."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(common, "lambert_tfs", lambda: TF_IDS)
        yield


@pytest.fixture(autouse=True)
def _synthetic_reference(request, monkeypatch):
    """Tests use REF_PAIRS instead of the CollecTRI file (data tests keep the real reference and Lambert list)."""
    if request.node.get_closest_marker("data") is None:
        monkeypatch.setattr(mg, "reference_pairs", lambda: REF_PAIRS.copy())
    else:
        monkeypatch.setattr(common, "lambert_tfs", _REAL_LAMBERT_TFS)


def make_extract(base: Path, blocks=IMMUNE_BLOCKS, seed: int = 0, compartment: str = "Immune",
                 meta_extra: dict | None = None, block_table: bool = True, unextracted=(),
                 identity: bool = True) -> Path:
    """A synthetic extract in the format of sagmb.data.extracted plus the extract's blocks.parquet and selection
    counts (cells scattered over the file rows); the extraction cap is that of the dataset named by ``base``
    (kidney: every QC cell); ``unextracted``: (donor, tissue, label, stratum, n_qc) blocks the extract did not
    keep; ``identity``: write the meta's timestamp-free identity (else only the count files' content hashes)."""
    rng = np.random.default_rng(seed)
    p = len(SYMBOLS)
    rows = []
    cap = mg.extraction_cap(base.name)
    for b, (donor, tissue, ct, stratum, n_qc) in enumerate(blocks):
        n = n_qc if cap is None else min(n_qc, cap)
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
    content = {layer: f"content-{layer}-{seed}-{n}" for layer in ex.LAYERS}
    for layer, M in (("decontx", Y), ("raw", R)):
        ex.write_csr(base / f"counts_{layer}.h5", sp.csr_matrix(M.astype(np.int32)), layer,
                     {"source_sha256": "x", "selection_sha256": "s", "content_sha256": content[layer]})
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
            "layers": {layer: {"complete": True, "content_sha256": c} for layer, c in content.items()},
            "ig_tr_diagnostic": {"n_ig_tr_biotype": 7, "n_not_caught": 3}}
    if identity:
        meta["identity"] = {"selection_sha256": "s", "source_sha256": "synthetic", "counts_content_sha256": content,
                            "cells_content_sha256": common.sha256_file(base / "cells.parquet"),
                            "genes_content_sha256": common.sha256_file(base / "genes.parquet"),
                            "library_rule_sha256": "lib", "sha256": f"identity-{seed}-{n}"}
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
    _check_group_sums(po, blocks, cells, Y, R, x, s, yt, mg.cap_groups("immune"))
    with h5py.File(po["sums"], "r") as h:
        assert h.attrs["complete"] and h.attrs["n_blocks"] == len(blocks)
        assert set(h) == {"cap500", "cap1000"}                         # no 'all' group for a capped dataset
        np.testing.assert_allclose(h.attrs["size_factor_median_raw"], np.median(cells["lib_raw_nondom"]))
        assert h.attrs["n_blocks_over_cap"] == int((blocks["n_extracted"] > blocks["n_in_cap"]).sum()) == 1
        assert h.attrs["n_blocks_over_cap_sensitivity"] == 0
        assert "not rank-scale" in h.attrs["x"]
        for g in mg.cap_groups("immune"):
            for nm in mg.BLOCK_VECTORS:
                assert h[g][nm].attrs["axes"] == "blocks" and h[g][nm].shape == (len(blocks),)


GROUP_RANK = {"in_cap": 500, "cap_sensitivity": 1000, "all": np.inf}     # cells of a group: cap_rank below


def _check_group_sums(po, blocks, cells, Y, R, x, s, yt, groups):
    for gname, kind in groups.items():
        a = mg.read_block_sums(po["sums"], gname)
        for b in blocks.itertuples():
            m = (cells["block_id"] == b.block_id).to_numpy() & (cells["cap_rank"] < GROUP_RANK[kind]).to_numpy()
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


def test_count_files_are_opened_once(tmp_path, monkeypatch):
    make_extract(tmp_path / "ex" / "immune")
    real, opened = h5py.File, []

    def spy(name, *a, **k):
        opened.append(Path(name).name)
        return real(name, *a, **k)
    monkeypatch.setattr(h5py, "File", spy)
    mg.run_dataset("immune", extract_root=tmp_path / "ex", out=tmp_path / "out", nnz_per_chunk=50)
    assert opened.count("counts_decontx.h5") == 1 and opened.count("counts_raw.h5") == 1


def test_a_rerun_replaces_the_meta_of_an_earlier_version(immune, tmp_path):
    """The meta of an earlier run (here with a key that is no longer written) is removed before the outputs are
    rewritten, so the allowlist check sees only the outputs of this run."""
    out = tmp_path / "out"
    shutil.copytree(immune["out"], out)
    po = mg.paths("immune", out)
    old = json.loads(po["meta"].read_text()) | {"extract_meta_sha256": "0" * 64}
    po["meta"].write_text(json.dumps(old))
    assert mg.two_gene_violations(po["dir"], "immune")
    meta = mg.run_dataset("immune", extract_root=immune["root"], out=out, nnz_per_chunk=300, ref_pairs=REF_PAIRS)
    assert "extract_meta_sha256" not in meta and "extract_meta_sha256" not in json.loads(po["meta"].read_text())
    assert mg.two_gene_violations(po["dir"], "immune") == []


def test_chunking_does_not_change_the_sums(immune, tmp_path):
    mg.run_dataset("immune", extract_root=immune["root"], out=tmp_path, nnz_per_chunk=10**9)
    for g in mg.cap_groups("immune"):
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
    assert ((lib["nonlibrary_fraction_median"] > 0) & (lib["nonlibrary_fraction_median"] < 1)).all()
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
        assert set(t["dataset"]) == ({"kidney"} if name == "run_ladder" else {"immune", "kidney"}), name
    assert {p: p.stat().st_mtime for p in common.TABLES.glob("design_*.csv")} == real
    rep = (tmp_path / "rep" / mg.REPORT_NAME).read_text()
    heads = re.findall(r"^## (\d+)\. (.+)$", rep, flags=re.M)
    assert [h for _, h in heads] == ["Cell selection", "Eligible regimes and donors", "Blocks and the cap",
                                     "Gene universe", "Edge-set sizes", "State review", "Lineages (pseudotime)",
                                     "State-map fates", "Library composition", "10X runs and the cap",
                                     "Decisions at G1"]
    assert [int(n) for n, _ in heads] == list(range(1, 12))
    assert "2 regime-eligible states" in rep and NAIVE_CD4 in rep
    assert "Pseudotime outputs not found" in rep and "no pseudotime gene split found" in rep
    assert "STALE" not in rep                                              # missing outputs: reported as missing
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


def _written_before_per_dataset_rule(meta_ex: dict, dataset: str) -> bool:
    """An extract meta written before shared.extract_cells_by_dataset, for a dataset that the rule now extracts
    whole: its PRESPECIFIED record lacks the key, or its selection records a cap (meta fields only)."""
    if mg.extraction_cap(dataset) is not None:
        return False
    keys = ((meta_ex.get("prespecified") or {}).get("keys")) or {}
    sel = meta_ex.get("selection") or {}
    return "shared.extract_cells_by_dataset" not in keys or sel.get("extraction_cap", "absent") is not None


def test_old_kidney_extract_meta_is_recognised():
    old = {"prespecified": {"keys": {"shared.extract_cells": "x"}}, "selection": {"selection_sha256": "s"}}
    new = {"prespecified": {"keys": {"shared.extract_cells_by_dataset": {}}}, "selection": {"extraction_cap": None}}
    assert _written_before_per_dataset_rule(old, "kidney") and not _written_before_per_dataset_rule(new, "kidney")
    assert _written_before_per_dataset_rule({**new, "selection": {"extraction_cap": 1000}}, "kidney")
    assert not _written_before_per_dataset_rule(old, "immune")


def _real_root() -> Path:
    return Path(os.environ.get("SAGMB_TEST_EXTRACT_ROOT", str(common.OUT_EXT / "extract")))


@pytest.mark.data
@pytest.mark.parametrize("dataset", ["kidney"])
def test_real_extract(dataset, tmp_path):
    root = _real_root()
    if not (root / dataset / "extract_meta.json").exists():
        pytest.skip(f"no {dataset} extract under {root}")
    if _written_before_per_dataset_rule(json.loads((root / dataset / "extract_meta.json").read_text()), dataset):
        pytest.skip(f"the {dataset} extract under {root} was written before shared.extract_cells_by_dataset "
                    f"(capped at block_cap_sensitivity); rerun the {dataset} extract")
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
    assert set(df["status"]) == {"module_design", "author_decision", "superseded"}
    assert "marg_block_gene_detection" in set(df["id"])
    others = set()
    for m in decisions.ROW_MODULES:
        if m != "marginals":
            others |= {r["id"] for r in importlib.import_module(f"sagmb.decisions_{m}").rows()}
    assert not set(df["id"]) & others
    assert str(mg.BLOCK_GENE_DETECTION["min_nonzero"]) in rows[0]["item"]
    by = df.set_index("id")
    # G1: each revised row keeps its old text as <id>~s1 (superseded), the new one is dated 2026-10-27
    for i in ("marg_cap_groups", "marg_edge_sets", "marg_design_cells", "marg_extract_consistency",
              "marg_g1_report", "marg_outcome_blind_check", "marg_e2_detection"):
        assert by.at[f"{i}~s1", "status"] == "superseded" and by.at[f"{i}~s1", "date"] == "2026-10-26"
        assert by.at[i, "status"] == "module_design" and by.at[i, "date"] == "2026-10-27"
    for i in ("marg_g1_kidney_ladder", "marg_g1_j_min_12"):          # D4, D12: author decisions after the look
        assert by.at[i, "status"] == "author_decision"
        assert "made on design quantities seen after the full-data run" in by.at[i, "note"]
    assert "after the per-state donor counts were seen" in by.at["marg_g1_j_min_12", "note"]
    assert "(5, 8, 12, 16)" in by.at["marg_edge_sets", "item"] and "(5, 8, 16)" in by.at["marg_edge_sets~s1", "item"]
    for i in ("marg_prespecified_keys", "marg_extract_identity", "marg_g1_summary_text",     # C17, C5/C3, C14
              "marg_pseudotime_stale"):
        assert by.at[i, "status"] == "module_design"
    assert "n_nonzero and n_cells" in by.at["marg_e2_detection", "item"] and "C10" in by.at["marg_e2_detection", "note"]
    assert "cond j_min_rule" in by.at["marg_prespecified_keys", "item"]
    assert "STALE" in by.at["marg_pseudotime_stale", "item"] and "not refused" in by.at["marg_pseudotime_stale", "item"]
    assert "common.stage_code_state" in by.at["marg_extract_identity", "item"]
    text = " ".join(df["item"]) + " ".join(df["note"])
    assert not re.search(r"SAGMB\.\d{4}|PONE-D|\brejected\b|/Users/|/private/|scratchpad", text)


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


def _current_ids(dataset: str = "immune") -> dict:
    """The identity columns of a current design_lineages.csv row: pseudotime's version and PRESPECIFIED hashes, a
    non-canonical extract (so no extract is read)."""
    from sagmb.leadlag import pseudotime
    h = pseudotime.prespecified_hashes()
    return {"version": pseudotime.VERSION, "prespecified_leadlag_sha256": h["leadlag"],
            "prespecified_shared_sha256": h["shared"], "extract_dataset": dataset, "extract_canonical": False}


def _gene_split(genes: pd.DataFrame, n_nonzero, n_cells: int) -> pd.DataFrame:
    """pseudotime's gene_split.csv columns that marginals reads, with the rounded detect_frac."""
    return pd.DataFrame({"col": genes["col"], "ensembl_id": genes["ensembl_id"], "symbol": genes["symbol"],
                         "n_nonzero": n_nonzero, "n_cells": n_cells, "detect_frac": np.asarray(n_nonzero) / n_cells,
                         "set": "E_forced"})


def _write_pseudotime(root: Path, tables: Path, genes: pd.DataFrame, seed: int = 3, n_cells: int = 482,
                      ids: dict | None = None) -> np.ndarray:
    """A pseudotime output of lineage B_plasma (gene split written as pseudotime writes it, float_format %.6g) and
    a current design_lineages.csv row (``ids`` replaces its identity columns); returns n_nonzero."""
    d = common.ensure_dir(root / "B_plasma")
    nz = np.random.default_rng(seed).integers(0, int(0.3 * n_cells), len(genes))
    _gene_split(genes, nz, n_cells).to_csv(d / "gene_split.csv", index=False, float_format="%.6g")
    pd.DataFrame({"tissue": ["Spleen", "Blood"], "B cell": [400, 30], "plasma cell": [80, 2]}).to_csv(
        d / "tissue_state_counts.csv", index=False)
    pd.DataFrame({"donor": ["D0", "D1"], "n_cells": [300, 30], "n_t1": [100, 5], "n_t2": [100, 10], "n_t3": [100, 15],
                  "meets_rule": [True, False], "coverage_deciles": [10, 4]}).to_csv(d / "donors.csv", index=False)
    common.ensure_dir(tables)
    row = {"lineage": "B_plasma", "dataset": "immune", "role": "primary", "n_cells": n_cells, "n_O": 4321,
           "n_O2": 2160, "tissues_kept": "Spleen", "donor_rule_pass": False}
    pd.DataFrame([row | (_current_ids() if ids is None else ids)]).to_csv(tables / "design_lineages.csv", index=False)
    return nz


def _at_least(n_nonzero, n_cells: int, thr) -> np.ndarray:
    f = Fraction(str(thr))
    return np.asarray(n_nonzero, dtype=np.int64) * f.denominator >= f.numerator * n_cells


def test_e2_counts_and_lineage_sections(immune, tmp_path):
    dg = pd.read_parquet(mg.paths("immune", immune["out"])["dataset_genes"]).sort_values("col")
    nz = _write_pseudotime(tmp_path / "pt", tmp_path / "t", dg)
    w = mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "pt")
    es = pd.read_csv(w["edge_sets"])
    a, b = _ref_cols(dg)
    inu = dg["in_U_10pct"].to_numpy(bool)
    m = dg["is_tf"].to_numpy(bool)[a] & inu[a] & inu[b]
    e2 = es[es["edge_set"] == "E2 lineage detection"]
    assert len(e2) == len(mg.E2_LINEAGE_DETECTION) and set(e2["lineage"]) == {"B_plasma"}
    for thr in mg.E2_LINEAGE_DETECTION:
        r = e2[np.isclose(e2["detection_threshold"], thr)].iloc[0]
        det = _at_least(nz, 482, thr)
        assert r["n_pairs"] == (m & det[a] & det[b]).sum() > 0
    assert (tmp_path / "t" / "design_lineages.csv").exists()               # pseudotime's table is not touched
    rep = w["report"].read_text()
    sec = rep[rep.index("## 7. Lineages"):rep.index("## 8.")]
    assert "| n_O | 4,321 |" in sec and "| Spleen | 400 | 80 |" in sec
    assert "1 of 2 donors have >= 20 cells in each tertile" in sec
    assert "Tissues kept by the lineage tissue rule (pseudotime): B_plasma: Spleen" in rep
    assert "E2 lineage-detection counts (before the R2_t screen)" in rep
    assert "STALE" not in rep and json.loads(w["report_run"].read_text())["pseudotime_stale"] == {}


def test_e2_detection_uses_the_integer_counts(immune, tmp_path):
    """C10: a gene with n_nonzero / n_cells just below 0.10 is not detected at 0.10, although the rounded
    detect_frac of gene_split.csv (float_format %.6g, as pseudotime writes it) reads 0.1."""
    n = 2_000_001
    gs = pd.DataFrame({"ensembl_id": ["A", "B", "C", "D"], "n_nonzero": [200_000, 200_001, 1, 0],
                       "n_cells": [n, n, 10, 10]})
    assert f"{200_000 / n:.6g}" == "0.1" and 200_000 / n < 0.1
    det = mg.lineage_detected(gs, pd.Series(["A", "B", "C", "D", "E"]), 0.10)
    assert det.tolist() == [False, True, True, False, False]             # C: exactly 1/10; E: no row
    dg = pd.read_parquet(mg.paths("immune", immune["out"])["dataset_genes"]).sort_values("col")
    _write_pseudotime(tmp_path / "pt", tmp_path / "t", dg)
    _gene_split(dg, 200_000, n).to_csv(tmp_path / "pt" / "B_plasma" / "gene_split.csv", index=False,
                                       float_format="%.6g")
    assert (pd.read_csv(tmp_path / "pt" / "B_plasma" / "gene_split.csv")["detect_frac"] == 0.1).all()
    w = mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "pt")
    es = pd.read_csv(w["edge_sets"])
    e2 = es[es["edge_set"] == "E2 lineage detection"].set_index("detection_threshold")["n_pairs"]
    a, b = _ref_cols(dg)
    inu = dg["in_U_10pct"].to_numpy(bool)
    m = dg["is_tf"].to_numpy(bool)[a] & inu[a] & inu[b]
    assert e2[0.10] == 0 and e2[0.05] == m.sum() > 0


def test_gene_split_without_integer_columns_gives_no_e2_rows(immune, tmp_path, capsys):
    dg = pd.read_parquet(mg.paths("immune", immune["out"])["dataset_genes"]).sort_values("col")
    _write_pseudotime(tmp_path / "pt", tmp_path / "t", dg)
    f = tmp_path / "pt" / "B_plasma" / "gene_split.csv"
    pd.read_csv(f).drop(columns=["n_nonzero", "n_cells"]).to_csv(f, index=False)       # an earlier version
    w = mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "pt")
    assert not (pd.read_csv(w["edge_sets"])["edge_set"] == "E2 lineage detection").any()
    rep = w["report"].read_text()
    assert ("E2 lineage-detection counts not computed for B_plasma (gene_split.csv without the integer columns "
            "n_nonzero, n_cells): an earlier pseudotime version") in rep and "no pseudotime gene split found" not in rep
    assert json.loads(w["report_run"].read_text())["pseudotime_gene_split_unusable"] == {
        "B_plasma": "gene_split.csv without the integer columns n_nonzero, n_cells"}
    assert "WARNING: no E2 counts for B_plasma" in capsys.readouterr().out


@pytest.mark.parametrize("change,fields", [
    ({"version": "2"}, ["version"]),
    ({"prespecified_leadlag_sha256": "0" * 64}, ["prespecified_leadlag_sha256"]),
    ({"version": "2", "prespecified_shared_sha256": ""}, ["version", "prespecified_shared_sha256"]),
])
def test_stale_pseudotime_outputs_are_marked_not_refused(immune, tmp_path, capsys, change, fields):
    """A design_lineages.csv row of another pseudotime version or other PRESPECIFIED hashes is marked: a STALE line
    at the top of section 7 and in section 11, its E2 rows flagged in section 5 (no added column), a printed
    warning and the run record; the tables are still written."""
    dg = pd.read_parquet(mg.paths("immune", immune["out"])["dataset_genes"]).sort_values("col")
    _write_pseudotime(tmp_path / "pt", tmp_path / "t", dg, ids=_current_ids() | change)
    w = mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "pt")
    rep = w["report"].read_text()
    named = f"B_plasma ({', '.join(fields)})"
    sec7 = rep[rep.index("## 7. Lineages"):rep.index("## 8.")]
    assert sec7.split("\n\n")[1].startswith(f"**STALE**: the stored pseudotime outputs of {named} differ from")
    sec11 = rep[rep.index("## 11. Decisions at G1"):]
    assert f"- **STALE pseudotime outputs.** {named}: not current (section 7)" in sec11
    sec5 = rep[rep.index("## 5. Edge-set sizes"):rep.index("## 6.")]
    assert "| B_plasma (STALE) | 0.1 |" in sec5 and "**STALE** E2 rows (B_plasma): from the gene split" in sec5
    es = pd.read_csv(w["edge_sets"])
    assert list(es.columns) == mg.EDGE_COLUMNS and set(es["lineage"].dropna()) == {"B_plasma"}
    assert mg.column_violations(w["edge_sets"], mg.allowed_outputs()["tables"]["design/edge_sets.csv"]) == []
    assert mg.table_violations(w["edge_sets"]) == []
    assert json.loads(w["report_run"].read_text())["pseudotime_stale"] == {"B_plasma": fields}
    assert f"WARNING: stale pseudotime outputs (marked in the G1 summary; rerun the pseudotime stage, then " \
           f"'tables'): {named}" in capsys.readouterr().out


def test_e2_rows_of_a_lineage_without_a_table_row_are_marked_unchecked(immune, tmp_path):
    dg = pd.read_parquet(mg.paths("immune", immune["out"])["dataset_genes"]).sort_values("col")
    _write_pseudotime(tmp_path / "pt", tmp_path / "t", dg)
    lt = pd.read_csv(tmp_path / "t" / "design_lineages.csv")
    lt.assign(lineage="mono_macro").to_csv(tmp_path / "t" / "design_lineages.csv", index=False)
    w = mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "pt")
    rep = w["report"].read_text()
    sec5 = rep[rep.index("## 5. Edge-set sizes"):rep.index("## 6.")]
    assert "| B_plasma (not checked) | 0.1 |" in sec5 and "E2 rows not checked (B_plasma)" in sec5
    run = json.loads(w["report_run"].read_text())
    assert run["pseudotime_gene_split_unchecked"] == ["B_plasma"] and run["pseudotime_stale"] == {}
    assert "STALE" not in rep


def test_pseudotime_staleness_compares_the_canonical_extract(monkeypatch):
    """Rows of the canonical extract are compared with its current pseudotime identity when it is present (read
    through _lineage_extract_identity, patched here: no extract is read); other rows only by version and hashes."""
    from sagmb.leadlag import pseudotime
    ident = {k: f"{k}-1" for k in pseudotime.EXTRACT_ID_KEYS}
    seen = []
    monkeypatch.setattr(mg, "_lineage_extract_identity", lambda ds: seen.append(ds) or ident)
    row = _current_ids() | {"extract_canonical": True} | {f"extract_{k}": v for k, v in ident.items()}
    lt = pd.DataFrame([row | {"lineage": "B_plasma"}, row | {"lineage": "mono_macro"},
                       row | {"lineage": "AT2_AT1", "extract_cells_content_sha256": "other"}])
    assert mg.pseudotime_stale(lt) == {"AT2_AT1": ["extract_cells_content_sha256"]}
    assert seen == ["immune", "lung"]                                    # once per dataset
    monkeypatch.setattr(mg, "_lineage_extract_identity", lambda ds: None)  # extract absent: not compared
    assert mg.pseudotime_stale(lt) == {}
    lt["extract_canonical"] = False                                       # a smoke-run row: not compared
    monkeypatch.setattr(mg, "_lineage_extract_identity", lambda ds: pytest.fail("extract read"))
    assert mg.pseudotime_stale(lt) == {}
    old = lt.drop(columns=["version", "prespecified_shared_sha256"]).assign(lineage=["B_plasma", "x", "AT2_AT1"])
    assert mg.pseudotime_stale(old) == {"B_plasma": ["version", "prespecified_shared_sha256"],
                                        "x": ["lineage", "version", "prespecified_shared_sha256"],
                                        "AT2_AT1": ["version", "prespecified_shared_sha256"]}
    assert mg.pseudotime_stale(None) == {} and mg.pseudotime_stale(lt.iloc[0:0]) == {}


def test_pseudotime_staleness_reads_the_canonical_extract(tmp_path, monkeypatch, capsys):
    """The unpatched _lineage_extract_identity on an extract at the canonical OUT_EXT/extract/<dataset>, through
    read_pseudotime (the design_lineages.csv of a tables run): a row with the extract's current pseudotime identity
    is current, a changed library makes it stale by extract_cells_content_sha256, an extract that cannot be read
    marks every extract field (with a warning) and an absent extract is not compared."""
    from sagmb.leadlag import pseudotime
    monkeypatch.setattr(common, "OUT_EXT", tmp_path)
    base = make_extract(tmp_path / "extract" / "immune", meta_extra={"dataset": "immune"})
    ident = pseudotime.extract_identity("immune")
    assert ident["canonical"] and all(ident[k] for k in pseudotime.EXTRACT_ID_KEYS)
    assert mg._lineage_extract_identity("immune") == ident
    row = _current_ids() | {"extract_canonical": True}                    # the columns pseudotime's row holds
    row |= {f"extract_{k}": ident[k] for k in pseudotime.EXTRACT_ID_KEYS}
    assert set(row) <= set(pseudotime.DESIGN_COLUMNS) and set(mg._lineage_id_columns()) <= set(row)
    tables = common.ensure_dir(tmp_path / "t")
    pd.DataFrame([row | {"lineage": "B_plasma"}]).to_csv(tables / "design_lineages.csv", index=False)

    def stale() -> dict:
        return mg.read_pseudotime(tmp_path / "pt", tables_dir=tables)["stale"]

    assert stale() == {}
    cells = pd.read_parquet(base / "cells.parquet")
    cells.loc[0, "lib_decontx_nondom"] += 1
    cells.to_parquet(base / "cells.parquet", index=False)
    assert stale() == {"B_plasma": ["extract_cells_content_sha256"]}
    every = {"B_plasma": [f"extract_{k}" for k in pseudotime.EXTRACT_ID_KEYS]}
    meta = (base / "extract_meta.json").read_text()
    capsys.readouterr()
    (base / "cells.parquet").write_bytes(b"not a parquet file")          # pyarrow's error is a ValueError
    assert mg._lineage_extract_identity("immune") == {} and stale() == every
    (base / "extract_meta.json").write_text(meta[:-5])                    # a truncated meta
    assert mg._lineage_extract_identity("immune") == {} and stale() == every
    assert "WARNING: the immune extract identity cannot be read" in capsys.readouterr().out
    (base / "extract_meta.json").unlink()                                 # absent (a release copy): not compared
    assert mg._lineage_extract_identity("immune") is None and stale() == {}


def test_g1_pseudotime_quantities_are_rendered(immune, tmp_path):
    """Section 7 shows the gate-G1 columns of design_lineages.csv by topic (A5 root, ordering libraries, placebos,
    half-samples) and each lineage's flags; section 11 repeats the flags; every topic column is one pseudotime
    writes."""
    from sagmb.leadlag import pseudotime
    topic = [c for _, cols in mg.PSEUDOTIME_G1_TABLES for c in cols]
    assert set(topic) <= set(pseudotime.DESIGN_COLUMNS) and len(topic) == len(set(topic))
    dg = pd.read_parquet(mg.paths("immune", immune["out"])["dataset_genes"]).sort_values("col")
    _write_pseudotime(tmp_path / "pt", tmp_path / "t", dg)
    base = {"dataset": "immune", "role": "primary", "n_cells": 482, "n_O": 4321, "tissues_kept": "Spleen",
            "root_state": "B cell", "terminal_state": "plasma cell", "n_root_state": 400, "n_root_extreme": 40,
            "root_dc1_auc": 0.97, "root_auc_flag": False, "n_components": 1, "components_flag": False,
            "n_nonfinite": 0, "gap": 0.05, "gap_flag": False, "plasmode_dc1_auc": 0.9, "plasmode_auc_flag": False,
            "n_lib_O_excluded": 0, "n_lib_O2_excluded": 0, "lib_O_median": 812.5, "lib_nonE_spearman": 0.951,
            "shared_lib_spearman": 0.934, "proj_placebo_abs_spearman_median": 0.212, "n_two_group": 20,
            "two_group_spearman_median": 0.671, "b4_full_spearman_min": 1.0, "b4_full_max_rel_error": 2.5e-07,
            "donor_half_proj_placebo_spearman_median": 0.993, "n_donors_rule": 11, "donor_rule_pass": True,
            "fallback": "", "donor_halves_design": 200, "donor_halves_done": 200, "donor_halves_state_flagged": 0,
            "donor_halves_auc_flagged": 0, "donor_halves_components_flagged": 0, "n_O_outside_library": 7,
            "n_O2_outside_library": 3} | _current_ids()
    flagged = base | {"lineage": "AT2_AT1", "dataset": "lung", "root_dc1_auc": 0.71, "root_auc_flag": True,
                      "gap": 0.298, "gap_flag": True, "n_lib_O2_excluded": 3, "n_donors_rule": 2,
                      "donor_rule_pass": False, "fallback": "cell halves (M7c)", "donor_halves_design": 6,
                      "donor_halves_done": 6, "donor_halves_state_flagged": 2, "donor_halves_auc_flagged": 4,
                      "cell_halves_done": 200, "cell_halves_auc_flagged": 7}
    pd.DataFrame([base | {"lineage": "B_plasma"}, flagged]).to_csv(tmp_path / "t" / "design_lineages.csv",
                                                                     index=False)
    w = mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "pt")
    rep = w["report"].read_text()
    sec7 = rep[rep.index("## 7. Lineages"):rep.index("## 8.")]
    for title, _ in mg.PSEUDOTIME_G1_TABLES:
        assert title + ":" in sec7
    assert "| field | B_plasma | AT2_AT1 |" in sec7
    assert "| root_dc1_auc | 0.97 | 0.71 |" in sec7 and "| root_auc_flag | no | yes |" in sec7
    assert "| two_group_spearman_median | 0.671 | 0.671 |" in sec7 and "| b4_full_max_rel_error | 2.5e-07 |" in sec7
    assert "| lib_nonE_spearman | 0.951 |" in sec7 and "| shared_lib_spearman | 0.934 |" in sec7
    assert "| n_O_outside_library | 7 | 7 |" in sec7 and "| n_O2_outside_library | 3 | 3 |" in sec7
    assert "currency is not checked" not in sec7
    assert "- **B_plasma**: nothing flagged." in sec7
    assert ("- **AT2_AT1**: full-data DC1 AUC 0.71 flagged by leadlag.dpt.root (an orientation caveat); gap 0.298 "
            "flagged by leadlag.gap_flag; 3 cells with lib_O2 <= 0 excluded from the plasmode ordering; donor rule "
            "not met (2 donors meet it; fallback: cell halves (M7c)); 4 of 6 donor halves AUC-flagged; 2 of 6 donor halves "
            "with a state below leadlag.half_state_min (whole design); 7 of 200 cell halves AUC-flagged.") in sec7
    assert sec7.index("Gate-G1 quantities") < sec7.index("Every column of") and "| n_O | 4,321 |" in sec7
    sec11 = rep[rep.index("## 11. Decisions at G1"):]
    assert "Flags of the stored pseudotime run (section 7): B_plasma: none; AT2_AT1: full-data DC1 AUC 0.71" in sec11
    # a table with few of the G1 columns (an earlier pseudotime version) shows only the topics it has
    _write_pseudotime(tmp_path / "pt", tmp_path / "t", dg)
    rep = mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r2",
                          pseudotime_dir=tmp_path / "pt")["report"].read_text()
    sec7 = rep[rep.index("## 7. Lineages"):rep.index("## 8.")]
    assert [t for t, _ in mg.PSEUDOTIME_G1_TABLES if t + ":" in sec7] == [mg.PSEUDOTIME_G1_TABLES[3][0]]
    assert "- **B_plasma**: donor rule not met." in sec7 and "| n_O | 4,321 |" in sec7
    # without any G1 column only the generic section is written
    lt = pd.read_csv(tmp_path / "t" / "design_lineages.csv").drop(columns="donor_rule_pass")
    lt.to_csv(tmp_path / "t" / "design_lineages.csv", index=False)
    rep = mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r3",
                          pseudotime_dir=tmp_path / "pt")["report"].read_text()
    assert "Flags of the pseudotime stage" not in rep and "Pseudotime (A5 root" not in rep and "| n_O | 4,321 |" in rep
    # lineage files without a row of the lineage table are shown, marked as not checked for currency
    (tmp_path / "t" / "design_lineages.csv").unlink()
    rep = mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r4",
                          pseudotime_dir=tmp_path / "pt")["report"].read_text()
    sec7 = rep[rep.index("## 7. Lineages"):rep.index("## 8.")]
    assert "Lineage files of B_plasma are shown without a row in" in sec7 and "currency is not checked" in sec7
    assert sec7.index("currency is not checked") < sec7.index("**B_plasma**: cells per tissue and state")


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
    """A capped dataset (lung): per-run QC counts of a block above block_cap_sensitivity come from block_runs."""
    blocks = [("TSP2", "Lung", "type II pneumocyte", "3p", 1100), ("TSP2", "Lung", "endothelial cell", "3p", 55)]
    base = make_extract(tmp_path / "ex" / "lung", blocks=blocks, compartment="Epithelium")
    big = ex.block_id("TSP2", "Lung", "type II pneumocyte", "3p")
    mg.run_dataset("lung", extract_root=tmp_path / "ex", out=tmp_path / "o1")
    r = pd.read_csv(mg.paths("lung", tmp_path / "o1")["design"] / "runs.csv").set_index(["block_id", "run"])
    assert r.loc[big, "n_qc"].isna().all() and r.loc[big, "n_extracted"].sum() == 1000
    assert r.loc[big, "n_in_cap"].sum() == 500 and (r.loc[big, "n_qc_block"] == 1100).all()
    small = r.drop(index=big, level=0)
    assert (small["n_qc"] == small["n_extracted"]).all() and small["n_qc"].sum() == 55
    assert len(pd.read_csv(mg.paths("lung", tmp_path / "o1")["design"] / "run_ladder.csv")) == 0
    c = pd.read_parquet(base / "cells.parquet")
    br = c.groupby(["block_id", "10X_run"]).size().rename("n_qc").reset_index()
    br.loc[br["block_id"] == big, "n_qc"] = [560, 540]
    br.to_parquet(base / "block_runs.parquet", index=False)
    meta = mg.run_dataset("lung", extract_root=tmp_path / "ex", out=tmp_path / "o2")
    assert meta["extract_block_runs"]
    r = pd.read_csv(mg.paths("lung", tmp_path / "o2")["design"] / "runs.csv").set_index(["block_id", "run"])
    assert r.loc[big, "n_qc"].tolist() == [560, 540]
    w = mg.write_tables(["lung"], tmp_path / "o2", tmp_path / "t", tmp_path / "rep", pseudotime_dir=tmp_path / "x")
    rep = w["report"].read_text()
    sec = rep[rep.index("## 10. 10X runs"):rep.index("## 11.")]
    assert "| 1,100 | TSP2_run0 | 560 | 0.509 | 500 | 250 | 0.5 |" in sec and "Run-split ladder" not in sec
    br.loc[0, "n_qc"] += 1
    br.to_parquet(base / "block_runs.parquet", index=False)
    with pytest.raises(ValueError, match="do not sum"):
        mg.run_dataset("lung", extract_root=tmp_path / "ex", out=tmp_path / "o3")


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
    assert "Generated by `python -m sagmb.data.marginals tables` from the design tables in `.../t`" in rep
    # C4: no run-specific bytes in the summary; the run is recorded next to it
    created = immune["meta"]["created"]
    assert created not in rep and "marginals runs of" not in rep         # (PRESPECIFIED texts may carry dates)
    assert not immune["meta"]["git_head"] or immune["meta"]["git_head"] not in rep
    assert not re.search(r"\b20\d\d-\d\d-\d\dT\d\d:", rep)
    run = json.loads(w1["report_run"].read_text())
    assert w1["report_run"].name == mg.REPORT_RUN_NAME and run["report_sha256"] == common.sha256_file(w1["report"])
    assert set(run["git_state"]) == {"git_head", "dirty", "dirty_sha256"} and run["created"]
    assert run["datasets"]["immune"]["created"] == created and str(tmp_path) not in json.dumps(run)
    assert run["prespecified_used_sha256"] == mg.prespecified_used(mg.TABLES_KEYS)["hash"]
    w2 = mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "x")
    assert w2["report"].read_text() == rep
    meta = json.loads(mg.paths("immune", immune["out"])["meta"].read_text())
    assert str(immune["root"]) not in json.dumps(meta) and meta["extract_dir"] == ".../immune"
    assert "path" not in meta["extract_source"]
    assert mg.display_path(common.TABLES) == "data/sagmb/tables"
    assert mg.display_path(common.EXT / "a" / "b.h5ad") == "EXT/a/b.h5ad"


# ----------------------------------------------------------------------------
# Gate G1: the uncapped kidney extract and its run-split ladder (D4)
# ----------------------------------------------------------------------------

KIDNEY_WHOLE = [("TSP2", "Kidney", "kidney epithelial cell", "3p", 2500),
                ("TSP2", "Kidney", "endothelial cell", "3p", 55)]
EPI = ex.block_id("TSP2", "Kidney", "kidney epithelial cell", "3p")


@pytest.fixture(scope="module")
def kidney_whole(tmp_path_factory):
    root = tmp_path_factory.mktemp("kx")
    base = make_extract(root / "kidney", blocks=KIDNEY_WHOLE, compartment="Epithelium", seed=5)
    c = pd.read_parquet(base / "cells.parquet")
    c["10X_run"] = np.where(c["cap_rank"] % 4 == 0, "TSP2_r1", "TSP2_r0")      # unequal runs (1:3)
    c.to_parquet(base / "cells.parquet", index=False)
    out = tmp_path_factory.mktemp("kout")
    # This module fixture runs before the function-scoped synthetic reference patch.
    meta = mg.run_dataset("kidney", extract_root=root, out=out, ref_pairs=REF_PAIRS)
    return {"root": root, "out": out, "meta": meta, "base": base}


def test_kidney_is_extracted_whole_with_nested_groups(kidney_whole):
    assert mg.extraction_cap("kidney") is None and mg.extraction_cap("immune") == 1000
    assert mg.extraction_cap("immune_subset_20000") == 1000 and mg.extraction_cap("lung") == 1000
    po = mg.paths("kidney", kidney_whole["out"])
    blocks = pd.read_parquet(po["blocks"])
    by = blocks.set_index("block_id")
    assert by.at[EPI, "n_extracted"] == 2500 and by.at[EPI, "n_in_cap"] == 500
    cells, Y, R, x, s, yt = _brute(kidney_whole["base"])
    assert cells["cap_rank"].max() == 2499
    groups = mg.cap_groups("kidney")
    assert groups == {"cap500": "in_cap", "cap1000": "cap_sensitivity", "all": "all"}
    _check_group_sums(po, blocks, cells, Y, R, x, s, yt, groups)
    a = {g: mg.read_block_sums(po["sums"], g)["n_cells"] for g in groups}
    assert a["cap500"][by.at[EPI, "row"]] == 500 and a["cap1000"][by.at[EPI, "row"]] == 1000
    assert a["all"][by.at[EPI, "row"]] == 2500
    with h5py.File(po["sums"], "r") as h:
        assert h.attrs["n_blocks_over_cap"] == 1 and h.attrs["n_blocks_over_cap_sensitivity"] == 1
    # U_k and the gene tables stay on the in_cap cells
    dg = pd.read_parquet(po["dataset_genes"]).sort_values("col")
    m = cells["in_cap"].to_numpy() & cells["block_eligible"].to_numpy()
    np.testing.assert_allclose(dg["detection"].to_numpy(), (Y[m] > 0).mean(0))
    assert dg["n_cells"].iloc[0] == 555
    assert kidney_whole["meta"]["extraction_cap"] is None and mg.two_gene_violations(po["dir"]) == []


def test_kidney_run_ladder(kidney_whole, tmp_path):
    d = mg.paths("kidney", kidney_whole["out"])["design"]
    runs = pd.read_csv(d / "runs.csv").set_index(["block_id", "run"])
    assert (runs["n_qc"] == runs["n_extracted"]).all()                    # every QC cell extracted: exact
    assert runs.loc[(EPI, "TSP2_r1"), "n_qc"] == 625 and runs.loc[(EPI, "TSP2_r0"), "n_qc"] == 1875
    lad = pd.read_csv(d / "run_ladder.csv")
    assert list(lad.columns) == mg.LADDER_COLUMNS
    e = lad[lad["block_id"] == EPI].set_index(["rung", "run"])["n_cells"]
    want = {"in_cap": (375, 125), "cap_rank_lt_1000": (750, 250), "run_first_1000": (1000, 625), "all": (1875, 625)}
    for rung, (r0, r1) in want.items():
        assert (e[(rung, "TSP2_r0")], e[(rung, "TSP2_r1")]) == (r0, r1), rung
    assert [r for r, _ in mg.ladder_rungs()] == list(want)
    one = lad[(lad["block_id"] == EPI) & (lad["rung"] == "run_first_1000")]
    assert (one["n_cells_block"] == 1625).all() and np.isclose(one["share_of_block"].sum(), 1.0)
    nested = lad.pivot_table(index=["block_id", "run"], columns="rung_order", values="n_cells")
    assert (nested.diff(axis=1).dropna(axis=1) >= 0).all().all()          # each rung contains the one before
    w = mg.write_tables(["kidney"], kidney_whole["out"], tmp_path / "t", tmp_path / "r",
                        pseudotime_dir=tmp_path / "x")
    rep = w["report"].read_text()
    sec = rep[rep.index("## 10. 10X runs"):rep.index("## 11.")]
    assert "Run-split ladder (kidney; shared.extract_cells_by_dataset)" in sec
    assert "| run_first_1000 | the first 1000 cells of each 10X run in cap_rank order | TSP2_r0 | 1,000 |" in sec
    assert ("- **Cap (kidney).** 2,555 QC cells in eligible blocks, all extracted (shared.extract_cells_by_dataset), "
            "555 in the analysis cap; run-split ladder: in_cap 555, cap_rank_lt_1000 1,055, run_first_1000 1,680, "
            "all 2,555 (sections 3 and 10).") in rep
    assert "kidney: every QC cell of the eligible blocks is extracted (shared.extract_cells_by_dataset)" in rep
    assert "| kidney | 3p | 2 | 2 | 2 | 0 | 1,277.5 |" in rep            # median of two blocks, one decimal
    assert pd.read_csv(w["run_ladder"])["dataset"].unique().tolist() == ["kidney"]


def test_capped_dataset_refuses_ranks_beyond_the_cap(tmp_path):
    blocks = [("TSP2", "Lung", "type II pneumocyte", "3p", 1100)]
    base = make_extract(tmp_path / "ex" / "lung", blocks=blocks, compartment="Epithelium")
    c = pd.read_parquet(base / "cells.parquet")
    c.loc[c["cap_rank"] == 700, "cap_rank"] = 1050
    c.to_parquet(base / "cells.parquet", index=False)
    with pytest.raises(ValueError, match="cap_rank >= block_cap_sensitivity"):
        mg.run_dataset("lung", extract_root=tmp_path / "ex", out=tmp_path / "o")
    c.loc[c["cap_rank"] == 1050, "cap_rank"] = 699                       # a repeated rank
    c.to_parquet(base / "cells.parquet", index=False)
    with pytest.raises(ValueError, match="occurs twice"):
        mg.run_dataset("lung", extract_root=tmp_path / "ex", out=tmp_path / "o")
    base = make_extract(tmp_path / "ex2" / "kidney", blocks=KIDNEY_BLOCKS, compartment="Epithelium")
    c = pd.read_parquet(base / "cells.parquet")
    sel = (c["cap_rank"] == 3).to_numpy()
    c.loc[sel, "cap_rank"], c.loc[sel, "in_cap"] = 500, False             # beyond block_n_qc (120)
    c.to_parquet(base / "cells.parquet", index=False)
    with pytest.raises(ValueError, match="outside 0..block_n_qc"):
        mg.run_dataset("kidney", extract_root=tmp_path / "ex2", out=tmp_path / "o")


def test_unrecognised_per_dataset_extraction_rule_raises(monkeypatch):
    sh = copy.deepcopy(common.PRESPECIFIED["shared"])
    sh["extract_cells_by_dataset"] = {"kidney": "a cap of 2000 per run"}
    monkeypatch.setitem(common.PRESPECIFIED, "shared", sh)
    with pytest.raises(ValueError, match="not a rule marginals implements"):
        mg.extraction_cap("kidney")
    assert mg.extraction_cap("immune") == 1000


# ----------------------------------------------------------------------------
# Gate G1: PRESPECIFIED keys, staleness and the extract identity (C17, C5, C3)
# ----------------------------------------------------------------------------


def _patched(monkeypatch, section: str, key: str, value) -> None:
    sec = copy.deepcopy(common.PRESPECIFIED[section])
    sec[key] = value
    monkeypatch.setitem(common.PRESPECIFIED, section, sec)


def test_meta_records_exactly_the_keys_read(immune):
    meta = immune["meta"]
    assert set(meta["prespecified_used"]) == {f"{s}.{k}" for s, ks in mg.DATASET_KEYS.items() for k in ks}
    for k in ("block_gene_detection", "library_genes", "log_transform", "size_factor_excluded_genes",
              "extract_cells_by_dataset", "extract_cells"):
        assert f"shared.{k}" in meta["prespecified_used"], k
    assert "leadlag.lineages" in meta["prespecified_used"] and mg.DATASET_KEYS["cond"] == ("j_min_rule",)
    assert meta["prespecified_used"]["cond.j_min_rule"] == common.PRESPECIFIED["cond"]["j_min_rule"]
    assert meta["prespecified_used_sha256"] == mg.prespecified_used()["hash"] and meta["version"] == mg.VERSION
    assert not set(mg.TABLES_KEYS["shared"]) & set(mg.DATASET_KEYS["shared"])
    for sec, ks in {**mg.DATASET_KEYS}.items():
        assert all(k in common.PRESPECIFIED[sec] for k in ks)
    for sec, ks in mg.TABLES_KEYS.items():
        assert all(k in common.PRESPECIFIED[sec] for k in ks)


@pytest.mark.parametrize("section,key,value,stale", [
    ("cond", "unit_statistic", "another statistic", False),          # a cond key no S1 stage reads
    ("cond", "j_min_rule", "another rule", True),                    # the J_min candidates of the E1 counts
    ("leadlag", "donor_rule", {"min_donors": 9}, False),             # read only by 'tables'
    ("shared", "state_definition", "another text", False),          # read only by 'tables'
    ("shared", "threads_per_process", 1, False),                     # read, cannot change an output
    ("shared", "block_gene_detection", {"min_nonzero": 6, "min_fraction": 0.05}, True),
    ("shared", "library_genes", "another library", True),
    ("shared", "extract_cells_by_dataset", {}, True),
    ("shared", "reference_primary", "another reference", True),        # the rule of the edge-set reference
    ("shared", "tf_list", "another TF list", True),
    ("leadlag", "lineages", {}, True),
])
def test_staleness_follows_exactly_the_keys_read(immune, monkeypatch, tmp_path, section, key, value, stale):
    meta = immune["meta"]
    assert mg.stale_reasons(meta, "immune") == []
    _patched(monkeypatch, section, key, value)
    r = mg.stale_reasons(meta, "immune")
    assert bool(r) == stale, r
    if stale:
        assert "PRESPECIFIED keys read by the dataset run changed" in r[0]
        with pytest.raises(RuntimeError, match="refusing to write the design tables"):
            mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "x")
        assert not (tmp_path / "t").exists()
    elif section != "leadlag":
        mg.write_tables(["immune"], immune["out"], tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "x")


def test_staleness_of_version_and_extract_identity(tmp_path):
    make_extract(tmp_path / "ex" / "immune")
    meta = mg.run_dataset("immune", extract_root=tmp_path / "ex", out=tmp_path / "out")
    base = tmp_path / "ex" / "immune"
    assert "extract_meta_sha256" not in meta                          # C5: no hash of the run-specific meta
    assert meta["extract_identity"]["sha256"] == "identity-0-1765" and not meta["extract_canonical"]
    assert set(meta["git_state"]) == {"git_head", "dirty", "dirty_sha256"}           # C3
    assert mg.stale_reasons(meta, "immune", base, check_extract=True) == []
    assert mg.stale_reasons(dict(meta, version="1"), "immune")[0].startswith("module version")
    # a rewritten extract_meta.json with new timings but the same identity stays current
    m = json.loads((base / "extract_meta.json").read_text())
    (base / "extract_meta.json").write_text(json.dumps({**m, "timing_s": {"total": 1.0}, "created": "x"}))
    assert mg.stale_reasons(meta, "immune", base, check_extract=True) == []
    m["identity"] = dict(m["identity"], cells_content_sha256="other", sha256="other")
    (base / "extract_meta.json").write_text(json.dumps(m))
    r = mg.stale_reasons(meta, "immune", base, check_extract=True)
    assert r == ["the extract changed since the run (identity differs)"]
    assert mg.stale_reasons(meta, "immune", tmp_path / "absent", check_extract=True) == []   # no extract: skipped
    assert mg.stale_reasons(meta, "immune", base) == []                                     # not asked
    with pytest.raises(RuntimeError, match="identity differs"):
        mg.write_tables(["immune"], tmp_path / "out", tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "x",
                        extract_root=tmp_path / "ex")
    mg.write_tables(["immune"], tmp_path / "out", tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "x")
    (mg.paths("immune", tmp_path / "out")["meta"]).unlink()
    with pytest.raises(RuntimeError, match="no marginals_meta.json"):
        mg.write_tables(["immune"], tmp_path / "out", tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "x")


def test_extract_identity_fallback_and_count_check(tmp_path):
    base = make_extract(tmp_path / "ex" / "immune", identity=False)
    ident = mg.extract_identity("immune", base)
    assert ident == {"selection_sha256": "s", "fallback": True,
                     "counts_content_sha256": {"decontx": "content-decontx-0-1765", "raw": "content-raw-0-1765"}}
    m = json.loads((base / "extract_meta.json").read_text())
    del m["layers"]
    (base / "extract_meta.json").write_text(json.dumps(m))
    assert mg.extract_identity("immune", base) == ident                  # from the count files' attributes
    base = make_extract(tmp_path / "ex2" / "immune")
    m = json.loads((base / "extract_meta.json").read_text())
    m["identity"]["counts_content_sha256"]["raw"] = "another"
    (base / "extract_meta.json").write_text(json.dumps(m))
    with pytest.raises(RuntimeError, match="differs from the extract identity"):
        mg.run_dataset("immune", extract_root=tmp_path / "ex2", out=tmp_path / "o")


def test_j_min_candidates_follow_the_cond_rule():
    """D12: the module reads the candidates from cond.j_min_rule at import (a key of DATASET_KEYS, since the E1
    counts of a dataset run use them), and stops when the text no longer parses."""
    txt = common.PRESPECIFIED["cond"]["j_min_rule"]
    first = int(re.match(r"J_min = (\d+) if", txt).group(1))
    rest = [int(x) for x in re.findall(r"otherwise (\d+)", txt)]
    assert (first, *rest) == mg.J_MIN_CANDIDATES == mg._j_min_candidates(txt) == (5, 8, 12, 16)
    assert "j_min_rule" in mg.DATASET_KEYS["cond"] and "j_min_rule" not in mg.TABLES_KEYS.get("cond", ())
    assert mg._j_min_candidates("J_min = 5 if a; otherwise 8 if J = 8 passes; otherwise 16; b") == (5, 8, 16)
    for bad in ("J_min = 5 if a; otherwise 8 if J = 9 passes; otherwise 16;",       # J and J_min disagree
                "J_min = 8 if a; otherwise 5 if J = 5 passes; otherwise 16;",       # not increasing
                "J_min is chosen at F2", txt.replace("otherwise 16;", "otherwise sixteen;")):
        with pytest.raises(RuntimeError, match="cond.j_min_rule"):
            mg._j_min_candidates(bad)
    src = Path(mg.__file__).read_text()
    assert src.count('PRESPECIFIED["cond"]') == 1                       # read once, at import


# ----------------------------------------------------------------------------
# Gate G1: the allowlist of the outcome-blindness check (C9)
# ----------------------------------------------------------------------------


def test_allowlist_catches_a_two_gene_statistic_under_a_one_gene_name(immune, tmp_path):
    d = tmp_path / "copy"
    shutil.copytree(mg.paths("immune", immune["out"])["dir"], d)
    assert mg.two_gene_violations(d) == []
    sg = pd.read_parquet(d / "state_genes.parquet")
    sg.assign(mean_x_partner=0.0).to_parquet(d / "state_genes.parquet")
    assert mg.two_gene_violations(d) == ["state_genes.parquet: columns not on the allowlist ['mean_x_partner']"]
    sg.to_parquet(d / "state_genes.parquet")
    pd.DataFrame({"state": ["s"], "ensembl_id": ["E1"], "n_cells": [3]}).to_csv(d / "design" / "extra.csv",
                                                                               index=False)
    assert mg.two_gene_violations(d) == ["design/extra.csv: not an output on the allowlist"]
    (d / "design" / "extra.csv").unlink()
    (d / "._blocks.parquet").write_bytes(b"\x00\x05\x16\x07")          # AppleDouble metadata: skipped
    assert mg.two_gene_violations(d) == []
    with h5py.File(d / mg.SUMS_FILE, "a") as h:
        h["cap500"].create_dataset("sum_x_other", data=np.zeros((2, 3))).attrs["axes"] = "blocks,genes"
        h.create_group("cap2000")
    v = mg.two_gene_violations(d)
    assert any("cap500/sum_x_other: array not on the allowlist" in x for x in v)
    assert any("cap2000: group not on the allowlist" in x for x in v)


def test_combined_tables_are_checked_against_the_allowlist(immune, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(mg.paths("immune", immune["out"])["dir"], out / "immune")
    p = out / "immune" / "design" / "donors.csv"
    pd.read_csv(p).assign(n_both_detected=1).to_csv(p, index=False)
    with pytest.raises(RuntimeError, match="columns not on the allowlist"):
        mg.write_tables(["immune"], out, tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "x")
    assert set(mg.allowed_outputs()["tables"]) >= {f"design/{n}.csv" for n in mg.DESIGN_TABLES}


# ----------------------------------------------------------------------------
# Gate G1: summary texts (C14, D3, D13, D14) and the pseudotime section
# ----------------------------------------------------------------------------


G1_BLOCKS = IMMUNE_BLOCKS + [("D0", "Blood", "monocyte", "3p", 60), ("D1", "Blood", "monocyte", "3p", 60)]
COVERAGE = {"rule": "pool the extracted blocks within donor x tissue x broad_cell_class x stratum",
            "block_min_cells": 50,
            "3p": {"broad_blocks_eligible": 12, "qc_cells_in_eligible_broad_blocks": 1500, "of_which_extracted": 1400,
                   "of_which_in_extraction_set_beyond_cap": 20, "of_which_not_in_extraction_set": 30,
                   "broad_blocks_with_cells_left_out": 2, "blocks_left_out": 3}}
GENES_DIAG = {"index_differs_from_ensembl_id_column": [
    {"index": "ENSG00000000004", "ensembl_id": "ENSG99", "feature_name": "STAT1", "feature_type": "protein_coding"},
    {"index": "ENSG00000000010", "ensembl_id": "ENSG98", "feature_name": "GENE3", "feature_type": "protein_coding"}]}


def test_g1_summary_texts(tmp_path, monkeypatch):
    # STAT1 is a TF only by its ensembl_id-column id ENSG99; GENE3's ids differ but it is no TF
    monkeypatch.setattr(common, "lambert_tfs", lambda: (TF_IDS - {"ENSG00000000004"}) | {"ENSG99"})
    base = make_extract(tmp_path / "ex" / "immune", blocks=G1_BLOCKS,
                        meta_extra={"genes": GENES_DIAG, "design_for_g1": {"broad_class_coverage": COVERAGE}},
                        unextracted=[("D2", "Lung", "tissue-resident macrophage", "3p", 20)])
    c = pd.read_parquet(base / "cells.parquet")
    c["broad_cell_class"] = np.where(c["cell_type"] == "monocyte", "myeloid", "lymphoid")
    c.to_parquet(base / "cells.parquet", index=False)
    meta = mg.run_dataset("immune", extract_root=tmp_path / "ex", out=tmp_path / "out")
    assert meta["tf_by_alternative_id"] == [{"symbol": "STAT1", "index": "ENSG00000000004", "ensembl_id": "ENSG99",
                                             "listed": True}]
    assert meta["broad_class"]["coverage"] == COVERAGE
    pool = meta["broad_class"]["pooling"]["3p"]
    # 3p: 9 multi-label Blood blocks, D0 Spleen (B cell 500 in_cap + the 20-cell plasma lineage block) and the
    # 2 monocyte blocks; the plasma-only Spleen blocks of D1-D3 (20 QC cells) are below block_min_cells
    assert pool["n_broad_blocks"] == 12 and pool["n_multi_label"] == 10
    assert pool["n_over_block_cap"] == 1 and pool["max_in_cap"] == 520
    dg = pd.read_parquet(mg.paths("immune", tmp_path / "out")["dataset_genes"]).sort_values("col")
    _write_pseudotime(tmp_path / "pt", tmp_path / "t", dg)
    lt = pd.read_csv(tmp_path / "t" / "design_lineages.csv")
    lt.assign(new_metric=[0.25], new_text=["a; b"]).to_csv(tmp_path / "t" / "design_lineages.csv", index=False)
    w = mg.write_tables(["immune"], tmp_path / "out", tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "pt")
    rep = w["report"].read_text()
    # section 2: 'an eligible 3p block with a state'
    assert "donors have an eligible 3p block with a state." in rep and "have any eligible 3p block" not in rep
    # section 4: the TF by its alternative id
    assert ("immune: STAT1 (ENSG00000000004) is a TF of the Lambert list only by its ensembl_id-column id "
            "ENSG99.") in rep and "GENE3 (" not in rep and "SPI1 (" not in rep
    # section 5: which states reach each J_min (9 donors each)
    sec5 = rep[rep.index("## 5. Edge-set sizes"):rep.index("## 6.")]
    assert "J_min candidates [5, 8, 12, 16]" in sec5
    assert "- J_min = 8: all 2 analysis states." in sec5 and "- J_min = 12: 0 of 2 analysis states." in sec5
    assert "| E1 | 12 |" in sec5
    # section 6: no Cell Ontology example
    assert "regulatory T cell" not in rep and "misses the nestings that the names do not show" in rep
    # section 3: broad-class sentence from the extract coverage and the pooled blocks
    assert ("Broad-class sensitivity (immune, 3p): 30 of the 1,500 QC cells (2.00%) of eligible broad-class blocks "
            "(donor x tissue x broad_cell_class with >= 50 QC cells; 12 blocks) are absent") in rep
    assert (f"of the {pool['n_broad_blocks']} pooled blocks (in_cap cells of every extracted label block, lineage "
            "blocks below 50 cells included; pooled blocks whose label blocks hold >= 50 QC cells)") in rep
    assert f"by a total-variation distance of median {pool['tv_median']:.3f}" in rep
    assert "not capped at" in rep and "neither capped" not in rep
    # section 11: the state map of default (a), the generic labels by definition, the 5' stratum
    sec11 = rep[rep.index("## 11. Decisions at G1"):]
    assert "Merges made: only naive thymus-derived CD4-positive" in sec11
    assert "tissue-resident macrophage (immune: ineligible, 20 QC cells)" in sec11
    assert "colon macrophage (not in the data); microglial cell (not in the data)" in sec11
    assert ("monocyte (immune: 120 QC cells, 2 donors with an eligible 3p block (would not pass the regime rule "
            "'at least 8 donors with an eligible block of the state' as a state))") in sec11
    assert "mononuclear phagocyte (not in the data)" in sec11
    assert ("- **5' stratum (immune).** 10x 5' v2 (separate stratum, never pooled); Smart-seq excluded: descriptive "
            "only, restricted to the 3'-regime-eligible states. 1 donors have 5' QC cells; at most 1 donors have an "
            "eligible 5' block of one of these states (B cell), so no regime is eligible in 5' alone") in sec11
    assert "Open decisions" not in rep and "confirm the primary" not in rep
    # section 7 shows the pseudotime table with any added column
    sec7 = rep[rep.index("## 7. Lineages"):rep.index("## 8.")]
    assert "| new_metric | 0.25 |" in sec7 and "| new_text | a; b |" in sec7 and "| n_O | 4,321 |" in sec7
    # section 9: the library of shared.library_genes
    sec9 = rep[rep.index("## 9. Library"):rep.index("## 10.")]
    assert "shared.library_genes" in sec9 and "nonlibrary_fraction_median" in sec9 and "dominant_fraction" not in rep


def test_broad_class_pooling_distance():
    cells = pd.DataFrame({"block_id": ["A"] * 500 + ["B"] * 100, "donor_id": "D", "tissue_in_publication": "T",
                          "broad_cell_class": "c", "cell_type": ["a"] * 500 + ["b"] * 100, "stratum": "3p",
                          "in_cap": True, "block_eligible": True})
    blocks = pd.DataFrame({"block_id": ["A", "B"], "n_qc": [600, 100]})
    r = mg.broad_class_pooling(cells, blocks)["3p"]
    assert r["n_broad_blocks"] == 1 and r["n_multi_label"] == 1 and r["n_over_block_cap"] == 1
    assert r["max_in_cap"] == 600 and np.isclose(r["tv_median"], 600 / 700 - 500 / 600)


def test_broad_class_pooling_includes_lineage_blocks_below_the_minimum():
    # broad block D/T: label a (eligible, 60 QC cells) and the plasma lineage block b (20 QC cells, extracted);
    # broad block E/T: only a 30-cell lineage block (below block_min_cells together: not a pooled block)
    cells = pd.DataFrame({"block_id": ["A"] * 60 + ["B"] * 20 + ["C"] * 30,
                          "donor_id": ["D"] * 80 + ["E"] * 30, "tissue_in_publication": "T",
                          "broad_cell_class": "c", "cell_type": ["a"] * 60 + ["b"] * 20 + ["b"] * 30,
                          "stratum": "3p", "in_cap": True, "block_eligible": [True] * 60 + [False] * 50})
    blocks = pd.DataFrame({"block_id": ["A", "B", "C"], "n_qc": [60, 20, 30]})
    r = mg.broad_class_pooling(cells, blocks)["3p"]
    assert r["n_broad_blocks"] == 1 and r["n_multi_label"] == 1 and r["max_in_cap"] == 80
    assert np.isclose(r["tv_median"], 0.0)                       # uncapped blocks: in-cap mix = QC mix
    only_small = cells[cells["block_id"] == "C"]
    assert mg.broad_class_pooling(only_small, blocks) == {}


def _bl(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["dataset", "stratum", "state", "donor", "n_qc", "eligible", "regime_eligible"])


def test_five_prime_counts_only_3p_eligible_states():
    # 'T cell' is not regime-eligible in 3p but has the most 5' donors; it must not set the count
    rows = [("immune", "3p", "B cell", f"D{j}", 60, True, True) for j in range(8)]
    rows += [("immune", "5p", "B cell", "D0", 60, True, True)]
    rows += [("immune", "5p", "T cell", f"D{j}", 60, True, False) for j in range(9)]
    line = mg._five_prime_lines(_bl(rows), ["immune"])[0]
    assert "at most 1 donors have an eligible 5' block of one of these states (B cell)" in line
    assert "so no regime is eligible in 5' alone" in line and "T cell" not in line
    line = mg._five_prime_lines(_bl([r for r in rows if r[2] == "T cell"]), ["immune"])[0]
    assert "at most 0 donors" in line and "(none)" in line


def test_tf_by_alternative_id_is_tested_over_every_gene():
    genes = pd.DataFrame({"ensembl_id": ["E1", "E2", "E3", "E4"], "symbol": ["A", "B", "C", "D"],
                          "is_tf": [True, True, True, False]})
    listed = {"genes": {"n_index_differs_from_ensembl_id_column": 30,
                        "index_differs_from_ensembl_id_column": [{"index": "E2", "ensembl_id": "X2"},
                                                                 {"index": "E1", "ensembl_id": "X1"},
                                                                 {"index": "E4", "ensembl_id": "X4"}]}}
    # E1: TF by its var index (also differs: not reported); E2: TF only by X2; E3: TF only by an id the
    # (truncated) list does not show; E4: no TF
    r = mg.tf_by_alternative_id(genes, listed, frozenset({"E1", "X2", "X3"}))
    assert r == [{"symbol": "B", "index": "E2", "ensembl_id": "X2", "listed": True},
                 {"symbol": "C", "index": "E3", "ensembl_id": "", "listed": False}]
    with pytest.raises(ValueError, match="neither its var index"):
        mg.tf_by_alternative_id(genes, listed, frozenset({"E1", "X3"}))
    with pytest.raises(ValueError, match="is_tf is false"):
        mg.tf_by_alternative_id(genes, listed, frozenset({"E1", "X2", "E4"}))


def test_allowlist_covers_attributes_meta_keys_and_the_dataset_groups(immune, tmp_path):
    d = tmp_path / "copy"
    shutil.copytree(mg.paths("immune", immune["out"])["dir"], d)
    assert mg.two_gene_violations(d) == [] and mg.two_gene_violations(d, "immune") == []
    assert "all" not in mg.allowed_outputs("immune")["h5"][mg.SUMS_FILE]
    assert "all" in mg.allowed_outputs("kidney")["h5"][mg.SUMS_FILE]
    with h5py.File(d / mg.SUMS_FILE, "a") as h:
        h.attrs["rho_pairs"] = np.zeros(3)                                   # unlisted, not a scalar
        h["cap500"].attrs["partner"] = "x"
        h["cap500/sum_x"].attrs["pairs"] = 1
        g = h.create_group("all")                                           # 'all' in a capped dataset
        g.attrs["cells"] = "all"
    v = mg.two_gene_violations(d)
    assert f"{mg.SUMS_FILE}: attribute 'rho_pairs' not on the allowlist" in v
    assert f"{mg.SUMS_FILE}: attribute 'rho_pairs' is not a scalar" in v
    assert f"{mg.SUMS_FILE}:cap500: attribute 'partner' not on the allowlist" in v
    assert f"{mg.SUMS_FILE}:cap500/sum_x: attribute 'pairs' not on the allowlist" in v
    assert f"{mg.SUMS_FILE}:all: group not on the allowlist" in v
    assert any("dataset attribute 'immune' != 'kidney'" in x for x in mg.two_gene_violations(d, "kidney"))
    shutil.rmtree(d)
    shutil.copytree(mg.paths("immune", immune["out"])["dir"], d)
    meta = json.loads((d / mg.META_FILE).read_text())
    assert set(meta) == set(mg.META_KEYS)
    (d / mg.META_FILE).write_text(json.dumps({**meta, "codetection_by_pair": [0.1]}))
    assert mg.two_gene_violations(d) == [f"{mg.META_FILE}: keys not on the allowlist ['codetection_by_pair']"]


def test_combined_tables_with_a_violation_write_nothing(immune, tmp_path):
    out, td = tmp_path / "out", tmp_path / "t"
    shutil.copytree(mg.paths("immune", immune["out"])["dir"], out / "immune")
    w = mg.write_tables(["immune"], out, td, tmp_path / "r", pseudotime_dir=tmp_path / "x")
    before = {p.name: p.read_bytes() for p in td.iterdir()}
    p = out / "immune" / "design" / "donors.csv"
    pd.read_csv(p).assign(n_both_detected=1).to_csv(p, index=False)
    q = out / "immune" / "design" / "blocks.csv"
    pd.read_csv(q).assign(n_qc=lambda x: x["n_qc"] + 1).to_csv(q, index=False)   # a change that would be written
    with pytest.raises(RuntimeError, match="columns not on the allowlist"):
        mg.write_tables(["immune"], out, td, tmp_path / "r", pseudotime_dir=tmp_path / "x")
    assert {p.name: p.read_bytes() for p in td.iterdir()} == before          # no table replaced, no staging left
    assert w["donors"].name == "design_donors.csv"
    with pytest.raises(RuntimeError, match="columns not on the allowlist"):
        mg.write_tables(["immune"], out, tmp_path / "t2", tmp_path / "r2", pseudotime_dir=tmp_path / "x")
    assert not (tmp_path / "t2" / "design_donors.csv").exists() and not list((tmp_path / "t2").iterdir())


def test_git_state_is_taken_before_anything_is_written(immune, tmp_path, monkeypatch):
    td = tmp_path / "t"
    seen = []
    monkeypatch.setattr(common, "stage_code_state", dict)      # outside a driver run it reads git_state too
    monkeypatch.setattr(common, "git_state", lambda: seen.append(td.exists() and any(td.iterdir())) or
                        {"git_head": "h", "dirty": False, "dirty_sha256": ""})
    w = mg.write_tables(["immune"], immune["out"], td, tmp_path / "r", pseudotime_dir=tmp_path / "x")
    assert seen == [False] and json.loads(w["report_run"].read_text())["git_state"]["git_head"] == "h"
    seen.clear()
    make_extract(tmp_path / "ex" / "immune")
    out = tmp_path / "out"
    monkeypatch.setattr(common, "git_state", lambda: seen.append(out.exists()) or
                        {"git_head": "h2", "dirty": True, "dirty_sha256": "d"})
    meta = mg.run_dataset("immune", extract_root=tmp_path / "ex", out=out)
    assert seen == [False] and meta["git_state"]["git_head"] == "h2"


def test_code_state_is_recorded_but_never_compared(immune, tmp_path, monkeypatch):
    """marginals_meta.json and the tables run record hold common.stage_code_state() (inside a reproduce_all run
    the driver's code state), taken before anything is written; it enters no staleness key and no byte of the
    G1 summary."""
    states = iter([{"git_head": "h", "dirty_code": False, "code_sha256": "", "run_id": "run-id-dataset"}])
    out, seen = tmp_path / "out", []
    monkeypatch.setattr(common, "stage_code_state", lambda: seen.append(out.exists()) or next(states))
    make_extract(tmp_path / "ex" / "immune")
    meta = mg.run_dataset("immune", extract_root=tmp_path / "ex", out=out)
    assert seen == [False] and meta["code_state"]["run_id"] == "run-id-dataset" and "code_state" in mg.META_KEYS
    assert mg.two_gene_violations(mg.paths("immune", out)["dir"], "immune") == []
    assert mg.stale_reasons(dict(meta, code_state={"git_head": "other"}), "immune") == []
    run_state = {"git_head": "h3", "dirty_code": False, "code_sha256": "", "run_id": ""}
    reps = []
    for rs in (run_state, dict(run_state, dirty_code=True, code_sha256="code-sha-tables", run_id="run-id-tables")):
        monkeypatch.setattr(common, "stage_code_state", lambda rs=rs: rs)
        w = mg.write_tables(["immune"], out, tmp_path / "t", tmp_path / "r", pseudotime_dir=tmp_path / "x")
        run = json.loads(w["report_run"].read_text())
        assert run["code_state"] == rs and run["datasets"]["immune"]["code_state"]["run_id"] == "run-id-dataset"
        reps.append(w["report"].read_bytes())
    assert reps[0] == reps[1] and b"run-id" not in reps[1] and b"code-sha" not in reps[1]
