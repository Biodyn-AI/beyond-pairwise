"""Tests of the streaming extraction (``sagmb.data.extract``) on synthetic h5ad files (``h5ad_fixture``).

The expected selection, counts and libraries are recomputed here from the dense fixture matrices, independently of
the streaming code.  Tests marked ``data`` read the real kidney file (obs and indptr only) and skip without it.
"""
from __future__ import annotations

import inspect
import json
import os
import re
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest

import h5ad_fixture as hf
from sagmb import common
from sagmb.data import extract as E
from sagmb.data import extracted as ex

for _v in common.THREAD_VARS:
    os.environ.setdefault(_v, "2")

NNZ = 20_000          # small blocks: about 22 checkpoints per pass on the immune fixture


@pytest.fixture
def env(tmp_path, monkeypatch):
    fx = hf.install(monkeypatch, tmp_path, {"immune": {}, "lung": {}, "kidney": {}})
    return SimpleNamespace(fx=fx, root=tmp_path / "out_ext" / "extract", tmp=tmp_path)


def run(dataset, **kw):
    kw.setdefault("target_nnz", NNZ)
    kw.setdefault("min_free_gb", 0)
    return E.extract_dataset(dataset, **kw)


def base(env, dataset, root=None):
    return (root or env.root) / dataset


# ----------------------------------------------------------------------------
# Expected values from the dense fixture
# ----------------------------------------------------------------------------


def expected(fx: hf.Fixture, dataset: str, block_key: str = "cell_type") -> pd.DataFrame:
    """Per source cell: stratum, candidate, QC, block, n_qc, eligible, lineage (no ranks)."""
    sh = common.PRESPECIFIED["shared"]
    lin_ds = "immune" if dataset == "immune_subset_20000" else dataset
    lineage_states = {s for v in common.PRESPECIFIED["leadlag"]["lineages"].values() if v["dataset"] == lin_ds
                      for s in v["states"]}
    o = fx.obs.copy()
    o["stratum"] = o["assay"].map({v: k for k, v in sh["extract_strata"].items()})
    drop_comp = {"Immune"} if dataset in ("lung", "kidney") else set()
    o["cand"] = o["stratum"].notna() & ~o["compartment"].isin(drop_comp) & ~o["cell_type"].isin(sh["excluded_states"])
    D = fx.decontx.toarray()
    o["lib"] = D.sum(1)
    o["ngenes"] = (D > 0).sum(1)
    o["qc"] = o["cand"] & (o["lib"] >= 500) & (o["ngenes"] >= 200)
    merge, generic = sh["state_map"]["merge"], set(sh["state_map"]["generic_dropped"])
    o["state"] = o["cell_type"].map(lambda c: None if c in generic else merge.get(c, c))
    label = o["cell_type"] if block_key == "cell_type" else o["state"].where(o["state"].notna(), o["cell_type"])
    o["block_id"] = o["donor_id"] + "|" + o["tissue_in_publication"] + "|" + label + "|" + o["stratum"].fillna("")
    nqc = o[o["qc"]].groupby("block_id").size()
    o["n_qc"] = o["block_id"].map(nqc).fillna(0).astype(int)
    o["eligible"] = o["n_qc"] >= sh["block_min_cells"]
    o["lineage"] = o["cell_type"].map(lambda c: merge.get(c, c)).isin(lineage_states)
    o["in_set"] = o["qc"] & (o["eligible"] | o["lineage"])
    return o


def dominant_mask(fx: hf.Fixture) -> np.ndarray:
    return np.array([ex.gene_class(n) != "" for n in fx.var["feature_name"]])


def library_mask(fx: hf.Fixture) -> np.ndarray:
    """PRESPECIFIED shared.library_genes over the source genes: protein-coding and outside the dominant classes."""
    return (fx.var["feature_type"] == "protein_coding").to_numpy() & ~dominant_mask(fx)


# ----------------------------------------------------------------------------
# Fixture and readers
# ----------------------------------------------------------------------------


def test_fixture_is_a_valid_h5ad(tmp_path):
    ad = pytest.importorskip("anndata")
    fx = hf.build_h5ad(tmp_path / "a.h5ad")
    a = ad.read_h5ad(tmp_path / "a.h5ad")
    assert a.shape == fx.decontx.shape and a.raw.X.shape == fx.raw.shape
    assert (a.layers["decontXcounts"] != fx.decontx).nnz == 0
    assert list(a.obs["observation_joinid"][:2]) == list(fx.obs["observation_joinid"][:2])
    assert str(a.obs["cell_type"].dtype) == "category"


def test_read_obs_and_var(env):
    fx = env.fx["immune"]
    with h5py.File(fx.path, "r") as f:
        obs, var = E.read_obs(f), E.read_var(f)
    for c in E.OBS_COLUMNS:
        if c == "manually_annotated":
            assert obs[c].dtype == bool and obs[c].all()
        else:
            assert obs[c].astype(str).tolist() == fx.obs[c].astype(str).tolist(), c
    assert var.index.tolist() == fx.var.index.tolist()


def test_missing_category_codes_and_bad_booleans(tmp_path):
    with h5py.File(tmp_path / "c.h5", "w") as f:
        g = f.create_group("cat")
        g.create_dataset("categories", data=np.array(["a", "b"], dtype=object), dtype=h5py.string_dtype())
        g.create_dataset("codes", data=np.array([0, -1, 1], dtype=np.int8))
        s = E.read_column(f, "cat")
    assert s.isna().tolist() == [False, True, False] and s[2] == "b"
    with pytest.raises(E.SourceError):
        E._as_bool(pd.Series(["True", "maybe"]), "manually_annotated")


def test_raw_var_order_is_checked(tmp_path, monkeypatch):
    fx = hf.install(monkeypatch, tmp_path, {"immune": {"raw_var_permuted": True}})
    with pytest.raises(E.SourceError, match="raw/var order"):
        run("immune")
    assert not (tmp_path / "out_ext" / "extract" / "immune" / "cells.parquet").exists()
    assert fx


# ----------------------------------------------------------------------------
# Selection
# ----------------------------------------------------------------------------


def test_candidate_rules_by_dataset(env):
    for d in ("immune", "lung", "kidney"):
        fx = env.fx[d]
        with h5py.File(fx.path, "r") as f:
            obs = E.read_obs(f)
        stratum, cand, steps = E.candidates(obs, E.params(d))
        exp = expected(fx, d)
        assert cand.tolist() == exp["cand"].tolist()
        assert set(obs["assay"][cand]) <= {hf.V3, hf.V2}
        assert not set(obs["cell_type"][cand]) & {"erythrocyte", "platelet"}
        if d in ("lung", "kidney"):
            assert "Immune" not in set(obs["compartment"][cand])
        assert steps[0]["total"] == len(obs) and steps[-1]["total"] == int(cand.sum())
    st = {r["step"]: r for r in E.candidates(E.read_obs(h5py.File(env.fx["immune"].path, "r")), E.params("immune"))[2]}
    assert st["source"]["other"] == 30 and st["assay_extracted"]["other"] == 0
    assert st["excluded_states_dropped"]["3p"] == st["assay_extracted"]["3p"] - 115


def test_qc_pass_equals_dense_totals_and_thresholds_are_inclusive(env):
    fx = env.fx["immune"]
    exp = expected(fx, "immune")
    with h5py.File(fx.path, "r") as f:
        cand = exp["cand"].to_numpy()
        lib, ng, info = E.qc_pass(f, cand, env.tmp / "w", "sha", E.params("immune"), len(fx.var), target_nnz=NNZ)
    np.testing.assert_array_equal(lib[cand], exp["lib"][cand])
    np.testing.assert_array_equal(ng[cand], exp["ngenes"][cand])
    assert (lib[~cand] == -1).all() and (ng[~cand] == -1).all()
    edge = (fx.obs["kind"] == "edge").to_numpy()
    assert (lib[edge] == 500).all() and (ng[edge] == 200).all() and exp["qc"][edge].all()
    assert not exp["qc"][(fx.obs["kind"].isin(["lib", "genes"])).to_numpy()].any()
    assert info["source_nnz_read"] > 0 and not (env.tmp / "w" / "checkpoint_qc.json").exists()


def test_selection_follows_the_block_rules(env):
    meta = run("immune")
    cells = ex.read_cells("immune", base(env, "immune"))
    exp = expected(env.fx["immune"], "immune")
    e = exp.iloc[cells["source_row"].to_numpy()]
    assert e["in_set"].all()
    assert cells["block_id"].tolist() == e["block_id"].tolist()
    assert cells["block_n_qc"].tolist() == e["n_qc"].tolist()
    assert cells["block_eligible"].tolist() == e["eligible"].tolist()
    assert cells["lineage_state"].tolist() == e["lineage"].tolist()
    assert cells["stratum"].tolist() == e["stratum"].tolist()
    assert (cells["row"] == np.arange(len(cells))).all() and cells["source_row"].is_monotonic_increasing
    per = cells.groupby("block_id").size()
    n_qc = exp[exp["in_set"]].groupby("block_id").size()
    assert per.to_dict() == {b: min(n, 1000) for b, n in n_qc.items()}
    assert per["D3|Spleen|plasma cell|3p"] == 20 and not cells.loc[cells["cell_type"] == "plasma cell", "block_eligible"].any()
    assert per["D2|Blood|B cell|5p"] == 12                    # 5p lineage block below the minimum
    assert per["D1|Blood|T cell|3p"] == 55                    # generic label: the state map is applied downstream
    for gone in ("D2|Spleen|naive thymus-derived CD4-positive, alpha-beta T cell|3p",
                 "D1|Spleen|activated CD4-positive, alpha-beta T cell|3p",      # merged label, own block < 50
                 "D3|Spleen|natural killer cell|3p", "D1|Blood|erythrocyte|3p", "D1|Blood|B cell|"):
        assert gone not in per
    # block_key cell_type (PRESPECIFIED text): a parent and a merged subtype of one donor x tissue are two blocks
    assert per["D3|Blood|CD8-positive, alpha-beta T cell|3p"] == 60
    assert per["D3|Blood|naive thymus-derived CD8-positive, alpha-beta T cell|3p"] == 55
    assert meta["selection"]["block_key"] == "cell_type"
    big = cells[cells["block_id"] == "D1|Blood|B cell|3p"]
    assert big["block_n_qc"].iloc[0] == 1093 and big["in_cap"].sum() == 500
    s = {r["step"]: r["total"] for r in meta["selection"]["steps"]}
    assert (s["excluded_states_dropped"], s["qc_passed"], s["extraction_set"], s["extracted"], s["in_cap"]) == \
        (1724, 1704, 1600, 1507, 1007)
    assert meta["selection"]["qc_failed"]["lib_only"]["total"] == 13
    assert meta["selection"]["qc_failed"]["genes_only"]["total"] == 7
    blocks = pd.read_parquet(base(env, "immune") / "blocks.parquet")
    assert list(blocks.columns) == E.BLOCK_COLUMNS
    assert blocks.set_index("block_id")["n_extracted"].reindex(per.index).tolist() == per.tolist()
    assert blocks.set_index("block_id").loc["D3|Spleen|natural killer cell|3p", "n_qc"] == 49
    assert (blocks["source_labels"] == blocks["cell_type"]).all() and (blocks["n_source_labels"] == 1).all()
    br = pd.read_parquet(base(env, "immune") / "block_runs.parquet")
    assert list(br.columns) == ["block_id", "10X_run", "n_qc"] and not br.duplicated(["block_id", "10X_run"]).any()
    tot = br.groupby("block_id")["n_qc"].sum()
    assert tot.reindex(blocks["block_id"]).tolist() == blocks["n_qc"].tolist()


def test_cap_ranks_are_nested_seeded_and_deterministic(env):
    run("immune")
    c1 = ex.read_cells("immune", base(env, "immune"))
    for b, g in c1.groupby("block_id"):
        assert sorted(g["cap_rank"]) == list(range(min(g["block_n_qc"].iloc[0], 1000))), b
        assert (g["in_cap"] == (g["cap_rank"] < 500)).all()
    run("immune", root=env.tmp / "again")
    c2 = ex.read_cells("immune", env.tmp / "again" / "immune")
    pd.testing.assert_frame_equal(c1, c2)
    # the rank stream is named by dataset and block: another dataset label draws other ranks
    fx = env.fx["immune"]
    with h5py.File(fx.path, "r") as f:
        obs = E.read_obs(f)
    exp = expected(fx, "immune")
    prm = E.params("immune")
    st, cand, _ = E.candidates(obs, prm)
    a, _, _ = E.select(obs, st, cand, exp["lib"].to_numpy(), exp["ngenes"].to_numpy(), "immune", prm)
    b, _, _ = E.select(obs, st, cand, exp["lib"].to_numpy(), exp["ngenes"].to_numpy(), "immune_subset_20000", prm)
    assert a["cap_rank"].tolist() == c1["cap_rank"].tolist()
    assert a["source_row"].tolist() != b["source_row"].tolist()


# ----------------------------------------------------------------------------
# Counts, libraries, genes
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("dataset", ["immune", "lung", "kidney"])
def test_counts_and_libraries_equal_the_source(env, dataset):
    meta = run(dataset)
    fx = env.fx[dataset]
    cells = ex.read_cells(dataset, base(env, dataset))
    genes = ex.read_genes(dataset, base(env, dataset))
    rows, cols = cells["source_row"].to_numpy(), genes["source_col"].to_numpy()
    lib_genes = library_mask(fx)
    assert lib_genes.sum() == (genes["gene_class"] == "").sum() == meta["library"]["n_library_genes"]
    for layer, M in (("decontx", fx.decontx), ("raw", fx.raw)):
        X = ex.read_counts(dataset, layer, base=base(env, dataset))
        assert X.dtype == np.int32 and X.shape == (len(cells), len(genes))
        np.testing.assert_array_equal(X.toarray(), M[rows][:, cols].toarray().astype(np.int64))
        A = M[rows].toarray().astype(np.int64)
        c_all, c_nd, c_ng = E.LIB_COLUMNS[layer]
        np.testing.assert_array_equal(cells[c_all], A.sum(1))
        np.testing.assert_array_equal(cells[c_nd], A[:, lib_genes].sum(1))
        np.testing.assert_array_equal(cells[c_nd], X.toarray()[:, (genes["gene_class"] == "").to_numpy()].sum(1))
        np.testing.assert_array_equal(cells[c_nd], ex.library_from_counts(dataset, layer, base=base(env, dataset),
                                                                           chunk=997))
        assert (cells[c_nd] < A[:, ~dominant_mask(fx)].sum(1)).any()     # non-coding genes leave the library
        np.testing.assert_array_equal(cells[c_ng], (A > 0).sum(1))
        with h5py.File(ex.paths(dataset, base(env, dataset))[layer], "r") as h:
            assert h.attrs["complete"] and h.attrs["source_sha256"] == meta["source"]["sha256"]
            assert h.attrs["selection_sha256"] == meta["selection"]["selection_sha256"]
    assert (cells["lib_raw_all"] >= cells["lib_decontx_all"]).all()
    assert meta["verify"]["ok"] and meta["status"] == "complete"


def test_gene_table_symbols_classes_and_tfs(env):
    meta = run("immune")
    g = ex.read_genes("immune", base(env, "immune"))
    fx = env.fx["immune"]
    assert list(g.columns) == ex.GENE_COLUMNS
    pc = (fx.var["feature_type"] == "protein_coding").to_numpy()
    assert g["source_col"].tolist() == np.flatnonzero(pc).tolist() and g["col"].tolist() == list(range(pc.sum()))
    assert g["ensembl_id"].tolist() == fx.var.index[pc].tolist()
    by = g.set_index("feature_name")
    d = g[g["feature_name"] == "DUPG"]
    assert sorted(d["symbol"]) == sorted(["DUPG", d["ensembl_id"].iloc[1]])     # the HGNC-mapped one keeps it
    assert by.loc["C4orf99", "symbol"] == "C4orf99"                              # unmapped: feature name
    assert by.loc["OLDHB", "symbol"] == "HBQ1" and by.loc["OLDHB", "gene_class"] == ""   # class of feature_name
    assert by.loc["JCHAIN", "gene_class"] == "ig" and by.loc["MT-CO1", "gene_class"] == "mt"
    assert not g["symbol"].str.upper().duplicated().any()
    assert set(g.loc[g["is_tf"], "feature_name"]) == {"HOMEZ", "STAT1", "GATA3", "PAX5",
                                                       *(f"PCG{i:03d}" for i in range(10))}
    homez = fx.var.index[fx.var["feature_name"] == "HOMEZ"][0]          # known to HGNC/Lambert by its older id
    assert by.loc["HOMEZ", "ensembl_id"] == homez and by.loc["HOMEZ", "symbol"] == "HOMEZ"
    gd = meta["genes"]
    assert (gd["n_symbol_replaced_by_ensembl_id"], gd["n_symbol_feature_name"], gd["n_tf"]) == (1, 1, 14)
    assert gd["n_index_differs_from_ensembl_id_column"] == 1
    assert gd["n_class_symbol_differs_from_feature_name"] == 1


def test_ig_tr_biotype_diagnostic(env):
    meta = run("kidney")
    d = meta["ig_tr_diagnostic"]
    assert d["n_ig_tr_biotype"] == 7 and d["n_not_caught"] == 3
    bt = d["by_feature_type"]
    assert bt["TR_V_gene"]["not_caught"] == 1 and bt["TR_C_gene"]["examples_not_caught"] == ["TRBC1"]
    assert bt["IG_C_pseudogene"]["examples_not_caught"] == ["IGHEP1"] and bt["IG_V_pseudogene"]["caught_ig"] == 1
    frac = meta["layers"]["decontx"]["ig_tr_not_caught_counts"]["fraction_of_all_counts"]
    assert 0 < frac < 0.1


# ----------------------------------------------------------------------------
# Resume, integrity
# ----------------------------------------------------------------------------


class Boom(Exception):
    pass


def crash_at(phase, event, n):
    def hook(ev, ph, k):
        if ev == event and ph == phase and k >= n:
            raise Boom(f"{phase} {event} {k}")
    return hook


@pytest.mark.parametrize("phase,event", [("qc", "checkpoint"), ("decontx", "checkpoint"), ("decontx", "appended"),
                                         ("raw", "checkpoint"), ("raw", "appended")])
def test_resume_after_an_interruption_reproduces_the_clean_run(env, monkeypatch, phase, event):
    run("immune", root=env.tmp / "ref")
    monkeypatch.setattr(E, "_hook", crash_at(phase, event, 4))
    with pytest.raises(Boom):
        run("immune")
    work = base(env, "immune") / "_work"
    assert (work / f"checkpoint_{phase}.json").exists()
    if phase != "qc":
        with h5py.File(ex.paths("immune", base(env, "immune"))[phase], "r") as h:
            assert not h.attrs["complete"]
        with pytest.raises(RuntimeError, match="incomplete"):
            ex.read_counts("immune", phase, base=base(env, "immune"))
    monkeypatch.setattr(E, "_hook", lambda *a: None)
    meta = run("immune", resume=True)
    rec = meta["qc_pass"] if phase == "qc" else meta["layers"][phase]
    assert rec["resumed_from_row"] > 0
    ref_meta = ex.read_meta("immune", env.tmp / "ref" / "immune")
    for layer in ex.LAYERS:              # the content identity survives a resume (the file bytes need not)
        assert meta["layers"][layer]["content_sha256"] == ref_meta["layers"][layer]["content_sha256"]
        assert meta["outputs"][f"counts_{layer}.h5"]["content_sha256"] == meta["layers"][layer]["content_sha256"]
    assert meta["qc_pass"]["content_sha256"] == ref_meta["qc_pass"]["content_sha256"]
    ref = ex.read_cells("immune", env.tmp / "ref" / "immune")
    pd.testing.assert_frame_equal(ex.read_cells("immune", base(env, "immune")), ref)
    for layer in ex.LAYERS:
        a = ex.read_counts("immune", layer, base=base(env, "immune"))
        b = ex.read_counts("immune", layer, base=env.tmp / "ref" / "immune")
        assert (a != b).nnz == 0 and a.shape == b.shape
    assert not list(work.glob("checkpoint_*.json")) and not list(work.glob("libs_*.h5"))


def test_resume_refuses_a_checkpoint_of_another_selection(env, monkeypatch):
    monkeypatch.setattr(E, "_hook", crash_at("decontx", "checkpoint", 3))
    with pytest.raises(Boom):
        run("immune")
    ck = base(env, "immune") / "_work" / "checkpoint_decontx.json"
    c = json.loads(ck.read_text())
    c["selection_sha256"] = "0" * 64
    ck.write_text(json.dumps(c))
    monkeypatch.setattr(E, "_hook", lambda *a: None)
    with pytest.raises(E.IntegrityError, match="checkpoint"):
        run("immune", resume=True)
    run("immune")                                     # without --resume the layer starts over
    assert ex.read_meta("immune", base(env, "immune"))["status"] == "complete"


def test_rerun_skips_complete_layers_and_force_restreams(env, capsys):
    m1 = run("kidney")
    m2 = run("kidney")
    assert "complete, skipped" in capsys.readouterr().out
    assert m2["layers"]["decontx"]["finished"] == m1["layers"]["decontx"]["finished"]
    assert m2["outputs"] == m1["outputs"]
    m3 = run("kidney", layers=("raw",), force=True)
    assert m3["layers"]["decontx"]["finished"] == m1["layers"]["decontx"]["finished"]
    assert m3["outputs"]["counts_raw.h5"]["sha256"] == m1["outputs"]["counts_raw.h5"]["sha256"]   # byte-identical


def test_partial_layer_run_then_the_other_layer(env):
    m = run("lung", layers=("raw",))
    assert m["status"] == "partial" and set(m["layers"]) == {"raw"}
    c = ex.read_cells("lung", base(env, "lung"))
    assert c["lib_decontx_nondom"].isna().all() and c["lib_raw_all"].notna().all()
    m = run("lung", layers=("decontx",))
    assert m["status"] == "complete" and ex.read_cells("lung", base(env, "lung"))["lib_decontx_nondom"].notna().all()


def test_decontx_stream_must_equal_the_qc_pass(env):
    run("immune", layers=())
    cells = ex.read_cells("immune", base(env, "immune"))
    r = int(cells["source_row"].iloc[5])
    with h5py.File(base(env, "immune") / "_work" / "qc_decontx.h5", "r+") as h:
        h["lib"][r] = h["lib"][r] + 1
    with pytest.raises(E.IntegrityError, match="QC pass"):
        run("immune", layers=("decontx",))


def test_raw_layer_must_be_integer_valued(tmp_path, monkeypatch):
    hf.install(monkeypatch, tmp_path, {"kidney": {"raw_noninteger": True}})
    with pytest.raises(E.IntegrityError, match="non-integer"):
        run("kidney", layers=("raw",))


def test_verify_sample_detects_a_changed_count(env):
    run("kidney")
    assert E.verify_sample("kidney", 50)["ok"]
    with h5py.File(ex.paths("kidney", base(env, "kidney"))["decontx"], "r+") as h:
        h["data"][:] = h["data"][:] + 1
    v = E.verify_sample("kidney", 50)
    assert not v["ok"] and v["layers"]["decontx"]["n_mismatch"] == 50 and v["layers"]["raw"]["ok"]


def test_uncompressed_int32_source_like_the_subset(tmp_path, monkeypatch):
    hf.install(monkeypatch, tmp_path, {"immune_subset_20000": {"index_dtype": np.int32, "compression": None,
                                                               "spec": hf.immune_spec()[:6]}})
    m = run("immune_subset_20000", target_nnz=5_000)
    assert m["status"] == "complete" and m["verify"]["ok"]
    assert m["dedup"]["not_present"] == ["lung", "kidney"]


# ----------------------------------------------------------------------------
# Dedup, source check, meta
# ----------------------------------------------------------------------------


def test_dedup_failure_is_loud_and_comes_before_any_pass(tmp_path, monkeypatch):
    fx = hf.install(monkeypatch, tmp_path, {"immune": {"joinid_prefix": "x"}, "lung": {"joinid_prefix": "x"}})
    root = tmp_path / "out_ext" / "extract"
    # 1. candidate cells of the two source files overlap: refused before the QC pass, nothing written
    with pytest.raises(E.DedupError, match="candidate cells share"):
        run("immune")
    assert not (root / "immune").exists()
    # 2. the other source file is absent but its extract is present: refused before the QC pass as well
    monkeypatch.setitem(common.TS_H5AD, "immune", tmp_path / "gone.h5ad")
    m = run("lung")
    assert m["dedup_precheck"]["sources_not_present"] == ["immune", "kidney"]
    monkeypatch.setitem(common.TS_H5AD, "immune", fx["immune"].path)
    monkeypatch.setitem(common.TS_H5AD, "lung", tmp_path / "gone.h5ad")
    with pytest.raises(E.DedupError, match="share"):
        run("immune")
    assert not (root / "immune").exists()
    with pytest.raises(E.DedupError, match="duplicated"):
        E.check_dedup("kidney", ["a", "b", "a"], tmp_path)
    assert E.dedup_targets("immune_subset_20000") == ("lung", "kidney")
    assert E.dedup_targets("immune") == ("lung", "kidney") and E.dedup_targets("lung") == ("immune", "kidney")


def test_disjoint_datasets_pass_the_dedup_check(env):
    m0 = run("immune")
    assert m0["dedup_precheck"]["sources_checked_against"] == {"lung": 195, "kidney": 175}    # non-immune candidates
    assert m0["dedup_precheck"]["not_present"] == ["lung", "kidney"]
    for d in ("lung", "kidney"):
        run(d)
    m = ex.read_meta("kidney", base(env, "kidney"))
    assert set(m["dedup"]["checked_against"]) == {"immune", "lung"} and m["dedup"]["overlap"] == 0
    assert set(m["dedup_precheck"]["sources_checked_against"]) == {"immune", "lung"}


def test_meta_hashes_and_prespecified_keys(env):
    meta = run("kidney")
    P = ex.paths("kidney", base(env, "kidney"))
    for rel, e in meta["outputs"].items():
        assert common.sha256_file(P["dir"] / rel) == e["sha256"]
    assert set(meta["outputs"]) == {"cells.parquet", "genes.parquet", "blocks.parquet", "block_runs.parquet",
                                    "counts_decontx.h5", "counts_raw.h5", "_work/qc_decontx.h5"}
    for layer in ex.LAYERS:
        e = meta["outputs"][f"counts_{layer}.h5"]
        assert e["identity"] == "content_sha256" and e["content_sha256"] == E.content_sha256(P[layer])
    assert meta["outputs"]["_work/qc_decontx.h5"]["identity"] == "content_sha256"
    assert "content_sha256" in meta["outputs_identity"]
    pk = meta["prespecified"]
    assert set(pk["keys"]) == {f"shared.{k}" for k in E.SHARED_KEYS} | {"leadlag.lineages"}
    assert pk["hash"] == E.prespecified_used()["hash"] and pk["params_from_prespecified"]
    assert pk["keys"]["shared.cell_qc"] == common.PRESPECIFIED["shared"]["cell_qc"]
    man = json.loads(common.INPUTS_MANIFEST.read_text())["h5ad"]["kidney"]
    assert meta["source"]["sha256"] == man["sha256"] and meta["source"]["bytes"] == man["bytes"]
    for k in ("qc_pass", "layers", "selection", "dedup", "dedup_precheck", "verify", "ig_tr_diagnostic",
              "design_for_g1"):
        assert k in meta
    assert "shared.log_check_tolerance_p99" in pk["keys"] and "log_scale" in meta["verify"]
    assert {"wall_s", "mb_per_s_uncompressed", "mb_per_s_stored_est"} <= set(meta["layers"]["raw"])


def test_source_check_refuses_changed_or_unregistered_files(env):
    fx = env.fx["kidney"]
    os.utime(fx.path, (1_000_000_000, 1_000_000_000))
    with pytest.raises(E.SourceError, match="changed since registration"):
        run("kidney")
    hf.refresh_manifest({"kidney": fx})
    man = json.loads(common.INPUTS_MANIFEST.read_text())
    man["h5ad"]["kidney"]["sha256"] = None
    common.INPUTS_MANIFEST.write_text(json.dumps(man))
    with pytest.raises(E.SourceError, match="no recorded sha256"):
        run("kidney")
    del man["h5ad"]["kidney"]
    common.INPUTS_MANIFEST.write_text(json.dumps(man))
    with pytest.raises(E.SourceError, match="not registered"):
        run("kidney")


def test_free_space_guard_stops_before_writing_counts(env):
    with pytest.raises(RuntimeError, match="GiB free"):
        run("kidney", min_free_gb=1e9)
    assert not ex.paths("kidney", base(env, "kidney"))["decontx"].exists()


def test_stale_layer_files_of_another_selection_are_removed(env, monkeypatch):
    run("kidney")
    prm = E.params("kidney")
    prm["block_min_cells"] = 60                      # another selection (tests only; the CLI never overrides)
    m = run("kidney", layers=("decontx",), prm=prm)
    assert not ex.paths("kidney", base(env, "kidney"))["raw"].exists()
    assert not m["prespecified"]["params_from_prespecified"] and set(m["layers"]) == {"decontx"}


# ----------------------------------------------------------------------------
# Block key (PRESPECIFIED block: cell_type or state), G1 design counts
# ----------------------------------------------------------------------------


def test_block_key_is_parsed_from_the_prespecified_text():
    assert E.block_key("donor_id x tissue_in_publication x cell_type") == "cell_type"
    assert E.block_key("donor_id x tissue_in_publication x state (state_map of cell_type; labels nested)") == "state"
    for bad in ("donor x tissue x cell_type", "donor_id x tissue_in_publication x cell_types",
                "donor_id x tissue_in_publication x state_definition", ""):
        with pytest.raises(ValueError, match="shared.block"):
            E.block_key(bad)
    assert E.params("immune")["block_key"] == E.block_key(common.PRESPECIFIED["shared"]["block"])


def test_extract_state_rule_equals_states_module():
    from sagmb.data import states
    sm = common.PRESPECIFIED["shared"]["state_map"]
    labels = {b.cell_type for f in (hf.immune_spec, hf.lung_spec, hf.kidney_spec) for b in f()}
    labels |= set(sm["merge"]) | set(sm["merge"].values()) | set(sm["generic_dropped"])
    prm = E.params("immune")
    for lab in sorted(labels - set(common.PRESPECIFIED["shared"]["excluded_states"])):
        assert E.state_of(lab, prm) == states.state_of(lab), lab


def state_prm(dataset="immune", **kw):
    prm = E.params(dataset)
    prm["block_key"] = "state"
    prm.update(kw)
    return prm


def test_state_keyed_blocks_pool_merged_labels(env):
    root = env.tmp / "st"
    meta = run("immune", root=root, prm=state_prm())
    assert meta["selection"]["block_key"] == "state" and not meta["prespecified"]["params_from_prespecified"]
    cells = ex.read_cells("immune", root / "immune")
    exp = expected(env.fx["immune"], "immune", block_key="state")
    e = exp.iloc[cells["source_row"].to_numpy()]
    assert e["in_set"].all()
    assert cells["block_id"].tolist() == e["block_id"].tolist()
    assert cells["block_n_qc"].tolist() == e["n_qc"].tolist()
    per = cells.groupby("block_id").size()
    assert per.to_dict() == {b: min(n, 1000) for b, n in exp[exp["in_set"]].groupby("block_id").size().items()}
    cd4, cd8 = "D1|Spleen|CD4-positive, alpha-beta T cell|3p", "D3|Blood|CD8-positive, alpha-beta T cell|3p"
    assert per[cd4] == 95 and per[cd8] == 115                       # one block per donor x tissue x state
    assert set(cells.loc[cells["block_id"] == cd4, "cell_type"]) == {"CD4-positive, alpha-beta T cell",
                                                                     "activated CD4-positive, alpha-beta T cell"}
    assert "D2|Spleen|CD4-positive, alpha-beta T cell|3p" not in per    # naive CD4 alone: 30 < 50
    assert per["D1|Blood|T cell|3p"] == 55                             # a label without a state keeps its label
    for b, g in cells.groupby("block_id"):
        assert sorted(g["cap_rank"]) == list(range(min(g["block_n_qc"].iloc[0], 1000))), b
    blocks = pd.read_parquet(root / "immune" / "blocks.parquet").set_index("block_id")
    r = blocks.loc[cd8]
    assert r["cell_type"] == r["state"] == "CD8-positive, alpha-beta T cell" and r["n_source_labels"] == 2
    assert r["source_labels"] == ("CD8-positive, alpha-beta T cell; "
                                  "naive thymus-derived CD8-positive, alpha-beta T cell")
    assert r["n_qc"] == 115 and r["eligible"] and r["n_extracted"] == 115
    # the unmerged blocks are the same under both keys (same block ids, same rank streams)
    run("immune")
    ref = ex.read_cells("immune", base(env, "immune"))
    same = ref[~ref["cell_type"].str.contains("CD8|CD4")]
    st = cells.set_index("source_row").loc[same["source_row"]]
    assert st["cap_rank"].tolist() == same["cap_rank"].tolist() and st["block_id"].tolist() == same["block_id"].tolist()
    assert meta["verify"]["ok"] and meta["status"] == "complete"


def test_block_key_comparison_counts(env):
    meta = run("immune")
    c = meta["design_for_g1"]["block_key_comparison"]
    assert c["active"] == "cell_type" and c["prespecified_block"] == common.PRESPECIFIED["shared"]["block"]
    ct, st = c["by_key"]["cell_type"]["3p"], c["by_key"]["state"]["3p"]
    assert (ct["state_units_with_several_blocks"], ct["in_cap_cells_in_those_units"]) == (1, 115)  # D3 Blood CD8
    assert (ct["qc_cells_dropped_in_eligible_state_units"], ct["blocks_of_those_cells"]) == (25, 1)  # activated CD4
    assert st["state_units_with_several_blocks"] == 0 and st["qc_cells_dropped_in_eligible_state_units"] == 0
    assert st["extracted"] - ct["extracted"] == 25 and ct["eligible_blocks"] - st["eligible_blocks"] == 1
    assert c["differences"]["3p"] == {"extracted_cell_type_only": 0, "extracted_state_only": 25,
                                      "in_cap_cell_type_only": 0, "in_cap_state_only": 25}
    assert ct["extracted"] == {r["step"]: r for r in meta["selection"]["steps"]}["extracted"]["3p"]
    # with binding caps the two keys differ in the cap as well
    small_caps = {**E.params("immune"), "block_cap": 50, "block_cap_sensitivity": 100}
    meta2 = run("immune", root=env.tmp / "cap", prm=small_caps, layers=())
    c2 = meta2["design_for_g1"]["block_key_comparison"]["by_key"]
    assert (c2["cell_type"]["3p"]["state_units_in_cap_above_block_cap"],
            c2["cell_type"]["3p"]["in_cap_cells_above_block_cap"]) == (1, 50)    # D3 Blood CD8: 50 + 50 in cap
    assert c2["state"]["3p"]["state_units_in_cap_above_block_cap"] == 0
    assert not FORBIDDEN.search(json.dumps(meta["design_for_g1"]))


def test_broad_class_coverage_counts(env):
    meta = run("immune")
    cov = meta["design_for_g1"]["broad_class_coverage"]
    exp = expected(env.fx["immune"], "immune")
    cells = ex.read_cells("immune", base(env, "immune"))
    take = np.zeros(len(exp), dtype=bool)
    take[cells["source_row"].to_numpy()] = True
    for s in ("3p", "5p"):
        q = exp[exp["qc"] & (exp["stratum"] == s)].copy()
        q["bb"] = q["donor_id"] + "|" + q["tissue_in_publication"] + "|" + q["broad_cell_class"].astype(str)
        n = q.groupby("bb").size()
        el = q[q["bb"].map(n) >= 50]
        miss = el[~el["in_set"]]
        assert cov[s]["broad_blocks_eligible"] == int((n >= 50).sum())
        assert cov[s]["qc_cells_in_eligible_broad_blocks"] == len(el)
        assert cov[s]["of_which_not_in_extraction_set"] == len(miss)
        assert cov[s]["of_which_extracted"] == int(take[exp.index.get_indexer(el.index)].sum())
        assert cov[s]["blocks_left_out"] == miss["block_id"].nunique()
    # NK cells (49 QC cells, no lineage) and the activated CD4 cells sit in eligible broad blocks ('cell')
    assert cov["3p"]["of_which_not_in_extraction_set"] >= 49 + 25


# ----------------------------------------------------------------------------
# Log-scale check of the stored X (PRESPECIFIED log_check_tolerance_p99)
# ----------------------------------------------------------------------------


def test_log_scale_check_passes_on_the_source_x(env):
    meta = run("kidney")
    ls = meta["verify"]["log_scale"]
    assert ls["ok"] and ls["n_cells"] == meta["verify"]["n_cells"] and ls["n_pattern_mismatch"] == 0
    assert ls["p99_abs_diff"] < 1e-5 and ls["tolerance_p99"] == common.PRESPECIFIED["shared"]["log_check_tolerance_p99"]
    assert ls["n_entries"] > 1000


@pytest.mark.parametrize("mode", ["nondom", "raw", "offset"])
def test_log_scale_check_fails_on_a_wrong_x(tmp_path, monkeypatch, mode):
    hf.install(monkeypatch, tmp_path, {"kidney": {"x_mode": mode}})
    with pytest.raises(E.IntegrityError, match="log-scale check failed"):
        run("kidney")
    m = ex.read_meta("kidney", tmp_path / "out_ext" / "extract" / "kidney")
    assert m["status"] == "verification_failed" and not m["verify"]["log_scale"]["ok"]
    assert m["verify"]["log_scale"]["p99_abs_diff"] > 0.01
    assert m["verify"]["layers"]["decontx"]["ok"]                     # the counts themselves are right


def test_log_scale_check_needs_x_and_matching_libraries(tmp_path, monkeypatch):
    fx = hf.install(monkeypatch, tmp_path, {"kidney": {"write_x": False}})["kidney"]
    with pytest.raises(E.IntegrityError, match="no CSR X"):
        run("kidney")
    fx2 = hf.build_h5ad(tmp_path / "k2.h5ad", hf.kidney_spec(), dataset="kidney")
    rows = np.arange(10)
    with h5py.File(fx2.path, "r") as f:
        r = E.log_scale_check(f, rows, E.params("kidney"), len(fx2.var))
        assert r["ok"] and r["n_cells"] == 10
        with pytest.raises(E.IntegrityError, match="lib_decontx_all"):
            E.log_scale_check(f, rows, E.params("kidney"), len(fx2.var), lib=np.ones(10))
    assert fx


# ----------------------------------------------------------------------------
# Content identity of the count files
# ----------------------------------------------------------------------------


def test_content_hash_is_independent_of_the_block_size_and_detects_changes(env, capsys):
    m1 = run("kidney")
    m2 = run("kidney", root=env.tmp / "small", target_nnz=3_000)
    P = ex.paths("kidney", base(env, "kidney"))
    for layer in ex.LAYERS:
        h1, h2 = m1["layers"][layer]["content_sha256"], m2["layers"][layer]["content_sha256"]
        assert h1 == h2 == E.content_sha256(P[layer])
        with h5py.File(P[layer], "r") as h:
            assert h.attrs["content_sha256"] == h1
    with h5py.File(P["raw"], "r+") as h:
        h["data"][0] = h["data"][0] + 1
        del h.attrs["content_sha256"]
    assert E.content_sha256(P["raw"]) != m1["layers"]["raw"]["content_sha256"]
    capsys.readouterr()
    m3 = run("kidney")                         # a count file without its content hash is not complete
    out = capsys.readouterr().out
    assert "kidney raw: streaming" in out and "kidney decontx: complete, skipped" in out
    assert m3["layers"]["raw"]["content_sha256"] == m1["layers"]["raw"]["content_sha256"]


# ----------------------------------------------------------------------------
# Library rule (PRESPECIFIED library_genes) and reruns (fix C1)
# ----------------------------------------------------------------------------


def lib_expected(fx: hf.Fixture, cells: pd.DataFrame, layer: str) -> np.ndarray:
    M = fx.decontx if layer == "decontx" else fx.raw
    return M[cells["source_row"].to_numpy()].toarray().astype(np.int64)[:, library_mask(fx)].sum(1)


def test_shared_keys_cover_every_key_the_stage_reads():
    src = inspect.getsource(E)
    read = set(re.findall(r'PRESPECIFIED\["shared"\](?:\.get\(|\[)"(\w+)"', src))
    read |= set(re.findall(r'\bsh(?:\.get\(|\[)"(\w+)"', src))
    assert read and read <= set(E.SHARED_KEYS), read - set(E.SHARED_KEYS)
    assert set(E.LIBRARY_KEYS) <= set(E.SHARED_KEYS)
    assert {"log_transform", "size_factor_excluded_genes", "library_genes", "extract_cells_by_dataset"} <= set(E.SHARED_KEYS)
    assert set(E.SHARED_KEYS) <= set(common.PRESPECIFIED["shared"])
    r = E.library_rule()
    assert r["keys"] == sorted(f"shared.{k}" for k in E.LIBRARY_KEYS) and len(r["sha256"]) == 64


def test_changed_library_rule_recomputes_lib_nondom_without_streaming(env, monkeypatch, capsys):
    m1 = run("kidney")
    c1 = ex.read_cells("kidney", base(env, "kidney"))
    fx = env.fx["kidney"]
    regex = {k: v for k, v in common.PRESPECIFIED["shared"]["dominant_gene_regex"].items() if k != "rp"}
    capsys.readouterr()
    try:
        monkeypatch.setitem(common.PRESPECIFIED["shared"], "dominant_gene_regex", regex)   # RP genes join the library
        ex._dominant_patterns.cache_clear()
        m2 = run("kidney")
        out = capsys.readouterr().out
        c2 = ex.read_cells("kidney", base(env, "kidney"))
        assert "kidney decontx: complete, skipped" in out and "kidney raw: complete, skipped" in out
        assert out.count("lib_") == 2 and "recomputed from the count file" in out and "streaming" not in out
        for layer in ex.LAYERS:
            c_all, c_nd, c_ng = E.LIB_COLUMNS[layer]
            np.testing.assert_array_equal(c2[c_nd], lib_expected(fx, c2, layer))
            assert (c2[c_nd] > c1[c_nd]).all()                         # every fixture cell has RP counts
            assert c2[c_all].tolist() == c1[c_all].tolist() and c2[c_ng].tolist() == c1[c_ng].tolist()
            rec = m2["layers"][layer]
            assert rec["content_sha256"] == m1["layers"][layer]["content_sha256"]
            assert rec["finished"] == m1["layers"][layer]["finished"]          # not streamed again
            assert rec["library_rule_sha256"] == E.library_rule()["sha256"] != m1["library"]["sha256"]
            assert rec["library_recomputed"]["previous_library_rule_sha256"] == m1["library"]["sha256"]
            assert m2["outputs"][f"counts_{layer}.h5"] == m1["outputs"][f"counts_{layer}.h5"]
        assert set(ex.read_genes("kidney", base(env, "kidney")).set_index("feature_name").loc[
            ["RPL13A", "RPS4X"], "gene_class"]) == {""}
        assert m2["verify"]["ok"] and m2["status"] == "complete"
        i1, i2 = m1["identity"], m2["identity"]
        assert i1["counts_content_sha256"] == i2["counts_content_sha256"] and i1["selection_sha256"] == i2["selection_sha256"]
        assert i1["cells_content_sha256"] != i2["cells_content_sha256"] and i1["sha256"] != i2["sha256"]
        # a third run under the same rule recomputes nothing
        m3 = run("kidney")
        assert "recomputed" not in capsys.readouterr().out
        assert m3["identity"] == m2["identity"]
        # the library text alone (same gene classes) also marks the stored libraries stale; values are unchanged
        monkeypatch.setitem(common.PRESPECIFIED["shared"], "library_genes", "reworded")
        m4 = run("kidney")
        assert "recomputed from the count file" in capsys.readouterr().out
        pd.testing.assert_frame_equal(ex.read_cells("kidney", base(env, "kidney")), c2)
        assert m4["identity"]["cells_content_sha256"] == m2["identity"]["cells_content_sha256"]
    finally:
        monkeypatch.undo()
        ex._dominant_patterns.cache_clear()


def test_extract_of_an_older_library_rule_is_corrected_from_the_counts(env, capsys):
    """The G1 rerun: count files of an extract that recorded no library rule (written under the all-source-gene
    library) keep their content; only the lib_*_nondom columns change, and no layer is streamed."""
    m1 = run("lung")
    fx = env.fx["lung"]
    P = ex.paths("lung", base(env, "lung"))
    cells = ex.read_cells("lung", base(env, "lung"))
    for layer in ex.LAYERS:                                   # the old rule: all source genes outside the classes
        M = fx.decontx if layer == "decontx" else fx.raw
        cells[E.LIB_COLUMNS[layer][1]] = M[cells["source_row"].to_numpy()].toarray().astype(np.int64)[
            :, ~dominant_mask(fx)].sum(1)
    cells.to_parquet(P["cells"], index=False)
    meta = json.loads(P["meta"].read_text())
    for layer in ex.LAYERS:
        del meta["layers"][layer]["library_rule_sha256"]
    P["meta"].write_text(json.dumps(meta))
    assert not E.verify_sample("lung", 30)["ok"]              # the verification sample sees the old library
    capsys.readouterr()
    m2 = run("lung")
    out = capsys.readouterr().out
    assert "streaming" not in out and out.count("recomputed from the count file") == 2
    c2 = ex.read_cells("lung", base(env, "lung"))
    for layer in ex.LAYERS:
        np.testing.assert_array_equal(c2[E.LIB_COLUMNS[layer][1]], lib_expected(fx, c2, layer))
        assert m2["layers"][layer]["library_recomputed"]["previous_library_rule_sha256"] is None
        assert m2["outputs"][f"counts_{layer}.h5"] == m1["outputs"][f"counts_{layer}.h5"]
    assert m2["identity"] == m1["identity"] and m2["verify"]["ok"]


def test_unrelated_keys_trigger_no_recomputation(env, monkeypatch, capsys):
    m1 = run("kidney")
    monkeypatch.setitem(common.PRESPECIFIED["cond"], "unit_statistic", "changed")
    monkeypatch.setitem(common.PRESPECIFIED["leadlag"], "root_segment_sensitivity", "changed")
    monkeypatch.setitem(common.PRESPECIFIED["shared"], "tissue_weights", "changed")      # not read by extract
    capsys.readouterr()
    m2 = run("kidney")
    out = capsys.readouterr().out
    assert out.count("complete, skipped") == 2 and "recomputed" not in out and "streaming" not in out
    assert m2["layers"] == m1["layers"] and not any("library_recomputed" in v for v in m2["layers"].values())
    assert m2["outputs"] == m1["outputs"] and m2["identity"] == m1["identity"]
    assert m2["prespecified"]["hash"] == m1["prespecified"]["hash"]


def no_rp_regex():
    return {k: v for k, v in common.PRESPECIFIED["shared"]["dominant_gene_regex"].items() if k != "rp"}


def test_resume_refuses_a_checkpoint_of_another_library_rule(env, monkeypatch):
    """A layer interrupted under one library rule is not resumed under another (no mix of two rules)."""
    monkeypatch.setattr(E, "_hook", crash_at("raw", "appended", 4))
    with pytest.raises(Boom):
        run("immune")
    ck = base(env, "immune") / "_work" / "checkpoint_raw.json"
    c = json.loads(ck.read_text())
    assert c["library_rule_sha256"] == E.library_rule()["sha256"] and len(c["genes_sha256"]) == 64
    monkeypatch.setattr(E, "_hook", lambda *a: None)
    try:
        monkeypatch.setitem(common.PRESPECIFIED["shared"], "dominant_gene_regex", no_rp_regex())
        ex._dominant_patterns.cache_clear()
        with pytest.raises(E.IntegrityError, match="library rule"):
            run("immune", resume=True)
        m = run("immune")                                 # without --resume the layer starts over
        cells = ex.read_cells("immune", base(env, "immune"))
        for layer in ex.LAYERS:
            np.testing.assert_array_equal(cells[E.LIB_COLUMNS[layer][1]], lib_expected(env.fx["immune"], cells, layer))
            np.testing.assert_array_equal(cells[E.LIB_COLUMNS[layer][1]],
                                          ex.library_from_counts("immune", layer, base(env, "immune")))
            assert m["layers"][layer]["library_rule_sha256"] == E.library_rule()["sha256"]
        assert m["verify"]["ok"] and m["status"] == "complete"
    finally:
        monkeypatch.undo()
        ex._dominant_patterns.cache_clear()


def test_resume_refuses_a_checkpoint_without_the_gene_and_rule_hashes(env, monkeypatch):
    """A checkpoint left by code that did not record the kept genes and the library rule is not resumed."""
    monkeypatch.setattr(E, "_hook", crash_at("decontx", "checkpoint", 3))
    with pytest.raises(Boom):
        run("lung")
    ck = base(env, "lung") / "_work" / "checkpoint_decontx.json"
    c = json.loads(ck.read_text())
    del c["genes_sha256"], c["library_rule_sha256"]
    ck.write_text(json.dumps(c))
    monkeypatch.setattr(E, "_hook", lambda *a: None)
    with pytest.raises(E.IntegrityError, match="checkpoint"):
        run("lung", resume=True)


def swap_one_kept_gene(monkeypatch):
    """gene_table with one protein-coding and one other source gene exchanging biotypes: another kept-gene set
    of the same size."""
    orig = E.gene_table

    def swapped(var):
        v = var.copy()
        ft = v["feature_type"].astype(str).to_numpy().copy()
        pc, npc = np.flatnonzero(ft == "protein_coding"), np.flatnonzero(ft != "protein_coding")
        ft[pc[0]], ft[npc[0]] = "lncRNA", "protein_coding"
        v["feature_type"] = ft
        return orig(v)
    monkeypatch.setattr(E, "gene_table", swapped)
    monkeypatch.setitem(common.PRESPECIFIED["shared"], "gene_set", "another gene set of the same size")


@pytest.mark.parametrize("legacy", [False, True])
def test_another_kept_gene_set_of_the_same_size_is_streamed_again(env, monkeypatch, capsys, legacy):
    """The kept genes, not only their number, decide whether a count file is reused; a count file written
    before genes_sha256 was recorded is compared with the genes.parquet written with it."""
    m1 = run("kidney")
    P = ex.paths("kidney", base(env, "kidney"))
    g1 = ex.read_genes("kidney", base(env, "kidney"))
    for layer in ex.LAYERS:
        with h5py.File(P[layer], "r") as h:
            assert h.attrs["genes_sha256"] == ex.genes_sha256(g1) == m1["layers"][layer]["genes_sha256"]
    if legacy:                                            # as the extracts written before the attribute
        for layer in ex.LAYERS:
            with h5py.File(P[layer], "r+") as h:
                del h.attrs["genes_sha256"]
        meta = json.loads(P["meta"].read_text())
        for layer in ex.LAYERS:
            del meta["layers"][layer]["genes_sha256"]
        P["meta"].write_text(json.dumps(meta))
        capsys.readouterr()
        m = run("kidney")                                 # same genes: reused, and the identity is recorded
        assert capsys.readouterr().out.count("complete, skipped") == 2
        assert all(m["layers"][l]["genes_sha256"] == ex.genes_sha256(g1) for l in ex.LAYERS)
        assert m["identity"] == m1["identity"]
    swap_one_kept_gene(monkeypatch)
    capsys.readouterr()
    m2 = run("kidney", verify_n=30)
    out = capsys.readouterr().out
    g2 = ex.read_genes("kidney", base(env, "kidney"))
    assert len(g2) == len(g1) and not g2["source_col"].equals(g1["source_col"])
    assert out.count("another kept-gene set") == 2 and out.count("streaming") == 2 and "skipped" not in out
    assert m2["verify"]["ok"] and m2["status"] == "complete"
    cells = ex.read_cells("kidney", base(env, "kidney"))
    D = env.fx["kidney"].decontx[cells["source_row"].to_numpy()].toarray()
    X = ex.read_counts("kidney", "decontx", base=base(env, "kidney")).toarray()
    np.testing.assert_array_equal(X, D[:, g2["source_col"].to_numpy()])
    for layer in ex.LAYERS:
        assert m2["layers"][layer]["genes_sha256"] == ex.genes_sha256(g2)
    assert m2["identity"]["counts_content_sha256"] != m1["identity"]["counts_content_sha256"]


def test_lib_nondom_check_records_cells_without_a_library_count(env, monkeypatch, capsys):
    m = run("lung")
    for layer in ex.LAYERS:
        chk = m["layers"][layer]["lib_nondom_check"]
        lib = ex.read_cells("lung", base(env, "lung"))[E.LIB_COLUMNS[layer][1]].to_numpy()
        assert chk == {"n_cells": lib.size, "n_zero": 0, "min": int(lib.min()), "p01": float(np.quantile(lib, 0.01))}
    assert "WARNING" not in capsys.readouterr().out
    assert E.lib_nondom_check(np.array([0, 3, 0, 9])) == {"n_cells": 4, "n_zero": 2, "min": 0, "p01": 0.0}
    try:                                                  # every gene dominant: no cell has a library count
        monkeypatch.setitem(common.PRESPECIFIED["shared"], "dominant_gene_regex",
                            {**common.PRESPECIFIED["shared"]["dominant_gene_regex"], "rp": r"^."})
        ex._dominant_patterns.cache_clear()
        m = run("lung")
        out = capsys.readouterr().out
        n = len(ex.read_cells("lung", base(env, "lung")))
        assert out.count("WARNING") == 2 and f"{n} extracted cells have lib_raw_nondom == 0" in out
        assert all(m["layers"][l]["lib_nondom_check"]["n_zero"] == n for l in ex.LAYERS)
        assert m["status"] == "complete"                  # recorded and printed, not raised
    finally:
        monkeypatch.undo()
        ex._dominant_patterns.cache_clear()


def test_identity_ignores_block_size_resume_and_run_date(env, monkeypatch):
    m1 = run("immune")
    m2 = run("immune", root=env.tmp / "small", target_nnz=3_000)
    i1, i2 = m1["identity"], m2["identity"]
    assert i1 == i2 and i1 == ex.read_identity("immune", base(env, "immune"))
    assert common.sha256_file(ex.paths("immune", base(env, "immune"))["meta"]) != \
        common.sha256_file(ex.paths("immune", env.tmp / "small" / "immune")["meta"])
    assert set(i1) == {"selection_sha256", "source_sha256", "counts_content_sha256", "cells_content_sha256",
                       "genes_content_sha256", "library_rule_sha256", "sha256"}
    assert i1["selection_sha256"] == m1["selection"]["selection_sha256"]
    for layer in ex.LAYERS:
        assert i1["counts_content_sha256"][layer] == m1["layers"][layer]["content_sha256"] == \
            E.content_sha256(ex.paths("immune", base(env, "immune"))[layer])
    monkeypatch.setattr(E, "_hook", crash_at("raw", "appended", 3))
    with pytest.raises(Boom):
        run("immune", root=env.tmp / "resumed")
    monkeypatch.setattr(E, "_hook", lambda *a: None)
    assert run("immune", root=env.tmp / "resumed", resume=True)["identity"] == i1
    p = run("lung", root=env.tmp / "part", layers=("raw",))["identity"]
    assert p["counts_content_sha256"]["decontx"] is None and p["counts_content_sha256"]["raw"]


def test_meta_records_the_git_state(env, monkeypatch):
    state = {"git_head": "abc123", "dirty": True, "dirty_sha256": "f" * 64}
    code = {"git_head": "abc123", "dirty_code": False, "code_sha256": "", "run_id": "r1"}
    monkeypatch.setattr(common, "git_state", lambda: dict(state))
    monkeypatch.setattr(common, "stage_code_state", lambda: dict(code))
    m = run("kidney")
    assert m["git"] == state and ex.read_meta("kidney", base(env, "kidney"))["git"] == state
    assert m["code_state"] == code and ex.read_meta("kidney", base(env, "kidney"))["code_state"] == code
    assert m["library"]["definition"] == common.PRESPECIFIED["shared"]["library_genes"]


def code_state(tag: str, **kw) -> dict:
    return {"git_head": tag * 40, "dirty_code": False, "code_sha256": "", "run_id": f"run_{tag}", **kw}


def use_code(monkeypatch, tag: str) -> dict:
    """common.stage_code_state returns code_state(tag) from now on; returns it."""
    monkeypatch.setattr(common, "stage_code_state", lambda: code_state(tag))
    return code_state(tag)


def test_code_state_enters_no_identity_selection_or_reuse_check(env, monkeypatch, capsys):
    """Other code (code_state) and another whole-tree state (git) rewrite the records only: the identity, the
    selection and the reuse of the complete layers are unchanged, and a reused layer keeps the code that wrote
    it while the top-level records name the latest run."""
    a = use_code(monkeypatch, "a")
    m1 = run("kidney")
    capsys.readouterr()
    code = {"git_head": "b" * 40, "dirty_code": True, "code_sha256": "c" * 64, "run_id": "r2"}
    monkeypatch.setattr(common, "stage_code_state", lambda: dict(code))
    monkeypatch.setattr(common, "git_state", lambda: {"git_head": "b" * 40, "dirty": True, "dirty_sha256": "d" * 64})
    m2 = run("kidney")
    out = capsys.readouterr().out
    assert m2["code_state"] == code != m1["code_state"] and m2["git"] != m1["git"] and m2["git_head"] == "b" * 40
    assert m2["identity"] == m1["identity"] == ex.read_identity("kidney", base(env, "kidney"))
    assert m2["selection"] == m1["selection"] and m2["outputs"] == m1["outputs"]
    assert "kidney decontx: complete, skipped" in out and "kidney raw: complete, skipped" in out
    assert "recomputed" not in out and "removing" not in out
    for layer in ex.LAYERS:
        assert m2["layers"][layer]["finished"] == m1["layers"][layer]["finished"]          # not streamed again
        assert m2["layers"][layer]["code_state"] == m1["layers"][layer]["code_state"] == a   # ... by code a
        assert "resumed_code_states" not in m2["layers"][layer]
    assert m2["qc_pass"]["code_state"] == m1["qc_pass"]["code_state"] == a                   # the cached QC pass
    assert not {"code_state", "git", "previous_run"} & set(m2["identity"])


def test_rerun_records_the_code_of_each_layer_and_library_column(env, monkeypatch, capsys):
    """A library column recomputed by a rerun records the rerun's code next to the layer's own; a layer streamed
    again (--force) records the code that streamed it, the other layer keeps its writer."""
    a = use_code(monkeypatch, "a")
    run("kidney")
    b = use_code(monkeypatch, "b")
    try:
        monkeypatch.setitem(common.PRESPECIFIED["shared"], "dominant_gene_regex", no_rp_regex())
        ex._dominant_patterns.cache_clear()
        capsys.readouterr()
        m2 = run("kidney")
        assert capsys.readouterr().out.count("recomputed from the count file") == 2
        for layer in ex.LAYERS:
            assert m2["layers"][layer]["code_state"] == a and m2["layers"][layer]["library_recomputed"]["code_state"] == b
        c = use_code(monkeypatch, "c")
        m3 = run("kidney", layers=("raw",), force=True)
        assert m3["layers"]["raw"]["code_state"] == c and "library_recomputed" not in m3["layers"]["raw"]
        assert m3["layers"]["decontx"]["code_state"] == a and m3["layers"]["decontx"]["library_recomputed"]["code_state"] == b
        assert m3["qc_pass"]["code_state"] == c and m3["code_state"] == c                     # --force redoes QC
        assert m3["identity"] == m2["identity"]
    finally:
        monkeypatch.undo()
        ex._dominant_patterns.cache_clear()


def test_items_written_before_the_code_records_keep_the_previous_run(env, monkeypatch):
    """The S1 extracts: count files, meta layers and the QC cache without a code state, a meta with git_head only.
    The first rerun attributes the reused items to the run that left the meta (previous_run), later reruns keep it."""
    use_code(monkeypatch, "a")
    m1 = run("kidney")
    P = ex.paths("kidney", base(env, "kidney"))
    meta = json.loads(P["meta"].read_text())
    for k in ("git", "code_state"):
        del meta[k]
    meta["git_head"] = "5" * 40
    for layer in ex.LAYERS:
        del meta["layers"][layer]["code_state"]
    del meta["qc_pass"]["code_state"]
    P["meta"].write_text(json.dumps(meta))
    qc = base(env, "kidney") / "_work" / "qc_decontx.h5"
    with h5py.File(qc, "r+") as h:
        info = json.loads(h.attrs["info"])
        del info["code_state"]
        h.attrs["info"] = json.dumps(info)
    s1 = {"git_head": "5" * 40, "git": None, "code_state": None}
    for tag in ("b", "c"):
        t = use_code(monkeypatch, tag)
        m = run("kidney")
        assert m["code_state"] == t and m["identity"] == m1["identity"]
        for rec in [m["layers"][l] for l in ex.LAYERS] + [m["qc_pass"]]:
            assert rec["code_state"] is None and rec["previous_run"] == s1, tag
    P["meta"].unlink()                                    # no meta: the reused QC cache has no previous run
    d = use_code(monkeypatch, "d")
    m = run("kidney")
    assert m["qc_pass"]["code_state"] is None and m["qc_pass"]["previous_run"] is None
    assert all(m["layers"][l]["code_state"] == d and "previous_run" not in m["layers"][l] for l in ex.LAYERS)
    assert m["identity"] == m1["identity"]


def test_resumed_passes_record_the_code_of_every_run_that_wrote_them(env, monkeypatch):
    """The checkpoints list the code of the interrupted runs (outside the ident they are checked on), and the
    completed pass records them: QC interrupted under a and resumed under b; raw interrupted under b and c."""
    use_code(monkeypatch, "a")
    monkeypatch.setattr(E, "_hook", crash_at("qc", "checkpoint", 4))
    with pytest.raises(Boom):
        run("immune")
    b = use_code(monkeypatch, "b")
    monkeypatch.setattr(E, "_hook", crash_at("raw", "checkpoint", 3))
    with pytest.raises(Boom):
        run("immune", resume=True)
    ck = json.loads((base(env, "immune") / "_work" / "checkpoint_raw.json").read_text())
    assert ck["code_states"] == [b]
    c = use_code(monkeypatch, "c")
    with pytest.raises(Boom):
        run("immune", resume=True)
    d = use_code(monkeypatch, "d")
    monkeypatch.setattr(E, "_hook", lambda *a: None)
    m = run("immune", resume=True)
    assert m["qc_pass"]["code_state"] == b and m["qc_pass"]["resumed_code_states"] == [code_state("a")]
    assert m["layers"]["decontx"]["code_state"] == b and "resumed_code_states" not in m["layers"]["decontx"]
    assert m["layers"]["raw"]["code_state"] == d and m["layers"]["raw"]["resumed_code_states"] == [b, c]
    assert m["code_state"] == d and m["status"] == "complete"


def test_git_records_are_taken_once_before_any_source_pass(env, monkeypatch):
    calls = []

    def code():
        calls.append("code")
        return code_state("f", run_id=f"call{len(calls)}")
    monkeypatch.setattr(common, "stage_code_state", code)
    monkeypatch.setattr(common, "git_state", lambda: calls.append("git") or {"git_head": "f" * 40, "dirty": False,
                                                                             "dirty_sha256": ""})
    orig = E.source_check
    seen = []
    monkeypatch.setattr(E, "source_check", lambda *a, **k: (seen.append(list(calls)), orig(*a, **k))[1])
    m = run("kidney")
    assert seen == [["git", "code"]] and calls == ["git", "code"]
    assert m["code_state"]["run_id"] == "call2" and m["git_head"] == "f" * 40
    assert all(m["layers"][l]["code_state"]["run_id"] == "call2" for l in ex.LAYERS)


def test_cross_extract_dedup_records_every_pair_and_raises_on_overlap(tmp_path, monkeypatch):
    code = {"git_head": "abc123", "dirty_code": True, "code_sha256": "c" * 64, "run_id": ""}
    monkeypatch.setattr(common, "stage_code_state", lambda: dict(code))
    root = tmp_path / "x"
    for d, ids in (("immune", ["a", "b", "c"]), ("lung", ["d"]), ("kidney", ["e", "f"])):
        (root / d).mkdir(parents=True)
        pd.DataFrame({"observation_joinid": ids}).to_parquet(root / d / "cells.parquet", index=False)
    r = E.cross_extract_dedup(root)
    assert r["ok"] and r["n_cells"] == {"immune": 3, "lung": 1, "kidney": 2} and not any(r["intersections"].values())
    assert r["code_state"] == code and set(r["git"]) == {"git_head", "dirty", "dirty_sha256"}
    pd.DataFrame({"observation_joinid": ["e", "z"]}).to_parquet(root / "lung" / "cells.parquet", index=False)
    with pytest.raises(E.DedupError, match="share"):
        E.cross_extract_dedup(root)
    rec = json.loads((root / E.CROSS_DEDUP_FILE).read_text())
    assert not rec["ok"] and rec["intersections"]["lung|kidney"] == 1 and rec["code_state"] == code


# ----------------------------------------------------------------------------
# Per-dataset extraction rule (PRESPECIFIED extract_cells_by_dataset: kidney uncapped)
# ----------------------------------------------------------------------------


def test_extraction_rule_by_dataset(monkeypatch):
    assert E.extraction_uncapped("kidney") and E.params("kidney")["extract_uncapped"]
    for d in ("immune", "lung", "immune_subset_20000"):
        assert not E.extraction_uncapped(d) and not E.params(d)["extract_uncapped"]
    monkeypatch.setitem(common.PRESPECIFIED["shared"], "extract_cells_by_dataset", {"kidney": "a cap of 2000"})
    with pytest.raises(ValueError, match="extract_cells_by_dataset"):
        E.params("kidney")
    monkeypatch.setitem(common.PRESPECIFIED["shared"], "extract_cells_by_dataset", {})
    assert not E.extraction_uncapped("kidney")


def test_per_dataset_rule_changes_only_kidney(env, monkeypatch):
    small = {"block_cap": 30, "block_cap_sensitivity": 60}               # caps that bind on the kidney fixture
    with_key = {d: E.dry_run(d, prm={**E.params(d), **(small if d == "kidney" else {})}) for d in E.ALL}
    monkeypatch.delitem(common.PRESPECIFIED["shared"], "extract_cells_by_dataset")
    without = {d: E.dry_run(d, prm={**E.params(d), **(small if d == "kidney" else {})}) for d in E.ALL}
    for d in ("immune", "lung"):
        assert with_key[d]["selection"] == without[d]["selection"], d
        assert with_key[d]["selection"]["extraction_cap"] == 1000
    k1, k0 = with_key["kidney"]["selection"], without["kidney"]["selection"]
    assert k1["selection_sha256"] != k0["selection_sha256"] and k1["n_cells"] > k0["n_cells"]
    assert k1["extraction_cap"] is None and k0["extraction_cap"] == 60 and k1["n_in_cap"] == k0["n_in_cap"]


def test_uncapped_kidney_extracts_every_qc_cell_with_nested_caps(env):
    prm = {**E.params("kidney"), "block_cap": 30, "block_cap_sensitivity": 60}
    meta = run("kidney", prm=prm)
    cells = ex.read_cells("kidney", base(env, "kidney"))
    exp = expected(env.fx["kidney"], "kidney")
    assert cells["source_row"].tolist() == np.flatnonzero(exp["in_set"]).tolist()   # every QC cell, eligible blocks
    assert not exp["lineage"].any() and (exp["in_set"] == exp["qc"] & exp["eligible"]).all()
    for b, g in cells.groupby("block_id"):
        n = g["block_n_qc"].iloc[0]
        assert sorted(g["cap_rank"]) == list(range(n)) and g["block_eligible"].all(), b
        assert (g["in_cap"] == (g["cap_rank"] < 30)).all()
    assert (cells["cap_rank"] >= 60).any() and meta["selection"]["extraction_cap"] is None
    blocks = pd.read_parquet(base(env, "kidney") / "blocks.parquet")
    el = blocks[blocks["eligible"]]
    assert (el["n_extracted"] == el["n_qc"]).all() and (el["n_in_cap"] == el["n_qc"].clip(upper=30)).all()
    assert all(v["capped_at_sensitivity"] == 0 for v in meta["selection"]["blocks"].values())
    # the same cap ranks as under the shared cap: the shared-cap extraction is the subset cap_rank < 60
    capped = run("kidney", root=env.tmp / "capped", prm={**prm, "extract_uncapped": False})
    c0 = ex.read_cells("kidney", env.tmp / "capped" / "kidney")
    sub = cells[cells["cap_rank"] < 60].reset_index(drop=True)
    assert sub["source_row"].tolist() == c0["source_row"].tolist() and sub["cap_rank"].tolist() == c0["cap_rank"].tolist()
    assert sub["in_cap"].tolist() == c0["in_cap"].tolist() and capped["selection"]["extraction_cap"] == 60
    X = ex.read_counts("kidney", "decontx", base=base(env, "kidney"))
    assert X.shape[0] == len(cells) and meta["verify"]["ok"]


# ----------------------------------------------------------------------------
# Dry run and CLI
# ----------------------------------------------------------------------------


def test_dry_run_writes_nothing_and_matches_the_full_run(env):
    d = E.dry_run("immune")
    assert not env.root.exists()
    assert d["qc_mode"].startswith("approx")
    s = {r["step"]: r["total"] for r in d["selection"]["steps"]}
    assert s["excluded_states_dropped"] == 1724 and s["qc_passed"] == 1724 - 7    # library criterion not applied
    assert set(d["design_for_g1"]) == {"block_key_comparison", "broad_class_coverage"}
    meta = run("immune")
    d2 = E.dry_run("immune")
    assert d2["qc_mode"].startswith("exact")
    assert d2["selection"]["steps"] == meta["selection"]["steps"]
    assert d2["selection"]["selection_sha256"] == meta["selection"]["selection_sha256"]
    assert d2["design_for_g1"] == meta["design_for_g1"]


def test_cli_all_runs_the_three_analysis_datasets(env, monkeypatch, capsys):
    assert E.main(["all", "--dry-run", "--json", str(env.tmp / "dry.json")]) == 0
    rep = json.loads((env.tmp / "dry.json").read_text())
    assert set(rep) == {"immune", "lung", "kidney", "candidate_joinid_overlaps"}
    assert not any(rep["candidate_joinid_overlaps"].values())
    monkeypatch.delenv("SAGMB_RUN_ID", raising=False)
    monkeypatch.setattr(common, "machine_status", lambda *a, **k: {"ok": False, "load1": 60.0, "max_load": 8.0,
                                                                  "free_gb": 20.0, "min_free_gb": 8.0})
    assert E.main(["kidney", "--min-free-gb", "0"]) == E.BUSY_EXIT
    assert not env.root.exists()
    monkeypatch.setenv("SAGMB_RUN_ID", "test")             # reproduce_all has applied its own guard
    # ... and passes the code state at the start of the stage run (reproduce_all.git_env)
    for k, v in (("SAGMB_GIT_HEAD", "e" * 40), ("SAGMB_GIT_DIRTY_CODE", "0"), ("SAGMB_GIT_CODE_SHA256", "")):
        monkeypatch.setenv(k, v)
    code = {"git_head": "e" * 40, "dirty_code": False, "code_sha256": "", "run_id": "test"}
    calls, cs0, gs0 = [], common.stage_code_state, common.git_state      # taken once for the whole stage
    monkeypatch.setattr(common, "stage_code_state", lambda: calls.append("code") or cs0())
    monkeypatch.setattr(common, "git_state", lambda: calls.append("git") or gs0())
    assert E.main(["all", "--min-free-gb", "0", "--target-nnz", str(NNZ)]) == 0
    assert calls == ["git", "code"]
    assert sorted(p.name for p in env.root.iterdir()) == [E.CROSS_DEDUP_FILE, "immune", "kidney", "lung"]
    cx = json.loads((env.root / E.CROSS_DEDUP_FILE).read_text())
    assert cx["ok"] and cx["intersections"] == {"immune|lung": 0, "immune|kidney": 0, "lung|kidney": 0}
    assert cx["not_present"] == [] and set(cx["git"]) == {"git_head", "dirty", "dirty_sha256"}
    assert cx["code_state"] == code
    metas = [ex.read_meta(d, base(env, d)) for d in E.ALL]
    assert all(m["code_state"] == code and m["git"] == cx["git"] for m in metas)
    assert all(m["layers"][l]["code_state"] == code for m in metas for l in ex.LAYERS)
    assert ex.read_meta("immune", base(env, "immune"))["dedup"]["checked_against"] == {}   # extracted first
    assert E.main(["kidney", "--verify-only", "--verify", "20"]) == 0
    assert "kidney: complete" in capsys.readouterr().out


def test_row_blocks_cover_the_rows():
    indptr = np.r_[0, np.cumsum([5, 0, 3, 50, 2, 2, 2, 9, 1])]
    for start in (0, 2, 8):
        bl = E.row_blocks(indptr, start, 6)
        assert bl[0][0] == start and bl[-1][1] == 9
        assert all(b > a for a, b in bl) and all(bl[i][1] == bl[i + 1][0] for i in range(len(bl) - 1))
    assert E.row_blocks(indptr, 9, 6) == []
    assert E._span(np.array([0, 0, 1, 0, 1, 0], bool), 1, 6) == (2, 5) and E._span(np.zeros(4, bool), 0, 4) is None


# ----------------------------------------------------------------------------
# Outcome blindness (plan section 4): no two-gene statistic in this stage
# ----------------------------------------------------------------------------
FORBIDDEN = re.compile(r"corrcoef|spearman|pearson|kendall|np\.cov|\.cov\(|\.corr\(|\.T\s*@|@\s*\w+\.T|\.T\.dot|"
                       r"coexpr|co_detect|codetect|lead_lag|motif|unitstats|blockstats|"
                       r"sagmb\.(leadlag|motifs|cond|assoc)|from \.\.(leadlag|motifs|cond|assoc)", re.IGNORECASE)


def test_extract_source_has_no_two_gene_statistic():
    src = inspect.getsource(E)
    code = "\n".join(line.split("#")[0] for line in src.splitlines())
    doc = E.__doc__ or ""
    hits = [m.group(0) for m in FORBIDDEN.finditer(code.replace(doc, ""))]
    assert hits == [], hits


def test_outputs_hold_only_marginal_and_design_quantities(env):
    meta = run("immune")
    P = ex.paths("immune", base(env, "immune"))
    assert list(pd.read_parquet(P["cells"]).columns) == ex.CELL_COLUMNS
    assert list(pd.read_parquet(P["genes"]).columns) == ex.GENE_COLUMNS
    assert list(pd.read_parquet(P["dir"] / "blocks.parquet").columns) == E.BLOCK_COLUMNS
    with h5py.File(P["dir"] / "_work" / "qc_decontx.h5", "r") as h:
        assert set(h.keys()) == {"lib", "ngenes"}
    for layer in ex.LAYERS:
        with h5py.File(P[layer], "r") as h:
            assert set(h.keys()) == {"indptr", "indices", "data"}
    assert not FORBIDDEN.search(json.dumps(meta))


# ----------------------------------------------------------------------------
# Real data (obs and indptr only)
# ----------------------------------------------------------------------------


@pytest.mark.data
def test_real_kidney_dry_run():
    p = common.TS_H5AD["kidney"]
    if not p.exists():
        pytest.skip(f"{p} not present")
    d = E.dry_run("kidney")
    s = {r["step"]: r for r in d["selection"]["steps"]}
    with h5py.File(p, "r") as f:
        obs = E.read_obs(f)
    non_immune_3p = int(((obs["assay"] == hf.V3) & (obs["compartment"] != "Immune")).sum())
    assert s["source"]["total"] == 11376 and s["source"]["5p"] == 0
    assert s["compartment_rule"]["total"] == non_immune_3p < s["assay_extracted"]["total"]
    assert s["extracted"]["total"] <= s["extraction_set"]["total"] <= s["qc_passed"]["total"]
    assert d["genes"]["n_protein_coding"] == 20017


@pytest.mark.data
def test_real_kidney_log_scale_check():
    p = common.TS_H5AD["kidney"]
    if not p.exists():
        pytest.skip(f"{p} not present")
    prm = E.params("kidney")
    with h5py.File(p, "r") as f:
        n_var = int(f["var"]["_index"].shape[0])
        ip = f[prm["layers"]["decontx"]]["indptr"][:]
        ok = np.flatnonzero(np.diff(ip) >= 200)
        rows = np.sort(common.rng("test.extract.kidney_log_check").choice(ok, size=100, replace=False))
        r = E.log_scale_check(f, rows, prm, n_var)
    assert r["ok"] and r["p99_abs_diff"] <= common.PRESPECIFIED["shared"]["log_check_tolerance_p99"]
    assert r["n_pattern_mismatch"] == 0 and r["n_entries"] > 100_000


def test_decision_rows_of_the_module_are_valid():
    from sagmb import decisions, decisions_extract
    rows = decisions_extract.rows()
    df = pd.DataFrame([dict(module="extract", **r) for r in rows])[decisions.COLUMNS]
    assert decisions.validate(df) == []
    assert all(r["id"].startswith("extract_") for r in rows)
    sup = {r["id"] for r in rows if r["status"] == "superseded"}
    assert sup == {f"{i}~s1" for i in decisions_extract.SUPERSEDED}
    assert all(r["status"] == "module_design" for r in rows if r["id"] not in sup)
    cur = {r["id"]: r for r in rows if r["status"] == "module_design"}
    assert set(decisions_extract.SUPERSEDED) <= set(cur)            # each superseded row has its replacement
    for i in ("extract_dominant_classes", "extract_kidney_uncapped", "extract_block_key", "extract_cap_rank",
              "extract_broad_class_sensitivity"):
        assert cur[i]["date"] == "2026-10-27" and decisions_extract.POST_LOOK in cur[i]["note"]
    assert "cond.unit_statistic at F1" in cur["extract_block_key"]["note"]
    assert {"extract_library_rerun", "extract_identity", "extract_git_state", "extract_cross_dedup"} <= set(cur)
    assert {"extract_lib_nondom_check", "extract_checkpoints"} <= set(cur)
    assert not any("pending" in r["note"] for r in cur.values())     # every G1 choice is recorded as made
    assert "library-rule hash" in cur["extract_checkpoints"]["item"]
