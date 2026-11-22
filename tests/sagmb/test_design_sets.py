"""Tests of the edge-set membership lists and edge-state blocks (``sagmb.data.design_sets``).

* a hand-made design written in the layout of the marginals outputs, with the member lists, eligible states, donors
  and passing blocks worked out by hand: the J_min ladder (6, 5, 4 and 3 pairs at 5, 8, 12 and 16 donors), the
  same-block rule, U_k membership, ineligible and 10x 5' blocks, a state below the regime rule, and the lung rule;
* a random design against a brute-force loop over pairs, states, donors and blocks;
* the counts against ``marginals.edge_set_rows`` on the same files (the function that wrote the design table), the
  stored files read back, and the command line;
* ``-m data``: the real stored inputs against every count of ``design_edge_sets.csv`` and the values that the keys
  ``shared.edge_sets``, ``sim.cond_s4b`` and ``cond.j_min_rule`` print (one-gene and design quantities only).

``write_dataset`` and ``write_tables`` are also used by the tests of ``sagmb.sim.cond.inputs``.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_design_sets.py`` (``-m data`` for the real inputs)
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from sagmb import common
from sagmb.data import design_sets as ds
from sagmb.data import marginals as mg
from sagmb.data import states as st

CAP = int(common.PRESPECIFIED["shared"]["block_cap"])
MIN_CELLS = int(common.PRESPECIFIED["shared"]["block_min_cells"])
# symbol, Ensembl number (the list order is by id, not by column), TF, gene class
GENES = [("G1", 10, False, ""), ("TFA", 5, True, ""), ("G2", 3, False, ""), ("G3", 12, False, ""),
         ("TFB", 2, True, ""), ("G4", 7, False, ""), ("G5", 1, False, ""), ("GLOW", 9, False, ""),
         ("GX", 4, False, "rp"), ("GN", 8, False, "")]
REF = pd.DataFrame([("TFA", "G1"), ("TFA", "G2"), ("TFA", "G3"), ("TFA", "G4"), ("TFA", "GLOW"), ("TFA", "TFB"),
                    ("TFB", "G5"), ("TFA", "GX"), ("GN", "G1"), ("TFA", "TFA"), ("NOPE", "G1"), ("TFA", "G1")],
                   columns=["tf_symbol", "target_symbol"])
D = [f"D{i:02d}" for i in range(17)]


def gene_table(genes=GENES) -> pd.DataFrame:
    return pd.DataFrame({"col": np.arange(len(genes)), "source_col": np.arange(len(genes)),
                         "ensembl_id": [f"ENSG{n:011d}" for _, n, _, _ in genes], "symbol": [g[0] for g in genes],
                         "feature_name": [g[0] for g in genes], "gene_class": [g[3] for g in genes],
                         "is_tf": [g[2] for g in genes]})


def eid(symbol: str) -> str:
    return f"ENSG{dict((g[0], g[1]) for g in GENES)[symbol]:011d}"


def write_dataset(root: Path, dataset: str, spec: list[tuple], genes: pd.DataFrame, frac, seed: int = 0) -> dict:
    """Write ``root/marginals/<dataset>/`` (blocks, genes, dataset_genes, state_genes, block_sums.h5) and
    ``root/pinned/<dataset>/cells_design.parquet`` in the layout of the stored files.

    ``spec``: (donor, tissue, cell_type, state, stratum, n_qc) per label block; ``frac(block, symbol)`` the share of
    the block's in-cap cells in which the gene is detected (block: the dict of its columns).  Libraries and 10X
    runs of the in-cap cells are drawn with ``seed``.  Returns the frames and arrays written.
    """
    rng = np.random.default_rng(seed)
    b = pd.DataFrame(spec, columns=["donor_id", "tissue_in_publication", "cell_type", "state", "stratum", "n_qc"])
    b["block_id"] = b["donor_id"] + "|" + b["tissue_in_publication"] + "|" + b["cell_type"] + "|" + b["stratum"]
    b["eligible"] = b["n_qc"] >= MIN_CELLS
    b["n_extracted"] = np.minimum(b["n_qc"], 2 * CAP)
    b["n_in_cap"] = np.minimum(b["n_qc"], CAP)
    b["_inel"] = ~b["eligible"]
    b = b.sort_values(["stratum", "state", "_inel", "donor_id", "tissue_in_publication", "block_id"],
                      kind="mergesort").drop(columns="_inel").reset_index(drop=True)
    b.insert(0, "row", np.arange(len(b)))
    b["lineage"] = ""
    el = st.regime_eligibility(b, dataset)
    b["regime_eligible"] = b["state"].isin(set(el.loc[el["eligible"].astype(bool), "state"]))
    cells, n_runs = [], []
    for r in b.itertuples():
        n, k = int(r.n_in_cap), int(rng.integers(1, 4))
        run = np.sort(rng.integers(0, k, n))
        lib = np.maximum(np.rint(np.exp(rng.normal(8.0 + 0.3 * rng.normal(), 0.5, n))), 50).astype(np.int64)
        extra = rng.integers(0, 200, n)
        cells.append(pd.DataFrame({
            "donor_id": r.donor_id, "block_id": r.block_id,
            "10X_run": [f"{r.donor_id}_{r.tissue_in_publication}_run{i}" for i in run], "in_cap": True,
            "cap_rank": rng.permutation(n), "lineage_state": False, "lib_decontx_nondom": lib,
            "lib_raw_nondom": lib + extra, "lib_decontx_all": lib + rng.integers(1, 3000, n),
            "lib_raw_all": lib + extra + 3000}))
        n_runs.append(len(set(run)))
    b["n_10X_runs"] = n_runs
    cells = pd.concat(cells, ignore_index=True)
    cells.insert(0, "row", np.arange(len(cells)))
    blocks = b[mg.BLOCK_INDEX_COLUMNS]
    nz = np.array([[int(round(frac(r._asdict(), s) * r.n_in_cap)) for s in genes["symbol"]]
                   for r in blocks.itertuples(index=False)], dtype=np.int32)
    loglib = np.log(cells["lib_decontx_nondom"].to_numpy(float))
    code = cells["block_id"].map(dict(zip(blocks["block_id"], blocks["row"]))).to_numpy()
    po = mg.paths(dataset, root / "marginals")
    po["dir"].mkdir(parents=True, exist_ok=True)
    with h5py.File(po["sums"], "w") as h:
        g = h.create_group(mg.primary_group())
        g.create_dataset("n_cells", data=blocks["n_in_cap"].to_numpy(np.int32))
        g.create_dataset("n_nonzero", data=nz)
        g.create_dataset("sum_loglib", data=np.bincount(code, weights=loglib, minlength=len(blocks)))
        g.create_dataset("sumsq_loglib", data=np.bincount(code, weights=loglib ** 2, minlength=len(blocks)))
        h.attrs["complete"] = True
    excluded = genes["gene_class"].isin(common.PRESPECIFIED["shared"]["universe_excluded_classes"]).to_numpy()
    analysis = set(mg.analysis_states(el, dataset))
    sg, in_u = [], {t: np.zeros(len(genes), dtype=bool) for t in mg.thresholds()}
    elb = blocks[blocks["eligible"]]
    for k, ((stratum, state), bs) in enumerate(elb.groupby(["stratum", "state"], sort=True)):
        det = nz[bs["row"]].sum(axis=0) / bs["n_in_cap"].sum()
        df = genes[["col", "ensembl_id", "symbol"]].copy()
        df.insert(0, "state", state)
        df.insert(0, "stratum", stratum)
        df["detection"], df["mean_x"] = det, 1.5 * det
        df["R_hat"] = 0.9 - 0.07 * genes["col"].to_numpy() - 0.11 * k            # distinct, some negative
        for t in mg.thresholds():
            df[f"in_U_{mg.tlabel(t)}"] = (det >= t) & ~excluded if stratum == "3p" else pd.NA
            if stratum == "3p" and state in analysis:
                in_u[t] |= (det >= t) & ~excluded
        sg.append(df)
    dg = genes[["col", "ensembl_id", "symbol", "feature_name", "gene_class", "is_tf"]].copy()
    for t in mg.thresholds():
        dg[f"in_U_{mg.tlabel(t)}"] = in_u[t]
    blocks.to_parquet(po["blocks"], index=False)
    genes.to_parquet(po["genes"], index=False)
    dg.to_parquet(po["dataset_genes"], index=False)
    pd.concat(sg, ignore_index=True).to_parquet(po["state_genes"], index=False)
    (root / "pinned" / dataset).mkdir(parents=True, exist_ok=True)
    cells.to_parquet(root / "pinned" / dataset / "cells_design.parquet", index=False)
    return {"blocks": blocks, "cells": cells, "n_nonzero": nz, "genes": genes, "dataset_genes": dg,
            "eligibility": el, "analysis_states": sorted(analysis)}


def write_tables(root: Path, written: dict, ref: pd.DataFrame = REF) -> Path:
    """``root/tables``: design_edge_sets.csv from ``marginals.edge_set_rows`` on the written files, and
    design_libraries.csv and design_runs.csv from the written cells, as the marginals stage computes them."""
    tables = root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    edges, libs, runs = [], [], []
    for dataset, w in written.items():
        po = mg.paths(dataset, root / "marginals")
        edges.append(mg.edge_set_rows(po["sums"], w["blocks"], w["genes"], dataset, w["eligibility"],
                                      w["dataset_genes"], ref))
        b = w["blocks"].set_index("block_id")
        c = w["cells"].join(b[["state", "stratum", "eligible"]], on="block_id")
        c = c[c["eligible"]]
        for (stratum, state), d in c.groupby(["stratum", "state"], sort=True):
            lib = d["lib_decontx_nondom"].to_numpy(float)
            q, qf = np.quantile(lib, [.25, .5, .75]), np.quantile(1 - lib / d["lib_decontx_all"], [.25, .5, .75])
            libs.append({"dataset": dataset, "stratum": stratum, "state": state,
                         "regime_eligible": state in w["analysis_states"], "n_cells": len(d),
                         "lib_decontx_nondom_q25": q[0], "lib_decontx_nondom_median": q[1],
                         "lib_decontx_nondom_q75": q[2], "nonlibrary_fraction_q25": qf[0],
                         "nonlibrary_fraction_median": qf[1], "nonlibrary_fraction_q75": qf[2]})
        t = c.groupby(["block_id", "10X_run"], sort=True).size().rename("n_in_cap").reset_index()
        t = t.rename(columns={"10X_run": "run"}).join(b[["state", "stratum"]], on="block_id")
        t["dataset"] = dataset
        runs.append(t)
    pd.concat(edges, ignore_index=True).to_csv(tables / "design_edge_sets.csv", index=False)
    pd.DataFrame(libs).to_csv(tables / "design_libraries.csv", index=False, float_format="%.10g")
    pd.concat(runs, ignore_index=True).to_csv(tables / "design_runs.csv", index=False)
    return tables


# ----------------------------------------------------------------------------- the hand-made design
def immune_spec() -> list[tuple]:
    spec = [(d, "Blood", "X", "X", "3p", 100) for d in D[:16]]
    spec += [(D[16], "Blood", "X", "X", "3p", 30), (D[5], "Blood", "X", "X", "5p", 100)]     # not counted
    spec += [(d, "Blood", "Y", "Y", "3p", 100) for d in D[:9]]
    spec += [(d, "Spleen", "Y", "Y", "3p", 600 if d == D[0] else 120) for d in D[:9]]
    spec += [(d, "Blood", "Z", "Z", "3p", 100) for d in D] + [(D[0], "Blood", "Z naive", "Z", "3p", 700)]
    spec += [(d, "Blood", "W", "W", "3p", 100) for d in D[:6]]                               # 6 donors: no regime
    return spec


def immune_frac(b: dict, gene: str) -> float:
    """Detected share of a gene in a block: 0.5 or 0.6 where it passes block detection, 0 where it fails."""
    i, state, spleen = int(b["donor_id"][1:]), b["state"], b["tissue_in_publication"] == "Spleen"
    if gene in ("TFA", "GN", "GX", "G1") or state == "W":
        return 0.6
    if gene == "TFB":
        return 0.0 if state == "Y" and spleen else 0.6
    if gene == "G5":
        return 0.5 if state != "Y" or spleen else 0.0
    if gene == "GLOW":
        return {"X": 0.06, "Y": 0.0, "Z": 0.5}[state]          # passes block detection in X, below U_X
    if gene == "G2":
        return 0.5 if (state == "X" and i < 12) or (state == "Y" and i < 8 and not spleen) \
            or (state == "Z" and i < 16) else 0.0
    if gene == "G3":
        return 0.5 if (state == "X" and i < 7) or (state == "Y" and i < 5 and spleen) or (state == "Z" and i < 3) \
            else 0.0
    if gene == "G4":                                           # X: 4 donors + the ineligible and the 5' block
        return 0.5 if state != "X" or i < 4 or i == 16 or b["stratum"] == "5p" else 0.0
    raise KeyError(gene)


def lung_spec() -> list[tuple]:
    d4 = ["L1", "L2", "L3", "L4"]
    return ([(d, "Lung", s, s, "3p", 80) for s in "PQR" for d in d4]
            + [(d, "Lung", "S", "S", "3p", 80) for d in d4[:3]])


def lung_frac(b: dict, gene: str) -> float:
    i, state = int(b["donor_id"][1:]), b["state"]
    if gene == "G2":
        return 0.0 if state == "Q" and i == 4 else 0.5         # P and R with all 4 donors: a lung pair
    if gene == "G3":
        return 0.0 if state in "QR" and i == 1 else 0.5        # only P with all 4 donors: not a pair
    return 0.5


@pytest.fixture(scope="module")
def design(tmp_path_factory):
    root = tmp_path_factory.mktemp("design")
    written = {"immune": write_dataset(root, "immune", immune_spec(), gene_table(), immune_frac, seed=1),
               "lung": write_dataset(root, "lung", lung_spec(), gene_table(), lung_frac, seed=2)}
    tables = write_tables(root, written)
    sets = {d: ds.build_sets(d, root / "marginals", REF) for d in ds.DATASETS}
    return {"root": root, "written": written, "tables": tables, "sets": sets}


def pairs_of(s: ds.EdgeSets, sel) -> list[tuple]:
    sym = {eid(g[0]): g[0] for g in GENES}
    return [(sym[a], sym[b]) for a, b in zip(s.tf[sel], s.target[sel])]


def test_e_ref_and_the_j_min_ladder(design):
    s = design["sets"]["immune"]
    # sorted by the Ensembl id of the TF (TFB = 2 before TFA = 5), then of the target
    assert pairs_of(s, slice(None)) == [("TFB", "G5"), ("TFA", "TFB"), ("TFA", "G2"), ("TFA", "G4"),
                                        ("TFA", "GLOW"), ("TFA", "G1"), ("TFA", "G3")]
    assert s.states == ("X", "Y", "Z") and s.thresholds == (5, 8, 12, 16)
    ladder = {j: set(pairs_of(s, s.members(j))) for j in s.thresholds}
    assert ladder[5] == {("TFA", "G1"), ("TFA", "G2"), ("TFA", "G3"), ("TFA", "G4"), ("TFA", "TFB"), ("TFB", "G5")}
    assert ladder[8] == ladder[5] - {("TFA", "G3")}
    assert ladder[12] == ladder[8] - {("TFA", "G4")}
    assert ladder[16] == {("TFA", "G1"), ("TFA", "TFB"), ("TFB", "G5")}
    assert set(pairs_of(s, s.members(5, 1))) == ladder[5] | {("TFA", "GLOW")}      # one state: not in E1
    with pytest.raises(ValueError):
        s.members(4)                                                               # below 5 donors nothing is held


def test_eligible_states_donors_and_blocks(design):
    s = design["sets"]["immune"]
    es = {(a, b, s.states[k]): i for i, ((a, b), k) in enumerate(zip(pairs_of(s, s.es_edge), s.es_state))}
    donors = {k: int(s.es_donors[i]) for k, i in es.items()}
    assert donors == {
        ("TFA", "G1", "X"): 16, ("TFA", "G1", "Y"): 9, ("TFA", "G1", "Z"): 17,
        ("TFA", "G2", "X"): 12, ("TFA", "G2", "Y"): 8, ("TFA", "G2", "Z"): 16,
        ("TFA", "G3", "X"): 7, ("TFA", "G3", "Y"): 5,                    # Z: 3 donors
        ("TFA", "G4", "Y"): 9, ("TFA", "G4", "Z"): 17,                   # X: 4 donors (ineligible and 5' not counted)
        ("TFA", "TFB", "X"): 16, ("TFA", "TFB", "Y"): 9, ("TFA", "TFB", "Z"): 17,
        ("TFB", "G5", "X"): 16, ("TFB", "G5", "Z"): 17,                  # Y: never in the same block
        ("TFA", "GLOW", "Z"): 17}                                        # X: 16 donors pass, but GLOW is not in U_X
    assert np.array_equal(s.es_edge, np.sort(s.es_edge)) and len(s.es_ptr) == len(s.es_edge) + 1
    bid = s.blocks.set_index("block")["block_id"]
    assert sorted(bid[s.blocks_of(es["TFA", "G3", "Y"])]) == [f"{d}|Spleen|Y|3p" for d in D[:5]]
    assert s.donors_of(es["TFA", "G2", "Y"]) == D[:8]
    assert sorted(bid[s.blocks_of(es["TFA", "G2", "Y"])]) == [f"{d}|Blood|Y|3p" for d in D[:8]]
    z = bid[s.blocks_of(es["TFA", "G1", "Z"])]
    assert len(z) == 18 and "D00|Blood|Z naive|3p" in set(z) and s.donors_of(es["TFA", "G1", "Z"]) == D
    assert len(s.blocks) == 16 + 18 + 18 and set(s.blocks["state"]) == {"X", "Y", "Z"}
    unit = s.blocks.set_index("block_id")["unit"]
    assert unit["D00|Blood|Z naive|3p"] == unit["D00|Blood|Z|3p"] == "D00|Blood|Z"
    assert not s.blocks["block_id"].str.endswith("5p").any() and "D16|Blood|X|3p" not in set(s.blocks["block_id"])


def test_lung_rule(design):
    s = design["sets"]["lung"]
    assert s.thresholds == (4,) and s.states == ("P", "Q", "R")              # S has 3 donors
    assert set(pairs_of(s, s.members(4))) == {("TFA", "G1"), ("TFA", "G2"), ("TFA", "G4"), ("TFA", "GLOW"),
                                              ("TFA", "TFB"), ("TFB", "G5")}
    n = dict(zip(pairs_of(s, slice(None)), s.n_states(4)))
    assert n["TFA", "G1"] == 3 and n["TFA", "G2"] == 2 and n["TFA", "G3"] == 1
    assert (s.es_donors == 4).all()                                          # 3 of 4 donors is not stored


def test_membership_list(design):
    m = ds.membership(design["sets"])
    assert list(m.columns) == ["dataset", "set", "j_min", "lineage", "tf", "target"] and (m["lineage"] == "").all()
    size = m.groupby(["dataset", "set", "j_min"], dropna=False).size().to_dict()
    assert {(k[0], k[1], None if pd.isna(k[2]) else int(k[2])): v for k, v in size.items()} == {
        ("immune", "E_ref", None): 7, ("immune", "E1", 5): 6, ("immune", "E1", 8): 5, ("immune", "E1", 12): 4,
        ("immune", "E1", 16): 3, ("lung", "E_ref", None): 7, ("lung", "lung_pairs", None): 6}
    e16 = m[(m["set"] == "E1") & (m["j_min"] == 16)]
    assert list(zip(e16["tf"], e16["target"])) == [(eid("TFB"), eid("G5")), (eid("TFA"), eid("TFB")),
                                                   (eid("TFA"), eid("G1"))]
    assert not m.duplicated().any() and (m["tf"] != m["target"]).all()


def test_counts_equal_the_marginals_edge_set_table(design):
    """The design table of the fixture is written by marginals.edge_set_rows on the same files."""
    table, diffs = ds.compare_counts(design["sets"], design["tables"])
    assert diffs == [] and int(table["in_table"].sum()) == 3 + 3 + 12 + 8 + 3
    extra = table[~table["in_table"]]
    assert set(extra["dataset"]) == {"lung"} and "lung_pairs" in set(extra["edge_set"])
    c = ds.set_counts(design["sets"]["immune"]).set_index(["edge_set", "state", "j_min"])
    assert c.loc[("E1 edge-states", "X", 5), "n_pairs"] == 5 and c.loc[("E1 edge-states", "X", 16), "n_pairs"] == 3
    assert c.loc[("E1", "", 5), ["n_pairs", "n_tfs", "n_targets"]].tolist() == [6, 2, 6]
    bad = pd.read_csv(design["tables"] / "design_edge_sets.csv")
    bad.loc[(bad["dataset"] == "immune") & (bad["edge_set"] == "E1") & (bad["j_min"] == 8), "n_tfs"] += 1
    other = design["root"] / "tables_changed"
    other.mkdir()
    bad.to_csv(other / "design_edge_sets.csv", index=False)
    assert len(ds.compare_counts(design["sets"], other)[1]) == 1


def test_stored_files_and_command_line(design, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mg, "reference_pairs", lambda: REF.copy())
    args = ["--out", str(tmp_path / "sets"), "--marginals-dir", str(design["root"] / "marginals")]
    assert ds.main(["check", *args, "--tables-dir", str(design["tables"])]) == 0
    assert "stored outputs: none" in capsys.readouterr().out
    assert ds.main(["build", *args]) == 0
    for dataset, s in design["sets"].items():
        back = ds.read_sets(dataset, tmp_path / "sets")
        assert ds.same_sets(back, s) == [] and back.in_uk is None
        es = pd.read_parquet(ds.paths(tmp_path / "sets", dataset)["edge_states"])
        for j in s.thresholds:
            assert es[ds.flag(dataset, j)].sum() == (s.eligible(j) & s.members(j)[s.es_edge]).sum()
    assert ds.same_frame(ds.read_membership(tmp_path / "sets"), ds.membership(design["sets"]))
    assert ds.members("immune", "E1", 12, tmp_path / "sets")["target"].tolist() == [eid("G5"), eid("TFB"), eid("G2"),
                                                                                    eid("G1")]
    assert len(ds.members("lung", "lung_pairs", out=tmp_path / "sets")) == 6
    assert ds.main(["check", *args, "--tables-dir", str(design["tables"])]) == 0
    assert "identical to the rebuilt sets" in capsys.readouterr().out
    p = ds.paths(tmp_path / "sets", "immune")["edge_state_blocks"]
    eb = pd.read_parquet(p)
    eb.loc[0, "block"] += 1
    eb.to_parquet(p, index=False)
    assert ds.main(["check", *args, "--tables-dir", str(design["tables"])]) == 1
    assert "check: 1 differences" in capsys.readouterr().out


# ----------------------------------------------------------------------------- brute force
def test_random_design_against_brute_force(tmp_path):
    rng = np.random.default_rng(7)
    genes = gene_table([(f"T{i}", 100 - i, True, "") for i in range(3)] + [(f"G{i}", i, False, "") for i in range(9)])
    ref = pd.DataFrame([(f"T{i}", f"G{k}") for i in range(3) for k in range(9)] + [("T0", "T1"), ("T2", "T0")],
                       columns=["tf_symbol", "target_symbol"])
    spec = [(f"D{i:02d}", t, s, s, "3p", int(rng.integers(45, 90)))
            for s, n in (("A", 26), ("B", 24), ("C", 13), ("E", 5)) for i in range(n)
            for t in (("Blood", "Spleen") if i % 3 == 0 else ("Blood",))]
    p_pass = dict(zip(genes["symbol"], [0.99, 0.9, 0.6, *np.linspace(0.99, 0.5, 9)]))

    def frac(b, g):                    # passes block detection with the gene's probability; 0.04 and 0.08 are near it
        return 0.5 if rng.random() < p_pass[g] else float(rng.choice([0.0, 0.04, 0.08]))

    w = write_dataset(tmp_path, "immune", spec, genes, frac, seed=3)
    s = ds.build_sets("immune", tmp_path / "marginals", ref)
    b, nz = w["blocks"], w["n_nonzero"]
    col = dict(zip(genes["symbol"], genes["col"]))
    ident = dict(zip(genes["symbol"], genes["ensembl_id"]))
    in_u = w["dataset_genes"]["in_U_10pct"].to_numpy()
    want, n_states = {}, {}
    for tf, tg in zip(ref["tf_symbol"], ref["target_symbol"]):
        if not (in_u[col[tf]] and in_u[col[tg]]):
            continue
        for state in w["analysis_states"]:
            bs = b[(b["state"] == state) & b["eligible"]]
            pooled = nz[bs["row"]].sum(axis=0) / bs["n_in_cap"].sum()
            if pooled[col[tf]] < 0.1 or pooled[col[tg]] < 0.1:
                continue
            ok = [r.row for r in bs.itertuples()
                  if all(nz[r.row, col[g]] >= 5 and nz[r.row, col[g]] >= 0.05 * r.n_in_cap for g in (tf, tg))]
            nd = b.loc[ok, "donor_id"].nunique()
            if nd >= 5:
                want[ident[tf], ident[tg], state] = (nd, ok)
    got = {(s.tf[e], s.target[e], s.states[k]): (int(n), list(s.blocks_of(i)))
           for i, (e, k, n) in enumerate(zip(s.es_edge, s.es_state, s.es_donors))}
    assert got == want and len(want) > 20
    for j in s.thresholds:
        for key, (nd, _) in want.items():
            n_states[j, key[:2]] = n_states.get((j, key[:2]), 0) + (nd >= j)
        e1 = {k for (jj, k), n in n_states.items() if jj == j and n >= 2}
        assert set(zip(s.tf[s.members(j)], s.target[s.members(j)])) == e1
    assert s.members(5).sum() > s.members(16).sum() > 0                    # the ladder is exercised
    table, diffs = ds.compare_counts({"immune": s}, write_tables(tmp_path, {"immune": w}, ref))
    assert diffs == [] and table["in_table"].all()


# ----------------------------------------------------------------------------- real inputs (one-gene and design)
def real_sets() -> dict:
    need = [mg.paths(d)[k] for d in ds.DATASETS for k in ("sums", "blocks", "genes", "dataset_genes", "state_genes")]
    if not all(p.exists() for p in need):
        pytest.skip("the stored marginals outputs are absent")
    return {d: ds.build_sets(d) for d in ds.DATASETS}


@pytest.fixture(scope="module")
def real():
    return real_sets()


@pytest.mark.data
def test_real_counts_equal_the_design_table_and_the_keys(real):
    table, diffs = ds.compare_counts(real)
    assert diffs == [] and int(table["in_table"].sum()) == 64          # 61 immune rows and 3 lung rows
    s = real["immune"]
    assert s.n_edges == 17_110                                          # shared.edge_sets: immune E_ref
    assert [int(s.members(j).sum()) for j in (5, 8, 12, 16)] == [12_638, 12_597, 11_290, 6_222]
    states16 = {s.states[k] for k in s.es_state[s.eligible(16) & s.members(16)[s.es_edge]]}
    assert states16 == {"CD8-positive, alpha-beta T cell", "macrophage"}           # cond.j_min_rule
    assert int((s.eligible(5) & s.members(5)[s.es_edge]).sum()) == 76_790
    assert real["lung"].n_edges == 20_297 and real["lung"].thresholds == (4,)


@pytest.mark.data
def test_real_sets_agree_with_the_one_gene_tables(real, tmp_path):
    for dataset, s in real.items():
        po = mg.paths(dataset)
        genes = pd.read_parquet(po["genes"]).set_index("ensembl_id")
        assert genes.loc[np.unique(s.tf), "is_tf"].all() and (s.tf != s.target).all()
        assert not pd.DataFrame({"a": s.tf, "b": s.target}).duplicated().any()
        sg = pd.read_parquet(po["state_genes"], columns=["stratum", "state", "col", "in_U_10pct", "n_donors_detected"])
        sg = sg[sg["stratum"] == "3p"].set_index(["state", "col"])
        state = np.array(s.states, dtype=object)[s.es_state]
        for ids in (s.tf, s.target):                                    # each gene alone bounds the pair
            one = sg.loc[list(zip(state, genes.loc[ids[s.es_edge], "col"]))]
            assert one["in_U_10pct"].astype(bool).all()
            assert (s.es_donors <= one["n_donors_detected"].to_numpy()).all()
        donor = s.blocks.set_index("block")["donor_id"]
        for i in np.random.default_rng(0).choice(len(s.es_edge), 300, replace=False):
            assert donor.loc[s.blocks_of(i)].nunique() == s.es_donors[i]
        tab = pd.read_csv(common.TABLES / "design_blocks.csv")                  # the committed block table
        tab = tab[tab["dataset"] == dataset].set_index("block_id").loc[s.blocks["block_id"]]
        for mine, theirs in (("n_qc", "n_qc"), ("n_in_cap", "n_in_cap"), ("n_10X_runs", "n_10X_runs"),
                             ("donor_id", "donor"), ("tissue_in_publication", "tissue"), ("state", "state")):
            assert (s.blocks[mine].to_numpy() == tab[theirs].to_numpy()).all()
        assert tab["eligible"].all() and tab["regime_eligible"].all() and (tab["stratum"] == "3p").all()
    ds.write(real, tmp_path)
    assert all(ds.same_sets(ds.read_sets(d, tmp_path), real[d]) == [] for d in real)
    m = ds.read_membership(tmp_path)
    assert len(m) == 17_110 + 12_638 + 12_597 + 11_290 + 6_222 + 20_297 + int(real["lung"].members(4).sum())
