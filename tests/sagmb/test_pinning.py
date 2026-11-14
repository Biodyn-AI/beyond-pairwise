"""Tests of ``sagmb.data.pinning`` (sim_design_inputs.csv, its copies and the verified reader).

Every test but the last three runs without files or on a synthetic world under ``tmp_path``: extracts of immune and
lung on a fake external drive, marginals and pseudotime outputs on a fake internal disk and the committed design
tables, with ``common.REPO``, ``TABLES``, ``OUT``, ``EXT``, ``OUT_EXT`` and ``FREEZE_FILE`` pointed at it.  The
committed-table test reads the repository's table (skipped while the F1 sections are pending); the ``data`` test
checks the real files; the ``key_files`` test (marked ``data`` too; run alone with ``-m key_files``) checks that the
drafted F1 key texts still hold the phrases that put a key on a row whose file its own text does not name (and the
inputs clause that keeps sim.cond_sequencing off every row), and that every key whose text names a committed design
table is on its row (the real-data application keys aside), skipped when the planning folder is absent.
"""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sagmb import common
from sagmb.data import extract as ex_stage
from sagmb.data import extracted as ex
from sagmb.data import marginals as marg
from sagmb.data import pinning as pn
from sagmb.leadlag import pseudotime as ptime

N_GENES = 12
N_CELLS = {"immune": 60, "lung": 30}
RUN = "20261027_000000_000000"
# E genes of every lineage's gene_temporal.parquet, with n_cells = 100: (gene, n_nonzero, r2_t)
TEMPORAL = [(0, 50, 0.20), (1, 10, 0.01), (2, 5, 0.50), (3, 4, 0.50), (4, 7, 0.30), (5, 80, 0.009),
            (6, 80, np.nan), (7, 30, 0.05), (8, 0, np.nan)]
SCREENED = [0, 1, 2, 4, 7]         # detection >= 0.05 (the primary 0.10 screen keeps 0, 1, 7) and r2_t >= 0.01
DETECT10 = [0, 1, 5, 6, 7]         # the primary detection 0.10 alone (design_lineages n_E_detect10)
PRIMARY_SCREEN = [0, 1, 7]         # detection 0.10 and r2_t >= 0.01 (n_E_screen)
TFS = (0, 7)                       # is_tf; both pass the primary screen
PRIVATE = re.compile(r"/Users/|/Volumes/|/private/|scratchpad")


def _ens(i: int) -> str:
    return f"ENSG{i:011d}"


def _sha(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class World:
    root: Path
    tables: Path
    out: Path
    ext: Path
    out_ext: Path
    counts: dict = field(default_factory=dict)        # dataset -> CSR (cells x genes)
    cells: dict = field(default_factory=dict)         # dataset -> extract cells frame
    lineage_rows: dict = field(default_factory=dict)  # lineage -> extract rows


def _write_parquet(df: pd.DataFrame, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)


def _extract(w: World, ds: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = N_CELLS[ds]
    d = ex.extract_dir(ds)
    genes = pd.DataFrame({"col": np.arange(N_GENES), "source_col": np.arange(N_GENES) + 3,
                          "ensembl_id": [_ens(i) for i in range(N_GENES)], "symbol": [f"G{i}" for i in range(N_GENES)],
                          "feature_name": [f"G{i}" for i in range(N_GENES)],
                          "gene_class": ["" if i != 11 else "mt" for i in range(N_GENES)],
                          "is_tf": [i in TFS for i in range(N_GENES)]})
    donor = [f"{ds}_d{i % 4}" for i in range(n)]
    stratum = ["3p" if (ds == "lung" or i % 5) else "5p" for i in range(n)]
    ctype = ["B cell" if i % 2 else "plasma cell" for i in range(n)] if ds == "immune" else \
        ["pulmonary alveolar type 2 cell" if i % 2 else "pulmonary alveolar type 1 cell" for i in range(n)]
    cells = pd.DataFrame({
        "row": np.arange(n), "source_row": np.arange(n) * 2, "observation_joinid": [f"{ds}-j{i}" for i in range(n)],
        "donor_id": donor, "tissue_in_publication": "t1", "cell_type": ctype, "assay": "10x 3' v3",
        "10X_run": [f"run{i % 3}" for i in range(n)], "sample_id": "s", "sex": "female", "development_stage": "adult",
        "compartment": "c", "manually_annotated": True, "free_annotation": "a", "broad_cell_class": "b",
        "_scvi_batch": "x", "stratum": stratum,
        "block_id": [ex.block_id(donor[i], "t1", ctype[i], stratum[i]) for i in range(n)],
        "block_n_qc": 60, "block_eligible": True, "lineage_state": True,
        "cap_rank": rng.permutation(n).astype(np.int64), "in_cap": np.arange(n) % 4 != 3,
        "lib_decontx_all": rng.integers(900, 2000, n), "lib_decontx_nondom": rng.integers(500, 900, n),
        "ngenes_decontx": rng.integers(200, 400, n), "lib_raw_all": rng.integers(900, 2000, n),
        "lib_raw_nondom": rng.integers(500, 900, n), "ngenes_raw": rng.integers(200, 400, n)})
    cells = cells[ex.CELL_COLUMNS]
    X = sp.random(n, N_GENES, density=0.4, random_state=seed,
                  data_rvs=lambda k: rng.integers(1, 30, k)).tocsr().astype(np.int32)
    _write_parquet(cells, d / "cells.parquet")
    _write_parquet(genes, d / "genes.parquet")
    ex.write_csr(d / "counts_decontx.h5", X, "decontx")
    content, selection = ex_stage.content_sha256(d / "counts_decontx.h5"), _sha("selection " + ds)
    with h5py.File(d / "counts_decontx.h5", "r+") as h:          # the attributes the extract adds
        h.attrs["content_sha256"], h.attrs["selection_sha256"] = content, selection
    meta = {"dataset": ds, "selection": {"selection_sha256": selection},
            "layers": {"decontx": {"content_sha256": content, "complete": True}},
            "source": {"sha256": _sha("source " + ds), "display_path": f"EXT/{ds}.h5ad"},
            "library": {"sha256": _sha("library rule")}}
    meta["identity"] = ex_stage.extract_identity(meta, pd.read_parquet(d / "cells.parquet"), genes)
    (d / "extract_meta.json").write_text(json.dumps(meta))
    w.counts[ds], w.cells[ds] = X, cells


def _restamp_identity(ds: str) -> None:
    """Rewrite the identity of an extract meta from its current files, as a re-extract does."""
    p = ex.paths(ds)
    meta = json.loads(p["meta"].read_text())
    meta["identity"] = ex_stage.extract_identity(meta, pd.read_parquet(p["cells"]), pd.read_parquet(p["genes"]))
    p["meta"].write_text(json.dumps(meta))


def _pseudotime(w: World, lineage: str, rows: np.ndarray) -> None:
    d = ptime.lineage_dir(lineage)
    n = len(rows)
    _write_parquet(pd.DataFrame({"row": rows.astype(np.int64), "observation_joinid": [f"j{r}" for r in rows],
                                 "donor": "d0", "tissue": "t1", "state": "s", "lib_decontx_nondom": 600,
                                 "lib_O": 300.0, "dpt": np.linspace(0, 1, n), "u": np.linspace(0, 1, n),
                                 "finite": True, "is_root": np.arange(n) == 0, "root_state": True}),
                   d / "cells.parquet")
    gt = pd.DataFrame({"ensembl_id": [_ens(g) for g, _, _ in TEMPORAL], "symbol": [f"G{g}" for g, _, _ in TEMPORAL],
                       "set": "E_forced", "is_tf": [g in TFS for g, _, _ in TEMPORAL],
                       "n_nonzero": [nz for _, nz, _ in TEMPORAL], "n_cells": 100,
                       "detect_frac": [nz / 100 for _, nz, _ in TEMPORAL], "mean_log": 0.5,
                       "r2_t": [r2 for _, _, r2 in TEMPORAL], "r2_t_unadjusted": 0.1})
    _write_parquet(gt, d / "gene_temporal.parquet")
    pd.DataFrame({"col": range(3), "ensembl_id": [_ens(i) for i in range(3)], "n_nonzero": 5, "n_cells": n}) \
        .to_csv(d / "gene_split.csv", index=False)
    _write_parquet(pd.DataFrame({"row": rows, "lib_O2": 1.0, "dpt": 0.5, "u": 0.5}), d / "plasmode.parquet")
    _write_parquet(pd.DataFrame({"kind": "donor", "half_id": 0, "pair_id": 0, "row": rows, "dpt": 0.1, "u": 0.1}),
                   d / "halves.parquet")
    pd.DataFrame({"kind": ["donor"], "half_id": [0], "n_cells": [n]}).to_csv(d / "halves_summary.csv", index=False)
    (d / ptime.DIAGNOSTICS).write_text("{}")
    (d / ptime.RUN_INFO).write_text(json.dumps({"lineage": lineage, "code_state": {"run_id": RUN}}))
    w.lineage_rows[lineage] = rows


def _marginals(ds: str) -> None:
    p = marg.paths(ds)
    _write_parquet(pd.DataFrame({"row": range(4), "block_id": [f"b{i}" for i in range(4)]}), p["blocks"])
    _write_parquet(ex.read_genes(ds), p["genes"])
    _write_parquet(pd.DataFrame({"state": "s", "ensembl_id": [_ens(i) for i in range(5)], "detection": 0.2}),
                   p["state_genes"])
    _write_parquet(pd.DataFrame({"ensembl_id": [_ens(i) for i in range(6)], "detection": 0.3}), p["dataset_genes"])
    with h5py.File(p["sums"], "w") as h:
        h.attrs["dataset"], h.attrs["n_blocks"], h.attrs["n_genes"] = ds, 4, N_GENES
        g = h.create_group("cap500")
        g.create_dataset("n_cells", data=np.arange(4, dtype=np.int32))
        g.create_dataset("n_nonzero", data=np.ones((4, N_GENES), dtype=np.int32))
    files = {f.relative_to(p["dir"]).as_posix(): common.sha256_file(f) for f in sorted(p["dir"].rglob("*"))
             if f.is_file()}
    common.write_json({"dataset": ds, "code_state": {"run_id": RUN}, "outputs_sha256": files,
                       "extract_identity": ex.read_identity(ds)}, p["meta"])


def _tables(w: World) -> None:
    w.tables.mkdir(parents=True, exist_ok=True)
    for name in ("blocks", "edge_sets", "libraries", "runs", "states", "universe", "qc"):
        pd.DataFrame({"dataset": ["immune", "lung"], "note": [f"{name}, quoted", "two\nlines"]}) \
            .to_csv(w.tables / f"design_{name}.csv", index=False, lineterminator="\n")
    rows = []
    for lin, spec in common.PRESPECIFIED["leadlag"]["lineages"].items():
        idn = ptime.extract_identity(spec["dataset"])
        rows.append({"lineage": lin, "dataset": spec["dataset"], "role": spec["role"],
                     "n_cells": len(w.lineage_rows[lin]), "n_E_detect10": len(DETECT10),
                     "n_E_screen": len(PRIMARY_SCREEN), "n_tf_detect10": len(set(TFS) & set(DETECT10)),
                     "n_tf_screen": len(set(TFS) & set(PRIMARY_SCREEN)), "extract_dataset": idn["dataset"],
                     "extract_canonical": idn["canonical"],
                     **{f"extract_{k}": idn[k] for k in ptime.EXTRACT_ID_KEYS}})
    pd.DataFrame(rows).to_csv(w.tables / "design_lineages.csv", index=False, lineterminator="\n")


def _ok_status(**_):
    return {"load1": 0.5, "free_gb": 64.0, "max_load": 8.0, "min_free_gb": 8.0, "ok": True}


def _busy_status(**_):
    return {"load1": 99.0, "free_gb": 64.0, "max_load": 8.0, "min_free_gb": 8.0, "ok": False}


@pytest.fixture
def world(tmp_path, monkeypatch) -> World:
    root = tmp_path.resolve()
    w = World(root=root, tables=root / "repo" / "data" / "sagmb" / "tables", out=root / "out", ext=root / "ext",
              out_ext=root / "ext" / "outputs")
    monkeypatch.setattr(common, "REPO", root / "repo")
    monkeypatch.setattr(common, "TABLES", w.tables)
    monkeypatch.setattr(common, "OUT", w.out)
    monkeypatch.setattr(common, "EXT", w.ext)
    monkeypatch.setattr(common, "OUT_EXT", w.out_ext)
    monkeypatch.setattr(common, "FREEZE_FILE", root / "repo" / "configs" / "sagmb" / "freeze.json")
    monkeypatch.setattr(common, "machine_status", _ok_status)
    monkeypatch.setattr(common, "stage_code_state", lambda: {"git_head": "abc", "dirty_code": False,
                                                             "code_sha256": "", "run_id": RUN})
    monkeypatch.delenv("SAGMB_FORCE_BUSY", raising=False)
    monkeypatch.delenv("SAGMB_WAIT_BUSY", raising=False)
    for i, ds in enumerate(("immune", "lung")):
        _extract(w, ds, seed=i + 1)
    for lin, spec in common.PRESPECIFIED["leadlag"]["lineages"].items():
        cap = np.flatnonzero(w.cells[spec["dataset"]]["in_cap"].to_numpy())
        rows = cap[::2] if lin == "B_plasma" else cap[1::2] if lin == "mono_macro" else cap[::3]
        _pseudotime(w, lin, rows)
    for ds in ("immune", "lung"):
        _marginals(ds)
    _tables(w)
    return w


def _quiet(_msg: str) -> None:
    pass


def _pinned(w: World, *parts: str) -> Path:
    return w.out / pn.COPIES_DIR / Path(*parts)


def _copy_and_write(w: World) -> pd.DataFrame:
    pn.copy(log=_quiet)
    return pn.write()


# ----------------------------------------------------------------------------
# The row list
# ----------------------------------------------------------------------------


def test_required_rows_cover_design_inputs_a_to_c():
    lins = common.PRESPECIFIED["leadlag"]["lineages"]
    want = {f"{{TABLES}}/design_{t}.csv" for t in ("blocks", "edge_sets", "libraries", "lineages", "runs", "states",
                                                     "universe")}
    want |= {f"{{OUT}}/marginals/{ds}/{f}" for ds in ("immune", "lung")
             for f in ("block_sums.h5", "blocks.parquet", "genes.parquet", "state_genes.parquet",
                       "dataset_genes.parquet")}
    want |= {f"{{OUT}}/pseudotime/{lin}/{f}" for lin in lins
             for f in ("cells.parquet", "gene_split.csv", "gene_temporal.parquet", "plasmode.parquet",
                       "halves.parquet", "halves_summary.csv")}
    want |= {f"{{OUT}}/pinned/{ds}/cells_design.parquet" for ds in ("immune", "lung")}
    want |= {f"{{OUT}}/pinned/{lin}/{f}" for lin in lins
             for f in ("counts_decontx_screened_E.h5", "genes_screened_E.parquet")}
    paths = [r.path for r in pn.REQUIRED]
    assert set(paths) == want and len(paths) == len(want) == 43
    assert paths == sorted(paths)
    assert "Rows (43)" in pn.__doc__
    assert pn.LINEAGES == {lin: spec["dataset"] for lin, spec in lins.items()}
    for r in pn.REQUIRED:
        assert r.keys and len(set(r.keys)) == len(r.keys), r.path
        assert all(re.fullmatch(r"(sim|shared|cond|leadlag|motifs|assoc)\.[a-z0-9_]+", k) for k in r.keys), r.path
        assert re.fullmatch(r"\{(TABLES|OUT)\}(/[A-Za-z0-9_.]+)+", r.path) and "/../" not in r.path
    keys = {r.path: set(r.keys) for r in pn.REQUIRED}
    assert pn.CORE_LINEAGE == "B_plasma" and pn.CORE_LINEAGE in lins     # the core, one-factor and M10 designs
    for lin, spec in lins.items():     # every lineage is mimicked (AT2_AT1 in Tier 2) and has a plasmode and an E2
        pt = f"{{OUT}}/pseudotime/{lin}"
        assert {"sim.leadlag_mimic", "sim.leadlag_plasmode", "sim.leadlag_truth"} <= keys[f"{pt}/cells.parquet"]
        assert {"sim.leadlag_mechanisms", "shared.edge_sets", "sim.leadlag_metrics"} <= \
            keys[f"{pt}/gene_temporal.parquet"]
        assert ("sim.leadlag_m10" in keys[f"{pt}/gene_temporal.parquet"]) == (lin == "B_plasma")
        # the pool share of mimic_B_plasma, the entry-6 design-threshold check of sim.replicate_policy (D)
        assert ("sim.replicate_policy" in keys[f"{pt}/gene_temporal.parquet"]) == (lin == "B_plasma")
        assert "leadlag.sensitivities" in keys[f"{pt}/gene_split.csv"]
        assert "sim.leadlag_plasmode" in keys[f"{pt}/plasmode.parquet"] & keys[f"{pt}/halves.parquet"]
        assert ("assoc.splits" in keys[f"{pt}/cells.parquet"]) == (spec["role"] == "primary")
        # the per-half pseudotimes of the 50 C4 splits (stage assoc_design): leadlag.dpt on the O genes of
        # gene_split.csv over the lineage cells of each half's donors
        assert ("assoc.score_l" in keys[f"{pt}/gene_split.csv"] & keys[f"{pt}/cells.parquet"]) == \
            (spec["role"] == "primary")
        assert ("assoc.e4" in keys[f"{pt}/gene_temporal.parquet"]) == (spec["role"] == "primary")
        # the two count reads of shared.outcome_blindness_rule: the plasmode TFs and the curves of the matching
        for f in ("counts_decontx_screened_E.h5", "genes_screened_E.parquet"):
            assert {"shared.outcome_blindness_rule", "sim.leadlag_plasmode", "leadlag.matching"} <= \
                keys[f"{{OUT}}/pinned/{lin}/{f}"]
    # the per-cell copies, both read by S5 inside sim_cond (the lung one in its lung-like arm), have the same keys;
    # the inputs clause of sim.cond_sequencing only bounds the inputs of sim_cond and puts its key on no row
    cell_keys = [keys[f"{{OUT}}/pinned/{ds}/cells_design.parquet"] for ds in ("immune", "lung")]
    assert cell_keys[0] == cell_keys[1] == {"sim.design_inputs", "sim.cond_s5"}
    assert not [p for p, k in keys.items() if "sim.cond_sequencing" in k]
    # a reader of block_sums.h5 reads the block index its rows follow, and the readers of its gene arrays, and only
    # they, the gene index: E_ref and E2 map the reference symbols through dataset_genes.parquet
    for ds in ("immune", "lung"):
        m = f"{{OUT}}/marginals/{ds}"
        assert keys[f"{m}/block_sums.h5"] <= keys[f"{m}/blocks.parquet"], ds
        assert keys[f"{m}/genes.parquet"] == keys[f"{m}/block_sums.h5"] - {"sim.cond_s1"}, ds
    assert {"sim.cond_generator", "sim.cond_s4b", "sim.cond_s5", "shared.edge_sets"} <= \
        keys["{OUT}/marginals/immune/genes.parquet"]
    assert "sim.cond_s1" not in keys["{OUT}/marginals/immune/genes.parquet"]       # library sums only
    # assoc_design: the eligible states and donors of each E4 edge, and E1 and E2 of the DoRothEA and TRRUST
    # references, from one-gene indicators: of these files, the immune block indicators and U_k for the states
    # and donors and for E1, and U for E1 and E2 (C4 is not performed in lung)
    for f in ("block_sums.h5", "blocks.parquet", "genes.parquet", "state_genes.parquet", "dataset_genes.parquet"):
        assert "assoc.e4" in keys[f"{{OUT}}/marginals/immune/{f}"], f
        assert "assoc.e4" not in keys[f"{{OUT}}/marginals/lung/{f}"], f
    # U_k and U where shared.edge_sets takes them: every step that builds the E1 edge-states reads U_k, and every
    # step that builds an E2 reads the U of the lineage's dataset (the lung U for AT2_AT1); the sim_leadlag keys that
    # only draw from the E2 of its first step (sim.leadlag_inputs) read no marginals output
    assert {"sim.cond_generator", "sim.cond_s4b", "sim.cond_s5", "shared.edge_sets", "assoc.e4"} <= \
        keys["{OUT}/marginals/immune/state_genes.parquet"]
    for ds in ("immune", "lung"):
        assert {"shared.edge_sets", "sim.leadlag_inputs"} <= keys[f"{{OUT}}/marginals/{ds}/dataset_genes.parquet"], ds
        for f in pn.MARGINALS_KEYS[ds]:
            assert not {"sim.leadlag_mechanisms", "sim.leadlag_m10"} & keys[f"{{OUT}}/marginals/{ds}/{f}"], (ds, f)
    # the two builders of AT2_AT1's E2 (design_sets and the first step of sim_leadlag) read the same lung file
    for k in ("shared.edge_sets", "sim.leadlag_inputs"):
        assert [f for f, ks in pn.MARGINALS_KEYS["lung"].items() if k in ks] == ["dataset_genes.parquet"], k
    # the design-threshold checks of sim.replicate_policy (D): |E1(J*)| of entry 3, the pool share of entry 6
    assert {p for p, k in keys.items() if "sim.replicate_policy" in k} == {
        "{TABLES}/design_edge_sets.csv", "{OUT}/pseudotime/B_plasma/gene_temporal.parquet",
        "{OUT}/marginals/immune/dataset_genes.parquet"}
    # readers that another key names as the table's (sim.design_inputs), or whose own table lacks a quantity
    assert {"sim.cond_s5", "sim.cond_s4b"} <= keys["{TABLES}/design_blocks.csv"]
    assert "sim.cond_s4b" in keys["{TABLES}/design_edge_sets.csv"]
    assert {"sim.leadlag_root", "sim.leadlag_metrics"} <= keys["{TABLES}/design_lineages.csv"]
    assert {"sim.cond_run"} <= keys["{TABLES}/design_runs.csv"] & keys["{TABLES}/design_libraries.csv"]
    # the source of the S1 values a key quotes is a file it names: the set sizes of shared.edge_sets (design_sets)
    # and assoc.e4 (assoc_design) in design_edge_sets.csv, the screen counts of assoc.e4 in design_lineages.csv
    assert {"shared.edge_sets", "assoc.e4"} <= keys["{TABLES}/design_edge_sets.csv"]
    assert "assoc.e4" in keys["{TABLES}/design_lineages.csv"]
    # no key names the other four design tables; the extract on the external drive is never a row
    assert not [p for p in paths if re.search(r"design_(donors|qc|run_ladder|state_review)|extract|OUT_EXT", p)]


def test_rows_follow_the_stage_layouts(world):
    for r in pn.REQUIRED:
        assert pn.resolve(r.path) == pn.resolve(pn.input_key(pn.resolve(r.path)))
    for ds in ("immune", "lung"):
        mp = marg.paths(ds)
        for f in pn.MARGINALS_KEYS[ds]:
            assert pn.resolve(f"{{OUT}}/marginals/{ds}/{f}") == (mp["dir"] / f).resolve()
    for lin in pn.LINEAGES:
        for f in pn.PSEUDOTIME_FILES:
            assert pn.resolve(f"{{OUT}}/pseudotime/{lin}/{f}") == (ptime.lineage_dir(lin) / f).resolve()
    assert pn.resolve("{TABLES}/design_lineages.csv") == (world.tables / "design_lineages.csv").resolve()


def test_design_threshold_checks_open_only_rows_of_their_key(world, monkeypatch):
    # the readers of entries 3 and 6 of sagmb.sim.design_thresholds, through the reader of this module: every file
    # they open is a row that lists sim.replicate_policy
    from sagmb.data import inputs
    from sagmb.sim import design_thresholds as dt
    opened = []

    def record(path):
        opened.append(pn.input_key(path))
        return pn.resolve(opened[-1])

    def no_reference(*_a, **_k):
        raise KeyError("the reference registry is not read here")

    monkeypatch.setattr(pn, "pinned_path", record)
    monkeypatch.setattr(inputs, "checked_path", no_reference)
    for read in (dt.e1_sizes, dt.load_entry6_inputs):
        with pytest.raises(dt.InputRefused):         # the synthetic tables lack the columns the checks read
            read()
    assert opened == ["{TABLES}/design_edge_sets.csv", "{OUT}/pseudotime/B_plasma/gene_temporal.parquet",
                      "{OUT}/marginals/immune/dataset_genes.parquet"]
    keys = {r.path: set(r.keys) for r in pn.REQUIRED}
    assert all("sim.replicate_policy" in keys[k] for k in opened)


def test_cell_copy_columns_are_the_design_columns_of_the_key():
    assert pn.CELL_COPY_COLUMNS == ("row", "donor_id", "block_id", "10X_run", "in_cap", "cap_rank", "lineage_state",
                                    "lib_decontx_nondom", "lib_raw_nondom", "lib_decontx_all", "lib_raw_all")
    assert set(pn.CELL_COPY_COLUMNS) <= set(ex.CELL_COLUMNS) and "observation_joinid" not in pn.CELL_COPY_COLUMNS
    assert set(pn.CELL_COPY_INT) | set(pn.CELL_COPY_BOOL) <= set(pn.CELL_COPY_COLUMNS)


# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------


def test_resolve_refuses_paths_outside_the_permitted_roots(world):
    for bad in ("{OUT_EXT}/extract/immune/cells.parquet", "{REPO}/README.md", "/abs/design_blocks.csv",
                "design_blocks.csv", "{TABLES}/../x.csv", "{TABLES}/a//b.csv", "{OUT}/./a", "{OUT}/a/"):
        with pytest.raises(pn.PinError):
            pn.resolve(bad)
    # a symbolic link inside OUT that points at the external drive
    (world.out / "pinned").mkdir(parents=True)
    (world.out / "pinned" / "immune").symlink_to(world.out_ext, target_is_directory=True)
    with pytest.raises(pn.PinError, match="outside"):
        pn.resolve("{OUT}/pinned/immune/cells_design.parquet")
    with pytest.raises(pn.PinError):
        pn.input_key(world.out_ext / "extract" / "immune" / "cells.parquet")
    with pytest.raises(pn.PinError):
        pn.input_key(world.root / "elsewhere.csv")
    assert pn.input_key(world.tables / "design_blocks.csv") == "{TABLES}/design_blocks.csv"
    assert pn.input_key(str(world.out / "marginals" / "lung" / "genes.parquet")) == "{OUT}/marginals/lung/genes.parquet"


def test_out_on_the_external_drive_is_refused(world, monkeypatch):
    monkeypatch.setattr(common, "OUT", world.ext / "out")
    with pytest.raises(pn.PinError, match="external drive"):
        pn.resolve("{OUT}/marginals/immune/genes.parquet")


def test_commands_refuse_out_on_the_external_drive_before_reading(world, monkeypatch):
    _copy_and_write(world)                       # a table and copies made while OUT is on the internal disk
    before = (world.tables / pn.TABLE_NAME).read_bytes()
    monkeypatch.setattr(common, "OUT", world.ext / "out")
    n_out = sum(r.path.startswith("{OUT}/") for r in pn.REQUIRED)
    bad = pn.out_problems()
    assert len(bad) == n_out == 36 and all(b.endswith("resolves under the external drive (EXT)") for b in bad)
    for name in ("lineage_problems", "extract_check", "copy_problems", "provenance_problems"):   # nothing is read
        monkeypatch.setattr(pn, name, lambda *a, _n=name, **k: pytest.fail(f"{_n} ran with OUT on the external drive"))
    with pytest.raises(pn.PinError, match=re.escape(f"refusing to copy: {bad[0]} (and {n_out - 1} more {{OUT}} rows)")):
        pn.copy(log=_quiet)
    assert not (world.ext / "out").exists()
    with pytest.raises(pn.PinError, match=re.escape(f"refusing to pin: {bad[0]}")):
        pn.write()
    assert (world.tables / pn.TABLE_NAME).read_bytes() == before
    assert pn.check() == bad                     # every {OUT} row listed once; the copies are not read
    with pytest.raises(pn.PinError, match="external drive"):
        pn.pinned_path("{OUT}/pinned/immune/cells_design.parquet")
    assert pn.main(["copy"]) == 1 and pn.main(["write"]) == 1 and pn.main(["check"]) == 1
    assert not (world.ext / "out").exists()


# ----------------------------------------------------------------------------
# Identity and rows
# ----------------------------------------------------------------------------


def test_count_copy_identity_does_not_depend_on_chunking(tmp_path):
    X = sp.random(30, 9, density=0.3, random_state=4, data_rvs=lambda k: np.arange(1, k + 1)).tocsr().astype(np.int32)
    ex.write_csr(tmp_path / "a.h5", X, "decontx")
    w = ex.CSRWriter(tmp_path / "b.h5", 9, "decontx", chunk=2, compression=None)
    for a in range(0, 30, 7):
        w.append(X[a:a + 7])
    w.close()
    key = "{OUT}/pinned/B_plasma/counts_decontx_screened_E.h5"
    assert pn.is_count_copy(key) and not pn.is_count_copy("{OUT}/marginals/immune/block_sums.h5")
    assert pn.identity(key, tmp_path / "a.h5") == pn.identity(key, tmp_path / "b.h5") == \
        ex_stage.content_sha256(tmp_path / "a.h5")
    assert pn.identity("{OUT}/marginals/immune/block_sums.h5", tmp_path / "a.h5") == \
        common.sha256_file(tmp_path / "a.h5")


def test_count_rows_per_file_type(tmp_path):
    pd.DataFrame({"a": [1, 2, 3], "b": ["x", "two\nlines", "z"]}).to_csv(tmp_path / "t.csv", index=False)
    assert pn.count_rows("{TABLES}/t.csv", tmp_path / "t.csv") == 3
    _write_parquet(pd.DataFrame({"a": range(7)}), tmp_path / "t.parquet")
    assert pn.count_rows("{OUT}/t.parquet", tmp_path / "t.parquet") == 7
    with h5py.File(tmp_path / "s.h5", "w") as h:
        h.attrs["n_blocks"] = 5
    assert pn.count_rows("{OUT}/s.h5", tmp_path / "s.h5") == 5
    ex.write_csr(tmp_path / "c.h5", sp.csr_matrix(np.eye(4, 6, dtype=np.int32)), "decontx")
    assert pn.count_rows("{OUT}/c.h5", tmp_path / "c.h5") == 4
    with h5py.File(tmp_path / "x.h5", "w"):
        pass
    with pytest.raises(pn.PinError):
        pn.count_rows("{OUT}/x.h5", tmp_path / "x.h5")


# ----------------------------------------------------------------------------
# The copies
# ----------------------------------------------------------------------------


def test_copy_writes_the_design_columns_and_the_screened_counts(world, monkeypatch):
    asked = []
    real_read_cells = ex.read_cells

    def spy(dataset, base=None, columns=None):
        asked.append(columns)
        return real_read_cells(dataset, base, columns)

    def no_statistic(*a, **k):
        raise AssertionError("the copy computed a statistic of the counts")

    monkeypatch.setattr(ex, "read_cells", spy)
    monkeypatch.setattr(ex, "log1p_cp10k", no_statistic)
    monkeypatch.setattr(ex, "library_from_counts", no_statistic)
    meta = pn.copy(log=_quiet)
    assert asked and all(c is not None and "observation_joinid" not in c for c in asked)
    for ds in ("immune", "lung"):
        got = pd.read_parquet(_pinned(world, ds, pn.CELL_COPY))
        want = world.cells[ds][world.cells[ds]["in_cap"]][list(pn.CELL_COPY_COLUMNS)].reset_index(drop=True)
        pd.testing.assert_frame_equal(got, want)
        assert meta["cells"][ds]["rows"] == len(want)
    screened = [_ens(g) for g in SCREENED]
    for lin, ds in pn.LINEAGES.items():
        gi = pd.read_parquet(_pinned(world, lin, pn.GENE_INDEX))
        assert list(gi.columns) == list(pn.GENE_INDEX_COLUMNS)
        assert gi["ensembl_id"].tolist() == screened and gi["extract_col"].tolist() == SCREENED
        Y = ex.read_counts(ds, "decontx", path=_pinned(world, lin, pn.COUNT_COPY))
        want = world.counts[ds][world.lineage_rows[lin]][:, SCREENED].T
        assert Y.shape == (len(SCREENED), len(world.lineage_rows[lin])) and (Y != want).nnz == 0
        one = ex.read_counts(ds, "decontx", rows=[2], path=_pinned(world, lin, pn.COUNT_COPY))   # one gene
        np.testing.assert_array_equal(one.toarray().ravel(), want[2].toarray().ravel())
        with h5py.File(_pinned(world, lin, pn.COUNT_COPY), "r") as h:
            assert sorted(h.attrs) == sorted(pn.COUNT_ATTRS)
            assert h.attrs["axes"] == "genes,cells" and h.attrs["lineage"] == lin and h.attrs["dataset"] == ds
            assert h.attrs["content_sha256"] == ex_stage.content_sha256(_pinned(world, lin, pn.COUNT_COPY))
            assert h.attrs["source_counts_content_sha256"] == \
                ptime.extract_identity(ds)["counts_decontx_content_sha256"]
        assert meta["counts"][lin]["n_genes"] == len(SCREENED)
    rec = json.loads(_pinned(world, pn.COPY_META).read_text())
    assert set(rec) == set(pn.COPY_META_KEYS) and rec["screen"]["detection"] == 0.05
    for ds in ("immune", "lung"):                 # the full identity of the extract the copies were read from
        assert rec["extract_identity"][ds]["identity_sha256"] == ex.read_identity(ds)["sha256"]
        assert rec["extract_identity"][ds]["cells_content_sha256"] == ptime.extract_identity(ds)["cells_content_sha256"]
    assert pn.copy_problems(require_all=True) == []
    assert not list((world.out / pn.COPIES_DIR).rglob("*.tmp"))


def test_windowed_read_equals_the_direct_selection(world):
    rows = world.lineage_rows["B_plasma"]
    cols = np.array(SCREENED, dtype=np.int64)
    want = world.counts["immune"][rows][:, cols]
    for window in (1, 4, 13, 10_000):
        got = pn._read_cells_by_genes("immune", rows, cols, window=window)
        assert got.shape == want.shape and (got != want).nnz == 0, window


def test_screen_holds_the_primary_screen():
    gt = pd.DataFrame({"n_nonzero": [nz for _, nz, _ in TEMPORAL], "n_cells": 100, "r2_t": [r for _, _, r in TEMPORAL],
                       "is_tf": [g in TFS for g, _, _ in TEMPORAL]})
    assert np.flatnonzero(pn.screened(gt)).tolist() == SCREENED
    s = common.PRESPECIFIED["leadlag"]["evaluability_screen"]
    primary = ptime._at_least(gt["n_nonzero"], gt["n_cells"], s["detection_primary"]) & (gt["r2_t"] >= s["r2_t_min"])
    assert np.flatnonzero(primary).tolist() == PRIMARY_SCREEN and set(PRIMARY_SCREEN) <= set(SCREENED)
    assert pn.screen_thresholds() == {"detection": s["detection_sensitivity"], "r2_t_min": s["r2_t_min"]}
    # the design values of the fixture's design_lineages.csv, as the pseudotime stage counts them
    sc = ptime._screen_counts(gt)
    assert (sc["n_detect10"], sc["n_screen"], sc["n_tf_detect10"], sc["n_tf_screen"]) == (5, 3, 2, 2)
    assert (len(DETECT10), len(PRIMARY_SCREEN)) == (5, 3)


def test_copy_refuses_an_extract_other_than_the_recorded_one(world):
    p = world.tables / "design_lineages.csv"
    tab = pd.read_csv(p, dtype=str, keep_default_na=False)
    tab.loc[tab["lineage"] == "mono_macro", "extract_cells_content_sha256"] = "0" * 64
    tab.to_csv(p, index=False, lineterminator="\n")
    with pytest.raises(pn.CopyError, match=r"immune: the extract differs .* mono_macro \(cells_content_sha256\)"):
        pn.copy(log=_quiet)
    assert not (world.out / pn.COPIES_DIR).exists()


def test_copy_refuses_a_changed_extract_or_a_missing_identity(world):
    cells = pd.read_parquet(ex.paths("lung")["cells"])
    cells.loc[0, "lib_decontx_nondom"] += 1                         # a library the pseudotime stage read
    _write_parquet(cells, ex.paths("lung")["cells"])
    bad, _ = pn.extract_check()
    assert bad == ["lung: the extract differs from the one design_lineages.csv records for AT2_AT1 "
                   "(cells_content_sha256)",
                   "lung: cells.parquet differs from the identity of its extract_meta.json (cells_content_sha256 over "
                   "every column)"]
    tab = pd.read_csv(world.tables / "design_lineages.csv", dtype=str, keep_default_na=False)
    tab[tab["dataset"] != "lung"].to_csv(world.tables / "design_lineages.csv", index=False, lineterminator="\n")
    assert pn.extract_check()[0] == ["lung: no row of design_lineages.csv records its extract identity"]
    with pytest.raises(pn.CopyError, match=r"AT2_AT1: 0 rows in design_lineages.csv"):   # refused before the drive
        pn.copy(log=_quiet)
    assert not (world.out / pn.COPIES_DIR).exists()


def test_copy_verifies_the_copied_columns_outside_the_pseudotime_identity(world):
    # block_id, 10X_run, cap_rank and the raw libraries are not columns of pseudotime.extract_identity
    p, meta_p = ex.paths("immune")["cells"], ex.paths("immune")["meta"]
    cells, meta_text = pd.read_parquet(p), meta_p.read_text()
    changed = cells.assign(lib_raw_nondom=cells["lib_raw_nondom"] + 7, block_id=cells["block_id"] + "|x",
                           **{"10X_run": "runX"})
    _write_parquet(changed, p)
    full = ("immune: cells.parquet differs from the identity of its extract_meta.json (cells_content_sha256 over "
            "every column)")
    assert pn.extract_check()[0] == [full]
    with pytest.raises(pn.CopyError, match=re.escape(full)):
        pn.copy(log=_quiet)
    assert not (world.out / pn.COPIES_DIR).exists()
    # a re-extract: the extract meta follows the changed cells, the pinned marginals were made from the other extract
    _restamp_identity("immune")
    assert pn.extract_check()[0] == ["immune: the extract identity differs from the extract_identity of "
                                     "{OUT}/marginals/immune/marginals_meta.json (the marginals run read another "
                                     "extract)"]
    with pytest.raises(pn.CopyError, match="the marginals run read another extract"):
        pn.copy(log=_quiet)
    assert not (world.out / pn.COPIES_DIR).exists()
    _write_parquet(cells, p)
    meta_p.write_text(meta_text)
    assert pn.extract_check()[0] == []
    # an extract meta without the identity field, a dataset without a marginals meta
    mp = ex.paths("lung")["meta"]
    meta = json.loads(mp.read_text())
    mp.write_text(json.dumps({k: v for k, v in meta.items() if k != "identity"}))
    marg.paths("immune")["meta"].unlink()
    bad, _ = pn.extract_check()
    assert bad == ["immune: {OUT}/marginals/immune/marginals_meta.json missing: the extract of the pinned marginals is "
                   "not recorded",
                   "lung: its extract_meta.json has no identity (an extract written before the field), so the copied "
                   "columns cannot be verified"]
    with pytest.raises(pn.CopyError):
        pn.copy(log=_quiet)
    assert not (world.out / pn.COPIES_DIR).exists()


def test_copy_refuses_a_count_file_other_than_the_identity(world):
    # pseudotime.extract_identity takes the decontX hash from extract_meta.json and never opens the count file
    p = ex.paths("lung")["decontx"]
    sel = ex.read_meta("lung")["selection"]["selection_sha256"]
    other = world.counts["lung"].copy()
    other.data = other.data + 1
    ex.write_csr(p, other, "decontx")                             # other counts under the unchanged meta
    with h5py.File(p, "r+") as h:
        h.attrs["content_sha256"], h.attrs["selection_sha256"] = "f" * 64, sel
    want = ("lung: the content_sha256 attribute of OUT_EXT/extract/lung/counts_decontx.h5 is not the "
            "counts_decontx_content_sha256 of the extract identity (another count file)")
    assert pn.extract_check()[0] == [want]
    with pytest.raises(pn.CopyError, match=re.escape(want)):
        pn.copy(log=_quiet)
    assert not (world.out / pn.COPIES_DIR).exists()
    ex.write_csr(p, world.counts["lung"], "decontx")              # the right counts without the hash attributes
    with h5py.File(p, "r+") as h:
        h.attrs["complete"] = False
    bad, _ = pn.extract_check()
    assert bad == ["lung: OUT_EXT/extract/lung/counts_decontx.h5 is incomplete",
                   "lung: the content_sha256 attribute of OUT_EXT/extract/lung/counts_decontx.h5 is not the "
                   "counts_decontx_content_sha256 of the extract identity (another count file)",
                   "lung: the selection_sha256 attribute of OUT_EXT/extract/lung/counts_decontx.h5 is not the "
                   "selection_sha256 of the extract identity (another count file)"]
    p.write_bytes(b"not an HDF5 file")
    assert pn.extract_check()[0] == ["lung: OUT_EXT/extract/lung/counts_decontx.h5 unreadable (OSError)"]


def test_copy_and_write_follow_the_design_values_of_design_lineages(world):
    # a later pseudotime run on other cells is refused before the external drive is read
    rows = world.lineage_rows["B_plasma"]
    _pseudotime(world, "B_plasma", rows[:20])
    with pytest.raises(pn.CopyError, match=rf"B_plasma: the pseudotime outputs .* \(n_cells 20 != '{len(rows)}'\)"):
        pn.copy(log=_quiet)
    assert not (world.out / pn.COPIES_DIR).exists()
    _pseudotime(world, "B_plasma", rows)
    pn.copy(log=_quiet)
    assert pn.lineage_problems() == []
    # write recomputes the design values always (not only with --expect-run)
    p = world.tables / "design_lineages.csv"
    tab = pd.read_csv(p, dtype=str, keep_default_na=False)
    n_mm = len(world.lineage_rows["mono_macro"])
    tab.loc[tab["lineage"] == "mono_macro", ["n_cells", "n_E_screen"]] = [str(n_mm + 1), "4"]
    tab.to_csv(p, index=False, lineterminator="\n")
    with pytest.raises(pn.PinError, match=re.escape(f"mono_macro: the pseudotime outputs are not those whose design "
                                                    f"values design_lineages.csv records (n_cells {n_mm} != "
                                                    f"'{n_mm + 1}'; n_E_screen 3 != '4')")):
        pn.write()
    assert not (world.tables / pn.TABLE_NAME).exists()
    tab[tab["lineage"] != "AT2_AT1"].to_csv(p, index=False, lineterminator="\n")
    assert "AT2_AT1: 0 rows in design_lineages.csv (one expected)" in pn.lineage_problems()
    tab.drop(columns="n_tf_screen").to_csv(p, index=False, lineterminator="\n")
    assert pn.lineage_problems() == ["{TABLES}/design_lineages.csv has no columns ['n_tf_screen']"]


def test_write_refuses_copies_read_from_another_extract(world):
    pn.copy(log=_quiet)
    mp = marg.paths("lung")["meta"]
    meta = json.loads(mp.read_text())
    meta["extract_identity"] = dict(meta["extract_identity"], sha256="0" * 64)   # a marginals rerun after the copy
    common.write_json(meta, mp)
    with pytest.raises(pn.PinError, match=re.escape("{OUT}/pinned/copy_meta.json: the copies of lung were not read "
                                                    "from the extract that {OUT}/marginals/lung/marginals_meta.json "
                                                    "records (identity_sha256)")):
        pn.write()
    assert not (world.tables / pn.TABLE_NAME).exists()


def _change_extract_at_wait(monkeypatch, n: int, dataset: str = "immune") -> list:
    """Make the ``n``-th load-guard wait of a copy run rewrite the extract cells of ``dataset`` (columns outside the
    pseudotime identity) and re-stamp its identity, as a re-extract during the run does; returns the calls."""
    calls, real = [], pn.wait_for_machine

    def wait(*a, **k):
        calls.append(1)
        if len(calls) == n:
            p = ex.paths(dataset)["cells"]
            cells = pd.read_parquet(p)
            _write_parquet(cells.assign(lib_raw_nondom=cells["lib_raw_nondom"] + 7, **{"10X_run": "runX"}), p)
            _restamp_identity(dataset)
        return real(*a, **k)

    monkeypatch.setattr(pn, "wait_for_machine", wait)
    return calls


@pytest.mark.parametrize("earlier", [False, True], ids=["first_copy", "after_a_finished_copy"])
def test_copy_refuses_an_extract_that_changes_while_the_copies_are_read(world, monkeypatch, earlier):
    if earlier:                               # a finished copy and table: the new run may not keep their record
        _copy_and_write(world)
    calls = _change_extract_at_wait(monkeypatch, 2)          # after the extract check, before the first copy
    with pytest.raises(pn.CopyError, match=re.escape(
            "the extract or its records changed while the copies were read: immune: the extract identity differs "
            "from the extract_identity of {OUT}/marginals/immune/marginals_meta.json (the marginals run read another "
            "extract); immune: identity_sha256 changed (no copy_meta.json written; rerun copy)")):
        pn.copy(log=_quiet)
    assert len(calls) == 1 + len(pn.CELL_COPY_DATASETS) + len(pn.LINEAGES)    # refused after every copy was read
    assert set(pd.read_parquet(_pinned(world, "immune", pn.CELL_COPY))["10X_run"]) == {"runX"}
    assert not _pinned(world, pn.COPY_META).exists()
    with pytest.raises(pn.PinError, match=re.escape("the copies fail the allowlist: copy_meta.json: missing")):
        pn.write()
    if earlier:                               # the earlier table stays, and check flags the rewritten copy
        assert any(b.startswith("{OUT}/pinned/immune/cells_design.parquet: sha256 ") for b in pn.check())
    else:
        assert not (world.tables / pn.TABLE_NAME).exists()


def test_count_copy_records_the_pseudotime_bytes_it_was_made_from(world, monkeypatch):
    # a pseudotime rerun on as many other cells while the AT2_AT1 counts are read
    old = world.lineage_rows["AT2_AT1"]
    new = np.flatnonzero(world.cells["lung"]["in_cap"].to_numpy())[1::3]
    assert len(new) == len(old) and not np.array_equal(new, old)
    made_from = common.sha256_file(ptime.lineage_dir("AT2_AT1") / "cells.parquet")
    real = pn._read_cells_by_genes

    def read(dataset, rows, cols, window=pn.COPY_WINDOW):
        out = real(dataset, rows, cols, window)
        if dataset == "lung":
            _pseudotime(world, "AT2_AT1", new)
        return out

    monkeypatch.setattr(pn, "_read_cells_by_genes", read)
    stale = ("AT2_AT1/counts_decontx_screened_E.h5: made from another {OUT}/pseudotime/AT2_AT1/cells.parquet "
             "(cells_sha256)")
    with pytest.raises(pn.CopyError, match=re.escape(stale)):
        pn.copy(log=_quiet)
    with h5py.File(_pinned(world, "AT2_AT1", pn.COUNT_COPY), "r") as h:
        assert h.attrs["cells_sha256"] == made_from              # the file whose rows the copy holds
    Y = ex.read_counts("lung", "decontx", path=_pinned(world, "AT2_AT1", pn.COUNT_COPY))
    assert (Y != world.counts["lung"][old][:, SCREENED].T).nnz == 0
    with pytest.raises(pn.PinError, match=re.escape(stale)):
        pn.write()
    assert not (world.tables / pn.TABLE_NAME).exists()


def test_copy_respects_the_load_guard(world, monkeypatch):
    monkeypatch.setattr(common, "machine_status", _busy_status)
    real_check = pn.extract_check
    monkeypatch.setattr(pn, "extract_check", lambda *a, **k: pytest.fail("read the external drive while busy"))
    with pytest.raises(pn.MachineBusy, match="--force-busy"):
        pn.copy(log=_quiet)
    monkeypatch.setattr(pn, "extract_check", real_check)
    assert not list((world.out / pn.COPIES_DIR).rglob("*.parquet"))
    assert pn.main(["copy"]) == pn.BUSY_EXIT
    states = iter([_busy_status(), _busy_status()] + [_ok_status()] * 20)
    monkeypatch.setattr(common, "machine_status", lambda **_: next(states))
    monkeypatch.setattr(pn.time, "sleep", lambda s: None)
    pn.copy(wait_min=3, log=_quiet)                                 # waits two polls, then runs
    monkeypatch.setattr(common, "machine_status", _busy_status)
    pn.copy(force_busy=True, log=_quiet)
    monkeypatch.setenv("SAGMB_FORCE_BUSY", "1")
    assert pn.main(["copy"]) == 0


def test_copy_allowlist_flags_other_columns_files_and_axes(world):
    pn.copy(log=_quiet)
    cp = _pinned(world, "immune", pn.CELL_COPY)
    df = pd.read_parquet(cp)
    _write_parquet(df.assign(observation_joinid="x"), cp)
    _pinned(world, "lung", "extra.csv").write_text("a\n1\n")
    with h5py.File(_pinned(world, "B_plasma", pn.COUNT_COPY), "r+") as h:
        h.create_dataset("pairs", data=np.zeros((2, 2)))
        h.attrs["note"] = "x"
    gi = pd.read_parquet(_pinned(world, "AT2_AT1", pn.GENE_INDEX))
    _write_parquet(pd.concat([gi, gi.iloc[:1]], ignore_index=True), _pinned(world, "AT2_AT1", pn.GENE_INDEX))
    bad = "\n".join(pn.copy_problems())
    assert "immune/cells_design.parquet: columns" in bad and "observation_joinid" in bad
    assert "lung/extra.csv: not a permitted copy" in bad
    assert "B_plasma/counts_decontx_screened_E.h5: members ['data', 'indices', 'indptr', 'pairs']" in bad
    assert "attributes not on the allowlist ['note']" in bad
    assert "AT2_AT1/genes_screened_E.parquet: a gene occurs twice" in bad
    assert "AT2_AT1/counts_decontx_screened_E.h5: 5 gene rows, gene index 6" in bad


def test_copy_allowlist_flags_rows_outside_the_subsample_and_stale_sources(world):
    pn.copy(log=_quiet)
    cp = _pinned(world, "lung", pn.CELL_COPY)
    df = pd.read_parquet(cp)
    _write_parquet(df.assign(in_cap=np.arange(len(df)) > 0), cp)
    gt_p = ptime.lineage_dir("mono_macro") / "gene_temporal.parquet"
    gt = pd.read_parquet(gt_p)
    _write_parquet(gt.assign(r2_t=0.5), gt_p)                       # a pseudotime rerun after the copy
    bad = pn.copy_problems()
    assert "lung/cells_design.parquet: rows outside the analysis subsample (in_cap False)" in bad
    assert any(b.startswith("mono_macro/counts_decontx_screened_E.h5: made from another") and "gene_temporal" in b
               for b in bad)


def test_copy_is_not_overwritten_after_f1(world):
    pn.copy(log=_quiet)
    common.write_json({"F1": {"hash": "h", "date": "2026-11-10"}}, common.FREEZE_FILE)
    with pytest.raises(pn.FrozenPins):
        pn.copy(log=_quiet)


# ----------------------------------------------------------------------------
# Write and check
# ----------------------------------------------------------------------------


def test_write_is_canonical_deterministic_and_machine_neutral(world):
    df = _copy_and_write(world)
    p = world.tables / pn.TABLE_NAME
    first = p.read_bytes()
    pn.write()
    assert p.read_bytes() == first
    text = first.decode()
    assert "\r" not in text and text.endswith("\n") and text.splitlines()[0] == "path,sha256,rows"
    assert not PRIVATE.search(text) and str(world.root) not in text
    tab = pd.read_csv(p, dtype=str, keep_default_na=False)
    assert tab["path"].tolist() == [r.path for r in pn.REQUIRED] == sorted(tab["path"])
    assert all(re.fullmatch(r"[0-9a-f]{64}", s) for s in tab["sha256"])
    assert all(re.fullmatch(r"[1-9][0-9]*", s) for s in tab["rows"])
    row = tab.set_index("path")
    assert row.loc["{TABLES}/design_blocks.csv", "sha256"] == common.sha256_file(world.tables / "design_blocks.csv")
    assert row.loc["{TABLES}/design_blocks.csv", "rows"] == "2"                # a quoted two-line field
    assert row.loc["{OUT}/marginals/lung/block_sums.h5", "rows"] == "4"
    assert row.loc["{OUT}/marginals/lung/block_sums.h5", "sha256"] == common.sha256_file(marg.paths("lung")["sums"])
    key = "{OUT}/pinned/B_plasma/counts_decontx_screened_E.h5"
    assert row.loc[key, "sha256"] == ex_stage.content_sha256(_pinned(world, "B_plasma", pn.COUNT_COPY))
    assert row.loc[key, "rows"] == str(len(SCREENED))
    n_in_cap = int(world.cells["immune"]["in_cap"].sum())
    assert row.loc["{OUT}/pinned/immune/cells_design.parquet", "rows"] == str(n_in_cap)
    assert pn.canonical_bytes(df) == first
    assert "{TABLES}/design_qc.csv" not in set(tab["path"])
    assert pn.check() == []


def test_canonical_bytes_sort_by_path_whatever_the_input_order():
    df = pd.DataFrame({"path": ["{TABLES}/b.csv", "{OUT}/z.parquet", "{TABLES}/a.csv"], "sha256": ["1", "2", "3"],
                       "rows": [3, 1, 2], "extra": ["x", "y", "z"]})
    out = pn.canonical_bytes(df)
    assert out == pn.canonical_bytes(df.iloc[::-1]) == pn.canonical_bytes(df.sample(frac=1, random_state=3))
    assert out == b"path,sha256,rows\n{OUT}/z.parquet,2,1\n{TABLES}/a.csv,3,2\n{TABLES}/b.csv,1,3\n"


def test_check_lists_every_difference(world):
    _copy_and_write(world)
    p = world.tables / pn.TABLE_NAME
    (world.tables / "design_runs.csv").write_text("dataset,note\nimmune,changed\n")
    (ptime.lineage_dir("AT2_AT1") / "halves_summary.csv").unlink()
    bad = pn.check()
    assert any(b.startswith("{TABLES}/design_runs.csv: sha256 ") for b in bad)
    assert "{TABLES}/design_runs.csv: 1 rows != listed 2" in bad
    assert "{OUT}/pseudotime/AT2_AT1/halves_summary.csv: missing" in bad
    tab = pd.read_csv(p, dtype=str, keep_default_na=False)
    extra = pd.DataFrame([{"path": "{TABLES}/design_qc.csv", "sha256": "0" * 64, "rows": "2"}])
    p.write_bytes(pn.canonical_bytes(pd.concat([tab.iloc[1:], extra, tab.iloc[:1], tab.iloc[:1]])))
    bad = pn.check()
    assert "{TABLES}/design_qc.csv: listed but not a required input" in bad
    assert f"{tab['path'].iloc[0]}: listed 2 times" in bad
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    assert any("not in canonical form" in b for b in pn.check())
    p.write_text("path,sha256\n")
    assert len(pn.check()) == 1 and "columns" in pn.check()[0]
    p.unlink()
    assert "missing" in pn.check()[0]


def test_unreadable_files_are_listed_or_refused_never_raised(world, capsys):
    _copy_and_write(world)
    plasmode = ptime.lineage_dir("B_plasma") / "plasmode.parquet"
    plasmode.write_bytes(b"not a parquet")
    key = "{OUT}/pseudotime/B_plasma/plasmode.parquet"
    bad = pn.check()
    assert f"{key}: unreadable (ArrowInvalid)" in bad and any(b.startswith(f"{key}: sha256 ") for b in bad)
    with pytest.raises(pn.PinError, match=re.escape(f"refusing to pin: {key}: unreadable (ArrowInvalid)")):
        pn.write()
    with pytest.raises(pn.PinMismatch):
        pn.pinned_path(key)
    _pinned(world, "mono_macro", pn.COUNT_COPY).write_bytes(b"not an HDF5 file")
    _pinned(world, "lung", pn.CELL_COPY).write_bytes(b"not a parquet")
    _pinned(world, "AT2_AT1", pn.GENE_INDEX).write_bytes(b"not a parquet")
    bad = pn.check()
    assert "{OUT}/pinned/mono_macro/counts_decontx_screened_E.h5: unreadable (OSError)" in bad
    assert "mono_macro/counts_decontx_screened_E.h5: unreadable (OSError)" in bad          # the allowlist
    assert "lung/cells_design.parquet: unreadable (ArrowInvalid)" in bad
    assert "AT2_AT1/genes_screened_E.parquet: unreadable (ArrowInvalid)" in bad
    assert not PRIVATE.search("\n".join(bad))
    with pytest.raises(pn.PinMismatch, match=re.escape("counts_decontx_screened_E.h5: unreadable (OSError)")):
        pn.pinned_path("{OUT}/pinned/mono_macro/counts_decontx_screened_E.h5")
    with pytest.raises(pn.PinError, match="the copies fail the allowlist"):
        pn.write()
    capsys.readouterr()
    assert pn.main(["check"]) == 1
    out = capsys.readouterr().out
    assert f"{key}: unreadable (ArrowInvalid)" in out and "differences" in out
    (world.tables / pn.TABLE_NAME).write_bytes(b"\xff\xfe\x00not text")
    bad = pn.check()
    assert len(bad) == 1 and bad[0].startswith(f"{pn.TABLE_NAME}: unreadable (")


def test_write_refuses_missing_inputs_and_unfinished_stage_runs(world):
    with pytest.raises(pn.PinError, match="the copies fail the allowlist"):
        pn.write()                                                 # no copies yet
    pn.copy(log=_quiet)
    (ptime.lineage_dir("B_plasma") / "plasmode.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="plasmode.parquet"):
        pn.write()
    assert not (world.tables / pn.TABLE_NAME).exists()
    _pseudotime(world, "B_plasma", world.lineage_rows["B_plasma"])
    pn.copy(log=_quiet)                                             # the copies follow the rewritten outputs
    marg.paths("lung")["meta"].unlink()
    (ptime.lineage_dir("mono_macro") / ptime.DIAGNOSTICS).unlink()
    gs = marg.paths("immune")["state_genes"]
    _write_parquet(pd.read_parquet(gs).assign(detection=0.9), gs)
    with pytest.raises(pn.PinError) as e:
        pn.write()
    msg = str(e.value)
    assert "{OUT}/marginals/lung/marginals_meta.json missing" in msg
    assert "{OUT}/marginals/immune/state_genes.parquet: bytes differ from the outputs_sha256" in msg
    assert "{OUT}/pseudotime/mono_macro/diagnostics.json missing" in msg
    assert not (world.tables / pn.TABLE_NAME).exists()


def test_write_checks_the_run_that_wrote_the_outputs(world):
    pn.copy(log=_quiet)
    with pytest.raises(pn.PinError, match="written by run '20261027_000000_000000', not 'other'"):
        pn.write(expect_run="other")
    assert len(pn.write(expect_run=RUN)) == 43


def test_write_refuses_to_overwrite_after_f1(world):
    _copy_and_write(world)
    p = world.tables / pn.TABLE_NAME
    before = p.read_bytes()
    common.write_json({"F1": {"hash": "h", "date": "2026-11-10", "sections": ["shared"]}}, common.FREEZE_FILE)
    with pytest.raises(pn.FrozenPins, match="not overwritten"):
        pn.write()
    assert p.read_bytes() == before
    assert pn.main(["write"]) == 1
    common.FREEZE_FILE.write_text("{not json")
    with pytest.raises(common.FreezeError):
        pn.write()


# ----------------------------------------------------------------------------
# The verified reader
# ----------------------------------------------------------------------------


def test_pinned_path_returns_only_verified_listed_files(world):
    with pytest.raises(FileNotFoundError, match="sim_design_inputs.csv missing"):
        pn.pinned_path("{TABLES}/design_blocks.csv")
    _copy_and_write(world)
    key = "{OUT}/marginals/immune/state_genes.parquet"
    assert pn.pinned_path(key) == marg.paths("immune")["state_genes"].resolve()
    assert pn.pinned_path(marg.paths("immune")["state_genes"]) == marg.paths("immune")["state_genes"].resolve()
    assert pn.pinned_path("{OUT}/pinned/AT2_AT1/counts_decontx_screened_E.h5").name == pn.COUNT_COPY
    with pytest.raises(pn.UnlistedInput):
        pn.pinned_path("{TABLES}/design_qc.csv")
    with pytest.raises(pn.UnlistedInput):
        pn.pinned_path(world.out / "marginals" / "kidney" / "state_genes.parquet")
    with pytest.raises(pn.PinError):
        pn.pinned_path(ex.paths("immune")["cells"])                 # the external drive is never pinned
    gs = marg.paths("immune")["state_genes"]
    _write_parquet(pd.read_parquet(gs).assign(detection=0.25), gs)
    with pytest.raises(pn.PinMismatch, match="changed after the pinning"):
        pn.pinned_path(key)
    (world.tables / "design_universe.csv").unlink()
    with pytest.raises(FileNotFoundError, match="pinned file missing"):
        pn.pinned_path("{TABLES}/design_universe.csv")
    with h5py.File(_pinned(world, "mono_macro", pn.COUNT_COPY), "r+") as h:
        h["data"][0] += 1                                           # one count changed in place
    with pytest.raises(pn.PinMismatch):
        pn.pinned_path("{OUT}/pinned/mono_macro/counts_decontx_screened_E.h5")


def test_pinned_path_takes_a_path_as_written_through_a_linked_folder(world, monkeypatch):
    _copy_and_write(world)
    # a lineage folder moved elsewhere inside OUT and linked back: the path a stage builds is the listed one
    d = ptime.lineage_dir("B_plasma")
    store = world.out / "store"
    store.mkdir()
    d.rename(store / "B_plasma")
    d.symlink_to(store / "B_plasma", target_is_directory=True)
    assert pn.check() == []
    key = "{OUT}/pseudotime/B_plasma/gene_temporal.parquet"
    fs = world.out / "pseudotime" / "B_plasma" / "gene_temporal.parquet"      # as design_thresholds builds it
    assert pn.input_key(fs) == pn.input_key(str(fs)) == key
    assert pn.pinned_path(fs) == pn.pinned_path(key) == (store / "B_plasma" / "gene_temporal.parquet").resolve()
    # resolved only when the path has a '..' part after its root or reaches a root through a link from outside it
    sg = "{OUT}/marginals/immune/state_genes.parquet"
    alias = world.root / "alias"
    alias.symlink_to(world.out / "marginals", target_is_directory=True)
    assert pn.input_key(world.out / "marginals" / "lung" / ".." / "immune" / "state_genes.parquet") == sg
    assert pn.input_key(alias / "immune" / "state_genes.parquet") == sg
    assert pn.pinned_path(alias / "immune" / "state_genes.parquet") == pn.pinned_path(sg)
    # a '..' after the linked lineage folder: os.path.abspath would drop it together with the link and name the
    # listed mono_macro file, while the path names {OUT}/store/mono_macro/..., a file that is not listed
    dotdot = world.out / "pseudotime" / "B_plasma" / ".." / "mono_macro" / "gene_temporal.parquet"
    assert pn.input_key(dotdot) == "{OUT}/store/mono_macro/gene_temporal.parquet"
    with pytest.raises(pn.UnlistedInput):
        pn.pinned_path(dotdot)
    # every refusal of a listed path applies to the path as written: a listed folder linked onto the external drive
    lung = world.out / pn.COPIES_DIR / "lung"
    lung.rename(world.out_ext / "lung")
    lung.symlink_to(world.out_ext / "lung", target_is_directory=True)
    for form in ("{OUT}/pinned/lung/cells_design.parquet", lung / pn.CELL_COPY):
        with pytest.raises(pn.PinError, match=re.escape("'{OUT}/pinned/lung/cells_design.parquet' resolves outside")):
            pn.pinned_path(form)
    # and a link in TABLES that leads into OUT names no {OUT} file
    (world.tables / "alias.parquet").symlink_to(marg.paths("immune")["genes"])
    for form in ("{TABLES}/alias.parquet", world.tables / "alias.parquet"):
        with pytest.raises(pn.PinError, match=re.escape("'{TABLES}/alias.parquet' resolves outside {TABLES}")):
            pn.input_key(form)
    # OUT itself given through a link: a path is matched against the root as written and resolved
    out_link = world.root / "out_link"
    out_link.symlink_to(world.out, target_is_directory=True)
    monkeypatch.setattr(common, "OUT", out_link)
    for p in (out_link / "marginals" / "immune" / "state_genes.parquet",
              world.out / "marginals" / "immune" / "state_genes.parquet"):
        assert pn.input_key(p) == sg
        assert pn.pinned_path(p) == marg.paths("immune")["state_genes"].resolve()
    # the linked lineage folder through OUT's resolved location (a caller may pass a resolved root, as
    # design_thresholds.load_entry6_inputs(out=...) allows): the path made absolute, links not followed, is matched
    # against the resolved root before the path resolved, which names {OUT}/store/..., an unlisted file
    assert pn.input_key(fs) == key
    assert pn.pinned_path(fs) == pn.pinned_path(key) == (store / "B_plasma" / "gene_temporal.parquet").resolve()
    # a path and OUT written in different forms (one relative, one absolute) through OUT's link: the path made
    # absolute is matched against the root made absolute, links not followed, before either is resolved, and the
    # key such a match gives must pass resolve (the listed lung folder linked onto the external drive)
    monkeypatch.chdir(world.root)
    for out_form, path_form in ((out_link, Path("out_link")), (Path("out_link"), out_link)):
        monkeypatch.setattr(common, "OUT", out_form)
        p = path_form / "pseudotime" / "B_plasma" / "gene_temporal.parquet"
        assert pn.input_key(p) == key
        assert pn.pinned_path(p) == pn.pinned_path(key) == (store / "B_plasma" / "gene_temporal.parquet").resolve()
        with pytest.raises(pn.PinError, match=re.escape("'{OUT}/pinned/lung/cells_design.parquet' resolves outside")):
            pn.input_key(path_form / pn.COPIES_DIR / "lung" / pn.CELL_COPY)


def test_input_key_matches_a_root_with_a_dotdot_part_only_as_it_resolves(world, monkeypatch):
    # OUT written with a '..' after a linked folder names deep/out, while os.path.abspath drops the '..' with the link
    # and names world.out: a path under world.out lies outside OUT and is refused, never taken for a listed file
    _copy_and_write(world)
    deep = world.root / "deep"
    shutil.copytree(world.out, deep / "out", symlinks=True)
    (deep / "sub").mkdir()
    (world.root / "lnk").symlink_to(deep / "sub", target_is_directory=True)
    monkeypatch.setattr(common, "OUT", world.root / "lnk" / ".." / "out")
    sg = "{OUT}/marginals/immune/state_genes.parquet"
    real = deep / "out" / "marginals" / "immune" / "state_genes.parquet"
    for p in (common.OUT / "marginals" / "immune" / "state_genes.parquet", real):
        assert pn.input_key(p) == sg
        assert pn.pinned_path(p) == real.resolve()
    # outside OUT: a path under world.out, and one that a '..' after the root as written takes out of it (resolved,
    # not matched part by part)
    for p in (world.out / "marginals" / "immune" / "state_genes.parquet", str(common.OUT / ".." / "elsewhere.csv")):
        with pytest.raises(pn.PinError, match="not under"):
            pn.input_key(p)
    with pytest.raises(pn.PinError, match="not under"):
        pn.pinned_path(world.out / "marginals" / "immune" / "state_genes.parquet")
    assert pn.check() == []
    # a lineage folder linked elsewhere inside that OUT: the path a stage builds from OUT as written, through the
    # link, is the listed one (matched against the root as written, part by part)
    store = deep / "out" / "store"
    store.mkdir()
    (deep / "out" / "pseudotime" / "B_plasma").rename(store / "B_plasma")
    (deep / "out" / "pseudotime" / "B_plasma").symlink_to(store / "B_plasma", target_is_directory=True)
    key = "{OUT}/pseudotime/B_plasma/gene_temporal.parquet"
    fs = ptime.lineage_dir("B_plasma") / "gene_temporal.parquet"
    assert ".." in fs.parts and pn.input_key(fs) == key
    assert pn.pinned_path(fs) == pn.pinned_path(key) == (store / "B_plasma" / "gene_temporal.parquet").resolve()
    assert pn.check() == []


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def test_cli_copy_write_check(world, capsys):
    assert pn.main(["copy"]) == 0
    assert pn.main(["write"]) == 0
    out = capsys.readouterr().out
    sha = common.sha256_file(world.tables / pn.TABLE_NAME)
    assert f"43 rows, sha256 {sha}" in out
    assert pn.main(["check"]) == 0 and "sim_design_inputs.csv OK" in capsys.readouterr().out
    (world.tables / "design_states.csv").write_text("dataset\nimmune\n")
    assert pn.main(["check"]) == 1
    assert "{TABLES}/design_states.csv: sha256" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        pn.main(["copy", "--wait-busy"])


# ----------------------------------------------------------------------------
# The committed table and the real files
# ----------------------------------------------------------------------------


def test_committed_table_lists_every_required_input():
    if common.PRESPECIFIED["pending_f1"]:
        pytest.skip("the F1 sections are pending; sim_design_inputs.csv is written at the F1 write")
    p = common.TABLES / pn.TABLE_NAME
    assert p.exists(), "run: python -m sagmb.data.pinning copy && python -m sagmb.data.pinning write"
    tab = pn.read_table(p)
    assert tab["path"].tolist() == [r.path for r in pn.REQUIRED]
    assert pn.canonical_bytes(tab) == p.read_bytes()
    assert not PRIVATE.search(p.read_text())
    assert all(re.fullmatch(r"[0-9a-f]{64}", s) for s in tab["sha256"])
    assert all(re.fullmatch(r"[1-9][0-9]*", s) for s in tab["rows"])
    for _, r in tab[tab["path"].str.startswith("{TABLES}/")].iterrows():   # committed tables: current hashes
        assert common.sha256_file(pn.resolve(r["path"])) == r["sha256"], r["path"]


@pytest.mark.data
def test_real_pinned_inputs_match_the_table():
    p = common.TABLES / pn.TABLE_NAME
    if not p.exists():
        pytest.skip("no sim_design_inputs.csv (written at the F1 write)")
    tab = pn.read_table(p)
    absent = [k for k in tab["path"] if not pn.resolve(k).exists()]
    if absent:
        pytest.skip(f"pinned files absent: {absent[:3]}")
    assert pn.check() == []


# ----------------------------------------------------------------------------
# The drafted key texts the key lists rest on (-m key_files)
# ----------------------------------------------------------------------------

# phrases of the drafted F1 key texts that put a key on a row whose file its own text does not name, and the inputs
# clause that only bounds the inputs of sim_cond and so puts sim.cond_sequencing on no row (Required)
KEY_ANCHORS = {
    "sim.design_inputs": ("C1 S5: blocks and n_r (design_blocks)",
                          "C2: q_root and q_term (design_lineages, sim.leadlag_root)"),
    "sim.leadlag_inputs": ("the pseudo-state shares of sim.leadlag_root",
                           "N_L = 31,779 / 18,641 / 2,794 lineage cells with a finite DPT",
                           "the scalars that the sim keys use and that no committed table holds",
                           "the number J_L of the lineage's evaluable E2 pairs (leadlag.pair_sets, a one-gene screen)",
                           "for sim.leadlag_plasmode only"),
    "sim.replicate_policy": ("which only the pinned inputs give (an expected testable fraction, a pool share, a "
                             "per-replicate FDP SD)",),
    "sim.cond_s4b": ("the marginals edge-set and block tables pinned by sim_design_inputs.csv",
                     "d_TF,l and d_target,l the block's in-cap detection of each gene, block sums n_nonzero / n_cells",
                     "every E1 edge, its eligible edge-states, donors, units and label-block in-cap counts"),
    "sim.cond_generator": ("both from the marginals block sums n_cells, sum_loglib and sumsq_loglib of the in-cap "
                           "group", "the medians over the immune E1 edge-states at J_min = 5"),
    "sim.cond_s1": ("among these states (marginals block sums",),
    "sim.cond_run": ("the 3p label blocks of the regime-eligible immune states with in-cap cells in >= 2 runs "
                     "(design_runs.csv;",),
    "sim.cond_metrics": ("the rows of design_libraries.csv with dataset immune, stratum 3p and regime_eligible True",),
    "sim.cond_sequencing": ("the per-edge-state donor sets of E1 are products of one-gene block indicators, as in the "
                            "marginals edge_sets table",
                            "inputs: only the committed design tables, the marginals and extract design outputs pinned "
                            "by sim_design_inputs.csv", "(sim.design_inputs (a)-(d); S4b and S5 read the list at J*)"),
    "sim.cond_s5": ("lung-like arm (arm=lung): the real lung design with 200 profiles from the lung pairs of cond.lung "
                    "and their lung marginals",),
    "shared.edge_sets": ("stored as a one-gene membership list (dataset, set, j_min, lineage, tf, target)",
                         "with the TF a Lambert TF in U and the target in U", "both genes are in U_k"),
    "shared.outcome_blindness_rule": ("(a) sim.leadlag_inputs reads, for sim.leadlag_plasmode, the decontX counts of "
                                      "the 150 plasmode TFs",
                                      "from the same pinned copy of each lineage's screened E-gene counts",
                                      "from which it uses the monotonicity class and the half-rise bin of "
                                      "leadlag.matching only inside the draw",
                                      "after F2 the C2 application stage recomputes the matching table from the same "
                                      "pinned inputs"),
    "sim.leadlag_plasmode": ("the TF's counts are read one gene at a time (sim.leadlag_inputs)",),
    "sim.leadlag_mimic": ("AT2_AT1 is mimicked only in Tier 2",
                          "q_TF (q_tgt) is the mean over L's screened TFs (screened E2 targets)"),
    "leadlag.pair_sets": ("both genes in the dataset's U at shared.universe_detection",),
    "sim.leadlag_truth": ("mimic designs: the libraries of L's cells with u within 0.01 of u*",
                          "the mimic's tau(u*) for the ordering genes"),
    "sim.leadlag_dgp": ("the core, one-factor and M10 designs from B_plasma",
                        "the TF, target and pool genes of sim.leadlag_m10",
                        "copies the lineage detection p_g (detect_frac) and the R2_t r_g of a gene drawn with "
                        "replacement from L's E_extra genes (gene_temporal.parquet"),
    "sim.leadlag_m10": ("(p, r) drawn from B_plasma's screened TFs",
                        "(p, r) drawn from B_plasma's screened E2 targets"),
    "sim.leadlag_mechanisms": ("drawn with replacement from L's screened TFs and screened E2 targets "
                               "(gene_temporal.parquet", "the M10 design as sim.leadlag_m10 states"),
    "sim.leadlag_metrics": ("the donor-rule outcome with the per-tertile minimum scaled by n/N_L",
                            "fidelity diagnostics, simulated against real: the deciles of detection and R2_t of the "
                            "ordering genes",
                            "Cramer's V of donor x u decile, Spearman(lib, u), the half-sample Spearman with the "
                            "full-data u"),
    "leadlag.diagnostics": ("Cramer's V of donor and of tissue x u decile",
                            "the median and minimum half Spearman with the full-data u"),
    "assoc.e4": ("E4 is built from one-gene indicators and design quantities only (block detection, U_k and the "
                 "pseudotime stage's R2_t)",
                 "For the DoRothEA A/B and TRRUST v2 sensitivities of assoc.sensitivities it builds E1 and E2 itself, "
                 "from the same one-gene indicators, by the rule of shared.edge_sets",
                 "For each E4 edge it writes Lambda_e, the eligible states and, per state, the donors with an "
                 "eligible unit for the edge", "AT2_AT1 is not used"),
    "assoc.score_l": ("The DPT is re-estimated on the lineage cells (leadlag.lineage_cells, "
                      "leadlag.lineage_tissue_rule) of the half's donors",
                      "on the lineage's O genes (leadlag.gene_split)",
                      "The per-half pseudotimes of the 50 splits are computed by stage assoc_design before F2 "
                      "(ordering genes only)"),
    "motifs.objects": ("U_k of that state (marginals state_genes.parquet, in_U_10pct)",),
    "sim.motifs_real_design_inputs": ("the U membership of dataset_genes.parquet (in_U_10pct)",),
}
# keys whose texts name a committed design table only for the real-data application, and sim.design_inputs, which
# requires every row (Required): every other key whose text names a design table is on that table's row
APPLICATION_TABLE_KEYS = ("motifs.cells", "motifs.objects", "assoc.score_m", "leadlag.diagnostics", "leadlag.m7",
                          "leadlag.placebo_details", "sim.design_inputs")


def _strings(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from _strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from _strings(v)
    elif isinstance(o, str):
        yield o


@pytest.mark.data
@pytest.mark.key_files
def test_drafted_key_texts_hold_the_readings_of_the_key_lists(draft_key_files):
    files = draft_key_files
    sha = {p.name: common.sha256_file(p) for p in files}
    texts = {k["key"]: "\n".join(_strings(k["text"])) for p in files
             for k in json.loads(p.read_text(encoding="utf-8"))["keys"]}
    for section, keys in common.PRESPECIFIED.items():
        if isinstance(keys, dict):
            for k, v in keys.items():
                texts.setdefault(f"{section}.{k}", "\n".join(_strings(v)))
    unknown = sorted({k for r in pn.REQUIRED for k in r.keys} - set(texts))
    assert unknown == [], f"keys of REQUIRED that are neither drafted nor PRESPECIFIED ({sha}): {unknown}"
    missing = {k: [a for a in phrases if a not in texts.get(k, "")] for k, phrases in KEY_ANCHORS.items()}
    assert {k: v for k, v in missing.items() if v} == {}, f"phrases not in the key texts {sha}"
    # a key whose text names a design table, as the source of the S1 values it quotes too, is on that table's row
    # (and no key names one of the four tables that are not rows)
    tables = {t: () for t in ("donors", "qc", "run_ladder", "state_review")} | pn.DESIGN_TABLE_KEYS
    off_row = {t: sorted(k for k, s in texts.items() if re.search(rf"\bdesign_{t}\b", s)
                         and k not in listed + APPLICATION_TABLE_KEYS) for t, listed in tables.items()}
    assert {t: v for t, v in off_row.items() if v} == {}, f"keys that name a design table off its row {sha}"
