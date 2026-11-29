"""Tests of the lead-lag real-data example (``sagmb.leadlag.app_example``) on synthetic data only.

One check per piece of the module: the rule outcomes it reads, the CollecTRI sign, the symbol mapping, the
evaluability screen, the pair-set steps, the stored halves, the half-sample block, its long table, M10 and its
labels, the split naive methods, the expected two-group curves, the placebo intervals, Holm, and the tables from a
synthetic run end to end.  No real file is read: the loader, the references and the pinned-file check are
replaced by synthetic stand-ins.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from sagmb.leadlag import app_example as app
from sagmb.leadlag import curves as cv
from sagmb.leadlag import m10
from sagmb.leadlag import pipeline as pl

TINY = app.Budget(b_perm=49, b_boot=19, b_m1=9, b_m3=5, b_m4=9, b_m5z=9, b_m6=5, b_m13=5, n_halves=4,
                  n_two_group=2, n_proj=1, n_m13_placebo=1, n_reorder=2, n_extra=2, b_extra=49)
N_CELLS, N_DONORS, N_GENES, N_TF = 480, 8, 40, 6


# ----------------------------------------------------------------------------
# A synthetic lineage on disk and in memory
# ----------------------------------------------------------------------------


def _switch_table(path, calls="calls", role="tested", donor_pass="pass"):
    rows = [
        {"entry": 4, "clause": "entry", "candidate": "0.1", "value": "0.1", "outcome": "evaluated"},
        {"entry": 5, "clause": "entry", "candidate": "B_plasma", "value": calls, "outcome": "evaluated"},
        {"entry": 5, "clause": "(i)", "candidate": "B_plasma", "value": "", "pass": donor_pass,
         "outcome": "evaluated"},
        {"entry": 5, "clause": "(i)", "candidate": "mono_macro", "value": "", "pass": "fail", "outcome": "evaluated"},
        {"entry": 6, "clause": "entry", "candidate": "B_plasma", "value": role, "outcome": "evaluated"},
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _synthetic(tmp_path):
    """A lineage of N_CELLS cells and N_GENES genes (the first N_TF are TFs) along a known time, with its
    pseudotime-stage folder (cells, halves, placebos) under ``tmp_path / 'pt' / 'B_plasma'``."""
    rs = np.random.default_rng(7)
    n = N_CELLS
    u_true = np.sort(rs.uniform(0, 1, n))
    donor_names = np.array([f"D{d}" for d in range(N_DONORS)])
    donor = rs.integers(0, N_DONORS, n)
    lib = rs.uniform(2000, 5000, n)
    centre = rs.uniform(0.2, 0.8, N_GENES)
    width = rs.uniform(0.08, 0.3, N_GENES)
    pulse = np.arange(N_GENES) % 2 == 0
    shape = np.where(pulse[None, :], np.exp(-0.5 * ((u_true[:, None] - centre) / width) ** 2),
                     1 / (1 + np.exp(-(u_true[:, None] - centre) / width)))
    rate = 1e-4 * (0.5 + 4 * shape) * np.exp(0.1 * rs.normal(size=N_DONORS))[donor][:, None]
    Y = rs.poisson(lib[:, None] * rate)
    X = pl.evaluation_expression(Y, lib)
    u = pl.oracle_ordering(u_true).u
    root = u < 0.5
    cells = pd.DataFrame({"row": np.arange(n) * 3 + 11, "donor": donor_names[donor], "tissue": "T",
                          "state": np.where(root, "B cell", "plasma cell"), "lib_decontx_nondom": lib,
                          "dpt": u_true * 2, "u": u, "finite": True, "root_state": root})
    ens = np.array([f"ENSG{k:011d}" for k in range(N_GENES)])
    sym = np.array([f"G{k}" for k in range(N_GENES)])
    nz = cv.n_nonzero(X)
    st = pl.run_statistics(u, donor, X, [0], [1])
    genes = pd.DataFrame({"ensembl_id": ens, "symbol": sym, "is_tf": np.arange(N_GENES) < N_TF, "gene_class": "",
                          "n_nonzero": nz, "n_cells": n, "detect_frac": nz / n,
                          "mean_log": np.asarray(X.mean(axis=0)).ravel(), "set": "E_forced", "r2_t": st.r2_t,
                          "r2_t_unadjusted": st.r2_t})
    pt = tmp_path / "pt" / "B_plasma"
    (pt / "halves").mkdir(parents=True)
    cells.to_parquet(pt / "cells.parquet")
    # four donor halves in two complementary pairs, each with its own u (a re-ranked noisy copy) and placebos
    recs, hv = [], []
    tg = pd.DataFrame({"row": cells["row"]})
    pr = pd.DataFrame({"row": cells["row"]})
    for j in range(app.N_TWO_GROUP):
        tg[f"u_two_group{j:02d}"] = pl.two_group_ordering(root, np.random.default_rng(100 + j)).u
    for j in range(app.N_PROJ):
        pr[f"u_proj{j:02d}"] = pl.oracle_ordering(u_true + rs.normal(scale=0.5, size=n)).u
    pr["u_libsize"] = pl.oracle_ordering(lib).u
    tg.to_parquet(pt / "placebo_two_group.parquet")
    pr.to_parquet(pt / "placebo.parquet")
    for pid in range(2):
        perm = rs.permutation(N_DONORS)
        for side, ds in (("a", perm[:4]), ("b", perm[4:])):
            h = 2 * pid + (side == "b")
            idx = np.flatnonzero(np.isin(donor, ds))
            uh = pl.oracle_ordering(u_true[idx] + rs.normal(scale=0.02, size=idx.size)).u
            recs.append({"half_id": h, "pair_id": pid, "side": side, "donors": sorted(donor_names[ds].tolist())})
            hv.append(pd.DataFrame({"kind": "donor", "half_id": h, "pair_id": pid, "row": cells["row"].to_numpy()[idx],
                                    "dpt": uh, "u": uh}))
            plc = pd.DataFrame({"row": cells["row"].to_numpy()[idx]})
            for c in pr.columns[1:]:
                plc[c] = pl.oracle_ordering(pr[c].to_numpy()[idx]).u.astype(np.float32)
            for j in range(app.N_TWO_GROUP):
                plc[f"u_two_group{j:02d}"] = pl.two_group_ordering(root[idx], np.random.default_rng(200 + h)).u
            plc.to_parquet(pt / "halves" / f"donor_h{h:03d}_placebo.parquet")
    (pt / "halves" / "design.json").write_text(json.dumps({"kinds": {"donor": recs}}))
    pd.concat(hv, ignore_index=True).to_parquet(pt / "halves.parquet")
    lin = app.Lineage(name="B_plasma", cells=cells, donor=donor.astype(np.int64), donor_names=donor_names,
                      u=u, dpt=u_true * 2, root=root, state=cells["state"].to_numpy(), states=["B cell", "plasma cell"],
                      X=X, genes=genes.copy(), gene_split=genes.copy(), r2_all=genes.set_index("ensembl_id")["r2_t"],
                      pt_dir=pt)
    return lin


def _references(lin):
    """CollecTRI-like pairs: each TF to every fifth gene (and to the next TF); DoRothEA and TRRUST subsets;
    exclusions = CollecTRI."""
    sym = lin.genes["symbol"].to_numpy()
    rows = [(sym[a], sym[b]) for a in range(N_TF) for b in range(N_GENES)
            if (b >= N_TF and (b - a) % 5 == 0) or b == (a + 1) % N_TF]
    col = pd.DataFrame(rows, columns=["tf_symbol", "target_symbol"]).assign(sign=1.0)
    col.loc[::5, "sign"] = -1.0
    return {"collectri": col, "dorothea_ab": col.iloc[::2].assign(sign=1.0), "trrust": col.iloc[::3].assign(sign=1.0),
            "exclusion": col[["tf_symbol", "target_symbol"]]}


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("app_leadlag")
    lin = _synthetic(tmp)
    return tmp, lin


@pytest.fixture
def prepared(synth, monkeypatch):
    tmp, lin = synth
    refs = _references(lin)
    monkeypatch.setattr(app, "load", lambda lineage: lin)
    monkeypatch.setattr(app, "reference_symbol_pairs", lambda name: refs[name])
    monkeypatch.setattr(app.pinning, "pinned_path", lambda p: p)
    return tmp, app.prepare("B_plasma")


# ----------------------------------------------------------------------------
# Pieces
# ----------------------------------------------------------------------------


def test_rule_outcomes_reads_the_entry_rows(tmp_path):
    out = app.rule_outcomes(_switch_table(tmp_path / "s.csv"))
    assert out["lambda"] == 0.1
    assert out["m7_calls"]["B_plasma"] == "calls" and out["m7_calls"]["mono_macro"] == "descriptive"
    assert out["theta_s_role"]["B_plasma"] == "tested" and out["theta_s_role"]["mono_macro"] == "descriptive"
    off = app.rule_outcomes(_switch_table(tmp_path / "t.csv", donor_pass="fail"))
    assert off["m7_calls"]["B_plasma"] == "descriptive" and off["theta_s_role"]["B_plasma"] == "descriptive"


def test_collectri_sign_is_minus_only_for_pure_inhibition():
    rec = pd.DataFrame({"source_genesymbol": ["a", "a", "a", "a", "a"], "target_genesymbol": ["b", "c", "d", "d", "c"],
                        "is_stimulation": [True, False, False, True, False],
                        "is_inhibition": [False, True, True, False, True]})
    out = app.collectri_signs(rec).set_index("target_symbol")["sign"]
    assert out.to_dict() == {"B": 1.0, "C": -1.0, "D": 1.0}


def test_map_pairs_expands_duplicate_symbols_and_drops_self_pairs():
    gs = pd.DataFrame({"symbol": ["A", "B", "B", "C"], "ensembl_id": ["e1", "e2", "e3", "e1"]})
    sym = pd.DataFrame({"tf_symbol": ["A", "A", "C", "X"], "target_symbol": ["B", "C", "A", "A"], "sign": [1, -1, 1, 1]})
    out = app.map_pairs(sym, app.symbol_index(gs))
    assert set(zip(out["tf"], out["target"])) == {("e1", "e2"), ("e1", "e3")}     # A-C and C-A are e1-e1
    assert out["sign"].tolist() == [1.0, 1.0]


def test_gene_screen_counts_detection_exactly():
    gs = pd.DataFrame({"ensembl_id": ["a", "b", "c", "d"], "n_nonzero": [10, 9, 50, 50], "n_cells": [100] * 4,
                       "gene_class": ["", "", "", "rp"], "is_tf": [True, False, False, False]})
    r2 = pd.Series({"a": 0.01, "b": 0.5, "c": np.nan, "d": 0.5})
    s = app.gene_screen(gs, r2, 0.10)
    assert s["detected"].tolist() == [True, False, True, True]
    assert s["screened"].tolist() == [True, False, False, False]


def test_build_pair_set_steps_partition_the_failing_pairs(synth):
    _, lin = synth
    refs = _references(lin)
    lin2 = app.Lineage(**{**lin.__dict__, "r2_all": lin.r2_all.where(lin.r2_all.index != lin.genes["ensembl_id"][7],
                                                                      0.0)})
    pairs, steps = app.build_pair_set(lin2, refs["collectri"], "e2", 0.10)
    st = pd.DataFrame(steps).set_index("step")["n_pairs"]
    assert st["screened (evaluable)"] == len(pairs)
    assert st["lineage detection"] - st["fails R2_t only"] == len(pairs)
    assert st["fails: TF only"] + st["fails: target only"] + st["fails: both"] == st["outside excluded classes"] - len(pairs)
    assert lin.genes["ensembl_id"][7] not in set(pairs["target"])


def test_stored_halves_give_each_half_its_own_u(synth):
    _, lin = synth
    sh = app.StoredHalves(lin, pinned=False)
    assert len(sh.halves) == 4 and all(h.r == 1.0 for h in sh.halves)
    o = sh.half(sh.halves[1])
    assert np.isfinite(o.u).sum() == sh.halves[1].n_cells and np.isnan(o.u[np.setdiff1d(np.arange(lin.n),
                                                                                          o.cells)]).all()
    p = sh.with_column("u_libsize").half(sh.halves[1])
    assert np.array_equal(np.isfinite(p.u), np.isfinite(o.u)) and not np.allclose(p.u[o.cells], o.u[o.cells])


def test_m7_block_equals_the_pipeline_block_on_the_same_halves(synth):
    _, lin = synth
    sh = app.StoredHalves(lin, pinned=False)
    full = app.full_stats(lin, lin.u, np.arange(N_TF), np.arange(N_TF, 2 * N_TF))
    a = app.m7_block(lin, full, sh)
    kept = pl.KeptOrderings(sh.halves, [sh.half(h) for h in sh.halves])
    b = pl.m7_block(lin.X, lin.donor, full.ix, full.iy, full, sh.halves, kept, state=lin.state, states=lin.states)
    np.testing.assert_array_equal(a.theta_p.variance, b.theta_p.variance)
    np.testing.assert_array_equal(a.theta_s.estimate, b.theta_s.estimate)
    c = app.m7_block(lin, full, sh, theta_s=False)
    assert np.isnan(c.theta_s.estimate).all()
    np.testing.assert_array_equal(c.theta_p.estimate, a.theta_p.estimate)


def test_m7_frame_has_one_row_per_pair_statistic_and_window(synth):
    _, lin = synth
    sh = app.StoredHalves(lin, pinned=False)
    full = app.full_stats(lin, lin.u, np.arange(N_TF), np.arange(N_TF, 2 * N_TF))
    res = app.m7_block(lin, full, sh)
    f = app.m7_frame(res, np.arange(N_TF), "primary")
    tp = f[f["statistic"] == "theta_P"]
    assert len(tp) == N_TF * len(app.WINDOWS)
    assert (f[f["statistic"] == "theta_S"]["pair"].isin(np.flatnonzero(full.landmark))).all()
    row = tp[(tp["pair"] == 0) & np.isclose(tp["window"], 0.1)].iloc[0]
    assert row["estimate"] == res.theta_p.estimate[0, 1] and row["p"] == res.theta_p.ref().p[0, 1]


def test_m10_rows_reproduce_t_and_their_labels(prepared):
    _, prep = prepared
    rows1, _ = app.m10_analysis(prep, prep.full, "e2", "e2.u", TINY)
    rows2, _ = app.m10_analysis(prep, prep.full, "e2", "e2.u", TINY)
    assert [r["p_T"] for r in rows1] == [r["p_T"] for r in rows2]
    pairs = prep.union[prep.union["in_e2"]]
    found = app.do_match(prep.lin, prep.full, prep.reference["primary"], pairs, prep.excluded, "e2.u")
    con = m10.contributions(prep.full.fit.m, found, app.WINDOWS, gene_col=prep.reference["primary"])
    for r, lam in zip(rows1, app.WINDOWS):
        assert r["T"] == pytest.approx(con[lam].T) and 0 < r["p_T"] <= 1
        assert r["lo_T"] <= r["hi_T"]


def test_naive_methods_split_over_pair_blocks_equal_the_unsplit_call(synth, monkeypatch):
    _, lin = synth
    ix, iy = np.repeat(np.arange(N_TF), 3), np.arange(N_TF, N_TF + 3 * N_TF)
    full = app.full_stats(lin, lin.u, ix, iy)
    sel = np.ones(ix.size, dtype=bool)
    sign = np.where(np.arange(ix.size) % 4 == 0, -1.0, 1.0)
    whole = app.naive_frames(lin, full, sel, sign, lin.dpt / lin.dpt.max(), lin.u, TINY, "u", methods=("M1", "M13"))
    monkeypatch.setattr(app, "PAIR_BLOCK", 5)
    split = app.naive_frames(lin, full, sel, sign, lin.dpt / lin.dpt.max(), lin.u, TINY, "u", methods=("M1", "M13"))
    pd.testing.assert_frame_equal(whole.reset_index(drop=True), split.reset_index(drop=True))


def test_expected_two_group_asymmetry_is_zero_for_a_gene_with_itself(prepared):
    tmp, prep = prepared
    u = prep.union.copy()
    e2 = u.index[u["in_e2"]]
    u.loc[e2[0], "iy"] = u.loc[e2[0], "ix"]                 # one pair becomes (TF, TF)
    full = app.full_stats(prep.lin, prep.lin.u, u["ix"].to_numpy(), u["iy"].to_numpy())
    prep2 = app.Prepared(prep.lin, prep.sets, prep.steps, u, full, prep.reference, prep.excluded)
    exp = app.expected_two_group(prep2, TINY, tmp / "exp_test")
    assert len(exp) == len(e2)
    assert exp.loc[exp["pair"] == e2[0], "a_expected_L010"].iloc[0] == pytest.approx(0.0, abs=1e-12)


def test_placebo_intervals_and_labels():
    pooled = app._rate_row([1, 2, 0, 1], [50, 50, 50, 50], pooled=True)
    assert pooled["n_events"] == 4 and pooled["lo"] < pooled["rate"] < pooled["hi"]
    assert pooled["lo"] <= pooled["lo_uncorrected"] and pooled["hi"] >= pooled["hi_uncorrected"]
    one = app._rate_row([1, 0, 0], [1, 1, 1], pooled=False)
    assert one["rate"] == pytest.approx(1 / 3) and one["lo"] > 0
    assert app._label(0.03, 0.07) == "calibrated" and app._label(0.01, 0.2) == "of unclear calibration"


def test_holm_skips_missing_p_values():
    out = app._holm({"a": 0.01, "b": 0.04, "c": math.nan})
    assert out["a"] == pytest.approx(0.02) and out["b"] == pytest.approx(0.04) and math.isnan(out["c"])


def test_tables_from_a_synthetic_run(prepared, tmp_path):
    tmp, prep = prepared
    root = tmp_path / "out" / "B_plasma"
    rules = app.rule_outcomes(_switch_table(tmp_path / "s.csv"))
    app.part_primary(prep, root, TINY, rules)
    app.part_placebo(prep, root, TINY)
    app.part_extra(prep, root, TINY)
    design = tmp_path / "design"
    design.mkdir()
    pd.DataFrame([{"edge_set": "E2 lineage detection", "lineage": "B_plasma", "detection_threshold": 0.1,
                   "n_pairs": 1}]).to_csv(design / "design_edge_sets.csv", index=False)
    pd.DataFrame([{"lineage": "B_plasma", "n_cells": N_CELLS, "n_donors": N_DONORS, "kish_donors": 7.5,
                   "n_donors_rule": 8, "donor_rule_pass": True, "donor_half_spearman_median": 0.9,
                   "donor_half_spearman_min": 0.8, "proj_placebo_abs_spearman_median": 0.3,
                   "libsize_placebo_spearman": 0.1, "gap": 0.1, "gap_flag": False}]).to_csv(
        design / "design_lineages.csv", index=False)
    out = tmp_path / "tables"
    out.mkdir()
    written = app.tables(root.parent, out, design_dir=design, pt_root=tmp / "pt",
                         switch_table=tmp_path / "s.csv")
    names = {p.name for p in written}
    assert {"app_leadlag_methods.csv", "app_leadlag_m10.csv", "app_leadlag_placebo.csv", "app_leadlag_calls.csv",
            "app_leadlag_robustness.csv"} <= names
    meth = pd.read_csv(out / "app_leadlag_methods.csv")
    assert {"M1", "M3", "M13", "M7", "M8"} <= set(meth["method"])
    m7 = meth[(meth["method"] == "M7") & np.isclose(meth["window"], 0.1)].iloc[0]
    assert m7["n_pairs"] == int(prep.union["in_e2"].sum())
    plc = pd.read_csv(out / "app_leadlag_placebo.csv")
    assert (plc[(plc["method"] == "M10") & (plc["draw_set"] == "all")]["n_draws"] == TINY.n_two_group +
            TINY.n_extra).all()
    rob = pd.read_csv(out / "app_leadlag_robustness.csv")
    assert rob["label"].nunique() == 1 and "the in-sample pseudotime" in rob["label"].iloc[0]
