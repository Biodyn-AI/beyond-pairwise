"""Tests of ``sagmb.sim.leadlag.replicate_m10`` on a tiny dataset of made-up inputs: the documented rows and
their identities, the same rows on a second call, the statistics, tests and intervals against direct calls of
``sagmb.leadlag.m10`` and ``matching`` on curves and one-gene quantities computed here from a dense matrix, the
DiD truth against the formula of ``leadlag.m10`` written as loops over pairs, forced failures, and the record
store."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sagmb import common
from sagmb.leadlag import curves as cv
from sagmb.leadlag import m10, matching
from sagmb.leadlag import pipeline as pl
from sagmb.leadlag import theta as th
from sagmb.sim import store
from sagmb.sim.leadlag import design as dsg
from sagmb.sim.leadlag import dgp, inputs
from sagmb.sim.leadlag import m10design as md
from sagmb.sim.leadlag import replicate_m10 as rm

SIZES = md.Sizes(targets=20, tf_sets=12, pool_sets=80, late_sets=20, pool_genes=120, candidates=60)
N = 600
UNITS = [f"{mode}.{token}" for mode in ("oracle", "gene-split") for token in ("L005", "L010", "L020")]
TESTS, INTERVALS = ["M10", "M10_TF", "M10_pair", "M10u"], ["pigeonhole", "targetboot"]


@pytest.fixture(scope="module")
def inp():
    return inputs.synthetic()


@pytest.fixture(scope="module")
def des(inp):
    return md.build(inp, dgp.build_params("core", inp, n_sets=1), SIZES)


@pytest.fixture(scope="module", params=["H0_null", "H1_010"])
def case(request, inp, des):
    """(cell, dataset, rows, record table) of replicate 0 of a null and of an alternative cell."""
    rows = rm.analyse(request.param, 0, des, inp, n=N)
    return request.param, md.dataset(des, request.param, 0, inp, n=N), rows, store.records(rows)


def at(df: pd.DataFrame, method: str, unit: str) -> pd.Series:
    found = df[(df["method"] == method) & (df["unit"] == unit)]
    assert len(found) == 1
    return found.iloc[0]


def comparable(rows: list[dict]) -> list[dict]:
    """The rows without what differs between two calls: the timing rows and the seconds."""
    return [{k: v for k, v in row.items() if k != "seconds"} for row in rows if row["method"] != "timing"]


def same(a, b) -> bool:
    return a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))


# ----------------------------------------------------------------------------
# Constants and small pieces
# ----------------------------------------------------------------------------


def test_methods_units_and_levels_are_those_of_the_design(des):
    for mode in ("oracle", "gene-split"):
        assert tuple(m.name for m in dsg.methods("m10", mode)) == rm.METHODS
    assert rm.MODES == ("oracle", "gene-split") and rm.WINDOWS == (0.05, 0.1, 0.2)
    assert (rm.ALPHA, rm.HOLM) == (0.05, 0.025)
    assert [rm.unit(mode, lam) for mode in rm.MODES for lam in rm.WINDOWS] == UNITS
    assert rm.gene_ids(3).tolist() == ["g00000", "g00001", "g00002"]
    assert rm.STATISTIC == {"M10": "T", "M10_TF": "Theta_TF", "M10_pair": "Theta_TF", "M10u": "S",
                            "pigeonhole": "T", "targetboot": "T"}
    graph = des.graph
    ids = rm.gene_ids(graph.n_tfs + graph.n_targets)
    excluded = rm.excluded_targets(graph, ids)                            # a TF's targets in the simulated graph
    assert sorted(excluded) == ids[:graph.n_tfs].tolist()
    for a in range(graph.n_tfs):
        direct = sorted(ids[graph.n_tfs + t] for x, t in zip(graph.pair_tf.tolist(), graph.pair_target.tolist())
                        if x == a)
        assert sorted(excluded[ids[a]].tolist()) == direct and direct


# ----------------------------------------------------------------------------
# The rows
# ----------------------------------------------------------------------------


def test_analyse_returns_the_documented_rows(case, des):
    cell, ds, rows, df = case
    graph = des.graph
    assert not df.duplicated(["replicate", "method", "unit"]).any() and (df["replicate"] == 0).all()
    assert set(df["method"]) == set(rm.METHODS) | {"diagnostics", "timing"}
    assert (df["cell"] == dsg.m10_cell(cell).key_name).all() and (df["design"] == "m10").all()
    rows_m = df[df["method"].isin(rm.METHODS)]
    assert len(rows_m) == 36 and (rows_m["status"] == "decided").all()
    for method in rm.METHODS:
        assert df.loc[df["method"] == method, "unit"].tolist() == UNITS
    for unit in UNITS:
        mode, token = unit.split(".")
        first = at(df, "M10", unit)
        for method in rm.METHODS:                                         # what every row of the mode and window has
            row = at(df, method, unit)
            assert row["mode"] == mode and row["window"] == dsg.WINDOWS[("L005", "L010", "L020").index(token)]
            assert row["statistic"] == rm.STATISTIC[method] and row["B"] == dsg.method("m10", mode, method).B
            for name in ("T", "T_tfw", "Theta_TF", "Theta_decoy", "truth_T", "truth_T_tfw", "truth_Theta_TF",
                         "truth_Theta_decoy", "J", "n_pairs", "n_screened", "evaluable_share", "n_undefined"):
                assert math.isfinite(row[name]) and row[name] == first[name], (method, unit, name)
            if rm.STATISTIC[method] != "S":                               # the row's own statistic and its truth
                assert row["estimate"] == row[rm.STATISTIC[method]]
                assert row["truth"] == row["truth_" + rm.STATISTIC[method]]
            else:
                assert pd.isna(row["truth"]) and row["B"] == 200
        # T = Theta_TF - Theta_decoy, for the estimate and for the truth
        assert first["T"] == pytest.approx(first["Theta_TF"] - first["Theta_decoy"], abs=1e-12)
        assert first["truth_T"] == pytest.approx(first["truth_Theta_TF"] - first["truth_Theta_decoy"], abs=1e-12)
        # the pairs that left, and why
        assert first["n_pairs"] == graph.n_pairs
        assert first["n_fail_tf"] + first["n_fail_target"] + first["n_fail_both"] + first["n_screened"] == graph.n_pairs
        assert first["n_matched"] + first["n_no_control"] + first["n_no_decoy"] - first["n_no_control_no_decoy"] \
            == first["n_screened"]
        assert first["J"] + first["n_undefined"] == first["n_matched"] and first["J"] > 0
        assert first["evaluable_share"] == first["n_screened"] / graph.n_pairs
        assert 1 <= first["n_targets_J"] <= graph.n_targets and 1 <= first["n_tfs_J"] <= graph.n_tfs
        for method in TESTS:                                              # tests: p-value and the two decisions
            row = at(df, method, unit)
            assert 0 < row["p_value"] <= 1 and math.isfinite(row["estimate"])
            assert row["decision"] == int(row["p_value"] <= 0.05)
            assert row["decision_holm"] == int(row["p_value"] <= 0.025) <= row["decision"]
        for method in ("M10", "M10_TF", "M10_pair"):
            row = at(df, method, unit)
            assert 20 <= row["n_draws"] <= 1999 == row["B"] and row["exact"] == 0
            if row["stopped"]:                                            # Besag-Clifford: p = 20 / L
                assert row["exceed"] == 20 and row["p_value"] == 20 / row["n_draws"]
            else:
                assert row["n_draws"] == 1999 and row["p_value"] == (1 + row["exceed"]) / 2000
        assert at(df, "M10u", unit)["p_value"] * 201 == pytest.approx(round(at(df, "M10u", unit)["p_value"] * 201))
        for method in INTERVALS:                                          # intervals: limits and coverage of the truth
            row = at(df, method, unit)
            assert row["lower"] < row["upper"] and row["se"] > 0 and pd.isna(row["p_value"])
            assert row["n_draws"] == row["B"] == 500 and pd.isna(row["decision_holm"])
            assert row["decision"] == int(not row["lower"] <= 0.0 <= row["upper"])        # 0 outside the interval
            covered = row["lower"] <= row["truth_T"] <= row["upper"]
            assert row["covers"] == int(covered) and row["not_covered"] == int(not covered)
            for name in ("Theta_TF", "Theta_decoy"):
                inside = row[f"lower_{name}"] <= row[f"truth_{name}"] <= row[f"upper_{name}"]
                assert row[f"lower_{name}"] < row[f"upper_{name}"]
                assert row[f"covers_{name}"] == int(inside) and row[f"not_covered_{name}"] == int(not inside)
    # one diagnostics row per mode
    diag = df[df["method"] == "diagnostics"].set_index("unit")
    assert diag.index.tolist() == ["oracle", "gene-split"] and (diag["status"] == "decided").all()
    for mode, d in diag.iterrows():
        assert (d["n_cells"], d["n_tf"], d["n_target"], d["n_pool"]) == (N, graph.n_tfs, graph.n_targets, 120)
        assert d["n_ordering"] == ds.n_ordering and d["n_pairs"] == graph.n_pairs and d["seconds"] > 0
        assert d["ordering_status"] == "ok" and d["n_finite"] + d["n_excluded"] + d["n_nonfinite"] == N
        assert d["n_reference"] == d["n_tf_screened"] + d["n_target_screened"] + d["n_pool_screened"]
        assert sum(d[f"target_level{k}"] for k in range(4)) == d["match_targets"] <= d["n_target_screened"]
        assert sum(d[f"tf_level{k}"] for k in range(4)) == d["match_tfs"] <= d["n_tf_screened"]
        assert d["n_target_flat"] == des.pool(ds.plan.target_pool).flat[ds.plan.target_set].sum()
        assert d["n_pool_flat"] == des.genes.flat[ds.plan.pool_set].sum()
    assert diag.loc["oracle", "spearman_u_star"] == pytest.approx(1.0) and diag.loc["oracle", "n_hvg"] == 0
    assert 0.2 < diag.loc["gene-split", "spearman_u_star"] < 1 and diag.loc["gene-split", "n_hvg"] > 0
    assert diag.loc["oracle", "cramers_v_donor"] == pytest.approx(dgp.cramers_v(ds.donor, ds.u_star, 8))
    rows_t = df[df["method"] == "timing"]
    assert (rows_t["mode"] + rows_t["quantity"].radd(".").where(rows_t["mode"] != "", rows_t["quantity"])
            == rows_t["unit"]).all() and set(rows_t["mode"]) == {"", "oracle", "gene-split"}
    timing = rows_t.set_index("unit")["seconds"]
    blocks = {"generate", "expression", "total"} | {f"{mode}.{b}" for mode in rm.MODES for b in (
        "ordering", "curves", "matching", "contributions", "truth") + rm.METHODS}
    assert set(timing.index) == blocks and (timing >= 0).all() and timing["total"] >= timing.drop("total").max()


def test_a_second_call_gives_the_same_rows(case, inp, des):
    cell, _, rows, _ = case
    again = rm.analyse(dsg.m10_cell(cell), 0, des, inp["B_plasma"], n=N)
    a, b = comparable(rows), comparable(again)
    assert len(a) == len(b) == 38
    for x, y in zip(a, b):
        assert x.keys() == y.keys() and all(same(x[k], y[k]) for k in x), (x["method"], x["unit"])
    other = rm.analyse(cell, 0, des, inp, label=dsg.timing_label("m10", 0, cell), n=N)    # a timing-only dataset
    assert [r["unit"] for r in other] == [r["unit"] for r in rows] and all(r["replicate"] == 0 for r in other)
    assert at(store.records(other), "M10", "oracle.L010")["T"] != at(case[3], "M10", "oracle.L010")["T"]


def test_rows_go_through_the_record_store(case, tmp_path):
    cell, _, rows, df = case
    st = store.Store(tmp_path, dsg.store_label("m10", cell))
    st.write([0], rows)
    back = st.read()
    assert st.done() == {0} and len(back) == len(rows)
    assert st.path == tmp_path / "leadlag" / "m10" / f"{dsg.m10_cell(cell).name}.parquet"
    sub = back[back["method"] == "M10"].sort_values("unit").reset_index(drop=True)
    ref = df[df["method"] == "M10"].sort_values("unit").reset_index(drop=True)
    assert sub["decision"].tolist() == ref["decision"].tolist() and np.allclose(sub["T"], ref["T"], rtol=0, atol=0)


# ----------------------------------------------------------------------------
# Against direct calls on curves computed here
# ----------------------------------------------------------------------------


def direct(ds: md.Dataset, mode: str):
    """Curves, one-gene quantities, matched sets and contributions of a dataset from a dense matrix."""
    n, n_o, A = ds.n, ds.n_ordering, ds.graph.n_tfs
    if mode == "oracle":
        u = (stats.rankdata(ds.u_star) - 0.5) / n
    else:
        u = pl.DPTOrderings(*pl.ordering_expression(ds.Y[:, :n_o]), ds.root, ds.terminal).full().u
    Y = ds.Y[:, n_o:].toarray().astype(float)
    X = np.log1p(Y * (1e4 / ds.lib)[:, None]).astype(np.float32).astype(float)
    fit = cv.Run(u, ds.donor, 0.05).fit(X)
    nonzero = (Y > 0).sum(axis=0)
    screened = (10 * nonzero >= n) & (fit.r2 >= 0.01)                     # detected in >= 10% of the cells, R2_t
    rows = np.flatnonzero(screened)
    ids = np.array([f"g{i:05d}" for i in range(X.shape[1])])
    table = {"ensembl_id": ids[rows], "is_tf": rows < A, "detect_frac": (nonzero / n)[rows],
             "mean_log": X.mean(axis=0)[rows], "r2_t": fit.r2[rows], "cls": cv.monotonicity_class(fit.m)[0][rows],
             "q": cv.half_rise_position(fit.m)[rows], "net_change": cv.net_change(fit.m)[rows]}
    ix, iy = ds.graph.pair_tf, A + ds.graph.pair_target
    pairs = screened[ix] & screened[iy]
    excluded = {ids[a]: [ids[A + t] for x, t in zip(ds.graph.pair_tf.tolist(), ds.graph.pair_target.tolist())
                         if x == a] for a in range(A)}
    found = matching.match(table, ids[ix[pairs]], ids[iy[pairs]], excluded, common.rng(f"{ds.label}.match"),
                           common.rng(f"{ds.label}.decoy"), m=3, r=3)
    return fit, screened, rows, pairs, found, m10.contributions(fit.m, found, gene_col=rows)


@pytest.mark.parametrize("mode", ["oracle", "gene-split"])
def test_statistics_tests_and_intervals_equal_direct_calls(case, mode):
    _, ds, _, df = case
    fit, screened, rows, pairs, found, con = direct(ds, mode)
    label = ds.label
    perm = {"M10": m10.permutation_test(con, common.rng(f"{label}.perm.M10"), "T", B=1999, h=20),
            "M10_TF": m10.permutation_test(con, common.rng(f"{label}.perm.M10_TF"), "Theta_TF", B=1999, h=20),
            "M10_pair": m10.permutation_test(con, common.rng(f"{label}.perm.M10_pair"), "Theta_TF", unit="pair",
                                             B=1999, h=20)}
    pool = np.flatnonzero(screened & (np.arange(screened.size) >= ds.graph.n_tfs + ds.graph.n_targets))
    unmatched = m10.m10u(fit.m, con, pool, common.rng(f"{label}.m10u"), 200)
    hole = m10.pigeonhole_interval(con, common.rng(f"{label}.pigeonhole"), 500)
    boot = m10.target_bootstrap_interval(con, common.rng(f"{label}.targetboot"), 500)
    diag = at(df, "diagnostics", mode)
    assert diag["n_reference"] == rows.size and diag["match_targets"] == found.targets.gene.size
    assert [diag[f"target_level{k}"] for k in range(4)] == found.levels["targets"].tolist()
    assert [diag[f"tf_level{k}"] for k in range(4)] == found.levels["tfs"].tolist()
    assert diag["match_tfs_few_level0"] == found.counts["n_tfs_few_level0"]
    assert diag["match_max_control_reuse"] == found.counts["max_control_reuse"]
    for lam, token in zip((0.05, 0.1, 0.2), ("L005", "L010", "L020")):
        unit, c = f"{mode}.{token}", con[lam]
        row = at(df, "M10", unit)
        assert row["n_screened"] == pairs.sum() and row["J"] == c.J and row["n_undefined"] == c.n_undefined
        for name in ("T", "T_tfw", "Theta_TF", "Theta_decoy"):
            assert row[name] == pytest.approx(c.statistic(name), abs=1e-10), (name, unit)
        for method, name in (("M10", "T"), ("M10_TF", "Theta_TF"), ("M10_pair", "Theta_TF")):
            res, row = perm[method][lam][name], at(df, method, unit)
            assert row["p_value"] == res.p and row["n_draws"] == res.draws and row["exceed"] == res.exceed
            assert row["decision"] == int(res.p <= 0.05) and row["decision_holm"] == int(res.p <= 0.025)
        row = at(df, "M10u", unit)
        assert row["p_value"] == unmatched[lam].p and row["estimate"] == pytest.approx(unmatched[lam].stat, abs=1e-10)
        assert row["centre"] == pytest.approx(unmatched[lam].centre, abs=1e-10)
        for method, found_iv in (("pigeonhole", hole), ("targetboot", boot)):
            row = at(df, method, unit)
            for name, suffix in (("T", ""), ("Theta_TF", "_Theta_TF"), ("Theta_decoy", "_Theta_decoy")):
                assert row[f"lower{suffix}"] == pytest.approx(found_iv[lam][name].lo, abs=1e-10)
                assert row[f"upper{suffix}"] == pytest.approx(found_iv[lam][name].hi, abs=1e-10)
            assert row["se"] == pytest.approx(np.std(found_iv[lam]["T"].draws, ddof=1), abs=1e-10)


def test_gene_table_and_screen_equal_a_dense_computation(case):
    _, ds, _, _ = case
    fit, screened, rows, pairs, _, _ = direct(ds, "oracle")
    X = pl.evaluation_expression(ds.Y[:, ds.n_ordering:], ds.lib)
    st = pl.run_statistics(pl.oracle_ordering(ds.u_star), ds.donor, X, ds.pair_tf, ds.pair_target, spearman=False)
    table = rm.gene_table(st, X, ds.evaluated_roles == dgp.ROLE_TF)
    dense = np.log1p(ds.Y[:, ds.n_ordering:].toarray() * (1e4 / ds.lib)[:, None]).astype(np.float32).astype(float)
    assert np.array_equal(table["screened"], screened)
    assert table["ensembl_id"].tolist() == rm.gene_ids(X.shape[1]).tolist()
    assert np.array_equal(table["is_tf"], np.arange(X.shape[1]) < ds.graph.n_tfs)
    assert np.allclose(table["detect_frac"], (dense > 0).mean(axis=0), rtol=0, atol=1e-15)
    assert np.allclose(table["mean_log"], dense.mean(axis=0), rtol=1e-12, atol=0)
    assert np.allclose(table["r2_t"][screened], fit.r2[screened], rtol=0, atol=1e-10)
    assert np.array_equal(table["cls"], cv.monotonicity_class(fit.m)[0])
    found, kept, kept_pairs = rm.match_sets(table, ds, common.rng(f"{ds.label}.match"), common.rng(f"{ds.label}.decoy"))
    assert np.array_equal(kept, rows) and np.array_equal(kept_pairs, pairs)
    assert found.targets.size == 3 and found.tfs.size == 3              # m = 3 controls, r = 3 decoys
    is_tf, graph = table["is_tf"][kept], ds.graph
    for g, members in zip(found.targets.gene, found.targets.members):     # controls: no TF, not the target itself,
        col = int(kept[g]) - graph.n_tfs                                  # no target of one of its TFs
        tfs_of_g = {a for a, t in zip(graph.pair_tf.tolist(), graph.pair_target.tolist()) if t == col}
        banned = {graph.n_tfs + t for a, t in zip(graph.pair_tf.tolist(), graph.pair_target.tolist())
                  if a in tfs_of_g}
        chosen = kept[members[members >= 0]].tolist()
        assert not is_tf[members[members >= 0]].any() and not set(chosen) & banned


def test_did_truth_is_the_statistic_on_the_truth_curves_with_the_dataset_s_sets_and_orientations(case):
    """``leadlag.m10`` written as loops: D*(a, k) = s_hat A*(a, k) - mean over the decoys d of s_hat A*(d, k), and
    the truth is the mean over the pairs of D*(a, g) - mean over the controls k of D*(a, k)."""
    _, ds, _, df = case
    fit, _, rows, _, found, con = direct(ds, "oracle")
    tf_col = rows[found.tfs.gene[found.pair_tf_index]]
    target_col = rows[found.targets.gene[found.pair_target_index]]
    controls, decoys = found.pair_controls(), found.pair_decoys()
    constant = np.ptp(ds.truth, axis=0) == 0
    for lam, token in zip((0.05, 0.1, 0.2), ("L005", "L010", "L020")):
        assert con[lam].n_undefined == 0

        def theta_true(x: int, k: int) -> float:                          # s_hat of the data, A* of the truth
            s_hat = th.pair_statistics(fit.m, [x], [k], lam, spearman=False).s[0]
            a_star = 0.0 if constant[x] or constant[k] else \
                th.pair_statistics(ds.truth, [x], [k], lam, spearman=False, tie_tol=1e-9).a_p[0]
            return float(s_hat * a_star)

        terms, terms_tf = [], []
        for j in np.flatnonzero(found.pair_kept):
            ctrl = [int(rows[k]) for k in controls[j] if k >= 0]
            dec = [int(rows[k]) for k in decoys[j] if k >= 0]
            a, g = int(tf_col[j]), int(target_col[j])
            own = {k: theta_true(a, k) for k in [g] + ctrl}
            d = {k: own[k] - np.mean([theta_true(x, k) for x in dec]) for k in [g] + ctrl}
            terms.append(d[g] - np.mean([d[k] for k in ctrl]))
            terms_tf.append(own[g] - np.mean([own[k] for k in ctrl]))
        row = at(df, "pigeonhole", f"oracle.{token}")
        assert len(terms) == row["J"]
        assert row["truth_T"] == pytest.approx(np.mean(terms), abs=1e-10) and row["truth"] == row["truth_T"]
        assert row["truth_Theta_TF"] == pytest.approx(np.mean(terms_tf), abs=1e-10)
    true = rm.did_truth(con, ds.truth)
    assert true[0.1].T == pytest.approx(at(df, "M10", "oracle.L010")["truth_T"], abs=1e-10)
    assert np.array_equal(true[0.1].s, con[0.1].s, equal_nan=True) and np.array_equal(true[0.1].kept, con[0.1].kept)


# ----------------------------------------------------------------------------
# Failures
# ----------------------------------------------------------------------------


def method_rows(rows: list[dict], mode: str | None = None) -> pd.DataFrame:
    df = store.records(rows)
    df = df[df["method"].isin(rm.METHODS)]
    return df if mode is None else df[df["mode"] == mode]


def test_a_test_that_raises_gives_a_failure_status(inp, des, monkeypatch):
    def boom(*args, **kwargs):
        raise ValueError("forced")

    monkeypatch.setattr(rm.m10, "permutation_test", boom)
    df = method_rows(rm.analyse("H1_010", 0, des, inp, n=N))
    lost = df["method"].isin(["M10", "M10_TF", "M10_pair"])
    assert len(df) == 36 and (df.loc[lost, "status"] == "failed: ValueError").all()
    assert df.loc[lost, "note"].str.endswith(": forced").all() and df.loc[lost, "decision"].isna().all()
    assert df.loc[lost, "p_value"].isna().all() and df.loc[lost, "T"].notna().all()       # the estimates stay
    assert (df.loc[~lost, "status"] == "decided").all()


def test_a_truth_that_raises_leaves_the_rows_without_a_truth_and_without_coverage(inp, des, monkeypatch):
    def boom(*args, **kwargs):
        raise ValueError("forced")

    monkeypatch.setattr(rm.truth, "asymmetry", boom)
    df = method_rows(rm.analyse("H0_null", 0, des, inp, n=N))
    interval = df["method"].isin(INTERVALS)
    assert (df["status"] == "decided").all() and df["truth_T"].isna().all() and df["T"].notna().all()
    assert (df.loc[interval, "note"] == "truth: forced").all() and df.loc[~interval, "note"].isna().all()
    assert "covers" not in df.columns and "not_covered" not in df.columns and df["truth"].isna().all()
    assert df.loc[interval, "decision"].notna().all() and df.loc[interval, "lower"].notna().all()


def test_a_mode_without_an_ordering_gives_failure_rows(inp, des, monkeypatch):
    def no_ordering(self, rng=None):
        return pl.Ordering(pl.DPT, np.full(N, np.nan), np.arange(N), status="no root-state cell")

    monkeypatch.setattr(rm.pl.DPTOrderings, "full", no_ordering)
    rows = rm.analyse("H0_null", 0, des, inp, n=N)
    df = method_rows(rows)
    lost = df["mode"] == "gene-split"
    assert (df.loc[lost, "status"] == "failed: ordering").all() and lost.sum() == 18
    assert (df.loc[lost, "note"] == "ordering: no root-state cell").all() and df.loc[lost, "decision"].isna().all()
    assert df.loc[lost, "unit"].tolist() == UNITS[3:] * 6 and df.loc[lost, "T"].isna().all()
    assert (df.loc[~lost, "status"] == "decided").all()                   # the oracle mode is not touched
    diag = store.records(rows)
    diag = diag[diag["method"] == "diagnostics"].set_index("unit")
    assert diag.loc["gene-split", "status"] == "failed: ordering" and diag.loc["oracle", "status"] == "decided"
    assert diag.loc["gene-split", "ordering_status"] == "no root-state cell" and diag.loc["gene-split", "n_finite"] == 0


def test_curves_that_raise_and_an_empty_screen_give_failure_rows(inp, des, monkeypatch):
    real = pl.run_statistics

    def singular(*args, **kwargs):
        raise ValueError("the local design is singular")

    monkeypatch.setattr(rm.pl, "run_statistics", singular)
    df = method_rows(rm.analyse("H0_late", 0, des, inp, n=N))
    assert (df["status"] == "failed: ValueError").all() and (df["note"] == "curves: the local design is singular").all()

    def nothing_screened(*args, **kwargs):
        st = real(*args, **kwargs)
        st.screened = np.zeros_like(st.screened)
        return st

    monkeypatch.setattr(rm.pl, "run_statistics", nothing_screened)
    df = method_rows(rm.analyse("H0_late", 0, des, inp, n=N))
    assert (df["status"] == "no pair").all() and (df["J"] == 0).all() and (df["n_screened"] == 0).all()
    assert (df["evaluable_share"] == 0).all() and (df["n_fail_both"] == des.graph.n_pairs).all()

    def no_pool_gene(*args, **kwargs):
        st = real(*args, **kwargs)
        st.screened = st.screened.copy()
        st.screened[des.graph.n_tfs + des.graph.n_targets:] = False
        return st

    monkeypatch.setattr(rm.pl, "run_statistics", no_pool_gene)
    df = method_rows(rm.analyse("H0_late", 0, des, inp, n=N))
    assert (df.loc[df["method"] == "M10u", "status"] == "no pool gene").all()
    assert set(df.loc[df["method"] != "M10u", "status"]) <= {"decided", "no pair"}


def test_a_window_without_a_pair_gives_m10u_no_centre_and_no_count(inp, des, monkeypatch):
    contributions = m10.contributions

    def none_at_one_window(m, found, lams, **more):     # every pair leaves the statistic at the window 0.1
        con = contributions(m, found, lams, **more)
        c = con[0.1]
        con[0.1] = m10.from_asymmetry(c.layout, c.a, c.s, 0.1, pairs=np.zeros(c.layout.n_pairs, dtype=bool))
        return con

    monkeypatch.setattr(rm.m10, "contributions", none_at_one_window)
    df = method_rows(rm.analyse("H0_late", 0, des, inp, n=N))
    gone = df[df["window"] == 0.1]
    assert len(gone) == 2 * len(rm.METHODS) and (gone["status"] == "no pair").all() and (gone["J"] == 0).all()
    unmatched = gone[gone["method"] == "M10u"]          # no set has a value: neither a mean of the sets nor a count
    assert len(unmatched) == 2
    assert unmatched[["estimate", "p_value", "centre", "n_undefined_sets", "decision"]].isna().all().all()
    kept = df[(df["window"] != 0.1) & (df["method"] == "M10u")]
    assert (kept["status"] == "decided").all() and np.isfinite(kept[["centre", "n_undefined_sets"]]).all().all()
    assert df.loc[df["method"] != "M10u", ["centre", "n_undefined_sets"]].isna().all().all()


def test_status_of_a_result_without_a_value():
    empty = m10.Result(lam=0.1, statistic="T", unit="gene", stat=math.nan, p=math.nan, draws=0, exceed=0,
                       stopped=False, exact=False, null=np.zeros(0))
    assert rm.tested_columns(empty, 0)["status"] == "no pair"
    assert rm.tested_columns(empty, 5)["status"] == "not finite" and "decision" not in rm.tested_columns(empty, 5)
    assert "centre" not in rm.tested_columns(empty, 0)              # a column of M10u only
    cols = rm.tested_columns(m10._no_result(0.1, "S", "set"), 0)    # M10u without a pair: NaN, not 0
    assert cols["status"] == "no pair" and math.isnan(cols["centre"]) and math.isnan(cols["n_undefined_sets"])
    assert math.isnan(cols["estimate"]) and math.isnan(cols["p_value"]) and "decision" not in cols
    sets = m10.Result(0.1, "S", "set", 0.2, 0.5, 200, 99, False, False, np.zeros(3), centre=0.01, n_undefined=4)
    cols = rm.tested_columns(sets, 0)                               # whatever the result holds
    assert math.isnan(cols["centre"]) and math.isnan(cols["n_undefined_sets"])
    cols = rm.tested_columns(sets, 5)
    assert (cols["status"], cols["centre"], cols["n_undefined_sets"]) == ("decided", 0.01, 4)
    fine = m10.Result(lam=0.1, statistic="T", unit="gene", stat=0.2, p=0.025, draws=800, exceed=20, stopped=True,
                      exact=False, null=np.zeros(3))
    cols = rm.tested_columns(fine, 5)
    assert (cols["status"], cols["decision"], cols["decision_holm"]) == ("decided", 1, 1)      # p <= level
    cols = rm.tested_columns(m10.Result(0.1, "T", "gene", 0.2, 0.05, 400, 20, True, False, np.zeros(3)), 5)
    assert (cols["decision"], cols["decision_holm"]) == (1, 0)
    cols = rm.tested_columns(m10.Result(0.1, "T", "gene", 0.2, 20 / 399, 399, 20, True, False, np.zeros(3)), 5)
    assert (cols["decision"], cols["decision_holm"]) == (0, 0)
    draws = np.linspace(-1, 1, 11)
    iv = {name: m10.Interval(0.1, name, 0.0, -0.5, 0.5, 11, 0, draws) for name in ("T", "Theta_TF", "Theta_decoy")}
    undefined = SimpleNamespace(statistic=lambda name: math.nan)
    known = SimpleNamespace(statistic=lambda name: {"T": 0.6, "Theta_TF": 0.5, "Theta_decoy": -0.5}[name])
    assert rm.interval_columns(iv, known, 0)["status"] == "no pair"
    cols = rm.interval_columns(iv, undefined, 4)                          # limits, but no truth to judge them by
    assert (cols["status"], cols["decision"]) == ("decided", 0) and "covers" not in cols and "note" not in cols
    cols = rm.interval_columns(iv, rm.Lost("failed: ValueError", "truth: x"), 4)
    assert (cols["status"], cols["note"], cols["lower"], cols["upper"]) == ("decided", "truth: x", -0.5, 0.5)
    assert "covers" not in cols and "not_covered" not in cols
    nan = {name: m10.Interval(0.1, name, math.nan, math.nan, math.nan, 11, 0, np.zeros(0)) for name in iv}
    assert rm.interval_columns(nan, known, 4)["status"] == "not finite"
    cols = rm.interval_columns(iv, known, 4)                              # closed interval: a limit covers
    assert (cols["status"], cols["decision"], cols["covers"], cols["not_covered"]) == ("decided", 0, False, True)
    assert (cols["covers_Theta_TF"], cols["covers_Theta_decoy"]) == (True, True)
    assert cols["se"] == pytest.approx(np.std(draws, ddof=1)) and cols["n_draws"] == 11
    off = {name: m10.Interval(0.1, name, 0.3, 0.1, 0.5, 11, 0, draws) for name in iv}
    assert rm.interval_columns(off, known, 4)["decision"] == 1            # 0 outside the interval
