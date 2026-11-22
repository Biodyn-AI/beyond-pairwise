"""Tests of scenario S6 of the C1 simulation, cluster-then-test (``sagmb.sim.cond.s6``), on hand-made cells and on
the small design values of ``test_sim_cond_calibrate``:

* the embedding against the PCA of scikit-learn, and without the pair in the arm 'without';
* k-means from its stream: reproducible, seeded as stated, the same on one and on two threads;
* well-separated states: the clusters recover them, and the Hungarian matching names each cluster by its state
  (against an enumeration of the 24 matchings); the misclassification of a hand example;
* the unit rule (50 cells, both genes detected) and the edge-state rule (8 donors with a unit);
* a drawn replicate: the oracle rows are those of the plain M2 path on the true states, and the cluster rows those
  of the same path on the cluster units;
* the rows of the table on scripted records: rates, labels, the paired difference, the misclassification rate and
  the within-state correlation; one toy run of two replicates through the store.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_cond_s6.py``
"""
from __future__ import annotations

import itertools
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from sagmb import common
from sagmb.cond import unit as U
from sagmb.sim import intervals, store, summary
from sagmb.sim.cond import calibrate as C
from sagmb.sim.cond import design as D
from sagmb.sim.cond import generator as G
from sagmb.sim.cond import replicate as R
from sagmb.sim.cond import s6
from sagmb.sim.cond import truth as TR
from test_sim_cond_calibrate import table

WITH = "Delta_ab=1.0,arm=with,rho0=0"
WITHOUT = "Delta_ab=1.0,arm=without,rho0=0"
NULL = "Delta_ab=0,arm=with,rho0=0.3"


@pytest.fixture(scope="module")
def cal() -> C.Calibration:
    return table()


def separated(label: str, donors: int = 3, cells: int = 60) -> s6.Cells:
    """Four states with five marker genes each (mean 30 in their state, 1 elsewhere) and the pair at mean 1."""
    rng = common.rng(label)
    state = np.repeat(np.arange(4), donors * cells)
    donor = np.tile(np.repeat(np.arange(donors), cells), 4)
    mean = np.ones((22, len(state)))
    for k in range(4):
        mean[2 + 5 * k: 7 + 5 * k, state == k] = 30.0
    counts = rng.poisson(mean).astype(float)
    return s6.Cells(counts, counts.sum(axis=0) + rng.poisson(2000.0, len(state)), donor, state)


# ----------------------------------------------------------------------------- clustering
def test_embedding_is_the_pca_of_the_standardised_log_cp10k():
    rng = common.rng("test.sim_cond_s6.embed")
    counts = rng.poisson(rng.gamma(2.0, 1.0, (30, 1)) * np.ones((30, 400))).astype(float)
    lib = counts.sum(axis=0) + rng.poisson(3000.0, 400)
    x = np.log1p(1e4 * counts / lib).T
    x = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    want = PCA(n_components=5, svd_solver="full").fit(x)
    got = s6.embed(counts, lib, n_components=5)
    assert got.shape == (400, 5)
    np.testing.assert_allclose(np.abs(got), np.abs(want.transform(x)), atol=1e-9)
    loading = np.linalg.lstsq(x, got / np.linalg.norm(got, axis=0), rcond=None)[0].T     # right singular vectors
    assert (loading[np.arange(5), np.abs(loading).argmax(axis=1)] > 0).all()            # the stated sign
    np.testing.assert_allclose(got.var(axis=0, ddof=1), want.explained_variance_, rtol=1e-10)
    # the arm 'without': the same embedding of the matrix without the pair
    np.testing.assert_allclose(s6.embed(counts, lib, np.arange(2, 30), 5), s6.embed(counts[2:], lib, None, 5),
                               atol=1e-12)
    flat = counts.copy()
    flat[3] = 0.0                                       # a gene without variance stays at 0 and breaks nothing
    assert np.isfinite(s6.embed(flat, lib, n_components=5)).all()


def test_clustering_is_reproducible_from_its_stream(monkeypatch):
    scores = common.rng("test.sim_cond_s6.kmeans").standard_normal((900, 10))
    cell = D.cell("s6", WITH)
    label = cell.stream(7, "kmeans")
    assert label == "sim.cond.s6.Delta_ab=1.0,arm=with,rho0=0.rep0007.kmeans"
    seen = []
    rng = common.rng
    monkeypatch.setattr(s6.common, "rng", lambda x: seen.append(x) or rng(x))
    a, b = s6.kmeans(scores, label), s6.kmeans(scores, label)
    assert seen == [label, label] and np.array_equal(a, b) and set(a) == {0, 1, 2, 3}
    seed = int(rng(label).integers(0, 2 ** 32))
    want = KMeans(n_clusters=4, n_init=10, random_state=seed).fit(scores).labels_
    assert np.array_equal(a, want)                      # scikit-learn, k = 4, 10 starts, seeded from the stream
    with threadpool_limits(limits=2):                   # the clusters do not depend on the threads of the caller
        assert np.array_equal(s6.kmeans(scores, label), a)
    assert not np.array_equal(s6.kmeans(scores, cell.stream(8, "kmeans")), a)   # noise: other starts, other clusters


def test_well_separated_states_are_recovered_and_matched():
    cells = separated("test.sim_cond_s6.separated")
    found = s6.kmeans(s6.embed(cells.counts, cells.lib), "test.sim_cond_s6.separated.kmeans")
    code, overlap = s6.match(found, cells.state)
    assert np.array_equal(code[found], cells.state)                 # every cell in the cluster of its state
    assert sorted(code) == [0, 1, 2, 3] and overlap.sum() == len(cells.state) and (overlap.max(axis=1) == 180).all()
    assert s6.misclassification(code[found], cells.state) == {"misclassification": 0.0, "misclass_state1": 0.0,
                                                              "contamination_1": 0.0}
    renamed = np.array([2, 0, 3, 1])[cells.state]                   # clusters named otherwise: cluster 2 is state 0
    assert s6.match(renamed, cells.state)[0].tolist() == [1, 3, 0, 2]
    # without the marker genes of the states the pair alone does not recover them
    assert s6.embed(cells.counts, cells.lib, np.arange(2), 2).shape == (720, 2)


def test_hungarian_matching_against_an_enumeration():
    rng = common.rng("test.sim_cond_s6.match")
    hand = np.array([[50, 40, 0, 0], [45, 5, 0, 0], [0, 0, 30, 0], [0, 0, 0, 30]])
    tables = [hand] + [rng.integers(0, 60, (4, 4)) for _ in range(20)]
    for tab in tables:
        cluster, state = (np.repeat(x.ravel(), tab.ravel()) for x in np.indices((4, 4)))
        code, overlap = s6.match(cluster, state)
        assert np.array_equal(overlap, tab)
        best = max(sum(tab[c, p[c]] for c in range(4)) for p in itertools.permutations(range(4)))
        assert sum(tab[c, code[c]] for c in range(4)) == best and sorted(code) == [0, 1, 2, 3]
    assert s6.match(*(np.repeat(x.ravel(), hand.ravel()) for x in np.indices((4, 4))))[0].tolist() == [1, 0, 2, 3]


def test_misclassification_on_a_hand_example():
    cluster_state = np.array([0, 0, 1, 1, 2, 3, 0, 1])
    state = np.array([0, 1, 1, 1, 2, 3, 0, 0])
    got = s6.misclassification(cluster_state, state)                # cells 1 and 7 are in another cluster
    assert got["misclassification"] == pytest.approx(2 / 8)
    assert got["misclass_state1"] == pytest.approx(1 / 3)           # of the cells 0, 6, 7 of true state 1: cell 7
    assert got["contamination_1"] == pytest.approx(1 / 3)           # of the cells 0, 1, 6 of the cluster: cell 1
    none = s6.misclassification(np.array([1, 1]), np.array([1, 2]))
    assert math.isnan(none["misclass_state1"]) and math.isnan(none["contamination_1"])


# ----------------------------------------------------------------------------- units and edge-states
def test_unit_rule_of_50_cells_and_edge_state_rule_of_8_donors(monkeypatch):
    rng = common.rng("test.sim_cond_s6.units")
    sizes = {0: [60] * 9, 1: [60] * 7 + [49], 2: [55] * 8, 3: [50] * 8}     # cluster -> cells of each donor
    donor = np.concatenate([np.repeat(np.arange(len(n)), n) for n in sizes.values()])
    cluster = np.concatenate([np.full(sum(n), k) for k, n in sizes.items()])
    shuffle = rng.permutation(len(donor))
    donor, cluster = donor[shuffle], cluster[shuffle]
    counts = rng.poisson(1.5, (6, len(donor))).astype(float)
    counts[1, (cluster == 3) & (donor == 2)] = 0.0                  # gene b not detected in one unit of cluster 3
    cells = s6.Cells(counts, counts.sum(axis=0) + 500.0, donor, np.zeros(len(donor), dtype=np.int64))
    ds, small_groups, small_cells = s6.cluster_dataset(cells, cluster, 4)
    assert len(ds.units) == 9 + 7 + 8 + 8 and (small_groups, small_cells) == (1, 49) and ds.K == 4
    assert [(u.donor, u.state) for u in ds.units] == sorted((u.donor, u.state) for u in ds.units)
    for u in ds.units[:6]:                                          # the pair of the unit's cells, in their order
        idx = np.flatnonzero((donor == u.donor) & (cluster == u.state))
        assert np.array_equal(u.block.counts, counts[:2, idx]) and np.array_equal(u.block.lib, cells.lib[idx])
    cell = D.cell("s6", WITH)
    seen = []
    plain = common.rng
    monkeypatch.setattr(R.common, "rng", lambda x: seen.append(x) or plain(x))
    units = R.Units(s6._Stream(cell, s6.CLUSTER), 0, ds)
    assert seen == [cell.label(0) + ".jk.cluster"]                  # their own jackknife stream
    assert (~units.ok).sum() == 1 and not units.ok[(units.state == 3) & (units.donor == 2)][0]
    raw = units.values(do_d=False, do_l=False)["O"]
    values, donors = s6.edge_states(units, raw)
    assert donors.tolist() == [9, 7, 8, 7]                          # 49 cells are no unit; a failed unit does not count
    eligible = values[:, U.ELIGIBLE] > 0
    assert eligible[np.isin(units.state, (0, 2))].all() and not eligible[np.isin(units.state, (1, 3))].any()
    sc = R.stage2_scale(values, units.donor, units.state, 4, "O")
    assert sc.fit.states.tolist() == [0, 2] and sc.donors.tolist() == [9, 0, 8, 0]
    rec = R.contrast_record(sc.fit, 1)
    assert rec["status"] == store.UNTESTABLE                        # a cluster that is no edge-state has no contrast
    assert raw[:, U.ELIGIBLE].sum() == 31 and s6.edge_states(units, raw, min_donors=7)[0][:, U.ELIGIBLE].sum() == 31


# ----------------------------------------------------------------------------- a replicate
def same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(a[k] == b[k] or (a[k] != a[k] and b[k] != b[k]) for k in a)


def test_oracle_rows_are_the_plain_m2_path_and_cluster_rows_follow_the_key(cal, monkeypatch):
    cell, r = D.cell("s6", WITHOUT), 1
    ctx = s6.prepare(cal)
    assert set(ctx.params) == {c.cell_id for c in D.cells("s6")} and ctx.truths == {}
    ds = G.draw(cell, r, ctx.params[cell.cell_id])
    used = {}
    embed, kmeans = s6.embed, s6.kmeans
    monkeypatch.setattr(s6, "embed",
                        lambda counts, lib, genes=None: used.update(genes=genes) or embed(counts, lib, genes))
    monkeypatch.setattr(s6, "kmeans",
                        lambda scores, label, k: used.update(label=label, k=k) or kmeans(scores, label, k))
    rows = s6.analyse(cell, r, ds)
    assert used["genes"].tolist() == list(range(2, 200))            # the arm 'without': the 198 genes without the pair
    assert used["label"] == cell.stream(r, "kmeans") and used["k"] == 4
    assert [(x["method"], x["analysis"], x["unit"]) for x in rows] == [
        ("dataset", "", ""), ("clustering", "", ""), ("M2-O", "cluster", "units"), ("M2-O", "cluster", "state 1"),
        ("M2-O", "cluster", "omnibus"), ("M2-O", "oracle", "units"), ("M2-O", "oracle", "state 1"),
        ("M2-O", "oracle", "omnibus")]
    # the oracle: Units, unit values, stage 2 and records of the cell-level scenarios on the true states
    units = R.Units(cell, r, ds)
    v_true = units.values(do_d=False, do_l=False)["O"]
    sc = R.stage2_scale(v_true, units.donor, units.state, 4, "O")
    want = R.m2_records({"method": "M2-O", "scale": "O", "analysis": "oracle"}, sc, len(units))
    assert all(same(a, b) for a, b in zip(rows[5:], want)) and rows[6]["status"] == store.DECIDED
    assert rows[5]["n_units"] == 64 and [rows[5][f"donors_{k}"] for k in (1, 2, 3, 4)] == [16] * 4
    # the cluster analysis, rebuilt from the functions of the module
    cells = s6.pooled(ds)
    assert cells.counts.shape == (200, sum(u.block.n_cells for u in ds.units))
    assert np.array_equal(cells.state[:ds.units[0].block.n_cells], ds.units[0].true_state)
    found = kmeans(embed(cells.counts, cells.lib, np.arange(2, 200)), cell.stream(r, "kmeans"), 4)
    code, overlap = s6.match(found, cells.state)
    state = code[found]
    clustering = rows[1]
    assert clustering["misclassification"] == pytest.approx(np.mean(state != cells.state))
    assert clustering["n_cells"] == len(cells.lib) and 0.0 < clustering["misclassification"] < 0.5
    cds, small_groups, small_cells = s6.cluster_dataset(cells, state, 4)
    assert (clustering["cluster_units"], clustering["small_groups"], clustering["small_cells"]) == (
        len(cds.units), small_groups, small_cells)
    assert sum(u.block.n_cells for u in cds.units) + small_cells == len(cells.lib)
    cu = R.Units(s6._Stream(cell, "cluster"), r, cds)
    v_all = cu.values(do_d=False, do_l=False)["O"]
    v, donors = s6.edge_states(cu, v_all)
    sc = R.stage2_scale(v, cu.donor, cu.state, 4, "O")
    want = R.m2_records({"method": "M2-O", "scale": "O", "analysis": "cluster"}, sc, len(cu))
    want[0] |= {f"unit_donors_{k + 1}": int(d) for k, d in enumerate(donors)}
    assert all(same(a, b) for a, b in zip(rows[2:5], want))
    # state 1 of the cluster analysis is the cluster with the largest matched overlap with true state 1
    first = int(np.flatnonzero(code == 0)[0])
    assert overlap[first, 0] == np.sum((found == first) & (cells.state == 0)) > 0.5 * np.sum(cells.state == 0)
    assert clustering["z_true_1"] == pytest.approx(v_true[units.state == 0, U.Z].mean())
    assert clustering["z_cluster"] == pytest.approx(v_all[v_all[:, U.ELIGIBLE] > 0, U.Z].mean())
    # the entry point draws and analyses; the arm 'with' clusters on every gene
    monkeypatch.setattr(s6, "embed", embed)
    monkeypatch.setattr(s6, "kmeans", kmeans)
    again = s6.replicate(cell, r, ctx)
    assert len(again) == len(rows) and all(same(a, b) for a, b in zip(again, rows))
    typed = store.records([x | {"replicate": r} for x in rows])     # the rows are records of the store
    assert typed["decision"].notna().sum() == 4 and typed["status"].tolist().count(store.DECIDED) == 8


def test_arm_with_clusters_on_all_genes_and_a_stored_truth_is_read(cal, monkeypatch):
    cell = D.cell("s6", WITH)
    used = {}
    monkeypatch.setattr(s6, "embed", lambda counts, lib, genes=None: used.update(genes=genes, n=counts.shape[0])
                        or np.zeros((counts.shape[1], 10)))
    monkeypatch.setattr(s6, "kmeans", lambda scores, label, k: np.arange(len(scores)) % k)
    rows = s6.replicate(cell, 0, s6.prepare(cal))
    assert used == {"genes": None, "n": 200} and rows[1]["misclassification"] > 0.5     # clusters unrelated to states
    assert rows[3]["status"] in (store.DECIDED, store.UNTESTABLE)
    truth = TR.Truth("s6", cell.cell_id, 4, mu={"O": np.full(4, 0.1)},
                     delta={"O": np.array([0.03, -0.01, -0.01, -0.01])}, se={"O": np.full(4, 0.001)},
                     se_mu={"O": np.full(4, 0.001)}, how={"O": "Monte Carlo"}, n_donors=200)
    ctx = s6.prepare(TR.store(cal, truth, cell))
    assert list(ctx.truths) == [cell.cell_id] and ctx.truth(cell).delta["O"][0] == 0.03


# ----------------------------------------------------------------------------- the table
def scripted(cluster, oracle, wrong, z_cluster, z_true) -> pd.DataFrame:
    """Records of replicates 0, 1, ...: per analysis the state-1 contrast with the decision given (1 or 0),
    'u' for an untestable replicate and 'f' for a failed one; the clustering row with its values."""
    rows = []
    for r, (c, o) in enumerate(zip(cluster, oracle)):
        rows.append({"replicate": r, "method": "dataset", "unit": "", "scale": "", "analysis": "", "status": "decided",
                     "redraws": 2, "absent": 0})
        rows.append({"replicate": r, "method": "clustering", "unit": "", "scale": "", "analysis": "",
                     "status": "decided", "misclassification": wrong[r], "misclass_state1": 0.5 * wrong[r],
                     "contamination_1": 0.25, "n_cells": 1000, "cluster_units": 60 + r, "small_cells": 100,
                     "z_cluster": z_cluster[r] / 2, "z_true": z_true[r] / 2, "z_cluster_1": z_cluster[r],
                     "z_true_1": z_true[r]})
        for analysis, d in (("cluster", c), ("oracle", o)):
            base = {"replicate": r, "method": "M2-O", "scale": "O", "analysis": analysis}
            rows.append(base | {"unit": "units", "status": "decided", "tau2": 0.01 * (r + 1), "donors_1": 16})
            rec = base | {"unit": "state 1"}
            if d == "u":
                rec |= {"status": "untestable", "testable": 0}
            elif d == "f":
                rec |= {"status": "failed fit: no row", "testable": 1}
            else:
                rec |= {"status": "decided", "decision": d, "p_value": 0.01 if d else 0.5, "estimate": 0.1 * d,
                        "se": 0.05, "df": 9.0, "lo": 0.1 * d - 0.1, "hi": 0.1 * d + 0.1,
                        "p_treat": 0.02 if d and r % 2 else 0.6, "mu": 0.2, "testable": 1}
            rows.append(rec)
            rows.append(base | {"unit": "omnibus", "status": "decided", "decision": int(d == 1), "p_value": 0.3,
                                "df": 7.0, "testable": 1})
    return store.records(rows)


def test_table_rows_on_scripted_records():
    cluster, oracle = [1, 1, 0, 1, "u", 0, 1], [0, 1, 0, 0, 1, "f", 0]
    wrong = [0.10, 0.20, 0.15, 0.30, 0.25, 0.20, 0.10]
    z_cluster, z_true = [0.30, 0.20, 0.25, 0.35, 0.10, 0.20, 0.30], [0.10, 0.10, 0.15, 0.05, 0.10, 0.20, 0.10]
    rec = scripted(cluster, oracle, wrong, z_cluster, z_true)
    cell = D.cell("s6", WITH)
    truth = {"O": {"mu": [0.25, 0.1, 0.1, 0.1], "delta": [0.15, -0.05, -0.05, -0.05], "se": [0.002] * 4}}
    rows = s6.summarise(cell, rec, {"pair": "s6", "tau": 0.05, "tau_lat": 0.3, "d_a": 0.3}, truth)
    tab = s6.frame(rows)
    assert list(tab.columns) == s6.COLUMNS and len(tab) == 10 and (tab["cell_id"] == cell.cell_id).all()
    assert (tab["redraws"] == 14).all() and (tab["pair"] == "s6").all() and (tab["class"] == "P").all()
    by = {(x["method"], x["analysis"], x["unit"]): x for x in rows}
    # the two rejection rates of the contrast t: Clopper-Pearson over the decided replicates
    c, o = by[("M2-O contrast t", "cluster", "state 1")], by[("M2-O contrast t", "oracle", "state 1")]
    assert (c["R"], c["n_decided"], c["n_untestable"], c["n_failed"], c["n"], c["x"]) == (7, 6, 1, 0, 6, 4)
    assert (o["R"], o["n_decided"], o["n_untestable"], o["n_failed"], o["n"], o["x"]) == (7, 7, 0, 1, 6, 2)
    assert (c["rate"], c["lo"], c["hi"]) == pytest.approx((4 / 6, *intervals.clopper_pearson(4, 6)))
    assert c["label"] == "" and math.isnan(c["true_delta"])         # cluster states: no truth, no label
    # the oracle with Delta_ab = 1.0: an artefactual-conditionality rate, band label, next to its true delta
    assert (o["label_kind"], o["label"]) == ("band", "unresolved")
    assert (o["true_delta"], o["true_delta_se"]) == (0.15, 0.002)
    assert o["coverage"] == pytest.approx(2 / 6)                    # [0, 0.2] covers 0.15 and [-0.1, 0.1] does not
    assert o["bias_delta"] == pytest.approx(0.1 * 2 / 6 - 0.15) and o["true_mu"] == 0.25
    assert c["tau2_hat_mean"] == pytest.approx(0.04) and c["testable_fraction"] == pytest.approx(6 / 7)
    t = by[("M2-O TREAT", "cluster", "state 1")]
    assert (t["n"], t["x"]) == (6, 2)                               # p_treat below 0.05 in replicates 1 and 3
    assert by[("M2-O omnibus", "oracle", "omnibus")]["x"] == 2
    # the paired difference within replicates: both decided in replicates 0, 1, 2, 3 and 6
    p = by[("cluster minus oracle", "", "")]
    diff = np.array([1, 0, 0, 1, 1])
    half = 1.96 * diff.std(ddof=1) / math.sqrt(5)
    assert (p["n"], p["n_dropped"], p["R"]) == (5, 2, 7)
    assert (p["rate"], p["lo"], p["hi"]) == pytest.approx((0.6, 0.6 - half, 0.6 + half))
    assert (p["label_kind"], p["label"]) == ("three-way", "above")
    assert sum(x["method"] == "cluster minus oracle" for x in rows) == 1
    # the misclassification rate: the mean over replicates with its replicate-bootstrap interval
    m = by[("misclassification", "", "cells")]
    assert m["rate"] == pytest.approx(np.mean(wrong)) and (m["R"], m["n"]) == (7, 7)
    assert (m["lo"], m["hi"]) == summary.bootstrap_interval(np.array(wrong), np.mean, cell.mcboot("misclassification"))
    assert cell.mcboot("misclassification") == "sim.cond.s6.Delta_ab=1.0,arm=with,rho0=0.mcboot.misclassification"
    assert m["misclass_state1"] == pytest.approx(np.mean(wrong) / 2) and m["small_cells_share"] == pytest.approx(0.1)
    assert m["cluster_units_mean"] == pytest.approx(63.0)
    # the within-cluster against the within-true-state correlation
    w = by[("within-state correlation", "", "state 1")]
    d = np.array(z_cluster) - np.array(z_true)
    half = 1.96 * d.std(ddof=1) / math.sqrt(7)
    assert (w["rate"], w["lo"], w["hi"]) == pytest.approx((d.mean(), d.mean() - half, d.mean() + half))
    assert (w["z_cluster"], w["r_true"]) == pytest.approx((np.mean(z_cluster), math.tanh(np.mean(z_true))))
    assert w["label"] == "above" and w["n"] == 7
    assert by[("within-state correlation", "", "all states")]["rate"] == pytest.approx(d.mean() / 2)


def test_oracle_label_is_a_bradley_label_where_the_states_are_identical(tmp_path):
    cell = D.cell("s6", NULL)
    assert s6.oracle_kind(cell) == "size" and s6.oracle_kind(D.cell("s6", WITH)) == "artefact"
    rec = scripted([0] * 40, [0] * 38 + [1, 1], [0.4] * 40, [0.3] * 40, [0.3] * 40)
    by = {(x["method"], x["analysis"]): x for x in s6.summarise(cell, rec)}
    o = by[("M2-O contrast t", "oracle")]
    assert (o["x"], o["n"], o["true_delta"], o["label_kind"]) == (2, 40, 0.0, "Bradley")
    assert o["label"] == "not resolved at R = 40" and o["p_calibrated"] == 0.0     # class P wording; no band at n = 40
    assert by[("M2-O contrast t", "cluster")]["label"] == "" and by[("M2-O contrast t", "cluster")]["x"] == 0
    p = by[("cluster minus oracle", "")]
    assert (p["rate"], p["label"]) == (pytest.approx(-0.05), "contains") and p["lo"] < 0 < p["hi"]
    # a cell whose replicates are not complete is left out of the table and named
    root = tmp_path / "cond"
    st = store.Store(root.parent, cell.stem)
    st.write(range(40), rec)
    assert st.path == root / "s6" / f"{cell.cell_id}.parquet"
    got = s6.tables([cell, D.cell("s0", "J=4,nbar=50,tau=0,rho0=0,pair=median")], root, s6.Context(None, {}))
    assert list(got) == ["sim_cond_cluster", "switch_inputs"] and len(got["switch_inputs"]) == 0
    assert len(got["sim_cond_cluster"]) == 0 and list(got["sim_cond_cluster"].columns) == s6.COLUMNS
    assert got["sim_cond_cluster"].attrs["left_out"] == [(cell.stem, 40, 500, "replicates not complete")]


def test_replicates_through_the_store_and_the_table_of_a_toy_cell(cal, tmp_path):
    full = D.cell("s6", WITH)
    cell = replace(full, R=2, rows=tuple(replace(x, n=2) for x in full.rows))
    truth = TR.Truth("s6", cell.cell_id, 4, mu={"O": np.array([0.2, 0.1, 0.1, 0.1])},
                     delta={"O": np.array([0.1, -1 / 30, -1 / 30, -1 / 30])}, se={"O": np.full(4, 0.001)},
                     se_mu={"O": np.full(4, 0.001)}, how={"O": "Monte Carlo"}, n_donors=200)
    ctx = s6.prepare(TR.store(cal, truth, cell))
    root = tmp_path / "cond"
    st = store.Store(root.parent, cell.stem)
    assert store.run(st, cell.R, lambda r: s6.replicate(cell, r, ctx)) == 2 and len(st.read()) == 16
    got = s6.tables([cell], root, ctx)
    tab = got["sim_cond_cluster"]
    assert tab.attrs["left_out"] == [] and list(tab.columns) == s6.COLUMNS and len(got["switch_inputs"]) == 0
    assert tab["method"].tolist() == ["M2-O contrast t", "M2-O TREAT", "M2-O omnibus"] * 2 + [
        "cluster minus oracle", "misclassification", "within-state correlation", "within-state correlation"]
    assert tab["analysis"].tolist() == ["cluster"] * 3 + ["oracle"] * 3 + [""] * 4 and (tab["R"] == 2).all()
    oracle = tab[(tab["analysis"] == "oracle") & (tab["method"] == "M2-O contrast t")].iloc[0]
    assert (oracle["true_delta"], oracle["true_mu"], oracle["label_kind"]) == (0.1, 0.2, "band")
    assert (tab["pair"] == "s6").all() and (tab["tau_lat"] == 0.3).all()
    assert tab["d_a"].tolist() == pytest.approx([0.3] * 10, abs=1e-9)   # the base detection of S6
    assert tab["m_a"].iloc[0] == cal["m.s6.TF"] and tab["n_dropped"].iloc[6] + tab["n"].iloc[6] == 2
