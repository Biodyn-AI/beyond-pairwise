"""Tests of the replicate module of the C3 simulation (``sagmb.sim.motifs.replicate``; keys ``sim.motifs_methods``,
``sim.motifs_tier1``, ``sim.motifs_truth``, ``motifs.n4`` (6), ``motifs.closure_test``, ``sim.run_rules`` (ii)).

Small cells are made from the design cells by ``dataclasses.replace`` (300 to 360 cells, 15 TFs, 100 targets, their
own names) and drawn on labels with a prefix of this file, so that no label equals a label of the study; the
replicate ranges of some method rows are shortened so that a replicate inside and one at the end of a range can be
analysed.

* every method row of an arm has its units on a replicate inside its range and none at the end of the range;
* the dataset row against the generator and ``pipeline.k_values``; a graph-null record, an N4 record, an N5 record
  and a label record recomputed from the modules with the same labels; the closure counts recounted test by test
  with ``dsep.d_separated``; the counts add up to the tests and the triangles;
* the same replicate twice, and after another replicate, gives the same rows;
* a method failure gives rows with its status for the block and for the blocks that rest on it and leaves the
  others as they are (also N3b at a budget that N4 does not use, N4 at the member k, S2 and the jackknife of arm
  A); an error of the code is raised; the two data errors of the methods, raised by the methods themselves, are
  recognised;
* the two flags of a label row are missing without a finite interval; a k0 = 0 replicate without a triangle at
  kappa = 10; one replicate of design size (arm CLO, about 2 s);
* the pilot against ``n4.pit_pilot``, as JSON, without an estimate; records through ``store.records`` and a store.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_motifs_replicate.py``
"""
from __future__ import annotations

import dataclasses
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from sagmb.common import rng
from sagmb.motifs import closure, graph, jackknife, labels, n4, n4r, n4w, pipeline, swaps
from sagmb.motifs.streams import Streams
from sagmb.sim import store
from sagmb.sim.motifs import design, dsep, generator, replicate
from sagmb.sim.motifs import inputs as inputs_mod

PREFIX = "test.sim_motifs_replicate."
SIZE = dict(n=300, n_tf=15, n_target=100, R=3)
M0 = dataclasses.replace(design.cell("M", "k03_phi000"), name="tiny_k03_phi000", **SIZE)
M50 = dataclasses.replace(design.cell("M", "k03_phi050"), name="tiny_k03_phi050", **SIZE)
PSI = dataclasses.replace(design.cell("PSI", "psi030"), name="tiny_psi030", **SIZE)
CLO = dataclasses.replace(design.cell("CLO", "phi100"), name="tiny_phi100", **SIZE)
O1 = dataclasses.replace(design.cell("O1", "k03_phi050"), name="tiny_o1", **SIZE)
A_SIZE = dict(n=360, n_tf=15, n_target=100, R=3, n_types=4, k0=3)
A1 = dataclasses.replace(design.cell("A", "A1"), name="tinyA1", **A_SIZE)
A3 = dataclasses.replace(design.cell("A", "A3"), name="tinyA3", **A_SIZE)
# k0 = 0 and so few TFs that replicate 0 has no triangle at kappa 5 and 10
EMPTY = dataclasses.replace(design.cell("M", "k00_none"), name="tiny6_k00_none", n=300, n_tf=6, n_target=300, R=6)
# replicate ranges of the small cells where they differ from those that design.reps gives them
RANGES = {"tiny_k03_phi000": {"n3b_kappa": 1, "n4_k0": 1, "n4_kmis": 1, "n4r_nott": 1, "n5": 1, "variants": 1,
                              "closure": 1},
          "tiny_k03_phi050": {"n5_oracle": 1, "variants": 0, "closure": 0, "n4_k0": 0},
          "tinyA1": {"k_member": 1, "s2": 1}, "tinyA3": {"n4r": 3}}
REAL_LABEL, REAL_PARTS, REAL_REPS = design.dataset_label, design.parts, design.reps


def _scratch(label: str) -> str:
    return label if label.startswith(PREFIX) else PREFIX + label


def _parts(*args, **kwargs):
    return design.Parts(**{k: _scratch(v) for k, v in dataclasses.asdict(REAL_PARTS(*args, **kwargs)).items()})


def _reps(c, method):
    n = RANGES.get(c.name, {}).get(method)
    return REAL_REPS(c, method) if n is None else range(n)


@pytest.fixture(scope="module", autouse=True)
def scratch_design():
    """Labels of this file for every dataset and part, and the shortened ranges of the small cells."""
    patch = pytest.MonkeyPatch()
    patch.setattr(design, "dataset_label", lambda *a, **k: _scratch(REAL_LABEL(*a, **k)))
    patch.setattr(design, "parts", _parts)
    patch.setattr(design, "reps", _reps)
    yield
    patch.undo()


@pytest.fixture(scope="module")
def inp():
    return inputs_mod.synthetic(1, n_tf=40, n_target=200)


@pytest.fixture(scope="module")
def inp_a():
    return inputs_mod.synthetic(1, n_tf=40, n_target=200, n_donors=6, n_states=4)


@pytest.fixture(scope="module")
def m0(inp):
    """Rows of replicates 0 (inside every range) and 1 (at the end of the shortened ranges) of the phi = 0 cell."""
    return replicate.analyse(M0, 0, inp, "exact"), replicate.analyse(M0, 1, inp, "exact")


@pytest.fixture(scope="module")
def a1(inp_a):
    return replicate.analyse(A1, 0, inp_a, "pit")


def made(cell, r, inputs):
    """The dataset of a replicate as the module draws it: ``(params, data, streams, keys, obs)``."""
    parts = design.parts(cell, "rep", r)
    params = generator.parameters(cell, parts, inputs)
    data = generator.dataset(cell, params, parts, inputs, counts=False)
    streams = Streams(design.dataset_label(cell, "rep", r))
    keys = graph.tie_keys(streams.tie_key(), cell.n_tf, cell.p)
    return params, data, streams, keys, pipeline.observe(data.X, cell.n_tf, keys, cell.kappas)


def pick(rows, method, unit=None, **where):
    found = [x for x in rows if x["method"] == method and unit in (None, x["unit"])
             and all(x.get(k) == v for k, v in where.items())]
    return found[0] if unit is not None and len(found) == 1 else found


def units(rows, method, design_row=None):
    return {x["unit"] for x in rows if x["method"] == method and design_row in (None, x["design_row"])}


def comparable(rows, drop=("timing",)):
    """Rows without the timing rows, NaN equal to NaN."""
    def value(v):
        return "nan" if isinstance(v, float) and math.isnan(v) else v
    return [tuple(sorted((k, value(v)) for k, v in x.items())) for x in rows if x["method"] not in drop]


def refuse(error):
    """A block that raises ``error``."""
    def block(*args, **kwargs):
        raise error
    return block


def failed(rows):
    return {(x["method"], x["design_row"]) for x in rows if x["status"].startswith("failed")}


def by_hand_p(obs, values):
    v = np.asarray(values, dtype=float)
    up, low = (1 + (v >= obs).sum()) / (v.size + 1), (1 + (v <= obs).sum()) / (v.size + 1)
    return up, low, min(1.0, 2 * min(up, low))


# ----------------------------------------------------------------------------
# Which rows a replicate has
# ----------------------------------------------------------------------------


N4_UNITS = {f"kap100.{s}" for s in ("theta", "theta_cal", "theta_m")}
NULL_UNITS = {f"s1.kap100.{null}.{stat}.b{B}" for null, stats in (("n1", "tri m"), ("n1b", "tri m"), ("n3", "tri"),
              ("n3b", "tri")) for stat in stats.split() for B in ("199", "039")}


def test_arm_m_rows_inside_and_at_the_end_of_a_range(m0):
    inside, at_end = m0
    assert units(inside, "dataset") == {""} and units(inside, "observed", "all") == {"s1.kap050", "s1.kap100",
                                                                                     "s1.kap200"}
    assert units(inside, "graph_null", "nulls") == NULL_UNITS == units(at_end, "graph_null", "nulls")
    assert units(inside, "graph_null", "n3b_kappa") == {f"s1.kap{k}.n3b.tri.b{B}" for k in ("050", "200")
                                                        for B in ("199", "039")}
    assert units(inside, "graph_null", "variants") == {f"{t}.kap100.n3b.tri.b{B}" for t in ("fadj", "lw")
                                                       for B in ("199", "039")}
    assert units(inside, "observed", "variants") == {"fadj.kap100", "lw.kap100"}
    assert units(inside, "n4", "n4") == {f"s1.kstar.{u}" for u in N4_UNITS} == units(at_end, "n4")
    assert units(inside, "n4", "n4_k0") == {f"s1.k0.{u}" for u in N4_UNITS}
    assert units(inside, "n4", "n4_kmis") == {f"s1.{role}.{u}" for role in ("kmis_low", "kmis_high")
                                              for u in N4_UNITS}
    assert {x["k"] for x in pick(inside, "n4", role="kmis_low")} == {2}        # ceil(3 / 2) and 2 x 3 + 2
    assert {x["k"] for x in pick(inside, "n4", role="kmis_high")} == {8}
    assert units(inside, "n4r") == {"n4r", "n4r_nott"} and units(at_end, "n4r") == {"n4r"}
    assert units(inside, "n5") == {"test"} and units(at_end, "n5") == set()
    assert units(inside, "closure_share") == set(closure.SHARE_GROUPS) and len(units(inside, "closure_test")) == 8
    assert len(units(inside, "closure_triangle")) == 28 and len(units(inside, "provenance")) == 14
    for absent in ("n3b_kappa", "variants", "n4_k0", "n4_kmis", "closure", "n4r_nott", "n5"):
        assert not [x for x in at_end if x["design_row"] == absent], absent
    assert units(at_end, "provenance") == units(inside, "provenance")          # provenance on every replicate
    assert {"generate", "nulls", "closure", "n5", "total"} <= units(inside, "timing")
    for rows in m0:
        assert all(x["status"] and x["replicate"] == rows[0]["replicate"] for x in rows)
        keys = [(x["method"], x["unit"]) for x in rows]
        assert len(keys) == len(set(keys))


def test_rows_of_the_other_arms(inp, inp_a, a1, monkeypatch):
    psi = replicate.analyse(PSI, 0, inp, "pit")
    assert {x["method"] for x in psi} == {"dataset", "observed", "provenance", "graph_null", "n4", "timing"}
    assert units(psi, "graph_null") == NULL_UNITS and units(psi, "n4") == {f"s1.kstar.{u}" for u in N4_UNITS}
    d = pick(psi, "dataset", "")
    assert d["n_mutual"] > 0 and 0 <= d["psi_c"] <= 1                           # reverse arcs and their rescaling
    assert sum(x["n_tri"] for x in pick(psi, "provenance")) == pick(psi, "observed", "s1.kap100")["tri"]

    clo = replicate.analyse(CLO, 0, inp, "pit")
    assert {x["method"] for x in clo} == {"dataset", "observed", "provenance", "closure_test", "closure_triangle",
                                          "closure_share", "timing"}
    assert pick(clo, "closure_share", "all")["df"] == 9 and pick(clo, "closure_share", "all")["D"] == 10
    assert "fit" in units(clo, "timing") and pick(clo, "closure_share", "all")["fit_iterations"] >= 1

    o1 = replicate.analyse(O1, 0, inp, "pit")
    assert {x["design_row"] for x in o1} == {"all", "nulls", "n4", "n4r", "closure"}

    oracle = replicate.analyse(M50, 0, inp, "pit")
    row = pick(oracle, "n5", "oracle")
    assert units(oracle, "n5") == {"oracle"} and row["n5_n"] == 10 and row["status"] == "decided"
    assert "p_value" not in row and not [x for x in replicate.analyse(M50, 1, inp, "pit") if x["method"] == "n5"]

    assert units(a1, "observed") == {"s1.kap100", "s1.kap025", "s2.kap100"}
    assert units(a1, "graph_null", "n3b_kappa") == {"s1.kap025.n3b.tri.b199", "s1.kap025.n3b.tri.b039"}
    assert units(a1, "graph_null", "s2") == {"s2.kap100.n3b.tri.b199", "s2.kap100.n3b.tri.b039"}
    both = {f"{k}.{s}" for k in ("kap100", "kap025") for s in ("theta", "theta_cal", "theta_m")}
    assert units(a1, "n4", "n4") == {f"s1.kstar.{u}" for u in both}
    assert units(a1, "n4", "k_member") == {f"s1.kmember.{u}" for u in both}
    assert units(a1, "n4", "s2") == {f"s2.kstar.{u}" for u in N4_UNITS}
    stats = {f"{k}.{s}" for k in ("kap100", "kap025") for s in ("theta", "theta_cal")}
    assert units(a1, "label", "jackknife") == {f"primary.s1.{u}" for u in stats}
    assert units(a1, "label", "k_member") == {f"kmember.s1.{u}" for u in stats}
    assert units(a1, "label", "s2") == {"primary.s2.kap100.theta", "primary.s2.kap100.theta_cal"}
    late = replicate.analyse(A1, 1, inp_a, "pit")                               # at the end of both ranges
    assert not [x for x in late if x["design_row"] in ("k_member", "s2")] and units(late, "label") == {
        f"primary.s1.{u}" for u in stats}
    a3 = replicate.analyse(A3, 0, inp_a, "pit")
    assert units(a3, "n4r") == {"n4r"} and not units(a1, "n4r") and not units(a3, "label", "s2")
    monkeypatch.setitem(RANGES, "tinyA3", {"n4r": 3, "jackknife": 0})           # donor folds without the jackknife
    alone = replicate.analyse(A3, 0, inp_a, "pit")
    assert not units(alone, "label") and comparable([x for x in alone if x["method"].startswith("closure")]) == (
        comparable([x for x in a3 if x["method"].startswith("closure")]))


# ----------------------------------------------------------------------------
# Records against the modules
# ----------------------------------------------------------------------------


def test_dataset_row_and_k_values(m0, inp):
    params, data, _, _, obs = made(M0, 0, inp)
    row = pick(m0[0], "dataset", "")
    kv = pipeline.k_values(data.X, data.type_counts)
    assert (row["k_hat"], row["k_ct"], row["k_star"], row["k_member"]) == tuple(kv[:4])
    assert (row["F"], row["Fbar_0"], row["n_tt"], row["n_tn"]) == tuple(params.info[k] for k in (
        "F", "Fbar_0", "n_tt", "n_tn"))
    assert row["phi_hat"] == pytest.approx(row["F"] / row["Fbar_0"] - 1) and row["phi_short"] == 0
    assert row["n_const"] == int(graph.constant_genes(data.X).sum()) and row["ranks"] == "exact"
    assert row["zero_cells"] == data.info["zero_cells"] and (row["n"], row["p"]) == data.X.shape
    for kappa, unit in ((5, "s1.kap050"), (10, "s1.kap100"), (20, "s1.kap200")):
        st, seen = obs.stat(kappa), pick(m0[0], "observed", unit)
        assert (seen["tri"], seen["t2"], seen["t3"], seen["m"], seen["wedges"], seen["K"]) == (
            st.tri, st.t2, st.t3, st.m, st.wedges, kappa * 15)
        assert seen["formula_n3b"] == obs.n3b[obs.index(kappa)].mu


def test_graph_null_records(m0, inp):
    _, _, streams, _, obs = made(M0, 0, inp)
    edges = obs.edges_at(10)
    for null in ("n3b", "n1"):
        names = [streams.graph_null("s1", 10, null, g) for g in range(199)]
        mixed = swaps.mixing(edges, 15, 115, null, names, [streams.graph_null_mix("s1", null, g)
                                                           for g in range(100)])
        for stat, obs_value, values in (("tri", obs.stat(10).tri, mixed.draws.tri), ("m", obs.stat(10).m,
                                                                                     mixed.draws.m)):
            if stat == "m" and null == "n3b":
                continue
            for B in (199, 39):
                row = pick(m0[0], "graph_null", f"s1.kap100.{null}.{stat}.b{B:03d}")
                up, low, two = by_hand_p(obs_value, values[:B])
                assert (row["p_up"], row["p_low"], row["p_value"]) == pytest.approx((up, low, two))
                assert (row["decision"], row["decision_up"]) == (int(two <= 0.05), int(up <= 0.05))
                assert row["null_mean"] == pytest.approx(values[:B].mean())
                assert row["null_sd"] == pytest.approx(values[:B].std(ddof=1))
                assert row["ratio"] == pytest.approx(obs_value / values[:B].mean())
                assert (row["factor"], row["mixed"], row["mix_steps"], row["B"]) == (
                    mixed.factor, 1, len(mixed.steps), B)
                assert row["repeated"] == int(mixed.factor > swaps.ATTEMPTS[null]) and row["status"] == "decided"
    factor = pick(m0[0], "graph_null", "s1.kap100.n3b.tri.b199")["factor"]
    draws = swaps.null_draws(obs.edges_at(20), 15, 115, "n3b", [streams.graph_null("s1", 20, "n3b", g)
                                                                for g in range(199)], factor)
    row = pick(m0[0], "graph_null", "s1.kap200.n3b.tri.b199")
    assert row["p_value"] == pytest.approx(by_hand_p(obs.stat(20).tri, draws.tri)[2])
    assert (row["factor"], row["mixed"], row["design_row"]) == (factor, 0, "n3b_kappa")


def test_n4_and_n5_records(m0, inp):
    params, data, streams, keys, obs = made(M0, 0, inp)
    nulls = pipeline.graph_tests(obs, streams, 10, ("n3b",))
    res = pipeline.n4_block(data.X, obs, 2, streams, kappas_inner=(10,), ranks="exact", factor=nulls["n3b"].factor,
                            obs_null={10: nulls["n3b"]})
    i = res.index(10)
    tri, ratio = res.tri[:, i], res.tri[:, i] / res.null_mean[:, i]
    for stat, obs_value, values, estimate in (
            ("theta", res.tri_obs[i], tri, math.log(res.tri_obs[i]) - math.log(tri.mean())),
            ("theta_m", res.m_obs[i], res.m[:, i], math.log(res.m_obs[i]) - math.log(res.m[:, i].mean())),
            ("theta_cal", res.tri_obs[i] / nulls["n3b"].tri[:20].mean(), ratio,
             math.log(res.tri_obs[i] / nulls["n3b"].tri.mean()) - np.log(ratio).mean())):
        row = pick(m0[0], "n4", f"s1.kmis_low.kap100.{stat}")
        up, low, two = by_hand_p(obs_value, values)
        assert (row["p_up"], row["p_low"], row["p_value"]) == pytest.approx((up, low, two))
        assert (row["decision"], row["decision_up"]) == (int(two <= 0.05), int(up <= 0.05))
        assert row["estimate"] == pytest.approx(estimate) and row["rep_mean"] == pytest.approx(values.mean())
        assert (row["k"], row["role"], row["B"], row["ranks"], row["design_row"], row["status"]) == (
            2, "kmis_low", 39, "exact", "n4_kmis", "decided")
        assert row["fit_iterations"] == res.model.info["iterations"] and row["n_heywood"] == res.model.info[
            "n_heywood"]
        assert row["rep_n_const_max"] == res.n_const.max()
    # at k0 = 3 one replicate of this small cell has no triangle: its ratio has no value, so the calibrated test
    # and theta^cal are not finite, while the test of Tri and theta stand
    lost, kept = (pick(m0[0], "n4", f"s1.k0.kap100.{stat}") for stat in ("theta_cal", "theta"))
    assert lost["status"] == "not finite" and lost["decision"] is None and math.isnan(lost["estimate"])
    assert kept["status"] == "decided" and kept["rep_zero"] == 1 and math.isfinite(kept["estimate"])

    tri5 = np.array([pipeline.observe(generator.n5_dataset(M0, params, None, streams.n5(b), inp, counts=False).X,
                                      15, keys, (10,)).stat(10).tri for b in range(39)])
    row = pick(m0[0], "n5", "test")
    assert (row["n5_n"], row["n5_mean"], row["obs"]) == (39, pytest.approx(tri5.mean()), obs.stat(10).tri)
    assert row["p_value"] == pytest.approx(by_hand_p(obs.stat(10).tri, tri5)[2])
    assert row["estimate"] == pytest.approx(math.log(obs.stat(10).tri) - math.log(tri5.mean()))


def recount(clo, arcs, loadings, mutual=None):
    """The closure counts of a dataset, test by test and triangle by triangle: dicts unit -> counts."""
    code, shares, _, _ = dsep.provenance(arcs, mutual, loadings, clo.triangles)
    t = clo.tests
    truth = [dsep.d_separated(arcs, loadings.shape[0], int(u), int(v), int(w) if g else None)
             for u, v, w, g in zip(t.u, t.v, t.w, t.given_w)]
    per_test, per_tri = {}, {}
    for i, sep in enumerate(truth):
        unit = ".".join((("Fw" if t.given_w[i] else "F"), "dsep" if sep else "dcon",
                         "ffl" if code[t.tri[i]] == dsep.FFL else "other"))
        c = per_test.setdefault(unit, [0, 0, 0])
        c[0] += 1
        c[1] += bool(clo.result.p[i] <= 0.05)
        c[2] += bool(clo.fisher.p[i] <= 0.05)
    for j in range(len(clo.triangles)):
        null = any(sep for i, sep in enumerate(truth) if t.tri[i] == j)
        unit = ".".join(("null" if null else "alt", dsep.CLASSES[code[j]], "prog" if shares[j] else "noprog"))
        c = per_tri.setdefault(unit, [0, 0, 0])
        c[0] += 1
        c[1] += bool(clo.ffl[j])
        c[2] += bool(clo.failed[j])
    return per_test, per_tri, code


def check_closure(rows, clo, per_test, per_tri, code, n_tf=15):
    for x in pick(rows, "closure_test"):
        assert [x["n_tests"], x["n_reject"], x["n_reject_fisher"]] == per_test.get(x["unit"], [0, 0, 0]), x["unit"]
        assert x["n_decided"] + x["n_failed"] == x["n_tests"]
    for x in pick(rows, "closure_triangle"):
        assert [x["n_tri"], x["n_called"], x["n_failed"]] == per_tri.get(x["unit"], [0, 0, 0]), x["unit"]
    n_tri = len(clo.triangles)
    assert sum(x["n_tests"] for x in pick(rows, "closure_test")) == len(clo.tests.tri) > 0
    assert sum(x["n_tri"] for x in pick(rows, "closure_triangle")) == n_tri == sum(
        x["n_tri"] for x in pick(rows, "provenance")) == pick(rows, "observed", "s1.kap100")["tri"]
    three = clo.triangles[:, 2] < n_tf
    for g, mask in (("all", np.ones(n_tri, dtype=bool)), ("two_tf", ~three), ("three_tf", three)):
        row = pick(rows, "closure_share", g)
        assert (row["n_tri"], row["n_called"], row["n_true_ffl"]) == (mask.sum(), clo.ffl[mask].sum(), (
            (code == dsep.FFL) & mask).sum())
        assert row["status"] == ("decided" if mask.any() else "untestable")
        if mask.any():
            assert row["estimate"] == pytest.approx(clo.ffl[mask].mean())
            assert row["true_share"] == pytest.approx((code[mask] == dsep.FFL).mean())


def test_closure_counts_with_pseudo_donor_groups(m0, inp):
    params, data, streams, _, obs = made(M0, 0, inp)
    k_star = pick(m0[0], "dataset", "")["k_star"]
    model = n4.fit(None, k_star, lat=pipeline.latent(data.X))
    triangles, tests = pipeline.closure_tests(obs, 10)
    groups = closure.pseudo_donor_groups(streams.closure_groups(), 300)
    assert np.bincount(groups).tolist() == [30] * 10
    clo = pipeline.closure_block(model, obs, 10, pipeline.fold_closure(data.X, groups, model, tests).z, df=9)
    check_closure(m0[0], clo, *recount(clo, params.arcs, params.loadings))
    assert pick(m0[0], "closure_share", "all")["k"] == k_star


def test_label_records_and_closure_with_donor_folds(a1, inp_a):
    params, data, streams, keys, obs = made(A1, 0, inp_a)
    k_star, k_m = (pick(a1, "dataset", "")[k] for k in ("k_star", "k_member"))
    nulls = pipeline.graph_tests(obs, streams, 10, ("n3b",))
    f = nulls["n3b"].factor
    obs_null = {10: nulls["n3b"], 2.5: pipeline.graph_tests(obs, streams, 2.5, ("n3b",), mix=False,
                                                           factor=f)["n3b"]}
    res = {k: pipeline.n4_block(data.X, obs, k, streams, kappas_inner=(10, 2.5), factor=f, obs_null=obs_null)
           for k in (k_star, k_m)}
    tests = pipeline.closure_tests(obs, 10)[1]
    jk = pipeline.jackknife_block(data.X, data.donor, obs, res, streams, tests=tests)
    seen_finite = set()
    for member, k in (("primary", k_star), ("kmember", k_m)):
        for kappa, token in ((10, "kap100"), (2.5, "kap025")):
            for stat in ("theta", "theta_cal"):
                entry, row = jk.entries[(k, stat, kappa)], pick(a1, "label", f"{member}.s1.{token}.{stat}")
                iv = entry.interval
                assert (row["k"], row["D"], row["df"], row["df_d1"], row["B_fold"]) == (k, 6, jk.df, 5, 10)
                assert row["status"] == ("decided" if iv.finite else "not finite")
                assert row["label"] == entry.label and row["label_d1"] == entry.label_d1
                seen_finite.add(iv.finite)
                if not iv.finite:
                    assert row["label"] == labels.NOT_FINITE and row["decision"] is None
                    assert row["flag_mc"] is None and row["flag_budget"] is None
                    continue
                assert row["label"] == labels.label(row["lower"], row["upper"])
                assert row["decision"] == int(row["label"] in labels.DECISIVE)
                for name, value in (("estimate", iv.estimate), ("lower", iv.lower), ("upper", iv.upper),
                                    ("se", iv.se), ("lower_d1", iv.lower_d1), ("upper_d1", iv.upper_d1),
                                    ("V_J", iv.V_J), ("V_MC", iv.V_MC), ("V_MC_g", iv.V_MC_g), ("V", iv.V),
                                    ("v", 10 * iv.V_MC), ("fold_min", entry.theta_fold.min())):
                    assert row[name] == pytest.approx(value), name
                assert row["flag_mc"] == int(iv.V_MC + iv.V_MC_g > iv.V_J / 2)
                assert row["flag_budget"] == int(math.sqrt(iv.V_MC) > labels.DELTA / 4)
                assert row["upper"] - row["lower"] > row["upper_d1"] - row["lower_d1"]      # df 2 against 5
    assert seen_finite == {True, False}                 # the kappa = 2.5 graphs of this small cell lose their triangles
    assert pick(a1, "dataset", "")["df_kish"] == jk.df == pick(a1, "closure_share", "all")["df"]
    clo = pipeline.closure_block(res[k_star].model, obs, 10, jk.z_folds[k_star], jk.df)
    check_closure(a1, clo, *recount(clo, params.arcs, params.loadings))
    s2 = pick(a1, "label", "primary.s2.kap100.theta_cal")
    assert (s2["score"], s2["design_row"], s2["ranks"], s2["k"]) == ("s2", "s2", "exact", k_star)
    assert pick(a1, "observed", "s2.kap100")["n_blocks"] > 0


def test_member_k_equal_to_k_star(inp_a, monkeypatch):
    real = pipeline.k_values
    monkeypatch.setattr(pipeline, "k_values", lambda *a: real(*a)._replace(k_member=real(*a).k_star))
    rows = replicate.analyse(A1, 0, inp_a, "pit")
    assert sum(u.startswith("n4.k") for u in units(rows, "timing")) == 1         # one fit, one set of replicates
    for x in pick(rows, "label", member="kmember") + pick(rows, "n4", role="kmember"):
        twin = pick(rows, x["method"], x["unit"].replace("kmember", "primary" if x["method"] == "label"
                                                         else "kstar"))
        assert x["k_equal"] == 1 and x["k"] == twin["k"]
        assert (x["status"], x.get("label")) == (twin["status"], twin.get("label"))
        assert x["estimate"] == pytest.approx(twin["estimate"], nan_ok=True)


# ----------------------------------------------------------------------------
# Determinism, failures, pilot, store
# ----------------------------------------------------------------------------


def test_same_rows_again_and_after_another_replicate(m0, a1, inp, inp_a):
    assert comparable(replicate.analyse(M0, 0, inp, "exact")) == comparable(m0[0])       # after replicate 1
    replicate.analyse(A3, 1, inp_a, "pit")
    assert comparable(replicate.analyse(A1, 0, inp_a, "pit")) == comparable(a1)
    assert comparable(replicate.analyse(M0, 0, inp, "pit")) != comparable(m0[0])         # the ranks are an input
    with pytest.raises(ValueError):
        replicate.analyse(M0, 0, inp, "midranks")


def test_a_method_failure_is_a_status_and_an_error_of_the_code_is_raised(m0, inp, monkeypatch):
    k_star = pick(m0[0], "dataset", "")["k_star"]
    with monkeypatch.context() as patch:                # N4+R fails: its two rows, nothing else
        patch.setattr(pipeline, "n4r_block", refuse(np.linalg.LinAlgError("forced")))
        rows = replicate.analyse(M0, 0, inp, "exact")
    lost = pick(rows, "n4r")
    assert [x["status"] for x in lost] == ["failed: LinAlgError"] * 2 and "forced" in lost[0]["note"]
    assert comparable(rows, ("timing", "n4r")) == comparable(m0[0], ("timing", "n4r"))
    with monkeypatch.context() as patch:                # a ValueError of a method for its own data
        patch.setattr(pipeline, "n4r_block", refuse(ValueError("the residual graph has no edge")))
        rows = replicate.analyse(M0, 0, inp, "exact")
    assert {x["status"] for x in pick(rows, "n4r")} == {"failed: ValueError"}

    real = pipeline.n4_block
    with monkeypatch.context() as patch:                # the fit at k* fails: every block that rests on it
        patch.setattr(pipeline, "n4_block", lambda X, obs, k, *a, **kw: refuse(ZeroDivisionError("forced"))()
                      if k == k_star else real(X, obs, k, *a, **kw))
        rows = replicate.analyse(M0, 0, inp, "exact")
    assert {x["status"] for x in rows if x["status"].startswith("failed")} == {"failed: ZeroDivisionError"}
    assert failed(rows) == {("n4", "n4"), ("closure_share", "closure"), ("n4r", "n4r"), ("n4r", "n4r_nott"),
                            ("graph_null", "variants"), ("observed", "variants")}
    assert units(rows, "n4", "n4") == {f"s1.kstar.{u}" for u in N4_UNITS} and not units(rows, "closure_test")
    keep = ("timing", "n4r", "closure_share", "closure_test", "closure_triangle")
    same = [x for x in rows if x["design_row"] not in ("n4", "variants")]
    assert comparable(same, keep) == comparable([x for x in m0[0] if x["design_row"] not in ("n4", "variants")],
                                                keep)

    with monkeypatch.context() as patch:                # no k values: the dataset row and every block with a k
        patch.setattr(pipeline, "k_values", refuse(np.linalg.LinAlgError("forced")))
        rows = replicate.analyse(M0, 0, inp, "exact")
    assert pick(rows, "dataset", "")["status"] == "failed: LinAlgError"
    assert {x["status"] for x in rows if x["method"] in ("n4", "n4r", "closure_share")} == {"failed: LinAlgError"}
    assert {x["status"] for x in pick(rows, "graph_null", design_row="nulls")} == {"decided"}
    assert all(x["status"] for x in rows)

    for error in (KeyError("an error of the code"), ValueError("wrong shape")):
        with monkeypatch.context() as patch:
            patch.setattr(pipeline, "variant_tests", refuse(error))
            with pytest.raises(type(error)):
                replicate.analyse(M0, 0, inp, "exact")
    assert replicate.is_method_failure(FloatingPointError()) and not replicate.is_method_failure(TypeError())


def test_the_data_errors_of_the_methods_are_method_failures():
    """The two ValueErrors that count as method failures, raised by the methods on data that cause them: a
    change of their wording must fail here, not stop a run."""
    p = 20
    model = SimpleNamespace(rho=np.eye(p, dtype=np.float32), lam=np.zeros((p, 0)), psi=np.ones(p))
    keys = graph.tie_keys(PREFIX + "data_errors.tie_key", 4, p)
    with pytest.raises(ValueError) as no_edge:          # every gene constant: no ranked pair, no residual graph
        n4r.observed_graph(model, 4, 10, keys, np.ones(p, dtype=bool))
    with pytest.raises(ValueError) as no_block:         # three blocks of 4 cells
        n4w.fit(np.ones((12, 5), dtype=np.float32), np.repeat(np.arange(3), 4), 1)
    assert replicate.is_method_failure(no_edge.value) and replicate.is_method_failure(no_block.value)
    with pytest.raises(ValueError) as shape:            # an error of the caller, with another text
        n4w.fit(np.ones((12, 5), dtype=np.float32), np.arange(3), 1)
    assert not replicate.is_method_failure(shape.value)


def test_flags_of_a_label_row_need_a_finite_interval():
    g = rng(PREFIX + "flags")
    fold, y_fold, y_full = g.normal(0.1, 0.05, 5), g.normal(0.0, 0.1, (4, 5)), g.normal(0.0, 0.1, 8)
    cases = {"finite": jackknife.interval(0.1, fold, y_fold, y_full, 3),
             "full": jackknife.interval(0.1, fold, y_fold, np.r_[y_full[:-1], np.nan], 3),   # the full-data term
             "fold": jackknife.interval(0.1, np.r_[fold[:-1], np.nan], y_fold, y_full, 3)}  # a fold estimate
    fits = {"error": [None] * 5, "iterations": np.full(5, 3), "converged": np.ones(5, dtype=int),
            "n_heywood": np.zeros(5, dtype=int)}
    seen = {}
    for name, iv in cases.items():
        entry = pipeline.Entry(iv, labels.label(iv.lower, iv.upper), labels.label(iv.lower_d1, iv.upper_d1), fold,
                               y_fold, iv.v, iv.flag_mc, labels.mc_budget_not_met(iv.V_MC))
        jk = SimpleNamespace(entries={(2, "theta", 10): entry, (2, "theta_cal", 10): entry}, D=5, d_kish=4.2,
                             B_fold=4, ranks="pit", factor=100.0, fits={2: fits})
        out = replicate._Rows(0)
        replicate._label_rows(out, "jackknife", jk, SimpleNamespace(B=8), "primary", "s1", "jackknife", 2, (10,))
        seen[name] = out.rows[0]
    iv, row = cases["finite"], seen["finite"]
    assert (row["status"], row["flag_mc"], row["flag_budget"]) == (
        "decided", int(iv.V_MC + iv.V_MC_g > iv.V_J / 2), int(math.sqrt(iv.V_MC) > labels.DELTA / 4))
    # only the full-data term is not finite: V_J, V_MC and v stand, the interval and so the two flags do not
    row = seen["full"]
    assert row["status"] == "not finite" and all(math.isfinite(row[c]) for c in ("V_J", "V_MC", "V_MC_g", "v"))
    assert row["flag_mc"] is None and row["flag_budget"] is None
    row = seen["fold"]                                  # V_J is NaN: the comparison itself has no value
    assert row["status"] == "not finite" and math.isnan(row["V_J"]) and cases["fold"].flag_mc is False
    assert row["flag_mc"] is None and row["flag_budget"] is None


def test_a_failed_n3b_at_another_budget_stays_there(m0, inp, inp_a, monkeypatch):
    real = pipeline.graph_tests

    def failing(at):
        def graph_tests(obs, streams, kappa=10, *args, **kwargs):
            if kappa == at:
                raise np.linalg.LinAlgError("forced")
            return real(obs, streams, kappa, *args, **kwargs)
        return graph_tests

    with monkeypatch.context() as patch:                # arm M: N4 has its inner graphs at kappa 10 only
        patch.setattr(pipeline, "graph_tests", failing(5))
        rows = replicate.analyse(M0, 0, inp, "exact")
    lost = {x["unit"] for x in rows if x["status"].startswith("failed")}
    assert lost == {"s1.kap050.n3b.tri.b199", "s1.kap050.n3b.tri.b039"}
    assert "n3b_kappa.kap050" in pick(rows, "graph_null", "s1.kap050.n3b.tri.b199")["note"]
    assert comparable([x for x in rows if x["unit"] not in lost]) == comparable(
        [x for x in m0[0] if x["unit"] not in lost])                             # N4 and kappa 20 as they were
    assert {u for u in units(rows, "timing") if u.startswith("n3b")} == {"n3b_kappa"}

    with monkeypatch.context() as patch:                # arm A: kappa 2.5 is an inner budget of N4
        patch.setattr(pipeline, "graph_tests", failing(2.5))
        rows = replicate.analyse(A3, 0, inp_a, "pit")
    assert failed(rows) == {("graph_null", "n3b_kappa"), ("n4", "n4"), ("label", "jackknife"),
                            ("closure_share", "closure"), ("n4r", "n4r")}
    assert {x["status"] for x in pick(rows, "graph_null", design_row="nulls")} == {"decided"}


def test_failed_blocks_of_arm_a(a1, inp_a, monkeypatch):
    k_m = pick(a1, "dataset", "")["k_member"]
    real = pipeline.n4_block

    def rest(rows, skip):
        return comparable([x for x in rows if x["design_row"] not in skip])

    with monkeypatch.context() as patch:                # N4 at the member k fails, k* stands
        patch.setattr(pipeline, "n4_block", lambda X, obs, k, *a, **kw: refuse(np.linalg.LinAlgError("forced"))()
                      if k == k_m else real(X, obs, k, *a, **kw))
        rows = replicate.analyse(A1, 0, inp_a, "pit")
    assert failed(rows) == {("n4", "k_member"), ("label", "k_member")}
    assert units(rows, "label", "k_member") == units(a1, "label", "k_member")
    assert rest(rows, ("k_member",)) == rest(a1, ("k_member",))                  # the primary labels, closure, S2

    with monkeypatch.context() as patch:                # S2 without a block of 10 cells
        patch.setattr(pipeline, "s2_block", refuse(ValueError("no block with at least 10 cells")))
        rows = replicate.analyse(A1, 0, inp_a, "pit")
    assert failed(rows) == {("observed", "s2"), ("graph_null", "s2"), ("n4", "s2"), ("label", "s2")}
    assert {x["status"] for x in rows if x["design_row"] == "s2"} == {"failed: ValueError"}
    assert {x["unit"] for x in rows if x["design_row"] == "s2"} == {x["unit"] for x in a1 if x["design_row"] == "s2"}
    assert rest(rows, ("s2",)) == rest(a1, ("s2",))

    with monkeypatch.context() as patch:                # the jackknife: its labels and the closure test on its folds
        patch.setattr(pipeline, "jackknife_block", refuse(np.linalg.LinAlgError("forced")))
        rows = replicate.analyse(A1, 0, inp_a, "pit")
    assert failed(rows) == {("label", "jackknife"), ("label", "k_member"), ("closure_share", "closure")}
    assert not units(rows, "closure_test") and units(rows, "label") == units(a1, "label")
    assert rest(rows, ("jackknife", "k_member", "closure")) == rest(a1, ("jackknife", "k_member", "closure"))
    assert comparable(pick(rows, "n4", role="kmember")) == comparable(pick(a1, "n4", role="kmember"))


def test_k0_zero_without_a_triangle_and_a_replicate_of_design_size(inp):
    rows = replicate.analyse(EMPTY, 0, inp, "pit")
    assert pick(rows, "observed", "s1.kap100")["tri"] == 0 and pick(rows, "dataset", "")["k_ct"] == 1
    assert {x["status"] for x in rows} == {"decided", "not finite", "untestable"}          # no failure, no stop
    assert {x["status"] for x in pick(rows, "closure_share")} == {"untestable"}
    assert sum(x["n_tests"] for x in pick(rows, "closure_test")) == 0 == sum(
        x["n_tri"] for x in pick(rows, "provenance") + pick(rows, "closure_triangle"))
    for role, k in (("kstar", 1), ("k0", 0)):           # k0 = 0: N4 with independent margins
        theta, cal = (pick(rows, "n4", f"s1.{role}.kap100.{stat}") for stat in ("theta", "theta_cal"))
        assert (theta["k"], theta["status"], theta["decision"], theta["obs"]) == (k, "decided", 0, 0)
        assert theta["p_up"] == 1.0 and theta["p_low"] == (1 + theta["rep_zero"]) / 40     # Tri_obs = 0
        assert math.isnan(theta["estimate"]) and math.isnan(cal["estimate"])
        assert cal["status"] == "not finite" and cal["decision"] is None                   # a replicate ratio 0 / 0
    assert pick(rows, "n4r", "n4r")["status"] == "decided" and math.isnan(pick(rows, "n4r", "n4r")["estimate"])

    big = design.cell("CLO", "phi100")                  # design size, under the labels of this file
    rows = replicate.analyse(big, 0, inp, "pit")
    d, share = pick(rows, "dataset", ""), {g: pick(rows, "closure_share", g) for g in closure.SHARE_GROUPS}
    assert (d["n"], d["p"], d["n_tf"]) == (2000, 1100, 100) and {x["status"] for x in rows} <= {"decided",
                                                                                              "untestable"}
    assert share["all"]["n_tri"] == pick(rows, "observed", "s1.kap100")["tri"] > 0
    assert sum(x["n_tests"] for x in pick(rows, "closure_test")) == (
        5 * share["two_tf"]["n_tri"] + 6 * share["three_tf"]["n_tri"])
    assert (share["all"]["df"], share["all"]["D"], share["all"]["k"]) == (9, 10, d["k_star"])


def test_pilot(inp, inp_a):
    out = replicate.pilot(A1, inp_a)
    assert json.loads(json.dumps(out)) == out
    assert set(out) == {"cell", "dataset", "n", "p", "kappas", "Ks", "J", "k_hat", "k_ct", "k_star", "k_member",
                        "ks", "use_pit", "ranks", "rows", "note", "seconds"}
    assert out["dataset"] == PREFIX + "sim.motifs.A.tinyA1.timing0" and out["cell"] == A1.label
    assert (out["kappas"], out["Ks"], out["J"]) == ([10.0, 2.5], [150, 38], 40)
    assert out["ks"] == sorted({out["k_star"], out["k_member"]}) and out["k_member"] == min(2 * out["k_star"], 50)
    assert out["ranks"] == ("pit" if out["use_pit"] else "exact")
    assert not {"theta", "theta_cal", "label", "decision", "p_value", "estimate"} & (
        set(out) | {k for row in out["rows"] for k in row})

    parts = design.parts(A1, "timing", 0)                       # the parameter parts of the cell, as a replicate
    params = replicate._parameters(A1, parts, inp_a)
    assert params is replicate._parameters(A1, design.parts(A1, "rep", 2), inp_a)
    fresh = generator.parameters(A1, parts, inp_a)
    np.testing.assert_array_equal(params.arcs, fresh.arcs)
    np.testing.assert_array_equal(params.loadings, fresh.loadings)
    data = generator.dataset(A1, fresh, parts, inp_a, counts=False)
    streams = Streams(out["dataset"])
    lat = pipeline.latent(data.X)
    assert pipeline.k_values(lat, data.type_counts).k_star == out["k_star"]
    ref = n4.pit_pilot({k: n4.fit(None, k, lat=lat) for k in out["ks"]}, streams, 15,
                       graph.tie_keys(streams.tie_key(), 15, 115), [150, 38])
    assert ref.use_pit == out["use_pit"] and len(out["rows"]) == len(ref.rows) == 4
    for mine, theirs in zip(out["rows"], ref.rows):
        assert mine["kappa"] == {150: 10.0, 38: 2.5}[theirs["K"]]
        assert {k: mine[k] for k in theirs} == pytest.approx(theirs, nan_ok=True)

    single = replicate.pilot(M0, inp)                           # no member k outside A1 and A2
    assert single["k_member"] is None and single["ks"] == [single["k_star"]] and len(single["rows"]) == 1
    assert replicate.has_pilot(PSI) and not replicate.has_pilot(CLO)
    with pytest.raises(ValueError):
        replicate.pilot(CLO, inp)


def test_records_and_a_store_round_trip(m0, a1, inp, tmp_path):
    for cell, rows in ((M0, m0[0] + m0[1]), (A1, a1)):
        table = store.records(rows)
        assert list(table.columns[:9]) == list(store.CORE) and len(table) == len(rows)
        assert table["status"].map(bool).all() and set(table["decision"].dropna().unique()) <= {0, 1}
        st = store.Store(tmp_path, cell.label)
        st.write(sorted({x["replicate"] for x in rows}), rows)
        back = st.read()
        assert len(back) == len(rows) and st.done() == {x["replicate"] for x in rows}
        test = back[(back["method"] == "graph_null") & (back["unit"] == "s1.kap100.n3b.tri.b199")].iloc[0]
        mine = pick([x for x in rows if x["replicate"] == test["replicate"]], "graph_null", test["unit"])
        assert (test["p_value"], test["decision"], test["null"], test["B"]) == (
            mine["p_value"], mine["decision"], "n3b", 199)
    labelled = back[back["method"] == "label"]
    assert set(labelled["label"]) <= set(labels.LABELS) | {labels.NOT_FINITE}
    assert labelled["decision"].isna().sum() == (labelled["status"] == "not finite").sum()

    run = store.Store(tmp_path / "run", PSI.label)              # the run loop with analyse as its function
    assert store.run(run, 2, lambda r: replicate.analyse(PSI, r, inp, "pit")) == 2
    assert run.done() == {0, 1} and (run.timing()["wall_seconds"] > 0).all()
    assert set(run.read(columns=["method"])["method"]) == {"dataset", "observed", "provenance", "graph_null", "n4",
                                                           "timing"}
