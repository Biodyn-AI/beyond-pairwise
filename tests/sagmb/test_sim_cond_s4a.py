"""Tests of scenario S4a of the C1 simulation, 200 edges that share genes (``sagmb.sim.cond.s4a``), on small graphs
and on the small design values of ``test_sim_cond_calibrate``:

* the graph: the stated degrees, no repeated link, its stream; the non-null edges of cell B and the five classes
  of its edges;
* the latent noise of a target: variance 1 and correlation with a TF equal to the coefficient (closed form on
  orthonormal vectors, and a large sample);
* a dataset against a loop over its units written from the key text, with the redraw rule of the coefficients;
  in one drawn dataset, the coefficients of an edge that shares its target with a 0.15 edge are smaller in state
  1 than in the other states (the reason for the sibling classes);
* all edges of a unit at once against one-edge analyses, on the 200 edges of the full graph; the stage 2 of all
  edges against one-edge fits, and the screen and the point-null family against ``multiplicity`` called by hand;
* the truth units against a unit rebuilt from the three streams and against the contrast of a large dataset, the
  true contrast of a sibling edge against a computation written from the key text on its own random numbers, the
  doubling rule, the bisection, the reachability rule on stated values, and what ``prepare`` stores and reads back
  (rows without the sibling truths are computed again);
* the rows of the table on scripted records (the truth flags of the three families per class, the kind of the
  TREAT rows), and one toy run through the store.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_cond_s4a.py``
"""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sagmb import common
from sagmb.cond import multiplicity as M
from sagmb.cond import stats as S
from sagmb.cond import unit as U
from sagmb.sim import intervals, store, summary
from sagmb.sim.cond import calibrate as C
from sagmb.sim.cond import design as D
from sagmb.sim.cond import generator as G
from sagmb.sim.cond import replicate as R
from sagmb.sim.cond import s4a
from test_sim_cond_calibrate import table

A, B = D.cell("s4a", "A"), D.cell("s4a", "B")
ATANH0 = math.atanh(0.3)
TINY = C.Sizes(truth_donors=4, truth_donors_max=8, truth_cells=300, truth_se=0.002)


@pytest.fixture(scope="module")
def cal() -> C.Calibration:
    return table()


@pytest.fixture(scope="module")
def small() -> s4a.Graph:
    """4 TFs and 10 targets: 20 edges, each TF with 5 targets."""
    return s4a.draw_graph(4, 10, "test.sim_cond_s4a.graph")


def small_params(cal, graph, centre=None, J=6, nbar=60.0) -> s4a.Params:
    p = replace(s4a.cell_params(A, cal, graph), J=J, nbar=nbar)
    return p if centre is None else replace(p, centre=centre)


# ----------------------------------------------------------------------------- graph and non-null edges
def test_graph_has_the_stated_degrees_and_no_repeated_link(monkeypatch, small):
    seen = []
    rng = common.rng
    monkeypatch.setattr(s4a.common, "rng", lambda label: seen.append(label) or rng(label))
    g = s4a.draw_graph()
    assert seen == ["sim.cond.s4a.graph"] and np.array_equal(g.tf, s4a.draw_graph().tf)
    assert (g.n_tf, g.n_target, g.n_genes, g.n_edges) == (20, 100, 120, 200) and g.tf.shape == (100, 2)
    assert (g.tf[:, 0] < g.tf[:, 1]).all()                              # two distinct TFs per target
    assert np.bincount(g.tf.ravel(), minlength=20).tolist() == [10] * 20            # ten targets per TF
    e = g.edges
    assert e.shape == (200, 2) and len({tuple(x) for x in e.tolist()}) == 200       # no repeated link
    assert e[:, 0].max() < 20 and np.array_equal(e[:, 1], 20 + np.repeat(np.arange(100), 2))
    assert np.array_equal(e[:, 0].reshape(100, 2), g.tf)                # edge 2 t + i: target t and its i-th TF
    assert np.bincount(small.tf.ravel()).tolist() == [5] * 4 and small.n_edges == 20 and small.n_genes == 14
    assert not np.array_equal(s4a.draw_graph(4, 10, "test.sim_cond_s4a.other").tf, small.tf)
    with pytest.raises(ValueError, match="same number"):
        s4a.draw_graph(3, 4)


def test_non_null_edges_of_cell_b_are_placed_as_the_key_says(monkeypatch, cal):
    g = s4a.draw_graph()
    seen = []
    rng = common.rng
    monkeypatch.setattr(s4a.common, "rng", lambda label: seen.append(label) or rng(label))
    effect = s4a.draw_effects(g)
    assert seen == ["sim.cond.s4a.truth"] and np.array_equal(effect, s4a.draw_effects(g))
    assert {x: int((effect == x).sum()) for x in (0.15, 0.05, 0.0)} == {0.15: 20, 0.05: 40, 0.0: 140}
    assert (effect.reshape(100, 2) != 0).sum(axis=1).max() == 1         # no target holds two non-null edges
    assert [s4a.class_token(x) for x in (0.0, 0.05, 0.15)] == ["null", "delta_1=0.05", "delta_1=0.15"]
    # the other edge of a target with a non-null edge is a class of its own; the two edges of target t are 2 t, 2 t + 1
    assert [s4a.class_token(0.0, x) for x in (0.0, 0.05, 0.15)] == ["null", "sibling_of_delta_1=0.05",
                                                                    "sibling_of_delta_1=0.15"]
    assert s4a.class_token(0.15, 0.0) == "delta_1=0.15"
    assert s4a.partner_effects([0.15, 0.0, 0.0, 0.05, 0.0, 0.0]).tolist() == [0.0, 0.15, 0.05, 0.0, 0.0, 0.0]
    partner = s4a.partner_effects(effect)
    assert np.array_equal(partner.reshape(100, 2), effect.reshape(100, 2)[:, ::-1]) and not (effect * partner).any()
    classes = pd.Series([s4a.class_token(x, y) for x, y in zip(effect, partner)]).value_counts().to_dict()
    assert classes == {"null": 80, "sibling_of_delta_1=0.05": 40, "delta_1=0.05": 40, "sibling_of_delta_1=0.15": 20,
                       "delta_1=0.15": 20}
    assert s4a.class_order(effect) == ["null", "sibling_of_delta_1=0.05", "sibling_of_delta_1=0.15", "delta_1=0.05",
                                       "delta_1=0.15"]
    assert s4a.class_order(np.zeros(200)) == ["null"]
    # the effect is in state 1 only, on the state-1 coefficient of the edge; cell A has none
    p = s4a.cell_params(B, cal, g, "median", effect, {0.15: 0.9, 0.05: 0.5})
    assert np.allclose(p.centre[0, effect == 0.15], math.atanh(0.9)) and np.allclose(p.centre[0, effect == 0.05],
                                                                                    math.atanh(0.5))
    assert np.allclose(p.centre[0, effect == 0], ATANH0) and np.allclose(p.centre[1:], ATANH0)
    a = s4a.cell_params(A, cal, g)
    assert np.allclose(a.centre, ATANH0) and (a.J, a.nbar, a.pair, a.tau_lat) == (16, 200.0, "median", 0.3)
    assert np.allclose(a.m[:20], cal["m.median.TF"]) and np.allclose(a.m[20:], cal["m.median.target"])
    assert np.allclose(a.sigma[:20], cal["sigma.TF"]) and np.allclose(a.sigma[20:], cal["sigma.target"])
    high = s4a.cell_params(B, cal, g, "high", effect, {0.15: 0.7, 0.05: 0.4})
    assert np.allclose(high.m[:20], cal["m.high.TF"]) and np.allclose(high.sigma, a.sigma)     # every gene; sigma kept
    with pytest.raises(ValueError, match="more non-null"):
        s4a.draw_effects(s4a.draw_graph(4, 10, "test.sim_cond_s4a.graph"), ((0.15, 6), (0.05, 6)))


# ----------------------------------------------------------------------------- the law of a unit
def test_latent_noise_of_a_target_has_variance_one_and_the_stated_correlations():
    rng = common.rng("test.sim_cond_s4a.noise")
    n = 64
    q = np.linalg.qr(np.column_stack([np.ones(n), rng.standard_normal((n, 4))]))[0][:, 1:] * math.sqrt(n - 1)
    e1, e2, other, res = q.T                           # orthogonal vectors with mean 0 and variance 1
    tf = np.array([[0, 1], [1, 2], [0, 2]])
    beta = np.array([[0.3, 0.3], [0.9, 0.2], [-0.5, 0.7]])
    out = s4a.target_noise(np.array([e1, e2, other]), np.array([res, res, res]), beta[:, :1], beta[:, 1:], tf)
    for t in range(3):
        assert out[t].var(ddof=1) == pytest.approx(1.0, abs=1e-12)
        got = [np.corrcoef(out[t], x)[0, 1] for x in (e1, e2, other)]
        want = [0.0, 0.0, 0.0]
        want[tf[t, 0]], want[tf[t, 1]] = beta[t]
        assert got == pytest.approx(want, abs=1e-12)                    # the coefficient is the correlation
        assert np.corrcoef(out[t], res)[0, 1] == pytest.approx(math.sqrt(1 - (beta[t] ** 2).sum()), abs=1e-12)
    # coefficients per cell (as in a dataset) and a large sample of independent normals
    big = rng.standard_normal((3, 200_000))
    per_cell = s4a.target_noise(big[:2], big[2:], np.full((1, 200_000), 0.6), np.full((1, 200_000), -0.4),
                                np.array([[0, 1]]))[0]
    assert np.array_equal(per_cell, s4a.target_noise(big[:2], big[2:], 0.6, -0.4, np.array([[0, 1]]))[0])
    assert per_cell.var() == pytest.approx(1.0, abs=0.01)
    assert [np.corrcoef(per_cell, big[i])[0, 1] for i in (0, 1)] == pytest.approx([0.6, -0.4], abs=0.01)
    # two targets that share a TF are correlated through it: beta beta'
    two = s4a.target_noise(big[:2], rng.standard_normal((2, 200_000)), np.array([[0.6], [0.5]]),
                           np.array([[0.2], [0.3]]), np.array([[0, 1], [0, 1]]))
    assert np.corrcoef(two)[0, 1] == pytest.approx(0.6 * 0.5 + 0.2 * 0.3, abs=0.01)


def test_dataset_against_a_loop_over_its_units_written_from_the_key_text(cal, small, monkeypatch):
    g, r = small, 5
    centre = np.full((4, 20), ATANH0)
    centre[0, [1, 6]] = math.atanh(0.93)                # two edges near the bound in state 1: redraws
    p = small_params(cal, g, centre)
    seen = []
    plain = common.rng
    monkeypatch.setattr(s4a.common, "rng", lambda label: seen.append(label) or plain(label))
    ds = s4a.draw(A, r, p, g)
    assert seen == ["sim.cond.s4a.A.rep0005"] and ds.K == 4
    assert ds.info["redraws"] == 0 and ds.info["absent"] == 0 and ds.info["pool"] == 9
    rng = plain(A.label(r))
    pool, scale = 9, p.tau_lat / math.sqrt(2.0)
    members = [set(rng.permutation(pool)[:6].tolist()) for _ in range(4)]
    alpha, eta = 0.3 * rng.standard_normal((pool, 14)), rng.standard_normal(pool)
    b, u = rng.standard_normal((pool, 10, 2)), rng.standard_normal((pool, 4, 10, 2))
    size = G.unit_cells(60.0, rng.standard_normal((pool, 4)))
    units = [(j, k) for j in range(pool) for k in range(4) if j in members[k]]
    assert [(x.donor, x.state) for x in ds.units] == units and len(units) == 24
    beta = {(j, k, t): np.tanh(centre[k, 2 * t: 2 * t + 2] + scale * (b[j, t] + u[j, k, t]))
            for j, k in units for t in range(10)}
    redraws = 0
    while True:                                         # a donor-state above the bound: its two u again
        over = [key for key in beta if (beta[key] ** 2).sum() >= 0.95]
        if not over:
            break
        redraws += len(over)
        for (j, k, t), new in zip(over, rng.standard_normal((len(over), 2))):
            beta[j, k, t] = np.tanh(centre[k, 2 * t: 2 * t + 2] + scale * (b[j, t] + new))
    assert redraws == ds.info["beta_redraws"] > 0
    want = np.array([[beta[j, k, t] for t in range(10)] for j, k in units]).reshape(24, 20)
    assert np.array_equal(ds.info["beta"], want)
    assert ((ds.info["beta"].reshape(24, 10, 2) ** 2).sum(axis=2) < 0.95).all()
    total = int(sum(size[j, k] for j, k in units))
    noise, eps = rng.standard_normal(total), rng.standard_normal((14, total))
    rate, logs, at = np.empty((14, total)), np.empty(total), 0
    for j, k in units:
        sl = slice(at, at + size[j, k])
        at += size[j, k]
        logs[sl] = math.log(p.S) + p.sd_eta * eta[j] + p.sd_lib * noise[sl]
        for a in range(4):                              # a TF: its own noise
            rate[a, sl] = np.exp(logs[sl] + (p.m[a] + alpha[j, a]) + p.sigma[a] * eps[a, sl])
        for t in range(10):                             # a target: the noise of its two TFs and its residual
            b1, b2 = beta[j, k, t]
            e = b1 * eps[g.tf[t, 0], sl] + b2 * eps[g.tf[t, 1], sl] + np.sqrt(1.0 - b1 ** 2 - b2 ** 2) * eps[4 + t, sl]
            rate[4 + t, sl] = np.exp(logs[sl] + (p.m[4 + t] + alpha[j, 4 + t]) + p.sigma[4 + t] * e)
    y = rng.poisson(rate)
    lib = y.sum(axis=0) + rng.poisson(np.exp(logs))
    at = 0
    for unit, (j, k) in zip(ds.units, units):
        sl = slice(at, at + size[j, k])
        at += size[j, k]
        assert np.array_equal(unit.block.counts, y[:, sl]) and np.array_equal(unit.block.lib, lib[sl])
        assert 50 <= unit.block.n_cells <= 500 and S.detected(unit.block).all()        # every gene passes
    # edges that share a gene share its counts: one row per gene, read by every edge of the gene
    e = g.edges
    assert ds.units[0].block.counts.shape[0] == g.n_genes == 14 and len(e) == 20
    assert np.bincount(e[:, 0]).tolist() == [5] * 4 and np.bincount(e[:, 1])[4:].tolist() == [2] * 10
    again = s4a.draw(A, r, p, g)
    assert all(np.array_equal(x.block.counts, y_.block.counts) for x, y_ in zip(ds.units, again.units))
    assert [x.block.n_cells for x in s4a.draw(A, r + 1, p, g).units] != [x.block.n_cells for x in ds.units]


def test_a_unit_that_fails_detection_or_never_passes_the_bound(cal, small):
    low = small_params(cal, small)
    low = replace(low, m=low.m - 2.5)                   # detection about 0.1: units fail the rule for some gene
    ds = s4a.draw(A, 0, low, small)
    assert ds.info["redraws"] > 0 and all(S.detected(u.block).all() for u in ds.units)
    assert len(ds.units) + ds.info["absent"] == 24 and len(ds.info["absent_units"]) == ds.info["absent"]
    centre = np.full((4, 20), ATANH0)
    centre[0, :2] = math.atanh(0.999)                   # target 0 in state 1 cannot come below the bound
    gone = s4a.draw(A, 0, small_params(cal, small, centre), small)
    assert gone.info["absent"] == 6 and {k for _, k in gone.info["absent_units"]} == {0}
    assert [u.state for u in gone.units].count(0) == 0          # 1,000 redraws of each, and a few of null edges
    assert 6 * G.MAX_REDRAWS <= gone.info["beta_redraws"] < 6 * G.MAX_REDRAWS + 50
    assert gone.info["beta"].shape == (18, 20)


def test_redraw_rule_lowers_the_coefficients_of_the_sibling_of_a_strong_edge(cal):
    # One drawn dataset of cell B with 48 donors per state.  The bound beta_1^2 + beta_2^2 < 0.95 is a rule on the
    # two edges of a target together: next to a state-1 coefficient near 0.9 only a small coefficient of the other
    # edge passes.  So that edge, whose centre is atanh(0.3) in every state, has smaller accepted coefficients in
    # state 1 than in the states 2 to 4, and its law is not the same in every state.
    g = s4a.draw_graph()
    effect = s4a.draw_effects(g)
    ctx = s4a.Context(g, effect, {}, {}, {}, {}, (), [], {})
    classes = np.array(ctx.classes(B))
    p = replace(s4a.cell_params(B, cal, g, "median", effect, {0.15: 0.9, 0.05: 0.5}), J=48, nbar=60.0)
    ds = s4a.draw(B, 0, p, g)
    state = np.array([u.state for u in ds.units])
    beta = ds.info["beta"]
    assert beta.shape == (len(ds.units), 200) and ds.info["beta_redraws"] > 1000

    def means(name):
        one, rest = beta[state == 0][:, classes == name], beta[state != 0][:, classes == name]
        return one.mean(), rest.mean(), math.sqrt(one.var() / one.size + rest.var() / rest.size)

    one, rest, se = means("sibling_of_delta_1=0.15")
    assert one - rest < -0.05 and one - rest < -6 * se          # about 0.18 against 0.27
    for name in ("null", "sibling_of_delta_1=0.05"):            # no such shift where no pair is near the bound
        one, rest, se = means(name)
        assert abs(one - rest) < 0.02 and abs(one - rest) < 3 * se
    one, rest, _ = means("delta_1=0.15")
    assert one > 0.85 and abs(rest - 0.28) < 0.02
    # the edges that the redraw rule touches are no edges of the class 'null': their truth is not 0 by construction
    zero = ctx.zero(B)
    assert zero.sum() == 80 and (classes[zero] == "null").all() and ctx.zero(A).all()
    assert not zero[np.char.startswith(classes.astype(str), "sibling_of")].any()


# ----------------------------------------------------------------------------- analysis
def test_all_200_edges_at_once_equal_200_one_edge_analyses_on_the_same_unit(cal):
    g = s4a.draw_graph()
    ds = s4a.draw(A, 0, replace(s4a.cell_params(A, cal, g), J=3, nbar=150.0), g)
    units = R.Units(A, 0, ds)
    assert units.ok.all() and len(units) == 12
    values = s4a.unit_values(units, g.edges)
    i = 4
    block, groups = units.units[i].block, units.groups[i]
    assert block.counts.shape[0] == 120
    bz = U.block_z(block, g.edges, ("O",), groups)["O"]
    one = np.array([U.pair_z(block.counts[a], block.counts[b], block.lib, groups, do_d=False, do_l=False)[0]
                    for a, b in g.edges])
    np.testing.assert_allclose(bz.z, one[:, U.Z], rtol=0, atol=1e-10)
    np.testing.assert_allclose(bz.v, one[:, U.V], rtol=1e-10, atol=1e-12)
    assert np.array_equal(bz.eligible, one[:, U.ELIGIBLE] > 0) and bz.eligible.all()
    assert np.array_equal(values["z"][i], bz.z) and np.array_equal(values["v"][i], bz.v)
    assert values["eligible"].all() and values["z"].shape == (12, 200)
    # an edge of a gene that is not detected in a unit does not enter that unit
    counts = block.counts.copy()
    counts[25] = 0.0
    ds2 = G.Dataset([G.Unit(0, 0, S.Block(counts=counts, lib=block.lib))], 4, {})
    v2 = s4a.unit_values(R.Units(A, 0, ds2), g.edges)
    assert (~v2["eligible"][0]).tolist() == (g.edges[:, 1] == 25).tolist()


def unit_rows(z, v, eligible) -> np.ndarray:
    """One edge's unit values as the rows of ``unit.pair_z``."""
    out = np.zeros((len(z), 6))
    out[:, U.Z], out[:, U.V], out[:, U.V_RAW], out[:, U.ELIGIBLE] = z, v, v, eligible
    return out


def scripted_values(label: str):
    """Unit values of 12 edges in 8 donors x 4 states, with the cases of the stage-2 rules."""
    rng = common.rng(label)
    donor, state = np.repeat(np.arange(8), 4), np.tile(np.arange(4), 8)
    z, v = 0.08 * rng.standard_normal((32, 12)), rng.uniform(0.004, 0.02, (32, 12))
    z[state == 0, 0] += 0.6                             # edge 0: a large contrast of state 1
    z[state == 0, 1] += 0.5                             # edge 1: two large contrasts
    z[state == 2, 1] -= 0.5
    eligible = np.ones((32, 12), dtype=bool)
    eligible[(state == 3) & (donor > 0), 2] = False     # edge 2: state 4 with one donor: three states in the fit
    eligible[state >= 2, 3] = False                     # edge 3: two states, one test
    z[state == 0, 3] += 0.7
    eligible[state >= 1, 4] = False                     # edge 4: one state: no fit
    eligible[:, 5] = False                              # edge 5: no value
    z[(state == 1) & (donor > 4), 6] = np.nan           # edge 6: units without a statistic
    return donor, state, z, v, eligible


def test_stage2_of_all_edges_against_one_edge_fits_and_the_families_by_hand():
    donor, state, z, v, eligible = scripted_values("test.sim_cond_s4a.stage2")
    fitted = s4a.stage2_edges(z, v, eligible, donor, state)
    assert fitted.edges.tolist() == [0, 1, 2, 3, 6, 7, 8, 9, 10, 11]
    assert fitted.donors[:, 2].tolist() == [8, 8, 8, 1] and fitted.donors[:, 6].tolist() == [8, 5, 8, 8]
    classes = ["null"] * 12
    rows, family = s4a.edge_records(fitted, 12, classes)
    assert len(rows) == 12 * 5 and [x["unit"] for x in rows[:5]] == [
        "edge 000 state 1", "edge 000 state 2", "edge 000 state 3", "edge 000 state 4", "edge 000 omnibus"]
    by = {(x["edge"], x.get("state", 0)): x for x in rows}
    p_family, ptr, p_point, members = [], [0], [], []
    for e in range(12):
        sc = R.stage2_scale(unit_rows(z[:, e], v[:, e], eligible[:, e]), donor, state, 4, "O")
        tests = []
        for k in range(4):
            want, got = R.contrast_record(sc.fit, k), by[e, k + 1]
            assert got["status"] == want["status"] and got["kind"] == "contrast" and got["edge_class"] == "null"
            for name in ("estimate", "se", "df", "p_value", "lo", "hi", "p_treat", "mu"):
                assert (name in got) == (name in want)
                if name in want:
                    assert got[name] == pytest.approx(want[name], rel=1e-10, abs=1e-12)
            assert got.get("decision") == want.get("decision") and got.get("testable") == want.get("testable")
            if want["status"] == store.DECIDED:
                tests.append((k, want["p_treat"]))
        if sc.fit is not None and len(sc.fit.states) == 2:
            tests = tests[:1]                           # two states: one test
        p_family += [p for _, p in tests]
        ptr.append(len(p_family))
        want, got = R.omnibus_record(sc.fit), by[e, 0]
        assert got["status"] == want["status"] and got.get("decision") == want.get("decision")
        if "p_value" in want:
            assert (got["p_value"], got["df"]) == pytest.approx((want["p_value"], want["df"]), rel=1e-10)
        if want["status"] == store.DECIDED and tests:
            p_point.append(want["p_value"])
            members.append(e)
    # the two-stage screen and the point-null family, called by hand on the one-edge results
    screen = M.screen(np.array(p_family), np.array(ptr))
    assert family == {"n_fitted": 10, "n_failed_edges": 0, "status": store.DECIDED, "n_family": 10,
                      "n_selected": screen.n_selected, "level2": screen.level2, "n_calls": int(screen.calls.sum()),
                      "n_point_family": len(members), "n_point_calls": int(M.point_null(np.array(p_point)).sum())}
    assert screen.n_selected >= 3 and screen.calls.sum() >= 4       # edges 0, 1 and 3 are called
    at = 0
    for e in range(12):
        n_tests = ptr[e + 1] - ptr[e]
        testable = [k for k in range(1, 5) if by[e, k]["status"] == store.DECIDED]
        calls = [by[e, k].get("call") for k in testable]
        if n_tests == 1 and len(testable) == 2:         # one test, and its call on both contrasts
            assert calls == [int(screen.calls[at])] * 2
        else:
            assert calls == screen.calls[at:at + n_tests].astype(int).tolist()
        assert all("call" not in by[e, k] for k in range(1, 5) if k not in testable)
        at += n_tests
        if n_tests:
            assert by[e, 0]["selected"] == int(screen.selected[e])
            assert by[e, 0]["p_edge"] == pytest.approx(screen.p_edge[e], rel=1e-9)
        else:
            assert "selected" not in by[e, 0] and "p_edge" not in by[e, 0]
    point = dict(zip(members, M.point_null(np.array(p_point)).astype(int).tolist()))
    assert {e: by[e, 0]["call"] for e in range(12) if "call" in by[e, 0]} == point
    assert by[0, 1]["call"] == 1 and by[3, 1]["call"] == by[3, 2]["call"] == 1 and by[4, 0]["status"] == "untestable"


def test_a_failed_edge_fails_the_families_of_the_replicate():
    donor, state, z, v, eligible = scripted_values("test.sim_cond_s4a.failed")
    z[:, 9] = 0.1 * state                               # identical values in every state: a standard error of zero
    rows, family = s4a.edge_records(s4a.stage2_edges(z, v, eligible, donor, state), 12, ["null"] * 12)
    assert family == {"n_fitted": 10, "n_failed_edges": 1, "status": "failed analysis of 1 edges"}
    assert [x["status"] for x in rows if x["edge"] == 9][:4] == [R.NO_STATISTIC] * 4
    assert not any("call" in x or "selected" in x for x in rows)
    assert sum(x["status"] == store.DECIDED for x in rows if x["kind"] == "contrast") > 20   # the tests stay


# ----------------------------------------------------------------------------- truths
def test_truth_unit_against_a_unit_rebuilt_from_its_three_streams(cal, small):
    g = small
    units = s4a.truth_units(cal, g, "median", TINY, "test.sim_cond_s4a.truth")
    beta = 0.8
    z = units.z([0.3, beta], 3)
    beside = units.z([0.3, beta], 3, sibling=True)
    assert set(z) == {0.3, beta} and z[beta].shape == (3,) and np.isfinite(z[beta]).all()
    assert set(beside) == {0.3, beta} and np.isfinite(beside[beta]).all() and not np.array_equal(beside[beta], z[beta])
    main, lib_rng = common.rng("test.sim_cond_s4a.truth"), common.rng("test.sim_cond_s4a.truth.library")
    split_rng = common.rng("test.sim_cond_s4a.truth.sibling")
    n, scale = 300, 0.3 / math.sqrt(2.0)
    a1, a2 = g.tf[0]
    for d in range(2):
        alpha3, eta = 0.3 * main.standard_normal(3), main.standard_normal()
        b, u = main.standard_normal(2), main.standard_normal((1001, 2))
        noise, eps3, unif = main.standard_normal(n), main.standard_normal((3, n)), main.random((3, n))
        alpha = 0.3 * lib_rng.standard_normal(14)
        bo, uo = lib_rng.standard_normal((10, 2)), lib_rng.standard_normal((10, 2))
        other = np.tanh(ATANH0 + scale * (bo + uo))
        assert ((other ** 2).sum(axis=1) < 0.95).all()      # no redraw among the other targets of these donors
        eps = lib_rng.standard_normal((14, n))
        eps[a1], eps[a2], alpha[a1], alpha[a2] = eps3[0], eps3[1], alpha3[0], alpha3[1]
        logs = math.log(units.S) + units.sd_eta * eta + units.sd_lib * noise
        rest_mean = np.ones(n)                              # Z and every gene but the two of the edge
        for gene in range(14):
            if gene in (a1, 4):
                continue
            e = eps[gene]
            if gene > 4:
                t = gene - 4
                e = (other[t, 0] * eps[g.tf[t, 0]] + other[t, 1] * eps[g.tf[t, 1]]
                     + math.sqrt(1 - (other[t] ** 2).sum()) * eps[gene])
            rest_mean += np.exp(units.m[gene] + alpha[gene] + units.sigma[gene] * e)
        ya = stats.poisson.ppf(unif[0], np.exp(logs + units.m[a1] + alpha3[0] + units.sigma[a1] * eps3[0]))
        rest = stats.poisson.ppf(unif[2], np.exp(logs) * rest_mean)
        # the count of the second TF is part of the rest: a binomial share of it, its mean over the summed mean
        share = np.exp(units.m[a2] + alpha3[1] + units.sigma[a2] * eps3[1]) / rest_mean
        second = split_rng.binomial(rest.astype(np.int64), share).astype(float)
        assert (second <= rest).all() and 0.5 < second.sum() / (np.exp(logs) * rest_mean * share).sum() < 2.0
        for x in (0.3, beta):
            b1 = np.tanh(math.atanh(x) + scale * (b[0] + u[:, 0]))
            b2 = np.tanh(ATANH0 + scale * (b[1] + u[:, 1]))
            c = int(np.argmax(b1 ** 2 + b2 ** 2 < 0.95))    # the first pair of u under the bound
            e_b = b1[c] * eps3[0] + b2[c] * eps3[1] + math.sqrt(1 - b1[c] ** 2 - b2[c] ** 2) * eps3[2]
            yb = stats.poisson.ppf(unif[1], np.exp(logs + units.m[4] + alpha3[2] + units.sigma[4] * e_b))
            block = S.Block(counts=np.array([ya, yb, second]), lib=ya + yb + rest)
            want = S.fisher_z(S.block_r(block, [[0, 1], [2, 1]], "O")[0], "O")
            assert z[x][d] == pytest.approx(want[0], abs=1e-10)
            assert beside[x][d] == pytest.approx(want[1], abs=1e-10)        # the sibling: second TF, same target
    # common random numbers: more donors keep the first; a second object gives the same; a larger beta a larger z
    more = units.z([beta], 5)[beta]
    assert np.array_equal(more[:3], z[beta])
    fresh = s4a.truth_units(cal, g, "median", TINY, "test.sim_cond_s4a.truth")
    assert np.array_equal(fresh.z([beta], 5)[beta], more) and np.array_equal(fresh.z([0.3], 5)[0.3][:3], z[0.3])
    assert np.array_equal(fresh.z([beta], 5, sibling=True)[beta][:3], beside[beta])
    assert (more - fresh.z([0.3], 5)[0.3]).mean() > 0.05 and units.redrawn(0.3, 5) == 0.0
    assert s4a.truth_units(cal, g, "high", TINY).label == "sim.cond.truth.s4a.B"


def test_redraw_rule_of_the_truth_units(cal, small):
    units = s4a.truth_units(cal, small, "median", TINY, "test.sim_cond_s4a.redraw")
    rng = common.rng("test.sim_cond_s4a.redraw.cells")
    d = {"b": np.zeros(2), "u": np.array([[9.0, 0.0], [0.0, 9.0], [-1.0, 0.5], [0.0, 0.0]]), "alpha": np.zeros(3),
         "logs": np.full(300, math.log(3000.0)), "eps": rng.standard_normal((3, 300)), "uniform": rng.random((3, 300))}
    ya, rest = np.arange(300.0) % 3, np.full(300, 3000.0, dtype=np.float32)
    second = (np.arange(300.0) // 2) % 3
    third, beside, again = units._unit(d, ya, second, rest, 0.5)       # the first two pairs are above the bound
    assert again and math.isfinite(third) and math.isfinite(beside)    # the third is taken
    alone, alone_beside, first = units._unit(d | {"u": d["u"][2:]}, ya, second, rest, 0.5)
    assert (alone, alone_beside) == (third, beside) and not first
    # the sibling has the coefficient of the accepted pair: with the fourth pair its z is another one
    assert units._unit(d | {"u": d["u"][3:]}, ya, second, rest, 0.5)[1] != beside
    none, no_beside, again = units._unit(d | {"u": d["u"][:2]}, ya, second, rest, 0.5)
    assert math.isnan(none) and math.isnan(no_beside) and again        # no pair under the bound: no unit
    assert 0.3 < units.redrawn(s4a.BETA_MAX, 40) < 0.7  # at the largest beta about half of the donors are redrawn
    assert units.redrawn(0.3, 40) == 0.0


def test_data_units_and_truth_units_follow_the_same_law(cal, small):
    # on test streams: the state-1 contrast of z in one large dataset against delta_1 of the truth units
    strong = [0, 5, 8, 13, 16]                          # one edge of five targets at beta = 0.8 in state 1
    centre = np.full((4, 20), ATANH0)
    centre[0, strong] = math.atanh(0.8)
    p = small_params(cal, small, centre, J=16, nbar=500.0)
    ds = s4a.draw(SimpleNamespace(label=lambda r: "test.sim_cond_s4a.law"), 0, p, small)
    state = np.array([u.state for u in ds.units])
    z = np.array([S.fisher_z(S.block_r(u.block, small.edges, "O")[0], "O") for u in ds.units])
    sizes = C.Sizes(truth_donors=48, truth_donors_max=48, truth_cells=3000)
    res = s4a.monte_carlo(s4a.truth_units(cal, small, "median", sizes, "test.sim_cond_s4a.law.truth"), 0.8, sizes)
    data = z[state == 0][:, strong].mean() - z[state != 0][:, strong].mean()
    assert res.delta > 0.1 and res.se < 0.01 and abs(data - res.delta) < 0.04       # about 0.14 against 0.15
    null = [e for e in range(20) if e not in strong]
    assert abs(z[state == 0][:, null].mean() - z[state != 0][:, null].mean()) < 0.03    # null edges: no contrast
    assert abs(z[state != 0].mean() - res.mu_null) < 0.04                           # and the same level


def from_the_key_text(cal, graph, beta, n_donors, n_cells, label, redraw=True):
    """delta_1 of an edge at the state-1 coefficient ``beta`` and of the other edge of its target, with their SEs,
    written from the key text on random numbers of its own: the two TFs and the target with the latent noise
    eps_b = beta_1 eps_1 + beta_2 eps_2 + sqrt(1 - beta_1^2 - beta_2^2) e_b, the rest of the library as one Poisson
    count of its expected mean, the two u of the target drawn again while beta_1^2 + beta_2^2 >= 0.95, and the
    state-1 law against the law of the other states on common random numbers."""
    rng = common.rng(label)
    m_tf, m_tg, s_tf, s_tg = (cal[x] for x in ("m.median.TF", "m.median.target", "sigma.TF", "sigma.target"))
    scale = cal.tau(0.05, 0.3, "median")["tau_lat"] / math.sqrt(2.0)
    other = ((graph.n_tf - 2) * math.exp(m_tf + (s_tf ** 2 + 0.09) / 2)
             + (graph.n_target - 1) * math.exp(m_tg + (s_tg ** 2 + 0.09) / 2))
    out = []
    for _ in range(n_donors):
        alpha, eta = 0.3 * rng.standard_normal(3), rng.standard_normal()
        b, u = rng.standard_normal(2), rng.standard_normal((1001, 2))
        logs = math.log(cal["S"]) + cal["sd_eta"] * eta + cal["sd_lib"] * rng.standard_normal(n_cells)
        eps, uni = rng.standard_normal((3, n_cells)), rng.random((4, n_cells))
        y1 = stats.poisson.ppf(uni[0], np.exp(logs + m_tf + alpha[0] + s_tf * eps[0]))
        y2 = stats.poisson.ppf(uni[1], np.exp(logs + m_tf + alpha[1] + s_tf * eps[1]))
        rest = stats.poisson.ppf(uni[2], np.exp(logs) * (1.0 + other))
        z = []
        for centre in (math.atanh(beta), ATANH0):       # state 1, and the states 2 to 4
            b1, b2 = np.tanh(centre + scale * (b[0] + u[:, 0])), np.tanh(ATANH0 + scale * (b[1] + u[:, 1]))
            under = b1 ** 2 + b2 ** 2 < 0.95
            c = int(np.argmax(under)) if redraw else 0
            if not under[c]:
                break                                   # no pair under the bound: the donor has no unit
            e_b = b1[c] * eps[0] + b2[c] * eps[1] + math.sqrt(1.0 - b1[c] ** 2 - b2[c] ** 2) * eps[2]
            yb = stats.poisson.ppf(uni[3], np.exp(logs + m_tg + alpha[2] + s_tg * e_b))
            block = S.Block(counts=np.array([y1, y2, yb]), lib=y1 + y2 + yb + rest)
            z.append(S.fisher_z(S.block_r(block, [[0, 2], [1, 2]], "O")[0], "O"))
        if len(z) == 2:
            out.append(z[0] - z[1])
    out = np.array(out)
    return out.mean(axis=0), out.std(axis=0, ddof=1) / math.sqrt(len(out))


def test_true_contrast_of_a_sibling_edge_against_a_computation_from_the_key_text(cal, small):
    # 240 truth donors of 1,500 cells at a state-1 coefficient of 0.9 (4 donors in 10 are redrawn): the module's
    # truth units against units written from the key text, on other random numbers and with another library
    # (within Monte Carlo error).  The sibling has a negative delta_1, which the redraw rule makes: without the
    # rule the same computation gives none.
    sizes = C.Sizes(truth_donors=240, truth_donors_max=240, truth_cells=1500)
    units = s4a.truth_units(cal, small, "median", sizes, "test.sim_cond_s4a.sibling")
    edge, sib = s4a.monte_carlo(units, 0.9, sizes), s4a.monte_carlo(units, 0.9, sizes, sibling=True)
    assert 0.3 < units.redrawn(0.9, 240) < 0.5 and (edge.n_donors, sib.n_donors) == (240, 240)
    mean, se = from_the_key_text(cal, small, 0.9, 240, 1500, "test.sim_cond_s4a.sibling.key_text")
    assert abs(edge.delta - mean[0]) < 3 * math.hypot(edge.se, se[0]) and edge.delta > 0.15
    assert abs(sib.delta - mean[1]) < 3 * math.hypot(sib.se, se[1])
    assert sib.delta < -4 * sib.se and mean[1] < -4 * se[1] and -0.04 < sib.delta < -0.015
    free, se_free = from_the_key_text(cal, small, 0.9, 240, 1500, "test.sim_cond_s4a.sibling.key_text", redraw=False)
    assert abs(free[1]) < 3 * se_free[1] and se_free[1] < 0.003
    # the mean z of the sibling in the other states is that of a null edge: the same law as the edge at 0.3
    assert abs(sib.mu_null - edge.mu_null) < 3 * math.hypot(sib.mu_null_se, edge.mu_null_se)
    # at a coefficient far from the bound nothing is redrawn and the sibling has no contrast
    far = s4a.monte_carlo(units, 0.5, sizes, sibling=True)
    assert units.redrawn(0.5, 240) < 0.05 and abs(far.delta) < 0.004


class Linear:
    """Truth units whose z is a known function of the coefficient: delta_1(beta) = slope (beta - 0.3) for the edge
    and a fifth of it, with the other sign, for its sibling."""

    def __init__(self, slope: float, sd: float = 0.0) -> None:
        self.slope, self.sd, self.asked = slope, sd, []

    def z(self, betas, n_donors, sibling=False):
        self.asked.append((tuple(betas), n_donors))
        wave = np.where(np.arange(n_donors) % 2 == 0, 1.0, -1.0)
        slope = -self.slope / 5 if sibling else self.slope
        return {float(x): 0.1 + slope * (x - 0.3) * (1.0 + self.sd * wave) for x in betas}

    def redrawn(self, beta, n_donors):
        return 0.25


def test_doubling_rule_and_bisection_on_a_known_function():
    sizes = C.Sizes(truth_donors=4, truth_donors_max=32, truth_se=0.002)
    exact = s4a.monte_carlo(Linear(0.25), 0.7, sizes)
    assert (exact.delta, exact.se, exact.n_donors, exact.flagged) == (pytest.approx(0.1), pytest.approx(0.0), 4, False)
    assert exact.mu_null == pytest.approx(0.1)
    # per-donor differences 0.1 (1 +- 0.2): SD about 0.02, so the SE falls below 0.002 at 128 donors only
    noisy = s4a.monte_carlo(Linear(0.25, 0.2), 0.7, sizes)
    assert (noisy.n_donors, noisy.flagged) == (32, True)
    assert noisy.se == pytest.approx(0.02 * math.sqrt(32 / 31) / math.sqrt(32))
    assert s4a.monte_carlo(Linear(0.25, 0.2), 0.7, replace(sizes, truth_donors_max=256)).n_donors == 128
    assert s4a.monte_carlo(Linear(0.25, 0.2), 0.7, sizes, n=6).n_donors == 6       # a trial of a bisection
    beside = s4a.monte_carlo(Linear(0.25), 0.7, sizes, sibling=True)               # the other edge of the target
    assert (beside.delta, beside.n_donors, beside.mu_null) == (pytest.approx(-0.02), 4, pytest.approx(0.1))
    # its own doubling rule: differences -0.02 (1 +- 0.2), SD about 0.004, below the bound at 8 donors
    assert s4a.monte_carlo(Linear(0.25, 0.2), 0.7, sizes, sibling=True).n_donors == 8
    # bisection on the state-1 beta: 0.25 (beta - 0.3) = 0.05 at beta = 0.5, within 0.002 of the target
    res, trials = s4a.bisect(Linear(0.25), 0.05, sizes)
    assert abs(res.delta - 0.05) <= 0.002 and abs(res.beta - 0.5) <= 0.002 / 0.25 and trials >= 2
    assert 0.3 < res.beta < s4a.BETA_MAX == pytest.approx(math.sqrt(0.95 - 0.09))
    top, _ = s4a.bisect(Linear(0.1), 0.15, sizes)       # a target above the largest effect runs at the largest beta
    assert top.beta == pytest.approx(s4a.BETA_MAX) and top.delta < 0.15
    units = Linear(0.25, 0.2)
    res, _ = s4a.bisect(units, 0.05, replace(sizes, truth_donors_max=16))
    assert res.n_donors == 16 and res.flagged and {n for _, n in units.asked} == {4, 8, 16}


class Named(str):
    """Truth units named by their detection pair, with a stated share of redrawn donors."""

    def redrawn(self, beta, n_donors):
        return 0.5


def stated(monkeypatch, top: dict) -> list:
    """``solve`` with stated largest effects per pair and stated bisections; returns the pairs it asks for."""
    asked = []
    monkeypatch.setattr(s4a, "truth_units", lambda cal, graph, pair, sizes: asked.append(pair) or Named(pair))
    def effect(units, beta, sizes, n=None, sibling=False):
        if sibling:                                     # the other edge of the target, at the donors it is given
            return s4a.Effect(beta, -0.1 * (beta - 0.3), 0.0005, sizes.truth_donors, False, 0.1, 0.001)
        return s4a.Effect(beta, top[str(units)], 0.001, 200, False, 0.1, 0.001)

    monkeypatch.setattr(s4a, "monte_carlo", effect)
    monkeypatch.setattr(s4a, "bisect", lambda units, target, sizes: (
        s4a.Effect(0.3 + 2 * target, target - 0.001, 0.0015, 400, False, 0.1 if units == "median" else 0.2, 0.001), 7))
    return asked


def values_of(rows) -> dict:
    assert len({x["quantity"] for x in rows}) == len(rows) and all(set(x) == set(C.COLUMNS) for x in rows)
    return {x["quantity"]: x["value"] for x in rows}


def test_reachability_rule_on_stated_values(cal, monkeypatch):
    g = s4a.draw_graph()
    asked = stated(monkeypatch, {"median": 0.16, "high": 0.25})
    v = values_of(s4a.solve(cal, g))
    assert asked == ["median"] and "reach.s4a.B.max.high" not in v      # both effect sizes below the median value
    assert (v["reach.s4a.B.max.median"], v["reach.s4a.B.high"], v["reach.s4a.B.unreachable"]) == (0.16, 0.0, 0.0)
    assert v["truth.s4a.B.delta_1=0.15.beta"] == 0.6 and v["truth.s4a.B.delta_1=0.05.delta"] == pytest.approx(0.049)
    assert (v["truth.s4a.B.n_donors"], v["truth.s4a.B.mu_null"], v["truth.s4a.B.unreachable"]) == (400.0, 0.1, 0.0)
    # the sibling of each effect size, on the units of the solved coefficient (0.6 and 0.4), from its donors on
    assert v["truth.s4a.B.sibling_of_delta_1=0.15.delta"] == pytest.approx(-0.03)
    assert v["truth.s4a.B.sibling_of_delta_1=0.05.delta"] == pytest.approx(-0.01)
    assert (v["truth.s4a.B.sibling_of_delta_1=0.15.se"], v["truth.s4a.B.sibling_of_delta_1=0.15.n_donors"]) == \
        (0.0005, 400.0)
    assert v["truth.s4a.B.flagged"] == 0.0 and len(v) == 33
    asked = stated(monkeypatch, {"median": 0.149, "high": 0.25})
    v = values_of(s4a.solve(cal, g))
    assert asked == ["median", "high"]                  # 0.15 is above the median value: the high pair
    assert (v["reach.s4a.B.delta_1=0.15.high"], v["reach.s4a.B.delta_1=0.05.high"]) == (1.0, 0.0)
    assert (v["reach.s4a.B.high"], v["reach.s4a.B.unreachable"], v["reach.s4a.B.max.high"]) == (1.0, 0.0, 0.25)
    assert v["truth.s4a.B.mu_null"] == 0.2              # both effect sizes are solved at the high pair
    stated(monkeypatch, {"median": 0.10, "high": 0.14})
    v = values_of(s4a.solve(cal, g))
    assert (v["reach.s4a.B.delta_1=0.15.unreachable"], v["reach.s4a.B.delta_1=0.05.unreachable"]) == (1.0, 0.0)
    assert v["reach.s4a.B.unreachable"] == v["truth.s4a.B.unreachable"] == 1.0
    assert not any(q.endswith(".beta") or "sibling" in q for q in v)    # no bisection for a cell that is not run


def test_prepare_solves_once_stores_its_rows_and_builds_the_context(cal, tmp_path, monkeypatch):
    stated(monkeypatch, {"median": 0.149, "high": 0.25})
    solve, calls = s4a.solve, []
    monkeypatch.setattr(s4a, "solve", lambda *a: calls.append(1) or solve(*a))
    root = tmp_path / "cond"
    ctx = s4a.prepare(cal, root)
    assert calls == [1] and (root / "work" / "sim_cond_s4a_truth.csv").is_file()
    assert sorted(p.name for p in (root / "work").iterdir()) == ["sim_cond_s4a_truth.csv"]
    again = s4a.prepare(cal, root)
    assert calls == [1] and values_of(again.rows) == values_of(ctx.rows) == ctx.values      # read back
    s4a.prepare(cal.add([C.row("sd_lib", 0.5, "changed")]), root)
    assert calls == [1, 1]                              # another calibration: solved again
    s4a.prepare(cal, root, sizes=TINY)
    assert calls == [1, 1, 1]                           # other sizes of the truth run too
    in_table = s4a.prepare(cal.add(ctx.rows), None)
    assert calls == [1, 1, 1] and in_table.values == ctx.values     # the calibration table holds the rows
    assert s4a.prepare(cal, None).values == ctx.values and calls == [1, 1, 1, 1]            # no folder: solved
    # the context: both cells at the high pair, cell B with the solved coefficients and its true contrasts
    g, effect = ctx.graph, ctx.effect
    assert g.n_edges == 200 and np.array_equal(effect, s4a.draw_effects(g)) and ctx.unreachable == ()
    assert ctx.latent == {0.15: 0.6, 0.05: 0.4} and (ctx.params["A"].pair, ctx.params["B"].pair) == ("high", "high")
    assert np.allclose(ctx.params["A"].m[:20], cal["m.high.TF"]) and np.allclose(ctx.params["A"].centre, ATANH0)
    assert np.allclose(ctx.params["B"].centre[0, effect == 0.15], math.atanh(0.6))
    assert not ctx.delta["A"].any() and ctx.delta["B"].shape == (200, 4)
    np.testing.assert_allclose(ctx.delta["B"][effect == 0.15], np.tile([0.149, -0.149 / 3, -0.149 / 3, -0.149 / 3],
                                                                    (20, 1)))
    np.testing.assert_allclose(ctx.se["B"][effect == 0.05], np.tile([0.0015, 0.0005, 0.0005, 0.0005], (40, 1)))
    # the other edge of the target of a non-null edge has the stored truth of its sibling class, not 0
    classes = np.array(ctx.classes(B))
    assert pd.Series(classes).value_counts().to_dict() == {
        "null": 80, "sibling_of_delta_1=0.05": 40, "delta_1=0.05": 40, "sibling_of_delta_1=0.15": 20,
        "delta_1=0.15": 20}
    np.testing.assert_allclose(ctx.delta["B"][classes == "sibling_of_delta_1=0.15"],
                               np.tile([-0.03, 0.01, 0.01, 0.01], (20, 1)))
    np.testing.assert_allclose(ctx.delta["B"][classes == "sibling_of_delta_1=0.05"],
                               np.tile([-0.01, 0.01 / 3, 0.01 / 3, 0.01 / 3], (40, 1)))
    np.testing.assert_allclose(ctx.se["B"][classes == "sibling_of_delta_1=0.15"],
                               np.tile([0.0005, 0.0005 / 3, 0.0005 / 3, 0.0005 / 3], (20, 1)))
    for t in range(100):                                # a sibling is the other edge of the same target
        pair = set(classes[2 * t: 2 * t + 2])
        assert pair in ({"null"}, {"delta_1=0.15", "sibling_of_delta_1=0.15"}, {"delta_1=0.05",
                                                                                "sibling_of_delta_1=0.05"})
    zero = ctx.zero(B)
    assert zero.sum() == 80 and np.array_equal(zero, classes == "null") and not ctx.delta["B"][zero].any()
    assert not ctx.se["B"][zero].any() and ctx.delta["B"][~zero].all()
    assert ctx.classes(A) == ["null"] * 200 and ctx.zero(A).all()
    # rows written before the sibling truths existed are not read back: the truths are computed again
    old = [x for x in ctx.rows if "sibling" not in x["quantity"]]
    assert len(old) == len(ctx.rows) - 6 and not s4a._complete(old) and s4a._complete(ctx.rows)
    assert s4a.prepare(cal.add(old), None).values == ctx.values and calls == [1, 1, 1, 1, 1]
    file = root / "work" / "sim_cond_s4a_truth.csv"
    s4a.prepare(cal, root)                              # the working file at the default sizes again
    assert s4a.prepare(cal, root).values == ctx.values and len(calls) == 6          # and read back
    kept = C.read(file)
    C.write(C.Calibration(kept.rows[~kept.rows["quantity"].str.contains("sibling")]), file)
    assert s4a.prepare(cal, root).values == ctx.values and len(calls) == 7          # not complete: solved again
    assert "truth.s4a.B.sibling_of_delta_1=0.15.delta" in C.read(file)              # and written complete
    assert s4a.prepare(cal, root).values == ctx.values and len(calls) == 7
    # a cell that cannot be reached is not run
    stated(monkeypatch, {"median": 0.10, "high": 0.14})
    lost = s4a.prepare(cal, None)
    assert lost.unreachable == ("B",) and list(lost.params) == ["A"] and lost.params["A"].pair == "median"
    with pytest.raises(ValueError, match="unreachable"):
        s4a.replicate(B, 0, lost)
    got = s4a.tables([B], root, lost)["sim_cond_power"]
    assert len(got) == 0 and got.attrs["left_out"] == [(B.stem, 0, 200, "unreachable, not run")]


# ----------------------------------------------------------------------------- the table
def toy_context(effect) -> s4a.Context:
    """Ten edges (5 TFs, 5 targets; the edges 2 t and 2 t + 1 share target t) with stated design effects, true
    contrasts (also of the sibling edges) and calibration values."""
    g = s4a.draw_graph(5, 5, "test.sim_cond_s4a.table")
    effect = np.asarray(effect, dtype=float)
    partner = s4a.partner_effects(effect)
    delta = np.zeros((10, 4))
    for edges, true in ((effect == 0.15, 0.149), (effect == 0.05, 0.051), ((effect == 0) & (partner == 0.15), -0.02),
                        ((effect == 0) & (partner == 0.05), -0.001)):
        delta[edges] = true * np.array([1.0, -1 / 3, -1 / 3, -1 / 3])
    report = {"pair": "median", "d_a": 0.5, "d_b": 0.45, "tau": 0.05, "tau_b": 0.03, "tau_lat": 0.3}
    par = s4a.Params("B", "median", 16, 200.0, np.zeros(10), np.ones(10), 3000.0, 0.4, 0.25, 0.3, np.zeros((4, 10)),
                     report)
    zero = np.zeros((10, 4))
    return s4a.Context(g, effect, {"A": par, "B": par}, {"A": zero, "B": delta}, {"A": zero, "B": 0.01 * (delta != 0)},
                       {0.15: 0.9, 0.05: 0.5}, (), [], {})


def scripted_records(decision, p_treat, call, omnibus, selected, point, failed=()) -> pd.DataFrame:
    """Records of replicates 0, 1, ... from arrays (replicates, edges, states) and (replicates, edges)."""
    rows = []
    for r in range(len(decision)):
        ok = r not in failed
        rows.append({"replicate": r, "method": "dataset", "unit": "", "scale": "", "analysis": "", "status": "decided",
                     "redraws": 1, "absent": 0, "beta_redraws": 10})
        base = {"replicate": r, "method": "M2-O", "scale": "O", "analysis": ""}
        rows.append(base | {"unit": "families", "kind": "families",
                            "status": "decided" if ok else "failed analysis of 1 edges"})
        for e in range(decision.shape[1]):
            for k in range(4):
                rec = base | {"unit": f"edge {e:03d} state {k + 1}", "kind": "contrast", "edge": e, "state": k + 1,
                              "status": "decided", "decision": int(decision[r, e, k]), "p_treat": p_treat[r, e, k],
                              "testable": 1}
                rows.append(rec | ({"call": int(call[r, e, k])} if ok else {}))
            rec = base | {"unit": f"edge {e:03d} omnibus", "kind": "omnibus", "edge": e, "status": "decided",
                          "decision": int(omnibus[r, e]), "testable": 1}
            rows.append(rec | ({"selected": int(selected[r, e]), "call": int(point[r, e])} if ok else {}))
    return store.records(rows)


def test_table_rows_on_scripted_records():
    rng = common.rng("test.sim_cond_s4a.rows")
    effect = np.array([0.15, 0, 0.05, 0, 0, 0, 0.15, 0, 0.05, 0])
    ctx = toy_context(effect)
    n = 6
    decision, call = rng.random((n, 10, 4)) < 0.3, rng.random((n, 10, 4)) < 0.25
    p_treat = rng.random((n, 10, 4)) * 0.2
    omnibus, selected, point = (rng.random((n, 10)) < q for q in (0.4, 0.3, 0.35))
    rec = scripted_records(decision, p_treat, call, omnibus, selected, point, failed=(4,))
    rows = s4a.summarise(B, rec, ctx)
    tab = s4a.frame(rows)
    assert list(tab.columns) == s4a.COLUMNS and (tab["cell_id"] == "B").all() and (tab["class"] == "P").all()
    assert (tab["beta_redraws"] == 60).all() and (tab["redraws"] == 6).all() and (tab["pair"] == "median").all()
    by = {(x["method"], x["unit"], x["edge_class"]): x for x in rows}
    # five classes with three tests each; three families; power of the hypotheses that are not null, per class
    assert len(by) == len(rows) == 15 + 3 + (1 + 1 + 4)
    classes = np.array(ctx.classes(B))
    null, sub, sup = classes == "null", effect == 0.05, effect == 0.15
    sib15, sib05 = classes == "sibling_of_delta_1=0.15", classes == "sibling_of_delta_1=0.05"
    assert (null.sum(), sib15.sum(), sib05.sum()) == (2, 2, 2) and np.flatnonzero(sib15).tolist() == [1, 7]
    assert [x["edge_class"] for x in rows[:15:3]] == ["null", "sibling_of_delta_1=0.05", "sibling_of_delta_1=0.15",
                                                      "delta_1=0.05", "delta_1=0.15"]

    def pooled(x_r, m_r, label):
        kg = intervals.korn_graubard(x_r, m_r)
        boot = summary.bootstrap_interval(np.column_stack([x_r, m_r]), summary.ratio_of_sums, label)
        return (kg.n_tests, kg.events, kg.clusters, kg.rate, kg.lower, kg.upper, kg.design_effect, *boot)

    def got(x):
        return tuple(x[c] for c in ("n", "x", "clusters", "rate", "lo", "hi", "design_effect", "boot_lo", "boot_hi"))

    # the per-edge size of the null edges: the two edges whose truth is 0 by construction, pooled over edges and
    # replicates with the replicate as the cluster; the siblings of the non-null edges are not among them
    size = by["M2-O contrast t", "state 1", "null"]
    want = pooled(decision[:, null, 0].sum(axis=1), np.full(n, 2), "sim.cond.s4a.B.mcboot.t.null")
    assert got(size) == pytest.approx(want) and (size["R"], size["n_decided"], size["n_edges"]) == (6, 6, 2)
    assert size["label_kind"] == "Bradley" and size["true_delta"] == 0.0 and size["true_delta_se"] == 0.0
    assert size["label"] == summary.class_wording(summary.bradley_label(want[4], want[5]), "P", 6)
    per_edge = decision[:, null, 0].mean(axis=0)
    assert (size["edge_rate_min"], size["edge_rate_max"]) == pytest.approx((per_edge.min(), per_edge.max()))
    beside = by["M2-O contrast t", "state 1", "sibling_of_delta_1=0.15"]
    assert got(beside) == pytest.approx(pooled(decision[:, sib15, 0].sum(axis=1), np.full(n, 2),
                                               "sim.cond.s4a.B.mcboot.t.sibling_of_delta_1=0.15"))
    assert (beside["label_kind"], beside["label"], beside["true_delta"], beside["true_delta_se"]) == ("", "", -0.02,
                                                                                                    0.01)
    assert (beside["n_edges"], beside.get("rho_1")) == (2, None)        # its own centre is not shifted
    assert by["M2-O contrast t", "state 1", "sibling_of_delta_1=0.05"]["true_delta"] == -0.001
    power = by["M2-O contrast t", "state 1", "delta_1=0.15"]
    assert got(power) == pytest.approx(pooled(decision[:, sup, 0].sum(axis=1), np.full(n, 2),
                                              "sim.cond.s4a.B.mcboot.t.delta_1=0.15"))
    assert (power["label"], power["true_delta"], power["rho_1"]) == ("", 0.149, 0.9)
    assert power["latent_delta"] == pytest.approx(math.atanh(0.9) - ATANH0)
    # TREAT follows its own null: a class within the margin is inside it (no Bradley label, no power), 0.15 a power
    for name, mask, true in (("null", null, 0.0), ("sibling_of_delta_1=0.05", sib05, -0.001),
                             ("sibling_of_delta_1=0.15", sib15, -0.02), ("delta_1=0.05", sub, 0.051)):
        treat = by["M2-O TREAT", "state 1", name]
        assert (treat["x"], treat["n"]) == (int((p_treat[:, mask, 0] < 0.05).sum()), 12)
        assert (treat["label_kind"], treat["label"], treat["true_delta"]) == ("interval null", "", true)
        assert "p_calibrated" not in treat
    treat = by["M2-O TREAT", "state 1", "delta_1=0.15"]
    assert (treat["label_kind"], treat["label"], treat["true_delta"]) == ("", "", 0.149)
    # the omnibus: a size where the state means are equal by construction, and nowhere else
    assert by["M2-O omnibus", "omnibus", "null"]["x"] == int(omnibus[:, null].sum())
    assert by["M2-O omnibus", "omnibus", "null"]["label_kind"] == "Bradley"
    assert by["M2-O omnibus", "omnibus", "sibling_of_delta_1=0.15"]["label_kind"] == ""
    assert by["M2-O omnibus", "omnibus", "sibling_of_delta_1=0.15"]["x"] == int(omnibus[:, sib15].sum())
    # the families: replicate 4 failed and is left out; a contrast is null when |delta| <= 0.1, so every contrast of
    # a sibling edge is a true interval null and a call on it a false call
    ok = np.array([0, 1, 2, 3, 5])
    alt = np.zeros((10, 4), dtype=bool)
    alt[sup, 0] = True
    fam = by["M2-O screen: meaningful calls", "FDR", "all"]
    v, d = (call[ok] & ~alt).sum(axis=(1, 2)), call[ok].sum(axis=(1, 2))
    fdp = v / np.maximum(d, 1)
    assert (fam["R"], fam["n_decided"], fam["n_failed"], fam["n"], fam["x"]) == (6, 6, 1, 5, int((v > 0).sum()))
    assert fam["rate"] == pytest.approx(fdp.mean()) and fam["family_mean"] == 40.0
    assert (fam["lo"], fam["hi"]) == summary.bootstrap_interval(fdp, np.mean, "sim.cond.s4a.B.mcboot.fdr.meaningful")
    assert (fam["calls_mean"], fam["false_calls_mean"]) == pytest.approx((d.mean(), v.mean()))
    hit = by["M2-O screen: meaningful calls", "power", "delta_1=0.15"]
    assert (hit["x"], hit["n"], hit["clusters"], hit["R"]) == (int(call[ok][:, sup, 0].sum()), 10, 5, 6)
    assert (hit["n_failed"], hit["n_untestable"]) == (2, 1)        # the two hypotheses of the failed replicate
    first = by["M2-O screen: stage-1 selections", "FDR", "all"]
    v, d = selected[ok][:, ~sup].sum(axis=1), selected[ok].sum(axis=1)
    assert first["rate"] == pytest.approx((v / np.maximum(d, 1)).mean())
    assert first["false_calls_mean"] == pytest.approx(v.mean())         # a selected sibling edge: a false selection
    assert by["M2-O screen: stage-1 selections", "power", "delta_1=0.15"]["x"] == int(selected[ok][:, sup].sum())
    assert not any(k[0].startswith("M2-O screen") and k[1] == "power" and k[2] != "delta_1=0.15" for k in by)
    # the point-null family: a true null only where the truth is 0 by construction; a call on a sibling edge is a
    # discovery (it has a power row), not a false call
    pn = by["M2-O point-null family", "FDR", "all"]
    v, d = point[ok][:, null].sum(axis=1), point[ok].sum(axis=1)
    assert pn["rate"] == pytest.approx((v / np.maximum(d, 1)).mean()) and pn["fwer"] == pytest.approx((v > 0).mean())
    assert pn["false_calls_mean"] == pytest.approx(v.mean()) and pn["calls_mean"] == pytest.approx(d.mean())
    with_siblings = point[ok][:, effect == 0].sum(axis=1)               # what the count would be with them as nulls
    assert with_siblings.sum() > v.sum() and pn["x"] == int((v > 0).sum())
    assert by["M2-O point-null family", "power", "delta_1=0.05"]["x"] == int(point[ok][:, sub].sum())
    assert by["M2-O point-null family", "power", "delta_1=0.15"]["n"] == 10
    for name, mask, true in (("sibling_of_delta_1=0.15", sib15, -0.02), ("sibling_of_delta_1=0.05", sib05, -0.001)):
        hit = by["M2-O point-null family", "power", name]
        assert (hit["x"], hit["n"], hit["true_delta"], hit["n_edges"]) == (int(point[ok][:, mask].sum()), 10, true, 2)
    assert ("M2-O point-null family", "power", "null") not in by
    # a sibling truth outside the margin would be a false interval null too: the flags follow the stored truths
    far = toy_context(effect)
    far.delta["B"][sib15] = -0.12 * np.array([1.0, -1 / 3, -1 / 3, -1 / 3])
    by_far = {(x["method"], x["unit"], x["edge_class"]): x for x in s4a.summarise(B, rec, far)}
    assert by_far["M2-O screen: meaningful calls", "power", "sibling_of_delta_1=0.15"]["x"] == int(
        call[ok][:, sib15, 0].sum())
    assert by_far["M2-O screen: stage-1 selections", "power", "sibling_of_delta_1=0.15"]["n"] == 10
    assert by_far["M2-O TREAT", "state 1", "sibling_of_delta_1=0.15"]["label_kind"] == ""
    # cell A: every hypothesis null, so the realised FDR is the FWER with its Clopper-Pearson interval
    rows_a = s4a.summarise(A, rec, toy_context(np.zeros(10)))
    by_a = {(x["method"], x["unit"], x["edge_class"]): x for x in rows_a}
    assert len(rows_a) == 3 + 3 and by_a["M2-O contrast t", "state 1", "null"]["n"] == 60
    assert by_a["M2-O contrast t", "state 1", "null"]["label_kind"] == "Bradley"
    assert (by_a["M2-O TREAT", "state 1", "null"]["label_kind"], by_a["M2-O TREAT", "state 1", "null"]["label"]) == \
        ("interval null", "")
    for name, array in (("M2-O screen: meaningful calls", call[ok].any(axis=(1, 2))),
                        ("M2-O screen: stage-1 selections", selected[ok].any(axis=1)),
                        ("M2-O point-null family", point[ok].any(axis=1))):
        x = int(array.sum())
        assert (by_a[name, "FDR", "all"]["rate"], by_a[name, "FDR", "all"]["x"]) == (x / 5, x)
        assert (by_a[name, "FDR", "all"]["lo"], by_a[name, "FDR", "all"]["hi"]) == intervals.clopper_pearson(x, 5)


def test_replicates_through_the_store_and_the_table_of_a_toy_cell(cal, small, tmp_path):
    cell = replace(A, R=2, rows=(D.Row("M2-O", "O", 2, "P"),))
    zero = np.zeros((20, 4))
    ctx = s4a.Context(small, np.zeros(20), {"A": small_params(cal, small)}, {"A": zero}, {"A": zero}, {}, (), [], {})
    root = tmp_path / "cond"
    st = store.Store(root.parent, cell.stem)
    assert st.path == root / "s4a" / "A.parquet"
    first = s4a.replicate(cell, 0, ctx)
    assert len(first) == 3 + 20 * 5 and [x["method"] for x in first[:3]] == ["dataset", "M2-O", "M2-O"]
    assert first[0]["n_units"] == 24 and first[1]["n_units"] == 24 and first[1]["n_values"] == 24 * 20
    assert first[2]["status"] == store.DECIDED and first[2]["n_family"] == 20 and first[2]["n_fitted"] == 20
    left = s4a.tables([cell], root, ctx)["sim_cond_power"]
    assert left.attrs["left_out"] == [(cell.stem, 0, 2, "replicates not complete")] and len(left) == 0
    assert store.run(st, cell.R, lambda r: s4a.replicate(cell, r, ctx)) == 2
    rec = st.read()
    assert len(rec) == 2 * len(first) and set(rec["kind"].dropna()) == {"units", "families", "contrast", "omnibus"}
    got = s4a.tables([cell, D.cell("s3", "arm=boundary,delta_1=0.1,J=5,nbar=200,tau=0.05")], root, ctx)
    tab = got["sim_cond_power"]
    assert list(got) == ["sim_cond_power", "switch_inputs"] and len(got["switch_inputs"]) == 0
    assert tab.attrs["left_out"] == [] and list(tab.columns) == s4a.COLUMNS and len(tab) == 6
    assert tab["method"].tolist() == ["M2-O contrast t", "M2-O TREAT", "M2-O omnibus", "M2-O screen: meaningful calls",
                                      "M2-O screen: stage-1 selections", "M2-O point-null family"]
    assert (tab["scenario"] == "s4a").all() and (tab["R"] == 2).all() and tab["n"].tolist()[:2] == [40, 40]
    assert tab["n"][2] <= 40 and tab["n_tests"][2] == tab["n"][2]   # an omnibus below 4 df is not testable
    assert tab["edge_class"].tolist() == ["null"] * 3 + ["all"] * 3 and (tab["tau_lat"] == 0.3).all()
