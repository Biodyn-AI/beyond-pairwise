"""Tests of ``sagmb.sim.leadlag.m10design`` on made-up inputs (``inputs.synthetic``) and small sizes: the graph
against a direct construction from the pair list, the in-degree table against plain counting, the pools against
the draws of their labels written by hand and their truth curves against sums of the count law written here, the
six cells against the sentences of ``sim.leadlag_m10`` (the TFs' law, targets without a regulator under the nulls,
a responder that follows its TF with the delay of its cell), the selection of H0_select against a direct sort, a
dataset against the documented sequence of plain numpy draws, determinism from the labels, and the design file."""
from __future__ import annotations

import json
import math
from collections import Counter

import numpy as np
import pytest
from scipy import stats

from sagmb import common
from sagmb.leadlag import curves as cv
from sagmb.sim.leadlag import design as dsg
from sagmb.sim.leadlag import dgp
from sagmb.sim.leadlag import expect as ex
from sagmb.sim.leadlag import inputs
from sagmb.sim.leadlag import m10design as md
from sagmb.sim.leadlag import shapes as sh

SIZES = md.Sizes(targets=14, tf_sets=10, pool_sets=60, late_sets=16, pool_genes=40, candidates=45)
N = 400                                     # cells of the test datasets (8 donors of 50)
BASE = "sim.leadlag.m10"


@pytest.fixture(scope="module")
def inp():
    return inputs.synthetic()


@pytest.fixture(scope="module")
def lin(inp):
    return inp["B_plasma"]


@pytest.fixture(scope="module")
def core(inp):
    return dgp.build_params("core", inp, n_sets=1)


@pytest.fixture(scope="module")
def des(inp, core):
    return md.build(inp, core, SIZES)


@pytest.fixture(scope="module")
def lw(lin, des):
    return dgp.law("m10", lin, des.kappa)


def phi(pool, k, t):
    return sh.phi(pool.shape.kind[k], pool.shape.centre[k], pool.shape.scale[k], t)


# ----------------------------------------------------------------------------
# The graph
# ----------------------------------------------------------------------------


def test_graph_is_every_e2_pair_of_the_drawn_targets(lin, des):
    drawn = sorted(common.rng(f"{BASE}.graph").choice(lin.n_target, size=SIZES.targets, replace=False).tolist())
    assert len(set(drawn)) == SIZES.targets                               # without replacement
    pairs = [(int(a), int(t)) for a, t in zip(lin.e2_tf, lin.e2_target) if t in set(drawn)]      # in E2 order
    tfs = sorted({a for a, _ in pairs})
    g = des.graph
    assert g.targets.tolist() == drawn and g.tfs.tolist() == tfs
    assert [(tfs[a], drawn[t]) for a, t in zip(g.pair_tf, g.pair_target)] == pairs
    assert (g.n_targets, g.n_tfs, g.n_pairs) == (SIZES.targets, len(tfs), len(pairs))
    # every screened E2 TF of a drawn target is in the graph: its in-degree is its E2 in-degree
    e2_in = Counter(lin.e2_target.tolist())
    assert g.in_degree.tolist() == [e2_in[t] for t in drawn] and min(g.in_degree) >= 1
    assert g.out_degree.tolist() == [sum(1 for a, _ in pairs if a == x) for x in tfs]
    start, reg = g.regulators()
    start_t, tgt = g.targets_of()
    for k, t in enumerate(drawn):
        assert reg[start[k]:start[k + 1]].tolist() == sorted(tfs.index(a) for a, x in pairs if x == t)
    for k, a in enumerate(tfs):
        assert tgt[start_t[k]:start_t[k + 1]].tolist() == sorted(drawn.index(x) for y, x in pairs if y == a)


def test_graph_draw_and_sizes_refuse_impossible_values(lin):
    with pytest.raises(ValueError):
        md.draw_graph(lin, np.random.default_rng(0), lin.n_target + 1)
    with pytest.raises(ValueError):
        md.Sizes(targets=10, candidates=9)
    with pytest.raises(ValueError):
        md.Sizes(pool_genes=0)
    with pytest.raises(KeyError):
        md.responder_name(0.03)
    assert [md.responder_name(x) for x in md.DELTAS] == ["resp_002", "resp_005", "resp_010"]
    assert md.DELTAS == (0.02, 0.05, 0.10) and md.Sizes().array().tolist() == [100, 300, 4000, 2000, 2000, 3000]
    full = md.draw_graph(lin, np.random.default_rng(1), lin.n_target)     # every target: the whole E2 list
    assert full.n_pairs == lin.J_L and full.targets.tolist() == list(range(lin.n_target))


def test_in_degree_table_counts_the_graph_and_the_reference(lin, des):
    table = md.in_degree_table(des.graph, lin)
    reference = Counter(Counter(lin.e2_target.tolist()).values())         # in-degree -> screened E2 targets
    simulated = Counter(des.graph.in_degree.tolist())
    assert list(table.columns) == list(md.IN_DEGREE_COLUMNS)
    assert table["in_degree"].tolist() == sorted(set(reference) | set(simulated))
    for row in table.itertuples(index=False):
        assert row.n_graph == simulated.get(row.in_degree, 0) and row.n_reference == reference.get(row.in_degree, 0)
        assert row.share_graph == row.n_graph / SIZES.targets and row.share_reference == row.n_reference / lin.n_target
    assert table["n_graph"].sum() == SIZES.targets and table["n_reference"].sum() == lin.n_target
    s = md.graph_summary(des.graph, lin)
    both = {lin.tf_ids[a] for a in des.graph.tfs} & {lin.target_ids[t] for t in des.graph.targets}
    assert s["n_both_roles"] == len(both) and s["n_pairs"] == des.graph.n_pairs
    assert s["in_degree_max_reference"] == max(reference) and s["in_degree_mean_graph"] == des.graph.n_pairs / 14


# ----------------------------------------------------------------------------
# The pools
# ----------------------------------------------------------------------------


def test_the_ordering_genes_are_the_core_s_under_the_design_s_own_kappa(core, des):
    o = des.params.ordering
    assert des.params.design == "m10" and des.params.sets == "core" and not o.calibrated
    assert np.array_equal(o.a, core.ordering.a) and np.array_equal(o.amp, core.ordering.amp)
    assert des.kappa == dgp.design_kappa("m10")[0] != core.kappa
    assert not des.params.tf and not des.params.target                    # no focal pool
    assert set(des.params.more) == {"tf", "pool", "late", "resp_002", "resp_005", "resp_010"}


def test_pools_are_drawn_from_their_labels_in_the_documented_order(lin, des):
    S = SIZES
    g = common.rng(f"{BASE}.tf_pool")
    u, source = g.random((S.tf_sets, 3)), g.integers(0, lin.n_tf, S.tf_sets)
    tf = des.tf
    assert np.array_equal(tf.shape.kind, np.where(u[:, 0] < 0.6, sh.SIGMOID_UP, sh.PULSE))
    assert np.allclose(tf.shape.centre, 0.20 + 0.40 * u[:, 1], rtol=0, atol=1e-15)
    assert np.allclose(tf.shape.scale, 0.05 + 0.05 * u[:, 2], rtol=0, atol=1e-15)
    assert np.array_equal(tf.source, source) and np.array_equal(tf.p, lin.tf_detect[source])
    assert np.array_equal(tf.r, lin.tf_r2[source]) and tf.kind == "gene" and not tf.flat.any()

    g = common.rng(f"{BASE}.pool")
    source = g.integers(0, lin.n_extra, S.pool_sets)
    shape = sh.draw_ordering_shapes(g, S.pool_sets)
    pool = des.genes
    flat = lin.extra_r2[source] < 0.01                                    # an ordering-type set below 0.01 is flat
    assert np.array_equal(pool.source, source) and np.array_equal(pool.p, lin.extra_detect[source])
    assert np.array_equal(pool.r, lin.extra_r2[source]) and np.array_equal(pool.flat, flat) and flat.any()
    assert np.all(pool.amp[flat] == 0) and np.all(pool.shape.kind[flat] == sh.FLAT)
    assert np.array_equal(pool.shape.kind[~flat], shape.kind[~flat])
    assert np.array_equal(pool.shape.centre[~flat], shape.centre[~flat])

    g = common.rng(f"{BASE}.late")
    eligible = np.array([i for i, r in enumerate(lin.extra_r2) if r >= 0.01])
    source = eligible[g.integers(0, eligible.size, S.late_sets)]
    u = g.random((S.late_sets, 2))
    late = des.late
    assert np.array_equal(late.source, source) and not late.flat.any() and np.all(late.r >= 0.01)
    assert np.all(late.shape.kind == sh.SIGMOID_UP)                       # increasing sigmoids, centres in (0.6, 0.9)
    assert np.allclose(late.shape.centre, 0.60 + 0.30 * u[:, 0], rtol=0, atol=1e-15)
    assert np.allclose(late.shape.scale, 0.03 + 0.12 * u[:, 1], rtol=0, atol=1e-15)

    g = common.rng(f"{BASE}.responders")
    for delta, name in ((0.02, "resp_002"), (0.05, "resp_005"), (0.10, "resp_010")):
        source = g.integers(0, lin.n_target, S.tf_sets)
        resp = des.responders(delta)
        assert resp is des.pool(name) and resp.kind == "target" and resp.link == "affine"
        assert np.array_equal(resp.source, source) and np.array_equal(resp.p, lin.target_detect[source])
        assert np.array_equal(resp.r, lin.target_r2[source])
    for name, p in des.params.more.items():                               # calibrated under the design law
        assert p.calibrated and len(p) == (S.pool_sets if name == "pool" else S.late_sets if name == "late"
                                           else S.tf_sets)
        assert p.detection_error.max() < 1e-9 and not p.outside().any(), name


def direct_truth(eta, lib, sd, points):
    """m*(u*) at some time points by the sums of the key written here: the NB pmf summed to its 1 - 1e-10
    quantile, 8 Gauss-Hermite nodes for the fluctuation, the mean over the 20 library classes."""
    z, w = ex.gauss_hermite(8) if sd > 0 else (np.zeros(1), np.ones(1))
    out = np.empty(len(points))
    for i, t in enumerate(points):
        mean = lib[None, :] * np.exp(eta[t] + sd * z)[:, None]            # (nodes, classes)
        out[i] = w @ ex.direct_moments(mean, lib[None, :])[0].mean(axis=1)
    return out


def test_truth_curves_of_the_pools_are_sums_over_the_count_law(lin, des, lw):
    points = np.arange(0, 402, 67)
    lib = lw.library.lib[0]
    assert lib.shape == (20,) and not lw.library.per_point               # the design law: one set of classes
    tf, tau = des.tf, lw.tau
    cases = [("tf", tf.a + tf.amp * phi(tf, slice(None), tau), 0.3), ("pool", None, 0.0), ("late", None, 0.0)]
    for delta in md.DELTAS:                                               # the delayed shape of the TF set, coupled
        resp = des.responders(delta)
        cases.append((md.responder_name(delta), resp.a + resp.amp * phi(tf, slice(None), tau - delta),
                      0.3 * 0.5 * math.exp(-delta / 0.02)))
    for name, eta, sd in cases:
        pool = des.pool(name)
        if eta is None:
            eta = pool.a + pool.amp * phi(pool, slice(None), tau)
        assert pool.truth.shape == (402, len(pool))
        for k in (0, len(pool) // 2, len(pool) - 1):
            assert np.allclose(pool.truth[points, k], direct_truth(eta[:, k], lib, sd, points), rtol=0, atol=2e-7), name
        lattice = des.lattice[name]                                       # the smoother at h = 0.05, no donor term
        const = np.ptp(pool.truth, axis=0) == 0
        assert lattice.shape == (2001, len(pool)) and not lattice.flags.writeable
        assert np.allclose(lattice[:, ~const], cv.truth_smoothed(pool.truth[1:-1], 0.05)[:, ~const], rtol=0, atol=1e-12)
        assert np.array_equal(lattice[:, const], np.broadcast_to(pool.truth[0, const], (2001, int(const.sum()))))
        assert const.sum() == (pool.flat.sum() if name == "pool" else 0)  # a flat set has a constant truth


# ----------------------------------------------------------------------------
# The cells
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("cell", [c.name for c in dsg.M10_CELLS])
def test_cells_differ_only_in_their_targets(inp, des, cell):
    c = dsg.m10_cell(cell)
    ds = md.dataset(des, c, 3, inp, n=N)
    p, graph, S = ds.plan, des.graph, SIZES
    A, G = graph.n_tfs, graph.n_targets
    label = f"{BASE}.{c.name}.rep0003"
    assert ds.label == p.label == label and ds.cell == p.cell == c.name and ds.r == 3 and ds.graph is graph
    # the TFs of every cell: one set per TF of the graph, with replacement, from the one pool of TF sets
    assert np.array_equal(p.tf_set, common.rng(f"{label}.tfs").integers(0, S.tf_sets, A))
    g = common.rng(label)
    pairs = set(zip(graph.pair_tf.tolist(), graph.pair_target.tolist()))
    if c.targets == "ordering":
        assert p.target_pool == "pool" and np.array_equal(p.target_set, g.integers(0, S.pool_sets, G))
    elif c.targets == "late":
        assert p.target_pool == "late" and np.array_equal(p.target_set, g.integers(0, S.late_sets, G))
    elif c.targets == "select":
        assert p.target_pool == "pool" and set(p.target_set.tolist()) <= set(p.candidates.tolist())
    else:
        assert p.target_pool == md.responder_name(c.delta) and p.delta == c.delta
        assert all((int(a), k) in pairs for k, a in enumerate(p.regulator))     # one of the target's own TFs
        assert np.array_equal(p.target_set, p.tf_set[p.regulator])              # the responder of that TF's set
    if c.null:                                                            # independent of every TF: no regulator
        assert np.all(p.regulator == -1) and p.delta is None
    assert (p.candidates is None) == (c.targets != "select")
    # the pool genes of every cell: ordering-type sets, after the target sets on the dataset label
    assert np.array_equal(p.pool_set, g.integers(0, S.pool_sets, S.pool_genes))
    # the truth curves by gene are those of the sets
    assert ds.truth.shape == (2001, A + G + S.pool_genes)
    assert np.array_equal(ds.truth[:, :A], des.lattice["tf"][:, p.tf_set])
    assert np.array_equal(ds.truth[:, A:A + G], des.lattice[p.target_pool][:, p.target_set])
    assert np.array_equal(ds.truth[:, A + G:], des.lattice["pool"][:, p.pool_set])


def test_regulators_are_drawn_uniformly_among_the_tfs_of_each_target(des):
    graph = des.graph
    regs = [sorted(a for a, t in zip(graph.pair_tf.tolist(), graph.pair_target.tolist()) if t == k)
            for k in range(graph.n_targets)]
    label = f"{BASE}.H1_005.rep0007"
    choice = common.rng(f"{label}.reg").integers(0, graph.in_degree)
    plan = md.draw_plan(des, "H1_0.05", label, common.rng(label))
    assert plan.regulator.tolist() == [regs[k][choice[k]] for k in range(graph.n_targets)]
    seen = Counter()                                                      # every TF of a target can be drawn
    for r in range(60):
        lab = f"{BASE}.H1_005.rep{r:04d}"
        seen.update(enumerate(md.draw_plan(des, "H1_005", lab, common.rng(lab)).regulator.tolist()))
    assert set(seen) == {(k, a) for k in range(graph.n_targets) for a in regs[k]}


@pytest.mark.parametrize("cell", ["H1_002", "H1_005", "H1_010"])
def test_a_responder_follows_its_tf_with_the_delay_of_its_cell(inp, des, lw, cell):
    c = dsg.m10_cell(cell)
    ds = md.dataset(des, c, 1, inp, n=N)
    p, tf, resp = ds.plan, des.tf, des.responders(c.delta)
    A, G = des.graph.n_tfs, des.graph.n_targets
    k = p.target_set                                                      # the TF set of each target's regulator
    assert np.array_equal(k, p.tf_set[p.regulator]) and np.all(resp.amp[k] > 0) and np.all(tf.amp[k] > 0)
    # noise-free log-rates: the responder at t is, after rescaling, its TF at t - delta
    t = np.linspace(0.0, 1.0, 201)
    eta_y = des.responder_genes(c.delta, k).eta(t - c.delta)
    eta_x_earlier = tf.a[k] + tf.amp[k] * phi(tf, k, t - c.delta)
    assert np.allclose((eta_y - resp.a[k]) / resp.amp[k], (eta_x_earlier - tf.a[k]) / tf.amp[k], rtol=0, atol=1e-12)
    assert np.array_equal(eta_y[t <= c.delta], np.broadcast_to(eta_y[0], eta_y[t <= c.delta].shape))   # phi_X(0) before
    # truth curves: the expectation of a_Y + b_Y phi_X(tau - delta) with the coupling 0.5 exp(-delta / 0.02) eps
    eta = resp.a[k] + resp.amp[k] * phi(tf, k, lw.tau - c.delta)
    m = ex.truth_curve(eta, lw.library, 0.3 * 0.5 * math.exp(-c.delta / 0.02))
    assert np.allclose(ds.truth[:, A:A + G], cv.truth_smoothed(m[1:-1], 0.05), rtol=0, atol=1e-12)
    # and that of its TF the expectation of a_X + b_X phi_X(tau) + eps
    m_x = ex.truth_curve(tf.a[p.tf_set] + tf.amp[p.tf_set] * phi(tf, p.tf_set, lw.tau), lw.library, 0.3)
    assert np.allclose(ds.truth[:, :A], cv.truth_smoothed(m_x[1:-1], 0.05), rtol=0, atol=1e-12)
    # an increasing sigmoid TF: the responder's truth curve reaches half of its rise later than a responder
    # without delay would, and the more so the longer the delay
    up = np.flatnonzero(tf.shape.kind[k] == sh.SIGMOID_UP)
    m0 = ex.truth_curve(resp.a[k] + resp.amp[k] * phi(tf, k, lw.tau), lw.library, 0.0)
    q, q0 = cv.half_rise_position(m[1:-1]), cv.half_rise_position(m0[1:-1])
    assert up.size and np.all(q[up] > q0[up])


def test_select_targets_takes_the_highest_r2_in_draw_order():
    r2 = np.array([0.1, 0.5, 0.5, 0.0, 0.3, 0.5, 0.2])
    assert md.select_targets(r2, 2).tolist() == [1, 2]                    # equal values: the earlier draws
    assert md.select_targets(r2, 4).tolist() == [1, 2, 4, 5]
    r2 = np.round(np.random.default_rng(0).random(200), 2)                # with ties
    for k in (1, 7, 100, 200):
        assert md.select_targets(r2, k).tolist() == sorted(sorted(range(200), key=lambda i: (-r2[i], i))[:k])
    with pytest.raises(ValueError):
        md.select_targets(r2, 201)


def test_h0_select_targets_are_the_candidates_of_highest_population_r2(inp, des, lw):
    ds = md.dataset(des, "H0_select", 4, inp, n=N)
    p, G = ds.plan, des.graph.n_targets
    candidates = common.rng(f"{BASE}.H0_select.rep0004.select").integers(0, SIZES.pool_sets, SIZES.candidates)
    assert np.array_equal(p.candidates, candidates)
    r2 = ex.population_r2(des.genes.genes[candidates].eta(lw.tau), lw.library)      # under the design law
    assert np.allclose(r2, des.genes.r2[candidates], rtol=0, atol=1e-12)
    chosen = sorted(sorted(range(candidates.size), key=lambda i: (-des.genes.r2[candidates[i]], i))[:G])
    assert p.target_set.tolist() == candidates[chosen].tolist()
    rest = np.setdiff1d(np.arange(candidates.size), chosen)
    assert des.genes.r2[candidates[chosen]].min() >= des.genes.r2[candidates[rest]].max()
    assert not des.genes.flat[p.target_set].any()                         # the selected sets have a trend


# ----------------------------------------------------------------------------
# A dataset
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("cell", ["H0_late", "H1_010"])
def test_dataset_is_the_documented_sequence_of_draws(inp, lin, des, cell):
    """Every draw of a dataset in its order, with plain numpy calls on the generators of its labels; the gene
    columns are the ordering genes, the TFs, the targets and the pool genes."""
    c = dsg.m10_cell(cell)
    ds = md.dataset(des, c, 0, inp, n=N)
    graph, S, D = des.graph, SIZES, 8
    A, G, P, n_o = graph.n_tfs, graph.n_targets, SIZES.pool_genes, lin.n_O
    label = f"{BASE}.{c.name}.rep0000"
    tf_set = common.rng(f"{label}.tfs").integers(0, S.tf_sets, A)
    g = common.rng(label)
    if c.null:
        target_set = g.integers(0, S.late_sets, G)
    else:
        choice = common.rng(f"{label}.reg").integers(0, graph.in_degree)
        regs = [sorted(a for a, t in zip(graph.pair_tf.tolist(), graph.pair_target.tolist()) if t == k)
                for k in range(G)]
        regulator = np.array([regs[k][choice[k]] for k in range(G)])
    pool_set = g.integers(0, S.pool_sets, P)
    uniform, z = g.random(N), g.standard_normal(N)
    donor = np.repeat(np.arange(D), N // D)
    tau = dgp.TimeLaw("beta", D, des.kappa).tau(uniform, donor)
    lib = np.exp(lin.log_L_med + lin.s_lib * z)
    gamma = 0.3 * g.standard_normal((n_o + A + G + P, D))
    eps = 0.3 * g.standard_normal((A, N))

    def eta_of(pool, k, t):
        return np.ascontiguousarray((pool.a[k] + pool.amp[k] * phi(pool, k, t)).T)

    tf, o = des.tf, des.params.ordering
    eta = np.empty((n_o + A + G + P, N))
    eta[:n_o] = eta_of(o, slice(None), tau) + gamma[:n_o][:, donor]
    eta[n_o:n_o + A] = eta_of(tf, tf_set, tau) + gamma[n_o:n_o + A][:, donor] + eps
    block = slice(n_o + A, n_o + A + G)
    if c.null:
        eta[block] = eta_of(des.late, target_set, tau) + gamma[block][:, donor]
    else:
        k, resp = tf_set[regulator], des.responders(c.delta)
        delayed = np.ascontiguousarray((resp.a[k] + resp.amp[k] * phi(tf, k, tau - c.delta)).T)
        eta[block] = delayed + gamma[block][:, donor] + 0.5 * math.exp(-c.delta / 0.02) * eps[regulator]
    eta[n_o + A + G:] = eta_of(des.genes, pool_set, tau) + gamma[n_o + A + G:][:, donor]
    counts = g.negative_binomial(5, 5.0 / (np.exp(eta) * lib + 5.0))
    assert np.array_equal(ds.Y.toarray(), counts.T) and ds.Y.dtype == np.int32
    assert np.array_equal(ds.tau, tau) and np.array_equal(ds.lib, lib) and np.array_equal(ds.donor, donor)
    assert np.array_equal(ds.gamma, gamma) and ds.donors == D
    assert np.allclose(ds.u_star, (stats.rankdata(tau) - 0.5) / N, rtol=0, atol=1e-15)
    # roles and positions
    assert ds.roles.tolist() == [dgp.ROLE_ORDERING] * n_o + [dgp.ROLE_TF] * A + [dgp.ROLE_TARGET] * G + [3] * P
    assert (ds.n, ds.n_genes, ds.n_ordering, ds.n_evaluated) == (N, n_o + A + G + P, n_o, A + G + P)
    assert ds.columns(dgp.ROLE_TF).tolist() == list(range(n_o, n_o + A))
    assert ds.columns(dgp.ROLE_POOL).tolist() == list(range(n_o + A + G, n_o + A + G + P))
    assert ds.evaluated_roles.tolist() == ds.roles[n_o:].tolist()
    assert np.array_equal(ds.pair_tf, graph.pair_tf) and np.array_equal(ds.pair_target, A + graph.pair_target)
    assert ds.root.sum() + ds.terminal.sum() <= N and not (ds.root & ds.terminal).any()
    assert abs(ds.root.mean() - lin.q_root) < 1.5 / N                     # the pseudo-states of the lineage's shares


def test_a_dataset_is_a_function_of_its_label(inp, des):
    a = md.dataset(des, "H1_0.05", 2, inp, n=N)                           # the name of the keys or the stored name
    b = md.dataset(des, dsg.m10_cell("H1_005"), 2, inp["B_plasma"], n=N)
    assert a.label == b.label == f"{BASE}.H1_005.rep0002"
    assert (a.Y != b.Y).nnz == 0 and np.array_equal(a.tau, b.tau) and np.array_equal(a.plan.pool_set, b.plan.pool_set)
    c = md.dataset(des, "H1_005", 3, inp, n=N)
    assert (a.Y != c.Y).nnz > 0 and not np.array_equal(a.plan.tf_set, c.plan.tf_set) and c.graph is a.graph
    t = md.dataset(des, "H1_005", None, inp, label=dsg.timing_label("m10", 2, "H1_005"), n=N)
    assert t.label == f"{BASE}.H1_005.timing2" and t.r is None and (a.Y != t.Y).nnz > 0
    other = md.dataset(des, "H1_010", 2, inp, n=N)                        # another cell: its own label and draws
    assert not np.array_equal(a.plan.tf_set, other.plan.tf_set)
    with pytest.raises(ValueError):
        md.dataset(des, "H1_005", 200, inp, n=N)                          # r >= R of the cell
    with pytest.raises(ValueError):
        md.dataset(des, "H0_null", 0, inp["mono_macro"], n=N)             # the inputs of another lineage


def test_design_file_round_trip(inp, core, des, tmp_path):
    path = md.save(des, tmp_path)
    assert path == dgp.params_path(tmp_path, "m10") and path.exists()
    back = md.load(tmp_path)
    assert back.sizes == des.sizes == SIZES and back.kappa == des.kappa
    for name in ("targets", "tfs", "pair_tf", "pair_target"):
        assert np.array_equal(getattr(back.graph, name), getattr(des.graph, name))
    for name, pool in des.params.more.items():
        for field in ("a", "amp", "p", "r", "source", "detection", "r2", "flat", "at_bound", "truth"):
            assert np.array_equal(getattr(back.pool(name), field), getattr(pool, field)), (name, field)
        assert np.array_equal(back.pool(name).shape.kind, pool.shape.kind)
        assert np.array_equal(back.lattice[name], des.lattice[name])
    a, b = md.dataset(des, "H0_select", 5, inp, n=N), md.dataset(back, "H0_select", 5, inp, n=N)
    assert (a.Y != b.Y).nnz == 0 and np.array_equal(a.truth, b.truth)
    report = json.loads(path.with_suffix(".json").read_text())
    assert report["design"] == "m10" and report["outside_tolerance"] == 0
    assert report["pools"]["more.pool"]["genes"] == SIZES.pool_sets and report["pools"]["more.tf"]["calibrated"]
    assert not report["pools"]["ordering"]["calibrated"] and "m10_responders" in report["seconds"]
    with pytest.raises(ValueError):
        md.from_params(core)                                              # not the parameter sets of this design
    with pytest.raises(KeyError):
        des.pool("focal")
