"""Tests of the C3 generator (``sagmb.sim.motifs.generator``) on stand-ins of the design cell, the part labels and
the real-design inputs (made-up values; no data file is read):

* the counts fixed by the design: arcs, hub TFs, type counts by largest remainder;
* the propensities: the share of the top tenth after the bisection;
* G*: arc counts, no duplicate, every TF -> TF arc along pi, the degrees of the initial arcs after the burn-in and
  the planting, Fbar_0 replayed from the documented order of the draws, the target of the planting or its flag;
* the swap chain against a plain reference (with the weights of the N5 clause), the planting against a reference
  that recounts F by brute force, the FFL count against a triple loop, and the chain on a tiny graph against the
  enumeration of its class;
* weights, loadings and detections; the reverse arcs of arm PSI and the rescaling of their weights;
* the latent solve against a dense solve (with and without cycles), an O1 dataset rebuilt from its streams, the
  sample correlation against the population correlation of a small model;
* O2: the detection equation, the library, the counts replayed from their stream, the log-normalised matrix, a
  row of zeros, detection targets outside the bracket; datasets whose assigned detections include the ends of the
  real pools (0.0037 and 0.9958) with library log-SDs of 0.673 (arm M) and 1.1 within a state (arm A); the
  detection kernel at the size of the counts and at other sizes, and the one constant of the donor library factor;
* arm A: composition, donors, blocks, libraries per state with the donor factor;
* streams: the same labels give the same dataset whatever was drawn before, whatever the block size;
* an N5 replicate: degrees, weights that move with their arcs, the order of the draws on its one stream;
* a dataset through the real ``design`` and ``inputs.synthetic()`` (skipped if they do not import).

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_motifs_generator.py``
"""
from __future__ import annotations

import itertools
import math
import types
from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from sagmb import common
from sagmb.sim.motifs import generator as G

PARTS = ("pi", "graph", "plant", "mutual", "weights", "programs", "loadings", "cells", "donors", "library",
         "detection", "counts", "latent")
T = "test.sim_motifs_generator"


def make_cell(**kw):
    c = dict(arm="M", name="x", n=2000, n_tf=100, n_target=1000, n_types=4, k_extra=0, regulation="phi", phi=0.0,
             psi=0.0, obs="O2")
    c.update(kw)
    return types.SimpleNamespace(k0=c["n_types"] - 1 + c["k_extra"], **c)


def make_parts(prefix: str, **over):
    d = {part: f"{T}.{prefix}.{part}" for part in PARTS}
    d.update({k: f"{T}.{v}.{k}" for k, v in over.items()})
    return types.SimpleNamespace(**d)


def make_inputs(s_hub: float = 0.5, n_states: int = 3, n_donors: int = 4):
    g = common.rng(f"{T}.inputs")
    table = np.array([[40, 25, 0], [30, 20, 9], [3, 12, 6], [20, 0, 5]])[:n_donors, :n_states]

    def composition(n: int) -> np.ndarray:                    # largest remainder over the groups
        exact = table * (n / table.sum())
        out = np.floor(exact).astype(np.int64)
        for k in np.argsort(-(exact - out).ravel(), kind="stable")[: n - out.sum()]:
            out.ravel()[k] += 1
        return out

    return types.SimpleNamespace(det_tf=g.uniform(0.6, 0.9, 50), det_target=g.uniform(0.1, 0.5, 400),
                                 L_c=np.array([3000.0, 6000.0, 9000.0]), sigma_within=np.array([0.4, 0.6, 0.9]),
                                 L=5000.0, sigma_l=0.67, s_hub=s_hub, donors=tuple(f"d{i}" for i in range(n_donors)),
                                 composition=composition)


def degrees(arcs, n_tf: int, p: int):
    arcs = np.asarray(arcs)
    return np.bincount(arcs[:, 0], minlength=n_tf), np.bincount(arcs[:, 1], minlength=p)


def ffl_brute(arcs) -> int:
    out: dict = {}
    for a, b in arcs:
        out.setdefault(int(a), set()).add(int(b))
    return sum(len((out[int(a)] & out.get(int(b), set())) - {int(a), int(b)}) for a, b in arcs if a != b)


def allowed(new1, new2, present, order, n_tf) -> bool:
    return not (new1 in present or new2 in present
                or any(v < n_tf and order[u] >= order[v] for u, v in (new1, new2)))


def chain_reference(arcs, order, n_tf, idx, weights=None):
    """The swap chain as the key states it, with the weights of the N5 clause held per arc."""
    arcs = [(int(a), int(b)) for a, b in arcs]
    present, accepted = set(arcs), 0
    w = dict(zip(arcs, weights)) if weights is not None else None
    for i, j in np.asarray(idx).tolist():
        (u1, v1), (u2, v2) = arcs[i], arcs[j]
        new1, new2 = (u1, v2), (u2, v1)
        if not allowed(new1, new2, present, order, n_tf):
            continue
        present = (present - {arcs[i], arcs[j]}) | {new1, new2}
        if w is not None:
            w[new1], w[new2] = w.pop((u1, v1)), w.pop((u2, v2))
        arcs[i], arcs[j] = new1, new2
        accepted += 1
    return arcs, accepted, w


def small_graph(label: str, n_tf: int, n_target: int):
    g = common.rng(f"{T}.{label}")
    order = np.argsort(g.permutation(n_tf))
    w, _, _ = G.propensities(g.pareto(1.5, n_tf), 0.5)
    return G.initial_arcs(g, w, order, n_tf, n_target), order


# ----------------------------------------------------------------------------- counts fixed by the design
def test_counts_fixed_by_the_design():
    assert G.arc_counts(100) == (1500, 150) and G.arc_counts(163) == (2445, 245)       # 244.5 rounds half up
    assert [G.hub_count(n) for n in (100, 163, 785, 10, 11)] == [10, 17, 79, 1, 2]
    assert [G.half_up(x) for x in (0.5, 1.5, 2.4999, 45)] == [1, 2, 2, 45]
    assert G.type_counts(2000, 4).tolist() == [919, 551, 331, 199]
    assert G.type_counts(2000, 9).tolist() == [808, 485, 291, 174, 105, 63, 38, 23, 13]
    assert G.type_counts(2000, 1).tolist() == [2000]
    for n, c in ((25_000, 4), (25_000, 9), (777, 9)):
        got, share = G.type_counts(n, c), 0.6 ** np.arange(1, c + 1)
        assert got.sum() == n and np.abs(got - n * share / share.sum()).max() < 1


def test_propensities_reach_the_hub_share():
    pareto = common.rng(f"{T}.pareto").pareto(1.5, 163)
    for s_hub in (0.3, 0.55, 0.8):
        w, g, share = G.propensities(pareto, s_hub)
        want = (1 + pareto) ** g
        assert np.allclose(w, want / want.sum(), rtol=1e-12) and g > 0
        assert abs(np.sort(w)[::-1][:17].sum() - s_hub) < 1e-12 and abs(share - s_hub) < 1e-12
    w, g, share = G.propensities(pareto, 0.05)               # below the share of equal propensities: g = 0
    assert g == 0 and np.allclose(w, 1 / 163) and math.isclose(share, 17 / 163)
    assert G.propensities(pareto, 0.8)[1] > G.propensities(pareto, 0.55)[1]


# ----------------------------------------------------------------------------- the regulatory digraph
@pytest.mark.parametrize("n_tf,n_target,counts", [(100, 1000, (1500, 150)), (163, 2037, (2445, 245))])
def test_graph_counts_order_degrees_and_planting(n_tf, n_target, counts):
    inputs, p = make_inputs(), n_tf + n_target
    cells = {phi: make_cell(n_tf=n_tf, n_target=n_target, phi=phi, obs="O1") for phi in (0.0, 0.5, 1.0)}
    par = {phi: G.parameters(c, make_parts(f"g{n_tf}", plant=f"g{n_tf}.phi{phi}", weights=f"g{n_tf}.phi{phi}"),
                             inputs) for phi, c in cells.items()}
    gen = common.rng(f"{T}.g{n_tf}.graph")                   # the draws of part graph, in their order
    start = G.initial_arcs(gen, par[0.0].propensity, par[0.0].order, n_tf, n_target)
    n_arcs = len(start)
    assert n_arcs == sum(counts) and sorted(par[0.0].order.tolist()) == list(range(n_tf))
    for phi, P in par.items():
        arcs, info = P.arcs, P.info
        tt = arcs[:, 1] < n_tf
        assert arcs.dtype == np.int32 and (int((~tt).sum()), int(tt.sum())) == counts == (info["n_tn"], info["n_tt"])
        assert len({tuple(a) for a in arcs.tolist()}) == n_arcs and arcs[:, 0].max() < n_tf     # no duplicate arc
        assert np.all(P.order[arcs[tt, 0]] < P.order[arcs[tt, 1]])                              # along pi: acyclic
        assert np.array_equal(arcs, arcs[np.lexsort((arcs[:, 1], arcs[:, 0]))])
        for a, b in zip(degrees(arcs, n_tf, p), degrees(start, n_tf, p)):                       # degrees are kept
            assert np.array_equal(a, b)
        assert info["F"] == G.ffl_count(arcs, p) == ffl_brute(arcs.tolist())
        assert math.isclose(info["phi_hat"], info["F"] / info["Fbar_0"] - 1) and info["phi"] == phi
        assert info["short"] == (info["F"] < (1 + phi) * info["Fbar_0"])
        assert info["short"] == (info["proposals"] == G.PLANT_MAX * n_arcs and info["F"] < (1 + phi) * info["Fbar_0"])
        assert np.array_equal(P.order, par[0.0].order) and info["Fbar_0"] == par[0.0].info["Fbar_0"]
    assert par[0.0].info["proposals"] == 0 and par[0.0].info["F"] == par[0.0].info["F_burn"]
    assert par[0.5].info["F"] > par[0.0].info["F"] and not par[0.5].info["short"]
    assert abs(par[0.0].info["hub_share"] - 0.5) < 1e-12 and 0.3 < par[0.0].info["hub_share_arcs"] < 0.6
    # the burn-in and the side chain of Fbar_0, replayed with the public pieces
    burned, _ = G.rewire(start, par[0.0].order, n_tf, p, gen.integers(0, n_arcs, size=(10 * n_arcs, 2)))
    burned = burned[np.lexsort((burned[:, 1], burned[:, 0]))]
    assert np.array_equal(burned, par[0.0].arcs)
    if n_tf == 100:
        idx, f, state = gen.integers(0, n_arcs, size=(200 * n_arcs, 2)), [], burned
        for s in range(200):
            state, _ = G.rewire(state, par[0.0].order, n_tf, p, idx[s * n_arcs:(s + 1) * n_arcs])
            f.append(G.ffl_count(state, p))
        assert math.isclose(np.mean(f), par[0.0].info["Fbar_0"]) and min(f) < max(f)
    # weights: one stream per regulation level, magnitudes in [0.4, 0.9], 70% positive
    w = par[1.0].weights
    g = common.rng(f"{T}.g{n_tf}.phi1.0.weights")
    mag = g.uniform(0.4, 0.9, n_arcs)
    assert np.array_equal(w, np.where(g.random(n_arcs) < 0.7, mag, -mag)) and not np.array_equal(w, par[0.5].weights)
    assert 0.4 <= np.abs(w).min() and np.abs(w).max() <= 0.9 and abs((w > 0).mean() - 0.7) < 4 * 0.458 / n_arcs ** 0.5


def test_regulation_none_has_no_arcs():
    P = G.parameters(make_cell(regulation="none", phi=None), make_parts("none"), make_inputs())
    assert P.arcs.shape == (0, 2) and len(P.weights) == 0 and P.order is None and P.info["F"] == 0
    assert math.isnan(P.info["phi_hat"]) and not P.info["short"] and P.loadings.shape == (1100, 3)


def test_ffl_count_against_a_triple_loop():
    g = common.rng(f"{T}.ffl")
    for _ in range(20):
        p = 9
        arcs = np.array([(a, b) for a in range(p) for b in range(p) if a != b and g.random() < 0.3])
        present = {tuple(a) for a in arcs.tolist()}
        want = sum((a, b) in present and (b, c) in present and (a, c) in present
                   for a, b, c in itertools.permutations(range(p), 3))
        assert G.ffl_count(arcs, p) == want == ffl_brute(arcs.tolist())
        assert G.ffl_count(np.vstack([arcs, arcs[:3], [[2, 2]]]), p) == want       # repeats and self-loops ignored
    assert G.ffl_count(np.zeros((0, 2), dtype=int), 5) == 0
    assert G.ffl_count([(0, 1), (1, 2), (0, 2)], 3) == 1 and G.ffl_count([(0, 1), (1, 2), (2, 0)], 3) == 0


def test_swap_chain_against_a_plain_reference_with_weights():
    n_tf, n_target = 12, 30
    start, order = small_graph("chain", n_tf, n_target)
    g = common.rng(f"{T}.chain.proposals")
    weights = g.uniform(0.4, 0.9, len(start))
    idx = g.integers(0, len(start), size=(4000, 2))
    got, accepted = G.rewire(start, order, n_tf, n_tf + n_target, idx)
    want, n_acc, w = chain_reference(start, order, n_tf, idx, weights)
    assert got.tolist() == [list(a) for a in want] and accepted == n_acc and 500 < accepted < 4000
    assert np.array_equal(got[:, 0], start[:, 0])                       # a row keeps its source
    assert all(w[tuple(a)] == weights[k] for k, a in enumerate(got.tolist()))      # and so its weight (N5 clause)
    for a, b in zip(degrees(got, n_tf, n_tf + n_target), degrees(start, n_tf, n_tf + n_target)):
        assert np.array_equal(a, b)
    tt = got[:, 1] < n_tf
    assert np.all(order[got[tt, 0]] < order[got[tt, 1]]) and len({tuple(a) for a in got.tolist()}) == len(got)
    assert not np.array_equal(got, start)


def test_planting_against_a_reference_that_recounts():
    n_tf, n_target = 8, 60
    p = n_tf + n_target
    start, order = small_graph("plant", n_tf, n_target)
    start = start[np.lexsort((start[:, 1], start[:, 0]))]
    n_arcs, f0 = len(start), ffl_brute(start.tolist())
    for phi, short in ((0.15, False), (50.0, True)):
        arcs, info = G.plant(start, order, n_tf, p, phi, float(f0), f"{T}.plant.{phi}")
        gen = common.rng(f"{T}.plant.{phi}")
        idx, unif = gen.integers(0, n_arcs, size=(200 * n_arcs, 2)).tolist(), gen.random(200 * n_arcs)
        state, f, used, accepted = [tuple(a) for a in start.tolist()], f0, 0, 0
        while f < (1 + phi) * f0 and used < len(idx):
            (i, j), r = idx[used], unif[used]
            used += 1
            (u1, v1), (u2, v2) = state[i], state[j]
            if not allowed((u1, v2), (u2, v1), set(state), order, n_tf):
                continue
            trial = list(state)
            trial[i], trial[j] = (u1, v2), (u2, v1)
            f_new = ffl_brute(trial)
            if f_new >= f or r < math.exp(f_new - f):                   # min(1, exp(F' - F))
                state, f, accepted = trial, f_new, accepted + 1
        assert info == {"F": f, "proposals": used, "accepted": accepted, "short": short}
        assert arcs.tolist() == [list(a) for a in sorted(state)]
        assert (used == 200 * n_arcs) == short and (f >= (1 + phi) * f0) != short
        for a, b in zip(degrees(arcs, n_tf, p), degrees(start, n_tf, p)):
            assert np.array_equal(a, b)
    assert f > f0                                                       # the unreachable target still raised F


def test_incremental_count_over_many_accepted_swaps():
    n_tf, n_target = 30, 100
    start, order = small_graph("incremental", n_tf, n_target)
    g = common.rng(f"{T}.incremental.proposals")
    for m in (1, 50, 3000):                                             # every allowed proposal is accepted
        src, dst, adj = G._state(start, n_tf, n_tf + n_target)
        idx = g.integers(0, len(start), size=(m, 2))
        f, used, accepted = G._plant(src, dst, adj, order, n_tf, idx, np.zeros(m), ffl_brute(start.tolist()), np.inf)
        arcs = np.column_stack([src, dst])
        assert used == m and f == ffl_brute(arcs.tolist()) == G._ffl_adj(adj, n_tf)
        assert arcs.tolist() == [list(a) for a in chain_reference(start, order, n_tf, idx)[0]]
    assert accepted > 1000


def test_swap_chain_is_uniform_on_a_tiny_class():
    n_tf, p = 4, 7
    start = [(0, 2), (0, 4), (0, 5), (1, 3), (1, 4), (2, 3), (2, 6), (3, 5)]
    order = np.arange(n_tf)
    out_deg, in_deg = degrees(start, n_tf, p)
    possible = [(a, b) for a in range(n_tf) for b in range(p) if b >= n_tf or a < b]
    klass = {sub for sub in itertools.combinations(possible, len(start))
             if all(np.array_equal(a, b) for a, b in zip(degrees(sub, n_tf, p), (out_deg, in_deg)))}
    assert len(klass) == 55 and tuple(start) in klass
    src, dst, adj = G._state(np.array(start), n_tf, p)
    n_samples, thin = 22_000, 30
    idx = common.rng(f"{T}.uniform").integers(0, len(start), size=(n_samples * thin, 2))
    visits: dict = {}
    for s in range(n_samples):
        G._chain(src, dst, adj, order, n_tf, idx[s * thin:(s + 1) * thin])
        key = tuple(sorted(zip(src.tolist(), dst.tolist())))
        visits[key] = visits.get(key, 0) + 1
    assert set(visits) == klass                                         # every graph of the class, and no other
    chi2 = sum((v - n_samples / 55) ** 2 / (n_samples / 55) for v in visits.values())
    assert stats.chi2.sf(chi2, 54) > 1e-4


# ----------------------------------------------------------------------------- loadings, detections, reverse arcs
def test_loadings_and_detections():
    lam = G.draw_loadings(30_000, 9, f"{T}.loadings")
    nz = lam != 0
    assert nz.sum(axis=1).max() == 1 and abs(nz.any(axis=1).mean() - 0.3) < 4 * (0.21 / 30_000) ** 0.5
    v = lam[nz]
    assert 0.3 <= np.abs(v).min() and np.abs(v).max() <= 0.8 and abs((v > 0).mean() - 0.8) < 4 * (0.16 / len(v)) ** 0.5
    assert abs(np.abs(v).mean() - 0.55) < 0.01 and stats.chisquare(nz.sum(axis=0)).pvalue > 1e-4
    g = common.rng(f"{T}.loadings")                                     # the documented order of the draws
    loads, prog, mag, sign = g.random(30_000) < 0.3, g.integers(0, 9, 30_000), g.uniform(0.3, 0.8, 30_000), \
        g.random(30_000) < 0.8
    assert np.array_equal(nz.any(axis=1), loads) and np.array_equal(lam[loads, prog[loads]],
                                                                    np.where(sign, mag, -mag)[loads])
    assert G.draw_loadings(50, 0, f"{T}.loadings").shape == (50, 0)
    inputs = make_inputs()
    det = G.draw_detection(100, 1000, inputs, f"{T}.detection")
    assert set(det[:100]) <= set(inputs.det_tf) and set(det[100:]) <= set(inputs.det_target)
    assert len(set(det[:100])) < 100 and det[:100].min() >= 0.6 and det[100:].max() <= 0.5       # with replacement


def test_psi_reverse_arcs_and_their_rescaling():
    inputs = make_inputs()
    m_cell, psi_cell = make_cell(n=600), make_cell(n=600, psi=0.3)
    parts = make_parts("psi")
    M, P = G.parameters(m_cell, parts, inputs), G.parameters(psi_cell, parts, inputs)
    assert np.array_equal(M.arcs, P.arcs) and np.array_equal(M.weights, P.weights) and len(M.mutual) == 0
    assert np.array_equal(M.loadings, P.loadings) and np.array_equal(M.detection, P.detection)
    tt = {tuple(a) for a in P.arcs[P.arcs[:, 1] < 100].tolist()}
    rev = [tuple(a) for a in P.mutual.tolist()]
    assert len(rev) == len(set(rev)) == 45 == P.info["n_mutual"] and all((b, a) in tt for a, b in rev)
    block = np.zeros((100, 100))
    for (a, b), w in zip(P.arcs.tolist(), P.weights):
        if b < 100:
            block[a, b] = w
    c = P.info["c"]
    radius = {}
    for scale in {c, min(1.0, c + 0.01), 1.0}:                          # dense eigenvalues of the whole block
        full = block.copy()
        full[P.mutual[:, 0], P.mutual[:, 1]] = P.mutual_weights * (scale / c)
        radius[scale] = np.abs(np.linalg.eigvals(full)).max()
    assert round(100 * c) == pytest.approx(100 * c) and 0 < c < 1 and not P.info["c_zero"]
    assert radius[c] <= 0.8 < radius[c + 0.01] and radius[1.0] > 0.8    # c is the largest value of the grid
    assert math.isclose(radius[c], P.info["radius"]) and math.isclose(radius[1.0], P.info["radius_unscaled"])
    raw = np.abs(P.mutual_weights) / c
    assert 0.4 <= raw.min() and raw.max() <= 0.9 and (P.mutual_weights > 0).any() and (P.mutual_weights < 0).any()
    # a PSI dataset is its paired M dataset plus the reverse arcs
    dm = G.dataset(m_cell, M, parts, inputs, latent=True)
    dp = G.dataset(psi_cell, P, parts, inputs, latent=True)
    d0 = G.dataset(psi_cell, replace(P, mutual_weights=1e-12 * P.mutual_weights), parts, inputs, latent=True)
    for a, b in ((dm.cell_type, dp.cell_type), (dm.scores, dp.scores), (dm.library, dp.library)):
        assert np.array_equal(a, b)
    assert np.abs(dm.latent - d0.latent).max() < 1e-4 and np.abs(dm.latent[:, :100] - dp.latent[:, :100]).max() > 0.05
    # weights so large that no positive c gives radius <= 0.8: the reverse arcs are removed and flagged
    rev, w_rev, info = G.mutual_arcs(M.arcs, 1000 * M.weights, 100, 0.3, f"{T}.psi.zero")
    assert info["c"] == 0 and info["c_zero"] and len(rev) == len(w_rev) == 0 and info["n_mutual"] == 45
    assert info["radius"] == 0 and info["radius_unscaled"] > 0.8


def test_spectral_radius_against_dense_eigenvalues():
    g = common.rng(f"{T}.radius")
    for _ in range(10):
        b = np.triu(g.uniform(-1, 1, (15, 15)) * (g.random((15, 15)) < 0.2), 1)
        assert G.spectral_radius(b) == 0                                # acyclic
        b[g.integers(8, 15, 4), g.integers(0, 8, 4)] = g.uniform(0.4, 0.9, 4)
        assert math.isclose(G.spectral_radius(b), np.abs(np.linalg.eigvals(b)).max(), rel_tol=1e-6, abs_tol=1e-6)


# ----------------------------------------------------------------------------- the latent model
def small_params(n_tf=6, n_target=9, k0=2, mutual=False, label="small"):
    g = common.rng(f"{T}.{label}")
    p = n_tf + n_target
    order = np.argsort(g.permutation(n_tf))
    pairs = [(a, b) for a in range(n_tf) for b in range(p) if (b >= n_tf and g.random() < 0.3)
             or (b < n_tf and order[a] < order[b] and g.random() < 0.6)]
    arcs = np.array(sorted(pairs), dtype=np.int32)
    tt = arcs[arcs[:, 1] < n_tf]
    rev = tt[:3, ::-1].copy() if mutual else np.zeros((0, 2), dtype=np.int32)
    lam = np.zeros((p, k0))
    if k0:
        genes = np.flatnonzero(g.random(p) < 0.6)
        lam[genes, g.integers(0, k0, len(genes))] = g.uniform(0.3, 0.8, len(genes))
    return G.Params(n_tf=n_tf, p=p, order=order, propensity=None, arcs=arcs, weights=G.draw_weights(g, len(arcs)),
                    mutual=rev, mutual_weights=0.5 * G.draw_weights(g, len(rev)), loadings=lam,
                    detection=g.uniform(0.2, 0.7, p), info={})


def weight_matrix(P) -> np.ndarray:
    b = np.zeros((P.p, P.p))
    b[P.arcs[:, 0], P.arcs[:, 1]] = P.weights
    b[P.mutual[:, 0], P.mutual[:, 1]] = P.mutual_weights
    return b


@pytest.mark.parametrize("mutual", [False, True])
def test_latent_solve_equals_a_dense_solve(mutual):
    P = small_params(mutual=mutual)
    u = common.rng(f"{T}.solve").standard_normal((40, P.p))
    want = np.linalg.solve(np.eye(P.p) - weight_matrix(P).T, u.T).T    # (I - B') x = u, cell by cell
    got = G.solve_latent(u, P)
    assert got.dtype == np.float32 and np.abs(got - want).max() < 2e-5 * max(1.0, np.abs(want).max())
    assert np.abs(want - u).max() > 0.5 and (not mutual or np.abs(np.linalg.eigvals(weight_matrix(P))).max() > 0.1)


@pytest.mark.parametrize("mutual", [False, True])
def test_o1_dataset_rebuilt_from_its_streams(mutual):
    P, n = small_params(mutual=mutual), 3000
    cell, parts = make_cell(n=n, n_tf=6, n_target=9, n_types=3, obs="O1"), make_parts("o1")
    ds = G.dataset(cell, P, parts, make_inputs())
    counts = G.type_counts(n, 3)
    cell_type = np.repeat(np.arange(3), counts)[common.rng(parts.cells).permutation(n)]
    f = 0.5 * common.rng(parts.programs).standard_normal((n, 2))
    f[cell_type == 0, 0] += 2.0                                         # mu_c = 2 e_c; the last type has mean 0
    f[cell_type == 1, 1] += 2.0
    eps = common.rng(parts.latent).standard_normal((n, P.p), dtype=np.float32)
    x = np.linalg.solve(np.eye(P.p) - weight_matrix(P).T, (f @ P.loadings.T + eps).T).T
    x = (x - x.mean(axis=0)) / x.std(axis=0)                            # divisor n
    assert np.array_equal(ds.cell_type, cell_type) and ds.type_counts.tolist() == counts.tolist()
    assert np.allclose(ds.scores, f) and ds.X.dtype == np.float32 and np.abs(ds.X - x).max() < 1e-4
    assert ds.counts is None and ds.library is None and ds.alpha is None and ds.donor is None and ds.block is None
    x64 = ds.X.astype(np.float64)
    assert np.abs(x64.mean(axis=0)).max() < 1e-6 and np.abs(x64.var(axis=0) - 1).max() < 1e-5


def test_sample_correlation_against_the_population_value():
    P, n = small_params(n_tf=7, n_target=13, k0=2, label="population"), 60_000
    cell = make_cell(n=n, n_tf=7, n_target=13, n_types=3, obs="O1")
    ds = G.dataset(cell, P, make_parts("population"), make_inputs())
    share = G.type_counts(n, 3) / n
    mu = np.array([[2.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
    centred = mu - share @ mu
    cov_f = 0.25 * np.eye(2) + (centred * share[:, None]).T @ centred  # within types plus between types
    a = np.linalg.inv(np.eye(P.p) - weight_matrix(P).T)
    cov = a @ (P.loadings @ cov_f @ P.loadings.T + np.eye(P.p)) @ a.T
    want = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    got = np.corrcoef(ds.X.T)
    assert np.abs(got - want).max() < 5 / n ** 0.5 and np.abs(want - np.eye(P.p)).max() > 0.3


# ----------------------------------------------------------------------------- observation O2
def test_o2_detection_library_counts_and_normalisation():
    inputs, n = make_inputs(), 1500
    cell, parts = make_cell(n=n, n_tf=20, n_target=300, n_types=4), make_parts("o2")
    P = G.parameters(cell, parts, inputs)
    ds = G.dataset(cell, P, parts, inputs, latent=True)
    lib = 5000.0 * np.exp(0.67 * common.rng(parts.library).standard_normal(n))
    assert np.allclose(ds.library, lib, rtol=1e-12) and ds.info["alpha_low"] == ds.info["alpha_high"] == 0
    x = ds.latent.astype(np.float64)
    mu = lib[:, None] * np.exp(ds.alpha + 0.7 * x)
    assert np.abs((1 - (3 / (3 + mu)) ** 3).mean(axis=0) - P.detection).max() < 1e-10       # the detection equation
    step = x * 0.7                                                      # the counts, replayed from their stream
    step += ds.alpha
    prob = 3.0 / (np.exp(step) * lib[:, None] + 3.0)
    assert np.array_equal(ds.counts, common.rng(parts.counts).negative_binomial(3.0, prob))
    assert ds.counts.dtype == np.int32 and ds.counts.min() == 0
    want = np.log1p(1e4 * ds.counts / ds.counts.sum(axis=1, keepdims=True))
    assert ds.X.dtype == np.float32 and np.allclose(ds.X, want, rtol=1e-6, atol=1e-7) and ds.info["zero_cells"] == 0
    assert np.array_equal(ds.X == 0, ds.counts == 0)
    # the law of the counts: mean mu, variance mu + mu^2 / 3, zeros at the assigned detection
    assert abs(((ds.counts - mu) ** 2 / (mu + mu ** 2 / 3)).mean() - 1) < 0.02
    z = ((ds.counts > 0).mean(axis=0) - P.detection) / np.sqrt(P.detection * (1 - P.detection) / n)
    assert abs(z.mean()) < 4 / 320 ** 0.5 and np.abs(z).max() < 5
    assert stats.nbinom(3, 3 / (3 + 2.5)).mean() == pytest.approx(2.5)
    # targets that no alpha of the bracket reaches take its ends and are counted
    det = P.detection.copy()
    det[[0, 5]] = 1.0, 0.0
    de = G.dataset(cell, replace(P, detection=det), parts, inputs)
    assert (de.info["alpha_high"], de.info["alpha_low"]) == (1, 1) and de.info["alpha_end_genes"].tolist() == [0, 5]
    assert de.alpha[0] == G.ALPHA_HIGH and de.alpha[5] == G.ALPHA_LOW and not de.counts[:, 5].any()
    assert np.allclose(np.delete(de.alpha, [0, 5]), np.delete(ds.alpha, [0, 5]))


@pytest.mark.parametrize("arm", ["M", "A"])
def test_o2_at_the_ends_of_the_real_pools_and_libraries(arm):
    """Assigned detections that include the smallest and the largest value of the real pools (0.0037 and 0.9958)
    with the widest libraries: log-SD 0.673 (arm M, pooled) and a within-state log-SD of 1.1 (arm A)."""
    inputs, n, ends = make_inputs(), 2000, [0.0037, 0.9958]
    inputs.det_tf = np.array(ends + [0.02, 0.3, 0.907])
    inputs.det_target = np.array(ends + np.linspace(0.01, 0.99, 9).tolist())
    inputs.L, inputs.sigma_l = 5125.0, 0.673
    inputs.L_c, inputs.sigma_within = np.array([3074.0, 4168.0, 10543.0]), np.full(3, 1.1)
    kind = dict(n_types=4) if arm == "M" else dict(arm="A", n_types=3, k_extra=1)
    cell, parts = make_cell(n=n, n_tf=30, n_target=400, phi=0.5, **kind), make_parts(f"ends{arm}")
    P = G.parameters(cell, parts, inputs)
    assert set(ends) <= set(P.detection[:30]) and set(ends) <= set(P.detection[30:])       # both ends are assigned
    ds = G.dataset(cell, P, parts, inputs, latent=True)
    log_lib = np.log(ds.library)
    if arm == "M":
        assert abs(log_lib.std() - 0.673) < 0.04
    else:                                                               # SD 1.1 within a state, times the donor factor
        g = common.rng(parts.donors)
        g.standard_normal((4, 2))                                       # the offsets come first
        factor = np.exp(G.DONOR_LIBRARY_LOG_SD * g.standard_normal(4))
        within = log_lib - np.log(inputs.L_c[ds.cell_type])
        assert np.allclose(within, 1.1 * common.rng(parts.library).standard_normal(n) + np.log(factor)[ds.donor])
        assert within.std() > 1.05
    x = ds.latent.astype(np.float64)
    mu = ds.library[:, None] * np.exp(ds.alpha + G.SLOPE * x)
    residual = np.abs((1 - (G.NB_SIZE / (G.NB_SIZE + mu)) ** G.NB_SIZE).mean(axis=0) - P.detection)
    assert residual.max() < 1e-9                                        # the detection equation, every gene
    assert ds.info["alpha_low"] == ds.info["alpha_high"] == 0 and len(ds.info["alpha_end_genes"]) == 0
    assert G.ALPHA_LOW < ds.alpha.min() and ds.alpha.max() < G.ALPHA_HIGH and ds.info["alpha_iterations"] < 20
    assert all(np.isfinite(a).all() for a in (ds.X, ds.alpha, ds.library, ds.latent, ds.scores))
    step = x * G.SLOPE                                                  # the counts in int64: no value lost in int32
    step += ds.alpha
    prob = G.NB_SIZE / (np.exp(step) * ds.library[:, None] + G.NB_SIZE)
    assert np.array_equal(ds.counts, common.rng(parts.counts).negative_binomial(G.NB_SIZE, prob))
    assert ds.counts.min() == 0 and ds.X.min() == 0 and np.array_equal(ds.X == 0, ds.counts == 0)
    empty = ds.counts.sum(axis=1) == 0
    assert ds.info["zero_cells"] == empty.sum() and not ds.X[empty].any()
    found = (ds.counts > 0).mean(axis=0)
    z = (found - P.detection) / np.sqrt(P.detection * (1 - P.detection) / n)
    assert np.abs(z).max() < 5
    assert found[P.detection == 0.9958].min() > 0.98 and found[P.detection == 0.0037].max() < 0.02


def test_detection_kernel_takes_the_size_of_the_counts():
    from sagmb.sim.motifs import inputs as real_inputs
    assert G.DONOR_LIBRARY_LOG_SD is real_inputs.DONOR_LIBRARY_LOG_SD and G.DONOR_LIBRARY_LOG_SD == 0.2
    assert G.NB_SIZE == 3 and not hasattr(G, "DONOR_LIB_SD")
    g = common.rng(f"{T}.detect")
    c, ea = np.exp(g.normal(0.0, 1.5, 500)), 0.37
    t = 1 / (1 + c * ea)
    for size in (G.NB_SIZE, 1.0, 4.0, 2.5):                             # whole sizes by products, others by a power
        value, slope = G._detect(c, ea, size)
        assert math.isclose(value, 1 - (t ** size).mean(), rel_tol=1e-13)
        assert math.isclose(slope, (size * (1 - t) * t ** size).mean(), rel_tol=1e-13)
    cube = t * t * t                                                    # size 3: the same products as before
    assert G._detect(c, ea, 3.0)[0] == 1.0 - sum(cube.tolist()) / 500
    x, lib = g.standard_normal((500, 40)).astype(np.float32), 5000 * np.exp(0.7 * g.standard_normal(500))
    det = g.uniform(0.01, 0.99, 40)
    for size in (G.NB_SIZE, 5.0, 1.5):                                  # the root solves the equation of its size
        alpha, end, _ = G._alpha(x, lib, det, G.ALPHA_LOW, G.ALPHA_HIGH, G.ALPHA_TOL, G.ALPHA_ITER, G.SLOPE, size)
        mu = lib[:, None] * np.exp(alpha + G.SLOPE * x.astype(np.float64))
        assert np.abs((1 - (size / (size + mu)) ** size).mean(axis=0) - det).max() < 1e-10 and not end.any()


def test_log_normalisation_keeps_a_row_of_zeros():
    y = np.array([[0, 3, 1], [0, 0, 0], [5, 0, 0]], dtype=np.int64)
    out = np.full(y.shape, np.nan, dtype=np.float32)
    assert G._log_normalise(y, out, 1e4) == 1
    assert np.allclose(out, [[0, np.log1p(7500), np.log1p(2500)], [0, 0, 0], [np.log1p(1e4), 0, 0]])


# ----------------------------------------------------------------------------- arm A
def test_arm_a_composition_donors_blocks_and_libraries():
    inputs = make_inputs()
    cell = make_cell(arm="A", n=850, n_tf=20, n_target=300, n_types=3, k_extra=2)
    parts = make_parts("armA")
    P = G.parameters(cell, parts, inputs)
    assert P.loadings.shape == (320, 4)
    for n in (None, 400):
        ds = G.dataset(cell, P, parts, inputs, n=n)
        n = n or 850
        comp = inputs.composition(n)
        got = np.zeros_like(comp)
        np.add.at(got, (ds.donor, ds.cell_type), 1)
        assert np.array_equal(got, comp) and ds.type_counts.tolist() == comp.sum(axis=0).tolist() and len(ds.X) == n
        assert np.array_equal(ds.block, ds.donor * 3 + ds.cell_type)
        perm = common.rng(parts.cells).permutation(n)
        assert np.array_equal(ds.donor, np.repeat(np.repeat(np.arange(4), 3), comp.ravel())[perm])
        assert np.array_equal(ds.cell_type, np.repeat(np.tile(np.arange(3), 4), comp.ravel())[perm])
        g = common.rng(parts.donors)                                    # offsets first, then the library factors
        offsets, factor = 0.3 * g.standard_normal((4, 2)), np.exp(0.2 * g.standard_normal(4))
        g = common.rng(parts.programs)
        f = np.hstack([0.5 * g.standard_normal((n, 2)), g.standard_normal((n, 2))])
        f[:, :2] += offsets[ds.donor] + 2.0 * (ds.cell_type[:, None] == np.arange(2))
        assert np.allclose(ds.scores, f)
        z = common.rng(parts.library).standard_normal(n)
        lib = inputs.L_c[ds.cell_type] * np.exp(inputs.sigma_within[ds.cell_type] * z) * factor[ds.donor]
        assert np.allclose(ds.library, lib, rtol=1e-12)


# ----------------------------------------------------------------------------- streams
def test_same_labels_same_dataset_whatever_was_drawn_before(monkeypatch):
    inputs = make_inputs()
    cell, parts = make_cell(n=700, n_tf=20, n_target=300, phi=0.5), make_parts("streams")
    first = G.dataset(cell, G.parameters(cell, parts, inputs), parts, inputs)
    other = make_cell(n=300, n_tf=20, n_target=300, phi=1.0, n_types=9)
    G.dataset(other, G.parameters(other, make_parts("elsewhere"), inputs), make_parts("elsewhere"), inputs)
    np.random.seed(1)
    P = G.parameters(cell, parts, inputs)
    again = G.dataset(cell, P, parts, inputs)
    assert np.array_equal(first.X, again.X) and np.array_equal(first.counts, again.counts)
    monkeypatch.setattr(G, "CHUNK", 13 * P.p)                           # blocks of 13 rows: the same dataset
    blocks = G.dataset(cell, P, parts, inputs, counts=False)
    assert blocks.counts is None and np.array_equal(first.X, blocks.X)
    kept = G.dataset(cell, P, parts, inputs, latent=True)
    assert np.array_equal(first.X, kept.X) and kept.latent is not kept.X and abs(kept.latent.mean()) < 1e-6
    moved = G.dataset(cell, P, make_parts("streams", counts="streams.other"), inputs)
    assert not np.array_equal(first.counts, moved.counts) and np.array_equal(first.alpha, moved.alpha)


# ----------------------------------------------------------------------------- the N5 replicate
def test_n5_replicate_rewires_with_weights_and_draws_from_one_stream():
    inputs, n, n_tf, n_target = make_inputs(), 400, 20, 300
    cell, parts = make_cell(n=n, n_tf=n_tf, n_target=n_target, phi=0.5), make_parts("n5")
    P = G.parameters(cell, parts, inputs)
    label = f"{T}.n5.rep0003"
    ds = G.n5_dataset(cell, P, parts, label, inputs)
    arcs, n_arcs, p = ds.info["arcs"], len(P.arcs), n_tf + n_target
    gen = common.rng(label)                                             # the one stream, in its order
    want, accepted, w = chain_reference(P.arcs, P.order, n_tf, gen.integers(0, n_arcs, size=(200 * n_arcs, 2)),
                                        P.weights)
    assert arcs.tolist() == [list(a) for a in want] and ds.info["accepted"] == accepted > n_arcs
    assert all(w[tuple(a)] == ds.info["weights"][k] for k, a in enumerate(arcs.tolist()))
    assert np.array_equal(np.sort(ds.info["weights"]), np.sort(P.weights))
    for a, b in zip(degrees(arcs, n_tf, p), degrees(P.arcs, n_tf, p)):
        assert np.array_equal(a, b)
    tt = arcs[:, 1] < n_tf
    assert np.all(P.order[arcs[tt, 0]] < P.order[arcs[tt, 1]]) and ds.info["F"] == ffl_brute(arcs.tolist())
    assert len({tuple(a) for a in arcs.tolist()} & {tuple(a) for a in P.arcs.tolist()}) < 0.5 * n_arcs
    cell_type = np.repeat(np.arange(4), G.type_counts(n, 4))[gen.permutation(n)]
    f = 0.5 * gen.standard_normal((n, 3)) + 2.0 * (cell_type[:, None] == np.arange(3))
    lib = 5000.0 * np.exp(0.67 * gen.standard_normal(n))
    eps = gen.standard_normal((n, p), dtype=np.float32)
    assert np.array_equal(ds.cell_type, cell_type) and np.allclose(ds.scores, f) and np.allclose(ds.library, lib)
    b = np.zeros((p, p))
    b[arcs[:, 0], arcs[:, 1]] = P.weights
    x = np.linalg.solve(np.eye(p) - b.T, (f @ P.loadings.T + eps).T).T
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    again = G.n5_dataset(cell, P, None, label, inputs, latent=True)
    assert np.abs(again.latent - x).max() < 2e-4 and np.array_equal(again.X, ds.X)
    mu = lib[:, None] * np.exp(again.alpha + 0.7 * again.latent.astype(np.float64))
    assert np.abs((1 - (3 / (3 + mu)) ** 3).mean(axis=0) - P.detection).max() < 1e-10       # the true detections
    other = G.n5_dataset(cell, P, parts, f"{T}.n5.rep0004", inputs)
    assert not np.array_equal(other.info["arcs"], arcs) and not np.array_equal(other.X, ds.X)
    with pytest.raises(ValueError):
        G.n5_dataset(cell, replace(P, mutual=np.array([[1, 0]]), mutual_weights=np.array([0.1])), parts, label, inputs)


# ----------------------------------------------------------------------------- the real design and inputs
def test_small_datasets_through_the_real_design_and_synthetic_inputs():
    D = pytest.importorskip("sagmb.sim.motifs.design")
    I = pytest.importorskip("sagmb.sim.motifs.inputs")
    inputs = I.synthetic()
    par = {}
    for name in ("k03_phi000", "k03_phi100", "k08_phi100"):            # one base draw per rep, shared across phi
        cell = D.cell("M", name)
        par[name] = G.parameters(cell, D.parts(cell, "rep", 2), inputs)
    for a, b in zip(degrees(par["k03_phi000"].arcs, 100, 1100), degrees(par["k03_phi100"].arcs, 100, 1100)):
        assert np.array_equal(a, b)
    assert np.array_equal(par["k03_phi100"].arcs, par["k08_phi100"].arcs)                   # G* shared across k0
    assert np.array_equal(par["k03_phi100"].weights, par["k08_phi100"].weights)
    assert par["k08_phi100"].loadings.shape == (1100, 8) and par["k03_phi000"].info["Fbar_0"] > 0
    psi = D.cell("PSI", "psi030")
    P = G.parameters(psi, D.parts(psi, "rep", 2), inputs)
    assert np.array_equal(P.arcs, par["k03_phi000"].arcs) and np.array_equal(P.weights, par["k03_phi000"].weights)
    assert len(P.mutual) == 45 and P.info["radius"] <= 0.8
    cell = replace(D.cell("M", "k03_phi100"), n=300)
    ds = G.dataset(cell, par["k03_phi100"], D.parts(cell, "rep", 2), inputs)
    assert ds.X.shape == (300, 1100) and ds.type_counts.sum() == 300 and ds.donor is None
    n5 = G.n5_dataset(cell, par["k03_phi100"], D.parts(cell, "rep", 2), D.dataset_label(cell, "rep", 2) + ".n5.rep0000",
                      inputs)
    assert n5.X.shape == (300, 1100) and n5.info["F"] < par["k03_phi100"].info["F"]
    arm_a = replace(D.cell("A", "A2"), n=500)
    parts = D.parts(arm_a, "rep", 0)
    PA = G.parameters(arm_a, parts, inputs)
    da = G.dataset(arm_a, PA, parts, inputs)
    assert PA.loadings.shape == (2200, 29) and PA.arcs.shape == (0, 2) and da.X.shape == (500, 2200)
    assert da.scores.shape == (500, 29) and len(da.type_counts) == 10 and da.donor.max() < 20
    assert np.array_equal(da.type_counts, inputs.composition(500).sum(axis=0))
    truth = G.dataset(arm_a, PA, D.parts(arm_a, "truth_big", j=0), inputs, n=1200, counts=False)
    assert truth.X.shape == (1200, 2200) and truth.counts is None and not np.array_equal(truth.X[:500], da.X)
