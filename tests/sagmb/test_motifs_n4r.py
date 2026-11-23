"""Tests of ``sagmb.motifs.n4r``: the swap chain against a pure-Python reference on the same seed and what it
keeps, the residual model against a dense solve, the variance floor in closed form, the secant calibration on
closed forms and on pilots with a known factor, the TF x V bridge against the full bridge, the observed residual
graph against a brute-force ranking, the graphs without TF -> TF arcs, and a replicate against its parts."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest
from scipy import stats
from scipy.special import ndtri

from sagmb import common
from sagmb.motifs import copula, graph, n4, n4r
from sagmb.motifs.streams import Streams

MASK = (1 << 64) - 1
STREAMS = Streams("sim.motifs.test.rep000")


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------


class Gen:
    """splitmix64 in Python integers with the bounded draw of the kernels."""

    def __init__(self, seed: int):
        self.s = seed & MASK

    def word(self) -> int:
        self.s = (self.s + 0x9E3779B97F4A7C15) & MASK
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def below(self, n: int) -> int:
        while True:
            m = (self.word() >> 32) * n
            if (m & 0xFFFFFFFF) >= (1 << 32) % n:
                return m >> 32


def random_edges(seed: int, n_tf: int, p: int, k: int) -> np.ndarray:
    pairs = [(a, b) for a in range(n_tf) for b in range(a + 1, p)]
    idx = np.random.default_rng(seed).permutation(len(pairs))[:k]
    return np.array([pairs[i] for i in idx], dtype=np.int32)


def random_order(seed: int, n_tf: int) -> np.ndarray:
    order = np.empty(n_tf, dtype=np.int64)
    order[np.random.default_rng(seed).permutation(n_tf)] = np.arange(n_tf)
    return order


def ref_chain(arcs, k_tt: int, order, seed: int, attempts: int):
    """The swap chain on Python lists and a set; returns the rows and the number of accepted swaps."""
    rows = [[int(u), int(v)] for u, v in arcs]
    present = {tuple(r) for r in rows}
    gen, acc, k = Gen(seed), 0, len(rows)
    for _ in range(attempts):
        i = gen.below(k)
        j = gen.below(k_tt) if i < k_tt else k_tt + gen.below(k - k_tt)
        if i == j:
            continue
        (u1, v1), (u2, v2) = rows[i], rows[j]
        if (u1, v2) in present or (u2, v1) in present:
            continue
        if i < k_tt and (order[u1] >= order[v2] or order[u2] >= order[v1]):
            continue
        present -= {(u1, v1), (u2, v2)}
        present |= {(u1, v2), (u2, v1)}
        rows[i][1], rows[j][1] = v2, v1
        acc += 1
    return np.array(rows, dtype=np.int32), acc


def dense(model: n4r.Sem, p: int) -> tuple[np.ndarray, np.ndarray]:
    """``(B, Cov)``: B[a, j] = the coefficient of the arc a -> j and (I - B')^-1 Omega (I - B)^-1."""
    B = np.zeros((p, p))
    B[model.src, model.dst] = model.b
    inv = np.linalg.inv(np.eye(p) - B)
    return B, inv.T @ np.diag(model.omega) @ inv


def make_case(seed: int = 0, n: int = 1500, n_tf: int = 10, p: int = 50, k: int = 2):
    """Zero-inflated data from k programs and direct TF effects, with its fitted model and tie keys."""
    g = np.random.default_rng(seed)
    lam0 = g.uniform(-0.6, 0.6, (p, k)) * (g.random((p, k)) < 0.5)
    Z = g.standard_normal((n, k)) @ lam0.T + g.standard_normal((n, p))
    for _ in range(4 * n_tf):
        a, b = g.integers(n_tf), g.integers(n_tf, p)
        Z[:, b] += g.choice([-0.5, 0.5]) * Z[:, a]
    Z = (Z - Z.mean(axis=0)) / Z.std(axis=0)
    X = np.where(Z > ndtri(g.uniform(0.2, 0.8, p)), np.exp(Z), 0.0).astype(np.float32)
    return n4.fit(X, k), graph.tie_keys(STREAMS.tie_key(), n_tf, p)


def strong_model(seed: int, n: int, n_tf: int, p: int, K: int) -> n4.Model:
    """A model written by hand: one program and exactly K residual correlations of size 0.3 to 0.6."""
    g = np.random.default_rng(seed)
    lam = g.uniform(-0.5, 0.5, (p, 1))
    psi = 1 - (lam ** 2).sum(axis=1)
    a, b = graph.pair_arrays(n_tf, p)
    pick = g.permutation(len(a))[:K]
    r = np.zeros((p, p))
    r[a[pick], b[pick]] = r[b[pick], a[pick]] = g.uniform(0.3, 0.6, K) * g.choice([-1, 1], K)
    rho = lam @ lam.T + r * np.sqrt(np.outer(psi, psi))
    np.fill_diagonal(rho, 1.0)
    return n4.Model(rho.astype(np.float32), g.uniform(0.2, 0.6, p), lam, psi, 1, n, {})


def data_of(Z: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """The zero-inflated data of latent values, in float64: 0 where z <= q_j, z - q_j (positive, in the order of
    z) elsewhere."""
    q = ndtri(np.asarray(pi, dtype=np.float64))
    return np.where(Z > q, Z.astype(np.float64) - np.where(np.isfinite(q), q, -50.0), 0.0)


@pytest.fixture(scope="module")
def case():
    model, keys = make_case()
    n_tf, K = 10, 60
    return model, keys, n_tf, K, n4r.prepare(model, n_tf, K, STREAMS, keys)


@pytest.fixture(scope="module")
def strong():
    n_tf, p, K = 8, 40, 30
    model = strong_model(1, 2000, n_tf, p, K)
    keys = graph.tie_keys(STREAMS.tie_key(), n_tf, p)
    plan = n4r.prepare(model, n_tf, K, STREAMS, keys)
    pilots = n4r.Pilots(model, n_tf, K, keys, plan.arcs, plan.k_tt, plan.order, plan.pool, STREAMS)
    return model, keys, n_tf, K, plan, pilots


# ----------------------------------------------------------------------------
# Orientation and the swap chain
# ----------------------------------------------------------------------------


def test_order_and_orientation():
    n_tf, p = 9, 30
    label = STREAMS.n4r_order()
    order = n4r.draw_order(label, n_tf)
    assert np.array_equal(np.argsort(order), common.rng(label).permutation(n_tf))     # the TF at each place
    edges = random_edges(1, n_tf, p, 70)
    arcs, k_tt = n4r.orient(edges, order, n_tf)
    assert k_tt == int((edges[:, 1] < n_tf).sum()) and 0 < k_tt < len(arcs)
    assert {frozenset(r) for r in arcs.tolist()} == {frozenset(r) for r in edges.tolist()}
    tt, tn = arcs[:k_tt], arcs[k_tt:]
    assert (tt < n_tf).all() and (order[tt[:, 0]] < order[tt[:, 1]]).all()
    assert (tn[:, 0] < n_tf).all() and (tn[:, 1] >= n_tf).all()
    for block in (tt, tn):
        assert block.tolist() == sorted(block.tolist())


@pytest.mark.parametrize("seed, n_tf, p, k", [(0, 8, 30, 60), (1, 12, 20, 90), (2, 5, 40, 50)])
def test_chain_matches_reference_and_keeps_degrees(seed, n_tf, p, k):
    order = random_order(seed, n_tf)
    arcs, k_tt = n4r.orient(random_edges(seed, n_tf, p, k), order, n_tf)
    label = f"test.n4r.chain.{seed}"
    out, accept = n4r.rewire(arcs, k_tt, order, n_tf, p, label)
    ref, acc = ref_chain(arcs, k_tt, order, common.seed_for(label), 100 * k)
    assert np.array_equal(out, ref) and accept == acc / (100 * k) and acc > 0
    assert not np.array_equal(out, arcs)
    assert np.array_equal(out[:, 0], arcs[:, 0])                                     # a row keeps its source
    assert len({tuple(r) for r in out.tolist()}) == k                                 # no duplicate arc
    tt, tn = out[:k_tt], out[k_tt:]
    assert (tt < n_tf).all() and (order[tt[:, 0]] < order[tt[:, 1]]).all()            # acyclic along pi_R
    assert (tn[:, 1] >= n_tf).all()
    for new, old in ((tt, arcs[:k_tt]), (tn, arcs[k_tt:])):                           # degrees within each block
        for col in (0, 1):
            assert np.array_equal(np.bincount(new[:, col], minlength=p), np.bincount(old[:, col], minlength=p))
    again, _ = n4r.rewire(arcs, k_tt, order, n_tf, p, label)
    other, _ = n4r.rewire(arcs, k_tt, order, n_tf, p, label + ".x")
    assert np.array_equal(again, out) and not np.array_equal(other, out)
    assert np.array_equal(n4r.rewire(arcs, k_tt, order, n_tf, p, label, factor=0)[0], arcs)


def test_chain_is_uniform_on_the_graphs_it_reaches():
    n_tf, p, order = 4, 7, np.array([1, 0, 3, 2])
    edges = np.array([[0, 1], [1, 3], [0, 2], [2, 3], [0, 4], [0, 5], [1, 5], [2, 6], [3, 4], [3, 6]])
    arcs, k_tt = n4r.orient(edges, order, n_tf)
    start = (frozenset(map(tuple, arcs[:k_tt].tolist())), frozenset(map(tuple, arcs[k_tt:].tolist())))
    seen, todo = {start}, [start]
    while todo:                                           # every graph that single swaps reach, by enumeration
        blocks = todo.pop()
        for i, block in enumerate(blocks):
            for u1, v1 in block:
                for u2, v2 in block:
                    if (u1, v1) == (u2, v2) or (u1, v2) in block or (u2, v1) in block:
                        continue
                    if i == 0 and (order[u1] >= order[v2] or order[u2] >= order[v1]):
                        continue
                    new = (block - {(u1, v1), (u2, v2)}) | {(u1, v2), (u2, v1)}
                    state = (new, blocks[1]) if i == 0 else (blocks[0], new)
                    if state not in seen:
                        seen.add(state)
                        todo.append(state)
    graphs = {tt | tn for tt, tn in seen}
    assert len(graphs) == 30 and len({tt for tt, _ in seen}) > 1
    n = 6000
    counts = Counter(frozenset(map(tuple, n4r.rewire(arcs, k_tt, order, n_tf, p, f"test.n4r.uniform.{i}")[0].tolist()))
                     for i in range(n))
    assert set(counts) == graphs
    chi2 = sum((counts[g] - n / 30) ** 2 / (n / 30) for g in graphs)
    assert chi2 < stats.chi2.ppf(0.999, 29)


# ----------------------------------------------------------------------------
# The residual model
# ----------------------------------------------------------------------------


def test_sem_covariance_dense_and_sampled():
    n_tf, p, c = 7, 18, 0.8
    order = random_order(3, n_tf)
    arcs, k_tt = n4r.orient(random_edges(3, n_tf, p, 45), order, n_tf)
    g = np.random.default_rng(3)
    gamma = g.uniform(-0.3, 0.3, len(arcs))
    model = n4r.sem(arcs, gamma, c, order, n_tf, p)
    assert model.n_floor == 0 and k_tt > 3
    B, cov = dense(model, p)
    G = np.zeros((p, p))
    G[arcs[:, 0], arcs[:, 1]] = gamma
    assert np.allclose(B, c * G, atol=1e-15)                              # (I - c G')^-1 Omega (I - c G)^-1
    assert np.allclose(np.diag(cov), 1.0, atol=1e-12)                     # unit variances
    assert np.allclose(model.sigma, cov[:n_tf, :n_tf], atol=1e-12)
    assert np.allclose(model.omega, 1.0 - np.einsum("aj,ab,bj->j", B, cov, B), atol=1e-12)
    assert (model.omega[np.bincount(arcs[:, 1], minlength=p) == 0] == 1.0).all()
    n = 40_000
    E = g.standard_normal((n, p), dtype=np.float32)
    U = n4r.fill(model, E)
    assert U.dtype == np.float32 and U is not E
    solved = (E.astype(np.float64) * np.sqrt(model.omega)) @ np.linalg.inv(np.eye(p) - B)
    assert np.allclose(U, solved, atol=2e-5)
    assert np.abs(np.cov(U, rowvar=False) - cov).max() < 5 / math.sqrt(n)
    assert n4r.fill(model, E, out=E) is E and np.array_equal(E, U)        # in place


def test_floor_scales_incoming_weights():
    n_tf, p = 4, 7
    order = np.array([0, 1, 2, 3])
    # gene 4: three root parents, v = 3 x 0.49 > 0.95; gene 5: v = 0.8, kept; TF 1: v = 0.9801 > 0.95;
    # gene 6: the parents 0 and 1, correlated by sqrt(0.95) after the scaling of TF 1
    arcs = np.array([[0, 4], [2, 4], [3, 4], [2, 5], [3, 5], [0, 1], [0, 6], [1, 6]])
    gamma = np.array([0.7, 0.7, -0.7, math.sqrt(0.4), math.sqrt(0.4), 0.99, 0.5, 0.4])
    model = n4r.sem(arcs, gamma, 1.0, order, n_tf, p)
    assert model.n_floor == 2
    assert model.omega[4] == 0.05 and model.omega[1] == 0.05
    assert np.isclose(model.omega[5], 0.2, atol=1e-15)
    coef = {(int(s), int(d)): b for s, d, b in zip(model.src, model.dst, model.b)}
    f4 = math.sqrt(0.95 / 1.47)
    assert np.allclose([coef[0, 4], coef[2, 4], coef[3, 4]], [0.7 * f4, 0.7 * f4, -0.7 * f4], atol=1e-15)
    assert np.isclose(coef[0, 1], math.sqrt(0.95), atol=1e-15) and np.isclose(coef[2, 5], math.sqrt(0.4))
    assert np.isclose(model.sigma[0, 1], math.sqrt(0.95), atol=1e-15)
    assert np.isclose(model.omega[6], 1 - (0.25 + 0.16 + 2 * 0.5 * 0.4 * math.sqrt(0.95)), atol=1e-14)
    assert np.allclose(np.diag(dense(model, p)[1]), 1.0, atol=1e-12)
    # the common factor enters the variance: the same graph at c = 0.5 has no gene at the floor
    half = n4r.sem(arcs, gamma, 0.5, order, n_tf, p)
    assert half.n_floor == 0 and np.isclose(half.omega[4], 1 - 0.25 * 1.47)
    with pytest.raises(ValueError):
        n4r.sem(np.array([[1, 0]]), np.array([0.3]), 1.0, order, n_tf, p)       # against the order


# ----------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------


def counted(f):
    calls = []

    def g(c):
        calls.append(c)
        return f(c)
    return g, calls


def test_calibrate_closed_forms():
    # linear in log c: the first secant step is the root
    f, calls = counted(lambda c: 0.1 + 0.05 * math.log(c))
    c, ev = n4r.calibrate(f, 0.1 + 0.05 * math.log(0.7))
    assert abs(c - 0.7) < 1e-9 and calls[:2] == [1.0, 0.5] and len(calls) <= 4
    assert [e[0] for e in ev] == calls and all(e[1] == 0.1 + 0.05 * math.log(e[0]) for e in ev)
    # linear in c: the steps of the secant method on x = log c, written out
    f, calls = counted(lambda c: 0.3 * c)
    c, ev = n4r.calibrate(f, 0.24)
    x2 = math.log(0.5) - (0.15 - 0.24) * (math.log(0.5) - 0.0) / (0.15 - 0.30)
    x3 = x2 - (0.3 * math.exp(x2) - 0.24) * (x2 - math.log(0.5)) / (0.3 * math.exp(x2) - 0.15)
    assert np.allclose(calls, [1.0, 0.5, math.exp(x2), math.exp(x3)], rtol=1e-12, atol=0)
    assert c == calls[3] and abs(c - 0.8) < 0.015
    assert c == min(ev, key=lambda e: abs(e[1] - 0.24))[0]
    # a target out of reach: the step is moved to the end of [0.25, 2] and the iteration stops there
    for target, end in ((5.0, 2.0), (-5.0, 0.25)):
        f, calls = counted(math.log)
        c, ev = n4r.calibrate(f, target)
        assert c == end and calls == [1.0, 0.5, end]
    f, calls = counted(lambda c: c)              # a step inside the interval first, then the end
    assert n4r.calibrate(f, 0.01)[0] == 0.25 and len(calls) == 4 and 0.25 < calls[2] < 0.26 and calls[3] == 0.25
    # the secant step lands far from the target: a start value stays the closest
    f, calls = counted(lambda c: c if c in (1.0, 0.5) else 10.0)
    c, ev = n4r.calibrate(f, 0.8)
    assert c == 1.0 and len(calls) <= 4 and all(0.25 <= x <= 2 for x in calls)
    # a flat function has no secant step; a tie keeps the earlier value
    f, calls = counted(lambda c: 0.3)
    assert n4r.calibrate(f, 0.2)[0] == 1.0 and calls == [1.0, 0.5]
    # never more than four evaluations, never outside the interval, the closest evaluated value kept
    for target in (-1.0, 0.0, 0.3, 0.9, 3.0):
        f, calls = counted(lambda c: math.sin(7 * c) + c)
        c, ev = n4r.calibrate(f, target)
        assert len(calls) <= 4 and all(0.25 <= x <= 2 for x in calls) and c in calls
        assert abs(dict(ev)[c] - target) == min(abs(v - target) for _, v in ev)


def test_calibrate_nearly_equal_and_equal_medians():
    """Two consecutive medians that hardly differ give a secant step of thousands in log c, or of 1e15 and more
    when they differ in their last bit: the step is moved to the end its sign names before the exponential.  Two
    equal medians give no step."""
    up, down = math.nextafter(0.5, 1.0), math.nextafter(0.5, 0.0)
    cases = [
        # medians of the evaluated c, target, the evaluations expected, the c kept
        ({1.0: 1.229088, 0.5: 1.210966, 0.25: 1.210989, 2.0: 1.25}, 1.111589, [1.0, 0.5, 0.25, 2.0], 0.5),
        ({1.0: 0.5000, 0.5: 0.4999, 2.0: 0.5002}, 0.9, [1.0, 0.5, 2.0], 2.0),            # a step of +2,772
        ({1.0: 2.6420, 0.5: 2.6424, 2.0: 2.6400}, 1.793, [1.0, 0.5, 2.0], 2.0),          # a step of +1,471
        ({1.0: 0.5000, 0.5: 0.4999, 0.25: 0.4998}, 0.1, [1.0, 0.5, 0.25], 0.25),         # a step of -2,772
        ({1.0: 0.5, 0.5: down, 2.0: 0.7, 0.25: 0.7}, 0.9, [1.0, 0.5, 2.0], 2.0),         # one bit apart: +5.0e15
        ({1.0: 0.5, 0.5: up, 2.0: 0.7, 0.25: 0.7}, 0.9, [1.0, 0.5, 0.25], 0.25),         # one bit apart: -2.5e15
        ({1.0: 0.5, 0.5: 0.5, 2.0: 0.9, 0.25: 0.9}, 0.9, [1.0, 0.5], 1.0),               # equal start medians
        ({1.0: 0.5, 0.5: 0.4, 0.25: 0.4, 2.0: 0.2}, 0.2, [1.0, 0.5, 0.25], 0.5),         # equal after one step
    ]
    for medians, target, expected, kept in cases:
        f, calls = counted(medians.__getitem__)
        c, ev = n4r.calibrate(f, target)
        assert calls == expected and len(calls) <= 4 and c == kept
        assert ev == tuple((x, medians[x]) for x in expected)
        assert abs(medians[c] - target) == min(abs(medians[x] - target) for x in calls)
    # the step of the first case, from its last two points, is far beyond the range of the exponential
    g0, g1 = 1.210966 - 1.111589, 1.210989 - 1.111589
    assert math.log(0.25) - g1 * (math.log(0.25) - math.log(0.5)) / (g1 - g0) > 2000
    # whatever the medians, at most four evaluations inside [0.25, 2] and the closest one kept
    g = np.random.default_rng(11)
    for _ in range(300):
        base, eps = g.uniform(0.1, 3.0), 10.0 ** g.uniform(-17, -1) * g.choice([-1.0, 1.0])
        f, calls = counted(lambda c: base + eps * math.log(c) if g.random() < 0.8 else base)
        target = base + g.choice([-1.0, 1.0]) * g.uniform(0.0, 1.0)
        c, ev = n4r.calibrate(f, target)
        assert 2 <= len(calls) <= 4 and all(0.25 <= x <= 2 for x in calls) and len(set(calls)) == len(calls)
        assert c == min(ev, key=lambda e: abs(e[1] - target))[0]


def test_calibration_recovers_known_factor(strong):
    model, keys, n_tf, K, plan, pilots = strong
    assert len(pilots.pilots) == 3
    for c0 in (0.8, 0.6):
        target = pilots.median(c0)               # data generated from the model itself at a known factor
        f, calls = counted(pilots.median)
        c, ev = n4r.calibrate(f, target)
        assert len(calls) <= 4 and all(0.25 <= x <= 2 for x in calls) and abs(c - c0) < 0.03
        assert c == min(ev, key=lambda e: abs(e[1] - target))[0]
        assert all(m == pilots.median(x) for x, m in ev)                   # the same draws at every evaluation
    grid = [pilots.median(c) for c in (0.25, 0.5, 1.0, 2.0)]
    assert grid == sorted(grid) and grid[3] > 4 * grid[0]                  # the threshold grows with c
    # the model's own residual correlations are exact here, so the calibration returns a factor near 1
    assert plan.target == np.abs(plan.pool).min() and abs(plan.c - 1.0) < 0.1


def test_pilot_draws(case):
    model, keys, n_tf, K, plan = case
    p = len(model.pi)
    pilots = n4r.Pilots(model, n_tf, K, keys, plan.arcs, plan.k_tt, plan.order, plan.pool, STREAMS)
    assert pilots.taus(0.6) == pilots.taus(0.6)
    # the draws belong to the labels: a second set of pilots repeats them, another dataset does not
    again = n4r.Pilots(model, n_tf, K, keys, plan.arcs, plan.k_tt, plan.order, plan.pool, STREAMS)
    other = n4r.Pilots(model, n_tf, K, keys, plan.arcs, plan.k_tt, plan.order, plan.pool, Streams("sim.motifs.x"))
    assert again.taus(0.6) == pilots.taus(0.6) and other.taus(0.6) != pilots.taus(0.6)
    assert len({pilots.tau(j, 0.6) for j in range(3)}) == 3
    # what a pilot draws from its one label, in order: the chain, the weights, F, the normals
    label, pil = STREAMS.n4r_pilot(1), pilots.pilots[1]
    gen = common.rng(label)
    arcs, _ = n4r.rewire(plan.arcs, plan.k_tt, plan.order, n_tf, p, label)
    assert np.array_equal(pil.arcs, arcs)
    assert np.array_equal(pil.weights, plan.pool[gen.integers(0, K, K)])
    assert np.array_equal(pil.F, gen.standard_normal((model.n, model.k), dtype=np.float32))
    assert np.array_equal(pil.E, gen.standard_normal((model.n, p), dtype=np.float32))
    # the latent values of a pilot are those of a replicate with these draws
    U = n4r.fill(n4r.sem(pil.arcs, pil.weights, 0.9, plan.order, n_tf, p), pil.E)
    assert np.array_equal(pilots.latent(1, 0.9), n4.latent_values(model, pil.F, U)[0])


def test_pilot_threshold_from_its_data(case):
    """The threshold of a pilot is the K-th largest |r^U| of the full bridged latent correlation of its data."""
    model, keys, n_tf, K, plan = case
    pilots = n4r.Pilots(model, n_tf, K, keys, plan.arcs, plan.k_tt, plan.order, plan.pool, STREAMS)
    X = data_of(pilots.latent(0, 0.9), model.pi)
    assert not graph.constant_genes(X).any()
    r = np.abs(copula.resid_corr(copula.latent(X).rho, model.lam, model.psi))[:n_tf]
    a, b = graph.pair_arrays(n_tf, len(model.pi))
    assert np.isclose(pilots.tau(0, 0.9), np.sort(r[a, b])[-K], atol=2e-5)


def test_plan(case):
    model, keys, n_tf, K, plan = case
    cs = [e[0] for e in plan.evaluations]
    assert cs[:2] == [1.0, 0.5] and 2 <= len(cs) <= 4 and all(0.25 <= c <= 2 for c in cs)
    assert plan.c == min(plan.evaluations, key=lambda e: abs(e[1] - plan.target))[0]
    assert [float(np.median(t)) for t in plan.pilot_taus] == [e[1] for e in plan.evaluations]
    assert all(len(t) == 3 for t in plan.pilot_taus)
    assert not plan.nott and len(plan.edges) == len(plan.arcs) == len(plan.pool) == K
    assert np.array_equal(plan.order, n4r.draw_order(STREAMS.n4r_order(), n_tf))
    arcs, k_tt = n4r.orient(plan.edges, plan.order, n_tf)
    assert np.array_equal(arcs, plan.arcs) and k_tt == plan.k_tt
    again = n4r.prepare(model, n_tf, K, STREAMS, keys)
    assert again.c == plan.c and again.evaluations == plan.evaluations and np.array_equal(again.arcs, plan.arcs)


# ----------------------------------------------------------------------------
# The TF x V bridge and the observed residual graph
# ----------------------------------------------------------------------------


def test_bridge_block_equals_full_bridge():
    g = np.random.default_rng(5)
    n, n_tf, p = 400, 9, 40
    pi0 = np.concatenate(([0.0, 0.3, 0.999, 0.97], g.uniform(0.05, 0.99, p - 4)))
    Z = g.standard_normal((n, 3)) @ g.uniform(-0.8, 0.8, (3, p)) + g.standard_normal((n, p))
    Z = (Z / Z.std(axis=0)).astype(np.float32)
    Z[:30, 5] = Z[30:60, 5]                                                # equal values
    pi0[7] = 1.0                                                           # a gene without a nonzero cell
    X = data_of(Z, pi0)
    pi = copula.zero_fractions(X)
    W = copula.normal_scores(X)
    scores_block, n_zero = n4r.zero_block_scores(Z, pi0)
    assert np.array_equal(scores_block, W) and np.array_equal(n_zero, (X == 0).sum(axis=0))
    assert n_zero[0] == 0 and n_zero[7] == n
    RW = copula.normal_corr(W)
    full = copula.bridge_invert(RW, pi)
    block = n4r.bridge_block(RW[:n_tf], pi)
    assert block.dtype == np.float32 and np.array_equal(block, full[:n_tf])
    assert (np.abs(full[:n_tf]) == np.float32(0.99)).any()                 # the clip is among the entries compared
    rho = n4r.latent_block(W, pi, n_tf)
    inner = np.abs(full[:n_tf]) < 0.98                                     # away from the flat end of a curve
    assert np.allclose(rho[inner], full[:n_tf][inner], atol=1e-4)
    assert (rho[:7, 7] == 0).all() and (rho[np.arange(n_tf), np.arange(n_tf)] == 1).all()


def brute_top(S: np.ndarray, keys: np.ndarray, K: int, n_tf: int, p: int, excluded=()) -> list:
    a, b = graph.pair_arrays(n_tf, p)
    rows = [(-float(S[i, j]), -float(key), int(i), int(j)) for i, j, key in zip(a, b, keys)
            if i not in excluded and j not in excluded]
    return [[i, j] for _, _, i, j in sorted(rows)[:K]]


def test_observed_graph_is_top_k_with_ties_by_key():
    g = np.random.default_rng(6)
    n_tf, p, K = 6, 25, 40
    keys = g.random(graph.n_candidates(n_tf, p))
    rho = np.round(g.uniform(-0.6, 0.6, (p, p)), 1)                        # many equal scores
    rho = np.triu(rho, 1) + np.triu(rho, 1).T + np.eye(p)
    model = n4.Model(rho=rho.astype(np.float32), pi=np.full(p, 0.5), lam=np.zeros((p, 0)), psi=np.ones(p), k=0,
                     n=500, info={})
    edges, pool, tau = n4r.observed_graph(model, n_tf, K, keys)
    r = copula.resid_corr(model.rho, model.lam, model.psi)[:n_tf]
    assert np.array_equal(r, rho[:n_tf].astype(np.float32))
    assert edges.tolist() == brute_top(np.abs(r), keys, K, n_tf, p)
    scores_at = np.abs(r[edges[:, 0], edges[:, 1]])
    a, b = graph.pair_arrays(n_tf, p)
    assert (np.abs(r[a, b]) == scores_at[-1]).sum() > (scores_at == scores_at[-1]).sum()      # a tie at the cut
    assert np.array_equal(pool, r[edges[:, 0], edges[:, 1]]) and (pool < 0).any() and (pool > 0).any()
    assert tau == scores_at[-1] == np.sort(np.abs(r[a, b]))[-K]
    excluded = np.zeros(p, dtype=bool)
    excluded[[2, 11]] = True
    kept, _, _ = n4r.observed_graph(model, n_tf, K, keys, excluded)
    assert kept.tolist() == brute_top(np.abs(r), keys, K, n_tf, p, excluded=(2, 11))
    assert not np.isin(kept, [2, 11]).any()
    # a model without programs (k = 0) goes through the whole procedure
    plan = n4r.prepare(model, n_tf, K, STREAMS, keys, excluded)
    assert np.array_equal(plan.edges, kept) and 0.25 <= plan.c <= 2
    res = n4r.residual(plan, model, 0, n_tf, STREAMS)
    assert res.F.shape == (500, 0) and np.allclose(np.diag(dense(res.sem, p)[1]), 1.0, atol=1e-12)
    assert n4r.replicate(plan, model, 0, n_tf, keys, (K,), STREAMS).tri.shape == (1,)


def test_observed_graph_of_a_fitted_model(case):
    model, keys, n_tf, K, plan = case
    p = len(model.pi)
    r = copula.resid_corr(model.rho, model.lam, model.psi)[:n_tf]
    assert plan.edges.tolist() == brute_top(np.abs(r), keys, K, n_tf, p)
    assert np.allclose(plan.pool, copula.resid_pairs(model.rho, model.lam, model.psi, plan.edges[:, 0],
                                                     plan.edges[:, 1]), atol=1e-6)
    a, b = graph.pair_arrays(n_tf, p)
    assert plan.target == np.sort(np.abs(r[a, b]))[-K] == abs(plan.pool[-1])


# ----------------------------------------------------------------------------
# The variant without TF -> TF arcs
# ----------------------------------------------------------------------------


def test_bipartite_graph():
    n_tf, p = 6, 30
    obs = random_edges(8, n_tf, p, 80)
    out_deg = n4r.tf_out_degrees(obs, n_tf)
    assert out_deg.tolist() == [int(((obs[:, 0] == a) & (obs[:, 1] >= n_tf)).sum()) for a in range(n_tf)]
    arcs = n4r.bipartite(out_deg, n_tf, p, "test.n4r.nott.0")
    assert (arcs[:, 0] < n_tf).all() and (arcs[:, 1] >= n_tf).all()                   # no TF -> TF arc
    assert len({tuple(r) for r in arcs.tolist()}) == len(arcs) == out_deg.sum()       # no duplicate arc
    assert np.array_equal(np.bincount(arcs[:, 0], minlength=n_tf), out_deg)
    assert arcs.tolist() == sorted(arcs.tolist())
    assert np.array_equal(arcs, n4r.bipartite(out_deg, n_tf, p, "test.n4r.nott.0"))
    assert not np.array_equal(arcs, n4r.bipartite(out_deg, n_tf, p, "test.n4r.nott.1"))
    # uniform targets: over 600 graphs each of 6 non-TFs is a target of TF 0 (2 of 6) about 200 times
    counts = np.zeros(6)
    for i in range(600):
        g = n4r.bipartite(np.array([2, 0, 6]), 3, 9, f"test.n4r.nott.u{i}")
        assert (g[g[:, 0] == 2, 1] == np.arange(3, 9)).all() and not (g[:, 0] == 1).any()
        counts[g[g[:, 0] == 0, 1] - 3] += 1
    assert counts.sum() == 1200 and np.abs(counts - 200).max() < 5 * math.sqrt(600 * (1 / 3) * (2 / 3))
    with pytest.raises(ValueError):
        n4r.bipartite(np.array([2, 0, 7]), 3, 9, "test.n4r.nott.0")


def test_replicate_without_tf_arcs(case):
    model, keys, n_tf, K, plan = case
    p = len(model.pi)
    obs = random_edges(9, n_tf, p, 100)
    nott = n4r.prepare_nott(model, obs, n_tf, STREAMS, plan.c, plan.pool)
    assert nott.nott and nott.c == plan.c and np.array_equal(nott.pool, plan.pool) and nott.order is None
    assert np.array_equal(nott.out_deg, n4r.tf_out_degrees(obs, n_tf)) and nott.evaluations == ()
    res = n4r.residual(nott, model, 3, n_tf, STREAMS, nott=True)
    assert np.array_equal(res.arcs, n4r.bipartite(nott.out_deg, n_tf, p, STREAMS.n4rnott(3, "graph")))
    idx = common.rng(STREAMS.n4rnott(3, "weights")).integers(0, K, len(res.arcs))
    assert np.array_equal(res.weights, plan.pool[idx]) and math.isnan(res.accept)
    F, E = n4.draw(STREAMS.n4rnott(3, "latent"), model.n, model.k, p)
    assert np.array_equal(res.F, F) and np.array_equal(res.sem.sigma, np.eye(n_tf))
    assert np.array_equal(res.U[:, :n_tf], E[:, :n_tf])                              # the TFs are roots
    B, cov = dense(res.sem, p)
    assert np.allclose(res.U, (E.astype(np.float64) * np.sqrt(res.sem.omega)) @ np.linalg.inv(np.eye(p) - B),
                       atol=2e-5)
    rep = n4r.replicate(nott, model, 3, n_tf, keys, (K,), STREAMS, nott=True)
    assert np.array_equal(rep.tri, n4r.replicate(nott, model, 3, n_tf, keys, (K,), STREAMS, nott=True).tri)
    for wrong in ((nott, False), (plan, True)):
        with pytest.raises(ValueError):
            n4r.residual(wrong[0], model, 3, n_tf, STREAMS, nott=wrong[1])


# ----------------------------------------------------------------------------
# A replicate
# ----------------------------------------------------------------------------


def test_replicate_against_its_parts(case):
    model, keys, n_tf, K, plan = case
    p, b = len(model.pi), 7
    res = n4r.residual(plan, model, b, n_tf, STREAMS)
    arcs, accept = n4r.rewire(plan.arcs, plan.k_tt, plan.order, n_tf, p, STREAMS.n4r(b, "graph"))
    assert np.array_equal(res.arcs, arcs) and res.accept == accept > 0
    assert np.array_equal(res.weights, plan.pool[common.rng(STREAMS.n4r(b, "weights")).integers(0, K, K)])
    F, E = n4.draw(STREAMS.n4r(b, "latent"), model.n, model.k, p)                    # F first, then the normals
    assert np.array_equal(res.F, F)
    # the residual values by a dense solve of (I - c G')^-1 eta, with the floor applied to the weights
    G = np.zeros((p, p))
    G[arcs[:, 0], arcs[:, 1]] = plan.c * res.weights
    B, cov = dense(res.sem, p)
    at_floor = res.sem.omega == 0.05
    assert np.array_equal(B[:, ~at_floor], G[:, ~at_floor]) and res.sem.n_floor == at_floor.sum()
    assert np.allclose(np.diag(cov), 1.0, atol=1e-12)
    U = (E.astype(np.float64) * np.sqrt(res.sem.omega)) @ np.linalg.inv(np.eye(p) - B)
    assert np.allclose(res.U, U, atol=2e-5)
    assert np.abs(res.U.var(axis=0) - 1).max() < 6 * math.sqrt(2 / model.n)
    # the statistics are those of the N4 functions on these values
    Ks = (K // 2, K)
    Z, n_scaled = n4.latent_values(model, res.F, res.U)
    for ranks in ("pit", "exact"):
        V, const = n4.rank_latent(Z, model.pi, ranks)
        ref = n4.rep_stats(V, const, n_tf, keys, Ks)
        rep, info = n4r.replicate_info(plan, model, b, n_tf, keys, Ks, STREAMS, ranks=ranks)
        assert np.array_equal(rep.tri, ref.tri) and np.array_equal(rep.m, ref.m) and rep.n_const == ref.n_const
        assert info == n4r.Info(res.sem.n_floor, n_scaled, accept, K, plan.k_tt)
    same = n4r.replicate(plan, model, b, n_tf, keys, Ks, STREAMS)                    # the same labels
    assert np.array_equal(same.tri, n4r.replicate(plan, model, b, n_tf, keys, Ks, STREAMS).tri)
    assert np.array_equal(n4r.residual(plan, model, b, n_tf, STREAMS).U, res.U)
    assert not np.array_equal(n4r.residual(plan, model, b + 1, n_tf, STREAMS).U, res.U)


def test_theta_plus_r():
    assert n4r.theta_plus_r(30, [10, 20, 30]) == math.log(30) - math.log(20)
    assert math.isnan(n4r.theta_plus_r(0, [10, 20])) and math.isnan(n4r.theta_plus_r(5, [0, 0]))
    assert np.allclose(n4r.theta_plus_r([30, 8], [[10, 2], [20, 6]]), [math.log(2), math.log(2)])
