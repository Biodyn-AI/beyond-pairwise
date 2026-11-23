"""Tests of ``sagmb.motifs.swaps``: the swap chains against a pure-Python reference on the same proposal sequence,
what each null keeps, the statistics against brute force, uniformity on enumerated classes of tiny graphs, the
Monte Carlo p-values and the mixing rule on constructed draws."""
from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict

import numpy as np
import pytest
from scipy import stats

from sagmb import common
from sagmb.motifs import swaps
from sagmb.motifs.streams import Streams

MASK = (1 << 64) - 1
STREAMS = Streams("sim.motifs.test.rep000")


class Gen:
    """splitmix64 in Python integers, with the bounded draw and the coin of the kernels."""

    def __init__(self, seed: int):
        self.s = seed & MASK
        self.words = 0

    def word(self) -> int:
        self.s = (self.s + 0x9E3779B97F4A7C15) & MASK
        self.words += 1
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def below(self, n: int) -> int:
        while True:
            m = (self.word() >> 32) * n
            if (m & 0xFFFFFFFF) >= (1 << 32) % n:
                return m >> 32

    def coin(self) -> int:
        return self.word() >> 63


def random_graph(seed: int, n_tf: int, p: int, k: int) -> np.ndarray:
    pairs = [(a, b) for a in range(n_tf) for b in range(a + 1, p)]
    idx = np.random.default_rng(seed).permutation(len(pairs))[:k]       # in no particular order
    return np.array([pairs[i] for i in idx], dtype=np.int32)


def ref_undirected(edges, n_tf: int, seed: int, attempts: int, block: bool):
    """N3 or N3b (``block``) on Python sets; returns the stored rows and the number of accepted swaps."""
    e = sorted((int(a), int(b)) for a, b in edges)
    rows = [list(r) for r in e if r[1] < n_tf] + [list(r) for r in e if r[1] >= n_tf]
    k, k_tt = len(rows), sum(r[1] < n_tf for r in e)
    present = {frozenset(r) for r in rows}
    gen, acc = Gen(seed), 0
    for _ in range(attempts):
        i = gen.below(k)
        if not block:
            j, coin = gen.below(k), gen.coin()
        elif i < k_tt:
            j, coin = gen.below(k_tt), gen.coin()
        else:
            j, coin = k_tt + gen.below(k - k_tt), 0
        if i == j:
            continue
        (x1, y1), (x2, y2) = rows[i], rows[j]
        new = [[x1, y2], [x2, y1]] if coin == 0 else [[x1, x2], [y1, y2] if y1 < n_tf else [y2, y1]]
        if any(a == b or min(a, b) >= n_tf or frozenset((a, b)) in present for a, b in new):
            continue
        present -= {frozenset(rows[i]), frozenset(rows[j])}
        present |= {frozenset(q) for q in new}
        rows[i], rows[j] = new
        acc += 1
    return rows, acc


def ref_directed(edges, n_tf: int, seed: int, attempts: int, no_loops: bool):
    """The legacy directed swap (N1) or N1b on a Python set of arcs."""
    e = [(int(a), int(b)) for a, b in edges]
    arcs = [list(a) for a in sorted(set(e) | {(b, a) for a, b in e if b < n_tf})]
    present = {tuple(a) for a in arcs}
    gen, acc = Gen(seed), 0
    for _ in range(attempts):
        i, j = gen.below(len(arcs)), gen.below(len(arcs))
        if i == j:
            continue
        (u1, v1), (u2, v2) = arcs[i], arcs[j]
        if u1 == u2 or v1 == v2 or (no_loops and (u1 == v2 or u2 == v1)):
            continue
        if (u1, v2) in present or (u2, v1) in present:
            continue
        present -= {(u1, v1), (u2, v2)}
        present |= {(u1, v2), (u2, v1)}
        arcs[i][1], arcs[j][1] = v2, v1
        acc += 1
    return arcs, acc


def kernel_chain(edges, n_tf: int, p: int, null: str, seed: int, attempts: int):
    """The raw state of a compiled chain: stored rows, accepted swaps and the dense adjacency."""
    rows, k_tt = swaps._prepare(edges, n_tf, p)
    adj = np.zeros((n_tf, p), np.uint8)
    if null == "n3":
        swaps._put(adj, rows, n_tf, 1)
        acc = swaps._chain_n3(rows, adj, n_tf, attempts, np.uint64(seed))
    elif null == "n3b":
        swaps._put(adj, rows, n_tf, 1)
        acc = swaps._chain_n3b(rows, adj, k_tt, attempts, np.uint64(seed))
    else:
        rows = swaps._arcs(rows, k_tt)
        adj[rows[:, 0], rows[:, 1]] = 1
        acc = swaps._chain_n1(rows, adj, attempts, np.uint64(seed), null == "n1b")
    return rows.tolist(), acc, adj


def undirected_matrix(pairs, p: int) -> np.ndarray:
    """Symmetric 0/1 matrix of the simple projection of edges or arcs (self-loops dropped)."""
    a = np.zeros((p, p), dtype=np.int64)
    for u, v in pairs:
        if u != v:
            a[u, v] = a[v, u] = 1
    return a


def tri_brute(a: np.ndarray, n_tf: int) -> tuple[int, int]:
    """(Tri, T3) = (tr(A^3) / 6, tr((D_T A)^3) / 6)."""
    t = a[:n_tf, :n_tf]
    return int(np.trace(a @ a @ a)) // 6, int(np.trace(t @ t @ t)) // 6


def legacy_counter(arcs, n_tf: int) -> tuple[int, int]:
    """(FFL, feedback) by the rule of the legacy counter, on sets of successors."""
    succ = defaultdict(set)
    for u, v in arcs:
        succ[int(u)].add(int(v))
    ffl = back = 0
    for a in range(n_tf):
        for b in succ[a]:
            if b < n_tf:
                ffl += len((succ[a] & succ[b]) - {a, b})
                back += a in succ[b]
    return ffl, back // 2


def test_generator_matches_splitmix64_and_the_kernel_draw():
    gen = Gen(0)        # published first outputs of splitmix64 from state 0
    assert [gen.word() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]
    for n in (1, 2, 7, 1630, (1 << 31) + 1, 3 << 30):      # the large bounds redraw with probability 1/2 and 1/4
        gen, state = Gen(12345 + n), np.uint64(12345 + n)
        for _ in range(300):
            state, value = swaps._below(np.uint64(state), np.uint64(n))
            assert value == gen.below(n) and 0 <= value < n and state == gen.s
        assert (gen.words > 330) == (n > 1 << 31) and (gen.words == 300) == (n < 1 << 31)
    state, bits = 99, []
    gen = Gen(99)
    for _ in range(64):
        state, bit = swaps._coin(np.uint64(state))
        bits.append(bit)
    assert bits == [gen.coin() for _ in range(64)] and 16 < sum(bits) < 48
    gen = Gen(7)
    counts = Counter(gen.below(6) for _ in range(60000))
    assert stats.chisquare([counts[v] for v in range(6)]).pvalue > 1e-4


@pytest.mark.parametrize("null", swaps.NULLS)
def test_kernel_equals_python_reference(null):
    for g, (n_tf, p, k) in enumerate([(5, 12, 20), (6, 9, 22), (3, 30, 25), (6, 6, 8), (2, 9, 8)]):
        edges = random_graph(g, n_tf, p, k)                 # the last two: TFs only; one TF-TF edge at most
        for seed, attempts in ((1, 40), (2 ** 63 - 5, 1500)):
            rows, acc, adj = kernel_chain(edges, n_tf, p, null, seed, attempts)
            if null in ("n3", "n3b"):
                ref_rows, ref_acc = ref_undirected(edges, n_tf, seed, attempts, null == "n3b")
                want = undirected_matrix(rows, p)[:n_tf]
            else:
                ref_rows, ref_acc = ref_directed(edges, n_tf, seed, attempts, null == "n1b")
                want = np.zeros((n_tf, p), dtype=np.int64)
                want[tuple(np.array(rows).T)] = 1
            assert rows == ref_rows and acc == ref_acc
            assert acc < attempts and (acc > 0 or attempts == 40)
            assert np.array_equal(adj, want)        # the dense adjacency follows the list through every swap
    # the public functions run the same chain from seed_for(label), at the stated number of attempts
    edges, label = random_graph(9, 5, 12, 20), STREAMS.graph_null("s1", 10, null, 3)
    size = len(edges) + (int((edges[:, 1] < 5).sum()) if null in ("n1", "n1b") else 0)
    rows, acc, _ = kernel_chain(edges, 5, 12, null, common.seed_for(label), swaps.ATTEMPTS[null] * size)
    assert swaps.null_draws(edges, 5, 12, null, [label]).accept[0] == acc / (swaps.ATTEMPTS[null] * size)
    graph = swaps.null_graph(edges, 5, 12, null, label)
    assert graph.tolist() == (rows if null in ("n1", "n1b") else [sorted(r) for r in rows])


@pytest.mark.parametrize("null", swaps.NULLS)
def test_every_null_keeps_what_it_must(null):
    n_tf, p = 6, 14
    for g in range(4):
        edges = random_graph(20 + g, n_tf, p, 34)
        tt = edges[edges[:, 1] < n_tf]
        tn = edges[edges[:, 1] >= n_tf]
        for b, factor in enumerate((0.1, 1, 3, 100)):
            out = swaps.null_graph(edges, n_tf, p, null, f"keep.{g}.{b}", factor)
            assert len(set(map(tuple, out.tolist()))) == len(out)                       # no multi-edge or multi-arc
            if null in ("n1", "n1b"):
                arcs = np.concatenate([edges, tt[:, ::-1]])
                assert len(out) == len(arcs) and out[:, 0].max() < n_tf
                assert np.array_equal(np.bincount(out[:, 0], minlength=p), np.bincount(arcs[:, 0], minlength=p))
                assert np.array_equal(np.bincount(out[:, 1], minlength=p), np.bincount(arcs[:, 1], minlength=p))
                assert null == "n1" or (out[:, 0] != out[:, 1]).all()
                continue
            assert len(out) == len(edges) and (out[:, 0] < out[:, 1]).all() and (out[:, 0] < n_tf).all()  # in C
            assert np.array_equal(np.bincount(out.ravel(), minlength=p), np.bincount(edges.ravel(), minlength=p))
            if null == "n3b":
                o_tt, o_tn = out[out[:, 1] < n_tf], out[out[:, 1] >= n_tf]
                assert np.array_equal(np.bincount(o_tt.ravel(), minlength=p), np.bincount(tt.ravel(), minlength=p))
                assert np.array_equal(np.bincount(o_tn.ravel(), minlength=p), np.bincount(tn.ravel(), minlength=p))
            if factor >= 3:
                assert set(map(tuple, out.tolist())) != set(map(tuple, edges.tolist()))  # the chain moved


def test_self_loops_under_n1_and_never_under_n1b():
    n_tf, p = 6, 9
    edges = np.array([(a, b) for a in range(n_tf) for b in range(a + 1, n_tf)] + [(0, 6), (1, 7), (2, 8), (3, 6)])
    labels = [f"loops.{b}" for b in range(40)]
    n1 = swaps.null_draws(edges, n_tf, p, "n1", labels, factor=20)
    n1b = swaps.null_draws(edges, n_tf, p, "n1b", labels, factor=20)
    assert n1.self_loops.sum() > 20 and (n1b.self_loops == 0).all()
    arcs = [swaps.null_graph(edges, n_tf, p, "n1", lab, factor=20) for lab in labels]
    assert [int((a[:, 0] == a[:, 1]).sum()) for a in arcs] == n1.self_loops.tolist()
    arcs = [swaps.null_graph(edges, n_tf, p, "n1b", lab, factor=20) for lab in labels]
    assert all((a[:, 0] != a[:, 1]).all() for a in arcs)


def test_statistics_of_the_observed_graph_and_the_legacy_identity():
    """Tri = tr(A^3)/6 and M by brute force; on the directed representation of an undirected graph the legacy
    counter gives FFL = 2 T2 + 6 T3 (a triangle with two TFs is met from both orders of its TF pair, one with three
    TFs from all six ordered pairs) and feedback = M (every TF-TF edge is a reciprocated pair)."""
    for g, (n_tf, p, k) in enumerate([(6, 14, 40), (8, 10, 30), (3, 9, 12), (5, 5, 10), (4, 12, 0)]):
        edges = random_graph(40 + g, n_tf, p, k)
        tri, t3 = tri_brute(undirected_matrix(edges, p), n_tf)
        m = int((edges[:, 1] < n_tf).sum()) if k else 0
        for null in swaps.NULLS:
            d = swaps.null_draws(edges, n_tf, p, null, ["x"], factor=0)
            assert (d.tri[0], d.m[0], d.accept[0]) == (tri, m, 0.0)
            if null in ("n1", "n1b"):
                assert d.ffl[0] == 2 * (tri - t3) + 6 * t3 and d.self_loops[0] == 0
            else:
                assert d.ffl[0] == -1 and d.self_loops[0] == -1
    assert tri_brute(undirected_matrix(random_graph(40, 6, 14, 40), 14), 6)[0] > 5      # the cases hold triangles


@pytest.mark.parametrize("null", swaps.NULLS)
def test_statistics_of_null_graphs_against_brute_force(null):
    n_tf, p = 7, 13
    seen = Counter()
    for g in range(3):
        edges = random_graph(60 + g, n_tf, p, 36)
        labels = [f"brute.{g}.{b}" for b in range(12)]
        for factor in (None, 20):
            d = swaps.null_draws(edges, n_tf, p, null, labels, factor)
            for b, lab in enumerate(labels):
                graph = swaps.null_graph(edges, n_tf, p, null, lab, factor)
                tri, _ = tri_brute(undirected_matrix(graph, p), n_tf)
                assert d.tri[b] == tri
                if null in ("n1", "n1b"):
                    ffl, back = legacy_counter(graph, n_tf)
                    loops = int((graph[:, 0] == graph[:, 1]).sum())
                    assert (d.ffl[b], d.m[b], d.self_loops[b]) == (ffl, back, loops)
                    arcs = set(map(tuple, graph.tolist()))
                    pairs = sum((v, u) in arcs for u, v in arcs if u < v)       # reciprocated TF pairs
                    assert d.m[b] == pairs + loops // 2
                    seen["loops"] += loops
                    seen["odd"] += loops % 2
                else:
                    assert d.m[b] == int((graph[:, 1] < n_tf).sum())
            seen["distinct"] += len(set(d.tri.tolist())) > 1
    assert seen["distinct"] == 6                                               # Tri varies over the null graphs
    assert null != "n1" or (seen["loops"] > 10 and seen["odd"] > 0)            # self-loops entered the counter


def test_m_is_constant_under_n3_and_n3b():
    edges = random_graph(80, 8, 30, 70)
    m = int((edges[:, 1] < 8).sum())
    for null in ("n3", "n3b"):
        d = swaps.null_draws(edges, 8, 30, null, [f"m.{b}" for b in range(60)])
        assert (d.m == m).all() and d.tri.std() > 0
    assert swaps.null_draws(edges, 8, 30, "n1", [f"m.{b}" for b in range(60)]).m.std() > 0


def test_labels_fix_the_draws():
    n_tf, p = 8, 30
    edges = random_graph(81, n_tf, p, 70)
    labels = [STREAMS.graph_null("s1", 10, "n3b", g) for g in range(20)]
    for null in swaps.NULLS:
        one = swaps.null_draws(edges, n_tf, p, null, labels)
        two = swaps.null_draws(edges[::-1], n_tf, p, null, labels[::-1])        # row order and label order
        assert all(np.array_equal(x, y[::-1]) for x, y in zip(one, two))
        other = swaps.null_draws(edges, n_tf, p, null, [lab + "x" for lab in labels])
        assert not np.array_equal(one.tri, other.tri)
        assert not np.array_equal(swaps.null_graph(edges, n_tf, p, null, labels[0]),
                                  swaps.null_graph(edges, n_tf, p, null, labels[1]))
    tri = swaps.null_draws(edges, n_tf, p, "n3b", labels, factor=300).tri
    mean, c2 = swaps.null_mean(edges, n_tf, p, labels, factor=300)
    assert mean == tri.mean() and c2 == pytest.approx(np.var(tri / tri.mean(), ddof=1), rel=1e-12)
    assert swaps.null_mean(edges, n_tf, p, labels) == swaps.null_mean(edges, n_tf, p, labels, factor=100)
    assert math.isnan(swaps.null_mean(edges, n_tf, p, labels[:1])[1])
    assert swaps.null_mean(edges[edges[:, 1] >= n_tf], n_tf, p, labels)[0] == 0        # no TF-TF edge, no triangle
    with pytest.raises(ValueError):
        swaps.null_draws(edges, n_tf, p, "n3", ["a", "a"])
    with pytest.raises(ValueError):
        swaps.null_draws(edges, n_tf, p, "mfinder", ["a"])
    for bad in ([(0, 0)], [(9, 12)], [(3, 2)], [(0, 30)], [(0, 1), (0, 1)]):
        with pytest.raises(ValueError):
            swaps.null_draws(np.array(bad), n_tf, p, "n3", ["a"])


def graph_class(edges, n_tf: int, p: int, block: bool) -> set:
    """Every graph on C with the degrees of ``edges`` (``block``: with its TF-TF and TF-non-TF degrees)."""
    def signature(es):
        d = np.zeros((2, p), dtype=int)
        for a, b in es:
            d[int(block and b >= n_tf), [a, b]] += 1
        return d.tobytes()
    pairs = [(a, b) for a in range(n_tf) for b in range(a + 1, p)]
    want = signature(edges)
    return {frozenset(c) for c in itertools.combinations(pairs, len(edges)) if signature(c) == want}


@pytest.mark.parametrize("null, n_states", [("n3", 30), ("n3b", 12)])
def test_uniform_on_the_enumerated_class(null, n_states):
    """Independent chains from one start graph end uniformly on the class of graphs with the same degrees (N3) or
    the same TF-TF and TF-non-TF degrees (N3b); here swaps reach the whole class."""
    n_tf, p = 3, 7
    edges = np.array([(0, 1), (1, 2), (0, 3), (1, 4), (2, 5), (0, 6)])
    states = graph_class(edges.tolist(), n_tf, p, null == "n3b")
    assert len(states) == n_states
    n = 1000 * n_states
    visits = Counter(frozenset(map(tuple, swaps.null_graph(edges, n_tf, p, null, f"uniform.{b}").tolist()))
                     for b in range(n))
    assert set(visits) == states
    chi2 = sum((visits[s] - 1000) ** 2 / 1000 for s in states)
    assert chi2 < stats.chi2.ppf(1 - 1e-4, n_states - 1)
    # after one attempt (0.2|E|) a chain is not mixed: most chains are still at the start graph
    short = Counter(frozenset(map(tuple, swaps.null_graph(edges, n_tf, p, null, f"uniform.{b}", 0.2).tolist()))
                    for b in range(2000))
    assert short[frozenset(map(tuple, edges.tolist()))] > 600


def exact_chain(edges, n_tf: int, null: str):
    """The exact law of one attempt of a null, written from the proposal law of ``motifs.graph_nulls`` (no kernel,
    no generator, no stored list): the graphs reached from ``edges`` in breadth-first order (frozensets of edges
    ``a < b``, for N1 and N1b of arcs) and the integer matrix of transition counts, whose rows have one sum.

    N1: two arcs, each uniform on the m arcs, with replacement (1 of m^2 per ordered pair); the swap
    (u1 -> v1, u2 -> v2) to (u1 -> v2, u2 -> v1) is refused for the same arc, u1 = u2, v1 = v2 or a new arc that is
    present; N1b also refuses a self-loop.  N3: two edges, each uniform on the K edges, with replacement, and one of
    the two re-pairings of their four ends with probability 1/2 (1 of 2 K^2); refused for the same edge, a
    self-loop, a pair without a TF or a pair that is an edge.  N3b: the first edge uniform on all K edges, the
    second uniform on the edges of its block; in the TF-TF block one of the two re-pairings with probability 1/2
    (K_TN of 2 K K_TT K_TN), in the TF-non-TF block the non-TF ends are exchanged (2 K_TT of 2 K K_TT K_TN)."""
    def attempts(state):
        rows = sorted(state)
        if null in ("n1", "n1b"):
            for u1, v1 in rows:
                for u2, v2 in rows:
                    refused = ((u1, v1) == (u2, v2) or u1 == u2 or v1 == v2 or (u1, v2) in state or (u2, v1) in state
                               or (null == "n1b" and (u1 == v2 or u2 == v1)))
                    yield (state if refused else state - {(u1, v1), (u2, v2)} | {(u1, v2), (u2, v1)}), 1
            return
        tt = [e for e in rows if e[1] < n_tf]
        tn = [e for e in rows if e[1] >= n_tf]
        if null == "n3":
            draws = [(e, f, pairing, 1) for e in rows for f in rows for pairing in (0, 1)]
        else:
            draws = [(e, f, pairing, len(tn) or 1) for e in tt for f in tt for pairing in (0, 1)]
            draws += [(e, f, 0, 2 * (len(tt) or 1)) for e in tn for f in tn]
        for (a, b), (c, d), pairing, units in draws:
            new = [(a, d), (c, b)] if pairing == 0 else [(a, c), (b, d)]
            new = [(min(q), max(q)) for q in new]
            refused = (a, b) == (c, d) or any(x == y or x >= n_tf or (x, y) in state for x, y in new)
            yield (state if refused else state - {(a, b), (c, d)} | set(new)), units

    start = set(map(tuple, edges))
    if null in ("n1", "n1b"):
        start |= {(b, a) for a, b in edges if b < n_tf}
    states = [frozenset(start)]
    index = {states[0]: 0}
    rows = []
    for state in states:                                    # the list grows while new graphs are met
        rows.append(Counter())
        for target, units in attempts(state):
            if target not in index:
                index[target] = len(states)
                states.append(target)
            rows[-1][index[target]] += units
    counts = np.zeros((len(states), len(states)), dtype=np.int64)
    for i, row in enumerate(rows):
        counts[i, list(row)] = list(row.values())
    return states, counts


@pytest.mark.parametrize("null, n_states", [("n1", (80, 555)), ("n1b", (13, 29)), ("n3", (12, 24)), ("n3b", (5, 3))])
def test_law_after_1_2_5_and_40_attempts_equals_the_exact_chain(null, n_states):
    """The end graphs of 10,000 compiled chains of 1, 2, 5 and 40 attempts follow row 0 of P^t, P the exact
    transition matrix of one attempt on the enumerated graphs; P is symmetric (the uniform law is stationary)."""
    graphs = [(3, 6, [(0, 1), (1, 2), (0, 3), (1, 4), (2, 5), (0, 4)]),
              (4, 6, [(0, 1), (0, 2), (1, 2), (2, 3), (0, 4), (1, 5), (3, 4)])]         # the second: a TF triangle
    directed, n_chains = null in ("n1", "n1b"), 10000
    for g, (n_tf, p, edges) in enumerate(graphs):
        states, counts = exact_chain(edges, n_tf, null)
        assert len(states) == n_states[g] and np.array_equal(counts, counts.T)
        assert (counts.sum(axis=1) == counts[0].sum()).all()
        if not directed:                                    # here swaps reach every graph with the degrees kept
            assert set(states) == graph_class(edges, n_tf, p, null == "n3b")
        rows0, k_tt = swaps._prepare(np.array(edges), n_tf, p)
        adj0 = np.zeros((n_tf, p), np.uint8)
        if directed:
            rows0 = swaps._arcs(rows0, k_tt)
            adj0[rows0[:, 0], rows0[:, 1]] = 1
        else:
            swaps._put(adj0, rows0, n_tf, 1)

        def end(label: str, attempts: int) -> frozenset:
            rows, adj, seed = rows0.copy(), adj0.copy(), np.uint64(common.seed_for(label))
            if null == "n3":
                swaps._chain_n3(rows, adj, n_tf, attempts, seed)
            elif null == "n3b":
                swaps._chain_n3b(rows, adj, k_tt, attempts, seed)
            else:
                swaps._chain_n1(rows, adj, attempts, seed, null == "n1b")
            pairs = rows.tolist()
            return frozenset(map(tuple, pairs)) if directed else frozenset((min(r), max(r)) for r in pairs)

        step, law, done = counts / counts[0].sum(), np.eye(len(states))[0], 0
        for t in (1, 2, 5, 40):
            law, done = law @ np.linalg.matrix_power(step, t - done), t
            ends = Counter(end(f"exact.{null}.{g}.{t}.{b}", t) for b in range(n_chains))
            assert set(ends) <= set(states)                                 # no chain leaves the enumerated graphs
            seen, expected = np.array([ends[s] for s in states], dtype=float), n_chains * law
            assert seen[expected == 0].sum() == 0                           # nor a graph that t attempts cannot reach
            big = expected >= 5
            rest = (expected > 0) & ~big                                    # small cells are pooled into one
            obs, exp = seen[big], expected[big]
            if rest.any():
                obs, exp = np.append(obs, seen[rest].sum()), np.append(exp, expected[rest].sum())
            assert stats.chisquare(obs, exp).pvalue > 1e-4, (null, g, t)


def test_mc_p_by_hand_and_exact_level():
    assert swaps.mc_p(5, [1, 5, 7, 9]) == (4 / 5, 3 / 5, 1.0)
    assert swaps.mc_p(10, [1, 2, 3, 4]) == (1 / 5, 1.0, 2 / 5)
    assert swaps.mc_p(0, np.array([1, 2, 3, 4])) == (1.0, 1 / 5, 2 / 5)
    assert swaps.mc_p(3, [3, 3, 3]) == (1.0, 1.0, 1.0)
    # a continuous exchangeable statistic: the observed value takes each rank among B + 1 values equally often
    for b, n_reject in ((39, 2), (199, 10)):
        p = [swaps.mc_p(r, [v for v in range(b + 1) if v != r]) for r in range(b + 1)]
        assert sum(two <= 0.05 for _, _, two in p) == n_reject and n_reject / (b + 1) == 0.05
        assert sum(up <= 0.05 for up, _, _ in p) == n_reject and sum(low <= 0.05 for _, low, _ in p) == n_reject
    assert sum(swaps.mc_p(r, [v for v in range(100) if v != r])[2] <= 0.05 for r in range(100)) == 4   # B = 99: 0.04


def constructed(base: dict, calls: list):
    """A stand-in for ``null_draws``: Tri = base[factor] + (0, 1, 2, 3, 4, 0, ...), whose mean over 50 graphs is
    base + 2 and whose sample variance is 100/49."""
    def draw(edges, n_tf, p, null, labels, factor):
        calls.append((tuple(labels), factor))
        tri = base[factor] + np.arange(len(labels)) % 5
        return swaps.Draws(tri, tri, tri, tri, np.full(len(labels), float(factor)))
    return draw


@pytest.mark.parametrize("null, own", [("n1", 3), ("n1b", 3), ("n3", 100), ("n3b", 100)])
def test_mixing_rule_on_constructed_draws(null, own):
    labels = [STREAMS.graph_null("s1", 10, null, g) for g in range(199)]
    mix = [STREAMS.graph_null_mix("s1", null, g) for g in range(100)]
    edges, threshold = np.array([(0, 1)]), 3 * math.sqrt(2 * (100 / 49) / 50)       # = 6/7
    cases = [({own: 10, 300: 10.5, 1000: 99}, own, [False]),              # 0.5 < 6/7: the first comparison passes
             ({own: 10, 300: 11, 1000: 11}, 300, [True, False]),          # 1 > 6/7: fails, then passes at 300
             ({own: 10, 300: 30, 1000: 60}, 1000, [True, True])]          # fails twice: 1,000|E|, the last step
    for base, factor, failed in cases:
        calls: list = []
        out = swaps.mixing(edges, 2, 3, null, labels, mix, draw=constructed(base, calls))
        assert out.factor == factor and [s.failed for s in out.steps] == failed
        assert (out.draws.accept == factor).all() and len(out.draws.tri) == 199
        want = [(tuple(labels), own), (tuple(mix[:50]), 300), (tuple(labels), 300), (tuple(mix[50:]), 1000),
                (tuple(labels), 1000)]
        assert calls == want[:2 * len(failed) + (failed[-1] is True)]
        for s, (fa, fb) in zip(out.steps, ((own, 300), (300, 1000))):
            assert (s.factor_a, s.factor_b) == (fa, fb)
            assert (s.mean_a, s.mean_b) == (base[fa] + 2, base[fb] + 2)
            assert s.sd_a == s.sd_b == pytest.approx(math.sqrt(100 / 49)) and s.threshold == pytest.approx(6 / 7)
            assert s.threshold == pytest.approx(threshold)
    assert not swaps.compare([5] * 50, [5] * 50, 100, 300).failed and swaps.compare([5] * 50, [6] * 50, 100, 300).failed
    with pytest.raises(ValueError):
        swaps.mixing(edges, 2, 3, null, labels[:49], mix)
    with pytest.raises(ValueError):
        swaps.mixing(edges, 2, 3, null, labels, mix[:50])


@pytest.mark.parametrize("null", swaps.NULLS)
def test_mixing_rule_on_real_chains(null):
    n_tf, p = 8, 30
    edges = random_graph(90, n_tf, p, 70)
    labels = [STREAMS.graph_null("s1", 10, null, g) for g in range(60)]
    mix = [STREAMS.graph_null_mix("s1", null, g) for g in range(100)]
    out = swaps.mixing(edges, n_tf, p, null, labels, mix)
    assert out.factor in (swaps.ATTEMPTS[null],) + swaps.MIX_FACTORS
    assert [s.failed for s in out.steps] == {swaps.ATTEMPTS[null]: [False], 300: [True, False],
                                             1000: [True, True]}[out.factor]
    again = swaps.null_draws(edges, n_tf, p, null, labels, out.factor)
    assert all(np.array_equal(x, y) for x, y in zip(out.draws, again))
    first = swaps.compare(swaps.null_draws(edges, n_tf, p, null, labels[:50]).tri,
                          swaps.null_draws(edges, n_tf, p, null, mix[:50], 300).tri, swaps.ATTEMPTS[null], 300)
    assert out.steps[0] == first
