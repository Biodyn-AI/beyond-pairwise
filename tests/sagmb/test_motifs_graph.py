"""Tests of the C3 network objects (``sagmb.motifs.graph``; keys ``motifs.objects``, ``motifs.budget`` and
``motifs.statistics``).

* |C| and the canonical pair order against an enumeration; the printed sizes of the keys;
* the budget K = floor(kappa |T| + 1/2) in exact arithmetic (half-up cases, a case that floats get wrong);
* the tie keys from their stream; the top-K selection against a full lexicographic sort (ties that straddle the
  cut, excluded genes, NaN scores, fewer ranked pairs than the budget) and the nesting of the budgets;
* Tri, T2, T3, M and W against tr(A^3)/6, a triple loop and the degrees; the triangle list against the loop;
* the per-edge properties by hand and against A^2; the dense counter; the constant-gene rule.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_motifs_graph.py``
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

from sagmb.common import rng
from sagmb.motifs import graph as G

SIZES = [(1, 2), (1, 5), (3, 3), (3, 7), (4, 9), (6, 6)]


def enumerate_pairs(n_tf: int, p: int) -> list[tuple[int, int]]:
    """C by its definition: the unordered pairs with at least one TF, TF first, row-major."""
    return [(a, b) for a in range(n_tf) for b in range(a + 1, p)]


def random_edges(g: np.random.Generator, n_tf: int, p: int, k: int) -> np.ndarray:
    pairs = np.array(enumerate_pairs(n_tf, p), dtype=np.int32)
    return pairs[g.permutation(len(pairs))[:k]]


def dense(edges: np.ndarray, p: int) -> np.ndarray:
    A = np.zeros((p, p), dtype=np.int64)
    for a, b in edges:
        A[a, b] = A[b, a] = 1
    return A


def brute_triangles(A: np.ndarray) -> list[tuple[int, int, int]]:
    p = len(A)
    return [(u, v, w) for u in range(p) for v in range(u + 1, p) for w in range(v + 1, p)
            if A[u, v] and A[u, w] and A[v, w]]


# ----------------------------------------------------------------------------
# Candidate pairs, budget, tie keys
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("n_tf,p", SIZES)
def test_candidates_against_enumeration(n_tf, p):
    pairs = enumerate_pairs(n_tf, p)
    by_definition = {frozenset(c) for c in itertools.combinations(range(p), 2) if min(c) < n_tf}
    assert len(pairs) == len(by_definition) == G.n_candidates(n_tf, p)
    assert {frozenset(c) for c in pairs} == by_definition
    a, b = G.pair_arrays(n_tf, p)
    assert a.dtype == b.dtype == np.int32
    assert list(zip(a.tolist(), b.tolist())) == pairs
    np.testing.assert_array_equal(G.pair_index(a, b, n_tf, p), np.arange(len(pairs)))
    M = rng("test.motifs.graph.pair_values").random((n_tf, p))
    np.testing.assert_array_equal(G.pair_values(M), M[a, b])


def test_candidate_counts_of_the_keys():
    for n_tf, p, n_c in ((100, 1100, 104_950), (163, 2200, 345_234)):   # arms M and A, by enumeration
        pairs = enumerate_pairs(n_tf, p)
        assert G.n_candidates(n_tf, p) == len(pairs) == n_c
        np.testing.assert_array_equal(np.stack(G.pair_arrays(n_tf, p), axis=1), pairs)
    assert G.n_candidates(785, 10_590) == 8_004_645         # motifs.objects, immune
    assert G.n_candidates(980, 12_407) == 11_678_170        # motifs.objects, lung
    a, b = G.pair_arrays(163, 2200)
    assert len(a) == len(b) == 345_234 and (a[0], b[0], a[-1], b[-1]) == (0, 1, 162, 2199)
    assert G.pair_arrays(163, 2200)[0] is a and not a.flags.writeable
    with pytest.raises(ValueError):
        G.pair_index([3], [3], 5, 9)


def test_budget_exact_half_up():
    assert G.budgets(163) == (408, 815, 1630, 3260, 6520)                 # 2.5 x 163 = 407.5 gives 408
    assert G.budgets(100) == (250, 500, 1000, 2000, 4000)
    assert G.budgets(785) == (1963, 3925, 7850, 15700, 31400)             # motifs.budget, immune
    assert G.budgets(980) == (2450, 4900, 9800, 19600, 39200)             # motifs.budget, lung
    assert G.budget(G.KAPPA_PRIMARY, 163) == 1630 and G.KAPPAS == (2.5, 5, 10, 20, 40)
    assert [G.budget(2.5, n) for n in (1, 2, 3, 5)] == [3, 5, 8, 13]      # 2.5, 5, 7.5, 12.5: halves go up
    assert G.budget(0.7, 45) == 32 and math.floor(0.7 * 45 + 0.5) == 31   # 31.5: binary floats lose the half
    assert G.budget(Fraction(1, 3), 1) == 0 and G.budget(Fraction(1, 2), 1) == 1
    for kappa, n_tf in itertools.product(("0.29", "1.15", "2.5", "7", "12.35"), (1, 7, 50, 163)):
        want = math.floor(Fraction(kappa) * n_tf + Fraction(1, 2))
        assert G.budget(float(kappa), n_tf) == want


def test_tie_keys_come_from_the_stream():
    keys = G.tie_keys("test.motifs.graph.tie_key", 4, 9)
    assert keys.shape == (G.n_candidates(4, 9),) and keys.dtype == np.float64
    np.testing.assert_array_equal(keys, rng("test.motifs.graph.tie_key").random(G.n_candidates(4, 9)))
    assert not np.array_equal(keys, G.tie_keys("test.motifs.graph.tie_key.other", 4, 9))


def test_constant_genes():
    X = np.zeros((30, 4), dtype=np.float32)
    X[:4, 1] = 1.0
    X[:5, 2] = 2.0
    X[:, 3] = 0.5
    np.testing.assert_array_equal(G.constant_genes(X), [True, True, False, False])
    assert G.MIN_NONZERO == 5


# ----------------------------------------------------------------------------
# Top-K graphs
# ----------------------------------------------------------------------------


def brute_top(S, keys, K_max, excluded=None) -> np.ndarray:
    """A full lexsort of the ranked pairs by (score, key) descending, equal keys by canonical position."""
    n_tf, p = S.shape
    pairs = np.array(enumerate_pairs(n_tf, p), dtype=np.int32)
    excluded = np.zeros(p, dtype=bool) if excluded is None else excluded
    score = S[pairs[:, 0], pairs[:, 1]].astype(np.float64)
    ranked = np.flatnonzero(~(excluded[pairs[:, 0]] | excluded[pairs[:, 1]] | np.isnan(score)))
    order = ranked[np.lexsort((ranked, -keys[ranked], -score[ranked]))]
    return pairs[order[:K_max]]


def score_cases():
    g = rng("test.motifs.graph.top_edges")
    n_tf, p = 7, 30
    n_c = G.n_candidates(n_tf, p)
    cont = g.random((n_tf, p)).astype(np.float32)
    tied = g.integers(0, 4, (n_tf, p)).astype(np.float64)              # four score values: large tie blocks
    with_nan = cont.astype(np.float64)
    with_nan[g.random((n_tf, p)) < 0.2] = np.nan
    excl = np.zeros(p, dtype=bool)
    excl[[1, 4, 12, 29]] = True                                        # two TFs and two other genes
    keys = g.random(n_c)
    coarse_keys = g.integers(0, 3, n_c) / 3.0                          # equal keys: canonical position decides
    return [("continuous", cont, keys, None), ("ties", tied, keys, None), ("ties_excluded", tied, keys, excl),
            ("nan_excluded", with_nan, keys, excl), ("equal_keys", tied, coarse_keys, excl),
            ("all_equal", np.ones((n_tf, p), dtype=np.float32), keys, excl)]


@pytest.mark.parametrize("name,S,keys,excl", score_cases(), ids=[c[0] for c in score_cases()])
def test_top_edges_against_full_sort(name, S, keys, excl):
    n_c = len(keys)
    for K_max in (0, 1, 5, 37, 100, n_c // 2, n_c, n_c + 10):
        got = G.top_edges(S, keys, K_max, excl)
        want = brute_top(S, keys, K_max, excl)
        assert got.dtype == np.int32 and got.shape == want.shape, (name, K_max)
        np.testing.assert_array_equal(got, want, err_msg=f"{name} K_max={K_max}")
    full = G.top_edges(S, keys, n_c, excl)
    if excl is not None:                                               # an excluded gene has no ranked pair
        assert not excl[full].any()
        assert len(full) <= n_c - sum(excl[a] or excl[b] for a, b in enumerate_pairs(*S.shape))
    for K in (3, 20, 77):                                              # the budgets are nested prefixes
        np.testing.assert_array_equal(G.top_edges(S, keys, K, excl), full[:K])


def test_top_edges_tie_block_at_the_cut_takes_the_largest_keys():
    n_tf, p = 3, 8
    a, b = G.pair_arrays(n_tf, p)
    S = np.zeros((n_tf, p))
    S[0, 1:] = [5, 5, 3, 3, 3, 3, 1]                                   # two above, a block of four, one below
    S[1, 0] = S[2, 0] = S[2, 1] = 99.0                                 # below the diagonal: never read
    keys = np.linspace(0.9, 0.1, len(a))
    keys[[2, 3, 4, 5]] = [0.2, 0.8, 0.5, 0.6]                          # keys of the pairs (0, 3) .. (0, 6)
    got = G.top_edges(S, keys, 4, None)
    np.testing.assert_array_equal(got, [[0, 1], [0, 2], [0, 4], [0, 6]])
    np.testing.assert_array_equal(G.top_edges(S, keys, 6, None)[4:], [[0, 5], [0, 3]])
    with pytest.raises(ValueError):
        G.top_edges(S, keys[:-1], 4)


def test_top_edges_larger_universe_matches_argsort():
    """A size at which the selection is a true partition (no ties): the plain numpy reference."""
    n_tf, p = 40, 400
    g = rng("test.motifs.graph.top_edges.large")
    S = np.abs(g.standard_normal((n_tf, p)))                           # float64: no two scores are equal
    keys = G.tie_keys("test.motifs.graph.top_edges.large.keys", n_tf, p)
    a, b = G.pair_arrays(n_tf, p)
    order = np.argsort(-S[a, b], kind="stable")
    K = G.budget(40, n_tf)
    edges = G.top_edges(S, keys, K)
    np.testing.assert_array_equal(edges, np.stack((a[order[:K]], b[order[:K]]), axis=1))
    for kappa in G.KAPPAS:
        k = G.budget(kappa, n_tf)
        np.testing.assert_array_equal(G.top_edges(S, keys, k), edges[:k])


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("n_tf,p,k", [(5, 12, 30), (8, 20, 90), (12, 12, 40), (6, 40, 120), (10, 25, 0), (4, 9, 26)])
def test_stats_and_triangles_against_dense_references(n_tf, p, k):
    g = rng(f"test.motifs.graph.stats.{n_tf}.{p}.{k}")
    edges = random_edges(g, n_tf, p, k)
    A = dense(edges, p)
    tri_list = brute_triangles(A)
    st = G.stats(edges, n_tf, p)
    deg = A.sum(axis=0)
    assert st.tri == round(np.trace(np.linalg.matrix_power(A, 3)) / 6) == len(tri_list)
    assert st.t3 == round(np.trace(np.linalg.matrix_power(A[:n_tf, :n_tf], 3)) / 6)
    assert st.t3 == sum(w < n_tf for _, _, w in tri_list) and st.t2 + st.t3 == st.tri
    assert st.m == sum(b < n_tf for _, b in edges) == A[:n_tf, :n_tf].sum() // 2
    assert st.wedges == sum(int(d) * (int(d) - 1) // 2 for d in deg)
    if st.wedges:
        assert st.transitivity == pytest.approx(3 * st.tri / st.wedges)
    else:
        assert math.isnan(st.transitivity)
    np.testing.assert_array_equal(G.degrees(edges, p), deg)
    tri = G.triangles(edges, n_tf, p)
    assert tri.dtype == np.int32 and tri.shape == (len(tri_list), 3)
    assert [tuple(r) for r in tri.tolist()] == tri_list                # each once, u < v < w, lexicographic
    assert all(v < n_tf for _, v, _ in tri_list)                       # every triangle has two TFs in front
    adj = G.adjacency(edges, p)
    assert adj.dtype == np.uint8 and np.array_equal(adj, A)
    assert G.tri_counts(adj, n_tf) == (st.tri, st.t3)
    t_e, m_e, c_e = G.edge_properties(edges, n_tf, p)                  # per edge: common neighbours = (A^2)_ab
    A2 = A @ A
    np.testing.assert_array_equal(t_e, [A2[a, b] for a, b in edges])
    assert t_e.sum() == 3 * st.tri
    np.testing.assert_array_equal(m_e, t_e > 0)
    for (a, b), t, c in zip(edges, t_e, c_e):
        d = min(deg[a], deg[b]) - 1
        assert c == (t / d if d > 0 else 0.0)


def test_stats_of_a_complete_candidate_graph():
    n_tf, p = 5, 8                                                     # every pair of C is an edge
    edges = np.array(enumerate_pairs(n_tf, p), dtype=np.int32)
    st = G.stats(edges, n_tf, p)
    assert (st.t3, st.t2, st.m) == (math.comb(5, 3), math.comb(5, 2) * 3, math.comb(5, 2))
    assert st.wedges == 5 * math.comb(7, 2) + 3 * math.comb(5, 2)
    with pytest.raises(ValueError):
        G.stats(np.array([[5, 6]]), n_tf, p)                           # no TF in the pair


def test_edge_properties_by_hand():
    n_tf, p = 3, 5                                                     # triangles {0, 1, 2} and {0, 1, 3}
    edges = np.array([[0, 1], [0, 2], [1, 2], [0, 3], [1, 3], [2, 4]], dtype=np.int32)
    t_e, m_e, c_e = G.edge_properties(edges, n_tf, p)
    np.testing.assert_array_equal(t_e, [2, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(m_e, [1, 1, 1, 1, 1, 0])
    # degrees 3, 3, 3, 2, 1: min(d_a - 1, d_b - 1) = 2, 2, 2, 1, 1, 0 (the last gives c = 0)
    np.testing.assert_allclose(c_e, [1.0, 0.5, 0.5, 1.0, 1.0, 0.0])
    assert G.stats(edges, n_tf, p) == G.Stats(2, 1, 1, 3, 3 * 3 + 1, 3 * 2 / 10)
    np.testing.assert_array_equal(G.triangles(edges, n_tf, p), [[0, 1, 2], [0, 1, 3]])
    shuffled = edges[[5, 2, 4, 0, 3, 1]]                               # the row order of the edges is free
    assert G.stats(shuffled, n_tf, p) == G.stats(edges, n_tf, p)
    np.testing.assert_array_equal(G.edge_properties(shuffled, n_tf, p)[0], t_e[[5, 2, 4, 0, 3, 1]])
