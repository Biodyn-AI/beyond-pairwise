"""Tests of the closure-test truth and the triangle provenance (``sagmb.sim.motifs.dsep``; key ``sim.motifs_truth``).

* d-separation on chains, forks, colliders and descendants of colliders by hand;
* agreement with the zero pattern of the population partial correlations of linear SEMs with random weights on
  random small DAGs, and with a slow moralised-ancestral-graph search (also on a graph of the simulated size);
* the same zero pattern with the programs as nodes of the SEM and in every conditioning set: only G* matters;
* the truth of the tests of a triangle, the intersection-union null, and that a true FFL never has a holding null;
* one provenance class for each of the 64 arc patterns of three nodes; the two flags by hand and against a
  brute-force path search on random graphs with mutual arcs; program sharing.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_motifs_dsep.py``
"""
from __future__ import annotations

import itertools
from collections import Counter

import numpy as np
import pytest

from sagmb.common import rng
from sagmb.motifs import closure as C
from sagmb.sim.motifs import dsep as D


def parent_sets(arcs) -> dict:
    parents: dict = {}
    for s, t in np.asarray(arcs).reshape(-1, 2).tolist():
        parents.setdefault(t, set()).add(s)
    return parents


def slow_d_separated(parents: dict, u: int, v: int, given) -> bool:
    """Separation of u and v by the conditioning set in the moralised graph of their ancestral set."""
    cond = set() if given is None else {given}
    keep, stack = set(), [u, v, *cond]
    while stack:
        n = stack.pop()
        if n not in keep:
            keep.add(n)
            stack.extend(parents.get(n, ()))
    adj = {n: set() for n in keep}
    for n in keep:
        ps = parents.get(n, set())
        for q in ps:
            adj[n].add(q)
            adj[q].add(n)
            adj[q] |= ps - {q}
    seen, stack = {u}, [u]
    while stack:
        for m in adj[stack.pop()] - seen - cond:
            seen.add(m)
            stack.append(m)
    return v not in seen


def random_dag(g, p: int, density: float) -> np.ndarray:
    order = g.permutation(p)
    return np.array([(order[i], order[j]) for i in range(p) for j in range(i + 1, p) if g.random() < density],
                    dtype=int).reshape(-1, 2)


def tf_graph(label: str, n_tf: int, n_target: int, n_tt: int, n_tg: int) -> np.ndarray:
    """A random DAG of the generator's shape: TF-TF arcs along a random TF order and TF-target arcs."""
    g = rng(label)
    rank = g.permutation(n_tf)
    arcs: set = set()
    while len(arcs) < n_tt:
        a, b = (int(i) for i in g.choice(n_tf, 2, replace=False))
        arcs.add((a, b) if rank[a] < rank[b] else (b, a))
    while len(arcs) < n_tt + n_tg:
        arcs.add((int(g.integers(n_tf)), n_tf + int(g.integers(n_target))))
    return np.array(sorted(arcs))


def test_d_separation_by_hand():
    cases = [([(0, 1), (1, 2)], [(0, 2, None, False), (0, 2, 1, True), (0, 1, 2, False)]),               # chain
             ([(0, 1), (0, 2)], [(1, 2, None, False), (1, 2, 0, True)]),                                 # fork
             ([(0, 2), (1, 2)], [(0, 1, None, True), (0, 1, 2, False)]),                                 # collider
             ([(0, 2), (1, 2), (2, 3)], [(0, 1, None, True), (0, 1, 3, False), (0, 3, 2, True), (0, 3, 1, False)]),
             ([(3, 0), (3, 2), (4, 2), (4, 1)], [(0, 1, None, True), (0, 1, 2, False), (0, 1, 3, True)]),
             ([(0, 1), (1, 2), (0, 2)], [(0, 2, 1, False), (1, 2, 0, False), (0, 1, 2, False)]),         # FFL
             ([(0, 1), (1, 2), (1, 3)], [(2, 3, None, False), (2, 3, 1, True), (2, 3, 0, False), (0, 2, 3, False)])]
    for arcs, rows in cases:
        model = D.Model(arcs, 5)
        for u, v, given, expect in rows:
            assert model.d_separated(u, v, given) is expect and model.d_separated(v, u, given) is expect
            assert D.d_separated(np.array(arcs), 5, u, v, given) is expect
    with pytest.raises(ValueError):
        D.Model([(0, 1), (1, 0)], 3).d_separated(0, 2)                                   # a cycle
    with pytest.raises(ValueError):
        D.Model([(0, 1)], 3).d_separated(0, 1, 1)


def test_agrees_with_partial_correlations_of_linear_sems():
    g = rng("test.dsep.sem")
    n_sep = n_con = 0
    for _ in range(150):
        p = int(g.integers(4, 8))
        arcs = random_dag(g, p, g.uniform(0.15, 0.6))
        b = np.zeros((p, p))
        b[arcs[:, 0], arcs[:, 1]] = g.uniform(0.4, 0.9, len(arcs)) * g.choice([-1.0, 1.0], len(arcs))
        a = np.linalg.inv(np.eye(p) - b.T)                      # x = (I - B')^-1 eps
        cov = a @ a.T
        model, parents = D.Model(arcs, p), parent_sets(arcs)
        for u, v in itertools.combinations(range(p), 2):
            for w in [None] + [w for w in range(p) if w not in (u, v)]:
                index = [u, v] if w is None else [u, v, w]
                prec = np.linalg.inv(cov[np.ix_(index, index)])
                zero = abs(prec[0, 1]) / np.sqrt(prec[0, 0] * prec[1, 1]) < 1e-9
                assert model.d_separated(u, v, w) == zero == slow_d_separated(parents, u, v, w)
                n_sep, n_con = n_sep + zero, n_con + (not zero)
    assert n_sep > 2000 and n_con > 2000


def test_conditioning_on_the_programs_reduces_to_g_star():
    """Programs as nodes of the model, each a parent of at least two genes and all correlated through a common
    cause (a cell-type mean), each gene with at most one program: the partial correlation of two genes given every
    program, or every program and a third gene, is 0 exactly where the pair is d-separated in G* alone."""
    g = rng("test.dsep.programs")
    n_sep = n_con = n_open = 0
    for _ in range(40):
        p, k = int(g.integers(6, 9)), int(g.integers(2, 4))
        arcs = random_dag(g, p, g.uniform(0.15, 0.5))
        gene = 1 + k + np.arange(p)                             # node 0: the common cause; 1..k: the programs
        perm = g.permutation(p)
        prog = np.full(p, -1)
        prog[perm[:2 * k]] = np.arange(2 * k) % k               # two genes per program, then the others at random
        prog[perm[2 * k:]] = np.where(g.random(p - 2 * k) < 0.5, g.integers(k, size=p - 2 * k), -1)
        on = np.flatnonzero(prog >= 0)
        w = np.zeros((1 + k + p, 1 + k + p))                    # w[i, j]: weight of the arc i -> j
        w[0, 1:1 + k] = g.uniform(0.5, 1.0, k)
        w[1 + prog[on], gene[on]] = g.uniform(0.3, 0.8, len(on)) * g.choice([-1.0, 1.0], len(on))
        w[gene[arcs[:, 0]], gene[arcs[:, 1]]] = g.uniform(0.4, 0.9, len(arcs)) * g.choice([-1.0, 1.0], len(arcs))
        a = np.linalg.inv(np.eye(len(w)) - w.T)
        cov = a @ a.T                                           # population covariance of (cause, programs, genes)
        model = D.Model(arcs, p)
        for u, v in itertools.combinations(range(p), 2):
            for third in [None] + [t for t in range(p) if t not in (u, v)]:
                index = [gene[u], gene[v]] + ([] if third is None else [gene[third]]) + list(range(1, 1 + k))
                prec = np.linalg.inv(cov[np.ix_(index, index)])
                zero = abs(prec[0, 1]) / np.sqrt(prec[0, 0] * prec[1, 1]) < 1e-9
                assert model.d_separated(u, v, third) == zero
                n_sep, n_con = n_sep + zero, n_con + (not zero)
            # without the programs in the conditioning set, a pair that G* separates is still dependent
            n_open += model.d_separated(u, v) and abs(cov[gene[u], gene[v]]) > 1e-9
    assert n_sep > 1000 and n_con > 1000 and n_open > 200


def test_truths_triangle_null_and_true_ffls():
    n_tf, p = 163, 2200                                         # the size of the largest simulated graph
    arcs = tf_graph("test.dsep.ffl", n_tf, p - n_tf, 245, 2445)
    has, parents = set(map(tuple, arcs.tolist())), parent_sets(arcs)
    children: dict = {}
    for s, t in arcs.tolist():
        children.setdefault(s, []).append(t)
    ffl = {tuple(sorted((a, b, c))) for a, b in has for c in children.get(b, ()) if (a, c) in has}
    g = rng("test.dsep.ffl.triangles")
    other = set()
    for a, b in arcs[g.choice(len(arcs), 400)].tolist():        # siblings, co-parents and unrelated TFs
        for third in (g.choice(children[a]), g.choice(sorted(parents[b])), g.integers(n_tf)):
            row = tuple(sorted({a, b, int(third)}))
            if len(row) == 3 and row[1] < n_tf:
                other.add(row)
    tri = np.array(sorted(ffl | other))
    t = C.tests(tri, n_tf)
    truths = D.test_truths(arcs, p, t)
    slow = [slow_d_separated(parents, u, v, w if giv else None) for u, v, w, giv in zip(*(x.tolist() for x in t[1:]))]
    assert truths.tolist() == slow and 0.1 < truths.mean() < 0.9
    assert np.array_equal(truths, D.test_truths(D.Model(arcs, p), p, t))
    null = D.triangle_null(t, truths, len(tri))
    assert null.tolist() == [bool(truths[t.tri == i].any()) for i in range(len(tri))]
    is_ffl = np.array([row in ffl for row in map(tuple, tri.tolist())])
    assert is_ffl.sum() >= 5 and not null[is_ffl].any() and null[~is_ffl].any()
    assert np.array_equal(D.provenance(arcs, None, np.zeros((p, 0)), tri)[0] == D.FFL, is_ffl)
    none = D.test_truths(np.zeros((0, 2), dtype=int), p, t)                              # regulation 'none'
    assert none.all() and D.triangle_null(t, none, len(tri)).all()


CANONICAL = {"ffl": {(0, 1), (1, 2), (0, 2)}, "cascade": {(0, 1), (1, 2)}, "common_regulator": {(0, 1), (0, 2)},
             "co_regulation": {(0, 2), (1, 2)}, "one_arc": {(0, 1)}, "none": set()}


def test_every_arc_pattern_has_one_class():
    assert D.CLASSES == ("ffl", "cascade", "common_regulator", "co_regulation", "one_arc", "none", "mutual")
    assert [D.CLASSES[c] for c in (D.FFL, D.CASCADE, D.COMMON_REGULATOR, D.CO_REGULATION, D.ONE_ARC, D.NONE,
                                   D.MUTUAL)] == list(D.CLASSES)
    found, load = Counter(), np.zeros((3, 1))
    for states in itertools.product(range(4), repeat=3):        # per pair: no arc, forward, backward, both
        arcs = set()
        for (a, b), s in zip(((0, 1), (0, 2), (1, 2)), states):
            arcs |= set(((), ((a, b),), ((b, a),), ((a, b), (b, a)))[s])
        if 3 in states:
            expect = ["mutual"]
        else:                                                   # relabel the nodes onto the single-arc patterns
            expect = [name for name, canon in CANONICAL.items()
                      if any({(s[a], s[b]) for a, b in arcs} == canon for s in itertools.permutations(range(3)))]
        if not expect:                                          # the two directed 3-cycles
            with pytest.raises(ValueError):
                D.provenance(sorted(arcs), None, load, [[0, 1, 2]])
            found["cycle"] += 1
            continue
        code = D.provenance(sorted(arcs), None, load, [[0, 1, 2]])[0]
        forward = [x for x in sorted(arcs) if x[0] < x[1] or (x[1], x[0]) not in arcs]
        split = D.provenance(forward, sorted(arcs - set(forward)), load, [[0, 1, 2]])[0]
        assert len(expect) == 1 and D.CLASSES[code[0]] == expect[0] == D.CLASSES[split[0]]
        found[expect[0]] += 1
    assert found == {"mutual": 37, "ffl": 6, "cascade": 6, "common_regulator": 3, "co_regulation": 3, "one_arc": 6,
                     "none": 1, "cycle": 2}


def test_flags_and_program_sharing_by_hand():
    def flags(arcs, mutual=None):
        out = D.provenance(arcs, mutual, np.zeros((8, 0)), [[0, 1, 2]])
        return bool(out[2][0]), bool(out[3][0])

    assert flags([(5, 0), (5, 1)]) == (True, False)             # a common parent outside the triangle
    assert flags([(2, 0), (2, 1)]) == (False, False)            # the common parent is the third gene
    assert flags([(0, 5), (5, 1)]) == (False, True)             # 0 -> 5 -> 1
    assert flags([(0, 2), (2, 1)]) == (False, False)            # the path runs through the third gene only
    assert flags([(0, 1)]) == (False, False)                    # a direct arc is no path of length 2
    assert flags([(1, 5), (5, 6), (6, 2)]) == (False, True)
    assert flags([(5, 0), (5, 6), (6, 1)]) == (False, False)    # a common ancestor is neither
    assert flags([(0, 5), (5, 1)], mutual=[(5, 0)]) == (True, True)                      # a graph with a cycle
    load = np.zeros((6, 2))
    load[[0, 1, 2, 4], 0], load[3, 1] = [0.5, -0.4, 0.3, 0.6], 0.7
    tri = [[0, 1, 2], [0, 1, 3], [0, 1, 5], [0, 1, 4]]
    assert D.provenance(np.zeros((0, 2), dtype=int), None, load, tri)[1].tolist() == [True, False, False, True]
    out = D.provenance(np.zeros((0, 2), dtype=int), None, np.zeros((6, 0)), tri)
    assert (out[0] == D.NONE).all() and not (out[1].any() or out[2].any() or out[3].any())
    empty = C.tests(np.zeros((0, 3), dtype=int), 3)             # a network without a triangle
    assert all(len(x) == 0 for x in D.provenance([(0, 1)], None, load, np.zeros((0, 3), dtype=int)))
    assert len(D.test_truths([(0, 1)], 6, empty)) == 0 and len(D.triangle_null(empty, np.zeros(0, dtype=bool), 0)) == 0


def test_flags_against_brute_force():
    def outside_path(arcs: set, s: int, t: int, tri: tuple) -> bool:
        stack = [(c, {c}) for q, c in arcs if q == s and c not in tri]
        while stack:
            n, seen = stack.pop()
            for q, c in arcs:
                if q == n and c == t:
                    return True
                if q == n and c not in tri and c not in seen:
                    stack.append((c, seen | {c}))
        return False

    g = rng("test.dsep.flags")
    totals = np.zeros(2, dtype=int)
    for i in range(60):
        p = 7
        arcs = random_dag(g, p, 0.3)
        mutual = arcs[g.random(len(arcs)) < 0.3][:, ::-1] if i % 2 else None             # every other graph has cycles
        every = set(map(tuple, arcs.tolist())) | (set(map(tuple, mutual.tolist())) if i % 2 else set())
        parents = {n: {s for s, t in every if t == n} for n in range(p)}
        tri = np.array(list(itertools.combinations(range(p), 3)))
        _, _, common, outside = D.provenance(arcs, mutual, np.zeros((p, 0)), tri)
        for row, c, o in zip(map(tuple, tri.tolist()), common, outside):
            assert c == any((parents[a] & parents[b]) - set(row) for a, b in itertools.combinations(row, 2))
            assert o == any(outside_path(every, s, t, row) for s, t in itertools.permutations(row, 2))
        totals += [common.sum(), outside.sum()]
    assert totals.min() > 100
