"""Closure-test truth and triangle provenance in the true model of the C3 generator (``sim.motifs_truth``).

The true model (``sim.motifs_generator``) is linear: x = (I - B')^-1 (Lambda f + eps), with the regulatory digraph
G* (the arcs of B) over the genes and each program a parent of the genes that load on it; donor offsets are part
of the programs f.

Closure-test truth.  For every test of ``motifs.closure_test`` (a pair {u, v} and its conditioning set: the
programs, or the programs and the third node w) the truth is whether u and v are d-separated given that set in
the true model.  Every program is a root of the model and belongs to the conditioning set of every test: it blocks
each path through it and opens none (a root is neither a collider nor a descendant of one).  So the pair is
d-separated given the programs (and w) exactly when it is d-separated given the empty set (or {w}) in G* alone,
and only G* is needed.  In a DAG, with a node counted among its own ancestors:

* given the empty set, u and v are d-connected iff they have a common ancestor;
* given {w}, they are d-connected iff (a) some node reaches both u and v by directed paths that avoid w, or
  (b) each of u and v is reached, by a directed path that avoids w, from a proper ancestor of w (the walk
  u <- ... <- s -> ... -> w <- ... <- t -> ... -> v with its only collider at w; s may be u and t may be v).

:class:`Model` holds the parent and child sets and the ancestor sets of G* as integer bit sets, computed once per
graph, so that a test costs a few integer operations.  :func:`test_truths` gives the truth of every test (True =
d-separated, the null of the test holds) and :func:`triangle_null` whether the intersection-union null of a
triangle holds (at least one of its tests is d-separated).

Triangle provenance.  :func:`provenance` reads the arcs of G* among the three genes of a triangle on unordered
pairs carrying 0, 1 or 2 arcs (2 arcs: a mutual pair of arm PSI) and gives one class of ``CLASSES`` per triangle,
whether the three genes load on one common program, and two flags: two of the three genes have a common parent
outside the triangle; a directed path of length at least 2 joins two of the genes through nodes outside the
triangle.  With mutual arcs the graph has cycles; provenance works there, d-separation is not defined here.
"""
from __future__ import annotations

import numpy as np

from sagmb.motifs.closure import Tests

CLASSES = ("ffl", "cascade", "common_regulator", "co_regulation", "one_arc", "none", "mutual")
FFL, CASCADE, COMMON_REGULATOR, CO_REGULATION, ONE_ARC, NONE, MUTUAL = range(7)


class Model:
    """A digraph over the genes 0..p-1 from its arcs ``(source, target)``, as bit sets (Python integers).

    ``par[i]`` and ``chi[i]`` are the parents and children of gene i, ``bit[i] = 1 << i``; ``acyclic`` says whether
    the graph is a DAG, and then ``anc[i]`` holds the ancestors of i, i included (``anc`` is None otherwise).
    Duplicate arcs count once; a self-loop is an error.
    """

    def __init__(self, arcs, p: int):
        a = np.asarray(arcs, dtype=np.int64).reshape(-1, 2)
        p = int(p)
        if a.size and (a.min() < 0 or a.max() >= p):
            raise ValueError("an arc names a gene outside 0..p-1")
        if np.any(a[:, 0] == a[:, 1]):
            raise ValueError("a self-loop is not an arc of G*")
        self.p = p
        self.arcs = np.unique(a, axis=0)
        self.bit = bit = [1 << i for i in range(p)]
        self.par = par = [0] * p
        self.chi = chi = [0] * p
        parents: list[list[int]] = [[] for _ in range(p)]
        children: list[list[int]] = [[] for _ in range(p)]
        for s, t in self.arcs.tolist():
            par[t] |= bit[s]
            chi[s] |= bit[t]
            parents[t].append(s)
            children[s].append(t)
        # topological order (sources first); the graph is a DAG iff every node gets a place
        waiting = [len(q) for q in parents]
        stack = [i for i in range(p) if not waiting[i]]
        order = []
        while stack:
            s = stack.pop()
            order.append(s)
            for t in children[s]:
                waiting[t] -= 1
                if not waiting[t]:
                    stack.append(t)
        self.acyclic = len(order) == p
        self.anc: list[int] | None = None
        if self.acyclic:
            self.anc = anc = [0] * p
            for i in order:
                found = bit[i]
                for q in parents[i]:
                    found |= anc[q]
                anc[i] = found
        self._up_memo: dict[tuple[int, int], int] = {}

    def _up(self, start: int, blocked: int) -> int:
        """Bit set of the nodes with a directed path to ``start`` that avoids the nodes of the bit set ``blocked``
        (``start`` itself included)."""
        key = (start, blocked)
        seen = self._up_memo.get(key)
        if seen is None:
            seen = self.bit[start]
            stack = [start]
            while stack:
                new = self.par[stack.pop()] & ~seen & ~blocked
                seen |= new
                while new:
                    low = new & -new
                    stack.append(low.bit_length() - 1)
                    new ^= low
            self._up_memo[key] = seen
        return seen

    def _anc_avoiding(self, u: int, w: int) -> int:
        """Ancestors of u (u included) by directed paths that avoid w, in a DAG."""
        if not self.anc[u] & self.bit[w]:
            return self.anc[u]                  # w is no ancestor of u, so no path into u passes through it
        return self._up(u, self.bit[w])

    def d_separated(self, u: int, v: int, given: int | None = None) -> bool:
        """Whether u and v are d-separated given the empty set (``given=None``) or given the node ``given``."""
        if not self.acyclic:
            raise ValueError("d-separation is defined here for an acyclic graph only")
        if u == v or given == u or given == v:
            raise ValueError("u, v and the conditioning node must differ")
        if given is None:
            return not self.anc[u] & self.anc[v]
        a_u, a_v = self._anc_avoiding(u, given), self._anc_avoiding(v, given)
        if a_u & a_v:
            return False
        above_w = self.anc[given] ^ self.bit[given]
        return not (a_u & above_w and a_v & above_w)

    def common_parent(self, x: int, y: int, z: int) -> bool:
        """Whether x and y have a common parent other than z."""
        return bool(self.par[x] & self.par[y] & ~self.bit[z])

    def outside_path(self, x: int, y: int, z: int) -> bool:
        """Whether a directed path x -> t_1 -> ... -> t_m -> y, m >= 1, exists with no t_i among x, y and z."""
        first = self.chi[x] & ~self.bit[y] & ~self.bit[z]
        if not first:
            return False
        if self.acyclic:
            first &= self.anc[y]
            if not first:
                return False
            if not self.anc[y] & self.bit[z] or first & ~self.anc[z]:
                return True                     # a path from a child of x to y that cannot pass through z
        return bool(first & self._up(y, self.bit[x] | self.bit[z]))


def _model(arcs, p: int) -> Model:
    return arcs if isinstance(arcs, Model) else Model(arcs, p)


def d_separated(arcs, p: int, u: int, v: int, given: int | None = None) -> bool:
    """Whether u and v are d-separated in G* given the empty set or the node ``given``; in the true model this is
    d-separation given the programs, or the programs and ``given``.  ``arcs`` is int ``(E, 2)`` (source, target) or
    a :class:`Model`."""
    return _model(arcs, p).d_separated(u, v, given)


def test_truths(arcs, p: int, tests: Tests) -> np.ndarray:
    """bool ``(n_tests,)``: True where the pair of the test is d-separated given its conditioning set (the null of
    the test holds in the true model)."""
    model = _model(arcs, p)
    out = np.empty(len(tests.u), dtype=bool)
    memo: dict[tuple[int, int, int | None], bool] = {}
    rows = zip(np.asarray(tests.u).tolist(), np.asarray(tests.v).tolist(), np.asarray(tests.w).tolist(),
               np.asarray(tests.given_w).tolist())
    for i, (u, v, w, g) in enumerate(rows):
        key = (u, v, w if g else None)
        truth = memo.get(key)
        if truth is None:
            truth = memo[key] = model.d_separated(*key)
        out[i] = truth
    return out


def triangle_null(tests: Tests, truths: np.ndarray, n_tri: int) -> np.ndarray:
    """bool ``(n_tri,)``: True where the intersection-union null of the triangle holds, that is where at least one
    of its tests is d-separated."""
    return np.bincount(np.asarray(tests.tri, dtype=np.intp), weights=np.asarray(truths, dtype=bool),
                       minlength=n_tri) > 0


def provenance(arcs, mutual, loadings: np.ndarray, triangles: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(class_code, shares_program, common_parent, outside_path)`` of every triangle (rows of three genes).

    ``arcs`` are the arcs of G*, ``mutual`` the reverse arcs of arm PSI (int ``(M, 2)`` (source, target), or None;
    a reverse arc whose weight the rescaling set to 0 is no arc of the true model, and the caller leaves it out)
    and ``loadings`` the true loadings ``(p, k0)``.  ``class_code`` (int8) indexes ``CLASSES``, from the arcs
    among the three genes:

    * 'mutual': some pair carries both arcs;
    * 'ffl': three single-arc pairs (a transitive triple);
    * 'cascade': two arcs forming a directed path; 'common_regulator': two arcs out of one node;
      'co_regulation': two arcs into one node;
    * 'one_arc', 'none'.

    ``shares_program``: the three genes have a non-zero loading on one common program.  ``common_parent``: two of
    the three genes have a common parent (by the arcs of G*, reverse arcs included; programs are not counted) that
    is not the third.  ``outside_path``: for two of the genes x and y, in either direction, a directed path
    x -> ... -> y of length at least 2 exists whose inner nodes are all outside the triangle.

    Three single arcs that form a directed cycle have no class and raise an error; they cannot occur, because the
    single arcs of G* follow one order of the TFs.
    """
    load = np.asarray(loadings)
    p = load.shape[0]
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    rev = np.zeros((0, 2), dtype=np.int64) if mutual is None else np.asarray(mutual, dtype=np.int64).reshape(-1, 2)
    model = Model(np.concatenate([np.asarray(arcs, dtype=np.int64).reshape(-1, 2), rev]), p)
    keys = model.arcs[:, 0] * p + model.arcs[:, 1]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]

    def arc(s: np.ndarray, t: np.ndarray) -> np.ndarray:
        return np.isin(s * p + t, keys).astype(np.int8)

    ab, ba, ac, ca, bc, cb = arc(a, b), arc(b, a), arc(a, c), arc(c, a), arc(b, c), arc(c, b)
    two = (ab + ba == 2) | (ac + ca == 2) | (bc + cb == 2)
    n_arcs = ab + ba + ac + ca + bc + cb
    max_out = np.maximum(np.maximum(ab + ac, ba + bc), ca + cb)
    max_in = np.maximum(np.maximum(ba + ca, ab + cb), ac + bc)
    if np.any(~two & (n_arcs == 3) & (max_out < 2)):
        raise ValueError("three single arcs of a triangle form a directed cycle")
    code = np.select(
        [two, n_arcs == 3, (n_arcs == 2) & (max_out == 2), (n_arcs == 2) & (max_in == 2), n_arcs == 2, n_arcs == 1],
        [MUTUAL, FFL, COMMON_REGULATOR, CO_REGULATION, CASCADE, ONE_ARC], default=NONE).astype(np.int8)

    loads = load != 0
    shares_program = (loads[a] & loads[b] & loads[c]).any(axis=1)

    common = np.zeros(len(tri), dtype=bool)
    outside = np.zeros(len(tri), dtype=bool)
    for i, (x, y, z) in enumerate(tri.tolist()):
        turns = ((x, y, z), (x, z, y), (y, z, x))
        common[i] = any(model.common_parent(*t) for t in turns)
        outside[i] = any(model.outside_path(s, t, r) or model.outside_path(t, s, r) for s, t, r in turns)
    return code, shares_program, common, outside


# the name starts with 'test': keep pytest from collecting it where a test module imports it by name
test_truths.__test__ = False
