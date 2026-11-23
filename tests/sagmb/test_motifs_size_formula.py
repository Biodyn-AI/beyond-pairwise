"""Tests of the analytic triangle expectations and the size prediction (``sagmb.motifs.size_formula``).

* the N3 and N3b expectations against closed forms on regular graphs and against direct loops over the pairs and
  triples of a small irregular graph;
* the predicted size: 0.05 when the null world equals the null, an independent normal-tail expression, the
  Poisson form, non-finite cases;
* the clique limit against a direct count of triangles, wedges and edges in k disjoint cliques;
* the three agreement labels and 'not computed'.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_motifs_size_formula.py``
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pytest
from scipy import stats

from sagmb.motifs import size_formula as S
from sagmb.sim import intervals

# a small irregular network: TFs 0-3, non-TF genes 4-8; rows (a, b) with a a TF and a < b
N_TF, P = 4, 9
EDGES = np.array([(0, 1), (0, 2), (1, 2), (2, 3), (0, 4), (0, 5), (1, 4), (1, 6), (2, 4), (2, 5), (2, 7), (3, 5),
                  (3, 8)])


def cliques(k: int, m: int) -> np.ndarray:
    """The adjacency matrix of k disjoint cliques of size m."""
    adj = np.zeros((k * m, k * m), dtype=int)
    for c in range(k):
        adj[c * m:(c + 1) * m, c * m:(c + 1) * m] = 1
    np.fill_diagonal(adj, 0)
    return adj


def test_degrees_of_an_edge_list():
    d = S.degrees(EDGES, N_TF, P)
    assert d.d_tt.tolist() == [2, 2, 3, 1] and d.d_tn.tolist() == [2, 2, 3, 2]
    assert d.d_c.tolist() == [3, 3, 1, 1, 1] and d.deg.tolist() == [4, 4, 6, 3, 3, 3, 1, 1, 1]
    assert d.deg.sum() == 2 * len(EDGES) and d.d_tn.sum() == d.d_c.sum()
    with pytest.raises(ValueError):
        S.degrees([(4, 5)], N_TF, P)                    # an edge between two non-TF genes


def test_n3_expectation_closed_forms():
    assert S.n3_expectation([3] * 10) == pytest.approx((3 - 1) ** 3 / 6)        # d-regular: (d - 1)^3 / 6
    assert S.n3_expectation([5] * 6) == pytest.approx((6 - 2) ** 3 / 6)         # the complete graph on 6 nodes
    assert S.n3_expectation([3] * 10 + [0] * 7) == pytest.approx(8 / 6)         # nodes without an edge change nothing
    assert S.n3_expectation([4, 1, 1, 1, 1]) == pytest.approx((20 / 5 - 8 / 5) ** 3 / (6 * (8 / 5) ** 3))    # a star
    assert S.n3_expectation([1, 1]) == 0.0 and math.isnan(S.n3_expectation([0, 0, 0]))
    deg = S.degrees(EDGES, N_TF, P).deg                 # wedges W and edges E: W^3 / (6 E^3)
    wedges, n_edges = sum(d * (d - 1) // 2 for d in deg.tolist()), len(EDGES)
    assert S.n3_expectation(deg) == pytest.approx(wedges ** 3 / (6 * n_edges ** 3))


def test_n3b_expectation_against_loops_and_closed_forms():
    d = S.degrees(EDGES, N_TF, P)
    got = S.n3b_expectation(d.d_tt, d.d_tn, d.d_c)
    two_m, e_tn = int(d.d_tt.sum()), int(d.d_tn.sum())
    # E[T2] as the sum over TF pairs a < b and non-TF genes c of P(a-b) P(a-c) P(b-c) under the two-block model
    t2 = sum(d.d_tt[a] * d.d_tt[b] / two_m * d.d_tn[a] * dc / e_tn * d.d_tn[b] * (dc - 1) / e_tn
             for a, b in combinations(range(N_TF), 2) for dc in d.d_c.tolist())
    assert got.t2 == pytest.approx(t2, rel=1e-12)
    assert got.t3 == pytest.approx(sum(x * (x - 1) for x in d.d_tt.tolist()) ** 3 / (6 * two_m ** 3), rel=1e-12)
    assert got.t3 == pytest.approx(S.n3_expectation(d.d_tt), rel=1e-12)         # N3 on the TF-TF graph
    assert got.mu == pytest.approx(got.t2 + got.t3) and tuple(got) == (got.t3, got.t2, got.mu)
    # every TF joined to every TF and to each of h non-TF genes: (t - 2)^3 / 6 and (t - 1)^3 h / (2 t)
    t, h = 5, 7
    full = S.n3b_expectation([t - 1] * t, [h] * t, [t] * h)
    assert full.t3 == pytest.approx((t - 2) ** 3 / 6) and full.t2 == pytest.approx((t - 1) ** 3 * h / (2 * t))
    # no TF-TF edge: no triangle; no TF-non-TF edge: no T2; a non-TF gene of degree 1 closes no triangle
    assert S.n3b_expectation([0, 0, 0], [2, 1, 1], [2, 2]) == (0.0, 0.0, 0.0)
    assert S.n3b_expectation([2, 2, 2], [0, 0, 0], [0, 0]) == pytest.approx((1 / 6, 0.0, 1 / 6))
    assert S.n3b_expectation([1, 1], [2, 2], [1, 1, 1, 1]).t2 == 0.0
    with pytest.raises(ValueError):
        S.n3b_expectation([1, 1], [2, 2], [1, 1])       # the two sides count different TF-non-TF edges


def test_predicted_size():
    assert S.predicted_size(40.0, 6.0, 40.0, 6.0) == pytest.approx(2 * stats.norm.cdf(-1.96), rel=1e-12)
    assert S.predicted_size(40.0, 6.0, 40.0, 6.0) == pytest.approx(0.05, abs=1e-4)      # the null world is the null
    mu_w, s_w, mu_0, s_0 = 47.0, 9.0, 40.0, 6.0         # P(Tri outside mu_0 +- 1.96 sigma_0), Tri ~ N(mu_w, s_w)
    direct = stats.norm.sf(mu_0 + 1.96 * s_0, loc=mu_w, scale=s_w) + stats.norm.cdf(mu_0 - 1.96 * s_0, loc=mu_w,
                                                                                    scale=s_w)
    assert S.predicted_size(mu_w, s_w, mu_0, s_0) == pytest.approx(direct, rel=1e-12)
    assert S.predicted_size(33.0, s_w, mu_0, s_0) == pytest.approx(direct, rel=1e-12)   # symmetric in the shift
    assert S.predicted_size(400.0, 9.0, 40.0, 6.0) == pytest.approx(1.0)
    assert S.predicted_size(40.0, 0.5, 40.0, 6.0) < 1e-10                               # a world tighter than the null
    assert S.predicted_size(40.0, 12.0, 40.0, 6.0) == pytest.approx(2 * stats.norm.cdf(-0.98), rel=1e-12)
    out = S.predicted_size(np.array([40.0, 47.0]), np.array([6.0, 9.0]), 40.0, 6.0)     # arrays broadcast
    assert out.shape == (2,) and out[1] == pytest.approx(direct)
    for args in ((40.0, 0.0, 40.0, 6.0), (40.0, 6.0, 40.0, 0.0), (math.nan, 6.0, 40.0, 6.0),
                 (40.0, 6.0, math.inf, 6.0)):
        assert math.isnan(S.predicted_size(*args))


def test_poisson_form():
    assert S.poisson_size(47.0, 9.0, 36.0) == S.predicted_size(47.0, 9.0, 36.0, 6.0)
    assert S.poisson_size(36.0, 6.0, 36.0) == pytest.approx(0.05, abs=1e-4)     # a Poisson world with the null mean
    assert math.isnan(S.poisson_size(3.0, 2.0, 0.0)) and math.isnan(S.poisson_size(3.0, 2.0, -1.0))
    assert S.poisson_size(np.array([36.0, 47.0]), 6.0, 36.0).shape == (2,)


@pytest.mark.parametrize("k, m", [(1, 3), (2, 4), (3, 5), (4, 6)])
def test_clique_limit_against_a_direct_count(k, m):
    adj = cliques(k, m)
    n = k * m
    tri = sum(adj[i, j] and adj[j, l] and adj[i, l] for i, j, l in combinations(range(n), 3))
    deg = adj.sum(axis=1)
    wedges, n_edges = sum(d * (d - 1) // 2 for d in deg.tolist()), int(adj.sum()) // 2
    assert tri == k * math.comb(m, 3)
    assert tri / (wedges ** 3 / (6 * n_edges ** 3)) == pytest.approx(S.clique_limit(k, m), rel=1e-12)
    assert tri / S.n3_expectation(deg) == pytest.approx(S.clique_limit(k, m), rel=1e-12)


def test_clique_limit_values():
    assert S.clique_limit(1, 3) == 6.0 and S.clique_limit(4, 6) == pytest.approx(4 * 6 * 5 / 16)
    assert S.clique_limit(3, 100.5) == pytest.approx(3 * 100.5 * 99.5 / 98.5 ** 2)      # a mean size
    assert all(math.isnan(S.clique_limit(3, m)) for m in (2, 1, math.nan))


def test_agreement_labels():
    predicted = S.predicted_size(40.0, 6.0, 40.0, 6.0)                          # about 0.05
    assert S.agreement(*intervals.clopper_pearson(5, 100), predicted) == "consistent"
    assert S.agreement(*intervals.clopper_pearson(20, 100), predicted) == "formula under-predicts"
    assert S.agreement(*intervals.clopper_pearson(0, 200), predicted) == "formula over-predicts"
    assert S.agreement(0.02, predicted, predicted) == "consistent" == S.agreement(predicted, 0.09, predicted)
    assert S.agreement(0.02, 0.09, S.predicted_size(40.0, 0.0, 40.0, 6.0)) == "not computed"   # sigma_w = 0
    assert S.agreement(0.02, 0.09, S.predicted_size(40.0, 6.0, 40.0, 0.0)) == "not computed"   # sigma_0 = 0
    assert S.agreement(math.nan, math.nan, predicted) == "not computed"         # a rate without an interval
