"""Tests of the association estimator (``sagmb.assoc.estimator``; keys ``assoc.estimator``, ``assoc.bootstrap``
(5), ``assoc.sensitivities`` (method of moments), ``sim.assoc_methods`` (P, P-split, P-latent, MoM)).

* the rank-inverse-normal transform against ``scipy.stats.rankdata`` and ``scipy.special.ndtri`` column by column,
  bit for bit: ties, missing values, constant and empty columns, infinities, the columns that leave the radix sort
  (an extreme outlier, a range below the smallest normal number), every memory layout, in place, several table
  blocks;
* the weighted Pearson correlation against ``numpy.cov(aweights=)`` and ``statsmodels`` ``DescrStatsW``, with
  pairwise deletion, grouped and crossed weights, a large common offset;
* the bivariate normal distribution function against ``scipy.stats.multivariate_normal``;
* the tetrachoric correlation against its closed form at prevalence 1/2, a brute-force maximisation of the table
  likelihood on a grid (cell probabilities from ``scipy``), a root search with ``scipy.optimize.brentq``, rows
  repeated by their integer weights, and a known latent correlation on a large table; the boundary, the undefined
  and the failed cases;
* the biserial correlation against its definition written with ``numpy`` and ``scipy.stats.norm``, and a known
  latent correlation;
* the block evaluation (point estimate, bootstrap layout, crossed weights; continuous and 0/1) against an estimator
  written here with loops over splits; the recovery of rho under additive errors, continuous and latent;
* the z average, the disattenuation and its clip, P-split, the method of moments (a loop and a simulation with
  correlated errors), the missing shares.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_assoc_estimator.py``
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ndtri
from scipy.stats import multivariate_normal, norm, rankdata
from statsmodels.stats.weightstats import DescrStatsW

from sagmb.assoc import estimator as E
from sagmb.common import rng

CELLS = ((1, 1), (1, 0), (0, 1), (0, 0))


# ----------------------------------------------------------------------------
# Slow references
# ----------------------------------------------------------------------------


def rin_reference(x) -> np.ndarray:
    """Average ranks over the defined values of each column, then Phi^-1((rank - 1/2) / n)."""
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan)
    for j in range(x.shape[1]):
        ok = ~np.isnan(x[:, j])
        if ok.any():
            out[ok, j] = ndtri((rankdata(x[ok, j], method="average") - 0.5) / ok.sum())
    return out


def _used(x, y, w):
    ok = ~(np.isnan(x) | np.isnan(y))
    w = np.ones(x.size) if w is None else np.asarray(w, dtype=float)
    return x[ok], y[ok], w[ok]


def slow_corr(x, y, w=None) -> float:
    x, y, w = _used(x, y, w)
    if w.sum() <= 0:
        return math.nan
    c = np.cov(x, y, aweights=w, ddof=0)
    return c[0, 1] / math.sqrt(c[0, 0] * c[1, 1]) if c[0, 0] > 1e-13 and c[1, 1] > 1e-13 else math.nan


def slow_table(m1, m2, w=None) -> list[float]:
    m1, m2, w = _used(m1, m2, w)
    return [float(w[(m1 == a) & (m2 == b)].sum()) for a, b in CELLS]


def bvn_scipy(a: float, b: float, rho: float) -> float:
    return float(multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]).cdf([a, b]))


def cell_probabilities(p1: float, p2: float, rho: float) -> list[float]:
    """Probabilities of (1, 1), (1, 0), (0, 1), (0, 0) when m = 1 above the threshold of prevalence p."""
    h1, h2 = norm.ppf(1.0 - p1), norm.ppf(1.0 - p2)
    p00 = bvn_scipy(h1, h2, rho)
    return [1.0 - norm.cdf(h1) - norm.cdf(h2) + p00, norm.cdf(h2) - p00, norm.cdf(h1) - p00, p00]


def table_loglik(table, rho: float) -> float:
    """The multinomial log-likelihood of a table at rho, the thresholds at its margins."""
    tot = sum(table)
    total = 0.0
    for count, p in zip(table, cell_probabilities((table[0] + table[1]) / tot, (table[0] + table[2]) / tot, rho)):
        if count > 0:
            if p <= 0:
                return -math.inf
            total += count * math.log(p)
    return total


def slow_tetrachoric(table) -> float:
    n11, n10, n01, n00 = table
    tot = n11 + n10 + n01 + n00
    if tot <= 0 or (n11 + n10) in (0, tot) or (n11 + n01) in (0, tot):
        return math.nan
    if n10 == 0 or n01 == 0:
        return 0.999
    if n11 == 0 or n00 == 0:
        return -0.999
    p1, p2 = (n11 + n10) / tot, (n11 + n01) / tot

    def gap(rho):
        return cell_probabilities(p1, p2, rho)[0] - n11 / tot
    if gap(0.999) <= 0:
        return 0.999
    if gap(-0.999) >= 0:
        return -0.999
    return brentq(gap, -0.999, 0.999, xtol=1e-13)


def slow_biserial(x, m, w=None) -> float:
    r = slow_corr(x, m, w)
    _, mm, ww = _used(x, m, w)
    if ww.sum() <= 0:
        return math.nan
    p = float(np.average(mm, weights=ww))
    return r * math.sqrt(p * (1 - p)) / norm.pdf(norm.ppf(p)) if 0 < p < 1 else math.nan


def slow_z_average(values) -> tuple[float, int]:
    z = [math.atanh(min(max(v, -0.999), 0.999)) for v in values if not math.isnan(v)]
    return (math.tanh(sum(z) / len(z)) if z else math.nan), len(z)


def slow_replicate(x1, x2, y1, y2, w=None, binary_y=False) -> dict:
    """The estimator of one replicate with loops over its splits."""
    cols = range(x1.shape[1])
    rel_x = [slow_corr(x1[:, r], x2[:, r], w) for r in cols]
    if binary_y:
        rel_y = [slow_tetrachoric(slow_table(y1[:, r], y2[:, r], w)) for r in cols]
        cross = [(slow_biserial(x1[:, r], y2[:, r], w) + slow_biserial(x2[:, r], y1[:, r], w)) / 2 for r in cols]
    else:
        rel_y = [slow_corr(y1[:, r], y2[:, r], w) for r in cols]
        cross = [(slow_corr(x1[:, r], y2[:, r], w) + slow_corr(x2[:, r], y1[:, r], w)) / 2 for r in cols]
    out = {"rel_x_split": rel_x, "rel_y_split": rel_y, "r_cross_split": cross}
    (out["rel_x"], out["n_rel_x"]), (out["rel_y"], out["n_rel_y"]) = slow_z_average(rel_x), slow_z_average(rel_y)
    out["r_cross"], out["n_cross"] = slow_z_average(cross)
    out["rhohat"], out["clipped"] = math.nan, False
    if out["rel_x"] > 0 and out["rel_y"] > 0 and not math.isnan(out["r_cross"]):
        raw = out["r_cross"] / math.sqrt(out["rel_x"] * out["rel_y"])
        out["rhohat"], out["clipped"] = min(max(raw, -0.999), 0.999), abs(raw) > 0.999
    return out


def check_block(block: E.PairBlock, slow: list[dict]) -> None:
    for name in ("rel_x", "rel_y", "r_cross", "rhohat"):
        np.testing.assert_allclose(getattr(block, name), [s[name] for s in slow], rtol=0, atol=2e-9, err_msg=name)
    for name in ("n_rel_x", "n_rel_y", "n_cross", "clipped"):
        np.testing.assert_array_equal(getattr(block, name), [s[name] for s in slow], err_msg=name)
    np.testing.assert_allclose(block.z, np.arctanh([s["rhohat"] for s in slow]), rtol=0, atol=2e-8)
    for name in ("rel_x", "rel_y", "r_cross"):
        np.testing.assert_allclose(getattr(block.split, name), [s[name + "_split"] for s in slow], rtol=0, atol=2e-9)
    assert not block.failed.any()


def half_scores(label: str, n: int, nsplit: int, rho: float = 0.4, rel: float = 0.5):
    """True values with correlation rho and half-scores with independent errors of reliability ``rel``."""
    gen = rng(label)
    tx = gen.standard_normal(n)
    ty = rho * tx + math.sqrt(1 - rho * rho) * gen.standard_normal(n)
    sd = math.sqrt(1 / rel - 1)
    return tuple(t[:, None] + sd * gen.standard_normal((n, nsplit)) for t in (tx, tx, ty, ty))


def pigeonhole(label: str, n: int, ncol: int) -> np.ndarray:
    """Integer edge weights (n, ncol): the product of a multinomial count of the edge's TF and of its target."""
    gen = rng(label)
    tf, tg = gen.integers(0, 6, n), gen.integers(0, 40, n)
    return gen.multinomial(6, np.full(6, 1 / 6), ncol).T[tf] * gen.multinomial(40, np.full(40, 1 / 40), ncol).T[tg]


# ----------------------------------------------------------------------------
# 1. Rank-inverse-normal transform
# ----------------------------------------------------------------------------


def rin_cases(n: int = 400) -> np.ndarray:
    gen = rng("test.assoc_estimator.rin")
    z = gen.standard_normal((n, 12))
    x = z.copy()
    x[gen.random(n) < 0.2, 1] = np.nan                           # missing values
    x[:, 2] = np.round(z[:, 2], 1)                               # ties
    x[:, 3] = np.where(z[:, 3] < 0.7, 0.0, z[:, 3])              # one large block of ties
    x[::2, 3] = np.abs(x[::2, 3]) * -1.0                         # with -0.0 next to 0.0
    x[:, 4] = 3.25                                               # constant
    x[:, 5] = np.nan                                             # no value
    x[:, 6] = np.nan
    x[17, 6] = -2.0                                              # one value
    x[5, 7], x[9, 7], x[11, 7] = np.inf, -np.inf, np.inf         # infinities are values
    x[:, 8] = 1e-3 * z[:, 8]
    x[3, 8] = 1e12                                               # an outlier: the merge sort
    x[:, 9] = gen.integers(0, 2000, n) * 5e-324                  # a range below the smallest normal number
    x[:, 10] = gen.integers(0, 4, n)                             # few distinct values
    x[gen.random(n) < 0.5, 10] = np.nan
    x[:, 11] = np.exp(4.0 * z[:, 11])                            # a long tail
    return x


def test_rin_equals_the_rank_reference_bit_for_bit():
    x = rin_cases()
    ref = rin_reference(x)
    out = E.rin(x)
    assert out.flags.f_contiguous and out.dtype == np.float64
    np.testing.assert_array_equal(out, ref)
    np.testing.assert_array_equal(E.rin(np.asfortranarray(x)), ref)
    np.testing.assert_array_equal(E.rin(x[::2, ::-1]), rin_reference(x[::2, ::-1]))      # a strided view
    np.testing.assert_array_equal(E.rin(x[:, 0]), ref[:, 0])                             # one axis
    np.testing.assert_array_equal(E.rin(x[:, 10].astype(np.float32)), ref[:, 10])
    for order in ("C", "F"):                                                             # in place
        y = x.copy(order=order)
        assert E.rin(y, out=y) is y
        np.testing.assert_array_equal(y, ref)
    buf = np.empty_like(x)
    assert E.rin(x, out=buf) is buf
    np.testing.assert_array_equal(buf, ref)
    with pytest.raises(ValueError):
        E.rin(x, out=np.empty((3, 3)))
    assert E.rin(np.empty((0, 4))).shape == (0, 4) and E.rin(np.empty((5, 0))).shape == (5, 0)


def test_rin_one_sort_gives_the_precomputed_normal_scores():
    gen = rng("test.assoc_estimator.rin_sort")
    x = gen.standard_normal((5000, 3))
    out = E.rin(x)
    scores = ndtri((np.arange(5000) + 0.5) / 5000)
    for j in range(3):
        np.testing.assert_array_equal(out[np.argsort(x[:, j]), j], scores)
    np.testing.assert_array_equal(out, rin_reference(x))
    # a monotone change of the scores changes nothing; ties share the score of their average rank
    np.testing.assert_array_equal(E.rin(np.exp(x)), out)
    np.testing.assert_allclose(E.rin(np.array([2.0, 7.0, 2.0, 9.0])), ndtri((np.array([1.5, 3, 1.5, 4]) - 0.5) / 4))


def test_rin_with_many_missing_counts_and_several_table_blocks(monkeypatch):
    gen = rng("test.assoc_estimator.rin_counts")
    x = gen.standard_normal((60, 23))
    for j in range(23):
        x[gen.permutation(60)[:(j * 5) % 37], j] = np.nan
    ref = rin_reference(x)
    np.testing.assert_array_equal(E.rin(x), ref)
    monkeypatch.setattr(E, "_TABLE_BYTES", 3 * 8 * 121)          # three tables per kernel call
    np.testing.assert_array_equal(E.rin(x), ref)
    np.testing.assert_array_equal(E.rin(np.asfortranarray(x)), ref)


# ----------------------------------------------------------------------------
# 2. Pearson
# ----------------------------------------------------------------------------


def pearson_data(n: int = 300, ncol: int = 6):
    gen = rng("test.assoc_estimator.pearson")
    x = gen.standard_normal((n, ncol))
    y = 0.6 * x + gen.standard_normal((n, ncol)) * np.linspace(0.3, 2.0, ncol)
    return gen, x, y


def test_pearson_against_numpy_and_statsmodels():
    gen, x, y = pearson_data()
    r = E.pearson(x, y)
    np.testing.assert_allclose(r, [np.corrcoef(x[:, c], y[:, c])[0, 1] for c in range(6)], rtol=0, atol=1e-13)
    assert isinstance(E.pearson(x[:, 0], y[:, 0]), float) and E.pearson(x[:, 0], y[:, 0]) == pytest.approx(r[0])
    w1 = gen.gamma(1.0, size=300)
    w2 = pigeonhole("test.assoc_estimator.pearson_w", 300, 6)
    for w, col in ((w1, lambda c: w1), (w2, lambda c: w2[:, c])):
        r = E.pearson(x, y, w)
        for c in range(6):
            cov = np.cov(x[:, c], y[:, c], aweights=col(c))
            assert r[c] == pytest.approx(cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]), abs=1e-12)
            stats = DescrStatsW(np.column_stack([x[:, c], y[:, c]]), weights=col(c))
            assert r[c] == pytest.approx(stats.corrcoef[0, 1], abs=1e-12)
    # integer weights are frequencies
    assert E.pearson(x[:, 0], y[:, 0], w2[:, 0]) == pytest.approx(
        np.corrcoef(np.repeat(x[:, 0], w2[:, 0]), np.repeat(y[:, 0], w2[:, 0]))[0, 1], abs=1e-12)


def test_pearson_pairwise_deletion_weight_groups_and_undefined_cases():
    gen, x, y = pearson_data()
    x[gen.random(x.shape) < 0.1] = np.nan
    y[gen.random(y.shape) < 0.15] = np.nan
    w = pigeonhole("test.assoc_estimator.pearson_groups", 300, 3).astype(float)
    r = E.pearson(x, y, w)                                       # weight column g serves the pairs 2 g and 2 g + 1
    np.testing.assert_allclose(r, [slow_corr(x[:, c], y[:, c], w[:, c // 2]) for c in range(6)], rtol=0, atol=1e-12)
    np.testing.assert_allclose(E.pearson(np.asfortranarray(x), y[:, ::1], w), r, rtol=0, atol=0)
    np.testing.assert_allclose(E.pearson(x, y), [slow_corr(x[:, c], y[:, c]) for c in range(6)], rtol=0, atol=1e-12)
    x[:, 1] = 2.5                                                # no variance
    y[:, 2] = np.nan                                             # no edge
    w[:, 2] = 0.0                                                # no weight for the pairs 4 and 5
    w[:5, 2] = 1.0
    y[:5, 4] = 7.0                                               # no variance on the edges with weight
    r = E.pearson(x, y, w)
    assert np.isnan(r[[1, 2, 4]]).all() and not np.isnan(r[[0, 3]]).any()
    w[:, 2] = 0.0
    assert np.isnan(E.pearson(x, y, w)[5])
    with pytest.raises(ValueError):
        E.pearson(x, y, -np.ones(300))
    with pytest.raises(ValueError):
        E.pearson(x, y, np.ones((300, 4)))
    with pytest.raises(ValueError):
        E.pearson(x, y[:, :5])


def test_pearson_crossed_weights_and_a_common_offset(monkeypatch):
    gen, x, y = pearson_data(n=200, ncol=4)
    w = pigeonhole("test.assoc_estimator.pearson_crossed", 200, 5)
    for missing in (False, True):
        if missing:
            x[gen.random(x.shape) < 0.1] = np.nan
            y[gen.random(y.shape) < 0.1] = np.nan
        r = E.pearson(x, y, w, crossed=True)
        assert r.shape == (5, 4)
        ref = [[slow_corr(x[:, c], y[:, c], w[:, g]) for c in range(4)] for g in range(5)]
        np.testing.assert_allclose(r, ref, rtol=0, atol=1e-12)
        with monkeypatch.context() as patch:                     # the matrix product in blocks of 3 column pairs
            patch.setattr(E, "_CROSS_BYTES", 48 * 200 * 3)
            np.testing.assert_allclose(E.pearson(x, y, w, crossed=True), r, rtol=0, atol=1e-14)
        np.testing.assert_allclose(E.pearson(x[:, 0], y[:, 0], w, crossed=True), np.array(ref)[:, 0], atol=1e-12)
        np.testing.assert_allclose(E.pearson(x, y, w[:, 2], crossed=True)[0], np.array(ref)[2], atol=1e-12)
    _, x, y = pearson_data(n=200, ncol=4)
    exact = E.pearson(x, y, w[:, :4])
    np.testing.assert_allclose(E.pearson(x + 1e9, y - 3e8, w[:, :4]), exact, rtol=0, atol=1e-6)
    np.testing.assert_allclose(E.pearson(x + 1e9, y - 3e8, w, crossed=True)[:4].diagonal(), exact, rtol=0, atol=1e-6)


# ----------------------------------------------------------------------------
# 3. Tetrachoric
# ----------------------------------------------------------------------------


def test_bvn_cdf_against_scipy():
    grid = (-2.5, -0.7, 0.0, 0.3, 1.8)
    for rho in (-0.999, -0.5, 0.0, 0.3, 0.9, 0.999):
        mine = E.bvn_cdf(np.array(grid)[:, None], np.array(grid)[None, :], rho)
        for i, a in enumerate(grid):
            for j, b in enumerate(grid):
                assert mine[i, j] == pytest.approx(bvn_scipy(a, b, rho), abs=1e-12)
    assert E.bvn_cdf(0.0, 0.0, 0.5) == pytest.approx(0.25 + math.asin(0.5) / (2 * math.pi), abs=1e-15)
    assert E.bvn_cdf(0.4, -1.1, 0.0) == pytest.approx(norm.cdf(0.4) * norm.cdf(-1.1), abs=1e-15)


def test_tetrachoric_closed_form_at_prevalence_one_half():
    # both thresholds 0: pi_11 = 1/4 + asin(rho) / (2 pi)
    n11 = np.array([30.0, 25.0, 10.0, 45.0, 37.5])
    rho, failed = E.tetrachoric_table(n11, 50 - n11, 50 - n11, n11)
    np.testing.assert_allclose(rho, np.sin(2 * np.pi * (n11 / 100 - 0.25)), rtol=0, atol=1e-10)
    assert not failed.any() and rho[1] == 0.0
    one, flag = E.tetrachoric_table(30, 20, 20, 30)
    assert one == pytest.approx(math.sin(0.1 * math.pi), abs=1e-10) and not flag


@pytest.mark.parametrize("table", [(40, 10, 15, 35), (5, 60, 20, 300), (3, 2, 4, 900), (12.5, 0.75, 3.25, 6.0),
                                   (200, 30, 2, 9), (1, 30, 40, 1)])
def test_tetrachoric_maximises_the_table_likelihood(table):
    rho, failed = E.tetrachoric_table(*table)
    assert not failed and rho == pytest.approx(slow_tetrachoric(table), abs=1e-9)
    coarse = np.linspace(-0.995, 0.995, 399)
    best = coarse[int(np.argmax([table_loglik(table, r) for r in coarse]))]
    fine = np.clip(np.linspace(best - 0.005, best + 0.005, 201), -0.999, 0.999)
    lik = [table_loglik(table, r) for r in fine]
    assert rho == pytest.approx(fine[int(np.argmax(lik))], abs=1e-4)
    assert table_loglik(table, rho) >= max(lik) - 1e-10


def test_tetrachoric_boundary_undefined_and_failed_cases():
    # an empty cell, or a root beyond the clip (the last two tables): the boundary, and no failure
    tables = np.array([(20, 0, 9, 30), (20, 7, 0, 30), (4, 0, 0, 9), (0, 9, 8, 11), (30, 5, 6, 0), (0, 3, 3, 0),
                       (500, 1, 1, 500), (1, 500, 500, 1)], dtype=float)
    rho, failed = E.tetrachoric_table(*tables.T)
    np.testing.assert_array_equal(rho, [0.999, 0.999, 0.999, -0.999, -0.999, -0.999, 0.999, -0.999])
    assert not failed.any()
    assert slow_tetrachoric((500, 1, 1, 500)) == 0.999 and math.sin(2 * math.pi * (500 / 1002 - 0.25)) > 0.999
    # a prevalence of 0 or 1 in a half, an empty table: no quantity, and no failure
    tables = np.array([(4, 0, 9, 0), (0, 0, 6, 7), (5, 5, 0, 0), (0, 7, 0, 7), (0, 0, 0, 0)], dtype=float)
    rho, failed = E.tetrachoric_table(*tables.T)
    assert np.isnan(rho).all() and not failed.any()
    for table in ((20, 0, 9, 30), (0, 9, 8, 11)):                # the likelihood rises up to the boundary
        lik = [table_loglik(table, r) for r in np.linspace(-0.999, 0.999, 41)]
        assert np.argmax(lik) == (40 if table[1] == 0 else 0)
    rho, failed = E.tetrachoric_table([40, 25], [10, 25], [10, 25], [40, 25], max_iter=1)
    assert np.isnan(rho[0]) and failed[0]                        # stopped before convergence: a failure
    assert rho[1] == 0.0 and not failed[1]                       # the start is the maximum: no failure
    with pytest.raises(ValueError):
        E.tetrachoric_table(-1, 2, 3, 4)


def test_tetrachoric_of_arrays_weights_and_recovery():
    gen = rng("test.assoc_estimator.tetrachoric")
    n = 500
    z1 = gen.standard_normal((n, 5))
    z2 = 0.5 * z1 + gen.standard_normal((n, 5))
    m1 = (z1 > 0.4).astype(float)
    m2 = (z2 > -0.2).astype(float)
    m1[gen.random(m1.shape) < 0.1] = np.nan
    m2[gen.random(m2.shape) < 0.1] = np.nan
    m2[:, 4] = np.where(np.isnan(m2[:, 4]), np.nan, 0.0)         # prevalence 0: no quantity
    w = pigeonhole("test.assoc_estimator.tetrachoric_w", n, 5)
    for weights, col in ((None, lambda c: None), (w[:, 0], lambda c: w[:, 0]), (w, lambda c: w[:, c])):
        rho, failed = E.tetrachoric(m1, m2, weights)
        ref = [slow_tetrachoric(slow_table(m1[:, c], m2[:, c], col(c))) for c in range(5)]
        np.testing.assert_allclose(rho, ref, rtol=0, atol=1e-9)
        assert np.isnan(rho[4]) and not failed.any()
    # integer weights are frequencies
    rep = E.tetrachoric(np.repeat(m1[:, 0], w[:, 0]), np.repeat(m2[:, 0], w[:, 0]))[0]
    assert E.tetrachoric(m1[:, 0], m2[:, 0], w[:, 0])[0] == pytest.approx(rep, abs=1e-12)
    rho, failed = E.tetrachoric(m1[:, :3], m2[:, :3], w, crossed=True)
    assert rho.shape == (5, 3) and not failed.any()
    ref = [[slow_tetrachoric(slow_table(m1[:, c], m2[:, c], w[:, g])) for c in range(3)] for g in range(5)]
    np.testing.assert_allclose(rho, ref, rtol=0, atol=1e-9)
    with pytest.raises(ValueError):
        E.tetrachoric(np.where(m1 == 1, 0.5, m1), m2)
    # a known latent correlation: 200,000 edges, prevalences 0.1 and 0.3
    big = gen.standard_normal((200_000, 2))
    lat = 0.6 * big[:, 0] + 0.8 * big[:, 1]
    rho, failed = E.tetrachoric(big[:, 0] > norm.ppf(0.9), lat > norm.ppf(0.7))
    assert rho == pytest.approx(0.6, abs=0.02) and not failed


# ----------------------------------------------------------------------------
# 4. Biserial
# ----------------------------------------------------------------------------


def test_biserial_against_its_definition_and_recovery():
    gen = rng("test.assoc_estimator.biserial")
    n = 400
    x = gen.standard_normal((n, 4))
    m = (0.7 * x + gen.standard_normal((n, 4)) > np.array([0.0, 0.8, -1.0, 1.5])).astype(float)
    x[gen.random(x.shape) < 0.1] = np.nan
    m[gen.random(m.shape) < 0.1] = np.nan
    w = pigeonhole("test.assoc_estimator.biserial_w", n, 4)
    np.testing.assert_allclose(E.biserial(x, m), [slow_biserial(x[:, c], m[:, c]) for c in range(4)], atol=1e-12)
    np.testing.assert_allclose(E.biserial(x, m, w), [slow_biserial(x[:, c], m[:, c], w[:, c]) for c in range(4)],
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(E.biserial(x, m, w, crossed=True)[2],
                               [slow_biserial(x[:, c], m[:, c], w[:, 2]) for c in range(4)], rtol=0, atol=1e-12)
    ok = ~(np.isnan(x[:, 0]) | np.isnan(m[:, 0]))
    rep = E.biserial(np.repeat(x[ok, 0], w[ok, 0]), np.repeat(m[ok, 0], w[ok, 0]))
    assert E.biserial(x[:, 0], m[:, 0], w[:, 0]) == pytest.approx(rep, abs=1e-12)
    assert np.isnan(E.biserial(x[:, 0], np.ones(n))) and np.isnan(E.biserial(x[:, 0], np.zeros(n)))
    with pytest.raises(ValueError):
        E.biserial(x, 2.0 * m)
    # the latent correlation of a dichotomised normal variable; the point-biserial is attenuated
    big = gen.standard_normal((200_000, 2))
    cut = (0.5 * big[:, 0] + math.sqrt(0.75) * big[:, 1]) > norm.ppf(0.8)
    assert E.biserial(big[:, 0], cut) == pytest.approx(0.5, abs=0.01)
    assert E.pearson(big[:, 0], cut.astype(float)) < 0.4
    # it can leave [-1, 1]: a two-point score that equals m has r_pb = 1 and r_b = 0.5 / phi(0) at p = 1/2
    two = np.arange(1000) % 2
    assert E.biserial(2.0 * two - 1.0, two) == pytest.approx(0.5 * math.sqrt(2 * math.pi), abs=1e-12)


# ----------------------------------------------------------------------------
# 5. to 7. Splits, averages, rhohat, blocks
# ----------------------------------------------------------------------------


def block_data(n: int = 250, nsplit: int = 6):
    gen = rng("test.assoc_estimator.block_missing")
    x1, x2, y1, y2 = half_scores("test.assoc_estimator.block", n, nsplit)
    x1[gen.random(x1.shape) < 0.08] = np.nan
    y2[gen.random(y2.shape) < 0.08] = np.nan
    m1 = np.where(np.isnan(y1), np.nan, (y1 > 0.3).astype(float))
    m2 = np.where(np.isnan(y2), np.nan, (y2 > 0.3).astype(float))
    return E.rin(x1), E.rin(x2), np.ascontiguousarray(E.rin(y1)), E.rin(y2), m1, m2


@pytest.mark.parametrize("binary", [False, True])
def test_block_evaluation_against_loops_over_splits(binary):
    x1, x2, y1, y2, m1, m2 = block_data()
    if binary:
        y1, y2 = m1, m2
    n = x1.shape[0]
    kw = {"binary_y": binary}
    # the point estimate: one replicate of all the splits, unweighted and with one weight vector
    w = pigeonhole("test.assoc_estimator.block_w", n, 3)
    check_block(E.evaluate_block(x1, x2, y1, y2, **kw), [slow_replicate(x1, x2, y1, y2, None, binary)])
    check_block(E.evaluate_block(x1, x2, y1, y2, weights=w[:, 0], **kw),
                [slow_replicate(x1, x2, y1, y2, w[:, 0], binary)])
    # the bootstrap layout: 3 replicates of 2 adjacent splits, one weight column per replicate
    pairs = [slice(2 * b, 2 * b + 2) for b in range(3)]
    block = E.evaluate_block(x1, x2, y1, y2, weights=w, **kw)
    assert block.rhohat.shape == (3,) and block.split.rel_x.shape == (3, 2)
    check_block(block, [slow_replicate(x1[:, s], x2[:, s], y1[:, s], y2[:, s], w[:, b], binary)
                        for b, s in enumerate(pairs)])
    check_block(E.evaluate_block(x1, x2, y1, y2, weights=w, splits_per_replicate=2, **kw), [
        slow_replicate(x1[:, s], x2[:, s], y1[:, s], y2[:, s], w[:, b], binary) for b, s in enumerate(pairs)])
    # the same replicates with unit weights (donor-only) and with one common weight vector
    check_block(E.evaluate_block(x1, x2, y1, y2, splits_per_replicate=2, **kw),
                [slow_replicate(x1[:, s], x2[:, s], y1[:, s], y2[:, s], None, binary) for s in pairs])
    check_block(E.evaluate_block(x1, x2, y1, y2, weights=w[:, 1], splits_per_replicate=2, **kw),
                [slow_replicate(x1[:, s], x2[:, s], y1[:, s], y2[:, s], w[:, 1], binary) for s in pairs])
    # crossed: every weight column on the fixed half-scores of all the splits
    block = E.evaluate_block(x1, x2, y1, y2, weights=w, crossed=True, **kw)
    assert block.split.r_cross.shape == (3, 6)
    check_block(block, [slow_replicate(x1, x2, y1, y2, w[:, g], binary) for g in range(3)])
    sq = E.split_quantities(x1, x2, y1, y2, weights=w, **kw)
    np.testing.assert_array_equal(sq.r_cross.reshape(3, 2), E.evaluate_block(x1, x2, y1, y2, weights=w, **kw)
                                  .split.r_cross)
    if binary:                   # the 0/1 property first: the same pair with the names exchanged
        swapped = E.evaluate_block(y1, y2, x1, x2, weights=w, binary_x=True)
        block = E.evaluate_block(x1, x2, y1, y2, weights=w, binary_y=True)
        np.testing.assert_array_equal(swapped.rel_x, block.rel_y)
        np.testing.assert_array_equal(swapped.rel_y, block.rel_x)
        np.testing.assert_allclose(swapped.rhohat, block.rhohat, rtol=0, atol=1e-14)
        failed = E.evaluate_block(x1, x2, y1, y2, weights=w, binary_y=True, max_iter=1)
        assert failed.failed.all() and np.isnan(failed.rhohat).all() and np.isnan(failed.split.rel_y).all()
        assert not np.isnan(failed.rel_x).any()
        with pytest.raises(ValueError):
            E.evaluate_block(y1, y2, y1, y2, binary_x=True, binary_y=True)
    for bad in ({"splits_per_replicate": 4}, {"weights": w[:, :2], "splits_per_replicate": 2},
                {"weights": np.ones((n, 4))}, {"weights": w, "crossed": True, "splits_per_replicate": 2}):
        with pytest.raises(ValueError):
            E.evaluate_block(x1, x2, y1, y2, **bad)


def test_a_half_with_prevalence_0_or_1_contributes_no_quantity_of_the_binary_property():
    x1, x2, _, _, m1, m2 = block_data()
    m1[:, 1] = np.where(np.isnan(m1[:, 1]), np.nan, 0.0)         # half 1 of split 1 has prevalence 0
    m2[:, 4] = np.where(np.isnan(m2[:, 4]), np.nan, 1.0)         # half 2 of split 4 has prevalence 1
    block = E.evaluate_block(x1, x2, m1, m2, binary_y=True)
    lost = np.array([False, True, False, False, True, False])
    np.testing.assert_array_equal(np.isnan(block.split.rel_y[0]), lost)
    np.testing.assert_array_equal(np.isnan(block.split.r_cross[0]), lost)
    assert not np.isnan(block.split.rel_x).any() and not block.failed[0]
    assert (block.n_rel_x[0], block.n_rel_y[0], block.n_cross[0]) == (6, 4, 4)
    keep = np.flatnonzero(~lost)
    ref = E.evaluate_block(x1[:, keep], x2[:, keep], m1[:, keep], m2[:, keep], binary_y=True)
    assert block.rel_y[0] == pytest.approx(ref.rel_y[0], abs=1e-15)
    assert block.r_cross[0] == pytest.approx(ref.r_cross[0], abs=1e-15)


def test_z_average_and_disattenuation():
    v = np.array([[0.2, np.nan, 0.5, -0.1], [1.3, 0.9995, np.nan, np.nan], [np.nan] * 4])
    avg, count = E.z_average(v)
    np.testing.assert_array_equal(count, [3, 2, 0])
    np.testing.assert_allclose(avg[:2], [slow_z_average(row)[0] for row in v[:2]], rtol=0, atol=1e-15)
    assert avg[1] == pytest.approx(0.999, abs=1e-12) and np.isnan(avg[2])      # the clip of fisher_z
    np.testing.assert_allclose(E.z_average(v, axis=0)[0][0], slow_z_average(v[:, 0])[0], atol=1e-15)
    r = [0.2, 0.5, -0.5, 0.3, 0.3, 0.3, np.nan, 0.3]
    rx = [0.5, 0.2, 0.2, 0.0, 0.4, -0.1, 0.5, np.nan]
    ry = [0.8, 0.2, 0.2, 0.4, 0.4, 0.4, 0.5, 0.5]
    rhohat, clipped, z = E.disattenuate(r, rx, ry)
    np.testing.assert_allclose(rhohat, [0.2 / math.sqrt(0.4), 0.999, -0.999, np.nan, 0.75, np.nan, np.nan, np.nan])
    np.testing.assert_array_equal(clipped, [False, True, True, False, False, False, False, False])
    np.testing.assert_allclose(z, np.arctanh(rhohat))
    assert z[1] == pytest.approx(math.atanh(0.999))


def test_disattenuation_recovers_rho_under_additive_errors():
    x1, x2, y1, y2 = (E.rin(a) for a in half_scores("test.assoc_estimator.recover", 40_000, 4))
    block = E.evaluate_block(x1, x2, y1, y2)
    assert block.rel_x[0] == pytest.approx(0.5, abs=0.02) and block.rel_y[0] == pytest.approx(0.5, abs=0.02)
    assert block.r_cross[0] == pytest.approx(0.2, abs=0.015)     # attenuated by sqrt(rel_X rel_Y)
    assert block.rhohat[0] == pytest.approx(0.4, abs=0.03) and not block.clipped[0]
    assert block.z[0] == pytest.approx(math.atanh(block.rhohat[0]))
    split = E.p_split(block.split.rel_x, block.split.rel_y, block.split.r_cross)
    assert split.rho[0] == pytest.approx(0.4, abs=0.03) and split.n_used[0] == 4


def test_latent_form_recovers_rho_from_a_thresholded_property():
    x1, x2, y1, y2 = half_scores("test.assoc_estimator.latent", 60_000, 4)
    cut = norm.ppf(0.75) * math.sqrt(2.0)                        # prevalence 0.25 of a half-score of variance 2
    block = E.evaluate_block(E.rin(x1), E.rin(x2), (y1 > cut).astype(float), (y2 > cut).astype(float),
                             binary_y=True)
    assert block.rel_y[0] == pytest.approx(0.5, abs=0.03)        # the reliability of the latent half-score
    assert block.rhohat[0] == pytest.approx(0.4, abs=0.05) and not block.failed[0]
    naive = E.evaluate_block(E.rin(x1), E.rin(x2), E.rin((y1 > cut).astype(float)),
                             E.rin((y2 > cut).astype(float)))
    assert naive.rel_y[0] < 0.4                                  # the 0/1 scores themselves are less reliable


# ----------------------------------------------------------------------------
# 8. to 10. P-split, method of moments, missing shares
# ----------------------------------------------------------------------------


def test_p_split_against_a_loop():
    gen = rng("test.assoc_estimator.p_split")
    rel_x = gen.uniform(-0.2, 0.9, (5, 8))
    rel_y = gen.uniform(-0.1, 0.9, (5, 8))
    r = gen.uniform(-0.5, 0.5, (5, 8))
    r[0, 2] = rel_x[1, 3] = np.nan
    rel_x[4] = -0.1
    out = E.p_split(rel_x, rel_y, r)
    for b in range(5):
        z = [math.atanh(min(max(r[b, s] / math.sqrt(rel_x[b, s] * rel_y[b, s]), -0.999), 0.999))
             for s in range(8) if rel_x[b, s] > 0 and rel_y[b, s] > 0 and not math.isnan(r[b, s])]
        assert out.n_used[b] == len(z)
        assert out.n_nonpositive[b] == sum(rel_x[b, s] <= 0 or rel_y[b, s] <= 0 for s in range(8))
        if z:
            assert out.z[b] == pytest.approx(sum(z) / len(z), abs=1e-12)
            assert out.rho[b] == pytest.approx(math.tanh(sum(z) / len(z)), abs=1e-12)
    assert np.isnan(out.rho[4]) and out.n_used[4] == 0 and out.n_nonpositive[4] == 8
    assert (np.abs(out.rho[:4]) <= 0.999).all()


def mom_data(n: int, donors: int = 8, nsplit: int = 6):
    """Raw scores: true values with correlation 0.2 and donor errors with correlation 0.9; halves of 4 donors."""
    gen = rng("test.assoc_estimator.mom")
    tx = 1.5 * gen.standard_normal(n)
    ty = 0.5 * (0.2 * tx / 1.5 + math.sqrt(0.96) * gen.standard_normal(n))
    ex = 3.0 * gen.standard_normal((n, donors))
    ey = 1.2 * (0.9 * ex / 3.0 + math.sqrt(0.19) * gen.standard_normal((n, donors)))
    halves = np.stack([gen.permutation(donors) < donors // 2 for _ in range(nsplit)], axis=1)       # (donors, R)
    return (tx + ex.mean(axis=1), ty + ey.mean(axis=1),
            tx[:, None] + ex @ halves / 4, tx[:, None] + ex @ ~halves / 4,
            ty[:, None] + ey @ halves / 4, ty[:, None] + ey @ ~halves / 4)


def test_method_of_moments_against_a_loop_and_recovery():
    xf, yf, x1, x2, y1, y2 = mom_data(60)
    x1[3, :] = np.nan                                            # an edge without a split of X
    y2[7, 2] = np.nan                                            # one split less for an edge
    xf[11] = np.nan
    vx, vy, ce, keep = [], [], [], []
    for e in range(60):
        dx = [(x1[e, r] - x2[e, r]) for r in range(6)]
        dy = [(y1[e, r] - y2[e, r]) for r in range(6)]
        sx = [d * d / 4 for d in dx if not math.isnan(d)]
        sy = [d * d / 4 for d in dy if not math.isnan(d)]
        sc = [a * b / 4 for a, b in zip(dx, dy) if not math.isnan(a * b)]
        if sx and sy and sc and not math.isnan(xf[e] + yf[e]):
            keep.append(e)
            vx.append(sum(sx) / len(sx))
            vy.append(sum(sy) / len(sy))
            ce.append(sum(sc) / len(sc))
    cov = np.cov(xf[keep], yf[keep])
    out = E.method_of_moments(xf, yf, x1, x2, y1, y2)
    assert out.n_edges == len(keep) == 58
    assert out.cov == pytest.approx(cov[0, 1] - np.mean(ce), abs=1e-12)
    assert out.var_x == pytest.approx(cov[0, 0] - np.mean(vx), abs=1e-12)
    assert out.var_y == pytest.approx(cov[1, 1] - np.mean(vy), abs=1e-12)
    assert out.rho == pytest.approx(out.cov / math.sqrt(out.var_x * out.var_y), abs=1e-12)
    xf, yf, x1, x2, y1, y2 = mom_data(50_000)
    out = E.method_of_moments(xf, yf, x1, x2, y1, y2)
    assert out.rho == pytest.approx(0.2, abs=0.03)               # the errors share 0.9 of their variance:
    assert np.corrcoef(xf, yf)[0, 1] > 0.4                       # the full-data correlation is far from 0.2
    assert out.var_x == pytest.approx(2.25, rel=0.05) and out.var_y == pytest.approx(0.25, rel=0.05)
    # the errors exceed the spread of the full-data scores: no estimate
    out = E.method_of_moments(0.01 * xf, yf, x1, x2, y1, y2)
    assert math.isnan(out.rho) and out.var_x < 0
    assert math.isnan(E.method_of_moments(xf[:1], yf[:1], x1[:1], x2[:1], y1[:1], y2[:1]).rho)


def test_missing_share_and_its_flag():
    a = np.zeros((20, 3))
    b = np.zeros((20, 3))
    a[:2, 0] = np.nan                                            # split 0: 2 edges in half 1, 1 more in half 2
    b[1:3, 0] = np.nan
    b[:1, 1] = np.nan
    out = E.missing_share(a, b)
    np.testing.assert_allclose(out.per_split, [3 / 20, 1 / 20, 0.0])
    np.testing.assert_allclose(out.per_half, [[0.1, 0, 0], [0.1, 0.05, 0]])
    assert out.mean == pytest.approx(4 / 60) and not out.flagged
    a[:2, :] = np.nan                                            # exactly 10% of the edges in every split
    b[:] = 0.0
    assert E.missing_share(a, b).mean == pytest.approx(0.10) and not E.missing_share(a, b).flagged
    a[2, 2] = np.nan
    assert E.missing_share(a, b).flagged
