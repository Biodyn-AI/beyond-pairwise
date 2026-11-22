"""Tests of the C1 within-block statistics (``sagmb.cond.stats``; keys ``cond.scales``, ``cond.eligibility``).

* scale O against ``scipy.stats.spearmanr``; scale D against the correlation of ``numpy.linalg.lstsq`` residuals;
  L and L2 against the formulas of the key written out; the clips of Fisher z;
* the scale-L rule V-hat > 0 and R-hat >= 0.1 on counts chosen by hand, and the detection rule of a gene;
* ``cells=`` equals a block built from those cells; statistics that do not exist;
* the compiled pair kernel (full sample and every delete-group sample) against the numpy reference to 1e-10.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_cond_stats.py``
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import rankdata, spearmanr

from sagmb.common import rng
from sagmb.cond import stats as S

EDGES = np.array([[0, 1], [1, 2], [0, 4], [3, 2]])


def make_block(label: str, n: int = 150, n_genes: int = 5, lib_values: int = 0) -> S.Block:
    """A Poisson-lognormal block with ambient counts on top of the raw layer; ``lib_values`` > 0 gives the library
    that many distinct values (heavy ties among the non-zero x)."""
    g = rng(label)
    depth = np.exp(np.log(4500.0) + g.normal(0.0, 0.4, n))
    if lib_values:
        depth = np.quantile(depth, np.linspace(0.2, 0.8, lib_values))[g.integers(0, lib_values, n)]
    latent = g.multivariate_normal(np.zeros(n_genes), 0.4 + 0.6 * np.eye(n_genes), n).T
    counts = g.poisson(depth * np.exp(np.linspace(-9.5, -7.5, n_genes)[:, None] + 1.1 * latent)).astype(float)
    raw = counts + g.poisson(0.05, counts.shape)
    lib = np.round(depth) if lib_values else counts.sum(axis=0) + g.poisson(depth)
    return S.Block(counts=counts, raw=raw, lib=lib, lib_raw=lib + g.poisson(20.0, n))


def x_of(block: S.Block, gene: int, cells=slice(None)) -> np.ndarray:
    return np.log1p(1e4 * block.counts[gene, cells] / block.lib[cells])


def test_scale_o_is_spearman():
    b = make_block("test.cond_stats.o")
    r, defined = S.block_r(b, EDGES, "O")
    assert defined.all()
    for (i, j), value in zip(EDGES, r):
        assert value == pytest.approx(spearmanr(x_of(b, i), x_of(b, j)).statistic, abs=1e-12)
        assert value == pytest.approx(spearmanr(b.counts[i] / b.lib, b.counts[j] / b.lib).statistic, abs=1e-12)
    assert S.block_r(b, [0, 1], "O")[0].shape == (1,)                       # one edge given as a pair


def test_scale_d_is_lstsq_residual_correlation():
    b = make_block("test.cond_stats.d")
    design = np.column_stack([np.ones(b.n_cells), np.log(b.lib)])
    res = {}
    for gene in range(5):
        ranks = rankdata(x_of(b, gene))
        res[gene] = ranks - design @ np.linalg.lstsq(design, ranks, rcond=None)[0]
    r, defined = S.block_r(b, EDGES, "D")
    assert defined.all()
    for (i, j), value in zip(EDGES, r):
        assert value == pytest.approx(np.corrcoef(res[i], res[j])[0, 1], abs=1e-11)
    assert not np.allclose(r, S.block_r(b, EDGES, "O")[0], atol=1e-4)       # depth is removed, not ignored


def test_scales_l_and_l2_by_hand():
    b = make_block("test.cond_stats.l")
    s = b.lib_raw / np.median(b.lib_raw)
    yt = b.raw / s
    v_hat = yt.var(axis=1, ddof=1) - (b.raw / s ** 2).mean(axis=1)
    r_hat = v_hat / yt.var(axis=1, ddof=1)
    ybar = yt.mean(axis=1)
    assert (v_hat > 0).all() and (r_hat >= 0.1).all()                       # the fixture is eligible
    got_v, got_r = S.l_quantities(b, np.arange(5))
    np.testing.assert_allclose(got_v, v_hat, rtol=1e-10)
    np.testing.assert_allclose(got_r, r_hat, rtol=1e-10)
    r_l, ok_l = S.block_r(b, EDGES, "L")
    r_l2, ok_l2 = S.block_r(b, EDGES, "L2")
    assert ok_l.all() and ok_l2.all()
    for k, (i, j) in enumerate(EDGES):
        c_hat = np.cov(yt[i], yt[j], ddof=1)[0, 1]
        assert r_l[k] == pytest.approx(c_hat / np.sqrt(v_hat[i] * v_hat[j]), rel=1e-10)
        l2 = np.log(1 + c_hat / (ybar[i] * ybar[j])) / np.sqrt(
            np.log(1 + v_hat[i] / ybar[i] ** 2) * np.log(1 + v_hat[j] / ybar[j] ** 2))
        assert r_l2[k] == pytest.approx(l2, rel=1e-10)
    both = S.block_r_scales(b, EDGES, ("L2", "O", "L"))                     # several scales in one call
    assert list(both) == ["L2", "O", "L"]
    np.testing.assert_array_equal(both["L"][0], r_l)
    np.testing.assert_array_equal(both["O"][0], S.block_r(b, EDGES, "O")[0])
    scaled = S.Block(counts=b.counts, raw=b.raw, lib=b.lib, lib_raw=7.0 * b.lib_raw)
    np.testing.assert_allclose(S.block_r(scaled, EDGES, "L")[0], r_l, rtol=1e-10)   # the reference cancels


def test_fisher_z_clips():
    for scale, c in (("O", 0.999), ("D", 0.999), ("L", 0.99), ("L2", 0.99)):
        z = S.fisher_z(np.array([0.3, 0.9995, -1.0, 1.7, np.nan]), scale)
        np.testing.assert_allclose(z[:4], [np.arctanh(0.3), np.arctanh(min(0.9995, c)), -np.arctanh(c), np.arctanh(c)],
                                   rtol=1e-13)
        assert np.isnan(z[4]) and S.CLIP[scale] == c
    assert S.fisher_z(0.5, "O") == pytest.approx(np.arctanh(0.5)) and S.SCALES == ("O", "D", "L", "L2")


def test_scale_l_eligibility_rule():
    """Constant library, so s = 1 and V-hat = var(Y) - mean(Y): gene 0 and 1 eligible, gene 2 with 0 < R-hat < 0.1,
    gene 3 with V-hat < 0."""
    g = rng("test.cond_stats.eligibility")
    values = [[0] * 70 + [1] * 10 + [3] * 10 + [5] * 10, [0] * 60 + [1] * 15 + [2] * 10 + [6] * 15,
              [0] * 60 + [1] * 20 + [2] * 20, [0] * 50 + [1] * 30 + [2] * 20]
    counts = np.array([g.permutation(v) for v in values], dtype=float)
    b = S.Block(counts=counts, lib=np.full(100, 5000.0))
    v_hat, r_hat = S.l_quantities(b, [0, 1, 2, 3])
    np.testing.assert_allclose(v_hat, counts.var(axis=1, ddof=1) - counts.mean(axis=1), rtol=1e-12)
    assert v_hat[2] == pytest.approx(0.64 * 100 / 99 - 0.6) and r_hat[2] == pytest.approx(1 - 0.6 / (0.64 * 100 / 99))
    assert r_hat[0] > 0.1 and r_hat[1] > 0.1 and 0 < r_hat[2] < 0.1 and v_hat[3] < 0
    edges = [[0, 1], [0, 2], [0, 3]]
    for scale in ("L", "L2"):
        r, defined = S.block_r(b, edges, scale)
        assert defined.tolist() == [True, False, False] and np.isnan(r[1:]).all()
        r, defined = S.block_r(b, edges, scale, rhat_rule=False)            # computable wherever V-hat > 0
        assert defined.tolist() == [True, True, False] and np.isfinite(r[:2]).all() and np.isnan(r[2])
    exclusive = np.zeros((3, 100))                                           # never expressed together:
    exclusive[0, :10], exclusive[1, 10:20] = 9.0, 9.0                        # 1 + C-hat / (ybar_a ybar_b) < 0
    exclusive[2, 7] = 1.0                                                    # one cell with count 1: V-hat = 0
    b2 = S.Block(counts=exclusive, lib=g.uniform(3000.0, 6000.0, 100))
    assert S.block_r(b2, [0, 1], "L")[1][0] and not S.block_r(b2, [0, 1], "L2")[1][0]
    assert abs(S.l_quantities(b2, [2])[1][0]) < 1e-12 and not S.block_r(b2, [0, 2], "L", rhat_rule=False)[1][0]
    kernel = S.pair_r_deleted(b2.counts[0], b2.counts[2], b2.lib, np.arange(100) % 5, 5)[0]
    assert np.isnan(kernel[2]).all() and np.isfinite(kernel[0, [0, 1, 2, 4, 5]]).all() and np.isnan(kernel[0, 3])


def test_cells_recomputes_from_scratch():
    b = make_block("test.cond_stats.cells")
    cells = np.sort(rng("test.cond_stats.cells.subset").choice(b.n_cells, 97, replace=False))
    sub = S.Block(counts=b.counts[:, cells], raw=b.raw[:, cells], lib=b.lib[cells], lib_raw=b.lib_raw[cells])
    for scale in S.SCALES:
        r, defined = S.block_r(b, EDGES, scale, cells=cells)
        r_sub, defined_sub = S.block_r(sub, EDGES, scale)
        np.testing.assert_allclose(r, r_sub, rtol=1e-12)
        assert (defined == defined_sub).all() and not np.allclose(r, S.block_r(b, EDGES, scale)[0], atol=1e-6)
    np.testing.assert_allclose(S.l_quantities(b, [1, 3], cells=cells)[0], S.l_quantities(sub, [1, 3])[0], rtol=1e-12)
    assert spearmanr(x_of(b, 0, cells), x_of(b, 1, cells)).statistic == pytest.approx(
        S.block_r(b, [0, 1], "O", cells=cells)[0][0], abs=1e-12)


def test_statistics_that_do_not_exist():
    b = make_block("test.cond_stats.undefined", n=80)
    counts = b.counts.copy()
    counts[0] = 0.0                                                         # a gene without variance
    counts[4] = np.where(np.arange(80) < 30, 2.0, 0.0)                      # midranks linear in log lib below
    lib = np.where(np.arange(80) < 30, 3000.0, 6000.0)
    for scale in ("O", "D"):
        r, defined = S.block_r(S.Block(counts=counts, lib=b.lib), [[0, 1], [1, 2]], scale)
        assert defined.tolist() == [False, True] and np.isnan(r[0]) and np.isfinite(r[1])
    two = S.Block(counts=counts, lib=lib)
    assert S.block_r(two, [4, 1], "O")[1][0] and not S.block_r(two, [4, 1], "D")[1][0]
    flat = S.Block(counts=counts, lib=np.full(80, 5000.0))                  # constant log lib: D is O
    np.testing.assert_allclose(S.block_r(flat, [1, 2], "D")[0], S.block_r(flat, [1, 2], "O")[0], rtol=1e-12)
    with pytest.raises(ValueError):
        S.block_r(b, EDGES, "Q")
    with pytest.raises(ValueError):
        S.Block(counts=b.counts)
    with pytest.raises(ValueError):
        S.Block(counts=b.counts, lib=b.lib[:-1])


def test_detected_rule():
    counts = np.zeros((4, 120))
    counts[0, :4], counts[1, :5], counts[2, :6], counts[3, :] = 1.0, 1.0, 2.0, 1.0
    b = S.Block(counts=counts, lib=np.full(120, 4000.0))
    assert S.detected(b).tolist() == [False, False, True, True]             # 5 of 120 cells is below 5%
    small = S.Block(counts=counts[:, :100], lib=np.full(100, 4000.0))
    assert S.detected(small, [0, 1]).tolist() == [False, True]              # >= 5 cells and >= 5%


@pytest.mark.parametrize("label,n,lib_values", [
    ("test.cond_stats.kernel.a", 61, 0), ("test.cond_stats.kernel.b", 150, 0),
    ("test.cond_stats.kernel.ties", 120, 3),                                # three library values: heavy ties
    ("test.cond_stats.kernel.flat", 90, 1)])                                # constant library: D is O
def test_pair_kernel_against_reference(label, n, lib_values):
    b = make_block(label, n=n, lib_values=lib_values)
    groups = rng(label + ".groups").permutation(n) % 7
    counts = b.counts.copy()
    counts[3] = np.where(groups == 2, counts[3] + 1.0, 0.0)                 # varies inside group 2 only
    b = S.Block(counts=counts, raw=b.raw, lib=b.lib, lib_raw=b.lib_raw)
    for i, j in ((0, 1), (4, 2), (3, 1)):
        r, r_hat = S.pair_r_deleted(b.counts[i], b.counts[j], b.lib, groups, 7, b.raw[i], b.raw[j], b.lib_raw)
        ref = np.full((3, 8), np.nan)
        for k in range(8):
            cells = None if k == 0 else np.flatnonzero(groups != k - 1)
            res = S.block_r_scales(b, [i, j], ("O", "D", "L"), cells, rhat_rule=False)
            ref[:, k] = [res[s][0][0] for s in ("O", "D", "L")]
        np.testing.assert_allclose(r, ref, rtol=0, atol=1e-10)
        np.testing.assert_allclose(r_hat, S.l_quantities(b, [i, j])[1], rtol=1e-10)
        assert np.isnan(r[:2, 3]).all() == (i == 3) and np.isfinite(r[:, 0]).all()
        o_only, no_r_hat = S.pair_r_deleted(b.counts[i], b.counts[j], b.lib, groups, 7, do_d=False, do_l=False)
        np.testing.assert_array_equal(o_only[0], r[0])
        assert np.isnan(o_only[1:]).all() and np.isnan(no_r_hat).all()
    with pytest.raises(ValueError):
        S.pair_r_deleted(b.counts[0], b.counts[1], b.lib, groups, 6)
