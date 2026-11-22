"""Tests of the C1 unit values (``sagmb.cond.unit``; keys ``cond.unit_variance``, ``cond.unit_statistic``,
``cond.donor_state_value``, ``cond.streams_and_resampling``, ``cond.diagnostics``).

* the allocation of cells to the 20 groups (sizes, reproducible from the stream label, sub-blocks);
* the grouped jackknife against a slow direct loop over reduced blocks; the formula with undefined delete-group
  values against the full formula and against the variance of the pseudo-values; the floor; the flag; G' < 10;
* the compiled one-edge route against the numpy route to 1e-10;
* the unit statistic, the donor-state value (equal weights and fixed effect) and the analytic variances by hand.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_cond_unit.py``
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import spearmanr

from sagmb.common import rng
from sagmb.cond import stats as S
from sagmb.cond import unit as U

FIELDS = ("z", "v", "v_raw", "eligible", "flagged", "n_defined")


def make_block(label: str, n: int = 120, n_genes: int = 4) -> S.Block:
    """A Poisson-lognormal block; the raw layer carries ambient counts on top of the decontX layer."""
    g = rng(label)
    depth = np.exp(np.log(4500.0) + g.normal(0.0, 0.4, n))
    latent = g.multivariate_normal(np.zeros(n_genes), 0.4 + 0.6 * np.eye(n_genes), n).T
    counts = g.poisson(depth * np.exp(np.linspace(-9.0, -7.5, n_genes)[:, None] + 1.1 * latent)).astype(float)
    lib = counts.sum(axis=0) + g.poisson(depth)
    return S.Block(counts=counts, raw=counts + g.poisson(0.05, counts.shape), lib=lib, lib_raw=lib + g.poisson(20.0, n))


def assert_same(a: U.BlockZ, b: U.BlockZ) -> None:
    for name in FIELDS:
        x, y = getattr(a, name), getattr(b, name)
        if x.dtype == float:
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-10)
        else:
            np.testing.assert_array_equal(x, y)


def test_groups_sizes_stream_and_sub_blocks():
    for n in (20, 57, 200, 500):
        groups = U.jackknife_groups(n, rng(f"test.cond.jackknife.ds.block{n}"))
        sizes = np.bincount(groups, minlength=U.G)
        assert len(sizes) == U.G == 20 and sizes.max() - sizes.min() <= 1 and sizes.sum() == n
        np.testing.assert_array_equal(groups, U.jackknife_groups(n, rng(f"test.cond.jackknife.ds.block{n}")))
        perm = U.jackknife_permutation(n, rng(f"test.cond.jackknife.ds.block{n}"))
        np.testing.assert_array_equal(groups[perm], np.arange(n) % 20)       # dealt in turn in permutation order
        np.testing.assert_array_equal(U.subblock_groups(perm, np.arange(n)), groups)
    assert (groups != U.jackknife_groups(500, rng("test.cond.jackknife.ds.other"))).any()
    cells = np.flatnonzero(rng("test.cond.jackknife.run").random(500) < 0.37)   # a sub-block, e.g. one 10X run
    sub = U.subblock_groups(perm, cells)
    sizes = np.bincount(sub, minlength=20)
    assert sizes.max() - sizes.min() <= 1 and sizes.sum() == len(cells)
    position = np.argsort(perm)                                               # position of each cell in the deal
    np.testing.assert_array_equal(sub[np.argsort(position[cells])], np.arange(len(cells)) % 20)
    with pytest.raises(ValueError):
        U.jackknife_groups(19, rng("test.cond.jackknife.small"))


def test_jackknife_equals_direct_loop():
    b = make_block("test.cond_unit.direct", n=90)
    groups = U.jackknife_groups(90, rng("test.cond_unit.direct.jk"))
    edges = np.array([[0, 1], [2, 3], [0, 3]])
    res = U.block_z(b, edges, ("O", "D", "L"), groups)
    for scale in ("O", "D", "L"):
        z_del = np.empty((20, 3))
        for g in range(20):
            keep = groups != g
            reduced = S.Block(counts=b.counts[:, keep], raw=b.raw[:, keep], lib=b.lib[keep], lib_raw=b.lib_raw[keep])
            r = S.block_r(reduced, edges, scale, rhat_rule=False)[0]
            if scale == "O":
                x = np.log1p(1e4 * reduced.counts / reduced.lib)
                np.testing.assert_allclose(r, [spearmanr(x[i], x[j]).statistic for i, j in edges], atol=1e-12)
            z_del[g] = np.arctanh(r)
        v_raw = 19 / 20 * ((z_del - z_del.mean(axis=0)) ** 2).sum(axis=0)
        np.testing.assert_allclose(res[scale].z, np.arctanh(S.block_r(b, edges, scale)[0]), rtol=1e-12)
        np.testing.assert_allclose(res[scale].v_raw, v_raw, rtol=1e-10)
        np.testing.assert_allclose(res[scale].v, np.maximum(v_raw, 1 / 87), rtol=1e-10)
        assert res[scale].eligible.all() and not res[scale].flagged.any() and (res[scale].n_defined == 20).all()
        np.testing.assert_allclose(U.delete_group_z(b, edges, (scale,), groups)[scale], z_del, atol=1e-12)


def test_undefined_groups_floor_and_eligibility():
    g = rng("test.cond_unit.formula")
    z_del = g.normal(0.3, 0.05, (20, 5))
    v, v_raw, n_defined = U.jackknife_variance(z_del, 60)
    full = 19 / 20 * ((z_del - z_del.mean(axis=0)) ** 2).sum(axis=0)
    np.testing.assert_allclose(v_raw, full, rtol=1e-12)                      # the G' formula at G' = G
    assert (n_defined == 20).all()
    np.testing.assert_allclose(v, np.maximum(full, 1 / 57), rtol=1e-12)
    holes = z_del.copy()
    holes[[1, 7], 0], holes[:10, 1], holes[:11, 2], holes[:19, 3] = np.nan, np.nan, np.nan, np.nan
    res = U.jackknife(np.array([0.3, 0.3, 0.3, 0.3, np.nan]), holes, 60)
    assert res.n_defined.tolist() == [18, 10, 9, 1, 20]
    assert res.flagged.tolist() == [True, True, True, True, False]
    assert res.eligible.tolist() == [True, True, False, False, False]         # G' < 10; G' < 2; z undefined
    for k in range(3):                                                        # variance of the pseudo-values / G
        pseudo = 20 * 0.3 - 19 * holes[~np.isnan(holes[:, k]), k]
        assert res.v_raw[k] == pytest.approx(pseudo.var(ddof=1) / 20, rel=1e-12)
        kept = holes[~np.isnan(holes[:, k]), k]
        assert res.v_raw[k] == pytest.approx(19 ** 2 / (20 * (len(kept) - 1)) * ((kept - kept.mean()) ** 2).sum())
    assert np.isnan(res.v[3:]).all() and np.isnan(res.v_raw[3:]).all() and np.isnan(res.z[4])
    flat = U.jackknife(np.array([0.3, 0.3]), np.column_stack([np.full(20, 0.25), 0.3 + 0.2 * g.normal(size=20)]), 503)
    assert flat.v_raw[0] == 0.0 and flat.v[0] == 1 / 500                      # the floor 1 / (n - 3)
    assert flat.v[1] == flat.v_raw[1] > 1 / 500
    with pytest.raises(ValueError):
        U.jackknife_variance(z_del[:19], 60)


@pytest.mark.parametrize("label,n", [("test.cond_unit.kernel.a", 53), ("test.cond_unit.kernel.b", 200)])
def test_compiled_route_equals_numpy_route(label, n):
    b = make_block(label, n=n)
    groups = U.jackknife_groups(n, rng(label + ".jk"))
    counts = b.counts.copy()
    counts[3] = np.where(groups == 4, counts[3] + 1.0, 0.0)                  # no variance once group 4 is left out
    b = S.Block(counts=counts, raw=b.raw, lib=b.lib, lib_raw=b.lib_raw)
    for edge, scales in (([0, 1], ("O", "D", "L")), ([3, 1], ("O", "D", "L")), ([1, 0], ("O",)), ([0, 2], ("L", "O"))):
        fast = U.block_z(b, edge, scales, groups, compiled=True)
        slow = U.block_z(b, edge, scales, groups, compiled=False)
        assert list(fast) == list(slow) == list(scales)
        for s in scales:
            assert_same(fast[s], slow[s])
            assert fast[s].eligible.dtype == bool and fast[s].z.shape == (1,)
    undefined = U.block_z(b, [3, 1], ("O", "D", "L"), groups)
    for s in ("O", "D"):                                                     # one delete-group value is dropped
        assert undefined[s].n_defined[0] == 19 and undefined[s].flagged[0] and undefined[s].eligible[0]
    many = U.block_z(b, [[0, 1], [3, 1]], ("O", "D", "L", "L2"), groups)     # shared ranks, numpy route
    one = U.block_z(b, [0, 1], ("O", "D", "L"), groups)
    for s in ("O", "D", "L"):
        assert many[s].z[0] == pytest.approx(one[s].z[0], abs=1e-10) and many[s].v[0] == pytest.approx(one[s].v[0])
    assert many["L2"].z.shape == (2,)
    out = U.pair_z(b.counts[0], b.counts[1], b.lib, groups, b.raw[0], b.raw[1], b.lib_raw)
    assert out.shape == (3, 6) and out[2, U.Z] == one["L"].z[0] and out[1, U.V_RAW] == one["D"].v_raw[0]
    assert out[0, U.N_DEFINED] == 20 and out[0, U.ELIGIBLE] == 1 and out[0, U.FLAGGED] == 0
    with pytest.raises(ValueError):
        U.block_z(b, [[0, 1], [3, 1]], ("O",), groups, compiled=True)
    with pytest.raises(ValueError):
        U.block_z(b, [0, 1], ("O",), groups[:-1])


def test_block_not_eligible_on_scale_l():
    """Constant library (s = 1): gene 1 has V-hat > 0 and R-hat = 0.072 < 0.1, so the block has no scale-L z, while
    its delete-group values are computed wherever V-hat > 0."""
    g = rng("test.cond_unit.l_rule")
    values = [[0] * 70 + [1] * 10 + [3] * 10 + [5] * 10, [0] * 60 + [1] * 20 + [2] * 20,
              [0] * 60 + [1] * 15 + [2] * 10 + [6] * 15]
    b = S.Block(counts=np.array([g.permutation(v) for v in values], dtype=float), lib=np.full(100, 5000.0))
    groups = U.jackknife_groups(100, g)
    assert 0 < S.l_quantities(b, [1])[1][0] < 0.1 and S.block_r(b, [0, 1], "L", rhat_rule=False)[1][0]
    for compiled in (True, False):
        res = U.block_z(b, [0, 1], ("O", "L"), groups, compiled=compiled)
        low = res["L"]
        assert np.isnan(low.z[0]) and np.isnan(low.v[0]) and np.isnan(low.v_raw[0])
        assert not low.eligible[0] and not low.flagged[0] and low.n_defined[0] >= 10
        assert res["O"].eligible[0] and U.block_z(b, [0, 2], ("L",), groups, compiled=compiled)["L"].eligible[0]
    assert_same(U.block_z(b, [0, 1], ("L",), groups, compiled=True)["L"], low)


def test_unit_statistic_weights_by_qc_cells():
    zeta, v = U.unit_statistic([0.2, 0.5, np.nan], [0.01, 0.04, np.nan], [300, 100, 600])
    assert zeta == pytest.approx(0.75 * 0.2 + 0.25 * 0.5) and v == pytest.approx(0.75 ** 2 * 0.01 + 0.25 ** 2 * 0.04)
    assert U.unit_statistic([0.4], [0.02], [77]) == (0.4, 0.02)              # one block: that block
    z = np.array([[0.2, 0.1], [0.5, np.nan]])                                # two blocks x two edges
    zeta, v = U.unit_statistic(z, np.array([[0.01, 0.03], [0.04, 0.05]]), [300, 100])
    np.testing.assert_allclose(zeta, [0.275, 0.1])
    np.testing.assert_allclose(v, [0.008125, 0.03])
    zeta, v = U.unit_statistic([0.2, 0.5], [0.01, 0.04], [300, 100], eligible=[False, True])
    assert (zeta, v) == (0.5, 0.04)
    assert np.isnan(U.unit_statistic([np.nan], [np.nan], [50])[0])


def test_donor_state_value_equal_and_fixed():
    zeta, v = [0.1, 0.3, 0.8, np.nan], [0.01, 0.02, 0.04, np.nan]
    value, var = U.donor_state_value(zeta, v)
    assert value == pytest.approx(0.4) and var == pytest.approx(0.07 / 9)
    value, var = U.donor_state_value(zeta, v, how="fixed")
    assert value == pytest.approx((100 * 0.1 + 50 * 0.3 + 25 * 0.8) / 175) and var == pytest.approx(1 / 175)
    value, var = U.donor_state_value(np.array([[0.1, 0.2], [0.3, np.nan]]), np.array([[0.01, 0.05], [0.02, np.nan]]))
    np.testing.assert_allclose(value, [0.2, 0.2])
    np.testing.assert_allclose(var, [0.03 / 4, 0.05])
    assert U.donor_state_value([0.25], [0.03], how="fixed") == pytest.approx((0.25, 0.03))
    with pytest.raises(ValueError):
        U.donor_state_value(zeta, v, how="random")


def test_other_variances():
    out = U.other_variances(np.array([0.0, 0.6]), 103)
    np.testing.assert_allclose(out["inv_n3"], [0.01, 0.01])
    np.testing.assert_allclose(out["fieller"], [0.0106, 0.0106])
    np.testing.assert_allclose(out["bonett_wright"], [0.01, 1.18 / 100])
    assert set(out) == {"inv_n3", "fieller", "bonett_wright"}
