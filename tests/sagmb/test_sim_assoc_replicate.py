"""Tests of ``sagmb.sim.assoc.replicate``: the rows of one replicate of every arm on a small synthetic structure.

The estimates of a replicate are recomputed here from its raw draws: the generators of the replicate are drawn by
hand in their documented order (donor order of a split; donor draw, two donor orders, TF and target weights and, in
arm B, the covariate noise of a bootstrap replicate), the splits follow the exact reference rule, the half-scores
are sums over donors, ranks come from ``scipy.stats.rankdata`` and correlations from ``numpy.cov``.
"""
from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize, stats
from scipy.special import ndtr, ndtri

from sagmb import common
from sagmb.assoc import partial as pa
from sagmb.assoc import splits as sp
from sagmb.sim import store
from sagmb.sim.assoc import armh, dgp
from sagmb.sim.assoc import design as grid
from sagmb.sim.assoc import inputs as inputs_mod
from sagmb.sim.assoc import methods as mt
from sagmb.sim.assoc import replicate as rp

CELLS = {
    "A": "arm=A,rho=0.2,rel_x=0.5,rel_y=0.5,omega=0",
    "A-point": "arm=A,rho=0.3,rel_x=0.25,rel_y=0.25,omega=0.3",
    "B": "arm=B,rho=0.2,rel_x=0.5,rel_y=0.5",
    "C": "arm=C,rho=0.2,rel_x=0.5,rel_y=0.5",
    "D": "arm=D,rho=0.2,rel_x=0.5,rel_y=0.5",
    "E": "arm=E,rho=0.2,rel_x=0.5,rel_y=0.5,pi=0.25",
    "F": "arm=F,rho=0.2,rel_x=0.5,rel_y=0.5",
    "G": "arm=G,rho=0,rel_x=0.5,rel_y=0.5,J=8",
    "H": "arm=H,rho=0.2,rel=0.5",
}
COMPANION = ("status", "truth", "rhohat", "z_hat", "clipped", "rel_x", "rel_y", "B", "n_relstar_x", "n_relstar_y",
             "n_relstar_any", "covered", "eq_claim", "eq_claim_a3", "se_boot", "se_0", "deff")


@pytest.fixture(scope="module")
def inp():
    return inputs_mod.synthetic(seed=3, n_tf=30, n_target=90, n_edges=320)


@pytest.fixture(scope="module")
def cal(inp):
    return rp.calibrate(inp, h_level_reps=4, h_cell_reps=3, h_truth_draws=6)


@pytest.fixture(scope="module")
def contexts(inp, cal):
    return {name: rp.prepare(cell_id, inp, cal) for name, cell_id in CELLS.items()}


@pytest.fixture(scope="module")
def first_rows(contexts):
    return {name: rp.analyse(ctx, 0) for name, ctx in contexts.items()}


def _by(rows):
    return {(row["method"], row["unit"]): row for row in rows}


def _same_rows(a, b):
    assert len(a) == len(b)
    for ra, rb in zip(a, b):
        assert list(ra) == list(rb)
        for f, va in ra.items():
            vb = rb[f]
            if isinstance(va, float) and math.isnan(va):
                assert isinstance(vb, float) and math.isnan(vb), f
            else:
                assert va == vb and type(va) is type(vb), f


# ----------------------------------------------------------------------------
# Slow references
# ----------------------------------------------------------------------------


def _rin(a):
    out = np.full(a.shape, np.nan)
    for j in range(a.shape[1]):
        ok = ~np.isnan(a[:, j])
        out[ok, j] = ndtri((stats.rankdata(a[ok, j]) - 0.5) / ok.sum())
    return out


def _corr(u, v, w=None):
    ok = ~(np.isnan(u) | np.isnan(v))
    c = np.cov(u[ok], v[ok], aweights=None if w is None else w[ok])
    return float(c[0, 1] / math.sqrt(c[0, 0] * c[1, 1]))


def _zmean(values):
    return math.tanh(float(np.mean(np.arctanh(np.clip(values, -0.999, 0.999)))))


def _estimate(x1, x2, y1, y2, w=None):
    """(rel_x, rel_y, r_cross, rhohat, z) of raw half-scores (n, R): loops over the splits."""
    tx1, tx2, ty1, ty2 = (_rin(a) for a in (x1, x2, y1, y2))
    cols = range(x1.shape[1])
    rel_x = _zmean([_corr(tx1[:, r], tx2[:, r], w) for r in cols])
    rel_y = _zmean([_corr(ty1[:, r], ty2[:, r], w) for r in cols])
    r_cross = _zmean([0.5 * (_corr(tx1[:, r], ty2[:, r], w) + _corr(tx2[:, r], ty1[:, r], w)) for r in cols])
    if not (rel_x > 0 and rel_y > 0):
        return rel_x, rel_y, r_cross, math.nan, math.nan
    rho = float(np.clip(r_cross / math.sqrt(rel_x * rel_y), -0.999, 0.999))
    return rel_x, rel_y, r_cross, rho, math.atanh(rho)


def _own_splits(st, dataset):
    """The weight matrix (D, 100) of the 50 splits of a dataset: each donor order drawn by hand, the exact rule."""
    V = np.zeros((st.D, 100))
    generators = []
    for s in range(50):
        g = common.rng(f"{dataset}.split.r{s:02d}")
        half = sp.split_reference(g.permutation(st.D), st.N_state)
        V[:, 2 * s], V[:, 2 * s + 1] = half == 1, half == 2
        generators.append(g)
    return V, generators


def _boot_draws(st, dataset, b):
    """The five draws of bootstrap replicate b by hand: (generator, V (D, 4), TF weights, target weights)."""
    g = common.rng(f"{dataset}.boot.b{b:03d}")
    mult = np.bincount(g.integers(0, st.D, size=st.D), minlength=st.D)
    drawn = np.flatnonzero(mult)
    orders = [g.permutation(drawn), g.permutation(drawn)]
    w_tf = np.bincount(g.integers(0, st.n_T, size=st.n_T), minlength=st.n_T)
    w_tg = np.bincount(g.integers(0, st.n_G, size=st.n_G), minlength=st.n_G)
    V = np.zeros((st.D, 4))
    for s, order in enumerate(orders):
        half = sp.split_reference(order, st.N_state, mult)
        V[:, 2 * s], V[:, 2 * s + 1] = np.where(half == 1, mult, 0), np.where(half == 2, mult, 0)
    return g, V, w_tf, w_tg


def _arm_a_scores(data, st, V):
    """X and Y of arm A for the halves V by sums over donors: T + sigma x the weighted mean of the donor errors."""
    p = data.params
    coef = V * st.w[:, None]
    coef = coef / coef.sum(axis=0)
    return (data.T_x[:, None] + p.sigma_x * (data.eta_x.T @ coef),
            data.T_y[:, None] + p.sigma_y * (data.eta_y.T @ coef))


# ----------------------------------------------------------------------------
# Rows of every arm
# ----------------------------------------------------------------------------


def test_grid_on_the_synthetic_inputs(inp):
    cells = rp.cells_of(inp)
    assert len(cells) == 129 and {c.arm for c in cells} == set(grid.ARMS)
    assert [c.cell_id for c in rp.cells_of(inp, "H")] == [c.cell_id for c in cells if c.arm == "H"]
    assert 300 <= inp.main.n <= 400


@pytest.mark.parametrize("name", list(CELLS))
def test_rows_are_those_of_the_design(name, contexts, first_rows):
    ctx, rows = contexts[name], first_rows[name]
    cell = ctx.cell
    assert [(row["method"], row["unit"]) for row in rows] == list(grid.rows(cell))
    assert {row["unit"] for row in rows} == ({"CL", "LM"} if cell.arm == "H" else {""})
    for row in rows:
        method = row["method"]
        assert tuple(row) == rp.COLUMNS and set(mt.FIELDS[method]) <= set(row)
        assert row["replicate"] == 0 and row["status"] == mt.OK and row["note"] == ""
        assert all(type(v) in (float, int, str, type(None)) for v in row.values())
        for f in mt.ALL_FIELDS:
            v = row[f]
            if f not in mt.FIELDS[method]:
                assert v is None or (isinstance(v, float) and math.isnan(v)), (method, f)
            elif f in mt.FLAG_FIELDS:
                assert v in (0, 1, None)
            elif f in mt.COUNT_FIELDS:
                assert v is None or type(v) is int
            elif f in mt.FLOAT_FIELDS:
                assert type(v) is float
        assert row["truth"] == ctx.truths[(method, row["unit"])]
    by = _by(rows)
    for key in grid.boot_rows(cell):                         # the rows of the companion table
        row = by[key]
        assert row["B"] == 500 and row["B_kept"] + row["n_relstar_any"] + row["n_star_undefined"] == 500
        for f in COMPANION + rp.EXTRA_FLOATS + ("z_lo95", "z_hi95", "p_assoc", "p_eq_02", "rel_star_x"):
            assert row[f] is not None and row[f] == row[f], f
        assert (row["p_half"] == row["p_half"]) == (cell.arm == "E")
        assert (row["rel_x_unres"] == row["rel_x_unres"]) == (key[0] == "P-partial-half")
    for key, row in by.items():
        if key[0] in ("P", "P-latent", "P-partial-half") and not cell.boot:
            assert row["B"] is None and row["covered"] is None and math.isnan(row["se_boot"])
        if key[0] == "P-pig50":
            assert row["B"] == 500 and row["rhohat"] == by[(cell.estimator, key[1])]["rhohat"]
    assert ("P-pig50" in {m for m, _ in by}) == (cell.boot and cell.arm in "AFGH")
    store.records(rows)                                       # the rows are a record table as they are


def test_truth_of_every_method(contexts, first_rows, cal):
    marg = (0.2 + 0.3 ** 2) / (1 + 0.3 ** 2)
    for name, rho in (("A", 0.2), ("A-point", 0.3), ("C", 0.2), ("D", 0.2), ("E", 0.2), ("F", 0.2), ("G", 0.0)):
        assert {row["truth"] for row in first_rows[name]} == {rho}
    b = _by(first_rows["B"])
    assert {m: b[(m, "")]["truth"] for m in ("P-partial-half", "P-partial-full")} == {"P-partial-half": 0.2,
                                                                                      "P-partial-full": 0.2}
    for m in ("N1", "N2", "N3", "P", "P-split"):
        assert b[(m, "")]["truth"] == pytest.approx(marg, abs=1e-15)
    for (method, pair), row in _by(first_rows["H"]).items():
        assert row["truth"] == cal.truths.value(0.2, pair) and method in ("N1", "P", "P-pig50")
    n1 = b[("N1", "")]                                         # the truth is the one the interval is judged by
    assert n1["covered"] == int(abs(n1["z_hat"] - math.atanh(marg)) <= 1.96 * n1["se_z"])


def test_reproducible_in_any_order(inp, cal, contexts, first_rows):
    for name in ("A", "B", "E", "H"):
        ctx = contexts[name]
        later = rp.analyse(ctx, 3)
        fresh = rp.prepare(CELLS[name], inp, cal, block_size=64)      # another context, the other order, other blocks
        _same_rows(rp.analyse(fresh, 3, timings={}, detail={}), later)
        _same_rows(rp.analyse(fresh, 0), first_rows[name])
        assert _by(later)[(ctx.cell.estimator, ctx.cell.pairs[0])]["rhohat"] != \
            _by(first_rows[name])[(ctx.cell.estimator, ctx.cell.pairs[0])]["rhohat"]
    timing = rp.analyse(contexts["A"], 0, timing=True)                # the timing-only dataset is another stream
    assert _by(timing)[("P", "")]["rhohat"] != _by(first_rows["A"])[("P", "")]["rhohat"]
    assert contexts["A"].label(0, timing=True).endswith(".timing0") and contexts["A"].label(7).endswith(".rep0007")


# ----------------------------------------------------------------------------
# Recomputation by hand
# ----------------------------------------------------------------------------


def test_arm_a_point_estimate_n1_and_bootstrap_by_hand(contexts):
    ctx = contexts["A"]
    st, r = ctx.structure, 2
    detail = {}
    rows = _by(rp.analyse(ctx, r, detail=detail))
    dataset = f"sim.assoc.{CELLS['A']}.rep{r:04d}"
    assert detail["dataset"] == dataset
    data = dgp.draw(ctx.params, st, common.rng(dataset))

    # P on the replicate's own 50 splits
    V, _ = _own_splits(st, dataset)
    assert np.array_equal(V, detail["V"])
    X, Y = _arm_a_scores(data, st, V)
    np.testing.assert_allclose(detail["half"]["X"], X, rtol=0, atol=1e-10)
    rel_x, rel_y, r_cross, rho, z = _estimate(X[:, 0::2], X[:, 1::2], Y[:, 0::2], Y[:, 1::2])
    p = rows[("P", "")]
    assert [p[f] for f in ("rel_x", "rel_y", "r_cross", "rhohat", "z_hat")] == pytest.approx(
        [rel_x, rel_y, r_cross, rho, z], abs=1e-10)

    # N1 on the full-data scores
    xf, yf = _arm_a_scores(data, st, np.ones((st.D, 1)))
    spearman = float(stats.spearmanr(xf[:, 0], yf[:, 0])[0])
    se = math.sqrt(1.06 / (st.n - 3))
    p_value = 2 * ndtr(-abs(math.atanh(spearman)) / se)
    n1 = rows[("N1", "")]
    assert [n1[f] for f in ("rhohat", "z_hat", "se_z", "p_assoc")] == pytest.approx(
        [spearman, math.atanh(spearman), se, p_value], abs=1e-10)
    assert n1["orthogonal"] == int(p_value > 0.05) and n1["n_xy"] == st.n

    # the first three bootstrap replicates
    res = detail["boot"]
    for b in range(3):
        _, Vb, w_tf, w_tg = _boot_draws(st, dataset, b)
        assert np.array_equal(w_tf, res.w_tf[:, b]) and np.array_equal(w_tg, res.w_tg[:, b])
        Xb, Yb = _arm_a_scores(data, st, Vb)
        w = (w_tf[st.tf] * w_tg[st.tg]).astype(float)
        rel_x, rel_y, r_cross, _, z = _estimate(Xb[:, [0, 2]], Xb[:, [1, 3]], Yb[:, [0, 2]], Yb[:, [1, 3]], w)
        got = res.pairs["P"]
        assert [got.rel_x[b], got.rel_y[b], got.r_cross[b]] == pytest.approx([rel_x, rel_y, r_cross], abs=1e-10)
        assert got.z[b] == pytest.approx(z, abs=1e-10, nan_ok=True)

    # the bootstrap part of the row comes from the z* of this run
    z_star, rx, ry = res.pairs["P"].z, res.pairs["P"].rel_x, res.pairs["P"].rel_y
    kept = np.sort(z_star[(rx > 0) & (ry > 0) & np.isfinite(z_star)])
    n_kept = len(kept)
    k90, k95 = (n_kept + 1) // 20, (n_kept + 1) // 40
    assert p["B"] == 500 and p["B_kept"] == n_kept and p["n_relstar_any"] == int(((rx <= 0) | (ry <= 0)).sum())
    assert (p["z_lo95"], p["z_hi95"]) == (kept[k95 - 1], kept[n_kept - k95])
    assert p["se_boot"] == pytest.approx((kept[n_kept - k90] - kept[k90 - 1]) / (2 * 1.645), abs=1e-14)
    assert p["covered"] == int(kept[k95 - 1] <= math.atanh(0.2) <= kept[n_kept - k95])
    assert p["rel_star_x_all"] == pytest.approx(float(np.nanmean(rx)), abs=1e-14)
    assert p["rel_star_x"] == pytest.approx(float(rx[(rx > 0) & (ry > 0) & np.isfinite(z_star)].mean()), abs=1e-14)

    # P-pig50: the TF and target weights of the same run on the transformed half-scores of the 50 splits
    weights = (res.w_tf[st.tf] * res.w_tg[st.tg]).astype(float)
    want = mt.pig50_row(detail["points"][""], weights, 0.2)
    pig = rows[("P-pig50", "")]
    assert all(pig[f] == want[f] or (pig[f] != pig[f] and want[f] != want[f]) for f in mt.FIELDS["P-pig50"])
    tx1, tx2, ty1, ty2 = (_rin(a) for a in (X[:, 0::2], X[:, 1::2], Y[:, 0::2], Y[:, 1::2]))
    z0 = []
    for b in range(2):                                         # two weight draws over all 50 splits, by loops
        w = weights[:, b]
        rel_x = _zmean([_corr(tx1[:, s], tx2[:, s], w) for s in range(50)])
        rel_y = _zmean([_corr(ty1[:, s], ty2[:, s], w) for s in range(50)])
        r_cross = _zmean([0.5 * (_corr(tx1[:, s], ty2[:, s], w) + _corr(tx2[:, s], ty1[:, s], w)) for s in range(50)])
        z0.append(math.atanh(np.clip(r_cross / math.sqrt(rel_x * rel_y), -0.999, 0.999)))
    np.testing.assert_allclose(mt.pig50(detail["points"][""], weights[:, :2]).z_kept, z0, rtol=0, atol=1e-10)


def test_arm_b_variants_share_the_bootstrap_draws(contexts):
    ctx = contexts["B"]
    st, r = ctx.structure, 1
    detail = {}
    rows = _by(rp.analyse(ctx, r, detail=detail))
    dataset = detail["dataset"]
    data = dgp.draw(ctx.params, st, common.rng(dataset))
    res = detail["boot"]
    assert set(res.pairs) == {"P", "P-partial-half"}
    for b in range(2):
        g, Vb, w_tf, w_tg = _boot_draws(st, dataset, b)
        noise = g.standard_normal((4, st.n))             # after the five draws: split 1 half 1, half 2, split 2 ...
        s = dgp.half_scores(data, Vb, noise.T)
        w = (w_tf[st.tf] * w_tg[st.tg]).astype(float)
        z = _estimate(s.X[:, [0, 2]], s.X[:, [1, 3]], s.Y[:, [0, 2]], s.Y[:, [1, 3]], w)[4]
        assert res.pairs["P"].z[b] == pytest.approx(z, abs=1e-10, nan_ok=True)
        RX = np.column_stack([pa.residualise(s.X[:, c], st.cov, s.G[:, c], w) for c in range(4)])
        RY = np.column_stack([pa.residualise(s.Y[:, c], st.cov, s.G[:, c], w) for c in range(4)])
        rel_x, rel_y, _, _, z = _estimate(RX[:, [0, 2]], RX[:, [1, 3]], RY[:, [0, 2]], RY[:, [1, 3]], w)
        got = res.pairs["P-partial-half"]
        assert [got.rel_x[b], got.rel_y[b]] == pytest.approx([rel_x, rel_y], abs=1e-8)
        assert got.z[b] == pytest.approx(z, abs=1e-8, nan_ok=True)

    # the point parts: the splits' own generators give the covariate noise after the donor order
    V, generators = _own_splits(st, dataset)
    noise = np.column_stack([g.standard_normal((2, st.n)).T for g in generators])
    s = dgp.half_scores(data, V, noise)
    np.testing.assert_allclose(detail["half"]["G"], s.G, rtol=0, atol=1e-12)
    x1, x2, y1, y2, g1, g2 = (a[:, k::2] for a in (s.X, s.Y, s.G) for k in (0, 1))
    half = [np.column_stack([pa.residualise(a[:, c], st.cov, g[:, c]) for c in range(50)])
            for a, g in ((x1, g1), (x2, g2), (y1, g1), (y2, g2))]
    g_full = 0.5 * (g1 + g2)
    full = [np.column_stack([pa.residualise(a[:, c], st.cov, g_full[:, c]) for c in range(50)])
            for a in (x1, x2, y1, y2)]
    for method, scores in (("P-partial-half", half), ("P-partial-full", full)):
        rel_x, rel_y, r_cross, rho, _ = _estimate(*scores)
        row = rows[(method, "")]
        assert [row[f] for f in ("rel_x", "rel_y", "r_cross", "rhohat")] == pytest.approx(
            [rel_x, rel_y, r_cross, rho], abs=1e-8)
        assert (row["rel_x_unres"], row["rel_y_unres"]) == (rows[("P", "")]["rel_x"], rows[("P", "")]["rel_y"])
    assert rows[("P-partial-half", "")]["B"] == rows[("P", "")]["B"] == 500
    assert rows[("P-partial-full", "")]["B"] is None


def test_arm_e_latent_and_rank_forms(contexts):
    ctx = contexts["E"]
    detail = {}
    rows = _by(rp.analyse(ctx, 1, detail=detail))
    y = detail["half"]["Y"]
    assert y.min() == 0.0 and 0.1 < (y > 0).mean() < 0.4          # the observed score at prevalence 0.25
    x1, x2, y1, y2 = (a[:, k::2] for a in (detail["half"]["X"], y) for k in (0, 1))
    assert rows[("P-latent", "")]["p_half"] == pytest.approx(float((y > 0).mean(axis=0).mean()), abs=1e-12)
    assert rows[("P-latent", "")]["rel_x"] == rows[("P-RIN", "")]["rel_x"]
    rin = _estimate(x1, x2, y1, y2)
    assert [rows[("P-RIN", "")][f] for f in ("rel_y", "r_cross", "rhohat")] == pytest.approx(rin[1:4], abs=1e-10)
    latent = mt.point(x1, x2, y1, y2, ctx.nodes, 0.2, binary_y=True)
    assert rows[("P-split", "")]["rhohat"] == latent.psplit["rhohat"]
    assert rows[("P-latent", "")]["rhohat"] == latent.row["rhohat"] != rows[("P-RIN", "")]["rhohat"]
    spearman = float(stats.spearmanr(detail["full"]["X"], detail["full"]["Y"])[0])
    assert rows[("N1", "")]["rhohat"] == pytest.approx(spearman, abs=1e-12)     # N1 reads the observed score
    assert detail["full"]["Y"].min() == 0.0


def test_arm_h_pairs_share_the_l_scores(contexts, cal):
    ctx = contexts["H"]
    st, r = ctx.structure, 1
    detail = {}
    rows = _by(rp.analyse(ctx, r, detail=detail))
    assert ctx.params == cal.arm_h.params(0.2, 0.5) and ctx.layout is armh.layout(st)
    data = armh.draw(ctx.params, st, common.rng(detail["dataset"]))
    V, _ = _own_splits(st, detail["dataset"])
    s = armh.half_scores(data, V)
    for name in ("C", "L", "M"):
        np.testing.assert_array_equal(detail["half"][name], getattr(s, name))
    for pair, (x, y) in (("CL", (s.C, s.L)), ("LM", (s.L, s.M))):
        rel_x, rel_y, r_cross, rho, _ = _estimate(x[:, 0::2], x[:, 1::2], y[:, 0::2], y[:, 1::2])
        row = rows[("P", pair)]
        assert [row[f] for f in ("rel_x", "rel_y", "r_cross", "rhohat")] == pytest.approx(
            [rel_x, rel_y, r_cross, rho], abs=1e-10)
    assert rows[("P", "CL")]["rel_y"] == rows[("P", "LM")]["rel_x"]
    points = detail["points"]
    assert points["CL"].scores[2] is points["LM"].scores[0] and points["CL"].scores[3] is points["LM"].scores[1]
    boot = detail["boot"].pairs
    assert set(boot) == {"CL", "LM"}
    np.testing.assert_array_equal(boot["CL"].rel_y, boot["LM"].rel_x)
    full = armh.full_scores(data)
    assert rows[("N1", "LM")]["rhohat"] == pytest.approx(float(stats.spearmanr(full.L, full.M)[0]), abs=1e-12)
    assert rows[("P-pig50", "CL")]["B"] == rows[("P-pig50", "LM")]["B"] == 500


def _bvn_cdf(a, b, rho):
    """Phi_2(a, b; rho) by numerical integration: int_{-inf}^{a} phi(x) Phi((b - rho x) / sqrt(1 - rho^2)) dx."""
    s = math.sqrt(1.0 - rho * rho)
    return integrate.quad(lambda x: stats.norm.pdf(x) * ndtr((b - rho * x) / s), -np.inf, a,
                          epsabs=1e-15, epsrel=1e-13, limit=200)[0]


def _weighted_tetrachoric(m1, m2, w):
    """The tetrachoric correlation of two 0/1 columns under edge weights: thresholds from the two weighted
    prevalences, then the weighted bivariate-normal log-likelihood of the 2 x 2 table maximised over rho in
    [-0.999, 0.999] by a bounded scalar search."""
    tot = w.sum()
    p1, p2 = (w * m1).sum() / tot, (w * m2).sum() / tot
    n11 = (w * m1 * m2).sum()
    n10, n01 = (w * m1).sum() - n11, (w * m2).sum() - n11
    n00 = tot - n11 - n10 - n01
    a, b = ndtri(p1), ndtri(p2)              # P(I = 1) = p: I = 1{Z > -Phi^-1(p)}, so pi_11 = Phi_2(a, b; rho)

    def minus_loglik(rho):
        pi11 = _bvn_cdf(a, b, rho)
        cells = (pi11, p1 - pi11, p2 - pi11, 1.0 - p1 - p2 + pi11)
        return -sum(n * math.log(max(c, 1e-300)) for n, c in zip((n11, n10, n01, n00), cells))

    return float(optimize.minimize_scalar(minus_loglik, bounds=(-0.999, 0.999), method="bounded",
                                          options={"xatol": 1e-11}).x)


def _weighted_biserial(x, m, w):
    """r_pb sqrt(p (1 - p)) / phi(Phi^-1(p)): r_pb the weighted Pearson correlation of x with the 0/1 column m,
    p the weighted prevalence of m."""
    p = (w * m).sum() / w.sum()
    return _corr(x, m, w) * math.sqrt(p * (1.0 - p)) / stats.norm.pdf(ndtri(p))


def _model_c(zeta, elig, m, lam, n_jk):
    """C of one edge in a half with donor multiplicities m (D,), by explicit matrices: ``zeta`` (S, D) the
    donor-state values (NaN where the donor has no row), ``elig`` (S, D).  A state enters with at least 2 distinct
    donors of the half; weights 1 / (v_jk + tau^2), tau^2 = 0.01 lambda, v_jk = lambda / max(n_jk - 3, 1); the
    covariance of the weighted state means with b shared by the states of a donor and squared multiplicities."""
    var_b = var_u = 0.005 * lam
    present = elig & (m > 0)[None, :]
    enter = np.flatnonzero(present.sum(axis=1) >= 2)
    K = len(enter)
    if K < 2:
        return math.nan
    v = lam / np.maximum(n_jk.T - 3.0, 1.0)                      # (S, D)
    w = np.where(present, 1.0 / (v + var_b + var_u), 0.0)        # zero where the donor has no row in the half
    W = (m[None, :] * w).sum(axis=1)
    mu = np.array([(m * w[k] * np.where(present[k], zeta[k], 0.0)).sum() / W[k] for k in enter])
    V = np.empty((K, K))
    for i, k in enumerate(enter):
        for jj, k2 in enumerate(enter):
            V[i, jj] = var_b * (m ** 2 * w[k] * w[k2]).sum() / (W[k] * W[k2])
        V[i, i] += (m ** 2 * w[k] ** 2 * np.where(present[k], var_u + v[k], 0.0)).sum() / W[k] ** 2
    P = np.eye(K) - np.ones((K, K)) / K
    return float((mu @ P @ mu - np.trace(P @ V)) / (K - 1))


def test_first_bootstrap_replicate_of_arms_e_and_h_from_scratch(contexts):
    # arm E: the half-scores with copies, the threshold of each half at its variance factor v_h, the weighted
    # tetrachoric reliability of the 0/1 score and the weighted biserial cross-correlations
    ctx = contexts["E"]
    st, p = ctx.structure, ctx.params
    assert ctx.cell.boot and (p.psi, p.delta) == (0.0, 0.0)
    detail = {}
    rp.analyse(ctx, 2, detail=detail)
    dataset = detail["dataset"]
    data = dgp.draw(p, st, common.rng(dataset))
    _, Vb, w_tf, w_tg = _boot_draws(st, dataset, 0)
    assert Vb.max() >= 2                                         # the halves of the replicate hold copies
    w = (w_tf[st.tf] * w_tg[st.tg]).astype(float)
    X, Y = _arm_a_scores(data, st, Vb)                           # latent scores: T + sigma x the weighted error mean
    total = (Vb * st.w[:, None]).sum(axis=0)
    v_h = (Vb ** 2 * st.w[:, None]).sum(axis=0) / total ** 2
    W_h = ((Vb > 0) * st.w[:, None]).sum(axis=0)                 # the half weight without the copies
    assert not np.allclose(v_h, 1.0 / W_h)
    c_h = np.sqrt(1.0 + p.sigma_y ** 2 * v_h) * ndtri(1.0 - p.pi)
    I = (Y > c_h[None, :]).astype(float)
    I_wrong = (Y > (np.sqrt(1.0 + p.sigma_y ** 2 / W_h) * ndtri(1.0 - p.pi))[None, :]).astype(float)
    assert (I != I_wrong).any()                                  # the factor of the threshold matters here
    tx = _rin(X)
    rel_x = _zmean([_corr(tx[:, 2 * s], tx[:, 2 * s + 1], w) for s in range(2)])
    rel_y = _zmean([_weighted_tetrachoric(I[:, 2 * s], I[:, 2 * s + 1], w) for s in range(2)])
    r_cross = _zmean([0.5 * (_weighted_biserial(tx[:, 2 * s], I[:, 2 * s + 1], w)
                             + _weighted_biserial(tx[:, 2 * s + 1], I[:, 2 * s], w)) for s in range(2)])
    got = detail["boot"].pairs["P-latent"]
    assert [got.rel_x[0], got.rel_y[0], got.r_cross[0]] == pytest.approx([rel_x, rel_y, r_cross], abs=1e-8)
    z = math.atanh(np.clip(r_cross / math.sqrt(rel_x * rel_y), -0.999, 0.999))
    assert got.z[0] == pytest.approx(z, abs=1e-7)

    # arm H: C of the four halves with copies by explicit matrices, L and M by sums over donors
    ctx = contexts["H"]
    st, p = ctx.structure, ctx.params
    detail = {}
    rp.analyse(ctx, 2, detail=detail)
    dataset = detail["dataset"]
    data = armh.draw(p, st, common.rng(dataset))
    _, Vb, w_tf, w_tg = _boot_draws(st, dataset, 0)
    assert Vb.max() >= 2
    w = (w_tf[st.tf] * w_tg[st.tg]).astype(float)
    rows_ = np.argwhere(st.elig)                                  # the rows in the order edge, state, donor
    lay = ctx.layout.rows
    assert np.array_equal(rows_, np.column_stack([lay.edge, lay.state, lay.donor]))
    zeta = np.full(st.elig.shape, np.nan)
    zeta[tuple(rows_.T)] = data.zeta()
    C = np.array([[_model_c(zeta[e], st.elig[e], Vb[:, h], p.lam, st.n_jk) for h in range(4)] for e in range(st.n)])
    code = armh.half_scores(data, Vb)
    np.testing.assert_array_equal(np.isnan(C), np.isnan(code.C))
    np.testing.assert_allclose(C, code.C, rtol=1e-10, atol=1e-14)
    mean = lambda E: (E @ Vb) / (st.w @ Vb)                     # noqa: E731  weighted donor mean of w_j eta_ej
    xi, eps_L = mean(data.E_xi) / math.sqrt(2.0), mean(data.E_L) / math.sqrt(2.0)
    sign_r0 = np.where(data.r0 >= 0, 1.0, -1.0)[:, None]
    L = np.where(data.r0[:, None] + 0.05 * xi >= 0, 1.0, -1.0) * (sign_r0 * data.T_L[:, None] + p.sigma_L * eps_L)
    M = data.T_M[:, None] + p.sigma_M * mean(data.E_M)
    for pair, (x, y) in (("CL", (C, L)), ("LM", (L, M))):
        rel_x, rel_y, r_cross, _, z = _estimate(x[:, [0, 2]], x[:, [1, 3]], y[:, [0, 2]], y[:, [1, 3]], w)
        got = detail["boot"].pairs[pair]
        assert [got.rel_x[0], got.rel_y[0], got.r_cross[0]] == pytest.approx([rel_x, rel_y, r_cross], abs=1e-10)
        assert got.z[0] == pytest.approx(z, abs=1e-10, nan_ok=True)


# ----------------------------------------------------------------------------
# Failures
# ----------------------------------------------------------------------------


def test_a_constant_score_gives_a_status(contexts, monkeypatch):
    plain = dgp.half_scores

    def constant_x(data, V, noise=None, latent=False):
        s = plain(data, V, noise, latent)
        return dgp.Scores(np.ones_like(s.X), s.Y, s.G)

    monkeypatch.setattr(dgp, "half_scores", constant_x)
    rows = _by(rp.analyse(contexts["A"], 5))
    assert list(rows) == list(grid.rows(contexts["A"].cell))
    assert {row["status"] for row in rows.values()} == {mt.NO_RHOHAT}
    p = rows[("P", "")]
    assert math.isnan(p["rhohat"]) and p["B"] == 500 and p["B_kept"] == 0 and math.isnan(p["z_lo95"])
    assert p["covered"] is None and p["eq_claim"] == 0 and p["truth"] == 0.2
    rows = _by(rp.analyse(contexts["E"], 5))                  # arm E: the tetrachoric form without a variable X
    assert {row["status"] for row in rows.values()} == {mt.NO_RHOHAT}


def test_a_numerical_error_becomes_the_status_and_other_errors_pass(contexts, first_rows, monkeypatch):
    ctx = contexts["A"]

    def boom(*args, **kwargs):
        raise FloatingPointError("underflow in the test")

    with monkeypatch.context() as m:
        m.setattr(mt, "n3", boom)
        rows = _by(rp.analyse(ctx, 0))
    assert rows[("N3", "")]["status"] == "failed: FloatingPointError"
    assert rows[("N3", "")]["note"] == "FloatingPointError: underflow in the test"
    assert math.isnan(rows[("N3", "")]["rhohat"]) and rows[("N3", "")]["B"] is None and rows[("N3", "")]["truth"] == 0.2
    rows[("N3", "")] = _by(first_rows["A"])[("N3", "")]
    _same_rows(list(rows.values()), first_rows["A"])           # every other row is untouched

    def singular(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    with monkeypatch.context() as m:
        m.setattr(mt, "point_from_scores", singular)
        rows = _by(rp.analyse(ctx, 0))
    failed = {key for key, row in rows.items() if row["status"] == "failed: LinAlgError"}
    assert failed == {("P", ""), ("P-split", ""), ("P-pig50", "")}
    assert rows[("P", "")]["B"] == 500 and math.isnan(rows[("P", "")]["rel_x"])      # the bootstrap still ran
    assert rows[("P-pig50", "")]["B"] is None and rows[("N1", "")]["status"] == mt.OK

    with monkeypatch.context() as m:
        m.setattr(rp.bootstrap, "run", boom)
        rows = _by(rp.analyse(ctx, 0))
    assert {key for key, row in rows.items() if row["status"] != mt.OK} == {("P", ""), ("P-pig50", "")}
    assert rows[("P", "")]["rhohat"] == _by(first_rows["A"])[("P", "")]["rhohat"] and rows[("P", "")]["B"] is None

    def wrong(*args, **kwargs):
        raise KeyError("an error of the code")

    with monkeypatch.context() as m:
        m.setattr(mt, "n1_n2", wrong)
        with pytest.raises(KeyError):
            rp.analyse(ctx, 0)


def test_a_split_with_an_empty_half_fails_every_row(contexts, monkeypatch):
    for name in ("A", "H"):
        ctx = contexts[name]
        with monkeypatch.context() as m:
            m.setattr(sp, "split_batch", lambda orders, counts, mults=None: np.ones(np.shape(orders), dtype=np.int8))
            rows = rp.analyse(ctx, 0)
        assert [(row["method"], row["unit"]) for row in rows] == list(grid.rows(ctx.cell))
        assert all(row["status"] == mt.FAILED_SPLIT and row["note"] and math.isnan(row["rhohat"]) for row in rows)
        assert all(row["truth"] == ctx.truths[(row["method"], row["unit"])] for row in rows)


def test_a_bootstrap_half_without_donors_has_no_score(contexts):
    for name, names in (("A", ("X", "Y")), ("B", ("X", "Y")), ("H", ("C", "L", "M"))):
        ctx = contexts[name]
        st = ctx.structure
        draw = armh.draw if name == "H" else dgp.draw
        data = draw(ctx.params, st, common.rng("sim.assoc.test.empty_half"))
        V = np.zeros((st.D, 4), dtype=np.int64)
        V[:, 0], V[:5, 2], V[5:, 3] = 2, 1, 3                  # column 1 is a half without a donor
        assert list(rp.empty_halves(V, st.w)) == [False, True, False, False]
        generators = [np.random.default_rng(1)]
        s = rp.half_scores(ctx, data, V, generators, 4)
        for prop in names:
            assert np.isnan(s[prop][:, 1]).all() and np.isfinite(s[prop][:, [0, 3]]).all()
        if name == "B":
            assert np.isfinite(s["G"]).all()
        else:
            assert "G" not in s
        full = rp.full_scores(ctx, data)
        np.testing.assert_allclose(s[names[-1]][:, 0], full[names[-1]], rtol=0, atol=1e-12)   # every donor twice


# ----------------------------------------------------------------------------
# Calibration, context, records
# ----------------------------------------------------------------------------


def test_calibration_values_and_table(inp, cal):
    cells = [c for c in rp.cells_of(inp) if c.arm != "H"]
    assert [s.cell_id for s in cal.sigma] == [c.cell_id for c in cells] and len(cells) == 125
    for c in (cells[0], cells[-1]):
        p = dgp.prepare(c, inp)
        s = cal.of(c.cell_id)
        assert (s.sigma_x, s.sigma_y, s.rel_x, s.rel_y) == (p.sigma_x, p.sigma_y, c.rel_x, c.rel_y)
        assert abs(s.achieved_x - c.rel_x) <= 1e-4 and abs(s.achieved_y - c.rel_y) <= 1e-4
    assert cal.source == inp.source and cal.J_main == 5 and cal.n_splits == 50
    t = cal.table()
    assert tuple(t.columns) == rp.CALIBRATION_COLUMNS and len(t) == 2 * 125 + 8 + 4
    assert set(t["quantity"]) == {"sigma_x", "sigma_y", "lambda", "sigma_M", "sigma_L", "truth_CL", "truth_LM"}
    sig = t[t["quantity"].isin(["sigma_x", "sigma_y"])]
    assert (sig["flag"] == "ok").all() and (sig["n"] == 50).all() and sig["steps"].isna().all()
    assert ((sig["achieved"] - sig["target"]).abs() <= 1e-4).all()
    h = t[t["arm"] == "H"].set_index(["unit", "quantity"])
    assert h.loc[("arm=H,rel=0.25", "lambda"), "value"] == cal.arm_h.get("lambda", 0.25).value
    assert h.loc[("arm=H,rho=0.2,rel=0.5", "sigma_L"), "value"] == cal.arm_h.get("sigma_L", 0.5, 0.2).value
    assert h.loc[("arm=H,rho=0.2,rel=0.5", "sigma_L"), "stream"] == "sim.assoc.H.calib.rho=0.2,rel=0.5"
    assert h.loc[("arm=H,rho=0", "truth_LM"), "value"] == cal.truths.value(0, "LM")
    assert h.loc[("arm=H,rho=0", "truth_LM"), "stream"] == "sim.assoc.H.truth"
    assert h.loc[("arm=H,rho=0", "truth_LM"), "n"] == 6 and h.loc[("arm=H,rel=0.5", "sigma_M"), "n"] == 4
    assert set(h["flag"]) <= {"ok", "not reached", ""}
    assert "arm=H,rho=0,rel=0.25" in {c.cell_id for c in rp.cells_of(inp, "H")}


def test_calibration_is_deterministic_and_stored(inp, cal, tmp_path):
    again = rp.calibrate(inp, h_level_reps=4, h_cell_reps=3, h_truth_draws=6)
    assert again.to_dict() == cal.to_dict()
    path_json, path_csv = rp.write_calibration(cal, tmp_path)
    assert (path_json, path_csv) == (tmp_path / "params" / "calibration.json", tmp_path / "params" / "calibration.csv")
    back = rp.read_calibration(tmp_path)
    assert back == cal and json.dumps(back.to_dict()) == json.dumps(cal.to_dict())
    stored = pd.read_csv(path_csv, keep_default_na=False, na_values=[""], float_precision="round_trip")
    assert tuple(stored.columns) == rp.CALIBRATION_COLUMNS and len(stored) == len(cal.table())
    for c in ("value", "target", "achieved", "lo", "hi", "mc_se"):
        np.testing.assert_array_equal(stored[c].to_numpy(), cal.table()[c].to_numpy())
    assert list(stored["unit"]) == list(cal.table()["unit"]) and list(stored["n"]) == list(cal.table()["n"])
    assert path_csv.read_text().splitlines()[0] == ",".join(rp.CALIBRATION_COLUMNS)
    only_a = rp.calibrate(inp, arms="A")
    assert only_a.arm_h is None and only_a.truths is None and {s.arm for s in only_a.sigma} == {"A"}
    assert rp.read_calibration(rp.write_calibration(only_a, tmp_path / "a")[0].parents[1]) == only_a
    with pytest.raises(ValueError):
        rp.prepare(CELLS["H"], inp, only_a)
    with pytest.raises(KeyError):
        rp.prepare(CELLS["B"], inp, only_a)
    with pytest.raises(ValueError):
        rp.calibrate(inp, arms="AZ")


def test_context_of_a_cell(inp, cal, contexts):
    a = contexts["A"]
    assert a.cell.cell_id == CELLS["A"] and a.structure is inp.main and a.B == 500 and a.fixed is None
    assert a.params == dataclasses.replace(dgp.prepare(a.cell, inp))
    assert a.rows == grid.rows(a.cell) and a.variants == {("P", ""): "P"} and a.pairs == {"": ("X", "Y")}
    assert contexts["G"].structure is inp.structures[8] and contexts["G"].structure.n < inp.main.n
    assert contexts["B"].variants == {("P", ""): "P", ("P-partial-half", ""): "P-partial-half"}
    assert contexts["B"].fixed.n == inp.main.n
    assert contexts["E"].kinds == {"P-latent": ("continuous", "binary")}
    assert contexts["H"].variants == {("P", "CL"): "CL", ("P", "LM"): "LM"}
    assert contexts["D"].variants == {} and contexts["A-point"].variants == {}
    moved = dataclasses.replace(cal, sigma=tuple(dataclasses.replace(s, sigma_x=2 * s.sigma_x) for s in cal.sigma))
    assert rp.prepare(a.cell, inp, moved).params.sigma_x == 2 * a.params.sigma_x      # the stored value is used
    with pytest.raises(KeyError):
        rp.prepare("arm=A,rho=0.7,rel_x=0.5,rel_y=0.5,omega=0", inp, cal)
    with pytest.raises(ValueError):
        rp.prepare(a.cell, inp, cal, B=501)
    short = rp.prepare(a.cell, inp, cal, B=40)
    rows = _by(rp.analyse(short, 0))
    assert rows[("P", "")]["B"] == 40 and rows[("P-pig50", "")]["B"] == 40 and rows[("N3", "")]["B"] == 200


def test_rows_go_through_the_store(contexts, first_rows, tmp_path):
    ctx = contexts["H"]
    st = store.Store(tmp_path, ctx.cell.label)
    assert store.run(st, 2, lambda r: rp.analyse(ctx, r), batch=2) == 2 and st.done() == {0, 1}
    back = st.read()
    assert len(back) == 12 and set(rp.COLUMNS) <= set(back.columns)
    assert back[["replicate", "method", "unit"]].drop_duplicates().shape[0] == 12
    assert sorted(back["unit"].unique()) == ["CL", "LM"] and (back["status"] == "ok").all()
    first = back[back["replicate"] == 0].set_index(["method", "unit"])
    for row in first_rows["H"]:
        stored = first.loc[(row["method"], row["unit"])]
        for f in ("rhohat", "z_hat", "truth", "se_boot", "rel_star_x_all"):
            assert stored[f] == row[f] or (pd.isna(stored[f]) and math.isnan(row[f]))
        for f in ("B", "covered", "clipped", "n_relstar_any", "n_used"):     # counts and flags: None is missing
            assert (pd.isna(stored[f]) and row[f] is None) or stored[f] == row[f]
    assert back["decision"].isna().all() and back["estimate"].isna().all()   # the core columns are not used
    # a stored column has the type that its values allow; ``typed`` gives one type per column
    assert back["B"].dtype == np.float64 and back["covered"].dtype == np.int64 and back["n_used"].isna().all()
    for frame in (rp.typed(back), rp.typed(first_rows["H"]), rp.typed(first_rows["A-point"])):
        assert frame["replicate"].dtype == np.int64
        assert all(frame[c].dtype == np.float64 for c in rp.FLOAT_COLUMNS)
        assert all(str(frame[c].dtype) == "Int64" for c in rp.COUNT_COLUMNS)
        assert all(str(frame[c].dtype) == "Int8" for c in rp.FLAG_COLUMNS)
        assert all(isinstance(v, str) for c in rp.TEXT_COLUMNS for v in frame[c])
    t = rp.typed(back)
    assert t["n_used"].isna().all() and t.loc[t["method"] == "N1", "B"].isna().all() and t["note"].eq("").all()
    assert list(t.loc[t["method"] == "P", "B"]) == [500] * 4 and set(t["covered"].dropna()) <= {0, 1}
    assert set(rp.COLUMNS) == set(rp.KEY + rp.TEXT_COLUMNS + rp.FLOAT_COLUMNS + rp.COUNT_COLUMNS + rp.FLAG_COLUMNS)
