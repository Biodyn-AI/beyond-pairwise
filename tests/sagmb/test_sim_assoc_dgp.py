"""Tests of the generator of arms A to G of the C4 simulation (``sagmb.sim.assoc.dgp``).

Exact checks: the draws against a literal reimplementation of the key written here with loops, the half-scores
against the weighted donor means, the calibration of sigma against the closed form and a root finder.  Checks by
simulation use a synthetic structure of 5,000 edges and a few replicates; their tolerances are about four Monte
Carlo standard errors (the per-replicate SD of each quantity on this structure is quoted next to its bound).
"""
from __future__ import annotations

import math
import time

import numpy as np
import pytest
from scipy import optimize, special

from sagmb import common
from sagmb.assoc import splits as sp
from sagmb.sim.assoc import design as grid
from sagmb.sim.assoc import dgp
from sagmb.sim.assoc import inputs as si


@pytest.fixture(scope="module")
def inp():
    return si.synthetic(5, n_tf=200, n_target=1000, n_edges=5000)


@pytest.fixture(scope="module")
def cells(inp):
    return {c.cell_id: c for c in grid.cells(dict(inp.e4_sizes), inp.J_main)}


def _rng(*parts) -> np.random.Generator:
    return common.rng("test.sim.assoc.dgp." + ".".join(str(p) for p in parts))


def _data(cells, inp, cell_id: str, r: int = 0):
    p = dgp.prepare(cells[cell_id], inp)
    return p, dgp.draw(p, inp.structures[p.J], _rng(cell_id, r))


def pair_moment(x, y, codes) -> float:
    """The mean of x_e y_f over the ordered pairs e != f of edges that share a node."""
    k = np.bincount(codes)
    sx, sy = np.bincount(codes, weights=x), np.bincount(codes, weights=y)
    return (float(sx @ sy) - float(x @ y)) / float((k * (k - 1)).sum())


def z_mean(r) -> float:
    return float(np.tanh(np.mean(np.arctanh(r))))


def column_corr(a, b) -> np.ndarray:
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    return (a * b).sum(axis=0) / np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))


def _bootstrap_halves(inp, label: str, n: int) -> np.ndarray:
    """The weight matrix of n bootstrap splits (2 n halves with copies)."""
    g = _rng(label)
    mults = np.stack([sp.draw_multiplicities(g, inp.D) for _ in range(n)])
    orders = np.stack([sp.draw_order(g, inp.D, m) for m in mults])
    return sp.halves_matrix(sp.split_batch(orders, inp.N_state, mults), mults)


A_CELL = "arm=A,rho=0.5,rel_x=0.25,rel_y=0.8,omega=0.3"
A_NULL = "arm=A,rho=0,rel_x=0.25,rel_y=0.25,omega=0"
B_CELL = "arm=B,rho=0.2,rel_x=0.5,rel_y=0.5"
C_HALF = "arm=C,rho=0.1,rel_x=0.25,rel_y=0.25"
C_FULL = "arm=C,rho=0.2,rel_x=0.25,rel_y=0.25"
D_CELL = "arm=D,rho=0,rel_x=0.5,rel_y=0.5"
E_CELL = "arm=E,rho=0.2,rel_x=0.5,rel_y=0.5,pi=0.1"
F_NULL = "arm=F,rho=0,rel_x=0.5,rel_y=0.5"
G_CELL = "arm=G,rho=0,rel_x=0.25,rel_y=0.25,J=12"


# ----------------------------------------------------------------------------
# sigma
# ----------------------------------------------------------------------------


def test_split_half_corr_by_hand():
    # V = 1, sigma = 1: equal halves 1 / (1 + 2); halves 1/4 and 3/4: 1 / sqrt((1 + 4)(1 + 4/3))
    assert dgp.split_half_corr(1.0, 0.5, 0.5) == pytest.approx(1 / 3)
    assert dgp.split_half_corr(1.0, 0.25, 0.75) == pytest.approx(1 / math.sqrt(5 * 7 / 3))
    assert dgp.split_half_corr(2.0, 0.5, 0.5, V=4.0) == pytest.approx(4 / (4 + 8))
    assert dgp.split_half_corr(0.0, 0.3, 0.7) == 1.0
    W = np.array([[0.5, 0.5], [0.25, 0.75], [0.6, 0.4]])
    by_hand = math.tanh(sum(math.atanh(dgp.split_half_corr(0.7, a, b)) for a, b in W) / 3)
    assert dgp.expected_reliability(0.7, W) == pytest.approx(by_hand, rel=1e-13)
    # at a given sigma equal halves give the largest correlation, and the reliability falls as sigma grows
    assert dgp.split_half_corr(0.7, 0.25, 0.75) < dgp.split_half_corr(0.7, 0.5, 0.5)
    values = [dgp.expected_reliability(s, W) for s in (0.1, 0.5, 1.0, 2.0)]
    assert values == sorted(values, reverse=True)
    for bad in (np.array([0.5, 0.5]), np.array([[0.0, 1.0]]), np.zeros((0, 2))):
        with pytest.raises(ValueError):
            dgp.expected_reliability(1.0, bad)


def test_sigma_at_equal_halves_is_the_closed_form():
    equal = np.full((50, 2), 0.5)
    for rel in grid.LEVELS:
        for V in (1.0, 1.09):
            sigma = dgp.calibrate_sigma(rel, equal, V)
            assert sigma == math.sqrt(V * (1 - rel) / (2 * rel)) == dgp.sigma_equal_halves(rel, V)
            assert dgp.expected_reliability(sigma, equal, V) == pytest.approx(rel, rel=1e-13)
    for bad in (0.0, 1.0, -0.2, 1.5):
        with pytest.raises(ValueError):
            dgp.sigma_equal_halves(bad)


def test_sigma_by_bisection_on_unequal_halves(inp):
    hand = np.array([[0.2, 0.8], [0.5, 0.5], [0.35, 0.65], [0.7, 0.3]])
    for W in (inp.split_W, hand):
        assert (np.abs(W - 0.5) > 0.05).any()
        for rel in grid.LEVELS:
            sigma = dgp.calibrate_sigma(rel, W)
            assert abs(dgp.expected_reliability(sigma, W) - rel) <= dgp.TOL_REL == 1e-4
            assert 0 < sigma < dgp.sigma_equal_halves(rel)          # unequal halves need a smaller sigma
            root = optimize.brentq(lambda s: dgp.expected_reliability(s, W) - rel, 1e-3, 50.0, xtol=1e-14)
            assert sigma == pytest.approx(root, rel=2e-3)
            tight = dgp.calibrate_sigma(rel, W, tol=1e-12)
            assert tight == pytest.approx(root, rel=1e-9)


# ----------------------------------------------------------------------------
# Parameters and truths
# ----------------------------------------------------------------------------


def test_prepare_gives_the_constants_of_each_arm(inp, cells):
    for cell in cells.values():
        if cell.arm == "H":
            with pytest.raises(ValueError):
                dgp.prepare(cell, inp)
            continue
        p = dgp.prepare(cell, inp)
        assert p == dgp.prepare(cell, inp) and p.cell_id == cell.cell_id and p.J == cell.structure
        assert p.sigma_x == dgp.calibrate_sigma(cell.rel_x, inp.split_W)
        assert p.sigma_y == dgp.calibrate_sigma(cell.rel_y, inp.split_W)
        assert p.shares == ((0.4, 0.2, 0.4) if cell.arm == "F" else (0.2, 0.1, 0.7)) and p.V_x == p.V_y == 1.0
        assert p.omega == (cell.omega if cell.arm == "A" else 0.0)
        assert p.delta == (0.3 if cell.arm == "B" else 0.0) and p.psi == (0.3 if cell.arm == "D" else 0.0)
        assert (p.pi is None) == (cell.arm != "E")
        if cell.arm == "C":
            assert p.corr == (pytest.approx(cell.rho / 0.2), 0.0, 0.0) and max(p.corr) <= 1.0
        else:
            assert p.corr == (cell.rho,) * 3
        assert p.truth_partial == cell.rho
        assert p.truth == pytest.approx((cell.rho + 0.09) / 1.09 if cell.arm == "B" else cell.rho)
    assert dgp.prepare(cells[C_FULL], inp).corr == (1.0, 0.0, 0.0)
    assert dgp.prepare(cells[G_CELL], inp).J == 12
    # sigma depends on the reliability and on the splits only: the same in every arm and on every structure
    assert len({dgp.prepare(cells[c], inp).sigma_x for c in (A_NULL, C_FULL, G_CELL)}) == 1
    assert dgp.truths(0.2, 0.3) == (pytest.approx(0.29 / 1.09), 0.2) and dgp.truths(0.5) == (0.5, 0.5)


def test_truths_by_simulation(inp, cells):
    # arm B: corr(T^X + delta Q, T^Y + delta Q) = (0.2 + 0.09) / 1.09 = 0.266 and corr(T^X, T^Y) = rho
    marg, part, q_var, q_z = [], [], [], []
    for r in range(12):
        p, d = _data(cells, inp, B_CELL, r)
        marg.append(np.corrcoef(d.T_x + p.delta * d.Q, d.T_y + p.delta * d.Q)[0, 1])
        part.append(np.corrcoef(d.T_x, d.T_y)[0, 1])
        q_var.append(np.mean(d.Q ** 2))
        q_z.append(np.mean(d.Q * inp.main.Z))
    assert np.mean(marg) == pytest.approx(p.truth, abs=0.03)           # SD of one replicate 0.024
    assert np.mean(part) == pytest.approx(p.truth_partial, abs=0.03)
    assert np.mean(q_var) == pytest.approx(1.0, abs=0.04) and np.mean(q_z) == pytest.approx(0.5, abs=0.03)


# ----------------------------------------------------------------------------
# The draws against a literal reimplementation of the key
# ----------------------------------------------------------------------------


def _literal(p: dgp.Params, s: si.Structure, rng: np.random.Generator) -> dict:
    """The replicate written out from the key, component by component, with the draws in the documented order."""
    D, n = s.D, s.n
    s_T, s_G, s_E = p.shares
    pop = [rng.standard_normal((2, m)) for m in (s.n_T, s.n_G, n)]
    comp_x, comp_y = [], []
    for z, share, c in zip(pop, p.shares, p.corr):
        comp_x.append(math.sqrt(share) * z[0])
        comp_y.append(math.sqrt(share) * (c * z[0] + math.sqrt(max(0.0, 1 - c * c)) * z[1]))
    out = {"T_x": np.array([comp_x[0][s.tf[e]] + comp_x[1][s.tg[e]] + comp_x[2][e] for e in range(n)]),
           "T_y": np.array([comp_y[0][s.tf[e]] + comp_y[1][s.tg[e]] + comp_y[2][e] for e in range(n)])}
    a_x, b_x, g_x = (rng.standard_normal((D, m)) for m in (s.n_T, s.n_G, n))
    a_y, b_y, g_y = (p.omega * first + math.sqrt(1 - p.omega ** 2) * rng.standard_normal((D, m))
                     for first, m in ((a_x, s.n_T), (b_x, s.n_G), (g_x, n)))
    eta_x, eta_y = np.empty((D, n)), np.empty((D, n))
    for j in range(D):
        for eta, (a, b, g) in ((eta_x, (a_x, b_x, g_x)), (eta_y, (a_y, b_y, g_y))):
            eta[j] = (math.sqrt(s_T) * a[j, s.tf] + math.sqrt(s_G) * b[j, s.tg] + math.sqrt(s_E) * g[j]) \
                / math.sqrt(s.w[j])
    out.update(eta_x=eta_x, eta_y=eta_y)
    if p.arm in ("B", "D"):
        zt, zg, ze = rng.standard_normal(s.n_T), rng.standard_normal(s.n_G), rng.standard_normal(n)
        shared = math.sqrt(0.2) * zt[s.tf] + math.sqrt(0.1) * zg[s.tg] + math.sqrt(0.7) * ze
        if p.arm == "B":
            out["Q"] = 0.5 * s.Z + math.sqrt(0.75) * shared
            out["g"] = np.exp(-s.Z / 2) / math.sqrt(np.mean(np.exp(-s.Z)))
            out["noise_full"] = rng.standard_normal(n)
        else:
            out["xi"] = shared
    return out


@pytest.mark.parametrize("cell_id", [A_CELL, A_NULL, B_CELL, C_HALF, C_FULL, D_CELL, E_CELL, F_NULL, G_CELL])
def test_draw_equals_the_literal_generator(inp, cells, cell_id):
    p, d = _data(cells, inp, cell_id)
    s = inp.structures[p.J]
    want = _literal(p, s, _rng(cell_id, 0))
    assert d.n == s.n and d.D == s.D and d.T_x.shape == (s.n,) and d.E_x.shape == (s.D, s.n)
    for name in ("T_x", "T_y", "eta_x", "eta_y"):
        assert np.allclose(getattr(d, name), want[name], rtol=1e-11, atol=1e-11)
    for name in ("Q", "g", "xi", "noise_full"):
        if name in want:
            assert np.allclose(getattr(d, name), want[name], rtol=1e-11, atol=1e-11)
        else:
            assert getattr(d, name) is None
    assert np.allclose(d.E_x, d.eta_x * np.sqrt(d.w)[:, None])
    if p.arm == "B":
        assert np.mean(d.g ** 2) == pytest.approx(1.0, rel=1e-12)
    for a in (d.T_x, d.E_x, d.E_y, d.A_x, d.A_y):
        assert not a.flags.writeable


def test_draw_is_reproducible_from_its_label(inp, cells):
    p = dgp.prepare(cells[A_CELL], inp)
    a = dgp.draw(p, inp.main, common.rng("sim.assoc." + A_CELL + ".rep0003"))
    b = dgp.draw(p, inp.main, common.rng("sim.assoc." + A_CELL + ".rep0003"))
    c = dgp.draw(p, inp.main, common.rng("sim.assoc." + A_CELL + ".rep0004"))
    V = sp.halves_matrix(inp.split_half[:3])
    assert np.array_equal(a.T_x, b.T_x) and np.array_equal(a.E_y, b.E_y)
    assert np.array_equal(dgp.half_scores(a, V).Y, dgp.half_scores(b, V).Y)
    assert not np.array_equal(a.T_x, c.T_x) and not np.array_equal(a.E_x, c.E_x)
    with pytest.raises(ValueError):
        dgp.draw(dgp.prepare(cells[G_CELL], inp), inp.main, _rng("wrong structure"))


# ----------------------------------------------------------------------------
# Half-scores against the weighted donor means
# ----------------------------------------------------------------------------


def _epsilon(eta: np.ndarray, V: np.ndarray, w: np.ndarray) -> np.ndarray:
    """epsilon(h)_e = sum_j V[j, h] w_j eta_ej / sum_j V[j, h] w_j, half by half and donor by donor."""
    out = np.zeros((eta.shape[1], V.shape[1]))
    for h in range(V.shape[1]):
        total = 0.0
        for j in range(V.shape[0]):
            out[:, h] += V[j, h] * w[j] * eta[j]
            total += V[j, h] * w[j]
        out[:, h] /= total
    return out


def _halves(inp) -> np.ndarray:
    """Halves without copies (3 splits), with copies (3 bootstrap splits) and the full data (a column of ones)."""
    return np.concatenate([sp.halves_matrix(inp.split_half[:3]), _bootstrap_halves(inp, "halves", 3),
                           np.ones((inp.D, 1), dtype=np.int64)], axis=1)


@pytest.mark.parametrize("cell_id", [A_CELL, B_CELL, D_CELL, E_CELL, F_NULL])
def test_half_scores_are_the_weighted_donor_means(inp, cells, cell_id):
    p, d = _data(cells, inp, cell_id)
    V = _halves(inp)
    assert V.max() > 1 and (V[:, -1] == 1).all()
    eps_x, eps_y = _epsilon(d.eta_x, V, d.w), _epsilon(d.eta_y, V, d.w)
    v = (V ** 2 * d.w[:, None]).sum(axis=0) / (V * d.w[:, None]).sum(axis=0) ** 2
    C, v_module = dgp.half_design(V, d.w)
    assert np.allclose(v_module, v) and v[-1] == pytest.approx(1.0)
    assert np.allclose(v[:6], 1 / inp.split_W[:3].ravel())              # without copies v_h = 1 / W_h
    assert np.allclose(eps_x, d.E_x.T @ C)
    noise = _rng("noise", cell_id).standard_normal((d.n, V.shape[1]))
    s = dgp.half_scores(d, V, noise if p.arm == "B" else None, latent=True)
    g = 1.0 if d.g is None else d.g[:, None]
    nuisance = 0.0 if d.Q is None else (p.delta * d.Q)[:, None]
    assert s.X.shape == s.Y.shape == (d.n, V.shape[1]) and s.X.flags.f_contiguous
    assert np.allclose(s.X, d.T_x[:, None] + nuisance + p.sigma_x * g * eps_x, rtol=1e-10, atol=1e-10)
    if p.arm == "D":
        want = d.T_y[:, None] + p.sigma_y * (math.sqrt(0.6) * d.xi[:, None] + math.sqrt(0.7) * eps_y)
    else:
        want = d.T_y[:, None] + nuisance + p.sigma_y * g * eps_y
    assert np.allclose(s.Y, want, rtol=1e-10, atol=1e-10)
    observed = dgp.half_scores(d, V, noise if p.arm == "B" else None)
    if p.arm == "E":
        c = np.sqrt(1.0 + p.sigma_y ** 2 * v) * special.ndtri(1 - p.pi)
        assert np.allclose(dgp.thresholds(p, v), c)
        assert np.allclose(observed.Y, np.maximum(want - c, 0.0), rtol=1e-10, atol=1e-10)
        assert (observed.Y >= 0).all() and (observed.Y == 0).mean() > 0.8
    else:
        assert np.array_equal(observed.Y, s.Y)
        with pytest.raises(ValueError):
            dgp.thresholds(p, v)
    if p.arm == "B":
        nu = 0.3 * eps_x / np.sqrt(v) + 0.3 * eps_y / np.sqrt(v) + math.sqrt(0.82) * noise
        assert np.allclose(s.G, d.Q[:, None] + 0.3 * nu, rtol=1e-10, atol=1e-10)
        assert dgp.half_scores(d, V).G is None                          # no noise, no covariate
    else:
        assert s.G is None
    # the full data: the column of ones, and a half with every donor once
    full = dgp.full_scores(d, latent=True)
    assert full.X.shape == (d.n,) and np.allclose(full.X, s.X[:, -1], rtol=1e-12, atol=1e-12)
    assert np.allclose(full.Y, s.Y[:, -1], rtol=1e-12, atol=1e-12)
    if p.arm == "B":
        nu = (0.3 * (eps_x[:, -1] + eps_y[:, -1]) + math.sqrt(0.82) * d.noise_full)        # v = 1
        assert np.allclose(full.G, d.Q + 0.3 * nu, rtol=1e-10, atol=1e-10)
    # the halves of another call are the same scores: the errors are those of the replicate
    again = dgp.half_scores(d, V[:, [4, 1]], latent=True)
    assert np.allclose(again.X, s.X[:, [4, 1]], rtol=1e-12, atol=1e-12)
    assert np.allclose(again.Y, s.Y[:, [4, 1]], rtol=1e-12, atol=1e-12)
    # a donor counted twice in a half weighs twice: the same scores as the multiplicities say
    doubled = V[:, [0]] * 2
    assert np.allclose(dgp.half_scores(d, doubled, latent=True).X, s.X[:, [0]], rtol=1e-12, atol=1e-12)


def test_half_scores_refuse_bad_halves(inp, cells):
    p, d = _data(cells, inp, B_CELL)
    V = sp.halves_matrix(inp.split_half[:2])
    with pytest.raises(ValueError):
        dgp.half_scores(d, np.zeros((inp.D, 1)))                        # a half without a donor
    with pytest.raises(ValueError):
        dgp.half_scores(d, V[:-1])                                      # not one row per donor
    with pytest.raises(ValueError):
        dgp.half_scores(d, -V)
    with pytest.raises(ValueError):
        dgp.half_scores(d, V, np.zeros((d.n, 3)))                       # noise of another number of halves


# ----------------------------------------------------------------------------
# By simulation: shares, correlations, variances
# ----------------------------------------------------------------------------


def test_pair_moment_against_a_double_loop():
    g = _rng("pair moment")
    x, y, codes = g.standard_normal(30), g.standard_normal(30), g.integers(0, 5, 30)
    pairs = [(e, f) for e in range(30) for f in range(30) if e != f and codes[e] == codes[f]]
    assert pair_moment(x, y, codes) == pytest.approx(sum(x[e] * y[f] for e, f in pairs) / len(pairs))


def _population_moments(cells, inp, cell_id: str, R: int) -> dict:
    s, out = None, {k: [] for k in ("second", "tf", "tg", "corr", "cross_tf", "cross_tg", "diff_tf")}
    for r in range(R):
        p, d = _data(cells, inp, cell_id, r)
        s = inp.structures[p.J]
        out["second"].append(0.5 * (np.mean(d.T_x ** 2) + np.mean(d.T_y ** 2)))
        out["tf"].append(0.5 * (pair_moment(d.T_x, d.T_x, s.tf) + pair_moment(d.T_y, d.T_y, s.tf)))
        out["tg"].append(0.5 * (pair_moment(d.T_x, d.T_x, s.tg) + pair_moment(d.T_y, d.T_y, s.tg)))
        out["corr"].append(np.mean(d.T_x * d.T_y))
        out["cross_tf"].append(pair_moment(d.T_x, d.T_y, s.tf))
        out["cross_tg"].append(pair_moment(d.T_x, d.T_y, s.tg))
        out["diff_tf"].append(pair_moment(d.T_x - d.T_y, d.T_x - d.T_y, s.tf))
    return {k: float(np.mean(v)) for k, v in out.items()}


def test_population_values_have_unit_variance_and_the_shares(inp, cells):
    # two edges that share a TF have covariance s_T, two that share a target s_G; rho = 0, so X and Y are two
    # independent draws.  SD of one replicate (X and Y averaged): second moment 0.03, TF share 0.05, target 0.013
    m = _population_moments(cells, inp, A_NULL, 12)
    assert m["second"] == pytest.approx(1.0, abs=0.04)
    assert m["tf"] == pytest.approx(0.2, abs=0.06) and m["tg"] == pytest.approx(0.1, abs=0.02)
    assert m["corr"] == pytest.approx(0.0, abs=0.04) and m["cross_tf"] == pytest.approx(0.0, abs=0.05)
    # arm F: shares 0.4 and 0.2 (SD of one replicate 0.10 and 0.026; the second moment 0.05)
    f = _population_moments(cells, inp, F_NULL, 12)
    assert f["second"] == pytest.approx(1.0, abs=0.07)
    assert f["tf"] == pytest.approx(0.4, abs=0.12) and f["tg"] == pytest.approx(0.2, abs=0.04)
    assert f["tf"] > m["tf"] + 0.1 and f["tg"] > m["tg"] + 0.05


def test_population_correlation_across_the_properties(inp, cells):
    # arm A: every component is correlated rho = 0.5, so the cross moments are rho, rho s_T and rho s_G
    a = _population_moments(cells, inp, A_CELL, 12)
    assert a["corr"] == pytest.approx(0.5, abs=0.04)                    # SD of one replicate 0.03
    assert a["cross_tf"] == pytest.approx(0.1, abs=0.06) and a["cross_tg"] == pytest.approx(0.05, abs=0.02)
    # arm C at rho = 0.1: corr(T^X, T^Y) = rho, carried by the TF component alone (corr 0.5 of alpha): the cross
    # moment of two edges of a TF is rho itself, that of two edges of a target 0
    c = _population_moments(cells, inp, C_HALF, 12)
    assert c["corr"] == pytest.approx(0.1, abs=0.04)
    assert c["cross_tf"] == pytest.approx(0.1, abs=0.07) and c["cross_tg"] == pytest.approx(0.0, abs=0.015)
    assert c["diff_tf"] == pytest.approx(2 * 0.2 * (1 - 0.5), abs=0.08)
    # arm C at rho = 0.2: alpha^X = alpha^Y (corr 1), so T^X - T^Y has no TF component at all
    c = _population_moments(cells, inp, C_FULL, 12)
    assert c["corr"] == pytest.approx(0.2, abs=0.04) and c["cross_tf"] == pytest.approx(0.2, abs=0.08)
    assert c["cross_tg"] == pytest.approx(0.0, abs=0.015) and c["diff_tf"] == pytest.approx(0.0, abs=0.004)


def _error_moments(d, s) -> dict:
    """Moments of the unit-variance donor errors, averaged over the donors."""
    D = d.D
    return {
        "variance": float(np.mean(d.E_x ** 2)),
        "tf": float(np.mean([pair_moment(d.E_x[j], d.E_x[j], s.tf) for j in range(D)])),
        "tg": float(np.mean([pair_moment(d.E_x[j], d.E_x[j], s.tg) for j in range(D)])),
        "xy": float(np.mean(d.E_x * d.E_y)),
        "xy_tf": float(np.mean([pair_moment(d.E_x[j], d.E_y[j], s.tf) for j in range(D)])),
        "other_donor": float(np.mean(d.E_x * np.roll(d.E_x, 1, axis=0))),
        "other_donor_xy": float(np.mean(d.E_x * np.roll(d.E_y, 1, axis=0))),
    }


def test_donor_errors_have_the_shares_and_the_correlation_omega(inp, cells):
    # 20 donors give 20 independent error vectors per replicate: SD of the TF share of one replicate 0.014
    p, d = _data(cells, inp, A_CELL)
    m = _error_moments(d, inp.main)
    assert m["variance"] == pytest.approx(1.0, abs=0.02)
    assert m["tf"] == pytest.approx(0.2, abs=0.05) and m["tg"] == pytest.approx(0.1, abs=0.015)
    assert m["xy"] == pytest.approx(0.3, abs=0.02)                      # omega, for the same donor and edge
    assert m["xy_tf"] == pytest.approx(0.3 * 0.2, abs=0.03)             # ... and for the same donor and TF
    assert m["other_donor"] == pytest.approx(0.0, abs=0.02) and m["other_donor_xy"] == pytest.approx(0.0, abs=0.02)
    assert np.allclose(np.var(d.eta_x, axis=1) * d.w, 1.0, atol=0.2)    # var eta_ej = 1 / w_j
    # omega = 0: the errors of X and Y are independent
    _, d0 = _data(cells, inp, A_NULL)
    m0 = _error_moments(d0, inp.main)
    assert m0["xy"] == pytest.approx(0.0, abs=0.02) and m0["xy_tf"] == pytest.approx(0.0, abs=0.03)
    # arm F: the errors carry the arm's shares 0.4 and 0.2
    _, df = _data(cells, inp, F_NULL)
    mf = _error_moments(df, inp.main)
    assert mf["variance"] == pytest.approx(1.0, abs=0.03)
    assert mf["tf"] == pytest.approx(0.4, abs=0.08) and mf["tg"] == pytest.approx(0.2, abs=0.02)


def test_half_errors_have_variance_v_and_the_correlation_omega(inp, cells):
    p, d = _data(cells, inp, A_CELL)
    V = np.concatenate([sp.halves_matrix(inp.split_half[:20]), _bootstrap_halves(inp, "variance", 20)], axis=1)
    _, v = dgp.half_design(V, d.w)
    s = dgp.half_scores(d, V)
    eps_x, eps_y = (s.X - d.T_x[:, None]) / p.sigma_x, (s.Y - d.T_y[:, None]) / p.sigma_y
    ratio = np.mean(eps_x ** 2, axis=0) / v                 # SD of one half about 0.07 (few large donors)
    assert ratio[:40].mean() == pytest.approx(1.0, abs=0.06) and ratio[40:].mean() == pytest.approx(1.0, abs=0.06)
    assert np.abs(ratio - 1).max() < 0.4
    corr = np.mean(eps_x * eps_y, axis=0) / v
    assert corr.mean() == pytest.approx(0.3, abs=0.04)      # omega, also between the errors of a half
    assert v[:40].min() > 1.0 and (v[40:] > 1 / (V[:, 40:] > 0).T.dot(d.w)).all()     # copies raise the variance


# ----------------------------------------------------------------------------
# By simulation: reliability, the shared error of arm D, the prevalence of arm E
# ----------------------------------------------------------------------------


def _split_half(cells, inp, cell_id: str, R: int, nuisance: bool = True) -> tuple[float, float, dgp.Params]:
    """The z-averaged Pearson correlation of the two raw half-scores over the application splits, X and Y, mean
    over R replicates; ``nuisance`` False: on the scores without delta Q."""
    V = sp.halves_matrix(inp.split_half)
    rx, ry = [], []
    for r in range(R):
        p, d = _data(cells, inp, cell_id, r)
        s = dgp.half_scores(d, V, latent=True)
        X, Y = s.X, s.Y
        if not nuisance:
            X, Y = X - (p.delta * d.Q)[:, None], Y - (p.delta * d.Q)[:, None]
        rx.append(z_mean(column_corr(X[:, 0::2], X[:, 1::2])))
        ry.append(z_mean(column_corr(Y[:, 0::2], Y[:, 1::2])))
    return float(np.mean(rx)), float(np.mean(ry)), p


def test_split_half_reliability_at_the_calibrated_sigma(inp, cells):
    # arm A at the levels 0.25 and 0.80 (SD of one replicate 0.019 and 0.007)
    rx, ry, _ = _split_half(cells, inp, A_CELL, 6)
    assert rx == pytest.approx(0.25, abs=0.035) and ry == pytest.approx(0.80, abs=0.012)
    # arm F at 0.50 (SD 0.026: more node sharing)
    rx, ry, _ = _split_half(cells, inp, F_NULL, 6)
    assert rx == pytest.approx(0.50, abs=0.045) and ry == pytest.approx(0.50, abs=0.045)
    # arm B: rel is the reliability of the half-score without the nuisance (SD 0.016); with it the half-scores
    # share delta Q and correlate more
    rx, ry, _ = _split_half(cells, inp, B_CELL, 6, nuisance=False)
    assert rx == pytest.approx(0.50, abs=0.03) and ry == pytest.approx(0.50, abs=0.03)
    with_q, _, _ = _split_half(cells, inp, B_CELL, 6)
    assert with_q > rx + 0.01
    # arm G on its own structure
    rx, _, p = _split_half(cells, inp, G_CELL, 6)
    assert p.J == 12 and rx == pytest.approx(0.25, abs=0.04)


def test_arm_d_shared_error_raises_the_split_half_correlation_of_y(inp, cells):
    rx, ry, p = _split_half(cells, inp, D_CELL, 6)
    W, s2 = inp.split_W, p.sigma_y ** 2
    # cov(Y^(1), Y^(2)) = V + 2 psi sigma^2; var Y^(h) = V + sigma^2 (2 psi + (1 - psi) / W_h)
    expected = z_mean((1 + 0.6 * s2) / np.sqrt((1 + s2 * (0.6 + 0.7 / W[:, 0])) * (1 + s2 * (0.6 + 0.7 / W[:, 1]))))
    assert rx == pytest.approx(0.50, abs=0.03)                          # X is as in arm A
    assert ry == pytest.approx(expected, abs=0.025) and ry > 0.50 + 0.08
    # the shared part is the same in every half and in the full data
    _, d = _data(cells, inp, D_CELL)
    V = _halves(inp)
    s = dgp.half_scores(d, V)
    shared = s.Y - d.T_y[:, None] - p.sigma_y * math.sqrt(0.7) * _epsilon(d.eta_y, V, d.w)
    assert np.allclose(shared, (p.sigma_y * math.sqrt(0.6) * d.xi)[:, None], rtol=1e-9, atol=1e-9)
    assert np.mean(d.xi ** 2) == pytest.approx(1.0, abs=0.15)


def test_arm_e_prevalence_in_halves_with_and_without_copies(inp, cells):
    V_plain, V_copies = sp.halves_matrix(inp.split_half), _bootstrap_halves(inp, "prevalence", 50)
    plain, copies, full = [], [], []
    for r in range(6):
        p, d = _data(cells, inp, E_CELL, r)
        plain.append((dgp.half_scores(d, V_plain).Y > 0).mean())
        copies.append((dgp.half_scores(d, V_copies).Y > 0).mean())
        full.append((dgp.full_scores(d).Y > 0).mean())
    # pi = 0.10; SD of one replicate 0.011 (100 halves share the population values of the replicate)
    assert np.mean(plain) == pytest.approx(0.10, abs=0.018) and np.mean(copies) == pytest.approx(0.10, abs=0.018)
    assert np.mean(full) == pytest.approx(0.10, abs=0.03)
    # the threshold of a half follows its own error variance v_h: the latent half-score, divided by
    # sqrt(V + sigma^2 v_h), has unit second moment in the halves with copies as in those without
    _, v = dgp.half_design(V_copies, d.w)
    lat = dgp.half_scores(d, V_copies, latent=True).Y
    assert np.mean(lat ** 2 / (1.0 + p.sigma_y ** 2 * v)) == pytest.approx(1.0, abs=0.08)
    assert v.max() > 2 * v.min()                                        # and v_h differs much between halves
    # the latent score is not thresholded, and the observed one is its part above c_h
    lat = dgp.half_scores(d, V_plain[:, :4], latent=True).Y
    obs = dgp.half_scores(d, V_plain[:, :4]).Y
    c = dgp.thresholds(p, dgp.half_design(V_plain[:, :4], d.w)[1])
    assert np.allclose(obs, np.maximum(lat - c, 0.0)) and ((lat > c) == (obs > 0)).all()


# ----------------------------------------------------------------------------
# The covariate of arm B and its noise
# ----------------------------------------------------------------------------


def test_covariate_noise_order():
    seeds = (3, 4, 5)
    noise = dgp.covariate_noise([np.random.default_rng(k) for k in seeds], 7, 4)
    assert noise.shape == (7, 12)
    for k, seed in enumerate(seeds):
        want = np.random.default_rng(seed).standard_normal((4, 7))      # one generator: its halves in order
        assert np.array_equal(noise[:, 4 * k:4 * k + 4], want.T)
    # a split: the donor order first, then half 1 and half 2, as the splits of a replicate draw them
    gens = [np.random.default_rng(k) for k in seeds]
    orders = [sp.draw_order(g, 20) for g in gens]
    noise = dgp.covariate_noise(gens, 7, 2)
    for k, seed in enumerate(seeds):
        g = np.random.default_rng(seed)
        assert np.array_equal(orders[k], g.permutation(20))
        assert np.array_equal(noise[:, 2 * k], g.standard_normal(7))
        assert np.array_equal(noise[:, 2 * k + 1], g.standard_normal(7))
    assert dgp.covariate_noise([], 7, 2).shape == (7, 0)


def test_arm_b_covariate_by_simulation(inp, cells):
    p, d = _data(cells, inp, B_CELL)
    V = sp.halves_matrix(inp.split_half[:10])
    noise = dgp.covariate_noise([_rng("nu", r) for r in range(10)], d.n, 2)
    s = dgp.half_scores(d, V, noise)
    C, v = dgp.half_design(V, d.w)
    nu = (s.G - d.Q[:, None]) / 0.3
    e_x = (d.E_x.T @ C) / np.sqrt(v)
    assert np.mean(nu ** 2) == pytest.approx(1.0, abs=0.03)             # unit variance: 0.09 + 0.09 + 0.82
    assert np.mean(e_x ** 2) == pytest.approx(1.0, abs=0.05)            # the standardised half error
    assert np.mean(nu * e_x) == pytest.approx(0.3, abs=0.03) and np.mean(nu * noise) == pytest.approx(
        math.sqrt(0.82), abs=0.02)
    # the error scale follows the covariate: edges with a low Z have noisier half-scores
    err = (s.X - d.T_x[:, None] - 0.3 * d.Q[:, None]) / p.sigma_x
    low, high = inp.main.Z < np.quantile(inp.main.Z, 0.25), inp.main.Z > np.quantile(inp.main.Z, 0.75)
    assert np.mean(err[low] ** 2) > 2 * np.mean(err[high] ** 2)
    assert np.mean(err ** 2 / d.g[:, None] ** 2 / v) == pytest.approx(1.0, abs=0.05)


# ----------------------------------------------------------------------------
# Speed
# ----------------------------------------------------------------------------


def test_draw_and_half_scores_are_fast(inp, cells):
    p = dgp.prepare(cells[A_NULL], inp)
    V = np.concatenate([sp.halves_matrix(inp.split_half), _bootstrap_halves(inp, "speed", 150)], axis=1)
    assert V.shape == (20, 400)
    best = 1e9
    for r in range(3):
        t = time.perf_counter()
        d = dgp.draw(p, inp.main, _rng("speed", r))
        s = dgp.half_scores(d, V)
        best = min(best, time.perf_counter() - t)
    assert s.X.shape == (5000, 400)
    assert best < 0.25                              # about 0.01 s on the reference machine
