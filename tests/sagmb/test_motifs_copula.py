"""Tests of the latent correlation and the factor fit of the copula k-factor null (``sagmb.motifs.copula``; keys
``motifs.n4`` (1) to (4), ``motifs.closure_test`` (R^U), ``motifs.jackknife`` (the fold fit)).

* normal scores against midranks counted in a double loop; R_W against ``numpy.corrcoef``; the unit test that
  ``motifs.n4`` (2) prescribes (200 independent zero-inflated columns, n = 20,000);
* the bridge: h(rho; 0, 0) = rho, symmetry, monotonicity; against a tensor Gauss-Legendre rule and
  ``scipy.integrate.dblquad`` on the bivariate density (written here, without the conditional form of the module)
  and against a Monte Carlo estimate;
* the inversion: round trips on and between grid values, the clips, the compiled loop against ``numpy.interp``, the
  Hermite rule at small rho, the recovery of a known latent correlation from zero-inflated copula data;
* principal-axis factoring against a dense implementation written here (loops for the start Psi): an exact factor
  model, a Heywood case, non-positive eigenvalues, a fit that stops at 30 iterations, k = 0, repeated calls;
* the Lanczos solver of the fit and of k_hat against the dense solver on a latent correlation far from positive
  semi-definite (a block of sparse genes with most of its pairs at the -0.99 clip);
* the Procrustes rotation against ``scipy.linalg.orthogonal_procrustes``; the residual correlation against a loop.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_motifs_copula.py``
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate
from scipy.linalg import orthogonal_procrustes
from scipy.special import ndtri

from sagmb.common import rng
from sagmb.motifs import copula as C
from sagmb.motifs import k_choice as K


def g_of(z: np.ndarray, pi: float) -> np.ndarray:
    """g(z) of the key: z above q = Phi^-1(pi), Phi^-1(pi / 2) at or below it."""
    z = np.asarray(z, dtype=float)
    return z if pi == 0 else np.where(z > ndtri(pi), z, ndtri(pi / 2.0))


def zero_inflate(Z: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Zero where the latent value is at or below its pi quantile, an increasing positive function of it above."""
    return np.where(Z > ndtri(np.asarray(pi)), np.exp(0.5 * Z), 0.0).astype(np.float32)


# ----------------------------------------------------------------------------
# Steps (1) and (2)
# ----------------------------------------------------------------------------


def test_zero_fractions_and_normal_scores_small():
    X = np.array([[0.0, 2.0, 0.0], [0.0, 2.0, 0.0], [1.5, 0.0, 0.0], [0.0, 3.0, 0.0], [2.5, 0.0, 0.0],
                  [1.5, 1.0, 0.0], [0.0, 0.0, 0.0]])
    n, p = X.shape
    np.testing.assert_array_equal(C.zero_fractions(X), [4 / 7, 3 / 7, 1.0])
    W = C.normal_scores(X)
    assert W.dtype == np.float32 and W.shape == (n, p)
    for j in range(p):
        for i in range(n):
            below = sum(X[m, j] < X[i, j] for m in range(n))
            equal = sum(X[m, j] == X[i, j] for m in range(n))
            rank = below + (equal + 1) / 2.0
            assert W[i, j] == pytest.approx(ndtri(rank / (n + 1)), abs=1e-6)
    assert W[0, 0] == pytest.approx(ndtri((4 + 1) / 2 / (n + 1)), abs=1e-6)        # zeros: midrank (n0 + 1) / 2
    assert np.all(W[:, 2] == 0)                                                    # all zero: every score Phi^-1(1/2)
    np.testing.assert_array_equal(C.constant_columns(W), [False, False, True])


def test_normal_corr_against_numpy():
    gen = rng("test.motifs_copula.corr")
    W = gen.standard_normal((300, 7)) + 0.6 * gen.standard_normal((300, 1)) + 3.0
    W[:, 4] = 1.25                                                                 # a column without variance
    R = C.normal_corr(W.astype(np.float32))
    assert R.dtype == np.float32 and np.array_equal(R, R.T) and np.all(np.diag(R) == 1)
    keep = [0, 1, 2, 3, 5, 6]
    np.testing.assert_allclose(R[np.ix_(keep, keep)], np.corrcoef(W[:, keep].T), atol=3e-6)
    assert np.all(R[4, keep] == 0) and np.all(R[keep, 4] == 0)
    np.testing.assert_allclose(C.normal_corr(W), R, atol=3e-6)                     # float64 input, same matrix


def test_independent_zero_inflated_columns_have_no_mean_correlation():
    """The unit test of ``motifs.n4`` (2): 200 independent zero-inflated columns, pi in {0.5, 0.84, 0.95},
    n = 20,000: the mean signed off-diagonal entry of R_W is below 1e-3 in absolute value."""
    gen = rng("test.motifs_copula.independent")
    n, p = 20_000, 200
    pi = np.tile([0.5, 0.84, 0.95], p)[:p]
    X = np.where(gen.random((n, p)) < pi, 0.0, gen.lognormal(size=(n, p))).astype(np.float32)
    R = C.normal_corr(C.normal_scores(X))
    off = ~np.eye(p, dtype=bool)
    assert abs(float(R[off].mean(dtype=np.float64))) < 1e-3
    for a in (0.5, 0.84, 0.95):                                                    # also within and across the levels
        for b in (0.5, 0.84, 0.95):
            block = np.outer(pi == a, pi == b) & off
            assert abs(float(R[block].mean(dtype=np.float64))) < 1e-3
    assert np.allclose(C.zero_fractions(X), pi, atol=0.02)


# ----------------------------------------------------------------------------
# The bridge
# ----------------------------------------------------------------------------


def _pieces(pi: float, nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [-9, 9], split at the threshold of g."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    edges = [-9.0, 9.0] if pi == 0 else [-9.0, float(ndtri(pi)), 9.0]
    zs = [0.5 * (a + b) + 0.5 * (b - a) * x for a, b in zip(edges[:-1], edges[1:])]
    ws = [0.5 * (b - a) * w for a, b in zip(edges[:-1], edges[1:])]
    return np.concatenate(zs), np.concatenate(ws)


def h_tensor(rho: float, pi_i: float, pi_j: float, nodes: int = 400) -> float:
    """Corr(g_i(Z_i), g_j(Z_j)) by a tensor rule on the bivariate normal density."""
    zi, wi = _pieces(pi_i, nodes)
    zj, wj = _pieces(pi_j, nodes)
    quad = zi[:, None] ** 2 - 2 * rho * zi[:, None] * zj[None, :] + zj[None, :] ** 2
    dens = np.exp(-quad / (2 * (1 - rho ** 2))) / (2 * math.pi * math.sqrt(1 - rho ** 2))
    gi, gj = g_of(zi, pi_i), g_of(zj, pi_j)
    di, dj = np.exp(-zi ** 2 / 2) / math.sqrt(2 * math.pi), np.exp(-zj ** 2 / 2) / math.sqrt(2 * math.pi)
    mi, mj = wi @ (gi * di), wj @ (gj * dj)
    vi, vj = wi @ (gi ** 2 * di) - mi ** 2, wj @ (gj ** 2 * dj) - mj ** 2
    return float(((wi * gi) @ dens @ (wj * gj) - mi * mj) / math.sqrt(vi * vj))


def test_grid_of_the_key():
    assert C.PI_GRID.tolist() == [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.875, 0.9, 0.925, 0.95,
                                  0.96, 0.97, 0.98, 0.99, 0.995]
    assert C.RHO_GRID.shape == (81,) and C.RHO_GRID[0] == -0.99 and C.RHO_GRID[-1] == 0.99 and C.RHO_GRID[40] == 0
    np.testing.assert_allclose(np.diff(np.arctanh(C.RHO_GRID)), math.atanh(0.99) / 40, rtol=1e-9)
    np.testing.assert_array_equal(C.RHO_GRID, -C.RHO_GRID[::-1])
    assert (C.RHO_CLIP, C.PSI_FLOOR, C.PI_CLIP, C.MAX_ITER, C.TOL) == (0.99, 0.005, 0.995, 30, 1e-5)


def test_bridge_table_identity_symmetry_monotonicity():
    T = C.bridge_table()
    assert T.shape == (20, 20, 81) and T is C.bridge_table() and not T.flags.writeable
    np.testing.assert_allclose(T[0, 0], C.RHO_GRID, atol=1e-12)                    # h(rho; 0, 0) = rho
    np.testing.assert_array_equal(T, T.transpose(1, 0, 2))                         # symmetric in (pi_i, pi_j)
    assert np.all(T[:, :, 40] == 0) and np.all(np.abs(T) <= 1)
    steps = np.diff(T, axis=2)
    assert np.all(steps >= 0) and np.all(steps[:, :, 40:] > 0)                     # monotone in rho, strictly above 0
    assert np.all(steps[:7, :7] > 0)                                               # and everywhere for pi <= 0.6
    np.testing.assert_allclose(C.bridge_h(0.37, 0.0, 0.0), 0.37, atol=1e-12)
    np.testing.assert_allclose(C.bridge_h(-0.4, 0.3, 0.9), C.bridge_h(-0.4, 0.9, 0.3), atol=1e-13)
    with pytest.raises(ValueError):
        C.bridge_h(1.0, 0.2, 0.2)
    with pytest.raises(ValueError):
        C.bridge_h(0.5, 1.0, 0.2)


@pytest.mark.parametrize("a, b, m", [(5, 9, 60), (12, 3, 25), (0, 14, 70), (16, 16, 50), (19, 7, 45), (18, 2, 10),
                                     (19, 19, 78)])
def test_bridge_table_against_tensor_rule(a, b, m):
    assert C.bridge_table()[a, b, m] == pytest.approx(h_tensor(C.RHO_GRID[m], C.PI_GRID[a], C.PI_GRID[b]), abs=1e-9)


def test_bridge_against_dblquad():
    rho, pi_i, pi_j = 0.45, 0.35, 0.82
    qi, qj, ci, cj = float(ndtri(pi_i)), float(ndtri(pi_j)), float(ndtri(pi_i / 2)), float(ndtri(pi_j / 2))
    norm = 2 * math.pi * math.sqrt(1 - rho ** 2)

    def integrand(y, x):
        quad = (x * x - 2 * rho * x * y + y * y) / (2 * (1 - rho ** 2))
        return (x if x > qi else ci) * (y if y > qj else cj) * math.exp(-quad) / norm

    cross = sum(integrate.dblquad(integrand, xa, xb, ya, yb, epsabs=1e-10, epsrel=1e-10)[0]
                for xa, xb in ((-9, qi), (qi, 9)) for ya, yb in ((-9, qj), (qj, 9)))
    moments = []
    for pi in (pi_i, pi_j):
        z, w = _pieces(pi, 200)
        w = w * np.exp(-z ** 2 / 2) / math.sqrt(2 * math.pi)
        gz = g_of(z, pi)
        moments.append((w @ gz, w @ gz ** 2 - (w @ gz) ** 2, w @ (gz * z)))
    (mi, vi, _), (mj, vj, zj) = moments
    assert float(C.bridge_h(rho, pi_i, pi_j)) == pytest.approx((cross - mi * mj) / math.sqrt(vi * vj), abs=1e-8)
    a = C._margins(np.array([pi_j, 0.0]))[4]                                       # a_j = Corr(g_j(Z), Z)
    assert a[0] == pytest.approx(zj / math.sqrt(vj), abs=1e-10) and a[1] == pytest.approx(1.0, abs=1e-12)


def test_bridge_against_monte_carlo():
    gen = rng("test.motifs_copula.mc")
    n = 2_000_000
    z1, e = gen.standard_normal(n), gen.standard_normal(n)
    for rho, pi_i, pi_j in ((0.37, 0.55, 0.83), (-0.62, 0.15, 0.42), (0.81, 0.93, 0.97), (0.2, 0.0, 0.66),
                            (-0.3, 0.91, 0.05)):
        z2 = rho * z1 + math.sqrt(1 - rho ** 2) * e
        mc = np.corrcoef(g_of(z1, pi_i), g_of(z2, pi_j))[0, 1]
        assert float(C.bridge_h(rho, pi_i, pi_j)) == pytest.approx(mc, abs=4e-3)   # about 4 Monte Carlo SE


def invert_reference(RW: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Plain numpy: the bilinear curve of each pair and ``numpy.interp`` of R_W on it."""
    T = C.bridge_table()
    pc = np.minimum(np.asarray(pi, dtype=float), 0.995)
    p = pc.size
    out = np.eye(p)
    for i in range(p):
        for j in range(i + 1, p):
            curve = np.zeros(81)
            for a, wa in _neighbours(pc[i]):
                for b, wb in _neighbours(pc[j]):
                    curve += wa * wb * T[a, b]
            out[i, j] = out[j, i] = np.interp(float(RW[i, j]), curve, C.RHO_GRID)
    return out


def _neighbours(value: float) -> list[tuple[int, float]]:
    grid = C.PI_GRID
    a = min(int(np.searchsorted(grid, value, side="right")) - 1, grid.size - 2)
    w = (value - grid[a]) / (grid[a + 1] - grid[a])
    return [(a, 1.0 - w), (a + 1, w)]


def test_invert_equals_numpy_reference():
    gen = rng("test.motifs_copula.invert_reference")
    p = 45
    pi = gen.uniform(0, 1, p)
    pi[:8] = [0.0, 0.5, 0.995, 0.997, 1.0, 0.1, 0.99, 0.05]
    RW = gen.uniform(-1, 1, (p, p))
    RW = np.triu(RW, 1) + np.triu(RW, 1).T + np.eye(p)
    RW[5, 7] = RW[7, 5] = 0.0
    out = C.bridge_invert(RW.astype(np.float32), pi)
    assert out.dtype == np.float32 and np.array_equal(out, out.T) and np.all(np.diag(out) == 1)
    upper = out[np.triu_indices(p, 1)]
    assert np.all(np.abs(upper) <= np.float32(0.99)) and out[5, 7] == 0
    np.testing.assert_allclose(out, invert_reference(RW.astype(np.float32), pi), atol=2e-6)
    assert np.any(upper == np.float32(0.99)) and np.any(upper == np.float32(-0.99))


def test_invert_round_trip_on_grid_values():
    gen = rng("test.motifs_copula.round_trip_grid")
    T = C.bridge_table()
    for genes, low in ((np.arange(20), 40), (np.arange(7), 0)):                    # every pi for rho >= 0; pi <= 0.6
        p = genes.size
        m = gen.integers(low, 81, (p, p))
        m = np.triu(m, 1) + np.triu(m, 1).T
        RW = T[genes[:, None], genes[None, :], m].astype(np.float32)
        out = C.bridge_invert(RW, C.PI_GRID[genes])
        off = ~np.eye(p, dtype=bool)
        np.testing.assert_allclose(out[off], C.RHO_GRID[m][off], atol=1e-4)


def test_invert_round_trip_between_grid_values():
    """Between grid values the inverse differs from the exact bridge by the interpolation error of the grid."""
    gen = rng("test.motifs_copula.round_trip_between")
    p = 120
    off = np.triu(np.ones((p, p), dtype=bool), 1)
    for pi_max, rho_min in ((0.9, -0.1), (0.5, -0.95)):
        pi = gen.uniform(0, pi_max, p)
        rho = gen.uniform(rho_min, 0.95, (p, p))
        rho = np.triu(rho, 1) + np.triu(rho, 1).T
        RW = C.bridge_h(rho, pi[:, None], pi[None, :]).astype(np.float32)
        assert np.max(np.abs(C.bridge_invert(RW, pi) - rho)[off]) < 0.01


def test_invert_clips_and_counts():
    pi = np.array([0.2, 0.996, 0.995, 1.0, 0.6])
    RW = np.full((5, 5), 0.3, dtype=np.float32)
    RW[0, 4] = RW[4, 0] = 0.999
    RW[0, 1] = RW[1, 0] = -0.9
    out = C.bridge_invert(RW, pi)
    assert out[0, 4] == np.float32(0.99) and out[0, 1] == np.float32(-0.99)        # beyond the curve: the clip
    np.testing.assert_array_equal(out, C.bridge_invert(RW, np.minimum(pi, 0.995)))  # pi above 0.995 acts as 0.995
    assert C.n_pi_clipped(pi) == 2
    lat = C.latent_from_corr(RW, pi, 400, n_constant=1)
    assert (lat.n, lat.n_pi_clipped, lat.n_constant) == (400, 2, 1) and np.array_equal(lat.rho, out)
    assert np.array_equal(lat.pi, pi)                                              # the clip is in the bridge only
    with pytest.raises(ValueError):
        C.bridge_invert(RW, pi[:4])
    with pytest.raises(ValueError):
        C.bridge_invert(RW, np.array([0.2, 0.3, 0.4, 0.5, 1.2]))


def test_hermite_rule_agrees_at_small_rho():
    gen = rng("test.motifs_copula.hermite")
    p = 80
    pi = gen.uniform(0, 0.9, p)
    off = np.triu(np.ones((p, p), dtype=bool), 1)
    rho = gen.uniform(-0.02, 0.02, (p, p))
    rho = np.triu(rho, 1) + np.triu(rho, 1).T
    RW = C.bridge_h(rho, pi[:, None], pi[None, :]).astype(np.float32)
    hermite, bridge = C.hermite_rule(RW, pi), C.bridge_invert(RW, pi)
    assert hermite.dtype == np.float32 and np.all(np.diag(hermite) == 1)
    assert np.max(np.abs(hermite - rho)[off]) < 1e-3                               # first order: exact as rho -> 0
    assert np.max(np.abs(hermite - bridge)[off]) < 3e-3
    a = C._margins(pi)[4]
    np.testing.assert_allclose(hermite[off], (RW / np.outer(a, a))[off], atol=1e-6)
    big = C.hermite_rule(np.full((2, 2), 0.9, dtype=np.float32), np.array([0.9, 0.999]))
    assert big[0, 1] == np.float32(0.99)                                           # the clips of the bridge


def test_latent_recovers_a_known_copula_correlation():
    gen = rng("test.motifs_copula.latent")
    n = 100_000
    pi = np.array([0.0, 0.2, 0.5, 0.7, 0.85, 0.9, 0.3, 0.6])
    p = pi.size
    lam = np.array([[0.8, 0.0], [0.6, 0.3], [0.0, 0.7], [-0.5, 0.5], [0.7, 0.4], [0.3, -0.6], [0.0, 0.0],
                    [0.5, 0.5]])
    truth = lam @ lam.T
    np.fill_diagonal(truth, 1.0)
    Z = gen.standard_normal((n, 2)) @ lam.T + gen.standard_normal((n, p)) * np.sqrt(1 - (lam ** 2).sum(axis=1))
    X = zero_inflate(Z, pi)
    X[:, 0] = Z[:, 0]                                                              # pi = 0: any continuous values
    lat = C.latent(X)
    assert lat.rho.dtype == np.float32 and lat.rho.shape == (p, p) and np.array_equal(lat.rho, lat.rho.T)
    assert np.all(np.diag(lat.rho) == 1) and lat.n == n and lat.n_pi_clipped == 0 and lat.n_constant == 0
    np.testing.assert_array_equal(lat.pi, C.zero_fractions(X))
    np.testing.assert_allclose(lat.pi, pi, atol=0.01)
    assert np.max(np.abs(lat.rho - truth)) < 0.025                                 # Monte Carlo error at n = 100,000
    raw = C.normal_corr(C.normal_scores(X))                                        # R_W itself is attenuated
    assert np.max(np.abs(raw - truth)) > 0.1
    again = C.latent_from_corr(raw, C.zero_fractions(X), n)
    assert np.array_equal(again.rho, lat.rho) and np.array_equal(C.latent(X).rho, lat.rho)


def test_latent_counts_constant_and_sparse_genes():
    gen = rng("test.motifs_copula.constant")
    X = zero_inflate(gen.standard_normal((400, 5)), np.array([0.3, 0.5, 0.0, 0.0, 0.8]))
    X[:, 2] = 0.0                                                                  # never expressed: pi = 1
    X[:, 3] = 0.0
    X[7, 3] = 2.0                                                                  # one cell: pi = 0.9975
    lat = C.latent(X)
    assert lat.n_constant == 1 and lat.n_pi_clipped == 2 and lat.pi[2] == 1.0 and lat.pi[3] == 399 / 400
    assert np.all(lat.rho[2, [0, 1, 3, 4]] == 0) and np.all(np.diag(lat.rho) == 1)
    assert np.all(np.isfinite(lat.rho))


# ----------------------------------------------------------------------------
# Principal-axis factoring
# ----------------------------------------------------------------------------


def paf_reference(rho: np.ndarray, k: int, psi0: np.ndarray | None = None):
    """The iteration of ``motifs.n4`` (4) with the dense eigen-solver and loops."""
    rho = np.asarray(rho, dtype=float)
    p = rho.shape[0]
    if psi0 is None:
        psi = np.array([min(max(1 - max(abs(rho[j, m]) for m in range(p) if m != j), 0.005), 1.0) for j in range(p)])
    else:
        psi = np.array(psi0, dtype=float)
    for it in range(1, 31):
        A = rho.copy()
        A[np.diag_indices(p)] = 1 - psi
        mu, V = np.linalg.eigh(A)
        mu, V = mu[::-1][:k], V[:, ::-1][:, :k]
        lam = V * np.sqrt(np.maximum(mu, 0))
        new = np.clip(1 - (lam ** 2).sum(axis=1), 0.005, 1)
        change, psi = np.abs(new - psi).max(), new
        if change < 1e-5:
            break
    return lam, psi, it, bool(change < 1e-5), int((psi <= 0.005).sum()), int((mu <= 0).sum())


def assert_matches_reference(rho: np.ndarray, k: int, psi0: np.ndarray | None = None) -> C.Factors:
    fit = C.factor(rho, k, psi0)
    lam, psi, it, converged, n_heywood, n_nonpositive = paf_reference(rho, k, psi0)
    assert fit.lam.shape == (rho.shape[0], k) and fit.k == k
    np.testing.assert_allclose(fit.lam @ fit.lam.T, lam @ lam.T, atol=1e-8)
    np.testing.assert_allclose(fit.psi, psi, atol=1e-8)
    assert (fit.iterations, fit.converged, fit.n_heywood, fit.n_nonpositive) == (it, converged, n_heywood,
                                                                                 n_nonpositive)
    np.testing.assert_allclose(fit.psi, np.clip(1 - (fit.lam ** 2).sum(axis=1), 0.005, 1), atol=1e-12)
    return fit


def exact_model(label: str, p: int = 60, k: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gen = rng(label)
    lam = gen.uniform(0.2, 0.55, (p, k)) * gen.choice([-1.0, 1.0], (p, k))
    rho = lam @ lam.T
    np.fill_diagonal(rho, 1.0)
    return rho, lam, 1 - (lam ** 2).sum(axis=1)


def test_factor_recovers_an_exact_factor_model():
    rho, lam, psi = exact_model("test.motifs_copula.exact")
    at_truth = C.factor(rho, 3, psi0=psi)                                          # the truth is a fixed point
    assert at_truth.iterations == 1 and at_truth.converged
    np.testing.assert_allclose(at_truth.lam @ at_truth.lam.T, lam @ lam.T, atol=1e-10)
    np.testing.assert_allclose(at_truth.psi, psi, atol=1e-10)
    fit = assert_matches_reference(rho, 3)                                         # and the default start reaches it
    assert fit.converged and 1 < fit.iterations < 30 and fit.n_heywood == 0 and fit.n_nonpositive == 0
    np.testing.assert_allclose(fit.lam @ fit.lam.T, lam @ lam.T, atol=2e-5)
    np.testing.assert_allclose(fit.psi, psi, atol=2e-5)
    np.testing.assert_allclose(C.procrustes(fit.lam, lam), lam, atol=2e-5)         # loadings up to a rotation
    restart = C.factor(rho, 3, psi0=fit.psi)                                       # a fit started at its own Psi
    assert restart.iterations == 1 and np.max(np.abs(restart.psi - fit.psi)) < 1e-5


def test_factor_on_a_sample_correlation_matrix_and_repeated_calls():
    gen = rng("test.motifs_copula.sample")
    Z = gen.standard_normal((200, 40)) + gen.standard_normal((200, 4)) @ gen.uniform(-0.8, 0.8, (4, 40))
    R = np.corrcoef(Z.T).astype(np.float32)
    before = R.copy()
    fit = assert_matches_reference(R, 4)
    again = C.factor(R, 4)
    assert np.array_equal(R, before)
    assert np.array_equal(fit.lam, again.lam) and np.array_equal(fit.psi, again.psi)
    assert fit.iterations == again.iterations
    top = np.abs(fit.lam).argmax(axis=0)                                           # the sign rule
    assert np.all(fit.lam[top, np.arange(4)] > 0)
    assert np.all(np.diff((fit.lam ** 2).sum(axis=0)) <= 0)                        # factors by decreasing eigenvalue
    assert_matches_reference(R, 4, psi0=np.full(40, 0.5))
    np.testing.assert_array_equal(C.start_psi(np.eye(4)), np.ones(4))
    assert_matches_reference(R, 39)                                                # the dense branch of the solver
    with pytest.raises(ValueError):
        C.factor(R, 4, psi0=np.ones(39))
    with pytest.raises(ValueError):
        C.factor(R, 41)


def test_factor_clips_psi_in_a_heywood_case():
    gen = rng("test.motifs_copula.heywood")
    lam = gen.uniform(0.2, 0.5, (40, 2))
    lam[0] = (0.98, 0.30)                                                          # communality 1.05
    rho = lam @ lam.T
    np.fill_diagonal(rho, 1.0)
    assert np.max(np.abs(rho - np.eye(40))) < 0.99
    fit = assert_matches_reference(rho, 2)
    assert fit.psi[0] == 0.005 and fit.n_heywood == 1 and np.all(fit.psi[1:] > 0.005)
    assert (fit.lam[0] ** 2).sum() > 0.995                                         # the clip, not the loadings
    r = C.resid_corr(rho, fit.lam, fit.psi)                                        # R^U: clipped Psi on its diagonal
    expected = (rho[0, 1] - fit.lam[0] @ fit.lam[1]) / math.sqrt(0.005 * fit.psi[1])
    assert r[0, 1] == pytest.approx(expected, rel=1e-4, abs=1e-5)


def test_factor_counts_non_positive_eigenvalues_and_stops_at_30():
    gen = rng("test.motifs_copula.rank")
    deficient = np.corrcoef(gen.standard_normal((15, 30)).T)                       # rank 14
    fit = assert_matches_reference(deficient, 20)
    assert fit.n_nonpositive >= 1 and fit.n_heywood >= 1
    assert int((np.abs(fit.lam).max(axis=0) == 0).sum()) == fit.n_nonpositive      # such factors have no loadings
    noisy = np.corrcoef(gen.standard_normal((50, 40)).T)
    slow = assert_matches_reference(noisy, 10)
    assert slow.iterations == 30 and not slow.converged


def test_factor_and_k_hat_on_an_indefinite_latent_correlation():
    """A latent correlation far from positive semi-definite, as zero-inflated data give it: four factors on 240
    genes and a block of 120 sparse genes with 60% of its pairs at the -0.99 clip and noise elsewhere.  The fit
    (``eigsh``) against the same iteration with ``numpy.linalg.eigh``, at the true k and above it; k_hat and its 51
    eigenvalues against the dense solver."""
    gen = rng("test.motifs_copula.indefinite")
    p_dense, p_sparse, k_true = 240, 120, 4
    p = p_dense + p_sparse
    lam = np.zeros((p, k_true))
    lam[np.arange(p_dense), np.arange(p_dense) % k_true] = gen.uniform(0.4, 0.7, p_dense)
    rho = lam @ lam.T + 0.03 * gen.standard_normal((p, p))
    at_clip = gen.random((p_sparse, p_sparse)) < 0.6
    rho[p_dense:, p_dense:] = np.where(at_clip, -0.99, 0.15 * gen.standard_normal((p_sparse, p_sparse)))
    rho = np.triu(rho, 1)
    rho = np.clip(rho + rho.T, -0.99, 0.99)
    np.fill_diagonal(rho, 1.0)
    rho = rho.astype(np.float32)
    dense = np.linalg.eigh(rho.astype(np.float64))[0][::-1]
    assert dense[-1] < -50 and 15 < dense[0] < 25 and np.count_nonzero(dense < 0) > 50
    assert np.mean(rho[np.triu_indices(p, 1)] == np.float32(-0.99)) > 0.05
    for k in (4, 12, 25):                                                          # same iterations, Psi and counts
        fit = assert_matches_reference(rho, k)
        assert np.all(np.isfinite(fit.lam)) and (fit.n_heywood > 0) == (k > k_true)
    k_hat, mu = K.eigen_ratio(rho)
    np.testing.assert_allclose(mu, dense[:51], atol=1e-9)
    assert k_hat == 1 + int(np.argmax([dense[k - 1] / dense[k] for k in range(1, 51)])) == k_true


def test_factor_k0():
    rho, _, _ = exact_model("test.motifs_copula.k0", p=12)
    fit = C.factor(rho, 0)
    assert fit.lam.shape == (12, 0) and np.array_equal(fit.psi, np.ones(12))
    assert (fit.k, fit.iterations, fit.converged, fit.n_heywood, fit.n_nonpositive) == (0, 0, True, 0, 0)
    assert np.array_equal(C.procrustes(fit.lam, fit.lam), fit.lam)
    off = ~np.eye(12, dtype=bool)
    np.testing.assert_allclose(C.resid_corr(rho, fit.lam, fit.psi)[off], rho[off], atol=1e-6)


# ----------------------------------------------------------------------------
# Procrustes rotation, residual correlation
# ----------------------------------------------------------------------------


def test_procrustes_recovers_a_rotation():
    gen = rng("test.motifs_copula.procrustes")
    lam = gen.standard_normal((50, 4))
    Q, _ = np.linalg.qr(gen.standard_normal((4, 4)))
    Q[:, 0] *= -1                                                                  # rotations and reflections alike
    target = lam @ Q
    np.testing.assert_allclose(C.procrustes(lam, target), target, atol=1e-10)
    np.testing.assert_allclose(C.procrustes(lam, lam), lam, atol=1e-10)
    noisy = target + 0.3 * gen.standard_normal(target.shape)
    rotated = C.procrustes(lam, noisy)
    R, _ = orthogonal_procrustes(lam, noisy)
    np.testing.assert_allclose(rotated, lam @ R, atol=1e-9)
    np.testing.assert_allclose(rotated @ rotated.T, lam @ lam.T, atol=1e-9)        # Lambda Lambda' does not change
    with pytest.raises(ValueError):
        C.procrustes(lam, lam[:, :3])


def test_residual_correlation_against_a_loop():
    gen = rng("test.motifs_copula.resid")
    p, k = 25, 3
    lam = gen.uniform(-0.5, 0.5, (p, k))
    psi = np.clip(1 - (lam ** 2).sum(axis=1), 0.005, 1)
    psi[4] = 0.005
    rho = lam @ lam.T + 0.1 * gen.uniform(-1, 1, (p, p))
    rho = (0.5 * (rho + rho.T)).astype(np.float32)
    np.fill_diagonal(rho, 1.0)
    r = C.resid_corr(rho, lam, psi)
    assert r.dtype == np.float32 and r.shape == (p, p) and np.all(np.diag(r) == 1)
    for u in range(p):
        for v in range(p):
            if u != v:
                ru = float(rho[u, v]) - sum(lam[u, m] * lam[v, m] for m in range(k))
                assert r[u, v] == pytest.approx(ru / math.sqrt(psi[u] * psi[v]), rel=2e-5, abs=2e-6)
    i, j = np.array([0, 4, 7, 9, 24, 3]), np.array([1, 2, 7, 4, 0, 3])
    pairs = C.resid_pairs(rho, lam, psi, i, j)
    assert pairs.dtype == np.float64 and pairs[2] == 1 and pairs[5] == 1
    np.testing.assert_allclose(pairs, r[i, j], rtol=2e-5, atol=2e-6)
    ii, jj = np.triu_indices(p, 1)
    np.testing.assert_allclose(C.resid_pairs(rho, lam, psi, ii, jj), r[ii, jj], rtol=2e-5, atol=2e-6)
