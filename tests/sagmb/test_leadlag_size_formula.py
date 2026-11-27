"""Tests of ``sagmb.leadlag.size_formula`` (key ``leadlag.size_formula``, with ``leadlag.theta_p``,
``leadlag.grid_lags``, ``leadlag.placebo_details`` (iii) and the columns pred and inside of ``sim.leadlag_metrics``).

* the lag weights against ``theta.asymmetry``;
* the ACF against ``numpy.correlate``; curves without an ACF; the mean ACF of the first draws against a loop;
* V_shape against the double sum of the key written here as plain loops over k, tau and tau' with every lag in
  units of u; against the variance of the weighted mean of the products X(u_g - tau/2) Y(u_g + tau/2), written
  with the lattice positions of ``theta.window``; against the closed form for white noise; the batch forms against
  loops and the block cuts against the uncut run;
* a Monte Carlo check of the Bartlett variance on independent stationary Gaussian curves with known ACFs;
* the predicted sizes against ``scipy.stats.norm`` and a simulated normal statistic: alpha at DE = 1, rising with
  DE, the general form at mu = 0; the unrelated-curves and the two-group predictions against the steps written
  out; DE = 1 on average for flat genes of one small dataset, with curves and shuffle curves of
  ``sagmb.leadlag.curves``;
* the mean over pairs, ``inside`` and the agreement labels on boundary values.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_leadlag_size_formula.py``
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import signal, stats

from sagmb.common import rng
from sagmb.leadlag import size_formula as S
from sagmb.leadlag import theta as th

N = th.N_LATTICE
G = th.N_GRID
LAMS = th.LAMBDAS


def smooth_curves(label: str, shape: tuple[int, ...], sd: float = 60.0, trend: bool = True) -> np.ndarray:
    """Curves (2001, *shape): noise smoothed along the lattice with a Gaussian kernel of ``sd`` lattice steps
    and, with ``trend``, a sigmoid of random centre and height added: a stand-in for estimated curves."""
    g = rng(label)
    j = np.arange(-int(4 * sd), int(4 * sd) + 1)
    kernel = np.exp(-0.5 * (j / sd) ** 2).reshape((-1,) + (1,) * len(shape))
    noise = signal.fftconvolve(g.standard_normal((N + j.size - 1,) + shape), kernel, mode="valid", axes=0)
    noise /= noise.std(axis=0)
    if not trend:
        return noise
    u = th.lattice().reshape((-1,) + (1,) * len(shape))
    return noise + g.normal(0, 2, shape) / (1 + np.exp(-(u - g.uniform(0.2, 0.8, shape)) / 0.08))


def moving_average_kernel(sd: float) -> np.ndarray:
    j = np.arange(-int(4 * sd), int(4 * sd) + 1)
    k = np.exp(-0.5 * (j / sd) ** 2)
    return k / math.sqrt(float(k @ k))


def moving_average_acf(kernel: np.ndarray) -> np.ndarray:
    """The ACF, at the lattice lags, of white noise averaged with ``kernel`` (unit sum of squares)."""
    r = np.zeros(N)
    r[:kernel.size] = np.correlate(kernel, kernel, "full")[kernel.size - 1:]
    return r


def slow_v_shape(rx: np.ndarray, ry: np.ndarray, lam: float) -> float:
    """The double sum of the key as it is written: loops over k, tau and tau', lags computed in units of u."""
    n_pos = int(round(100 * lam))
    taus = [j / 100 for j in range(-n_pos, n_pos + 1)]
    c = [(j > 0) / n_pos - (j < 0) / n_pos for j in range(-n_pos, n_pos + 1)]
    delta = (1 - lam) / (G - 1)

    def lattice_lag(x: float) -> int:
        steps = x / 0.0005
        assert abs(steps - round(steps)) < 1e-6 and abs(round(steps)) <= N - 1
        return abs(int(round(steps)))

    total = 0.0
    for k in range(-(G - 1), G):
        inner = 0.0
        for ta, ca in zip(taus, c):
            for tb, cb in zip(taus, c):
                half = (ta - tb) / 2
                inner += ca * cb * rx[lattice_lag(k * delta - half)] * ry[lattice_lag(k * delta + half)]
        total += (1 - abs(k) / G) * inner
    return total / G


def product_variance(rx: np.ndarray, ry: np.ndarray, lam: float) -> float:
    """Var of sum_tau c_tau (1/G) sum_g X(u_g - tau/2) Y(u_g + tau/2) for independent zero-mean stationary X and
    Y of unit variance: the covariance of two products is R_X(difference of the X positions) times
    R_Y(difference of the Y positions), the positions being those of ``theta.window``."""
    win = th.window(lam)
    c = S.lag_weights(lam)
    total = 0.0
    for a in range(win.n_lags):
        for b in range(win.n_lags):
            dx = np.abs(win.index_x[a][:, None] - win.index_x[b][None, :])
            dy = np.abs(win.index_y[a][:, None] - win.index_y[b][None, :])
            total += c[a] * c[b] * float((rx[dx] * ry[dy]).sum())
    return total / G ** 2


# ----------------------------------------------------------------------------
# Lag weights and ACFs
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("lam", LAMS)
def test_lag_weights_give_the_asymmetry(lam):
    win = th.window(lam)
    c = S.lag_weights(lam)
    assert c.shape == (win.n_lags,) and c[win.n_half] == 0.0
    assert np.array_equal(c[win.lags > 0], np.full(win.n_half, 1 / win.n_half))
    assert np.array_equal(c[::-1], -c)
    rho = rng(f"test.leadlag.size_formula.weights.{win.token}").uniform(-1, 1, (win.n_lags, 6, 2))
    assert np.allclose(np.tensordot(c, rho, axes=(0, 0)), th.asymmetry(rho), rtol=0, atol=1e-15)


def test_acf_equals_numpy_correlate():
    m = smooth_curves("test.leadlag.size_formula.acf", (3, 2))
    m[:, 1, 0] = rng("test.leadlag.size_formula.acf.rough").standard_normal(N) + 50.0       # a rough curve, large mean
    r = S.acf(m)
    assert r.shape == m.shape and r.flags.c_contiguous
    for g in range(3):
        for b in range(2):
            c = m[:, g, b] - m[:, g, b].mean()
            ref = np.correlate(c, c, "full")[N - 1:] / float(c @ c)
            assert np.allclose(r[:, g, b], ref, rtol=0, atol=1e-12)
    assert np.all(r[0] == 1.0) and np.abs(r).max() <= 1.0
    assert np.array_equal(S.acf(m[:, 2, 1]), r[:, 2, 1])                                     # one curve
    last = S.acf(np.ascontiguousarray(np.moveaxis(m, 0, -1)), lattice_last=True)
    assert last.shape == (3, 2, N) and np.array_equal(np.moveaxis(last, -1, 0), r)
    # one-gene quantities of the curve's shape: an affine image and the reversal of time change nothing
    assert np.allclose(S.acf(3.0 - 0.5 * m), r, rtol=0, atol=1e-11)
    assert np.allclose(S.acf(m[::-1]), r, rtol=0, atol=1e-11)


def test_curves_without_an_acf():
    m = smooth_curves("test.leadlag.size_formula.noacf", (4,))
    m[:, 1] = 0.1                                           # constant
    m[7, 2] = np.nan
    m[9, 3] = np.inf
    r = S.acf(m)
    assert np.isfinite(r[:, 0]).all() and np.isnan(r[:, 1:]).all()
    with pytest.raises(ValueError):
        S.acf(np.zeros((2000, 3)))
    with pytest.raises(ValueError):
        S.acf(np.zeros((N, 3)), lattice_last=True)


def test_mean_acf_is_the_mean_over_the_first_draws():
    m = smooth_curves("test.leadlag.size_formula.mean_acf", (3, 25), sd=25.0)
    star = S.mean_acf(m)
    assert star.shape == (N, 3) and np.all(star[0] == 1.0)
    assert np.allclose(star, S.acf(m[:, :, :S.N_SHUFFLE_ACF]).mean(axis=2), rtol=0, atol=1e-14)
    assert not np.allclose(star, S.acf(m).mean(axis=2), rtol=0, atol=1e-6)                  # later draws do not enter
    assert np.allclose(S.mean_acf(m, 4), S.acf(m[:, :, :4]).mean(axis=2), rtol=0, atol=1e-14)
    last = np.ascontiguousarray(np.moveaxis(m, 0, -1))                                      # (genes, draws, 2001)
    assert np.array_equal(S.mean_acf(last, lattice_last=True), star)
    m[:, 1, 3] = 2.0                                         # a constant shuffle curve: no mean ACF for the gene
    assert np.isnan(S.mean_acf(m)[:, 1]).all() and np.isfinite(S.mean_acf(m)[:, [0, 2]]).all()
    with pytest.raises(ValueError):
        S.mean_acf(m[:, :, :19])
    with pytest.raises(ValueError):
        S.mean_acf(m[:, :, 0])


# ----------------------------------------------------------------------------
# V_shape
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("lam", LAMS)
def test_v_shape_equals_the_double_sum_of_the_key(lam):
    token = th.window(lam).token
    r = S.acf(smooth_curves(f"test.leadlag.size_formula.slow.{token}", (3,), sd=30.0))
    pairs = [(0, 1)] if lam == 0.20 else [(0, 1), (2, 0)]
    v = S.v_shape(r, [p[0] for p in pairs], [p[1] for p in pairs], lam)
    assert v.shape == (len(pairs),)
    for (x, y), got in zip(pairs, v):
        assert got == pytest.approx(slow_v_shape(r[:, x], r[:, y], lam), rel=1e-10)


@pytest.mark.parametrize("lam", LAMS)
def test_v_shape_is_the_variance_of_the_lagged_products(lam):
    token = th.window(lam).token
    kx, ky = moving_average_kernel(8.0), moving_average_kernel(25.0)
    true = np.stack([moving_average_acf(kx), moving_average_acf(ky)], axis=1)
    sample = S.acf(smooth_curves(f"test.leadlag.size_formula.products.{token}", (2,)))
    for r in (true, sample):
        v = S.v_shape(r, [0, 1], [1, 0], lam)
        assert v[0] == pytest.approx(product_variance(r[:, 0], r[:, 1], lam), rel=1e-10)
        assert v[1] == pytest.approx(v[0], rel=1e-12) and v[0] > 0                           # X and Y exchanged


@pytest.mark.parametrize("lam", LAMS)
def test_v_shape_closed_form_for_white_noise(lam):
    """R = 1 at lag 0 and 0 elsewhere: the correlations at the n_lags lags are uncorrelated, each of variance
    1/G, so the difference of two means of n_+ of them has variance 2 / (G n_+)."""
    n_pos = th.window(lam).n_half
    white = np.zeros((N, 2))
    white[0] = 1.0
    assert S.v_shape(white, [0], [1], lam)[0] == pytest.approx(2 / (G * n_pos), rel=1e-12)
    # a constant ACF of 1 (one value repeated along the curve has no shape): the weights sum to zero
    assert abs(S.v_shape(np.ones((N, 2)), [0], [1], lam)[0]) < 1e-12
    lag_x, lag_y, weight = S._terms(th.window(lam).lam)
    assert weight.size <= G * (4 * n_pos + 1) and max(lag_x.max(), lag_y.max()) == N - 1
    assert weight.sum() == pytest.approx(0.0, abs=1e-12)


def test_batch_forms_shared_genes_and_block_cuts(monkeypatch):
    lam = 0.10
    r = S.acf(smooth_curves("test.leadlag.size_formula.batch", (6, 3)))           # (2001, genes, 3)
    r_y = S.acf(smooth_curves("test.leadlag.size_formula.batch.y", (4,)))         # (2001, 4): Y genes, no batch
    ix = np.array([0, 0, 5, 2, 2, 3, 1])
    iy = np.array([1, 2, 0, 2, 4, 5, 0])
    v = S.v_shape(r, ix, iy, lam)
    assert v.shape == (7, 3)
    for b in range(3):
        assert np.allclose(v[:, b], S.v_shape(r[:, :, b], ix, iy, lam), rtol=1e-13, atol=0)
    for p in range(7):
        one = S.v_shape(r[:, :, 1], ix[p:p + 1], iy[p:p + 1], lam)[0]
        assert v[p, 1] == pytest.approx(one, rel=1e-13)
    iy4 = iy % 4
    w = S.v_shape(r, ix, iy4, lam, acf_y=r_y)                                     # X per draw, Y fixed
    assert w.shape == (7, 3)
    both = np.concatenate([r[:, :, 2], r_y], axis=1)
    assert np.allclose(w[:, 2], S.v_shape(both, ix, 6 + iy4, lam), rtol=1e-13, atol=0)
    assert np.allclose(S.v_shape(r_y, iy4, ix, lam, acf_y=r), w, rtol=1e-12, atol=0)        # exchanged
    assert S.v_shape(r, ix[:0], iy[:0], lam).shape == (0, 3)
    monkeypatch.setattr(S, "_TERM_ELEMENTS", 1)                                   # one pair per block
    assert np.allclose(S.v_shape(r, ix, iy, lam), v, rtol=1e-13, atol=0)
    assert np.allclose(S.v_shape(r, ix, iy4, lam, acf_y=r_y), w, rtol=1e-13, atol=0)
    for bad in ((r[:-1], [0], [1], lam), (r, [0], [6], lam), (r, [0, 1], [1], lam), (r, [0], [1], 0.07)):
        with pytest.raises(ValueError):                     # lags, gene index, lengths, a window off the lattice
            S.v_shape(*bad)
    r[:, 1, 0] = np.nan                                     # a gene without an ACF on one draw
    assert np.isnan(S.v_shape(r, [0, 2], [1, 0], lam)[:, :2]).tolist() == [[True, False], [False, False]]


def test_monte_carlo_variance_of_theta_p():
    """4,000 independent pairs of stationary Gaussian curves on the lattice (white noise averaged with a Gaussian
    kernel of 8 lattice steps for X and 12 for Y), the formula on the true ACFs.  The variance of the weighted
    mean of the products, whose expectation the formula gives exactly, is asked to be within 10% (its Monte Carlo
    standard error is about 2.5%); the variance of theta_P, for which the formula is the large-G approximation
    with the correlations normalised by sample moments, within 15%."""
    n = 4000
    kx, ky = moving_average_kernel(8.0), moving_average_kernel(12.0)
    g = rng("test.leadlag.size_formula.monte_carlo")
    x = signal.fftconvolve(g.standard_normal((n, N + kx.size - 1)), kx[None, :], mode="valid", axes=1)
    y = signal.fftconvolve(g.standard_normal((n, N + ky.size - 1)), ky[None, :], mode="valid", axes=1)
    true = np.stack([moving_average_acf(kx), moving_average_acf(ky)], axis=1)
    stats_ = th.pair_statistics_windows(np.concatenate([x, y]), np.arange(n), n + np.arange(n), LAMS, spearman=False,
                                        lattice_last=True)
    for lam in LAMS:
        win = th.window(lam)
        v = S.v_shape(true, [0], [1], lam)[0]
        products = np.zeros(n)
        for k, c in enumerate(S.lag_weights(lam)):
            products += c * (x[:, win.index_x[k]] * y[:, win.index_y[k]]).mean(axis=1)
        assert np.mean(products ** 2) == pytest.approx(v, rel=0.10)
        assert stats_[win.lam].a_p.var(ddof=1) == pytest.approx(v, rel=0.15)
        assert stats_[win.lam].theta_p.var(ddof=1) == pytest.approx(v, rel=0.15)           # s^2 = 1 and mean 0
        assert abs(stats_[win.lam].theta_p.mean()) < 4 * math.sqrt(v / n)


# ----------------------------------------------------------------------------
# Predicted sizes
# ----------------------------------------------------------------------------


def test_size_at_mu_zero():
    assert S.ALPHA == 0.05
    assert S.size_from_de(1.0) == pytest.approx(0.05, abs=1e-15)
    assert S.size_from_de(1.0, alpha=0.01) == pytest.approx(0.01, abs=1e-15)
    de = np.array([0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 100.0])
    size = S.size_from_de(de)
    assert np.all(np.diff(size) > 0) and size[0] < 0.05 < size[-1] < 1.0
    assert np.allclose(size, 2 * stats.norm.sf(stats.norm.ppf(0.975) / np.sqrt(de)), rtol=1e-12, atol=0)
    assert isinstance(S.size_from_de(2.0), float)
    assert S.size_from_de(4.0) == pytest.approx(2 * stats.norm.sf(0.98), abs=1e-4)          # z / 2 = 0.98
    assert np.isnan(S.size_from_de([0.0, -1.0, np.nan, np.inf])).all()
    with pytest.raises(ValueError):
        S.size_from_de(1.0, alpha=0.0)
    assert S.design_effect(0.03, 0.02) == pytest.approx(1.5) and isinstance(S.design_effect(0.03, 0.02), float)
    assert np.isnan(S.design_effect([1.0, 0.0, -1.0, 1.0, np.nan, np.inf], [0.0, 1.0, 1.0, np.nan, 1.0, 1.0])).all()


def test_predicted_size_general_form():
    g = rng("test.leadlag.size_formula.general")
    mu, v_tot, v_null = g.normal(0, 0.1, 50), g.uniform(0.001, 0.05, 50), g.uniform(0.001, 0.05, 50)
    size = S.predicted_size(mu, v_tot, v_null)
    cut = stats.norm.ppf(0.975) * np.sqrt(v_null)           # reject when |theta| > cut, theta ~ N(mu, v_tot)
    ref = stats.norm.sf(cut, loc=mu, scale=np.sqrt(v_tot)) + stats.norm.cdf(-cut, loc=mu, scale=np.sqrt(v_tot))
    assert size.shape == (50,) and np.allclose(size, ref, rtol=1e-12, atol=0)
    # at mu = 0 it is the unrelated form, and alpha when the two variances are equal
    assert np.allclose(S.predicted_size(0.0, v_tot, v_null), S.size_from_de(v_tot / v_null), rtol=1e-12, atol=0)
    assert S.predicted_size(0.0, 0.02, 0.02) == pytest.approx(0.05, abs=1e-15)
    assert S.predicted_size(0.0, 0.02, 0.02, alpha=0.10) == pytest.approx(0.10, abs=1e-15)
    assert isinstance(S.predicted_size(0.0, 0.02, 0.02), float)
    # symmetric in mu, larger with |mu| and with V_tot / V_null
    assert np.array_equal(S.predicted_size(-mu, v_tot, v_null), size)
    assert S.predicted_size(0.1, 0.02, 0.02) > S.predicted_size(0.05, 0.02, 0.02) > 0.05
    assert S.predicted_size(0.0, 0.04, 0.02) > 0.05 > S.predicted_size(0.0, 0.01, 0.02)
    # a simulated normal statistic against its shuffle cut
    theta = 0.03 + math.sqrt(0.004) * g.standard_normal(400_000)
    rate = np.mean(np.abs(theta) > stats.norm.ppf(0.975) * math.sqrt(0.002))
    assert S.predicted_size(0.03, 0.004, 0.002) == pytest.approx(rate, abs=0.004)
    bad = S.predicted_size([0.0, 0.0, 0.0, np.nan, 0.0, 0.0], [0.0, 1.0, -1.0, 1.0, np.inf, 1.0],
                           [1.0, 0.0, 1.0, 1.0, 1.0, np.nan])
    assert np.isnan(bad).all() and math.isnan(S.predicted_size(0.0, 0.0, 0.0))


@pytest.mark.parametrize("lam", LAMS)
def test_unrelated_prediction(lam):
    token = th.window(lam).token
    r = S.acf(smooth_curves(f"test.leadlag.size_formula.unrelated.{token}", (5,)))
    rough = smooth_curves(f"test.leadlag.size_formula.unrelated.star.{token}", (5, 20), sd=10.0, trend=False)
    r_star = S.mean_acf(rough)                                                    # short-memory 'shuffle curves'
    ix, iy = np.array([0, 1, 2, 3]), np.array([1, 2, 3, 4])
    same = S.unrelated_prediction(r, r, ix, iy, lam)                              # the two ACF sets are equal
    assert np.all(same.de == 1.0) and np.allclose(same.size, 0.05, rtol=0, atol=1e-15)
    p = S.unrelated_prediction(r, r_star, ix, iy, lam)
    v, v_star = S.v_shape(r, ix, iy, lam), S.v_shape(r_star, ix, iy, lam)
    assert np.array_equal(p.v_shape, v) and np.array_equal(p.v_shape_star, v_star)
    assert np.allclose(p.de, v / v_star, rtol=1e-14, atol=0) and np.all(p.de > 1.0)         # longer memory than R*
    assert np.allclose(p.size, 2 * stats.norm.sf(stats.norm.ppf(0.975) / np.sqrt(v / v_star)), rtol=1e-12, atol=0)
    assert np.all(p.size > 0.05)
    assert np.all(S.unrelated_prediction(r, r_star, ix, iy, lam, alpha=0.01).size < p.size)
    q = S.unrelated_prediction(r[:, :4], r_star[:, :4], ix, iy - 1, lam, acf_y=r[:, 1:], acf_star_y=r_star[:, 1:])
    assert np.allclose(q.size, p.size, rtol=1e-13, atol=0)
    # no prediction: a constant curve, a shuffle ACF that is missing, V_shape* = 0
    r_bad, star_bad = r.copy(), r_star.copy()
    r_bad[:, 0] = np.nan
    star_bad[:, 3] = np.nan
    star_bad[:, 2] = 0.0
    bad = S.unrelated_prediction(r_bad, star_bad, np.array([0, 1, 2, 3]), np.array([1, 4, 1, 4]), lam)
    assert np.isnan(bad.size).tolist() == [True, False, True, True]
    assert bad.v_shape_star[2] == 0.0 and np.isnan(bad.de[2])


def test_flat_genes_have_a_design_effect_of_one_on_average():
    """One small dataset of genes without a trend (1,500 cells, 4 donors, 60 pairs): the estimated curve of a
    flat gene has the law of its shuffle curves, so DE = V_shape / V_shape* is 1 in expectation.  The SD of DE over
    pairs is about 0.3 to 0.45, so the mean over 60 pairs is asked to be within 0.2 of 1."""
    from sagmb.leadlag import curves

    g = rng("test.leadlag.size_formula.flat")
    n, n_pairs = 1500, 60
    u = (g.permutation(n) + 0.5) / n
    x = np.log1p(g.poisson(0.5, (n, 2 * n_pairs)).astype(float))
    run = curves.Run(u, g.integers(0, 4, n))
    m = run.fit(x).m                                                              # (2001, genes)
    shuffled = np.stack([run.reorder(g.permutation(u)).fit(x).m for _ in range(S.N_SHUFFLE_ACF)], axis=2)
    ix = np.arange(n_pairs)
    for lam in LAMS:
        p = S.unrelated_prediction(S.acf(m), S.mean_acf(shuffled), ix, n_pairs + ix, lam)
        assert np.isfinite(p.size).all() and abs(p.de.mean() - 1.0) < 0.2
        assert 0.03 < S.mean_prediction(p.size).pred < 0.08


def test_draw_variance_and_two_group_prediction():
    g = rng("test.leadlag.size_formula.two_group")
    draws = g.normal(0, 0.05, (6, 200))
    assert np.allclose(S.draw_variance(draws), draws.var(axis=1, ddof=1), rtol=1e-13, atol=0)
    assert np.allclose(S.draw_variance(draws.T, axis=0), draws.var(axis=1, ddof=1), rtol=1e-13, atol=0)
    holed = draws.copy()
    holed[0, :5] = np.nan
    holed[1, 1:] = np.nan
    holed[2] = np.inf
    got = S.draw_variance(holed)
    assert got[0] == pytest.approx(draws[0, 5:].var(ddof=1), rel=1e-13) and np.isnan(got[1:3]).all()
    assert np.allclose(got[3:], draws[3:].var(axis=1, ddof=1), rtol=1e-13, atol=0)

    reordered = g.normal(0.01, 0.04, (6, 100))                   # theta_P on the 100 within-group reorderings
    expected = g.normal(0.01, 0.01, 6)                           # theta_P of the mean curves
    shuffle_var = g.uniform(0.0005, 0.002, (6, 20))              # shuffle variances on the 20 stored orderings
    shuffle_var[4, :3] = np.nan                                  # the pair has no value on three orderings
    shuffle_var[5] = np.nan
    p = S.two_group_prediction(reordered, expected, shuffle_var)
    assert np.allclose(p.v_samp, reordered.var(axis=1, ddof=1), rtol=1e-13, atol=0) and np.array_equal(p.mu, expected)
    assert np.allclose(p.v_null[:4], shuffle_var[:4].mean(axis=1), rtol=1e-13, atol=0)
    assert p.v_null[4] == pytest.approx(shuffle_var[4, 3:].mean(), rel=1e-13) and math.isnan(p.v_null[5])
    assert np.allclose(p.size[:5], S.predicted_size(expected[:5], p.v_samp[:5], p.v_null[:5]), rtol=0, atol=0)
    assert math.isnan(p.size[5]) and p.size.shape == (6,)
    flat = S.two_group_prediction(reordered, 0.0, shuffle_var)   # unadjusted curves: theta_expected = 0
    assert np.all(flat.mu == 0.0)
    assert np.allclose(flat.size[:5], S.size_from_de(flat.v_samp[:5] / flat.v_null[:5]), rtol=1e-12, atol=0)


# ----------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------


def test_mean_prediction_counts_the_pairs_without_one():
    size = np.array([[0.05, 0.07, np.nan], [0.09, np.nan, 0.11]])               # pairs x replicates
    m = S.mean_prediction(size)
    assert m.pred == pytest.approx(0.08) and (m.n, m.n_missing) == (4, 2)
    keep = np.array([[True, False, True], [True, True, False]])
    m = S.mean_prediction(size, keep)
    assert m.pred == pytest.approx(0.07) and (m.n, m.n_missing) == (2, 2)
    m = S.mean_prediction([np.nan, np.nan])
    assert math.isnan(m.pred) and (m.n, m.n_missing) == (0, 2)
    m = S.mean_prediction([])
    assert math.isnan(m.pred) and (m.n, m.n_missing) == (0, 0)
    with pytest.raises(ValueError):
        S.mean_prediction(size, keep[0])


def test_labels_on_boundary_values():
    lo, hi = 0.04, 0.09
    assert S.LABELS == ("consistent", "under", "over", "not computed")
    assert S.agreement(lo, hi, 0.06) == "consistent"
    assert S.agreement(lo, hi, lo) == "consistent" and S.agreement(lo, hi, hi) == "consistent"     # limits included
    assert S.agreement(lo, hi, np.nextafter(lo, 0)) == "under" and S.agreement(lo, hi, 0.0) == "under"
    assert S.agreement(lo, hi, np.nextafter(hi, 1)) == "over" and S.agreement(lo, hi, 1.0) == "over"
    assert S.agreement(lo, lo, lo) == "consistent"
    for args in ((lo, hi, math.nan), (math.nan, hi, 0.06), (lo, math.nan, 0.06), (lo, math.inf, 0.06)):
        assert S.agreement(*args) == "not computed"
    assert S.inside(lo, hi, 0.06) is True and S.inside(lo, hi, lo) is True and S.inside(lo, hi, hi) is True
    assert S.inside(lo, hi, np.nextafter(lo, 0)) is False and S.inside(lo, hi, np.nextafter(hi, 1)) is False
    assert S.inside(lo, hi, math.nan) is False and S.inside(math.nan, hi, 0.06) is False
    assert S.inside(lo, math.nan, 0.06) is False
    # inside and the label agree wherever both are defined
    for pred in (0.0, lo, 0.05, hi, 0.2):
        assert S.inside(lo, hi, pred) == (S.agreement(lo, hi, pred) == "consistent")
