"""Tests of the naive and diagnostic C2 methods (``sagmb.leadlag.naive``; keys ``leadlag.naive_methods``,
``sim.leadlag_methods``, ``shared.p_value_empirical``, ``leadlag.size_formula``).

* p-values in the form (1 + b) / (B + 1), variances and percentile intervals against numpy;
* M1 and M2 against a direct transcription of the legacy formulas (bins, lagged Spearman correlations with
  ``scipy.stats.spearmanr``, the score, the peak-lag rule, the shuffle of the times) on a small example with empty
  bins, tied bin means, a gene without expression and a repression pair; the rank kernel against scipy;
* M3 against an explicit loop of shuffles (a new run per shuffle), its variance, its p and the mean
  autocorrelation function against ``numpy.correlate``; near-uniform p-values under an exact null;
* M4: the shift range, the shift against ``numpy.roll`` and the draws against an explicit loop;
* M5: IAAFT keeps the values exactly and the spectrum approximately, against an explicit loop with numpy sorts;
* M5z: both amplitude spectra kept, cross-phase 0 or pi, against an explicit loop over frequencies;
* M6 against an explicit loop over weight draws with the same generator (``numpy.percentile``);
* M13 against a slow loop with ``scipy.stats.pearsonr`` and explicit permutations; the lags round half up;
* every method is deterministic given the generator and takes the orientation it is given.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_leadlag_naive.py``
"""
from __future__ import annotations

import re
import warnings
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pytest
import scipy.sparse as sp
from scipy import stats
from scipy.ndimage import gaussian_filter1d

from sagmb.common import PRESPECIFIED
from sagmb.leadlag import curves as cv
from sagmb.leadlag import naive as nv
from sagmb.leadlag import theta as th

LAMS = (0.05, 0.1, 0.2)


def _data(n=400, n_donors=3, seed=0, n_nan=7):
    """Cells with a uniform u (no value on a bin edge), donors, libraries and six genes: two sigmoids (the second
    later), a pulse, a sparse flat gene, a dense noise gene and a late sparse gene."""
    g = np.random.default_rng(seed)
    u = g.uniform(0.001, 0.999, n)
    donor = g.integers(0, n_donors, n)
    lib = np.exp(g.normal(8.0, 0.4, n))
    off = g.normal(0.0, 0.2, (n_donors, 6))
    shapes = np.c_[1 / (1 + np.exp(-(u - 0.4) / 0.08)), 1 / (1 + np.exp(-(u - 0.5) / 0.08)),
                   np.exp(-(u - 0.5) ** 2 / (2 * 0.1 ** 2)), np.zeros(n), np.zeros(n), (u > 0.7) * 1.0]
    level = np.array([0.6, 0.6, 0.8, 0.15, 6.0, 0.3])
    mu = level * np.exp(1.5 * shapes + off[donor]) * (lib / 3000.0)[:, None]
    Y = g.poisson(mu)
    X = np.log1p(1e4 * Y / lib[:, None])
    u[g.choice(n, n_nan, replace=False)] = np.nan
    return u, donor, lib, X


IX = np.array([0, 2, 3])
IY = np.array([1, 0, 5])


def _curves(seed=3, n_genes=6):
    """Smooth lattice curves (2001, genes): sigmoids and pulses plus a little smooth noise."""
    g = np.random.default_rng(seed)
    t = cv.LATTICE
    cols = []
    for k in range(n_genes):
        c, w = g.uniform(0.25, 0.75), g.uniform(0.05, 0.15)
        base = 1 / (1 + np.exp(-(t - c) / w)) if k % 2 == 0 else np.exp(-(t - c) ** 2 / (2 * w ** 2))
        noise = gaussian_filter1d(g.normal(0, 1, t.size), 40.0)
        cols.append(base + 0.5 * noise)
    return np.array(cols).T


# ----------------------------------------------------------------------------
# Shared pieces
# ----------------------------------------------------------------------------


def test_empirical_p_is_one_plus_b_over_b_plus_one():
    null = np.array([[0.1, -0.5, 0.3, 0.7, np.nan], [np.nan] * 5, [1.0, 2.0, 3.0, 4.0, 5.0]])
    obs = np.array([0.3, 0.2, np.nan])
    p2, n2 = nv.empirical_p(null, obs, two_sided=True)
    p1, n1 = nv.empirical_p(null, obs, two_sided=False)
    assert p2[0] == (1 + 3) / (4 + 1) and p1[0] == (1 + 2) / (4 + 1)          # the NaN draw is left out
    assert list(n2) == [4, 0, 5] and list(n1) == [4, 0, 5]
    assert np.isnan(p2[1]) and np.isnan(p2[2]) and np.isnan(p1[1]) and np.isnan(p1[2])
    assert PRESPECIFIED["shared"]["p_value_empirical"] == "(1 + b) / (B + 1)"
    g = np.random.default_rng(0)
    draws, x = g.normal(size=(4, 199)), g.normal(size=4)
    p, _ = nv.empirical_p(draws, x)
    for i in range(4):
        assert p[i] == (1 + sum(abs(d) >= abs(x[i]) for d in draws[i])) / 200
    assert nv.empirical_p(np.array([0.0, 0.0]), np.array(0.0))[0] == 1.0         # ties count as exceedances


def test_variance_and_percentile_interval_against_numpy():
    g = np.random.default_rng(1)
    d = g.normal(size=(5, 200))
    lo, hi = nv.percentile_interval(d)
    assert np.allclose(lo, np.percentile(d, 2.5, axis=1), rtol=0, atol=1e-13)
    assert np.allclose(hi, np.percentile(d, 97.5, axis=1), rtol=0, atol=1e-13)
    assert np.allclose(nv.draw_variance(d), d.var(axis=1, ddof=1))
    d[0, :7] = np.nan
    d[1] = np.nan
    d[2, 1:] = np.nan
    lo, hi = nv.percentile_interval(d, 0.9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = np.nanpercentile(d, [5, 95], axis=1)
    assert np.allclose(lo, want[0], equal_nan=True, atol=1e-13) and np.allclose(hi, want[1], equal_nan=True, atol=1e-13)
    v = nv.draw_variance(d)
    assert np.isclose(v[0], np.nanvar(d[0], ddof=1)) and np.isnan(v[1]) and np.isnan(v[2])
    with pytest.raises(ValueError):
        nv.percentile_interval(d, 1.0)


def test_constants_are_those_of_the_keys():
    text = PRESPECIFIED["leadlag"]["naive_methods"]
    assert f"{nv.LEGACY_BINS} equal-width bins" in text and "lags -10..10 bins" in text and nv.LEGACY_MAX_LAG == 10
    assert f"B = {nv.B_M1} (the legacy B; {nv.B_SIMULATION} in simulation)" in text
    for name, b in (("M3", nv.B_M3), ("M13", nv.B_M13), ("M4", nv.B_M4), ("M5z", nv.B_M5Z), ("M6", nv.B_M6)):
        line = next(ln for ln in text.splitlines() if ln.startswith(f"- {name}"))
        assert re.search(rf"B = {b}\b", line), name
    assert "Lambda + 0.01, ..., 1 - Lambda - 0.01" in text and float(nv.SHIFT_MARGIN) == 0.01
    assert "round(i n / 100): i = 0, 1, ..., 100 Lambda" in text and nv.LEAP_STEPS == 100
    assert f"first {nv.N_ACF} M3 shuffle curves" in PRESPECIFIED["leadlag"]["size_formula"]
    assert nv.LAMBDAS == LAMS and nv.N_PERIOD == 2000


# ----------------------------------------------------------------------------
# M1 and M2 against the legacy formulas
# ----------------------------------------------------------------------------


def _legacy_bin(expr, pt, n_bins=50):
    """Transcription of the binning of the legacy code."""
    valid = np.isfinite(pt)
    pt_v = pt[valid]
    expr_v = expr[valid]
    bin_edges = np.linspace(pt_v.min(), pt_v.max() + 1e-10, n_bins + 1)
    bin_idx = np.clip(np.digitize(pt_v, bin_edges) - 1, 0, n_bins - 1)
    bin_means = np.zeros(n_bins)
    for b in range(n_bins):
        m = bin_idx == b
        if m.sum() > 0:
            bin_means[b] = expr_v[m].mean()
    return bin_means


def _legacy_lagged(tf_bins, target_bins, max_lag=10):
    """Transcription of the lagged correlations of the legacy code (positive lag = TF leads)."""
    n = len(tf_bins)
    lags = list(range(-max_lag, max_lag + 1))
    corrs = []
    for lag in lags:
        if lag == 0:
            tf_s, tgt_s = tf_bins, target_bins
        elif lag > 0:
            tf_s = tf_bins[:n - lag]
            tgt_s = target_bins[lag:]
        else:
            tf_s = tf_bins[-lag:]
            tgt_s = target_bins[:n + lag]
        if len(tf_s) < 5 or np.std(tf_s) == 0 or np.std(tgt_s) == 0:
            corrs.append(0.0)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r, _ = stats.spearmanr(tf_s, tgt_s)
            corrs.append(r if not np.isnan(r) else 0.0)
    return lags, corrs


def _legacy_score(lags, corrs, direction):
    lags_arr, corrs_arr = np.array(lags), np.array(corrs)
    pos_mask, neg_mask = lags_arr > 0, lags_arr < 0
    if direction == "activate":
        return np.mean(corrs_arr[pos_mask]) - np.mean(corrs_arr[neg_mask])
    return np.mean(-corrs_arr[pos_mask]) - np.mean(-corrs_arr[neg_mask])


def _legacy_velocity(binned, sigma=2):
    return np.gradient(gaussian_filter1d(binned, sigma=sigma))


def _legacy_data():
    """Times with a gap (empty bins) and NaN, and genes: two sigmoids, a pulse, a gene expressed in a narrow
    stretch (many zero bin means), a dense gene and a gene without expression.  The values are normalised by a
    library that differs between cells, so that two bin means are equal only when both are 0."""
    g = np.random.default_rng(11)
    n = 600
    t = g.beta(0.7, 1.4, n) * 0.83
    t = t[(t < 0.55) | (t > 0.63)]
    n = t.size
    lam = np.c_[np.exp(2 * (t > 0.3)), np.exp(2 * (t > 0.4)), 3 * np.exp(-(t - 0.4) ** 2 / 0.01),
                2.0 * ((t > 0.2) & (t < 0.3)), np.full(n, 5.0), np.zeros(n)]
    lib = np.exp(g.normal(8.0, 0.4, n))
    X = np.log1p(1e4 * g.poisson(0.4 * lam) / lib[:, None])
    t[g.choice(n, 9, replace=False)] = np.nan
    return t, X


@pytest.mark.parametrize("velocity", [False, True])
def test_m1_and_m2_against_the_legacy_formulas(velocity):
    t, X = _legacy_data()
    ix, iy = np.array([0, 2, 3, 4, 1, 0]), np.array([1, 0, 2, 3, 5, 3])
    direction = ["activate", "repress", "activate", "activate", "activate", "repress"]
    sign = np.array([1.0 if d == "activate" else -1.0 for d in direction])
    B = 24
    fn = nv.m2 if velocity else nv.m1
    res = fn(t, X, ix, iy, np.random.default_rng(7), B=B, sign=sign)

    series = _legacy_velocity if velocity else (lambda b: b)
    valid = np.isfinite(t)
    assert res.n_cells == valid.sum()
    bins = [_legacy_bin(X[:, k], t) for k in range(6)]
    assert res.empty_bins == sum((np.histogram(t[valid], np.linspace(np.nanmin(t), np.nanmax(t) + 1e-10, 51))[0]) == 0)
    assert res.empty_bins > 0
    g = np.random.default_rng(7)
    null = np.empty((ix.size, B))
    obs = np.empty(ix.size)
    for p in range(ix.size):
        lags, corrs = _legacy_lagged(series(bins[ix[p]]), series(bins[iy[p]]))
        assert np.allclose(res.corr[:, p], corrs, rtol=0, atol=1e-12)
        obs[p] = _legacy_score(lags, corrs, direction[p])
        best = np.argmax(corrs) if direction[p] == "activate" else np.argmin(corrs)
        assert res.peak_lag[p] == lags[best] and np.isclose(res.peak_corr[p], corrs[best], rtol=0, atol=1e-12)
        ok = lags[best] > 0 and (corrs[best] > 0 if direction[p] == "activate" else corrs[best] < 0)
        assert bool(res.consistent[p]) == bool(ok)
        assert bool(res.expressed[p]) == (not (np.max(bins[ix[p]]) < 0.01 or np.max(bins[iy[p]]) < 0.01))
    for b in range(B):                               # one shuffle of the times per draw, for all pairs
        pt_shuf = t.copy()
        pt_shuf[valid] = t[valid][g.permutation(valid.sum())]
        sb = [series(_legacy_bin(X[:, k], pt_shuf)) for k in range(6)]
        for p in range(ix.size):
            null[p, b] = _legacy_score(*_legacy_lagged(sb[ix[p]], sb[iy[p]]), direction[p])
    assert np.allclose(res.d, obs, rtol=0, atol=1e-12)
    assert np.allclose(res.draws, null, rtol=0, atol=1e-12)
    safe = np.abs(np.abs(null) - np.abs(obs)[:, None]).min(axis=1) > 1e-9      # no draw within rounding of D
    assert safe[:4].all()
    for p in np.flatnonzero(safe):
        assert res.p_leads[p] == (np.sum(null[p] >= obs[p]) + 1) / (B + 1)       # the legacy p
        assert res.p_two_sided[p] == (np.sum(np.abs(null[p]) >= abs(obs[p])) + 1) / (B + 1)
    # the pair with a gene without expression: every correlation is 0, D = 0 and p = 1; the legacy code skips it
    assert not res.expressed[4] and res.d[4] == 0.0 and np.all(res.draws[4] == 0.0)
    assert res.p_leads[4] == 1.0 and res.p_two_sided[4] == 1.0 and not res.consistent[4]
    assert res.expressed[:4].all() and list(res.n_draws) == [B] * ix.size


def test_m1_reference_sign_and_checks():
    t, X = _legacy_data()
    ix, iy = np.array([0, 2]), np.array([1, 0])
    a = nv.m1(t, X, ix, iy, np.random.default_rng(3), B=15)
    b = nv.m1(t, sp.csr_matrix(X), ix, iy, np.random.default_rng(3), B=15, sign=np.array([-1.0, -1.0]))
    assert np.array_equal(a.sign, [1.0, 1.0]) and np.allclose(b.d, -a.d) and np.allclose(b.draws, -a.draws)
    assert np.array_equal(a.corr, b.corr)
    assert np.allclose(a.p_two_sided, b.p_two_sided)
    k = np.argmin(a.corr, axis=0)                    # with s = -1 the peak is the first smallest correlation
    assert np.array_equal(b.peak_lag, k - 10)
    # the time enters through the bins only: an affine change of the time changes nothing
    c = nv.m1(3.0 + 2.0 * t, X, ix, iy, np.random.default_rng(3), B=15)
    assert np.allclose(c.d, a.d) and np.allclose(c.draws, a.draws)
    with pytest.raises(ValueError):
        nv.m1(t, X, ix, iy, np.random.default_rng(3), B=5, sign=np.array([1.0, 0.5]))
    with pytest.raises(ValueError):
        nv.m1(t[:-1], X, ix, iy, np.random.default_rng(3), B=5)
    with pytest.raises(ValueError):
        nv.legacy_bins(np.full(4, np.nan))


def test_lagged_spearman_against_scipy_with_ties():
    g = np.random.default_rng(5)
    series = g.integers(0, 4, size=(50, 5, 3)).astype(float)                   # many ties
    series[:, 3] = 2.0                                                          # a constant gene
    series[:45, 4, :] = 0.0                                                     # constant on short windows
    ix, iy = np.array([0, 1, 3, 4, 2]), np.array([1, 2, 0, 0, 4])
    r = nv.lagged_spearman(series, ix, iy)
    assert r.shape == (21, 5, 3)
    for d in range(3):
        for p in range(5):
            _, want = _legacy_lagged(series[:, ix[p], d], series[:, iy[p], d])
            assert np.allclose(r[:, p, d], want, rtol=0, atol=1e-12)
    assert np.all(r[:, 2] == 0.0)
    assert np.array_equal(nv.lagged_spearman(series[:, :, 1], ix, iy), r[:, :, 1])
    # the ranks of every shortened window
    v = series[:, 0, 0]
    pre, suf = np.empty((11, 50)), np.empty((11, 50))
    pre_ss, suf_ss = np.empty(11), np.empty(11)
    nv._window_ranks(v, 10, pre, pre_ss, suf, suf_ss)
    for k in range(11):
        a = stats.rankdata(v[:50 - k])
        b = stats.rankdata(v[k:])
        assert np.array_equal(pre[k, :50 - k], a - a.mean()) and np.array_equal(suf[k, :50 - k], b - b.mean())
        assert pre_ss[k] == ((a - a.mean()) ** 2).sum() and suf_ss[k] == ((b - b.mean()) ** 2).sum()
    # D and the peak rule on arrays with a draw axis
    d = nv.directionality(r, np.array([1.0, -1.0, 1.0, 1.0, 1.0])[:, None])
    assert np.allclose(d[1], -(r[11:, 1].mean(axis=0) - r[:10, 1].mean(axis=0)))
    lag, peak, ok = nv.peak_rule(r[:, :, 0])
    assert np.array_equal(lag, np.argmax(r[:, :, 0], axis=0) - 10) and np.array_equal(ok, (lag > 0) & (peak > 0))


def test_velocity_proxy_is_the_gradient_of_the_smooth():
    g = np.random.default_rng(2)
    b = g.normal(size=(4, 3, 50))
    v = nv.velocity_proxy(b)
    s = gaussian_filter1d(b[2, 1], sigma=2)
    assert np.allclose(v[2, 1, 1:-1], (s[2:] - s[:-2]) / 2) and np.isclose(v[2, 1, 0], s[1] - s[0])
    assert np.array_equal(v[2, 1], _legacy_velocity(b[2, 1]))


# ----------------------------------------------------------------------------
# M3
# ----------------------------------------------------------------------------


def test_lattice_acf_against_a_loop():
    m = _curves(seed=4, n_genes=3)
    m[:, 2] = 1.5                                                               # a constant curve
    r = nv.lattice_acf(m)
    assert r.shape == m.shape and np.all(r[0, :2] == 1.0) and np.isnan(r[:, 2]).all()
    for k in range(2):
        c = m[:, k] - m[:, k].mean()
        want = np.correlate(c, c, mode="full")[2000:] / (c @ c)
        assert np.allclose(r[:, k], want, rtol=0, atol=1e-10)
        assert np.isclose(r[7, k], sum(c[j] * c[j + 7] for j in range(2001 - 7)) / sum(c * c))
    batch = np.stack([m, m[::-1]], axis=2)
    assert np.allclose(nv.lattice_acf(batch)[:, :2, 1], r[:, :2], atol=1e-12)   # reversing a curve keeps its ACF
    with pytest.raises(ValueError):
        nv.lattice_acf(m[:100])


@pytest.mark.parametrize("h,adjust", [(0.05, True), (0.10, False)])
def test_m3_against_explicit_shuffles(h, adjust):
    u, donor, _, X = _data()
    run = cv.Run(u, donor, h, adjust=adjust)
    B, n_acf = 7, 4
    res = nv.m3(run, X, IX, IY, np.random.default_rng(21), B=B, n_acf=n_acf)
    full = run.fit(X)
    rows = np.flatnonzero(np.isfinite(u))
    g = np.random.default_rng(21)
    curves = []
    for _ in range(B):                               # a new run per shuffle of the u over the run's cells
        ub = np.full(u.size, np.nan)
        ub[rows] = u[rows][g.permutation(rows.size)]
        curves.append(cv.Run(ub, donor, h, adjust=adjust).fit(X).m)
    for lam in LAMS:
        obs = th.pair_statistics(full.m, IX, IY, lam, spearman=False)
        w = res.windows[lam]
        assert np.allclose(w.estimate, obs.theta_p, atol=1e-12) and np.array_equal(w.s, obs.s)
        null = np.array([th.pair_statistics(m, IX, IY, lam, s=obs.s, spearman=False).theta_p for m in curves]).T
        assert np.allclose(w.draws, null, rtol=0, atol=1e-10)
        assert np.allclose(w.variance, null.var(axis=1, ddof=1))
        assert np.array_equal(w.p, (1 + (np.abs(null) >= np.abs(obs.theta_p)[:, None]).sum(axis=1)) / (B + 1))
        assert list(w.n_draws) == [B] * 3
    used = np.unique(np.r_[IX, IY])
    assert res.n_acf == n_acf and res.acf.shape == (2001, X.shape[1])
    assert np.isnan(res.acf[:, np.setdiff1d(np.arange(X.shape[1]), used)]).all()
    for k in used:
        acfs = []
        for m in curves[:n_acf]:
            c = m[:, k] - m[:, k].mean()
            acfs.append(np.correlate(c, c, mode="full")[2000:] / (c @ c))
        assert np.allclose(res.acf[:, k], np.mean(acfs, axis=0), rtol=0, atol=1e-10)
    assert np.all(res.acf[0, used] == 1.0)
    # the fit of the caller, a sparse matrix and an orientation passed in
    again = nv.m3(run, sp.csr_matrix(X), IX, IY, np.random.default_rng(21), B=B, n_acf=n_acf, fit=full,
                  s={lam: -res.windows[lam].s for lam in LAMS})
    for lam in LAMS:
        assert np.allclose(again.windows[lam].draws, -res.windows[lam].draws, atol=1e-10)
        assert np.allclose(again.windows[lam].estimate, -res.windows[lam].estimate, atol=1e-12)
        assert np.array_equal(again.windows[lam].p, res.windows[lam].p)
    assert np.allclose(again.acf[:, used], res.acf[:, used], atol=1e-10)


def test_m3_p_values_are_near_uniform_under_an_exact_null():
    """Independent genes without a trend and an ordering that is independent of them: the shuffle test is exact."""
    g = np.random.default_rng(8)
    n, n_pairs, B = 500, 30, 99
    u = (g.permutation(n) + 0.5) / n
    donor = g.integers(0, 4, n)
    lib = np.exp(g.normal(8.0, 0.3, n))
    Y = g.poisson(0.5 * (lib / 3000.0)[:, None] * np.ones(2 * n_pairs))
    X = np.log1p(1e4 * Y / lib[:, None])
    ix, iy = np.arange(n_pairs), np.arange(n_pairs) + n_pairs
    res = nv.m3(cv.Run(u, donor), X, ix, iy, g, B=B)
    for lam in LAMS:
        p = res.windows[lam].p
        assert np.allclose(p * (B + 1), np.round(p * (B + 1))) and p.min() >= 1 / (B + 1) and p.max() <= 1.0
        assert stats.kstest(p, "uniform").statistic < 0.3                      # loose: 30 pairs
        assert 0.3 < p.mean() < 0.7 and (p <= 0.05).mean() <= 0.2
    assert res.n_acf == nv.N_ACF and np.isfinite(res.acf).all()


# ----------------------------------------------------------------------------
# M4, M5 and M5z
# ----------------------------------------------------------------------------


def _theta_of_surrogates(m, ix, iy, lam, s, x_sur, y_sur):
    """theta_P of each pair on its surrogates (pairs, B, 2001), one pair and one draw at a time."""
    out = np.empty(y_sur.shape[:2])
    for p in range(out.shape[0]):
        for b in range(out.shape[1]):
            x = m[:, ix[p]] if x_sur is None else x_sur[p, b]
            two = np.c_[x, y_sur[p, b]]
            out[p, b] = th.pair_statistics(two, np.array([0]), np.array([1]), lam, s=np.array([s[p]]),
                                           spearman=False).theta_p[0]
    return out


def _check(tests, m, ix, iy, null_by_lam, B):
    for lam in LAMS:
        obs = th.pair_statistics(m, ix, iy, lam, spearman=False)
        w = tests[lam]
        assert np.allclose(w.estimate, obs.theta_p, atol=1e-12) and np.array_equal(w.s, obs.s)
        assert np.allclose(w.draws, null_by_lam[lam], rtol=0, atol=1e-9)
        assert np.array_equal(w.p, (1 + (np.abs(w.draws) >= np.abs(w.estimate)[:, None]).sum(axis=1)) / (B + 1))
        assert np.allclose(w.variance, w.draws.var(axis=1, ddof=1))


def test_m4_shift_range_and_explicit_shifts():
    assert [nv.shift_range(lam) for lam in LAMS] == [(120, 1880), (220, 1780), (420, 1580)]
    for lam in LAMS:
        lo, hi = nv.shift_range(lam)
        assert np.isclose(lo / 2000, lam + 0.01) and np.isclose(hi / 2000, 1 - lam - 0.01)
    m = _curves()
    ix, iy = np.array([0, 2, 4, 1]), np.array([1, 3, 5, 0])
    y = np.ascontiguousarray(m[:, iy].T)
    k = np.array([[1, 120, 1999], [0, 2000, 7], [5, 5, 5], [1880, 3, 1000]])
    sh = nv.circular_shift(y, k)
    for p in range(4):
        for b in range(3):
            assert np.array_equal(sh[p, b, :2000], np.roll(y[p, :2000], k[p, b]))
            assert sh[p, b, 2000] == sh[p, b, 0]
    assert np.array_equal(sh[1, 0, :2000], y[1, :2000]) and sh[0, 0, 1] == y[0, 0]     # y*(u) = y(u - k/2000)
    B = 6
    res = nv.m4(m, ix, iy, np.random.default_rng(31), B=B)
    g = np.random.default_rng(31)
    null = {}
    for lam in LAMS:                                 # each window has its own shifts, the windows in order
        lo, hi = nv.shift_range(lam)
        shifts = g.integers(lo, hi, size=(4, B), endpoint=True)
        assert shifts.min() >= lo and shifts.max() <= hi
        sur = np.empty((4, B, 2001))
        for p in range(4):
            for b in range(B):
                sur[p, b, :2000] = np.roll(m[:2000, iy[p]], shifts[p, b])
                sur[p, b, 2000] = sur[p, b, 0]
        null[lam] = _theta_of_surrogates(m, ix, iy, lam, th.pair_statistics(m, ix, iy, lam).s, None, sur)
    _check(res, m, ix, iy, null, B)
    one = nv.m4(m, ix, iy, np.random.default_rng(31), B=B, lams=[0.05])                # the first window alone
    assert np.array_equal(one[0.05].draws, res[0.05].draws)


def _iaaft_loop(y, g, n_sur, n_iter):
    """IAAFT written plainly: numpy transforms and a full sort in every iteration."""
    values, amp = np.sort(y), np.abs(np.fft.rfft(y))
    out = g.permuted(np.tile(y, (n_sur, 1)), axis=1)
    for k in range(n_sur):
        r = out[k]
        for _ in range(n_iter):
            f = np.fft.rfft(r)
            z = np.fft.irfft(amp * np.exp(1j * np.angle(f)), n=y.size)
            r = np.empty_like(z)
            r[np.argsort(z, kind="stable")] = values
        out[k] = r
    return out


def _spectrum_error(sur, y):
    a, b = np.abs(np.fft.rfft(sur, axis=-1))[..., 1:], np.abs(np.fft.rfft(y))[1:]
    return np.sqrt(((a - b) ** 2).sum(axis=-1) / (b ** 2).sum())


def test_iaaft_keeps_the_values_and_approximately_the_spectrum():
    m = _curves(seed=6)
    y = np.ascontiguousarray(m[:2000, 1])
    sur = nv.iaaft(y, np.random.default_rng(1), 5, max_iter=40)
    assert sur.shape == (5, 2000)
    assert np.array_equal(np.sort(sur, axis=1), np.tile(np.sort(y), (5, 1)))    # the amplitude distribution, exactly
    start = nv.iaaft(y, np.random.default_rng(1), 5, max_iter=0)                # the random shuffles
    one = nv.iaaft(y, np.random.default_rng(1), 5, max_iter=1)
    assert np.array_equal(np.sort(start, axis=1), np.sort(sur, axis=1))
    e0, e1, e40 = _spectrum_error(start, y), _spectrum_error(one, y), _spectrum_error(sur, y)
    assert np.all(e40 < 0.05) and np.all(e40 < e1) and np.all(e1 < e0) and np.all(e0 > 0.5)
    assert not np.allclose(sur[0], sur[1]) and not np.allclose(sur[0], y)
    # against the plain loop: a smooth curve and white noise (far from sorted at every iteration)
    for series, n_iter in ((y, 9), (np.random.default_rng(2).normal(size=300), 12)):
        got = nv.iaaft(series, np.random.default_rng(4), 3, max_iter=n_iter)
        assert np.allclose(got, _iaaft_loop(series, np.random.default_rng(4), 3, n_iter), rtol=0, atol=1e-9)
    # a short series reaches a fixed point: more iterations change nothing
    short = np.random.default_rng(3).normal(size=24)
    a = nv.iaaft(short, np.random.default_rng(5), 6, max_iter=400)
    assert np.array_equal(a, nv.iaaft(short, np.random.default_rng(5), 6, max_iter=800))
    assert np.allclose(a, _iaaft_loop(short, np.random.default_rng(5), 6, 400), rtol=0, atol=1e-9)
    with pytest.raises(ValueError):
        nv.iaaft(np.zeros((2, 5)), np.random.default_rng(0), 2)
    # the rank step: an insertion sort from any order, with and without the Shell sort that takes over
    g = np.random.default_rng(6)
    z, vals = g.normal(size=(4, 500)), np.sort(g.normal(size=500))
    start = np.array([g.permutation(500) for _ in range(4)])
    want = np.argsort(z, axis=1)
    for budget in (0, 3, 500 * 500):
        order, out, changed = start.copy(), np.empty_like(z), np.zeros(4, dtype=bool)
        nv._rank_remap(z, order, vals, budget, out, changed)
        assert np.array_equal(order, want) and changed.all()
        assert np.array_equal(np.take_along_axis(out, want, axis=1), np.tile(vals, (4, 1)))
    nv._rank_remap(z, order, vals, 3, out, changed)                             # the order is already that of z
    assert not changed.any() and np.array_equal(order, want)


def test_m5_against_an_explicit_loop():
    m = _curves()
    ix, iy = np.array([0, 2, 1]), np.array([1, 3, 0])
    B, n_iter = 5, 6
    res = nv.m5(m, ix, iy, np.random.default_rng(41), B=B, max_iter=n_iter)
    g = np.random.default_rng(41)
    sur = np.empty((3, B, 2001))
    for p in range(3):                               # pair by pair, the windows share the surrogates
        sur[p, :, :2000] = _iaaft_loop(np.ascontiguousarray(m[:2000, iy[p]]), g, B, n_iter)
    sur[:, :, 2000] = sur[:, :, 0]
    null = {lam: _theta_of_surrogates(m, ix, iy, lam, th.pair_statistics(m, ix, iy, lam).s, None, sur)
            for lam in LAMS}
    _check(res, m, ix, iy, null, B)
    assert nv.IAAFT_MAX_ITER == 100


def test_zero_phase_surrogates_keep_amplitudes_and_cross_phase():
    g = np.random.default_rng(9)
    n, n_pairs, B = 64, 3, 4
    x = gaussian_filter1d(g.normal(size=(n_pairs, n)), 2.0, axis=1) + 3.0
    y = gaussian_filter1d(g.normal(size=(n_pairs, n)), 2.0, axis=1) - 1.0
    phase = g.random((n_pairs, B, n // 2 + 1))
    sx, sy = nv.zero_phase_surrogates(x, y, phase)
    assert sx.shape == sy.shape == (n_pairs, B, n)
    fx, fy = np.fft.rfft(x - x.mean(axis=1, keepdims=True)), np.fft.rfft(y - y.mean(axis=1, keepdims=True))
    gx, gy = np.fft.rfft(sx), np.fft.rfft(sy)
    assert np.allclose(sx.mean(axis=2), x.mean(axis=1)[:, None])
    assert np.allclose(sy.mean(axis=2), y.mean(axis=1)[:, None])
    assert np.allclose(np.abs(gx)[..., 1:], np.abs(fx)[:, None, 1:], atol=1e-10)     # both amplitude spectra
    assert np.allclose(np.abs(gy)[..., 1:], np.abs(fy)[:, None, 1:], atol=1e-10)
    cross = (gx * np.conj(gy))[..., 1:]
    want = (fx * np.conj(fy)).real[:, None, 1:]
    assert np.allclose(cross.imag, 0.0, atol=1e-9)                                    # cross-phase 0 or pi
    assert np.array_equal(np.sign(cross.real), np.broadcast_to(np.sign(want), cross.shape))
    assert np.allclose(np.abs(cross.real), np.abs(fx * fy)[:, None, 1:], atol=1e-9)
    # one surrogate written frequency by frequency
    p, b = 1, 2
    cx, cy = np.zeros(n // 2 + 1, complex), np.zeros(n // 2 + 1, complex)
    for f in range(1, n // 2 + 1):
        e = np.exp(2j * np.pi * phase[p, b, f]) if f < n // 2 else (1.0 if phase[p, b, f] < 0.5 else -1.0)
        cx[f] = abs(fx[p, f]) * e
        cy[f] = abs(fy[p, f]) * e * (-1.0 if (fx[p, f] * np.conj(fy[p, f])).real < 0 else 1.0)
    assert np.allclose(sx[p, b], np.fft.irfft(cx, n=n) + x[p].mean(), atol=1e-10)
    assert np.allclose(sy[p, b], np.fft.irfft(cy, n=n) + y[p].mean(), atol=1e-10)
    # a pair of identical series stays identical; a mirrored pair stays mirrored
    sx, sy = nv.zero_phase_surrogates(x, np.c_[x[0], -x[1], x[2]].T, phase)
    assert np.allclose(sy[0], sx[0], atol=1e-9) and np.allclose(sy[1] + sx[1], 0.0, atol=1e-9)


def test_m5z_against_an_explicit_loop():
    m = _curves()
    ix, iy = np.array([0, 2, 1]), np.array([1, 3, 0])
    B = 5
    res = nv.m5z(m, ix, iy, np.random.default_rng(51), B=B)
    g = np.random.default_rng(51)
    xs, ys = np.empty((3, B, 2001)), np.empty((3, B, 2001))
    for p in range(3):                               # rng.random((B, 1001)) pair by pair
        phase = g.random((1, B, 1001))
        a, b = nv.zero_phase_surrogates(m[:2000, ix[p]][None], m[:2000, iy[p]][None], phase)
        xs[p, :, :2000], ys[p, :, :2000] = a[0], b[0]
    xs[:, :, 2000], ys[:, :, 2000] = xs[:, :, 0], ys[:, :, 0]
    null = {lam: _theta_of_surrogates(m, ix, iy, lam, th.pair_statistics(m, ix, iy, lam).s, xs, ys) for lam in LAMS}
    _check(res, m, ix, iy, null, B)


def test_surrogate_methods_take_the_orientation_and_are_deterministic():
    m = _curves()
    ix, iy = np.array([0, 2, 1]), np.array([1, 3, 0])
    for fn in (nv.m4, nv.m5, nv.m5z):
        a = fn(m, ix, iy, np.random.default_rng(1), B=4)
        b = fn(m, ix, iy, np.random.default_rng(1), B=4)
        c = fn(m, ix, iy, np.random.default_rng(2), B=4)
        flipped = fn(m, ix, iy, np.random.default_rng(1), B=4, s={lam: -a[lam].s for lam in LAMS})
        assert sorted(a) == list(LAMS)
        for lam in LAMS:
            assert np.array_equal(a[lam].draws, b[lam].draws) and not np.array_equal(a[lam].draws, c[lam].draws)
            assert np.array_equal(flipped[lam].draws, -a[lam].draws) and np.array_equal(flipped[lam].p, a[lam].p)
            assert a[lam].draws.shape == (3, 4) and np.allclose(a[lam].p * 5, np.round(a[lam].p * 5))
    one = nv.m5z(m, ix, iy, np.random.default_rng(1), B=1)[0.1]
    assert one.draws.shape == (3, 1) and np.isnan(one.variance).all()
    with pytest.raises(ValueError):
        nv.m4(m[:5], ix, iy, np.random.default_rng(1), B=2)
    with pytest.raises(ValueError):
        nv.m4(m, ix, np.array([1, 3, 9]), np.random.default_rng(1), B=2)


# ----------------------------------------------------------------------------
# M6
# ----------------------------------------------------------------------------


def test_m6_against_an_explicit_loop_over_weight_draws():
    u, donor, _, X = _data()
    run = cv.Run(u, donor)
    B = 9
    landmark = np.array([True, False, True])
    res = nv.m6(run, X, IX, IY, np.random.default_rng(61), B=B, spearman=landmark)
    full = run.fit(X)
    rows = np.flatnonzero(np.isfinite(u))
    g = np.random.default_rng(61)
    curves = []
    for _ in range(B):                               # Poisson(1) weights of the run's cells, the ordering fixed
        w = np.zeros(u.size)
        w[rows] = g.poisson(1.0, rows.size)
        curves.append(cv.Run(u, donor, weights=w).fit(X).m)
    for lam in LAMS:
        obs = th.pair_statistics(full.m, IX, IY, lam, spearman=landmark)
        st = [th.pair_statistics(m, IX, IY, lam, s=obs.s, spearman=landmark) for m in curves]
        for got, name in ((res.theta_p[lam], "theta_p"), (res.theta_s[lam], "theta_s")):
            draws = np.array([getattr(x, name) for x in st]).T
            assert np.allclose(got.estimate, getattr(obs, name), equal_nan=True, atol=1e-12)
            assert np.allclose(got.draws, draws, equal_nan=True, rtol=0, atol=1e-10)
            keep = landmark if name == "theta_s" else np.ones(3, bool)
            assert np.allclose(got.lower[keep], np.percentile(draws[keep], 2.5, axis=1), atol=1e-10)
            assert np.allclose(got.upper[keep], np.percentile(draws[keep], 97.5, axis=1), atol=1e-10)
            assert np.allclose(got.variance[keep], draws[keep].var(axis=1, ddof=1))
            assert list(got.n_draws[keep]) == [B] * keep.sum()
        assert np.isnan(res.theta_s[lam].estimate[1]) and np.isnan(res.theta_s[lam].lower[1])
        assert res.theta_s[lam].n_draws[1] == 0 and np.array_equal(res.s[lam], obs.s)
    q = np.array([cv.half_rise_position(m) for m in curves]).T                 # (genes, B)
    dh = q[IY] - q[IX]
    q0 = cv.half_rise_position(full.m)
    assert np.allclose(res.delta_half.estimate, q0[IY] - q0[IX], equal_nan=True)
    assert np.allclose(res.delta_half.draws, dh, equal_nan=True)
    ok = np.isfinite(dh).all(axis=1)
    assert ok.any()
    assert np.allclose(res.delta_half.lower[ok], np.percentile(dh[ok], 2.5, axis=1))
    assert np.allclose(res.delta_half.upper[ok], np.percentile(dh[ok], 97.5, axis=1))
    assert res.level == 0.95
    # the weights are redrawn, not the ordering: deterministic given the generator, another level is narrower
    again = nv.m6(run, sp.csr_matrix(X), IX, IY, np.random.default_rng(61), B=B, fit=full, level=0.5)
    assert np.allclose(again.theta_p[0.1].draws, res.theta_p[0.1].draws, atol=1e-10)
    assert np.all(again.theta_p[0.1].upper - again.theta_p[0.1].lower < res.theta_p[0.1].upper - res.theta_p[0.1].lower)
    assert np.isfinite(again.theta_s[0.1].draws).all()                          # theta_S for every pair by default


# ----------------------------------------------------------------------------
# M13
# ----------------------------------------------------------------------------


def test_leap_lags_round_half_up():
    for n in (250, 3000, 37, 7919):
        for lam in LAMS:
            want = [int(Decimal(i * n).scaleb(-2).quantize(Decimal(1), rounding=ROUND_HALF_UP))
                    for i in range(int(round(100 * lam)) + 1)]
            assert list(nv.leap_lags(n, lam)) == want
    assert list(nv.leap_lags(250, 0.05)) == [0, 3, 5, 8, 10, 13]                # 2.5 -> 3, 7.5 -> 8, 12.5 -> 13
    assert list(nv.leap_lags(3000, 0.05)) == [0, 30, 60, 90, 120, 150]


def test_m13_against_a_slow_loop():
    u, donor, _, X = _data(n=257)
    X = np.c_[X, np.zeros(u.size)]                                              # a gene without expression
    ix, iy = np.array([0, 2, 4, 3, 6]), np.array([1, 0, 0, 5, 1])
    B = 6
    res = nv.m13(u, X, ix, iy, np.random.default_rng(71), B=B)
    rows = np.flatnonzero(np.isfinite(u))
    order = rows[np.argsort(u[rows], kind="stable")]
    n = order.size
    assert n == 250
    g = np.random.default_rng(71)
    perms = [np.arange(n)] + [g.permutation(n) for _ in range(B)]
    stat = {lam: np.empty((ix.size, B + 1)) for lam in LAMS}
    lag_at = {lam: np.empty(ix.size, dtype=int) for lam in LAMS}
    for p in range(ix.size):
        x = X[order, ix[p]]
        for d, perm in enumerate(perms):
            y = X[order, iy[p]][perm]                # the target's values permuted over the cells
            for lam in LAMS:
                lags = nv.leap_lags(n, lam)
                if x.std() == 0:
                    stat[lam][p, d] = np.nan
                    continue
                r = [stats.pearsonr(x[:n - lag], y[lag:])[0] for lag in lags]
                stat[lam][p, d] = max(r)
                if d == 0:
                    lag_at[lam][p] = lags[int(np.argmax(r))]
    for lam in LAMS:
        w = res[lam]
        assert np.array_equal(w.lags, nv.leap_lags(n, lam))
        assert np.allclose(w.estimate, stat[lam][:, 0], equal_nan=True, rtol=0, atol=1e-11)
        assert np.allclose(w.draws, stat[lam][:, 1:], equal_nan=True, rtol=0, atol=1e-11)
        assert np.array_equal(w.lag[:4], lag_at[lam][:4]) and w.lag[4] == -1
        want = (1 + (stat[lam][:4, 1:] >= stat[lam][:4, :1]).sum(axis=1)) / (B + 1)       # one-sided
        assert np.array_equal(w.p[:4], want) and np.isnan(w.p[4]) and np.isnan(w.estimate[4])
        assert list(w.n_draws) == [B, B, B, B, 0]
    # nested lag sets: the statistic grows with the window
    assert np.all(res[0.05].estimate[:4] <= res[0.1].estimate[:4]) and np.all(res[0.1].draws[:4] <= res[0.2].draws[:4])
    # ties of u go by cell position; a sparse matrix gives the same
    tied = np.round(u, 1)
    a = nv.m13(tied, X, ix[:4], iy[:4], np.random.default_rng(1), B=3)
    order = rows[np.lexsort((rows, tied[rows]))]
    x, y = X[order, 0], X[order, 1]
    want = max(stats.pearsonr(x[:n - lag], y[lag:])[0] for lag in nv.leap_lags(n, 0.05))
    assert np.isclose(a[0.05].estimate[0], want)
    b = nv.m13(tied, sp.csr_matrix(X), ix[:4], iy[:4], np.random.default_rng(1), B=3)
    assert np.array_equal(a[0.2].draws, b[0.2].draws)
    with pytest.raises(ValueError):
        nv.m13(np.full(u.size, np.nan), X, ix, iy, np.random.default_rng(1), B=2)


# ----------------------------------------------------------------------------
# Determinism
# ----------------------------------------------------------------------------


def test_methods_on_cells_are_deterministic_given_the_generator():
    u, donor, _, X = _data(n=300)
    run = cv.Run(u, donor)
    t = np.where(np.isfinite(u), u ** 2, np.nan)

    def all_draws(seed):
        g = np.random.default_rng(seed)
        a = nv.m1(t, X, IX, IY, g, B=5)
        b = nv.m2(t, X, IX, IY, g, B=5)
        c = nv.m3(run, X, IX, IY, g, B=5)
        d = nv.m6(run, X, IX, IY, g, B=5, spearman=False)
        e = nv.m13(u, X, IX, IY, g, B=5)
        return [a.draws, b.draws, c.windows[0.1].draws, c.acf[:, :3], d.theta_p[0.2].draws, e[0.05].draws]

    first, second, other = all_draws(5), all_draws(5), all_draws(6)
    for x, y, z in zip(first, second, other):
        assert np.array_equal(x, y, equal_nan=True) and not np.array_equal(x, z, equal_nan=True)
    d = nv.m6(run, X, IX, IY, np.random.default_rng(5), B=3, spearman=False)
    assert np.isnan(d.theta_s[0.1].draws).all() and np.isfinite(d.theta_p[0.1].draws).all()
    # a single draw and a single window
    one = nv.m3(run, X, IX, IY, np.random.default_rng(5), B=1, lams=[0.2])
    assert list(one.windows) == [0.2] and one.windows[0.2].draws.shape == (3, 1) and one.n_acf == 1
    with pytest.raises(ValueError):
        nv.m3(run, X, np.array([], dtype=int), np.array([], dtype=int), np.random.default_rng(5), B=2)
    with pytest.raises(ValueError):
        nv.m3(run, X[:-1], IX, IY, np.random.default_rng(5), B=2)


def test_a_gene_without_variation_gives_undefined_results_and_no_warning():
    u, donor, _, X = _data(n=300)
    X = X.copy()
    X[:, 1] = 0.0                                                               # the target of the first pair
    run = cv.Run(u, donor)
    ix, iy = np.array([0, 2]), np.array([1, 0])
    g = np.random.default_rng(9)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = nv.m3(run, X, ix, iy, g, B=3)
        b = nv.m6(run, X, ix, iy, g, B=3)
        m = run.fit(X).m
        tests = [a.windows] + [fn(m, ix, iy, g, B=3) for fn in (nv.m4, nv.m5, nv.m5z)]
    for t in tests:
        for lam in LAMS:
            assert np.isnan(t[lam].estimate[0]) and np.isnan(t[lam].p[0]) and np.isnan(t[lam].variance[0])
            assert list(t[lam].n_draws) == [0, 3] and np.isfinite(t[lam].p[1]) and np.isfinite(t[lam].variance[1])
    assert np.isnan(a.acf[:, 1]).all() and np.isfinite(a.acf[:, [0, 2]]).all()
    for part in (b.theta_p[0.1], b.theta_s[0.1], b.delta_half):
        assert np.isnan(part.estimate[0]) and np.isnan(part.lower[0]) and np.isnan(part.upper[0])
        assert part.n_draws[0] == 0
    assert np.isfinite(b.theta_p[0.1].lower[1]) and b.theta_p[0.1].lower[1] <= b.theta_p[0.1].upper[1]
