"""Tests of the Monte Carlo intervals of ``shared.mc_interval`` (``sagmb.sim.intervals``).

* Clopper-Pearson by Beta quantiles, lower limit 0 at x = 0 and upper limit 1 at x = n, non-integer arguments;
* the largest-passing and smallest-vetoing count tables against a direct scan of every count;
* the reference arithmetic of the key (2 / 7 / 25 / 58 / 126 / 196, n >= 325, P(calibrated | 0.05), the n = 20
  intervals, 5 events, n >= 146) and the df factors of exception (3);
* Korn-Graubard: the R_+ rules (empty replicates, N = 0, R_+ < 2, p_hat 0 or 1), the variance factor, the cap at N,
  the df correction with the uncorrected interval kept, and the array form against the scalar one;
* the mean and RMSE intervals, and half-up decimal rounding of unrounded values with its inverse interval.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_intervals.py``
"""
from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

from sagmb.sim import intervals as I


def r3(x) -> str:
    return str(I.round_half_up(x, "0.001"))


# ----------------------------------------------------------------------------- Clopper-Pearson
def test_clopper_pearson_by_beta_quantiles():
    for x, n in ((3, 20), (58, 1000), (196, 3000), (1, 2)):
        lo, up = I.clopper_pearson(x, n)
        assert lo == pytest.approx(stats.beta.ppf(0.025, x, n - x + 1), rel=1e-12)
        assert up == pytest.approx(stats.beta.ppf(0.975, x + 1, n - x), rel=1e-12)
    assert I.clopper_pearson(0, 20)[0] == 0.0 and I.clopper_pearson(20, 20)[1] == 1.0
    assert (r3(I.clopper_pearson(0, 20)[1]), r3(I.clopper_pearson(1, 20)[0]), r3(I.clopper_pearson(1, 20)[1])) == \
        ("0.168", "0.001", "0.249")                            # the n = 20 intervals of the key
    lo, up = I.clopper_pearson(7, 30)
    lo2, up2 = I.clopper_pearson(23, 30)
    assert lo == pytest.approx(1 - up2, abs=1e-14) and up == pytest.approx(1 - lo2, abs=1e-14)


def test_clopper_pearson_non_integer_and_arrays():
    lo, up = I.clopper_pearson(2.7, 27.0)                      # Korn-Graubard x_eff, n_eff
    assert lo == pytest.approx(stats.beta.ppf(0.025, 2.7, 25.3), rel=1e-12)
    assert up == pytest.approx(stats.beta.ppf(0.975, 3.7, 24.3), rel=1e-12)
    xs = np.array([0, 5, 10])
    lo, up = I.clopper_pearson(xs, 10)
    assert lo[0] == 0.0 and up[-1] == 1.0 and np.all(np.diff(lo) > 0) and np.all(np.diff(up) > 0)
    assert isinstance(I.clopper_pearson(5, 10)[0], float)
    assert I.clopper_pearson(19, 20, level=0.90)[0] > I.clopper_pearson(19, 20)[0]
    for bad in ((0, 0), (3, 2), (-1, 5), (math.nan, 5)):
        with pytest.raises(ValueError):
            I.clopper_pearson(*bad)


# ----------------------------------------------------------------------------- count tables
def _scan(n: int, t: float) -> tuple[int, int]:
    if n == 0:
        return -1, 1
    lo, up = I.clopper_pearson(np.arange(n + 1), n)
    passing = np.flatnonzero(up <= t)
    veto = np.flatnonzero(lo > t)
    return (int(passing.max()) if passing.size else -1), (int(veto.min()) if veto.size else n + 1)


@pytest.mark.parametrize("t", [0.075, 0.05, 0.025, 0.0375])
def test_count_tables_match_a_direct_scan(t):
    ns = np.arange(0, 401)
    xmax, xmin = I.passing_table(400, t), I.vetoing_table(400, t)
    assert xmax.shape == xmin.shape == ns.shape
    for n in ns:
        assert (xmax[n], xmin[n]) == _scan(int(n), t), n
    assert I.max_passing_count(357, t) == xmax[357] and I.min_vetoing_count(357, t) == xmin[357]
    assert isinstance(I.max_passing_count(357, t), int)


def test_count_tables_reference_arithmetic():
    ns = [100, 200, 500, 1000, 2000, 3000]
    assert [I.max_passing_count(n, 0.075) for n in ns] == [2, 7, 25, 58, 126, 196]
    assert list(I.max_passing_count(np.array(ns), 0.075)) == [2, 7, 25, 58, 126, 196]
    assert I.min_vetoing_count(20, 0.075) == 5                 # 'anti-conservative' at n = 20
    assert I.min_vetoing_count(1085, 0.075) == 100             # a veto at 100 of 1,085 ...
    assert I.clopper_pearson(99, 1085)[0] <= 0.075 < I.clopper_pearson(100, 1085)[0]
    assert I.max_passing_count(47, 0.075) == -1 and I.max_passing_count(48, 0.075) == 0
    assert I.min_vetoing_count(1, 0.075) == 2                  # no count of 1 vetoes
    assert I.max_passing_count(0, 0.075) == -1 and I.min_vetoing_count(0, 0.075) == 1
    assert I.max_passing_count(10, 1.0) == 10                  # the upper limit 1 at x = n passes a bound of 1
    with pytest.raises(ValueError):
        I.max_passing_count(2.5, 0.075)
    with pytest.raises(ValueError):
        I.min_vetoing_count(-1, 0.075)


def test_conservative_and_band_reference_arithmetic():
    first_cons = next(n for n in range(1, 400) if I.clopper_pearson(0, n)[1] < 0.025)
    assert first_cons == 146                                   # 'conservative' at 0 events needs n >= 146

    def band_holds(n):
        lo, up = I.clopper_pearson(np.arange(n + 1), n)
        return bool(np.any((lo >= 0.025) & (up <= 0.075)))
    assert not band_holds(324) and band_holds(325)             # an interval inside the band only for n >= 325


def test_bradley_probabilities():
    band = (0.025, 0.075)
    got = [r3(I.bradley_probabilities(n, 0.05, band)["calibrated"]) for n in (300, 400, 500, 800, 1000, 1500, 2000)]
    assert got == ["0.000", "0.177", "0.374", "0.776", "0.875", "0.977", "0.996"]
    p = I.bradley_probabilities(1000, 0.05, band)
    assert sum(p.values()) == pytest.approx(1.0, abs=1e-12)
    assert r3(p["unclear"]) == "0.125"                         # 0.125 'unclear' per cell at R = 1,000
    q = I.bradley_probabilities(200, 0.15, band)
    assert q["anti-conservative"] > 0.9 and q["calibrated"] == 0.0
    with pytest.raises(ValueError):
        I.bradley_probabilities(0, 0.05, band)


# ----------------------------------------------------------------------------- Korn-Graubard
def test_kg_df_factor():
    assert [r3(I.kg_df_factor(c)) for c in (20, 17, 10, 6, 5, 250, 200)] == \
        ["0.877", "0.855", "0.751", "0.581", "0.498", "0.990", "0.988"]
    z, t = stats.norm.ppf(0.975), stats.t.ppf(0.975, 19)
    assert I.kg_df_factor(20) == pytest.approx((z / t) ** 2, rel=1e-14)
    assert np.allclose(I.kg_df_factor(np.array([5, 20])), [I.kg_df_factor(5), I.kg_df_factor(20)])
    for bad in (1, 0):
        with pytest.raises(ValueError):
            I.kg_df_factor(bad)


def test_korn_graubard_variance_and_empty_replicates():
    r = I.korn_graubard([0, 1, 2, 0], [10, 10, 10, 0])
    assert (r.n_tests, r.events, r.clusters, r.rate) == (30, 3, 3, 0.1)       # the empty replicate is not in R_+
    v = 3 / 2 * (1 + 0 + 1) / 30 ** 2                                         # R_+/(R_+ - 1), not 4/3
    assert r.n_eff == pytest.approx(0.1 * 0.9 / v) and r.n_eff == pytest.approx(27.0)
    assert r.x_eff == pytest.approx(2.7) and r.design_effect == pytest.approx(30 / 27)
    assert (r.lower, r.upper) == pytest.approx(I.clopper_pearson(2.7, 27.0))
    assert r.has_interval and r.reason == "" and r.df_factor == 1.0
    assert (r.n_eff_uncorrected, r.lower_uncorrected) == (r.n_eff, r.lower)


def test_korn_graubard_r_plus_rules():
    r = I.korn_graubard([0, 0, 0], [10, 10, 0])                # p_hat = 0: n_eff = min(N, R_+)
    assert r.n_eff == 2.0 and r.lower == 0.0 and r.upper == pytest.approx(1 - 0.025 ** 0.5)
    r = I.korn_graubard([10, 10, 10], [10, 10, 10])            # p_hat = 1
    assert r.n_eff == 3.0 and r.upper == 1.0 and r.lower == pytest.approx(0.025 ** (1 / 3))
    r = I.korn_graubard([3, 0], [5, 0])                        # one replicate with a test: no interval
    assert not r.has_interval and r.rate == 0.6 and r.clusters == 1 and "R_+ = 1" in r.reason
    assert r.lower is None and r.upper is None and r.n_eff is None and r.design_effect is None
    r = I.korn_graubard([1, 1], [1, 1])                        # p_hat = 1 with R_+ = 2: an interval
    assert r.has_interval and r.n_eff == 2.0
    r = I.korn_graubard([0, 0], [0, 0])                        # N = 0
    assert not r.has_interval and r.rate is None and r.reason == "no tests (N = 0)"
    r = I.korn_graubard([3] * 20, [40] * 20)                   # equal rates: v_hat = 0, n_eff = N
    assert r.n_eff == 800.0 and r.design_effect == 1.0
    r = I.korn_graubard([2, 2, 2, 3], [40, 40, 40, 40])        # under-dispersed: capped at N
    assert r.n_eff == 160.0
    for bad in (([1, 2], [1]), ([3], [2]), ([-1], [2]), ([0.5], [2])):
        with pytest.raises(ValueError):
            I.korn_graubard(*bad)


def test_korn_graubard_df_correction():
    x, m = [0, 1, 2, 3, 1] * 4, [10] * 20                      # C = 20 clusters
    plain = I.korn_graubard(x, m)
    corr = I.korn_graubard(x, m, df_correction=True)
    assert corr.df_factor == pytest.approx(I.kg_df_factor(20))
    assert corr.n_eff == pytest.approx(plain.n_eff * I.kg_df_factor(20))
    assert corr.x_eff == pytest.approx(corr.rate * corr.n_eff)
    assert (corr.lower, corr.upper) == pytest.approx(I.clopper_pearson(corr.x_eff, corr.n_eff))
    assert (corr.lower_uncorrected, corr.upper_uncorrected, corr.n_eff_uncorrected) == \
        (plain.lower, plain.upper, plain.n_eff)
    assert corr.lower < plain.lower and corr.upper > plain.upper
    assert corr.design_effect == plain.design_effect           # N / the uncorrected n_eff
    big = I.korn_graubard([1, 0, 2] * 10, [10] * 30, df_correction=True)
    assert big.df_factor == 1.0                                # C = 30: no correction


def test_kg_arrays_equal_the_scalar_rule():
    rng = np.random.default_rng(7)
    pools = []
    for _ in range(60):
        R = int(rng.integers(1, 8))
        m = rng.integers(0, 6, size=R)
        x = rng.binomial(m, rng.choice([0.0, 0.1, 0.5, 1.0]))
        pools.append((x, m))
    pools += [(np.array([0, 0]), np.array([0, 0])), (np.array([2, 0]), np.array([4, 0]))]
    N, X, Rp, S = [], [], [], []
    for x, m in pools:
        n = int(m.sum())
        p = x.sum() / n if n else 0.0
        used = m >= 1
        N.append(n), X.append(int(x.sum())), Rp.append(int(used.sum()))
        S.append(float(np.sum((x[used] - p * m[used]) ** 2)))
    for corr in (False, True):
        lo, up, ne = I.kg_limits(N, X, Rp, S, df_correction=corr)
        for i, (x, m) in enumerate(pools):
            r = I.korn_graubard(x, m, df_correction=corr)
            if r.has_interval:
                assert (lo[i], up[i], ne[i]) == pytest.approx((r.lower, r.upper, r.n_eff), rel=1e-12), i
            else:
                assert np.isnan(lo[i]) and np.isnan(up[i]) and np.isnan(ne[i]), i
    lo, up, ne = I.kg_limits(30, 3, 3, 2.0)
    assert isinstance(lo, float) and ne == pytest.approx(27.0)
    assert math.isnan(I.kg_effective_size(10, 3, 1, 0.0))


# ----------------------------------------------------------------------------- means
def test_mean_and_rmse_intervals():
    v = [1.0, 2.0, 3.0, 4.0]
    mu, lo, up = I.mean_interval(v)
    half = 1.96 * np.std(v, ddof=1) / 2
    assert (mu, lo, up) == pytest.approx((2.5, 2.5 - half, 2.5 + half))
    e = [0.1, -0.1, 0.1, -0.1, 3.0]
    rmse, lo, up = I.rmse_interval(e)
    sq = np.square(e)
    m, s = sq.mean(), sq.std(ddof=1)
    assert rmse == pytest.approx(math.sqrt(m)) and up == pytest.approx(math.sqrt(m + 1.96 * s / math.sqrt(5)))
    assert lo == 0.0                                           # the MSE lower limit is floored at 0
    with pytest.raises(ValueError):
        I.mean_interval([1.0])


# ----------------------------------------------------------------------------- half-up rounding
@pytest.mark.parametrize("value, res, expected", [
    (0.125, "0.01", "0.13"), (0.135, "0.01", "0.14"), (2.675, "0.01", "2.68"), (1.015, "0.01", "1.02"),
    (0.01546, "0.001", "0.015"), (0.4447, "0.01", "0.44"), (Fraction(31, 2000), "0.001", "0.016"),
    (Fraction(1, 8), "0.01", "0.13"), (Decimal("0.0155"), "0.001", "0.016"), ("0.0245", "0.001", "0.025"),
    (-0.125, "0.01", "-0.13"), (-0.004, "0.01", "0.00"), (1349.9, 100, "1300"), (1350, 100, "1400"),
    (0.8953, "0.01", "0.90"), (6.5007e-5, "1e-6", "0.000065"), (2061 / 3000, "0.001", "0.687"), (196, 1, "196"),
    (np.float64(0.375), "0.01", "0.38"), (np.int64(7), "0.1", "7.0"),
])
def test_round_half_up(value, res, expected):
    got = I.round_half_up(value, res)
    assert isinstance(got, Decimal) and got == Decimal(expected)


def test_round_half_up_is_not_round():
    assert round(0.125, 2) == 0.12 and I.round_half_up(0.125, "0.01") == Decimal("0.13")
    assert round(2.5) == 2 and I.round_half_up(2.5, 1) == Decimal(3)
    assert str(I.round_half_up(0.5, "0.01")) == "0.50"         # printed at the resolution's places
    for bad in (True, math.nan, math.inf, Decimal("NaN"), None):
        with pytest.raises((TypeError, ValueError)):
            I.round_half_up(bad, "0.01")
    for bad in (0, -0.01, "x", Fraction(1, 3)):
        with pytest.raises((ValueError, ArithmeticError)):
            I.round_half_up(0.5, bad)


def test_half_up_interval_inverts_rounding():
    for printed, res in (("0.19", "0.01"), ("0.006", "0.001"), ("1300", 100), ("0", "0.001"), ("-0.13", "0.01")):
        lo, hi, lo_closed, hi_closed = I.half_up_interval(printed, res)
        p, r = Decimal(printed), I.as_resolution(res)
        assert (Fraction(lo), Fraction(hi)) == (Fraction(p - r / 2), Fraction(p + r / 2))
        tiny = Fraction(1, 10 ** 12)
        assert (I.round_half_up(lo, res) == p) == lo_closed and (I.round_half_up(hi, res) == p) == hi_closed
        assert I.round_half_up(lo + tiny, res) == p and I.round_half_up(hi - tiny, res) == p
        assert I.round_half_up(lo - tiny, res) != p and I.round_half_up(hi + tiny, res) != p
    with pytest.raises(ValueError):
        I.half_up_interval("0.135", "0.01")                    # not a multiple of the resolution
