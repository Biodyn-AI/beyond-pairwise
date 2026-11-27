"""Tests of ``sagmb.assoc.decision``: order-statistic intervals, the two tests, SE^boot, Holm, outcomes, stability.

The stated equivalences of ``assoc.decision`` are checked by enumeration over random bootstrap samples; ranks and
claims against exact rational arithmetic; Holm against statsmodels and the step-down calls of ``cond.multiplicity``;
the stability range against Beta quantiles computed here.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from sagmb.assoc import decision as dc
from sagmb.cond import multiplicity

A = math.atanh(0.2)
SIZES = (500, 499, 480, 475, 39)


def _sample(rng, n, centre=None, scale=None):
    """A sample without ties at 0 or +-a, centred so that both outcomes of each test occur."""
    centre = rng.uniform(-0.35, 0.35) if centre is None else centre
    scale = rng.choice([0.02, 0.05, 0.1, 0.2]) if scale is None else scale
    return centre + scale * rng.standard_normal(n)


def test_constants_and_ranks():
    assert dc.ALPHA == 0.05 and dc.DELTA == 0.2 and dc.DELTAS == (0.1, 0.2, 0.3)
    assert dc.ranks(500) == (25, 12)
    for alpha in (0.05, 0.1, 0.01, 0.025):
        n = np.arange(0, 1203)
        k, k2 = dc.ranks(n, alpha)
        a = Fraction(str(alpha))
        assert [int(v) for v in k] == [math.floor(a * (i + 1)) for i in n]
        assert [int(v) for v in k2] == [math.floor(a * (i + 1) / 2) for i in n]
    with pytest.raises(ValueError):
        dc.ranks(500.0)


@pytest.mark.parametrize("n", SIZES + (19, 18))
def test_intervals_are_the_order_statistics(n):
    rng = np.random.default_rng(n)
    z = _sample(rng, n)
    s = sorted(z.tolist())
    k, k2 = math.floor(0.05 * (n + 1) + 1e-9), math.floor(0.05 * (n + 1) / 2 + 1e-9)
    lo90, hi90 = dc.interval_tost(z)
    lo95, hi95 = dc.interval_assoc(z)
    if k >= 1:
        assert (lo90, hi90) == (s[k - 1], s[n - k])            # z*_(k) and z*_(B'+1-k), ranks from 1
        assert dc.se_boot(z) == pytest.approx((s[n - k] - s[k - 1]) / (2 * 1.645), rel=1e-15)
    else:
        assert math.isnan(lo90) and math.isnan(hi90) and math.isnan(dc.se_boot(z))
    if k2 >= 1:
        assert (lo95, hi95) == (s[k2 - 1], s[n - k2])
    else:
        assert math.isnan(lo95) and math.isnan(hi95)
    if n == 500:
        assert (lo90, hi90, lo95, hi95) == (s[24], s[475], s[11], s[488])


@pytest.mark.parametrize("n", SIZES)
def test_stated_equivalences_by_enumeration(n):
    """p_E <= alpha exactly when the (1 - 2 alpha) interval lies inside (-a, a); p_A <= alpha exactly when the
    (1 - alpha) interval excludes 0 (no ties)."""
    rng = np.random.default_rng(100 + n)
    seen = set()
    for i in range(1500):
        if i % 3 == 0:                       # put the deciding tail count next to its boundary
            z = np.abs(_sample(rng, n, 0.0, 0.01))
            c = int(rng.integers(0, 2 * math.floor(0.05 * (n + 1)) + 2))
            idx = rng.permutation(n)[:c]
            z[idx] = rng.choice([-1.0, 1.0]) * (A + 0.01 + np.abs(_sample(rng, c, 0.0, 0.01))) if i % 2 else -z[idx]
        else:
            z = _sample(rng, n)
        pe, pa = dc.p_equiv(z), dc.p_assoc(z)
        lo90, hi90 = dc.interval_tost(z)
        lo95, hi95 = dc.interval_assoc(z)
        inside = bool(-A < lo90 and hi90 < A)
        excludes = bool(lo95 > 0 or hi95 < 0)
        assert bool(dc.leq(pe, 0.05)) == inside
        assert bool(dc.leq(pa, 0.05)) == excludes
        s = dc.summarise(z)
        assert s.claim_equiv() == inside and s.claim_assoc() == excludes
        seen.add((inside, excludes))
    assert len(seen) >= 3                    # both outcomes of both tests occurred


def test_p_values_against_counting_loops():
    rng = np.random.default_rng(3)
    for n in (500, 480, 39, 7):
        for _ in range(40):
            z = _sample(rng, n)
            b_minus = sum(1 for v in z if v <= 0)
            b_plus = sum(1 for v in z if v >= 0)
            assert dc.p_assoc(z) == min(1.0, 2 * (1 + min(b_minus, b_plus)) / (n + 1))
            for delta in (0.1, 0.2, 0.3):
                a = math.atanh(delta)
                c = max(sum(1 for v in z if v <= -a), sum(1 for v in z if v >= a))
                assert dc.p_equiv(z, delta) == (1 + c) / (n + 1)
    z = np.abs(_sample(rng, 500, 0.5, 0.01))                 # all positive: b_- = 0
    assert dc.p_assoc(z) == 2 / 501 and dc.p_equiv(z) == 1.0
    assert dc.p_assoc(np.array([0.0, 0.0, 1.0])) == 1.0      # a tie at 0 counts in both tails; the cap at 1
    assert dc.tail_counts(np.array([-A, A, 0.0, np.nan])) == (3, 2, 1)


def test_claims_agree_with_exact_rational_comparison():
    alpha = Fraction(1, 20)
    for n in range(1, 520):
        c = np.arange(0, n + 1)
        pe, pa = dc.p_equiv_from_count(c, n), dc.p_assoc_from_count(c, n)
        for level, lf in ((0.05, alpha), (0.05 / 3, alpha / 3)):
            assert list(dc.leq(pe, level)) == [Fraction(1 + int(i), n + 1) <= lf for i in c]
            assert list(dc.leq(pa, level)) == [min(Fraction(1), Fraction(2 * (1 + int(i)), n + 1)) <= lf for i in c]
        for mult in (2, 3):                                  # the Holm steps of a family of three
            assert list(dc.leq(np.minimum(1.0, mult * pe), 0.05)) == \
                [min(Fraction(1), mult * Fraction(1 + int(i), n + 1)) <= alpha for i in c]
    assert dc.leq(3 * (8 / 480), 0.05) and dc.leq(8 / 480, 0.05 / 3)       # 1/60 against alpha / 3 is a claim


def test_batch_with_left_out_replicates_matches_the_kept_values():
    rng = np.random.default_rng(5)
    z = np.stack([_sample(rng, 500) for _ in range(12)])
    z[rng.random(z.shape) < 0.04] = np.nan
    z[0, :] = np.nan                                          # nothing kept
    z[1, 30:] = np.nan                                        # 30 kept: a 90% interval but no 95% interval
    s = dc.summarise(z)
    truth = rng.uniform(-0.3, 0.3, size=12)
    cov = s.covered(truth)
    for i in range(12):
        kept = z[i][~np.isnan(z[i])]
        one = dc.summarise(kept)
        assert s.n_kept[i] == one.n_kept == kept.size == dc.n_kept(z)[i]
        for name in ("z_lo95", "z_hi95", "z_lo90", "z_hi90", "p_assoc", "se_boot"):
            np.testing.assert_equal(getattr(s, name)[i], getattr(one, name))
        np.testing.assert_array_equal(s.p_equiv[i], one.p_equiv)
        assert s.p_equiv_at(0.3)[i] == dc.p_equiv(kept, 0.3) if kept.size else s.p_equiv_at(0.3)[i] == 1.0
        assert bool(cov[i]) == one.covered(truth[i])
        np.testing.assert_equal(np.tanh(s.z_lo95[i]), s.lo95[i])
        np.testing.assert_equal(np.tanh(s.z_hi90[i]), s.hi90[i])
    assert s.p_assoc[0] == 1.0 and np.isnan(s.z_lo90[0]) and not cov[0]
    assert np.isnan(s.z_lo95[1]) and np.isfinite(s.z_lo90[1]) and not cov[1]
    np.testing.assert_array_equal(dc.interval_assoc(z)[0], s.z_lo95)
    np.testing.assert_array_equal(dc.interval_tost(z)[1], s.z_hi90)
    np.testing.assert_array_equal(dc.se_boot(z), s.se_boot)


def test_covered_is_the_closed_interval_and_claims_at_two_levels():
    z = np.linspace(-0.05, 0.05, 500)
    s = dc.summarise(z)
    assert s.covered(s.z_lo95) and s.covered(s.z_hi95) and s.covered(0.0)
    assert not s.covered(np.nextafter(s.z_hi95, 1.0)) and not s.covered(np.nextafter(s.z_lo95, -1.0))
    assert s.claim_equiv(0.2) and s.claim_equiv(0.2, 0.05 / 3) and not s.claim_assoc()
    with pytest.raises(ValueError):
        s.p_equiv_at(0.25)
    # 8 values beyond a among 480 kept, the rest inside: p_E = 9 / 481 > alpha / 3 and <= alpha
    z = np.concatenate([np.full(8, A + 0.1), np.linspace(-0.05, 0.05, 472)])
    s = dc.summarise(z)
    assert s.claim_equiv() and not s.claim_equiv(level=0.05 / 3)
    z[7] = 0.0                                                # 7 beyond: p_E = 8 / 481 <= alpha / 3
    assert dc.summarise(z).claim_equiv(level=0.05 / 3)


def test_holm_against_statsmodels_and_the_step_down_calls():
    rng = np.random.default_rng(11)
    for _ in range(120):
        m = int(rng.integers(1, 7))
        p = np.round(rng.uniform(0, 0.12, size=m), 2) if rng.random() < 0.5 else rng.uniform(size=m)
        adj = dc.holm_adjust(p)
        np.testing.assert_allclose(adj, multipletests(p, method="holm")[1], rtol=1e-12, atol=0)
        for level in (0.05, 0.01, 0.2):
            if not np.any(np.isclose(adj, level, atol=1e-9)):
                np.testing.assert_array_equal(adj <= level, multiplicity.holm(p, level))
    np.testing.assert_allclose(dc.holm_adjust([0.01, 1.0, 0.03]), [0.03, 1.0, 0.06])
    with pytest.raises(ValueError):
        dc.holm_adjust([0.2, np.nan])


def test_outcome_codes_and_labels():
    assert dc.outcome_code(True, False) == "associated" and dc.outcome_code(False, True) == "equivalent"
    assert dc.outcome_code(True, True) == "associated_within" and dc.outcome_code(False, False) == "inconclusive"
    assert dc.outcome_code(True, True, assessable=False) == "not_assessable"
    assert dc.outcome_code(True, True, assessable=False, tested=False) == "not_assessable"
    assert dc.outcome_code(True, True, tested=False) == "reported_untested"
    assert set(dc.LABELS) == set(dc.CODES)
    assert [dc.LABELS[c] for c in dc.CODES[:5]] == ["associated", "equivalent within +-Delta",
                                                   "associated but within +-Delta", "inconclusive", "not assessable"]
    assert dc.exclusions_ok(25) and not dc.exclusions_ok(26) and not dc.exclusions_ok(0, 26)
    assert list(dc.exclusions_ok(np.array([0, 25, 26]))) == [True, True, False]
    assert dc.partial_tested(True, 0.25, 0.3, 0.10) and not dc.partial_tested(True, 0.24, 0.9, 0.10)
    assert dc.partial_tested(True, 0.5, 0.5, 0.50) and not dc.partial_tested(True, 0.49, 0.9, 0.50)
    assert not dc.partial_tested(False, 0.9, 0.9, 0.10) and not dc.partial_tested(True, 0.9, 0.9, "none")
    assert not dc.partial_tested(True, math.nan, 0.9, 0.10)


def test_family_of_three_pairs():
    rng = np.random.default_rng(21)
    z_pos = 0.5 + 0.05 * rng.standard_normal(500)             # associated
    z_zero = 0.03 * rng.standard_normal(500)                  # equivalent
    z_wide = 0.1 + 0.3 * rng.standard_normal(500)             # neither
    z_small = 0.1 + 0.02 * rng.standard_normal(500)           # associated and within the margin
    fam = dc.family_outcomes([z_pos, z_zero, z_wide], [True, True, True])
    assert fam.code == ("associated", "equivalent", "inconclusive")
    assert fam.label == ("associated", "equivalent within +-Delta", "inconclusive")
    np.testing.assert_allclose(fam.p_assoc_holm, multipletests(fam.p_assoc, method="holm")[1])
    np.testing.assert_allclose(fam.p_tost_holm, multipletests(fam.p_tost, method="holm")[1])
    assert fam.p_assoc[0] == dc.p_assoc(z_pos) and fam.p_tost[1] == dc.p_equiv(z_zero)
    # a pair that is not assessable enters with p = 1: the others still pay for three hypotheses
    fam = dc.family_outcomes([z_small, None, z_zero], [True, False, True])
    assert fam.code == ("associated_within", "not_assessable", "equivalent")
    assert fam.p_assoc[1] == fam.p_tost[1] == 1.0 and fam.p_assoc_holm[1] == 1.0
    assert fam.p_assoc_holm[0] == pytest.approx(3 * dc.p_assoc(z_small))
    assert fam.stability[1] == dc.NO_TEST and fam.stability[0] == dc.STABLE
    # 9 of 500 beyond the margin: p_E = 10 / 501 passes alone (a family of one) and fails the first step of three
    z_edge = np.concatenate([np.full(9, 0.5), 0.02 * rng.standard_normal(491)])
    assert dc.family_outcomes([z_edge], [True]).equiv[0]
    assert not dc.family_outcomes([z_edge, z_wide, z_wide], [True, True, True]).equiv[0]
    # the partial family: one pair, tested or reported without a test
    part = dc.family_outcomes([z_zero], [True], tested=[False])
    assert part.code == ("reported_untested",) and part.stability == (dc.NO_TEST,) and part.p_tost_holm[0] == 1.0
    assert dc.family_outcomes([z_zero], [True], tested=[True]).code == ("equivalent",)
    assert dc.family_outcomes([None], [False], tested=[False]).code == ("not_assessable",)


def test_monte_carlo_stability_range_and_label():
    # the range of a p-value: the Clopper-Pearson limits of the tail count, by Beta quantiles computed here
    for c, n in ((0, 500), (5, 500), (12, 480), (480, 480)):
        lo = 0.0 if c == 0 else stats.beta.ppf(0.025, c, n - c + 1)
        hi = 1.0 if c == n else stats.beta.ppf(0.975, c + 1, n - c)
        assert dc.p_range(c, n, "equiv") == pytest.approx((lo, hi), rel=1e-12)
        assert dc.p_range(c, n, "assoc") == pytest.approx((min(1, 2 * lo), min(1, 2 * hi)), rel=1e-12)
        assert dc.p_range(c, n, "equiv")[0] <= (1 + c) / (n + 1) <= dc.p_range(c, n, "equiv")[1] or c == n
    with pytest.raises(ValueError):
        dc.p_range(1, 10, "other")
    rng = np.random.default_rng(31)
    inside = 0.02 * rng.standard_normal(500)
    for c in range(0, 40):
        z = inside.copy()
        z[:c] = 0.5                                           # c values beyond the margin, all positive
        fam = dc.family_outcomes([z], [True])
        lo, hi = dc.p_range(c, 500, "equiv")
        lo_a, hi_a = dc.p_range(min(int(np.sum(z <= 0)), int(np.sum(z >= 0))), 500, "assoc")
        expect = (lo <= 0.05 < hi) or (lo_a <= 0.05 < hi_a)
        assert fam.stability[0] == (dc.UNSTABLE if expect else dc.STABLE)
        assert bool(fam.equiv[0]) == ((1 + c) / 501 <= 0.05)
    assert dc.family_outcomes([inside], [True]).stability == (dc.STABLE,)       # p_E = 1/501, upper end 0.0074
    z = inside.copy()
    z[:20] = 0.5                                              # p_E = 21/501: a claim whose range crosses alpha
    assert dc.family_outcomes([z], [True]).stability == (dc.UNSTABLE,)
    # in a family the comparison of a pair is recomputed with the other p-values kept
    # (pair 0: 2 x 21/501 > alpha at the second step, but 2 x the lower end 0.0246 is below alpha)
    fam = dc.family_outcomes([z, inside + 0.5, inside], [True, True, True])
    assert fam.stability == (dc.UNSTABLE, dc.STABLE, dc.STABLE) and not fam.equiv[0]
    assert fam.code == ("inconclusive", "associated", "equivalent")
