"""Tests of the half-sample inference of component C2 (``sagmb.leadlag.halfsample``).

Every array is written by hand or drawn once from a labelled generator; each quantity is compared with a closed
form, a plain loop written here, an enumeration or an independent library.

* the factors r_h for even and odd numbers of donors and for cell halves; V against a loop; halves with NaN;
* the delete-half jackknife identity on a linear statistic (each test states what is exact);
* the Kish number against two other implementations, the comparator df against loops, the df floor;
* t quantiles and p-values against closed forms (df 1 and 2, the normal), scipy.stats and an integral of the
  density;
* the whole procedure against a loop over pairs; coverage against the test of the same value; estimability;
* BH against a brute-force step-up, the family size with pairs that are not estimable, the labels;
* the same function on theta_S and Delta_half arrays; the design helpers against the half designs of the
  pseudotime module and against an enumeration.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_leadlag_halfsample.py``
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction
from statistics import NormalDist

import numpy as np
import pytest
from scipy import integrate, stats

from sagmb.common import PRESPECIFIED, rng
from sagmb.leadlag import halfsample as H
from sagmb.leadlag import pseudotime as PT
from sagmb.motifs import jackknife

COUNTS = (1208, 440, 310, 1990, 170, 765, 505, 960)     # cells per donor of a made-up lineage


# ----------------------------------------------------------------------------- plain references
def loop_variance(theta, r):
    """V, theta_bar and S' of one pair, term by term."""
    vals = [(float(t), float(w)) for t, w in zip(theta, r) if math.isfinite(t)]
    n = len(vals)
    if n == 0:
        return math.nan, math.nan, 0
    bar = sum(t for t, _ in vals) / n
    return sum(w * (t - bar) ** 2 for t, w in vals) / n, bar, n


def loop_pair(est, theta, r, dfs, null, alpha=0.05):
    """One pair by the sentences of leadlag.m7, with scipy.stats as the reference law and the interval itself
    as the coverage."""
    v, _, n = loop_variance(theta, r)
    out = {"estimable": False}
    if n == 0 or Fraction(n, len(theta)) < Fraction(9, 10) or not math.isfinite(est) or (v == 0 and est == 0):
        return out
    out["estimable"] = True
    se = math.sqrt(v)
    for name, df in dfs.items():
        law = stats.norm if math.isinf(df) else stats.t(max(df, 1.0))
        c = float(law.ppf(1 - alpha / 2))

        def p_of(diff):
            if diff == 0:
                return 1.0
            return 0.0 if se == 0 else 2 * float(law.sf(abs(diff) / se))

        out[name] = dict(lower=est - c * se, upper=est + c * se, p=p_of(est), p_null=p_of(est - null),
                         covers=est - c * se <= null <= est + c * se)
    return out


def brute_bh(p, q):
    """Step-up by its definition: the largest k with p_(k) <= q k / n; the k smallest p-values are called."""
    n = len(p)
    srt = sorted(p)
    k_max = max((k for k in range(1, n + 1) if srt[k - 1] <= q * k / n), default=0)
    return [k_max > 0 and x <= srt[k_max - 1] for x in p]


def donor_ids(n):
    return [f"d{k:02d}" for k in range(n)]


# ----------------------------------------------------------------------------- constants, factors
def test_constants_are_those_of_the_keys():
    m7 = PRESPECIFIED["leadlag"]["m7"]
    assert H.ALPHA == PRESPECIFIED["shared"]["alpha"] == 0.05
    assert "BH at q = 0.05" in m7 and H.Q_BH == 0.05
    assert "S' < 0.9 S" in m7 and Fraction(*H.MIN_SHARE) == Fraction(9, 10)
    assert "df is floored at 1" in m7 and H.DF_FLOOR == 1
    assert f"'{H.M7C_LABEL}'" in m7
    assert "t_{D-1} and the normal" in m7
    assert "(sum n_d^2)^2 / sum n_d^4 - 1" in PRESPECIFIED["sim"]["leadlag_methods"]
    assert H.REFERENCES == ("kish", "donors", "satterthwaite", "normal")
    assert all(f"'{w}'" in m7 for w in H.LABELS)


def test_factor_even_and_odd():
    # even D: the factor is exactly 1; odd D: D_h / (D - D_h) on each side, and the two sides multiply to 1
    assert H.half_factor(4, 8) == 1.0 and H.half_factor(8, 16) == 1.0
    assert H.half_factor(3, 7) == 3 / 4 and H.half_factor(4, 7) == 4 / 3
    both = H.half_factor([5, 6], 11)
    assert both.tolist() == [5 / 6, 6 / 5] and both.prod() == pytest.approx(1.0)
    # cell halves: n_h / (n - n_h)
    assert H.half_factor(50, 101) == 50 / 51
    assert H.half_factor(np.array([3950, 3950.0]), 7900).tolist() == [1.0, 1.0]
    assert H.factors_of_kind("donor", donors_half=8, donors=16) == 1.0
    assert H.factors_of_kind("cell", cells_half=[1397, 1396], cells=2793).tolist() == [1397 / 1396, 1396 / 1397]
    for size, total in ((0, 8), (8, 8), (9, 8), (2.5, 8)):
        with pytest.raises(ValueError):
            H.half_factor(size, total)
    with pytest.raises(ValueError):
        H.factors_of_kind("tissue", donors_half=1, donors=2)


# ----------------------------------------------------------------------------- variance
def test_variance_against_a_loop():
    g = rng("test.leadlag.halfsample.variance")
    theta = g.normal(size=(14, 6, 3))
    r = g.uniform(0.5, 2.0, size=14)
    hv = H.half_variance(theta, r)
    assert hv.variance.shape == hv.mean.shape == hv.n_finite.shape == (6, 3)
    for j in range(6):
        for k in range(3):
            v, bar, n = loop_variance(theta[:, j, k], r)
            assert hv.variance[j, k] == pytest.approx(v, rel=1e-12)
            assert hv.mean[j, k] == pytest.approx(bar, rel=1e-12)
            assert hv.n_finite[j, k] == n == 14
    assert hv.n_stored == 14 and hv.enough.all()
    one = H.half_variance(theta[:, 0, 0], r)            # one pair: halves only
    assert float(one.variance) == pytest.approx(loop_variance(theta[:, 0, 0], r)[0], rel=1e-12)
    # with r_h = 1 it is the mean squared deviation of the half estimates
    assert np.allclose(H.half_variance(theta, np.ones(14)).variance, theta.var(axis=0), rtol=1e-12, atol=0)
    for bad in (r[:-1], np.where(np.arange(14) == 3, 0.0, r), np.where(np.arange(14) == 3, np.inf, r)):
        with pytest.raises(ValueError):
            H.half_variance(theta, bad)
    with pytest.raises(ValueError):
        H.half_variance(theta, r, n_stored=13)


def test_nan_halves_and_the_estimability_rule():
    g = rng("test.leadlag.halfsample.nan")
    theta = g.normal(size=(100, 5))
    r = g.choice([3 / 4, 4 / 3], size=100)
    theta[:10, 1] = np.nan              # S' = 90 = 0.9 S: estimable
    theta[:11, 2] = np.nan              # S' = 89: not estimable
    theta[::2, 3] = np.inf              # an infinite value is an undefined half too
    theta[:, 4] = np.nan                # no half at all
    hv = H.half_variance(theta, r)
    assert hv.n_finite.tolist() == [100, 90, 89, 50, 0]
    assert hv.enough.tolist() == [True, True, False, False, False]
    for j in range(4):
        v, bar, _ = loop_variance(theta[:, j], r)
        assert hv.variance[j] == pytest.approx(v, rel=1e-12) and hv.mean[j] == pytest.approx(bar, rel=1e-12)
    # the undefined halves drop out: the same V as from the finite halves alone
    assert hv.variance[1] == pytest.approx(float(H.half_variance(theta[10:, 1], r[10:]).variance), rel=1e-12)
    assert math.isnan(hv.variance[4]) and math.isnan(hv.mean[4])
    # the threshold in exact integers: the smallest integer >= 0.9 S
    assert [H.min_finite_halves(s) for s in (200, 100, 70, 6, 2, 1, 0)] == [180, 90, 63, 6, 2, 1, 1]
    # S given: stored halves that are not handed over count as undefined
    assert bool(H.half_variance(theta[:90, 0], r[:90], n_stored=100).enough)
    assert not bool(H.half_variance(theta[:89, 0], r[:89], n_stored=100).enough)


# ----------------------------------------------------------------------------- the jackknife identity
@pytest.mark.parametrize("n_donors", [6, 7])
def test_delete_half_identity_over_all_balanced_halves(n_donors):
    """Exact (up to rounding), for even and odd D: when the statistic is the unweighted mean of D donor values
    and the design holds every balanced half, V = s^2 / D with s^2 the sample variance (divisor D - 1) of the
    donor values, and theta_bar = theta_hat.  The factor D_h / (D - D_h) is what makes the two half sizes of an
    odd D agree.  Not exact: a subset of the halves, a weighted mean, a nonlinear statistic."""
    g = rng(f"test.leadlag.halfsample.identity.{n_donors}")
    z = g.normal(size=(n_donors, 5))                            # donor values of 5 statistics
    donors = donor_ids(n_donors)
    design = PT.donor_half_design(donors, 10_000, g)            # enumerates when 2 x pairs <= S
    assert len(design) == H.n_balanced_halves(n_donors) == {6: 20, 7: 70}[n_donors]
    assert H.half_design_problems(design, donors) == []
    m = H.half_membership(design, donors)
    theta_half = (m.astype(float) @ z) / m.sum(axis=1, keepdims=True)
    r = H.donor_design_factors(design, donors)
    assert set(np.round(r, 12)) == ({1.0} if n_donors == 6 else {0.75, round(4 / 3, 12)})
    hv = H.half_variance(theta_half, r)
    assert np.allclose(hv.variance, z.var(axis=0, ddof=1) / n_donors, rtol=1e-12, atol=0)
    assert np.allclose(hv.mean, z.mean(axis=0), rtol=0, atol=1e-13)


def test_delete_half_identity_on_drawn_complementary_pairs():
    """Exact for even D and any set of complementary pairs of a mean of donor values: the two half estimates of
    a pair average to the full-data estimate, so theta_bar = theta_hat and V is the mean over the pairs of
    ((theta_a - theta_b) / 2)^2.  That V equals s^2 / D only on average over the draw of the pairs."""
    g = rng("test.leadlag.halfsample.identity.pairs")
    donors = donor_ids(12)
    z = g.normal(size=(12, 4))
    design = PT.donor_half_design(donors, 20, g)                # 10 of the 462 pairs, drawn
    assert len(design) == H.n_design_halves(12, 20) == 20 and H.half_design_problems(design, donors) == []
    m = H.half_membership(design, donors)
    theta_half = (m.astype(float) @ z) / 6
    hv = H.half_variance(theta_half, H.donor_design_factors(design, donors))
    assert np.allclose(hv.mean, z.mean(axis=0), rtol=0, atol=1e-13)
    half_diff = (theta_half[0::2] - theta_half[1::2]) / 2
    assert np.allclose(hv.variance, (half_diff ** 2).mean(axis=0), rtol=1e-12, atol=0)


@pytest.mark.parametrize("n_cells", [6, 7])
def test_cell_half_identity_over_all_halves(n_cells):
    """Exact: for the mean of n cell values and every half of floor(n/2) cells with its complement, the cell
    factor n_h / (n - n_h) gives V = s^2 / n, the variance of that mean under independent cells (which is why
    M7c carries no donor-level variance)."""
    g = rng(f"test.leadlag.halfsample.cells.{n_cells}")
    x = g.normal(size=n_cells)
    subsets = [c for c in itertools.combinations(range(n_cells), n_cells // 2) if n_cells % 2 or 0 in c]
    masks_a = np.zeros((len(subsets), n_cells), dtype=bool)
    for i, c in enumerate(subsets):
        masks_a[i, list(c)] = True
    masks = np.stack([masks_a, ~masks_a], axis=1).reshape(-1, n_cells)          # a, b of pair 0, a, b of pair 1
    assert len(masks) == H.n_balanced_halves(n_cells)
    r = H.cell_design_factors(masks_a)
    assert np.array_equal(r, [H.half_factor(int(k.sum()), n_cells) for k in masks])
    theta_half = np.array([x[k].mean() for k in masks])
    hv = H.half_variance(theta_half, r)
    assert float(hv.variance) == pytest.approx(x.var(ddof=1) / n_cells, rel=1e-12)
    assert float(hv.mean) == pytest.approx(x.mean(), abs=1e-13)


# ----------------------------------------------------------------------------- references
def test_kish_number_and_comparator_df():
    n = sum(COUNTS)
    kish = n ** 2 / sum(c * c for c in COUNTS)
    satt = sum(c * c for c in COUNTS) ** 2 / sum(c ** 4 for c in COUNTS)
    labels = np.repeat(np.arange(len(COUNTS)), COUNTS)
    assert H.kish_donors(COUNTS) == pytest.approx(kish, rel=1e-14)
    assert H.kish_donors(COUNTS) == pytest.approx(PT.kish_n(labels), rel=1e-12)
    assert H.kish_donors(COUNTS) == float(jackknife.kish(COUNTS))
    assert H.satterthwaite_donors(COUNTS) == pytest.approx(satt, rel=1e-14)
    assert 1 < satt < kish < len(COUNTS)                    # the Satterthwaite number never exceeds the Kish one
    df = H.reference_df(COUNTS)
    assert tuple(df) == H.REFERENCES
    assert df == {"kish": pytest.approx(kish - 1), "donors": 7.0, "satterthwaite": pytest.approx(satt - 1),
                  "normal": math.inf}
    assert H.reference_df(COUNTS + (0, 0)) == df            # a donor without a cell is no donor
    # equal donors: the three t references coincide at D - 1
    assert H.reference_df([50] * 10) == {"kish": 9.0, "donors": 9.0, "satterthwaite": 9.0, "normal": math.inf}
    # the values of the key: D_Kish 8.07, 7.61 and 3.75 give df 7.07, 6.61 and 2.75
    assert [H.kish_df(k) for k in (8.07, 7.61, 3.75)] == pytest.approx([7.07, 6.61, 2.75])
    # counts from donor codes, over the cells with a finite full-data pseudotime only
    assert H.donor_counts(labels).tolist() == list(COUNTS)
    u = np.where(np.arange(n) % 7 == 0, np.nan, 0.5)
    kept = H.donor_counts(labels, np.isfinite(u))
    assert kept.tolist() == [int(np.isfinite(u[labels == d]).sum()) for d in range(len(COUNTS))]
    assert H.donor_counts(np.array(["b", "a", "b", "c"]), [True, False, True, True]).tolist() == [2, 1]
    for bad in ([0, 0], [5, -1], [2.5, 4]):
        with pytest.raises(ValueError):
            H.kish_donors(bad)


def test_df_floor():
    assert H.kish_df(1.4) == 1.0 and H.kish_df(2.0) == 1.0 and H.kish_df(2.5) == 1.5
    # one donor holds nearly every cell: D_Kish = 1.001, and every t df is floored at 1
    assert H.kish_donors([5000, 3]) < 1.01
    assert H.reference_df([5000, 3]) == {"kish": 1.0, "donors": 1.0, "satterthwaite": 1.0, "normal": math.inf}
    assert H.reference_df([40])["donors"] == 1.0            # D - 1 = 0
    # a df below 1 handed to the interval is floored as well: the Cauchy quantile
    cauchy = math.tan(0.475 * math.pi)
    assert H.critical_value(0.3) == H.critical_value(1.0) == pytest.approx(cauchy, rel=1e-12)
    assert H.two_sided_p(2.0, 0.3) == H.two_sided_p(2.0, 1.0)
    res = H.infer(0.4, [0.1, 0.7, 0.3, 0.5], np.ones(4), 0.2)
    assert res.df.tolist() == [1.0] and float(res.upper[0] - res.lower[0]) == pytest.approx(2 * cauchy * res.se)
    for bad in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError):
            H.critical_value(bad)


def test_quantiles_and_p_values_against_closed_forms_and_scipy():
    a = 0.05
    # closed forms: df = 1 (Cauchy), df = 2, the normal (standard library)
    assert H.critical_value(1.0) == pytest.approx(math.tan(math.pi * (1 - a) / 2), rel=1e-12)
    assert H.critical_value(2.0) == pytest.approx((1 - a) * math.sqrt(2 / (1 - (1 - a) ** 2)), rel=1e-12)
    assert H.critical_value(math.inf) == pytest.approx(NormalDist().inv_cdf(1 - a / 2), rel=1e-12)
    # scipy.stats at the df of the key, other real df and the levels of the reported rates
    for df in (1.0, 2.75, 6.61, 7.07, 15.0, 250.5):
        for alpha in (0.05, 0.005, 0.001):
            assert H.critical_value(df, alpha) == pytest.approx(stats.t.ppf(1 - alpha / 2, df), rel=1e-10)
    got = H.critical_value([7.07, 15.0, math.inf])
    assert got == pytest.approx([stats.t.ppf(0.975, 7.07), stats.t.ppf(0.975, 15), stats.norm.ppf(0.975)])
    t = np.array([0.0, 0.3, 1.0, 2.5, 12.7, 400.0])
    assert H.two_sided_p(t, 1.0) == pytest.approx(1 - 2 / math.pi * np.arctan(t), rel=1e-9)
    assert H.two_sided_p(t, 2.0) == pytest.approx(1 - t / np.sqrt(2 + t * t), rel=1e-8)
    assert H.two_sided_p(t[:5], math.inf) == pytest.approx([math.erfc(x / math.sqrt(2)) for x in t[:5]], rel=1e-12)
    assert H.two_sided_p(t, 7.07) == pytest.approx(2 * stats.t.sf(t, 7.07), rel=1e-10)
    assert np.array_equal(H.two_sided_p(-t, 7.07), H.two_sided_p(t, 7.07))
    assert H.two_sided_p(0.0, 3.3) == 1.0 and H.two_sided_p(math.inf, 3.3) == 0.0
    # the density of t at a real df, integrated beyond the quantile: both tails hold alpha
    df = 7.07
    const = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    c = H.critical_value(df)
    tail = integrate.quad(lambda x: const * (1 + x * x / df) ** (-(df + 1) / 2), c, math.inf)[0]
    assert 2 * tail == pytest.approx(a, abs=1e-9) and H.two_sided_p(c, df) == pytest.approx(a, abs=1e-12)


# ----------------------------------------------------------------------------- the procedure
def _batch(label, n_halves=20, shape=(9, 3)):
    """Full-data estimates, half estimates with undefined halves, factors of an odd D, df, null values."""
    g = rng(label)
    centre = g.normal(scale=0.3, size=shape)
    theta = centre + g.normal(scale=0.2, size=(n_halves,) + shape)
    est = centre + g.normal(scale=0.2, size=shape)
    theta[g.random(size=theta.shape) < 0.04] = np.nan
    theta[:2, 0] = np.nan                       # S' <= 18 = 0.9 S in the first pair
    theta[:5, 1] = np.nan                       # S' <= 15: not estimable
    r = np.tile([7 / 8, 8 / 7], n_halves // 2)
    null = est + g.normal(scale=0.5, size=shape)
    return est, theta, r, H.reference_df(COUNTS), null


def test_infer_against_a_loop_over_pairs():
    est, theta, r, dfs, null = _batch("test.leadlag.halfsample.infer")
    res = H.infer(est, theta, r, dfs, null=null)
    assert res.references == H.REFERENCES and res.n_stored == 20 and res.alpha == 0.05
    assert res.df.tolist() == list(dfs.values())
    assert res.lower.shape == res.p.shape == res.covers.shape == est.shape + (4,)
    assert not res.estimable.all() and res.estimable.sum() > 15
    for j, k in np.ndindex(est.shape):
        ref = loop_pair(est[j, k], theta[:, j, k], r, dfs, null[j, k])
        assert bool(res.estimable[j, k]) == ref["estimable"]
        for i, name in enumerate(res.references):
            got = {f: getattr(res, f)[j, k, i] for f in ("lower", "upper", "p", "p_null", "reject", "reject_null",
                                                         "covers")}
            if not ref["estimable"]:
                assert all(math.isnan(got[f]) for f in ("lower", "upper", "p", "p_null"))
                assert not (got["reject"] or got["reject_null"] or got["covers"])
                continue
            for f in ("lower", "upper", "p", "p_null"):
                assert got[f] == pytest.approx(ref[name][f], rel=1e-9, abs=1e-300)
            assert bool(got["covers"]) == ref[name]["covers"]
            assert bool(got["reject"]) == (ref[name]["p"] <= 0.05)
            assert bool(got["reject_null"]) == (ref[name]["p_null"] <= 0.05)
    # the parts of V are those of half_variance, and se = sqrt(V)
    hv = H.half_variance(theta, r)
    assert np.array_equal(res.variance, hv.variance, equal_nan=True) and np.array_equal(res.n_finite, hv.n_finite)
    assert np.allclose(res.se, np.sqrt(hv.variance), equal_nan=True)
    # the t references are wider than the normal, and the smallest df is the widest
    width = (res.upper - res.lower)[res.estimable]
    order = np.argsort(res.df)
    assert np.all(np.diff(width[:, order], axis=1) < 0)
    # one reference: a view without the reference axis, and a call with the df of M7 alone
    kish = res.ref()
    assert kish.name == "kish" and kish.df == dfs["kish"] and np.array_equal(kish.p, res.p[..., 0], equal_nan=True)
    assert np.array_equal(res.ref("normal").covers, res.covers[..., 3])
    alone = H.infer(est, theta, r, dfs["kish"], null=null)
    assert alone.references == ("kish",) and np.array_equal(alone.lower[..., 0], kish.lower, equal_nan=True)
    assert np.array_equal(alone.p_null[..., 0], kish.p_null, equal_nan=True)
    # a single pair; halves on the last axis, as (pairs, windows, halves)
    single = H.infer(est[2, 0], theta[:, 2, 0], r, dfs, null=null[2, 0])
    assert single.p.shape == (4,) and np.array_equal(single.p, res.p[2, 0])
    last = H.infer(est, np.moveaxis(theta, 0, -1), r, dfs, null=null, half_axis=-1)
    for f in ("variance", "n_finite", "estimable", "lower", "upper", "p", "p_null", "covers"):
        assert np.array_equal(getattr(last, f), getattr(res, f), equal_nan=True), f
    with pytest.raises(ValueError):
        H.infer(est[:, 0], theta, r, dfs)
    with pytest.raises(ValueError):
        H.infer(est, theta, r, {})


@pytest.mark.parametrize("alpha", [0.05, 0.005, 0.001])
def test_coverage_and_rejection_of_a_null_value_are_complementary(alpha):
    est, theta, r, dfs, null = _batch("test.leadlag.halfsample.cover", n_halves=40, shape=(60,))
    null[7] = np.nan                                            # a pair without a truth
    res = H.infer(est, theta, r, dfs, null=null, alpha=alpha)
    tested = res.estimable & np.isfinite(null)
    assert tested.sum() > 40 and not tested.all()
    # at the same level a tested pair is either covered or the test of the value rejects, never both
    assert np.array_equal(res.covers[tested], ~res.reject_null[tested])
    assert not res.covers[~tested].any() and not res.reject_null[~tested].any()
    # coverage is the interval containing the value, and rejection is p <= alpha
    inside = (res.lower <= null[:, None]) & (null[:, None] <= res.upper)
    assert np.array_equal(res.covers, inside)
    assert np.array_equal(res.reject_null[tested], res.p_null[tested] <= alpha)
    assert 0 < res.covers[tested].mean() < 1
    # the null value 0 is the test of theta = 0
    zero = H.infer(est, theta, r, dfs, null=0.0, alpha=alpha)
    assert np.array_equal(zero.p_null, zero.p, equal_nan=True) and np.array_equal(zero.reject_null, zero.reject)
    assert np.array_equal(zero.covers, zero.estimable[:, None] & ~zero.reject)
    # the quantile widens with the level and the p-values do not depend on it
    base = H.infer(est, theta, r, dfs, null=null)
    assert np.array_equal(base.p_null, res.p_null, equal_nan=True) and np.all(res.crit >= base.crit)


def test_pairs_that_are_not_estimable_and_degenerate_variances():
    r = np.ones(10)
    halves = np.column_stack([
        np.linspace(0.1, 0.5, 10),                              # 0: regular
        np.r_[np.full(2, np.nan), np.linspace(0.1, 0.5, 8)],    # 1: S' = 8 < 9: not estimable
        np.full(10, 0.3),                                       # 2: V = 0, estimate not 0
        np.zeros(10),                                           # 3: V = 0 and estimate 0: not estimable
        np.linspace(0.1, 0.5, 10),                              # 4: no finite full-data estimate
        np.full(10, np.nan),                                    # 5: no half
    ])
    est = np.array([0.3, 0.3, 0.25, 0.0, np.nan, 0.2])
    res = H.infer(est, halves, r, {"kish": 7.07, "normal": math.inf}, null=np.array([0.3, 0.3, 0.25, 0, 0, 0]))
    assert res.enough.tolist() == [True, False, True, True, True, False]
    assert res.estimable.tolist() == [True, False, True, False, False, False]
    assert res.not_estimable.tolist() == [False, True, False, True, False, True]
    assert res.no_estimate.tolist() == [False, False, False, False, True, False]
    off = ~res.estimable
    assert np.isnan(res.lower[off]).all() and np.isnan(res.upper[off]).all()
    assert np.isnan(res.p[off]).all() and np.isnan(res.p_null[off]).all()
    assert not res.reject[off].any() and not res.reject_null[off].any() and not res.covers[off].any()
    # the rule of a rate that counts a pair that is not estimable as not covered reads the flag
    assert (~res.covers[:, 0]).tolist() == [False, True, False, True, True, True]
    # V = 0 with a nonzero estimate: an interval of width 0 and p = 0; the estimate itself is covered
    assert res.variance[2] == 0 and res.lower[2].tolist() == res.upper[2].tolist() == [0.25, 0.25]
    assert res.p[2].tolist() == [0.0, 0.0] and res.reject[2].all()
    assert res.p_null[2].tolist() == [1.0, 1.0] and res.covers[2].all()
    other = H.infer(est[2], halves[:, 2], r, 7.07, null=0.2500001)
    assert other.p_null.tolist() == [0.0] and not other.covers.any() and other.reject_null.all()
    # the variance and the counts are reported for every pair
    assert res.n_finite.tolist() == [10, 8, 10, 10, 10, 0] and np.isfinite(res.variance[:5]).all()


# ----------------------------------------------------------------------------- calls
def test_bh_against_a_brute_force_step_up():
    g = rng("test.leadlag.halfsample.bh")
    for trial in range(40):
        n = int(g.integers(1, 40))
        p = np.where(g.random(n) < 0.4, g.random(n) * 0.02, g.random(n))
        est = g.normal(size=n)
        q = (0.05, 0.1, 0.2)[trial % 3]
        calls = H.bh_calls(p, est, np.ones(n, dtype=bool), q)
        assert calls.significant.tolist() == brute_bh(p.tolist(), q)
        assert calls.n_family == n and np.array_equal(calls.p_family, p)
        want = np.where(calls.significant, np.where(est > 0, "lead", "lag"), "undetermined")
        assert calls.label.tolist() == want.tolist()
    # a worked family: thresholds 0.005, 0.010, 0.015, ... call the two smallest p-values only
    p = np.array([0.039, 0.001, 0.041, 0.008, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    calls = H.bh_calls(p, np.r_[1.0, -2.0, 1.0, 3.0, np.ones(6)], np.ones(10, dtype=bool))
    assert calls.label.tolist() == ["undetermined", "lag", "undetermined", "lead"] + ["undetermined"] * 6
    assert H.bh_calls([], [], []).label.size == 0
    with pytest.raises(ValueError):
        H.bh_calls([0.01, np.nan], [1.0, 1.0], [True, True])
    with pytest.raises(ValueError):
        H.bh_calls([[0.01]], [[1.0]], [[True]])


def test_bh_family_counts_the_pairs_that_are_not_estimable():
    # two estimable pairs with p = 0.03 and 0.04, two pairs that are not estimable (their p is not read)
    p = np.array([0.03, np.nan, 0.04, 0.0001])
    est = np.array([0.2, 0.1, -0.2, 0.5])
    ok = np.array([True, False, True, False])
    calls = H.bh_calls(p, est, ok)
    assert calls.n_family == 4 and calls.p_family.tolist() == [0.03, 1.0, 0.04, 1.0]
    # in the family of 4 the thresholds are 0.0125, 0.025, 0.0375, 0.05: nothing is called
    assert not calls.significant.any() and set(calls.label) == {"undetermined"}
    # the two estimable pairs alone would both be called (0.04 <= 0.05): the family size matters
    alone = H.bh_calls(p[ok], est[ok], ok[ok])
    assert alone.label.tolist() == ["lead", "lag"]
    # a pair that is not estimable is never called, whatever its p-value was
    calls = H.bh_calls([0.001, 0.0001, 0.002, 0.003], est, ok)
    assert calls.label.tolist() == ["lead", "undetermined", "lag", "undetermined"]
    # p-values straight from the procedure: NaN where a pair is not estimable
    e, theta, r, dfs, _ = _batch("test.leadlag.halfsample.family", shape=(30,))
    res = H.infer(e, theta, r, dfs)
    calls = H.bh_calls(res.ref().p, res.estimate, res.estimable)
    assert calls.n_family == 30 and np.all(calls.p_family[~res.estimable] == 1.0)
    assert calls.significant.tolist() == brute_bh(calls.p_family.tolist(), 0.05)


# ----------------------------------------------------------------------------- M8 and M9
def test_the_same_procedure_serves_theta_s_and_delta_half():
    """M8 and M9 are the function of M7 on other arrays: three statistics stacked on a last axis give what three
    separate calls give, each with the variance of its own half estimates; the procedure does not depend on the
    scale or the origin of the statistic."""
    g = rng("test.leadlag.halfsample.m8m9")
    n_halves, n_pairs = 30, 12
    r = np.tile([8 / 9, 9 / 8], n_halves // 2)
    dfs = H.reference_df(COUNTS)
    theta_p = 0.2 + g.normal(scale=0.2, size=(n_halves, n_pairs))               # in [-1, 1], oriented
    theta_s = 0.1 + g.normal(scale=0.3, size=(n_halves, n_pairs))
    delta_half = g.uniform(-0.6, 0.6, size=(n_halves, n_pairs))                 # a difference of two positions
    delta_half[:9, 3] = np.nan                                                  # undefined in some halves
    est = np.stack([theta_p.mean(0) + 0.05, theta_s.mean(0) - 0.05, np.nanmean(delta_half, axis=0)], axis=-1)
    null = est + g.normal(scale=0.2, size=est.shape)
    stacked = H.infer(est, np.stack([theta_p, theta_s, delta_half], axis=-1), r, dfs, null=null)
    for k, half in enumerate((theta_p, theta_s, delta_half)):
        one = H.infer(est[:, k], half, r, dfs, null=null[:, k])
        for f in ("variance", "estimable", "lower", "upper", "p", "p_null", "covers"):
            assert np.array_equal(getattr(one, f), getattr(stacked, f)[:, k], equal_nan=True), f
    assert not stacked.estimable[3, 2] and stacked.estimable[3, :2].all()
    # scale and origin: a x + b has V scaled by a^2, the same p-values of the shifted nulls and the same coverage
    a, b = -2.5, 0.7
    base = H.infer(est[:, 2], delta_half, r, dfs, null=null[:, 2])
    moved = H.infer(a * est[:, 2] + b, a * delta_half + b, r, dfs, null=a * null[:, 2] + b)
    assert np.allclose(moved.variance, a * a * base.variance, rtol=1e-12, equal_nan=True)
    assert np.allclose(moved.p_null, base.p_null, rtol=1e-9, equal_nan=True)
    assert np.array_equal(moved.covers, base.covers) and np.array_equal(moved.estimable, base.estimable)
    assert np.allclose(moved.upper - moved.lower, abs(a) * (base.upper - base.lower), rtol=1e-12, equal_nan=True)


# ----------------------------------------------------------------------------- design helpers
def test_number_of_balanced_halves_against_an_enumeration():
    for d in range(2, 11):
        sizes = {d // 2, d - d // 2}
        halves = {frozenset(c) for k in sizes for c in itertools.combinations(range(d), k)}
        assert H.n_balanced_halves(d) == len(halves) == 2 * PT.n_distinct_pairs(d)
    assert [H.n_balanced_halves(d) for d in (0, 1, 2, 3, 4, 12, 16)] == [0, 0, 2, 6, 6, 924, 12870]
    # the halves a design stores: all distinct halves when fewer exist, as the design function lists them
    g = rng("test.leadlag.halfsample.design")
    for d in range(1, 10):
        for s in (6, 100, 101):
            assert H.n_design_halves(d, s) == len(PT.donor_half_design(donor_ids(d), s, g)), (d, s)
    assert [H.n_design_halves(d, 100) for d in (4, 8, 9, 12, 16)] == [6, 70, 100, 100, 100]
    assert H.n_design_halves(4, 200) == 6 and H.n_design_halves(16, 200) == 200


def test_half_design_check_and_design_factors():
    g = rng("test.leadlag.halfsample.check")
    for d, s in ((4, 100), (5, 100), (6, 8), (9, 100), (11, 30)):
        donors = donor_ids(d)
        design = PT.donor_half_design(donors, s, g)
        assert H.half_design_problems(design, donors) == []
        m = H.half_membership(design, donors)
        assert m.shape == (len(design), d) and np.array_equal(m[0::2], ~m[1::2])
        assert [sorted(np.array(donors)[row]) for row in m] == [sorted(h["donors"]) for h in design]
        r = H.donor_design_factors(design, donors)
        assert np.array_equal(r, [len(h["donors"]) / (d - len(h["donors"])) for h in design])
        assert np.allclose(r[0::2] * r[1::2], 1.0) and (d % 2 or np.all(r == 1.0))
    # plain collections of integer codes are read as well
    codes = [[0, 1], [2, 3, 4], [0, 2], [1, 3, 4]]
    assert H.half_design_problems(codes, range(5)) == []
    assert H.donor_design_factors(codes, range(5)).tolist() == [2 / 3, 3 / 2, 2 / 3, 3 / 2]
    # what the check reports
    assert any("odd number" in p for p in H.half_design_problems(codes[:3], range(5)))
    assert any("not complementary" in p for p in H.half_design_problems([[0, 1], [1, 2, 3]], range(5)))
    assert any("not complementary" in p for p in H.half_design_problems([[0, 1], [2, 3]], range(5)))
    assert any("not balanced" in p for p in H.half_design_problems([[0, 1, 2], [3, 4]], range(5)))
    assert any("not balanced" in p for p in H.half_design_problems([[0], [1, 2, 3]], range(4)))
    mirrored = [[0, 1], [2, 3], [2, 3], [0, 1]]                 # even D: a pair and its mirror image
    assert H.half_design_problems(mirrored, range(4)) == ["pair 1: the same halves as pair 0"]
    for bad in ([[0, 9], [1, 2]], [[0, 0], [1, 2]]):
        with pytest.raises(ValueError):
            H.half_membership(bad, range(4))
    with pytest.raises(ValueError):
        H.half_membership([[0], [1]], [0, 0])
    # cell halves of the design function: factors in the order a, b per pair
    donor = np.repeat(np.arange(3), [7, 10, 4])
    masks = np.array(PT.cell_half_design(donor, 5, g))
    r = H.cell_design_factors(masks)
    n_a = masks.sum(axis=1)
    assert r.shape == (10,) and np.array_equal(r[0::2], n_a / (21 - n_a)) and np.allclose(r[0::2] * r[1::2], 1.0)
    assert set(n_a) <= {10, 11}
    with pytest.raises(ValueError):
        H.cell_design_factors(masks[0])
