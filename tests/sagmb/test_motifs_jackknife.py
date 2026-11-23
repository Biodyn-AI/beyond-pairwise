"""Tests of the donor jackknife of the C3 interval (``sagmb.motifs.jackknife``).

Every array is written by hand or drawn once from a seeded generator; the components are compared with direct
loops written here.

* the Kish number in exact rationals and the degrees of freedom: 7 at the arm-A donor counts (Kish 8.55), which
  are also rebuilt from the committed design table, and 9 at ten equal groups;
* V_J, V_MC, V_MC^g and V against loops; v = B_fold V_MC; V_MC does not change when a replicate effect common to
  the folds is added (common random numbers) and scales as 1 / B_fold;
* the switch between V_J - V_MC - V_MC^g and V_J / 2 with its flag; the intervals at both df;
* the two null terms on (B,) and (B, D) arrays; non-finite inputs.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_motifs_jackknife.py``
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sagmb.motifs import jackknife as J

# cells per donor of the arm-A design (n = 4,000; 20 donors with 3 to 694 cells)
ARM_A_DONORS = (3, 3, 6, 7, 34, 36, 53, 54, 58, 60, 74, 94, 144, 169, 338, 455, 521, 574, 623, 694)
DESIGN_BLOCKS = Path(__file__).resolve().parents[2] / "data" / "sagmb" / "tables" / "design_blocks.csv"


# ----------------------------------------------------------------------------- direct loops
def loop_vj(theta) -> float:
    D = len(theta)
    bar = sum(theta) / D
    return (D - 1) / D * sum((t - bar) ** 2 for t in theta)


def loop_vmc(y) -> float:
    B, D = len(y), len(y[0])
    col = [sum(y[b][d] for b in range(B)) / B for d in range(D)]
    total = 0.0
    for b in range(B):
        r = [y[b][d] - col[d] for d in range(D)]
        rbar = sum(r) / D
        total += sum((v - rbar) ** 2 for v in r)
    return (D - 1) / D * total / (B * (B - 1))


def loop_vg(c2, bg) -> float:
    D = len(c2)
    return (D - 1) ** 2 / D * sum(c / b for c, b in zip(c2, bg)) / D


def sample_variance(v) -> float:
    m = sum(v) / len(v)
    return sum((x - m) ** 2 for x in v) / (len(v) - 1)


def arrays(D=6, B_fold=5, B_full=12, seed=3):
    g = np.random.default_rng(seed)
    theta_fold = 0.3 + 0.05 * g.standard_normal(D)
    y_fold = 0.02 * g.standard_normal((B_fold, D)) + 0.01 * g.standard_normal((B_fold, 1))
    y_full = 0.03 * g.standard_normal(B_full)
    return theta_fold, y_fold, y_full


# ----------------------------------------------------------------------------- Kish number and df
def largest_remainder(weights, total, order):
    q = [Fraction(int(w)) * total / sum(int(w) for w in weights) for w in weights]
    base = [math.floor(v) for v in q]
    for i in sorted(range(len(q)), key=lambda i: (-(q[i] - base[i]), order[i]))[:total - sum(base)]:
        base[i] += 1
    return base


def test_kish_is_exact_and_gives_the_df():
    assert J.kish([5, 5, 5, 5]) == 4 and isinstance(J.kish([5, 5, 5, 5]), Fraction)
    assert J.kish([3, 1]) == Fraction(16, 10)
    assert J.kish([3, 1, 0]) == J.kish(np.array([3, 1]))                # a donor without cells adds nothing
    assert J.kish([400] * 10) == 10 and J.df_kish([400] * 10) == 9      # ten equal groups
    k = J.kish(ARM_A_DONORS)
    assert k == Fraction(4000 ** 2, sum(n * n for n in ARM_A_DONORS))
    assert round(float(k), 2) == 8.55 and J.df_kish(ARM_A_DONORS) == 7
    assert J.df_kish([1] * 9 + [1000]) == 0                             # one donor holds nearly every cell
    assert J.kish([2.0, 2.0]) == 2
    for bad in ([0, 0], [3, -1], [2.5, 1]):
        with pytest.raises(ValueError):
            J.kish(bad)


@pytest.mark.skipif(not DESIGN_BLOCKS.exists(), reason="the committed design table is absent")
def test_arm_a_donor_counts_follow_from_the_design_table():
    """The C3 subsample (20,000 cells over the eligible 3' blocks of the regime-eligible immune states, largest
    remainder, ties in block-id order) and its donor x state counts scaled to 4,000 (ties by donor, then state)."""
    b = pd.read_csv(DESIGN_BLOCKS)
    b = b[(b["dataset"] == "immune") & (b["stratum"] == "3p") & b["eligible"] & b["regime_eligible"]].copy()
    b["n_b"] = largest_remainder(b["n_in_cap"].tolist(), 20_000, b["block_id"].tolist())
    donors = b.groupby("donor")["n_b"].sum()
    assert len(donors) == 20 and round(float(J.kish(donors.to_numpy())), 2) == 8.55
    groups = b.groupby(["donor", "state"])["n_b"].sum().reset_index()
    groups["n"] = largest_remainder(groups["n_b"].tolist(), 4000, list(zip(groups["donor"], groups["state"])))
    assert tuple(sorted(groups.groupby("donor")["n"].sum())) == ARM_A_DONORS
    assert J.df_kish(groups.groupby("donor")["n"].sum().to_numpy()) == 7


# ----------------------------------------------------------------------------- variance components
def test_components_match_direct_loops():
    theta_fold, y_fold, y_full = arrays()
    assert J.v_jackknife(theta_fold) == pytest.approx(loop_vj(theta_fold.tolist()), rel=1e-12)
    assert J.v_mc(y_fold) == pytest.approx(loop_vmc(y_fold.tolist()), rel=1e-12)
    c2, bg = [0.04, 0.05, 0.03, 0.06, 0.05, 0.04], [20, 20, 10, 20, 40, 20]
    assert J.v_mc_graph(c2, bg) == pytest.approx(loop_vg(c2, bg), rel=1e-12)
    assert J.v_mc_graph(c2, 20) == pytest.approx(loop_vg(c2, [20] * 6), rel=1e-12)
    # a hand value: two folds, theta = (0, 2): V_J = 1/2 x (1 + 1) = 1
    assert J.v_jackknife([0.0, 2.0]) == pytest.approx(1.0)
    # y = [[1, 0], [0, 1]]: r = +-1/2, r - its fold mean = +-1/2; V_MC = 1/2 x (4 x 1/4) / (2 x 1) = 1/4
    assert J.v_mc([[1.0, 0.0], [0.0, 1.0]]) == pytest.approx(0.25)


def test_v_mc_reads_common_random_numbers_and_scales_with_b():
    _, y_fold, _ = arrays(D=5, B_fold=8)
    shift = np.linspace(-1, 1, 8)[:, None]                              # a replicate effect shared by the folds
    assert J.v_mc(y_fold + shift) == pytest.approx(J.v_mc(y_fold), rel=1e-10)
    assert J.v_mc(y_fold + np.arange(5.0)) == pytest.approx(J.v_mc(y_fold), rel=1e-10)    # a fold level
    assert J.v_mc(np.tile(y_fold[:, :1], (1, 5))) == pytest.approx(0.0, abs=1e-18)          # identical folds
    doubled = np.vstack([y_fold, y_fold])                               # twice the sum of squares at B = 16
    assert J.v_mc(doubled) == pytest.approx(J.v_mc(y_fold) * 2 * (8 * 7) / (16 * 15), rel=1e-10)


def test_interval_follows_the_formula():
    theta_fold, y_fold, y_full = arrays()
    D, B_fold, B_full = 6, 5, 12
    c2, bg, c0, bg0 = [0.04, 0.05, 0.03, 0.06, 0.05, 0.04], [20] * 6, 0.05, 999
    iv = J.interval(0.31, theta_fold, y_fold, y_full, df=3, B_full=B_full, graph=(c2, bg, c0, bg0))
    vj, vmc, vg = loop_vj(theta_fold.tolist()), loop_vmc(y_fold.tolist()), loop_vg(c2, bg)
    full = sample_variance(y_full.tolist()) / B_full
    V = max(vj - vmc - vg, vj / 2) + full + c0 / bg0
    assert (iv.V_J, iv.V_MC, iv.V_MC_g) == pytest.approx((vj, vmc, vg), rel=1e-12)
    assert iv.V == pytest.approx(V, rel=1e-12) and iv.se == pytest.approx(math.sqrt(V), rel=1e-12)
    assert iv.v == pytest.approx(B_fold * vmc, rel=1e-12) and iv.v == B_fold * iv.V_MC
    assert (iv.mc_full, iv.mc_g_full) == pytest.approx((full, c0 / bg0), rel=1e-12)
    t3, t5 = stats.t.ppf(0.975, 3), stats.t.ppf(0.975, D - 1)
    assert (iv.lower, iv.upper) == pytest.approx((0.31 - t3 * math.sqrt(V), 0.31 + t3 * math.sqrt(V)), rel=1e-12)
    assert (iv.lower_d1, iv.upper_d1) == pytest.approx((0.31 - t5 * math.sqrt(V), 0.31 + t5 * math.sqrt(V)), rel=1e-12)
    assert iv.estimate == 0.31 and iv.df == 3 and (iv.D, iv.B_fold) == (6, 5) and iv.finite
    # without a graph-null term (theta): no V_MC^g and no full-data graph term; B_full defaults to len(y_full)
    plain = J.interval(0.31, theta_fold, y_fold, y_full, df=3)
    assert plain.V_MC_g == 0 and plain.mc_g_full == 0
    assert plain.V == pytest.approx(max(vj - vmc, vj / 2) + full, rel=1e-12)
    # the divisor of the full-data term is B_full as given
    assert J.interval(0.31, theta_fold, y_fold, y_full, 3, 24).mc_full == pytest.approx(full / 2, rel=1e-12)
    assert stats.t.ppf(0.975, 7) == pytest.approx(2.365, abs=5e-4)      # the quantile that the key prints at df = 7


def test_switch_between_the_corrected_variance_and_half_of_v_j():
    theta_fold, y_fold, y_full = arrays()
    vj = loop_vj(theta_fold.tolist())
    small = y_fold * 1e-3                                               # Monte Carlo noise far below V_J
    lo = J.interval(0.0, theta_fold, small, y_full, 5)
    assert not lo.flag_mc and lo.V - lo.mc_full == pytest.approx(vj - loop_vmc(small.tolist()), rel=1e-12)
    scale = math.sqrt(0.8 * vj / loop_vmc(y_fold.tolist()))             # V_MC = 0.8 V_J > V_J / 2
    hi = J.interval(0.0, theta_fold, y_fold * scale, y_full, 5)
    assert hi.flag_mc and hi.V_MC == pytest.approx(0.8 * vj, rel=1e-10)
    assert hi.V - hi.mc_full == pytest.approx(vj / 2, rel=1e-12)
    # the graph-null component alone can cross the boundary
    quarter = math.sqrt(0.3 * vj / loop_vmc(y_fold.tolist()))
    c2 = [0.3 * vj * 6 / 25 * 20] * 6                                   # V_MC^g = 25/6 x c2/20 = 0.3 V_J
    both = J.interval(0.0, theta_fold, y_fold * quarter, y_full, 5, graph=(c2, 20, 0.0, 1))
    assert both.V_MC_g == pytest.approx(0.3 * vj, rel=1e-10) and both.flag_mc
    assert both.V - both.mc_full == pytest.approx(vj / 2, rel=1e-12)
    one = J.interval(0.0, theta_fold, y_fold * quarter, y_full, 5)
    assert not one.flag_mc and one.V - one.mc_full == pytest.approx(0.7 * vj, rel=1e-10)


# ----------------------------------------------------------------------------- null terms; non-finite inputs
def test_null_terms():
    tri = np.array([[10.0, 20.0], [30.0, 20.0], [20.0, 50.0]])
    y = J.y_theta(tri)
    assert y == pytest.approx(tri / np.array([20.0, 30.0])) and y.mean(axis=0) == pytest.approx([1.0, 1.0])
    assert J.y_theta(tri[:, 0]) == pytest.approx([0.5, 1.5, 1.0])
    null = np.array([[5.0, 10.0], [10.0, 10.0], [40.0, 25.0]])
    assert J.y_theta_cal(tri, null) == pytest.approx(np.log(tri / null))
    assert J.y_theta_cal(tri[:, 1], null[:, 1]) == pytest.approx([math.log(2), math.log(2), math.log(2)])
    assert np.isneginf(J.y_theta_cal([0.0, 4.0], [2.0, 2.0])[0])        # a zero count under the log
    assert np.all(np.isnan(J.y_theta([0.0, 0.0])))


def test_non_finite_inputs_give_a_non_finite_interval_and_wrong_shapes_an_error():
    theta_fold, y_fold, y_full = arrays()
    bad_fold, bad_y, bad_full = theta_fold.copy(), y_fold.copy(), y_full.copy()
    bad_fold[2], bad_y[1, 3], bad_full[0] = math.nan, -math.inf, math.inf
    cases = [J.interval(0.1, bad_fold, y_fold, y_full, 5), J.interval(0.1, theta_fold, bad_y, y_full, 5),
             J.interval(0.1, theta_fold, y_fold, bad_full, 5), J.interval(math.nan, theta_fold, y_fold, y_full, 5),
             J.interval(0.1, theta_fold, y_fold, y_full, 5, graph=([math.nan] * 6, 20, 0.1, 99)),
             J.interval(0.1, theta_fold, y_fold, y_full, 5, graph=([0.1] * 6, 20, 0.1, 0)),
             J.interval(0.1, theta_fold, y_fold, y_full, 0)]            # floor(D_Kish) - 1 = 0: no t quantile
    for iv in cases:
        assert not iv.finite and not (math.isfinite(iv.lower) or math.isfinite(iv.upper))
    assert not cases[0].flag_mc
    assert J.interval(0.1, theta_fold, y_fold, y_full, 0).V > 0         # the components are still reported
    with pytest.raises(ValueError):
        J.interval(0.1, theta_fold, y_fold[:, :5], y_full, 5)           # a fold without null terms
    with pytest.raises(ValueError):
        J.interval(0.1, theta_fold, y_fold[:1], y_full, 5)              # one fold replicate: no V_MC
    with pytest.raises(ValueError):
        J.interval(0.1, theta_fold[:1], y_fold[:, :1], y_full, 5)       # one fold
    with pytest.raises(ValueError):
        J.interval(0.1, theta_fold, y_fold, y_full, 5, graph=([0.1] * 5, 20, 0.1, 99))
