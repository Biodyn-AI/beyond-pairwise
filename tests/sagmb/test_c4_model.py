"""Tests of the C4 operating-characteristic model (sagmb.sim.c4_model), shared by register entries 10-13.

* the constants and the units of the approved package (39 floor units, 12 arm-E and 4 arm-B units, the rho = 0 cells
  of entry 12), the tetrachoric factors, the n_eff projection and the arm-G sizes of the register (the |E1(J)| of the
  committed design table); the truncation of the law of rel^ (7 SD, -0.5 and 0.999, renormalised);
* the Clopper-Pearson tables against the scalar definition of shared.mc_interval (a full scan up to n = 3,000, the
  boundary above) and its reference arithmetic; that they are the count tables of sagmb.sim.intervals (its scalar form
  at single n, no interval at n = 0 at any bound, a level outside (0, 1) refused); their size (any finite nmax >= 0,
  one cache entry per table, tables to the total R of a restated design whose pools exceed 60,000); the Korn-Graubard
  limit kg_upper against its closed forms and against the rule of sagmb.sim.intervals: kg_limits on the statistics of
  the same pools bit for bit (50,000 random pools, the 360,000 pools of the arm-H bound at the planning seed, and
  R_+ = 2, p_hat 0 and 1 and large N), korn_graubard on their replicate lists to 1e-13 relative (n_eff within the
  rounding bound of the two sums, which grows with R_+: numpy sums in buffers of 8,192 terms), the pools without an
  interval (N = 0, R_+ = 1) licensing under neither; counts whose N^2 overflows their integer type (int64 from
  N = 3,037,000,500, int32 from 46,341), where kg_upper's limit is wrong, and float32 and float16 counts, which it
  computes in single and half precision, are marked xfail;
* the planning outputs of the model at their seeds, reproduced to the printed digits at the noise factor the planning
  runs used (``A_PLAN``; the keys print 2.13, the module default): the quadrature refinement (panels of 0.25 SD
  against 0.05 SD equal to 1e-9, at both noise factors, with the values each printed), per-unit shares of the planning
  grid and of the exact law, the rel^ at which an equal pair passes the exclusion count with probability 1/2 (at both
  noise factors), entry 10 at nominal and its arm-H bound, entries 11 and 13, the exact enumeration of entry 13 at a
  floor of 0.50, the entry-12 counts E_c with their level pools (also as the planning reran them at 2.13) and the
  percentile-bootstrap coverage of an SD;
* the entry-12 tie: the R = 200 arm-G equal pairs at their own level have E_c = 50 within 1e-12, some below it by the
  exclusion factor (about 1e-12), and enter alone because each E_c is rounded to six decimals before it is compared
  with 50;
* arm F at a deff other than the design 8.3 (assoc.kappa_se_rule: n_c = |E4| / deff_F, deff_F = 1 + 4 (deff - 1)),
  the design deff giving the factor 8.3 / 30.2 bit for bit;
* a grid share above 1 by rounding (the 1,600-point grid at the (0.50, 0.50) units of entry 13), which the model draws
  of entries 11 and 13 clip at 1, and a share outside [0, 1] refused by the enumeration of entry 13;
* marked ``arithmetic`` (deselected by default; run alone with ``-m arithmetic``, about 4-8 min of one thread): the
  printed planning figures of the model listed here, at their seeds (entry 10 over 300,000 draws per n_eff, its
  projection to J* = 12 and 16, the arm-H bound and a protection case, and every entry-10 line of the planning print
  of the approved package on the planning grid: nominal at eight n_eff from 400 to 2,400, the arm-H bound, and the
  one-unit and protection cases at n_eff 482 / 602 / 964; entries 11 and 13 over up to 60 seeds; the share tables of
  the three integrations; the coverage of the SD bootstrap at every count), entry 10 at nominal as the planning reran
  it at 2.13 (the per-candidate and floor counts at n_eff 480, 602 and 964 and over 2,400,000 draws at n_eff 482), and
  a table to n = 2^18 = 262,144;
* marked ``data`` and ``key_files`` (run alone with ``-m key_files``): the numbers of the model occur in the drafted
  F1 key texts of the planning folder, outside the repository (the file hashes are printed on a failure), among them
  the truncation of the law of rel^ that the module's constants give; skipped when the folder is absent.

The reproductions are exact, so they hold for the numpy random streams of the locked numpy (requirements-sagmb.lock).

Run: ``cd repo && python -m pytest -q tests/sagmb/test_c4_model.py`` (about 17-32 s, 17 s of CPU)
"""
from __future__ import annotations

import csv
import json
import math

import numpy as np
import pytest
from scipy import special, stats

from sagmb import common
from sagmb.sim import c4_model as M
from sagmb.sim import intervals as I

# noise factor of the planning runs whose outputs are reproduced below (2.131 to three decimals): recomputed from the
# committed donor weights by a seeded split simulation; the keys print 2.13 (M.A_NOISE)
A_PLAN = 2.1313950644104906
UNITS = M.floor_units()
E1 = {5: 12638, 8: 12597, 12: 11290, 16: 6222}       # |E1(J)|, S1 values (register entry 10)
NEFF = {5: (482, 602, 964), 8: (480, 600, 961), 12: (431, 538, 861), 16: (237, 297, 475)}
SEEDS_A = (61, 201, 202, 203, 204)
SEEDS_B = tuple(range(301, 311))
SEEDS_10 = tuple(range(101, 111))


def slow(f):
    """The ``arithmetic`` marker (deselected by default, pytest.ini)."""
    return pytest.mark.arithmetic(f)


def fmt(values, nd: int) -> str:
    return " ".join(f"{v:.{nd}f}" for v in values)


def run_floor(ne, seeds, p_fun=M.nominal_noncoverage, q_fun=M.nominal_claim_floor, h_dep="indep", law=M.EXACT,
              a=A_PLAN):
    fls, pks = [], []
    for sd in seeds:
        fl, pk = M.sim_floor(UNITS, ne, p_fun, q_fun, sd, h_dep=h_dep, law=law, a=a)
        fls.append(fl)
        pks.append(pk)
    return np.concatenate(fls), np.concatenate(pks)


def floor_text(fl, pk, nd_pass: int, nd_p10: int, nd_rest: int) -> tuple[str, str, str]:
    """(per-candidate P(pass), P(floor = 0.10), P(<= 0.15) P(<= 0.25) P(= 0.50) P(= 0.80) P(none)) as printed."""
    s = M.floor_summary(fl, pk)
    rest = [s["le_0.15"], s["le_0.25"], s["floor"][0.5], s["floor"][0.8], s["none"]]
    return fmt(s["pass"], nd_pass), f"{s['floor'][0.1]:.{nd_p10}f}", fmt(rest, nd_rest)


def low15(u):
    return 0.075 if min(u[1], u[2]) <= 0.15 else 0.05


# ----------------------------------------------------------------------------- constants and units
def test_constants():
    assert (M.A_NOISE, M.C_SPLIT, M.C_BOOT, M.B_BOOT, M.MAX_EXCLUDED) == (2.13, 0.75, 1.10, 500, 25)
    assert (M.TRUNC_SD, M.TRUNC_LOW, M.TRUNC_HIGH) == (7.0, -0.5, 0.999)
    assert M.CANDIDATES == (0.10, 0.15, 0.25, 0.50, 0.80) and M.PREVALENCES == (0.05, 0.10, 0.25)
    assert M.CP_LEVEL == I.LEVEL == 0.95 and M.BOUND == 0.075 and M.CP_NMAX == 60000
    assert round(M.DEFF_F, 1) == 30.2 and M.DEFF_MAIN == 8.3
    # the printed f^2 of the planning runs, to the last digit
    assert M.F2 == {0.05: 4.465561456515724, 0.1: 2.922109751150291, 0.25: 1.856767469110269}
    assert [f"{M.F2[p]:.2f}" for p in M.PREVALENCES] == ["4.47", "2.92", "1.86"]
    assert M.attenuation(0.5) == pytest.approx(1 / 3.13) and M.attenuation(1.0) == 1.0


def test_floor_units_of_the_approved_package():
    assert len(UNITS) == 39
    levels = {lv: sum(u.level == lv for u in UNITS) for lv in M.CANDIDATES}
    assert levels == {0.10: 7, 0.15: 5, 0.25: 13, 0.50: 11, 0.80: 3}
    arm_a = [u for u in UNITS if u.arm == "A"]
    assert len(arm_a) == 27 and sum(u.R == 1000 for u in arm_a) == 19 and all(
        (u.R == 1000) == (u.level <= 0.25) for u in arm_a)
    for arm in ("F", "HCL", "HLM"):
        us = [u for u in UNITS if u.arm == arm]
        assert len(us) == 4 and all(u.R == (1000 if u.level == 0.25 else 500) for u in us)
    assert sum(u.R for u in UNITS) == 32000
    assert sum(u.rho == 0.2 for u in UNITS) == 17 and all(u.omega == 0.0 for u in UNITS if u.arm != "A")
    assert UNITS[0] == M.FloorUnit("A", 0.10, 0.10, 0.0, 0.0, 1000)
    assert UNITS[-1] == M.FloorUnit("HLM", 0.5, 0.5, 0.2, 0.0, 500)
    moved = M.with_r(UNITS, (0.80,), 1500, arms=("A",))
    assert [u.R for u in moved if u.level == 0.80] == [1500] * 3 and moved[:12] == UNITS[:12]


def test_other_units_and_cells():
    e = M.m_latent_units()
    assert len(e) == 12 and {u.R for u in e} == {700} and e[0] == M.LatentUnit(0.05, 0.25, 0.80, 0.0, 700)
    assert [tuple(u) for u in M.partial_units(0.10)] == [(0.25, 0.25, 0.0, 2500), (0.25, 0.25, 0.2, 2500),
                                                         (0.5, 0.5, 0.0, 1000), (0.5, 0.5, 0.2, 1000)]
    assert [u.R for u in M.partial_units(0.25, R_low=None)] == [1000] * 4
    assert len(M.partial_units(0.50)) == 2 and M.partial_units(0.80) == []
    cells = M.kappa_cells(M.arm_g_sizes(5, E1))
    assert len(cells) == 26 and [c.J for c in cells if c.arm == "G"] == [8] * 3 + [12] * 3 + [16] * 3
    assert {(c.arm, c.omega, c.level): c.R for c in cells if c.arm != "G"} == {
        ("A", 0.0, 0.10): 1000, ("A", 0.0, 0.15): 1000, ("A", 0.0, 0.25): 1000, ("A", 0.0, 0.50): 500,
        ("A", 0.0, 0.80): 500, ("A", 0.3, 0.10): 1000, ("A", 0.3, 0.25): 1000, ("A", 0.3, 0.50): 500,
        ("F", 0.0, 0.25): 1000, ("F", 0.0, 0.50): 500, ("HCL", 0.0, 0.25): 1000, ("HLM", 0.0, 0.25): 1000,
        ("HCL", 0.0, 0.50): 500, ("HLM", 0.0, 0.50): 500}
    assert sum(c.omega == 0.3 for c in cells) == 3
    assert all(c.R == 200 for c in cells if c.arm == "G")
    assert len(M.latent_kappa_cells(0.05)) == 6
    assert [c.pi for c in M.latent_kappa_cells(0.10)] == [0.1, 0.1, 0.25, 0.25]


def test_neff_projection_and_arm_g_sizes():
    with open(common.TABLES / "design_edge_sets.csv", newline="") as fh:   # committed design table
        rows = [r for r in csv.DictReader(fh) if r["dataset"] == "immune" and r["edge_set"] == "E1"]
    assert {int(r["j_min"]): int(r["n_pairs"]) for r in rows} == E1
    for J, want in NEFF.items():
        assert tuple(M.neff_projected(e4, J, E1) for e4 in (4000, 5000, 8000)) == want
    # |E4(J*)| <= |E1(J*)| caps n_eff at 1,523 / 1,518 / 1,360 / 750; n_eff 2,400 needs deff <= 5.3
    assert [M.neff_projected(E1[J], J, E1, J_ref=J) for J in (5, 8, 12, 16)] == [1523, 1518, 1360, 750]
    assert f"{E1[5] / 2400:.1f}" == "5.3"
    # arm G at n_eff |E1(J)| / |E1(J*)|: 1.00 / 0.89 / 0.49 (J* = 5), 1.00 / 0.90 / 0.49 (8), 1.12 / 1.12 / 0.55 (12)
    # and 2.03 / 2.02 / 1.81 (16)
    want = {5: "1.00 0.89 0.49", 8: "1.00 0.90 0.49", 12: "1.12 1.12 0.55", 16: "2.03 2.02 1.81"}
    for J, w in want.items():
        assert fmt(M.arm_g_sizes(J, E1).values(), 2) == w
    assert M.arm_g_sizes(5, E1, e4={5: 5000, 8: 4980, 12: 199, 16: 2460}) == {8: E1[8] / E1[5], 16: E1[16] / E1[5]}


# ----------------------------------------------------------------------------- Clopper-Pearson and Korn-Graubard
def _cp_up(x: int, n: int) -> float:
    return 1.0 if x >= n else float(stats.beta.ppf(0.975, x + 1, n - x))


def _cp_lo(x: int, n: int) -> float:
    return 0.0 if x <= 0 else float(stats.beta.ppf(0.025, x, n - x + 1))


@pytest.mark.parametrize("n", [0, 1, 2, 3, 20, 39, 40, 100, 125, 146, 200, 250, 325, 375, 500, 750, 1000, 1085, 3000,
                               12638, 32000, 59999, 60000])
def test_cp_tables_against_the_scalar_definition(n):
    t = M.cp_tables()
    xmax, xmin = int(t.xmax[n]), int(t.xmin[n])
    if n <= 3000:
        assert xmax == max([x for x in range(n + 1) if _cp_up(x, n) <= 0.075], default=-1)
        assert xmin == min([x for x in range(n + 1) if _cp_lo(x, n) > 0.075], default=n + 1)
    else:                        # the limits increase in x: the boundary decides
        assert _cp_up(xmax, n) <= 0.075 < _cp_up(xmax + 1, n)
        assert _cp_lo(xmin - 1, n) <= 0.075 < _cp_lo(xmin, n)


def test_cp_tables_reference_arithmetic():
    t = M.cp_tables()
    assert len(t.xmax) == len(t.xmin) == 60001 and not t.xmax.flags.writeable and not t.xmin.flags.writeable
    # shared.mc_interval: the largest count with an upper limit <= 0.075
    assert [int(t.xmax[n]) for n in (100, 200, 500, 1000, 2000, 3000)] == [2, 7, 25, 58, 126, 196]
    # planning band lines: x_max and P(pass) at 0.05 / 0.075 / 0.10
    band = {375: (18, "0.491", "0.024", "0.0002"), 750: (42, "0.801", "0.025", "0.0000"),
            1125: (66, "0.917", "0.019", "0.0000"), 1500: (92, "0.978", "0.023", "0.0000"),
            1750: (109, "0.990", "0.022", "0.0000"), 2250: (144, "0.999", "0.024", "0.0000")}
    for n, (x, p05, p075, p10) in band.items():
        got = [stats.binom.cdf(t.xmax[n], n, p) for p in (0.05, 0.075, 0.10)]
        assert (int(t.xmax[n]), f"{got[0]:.3f}", f"{got[1]:.3f}", f"{got[2]:.4f}") == (x, p05, p075, p10)
    # planning veto lines: the per-unit veto fires at x >= xmin; P(veto) at 0.05 / 0.10 / 0.15
    veto = {125: (17, "1.7e-04", "0.119", "0.706"), 250: (28, "6.6e-05", "0.292", "0.966"),
            500: (50, "3.6e-06", "0.522", "1.000"), 1000: (93, "1.3e-08", "0.784", "1.000")}
    for n, (x, p05, p10, p15) in veto.items():
        got = [stats.binom.sf(t.xmin[n] - 1, n, p) for p in (0.05, 0.10, 0.15)]
        assert (int(t.xmin[n]), f"{got[0]:.1e}", f"{got[1]:.3f}", f"{got[2]:.3f}") == (x, p05, p10, p15)
    # the count tables of shared.mc_interval (sagmb.sim.intervals) at single n; n = 0 has no interval, so no count
    # passes there and none vetoes
    for n in (0, 1, 47, 48, 1085, 12638, 32000, 60000):
        assert (int(t.xmax[n]), int(t.xmin[n])) == (I.max_passing_count(n, 0.075), I.min_vetoing_count(n, 0.075)), n
    assert (int(t.xmax[0]), int(t.xmin[0])) == (-1, 1) and (int(t.xmax[48]), int(t.xmax[47])) == (0, -1)
    small = M.cp_tables(3000)                             # the whole tables, which a larger table extends
    np.testing.assert_array_equal(small.xmax, I.passing_table(3000, 0.075))
    np.testing.assert_array_equal(small.xmin, I.vetoing_table(3000, 0.075))
    np.testing.assert_array_equal(t.xmax[:3001], small.xmax)
    np.testing.assert_array_equal(t.xmin[:3001], small.xmin)
    # a table runs over n = 0..nmax: any nmax >= 0 (the bisection converges at every n; -m arithmetic: 2^18)
    with pytest.raises(ValueError):
        M.cp_tables(-1)
    # one cache entry per table, however the arguments are passed (the model draws ask for cp_tables(60000))
    assert M.cp_tables(60000) is t and M.cp_tables(nmax=60000, bound=0.075, level=0.95) is t


def test_cp_tables_outside_the_model_domain():
    """Arguments that no model function passes (the model draws use bound 0.075 and level 0.95), as
    sagmb.sim.intervals defines them: n = 0 has no interval at any bound, so x_max[0] = -1 and x_min[0] = 1 also at a
    bound below 0, where no count passes and every count of n >= 1 vetoes (the lower limit 0 at x = 0 exceeds the
    bound), and at a bound of 1, where every count of n >= 1 passes and none vetoes; a level outside (0, 1), NaN
    included, has no two-sided interval and is refused."""
    # two small tables, so that the cache (four tables) keeps the 60,000 tables of the model draws
    below, at_one = M.cp_tables(10, bound=-0.1), M.cp_tables(10, bound=1.0)
    assert (below.xmax.tolist(), below.xmin.tolist()) == ([-1] * 11, [1] + [0] * 10)
    assert (at_one.xmax.tolist(), at_one.xmin.tolist()) == ([-1] + list(range(1, 11)), list(range(1, 12)))
    for level in (0.0, 1.0, 1.2, math.nan):
        with pytest.raises(ValueError):
            M.cp_tables(10, level=level)


def test_tables_sized_to_a_restated_design():
    """A design whose pools exceed 60,000 replicates gets tables to its total R (78,000 in each case here): R = 2,000
    in all 39 units of entry 10 at n_eff 964 (the pool of every unit at candidate 0.10 holds 61,359 assessable
    replicates on average, SD 59), R = 30,000 / 9,000 in entry 13 (its pool 64,500 on average) and the enumeration
    of entry 13 at R = 39,000 with share 1 (a pool of 78,000); a larger table extends the 60,000 one unchanged."""
    big = M.with_r(UNITS, M.CANDIDATES, 2000)
    assert sum(u.R for u in big) == 78000
    fl, pk = M.sim_floor(big, 964, M.nominal_noncoverage, M.nominal_claim_floor, 1, ndraw=10)
    assert fl.shape == (10,) and pk.shape == (10, 5) and set(fl[~np.isnan(fl)]) <= set(M.CANDIDATES)
    assert sum(u.R * (1 - M.category_probs(u, 964)[0]) for u in big) > 61000
    sh, ok = M.sim_partial(0.25, 482, M.nominal_noncoverage, M.nominal_claim_partial, 1, R=30000, R_low=9000, ndraw=10)
    assert ok.shape == (10,) and 2 * 9000 * sh[0] + 2 * 30000 * sh[2] > 64000
    assert abs(M.partial_enumeration(1.0, R=39000) - 1.0) < 1e-12
    t, big_t = M.cp_tables(), M.cp_tables(78000)
    assert len(big_t.xmax) == 78001
    np.testing.assert_array_equal(big_t.xmax[:60001], t.xmax)
    np.testing.assert_array_equal(big_t.xmin[:60001], t.xmin)
    assert _cp_up(int(big_t.xmax[78000]), 78000) <= 0.075 < _cp_up(int(big_t.xmax[78000]) + 1, 78000)


def test_kg_upper_closed_forms():
    p = 0.06
    # 50 clusters of two identical tests: n_eff = R_+ - 1 = 49
    assert M.kg_upper(np.array([0]), np.array([0]), np.array([50]), np.array([3]))[0] == pytest.approx(
        stats.beta.ppf(0.975, p * 49 + 1, 49 * (1 - p)), rel=1e-12)
    # 100 single tests: n_eff = N - 1
    assert M.kg_upper(np.array([100]), np.array([6]), np.array([0]), np.array([0]))[0] == pytest.approx(
        stats.beta.ppf(0.975, p * 99 + 1, 99 * (1 - p)), rel=1e-12)
    # no event: n_eff = R_+ clusters; an empty pool: 1; a pool of one cluster (R_+ < 2) has no Korn-Graubard
    # interval: 0.975 without an event (a single test or a pair), about 1 with one, so it never licenses
    up = M.kg_upper(np.array([10, 0, 0, 0, 1, 1]), np.array([0, 0, 0, 0, 0, 1]), np.array([20, 0, 1, 1, 0, 0]),
                    np.array([0, 0, 1, 0, 0, 0]))
    assert up[0] == pytest.approx(stats.beta.ppf(0.975, 1, 30), rel=1e-12) and up[1] == 1.0
    assert up[2] > 0.999 and up[5] > 0.999
    assert up[3] == pytest.approx(0.975, abs=1e-12) and up[4] == pytest.approx(0.975, abs=1e-12)
    assert np.all(up[1:] > M.BOUND)


# kg_upper against the Korn-Graubard rule of sagmb.sim.intervals.  kg_upper takes a pool as four counts: n_single single
# tests (m_r = 1, x_r 0 or 1), x_single of them with an event, and n_pair clusters of two tests with identical events
# (m_r = 2, x_r 0 or 2: the arm-H replicates of the dependence bound), x_pair of them with two.  kg_pool_stats gives the
# pool statistics of intervals.kg_limits from the same counts, kg_replicate_list the replicate list of
# intervals.korn_graubard; neither takes the degrees-of-freedom correction, which only a pooled real-data placebo rate
# takes (exception (3)).
KG_SEED = 20261113
KG_POOLS = 50_000
# the upper limits of korn_graubard and of the pool statistics: the Beta quantile (Boost's ibeta_inv in scipy) is
# iterative, and its result scatters about the exact quantile by up to about 6e-15 relative at n_eff 10^5 and 1.7e-14
# at 10^6 (a scan of neighbouring arguments); the n_eff difference (kg_neff_rel) moves the exact quantile by at most as
# much, relative (at a fixed p_hat the limit's elasticity in n_eff lies in [-1, 0] on a scan of p_hat and n_eff), and
# by under 1e-16 at the large-N case (elasticity -0.004): at most about 4e-14 at the sizes here (n_eff up to 1.05
# million), 1e-13 allowed
KG_LIST_REL = 1e-13
KG_LIST_MAX = 2_000_000           # replicate lists of pools up to 2 million tests (the large-N case: 1.2 million)


def kg_neff_rel(clusters) -> float:
    """The bound on the relative difference of the n_eff of korn_graubard and of the pool statistics at R_+ =
    ``clusters``.  Both take the same squares (x_r - p_hat m_r)^2 (a cluster's 4 times a single test's with the same
    events, exactly) and sum them differently.  korn_graubard's np.sum runs over buffers of 8,192 terms (numpy's
    default buffer size), pairwise within a buffer (at most 30 roundings on the path of a term) and adding the buffer
    sums one after another (one rounding per later buffer): at most 29 + ceil(R_+ / 8,192) roundings, a bound also for
    one pairwise tree over up to 2^21 terms.  kg_pool_stats sums per kind of cluster (at most 3), and the three
    operations from the sum S to n_eff, v_hat = R_+/(R_+ - 1) S / N^2 and p_hat (1 - p_hat) / v_hat, add at most 3 to
    each of the two.  In all k = 38 + ceil(R_+ / 8,192) roundings, each within 2^-53, so the two differ by at most
    k 2^-53 / (1 - k 2^-53) relative: 19.5 machine epsilons up to 8,192 clusters, at most 25.5 on the random pools
    (R_+ up to 105,000) and 86.5 at the 1.1 million of the large-N case (observed: at most 2.7 and 0.5)."""
    k = 38 + math.ceil(clusters / 8192)
    return k * 2.0 ** -53 / (1 - k * 2.0 ** -53)


def kg_pool_stats(n_single, x_single, n_pair, x_pair):
    """(N, sum x_r, R_+, sum_r (x_r - p_hat m_r)^2) of pools given as kg_upper's counts, the sum of squares per kind of
    cluster (its count times its square), the single tests first; p_hat = 0 at N = 0, which has no interval.  Arrays
    (one pool: length 1), so that the squares are numpy's array squares, as in kg_upper on sim_floor's arrays."""
    ns, xs, npair, xp = (np.atleast_1d(np.asarray(a, dtype=np.int64)) for a in (n_single, x_single, n_pair, x_pair))
    N, X, R = ns + 2 * npair, xs + 2 * xp, ns + npair
    p = X / np.maximum(N, 1)
    singles = xs * (1 - p) ** 2 + (ns - xs) * (0 - p) ** 2
    pairs = xp * (2 - 2 * p) ** 2 + (npair - xp) * (0 - 2 * p) ** 2
    return N, X, R, singles + pairs


def kg_replicate_list(n_single, x_single, n_pair, x_pair, rng, empty: int = 0):
    """The replicate list (x_r, m_r) of a pool in random order: its single tests and clusters, and ``empty`` replicates
    without a test (m_r = 0, not in R_+)."""
    sizes = [x_single, n_single - x_single, x_pair, n_pair - x_pair, empty]
    x, m = np.repeat([1, 0, 2, 0, 0], sizes), np.repeat([1, 1, 2, 2, 0], sizes)
    order = rng.permutation(x.size)
    return x[order], m[order]


def kg_random_pools(n: int = KG_POOLS, seed: int = KG_SEED):
    """n pools as int64 counts (the type sim_floor passes): a size scale log-uniform from 1 to 70,000, up to that many
    single tests and half as many clusters (no single test in a tenth of the pools, no cluster in a tenth), events at a
    rate of 0, 1, uniform on (0, 1) or uniform on (0, 0.15), the clusters at a rate of their own in a fifth of them."""
    rng = np.random.default_rng(seed)
    k = np.exp(rng.uniform(0.0, math.log(70_001), n)).astype(np.int64)
    ns = np.where(rng.random(n) < 0.1, 0, rng.integers(0, k + 1))
    npair = np.where(rng.random(n) < 0.1, 0, rng.integers(0, k // 2 + 1))
    kind = rng.integers(0, 5, n)
    rate = np.select([kind == 0, kind == 1, kind == 2], [0.0, 1.0, rng.uniform(0, 1, n)], rng.uniform(0, 0.15, n))
    return ns, rng.binomial(ns, rate), npair, rng.binomial(npair, np.where(kind == 4, rng.uniform(0, 0.15, n), rate))


def test_kg_upper_equals_kg_limits_on_random_pools():
    """kg_upper against intervals.kg_limits on the statistics of the same pools (50,000 random pools): equal bit for
    bit wherever there is a Korn-Graubard interval.  The tolerance is 0 because both run the same IEEE operations in
    the same order (p_hat = X / N, v_hat = R_+/(R_+ - 1) S / N^2, n_eff = min(N, p_hat (1 - p_hat) / v_hat), or R_+ at
    p_hat 0 and 1, x_eff = p_hat n_eff; kg_pool_stats' S is kg_upper's sum of squares) and one Beta quantile.  Where
    there is none (N = 0 or R_+ = 1) kg_limits gives NaN and kg_upper its convention, 1 at N = 0 and 0.975 (p_hat = 0)
    or about 1 (p_hat = 1) at R_+ = 1; neither passes the bound of the model, so a pool licenses under both or under
    neither."""
    ns, xs, npair, xp = kg_random_pools()
    up = M.kg_upper(ns, xs, npair, xp)
    N, X, R, S = kg_pool_stats(ns, xs, npair, xp)
    _, ul, ne = I.kg_limits(N, X, R, S)
    has = (N > 0) & (R >= 2)
    np.testing.assert_array_equal(np.isfinite(ul), has)
    # the Beta quantile first, so that a scipy in which they differ fails here: scipy.stats.beta.ppf (kg_upper) and
    # scipy.special.betaincinv (intervals.clopper_pearson) are one Boost routine, ibeta_inv, in the locked scipy, equal
    # on these arguments
    q = has & (X < N)
    xe = X[q] / N[q] * ne[q]
    np.testing.assert_array_equal(stats.beta.ppf(0.975, xe + 1, ne[q] - xe),
                                  special.betaincinv(xe + 1, ne[q] - xe, 0.975))
    np.testing.assert_array_equal(up[has], ul[has])
    # no interval: a single cluster has identical events, so p_hat is 0 or 1 there
    empty, one = N == 0, (N > 0) & (R == 1)
    assert not np.any(one & (X > 0) & (X < N))
    assert np.all(up[empty] == 1.0) and np.all(up[one & (X == 0)] == 0.975) and np.all(up[one & (X == N)] > 0.999)
    assert not np.any(up[~has] <= M.BOUND) and not np.any(ul[~has] <= M.BOUND)
    np.testing.assert_array_equal(up <= M.BOUND, ul <= M.BOUND)
    # the pools take every branch of both, on both sides of the bound
    mid = has & (X > 0) & (X < N)
    branches = {"N = 0": empty, "R_+ = 1, p_hat 0": one & (X == 0), "R_+ = 1, p_hat 1": one & (X == N),
                "R_+ = 2": has & (R == 2), "p_hat 0": has & (X == 0), "p_hat 1": has & (X == N),
                "single tests only": mid & (npair == 0), "clusters only": mid & (ns == 0),
                "licensing": mid & (up <= M.BOUND), "not licensing": mid & (up > M.BOUND)}
    counts = {k: int(v.sum()) for k, v in branches.items()}
    assert min(counts.values()) >= 20, counts


def test_kg_upper_equals_korn_graubard_on_replicate_lists():
    """kg_upper against intervals.korn_graubard on the replicate lists of 400 of those pools (each in random order,
    with up to three replicates without a test): the same N, sum x_r, R_+ and p_hat; n_eff within kg_neff_rel(R_+) of
    that of the pool statistics and the upper limit within KG_LIST_REL of kg_upper's (both relative; equal at p_hat 0
    and 1, where every square is 0); no interval exactly where kg_limits has none, and kg_upper not licensing there."""
    rng = np.random.default_rng(KG_SEED + 1)
    pick = rng.choice(KG_POOLS, 400, replace=False)
    ns, xs, npair, xp = (a[pick] for a in kg_random_pools())
    up = M.kg_upper(ns, xs, npair, xp)
    N, X, R, S = kg_pool_stats(ns, xs, npair, xp)
    _, ul, ne = I.kg_limits(N, X, R, S)
    for i in range(pick.size):
        r = I.korn_graubard(*kg_replicate_list(ns[i], xs[i], npair[i], xp[i], rng, int(rng.integers(0, 4))))
        assert (r.n_tests, r.events, r.clusters) == (N[i], X[i], R[i]), i
        assert r.has_interval == bool(np.isfinite(ul[i])), i
        if not r.has_interval:
            assert not up[i] <= M.BOUND, i
            continue
        assert r.rate == X[i] / N[i] and abs(r.n_eff - ne[i]) <= kg_neff_rel(R[i]) * ne[i], i
        assert abs(r.upper - up[i]) <= KG_LIST_REL * up[i], i
        if X[i] in (0, N[i]):
            assert (r.n_eff, r.upper) == (R[i], up[i]), i
    assert np.isnan(ul).sum() >= 20 and np.isfinite(ul).sum() >= 300


KG_EDGE = [  # (id, n_single, x_single, n_pair, x_pair)
    ("N0", 0, 0, 0, 0),
    # one cluster: no Korn-Graubard interval
    ("R1-single", 1, 0, 0, 0), ("R1-single-x1", 1, 1, 0, 0), ("R1-pair", 0, 0, 1, 0), ("R1-pair-x2", 0, 0, 1, 1),
    # two clusters, every combination (X = sum x_r)
    ("R2-ss-x0", 2, 0, 0, 0), ("R2-ss-x1", 2, 1, 0, 0), ("R2-ss-x2", 2, 2, 0, 0), ("R2-sp-x0", 1, 0, 1, 0),
    ("R2-sp-x1", 1, 1, 1, 0), ("R2-sp-x2", 1, 0, 1, 1), ("R2-sp-x3", 1, 1, 1, 1), ("R2-pp-x0", 0, 0, 2, 0),
    ("R2-pp-x2", 0, 0, 2, 1), ("R2-pp-x4", 0, 0, 2, 2),
    # p_hat 0 and 1 on larger pools
    ("p0-singles", 30_000, 0, 0, 0), ("p0-pairs", 0, 0, 3_000, 0), ("p0-mixed", 26_000, 0, 3_000, 0),
    ("p1-singles", 30_000, 30_000, 0, 0), ("p1-pairs", 0, 0, 3_000, 3_000), ("p1-mixed", 26_000, 26_000, 3_000, 3_000),
    # large N: 1.2 million tests, and 123,456,789, whose square is above 2^53 and so rounded (in both)
    ("N1.2e6", 1_000_000, 50_123, 100_000, 4_321), ("N1.2e8", 100_000_001, 4_999_999, 11_728_394, 600_001),
]


@pytest.mark.parametrize("n_single,x_single,n_pair,x_pair", [c[1:] for c in KG_EDGE], ids=[c[0] for c in KG_EDGE])
def test_kg_upper_edge_cases_against_intervals(n_single, x_single, n_pair, x_pair):
    """kg_upper against kg_limits (bit for bit) and korn_graubard (kg_neff_rel and KG_LIST_REL, replicate lists up to
    KG_LIST_MAX tests) at N = 0, R_+ = 1 and 2, p_hat 0 and 1 and large N.  N = 0 and R_+ = 1 have no Korn-Graubard
    interval: kg_limits gives NaN, korn_graubard no interval and kg_upper 1 (N = 0), 0.975 (p_hat = 0) or about 1
    (p_hat = 1), and none passes the bound of the model.  At p_hat 0 and 1, n_eff = R_+, and the upper limit is 1 at
    p_hat = 1."""
    up = float(M.kg_upper(*(np.array([v], dtype=np.int64) for v in (n_single, x_single, n_pair, x_pair)))[0])
    N, X, R, S = (v.item() for v in kg_pool_stats(n_single, x_single, n_pair, x_pair))
    _, ul, ne = I.kg_limits(N, X, R, S)
    r = None
    if N <= KG_LIST_MAX:
        r = I.korn_graubard(*kg_replicate_list(n_single, x_single, n_pair, x_pair, np.random.default_rng(KG_SEED), 2))
        assert (r.n_tests, r.events, r.clusters) == (N, X, R)
    if N == 0 or R == 1:
        assert math.isnan(ul) and not r.has_interval
        if N == 0:
            assert up == 1.0
        elif X == 0:
            assert up == 0.975
        else:
            assert up > 0.999
        assert not up <= M.BOUND and not ul <= M.BOUND
        return
    assert up == ul
    if X in (0, N):
        assert ne == R and (X == 0 or up == 1.0)
    if r is not None:
        assert r.has_interval and abs(r.n_eff - ne) <= kg_neff_rel(R) * ne and abs(r.upper - up) <= KG_LIST_REL * up


KG_OVERFLOW = ("kg_upper squares N in the integer type of its counts (np.maximum(N, 1) ** 2), which wraps once N^2 "
               "exceeds the type's range (int64 from N = 3,037,000,500, int32 from 46,341), and returns 1 or another "
               "limit above the one of intervals.kg_limits, which works in floating point; sim_floor passes int64 "
               "counts of pools of at most twice the design's total R, so no pool of the model is affected")


@pytest.mark.parametrize("dtype,n", [
    (np.int64, 3_037_000_499),
    pytest.param(np.int64, 3_037_000_500, marks=pytest.mark.xfail(strict=True, reason=KG_OVERFLOW)),
    (np.int32, 46_340),
    pytest.param(np.int32, 46_341, marks=pytest.mark.xfail(strict=True, reason=KG_OVERFLOW)),
    (np.float64, 3_037_000_500)], ids=["int64", "int64-overflow", "int32", "int32-overflow", "float64"])
def test_kg_upper_at_the_range_of_its_count_type(dtype, n):
    """A pool of N = n tests (1,000 clusters, 50 with events, and n - 2,000 single tests, a twentieth with an event)
    given to kg_upper as counts of ``dtype``, against kg_limits on its statistics: 3,037,000,499 and 46,340 are the
    largest N whose square int64 and int32 hold; float64 counts do not wrap."""
    counts = (n - 2_000, (n - 2_000) // 20, 1_000, 50)
    up = M.kg_upper(*(np.array([v], dtype=dtype) for v in counts))[0]
    _, ul, _ = I.kg_limits(*kg_pool_stats(*counts))
    assert up == ul[0]


KG_PRECISION = ("kg_upper computes p_hat, the sum of squares, v_hat and n_eff in the floating type of its counts, so "
                "float32 counts give a limit up to about 2e-7 (relative) away from the one of intervals.kg_limits, "
                "which works in float64, on either side of it, and change the licensing decision of a pool whose "
                "limit is that close to the bound; float16 counts (integers exact to 2,048) give limits up to about "
                "0.2% away below N = 256, from which N^2 overflows to inf (v_hat 0, so n_eff = N: limits up to 35% "
                "lower, licensing pools that kg_limits does not), and NaN at p_hat = 1 (the 1e-9 floor of the second "
                "Beta parameter is 0 in float16); sim_floor passes int64 counts, so no pool of the model is affected")


@pytest.mark.xfail(strict=True, reason=KG_PRECISION)
@pytest.mark.parametrize("dtype,counts", [(np.float32, (1_844, 114, 1, 1)), (np.float32, (3_251, 215, 5, 0)),
                                          (np.float16, (73, 1, 121, 5)), (np.float16, (5, 5, 0, 0))],
                         ids=["float32-licenses", "float32-does-not-license", "float16-overflow", "float16-p_hat-1"])
def test_kg_upper_on_float32_and_float16_counts(dtype, counts):
    """Pools given to kg_upper as counts of ``dtype``, against kg_limits on their statistics: as float32 counts, two
    pools whose kg_limits limit is within 1e-9 of the bound (0.0749999994, which licenses, and 0.0750000006, which does
    not); as float16 counts, a pool of 315 tests (kg_limits: n_eff 164.6 and limit 0.0756; kg_upper: n_eff N and limit
    0.0616, which licenses) and one of five single tests with an event each (kg_limits 1, kg_upper NaN)."""
    with np.errstate(over="ignore"):                  # float16: N^2 overflows from N = 256 (KG_PRECISION)
        up = M.kg_upper(*(np.array([v], dtype=dtype) for v in counts))[0]
    _, ul, _ = I.kg_limits(*kg_pool_stats(*counts))
    assert (up <= M.BOUND) == (ul[0] <= M.BOUND) and up == ul[0]


# ----------------------------------------------------------------------------- shares and the quadrature
def test_law_and_rng_arguments():
    with pytest.raises(ValueError):
        M.Law("trapezoid")
    with pytest.raises(ValueError):
        M.Law(panel=0.0)
    with pytest.raises(ValueError):
        M.Law("grid", points=1)
    with pytest.raises(ValueError):
        M.sim_floor(UNITS, 482, M.nominal_noncoverage, M.nominal_claim_floor, 1, ndraw=10, h_dep="partial")
    for bad in (None, 1.5, True, "61"):
        with pytest.raises(TypeError):
            M.sim_partial(0.25, 482, M.nominal_noncoverage, M.nominal_claim_partial, bad, ndraw=10)
    a = M.sim_partial(0.25, 482, M.nominal_noncoverage, M.nominal_claim_partial, 51, ndraw=500)[1]
    b = M.sim_partial(0.25, 482, M.nominal_noncoverage, M.nominal_claim_partial, np.random.default_rng(51),
                      ndraw=500)[1]
    np.testing.assert_array_equal(a, b)
    assert M.sim_m_latent(0.80, 482, M.nominal_noncoverage, M.nominal_claim_m_latent, 1) == (None, None)


def test_truncated_law_of_rel_hat():
    """rel^ ~ N(rel, (0.75 k (1 - rel^2))^2 / n_eff) truncated to [max(-0.5, rel - 7 SD), min(0.999, rel + 7 SD)], SD
    the standard deviation of that normal law, and renormalised (register entry 10, assoc.kappa_se_rule): both ends
    bind for the tetrachoric factor of pi = 0.05 at rel 0.50 and n_eff 237, neither for a continuous property at rel
    0.25 and n_eff 482; the quadrature nodes and the planning grid span the interval, their weights summing to 1."""
    for rel, ne, k, binds in ((0.50, 237, M.F2[0.05], (True, True)), (0.25, 482, 1.0, (False, False))):
        s = M.split_sd(rel, ne, k)
        assert s == pytest.approx(0.75 * k * (1 - rel ** 2) / math.sqrt(ne), rel=1e-14)
        lo, hi = M._bounds(rel, s)
        assert (lo, hi) == (max(-0.5, rel - 7 * s), min(0.999, rel + 7 * s))
        assert (lo == -0.5, hi == 0.999) == binds
        x, w, _ = M.quadrature_nodes(rel, ne, k, lo - 1.0)      # a threshold below the support: the whole law
        assert lo < x.min() and x.max() < hi and w.sum() == pytest.approx(1.0, abs=1e-12)
        xs, d, _ = M.grid_points(rel, ne, k)
        assert (xs[0], xs[-1]) == (lo, hi) and d.sum() == pytest.approx(1.0, abs=1e-12)


REFINE = [((0.50, 0.50, 0.50, 0.50, 482, 0.05), "0.23019281"), ((0.25, 0.80, 0.25, 0.50, 482, 0.05), "0.49999988"),
          ((0.25, 0.25, 0.25, 0.25, 482, None), "0.25000000"), ((0.10, 0.10, 0.10, 0.10, 482, None), "0.00018033"),
          ((0.15, 0.15, 0.15, 0.15, 964, None), "0.24998187")]
# the refinement as the planning reran it at the keys' 2.13, to 12 decimals: the first two shares above and E_c / R of
# four entry-12 cells (arm F (0.25, 0.25) at n_eff 482, n_e = 482 x 8.3 / 30.2; arm A (0.10, 0.10) at 861; arm A
# (0.15, 0.15) at 475; arm A (0.10, 0.80) at 482, each at its own level)
REFINE_KEYS = [((0.50, 0.50, 0.50, 0.50, 482, 0.05), "0.230382518070"),
               ((0.25, 0.80, 0.25, 0.50, 482, 0.05), "0.499999882516"),
               ((0.25, 0.25, 0.25, 0.25, 482 * M.DEFF_MAIN / M.DEFF_F, None), "0.042519852557"),
               ((0.10, 0.10, 0.10, 0.10, 861, None), "0.007502151327"),
               ((0.15, 0.15, 0.15, 0.15, 475, None), "0.049848883632"),
               ((0.10, 0.80, 0.10, 0.10, 482, None), "0.046135976970")]


def test_quadrature_refinement():
    """Panels of 0.25 SD against 0.05 SD equal to 1e-9, at the planning noise factor and at the keys' 2.13, with the
    values each run printed."""
    fine = M.Law(panel=0.05)
    for a, cases, nd in ((A_PLAN, REFINE, 8), (M.A_NOISE, REFINE, None), (M.A_NOISE, REFINE_KEYS, 12)):
        for (rx, ry, tx, ty, ne, pi), printed in cases:
            sy = M.F2[pi] if pi else 1.0
            v1 = M.pair_share(rx, ry, tx, ty, ne, sy=sy, a=a)
            v2 = M.pair_share(rx, ry, tx, ty, ne, sy=sy, law=fine, a=a)
            assert abs(v1 - v2) < 1e-9, (a, rx, ry, tx, ty, ne)
            if nd is not None:
                assert f"{v1:.{nd}f}" == f"{v2:.{nd}f}" == printed, (a, rx, ry, tx, ty, ne)
    # own-level share of an equal (0.50, 0.50) pair at n_eff 602: the grid counts the point at the threshold in full
    assert f"{M.pair_share(0.5, 0.5, 0.5, 0.5, 602, law=M.GRID801, a=A_PLAN):.5f}" == "0.25350"
    assert f"{M.pair_share(0.5, 0.5, 0.5, 0.5, 602, a=A_PLAN):.5f}" == "0.25000"


def test_equal_pair_exclusion_threshold():
    """The rel^ at which an equal pair (both properties at rel^) passes the union exclusion count, at most 25 of the B =
    500 bootstrap replicates with rel*_X <= 0 or rel*_Y <= 0, with probability 1/2: the first point of a 0.00005 grid
    at or above 1/2, at n_eff 482 / 602 / 964 (J* = 5) and 480 / 961 (the ends of J* = 8), as the planning printed it
    at both noise factors; at n_eff 482 the probability is 0.05 at about 0.174, 0.013 at 0.17 and 0.95 at about
    0.197."""
    xs = np.arange(0.0005, 0.6, 0.00005)

    def p_pass(x, ne, a):
        p0 = M._p_nonpositive(np.atleast_1d(np.asarray(x, dtype=float)), ne, 1.0, a)
        return M.exclusion_ok(1 - (1 - p0) ** 2)

    want = {M.A_NOISE: "0.1853 0.1678 0.1355 0.1857 0.1357", A_PLAN: "0.1854 0.1679 0.1356 0.1858 0.1358"}
    for a, w in want.items():
        assert fmt([xs[np.argmax(p_pass(xs, ne, a) >= 0.5)] for ne in (482, 602, 964, 480, 961)], 4) == w, a
    assert fmt(p_pass([0.174, 0.17, 0.197], 482, M.A_NOISE), 3) == "0.052 0.013 0.948"


# per-unit shares (planning grid / 1,600-point even grid / exact law): entry 11 (each pi, then (0.25, 0.80) and (0.50,
# 0.50)) and entry 13 ((0.25, 0.25), (0.50, 0.50)) at floors 0.25 and 0.50
SHARES = {
    482: {(11, 0.25): "0.50349/0.50000/0.50000 0.46110/0.46009/0.46039 0.50349/0.50000/0.50000 "
                      "0.50207/0.49862/0.50000 0.50349/0.50000/0.50000 0.50349/0.50000/0.50000",
          (13, 0.25): "0.25350/0.25000/0.25000 1.00000/1.00000/1.00000",
          (11, 0.50): "0.23216/0.23005/0.23019 0.25279/0.24931/0.25000 0.25350/0.25000/0.25000",
          (13, 0.50): "0.25350/0.25000/0.25000"},
    602: {(11, 0.25): "0.50349/0.50000/0.50000 0.49875/0.49850/0.49813 0.50349/0.50000/0.50000 "
                      "0.50349/0.50000/0.50000 0.50349/0.50000/0.50000 0.50349/0.50000/0.50000",
          (13, 0.25): "0.25350/0.25000/0.25000 1.00000/1.00000/1.00000",
          (11, 0.50): "0.25112/0.24925/0.24907 0.25350/0.25000/0.25000 0.25350/0.25000/0.25000",
          (13, 0.50): "0.25350/0.25000/0.25000"},
    964: {(11, 0.25): "0.49651/0.50000/0.50000 0.49852/0.49842/0.50000 0.49651/0.50000/0.50000 "
                      "0.50349/0.50000/0.50000 0.49651/0.50000/0.50000 0.50349/0.50000/0.50000",
          (13, 0.25): "0.24652/0.25000/0.25000 1.00000/1.00000/1.00000",
          (11, 0.50): "0.25100/0.24921/0.25000 0.25350/0.25000/0.25000 0.25350/0.25000/0.25000",
          (13, 0.50): "0.25350/0.25000/0.25000"},
}
LAWS3 = (M.GRID801, M.EVEN1600, M.EXACT)


def share_args(entry: int, floor: float):
    """(rx, ry, tx, ty, sy) of the units of entry 11 or 13 at a floor, in the planning order."""
    if entry == 11:
        return [(x, m, max(floor, 0.25), max(floor, 0.50), M.F2[pi]) for pi in M.PREVALENCES
                for (x, m) in ((0.25, 0.80), (0.50, 0.50)) if min(x, m) >= floor - 1e-9]
    t = max(floor, 0.25)
    return [(x, x, t, t, 1.0) for x in (0.25, 0.50) if x >= floor - 1e-9]


def shares_text(ne, entry, floor, laws):
    return " ".join("/".join(f"{M.pair_share(rx, ry, tx, ty, ne, sy=sy, law=lw, a=A_PLAN):.5f}" for lw in laws)
                    for (rx, ry, tx, ty, sy) in share_args(entry, floor))


def _drop_even(text: str) -> str:
    return " ".join(f"{v.split('/')[0]}/{v.split('/')[2]}" for v in text.split())


def test_shares_at_n_eff_482():
    """The planning share table at n_eff 482, planning grid and exact law (the even grid under -m arithmetic)."""
    for (entry, floor), printed in SHARES[482].items():
        assert shares_text(482, entry, floor, (M.GRID801, M.EXACT)) == _drop_even(printed), (entry, floor)


def test_category_probabilities():
    for ne in (237, 482, 1523):
        for u in UNITS[::5]:
            pr = M.category_probs(u, ne)
            assert pr.shape == (6,) and np.all(pr >= 0) and pr.sum() == pytest.approx(1.0, abs=1e-12)
    # arm F at the larger deff 30.2: its shares are those of arm A at n_eff 8.3 / 30.2 times smaller
    f25 = next(u for u in UNITS if u.arm == "F")
    a25 = next(u for u in UNITS if u.arm == "A" and u.level == 0.25 and u.rel_y == 0.25)
    np.testing.assert_array_equal(M.category_probs(f25, 482), M.category_probs(a25, 482 * 8.3 / M.DEFF_F))


# ----------------------------------------------------------------------------- entry 10
def test_entry10_nominal_at_the_planning_seed():
    """n_eff 482, seed 61 (20,000 draws): exact law | planning grid, as printed."""
    printed = {M.EXACT: ("0.090 0.894 0.911 0.495 0.060", "0.090", "0.8976 0.9871 0.0063 0.0005 0.0060"),
               M.GRID801: ("0.091 0.895 0.912 0.508 0.060", "0.091", "0.8987 0.9895 0.0056 0.0001 0.0047")}
    for law, want in printed.items():
        fl, pk = run_floor(482, (61,), law=law)
        assert floor_text(fl, pk, 3, 3, 4) == want, law
    s = M.floor_summary(fl, pk)
    assert s["n"] == 20000 and sum(s["floor"].values()) + s["none"] == pytest.approx(1.0)


def test_entry10_arm_h_bound_at_the_planning_seed():
    """The (L, M) pair repeats the (C, L) pair and the pools with arm H take the Korn-Graubard limit: planning grid,
    n_eff 482, seed 61."""
    fl, pk = run_floor(482, (61,), h_dep="full", law=M.GRID801)
    assert f"{pk[:, 2].mean():.4f} / {np.mean(fl <= 0.15):.4f}" == "0.6465 / 0.8942"
    assert floor_text(fl, pk, 3, 3, 3) == ("0.090 0.890 0.647 0.324 0.059", "0.090", "0.894 0.958 0.013 0.001 0.027")


def test_entry10_arm_h_bound_with_the_limits_of_intervals(monkeypatch):
    """The arm-H bound at the planning seed (above) with the upper limit of intervals.kg_limits in kg_upper's place:
    the two are equal bit for bit on every pool of the 20,000 draws that holds arm-H units (360,000 pools, each with a
    Korn-Graubard interval), and the draws print the planning figures."""
    real, sizes = M.kg_upper, []

    def from_intervals(n_single, x_single, n_pair, x_pair):
        up = real(n_single, x_single, n_pair, x_pair)
        _, ul, _ = I.kg_limits(*kg_pool_stats(n_single, x_single, n_pair, x_pair))
        np.testing.assert_array_equal(ul, up)
        sizes.append(up.size)
        return ul

    with monkeypatch.context() as mp:
        mp.setattr(M, "kg_upper", from_intervals)
        fl, pk = run_floor(482, (61,), h_dep="full", law=M.GRID801)
    assert sum(sizes) == 360_000
    assert f"{pk[:, 2].mean():.4f} / {np.mean(fl <= 0.15):.4f}" == "0.6465 / 0.8942"
    assert floor_text(fl, pk, 3, 3, 3) == ("0.090 0.890 0.647 0.324 0.059", "0.090", "0.894 0.958 0.013 0.001 0.027")


# ----------------------------------------------------------------------------- entries 11 and 13
def run11(floor, ne, pf, qf, R, seed, law, a=A_PLAN):
    _, pm = M.sim_m_latent(floor, ne, pf, qf, seed, R=R, law=law, a=a)
    return float(np.mean(pm == 0.05)), float(np.mean(~np.isnan(pm)))


def run13(floor, ne, pf, qf, R, R_low, seed, law, a=A_PLAN):
    _, ok = M.sim_partial(floor, ne, pf, qf, seed, R=R, R_low=R_low, law=law, a=a)
    return float(ok.mean())


def test_entries_11_and_13_at_the_planning_seeds():
    """n_eff 482: entry 11 (R = 700) at seeds 41 and 71, entry 13 (R = 2,500 / 1,000) at seed 51; planning grid |
    exact law, floors 0.25 and 0.50."""
    p, q11, q13 = M.nominal_noncoverage, M.nominal_claim_m_latent, M.nominal_claim_partial
    want = {0.25: ("0.959 | 0.960", "0.996 | 0.996", "0.996 | 0.996", "0.955 | 0.952"),
            0.50: ("0.229 | 0.229", "0.384 | 0.371", "0.375 | 0.370", "0.179 | 0.172")}
    for floor, (pi41, ass71, ass41, t51) in want.items():
        r41 = [run11(floor, 482, p, q11, 700, 41, lw) for lw in (M.GRID801, M.EXACT)]
        r71 = [run11(floor, 482, p, q11, 700, 71, lw) for lw in (M.GRID801, M.EXACT)]
        r51 = [run13(floor, 482, p, q13, 1000, 2500, 51, lw) for lw in (M.GRID801, M.EXACT)]
        assert f"{r41[0][0]:.3f} | {r41[1][0]:.3f}" == pi41
        assert f"{r71[0][1]:.3f} | {r71[1][1]:.3f}" == ass71
        assert f"{r41[0][1]:.3f} | {r41[1][1]:.3f}" == ass41
        assert f"{r51[0]:.3f} | {r51[1]:.3f}" == t51


def test_partial_enumeration_at_floor_050():
    """Entry 13 at a floor of 0.50 by exact enumeration: the grid share 0.25350 -> 0.1766, the exact one 0.25 ->
    0.1721."""
    for law, want in ((M.GRID801, "0.25350 -> 0.1766"), (M.EXACT, "0.25000 -> 0.1721")):
        s = M.pair_share(0.5, 0.5, 0.5, 0.5, 482, law=law, a=A_PLAN)
        assert f"{s:.5f} -> {M.partial_enumeration(s):.4f}" == want
    assert M.partial_enumeration(0.25) == pytest.approx(0.17205220329900475, abs=1e-15)


def test_grid_shares_above_one_by_rounding(monkeypatch):
    """A grid share is not clipped: on the 1,600-point grid the (0.50, 0.50) units of entry 13 at a threshold of 0.25
    have a share above 1 by rounding at n_eff 964 (the planning grid and the exact law at most 1), which the model
    draws of entry 13 clip at 1 rather than pass to the binomial draws (a ValueError there); entry 11 clips the same
    way (no grid share of its units exceeds 1, so the share is set here).  The enumeration of entry 13 refuses a share
    outside [0, 1], NaN included, for which it returned 0."""
    above = M.pair_share(0.5, 0.5, 0.25, 0.25, 964, law=M.EVEN1600)
    assert 1 < above < 1 + 1e-14
    assert M.pair_share(0.5, 0.5, 0.25, 0.25, 964, law=M.GRID801) <= 1 and M.pair_share(0.5, 0.5, 0.25, 0.25, 964) == 1
    sh, ok = M.sim_partial(0.25, 964, M.nominal_noncoverage, M.nominal_claim_partial, 1, ndraw=10, law=M.EVEN1600)
    assert sh.max() <= 1 and ok.shape == (10,) and sh[2] == sh[3] == 1.0      # the two (0.50, 0.50) units
    with monkeypatch.context() as mp:
        mp.setattr(M, "latent_share", lambda *args, **kwargs: math.nextafter(1.0, 2.0))
        sh, pm = M.sim_m_latent(0.25, 482, M.nominal_noncoverage, M.nominal_claim_m_latent, 1, ndraw=10)
    assert sh.tolist() == [1.0] * 12 and pm.shape == (10,)
    for bad in (1 + 1e-15, -1e-16, math.nan):
        with pytest.raises(ValueError):
            M.partial_enumeration(bad)
    assert M.partial_enumeration(0.0) == 0.0


# ----------------------------------------------------------------------------- entry 12
def ec_label(c: M.KappaCell) -> str:
    if c.estimator == "P-latent":
        return f"E({c.rel_x},{c.rel_y},pi{c.pi})"
    if c.omega:
        return f"{c.arm}({c.rel_x},{c.rel_y},omega{c.omega})"
    return f"{c.arm}{c.J if c.arm == 'G' else ''}({c.rel_x},{c.rel_y})"


def ec_text(cells, floor, ne, a=A_PLAN, law=M.EXACT, **deff) -> str:
    """The planning print of E_c by level: cells to 9 decimals and, at a level with a cell below 50 (rounded to six
    decimals), the count below 50 and the pool sum."""
    rows = [(c, M.expected_count(c, floor, ne, law=law, a=a, **deff)) for c in cells]
    by_level = {}
    for c, e in rows:
        if e is not None:
            by_level.setdefault(c.level, []).append((c, e))
    txt = []
    for lv, cs in sorted(by_level.items()):
        low = [e for _, e in cs if M.round_count(e) < 50]
        tot = sum(e for _, e in cs)
        txt.append(f"level {lv}: " + ", ".join(f"{ec_label(c)} {e:.9f}" for c, e in cs)
                   + (f" | below 50: {len(low)}; pool {tot:.3f}" if low else ""))
    return " || ".join(txt)


# the planning print of E_c under the exact law (cells of the approved package; arm G at |E1(J)| / |E1(J*)|)
EC_LINES = [
    ("P", 5, 482, 0.25,
     "level 0.25: A(0.25,0.25) 250.000000000, A(0.25,0.8) 500.000000000, A(0.25,0.25,omega0.3) 250.000000000, "
     "F(0.25,0.25) 42.245369592, HCL(0.25,0.25) 250.000000000, HLM(0.25,0.25) 250.000000000, G8(0.25,0.25) "
     "50.000000000, G12(0.25,0.25) 50.000000000, G16(0.25,0.25) 48.305260845 | below 50: 2; pool 1690.551 || level "
     "0.5: A(0.5,0.5) 500.000000000, A(0.5,0.5,omega0.3) 500.000000000, F(0.5,0.5) 499.994262482, HCL(0.5,0.5) "
     "500.000000000, HLM(0.5,0.5) 500.000000000, G8(0.5,0.5) 200.000000000, G12(0.5,0.5) 200.000000000, G16(0.5,0.5) "
     "199.999999999 || level 0.8: A(0.8,0.8) 500.000000000"),
    ("P", 5, 482, 0.10,
     "level 0.1: A(0.1,0.1) 0.180331511, A(0.1,0.8) 45.897733950, A(0.1,0.1,omega0.3) 0.180331511, G8(0.1,0.8) "
     "9.103123700, G12(0.1,0.8) 6.886615506, G16(0.1,0.8) 1.779613692 | below 50: 6; pool 64.028 || level 0.15: "
     "A(0.15,0.15) 53.559068294, A(0.15,0.8) 400.485037238 || level 0.25: A(0.25,0.25) 990.150130958, A(0.25,0.8) "
     "997.118193241, A(0.25,0.25,omega0.3) 990.150130958, F(0.25,0.25) 42.258381626, HCL(0.25,0.25) 990.150130958, "
     "HLM(0.25,0.25) 990.150130958, G8(0.25,0.25) 197.955549095, G12(0.25,0.25) 193.682136146, G16(0.25,0.25) "
     "78.772412791 | below 50: 1; pool 5470.387 || level 0.5: A(0.5,0.5) 500.000000000, A(0.5,0.5,omega0.3) "
     "500.000000000, F(0.5,0.5) 499.994263352, HCL(0.5,0.5) 500.000000000, HLM(0.5,0.5) 500.000000000, G8(0.5,0.5) "
     "200.000000000, G12(0.5,0.5) 200.000000000, G16(0.5,0.5) 200.000000000 || level 0.8: A(0.8,0.8) 500.000000000"),
    ("P", 16, 237, 0.25,
     "level 0.25: A(0.25,0.25) 241.348157093, A(0.25,0.8) 499.963215106, A(0.25,0.25,omega0.3) 241.348157093, "
     "F(0.25,0.25) 2.694097002, HCL(0.25,0.25) 241.348157093, HLM(0.25,0.25) 241.348157093, G5(0.25,0.25) "
     "50.000000000, G8(0.25,0.25) 50.000000000, G12(0.25,0.25) 50.000000000 | below 50: 1; pool 1618.050 || level 0.5: "
     "A(0.5,0.5) 499.999999997, A(0.5,0.5,omega0.3) 499.999999997, F(0.5,0.5) 456.670955653, HCL(0.5,0.5) "
     "499.999999997, HLM(0.5,0.5) 499.999999997, G5(0.5,0.5) 200.000000000, G8(0.5,0.5) 200.000000000, G12(0.5,0.5) "
     "200.000000000 || level 0.8: A(0.8,0.8) 500.000000000"),
    ("P-latent", 5, 482, 0.25,
     "level 0.25: E(0.25,0.8,pi0.05) 349.999916455, E(0.25,0.8,pi0.1) 350.000000000, E(0.25,0.8,pi0.25) 350.000000000 "
     "|| level 0.5: E(0.5,0.5,pi0.05) 322.269938530, E(0.5,0.5,pi0.1) 349.999999996, E(0.5,0.5,pi0.25) 350.000000000"),
    ("P-latent", 5, 482, 0.50,
     "level 0.5: E(0.5,0.5,pi0.05) 161.134969574, E(0.5,0.5,pi0.1) 174.999999998, E(0.5,0.5,pi0.25) 175.000000000"),
    ("P-latent", 16, 237, 0.50,
     "level 0.5: E(0.5,0.5,pi0.05) 85.889708529, E(0.5,0.5,pi0.1) 172.142426139, E(0.5,0.5,pi0.25) 175.000000000"),
]
# the same prints as the planning reran them at the keys' noise factor 2.13 (the module default)
EC_LINES_KEYS = [
    ("P", 5, 482, 0.25,
     "level 0.25: A(0.25,0.25) 250.000000000, A(0.25,0.8) 500.000000000, A(0.25,0.25,omega0.3) 250.000000000, "
     "F(0.25,0.25) 42.519852557, HCL(0.25,0.25) 250.000000000, HLM(0.25,0.25) 250.000000000, G8(0.25,0.25) "
     "50.000000000, G12(0.25,0.25) 50.000000000, G16(0.25,0.25) 48.339403785 | below 50: 2; pool 1690.859 || level "
     "0.5: A(0.5,0.5) 500.000000000, A(0.5,0.5,omega0.3) 500.000000000, F(0.5,0.5) 499.994335662, HCL(0.5,0.5) "
     "500.000000000, HLM(0.5,0.5) 500.000000000, G8(0.5,0.5) 200.000000000, G12(0.5,0.5) 200.000000000, G16(0.5,0.5) "
     "199.999999999 || level 0.8: A(0.8,0.8) 500.000000000"),
    ("P", 5, 482, 0.10,
     "level 0.1: A(0.1,0.1) 0.182937017, A(0.1,0.8) 46.135976970, A(0.1,0.1,omega0.3) 0.182937017, G8(0.1,0.8) "
     "9.150432517, G12(0.1,0.8) 6.923758103, G16(0.1,0.8) 1.790280700 | below 50: 6; pool 64.366 || level 0.15: "
     "A(0.15,0.15) 53.975579927, A(0.15,0.8) 401.464426004 || level 0.25: A(0.25,0.25) 990.244345702, A(0.25,0.8) "
     "997.142070600, A(0.25,0.25,omega0.3) 990.244345702, F(0.25,0.25) 42.533321182, HCL(0.25,0.25) 990.244345702, "
     "HLM(0.25,0.25) 990.244345702, G8(0.25,0.25) 197.975021556, G12(0.25,0.25) 193.733605932, G16(0.25,0.25) "
     "79.038722620 | below 50: 1; pool 5471.400 || level 0.5: A(0.5,0.5) 500.000000000, A(0.5,0.5,omega0.3) "
     "500.000000000, F(0.5,0.5) 499.994336555, HCL(0.5,0.5) 500.000000000, HLM(0.5,0.5) 500.000000000, G8(0.5,0.5) "
     "200.000000000, G12(0.5,0.5) 200.000000000, G16(0.5,0.5) 200.000000000 || level 0.8: A(0.8,0.8) 500.000000000"),
    ("P", 16, 237, 0.25,
     "level 0.25: A(0.25,0.25) 241.521534670, A(0.25,0.8) 499.964617948, A(0.25,0.25,omega0.3) 241.521534670, "
     "F(0.25,0.25) 2.714360668, HCL(0.25,0.25) 241.521534670, HLM(0.25,0.25) 241.521534670, G5(0.25,0.25) "
     "50.000000000, G8(0.25,0.25) 50.000000000, G12(0.25,0.25) 50.000000000 | below 50: 1; pool 1618.765 || level "
     "0.5: A(0.5,0.5) 499.999999997, A(0.5,0.5,omega0.3) 499.999999997, F(0.5,0.5) 456.890847070, HCL(0.5,0.5) "
     "499.999999997, HLM(0.5,0.5) 499.999999997, G5(0.5,0.5) 200.000000000, G8(0.5,0.5) 200.000000000, G12(0.5,0.5) "
     "200.000000000 || level 0.8: A(0.8,0.8) 500.000000000"),
    ("P-latent", 5, 482, 0.25,
     "level 0.25: E(0.25,0.8,pi0.05) 349.999917761, E(0.25,0.8,pi0.1) 350.000000000, E(0.25,0.8,pi0.25) "
     "350.000000000 || level 0.5: E(0.5,0.5,pi0.05) 322.535524693, E(0.5,0.5,pi0.1) 349.999999996, E(0.5,0.5,pi0.25) "
     "350.000000000"),
    ("P-latent", 5, 482, 0.50,
     "level 0.5: E(0.5,0.5,pi0.05) 161.267762649, E(0.5,0.5,pi0.1) 174.999999998, E(0.5,0.5,pi0.25) 175.000000000"),
    ("P-latent", 16, 237, 0.50,
     "level 0.5: E(0.5,0.5,pi0.05) 85.994397799, E(0.5,0.5,pi0.1) 172.190421439, E(0.5,0.5,pi0.25) 175.000000000"),
]
EC_CASES = [(A_PLAN, *x) for x in EC_LINES] + [(M.A_NOISE, *x) for x in EC_LINES_KEYS]
EC_IDS = [f"{'a_plan' if a == A_PLAN else 'a2.13'}-{e}-J{j}-{n}-{f}" for a, e, j, n, f, _ in EC_CASES]


def _cells(estimator: str, J: int):
    return M.kappa_cells(M.arm_g_sizes(J, E1)) if estimator == "P" else M.latent_kappa_cells(0.05)


@pytest.mark.parametrize("a,estimator,J,ne,floor,printed", EC_CASES, ids=EC_IDS)
def test_expected_counts_reproduce_the_planning_print(a, estimator, J, ne, floor, printed):
    """At the default deff and at the design deff 8.3 passed explicitly (the n_eff of the register are at 8.3)."""
    cells = _cells(estimator, J)
    assert ec_text(cells, floor, ne, a=a) == printed
    assert ec_text(cells, floor, ne, a=a, deff=8.3) == printed


def test_kappa_units_at_n_eff_482():
    """J* = 5, n_eff 482, floor 0.25: the cells at or above 50 enter alone (G12 among them, below 50 before its
    rounding), arm F (0.25, 0.25) and G16 enter through the level-0.25 pool (1,690.551)."""
    cells = M.kappa_cells(M.arm_g_sizes(5, E1))
    counts = [(c, M.expected_count(c, 0.25, 482, a=A_PLAN)) for c in cells]
    units = M.kappa_units(counts)
    alone = [ec_label(u.cells[0]) for u in units if u.kind == "cell"]
    assert len(alone) == 16 and "G12(0.25,0.25)" in alone and "F(0.25,0.25)" not in alone
    pools = [u for u in units if u.kind == "pool"]
    assert len(pools) == 1 and pools[0].level == 0.25 and len(pools[0].cells) == 9
    assert f"{pools[0].expected:.3f}" == "1690.551" and M.pool_label("P", pools[0].level) == "pool=P,level=0.25"
    g12 = next(e for c, e in counts if c.arm == "G" and c.J == 12 and c.level == 0.25)
    assert g12 < 50 and M.round_count(g12) == 50.0           # decided by the six-decimal rounding


@pytest.mark.parametrize("a", [M.A_NOISE, A_PLAN], ids=["a2.13", "a_plan"])
def test_expected_count_tie_at_r200(a):
    """The R = 200 arm-G equal pairs at their own level have E_c = 50 within 1e-12, some below it by the exclusion
    factor (about 1e-12), and enter alone after the six-decimal rounding, at every J* and n_eff of the register; the
    exception is arm G (0.25, 0.25) on E4 at J = 16 at the lower two n_eff of J* = 5, 8 and 12, below 50 (48.3 and
    49.995 at the planning noise factor), which enters through its level pool.  Exactly, E_c <= 50 (the truncated law
    is symmetric about the cell's level and the exclusion factor is at most 1), so a computed value at or above 50 is
    rounding excess (under 1e-13 here) and no assertion depends on its sign; the exclusion factor puts the three
    (0.25, 0.25) cells on E4 at J = 12 at the lowest n_eff of J* = 5, 8 and 16 (n_e about 430) 7e-13 to 9e-13 below
    50, whatever the panel width."""
    below, far = [], []
    for J, nes in NEFF.items():
        cells = M.kappa_cells(M.arm_g_sizes(J, E1))
        for i, ne in enumerate(nes):
            for floor in (0.25, 0.50):
                counts = [(c, M.expected_count(c, floor, ne, a=a)) for c in cells]
                alone = {(c.J, c.level) for u in M.kappa_units(counts) if u.kind == "cell" for c in u.cells
                         if c.arm == "G"}
                for c, e in counts:
                    if c.arm != "G" or c.rel_x != c.rel_y or c.level != floor:
                        continue
                    if c.J == 16 and floor == 0.25 and J != 16 and i < 2:
                        assert 48 < e < 50 and M.round_count(e) < 50 and (16, 0.25) not in alone, (J, ne, e)
                        if a == A_PLAN:
                            printed = f"{e:.1f}" if i == 0 else f"{e:.3f}"
                            assert printed == ("48.3", "49.995")[i], (J, ne, e)
                        continue
                    assert abs(e - 50) < 1e-12 and M.round_count(e) == 50.0, (J, ne, c, e)
                    assert (c.J, c.level) in alone
                    below.append(e < 50)
                    if e < 50 - 3e-13:                # beyond the rounding noise: the exclusion factor
                        far.append((J, ne, c.J))
    assert len(below) == 66 and any(below)
    assert far == [(5, 482, 12), (8, 480, 12), (16, 237, 12)]


def test_kappa_units_rounding_rule():
    c = [M.KappaCell("P", "A", 0.10, 0.10, 1000), M.KappaCell("P", "A", 0.10, 0.80, 1000),
         M.KappaCell("P", "G", 0.10, 0.80, 200, 0.5, J=16), M.KappaCell("P", "A", 0.25, 0.25, 1000),
         M.KappaCell("P", "G", 0.25, 0.25, 200, 0.9, J=12), M.KappaCell("P", "A", 0.15, 0.15, 1000)]
    units = M.kappa_units([(c[0], 0.2), (c[1], 49.99999999999895), (c[2], 1.0), (c[3], 250.0),
                           (c[4], 49.9999994), (c[5], None)])
    assert [(u.kind, u.level, len(u.cells)) for u in units] == [("cell", 0.10, 1), ("cell", 0.25, 1),
                                                                ("pool", 0.10, 3), ("pool", 0.25, 2)]
    assert units[0].cells == (c[1],) and units[2].expected == pytest.approx(51.2)
    # a level pool whose sum is below 50 does not enter; a level without a cell below 50 has no pool
    assert M.kappa_units([(c[0], 0.2), (c[2], 49.5)]) == []
    assert [u.kind for u in M.kappa_units([(c[3], 50.0), (c[4], 50.0000001)])] == ["cell", "cell"]
    assert M.round_count(49.99999999999895) == 50.0 and M.round_count(49.9999994) == 49.999999
    # half up on the shortest decimal form, where Python's round works on the binary value (49.0 here)
    assert M.round_count(49.0000005) == 49.000001 and round(49.0000005, 6) == 49.0
    assert M.round_count(49.9999995) == 50.0 and M.round_count(0.1234565, 6) == 0.123457
    assert M.pool_label("P", 0.10) == "pool=P,level=0.1" and M.pool_label("P-latent", 0.5) == "pool=P-latent,level=0.5"


def test_arm_f_at_another_deff(monkeypatch):
    """assoc.kappa_se_rule: n_c = |E4(J_c)| / deff_c, deff_c - 1 = (P_T / |E4(J_c)|) s_T^2 + (P_G / |E4(J_c)|) s_G^2,
    and the shares of arm F (0.4 and 0.2) are twice those of the other arms (0.2 and 0.1), so deff_F = 1 + 4 (deff -
    1) and n_e = n_eff deff / deff_F in arm F at any deff of the main structure.  At |E4| = 3,460 and deff 7.0 (n_eff
    494.3, n_F = 3,460 / 25 = 138.4) arm F (0.25, 0.25) at R = 1,000 has E_c = 51.25 at a floor of 0.25 and enters
    alone (47.34 with the design factor 8.3 / 30.2, which would leave it to its level pool); at |E4| = 4,000 and deff
    6.0, 169.48 (151.31).  The design deff gives the factor 8.3 / 30.2 bit for bit."""
    cell = M.KappaCell("P", "F", 0.25, 0.25, 1000)
    ne = 3460 / 7.0
    e = M.expected_count(cell, 0.25, ne, deff=7.0)
    assert e == pytest.approx(1000 * M.pair_share(0.25, 0.25, 0.25, 0.25, 3460 / 25.0), rel=1e-12)
    assert f"{e:.2f} {M.expected_count(cell, 0.25, ne):.2f}" == "51.25 47.34"
    assert [u.kind for u in M.kappa_units([(cell, e)])] == ["cell"]
    ne6 = 4000 / 6.0
    assert f"{M.expected_count(cell, 0.25, ne6, deff=6.0):.2f} {M.expected_count(cell, 0.25, ne6):.2f}" == (
        "169.48 151.31")
    # the other cells and units of the main structure keep n_eff; entry 10 reads arm F at n_F too
    a_cell = M.KappaCell("P", "A", 0.25, 0.25, 1000)
    assert M.expected_count(a_cell, 0.25, ne, deff=7.0) == M.expected_count(a_cell, 0.25, ne)
    f25 = next(u for u in UNITS if u.arm == "F")
    a25 = next(u for u in UNITS if u.arm == "A" and u.level == 0.25 and u.rel_y == 0.25)
    assert M.unit_neff(f25, ne, 7.0) == pytest.approx(138.4, rel=1e-12) and M.unit_neff(a25, ne, 7.0) == ne
    np.testing.assert_array_equal(M.category_probs(f25, ne, deff=7.0), M.category_probs(a25, M.unit_neff(f25, ne, 7.0)))
    seen, real = [], M.category_probs

    def spy(u, neff, law=M.EXACT, a=M.A_NOISE, deff=M.DEFF_MAIN):
        seen.append(deff)
        return real(u, neff, law, a, deff)

    with monkeypatch.context() as mp:                     # sim_floor passes its deff to every unit
        mp.setattr(M, "category_probs", spy)
        M.sim_floor(UNITS, ne, M.nominal_noncoverage, M.nominal_claim_floor, 1, ndraw=10, deff=7.0)
    assert seen == [7.0] * len(UNITS)
    # the design deff: n_eff 8.3 / 30.2 in both evaluation orders of the earlier code, bit for bit
    assert M.deff_arm_f() == M.deff_arm_f(8.3) == M.DEFF_F
    for n in (237, 482, 602, 964, 1523):
        assert M.unit_neff(f25, n, 8.3) == M.unit_neff(f25, n) == n * 8.3 / M.DEFF_F
        assert M.expected_count(cell, 0.25, n, deff=8.3) == M.expected_count(cell, 0.25, n) == (
            1000 * M.pair_share(0.25, 0.25, 0.25, 0.25, n * (8.3 / M.DEFF_F)))
    for bad in (0.99, float("nan")):
        with pytest.raises(ValueError):
            M.expected_count(cell, 0.25, 482, deff=bad)
        with pytest.raises(ValueError):
            M.unit_neff(a25, 482, bad)


def test_sd_limit_coverage_at_the_planning_seed():
    """Percentile-bootstrap 97.5% limit of an SD (true SD 1, 2,000 resamples), seed 20261027: n = 7 then n = 16,
    1,000 trials each, on one stream."""
    rg = np.random.default_rng(20261027)
    for n, want in ((7, "0.705 1.221 0.380"), (16, "0.846 1.231 0.354")):
        ks = M.sd_limit_trials(n, 1000, rg)
        assert fmt([np.mean(ks >= 1), ks.mean(), np.mean(ks >= 1.3)], 3) == want, n


def test_floor_summary():
    fl = np.array([0.10, 0.15, np.nan, 0.25, 0.50, 0.15, 0.80, np.nan])
    pk = np.zeros((8, 5), bool)
    pk[:, 1] = True
    s = M.floor_summary(fl, pk)
    assert s["n"] == 8 and s["pass"] == [0.0, 1.0, 0.0, 0.0, 0.0]
    assert s["floor"] == {0.10: 0.125, 0.15: 0.25, 0.25: 0.125, 0.50: 0.125, 0.80: 0.125}
    assert (s["le_0.15"], s["le_0.25"], s["none"]) == (0.375, 0.5, 0.25)


# ----------------------------------------------------------------------------- full validation (-m arithmetic)
# entry 10 at nominal, exact law, per n_eff: seeds 61, 201-204 (100,000 draws), 301-310 (200,000) and pooled; as
# printed (per-candidate P(pass); P(floor = 0.10); P(<= 0.15), P(<= 0.25), P(= 0.50), P(= 0.80), P(none))
NOMINAL_4D = {
    400: [("0.0486 0.7167 0.8940 0.4959 0.0600", "0.0486", "0.7229 0.9674 0.0160 0.0010 0.0156"),
          ("0.0488 0.7155 0.8931 0.4972 0.0609", "0.0488", "0.7220 0.9665 0.0167 0.0010 0.0159"),
          ("0.0488 0.7159 0.8934 0.4968 0.0606", "0.0488", "0.7223 0.9668 0.0165 0.0010 0.0158")],
    482: [("0.0909 0.8951 0.9098 0.4972 0.0595", "0.0909", "0.8982 0.9883 0.0055 0.0003 0.0060"),
          ("0.0914 0.8954 0.9105 0.4979 0.0600", "0.0914", "0.8987 0.9884 0.0056 0.0004 0.0056"),
          ("0.0913 0.8953 0.9103 0.4977 0.0599", "0.0913", "0.8985 0.9884 0.0055 0.0003 0.0057")],
    602: [("0.1863 0.9735 0.9407 0.5001 0.0602", "0.1863", "0.9753 0.9978 0.0011 0.0001 0.0010"),
          ("0.1856 0.9733 0.9414 0.4985 0.0595", "0.1856", "0.9751 0.9975 0.0012 0.0000 0.0013"),
          ("0.1858 0.9734 0.9411 0.4990 0.0598", "0.1858", "0.9751 0.9976 0.0011 0.0001 0.0012")],
    964: [("0.6768 0.9857 0.9753 0.4981 0.0591", "0.6768", "0.9935 0.9997 0.0001 0.0000 0.0002"),
          ("0.6736 0.9857 0.9758 0.4999 0.0590", "0.6736", "0.9937 0.9997 0.0001 0.0000 0.0002"),
          ("0.6747 0.9857 0.9757 0.4993 0.0590", "0.6747", "0.9936 0.9997 0.0001 0.0000 0.0002")],
}
# seed 61 alone (3 / 3 / 4 decimals) and the five seeds 61, 201-204 (P(<= 0.15), P(<= 0.25), P(= 0.50), P(none)):
# planning grid | exact law
SEED61 = {
    400: (("0.048 0.717 0.899 0.511 0.061", "0.048", "0.7232 0.9677 0.0159 0.0008 0.0156"),
          ("0.047 0.719 0.892 0.499 0.061", "0.047", "0.7245 0.9687 0.0149 0.0008 0.0156"),
          "0.7218 0.9678 0.0161 0.0153", "0.7229 0.9674 0.0160 0.0156"),
    602: (("0.188 0.975 0.941 0.503 0.060", "0.188", "0.9768 0.9982 0.0008 0.0001 0.0008"),
          ("0.183 0.972 0.941 0.501 0.062", "0.183", "0.9739 0.9978 0.0011 0.0001 0.0011"),
          "0.9759 0.9980 0.0009 0.0010", "0.9753 0.9978 0.0011 0.0010"),
    964: (("0.674 0.988 0.975 0.508 0.060", "0.674", "0.9949 0.9998 0.0001 0.0000 0.0001"),
          ("0.670 0.987 0.975 0.498 0.064", "0.670", "0.9940 0.9998 0.0001 0.0000 0.0001"),
          "0.9941 0.9998 0.0001 0.0002", "0.9935 0.9997 0.0001 0.0002"),
    482: (None, None, "0.9014 0.9890 0.0055 0.0053", "0.8982 0.9883 0.0055 0.0060"),
}


def _five(fl):
    return fmt([np.mean(fl <= 0.15), np.mean(fl <= 0.25), np.mean(fl == 0.50), np.mean(np.isnan(fl))], 4)


@slow
@pytest.mark.parametrize("ne", [400, 482, 602, 964])
def test_arith_entry10_nominal(ne):
    fa, pa = run_floor(ne, SEEDS_A)
    fb, pb = run_floor(ne, SEEDS_B)
    got = [floor_text(fa, pa, 4, 4, 4), floor_text(fb, pb, 4, 4, 4),
           floor_text(np.concatenate([fa, fb]), np.concatenate([pa, pb]), 4, 4, 4)]
    assert got == NOMINAL_4D[ne]
    grid61, exact61, grid5, exact5 = SEED61[ne]
    assert _five(fa) == exact5
    if exact61 is not None:
        assert floor_text(fa[:20000], pa[:20000], 3, 3, 4) == exact61
        fg, pg = run_floor(ne, SEEDS_A, law=M.GRID801)
        assert floor_text(fg[:20000], pg[:20000], 3, 3, 4) == grid61 and _five(fg) == grid5
    else:
        assert _five(run_floor(ne, SEEDS_A, law=M.GRID801)[0]) == grid5


# entry 10 at nominal as the planning reran it at the keys' 2.13 (exact law): the pass counts of the five candidates and
# the floor counts (0.10 / 0.15 / 0.25 / 0.50 / 0.80 / none), over seeds 61, 201-204 at n_eff 480, 602 and 964 and over
# the two groups of 60 seeds 12001-12060 and 13001-13060 at n_eff 482 (2,400,000 draws)
KEYS_A_NOMINAL = {
    480: (SEEDS_A, [9074, 89547, 90897, 49965, 5972], [9074, 80823, 8921, 590, 26, 566]),
    602: (SEEDS_A, [18536, 97278, 94056, 49992, 6056], [18536, 78960, 2298, 94, 8, 104]),
    964: (SEEDS_A, [67799, 98599, 97653, 49965, 5949], [67799, 31561, 607, 15, 1, 17]),
    482: (tuple(range(12001, 12061)) + tuple(range(13001, 13061)), [220351, 2151802, 2183888, 1198305, 143831],
          [220351, 1939286, 212459, 13799, 793, 13312]),
}


@slow
@pytest.mark.parametrize("ne", [480, 602, 964, 482])
def test_arith_entry10_nominal_at_the_keys_noise_factor(ne):
    seeds, want_pass, want_floor = KEYS_A_NOMINAL[ne]
    fl, pk = run_floor(ne, seeds, a=M.A_NOISE)
    floors = [int(np.sum(fl == c)) for c in M.CANDIDATES] + [int(np.isnan(fl).sum())]
    assert [int(v) for v in pk.sum(0)] == want_pass and floors == want_floor
    if ne == 482:            # the four-decimal figures of the low-resolution flag, with their 95% intervals
        n = fl.size

        def txt(x):
            return f"{x / n:.4f} ({stats.beta.ppf(0.025, x, n - x + 1):.4f}-{stats.beta.ppf(0.975, x + 1, n - x):.4f})"

        assert (txt(want_pass[1]), txt(want_floor[0] + want_floor[1])) == ("0.8966 (0.8962-0.8970)",
                                                                           "0.8998 (0.8995-0.9002)")


@slow
def test_arith_cp_tables_at_a_large_size():
    """A table to n = 2^18 = 262,144 (over eight times the approved package's total R) converges at its top count: with
    bound 1 every upper limit passes, so x_max[n] = n at every n >= 1 (-1 at n = 0, which has no interval), and no
    lower limit exceeds 1, so x_min[n] = n + 1."""
    nmax = 2 ** 18
    t = M.cp_tables(nmax, bound=1.0)
    assert len(t.xmax) == nmax + 1 and t.xmax[0] == -1
    np.testing.assert_array_equal(t.xmax[1:], np.arange(1, nmax + 1))
    np.testing.assert_array_equal(t.xmin, np.arange(nmax + 1) + 1)


# entry 10 at J* = 12 and 16 (|E4| projected from J = 5), exact law, seeds 61, 201-204: per-candidate P(pass); P(floor =
# 0.10), P(<= 0.15), P(<= 0.25), P(= 0.50), P(none)
LOW_NEFF = [(12, 4000, "3,573", 431, "0.062 0.798 0.897 0.501 0.061", "0.062 0.803 0.976 0.012 0.011"),
            (12, 5000, "4,467", 538, "0.130 0.949 0.924 0.499 0.059", "0.130 0.951 0.995 0.002 0.003"),
            (12, 8000, "7,147", 861, "0.524 0.987 0.974 0.500 0.060", "0.524 0.991 1.000 0.000 0.000"),
            (16, 4000, "1,969", 237, "0.000 0.212 0.869 0.500 0.060", "0.000 0.212 0.891 0.055 0.051"),
            (16, 5000, "2,462", 297, "0.000 0.385 0.884 0.498 0.060", "0.000 0.385 0.926 0.037 0.035"),
            (16, 8000, "3,939", 475, "0.087 0.886 0.907 0.498 0.060", "0.087 0.889 0.987 0.007 0.006")]


@slow
@pytest.mark.parametrize("J,e4,e4_txt,ne,pc,figs", LOW_NEFF, ids=[f"J{x[0]}-{x[3]}" for x in LOW_NEFF])
def test_arith_entry10_projected_j(J, e4, e4_txt, ne, pc, figs):
    assert f"{e4 * E1[J] / E1[5]:,.0f}" == e4_txt and M.neff_projected(e4, J, E1) == ne
    fl, pk = run_floor(ne, SEEDS_A)
    s = M.floor_summary(fl, pk)
    assert fmt(s["pass"], 3) == pc
    assert fmt([s["floor"][0.1], s["le_0.15"], s["le_0.25"], s["floor"][0.5], s["none"]], 3) == figs


# arm-H full-dependence bound (candidate 0.25 passes / P(floor <= 0.15)): planning grid at seed 61 | exact law at
# seeds 61, 201-204; protection with every unit of level <= 0.15 at 0.075 (P(floor <= 0.15) / P(floor = 0.25) /
# P(none)): planning grid at seed 62 | exact law at seeds 62, 211-214
ARM_H = {482: ("0.6465 / 0.8942", "0.6346 / 0.8939", "0.0312 / 0.8807 / 0.0413", "0.0329 / 0.8764 / 0.0427"),
         602: ("0.7274 / 0.9737", "0.7163 / 0.9715", "0.0350 / 0.9118 / 0.0242", "0.0360 / 0.9061 / 0.0272"),
         964: ("0.8490 / 0.9931", "0.8487 / 0.9915", "0.0426 / 0.9370 / 0.0095", "0.0403 / 0.9373 / 0.0107")}


@slow
@pytest.mark.parametrize("ne", [482, 602, 964])
def test_arith_entry10_arm_h_bound_and_protection(ne):
    want = ARM_H[ne]
    for law, seeds, w in ((M.GRID801, (61,), want[0]), (M.EXACT, SEEDS_A, want[1])):
        fl, pk = run_floor(ne, seeds, h_dep="full", law=law)
        assert f"{pk[:, 2].mean():.4f} / {np.mean(fl <= 0.15):.4f}" == w, law
    for law, seeds, w in ((M.GRID801, (62,), want[2]), (M.EXACT, (62, 211, 212, 213, 214), want[3])):
        fl, _ = run_floor(ne, seeds, p_fun=low15, law=law)
        assert f"{np.mean(fl <= 0.15):.4f} / {np.mean(fl == 0.25):.4f} / {np.mean(np.isnan(fl)):.4f}" == w, law


# every entry-10 line of the planning print of the approved package (planning grid, 20,000 draws, three decimals):
# per-candidate P(pass) and P(floor = 0.10), P(<= 0.15), P(<= 0.25), P(= 0.50), P(= 0.80), P(none) at nominal (seed
# 61) and under the arm-H bound (seed 61); the floor figures of the one-unit and protection cases at seed 62, of every
# claim unit at 0.075 at seed 63 and of one level-0.10 unit at 0.10 at seed 64
PACKAGE_NOMINAL = {
    400: ("0.048 0.717 0.899 0.511 0.061", "0.048 0.723 0.968 0.016 0.001 0.016"),
    482: ("0.091 0.895 0.912 0.508 0.060", "0.091 0.899 0.989 0.006 0.000 0.005"),
    602: ("0.188 0.975 0.941 0.503 0.060", "0.188 0.977 0.998 0.001 0.000 0.001"),
    723: ("0.325 0.984 0.967 0.512 0.061", "0.325 0.986 0.999 0.000 0.000 0.000"),
    964: ("0.674 0.988 0.975 0.508 0.060", "0.674 0.995 1.000 0.000 0.000 0.000"),
    1205: ("0.921 0.987 0.977 0.510 0.060", "0.921 0.999 1.000 0.000 0.000 0.000"),
    1523: ("0.993 0.985 0.977 0.508 0.062", "0.993 1.000 1.000 0.000 0.000 0.000"),
    2400: ("0.997 0.989 0.976 0.512 0.061", "0.997 1.000 1.000 0.000 0.000 0.000")}
PACKAGE_ARM_H = {482: ("0.090 0.890 0.647 0.324 0.059", "0.090 0.894 0.958 0.013 0.001 0.027"),
                 602: ("0.187 0.972 0.727 0.320 0.059", "0.187 0.974 0.990 0.003 0.000 0.006"),
                 964: ("0.673 0.986 0.849 0.318 0.059", "0.673 0.993 0.998 0.000 0.000 0.002")}


def one_a10(p):
    """Non-coverage p in the arm-A (0.10, 0.10) unit at rho 0 and omega 0, 0.05 elsewhere."""
    return lambda u: p if (u[0] == "A" and u[1] == u[2] == 0.10 and u[3] == 0.0 and u[4] == 0.0) else 0.05


PACKAGE_CASES = [  # (case, p_fun, q_fun, seed)
    ("one level-0.10 unit at 0.075", one_a10(0.075), M.nominal_claim_floor, 62),
    ("all level-0.10 units at 0.075", lambda u: 0.075 if min(u[1], u[2]) == 0.10 else 0.05, M.nominal_claim_floor, 62),
    ("all units of level <= 0.15 at 0.075", low15, M.nominal_claim_floor, 62),
    ("all arm-A level-0.25 units at 0.075", lambda u: 0.075 if (u[0] == "A" and min(u[1], u[2]) == 0.25) else 0.05,
     M.nominal_claim_floor, 62),
    ("arms F and H at level 0.25 at 0.075", lambda u: 0.075 if (u[0] != "A" and min(u[1], u[2]) == 0.25) else 0.05,
     M.nominal_claim_floor, 62),
    ("arm F (all 4 units) at 0.075", lambda u: 0.075 if u[0] == "F" else 0.05, M.nominal_claim_floor, 62),
    ("arm-H pair (L, M) at level 0.25 at 0.075",
     lambda u: 0.075 if (u[0] == "HLM" and min(u[1], u[2]) == 0.25) else 0.05, M.nominal_claim_floor, 62),
    ("equivalence-claim rate 0.075 in every claim unit", M.nominal_noncoverage,
     lambda u: (0.075 if min(u[1], u[2]) >= 0.5 else 0.0) if u[3] == 0.2 else 0.0, 63),
    ("one level-0.10 unit at 0.10", one_a10(0.10), M.nominal_claim_floor, 64)]
PACKAGE_CASES_PRINTED = {
    482: ["0.089 0.899 0.989 0.005 0.000 0.006", "0.012 0.816 0.981 0.009 0.001 0.009",
          "0.012 0.031 0.912 0.045 0.002 0.041", "0.077 0.766 0.768 0.119 0.006 0.107",
          "0.002 0.021 0.039 0.488 0.026 0.447", "0.084 0.834 0.911 0.017 0.004 0.067",
          "0.076 0.781 0.831 0.086 0.004 0.079", "0.002 0.021 0.022 0.008 0.006 0.963",
          "0.087 0.892 0.989 0.004 0.000 0.006"],
    602: ["0.186 0.974 0.997 0.001 0.000 0.002", "0.016 0.926 0.995 0.003 0.000 0.003",
          "0.014 0.035 0.947 0.028 0.001 0.024", "0.164 0.845 0.846 0.076 0.005 0.073",
          "0.005 0.024 0.042 0.487 0.025 0.445", "0.173 0.903 0.921 0.017 0.004 0.059",
          "0.166 0.872 0.905 0.048 0.003 0.044", "0.005 0.024 0.024 0.009 0.006 0.961",
          "0.185 0.976 0.998 0.001 0.000 0.001"],
    964: ["0.641 0.994 1.000 0.000 0.000 0.000", "0.018 0.963 0.999 0.000 0.000 0.000",
          "0.020 0.043 0.980 0.010 0.001 0.010", "0.584 0.863 0.864 0.069 0.004 0.064",
          "0.015 0.022 0.039 0.482 0.028 0.451", "0.618 0.909 0.926 0.014 0.004 0.057",
          "0.642 0.947 0.972 0.013 0.001 0.014", "0.015 0.022 0.022 0.009 0.006 0.963",
          "0.606 0.993 1.000 0.000 0.000 0.000"]}


def package_text(fl, pk) -> tuple[str, str]:
    """(per-candidate P(pass), P(floor = 0.10) P(<= 0.15) P(<= 0.25) P(= 0.50) P(= 0.80) P(none)), three decimals."""
    s = M.floor_summary(fl, pk)
    return fmt(s["pass"], 3), fmt([s["floor"][0.1], s["le_0.15"], s["le_0.25"], s["floor"][0.5], s["floor"][0.8],
                                   s["none"]], 3)


@slow
@pytest.mark.parametrize("ne", list(PACKAGE_NOMINAL))
def test_arith_entry10_approved_package_print(ne):
    assert package_text(*run_floor(ne, (61,), law=M.GRID801)) == PACKAGE_NOMINAL[ne]
    if ne in PACKAGE_ARM_H:
        assert package_text(*run_floor(ne, (61,), h_dep="full", law=M.GRID801)) == PACKAGE_ARM_H[ne]
        got = [package_text(*run_floor(ne, (seed,), p_fun=pf, q_fun=qf, law=M.GRID801))[1]
               for _, pf, qf, seed in PACKAGE_CASES]
        assert got == PACKAGE_CASES_PRINTED[ne]


@slow
def test_arith_share_tables():
    """The share table at n_eff 482 / 602 / 964 under the three integrations, the largest relative differences from
    the exact law (planning grid 0.01401, even grid 0.00316) and the largest category-probability difference of
    entry 10 between the planning grid and the exact law (0.00350, arm A (0.25, 0.25) at n_eff 400)."""
    worst = {M.GRID801: 0.0, M.EVEN1600: 0.0}
    for ne, rows in SHARES.items():
        for (entry, floor), printed in rows.items():
            assert shares_text(ne, entry, floor, LAWS3) == printed, (ne, entry, floor)
            for (rx, ry, tx, ty, sy) in share_args(entry, floor):
                ex = M.pair_share(rx, ry, tx, ty, ne, sy=sy, a=A_PLAN)
                for lw in worst:
                    worst[lw] = max(worst[lw], abs(M.pair_share(rx, ry, tx, ty, ne, sy=sy, law=lw, a=A_PLAN) / ex - 1))
    assert f"{worst[M.GRID801]:.5f} {worst[M.EVEN1600]:.5f}" == "0.01401 0.00316"
    w10, arg = 0.0, None
    for ne in (400, 482, 602, 964):
        for u in UNITS:
            d = float(np.abs(M.category_probs(u, ne, M.GRID801, A_PLAN)
                             - M.category_probs(u, ne, M.EXACT, A_PLAN)).max())
            if d > w10:
                w10, arg = d, (tuple(u[:5]), ne)
    assert f"{w10:.5f}" == "0.00350" and arg == (("A", 0.25, 0.25, 0.0, 0.0), 400)


# entries 11 and 13 at nominal, n_eff 482 / 602 / 964, planning grid | exact law: entry 11 (P(pi_min = 0.05) at seed
# 41, its 10-seed mean (seeds 101-110) and the exact per-seed range; P(m_assessable) at seeds 71 and 41, the 10-seed
# mean and the exact range); entry 13 (P(testable) at seed 51, the 10-seed mean, the exact range)
NOM_11 = {(0.25, 482): ("0.959 | 0.960", "0.9611 | 0.9604", "0.959-0.964", "0.996 | 0.996", "0.996 | 0.996",
                        "0.9966 | 0.9962", "0.996-0.997"),
          (0.25, 602): ("0.965 | 0.966", "0.9675 | 0.9661", "0.965-0.969", "0.996 | 0.997", "0.996 | 0.997",
                        "0.9969 | 0.9968", "0.996-0.997"),
          (0.25, 964): ("0.967 | 0.963", "0.9661 | 0.9668", "0.965-0.970", "0.997 | 0.997", "0.997 | 0.996",
                        "0.9967 | 0.9967", "0.996-0.997"),
          (0.50, 482): ("0.229 | 0.229", "0.2302 | 0.2250", "0.220-0.228", "0.384 | 0.371", "0.375 | 0.370",
                        "0.3761 | 0.3710", "0.364-0.377"),
          (0.50, 602): ("0.247 | 0.251", "0.2543 | 0.2492", "0.242-0.252", "0.396 | 0.392", "0.386 | 0.384",
                        "0.3944 | 0.3867", "0.383-0.389"),
          (0.50, 964): ("0.248 | 0.250", "0.2538 | 0.2501", "0.245-0.254", "0.399 | 0.385", "0.389 | 0.388",
                        "0.3944 | 0.3879", "0.385-0.392")}
NOM_13 = {(0.25, 482): ("0.955 | 0.952", "0.9519 | 0.9503", "0.948-0.952"),
          (0.25, 602): ("0.955 | 0.952", "0.9519 | 0.9503", "0.948-0.952"),
          (0.25, 964): ("0.950 | 0.952", "0.9467 | 0.9503", "0.948-0.952"),
          (0.50, 482): ("0.179 | 0.172", "0.1763 | 0.1714", "0.168-0.175"),
          (0.50, 602): ("0.179 | 0.172", "0.1763 | 0.1714", "0.168-0.175"),
          (0.50, 964): ("0.179 | 0.172", "0.1763 | 0.1714", "0.168-0.175")}


@slow
@pytest.mark.parametrize("floor,ne", list(NOM_11), ids=[f"{f}-{n}" for f, n in NOM_11])
def test_arith_entries_11_13_nominal(floor, ne):
    p, q11, q13 = M.nominal_noncoverage, M.nominal_claim_m_latent, M.nominal_claim_partial
    laws = (M.GRID801, M.EXACT)
    r41 = [run11(floor, ne, p, q11, 700, 41, lw) for lw in laws]
    r71 = [run11(floor, ne, p, q11, 700, 71, lw) for lw in laws]
    many = [[run11(floor, ne, p, q11, 700, sd, lw) for sd in SEEDS_10] for lw in laws]
    m = [(np.mean([v[0] for v in a]), np.mean([v[1] for v in a])) for a in many]
    ex = many[1]
    got = (f"{r41[0][0]:.3f} | {r41[1][0]:.3f}", f"{m[0][0]:.4f} | {m[1][0]:.4f}",
           f"{min(v[0] for v in ex):.3f}-{max(v[0] for v in ex):.3f}", f"{r71[0][1]:.3f} | {r71[1][1]:.3f}",
           f"{r41[0][1]:.3f} | {r41[1][1]:.3f}", f"{m[0][1]:.4f} | {m[1][1]:.4f}",
           f"{min(v[1] for v in ex):.3f}-{max(v[1] for v in ex):.3f}")
    assert got == NOM_11[(floor, ne)]
    r51 = [run13(floor, ne, p, q13, 1000, 2500, 51, lw) for lw in laws]
    many = [[run13(floor, ne, p, q13, 1000, 2500, sd, lw) for sd in SEEDS_10] for lw in laws]
    got = (f"{r51[0]:.3f} | {r51[1]:.3f}", f"{np.mean(many[0]):.4f} | {np.mean(many[1]):.4f}",
           f"{min(many[1]):.3f}-{max(many[1]):.3f}")
    assert got == NOM_13[(floor, ne)]


def one_e(pi, x, m, rho, p=0.075):
    return lambda u: p if (u[0] == pi and u[1] == x and u[2] == m and u[3] == rho) else 0.05


# the other figures of entries 11 and 13 at a floor of 0.25 (which stands for 0.10 and 0.15), planning grid | exact law,
# at the seeds of their planning runs; per n_eff 482 / 602 / 964
OTHER_11 = [  # (name, p_fun, q_fun, R, seed, outputs: 'pi' for P(pi_min = 0.05), 'ass' for P(m_assessable))
    ("four pi = 0.05 units at 0.075", lambda u: 0.075 if u[0] == 0.05 else 0.05, lambda u: 0.0, 700, 43, "pi"),
    ("R = 500", M.nominal_noncoverage, M.nominal_claim_m_latent, 500, 41, "pi"),
    ("one pi = 0.25 unit (0.50, 0.50) rho 0", one_e(0.25, 0.50, 0.50, 0.0), M.nominal_claim_m_latent, 700, 41,
     "pi ass"),
    ("one pi = 0.10 unit (0.25, 0.80) rho 0", one_e(0.10, 0.25, 0.80, 0.0), M.nominal_claim_m_latent, 700, 41,
     "pi ass"),
    ("one pi = 0.25 unit (0.25, 0.80) rho 0.2", one_e(0.25, 0.25, 0.80, 0.2), M.nominal_claim_m_latent, 700, 41,
     "pi ass"),
    ("one pi = 0.05 unit (0.50, 0.50) rho 0", one_e(0.05, 0.50, 0.50, 0.0), M.nominal_claim_m_latent, 700, 41,
     "pi ass"),
    ("every unit at 0.075", lambda u: 0.075, M.nominal_claim_m_latent, 700, 71, "ass"),
    ("every unit at 0.10", lambda u: 0.10, M.nominal_claim_m_latent, 700, 71, "ass"),
    ("claim rate 0.075", M.nominal_noncoverage, lambda u: 0.075 if u[3] == 0.2 else 0.0, 700, 71, "ass")]
OTHER_11_PRINTED = {
    482: ["0.022 | 0.021", "0.862 | 0.853", "0.942 | 0.940 0.977 | 0.974", "0.940 | 0.939 0.990 | 0.991",
          "0.941 | 0.939 0.975 | 0.974", "0.777 | 0.780 0.991 | 0.991", "0.028 | 0.028", "0.000 | 0.000",
          "0.048 | 0.046"],
    602: ["0.022 | 0.023", "0.871 | 0.870", "0.946 | 0.945 0.976 | 0.975", "0.944 | 0.946 0.989 | 0.989",
          "0.947 | 0.945 0.976 | 0.974", "0.787 | 0.781 0.991 | 0.991", "0.029 | 0.028", "0.000 | 0.000",
          "0.046 | 0.048"],
    964: ["0.022 | 0.022", "0.866 | 0.870", "0.948 | 0.947 0.976 | 0.977", "0.945 | 0.945 0.989 | 0.989",
          "0.948 | 0.947 0.977 | 0.977", "0.782 | 0.781 0.991 | 0.990", "0.029 | 0.028", "0.000 | 0.000",
          "0.047 | 0.047"]}
OTHER_13 = [  # (name, p_fun, R_low, seed)
    ("both (0.25, 0.25) units at 0.075", lambda u: 0.075 if u[0] == 0.25 else 0.05, 2500, 53),
    ("R = 1,000 in every cell", M.nominal_noncoverage, None, 51),
    ("one (0.50, 0.50) unit rho 0", lambda u: 0.075 if (u[0] == 0.50 and u[2] == 0.0) else 0.05, 2500, 51),
    ("one (0.50, 0.50) unit rho 0.2", lambda u: 0.075 if (u[0] == 0.50 and u[2] == 0.2) else 0.05, 2500, 51),
    ("one (0.25, 0.25) unit rho 0", lambda u: 0.075 if (u[0] == 0.25 and u[2] == 0.0) else 0.05, 2500, 51),
    ("both (0.50, 0.50) units", lambda u: 0.075 if u[0] == 0.50 else 0.05, 2500, 51)]
OTHER_13_PRINTED = {482: ["0.023 | 0.022", "0.591 | 0.584", "0.927 | 0.924", "0.927 | 0.923", "0.382 | 0.382",
                          "0.557 | 0.546"],
                    602: ["0.023 | 0.022", "0.591 | 0.584", "0.927 | 0.924", "0.927 | 0.923", "0.382 | 0.382",
                          "0.557 | 0.546"],
                    964: ["0.023 | 0.022", "0.581 | 0.584", "0.918 | 0.924", "0.918 | 0.923", "0.375 | 0.382",
                          "0.534 | 0.546"]}


@slow
@pytest.mark.parametrize("ne", [482, 602, 964])
def test_arith_entries_11_13_other_figures(ne):
    laws = (M.GRID801, M.EXACT)
    got = []
    for _, pf, qf, R, seed, outs in OTHER_11:
        r = [run11(0.25, ne, pf, qf, R, seed, lw) for lw in laws]
        got.append(" ".join(f"{r[0][k]:.3f} | {r[1][k]:.3f}" for k in [{"pi": 0, "ass": 1}[o] for o in outs.split()]))
    assert got == OTHER_11_PRINTED[ne]
    got = []
    for _, pf, R_low, seed in OTHER_13:
        r = [run13(0.25, ne, pf, M.nominal_claim_partial, 1000, R_low, seed, lw) for lw in laws]
        got.append(f"{r[0]:.3f} | {r[1]:.3f}")
    assert got == OTHER_13_PRINTED[ne]


# exact law, many seeds: entry 11 at a floor of 0.50 over seeds 101-160 (1,200,000 draws); the other entry-11 figures
# over seeds 101-110 per n_eff (P(pi_min = 0.05), P(m_assessable)); entry 13 over seeds 101-110 at n_eff 602 with the
# planning seed (51, or 53 for the alternative) at 482 / 602 / 964
MANY_11_F50 = {482: "0.2250 0.3699", 602: "0.2496 0.3876", 964: "0.2503 0.3879"}
MANY_11 = [  # (p_fun, q_fun, R, printed at n_eff 482 / 602 / 964)
    (lambda u: 0.075 if u[0] == 0.05 else 0.05, lambda u: 0.0, 700, "0.0217 0.9989 0.0222 0.9991 0.0225 0.9990"),
    (M.nominal_noncoverage, M.nominal_claim_m_latent, 500, "0.8569 0.9659 0.8721 0.9675 0.8717 0.9679"),
    (one_e(0.25, 0.50, 0.50, 0.0), M.nominal_claim_m_latent, 700, "0.9418 0.9767 0.9468 0.9769 0.9476 0.9767"),
    (one_e(0.10, 0.25, 0.80, 0.0), M.nominal_claim_m_latent, 700, "0.9405 0.9893 0.9459 0.9900 0.9475 0.9899"),
    (one_e(0.25, 0.25, 0.80, 0.2), M.nominal_claim_m_latent, 700, "0.9401 0.9758 0.9463 0.9762 0.9468 0.9761"),
    (one_e(0.05, 0.50, 0.50, 0.0), M.nominal_claim_m_latent, 700, "0.7762 0.9900 0.7819 0.9908 0.7822 0.9907"),
    (lambda u: 0.075, M.nominal_claim_m_latent, 700, "0.0046 0.0280 0.0050 0.0274 0.0049 0.0283"),
    (lambda u: 0.10, M.nominal_claim_m_latent, 700, "0.0000 0.0000 0.0000 0.0000 0.0000 0.0000"),
    (M.nominal_noncoverage, lambda u: 0.075 if u[3] == 0.2 else 0.0, 700, "0.0214 0.0461 0.0217 0.0466 0.0220 0.0464")]
# the planning runs of entry 13 took no claim in the (0.25, 0.25) unit (M.nominal_claim_partial); the entry prints its
# figures at the nominal claim rate in both rho = 0.2 units (0.94, 0.55, 0.91 and 0.54 where these runs give 0.95,
# 0.58, 0.92 and 0.55), and the arithmetic test recomputes those
MANY_13 = [  # (p_fun, R_low, printed 10-seed mean at n_eff 602, planning seed, printed at 482 / 602 / 964)
    (M.nominal_noncoverage, 2500, "0.9503", 51, "0.952 0.952 0.952"),
    (lambda u: 0.075 if u[0] == 0.25 else 0.05, 2500, "0.0211", 53, "0.022 0.022 0.022"),
    (M.nominal_noncoverage, None, "0.5836", 51, "0.584 0.584 0.584"),
    (lambda u: 0.075 if (u[0] == 0.50 and u[2] == 0.0) else 0.05, 2500, "0.9207", 51, "0.924 0.924 0.924"),
    (lambda u: 0.075 if (u[0] == 0.50 and u[2] == 0.2) else 0.05, 2500, "0.9202", 51, "0.923 0.923 0.923"),
    (lambda u: 0.075 if (u[0] == 0.25 and u[2] == 0.0) else 0.05, 2500, "0.3813", 51, "0.382 0.382 0.382"),
    (lambda u: 0.075 if u[0] == 0.50 else 0.05, 2500, "0.5450", 51, "0.546 0.546 0.546")]


@slow
def test_arith_entries_11_13_many_seeds():
    p, q11, q13 = M.nominal_noncoverage, M.nominal_claim_m_latent, M.nominal_claim_partial
    for ne, want in MANY_11_F50.items():
        r = [run11(0.50, ne, p, q11, 700, sd, M.EXACT) for sd in range(101, 161)]
        assert fmt([np.mean([v[0] for v in r]), np.mean([v[1] for v in r])], 4) == want, ne
    for pf, qf, R, want in MANY_11:
        vals = []
        for ne in (482, 602, 964):
            r = [run11(0.25, ne, pf, qf, R, sd, M.EXACT) for sd in SEEDS_10]
            vals += [np.mean([v[0] for v in r]), np.mean([v[1] for v in r])]
        assert fmt(vals, 4) == want
    for pf, R_low, want, seed, want_seed in MANY_13:
        assert f"{np.mean([run13(0.25, 602, pf, q13, 1000, R_low, sd, M.EXACT) for sd in SEEDS_10]):.4f}" == want
        assert fmt([run13(0.25, ne, pf, q13, 1000, R_low, seed, M.EXACT) for ne in (482, 602, 964)], 3) == want_seed


@slow
def test_arith_expected_count_ranges():
    """The P-latent cells at R = 700: E_c over n_eff 482 / 602 / 964, every pi and floor, planning grid and exact law;
    the planning print of E_c at further J* and floors."""
    for law, want in ((M.GRID801, "322.8-352.4 162.5-177.5"), (M.EXACT, "322.3-350.0 161.1-175.0")):
        lo = {False: [], True: []}
        for ne in (482, 602, 964):
            for f in (0.10, 0.15, 0.25, 0.50):
                for c in M.latent_kappa_cells(0.05):
                    e = M.expected_count(c, f, ne, law=law, a=A_PLAN)
                    if e is not None:
                        lo[f >= 0.5].append(e)
        assert " ".join(f"{min(v):.1f}-{max(v):.1f}" for v in (lo[False], lo[True])) == want, law
    more = [
        ("P", 12, 431, 0.15,
         "level 0.15: A(0.15,0.15) 29.394515637, A(0.15,0.8) 320.497795785 | below 50: 1; pool 349.892 || level 0.25: "
         "A(0.25,0.25) 968.681403911, A(0.25,0.8) 991.298442144, A(0.25,0.25,omega0.3) 968.681403911, F(0.25,0.25) "
         "26.187314025, HCL(0.25,0.25) 968.681403911, HLM(0.25,0.25) 968.681403911, G5(0.25,0.25) 198.041796743, "
         "G8(0.25,0.25) 197.968417080, G16(0.25,0.25) 78.993823626 | below 50: 1; pool 5367.215 || level 0.5: "
         "A(0.5,0.5) 500.000000000, A(0.5,0.5,omega0.3) 500.000000000, F(0.5,0.5) 499.951347370, HCL(0.5,0.5) "
         "500.000000000, HLM(0.5,0.5) 500.000000000, G5(0.5,0.5) 200.000000000, G8(0.5,0.5) 200.000000000, "
         "G16(0.5,0.5) 200.000000000 || level 0.8: A(0.8,0.8) 500.000000000"),
        ("P", 16, 237, 0.10,
         "level 0.1: A(0.1,0.1) 0.004581987, A(0.1,0.8) 8.876012447, A(0.1,0.1,omega0.3) 0.004581987, G5(0.1,0.8) "
         "9.149662849, G8(0.1,0.8) 9.073503096, G12(0.1,0.8) 6.864669257 | below 50: 6; pool 33.973 || level 0.15: "
         "A(0.15,0.15) 1.066364140, A(0.15,0.8) 84.555002290 | below 50: 1; pool 85.621 || level 0.25: A(0.25,0.25) "
         "392.395010398, A(0.25,0.8) 758.303598201, A(0.25,0.25,omega0.3) 392.395010398, F(0.25,0.25) 2.694097002, "
         "HCL(0.25,0.25) 392.395010398, HLM(0.25,0.25) 392.395010398, G5(0.25,0.25) 198.001258559, G8(0.25,0.25) "
         "197.925868508, G12(0.25,0.25) 193.607764654 | below 50: 1; pool 2920.113 || level 0.5: A(0.5,0.5) "
         "500.000000000, A(0.5,0.5,omega0.3) 500.000000000, F(0.5,0.5) 456.670955653, HCL(0.5,0.5) 500.000000000, "
         "HLM(0.5,0.5) 500.000000000, G5(0.5,0.5) 200.000000000, G8(0.5,0.5) 200.000000000, G12(0.5,0.5) 200.000000000 "
         "|| level 0.8: A(0.8,0.8) 500.000000000")]
    for estimator, J, ne, floor, printed in more:
        assert ec_text(_cells(estimator, J), floor, ne) == printed, (J, ne, floor)


@slow
def test_arith_sd_limit_coverage():
    """Every count of the planning run (seed 20261027, one stream): P(limit >= true), mean limit / true, P(limit >=
    1.3 x true)."""
    want = [(7, 1000, "0.705 1.221 0.380"), (16, 1000, "0.846 1.231 0.354"), (50, 1000, "0.896 1.163 0.138"),
            (125, 1000, "0.941 1.113 0.005"), (250, 600, "0.968 1.082 0.000"), (500, 400, "0.963 1.060 0.000"),
            (1000, 300, "0.957 1.044 0.000")]
    rg = np.random.default_rng(20261027)
    for n, trials, w in want:
        ks = M.sd_limit_trials(n, trials, rg)
        assert fmt([np.mean(ks >= 1), ks.mean(), np.mean(ks >= 1.3)], 3) == w, n


# ----------------------------------------------------------------------------- drafted F1 key files (-m key_files)
KEY_PHRASES = {   # (key, register entry or None, field or None): phrases that state the numbers of the model
    ("sim.switch_register", 10, "operating_characteristic"): [
        "rel^ ~ N(rel, (0.75 (1 - rel^2))^2 / n_eff) truncated to [max(-0.5, rel - 7 SD), min(0.999, rel + 7 SD)] (SD "
        "its standard deviation) and renormalised; rel* ~ N(g(rel^), (1.1 (1 - g^2))^2 / n_eff), g(x) = x / (x + 2.13 "
        "(1 - x)); exclusion on the union count over B = 500; the assessable shares integrated with each threshold as "
        "an integration limit",
        "over the planning range |E4(5)| = 4,000-8,000 at the design deff 8.3",
        "|E1(J)| = 12,638 / 12,597 / 11,290 / 6,222 at J = 5 / 8 / 12 / 16",
        "n_eff 482 / 602 / 964 at J* = 5, 480 / 600 / 961 at J* = 8, 431 / 538 / 861 at J* = 12 and 237 / 297 / 475 "
        "at J* = 16"],
    ("sim.switch_register", 10, "named_cells"): [
        "the 19 arm-A boot cells with min(rel_X, rel_Y) in {0.10, 0.15, 0.25} (both omega) at R = 1,000; the 8 arm-A "
        "boot cells with min(rel_X, rel_Y) in {0.50, 0.80} at R = 500; the arm-F boot cells at (rel_X, rel_Y) = (0.25, "
        "0.25) at R = 1,000; the arm-F boot cells at (0.50, 0.50) at R = 500; the arm-H boot cells at rel 0.25 (rel_X ="
        " rel_Y = 0.25) at R = 1,000; the arm-H boot cells at rel 0.50 (rel_X = rel_Y = 0.50) at R = 500",
        "with 7, 5, 13, 11 and 3 units at 0.10, 0.15, 0.25, 0.50 and 0.80"],
    ("sim.switch_register", 10, "testability"): [
        "n_relstar_any <= 25 (at most 25 of its B = 500 bootstrap replicates have rel*_X <= 0 or rel*_Y <= 0"],
    ("sim.switch_register", 10, "criterion"): ["candidate r in {0.10, 0.15, 0.25, 0.50, 0.80} passes"],
    ("sim.switch_register", 11, "operating_characteristic"): [
        "the model of entry 10, with the tetrachoric SD factor f^2; R = 700"],
    ("sim.switch_register", 12, "operating_characteristic"): [
        "1.00 / 0.89 / 0.49 at J = 8 / 12 / 16 for J* = 5; 1.00 / 0.90 / 0.49 at J = 5 / 12 / 16 for J* = 8; 1.12 / "
        "1.12 / 0.55 at J = 5 / 8 / 16 for J* = 12; 2.03 / 2.02 / 1.81 at J = 5 / 8 / 12 for J* = 16",
        "The R = 200 arm-G equal pairs at their own level have E_c = 50 up to rounding (to within 1e-12)",
        # the entry prints the coverage and the excess of 300,000 trials per count; the planning run of
        # test_arith_sd_limit_coverage (300-1,000 trials) gave 0.90 / 0.94 / 0.97 / 0.96 / 0.96 and 16% at 50
        "300,000 trials of 2,000 resamples",
        "P(kappa_unit >= its true ratio) = 0.92 / 0.95 / 0.96 / 0.96 / 0.97 at 50 / 125 / 250 / 500 / 1,000 assessable"
        " replicates, with a mean excess of 17% / 11% / 8% / 6% / 4%"],
    ("sim.switch_register", 13, "operating_characteristic"): ["R = 2,500 at (0.25, 0.25) and 1,000 at (0.50, 0.50)"],
    ("assoc.reliability_floor_rule", None, None): ["Candidates: r in {0.10, 0.15, 0.25, 0.50, 0.80}.",
                                                   "(0.25 for r <= 0.25, 0.50 for r = 0.50)"],
    ("assoc.m_latent_rule", None, None): ["split-averaged rel^_X >= max(floor, 0.25), tetrachoric rel^_M >= max(floor, "
                                          "0.50) and n_relstar_any <= 25"],
    ("assoc.partial_rule", None, None): ["both residualised split-averaged rel^ >= max(floor, 0.25) and n_relstar_any "
                                         "<= 25"],
    ("assoc.kappa_se_rule", None, None): [
        "rel^ ~ N(rel, (0.75 k (1 - rel^2))^2 / n_c) (truncated to [max(-0.5, rel - 7 SD), min(0.999, rel + 7 SD)], SD "
        "its standard deviation, and renormalised) and rel* ~ N(g, (1.1 k (1 - g^2))^2 / n_c), with g = rel^ / (rel^ + "
        "2.13 (1 - rel^)), the two properties independent and at most 25 of 500 bootstrap replicates with rel*_X <= 0 "
        "or rel*_Y <= 0; k = 1 for a continuous property and k = pi (1 - pi) / phi(Phi^-1(pi))^2 for the tetrachoric "
        "rel^_M at the cell's prevalence",
        "n_c = |E4(J_c)| / deff_c, with deff_c = 1 + (P_T / |E4(J_c)|) s_T^2 + (P_G / |E4(J_c)|) s_G^2 on the cell's "
        "structure (assoc.e4 sizes)",
        "(0.2 and 0.1; 0.4 and 0.2 in arm F)",
        "each E_c and each sum of E_c being rounded to six decimals before it is compared with 50",
        "'pool=P,level=<l>' or 'pool=P-latent,level=<l>' with <l> in shortest round-trip decimal, for example "
        "'pool=P,level=0.1'"],
    ("sim.assoc_grid", None, None): [
        "R = 1,000 in the 19 boot cells with min(rel_X, rel_Y) in {0.10, 0.15, 0.25}; R = 500 in the other 8 boot "
        "cells",
        "Boot (P-latent) at rho in {0, 0.2} (12 cells, R = 700)",
        "R = 2,500 at (0.25, 0.25) and 1,000 at (0.50, 0.50)",
        "F, high node sharing (shares 0.4/0.2/0.4): rho in {0, 0.2} x {(0.25, 0.25), (0.50, 0.50)} = 4 cells, boot, "
        "R = 1,000 at (0.25, 0.25) and 500 at (0.50, 0.50)",
        "G, other structures: rho = 0 x {(0.25, 0.25), (0.50, 0.50), (0.10, 0.80)} x each arm-G structure of "
        "sim.assoc_structure (at most 3) = at most 9 cells, boot, R = 200",
        "H, score-generated errors: rho in {0, 0.2} x rel in {0.25, 0.50} = 4 cells, boot, R = 1,000 at rel 0.25 and "
        "500 at rel 0.50"],
    ("shared.mc_interval", None, None): [
        "[B(0.025; x, n - x + 1), B(0.975; x + 1, n - x)]",
        "n_eff = min(N, p_hat (1 - p_hat) / v_hat), v_hat = R_+/(R_+ - 1) sum_r (x_r - p_hat m_r)^2 / N^2",
        "the largest count with an upper limit <= 0.075 is 2, 7, 25, 58, 126 and 196 at n = 100, 200, 500, 1,000, 2,000"
        " and 3,000"],
}


@pytest.mark.data
@pytest.mark.key_files
def test_model_numbers_in_the_drafted_key_texts(draft_key_files):
    files = draft_key_files
    sha = {p.name: common.sha256_file(p) for p in files}
    texts = {}
    for p in files:
        for k in json.loads(p.read_text())["keys"]:
            texts[k["key"]] = k["text"]
    missing = []
    for (key, entry, field), phrases in KEY_PHRASES.items():
        text = texts.get(key)
        if text is not None and entry is not None:
            text = next((e.get(field) for e in text["entries"] if e["entry"] == entry), None)
        for ph in phrases:
            if not isinstance(text, str) or ph not in text:
                missing.append((key, entry, field, ph[:60]))
    assert missing == [], f"{missing} on the key files {sha}"
    assert (M.A_NOISE, M.C_SPLIT, M.C_BOOT, M.B_BOOT, M.MAX_EXCLUDED, M.DEFF_MAIN) == (2.13, 0.75, 1.1, 500, 25, 8.3)
    # the truncation that both law phrases state: rel - 7 SD, rel + 7 SD, -0.5 and 0.999
    assert (M.TRUNC_SD, M.TRUNC_LOW, M.TRUNC_HIGH) == (7.0, -0.5, 0.999)
    assert math.isclose(M.DEFF_F, 1 + (0.4 / 0.2) ** 2 * (M.DEFF_MAIN - 1))
    # both shares of arm F doubled, so deff_F - 1 = 4 (deff - 1) on every structure
    assert (0.4 / 0.2) ** 2 == (0.2 / 0.1) ** 2 == 4.0
    assert all(math.isclose(M.deff_arm_f(d), 1 + (0.4 / 0.2) ** 2 * (d - 1)) for d in (1.0, 6.0, 7.0, M.DEFF_MAIN))
