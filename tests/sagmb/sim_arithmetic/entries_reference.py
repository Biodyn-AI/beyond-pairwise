"""Reference arithmetic of the framework keys and the Clopper-Pearson statements that other keys quote (exact).

Figures recomputed here, each from the numbers of its own key text and of ``shared.bradley_rule`` (the calibration
band [0.025, 0.075], the anti-conservative bound on the lower limit and the conservative bound on the upper limit):

* ``shared.mc_interval``, its reference arithmetic: the largest count with an upper limit <= 0.075 at n = 100 to
  3,000; the smallest n with an interval inside the calibration band (325); P(calibrated | true size 0.05) at n <= 300
  to 2,000 (``sagmb.sim.intervals.bradley_probabilities``, an exact binomial sum); the two intervals at n = 20; the
  events that 'anti-conservative' needs at n = 20 and the n that 'conservative' needs at 0 events; and, in named
  exception (3), the Korn-Graubard df factors (z_0.975 / t_(0.975, C - 1))^2 at the cluster counts it names;
* ``sim.replicate_policy``: P(calibrated | 0.05) at the class-C floor R = 1,000, the largest Monte Carlo SE of a rate
  (p = 0.5) at the class-P and class-X floors, and the expected 'unclear' count per cell at R = 1,000 (the figures of
  register entry 9 that it quotes are checked in ``entries_e09``);
* ``cond.fdr_claim_rule``: the largest false-veto probability of the S5 region veto (lower limit > 0.075) at a
  non-coverage of 0.05 over the effective counts n = 1, ..., 20,000 (a binomial at integer n, as the figure was
  computed; it falls towards 0 beyond its maximum at n = 3), summed exactly at the maximum (29/4000, a rounding tie);
* ``motifs.placebo`` at n = 199 placebo graphs: the anti-conservative count, its probabilities by true size, the
  enrichment count at 1.5 times the one-sided 0.025, the conservative count and the B + 1 of its Monte Carlo tests;
* ``sim.motifs_metrics``: the one-sided anti-conservative and 'not shown anti-conservative' counts at the arm R, and the
  R at which 'not shown anti-conservative' is unattainable (no count has an upper limit <= 0.10).

A value that a text states as a limit ('exists only for n >= 325', 'needs >= 5 events', 'at most 0.0073') is a
bound, registered in addition as an exact figure of its extreme (the smallest such n, the largest probability).
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from scipy import stats

from sagmb.sim import intervals as I
from sim_arithmetic import harness as H

MC = "shared.mc_interval"
BRADLEY = "shared.bradley_rule"
FDR = "cond.fdr_claim_rule"
PLACEBO = "motifs.placebo"
METRICS = "sim.motifs_metrics"

N_SEARCH = 5000          # largest n searched for the smallest n of a band or bound statement
N_VETO_MAX = 20_000      # largest effective count of the false-veto maximum ('at any effective count')

# anchors of the numbers read from the texts
BAND = "calibrated if the Monte Carlo 95% CI lies in [0.025, 0.075]"
ANTI = "anti-conservative if its lower limit > 0.075"
CONS = "conservative if its upper limit < 0.025"
MAX_PASS = ("the largest count with an upper limit <= 0.075 is 2, 7, 25, 58, 126 and 196 at n = 100, 200, 500, 1,000, "
            "2,000 and 3,000")
P_CAL = ("P(calibrated | true size 0.05) = 0, 0.177, 0.374, 0.776, 0.875, 0.977 and 0.996 at n <= 300, 400, 500, 800, "
         "1,000, 1,500 and 2,000")
N20 = "at n = 20 the interval is [0, 0.168] for 0 events and [0.001, 0.249] for 1"
RUN_SPLIT = "(cond.placebo_run_split; 17 donors in the immune pool, 5-15 per state at S1, factors 0.855 to 0.498)"
PLACEBO_N = "at n = 199 'unclear' reads 'not resolved at n = 199'"
PLACEBO_ANTI = ("'anti-conservative' at x >= 24, reached with probability 6.7e-5, 0.015, 0.195, 0.61 and 0.90 at a "
                "true size of 0.05, 0.075, 0.10, 0.125 and 0.15")
PLACEBO_UP = "exceeds 0.0375, 1.5 times the nominal one-sided 0.025 (x_up >= 14 of 199)"
METRICS_ANTI = "anti-conservative if the lower limit > 0.075 (x >= 14 at R = 100, x >= 9 at R = 50)"
METRICS_NOT = ("not shown anti-conservative if the upper limit <= 0.10 (x <= 4 at R = 100, x <= 5 at R = 120, x = 0 at "
               "R = 40-50, unattainable at R = 30)")


# ----------------------------------------------------------------------------- helpers
def _num(ctx, key: str, anchor: str, i: int, field: str | None = None):
    """The ``i``-th number of an anchored passage (a Decimal; negative ``i`` from the end)."""
    return ctx.numbers(key, field, anchor)[i]


def band(ctx) -> tuple[float, float]:
    """The calibration band of shared.bradley_rule."""
    lo, hi = ctx.numbers(BRADLEY, None, BAND)[-2:]
    return float(lo), float(hi)


def anti_bound(ctx) -> float:
    return float(_num(ctx, BRADLEY, ANTI, -1))


def cons_bound(ctx) -> float:
    return float(_num(ctx, BRADLEY, CONS, -1))


def has_interval_inside(n: int, lo: float, hi: float) -> bool:
    """Whether some count x of n has a Clopper-Pearson interval inside [lo, hi] (the 'calibrated' reading)."""
    x = np.arange(n + 1)
    low, up = I.clopper_pearson(x, n)
    return bool(np.any((low >= lo) & (up <= hi)))


def smallest_n_inside(lo: float, hi: float) -> int:
    return next(n for n in range(1, N_SEARCH + 1) if has_interval_inside(n, lo, hi))


def p_calibrated(n: int, size: float, b: tuple[float, float]) -> float:
    return I.bradley_probabilities(int(n), size, b)["calibrated"]


def smallest_n_conservative(bound: float) -> int:
    """The smallest n at which 0 events give an upper limit below ``bound``."""
    return next(n for n in range(1, N_SEARCH + 1) if I.clopper_pearson(0, n)[1] < bound)


def largest_x_below(n: int, bound: float) -> int:
    """The largest count whose upper limit over n is below ``bound`` (-1 if none)."""
    x = np.arange(n + 1)
    _, up = I.clopper_pearson(x, n)
    ok = np.nonzero(up < bound)[0]
    return int(ok.max()) if ok.size else -1


def p_veto(n, p: float, bound: float):
    """P(Clopper-Pearson lower limit > bound | Bin(n, p)), arrays of n allowed."""
    n = np.asarray(n)
    xv = I.min_vetoing_count(n, bound)
    return np.where(xv <= n, stats.binom.sf(xv - 1, n, p), 0.0)


def max_false_veto(size, bound: float) -> Fraction:
    """The largest false-veto probability over n = 1, ..., N_VETO_MAX at the non-coverage ``size`` (the decimal of the
    text), exact: the maximising n are found in floats, their binomial tails then summed in rational arithmetic (the
    maximum, 29/4000 at n = 3, is a rounding tie at the printed 0.0001, which a float would decide by its last
    digit)."""
    n = np.arange(1, N_VETO_MAX + 1)
    p = p_veto(n, float(size), bound)
    q = I.as_fraction(size)

    def tail(m: int) -> Fraction:
        xv = I.min_vetoing_count(m, bound)
        return sum((math.comb(m, x) * q ** x * (1 - q) ** (m - x) for x in range(xv, m + 1)), Fraction(0))
    return max(tail(int(m)) for m in n[p >= p.max() * (1 - 1e-9)])


# ----------------------------------------------------------------------------- registration
def register(reg):
    _mc_interval(reg)
    _replicate_policy(reg)
    _fdr_claim(reg)
    _placebo(reg)
    _metrics(reg)


def _mc_interval(reg):
    printed = ("2", "7", "25", "58", "126", "196")
    for i, p in enumerate(printed):
        def rec(ctx, i=i):
            v = ctx.numbers(MC, None, MAX_PASS)
            return I.max_passing_count(int(v[7 + i]), float(v[0]))
        reg.figure(f"ref.max_pass.{i}", key=MC, anchor=MAX_PASS, printed=p, kind="exact", recompute=rec,
                   note="largest count with an upper limit <= 0.075 at the i-th n")
    inside = "an interval inside [0.025, 0.075] exists only for n >= 325"
    reg.figure("ref.inside.n_min", key=MC, anchor=inside, printed="325", kind="bound", op=">=",
               recompute=lambda ctx: smallest_n_inside(*band(ctx)))
    reg.figure("ref.inside.n_min.exact", key=MC, anchor=inside, printed="325", kind="exact",
               recompute=lambda ctx: smallest_n_inside(*band(ctx)))
    for i, p in enumerate(("0", "0.177", "0.374", "0.776", "0.875", "0.977", "0.996")):
        def rec(ctx, i=i):
            v = ctx.numbers(MC, None, P_CAL)
            size, n = float(v[0]), int(v[8 + i])
            if i == 0:                                   # 'at n <= 300': the largest over n = 1, ..., 300
                return max(p_calibrated(m, size, band(ctx)) for m in range(1, n + 1))
            return p_calibrated(n, size, band(ctx))
        reg.figure(f"ref.p_calibrated.{i}", key=MC, anchor=P_CAL, printed=p, kind="exact", recompute=rec)

    def n20(ctx):
        return int(_num(ctx, MC, N20, 0))
    reg.figure("ref.n20.x0.lower", key=MC, anchor="[0, 0.168]", printed="0", kind="exact",
               recompute=lambda ctx: I.clopper_pearson(0, n20(ctx))[0])
    reg.figure("ref.n20.x0.upper", key=MC, anchor="[0, 0.168] for 0 events", printed="0.168", kind="exact",
               recompute=lambda ctx: I.clopper_pearson(0, n20(ctx))[1])
    reg.figure("ref.n20.x1.lower", key=MC, anchor="[0.001, 0.249] for 1", printed="0.001", kind="exact",
               recompute=lambda ctx: I.clopper_pearson(1, n20(ctx))[0])
    reg.figure("ref.n20.x1.upper", key=MC, anchor="[0.001, 0.249] for 1", printed="0.249", kind="exact",
               recompute=lambda ctx: I.clopper_pearson(1, n20(ctx))[1])
    anti = "and 'anti-conservative' needs >= 5 events"
    reg.figure("ref.n20.anti", key=MC, anchor=anti, printed="5", kind="bound", op=">=",
               recompute=lambda ctx: I.min_vetoing_count(n20(ctx), anti_bound(ctx)))
    reg.figure("ref.n20.anti.exact", key=MC, anchor=anti, printed="5", kind="exact",
               recompute=lambda ctx: I.min_vetoing_count(n20(ctx), anti_bound(ctx)))
    cons = "'conservative' at 0 events needs n >= 146"
    reg.figure("ref.conservative.n_min", key=MC, anchor=cons, printed="146", kind="bound", op=">=",
               recompute=lambda ctx: smallest_n_conservative(cons_bound(ctx)))
    reg.figure("ref.conservative.n_min.exact", key=MC, anchor=cons, printed="146", kind="exact",
               recompute=lambda ctx: smallest_n_conservative(cons_bound(ctx)))
    for fid, anchor in (("ref.kg_df.c2_placebo",
                         "the 20 stored draws of one C2 placebo kind (leadlag.placebo_details (vii); 0.877 n_eff)"),
                        ("ref.kg_df.c1_cell_split",
                         "the 20 splits of the C1 cell split (cond.placebo_cell_split; 0.877 n_eff)")):
        reg.figure(fid, key=MC, anchor=anchor, printed="0.877", kind="exact",
                   recompute=lambda ctx, a=anchor: I.kg_df_factor(int(_num(ctx, MC, a, 0))))

    def run_split(ctx):
        v = ctx.numbers(MC, None, RUN_SPLIT)                # 17 donors in the pool, 5 at the fewest per state
        return I.kg_df_factor(int(v[0])), I.kg_df_factor(int(v[1]))
    reg.figure("ref.kg_df.c1_run_split", key=MC, anchor=RUN_SPLIT, printed=("0.855", "0.498"), kind="range",
               recompute=run_split)


def _replicate_policy(reg):
    P = H.POLICY
    reg.figure("ref.policy.class_c", key=P, anchor="R >= 1,000 (P(calibrated | size 0.05) = 0.875)", printed="0.875",
               kind="exact", recompute=lambda ctx: p_calibrated(
                   int(_num(ctx, P, "R >= 1,000 (P(calibrated | size 0.05) = 0.875)", 0)),
                   float(_num(ctx, P, "R >= 1,000 (P(calibrated | size 0.05) = 0.875)", 1)), band(ctx)))
    for fid, anchor, p in (("ref.policy.class_p_se", "R >= 200 (Monte Carlo SE <= 0.036 for any rate)", "0.036"),
                           ("ref.policy.class_x_se", "R >= 50 (Monte Carlo SE <= 0.071)", "0.071")):
        # the largest SE of a rate over R replicates, at p = 0.5
        reg.figure(fid, key=P, anchor=anchor, printed=p, kind="bound", op="<=",
                   recompute=lambda ctx, a=anchor: math.sqrt(0.25 / int(_num(ctx, P, a, 0))))
    unclear = "(0.125 'unclear' per cell at R = 1,000)"

    def p_unclear(ctx):
        # 'if every cell had size exactly shared.alpha': the value of that key
        alpha = float(ctx.texts["shared.alpha"])
        return I.bradley_probabilities(int(_num(ctx, P, unclear, -1)), alpha, band(ctx))["unclear"]
    reg.figure("ref.policy.unclear", key=P, anchor=unclear, printed="0.125", kind="exact", recompute=p_unclear,
               note="P(unclear | shared.alpha) at R = 1,000, the expected count per cell")


def _fdr_claim(reg):
    anchor = "at a non-coverage of 0.05 a false veto has probability at most 0.0073 at any effective count"
    veto = "the veto is a Korn-Graubard 95% lower limit (profile as the cluster) above 0.075"

    def rec(ctx):
        return max_false_veto(_num(ctx, FDR, anchor, 0), float(_num(ctx, FDR, veto, -1)))
    reg.figure("ref.fdr.false_veto_max", key=FDR, anchor=anchor, printed="0.0073", kind="bound", op="<=",
               recompute=rec)
    reg.figure("ref.fdr.false_veto_max.exact", key=FDR, anchor=anchor, printed="0.0073", kind="exact", recompute=rec)


def _placebo(reg):
    def n(ctx):
        return int(_num(ctx, PLACEBO, PLACEBO_N, 0))
    inside = "an interval inside [0.025, 0.075] needs n >= 325"
    reg.figure("ref.placebo.inside.n_min", key=PLACEBO, anchor=inside, printed="325", kind="bound", op=">=",
               recompute=lambda ctx: smallest_n_inside(*band(ctx)))
    reg.figure("ref.placebo.inside.n_min.exact", key=PLACEBO, anchor=inside, printed="325", kind="exact",
               recompute=lambda ctx: smallest_n_inside(*band(ctx)))
    reg.figure("ref.placebo.conservative_x", key=PLACEBO, anchor="'conservative' needs x = 0", printed="0",
               kind="exact", recompute=lambda ctx: largest_x_below(n(ctx), cons_bound(ctx)))

    def x_anti(ctx):
        return I.min_vetoing_count(n(ctx), anti_bound(ctx))
    reg.figure("ref.placebo.anti_x", key=PLACEBO, anchor=PLACEBO_ANTI, printed="24", kind="exact", recompute=x_anti)
    for i, p in enumerate(("6.7e-5", "0.015", "0.195", "0.61", "0.90")):
        def rec(ctx, i=i):
            size = float(ctx.numbers(PLACEBO, None, PLACEBO_ANTI)[6 + i])
            return float(stats.binom.sf(x_anti(ctx) - 1, n(ctx), size))
        reg.figure(f"ref.placebo.anti_p.{i}", key=PLACEBO, anchor=PLACEBO_ANTI, printed=p, kind="exact",
                   recompute=rec)

    def up_bound(ctx):
        v = ctx.numbers(PLACEBO, None, PLACEBO_UP)              # [0.0375, 1.5, 0.025, 14, 199]
        return I.as_fraction(v[1]) * I.as_fraction(v[2])
    reg.figure("ref.placebo.up_bound", key=PLACEBO, anchor=PLACEBO_UP, printed="0.0375", kind="exact",
               recompute=up_bound)
    reg.figure("ref.placebo.up_x", key=PLACEBO, anchor=PLACEBO_UP, printed="14", kind="exact",
               recompute=lambda ctx: I.min_vetoing_count(n(ctx), float(_num(ctx, PLACEBO, PLACEBO_UP, 0))))
    b39 = "with B = 39 graphs (a two-sided 0.05 Monte Carlo test of Tri, exact at B + 1 = 40"
    reg.figure("ref.placebo.b_plus_1", key=PLACEBO, anchor=b39, printed="40", kind="exact",
               recompute=lambda ctx: int(_num(ctx, PLACEBO, b39, 0)) + 1)
    reg.figure("ref.placebo.n4_b_plus_1", key=PLACEBO, anchor="(B + 1 = 20 allows no two-sided 0.05 MC test)",
               printed="20", kind="exact",
               recompute=lambda ctx: int(_num(ctx, PLACEBO, "analysed with 19 N4 replicates each", 0)) + 1)


def _metrics(reg):
    for fid, i, p in (("ref.metrics.anti.r100", 0, "14"), ("ref.metrics.anti.r50", 1, "9")):
        def rec(ctx, i=i):
            v = ctx.numbers(METRICS, None, METRICS_ANTI)        # [0.075, 14, 100, 9, 50]
            return I.min_vetoing_count(int(v[2 + 2 * i]), float(v[0]))
        reg.figure(fid, key=METRICS, anchor=METRICS_ANTI, printed=p, kind="exact", recompute=rec)
    for fid, i, p in (("ref.metrics.not_anti.r100", 0, "4"), ("ref.metrics.not_anti.r120", 1, "5")):
        def rec(ctx, i=i):
            v = ctx.numbers(METRICS, None, METRICS_NOT)         # [0.10, 4, 100, 5, 120, 0, 40, 50, 30]
            return I.max_passing_count(int(v[2 + 2 * i]), float(v[0]))
        reg.figure(fid, key=METRICS, anchor=METRICS_NOT, printed=p, kind="exact", recompute=rec)

    def r40_50(ctx, pick):
        v = ctx.numbers(METRICS, None, METRICS_NOT)
        counts = [I.max_passing_count(r, float(v[0])) for r in range(int(v[6]), int(v[7]) + 1)]
        return pick(counts)
    # 'x = 0 at R = 40-50': the largest and the smallest passing count over R = 40, ..., 50 are both 0
    reg.figure("ref.metrics.not_anti.r40_50.max", key=METRICS, anchor="x = 0 at R = 40-50", printed="0",
               kind="exact", recompute=lambda ctx: r40_50(ctx, max))
    reg.figure("ref.metrics.not_anti.r40_50.min", key=METRICS, anchor="x = 0 at R = 40-50", printed="0",
               kind="exact", recompute=lambda ctx: r40_50(ctx, min))

    def unattainable(ctx):
        v = ctx.numbers(METRICS, None, METRICS_NOT)
        r = int(v[8])
        return r if I.max_passing_count(r, float(v[0])) < 0 else -1
    # 'unattainable at R = 30': no count of R = 30 has an upper limit <= 0.10 (the stated R if so, else -1)
    reg.figure("ref.metrics.not_anti.r30", key=METRICS, anchor="unattainable at R = 30", printed="30", kind="exact",
               recompute=unattainable)
