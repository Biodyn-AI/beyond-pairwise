"""Register entry 7 of sim.switch_register (motifs.primary_statistic_rule -> app.motifs_primary_statistic), with the
companion key motifs.label_oc_rule (statuses and the coverage flag) and the figures that motifs.primary_statistic_rule
and sim.motifs_metrics quote (exact).

* Statuses over the R = 120 A1 datasets (shared.mc_interval): pass at x <= x_pass (the largest count with an upper
  limit <= 0.10), fail at x >= x_fail (the smallest count with a lower limit > 0.05); P(pass) and P(fail) are binomial
  at the stated false-'excess' rates; under the 1.5 a0 default (a0 = shared.alpha / 2 for a one-sided label error,
  sim.switch_rules (iii)) only the counts with an upper limit <= 0.0375 pass.
* P(switch) under independence of the two statistics' counts (the planning arithmetic): clause (a) = P(theta passes)
  x P(theta^cal does not pass); clause (b) = P(both pass) x P_b, P_b the probability that the Newcombe (1998) method
  10 paired 95% interval of the false-'explained' difference (theta^cal minus theta) over the 40 A4 datasets lies
  above 0, by exact enumeration of the 12,341 tables of the four-cell multinomial (method 10 with its continuity
  rule for phi: AD - BC above N/2 is reduced by N/2, between 0 and N/2 set to 0, below 0 kept).  The figures at
  'equal false-'explained' rates' and at 'theta^cal-only discordance 0.15 and 0.25' are those of the planning
  arithmetic's configurations (P(both 'explained'), P(theta^cal only), P(theta only)) = (0.10, 0.05, 0.05) and
  (0.20, 0.10, 0.10), and (0.10, 0.15, 0) and (0.10, 0.25, 0); the keys state the discordances, not the shares of
  datasets that both statistics label 'explained'.  The range 0.075-0.091 runs from clause (a) alone (clause (b) not
  evaluable) to clause (a) plus clause (b) at the larger P_b.
* The A1 size for a tighter pass bound b at P(pass | 0.025) >= 0.90: the first R that reaches it and the smallest R
  from which it holds at every larger R (the probability is a sawtooth in R), searched to R = 5,000.
* Coverage flag: the largest x_cov whose upper limit over the 240 arm-A datasets is < 0.95.
"""
from __future__ import annotations

import math
from decimal import Decimal
from functools import lru_cache
from itertools import product

import numpy as np
from scipy import stats
from scipy.special import gammaln

from sagmb.sim import intervals as I
from sim_arithmetic import harness as H

ENTRY = 7
OC = H.entry_field(ENTRY)
DECISION = H.entry_field(ENTRY, "decision")
LIMITS = H.entry_field(ENTRY, "limits")
RULE = "motifs.primary_statistic_rule"
LABEL_OC = "motifs.label_oc_rule"
METRICS = "sim.motifs_metrics"
TIER1 = "sim.motifs_tier1"

Z975 = float(stats.norm.ppf(0.975))
A4_DATASETS = 40                 # clause (b) reads all 40 A4 datasets (named cells; read below from the text)
TRUTH_DATASETS = 4               # 'four n = 50,000 truth datasets' (a word, not a number token)
R_SEARCH = 5000                  # largest A1 R searched for a tighter pass bound
# planning configurations of clause (b): (P(both 'explained'), P(theta^cal only), P(theta only))
EQUAL_RATES = ((0.10, 0.05, 0.05), (0.20, 0.10, 0.10))
DISCORDANT_BOTH = 0.10

PASS_D = "over the 120 A1 datasets is <= 0.10 (x <= 5)"
FAIL_D = "fails if its lower limit exceeds 0.05 (x >= 12)"


# ----------------------------------------------------------------------------- statuses
def x_pass(R: int, bound: float) -> int:
    return I.max_passing_count(int(R), bound)


def x_fail(R: int, bound: float) -> int:
    return I.min_vetoing_count(int(R), bound)


def about_resolution(printed) -> tuple:
    """The resolution of an 'about' figure: the unit of the last nonzero digit of each printed value ('about 2,050'
    -> 10, 'about 0.42' -> 0.01, 'about 0.20' -> 0.1, 'about 3e-5' -> 1e-5)."""
    ps = printed if isinstance(printed, tuple) else (printed,)
    return tuple(Decimal(1).scaleb(H.printed_value(p).normalize().as_tuple().exponent) for p in ps)


class Rule:
    """The status thresholds and the A1 R read from the entry's decision field."""

    def __init__(self, ctx):
        R, self.pass_bound = ctx.numbers(H.REGISTER, DECISION, PASS_D)[:2]
        self.R = int(R)
        self.pass_bound = float(self.pass_bound)
        self.fail_bound = float(ctx.numbers(H.REGISTER, DECISION, FAIL_D)[0])
        self.xp = x_pass(self.R, self.pass_bound)
        self.xf = x_fail(self.R, self.fail_bound)
        self.nominal = float(ctx.texts["shared.alpha"]) / 2         # a0 of a one-sided label error

    def p_pass(self, rate: float, R: int | None = None) -> float:
        R = self.R if R is None else R
        xp = self.xp if R == self.R else x_pass(R, self.pass_bound)
        return float(stats.binom.cdf(xp, R, rate)) if xp >= 0 else 0.0

    def p_fail(self, rate: float) -> float:
        return float(stats.binom.sf(self.xf - 1, self.R, rate))


# ----------------------------------------------------------------------------- clause (b): Newcombe method 10
def _wilson(x, n):
    p = x / n
    den = 1 + Z975 ** 2 / n
    cen = (p + Z975 ** 2 / (2 * n)) / den
    hw = Z975 * np.sqrt(p * (1 - p) / n + Z975 ** 2 / (4 * n * n)) / den
    return cen - hw, cen + hw


def newcombe_lower(a, b, c, d):
    """Lower limit of the Newcombe (1998) method 10 paired 95% interval of p1 - p2 (arrays): a both, b only 1, c only
    2, d neither."""
    a, b, c, d = (np.asarray(v, dtype=float) for v in (a, b, c, d))
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, _ = _wilson(a + b, n)
    _, u2 = _wilson(a + c, n)
    num = a * d - b * c
    num = np.where(num > n / 2, num - n / 2, np.where(num < 0, num, 0.0))
    den = np.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    phi = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    return p1 - p2 - np.sqrt((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2)


@lru_cache(maxsize=None)
def _tables(n: int):
    """Every paired table (a, b, c, d) of n datasets and whether its Newcombe lower limit is above 0."""
    t = np.array([(a, b, c, n - a - b - c) for a, b, c in product(range(n + 1), repeat=3) if a + b + c <= n])
    return t, newcombe_lower(*t.T) > 0


def p_newcombe_positive(n: int, pa: float, pb: float, pc: float) -> float:
    """P(Newcombe lower limit > 0) under the multinomial(n; pa, pb, pc, 1 - pa - pb - pc), every table enumerated."""
    t, pos = _tables(n)
    probs = np.array([pa, pb, pc, 1.0 - pa - pb - pc])
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.log(np.where(probs > 0, probs, 1.0))
        lp = gammaln(n + 1) - gammaln(t + 1).sum(1) + np.where(t > 0, t * logp, 0.0).sum(1)
    ok = np.all((t == 0) | (probs > 0), axis=1)
    return float(np.exp(lp[pos & ok]).sum())


def clause_b_range(ctx) -> tuple[float, float]:
    n = a4_datasets(ctx)
    vals = [p_newcombe_positive(n, *cfg) for cfg in EQUAL_RATES]
    return min(vals), max(vals)


def a4_datasets(ctx) -> int:
    return int(ctx.numbers(H.REGISTER, H.entry_field(ENTRY, "named_cells"), "R = 40: the 'explained' labels of both "
                           "statistics on all 40 datasets")[-1])


# ----------------------------------------------------------------------------- tighter pass bounds
def tighter_r(rule: Rule, bound: float, target: float) -> tuple[int, int]:
    """(first R with P(pass | a0) >= target, smallest R from which it holds at every R up to R_SEARCH)."""
    R = np.arange(1, R_SEARCH + 1)
    xp = I.max_passing_count(R, bound)
    p = np.where(xp >= 0, stats.binom.cdf(xp, R, rule.nominal), 0.0)
    ok = p >= target
    bad = np.nonzero(~ok)[0]
    return int(R[np.nonzero(ok)[0][0]]), int(R[bad[-1]] + 1)


# ----------------------------------------------------------------------------- registration
def register(reg):
    reg.flags(ENTRY, low_protection={
        "1.5 x nominal": "Low-protection (sim.replicate_policy (D)): the pass condition holds with 0.705 > 0.10"})
    _statuses(reg)
    _switch(reg)
    _resolution(reg)
    _label_oc(reg)


def _statuses(reg):
    reg.figure("e07.decision.pass_x", key=H.REGISTER, field=DECISION, anchor=PASS_D, printed="5", kind="exact",
               recompute=lambda ctx: Rule(ctx).xp)
    reg.figure("e07.decision.fail_x", key=H.REGISTER, field=DECISION, anchor=FAIL_D, printed="12", kind="exact",
               recompute=lambda ctx: Rule(ctx).xf)
    reg.figure("e07.limits.pass_x", key=H.REGISTER, field=LIMITS, anchor="pass x <= 5 of 120 (upper 0.0946)",
               printed="5", kind="exact", recompute=lambda ctx: Rule(ctx).xp)
    reg.figure("e07.limits.pass_upper", key=H.REGISTER, field=LIMITS, anchor="pass x <= 5 of 120 (upper 0.0946)",
               printed="0.0946", kind="exact", recompute=lambda ctx: I.clopper_pearson(Rule(ctx).xp, Rule(ctx).R)[1])
    reg.figure("e07.limits.fail_x", key=H.REGISTER, field=LIMITS, anchor="fail x >= 12 (lower 0.0527)", printed="12",
               kind="exact", recompute=lambda ctx: Rule(ctx).xf)
    reg.figure("e07.limits.fail_lower", key=H.REGISTER, field=LIMITS, anchor="fail x >= 12 (lower 0.0527)",
               printed="0.0527", kind="exact", recompute=lambda ctx: I.clopper_pearson(Rule(ctx).xf, Rule(ctx).R)[0])
    reg.figure("e07.limits.t3", key=H.REGISTER, field=LIMITS,
               anchor="t_3,0.975 = 3.182 over four n = 50,000 truth datasets", printed="3.182", kind="exact",
               recompute=lambda ctx: float(stats.t.ppf(0.975, TRUTH_DATASETS - 1)))
    for fid, anchor, p, rate_i, kw in (
            ("e07.pass.nominal", "P(pass | false-'excess' 0.025, nominal) = 0.919", "0.919", 0,
             dict(entry=ENTRY, role="nominal", case="theta passes at nominal")),
            ("e07.pass.one_half", "| 0.0375 (1.5 x nominal) = 0.705", "0.705", 0,
             dict(entry=ENTRY, role="one_cell", case="1.5 x nominal")),
            ("e07.pass.005", "| 0.05 = 0.442", "0.442", 0, {}),
            ("e07.pass.010", "| 0.10 = 0.016", "0.016", 0, {})):
        reg.figure(fid, key=H.REGISTER, field=OC, anchor=anchor, printed=p, kind="exact",
                   recompute=lambda ctx, a=anchor, i=rate_i: Rule(ctx).p_pass(
                       float(ctx.numbers(H.REGISTER, OC, a)[i])), **kw)
    for fid, anchor, p in (("e07.fail.010", "P(fail | 0.10) = 0.544", "0.544"),
                           ("e07.fail.0025", "P(fail | 0.025) = 0.0001", "0.0001")):
        reg.figure(fid, key=H.REGISTER, field=OC, anchor=anchor, printed=p, kind="exact",
                   recompute=lambda ctx, a=anchor: Rule(ctx).p_fail(float(ctx.numbers(H.REGISTER, OC, a)[0])))
    default = "under the 1.5 a0 default only x = 0 of 120 would pass (P(pass | 0.025) = 0.048)"

    def default_x(ctx):
        r = Rule(ctx)
        return x_pass(r.R, float(I.as_fraction("1.5") * I.as_fraction(r.nominal)))

    def default_p(ctx):
        r = Rule(ctx)
        return float(stats.binom.cdf(default_x(ctx), r.R, r.nominal))
    reg.figure("e07.default.pass_x", key=H.REGISTER, field=OC, anchor=default, printed="0", kind="exact",
               recompute=default_x)
    reg.figure("e07.default.p", key=H.REGISTER, field=OC, anchor=default, printed="0.048", kind="exact",
               recompute=default_p)
    rule_default = "at which only x = 0 of 120 would pass (P(pass | 0.025) = 0.048)"
    reg.figure("e07.rule.default.pass_x", key=RULE, anchor=rule_default, printed="0", kind="exact",
               recompute=default_x)
    reg.figure("e07.rule.default.p", key=RULE, anchor=rule_default, printed="0.048", kind="exact",
               recompute=default_p)
    one_half = "at R = 120 a statistic whose false-'excess' rate is 1.5 a0 = 0.0375 passes with probability 0.705"
    reg.figure("e07.rule.one_half_rate", key=RULE, anchor=one_half, printed="0.0375", kind="exact",
               recompute=lambda ctx: I.as_fraction("1.5") * I.as_fraction(Rule(ctx).nominal))
    reg.figure("e07.rule.one_half_pass", key=RULE, anchor=one_half, printed="0.705", kind="exact",
               recompute=lambda ctx: Rule(ctx).p_pass(1.5 * Rule(ctx).nominal))
    metrics = "(0.919 and 0.705 at 120 datasets)"
    reg.figure("e07.metrics.nominal", key=METRICS, anchor=metrics, printed="0.919", kind="exact",
               recompute=lambda ctx: Rule(ctx).p_pass(Rule(ctx).nominal))
    reg.figure("e07.metrics.one_half", key=METRICS, anchor=metrics, printed="0.705", kind="exact",
               recompute=lambda ctx: Rule(ctx).p_pass(1.5 * Rule(ctx).nominal))


def _switch_a(rule: Rule, cal: float, theta: float) -> float:
    """P(switch through clause (a)) = P(theta passes) x P(theta^cal does not pass), independent counts."""
    return rule.p_pass(theta) * (1 - rule.p_pass(cal))


def _switch(reg):
    def a(ctx):
        r = Rule(ctx)
        return _switch_a(r, r.nominal, r.nominal)

    def b(ctx):
        r = Rule(ctx)
        lo, hi = clause_b_range(ctx)
        both = r.p_pass(r.nominal) ** 2
        return both * lo, both * hi
    reg.figure("e07.switch.range", key=H.REGISTER, field=OC,
               anchor="P(switch) under independence of the two counts: 0.075-0.091 with both at 0.025",
               printed=("0.075", "0.091"), kind="range", recompute=lambda ctx: (a(ctx), a(ctx) + b(ctx)[1]))
    clauses = "(0.075 through clause (a), 0.007-0.016 through clause (b) when evaluable)"
    reg.figure("e07.switch.a", key=H.REGISTER, field=OC, anchor=clauses, printed="0.075", kind="exact", recompute=a)
    reg.figure("e07.switch.b", key=H.REGISTER, field=OC, anchor=clauses, printed=("0.007", "0.016"), kind="range",
               recompute=b)
    reg.figure("e07.kept", key=H.REGISTER, field=OC, anchor="so P(theta^cal kept | nominal) = 0.909-0.925",
               printed=("0.909", "0.925"), kind="range", recompute=lambda ctx: (1 - a(ctx) - b(ctx)[1], 1 - a(ctx)))
    for fid, anchor, p, f in (
            ("e07.switch.cal010", "0.904 with theta^cal at 0.10 and theta at 0.025", "0.904",
             lambda r, v: _switch_a(r, float(v[1]), float(v[2]))),
            ("e07.switch.cal005", "0.513 with theta^cal at 0.05", "0.513",
             lambda r, v: _switch_a(r, float(v[1]), r.nominal)),
            ("e07.switch.theta010", "0.001 with theta at 0.10", "0.001",
             lambda r, v: _switch_a(r, r.nominal, float(v[1])))):
        # P(switch) with the stated rates (clause (a)); the planning arithmetic's reading of these three figures
        reg.figure(fid, key=H.REGISTER, field=OC, anchor=anchor, printed=p, kind="exact",
                   recompute=lambda ctx, a_=anchor, f=f: f(Rule(ctx), ctx.numbers(H.REGISTER, OC, a_)))
    reg.figure("e07.clause_b.equal", key=H.REGISTER, field=OC,
               anchor="Clause (b): 0.008-0.019 at equal false-'explained' rates", printed=("0.008", "0.019"),
               kind="range", recompute=clause_b_range)
    disc = "0.737 and 0.984 with theta^cal-only discordance 0.15 and 0.25"
    for i, p in enumerate(("0.737", "0.984")):
        reg.figure(f"e07.clause_b.discordance.{i}", key=H.REGISTER, field=OC, anchor=disc, printed=p, kind="exact",
                   recompute=lambda ctx, i=i: p_newcombe_positive(
                       a4_datasets(ctx), DISCORDANT_BOTH, float(ctx.numbers(H.REGISTER, OC, disc)[2 + i]), 0.0))


def _resolution(reg):
    nlr = "Not low resolution at R = 120 (0.919 >= 0.90; 0.677 at R = 80, low resolution)"
    reg.figure("e07.not_low_res.r120", key=H.REGISTER, field=OC, anchor=nlr, printed="0.919", kind="exact",
               recompute=lambda ctx: Rule(ctx).p_pass(Rule(ctx).nominal))
    reg.figure("e07.not_low_res.r80", key=H.REGISTER, field=OC, anchor=nlr, printed="0.677", kind="exact",
               recompute=lambda ctx: Rule(ctx).p_pass(Rule(ctx).nominal, int(ctx.numbers(H.REGISTER, OC, nlr)[-1])))
    lp = ("Low-protection (sim.replicate_policy (D)): the pass condition holds with 0.705 > 0.10 for a statistic at "
          "1.5 x nominal (0.0375)")
    reg.figure("e07.low_prot.pass", key=H.REGISTER, field=OC, anchor=lp, printed="0.705", kind="exact",
               recompute=lambda ctx: Rule(ctx).p_pass(float(ctx.numbers(H.REGISTER, OC, lp)[-1])))

    def primary(ctx):
        r = Rule(ctx)
        lo, hi = clause_b_range(ctx)
        pt, pc = r.p_pass(1.5 * r.nominal), r.p_pass(r.nominal)
        return tuple(pt * ((1 - pc) + pc * pb) for pb in (lo, hi))
    reg.figure("e07.low_prot.switch", key=H.REGISTER, field=OC,
               anchor="with theta^cal at nominal, theta at 1.5 x nominal becomes primary with 0.063-0.070",
               printed=("0.063", "0.070"), kind="range", recompute=primary)
    b0375 = "a bound of 0.0375 at P(pass | 0.025) >= 0.90 needs about 2,050-2,170 A1 datasets"
    b005 = "a bound of 0.05 about 610-660 (still low-protection, 0.307)"
    reg.figure("e07.tighter.b0375", key=H.REGISTER, field=OC, anchor=b0375, printed=("2,050", "2,170"),
               kind="about", resolution=about_resolution(("2,050", "2,170")),
               recompute=lambda ctx: tighter_r(Rule(ctx), float(ctx.numbers(H.REGISTER, OC, b0375)[0]),
                                               float(ctx.numbers(H.REGISTER, OC, b0375)[2])))

    def b005_r(ctx):
        return tighter_r(Rule(ctx), float(ctx.numbers(H.REGISTER, OC, b005)[0]),
                         float(ctx.numbers(H.REGISTER, OC, b0375)[2]))
    reg.figure("e07.tighter.b005", key=H.REGISTER, field=OC, anchor=b005, printed=("610", "660"), kind="about",
               resolution=about_resolution(("610", "660")), recompute=b005_r)

    def b005_protection(ctx):
        # P(pass | 1.5 a0) at the first R that reaches P(pass | a0) >= 0.90 with the bound 0.05
        r = Rule(ctx)
        R = b005_r(ctx)[0]
        xp = x_pass(R, float(ctx.numbers(H.REGISTER, OC, b005)[0]))
        return float(stats.binom.cdf(xp, R, 1.5 * r.nominal))
    reg.figure("e07.tighter.b005.protection", key=H.REGISTER, field=OC, anchor=b005, printed="0.307", kind="exact",
               recompute=b005_protection)


def _label_oc(reg):
    lo = LABEL_OC
    reg.figure("e07.label_oc.pass_x", key=lo, printed="5", kind="exact",
               anchor="s passes if the Clopper-Pearson two-sided 95% upper limit of x/120 is <= 0.10 (x <= 5)",
               recompute=lambda ctx: Rule(ctx).xp)
    reg.figure("e07.label_oc.fail_x", key=lo, anchor="s fails if its lower limit exceeds 0.05 (x >= 12)", printed="12",
               kind="exact", recompute=lambda ctx: Rule(ctx).xf)
    reg.figure("e07.label_oc.undetermined_lo", key=lo, anchor="6 <= x <= 11 is undetermined", printed="6",
               kind="exact", recompute=lambda ctx: Rule(ctx).xp + 1)
    reg.figure("e07.label_oc.undetermined_hi", key=lo, anchor="6 <= x <= 11 is undetermined", printed="11",
               kind="exact", recompute=lambda ctx: Rule(ctx).xf - 1)
    kish = "df = floor(D_Kish) - 1 with D_Kish of the arm-A donor shares, 8.55, so df = 7"
    reg.figure("e07.label_oc.df", key=lo, anchor=kish, printed="7", kind="exact",
               recompute=lambda ctx: math.floor(ctx.numbers(lo, None, kish)[1]) - int(ctx.numbers(lo, None, kish)[0]))

    def arm_a(ctx):
        cells = (("A1: H_0^prog, k0 = 9, R = 120", -1), ("k_ct < k0), R = 30", -1), ("phi = 0, R = 50", -1),
                 ("phi = 1.0, R = 40 (240 datasets)", 1))
        r = [ctx.numbers(TIER1, None, a)[i] for a, i in cells]
        return int(sum(r))
    reg.figure("e07.tier1.arm_a", key=TIER1, anchor="phi = 1.0, R = 40 (240 datasets)", printed="240", kind="exact",
               recompute=arm_a)
    reg.figure("e07.label_oc.coverage_n", key=lo, anchor="x_cov = the number of the 240 arm-A datasets (A1-A4)",
               printed="240", kind="exact", recompute=arm_a)
    reg.figure("e07.metrics.coverage_n", key=METRICS, anchor="(n, 240 at the F1 R)", printed="240", kind="exact",
               recompute=arm_a)
    cov = "if the Clopper-Pearson upper limit of x_cov/240 is < 0.95 (x_cov <= 220)"

    def flag_x(ctx):
        n = arm_a(ctx)
        bound = float(ctx.numbers(lo, None, cov)[1])
        _, up = I.clopper_pearson(np.arange(n + 1), n)
        return int(np.nonzero(up < bound)[0].max())
    reg.figure("e07.label_oc.coverage_flag", key=lo, anchor=cov, printed="220", kind="exact", recompute=flag_x)
