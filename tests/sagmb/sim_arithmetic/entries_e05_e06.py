"""Register entries 5 and 6 of sim.switch_register (leadlag.m7_calls_rule -> app.leadlag_m7_calls and
leadlag.theta_s_rule -> app.leadlag_theta_s_role): pooled Korn-Graubard rates of mimic_B_plasma (exact).

The figures are computed as the entries state them:

* integer-binomial proxy ('by an integer binomial at round(n_eff)'): a pooled cell of effective size n_eff passes
  with P(Bin(n, p) <= x_max(n)) and a veto cell vetoes with P(Bin(n, p) >= x_min(n)), n = n_eff rounded half up,
  x_max (x_min) the largest (smallest) count with a Clopper-Pearson upper (lower) limit <= (>) 0.075; n_eff = the
  pooled tests divided by the design effect (6.9 for the 64-pair pool, the planning value, or the model's);
* continuous limit ('the rule's Korn-Graubard limit has non-integer Beta arguments'): the pool passes when its rate
  is at most p*(n_eff), the rate whose upper limit at x_eff = p n_eff equals 0.075, and a cell vetoes when its rate
  exceeds the rate whose lower limit equals 0.075; the pooled rate is normal (mean p, variance p (1 - p) / n_eff) or
  beta with that mean and variance ('under a normal or beta law of the pooled rate');
* the common-V-error model of the design effect: a relative error W ~ chi2_nu / nu of V is common to the pairs of a
  dataset (nu = the M7 df of B_plasma, 7.07, leadlag.m7), a pair is non-covered with P(W) = 2 (1 - Phi(t_(0.975, nu)
  sqrt(W))), the intra-dataset correlation of the indicators is ICC = Var P(W) / (E P (1 - E P)) and a cluster of m
  pairs has design effect 1 + (m - 1) ICC (numerical integration over W);
* the parts of a rule combined by independence (the nominal operating characteristic is the independence product,
  which the union bound confirms: the summed nominal fire probabilities of the veto cells).

Each entry's figures read its own texts (:class:`Pool`): the pass and veto limits of its criterion, its planning design
effect, its R and its veto cells; entry 5 its 64 pairs per dataset and 16,000 tests, entry 6 its pairs as N = 16,000 s
pooled tests over its R.  A veto cell of either entry has the 8 pairs per dataset of one mechanism x profile cell.

Shares and R: s = landmark share x screen-pass share, N = 16,000 s pooled tests at R = 250 datasets of 64 pairs; the
R restoring 0.90 and the share and design-effect limits use the robust effective size n0, the smallest n_eff from
which P(pass | 0.05) >= 0.90 at every larger n_eff (searched to 10,000), as the entry's '(n_eff >= 1,051)' does.
The share figures over a grid ('>= 0.90 for every s >= 0.454', 'P(pass | 0.05) >= 0.99 for s >= 0.30') are taken on
the planning arithmetic's grids: shares 0.400-1.000 by 0.001, and 0.30-0.50 by 0.05 at each share's own model design
effect (cluster 64 s pairs).  The one-cell figure 'at the model design effects 3.6-3.92' is taken at the planning
arithmetic's design effects 3.6, 3.64, 3.7, 3.8, 3.9, 3.914 and 3.92 with the cell's veto at the model design effect
of an 8-pair cell.
"""
from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy import integrate, stats
from scipy.optimize import brentq

from sagmb.sim import intervals as I
from sim_arithmetic import harness as H

OC5, OC6 = H.entry_field(5), H.entry_field(6)
N_MAX = 10_000                   # largest effective size searched for the robust threshold n0
S_GRID = tuple(round(0.400 + 0.001 * i, 3) for i in range(601))      # shares 0.400-1.000 (planning grid)
S_MODEL = (0.30, 0.35, 0.40, 0.45, 0.50)                             # shares of the model-pool check
DE_MODEL_GRID = (3.6, 3.64, 3.7, 3.8, 3.9, 3.914, 3.92)               # planning design effects of the one-cell figure
MECHANISMS, PROFILES = 4, 2      # M_ident, M_aff, M_hill02, M_hill08 x (sigmoid, pulse) profiles

# anchors of the numbers read from the texts
PLAN = "Direct, design effect 6.9 for the 64-pair pool"
PLAN6 = "At the planning design effect 6.9"
TESTS = "(both profiles; 64 pairs per dataset; 16,000 tests)"
TESTS6 = "N = 16,000 s pooled tests"
R5, R6 = "R = 250 datasets", "(R = 250; M8)"
PULSE = "the 4 pulse-profile cells"
FULL = "(R = 100, the same pool at n = N_L; 6,400 tests, expected effective count 928; read)"
M7_DF = "so df = 7.07, 6.61 and 2.75"
LIMITS = {5: ("has a Korn-Graubard 95% upper limit <= 0.075, and no veto cell has a Korn-Graubard 95% lower limit "
              "> 0.075"),
          6: ("has a Korn-Graubard 95% upper limit <= 0.075, and no pulse-profile cell has a Korn-Graubard 95% lower "
              "limit > 0.075")}


# ----------------------------------------------------------------------------- Clopper-Pearson arithmetic
def half_up_int(x) -> int:
    return math.floor(Fraction(repr(float(x))) + Fraction(1, 2))


def about_resolution(printed) -> tuple:
    """The resolution of an 'about' figure: the unit of the last nonzero digit of each printed value ('about 2,050'
    -> 10, 'about 0.42' -> 0.01, 'about 0.20' -> 0.1, 'about 3e-5' -> 1e-5)."""
    ps = printed if isinstance(printed, tuple) else (printed,)
    return tuple(Decimal(1).scaleb(H.printed_value(p).normalize().as_tuple().exponent) for p in ps)


def pass_int(p, n_eff, limit: float) -> float:
    n = half_up_int(n_eff)
    xm = I.max_passing_count(n, limit)
    return float(stats.binom.cdf(xm, n, float(p))) if xm >= 0 else 0.0


def veto_int(p, n_eff, limit: float) -> float:
    n = max(half_up_int(n_eff), 1)
    xv = I.min_vetoing_count(n, limit)
    return float(stats.binom.sf(xv - 1, n, float(p))) if xv <= n else 0.0


@lru_cache(maxsize=None)
def robust_n_eff(p: float, limit: float, target: float = 0.90) -> int:
    """The smallest n0 with P(pass | p) >= target at every integer n_eff from n0 to N_MAX."""
    n = np.arange(1, N_MAX + 1)
    xm = I.max_passing_count(n, limit)
    ok = np.where(xm >= 0, stats.binom.cdf(xm, n, p), 0.0) >= target
    return int(n[np.nonzero(~ok)[0][-1]] + 1)


def p_star(n_eff: float, limit: float) -> float:
    return float(brentq(lambda p: stats.beta.ppf(0.975, p * n_eff + 1, n_eff - p * n_eff) - limit, 1e-7, limit,
                        xtol=1e-14))


def p_low_star(n_eff: float, limit: float) -> float:
    return float(brentq(lambda p: stats.beta.ppf(0.025, p * n_eff, n_eff - p * n_eff + 1) - limit, limit, 0.5,
                        xtol=1e-14))


def pass_law(law: str, p, n_eff, limit: float) -> float:
    p = float(p)
    if law == "normal":
        return float(stats.norm.cdf((p_star(n_eff, limit) - p) / math.sqrt(p * (1 - p) / n_eff)))
    s = n_eff - 1
    return float(stats.beta.cdf(p_star(n_eff, limit), p * s, (1 - p) * s))


def veto_law(law: str, p, n_eff, limit: float) -> float:
    p = float(p)
    if law == "normal":
        return float(stats.norm.sf((p_low_star(n_eff, limit) - p) / math.sqrt(p * (1 - p) / n_eff)))
    s = n_eff - 1
    return float(stats.beta.sf(p_low_star(n_eff, limit), p * s, (1 - p) * s))


LAWS = ("normal", "beta")


def over_laws(f) -> tuple[float, float]:
    vals = [f(law) for law in LAWS]
    return min(vals), max(vals)


# ----------------------------------------------------------------------------- common-V-error design effect
@lru_cache(maxsize=None)
def icc(nu: float) -> float:
    t = float(stats.t.ppf(0.975, nu))

    def g(w):
        return 2 * stats.norm.sf(t * math.sqrt(w))

    def dens(w):
        return stats.chi2.pdf(w * nu, nu) * nu
    m1 = integrate.quad(lambda w: g(w) * dens(w), 0, np.inf, limit=200)[0]
    m2 = integrate.quad(lambda w: g(w) ** 2 * dens(w), 0, np.inf, limit=200)[0]
    return (m2 - m1 * m1) / (m1 * (1 - m1))


class Pool:
    """The design of mimic_B_plasma (and fullmimic_B_plasma) as register entry ``entry`` (5 or 6) states it."""

    def __init__(self, ctx, entry: int = 5):
        named, veto = H.entry_field(entry, "named_cells"), H.entry_field(entry, "veto_cells")
        lim = ctx.numbers(H.REGISTER, H.entry_field(entry, "criterion"), LIMITS[entry])     # [95, 0.075, 95, 0.075]
        self.limit, self.veto_limit = float(lim[1]), float(lim[3])
        if entry == 5:
            self.de = float(ctx.numbers(H.REGISTER, OC5, PLAN)[0])
            self.pairs, self.tests = (int(v) for v in ctx.numbers(H.REGISTER, named, TESTS))
            self.R = int(ctx.numbers(H.REGISTER, named, R5)[0])
            self.cells = MECHANISMS * PROFILES          # 'the 8 mechanism x profile cells'
            self.R_full = int(ctx.numbers(H.REGISTER, veto, FULL)[0])
        else:
            self.de = float(ctx.numbers(H.REGISTER, OC6, PLAN6)[0])
            self.R = int(ctx.numbers(H.REGISTER, named, R6)[0])
            self.tests = int(ctx.numbers(H.REGISTER, OC6, TESTS6)[0])
            self.pairs = self.tests // self.R
            self.cells = int(ctx.numbers(H.REGISTER, veto, PULSE)[0])
        self.cell_pairs = self.pairs // (MECHANISMS * PROFILES)        # one mechanism x profile cell
        self.nu = float(ctx.numbers("leadlag.m7", None, M7_DF)[0])
        self.nominal = float(ctx.texts["shared.alpha"])

    def pass_int(self, p, n_eff) -> float:
        return pass_int(p, n_eff, self.limit)

    def veto_int(self, p, n_eff) -> float:
        return veto_int(p, n_eff, self.veto_limit)

    def pass_law(self, law: str, p, n_eff) -> float:
        return pass_law(law, p, n_eff, self.limit)

    def veto_law(self, law: str, p, n_eff) -> float:
        return veto_law(law, p, n_eff, self.veto_limit)

    def n0(self) -> int:
        """The robust effective size of the pool at nominal."""
        return robust_n_eff(self.nominal, self.limit)

    def de_model(self, m) -> float:
        return 1 + (float(m) - 1) * icc(self.nu)

    def n_pool(self, s=1.0, R=None, de=None) -> float:
        return (self.R if R is None else R) * self.pairs * float(s) / (self.de if de is None else de)

    def n_cell(self, de=None) -> float:
        return self.R * self.cell_pairs / (self.de if de is None else de)

    def n_full(self, R=None) -> float:
        return (self.R_full if R is None else R) * self.pairs / self.de


# ----------------------------------------------------------------------------- registration helpers
def _fig(reg, fid, field, anchor, printed, recompute, kind="exact", **kw):
    reg.figure(fid, key=H.REGISTER, field=field, anchor=anchor, printed=printed, kind=kind, recompute=recompute, **kw)


def _nums(ctx, field, anchor):
    return ctx.numbers(H.REGISTER, field, anchor)


def pool6(ctx) -> Pool:
    return Pool(ctx, 6)


def register(reg):
    reg.flags(5, low_protection={
        "growing non-coverage": "low-protection against this alternative (sim.replicate_policy (D))",
        "one veto cell": "The rule is low-protection against an excess confined to one mechanism and profile"})
    reg.flags(6, low_protection={"one pulse-profile cell": "low-protection (sim.replicate_policy (D)). Contingency"})
    _entry5_design(reg)
    _entry5_oc(reg)
    _entry6_proxy(reg)
    _entry6_continuous(reg)
    _entry6_veto_restore(reg)


# ----------------------------------------------------------------------------- entry 5
def _entry5_design(reg):
    named, veto, form = H.entry_field(5, "named_cells"), H.entry_field(5, "veto_cells"), H.entry_field(5, "form")
    _fig(reg, "e05.named.tests", named, TESTS, "16,000", lambda ctx: Pool(ctx).R * Pool(ctx).pairs)
    _fig(reg, "e05.veto.cells", veto, "the 8 mechanism x profile cells", "8", lambda ctx: MECHANISMS * PROFILES)
    _fig(reg, "e05.veto.cell_pairs", veto, "(8 pairs per dataset each;", "8", lambda ctx: Pool(ctx).cell_pairs)
    cells = ("expected effective count 290 at the planning design effect 6.9 and 1,205 at the model design effect "
             "1.66; read)")
    _fig(reg, "e05.veto.n_eff_plan", veto, cells, "290",
         lambda ctx: Pool(ctx).n_cell(float(_nums(ctx, veto, cells)[1])))
    _fig(reg, "e05.veto.n_eff_model", veto, cells, "1,205",
         lambda ctx: Pool(ctx).n_cell(Pool(ctx).de_model(Pool(ctx).cell_pairs)))
    _fig(reg, "e05.veto.de_model", veto, cells, "1.66", lambda ctx: Pool(ctx).de_model(Pool(ctx).cell_pairs))
    _fig(reg, "e05.full.tests", veto, FULL, "6,400", lambda ctx: Pool(ctx).R_full * Pool(ctx).pairs)
    _fig(reg, "e05.full.n_eff", veto, FULL, "928", lambda ctx: Pool(ctx).n_full())
    union = "the union bound confirms to within 3e-4 (each veto cell fires at nominal with at most about 3e-5, direct)"

    def fire(ctx):
        P = Pool(ctx)
        return [P.veto_int(P.nominal, P.n_cell())] * P.cells + [P.veto_int(P.nominal, P.n_full())]
    _fig(reg, "e05.form.union", form, union, "3e-4", lambda ctx: sum(fire(ctx)), kind="bound", op="<=",
         note="the summed nominal fire probabilities of the 9 veto cells: the width of the union bound")
    _fig(reg, "e05.form.per_cell", form, union, "3e-5", lambda ctx: max(fire(ctx)), kind="about",
         resolution=about_resolution("3e-5"))


def _calls(P: Pool, pool_rate, cell_rates, full_rate, R_full=None) -> float:
    """P('calls') = P(pool passes) x prod P(cell does not veto) x P(fullmimic does not veto), independence."""
    out = P.pass_int(pool_rate, P.n_pool())
    for r in cell_rates:
        out *= 1 - P.veto_int(r, P.n_cell())
    return out * (1 - P.veto_int(full_rate, P.n_full(R_full)))


def _entry5_oc(reg):
    share = "P(pooled pass | 0.05) = 0.9986 at a screen-pass share of 1.0 (0.997 at 0.9, 0.993 at 0.8)"
    for i, p in enumerate(("0.9986", "0.997", "0.993")):
        _fig(reg, f"e05.pool.share.{i}", OC5, share, p, lambda ctx, i=i: Pool(ctx).pass_int(
            _nums(ctx, OC5, share)[0], Pool(ctx).n_pool(_nums(ctx, OC5, share)[2 + 2 * i])))
    alt = "| 0.06: 0.795; | 0.075 (1.5 x nominal): 0.021"
    _fig(reg, "e05.pool.p006", OC5, alt, "0.795",
         lambda ctx: Pool(ctx).pass_int(_nums(ctx, OC5, alt)[0], Pool(ctx).n_pool()))
    _fig(reg, "e05.pool.p0075", OC5, alt, "0.021",
         lambda ctx: Pool(ctx).pass_int(_nums(ctx, OC5, alt)[2], Pool(ctx).n_pool()))
    nv = "Veto cells, n_eff 290 at design effect 6.9: P(no veto in 8 | 0.05) = 0.9998"

    def no_veto(ctx):
        P = Pool(ctx)
        return (1 - P.veto_int(P.nominal, P.n_cell())) ** int(_nums(ctx, OC5, nv)[2])
    _fig(reg, "e05.veto.no_veto", OC5, nv, "0.9998", no_veto)
    power = ("one cell at 0.10 / 0.12 / 0.15 caught with 0.31 / 0.72 / 0.98 (0.85 / 0.999 / 1.0 at the model design "
             "effect 1.66 for 8 pairs)")
    for i, p in enumerate(("0.31", "0.72", "0.98")):
        _fig(reg, f"e05.veto.power.{i}", OC5, power, p,
             lambda ctx, i=i: Pool(ctx).veto_int(_nums(ctx, OC5, power)[i], Pool(ctx).n_cell()))
    _fig(reg, "e05.veto.power_model.de", OC5, power, "1.66", lambda ctx: Pool(ctx).de_model(Pool(ctx).cell_pairs))
    for i, p in enumerate(("0.85", "0.999", "1.0")):
        _fig(reg, f"e05.veto.power_model.{i}", OC5, power, p,
             lambda ctx, i=i: Pool(ctx).veto_int(_nums(ctx, OC5, power)[i],
                                                 Pool(ctx).n_cell(Pool(ctx).de_model(Pool(ctx).cell_pairs))))
    full = ("fullmimic_B_plasma at R = 100 (6,400 tests, n_eff 928): P(veto | 0.05) = 2.6e-8, | 0.075: 0.020, | 0.09: "
            "0.36, | 0.10: 0.75, | 0.12: 0.995")
    for i, p in enumerate(("2.6e-8", "0.020", "0.36", "0.75", "0.995")):
        _fig(reg, f"e05.full.veto.{i}", OC5, full, p,
             lambda ctx, i=i: Pool(ctx).veto_int(_nums(ctx, OC5, full)[3 + 2 * i], Pool(ctx).n_full()))

    def nominal_calls(ctx):
        P = Pool(ctx)
        return _calls(P, P.nominal, [P.nominal] * P.cells, P.nominal)
    _fig(reg, "e05.overall", OC5, "Overall: P('calls' | 0.05 in every cell) = 0.998", "0.998", nominal_calls,
         entry=5, role="nominal", case="calls at nominal")
    every = "P('calls' | 0.075 in the pool, every cell and fullmimic) = 0.017"

    def one_half_everywhere(ctx):
        P = Pool(ctx)
        r = float(_nums(ctx, OC5, every)[0])
        return _calls(P, r, [r] * P.cells, r)
    _fig(reg, "e05.one_half_everywhere", OC5, every, "0.017", one_half_everywhere, entry=5, role="one_cell",
         case="1.5 x nominal in the pool")
    grow = ("P('calls' | 0.06 at n/4 in the pool and every cell, 0.10 at n) = 0.20 (0.50 at 0.09 at n), against 0.61 "
            "(0.71) at fullmimic R = 25")

    def growing(ctx, full_i, R_full=None):
        v = _nums(ctx, OC5, grow)            # [0.06, 4, 0.10, 0.20, 0.50, 0.09, 0.61, 0.71, 25]
        P = Pool(ctx)
        return _calls(P, v[0], [v[0]] * P.cells, v[full_i], R_full)
    _fig(reg, "e05.growing", OC5, grow, "0.20", lambda ctx: growing(ctx, 2), entry=5, role="one_cell",
         case="growing non-coverage")
    _fig(reg, "e05.growing.p009", OC5, grow, "0.50", lambda ctx: growing(ctx, 5))
    _fig(reg, "e05.growing.r25", OC5, grow, "0.61", lambda ctx: growing(ctx, 2, int(_nums(ctx, OC5, grow)[-1])))
    _fig(reg, "e05.growing.r25_p009", OC5, grow, "0.71", lambda ctx: growing(ctx, 5, int(_nums(ctx, OC5, grow)[-1])))
    one = ("(one mechanism x profile cell at 0.075, the others at 0.05; pooled rate 0.0531 at n_eff 2,319): P(pooled "
           "pass) = 0.989, P(that cell vetoes) = 0.019, P(calls) = 0.97")

    def pooled(ctx):
        v = _nums(ctx, OC5, one)             # [0.075, 0.05, 0.0531, 2,319, 0.989, 0.019, 0.97]
        k = Pool(ctx).cells
        return (Fraction(str(v[0])) + (k - 1) * Fraction(str(v[1]))) / k
    _fig(reg, "e05.one_veto.rate", OC5, one, "0.0531", pooled)
    _fig(reg, "e05.one_veto.n_eff", OC5, one, "2,319", lambda ctx: Pool(ctx).n_pool())
    _fig(reg, "e05.one_veto.pool", OC5, one, "0.989", lambda ctx: Pool(ctx).pass_int(pooled(ctx), Pool(ctx).n_pool()))
    _fig(reg, "e05.one_veto.cell", OC5, one, "0.019",
         lambda ctx: Pool(ctx).veto_int(_nums(ctx, OC5, one)[0], Pool(ctx).n_cell()))

    def one_calls(ctx):
        v = _nums(ctx, OC5, one)
        P = Pool(ctx)
        return _calls(P, pooled(ctx), [v[0]] + [v[1]] * (P.cells - 1), pooled(ctx))
    _fig(reg, "e05.one_veto.calls", OC5, one, "0.97", one_calls, entry=5, role="one_cell", case="one veto cell")


# ----------------------------------------------------------------------------- entry 6
def _entry6_proxy(reg):
    # entry 6's R times the 64 pairs per dataset of the pool (entry 5's named cells)
    _fig(reg, "e06.tests", OC6, TESTS6, "16,000", lambda ctx: pool6(ctx).R * Pool(ctx).pairs)
    plan = "P(pass | 0.05) = 0.937 at s = 0.5, 0.906 at s = 0.45 (planning screen-pass 0.9), 0.857 at s = 0.40"
    for i, (p, s_i) in enumerate((("0.937", 2), ("0.906", 4), ("0.857", 7))):
        _fig(reg, f"e06.pass.{i}", OC6, plan, p, lambda ctx, s_i=s_i: pool6(ctx).pass_int(
            pool6(ctx).nominal, pool6(ctx).n_pool(_nums(ctx, OC6, plan)[s_i])))
    landmark = "N = 16,000 s pooled tests, s = landmark share x screen-pass share (design landmark share 0.5)"
    _fig(reg, "e06.planning_share", OC6, plan, "0.45",
         lambda ctx: Fraction(str(_nums(ctx, OC6, landmark)[-1])) * Fraction(str(_nums(ctx, OC6, plan)[5])))
    robust = "which is >= 0.90 for every s >= 0.454 (n_eff >= 1,051; 0.897 at s = 0.453)"

    def robust_share(ctx):
        P = pool6(ctx)
        target = float(_nums(ctx, OC6, robust)[0])
        ok = [P.pass_int(P.nominal, P.n_pool(s)) >= target for s in S_GRID]
        last_bad = max(i for i, o in enumerate(ok) if not o)
        return Fraction(str(S_GRID[last_bad + 1]))
    _fig(reg, "e06.robust.share", OC6, robust, "0.454", robust_share)
    _fig(reg, "e06.robust.n_eff", OC6, robust, "1,051", lambda ctx: pool6(ctx).n0())
    _fig(reg, "e06.pass.s0453", OC6, robust, "0.897",
         lambda ctx: pool6(ctx).pass_int(pool6(ctx).nominal, pool6(ctx).n_pool(_nums(ctx, OC6, robust)[-1])))
    _fig(reg, "e06.one_half", OC6, "P(pass | 0.075) = 0.02", "0.02",
         lambda ctx: pool6(ctx).pass_int(_nums(ctx, OC6, "P(pass | 0.075) = 0.02")[0], pool6(ctx).n_pool(0.5)),
         entry=6, role="one_cell", case="pool at 1.5 x nominal")
    de = ("Against the design effect at s = 0.5: 0.937 / 0.915 / 0.867 / 0.815 at 6.9 / 7.6 / 8.5 / 10, so >= 0.90 for "
          "every design effect <= 7.6 (<= 6.85 at s = 0.45; 7.75-7.85 and 6.97-7.07 at the continuous limit)")
    for i, p in enumerate(("0.937", "0.915", "0.867", "0.815")):
        _fig(reg, f"e06.de.{i}", OC6, "Against the design effect at s = 0.5: 0.937 / 0.915 / 0.867 / 0.815 at 6.9 / "
             "7.6 / 8.5 / 10", p, lambda ctx, i=i: pool6(ctx).pass_int(pool6(ctx).nominal, pool6(ctx).n_pool(
                 0.5, de=float(_nums(ctx, OC6, de)[5 + i]))))

    def de_max(ctx, s):
        P = pool6(ctx)
        return P.n_pool(s, de=1.0) / P.n0()        # the largest DE with n_eff >= n0
    _fig(reg, "e06.de.max_s05", OC6, "so >= 0.90 for every design effect <= 7.6", "7.6", lambda ctx: de_max(ctx, 0.5))
    _fig(reg, "e06.de.max_s045", OC6, "(<= 6.85 at s = 0.45;", "6.85", lambda ctx: de_max(ctx, 0.45))

    def de_cont(ctx, s):
        P = pool6(ctx)
        return over_laws(lambda law: brentq(lambda d: P.pass_law(law, P.nominal, P.n_pool(s, de=d)) - 0.90, 4.0,
                                            12.0, xtol=1e-12))
    _fig(reg, "e06.de.cont_s05", OC6, "7.75-7.85 and 6.97-7.07 at the continuous limit)", ("7.75", "7.85"),
         lambda ctx: de_cont(ctx, 0.5), kind="range")
    _fig(reg, "e06.de.cont_s045", OC6, "7.75-7.85 and 6.97-7.07 at the continuous limit)", ("6.97", "7.07"),
         lambda ctx: de_cont(ctx, 0.45), kind="range")
    model = ("At the common-V-error model for a 29-32-pair pool (design effect 3.6-3.9): P(pass | 0.05) >= 0.99 for s "
             ">= 0.30")
    _fig(reg, "e06.model.de", OC6, model, ("3.6", "3.9"),
         lambda ctx: tuple(pool6(ctx).de_model(m) for m in _nums(ctx, OC6, model)[:2]), kind="range")

    def model_pass(ctx):
        P = pool6(ctx)
        return min(P.pass_int(P.nominal, P.n_pool(s, de=P.de_model(P.pairs * s))) for s in S_MODEL)
    _fig(reg, "e06.model.pass", OC6, model, "0.99", model_pass, kind="bound", op=">=")
    r200 = "At R = 200: 0.857 at s = 0.5 (0.87 at the continuous limit; low resolution)"
    _fig(reg, "e06.r200", OC6, r200, "0.857",
         lambda ctx: pool6(ctx).pass_int(pool6(ctx).nominal, pool6(ctx).n_pool(0.5, R=int(_nums(ctx, OC6, r200)[0]))))
    for law in LAWS:
        _fig(reg, f"e06.r200.cont.{law}", OC6, r200, "0.87", lambda ctx, law=law: pool6(ctx).pass_law(
            law, pool6(ctx).nominal, pool6(ctx).n_pool(0.5, R=int(_nums(ctx, OC6, r200)[0]))))
    cap = "because the approved C2 cap of 68.2 CPU-h equals the upper end of the C2 estimate"
    _fig(reg, "e06.c2_cap", OC6, cap, "68.2",
         lambda ctx: ctx.numbers("sim.leadlag_compute", None, "it is 68.2 (68.22 as the sum of the C2 budget rows")[1],
         note="the C2 upper estimate as summed from the C2 budget rows (sim.leadlag_compute)")
    trig = "if the F1-write share is below 0.453"
    _fig(reg, "e06.trigger", OC6, trig, "0.453",
         lambda ctx: pool6(ctx).n0() * pool6(ctx).de / (pool6(ctx).R * pool6(ctx).pairs),
         note="the share at which n_eff = 16,000 s / 6.9 reaches n0 = 1,051")


def _entry6_continuous(reg):
    # 'and reaches 0.90 at s of about 0.44-0.45 (0.93-0.94 at s = 0.5, 0.90-0.91 at 0.45 and 0.87 at 0.40 under a
    # normal or beta law of the pooled rate)', anchored by its parts
    def share_090(ctx):
        P = pool6(ctx)
        return over_laws(lambda law: brentq(lambda s: P.pass_law(law, P.nominal, P.n_pool(s)) - 0.90, 0.30, 0.60,
                                            xtol=1e-12))
    _fig(reg, "e06.cont.share_090", OC6, "and reaches 0.90 at s of about 0.44-0.45", ("0.44", "0.45"), share_090,
         kind="about", resolution=about_resolution(("0.44", "0.45")))
    for fid, anchor, p in (("e06.cont.s05", "(0.93-0.94 at s = 0.5,", ("0.93", "0.94")),
                           ("e06.cont.s045", "0.90-0.91 at 0.45 and", ("0.90", "0.91"))):
        _fig(reg, fid, OC6, anchor, p, lambda ctx, a=anchor: over_laws(
            lambda law: pool6(ctx).pass_law(law, pool6(ctx).nominal, pool6(ctx).n_pool(_nums(ctx, OC6, a)[2]))),
            kind="range")
    for law in LAWS:
        _fig(reg, f"e06.cont.s040.{law}", OC6, "and 0.87 at 0.40 under a normal or beta law", "0.87",
             lambda ctx, law=law: pool6(ctx).pass_law(law, pool6(ctx).nominal, pool6(ctx).n_pool(
                 _nums(ctx, OC6, "and 0.87 at 0.40 under a normal or beta law")[1])))
    trig = ("and the trigger 0.453 is conservative (pass probability 0.905-0.910 at s = 0.453 under the two laws, 0.90 "
            "reached at a share 0.008-0.014 lower)")
    _fig(reg, "e06.trigger.cont", OC6, trig, ("0.905", "0.910"), lambda ctx: over_laws(
        lambda law: pool6(ctx).pass_law(law, pool6(ctx).nominal, pool6(ctx).n_pool(_nums(ctx, OC6, trig)[0]))),
        kind="range")

    def lower(ctx):
        t = _nums(ctx, OC6, trig)[0]
        lo, hi = share_090(ctx)
        return float(t) - hi, float(t) - lo
    _fig(reg, "e06.trigger.lower", OC6, trig, ("0.008", "0.014"), lower, kind="range")


def _entry6_veto_restore(reg):
    form, veto = H.entry_field(6, "form"), H.entry_field(6, "veto_cells")
    cells = ("(M_ident, M_aff, M_hill02 and M_hill08 with a pulse TF; fixed by design; expected effective count 290 at "
             "the planning design effect 6.9 and 1,205 at the model design effect; read)")
    _fig(reg, "e06.veto.n_eff_plan", veto, cells, "290",
         lambda ctx: pool6(ctx).n_cell(float(_nums(ctx, veto, cells)[1])))
    _fig(reg, "e06.veto.n_eff_model", veto, cells, "1,205",
         lambda ctx: pool6(ctx).n_cell(pool6(ctx).de_model(pool6(ctx).cell_pairs)))
    union = "the union bound confirms to within 3e-4 (each veto cell fires at nominal with at most about 3e-5, direct)"
    _fig(reg, "e06.form.union", form, union, "3e-4",
         lambda ctx: pool6(ctx).cells * pool6(ctx).veto_int(pool6(ctx).nominal, pool6(ctx).n_cell()), kind="bound",
         op="<=")
    _fig(reg, "e06.form.per_cell", form, union, "3e-5",
         lambda ctx: pool6(ctx).veto_int(pool6(ctx).nominal, pool6(ctx).n_cell()), kind="about",
         resolution=about_resolution("3e-5"))
    v = ("Veto (4 pulse-profile cells; n_eff 290 at 6.9, 1,205 at the model's 1.66): P(no veto | 0.05) = 0.9999; one "
         "cell at 0.10 / 0.15 caught with 0.31 / 0.98 (0.85 / 1.0 at the model)")
    _fig(reg, "e06.veto.no_veto", OC6, v, "0.9999",
         lambda ctx: (1 - pool6(ctx).veto_int(pool6(ctx).nominal, pool6(ctx).n_cell())) ** pool6(ctx).cells)
    for i, (p, model) in enumerate((("0.31", False), ("0.98", False), ("0.85", True), ("1.0", True))):
        def rec(ctx, i=i, model=model):
            P = pool6(ctx)
            rate = _nums(ctx, OC6, v)[7 + i % 2]          # [4, 290, 6.9, 1,205, 1.66, 0.05, 0.9999, 0.10, 0.15, ...]
            return P.veto_int(rate, P.n_cell(P.de_model(P.cell_pairs) if model else None))
        _fig(reg, f"e06.veto.power.{i}", OC6, v, p, rec)
    _fig(reg, "e06.veto.de_model", OC6, v, "1.66", lambda ctx: pool6(ctx).de_model(pool6(ctx).cell_pairs))
    overall = "Overall P('tested' | 'calls', 0.05) = 0.937 (s = 0.5), 0.905 (s = 0.45)"
    for i, (p, s_i) in enumerate((("0.937", 2), ("0.905", 4))):          # [0.05, 0.937, 0.5, 0.905, 0.45]
        def rec(ctx, s_i=s_i):
            P = pool6(ctx)
            s = _nums(ctx, OC6, overall)[s_i]
            return P.pass_int(P.nominal, P.n_pool(s)) * (1 - P.veto_int(P.nominal, P.n_cell())) ** P.cells
        _fig(reg, f"e06.overall.{i}", OC6, overall, p, rec, entry=6, role="nominal", case=f"tested at nominal {i}")
    rest = ("R restoring 0.90 at 6.9: 227 / 252 / 284 / 324 / 378 at s = 0.50 / 0.45 / 0.40 / 0.35 / 0.30 (integer "
            "proxy; 220-223 / 245-248 / 275-279 / 314-319 / 367-372 at the continuous limit)")
    for i, p in enumerate(("227", "252", "284", "324", "378")):
        def rec(ctx, i=i):
            P = pool6(ctx)
            s = Fraction(str(_nums(ctx, OC6, rest)[7 + i]))
            return math.ceil(Fraction(P.n0()) * Fraction(str(P.de)) / (P.pairs * s))
        _fig(reg, f"e06.restore.{i}", OC6, rest, p, rec)
    cont_printed = (("220", "223"), ("245", "248"), ("275", "279"), ("314", "319"), ("367", "372"))
    for i, p in enumerate(cont_printed):
        def rec(ctx, i=i):
            P = pool6(ctx)
            s = float(_nums(ctx, OC6, rest)[7 + i])
            return over_laws(lambda law: next(R for R in range(100, 2000)
                                              if P.pass_law(law, P.nominal, P.n_pool(s, R=R)) >= 0.90))
        _fig(reg, f"e06.restore.cont.{i}", OC6, rest, p, rec, kind="range")
    de_r = "R = 280 / 329 keep 0.90 at s = 0.5 up to a design effect of 8.5 / 10"
    for i, p in enumerate(("280", "329")):
        def rec(ctx, i=i):
            P = pool6(ctx)
            v = _nums(ctx, OC6, de_r)                     # [280, 329, 0.90, 0.5, 8.5, 10]
            d = Fraction(str(v[4 + i]))
            return math.ceil(Fraction(P.n0()) * d / (P.pairs * Fraction(str(v[3]))))
        _fig(reg, f"e06.restore.de.{i}", OC6, de_r, p, rec)
    one = ("Against 1.5 x nominal in one pulse-profile cell (pooled rate 0.0563 at s = 0.5, n_eff 1,159): P(pooled "
           "pass) = 0.71, P(that cell vetoes) = 0.019, P(tested | calls) = 0.70 (0.69 at the continuous limit; "
           "0.90-0.93 at the model design effects 3.6-3.92, 0.900 at the s = 0.5 pool's own 3.92)")

    def share(ctx):
        return float(_nums(ctx, OC6, one)[2])             # [1.5, 0.0563, 0.5, 1,159, 0.71, 0.019, 0.70, ...]

    def rate(ctx):
        P = pool6(ctx)
        return (Fraction(str(_nums(ctx, OC6, one)[0])) * Fraction(str(P.nominal))
                + (P.cells - 1) * Fraction(str(P.nominal))) / P.cells

    def cell_rate(ctx):
        return float(Fraction(str(_nums(ctx, OC6, one)[0])) * Fraction(str(pool6(ctx).nominal)))
    _fig(reg, "e06.one_cell.rate", OC6, one, "0.0563", rate)
    _fig(reg, "e06.one_cell.n_eff", OC6, one, "1,159", lambda ctx: pool6(ctx).n_pool(share(ctx)))
    _fig(reg, "e06.one_cell.pool", OC6, one, "0.71",
         lambda ctx: pool6(ctx).pass_int(rate(ctx), pool6(ctx).n_pool(share(ctx))))
    _fig(reg, "e06.one_cell.veto", OC6, one, "0.019",
         lambda ctx: pool6(ctx).veto_int(cell_rate(ctx), pool6(ctx).n_cell()))

    def tested(ctx, pool_pass, cell_veto, others):
        return pool_pass * (1 - cell_veto) * others ** (pool6(ctx).cells - 1)
    _fig(reg, "e06.one_cell.tested", OC6, one, "0.70", lambda ctx: tested(
        ctx, pool6(ctx).pass_int(rate(ctx), pool6(ctx).n_pool(share(ctx))),
        pool6(ctx).veto_int(cell_rate(ctx), pool6(ctx).n_cell()),
        1 - pool6(ctx).veto_int(pool6(ctx).nominal, pool6(ctx).n_cell())), entry=6, role="one_cell",
        case="one pulse-profile cell")
    for law in LAWS:
        _fig(reg, f"e06.one_cell.cont.{law}", OC6, one, "0.69", lambda ctx, law=law: tested(
            ctx, pool6(ctx).pass_law(law, rate(ctx), pool6(ctx).n_pool(share(ctx))),
            pool6(ctx).veto_law(law, cell_rate(ctx), pool6(ctx).n_cell()),
            1 - pool6(ctx).veto_law(law, pool6(ctx).nominal, pool6(ctx).n_cell())))

    def model(ctx, des):
        P = pool6(ctx)
        cell = P.veto_int(cell_rate(ctx), P.n_cell(P.de_model(P.cell_pairs)))
        return [P.pass_int(rate(ctx), P.n_pool(share(ctx), de=d)) * (1 - cell) for d in des]
    _fig(reg, "e06.one_cell.model_range", OC6, one, ("0.90", "0.93"),
         lambda ctx: (min(model(ctx, DE_MODEL_GRID)), max(model(ctx, DE_MODEL_GRID))), kind="range")
    # the model design effects of the 28.8- and 32-pair pools (s = 0.45 and 0.5)
    _fig(reg, "e06.one_cell.model_des", OC6, "0.90-0.93 at the model design effects 3.6-3.92,", ("3.6", "3.92"),
         lambda ctx: tuple(pool6(ctx).de_model(pool6(ctx).pairs * s) for s in (0.45, 0.5)), kind="range")
    own = "0.900 at the s = 0.5 pool's own 3.92)"
    _fig(reg, "e06.one_cell.own_de", OC6, own, "3.92",
         lambda ctx: pool6(ctx).de_model(pool6(ctx).pairs * float(_nums(ctx, OC6, own)[1])))
    # at the design effect the entry prints for the s = 0.5 pool (its model value at two decimals)
    _fig(reg, "e06.one_cell.model_own", OC6, one, "0.900", lambda ctx: model(ctx, [float(_nums(ctx, OC6, one)[-1])])[0])
