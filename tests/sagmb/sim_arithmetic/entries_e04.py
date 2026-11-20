"""Register entry 4 of sim.switch_register (leadlag.lambda_rule -> app.leadlag_lambda) (exact).

The entry's model: on one dataset the two windows' M10 decisions are Bernoulli(p1) at L' and Bernoulli(p0) at 0.10
with decision correlation phi, P(11) = p1 p0 + phi sqrt(p1 q1 p0 q0); over the R datasets of a cell the discordant
counts (n10, n01) are trinomial; the paired percentile limits are approximated by d -+ z sqrt(((n10 + n01)/R -
d^2)/R), d = (n10 - n01)/R (the plug-in dataset-bootstrap SD; z = z_0.975 for the 2.5% and 97.5% percentiles).

* Condition (a) on the binding alternative cell (R = 200): its 2.5% limit of the power gain > 0.
* Condition (b) and the veto on a null cell (R = 1,085): the 97.5% limit of the rate increase < 0.025, and no
  Clopper-Pearson 95% lower limit > 0.075 at L'; computed in the joint law of the two windows' decisions with the
  veto in it (the count at L' is n11 + n10, with n11 | (n10, n01) binomial over the concordant datasets), by direct
  summation of the trinomial pmf over the (n10, n01) lattice.  'P((b) in all three' is that figure cubed (the null
  cells are different datasets); P(switch) = P(a) x it (the alternative and null cells are different datasets), and
  with one null cell at 0.075 the switch bound is that cell's figure times the other two cells' (P(a) <= 1).
* Protection at equal power and size ('about 0.025-0.027 per candidate and at most about 0.05 for both'): P(a) at
  equal powers over the base powers and phi 0, 0.3, 0.5 and 0.7; the two ends of the printed range are its smallest
  and its largest value, each compared at the range's unit (one 'about' governs both ends), and the bound for both
  candidates is twice the largest (their union).
* phi ranges ('phi 0-0.7') are taken on the grid 0, 0.05, ..., 0.7 of the planning arithmetic; base powers
  '0.3-0.8' at 0.3, 0.5 and 0.8 (the planning arithmetic's), a decision correlation infeasible for a cell's marginals
  dropping that cell (phi 0.7 at base power 0.8 for g = 0.10).
* Statistic and decision correlations: two two-sided level-0.05 z tests whose statistics are bivariate normal with
  correlation r, the means chosen to give the cells' powers (0 in a null cell); the bivariate normal probabilities are
  one-dimensional integrals (deterministic quadrature).  The phi threshold of the low-resolution flag is the smallest
  phi at which the smallest P(switch | g = 0.10) over the base powers reaches 0.50 (bisection), and the statistic
  correlation that gives it in a null cell.
"""
from __future__ import annotations

import math
from decimal import Decimal
from functools import lru_cache

import numpy as np
from scipy import integrate, stats
from scipy.optimize import brentq
from scipy.special import gammaln

from sagmb.sim import intervals as I
from sim_arithmetic import harness as H

ENTRY = 4
OC = H.entry_field(ENTRY)
NAMED = H.entry_field(ENTRY, "named_cells")
CRITERION = H.entry_field(ENTRY, "criterion")

Z = float(stats.norm.ppf(0.975))
NULL_CELLS = 3                   # H0_null, H0_late and H0_select
BASE_POWERS = (0.3, 0.5, 0.8)
PHI_GRID = tuple(round(0.05 * i, 2) for i in range(15))       # 0, 0.05, ..., 0.70
GAINS = (0.05, 0.10)

CELLS = ("the null cells H0_null, H0_late and H0_select at R = 1,085 and the alternative cells H1_0.02, H1_0.05 and "
         "H1_0.10 at R = 200")
B_RULE = "(b) in each null cell the 97.5% paired percentile of the rate increase over 0.10 is < 0.025"
VETO = "veto: a Clopper-Pearson 95% lower limit > 0.075 at L' in any null cell keeps 0.10"
LOW_RES = "Low resolution in its switching direction (sim.replicate_policy (D): P(switch | g = 0.10) < 0.50)"


# ----------------------------------------------------------------------------- the paired trinomial law
def _lattice(R: int, p10: float, p01: float):
    hi = int(min(R, math.ceil(R * max(p10, p01) + 25 * math.sqrt(R * max(p10, p01) + 1) + 60)))
    a = np.arange(hi + 1)
    n10, n01 = np.meshgrid(a, a, indexing="ij")
    rest = R - n10 - n01
    ok = rest >= 0
    n10, n01, rest = n10[ok], n01[ok], rest[ok]
    lp = (gammaln(R + 1) - gammaln(n10 + 1) - gammaln(n01 + 1) - gammaln(rest + 1)
          + n10 * math.log(p10) + n01 * math.log(p01) + rest * math.log(1.0 - p10 - p01))
    return n10, n01, rest, np.exp(lp)


def joint(p1: float, p0: float, phi: float):
    """(P11, P10, P01, P00), or None when phi is infeasible for the marginals."""
    p11 = p1 * p0 + phi * math.sqrt(p1 * (1 - p1) * p0 * (1 - p0))
    p10, p01 = p1 - p11, p0 - p11
    p00 = 1 - p11 - p10 - p01
    return None if min(p11, p10, p01, p00) < -1e-12 else (p11, max(p10, 1e-300), max(p01, 1e-300), p00)


@lru_cache(maxsize=None)
def cond_a(R: int, p1: float, p0: float, phi: float) -> float:
    """P(2.5% paired limit of the gain > 0) for one alternative cell; NaN when phi is infeasible."""
    j = joint(p1, p0, phi)
    if j is None:
        return float("nan")
    n10, n01, _, w = _lattice(R, j[1], j[2])
    d = (n10 - n01) / R
    return float((w * (d - Z * np.sqrt(np.maximum((n10 + n01) / R - d ** 2, 0.0) / R) > 0)).sum())


@lru_cache(maxsize=None)
def cond_b(R: int, p1: float, p0: float, phi: float, margin: float, veto_bound: float) -> float:
    """P((b) and no veto) for one null cell, the veto in the joint law."""
    p11, p10, p01, p00 = joint(p1, p0, phi)
    n10, n01, rest, w = _lattice(R, p10, p01)
    d = (n10 - n01) / R
    ok = d + Z * np.sqrt(np.maximum((n10 + n01) / R - d ** 2, 0.0) / R) < margin
    kv = I.min_vetoing_count(R, veto_bound)
    no_veto = stats.binom.cdf(kv - n10 - 1, rest, p11 / (p11 + p00))
    return float((w * ok * no_veto).sum())


class Law:
    """The entry's R, margin, veto bound and nominal size, read from its texts."""

    def __init__(self, ctx):
        self.R0, self.R1 = (int(v) for v in ctx.numbers(H.REGISTER, NAMED, CELLS))
        self.margin = float(ctx.numbers(H.REGISTER, CRITERION, B_RULE)[-1])
        self.veto_bound = float(ctx.numbers(H.REGISTER, CRITERION, VETO)[1])
        self.nominal = float(ctx.texts["shared.alpha"])

    def cell(self, phi: float, size_lp: float | None = None, R0: int | None = None) -> float:
        p = self.nominal
        return cond_b(self.R0 if R0 is None else R0, p if size_lp is None else size_lp, p, phi, self.margin,
                      self.veto_bound)

    def all_three(self, phi: float, R0: int | None = None) -> float:
        return self.cell(phi, R0=R0) ** NULL_CELLS

    def switch(self, g: float, phi: float, R0: int | None = None, phi_alt=None) -> list[float]:
        """P(switch) per base power: P(a) x P((b) and no veto in all three); infeasible base powers dropped."""
        pb3 = self.all_three(phi, R0)
        out = []
        for p0 in BASE_POWERS:
            pa_phi = phi if phi_alt is None else phi_alt(p0)
            pa = cond_a(self.R1, round(p0 + g, 10), p0, pa_phi)
            if not math.isnan(pa):
                out.append(pa * pb3)
        return out

    def one_cell(self, phi: float, size: float) -> float:
        return self.cell(phi, size)

    def switch_bound(self, phi: float, size: float) -> float:
        return self.one_cell(phi, size) * self.cell(phi) ** (NULL_CELLS - 1)

    def phi_threshold(self, R0: int | None = None, g: float = 0.10, target: float = 0.50) -> float:
        return _phi_threshold(self.R0 if R0 is None else R0, self.R1, self.margin, self.veto_bound, self.nominal, g,
                              target)


@lru_cache(maxsize=None)
def _phi_threshold(R0, R1, margin, veto_bound, nominal, g, target) -> float:
    """The smallest phi at which min over the base powers of P(switch | g) reaches ``target`` (bisection on
    [0, 0.66], where every base power is feasible)."""
    def min_switch(phi):
        pb3 = cond_b(R0, nominal, nominal, phi, margin, veto_bound) ** NULL_CELLS
        return min(cond_a(R1, round(p0 + g, 10), p0, phi) * pb3 for p0 in BASE_POWERS)
    lo, hi = 0.0, 0.66
    for _ in range(40):
        mid = (lo + hi) / 2
        if min_switch(mid) >= target:
            hi = mid
        else:
            lo = mid
    return hi


# ----------------------------------------------------------------------------- statistic -> decision correlation
def bvn_cdf(h: float, k: float, r: float) -> float:
    """P(X <= h, Y <= k) of a standard bivariate normal with correlation r (one-dimensional quadrature)."""
    s = math.sqrt(1 - r * r)
    return float(integrate.quad(lambda x: stats.norm.pdf(x) * stats.norm.cdf((k - r * x) / s), -np.inf, h,
                                epsabs=1e-13, epsrel=1e-12, limit=200)[0])


def _mean_for_power(p: float) -> float:
    if p <= 0.05 + 1e-12:
        return 0.0
    return float(brentq(lambda m: stats.norm.sf(Z - m) + stats.norm.cdf(-Z - m) - p, 0.0, 12.0, xtol=1e-14))


@lru_cache(maxsize=None)
def decision_phi(r: float, p1: float, p0: float) -> float:
    """The decision correlation of two two-sided level-0.05 z tests of powers p1 and p0 whose statistics have
    correlation r."""
    m1, m0 = _mean_for_power(p1), _mean_for_power(p0)

    def F(a, b):
        return bvn_cdf(a - m1, b - m0, r)
    acc = F(Z, Z) - F(-Z, Z) - F(Z, -Z) + F(-Z, -Z)
    a1 = stats.norm.cdf(Z - m1) - stats.norm.cdf(-Z - m1)
    a0 = stats.norm.cdf(Z - m0) - stats.norm.cdf(-Z - m0)
    p11 = 1 - a1 - a0 + acc
    return float((p11 - p1 * p0) / math.sqrt(p1 * (1 - p1) * p0 * (1 - p0)))


def r_for_null_phi(phi: float) -> float:
    return float(brentq(lambda r: decision_phi(r, 0.05, 0.05) - phi, 0.0, 0.9999, xtol=1e-10))


def about_resolution(printed) -> tuple:
    """The resolution of an 'about' figure: the unit of the last nonzero digit of each printed value ('about 2,050'
    -> 10, 'about 0.42' -> 0.01, 'about 0.20' -> 0.1, 'about 3e-5' -> 1e-5)."""
    ps = printed if isinstance(printed, tuple) else (printed,)
    return tuple(Decimal(1).scaleb(H.printed_value(p).normalize().as_tuple().exponent) for p in ps)


# ----------------------------------------------------------------------------- registration
def _fig(reg, fid, anchor, printed, recompute, kind="exact", field=OC, **kw):
    reg.figure(fid, key=H.REGISTER, field=field, anchor=anchor, printed=printed, kind=kind, recompute=recompute, **kw)


def register(reg):
    reg.flags(ENTRY, low_resolution={"g = 0.10 at phi 0": LOW_RES})
    _protection(reg)
    _detection(reg)
    _correlations(reg)


def _protection(reg):
    equal = ("P(switch | equal power and size at every candidate) about 0.025-0.027 per candidate and at most about "
             "0.05 for both, before (b)")
    ends = ("0.025", "0.027")                # one 'about' governs the range: both ends at its finest unit
    unit = min(about_resolution(ends))

    def equal_power(ctx):
        law = Law(ctx)
        return [cond_a(law.R1, p, p, phi) for p in BASE_POWERS for phi in (0.0, 0.3, 0.5, 0.7)]
    _fig(reg, "e04.equal_power.min", equal, ends[0], lambda ctx: min(equal_power(ctx)), kind="about",
         resolution=unit, note="the smallest P(a) at equal powers over the base powers and phi 0, 0.3, 0.5, 0.7")
    _fig(reg, "e04.equal_power.max", equal, ends[1], lambda ctx: max(equal_power(ctx)), kind="about",
         resolution=unit, note="the largest P(a) at equal powers over the base powers and phi 0, 0.3, 0.5, 0.7")
    _fig(reg, "e04.equal_power.both", equal, "0.05", lambda ctx: 2 * max(equal_power(ctx)), kind="bound", op="<=",
         note="the union of the two candidates")
    one = "P(switch | size 0.075 at L' in one null cell, 0.05 at 0.10) <= 0.034 at decision correlations phi 0-0.7"

    def alt(ctx):
        return float(ctx.numbers(H.REGISTER, OC, one)[0])
    _fig(reg, "e04.one_cell.bound", one, "0.034",
         lambda ctx: max(Law(ctx).switch_bound(phi, alt(ctx)) for phi in PHI_GRID), kind="bound", op="<=",
         entry=ENTRY, role="one_cell", case="one null cell at 0.075")
    _fig(reg, "e04.one_cell.bound_08", one + " and 0.041 at 0.8", "0.041",
         lambda ctx: Law(ctx).switch_bound(0.8, alt(ctx)), kind="bound", op="<=")
    cell = "(that cell passes (b) and the veto with 0.026-0.035 at phi 0-0.7 and 0.041 at 0.8,"
    _fig(reg, "e04.one_cell.cell", cell, ("0.026", "0.035"),
         lambda ctx: (min(Law(ctx).one_cell(phi, alt(ctx)) for phi in PHI_GRID),
                      max(Law(ctx).one_cell(phi, alt(ctx)) for phi in PHI_GRID)), kind="range")
    _fig(reg, "e04.one_cell.cell_08", cell, "0.041", lambda ctx: Law(ctx).one_cell(0.8, alt(ctx)))
    others = "0.763^2 at phi 0 to 0.997^2 at 0.7"
    _fig(reg, "e04.others.phi0", others, "0.763", lambda ctx: Law(ctx).cell(0.0))
    _fig(reg, "e04.others.phi07", others, "0.997", lambda ctx: Law(ctx).cell(0.7))

    def veto_nominal(ctx):
        law = Law(ctx)
        kv = I.min_vetoing_count(law.R0, law.veto_bound)
        return float(stats.binom.sf(kv - 1, law.R0, law.nominal))
    _fig(reg, "e04.veto.nominal", "P(veto | calibrated M10) = 6.2e-9 per null cell", "6.2e-9", veto_nominal)
    cal = "The M10 null cells at R = 1,085 give P(calibrated | size 0.05) = 0.909"
    _fig(reg, "e04.calibrated", cal, "0.909",
         lambda ctx: I.bradley_probabilities(int(ctx.numbers(H.REGISTER, OC, cal)[0]), float(ctx.numbers(
             H.REGISTER, OC, cal)[1]), tuple(float(v) for v in ctx.numbers(
                 "shared.bradley_rule", None, "calibrated if the Monte Carlo 95% CI lies in [0.025, 0.075]")[-2:]))[
             "calibrated"])


def _detection(reg):
    three = ("P((b) in all three | equal sizes 0.05) = 0.44 / 0.71 / 0.89 / 0.99 at phi 0 / 0.3 / 0.5 / 0.7 (R = 500: "
             "0.09 / 0.20 / 0.40 / 0.73, and 0.92 at 0.8)")
    for i, p in enumerate(("0.44", "0.71", "0.89", "0.99")):
        _fig(reg, f"e04.three.r1085.{i}", three, p,
             lambda ctx, i=i: Law(ctx).all_three(float(ctx.numbers(H.REGISTER, OC, three)[5 + i])))
    for i, p in enumerate(("0.09", "0.20", "0.40", "0.73", "0.92")):
        def rec(ctx, i=i):
            v = ctx.numbers(H.REGISTER, OC, three)
            phi = float(v[5 + i]) if i < 4 else float(v[-1])
            return Law(ctx).all_three(phi, R0=int(v[9]))
        _fig(reg, f"e04.three.r500.{i}", three, p, rec)
    # 'P(switch) for g = 0.05 / 0.10 at base power 0.3-0.8: ... at phi 0, ... at 0.5, ... at 0.7 (R = 500: ...)': the
    # R = 500 ranges follow the same phi order; the g = 0.10 figures at the design R carry the gain role
    ranges = (("0.08-0.12 / 0.23-0.36 at phi 0", 0.0, None, (("0.08", "0.12"), ("0.23", "0.36"))),
              ("0.27-0.42 / 0.73-0.88 at 0.5", 0.5, None, (("0.27", "0.42"), ("0.73", "0.88"))),
              ("0.45-0.69 / 0.96-0.97 at 0.7", 0.7, None, (("0.45", "0.69"), ("0.96", "0.97"))),
              ("(R = 500: 0.016-0.024 / 0.048-0.074", 0.0, 500, (("0.016", "0.024"), ("0.048", "0.074"))),
              ("0.12-0.19 / 0.33-0.39", 0.5, 500, (("0.12", "0.19"), ("0.33", "0.39"))),
              ("0.33-0.51 / 0.71-0.72)", 0.7, 500, (("0.33", "0.51"), ("0.71", "0.72"))))
    for anchor, phi, R0, printed in ranges:
        for g, pr in zip(GAINS, printed):
            kw = dict(entry=ENTRY, role="gain", case=f"g = 0.10 at phi {phi:g}") if (g == 0.10 and R0 is None) else {}
            _fig(reg, f"e04.switch.r{R0 or 1085}.phi{phi:g}.g{g:g}", anchor, pr,
                 lambda ctx, g=g, phi=phi, R0=R0: (min(Law(ctx).switch(g, phi, R0)), max(Law(ctx).switch(g, phi, R0))),
                 kind="range", **kw)


def _correlations(reg):
    stat = "phi = 0.3, 0.5, 0.7 and 0.8 in the null cells at a statistic correlation of 0.70, 0.86, 0.95 and 0.98"
    for i, p in enumerate(("0.3", "0.5", "0.7", "0.8")):
        _fig(reg, f"e04.phi_of_r.{i}", stat, p,
             lambda ctx, i=i: decision_phi(float(ctx.numbers(H.REGISTER, OC, stat)[4 + i]), 0.05, 0.05))
    alt = "(0.41-0.48 against 0.30 at 0.70, which gives P(switch | g = 0.10) = 0.57-0.68)"

    def alt_phis(ctx):
        r = float(ctx.numbers(H.REGISTER, OC, alt)[3])
        g = float(ctx.numbers(H.REGISTER, OC, alt)[4])
        return [decision_phi(r, round(p0 + g, 10), p0) for p0 in BASE_POWERS]
    _fig(reg, "e04.alt_phi", alt, ("0.41", "0.48"), lambda ctx: (min(alt_phis(ctx)), max(alt_phis(ctx))), kind="range")
    _fig(reg, "e04.null_phi_070", alt, "0.30",
         lambda ctx: decision_phi(float(ctx.numbers(H.REGISTER, OC, alt)[3]), 0.05, 0.05))

    def own_phi_switch(ctx):
        v = ctx.numbers(H.REGISTER, OC, alt)
        r, g = float(v[3]), float(v[4])
        law = Law(ctx)
        vals = law.switch(g, decision_phi(r, 0.05, 0.05), phi_alt=lambda p0: decision_phi(r, round(p0 + g, 10), p0))
        return min(vals), max(vals)
    _fig(reg, "e04.own_phi_switch", alt, ("0.57", "0.68"), own_phi_switch, kind="range")
    thr = ("Low resolution in its switching direction (sim.replicate_policy (D): P(switch | g = 0.10) < 0.50) unless "
           "phi >= about 0.32 (about 0.60 at R = 500; statistic correlations of about 0.72 and 0.92)")

    def r500(ctx):
        return int(ctx.numbers(H.REGISTER, OC, thr)[4])
    for fid, p, f in (("e04.threshold.r1085", "0.32", lambda ctx: Law(ctx).phi_threshold()),
                      ("e04.threshold.r500", "0.60", lambda ctx: Law(ctx).phi_threshold(r500(ctx))),
                      ("e04.threshold.r1085.stat", "0.72", lambda ctx: r_for_null_phi(Law(ctx).phi_threshold())),
                      ("e04.threshold.r500.stat", "0.92",
                       lambda ctx: r_for_null_phi(Law(ctx).phi_threshold(r500(ctx))))):
        _fig(reg, fid, thr, p, f, kind="about", resolution=about_resolution(p))
