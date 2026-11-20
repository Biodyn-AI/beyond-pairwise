"""Register entry 9 of sim.switch_register (motifs.b_fold_rule -> app.motifs_b_fold_start), with the figures that
motifs.b_fold_rule, sim.replicate_policy, motifs.labels and sim.motifs_metrics state about it.

Exact figures (binomial order-statistic arithmetic at N0 = 200 = 120 + 30 + 50 arm-A null datasets): k = the smallest
integer with P(Bin(N0, 0.9) <= k - 1) >= 0.95 and its coverage; E[F(X_(k))] = k / (N0 + 1); a candidate B passes for
one statistic when at most N0 - k datasets exceed, so P(one statistic passes | share s) = P(Bin(N0, s) <= N0 - k), and
for the two statistics at most that (iid datasets), its square if they exceed independently and 1 - 2 (1 - it) by
Bonferroni; the largest share at which a statistic passes with 0.90; delta/4 with delta = log 1.10.  Under the
fixed 120:30:50 cell mix the counts are Poisson-binomial (mean 0.9 N0 below the 90th percentile, s N0 above delta/4 at
a share s); a statement for the fixed mix is the iid value bounded by Hoeffding's (1956) theorem 4, P(S <= c) >=
P(Bin(N0, m / N0) <= c) for c >= m and <= it for c <= m - 1 (m the mean of S), and its recomputation first checks that
condition at the count it reads (:func:`hoeffding`; a share or N0 restated so that it fails gives verdict 'error').

Monte Carlo figures ('MC budget not met' after the B_1 extension of motifs.b_fold_rule in an iid-residual model, D =
20 donors, B_0 = 10): the fold-replicate matrix Y (B x D) has iid normal entries, V_MC = (D - 1)/D x
[1 / (B (B - 1))] x the sum of squares of Y double-centred over replicates and folds (motifs.jackknife), in units in
which (delta/4)^2 = 1; the extension runs when V_MC(B_0) > 1, to B_1 = ceil(f B_0 V_MC(B_0)) (uncapped), and the flag
is set when V_MC(B_1) > 1.  The double-centred sum of squares of the first B rows is s^2 chi2 with (B - 1)(D - 1) df,
and that of the first B_1 rows adds an independent s^2 chi2 with (B_1 - B_0)(D - 1) df (nested residual spaces), so
the draws are these two chi-squares.  The scale s is set by the 'need', the B at which E[V_MC] = 1: s^2 = need D /
(D - 1)^2.  The needs are those that the extension sentence of motifs.b_fold_rule states ('the bound holds at each of
the needs 20, 30, 50 and 80 fold replicates and the range is taken over them, the need being the B at which E[V_MC] =
(delta/4)^2'), read from that sentence (:func:`needs`), 400,000 runs each: the bound with the factor f = 1.25 at the
need with the largest upper limit, the range without it (f = 1) from the smallest to the largest rate over the same
needs.  The entry's operating characteristic and the application clause of the key state the bound without needs;
they are read at the needs of that sentence.  On the fixed draws the largest rate without the factor, at the need 80,
is 0.4856 (95% interval 0.4840-0.4871), a boundary figure: the interval holds the rounding boundary 0.485, so the
upper end of the printed range, 0.48, agrees within Monte Carlo error only, and the estimate rounds to 0.49.

The application cost figures of motifs.b_fold_rule: the projection 'about 48-63 CPU-h at B_0 = 10, ...' with B_1 =
100 sums the component costs as its own sentence prints them ('about 29-38 CPU-h at B_0 = 10 without extension, plus
0.75-0.96 CPU-h per unit of B_0 above 10 and 0.21-0.28 CPU-h per unit of B_1 above B_0', the base taken at its
printed 29 and 38; the key states no finer cost per unit of B_1), compared as 'about' figures, at the unit of the last
nonzero digit of each printed value (:func:`about_resolution`, the convention of every 'about' figure of the entry
modules).  The no-extension costs ('at B_0 = 50 (59.2-76.5 CPU-h)'), B_1 = B_0, are computed from the planning unit
costs that their own clause states ('a base of 29.274-38.174 CPU-h at B_0 = 10 without extension and 0.7487-0.9587
CPU-h per unit of B_0 above 10, which the projection below prints rounded'; :func:`planning_costs`), as ranges at
their printed resolution, and the projection's base 'about 29-38' and unit cost '0.75-0.96' are compared with these
planning values as their roundings.
"""
from __future__ import annotations

import functools
import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
from scipy import stats
from scipy.optimize import brentq

from sagmb.sim import intervals as I
from sim_arithmetic import harness as H

ENTRY = 9
OC = H.entry_field(ENTRY)
LIMITS = H.entry_field(ENTRY, "limits")
CRITERION = H.entry_field(ENTRY, "criterion")
NAMED = H.entry_field(ENTRY, "named_cells")
RULE = "motifs.b_fold_rule"
LABELS = "motifs.labels"
METRICS = "sim.motifs_metrics"

EXTENSION_RUNS = 400_000                # runs per need and factor (the extended runs are >= 300,000)

K_RULE = "k = the smallest integer with P(Bin(N0, 0.9) <= k - 1) >= 0.95"
LOW_RES = ("P(a candidate B passes) is at most 0.796 for iid datasets at half the target share in each statistic, "
           "below 0.90")
TARGET = "at the target share it is at most 0.032 (6.5e-5 at 1.5 times it), below 0.10"
EXT_OC = ("('MC budget not met' at most 0.02 after an uncapped extension at D = 20 and B_0 = 10 in an iid-residual "
          "model")
NEEDS = "the bound holds at each of the needs 20, 30, 50 and 80 fold replicates and the range is taken over them"
EXT_RULE = ("(the factor 1.25 keeps P('MC budget not met' after an uncapped extension) <= 0.02 at D = 20 and B_0 = 10 "
            f"in an iid-residual model, against 0.36-0.48 without it; {NEEDS}, the need being the B at which "
            "E[V_MC] = (delta/4)^2)")
EXT_RULE2 = ("('MC budget not met' at most 0.02 after an uncapped extension at D = 20 and B_0 = 10 in an iid-residual "
             "model; higher when B_1 is capped by 100 or B_max)")
COST = "about 29-38 CPU-h at B_0 = 10 without extension"
COST_UNITS = "plus 0.75-0.96 CPU-h per unit of B_0 above 10 and 0.21-0.28 CPU-h per unit of B_1 above B_0"
PLANNING = ("(a base of 29.274-38.174 CPU-h at B_0 = 10 without extension and 0.7487-0.9587 CPU-h per unit of B_0 "
            "above 10, which the projection below prints rounded)")


# ----------------------------------------------------------------------------- order-statistic arithmetic
class Order:
    """N0, k and the pass probabilities of the entry (numbers read from its limits)."""

    def __init__(self, ctx):
        self.N0, k_stated = (int(v) for v in ctx.numbers(H.REGISTER, LIMITS, "(N0 = 200: k = 188)"))
        q, _, level = (float(v) for v in ctx.numbers(H.REGISTER, LIMITS, K_RULE))
        self.q, self.level = q, level
        self.k = next(k for k in range(1, self.N0 + 1) if stats.binom.cdf(k - 1, self.N0, q) >= level)
        self.exceed = self.N0 - self.k            # a statistic passes when at most this many datasets exceed

    def coverage(self) -> float:
        return float(stats.binom.cdf(self.k - 1, self.N0, self.q))

    def p_stat(self, share) -> float:
        return float(stats.binom.cdf(self.exceed, self.N0, float(share)))

    def share_at(self, p: float) -> float:
        """The share at which one statistic passes with probability p (P falls with the share)."""
        return float(brentq(lambda s: self.p_stat(s) - p, 1e-6, 0.5, xtol=1e-14))


def hoeffding(count: int, mean, side: str) -> None:
    """Raise ValueError unless Hoeffding's (1956) theorem 4 bounds P(S <= count), S Poisson-binomial with ``mean``,
    by its binomial value on ``side``: '>=' (the fixed mix at least the iid value) needs count >= mean, '<=' (at most
    it) count <= mean - 1."""
    m = I.as_fraction(mean)
    if not (count >= m if side == ">=" else count <= m - 1):
        raise ValueError(f"Hoeffding (1956) gives no '{side}' bound for P(S <= {count}) at mean {float(m):g}")


def mix_coverage(ctx) -> float:
    """The coverage for the fixed cell mix: at least the iid value, its count k - 1 >= 0.9 N0."""
    o = Order(ctx)
    hoeffding(o.k - 1, I.as_fraction(o.q) * o.N0, ">=")
    return o.coverage()


def mix_pass(ctx, share, side: str) -> float:
    """P(one statistic passes | share) for the fixed cell mix, bounded by its iid value on ``side``."""
    o = Order(ctx)
    hoeffding(o.exceed, I.as_fraction(share) * o.N0, side)
    return o.p_stat(share)


def target_share(ctx) -> Fraction:
    """The target share of the entry (sim.replicate_policy (D): its alternative; half of it is its nominal)."""
    return Fraction(str(ctx.numbers(H.REGISTER, OC, "is 0.10 (the target)")[0]))


def about_resolution(printed) -> tuple:
    """The resolution of an 'about' figure: the unit of the last nonzero digit of each printed value ('about 2,050'
    -> 10, 'about 0.42' -> 0.01, 'about 0.20' -> 0.1, 'about 3e-5' -> 1e-5)."""
    ps = printed if isinstance(printed, tuple) else (printed,)
    return tuple(Decimal(1).scaleb(H.printed_value(p).normalize().as_tuple().exponent) for p in ps)


# ----------------------------------------------------------------------------- the B_1 extension (Monte Carlo)
def extension_counts(rng: np.random.Generator, D: int, B0: int, factors: tuple, needs: tuple) -> dict:
    """{(factor, need): (extended runs, flagged runs)} of the uncapped extension in the iid-residual model."""
    out = {}
    for f in factors:
        for need in needs:
            s2 = need * D / (D - 1) ** 2
            ss0 = s2 * rng.chisquare((B0 - 1) * (D - 1), EXTENSION_RUNS)
            v0 = (D - 1) / D * ss0 / (B0 * (B0 - 1))
            ext = v0 > 1.0
            b1 = np.maximum(np.ceil(f * B0 * v0), B0).astype(np.int64)
            extra = s2 * rng.chisquare(np.maximum((b1 - B0) * (D - 1), 1))
            ss1 = ss0 + np.where(b1 > B0, extra, 0.0)
            v1 = (D - 1) / D * ss1 / (b1 * (b1 - 1))
            out[(f, need)] = (int(ext.sum()), int((ext & (v1 > 1.0)).sum()))
    return out


def needs(ctx) -> tuple:
    """The needs, in fold replicates, that the extension sentence of motifs.b_fold_rule states: 'the bound holds at
    each of the needs 20, 30, 50 and 80 fold replicates and the range is taken over them'."""
    return tuple(int(v) for v in ctx.numbers(RULE, None, NEEDS))


def _extension(ctx, key: str, field: str | None, anchor: str, i: int) -> tuple[dict, float]:
    """The extension figures at the D and B_0 that the passage states (its numbers i and i + 1), with the factor of
    the extension rule of motifs.b_fold_rule and at the needs of its extension sentence (:func:`needs`); one shared
    computation per (D, B_0)."""
    D, B0 = (int(v) for v in ctx.numbers(key, field, anchor)[i:i + 2])
    factor = float(ctx.numbers(RULE, None, "extend to B_1 = min(100, B_max, ceil(1.25 B_0 V_MC / (delta/4)^2))")[1])
    fn = functools.partial(extension_counts, D=D, B0=B0, factors=(factor, 1.0), needs=needs(ctx))
    counts = ctx.shared(f"e09.extension.d{D}.b{B0}", fn)
    return {(f, n): H.mc_rate(flag, ext) for (f, n), (ext, flag) in counts.items()}, factor


def extension_bound(ctx, key, field, anchor, i) -> H.MonteCarlo:
    """With the factor: the need with the largest upper limit."""
    res, factor = _extension(ctx, key, field, anchor, i)
    return max((r for (f, _), r in res.items() if f == factor), key=lambda r: r.upper)


def extension_without(ctx, key, field, anchor, i) -> tuple:
    """Without the factor (f = 1): the smallest and the largest rate over the needs."""
    res, _ = _extension(ctx, key, field, anchor, i)
    rs = [r for (f, _), r in res.items() if f == 1.0]
    return min(rs, key=lambda r: r.estimate), max(rs, key=lambda r: r.estimate)


# ----------------------------------------------------------------------------- application cost
def cost(ctx, b0: int, b1: int) -> tuple[Fraction, Fraction]:
    """(low, high) CPU-h of the projection at B_0 and B_1 >= B_0, from the component costs as its sentence prints
    them: the base at B_0 = 10, the units of B_0 above 10 and of B_1 above B_0."""
    lo, hi, base_b0 = (Fraction(str(v)) for v in ctx.numbers(RULE, None, COST))
    u0_lo, u0_hi, _, u1_lo, u1_hi = (Fraction(str(v)) for v in ctx.numbers(RULE, None, COST_UNITS))
    return (lo + (b0 - base_b0) * u0_lo + (b1 - b0) * u1_lo, hi + (b0 - base_b0) * u0_hi + (b1 - b0) * u1_hi)


def planning_costs(ctx) -> tuple:
    """((low, high) base, (low, high) cost per unit of B_0, the B_0 above which the unit cost counts) of the planning
    unit costs that motifs.b_fold_rule states: 'a base of 29.274-38.174 CPU-h at B_0 = 10 without extension and
    0.7487-0.9587 CPU-h per unit of B_0 above 10, which the projection below prints rounded'."""
    lo, hi, _, u_lo, u_hi, above = (Fraction(str(v)) for v in ctx.numbers(RULE, None, PLANNING))
    return (lo, hi), (u_lo, u_hi), above


def cost_without_extension(ctx, b0: int) -> tuple[Fraction, Fraction]:
    """(low, high) CPU-h at B_1 = B_0 (no extension) at the planning unit costs (:func:`planning_costs`)."""
    (lo, hi), (u_lo, u_hi), above = planning_costs(ctx)
    return lo + (b0 - above) * u_lo, hi + (b0 - above) * u_hi


# ----------------------------------------------------------------------------- registration
def register(reg):
    reg.flags(ENTRY, low_resolution={"half target share": LOW_RES})
    _design(reg)
    _coverage(reg)
    _protection_resolution(reg)
    _quotes(reg)
    _extension_figures(reg)
    _costs(reg)


def _design(reg):
    n0 = "A1 (R = 120), A2 (R = 30) and A3 (R = 50), N0 = 200"
    reg.figure("e09.named.n0", key=H.REGISTER, field=NAMED, anchor=n0, printed="200", kind="exact",
               recompute=lambda ctx: int(sum(ctx.numbers(H.REGISTER, NAMED, n0)[:3])))
    reg.figure("e09.limits.k", key=H.REGISTER, field=LIMITS, anchor="(N0 = 200: k = 188)", printed="188",
               kind="exact", recompute=lambda ctx: Order(ctx).k)

    def delta4(ctx):
        ratio = float(ctx.numbers(LABELS, None, "log 1.10 = 0.0953")[0])
        return math.log(ratio) / 4
    reg.figure("e09.labels.delta", key=LABELS, anchor="log 1.10 = 0.0953", printed="0.0953", kind="exact",
               recompute=lambda ctx: math.log(float(ctx.numbers(LABELS, None, "log 1.10 = 0.0953")[0])))
    reg.figure("e09.criterion.delta4", key=H.REGISTER, field=CRITERION, anchor="<= delta/4 = 0.0238",
               printed="0.0238", kind="exact", recompute=delta4)
    reg.figure("e09.rule.delta4", key=RULE, anchor="is <= delta/4 = 0.0238", printed="0.0238", kind="exact",
               recompute=delta4)
    reg.figure("e09.rule.n0", key=RULE,
               anchor="over the N0 = 200 arm-A null datasets (A1, R = 120; A2, R = 30; A3, R = 50; sim.motifs_tier1)",
               printed="200", kind="exact", recompute=lambda ctx: int(sum(ctx.numbers(
                   RULE, None, "over the N0 = 200 arm-A null datasets (A1, R = 120; A2, R = 30; A3, R = 50; "
                               "sim.motifs_tier1)")[1:4])))
    reg.figure("e09.rule.k", key=RULE, anchor="(N0 = 200: k = 188, coverage 0.968)", printed="188", kind="exact",
               recompute=lambda ctx: Order(ctx).k)
    reg.figure("e09.rule.k_coverage", key=RULE, anchor="(N0 = 200: k = 188, coverage 0.968)", printed="0.968",
               kind="exact", recompute=lambda ctx: Order(ctx).coverage())
    reg.figure("e09.rule.exceed", key=RULE, anchor="at most 12 of the 200 datasets have sqrt(v_s / B) > delta/4",
               printed="12", kind="exact", recompute=lambda ctx: Order(ctx).exceed)
    reg.figure("e09.oc.exceed", key=H.REGISTER, field=OC,
               anchor="(binomial at N0 = 200, B passing iff, for each statistic, at most 12 datasets exceed",
               printed="12", kind="exact", recompute=lambda ctx: Order(ctx).exceed)
    reg.figure("e09.oc.n0", key=H.REGISTER, field=OC, anchor="At N0 = 200 datasets (A1 R = 120, A2 R = 30, A3 R = 50)",
               printed="200", kind="exact", recompute=lambda ctx: int(sum(ctx.numbers(
                   H.REGISTER, OC, "At N0 = 200 datasets (A1 R = 120, A2 R = 30, A3 R = 50)")[1:4])))


def _coverage(reg):
    reg.figure("e09.coverage.iid", key=H.REGISTER, field=OC, printed="0.968", kind="exact",
               anchor="the bound covers the 90th percentile with probability 0.968 for iid datasets",
               recompute=lambda ctx: Order(ctx).coverage())
    mix = ("and at least 0.968 for the fixed 120:30:50 cell mix (Poisson-binomial count with mean 180, Hoeffding "
           "1956)")
    reg.figure("e09.coverage.mix", key=H.REGISTER, field=OC, anchor=mix, printed="0.968", kind="bound", op=">=",
               recompute=mix_coverage, note="bounded by the iid value (Hoeffding 1956)")
    reg.figure("e09.coverage.mix_mean", key=H.REGISTER, field=OC, anchor=mix, printed="180", kind="exact",
               recompute=lambda ctx: Fraction(str(Order(ctx).q)) * Order(ctx).N0)
    reg.figure("e09.order.expectation", key=H.REGISTER, field=OC, anchor="E[F(X_(188))] = 0.935", printed="0.935",
               kind="exact", recompute=lambda ctx: Fraction(Order(ctx).k, Order(ctx).N0 + 1))
    reg.figure("e09.rule.coverage", key=RULE, anchor="coverage of the 90th percentile 0.968 per statistic",
               printed="0.968", kind="exact", recompute=lambda ctx: Order(ctx).coverage())


def _protection_resolution(reg):
    prot = "P(B_0 <= B) <= 0.032, <= 0.0019 at a share of 0.125 and <= 6.5e-5 at 0.15 (1.5 x the target)"
    for i, (p, share) in enumerate((("0.032", None), ("0.0019", 2), ("6.5e-5", 4))):
        def rec(ctx, share=share):
            # '(... upper bounds for the fixed cell mix, Hoeffding 1956)'
            s = target_share(ctx) if share is None else ctx.numbers(H.REGISTER, OC, prot)[share]
            return mix_pass(ctx, s, "<=")
        reg.figure(f"e09.protection.{i}", key=H.REGISTER, field=OC, anchor=prot, printed=p, kind="bound", op="<=",
                   recompute=rec)
    reg.figure("e09.protection.one_half_target", key=H.REGISTER, field=OC, anchor=prot, printed="0.15", kind="exact",
               recompute=lambda ctx: Fraction(str(ctx.numbers(H.REGISTER, OC, prot)[-1])) * target_share(ctx))

    def half(ctx):
        return target_share(ctx) / 2
    reg.figure("e09.resolution.half_share", key=H.REGISTER, field=OC,
               anchor="resolution: at a share of 0.05 in each statistic", printed="0.05", kind="exact", recompute=half)
    reg.figure("e09.resolution.each", key=H.REGISTER, field=OC,
               anchor="each statistic passes with 0.796 for iid datasets", printed="0.796", kind="exact",
               recompute=lambda ctx: Order(ctx).p_stat(half(ctx)))
    reg.figure("e09.resolution.each_mix", key=H.REGISTER, field=OC,
               anchor="and at least 0.796 for the fixed cell mix (Hoeffding 1956), so", printed="0.796", kind="bound",
               op=">=", recompute=lambda ctx: mix_pass(ctx, half(ctx), ">="))
    both = ("so P(B passes) is at most 0.796 for iid datasets (0.796 when the two statistics exceed on the same "
            "datasets, 0.634 if they exceed independently)")
    reg.figure("e09.resolution.both_at_most", key=H.REGISTER, field=OC,
               anchor="so P(B passes) is at most 0.796 for iid", printed="0.796", kind="bound", op="<=",
               recompute=lambda ctx: Order(ctx).p_stat(half(ctx)))
    reg.figure("e09.resolution.both_same", key=H.REGISTER, field=OC,
               anchor="(0.796 when the two statistics exceed on the same datasets", printed="0.796", kind="exact",
               recompute=lambda ctx: Order(ctx).p_stat(half(ctx)))
    reg.figure("e09.resolution.both_independent", key=H.REGISTER, field=OC, anchor=both, printed="0.634",
               kind="exact", recompute=lambda ctx: Order(ctx).p_stat(half(ctx)) ** 2)
    reg.figure("e09.resolution.bonferroni", key=H.REGISTER, field=OC,
               anchor="and at least 0.593 for iid datasets and the fixed mix (Bonferroni)", printed="0.593",
               kind="bound", op=">=", recompute=lambda ctx: 1 - 2 * (1 - mix_pass(ctx, half(ctx), ">=")))
    per = "per statistic 0.46 at 0.065, 0.42 at two thirds of the target share and 0.18 at 0.08 for iid datasets"
    for i, (p, f) in enumerate((("0.46", lambda ctx: ctx.numbers(H.REGISTER, OC, per)[1]),
                                ("0.42", lambda ctx: target_share(ctx) * 2 / 3),
                                ("0.18", lambda ctx: ctx.numbers(H.REGISTER, OC, per)[4]))):
        # '(upper bounds for the fixed mix, Hoeffding 1956)'
        reg.figure(f"e09.resolution.per_statistic.{i}", key=H.REGISTER, field=OC, anchor=per, printed=p,
                   kind="exact", recompute=lambda ctx, f=f: mix_pass(ctx, f(ctx), "<="))
    # the flag statements of sim.replicate_policy (D) in the entry
    reg.figure("e09.flag.half_target", key=H.REGISTER, field=OC, anchor=LOW_RES, printed="0.796", kind="bound",
               op="<=", recompute=lambda ctx: Order(ctx).p_stat(half(ctx)), entry=ENTRY, role="nominal",
               case="half target share")
    reg.figure("e09.flag.two_thirds", key=H.REGISTER, field=OC, anchor="at most 0.42 at two thirds of it",
               printed="0.42", kind="bound", op="<=",
               recompute=lambda ctx: Order(ctx).p_stat(target_share(ctx) * 2 / 3))
    reach = "and reaches 0.90 only if each statistic's share is at most 0.0436 (0.895 at 0.044)"
    reg.figure("e09.flag.share_090", key=H.REGISTER, field=OC, anchor=reach, printed="0.0436", kind="bound", op="<=",
               recompute=lambda ctx: Order(ctx).share_at(float(ctx.numbers(H.REGISTER, OC, reach)[0])))
    reg.figure("e09.flag.share_090.exact", key=H.REGISTER, field=OC, anchor=reach, printed="0.0436", kind="exact",
               recompute=lambda ctx: Order(ctx).share_at(float(ctx.numbers(H.REGISTER, OC, reach)[0])))
    reg.figure("e09.flag.at_0044", key=H.REGISTER, field=OC, anchor=reach, printed="0.895", kind="exact",
               recompute=lambda ctx: Order(ctx).p_stat(ctx.numbers(H.REGISTER, OC, reach)[-1]))
    reg.figure("e09.flag.target", key=H.REGISTER, field=OC, anchor=TARGET, printed="0.032", kind="bound", op="<=",
               recompute=lambda ctx: Order(ctx).p_stat(target_share(ctx)), entry=ENTRY, role="one_cell",
               case="target share")
    reg.figure("e09.flag.one_half_target", key=H.REGISTER, field=OC, anchor=TARGET, printed="6.5e-5", kind="bound",
               op="<=", recompute=lambda ctx: Order(ctx).p_stat(
                   Fraction(str(ctx.numbers(H.REGISTER, OC, TARGET)[2])) * target_share(ctx)))


def _quotes(reg):
    """The same figures as motifs.b_fold_rule, sim.replicate_policy and sim.motifs_metrics state them."""
    def half(ctx):
        return target_share(ctx) / 2
    rp = ("(at most 0.032 at its target share of 0.10; 6.5e-5 at 1.5 times it)")
    rule_prot = "P(B_0 <= B) <= 0.032, and <= 6.5e-5 at a share of 0.15 (1.5 x the target)"
    for fid, key, anchor, p, f in (
            ("e09.rule.protection.target", RULE, rule_prot, "0.032", lambda ctx: Order(ctx).p_stat(target_share(ctx))),
            ("e09.rule.protection.one_half", RULE, rule_prot, "6.5e-5",
             lambda ctx: Order(ctx).p_stat(ctx.numbers(RULE, None, rule_prot)[2])),
            ("e09.policy.target", H.POLICY, rp, "0.032",
             lambda ctx: Order(ctx).p_stat(ctx.numbers(H.POLICY, None, rp)[1])),
            ("e09.policy.one_half", H.POLICY, rp, "6.5e-5",
             lambda ctx: Order(ctx).p_stat(Fraction(str(ctx.numbers(H.POLICY, None, rp)[3]))
                                           * Fraction(str(ctx.numbers(H.POLICY, None, rp)[1]))))):
        reg.figure(fid, key=key, anchor=anchor, printed=p, kind="bound", op="<=", recompute=f)
    reg.figure("e09.rule.each", key=RULE, anchor="each statistic passes with 0.796 for iid datasets and",
               printed="0.796", kind="exact", recompute=lambda ctx: Order(ctx).p_stat(half(ctx)))
    reg.figure("e09.rule.each_mix", key=RULE, anchor="and at least 0.796 for the fixed cell mix (Hoeffding 1956), so P",
               printed="0.796", kind="bound", op=">=", recompute=lambda ctx: mix_pass(ctx, half(ctx), ">="))
    rule_both = ("so P(B passes) is at most 0.796 for iid datasets (0.796 when the two statistics exceed on the same "
                 "datasets, 0.634 if they exceed independently) and at least 0.593 for iid datasets and the fixed mix "
                 "(Bonferroni)")
    reg.figure("e09.rule.both_at_most", key=RULE, anchor="so P(B passes) is at most 0.796 for iid datasets (",
               printed="0.796", kind="bound", op="<=", recompute=lambda ctx: Order(ctx).p_stat(half(ctx)))
    reg.figure("e09.rule.both_same", key=RULE, anchor="(0.796 when the two statistics exceed on the same datasets",
               printed="0.796", kind="exact", recompute=lambda ctx: Order(ctx).p_stat(half(ctx)))
    reg.figure("e09.rule.both_independent", key=RULE, anchor=rule_both, printed="0.634", kind="exact",
               recompute=lambda ctx: Order(ctx).p_stat(half(ctx)) ** 2)
    reg.figure("e09.rule.bonferroni", key=RULE, anchor=rule_both, printed="0.593", kind="bound", op=">=",
               recompute=lambda ctx: 1 - 2 * (1 - mix_pass(ctx, half(ctx), ">=")))
    per = "per statistic 0.46 at 0.065, 0.42 at two thirds of the target share and 0.18 at 0.08 for iid datasets"
    for i, (p, f) in enumerate((("0.46", lambda ctx: ctx.numbers(RULE, None, per)[1]),
                                ("0.42", lambda ctx: target_share(ctx) * 2 / 3),
                                ("0.18", lambda ctx: ctx.numbers(RULE, None, per)[4]))):
        reg.figure(f"e09.rule.per_statistic.{i}", key=RULE, anchor=per, printed=p, kind="exact",
                   recompute=lambda ctx, f=f: mix_pass(ctx, f(ctx), "<="))
    rule_lr = ("P(a candidate B passes) is at most 0.796 for iid datasets at half the target share in each statistic, "
               "below 0.90, and reaches 0.90 only if each statistic's share is at most 0.0436 (0.895 at 0.044); at the "
               "target share it is at most 0.032")
    for fid, p, kind, op, f in (
            ("e09.rule.flag.half", "0.796", "bound", "<=", lambda ctx: Order(ctx).p_stat(half(ctx))),
            ("e09.rule.flag.share_090", "0.0436", "bound", "<=", lambda ctx: Order(ctx).share_at(0.90)),
            ("e09.rule.flag.at_0044", "0.895", "exact", None,
             lambda ctx: Order(ctx).p_stat(ctx.numbers(RULE, None, rule_lr)[5])),
            ("e09.rule.flag.target", "0.032", "bound", "<=", lambda ctx: Order(ctx).p_stat(target_share(ctx)))):
        reg.figure(fid, key=RULE, anchor=rule_lr, printed=p, kind=kind, op=op, recompute=f)
    pol = ("(P(a candidate B passes) is at most 0.796 for iid datasets when each of its two statistics has a share of "
           "0.05, half its target share of 0.10, and at most 0.42 at two thirds of it; at least 0.90 only if each "
           "statistic's share is at most about 0.0436)")
    reg.figure("e09.policy.half", key=H.POLICY, anchor=pol, printed="0.796", kind="bound", op="<=",
               recompute=lambda ctx: Order(ctx).p_stat(ctx.numbers(H.POLICY, None, pol)[1]))
    reg.figure("e09.policy.half_share", key=H.POLICY, anchor=pol, printed="0.05", kind="exact",
               recompute=lambda ctx: Fraction(str(ctx.numbers(H.POLICY, None, pol)[2])) / 2)
    reg.figure("e09.policy.two_thirds", key=H.POLICY, anchor=pol, printed="0.42", kind="bound", op="<=",
               recompute=lambda ctx: Order(ctx).p_stat(Fraction(str(ctx.numbers(H.POLICY, None, pol)[2])) * 2 / 3))
    reg.figure("e09.policy.share_090", key=H.POLICY, anchor=pol, printed="0.0436", kind="about",
               resolution=about_resolution("0.0436"),
               recompute=lambda ctx: Order(ctx).share_at(float(ctx.numbers(H.POLICY, None, pol)[4])))
    reg.figure("e09.metrics.half", key=METRICS, anchor="(0.796 at 200 datasets)", printed="0.796", kind="exact",
               recompute=lambda ctx: Order(ctx).p_stat(half(ctx)))


def _extension_figures(reg):
    reg.figure("e09.extension.oc", key=H.REGISTER, field=OC, anchor=EXT_OC, printed="0.02", kind="bound", op="<=",
               recompute=lambda ctx: extension_bound(ctx, H.REGISTER, OC, EXT_OC, 1))
    reg.figure("e09.rule.extension", key=RULE, anchor=EXT_RULE, printed="0.02", kind="bound", op="<=",
               recompute=lambda ctx: extension_bound(ctx, RULE, None, EXT_RULE, 2))
    reg.figure("e09.rule.extension.without", key=RULE, anchor=EXT_RULE, printed=("0.36", "0.48"), kind="range",
               recompute=lambda ctx: extension_without(ctx, RULE, None, EXT_RULE, 2))
    reg.figure("e09.rule.extension.application", key=RULE, anchor=EXT_RULE2, printed="0.02", kind="bound", op="<=",
               recompute=lambda ctx: extension_bound(ctx, RULE, None, EXT_RULE2, 1))


def _costs(reg):
    with_b1 = "97-124 at B_0 = 100, each with B_1 = 100"

    def b1(ctx):
        return int(ctx.numbers(RULE, None, with_b1)[-1])
    for fid, anchor, printed in (
            ("e09.cost.b0_10", "(about 48-63 CPU-h at B_0 = 10", ("48", "63")),
            ("e09.cost.b0_20", "53-70 at B_0 = 20", ("53", "70")),
            ("e09.cost.b0_50", "70-90 at B_0 = 50", ("70", "90")),
            ("e09.cost.b0_100", with_b1, ("97", "124"))):
        reg.figure(fid, key=RULE, anchor=anchor, printed=printed, kind="about", resolution=about_resolution(printed),
                   recompute=lambda ctx, a=anchor: cost(ctx, int(ctx.numbers(RULE, None, a)[2]), b1(ctx)),
                   note="the stated component costs summed at B_0 with B_1 = 100")
    # 'when the projected cost at B_1 = B_0 (no extension) exceeds A_C3, which the planning unit costs (a base of
    # 29.274-38.174 CPU-h at B_0 = 10 without extension and 0.7487-0.9587 CPU-h per unit of B_0 above 10, which the
    # projection below prints rounded) give at B_0 = 50 (59.2-76.5 CPU-h) and B_0 = 100 (96.7-124.5 CPU-h)'
    for fid, anchor, printed in (("e09.cost.no_ext.b0_50", "at B_0 = 50 (59.2-76.5 CPU-h)", ("59.2", "76.5")),
                                 ("e09.cost.no_ext.b0_100", "B_0 = 100 (96.7-124.5 CPU-h)", ("96.7", "124.5"))):
        reg.figure(fid, key=RULE, anchor=anchor, printed=printed, kind="range",
                   recompute=lambda ctx, a=anchor: cost_without_extension(ctx, int(ctx.numbers(RULE, None, a)[0])),
                   note="the planning base and B_0 unit cost that the clause states, without extension (B_1 = B_0)")
    # 'which the projection below prints rounded': the projection's base and its cost per unit of B_0
    reg.figure("e09.cost.base", key=RULE, anchor=COST, printed=("29", "38"), kind="about",
               resolution=about_resolution(("29", "38")), recompute=lambda ctx: planning_costs(ctx)[0],
               note="the planning base, which the projection prints rounded")
    reg.figure("e09.cost.unit_b0", key=RULE, anchor=COST_UNITS, printed=("0.75", "0.96"), kind="range",
               recompute=lambda ctx: planning_costs(ctx)[1],
               note="the planning cost per unit of B_0, which the projection prints rounded")
