"""Register entry 8 of sim.switch_register (motifs.s2_core_rule -> app.motifs_s2_core), the defect test of
sim.switch_rules (iii), with the figures that motifs.s2_core_rule and sim.switch_rules state about it (exact).

Over the 40 datasets of A1 replicates r < 40, 'ratio_only' when the Clopper-Pearson lower limit of x/40 exceeds 0.05,
that is at x >= x_min (the smallest count with a lower limit > 0.05); P('ratio_only' | decisive rate p) =
P(Bin(40, p) >= x_min).  An upper-limit test licensing 'label' cannot pass at 40 datasets: the upper limit of 0 of 40
already exceeds 0.075.  The figure at twice the nominal rate is the entry's low-resolution case (sim.replicate_policy
(D): a defect test below 0.50 in its switching direction).
"""
from __future__ import annotations

from scipy import stats

from sagmb.sim import intervals as I
from sim_arithmetic import harness as H

ENTRY = 8
OC = H.entry_field(ENTRY)
CRITERION = H.entry_field(ENTRY, "criterion")
LIMITS = H.entry_field(ENTRY, "limits")
RULE = "motifs.s2_core_rule"
SWITCH_RULES = "sim.switch_rules"
METRICS = "sim.motifs_metrics"

TEST = "'ratio_only' iff the CP lower limit of x/40 > 0.05 (x >= 6)"
DETECTION = "detection 0.206, 0.567, 0.839 and 0.957 at 0.10, 0.15, 0.20 and 0.25"
LOW_RES = ("Low-resolution in its switching direction (sim.replicate_policy (D)): 0.206 at twice the nominal rate, "
           "below 0.50")
SR = ("(P('ratio_only' | decisive rate 0.05) = 0.014, 0.206 at 0.10 and 0.957 at 0.25 over its 40 datasets")


def test_size(ctx) -> tuple[int, float]:
    """(n, bound) of the defect test: x/40 against a lower limit > 0.05 (the entry's criterion)."""
    n, bound = ctx.numbers(H.REGISTER, CRITERION, TEST)[:2]
    return int(n), float(bound)


def x_min(ctx) -> int:
    return I.min_vetoing_count(*test_size(ctx))


def p_ratio_only(ctx, rate) -> float:
    n, _ = test_size(ctx)
    return float(stats.binom.sf(x_min(ctx) - 1, n, float(rate)))


def upper_at_zero(ctx) -> float:
    return I.clopper_pearson(0, test_size(ctx)[0])[1]


def register(reg):
    reg.flags(ENTRY, low_resolution={"twice nominal": LOW_RES})
    named = H.entry_field(ENTRY, "named_cells")
    # replicates r = 0, ..., 39
    reg.figure("e08.named.datasets", key=H.REGISTER, field=named, anchor="(40 datasets)", printed="40", kind="exact",
               recompute=lambda ctx: len(range(int(ctx.numbers(H.REGISTER, named, "replicates r < 40 (")[0]))))
    reg.figure("e08.criterion.x", key=H.REGISTER, field=CRITERION, anchor=TEST, printed="6", kind="exact",
               recompute=x_min)
    reg.figure("e08.criterion.upper0", key=H.REGISTER, field=CRITERION,
               anchor="(0 of 40 has an upper limit of 0.088)", printed="0.088", kind="exact", recompute=upper_at_zero)
    limits = "x >= 6 gives a lower limit of 0.0571 (x = 5: 0.0419)"
    reg.figure("e08.limits.x", key=H.REGISTER, field=LIMITS, anchor=limits, printed="6", kind="exact",
               recompute=x_min)
    reg.figure("e08.limits.lower_x", key=H.REGISTER, field=LIMITS, anchor=limits, printed="0.0571", kind="exact",
               recompute=lambda ctx: I.clopper_pearson(x_min(ctx), test_size(ctx)[0])[0])
    reg.figure("e08.limits.lower_x_minus_1", key=H.REGISTER, field=LIMITS, anchor=limits, printed="0.0419",
               kind="exact", recompute=lambda ctx: I.clopper_pearson(x_min(ctx) - 1, test_size(ctx)[0])[0])
    kept = "P('label' kept | decisive rate 0.05, nominal) = 0.986 (P('ratio_only') = 0.014)"
    reg.figure("e08.label_kept", key=H.REGISTER, field=OC, anchor=kept, printed="0.986", kind="exact",
               recompute=lambda ctx: 1 - p_ratio_only(ctx, ctx.numbers(H.REGISTER, OC, kept)[0]))
    reg.figure("e08.ratio_only.nominal", key=H.REGISTER, field=OC, anchor=kept, printed="0.014", kind="exact",
               recompute=lambda ctx: p_ratio_only(ctx, ctx.numbers(H.REGISTER, OC, kept)[0]))
    one_half = "P('ratio_only' | 0.075, 1.5 x nominal) = 0.076"
    reg.figure("e08.ratio_only.one_half", key=H.REGISTER, field=OC, anchor=one_half, printed="0.076", kind="exact",
               recompute=lambda ctx: p_ratio_only(ctx, ctx.numbers(H.REGISTER, OC, one_half)[0]))
    for i, p in enumerate(("0.206", "0.567", "0.839", "0.957")):
        kw = dict(entry=ENTRY, role="defect", case="twice nominal") if i == 0 else {}
        reg.figure(f"e08.detection.{i}", key=H.REGISTER, field=OC, anchor=DETECTION, printed=p, kind="exact",
                   recompute=lambda ctx, i=i: p_ratio_only(ctx, ctx.numbers(H.REGISTER, OC, DETECTION)[4 + i]), **kw)

    def twice(ctx):
        nominal = ctx.numbers(H.REGISTER, OC, kept)[0]
        return p_ratio_only(ctx, 2 * nominal)
    reg.figure("e08.low_res.twice", key=H.REGISTER, field=OC, anchor=LOW_RES, printed="0.206", kind="exact",
               recompute=twice)
    # sim.switch_rules (iii), the defect test's figures
    for i, (p, rate_i) in enumerate((("0.014", 0), ("0.206", 3), ("0.957", 5))):
        reg.figure(f"e08.switch_rules.{i}", key=SWITCH_RULES, anchor=SR, printed=p, kind="exact",
                   recompute=lambda ctx, j=rate_i: p_ratio_only(ctx, ctx.numbers(SWITCH_RULES, None, SR)[j]))
    reg.figure("e08.switch_rules.upper0", key=SWITCH_RULES, anchor="0 of 40 has an upper limit of 0.088)",
               printed="0.088", kind="exact", recompute=upper_at_zero)
    # motifs.s2_core_rule
    reg.figure("e08.rule.x", key=RULE, printed="6", kind="exact",
               anchor="unless the Clopper-Pearson two-sided 95% lower limit of x_S2/40 exceeds 0.05 (x_S2 >= 6)",
               recompute=x_min)
    reg.figure("e08.rule.upper0", key=RULE, anchor="(0 of 40 has an upper limit of 0.088)", printed="0.088",
               kind="exact", recompute=upper_at_zero)
    rule_lr = ("(sim.replicate_policy (D): P('ratio_only' | decisive rate 0.10, twice the nominal 0.05) = 0.206, "
               "below 0.50)")
    reg.figure("e08.rule.twice", key=RULE, anchor=rule_lr, printed="0.206", kind="exact",
               recompute=lambda ctx: p_ratio_only(ctx, ctx.numbers(RULE, None, rule_lr)[0]))
    reg.figure("e08.rule.twice_rate", key=RULE, anchor=rule_lr, printed="0.10", kind="exact",
               recompute=lambda ctx: 2 * ctx.numbers(RULE, None, rule_lr)[1])
    reg.figure("e08.metrics.twice", key=METRICS, anchor="(0.206 at 40 datasets)", printed="0.206", kind="exact",
               recompute=lambda ctx: p_ratio_only(ctx, 2 * ctx.numbers(H.REGISTER, OC, kept)[0]))
