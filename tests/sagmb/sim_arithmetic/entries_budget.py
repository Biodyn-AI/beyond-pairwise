"""Budget sums of sim.budget and of the component compute keys (exact, in decimal arithmetic).

The sums are recomputed from the component figures as the key texts state them, the most precise statement of each
being used: C1 40.73 (sim.cond_compute), the C2 upper end 68.22 and the C3 upper end 94.82 (the margins of
sim.budget), C4 29.8 (sim.assoc_grid) with the upper end 1.2 x 29.8 (its 20% overhead); the C2 and C3 lower ends are
stated only at 0.1 CPU-h (32.4 and 63.0), and the memento cost only as 'about 3.1-7.8'.  The per-design budget rows of
the components are not key texts and are not re-summed here.  Every comparison is made at the precision of the
printed figure, rounded half up (sim.cut_order: 0.1 CPU-h for estimates, caps and totals), and the 'about' wall times
at the unit of the last nonzero digit of each printed value (:func:`about_resolution`).

Also: the caps (C1: 1.5 x 40.73 rounded down; C2: the upper estimate at 0.1 CPU-h; C3: the upper estimate rounded up;
C4: 1.5 x 29.8), the margins, the 3 ms S4b sensitivity (the block scales with the fit cost), the wall times (the
Tier 1 total without memento on two processes and on one, in hours and days), the PIT-fallback costs of the arm-A
cells of sim.motifs_tier1 (A1's cost per dataset in every arm-A cell, as the planning arithmetic computed them), and
the upper end of the C3 Tier 2 cost, which sim.motifs_tier2 states (no other key states the C2 Tier 2 range or the C3
lower end).
"""
from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

from sim_arithmetic import harness as H
BUDGET = "sim.budget"
COND = "sim.cond_compute"
LEADLAG = "sim.leadlag_compute"
MOTIFS = "sim.motifs_tier1"
TIER2 = "sim.motifs_tier2"
ASSOC = "sim.assoc_grid"

C1_TEXT = ("the cap is 61 CPU-h: 1.5 x the F1 estimate of 40.73 CPU-h for the C1 simulations (the sum of the design "
           "costs at the planning unit costs of sim.cond_generator, without memento) is 61.1, rounded down")
C2_TEXT = ("At the planning high unit costs it is 68.2 (68.22 as the sum of the C2 budget rows, 68.17 with the core "
           "and one-factor rows at their unrounded 4.08 and 6.57)")
C2_RANGE = "The F1 estimate of the C2 Tier 1 total is 32.4-68.2 CPU-h at the planning unit costs."
C3_MARGIN = "the C3 cap exceeds its upper estimate by 0.18 (95 - 94.82 = 0.18)"
C3_RANGE = "C3 63.0-94.8 (sim.motifs_tier1,"
C4_TEXT = "if the projection exceeds 44.7 CPU-h (1.5 times this key's F1 estimate of 29.8 CPU-h)"
OVERHEAD = ("the lower end uses each component's low unit costs and C4 without overhead, the upper end its high unit "
            "costs and C4 with its 20% overhead")
MEMENTO = "memento not included, about 3.1-7.8 at 2 s per replicate"
TOTAL = "Tier 1 total 165.9-239.5 without memento and 169.0-247.3 with it"
APPROVED = "240 CPU-h without memento and 248 with it"
S4B = "at an S4b fit cost of 3 ms instead of 0.5 ms the S4b block grows from 7.35 to 44.1 and C1 to 77.5"
WALL = ("about 83-120 h of wall time on 2 processes of an idle machine, and 166-240 h (6.9-10.0 days) on one "
        "background process")
PIT = ("(replicate cost x 2.0-3.7: arm A +11.8-16.1 CPU-h in A1 and +3.9-5.4 for its k member, +3.0-4.0 in A2, "
       "+4.9-6.7 in A3 and +3.9-5.4 in A4;")


def D(v) -> Decimal:
    return Decimal(str(v))


def nums(ctx, key: str, anchor: str) -> list[Decimal]:
    return ctx.numbers(key, None, anchor)


def at(v: Decimal, places: str = "0.1") -> Decimal:
    return v.quantize(Decimal(places), rounding=ROUND_HALF_UP)


def about_resolution(printed) -> tuple:
    """The resolution of an 'about' figure: the unit of the last nonzero digit of each printed value ('about 2,050'
    -> 10, 'about 0.42' -> 0.01, 'about 0.20' -> 0.1, 'about 3e-5' -> 1e-5)."""
    ps = printed if isinstance(printed, tuple) else (printed,)
    return tuple(Decimal(1).scaleb(H.printed_value(p).normalize().as_tuple().exponent) for p in ps)


class Components:
    """The component estimates (low, high) in CPU-h as the key texts state them."""

    def __init__(self, ctx):
        self.c1 = nums(ctx, COND, C1_TEXT)[2]                    # [61, 1.5, 40.73, 61.1]
        self.c2_low = nums(ctx, LEADLAG, C2_RANGE)[1]            # [1 ('Tier 1'), 32.4, 68.2]
        self.c2_high = nums(ctx, LEADLAG, C2_TEXT)[1]            # [68.2, 68.22, 68.17, 4.08, 6.57]
        self.c3_low = nums(ctx, BUDGET, C3_RANGE)[0]
        self.c3_high = nums(ctx, BUDGET, C3_MARGIN)[2]           # [0.18, 95, 94.82, 0.18]
        self.c4 = nums(ctx, ASSOC, C4_TEXT)[-1]                  # [44.7, 1.5, 29.8]
        self.overhead = 1 + nums(ctx, BUDGET, OVERHEAD)[0] / 100
        self.memento = nums(ctx, BUDGET, MEMENTO)[:2]

    def low(self) -> Decimal:
        return self.c1 + self.c2_low + self.c3_low + self.c4

    def high(self) -> Decimal:
        return self.c1 + self.c2_high + self.c3_high + self.c4 * self.overhead


def register(reg):
    _sim_budget(reg)
    _components(reg)


def _sim_budget(reg):
    B = BUDGET

    def fig(fid, anchor, printed, recompute, kind="exact", **kw):
        reg.figure(fid, key=B, anchor=anchor, printed=printed, kind=kind, recompute=recompute, **kw)
    fig("budget.c1", "planning estimate at the F1 design: C1 40.7 (sim.cond_compute:", "40.7",
        lambda ctx: Components(ctx).c1)
    fig("budget.c2", "C2 32.4-68.2 (sim.leadlag_compute,", ("32.4", "68.2"),
        lambda ctx: (Components(ctx).c2_low, Components(ctx).c2_high), kind="range")
    fig("budget.c3_high", C3_RANGE, "94.8", lambda ctx: Components(ctx).c3_high)
    fig("budget.c4", "C4 29.8-35.8 (sim.assoc_grid,", ("29.8", "35.8"),
        lambda ctx: (Components(ctx).c4, Components(ctx).c4 * Components(ctx).overhead), kind="range")
    fig("budget.total", TOTAL, ("165.9", "239.5"), lambda ctx: (Components(ctx).low(), Components(ctx).high()),
        kind="range")
    fig("budget.total_memento", TOTAL, ("169.0", "247.3"),
        lambda ctx: (Components(ctx).low() + Components(ctx).memento[0],
                     Components(ctx).high() + Components(ctx).memento[1]), kind="range")
    caps = ("component caps, the thresholds of the component timing rules, one value per component, which the "
            "component keys state or cite: C1 61 (sim.cond_compute: 1.5 x its F1 estimate without memento;")
    fig("budget.cap.c1", caps, "61", lambda ctx: math.floor(D("1.5") * Components(ctx).c1))
    fig("budget.cap.c2", "C2 68.2 (sim.leadlag_compute: the upper end of its F1 estimate at 0.1 CPU-h,", "68.2",
        lambda ctx: Components(ctx).c2_high)
    fig("budget.cap.c3", "C3 95 (sim.motifs_tier1: the value of decision row sim_motifs_budget, its upper estimate "
        "rounded up)", "95", lambda ctx: math.ceil(Components(ctx).c3_high))
    fig("budget.cap.c4", "C4 44.7 (sim.assoc_grid: 1.5 x its F1 estimate of 29.8)", "44.7",
        lambda ctx: D("1.5") * Components(ctx).c4)
    margin = "the approved total exceeds the upper estimate by 0.5 CPU-h at that precision (240 - 239.53 = 0.47)"

    def approved(ctx):
        return nums(ctx, B, APPROVED)[0]
    fig("budget.margin.total", margin, "0.5", lambda ctx: approved(ctx) - Components(ctx).high())
    fig("budget.margin.total_exact", margin, "0.47", lambda ctx: approved(ctx) - Components(ctx).high())
    fig("budget.margin.upper", margin, "239.53", lambda ctx: Components(ctx).high())
    fig("budget.margin.c2_sum", "the C2 cap equals its upper estimate at that precision (68.22 as summed from the C2 "
        "budget rows", "68.22", lambda ctx: Components(ctx).c2_high)
    fig("budget.margin.c2_unrounded", "68.17 with the core and one-factor rows at their unrounded unit costs", "68.17",
        _c2_unrounded)
    fig("budget.margin.c3", "(95 - 94.82 = 0.18)", "0.18",
        lambda ctx: nums(ctx, B, C3_MARGIN)[1] - Components(ctx).c3_high)

    def s4b(ctx):
        v = nums(ctx, B, S4B)                     # [3, 0.5, 7.35, 44.1, 77.5]
        return v[2] * v[0] / v[1]
    fig("budget.s4b.block", S4B, "44.1", s4b)
    fig("budget.s4b.c1", S4B, "77.5", lambda ctx: Components(ctx).c1 - nums(ctx, B, S4B)[2] + s4b(ctx))

    def procs(ctx):
        return nums(ctx, B, WALL)[2]              # [83, 120, 2, 166, 240, 6.9, 10.0]
    fig("budget.wall.two", WALL, ("83", "120"), lambda ctx: (Components(ctx).low() / procs(ctx),
                                                             Components(ctx).high() / procs(ctx)),
        kind="about", resolution=about_resolution(("83", "120")))
    fig("budget.wall.one", WALL, ("166", "240"), lambda ctx: (Components(ctx).low(), Components(ctx).high()),
        kind="about", resolution=about_resolution(("166", "240")))
    fig("budget.wall.days", WALL, ("6.9", "10.0"), lambda ctx: (Components(ctx).low() / 24,
                                                                Components(ctx).high() / 24), kind="range")
    # Tier 2: the C3 upper end is the upper estimate that sim.motifs_tier2 states
    fig("budget.tier2.c3_high", "C3 5.6-8.2)", "8.2",
        lambda ctx: nums(ctx, TIER2, "plus 8.2 CPU-h, the upper estimate of this key")[0])


def _c2_unrounded(ctx):
    """68.22 with the core and one-factor rows at 4.08 and 6.57 instead of their 0.1-CPU-h roundings."""
    v = nums(ctx, LEADLAG, C2_TEXT)              # [68.2, 68.22, 68.17, 4.08, 6.57]
    return v[1] - sum(at(u) - u for u in v[3:5])


def _components(reg):
    reg.figure("compute.c1.cap_raw", key=COND, anchor=C1_TEXT, printed="61.1", kind="exact",
               recompute=lambda ctx: D("1.5") * Components(ctx).c1)
    reg.figure("compute.c1.cap", key=COND, anchor=C1_TEXT, printed="61", kind="exact",
               recompute=lambda ctx: math.floor(D("1.5") * Components(ctx).c1))
    reg.figure("compute.c2.estimate_high", key=LEADLAG, anchor=C2_RANGE, printed="68.2", kind="exact",
               recompute=lambda ctx: Components(ctx).c2_high)
    reg.figure("compute.c2.high", key=LEADLAG, anchor=C2_TEXT, printed="68.2", kind="exact",
               recompute=lambda ctx: Components(ctx).c2_high)
    reg.figure("compute.c2.unrounded", key=LEADLAG, anchor=C2_TEXT, printed="68.17", kind="exact",
               recompute=_c2_unrounded)
    reg.figure("compute.c3.upper", key=MOTIFS, anchor="the upper estimate of this key (94.8 CPU-h,", printed="94.8",
               kind="exact", recompute=lambda ctx: Components(ctx).c3_high)
    reg.figure("compute.c3.margin", key=MOTIFS, anchor="it lies 0.18 CPU-h above the upper estimate of this key",
               printed="0.18", kind="exact", recompute=lambda ctx: ctx.numbers(
                   MOTIFS, None, "the C3 simulation budget is the value of the dated author decision row "
                                 "sim_motifs_budget (95 CPU-h)")[0] - Components(ctx).c3_high)
    reg.figure("compute.c4.cap", key=ASSOC, anchor=C4_TEXT, printed="44.7", kind="exact",
               recompute=lambda ctx: D("1.5") * Components(ctx).c4)

    def cell_r(ctx, anchor, i):
        return Fraction(str(ctx.numbers(MOTIFS, None, anchor)[i]))

    def a1(ctx):
        return cell_r(ctx, "A1: H_0^prog, k0 = 9, R = 120", -1)
    cells = (("a2", "+3.0-4.0 in A2", ("3.0", "4.0"), lambda ctx: cell_r(ctx, "k_ct < k0), R = 30", -1)),
             ("a3", "+4.9-6.7 in A3", ("4.9", "6.7"), lambda ctx: cell_r(ctx, "phi = 0, R = 50", -1)),
             ("a4", "+3.9-5.4 in A4", ("3.9", "5.4"), lambda ctx: cell_r(ctx, "phi = 1.0, R = 40 (240 datasets)", 1)),
             ("k_member", "+3.9-5.4 for its k member", ("3.9", "5.4"),
              lambda ctx: len(range(int(cell_r(ctx, "S2 with N4^W on A1 reps 0-39", -1)) + 1))))

    def base(ctx):
        v = ctx.numbers(MOTIFS, None, PIT)          # [2.0, 3.7, 11.8, 16.1, 3.9, 5.4, 3.0, 4.0, 4.9, 6.7, 3.9, 5.4]
        return Fraction(str(v[2])), Fraction(str(v[3]))
    for name, anchor, printed, datasets in cells:
        reg.figure(f"compute.c3.pit.{name}", key=MOTIFS, anchor=anchor, printed=printed, kind="range",
                   recompute=lambda ctx, n=datasets: tuple(b * n(ctx) / a1(ctx) for b in base(ctx)),
                   note="A1's fallback cost scaled by the cell's datasets")
