"""Register entry 2 of sim.switch_register (cond.l_scale_switch -> app.cond_l_inferential), with the cell counts of
cond.l_scale_switch, sim.cond_s0 and sim.cond_s1 that it quotes (exact).

Binomial arithmetic under shared.mc_interval over independent cells: a named cell of n L-testable replicates passes
with P(Bin(n, p) <= x_max(n)), x_max the largest count with an upper limit <= 0.075 (n = the half-up rounding of R x
fraction); a veto cell of n vetoes with P(Bin(n, p) >= x_min(n)), x_min the smallest count with a lower limit > 0.075.
The n of every veto binomial is the L-testable count that the entry names for the cell's J, read from the passage of
the figure: the planning counts 179 / 430 / 489 at J = 8 / 12 / 16 of the veto-fraction passage ('about 179 / 430 /
489 L-testable replicates of 500') for P(no veto | 0.05 in all 42), the veto probabilities at 0.10 and 0.15, the
overall probability and the J = 5 comparison; of the one-cell sentence ('at 179, 430 and 489 L-testable replicates')
for its three figures and the licensing probability that it concludes; of the veto-count check ('the planning counts
179 / 430 / 489') for the figure 'at the planning counts'.  The J = 5 cells, whose count the entry does not name,
take the integer part of 500 x the planning fraction that it names (0.005), as the planning arithmetic reads an
expected count.  Whether the counts follow from the stated unit L-eligibility is checked by figures of their own: the
veto-cell fractions, the expected counts and the planning counts as the integer parts of 500 x fraction, and in the
entry's veto cells the smallest expected count ('all 42 are >= 50') and the number of veto cells whose expected count
is at least that 50.  The expected counts are 'about' figures of a list that one 'about' governs ('about 179 / 430 /
489', and 'about 179, 430 and 489 of 500' of the veto cells), compared at the unit, the resolution the list is
printed at (:func:`list_resolution`: its 430 is a count to the unit like 179 and 489); the unit L-eligibilities of
the veto-count check, each printed after an 'about' of its own, at the unit of their last nonzero digit
(:func:`about_resolution`).

The planning L-testability of the entry ('Inference (planning, application-faithful L reading, unit L-eligibility
0.5325 = 0.75 x 0.71, ...)') is ported from the planning arithmetic: a unit is L-eligible with probability q,
independently over donors; a state is L-eligible when at least 5 of its J donors are; the contrast is testable when
state 1 and at least one other state are (df >= 4 taken as given).  q is the stated unit L-eligibility 0.5325: in every
state of the baseline, factor (iii) and S0 named cells and in state 1 of factor (i), read from the inference passage,
and in every state of the veto cells of either detection pair, read from the passage of the figure: from the
veto-count check for the figures of the operating characteristic ('this computation and the planning counts 179 /
430 / 489 use the pooled planning unit L-eligibility 0.5325 for both detection pairs, the 18 low-pair veto cells
included, because no design quantity gives a pair-specific value'), and from the entry's veto cells for the expected
counts that they state ('computed at the F1 write at the pooled planning unit L-eligibility 0.5325 for both detection
pairs'), also where the two passages state the same value.  The inference passage states it as the product of the
planning shares of L-eligible units of the TF and of the target (0.75 x 0.71), which an exact figure of its own
checks; the two veto passages restate it ('the pooled planning unit L-eligibility 0.5325'), and each restatement is
an exact figure against that product.  The states that factors (i) and (ii) change take the values that the
inference passage states ('in the S1 cells of factors (i) and (ii) states 2-4 take 0.50 x 0.71, and state 1 of the
factor (ii) cells takes 0.80'), read from it: 0.50 x 0.71 in states 2-4 of both factors and 0.80 in state 1 of factor
(ii); the states that it names must be those of the model, state 1 and the other states of its 4 (ValueError
otherwise, so that a change of the passage is seen).  J is that of sim.cond_s1 in its cells and that of the
named-cell passage in the S0 cells.

The one-cell figures: a named cell at 0.075 with the other 23 at 0.05 (all 24 at the fraction the sentence names);
the licensing probability with one veto cell at 0.075 = P(24 named cells pass | 0.05) x P(no veto in the other 41) x
P(that cell does not veto), the named cells at their planning fractions and the veto cells at the counts of the
one-cell sentence, at each of the three counts.  The F1-write boundary 2,003 is the smallest count from which P(24
named cells pass | 0.05) >= 0.90 at every count up to 3,000; the sawtooth below it runs from the first count at which
the probability reaches 0.90 to the last count at which it is below 0.90.
"""
from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
from scipy import stats
from scipy.optimize import brentq

from sagmb.sim import intervals as I
from sim_arithmetic import harness as H

ENTRY = 2
OC = H.entry_field(ENTRY)
NAMED = H.entry_field(ENTRY, "named_cells")
VETO = H.entry_field(ENTRY, "veto_cells")
CRITERION = H.entry_field(ENTRY, "criterion")
RULE = "cond.l_scale_switch"
S0 = "sim.cond_s0"
S1 = "sim.cond_s1"

N_STATES = 4                     # the states of a cell: state 1 and the states 2-4 of the inference passage
FACTORS_I_III = 3                # the S1 factors (i), (ii) and (iii)
FACTORS_I_IV = 4                 # with factor (iv), whose cells are no named cells

# anchors of the numbers read from the texts
R_ANCHOR = "24 cells on scale L at R = 3,000"
PASS = "true only if every named cell has upper limit <= 0.075 with decided fraction >= 0.5"
DONORS = "a state is L-eligible in a replicate when >= 5 of its donors have an L-eligible unit"
NAMED_PASS = ("P(24 named cells pass | size 0.05) = 0.998 / 0.993 / 0.978 / 0.932 / 0.847 / 0.591 at L-testable "
              "fraction 1 / 0.9 / 0.8 / 0.7 / 0.6 / 0.5")
UNIT_Q = ("unit L-eligibility 0.5325 = 0.75 x 0.71, the planning shares of L-eligible units of the TF and of the "
          "target; in the S1 cells of factors (i) and (ii) states 2-4 take 0.50 x 0.71, and state 1 of the factor (ii) "
          "cells takes 0.80): named-cell fractions 0.958-0.979 give 0.997")
UNIT_Q_PRODUCT = "unit L-eligibility 0.5325 = 0.75 x 0.71"
VETO_Q = "the planning counts 179 / 430 / 489 use the pooled planning unit L-eligibility 0.5325"
CELLS_Q = "computed at the F1 write at the pooled planning unit L-eligibility 0.5325 for both detection pairs"
CELLS_MIN = "all 42 are >= 50"
VETO_R = "among its first 500 replicates is computed from the design"
VETO_SET = ("the 42 other S0 cells of sim.cond_s0 with J in {8, 12, 16}, tau in {0, 0.05, 0.10} and rho0 in {0, 0.3} "
            "(J in {8, 12} at nbar in {200, 800} with the median pair and at nbar = 200 with the low pair; J = 16 at "
            "nbar = 200 with the low pair)")
S1_SET = ("the 12 cells of sim.cond_s1 (the 9 cells of factors (i)-(iii) and the 3 baseline cells, rho0 in {0, 0.3, "
          "0.6})")
S0_SET = ("the 12 strict-null cells of sim.cond_s0 with J = 16 at the median pair (tau in {0, 0.05, 0.10} x rho0 in "
          "{0, 0.3} x nbar in {200, 800})")
S1_J = "S1 latent null with marginal differences: J = 16"
VETO_FR = ("veto-cell fractions 0.36 / 0.86 / 0.98 at J = 8 / 12 / 16 (about 179 / 430 / 489 L-testable replicates of "
           "500)")
VETO_COUNTS = ("179", "430", "489")      # the 'about' counts at J = 8 / 12 / 16, as printed (one list)
POWER = "P(veto | 0.10 in one cell) = 0.18 / 0.46 / 0.52 (0.87 / 0.999 / 1.000 at 0.15)"
LOW_Q = "at a unit L-eligibility of 0.35 / 0.30 the named cells pass a calibrated L with 0.934 / 0.591"
VETO075 = ("one veto cell at 0.075 is vetoed with only 0.015, 0.023 and 0.025 at 179, 430 and 489 L-testable "
           "replicates")
BOUNDARY = ("P(24 named cells pass | size 0.05) >= 0.90 at every L-testable count from 2,003 of 3,000 (fraction 0.668) "
            "and 0.932 at 0.70")
SAWTOOTH = "between 1,945 and 2,002 it moves around 0.90 (0.902 at 0.655)"
Q50 = ("a J = 8 veto cell falls below 50 at a unit L-eligibility of about 0.42, a J = 12 cell at about 0.27 and a J = "
       "16 cell at about 0.20")
WITHOUT_LOW_J8 = "(at the planning counts without the 6 low-pair J = 8 cells, P(no veto | 0.05) = 0.999)"


# ----------------------------------------------------------------------------- binomial arithmetic
def p_pass(n, p: float, limit: float):
    n = np.asarray(n)
    xm = I.max_passing_count(n, limit)
    out = np.where(xm >= 0, stats.binom.cdf(xm, n, p), 0.0)
    return float(out) if out.ndim == 0 else out


def p_veto(n: int, p: float, limit: float) -> float:
    n = int(n)
    if n <= 0:
        return 0.0
    xv = I.min_vetoing_count(n, limit)
    return float(stats.binom.sf(xv - 1, n, p)) if xv <= n else 0.0


def half_up_int(x) -> int:
    return math.floor(Fraction(x) + Fraction(1, 2))


def about_resolution(printed) -> tuple:
    """The resolution of an 'about' figure: the unit of the last nonzero digit of each printed value ('about 2,050'
    -> 10, 'about 0.42' -> 0.01, 'about 0.20' -> 0.1, 'about 3e-5' -> 1e-5)."""
    ps = printed if isinstance(printed, tuple) else (printed,)
    return tuple(Decimal(1).scaleb(H.printed_value(p).normalize().as_tuple().exponent) for p in ps)


def list_resolution(printed: tuple) -> Decimal:
    """The resolution of the values of a list that one 'about' governs ('about 179 / 430 / 489' -> 1): the finest
    unit of the last nonzero digits of its values, the resolution the list is printed at, so that a value of the
    list whose last digit is 0 (430) is read at that resolution, not at the unit of its own last nonzero digit."""
    return min(about_resolution(tuple(printed)))


# ----------------------------------------------------------------------------- planning L-testability
def state_l(J: int, q: float, donors: int) -> float:
    """P(a state is L-eligible) = P(at least ``donors`` of its J donors have an L-eligible unit)."""
    return float(stats.binom.sf(donors - 1, J, q))


def l_fraction(qs, J: int, donors: int) -> float:
    """P(the L contrast is testable): state 1 and at least one other state L-eligible."""
    return state_l(J, qs[0], donors) * (1 - float(np.prod([1 - state_l(J, q, donors) for q in qs[1:]])))


def unit_l_eligibility(ctx) -> Fraction:
    """The planning unit L-eligibility as the inference passage states it: the product of the planning shares of
    L-eligible units of the TF and of the target ('unit L-eligibility 0.5325 = 0.75 x 0.71')."""
    v = ctx.numbers(H.REGISTER, OC, UNIT_Q_PRODUCT)                     # [0.5325, 0.75, 0.71]
    return I.as_fraction(v[1]) * I.as_fraction(v[2])


def _s1_count(v) -> tuple[int, int, int]:
    """(factor cells, baseline cells, all) of the S1 named cells: 3 factors and 1 baseline per rho0."""
    rho0 = len(v[-3:])
    return FACTORS_I_III * rho0, rho0, (FACTORS_I_III + 1) * rho0


def _s0_count(v) -> int:
    """|tau| x |rho0| x |nbar| of the S0 named cells (J = 16, median pair)."""
    return len(v[2:5]) * len(v[5:7]) * len(v[7:9])


def _veto_count(v) -> int:
    """|tau| x |rho0| x (2 J x 3 (nbar, pair) + 1): the veto cells at J in {8, 12} and the J = 16 low-pair cells."""
    return len(v[4:7]) * len(v[7:9]) * (2 * 3 + 1)


class Model:
    """The entry's inputs read from the texts, and its planning cells."""

    def __init__(self, ctx):
        self.R = int(ctx.numbers(H.REGISTER, NAMED, R_ANCHOR)[1])
        self.limit, self.decided = (float(v) for v in ctx.numbers(H.REGISTER, CRITERION, PASS))
        self.donors = int(ctx.numbers(H.REGISTER, CRITERION, DONORS)[0])
        v = ctx.numbers(H.REGISTER, OC, NAMED_PASS)              # [24, 0.05, six figures, six fractions]
        self.cells, self.nominal = int(v[0]), float(v[1])
        # the inference passage: [0.5325, 0.75, 0.71, 2, 4, 0.50, 0.71, 1, 0.80, 0.958, 0.979, 0.997]
        v = ctx.numbers(H.REGISTER, OC, UNIT_Q)
        self.q = float(v[0])                                            # the stated unit L-eligibility
        if (int(v[7]), int(v[3]), int(v[4])) != (1, 2, N_STATES):
            raise ValueError(f"the inference passage states the values of states {v[3]}-{v[4]} and of state {v[7]}, "
                             f"the planning model has state 1 and states 2-{N_STATES}")
        self.q_low = float(v[5] * v[6])         # states 2-4 of the S1 cells of factors (i) and (ii): 0.50 x 0.71
        self.q_high = float(v[8])               # state 1 of the factor (ii) cells: 0.80
        self.q_veto = float(ctx.numbers(H.REGISTER, OC, VETO_Q)[-1])    # that of the veto counts, both pairs
        self.q_cells = float(ctx.numbers(H.REGISTER, VETO, CELLS_Q)[-1])   # that of the entry's veto cells
        s0 = ctx.numbers(H.REGISTER, NAMED, S0_SET)                     # [12, 16, taus, rho0s, nbars]
        self.j_s1 = int(ctx.numbers(S1, None, S1_J)[-1])
        self.j_s0 = int(s0[1])
        self.s1_per_kind = _s1_count(ctx.numbers(H.REGISTER, NAMED, S1_SET))[1]      # one cell per rho0
        self.s0_cells = _s0_count(s0)
        self.veto_reps = int(ctx.numbers(H.REGISTER, OC, VETO_R)[0])
        v = ctx.numbers(H.REGISTER, VETO, VETO_SET)    # [42, 8, 12, 16, taus x 3, rho0 x 2, the pairs' J and nbar]
        self.per = len(v[4:7]) * len(v[7:9])            # tau x rho0 cells per J, nbar and pair
        self.veto_cells = {int(v[1]): 3 * self.per, int(v[2]): 3 * self.per, int(v[3]): self.per}   # 18 / 18 / 6
        # the J of the named counts, in the order of the veto-fraction passage: [0.36, 0.86, 0.98, 8, 12, 16, ...]
        self.veto_js = tuple(int(J) for J in ctx.numbers(H.REGISTER, OC, VETO_FR)[3:6])

    def named(self, uniform: float | None = None) -> list[tuple[int, tuple]]:
        """(J, per-state unit L-eligibility) of each named cell: the S1 factor (i), (ii), (iii) and baseline cells
        (one per rho0), then the S0 cells; ``uniform`` puts that unit L-eligibility in every state of every cell."""
        if uniform is not None:
            same = (uniform,) * N_STATES
            return [(self.j_s1, same)] * (self.s1_per_kind * (FACTORS_I_III + 1)) + [(self.j_s0, same)] * self.s0_cells
        q, low = self.q, (self.q_low,) * (N_STATES - 1)
        s1 = ((q, *low), (self.q_high, *low), (q,) * N_STATES, (q,) * N_STATES)
        return ([(self.j_s1, qs) for qs in s1 for _ in range(self.s1_per_kind)]
                + [(self.j_s0, (q,) * N_STATES)] * self.s0_cells)

    def fractions(self) -> list[float]:
        return [l_fraction(qs, J, self.donors) for J, qs in self.named()]

    def named_pass(self, uniform: float | None = None) -> float:
        """P(every named cell passes | nominal): a cell below the decided fraction fails."""
        out = 1.0
        for J, qs in self.named(uniform):
            f = l_fraction(qs, J, self.donors)
            n = half_up_int(Fraction(self.R) * Fraction(repr(f)))
            out *= p_pass(n, self.nominal, self.limit) if f >= self.decided else 0.0
        return out

    def veto_fraction(self, J: int, q: float | None = None) -> float:
        return l_fraction((self.q_veto if q is None else q,) * N_STATES, J, self.donors)

    def veto_count(self, J: int, q: float | None = None) -> float:
        """The expected L-testable count of a veto cell at J, at the unit L-eligibility of the veto-count check
        unless ``q`` (that of another passage)."""
        return self.veto_reps * self.veto_fraction(J, q)

    def veto_n(self, J: int) -> int:
        """The integer part of the expected count at the stated unit L-eligibility (the derivation of a planning
        count, not the n of a veto binomial)."""
        return math.floor(self.veto_count(J))

    def counts(self, ctx, anchor: str, first: int) -> dict[int, int]:
        """The L-testable counts that a passage of the entry names, the three numbers from position ``first`` of its
        numbers, by J (the order of the veto-fraction passage): the n of the veto binomials of its figures."""
        v = ctx.numbers(H.REGISTER, OC, anchor)
        return dict(zip(self.veto_js, (int(n) for n in v[first:first + len(self.veto_js)])))

    def no_veto(self, counts: dict, cells: dict | None = None) -> float:
        """P(no veto | nominal in every veto cell), a cell of J read over ``counts[J]`` L-testable replicates."""
        cells = self.veto_cells if cells is None else cells
        return float(np.prod([(1 - p_veto(counts[J], self.nominal, self.limit)) ** k for J, k in cells.items()]))


# ----------------------------------------------------------------------------- registration
def register(reg):
    reg.flags(ENTRY, low_protection={"veto cells": "low-protection in its veto cells (sim.replicate_policy (D))"})
    _counts(reg)
    _named(reg)
    _veto(reg)
    _f1_write(reg)


def _counts(reg):
    def s1(ctx):
        return _s1_count(ctx.numbers(H.REGISTER, NAMED, S1_SET))       # [12, 9, 3, 0, 0.3, 0.6]

    def s0(ctx):
        return _s0_count(ctx.numbers(H.REGISTER, NAMED, S0_SET))       # [12, 16, taus, rho0s, nbars]
    reg.figure("e02.named.cells", key=H.REGISTER, field=NAMED, anchor=R_ANCHOR, printed="24", kind="exact",
               recompute=lambda ctx: s1(ctx)[2] + s0(ctx))
    reg.figure("e02.named.s1", key=H.REGISTER, field=NAMED, anchor="the 12 cells of sim.cond_s1", printed="12",
               kind="exact", recompute=lambda ctx: s1(ctx)[2])
    reg.figure("e02.named.s1.factors", key=H.REGISTER, field=NAMED, anchor="the 9 cells of factors (i)-(iii)",
               printed="9", kind="exact", recompute=lambda ctx: s1(ctx)[0])
    reg.figure("e02.named.s1.baseline", key=H.REGISTER, field=NAMED, anchor="and the 3 baseline cells, rho0",
               printed="3", kind="exact", recompute=lambda ctx: s1(ctx)[1])
    reg.figure("e02.named.s0", key=H.REGISTER, field=NAMED, anchor="the 12 strict-null cells of sim.cond_s0",
               printed="12", kind="exact", recompute=s0)
    reg.figure("e02.veto.cells", key=H.REGISTER, field=VETO, anchor="the 42 other S0 cells", printed="42",
               kind="exact", recompute=lambda ctx: _veto_count(ctx.numbers(H.REGISTER, VETO, VETO_SET)))

    def low_pair(ctx):
        v = ctx.numbers(H.REGISTER, VETO, VETO_SET)
        return 3 * len(v[4:7]) * len(v[7:9])            # J = 8, 12 and 16 at the low pair, tau x rho0 each
    reg.figure("e02.veto.low_pair", key=H.REGISTER, field=OC, anchor="the 18 low-pair veto cells", printed="18",
               kind="exact", recompute=low_pair)
    reg.figure("e02.veto.low_pair_j8", key=H.REGISTER, field=OC, anchor="without the 6 low-pair J = 8 cells",
               printed="6", kind="exact", recompute=lambda ctx: low_pair(ctx) // 3)
    # the same cells in the rule key and in sim.cond_s0
    rule_named = ("in each of the 24 named cells on scale L at R = 3,000, the 12 cells of sim.cond_s1 (the 9 cells of "
                  "factors (i)-(iii) and the 3 baseline cells) and the 12 strict-null cells of sim.cond_s0 with J = 16 "
                  "at the median pair (tau in {0, 0.05, 0.10} x rho0 in {0, 0.3} x nbar in {200, 800})")
    rule_veto = ("the veto cells are the 42 other S0 cells with J in {8, 12, 16}, tau in {0, 0.05, 0.10} and rho0 in "
                 "{0, 0.3} (J in {8, 12} at nbar in {200, 800} with the median pair and at nbar = 200 with the low "
                 "pair; J = 16 at nbar = 200 with the low pair)")

    def rule_s0(ctx):
        v = ctx.numbers(RULE, None, rule_named)          # [24, 3,000, 12, 9, 3, 12, 16, taus, rho0s, nbars]
        return len(v[7:10]) * len(v[10:12]) * len(v[12:14])

    def s1_rho0(ctx):
        return len(ctx.numbers(S1, None, "rho0 in {0, 0.3, 0.6}"))      # the design key's rho0
    for fid, anchor, p, f in (
            ("e02.rule.named", "in each of the 24 named cells", "24",
             lambda ctx: (FACTORS_I_III + 1) * s1_rho0(ctx) + rule_s0(ctx)),
            ("e02.rule.s1", "the 12 cells of sim.cond_s1 (the 9", "12", lambda ctx: (FACTORS_I_III + 1) * s1_rho0(ctx)),
            ("e02.rule.s1.factors", "(the 9 cells of factors (i)-(iii) and the 3 baseline cells)", "9",
             lambda ctx: FACTORS_I_III * s1_rho0(ctx)),
            ("e02.rule.s1.baseline", "and the 3 baseline cells) and", "3", s1_rho0),
            ("e02.rule.s0", "and the 12 strict-null cells", "12", rule_s0)):
        reg.figure(fid, key=RULE, anchor=anchor, printed=p, kind="exact", recompute=f)
    reg.figure("e02.rule.veto", key=RULE, anchor="the veto cells are the 42 other S0 cells", printed="42",
               kind="exact", recompute=lambda ctx: _veto_count(ctx.numbers(RULE, None, rule_veto)))
    # sim.cond_s1: factors (i)-(iv) and the baseline, one cell per rho0; its named cells are those of (i)-(iii) and
    # the baseline
    for fid, anchor, p, f in (
            ("e02.s1.cells", "plus one baseline cell per rho0 without a difference; 15 cells", "15",
             lambda ctx: (FACTORS_I_IV + 1) * s1_rho0(ctx)),
            ("e02.s1.factor_cells", "R = 3,000 on scales L and L2 in the 9 cells of factors (i)-(iii)", "9",
             lambda ctx: FACTORS_I_III * s1_rho0(ctx)),
            ("e02.s1.baseline_cells", "and the 3 baseline cells, and R = 1,000", "3", s1_rho0),
            ("e02.s1.factor_iv_cells", "in the 3 cells of factor (iv)", "3",
             lambda ctx: (FACTORS_I_IV - FACTORS_I_III) * s1_rho0(ctx)),
            ("e02.s1.named_cells", "these 12 cells on scale L are named cells", "12",
             lambda ctx: (FACTORS_I_III + 1) * s1_rho0(ctx)),
            ("e02.s1.s0_named", "with the 12 J = 16 median-pair cells of sim.cond_s0", "12",
             lambda ctx: _s0_count(ctx.numbers(H.REGISTER, NAMED, S0_SET)))):
        reg.figure(fid, key=S1, anchor=anchor, printed=p, kind="exact", recompute=f)
    s0_l = ("the 54 of them with J in {8, 12, 16}, tau <= 0.10, nbar in {200, 800} at the median pair and nbar = 200 "
            "at the low pair")

    def s0_54(ctx):
        v = ctx.numbers(S0, None, s0_l)                  # [54, 8, 12, 16, 0.10, 200, 800, 200]
        taus = [t for t in ctx.numbers(S0, None, "tau in {0, 0.05, 0.10, 0.20}") if t <= v[4]]
        rho0 = ctx.numbers(S0, None, "rho0 in {0, 0.3}")
        return len(v[1:4]) * len(taus) * len(rho0) * (len(v[5:7]) + len(v[7:8]))
    reg.figure("e02.s0.l_class_d", key=S0, anchor=s0_l, printed="54", kind="exact", recompute=s0_54)

    def s0_named(ctx):
        v = ctx.numbers(S0, None, s0_l)
        taus = [t for t in ctx.numbers(S0, None, "tau in {0, 0.05, 0.10, 0.20}") if t <= v[4]]
        return len(taus) * len(ctx.numbers(S0, None, "rho0 in {0, 0.3}")) * len(v[5:7])
    reg.figure("e02.s0.named", key=S0, anchor="the 12 with J = 16 at the median pair are named cells", printed="12",
               kind="exact", recompute=s0_named)
    reg.figure("e02.s0.veto", key=S0, anchor="the other 42 are veto cells", printed="42", kind="exact",
               recompute=lambda ctx: s0_54(ctx) - s0_named(ctx))


def _named(reg):
    printed = ("0.998", "0.993", "0.978", "0.932", "0.847", "0.591")
    for i, p in enumerate(printed):
        def rec(ctx, i=i):
            m = Model(ctx)
            f = ctx.numbers(H.REGISTER, OC, NAMED_PASS)[8 + i]           # [24, 0.05, six figures, six fractions]
            n = half_up_int(Fraction(m.R) * Fraction(f))
            return p_pass(n, m.nominal, m.limit) ** m.cells
        # what-if figures at L-testable fractions other than the planning ones: no flag role
        reg.figure(f"e02.named.f.{i}", key=H.REGISTER, field=OC, anchor=NAMED_PASS, printed=p, kind="exact",
                   recompute=rec)

    one = "0.024 with one named cell at 0.075 at the planning fraction 0.979"

    def one_named(ctx, anchor, i):
        m = Model(ctx)
        f = ctx.numbers(H.REGISTER, OC, anchor)[i]
        alt = float(ctx.numbers(H.REGISTER, OC, one)[1])           # [0.024, 0.075, 0.979]
        n = half_up_int(Fraction(m.R) * Fraction(f))
        return p_pass(n, m.nominal, m.limit) ** (m.cells - 1) * p_pass(n, alt, m.limit)
    reg.figure("e02.one_named.f0979", key=H.REGISTER, field=OC, anchor=one, printed="0.024", kind="exact",
               recompute=lambda ctx: one_named(ctx, one, -1), entry=ENTRY, role="one_cell", case="named cell")

    def planning_fraction(ctx):
        m = Model(ctx)
        return l_fraction((m.q,) * N_STATES, m.j_s0, m.donors)
    reg.figure("e02.one_named.planning_fraction", key=H.REGISTER, field=OC, anchor=one, printed="0.979", kind="exact",
               recompute=planning_fraction,
               note="the planning L-testable fraction of the baseline, factor (iii) and S0 named cells")
    reg.figure("e02.one_named.f1", key=H.REGISTER, field=OC, anchor="(0.022 at fraction 1)", printed="0.022",
               kind="exact", recompute=lambda ctx: one_named(ctx, "(0.022 at fraction 1)", -1))

    def fractions(ctx):
        fs = Model(ctx).fractions()
        return min(fs), max(fs)
    reg.figure("e02.named.fractions", key=H.REGISTER, field=OC, anchor="named-cell fractions 0.958-0.979",
               printed=("0.958", "0.979"), kind="range", recompute=fractions)
    reg.figure("e02.named.planning", key=H.REGISTER, field=OC, anchor=UNIT_Q, printed="0.997", kind="exact",
               recompute=lambda ctx: Model(ctx).named_pass(), entry=ENTRY, role="nominal", case="named cells")
    reg.figure("e02.named.unit_l_eligibility", key=H.REGISTER, field=OC, anchor=UNIT_Q_PRODUCT, printed="0.5325",
               kind="exact", recompute=unit_l_eligibility,
               note="the product of the planning shares of L-eligible units of the TF and of the target")

    def overall(ctx):
        m = Model(ctx)
        return m.named_pass() * m.no_veto(m.counts(ctx, VETO_FR, 6))      # the veto cells at the passage's counts
    reg.figure("e02.overall", key=H.REGISTER, field=OC, anchor="overall P(true | nominal) = 0.995", printed="0.995",
               kind="exact", recompute=overall, entry=ENTRY, role="nominal", case="overall")
    for i, p in enumerate(("0.934", "0.591")):
        reg.figure(f"e02.low_q.{i}", key=H.REGISTER, field=OC, anchor=LOW_Q, printed=p, kind="exact",
                   recompute=lambda ctx, i=i: Model(ctx).named_pass(float(ctx.numbers(H.REGISTER, OC, LOW_Q)[i])))


def _veto(reg):
    def cells_count(ctx, J):
        """The expected L-testable count of a veto cell at J at the unit L-eligibility that the entry's veto cells
        state for their counts ('computed at the F1 write at the pooled planning unit L-eligibility 0.5325 for both
        detection pairs')."""
        m = Model(ctx)
        return m.veto_count(J, m.q_cells)

    for i, (J, p) in enumerate(((8, "0.36"), (12, "0.86"), (16, "0.98"))):
        reg.figure(f"e02.veto.fraction.j{J}", key=H.REGISTER, field=OC, anchor=VETO_FR, printed=p, kind="exact",
                   recompute=lambda ctx, i=i: Model(ctx).veto_fraction(
                       int(ctx.numbers(H.REGISTER, OC, VETO_FR)[3 + i])))
    # the expected counts of the two 'about' lists, each list at the resolution it is printed at (the unit)
    res = list_resolution(VETO_COUNTS)
    for J, p in zip((8, 12, 16), VETO_COUNTS):
        reg.figure(f"e02.veto.count.j{J}", key=H.REGISTER, field=OC, anchor=VETO_FR, printed=p, kind="about",
                   resolution=res, recompute=lambda ctx, J=J: Model(ctx).veto_count(J))
        reg.figure(f"e02.veto.count.j{J}.cells", key=H.REGISTER, field=VETO,
                   anchor="about 179, 430 and 489 of 500 at J = 8, 12 and 16", printed=p, kind="about",
                   resolution=res, recompute=lambda ctx, J=J: cells_count(ctx, J),
                   note="at the unit L-eligibility that the entry's veto cells state")

    for J, p in ((8, "179"), (12, "430"), (16, "489")):
        # 'the planning counts 179 / 430 / 489 use the pooled planning unit L-eligibility 0.5325 for both detection
        # pairs': the counts as the integer parts of 500 x the fraction at 0.5325 (the veto binomials read the counts
        # as the entry names them)
        reg.figure(f"e02.veto.planning_count.j{J}", key=H.REGISTER, field=OC, anchor=VETO_Q, printed=p, kind="exact",
                   recompute=lambda ctx, J=J: Model(ctx).veto_n(J),
                   note="the integer part of the expected L-testable count among 500 at the stated unit L-eligibility")

    def smallest_count(ctx):
        return min(cells_count(ctx, J) for J in Model(ctx).veto_cells)
    reg.figure("e02.veto.count.min", key=H.REGISTER, field=VETO, anchor=CELLS_MIN, printed="50", kind="bound",
               op=">=", recompute=smallest_count,
               note="the smallest expected count of a veto cell, at the unit L-eligibility of its passage")

    def cells_read(ctx):
        # 'all 42 are >= 50': the veto cells whose expected count is at least the count of the passage
        m = Model(ctx)
        least = float(ctx.numbers(H.REGISTER, VETO, CELLS_MIN)[1])        # [42, 50]
        return sum(k for J, k in m.veto_cells.items() if cells_count(ctx, J) >= least)
    reg.figure("e02.veto.cells.read", key=H.REGISTER, field=VETO, anchor=CELLS_MIN, printed="42", kind="exact",
               recompute=cells_read, note="the veto cells with an expected count of at least 50")
    # the two restatements of the unit L-eligibility ('the pooled planning unit L-eligibility 0.5325'), each against
    # the product of the planning shares that the inference passage states
    for fid, field, anchor in (("e02.veto.unit_l_eligibility", OC, VETO_Q),
                               ("e02.veto.cells.unit_l_eligibility", VETO, CELLS_Q)):
        reg.figure(fid, key=H.REGISTER, field=field, anchor=anchor, printed="0.5325", kind="exact",
                   recompute=unit_l_eligibility, note="the planning unit L-eligibility of the inference passage")
    # the figures of the veto-fraction passage, at its counts [0.36, 0.86, 0.98, 8, 12, 16, 179, 430, 489, 500]
    def no_veto(ctx):
        m = Model(ctx)
        return m.no_veto(m.counts(ctx, VETO_FR, 6))
    reg.figure("e02.no_veto", key=H.REGISTER, field=OC, anchor="give P(no veto | 0.05 in all 42) = 0.998",
               printed="0.998", kind="exact", recompute=no_veto)
    for size_i, printed in ((0, ("0.18", "0.46", "0.52")), (1, ("0.87", "0.999", "1.000"))):
        for j, (J, p) in enumerate(zip((8, 12, 16), printed)):
            def rec(ctx, J=J, size_i=size_i):
                m = Model(ctx)
                v = ctx.numbers(H.REGISTER, OC, POWER)              # [0.10, 0.18, 0.46, 0.52, 0.87, 0.999, 1.000, 0.15]
                return p_veto(m.counts(ctx, VETO_FR, 6)[J], float(v[0] if size_i == 0 else v[-1]), m.limit)
            reg.figure(f"e02.veto.power.{size_i}.j{J}", key=H.REGISTER, field=OC, anchor=POWER, printed=p,
                       kind="exact", recompute=rec)
    j5 = "(planning L-testable fraction 0.005; as veto cells they lowered P(no veto | nominal) to 0.954)"
    reg.figure("e02.j5.fraction", key=H.REGISTER, field=OC, anchor=j5, printed="0.005", kind="exact",
               recompute=lambda ctx: Model(ctx).veto_fraction(5))

    def with_j5(ctx):
        # the J = 5 cells as veto cells: the 18 cells that J = 8 and 12 have (nbar 200 and 800 at the median pair,
        # 200 at the low pair, x tau x rho0), at the integer part of 500 x the planning fraction the sentence names;
        # the 42 veto cells at the counts of the veto-fraction passage
        m = Model(ctx)
        n5 = math.floor(m.veto_reps * I.as_fraction(ctx.numbers(H.REGISTER, OC, j5)[0]))
        return m.no_veto(m.counts(ctx, VETO_FR, 6)) * (1 - p_veto(n5, m.nominal, m.limit)) ** m.veto_cells[8]
    reg.figure("e02.j5.no_veto", key=H.REGISTER, field=OC, anchor=j5, printed="0.954", kind="exact",
               recompute=with_j5)
    # the one-cell sentence and its conclusion, at its counts [0.075, 0.015, 0.023, 0.025, 179, 430, 489]
    for i, p in enumerate(("0.015", "0.023", "0.025")):
        def rec(ctx, i=i):
            m = Model(ctx)
            n = m.counts(ctx, VETO075, 4)
            return p_veto(n[m.veto_js[i]], float(ctx.numbers(H.REGISTER, OC, VETO075)[0]), m.limit)
        reg.figure(f"e02.veto075.{i}", key=H.REGISTER, field=OC, anchor=VETO075, printed=p, kind="exact",
                   recompute=rec)

    def licensing(ctx):
        m = Model(ctx)
        n = m.counts(ctx, VETO075, 4)
        alt = float(ctx.numbers(H.REGISTER, OC, VETO075)[0])
        named, nv = m.named_pass(), m.no_veto(n)
        vals = [named * nv / (1 - p_veto(n[J], m.nominal, m.limit)) * (1 - p_veto(n[J], alt, m.limit)) for J in n]
        return min(vals), max(vals)
    reg.figure("e02.licensing", key=H.REGISTER, field=OC,
               anchor="so the rule licenses scale L with 0.971-0.980 (direct)", printed=("0.971", "0.980"),
               kind="range", recompute=licensing, entry=ENTRY, role="one_cell", case="veto cells")


def _f1_write(reg):
    def boundary(ctx):
        m = Model(ctx)
        v = ctx.numbers(H.REGISTER, OC, BOUNDARY)                   # [24, 0.05, 0.90, 2,003, 3,000, 0.668, 0.932, 0.70]
        n = np.arange(1, m.R + 1)
        bad = np.nonzero(p_pass(n, float(v[1]), m.limit) ** int(v[0]) < float(v[2]))[0]
        return int(n[bad[-1]] + 1)
    reg.figure("e02.f1w.at_least", key=H.REGISTER, field=OC, anchor="P >= 0.90 needs at least 0.67", printed="0.67",
               kind="bound", op=">=", recompute=lambda ctx: Fraction(boundary(ctx), Model(ctx).R))
    reg.figure("e02.f1w.boundary", key=H.REGISTER, field=OC, anchor=BOUNDARY, printed="2,003", kind="exact",
               recompute=boundary)
    reg.figure("e02.f1w.fraction", key=H.REGISTER, field=OC, anchor=BOUNDARY, printed="0.668", kind="exact",
               recompute=lambda ctx: Fraction(boundary(ctx), Model(ctx).R))

    def at(ctx, anchor, i):
        m = Model(ctx)
        n = half_up_int(Fraction(m.R) * Fraction(ctx.numbers(H.REGISTER, OC, anchor)[i]))
        return p_pass(n, m.nominal, m.limit) ** m.cells
    reg.figure("e02.f1w.f070", key=H.REGISTER, field=OC, anchor=BOUNDARY, printed="0.932", kind="exact",
               recompute=lambda ctx: at(ctx, BOUNDARY, -1))

    def sawtooth(ctx):
        m = Model(ctx)
        target = float(ctx.numbers(H.REGISTER, OC, BOUNDARY)[2])
        n = np.arange(1, m.R + 1)
        ok = p_pass(n, m.nominal, m.limit) ** m.cells >= target
        return int(n[np.nonzero(ok)[0][0]]), int(n[np.nonzero(~ok)[0][-1]])
    reg.figure("e02.f1w.first", key=H.REGISTER, field=OC, anchor=SAWTOOTH, printed="1,945", kind="exact",
               recompute=lambda ctx: sawtooth(ctx)[0], note="the first count at which P(24 pass) reaches 0.90")
    reg.figure("e02.f1w.last_below", key=H.REGISTER, field=OC, anchor=SAWTOOTH, printed="2,002", kind="exact",
               recompute=lambda ctx: sawtooth(ctx)[1], note="the last count at which P(24 pass) is below 0.90")
    reg.figure("e02.f1w.f0655", key=H.REGISTER, field=OC, anchor=SAWTOOTH, printed="0.902", kind="exact",
               recompute=lambda ctx: at(ctx, SAWTOOTH, -1))

    def fractions(ctx):
        fs = Model(ctx).fractions()
        return min(fs), max(fs)
    reg.figure("e02.f1w.planning", key=H.REGISTER, field=OC, anchor="planning 0.958-0.979)",
               printed=("0.958", "0.979"), kind="range", recompute=fractions)
    for i, (J, p) in enumerate(((8, "0.42"), (12, "0.27"), (16, "0.20"))):
        def rec(ctx, i=i):
            m = Model(ctx)
            v = ctx.numbers(H.REGISTER, OC, Q50)          # [8, 50, 0.42, 12, 0.27, 16, 0.20]
            J, count = int(v[[0, 3, 5][i]]), float(v[1])
            return brentq(lambda q: m.veto_reps * m.veto_fraction(J, q) - count, 0.05, 0.99, xtol=1e-12)
        reg.figure(f"e02.f1w.q50.j{J}", key=H.REGISTER, field=OC, anchor=Q50, printed=p, kind="about",
                   resolution=about_resolution(p), recompute=rec)

    def without_low_j8(ctx):
        m = Model(ctx)
        cells = dict(m.veto_cells)
        cells[int(ctx.numbers(H.REGISTER, OC, WITHOUT_LOW_J8)[1])] -= m.per     # the J = 8 low-pair tau x rho0 cells
        return m.no_veto(m.counts(ctx, VETO_Q, 0), cells)                       # 'at the planning counts' [179, ...]
    reg.figure("e02.f1w.no_veto_without_low_j8", key=H.REGISTER, field=OC, anchor=WITHOUT_LOW_J8, printed="0.999",
               kind="exact", recompute=without_low_j8)
