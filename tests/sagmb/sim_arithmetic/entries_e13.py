"""Register entry 13 of sim.switch_register (assoc.partial_rule -> app.assoc_partial_testable), with the figures of the
entry that assoc.partial_rule, assoc.decision, assoc.partial, sim.assoc_grid, sim.assoc_metrics and sim.budget quote.

The entry states its figures at every J* (5, 8, 12 and 16) over the n_eff that entry 10 states, at a floor of 0.10,
0.15 or 0.25 (the same units and thresholds, checked, so one computation at the first of them) and at a floor of 0.50.

Model.  'The model of entry 10': ``c4_model.sim_partial`` under the exact law (each threshold an integration limit),
with the law, the noise factor a and the n_eff of entry 10 (``entries_e11.model10``).  The 4 arm-B units and their R,
the threshold max(floor, 0.25), the 25 of the exclusion rule, the bound 0.075 and the level 95% are read from the entry
and compared with the model's units and constants.  Rates: nominal non-coverage 1 - the interval level (0.05) in every
unit and the nominal equivalence-claim rate alpha (shared.alpha, 0.05) in both rho = 0.2 units ('nominal false-claim
rate alpha', read as entry 11 reads the same words: ``entries_e11._claims``; below); a scenario sets the rates that the
entry prints (0.075 in one unit, in both (0.25, 0.25) units or in both (0.50, 0.50) units), the others nominal.
Draws: those the entry states, 1,200,000 per nominal figure and 300,000 per other figure, in calls of 100,000 on one
generator; one set of draws per scenario, floor, n_eff and draw count, shared by every figure that reads it.

Readings of the texts (with the alternative not taken):

* 'nominal false-claim rate alpha' (the decision, 'in the rho = 0.2 units') and 'At nominal' under 'the model of
  entry 10': the claim rate alpha in both rho = 0.2 units, the (0.25, 0.25) unit included, as sim.replicate_policy (D)
  takes the error rate at its nominal value in every row the rule reads, and as entry 11 reads its identical decision
  (its alternative 'equivalence-claim rate 0.075 in every rho = 0.2 unit' is 1.5 x that nominal); 'the model of entry
  10' is the law of entry 10's 'Model-based (inference: ...)' parenthesis.  Not entry 10's own nominal, 'equivalence-
  claim rate 0.05 in the rho = 0.2 units of level >= 0.50', a clause of entry 10's 'Nominal (...)' outside that
  parenthesis (``c4_model.nominal_claim_partial``, the planning convention: no claim in the (0.25, 0.25) unit).  The
  entry prints the figures of alpha in both units, and every figure agrees.  Under the alternative the figures at a
  floor <= 0.25 that read the (0.25, 0.25) claims are higher and 52 of them change: P(testable | nominal) about 0.950
  against the printed 0.94 (0.943 against 0.93 at n_eff 237), R = 1,000 in every cell about 0.58 against 0.55, one
  (0.50, 0.50) unit at 0.075 about 0.920-0.922 against 0.91, and the J* = 16 ranges of the one-unit and two-unit
  statements (both (0.50, 0.50) units at J* = 5, 8 and 12, about 0.545, stay at the rounding boundary of the printed
  0.54).  The figures at a floor of 0.50, where no (0.25, 0.25) unit qualifies, are the same under both.
* 'one (0.50, 0.50) unit' and 'one (0.25, 0.25) unit' at 0.075 (the low-protection statement and assoc.partial_rule):
  either unit of the pair, rho 0 and rho 0.2, since (D)'s 'in one named or veto row' can be any named row and the
  model draws the two as different units (only the rho = 0.2 unit holds claims).  Not a subset of representative
  units (both (0.50, 0.50) units, the rho = 0 (0.25, 0.25) unit alone).  On the stated draws the J* = 16 lower end of
  'one (0.25, 0.25) unit at 0.075: 0.38 (0.36-0.38 at J* = 16)' is 0.3647 [0.3630, 0.3664] for the rho = 0 unit at
  n_eff 237 and 0.3612 [0.3595, 0.3630] for the rho = 0.2 unit, and both agree with the printed 0.36.  The two units'
  rates are equal within Monte Carlo error (0.3636 and 0.3641 at 4,800,000 draws each on other seeds), so the readings
  differ on this figure only through the fixed draws, and it is a boundary figure under both (the rounding boundary
  0.365 lies 1.0-1.6 SE of 300,000 draws above the two rates).  Every figure that both readings hold has the same
  verdict under both.
* '0.25 being the smallest reliability simulated in arm B' (assoc.partial_rule): the smallest design reliability of
  the entry's units, which are every cell of arm B in sim.assoc_grid.  The 0.25 of 'max(app.assoc_reliability_floor,
  0.25)' that the application conditions of assoc.partial_rule, assoc.decision and assoc.partial and the macro
  nAssocPartRelMin of sim.assoc_metrics restate is an exact figure, the 0.25 of the testability that the model reads;
  the numbers of the rule key's own rows are read through the entry, not registered (``entries_e11``).

Figures.  A Monte Carlo figure is the share of its draws in which app.assoc_partial_testable is true (Clopper-Pearson
interval).  A value printed for several n_eff or units is one figure per n_eff and unit ('0.55 at J* = 5, 8 and 12' of
the design at R = 1,000: nine figures on the one value), and a value printed for one n_eff is the figure at that n_eff,
which must be the n_eff of its place in entry 10 (the nominal figures at J* = 16); a range has as endpoints the results
with the smallest and the largest estimate over the units and every n_eff of the J* it names.  'One (0.50, 0.50) unit'
and 'one (0.25, 0.25) unit' range over both units of the pair (rho 0 and rho 0.2; above).  Exact figures:
the unit counts of the entry, of assoc.partial_rule and of sim.assoc_grid; the R that the operating characteristic,
assoc.partial_rule, sim.assoc_grid and sim.budget restate (those of the named cells); the assessable share of a
(0.25, 0.25) unit at n_eff 237 (``c4_model.pair_share``); 'from 297 on': the smallest n_eff of entry 10 from which
on, at every larger one, the (0.25, 0.25) share is a quarter and the (0.50, 0.50) share is 1 at the resolution of the
stated share 0.242; the smallest design reliability of arm B that assoc.partial_rule states and the 0.25 of the
testability where other key texts restate it (above).  The figures of entry 10 that the entry quotes (its n_eff,
P(floor = 0.50 | nominal)) are registered by ``entries_e10``.

Flags (sim.replicate_policy (D)).  P(app.assoc_partial_testable | nominal) has the role 'nominal' (low resolution below
0.90): the low-resolution cases are a floor of 0.50 at every J*.  The figures of the entry's low-protection statement
and of assoc.partial_rule's (one (0.50, 0.50) unit, one (0.25, 0.25) unit, both (0.50, 0.50) units at 0.075) have the
role 'one_cell' (low protection above 0.10), listed per J*, except at a floor of 0.50, where they stay below 0.10; so
has the alternative that the entry states (both (0.25, 0.25) units at 0.075, (D)'s 'the alternative its key states'),
each figure in a case of its own (it stays below 0.10).  The design at R = 1,000 (the design not chosen) and the
comparators have no role.
"""
from __future__ import annotations

import functools
from typing import NamedTuple

import numpy as np

from sagmb.sim import c4_model as M
from sim_arithmetic import entries_e11 as E11
from sim_arithmetic import harness as H
from sim_arithmetic.entries_e11 import _f, fig, rng_fig, spread, take, takes

ENTRY = 13
OC = H.entry_field(ENTRY)
NAMED = H.entry_field(ENTRY, "named_cells")
TESTABILITY = H.entry_field(ENTRY, "testability")
CRITERION = H.entry_field(ENTRY, "criterion")
DECISION = H.entry_field(ENTRY, "decision")
LIMITS = H.entry_field(ENTRY, "limits")
RULE = "assoc.partial_rule"
GRID = "sim.assoc_grid"
BUDGET = E11.BUDGET              # sim.budget
JS = E11.JS

# anchors of the numbers read from the texts
GRID_UNITS = ("the 4 arm-B P-partial-half boot cells of sim.assoc_grid (rho in {0, 0.2}): the two at (rel_X, rel_Y) = "
              "(0.25, 0.25) at R = 2,500 and the two at (0.50, 0.50) at R = 1,000")   # 4, 0, 0.2, 0.25, 0.25, R, ...
TEST = "both residualised split-averaged rel^ >= max(floor, 0.25) and n_relstar_any <= 25"
VETO_BOUND = "(iii) no unit has a lower limit > 0.075"
CLAIMS = "the pooled equivalence-claim rate of the rho = 0.2 units have upper limits <= 0.075"
DECIDE = ("non-coverage of the 95% interval of rho_partial by P-partial-half; in the rho = 0.2 units also its "
          "equivalence claim at Delta = 0.2 (TOST at level alpha; nominal false-claim rate alpha)")
LEVEL = "Clopper-Pearson 95% limits of shared.mc_interval"
HEAD = ("R = 2,500 at (0.25, 0.25) and 1,000 at (0.50, 0.50); the assessable shares integrated with each threshold as "
        "an integration limit; 1,200,000 model draws per nominal figure and 300,000 per other figure, fixed seeds")
SHARES = ("At a floor of 0.10, 0.15 or 0.25 (the same units and thresholds) a (0.25, 0.25) unit is assessable in a "
          "quarter of its replicates and a (0.50, 0.50) unit in all, at every n_eff from 297 on (0.242 for the first "
          "at n_eff 237), so the figures do not depend on n_eff there.")
RULE_UNITS = ("Units: the 4 arm-B P-partial-half bootstrap cells of sim.assoc_grid (rho in {0, 0.2} x (rel_X, rel_Y) "
              "in {(0.25, 0.25), (0.50, 0.50)}; R = 2,500 and 1,000)")
GRID_B = "= 4 cells, boot (P and P-partial-half), R = 2,500 at (0.25, 0.25) and 1,000 at (0.50, 0.50)"
BUDGET_R = E11.BUDGET_R          # sim.budget: the R of arm E, then of arm B (2,500, 0.25, 0.25, 1,000, ...)


class Design(NamedTuple):
    units: tuple             # the 4 arm-B units (c4_model.PartialUnit) at the named R, in the model's order
    R: int                   # R at (0.50, 0.50)
    R_low: int               # R at (0.25, 0.25)
    x_min: float             # assessable: both rel^ >= max(floor, x_min)
    low: tuple               # the floors that give the same units and thresholds (one computation, at low[0])
    neff: dict               # J* -> its three n_eff (entry 10)
    a: float                 # the noise factor of entry 10
    p0: float                # nominal non-coverage: 1 - the interval level
    q0: float                # nominal equivalence-claim rate (alpha) of a claim unit
    claim_rho: float         # the rho of the claim units (every unit at this rho)


def design(ctx) -> Design:
    """The model's units, threshold and rates as the key texts state them; ValueError where entry 13 restates a number
    that c4_model holds as a constant, where its decision and criterion name different claim units, or where the
    floors it names do not give the same units and thresholds."""
    m10 = E11.model10(ctx)
    g = ctx.numbers(H.REGISTER, NAMED, GRID_UNITS)
    rhos = (_f(g[1]), _f(g[2]))
    low_pair, R_low = (_f(g[3]), _f(g[4])), int(g[5])
    high_pair, R = (_f(g[6]), _f(g[7])), int(g[8])
    units = tuple(M.partial_units(0.0, R, R_low))
    stated = {M.PartialUnit(x, y, rho, r) for rho in rhos for (x, y), r in ((low_pair, R_low), (high_pair, R))}
    if set(units) != stated or len(stated) != len(units) or int(g[0]) != len(units):
        raise ValueError(f"the named cells of entry 13 are not the units of c4_model.partial_units: {sorted(stated)}")
    t = ctx.numbers(H.REGISTER, TESTABILITY, TEST)
    E11.check(ENTRY, "the largest excluded count", t[1], M.MAX_EXCLUDED)
    E11.check(ENTRY, "the bound", ctx.numbers(H.REGISTER, CRITERION, VETO_BOUND)[0], M.BOUND)
    c = ctx.numbers(H.REGISTER, CRITERION, CLAIMS)
    E11.check(ENTRY, "the bound", c[1], M.BOUND)
    E11.check(ENTRY, "the level", ctx.numbers(H.REGISTER, LIMITS, LEVEL)[0] / 100, M.CP_LEVEL)
    d = ctx.numbers(H.REGISTER, DECISION, DECIDE)
    alpha = ctx.texts.get(E11.ALPHA)
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not 0 < alpha < 1:
        raise ValueError(f"{E11.ALPHA} is {alpha!r}, not a level")
    if _f(d[1]) != _f(c[0]):
        raise ValueError(f"the decision of entry 13 names the claim units at rho = {d[1]}, its criterion at {c[0]}")
    dz = Design(units, R, R_low, _f(t[0]), tuple(_f(v) for v in ctx.numbers(H.REGISTER, OC, SHARES)[:3]), m10.neff,
                m10.a, float(1 - d[0] / 100), float(alpha), _f(d[1]))
    if len({floor_inputs(dz, f) for f in dz.low}) != 1:
        raise ValueError(f"the floors {dz.low} do not give the same units and threshold")
    return dz


def floor_inputs(dz: Design, floor: float) -> tuple:
    """What the model draws read at a floor: the qualifying units and the threshold of both residualised rel^."""
    return tuple(u for u in dz.units if min(u.rel_x, u.rel_y) >= floor - 1e-9), max(floor, dz.x_min)


def canonical(dz: Design, floor: float) -> float:
    """The floor at which a floor's figures are computed: the first of the floors with the same units and threshold,
    or the floor itself."""
    return dz.low[0] if any(abs(floor - f) < 1e-9 for f in dz.low) else floor


def stated_floor(ctx, key: str, field: str | None, anchor: str, index: int) -> float:
    """The floor that a statement names, its ``index``-th number: one of the low floors (one computation) or 0.50."""
    dz = design(ctx)
    f = _f(ctx.numbers(key, field, anchor)[index])
    if canonical(dz, f) != dz.low[0] and f != M.CANDIDATES[3]:
        raise ValueError(f"the floor {f} is neither one of {dz.low} nor 0.50")
    return canonical(dz, f)


def neff_of(ctx, Js) -> list:
    dz = design(ctx)
    return [ne for J in Js for ne in dz.neff[J]]


# ----------------------------------------------------------------------------- rates and scenarios
def _flat(u, rate):
    return rate


def _pair(u, base, defect, pair):
    return defect if (u.rel_x, u.rel_y) == pair else base


def _one(u, base, defect, unit):
    return defect if tuple(u) == unit else base


ALT = "Alternative (floor 0.10): both (0.25, 0.25) units at 0.075: P(testable) = 0.02 at every J*"
R1000 = ("At R = 1,000 in every cell with the max(floor, 0.25) condition: 0.55 at J* = 5, 8 and 12 and 0.54-0.55 at "
         "J* = 16 (low resolution), hence R = 2,500 at (0.25, 0.25)")
LP_HEAD = "Low-protection (sim.replicate_policy (D)), at a floor <= 0.25:"
LP_ONE50 = ("one (0.50, 0.50) unit at 0.075 leaves P(testable) at 0.91 at J* = 5, 8 and 12 and 0.90-0.91 at J* = 16 "
            "(nominal as above)")
LP_ONE25 = "one (0.25, 0.25) unit at 0.075: 0.38 (0.36-0.38 at J* = 16)"
LP_BOTH = "both (0.50, 0.50) units at 0.075: 0.54 (0.51-0.54 at J* = 16)"
LP_F50 = "at a floor of 0.50 (every J*) one (0.50, 0.50) unit at 0.075 leaves it at 0.05 and both at 0.006"
RULE_LP = ("one (0.50, 0.50) unit at non-coverage 0.075 leaves P(true) at 0.91 against 0.94 at nominal, and one (0.25, "
           "0.25) unit at 0.075 at 0.38, at a floor <= 0.25 over n_eff 482-964, the planning range at J* = 5")


def defect_rate(ctx) -> float:
    """The non-coverage of the defect scenarios, which each statement of them prints (0.075)."""
    rates = {_f(ctx.numbers(key, field, anchor)[i]) for key, field, anchor, i in
             ((H.REGISTER, OC, ALT, 3), (H.REGISTER, OC, LP_ONE50, 2), (H.REGISTER, OC, LP_ONE25, 2),
              (H.REGISTER, OC, LP_BOTH, 2), (H.REGISTER, OC, LP_F50, 3), (RULE, None, RULE_LP, 2),
              (RULE, None, RULE_LP, 7))}
    if len(rates) != 1:
        raise ValueError(f"the defect statements of entry 13 print the rates {sorted(rates)}")
    return rates.pop()


def scenario(ctx, name, dz: Design):
    """(label, p_fun, q_fun, R, R_low) of a scenario: 'nominal', 'both2525', 'both5050', 'r1000' or ('one', unit)."""
    p0 = functools.partial(_flat, rate=dz.p0)
    q0 = functools.partial(E11._claims, rate=dz.q0, rho=dz.claim_rho)     # alpha in every rho = 0.2 unit, as entry 11
    if name == "nominal":
        return "nominal", p0, q0, dz.R, dz.R_low
    if name == "r1000":
        R = int(ctx.numbers(H.REGISTER, OC, R1000)[0])
        return name, p0, q0, R, R
    if name in ("both2525", "both5050"):          # the pair that the alternative or the statement names
        v = ctx.numbers(H.REGISTER, OC, ALT)[1:3] if name == "both2525" else ctx.numbers(H.REGISTER, OC, LP_BOTH)[:2]
        pair = (_f(v[0]), _f(v[1]))
        return name, functools.partial(_pair, base=dz.p0, defect=defect_rate(ctx), pair=pair), q0, dz.R, dz.R_low
    u = name[1]
    return (f"one.x{u.rel_x!r}.y{u.rel_y!r}.rho{u.rho!r}",
            functools.partial(_one, base=dz.p0, defect=defect_rate(ctx), unit=tuple(u)), q0, dz.R, dz.R_low)


# ----------------------------------------------------------------------------- model draws
def partial_counts(rng, floor, neff, R, R_low, x_min, p_fun, q_fun, draws, a) -> dict:
    """The counts of one set of model draws of entry 13 at a floor (``c4_model.sim_partial`` in calls of
    ``entries_e11.CHUNK`` draws on one generator): draws and draws with app.assoc_partial_testable true."""
    k = 0
    for nd in E11.chunked_draws(draws):
        sh, ok = M.sim_partial(floor, neff, p_fun, q_fun, rng, R=R, R_low=R_low, x_min=x_min, ndraw=nd, a=a)
        if sh is None:
            raise ValueError(f"no arm-B unit qualifies at a floor of {floor}")
        k += int(np.sum(ok))
    return {"n": int(draws), "true": k}


def draws(ctx, part: str, nominal: bool) -> int:
    """The draws that the operating characteristic states for a nominal or another figure."""
    nums = ctx.numbers(H.REGISTER, OC, HEAD)
    return int(nums[-2] if nominal else nums[-1])


def rate(ctx, name, floor: float, neff: int) -> H.MonteCarlo:
    """P(app.assoc_partial_testable) in the shared draws of a scenario at a floor and n_eff."""
    dz = design(ctx)
    f = canonical(dz, floor)
    label, p_fun, q_fun, R, R_low = scenario(ctx, name, dz)
    nd = draws(ctx, "", name == "nominal")
    fn = functools.partial(partial_counts, floor=f, neff=int(neff), R=R, R_low=R_low, x_min=dz.x_min, p_fun=p_fun,
                           q_fun=q_fun, draws=nd, a=dz.a)
    c = ctx.shared(f"e13.{label}.f{f!r}.n{int(neff)}.d{nd}", fn)
    return H.mc_rate(c["true"], c["n"])


def units_at(ctx, floor: float, pair) -> list:
    """The qualifying units at a floor of the pair of design reliabilities."""
    dz = design(ctx)
    return [u for u in floor_inputs(dz, canonical(dz, floor))[0] if (u.rel_x, u.rel_y) == tuple(pair)]


def one_unit(ctx, floor: float, pair, Js) -> list:
    """The rate with one unit of the pair at 0.075, for both units of the pair and every n_eff of the J* in Js."""
    us = units_at(ctx, floor, pair)
    if not us:
        raise ValueError(f"no unit at {pair} at a floor of {floor}")
    return [rate(ctx, ("one", u), floor, ne) for u in us for ne in neff_of(ctx, Js)]


def share(ctx, pair, neff: int) -> float:
    """The assessable share of a unit of the pair at the low floors (``c4_model.pair_share``)."""
    dz = design(ctx)
    t = floor_inputs(dz, dz.low[0])[1]
    return M.pair_share(pair[0], pair[1], t, t, neff, a=dz.a)


# ----------------------------------------------------------------------------- registration
def register(reg):
    _flags(reg)
    _units(reg)
    _restated(reg)
    _shares(reg)
    _nominal(reg)
    _alternatives(reg)
    _low_protection(reg)
    _quotes(reg)


# --- flags (sim.replicate_policy (D)) -----------------------------------------
NOM = ("At nominal: P(testable) = 0.94 at a floor of 0.10, 0.15 or 0.25 at J* = 5, 8 and 12 and 0.93 / 0.94 / 0.94 at "
       "n_eff 237 / 297 / 475 at J* = 16; 0.17 at a floor of 0.50 at every J* (low resolution, flagged and printed "
       "with the outcome")
LOW_RES = {f"floor 0.50: J* = {J}": NOM for J in JS}
LOW_PROT = {f"{what}: J* = {J}": anchor for what, anchor in (("one (0.50, 0.50) unit", LP_ONE50),
                                                             ("one (0.25, 0.25) unit", LP_ONE25),
                                                             ("both (0.50, 0.50) units", LP_BOTH)) for J in JS}


def _flags(reg):
    reg.flags(ENTRY, low_resolution=LOW_RES, low_protection=LOW_PROT)


def _role(role: str, case: str | None = None) -> dict:
    """The role of a figure and its case (in the entry's list for the role; None: a case of its own)."""
    if case is not None and case not in (LOW_RES if role == "nominal" else LOW_PROT):
        raise H.RegistrationError(f"case {case!r} is not in the flag lists of entry 13")
    return dict(entry=ENTRY, role=role, **({"case": case} if case else {}))


# --- units and restated R -------------------------------------------------------
def _units(reg):
    n_units = lambda ctx: len(design(ctx).units)  # noqa: E731
    for fid, key, field, anchor in (("e13.units", H.REGISTER, NAMED, GRID_UNITS), ("e13.rule.units", RULE, None,
                                                                                   RULE_UNITS),
                                    ("e13.grid.units", GRID, None, GRID_B)):
        fig(reg, fid, key, field, anchor, take(anchor, 0, "4"), n_units, kind="exact")
    r_low = lambda ctx: design(ctx).R_low  # noqa: E731
    r_high = lambda ctx: design(ctx).R  # noqa: E731
    for fid, key, field, anchor, i_low, i_high in (("e13.head", H.REGISTER, OC, HEAD, 0, 3),
                                                   ("e13.rule", RULE, None, RULE_UNITS, 7, 8),
                                                   ("e13.grid", GRID, None, GRID_B, 1, 4),
                                                   ("e13.budget", BUDGET, None, BUDGET_R, 1, 4)):
        fig(reg, f"{fid}.r_low", key, field, anchor, take(anchor, i_low, "2,500"), r_low, kind="exact",
            note="the R of the named (0.25, 0.25) cells")
        fig(reg, f"{fid}.r_high", key, field, anchor, take(anchor, i_high, "1,000"), r_high, kind="exact",
            note="the R of the named (0.50, 0.50) cells")
    fig(reg, "e13.r1000.r", H.REGISTER, OC, R1000, take(R1000, 9, "2,500"), r_low, kind="exact",
        note="'hence R = 2,500 at (0.25, 0.25)': the R of the named (0.25, 0.25) cells")


# --- the design and the testability bound that other key texts restate --------------------
ASSOC_DECISION = "assoc.decision"
ASSOC_PARTIAL = "assoc.partial"
RULE_X_BOUND = "both residualised rel^ are >= max(app.assoc_reliability_floor, 0.25)"
RULE_X_MIN = "0.25 being the smallest reliability simulated in arm B"
DECISION_X = "both residualised rel^ are >= max(app.assoc_reliability_floor, 0.25) (assoc.partial_rule)"
DECISION_UNTESTED = "a residualised rel^ is below max(app.assoc_reliability_floor, 0.25)"
PARTIAL_X = DECISION_X               # assoc.partial states the condition in the words of assoc.decision


def _restated(reg):
    """The 0.25 of max(floor, 0.25) on both residualised rel^ and the smallest design reliability of the units, where
    another key text restates them (exact figures; the module docstring)."""
    x_min = lambda ctx: design(ctx).x_min  # noqa: E731
    for fid, key, anchor in (("e13.rule.x_bound", RULE, RULE_X_BOUND),
                             ("e13.decision.x_bound", ASSOC_DECISION, DECISION_X),
                             ("e13.decision.x_untested", ASSOC_DECISION, DECISION_UNTESTED),
                             ("e13.partial.x_bound", ASSOC_PARTIAL, PARTIAL_X),
                             ("e13.assoc_metrics.x_min", E11.METRICS, E11.METRICS_X)):
        fig(reg, fid, key, None, anchor, take(anchor, 0, "0.25"), x_min, kind="exact",
            note="the 0.25 of max(floor, 0.25) on both residualised rel^ of the testability")
    fig(reg, "e13.rule.x_min", RULE, None, RULE_X_MIN, take(RULE_X_MIN, 0, "0.25"),
        lambda ctx: min(min(u.rel_x, u.rel_y) for u in design(ctx).units), kind="exact",
        note="the smallest design reliability of the units")


# --- the assessable shares -----------------------------------------------------------
def _shares(reg):
    tok = take(SHARES, 8, "0.242")
    fig(reg, "e13.share.n237", H.REGISTER, OC, SHARES, tok,
        lambda ctx: share(ctx, (0.25, 0.25), E11.stated_neff(ctx, H.REGISTER, OC, SHARES, 9, 16, 0)), kind="exact",
        note="the assessable share of a (0.25, 0.25) unit at n_eff 237")

    def from_on(ctx):
        """The smallest n_eff of entry 10 from which on the (0.25, 0.25) share rounds to 0.250 and the (0.50, 0.50)
        share to 1.000 at the resolution of the stated share 0.242 (every larger n_eff too)."""
        res = H.printed_resolution(tok.printed)
        ok = [(ne, H.I.round_half_up(share(ctx, (0.25, 0.25), ne), res) == H.printed_value("0.25")
               and H.I.round_half_up(share(ctx, (0.50, 0.50), ne), res) == 1)
              for ne in sorted({ne for J in JS for ne in design(ctx).neff[J]})]
        for k, (ne, _) in enumerate(ok):
            if all(v for _, v in ok[k:]):
                return ne
        raise ValueError("the shares are not a quarter and 1 at the largest n_eff")
    fig(reg, "e13.share.from", H.REGISTER, OC, SHARES, take(SHARES, 7, "297"), from_on, kind="exact",
        note="the smallest n_eff from which on the shares are a quarter and 1 at the resolution of 0.242")


# --- nominal ----------------------------------------------------------------------
def _nominal(reg):
    lo = lambda ctx: stated_floor(ctx, H.REGISTER, OC, NOM, 1)  # noqa: E731
    hi = lambda ctx: stated_floor(ctx, H.REGISTER, OC, NOM, 15)  # noqa: E731
    for J in (5, 8, 12):
        for i in range(3):
            fig(reg, f"e13.nominal.j{J}.n{i}", H.REGISTER, OC, NOM, take(NOM, 0, "0.94"),
                lambda ctx, J=J, i=i: rate(ctx, "nominal", lo(ctx), design(ctx).neff[J][i]), **_role("nominal"))
    for i, tok in enumerate(takes(NOM, 7, "0.93", "0.94", "0.94")):
        fig(reg, f"e13.nominal.j16.n{i}", H.REGISTER, OC, NOM, tok,
            lambda ctx, i=i: rate(ctx, "nominal", lo(ctx), E11.stated_neff(ctx, H.REGISTER, OC, NOM, 10 + i, 16, i)),
            **_role("nominal"))
    for J in JS:
        for i in range(3):
            fig(reg, f"e13.nominal050.j{J}.n{i}", H.REGISTER, OC, NOM, take(NOM, 14, "0.17"),
                lambda ctx, J=J, i=i: rate(ctx, "nominal", hi(ctx), design(ctx).neff[J][i]),
                **_role("nominal", f"floor 0.50: J* = {J}"))


# --- the alternative and the design at R = 1,000 --------------------------------------
def _alternatives(reg):
    tok = take(ALT, 4, "0.02")
    for J in JS:
        for i in range(3):
            fig(reg, f"e13.alt.j{J}.n{i}", H.REGISTER, OC, ALT, tok,
                lambda ctx, J=J, i=i: rate(ctx, "both2525", stated_floor(ctx, H.REGISTER, OC, ALT, 0),
                                           design(ctx).neff[J][i]),
                note="the alternative that the entry states", **_role("one_cell"))

    def r1000(ctx, J, i=None):
        """The rate at R = 1,000 in every cell at n_eff i of J*, or its range over the n_eff of J*."""
        if _f(ctx.numbers(H.REGISTER, OC, R1000)[1]) != design(ctx).x_min:
            raise ValueError("the R = 1,000 design states another condition on rel^")
        f = design(ctx).low[0]
        if i is not None:
            return rate(ctx, "r1000", f, design(ctx).neff[J][i])
        return spread(rate(ctx, "r1000", f, ne) for ne in neff_of(ctx, (J,)))
    note = "the design not chosen: every unit at R = 1,000"
    takes(R1000, 3, "5", "8", "12")                 # '0.55 at J* = 5, 8 and 12': one value for the nine n_eff
    for J in (5, 8, 12):
        for i in range(3):
            fig(reg, f"e13.r1000.j{J}.n{i}", H.REGISTER, OC, R1000, take(R1000, 2, "0.55"),
                lambda ctx, J=J, i=i: r1000(ctx, J, i), note=note)
    rng_fig(reg, "e13.r1000.j16", H.REGISTER, OC, R1000, takes(R1000, 6, "0.54", "0.55"), lambda ctx: r1000(ctx, 16),
            note=note)


# --- the low-protection statement -------------------------------------------------------
def _low_protection(reg):
    lp = lambda ctx: stated_floor(ctx, H.REGISTER, OC, LP_HEAD, 0)  # noqa: E731
    f50 = lambda ctx: stated_floor(ctx, H.REGISTER, OC, LP_F50, 0)  # noqa: E731
    p50, p25 = (0.50, 0.50), (0.25, 0.25)
    for name, anchor, pair, tok, toks16 in (("one5050", LP_ONE50, p50, take(LP_ONE50, 3, "0.91"),
                                             takes(LP_ONE50, 7, "0.90", "0.91")),
                                            ("one2525", LP_ONE25, p25, take(LP_ONE25, 3, "0.38"),
                                             takes(LP_ONE25, 4, "0.36", "0.38"))):
        what = "one (0.50, 0.50) unit" if pair == p50 else "one (0.25, 0.25) unit"
        for k in range(2):
            for J in (5, 8, 12):
                for i in range(3):
                    fig(reg, f"e13.{name}.u{k}.j{J}.n{i}", H.REGISTER, OC, anchor, tok,
                        lambda ctx, pair=pair, k=k, J=J, i=i: rate(ctx, ("one", units_at(ctx, lp(ctx), pair)[k]),
                                                                   lp(ctx), design(ctx).neff[J][i]),
                        **_role("one_cell", f"{what}: J* = {J}"))
        rng_fig(reg, f"e13.{name}.j16", H.REGISTER, OC, anchor, toks16,
                lambda ctx, pair=pair: spread(one_unit(ctx, lp(ctx), pair, (16,))),
                **_role("one_cell", f"{what}: J* = 16"))
    for J in (5, 8, 12):
        for i in range(3):
            fig(reg, f"e13.both5050.j{J}.n{i}", H.REGISTER, OC, LP_BOTH, take(LP_BOTH, 3, "0.54"),
                lambda ctx, J=J, i=i: rate(ctx, "both5050", lp(ctx), design(ctx).neff[J][i]),
                **_role("one_cell", f"both (0.50, 0.50) units: J* = {J}"))
    rng_fig(reg, "e13.both5050.j16", H.REGISTER, OC, LP_BOTH, takes(LP_BOTH, 4, "0.51", "0.54"),
            lambda ctx: spread(rate(ctx, "both5050", lp(ctx), ne) for ne in neff_of(ctx, (16,))),
            **_role("one_cell", "both (0.50, 0.50) units: J* = 16"))
    # a floor of 0.50, every J*
    for J in JS:
        for i in range(3):
            for k in range(2):
                fig(reg, f"e13.f050.one.u{k}.j{J}.n{i}", H.REGISTER, OC, LP_F50, take(LP_F50, 4, "0.05"),
                    lambda ctx, k=k, J=J, i=i: rate(ctx, ("one", units_at(ctx, f50(ctx), p50)[k]), f50(ctx),
                                                    design(ctx).neff[J][i]), **_role("one_cell"))
            fig(reg, f"e13.f050.both.j{J}.n{i}", H.REGISTER, OC, LP_F50, take(LP_F50, 5, "0.006"),
                lambda ctx, J=J, i=i: rate(ctx, "both5050", f50(ctx), design(ctx).neff[J][i]), **_role("one_cell"))


# --- the figures of the entry that assoc.partial_rule quotes -------------------------------
def _quotes(reg):
    def rule_floor(ctx):
        """'A floor <= 0.25': the candidate floors <= 0.25, which give the same units and threshold."""
        dz = design(ctx)
        top = _f(ctx.numbers(RULE, None, RULE_LP)[9])
        fs = [c for c in M.CANDIDATES if c <= top + 1e-9]
        if {canonical(dz, f) for f in fs} != {dz.low[0]}:
            raise ValueError(f"the floors {fs} do not give the same units and threshold")
        return dz.low[0]
    for name, pair, tok, what in (("one5050", (0.50, 0.50), take(RULE_LP, 3, "0.91"), "one (0.50, 0.50) unit"),
                                  ("one2525", (0.25, 0.25), take(RULE_LP, 8, "0.38"), "one (0.25, 0.25) unit")):
        for k in range(2):
            for i in range(3):
                fig(reg, f"e13.rule.{name}.u{k}.n{i}", RULE, None, RULE_LP, tok,
                    lambda ctx, pair=pair, k=k, i=i: rate(ctx, ("one", units_at(ctx, rule_floor(ctx), pair)[k]),
                                                          rule_floor(ctx), design(ctx).neff[5][i]),
                    note="at the n_eff of J* = 5 (the planning range)", **_role("one_cell", f"{what}: J* = 5"))
    for i in range(3):
        fig(reg, f"e13.rule.nominal.n{i}", RULE, None, RULE_LP, take(RULE_LP, 4, "0.94"),
            lambda ctx, i=i: rate(ctx, "nominal", rule_floor(ctx), design(ctx).neff[5][i]),
            note="the nominal comparator at the n_eff of J* = 5")
