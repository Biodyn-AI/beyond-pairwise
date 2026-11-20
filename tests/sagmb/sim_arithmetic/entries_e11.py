"""Register entry 11 of sim.switch_register (assoc.m_latent_rule -> app.assoc_m_pi_min and app.assoc_m_assessable),
with the figures of the entry that assoc.m_latent_rule, assoc.gate, sim.assoc_grid, sim.assoc_metrics and sim.budget
quote; and the helpers that the modules of entries 11-13 share (the model of entry 10 as its text states it, the
number tokens of an anchor, spreads).

The entry states its figures at every J* (5, 8, 12 and 16) over the n_eff that entry 10 states, at each floor that
entry 10 can give: a floor of 0.10, 0.15 or 0.25, which give the same units and thresholds (checked) and so one
computation, at the first of them, and a floor of 0.50.

Model.  'The model of entry 10, with the tetrachoric SD factor f^2': ``c4_model.sim_m_latent`` under the exact law
(each threshold an integration limit).  The law, the noise factor a and the n_eff of each J* are those that register
entry 10 states (:func:`model10`: its law compared with the model's constants, so that a restated law makes every
model figure an 'error'); the 12 units, their R, the thresholds max(floor, 0.25) and max(floor, 0.50), the 25 of the
exclusion rule, the prevalence candidates, the bound 0.075 and the level 95% are read from the entry and compared with
the model's units and constants.  Rates: nominal non-coverage 1 - the interval level (0.05) in every unit and the
nominal equivalence-claim rate alpha (shared.alpha, 0.05) in every rho = 0.2 unit ('nominal false-claim rate alpha',
``c4_model.nominal_claim_m_latent``, compared unit by unit); a scenario sets the rates that the entry prints (0.075 in
one unit, in the four pi = 0.05 units or in every unit, 0.10 in every unit, the claim rate 0.075 in every rho = 0.2
unit), the others nominal.  Draws: those the entry states, 1,200,000 per nominal figure and 300,000 per other figure
(part 11a), per nominal and other value (part 11b), in calls of 100,000 on one generator; one set of draws per
scenario, floor, n_eff and draw count is shared by every figure that reads it (``ctx.shared``), so the nominal draws of
11a and 11b are one set while both parts state the same count.

Readings of the texts (with the alternative not taken):

* 'nominal false-claim rate alpha' (the decision, 'in the rho = 0.2 units') and 'At nominal' under 'the model of
  entry 10': the claim rate alpha in every rho = 0.2 unit, the (0.25, 0.80) units of latent level 0.25 included, as
  sim.replicate_policy (D) takes the error rate at its nominal value in every row the rule reads and as the entry's
  alternative 'equivalence-claim rate 0.075 in every rho = 0.2 unit' (1.5 x that nominal) presupposes; 'the model of
  entry 10' is the law of entry 10's 'Model-based (inference: ...)' parenthesis.  Entry 13 reads its identical decision
  the same way (``entries_e13``).  Not entry 10's own nominal, 'equivalence-claim rate 0.05 in the rho = 0.2 units of
  level >= 0.50', a clause of entry 10's 'Nominal (...)' outside that parenthesis (no claim in the (0.25, 0.80) units;
  the alternative 'every rho = 0.2 unit' at 0.075 unchanged).  Under that alternative the claim pool and veto read
  fewer claims and 21 of the entry's figures change against none under alpha: P(app.assoc_m_assessable | nominal) about
  0.9999 against the printed 0.996-0.997, P(app.assoc_m_pi_min = 0.05 | nominal) at n_eff 237 about 0.900 against
  0.89 and 0.8950 (undecided against 0.90, a low-resolution case of the entry's list), the design at R = 500 about
  0.88-0.89 at J* = 5 against 0.86-0.87, every unit at 0.075 about 0.033 against 0.027-0.028, and the one-unit
  figures of app.assoc_m_assessable.
* 'one unit at non-coverage 0.075' (outside the pi = 0.05 band, inside it, or 'inside or outside' it, at each floor
  that a statement names): every qualifying unit of the class it names, the range over all of them, since (D)'s 'in
  one named or veto row' can be any named row.  Not a subset of representative units (outside the band the pi = 0.25
  (0.50, 0.50) and pi = 0.10 (0.25, 0.80) units at rho 0 and the pi = 0.25 (0.25, 0.80) unit at rho 0.2, inside it
  the two pi = 0.05 units at rho 0; of these only the pi = 0.25 and pi = 0.05 (0.50, 0.50) units qualify at a floor of
  0.50).  Under that alternative the lower end of P(app.assoc_m_assessable) with one unit at 0.075 at a floor of 0.50
  is 0.198 (the pi = 0.25 unit at n_eff 237), a changed figure against the printed '0.18-0.32 at J* = 12 and 16'; over
  every unit its lower end is a pi = 0.10 (0.50, 0.50) unit at n_eff 237 (0.182), which agrees.  Every other one-unit
  figure that both readings hold, the quotes of assoc.m_latent_rule included, has the same verdict under both.
* 'the smallest latent reliability of M simulated in arm E' and 'the smallest reliability of the continuous property
  simulated in arm E' (assoc.m_latent_rule): the smallest over the entry's units, whose pairs of reliabilities are
  those of every arm-E cell of sim.assoc_grid; not over the grid's arm-E line read on its own, its point-only cells at
  rho = 0.5 included (the same value).
* A constant of the entry that another key text restates in a condition of the application or in a macro (the 0.50 of
  'rel^_M < 0.50', the 0.25 of 'max(app.assoc_reliability_floor, 0.25)', sim.assoc_metrics's nAssocMRelMin, nAssocMXMin
  and nAssocMPiMin): an exact figure, the number that the model reads, as the R that sim.assoc_grid restates; the
  '<' before 0.50 belongs to the condition and states no limit of a result, so no bound.  Not a figure: a number of the
  rule key's own rows (its units, assessable replicate, rates and criteria), which the entry states in the register's
  form (sim.switch_register's contract) and the model reads through the entry; of those rows only the R and the unit
  count of the units line are figures, as in every key.  The modules of entries 12 and 13 read the same way.

Figures.  A Monte Carlo figure is the share of its draws in which app.assoc_m_pi_min = 0.05 or app.assoc_m_assessable
is true (Clopper-Pearson interval, ``H.mc_rate``).  A value printed for several n_eff or units is one figure per n_eff
and unit, each of which must agree.  A range has as endpoints the results with the smallest and the largest estimate
over the units it names and every n_eff of the J* it names: a range printed once for a group of J* ('at J* = 5 and 8')
is one range over the n_eff of the whole group, as the entry's comparators show ('0.18-0.32 at J* = 12 and 16
(nominal 0.28-0.39)': 0.28 is the J* = 16 end of the nominal figure and 0.39 the J* = 12 end).  'One unit' outside or
inside the pi = 0.05 band ranges over every such unit (above; the 12 units are 12 classes of the model: prevalence,
reliabilities and whether the unit holds equivalence claims).  'About' figures are compared at the unit of the last
nonzero digit of the most precise value of their range ('about 1,340-1,400' at 10 for both ends).  Exact figures: the
unit counts of the entry, of assoc.m_latent_rule and of sim.assoc_grid; the R that the operating characteristic,
assoc.m_latent_rule, sim.assoc_grid and sim.budget restate (that of the named cells); the design-expected assessable
count of the pi = 0.05 band (the sum of R s over its units, s = ``c4_model.latent_share``); the largest per-unit veto
probability at 0.075 over the counts n = 1, ..., R (a bound); the smallest reliabilities of the units that
assoc.m_latent_rule states (above); the bounds of the testability, 0.50 on the tetrachoric rel^_M (``c4_model.M_MIN``)
and the 0.25 of max(floor, 0.25) on rel^_X, where the application conditions of assoc.m_latent_rule and assoc.gate and
the macros nAssocMRelMin and nAssocMXMin of sim.assoc_metrics restate them; the prevalence candidates of its macro
nAssocMPiMin (``c4_model.PREVALENCES``).  'About 0.98 of its nominal value' is the ratio of the one-unit figure to the
nominal figure at the same n_eff, for each unit outside the band and n_eff of J* = 5 and 8, with the delta-method
interval of two independent Clopper-Pearson rates; its smallest and largest value are compared.  The figures of entry
10 that the entry quotes (its n_eff, P(floor = 0.50 | nominal)) are registered by ``entries_e10``.

Flags (sim.replicate_policy (D)).  P(app.assoc_m_pi_min = 0.05 | nominal) and P(app.assoc_m_assessable | nominal)
have the role 'nominal' (low resolution below 0.90); the low-resolution cases are app.assoc_m_pi_min at n_eff 237 of
J* = 16 and both app keys at a floor of 0.50 at every J*.  The figures of the entry's low-protection statements (one
unit at non-coverage 0.075, inside or outside the band) have the role 'one_cell' (low protection above 0.10), listed per
J* as the entry groups them, except one unit inside the band at a floor of 0.50, which stays below 0.10; so have the
alternatives that the entry states (the four pi = 0.05 units at 0.075, every unit at 0.075 or 0.10, the claim rate
0.075 in every rho = 0.2 unit: (D)'s 'the alternative its key states'), each figure in a case of its own (they stay
below 0.10).  The design at R = 500 (the design not chosen) and the comparators ('against ... at nominal') have no
role.
"""
from __future__ import annotations

import functools
import math
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from typing import NamedTuple

import numpy as np
from scipy import stats

from sagmb.sim import c4_model as M
from sim_arithmetic import harness as H

ENTRY = 11
OC = H.entry_field(ENTRY)
NAMED = H.entry_field(ENTRY, "named_cells")
TESTABILITY = H.entry_field(ENTRY, "testability")
CRITERION = H.entry_field(ENTRY, "criterion")
DECISION = H.entry_field(ENTRY, "decision")
LIMITS = H.entry_field(ENTRY, "limits")
RULE = "assoc.m_latent_rule"
GRID = "sim.assoc_grid"
BUDGET = "sim.budget"
ALPHA = "shared.alpha"
JS = (5, 8, 12, 16)
CHUNK = 100_000                  # model draws per call of the model (part of the order of the random calls)

# ----------------------------------------------------------------------------- shared by the modules of entries 11-13
# the model of entry 10, as register entry 10 states it
E10_OC = H.entry_field(10)
LAW_SPLIT = ("rel^ ~ N(rel, (0.75 (1 - rel^2))^2 / n_eff) truncated to [max(-0.5, rel - 7 SD), min(0.999, rel + "
             "7 SD)]")                                            # 0.75, 1, 2, 2, -0.5, 7, 0.999, 7
LAW_BOOT = "rel* ~ N(g(rel^), (1.1 (1 - g^2))^2 / n_eff), g(x) = x / (x + 2.13 (1 - x))"   # 1.1, 1, 2, 2, 2.13, 1
LAW_B = "exclusion on the union count over B = 500"
RANGE = "the planning range |E4(5)| = 4,000-8,000 at the design deff 8.3 (|E4(5)| = 5,000 the planning value)"
E1_SIZES = "(|E1(J)| = 12,638 / 12,597 / 11,290 / 6,222 at J = 5 / 8 / 12 / 16, S1 values"
NEFF = ("n_eff 482 / 602 / 964 at J* = 5, 480 / 600 / 961 at J* = 8, 431 / 538 / 861 at J* = 12 and 237 / 297 / 475 "
        "at J* = 16")


class Tok(NamedTuple):
    """A number token of an anchor: as printed, its ``occurrence`` among the anchor's equal tokens (None when the anchor
    holds it once) and the bound printed right before it ('<', '>', '<=' or '>=' and a space), or None."""
    printed: str
    occurrence: int | None
    op: str | None


def tokens(anchor: str) -> list[Tok]:
    """The number tokens of an anchor in order (``H.NUMBER``); a signed token is refused (no figure of entries 11-13
    prints one)."""
    found = list(H.NUMBER.finditer(anchor))
    counts = Counter(m.group(0) for m in found)
    out, seen = [], Counter()
    for m in found:
        s = m.start()
        if s >= 1 and anchor[s - 1] in "-−" and (s < 2 or not (anchor[s - 2].isalnum() or anchor[s - 2] in "_+")):
            raise ValueError(f"signed number in anchor {anchor!r}")
        p = m.group(0)
        op = next((o for o in ("<=", ">=", "<", ">") if anchor[:s].endswith(o + " ")), None)
        out.append(Tok(p, seen[p] if counts[p] > 1 else None, op))
        seen[p] += 1
    return out


def take(anchor: str, i: int, printed: str) -> Tok:
    """Token ``i`` of ``anchor``, which the table expects to be printed as ``printed`` (RegistrationError otherwise,
    a check of the table itself)."""
    t = tokens(anchor)
    if not (0 <= i < len(t)) or t[i].printed != printed:
        got = t[i].printed if 0 <= i < len(t) else "nothing"
        raise H.RegistrationError(f"token {i} of {anchor!r} is {got}, not {printed}")
    return t[i]


def takes(anchor: str, i: int, *printed: str) -> list[Tok]:
    """The tokens ``i``, ``i + 1``, ... of ``anchor``, expected as ``printed``."""
    return [take(anchor, i + k, p) for k, p in enumerate(printed)]


def about_resolution(printed) -> tuple:
    """The resolution of an 'about' figure: the unit of the last nonzero digit of its most precise printed value, for
    every value of the figure ('about 1,340-1,400' -> 10 and 10)."""
    ps = printed if isinstance(printed, tuple) else (printed,)
    res = min(Decimal(1).scaleb(H.printed_value(p).normalize().as_tuple().exponent) for p in ps)
    return (res,) * len(ps)


def spread(results) -> tuple:
    """The results with the smallest and the largest estimate (the endpoints of a stated range)."""
    rs = list(results)
    key = (lambda r: r.estimate) if isinstance(rs[0], H.MonteCarlo) else float
    return min(rs, key=key), max(rs, key=key)


def largest_upper(results) -> H.MonteCarlo:
    return max(results, key=lambda r: r.upper)


def _f(v) -> float:
    return float(Decimal(v))


def check(entry: int, name: str, stated, constant) -> None:
    """ValueError unless a number that an entry states equals the model's constant."""
    if Fraction(str(stated)) != Fraction(str(constant)):
        raise ValueError(f"entry {entry} states {name} = {stated}, c4_model has {constant}")


class Model10(NamedTuple):
    a: float             # the noise factor of g(x) = x / (x + a (1 - x))
    deff: float          # the design deff
    neff: dict           # J* -> its three n_eff, as entry 10 prints them
    e1: dict             # J -> |E1(J)| (S1 values), as entry 10 prints them


def model10(ctx) -> Model10:
    """'The model of entry 10' as register entry 10 states it: its law (0.75, the truncation, 1.1 and B) compared with
    c4_model's constants (ValueError otherwise), the noise factor, the design deff, the n_eff of each J* and |E1(J)|."""
    split = ctx.numbers(H.REGISTER, E10_OC, LAW_SPLIT)
    check(10, "0.75 (the SD factor of rel^)", split[0], M.C_SPLIT)
    check(10, "the lower end of the truncation", split[4], M.TRUNC_LOW)
    check(10, "the truncation width in SD", split[5], M.TRUNC_SD)
    check(10, "the upper end of the truncation", split[6], M.TRUNC_HIGH)
    check(10, "the truncation width in SD", split[7], M.TRUNC_SD)
    boot = ctx.numbers(H.REGISTER, E10_OC, LAW_BOOT)
    check(10, "1.1 (the SD factor of rel*)", boot[0], M.C_BOOT)
    check(10, "B", ctx.numbers(H.REGISTER, E10_OC, LAW_B)[0], M.B_BOOT)
    nf = ctx.numbers(H.REGISTER, E10_OC, NEFF)
    neff = {int(nf[4 * i + 3]): tuple(int(v) for v in nf[4 * i:4 * i + 3]) for i in range(4)}
    if tuple(neff) != JS:
        raise ValueError(f"the n_eff sentence of entry 10 names J* = {tuple(neff)}")
    e1 = ctx.numbers(H.REGISTER, E10_OC, E1_SIZES)
    return Model10(_f(boot[4]), _f(ctx.numbers(H.REGISTER, E10_OC, RANGE)[3]), neff,
                   {int(j): int(v) for v, j in zip(e1[:4], e1[4:8])})


def stated_neff(ctx, key: str, field: str | None, anchor: str, index: int, J: int, i: int) -> int:
    """The n_eff at which a figure is stated, the ``index``-th number of its anchor, which must be the i-th n_eff of J*
    that entry 10 states (ValueError otherwise)."""
    v = ctx.numbers(key, field, anchor)[index]
    want = model10(ctx).neff[J][i]
    if v != want:
        raise ValueError(f"{key} states a figure at n_eff {v}, entry 10 gives {want} (n_eff {i} of J* = {J})")
    return int(v)


def fig(reg, fid, key, field, anchor, tok: Tok, recompute, kind="monte_carlo", op=None, **kw):
    """Register a figure on token ``tok`` of ``anchor``: a bound when the text prints one before it (or ``op`` names the
    bound the text states in words), else ``kind``."""
    op = op or tok.op
    reg.figure(fid, key=key, field=field, anchor=anchor, printed=tok.printed, occurrence=tok.occurrence,
               kind="bound" if op else kind, op=op, recompute=recompute, **kw)


def rng_fig(reg, fid, key, field, anchor, toks, recompute, kind="range", **kw):
    """Register a range (or an 'about' range, at :func:`about_resolution`) on two tokens."""
    printed = tuple(t.printed for t in toks)
    if kind == "about":
        kw["resolution"] = about_resolution(printed)
    reg.figure(fid, key=key, field=field, anchor=anchor, printed=printed, occurrence=tuple(t.occurrence for t in toks),
               kind=kind, recompute=recompute, **kw)


def as_number(tok: Tok) -> Tok:
    """The token without the bound printed before it: the constant of a condition ('rel^_M < 0.50'), an exact figure,
    not a limit that the text states of a result."""
    return tok._replace(op=None)


def chunked_draws(draws: int, chunk: int = CHUNK):
    """The sizes of the calls of ``draws`` model draws in blocks of ``chunk``."""
    for d0 in range(0, draws, chunk):
        yield min(chunk, draws - d0)


# ----------------------------------------------------------------------------- entry 11: the design read from the texts
GRID_UNITS = ("the 12 arm-E P-latent boot cells of sim.assoc_grid (R = 700; pi in {0.05, 0.10, 0.25} x rho in {0, 0.2} "
              "x (rel_X, latent rel_Y) in {(0.25, 0.80), (0.50, 0.50)})")       # 12, 700, pi, rho, the two pairs
FLOOR_UNITS = "all 12 at a floor <= 0.25, the 6 (0.50, 0.50) cells at 0.50"
TEST = "split-averaged rel^_X >= max(floor, 0.25), tetrachoric rel^_M >= max(floor, 0.50) and n_relstar_any <= 25"
CANDS = "app.assoc_m_pi_min: pi in {0.05, 0.10, 0.25} passes when"
VETO_BOUND = ("(iii) no unit with prevalence >= pi has a lower limit > 0.075; app.assoc_m_pi_min = the smallest "
              "passing pi")
DECIDE = ("non-coverage of P-latent's 95% interval; in the rho = 0.2 units also its equivalence claim at Delta = 0.2 "
          "(TOST at level alpha; nominal false-claim rate alpha)")              # 95, 0.2 (the claim units), 0.2
LEVEL = "Clopper-Pearson 95% limits of shared.mc_interval"
HEAD_A = ("with the tetrachoric SD factor f^2; R = 700; the assessable shares integrated with each threshold as an "
          "integration limit; 1,200,000 model draws per nominal figure and 300,000 per other figure, fixed seeds")
HEAD_B = ("R = 700 in each unit; the assessable shares integrated with each threshold as an integration limit; "
          "1,200,000 model draws per nominal value and 300,000 per other value, fixed seeds")
SAME = "a floor of 0.10, 0.15 or 0.25 gives the same units and thresholds, so the same figures"
FLOOR_050 = "at a floor of 0.50, which has a probability of about 0.05 at J* = 16 (above)"  # read for the floor, 0.50
RULE_UNITS = ("Units: the 12 arm-E P-latent bootstrap cells of sim.assoc_grid (pi in {0.05, 0.10, 0.25} x rho in {0, "
              "0.2} x (rel_X, latent rel_Y) in {(0.25, 0.80), (0.50, 0.50)}, R = 700)")
GRID_E = "Boot (P-latent) at rho in {0, 0.2} (12 cells, R = 700)"
# the C4 estimate of sim.budget restates the R of the named cells of entries 11 (arm E) and 13 (arm B)
BUDGET_R = "arm E at R = 700 and arm B at R = 2,500 at (0.25, 0.25) and 1,000 at (0.50, 0.50)"


class Design(NamedTuple):
    units: tuple             # the 12 arm-E units (c4_model.LatentUnit) at the named R, in the model's order
    R: int
    x_min: float             # assessable: rel^_X >= max(floor, x_min), rel^_M >= max(floor, c4_model.M_MIN)
    low: tuple               # the floors that give the same units and thresholds (one computation, at low[0])
    high: float              # the floor 0.50
    neff: dict               # J* -> its three n_eff (entry 10)
    a: float                 # the noise factor of entry 10
    p0: float                # nominal non-coverage: 1 - the interval level
    q0: float                # nominal equivalence-claim rate (alpha) of a claim unit
    claim_rho: float         # the rho of the claim units
    band: float              # the prevalence of the band of the smallest candidate (0.05)


def design(ctx) -> Design:
    """The model's units, thresholds and rates as the key texts state them; ValueError where entry 11 restates a number
    that c4_model holds as a constant, or where the floors it names do not give the same units and thresholds."""
    m10 = model10(ctx)
    g = ctx.numbers(H.REGISTER, NAMED, GRID_UNITS)
    R = int(g[1])
    pis, rhos = tuple(_f(v) for v in g[2:5]), tuple(_f(v) for v in g[5:7])
    pairs = ((_f(g[7]), _f(g[8])), (_f(g[9]), _f(g[10])))
    units = tuple(M.m_latent_units(R))
    stated = {M.LatentUnit(pi, x, m, rho, R) for pi in pis for rho in rhos for (x, m) in pairs}
    if set(units) != stated or len(stated) != len(units):
        raise ValueError(f"the named cells of entry 11 are not the units of c4_model.m_latent_units: {sorted(stated)}")
    t = ctx.numbers(H.REGISTER, TESTABILITY, TEST)
    check(ENTRY, "the bound on the tetrachoric rel^_M", t[1], M.M_MIN)
    check(ENTRY, "the largest excluded count", t[2], M.MAX_EXCLUDED)
    cands = tuple(_f(v) for v in ctx.numbers(H.REGISTER, CRITERION, CANDS))
    if cands != M.PREVALENCES:
        raise ValueError(f"entry 11 states the prevalence candidates {cands}, c4_model has {M.PREVALENCES}")
    check(ENTRY, "the bound", ctx.numbers(H.REGISTER, CRITERION, VETO_BOUND)[-1], M.BOUND)
    check(ENTRY, "the level", ctx.numbers(H.REGISTER, LIMITS, LEVEL)[0] / 100, M.CP_LEVEL)
    d = ctx.numbers(H.REGISTER, DECISION, DECIDE)
    alpha = ctx.texts.get(ALPHA)
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not 0 < alpha < 1:
        raise ValueError(f"{ALPHA} is {alpha!r}, not a level")
    dz = Design(units, R, _f(t[0]), tuple(_f(v) for v in ctx.numbers(H.REGISTER, OC, SAME)),
                _f(ctx.numbers(H.REGISTER, OC, FLOOR_050)[0]), m10.neff, m10.a, float(1 - d[0] / 100), float(alpha),
                _f(d[1]), cands[0])
    for u in units:                         # the stated nominal claims are those of the model
        if M.nominal_claim_m_latent(u) != _claims(u, dz.q0, dz.claim_rho):
            raise ValueError(f"c4_model.nominal_claim_m_latent differs from alpha in the rho = 0.2 units at {u}")
    if len({floor_inputs(dz, f) for f in dz.low}) != 1:
        raise ValueError(f"the floors {dz.low} do not give the same units and thresholds")
    return dz


def floor_inputs(dz: Design, floor: float) -> tuple:
    """What the model draws read at a floor: the qualifying units and the thresholds of rel^_X and rel^_M."""
    us = tuple(u for u in dz.units if min(u.rel_x, u.rel_m) >= floor - 1e-9)
    return us, max(floor, dz.x_min), max(floor, M.M_MIN)


def canonical(dz: Design, floor: float) -> float:
    """The floor at which a floor's figures are computed: the first of the floors with the same units and thresholds
    (checked in :func:`design`), or the floor itself."""
    return dz.low[0] if any(abs(floor - f) < 1e-9 for f in dz.low) else floor


def low_floor(ctx, key: str, field: str | None, anchor: str, indices) -> float:
    """The floor of a statement that names floors with the same units and thresholds (its numbers at ``indices``);
    ValueError when a floor it names is not one of them."""
    dz = design(ctx)
    fs = [_f(ctx.numbers(key, field, anchor)[i]) for i in indices]
    if {canonical(dz, f) for f in fs} != {dz.low[0]}:
        raise ValueError(f"the floors {fs} are not floors with the units and thresholds of {dz.low}")
    return dz.low[0]


def neff_of(ctx, Js) -> list:
    """The n_eff of the J* in Js, as entry 10 states them."""
    dz = design(ctx)
    return [ne for J in Js for ne in dz.neff[J]]


# ----------------------------------------------------------------------------- rates and scenarios
def _flat(u, rate):
    return rate


def _claims(u, rate, rho):
    return rate if u.rho == rho else 0.0


def _band(u, base, defect, pi):
    return defect if abs(u.pi - pi) < 1e-9 else base


def _one(u, base, defect, unit):
    return defect if tuple(u) == unit else base


def unit_label(u) -> str:
    return f"pi{u.pi!r}.x{u.rel_x!r}.m{u.rel_m!r}.rho{u.rho!r}"


ALT_FOUR = ("Alternative (floor 0.10): all four pi = 0.05 units at non-coverage 0.075: P(app.assoc_m_pi_min = 0.05) = "
            "0.02 at every J*")
ALT_B = ("every unit at non-coverage 0.075: P(true) = 0.027-0.028 at J* = 5, 0.028 at J* = 8, 0.027-0.028 at J* = 12 "
         "and 0.026-0.028 at J* = 16; every unit at non-coverage 0.10: P(true) < 0.001; equivalence-claim rate 0.075 "
         "in every rho = 0.2 unit: P(true) = 0.046-0.047 at J* = 5, 0.046 at J* = 8 and 12 and 0.045-0.046 at J* = 16")
ALT_B_FLOORS = "Alternatives at a floor of 0.10 or 0.25:"
R500 = ("At R = 500 with the rel^_X >= max(floor, 0.25) condition: 0.86-0.87 at J* = 5 (low resolution), hence R = 700 "
        "(0.85-0.87 at J* = 8, 0.84-0.87 at J* = 12 and 0.74-0.85 at J* = 16)")
LP_OUT = ("one unit at non-coverage 0.075 outside the pi = 0.05 band enters only the pool of (i) and the veto, and "
          "leaves P(app.assoc_m_pi_min = 0.05) at 0.94-0.95 at J* = 5 and 8 (about 0.98 of its nominal value), "
          "0.93-0.95 at J* = 12 and 0.88-0.94 at J* = 16")
LP_IN = ("one unit inside the band at 0.075 leaves it at 0.75-0.78 at J* = 5 and 8 (0.78 for a (0.50, 0.50) unit), "
         "0.72-0.78 at J* = 12 and 0.53-0.77 at J* = 16")
LP_B = ("one unit at non-coverage 0.075, inside or outside the pi = 0.05 band, leaves P(app.assoc_m_assessable = true) "
        "at 0.975-0.99 at J* = 5 (0.975-0.99 at J* = 8 and 12 and 0.971-0.99 at J* = 16; floor 0.10 or 0.25), and at a "
        "floor of 0.50 at 0.18-0.32 at J* = 12 and 16 (nominal 0.28-0.39)")
RULE_LP = ("one unit at non-coverage 0.075 leaves P(app.assoc_m_pi_min = 0.05) at 0.94-0.95 when it lies outside the "
           "pi = 0.05 band and at 0.75-0.78 when it lies inside, and P(app.assoc_m_assessable) at 0.975-0.99, against "
           "0.96-0.97 and 0.996-0.997 at nominal, at a floor <= 0.25 over n_eff 482-964, the planning range at J* = 5")


def one_rate(ctx) -> float:
    """The non-coverage of the one-unit cases, which each statement of them prints (0.075)."""
    rates = {_f(ctx.numbers(key, field, anchor)[0]) for key, field, anchor in
             ((H.REGISTER, OC, LP_OUT), (H.REGISTER, OC, LP_IN), (H.REGISTER, OC, LP_B), (RULE, None, RULE_LP))}
    if len(rates) != 1:
        raise ValueError(f"the one-unit statements of entry 11 print the rates {sorted(rates)}")
    return rates.pop()


def scenario(ctx, name, dz: Design):
    """(label, p_fun, q_fun, R) of a scenario: 'nominal', 'four05' (the four pi = 0.05 units at 0.075), 'r500',
    'all075', 'all010', 'eq075' (claim rate 0.075 in every rho = 0.2 unit) or ('one', unit) at 0.075."""
    p0 = functools.partial(_flat, rate=dz.p0)
    q0 = functools.partial(_claims, rate=dz.q0, rho=dz.claim_rho)
    if name == "nominal":
        return "nominal", p0, q0, dz.R
    if name == "r500":
        return "r500", p0, q0, int(ctx.numbers(H.REGISTER, OC, R500)[0])
    if name == "four05":
        v = ctx.numbers(H.REGISTER, OC, ALT_FOUR)
        return name, functools.partial(_band, base=dz.p0, defect=_f(v[2]), pi=_f(v[1])), q0, dz.R
    if name in ("all075", "all010", "eq075"):
        v = ctx.numbers(H.REGISTER, OC, ALT_B)
        if name == "eq075":
            return name, p0, functools.partial(_claims, rate=_f(v[14]), rho=_f(v[15])), dz.R
        return name, functools.partial(_flat, rate=_f(v[0] if name == "all075" else v[12])), q0, dz.R
    u = name[1]
    return f"one.{unit_label(u)}", functools.partial(_one, base=dz.p0, defect=one_rate(ctx), unit=tuple(u)), q0, dz.R


# ----------------------------------------------------------------------------- model draws
def latent_counts(rng, floor, neff, R, x_min, p_fun, q_fun, draws, a) -> dict:
    """The counts of one set of model draws of entry 11 at a floor (``c4_model.sim_m_latent`` in calls of CHUNK draws
    on one generator): draws, draws with each app.assoc_m_pi_min, and draws with 'none'."""
    pi_counts = [0] * len(M.PREVALENCES)
    none = 0
    for nd in chunked_draws(draws):
        sh, pm = M.sim_m_latent(floor, neff, p_fun, q_fun, rng, R=R, x_min=x_min, ndraw=nd, a=a)
        if sh is None:
            raise ValueError(f"no arm-E unit qualifies at a floor of {floor}")
        for k, pi in enumerate(M.PREVALENCES):
            pi_counts[k] += int(np.sum(pm == pi))
        none += int(np.isnan(pm).sum())
    return {"n": int(draws), "pi": tuple(pi_counts), "none": none}


def draws(ctx, part: str, nominal: bool) -> int:
    """The draws that part 11a ('a') or 11b ('b') of the operating characteristic states for a nominal or another
    figure."""
    nums = ctx.numbers(H.REGISTER, OC, HEAD_A if part == "a" else HEAD_B)
    return int(nums[-2] if nominal else nums[-1])


def counts(ctx, name, floor: float, neff: int, part: str) -> dict:
    """The shared draws of a scenario at a floor and n_eff."""
    dz = design(ctx)
    f = canonical(dz, floor)
    label, p_fun, q_fun, R = scenario(ctx, name, dz)
    nd = draws(ctx, part, name == "nominal")
    fn = functools.partial(latent_counts, floor=f, neff=int(neff), R=R, x_min=dz.x_min, p_fun=p_fun, q_fun=q_fun,
                           draws=nd, a=dz.a)
    return ctx.shared(f"e11.{label}.f{f!r}.n{int(neff)}.d{nd}", fn)


def rate(ctx, name, floor: float, neff: int, what: str, part: str = "a") -> H.MonteCarlo:
    """P(app.assoc_m_pi_min = 0.05) ('pi05') or P(app.assoc_m_assessable) ('true') in a set of draws."""
    c = counts(ctx, name, floor, neff, part)
    k = c["pi"][0] if what == "pi05" else c["n"] - c["none"]
    return H.mc_rate(k, c["n"])


def spread_rates(ctx, name, floor: float, Js, what: str, part: str = "a") -> tuple:
    return spread(rate(ctx, name, floor, ne, what, part) for ne in neff_of(ctx, Js))


def units_where(ctx, floor: float, inside: bool | None, pair=None) -> list:
    """The units that qualify at a floor: those of the band (inside), outside it, or all (None); ``pair`` restricts
    them to one pair of design reliabilities."""
    dz = design(ctx)
    us = floor_inputs(dz, canonical(dz, floor))[0]
    return [u for u in us if (inside is None or (abs(u.pi - dz.band) < 1e-9) == inside)
            and (pair is None or (u.rel_x, u.rel_m) == pair)]


def one_unit(ctx, floor: float, Js, inside: bool | None, what: str, part: str = "a") -> list:
    """The rate with one unit at 0.075, for every unit inside or outside the band (or every unit) and every n_eff of
    the J* in Js."""
    return [rate(ctx, ("one", u), floor, ne, what, part) for u in units_where(ctx, floor, inside)
            for ne in neff_of(ctx, Js)]


def ratio(one: H.MonteCarlo, nominal: H.MonteCarlo) -> H.MonteCarlo:
    """one / nominal for two independent rates, with the delta-method standard error."""
    r = one.estimate / nominal.estimate
    se = r * math.sqrt((one.se / one.estimate) ** 2 + (nominal.se / nominal.estimate) ** 2)
    return H.mc_normal(r, se, min(one.draws, nominal.draws))


def band_count(ctx, neff: int) -> float:
    """The design-expected assessable count of the pi = 0.05 band at the low floors: the sum of R s over its units."""
    dz = design(ctx)
    f = dz.low[0]
    return math.fsum(u.R * M.latent_share(u, f, neff, dz.x_min, a=dz.a) for u in dz.units
                     if abs(u.pi - dz.band) < 1e-9)


def veto_largest(p: float, nmax: int) -> float:
    """The largest per-unit veto probability P(Bin(n, p) >= x_min(n)) over the counts n = 1, ..., nmax (x_min of
    ``c4_model.cp_tables``)."""
    ns = np.arange(1, int(nmax) + 1)
    xmin = M.cp_tables(int(nmax)).xmin[1:]
    return float(np.max(stats.binom.sf(xmin - 1, ns, float(p))))


# ----------------------------------------------------------------------------- registration
def register(reg):
    _flags(reg)
    _units(reg)
    _restated(reg)
    _nominal(reg)
    _alternatives(reg)
    _low_protection(reg)
    _quotes(reg)


def _tag(Js) -> str:
    return "j" + "j".join(map(str, Js))


# --- flags (sim.replicate_policy (D)) -----------------------------------------
LR_237 = "low resolution at n_eff 237, 0.8950, flagged and printed with the outcome"
NOM_A50 = ("at a floor of 0.50: 0.22-0.25 at J* = 5 and 8, 0.20-0.25 at J* = 12 and 0.09-0.22 at J* = 16 (low "
           "resolution, flagged and printed with the outcome)")
NOM_B = ("at nominal, P(app.assoc_m_assessable = true) = 0.996-0.997 at a floor of 0.10, 0.15 or 0.25 at J* = 5, 8 and "
         "12 and 0.992-0.996 at J* = 16; 0.37-0.39 at a floor of 0.50 at J* = 5 and 8, 0.35-0.39 at J* = 12 and "
         "0.28-0.37 at J* = 16 (low resolution, flagged and printed with the outcome")
LP_50 = ("one unit outside the band leaves it at 0.18-0.23 at J* = 12 and 0.08-0.20 at J* = 16 and one inside at "
         "0.06-0.07 and 0.03-0.06")
GROUPS = {(5, 8): "J* = 5 and 8", (12,): "J* = 12", (16,): "J* = 16"}
LOW_RES = {"pi_min: J* = 16, n_eff 237": LR_237}
LOW_RES.update({f"pi_min, floor 0.50: {g}": NOM_A50 for g in GROUPS.values()})
LOW_RES.update({f"m_assessable, floor 0.50: {g}": NOM_B for g in GROUPS.values()})
LOW_PROT = {f"pi_min: one unit outside the band, {g}": LP_OUT for g in GROUPS.values()}
LOW_PROT.update({f"pi_min: one unit inside the band, {g}": LP_IN for g in GROUPS.values()})
LOW_PROT.update({f"pi_min, floor 0.50: one unit outside the band, J* = {J}": LP_50 for J in (12, 16)})
LOW_PROT.update({f"m_assessable: one unit, {g}": LP_B for g in ("J* = 5", "J* = 8 and 12", "J* = 16")})
LOW_PROT["m_assessable, floor 0.50: one unit, J* = 12 and 16"] = LP_B


def _flags(reg):
    reg.flags(ENTRY, low_resolution=LOW_RES, low_protection=LOW_PROT)


def _role(role: str, case: str | None = None) -> dict:
    """The role of a figure and its case (in the entry's list for the role; None: a case of its own)."""
    if case is not None and case not in (LOW_RES if role == "nominal" else LOW_PROT):
        raise H.RegistrationError(f"case {case!r} is not in the flag lists of entry 11")
    return dict(entry=ENTRY, role=role, **({"case": case} if case else {}))


# --- units and restated R -------------------------------------------------------
def _units(reg):
    n_units = lambda ctx: len(design(ctx).units)  # noqa: E731
    r_named = lambda ctx: design(ctx).R  # noqa: E731
    fig(reg, "e11.units", H.REGISTER, NAMED, GRID_UNITS, take(GRID_UNITS, 0, "12"), n_units, kind="exact")

    def qualifying(ctx, floors):
        """The number of units at each floor of ``floors``, which must be one number."""
        got = {len(floor_inputs(design(ctx), f)[0]) for f in floors}
        if len(got) != 1:
            raise ValueError(f"the floors {floors} give {sorted(got)} units")
        return got.pop()

    def at_or_below(ctx):
        top = _f(ctx.numbers(H.REGISTER, NAMED, FLOOR_UNITS)[1])
        return qualifying(ctx, [c for c in M.CANDIDATES if c <= top + 1e-9])
    fig(reg, "e11.units.floor_le025", H.REGISTER, NAMED, FLOOR_UNITS, take(FLOOR_UNITS, 0, "12"), at_or_below,
        kind="exact", note="the units at each candidate floor <= 0.25")
    fig(reg, "e11.units.floor050", H.REGISTER, NAMED, FLOOR_UNITS, take(FLOOR_UNITS, 2, "6"),
        lambda ctx: qualifying(ctx, [_f(ctx.numbers(H.REGISTER, NAMED, FLOOR_UNITS)[-1])]), kind="exact")
    for fid, key, field, anchor, i in (("e11.head_a.r", H.REGISTER, OC, HEAD_A, 1),
                                       ("e11.head_b.r", H.REGISTER, OC, HEAD_B, 0),
                                       ("e11.r500.r", H.REGISTER, OC, R500, 5),
                                       ("e11.rule.r", RULE, None, RULE_UNITS, 10),
                                       ("e11.grid.r", GRID, None, GRID_E, 3),
                                       ("e11.budget.r", BUDGET, None, BUDGET_R, 0)):
        fig(reg, fid, key, field, anchor, take(anchor, i, "700"), r_named, kind="exact",
            note="the R of the named cells of entry 11")
    fig(reg, "e11.rule.units", RULE, None, RULE_UNITS, take(RULE_UNITS, 0, "12"), n_units, kind="exact")
    fig(reg, "e11.grid.units", GRID, None, GRID_E, take(GRID_E, 2, "12"), n_units, kind="exact",
        note="the arm-E boot cells, the units of entry 11")


# --- the design and the constants that other key texts restate --------------------------
GATE = "assoc.gate"
METRICS = "sim.assoc_metrics"
RULE_M_MIN = "rel^_M < 0.50, the smallest latent reliability of M simulated in arm E"
RULE_X_BOUND = "rel^_X < max(app.assoc_reliability_floor, 0.25) for the pair's other property X"
RULE_X_MIN = "0.25 being the smallest reliability of the continuous property simulated in arm E"
GATE_M = "app.assoc_m_pi_min, or rel^_M < 0.50)"
GATE_X = "the other property's rel^ is >= max(app.assoc_reliability_floor, 0.25) (assoc.m_latent_rule)"
METRICS_M = "nAssocMRelMin = 0.50, the bound on the tetrachoric rel^_M of assoc.m_latent_rule"
METRICS_X = "nAssocMXMin = nAssocPartRelMin = max(nAssocRelFloor, 0.25)"     # entry 13's bound too (entries_e13)
METRICS_PI = "nAssocMPiMin = app.assoc_m_pi_min (0.05, 0.10 or 0.25)"


def m_bound(ctx) -> float:
    """The bound on the tetrachoric rel^_M of the testability, ``c4_model.M_MIN`` (compared in :func:`design` with the
    number the entry states)."""
    design(ctx)
    return M.M_MIN


def candidate(ctx, k: int) -> float:
    """The k-th prevalence candidate, ``c4_model.PREVALENCES`` (compared in :func:`design` with the entry's)."""
    design(ctx)
    return M.PREVALENCES[k]


def _restated(reg):
    """The bounds of the testability, the prevalence candidates and the smallest reliabilities of the units, where
    another key text restates them (exact figures; the module docstring)."""
    x_min = lambda ctx: design(ctx).x_min  # noqa: E731
    m_note = "the bound 0.50 on the tetrachoric rel^_M of the testability"
    x_note = "the 0.25 of max(floor, 0.25) on rel^_X of the testability"
    for fid, key, anchor, printed, rec, note in (
            ("e11.rule.m_bound", RULE, RULE_M_MIN, "0.50", m_bound, m_note),
            ("e11.rule.m_min", RULE, RULE_M_MIN, "0.50", lambda ctx: min(u.rel_m for u in design(ctx).units),
             "the smallest latent reliability of M of the units"),
            ("e11.rule.x_bound", RULE, RULE_X_BOUND, "0.25", x_min, x_note),
            ("e11.rule.x_min", RULE, RULE_X_MIN, "0.25", lambda ctx: min(u.rel_x for u in design(ctx).units),
             "the smallest reliability of the continuous property of the units"),
            ("e11.gate.m_bound", GATE, GATE_M, "0.50", m_bound, m_note),
            ("e11.gate.x_bound", GATE, GATE_X, "0.25", x_min, x_note),
            ("e11.assoc_metrics.m_bound", METRICS, METRICS_M, "0.50", m_bound, m_note),
            ("e11.assoc_metrics.x_min", METRICS, METRICS_X, "0.25", x_min, x_note)):
        fig(reg, fid, key, None, anchor, as_number(take(anchor, 0, printed)), rec, kind="exact", note=note)
    for k, tok in enumerate(takes(METRICS_PI, 0, "0.05", "0.10", "0.25")):
        fig(reg, f"e11.assoc_metrics.pi_min.{k}", METRICS, None, METRICS_PI, tok, lambda ctx, k=k: candidate(ctx, k),
            kind="exact", note="the prevalence candidates of the criterion")


# --- nominal ----------------------------------------------------------------------
NOM_A = ("At nominal, P(app.assoc_m_pi_min = 0.05) at a floor of 0.10, 0.15 or 0.25 = 0.96-0.97 at J* = 5 and 8 (the "
         "pi = 0.05 band holds about 1,340-1,400 assessable replicates), 0.95-0.97 at J* = 12 (about 1,290-1,400) and "
         "0.89 / 0.92 / 0.96 at n_eff 237 / 297 / 475 at J* = 16 (about 1,030-1,340;")
BAND_NOTE = "the design-expected assessable count of the four pi = 0.05 units (R s summed), smallest and largest"


def band_range(ctx, Js) -> tuple:
    xs = [band_count(ctx, ne) for ne in neff_of(ctx, Js)]
    return min(xs), max(xs)


def _nominal(reg):
    def lo(ctx):
        return low_floor(ctx, H.REGISTER, OC, NOM_A, (1, 2, 3))

    def hi(ctx, anchor, index):
        f = _f(ctx.numbers(H.REGISTER, OC, anchor)[index])
        if f != design(ctx).high:
            raise ValueError(f"the floor {f} is not the floor {design(ctx).high}")
        return f
    for Js, toks, btoks in (((5, 8), takes(NOM_A, 4, "0.96", "0.97"), takes(NOM_A, 9, "1,340", "1,400")),
                            ((12,), takes(NOM_A, 11, "0.95", "0.97"), takes(NOM_A, 14, "1,290", "1,400")),
                            ((16,), None, takes(NOM_A, 23, "1,030", "1,340"))):
        if toks:
            rng_fig(reg, f"e11.a.nominal.{_tag(Js)}", H.REGISTER, OC, NOM_A, toks,
                    lambda ctx, Js=Js: spread_rates(ctx, "nominal", lo(ctx), Js, "pi05"), **_role("nominal"))
        rng_fig(reg, f"e11.a.band.{_tag(Js)}", H.REGISTER, OC, NOM_A, btoks, lambda ctx, Js=Js: band_range(ctx, Js),
                kind="about", note=BAND_NOTE)
    for i, tok in enumerate(takes(NOM_A, 16, "0.89", "0.92", "0.96")):
        fig(reg, f"e11.a.nominal.j16.n{i}", H.REGISTER, OC, NOM_A, tok,
            lambda ctx, i=i: rate(ctx, "nominal", lo(ctx), stated_neff(ctx, H.REGISTER, OC, NOM_A, 19 + i, 16, i),
                                  "pi05"),
            **_role("nominal", "pi_min: J* = 16, n_eff 237" if i == 0 else None))
    fig(reg, "e11.a.nominal.j16.n0.four_decimals", H.REGISTER, OC, LR_237, take(LR_237, 1, "0.8950"),
        lambda ctx: rate(ctx, "nominal", lo(ctx), stated_neff(ctx, H.REGISTER, OC, LR_237, 0, 16, 0), "pi05"),
        **_role("nominal", "pi_min: J* = 16, n_eff 237"))
    for Js, toks in (((5, 8), takes(NOM_A50, 1, "0.22", "0.25")), ((12,), takes(NOM_A50, 5, "0.20", "0.25")),
                     ((16,), takes(NOM_A50, 8, "0.09", "0.22"))):
        rng_fig(reg, f"e11.a.nominal050.{_tag(Js)}", H.REGISTER, OC, NOM_A50, toks,
                lambda ctx, Js=Js: spread_rates(ctx, "nominal", hi(ctx, NOM_A50, 0), Js, "pi05"),
                **_role("nominal", f"pi_min, floor 0.50: {GROUPS[Js]}"))
    # app.assoc_m_assessable
    for Js, toks in (((5, 8, 12), takes(NOM_B, 0, "0.996", "0.997")), ((16,), takes(NOM_B, 8, "0.992", "0.996"))):
        rng_fig(reg, f"e11.b.nominal.{_tag(Js)}", H.REGISTER, OC, NOM_B, toks,
                lambda ctx, Js=Js: spread_rates(ctx, "nominal", low_floor(ctx, H.REGISTER, OC, NOM_B, (2, 3, 4)), Js,
                                                "true", "b"),
                **_role("nominal"))
    for Js, toks in (((5, 8), takes(NOM_B, 11, "0.37", "0.39")), ((12,), takes(NOM_B, 16, "0.35", "0.39")),
                     ((16,), takes(NOM_B, 19, "0.28", "0.37"))):
        rng_fig(reg, f"e11.b.nominal050.{_tag(Js)}", H.REGISTER, OC, NOM_B, toks,
                lambda ctx, Js=Js: spread_rates(ctx, "nominal", hi(ctx, NOM_B, 13), Js, "true", "b"),
                **_role("nominal", f"m_assessable, floor 0.50: {GROUPS[Js]}"))


# --- alternatives and the design at R = 500 ----------------------------------------
def _alternatives(reg):
    def four_floor(ctx):
        return low_floor(ctx, H.REGISTER, OC, ALT_FOUR, (0,))
    alt_role = dict(note="an alternative that the entry states", **_role("one_cell"))   # each in a case of its own
    tok = take(ALT_FOUR, 4, "0.02")
    for J in JS:
        for i in range(3):
            fig(reg, f"e11.a.alt_four.j{J}.n{i}", H.REGISTER, OC, ALT_FOUR, tok,
                lambda ctx, J=J, i=i: rate(ctx, "four05", four_floor(ctx), design(ctx).neff[J][i], "pi05"),
                **alt_role)

    def r500(ctx, J):
        if _f(ctx.numbers(H.REGISTER, OC, R500)[1]) != design(ctx).x_min:
            raise ValueError("the R = 500 design states another condition on rel^_X")
        return spread_rates(ctx, "r500", design(ctx).low[0], (J,), "pi05")
    for J, toks in ((5, takes(R500, 2, "0.86", "0.87")), (8, takes(R500, 6, "0.85", "0.87")),
                    (12, takes(R500, 9, "0.84", "0.87")), (16, takes(R500, 12, "0.74", "0.85"))):
        rng_fig(reg, f"e11.a.r500.j{J}", H.REGISTER, OC, R500, toks, lambda ctx, J=J: r500(ctx, J),
                note="the design not chosen: every unit at R = 500")
    # app.assoc_m_assessable

    def alt_floor(ctx):
        return low_floor(ctx, H.REGISTER, OC, ALT_B_FLOORS, (0, 1))

    def alt(ctx, name, Js):
        return spread(rate(ctx, name, alt_floor(ctx), ne, "true", "b") for ne in neff_of(ctx, Js))

    def alt_one(ctx, name, J, i):
        return rate(ctx, name, alt_floor(ctx), design(ctx).neff[J][i], "true", "b")
    for J, toks in ((5, takes(ALT_B, 1, "0.027", "0.028")), (12, takes(ALT_B, 6, "0.027", "0.028")),
                    (16, takes(ALT_B, 9, "0.026", "0.028"))):
        rng_fig(reg, f"e11.b.all075.j{J}", H.REGISTER, OC, ALT_B, toks, lambda ctx, J=J: alt(ctx, "all075", (J,)),
                **alt_role)
    for i in range(3):
        fig(reg, f"e11.b.all075.j8.n{i}", H.REGISTER, OC, ALT_B, take(ALT_B, 4, "0.028"),
            lambda ctx, i=i: alt_one(ctx, "all075", 8, i), **alt_role)
    fig(reg, "e11.b.all010", H.REGISTER, OC, ALT_B, take(ALT_B, 13, "0.001"),
        lambda ctx: largest_upper(rate(ctx, "all010", alt_floor(ctx), ne, "true", "b") for ne in neff_of(ctx, JS)),
        note="an alternative that the entry states, at every n_eff of every J*: the result with the largest upper "
             "limit", **_role("one_cell"))
    for J, toks in ((5, takes(ALT_B, 16, "0.046", "0.047")), (16, takes(ALT_B, 22, "0.045", "0.046"))):
        rng_fig(reg, f"e11.b.eq075.j{J}", H.REGISTER, OC, ALT_B, toks, lambda ctx, J=J: alt(ctx, "eq075", (J,)),
                **alt_role)
    for J in (8, 12):
        for i in range(3):
            fig(reg, f"e11.b.eq075.j{J}.n{i}", H.REGISTER, OC, ALT_B, take(ALT_B, 19, "0.046"),
                lambda ctx, J=J, i=i: alt_one(ctx, "eq075", J, i), **alt_role)


# --- the low-protection statements -------------------------------------------------
LP_HEAD = "Low-protection (sim.replicate_policy (D)), at a floor of 0.10 or 0.25:"
VETO = "the per-unit veto fires at 0.075 with at most 0.025 at any count (direct)"


def lp_floor(ctx) -> float:
    """The floor of the low-protection statement (0.10 or 0.25, one computation)."""
    return low_floor(ctx, H.REGISTER, OC, LP_HEAD, (0, 1))


def ratio_spread(ctx, Js) -> tuple:
    """The ratio of the rate with one unit outside the band at 0.075 to the nominal rate at the same n_eff, its
    smallest and largest value over the units outside the band and the n_eff of Js."""
    f = lp_floor(ctx)
    return spread(ratio(rate(ctx, ("one", u), f, ne, "pi05"), rate(ctx, "nominal", f, ne, "pi05"))
                  for u in units_where(ctx, f, False) for ne in neff_of(ctx, Js))


def _low_protection(reg):
    def hi(ctx):
        return design(ctx).high
    for Js, toks in (((5, 8), takes(LP_OUT, 3, "0.94", "0.95")), ((12,), takes(LP_OUT, 8, "0.93", "0.95")),
                     ((16,), takes(LP_OUT, 11, "0.88", "0.94"))):
        rng_fig(reg, f"e11.a.out.{_tag(Js)}", H.REGISTER, OC, LP_OUT, toks,
                lambda ctx, Js=Js: spread(one_unit(ctx, lp_floor(ctx), Js, False, "pi05")),
                **_role("one_cell", f"pi_min: one unit outside the band, {GROUPS[Js]}"))
    for end, j in (("min", 0), ("max", 1)):
        fig(reg, f"e11.a.out.ratio.{end}", H.REGISTER, OC, LP_OUT, take(LP_OUT, 7, "0.98"),
            lambda ctx, j=j: ratio_spread(ctx, (5, 8))[j], kind="about", resolution=Decimal("0.01"),
            note="P(app.assoc_m_pi_min = 0.05) with one unit outside the band at 0.075 / at nominal, per unit and "
                 "n_eff of J* = 5 and 8 (delta-method interval)")
    for Js, toks in (((5, 8), takes(LP_IN, 1, "0.75", "0.78")), ((12,), takes(LP_IN, 8, "0.72", "0.78")),
                     ((16,), takes(LP_IN, 11, "0.53", "0.77"))):
        rng_fig(reg, f"e11.a.in.{_tag(Js)}", H.REGISTER, OC, LP_IN, toks,
                lambda ctx, Js=Js: spread(one_unit(ctx, lp_floor(ctx), Js, True, "pi05")),
                **_role("one_cell", f"pi_min: one unit inside the band, {GROUPS[Js]}"))

    def in_5050(ctx, k):
        """The k-th unit inside the band at the pair of '(0.78 for a (0.50, 0.50) unit)'."""
        pair = tuple(_f(v) for v in ctx.numbers(H.REGISTER, OC, LP_IN)[6:8])
        us = units_where(ctx, lp_floor(ctx), True, pair)
        if len(us) != 2:
            raise ValueError(f"{len(us)} units inside the band at {pair}")
        return us[k]
    for k in range(2):
        for J in (5, 8):
            for i in range(3):
                fig(reg, f"e11.a.in5050.u{k}.j{J}.n{i}", H.REGISTER, OC, LP_IN, take(LP_IN, 5, "0.78"),
                    lambda ctx, k=k, J=J, i=i: rate(ctx, ("one", in_5050(ctx, k)), lp_floor(ctx),
                                                    design(ctx).neff[J][i], "pi05"),
                    **_role("one_cell", "pi_min: one unit inside the band, J* = 5 and 8"))
    for J, toks in ((12, takes(LP_50, 0, "0.18", "0.23")), (16, takes(LP_50, 3, "0.08", "0.20"))):
        rng_fig(reg, f"e11.a.out050.j{J}", H.REGISTER, OC, LP_50, toks,
                lambda ctx, J=J: spread(one_unit(ctx, hi(ctx), (J,), False, "pi05")),
                **_role("one_cell", f"pi_min, floor 0.50: one unit outside the band, J* = {J}"))
    for J, toks in ((12, takes(LP_50, 6, "0.06", "0.07")), (16, takes(LP_50, 8, "0.03", "0.06"))):
        rng_fig(reg, f"e11.a.in050.j{J}", H.REGISTER, OC, LP_50, toks,
                lambda ctx, J=J: spread(one_unit(ctx, hi(ctx), (J,), True, "pi05")), **_role("one_cell"))
    fig(reg, "e11.a.veto.any_count", H.REGISTER, OC, VETO, take(VETO, 1, "0.025"),
        lambda ctx: veto_largest(ctx.numbers(H.REGISTER, OC, VETO)[0], design(ctx).R), op="<=",
        note="the largest P(Bin(n, 0.075) >= x_min(n)) over n = 1, ..., R")
    # app.assoc_m_assessable

    def b_floor(ctx, high_floor=False):
        """The floors of the statement: 0.10 or 0.25 (one computation) and 0.50, which must be the floor 0.50."""
        f = low_floor(ctx, H.REGISTER, OC, LP_B, (12, 13))
        if _f(ctx.numbers(H.REGISTER, OC, LP_B)[14]) != design(ctx).high:
            raise ValueError("the statement names another floor than 0.50")
        return design(ctx).high if high_floor else f
    for Js, toks, g in (((5,), takes(LP_B, 2, "0.975", "0.99"), "J* = 5"),
                        ((8, 12), takes(LP_B, 5, "0.975", "0.99"), "J* = 8 and 12"),
                        ((16,), takes(LP_B, 9, "0.971", "0.99"), "J* = 16")):
        rng_fig(reg, f"e11.b.one.{_tag(Js)}", H.REGISTER, OC, LP_B, toks,
                lambda ctx, Js=Js: spread(one_unit(ctx, b_floor(ctx), Js, None, "true", "b")),
                **_role("one_cell", f"m_assessable: one unit, {g}"))
    rng_fig(reg, "e11.b.one050.j12j16", H.REGISTER, OC, LP_B, takes(LP_B, 15, "0.18", "0.32"),
            lambda ctx: spread(one_unit(ctx, b_floor(ctx, True), (12, 16), None, "true", "b")),
            **_role("one_cell", "m_assessable, floor 0.50: one unit, J* = 12 and 16"))
    rng_fig(reg, "e11.b.one050.nominal", H.REGISTER, OC, LP_B, takes(LP_B, 19, "0.28", "0.39"),
            lambda ctx: spread_rates(ctx, "nominal", b_floor(ctx, True), (12, 16), "true", "b"),
            note="the nominal comparator, over the n_eff of J* = 12 and 16")


# --- the figures of the entry that assoc.m_latent_rule quotes -------------------------
def _quotes(reg):
    def rule_floor(ctx):
        """'A floor <= 0.25': the candidate floors <= 0.25, which give the same units and thresholds."""
        dz = design(ctx)
        top = _f(ctx.numbers(RULE, None, RULE_LP)[13])
        fs = [c for c in M.CANDIDATES if c <= top + 1e-9]
        if {canonical(dz, f) for f in fs} != {dz.low[0]}:
            raise ValueError(f"the floors {fs} do not give the same units and thresholds")
        return dz.low[0]
    rows = ((takes(RULE_LP, 2, "0.94", "0.95"), "out",
             lambda ctx: spread(one_unit(ctx, rule_floor(ctx), (5,), False, "pi05")),
             _role("one_cell", "pi_min: one unit outside the band, J* = 5 and 8")),
            (takes(RULE_LP, 5, "0.75", "0.78"), "in",
             lambda ctx: spread(one_unit(ctx, rule_floor(ctx), (5,), True, "pi05")),
             _role("one_cell", "pi_min: one unit inside the band, J* = 5 and 8")),
            (takes(RULE_LP, 7, "0.975", "0.99"), "one_true",
             lambda ctx: spread(one_unit(ctx, rule_floor(ctx), (5,), None, "true", "b")),
             _role("one_cell", "m_assessable: one unit, J* = 5")),
            (takes(RULE_LP, 9, "0.96", "0.97"), "nominal",
             lambda ctx: spread_rates(ctx, "nominal", rule_floor(ctx), (5,), "pi05"), {}),
            (takes(RULE_LP, 11, "0.996", "0.997"), "nominal_true",
             lambda ctx: spread_rates(ctx, "nominal", rule_floor(ctx), (5,), "true", "b"), {}))
    for toks, name, rec, kw in rows:
        rng_fig(reg, f"e11.rule.{name}", RULE, None, RULE_LP, toks, rec,
                note="over the n_eff of J* = 5 (the planning range)", **kw)
