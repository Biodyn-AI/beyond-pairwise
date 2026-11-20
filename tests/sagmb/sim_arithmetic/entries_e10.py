"""Register entry 10 of sim.switch_register (assoc.reliability_floor_rule -> app.assoc_reliability_floor), with the
figures of the entry that assoc.reliability_floor_rule, register entries 11, 12 and 13, assoc.m_latent_rule and
assoc.partial_rule quote.

The entry states its figures at every value of J* (5, 8, 12 and 16, the outcome of entry 1): at the three n_eff of
each J* (|E4(5)| = 4,000 / 5,000 / 8,000, projected to E4 at J* as |E4(5)| |E1(J*)| / |E1(5)| and divided by the
design deff), and at n_eff 400.

Model.  The C4 operating-characteristic model of ``sagmb.sim.c4_model`` under its exact law (``c4_model.EXACT``: the
assessable shares integrated with each threshold as an integration limit) on its 39 units (``c4_model.floor_units``),
each group at the R that the entry's named cells state (:func:`design`).  The numbers of the law and of the rule that
the entry states (0.75, the truncation to [max(-0.5, rel - 7 SD), min(0.999, rel + 7 SD)], 1.1, B = 500, at most 25
excluded, the candidates, the bound 0.075 and the 95% level) are read from the entry and compared with the model's
constants, so that a restated key makes every figure that reads the design an 'error'; the noise factor a = 2.13 and
the design deff 8.3 are passed to the model as read.  The rates are those the entry states: nominal non-coverage 0.05
in every unit and claim rate 0.05 in the rho = 0.2 units of level >= 0.50 (0 elsewhere); a defect is 1.5 x nominal
non-coverage in the units a scenario names (claims nominal), or the claim rate 0.075 in every claim unit.  A figure
stated at a named n_eff ('at n_eff 482', 'at 237 / 297 / 475') reads that n_eff from its own anchor, which must be the
n_eff that the n_eff sentence states for its J* (the recomputation raises otherwise, an 'error'); a figure stated 'at
the three n_eff of each J*' takes them from that sentence.

Exact figures:

* the n_eff of each J* (|E4(5)| at the ends and the planning value of the stated range, projected with the |E1(J)| that
  the entry prints and divided by the deff, unrounded; the comparison rounds half up) and the ranges of n_eff per J*
  that the entry, register entries 11 and 12, assoc.reliability_floor_rule, assoc.m_latent_rule and assoc.partial_rule
  print; the smallest |E4(J*)| over the ranges (a bound and its value) and its bound against the fallback threshold 500
  ('is not reached'); the caps |E1(J*)| / deff (a bound and its value); the largest deff at which n_eff 2,400 is
  reachable at J* = 5 (a bound and its value); |E4(J*)| = 400 deff at n_eff 400 and its place against the planning
  ranges of |E4(J*)| (below their low ends at J* = 5, 8 and 12, inside the range at J* = 16);
* |E1(J)| at J = 5 / 8 / 12 / 16 (S1 values): n_pairs of the 'E1' rows of design_edge_sets.csv of the primary dataset
  of shared.datasets at the universe threshold of shared.universe_detection, read through
  ``sagmb.data.pinning.pinned_path`` once data/sagmb/tables/sim_design_inputs.csv exists (the SHA-256 that it lists
  checked against the bytes parsed) and directly from ``common.TABLES`` before; such a figure declares
  ``pinned_inputs`` exactly when that table exists at the registration, and a recomputation in the other state raises
  (an 'error' until the module is registered again);
* the units: their number (named and veto cells, the rule key), the arm-A units of levels 0.10-0.25 and of levels
  0.50-0.80, the units of each level, and the lowest level of arms F and H that is >= r (band (iii) of the rule key);
* the rel^ at which an equal pair passes the exclusion rule with probability 0.5 (:func:`exclusion_threshold`), its
  smallest and largest value over the n_eff of J* = 5, as an 'about' range at the unit of the last nonzero digit;
* the design-expected assessable count R s of a level-0.10 equal pair at its own level (s = ``c4_model.pair_share`` at
  the threshold 0.10, R of the arm-A (0.10, 0.10) units), its smallest and largest value over the n_eff of each J*;
* the veto probabilities P(Bin(n, p) >= x_min(n)) (x_min of ``c4_model.cp_tables``) at the n and p stated, and the
  largest at 1.5 x nominal over every count n = 1, ..., the largest R of a unit ('at any count').

Monte Carlo figures (``c4_model.sim_floor``).  One set of model draws per scenario and n_eff, shared by every figure
that reads it (``ctx.shared``: one seed label per scenario and n_eff, so that no two n_eff share a seed group), with the
draws that the entry states: 2,400,000 for the nominal figures at the n_eff it lists (the n_eff with four-decimal
figures), 300,000 for every other set.  A rate is the share of its draws (Clopper-Pearson interval, ``H.mc_rate``): a
candidate passes its criteria (i)-(v), P(floor = c), P(floor <= c), P(none) or P(the floor is above c or 'none').
Scenarios: nominal; the arm-H dependence bound (the (L, M) pair's events those of the (C, L) pair, Korn-Graubard pools,
``h_dep='full'``); 1.5 x nominal non-coverage in all units of level <= 0.15, in the level-0.10 units, in the arm-F and
arm-H units of level 0.25, in the arm-A units of level 0.25, in the arm-F units, in the arm-H (L, M) pairs of level 0.25
or in one unit of level 0.25 or 0.50; the claim rate 0.075 in every claim unit.  The level of the arm-H (L, M) pairs is
read from the protection paragraph ('arm-H pair (L, M) at level 0.25'), and a passage that names it again (the J* = 16
list, the rule key) must name the same level (:func:`hlm_level` raises otherwise, an 'error').  'One unit of level 0.25
or 0.50' ranges over all 24 such units through one representative of each class of units that the model treats alike
(:func:`one_unit_classes`: same arm, the two arm-H pairs alike under independence, same design reliabilities, R and
claim status; omega and a non-claim rho enter no share, pool or veto of the model).  A value printed for several J* ('at
J* = 5 and 8', 'at every J*') is one figure per n_eff; a range over n_eff, scenarios or units has as its endpoints the
results with the smallest and the largest estimate (both compared with a single printed value: the one-unit '0.97'); a
bound over several n_eff takes the result with the largest upper limit.  The stated 95% Monte Carlo intervals are
compared endpoint by endpoint with the Clopper-Pearson limits of the recomputation, each as a Monte Carlo figure with
the Monte Carlo error of its rate (the estimate's standard error, ``H.mc_normal``); a statement on such an interval
('both below 0.90', 'ends within Monte Carlo error of 0.90') is checked on the recomputation's own interval, and so is
the most likely nominal floor that the entry names in words (:func:`modal_floor`: the candidate with the largest P(floor
= c), its interval the candidates whose intervals of P(floor = c) reach its own).

Readings of the texts (each with the alternative not taken):

* 'arm-H pair (L, M) at level 0.25' (the one-arm-or-level defect, and the rule key's 'the arm-H pair (L, M) at level
  0.25'): the (L, M) pairs of the arm-H cells at rel 0.25, the two units of that level; not the (L, M) pairs of every
  arm-H cell (rel 0.25 and 0.50).
* 'one unit of level 0.25 or 0.50': each of the 24 units of these levels, the range over all of them; not a subset of
  representative units.
* 'every claim unit at TOST size 0.075': the claim rate 0.075 in the units with a nominal claim rate (the rho = 0.2
  units of level >= 0.50), 0 elsewhere as at nominal; not 0.075 in every rho = 0.2 unit.
* 'the exclusion count requires rel^ of about 0.14-0.19 for an equal pair' (J* = 5): the rel^ of both properties at
  which the union count passes (at most 25 of B = 500) with probability 0.5, over n_eff 482-964.
* 'at any count' (the per-unit veto): every count n = 1, ..., 1,000, the largest R of a unit.
* 'about 0.05 at J* = 16 (above)' (entry 11, the probability of a floor of 0.50): one 'about' figure at the unit of
  its last nonzero digit (0.01), the largest P(floor = 0.50 | nominal) over the n_eff of J* = 16, the first of the
  three values that the same entry prints 'above' (0.054 / 0.037 / 0.006 at n_eff 237 / 297 / 475); the text states
  no limit, so no bound.  Not one figure per n_eff (0.037 and 0.006 would not agree with 0.05), and not their range.
* 'both below 0.90 on the draws of the committed test of the F1 write, the second a boundary figure whose interval
  ends within Monte Carlo error of 0.90' (the intervals at n_eff 482): statements on the recomputation's own 95%
  intervals.  'Both below 0.90' is the bound '< 0.90' on candidate 0.15's pass rate and on P(floor <= 0.15), each on
  its whole interval.  'Ends within Monte Carlo error of 0.90' is read on the upper limit of the interval of
  P(floor <= 0.15): with the Monte Carlo error that the stated limits are compared with (1.96 standard errors of the
  rate, :func:`limits`) added, it reaches 0.90 (:func:`limit_reach`, the bound '>= 0.90').  Not statements on the
  printed intervals alone (whose endpoints are compared besides, each as a Monte Carlo figure), and not 'within Monte
  Carlo error' as within one standard error of the rate (the same outcome here).
* 'so that at n_eff 237 and 297 the floor is most likely 0.25 rather than 0.15' (the low-resolution statement at
  J* = 16) and 'at J* = 16, where the floor is mostly 0.25 at n_eff 237 and 297' (the protection paragraph): statements
  on the nominal floor at the two n_eff that each names (read from its anchor, the first two n_eff of J* = 16), the
  first that 0.25 is the more likely of the floors 0.15 and 0.25, the second that 0.25 is the most likely outcome of
  the rule, 'none' included (:func:`modal_floor`); not the first as the most likely outcome of all (the same outcome
  here), not 'mostly' as P(floor = 0.25) > 0.5 (the same outcome here), and not the floor under the one-arm-or-level
  defects whose P(floor <= 0.25) the second sentence gives.

Flags (sim.replicate_policy (D)).  Every per-candidate pass probability at nominal has the role 'nominal' (the entry's
'a candidate that passes with less than 0.90 at nominal'), in its low-resolution case where the entry lists one (per
J*: candidates 0.10, 0.50 and 0.80 over the whole range at every J*, candidate 0.15 at the low end of J* = 5, 8 and 12
and over the whole range of J* = 16, candidate 0.25 at the low end of J* = 12 and at n_eff 237 and 297 of J* = 16,
candidates 0.15 and 0.25 at n_eff 400), else in a case of its own; the ranges of the entry's low-protection statement
(one arm or level, one unit of level 0.25 or 0.50, per J*) and of the rule key's have the role 'one_cell'.  The floor
probabilities and the most likely floor, the arm-H dependence bound and the protection paragraph's figures have no
role.
"""
from __future__ import annotations

import functools
import hashlib
import io
import math
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import optimize, stats

from sagmb import common
from sagmb.data import pinning
from sagmb.sim import c4_model as M
from sim_arithmetic import harness as H

ENTRY = 10
OC = H.entry_field(ENTRY)
NAMED = H.entry_field(ENTRY, "named_cells")
VETO_CELLS = H.entry_field(ENTRY, "veto_cells")
TESTABILITY = H.entry_field(ENTRY, "testability")
CRITERION = H.entry_field(ENTRY, "criterion")
LIMITS = H.entry_field(ENTRY, "limits")
RULE = "assoc.reliability_floor_rule"
E11_OC = H.entry_field(11)
E12_OC = H.entry_field(12)
E13_OC = H.entry_field(13)
M_LATENT = "assoc.m_latent_rule"
PARTIAL = "assoc.partial_rule"
DATASETS = "shared.datasets"
UNIVERSE = "shared.universe_detection"
EDGE_SETS = "design_edge_sets.csv"
JS = (5, 8, 12, 16)

# anchors of the numbers read from the texts: the law and the rule (compared with the model's constants)
LAW_SPLIT = ("rel^ ~ N(rel, (0.75 (1 - rel^2))^2 / n_eff) truncated to [max(-0.5, rel - 7 SD), min(0.999, rel + "
             "7 SD)]")                                            # 0.75, 1, 2, 2, -0.5, 7, 0.999, 7
LAW_BOOT = "rel* ~ N(g(rel^), (1.1 (1 - g^2))^2 / n_eff), g(x) = x / (x + 2.13 (1 - x))"   # 1.1, 1, 2, 2, 2.13, 1
LAW_B = "exclusion on the union count over B = 500"
EXCLUSION = "n_relstar_any <= 25 (at most 25 of its B = 500 bootstrap replicates have rel*_X <= 0 or rel*_Y <= 0"
CANDIDATES = "candidate r in {0.10, 0.15, 0.25, 0.50, 0.80} passes when"
BOUND = "and pooled equivalence-claim rate over the rho = 0.2 units have upper limits <= 0.075"
LEVEL = "95% limits of shared.mc_interval on pooled assessable replicates"
# the design: the planning range, the S1 sizes, the n_eff per J*, the draws, the R per group, the rates
RANGE = "the planning range |E4(5)| = 4,000-8,000 at the design deff 8.3 (|E4(5)| = 5,000 the planning value)"
E1_SIZES = "(|E1(J)| = 12,638 / 12,597 / 11,290 / 6,222 at J = 5 / 8 / 12 / 16, S1 values"
NEFF = ("n_eff 482 / 602 / 964 at J* = 5, 480 / 600 / 961 at J* = 8, 431 / 538 / 861 at J* = 12 and 237 / 297 / 475 "
        "at J* = 16")
DRAWS = ("300,000 Monte Carlo draws of binomial counts per figure (2,400,000 for the nominal figures at n_eff 237, "
         "297, 400, 431, 475, 480 and 482, the n_eff with four-decimal figures")
N400 = ("at n_eff 400 (|E4(J*)| = 3,320; below the planning range at J* = 5, 8 and 12, inside it at J* = 16): "
        "P(floor <= 0.15) = 0.72, P(floor <= 0.25) = 0.97 (the same law, 2,400,000 draws)")
UNIT_R = (  # named-cells anchor, the arms it names, the slice of its levels and the index of its R
    ("the 19 arm-A boot cells with min(rel_X, rel_Y) in {0.10, 0.15, 0.25} (both omega) at R = 1,000", ("A",),
     slice(1, 4), -1),
    ("the 8 arm-A boot cells with min(rel_X, rel_Y) in {0.50, 0.80} at R = 500", ("A",), slice(1, 3), -1),
    ("the arm-F boot cells at (rel_X, rel_Y) = (0.25, 0.25) at R = 1,000", ("F",), slice(0, 1), -1),
    ("the arm-F boot cells at (0.50, 0.50) at R = 500", ("F",), slice(0, 1), -1),
    ("the arm-H boot cells at rel 0.25 (rel_X = rel_Y = 0.25) at R = 1,000", ("HCL", "HLM"), slice(0, 1), -1),
    ("the arm-H boot cells at rel 0.50 (rel_X = rel_Y = 0.50) at R = 500", ("HCL", "HLM"), slice(0, 1), -1),
)
NOMINAL = ("Nominal (non-coverage 0.05 in every unit; equivalence-claim rate 0.05 in the rho = 0.2 units of level >= "
           "0.50)")                                               # 0.05, 0.05, 0.2, 0.50
FACTOR = "Protection (1.5 x nominal)"
# the defect scenarios of the protection paragraph (their numbers are read from these anchors)
LOW15 = "all units of level <= 0.15:"
LVL10 = "all level-0.10 units:"
FH25 = "arms F and H at level 0.25:"
CLAIM = "every claim unit at TOST size 0.075:"
A25 = "arm-A level 0.25:"
HLM = "arm-H pair (L, M) at level 0.25:"


# ----------------------------------------------------------------------------- number tokens of the anchors
class Tok(NamedTuple):
    """A number token of an anchor: as printed, its ``occurrence`` among the anchor's equal tokens (None when the anchor
    holds it once) and the bound printed right before it ('<', '>', '<=' or '>=' and a space), or None."""
    printed: str
    occurrence: int | None
    op: str | None


def tokens(anchor: str) -> list[Tok]:
    """The number tokens of an anchor in order (``H.NUMBER``).  A signed token is refused (no figure of this entry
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
    """Token ``i`` of ``anchor``, which this table expects to be printed as ``printed`` (a check of the table itself:
    RegistrationError otherwise)."""
    t = tokens(anchor)
    if not (0 <= i < len(t)) or t[i].printed != printed:
        got = t[i].printed if 0 <= i < len(t) else "nothing"
        raise H.RegistrationError(f"token {i} of {anchor!r} is {got}, not {printed}")
    return t[i]


def takes(anchor: str, i: int, *printed: str) -> list[Tok]:
    """The tokens ``i``, ``i + 1``, ... of ``anchor``, expected as ``printed``."""
    return [take(anchor, i + k, p) for k, p in enumerate(printed)]


def about_resolution(printed) -> tuple:
    """The resolution of an 'about' figure: the unit of the last nonzero digit of each printed value ('about 0.14'
    -> 0.01), the convention of every 'about' figure of the entry modules."""
    ps = printed if isinstance(printed, tuple) else (printed,)
    return tuple(Decimal(1).scaleb(H.printed_value(p).normalize().as_tuple().exponent) for p in ps)


# ----------------------------------------------------------------------------- the design read from the texts
class Design(NamedTuple):
    units: tuple                 # the 39 FloorUnits at the R of the named cells
    a: float                     # the bootstrap noise factor of g
    deff: Decimal                # the design deff
    neff: dict                   # J* -> its three n_eff, as the n_eff sentence prints them
    n400: int                    # the n_eff outside the planning ranges at which the entry states figures
    draws: int                   # model draws per figure
    draws_hi: int                # ... for the nominal figures at the n_eff of hi
    hi: tuple                    # the n_eff of the four-decimal nominal figures
    p0: float                    # nominal non-coverage
    q0: float                    # nominal claim rate of a claim unit
    claim_rho: float             # the rho of the claim units ...
    claim_level: float           # ... and their smallest level
    factor: Decimal              # the defect factor 1.5


def _f(v) -> float:
    return float(Decimal(v))


def _check(name: str, stated, constant) -> None:
    if Fraction(str(stated)) != Fraction(str(constant)):
        raise ValueError(f"the entry states {name} = {stated}, c4_model has {constant}")


def design(ctx) -> Design:
    """The model's units, law and rates as the key texts state them; ValueError where the entry restates a number
    that c4_model holds as a constant, or where two of its statements of a number disagree."""
    split = ctx.numbers(H.REGISTER, OC, LAW_SPLIT)
    _check("0.75 (the SD factor of rel^)", split[0], M.C_SPLIT)
    _check("the lower end of the truncation", split[4], M.TRUNC_LOW)
    _check("the truncation width in SD", split[5], M.TRUNC_SD)
    _check("the upper end of the truncation", split[6], M.TRUNC_HIGH)
    _check("the truncation width in SD", split[7], M.TRUNC_SD)
    boot = ctx.numbers(H.REGISTER, OC, LAW_BOOT)
    _check("1.1 (the SD factor of rel*)", boot[0], M.C_BOOT)
    _check("B", ctx.numbers(H.REGISTER, OC, LAW_B)[0], M.B_BOOT)
    excl = ctx.numbers(H.REGISTER, TESTABILITY, EXCLUSION)
    _check("the largest excluded count", excl[0], M.MAX_EXCLUDED)
    _check("the largest excluded count", excl[1], M.MAX_EXCLUDED)
    _check("B", excl[2], M.B_BOOT)
    cands = tuple(_f(v) for v in ctx.numbers(H.REGISTER, CRITERION, CANDIDATES))
    if cands != M.CANDIDATES:
        raise ValueError(f"the entry states the candidates {cands}, c4_model has {M.CANDIDATES}")
    _check("the bound", ctx.numbers(H.REGISTER, CRITERION, BOUND)[-1], M.BOUND)
    _check("the level", ctx.numbers(H.REGISTER, LIMITS, LEVEL)[0] / 100, M.CP_LEVEL)
    units = M.floor_units()
    for anchor, arms, levels, r in UNIT_R:
        nums = ctx.numbers(H.REGISTER, NAMED, anchor)
        units = M.with_r(units, tuple(_f(v) for v in nums[levels]), int(nums[r]), arms)
    nf = ctx.numbers(H.REGISTER, OC, NEFF)
    neff = {int(nf[4 * i + 3]): tuple(int(v) for v in nf[4 * i:4 * i + 3]) for i in range(4)}
    if tuple(neff) != JS:
        raise ValueError(f"the n_eff sentence names J* = {tuple(neff)}")
    d = ctx.numbers(H.REGISTER, OC, DRAWS)
    n400 = ctx.numbers(H.REGISTER, OC, N400)
    if n400[-1] != d[1]:
        raise ValueError(f"the n_eff-400 figures state {n400[-1]} draws, the draws clause {d[1]}")
    nom = ctx.numbers(H.REGISTER, OC, NOMINAL)
    factors = {ctx.numbers(H.REGISTER, OC, a)[i] for a, i in ((FACTOR, 0), (LP58, 0), (LPU5, 2), (VETO_ANY, 0))}
    if len(factors) != 1:
        raise ValueError(f"the defect factor is stated as {sorted(factors)}")
    return Design(tuple(units), _f(ctx.numbers(H.REGISTER, OC, LAW_BOOT)[4]),
                  ctx.numbers(H.REGISTER, OC, RANGE)[3], neff, int(n400[0]), int(d[0]), int(d[1]),
                  tuple(int(v) for v in d[2:]), _f(nom[0]), _f(nom[1]), _f(nom[2]), _f(nom[3]), factors.pop())


def neff_at(ctx, J: int, i: int) -> int:
    """The i-th n_eff of J* as the n_eff sentence prints it."""
    return design(ctx).neff[J][i]


def stated(ctx, key: str, field: str | None, anchor: str, index: int, J: int | None, i: int | None = None) -> int:
    """The n_eff at which a figure is stated, the ``index``-th number of its anchor, which must be the i-th n_eff of J*
    in the n_eff sentence (n_eff 400 when J is None); ValueError otherwise."""
    v = ctx.numbers(key, field, anchor)[index]
    dz = design(ctx)
    want = dz.n400 if J is None else dz.neff[J][i]
    if v != want:
        where = "n_eff 400" if J is None else f"n_eff {i} of J* = {J}"
        raise ValueError(f"{key} states a figure at n_eff {v}, but the n_eff sentence gives {want} ({where})")
    return int(v)


# ----------------------------------------------------------------------------- rates and scenarios
def _flat(u, rate):
    return rate


def _defect(u, base, defect, select):
    return defect if select(u) else base


def _claims(u, rate, rho, level):
    return rate if (u.rho == rho and u.level >= level - 1e-9) else 0.0


def _selects(u, arms=None, levels=None, max_level=None):
    return ((arms is None or u.arm in arms) and (levels is None or any(abs(u.level - lv) < 1e-9 for lv in levels))
            and (max_level is None or u.level <= max_level + 1e-9))


def _is(u, unit):
    return tuple(u) == tuple(unit)


def _defect_rate(dz: Design) -> float:
    return float(dz.factor * Decimal(str(dz.p0)))


def hlm_level(ctx, key: str = H.REGISTER, field: str | None = OC, anchor: str = HLM, index: int = 0) -> float:
    """The level of the arm-H (L, M) pairs of the one-arm-or-level defect, as the protection paragraph states it ('arm-H
    pair (L, M) at level 0.25').  A passage that names the level again (the ``index``-th number of ``anchor``) must
    name the same one; ValueError otherwise."""
    level = ctx.numbers(H.REGISTER, OC, HLM)[0]
    v = ctx.numbers(key, field, anchor)[index]
    if v != level:
        raise ValueError(f"{key} names the arm-H pair (L, M) at level {v}, the protection paragraph at level {level}")
    return _f(level)


def scenario(ctx, name, dz: Design):
    """(label, p_fun, q_fun, h_dep) of a scenario: 'nominal', 'armh', 'claim075', a defect of the protection paragraph
    ('low15', 'lvl10', 'fh25', 'a25', 'armf', 'hlm') or ('one', unit)."""
    p0 = functools.partial(_flat, rate=dz.p0)
    q0 = functools.partial(_claims, rate=dz.q0, rho=dz.claim_rho, level=dz.claim_level)
    if name == "nominal":
        return "nominal", p0, q0, "indep"
    if name == "armh":
        return "armh", p0, q0, "full"
    if name == "claim075":
        rate = _f(ctx.numbers(H.REGISTER, OC, CLAIM)[0])
        return name, p0, functools.partial(_claims, rate=rate, rho=dz.claim_rho, level=dz.claim_level), "indep"
    if isinstance(name, tuple):
        u = name[1]
        sel = functools.partial(_is, unit=tuple(u))
        label = f"one.{u.arm}.x{u.rel_x!r}.y{u.rel_y!r}.rho{u.rho!r}.om{u.omega!r}"
    else:
        sel = {"low15": lambda: functools.partial(_selects, max_level=_f(ctx.numbers(H.REGISTER, OC, LOW15)[0])),
               "lvl10": lambda: functools.partial(_selects, levels=(_f(ctx.numbers(H.REGISTER, OC, LVL10)[0]),)),
               "fh25": lambda: functools.partial(_selects, arms=("F", "HCL", "HLM"),
                                                 levels=(_f(ctx.numbers(H.REGISTER, OC, FH25)[0]),)),
               "a25": lambda: functools.partial(_selects, arms=("A",),
                                                levels=(_f(ctx.numbers(H.REGISTER, OC, A25)[0]),)),
               "armf": lambda: functools.partial(_selects, arms=("F",)),
               "hlm": lambda: functools.partial(_selects, arms=("HLM",), levels=(hlm_level(ctx),))}[name]()
        label = name
    return label, functools.partial(_defect, base=dz.p0, defect=_defect_rate(dz), select=sel), q0, "indep"


def one_unit_classes(ctx, dz: Design) -> list:
    """One representative (the first in the model's order) of each class of the units of level 0.25 or 0.50 that the
    model treats alike: arm (the two arm-H pairs alike, independent under 'indep'), design reliabilities, R and whether
    the unit is a rho = 0.2 unit (whose counts enter the claim pools, with claims at level >= 0.50); omega and a rho
    other than 0.2 enter no share, pool or veto of ``c4_model.sim_floor``."""
    levels = [_f(v) for v in ctx.numbers(H.REGISTER, OC, LPU5)[:2]]
    reps = {}
    for u in dz.units:
        if any(abs(u.level - lv) < 1e-9 for lv in levels):
            key = ("H" if u.arm.startswith("H") else u.arm, u.rel_x, u.rel_y, u.R, u.rho == dz.claim_rho)
            reps.setdefault(key, u)
    return list(reps.values())


# ----------------------------------------------------------------------------- model draws
def floor_counts(rng, units, neff, p_fun, q_fun, draws, h_dep, a, deff) -> dict:
    """The counts of one set of model draws of entry 10: draws, per-candidate passes, floors per candidate, 'none'."""
    floors, pass_k = M.sim_floor(list(units), neff, p_fun, q_fun, rng, ndraw=draws, h_dep=h_dep, a=a, deff=deff)
    return {"n": int(floors.size), "pass": tuple(int(v) for v in pass_k.sum(0)),
            "floor": tuple(int(np.sum(floors == c)) for c in M.CANDIDATES), "none": int(np.isnan(floors).sum())}


def counts(ctx, name, neff: int) -> dict:
    """The shared draws of a scenario at n_eff (2,400,000 for the nominal figures at the listed n_eff)."""
    dz = design(ctx)
    label, p_fun, q_fun, h_dep = scenario(ctx, name, dz)
    draws = dz.draws_hi if (label == "nominal" and neff in dz.hi) else dz.draws
    fn = functools.partial(floor_counts, units=dz.units, neff=int(neff), p_fun=p_fun, q_fun=q_fun, draws=draws,
                           h_dep=h_dep, a=dz.a, deff=float(dz.deff))
    return ctx.shared(f"e10.{label}.n{int(neff)}", fn)


def events(c: dict, what: str, cand: float | None = None) -> int:
    """Draws of a set in which: 'pass' candidate ``cand`` passes; 'eq' the floor is ``cand``; 'le' it is <= ``cand``;
    'none' it is 'none'; 'above' it is above ``cand`` or 'none'."""
    if what == "none":
        return c["none"]
    i = M.CANDIDATES.index(cand)
    if what == "pass":
        return c["pass"][i]
    if what == "eq":
        return c["floor"][i]
    le = sum(c["floor"][:i + 1])
    if what == "le":
        return le
    if what == "above":
        return c["n"] - le
    raise ValueError(f"unknown event {what!r}")


def rate(ctx, name, neff: int, what: str, cand: float | None = None) -> H.MonteCarlo:
    c = counts(ctx, name, neff)
    return H.mc_rate(events(c, what, cand), c["n"])


def limits(ctx, name, neff: int, what: str, cand: float | None = None) -> tuple:
    """The 95% Clopper-Pearson limits of a rate, each a Monte Carlo figure with the Monte Carlo error of the rate."""
    r = rate(ctx, name, neff, what, cand)
    return H.mc_normal(r.lower, r.se, r.draws), H.mc_normal(r.upper, r.se, r.draws)


def limit_reach(ctx, name, neff: int, what: str, cand: float | None = None) -> H.MonteCarlo:
    """How far the upper limit of the 95% Clopper-Pearson interval of a rate reaches with its Monte Carlo error, as a
    statement on the recomputation's own interval reads it: the upper end of the limit taken as a Monte Carlo figure
    (:func:`limits`: the limit + 1.96 standard errors of the rate), a point with no further error around it.  An
    interval below a value 'ends within Monte Carlo error' of it when this point is at least the value."""
    up = limits(ctx, name, neff, what, cand)[1]
    return H.MonteCarlo(up.upper, up.upper, up.upper, up.draws, None,
                        "the upper limit of the recomputed Clopper-Pearson interval + 1.96 SE of its rate")


def modal_floor(ctx, neff: int, cands: tuple, none: bool = False) -> H.MonteCarlo:
    """The most likely nominal floor among the candidates ``cands`` at n_eff, a statement on the recomputation's own
    intervals: the candidate with the largest P(floor = c), its interval the candidates whose Clopper-Pearson interval
    of P(floor = c) reaches that candidate's own (a point when none does).  With ``none`` the outcome 'none' competes
    too.  ValueError when the interval of P(none) reaches that of the most likely floor, or when the candidates that
    reach it are not adjacent in ``cands`` (their interval would hold one that does not)."""
    cands = tuple(sorted(cands))
    c = counts(ctx, "nominal", neff)
    rs = [H.mc_rate(events(c, "eq", x), c["n"]) for x in cands]
    k = max(range(len(cands)), key=lambda i: rs[i].estimate)
    near = [i for i, r in enumerate(rs) if r.upper >= rs[k].lower]
    if none and H.mc_rate(events(c, "none"), c["n"]).upper >= rs[k].lower:
        raise ValueError(f"at n_eff {neff} the interval of P(none) reaches that of the most likely floor {cands[k]}")
    if near != list(range(near[0], near[-1] + 1)):
        raise ValueError(f"at n_eff {neff} the most likely floors {[cands[i] for i in near]} are not adjacent")
    return H.MonteCarlo(cands[k], cands[near[0]], cands[near[-1]], rs[k].draws, None,
                        "the most likely floor; interval: the candidates whose P(floor = c) intervals reach its own")


def spread(results) -> tuple:
    """The results with the smallest and the largest estimate (the endpoints of a stated range)."""
    rs = list(results)
    return min(rs, key=lambda r: r.estimate), max(rs, key=lambda r: r.estimate)


def largest_upper(results) -> H.MonteCarlo:
    """The result with the largest upper limit: a bound '<=' over several sets holds when it holds for this one."""
    return max(results, key=lambda r: r.upper)


def one_unit(ctx, neff: int, what: str, cand: float) -> list:
    """The rate in each class of ``one_unit_classes`` at 1.5 x nominal in its representative unit."""
    return [rate(ctx, ("one", u), neff, what, cand) for u in one_unit_classes(ctx, design(ctx))]


ARMS = ("a25", "armf", "hlm")                 # the one-arm-or-level defects of the low-protection statement


def arm_spread(ctx, J: int, cand: float) -> tuple:
    """The smallest and the largest P(floor <= cand) over the one-arm-or-level defects and the n_eff of J*."""
    return spread(rate(ctx, n, ne, "le", cand) for n in ARMS for ne in design(ctx).neff[J])


# ----------------------------------------------------------------------------- exact arithmetic
def e1_text(ctx) -> dict:
    """|E1(J)| as the entry prints it (the S1 values of its projection)."""
    nums = ctx.numbers(H.REGISTER, OC, E1_SIZES)
    return {int(j): Fraction(int(v)) for v, j in zip(nums[:4], nums[4:8])}


def e4_range(ctx) -> tuple:
    """|E4(5)| at the low end, the planning value and the high end of the stated range."""
    nums = ctx.numbers(H.REGISTER, OC, RANGE)
    return Fraction(int(nums[1])), Fraction(int(nums[5])), Fraction(int(nums[2]))


def deff(ctx) -> Fraction:
    return Fraction(str(design(ctx).deff))


def e4_projected(ctx, J: int, e4_5) -> Fraction:
    """|E4(J)| = |E4(5)| |E1(J)| / |E1(5)|, unrounded."""
    e1 = e1_text(ctx)
    return Fraction(e4_5) * e1[J] / e1[5]


def projected_neff(ctx, J: int, e4_5) -> Fraction:
    """n_eff = |E4(5)| |E1(J)| / |E1(5)| / deff, unrounded."""
    return e4_projected(ctx, J, e4_5) / deff(ctx)


def neff_range(ctx, J: int) -> tuple:
    lo, _, hi = e4_range(ctx)
    return projected_neff(ctx, J, lo), projected_neff(ctx, J, hi)


def e4_smallest(ctx) -> Fraction:
    """The smallest |E4(J*)| over the planning ranges of the four J*."""
    return min(e4_projected(ctx, J, e4_range(ctx)[0]) for J in JS)


def edge_sets(pinned: bool) -> pd.DataFrame:
    """design_edge_sets.csv, parsed from the bytes read: through ``pinning.pinned_path`` when the figure declared pinned
    inputs at its registration (and the SHA-256 that sim_design_inputs.csv lists checked against those bytes), else
    from ``common.TABLES``; ValueError when the pin table has been written or removed since the registration."""
    if pinning.table_path().exists() != pinned:
        raise ValueError(f"{pinning.TABLE_NAME} was {'removed' if pinned else 'written'} after the registration; "
                         "register the module again")
    key = f"{{TABLES}}/{EDGE_SETS}"
    raw = (pinning.pinned_path(key) if pinned else common.TABLES / EDGE_SETS).read_bytes()
    if pinned:
        listed = pinning.read_table().set_index("path").loc[key, "sha256"]
        got = hashlib.sha256(raw).hexdigest()
        if got != listed:
            raise pinning.PinMismatch(f"{key}: sha256 {got[:12]} != pinned {listed[:12]} ({pinning.TABLE_NAME}); the "
                                      "table changed while it was read")
    return pd.read_csv(io.BytesIO(raw))


def e1_table(ctx, J: int, pinned: bool) -> int:
    """n_pairs of the 'E1' row at J_min = J of the primary dataset (shared.datasets) at the universe threshold of
    shared.universe_detection."""
    t = edge_sets(pinned)
    dataset = next(d for d, role in ctx.texts[DATASETS].items() if role == "primary")
    r = t[(t.dataset == dataset) & (t.edge_set == "E1") & np.isclose(pd.to_numeric(t.j_min, errors="coerce"), J)
          & np.isclose(pd.to_numeric(t.universe_threshold, errors="coerce"), float(ctx.texts[UNIVERSE]))]
    if len(r) != 1:
        raise ValueError(f"{EDGE_SETS} has {len(r)} 'E1' rows of {dataset} at J = {J}")
    return int(r.n_pairs.iloc[0])


def exclusion_threshold(neff: float, a: float, ok: float = 0.5) -> float:
    """The rel^ x at which an equal pair passes the exclusion rule (at most 25 of the B = 500 bootstrap replicates with
    rel*_X <= 0 or rel*_Y <= 0) with probability ``ok``: P(rel* <= 0 | x) = Phi(-g(x) / SD(rel*)) in each property,
    independently, and P(Bin(500, the union rate) <= 25) by ``c4_model.exclusion_ok`` (increasing in x)."""
    def gap(x):
        g = M.attenuation(x, a)
        p0 = stats.norm.cdf(-g / (M.C_BOOT * (1 - g ** 2) / math.sqrt(neff)))
        return float(M.exclusion_ok(np.array([1 - (1 - p0) ** 2]))[0]) - ok
    return float(optimize.brentq(gap, 1e-4, 0.9, xtol=1e-12))


def own_level_count(ctx, neff: int) -> float:
    """The design-expected assessable count R s of a level-0.10 equal pair at its own level (R of its arm-A units)."""
    dz = design(ctx)
    lv = M.CANDIDATES[0]
    rs = {u.R for u in dz.units if u.arm == "A" and u.rel_x == u.rel_y == lv}
    if len(rs) != 1:
        raise ValueError(f"the arm-A equal pairs of level {lv} have R {sorted(rs)}")
    return rs.pop() * M.pair_share(lv, lv, lv, lv, neff, a=dz.a)


def veto_rate(n: int, p) -> float:
    """P(a unit of n assessable replicates at rate p vetoes) = P(Bin(n, p) >= x_min(n)) (the 60,000 tables)."""
    xmin = int(M.cp_tables().xmin[int(n)])
    return float(stats.binom.sf(xmin - 1, int(n), float(p)))


def veto_largest(ctx) -> float:
    """The largest veto probability at 1.5 x nominal over every count n = 1, ..., the largest R of a unit."""
    dz = design(ctx)
    nmax = max(u.R for u in dz.units)
    ns = np.arange(1, nmax + 1)
    xmin = M.cp_tables().xmin[1:nmax + 1]
    return float(np.max(stats.binom.sf(xmin - 1, ns, _defect_rate(dz))))


# ----------------------------------------------------------------------------- registration
def register(reg):
    _flags(reg)
    _sizes(reg)
    _units(reg)
    _nominal(reg)
    _floor(reg)
    _low_resolution(reg)
    _arm_h(reg)
    _protection(reg)
    _veto(reg)
    _low_protection(reg)
    _quotes(reg)


def _fig(reg, fid, key, field, anchor, tok, recompute, kind="monte_carlo", op=None, **kw):
    """Register a figure on token ``tok`` of ``anchor``: a bound when the text prints one before it (or ``op`` names
    the bound the text states in words), else ``kind``."""
    op = op or tok.op
    reg.figure(fid, key=key, field=field, anchor=anchor, printed=tok.printed, occurrence=tok.occurrence,
               kind="bound" if op else kind, op=op, recompute=recompute, **kw)


def _range(reg, fid, key, field, anchor, toks, recompute, kind="range", **kw):
    """Register a range (or an 'about' range) on two tokens."""
    reg.figure(fid, key=key, field=field, anchor=anchor, printed=tuple(t.printed for t in toks),
               occurrence=tuple(t.occurrence for t in toks), kind=kind, recompute=recompute, **kw)


# --- flags (sim.replicate_policy (D)) ----------------------------------------
LR5 = ("J* = 5 (n_eff 482-964): candidates 0.10 (the exclusion count requires rel^ of about 0.14-0.19 for an equal "
       "pair), 0.50 and 0.80")
LR5_LOW = ("and candidate 0.15 at the low end of that range (at n_eff 482 it passes with 0.8966 and P(floor <= 0.15) "
           "= 0.8998, 95% Monte Carlo intervals 0.8962-0.8970 and 0.8995-0.9002, both below 0.90 on the draws of the "
           "committed test of the F1 write, the second a boundary figure whose interval ends within Monte Carlo error "
           "of 0.90; 0.97 and 0.98 at the planning value n_eff 602)")
LR8 = "J* = 8 (n_eff 480-961): the same candidates"
LR8_LOW = ("with candidate 0.15 at the low end (at n_eff 480 it passes with 0.8933 and P(floor <= 0.15) = 0.8967, 95% "
           "Monte Carlo intervals 0.8930-0.8937 and 0.8963-0.8971)")
LR12 = "J* = 12 (n_eff 431-861): candidates 0.10 (0.06-0.52), 0.50 and 0.80"
LR12_LOW = ("and at the low end candidates 0.15 and 0.25 (at n_eff 431 they pass with 0.7996 and 0.8989, 95% Monte "
            "Carlo interval of the second 0.8986-0.8993, and P(floor <= 0.15) = 0.8045)")
LR16 = ("J* = 16 (n_eff 237-475): candidates 0.10, 0.15 (0.21 / 0.38 / 0.89 at n_eff 237 / 297 / 475), 0.50 and 0.80 "
        "over the whole range")
LR16_LOW = "and candidate 0.25 at n_eff 237 and 297 (0.8694 and 0.8842; 0.9081 at 475)"
LR16_MODE = "so that at n_eff 237 and 297 the floor is most likely 0.25 rather than 0.15"
LR16_END = "the rule ends above 0.25 (in 0.50, 0.80 or 'none') with 0.11 at n_eff 237"
LR400 = "At n_eff 400 (|E4(J*)| = 3,320) candidates 0.15 and 0.25 pass with less than 0.90 (0.7174 and 0.8933)"
LR_WHOLE = {5: LR5, 8: LR8, 12: LR12, 16: LR16}
LP58 = ("a defect at 1.5 x nominal confined to one arm or level above the chosen floor licenses floor <= 0.15 with "
        "0.77-0.95 at J* = 5 and 8")
LP12 = "0.69-0.94 at J* = 12"
LP16 = "0.10-0.82 at J* = 16 (above; floor <= 0.25 at J* = 16: 0.20-0.91)"
LPU5 = ("one unit of level 0.25 or 0.50 at 1.5 x nominal licenses floor <= 0.15 with 0.88-0.89 / 0.95-0.96 / 0.97 at "
        "n_eff 482 / 602 / 964 (nominal 0.90 / 0.98 / 0.994, as above)")
LPU8 = "0.87-0.88 / 0.95-0.96 / 0.97 at 480 / 600 / 961 (nominal 0.90 / 0.97 / 0.994)"
LPU12 = "0.78-0.79 / 0.93-0.94 / 0.97 at 431 / 538 / 861 (nominal 0.80 / 0.95 / 0.991)"
LPU16 = ("0.18-0.21 / 0.37-0.38 / 0.87-0.88 at 237 / 297 / 475 (nominal 0.21 / 0.38 / 0.89; floor <= 0.25: 0.66-0.89 / "
         "0.76-0.92 / 0.95-0.98, nominal 0.89 / 0.93 / 0.99)")
LP_ARM = {5: LP58, 8: LP58, 12: LP12, 16: LP16}
LP_UNIT = {5: LPU5, 8: LPU8, 12: LPU12, 16: LPU16}
VETO_ANY = "the per-unit veto fires at 1.5 x nominal with at most 0.025 at any count (direct, exact binomial)"


def lr_case(J: int | None, i: int | None, cand: float) -> str | None:
    """The low-resolution case of candidate ``cand`` at the i-th n_eff of J* (J None: n_eff 400), None if the entry
    lists none."""
    if J is None:
        return f"n_eff 400: candidate {cand:.2f}" if cand in (0.15, 0.25) else None
    if cand in (0.10, 0.50, 0.80) or (J == 16 and cand == 0.15):
        return f"J* = {J}: candidate {cand:.2f}"
    if (cand == 0.15 and J in (5, 8, 12) and i == 0) or (cand == 0.25 and J == 12 and i == 0):
        return f"J* = {J}: candidate {cand:.2f} at the low end"
    if cand == 0.25 and J == 16 and i in (0, 1):
        return "J* = 16: candidate 0.25 at n_eff 237 and 297"
    return None


def _flags(reg):
    lr = {}
    for J, whole in LR_WHOLE.items():
        for cand in (0.10, 0.50, 0.80) + ((0.15,) if J == 16 else ()):
            lr[f"J* = {J}: candidate {cand:.2f}"] = whole
    for J, low in ((5, LR5_LOW), (8, LR8_LOW), (12, LR12_LOW)):
        lr[f"J* = {J}: candidate 0.15 at the low end"] = low
    lr["J* = 12: candidate 0.25 at the low end"] = LR12_LOW
    lr["J* = 16: candidate 0.25 at n_eff 237 and 297"] = LR16_LOW
    lr["n_eff 400: candidate 0.15"] = LR400
    lr["n_eff 400: candidate 0.25"] = LR400
    lp = {f"J* = {J}: one arm or level": a for J, a in LP_ARM.items()}
    lp.update({f"J* = {J}: one unit": a for J, a in LP_UNIT.items()})
    reg.flags(ENTRY, low_resolution=lr, low_protection=lp)


def _nominal_role(J, i, cand) -> dict:
    case = lr_case(J, i, cand)
    return dict(entry=ENTRY, role="nominal", **({"case": case} if case else {}))


def _one_cell(J, kind) -> dict:
    return dict(entry=ENTRY, role="one_cell", case=f"J* = {J}: {kind}")


# --- sizes -------------------------------------------------------------------
NEFF_PRINTED = {5: ("482", "602", "964"), 8: ("480", "600", "961"), 12: ("431", "538", "861"),
                16: ("237", "297", "475")}
NEFF_RANGE = {5: "J* = 5 (n_eff 482-964)", 8: "J* = 8 (n_eff 480-961)", 12: "J* = 12 (n_eff 431-861)",
              16: "J* = 16 (n_eff 237-475)"}
E4_MIN = "At these sizes |E4(J*)| >= 1,969"
FALLBACK = "so the J = 5 fallback of sim.assoc_structure (|E4(J*)| < 500) is not reached"
CAPS = "caps n_eff at 1,523 / 1,518 / 1,360 / 750 at J* = 5 / 8 / 12 / 16 at that deff"
REACH = "at J* = 5 n_eff 2,400 is reachable only at a deff <= 5.3"


def _sizes(reg):
    for i, J in enumerate(JS):
        for k, tok in enumerate(takes(NEFF, 4 * i, *NEFF_PRINTED[J])):
            _fig(reg, f"e10.neff.j{J}.n{k}", H.REGISTER, OC, NEFF, tok,
                 lambda ctx, J=J, k=k: projected_neff(ctx, J, e4_range(ctx)[k]), kind="exact",
                 note="|E4(5)| at the low end, the planning value and the high end of the stated range")
        _range(reg, f"e10.neff.j{J}.range", H.REGISTER, OC, NEFF_RANGE[J],
               takes(NEFF_RANGE[J], 1, NEFF_PRINTED[J][0], NEFF_PRINTED[J][2]), lambda ctx, J=J: neff_range(ctx, J))
    reg.figure("e10.e4_min", key=H.REGISTER, field=OC, anchor=E4_MIN, printed="1,969", kind="bound", op=">=",
               recompute=e4_smallest)
    reg.figure("e10.e4_min.value", key=H.REGISTER, field=OC, anchor=E4_MIN, printed="1,969", kind="exact",
               recompute=e4_smallest, note="the smallest |E4(J*)| over the planning ranges")
    _fig(reg, "e10.e4_min.fallback", H.REGISTER, OC, FALLBACK, take(FALLBACK, 1, "500"), e4_smallest, op=">=",
         note="'is not reached': the smallest |E4(J*)| over the planning ranges is not below 500")
    for i, J in enumerate(JS):
        tok = take(CAPS, i, ("1,523", "1,518", "1,360", "750")[i])

        def cap(ctx, J=J):
            return e1_text(ctx)[J] / deff(ctx)
        _fig(reg, f"e10.cap.j{J}", H.REGISTER, OC, CAPS, tok, cap, kind="exact",
             note="|E1(J*)| / deff, the largest n_eff with |E4(J*)| <= |E1(J*)|")
        _fig(reg, f"e10.cap.j{J}.bound", H.REGISTER, OC, CAPS, tok, cap, op="<=")

    def reach(ctx):
        return e1_text(ctx)[5] / Fraction(int(ctx.numbers(H.REGISTER, OC, REACH)[1]))
    reg.figure("e10.reach_deff", key=H.REGISTER, field=OC, anchor=REACH, printed="5.3", kind="bound", op="<=",
               recompute=reach)
    reg.figure("e10.reach_deff.value", key=H.REGISTER, field=OC, anchor=REACH, printed="5.3", kind="exact",
               recompute=reach, note="|E1(5)| / 2,400, the largest deff at which n_eff 2,400 is reachable at J* = 5")
    for fid, anchor in (("e10.e4_400", N400), ("e10.e4_400.low_resolution", LR400)):
        reg.figure(fid, key=H.REGISTER, field=OC, anchor=anchor, printed="3,320", kind="exact",
                   recompute=lambda ctx, a=anchor: Fraction(int(ctx.numbers(H.REGISTER, OC, a)[0])) * deff(ctx),
                   note="|E4(J*)| = n_eff x deff")
    tok = take(N400, 1, "3,320")
    for J in (5, 8, 12):
        _fig(reg, f"e10.e4_400.below.j{J}", H.REGISTER, OC, N400, tok,
             lambda ctx, J=J: e4_projected(ctx, J, e4_range(ctx)[0]), op=">",
             note="'below the planning range': the low end of the range of |E4(J*)| exceeds 3,320")
    _fig(reg, "e10.e4_400.inside.j16.low", H.REGISTER, OC, N400, tok,
         lambda ctx: e4_projected(ctx, 16, e4_range(ctx)[0]), op="<=",
         note="'inside it at J* = 16': the low end of the range of |E4(16)| is at most 3,320")
    _fig(reg, "e10.e4_400.inside.j16.high", H.REGISTER, OC, N400, tok,
         lambda ctx: e4_projected(ctx, 16, e4_range(ctx)[2]), op=">=",
         note="'inside it at J* = 16': the high end of the range of |E4(16)| is at least 3,320")
    pinned = pinning.table_path().exists()
    for J, tok in zip(JS, takes(E1_SIZES, 0, "12,638", "12,597", "11,290", "6,222")):
        _fig(reg, f"e10.e1.j{J}", H.REGISTER, OC, E1_SIZES, tok, lambda ctx, J=J: e1_table(ctx, J, pinned),
             kind="exact", pinned_inputs=pinned,
             note="n_pairs of the 'E1' row of design_edge_sets.csv (primary dataset, universe threshold)")


# --- units -------------------------------------------------------------------
UNITS_39 = ("on the main structure of sim.assoc_structure (E4 at J*, or at J = 5 when |E4(J*)| < 500; "
            "sim.design_inputs): 39 units")
LEVEL_COUNTS = "with 7, 5, 13, 11 and 3 units at 0.10, 0.15, 0.25, 0.50 and 0.80"
RULE_39 = "an arm-H cell counting once per pair ((C, L) and (L, M)); 39 units"
BAND_III = "(0.25 for r <= 0.25, 0.50 for r = 0.50)"


def _units(reg):
    def n_units(ctx):
        return len(design(ctx).units)
    reg.figure("e10.units", key=H.REGISTER, field=NAMED, anchor=UNITS_39, printed="39", kind="exact",
               recompute=n_units)
    reg.figure("e10.units.veto", key=H.REGISTER, field=VETO_CELLS, anchor="the same 39 units", printed="39",
               kind="exact", recompute=n_units)
    reg.figure("e10.rule.units", key=RULE, anchor=RULE_39, printed="39", kind="exact", recompute=n_units)
    for i, (anchor, _, levels, _) in enumerate(UNIT_R[:2]):
        def n_arm_a(ctx, anchor=anchor, levels=levels):
            lv = [_f(v) for v in ctx.numbers(H.REGISTER, NAMED, anchor)[levels]]
            return sum(1 for u in design(ctx).units if u.arm == "A" and any(abs(u.level - x) < 1e-9 for x in lv))
        reg.figure(f"e10.units.arm_a.{i}", key=H.REGISTER, field=NAMED, anchor=anchor,
                   printed=take(anchor, 0, ("19", "8")[i]).printed, kind="exact", recompute=n_arm_a)
    for k, tok in enumerate(takes(LEVEL_COUNTS, 0, "7", "5", "13", "11", "3")):
        def by_level(ctx, k=k):
            lv = _f(ctx.numbers(H.REGISTER, NAMED, LEVEL_COUNTS)[5 + k])
            return sum(1 for u in design(ctx).units if abs(u.level - lv) < 1e-9)
        _fig(reg, f"e10.units.level.{k}", H.REGISTER, NAMED, LEVEL_COUNTS, tok, by_level, kind="exact")

    def band(ctx, rs):
        """The lowest level of the arm-F and arm-H units that is >= r, one value for every r of ``rs``."""
        levels = sorted({u.level for u in design(ctx).units if u.arm != "A"})
        got = {min(lv for lv in levels if lv >= r - 1e-9) for r in rs}
        if len(got) != 1:
            raise ValueError(f"the lowest arm-F/H levels >= r differ over r in {rs}: {sorted(got)}")
        return Fraction(str(got.pop()))
    _fig(reg, "e10.rule.band_iii.low", RULE, None, BAND_III, take(BAND_III, 0, "0.25"),
         lambda ctx: band(ctx, [c for c in M.CANDIDATES if c <= 0.25 + 1e-9]), kind="exact")
    _fig(reg, "e10.rule.band_iii.050", RULE, None, BAND_III, take(BAND_III, 2, "0.50"),
         lambda ctx: band(ctx, [0.50]), kind="exact")


# --- nominal: per-candidate pass probabilities --------------------------------
PASS = {  # (J*, i): the anchor and its figures at r = 0.10 / 0.15 / 0.25 / 0.50 / 0.80; its last number is the n_eff
    (5, 0): ("0.09 / 0.90 / 0.91 / 0.50 / 0.06 at n_eff 482", ("0.09", "0.90", "0.91", "0.50", "0.06")),
    (5, 1): ("0.19 / 0.97 / 0.94 / 0.50 / 0.06 at 602", ("0.19", "0.97", "0.94", "0.50", "0.06")),
    (5, 2): ("0.68 / 0.99 / 0.98 / 0.50 / 0.06 at 964", ("0.68", "0.99", "0.98", "0.50", "0.06")),
    (8, 0): ("0.09 / 0.89 / 0.91 / 0.50 / 0.06 at n_eff 480", ("0.09", "0.89", "0.91", "0.50", "0.06")),
    (8, 1): ("0.18 / 0.97 / 0.94 / 0.50 / 0.06 at 600", ("0.18", "0.97", "0.94", "0.50", "0.06")),
    (8, 2): ("0.67 / 0.99 / 0.98 / 0.50 / 0.06 at 961", ("0.67", "0.99", "0.98", "0.50", "0.06")),
    (12, 0): ("0.06 / 0.80 / 0.90 / 0.50 / 0.06 at n_eff 431", ("0.06", "0.80", "0.90", "0.50", "0.06")),
    (12, 1): ("0.13 / 0.95 / 0.92 / 0.50 / 0.06 at 538", ("0.13", "0.95", "0.92", "0.50", "0.06")),
    (12, 2): ("0.52 / 0.99 / 0.97 / 0.50 / 0.06 at 861", ("0.52", "0.99", "0.97", "0.50", "0.06")),
    (16, 0): ("< 0.001 / 0.21 / 0.87 / 0.50 / 0.06 at n_eff 237", ("0.001", "0.21", "0.87", "0.50", "0.06")),
    (16, 1): ("< 0.001 / 0.38 / 0.88 / 0.50 / 0.06 at 297", ("0.001", "0.38", "0.88", "0.50", "0.06")),
    (16, 2): ("0.09 / 0.89 / 0.91 / 0.50 / 0.06 at 475", ("0.09", "0.89", "0.91", "0.50", "0.06")),
}


def _nominal(reg):
    for (J, i), (anchor, printed) in PASS.items():
        for k, (cand, tok) in enumerate(zip(M.CANDIDATES, takes(anchor, 0, *printed))):
            _fig(reg, f"e10.nominal.j{J}.n{i}.pass{k}", H.REGISTER, OC, anchor, tok,
                 lambda ctx, J=J, i=i, c=cand, a=anchor: rate(ctx, "nominal", stated(ctx, H.REGISTER, OC, a, -1, J, i),
                                                              "pass", c),
                 **_nominal_role(J, i, cand))


# --- nominal: the floor --------------------------------------------------------
FLOOR = {
    5: ("P(floor = 0.10) = 0.09 / 0.19 / 0.68, P(floor <= 0.15) = 0.90 / 0.98 / 0.994, P(floor <= 0.25) = 0.988 / "
        "0.998 / > 0.999, P(floor = 0.50) = 0.006 / 0.001 / < 0.001, P(none) = 0.006 / 0.001 / < 0.001",
        (("0.09", "0.19", "0.68"), ("0.90", "0.98", "0.994"), ("0.988", "0.998", "0.999"),
         ("0.006", "0.001", "0.001"), ("0.006", "0.001", "0.001"))),
    8: ("P(floor = 0.10) = 0.09 / 0.18 / 0.67, P(floor <= 0.15) = 0.90 / 0.97 / 0.994, P(floor <= 0.25) = 0.988 / "
        "0.998 / > 0.999, P(floor = 0.50) = 0.006 / 0.001 / < 0.001, P(none) = 0.006 / 0.001 / < 0.001",
        (("0.09", "0.18", "0.67"), ("0.90", "0.97", "0.994"), ("0.988", "0.998", "0.999"),
         ("0.006", "0.001", "0.001"), ("0.006", "0.001", "0.001"))),
    12: ("P(floor = 0.10) = 0.06 / 0.13 / 0.52, P(floor <= 0.15) = 0.80 / 0.95 / 0.991, P(floor <= 0.25) = 0.977 / "
         "0.995 / > 0.999, P(floor = 0.50) = 0.011 / 0.003 / < 0.001, P(none) = 0.011 / 0.003 / < 0.001",
         (("0.06", "0.13", "0.52"), ("0.80", "0.95", "0.991"), ("0.977", "0.995", "0.999"),
          ("0.011", "0.003", "0.001"), ("0.011", "0.003", "0.001"))),
    16: ("P(floor = 0.10): < 0.001 / < 0.001 / 0.09, P(floor <= 0.15) = 0.21 / 0.38 / 0.89, P(floor <= 0.25) = 0.892 / "
         "0.925 / 0.987, P(floor = 0.50) = 0.054 / 0.037 / 0.006, P(none) = 0.051 / 0.035 / 0.006",
         (("0.001", "0.001", "0.09"), ("0.21", "0.38", "0.89"), ("0.892", "0.925", "0.987"),
          ("0.054", "0.037", "0.006"), ("0.051", "0.035", "0.006"))),
}
FLOOR_QUANTITIES = (("eq010", "eq", 0.10), ("le015", "le", 0.15), ("le025", "le", 0.25), ("eq050", "eq", 0.50),
                    ("none", "none", None))


def _floor(reg):
    for J, (anchor, printed) in FLOOR.items():
        # each quantity: its marker's number (0.10, 0.15, 0.25, 0.50 or none), then its three figures
        start = 0
        for (name, what, cand), values in zip(FLOOR_QUANTITIES, printed):
            start += 0 if what == "none" else 1
            for i, tok in enumerate(takes(anchor, start, *values)):
                _fig(reg, f"e10.floor.j{J}.n{i}.{name}", H.REGISTER, OC, anchor, tok,
                     lambda ctx, J=J, i=i, w=what, c=cand: rate(ctx, "nominal", neff_at(ctx, J, i), w, c))
            start += 3
    for name, what, cand, tok in (("le015", "le", 0.15, take(N400, 7, "0.72")),
                                  ("le025", "le", 0.25, take(N400, 9, "0.97"))):
        _fig(reg, f"e10.floor.n400.{name}", H.REGISTER, OC, N400, tok,
             lambda ctx, w=what, c=cand: rate(ctx, "nominal", stated(ctx, H.REGISTER, OC, N400, 0, None), w, c))


# --- the low-resolution statement ------------------------------------------------
def _low_resolution(reg):
    # the exclusion threshold of an equal pair over the n_eff of J* = 5 ('about 0.14-0.19')
    def thresholds(ctx):
        dz = design(ctx)
        xs = sorted(exclusion_threshold(ne, dz.a) for ne in dz.neff[5])
        return xs[0], xs[-1]
    toks = takes(LR5, 4, "0.14", "0.19")
    _range(reg, "e10.lowres.j5.exclusion_threshold", H.REGISTER, OC, LR5, toks, thresholds, kind="about",
           resolution=about_resolution(tuple(t.printed for t in toks)),
           note="the rel^ at which an equal pair passes the exclusion rule with probability 0.5, over n_eff 482-964")
    # the low ends of J* = 5 and 8: candidate 0.15, P(floor <= 0.15) and their stated intervals
    note = "the 95% Clopper-Pearson limits of the recomputation, each with the Monte Carlo error of its rate"
    for J, anchor, values in ((5, LR5_LOW, ("0.8966", "0.8998", "0.8962", "0.8970", "0.8995", "0.9002")),
                              (8, LR8_LOW, ("0.8933", "0.8967", "0.8930", "0.8937", "0.8963", "0.8971"))):
        at = lambda ctx, J=J, a=anchor: stated(ctx, H.REGISTER, OC, a, 1, J, 0)  # noqa: E731
        _fig(reg, f"e10.lowres.j{J}.pass015", H.REGISTER, OC, anchor, take(anchor, 2, values[0]),
             lambda ctx, at=at: rate(ctx, "nominal", at(ctx), "pass", 0.15), **_nominal_role(J, 0, 0.15))
        _fig(reg, f"e10.lowres.j{J}.le015", H.REGISTER, OC, anchor, take(anchor, 4, values[1]),
             lambda ctx, at=at: rate(ctx, "nominal", at(ctx), "le", 0.15))
        _range(reg, f"e10.lowres.j{J}.pass015.interval", H.REGISTER, OC, anchor, takes(anchor, 6, *values[2:4]),
               lambda ctx, at=at: limits(ctx, "nominal", at(ctx), "pass", 0.15), note=note)
        _range(reg, f"e10.lowres.j{J}.le015.interval", H.REGISTER, OC, anchor, takes(anchor, 8, *values[4:6]),
               lambda ctx, at=at: limits(ctx, "nominal", at(ctx), "le", 0.15), note=note)
    j5 = lambda ctx: stated(ctx, H.REGISTER, OC, LR5_LOW, 1, 5, 0)  # noqa: E731
    # 'both below 0.90': the whole recomputed 95% interval of candidate 0.15's pass rate and of P(floor <= 0.15) (the
    # second with no role, as the other P(floor <= 0.15) figures)
    below = take(LR5_LOW, 10, "0.90")
    _fig(reg, "e10.lowres.j5.first_below", H.REGISTER, OC, LR5_LOW, below,
         lambda ctx: rate(ctx, "nominal", j5(ctx), "pass", 0.15), op="<",
         note="'both below 0.90', the first: the whole interval of candidate 0.15's pass rate",
         **_nominal_role(5, 0, 0.15))
    _fig(reg, "e10.lowres.j5.second_below", H.REGISTER, OC, LR5_LOW, below,
         lambda ctx: rate(ctx, "nominal", j5(ctx), "le", 0.15), op="<",
         note="'both below 0.90', the second: the whole interval of P(floor <= 0.15) at n_eff 482")
    # 'the second a boundary figure whose interval ends within Monte Carlo error of 0.90'
    _fig(reg, "e10.lowres.j5.second_within_error", H.REGISTER, OC, LR5_LOW, take(LR5_LOW, 11, "0.90"),
         lambda ctx: limit_reach(ctx, "nominal", j5(ctx), "le", 0.15), op=">=",
         note="'ends within Monte Carlo error of 0.90': the upper limit of the recomputed 95% interval of "
              "P(floor <= 0.15) at n_eff 482, with 1.96 standard errors of the rate added, reaches 0.90")
    n602 = lambda ctx: stated(ctx, H.REGISTER, OC, LR5_LOW, 14, 5, 1)  # noqa: E731
    _fig(reg, "e10.lowres.j5.n602.pass015", H.REGISTER, OC, LR5_LOW, take(LR5_LOW, 12, "0.97"),
         lambda ctx: rate(ctx, "nominal", n602(ctx), "pass", 0.15), **_nominal_role(5, 1, 0.15))
    _fig(reg, "e10.lowres.j5.n602.le015", H.REGISTER, OC, LR5_LOW, take(LR5_LOW, 13, "0.98"),
         lambda ctx: rate(ctx, "nominal", n602(ctx), "le", 0.15))
    # J* = 12: candidate 0.10 over the range, candidates 0.15 and 0.25 at n_eff 431
    _range(reg, "e10.lowres.j12.pass010", H.REGISTER, OC, LR12, takes(LR12, 4, "0.06", "0.52"),
           lambda ctx: spread(rate(ctx, "nominal", ne, "pass", 0.10) for ne in design(ctx).neff[12]),
           entry=ENTRY, role="nominal", case=lr_case(12, 0, 0.10))
    n431 = lambda ctx: stated(ctx, H.REGISTER, OC, LR12_LOW, 2, 12, 0)  # noqa: E731
    for k, (cand, tok) in enumerate(zip((0.15, 0.25), takes(LR12_LOW, 3, "0.7996", "0.8989"))):
        _fig(reg, f"e10.lowres.j12.pass{('015', '025')[k]}", H.REGISTER, OC, LR12_LOW, tok,
             lambda ctx, c=cand: rate(ctx, "nominal", n431(ctx), "pass", c), **_nominal_role(12, 0, cand))
    _range(reg, "e10.lowres.j12.pass025.interval", H.REGISTER, OC, LR12_LOW, takes(LR12_LOW, 6, "0.8986", "0.8993"),
           lambda ctx: limits(ctx, "nominal", n431(ctx), "pass", 0.25), note=note)
    _fig(reg, "e10.lowres.j12.le015", H.REGISTER, OC, LR12_LOW, take(LR12_LOW, 9, "0.8045"),
         lambda ctx: rate(ctx, "nominal", n431(ctx), "le", 0.15))
    # J* = 16: candidate 0.15 over the range, candidate 0.25 at each n_eff, the most likely floor, the end above 0.25
    for i, tok in enumerate(takes(LR16, 5, "0.21", "0.38", "0.89")):
        _fig(reg, f"e10.lowres.j16.n{i}.pass015", H.REGISTER, OC, LR16, tok,
             lambda ctx, i=i: rate(ctx, "nominal", stated(ctx, H.REGISTER, OC, LR16, 8 + i, 16, i), "pass", 0.15),
             **_nominal_role(16, i, 0.15))
    for i, (index, tok) in enumerate(zip((1, 2, 6), takes(LR16_LOW, 3, "0.8694", "0.8842", "0.9081"))):
        _fig(reg, f"e10.lowres.j16.n{i}.pass025", H.REGISTER, OC, LR16_LOW, tok,
             lambda ctx, i=i, x=index: rate(ctx, "nominal", stated(ctx, H.REGISTER, OC, LR16_LOW, x, 16, i), "pass",
                                            0.25),
             **_nominal_role(16, i, 0.25))
    for i, at in enumerate(takes(LR16_MODE, 0, *NEFF_PRINTED[16][:2])):          # the two n_eff the clause names
        _fig(reg, f"e10.lowres.j16.n{i}.mode", H.REGISTER, OC, LR16_MODE, take(LR16_MODE, 2, "0.25"),
             lambda ctx, i=i: modal_floor(ctx, stated(ctx, H.REGISTER, OC, LR16_MODE, i, 16, i), (0.15, 0.25)),
             note=f"'at n_eff 237 and 297 the floor is most likely 0.25 rather than 0.15': the more likely of the two "
                  f"nominal floors at n_eff {at.printed}")
    _fig(reg, "e10.lowres.j16.above025", H.REGISTER, OC, LR16_END, take(LR16_END, 3, "0.11"),
         lambda ctx: rate(ctx, "nominal", stated(ctx, H.REGISTER, OC, LR16_END, 4, 16, 0), "above", 0.25),
         note="P(the floor is 0.50, 0.80 or 'none') = 1 - P(floor <= 0.25)")
    # n_eff 400
    at400 = lambda ctx: stated(ctx, H.REGISTER, OC, LR400, 0, None)  # noqa: E731
    for cand, tok in zip((0.15, 0.25), takes(LR400, 5, "0.7174", "0.8933")):
        _fig(reg, f"e10.lowres.n400.pass{cand:.2f}", H.REGISTER, OC, LR400, tok,
             lambda ctx, c=cand: rate(ctx, "nominal", at400(ctx), "pass", c), **_nominal_role(None, None, cand))
        _fig(reg, f"e10.lowres.n400.pass{cand:.2f}.below", H.REGISTER, OC, LR400, take(LR400, 4, "0.90"),
             lambda ctx, c=cand: rate(ctx, "nominal", at400(ctx), "pass", c), op="<",
             note="'pass with less than 0.90': the whole interval", **_nominal_role(None, None, cand))


# --- the arm-H dependence bound ---------------------------------------------------
ARM_H = {  # J*: the anchor, the index of its first candidate-0.25 figure and of its first P(floor <= 0.15) figure
    5: ("candidate 0.25 at 0.64 / 0.72 / 0.85 and P(floor <= 0.15) = 0.89 / 0.97 / 0.99 at J* = 5", 1, 5,
        ("0.64", "0.72", "0.85"), ("0.89", "0.97", "0.99")),
    8: (", 0.64 / 0.72 / 0.85 and 0.89 / 0.97 / 0.99 at J* = 8", 0, 3, ("0.64", "0.72", "0.85"),
        ("0.89", "0.97", "0.99")),
    12: ("0.61 / 0.67 / 0.84 and 0.80 / 0.95 / 0.99 at J* = 12", 0, 3, ("0.61", "0.67", "0.84"),
         ("0.80", "0.95", "0.99")),
    16: ("and 0.56 / 0.58 / 0.63 and 0.17 / 0.37 / 0.88 at J* = 16, where the bound ends in 'none' with 0.25 / 0.18 / "
         "0.03 (0.054 / 0.014 / 0.003 at J* = 12)", 0, 3, ("0.56", "0.58", "0.63"), ("0.17", "0.37", "0.88")),
}
ARM_H_NONE = ((16, 7, ("0.25", "0.18", "0.03")), (12, 10, ("0.054", "0.014", "0.003")))   # in the J* = 16 anchor


def _arm_h(reg):
    for J, (anchor, first, second, c25, le15) in ARM_H.items():
        for i in range(3):
            _fig(reg, f"e10.armh.j{J}.n{i}.pass025", H.REGISTER, OC, anchor, take(anchor, first + i, c25[i]),
                 lambda ctx, J=J, i=i: rate(ctx, "armh", neff_at(ctx, J, i), "pass", 0.25))
            _fig(reg, f"e10.armh.j{J}.n{i}.le015", H.REGISTER, OC, anchor, take(anchor, second + i, le15[i]),
                 lambda ctx, J=J, i=i: rate(ctx, "armh", neff_at(ctx, J, i), "le", 0.15))
    anchor = ARM_H[16][0]
    for J, start, values in ARM_H_NONE:
        for i, tok in enumerate(takes(anchor, start, *values)):
            _fig(reg, f"e10.armh.j{J}.n{i}.none", H.REGISTER, OC, anchor, tok,
                 lambda ctx, J=J, i=i: rate(ctx, "armh", neff_at(ctx, J, i), "none"))


# --- the protection paragraph -----------------------------------------------------
PER_J = ((5, 8), (12,), (16,))           # the J* of the three triples of a protection list
PROT = {  # name: the anchor, the index of the first figure of each triple, the triples, the scenario and the event
    "low15.le015": ("P(floor <= 0.15) = 0.03 / 0.04 / 0.04 at J* = 5 and 8, 0.03 / 0.03 / 0.04 at J* = 12 and 0.02 / "
                    "0.02 / 0.03 at J* = 16", (1, 6, 10),
                    (("0.03", "0.04", "0.04"), ("0.03", "0.03", "0.04"), ("0.02", "0.02", "0.03")),
                    "low15", "le", 0.15),
    "low15.eq025": ("P(floor = 0.25) = 0.88 / 0.91 / 0.94 at J* = 5 and 8, 0.87 / 0.89 / 0.94 at J* = 12 and 0.83 / "
                    "0.86 / 0.87 at J* = 16", (1, 6, 10),
                    (("0.88", "0.91", "0.94"), ("0.87", "0.89", "0.94"), ("0.83", "0.86", "0.87")),
                    "low15", "eq", 0.25),
    "low15.none": ("P(none) = 0.04 / 0.03 / 0.01 at J* = 5 and 8, 0.05 / 0.04 / 0.01 at J* = 12 and 0.07 / 0.06 / "
                   "0.04 at J* = 16", (0, 5, 9),
                   (("0.04", "0.03", "0.01"), ("0.05", "0.04", "0.01"), ("0.07", "0.06", "0.04")),
                   "low15", "none", None),
    "a25.le015": ("arm-A level 0.25: 0.77 / 0.85 / 0.86 at J* = 5 and 8, 0.69 / 0.82 / 0.86 at J* = 12 and 0.18 / "
                  "0.33 / 0.76 at J* = 16", (1, 6, 10),
                  (("0.77", "0.85", "0.86"), ("0.69", "0.82", "0.86"), ("0.18", "0.33", "0.76")), "a25", "le", 0.15),
    "armf.le015": ("arm F: 0.83 / 0.90 / 0.91 at J* = 5 and 8, 0.75 / 0.88 / 0.91 at J* = 12 and 0.20 / 0.36 / 0.82 "
                   "at J* = 16", (0, 5, 9),
                   (("0.83", "0.90", "0.91"), ("0.75", "0.88", "0.91"), ("0.20", "0.36", "0.82")), "armf", "le", 0.15),
    "hlm.le015": (HLM + " 0.78 / 0.87 / 0.95 at J* = 5 and 8, 0.69 / 0.84 / 0.94 at J* = 12 and 0.10 / 0.27 / 0.77 at "
                  "J* = 16", (1, 6, 10),
                  (("0.78", "0.87", "0.95"), ("0.69", "0.84", "0.94"), ("0.10", "0.27", "0.77")), "hlm", "le", 0.15),
}
LVL10_FIG = ("all level-0.10 units: P(floor = 0.10) = 0.01 / 0.02 / 0.02 at J* = 5, 8 and 12 and < 0.001 / < 0.001 / "
             "0.01 at J* = 16")
FH25_FIG = ("arms F and H at level 0.25: P(floor <= 0.25) = 0.04 at J* = 5, 8 and 12 and 0.02-0.04 at J* = 16, "
            "P(none) = 0.45 at J* = 5 and 8, 0.45-0.46 at J* = 12 and 0.46 at J* = 16")
CLAIM_FIG = "every claim unit at TOST size 0.075: P(none) = 0.96 at every J*"
J16_MOSTLY = "at J* = 16, where the floor is mostly 0.25 at n_eff 237 and 297"
J16_LE025 = ("P(floor <= 0.25) = 0.20 / 0.34 / 0.76 (arm-A level 0.25), 0.85 / 0.88 / 0.91 (arm F) and 0.34 / 0.47 / "
             "0.83 (arm-H pair (L, M) at level 0.25)")
J16_LE025_TRIPLES = (("a25", 1, ("0.20", "0.34", "0.76")), ("armf", 5, ("0.85", "0.88", "0.91")),
                     ("hlm", 8, ("0.34", "0.47", "0.83")))
OWN_LEVEL = ("(a level-0.10 equal pair has 0-15 assessable replicates at its own level at J* = 5 and 8, 0-8 at J* = 12 "
             "and fewer than 1 at J* = 16)")


def _protection(reg):
    for fid, (anchor, starts, triples, name, what, cand) in PROT.items():
        for start, values, js in zip(starts, triples, PER_J):
            for i, tok in enumerate(takes(anchor, start, *values)):
                for J in js:
                    _fig(reg, f"e10.prot.{fid}.j{J}.n{i}", H.REGISTER, OC, anchor, tok,
                         lambda ctx, J=J, i=i, n=name, w=what, c=cand: rate(ctx, n, neff_at(ctx, J, i), w, c))
    for start, values, js in ((2, ("0.01", "0.02", "0.02"), (5, 8, 12)), (8, ("0.001", "0.001", "0.01"), (16,))):
        for i, tok in enumerate(takes(LVL10_FIG, start, *values)):
            for J in js:
                _fig(reg, f"e10.prot.lvl10.eq010.j{J}.n{i}", H.REGISTER, OC, LVL10_FIG, tok,
                     lambda ctx, J=J, i=i: rate(ctx, "lvl10", neff_at(ctx, J, i), "eq", 0.10))
    single = ((take(FH25_FIG, 2, "0.04"), "le", 0.25, (5, 8, 12), "le025"),
              (take(FH25_FIG, 9, "0.45"), "none", None, (5, 8), "none"),
              (take(FH25_FIG, 15, "0.46"), "none", None, (16,), "none"))
    for tok, what, cand, js, name in single:
        for J in js:
            for i in range(3):
                _fig(reg, f"e10.prot.fh25.{name}.j{J}.n{i}", H.REGISTER, OC, FH25_FIG, tok,
                     lambda ctx, J=J, i=i, w=what, c=cand: rate(ctx, "fh25", neff_at(ctx, J, i), w, c))
    for toks, what, cand, J, name in ((takes(FH25_FIG, 6, "0.02", "0.04"), "le", 0.25, 16, "le025"),
                                      (takes(FH25_FIG, 12, "0.45", "0.46"), "none", None, 12, "none")):
        _range(reg, f"e10.prot.fh25.{name}.j{J}.range", H.REGISTER, OC, FH25_FIG, toks,
               lambda ctx, J=J, w=what, c=cand: spread(rate(ctx, "fh25", ne, w, c) for ne in design(ctx).neff[J]))
    tok = take(CLAIM_FIG, 1, "0.96")
    for J in JS:
        for i in range(3):
            _fig(reg, f"e10.prot.claim075.none.j{J}.n{i}", H.REGISTER, OC, CLAIM_FIG, tok,
                 lambda ctx, J=J, i=i: rate(ctx, "claim075", neff_at(ctx, J, i), "none"))
    take(J16_LE025, 11, "0.25")              # the level of the arm-H pair (L, M), which the list names again
    for name, start, values in J16_LE025_TRIPLES:
        for i, tok in enumerate(takes(J16_LE025, start, *values)):
            def le025(ctx, n=name, i=i):
                if n == "hlm":
                    hlm_level(ctx, H.REGISTER, OC, J16_LE025, 11)
                return rate(ctx, n, neff_at(ctx, 16, i), "le", 0.25)
            _fig(reg, f"e10.prot.{name}.le025.j16.n{i}", H.REGISTER, OC, J16_LE025, tok, le025)
    for i, at in enumerate(takes(J16_MOSTLY, 2, *NEFF_PRINTED[16][:2])):         # the two n_eff the clause names
        _fig(reg, f"e10.prot.j16.n{i}.mostly", H.REGISTER, OC, J16_MOSTLY, take(J16_MOSTLY, 1, "0.25"),
             lambda ctx, i=i: modal_floor(ctx, stated(ctx, H.REGISTER, OC, J16_MOSTLY, 2 + i, 16, i), M.CANDIDATES,
                                          none=True),
             note=f"'where the floor is mostly 0.25 at n_eff 237 and 297': the most likely outcome of the nominal "
                  f"rule, 'none' included, at n_eff {at.printed}")
    # the design-expected assessable count of a level-0.10 equal pair at its own level
    for J, toks in ((5, takes(OWN_LEVEL, 1, "0", "15")), (8, takes(OWN_LEVEL, 1, "0", "15")),
                    (12, takes(OWN_LEVEL, 5, "0", "8"))):
        _range(reg, f"e10.prot.own_level.j{J}", H.REGISTER, OC, OWN_LEVEL, toks,
               lambda ctx, J=J: tuple(sorted(own_level_count(ctx, ne) for ne in design(ctx).neff[J])[j]
                                      for j in (0, -1)),
               note="R s of an arm-A (0.10, 0.10) unit at the threshold 0.10, smallest and largest over the n_eff")
    _fig(reg, "e10.prot.own_level.j16", H.REGISTER, OC, OWN_LEVEL, take(OWN_LEVEL, 8, "1"),
         lambda ctx: max(own_level_count(ctx, ne) for ne in design(ctx).neff[16]), op="<",
         note="'fewer than 1': the largest over the n_eff of J* = 16")


# --- the veto ------------------------------------------------------------------------
VETO = ("Veto unit of n = 125 / 500 / 1,000 fires at 0.05 with 1.7e-4 / 3.6e-6 / 1.3e-8 and at 0.10 with 0.12 / 0.52 "
        "/ 0.78 (direct, exact binomial)")
RULE_VETO_ANY = "the per-unit veto fires at 1.5 times nominal with at most 0.025 at any count"


def _veto(reg):
    # per rate p: the index of p and of its first figure in the anchor, and the figures at n = 125 / 500 / 1,000
    rows = ((3, 4, ("1.7e-4", "3.6e-6", "1.3e-8")), (7, 8, ("0.12", "0.52", "0.78")))
    for j, (p_idx, start, values) in enumerate(rows):
        for i, tok in enumerate(takes(VETO, start, *values)):
            _fig(reg, f"e10.veto.p{j}.n{i}", H.REGISTER, OC, VETO, tok,
                 lambda ctx, i=i, p_idx=p_idx: veto_rate(int(ctx.numbers(H.REGISTER, OC, VETO)[i]),
                                                         Fraction(str(ctx.numbers(H.REGISTER, OC, VETO)[p_idx]))),
                 kind="exact")
    _fig(reg, "e10.veto.any_count", H.REGISTER, OC, VETO_ANY, take(VETO_ANY, 1, "0.025"), veto_largest, op="<=",
         note="the largest P(veto) at 1.5 x nominal over the counts 1, ..., 1,000 (the largest R of a unit)")
    _fig(reg, "e10.rule.veto.any_count", RULE, None, RULE_VETO_ANY, take(RULE_VETO_ANY, 1, "0.025"), veto_largest,
         op="<=", note="the largest P(veto) at 1.5 x nominal over the counts 1, ..., 1,000 (the largest R of a unit)")


# --- the low-protection statement ---------------------------------------------------
LP_RANGES = {  # J*: the one-unit anchor; per n_eff the index of its first figure and the figures (a range, or one
    # value for both ends); the index of the first n_eff; the index of the first nominal figure and the figures
    5: (LPU5, ((4, ("0.88", "0.89")), (6, ("0.95", "0.96")), (8, ("0.97",))), 9, (12, ("0.90", "0.98", "0.994"))),
    8: (LPU8, ((0, ("0.87", "0.88")), (2, ("0.95", "0.96")), (4, ("0.97",))), 5, (8, ("0.90", "0.97", "0.994"))),
    12: (LPU12, ((0, ("0.78", "0.79")), (2, ("0.93", "0.94")), (4, ("0.97",))), 5, (8, ("0.80", "0.95", "0.991"))),
    16: (LPU16, ((0, ("0.18", "0.21")), (2, ("0.37", "0.38")), (4, ("0.87", "0.88"))), 6,
         (9, ("0.21", "0.38", "0.89"))),
}


def _low_protection(reg):
    for J, anchor, toks, cands in ((5, LP58, takes(LP58, 2, "0.77", "0.95"), (0.15,)),
                                   (8, LP58, takes(LP58, 2, "0.77", "0.95"), (0.15,)),
                                   (12, LP12, takes(LP12, 0, "0.69", "0.94"), (0.15,)),
                                   (16, LP16, takes(LP16, 0, "0.10", "0.82"), (0.15,)),
                                   (16, LP16, takes(LP16, 5, "0.20", "0.91"), (0.25,))):
        _range(reg, f"e10.lowprot.j{J}.arm" + (".le025" if cands[0] == 0.25 else ""), H.REGISTER, OC, anchor, toks,
               lambda ctx, J=J, c=cands[0]: arm_spread(ctx, J, c), **_one_cell(J, "one arm or level"))
    for J, (anchor, figs, first_neff, (nominal_start, nominal)) in LP_RANGES.items():
        takes(anchor, first_neff, *NEFF_PRINTED[J])
        for i, (start, printed) in enumerate(figs):
            neff = lambda ctx, J=J, i=i, a=anchor, x=first_neff + i: (  # noqa: E731
                stated(ctx, H.REGISTER, OC, a, x, J, i))

            def unit_range(ctx, neff=neff):
                return spread(one_unit(ctx, neff(ctx), "le", 0.15))
            toks = takes(anchor, start, *printed)
            if len(toks) == 2:
                _range(reg, f"e10.lowprot.j{J}.n{i}.unit", H.REGISTER, OC, anchor, toks, unit_range,
                       **_one_cell(J, "one unit"))
            else:
                for end, j in (("min", 0), ("max", 1)):
                    _fig(reg, f"e10.lowprot.j{J}.n{i}.unit.{end}", H.REGISTER, OC, anchor, toks[0],
                         lambda ctx, f=unit_range, j=j: f(ctx)[j], note="the one-unit range printed as one value",
                         **_one_cell(J, "one unit"))
            _fig(reg, f"e10.lowprot.j{J}.n{i}.nominal", H.REGISTER, OC, anchor,
                 take(anchor, nominal_start + i, nominal[i]),
                 lambda ctx, neff=neff: rate(ctx, "nominal", neff(ctx), "le", 0.15))
    # J* = 16: floor <= 0.25 with one unit at 1.5 x nominal, and at nominal
    for i, (lo, hi, nom) in enumerate((("0.66", "0.89", "0.89"), ("0.76", "0.92", "0.93"), ("0.95", "0.98", "0.99"))):
        neff = lambda ctx, i=i: stated(ctx, H.REGISTER, OC, LPU16, 6 + i, 16, i)  # noqa: E731
        _range(reg, f"e10.lowprot.j16.n{i}.unit.le025", H.REGISTER, OC, LPU16, takes(LPU16, 13 + 2 * i, lo, hi),
               lambda ctx, neff=neff: spread(one_unit(ctx, neff(ctx), "le", 0.25)), **_one_cell(16, "one unit"))
        _fig(reg, f"e10.lowprot.j16.n{i}.nominal.le025", H.REGISTER, OC, LPU16, take(LPU16, 19 + i, nom),
             lambda ctx, neff=neff: rate(ctx, "nominal", neff(ctx), "le", 0.25))


# --- the figures of entry 10 that other key texts quote -------------------------------
RULE_LP = ("P(floor <= 0.15) = 0.77-0.95, and with one unit of level 0.25 or 0.50 at 1.5 times nominal 0.88-0.97, "
           "against 0.90-0.994 at nominal, at n_eff 482-964, the planning range at J* = 5")
RULE_LP_ARM = ("the arm-H pair (L, M) at level 0.25 at 1.5 times the nominal non-coverage, P(floor <= 0.15) = "
               "0.77-0.95")
FLOOR50 = ("P(floor = 0.50 | nominal) <= 0.006 at J* = 5, <= 0.007 at J* = 8, <= 0.013 at J* = 12 and 0.054 / 0.037 / "
           "0.006 at n_eff 237 / 297 / 475 at J* = 16 (entry 10)")
FLOOR50_QUOTES = (("e11.a", E11_OC, "where " + FLOOR50), ("e11.b", E11_OC, "outcome; " + FLOOR50),
                  ("e13", E13_OC, FLOOR50))
ABOUT_J16 = "at a floor of 0.50, which has a probability of about 0.05 at J* = 16 (above)"
E12_FLOOR10 = ("so that at n_eff 237, where P(floor = 0.10 | nominal) < 0.001 (entry 10), the level-0.10 cells do not "
               "enter")
NEFF_STATED = ("at every J* over the n_eff that entry 10 states (482-964 at J* = 5, 480-961 at J* = 8, 431-861 at J* = "
               "12 and 237-475 at J* = 16")
PLANNING_RANGE = "at a floor <= 0.25 over n_eff 482-964, the planning range at J* = 5"


def _quotes(reg):
    def rule_arm(ctx):
        hlm_level(ctx, RULE, None, RULE_LP_ARM, 0)           # the rule key names the level of the arm-H pair (L, M)
        return arm_spread(ctx, 5, 0.15)
    _range(reg, "e10.rule.lowprot.arm", RULE, None, RULE_LP_ARM, takes(RULE_LP_ARM, 3, "0.77", "0.95"), rule_arm,
           **_one_cell(5, "one arm or level"))
    _range(reg, "e10.rule.lowprot.unit", RULE, None, RULE_LP, takes(RULE_LP, 6, "0.88", "0.97"),
           lambda ctx: spread(r for ne in design(ctx).neff[5] for r in one_unit(ctx, ne, "le", 0.15)),
           **_one_cell(5, "one unit"))
    _range(reg, "e10.rule.lowprot.nominal", RULE, None, RULE_LP, takes(RULE_LP, 8, "0.90", "0.994"),
           lambda ctx: spread(rate(ctx, "nominal", ne, "le", 0.15) for ne in design(ctx).neff[5]))
    _range(reg, "e10.rule.neff", RULE, None, RULE_LP, takes(RULE_LP, 10, "482", "964"), lambda ctx: neff_range(ctx, 5))
    for qid, field, anchor in FLOOR50_QUOTES:
        for J, tok in zip((5, 8, 12), (take(anchor, 1, "0.006"), take(anchor, 3, "0.007"), take(anchor, 5, "0.013"))):
            _fig(reg, f"e10.quote.{qid}.floor050.j{J}", H.REGISTER, field, anchor, tok,
                 lambda ctx, J=J: largest_upper(rate(ctx, "nominal", ne, "eq", 0.50) for ne in design(ctx).neff[J]))
        for i, tok in enumerate(takes(anchor, 7, "0.054", "0.037", "0.006")):
            _fig(reg, f"e10.quote.{qid}.floor050.j16.n{i}", H.REGISTER, field, anchor, tok,
                 lambda ctx, a=anchor, f=field, i=i: rate(ctx, "nominal", stated(ctx, H.REGISTER, f, a, 10 + i, 16, i),
                                                          "eq", 0.50))
    tok = take(ABOUT_J16, 1, "0.05")
    _fig(reg, "e10.quote.e11.floor050.j16.largest", H.REGISTER, E11_OC, ABOUT_J16, tok,
         lambda ctx: spread(rate(ctx, "nominal", ne, "eq", 0.50) for ne in design(ctx).neff[16])[1], kind="about",
         resolution=about_resolution(tok.printed),
         note="'about 0.05 at J* = 16': the largest P(floor = 0.50 | nominal) over the n_eff of J* = 16")
    _fig(reg, "e10.quote.e12.floor010.n237", H.REGISTER, E12_OC, E12_FLOOR10, take(E12_FLOOR10, 2, "0.001"),
         lambda ctx: rate(ctx, "nominal", stated(ctx, H.REGISTER, E12_OC, E12_FLOOR10, 0, 16, 0), "eq", 0.10))
    for qid, field in (("e11", E11_OC), ("e12", E12_OC)):
        for J, start in zip(JS, (1, 4, 7, 10)):
            _range(reg, f"e10.quote.{qid}.neff.j{J}", H.REGISTER, field, NEFF_STATED,
                   takes(NEFF_STATED, start, NEFF_PRINTED[J][0], NEFF_PRINTED[J][2]),
                   lambda ctx, J=J: neff_range(ctx, J))
    for key in (M_LATENT, PARTIAL):
        _range(reg, f"e10.quote.{key.split('.')[1]}.neff.j5", key, None, PLANNING_RANGE,
               takes(PLANNING_RANGE, 1, "482", "964"), lambda ctx: neff_range(ctx, 5))
