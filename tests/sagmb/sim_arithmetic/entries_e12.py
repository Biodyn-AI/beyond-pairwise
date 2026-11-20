"""Register entry 12 of sim.switch_register (assoc.kappa_se_rule -> app.assoc_kappa_se and app.assoc_kappa_se_m).

The entry is not a pass/fail rule: its operating characteristic states the design-expected assessable counts E_c that
decide which cells and level pools enter, at every J* over the n_eff that entry 10 states, and the per-unit coverage
of the percentile-bootstrap limit.

Design-expected counts (exact): E_c = R_c s_c (``c4_model.expected_count``), s_c the assessable share of the cell at
the floor under the normal model that assoc.kappa_se_rule states, integrated with each threshold as an integration
limit (``c4_model.EXACT``).  The numbers of that model (0.75, the truncation, 1.1, the noise factor 2.13, at most 25 of
B = 500) are read from assoc.kappa_se_rule and compared with the model's constants (the noise factor passed as read),
and so are the arm-F variance shares (0.4 and 0.2 against 0.2 and 0.1, so deff_F - 1 = 4 (deff - 1),
``c4_model.deff_arm_f``); the design deff 8.3, the n_eff of each J* and |E1(J)| are those that register entry 10
states (``entries_e11.model10``).  The cells (``c4_model.kappa_cells`` and ``latent_kappa_cells``) take the R that the
named cells state for their group, arm G on every other J candidate with |E4(J)| >= 200 in the register's projection
(|E4(J)| = n_eff deff |E1(J)| / |E1(J*)|) at n_e = n_eff |E1(J)| / |E1(J*)|, the unrounded ratio (``c4_model.
arm_g_sizes``); the P-latent cells are those of the smallest prevalence candidate, which hold the cells of every
app.assoc_m_pi_min.  The count of one cell printed without a floor is the cell's E_c at a floor equal to the cell's
own level, as the entry states ('the count of one cell printed without a floor is its E_c at a floor equal to the
cell's own level'; ``own_floor``): one figure, at that floor, which is 0.25 for arm F (0.25, 0.25) and, at J* = 8,
for arm G (0.25, 0.25) on E4 at J = 16, and 0.15 for arm A (0.15, 0.15), whose J* = 16 count 49.8 at n_eff 475 is
49.85 there (49.99 at a floor of 0.10, at which the cell also qualifies).  The limits that the entry states of arm F
(0.25, 0.25) and arm A (0.15, 0.15) ('below 50', the exceptions to 'E_c >= 50') are read at every floor at which the
cell qualifies, and the arm-G exception of J* = 8 at the floor that the J* = 5 statement names ('the same'); a range is
the smallest and the largest E_c over the cells, floors and n_eff that it names; a level pool is the sum of the E_c of
every cell of its level (``c4_model.kappa_units``: each E_c and each sum rounded to six decimals before the comparison
with 50), and the bounds 'n or more' on a level pool hold over every pool that the units rule forms at that level, floor
and n_eff of the J*.  'Every cell of level >= 0.15 has E_c >= 50 except ...'
is a bound on the smallest E_c, rounded to six decimals, over every P cell of level >= 0.15, floor and n_eff of the
J* other than the exceptions it names ('the same' at J* = 8: the J* = 5 statement with the J* = 8 exceptions); the
R = 200 arm-G equal pairs at their own level, the stated exceptions left out, have the E_c farthest from 50 compared
with 50 at six decimals ('up to rounding') and the largest |E_c - 50| as a bound ('to within 1e-12').  The E_c of the
P-latent cells are compared rounded to six decimals: at a floor of 0.50 the (0.50, 0.50) cells whose truncated laws
are symmetric (pi = 0.25 at every n_eff, pi = 0.10 from n_eff 538 on) have E_c = 700 x 0.25 = 175 up to
floating-point error (exclusion factor 1), the upper end of every floor-0.50 range and the half-up boundary of 'about
160-180' at its resolution 10, so the quadrature's last digit must not decide that figure.  At pi = 0.05, and at pi =
0.10 below n_eff 538, the tetrachoric SD factor puts rel + 7 SD of rel^_M above 0.999, so that its truncated law is
asymmetric (P(rel^_M >= 0.50) below one half), and at pi = 0.05 (and pi = 0.10 at n_eff 237 and 297) it also takes
the exclusion factor below 1 (0.49 at pi = 0.05 and n_eff 237): there E_c is below 175, from 85.99 (pi = 0.05, n_eff
237) to 174.999999998 (pi = 0.10, n_eff 482, 175 at six decimals), and the pi = 0.05 cells are the lower ends of the
floor-0.50 ranges (161.27 / 160.79 / 146.60 / 85.99 at J* = 5 / 8 / 12 / 16).  The arm-G sizes |E1(J)| / |E1(J*)|
are exact rationals of the |E1(J)| that entry 10 prints.  The R that the named cells state for each group is also an
exact figure of the texts that restate it: sim.assoc_grid for every group (arm A at levels <= 0.25 and above, arms
F, G and H, arm E) and sim.budget for arm A at levels <= 0.25, the level-0.25 cells of arms F and H and arm E.  So is
the percentile 97.5 of the criterion where the macro nAssocKappaPctl of sim.assoc_metrics restates it (the percentile
that the coverage model reads, below); the numbers of the rule key's own rows are read, not registered, as
``entries_e11`` states.

Per-unit coverage (Monte Carlo, ``c4_model.sd_limit_trials``): 'percentile bootstrap of an SD, normal values', the
97.5% percentile over 2,000 resamples (the percentile and the resamples of the criterion) of the SD of n standard
normal values, at each n that the entry states; P(kappa_unit >= its true ratio) is the share of trials with a limit of
at least 1 (Clopper-Pearson interval) and the mean excess 100 (limit - 1) % (mean +- 1.96 SD / sqrt(trials)).  'A mean
excess of 17% / ...' is the excess of kappa_unit over its true ratio, the referent of the sentence ('P(kappa_unit >=
its true ratio) = ..., with a mean excess of ...'); not the mean of 'the excess kappa / ratio' that
assoc.kappa_se_rule prints with the outcome, the limit over the unit's point ratio.  Its mean is the mean of the limit
over the true ratio divided by c4(n), the mean of the sample SD over the true one (normal values: the limit over the
sample SD is independent of the sample SD), an excess of 17.3% at 50 and 11.6-11.7% at 125 assessable replicates
(8.4 / 6.0 / 4.3% at 250 / 500 / 1,000), so that under it the 11% at 125 is a changed figure (12), while the 17% at
50 agrees under both.

On the fixed draws the coverage at 125 assessable replicates is 0.94562 (95% interval 0.94480-0.94643), in both parts,
which read one set of trials: a boundary figure, whose estimate rounds to the printed 0.95 and whose interval holds
the rounding boundary 0.945.

The head of each part ('percentile bootstrap of an SD, normal values, 300,000 trials of 2,000 resamples, MC SE at most
0.001') states the trials of these figures and their Monte Carlo error.  The trials per count are those that the head
of the part states (:func:`trials`; a number that the recomputation reads, as the draws of entries 10, 11 and 13, not a
figure; fewer than the comparison rule's 300,000 would make every coverage figure an 'error'), one set per n and trial
count, shared by both app keys while their heads state the same count, the resamples drawn one trial per call
(``chunk`` = the resamples).  The 2,000 of the head is an exact figure, the resamples of the criterion, which the
model reads.  'MC SE at most 0.001' is read as a statement on the recomputation's own standard errors, as
``entries_e10`` reads a statement on its own intervals: the bound '<=' on the largest estimated standard error of the
part's coverage rates (sqrt(p (1 - p) / trials) at the estimate p; on the fixed draws 0.000498 at 50 assessable
replicates, the largest) and on the largest standard error of its mean excesses as shares of the true ratio (the SD of
limit - 1 over sqrt(trials); 0.00022 at 50), each a point with no further error around it, compared unrounded
(:func:`largest_se`).  Not the standard error at every rate of the 95% interval of a coverage (at the lower limit of
the coverage at 50 it is 0.0005003; the bound is about twice that, so it holds under both readings), and not the
standard error of a mean excess in the percent that the entry prints (0.022 at 50, above the bound).

Flags: the entry states no low-resolution and no low-protection case ('not a pass/fail switch, so P(pass | nominal)
does not apply').  The figure of entry 10 that the entry quotes (P(floor = 0.10 | nominal) at n_eff 237) and its n_eff
are registered by ``entries_e10``.
"""
from __future__ import annotations

import functools
import math
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from sagmb.sim import c4_model as M
from sim_arithmetic import entries_e11 as E11
from sim_arithmetic import harness as H
from sim_arithmetic.entries_e11 import _f, fig, rng_fig, spread, take, takes

ENTRY = 12
OC = H.entry_field(ENTRY)
NAMED = H.entry_field(ENTRY, "named_cells")
CRITERION = H.entry_field(ENTRY, "criterion")
RULE = "assoc.kappa_se_rule"
GRID = "sim.assoc_grid"
BUDGET = "sim.budget"
JS = E11.JS

# the model of assoc.kappa_se_rule (compared with the model's constants) and the arm-F shares
LAW = ("rel^ ~ N(rel, (0.75 k (1 - rel^2))^2 / n_c) (truncated to [max(-0.5, rel - 7 SD), min(0.999, rel + 7 SD)], SD "
       "its standard deviation, and renormalised) and rel* ~ N(g, (1.1 k (1 - g^2))^2 / n_c), with g = rel^ / (rel^ + "
       "2.13 (1 - rel^)), the two properties independent and at most 25 of 500 bootstrap replicates with rel*_X <= 0 "
       "or rel*_Y <= 0")             # 0.75, 1, 2, 2, -0.5, 7, 0.999, 7, 1.1, 1, 2, 2, 2.13, 1, 25, 500, 0, 0
SHARES = "the cell's TF and target variance shares s_T and s_G (0.2 and 0.1; 0.4 and 0.2 in arm F)"
# the named cells: the count threshold, its rounding, and the R of each group of cells (the last number of its anchor)
UNITS_RULE = "units: every cell whose design-expected assessable count E_c at the floor is >= 50"
SIX = "each E_c and each summed E_c rounded to six decimals before it is compared with 50"
R_A_LOW = "the arm-A cells (both omega) with min(rel_X, rel_Y) in {0.10, 0.15, 0.25} at R = 1,000"
R_A_HIGH = "the arm-A cells with min(rel_X, rel_Y) in {0.50, 0.80} at R = 500"
R_F25 = "the arm-F cell at (rel_X, rel_Y) = (0.25, 0.25) at R = 1,000"
R_F50 = "the arm-F cell at (0.50, 0.50) at R = 500"
R_H25 = "the arm-H cells at rel 0.25 (rel_X = rel_Y = 0.25, each pair) at R = 1,000"
R_H50 = "the arm-H cells at rel 0.50 (each pair) at R = 500"
R_G = ("the arm-G cells on every J candidate other than the J of the main structure (sim.assoc_structure) with "
       "|E4(J)| >= 200 at R = 200")
R_E = ("the arm-E cells with pi >= app.assoc_m_pi_min (rel_X, latent rel_Y in {(0.25, 0.80), (0.50, 0.50)}) at "
       "R = 700")
KAPPA = ("kappa_unit = the 97.5% percentile over 2,000 resamples of the unit's assessable replicates (stratified by "
         "cell in a pool, the two pairs of an arm-H replicate resampled together")
# the floor of a count of one cell that the operating characteristic prints without a floor
OWN_FLOOR = "the count of one cell printed without a floor is its E_c at a floor equal to the cell's own level"
# the head of each part: the trials and the resamples of the per-unit coverage, and the bound on its Monte Carlo SE
HEAD_A = ("normal model of the assessable shares, integrated with each threshold as an integration limit; percentile "
          "bootstrap of an SD, normal values, 300,000 trials of 2,000 resamples, MC SE at most 0.001")
HEAD_B = ("normal model of the assessable shares with the tetrachoric SD factor f^2, integrated with each threshold "
          "as an integration limit; percentile bootstrap of an SD, normal values, 300,000 trials of 2,000 resamples, "
          "MC SE at most 0.001")
HEADS = {"a": (HEAD_A, 0), "b": (HEAD_B, 1)}     # part -> its head and the index of the trials among its numbers


class Design(NamedTuple):
    a: float                 # the noise factor of assoc.kappa_se_rule
    deff: float              # the design deff (entry 10)
    neff: dict               # J* -> its three n_eff (entry 10)
    e1: dict                 # J -> |E1(J)| (entry 10)
    R: dict                  # group -> R: 'A_low', 'A_high', 'F_25', 'F_50', 'H_25', 'H_50', 'G', 'E'
    g_min: int               # arm G on the J candidates with |E4(J)| >= g_min


def design(ctx) -> Design:
    """The model and the cells' R as the key texts state them; ValueError where assoc.kappa_se_rule or the entry
    restates a number that c4_model holds as a constant."""
    m10 = E11.model10(ctx)
    v = ctx.numbers(RULE, None, LAW)
    law = (("0.75 (the SD factor of rel^)", 0, M.C_SPLIT), ("the lower end of the truncation", 4, M.TRUNC_LOW),
           ("the truncation width in SD", 5, M.TRUNC_SD), ("the upper end of the truncation", 6, M.TRUNC_HIGH),
           ("the truncation width in SD", 7, M.TRUNC_SD), ("1.1 (the SD factor of rel*)", 8, M.C_BOOT),
           ("the largest excluded count", 14, M.MAX_EXCLUDED), ("B", 15, M.B_BOOT))
    for name, i, const in law:
        E11.check(ENTRY, name, v[i], const)
    s = [Fraction(str(x)) for x in ctx.numbers(RULE, None, SHARES)]
    if s[2] / s[0] != s[3] / s[1]:
        raise ValueError(f"assoc.kappa_se_rule scales the two arm-F shares differently: {s}")
    factor = (s[2] / s[0]) ** 2                 # deff_F - 1 = factor (deff - 1)
    if not math.isclose(M.deff_arm_f(m10.deff) - 1, float(factor) * (m10.deff - 1), rel_tol=1e-12):
        raise ValueError(f"c4_model.deff_arm_f is not 1 + {factor} (deff - 1)")
    E11.check(ENTRY, "the count threshold", ctx.numbers(H.REGISTER, NAMED, UNITS_RULE)[0], M.E_C_MIN)
    ctx.numbers(H.REGISTER, NAMED, SIX)         # the six-decimal rounding of c4_model.round_count (E_C_DECIMALS)
    R = {name: int(ctx.numbers(H.REGISTER, NAMED, anchor)[-1]) for name, anchor in
         (("A_low", R_A_LOW), ("A_high", R_A_HIGH), ("F_25", R_F25), ("F_50", R_F50), ("H_25", R_H25), ("H_50", R_H50),
          ("G", R_G), ("E", R_E))}
    return Design(_f(v[12]), m10.deff, m10.neff, m10.e1, R, int(ctx.numbers(H.REGISTER, NAMED, R_G)[0]))


def _group(c) -> str:
    """The named-cells group of a P cell."""
    if c.arm == "A":
        return "A_low" if c.level <= 0.25 + 1e-9 else "A_high"
    if c.arm == "F":
        return "F_25" if c.level <= 0.25 + 1e-9 else "F_50"
    if c.arm in ("HCL", "HLM"):
        return "H_25" if c.level <= 0.25 + 1e-9 else "H_50"
    return "G"


def p_cells(ctx, J: int, neff: int) -> tuple:
    """The P cells at J* = J and n_eff: c4_model.kappa_cells with the stated R of each group, arm G on the other J
    candidates with |E4(J')| = n_eff deff |E1(J')| / |E1(J)| >= the stated minimum."""
    dz = design(ctx)
    e4 = {j: neff * dz.deff * dz.e1[j] / dz.e1[J] for j in dz.e1}
    sizes = M.arm_g_sizes(J, dz.e1, e4=e4, min_size=dz.g_min)
    return tuple(c._replace(R=dz.R[_group(c)]) for c in M.kappa_cells(sizes))


def latent_cells(ctx) -> tuple:
    """The P-latent cells of the smallest prevalence candidate (all six; those of a larger app.assoc_m_pi_min are
    among them) at the stated R."""
    return tuple(M.latent_kappa_cells(M.PREVALENCES[0], R=design(ctx).R["E"]))


def ec(ctx, cell, floor: float, neff: int) -> float:
    """E_c of a cell at a floor (None below it)."""
    dz = design(ctx)
    return M.expected_count(cell, floor, neff, a=dz.a, deff=dz.deff)


def counts(ctx, J: int, neff: int, floor: float, latent: bool = False) -> list:
    """(cell, E_c) of the cells that qualify at the floor."""
    cs = latent_cells(ctx) if latent else p_cells(ctx, J, neff)
    return [(c, ec(ctx, c, floor, neff)) for c in cs if c.level >= floor - 1e-9]


def is_cell(c, arm: str, pair, J: int | None = None, omega=None) -> bool:
    """Whether a cell is of the arm (H: either pair), pair of design reliabilities, structure and omega named."""
    arms = ("HCL", "HLM") if arm == "H" else (arm,)
    return (c.arm in arms and (c.rel_x, c.rel_y) == tuple(pair) and (J is None or c.J == J)
            and (omega is None or c.omega == omega))


def floors_of(level: float) -> list:
    """The candidate floors at which a cell of the level qualifies."""
    return [f for f in M.CANDIDATES if f <= level + 1e-9]


def own_floor(ctx, pair) -> float:
    """The floor of a count of one cell that the entry prints without a floor: the cell's own level, min(rel_X,
    rel_Y), as the entry states (``OWN_FLOOR``, which must be in its text), a candidate floor."""
    ctx.numbers(H.REGISTER, OC, OWN_FLOOR)
    level = min(pair)
    if not any(abs(level - f) < 1e-9 for f in M.CANDIDATES):
        raise ValueError(f"the level {level} of the cell is not a candidate floor")
    return level


def cell_ecs(ctx, J: int, arm: str, pair, floors=None, neffs=None, g_J=None) -> list:
    """E_c of the cells of an arm and pair (arm G on structure g_J, or on every structure) at each floor of
    ``floors`` (default: every floor at which they qualify) and each n_eff of ``neffs`` (default: those of J*)."""
    dz = design(ctx)
    out = []
    for ne in (neffs or dz.neff[J]):
        for f in (floors or floors_of(min(pair))):
            out += [e for c, e in counts(ctx, J, ne, f) if is_cell(c, arm, pair, g_J)]
    if not out:
        raise ValueError(f"no {arm} cell at {pair} at J* = {J}")
    return out


def level_pool(ctx, J: int, neff: int, floor: float, level: float) -> float:
    """The sum of E_c over the cells of a design level at the floor (whether or not the units rule forms the pool)."""
    return math.fsum(e for c, e in counts(ctx, J, neff, floor) if abs(c.level - level) < 1e-9)


def formed_pools(ctx, J: int, level: float) -> list:
    """The sums of the level pools that the units rule forms at the level, over every floor and n_eff of J*."""
    out = [u.expected for ne in design(ctx).neff[J] for f in floors_of(level)
           for u in M.kappa_units(counts(ctx, J, ne, f)) if u.kind == "pool" and abs(u.level - level) < 1e-9]
    if not out:
        raise ValueError(f"no level-{level} pool is formed at J* = {J}")
    return out


class Exempt(NamedTuple):
    """A stated exception to 'E_c >= 50': a cell (arm, pair, arm-G structure), the floors (None: every floor at which
    it qualifies) and the n_eff (None: every n_eff of the J*)."""
    arm: str
    pair: tuple
    J: int | None
    floors: tuple | None
    neffs: tuple | None

    def covers(self, c, floor: float, neff: int) -> bool:
        at_floor = self.floors is None or any(abs(floor - f) < 1e-9 for f in self.floors)
        return is_cell(c, self.arm, self.pair, self.J) and at_floor and (self.neffs is None or neff in self.neffs)


def smallest_count(ctx, J: int, level_min: float, exceptions) -> float:
    """The smallest E_c, rounded to six decimals, over the P cells of level >= level_min at every floor at which they
    qualify and every n_eff of J*, the stated exceptions left out."""
    vals = [M.round_count(e) for ne in design(ctx).neff[J] for f in M.CANDIDATES
            for c, e in counts(ctx, J, ne, f) if c.level >= level_min - 1e-9
            and not any(x.covers(c, f, ne) for x in exceptions)]
    return min(vals)


def tie_counts(ctx, anchor: str) -> list:
    """E_c of the R = 200 arm-G equal pairs at their own level (floor = level) at every J* and n_eff, except arm G
    (0.25, 0.25) on E4 at J = 16 at the lower two n_eff of J* = 5, 8 and 12 (the numbers read from the anchor)."""
    dz = design(ctx)
    v = ctx.numbers(H.REGISTER, OC, anchor)
    if int(v[0]) != dz.R["G"]:
        raise ValueError(f"the anchor names arm-G cells at R = {v[0]}, the named cells at R = {dz.R['G']}")
    pair, g_J, Js = (_f(v[3]), _f(v[4])), int(v[5]), {int(x) for x in v[6:9]}
    out = []
    for J in JS:
        lower = sorted(dz.neff[J])[:2] if J in Js else []          # 'the lower two n_eff'
        for ne in dz.neff[J]:
            for c in p_cells(ctx, J, ne):
                if c.arm == "G" and c.rel_x == c.rel_y and not (c.J == g_J and (c.rel_x, c.rel_y) == pair
                                                                and ne in lower):
                    out.append(ec(ctx, c, c.level, ne))
    return out


# ----------------------------------------------------------------------------- the per-unit coverage
def sd_limits(rng, n, trials, resamples, q) -> np.ndarray:
    """The percentile-bootstrap ``q`` limits of the SD of n standard normal values (``c4_model.sd_limit_trials``,
    one trial's resamples per call)."""
    return M.sd_limit_trials(int(n), int(trials), rng, resamples=int(resamples), chunk=int(resamples), q=float(q))


def trials(ctx, part: str) -> int:
    """The trials per count that the head of part 12a ('a') or 12b ('b') states."""
    head, i = HEADS[part]
    return int(ctx.numbers(H.REGISTER, OC, head)[i])


def limits(ctx, n: int, part: str) -> np.ndarray:
    """The shared trials at n assessable replicates: as many as the head of the part states, at the percentile and
    the resamples of the criterion (one set per n and trial count, read by both app keys while their heads state the
    same count)."""
    pct, resamples = ctx.numbers(H.REGISTER, CRITERION, KAPPA)[:2]
    q = float(pct / 100)
    t = trials(ctx, part)
    fn = functools.partial(sd_limits, n=int(n), trials=t, resamples=int(resamples), q=q)
    return ctx.shared(f"e12.sd_limit.n{int(n)}.t{t}.b{int(resamples)}.q{q!r}", fn)


def coverage(ctx, n: int, part: str) -> H.MonteCarlo:
    """P(kappa_unit >= its true ratio): the share of trials with a limit of at least the true SD, 1."""
    ks = limits(ctx, n, part)
    return H.mc_rate(int(np.sum(ks >= 1.0)), ks.size)


def excess(ctx, n: int, part: str) -> H.MonteCarlo:
    """The mean excess of the limit over the true SD, in percent."""
    return H.mc_mean(100.0 * (limits(ctx, n, part) - 1.0))


def largest_se(ctx, part: str, counts_of, what: str) -> H.MonteCarlo:
    """The largest Monte Carlo standard error of the part's coverage rates (``what`` 'cover': sqrt(p (1 - p) / trials)
    at the estimate p) or of its mean excesses as shares of the true ratio ('excess': the standard error of the mean of
    limit - 1), over the counts of assessable replicates that the part states (``counts_of(ctx)``).  A statement on
    the recomputation's own Monte Carlo error: a point with no further error around it."""
    ns = counts_of(ctx)
    if what == "cover":
        se = max(coverage(ctx, n, part).se for n in ns)
    else:
        se = max(excess(ctx, n, part).se for n in ns) / 100.0
    return H.MonteCarlo(se, se, se, trials(ctx, part), None,
                        "the largest standard error of the recomputed figures, a point")


# ----------------------------------------------------------------------------- registration
def register(reg):
    reg.flags(ENTRY)              # not a pass/fail rule: no low-resolution and no low-protection case
    _restated_r(reg)
    _restated_percentile(reg)
    _sizes(reg)
    _ties(reg)
    _j5_j8(reg)
    _j12(reg)
    _j16(reg)
    _coverage(reg)
    _latent(reg)


def exact(reg, fid, anchor, tok, recompute, key=H.REGISTER, field=OC, **kw):
    fig(reg, fid, key, field, anchor, tok, recompute, kind="exact", **kw)


def exact_range(reg, fid, anchor, toks, recompute, kind="range", **kw):
    rng_fig(reg, fid, H.REGISTER, OC, anchor, toks, lambda ctx: tuple(spread(recompute(ctx))), kind=kind, **kw)


# --- the R of the named cells, as sim.assoc_grid and sim.budget restate it -------------------
GRID_A = ("R = 1,000 in the 19 boot cells with min(rel_X, rel_Y) in {0.10, 0.15, 0.25}; R = 500 in the other 8 boot "
          "cells")                                                                  # arm A
GRID_F = "= 4 cells, boot, R = 1,000 at (0.25, 0.25) and 500 at (0.50, 0.50)"       # arm F
GRID_G = "at most 9 cells, boot, R = 200"                                           # arm G
GRID_H = "= 4 cells, boot, R = 1,000 at rel 0.25 and 500 at rel 0.50"               # arm H
BUDGET_AFH = ("R = 1,000 in the 19 arm-A boot cells of levels 0.10-0.25 and in the level-0.25 cells of arms F and "
              "H")
# (key, anchor, token, printed, group of the named cells)
RESTATED_R = ((GRID, GRID_A, 0, "1,000", "A_low"), (GRID, GRID_A, 5, "500", "A_high"),
              (GRID, GRID_F, 1, "1,000", "F_25"), (GRID, GRID_F, 4, "500", "F_50"), (GRID, GRID_G, 1, "200", "G"),
              (GRID, GRID_H, 1, "1,000", "H_25"), (GRID, GRID_H, 3, "500", "H_50"), (GRID, E11.GRID_E, 3, "700", "E"),
              (BUDGET, BUDGET_AFH, 0, "1,000", "A_low"), (BUDGET, BUDGET_AFH, 0, "1,000", "F_25"),
              (BUDGET, BUDGET_AFH, 0, "1,000", "H_25"), (BUDGET, E11.BUDGET_R, 0, "700", "E"))
GROUP_NAMES = {"A_low": "arm A at levels 0.10-0.25", "A_high": "arm A at levels 0.50 and 0.80",
               "F_25": "arm F at (0.25, 0.25)", "F_50": "arm F at (0.50, 0.50)", "G": "arm G",
               "H_25": "arm H at rel 0.25", "H_50": "arm H at rel 0.50", "E": "arm E (P-latent)"}


def _restated_r(reg):
    for key, anchor, i, printed, group in RESTATED_R:
        exact(reg, f"e12.{key.split('.')[1]}.r.{group.lower()}", anchor, take(anchor, i, printed),
              lambda ctx, group=group: design(ctx).R[group], key=key, field=None,
              note=f"the R that the named cells of entry 12 state for {GROUP_NAMES[group]}")


# --- the percentile of the criterion, as sim.assoc_metrics restates it ---------------------
METRICS_PCTL = "nAssocKappaPctl = 97.5, the percentile of assoc.kappa_se_rule"


def _restated_percentile(reg):
    exact(reg, "e12.assoc_metrics.kappa_pctl", METRICS_PCTL, take(METRICS_PCTL, 0, "97.5"),
          lambda ctx: ctx.numbers(H.REGISTER, CRITERION, KAPPA)[0], key=E11.METRICS, field=None,
          note="the percentile of the criterion, which the coverage model reads")


# --- arm-G sizes ----------------------------------------------------------------------
SIZES = ("(1.00 / 0.89 / 0.49 at J = 8 / 12 / 16 for J* = 5; 1.00 / 0.90 / 0.49 at J = 5 / 12 / 16 for J* = 8; 1.12 / "
         "1.12 / 0.55 at J = 5 / 8 / 16 for J* = 12; 2.03 / 2.02 / 1.81 at J = 5 / 8 / 12 for J* = 16)")
SIZES_PRINTED = {5: ("1.00", "0.89", "0.49", "8", "12", "16", "5"), 8: ("1.00", "0.90", "0.49", "5", "12", "16", "8"),
                 12: ("1.12", "1.12", "0.55", "5", "8", "16", "12"), 16: ("2.03", "2.02", "1.81", "5", "8", "12", "16")}


def _sizes(reg):
    for g, (J, printed) in enumerate(SIZES_PRINTED.items()):
        toks = takes(SIZES, 7 * g, *printed)
        for k in range(3):
            def ratio(ctx, g=g, k=k):
                v = ctx.numbers(H.REGISTER, OC, SIZES)
                e1 = design(ctx).e1
                return Fraction(e1[int(v[7 * g + 3 + k])], e1[int(v[7 * g + 6])])
            exact(reg, f"e12.size.j{J}.{k}", SIZES, toks[k], ratio, note="|E1(J)| / |E1(J*)| (entry 10's |E1|)")


# --- the arm-G equal pairs at their own level ----------------------------------------------
TIE = ("The R = 200 arm-G equal pairs at their own level have E_c = 50 up to rounding (to within 1e-12), and so enter "
       "alone, except arm G (0.25, 0.25) on E4 at J = 16 at the lower two n_eff of J* = 5, 8 and 12 (below).")


def _ties(reg):
    exact(reg, "e12.tie.r", TIE, take(TIE, 0, "200"), lambda ctx: design(ctx).R["G"],
          note="the R of the arm-G named cells")

    def farthest(ctx):
        return max(tie_counts(ctx, TIE), key=lambda e: abs(e - 50))
    reg.figure("e12.tie.ec", key=H.REGISTER, field=OC, anchor=TIE, printed="50", kind="exact", resolution="0.000001",
               recompute=farthest, note="the E_c farthest from 50, compared at six decimals ('up to rounding')")
    fig(reg, "e12.tie.within", H.REGISTER, OC, TIE, take(TIE, 2, "1e-12"),
        lambda ctx: max(abs(e - 50) for e in tie_counts(ctx, TIE)), op="<=", note="the largest |E_c - 50|")


# --- J* = 5 and 8 ----------------------------------------------------------------------------
J5 = ("J* = 5: every cell of level >= 0.15 has E_c >= 50 except arm F (0.25, 0.25) at n_eff 482 (43) and arm G (0.25, "
      "0.25) on E4 at J = 16 at a floor of 0.25 (48.3 at n_eff 482 and 49.995 at 602), which enter through their level "
      "pool (1,690 or more)")
J5_F10 = ("at a floor of 0.10 the cells arm A (0.10, 0.10) at both omega (0-15), arm A (0.10, 0.80) (46-267) and arm G "
          "(0.10, 0.80) (2-53) enter alone where E_c >= 50 and otherwise through the level-0.10 pool (64-401)")
J8 = ("J* = 8: the same, with arm F (0.25, 0.25) at 42 at n_eff 480, arm G (0.25, 0.25) on E4 at J = 16 at 48.3 at 480 "
      "and 49.995 at 600 (level pool 1,689 or more), arm A (0.10, 0.10) 0-15, arm A (0.10, 0.80) 46-265, arm G "
      "(0.10, 0.80) 2-53 and the level-0.10 pool 64-399")
F25, A15, A10, A1080, G25 = (0.25, 0.25), (0.15, 0.15), (0.10, 0.10), (0.10, 0.80), (0.25, 0.25)
OWN_NOTE = "at a floor equal to the cell's own level, where the entry puts a count printed without a floor"


def j5_floor(ctx) -> float:
    """The floor of the arm-G exception of J* = 5, which J* = 8 ('the same') shares."""
    return _f(ctx.numbers(H.REGISTER, OC, J5)[10])


def floor10(ctx, anchor: str, index: int) -> float:
    f = _f(ctx.numbers(H.REGISTER, OC, anchor)[index])
    if f != M.CANDIDATES[0]:
        raise ValueError(f"the floor {f} is not the floor of the level-0.10 cells")
    return f


def one_ec(ctx, J, arm, pair, floor, neff, g_J=None) -> float:
    """E_c of the one cell of an arm and pair (arm G: on structure g_J) at a floor and n_eff of J*."""
    vals = cell_ecs(ctx, J, arm, pair, floors=[floor], neffs=[neff], g_J=g_J)
    if len(vals) != 1:
        raise ValueError(f"{len(vals)} cells {arm} {pair} at J* = {J}")
    return vals[0]


def _j5_j8(reg):
    _counts_j5(reg)
    _counts_j8(reg)


def _counts_j5(reg):
    def exceptions(ctx):
        v = ctx.numbers(H.REGISTER, OC, J5)
        return (Exempt("F", F25, None, None, (int(v[5]),)),
                Exempt("G", G25, int(v[9]), (_f(v[10]),), (int(v[12]), int(v[14]))))
    lv = lambda ctx: _f(ctx.numbers(H.REGISTER, OC, J5)[1])  # noqa: E731
    fig(reg, "e12.j5.ge50", H.REGISTER, OC, J5, take(J5, 2, "50"),
        lambda ctx: smallest_count(ctx, 5, lv(ctx), exceptions(ctx)),
        note="the smallest E_c (six decimals) of the cells of level >= 0.15 but the stated exceptions")
    fig(reg, "e12.j8.ge50", H.REGISTER, OC, J5, take(J5, 2, "50"),
        lambda ctx: smallest_count(ctx, 8, lv(ctx), j8_exceptions(ctx)),
        note="J* = 8, 'the same': the J* = 5 statement with the J* = 8 exceptions")
    ne482 = lambda ctx: E11.stated_neff(ctx, H.REGISTER, OC, J5, 5, 5, 0)  # noqa: E731
    exact(reg, f"e12.j5.f2525.f{min(F25):.2f}", J5, take(J5, 6, "43"),
          lambda ctx: one_ec(ctx, 5, "F", F25, own_floor(ctx, F25), ne482(ctx)), note=OWN_NOTE)
    for k, (tok, idx) in enumerate(((take(J5, 11, "48.3"), 12), (take(J5, 13, "49.995"), 14))):
        exact(reg, f"e12.j5.g16.n{k}", J5, tok,
              lambda ctx, idx=idx, k=k: one_ec(ctx, 5, "G", G25, j5_floor(ctx),
                                               E11.stated_neff(ctx, H.REGISTER, OC, J5, idx, 5, k),
                                               int(ctx.numbers(H.REGISTER, OC, J5)[9])))
    fig(reg, "e12.j5.pool025", H.REGISTER, OC, J5, take(J5, 15, "1,690"), lambda ctx: min(formed_pools(ctx, 5, 0.25)),
        op=">=", note="'or more': the smallest level-0.25 pool that the units rule forms at J* = 5")
    _floor10(reg, 5, J5_F10, takes(J5_F10, 3, "0", "15"), takes(J5_F10, 7, "46", "267"), takes(J5_F10, 11, "2", "53"),
             takes(J5_F10, 15, "64", "401"), lambda ctx: floor10(ctx, J5_F10, 0))


def j8_exceptions(ctx):
    """The exceptions that the J* = 8 sentence names, arm G at the floor of the J* = 5 statement ('the same')."""
    v = ctx.numbers(H.REGISTER, OC, J8)
    return (Exempt("F", F25, None, None, (int(v[4]),)),
            Exempt("G", G25, int(v[7]), (j5_floor(ctx),), (int(v[9]), int(v[11]))))


def _counts_j8(reg):
    ne480 = lambda ctx: E11.stated_neff(ctx, H.REGISTER, OC, J8, 4, 8, 0)  # noqa: E731
    exact(reg, f"e12.j8.f2525.f{min(F25):.2f}", J8, take(J8, 3, "42"),
          lambda ctx: one_ec(ctx, 8, "F", F25, own_floor(ctx, F25), ne480(ctx)), note=OWN_NOTE)
    for k, (tok, idx) in enumerate(((take(J8, 8, "48.3"), 9), (take(J8, 10, "49.995"), 11))):
        exact(reg, f"e12.j8.g16.n{k}", J8, tok,
              lambda ctx, idx=idx, k=k: one_ec(ctx, 8, "G", G25, own_floor(ctx, G25),
                                               E11.stated_neff(ctx, H.REGISTER, OC, J8, idx, 8, k),
                                               int(ctx.numbers(H.REGISTER, OC, J8)[7])),
              note=OWN_NOTE + " (the floor that the J* = 5 statement names)")
    fig(reg, "e12.j8.pool025", H.REGISTER, OC, J8, take(J8, 12, "1,689"), lambda ctx: min(formed_pools(ctx, 8, 0.25)),
        op=">=", note="'or more': the smallest level-0.25 pool that the units rule forms at J* = 8")
    _floor10(reg, 8, J8, takes(J8, 15, "0", "15"), takes(J8, 19, "46", "265"), takes(J8, 23, "2", "53"),
             takes(J8, 26, "64", "399"), lambda ctx: M.CANDIDATES[0])


def _floor10(reg, J, anchor, a1010, a1080, g1080, pool, floor_fn, anchor_all=None):
    """The level-0.10 cells at a floor of 0.10: arm A (0.10, 0.10) at both omega, arm A (0.10, 0.80), arm G (0.10,
    0.80) on every structure (ranges over the n_eff of J*) and the level-0.10 pool (a range or one value per n_eff)."""
    rows = (("a1010", a1010, lambda ctx: cell_ecs(ctx, J, "A", A10, floors=[floor_fn(ctx)])),
            ("a1080", a1080, lambda ctx: cell_ecs(ctx, J, "A", A1080, floors=[floor_fn(ctx)])),
            ("g1080", g1080, lambda ctx: cell_ecs(ctx, J, "G", A1080, floors=[floor_fn(ctx)])))
    for name, toks, rec in rows:
        if toks is not None:
            exact_range(reg, f"e12.j{J}.{name}", anchor, toks, rec)
    if pool is not None:
        exact_range(reg, f"e12.j{J}.pool010", anchor, pool,
                    lambda ctx: [level_pool(ctx, J, ne, floor_fn(ctx), 0.10) for ne in design(ctx).neff[J]],
                    note="the sum of E_c of the level-0.10 cells, at every n_eff of J*")


# --- J* = 12 -----------------------------------------------------------------------------------
J12 = ("J* = 12: every cell of level >= 0.15 has E_c >= 50 except arm F (0.25, 0.25) (26) and arm A (0.15, 0.15) (30) "
       "at n_eff 431 and arm G (0.25, 0.25) on E4 at J = 16 at a floor of 0.25 (48.4 at 431 and 49.995 at 538), which "
       "enter through their level pools (level 0.15: 351-352; level 0.25: 1,674 or more); at a floor of 0.10: arm A "
       "(0.10, 0.10) 0-8, arm A (0.10, 0.80) 35-205, arm G (0.10, 0.80) 2-53, level-0.10 pool 55-335")


def _j12(reg):
    def exceptions(ctx):
        v = ctx.numbers(H.REGISTER, OC, J12)
        ne = (int(v[9]),)
        return (Exempt("F", F25, None, None, ne), Exempt("A", A15, None, None, ne),
                Exempt("G", G25, int(v[12]), (_f(v[13]),), (int(v[15]), int(v[17]))))
    fig(reg, "e12.j12.ge50", H.REGISTER, OC, J12, take(J12, 2, "50"),
        lambda ctx: smallest_count(ctx, 12, _f(ctx.numbers(H.REGISTER, OC, J12)[1]), exceptions(ctx)),
        note="the smallest E_c (six decimals) of the cells of level >= 0.15 but the stated exceptions")
    ne431 = lambda ctx: E11.stated_neff(ctx, H.REGISTER, OC, J12, 9, 12, 0)  # noqa: E731
    exact(reg, f"e12.j12.f2525.f{min(F25):.2f}", J12, take(J12, 5, "26"),
          lambda ctx: one_ec(ctx, 12, "F", F25, own_floor(ctx, F25), ne431(ctx)), note=OWN_NOTE)
    exact(reg, f"e12.j12.a1515.f{min(A15):.2f}", J12, take(J12, 8, "30"),
          lambda ctx: one_ec(ctx, 12, "A", A15, own_floor(ctx, A15), ne431(ctx)), note=OWN_NOTE)
    for k, (tok, idx) in enumerate(((take(J12, 14, "48.4"), 15), (take(J12, 16, "49.995"), 17))):
        exact(reg, f"e12.j12.g16.n{k}", J12, tok,
              lambda ctx, idx=idx, k=k: one_ec(ctx, 12, "G", G25, _f(ctx.numbers(H.REGISTER, OC, J12)[13]),
                                               E11.stated_neff(ctx, H.REGISTER, OC, J12, idx, 12, k),
                                               int(ctx.numbers(H.REGISTER, OC, J12)[12])))
    exact_range(reg, "e12.j12.pool015", J12, takes(J12, 19, "351", "352"), lambda ctx: formed_pools(ctx, 12, 0.15),
                note="the level-0.15 pools that the units rule forms at J* = 12")
    fig(reg, "e12.j12.pool025", H.REGISTER, OC, J12, take(J12, 22, "1,674"),
        lambda ctx: min(formed_pools(ctx, 12, 0.25)), op=">=",
        note="'or more': the smallest level-0.25 pool that the units rule forms at J* = 12")
    _floor10(reg, 12, J12, takes(J12, 26, "0", "8"), takes(J12, 30, "35", "205"), takes(J12, 34, "2", "53"),
             takes(J12, 37, "55", "335"), lambda ctx: floor10(ctx, J12, 23))


# --- J* = 16 -----------------------------------------------------------------------------------
J16 = ("J* = 16: arm F (0.25, 0.25) (3 / 6 / 40) and arm A (0.15, 0.15) (1 / 4 / 49.8) are below 50 at every n_eff and "
       "enter through their level pools (level 0.15: 86-440; level 0.25: 1,618 or more); every other cell of level >= "
       "0.15 has E_c >= 50; at a floor of 0.10: arm A (0.10, 0.10) fewer than 1, arm A (0.10, 0.80) 9-44, arm G (0.10, "
       "0.80) 7-54, and the level-0.10 pool is 34 / 60 / 192, so that at n_eff 237")


def _j16(reg):
    dz_neff = lambda ctx: design(ctx).neff[16]  # noqa: E731
    for name, arm, pair, toks in (("f2525", "F", F25, takes(J16, 3, "3", "6", "40")),
                                  ("a1515", "A", A15, takes(J16, 8, "1", "4", "49.8"))):
        for i, tok in enumerate(toks):
            exact(reg, f"e12.j16.{name}.n{i}.f{min(pair):.2f}", J16, tok,
                  lambda ctx, arm=arm, pair=pair, i=i: one_ec(ctx, 16, arm, pair, own_floor(ctx, pair),
                                                              dz_neff(ctx)[i]),
                  note=f"at n_eff {i} of J* = 16, {OWN_NOTE}")
    fig(reg, "e12.j16.below50", H.REGISTER, OC, J16, take(J16, 11, "50"),
        lambda ctx: max(M.round_count(e) for arm, pair in (("F", F25), ("A", A15))
                        for e in cell_ecs(ctx, 16, arm, pair)), op="<",
        note="the largest E_c (six decimals) of the two cells at every floor and n_eff of J* = 16")
    exact_range(reg, "e12.j16.pool015", J16, takes(J16, 13, "86", "440"), lambda ctx: formed_pools(ctx, 16, 0.15),
                note="the level-0.15 pools that the units rule forms at J* = 16")
    fig(reg, "e12.j16.pool025", H.REGISTER, OC, J16, take(J16, 16, "1,618"),
        lambda ctx: min(formed_pools(ctx, 16, 0.25)), op=">=",
        note="'or more': the smallest level-0.25 pool that the units rule forms at J* = 16")
    fig(reg, "e12.j16.ge50", H.REGISTER, OC, J16, take(J16, 18, "50"),
        lambda ctx: smallest_count(ctx, 16, _f(ctx.numbers(H.REGISTER, OC, J16)[17]),
                                   (Exempt("F", F25, None, None, None), Exempt("A", A15, None, None, None))),
        note="'every other cell': the smallest E_c (six decimals) of the cells of level >= 0.15 but the two")
    f10 = lambda ctx: floor10(ctx, J16, 19)  # noqa: E731
    fig(reg, "e12.j16.a1010", H.REGISTER, OC, J16, take(J16, 22, "1"),
        lambda ctx: max(cell_ecs(ctx, 16, "A", A10, floors=[f10(ctx)])), op="<",
        note="'fewer than 1': the largest E_c of arm A (0.10, 0.10) at both omega over the n_eff of J* = 16")
    _floor10(reg, 16, J16, None, takes(J16, 25, "9", "44"), takes(J16, 29, "7", "54"), None, f10)
    for i, tok in enumerate(takes(J16, 32, "34", "60", "192")):
        exact(reg, f"e12.j16.pool010.n{i}", J16, tok,
              lambda ctx, i=i: level_pool(ctx, 16, dz_neff(ctx)[i], f10(ctx), 0.10),
              note="the sum of E_c of the level-0.10 cells at a floor of 0.10")

    def no_level10(ctx):
        """The smallest n_eff of J* = 16 at which no unit of the units rule holds a level-0.10 cell at a floor of
        0.10."""
        for ne in sorted(dz_neff(ctx)):
            if not any(abs(u.level - 0.10) < 1e-9 for u in M.kappa_units(counts(ctx, 16, ne, f10(ctx)))):
                return ne
        raise ValueError("the level-0.10 cells enter at every n_eff of J* = 16")
    exact(reg, "e12.j16.no_level010", J16, take(J16, 35, "237"), no_level10,
          note="the n_eff at which the level-0.10 cells do not enter (the smallest)")


# --- per-unit coverage --------------------------------------------------------------------------
COVER_A = ("0.92 / 0.95 / 0.96 / 0.96 / 0.97 at 50 / 125 / 250 / 500 / 1,000 assessable replicates, with a mean excess "
           "of 17% / 11% / 8% / 6% / 4%")
COVER_B = ("P(kappa_unit >= its true ratio) = 0.92 / 0.95 / 0.96 / 0.96 at 50 / 125 / 250 / 500 assessable replicates, "
           "with a mean excess of 17% / 11% / 8% / 6%")


def _coverage(reg):
    for part, anchor, k, cov, ex in (("a", COVER_A, 5, ("0.92", "0.95", "0.96", "0.96", "0.97"),
                                      ("17", "11", "8", "6", "4")),
                                     ("b", COVER_B, 4, ("0.92", "0.95", "0.96", "0.96"), ("17", "11", "8", "6"))):
        ctoks = takes(anchor, 0, *cov)
        etoks = takes(anchor, 2 * k, *ex)
        for i in range(k):
            def n_of(ctx, anchor=anchor, k=k, i=i):
                return int(ctx.numbers(H.REGISTER, OC, anchor)[k + i])
            fig(reg, f"e12.{part}.cover.{i}", H.REGISTER, OC, anchor, ctoks[i],
                lambda ctx, n_of=n_of, part=part: coverage(ctx, n_of(ctx), part),
                note="P(limit >= 1) of the percentile-bootstrap limit of an SD, at the trials that the head states")
            fig(reg, f"e12.{part}.excess.{i}", H.REGISTER, OC, anchor, etoks[i],
                lambda ctx, n_of=n_of, part=part: excess(ctx, n_of(ctx), part),
                note="the mean of 100 (limit - 1), at the trials that the head states")
        _head(reg, part, anchor, k)


def _head(reg, part, anchor, k):
    """The head of part 12a or 12b: its trials are read (:func:`trials`); its resamples are those of the criterion,
    and its bound on the Monte Carlo SE holds for the part's coverage rates and mean excesses."""
    head, first = HEADS[part]
    take(head, first, "300,000")                 # the trials, a number that the recomputation reads
    exact(reg, f"e12.{part}.head.resamples", head, take(head, first + 1, "2,000"),
          lambda ctx: ctx.numbers(H.REGISTER, CRITERION, KAPPA)[1],
          note="the resamples of the criterion, which the coverage model reads")

    def counts_of(ctx, anchor=anchor, k=k):
        return [int(v) for v in ctx.numbers(H.REGISTER, OC, anchor)[k:2 * k]]
    for what, note in (("cover", "the coverage rates: sqrt(p (1 - p) / trials) at the estimate p"),
                       ("excess", "the mean excesses as shares of the true ratio: the SE of the mean of limit - 1")):
        fig(reg, f"e12.{part}.head.se.{what}", H.REGISTER, OC, head, take(head, first + 2, "0.001"),
            lambda ctx, part=part, counts_of=counts_of, what=what: largest_se(ctx, part, counts_of, what), op="<=",
            note=f"'MC SE at most 0.001': the largest standard error of {note}, over the counts of the part")


# --- app.assoc_kappa_se_m: the P-latent cells ------------------------------------------------------
B_RANGES = ("with design-expected counts E_c of 323-350 at a floor of 0.10, 0.15 or 0.25 and about 160-180 at a floor "
            "of 0.50 at J* = 5 (322-350 and about 160-180 at J* = 8, 293-350 and 147-175 at J* = 12, 172-350 and "
            "86-175 at J* = 16), so no level pool is formed")
B_R = "at R = 700 every P-latent cell enters alone at each floor at which it qualifies"
B_85 = "since a cell with E_c of 85 or more almost never has fewer than 2 realised assessable replicates"


def latent_ecs(ctx, Js, floors) -> list:
    """E_c of every P-latent cell at each floor of ``floors`` at which it qualifies and each n_eff of the J* in Js,
    rounded to six decimals (``c4_model.round_count``, the criterion's rounding of each E_c), so that the 175 of the
    (0.50, 0.50) cells with symmetric truncated laws at a floor of 0.50 (pi = 0.25, and pi = 0.10 from n_eff 538 on)
    is not decided by the quadrature's last digit."""
    out = [M.round_count(e) for J in Js for ne in design(ctx).neff[J] for f in floors
           for _, e in counts(ctx, J, ne, f, latent=True)]
    if not out:
        raise ValueError(f"no P-latent cell at the floors {floors}")
    return out


def _latent(reg):
    def low(ctx):
        return [_f(v) for v in ctx.numbers(H.REGISTER, OC, B_RANGES)[2:5]]

    def high(ctx):
        return [_f(ctx.numbers(H.REGISTER, OC, B_RANGES)[7])]
    rows = ((5, takes(B_RANGES, 0, "323", "350"), takes(B_RANGES, 5, "160", "180"), "about"),
            (8, takes(B_RANGES, 9, "322", "350"), takes(B_RANGES, 11, "160", "180"), "about"),
            (12, takes(B_RANGES, 14, "293", "350"), takes(B_RANGES, 16, "147", "175"), "range"),
            (16, takes(B_RANGES, 19, "172", "350"), takes(B_RANGES, 21, "86", "175"), "range"))
    for J, ltoks, htoks, hkind in rows:
        exact_range(reg, f"e12.b.low.j{J}", B_RANGES, ltoks, lambda ctx, J=J: latent_ecs(ctx, (J,), low(ctx)),
                    note="the six P-latent cells at the floors 0.10, 0.15 and 0.25 and the n_eff of J*")
        exact_range(reg, f"e12.b.high.j{J}", B_RANGES, htoks, lambda ctx, J=J: latent_ecs(ctx, (J,), high(ctx)),
                    kind=hkind, note="the P-latent cells that qualify at a floor of 0.50, at the n_eff of J*")
    exact(reg, "e12.b.r", B_R, take(B_R, 0, "700"), lambda ctx: design(ctx).R["E"],
          note="the R of the arm-E named cells")
    fig(reg, "e12.b.min85", H.REGISTER, OC, B_85, take(B_85, 0, "85"),
        lambda ctx: min(latent_ecs(ctx, JS, M.CANDIDATES)), op=">=",
        note="'85 or more': the smallest E_c of a P-latent cell at every floor, n_eff and J*")
