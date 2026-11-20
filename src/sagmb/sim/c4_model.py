"""The C4 operating-characteristic model shared by register entries 10-13 of ``sim.switch_register``.

Entries 10-13 (``assoc.reliability_floor_rule``, ``assoc.m_latent_rule``, ``assoc.kappa_se_rule`` and
``assoc.partial_rule``) state their operating characteristics under one normal model of the assessable shares (register
entry 10, its operating characteristic; ``assoc.kappa_se_rule``, the design-expected counts):

* the split-averaged reliability estimate of a property is rel^ ~ N(rel, (0.75 k (1 - rel^2))^2 / n_eff), truncated to
  [max(-0.5, rel - 7 s), min(0.999, rel + 7 s)] (s the SD of this normal law; ``TRUNC_SD``, ``TRUNC_LOW`` and
  ``TRUNC_HIGH``) and renormalised there, as register entry 10 and ``assoc.kappa_se_rule`` state it;
* given rel^, a bootstrap replicate's rel* ~ N(g, (1.1 k (1 - g^2))^2 / n_eff) with g = g(rel^) = rel^ / (rel^ + a
  (1 - rel^)), a = 2.13 (``A_NOISE``), so that P(rel* <= 0) = Phi(-g / SD(rel*)); a property with rel^ <= 0 is never
  assessable;
* the two properties of a pair are independent, and a replicate is excluded when more than 25 of its B = 500
  bootstrap replicates have rel*_X <= 0 or rel*_Y <= 0 (the union count of ``assoc.bootstrap``): the exclusion factor
  is P(Bin(500, p_X + p_Y - p_X p_Y) <= 25);
* k = 1 for a continuous property and k = f^2 = pi (1 - pi) / phi(Phi^-1(pi))^2 for the tetrachoric rel^_M at
  prevalence pi (``tetrachoric_factor``);
* n_eff = |E4| / deff, the design deff 8.3 (``DEFF_MAIN``) unless a ``deff`` is passed; arm F (TF and target
  variance shares doubled, 0.4 and 0.2 against 0.2 and 0.1) has deff_F = 1 + 4 (deff - 1) on the same structure
  (``deff_arm_f``; 30.2 = ``DEFF_F`` at 8.3), so n_e = n_eff deff / deff_F there (``unit_neff``, ``expected_count``);
  arm G sits on another structure, n_e = n_eff |E1(J)| / |E1(J*)| in the register's projection (``KappaCell.size``;
  at the application, n_c(J) / n_eff from the assoc.e4 sizes).

The assessable share of a pair, P(rel^_X >= t_X, rel^_Y >= t_Y and the exclusion count <= 25), is integrated by one
of two methods, always passed as a parameter (``Law``), never held as a module state:

* ``EXACT`` (the stated law): composite Gauss-Legendre quadrature, 8 nodes per panel and panels of at most 0.25 SD, on
  [max(t, lower end), upper end], so that each threshold is an integration limit and no node lies on it; the exclusion
  factor is evaluated at the node pairs (``exclusion_ok``: ``scipy.special.bdtr(25, 500, p)``, 1 for p <= 0.003);
* ``GRID801`` (the planning grid; ``EVEN1600`` with 1,600 points): equally spaced points on the same interval, density
  weights normalised to sum 1, a point at or above the threshold counted in full, the exclusion factor by
  ``scipy.stats.binom.cdf``, the share not clipped (``Law``).  Kept to reproduce the planning figures; the keys state
  the exact law.

Model draws (``sim_floor``, ``sim_m_latent``, ``sim_partial``) draw, per Monte Carlo draw, the assessable counts of
every unit at its R from these shares (multinomial over the largest candidate at which a replicate is assessable for
entry 10, binomial for entries 11 and 13), then the events of each assessable replicate (non-coverage at rate
``p_fun(unit)``, equivalence claim at rate ``q_fun(unit)``) by binomial draws, and apply the rule's pools, bands and
vetoes with the Clopper-Pearson tables of ``shared.mc_interval`` (``cp_tables``: the count tables of
``sagmb.sim.intervals``, the largest count with upper limit <= 0.075 and the smallest with lower limit > 0.075, to
n = max(60,000, the design's total R)).  In entry 10 the arm-H pairs are independent units (``h_dep='indep'``) or,
for the dependence bound, the (L, M) pair repeats the (C, L) pair's counts and the pools with arm H take the
Korn-Graubard limit over replicate clusters (``h_dep='full'``, ``kg_upper``).  The order of the random calls is part
of the definition: a seed reproduces the planning draws of the same model.  Every simulation takes an explicit
``numpy.random.Generator`` or an integer seed (``numpy.random.default_rng(seed)``).

Units of the approved package: ``floor_units`` (39 units of entry 10: R = 1,000 in the arm-A units of levels 0.10, 0.15
and 0.25 and in the level-0.25 units of arms F and H, 500 otherwise), ``m_latent_units`` (12 arm-E units, R = 700),
``partial_units`` (4 arm-B units, R = 2,500 at (0.25, 0.25) and 1,000 at (0.50, 0.50)), ``kappa_cells`` and
``latent_kappa_cells`` (the rho = 0 cells of entry 12).  Entry 12 is not a pass/fail rule: ``expected_count`` gives
E_c = R_c s_c and ``kappa_units`` the units of the maximum, each E_c and each level-pool sum rounded to six decimals
before it is compared with 50 (``round_count``); ``sd_limit_trials`` simulates the percentile-bootstrap 97.5% limit
of an SD (normal values) behind the stated per-unit coverage; ``partial_enumeration`` is the exact enumeration of entry
13 at a floor of 0.50.

Design arithmetic only: nothing here reads a file, PRESPECIFIED or simulation output.  The constants are the numbers
the keys print; tests/sagmb/test_c4_model.py reproduces the planning outputs of this model at their seeds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from typing import Callable, Iterable, Mapping, NamedTuple, Sequence

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import special, stats

from . import intervals

# ----------------------------------------------------------------------------
# Constants (the numbers of register entries 10-13 and of the assoc rule keys)
# ----------------------------------------------------------------------------
A_NOISE = 2.13                   # bootstrap noise factor a of g(x) = x / (x + a (1 - x))
C_SPLIT = 0.75                   # SD(rel^) = 0.75 k (1 - rel^2) / sqrt(n_eff)
C_BOOT = 1.10                    # SD(rel*) = 1.1 k (1 - g^2) / sqrt(n_eff)
B_BOOT = 500                     # bootstrap replicates per replicate (assoc.bootstrap)
MAX_EXCLUDED = 25                # assessable: n_relstar_any <= 25 of the B = 500
TRUNC_SD = 7.0                   # rel^ truncated to rel +- 7 SD ...
TRUNC_LOW, TRUNC_HIGH = -0.5, 0.999   # ... and to [-0.5, 0.999]
GL_POINTS = 8                    # Gauss-Legendre nodes per panel
PANEL_SD = 0.25                  # largest panel width, in SDs of rel^
OK_P_MIN = 0.003                 # exclusion factor taken as 1 for p <= 0.003 (P(Bin(500, 0.003) > 25) < 1e-15)
CANDIDATES = (0.10, 0.15, 0.25, 0.50, 0.80)   # floor candidates of entry 10 (the design reliability levels)
PREVALENCES = (0.05, 0.10, 0.25)              # arm-E prevalences, the pi candidates of entry 11
BOUND = 0.075                    # an upper limit <= 0.075 licenses, a lower limit > 0.075 vetoes
CP_LEVEL = intervals.LEVEL       # two-sided Clopper-Pearson level of shared.mc_interval (0.95)
CP_NMAX = 60_000                 # Clopper-Pearson tables to n = max(60,000, the design's total R) (_design_tables)
DEFF_MAIN = 8.3                  # design deff of the main structure
DEFF_F = 1 + 4 * (DEFF_MAIN - 1)  # arm F: both variance shares doubled, 30.2
X_MIN_M = 0.25                   # entry 11: rel^_X >= max(floor, 0.25)
M_MIN = 0.50                     # entry 11: tetrachoric rel^_M >= max(floor, 0.50)
X_MIN_B = 0.25                   # entry 13: both residualised rel^ >= max(floor, 0.25)
R_E = 700                        # arm-E boot cells
R_B = (2500, 1000)               # arm-B boot cells at (0.25, 0.25) and (0.50, 0.50)
R_G = 200                        # arm-G boot cells
E_C_MIN = 50                     # entry 12: a cell enters alone when E_c >= 50, else through its level pool
E_C_DECIMALS = 6                 # ... each E_c and each pool sum rounded to six decimals before the comparison
NDRAW = 20_000                   # model draws per call (the planning unit; figures pool seeds)
CHUNK = 2_000                    # draws per block of sim_floor (part of the random-call order)
H_DEP = ("indep", "full")

GLX, GLW = leggauss(GL_POINTS)


def tetrachoric_factor(pi: float) -> float:
    """k = f^2 = pi (1 - pi) / phi(Phi^-1(pi))^2, the SD factor of a binary half-score at prevalence pi."""
    z = stats.norm.ppf(pi)
    return pi * (1 - pi) / stats.norm.pdf(z) ** 2


F2 = {pi: tetrachoric_factor(pi) for pi in PREVALENCES}


def _generator(rng) -> np.random.Generator:
    """An explicit Generator, or ``numpy.random.default_rng(seed)`` for an integer seed."""
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool):
        return np.random.default_rng(int(rng))
    raise TypeError(f"rng must be a numpy Generator or an integer seed, not {type(rng).__name__}")


# ----------------------------------------------------------------------------
# Clopper-Pearson tables (shared.mc_interval)
# ----------------------------------------------------------------------------
class CPTables(NamedTuple):
    """``xmax[n]``: the largest x with a Clopper-Pearson upper limit B(0.975; x + 1, n - x) <= bound (-1 if none;
    the upper limit is 1 at x = n); ``xmin[n]``: the smallest x with a lower limit B(0.025; x, n - x + 1) > bound
    (n + 1 if none; the lower limit is 0 at x = 0).  n = 0 has no interval, so xmax[0] = -1 and xmin[0] = 1 at every
    bound."""
    xmax: np.ndarray
    xmin: np.ndarray


@lru_cache(maxsize=4)
def _cp_tables(nmax: int, bound: float, level: float) -> CPTables:
    """``cp_tables`` on normalised arguments, so that every way of passing them shares one cache entry."""
    xmax = intervals.passing_table(nmax, bound, level)
    xmin = intervals.vetoing_table(nmax, bound, level)
    xmax.setflags(write=False)
    xmin.setflags(write=False)
    return CPTables(xmax, xmin)


def cp_tables(nmax: int = CP_NMAX, bound: float = BOUND, level: float = CP_LEVEL) -> CPTables:
    """Both tables for n = 0..nmax: ``passing_table`` and ``vetoing_table`` of ``sagmb.sim.intervals``, the count
    tables of ``shared.mc_interval`` (a bisection over x for every n at once, both limits increasing in x, run until
    it converges, so any finite nmax >= 0).  Each n is searched on its own, so a larger table extends a smaller one
    unchanged.  The Beta quantile levels are those of ``sagmb.sim.intervals``, the exact decimals (1 - level) / 2 and
    (1 + level) / 2 (0.025 and 0.975 at 0.95), so a level outside (0, 1), NaN included, is refused there (ValueError)
    at any nmax >= 1 (a table to n = 0 computes no limit).  Cached per (nmax, bound, level), however the arguments
    are passed; the arrays are read-only."""
    if not nmax >= 0:
        raise ValueError(f"nmax {nmax}: the tables run over n = 0..nmax, so nmax >= 0")
    return _cp_tables(int(nmax), float(bound), float(level))


def _design_tables(total) -> CPTables:
    """The tables of a design whose pools hold at most ``total`` replicates (its total R, twice R in
    ``partial_enumeration``): to n = max(60,000, total), the 60,000 tables for the approved package (total R at most
    32,000)."""
    return cp_tables(max(CP_NMAX, int(total)))


# ----------------------------------------------------------------------------
# The normal law of rel^ and its integration
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Law:
    """How the assessable share is integrated: ``method`` 'exact' (Gauss-Legendre, panels of at most ``panel`` SD,
    the threshold as an integration limit; the share clipped to [0, 1]) or 'grid' (``points`` equally spaced points, a
    point at or above the threshold counted in full).  A grid share is not clipped, so a share of 1 can exceed 1 by
    rounding (by about 1e-15, as the (0.50, 0.50) units of entry 13 do at a threshold of 0.25 on ``EVEN1600``):
    ``category_probs`` clips its category probabilities to [0, 1], and ``sim_m_latent`` and ``sim_partial`` clip the
    shares they draw from at 1."""
    method: str = "exact"
    panel: float = PANEL_SD
    points: int = 801

    def __post_init__(self):
        if self.method not in ("exact", "grid"):
            raise ValueError(f"unknown integration method {self.method!r} (exact or grid)")
        if self.method == "exact" and not self.panel > 0:
            raise ValueError("panel must be positive")
        if self.method == "grid" and self.points < 2:
            raise ValueError("a grid needs at least 2 points")


EXACT = Law()
GRID801 = Law("grid", points=801)
EVEN1600 = Law("grid", points=1600)


def attenuation(x, a: float = A_NOISE):
    """g(x) = x / (x + a (1 - x)), the mean of rel* given rel^ = x."""
    return x / (x + a * (1 - x))


def split_sd(rel: float, neff: float, sfac: float = 1.0):
    """SD of rel^: 0.75 k (1 - rel^2) / sqrt(n_eff)."""
    return C_SPLIT * sfac * (1 - rel ** 2) / np.sqrt(neff)


def _p_nonpositive(x: np.ndarray, neff: float, sfac: float, a: float) -> np.ndarray:
    """P(rel* <= 0 | rel^ = x); 1 where x <= 0."""
    gx = attenuation(np.clip(x, 1e-6, None), a)
    p0 = stats.norm.cdf(-gx / (C_BOOT * sfac * (1 - gx ** 2) / np.sqrt(neff)))
    p0[x <= 0] = 1.0
    return p0


def exclusion_ok(p) -> np.ndarray:
    """P(Bin(500, p) <= 25) (``scipy.special.bdtr``); 1 for p <= 0.003."""
    p = np.asarray(p, dtype=float)
    out = np.ones_like(p)
    m = p > OK_P_MIN
    out[m] = special.bdtr(MAX_EXCLUDED, B_BOOT, p[m])
    return out


def _bounds(rel: float, s: float) -> tuple[float, float]:
    return max(TRUNC_LOW, rel - TRUNC_SD * s), min(TRUNC_HIGH, rel + TRUNC_SD * s)


def quadrature_nodes(rel: float, neff: float, sfac: float, t: float, panel: float = PANEL_SD,
                     a: float = A_NOISE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nodes x, weights w (the truncated, renormalised normal density times the Gauss-Legendre weights) and
    P(rel* <= 0 | x) of the law of rel^ restricted to x >= t; empty arrays when t is at or above the upper end."""
    s = split_sd(rel, neff, sfac)
    lo, hi = _bounds(rel, s)
    z = stats.norm.cdf((hi - rel) / s) - stats.norm.cdf((lo - rel) / s)
    start = max(t, lo)
    if start >= hi:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    k = int(np.ceil((hi - start) / (panel * s)))
    e = np.linspace(start, hi, k + 1)
    mid, half = (e[:-1] + e[1:]) / 2, (e[1:] - e[:-1]) / 2
    x = (mid[:, None] + half[:, None] * GLX[None, :]).ravel()
    w = (half[:, None] * GLW[None, :]).ravel() * stats.norm.pdf(x, rel, s) / z
    return x, w, _p_nonpositive(x, neff, sfac, a)


def grid_points(rel: float, neff: float, sfac: float = 1.0, points: int = 801,
                a: float = A_NOISE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The planning grid: points x, weights (density normalised to sum 1) and P(rel* <= 0 | x)."""
    s = split_sd(rel, neff, sfac)
    lo, hi = _bounds(rel, s)
    xs = np.linspace(lo, hi, points)
    d = stats.norm.pdf(xs, rel, s)
    d /= d.sum()
    return xs, d, _p_nonpositive(xs, neff, sfac, a)


@lru_cache(maxsize=4)
def _grid_pair(rx, ry, nex, ney, sx, sy, points, a):
    """Grid points, weights and the union exclusion factor of a pair, shared by its thresholds (a few recent
    pairs: the matrix holds points^2 values)."""
    xa, da, pa = grid_points(rx, nex, sx, points, a)
    xb, db, pb = grid_points(ry, ney, sy, points, a)
    ok = stats.binom.cdf(MAX_EXCLUDED, B_BOOT, pa[:, None] + pb[None, :] - pa[:, None] * pb[None, :])
    return xa, da, xb, db, ok


@lru_cache(maxsize=None)
def _pair_share(rx, ry, tx, ty, nex, ney, sx, sy, union, law, a) -> float:
    if law.method == "exact":
        xa, wa, pa = quadrature_nodes(rx, nex, sx, tx, law.panel, a)
        xb, wb, pb = quadrature_nodes(ry, ney, sy, ty, law.panel, a)
        if xa.size == 0 or xb.size == 0:
            v = 0.0
        elif union:
            v = float((np.outer(wa, wb) * exclusion_ok(pa[:, None] + pb[None, :] - pa[:, None] * pb[None, :])).sum())
        else:
            v = float((wa * exclusion_ok(pa)).sum() * (wb * exclusion_ok(pb)).sum())
        if not -1e-9 < v < 1 + 1e-9:
            raise RuntimeError(f"assessable share {v} outside [0, 1] (quadrature failure)")
        return min(max(v, 0.0), 1.0)              # a share of 1 can exceed 1 by rounding (about 1e-12)
    if union:
        xa, da, xb, db, ok = _grid_pair(rx, ry, nex, ney, sx, sy, law.points, a)
        return float((np.outer(da * (xa >= tx), db * (xb >= ty)) * ok).sum())
    xa, da, pa = grid_points(rx, nex, sx, law.points, a)
    xb, db, pb = grid_points(ry, ney, sy, law.points, a)
    oka = stats.binom.cdf(MAX_EXCLUDED, B_BOOT, pa)
    okb = stats.binom.cdf(MAX_EXCLUDED, B_BOOT, pb)
    return float((da * oka * (xa >= tx)).sum() * (db * okb * (xb >= ty)).sum())


def pair_share(rx: float, ry: float, tx: float, ty: float, nex: float, ney: float | None = None, sx: float = 1.0,
               sy: float = 1.0, union: bool = True, law: Law = EXACT, a: float = A_NOISE) -> float:
    """P(rel^_X >= tx, rel^_Y >= ty and the replicate passes the exclusion rule) for design reliabilities (rx, ry) at
    n_eff (nex, ney), SD factors k = (sx, sy); ``union=False`` applies the 25-of-500 rule to each property
    separately (the per-property variant, for comparison only).  Cached."""
    ney = nex if ney is None else ney
    return _pair_share(float(rx), float(ry), float(tx), float(ty), float(nex), float(ney), float(sx), float(sy),
                       bool(union), law, float(a))


# ----------------------------------------------------------------------------
# Entry 10: assoc.reliability_floor_rule
# ----------------------------------------------------------------------------
class FloorUnit(NamedTuple):
    """A unit of entry 10: arm 'A', 'F', 'HCL' or 'HLM' (the two pairs of an arm-H cell), design reliabilities,
    rho, omega (arm A; 0 elsewhere) and R."""
    arm: str
    rel_x: float
    rel_y: float
    rho: float
    omega: float
    R: int

    @property
    def level(self) -> float:
        return min(self.rel_x, self.rel_y)


def floor_units() -> list[FloorUnit]:
    """The 39 units of the approved package in the planning order (the order of the random calls): the arm-A boot
    cells (omega 0: rho 0 and 0.2 for 8 pairs and rho 0.5 for the 5 equal pairs; omega 0.3: rho 0 and 0.2 for
    (0.10, 0.10), (0.25, 0.25) and (0.50, 0.50)), arm F and arm H (each pair a unit); R = 1,000 at levels 0.10-0.25
    in arm A and at level 0.25 in arms F and H, 500 otherwise.  Levels 0.10 / 0.15 / 0.25 / 0.50 / 0.80 hold 7 / 5 /
    13 / 11 / 3 units."""
    pairs = [(0.10, 0.10), (0.15, 0.15), (0.25, 0.25), (0.50, 0.50), (0.80, 0.80), (0.10, 0.80), (0.25, 0.80),
             (0.15, 0.80)]
    raw = []
    for (x, y) in pairs:
        for rho in (0.0, 0.2):
            raw.append(("A", x, y, rho, 0.0))
        if x == y:
            raw.append(("A", x, y, 0.5, 0.0))
    for (x, y) in [(0.10, 0.10), (0.25, 0.25), (0.50, 0.50)]:
        for rho in (0.0, 0.2):
            raw.append(("A", x, y, rho, 0.3))
    for (x, y) in [(0.25, 0.25), (0.50, 0.50)]:
        for rho in (0.0, 0.2):
            raw.append(("F", x, y, rho, 0.0))
    for r in (0.25, 0.50):
        for rho in (0.0, 0.2):
            for pair in ("CL", "LM"):
                raw.append(("H" + pair, r, r, rho, 0.0))
    out = []
    for (arm, x, y, rho, om) in raw:
        lv = min(x, y)
        R = 1000 if (lv <= 0.25 and (arm == "A" or lv == 0.25)) else 500
        out.append(FloorUnit(arm, x, y, rho, om, R))
    return out


def with_r(units: Iterable, levels: Iterable[float], r_new: int, arms: Iterable[str] = ("A", "F", "HCL", "HLM")
           ) -> list:
    """The units with R = ``r_new`` in the units of the given levels and arms (a restated design)."""
    levels, arms = tuple(levels), tuple(arms)
    return [u._replace(R=r_new) if (min(u.rel_x, u.rel_y) in levels and u.arm in arms) else u for u in units]


def deff_arm_f(deff: float = DEFF_MAIN) -> float:
    """deff_F = 1 + 4 (deff - 1), the deff of arm F on a structure of deff ``deff``: assoc.kappa_se_rule has deff_c - 1
    = (P_T / |E4|) s_T^2 + (P_G / |E4|) s_G^2 on the cell's structure, and the shares of arm F (0.4 and 0.2) are twice
    those of the other arms (0.2 and 0.1); 30.2 at the design deff 8.3.  A deff below 1, which no structure has, is
    refused."""
    if not deff >= 1:
        raise ValueError(f"deff must be at least 1 (deff = 1 + (P_T / |E4|) s_T^2 + (P_G / |E4|) s_G^2), not {deff}")
    return 1 + 4 * (deff - 1)


def unit_neff(u, neff: float, deff: float = DEFF_MAIN) -> float:
    """n_eff of a unit, for n_eff = |E4| / deff on the main structure: n_eff deff / deff_F in arm F (``deff_arm_f``;
    n_eff 8.3 / 30.2 at the design deff), n_eff otherwise."""
    deff_f = deff_arm_f(deff)
    return neff * deff / deff_f if u[0] == "F" else neff


def category_probs(u, neff: float, law: Law = EXACT, a: float = A_NOISE, deff: float = DEFF_MAIN) -> np.ndarray:
    """P(category k) for k = 0..5: 0 = not assessable at 0.10, k = the k-th candidate is the largest at which the
    replicate is assessable (both rel^ >= the candidate and the exclusion rule); n_eff of deff ``deff``."""
    ne = unit_neff(u, neff, deff)
    S = np.array([pair_share(u[1], u[2], c, c, ne, law=law, a=a) for c in CANDIDATES])
    S = np.minimum.accumulate(S)
    probs = np.empty(len(CANDIDATES) + 1)
    probs[0] = 1 - S[0]
    for k in range(len(CANDIDATES)):
        probs[k + 1] = S[k] - (S[k + 1] if k + 1 < len(CANDIDATES) else 0.0)
    probs = np.clip(probs, 0, 1)
    return probs / probs.sum()


def kg_upper(n_single, x_single, n_pair, x_pair) -> np.ndarray:
    """Korn-Graubard 95% upper limit (shared.mc_interval) of a pool of ``n_single`` single tests (``x_single``
    events) and ``n_pair`` clusters of two tests with identical events (``x_pair`` clusters with two events): p = X /
    N, v = R_+/(R_+ - 1) sum (x_r - p m_r)^2 / N^2 over the R_+ = n_single + n_pair clusters, n_eff = min(N, p (1 -
    p) / v) (R_+ at p = 0 or 1), upper limit B(0.975; p n_eff + 1, n_eff - p n_eff); 1 for an empty pool; a pool with
    R_+ < 2 has no Korn-Graubard interval and returns 0.975 (p = 0) or about 1 (p = 1), so it never licenses.
    Vectorised."""
    N = n_single + 2 * n_pair
    X = x_single + 2 * x_pair
    Rc = n_single + n_pair
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(N > 0, X / np.maximum(N, 1), 0.0)
        ss = (x_single * (1 - p) ** 2 + (n_single - x_single) * p ** 2
              + 4 * (x_pair * (1 - p) ** 2 + (n_pair - x_pair) * p ** 2))
        v = np.where(Rc > 1, Rc / np.maximum(Rc - 1, 1) * ss / np.maximum(N, 1) ** 2, np.inf)
        neff = np.where((p > 0) & (p < 1), np.minimum(N, p * (1 - p) / v), Rc)
        neff = np.maximum(neff, 1e-9)
        xe = p * neff
        up = stats.beta.ppf(0.975, xe + 1, np.maximum(neff - xe, 1e-9))
    return np.where(N > 0, up, 1.0)


RateFn = Callable[[Sequence], float]


def nominal_noncoverage(u) -> float:
    """Nominal non-coverage 0.05 in every unit."""
    return 0.05


def nominal_claim_floor(u) -> float:
    """Entry 10 at nominal: equivalence-claim rate 0.05 in the rho = 0.2 units of level >= 0.50, 0 elsewhere (an
    equivalence claim at rho = 0.2 is taken as impossible below level 0.50 at the design n; inference)."""
    return (0.05 if min(u[1], u[2]) >= 0.5 else 0.0) if u[3] == 0.2 else 0.0


def sim_floor(units: Sequence[FloorUnit], neff: float, p_fun: RateFn, q_fun: RateFn, rng, ndraw: int = NDRAW,
              h_dep: str = "indep", law: Law = EXACT, a: float = A_NOISE, deff: float = DEFF_MAIN
              ) -> tuple[np.ndarray, np.ndarray]:
    """Model draws of entry 10: (floors, pass_k), the floor of each draw (NaN for 'none') and whether each candidate
    passes its criteria (i)-(v).  ``h_dep`` 'indep': the two arm-H pairs are independent units with Clopper-Pearson
    pools; 'full': the (L, M) pair repeats the (C, L) pair's counts and every pool with arm-H units takes
    ``kg_upper`` (an arm-H replicate is one cluster of two identical tests), the dependence bound.  ``deff``: the
    deff of n_eff (``unit_neff``)."""
    if h_dep not in H_DEP:
        raise ValueError(f"h_dep must be one of {H_DEP}")
    rg = _generator(rng)
    nu, K = len(units), len(CANDIDATES)
    probs = np.array([category_probs(u, neff, law, a, deff) for u in units])
    R = np.array([u[5] for u in units])
    cp = _design_tables(R.sum())                    # no pool holds more than the total R
    XMAX, XMIN = cp.xmax, cp.xmin
    pv = np.array([p_fun(u) for u in units])
    qv = np.array([q_fun(u) for u in units])
    is_eq = np.array([u[3] == 0.2 for u in units])
    lvl = np.array([min(u[1], u[2]) for u in units])
    arm_a = np.array([u[0] == "A" for u in units])
    is_h = np.array([u[0].startswith("H") for u in units])
    is_hlm = np.array([u[0] == "HLM" for u in units])
    twin = {}
    for i, u in enumerate(units):
        if u[0] == "HLM":
            for j, v in enumerate(units):
                if v[0] == "HCL" and tuple(v[1:5]) == tuple(u[1:5]):
                    twin[i] = j
    floors = np.full(ndraw, np.nan)
    pass_k = np.zeros((ndraw, K), bool)

    def pool_ok(mask, n_u, x_u):
        if h_dep == "full" and (mask & is_h).any():
            single, hcl = mask & ~is_h, mask & is_h & ~is_hlm
            return kg_upper((n_u * single).sum(1), (x_u * single).sum(1), (n_u * hcl).sum(1),
                            (x_u * hcl).sum(1)) <= BOUND
        N, X = (n_u * mask).sum(1), (x_u * mask).sum(1)
        return (N > 0) & (X <= XMAX[N])

    for d0 in range(0, ndraw, CHUNK):
        nd = min(CHUNK, ndraw - d0)
        cats = np.stack([rg.multinomial(R[i], probs[i], size=nd) for i in range(nu)], 1)[:, :, 1:]
        x_nc = rg.binomial(cats, pv[None, :, None])
        x_eq = rg.binomial(cats, qv[None, :, None])
        if h_dep == "full":
            for i, j in twin.items():
                cats[:, i] = cats[:, j]
                x_nc[:, i] = x_nc[:, j]
                x_eq[:, i] = x_eq[:, j]
        # counts at candidate j: the replicates whose largest assessable candidate is j or above
        n_at = np.flip(np.cumsum(np.flip(cats, 2), 2), 2)
        nc_at = np.flip(np.cumsum(np.flip(x_nc, 2), 2), 2)
        eq_at = np.flip(np.cumsum(np.flip(x_eq, 2), 2), 2)
        res = np.zeros((nd, K), bool)
        for j, r in enumerate(CANDIDATES):
            n_u, x_u, e_u = n_at[:, :, j], nc_at[:, :, j], eq_at[:, :, j]
            ok = pool_ok(np.ones(nu, bool), n_u, x_u) & pool_ok(is_eq, n_u, e_u)           # (i)
            ok &= pool_ok((lvl <= r + 1e-9) & arm_a, n_u, x_u)                             # (ii)
            fh_lv = [lv for lv in sorted(set(lvl[~arm_a])) if lv >= r - 1e-9]
            if fh_lv:                                                                     # (iii), not at 0.80
                ok &= pool_ok((~arm_a) & (np.abs(lvl - fh_lv[0]) < 1e-9), n_u, x_u)
            ok &= pool_ok(is_eq & (lvl >= max(r, 0.5) - 1e-9), n_u, e_u)                   # (iv)
            veto = ((n_u > 0) & (x_u >= XMIN[n_u])).any(1) | ((n_u > 0) & is_eq & (e_u >= XMIN[n_u])).any(1)
            res[:, j] = ok & ~veto                                                        # (v)
        pass_k[d0:d0 + nd] = res
        first = np.where(res.any(1), res.argmax(1), -1)
        floors[d0:d0 + nd] = np.where(first >= 0, np.array(CANDIDATES)[np.clip(first, 0, K - 1)], np.nan)
    return floors, pass_k


def floor_summary(floors: np.ndarray, pass_k: np.ndarray) -> dict:
    """The entry-10 figures of a set of draws: per-candidate P(pass), P(floor = c) for each candidate, P(floor <=
    0.15), P(floor <= 0.25) and P(none), with the number of draws n."""
    fl = np.asarray(floors, dtype=float)
    out = {"n": int(fl.size), "pass": [float(v) for v in np.asarray(pass_k).mean(0)]}
    out["floor"] = {c: float(np.mean(fl == c)) for c in CANDIDATES}
    out["le_0.15"] = float(np.mean(fl <= 0.15))
    out["le_0.25"] = float(np.mean(fl <= 0.25))
    out["none"] = float(np.mean(np.isnan(fl)))
    return out


# ----------------------------------------------------------------------------
# Entry 11: assoc.m_latent_rule
# ----------------------------------------------------------------------------
class LatentUnit(NamedTuple):
    """An arm-E P-latent unit: prevalence pi, rel_X, latent rel_Y of M, rho and R."""
    pi: float
    rel_x: float
    rel_m: float
    rho: float
    R: int


def m_latent_units(R: int = R_E) -> list[LatentUnit]:
    """The 12 arm-E boot cells in the planning order: pi x rho in {0, 0.2} x (rel_X, latent rel_Y) in {(0.25, 0.80),
    (0.50, 0.50)}."""
    return [LatentUnit(pi, x, m, rho, R) for pi in PREVALENCES for rho in (0.0, 0.2)
            for (x, m) in ((0.25, 0.80), (0.50, 0.50))]


def nominal_claim_m_latent(u) -> float:
    """Entry 11 at nominal: equivalence-claim rate 0.05 in the rho = 0.2 units."""
    return 0.05 if u[3] == 0.2 else 0.0


def latent_share(u, floor: float, neff: float, x_min: float = X_MIN_M, law: Law = EXACT, a: float = A_NOISE
                 ) -> float:
    """Assessable share of an arm-E unit at the floor: rel^_X >= max(floor, x_min), tetrachoric rel^_M >= max(floor,
    0.50) with the SD factor f^2 of its prevalence, and the exclusion rule."""
    return pair_share(u[1], u[2], max(floor, x_min), max(floor, M_MIN), neff, sy=F2[u[0]], law=law, a=a)


def sim_m_latent(floor: float, neff: float, p_fun: RateFn, q_fun: RateFn, rng, R: int = R_E,
                 x_min: float = X_MIN_M, ndraw: int = NDRAW, law: Law = EXACT, a: float = A_NOISE
                 ) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Model draws of entry 11 at a floor: (shares of the qualifying units, pi_min per draw with NaN where no pi
    passes, so that app.assoc_m_assessable is ``~isnan``), the shares at most 1 (``Law``); (None, None) when no unit
    qualifies (a floor of 0.80)."""
    rg = _generator(rng)
    us = [u for u in m_latent_units(R) if min(u[1], u[2]) >= floor - 1e-9]
    if not us:
        return None, None
    # a grid share can exceed 1 by rounding; the exact law clips in _pair_share
    sh = np.minimum([latent_share(u, floor, neff, x_min, law, a) for u in us], 1.0)
    R_ = np.array([u[4] for u in us])
    cp = _design_tables(R_.sum())
    XMAX, XMIN = cp.xmax, cp.xmin
    n = rg.binomial(R_[None, :], sh[None, :], size=(ndraw, len(us)))
    pv = np.array([p_fun(u) for u in us])
    qv = np.array([q_fun(u) for u in us])
    xnc = rg.binomial(n, pv[None, :])
    xeq = rg.binomial(n, qv[None, :])
    pis = np.array([u[0] for u in us])
    iseq = np.array([u[3] == 0.2 for u in us])
    pimin = np.full(ndraw, np.nan)
    for pi in sorted(PREVALENCES, reverse=True):          # descending, so the smallest passing pi is kept
        pool = pis >= pi - 1e-9
        band = np.abs(pis - pi) < 1e-9
        Np, Xp = (n * pool).sum(1), (xnc * pool).sum(1)
        Ne, Xe = (n * (pool & iseq)).sum(1), (xeq * (pool & iseq)).sum(1)
        Nb, Xb = (n * band).sum(1), (xnc * band).sum(1)
        ok = (Np > 0) & (Xp <= XMAX[Np]) & (Ne > 0) & (Xe <= XMAX[Ne]) & (Nb > 0) & (Xb <= XMAX[Nb])
        veto = (pool & (n > 0) & (xnc >= XMIN[n])).any(1) | (pool & iseq & (n > 0) & (xeq >= XMIN[n])).any(1)
        pimin = np.where(ok & ~veto, pi, pimin)
    return sh, pimin


# ----------------------------------------------------------------------------
# Entry 13: assoc.partial_rule
# ----------------------------------------------------------------------------
class PartialUnit(NamedTuple):
    """An arm-B P-partial-half unit: the residualised design reliabilities, rho and R."""
    rel_x: float
    rel_y: float
    rho: float
    R: int


def partial_units(floor: float, R: int = R_B[1], R_low: int | None = R_B[0]) -> list[PartialUnit]:
    """The arm-B units with min(rel) >= floor, in the planning order; R at (0.50, 0.50), ``R_low`` at (0.25, 0.25)
    (``None``: R there too)."""
    return [PartialUnit(x, x, rho, (R_low if (R_low and x == 0.25) else R)) for x in (0.25, 0.50)
            for rho in (0.0, 0.2) if x >= floor - 1e-9]


def nominal_claim_partial(u) -> float:
    """The nominal of the planning runs of entry 13: equivalence-claim rate 0.05 in the rho = 0.2 unit at (0.50, 0.50),
    0 at (0.25, 0.25).  The entry itself takes 0.05 in both rho = 0.2 units."""
    return (0.05 if u[0] >= 0.5 else 0.0) if u[2] == 0.2 else 0.0


def sim_partial(floor: float, neff: float, p_fun: RateFn, q_fun: RateFn, rng, R: int = R_B[1],
                R_low: int | None = R_B[0], x_min: float = X_MIN_B, ndraw: int = NDRAW, law: Law = EXACT,
                a: float = A_NOISE) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Model draws of entry 13 at a floor: (shares, app.assoc_partial_testable per draw), the shares at most 1
    (``Law``); (None, None) when no unit qualifies.  Assessable: both residualised rel^ >= max(floor, x_min) and the
    exclusion rule; the band is the units at the lowest design reliability among them."""
    rg = _generator(rng)
    t = max(floor, x_min)
    us = partial_units(floor, R, R_low)
    if not us:
        return None, None
    # a grid share can exceed 1 by rounding; the exact law clips in _pair_share
    sh = np.minimum([pair_share(u[0], u[1], t, t, neff, law=law, a=a) for u in us], 1.0)
    R_ = np.array([u[3] for u in us])
    cp = _design_tables(R_.sum())
    XMAX, XMIN = cp.xmax, cp.xmin
    n = rg.binomial(R_[None, :], sh[None, :], size=(ndraw, len(us)))
    pv = np.array([p_fun(u) for u in us])
    qv = np.array([q_fun(u) for u in us])
    xnc = rg.binomial(n, pv[None, :])
    xeq = rg.binomial(n, qv[None, :])
    lv = np.array([u[0] for u in us])
    iseq = np.array([u[2] == 0.2 for u in us])
    band = lv == lv.min()
    Np, Xp = n.sum(1), xnc.sum(1)
    Ne, Xe = (n * iseq).sum(1), (xeq * iseq).sum(1)
    Nb, Xb = (n * band).sum(1), (xnc * band).sum(1)
    ok = (Np > 0) & (Xp <= XMAX[Np]) & (Ne > 0) & (Xe <= XMAX[Ne]) & (Nb > 0) & (Xb <= XMAX[Nb])
    veto = ((n > 0) & (xnc >= XMIN[n])).any(1) | (iseq & (n > 0) & (xeq >= XMIN[n])).any(1)
    return sh, ok & ~veto


def partial_enumeration(share: float, R: int = R_B[1], p: float = 0.05, q: float = 0.05) -> float:
    """P(app.assoc_partial_testable) at a floor of 0.50 by exact enumeration: the two (0.50, 0.50) units (rho 0 and
    rho 0.2) with assessable share ``share`` at R, non-coverage p in both and claim rate q in the rho = 0.2 unit;
    the pool and band (both units) by convolution of the unvetoed event counts, assessable counts with probability
    <= 1e-14 (and 0) left out.  A share outside [0, 1], NaN included, is refused (ValueError): ``scipy.stats.binom``
    would keep no assessable count there and the enumeration would return 0."""
    if not 0 <= share <= 1:
        raise ValueError(f"share {share} is not a probability")
    cp = _design_tables(2 * R)                      # the pool of both units holds at most 2 R
    XMAX, XMIN = cp.xmax, cp.xmin
    ns = np.arange(R + 1)
    pn = stats.binom.pmf(ns, R, share)
    keep = [int(n) for n in ns[pn > 1e-14] if n > 0]
    trunc, claim_ok = {}, {}
    for n in keep:
        x = np.arange(min(n, XMIN[n] - 1) + 1)
        trunc[n] = stats.binom.pmf(x, n, p)
        x = np.arange(n + 1)
        pe = stats.binom.pmf(x, n, q)
        claim_ok[n] = float(pe[(x <= XMAX[n]) & (x < XMIN[n])].sum())
    tot = 0.0
    for n1 in keep:
        for n2 in keep:
            conv = np.convolve(trunc[n1], trunc[n2])
            xm = XMAX[n1 + n2]
            s = float(conv[:xm + 1].sum()) if xm >= 0 else 0.0
            tot += pn[n1] * pn[n2] * s * claim_ok[n2]
    return tot


# ----------------------------------------------------------------------------
# Entry 12: assoc.kappa_se_rule (design-expected counts and units)
# ----------------------------------------------------------------------------
class KappaCell(NamedTuple):
    """A rho = 0 boot cell of entry 12: estimator 'P' or 'P-latent'; arm 'A', 'F', 'HCL', 'HLM' (the two pairs of an
    arm-H cell), 'G' or 'E'; design reliabilities (latent rel_Y in arm E); R; ``size`` = n_e / n_eff of the cell's
    structure (arm G: |E1(J)| / |E1(J*)| in the register's projection, and at the application n_c(J) / n_eff from the
    assoc.e4 sizes; 1 elsewhere, arm F taking its deff from ``expected_count``); ``J`` (arm G), ``pi`` (arm E) and
    ``omega`` (arm A: 0 or 0.3)."""
    estimator: str
    arm: str
    rel_x: float
    rel_y: float
    R: int
    size: float = 1.0
    J: int | None = None
    pi: float | None = None
    omega: float = 0.0

    @property
    def level(self) -> float:
        return min(self.rel_x, self.rel_y)


def kappa_cells(arm_g_sizes: Mapping[int, float]) -> list[KappaCell]:
    """The P cells of entry 12 under the approved package: arm A at omega 0 (8 pairs) and 0.3 ((0.10, 0.10), (0.25,
    0.25), (0.50, 0.50)), R = 1,000 at levels <= 0.25 and 500 above; arm F (R = 1,000 at (0.25, 0.25), 500 at (0.50,
    0.50)); arm H, each pair (R = 1,000 at rel 0.25, 500 at 0.50); arm G at R = 200 for each structure J of
    ``arm_g_sizes`` (J -> n_e / n_eff, the J candidates other than the main structure with |E4(J)| >= 200) at (0.25,
    0.25), (0.50, 0.50) and (0.10, 0.80)."""
    def r_of(x, y):
        return 1000 if min(x, y) <= 0.25 else 500
    cells = [KappaCell("P", "A", x, y, r_of(x, y)) for (x, y) in
             [(0.10, 0.10), (0.15, 0.15), (0.25, 0.25), (0.50, 0.50), (0.80, 0.80), (0.10, 0.80), (0.15, 0.80),
              (0.25, 0.80)]]
    cells += [KappaCell("P", "A", x, y, r_of(x, y), omega=0.3) for (x, y) in [(0.10, 0.10), (0.25, 0.25),
                                                                               (0.50, 0.50)]]
    cells += [KappaCell("P", "F", x, y, r_of(x, y)) for (x, y) in [(0.25, 0.25), (0.50, 0.50)]]
    for rel in (0.25, 0.50):
        cells += [KappaCell("P", "HCL", rel, rel, r_of(rel, rel)), KappaCell("P", "HLM", rel, rel, r_of(rel, rel))]
    for J, size in arm_g_sizes.items():
        cells += [KappaCell("P", "G", x, y, R_G, float(size), J=int(J)) for (x, y) in
                  [(0.25, 0.25), (0.50, 0.50), (0.10, 0.80)]]
    return cells


def latent_kappa_cells(pi_min: float, R: int = R_E) -> list[KappaCell]:
    """The P-latent cells of entry 12: the arm-E rho = 0 cells with pi >= app.assoc_m_pi_min."""
    return [KappaCell("P-latent", "E", x, m, R, pi=pi) for pi in PREVALENCES if pi >= pi_min - 1e-9
            for (x, m) in ((0.25, 0.80), (0.50, 0.50))]


def expected_count(cell: KappaCell, floor: float, neff: float, law: Law = EXACT, a: float = A_NOISE,
                   deff: float = DEFF_MAIN) -> float | None:
    """E_c = R_c s_c at the floor, from design quantities only (None for a cell below the floor), for n_eff = |E4(J*)|
    / deff on the main structure: a P cell at the thresholds (floor, floor) and n_e = n_eff x size, times deff /
    deff_F in arm F (``deff_arm_f``: n_c = |E4| / deff_F as assoc.kappa_se_rule defines it, 8.3 / 30.2 at the design
    deff); a P-latent cell at (max(floor, 0.25), max(floor, 0.50)) with the tetrachoric factor of its prevalence."""
    deff_f = deff_arm_f(deff)
    if cell.level < floor - 1e-9:
        return None
    if cell.estimator == "P-latent":
        s = pair_share(cell.rel_x, cell.rel_y, max(floor, X_MIN_M), max(floor, M_MIN), neff, sy=F2[cell.pi], law=law,
                       a=a)
    else:
        n_e = neff * cell.size * (deff / deff_f if cell.arm == "F" else 1.0)
        s = pair_share(cell.rel_x, cell.rel_y, floor, floor, n_e, law=law, a=a)
    return cell.R * s


def round_count(x: float, decimals: int = E_C_DECIMALS) -> float:
    """x rounded half up to ``decimals`` decimals (of its shortest decimal representation), as each E_c and each
    pool sum is rounded before it is compared with 50."""
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


class KappaUnit(NamedTuple):
    """A unit of the maximum of entry 12: kind 'cell' or 'pool', its design level, its cells and its E_c (the sum of
    E_c for a pool; unrounded)."""
    kind: str
    level: float
    cells: tuple
    expected: float


def pool_label(estimator: str, level: float) -> str:
    """'pool=P,level=<l>' or 'pool=P-latent,level=<l>', <l> in shortest round-trip decimal."""
    return f"pool={estimator},level={float(level)!r}"


def kappa_units(counts: Iterable[tuple[KappaCell, float]], threshold: float = E_C_MIN) -> list[KappaUnit]:
    """The units of the maximum given (cell, E_c) for the cells of one estimator at the floor: every cell with
    round_count(E_c) >= 50, and, at each design level where some cell has round_count(E_c) < 50, the level pool of
    every cell at that level when round_count(sum of their E_c) >= 50.  Cells first (in input order), then pools by
    level."""
    counts = [(c, float(e)) for c, e in counts if e is not None]
    out = [KappaUnit("cell", c.level, (c,), e) for c, e in counts if round_count(e) >= threshold]
    by_level: dict[float, list] = {}
    for c, e in counts:
        by_level.setdefault(c.level, []).append((c, e))
    for lv in sorted(by_level):
        members = by_level[lv]
        if any(round_count(e) < threshold for _, e in members):
            tot = math.fsum(e for _, e in members)
            if round_count(tot) >= threshold:
                out.append(KappaUnit("pool", lv, tuple(c for c, _ in members), tot))
    return out


def sd_limit_trials(n: int, trials: int, rng, resamples: int = 2000, chunk: int = 500, q: float = 0.975
                    ) -> np.ndarray:
    """Percentile-bootstrap ``q`` limits of the SD (ddof 1) of n standard normal values in each of ``trials`` trials
    (true SD 1), ``resamples`` resamples drawn in blocks of ``chunk``: the per-unit coverage model of entry 12
    (P(limit >= 1) and the mean excess, limit - 1)."""
    rg = _generator(rng)
    ks = np.empty(trials)
    for it in range(trials):
        z = rg.normal(size=n)
        sd = np.empty(resamples)
        for b0 in range(0, resamples, chunk):
            m = min(chunk, resamples - b0)
            idx = rg.integers(0, n, size=(m, n))
            sd[b0:b0 + m] = z[idx].std(axis=1, ddof=1)
        ks[it] = np.quantile(sd, q)
    return ks


# ----------------------------------------------------------------------------
# Sizes
# ----------------------------------------------------------------------------
def neff_projected(e4_main: float, J: int, e1: Mapping[int, int], deff: float = DEFF_MAIN, J_ref: int = 5) -> int:
    """n_eff at J* = J for a planning size |E4(J_ref)| = e4_main, with E4 projected as |E4(J_ref)| |E1(J)| / |E1(J_ref)|
    (the assumption the register states), divided by deff and rounded to an integer as the stated n_eff are."""
    return int(round(e4_main * e1[J] / e1[J_ref] / deff))


def arm_g_sizes(J_main: int, e1: Mapping[int, int], e4: Mapping[int, float] | None = None, min_size: int = 200
                ) -> dict[int, float]:
    """Arm-G structures of the main structure J_main: every other J candidate (with |E4(J)| >= 200 when ``e4`` gives
    the sizes), n_e / n_eff = |E1(J)| / |E1(J_main)| (the register's projection)."""
    return {J: e1[J] / e1[J_main] for J in sorted(e1) if J != J_main and (e4 is None or e4[J] >= min_size)}
