"""Design-threshold checks of sim.replicate_policy (D): register entries 1, 2, 3 and 6 of sim.switch_register, and
entries 10, 11 and 13 as the committed arithmetic test classifies them.

sim.replicate_policy (D) computes, before PRESPECIFIED is written, every design quantity on which a switching rule's
operating characteristic depends and which only the design and the pinned inputs give (an expected testable
fraction, a pool share, a per-replicate FDP SD).  A quantity that misses the threshold its rule key states freezes
the entry with its low-resolution flag and that figure; the figure, the R that would restore the threshold and its
cost go to the author, and an R above the approved package is set only by a sim_cap_<nn> author_decision row of
sim.cut_order.  The checks are planning arithmetic: each threshold is computed from the stated design quantities and
the pinned inputs by the formulas that the keys' figures come from, with no simulator code.  A boundary is the count
the key gives (2,061 and 2,003 of 3,000, 50 of 500), not its rounded fraction, and an expected count is compared
with it after rounding to six decimals, so that a count equal to the boundary does not depend on floating-point
error.

* **Entry 1** (cond.j_min_rule; the J = 5 and J = 16 checks of sim.cond_j_min_size): each of the 30 check cells of
  sim.cond_s0 at J = 5 and at J = 16 (R = 3,000, scale O) needs an expected testable count of at least 2,061 of
  3,000 (from that count on, P(30 check cells pass | size 0.05) >= 0.90 at every count) and a decided fraction of at
  least 0.5 (sim.switch_rules (ii)).  The testable fraction of a cell is the share of replicates whose CR2
  Satterthwaite df of the contrast of state 1 against the mean of states 2-4 is >= 4, in the design Monte Carlo the
  key states: K = 4 states, each observed in exactly J donors drawn from a pool of ceil(J/0.7), one unit per
  donor-state with n = min(500, max(50, round(nbar LogNormal(0, 0.5)))) cells, working weights 1/(v-hat + tau2-hat)
  with v-hat = max(1/(n - 3), 1.06/(n - 3) chi2_19/19) and tau2-hat the stage-2 moment estimator.  The model has no
  detection pair and no rho0: the 30 cells of a J take the fractions of their (nbar, tau).  The fractions are
  computed twice, and the record holds both computations:

  - the planning stream: 2,000 replicates per (J, nbar, tau), drawn from the stream of the planning run that the
    key names (``CR2_SEED``, the same order of draws), so that it reproduces its fractions (0.777 at J = 5, nbar
    200, tau 0); a cell passes at its fraction;
  - the recomputation: 300,000 replicates per cell, the minimum of the comparison rule of the committed arithmetic
    test, from ``common.seed_for(CR2_RECOMPUTATION_LABEL)``, the seed label and the order of draws of that test's
    recomputation of the same fractions, so that the two give one figure; the df by its closed form for one unit
    per donor and state (``cr2_df_closed``), checked against the matrix formulas on the first designs of every
    cell (the key's low end 0.77 of the J = 5 fractions is this computation's value, 0.768).  By the bound clause
    of the comparison rule, a cell passes when the whole 95% Clopper-Pearson interval of its expected count is
    >= 2,061 and that of its fraction >= 0.5, fails when the whole interval misses, and is undecided otherwise.

  A check whose verdict differs between the two computations is 'undecided'.  The R that restores a cell is the
  larger of the two computations' (the recomputation's at the lower limit of the fraction's interval).  The
  equal-weight df range at J = 4 is also given over every design (by the closed form: the 3.00-3.92 of
  sim.cond_j_min_size; the planning stream draws 200 designs, whose range is 3.15-3.92).
* **Entry 2** (cond.l_scale_switch): each of the 24 named cells (R = 3,000, scale L) needs an expected L-testable
  count of at least 2,003 of 3,000 and a decided fraction of at least 0.5; each of the 42 veto cells is read only if
  its expected L-testable count among its first 500 replicates is >= 50 (sim.switch_rules (iii)), and the no-veto,
  one-cell and licensing figures are restated on the cells read.  Planning model: a unit is L-eligible with
  probability q, independently over donors; a state is L-eligible when at least 5 of its J donors are; the contrast is
  testable when state 1 and at least one other state are (df >= 4 taken as given).  q is the planning unit
  L-eligibility 0.5325 = 0.75 x 0.71, the planning shares of L-eligible units of the TF and of the target (a probe
  of detection-passing units on the 20k-cell subset at about 120 cells), 0.50 x 0.71 in states 2-4 of the S1 cells
  of factors (i) and (ii) and 0.80 in state 1 of the factor (ii) cells, as the entry states them.  The entry states
  one value for both detection pairs, the pooled planning unit L-eligibility 0.5325, because no design quantity
  gives a pair-specific value (``UNIT_L_ELIGIBILITY``): the 18 low-pair veto cells are computed at it, as the
  stated counts 179 / 430 / 489 are.  A pair that is given no value (None) takes the value of the median pair, and
  the veto record then lists its cells in ``not_computed_at_own_pair``; at the stated values the list is empty.
  Each veto cell also gives the q below which it would not be read.
* **Entry 3** (cond.fdr_claim_rule): the per-replicate FDP SD of the S4b truth cells T2 and T3 (R = 100) at every
  J* in {5, 8, 12, 16} and at the design effect 10 must not exceed the largest SD with P(replicate-bootstrap 95%
  upper limit of the mean FDP <= 0.075 | FDR 0.05) >= 0.95 under the normal approximation (0.06935, printed 0.069).
  SD = sqrt(DE x 0.05 x 0.95 / D), D = 0.25 x the non-null edges (half of them at |mu| = 0.3 with power >= 0.5, none
  credited at 0.2), the non-null edges 5% (T2) and 10% (T3) of |E1(J*)| rounded half up; |E1(J*)| comes from the
  pinned design_edge_sets.csv.  The point-null family's T2 and T3 have the same planning figure.  No R depends on J*
  (sim.cond_sequencing): the R that restores a failing cell is set before J* exists and paid at whatever J* results,
  so its cost at the planning stage-2 fit cost of 0.5 ms per edge and replicate (sim.cond_s4b; the C1 low and high
  unit costs coincide, sim.budget) runs from the smallest |E1(J*)| to the largest, the key's 0.024 / 0.049 CPU-h at
  J* = 16 / 5 (each J* in ``cost_cpu_h_at_each_j_star``).  The 3 ms fit cost is the sensitivity of the sim.cond_s4b
  cost and of the C1 budget, not a high unit cost: its cost (6 x) is listed under its own name,
  ``cost_cpu_h_at_3ms_sensitivity``.
* **Entry 6** (leadlag.theta_s_rule): the pool share s_F1 = 0.5 q_TF q_tgt of mimic_B_plasma (landmark share 0.5 by
  design), with q_TF (q_tgt) the mean over B_plasma's screened TFs (screened E2 targets) of
  Phi((detect_frac - 0.10)/0.01) Phi((r2_t - 0.01)/0.003) (sim.leadlag_mimic; ``screen_pass_shares``, the function
  that also gives the expected screen-pass shares of sim_leadlag_design_scalars.csv).  Screened = passes
  leadlag.evaluability_screen on the lineage cells (detection by the integer rule of the pseudotime stage, R2_t >=
  0.01); E2 = the CollecTRI non-complex pairs of E_ref (a Lambert TF, TF != target, both genes in the immune U at
  shared.universe_detection) whose two genes are screened (leadlag.pair_sets).  The check fails (the trigger) when
  s_F1 < 0.453, strictly and at full precision; R* = ceil(7,252 / (64 s_F1)) and its cost are then listed (7,252 =
  1,051 x 6.9 rounded up: R datasets give N = 64 R s pooled tests and n_eff = N / 6.9, and the integer-binomial
  proxy keeps P(pass | 0.05) >= 0.90 from n_eff = 1,051).
* **Entries 10, 11 and 13** (assoc.reliability_floor_rule, assoc.m_latent_rule, assoc.partial_rule): their C4
  model figures are computed and classified once, by the committed arithmetic test (tests/sagmb/test_sim_arithmetic.py,
  marker ``arithmetic``), against the thresholds of sim.replicate_policy (D).  ``run --arithmetic-report FILE``
  copies from its JSON report every figure of these entries with a flag role (nominal, gain or defect: low
  resolution below 0.90, a gain or defect below 0.50; one_cell: low protection above 0.10) as the report holds it:
  the recomputation, its 95% interval, the comparison verdict and the harness's flag verdicts (``flag``: the
  interval misses, meets or straddles the threshold of its role; ``flag_check``: a miss against the entry's flag
  lists), with the report's SHA-256.  One record per entry and list (low resolution, low protection): 'fail' with
  the list's flag when a figure misses, 'undecided' when none misses but one straddles its threshold or has no flag
  (or the list has no figure), else 'pass'; ``new_flags`` names the misses that the entry's flag lists do not hold
  in that list (``flag_check`` other than 'consistent').  A figure is named by its id in the records' maps and
  lists, or as 'id (module)' when two entry modules register the id (one of the report's cross-module problems), so
  that both figures keep their values and verdicts.  The records also hold the report's flag problems of the entry
  and its rules over the entry modules that name the entry or one of its figures, and count the entry's figures
  without a flag role, which are not copied (the harness classifies none of them).  No C4 figure is computed here,
  so these records carry no R (the R that restores a C4 threshold needs the model).

Inputs: a pinned file is opened only through ``sagmb.data.pinning.pinned_path`` (imported when a check first reads
one), which refuses a file that data/sagmb/tables/sim_design_inputs.csv does not list or whose hash differs; CollecTRI
through the hash-checked reference registry (``sagmb.data.inputs``); the arithmetic test's report at the path given
(recorded in public form, with the SHA-256 of the bytes parsed).  Entries 1, 2, 10, 11 and 13 read no pinned input.
A refused or unreadable input, or one that lacks what a check reads (a column, a count, a screened TF or E2 target;
a report that is not one of the test's from format 2 on, whose thresholds are not this module's, or whose figures
with a flag role of an entry it is to copy are missing, malformed or held twice for one module, ``c4_figures``),
raises ``InputRefused`` before any check is computed, and the command writes nothing.

Output: ``run --out FILE`` writes one JSON record per check (entry, rule key, check, figure, threshold, boundary,
verdict: 'pass', 'fail' with the low-resolution flag (low-protection for a C4 protection record), 'restated' when a
veto cell is not read, or 'undecided'; the R that would restore a failed check and its cost at the planning unit
costs, per failing cell and for the check; a cell whose decided fraction is below 0.5 has no such R, and a check
that holds one is not restorable and has no cost; the operating characteristic at the computed figures; the cells;
the SHA-256 of every input read), with the SHA-256 of this module's file as it was imported (an edit made while a run
goes on does not change it) and the seeds of entry 1's computations.  Paths are written as {TABLES}/..., {OUT}/...,
{INPUTS}/... or {REPO}/... (a file elsewhere by its name alone), never as local paths.

    PYTHONPATH=src python -m sagmb.sim.design_thresholds run --out FILE                # entries 1, 2, 3 and 6
    PYTHONPATH=src python -m sagmb.sim.design_thresholds run --out FILE --entries 1 2  # no pinned input needed
    PYTHONPATH=src python -m sagmb.sim.design_thresholds run --out FILE --arithmetic-report REPORT  # with 10, 11, 13
    PYTHONPATH=src python -m sagmb.sim.design_thresholds run --out FILE --entries 10 11 13 --arithmetic-report REPORT

Cost: entry 1's two computations take about two minutes of CPU on one idle thread (the planning stream, 36 cells x
2,000 replicates by the per-draw matrix port of its stream, about half a minute; the recomputation, 36 cells x
300,000 replicates vectorised, about a minute and a half), longer on a loaded machine; the other checks take
seconds, and entries 10, 11 and 13 compute no figure.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

from .. import common
from . import intervals

VERSION = "2"
# the SHA-256 of this module's file as it was imported: the bytes that a run runs (its record's ``code_sha256``)
CODE_SHA256 = common.sha256_file(Path(__file__))
COMPUTED_ENTRIES = (1, 2, 3, 6)  # the entries whose design quantities this module computes
C4_ENTRIES = (10, 11, 13)        # the entries it copies from the committed arithmetic test's report
ENTRIES = COMPUTED_ENTRIES + C4_ENTRIES

# ----------------------------------------------------------------------------
# Thresholds shared by the entries (sim.replicate_policy (D), sim.switch_rules, shared.mc_interval)
# ----------------------------------------------------------------------------
ALPHA = float(common.PRESPECIFIED["shared"]["alpha"])     # nominal size and FDR level, 0.05
# 1.5 x alpha: a cell passes when its 95% upper limit is <= 0.075 and vetoes when its lower limit is > 0.075
LIMIT = 0.075
OC_MIN = 0.90                    # P(license | nominal) below 0.90 is low resolution
PROTECTION_MAX = 0.10            # P(license | 1.5 x nominal in one named or veto row) above 0.10 is low protection
GAIN_MIN = 0.50                  # a gain rule or the defect test switching with less than 0.50 is low resolution
DECIDED_MIN = 0.5                # decided-fraction clause of sim.switch_rules (ii)
COUNT_DECIMALS = 6               # an expected count is rounded to 6 decimals before the comparison with its boundary
R_S0 = 3000                      # R of the entry-1 check cells and the entry-2 named cells (sim.cond_s0, sim.cond_s1)

# ----------------------------------------------------------------------------
# Entry 1 (cond.j_min_rule): the CR2 df Monte Carlo of the design
# ----------------------------------------------------------------------------
ENTRY1_BOUNDARY = 2061           # P(30 check cells pass | 0.05) >= 0.90 at every testable count from 2,061 of 3,000
ENTRY1_CHECK_JS = (5, 16)
CR2_SEED = 20261027              # the planning stream: the stream of the planning run that the key names
CR2_REPS = 2000                  # replicates per (J, nbar, tau)
CR2_VALIDATION_JS = (4, 5, 8)    # the stream opens with 200 equal-weight draws per J at nbar 200, tau 0
CR2_VALIDATION_REPS = 200        # (no J = 4 contrast of them reaches df 4)
CR2_JS = (5, 8, 12, 16)          # then the generator-weight cells, J x nbar x tau in this order
# the recomputation: 300,000 replicates per cell (the minimum of the comparison rule of the committed arithmetic test)
# from the seed label and in the order of draws of that test's recomputation of the same fractions, so that the
# check and the test give one figure; batches of max(5,000, 2,000,000 // D^2) designs, D the donor pool
CR2_RECOMPUTATION_REPS = 300_000
CR2_RECOMPUTATION_LABEL = "arithmetic.shared.e01.cr2_testable"
CR2_BATCH_MIN, CR2_BATCH_ENTRIES = 5000, 2_000_000
CR2_CHECKED_DESIGNS = 40         # designs per cell on which the closed form is checked against the matrix formulas
EQUAL_WEIGHT_J = 4               # 'no J = 4 contrast reaches df 4' (sim.cond_j_min_size), checked over every design
EVERY_DESIGN_MAX = 1_000_000     # the enumeration over every design is refused above this many designs
NBARS = (50, 200, 800)
TAUS = (0, 0.05, 0.1)            # values as sim.cond_s0 types them in its cell ids
RHO0S = (0, 0.3)
LOW_PAIR_NBARS = (50, 200)       # the check cells at the low detection pair
N_STATES = 4
CONTRAST = np.array([1.0, -1 / 3, -1 / 3, -1 / 3])   # state 1 against the mean of states 2-4
DONOR_POOL_SHARE = 0.7           # J donors per state from a pool of ceil(J / 0.7) (sim.cond_generator)
DF_MIN = 4                       # a contrast is testable when its Satterthwaite df >= 4 (cond.eligibility)
CELL_MIN, CELL_MAX = 50, 500     # shared.block_min_cells, shared.block_cap
CELL_LOG_SD = 0.5                # n = round(nbar LogNormal(0, 0.5)) (sim.cond_generator)
NOISE_FACTOR, NOISE_DF = 1.06, 19   # v = 1.06 / (n - 3); v-hat = max(1/(n - 3), v chi2_19 / 19)
# cost model of sim.cond_generator: 4J units x w x E[t(n)] x 1.3 s per replicate
E_T = {50: 0.28e-3, 200: 1.92e-3, 800: 4.59e-3}
SCALE_WEIGHT = {"O": 1.0, "D": 1.0, "L": 0.3}
OTHER_METHODS = 1.3

# ----------------------------------------------------------------------------
# Entry 2 (cond.l_scale_switch): planning L-testability
# ----------------------------------------------------------------------------
ENTRY2_BOUNDARY = 2003           # P(24 named cells pass | 0.05) >= 0.90 at every L-testable count from 2,003 of 3,000
ENTRY2_J = 16                    # J of the named cells (sim.cond_s1; the S0 named cells)
VETO_REPLICATES = 500            # veto cells are read over their first 500 replicates
VETO_MIN_COUNT = 50              # a veto cell with a smaller expected count is not read (sim.switch_rules (iii))
L_ELIGIBLE_DONORS = 5            # a state is L-eligible when >= 5 of its donors have an L-eligible unit
Q_TF, Q_TARGET = 0.75, 0.71      # planning shares of L-eligible units of the TF and of the target
Q_TF_LOW = 0.50                  # TF at detection 0.1 (S1 factor (i)) or at the smallest depth (factor (ii))
Q_HIGH_DEPTH = 0.80              # a unit at the largest depth (factor (ii), state 1)
Q_UNIT = Q_TF * Q_TARGET         # the stated unit L-eligibility 0.5325 = 0.75 x 0.71
# planning unit L-eligibility of the S0 cells per detection pair: the entry states the pooled planning value 0.5325
# for both detection pairs, because no design quantity gives a pair-specific value (the stated counts 179 / 430 /
# 489 use it too); a pair given as None has no value and takes that of the median pair
UNIT_L_ELIGIBILITY = {"median": Q_UNIT, "low": Q_UNIT}
S1_FACTORS = ("i", "ii", "iii", "baseline")
S1_RHO0S = (0, 0.3, 0.6)
S1_STATE_Q = {"i": (Q_UNIT,) + (Q_TF_LOW * Q_TARGET,) * 3,
              "ii": (Q_HIGH_DEPTH,) + (Q_TF_LOW * Q_TARGET,) * 3,
              "iii": (Q_UNIT,) * 4,
              "baseline": (Q_UNIT,) * 4}
S1_NBAR = 200
NAMED_S0_NBARS = (200, 800)
VETO_JS = (8, 12, 16)            # J = 8 and 12 at the median pair (nbar 200, 800) and the low pair (200); J = 16 low

# ----------------------------------------------------------------------------
# Entry 3 (cond.fdr_claim_rule): per-replicate FDP SD of the S4b cells T2 and T3
# ----------------------------------------------------------------------------
J_STARS = (5, 8, 12, 16)
E1_STATED = {5: 12638, 8: 12597, 12: 11290, 16: 6222}   # the S1 values the key states
E1_COLUMNS = ("dataset", "edge_set", "j_min", "universe_threshold", "n_pairs")   # read from design_edge_sets.csv
ENTRY3_DESIGN_EFFECT = 10        # the design effect at which the entry is checked
T23_R = 100
T23_TARGET = 0.95                # P(pass | FDR 0.05) >= 0.95 per cell
T23_SHARES = {"T2": 0.05, "T3": 0.10}    # non-null edges as a share of E1
CALLS_PER_NONNULL = 0.25         # half the non-null edges at |mu| = 0.3 with power >= 0.5, none credited at 0.2
FIT_SECONDS = 0.5e-3             # per edge and replicate: the planning stage-2 fit cost (sim.cond_s4b, sim.budget)
FIT_SECONDS_SENSITIVITY = 3e-3   # the 3 ms sensitivity of sim.cond_s4b and of the C1 budget rows, not a high unit cost
Z975, Z95 = float(stats.norm.ppf(0.975)), float(stats.norm.ppf(0.95))

# ----------------------------------------------------------------------------
# Entry 6 (leadlag.theta_s_rule): pool share of mimic_B_plasma
# ----------------------------------------------------------------------------
LINEAGE = "B_plasma"
LANDMARK_SHARE = 0.5             # design landmark share (the pulse TFs)
DETECTION_SD, R2_SD = 0.01, 0.003   # planning estimation SDs of detect_frac and of r2_t at the mimic's n
SCREEN_DETECTION_CENTRE, SCREEN_R2_CENTRE = 0.10, 0.01   # the screen thresholds in the formula of sim.leadlag_mimic
THETA_S_TRIGGER = 0.453
THETA_S_R = 250
THETA_S_CONSTANT = 7252          # 1,051 x 6.9 = 7,251.9, rounded up
THETA_S_NEFF_MIN = 1051          # integer-proxy bound: P(pass | 0.05) >= 0.90 at every n_eff from 1,051
POOL_PAIRS = 64                  # delay-0 focal pairs per dataset
POOL_DESIGN_EFFECT = 6.9         # planning design effect of the 64-pair pool
MIMIC_DATASET_SECONDS = (80.65, 163.45)   # cost of a mimic_B_plasma dataset beyond the first 100 (low, high)

# ----------------------------------------------------------------------------
# Entries 10, 11 and 13: the C4 figures of the committed arithmetic test's report
# ----------------------------------------------------------------------------
C4_RULE_KEYS = {10: "assoc.reliability_floor_rule", 11: "assoc.m_latent_rule", 13: "assoc.partial_rule"}
# the flag roles of the test's harness by list, and the threshold of sim.replicate_policy (D) of each role
FLAG_LIST_ROLES = {"low_resolution": ("nominal", "gain", "defect"), "low_protection": ("one_cell",)}
ROLE_THRESHOLD = {"nominal": OC_MIN, "gain": GAIN_MIN, "defect": GAIN_MIN, "one_cell": PROTECTION_MAX}
LIST_FLAG = {"low_resolution": "low-resolution", "low_protection": "low-protection"}
FLAG_STATES = ("misses", "meets", "undecided")   # a figure's flag in the report (None: the figure was not evaluated)
REPORT_MIN_FORMAT = 2            # from format 2 on, the report holds no local path (the harness's public_text)
REPORT_FIELDS = ("id", "module", "entry", "role", "case", "recomputed", "interval", "verdict", "flag", "flag_check")
# the report's lists that the records read (the harness writes each as a list; absent or null reads as empty)
REPORT_LISTS = ("flag_problems", "cross_module_problems", "load_errors")

VERDICTS = ("pass", "fail", "restated", "undecided")


class InputRefused(RuntimeError):
    """An input that the pinned-input reader or the reference registry refuses, or that lacks what a check reads."""


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------


def half_up(x: float, decimals: int = 0):
    """``x`` rounded half up at ``decimals`` from its shortest decimal text (an int when ``decimals`` is 0)."""
    q = Decimal(1).scaleb(-decimals)
    d = Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP)
    return int(d) if decimals == 0 else float(d)


def expected_count(R: int, fraction) -> float:
    """Expected count R x fraction, rounded to ``COUNT_DECIMALS`` for the comparison with an integer boundary."""
    return round(float(R * fraction), COUNT_DECIMALS)


def _v(x) -> str:
    """A factor value as the design keys type it in a cell id (an int as an int, a float as Python's repr)."""
    return repr(x)


def s0_cell_id(J: int, nbar: int, tau, rho0, pair: str) -> str:
    return f"J={J},nbar={nbar},tau={_v(tau)},rho0={_v(rho0)},pair={pair}"


def s1_cell_id(factor: str, rho0) -> str:
    return f"factor={factor},rho0={_v(rho0)}"


def replicate_seconds(J: int, nbar: int, scale: str) -> float:
    """CPU seconds of one replicate of one scale in a C1 cell: 4J units x w x E[t(n)] x 1.3 (sim.cond_generator)."""
    return 4 * J * SCALE_WEIGHT[scale] * E_T[nbar] * OTHER_METHODS


# ----------------------------------------------------------------------------
# Clopper-Pearson pass and veto counts (shared.mc_interval)
# ----------------------------------------------------------------------------


def cp_upper(x: int, n: int) -> float:
    """Upper limit of the two-sided 95% Clopper-Pearson interval of x events in n (1 at x = n)."""
    return 1.0 if x >= n else float(stats.beta.ppf(0.975, x + 1, n - x))


def cp_lower(x: int, n: int) -> float:
    """Lower limit of the two-sided 95% Clopper-Pearson interval of x events in n (0 at x = 0)."""
    return 0.0 if x <= 0 else float(stats.beta.ppf(0.025, x, n - x + 1))


@lru_cache(maxsize=None)
def x_pass(n: int, limit: float = LIMIT) -> int:
    """Largest event count whose upper limit over n replicates is <= ``limit`` (-1 if none; bisection, since the
    limit increases with x)."""
    if cp_upper(0, n) > limit:
        return -1
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cp_upper(mid, n) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return lo


@lru_cache(maxsize=None)
def x_veto(n: int, limit: float = LIMIT) -> int:
    """Smallest event count whose lower limit over n replicates is > ``limit`` (n + 1 if none)."""
    lo, hi = 0, n + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if cp_lower(mid, n) > limit:
            hi = mid
        else:
            lo = mid
    return hi if cp_lower(0, n) <= limit else 0


def p_pass(n: int, p: float, limit: float = LIMIT) -> float:
    """P(upper limit <= limit | n replicates, event rate p)."""
    xm = x_pass(int(n), limit)
    return float(stats.binom.cdf(xm, int(n), p)) if xm >= 0 else 0.0


def p_veto(n: int, p: float, limit: float = LIMIT) -> float:
    """P(lower limit > limit | n replicates, event rate p); 0 without replicates."""
    n = int(n)
    if n <= 0:
        return 0.0
    xm = x_veto(n, limit)
    return float(stats.binom.sf(xm - 1, n, p)) if xm <= n else 0.0


def count_boundary(cells: int, n_lo: int, n_hi: int, p: float = ALPHA, target: float = OC_MIN) -> int:
    """Smallest count n in [n_lo, n_hi] from which P(all ``cells`` cells pass | rate p) >= target holds at every
    count up to n_hi: the boundary 'at every count from n' of a rule whose pass probability is not monotone in the
    count (the largest passing event count rises in integer steps); n_hi + 1 if it fails at n_hi."""
    n = n_hi
    while n >= n_lo and p_pass(n, p) ** cells >= target:
        n -= 1
    return n + 1


def leave_one_out(ps) -> list[float]:
    """The product of ``ps`` without each factor in turn, multiplied out rather than divided (a cell below every
    passing count has a factor 0)."""
    ps = [float(p) for p in ps]
    return [float(np.prod(ps[:i] + ps[i + 1:])) for i in range(len(ps))]


# ----------------------------------------------------------------------------
# Entry 1: CR2 Satterthwaite df of the design (planning Monte Carlo)
# ----------------------------------------------------------------------------


def cr2_df(X: np.ndarray, w: np.ndarray, cl: np.ndarray, c: np.ndarray) -> float:
    """Satterthwaite df of the CR2 (Bell-McCaffrey) variance of c'beta in the WLS fit of a unit-level design X with
    working weights w and clusters (donors) cl: (sum of the eigenvalues)^2 / sum of their squares, from the matrix
    of the adjusted cluster contributions under the working model."""
    N, _ = X.shape
    W = w
    M = np.linalg.inv((X * W[:, None]).T @ X)
    Phi = 1.0 / W
    IH = np.eye(N) - X @ M @ (X * W[:, None]).T          # I - H, H = X M X' W
    ps = []
    for g in np.unique(cl):
        idx = np.where(cl == g)[0]
        Xj = X[idx]
        Wj = W[idx]
        Dj = np.diag(1.0 / np.sqrt(Wj))                    # Phi_j = D_j' D_j
        Bj = Dj @ (np.diag(1.0 / Wj) - Xj @ M @ Xj.T) @ Dj.T
        ev, evec = np.linalg.eigh((Bj + Bj.T) / 2)
        inv_sqrt = np.array([1 / math.sqrt(e) if e > 1e-12 else 0.0 for e in ev])
        Bmh = evec @ np.diag(inv_sqrt) @ evec.T
        Aj = Dj.T @ Bmh @ Dj
        ps.append((c @ M @ (Xj * Wj[:, None]).T @ Aj) @ IH[idx])
    P = np.array(ps)
    Gm = (P * Phi[None, :]) @ P.T
    return float(np.trace(Gm) ** 2 / np.sum(Gm ** 2))


def moment_tau2(zeta: np.ndarray, v: np.ndarray, X: np.ndarray) -> float:
    """Moment estimator of the between-unit variance (cond.stage2): (Q - (N - K)) / (sum w - tr(M W^2)), >= 0."""
    w0 = 1 / v
    XtW = (X * w0[:, None]).T
    M0 = np.linalg.inv(XtW @ X)
    mu0 = M0 @ XtW @ zeta
    Q = np.sum(w0 * (zeta - X @ mu0) ** 2)
    N, K = X.shape
    denom = np.sum(w0) - np.trace(M0 @ (X * (w0 ** 2)[:, None]).T @ X)
    return max(0.0, (Q - (N - K)) / denom)


def _donor_states(J: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """(donor, state) of every unit: each state observed in J donors drawn without replacement from ceil(J/0.7)."""
    pool = math.ceil(J / DONOR_POOL_SHARE)
    rows = []
    for k in range(N_STATES):
        for j in rng.choice(pool, size=J, replace=False):
            rows.append((j, k))
    return rows


def cr2_df_draw(J: int, nbar: int, tau, rng: np.random.Generator, equal: bool = False) -> float:
    """One replicate of the design: the CR2 df of the contrast of state 1 against the mean of states 2-4, with equal
    weights or with the generator's working weights 1/(v-hat + tau2-hat) (unit cells n = min(500, max(50,
    round(nbar LogNormal(0, 0.5)))), v = 1.06/(n - 3), v-hat = max(1/(n - 3), v chi2_19/19), unit values with a
    donor and a donor-state effect of variance tau^2/2 each)."""
    rows = _donor_states(J, rng)
    N = len(rows)
    X = np.zeros((N, N_STATES))
    cl = np.array([r[0] for r in rows])
    for i, (_, k) in enumerate(rows):
        X[i, k] = 1
    c = CONTRAST
    if equal:
        return cr2_df(X, np.ones(N), cl, c)
    n = np.minimum(CELL_MAX, np.maximum(CELL_MIN, np.round(nbar * rng.lognormal(0, CELL_LOG_SD, N))))
    vt = NOISE_FACTOR / (n - 3)
    vh = np.maximum(1 / (n - 3), vt * rng.chisquare(NOISE_DF, N) / NOISE_DF)
    pool = math.ceil(J / DONOR_POOL_SHARE)
    b = rng.normal(0, tau / math.sqrt(2), pool)
    u = rng.normal(0, tau / math.sqrt(2), N)
    zeta = b[cl] + u + rng.normal(0, np.sqrt(vt))
    t2 = moment_tau2(zeta, vh, X)
    return cr2_df(X, 1 / (vh + t2), cl, c)


@dataclass(frozen=True)
class CR2Run:
    """Testable counts of one computation of the design Monte Carlo: ``testable[(J, nbar, tau)]`` replicates with
    df >= 4 of ``reps``; ``validation[J]`` = (smallest df, largest df, share with df >= 4) of the planning stream's
    equal-weight draws (empty for the recomputation); the ``seed`` and, for a seed of ``common.seed_for``, the
    ``label`` it derives from."""
    testable: dict
    reps: int
    validation: dict
    seed: int
    label: str = ""

    def fraction(self, J: int, nbar: int, tau) -> Fraction:
        return Fraction(self.testable[(J, nbar, tau)], self.reps)

    def interval(self, J: int, nbar: int, tau) -> tuple[float, float]:
        """The 95% Clopper-Pearson interval of the fraction (shared.mc_interval, ``sagmb.sim.intervals``)."""
        lo, hi = intervals.clopper_pearson(self.testable[(J, nbar, tau)], self.reps)
        return float(lo), float(hi)


def cr2_testable_counts(seed: int = CR2_SEED, reps: int = CR2_REPS, n_cells: int | None = None) -> CR2Run:
    """The planning stream: the design Monte Carlo of the testable fractions in the order of draws of the planning
    run that the key names, the equal-weight draws of ``CR2_VALIDATION_JS``, then the cells J x nbar x tau of
    ``CR2_JS``, ``NBARS`` and ``TAUS``, one design per draw by the matrix formulas.  ``n_cells`` stops after that many
    cells (a prefix of the same stream)."""
    rng = np.random.default_rng(seed)
    validation = {}
    for J in CR2_VALIDATION_JS:
        d = np.array([cr2_df_draw(J, 200, 0, rng, equal=True) for _ in range(CR2_VALIDATION_REPS)])
        validation[J] = (float(d.min()), float(d.max()), float(np.mean(d >= DF_MIN)))
    testable = {}
    for J in CR2_JS:
        for nbar in NBARS:
            for tau in TAUS:
                if n_cells is not None and len(testable) >= n_cells:
                    return CR2Run(testable, reps, validation, seed)
                d = np.array([cr2_df_draw(J, nbar, tau, rng) for _ in range(reps)])
                testable[(J, nbar, tau)] = int(np.sum(d >= DF_MIN))
    return CR2Run(testable, reps, validation, seed)


def cr2_df_closed(E: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The df of :func:`cr2_df` for designs with one unit per donor and state, vectorised over designs: ``E``
    (..., donors, 4) marks the units and ``w`` holds their working weights (0 where there is no unit).  The donor
    blocks of the hat matrix H = X M X'W, which the CR2 adjustment uses, are then diagonal (a donor's units lie in
    distinct states; between donors H has the entry w_j / S_k for two units of state k), with the leverages
    h = w / S_k, S_k the weight of state k; with a = c_k w / (S_k sqrt(1 - h)), the matrix of the adjusted cluster
    contributions is G = diag(sum_k a^2 / w) - sum_k a_k a_k' / S_k, and df = tr(G)^2 / |G|^2."""
    S = w.sum(axis=-2, keepdims=True)
    h = np.where(E, w / S, 0.0)
    a = np.where(E, CONTRAST * w / (S * np.sqrt(1.0 - h)), 0.0)
    diag = np.where(E, a * a / np.where(E, w, 1.0), 0.0).sum(-1)
    G = -np.einsum("...gk,...hk->...gh", a / S, a)
    idx = np.arange(E.shape[-2])
    G[..., idx, idx] += diag
    tr = np.trace(G, axis1=-2, axis2=-1)
    return tr * tr / np.sum(G * G, axis=(-2, -1))


def draw_cr2_designs(J: int, nbar: int, tau, rng: np.random.Generator, B: int) -> tuple[np.ndarray, np.ndarray]:
    """``B`` replicates of the design of :func:`cr2_df_draw` at once: the unit indicators E (B, donors, 4) and the
    working weights w (0 where there is no unit), in the order of draws of the arithmetic test's recomputation (the
    donors of each state by the ranks of uniform keys, then the cell counts, the v-hat noise, the donor and
    donor-state effects and the unit noise of every donor-state of the pool)."""
    D = math.ceil(J / DONOR_POOL_SHARE)
    keys = rng.random((B, N_STATES, D))
    E = np.transpose(np.argsort(np.argsort(keys, axis=-1), axis=-1) < J, (0, 2, 1))
    n = np.clip(np.round(nbar * rng.lognormal(0.0, CELL_LOG_SD, (B, D, N_STATES))), CELL_MIN, CELL_MAX)
    v = NOISE_FACTOR / (n - 3)
    vhat = np.maximum(1 / (n - 3), v * rng.chisquare(NOISE_DF, (B, D, N_STATES)) / NOISE_DF)
    b = rng.normal(0.0, tau / math.sqrt(2), (B, D, 1))
    u = rng.normal(0.0, tau / math.sqrt(2), (B, D, N_STATES))
    zeta = b + u + rng.normal(0.0, np.sqrt(v))
    w0 = np.where(E, 1 / vhat, 0.0)                     # the stage-2 moment estimator of tau^2 (moment_tau2)
    S0 = w0.sum(axis=1, keepdims=True)
    mu = (w0 * zeta).sum(axis=1, keepdims=True) / S0
    Q = (w0 * (zeta - mu) ** 2).sum(axis=(1, 2))
    denom = w0.sum(axis=(1, 2)) - ((w0 ** 2).sum(axis=1) / S0[:, 0, :]).sum(-1)
    t2 = np.maximum(0.0, (Q - (N_STATES * J - N_STATES)) / denom)
    return E, np.where(E, 1 / (vhat + t2[:, None, None]), 0.0)


def check_closed_form(E: np.ndarray, w: np.ndarray, designs: int = CR2_CHECKED_DESIGNS) -> None:
    """The closed form against the matrix formulas of :func:`cr2_df` on the first ``designs`` designs of a batch;
    RuntimeError at a relative difference above 1e-9."""
    for i in range(min(designs, E.shape[0])):
        units = np.argwhere(E[i])
        X = np.zeros((len(units), N_STATES))
        X[np.arange(len(units)), units[:, 1]] = 1
        ref = cr2_df(X, w[i][E[i]], units[:, 0], CONTRAST)
        got = float(cr2_df_closed(E[i], w[i]))
        if not abs(got - ref) <= 1e-9 * ref:
            raise RuntimeError(f"closed-form CR2 df {got!r} differs from the matrix value {ref!r} (design {i})")


def cr2_recomputation(reps: int = CR2_RECOMPUTATION_REPS, label: str = CR2_RECOMPUTATION_LABEL,
                      n_cells: int | None = None) -> CR2Run:
    """The recomputation of the testable fractions: ``reps`` replicates per cell of ``CR2_JS`` x ``NBARS`` x ``TAUS``
    (in this order) from ``common.seed_for(label)``, in batches of max(5,000, 2,000,000 // D^2) designs by the closed
    form, checked against the matrix formulas on the first designs of every cell.  At the defaults these are the
    draws, and so the counts, of the committed arithmetic test's recomputation of the same fractions.  ``n_cells``
    stops after that many cells (a prefix of the same stream)."""
    seed = common.seed_for(label)
    rng = np.random.default_rng(seed)
    testable = {}
    for J in CR2_JS:
        D = math.ceil(J / DONOR_POOL_SHARE)
        batch = max(CR2_BATCH_MIN, CR2_BATCH_ENTRIES // (D * D))
        for nbar in NBARS:
            for tau in TAUS:
                if n_cells is not None and len(testable) >= n_cells:
                    return CR2Run(testable, reps, {}, seed, label)
                done = events = 0
                while done < reps:
                    B = min(batch, reps - done)
                    E, w = draw_cr2_designs(J, nbar, tau, rng, B)
                    if done == 0:
                        check_closed_form(E, w)
                    events += int(np.sum(cr2_df_closed(E, w) >= DF_MIN))
                    done += B
                testable[(J, nbar, tau)] = events
    return CR2Run(testable, reps, {}, seed, label)


def equal_weight_df_range_every_design(J: int = EQUAL_WEIGHT_J) -> tuple[float, float]:
    """Smallest and largest CR2 df of the contrast with equal weights over every design of the model at J (each state
    on J of the ceil(J/0.7) pool donors: C(D, J)^4 designs, 50,625 at J = 4), by the closed form."""
    D = math.ceil(J / DONOR_POOL_SHARE)
    subsets = list(itertools.combinations(range(D), J))
    if len(subsets) ** N_STATES > EVERY_DESIGN_MAX:
        raise ValueError(f"J = {J}: {len(subsets) ** N_STATES:,} designs, more than {EVERY_DESIGN_MAX:,}")
    S = np.zeros((len(subsets), D), dtype=bool)
    for i, s in enumerate(subsets):
        S[i, list(s)] = True
    pick = np.array(list(itertools.product(range(len(subsets)), repeat=N_STATES)))
    E = np.stack([S[pick[:, k]] for k in range(N_STATES)], axis=-1)
    d = cr2_df_closed(E, E.astype(float))
    return float(d.min()), float(d.max())


def check_cells(J: int) -> list[dict]:
    """The 30 check cells of sim.cond_s0 at one J: tau x rho0 at the median pair with nbar 50, 200 and 800 and at the
    low pair with nbar 50 and 200."""
    out = []
    for pair, nbars in (("median", NBARS), ("low", LOW_PAIR_NBARS)):
        for nbar in nbars:
            for tau in TAUS:
                for rho0 in RHO0S:
                    out.append({"cell": s0_cell_id(J, nbar, tau, rho0, pair), "J": J, "nbar": nbar, "tau": tau,
                                "rho0": rho0, "pair": pair})
    return out


def recomputed_cell_verdict(lo: float, hi: float) -> str:
    """A cell of the recomputation by the bound clause of the comparison rule, on the 95% interval [lo, hi] of its
    fraction: 'pass' when the whole interval of its expected count is >= the boundary and that of its fraction >=
    0.5, 'fail' when the whole interval misses (the condition rises with the fraction, so its upper limit decides),
    'undecided' when it straddles."""
    if expected_count(R_S0, lo) >= ENTRY1_BOUNDARY and lo >= DECIDED_MIN:
        return "pass"
    if expected_count(R_S0, hi) < ENTRY1_BOUNDARY or hi < DECIDED_MIN:
        return "fail"
    return "undecided"


def check_verdict(verdicts) -> str:
    """A check's verdict from its cells' verdicts: 'fail' when one fails, else 'undecided' when one is, else 'pass'."""
    vs = set(verdicts)
    return "fail" if "fail" in vs else "undecided" if "undecided" in vs else "pass"


def restore_r(f) -> int | None:
    """R* = ceil(2,061 / f), the R whose expected testable count reaches the boundary at a testable fraction f; None
    when f is below 0.5, since no R restores such a cell (sim.switch_rules (ii))."""
    f = Fraction(f)
    return math.ceil(Fraction(ENTRY1_BOUNDARY) / f) if f >= DECIDED_MIN else None


def check_entry1(cr2: CR2Run, J: int, recomputation: CR2Run) -> dict:
    """Record of the J = 5 or J = 16 check of entry 1 from both computations of the testable fractions, the planning
    stream ``cr2`` and the ``recomputation`` (at least 300,000 replicates per cell): their verdicts, the record's
    verdict ('undecided' when they differ), the recomputation's figure with its interval and the planning stream's,
    per cell both fractions, and the R that restores a cell that either does not pass."""
    if recomputation.reps < CR2_RECOMPUTATION_REPS:
        raise ValueError(f"the recomputation has {recomputation.reps:,} replicates per cell, fewer than "
                         f"{CR2_RECOMPUTATION_REPS:,}")
    cells, restore, cost = [], [], 0.0
    for c in check_cells(J):
        key = (J, c["nbar"], c["tau"])
        f, g = cr2.fraction(*key), recomputation.fraction(*key)
        lo, hi = recomputation.interval(*key)
        cnt = expected_count(R_S0, f)
        ps = {"testable_fraction": float(f), "expected_count": cnt, "n": int(round(R_S0 * f)),
              "verdict": "pass" if cnt >= ENTRY1_BOUNDARY and f >= DECIDED_MIN else "fail"}
        rc = {"testable_fraction": float(g), "interval": [lo, hi], "expected_count": expected_count(R_S0, g),
              "expected_count_interval": [expected_count(R_S0, lo), expected_count(R_S0, hi)],
              "n": math.floor(R_S0 * g + Fraction(1, 2)), "verdict": recomputed_cell_verdict(lo, hi)}
        cells.append({**c, "planning_stream": ps, "recomputation": rc})
        if ps["verdict"] == "pass" and rc["verdict"] == "pass":
            continue
        # the R of each computation that the cell does not pass: at the planning fraction, and at the lower limit of
        # the recomputed fraction (the whole interval of its expected count then reaches the boundary); the cell's R
        # is the larger, which restores it in both
        rs = {}
        if ps["verdict"] != "pass":
            rs["R_planning_stream"] = restore_r(f)
        if rc["verdict"] != "pass":
            rs["R_recomputation"] = restore_r(Fraction(lo))
        if any(r is None for r in rs.values()):
            restore.append({"cell": c["cell"], "R": None, **rs,
                            "reason": "decided fraction below 0.5 (recomputed: its 95% interval not above 0.5): no R "
                                      "restores the cell (sim.switch_rules (ii))"})
            continue
        r = max(rs.values())
        sec = (r - R_S0) * replicate_seconds(J, c["nbar"], "O")
        restore.append({"cell": c["cell"], "R": r, **rs, "cost_cpu_h": sec / 3600})
        cost += sec / 3600
    # a failing cell without an R leaves the check failed at every R: no R restores it, so it has no cost
    restorable = all(r["R"] is not None for r in restore) if restore else None
    oc_p = float(np.prod([p_pass(c["planning_stream"]["n"], ALPHA) for c in cells]))
    oc_r = float(np.prod([p_pass(c["recomputation"]["n"], ALPHA) for c in cells]))
    # the recomputed probability over the cells' 95% intervals: each cell at every testable count of its interval
    # (the pass probability is not monotone in the count), as the arithmetic test states its interval
    oc_lo = oc_hi = 1.0
    for c in cells:
        a, b = c["recomputation"]["interval"]
        pp = [p_pass(n, ALPHA) for n in range(math.floor(R_S0 * a), math.ceil(R_S0 * b) + 1)]
        oc_lo, oc_hi = oc_lo * min(pp), oc_hi * max(pp)
    plan_v = check_verdict(c["planning_stream"]["verdict"] for c in cells)
    rec_v = check_verdict(c["recomputation"]["verdict"] for c in cells)
    verdict = plan_v if plan_v == rec_v else "undecided"
    low_p = min(cells, key=lambda c: c["planning_stream"]["expected_count"])
    low_r = min(cells, key=lambda c: c["recomputation"]["expected_count"])
    passes = f"P(J = {J} check passes | size 0.05 in all 30)"
    label = f"P('size not verified at J = {J}' | nominal)"
    return {
        "entry": 1, "rule_key": "cond.j_min_rule",
        "check": f"J = {J} check: expected testable count of each of the 30 check cells (R = 3,000, scale O)",
        "figure": low_r["recomputation"]["expected_count"],
        "figure_interval": low_r["recomputation"]["expected_count_interval"], "figure_cell": low_r["cell"],
        "threshold": "P(30 check cells pass | size 0.05) >= 0.90 at every testable count from 2,061 of 3,000; "
                     "decided fraction >= 0.5",
        "boundary": ENTRY1_BOUNDARY,
        "verdict": verdict,
        "flag": "low-resolution" if verdict == "fail" else "",
        "r_restore": restore or None, "restorable": restorable,
        "cost_cpu_h": [cost, cost] if restorable else None,
        "operating_characteristic": {
            f"{passes}, recomputation": oc_r,
            f"{passes}, recomputation, range over the cells' 95% intervals": [min(oc_lo, oc_r), max(oc_hi, oc_r)],
            f"{label}, recomputation": 1 - oc_r,
            f"{passes}, planning stream": oc_p,
            f"{label}, planning stream": 1 - oc_p},
        "computations": {
            "planning_stream": {
                "verdict": plan_v, "figure": low_p["planning_stream"]["expected_count"],
                "figure_cell": low_p["cell"], "seed": cr2.seed, "reps_per_cell": cr2.reps,
                "method": "the stream of the planning run that the key names (the same seed and order of draws), "
                          "one design per draw by the matrix formulas; a cell passes at its fraction"},
            "recomputation": {
                "verdict": rec_v, "figure": low_r["recomputation"]["expected_count"],
                "figure_interval": low_r["recomputation"]["expected_count_interval"], "figure_cell": low_r["cell"],
                "seed_label": recomputation.label, "seed": recomputation.seed, "reps_per_cell": recomputation.reps,
                "undecided_cells": [c["cell"] for c in cells if c["recomputation"]["verdict"] == "undecided"],
                "method": "the seed label and order of draws of the committed arithmetic test's recomputation, the "
                          "df by its closed form (checked against the matrix formulas on the first designs of every "
                          "cell); a cell passes when the whole 95% Clopper-Pearson interval of its expected count "
                          "is >= 2,061 and that of its fraction >= 0.5, fails when the whole interval misses and is "
                          "undecided otherwise"}},
        "cells": cells,
        "method": f"share of df >= 4 in the design Monte Carlo of the key, computed twice: the planning stream "
                  f"({cr2.reps:,} replicates per J, nbar and tau, the stream of the key's planning run) and the "
                  f"recomputation ({recomputation.reps:,} per cell); the figure is the recomputation's, the verdict "
                  f"'undecided' when the two verdicts differ; a cell's R is the larger of the two computations' "
                  f"(the recomputation's at the lower limit of its fraction); no detection pair and no rho0 in the "
                  f"model",
        "inputs": {},
    }


# ----------------------------------------------------------------------------
# Entry 2: planning L-testability of the named and veto cells
# ----------------------------------------------------------------------------


def state_l_eligible(J: int, q: float) -> float:
    """P(a state is L-eligible) = P(at least 5 of its J donors have an L-eligible unit), unit probability q."""
    return float(stats.binom.sf(L_ELIGIBLE_DONORS - 1, J, q))


def l_testable_fraction(qs, J: int = ENTRY2_J) -> float:
    """P(the L contrast is testable) with unit L-eligibility ``qs`` = (state 1, states 2-4): state 1 and at least one
    other state L-eligible, df >= 4 taken as given."""
    p1 = state_l_eligible(J, qs[0])
    return p1 * (1 - float(np.prod([1 - state_l_eligible(J, q) for q in qs[1:]])))


@lru_cache(maxsize=None)
def q_at_count(J: int, count: float = VETO_MIN_COUNT, replicates: int = VETO_REPLICATES) -> float:
    """Unit L-eligibility (equal in every state) at which a cell's expected L-testable count equals ``count``."""
    return float(brentq(lambda q: replicates * l_testable_fraction([q] * N_STATES, J) - count, 0.05, 0.99))


def pair_l_eligibility(q_by_pair: dict | None = None) -> tuple[dict, list[str]]:
    """The unit L-eligibility of each detection pair (``UNIT_L_ELIGIBILITY`` unless given), a pair without a value
    (None) at the value of the median pair, and the pairs without one."""
    qp = UNIT_L_ELIGIBILITY if q_by_pair is None else q_by_pair
    if qp.get("median") is None:
        raise ValueError("the unit L-eligibility of the median pair must be given")
    return {p: qp["median"] if q is None else q for p, q in qp.items()}, [p for p, q in qp.items() if q is None]


def named_cells(q_by_pair: dict | None = None) -> list[dict]:
    """The 24 named scale-L cells: the 12 S1 cells (factors (i)-(iii) and baselines x rho0) and the 12 S0 cells at
    J = 16 and the median pair (nbar 200, 800 x tau x rho0), with their per-state unit L-eligibility."""
    q_by_pair, _ = pair_l_eligibility(q_by_pair)
    out = []
    for factor in S1_FACTORS:
        for rho0 in S1_RHO0S:
            out.append({"cell": s1_cell_id(factor, rho0), "design": "sim.cond_s1", "J": ENTRY2_J, "nbar": S1_NBAR,
                        "q": list(S1_STATE_Q[factor])})
    for nbar in NAMED_S0_NBARS:
        for tau in TAUS:
            for rho0 in RHO0S:
                out.append({"cell": s0_cell_id(ENTRY2_J, nbar, tau, rho0, "median"), "design": "sim.cond_s0",
                            "J": ENTRY2_J, "nbar": nbar, "q": [q_by_pair["median"]] * N_STATES})
    return out


def veto_cells(q_by_pair: dict | None = None) -> list[dict]:
    """The 42 veto cells of sim.cond_s0 on scale L: J = 8 and 12 at the median pair (nbar 200, 800) and at the low
    pair (nbar 200), J = 16 at the low pair (nbar 200), each x tau x rho0."""
    q_by_pair, _ = pair_l_eligibility(q_by_pair)
    out = []
    for J in VETO_JS:
        pairs = [("median", 200), ("median", 800), ("low", 200)] if J < 16 else [("low", 200)]
        for pair, nbar in pairs:
            for tau in TAUS:
                for rho0 in RHO0S:
                    out.append({"cell": s0_cell_id(J, nbar, tau, rho0, pair), "J": J, "nbar": nbar, "pair": pair,
                                "q": q_by_pair[pair]})
    return out


def check_entry2(q_by_pair: dict | None = None) -> list[dict]:
    """Records of entry 2: the named-cell L-testable counts against 2,003 of 3,000, and the veto-cell expected
    counts against 50 of 500 with the figures restated on the cells read (``q_by_pair``: the unit L-eligibility per
    detection pair, ``UNIT_L_ELIGIBILITY`` by default; the veto cells of a pair without a value are listed in
    ``not_computed_at_own_pair``)."""
    qp, unstated = pair_l_eligibility(q_by_pair)
    named = []
    for c in named_cells(qp):
        f = l_testable_fraction(c["q"], c["J"])
        cnt = expected_count(R_S0, f)
        named.append({**c, "l_testable_fraction": f, "expected_count": cnt, "n": int(round(R_S0 * f)),
                      "pass": cnt >= ENTRY2_BOUNDARY and f >= DECIDED_MIN})
    veto = []
    for c in veto_cells(qp):
        f = l_testable_fraction([c["q"]] * N_STATES, c["J"])
        cnt = expected_count(VETO_REPLICATES, f)
        veto.append({**c, "l_testable_fraction": f, "expected_count": cnt, "n": int(VETO_REPLICATES * f),
                     "read": cnt >= VETO_MIN_COUNT, "q_below_which_not_read": q_at_count(c["J"])})
    read = [c for c in veto if c["read"]]
    pp = [p_pass(c["n"], ALPHA) for c in named]
    nv = [1 - p_veto(c["n"], ALPHA) for c in read]
    p_named, p_noveto = float(np.prod(pp)), float(np.prod(nv))
    # one cell at 0.075, the others at 0.05: the products without that cell are multiplied out, since a named cell
    # below every passing count (fewer than 48 L-testable replicates) has P(pass) = 0
    one_named = max(lo * p_pass(c["n"], LIMIT) for lo, c in zip(leave_one_out(pp), named)) * p_noveto
    one_veto = {c["cell"]: p_veto(c["n"], LIMIT) for c in read}
    licensing = [p_named * lo * (1 - p_veto(c["n"], LIMIT)) for lo, c in zip(leave_one_out(nv), read)]
    failing = [c for c in named if not c["pass"]]
    restore, cost = [], 0.0
    for c in failing:
        f = c["l_testable_fraction"]
        if f < DECIDED_MIN:
            restore.append({"cell": c["cell"], "R": None, "reason": "decided fraction below 0.5: no R restores the "
                                                                    "cell (sim.switch_rules (ii))"})
            continue
        r = math.ceil(ENTRY2_BOUNDARY / f)
        sec = (r - R_S0) * replicate_seconds(c["J"], c["nbar"], "L")
        restore.append({"cell": c["cell"], "R": r, "cost_cpu_h": sec / 3600})
        cost += sec / 3600
    restorable = all(r["R"] is not None for r in restore) if failing else None   # as in entry 1
    low = min(named, key=lambda c: c["expected_count"])
    named_rec = {
        "entry": 2, "rule_key": "cond.l_scale_switch",
        "check": "named cells: expected L-testable count of each of the 24 named cells (R = 3,000, scale L)",
        "figure": low["expected_count"], "figure_cell": low["cell"],
        "threshold": "P(24 named cells pass | size 0.05) >= 0.90 at every L-testable count from 2,003 of 3,000; "
                     "decided fraction >= 0.5",
        "boundary": ENTRY2_BOUNDARY,
        "verdict": "pass" if not failing else "fail",
        "flag": "low-resolution" if failing else "",
        "r_restore": restore or None, "restorable": restorable,
        "cost_cpu_h": [cost, cost] if restorable else None,
        "operating_characteristic": {"P(24 named cells pass | size 0.05)": p_named},
        "cells": named,
        "method": "planning L-testability: P(state 1 L-eligible) x (1 - prod over states 2-4 of P(not L-eligible)), "
                  "a state L-eligible when >= 5 of its 16 donors have an L-eligible unit; df >= 4 taken as given",
        "inputs": {},
    }
    not_read = [c["cell"] for c in veto if not c["read"]]
    # the cells of a pair that was given no value are counted at the value of the median pair, not at a value of
    # their own pair: the record lists them (none at the stated values, which give both pairs the pooled value)
    shortcut = [c["cell"] for c in veto if c["pair"] in unstated]
    low_v = min(veto, key=lambda c: c["expected_count"])
    veto_rec = {
        "entry": 2, "rule_key": "cond.l_scale_switch",
        "check": "veto cells: expected L-testable count of each of the 42 veto cells among its first 500 replicates",
        "figure": low_v["expected_count"], "figure_cell": low_v["cell"],
        "threshold": "a veto cell is read only if its expected L-testable count is >= 50 (sim.switch_rules (iii)); "
                     "otherwise it is listed as not read (expected count < 50) and the no-veto, one-cell and "
                     "licensing figures are restated on the cells read",
        "boundary": VETO_MIN_COUNT,
        "verdict": "restated" if not_read else "pass",
        "flag": "",
        "not_read": not_read,
        "not_computed_at_own_pair": shortcut,
        "r_restore": None, "restorable": None, "cost_cpu_h": None,
        "operating_characteristic": {
            "P(no veto | size 0.05 in every cell read)": p_noveto,
            "P(app.cond_l_inferential true | nominal)": p_named * p_noveto,
            "P(true | one named cell at 0.075), largest over the named cells": one_named,
            "P(veto | 0.075) of each veto cell read": one_veto,
            "licensing probability with one veto cell at 0.075 (smallest, largest)":
                [min(licensing), max(licensing)] if licensing else None},
        "cells": veto,
        "method": "planning L-testability at the cell's J with the unit L-eligibility of its detection pair"
                  + ("; the entry states the pooled planning unit L-eligibility for both detection pairs, because "
                     "no design quantity gives a pair-specific value" if q_by_pair is None else "")
                  + (f"; no value is given at the {' and '.join(unstated)} pair, so its cells take the value of the "
                     "median pair and are listed in not_computed_at_own_pair" if shortcut else "")
                  + "; q_below_which_not_read is the unit L-eligibility at an expected count of 50",
        "unit_l_eligibility": qp,
        "inputs": {},
    }
    return [named_rec, veto_rec]


# ----------------------------------------------------------------------------
# Entry 3: per-replicate FDP SD of the S4b truth cells T2 and T3
# ----------------------------------------------------------------------------


def p_boot(R: int, fdr: float, sd: float, limit: float = LIMIT) -> float:
    """P(the replicate-bootstrap 95% upper limit of the mean FDP over R replicates is <= limit | realised FDR fdr,
    per-replicate FDP SD sd), normal approximation."""
    se = sd / math.sqrt(R)
    return float(stats.norm.cdf((limit - Z975 * se - fdr) / se))


def sd_threshold(R: int = T23_R, fdr: float = ALPHA, target: float = T23_TARGET, limit: float = LIMIT) -> float:
    """Largest per-replicate FDP SD with ``p_boot(R, fdr, sd) >= target`` (0.06935 at R = 100)."""
    return (limit - fdr) * math.sqrt(R) / (Z975 + float(stats.norm.ppf(target)))


def r_needed(sd: float, target: float = T23_TARGET, fdr: float = ALPHA, limit: float = LIMIT) -> int:
    """Smallest R with ``p_boot(R, fdr, sd) >= target``."""
    k = (Z975 + float(stats.norm.ppf(target))) * sd / (limit - fdr)
    R = math.ceil(k * k - 1e-12)
    while p_boot(R, fdr, sd, limit) < target:
        R += 1
    while R > 1 and p_boot(R - 1, fdr, sd, limit) >= target:
        R -= 1
    return R


def fdp_sd(e1: int, share: float, design_effect: float = ENTRY3_DESIGN_EFFECT) -> dict:
    """Planning per-replicate FDP SD of a truth cell with ``share`` of the |E1| = ``e1`` edges non-null:
    sqrt(DE x 0.05 x 0.95 / D), D = 0.25 x the non-null edges (rounded half up)."""
    nonnull = half_up(share * e1)
    calls = CALLS_PER_NONNULL * nonnull
    return {"nonnull_edges": nonnull, "expected_calls": calls,
            "sd": math.sqrt(design_effect * ALPHA * (1 - ALPHA) / calls)}


def raise_cost(extra: int, e1: dict, fit: float = FIT_SECONDS) -> dict:
    """CPU-h of ``extra`` more replicates of one S4b truth cell at each J*: extra x |E1(J*)| x ``fit`` s."""
    return {str(j): extra * e1[j] * fit / 3600 for j in J_STARS}


def check_entry3(e1: dict, inputs: dict, design_effect: float = ENTRY3_DESIGN_EFFECT) -> list[dict]:
    """Records of entry 3, one per J* and cell (T2, T3), at |E1(J*)| = ``e1[J*]``."""
    thr = sd_threshold()
    out = []
    for J in J_STARS:
        for cell, share in T23_SHARES.items():
            fd = fdp_sd(e1[J], share, design_effect)
            sd = fd["sd"]
            ok = sd <= thr
            restore = cost = None
            if not ok:
                r = r_needed(sd)
                # no R depends on J*: the raise is set before J* exists and paid at whatever J* results, so its cost
                # at the planning fit cost runs from the smallest |E1(J*)| to the largest; the 3 ms fit cost is a
                # sensitivity, listed under its own name and not as the high end of that range
                by_j = raise_cost(r - T23_R, e1)
                by_j_3ms = raise_cost(r - T23_R, e1, FIT_SECONDS_SENSITIVITY)
                cost = [min(by_j.values()), max(by_j.values())]
                restore = [{"cell": cell, "R": r, "sd_threshold_at_R": sd_threshold(r),
                            "p_pass_at_R": p_boot(r, ALPHA, sd), "cost_cpu_h": list(cost),
                            "cost_cpu_h_at_each_j_star": by_j,
                            "cost_cpu_h_at_3ms_sensitivity": [min(by_j_3ms.values()), max(by_j_3ms.values())]}]
            out.append({
                "entry": 3, "rule_key": "cond.fdr_claim_rule",
                "check": f"J* = {J}, {cell}: per-replicate FDP SD at the design effect {design_effect:g} (R = 100)",
                "j_star": J, "cell": cell, "figure": sd,
                "threshold": "P(replicate-bootstrap 95% upper limit of the mean FDP <= 0.075 | FDR 0.05) >= 0.95 at "
                             "R = 100 (normal approximation): FDP SD <= 0.069",
                "boundary": thr, "boundary_printed": 0.069,
                "verdict": "pass" if ok else "fail",
                "flag": "" if ok else "low-resolution",
                "r_restore": restore, "restorable": None if ok else True,     # every SD has an R (r_needed)
                "cost_cpu_h": cost,
                "operating_characteristic": {f"P({cell} passes | FDR 0.05) at R = 100": p_boot(T23_R, ALPHA, sd)},
                "design": dict(fd, e1=e1[J], e1_stated=E1_STATED[J], design_effect=design_effect,
                               design_effect_at_threshold=thr ** 2 * fd["expected_calls"] / (ALPHA * (1 - ALPHA))),
                "method": "SD = sqrt(DE x 0.05 x 0.95 / D), D = 0.25 x round_half_up(share x |E1(J*)|); the point-null "
                          "family's T2 and T3 have the same figure; cost (R - 100) x |E1(J*)| x 0.5 ms per replicate "
                          "at each J*, the planning stage-2 fit cost; no R depends on J*, so the raise is paid at "
                          "whatever J* results and cost_cpu_h runs from the smallest to the largest |E1(J*)| at "
                          "0.5 ms; the 3 ms sensitivity is listed separately (cost_cpu_h_at_3ms_sensitivity)",
                "inputs": inputs,
            })
    return out


def e1_sizes(path: Path | None = None) -> tuple[dict, dict]:
    """|E1(J)| at every J* (rows 'E1' of the primary dataset at the primary universe threshold) from the pinned
    design_edge_sets.csv, and the input record.  A table without the columns ``E1_COLUMNS``, without exactly one such
    row per J*, or whose count there is empty, not a positive integer or too small to give each of T2 and T3 a
    non-null edge is refused (``InputRefused``); a j_min or threshold that is not a number matches no J* or
    threshold."""
    p, rec = pinned_input(Path(path) if path is not None else common.TABLES / "design_edge_sets.csv")
    try:
        df = pd.read_csv(p)
    except (OSError, ValueError) as e:
        raise InputRefused(f"{rec['path']}: not readable as CSV ({e})") from e
    miss = [c for c in E1_COLUMNS if c not in df.columns]
    if miss:
        raise InputRefused(f"{rec['path']}: no column {miss}")
    primary = [d for d, role in common.PRESPECIFIED["shared"]["datasets"].items() if role == "primary"]
    t0 = float(common.PRESPECIFIED["shared"]["universe_detection"])
    j_min = pd.to_numeric(df["j_min"], errors="coerce")
    t = pd.to_numeric(df["universe_threshold"], errors="coerce").to_numpy(float)
    out = {}
    for J in J_STARS:
        m = (df["dataset"] == primary[0]) & (df["edge_set"] == "E1") & (j_min == J) & np.isclose(t, t0)
        if int(m.sum()) != 1:
            raise InputRefused(f"{rec['path']}: {int(m.sum())} rows 'E1' of {primary[0]} at J = {J} (one expected)")
        raw = df.loc[m, "n_pairs"].iloc[0]
        v = pd.to_numeric(pd.Series([raw]), errors="coerce").iloc[0]
        if pd.isna(v):
            raise InputRefused(f"{rec['path']}: n_pairs of 'E1' at J = {J} is empty or not a number ({raw!r})")
        if not float(v).is_integer() or v < 1:
            raise InputRefused(f"{rec['path']}: n_pairs of 'E1' at J = {J} is not a positive integer count ({raw!r})")
        out[J] = int(v)
        short = [cell for cell, share in T23_SHARES.items() if half_up(share * out[J]) < 1]
        if short:                                    # fdp_sd needs a non-null edge in each truth cell
            raise InputRefused(f"{rec['path']}: |E1| = {out[J]} at J = {J} gives {', '.join(short)} no non-null edge")
    return out, {"design_edge_sets": rec}


# ----------------------------------------------------------------------------
# Entry 6: pool share of mimic_B_plasma
# ----------------------------------------------------------------------------


def screen_pass_probability(detect_frac, r2_t) -> np.ndarray:
    """Planning probability that a gene with these marginals passes the screen again at the mimic's n cells:
    Phi((detect_frac - 0.10)/0.01) Phi((r2_t - 0.01)/0.003) (sim.leadlag_mimic)."""
    d = np.asarray(detect_frac, dtype=float)
    r = np.asarray(r2_t, dtype=float)
    return (stats.norm.cdf((d - SCREEN_DETECTION_CENTRE) / DETECTION_SD)
            * stats.norm.cdf((r - SCREEN_R2_CENTRE) / R2_SD))


def screen_pass_shares(gene_temporal: pd.DataFrame, dataset_genes: pd.DataFrame, ref_pairs: pd.DataFrame) -> dict:
    """Expected screen-pass shares of the mimic focal draws of one lineage (sim.leadlag_mimic): q_TF = the mean over
    the lineage's screened TFs, q_tgt = the mean over its screened E2 targets (distinct genes), of
    ``screen_pass_probability``; also the mean over the TFs of its E2 pairs only (``q_tf_e2``) and the set sizes.

    ``gene_temporal``: the pseudotime stage's one row per evaluation gene (ensembl_id, is_tf, n_nonzero, n_cells,
    detect_frac, r2_t); screened = detected in >= 10% of the lineage cells by the integer rule
    (``marginals.lineage_detected``) and r2_t >= 0.01 (leadlag.evaluability_screen); a gene without a row is not
    screened.  ``dataset_genes``: the marginals genes of the lineage's dataset in column order (col, ensembl_id,
    symbol, feature_name, is_tf, in_U_<t>pct).  ``ref_pairs``: CollecTRI non-complex symbol pairs
    (``marginals.reference_pairs``).  E2 = E_ref pairs (Lambert TF, TF != target, both genes in U at
    shared.universe_detection) whose two genes are screened (leadlag.pair_sets).
    """
    from ..data import marginals                      # lazy: these modules are large and read PRESPECIFIED texts
    from ..leadlag import pseudotime as ptime
    gt = gene_temporal.reset_index(drop=True)
    if gt["ensembl_id"].duplicated().any():
        raise InputRefused("gene_temporal: an ensembl_id occurs twice")
    dg = dataset_genes.reset_index(drop=True)
    if not np.array_equal(dg["col"].to_numpy(), np.arange(len(dg))):
        raise InputRefused("dataset_genes: not in gene column order")
    ids = gt["ensembl_id"].astype(str)
    det = marginals.lineage_detected(gt, ids, ptime.SCREEN_DETECTION)
    screened = det & (gt["r2_t"].to_numpy(float) >= ptime.SCREEN_R2)          # NaN r2_t is not screened
    phi = pd.Series(screen_pass_probability(gt["detect_frac"], gt["r2_t"]), index=ids)
    tfs = ids[gt["is_tf"].astype(bool).to_numpy() & screened].to_numpy()
    a, b, _ = marginals.map_reference_pairs(ref_pairs, dg)
    inu = dg[f"in_U_{marginals.tlabel(marginals.thresholds()[0])}"].to_numpy(bool)
    eref = dg["is_tf"].astype(bool).to_numpy()[a] & inu[a] & inu[b]
    dg_ids = dg["ensembl_id"].astype(str).to_numpy()
    scr_dg = np.isin(dg_ids, ids[screened].to_numpy())
    det_dg = np.isin(dg_ids, ids[det].to_numpy())
    e2 = eref & scr_dg[a] & scr_dg[b]
    targets = dg_ids[np.unique(b[e2])]
    e2_tfs = dg_ids[np.unique(a[e2])]
    if not len(tfs) or not len(targets):
        raise InputRefused(f"no screened TF ({len(tfs)}) or no screened E2 target ({len(targets)})")
    return {"q_tf": float(phi.loc[tfs].mean()), "q_tgt": float(phi.loc[targets].mean()),
            "q_tf_e2": float(phi.loc[e2_tfs].mean()),
            "n_screened_tfs": int(len(tfs)), "n_e2_pairs": int(e2.sum()), "n_e2_tfs": int(len(e2_tfs)),
            "n_e2_targets": int(len(targets)), "n_eref_pairs": int(eref.sum()),
            "n_eref_pairs_detected": int((eref & det_dg[a] & det_dg[b]).sum()),
            "n_screened_genes": int(screened.sum())}


def pool_n_eff(R: int, s: float) -> float:
    """Effective number of the pooled delay-0 tests of R datasets at pool share s: 64 R s / 6.9."""
    return POOL_PAIRS * R * s / POOL_DESIGN_EFFECT


def pass_proxy(n_eff: float, p: float = ALPHA) -> float:
    """P(pooled pass | rate p) by the integer-binomial proxy: Clopper-Pearson upper limit <= 0.075 at round(n_eff)
    independent tests."""
    return p_pass(int(round(n_eff)), p)


def _p_star(n_eff: float) -> float:
    """Pooled rate at which the continuous Korn-Graubard upper limit (x_eff = p n_eff) equals 0.075."""
    return float(brentq(lambda p: stats.beta.ppf(0.975, p * n_eff + 1, n_eff - p * n_eff) - LIMIT, 1e-7, LIMIT))


def pass_continuous(n_eff: float, law: str, p: float = ALPHA) -> float:
    """P(pooled pass | rate p) at the rule's continuous Korn-Graubard limit, with the pooled rate normal or beta."""
    ps = _p_star(n_eff)
    if law == "normal":
        return float(stats.norm.cdf((ps - p) / math.sqrt(p * (1 - p) / n_eff)))
    if law != "beta":
        raise ValueError(f"law {law!r}: 'normal' or 'beta'")
    m = n_eff - 1
    return float(stats.beta.cdf(ps, p * m, (1 - p) * m))


def theta_s_restore(s: float) -> dict:
    """R* = ceil(7,252 / (64 s)) for pool share s, the extra datasets over R = 250, their cost (low, high) in CPU-h
    and the pass probability at R*."""
    r = math.ceil(THETA_S_CONSTANT / (POOL_PAIRS * s))
    extra = r - THETA_S_R
    ne = pool_n_eff(r, s)
    return {"cell": "mimic_B_plasma", "R": r, "extra_datasets": extra,
            "cost_cpu_h": [extra * x / 3600 for x in MIMIC_DATASET_SECONDS],
            "n_eff_at_R": ne, "p_pass_at_R_integer_proxy": pass_proxy(ne)}


def check_entry6(shares: dict, inputs: dict) -> dict:
    """Record of entry 6 at the screen-pass shares ``shares`` (``screen_pass_shares``)."""
    s = LANDMARK_SHARE * shares["q_tf"] * shares["q_tgt"]
    s_alt = LANDMARK_SHARE * shares["q_tf_e2"] * shares["q_tgt"]
    trig = s < THETA_S_TRIGGER
    ne = pool_n_eff(THETA_S_R, s)
    restore = theta_s_restore(s) if trig else None
    return {
        "entry": 6, "rule_key": "leadlag.theta_s_rule",
        "check": "pool share s_F1 = 0.5 x q_TF x q_tgt of mimic_B_plasma (R = 250)",
        "figure": s,
        "threshold": "s_F1 < 0.453 triggers: P(pass | 0.05) >= 0.90 at R = 250 needs n_eff = 16,000 s / 6.9 >= "
                     "1,051 by the integer-binomial proxy; R* = ceil(7,252 / (64 s_F1))",
        "boundary": THETA_S_TRIGGER,
        "verdict": "fail" if trig else "pass",
        "flag": "low-resolution unless R is raised to R* by a sim_cap_<nn> row" if trig else "",
        "r_restore": [restore] if restore else None, "restorable": True if trig else None,
        "cost_cpu_h": restore["cost_cpu_h"] if restore else None,
        "operating_characteristic": {
            "n_eff at R = 250": ne,
            "P(pass | 0.05) at R = 250, integer proxy": pass_proxy(ne),
            "P(pass | 0.05) at R = 250, continuous limit (normal law)": pass_continuous(ne, "normal"),
            "P(pass | 0.05) at R = 250, continuous limit (beta law)": pass_continuous(ne, "beta")},
        "shares": dict(shares),
        "reading": {"q_tf": "mean over every screened TF of B_plasma",
                    "alternative": "mean over the TFs of its E2 pairs only",
                    "s_f1_alternative": s_alt,
                    "verdict_alternative": "fail" if s_alt < THETA_S_TRIGGER else "pass"},
        "method": "q per gene = Phi((detect_frac - 0.10)/0.01) Phi((r2_t - 0.01)/0.003); q_TF over the screened TFs, "
                  "q_tgt over the distinct screened E2 targets; s_F1 compared with 0.453 unrounded; cost (R* - 250) x "
                  "80.65-163.45 s per dataset",
        "inputs": inputs,
    }


def load_entry6_inputs(out: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """The pinned gene_temporal.parquet of B_plasma and dataset_genes.parquet of its dataset (immune), and the
    CollecTRI pairs of the hash-checked registry, with their input records."""
    from ..data import inputs, marginals
    root = Path(out) if out is not None else common.OUT
    dataset = common.PRESPECIFIED["leadlag"]["lineages"][LINEAGE]["dataset"]
    gt_path, gt_rec = pinned_input(root / "pseudotime" / LINEAGE / "gene_temporal.parquet")
    dg_path, dg_rec = pinned_input(root / "marginals" / dataset / "dataset_genes.parquet")
    try:
        gt = pd.read_parquet(gt_path, columns=["ensembl_id", "is_tf", "n_nonzero", "n_cells", "detect_frac", "r2_t"])
        dg = pd.read_parquet(dg_path, columns=["col", "ensembl_id", "symbol", "feature_name", "is_tf",
                                               f"in_U_{marginals.tlabel(marginals.thresholds()[0])}"])
    except (OSError, ValueError, KeyError) as e:
        raise InputRefused(f"a pinned input lacks a column or is not parquet ({e})") from e
    try:
        ref_file = inputs.checked_path("collectri")
        ref = marginals.reference_pairs()
    except (KeyError, OSError, ValueError) as e:      # unregistered, missing or changed reference file
        raise InputRefused(f"CollecTRI: {e}") from e
    ref_rec = {"path": _display(ref_file), "sha256": inputs.read_manifest()["references"]["collectri"]["sha256"]}
    return gt, dg, ref, {"gene_temporal": gt_rec, "dataset_genes": dg_rec, "collectri": ref_rec}


# ----------------------------------------------------------------------------
# Entries 10, 11 and 13: the C4 figures that the committed arithmetic test classifies
# ----------------------------------------------------------------------------


def read_arithmetic_report(path: Path) -> tuple[dict, dict]:
    """The JSON report of the committed arithmetic test (tests/sagmb/test_sim_arithmetic.py, marker arithmetic; the
    file that SAGMB_ARITHMETIC_REPORT names) and its input record (public path, SHA-256 of the bytes parsed).  A file
    that is not readable, not a JSON object with a list ``records`` and a map ``thresholds`` (and lists
    ``REPORT_LISTS`` where present), of a format before 2 (which may record local paths) or whose thresholds are not
    this module's (``ROLE_THRESHOLD``) is refused (``InputRefused``)."""
    p = Path(path)
    where = _display(p)
    try:
        raw = p.read_bytes()
    except OSError as e:
        raise InputRefused(f"{where}: not readable ({type(e).__name__}: {e.strerror or 'no reason given'})") from e
    try:
        rep = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise InputRefused(f"{where}: not a JSON file ({type(e).__name__})") from e
    if not (isinstance(rep, dict) and isinstance(rep.get("records"), list) and isinstance(rep.get("thresholds"), dict)):
        raise InputRefused(f"{where}: not a report of the arithmetic test (no list 'records' and map 'thresholds')")
    fmt = rep.get("format")
    if not isinstance(fmt, int) or isinstance(fmt, bool) or fmt < REPORT_MIN_FORMAT:
        raise InputRefused(f"{where}: report format {fmt!r}; this module reads format {REPORT_MIN_FORMAT} and later")
    lists = [k for k in REPORT_LISTS if rep.get(k) is not None and not isinstance(rep[k], list)]
    if lists:
        raise InputRefused(f"{where}: not a report of the arithmetic test (not a list: {', '.join(lists)})")
    bad = []
    for role, value in ROLE_THRESHOLD.items():
        try:
            same = Decimal(str(rep["thresholds"].get(role))) == Decimal(repr(value))
        except (InvalidOperation, ValueError):
            same = False
        if not same:
            bad.append(f"{role} {rep['thresholds'].get(role)!r} (here {value})")
    if bad:
        raise InputRefused(f"{where}: thresholds differ from sim.replicate_policy (D) as this module reads it: "
                           f"{'; '.join(bad)}")
    return rep, {"path": where, "sha256": hashlib.sha256(raw).hexdigest()}


def c4_figures(report: dict, entry: int, where: str = "the report") -> list[dict]:
    """The records of register entry ``entry`` that hold a flag role, in report order.  A record without a field of
    ``REPORT_FIELDS``, with an id or module that is not text, with a role that is not a flag role here or with a
    flag the harness does not write, a record that the report holds twice for one module (the harness registers an
    id once per module), and an entry without such a record, are refused (``InputRefused``)."""
    out, seen = [], set()
    for r in report["records"]:
        if not (isinstance(r, dict) and r.get("entry") == entry and r.get("role") is not None):
            continue
        miss = [k for k in REPORT_FIELDS if k not in r]
        if miss:
            raise InputRefused(f"{where}: figure {r.get('id')!r} of entry {entry} has no field {miss}")
        # the id and module go into sets (check_c4) and the role is looked up in a map: a value that is not text is
        # refused here, before any check is computed, not left to raise a TypeError
        if not (isinstance(r["id"], str) and isinstance(r["module"], str)):
            raise InputRefused(f"{where}: a figure of entry {entry} has a non-text id or module ({r['id']!r}, "
                               f"{r['module']!r})")
        if not isinstance(r["role"], str) or r["role"] not in ROLE_THRESHOLD:
            raise InputRefused(f"{where}: figure {r['id']!r} of entry {entry} has the role {r['role']!r}, not one of "
                               f"{tuple(ROLE_THRESHOLD)}")
        if r["flag"] is not None and r["flag"] not in FLAG_STATES:
            raise InputRefused(f"{where}: figure {r['id']!r} of entry {entry} has the flag {r['flag']!r}")
        # check_c4 names a figure by its id, or by its id and module when two modules register the id: two records of
        # one module with one id would share a name, and the records' maps would keep only one of them
        if (r["id"], r["module"]) in seen:
            raise InputRefused(f"{where}: figure {r['id']!r} of entry {entry} is in the report twice for "
                               f"{r['module']}")
        seen.add((r["id"], r["module"]))
        out.append(r)
    if not out:
        covered = sorted({r.get("entry") for r in report["records"] if isinstance(r, dict) and r.get("role")
                          and isinstance(r.get("entry"), int)})
        failed = [e.get("module") for e in report.get("load_errors") or [] if isinstance(e, dict)]
        raise InputRefused(f"{where}: no figure of register entry {entry} with a flag role (figures with a role: "
                           f"entries {covered}" + (f"; modules that did not load: {failed}" if failed else "") + ")")
    return out


def _entry_problems(report: dict, entry: int, modules: set, ids: set = frozenset()) -> tuple[list, list]:
    """The report's flag problems of register entry ``entry`` (and the threshold problems of the modules that
    register its figures) and its rules over the entry modules that name the entry or one of its figures ``ids``
    (an id that two modules register)."""
    named = re.compile(rf"\bentry {int(entry)}\b")
    # a threshold problem goes to the entries of the module that reports it; one whose module is not text, to none
    flags = [p for p in report.get("flag_problems") or [] if isinstance(p, dict) and isinstance(p.get("problem"), str)
             and (named.match(p["problem"]) or (p["problem"].startswith("threshold:")
                                               and isinstance(p.get("module"), str) and p["module"] in modules))]
    cross = [p for p in report.get("cross_module_problems") or [] if isinstance(p, str)
             and (named.search(p) or any(p.startswith(f"figure {i!r} is registered by ") for i in ids))]
    return flags, cross


def check_c4(report: dict, entry: int, inputs: dict, where: str = "the report") -> list[dict]:
    """Records of entry 10, 11 or 13 from the arithmetic test's ``report``: one for its low-resolution figures (roles
    nominal, gain and defect) and one for its low-protection figures (role one_cell), each figure copied as the
    report holds it and the verdict taken from the harness's flags; no C4 figure is computed here.  The records' maps
    and lists name a figure by its id, or as 'id (module)' when two entry modules register the id."""
    figs = c4_figures(report, entry, where)
    flag_probs, cross = _entry_problems(report, entry, {f["module"] for f in figs}, {f["id"] for f in figs})
    twice = {i for i, k in Counter(f["id"] for f in figs).items() if k > 1}

    def name(f: dict) -> str:
        # an id that two entry modules register (a cross-module problem of the report) carries its module, so that
        # the two figures keep their own values and verdicts (c4_figures refuses an id twice for one module)
        return f"{f['id']} ({f['module']})" if f["id"] in twice else f["id"]

    # the entry's figures without a flag role (floor probabilities, what-if figures): the harness classifies none of
    # them against a threshold, so they are counted, not copied
    other = sum(isinstance(r, dict) and r.get("entry") == entry and r.get("role") is None for r in report["records"])
    out = []
    for lst, roles in FLAG_LIST_ROLES.items():
        mine = [f for f in figs if f["role"] in roles]
        by = {k: [name(f) for f in mine if f["flag"] == k] for k in FLAG_STATES}
        unclassified = [name(f) for f in mine if f["flag"] is None]
        verdict = ("fail" if by["misses"] else "undecided" if by["undecided"] or unclassified or not mine
                   else "pass")
        bound = {role: ROLE_THRESHOLD[role] for role in roles if any(f["role"] == role for f in mine)}
        what = ("P(licence | nominal) >= 0.90; a gain or defect figure: P(switch) >= 0.50" if lst == "low_resolution"
                else "P(licence | 1.5 x nominal, or the alternative its key states, in one named or veto row) <= 0.10")
        out.append({
            "entry": entry, "rule_key": C4_RULE_KEYS[entry],
            "check": f"{'nominal' if lst == 'low_resolution' else 'protection'} figures of the C4 model, classified "
                     f"by the committed arithmetic test ({LIST_FLAG[lst]} list)",
            "figure": None,
            "threshold": f"{what} (sim.replicate_policy (D)); each figure classified by the arithmetic test on its 95% "
                         f"interval (flag: misses, meets or undecided) and against the entry's flag lists "
                         f"(flag_check)",
            "boundary": bound or {role: ROLE_THRESHOLD[role] for role in roles},
            "verdict": verdict,
            "flag": LIST_FLAG[lst] if verdict == "fail" else "",
            "r_restore": None, "restorable": None, "cost_cpu_h": None,
            "operating_characteristic": {name(f): f["recomputed"] for f in mine},
            "classification": {
                "figures": len(mine), "misses": by["misses"], "meets": by["meets"], "undecided": by["undecided"],
                "not_classified": unclassified,
                # a miss that the entry's flag lists do not hold in this list: 'missing flag', 'wrong list' or
                # 'no flag lists' (a miss whose case the list holds is 'consistent')
                "new_flags": [name(f) for f in mine if f["flag"] == "misses" and f["flag_check"] != "consistent"],
                "listed_but_meets": [name(f) for f in mine if f["flag_check"] == "listed but meets"],
                "flag_check": dict(Counter(str(f["flag_check"]) for f in mine)),
                "comparison": dict(Counter(str(f["verdict"]) for f in mine)),
                "entry_figures_without_role": other},
            "flag_problems": flag_probs, "cross_module_problems": cross,
            "figures": [dict(f) for f in mine],
            "method": "copied from the committed arithmetic test's JSON report (SHA-256 under inputs): every figure "
                      "of the entry with a role of this list, with its recomputation, 95% interval, comparison "
                      "verdict and the harness's flag and flag_check, named by its id ('id (module)' when two entry "
                      "modules register the id); 'fail' when a figure misses its threshold, 'undecided' when none "
                      "misses and one straddles it or has no flag (or the list has no figure), 'pass' when every "
                      "figure meets it; the entry's figures without a flag role are counted "
                      "(entry_figures_without_role), not copied; no C4 figure is computed here, so no R is given "
                      "(the R that restores a C4 threshold and its cost need the C4 model)",
            "inputs": inputs,
        })
    return out


def arithmetic_report_meta(report: dict) -> dict:
    """What the run records of the report beyond its figures: its format, rule and thresholds, the key source it ran
    on (kind, number of keys, SHA-256 of every key file; not its location), the pinned-input table, the code that ran
    (``code``, its git state, and ``code_files``, the SHA-256 of every file of it by repository-relative path, None
    for a report written before the harness recorded it), the counts per verdict and the modules that did not
    load."""
    src = report.get("source") if isinstance(report.get("source"), dict) else {}
    return {"format": report.get("format"), "rule": report.get("rule"), "thresholds": report.get("thresholds"),
            "source": {k: src.get(k) for k in ("kind", "keys", "sha256")},
            "pinned_table": report.get("pinned_table"), "code": report.get("code"),
            "code_files": report.get("code_files"), "counts": report.get("counts"),
            "load_errors": report.get("load_errors") or []}


# ----------------------------------------------------------------------------
# Pinned inputs
# ----------------------------------------------------------------------------


def _display(p: Path) -> str:
    """A path in public form: {TABLES}/..., {INPUTS}/..., {OUT}/... or {REPO}/..., else the file name."""
    p = Path(p)
    for root, tag in ((common.TABLES, "{TABLES}"), (common.INPUTS, "{INPUTS}"), (common.OUT, "{OUT}"),
                      (common.REPO, "{REPO}")):
        try:
            return f"{tag}/{p.resolve().relative_to(Path(root).resolve()).as_posix()}"
        except ValueError:
            continue
    return p.name


def pinned_input(path: Path) -> tuple[Path, dict]:
    """The file to read for ``path`` (a file-system path under common.TABLES or common.OUT) and its record (public
    path, SHA-256 of the bytes read, which is the identity sim_design_inputs.csv lists for a CSV or parquet file),
    through the pinned-input reader ``sagmb.data.pinning.pinned_path``; its refusals (``PinError`` and its subclasses
    for an unlisted or changed file or a path outside the permitted roots, ``FileNotFoundError`` for a missing file or
    table) become ``InputRefused``."""
    try:
        from ..data import pinning                   # lazy: only the checks that read a pinned file need the reader
    except ImportError as e:
        raise InputRefused(f"{_display(path)}: no pinned-input reader (sagmb.data.pinning: {e})") from e
    try:
        q = Path(pinning.pinned_path(Path(path)))
        sha = common.sha256_file(q)
    except (ValueError, OSError) as e:               # PinError is a ValueError
        raise InputRefused(f"{_display(path)}: refused by the pinned-input reader ({type(e).__name__}: {e})") from e
    rec = {"path": _display(path), "sha256": sha}
    if q.resolve() != Path(path).resolve():
        rec["read"] = _display(q)
    return q, rec


# ----------------------------------------------------------------------------
# Run and CLI
# ----------------------------------------------------------------------------


def default_entries(arithmetic_report=None) -> tuple:
    """The entries a run checks unless told: 1, 2, 3 and 6, with 10, 11 and 13 when the arithmetic test's report is
    given."""
    return COMPUTED_ENTRIES + (C4_ENTRIES if arithmetic_report is not None else ())


def entry_problem(entries, arithmetic_report=None) -> str:
    """Why ``entries`` and ``arithmetic_report`` do not go together ('' when they do): an entry without a check here,
    a C4 entry without the report, or a report that no checked entry reads."""
    bad = [e for e in entries if e not in ENTRIES]
    if bad:
        return f"entries {bad}: only {ENTRIES} have design-threshold checks here"
    c4 = [e for e in entries if e in C4_ENTRIES]
    if c4 and arithmetic_report is None:
        return f"entries {c4} are copied from the arithmetic test's report: give it (--arithmetic-report FILE)"
    if arithmetic_report is not None and not c4:
        return "the arithmetic test's report is read for entries 10, 11 and 13 only, and none of them is checked"
    return ""


def run(entries=None, cr2: CR2Run | None = None, recomputation: CR2Run | None = None, tables: Path | None = None,
        out: Path | None = None, arithmetic_report: Path | None = None) -> dict:
    """Every check of ``entries`` (default: ``default_entries``): the records in entry order, the inputs read, the
    seeds of entry 1's computations, what the run read of the arithmetic test's report and the module's SHA-256 as it
    was imported (``CODE_SHA256``).

    ``cr2`` and ``recomputation`` replace entry 1's planning stream and recomputation (tests); ``tables`` and ``out``
    replace common.TABLES and common.OUT as the locations handed to the pinned-input reader; ``arithmetic_report`` is
    the committed arithmetic test's JSON report, from which entries 10, 11 and 13 are copied (ValueError for entries
    that do not go with it, ``entry_problem``)."""
    entries = sorted(set(int(e) for e in (default_entries(arithmetic_report) if entries is None else entries)))
    why = entry_problem(entries, arithmetic_report)
    if why:
        raise ValueError(why)
    c4 = [e for e in entries if e in C4_ENTRIES]
    checks, read = [], {}
    # inputs first, with every refusal of their readers, of screen_pass_shares and of the report: a refusal costs no
    # computation
    if 3 in entries:
        e1, rec3 = e1_sizes(None if tables is None else Path(tables) / "design_edge_sets.csv")
        read.update(rec3)
    if 6 in entries:
        gt, dg, ref, rec6 = load_entry6_inputs(out)
        shares6 = screen_pass_shares(gt, dg, ref)
        read.update(rec6)
    if c4:
        report, rec_r = read_arithmetic_report(Path(arithmetic_report))
        for e in c4:
            c4_figures(report, e, rec_r["path"])
        read["arithmetic_report"] = rec_r
    if 1 in entries:
        cr2 = cr2 if cr2 is not None else cr2_testable_counts()
        recomputation = recomputation if recomputation is not None else cr2_recomputation()
        every = equal_weight_df_range_every_design()
        for J in ENTRY1_CHECK_JS:
            checks.append(check_entry1(cr2, J, recomputation))
    if 2 in entries:
        checks.extend(check_entry2())
    if 3 in entries:
        checks.extend(check_entry3(e1, rec3))
    if 6 in entries:
        checks.append(check_entry6(shares6, rec6))
    for e in c4:
        checks.extend(check_c4(report, e, {"arithmetic_report": rec_r}, rec_r["path"]))
    for c in checks:
        assert c["verdict"] in VERDICTS, c["verdict"]
    meta = {}
    if 1 in entries:
        D = math.ceil(EQUAL_WEIGHT_J / DONOR_POOL_SHARE)
        meta["cr2"] = {
            "planning_stream": {
                "seed": cr2.seed, "reps_per_cell": cr2.reps,
                "equal_weight_draws": {str(J): {"designs": CR2_VALIDATION_REPS, "smallest_df": v[0],
                                                "largest_df": v[1], "share_df_at_least_4": v[2]}
                                       for J, v in cr2.validation.items()}},
            "recomputation": {"seed_label": recomputation.label, "seed": recomputation.seed,
                              "reps_per_cell": recomputation.reps},
            "equal_weight_df_every_design": {str(EQUAL_WEIGHT_J): {
                "designs": math.comb(D, EQUAL_WEIGHT_J) ** N_STATES, "smallest_df": every[0], "largest_df": every[1]}}}
    if c4:
        meta["arithmetic_report"] = arithmetic_report_meta(report)
    return {"about": "design-threshold checks of sim.replicate_policy (D): planning arithmetic, and the C4 figures "
                     "that the committed arithmetic test classifies (sagmb.sim.design_thresholds)",
            "module": "sagmb.sim.design_thresholds", "version": VERSION,
            "code_sha256": CODE_SHA256, "entries": entries, "inputs": read,
            **meta, "checks": [_jsonable(c) for c in checks]}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, Fraction)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _fmt(x) -> str:
    return f"{x:,.6g}" if isinstance(x, float) else str(x)


def _summary(c: dict) -> str:
    head = f"entry {c['entry']} ({c['rule_key']}) {c['check']}: {c['verdict'].upper()}"
    if "classification" in c:                      # a record copied from the arithmetic test's report
        k = c["classification"]
        line = (f"{head} (figures {k['figures']}: misses {len(k['misses'])}, undecided {len(k['undecided'])}, not "
                f"classified {len(k['not_classified'])}; misses outside the entry's flag lists {len(k['new_flags'])})")
        if k["listed_but_meets"]:
            line += f"; listed cases that meet their threshold: {len(k['listed_but_meets'])}"
        if c.get("flag_problems"):
            line += f"; flag problems in the report: {len(c['flag_problems'])}"
        if c.get("cross_module_problems"):
            line += f"; cross-module problems in the report: {len(c['cross_module_problems'])}"
        return line
    comp = c.get("computations")
    if comp:                                       # entry 1: both computations of the testable fractions
        rc, ps = comp["recomputation"], comp["planning_stream"]
        lo, hi = rc["figure_interval"]
        line = (f"{head} (figure {_fmt(rc['figure'])}, 95% {_fmt(lo)}-{_fmt(hi)}, at {rc['reps_per_cell']:,} "
                f"replicates per cell: {rc['verdict']}; planning stream {_fmt(ps['figure'])}: {ps['verdict']}; "
                f"boundary {c['boundary']:,.6g})")
    else:
        line = f"{head} (figure {_fmt(c['figure'])}, boundary {c['boundary']:,.6g})"
    if c.get("r_restore"):
        rs = ", ".join(f"{r['cell']} R = {r['R']}" for r in c["r_restore"])
        line += f"; restore: {rs}"
    if c.get("restorable") is False:
        line += "; no R restores the check (a decided fraction below 0.5)"
    if c.get("not_read"):
        line += f"; not read: {len(c['not_read'])} cells"
    if c.get("not_computed_at_own_pair"):          # so that the line does not read as a pass computed at their pair
        nc = set(c["not_computed_at_own_pair"])
        cells = [x for x in c["cells"] if x["cell"] in nc]
        pairs = " and ".join(sorted({x["pair"] for x in cells}))
        q_min = {}
        for x in cells:
            q_min.setdefault(x["J"], x["q_below_which_not_read"])
        qs = " / ".join(f"{half_up(q, 3):.3f}" for q in q_min.values())
        line += (f"; {len(nc)} {pairs}-pair cells at the unit L-eligibility of the median pair (no {pairs}-pair "
                 f"value given; not read below {qs} at J = {' / '.join(str(j) for j in q_min)})")
    return line


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sagmb.sim.design_thresholds",
                                 description="design-threshold checks of sim.replicate_policy (D)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="compute the checks, copy those of the C4 entries, and write one JSON record per "
                                   "check")
    r.add_argument("--out", required=True, type=Path, help="JSON file to write")
    r.add_argument("--entries", nargs="+", type=int, choices=ENTRIES, default=None,
                   help="register entries to check (default: 1 2 3 6, and 10 11 13 with --arithmetic-report; 1, 2, "
                        "10, 11 and 13 read no pinned input)")
    r.add_argument("--arithmetic-report", type=Path, default=None, metavar="FILE",
                   help="JSON report of the committed arithmetic test (tests/sagmb/test_sim_arithmetic.py, -m "
                        "arithmetic), from which entries 10, 11 and 13 copy their C4 figures and flag verdicts")
    a = ap.parse_args(argv)
    entries = list(default_entries(a.arithmetic_report)) if a.entries is None else a.entries
    why = entry_problem(entries, a.arithmetic_report)
    if why:
        ap.error(why)
    try:
        res = run(entries=entries, arithmetic_report=a.arithmetic_report)
    except InputRefused as e:
        print(f"refused: {e}; nothing written", file=sys.stderr, flush=True)
        return 1
    common.write_json(res, a.out)
    for c in res["checks"]:
        print(_summary(c), flush=True)
    n = {v: sum(c["verdict"] == v for c in res["checks"]) for v in VERDICTS}
    print(f"{len(res['checks'])} checks: {n['pass']} pass, {n['fail']} fail, {n['restated']} restated, "
          f"{n['undecided']} undecided; written to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
