"""Register entry 3 of sim.switch_register (cond.fdr_claim_rule -> app.cond_fdr_claim), with the figures of the entry
that cond.fdr_claim_rule and sim.cond_s5 quote.

The entry states its figures at every value of J* (5, 8, 12 and 16, the outcome of entry 1), on E1 at J*; the figures
that it states at a given error rate, FDP SD or effective count (T0 and T1, the T2 and T3 threshold, the point-null
T1, the S5 veto) hold at every J* and are stated once.

Design values (exact, the S1 values of design_edge_sets.csv): |E1(J*)|, the 'E1' row of the primary dataset at the
universe detection threshold; the sum of K_e over E1, the 'E1 edge-states' rows summed over the states less the edges
eligible in one state only ('E1 any state' - 'E1'), which those rows count once and E1, the pairs with >= 2 eligible
states (shared.edge_sets), holds none of; the mean K_e, the planning K_e (the mean at the unit), the states with an E1
edge-state (the bound on K_e that the entry states) and, at J* = 16, the K_e of every E1 edge (the fewest eligible
states of an E1 pair when it equals that bound).  The table is read through ``sagmb.data.pinning.pinned_path`` once
data/sagmb/tables/sim_design_inputs.csv exists (its listed SHA-256 checked against the bytes parsed), else directly from
``common.TABLES``; a figure that reads it declares ``pinned_inputs`` by that state at its registration, and a
recomputation in the other state raises (verdict 'error' until the module is registered again).  The other figures take
their inputs from the texts: the limits of the entry's criterion, each family's from its own clause (the meaningful T0,
T1, T2 and T3 at those of its (i), the point-null T0 and the point-null T1, T2 and T3 at those of the point-null clause,
also where the two clauses state the same value); |E1(J*)|, the planning K_e and the mix supports as the entry prints
them (each print checked against the table by its own figure), every figure at the print of its own passage: the (ii)
figures at the planning case of the (ii) bound's parenthesis (K_e = 6 / 6 / 5 and SD 0.02 at J* = 5 / 8 / 12; at J* = 16
the K_e = 2 of every E1 edge that the J* = 16 passage of (ii) states, which is also the K_e of the extreme case there,
and the SD 0.02 of the joint figures' planning case, the one passage that states the planning case at J* = 16), the
joint figures at the planning case of their own parenthesis (K_e = 6 / 6 / 5 / 2, SD 0.02); the design of the named
cells from the keys that run them, the R of the S4b truth cells (T0 and T1, T2 and T3) and the T2 and T3 shares of
non-null edges from sim.cond_s4b and the R and profiles of the S5 null arm from sim.cond_s5, each restatement of them in
the entry (its named cells, veto cells and limits, the R of its T2 and T3 and point-null T1 passages, the shares of its
T2 and T3 edges and the profiles of its (ii)) checked against its key by an exact figure of its own; the T1 share and
the equal shares of |mu| = 0.2 and 0.3 of sim.cond_s4b, the single count of the two contrasts at K_e = 2 of sim.cond_s5,
the BH level of the point-null family of cond.screen_multiplicity and the stage-2 fit cost of sim.budget.  Every other
parameter of a figure (an error rate, a non-coverage, a design effect, a between-profile SD, the |mu| of a power, the J
of a (iii) check, and the J* of the low-resolution case, of its fix and of the fix's costs) is read from the passage
that states the figure, also where another passage states the same value: the point-null T1 and its SD bound at the FDR
of the point-null passage, and the point-null T0, for which that passage names no error rate, at the FWER of the Direct
passage, which states T0; the veto figures at the HTZ non-coverage of their own statement (not the pooled M2-O
non-coverage of (ii)), and the veto factor of the point-null joint figures at that of the veto statement they follow
('at any count': of the false-veto bound); the SD and pass figures of the inference sentence at its design effects
(<= 10, and 20 in its parenthesis) and its calls at its |mu|; the point-null extreme joint figures at J* = 5, 8 and 12,
which name no between-profile SD, at SD 0, and only those of J* = 16 at the SDs of their parenthesis; the (iii) checks
at the J that the (iii) passage names; the low-resolution case and its fix at their J* and design effect, the costs of
the fix at the J* they name; the restatements of the boundary clause at the design effect and SD it states, and those
of its sentence on 'every J* = 5 joint figure stated to three decimals', which states neither, at those of their first
statements.  The J* of a per-J* figure is its place in a list that the entry states at J* = 5 / 8 / 12 / 16 (or the J*
that the boundary clause names for a restated figure), fixed at registration with the figure's id.

Exact components (binomial and normal arithmetic under shared.mc_interval, independent cells):

* T0 and T1 at R = 2,000 (sim.cond_s4b; 1,000 in the package not chosen): P(Bin(R, p) <= x_max(R)), x_max the largest
  count with a Clopper-Pearson upper limit <= the family's limit (0.075);
* T2 and T3 at R = 100 and the point-null T1 at R = 2,000 (sim.cond_s4b): the normal approximation of the
  replicate-bootstrap 95% percentile upper limit of the mean FDP, at the family's limit (0.075),
  P(pass) = Phi((0.075 - z SD / sqrt(R) - FDR) / (SD / sqrt(R))), z the 0.975 normal quantile; the threshold SD at
  which P(pass | FDR 0.05) = 0.95 is 0.025 sqrt(R) / (z + z_0.95), and the R that restores it the smallest R at which
  the SD meets it.  The per-replicate FDP SD of T2 and T3 at J* is sqrt(DE x 0.05 x 0.95 / D) (the planning
  arithmetic's formula; the keys state its inputs and its results), D the expected meaningful calls: the non-null
  edges (5% and 10% of |E1(J*)|, sim.cond_s4b, rounded half up) x the share of them at the |mu| at which the passage
  states the power (0.3, one of the two equal shares of sim.cond_s4b) x the power 0.5 there, none credited at 0.2; DE
  the design effect of the passage that states the figure (10, and 20 outside the planning bound); the bound under
  PRDS is q m0/m, q the BH level of the point-null family (cond.screen_multiplicity) and m0/m the share of T1 edges
  without a shifted state (sim.cond_s4b);
* (iii): P(no 'size not verified' label of sim.cond_j_min_size | nominal), 1 at a J* at which no label exists (8 and
  12) and P(the J = J* check passes) at J* = 5 and 16, at the J that the (iii) passage names for the check of its J*
  ('J* = 5: the J = 5 check', 'J* = 16: the J = 16 check'), both at the R and the cell count of entry 1's check cells
  (the passage that states them for the J = 5 and J = 16 checks, read by ``entries_e01.check_design``).  The J = 16
  check is computed at the testable fraction the entry states (1.000), exact.  The J = 5 check is entry 1's figure
  'P(J = 5 check passes | nominal)', at the generator-weight testable fractions, which the entry states only as a
  range: it is entry 1's Monte Carlo of those fractions, recomputed by the code of ``entries_e01`` on the run's shared
  draws ('e01.cr2_testable', 300,000 draws per cell), with its interval (the range over the cells' intervals); the
  fractions that the entry quotes (0.77-1.00 at J = 5 and 1.000 at J = 16) are those of the same draws;
* the S5 HTZ veto: P(Bin(n, p) >= x_min(n)), x_min the smallest count with a Clopper-Pearson lower limit > 0.075, at
  integer effective counts n; its largest false-veto probability over the counts n = 1, ..., 2,000 that the null arm
  can give, summed in rational arithmetic at the maximum (29/4000 at n = 3, a rounding tie at the printed 0.0001); the
  expected effective count 200 f to 2,000 f: the 2,000 f expected testable replicates of the null arm over a design
  effect between 1 and the replicates of a profile cluster, 10 (cond.fdr_claim_rule), R / profiles of the null arm of
  sim.cond_s5;
* the S4b raise cost: (R - 100) x |E1(J*)| stage-2 fits at the planning fit cost of sim.budget (0.5 ms), one fit per
  edge and replicate.

Monte Carlo figures ((ii)): the profile-clustered Korn-Graubard rule of shared.mc_interval on the S5 null arm, 200
profiles x 10 replicates (R = 2,000; 5 replicates in the package at R = 1,000), 300,000 runs per law, fixed seeds.  In a
run each profile has m testable contrasts per replicate (m = K_e, and 1 at K_e = 2, whose two contrasts count once,
sim.cond_s5) and a non-coverage pi drawn from the Beta law with the pooled non-coverage as its mean and the stated
between-profile SD (pi constant at SD 0); its pooled non-coverage count over its replicates is Bin(10 m, pi) with
independent contrasts and m Bin(10, pi) with perfectly correlated ones; the run passes when the Korn-Graubard upper
limit over the 200 profiles (``sagmb.sim.intervals.kg_limits``, the profile the cluster) is <= 0.075.  The K_e laws: the
planning law, a constant K_e at the planning value that the passage of the figure states (6 / 6 / 5 / 2, above); the
two-point mix on {2, K_e at most} at the mean K_e, whose share of the upper point is (mean - 2) / (K_e at most - 2) at
the unrounded mean of design_edge_sets.csv (the entry's 'near-identical two-point mixes of J* = 5 and 8' are those of
the unrounded means, which round to the same 6.08), each J* at its own share.  Every figure of one law reads one shared
computation (seeds from ``'arithmetic.shared.e03.ii.<law>'``): the constant laws of J* = 5 and 8, whose planning K_e is
the same, are one law, and the perfectly correlated constant laws of K_e = 6 and 5 are drawn on common draws (the
entry's 'one probability').  The planning runs that the entry pools over sets are not repeated: each law has the test's
own 300,000 runs.  A (ii) figure is the pass rate with its Clopper-Pearson interval; a bound over a class of laws holds
when every law's interval satisfies it, so its result is the law with the smallest lower limit; a range is the smallest
and the largest estimate over its laws.

Joint figures, by the rule the entry states: products of the component probabilities, independent cells, each exactly
computed component unrounded and each (ii) at its Monte Carlo estimate, so a product with a (ii) factor is a Monte Carlo
figure whose 95% interval is the other factors times the Clopper-Pearson interval of that (ii) over its 300,000 runs,
and a bound on it holds when that whole interval satisfies it; at J* = 5 the interval also carries that of (iii)
(below).  Meaningful: T0 T1 T2 T3 (iii) (ii); point-null: T0, the point-null T1, T2, T3, (iii), (ii) and 1 - P(false
veto), at the effective count 500 (the largest false-veto probability of the counts 500 / 1,000 / 2,000 at which the
entry states it, and gives the joint figures) and, 'at any count', at the largest false-veto probability over the
counts; T0 to T3 at the limits of the family's clause of the criterion (the point-null T2 and T3 otherwise 'as for the
meaningful family': its FDR, calls and design effect); T2 and T3 at the design effect of the passage that states the
joint figure (the joint rule's 10, the low-resolution case's 10, the 20 outside the planning bound, the 20 of the
boundary clause's point-null figure).  At J* = 5 the (iii) factor is a Monte Carlo factor too, as the interval clause of
the joint rule states it ('(iii) at J* = 5 is a Monte Carlo factor too: ... every J* = 5 product and bound takes the
interval from the other factors times the lower limits of (iii) and of that (ii) to the other factors times their upper
limits'): it enters every J* = 5 product and bound at its recomputed estimate (entry 1's Monte Carlo of the testable
fractions).  The other factors are the factors of the product but (iii) and the (ii): the exactly computed components
(T0 to T3 and, for the point-null family, 1 - P(false veto)), in the code the product of the factors but the (ii)
(:func:`base`, which holds (iii) at its estimate) over the (iii) estimate.  The interval of a J* = 5 product or bound
runs from the other factors x the lower limit of (iii) x the lower limit of the (ii) to the other factors x the upper
limit of (iii) x the upper limit of the (ii), the interval of (iii) being that of entry 1's J = 5 check (the range of
its pass probability over the 95% Clopper-Pearson intervals of the fractions, ``entries_e01._check_pass``); such an
interval is no normal interval, and its result carries no standard error.  This holds for the planning and the extreme
figures, the bounds 'at any count', the figures at the design effect 20, the copies of the boundary clause and the
figures of the package not chosen, at J* = 5 only: at J* = 8 and 12 (iii) is 1 and at J* = 16 it is exact, and the
interval of a product is that of its (ii) alone (the other factors x the limits of the (ii)).  The clause is read
(:func:`iii_interval`): the J* and the J of the check that it names, its two levels and its replicates per cell must be
those of the computation (ValueError otherwise, so that a change of the clause is seen), and a Monte Carlo (iii) at a J*
that the clause does not name raises too.  The design effects above which the J* = 16 joint figures fall below 0.90 are
Monte Carlo figures in the same way: the design effect at the estimate of the planning (ii), with the design effects at
the ends of its interval as their interval.  The extreme (ii) case is the perfectly correlated two-point mix at J* = 5,
8 and 12 and the one-contrast law at J* = 16; a point-null figure that names no between-profile SD takes the extreme
case at SD 0, and the package not chosen its extreme case at SD 0 (and only its planning figure at J* = 16, the one the
entry states there).

Flags (sim.replicate_policy (D)): the meaningful and point-null planning joint figures carry the nominal role (low
resolution below 0.90), at the design effect 10 and at 20; the entry's low-resolution cases are J* = 16 at the design
effect 10 and the design effect 20 at every J*.  The extreme-case and 'at any count' joint figures, stated next to the
planning ones under other (ii) laws or veto counts, carry no role, nor do those of the package not chosen (T0, T1 and
S5 at R = 1,000), which the entry calls low resolution but which is no design of the entry, so that the lists hold the
two cases of its flag statement.  The pass probabilities of a T0 or T1, a T2 or T3 and an S5 null row at 1.5 x nominal
carry the one-cell role (low protection above 0.10): the licence probability with that row at 1.5 x nominal is at most
its row's pass probability.  The entry's low-protection statement on the veto ('P(veto | 0.075) <= 0.025 at every
count, so the veto is low-protection') states no licence probability with the veto cell at 0.075, so no figure carries
that case and the list is empty.

The boundary clause of the entry restates figures stated earlier in it, with the approximate probability that a
fresh 300,000-run recomputation contradicts them, computed from the planning runs: each restated figure is registered
again at the clause (``e03.boundary.*``), by the computation of its first statement at the parameters that the clause
states for it (the design effect 20 of a point-null figure, the SD 0.10 of a (ii) range end; it names the others by
their value and J*, as their first statement does) and on the same shared draws, so that the two copies cannot drift
apart; the bracketed probabilities and 'one set contradicts it', which describe the planning runs and not a quantity
of the keys, are not recomputed.  Its sentence on the J* = 5 joint figures names four of them by their value alone
('every J* = 5 joint figure stated to three decimals (0.978, 0.981, 0.877 and 0.880 among them)'): they are registered
again in the same way, each by the computation of the one J* = 5 joint figure that the entry states with that value,
at the parameters of that first statement (the meaningful and the point-null planning figures at the joint rule's
design effect, 0.978 and 0.981, and the two at the design effect 20 outside the planning bound, 0.877 and 0.880; the
sentence states no design effect).  The sentence after it names the J* = 5 joint figures 0.919, 0.789 and 0.922 again
and says that their brackets, and 'one set contradicts it' at 0.789, are those of the planning runs, 'with (iii) at
its planning estimate (2,000 replicates per cell) and the interval of their (ii) alone, without the interval of
(iii)'.  It describes the planning runs, as the brackets do, and states no quantity to recompute: no figure is
registered on it and its numbers are not read.  The three figures keep the copies of their own statements in the
clause, whose intervals carry that of (iii), as that of every J* = 5 product of the test does.  What the clause says
of its figures (that the 95% interval of each, and that of (iii), holds a rounding boundary) is a statement on these
intervals and is not compared: the committed test compares each figure with its print.  Not registered here: the
|E1(J*)| that sim.cond_s4b, shared.edge_sets and assoc.e4 quote as S1 values (``entries_s1``) and
cond.fdr_claim_rule's false-veto bound 0.0073 (``entries_reference``).
"""
from __future__ import annotations

import functools
import hashlib
import io
import math
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

from sagmb import common
from sagmb.data import pinning
from sagmb.sim import intervals as I
from sim_arithmetic import entries_e01 as E01
from sim_arithmetic import harness as H

ENTRY = 3
OC = H.entry_field(ENTRY)
NAMED = H.entry_field(ENTRY, "named_cells")
VETO_CELLS = H.entry_field(ENTRY, "veto_cells")
CRITERION = H.entry_field(ENTRY, "criterion")
LIMITS = H.entry_field(ENTRY, "limits")
RULE = "cond.fdr_claim_rule"
SCREEN = "cond.screen_multiplicity"
S4B = "sim.cond_s4b"
S5 = "sim.cond_s5"
EDGE_SETS = "shared.edge_sets"
BUDGET = "sim.budget"
J_MIN_SIZE = "sim.cond_j_min_size"

J_STARS = (5, 8, 12, 16)
DESIGN_TABLE = "design_edge_sets.csv"
RUNS = H.MIN_DRAWS               # runs of the (ii) rule per law, the comparison rule's minimum
CHUNK = 10_000                   # runs drawn at once
DE_BRACKET = (1.0, 20.0)         # the design effects searched for the J* = 16 thresholds
Z975 = float(stats.norm.ppf(0.975))

# anchors of the entry's numbers
NAMED_CELLS = ("the S4b truth cells T0 and T1 at R = 2,000 and T2 and T3 at R = 100 (sim.cond_s4b, on E1 at J*); the "
               "S5 null arm of sim.cond_s5 at R = 2,000 (200 profiles, replicate r on profile r mod 200)")
VETO_R = "for point_null, the S5 null arm (R = 2,000)"
LIMIT_T01 = "(i) T0 and T1 FWER upper limits <= 0.075"
LIMIT_T23 = "T2 and T3 mean-FDP upper limits <= 0.075"
LIMIT_PN_T0 = "the T0 point-null FWER upper limit <= 0.075"
LIMIT_PN = "the point-null mean-FDP upper limits in T1, T2 and T3 <= 0.075"
LIMIT_II = "has a profile-clustered Korn-Graubard upper limit <= 0.075"
LIMIT_VETO = "is not > 0.075"
T01 = "T0, T1 at FWER 0.05: 0.996 each (0.021 if one is at 0.075)"
T23 = ("T2, T3 at FDR 0.05: >= 0.95 each if the per-replicate FDP SD <= 0.069 (normal approximation at R = 100); 0.025 "
       "at FDR 0.075")
DESIGN = ("stated at J* = 5 / 8 / 12 / 16 (|E1| = 12,638 / 12,597 / 11,290 / 6,222 edges, mean K_e 6.08 / 6.08 / "
          "5.41 / 2.00, K_e at most 10 / 10 / 9 / 2, the states with an E1 edge-state; design_edge_sets.csv)")
II_INTRO = ("(ii) at a pooled non-coverage of 0.05, Monte Carlo of the profile-clustered Korn-Graubard rule (200 "
            "profiles x 10 replicates; at least 300,000 runs of the rule per figure, SE at most 0.001;")
BOUND = (">= 0.988 / 0.988 / 0.986 at J* = 5 / 8 / 12 with independent contrasts within a replicate and a "
         "between-profile SD of the non-coverage <= 0.05")
PLAN = "(1.000 at the planning K_e = 6 / 6 / 5 and SD 0.02;"
SD10 = "0.63-0.83 / 0.63-0.83 / 0.62-0.83 at an SD of 0.10)"
CORR = ("0.996 / 0.958 at a constant K_e (6 at J* = 5 and 8, 5 at J* = 12) with perfectly correlated contrasts and a "
        "between-profile SD of 0 / 0.05")
MIX = "the two-point K_e mix on {2, 10} (J* = 5 and 8) or {2, 9} (J* = 12) at the mean K_e"
EXT = ("0.940 / 0.920 / 0.807 at J* = 5 and 8 and 0.938 / 0.917 / 0.801 at J* = 12 at a between-profile SD of 0 / 0.02 "
       "/ 0.05")
J16_KE = "at J* = 16 every E1 edge has K_e = 2, so a replicate has one contrast"
J16 = "0.995 / 0.993 / 0.958 at a between-profile SD of 0 / 0.02 / 0.05 (0.73 at 0.10)"
PROTECTION = "0.025 / 0.025 / 0.025 / 0.021 at a non-coverage of 0.075 (planning case)"
III = ("(iii): 0.991 / 1 / 1 / 0.997 (J* = 5: the J = 5 check at the generator-weight testable fractions 0.77-1.00; "
       "J* = 8 and 12: no label applies; J* = 16: the J = 16 check at testable fraction 1.000)")
EDGES = "T2 has 632 / 630 / 565 / 311 meaningful non-null edges (5% of E1; T3 10%: 1,264 / 1,260 / 1,129 / 622)"
CALLS = ("power >= 0.5 at |mu| = 0.3 and a design effect <= 10 give >= 158 / 157.5 / 141.25 / 77.75 expected calls (T3 "
         "316 / 315 / 282.25 / 155.5)")
SDS = "an FDP SD <= 0.055 / 0.055 / 0.058 / 0.078 (T3 0.039 / 0.039 / 0.041 / 0.055)"
PASS10 = "and T2 0.995 / 0.995 / 0.991 / 0.892, T3 about 1 / about 1 / about 1 / 0.995 (at a design effect of 20"
PASS20 = ("(at a design effect of 20, outside that bound: T2 0.897 / 0.896 / 0.862 / 0.619, T3 0.995 / 0.995 / 0.991 / "
          "0.892)")
JOINT_RULE = "Meaningful jointly (products of the component probabilities, independent cells, design effect 10;"
III_INTERVAL = ("(iii) at J* = 5 is a Monte Carlo factor too: the J = 5 check is computed at testable fractions "
                "estimated by Monte Carlo, so its 95% interval is the range of its pass probability over the 95% "
                "Clopper-Pearson intervals of those fractions in a recomputation at 300,000 replicates per cell, and "
                "every J* = 5 product and bound takes the interval from the other factors times the lower limits of "
                "(iii) and of that (ii) to the other factors times their upper limits")
JOINT = ("0.978 / 0.987 / 0.982 / 0.871 (planning: K_e = 6 / 6 / 5 / 2, independent contrasts, between-profile SD "
         "0.02)")
JOINT_EXT = ("in the extreme (ii) case at a between-profile SD of 0 / 0.05: 0.919 / 0.789 at J* = 5, 0.928 / 0.796 at "
             "J* = 8 and 0.921 / 0.787 at J* = 12 (0.873 / 0.841 at J* = 16, where only that SD varies)")
POINT_NULL = ("Point-null: T0 0.996; T1 0.999 at an FDR of 0.05 for any FDP SD <= 0.22, so for every FDP law with that "
              "mean, whose SD is at most 0.218 (R = 2,000; under PRDS its FDR is <= q m0/m = 0.04, inference)")
VETO = ("the S5 omnibus veto has P(veto | non-coverage 0.05) < 1e-5 and P(veto | 0.10) = 0.52 / 0.78 / 0.98 at an "
        "n_eff of 500 / 1,000 / 2,000")
PN_JOINT = ("jointly 0.981 / 0.990 / 0.986 / 0.874 (planning) and 0.922 / 0.931 / 0.924 in the extreme (ii) case at "
            "J* = 5 / 8 / 12 (0.876 / 0.844 at J* = 16 at a between-profile SD of 0 / 0.05)")
COUNT = ("The veto is read at every effective count (expected 200 f to 2,000 f; >= 50 at every design effect <= 10 "
         "only if f >= 0.25)")
FALSE_VETO = "P(veto | 0.05) <= 0.0073 at any count (7.6e-4 at n_eff 50, 7.2e-5 at 200)"
ANY_COUNT = ("so point-null jointly >= 0.972 / 0.982 / 0.978 / 0.867 (planning) and >= 0.913 / 0.923 / 0.915 (extreme "
             "(ii) case; 0.836 at J* = 16 at a between-profile SD of 0.05) at any count")
VETO_POWER = "P(veto | 0.10) = 0.058 / 0.20 at n_eff 50 / 200 and P(veto | 0.15) = 0.33 / 0.90"
VETO_075 = "P(veto | 0.075) <= 0.025 at every count, so the veto is low-protection (sim.replicate_policy (D))"
LOW_RES = ("J* = 16 at the design effect 10, where the T2 FDP SD is 0.078, above the threshold 0.069 (exceeded at "
           "every design effect above 7.87), and meaningful and point-null jointly are 0.871 and 0.874 (below 0.90 "
           "above a design effect of 9.06 and 9.16)")
LOW_RES_CASE = "J* = 16 at the design effect 10, where the T2 FDP SD is 0.078"
DE20 = ("outside the planning bound, at a design effect of 20, every J* (meaningful 0.877 / 0.884 / 0.846 / 0.542, "
        "point-null 0.880 / 0.887 / 0.849 / 0.544)")
DE20_CASE = "outside the planning bound, at a design effect of 20, every J*"
FIX = ("T2 at R = 128 would restore the threshold at J* = 16 and the design effect 10 (threshold 0.0785 at that R "
       "against the SD 0.0782; 28 more replicates, 0.024 / 0.049 CPU-h if J* = 16 / 5, since no R depends on J*)")
B_II = ("(ii) 0.920 at J* = 5 and 8 (0.02), 0.807 at J* = 5 (0.09; one set contradicts it) and at J* = 8 (0.03), 0.940 "
        "at J* = 8 (0.02), 0.938 (0.08; one set contradicts it), 0.801 (0.03) and the lower end 0.62 at an SD of 0.10 "
        "(0.01) at J* = 12, and 0.993 (0.01) and 0.021 (0.01) at J* = 16")
B_MEANINGFUL = ("meaningful jointly 0.919 (0.01) and 0.789 (0.07; one set contradicts it) at J* = 5, 0.796 (0.02) at "
                "J* = 8, 0.921 (0.02) and 0.787 (0.02) at J* = 12, and 0.873 (0.05) and 0.841 (0.01) at J* = 16")
B_POINT_NULL = ("point-null jointly 0.922 (0.02) at J* = 5, 0.924 (0.01) at J* = 12, and 0.876 (0.02), 0.844 (0.04) "
                "and, at a design effect of 20, 0.544 (0.06) at J* = 16")
B_DE = "the design effects 9.06 (0.03) and 9.16 (0.01)"
B_BOUNDS = "the bound at any count >= 0.923 at J* = 8 (0.13), missed by one set"
B_J5 = "every J* = 5 joint figure stated to three decimals (0.978, 0.981, 0.877 and 0.880 among them)"
FALLBACK = ("At T0, T1 and S5 at R = 1,000 (not chosen): meaningful 0.78 (planning) to 0.53 (extreme) at J* = 5, 0.79 "
            "to 0.53 at J* = 8, 0.78 to 0.53 at J* = 12 and 0.61 at J* = 16, low resolution")
F1W = "at every J* at the design effect 10 (threshold 0.069)"
LIMITS_COUNT = ("expected effective count 200 f to 2,000 f, f the expected HTZ-testable fraction of the 2,000 null-arm "
                "replicates")
# anchors of the other keys
S4B_T1 = "T1 20% of edges with one uniformly drawn eligible state at mu = +-0.05 (sub-margin)"
S4B_T2 = "T2 = T1 plus 5% of edges with one state at mu = +-0.2 or +-0.3 (equal shares)"
S4B_T3 = "T3 = T1 plus 10% such edges"
S4B_R = "R = 2,000 for T0 and T1 and R = 100 for T2 and T3"
E1_MIN_KE = "E1 = E_ref pairs with >= 2 E1-eligible states"
RULE_COUNT = ("is between 200 f and 2,000 f, where f is the expected HTZ-testable fraction of the 2,000 null-arm "
              "replicates and the design effect lies between 1 and 10 (10 replicates per profile)")
SCREEN_PN_Q = "the point-null HTZ omnibus forms a secondary family per pair set, BH at q = 0.05"
S5_POOLED = "in which the profile (its 10 replicates pooled) is the cluster"
RULE_R_T01 = "in S4b T0 and T1 (R = 2,000 each)"                     # cond.fdr_claim_rule: the R of the named cells
RULE_R_T23 = "in S4b T2 and T3 (R = 100 each)"
RULE_R_S5 = "(sim.cond_s5; R = 2,000)"
RULE_R_PN_T0 = "in S4b T0 (every point-null hypothesis null; R = 2,000)"
RULE_R_PN = "in T1 (R = 2,000), T2 and T3 (R = 100 each)"
RULE_RESAMPLES = "2,000 resamples of the replicates"                 # cond.fdr_claim_rule and entry 3's limits
MC_INTERVAL = "shared.mc_interval"
MC_RESAMPLES = "2,000 resamples of the replicates or draws"
S5_ONCE = "for K_e = 2 the two contrasts count once"
S5_PROFILES = "200 profile edges drawn uniformly without replacement from E1 at J*"
S5_ROUND_ROBIN = "replicate r uses profile r mod 200 (round-robin)"
S5_R = "null (arm=null) at a constant latent correlation (R = 2,000;"
FIT_COST = "both ends use the S4b stage-2 fit cost of 0.5 ms"
LABELS = ("if app.cond_j_min = 16 and J = 16 does not pass", "if app.cond_j_min = 5 and J = 5 does not pass")


# ----------------------------------------------------------------------------- binomial and normal arithmetic
def p_pass(n: int, p: float, limit: float) -> float:
    """P(Clopper-Pearson upper limit <= limit | Bin(n, p)), 0 when no count passes."""
    xm = I.max_passing_count(int(n), limit)
    return float(stats.binom.cdf(xm, int(n), p)) if xm >= 0 else 0.0


def p_veto(n, p: float, limit: float):
    """P(Clopper-Pearson lower limit > limit | Bin(n, p)) at integer counts n (an array of them allowed)."""
    na = np.asarray(n)
    xv = I.min_vetoing_count(na, limit)
    out = np.where(xv <= na, stats.binom.sf(xv - 1, na, p), 0.0)
    return float(out) if out.ndim == 0 else out


def false_veto_max(p, limit: float, n_max: int) -> Fraction:
    """The largest P(veto | non-coverage p) over the counts n = 1, ..., n_max, exact: the maximising n found in floats,
    their binomial tails summed in rational arithmetic at the decimal p of the text."""
    n = np.arange(1, n_max + 1)
    pv = p_veto(n, float(p), limit)
    q = I.as_fraction(p)

    def tail(m: int) -> Fraction:
        xv = I.min_vetoing_count(m, limit)
        return sum((math.comb(m, x) * q ** x * (1 - q) ** (m - x) for x in range(xv, m + 1)), Fraction(0))
    return max(tail(int(m)) for m in n[pv >= pv.max() * (1 - 1e-9)])


def p_boot(R: int, fdr: float, sd: float, limit: float) -> float:
    """P(replicate-bootstrap 95% upper limit of the mean FDP over R replicates <= limit | realised FDR fdr,
    per-replicate FDP SD sd), normal approximation."""
    se = sd / math.sqrt(R)
    return float(stats.norm.cdf((limit - Z975 * se - fdr) / se))


def sd_threshold(R: int, fdr: float, target: float, limit: float) -> float:
    """The largest per-replicate FDP SD with p_boot(R, fdr, SD) >= target."""
    return (limit - fdr) * math.sqrt(R) / (Z975 + float(stats.norm.ppf(target)))


def r_needed(sd: float, fdr: float, target: float, limit: float) -> int:
    """The smallest R with p_boot(R, fdr, sd) >= target."""
    k = (Z975 + float(stats.norm.ppf(target))) * sd / (limit - fdr)
    R = max(1, math.ceil(k * k - 1e-12))
    while p_boot(R, fdr, sd, limit) < target:
        R += 1
    while R > 1 and p_boot(R - 1, fdr, sd, limit) >= target:
        R -= 1
    return R


def half_up_int(x) -> int:
    return math.floor(Fraction(x) + Fraction(1, 2))


# ----------------------------------------------------------------------------- the design table
@dataclass(frozen=True)
class E1Design:
    edges: int                   # |E1(J*)|
    ke_sum: int                  # the sum of K_e over E1
    states: int                  # the states with an E1 edge-state

    @property
    def mean_ke(self) -> Fraction:
        return Fraction(self.ke_sum, self.edges)


def design_rows(pinned: bool) -> pd.DataFrame:
    """design_edge_sets.csv, parsed from the bytes read: through ``pinning.pinned_path`` when the figure declared pinned
    inputs at its registration (and the SHA-256 that sim_design_inputs.csv lists checked against those bytes), else
    from ``common.TABLES``; ValueError when the pin table has been written or removed since the registration."""
    if pinning.table_path().exists() != pinned:
        raise ValueError(f"{pinning.TABLE_NAME} was {'removed' if pinned else 'written'} after the registration; "
                         "register the module again")
    key = f"{{TABLES}}/{DESIGN_TABLE}"
    raw = (pinning.pinned_path(key) if pinned else common.TABLES / DESIGN_TABLE).read_bytes()
    if pinned:
        listed = pinning.read_table().set_index("path").loc[key, "sha256"]
        got = hashlib.sha256(raw).hexdigest()
        if got != listed:
            raise pinning.PinMismatch(f"{key}: sha256 {got[:12]} != pinned {listed[:12]} ({pinning.TABLE_NAME}); the "
                                      "table changed while it was read")
    return pd.read_csv(io.BytesIO(raw))


def e1_design(ctx, pinned: bool) -> dict[int, E1Design]:
    """{J*: E1Design} of the primary dataset at the universe detection threshold (the keys' shared.datasets and
    shared.universe_detection): |E1| (row 'E1'), the K_e sum (the 'E1 edge-states' rows less 'E1 any state' - 'E1',
    the edges with one eligible state) and the states whose 'E1 edge-states' count is positive."""
    t = design_rows(pinned)
    dataset = next(d for d, role in ctx.texts["shared.datasets"].items() if role == "primary")
    t = t[(t.dataset == dataset) & np.isclose(pd.to_numeric(t.universe_threshold, errors="coerce"),
                                              float(ctx.texts["shared.universe_detection"]))]
    j_min = pd.to_numeric(t.j_min, errors="coerce")
    out = {}
    for J in J_STARS:
        rows = t[j_min == J]
        e1, any_state = (rows[rows.edge_set == s].n_pairs for s in ("E1", "E1 any state"))
        states = rows[rows.edge_set == "E1 edge-states"].n_pairs
        if len(e1) != 1 or len(any_state) != 1 or states.empty:
            raise ValueError(f"{DESIGN_TABLE}: {len(e1)} 'E1', {len(any_state)} 'E1 any state' and {len(states)} 'E1 "
                             f"edge-states' rows of {dataset} at J = {J}")
        single = int(any_state.iloc[0]) - int(e1.iloc[0])
        out[J] = E1Design(int(e1.iloc[0]), int(states.sum()) - single, int((states > 0).sum()))
    return out


def min_ke(ctx) -> int:
    """The fewest eligible states of an E1 pair (shared.edge_sets: E1 = the pairs with >= 2 eligible states)."""
    return int(ctx.numbers(EDGE_SETS, None, E1_MIN_KE)[0])


def common_ke(ctx, J: int, pinned: bool) -> int:
    """The K_e of every E1 edge at J*, when one value is forced: the bound on K_e (the states with an E1 edge-state)
    equal to the fewest eligible states of an E1 pair; -1 when the two differ (no common value)."""
    states = e1_design(ctx, pinned)[J].states
    return states if states == min_ke(ctx) else -1


# ----------------------------------------------------------------------------- the inputs of the entry
class Inputs:
    """The numbers of the entry and of the keys it reads, from the texts; the design of the named cells from the keys
    that run them (sim.cond_s4b and sim.cond_s5), whose restatements in the entry are figures of their own.  Every
    other parameter comes from the passage that states the figures computed at it, also where another passage
    states the same value (the limits of each family from its own clause of the criterion, the FDR of T2 and T3 and
    that of the point-null T1, the pooled non-coverage of (ii) and the HTZ non-coverage of the veto, the design effects
    of the inference sentence, the joint rule, the low-resolution case and its fix)."""

    def __init__(self, ctx):
        self.r_t01, self.r_t23 = s4b_r(ctx)                              # T0 and T1 (the point-null T1), T2 and T3
        self.r_s5, self.profiles = s5_design(ctx)
        self.reps = replicates_per_profile(self.r_s5, self.profiles)    # replicate r on profile r mod 200
        # the criterion: meaningful (i) T0 and T1, T2 and T3; point_null T0, T1-T3; (ii); the veto
        self.limit_t01, self.limit_t23, self.limit_pn_t0, self.limit_pn, self.limit_ii, self.limit_veto = (
            float(ctx.numbers(H.REGISTER, CRITERION, a)[-1])
            for a in (LIMIT_T01, LIMIT_T23, LIMIT_PN_T0, LIMIT_PN, LIMIT_II, LIMIT_VETO))
        v = ctx.numbers(H.REGISTER, OC, T01)                             # [0.05, 0.996, 0.021, 0.075]
        self.fwer = float(v[0])
        v = ctx.numbers(H.REGISTER, OC, T23)                             # [0.05, 0.95, 0.069, 100, 0.025, 0.075]
        self.fdr, self.target = float(v[0]), float(v[1])
        self.nc = float(ctx.numbers(H.REGISTER, OC, II_INTRO)[0])        # the pooled non-coverage of (ii)
        v = ctx.numbers(H.REGISTER, OC, DESIGN)                          # [5, 8, 12, 16, |E1| x 4, ...]
        self.e1 = dict(zip(J_STARS, (int(x) for x in v[4:8])))
        self.shares = s4b_shares(ctx)
        # the inference sentence: its power at its |mu| and design effect (<= 10), and 20 in its parenthesis
        v = ctx.numbers(H.REGISTER, OC, CALLS)                           # [0.5, 0.3, 10, 158, ...]
        self.power, self.de_calls = Fraction(v[0]), float(v[2])
        mus = ctx.numbers(S4B, None, S4B_T2)[1:]                         # the |mu| of T2 and T3, equal shares
        self.share_mu = Fraction(sum(m == v[1] for m in mus), len(mus))  # the share of the edges at that |mu|
        self.de_pass20 = float(ctx.numbers(H.REGISTER, OC, PASS20)[0])   # [20, 0.897, ...]
        self.de = float(ctx.numbers(H.REGISTER, OC, JOINT_RULE)[0])      # the joint rule
        self.de20 = float(ctx.numbers(H.REGISTER, OC, DE20)[0])          # the joint figures outside the planning bound
        v = ctx.numbers(H.REGISTER, OC, POINT_NULL)                      # [0.996, 0.999, 0.05, 0.22, 0.218, 2,000, ...]
        self.pn_fdr, self.pn_sd = float(v[2]), float(v[3])
        v = ctx.numbers(H.REGISTER, OC, VETO)                            # [0.05, 1e-5, 0.10, ..., 500, 1,000, 2,000]
        self.veto_nc = float(v[0])                                       # the HTZ non-coverage of the veto statement
        self.n_veto = int(v[6])                                          # the smallest of the n_eff 500 / 1,000 / 2,000
        self.fv_nc = ctx.numbers(H.REGISTER, OC, FALSE_VETO)[0]          # [0.05, 0.0073, ...], kept as its decimal
        v = ctx.numbers(H.REGISTER, OC, LOW_RES)                         # [16, 10, 0.078, 0.069, 7.87, ..., 0.90, ...]
        self.j_lowres, self.de_lowres, self.joint_floor = int(v[0]), float(v[1]), float(v[7])  # 'below 0.90'
        v = ctx.numbers(H.REGISTER, OC, FIX)                             # [128, 16, 10, 0.0785, 0.0782, 28, ..., 16, 5]
        self.j_fix, self.de_fix, self.j_cost = int(v[1]), float(v[2]), (int(v[8]), int(v[9]))
        self.r_fallback = int(ctx.numbers(H.REGISTER, OC, FALLBACK)[0])
        self.reps_fallback = replicates_per_profile(self.r_fallback, self.profiles)
        self.ke_once = int(ctx.numbers(S5, None, S5_ONCE)[0])            # K_e = 2: its two contrasts count once

    def t0(self, fallback: bool = False) -> float:
        """T0 (and the meaningful T1) at the FWER of the Direct passage and the meaningful limit."""
        return p_pass(self.r_fallback if fallback else self.r_t01, self.fwer, self.limit_t01)

    def t0_point_null(self, fallback: bool = False) -> float:
        """The point-null T0 at the FWER of the Direct passage (the point-null passage names none) and the point-null
        T0 limit."""
        return p_pass(self.r_fallback if fallback else self.r_t01, self.fwer, self.limit_pn_t0)

    def t1_point_null(self) -> float:
        return p_boot(self.r_t01, self.pn_fdr, self.pn_sd, self.limit_pn)

    def nonnull(self, J: int, cell: str) -> Fraction:
        """The non-null edges of a truth cell, unrounded (its share of |E1(J*)|)."""
        return self.shares[cell] * self.e1[J]

    def calls(self, J: int, cell: str) -> Fraction:
        """The expected meaningful calls at the stated power: the rounded non-null edges x the share at its |mu|."""
        return half_up_int(self.nonnull(J, cell)) * self.share_mu * self.power

    def sd(self, J: int, cell: str, de: float) -> float:
        return math.sqrt(de * self.fdr * (1 - self.fdr) / float(self.calls(J, cell)))

    def t23(self, J: int, cell: str, de: float, limit: float | None = None) -> float:
        """T2 or T3 at the FDR of the Direct passage, at the meaningful limit unless ``limit`` (the point-null one)."""
        return p_boot(self.r_t23, self.fdr, self.sd(J, cell, de), self.limit_t23 if limit is None else limit)

    def threshold(self, R: int | None = None) -> float:
        return sd_threshold(self.r_t23 if R is None else R, self.fdr, self.target, self.limit_t23)

    def contrasts(self, ke: int) -> int:
        return 1 if ke == self.ke_once else int(ke)


def replicates_per_profile(R: int, profiles: int) -> int:
    """R / profiles: replicate r runs on profile r mod profiles (round-robin), so every profile has R / profiles."""
    if R % profiles:
        raise ValueError(f"R = {R} is no multiple of the {profiles} profiles")
    return R // profiles


def s4b_r(ctx) -> tuple[int, int]:
    """The R of the S4b truth cells by sim.cond_s4b: (T0 and T1, T2 and T3)."""
    v = ctx.numbers(S4B, None, S4B_R)                                    # [2,000, 100]
    return int(v[0]), int(v[1])


def s4b_shares(ctx) -> dict[str, Fraction]:
    """The shares of E1 edges with a meaningful shift in T2 and T3 by sim.cond_s4b (T1 plus 5% and 10% of edges)."""
    return {cell: Fraction(ctx.numbers(S4B, None, a)[0]) / 100 for cell, a in (("T2", S4B_T2), ("T3", S4B_T3))}


def s5_design(ctx) -> tuple[int, int]:
    """The R and the profile edges of the S5 null arm by sim.cond_s5."""
    return int(ctx.numbers(S5, None, S5_R)[0]), int(ctx.numbers(S5, None, S5_PROFILES)[0])


def mc_resamples(ctx) -> int:
    """The resamples of the replicate-bootstrap percentile interval of shared.mc_interval."""
    return int(ctx.numbers(MC_INTERVAL, None, MC_RESAMPLES)[0])


def s5_reps(ctx) -> int:
    """The replicates of a profile of the S5 null arm by sim.cond_s5: its R over its profile edges."""
    return replicates_per_profile(*s5_design(ctx))


def plan_ke(ctx) -> dict[int, int]:
    """The planning K_e of the joint figures at each J* (the constant law of their planning (ii) case)."""
    v = ctx.numbers(H.REGISTER, OC, JOINT)                               # [4 joint figures, 6, 6, 5, 2, 0.02]
    return dict(zip(J_STARS, (int(x) for x in v[4:8])))


def plan_sd(ctx) -> Decimal:
    """The between-profile SD of the joint figures' planning (ii) case."""
    return ctx.numbers(H.REGISTER, OC, JOINT)[8]


def ii_plan_ke(ctx, J: int) -> int:
    """The planning K_e of the (ii) figures at J*: that of the planning case of the (ii) bound at J* = 5, 8 and 12
    (6 / 6 / 5), and at J* = 16 the K_e of every E1 edge, which the (ii) passage of J* = 16 states."""
    if J == J_STARS[-1]:
        return j16_ke(ctx)
    v = ctx.numbers(H.REGISTER, OC, PLAN)                                # [1.000, 6, 6, 5, 0.02]
    return dict(zip(J_STARS[:-1], (int(x) for x in v[1:4])))[J]


def ii_plan_sd(ctx, J: int) -> Decimal:
    """The between-profile SD of the planning case of (ii) at J*: that of the (ii) bound's parenthesis at J* = 5, 8 and
    12 (0.02); at J* = 16, where no clause of (ii) states the planning case, that of the joint figures' planning case,
    the one passage that states it at J* = 16."""
    if J == J_STARS[-1]:
        return plan_sd(ctx)
    return ctx.numbers(H.REGISTER, OC, PLAN)[-1]                         # [1.000, 6, 6, 5, 0.02]


def j16_ke(ctx) -> int:
    """The K_e of every E1 edge at J* = 16, as the (ii) passage of J* = 16 states it (one contrast per replicate)."""
    return int(ctx.numbers(H.REGISTER, OC, J16_KE)[1])                  # [16, 2]


def mix_support(ctx, J: int) -> tuple[int, int]:
    """{2, K_e at most} of the two-point mix at J* = 5, 8 and 12."""
    v = ctx.numbers(H.REGISTER, OC, MIX)                                 # [2, 10, 5, 8, 2, 9, 12]
    return (int(v[0]), int(v[1])) if J in (int(v[2]), int(v[3])) else (int(v[4]), int(v[5]))


# ----------------------------------------------------------------------------- (iii)
def iii_check_j(ctx, J: int) -> int:
    """The J of the check that the (iii) passage names at J* ('J* = 5: the J = 5 check', 'J* = 16: the J = 16
    check')."""
    v = ctx.numbers(H.REGISTER, OC, III)            # [0.991, 1, 1, 0.997, 5, 5, 0.77, 1.00, 8, 12, 16, 16, 1.000]
    checks = {int(v[4]): int(v[5]), int(v[10]): int(v[11])}
    if J not in checks:
        raise ValueError(f"the (iii) passage names no check at J* = {J}")
    return checks[J]


def iii(ctx, J: int):
    """P(no 'size not verified' label | nominal) at J*: 1 where sim.cond_j_min_size has no label; the J = 16 check at
    the stated testable fraction (exact) and the J = 5 check of entry 1 (Monte Carlo), at the J that the passage names
    and the R and cells of entry 1's check cells (``entries_e01.check_design``)."""
    if J not in {int(ctx.numbers(J_MIN_SIZE, None, a)[0]) for a in LABELS}:
        return Fraction(1)
    v = ctx.numbers(H.REGISTER, OC, III)            # [0.991, 1, 1, 0.997, 5, 5, 0.77, 1.00, 8, 12, 16, 16, 1.000]
    if J == int(v[10]):
        return E01.check(ctx, iii_check_j(ctx, J), v[12])               # every check cell at testable fraction 1.000
    return E01._check_pass(ctx, iii_check_j(ctx, J))


def iii_value(ctx, J: int, r=None) -> float:
    """The (iii) factor of a product at J*: its estimate where it is a Monte Carlo result (``r``: the result, when the
    caller has computed it)."""
    r = iii(ctx, J) if r is None else r
    return float(r.estimate) if isinstance(r, H.MonteCarlo) else float(r)


def iii_interval(ctx, J: int, r) -> tuple[float, float] | None:
    """The 95% interval with which the (iii) result ``r`` of J* enters a joint product or bound, by the interval clause
    of the joint rule: None where (iii) is exact (the interval of a product is then that of its (ii) alone); at the J*
    that the clause names, where (iii) is a Monte Carlo factor, the interval of entry 1's check, the range of its pass
    probability over the 95% Clopper-Pearson intervals of the testable fractions (``entries_e01._check_pass``).
    ValueError unless the clause states this computation, so that a change of it is seen: (iii) a Monte Carlo result at
    the J* it names and at no other, its products and bounds at the same J*, the check that of the (iii) passage at
    that J*, both levels the level of ``sagmb.sim.intervals`` and the replicates per cell the draws of the result."""
    v = ctx.numbers(H.REGISTER, OC, III_INTERVAL)                        # [5, 5, 95, 95, 300,000, 5]
    j_star = int(v[0])
    if isinstance(r, H.MonteCarlo) != (J == j_star):
        raise ValueError(f"the interval clause states (iii) as a Monte Carlo factor at J* = {j_star}; at J* = {J} its "
                         f"recomputation is {'a Monte Carlo' if isinstance(r, H.MonteCarlo) else 'an exact'} result")
    if J != j_star:
        return None
    stated = (int(v[1]), int(v[5]), Fraction(v[2]) / 100, Fraction(v[3]) / 100, int(v[4]))
    computed = (iii_check_j(ctx, J), J, Fraction(str(I.LEVEL)), Fraction(str(I.LEVEL)), int(r.draws))
    if stated != computed:
        raise ValueError(f"the interval clause states the J = {stated[0]} check, products and bounds at J* = "
                         f"{stated[1]}, the levels {float(stated[2])} and {float(stated[3])} and {stated[4]:,} "
                         f"replicates per cell; the recomputation has the J = {computed[0]} check at J* = {J}, the "
                         f"level {I.LEVEL} and {computed[4]:,} replicates per cell")
    return float(r.lower), float(r.upper)


def testable_fractions(ctx, J: int) -> list:
    """Entry 1's Monte Carlo testable fractions of the check cells at J (one per nbar and tau), on its shared draws."""
    res = E01._cr2(ctx)
    return [res[(J, nbar, tau)] for nbar in E01.NBARS for tau in E01.TAUS]


# ----------------------------------------------------------------------------- (ii): the profile-clustered rule
def _beta(rng: np.random.Generator, sd: float, nc: float, shape) -> np.ndarray:
    """Profile non-coverages: the Beta law with mean nc and SD sd (nc everywhere at sd 0)."""
    if sd <= 0:
        return np.full(shape, nc)
    c = nc * (1 - nc) / sd ** 2 - 1
    return rng.beta(nc * c, (1 - nc) * c, shape)


def _kg_passes(x: np.ndarray, M: np.ndarray, limit: float) -> int:
    """Runs (rows) whose Korn-Graubard upper limit over the profiles (columns: x non-coverages among M tests, the
    profile the cluster, every profile with M >= 1) is <= limit."""
    N, X = M.sum(axis=1), x.sum(axis=1)
    S = np.square(x - (X / N)[:, None] * M).sum(axis=1)
    _, upper, _ = I.kg_limits(N, X, M.shape[1], S)
    return int(np.count_nonzero(upper <= limit))


def ii_passes(rng: np.random.Generator, *, runs: int, profiles: int, reps: int, m_lo: int, m_hi: int, share: float,
              rho: int, sd: float, nc: float, limit: float) -> int:
    """Passing runs of the rule: each profile has m_hi contrasts per replicate with probability ``share``, else m_lo;
    contrasts independent (rho 0) or perfectly correlated (rho 1) within a replicate."""
    passes = done = 0
    while done < runs:
        n = min(CHUNK, runs - done)
        m = np.where(rng.random((n, profiles)) < share, m_hi, m_lo) if share > 0 else np.full((n, profiles), m_lo)
        pi = _beta(rng, sd, nc, (n, profiles))
        x = rng.binomial(reps, pi) * m if rho else rng.binomial(reps * m, pi)
        passes += _kg_passes(x.astype(float), (reps * m).astype(float), limit)
        done += n
    return passes


def ii_passes_correlated(rng: np.random.Generator, *, runs: int, profiles: int, reps: int, ms: tuple, sd: float,
                         nc: float, limit: float) -> tuple:
    """Passing runs of the rule at each constant number of perfectly correlated contrasts in ``ms``, on common draws
    (a profile's count is m Bin(reps, pi) at every m)."""
    passes = [0] * len(ms)
    done = 0
    while done < runs:
        n = min(CHUNK, runs - done)
        b = rng.binomial(reps, _beta(rng, sd, nc, (n, profiles))).astype(float)
        for i, m in enumerate(ms):
            passes[i] += _kg_passes(b * m, np.full(b.shape, float(reps * m)), limit)
        done += n
    return tuple(passes)


def _num(x) -> str:
    return format(Decimal(str(x)).normalize(), "f")


def ii_const(ctx, ke: int, sd, nc=None, reps=None) -> H.MonteCarlo:
    """(ii) at a constant K_e with independent contrasts (one law for the J* that share it); the caller reads the K_e
    from the passage of its figure (:func:`ii_plan_ke`, :func:`plan_ke`, :func:`j16_ke`)."""
    inp = Inputs(ctx)
    nc = inp.nc if nc is None else float(nc)
    reps = inp.reps if reps is None else int(reps)
    m = inp.contrasts(ke)
    fn = functools.partial(ii_passes, runs=RUNS, profiles=inp.profiles, reps=reps, m_lo=m, m_hi=m, share=0.0, rho=0,
                           sd=float(sd), nc=nc, limit=inp.limit_ii)
    passes = ctx.shared(f"e03.ii.k{ke}.indep.sd{_num(sd)}.nc{_num(nc)}.r{reps}", fn)
    return H.mc_rate(passes, RUNS)


def ii_mix(ctx, J: int, rho: int, sd, pinned: bool, reps=None) -> H.MonteCarlo:
    """(ii) under the two-point K_e mix of J* at its mean K_e (design_edge_sets.csv)."""
    inp = Inputs(ctx)
    lo, hi = mix_support(ctx, J)
    share = (e1_design(ctx, pinned)[J].mean_ke - lo) / (hi - lo)
    reps = inp.reps if reps is None else int(reps)
    fn = functools.partial(ii_passes, runs=RUNS, profiles=inp.profiles, reps=reps, m_lo=inp.contrasts(lo),
                           m_hi=inp.contrasts(hi), share=float(share), rho=int(rho), sd=float(sd), nc=inp.nc,
                           limit=inp.limit_ii)
    passes = ctx.shared(f"e03.ii.mix.j{J}.{'corr' if rho else 'indep'}.sd{_num(sd)}.nc{_num(inp.nc)}.r{reps}", fn)
    return H.mc_rate(passes, RUNS)


def ii_corr(ctx, J: int, sd) -> H.MonteCarlo:
    """(ii) at the constant K_e of J* (6 at J* = 5 and 8, 5 at J* = 12) with perfectly correlated contrasts, the two
    K_e on common draws."""
    inp = Inputs(ctx)
    v = ctx.numbers(H.REGISTER, OC, CORR)                                # [0.996, 0.958, 6, 5, 8, 5, 12, 0, 0.05]
    kes = (int(v[2]), int(v[5]))
    ke = kes[0] if J in (int(v[3]), int(v[4])) else kes[1]
    fn = functools.partial(ii_passes_correlated, runs=RUNS, profiles=inp.profiles, reps=inp.reps,
                           ms=tuple(inp.contrasts(k) for k in kes), sd=float(sd), nc=inp.nc, limit=inp.limit_ii)
    passes = ctx.shared(f"e03.ii.corr.k{'-'.join(map(str, kes))}.sd{_num(sd)}.nc{_num(inp.nc)}.r{inp.reps}", fn)
    return H.mc_rate(passes[kes.index(ke)], RUNS)


def ii_extreme(ctx, J: int, sd, pinned: bool, reps=None) -> H.MonteCarlo:
    """The extreme (ii) case: the perfectly correlated two-point mix at J* = 5, 8 and 12, the one-contrast law at 16
    (at the K_e of every E1 edge that the (ii) passage of J* = 16 states)."""
    return ii_const(ctx, j16_ke(ctx), sd, reps=reps) if J == J_STARS[-1] else ii_mix(ctx, J, 1, sd, pinned, reps)


def ii_sd10(ctx, J: int, pinned: bool, sd=None) -> tuple:
    """(ii) at the between-profile SD 0.10 (of its passage, or ``sd`` as a restatement states it) with independent
    contrasts: the smallest and the largest estimate over the two-point mix and the planning constant of (ii)."""
    sd = ctx.numbers(H.REGISTER, OC, SD10)[-1] if sd is None else sd
    laws = (ii_mix(ctx, J, 0, sd, pinned), ii_const(ctx, ii_plan_ke(ctx, J), sd))
    return min(laws, key=lambda r: r.estimate), max(laws, key=lambda r: r.estimate)


def ii_extreme_sd(ctx, J: int, i: int, pinned: bool) -> H.MonteCarlo:
    """The extreme (ii) case at J* = 5, 8 and 12 at the i-th between-profile SD of its passage (0 / 0.02 / 0.05)."""
    return ii_mix(ctx, J, 1, ctx.numbers(H.REGISTER, OC, EXT)[9 + i], pinned)


def ii_j16(ctx, i: int) -> H.MonteCarlo:
    """(ii) at J* = 16 (one contrast per replicate) at the i-th between-profile SD of its passage (0 / 0.02 / 0.05 /
    0.10)."""
    v = ctx.numbers(H.REGISTER, OC, J16)                    # [0.995, 0.993, 0.958, 0, 0.02, 0.05, 0.73, 0.10]
    return ii_const(ctx, j16_ke(ctx), (v[3], v[4], v[5], v[7])[i])


def ii_protection(ctx, J: int) -> H.MonteCarlo:
    """(ii) at the non-coverage 0.075 in the planning case of (ii) (its K_e and its SD at J*)."""
    return ii_const(ctx, ii_plan_ke(ctx, J), ii_plan_sd(ctx, J), nc=ctx.numbers(H.REGISTER, OC, PROTECTION)[-1])


# ----------------------------------------------------------------------------- joint figures
def scaled(base: float, r: H.MonteCarlo, what: str) -> H.MonteCarlo:
    """base x a (ii) result: the product at its estimate, its interval the base times the (ii) interval."""
    return H.MonteCarlo(base * r.estimate, base * r.lower, base * r.upper, r.draws,
                        None if r.se is None else base * r.se, f"{what} x (ii) ({r.method})")


def base(ctx, J: int, family: str, de: float, veto: str = "plain", fallback: bool = False, third=None) -> float:
    """The factors of a joint figure but its (ii): T0, T1 (the point-null T1), T2 and T3 at the design effect, each at
    its family's limit of the criterion (the point-null T2 and T3 otherwise as for the meaningful family), (iii) at
    its estimate (``third``: its result, when the caller has computed it) and, for the point-null family,
    1 - P(false veto) at the effective count 500 and the non-coverage of the veto statement ('plain'), or at the
    largest false-veto probability over the counts at the non-coverage of the false-veto bound ('any')."""
    inp = Inputs(ctx)
    if family == "meaningful":
        t0 = t1 = inp.t0(fallback)
        limit = inp.limit_t23
    else:
        t0, t1, limit = inp.t0_point_null(fallback), inp.t1_point_null(), inp.limit_pn
    out = t0 * t1 * inp.t23(J, "T2", de, limit) * inp.t23(J, "T3", de, limit) * iii_value(ctx, J, third)
    if family == "point_null":
        pv = p_veto(inp.n_veto, inp.veto_nc, inp.limit_veto) if veto == "plain" else \
            float(false_veto_max(inp.fv_nc, inp.limit_veto, inp.r_s5))
        out *= 1 - pv
    return out


def joint(ctx, J: int, family: str, ii: H.MonteCarlo, de: float | None = None, veto: str = "plain",
          fallback: bool = False) -> H.MonteCarlo:
    """A joint figure: the product of its factors, each (ii) and a Monte Carlo (iii) at its estimate.  Its interval is
    the other factors times the interval of the (ii), the other factors being those of :func:`base` (all but the
    (ii)); at the J* at which (iii) is a Monte Carlo factor (5, by the interval clause of the joint rule,
    :func:`iii_interval`) it runs from the other factors times the lower limits of (iii) and of the (ii) to the other
    factors times their upper limits, the other factors then being those of :func:`base` over the (iii) estimate
    (all but (iii) and the (ii)); that result carries no standard error."""
    d = Inputs(ctx).de if de is None else de
    third = iii(ctx, J)
    b = base(ctx, J, family, d, veto, fallback, third)
    limits = iii_interval(ctx, J, third)
    if limits is None:
        return scaled(b, ii, f"{family} components")
    others = b / float(third.estimate)
    return H.MonteCarlo(b * ii.estimate, others * limits[0] * ii.lower, others * limits[1] * ii.upper,
                        min(int(ii.draws), int(third.draws)), None,
                        f"{family} components x (iii) x (ii) ({ii.method}); interval: the other factors times the "
                        "lower limits of (iii) and (ii) to the other factors times their upper limits")


def joint_planning(ctx, J: int, family: str, de: float | None = None, veto: str = "plain") -> H.MonteCarlo:
    """A joint figure with the planning (ii) of J* of the joint figures (constant planning K_e, independent contrasts,
    SD 0.02)."""
    return joint(ctx, J, family, ii_const(ctx, plan_ke(ctx)[J], plan_sd(ctx)), de=de, veto=veto)


def joint_extreme(ctx, J: int, family: str, k: int, pinned: bool) -> H.MonteCarlo:
    """A joint figure in the extreme (ii) case at the k-th between-profile SD of its passage (0 / 0.05; for the
    point-null family the SDs that its passage names at J* = 16, and SD 0 where it names none)."""
    if family == "meaningful":
        sd = ctx.numbers(H.REGISTER, OC, JOINT_EXT)[k]                    # [0, 0.05, ...]
    elif J == J_STARS[-1]:
        sd = ctx.numbers(H.REGISTER, OC, PN_JOINT)[13 + k]                # [..., 16, 0, 0.05]: the J* = 16 SDs
    else:
        sd = Decimal(0)                                                   # J* = 5, 8 and 12 name no SD: SD 0
    return joint(ctx, J, family, ii_extreme(ctx, J, sd, pinned))


def any_count_extreme(ctx, J: int, pinned: bool) -> H.MonteCarlo:
    """Point-null jointly at any count in the extreme (ii) case: at SD 0 at J* = 5, 8 and 12, at the SD its passage
    names (0.05) at J* = 16."""
    sd = Decimal(0) if J != J_STARS[-1] else ctx.numbers(H.REGISTER, OC, ANY_COUNT)[-1]
    return joint(ctx, J, "point_null", ii_extreme(ctx, J, sd, pinned), veto="any")


def de_star(ctx, family: str, q: float) -> float:
    """The design effect at which the joint figure of the low-resolution case (at its J*, 16) equals 0.90, at a
    planning (ii) of q."""
    inp = Inputs(ctx)
    J, target = inp.j_lowres, inp.joint_floor
    return float(brentq(lambda de: base(ctx, J, family, de) * q - target, *DE_BRACKET, xtol=1e-12))


def de_threshold(ctx, family: str) -> H.MonteCarlo:
    """The design effect above which the joint figure of the low-resolution case (J* = 16) is below 0.90: at the
    estimate of its planning (ii), with the design effects at the ends of the (ii) interval as its interval (the
    entry states no interval of a design effect at a J* whose (iii) is a Monte Carlo factor: ValueError there)."""
    J = Inputs(ctx).j_lowres
    if iii_interval(ctx, J, iii(ctx, J)) is not None:
        raise ValueError(f"(iii) is a Monte Carlo factor at J* = {J}, the J* of the low-resolution case, and the "
                         "entry states the interval of a design effect through its (ii) alone")
    r = ii_const(ctx, plan_ke(ctx)[J], plan_sd(ctx))
    lo, est, hi = (de_star(ctx, family, q) for q in (r.lower, r.estimate, r.upper))
    return H.MonteCarlo(est, lo, hi, r.draws, None, "the design effect at the (ii) estimate; interval: at the ends of "
                                                    "its interval")


# ----------------------------------------------------------------------------- registration
def register(reg):
    pinned = pinning.table_path().exists()          # the state in which the design-table figures read it
    reg.flags(ENTRY, low_resolution={"J* = 16, design effect 10": LOW_RES_CASE, "design effect 20": DE20_CASE})
    _design(reg, pinned)
    _restated(reg)
    _direct(reg)
    _ii(reg, pinned)
    _iii(reg)
    _t23(reg)
    _joint(reg, pinned)
    _point_null(reg, pinned)
    _veto(reg)
    _low_resolution(reg)
    _boundary(reg, pinned)
    _fallback(reg, pinned)
    _quotes(reg)


def _design(reg, pinned):
    for i, J in enumerate(J_STARS):
        reg.figure(f"e03.design.e1.j{J}", key=H.REGISTER, field=OC, anchor=DESIGN, printed=f"{_E1[J]:,}", kind="exact",
                   pinned_inputs=pinned, recompute=lambda ctx, J=J: e1_design(ctx, pinned)[J].edges)
        reg.figure(f"e03.design.mean_ke.j{J}", key=H.REGISTER, field=OC, anchor=DESIGN, printed=_MEAN_KE[i],
                   occurrence=_MEAN_KE_OCC[i], kind="exact", pinned_inputs=pinned,
                   recompute=lambda ctx, J=J: e1_design(ctx, pinned)[J].mean_ke)
        reg.figure(f"e03.design.ke_max.j{J}", key=H.REGISTER, field=OC, anchor=DESIGN, printed=_KE_MAX[i],
                   occurrence=_KE_MAX_OCC[i], kind="exact", pinned_inputs=pinned,
                   recompute=lambda ctx, J=J: e1_design(ctx, pinned)[J].states)


_E1 = {5: 12638, 8: 12597, 12: 11290, 16: 6222}          # as printed, for the registrations (the recomputation reads
_MEAN_KE, _MEAN_KE_OCC = ("6.08", "6.08", "5.41", "2.00"), (0, 1, None, None)      # the design table)
_KE_MAX, _KE_MAX_OCC = ("10", "10", "9", "2"), (0, 1, None, None)


def _restated(reg):
    """The entry's restatements of the design of its named cells, each an exact figure against the key that runs the
    cell: the R of the S4b truth cells and the T2 and T3 shares of non-null edges (sim.cond_s4b), the R, the profiles
    and the round-robin of the S5 null arm (sim.cond_s5)."""
    def fig(fid, field, anchor, printed, recompute, occurrence=None, note=""):
        reg.figure(f"e03.{fid}", key=H.REGISTER, field=field, anchor=anchor, printed=printed, occurrence=occurrence,
                   kind="exact", recompute=recompute, note=note)
    # sim.cond_s4b: R = 2,000 for T0 and T1 (the point-null T1 is T1's), R = 100 for T2 and T3
    for fid, field, anchor, printed, occ, i in (("named.r_t01", NAMED, NAMED_CELLS, "2,000", 0, 0),
                                                ("named.r_t23", NAMED, NAMED_CELLS, "100", None, 1),
                                                ("t23.r", OC, T23, "100", None, 1),
                                                ("pn.r", OC, POINT_NULL, "2,000", None, 0)):
        fig(fid, field, anchor, printed, lambda ctx, i=i: s4b_r(ctx)[i], occ,
            note=f"the R of {('T0 and T1', 'T2 and T3')[i]} (sim.cond_s4b)")
    for cell, printed in (("T2", "5"), ("T3", "10")):
        fig(f"{cell.lower()}.share", OC, EDGES, printed, lambda ctx, cell=cell: 100 * s4b_shares(ctx)[cell],
            note=f"the % of E1 edges with a meaningful shift in {cell} (sim.cond_s4b)")
    # sim.cond_s5: the null arm at R = 2,000 on 200 profile edges, replicate r on profile r mod 200
    for fid, field, anchor, occ in (("named.r_s5", NAMED, NAMED_CELLS, 1),
                                    ("veto_cells.r_s5", VETO_CELLS, VETO_R, None),
                                    ("limits.r_s5", LIMITS, LIMITS_COUNT, 1)):
        fig(fid, field, anchor, "2,000", lambda ctx: s5_design(ctx)[0], occ, note="the R of the S5 null arm")
    for fid, field, anchor, occ in (("named.profiles", NAMED, NAMED_CELLS, 0), ("ii.profiles", OC, II_INTRO, None)):
        fig(fid, field, anchor, "200", lambda ctx: s5_design(ctx)[1], occ, note="the profile edges of the S5 null arm")
    fig("named.round_robin", NAMED, NAMED_CELLS, "200", lambda ctx: int(ctx.numbers(S5, None, S5_ROUND_ROBIN)[0]), 1,
        note="replicate r on profile r mod the profiles (sim.cond_s5)")


def _direct(reg):
    """The J*-free figures of T0, T1, T2 and T3."""
    reg.figure("e03.t01.nominal", key=H.REGISTER, field=OC, anchor=T01, printed="0.996", kind="exact",
               recompute=lambda ctx: Inputs(ctx).t0())

    def t01_alt(ctx):
        inp = Inputs(ctx)
        return p_pass(inp.r_t01, float(ctx.numbers(H.REGISTER, OC, T01)[-1]), inp.limit_t01)
    reg.figure("e03.t01.alt", key=H.REGISTER, field=OC, anchor=T01, printed="0.021", kind="exact", recompute=t01_alt,
               entry=ENTRY, role="one_cell", case="T0 or T1 at 0.075")

    def t23_at(ctx, i):
        """P(pass) at the R of T2 and T3 (sim.cond_s4b; the passage's R = 100 is a figure of its own) at the FDR and SD
        the passage names ([0.05, 0.95, 0.069, 100, 0.025, 0.075])."""
        inp = Inputs(ctx)
        v = ctx.numbers(H.REGISTER, OC, T23)
        return p_boot(inp.r_t23, float(v[i]), float(v[2]), inp.limit_t23)
    reg.figure("e03.t23.at_threshold", key=H.REGISTER, field=OC, anchor=T23, printed="0.95", kind="bound", op=">=",
               recompute=lambda ctx: t23_at(ctx, 0), note="P(pass | FDR 0.05) at the largest SD of the condition")
    reg.figure("e03.t23.threshold", key=H.REGISTER, field=OC, anchor=T23, printed="0.069", kind="exact",
               recompute=lambda ctx: Inputs(ctx).threshold(),
               note="the largest per-replicate FDP SD with P(pass | FDR 0.05) >= 0.95 at R = 100")
    reg.figure("e03.t23.alt", key=H.REGISTER, field=OC, anchor=T23, printed="0.025", kind="exact",
               recompute=lambda ctx: t23_at(ctx, -1), entry=ENTRY, role="one_cell", case="T2 or T3 at FDR 0.075",
               note="Phi(-z_0.975) at every SD; computed at the SD of the condition")


def _ii(reg, pinned):
    """The (ii) figures: the profile-clustered Korn-Graubard rule (Monte Carlo)."""
    reg.figure("e03.ii.reps", key=H.REGISTER, field=OC, anchor=II_INTRO, printed="10", kind="exact",
               recompute=lambda ctx: Inputs(ctx).reps, note="replicates per profile: R / profiles of the S5 null arm")

    def se_max(ctx):
        return math.sqrt(0.25 / int(ctx.numbers(H.REGISTER, OC, II_INTRO)[3]))
    reg.figure("e03.ii.se_max", key=H.REGISTER, field=OC, anchor=II_INTRO, printed="0.001", kind="bound", op="<=",
               recompute=se_max, note="the largest binomial SE (p = 0.5) at the stated runs")
    # >= 0.988 / 0.988 / 0.986: every independent-contrast law at SD <= 0.05 (the planning constant of the bound's own
    # parenthesis and the two-point mix at SD 0, its planning SD 0.02 and 0.05) has its whole interval above the bound;
    # the result is the law with the lowest limit
    for J, p, occ in ((5, "0.988", 0), (8, "0.988", 1), (12, "0.986", None)):
        def bound(ctx, J=J):
            sds = (Decimal(0), ii_plan_sd(ctx, J), ctx.numbers(H.REGISTER, OC, BOUND)[-1])
            ke = ii_plan_ke(ctx, J)
            laws = [ii_const(ctx, ke, sd) for sd in sds] + [ii_mix(ctx, J, 0, sd, pinned) for sd in sds]
            return min(laws, key=lambda r: r.lower)
        reg.figure(f"e03.ii.bound.j{J}", key=H.REGISTER, field=OC, anchor=BOUND, printed=p, occurrence=occ,
                   kind="bound", op=">=", recompute=bound, pinned_inputs=pinned,
                   note="the law of the class with the smallest lower limit")
    for J in (5, 8, 12):
        reg.figure(f"e03.ii.planning.j{J}", key=H.REGISTER, field=OC, anchor=PLAN, printed="1.000",
                   kind="monte_carlo", recompute=lambda ctx, J=J: ii_const(ctx, ii_plan_ke(ctx, J), ii_plan_sd(ctx, J)),
                   note="at the planning K_e and SD of its passage")
    for J, p, occ in ((5, "6", 0), (8, "6", 1), (12, "5", None)):
        reg.figure(f"e03.ii.planning_ke.j{J}", key=H.REGISTER, field=OC, anchor=PLAN, printed=p, occurrence=occ,
                   kind="exact", pinned_inputs=pinned, recompute=lambda ctx, J=J: e1_design(ctx, pinned)[J].mean_ke,
                   note="the mean K_e at the unit")
    # 0.63-0.83 / 0.63-0.83 / 0.62-0.83 at an SD of 0.10: the two-point mix and the planning constant, independent
    for J, lo, hi, occ in ((5, "0.63", "0.83", (0, 0)), (8, "0.63", "0.83", (1, 1)), (12, "0.62", "0.83", (None, 2))):
        reg.figure(f"e03.ii.sd010.j{J}", key=H.REGISTER, field=OC, anchor=SD10, printed=(lo, hi), occurrence=occ,
                   kind="range", recompute=lambda ctx, J=J: ii_sd10(ctx, J, pinned), pinned_inputs=pinned)
    # perfectly correlated contrasts at a constant K_e: K_e = 6 (J* = 5 and 8) and 5 (J* = 12) on common draws
    for i, p in enumerate(("0.996", "0.958")):
        for J in (5, 8, 12):
            reg.figure(f"e03.ii.corr.sd{i}.j{J}", key=H.REGISTER, field=OC, anchor=CORR, printed=p, kind="monte_carlo",
                       recompute=lambda ctx, J=J, i=i: ii_corr(ctx, J, ctx.numbers(H.REGISTER, OC, CORR)[7 + i]),
                       note=f"constant K_e of J* = {J}")
    for J, p, occ in ((5, "6", None), (8, "6", None), (12, "5", 1)):
        reg.figure(f"e03.ii.corr_ke.j{J}", key=H.REGISTER, field=OC, anchor=CORR, printed=p, occurrence=occ,
                   kind="exact", pinned_inputs=pinned, recompute=lambda ctx, J=J: e1_design(ctx, pinned)[J].mean_ke,
                   note="the planning K_e: the mean K_e at the unit")
    # the two-point mix on {2, K_e at most}
    for J, p in ((5, "10"), (8, "10"), (12, "9")):
        reg.figure(f"e03.ii.mix_ke_max.j{J}", key=H.REGISTER, field=OC, anchor=MIX, printed=p, kind="exact",
                   pinned_inputs=pinned, recompute=lambda ctx, J=J: e1_design(ctx, pinned)[J].states)
    for occ in (0, 1):
        reg.figure(f"e03.ii.mix_ke_min.{occ}", key=H.REGISTER, field=OC, anchor=MIX, printed="2", occurrence=occ,
                   kind="exact", recompute=min_ke, note="the fewest eligible states of an E1 pair (shared.edge_sets)")
    for i, (p5, p12) in enumerate((("0.940", "0.938"), ("0.920", "0.917"), ("0.807", "0.801"))):
        for J, p in ((5, p5), (8, p5), (12, p12)):
            reg.figure(f"e03.ii.extreme.sd{i}.j{J}", key=H.REGISTER, field=OC, anchor=EXT, printed=p,
                       kind="monte_carlo", pinned_inputs=pinned,
                       recompute=lambda ctx, J=J, i=i: ii_extreme_sd(ctx, J, i, pinned))
    # J* = 16: K_e = 2 everywhere, one contrast per replicate
    reg.figure("e03.ii.j16.ke", key=H.REGISTER, field=OC, anchor=J16_KE, printed="2", kind="exact",
               pinned_inputs=pinned, recompute=lambda ctx: common_ke(ctx, 16, pinned),
               note="the states with an E1 edge-state at J* = 16 equal the fewest eligible states of an E1 pair")
    for i, p in enumerate(("0.995", "0.993", "0.958", "0.73")):
        reg.figure(f"e03.ii.j16.{i}", key=H.REGISTER, field=OC, anchor=J16, printed=p, kind="monte_carlo",
                   recompute=lambda ctx, i=i: ii_j16(ctx, i))
    # protection: (ii) at a non-coverage of 0.075 in the planning case
    for J, p, occ in ((5, "0.025", 0), (8, "0.025", 1), (12, "0.025", 2), (16, "0.021", None)):
        reg.figure(f"e03.ii.protection.j{J}", key=H.REGISTER, field=OC, anchor=PROTECTION, printed=p, occurrence=occ,
                   kind="monte_carlo", recompute=lambda ctx, J=J: ii_protection(ctx, J), entry=ENTRY, role="one_cell")


def _iii(reg):
    reg.figure("e03.iii.j5", key=H.REGISTER, field=OC, anchor=III, printed="0.991", kind="monte_carlo",
               recompute=lambda ctx: iii(ctx, 5), note="entry 1's J = 5 check at its Monte Carlo testable fractions")
    for J, occ in ((8, 0), (12, 1)):
        reg.figure(f"e03.iii.j{J}", key=H.REGISTER, field=OC, anchor=III, printed="1", occurrence=occ, kind="exact",
                   recompute=lambda ctx, J=J: iii(ctx, J))
    reg.figure("e03.iii.j16", key=H.REGISTER, field=OC, anchor=III, printed="0.997", kind="exact",
               recompute=lambda ctx: iii(ctx, 16),
               note="the J = 16 check at the stated testable fraction and the R and cells of entry 1's check cells")

    def fractions(ctx):
        j5 = testable_fractions(ctx, iii_check_j(ctx, 5))
        return min(j5, key=lambda r: r.estimate), max(j5, key=lambda r: r.estimate)
    reg.figure("e03.iii.j5.fractions", key=H.REGISTER, field=OC, anchor=III, printed=("0.77", "1.00"), kind="range",
               recompute=fractions, note="entry 1's generator-weight testable fractions at J = 5")
    reg.figure("e03.iii.j16.fraction", key=H.REGISTER, field=OC, anchor=III, printed="1.000", kind="monte_carlo",
               recompute=lambda ctx: min(testable_fractions(ctx, iii_check_j(ctx, 16)), key=lambda r: r.upper),
               note="entry 1's testable fraction at J = 16: the check cell with the smallest upper limit")


def _t23(reg):
    """T2 and T3 per J* (inference: the planning assumption of the entry), at the design effects of their sentence
    (<= 10 for the SDs and pass probabilities, 20 in its parenthesis)."""
    def sd_at(ctx, J, cell):
        inp = Inputs(ctx)
        return inp.sd(J, cell, inp.de_calls)

    def pass_at(ctx, J, cell, de20=False):
        inp = Inputs(ctx)
        return inp.t23(J, cell, inp.de_pass20 if de20 else inp.de_calls)
    for i, J in enumerate(J_STARS):
        for cell, printed in (("T2", ("632", "630", "565", "311")), ("T3", ("1,264", "1,260", "1,129", "622"))):
            reg.figure(f"e03.{cell.lower()}.edges.j{J}", key=H.REGISTER, field=OC, anchor=EDGES, printed=printed[i],
                       kind="exact", recompute=lambda ctx, J=J, cell=cell: Inputs(ctx).nonnull(J, cell),
                       note="the share of |E1(J*)|, compared at the unit")
        for cell, printed in (("T2", ("158", "157.5", "141.25", "77.75")), ("T3", ("316", "315", "282.25", "155.5"))):
            for kind, op in (("bound", ">="), ("exact", None)):
                reg.figure(f"e03.{cell.lower()}.calls.j{J}{'.bound' if op else ''}", key=H.REGISTER, field=OC,
                           anchor=CALLS, printed=printed[i], kind=kind, op=op,
                           recompute=lambda ctx, J=J, cell=cell: Inputs(ctx).calls(J, cell),
                           note="the expected calls at the least power the passage states")
        for cell, printed, occ in (("T2", ("0.055", "0.055", "0.058", "0.078"), (0, 1, None, None)),
                                   ("T3", ("0.039", "0.039", "0.041", "0.055"), (0, 1, None, 2))):
            for kind, op in (("bound", "<="), ("exact", None)):
                reg.figure(f"e03.{cell.lower()}.sd.j{J}{'.bound' if op else ''}", key=H.REGISTER, field=OC,
                           anchor=SDS, printed=printed[i], occurrence=occ[i], kind=kind, op=op,
                           recompute=lambda ctx, J=J, cell=cell: sd_at(ctx, J, cell),
                           note="the FDP SD at the expected calls and the largest design effect of the sentence, 10")
        p2, occ2 = ("0.995", "0.995", "0.991", "0.892")[i], (0, 1, None, None)[i]
        reg.figure(f"e03.t2.pass.j{J}", key=H.REGISTER, field=OC, anchor=PASS10, printed=p2, occurrence=occ2,
                   kind="exact", recompute=lambda ctx, J=J: pass_at(ctx, J, "T2"))
        if J == J_STARS[-1]:
            reg.figure(f"e03.t3.pass.j{J}", key=H.REGISTER, field=OC, anchor=PASS10, printed="0.995", occurrence=2,
                       kind="exact", recompute=lambda ctx, J=J: pass_at(ctx, J, "T3"))
        else:
            # 'about 1' in a list printed at 0.001: compared at the resolution of its list
            reg.figure(f"e03.t3.pass.j{J}", key=H.REGISTER, field=OC, anchor=PASS10, printed="1", occurrence=i,
                       kind="about", resolution="0.001", recompute=lambda ctx, J=J: pass_at(ctx, J, "T3"))
        for cell, printed, occ in (("T2", ("0.897", "0.896", "0.862", "0.619"), (None,) * 4),
                                   ("T3", ("0.995", "0.995", "0.991", "0.892"), (0, 1, None, None))):
            reg.figure(f"e03.{cell.lower()}.pass20.j{J}", key=H.REGISTER, field=OC, anchor=PASS20, printed=printed[i],
                       occurrence=occ[i], kind="exact",
                       recompute=lambda ctx, J=J, cell=cell: pass_at(ctx, J, cell, de20=True))


def _joint(reg, pinned):
    """The meaningful joint figures (Monte Carlo through their (ii) factor)."""
    for i, J in enumerate(J_STARS):
        low = J == J_STARS[-1]
        reg.figure(f"e03.joint.meaningful.j{J}", key=H.REGISTER, field=OC, anchor=JOINT,
                   printed=("0.978", "0.987", "0.982", "0.871")[i], kind="monte_carlo",
                   recompute=lambda ctx, J=J: joint_planning(ctx, J, "meaningful"),
                   entry=ENTRY, role="nominal", case="J* = 16, design effect 10" if low else None)
        reg.figure(f"e03.joint.planning_ke.j{J}", key=H.REGISTER, field=OC, anchor=JOINT,
                   printed=("6", "6", "5", "2")[i], occurrence=(0, 1, None, None)[i], kind="exact",
                   pinned_inputs=pinned, recompute=lambda ctx, J=J: e1_design(ctx, pinned)[J].mean_ke,
                   note="the mean K_e at the unit")
    for J, printed in _MEANINGFUL_EXTREME.items():
        for k, p in enumerate(printed):
            reg.figure(f"e03.joint.meaningful.extreme.sd{k}.j{J}", key=H.REGISTER, field=OC, anchor=JOINT_EXT,
                       printed=p, kind="monte_carlo", pinned_inputs=pinned and J != J_STARS[-1],
                       recompute=lambda ctx, J=J, k=k: joint_extreme(ctx, J, "meaningful", k, pinned))


_MEANINGFUL_EXTREME = {5: ("0.919", "0.789"), 8: ("0.928", "0.796"), 12: ("0.921", "0.787"), 16: ("0.873", "0.841")}


def _point_null(reg, pinned):
    """The point-null components and joint figures."""
    reg.figure("e03.pn.t0", key=H.REGISTER, field=OC, anchor=POINT_NULL, printed="0.996", kind="exact",
               recompute=lambda ctx: Inputs(ctx).t0_point_null(),
               note="at the FWER of the Direct passage and the point-null T0 limit of the criterion")
    reg.figure("e03.pn.t1", key=H.REGISTER, field=OC, anchor=POINT_NULL, printed="0.999", kind="exact",
               recompute=lambda ctx: Inputs(ctx).t1_point_null(),
               note="at the FDR of the passage and its stated largest FDP SD 0.22")

    def sd_max(ctx):
        q = Inputs(ctx).pn_fdr
        return math.sqrt(q * (1 - q))
    reg.figure("e03.pn.sd_max", key=H.REGISTER, field=OC, anchor=POINT_NULL, printed="0.218", kind="bound", op="<=",
               recompute=sd_max, note="the largest SD of an FDP in [0, 1] with the passage's mean, its FDR 0.05")
    reg.figure("e03.pn.sd_max.exact", key=H.REGISTER, field=OC, anchor=POINT_NULL, printed="0.218", kind="exact",
               recompute=sd_max)

    def prds(ctx):
        q = ctx.numbers(SCREEN, None, SCREEN_PN_Q)[-1]                   # the BH level of the point-null family
        return Fraction(q) * (1 - Fraction(ctx.numbers(S4B, None, S4B_T1)[0]) / 100)
    reg.figure("e03.pn.prds", key=H.REGISTER, field=OC, anchor=POINT_NULL, printed="0.04", kind="exact",
               recompute=prds, note="q m0/m: the BH level of the point-null family (cond.screen_multiplicity) x the T1 "
                                    "edges without a shift")
    for i, J in enumerate(J_STARS):
        low = J == J_STARS[-1]
        reg.figure(f"e03.joint.point_null.j{J}", key=H.REGISTER, field=OC, anchor=PN_JOINT,
                   printed=("0.981", "0.990", "0.986", "0.874")[i], kind="monte_carlo",
                   recompute=lambda ctx, J=J: joint_planning(ctx, J, "point_null"),
                   entry=ENTRY, role="nominal", case="J* = 16, design effect 10" if low else None)
    # the extreme (ii) case: at SD 0 at J* = 5, 8 and 12 (the passage names no SD there), at SD 0 / 0.05 at J* = 16
    for J, p, k in ((5, "0.922", 0), (8, "0.931", 0), (12, "0.924", 0), (16, "0.876", 0), (16, "0.844", 1)):
        reg.figure(f"e03.joint.point_null.extreme.sd{k}.j{J}", key=H.REGISTER, field=OC, anchor=PN_JOINT, printed=p,
                   kind="monte_carlo", recompute=lambda ctx, J=J, k=k: joint_extreme(ctx, J, "point_null", k, pinned),
                   pinned_inputs=pinned and J != J_STARS[-1])
    # at any count: the largest false-veto probability over the counts
    for J, p in zip(J_STARS, ("0.972", "0.982", "0.978", "0.867")):
        reg.figure(f"e03.joint.point_null.any_count.j{J}", key=H.REGISTER, field=OC, anchor=ANY_COUNT, printed=p,
                   kind="bound", op=">=", recompute=lambda ctx, J=J: joint_planning(ctx, J, "point_null", veto="any"))
    for J, p in ((5, "0.913"), (8, "0.923"), (12, "0.915"), (16, "0.836")):
        reg.figure(f"e03.joint.point_null.any_count.extreme.j{J}", key=H.REGISTER, field=OC, anchor=ANY_COUNT,
                   printed=p, kind="bound", op=">=", recompute=lambda ctx, J=J: any_count_extreme(ctx, J, pinned),
                   pinned_inputs=pinned and J != J_STARS[-1])


def _veto(reg):
    """The S5 HTZ veto (exact binomial at the effective count) and its effective counts, each statement at its own
    non-coverage of the HTZ region."""
    for i, n in enumerate((500, 1000, 2000)):
        def small(ctx, i=i):
            inp = Inputs(ctx)
            return p_veto(int(ctx.numbers(H.REGISTER, OC, VETO)[6 + i]), inp.veto_nc, inp.limit_veto)
        reg.figure(f"e03.veto.nominal.n{n}", key=H.REGISTER, field=OC, anchor=VETO, printed="1e-5", kind="bound",
                   op="<", recompute=small, note="P(veto | the non-coverage of the statement, 0.05)")
    for i, (n, p) in enumerate(((500, "0.52"), (1000, "0.78"), (2000, "0.98"))):
        def power(ctx, i=i):
            v = ctx.numbers(H.REGISTER, OC, VETO)                 # [0.05, 1e-5, 0.10, 0.52, 0.78, 0.98, 500, ...]
            return p_veto(int(v[6 + i]), float(v[2]), Inputs(ctx).limit_veto)
        reg.figure(f"e03.veto.power010.n{n}", key=H.REGISTER, field=OC, anchor=VETO, printed=p, kind="exact",
                   recompute=power)

    # the expected effective count: the testable replicates (2,000 f) at the design effect 1, and over the largest
    # design effect of a profile cluster, its replicates (cond.fdr_claim_rule: between 1 and 10)
    def low_count(ctx):
        inp = Inputs(ctx)
        return Fraction(inp.r_s5, inp.reps)
    reg.figure("e03.veto.count.low", key=H.REGISTER, field=OC, anchor=COUNT, printed="200", kind="exact",
               recompute=low_count, note="the expected effective count per unit f at the largest design effect")
    reg.figure("e03.veto.count.high", key=H.REGISTER, field=OC, anchor=COUNT, printed="2,000", kind="exact",
               recompute=lambda ctx: Inputs(ctx).r_s5, note="at the design effect 1")
    reg.figure("e03.veto.count.de_max", key=H.REGISTER, field=OC, anchor=COUNT, printed="10", kind="exact",
               recompute=lambda ctx: Inputs(ctx).reps, note="the largest design effect: the replicates of a profile")
    reg.figure("e03.veto.count.f_min", key=H.REGISTER, field=OC, anchor=COUNT, printed="0.25", kind="exact",
               recompute=lambda ctx: Fraction(int(ctx.numbers(H.REGISTER, OC, COUNT)[2])) / low_count(ctx),
               note="the smallest f with 200 f >= 50")

    def fv_max(ctx):
        inp = Inputs(ctx)
        return false_veto_max(inp.fv_nc, inp.limit_veto, inp.r_s5)
    reg.figure("e03.veto.false_max", key=H.REGISTER, field=OC, anchor=FALSE_VETO, printed="0.0073", kind="bound",
               op="<=", recompute=fv_max, note="over the effective counts 1-2,000")
    reg.figure("e03.veto.false_max.exact", key=H.REGISTER, field=OC, anchor=FALSE_VETO, printed="0.0073",
               kind="exact", recompute=fv_max)
    for fid, p, i in (("e03.veto.false.n50", "7.6e-4", 3), ("e03.veto.false.n200", "7.2e-5", 5)):
        def at(ctx, i=i):
            v = ctx.numbers(H.REGISTER, OC, FALSE_VETO)            # [0.05, 0.0073, 7.6e-4, 50, 7.2e-5, 200]
            return p_veto(int(v[i]), float(v[0]), Inputs(ctx).limit_veto)
        reg.figure(fid, key=H.REGISTER, field=OC, anchor=FALSE_VETO, printed=p, kind="exact", recompute=at)
    for k, (size_i, n_i, p) in enumerate(((0, 3, "0.058"), (0, 4, "0.20"), (5, 3, "0.33"), (5, 4, "0.90"))):
        def at(ctx, size_i=size_i, n_i=n_i):
            v = ctx.numbers(H.REGISTER, OC, VETO_POWER)            # [0.10, 0.058, 0.20, 50, 200, 0.15, 0.33, 0.90]
            return p_veto(int(v[n_i]), float(v[size_i]), Inputs(ctx).limit_veto)
        reg.figure(f"e03.veto.power.{k}", key=H.REGISTER, field=OC, anchor=VETO_POWER, printed=p, kind="exact",
                   recompute=at)

    def alt_max(ctx):
        inp = Inputs(ctx)
        n = np.arange(1, inp.r_s5 + 1)
        return float(np.max(p_veto(n, float(ctx.numbers(H.REGISTER, OC, VETO_075)[0]), inp.limit_veto)))
    reg.figure("e03.veto.alt_max", key=H.REGISTER, field=OC, anchor=VETO_075, printed="0.025", kind="bound", op="<=",
               recompute=alt_max, note="the largest P(veto | 0.075) over the effective counts 1-2,000")
    # the expected effective count of the limits field
    reg.figure("e03.limits.count.low", key=H.REGISTER, field=LIMITS, anchor=LIMITS_COUNT, printed="200", kind="exact",
               recompute=low_count)
    reg.figure("e03.limits.count.high", key=H.REGISTER, field=LIMITS, anchor=LIMITS_COUNT, printed="2,000",
               occurrence=0, kind="exact", recompute=lambda ctx: Inputs(ctx).r_s5)


def _low_resolution(reg):
    """The low-resolution case at J* = 16 and the design effect 10, its fix, and the design effect 20; the figures of
    the case and of its fix at the J* and the design effect that their passage states."""
    def lowres_sd(ctx):
        inp = Inputs(ctx)
        return inp.sd(inp.j_lowres, "T2", inp.de_lowres)
    reg.figure("e03.lowres.sd", key=H.REGISTER, field=OC, anchor=LOW_RES, printed="0.078", kind="exact",
               recompute=lowres_sd)
    reg.figure("e03.lowres.threshold", key=H.REGISTER, field=OC, anchor=LOW_RES, printed="0.069", kind="exact",
               recompute=lambda ctx: Inputs(ctx).threshold())

    def de_max(ctx):
        inp = Inputs(ctx)
        return inp.threshold() ** 2 * float(inp.calls(inp.j_lowres, "T2")) / (inp.fdr * (1 - inp.fdr))
    reg.figure("e03.lowres.de_sd", key=H.REGISTER, field=OC, anchor=LOW_RES, printed="7.87", kind="exact",
               recompute=de_max, note="the design effect at which the T2 FDP SD reaches the threshold")

    def lowres_joint(ctx, family):
        inp = Inputs(ctx)
        return joint_planning(ctx, inp.j_lowres, family, de=inp.de_lowres)
    for family, p in (("meaningful", "0.871"), ("point_null", "0.874")):
        reg.figure(f"e03.lowres.{family}", key=H.REGISTER, field=OC, anchor=LOW_RES, printed=p, kind="monte_carlo",
                   recompute=lambda ctx, family=family: lowres_joint(ctx, family),
                   entry=ENTRY, role="nominal", case="J* = 16, design effect 10")
    for family, p in (("meaningful", "9.06"), ("point_null", "9.16")):
        reg.figure(f"e03.lowres.de_joint.{family}", key=H.REGISTER, field=OC, anchor=LOW_RES, printed=p,
                   kind="monte_carlo", recompute=lambda ctx, family=family: de_threshold(ctx, family))
    # the design effect 20, every J*
    for i, J20 in enumerate(J_STARS):
        for family, printed in (("meaningful", ("0.877", "0.884", "0.846", "0.542")),
                                ("point_null", ("0.880", "0.887", "0.849", "0.544"))):
            reg.figure(f"e03.de20.{family}.j{J20}", key=H.REGISTER, field=OC, anchor=DE20, printed=printed[i],
                       kind="monte_carlo", entry=ENTRY, role="nominal", case="design effect 20",
                       recompute=lambda ctx, J20=J20, family=family: joint_planning(ctx, J20, family,
                                                                                    de=Inputs(ctx).de20))

    # the R that restores the threshold at the J* and the design effect of the fix (16 and 10), and its cost
    def fix_sd(ctx):
        inp = Inputs(ctx)
        return inp.sd(inp.j_fix, "T2", inp.de_fix)

    def r_fix(ctx):
        inp = Inputs(ctx)
        return r_needed(fix_sd(ctx), inp.fdr, inp.target, inp.limit_t23)
    reg.figure("e03.fix.r", key=H.REGISTER, field=OC, anchor=FIX, printed="128", kind="exact", recompute=r_fix)
    reg.figure("e03.fix.threshold", key=H.REGISTER, field=OC, anchor=FIX, printed="0.0785", kind="exact",
               recompute=lambda ctx: Inputs(ctx).threshold(r_fix(ctx)))
    reg.figure("e03.fix.sd", key=H.REGISTER, field=OC, anchor=FIX, printed="0.0782", kind="exact", recompute=fix_sd)
    reg.figure("e03.fix.extra", key=H.REGISTER, field=OC, anchor=FIX, printed="28", kind="exact",
               recompute=lambda ctx: r_fix(ctx) - Inputs(ctx).r_t23)
    # 'if J* = 16 / 5': the k-th cost at the k-th J* that the passage names
    for k, (Jc, p) in enumerate(((16, "0.024"), (5, "0.049"))):
        def cost(ctx, k=k):
            inp = Inputs(ctx)
            fit = Fraction(ctx.numbers(BUDGET, None, FIT_COST)[-1]) / 1000            # seconds per edge and replicate
            return (r_fix(ctx) - inp.r_t23) * inp.e1[inp.j_cost[k]] * fit / 3600
        reg.figure(f"e03.fix.cost.j{Jc}", key=H.REGISTER, field=OC, anchor=FIX, printed=p, kind="exact",
                   recompute=cost, note="CPU-h of the extra replicates at one stage-2 fit per edge and replicate")
    reg.figure("e03.f1w.threshold", key=H.REGISTER, field=OC, anchor=F1W, printed="0.069", kind="exact",
               recompute=lambda ctx: Inputs(ctx).threshold())


def _boundary(reg, pinned):
    """The figures that the boundary clause restates, each by the computation of its first statement at the parameters
    that the clause states for it, or at those of its first statement where the clause names it by its value and J*
    alone (no role: the first statement carries it)."""
    def fig(fid, anchor, printed, recompute, kind="monte_carlo", tables=False, **kw):
        reg.figure(f"e03.boundary.{fid}", key=H.REGISTER, field=OC, anchor=anchor, printed=printed, kind=kind,
                   recompute=recompute, pinned_inputs=pinned and tables, **kw)

    def sd010_lower(ctx):
        sd = ctx.numbers(H.REGISTER, OC, B_II)[17]                       # 'the lower end 0.62 at an SD of 0.10'
        return ii_sd10(ctx, 12, pinned, sd)[0]

    def de20_point_null(ctx):
        de = float(ctx.numbers(H.REGISTER, OC, B_POINT_NULL)[10])        # 'and, at a design effect of 20, 0.544'
        return joint_planning(ctx, 16, "point_null", de=de)
    for J in (5, 8):
        fig(f"ii.extreme.sd1.j{J}", B_II, "0.920", lambda ctx, J=J: ii_extreme_sd(ctx, J, 1, pinned), tables=True)
        fig(f"ii.extreme.sd2.j{J}", B_II, "0.807", lambda ctx, J=J: ii_extreme_sd(ctx, J, 2, pinned), tables=True)
    fig("ii.extreme.sd0.j8", B_II, "0.940", lambda ctx: ii_extreme_sd(ctx, 8, 0, pinned), tables=True)
    fig("ii.extreme.sd0.j12", B_II, "0.938", lambda ctx: ii_extreme_sd(ctx, 12, 0, pinned), tables=True)
    fig("ii.extreme.sd2.j12", B_II, "0.801", lambda ctx: ii_extreme_sd(ctx, 12, 2, pinned), tables=True)
    fig("ii.sd010.lower.j12", B_II, "0.62", sd010_lower, tables=True)
    fig("ii.j16.1", B_II, "0.993", lambda ctx: ii_j16(ctx, 1))
    fig("ii.protection.j16", B_II, "0.021", lambda ctx: ii_protection(ctx, 16))
    for J, k, p in ((5, 0, "0.919"), (5, 1, "0.789"), (8, 1, "0.796"), (12, 0, "0.921"), (12, 1, "0.787"),
                    (16, 0, "0.873"), (16, 1, "0.841")):
        fig(f"joint.meaningful.extreme.sd{k}.j{J}", B_MEANINGFUL, p,
            lambda ctx, J=J, k=k: joint_extreme(ctx, J, "meaningful", k, pinned), tables=J != J_STARS[-1])
    for J, k, p in ((5, 0, "0.922"), (12, 0, "0.924"), (16, 0, "0.876"), (16, 1, "0.844")):
        fig(f"joint.point_null.extreme.sd{k}.j{J}", B_POINT_NULL, p,
            lambda ctx, J=J, k=k: joint_extreme(ctx, J, "point_null", k, pinned), tables=J != J_STARS[-1])
    fig("de20.point_null.j16", B_POINT_NULL, "0.544", de20_point_null)
    for family, p in (("meaningful", "9.06"), ("point_null", "9.16")):
        fig(f"lowres.de_joint.{family}", B_DE, p, lambda ctx, family=family: de_threshold(ctx, family))
    fig("joint.point_null.any_count.extreme.j8", B_BOUNDS, "0.923", lambda ctx: any_count_extreme(ctx, 8, pinned),
        kind="bound", op=">=", tables=True)
    # the sentence on the J* = 5 joint figures names four of them by their value: the planning figures of the two
    # families at the joint rule's design effect and at the design effect 20 of their first statements (it states
    # none); the sentence after it, on the brackets of 0.919, 0.789 and 0.922, describes the planning runs: no figure
    for family, p, p20 in (("meaningful", "0.978", "0.877"), ("point_null", "0.981", "0.880")):
        fig(f"joint.{family}.j5", B_J5, p, lambda ctx, family=family: joint_planning(ctx, 5, family))
        fig(f"de20.{family}.j5", B_J5, p20,
            lambda ctx, family=family: joint_planning(ctx, 5, family, de=Inputs(ctx).de20))


def _fallback(reg, pinned):
    """T0, T1 and S5 at R = 1,000 (the package not chosen; 5 replicates per profile)."""
    printed = {5: (("0.78", 0), ("0.53", 0)), 8: (("0.79", None), ("0.53", 1)), 12: (("0.78", 1), ("0.53", 2)),
               16: (("0.61", None),)}
    for J, figs in printed.items():
        for k, (p, occ) in enumerate(figs):
            def rec(ctx, J=J, k=k):
                reps = Inputs(ctx).reps_fallback
                ii = ii_const(ctx, plan_ke(ctx)[J], plan_sd(ctx), reps=reps) if k == 0 else \
                    ii_extreme(ctx, J, Decimal(0), pinned, reps=reps)
                return joint(ctx, J, "meaningful", ii, fallback=True)
            reg.figure(f"e03.fallback.{'planning' if k == 0 else 'extreme'}.j{J}", key=H.REGISTER, field=OC,
                       anchor=FALLBACK, printed=p, occurrence=occ, kind="monte_carlo", recompute=rec,
                       pinned_inputs=pinned and k == 1)


def _quotes(reg):
    """The entry's figures that other keys quote: the replicates of a profile of the S5 null arm (sim.cond_s5) and the
    expected effective count of the veto with the null-arm replicates it counts (cond.fdr_claim_rule), from the null
    arm of sim.cond_s5; the rule key's restatements of the R of the named cells (sim.cond_s4b, sim.cond_s5) and of
    the 2,000 bootstrap resamples (shared.mc_interval), and the resamples of the entry's limits."""
    reg.figure("e03.quote.s5.reps", key=S5, anchor=S5_POOLED, printed="10", kind="exact", recompute=s5_reps,
               note="R of the null arm / its profiles")
    reg.figure("e03.quote.rule.count.low", key=RULE, anchor=RULE_COUNT, printed="200", kind="exact",
               recompute=lambda ctx: Fraction(s5_design(ctx)[0], s5_reps(ctx)),
               note="the null-arm replicates / the largest design effect, the replicates per profile")
    reg.figure("e03.quote.rule.count.high", key=RULE, anchor=RULE_COUNT, printed="2,000", occurrence=0, kind="exact",
               recompute=lambda ctx: s5_design(ctx)[0], note="the null-arm replicates")
    reg.figure("e03.quote.rule.r_s5", key=RULE, anchor=RULE_COUNT, printed="2,000", occurrence=1, kind="exact",
               recompute=lambda ctx: s5_design(ctx)[0], note="the R of the S5 null arm (sim.cond_s5)")
    for occ in (0, 1):
        reg.figure(f"e03.quote.rule.de_max.{occ}", key=RULE, anchor=RULE_COUNT, printed="10", occurrence=occ,
                   kind="exact", recompute=s5_reps,
                   note="the replicates per profile: the largest design effect of a profile cluster")
    # the rule key's restatements of the R of the entry's named cells (sim.cond_s4b, sim.cond_s5) and of the bootstrap
    # resamples (shared.mc_interval), and the resamples of the entry's limits
    t01, t23 = (lambda ctx: s4b_r(ctx)[0]), (lambda ctx: s4b_r(ctx)[1])
    for fid, anchor, printed, recompute, note in (
            ("rule.r_t01", RULE_R_T01, "2,000", t01, "the R of T0 and T1 (sim.cond_s4b)"),
            ("rule.r_t23", RULE_R_T23, "100", t23, "the R of T2 and T3 (sim.cond_s4b)"),
            ("rule.r_s5_cell", RULE_R_S5, "2,000", lambda ctx: s5_design(ctx)[0], "the R of the S5 null arm"),
            ("rule.pn.r_t0", RULE_R_PN_T0, "2,000", t01, "the R of T0 (sim.cond_s4b)"),
            ("rule.pn.r_t1", RULE_R_PN, "2,000", t01, "the R of T1 (sim.cond_s4b)"),
            ("rule.pn.r_t23", RULE_R_PN, "100", t23, "the R of T2 and T3 (sim.cond_s4b)"),
            ("rule.resamples", RULE_RESAMPLES, "2,000", mc_resamples, "the resamples of shared.mc_interval")):
        reg.figure(f"e03.quote.{fid}", key=RULE, anchor=anchor, printed=printed, kind="exact", recompute=recompute,
                   note=note)
    reg.figure("e03.limits.resamples", key=H.REGISTER, field=LIMITS, anchor=RULE_RESAMPLES, printed="2,000",
               kind="exact", recompute=mc_resamples, note="the resamples of shared.mc_interval")
