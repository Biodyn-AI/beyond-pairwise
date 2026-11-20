"""Register entry 1 of sim.switch_register (cond.j_min_rule -> app.cond_j_min), with sim.cond_j_min_size and the cell
counts of sim.cond_s0 that it quotes.

Exact figures (binomial arithmetic under shared.mc_interval, independent cells): the largest passing count at 3,000
testable replicates; the rung pass probabilities P(Bin(n, p) <= x_max(n))^30 at the stated testable fractions and
sizes, a cell whose decided fraction n / R is below the floor of the criterion failing (sim.switch_rules (ii)); the
one-cell figure; P(J_min = 5 | nominal) and P(J = 4 passes and J = 8 fails); the label probability of the J = 5
check (the probability that the check fails, as the planning arithmetic states it; the entry gives the J = 5 and
J = 16 checks the pass probabilities of the rungs, their cells being the same 30 cells at the same R); the F1-write
boundary 2,061 of 3,000 (the smallest count from which P(30 check cells pass | 0.05) >= 0.90 at every count up to
3,000) and its fraction; the cell counts of the named cells and of sim.cond_s0; the range of the CR2 Satterthwaite df
of the J = 4 contrast with equal weights over every donor-state design (all 15^4 choices of 4 of the 6 pool donors per
state).

Each figure reads a parameter from the passage that states it for that figure, also where another passage states the
same value:

* the Direct figures (the rungs, the one-cell figure, P(J_min = 5) and P(J = 4 passes and J = 8 fails)): the cells per
  rung and the R of 'Direct (30 independent cells per rung, R = 3,000)', which restates those of the named cells and
  whose cell count the rung statement restates ('size 0.05 in all 30') (a difference between these passages raises
  ValueError, so that a change of any of them is seen); the testable fraction that their passage names, else that of
  the rung statement ('at testable fraction 1'), and for the J = 4 rung, the first rung of the criterion's G1 order,
  that of the criterion ('read without the df < 4 filter, decided fraction 1'), whose J, df floor and fraction must be
  those of the testability passage's exception ('df < 4 is not testable, except in the J = 4 rule cells, ...; their
  decided fraction is then 1'; ValueError otherwise); P(J_min = 5) at the J_min that its passage names, which must be
  the value of the first rung of the G1 order ('J_min = 5 if every J = 4 rule cell passes'; ValueError otherwise), and
  P(J = 4 passes and J = 8 fails) at the rungs that its passage names, each at its own fraction (ValueError at a J
  without rule cells); the size of the one cell that its passage names, which must be the '1.5 x nominal' that the
  passage also states (ValueError otherwise);
* the J = 5 and J = 16 checks (the label probabilities and the J = 5 check): the cells and the R of the check cells
  ('the same 30 cells at J = 5 and at J = 16, scale O, R = 3,000'; ValueError at a J without check cells) and the J
  that their passage names, for a label the J of the check that sets it by the criterion ("'size not verified at
  J = 5' if J_min = 5 and a J = 5 check cell fails"; ValueError for a label that the criterion does not set);
* the largest passing count: the count of its own passage; the F1-write boundary: the cells, size, target and count
  of its passage, its fraction over that count, and 'P >= 0.90 needs a fraction of at least 0.69' at its own target;
* the testable fractions: the J of their passage, in a design model that must be the one the texts state (ValueError
  otherwise): its df floor that of the testability passage ('df < 4 is not testable, except in the J = 4 rule
  cells'), the log-mean of its unit cell count that of sim.cond_generator ('LogNormal(0, 0.5)'), its states and
  contrast those of sim.cond_generator ('K = 4 states') and of the entry's decision ('simulated state 1 against the
  mean of states 2-4'), its variances those of shared.fisher_z_variance ('it is 1.06 / (n - 3)') and
  cond.unit_variance (the jackknife 'with G = 20 groups' and its 'floor 1/(n - 3)'), its effect split that of
  sim.cond_generator ('b_j ~ N(0, tau_lat^2/2) shared by the donor's states and u_jk ~ N(0, tau_lat^2/2)'), and its
  cells those of the named cells (their taus, their nbars and their number per nbar and tau, the check cells being
  'the same 30 cells') at the J of the check cells and at those of the rule cells but the J of that exception;
* the low end of the J = 5 range as the clause after that range restates it ('the low end 0.77 being the value at
  300,000 replicates per cell'): the smallest fraction of the range that the clause follows, at that range's J; the
  replicates per cell that the clause states must be the draws per (J, nbar, tau) of this computation (ValueError
  otherwise, so that a change of the clause is seen);
* the J = 4 df range: the J of its passage ('because no J = 4 contrast reaches df 4'), at the K of sim.cond_generator
  and the contrast of sim.cond_j_min_size ('of simulated state 1 against the unweighted mean of states 2-4';
  ValueError unless they are the design model's) and the pool share of sim.cond_generator;
* every cell: the pass limit and the decided-fraction floor of the criterion ('A cell passes if its upper limit is <=
  0.075 and its decided fraction >= 0.5'), the Clopper-Pearson level of the limits passage ('Clopper-Pearson 95% upper
  limit per cell (shared.mc_interval)'; ValueError unless it is the level at which ``sagmb.sim.intervals`` computes
  the limits) and the nominal size 0.05 of the rung statement ('size 0.05 in all 30', the nominal of '1.5 x
  nominal'), except where a figure's own passage states the size: the testable count 2,061, its fraction and the
  fraction bound 0.69 at the size 0.05 of the passage of 2,061, the rung figure 0.813 with every cell at the 0.055 of
  its passage, and one cell of the one-cell figure at the 0.075 of its passage;
* the cell counts of sim.cond_s0: the check cells at the count per J of its (b).

Monte Carlo figures (the design arithmetic of the entry's testable fractions, 300,000 draws per (J, nbar, tau),
fixed seeds): the share of replicates whose CR2 df of the contrast of state 1 against the mean of states 2-4 is >= 4,
in the design model of the figures: K = 4 states, each in exactly J donors drawn from a pool of ceil(J/0.7), one unit
per donor-state with n = min(500, max(50, round(nbar LogNormal(0, 0.5)))) cells (the pool share, the log-SD and the
clip of sim.cond_generator, shared.block_min_cells and shared.block_cap read from the texts), v = 1.06/(n - 3),
v-hat = max(1/(n - 3), v chi2_19/19), unit values with a donor and a donor-state effect of variance tau^2/2 each,
tau2-hat the stage-2 moment estimator and working weights 1/(v-hat + tau2-hat) (K, the contrast, the variances and
the effect split checked against the texts, above).  With one unit per donor and state the hat matrix is diagonal,
so the CR2 adjustment and the Satterthwaite df have the closed form of :func:`cr2_df`, checked against the direct
matrix computation (:func:`cr2_df_direct`) on designs of the same stream before any draw is counted.  P(J = 5 check
passes | nominal) and its label rate are products over the 30 check cells, each at the fraction of its nbar and tau
(the model has no detection pair and no rho0, and its check cells must number those of the check cells' passage) and
failing below the decided-fraction floor; their interval is the range of the product over the cells' 95% intervals.

Not recomputed: the 0.777 of the planning run ('the planning run of 2,000 replicates per cell gave 0.777', in the
clause on the low end).  It describes one run of the planning arithmetic, whose draws the keys do not state, and not a
quantity that the keys determine; neither its 2,000 replicates per cell nor the '(2,000 replicates per cell)' at the
head of the passage is read.  The figures of the passage are recomputed at 300,000 draws per cell, the count that the
clause states for the low end and the least that the comparison rule takes for a Monte Carlo figure.
"""
from __future__ import annotations

import functools
import itertools
import math
from fractions import Fraction

import numpy as np
from scipy import stats

from sagmb.sim import intervals as I
from sim_arithmetic import harness as H

ENTRY = 1
OC = H.entry_field(ENTRY)
NAMED = H.entry_field(ENTRY, "named_cells")
CHECK_CELLS = H.entry_field(ENTRY, "check_cells")
CRITERION = H.entry_field(ENTRY, "criterion")
LIMITS = H.entry_field(ENTRY, "limits")
TESTABILITY = H.entry_field(ENTRY, "testability")
DECISION = H.entry_field(ENTRY, "decision")
J_MIN_SIZE = "sim.cond_j_min_size"
S0 = "sim.cond_s0"
GENERATOR = "sim.cond_generator"
FISHER_Z = "shared.fisher_z_variance"
UNIT_VARIANCE = "cond.unit_variance"

# anchors of the numbers read from the texts
CELLS = ("the 30 rule cells of sim.cond_s0 for each of J = 4, 8 and 12 (tau in {0, 0.05, 0.10} x rho0 in {0, 0.3}, at "
         "the median detection pair with nbar in {50, 200, 800} and at the low pair with nbar in {50, 200}), scale O, "
         "R = 3,000")
CHECK_R = "the same 30 cells at J = 5 and at J = 16, scale O, R = 3,000"
PASS_LIMIT = "A cell passes if its upper limit is <= 0.075 and its decided fraction >= 0.5"
G1_FIRST = "J_min = 5 if every J = 4 rule cell passes"
DECIDED = "(read without the df < 4 filter, decided fraction 1)"
LABEL_RULES = ("'size not verified at J = 5' if J_min = 5 and a J = 5 check cell fails",
               "'size not verified at J = 16' if J_min = 16 and a J = 16 check cell fails")
CP_LEVEL = "Clopper-Pearson 95% upper limit per cell (shared.mc_interval)"
DF_FLOOR = "df < 4 is not testable, except in the J = 4 rule cells"
EXEMPT_FRACTION = "their decided fraction is then 1"
CONTRAST_SET = "simulated state 1 against the mean of states 2-4"                       # the entry's decision
MAX_PASS = "at 3,000 testable replicates a cell passes with at most 196 rejections"
DIRECT = "(30 independent cells per rung, R = 3,000)"
RUNG = "P(rung passes | size 0.05 in all 30) = 0.997 at testable fraction 1"
J_MIN5 = "P(J_min = 5 | nominal everywhere) = 0.997"
J4_J8 = "P(J = 4 passes and J = 8 fails) = 0.003"
LABEL5 = "P('size not verified at J = 5' | nominal) = 0.003 at testable fraction 1"
LABEL5_FRACTIONS = "(0.027 at 0.8, 0.19 at 0.6)"
TESTABLE_J8 = "1.000 at J >= 8"
TESTABLE_J5 = "0.77-1.00 at J = 5"
LOW_END = "the low end 0.77 being the value at 300,000 replicates per cell"
CHECK5 = "so P(J = 5 check passes | nominal) = 0.991"
CHECK5_LABEL = "P('size not verified at J = 5' | nominal) = 0.009"
AT_LEAST = "P >= 0.90 needs a fraction of at least 0.69"
BOUNDARY = ("P(30 check cells pass | size 0.05) >= 0.90 at every testable count from 2,061 of 3,000, fraction 0.687")
POOL = "drawn without replacement from a pool of D = ceil(J/0.7) donors"
CELL_LAW = "round(nbar x LogNormal(0, 0.5))"
STATES = "K = 4 states"
EFFECTS = "b_j ~ N(0, tau_lat^2/2) shared by the donor's states and u_jk ~ N(0, tau_lat^2/2)"
J4_CONTRAST = "of simulated state 1 against the unweighted mean of states 2-4"           # sim.cond_j_min_size
FISHER = "it is 1.06 / (n - 3)"
JACKKNIFE = "grouped delete-a-group jackknife with G = 20 groups"
V_FLOOR = "floor 1/(n - 3)"
S0_RULE = ("(a) the rule cells of cond.j_min_rule: J in {4, 8, 12} x tau in {0, 0.05, 0.10} x rho0, at the median pair "
           "with nbar in {50, 200, 800} and at the low pair with nbar in {50, 200} (30 cells per J), R = 3,000")
S0_FACTORS = "factors J, nbar in {50, 200, 800}, tau in {0, 0.05, 0.10, 0.20}, rho0 in {0, 0.3}"
S0_DESCRIPTIVE = ("(c) descriptive cells: J in {6, 24} x nbar x tau <= 0.10 x rho0 at the median pair (R = 1,000 for "
                  "J = 6 and R = 500 for J = 24), and tau = 0.20 for J in {4, 5, 6, 8, 12, 16, 24} x nbar x rho0 at "
                  "the median pair (R = 500); 228 cells")
S0_CHECK = "(b) check cells: the same 30 cells per J for J = 5 and for J = 16, R = 3,000"

# the design model of the testable fractions (constants of the design arithmetic the figures state); its df floor, the
# log-mean of its unit cell count, its states and contrast, its variances, its effect split and its cells (CR2_JS,
# NBARS, TAUS, CHECK_MULT) must be those that the texts state (model_design)
DF_MIN = 4                       # a contrast is testable when its df >= 4 (the entry's testability passage)
CELL_LOG_MEAN = 0.0              # n = round(nbar LogNormal(0, 0.5)) (sim.cond_generator)
NOISE_FACTOR, NOISE_DF = 1.06, 19   # v = 1.06/(n - 3) (shared.fisher_z_variance); chi2_19: G = 20 (cond.unit_variance)
VAR_FLOOR, VAR_OFFSET = 1, 3     # v-hat >= 1/(n - 3) (cond.unit_variance), the n - 3 of v and of the floor
EFFECT_SPLIT = 2                 # tau^2/2 to the donor and tau^2/2 to the donor-state effect (sim.cond_generator)
CONTRAST = np.array([1.0, -1 / 3, -1 / 3, -1 / 3])   # state 1 against the mean of states 2-4 (the entry's decision)
K = 4                            # K = 4 states (sim.cond_generator)
CR2_JS = (5, 8, 12, 16)
NBARS = (50, 200, 800)
TAUS = (0.0, 0.05, 0.10)
CHECK_MULT = {50: 4, 200: 4, 800: 2}     # check cells per (nbar, tau): rho0 x (median, low) pair, median only at 800
VALIDATION_DESIGNS = 40          # designs per J on which the closed form is checked against the matrix computation


# ----------------------------------------------------------------------------- binomial arithmetic
def x_max(n: int, limit: float) -> int:
    return I.max_passing_count(int(n), limit)


def p_pass(n, p: float, limit: float, n_floor: int = 0):
    """P(Clopper-Pearson upper limit <= limit | Bin(n, p)), 0 when no count passes and at a count below ``n_floor``
    (the decided count below which a cell fails); arrays of n allowed."""
    n = np.asarray(n)
    xm = I.max_passing_count(n, limit)
    out = np.where((xm >= 0) & (n >= n_floor), stats.binom.cdf(xm, n, p), 0.0)
    return float(out) if out.ndim == 0 else out


def count_boundary(cells: int, n_hi: int, p: float, limit: float, target: float, n_floor: int = 0) -> int:
    """The smallest count n0 with P(all ``cells`` cells pass | p) >= target at every count n0, ..., n_hi (a cell at a
    count below ``n_floor`` fails)."""
    n = np.arange(1, n_hi + 1)
    ok = p_pass(n, p, limit, n_floor) ** cells >= target
    bad = np.nonzero(~ok)[0]
    return int(n[bad[-1]] + 1) if bad.size else 1


def half_up_int(x) -> int:
    return math.floor(Fraction(x) + Fraction(1, 2))


# ----------------------------------------------------------------------------- CR2 Satterthwaite df
def cr2_df(E: np.ndarray, w: np.ndarray) -> np.ndarray:
    """CR2 Satterthwaite df of the contrast of state 1 against the mean of states 2-4 in the WLS fit of the state
    means, for designs with one unit per donor and state: ``E`` (..., donors, 4) marks the units, ``w`` their working
    weights.  With S_k the weight of state k, h = w / S_k the leverage and a = c_k w / (S_k sqrt(1 - h)), the matrix of
    the adjusted cluster contributions is G = diag(sum_k a^2 / w) - sum_k a_k a_k' / S_k and df = tr(G)^2 / |G|^2."""
    S = w.sum(axis=-2, keepdims=True)
    h = np.where(E, w / S, 0.0)
    a = np.where(E, CONTRAST * w / (S * np.sqrt(1.0 - h)), 0.0)
    diag = np.where(E, a * a / np.where(E, w, 1.0), 0.0).sum(-1)
    G = -np.einsum("...gk,...hk->...gh", a / S, a)
    idx = np.arange(E.shape[-2])
    G[..., idx, idx] += diag
    tr = np.trace(G, axis1=-2, axis2=-1)
    return tr * tr / np.sum(G * G, axis=(-2, -1))


def cr2_df_direct(X: np.ndarray, w: np.ndarray, cl: np.ndarray) -> float:
    """The same df by the matrix formulas (Bell-McCaffrey adjustment per donor cluster, working covariance 1/w)."""
    M = np.linalg.inv((X * w[:, None]).T @ X)
    IH = np.eye(len(w)) - X @ M @ (X * w[:, None]).T
    rows = []
    for g in np.unique(cl):
        idx = np.nonzero(cl == g)[0]
        Xj, Wj = X[idx], w[idx]
        Dj = np.diag(1.0 / np.sqrt(Wj))
        Bj = Dj @ (np.diag(1.0 / Wj) - Xj @ M @ Xj.T) @ Dj.T
        ev, evec = np.linalg.eigh((Bj + Bj.T) / 2)
        Bmh = evec @ np.diag([1 / math.sqrt(e) if e > 1e-12 else 0.0 for e in ev]) @ evec.T
        rows.append((CONTRAST @ M @ (Xj * Wj[:, None]).T @ (Dj.T @ Bmh @ Dj)) @ IH[idx])
    P = np.array(rows)
    G = (P / w[None, :]) @ P.T
    return float(np.trace(G) ** 2 / np.sum(G ** 2))


def draw_designs(J: int, nbar: int, tau: float, pool_share: float, rng: np.random.Generator, B: int,
                 cell_sd: float, n_min: int, n_cap: int):
    """B replicates of the design: unit indicators E (B, donors, 4) and working weights w (0 where no unit)."""
    D = math.ceil(J / pool_share)
    keys = rng.random((B, K, D))
    E = np.transpose(np.argsort(np.argsort(keys, axis=-1), axis=-1) < J, (0, 2, 1))
    n = np.clip(np.round(nbar * rng.lognormal(CELL_LOG_MEAN, cell_sd, (B, D, K))), n_min, n_cap)
    v = NOISE_FACTOR / (n - VAR_OFFSET)
    vhat = np.maximum(VAR_FLOOR / (n - VAR_OFFSET), v * rng.chisquare(NOISE_DF, (B, D, K)) / NOISE_DF)
    b = rng.normal(0.0, tau / math.sqrt(EFFECT_SPLIT), (B, D, 1))
    u = rng.normal(0.0, tau / math.sqrt(EFFECT_SPLIT), (B, D, K))
    zeta = b + u + rng.normal(0.0, np.sqrt(v))
    w0 = np.where(E, 1 / vhat, 0.0)                       # stage-2 moment estimator of tau^2 (cond.stage2)
    S0w = w0.sum(axis=1, keepdims=True)
    mu = (w0 * zeta).sum(axis=1, keepdims=True) / S0w
    Q = (w0 * (zeta - mu) ** 2).sum(axis=(1, 2))
    denom = w0.sum(axis=(1, 2)) - ((w0 ** 2).sum(axis=1) / S0w[:, 0, :]).sum(-1)
    t2 = np.maximum(0.0, (Q - (K * J - K)) / denom)
    return E, np.where(E, 1 / (vhat + t2[:, None, None]), 0.0)


def _validate(E: np.ndarray, w: np.ndarray) -> None:
    """The closed form against the matrix computation on the first designs of a batch; a difference raises
    AssertionError, which the harness reports as a recomputation that raised (verdict 'error')."""
    for i in range(min(VALIDATION_DESIGNS, E.shape[0])):
        units = np.argwhere(E[i])
        X = np.zeros((len(units), K))
        X[np.arange(len(units)), units[:, 1]] = 1
        ww = w[i][E[i]]
        ref = cr2_df_direct(X, ww, units[:, 0])
        got = float(cr2_df(E[i], w[i]))
        assert abs(got - ref) <= 1e-9 * ref, f"closed-form CR2 df {got} differs from the matrix value {ref}"


def testable_counts(rng: np.random.Generator, draws: int = H.MIN_DRAWS, *, pool_share: float, cell_sd: float,
                    n_min: int, n_cap: int) -> dict:
    """{(J, nbar, tau): replicates with df >= 4 of ``draws``} for every cell of the design arithmetic."""
    out = {}
    for J in CR2_JS:
        D = math.ceil(J / pool_share)
        batch = max(5000, 2_000_000 // (D * D))
        for nbar in NBARS:
            for tau in TAUS:
                done = events = 0
                while done < draws:
                    B = min(batch, draws - done)
                    E, w = draw_designs(J, nbar, tau, pool_share, rng, B, cell_sd, n_min, n_cap)
                    if done == 0:
                        _validate(E, w)
                    events += int(np.sum(cr2_df(E, w) >= DF_MIN))
                    done += B
                out[(J, nbar, tau)] = events
    return out


def j4_equal_weight_df_range(J: int, pool_share: float) -> tuple[float, float]:
    """Smallest and largest CR2 df with equal weights over every design (each state on J of the ceil(J/0.7) pool
    donors)."""
    D = math.ceil(J / pool_share)
    subsets = list(itertools.combinations(range(D), J))
    E = np.zeros((len(subsets) ** K, D, K), dtype=bool)
    for i, combo in enumerate(itertools.product(range(len(subsets)), repeat=K)):
        for k, s in enumerate(combo):
            E[i, list(subsets[s]), k] = True
    d = cr2_df(E, E.astype(float))
    return float(d.min()), float(d.max())


# ----------------------------------------------------------------------------- inputs read from the texts
def named_design(ctx) -> tuple[int, int]:
    """The cells per J and the R of the named (rule) cells ('the 30 rule cells ... for each of J = 4, 8 and 12 (...),
    scale O, R = 3,000')."""
    v = ctx.numbers(H.REGISTER, NAMED, CELLS)        # [30, 4, 8, 12, tau x 3, rho0 x 2, nbar x 3, nbar x 2, 3,000]
    return int(v[0]), int(v[-1])


def direct_design(ctx) -> tuple[int, int]:
    """The cells per rung and the R of the Direct figures, from the passage that states them for those figures
    ('Direct (30 independent cells per rung, R = 3,000)'); ValueError unless they are those of the named cells, which
    the rungs are, and its cells those of the rung statement ('size 0.05 in all 30'), so that a change of any of these
    passages is seen."""
    c = ctx.numbers(H.REGISTER, OC, DIRECT)                               # [30, 3,000]
    direct, named = (int(c[0]), int(c[1])), named_design(ctx)
    in_all = int(ctx.numbers(H.REGISTER, OC, RUNG)[1])                    # [0.05, 30, 0.997, 1]: 'in all 30'
    if direct != named or in_all != direct[0]:
        raise ValueError(f"the Direct passage states {direct[0]} cells per rung at R = {direct[1]:,}, the rung "
                         f"statement {in_all} ('in all'), the named cells {named[0]} per J at R = {named[1]:,}")
    return direct


def check_design(ctx, J: int) -> tuple[int, int]:
    """The cells and the R of the check cells at J, from the passage that states them for the J = 5 and J = 16 checks
    (not the rule cells' R and the rung's cell count); ValueError at a J at which it states no check cells."""
    c = ctx.numbers(H.REGISTER, CHECK_CELLS, CHECK_R)                     # [30, 5, 16, 3,000]
    if J not in (int(c[1]), int(c[2])):
        raise ValueError(f"entry 1 states no check cells at J = {J}")
    return int(c[0]), int(c[3])


def limit(ctx) -> float:
    """The pass limit of the criterion ('its upper limit is <= 0.075'), on the Clopper-Pearson upper limit at the level
    of the limits passage ('Clopper-Pearson 95% upper limit per cell (shared.mc_interval)'); ValueError unless that
    level is the one at which ``sagmb.sim.intervals`` computes the limits, so that a change of it is seen."""
    level = ctx.numbers(H.REGISTER, LIMITS, CP_LEVEL)[0] / 100            # [95]
    if Fraction(level) != Fraction(str(I.LEVEL)):
        raise ValueError(f"the limits passage states a Clopper-Pearson level of {level}, sagmb.sim.intervals computes "
                         f"the limits at {I.LEVEL}")
    return float(ctx.numbers(H.REGISTER, CRITERION, PASS_LIMIT)[0])


def decided_floor(ctx, R: int) -> int:
    """The smallest decided count of a cell of R replicates that meets the decided-fraction floor of the criterion
    ('and its decided fraction >= 0.5'); a cell with fewer fails (sim.switch_rules (ii))."""
    return math.ceil(Fraction(R) * Fraction(ctx.numbers(H.REGISTER, CRITERION, PASS_LIMIT)[1]))


def nominal(ctx) -> float:
    return float(ctx.numbers(H.REGISTER, OC, RUNG)[0])


def rung_fraction(ctx):
    """The testable fraction of the rung statement ('at testable fraction 1'), at which the Direct figures that name
    none are stated."""
    return ctx.numbers(H.REGISTER, OC, RUNG)[-1]


def first_rung(ctx) -> tuple:
    """The J of the first rung of the criterion's G1 order ('J_min = 5 if every J = 4 rule cell passes') and the
    decided fraction at which the criterion reads its cells without the df filter ('(read without the df < 4 filter,
    decided fraction 1)'); ValueError unless the testability passage names the same exception, the cells of that J
    read without the filter of the same df floor at the same decided fraction ('df < 4 is not testable, except in the
    J = 4 rule cells, ...; their decided fraction is then 1'), so that a change of either passage is seen."""
    j = int(ctx.numbers(H.REGISTER, CRITERION, G1_FIRST)[1])                  # [5, 4]: the J_min, the rung's J
    df, fraction = ctx.numbers(H.REGISTER, CRITERION, DECIDED)                # [4, 1]
    floor, exempt = ctx.numbers(H.REGISTER, TESTABILITY, DF_FLOOR)            # [4, 4]: the floor, the J without it
    stated = ctx.numbers(H.REGISTER, TESTABILITY, EXEMPT_FRACTION)[0]         # [1]
    if (j, df, fraction) != (int(exempt), floor, stated):
        raise ValueError(f"the criterion reads the J = {j} rule cells without the df < {df} filter at decided "
                         f"fraction {fraction}, the testability passage the J = {int(exempt)} rule cells without the "
                         f"df < {floor} filter at {stated}")
    return j, fraction


def rung_pass(ctx, J: int) -> float:
    """P(the rung of J passes | nominal in all its cells): the first rung of the G1 order at its decided fraction
    (:func:`first_rung`), every other rung of the named cells ('for each of J = 4, 8 and 12') at the testable fraction
    of the rung statement; ValueError at a J without rule cells."""
    if J not in {int(j) for j in ctx.numbers(H.REGISTER, NAMED, CELLS)[1:4]}:
        raise ValueError(f"entry 1 states no rule cells at J = {J}")
    first, fraction = first_rung(ctx)
    return rung(ctx, fraction if J == first else rung_fraction(ctx))


def label_check(ctx, J: int) -> int:
    """The J of the check whose failing cell sets the label 'size not verified at J = <J>' by the criterion
    ("'size not verified at J = 5' if J_min = 5 and a J = 5 check cell fails"); ValueError when it sets no such
    label."""
    for anchor in LABEL_RULES:
        v = ctx.numbers(H.REGISTER, CRITERION, anchor)                        # [5, 5, 5], [16, 16, 16]
        if int(v[0]) == J:
            return int(v[2])
    raise ValueError(f"the criterion sets no label 'size not verified at J = {J}'")


def oc_j(ctx, anchor: str, i: int = 0) -> int:
    """The J that a passage of the operating characteristic names (its number ``i``)."""
    return int(ctx.numbers(H.REGISTER, OC, anchor)[i])


def pool_share(ctx) -> float:
    return float(ctx.numbers(GENERATOR, None, POOL)[0])


def contrast_model(ctx, key: str, field: str | None, anchor: str) -> None:
    """ValueError unless K and CONTRAST are the states of sim.cond_generator ('K = 4 states') and the contrast that the
    passage states (state 1 against the unweighted mean of states 2 to 4), so that a change of either is seen."""
    k = int(ctx.numbers(GENERATOR, None, STATES)[0])                          # [4]
    s1, lo, hi = (int(x) for x in ctx.numbers(key, field, anchor))            # [1, 2, 4]
    want = np.array([1.0 if i == s1 else -1 / (hi - lo + 1) if lo <= i <= hi else 0.0 for i in range(1, k + 1)])
    if k != K or want.shape != CONTRAST.shape or not np.array_equal(want, CONTRAST):
        raise ValueError(f"the texts state K = {k} states and the contrast of state {s1} against the mean of states "
                         f"{lo}-{hi}, the design model has K = {K} and {CONTRAST.round(4).tolist()}")


def noise_model(ctx) -> None:
    """ValueError unless the variances and the effect split of the design model are those that the texts state, so
    that a change of these passages is seen: v = NOISE_FACTOR / (n - VAR_OFFSET) the analytic variance of
    shared.fisher_z_variance ('it is 1.06 / (n - 3)'), v-hat the grouped jackknife of cond.unit_variance, a scaled
    chi-square with NOISE_DF = G - 1 df ('with G = 20 groups'), above its floor VAR_FLOOR / (n - VAR_OFFSET) ('floor
    1/(n - 3)'), and a donor and a donor-state effect of variance tau^2 / EFFECT_SPLIT each, the split of tau_lat^2 of
    sim.cond_generator ('b_j ~ N(0, tau_lat^2/2) shared by the donor's states and u_jk ~ N(0, tau_lat^2/2)')."""
    factor, offset = ctx.numbers(FISHER_Z, None, FISHER)                      # [1.06, 3]
    groups = ctx.numbers(UNIT_VARIANCE, None, JACKKNIFE)[0]                   # [20]
    floor, floor_offset = ctx.numbers(UNIT_VARIANCE, None, V_FLOOR)           # [1, 3]
    effects = ctx.numbers(GENERATOR, None, EFFECTS)          # [0, 2, 2, 0, 2, 2]: N(0, tau_lat^2/2) twice
    stated = (factor, offset, groups - 1, floor, floor_offset, *effects)
    model = (NOISE_FACTOR, VAR_OFFSET, NOISE_DF, VAR_FLOOR, VAR_OFFSET, 0, 2, EFFECT_SPLIT, 0, 2, EFFECT_SPLIT)
    if len(stated) != len(model) or any(Fraction(str(a)) != Fraction(str(b)) for a, b in zip(stated, model)):
        raise ValueError(f"the texts state v = {factor}/(n - {offset}), a jackknife with G = {groups} groups, the "
                         f"floor {floor}/(n - {floor_offset}) and effects with the numbers "
                         f"{', '.join(map(str, effects))}; the design model has v = {NOISE_FACTOR}/(n - {VAR_OFFSET}), "
                         f"chi2_{NOISE_DF}/{NOISE_DF}, the floor {VAR_FLOOR}/(n - {VAR_OFFSET}) and two effects "
                         f"N(0, tau^2/{EFFECT_SPLIT})")


def model_design(ctx) -> None:
    """ValueError unless the design model is the one that the texts state, so that a change of these passages is seen:
    DF_MIN the df floor of the entry's testability passage ('df < 4 is not testable, except in the J = 4 rule cells'),
    CELL_LOG_MEAN the log-mean of the unit cell count of sim.cond_generator ('round(nbar x LogNormal(0, 0.5))'), K and
    CONTRAST the states of sim.cond_generator ('K = 4 states') and the contrast of the entry's decision ('simulated
    state 1 against the mean of states 2-4'; :func:`contrast_model`), the variances and the effect split those of
    :func:`noise_model`, and its cells those of the entry: CR2_JS the J of the check cells ('the same 30 cells at J = 5
    and at J = 16') and of the rule cells but the J that the testability passage reads without the df filter, TAUS and
    NBARS the taus and the nbars of the named cells, and CHECK_MULT their cells per nbar and tau (the rho0 values times
    the detection pairs with that nbar)."""
    floor = ctx.numbers(H.REGISTER, TESTABILITY, DF_FLOOR)                # [4, 4]: the floor, the J without it
    df, exempt, log_mean = floor[0], floor[1], ctx.numbers(GENERATOR, None, CELL_LAW)[0]     # [0, 0.5]
    if (float(df), float(log_mean)) != (DF_MIN, CELL_LOG_MEAN):
        raise ValueError(f"the texts state the df floor {df} and the log-mean {log_mean} of the unit cell count, the "
                         f"design model has {DF_MIN} and {CELL_LOG_MEAN}")
    v = ctx.numbers(H.REGISTER, NAMED, CELLS)        # [30, 4, 8, 12, tau x 3, rho0 x 2, nbar x 3, nbar x 2, 3,000]
    c = ctx.numbers(H.REGISTER, CHECK_CELLS, CHECK_R)                     # [30, 5, 16, 3,000]
    js = tuple(sorted({int(j) for j in v[1:4] if j != exempt} | {int(c[1]), int(c[2])}))
    taus = tuple(float(t) for t in v[4:7])
    med, low = [int(n) for n in v[9:12]], [int(n) for n in v[12:14]]
    mult = {n: len(v[7:9]) * ((n in med) + (n in low)) for n in sorted(set(med) | set(low))}
    if (js, taus, tuple(mult), mult) != (CR2_JS, TAUS, NBARS, CHECK_MULT):
        raise ValueError(f"the named and check cells are at J {js}, tau {taus} with {mult} cells per nbar and tau, the "
                         f"design model's at J {CR2_JS}, tau {TAUS} with {CHECK_MULT}")
    contrast_model(ctx, H.REGISTER, DECISION, CONTRAST_SET)
    noise_model(ctx)


def testable_count(R: int, fraction) -> int:
    """R x fraction, the testable count of a cell (an integer at the stated fractions)."""
    n = Fraction(R) * Fraction(fraction)
    assert n.denominator == 1, f"testable count {n} is not an integer"
    return int(n)


def rung(ctx, fraction, size=None) -> float:
    """P(all cells of a rung pass) at testable count R x fraction, at the cells and the R of the Direct passage."""
    k, R = direct_design(ctx)
    p = nominal(ctx) if size is None else float(size)
    return p_pass(testable_count(R, fraction), p, limit(ctx), decided_floor(ctx, R)) ** k


def check(ctx, J: int, fraction) -> float:
    """P(all check cells at J pass | nominal), each at testable count R x fraction, at the cells and the R of the check
    cells."""
    k, R = check_design(ctx, J)
    return p_pass(testable_count(R, fraction), nominal(ctx), limit(ctx), decided_floor(ctx, R)) ** k


def design_model(ctx) -> dict:
    """The generator constants of the design model: the donor pool share and the log-SD of the unit cell count of
    sim.cond_generator, and its clip to [shared.block_min_cells, shared.block_cap]."""
    return dict(pool_share=pool_share(ctx), cell_sd=float(ctx.numbers(GENERATOR, None, CELL_LAW)[1]),
                n_min=int(ctx.texts["shared.block_min_cells"]), n_cap=int(ctx.texts["shared.block_cap"]))


def _cr2(ctx) -> dict:
    """The testable fractions of every cell, as MonteCarlo results (one shared computation per run, at the
    generator constants of :func:`design_model`, of the model that :func:`model_design` checks)."""
    model_design(ctx)
    counts = ctx.shared("e01.cr2_testable", functools.partial(testable_counts, **design_model(ctx)))
    return {c: H.mc_rate(x, H.MIN_DRAWS) for c, x in counts.items()}


def _check_pass(ctx, J: int) -> H.MonteCarlo:
    """P(J check passes | 0.05 in all its check cells) at the Monte Carlo fractions and the R of the check cells
    (:func:`check_design`, whose cell count must be that of the model's check cells, ``CHECK_MULT`` per nbar and tau),
    a cell below the decided-fraction floor failing, with the range of the product over the cells' 95% intervals as
    its interval."""
    res = _cr2(ctx)
    k_all, Rr = check_design(ctx, J)
    model = len(TAUS) * sum(CHECK_MULT[nbar] for nbar in NBARS)
    if k_all != model:
        raise ValueError(f"the check cells' passage states {k_all} cells per J, the design model's check cells are "
                         f"{model}")
    lim, p, n_floor = limit(ctx), nominal(ctx), decided_floor(ctx, Rr)
    est, lo, up = 1.0, 1.0, 1.0
    for nbar in NBARS:
        for tau in TAUS:
            r = res[(J, nbar, tau)]
            k = CHECK_MULT[nbar]
            ns = np.arange(math.floor(Rr * r.lower), math.ceil(Rr * r.upper) + 1)
            ps = p_pass(ns, p, lim, n_floor)
            est *= p_pass(half_up_int(Fraction(Rr) * Fraction(repr(r.estimate))), p, lim, n_floor) ** k
            lo *= float(np.min(ps)) ** k
            up *= float(np.max(ps)) ** k
    return H.MonteCarlo(est, min(lo, est), max(up, est), H.MIN_DRAWS, None,
                        "product over the check cells; interval: its range over the cells' 95% intervals")


def _lowest(ctx, J: int) -> tuple:
    res = _cr2(ctx)
    return min(((nbar, tau) for nbar in NBARS for tau in TAUS), key=lambda c: res[(J, *c)].estimate)


# ----------------------------------------------------------------------------- registration
def register(reg):
    reg.flags(ENTRY)              # the entry states no low-resolution and no low-protection case
    _counts(reg)
    _rungs(reg)
    _testable_fractions(reg)
    _boundary(reg)
    _j_min_size(reg)


def _counts(reg):
    reg.figure("e01.named.cells", key=H.REGISTER, field=NAMED, anchor=CELLS, printed="30", kind="exact",
               recompute=lambda ctx: _cell_count(ctx.numbers(H.REGISTER, NAMED, CELLS)))
    reg.figure("e01.limits.max_pass", key=H.REGISTER, field=LIMITS, anchor=MAX_PASS, printed="196", kind="exact",
               recompute=lambda ctx: x_max(int(ctx.numbers(H.REGISTER, LIMITS, MAX_PASS)[0]), limit(ctx)),
               note="at the testable count of its own passage")

    def s0_per_j(ctx):
        rho0 = ctx.numbers(S0, None, S0_FACTORS)[-2:]
        v = ctx.numbers(S0, None, S0_RULE)            # [4, 8, 12, taus x 3, nbar x 3, nbar x 2, 30, 3,000]
        return len(v[3:6]) * len(rho0) * (len(v[6:9]) + len(v[9:11]))
    reg.figure("e01.s0.cells_per_j", key=S0, anchor="(30 cells per J)", printed="30", kind="exact",
               recompute=s0_per_j)

    def s0_class_d(ctx):
        # the rule cells at the count per J of (a), the check cells at the count per J that (b) states for them
        rule_js = ctx.numbers(S0, None, S0_RULE)[:3]
        check = ctx.numbers(S0, None, S0_CHECK)              # [30, 5, 16, 3,000]
        return len(rule_js) * s0_per_j(ctx) + len(check[1:3]) * int(check[0])
    reg.figure("e01.s0.rule_and_check", key=S0, anchor="the 150 rule and check cells", printed="150",
               kind="exact", recompute=s0_class_d)

    def s0_total(ctx):
        nbar = ctx.numbers(S0, None, S0_FACTORS)[:3]
        rho0 = ctx.numbers(S0, None, S0_FACTORS)[-2:]
        # [6, 24, 0.10, 1,000, 6, 500, 24, 0.20, 4, 5, 6, 8, 12, 16, 24, 500, 228]
        v = ctx.numbers(S0, None, S0_DESCRIPTIVE)
        taus_le_010 = [t for t in ctx.numbers(S0, None, S0_FACTORS)[3:7] if t <= v[2]]
        descriptive = len(v[0:2]) * len(nbar) * len(taus_le_010) * len(rho0) + len(v[8:15]) * len(nbar) * len(rho0)
        return s0_class_d(ctx) + descriptive
    reg.figure("e01.s0.cells", key=S0, anchor="228 cells", printed="228", kind="exact", recompute=s0_total)


def _cell_count(v) -> int:
    """30 = |tau| x |rho0| x (|nbar at the median pair| + |nbar at the low pair|) from the named-cell passage."""
    taus, rho0s, med, low = v[4:7], v[7:9], v[9:12], v[12:14]
    return len(taus) * len(rho0s) * (len(med) + len(low))


def _rungs(reg):
    reg.figure("e01.rung.f1", key=H.REGISTER, field=OC, anchor=RUNG, printed="0.997", kind="exact",
               recompute=lambda ctx: rung(ctx, rung_fraction(ctx)), entry=ENTRY, role="nominal", case="rung")
    for fid, anchor, p in (("e01.rung.f09", "0.991 at 0.9", "0.991"), ("e01.rung.f08", "0.973 at 0.8", "0.973"),
                           ("e01.rung.f06", "0.812 at 0.6", "0.812")):
        # what-if figures at testable fractions below the design's: no flag role
        reg.figure(fid, key=H.REGISTER, field=OC, anchor=anchor, printed=p, kind="exact",
                   recompute=lambda ctx, a=anchor: rung(ctx, ctx.numbers(H.REGISTER, OC, a)[-1]))
    size055 = "0.813 at size 0.055 in every cell"
    reg.figure("e01.rung.size055", key=H.REGISTER, field=OC, anchor=size055, printed="0.813", kind="exact",
               recompute=lambda ctx: rung(ctx, rung_fraction(ctx), ctx.numbers(H.REGISTER, OC, size055)[1]))
    one = "0.022 with one cell at 0.075 (1.5 x nominal)"

    def one_cell(ctx):
        v, size = ctx.numbers(H.REGISTER, OC, one), ctx.numbers(H.REGISTER, OC, RUNG)[0]     # [0.022, 0.075, 1.5]
        if v[1] != v[2] * size:
            raise ValueError(f"the one-cell passage puts its cell at {v[1]} and at {v[2]} x nominal, the nominal size "
                             f"of the rung statement being {size}")
        k, R = direct_design(ctx)
        n, lim, n_floor = testable_count(R, rung_fraction(ctx)), limit(ctx), decided_floor(ctx, R)
        return p_pass(n, nominal(ctx), lim, n_floor) ** (k - 1) * p_pass(n, float(v[1]), lim, n_floor)
    reg.figure("e01.rung.one_cell", key=H.REGISTER, field=OC, anchor=one, printed="0.022", kind="exact",
               recompute=one_cell, entry=ENTRY, role="one_cell")

    def j_min_first(ctx):
        """P(J_min = the value its passage names | nominal everywhere): the first rung of the criterion's G1 order
        passes ('J_min = 5 if every J = 4 rule cell passes'), at its decided fraction; ValueError unless the passage
        names the value of that rung, so that a change of either passage is seen."""
        named, first = oc_j(ctx, J_MIN5), ctx.numbers(H.REGISTER, CRITERION, G1_FIRST)     # [5, 0.997], [5, 4]
        if named != int(first[0]):
            raise ValueError(f"the passage states P(J_min = {named} | nominal everywhere), the first rung of the G1 "
                             f"order gives J_min = {int(first[0])}")
        return rung_pass(ctx, int(first[1]))
    reg.figure("e01.j_min5", key=H.REGISTER, field=OC, anchor=J_MIN5, printed="0.997", kind="exact",
               recompute=j_min_first, entry=ENTRY, role="nominal", case="J_min = 5",
               note="the J = 4 rung at the criterion's decided fraction")

    def pass_and_fail(ctx):
        """P(J = a passes and J = b fails) at the rungs a and b that the passage names ('P(J = 4 passes and J = 8
        fails)'), each at its own fraction (:func:`rung_pass`: the J = 4 rung at the criterion's decided fraction 1,
        the J = 8 rung at the rung statement's testable fraction 1), independent cells."""
        a, b = (int(j) for j in ctx.numbers(H.REGISTER, OC, J4_J8)[:2])                    # [4, 8, 0.003]
        return rung_pass(ctx, a) * (1 - rung_pass(ctx, b))
    reg.figure("e01.j4_pass_j8_fail", key=H.REGISTER, field=OC, anchor=J4_J8, printed="0.003", kind="exact",
               recompute=pass_and_fail)

    def check_fails(ctx, fraction):
        """P(the check that sets the label of the label passage's J fails | nominal) at a testable fraction: the J = 5
        check (the criterion's label clause; 'the same pass probabilities' as the rungs) at the cells and the R of the
        check cells."""
        return 1 - check(ctx, label_check(ctx, oc_j(ctx, LABEL5)), fraction)
    reg.figure("e01.label5.f1", key=H.REGISTER, field=OC, anchor=LABEL5, printed="0.003", kind="exact",
               recompute=lambda ctx: check_fails(ctx, ctx.numbers(H.REGISTER, OC, LABEL5)[-1]))
    for fid, i, p in (("e01.label5.f08", 0, "0.027"), ("e01.label5.f06", 1, "0.19")):
        reg.figure(fid, key=H.REGISTER, field=OC, anchor=LABEL5_FRACTIONS, printed=p, kind="exact",
                   recompute=lambda ctx, i=i: check_fails(
                       ctx, ctx.numbers(H.REGISTER, OC, LABEL5_FRACTIONS)[2 * i + 1]))


def _testable_fractions(reg):
    def j_ge8(ctx):
        res = _cr2(ctx)
        j_lo = oc_j(ctx, TESTABLE_J8, -1)
        return min((res[c] for c in res if c[0] >= j_lo), key=lambda r: r.upper)      # the binding cell
    reg.figure("e01.testable.j_ge8", key=H.REGISTER, field=OC, anchor=TESTABLE_J8, printed="1.000",
               kind="monte_carlo", recompute=j_ge8, note="the J >= 8 cell with the smallest upper limit")

    def j5_range(ctx):
        res, J = _cr2(ctx), oc_j(ctx, TESTABLE_J5, -1)
        j5 = [res[(J, nbar, tau)] for nbar in NBARS for tau in TAUS]
        return min(j5, key=lambda r: r.estimate), max(j5, key=lambda r: r.estimate)
    reg.figure("e01.testable.j5", key=H.REGISTER, field=OC, anchor=TESTABLE_J5, printed=("0.77", "1.00"),
               kind="range", recompute=j5_range)
    # the cell of the J = 5 range that the parenthesis names, at the J of that range
    reg.figure("e01.testable.j5.lowest_nbar", key=H.REGISTER, field=OC, anchor="(lowest at nbar 200, tau 0)",
               printed="200", kind="exact", recompute=lambda ctx: _lowest(ctx, oc_j(ctx, TESTABLE_J5, -1))[0])
    reg.figure("e01.testable.j5.lowest_tau", key=H.REGISTER, field=OC, anchor="(lowest at nbar 200, tau 0)",
               printed="0", kind="exact", recompute=lambda ctx: _lowest(ctx, oc_j(ctx, TESTABLE_J5, -1))[1])

    def low_end(ctx):
        """The low end of the J = 5 range as its clause restates it: the smallest fraction of the range that the
        clause follows, at that range's J; ValueError unless the replicates per cell that the clause states are the
        draws per cell of the computation."""
        r = j5_range(ctx)[0]
        stated = int(ctx.numbers(H.REGISTER, OC, LOW_END)[1])                   # [0.77, 300,000]
        if stated != r.draws:
            raise ValueError(f"the clause states the low end at {stated:,} replicates per cell, the recomputation "
                             f"has {r.draws:,} draws per cell")
        return r
    reg.figure("e01.testable.j5.low_end", key=H.REGISTER, field=OC, anchor=LOW_END, printed="0.77",
               kind="monte_carlo", recompute=low_end, note="at the replicates per cell that its clause states")
    reg.figure("e01.check5.pass", key=H.REGISTER, field=OC, anchor=CHECK5, printed="0.991", kind="monte_carlo",
               recompute=lambda ctx: _check_pass(ctx, oc_j(ctx, CHECK5)), entry=ENTRY, role="nominal",
               case="J = 5 check", note="at the cells and the R of the check cells")

    def label(ctx):
        """1 - P(the check that sets the label of the passage's J passes | nominal) (the criterion's label clause)."""
        r = _check_pass(ctx, label_check(ctx, oc_j(ctx, CHECK5_LABEL)))
        return H.MonteCarlo(1 - r.estimate, 1 - r.upper, 1 - r.lower, r.draws, None, r.method)
    reg.figure("e01.check5.label", key=H.REGISTER, field=OC, anchor=CHECK5_LABEL, printed="0.009", kind="monte_carlo",
               recompute=label)


def _boundary(reg):
    def boundary(ctx, target=None):
        """The smallest count from which P(the passage's check cells pass | its size) >= the target at every count up
        to the passage's count (their R, below whose decided-fraction floor a cell fails), at the passage's target
        unless another is given."""
        v = ctx.numbers(H.REGISTER, OC, BOUNDARY)          # [30, 0.05, 0.90, 2,061, 3,000, 0.687]
        return count_boundary(int(v[0]), int(v[4]), float(v[1]), limit(ctx), float(v[2] if target is None else target),
                              decided_floor(ctx, int(v[4])))

    def fraction(ctx, target=None):
        """The boundary over the count of its passage ('from 2,061 of 3,000')."""
        return Fraction(boundary(ctx, target), int(ctx.numbers(H.REGISTER, OC, BOUNDARY)[4]))
    reg.figure("e01.f1w.boundary", key=H.REGISTER, field=OC, anchor=BOUNDARY, printed="2,061", kind="exact",
               recompute=boundary)
    reg.figure("e01.f1w.fraction", key=H.REGISTER, field=OC, anchor=BOUNDARY, printed="0.687", kind="exact",
               recompute=fraction)
    reg.figure("e01.f1w.at_least", key=H.REGISTER, field=OC, anchor=AT_LEAST, printed="0.69", kind="bound", op=">=",
               recompute=lambda ctx: fraction(ctx, ctx.numbers(H.REGISTER, OC, AT_LEAST)[0]),
               note="at its own target, the check cells, size and count of the boundary passage")


def _j_min_size(reg):
    anchor = "(design arithmetic, equal weights: df 3.00-3.92)"

    def df_range(ctx):
        """At the J, the contrast and the pool of their passages: 'because no J = 4 contrast reaches df 4' and 'of
        simulated state 1 against the unweighted mean of states 2-4' (sim.cond_j_min_size; :func:`contrast_model`,
        with the K of sim.cond_generator), the pool share of sim.cond_generator."""
        contrast_model(ctx, J_MIN_SIZE, None, J4_CONTRAST)
        J = int(ctx.numbers(J_MIN_SIZE, None, "because no J = 4 contrast reaches df 4")[0])
        return j4_equal_weight_df_range(J, pool_share(ctx))
    reg.figure("e01.j4.df_range", key=J_MIN_SIZE, anchor=anchor, printed=("3.00", "3.92"), kind="range",
               recompute=df_range, note="smallest and largest df over every J = 4 donor-state design")
