"""S5 of the C1 simulation study: a plasmode on the real design of the application.

A replicate takes one profile edge of E1 at the provisional donor minimum J* with its real design (eligible
edge-states, donors, tissues, passing label blocks, in-cap cells with their 10X runs and libraries), simulates the
counts of the two genes in those cells and analyses them as the application analyses a pair.  Only design and
one-gene quantities of the real data are read (``sagmb.sim.cond.inputs.s5_design``): no count matrix, no statistic
of two genes.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``sim.cond_s5``: 200 profiles drawn from E1 at J*, replicate r on profile r mod 200; counts with Poisson depth
  lib_raw_nondom of the real cell, serving as decontX and as raw counts; scales O and D on
  x = log1p(1e4 Y / lib_decontx_nondom), scale L with s = lib_raw_nondom over its block median; marginals: per
  gene and state, m and sigma solved so that the detection and the pooled within-block reliability equal the
  state's detection and R-hat (40-node Gauss-Hermite over the latent normal and alpha, the state's empirical
  library distribution), sigma at the nearer bound of [0.1, 3] when R-hat is out of reach (flagged and counted),
  the simulated mean log1p expression reported against the real one; truths by Monte Carlo before any replicate:
  one 10,000-cell unit per simulated donor and eligible state, libraries drawn with replacement from the state's
  real cells, common random numbers across the states, streams ``sim.cond.truth.s5.<profile id>`` and
  ``sim.cond.truth.s5lung.<profile id>``, 200 donors doubled (up to 3,200) until the Monte Carlo SE of every
  contrast is <= 0.002, written to the calibration table; alpha_jg ~ N(0, 0.3^2); atanh rho = atanh(0.3) + b_j +
  u_jk + g_jtk + h_run with b, u and g ~ N(0, tau_lat^2 / 2) and h ~ N(0, tau_run,lat^2); the arms null, alt
  (latent Delta = 0.3 in one uniformly drawn eligible state, stream ``<data stream>.alt``) and lung (the lung
  pairs of ``cond.lung``, constant latent correlation, the replication count); results by donor-count band and
  K_e class; the companion table ``sim_cond_s5_pooled``; rejection rates against 0 as artefactual-conditionality
  rates, never as sizes.
* ``sim.cond_generator`` (the unit redraw rule, stream labels and tokens), ``sim.cond_taucal`` (tau_lat of
  tau = 0.05 at the median pair, tau_run,lat of tau_run = 0.02), ``sim.cond_truth`` (the doubling rule),
  ``sim.cond_methods`` (CWB, memento), ``sim.cond_metrics`` (table ``sim_cond_plasmode``, labels),
  ``sim.design_inputs`` and ``sim.cond_sequencing`` (what the scenario reads).
* ``cond.eligibility``, ``cond.unit_variance``, ``cond.unit_statistic``, ``cond.donor_state_value``,
  ``cond.stage2``, ``cond.naive_methods`` (M0 against the profile's cells of its other eligible states, M0b),
  ``cond.lung`` (the donor-replication count), ``cond.memento``.
* ``cond.fdr_claim_rule`` and ``sim.switch_register`` entry 3: the pooled non-coverage of the M2-O contrast
  interval and the non-coverage of the HTZ region, a failed analysis counted as an event.
* ``shared.mc_interval`` (named exception: the profile is the cluster of a pooled rate of this scenario),
  ``shared.coverage_rule``.

Entry points: :func:`prepare`, :func:`replicate`, :func:`tables`.

Order of the draws.  A truth donor on its profile's truth stream: six standard normals (alpha of the TF and of the
target, b, u, g, h), then per cell two standard normals (eps of the TF, the part of eps of the target independent
of it) and three uniforms (the library, the two inverse-CDF Poisson draws); the states share all of them.  A
replicate on its data stream: alpha (donors x 2), b (donors), u (donor-states), g (units), h (10X runs), then the
cells of all label blocks at once (two standard normals per cell, the two counts), then, round by round, the cells
of the label blocks that failed the detection rule.  The jackknife allocations of the blocks are drawn in block
order on ``<data stream>.jk``.

Records of a replicate (``sagmb.sim.store``; states are numbered 1..K_e in the order of the profile's eligible
states; every row holds ``profile`` and ``k_e``):

* ``dataset``: blocks, units, cells, ``redraws``, ``absent`` (label blocks that never passed) and, in the alt arm,
  ``shifted`` (the state with the latent effect).
* ``M2-O`` and ``M2-L``: the rows of ``replicate.m2_records`` (``units``, one contrast per state, ``omnibus``).  A
  contrast row adds ``state_code``, ``n_donors`` (donors of the edge-state in the real design), ``counted`` (0 for
  the second contrast of a fit with two states, which is the first one again), ``true_delta`` (the true contrast
  against the other states of the fit), ``covered`` (the 95% interval holds it) and ``shifted`` (alt arm: the
  contrast of the state with the latent effect); the omnibus row adds ``p_region`` and ``noncoverage`` (the test
  of the null that every contrast equals its true value gives a rejection at alpha).
* ``M0``, ``M0b``: one row per state; ``CWB``: unit ``omnibus``; ``memento``: unit ``state 1 vs state 2``;
  ``replication count`` (lung arm): one row per state, ``decision`` = replicated, with ``n_pos`` and ``n_neg``.

Readings, where the texts are silent: the library distribution of a state is that of the in-cap cells of the
profile's passing label blocks of the state; a detection target above 1 - 1e-6 is solved at that value; one h per
10X run, shared by the blocks and states that hold cells of the run; a label block that fails the detection rule
is redrawn (its cells only) and the real design is kept; a state enters a fit when at least J* donors (lung: 4)
have a value on the scale; the true contrast of a fit with fewer states is taken among its states; M0 and M0b are
computed once from the pooled cells; memento compares the profile's first two eligible states, with the real raw
library less the two simulated counts as its third column; the profile is the cluster of every pooled rate.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import optimize

from sagmb import common
from sagmb.cond import comparators as CMP
from sagmb.cond import naive as N
from sagmb.cond import stage2
from sagmb.cond import stats as S
from sagmb.cond import unit as U
from sagmb.sim import intervals, labels, summary
from sagmb.sim.cond import calibrate as C
from sagmb.sim.cond import design as D
from sagmb.sim.cond import generator as G
from sagmb.sim.cond import inputs as I
from sagmb.sim.cond import replicate as R
from sagmb.sim.cond import tables as TB
from sagmb.sim.cond import truth as T
from sagmb.sim.store import DECIDED, UNTESTABLE, Store

SCENARIO = "s5"
FIXED = dict(D.FIXED[SCENARIO])
TAU, TAU_RUN, RHO0 = FIXED["tau"], FIXED["tau_run"], FIXED["rho0"]
DELTA_ALT = 0.3                         # latent effect of the alt arm, on the atanh scale
SETS = {"null": I.PRIMARY, "alt": I.PRIMARY, "lung": I.LUNG}        # the profile set of each arm
TOKEN = {I.PRIMARY: "s5", I.LUNG: "s5lung"}                         # stream and table token of a profile set
SCALES = ("O", "L")
ALPHA = R.ALPHA
DET_MAX = 1.0 - 1e-6                    # the largest detection target that is solved
CHECKPOINT = 10                         # profiles computed between two writes of a set's working file
K_CLASSES = (("2", 2, 2), ("3-5", 3, 5), ("6+", 6, math.inf))
ENTRY = 3                               # sim.switch_register entry of cond.fdr_claim_rule
TABLE, COMPANION, SWITCH = D.TABLES[SCENARIO], "sim_cond_s5_pooled", "switch_inputs"
POOLED_COLUMNS = ["cell_id", "replicate", "method", "profile", "m_r", "x_r", "rejections_0", "htz_testable",
                  "htz_noncoverage", "status"]
SWITCH_COLUMNS = TB.COLUMNS[TB.SWITCH] + ["n_tests"]
COLUMNS = ["scenario", "cell_id", "method", "scale", "unit", "class", "role", "state_set", "band", "k_class", "R",
           "n_decided", "n_untestable", "n_failed", "n_events", "failures", "n", "x", "n_tests", "clusters", "rate",
           "lo", "hi", "design_effect", "boot_lo", "boot_hi", "label_kind", "label", "true_delta",
           "true_abs_delta_median", "estimate_mean", "bias_delta", "se_mean", "j", "n_profiles", "tau", "tau_lat",
           "tau_run", "tau_run_lat", "sigma_bounds", "mean_x_real", "mean_x_sim", "redraws", "absent"]
INTEGERS = ("R", "n_decided", "n_untestable", "n_failed", "n_events", "n", "x", "n_tests", "clusters", "j",
            "n_profiles", "sigma_bounds", "redraws", "absent")


def donor_bands(j: int) -> tuple[tuple[str, int, float], ...]:
    """The donor-count bands of an edge-state, ``(label, lowest, highest)``: [J*, 7], [8, 11], [12, 15] and
    >= 16, each restricted to >= J*; a band that is then empty is left out (``sim.cond_s5``)."""
    out = []
    for lo, hi in ((j, 7), (8, 11), (12, 15), (16, math.inf)):
        lo = max(lo, int(j))
        if lo <= hi:
            out.append((f"{lo}-{hi}" if math.isfinite(hi) else f"{lo}+", lo, hi))
    return tuple(out)


def band_index(n_donors, bands) -> np.ndarray:
    """The index into ``bands`` of each donor count, -1 where it lies in none."""
    n = np.asarray(n_donors)
    out = np.full(n.shape, -1, dtype=np.int64)
    for i, (_, lo, hi) in enumerate(bands):
        out[(n >= lo) & (n <= hi)] = i
    return out


def k_class(k: int) -> str:
    """The K_e class of a profile: 2, 3-5 or >= 6."""
    return next(name for name, lo, hi in K_CLASSES if lo <= k <= hi)


# ----------------------------------------------------------------------------
# Marginals of a gene in a state (sim.cond_s5, as sim.cond_generator)
# ----------------------------------------------------------------------------


class Library(NamedTuple):
    """The empirical library distribution of a state: the distinct values of log lib_raw_nondom, their shares
    and the mean of 1 / lib_raw_nondom."""
    log_s: np.ndarray
    share: np.ndarray
    inv_mean: float


def library(lib_raw) -> Library:
    s, n = np.unique(np.asarray(lib_raw, dtype=float), return_counts=True)
    return Library(np.log(s), n / n.sum(), float((n / s).sum() / n.sum()))


def detection(m: float, sigma: float, lib: Library, sd_alpha: float = G.SD_ALPHA) -> float:
    """P(Y > 0) of a gene with log-mean ``m`` and latent SD ``sigma`` in a cell of the state: the mean over the
    library distribution of the 40-node Gauss-Hermite integral over alpha + sigma eps ~ N(0, 0.3^2 + sigma^2)."""
    sd = math.sqrt(sigma * sigma + sd_alpha * sd_alpha)
    zero = np.exp(-np.exp(lib.log_s[:, None] + (m + sd * C.GH_X)[None, :]))
    return 1.0 - float(lib.share @ (zero @ C.GH_W))


def reliability(m: float, sigma: float, lib: Library, sd_alpha: float = G.SD_ALPHA) -> float:
    """The pooled within-block reliability under the generator (``cond.estimands`` E6): the within-block variance
    of lambda = exp(L) over that of Y / s, each averaged over donors.  With s the real library,
    Var(Y / s) = Var(lambda) + E(lambda) mean(1 / s), Var(lambda) = exp(2 m + 2 sd_alpha^2 + sigma^2)
    (exp(sigma^2) - 1) and E(lambda) = exp(m + sigma^2 / 2 + sd_alpha^2 / 2)."""
    ratio = math.exp(m + sigma * sigma / 2.0 + 1.5 * sd_alpha ** 2) * math.expm1(sigma * sigma) / lib.inv_mean
    return ratio / (1.0 + ratio)


def solve_m(d: float, sigma: float, lib: Library) -> float:
    """The log-mean at which :func:`detection` equals ``d`` (the detection increases with m)."""
    return float(optimize.brentq(lambda m: detection(m, sigma, lib) - d, -80.0, 30.0, xtol=1e-13, rtol=1e-15))


def solve_gene(d: float, r: float, lib: Library) -> tuple[float, float, int]:
    """``(sigma, m, bound)`` of a gene with detection target ``d`` and reliability target ``r`` in a state with the
    library distribution ``lib``.  ``bound`` is -1 or 1 when ``r`` lies below or above the range reachable with
    sigma in [0.1, 3]: sigma then takes that bound and m matches the detection (flagged).  Inside the range, the
    reliability target gives m as a function of sigma in closed form, sigma is the root at which that m also
    gives the detection, and m is then solved for the detection at that sigma."""
    d = min(float(d), DET_MAX)
    lo, hi = C.SIGMA_RANGE
    m_lo, m_hi = solve_m(d, lo, lib), solve_m(d, hi, lib)
    if not r > reliability(m_lo, lo, lib):              # also a target that is missing
        return lo, m_lo, -1
    if r >= reliability(m_hi, hi, lib):
        return hi, m_hi, 1
    level = math.log(r / (1.0 - r)) + math.log(lib.inv_mean) - 1.5 * G.SD_ALPHA ** 2

    def gap(sigma: float) -> float:
        return detection(level - sigma * sigma / 2.0 - math.log(math.expm1(sigma * sigma)), sigma, lib) - d

    sigma = float(optimize.brentq(gap, lo, hi, xtol=1e-13, rtol=1e-15))
    return sigma, solve_m(d, sigma, lib), 0


# ----------------------------------------------------------------------------
# The design of a profile as arrays over its cells
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Static:
    """The cells of a profile, block-major, with local codes: states 0..K-1 in the order of the profile, donors,
    units (donor, tissue, state), donor-states and 10X runs numbered within the profile.

    Per cell: ``lib_dx``, ``lib_raw``, ``log_raw`` and the codes ``cell_state``, ``cell_donor``, ``cell_unit``,
    ``cell_run``, ``cell_block``.  Per label block (cells ``block_ptr[i]:block_ptr[i + 1]``): ``block_n_qc``.
    Per unit: ``unit_state``, ``unit_donor``, ``unit_ds`` and its blocks
    ``unit_first[i]:unit_first[i] + unit_blocks[i]``.  Per donor-state: ``ds_state``, ``ds_donor`` and its units
    ``ds_first[i]:ds_first[i] + ds_units[i]``.  The cells of state k are ``state_ptr[k]:state_ptr[k + 1]``.
    ``state_code``: the dataset's code of each state; ``n_donors``: the donors of each edge-state.
    """
    K: int
    lib_dx: np.ndarray
    lib_raw: np.ndarray
    log_raw: np.ndarray
    cell_state: np.ndarray
    cell_donor: np.ndarray
    cell_unit: np.ndarray
    cell_run: np.ndarray
    cell_block: np.ndarray
    block_ptr: np.ndarray
    block_n_qc: np.ndarray
    unit_state: np.ndarray
    unit_donor: np.ndarray
    unit_ds: np.ndarray
    unit_first: np.ndarray
    unit_blocks: np.ndarray
    ds_state: np.ndarray
    ds_donor: np.ndarray
    ds_first: np.ndarray
    ds_units: np.ndarray
    state_ptr: np.ndarray
    state_code: np.ndarray
    n_donors: np.ndarray
    n_runs: int

    @property
    def n_cells(self) -> int:
        return len(self.lib_raw)

    @property
    def n_blocks(self) -> int:
        return len(self.block_n_qc)

    @property
    def n_units(self) -> int:
        return len(self.unit_state)

    @property
    def n_ds(self) -> int:
        return len(self.ds_state)

    @property
    def n_donor_codes(self) -> int:
        return int(self.unit_donor.max()) + 1


def static(design: I.S5Design, p: I.Profile) -> Static:
    """The :class:`Static` of a profile of a design."""
    pc = design.profile_cells(p)
    K = len(p.states)
    n_blk = np.bincount(pc.block, minlength=len(p.blocks))
    block_state = np.repeat(np.arange(K), np.diff(p.block_ptr))
    donors, block_donor = np.unique(design.blocks.donor[p.blocks], return_inverse=True)
    _, first, block_unit, blocks = np.unique(design.blocks.unit[p.blocks], return_index=True, return_inverse=True,
                                             return_counts=True)
    if np.any(np.diff(block_state) < 0) or np.any(np.diff(block_unit) < 0):
        raise ValueError("the label blocks of a profile must be sorted by state and by unit")
    unit_state, unit_donor = block_state[first], block_donor[first]
    _, ds_first, unit_ds, ds_units = np.unique(unit_state * len(donors) + unit_donor, return_index=True,
                                               return_inverse=True, return_counts=True)
    if np.any(np.diff(unit_ds) < 0):
        raise ValueError("the units of a profile must be sorted by state and by donor")
    runs, cell_run = np.unique(pc.run, return_inverse=True)
    lib_raw = pc.lib_raw.astype(float)
    return Static(
        K=K, lib_dx=pc.lib_decontx.astype(float), lib_raw=lib_raw, log_raw=np.log(lib_raw),
        cell_state=block_state[pc.block], cell_donor=block_donor[pc.block], cell_unit=block_unit[pc.block],
        cell_run=cell_run, cell_block=np.asarray(pc.block, dtype=np.int64), block_ptr=I._ptr(n_blk),
        block_n_qc=design.blocks.n_qc[p.blocks].astype(float), unit_state=unit_state, unit_donor=unit_donor,
        unit_ds=unit_ds, unit_first=first, unit_blocks=blocks, ds_state=unit_state[ds_first],
        ds_donor=unit_donor[ds_first], ds_first=ds_first, ds_units=ds_units,
        state_ptr=I._ptr(np.bincount(block_state, weights=n_blk, minlength=K)),
        state_code=np.asarray(p.states, dtype=np.int64), n_donors=np.asarray(p.n_donors, dtype=np.int64),
        n_runs=len(runs))


# ----------------------------------------------------------------------------
# Marginals and truths of a profile
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Fitted:
    """What :func:`prepare` computes for one profile.  ``m``, ``sigma`` and ``bound`` (K, 2): the solved log-mean
    and latent SD of the TF and of the target in each state, and -1 or 1 where sigma sits at a bound;
    ``mean_x_real`` and ``mean_x_sim`` (K, 2): the mean log1p expression of the real state and of the truth
    units.  Per scale (O, L): ``mu`` (K,) true state means, ``delta`` (K,) true contrasts and ``se`` (K,) their
    Monte Carlo SE, NaN where a truth unit of a state has no statistic.  ``n_donors``: truth donors; ``flagged``:
    an SE above its bound at the largest number of donors."""
    profile_id: str
    m: np.ndarray
    sigma: np.ndarray
    bound: np.ndarray
    mean_x_real: np.ndarray
    mean_x_sim: np.ndarray
    mu: dict
    delta: dict
    se: dict
    n_donors: int
    flagged: bool

    @property
    def K(self) -> int:
        return len(self.m)


def solve_profile(st: Static, p: I.Profile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(m, sigma, bound)`` (K, 2) of a profile: per state, the marginals of the TF and of the target solved to
    the state's detection and R-hat with the library distribution of the profile's cells of the state."""
    m, sigma = np.empty((st.K, 2)), np.empty((st.K, 2))
    bound = np.zeros((st.K, 2), dtype=np.int64)
    targets = ((p.det_tf, p.r_tf), (p.det_target, p.r_target))
    for k in range(st.K):
        lib = library(st.lib_raw[st.state_ptr[k]:st.state_ptr[k + 1]])
        for g, (det, rel) in enumerate(targets):
            sigma[k, g], m[k, g], bound[k, g] = solve_gene(float(det[k]), float(rel[k]), lib)
    return m, sigma, bound


def unit_z(ya, yb, lib_dx, lib_raw) -> tuple[float, float]:
    """Fisher z of one unit on scales O and L (the full-sample statistics of ``unit.pair_z``, without the
    jackknife): O from x = log1p(1e4 Y / lib_dx); L from Y and lib_raw, NaN unless V-hat > 0 and R-hat >= 0.1 for
    both genes."""
    r, r_hat = S.pair_r_deleted(ya, yb, lib_dx, np.zeros(len(lib_dx), dtype=np.int64), 1, None, None, lib_raw,
                                False, True)
    ok = r_hat[0] >= S.R_HAT_MIN and r_hat[1] >= S.R_HAT_MIN
    return float(S.fisher_z(r[0, 0], "O")), float(S.fisher_z(r[2, 0], "L")) if ok else math.nan


def truth_label(name: str, profile_id: str) -> str:
    """The truth stream of a profile: ``sim.cond.truth.s5.<profile id>``, ``s5lung`` in the lung-like arm."""
    return labels.sub("sim.cond.truth", TOKEN[name], profile_id)


def profile_truth(st: Static, m: np.ndarray, sigma: np.ndarray, label: str, tau_lat: float, tau_run_lat: float,
                  sizes: C.Sizes = C.SIZES) -> dict:
    """The true state means and contrasts of a profile on scales O and L by Monte Carlo (``sim.cond_s5``).

    Each simulated donor has one unit of ``sizes.truth_cells`` cells per state.  The donor effects, the latent
    normals and the uniforms of the library and of the inverse-CDF Poisson draws are common to the states: a
    state differs through its marginals and through its library distribution, read at the same uniform from the
    state's cells in increasing order of lib_raw (then lib_decontx).  mu_k: the mean over the donors with a
    statistic in state k; delta_k and its SE: from the per-donor contrasts of the donors with a statistic in
    every state.  ``sizes.truth_donors`` donors, doubled up to ``sizes.truth_donors_max`` until every SE is at
    most ``sizes.truth_se``.  Also returns the mean log1p expression of the two genes in the truth units.
    """
    rng = common.rng(label)
    K, n = st.K, sizes.truth_cells
    order = []
    for k in range(K):
        sl = slice(st.state_ptr[k], st.state_ptr[k + 1])
        idx = np.lexsort((st.lib_dx[sl], st.lib_raw[sl]))
        order.append((st.lib_raw[sl][idx], st.lib_dx[sl][idx]))
    contrast = T.contrast_matrix(K)
    z = np.empty((0, K, 2))
    sum_x = np.zeros((K, 2))
    donors = sizes.truth_donors
    while True:
        new = np.empty((donors - len(z), K, 2))
        for d in range(len(new)):
            zd = rng.standard_normal(6)
            eps, uni = rng.standard_normal((2, n)), rng.random((3, n))
            rho = math.tanh(math.atanh(RHO0) + tau_lat * (zd[2] + zd[3] + zd[4]) / G.SQRT2 + tau_run_lat * zd[5])
            eps_b = rho * eps[0] + math.sqrt(1.0 - rho * rho) * eps[1]
            for k in range(K):
                raw, dx = order[k]
                i = np.minimum((uni[0] * len(raw)).astype(np.int64), len(raw) - 1)
                s_raw, s_dx = raw[i], dx[i]
                ya = G.poisson_ppf(uni[1], s_raw * np.exp(m[k, 0] + G.SD_ALPHA * zd[0] + sigma[k, 0] * eps[0]))
                yb = G.poisson_ppf(uni[2], s_raw * np.exp(m[k, 1] + G.SD_ALPHA * zd[1] + sigma[k, 1] * eps_b))
                new[d, k] = unit_z(ya, yb, s_dx, s_raw)
                sum_x[k, 0] += np.log1p(S.LOG_SCALE * ya / s_dx).mean()
                sum_x[k, 1] += np.log1p(S.LOG_SCALE * yb / s_dx).mean()
        z = np.concatenate([z, new])
        out = {"mu": {}, "delta": {}, "se": {}}
        worst = 0.0
        for i, s in enumerate(SCALES):
            zs = z[:, :, i]
            has = ~np.isnan(zs)
            with np.errstate(invalid="ignore"):
                out["mu"][s] = np.where(has.any(axis=0), np.nansum(zs, axis=0) / np.maximum(has.sum(axis=0), 1),
                                        np.nan)
            full = zs[has.all(axis=1)]
            out["delta"][s], out["se"][s] = np.full(K, np.nan), np.full(K, np.nan)
            if len(full) >= 2:                          # a scale without two such donors has no contrast
                diff = full @ contrast.T
                out["delta"][s] = diff.mean(axis=0)
                out["se"][s] = diff.std(axis=0, ddof=1) / math.sqrt(len(full))
                worst = max(worst, float(out["se"][s].max()))
        if worst <= sizes.truth_se or donors >= sizes.truth_donors_max:
            return out | {"n_donors": donors, "flagged": bool(worst > sizes.truth_se), "mean_x": sum_x / donors}
        donors = min(2 * donors, sizes.truth_donors_max)


def fit_profile(name: str, design: I.S5Design, p: I.Profile, tau_lat: float, tau_run_lat: float,
                sizes: C.Sizes = C.SIZES) -> Fitted:
    """The marginals and the truths of one profile."""
    st = static(design, p)
    m, sigma, bound = solve_profile(st, p)
    t = profile_truth(st, m, sigma, truth_label(name, p.profile_id), tau_lat, tau_run_lat, sizes)
    real = np.column_stack([p.mean_x_tf, p.mean_x_target]).astype(float)
    return Fitted(p.profile_id, m, sigma, bound, real, t["mean_x"], t["mu"], t["delta"], t["se"], t["n_donors"],
                  t["flagged"])


# ----------------------------------------------------------------------------
# Rows of the calibration table
# ----------------------------------------------------------------------------


def profile_rows(name: str, p: I.Profile, f: Fitted) -> list[dict]:
    """One profile as rows of the calibration table: ``<token>.<id>.edge`` (its row in the pair list), ``.K``,
    ``.state.<k>``, ``.n_donors.<k>`` and ``.<gene>.<m, sigma, bound, mean_x_real, mean_x_sim>.<k>``; and its
    truths ``truth.<token>.<id>.n_donors``, ``.flagged`` and ``.<scale>.<mu, delta, se>.<k>`` (states from 1)."""
    key = f"{TOKEN[name]}.{p.profile_id}"
    out = [C.row(f"{key}.edge", p.edge, "row of the profile's pair in the pair list"),
           C.row(f"{key}.K", f.K, "eligible edge-states of the profile")]
    for k in range(f.K):
        out += [C.row(f"{key}.state.{k + 1}", p.states[k], "state code"),
                C.row(f"{key}.n_donors.{k + 1}", p.n_donors[k], "donors of the edge-state")]
        for g, gene in enumerate(C.GENES):
            for what, value, how in (("m", f.m, "solved log-mean"), ("sigma", f.sigma, "solved latent SD"),
                                     ("bound", f.bound, "-1 or 1: sigma at a bound of [0.1, 3]"),
                                     ("mean_x_real", f.mean_x_real, "mean log1p expression, real state"),
                                     ("mean_x_sim", f.mean_x_sim, "mean log1p expression, truth units")):
                out.append(C.row(f"{key}.{gene}.{what}.{k + 1}", value[k, g], how))
    out += [C.row(f"truth.{key}.n_donors", f.n_donors, "truth donors of the Monte Carlo run"),
            C.row(f"truth.{key}.flagged", f.flagged, "1 when a Monte Carlo SE exceeds its bound at the largest "
                                                     "number of donors")]
    for s in SCALES:
        for what, value in (("mu", f.mu), ("delta", f.delta), ("se", f.se)):
            out += [C.row(f"truth.{key}.{s}.{what}.{k + 1}", value[s][k], f"scale {s}, state {k + 1}: {what}")
                    for k in range(f.K)]
    return out


def set_rows(name: str, design: I.S5Design, fitted, tau_lat: float, tau_run_lat: float) -> list[dict]:
    """The profiles of one set as rows of the calibration table: ``<token>.j``, ``.n_profiles``, ``.tau_lat``,
    ``.tau_run_lat`` and ``.sigma_bounds``, then the rows of each profile of ``fitted`` (:func:`profile_rows`;
    ``fitted`` may hold the first profiles only, in a working file that is written while the set is computed)."""
    tok = TOKEN[name]
    out = [C.row(f"{tok}.j", design.j, "donor threshold of the eligible edge-states of the profiles"),
           C.row(f"{tok}.n_profiles", len(design.profiles), f"profiles drawn on {design.label}"),
           C.row(f"{tok}.tau_lat", tau_lat, "SD of b + u on the atanh scale (tau = 0.05, median pair)"),
           C.row(f"{tok}.tau_run_lat", tau_run_lat, "SD of h on the atanh scale (tau_run = 0.02)"),
           C.row(f"{tok}.sigma_bounds", sum(int(np.count_nonzero(f.bound)) for f in fitted),
                 "gene-states whose reliability target lies outside the range reachable with sigma in [0.1, 3]")]
    for p, f in zip(design.profiles, fitted):
        out += profile_rows(name, p, f)
    return out


def holds_design(calibration, name: str, design: I.S5Design, tau_lat: float, tau_run_lat: float) -> bool:
    """True when the rows of a calibration table are those of this profile set: the same J, number of profiles
    and latent SDs."""
    tok, c = TOKEN[name], calibration
    return c is not None and c.get(f"{tok}.j") == design.j and c.get(f"{tok}.n_profiles") == len(design.profiles) \
        and c.get(f"{tok}.tau_lat") == tau_lat and c.get(f"{tok}.tau_run_lat") == tau_run_lat


def read_profile(calibration, name: str, p: I.Profile) -> Fitted | None:
    """One profile as stored in a calibration table, None when the table does not hold it (no rows, another
    edge or another number of states)."""
    c, key, K = calibration, f"{TOKEN[name]}.{p.profile_id}", len(p.states)
    if c.get(f"{key}.edge") != p.edge or c.get(f"{key}.K") != K or f"truth.{key}.flagged" not in c:
        return None

    def gene(what: str):
        return np.array([[c[f"{key}.{g}.{what}.{k + 1}"] for g in C.GENES] for k in range(K)])

    def truth(what: str):
        return {s: np.array([c[f"truth.{key}.{s}.{what}.{k + 1}"] for k in range(K)]) for s in SCALES}

    return Fitted(p.profile_id, gene("m"), gene("sigma"), gene("bound").astype(np.int64), gene("mean_x_real"),
                  gene("mean_x_sim"), truth("mu"), truth("delta"), truth("se"), int(c[f"truth.{key}.n_donors"]),
                  bool(c[f"truth.{key}.flagged"]))


# ----------------------------------------------------------------------------
# Context
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ProfileSet:
    """The profiles of one set (immune: the null and alt arms; lung: the lung-like arm) with their designs,
    marginals and truths; ``j`` is the donor threshold of their eligible edge-states."""
    name: str
    design: I.S5Design
    fitted: tuple
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def j(self) -> int:
        return self.design.j

    def static(self, i: int) -> Static:
        """The cell arrays of profile ``i`` (the last few are kept)."""
        if i not in self._cache:
            if len(self._cache) >= 4:
                self._cache.pop(next(iter(self._cache)))
            self._cache[i] = static(self.design, self.design.profiles[i])
        return self._cache[i]


@dataclass(frozen=True, eq=False)
class Context:
    """What a replicate of S5 needs (:func:`prepare`): the latent SDs and the profile sets by name.  ``rows``: the
    rows of the profiles for the calibration table (quantity, value, source, derivation), which the caller adds to
    it.  ``skipped``: the cells that :func:`tables` left out."""
    j_star: int | None
    tau_lat: float
    tau_run_lat: float
    sets: dict
    rows: list = field(default_factory=list)
    skipped: list = field(default_factory=list)


def work_file(root, name: str) -> Path:
    """The working file of a profile set under ``root``: its rows, in the layout of the calibration table."""
    return Path(root) / "work" / f"{TOKEN[name]}_profiles.csv"


def prepare(calibration, root, j_star: int | None = None, *, src=None, designs: dict | None = None,
            sizes: C.Sizes = C.SIZES, sets=(I.PRIMARY, I.LUNG)) -> Context:
    """Everything that S5 computes once, before any replicate: the profiles of each set at ``j_star``, their
    marginals and their true contrasts.

    The profiles are a function of the stored design and of ``j_star`` (stream ``sim.cond.s5.profiles``), and
    each truth of its own stream, so the result does not depend on the process.  A profile whose rows
    ``calibration`` or the set's working file under ``root/work`` holds is read back; the others are computed,
    and the working file is written after every :data:`CHECKPOINT` computed profiles and at the end (under a
    temporary name that is then renamed), so that an interrupted call resumes.  The rows of every set are
    returned in ``context.rows`` for the calibration table.  ``designs`` (name -> ``inputs.S5Design``) replaces
    the stored designs; ``sets`` restricts the sets.
    """
    tau_lat = float(calibration.tau(TAU, RHO0, "median")["tau_lat"])
    tau_run_lat = float(calibration.tau_run(TAU_RUN)["tau_run_lat"])
    out, rows = {}, []
    for name in sets:
        design = (designs or {}).get(name)
        if design is None:
            if name == I.PRIMARY and j_star is None:
                raise ValueError("S5 runs on E1 at the provisional J*: pass j_star")
            design = I.s5_design(j_star, name, src)
        path = work_file(root, name)
        held = [c for c in [calibration] + ([C.read(path)] if path.exists() else [])
                if holds_design(c, name, design, tau_lat, tau_run_lat)]

        def save(fitted) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"_tmp.{os.getpid()}.{path.name}")
            C.write(C.Calibration(set_rows(name, design, fitted, tau_lat, tau_run_lat)), tmp)
            os.replace(tmp, path)

        fitted, unsaved = [], 0
        for p in design.profiles:
            f = next((x for x in (read_profile(c, name, p) for c in held) if x is not None), None)
            if f is None:
                f = fit_profile(name, design, p, tau_lat, tau_run_lat, sizes)
                unsaved += 1
            fitted.append(f)
            if unsaved >= CHECKPOINT:
                save(fitted)
                unsaved = 0
        if unsaved:
            save(fitted)
        rows += set_rows(name, design, fitted, tau_lat, tau_run_lat)
        out[name] = ProfileSet(name, design, tuple(fitted))
    return Context(None if j_star is None else int(j_star), tau_lat, tau_run_lat, out, rows)


# ----------------------------------------------------------------------------
# A replicate: counts
# ----------------------------------------------------------------------------


class Drawn(NamedTuple):
    """The simulated counts of a replicate: ``ya`` and ``yb`` per cell (float), ``present`` per label block (False
    for a block that never passed the detection rule), ``redraws`` (block redraws) and ``shifted`` (the state
    with the latent effect, -1 outside the alt arm)."""
    ya: np.ndarray
    yb: np.ndarray
    present: np.ndarray
    redraws: int
    shifted: int


def _passes(y: np.ndarray, start: np.ndarray, n: np.ndarray) -> np.ndarray:
    """``shared.block_gene_detection`` for both genes in each block of the cells ``y`` (2, cells)."""
    nonzero = np.add.reduceat((y > 0).astype(np.int64), start, axis=1)
    return ((nonzero >= S.DETECTION["min_nonzero"]) & (nonzero >= S.DETECTION["min_fraction"] * n)).all(axis=0)


def draw(cell, r: int, st: Static, f: Fitted, tau_lat: float, tau_run_lat: float) -> Drawn:
    """The counts of replicate ``r`` of an arm on the design of one profile, from the stream ``cell.label(r)``;
    the shifted state of the alt arm from ``cell.stream(r, 'alt')``."""
    rng = common.rng(cell.label(r))
    shift, shifted = np.zeros(st.K), -1
    if cell.value("arm") == "alt":
        shifted = int(common.rng(cell.stream(r, "alt")).integers(0, st.K))
        shift[shifted] = DELTA_ALT
    alpha = G.SD_ALPHA * rng.standard_normal((st.n_donor_codes, 2))
    b, u = rng.standard_normal(st.n_donor_codes), rng.standard_normal(st.n_ds)
    g, h = rng.standard_normal(st.n_units), rng.standard_normal(st.n_runs)
    t = math.atanh(RHO0) + shift[st.unit_state] + tau_lat * (b[st.unit_donor] + u[st.unit_ds] + g) / G.SQRT2
    rho = np.tanh(t[st.cell_unit] + tau_run_lat * h[st.cell_run])
    rest = np.sqrt(1.0 - rho * rho)
    level = st.log_raw + f.m[st.cell_state].T + alpha[st.cell_donor].T          # (2, cells)
    sig = f.sigma[st.cell_state].T

    def fill(cells) -> np.ndarray:
        eps = rng.standard_normal((2, len(rho[cells])))
        eps[1] = rho[cells] * eps[0] + rest[cells] * eps[1]
        return rng.poisson(np.exp(level[:, cells] + sig[:, cells] * eps))

    n = np.diff(st.block_ptr)
    y = fill(slice(None)).astype(float)
    failed = np.flatnonzero(~_passes(y, st.block_ptr[:-1], n))
    redraws = 0
    for _ in range(G.MAX_REDRAWS):
        if not len(failed):
            break
        redraws += len(failed)
        cells = np.concatenate([np.arange(st.block_ptr[i], st.block_ptr[i + 1]) for i in failed])
        new = fill(cells)
        y[:, cells] = new
        failed = failed[~_passes(new, I._ptr(n[failed])[:-1], n[failed])]
    present = np.ones(st.n_blocks, dtype=bool)
    present[failed] = False
    return Drawn(np.ascontiguousarray(y[0]), np.ascontiguousarray(y[1]), present, redraws, shifted)


# ----------------------------------------------------------------------------
# A replicate: analysis
# ----------------------------------------------------------------------------


def block_values(cell, r: int, st: Static, drawn: Drawn, do_l: bool = True) -> np.ndarray:
    """The rows of ``unit.pair_z`` of every label block: array (blocks, 3, 6), scales O, D (not computed) and L.
    The jackknife allocations are drawn in block order on the stream ``jk`` of the replicate; a block that is
    absent is undefined."""
    out = np.full((st.n_blocks, 3, 6), np.nan)
    out[:, :, U.ELIGIBLE:U.FLAGGED + 1] = 0.0
    rng = common.rng(cell.stream(r, "jk"))
    ptr = st.block_ptr
    for i in np.flatnonzero(drawn.present):
        sl = slice(ptr[i], ptr[i + 1])
        groups = U.jackknife_groups(int(ptr[i + 1] - ptr[i]), rng)
        out[i] = U.pair_z(drawn.ya[sl], drawn.yb[sl], st.lib_dx[sl], groups, None, None, st.lib_raw[sl], False, do_l)
    return out


def combine(st: Static, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(zeta_jk, v_jk)`` of every donor-state from the block rows of one scale (blocks, 6): the unit statistic
    of ``cond.unit_statistic`` over the eligible label blocks of each unit (QC-cell weights) and the donor-state
    value of ``cond.donor_state_value`` over the donor's units of the state (equal weights)."""
    z, v, ok = values[:, U.Z], values[:, U.V], values[:, U.ELIGIBLE] > 0
    zeta_u, v_u = np.full(st.n_units, np.nan), np.full(st.n_units, np.nan)
    one = st.unit_blocks == 1
    b = st.unit_first[one]
    zeta_u[one], v_u[one] = U.unit_statistic(z[None, b], v[None, b], np.ones(1), eligible=ok[None, b])
    for i in np.flatnonzero(~one):
        sl = slice(st.unit_first[i], st.unit_first[i] + st.unit_blocks[i])
        zeta_u[i], v_u[i] = U.unit_statistic(z[sl], v[sl], st.block_n_qc[sl], eligible=ok[sl])
    zeta, var = np.full(st.n_ds, np.nan), np.full(st.n_ds, np.nan)
    one = st.ds_units == 1
    first = st.ds_first[one]
    zeta[one], var[one] = U.donor_state_value(zeta_u[None, first], v_u[None, first])
    for i in np.flatnonzero(~one):
        sl = slice(st.ds_first[i], st.ds_first[i] + st.ds_units[i])
        zeta[i], var[i] = U.donor_state_value(zeta_u[sl], v_u[sl])
    return zeta, var


def scale_fit(st: Static, zeta: np.ndarray, v: np.ndarray, min_donors: int) -> R.Scale:
    """Stage 2 of one scale: a state enters with at least ``min_donors`` donors that have a value
    (``cond.eligibility``); no fit with fewer than two such states."""
    has = ~np.isnan(zeta)
    donors = np.bincount(st.ds_state[has], minlength=st.K)
    states = donors >= min_donors
    rows = has & states[st.ds_state]
    fit = stage2.fit(zeta[rows], v[rows], st.ds_state[rows], st.ds_donor[rows]) if states.sum() >= 2 else None
    return R.Scale(zeta, v, rows, donors, states, fit)


def _shifted(k: int, shifted: int, states) -> int:
    """1 when the contrast of state ``k`` is that of the state with the latent effect; the single test of two
    states is the first one's, and it is that test when either of the two carries the effect."""
    return int(k == shifted or (len(states) == 2 and k == states[0] and shifted == states[1]))


def true_contrasts(mu: np.ndarray, states: np.ndarray) -> np.ndarray:
    """The true contrasts among the states ``states`` of a fit: each against the unweighted mean of the others."""
    return T.contrast_matrix(len(states)) @ np.asarray(mu, dtype=float)[states]


def m2_rows(base: dict, sc: R.Scale, st: Static, f: Fitted, scale: str, shifted: int = -1) -> list[dict]:
    """The rows of M2 on one scale (``replicate.m2_records``) with what the plasmode adds: the true contrast of
    each state among the states of the fit, whether its 95% interval covers it, which contrasts count (the two of
    a fit with two states once), and the test of the HTZ region against the true contrasts."""
    rows = R.m2_records(base, sc, st.n_units, tested=tuple(range(st.K)))
    fit = sc.fit
    states = np.zeros(0, dtype=np.int64) if fit is None else np.asarray(fit.states)
    delta0 = true_contrasts(f.mu[scale], states) if len(states) else np.zeros(0)
    for k in range(st.K):
        row = rows[1 + k]
        pos = int(np.searchsorted(states, k))
        in_fit = pos < len(states) and states[pos] == k
        row |= {"state_code": int(st.state_code[k]), "n_donors": int(st.n_donors[k]),
                "counted": int(in_fit and (len(states) > 2 or pos == 0)),
                "shifted": _shifted(k, shifted, states if in_fit else ())}
        if in_fit:
            row["true_delta"] = float(delta0[pos])
            if math.isfinite(delta0[pos]) and math.isfinite(row.get("lo", math.nan)):
                row["covered"] = int(row["lo"] <= delta0[pos] <= row["hi"])
    if fit is not None and fit.ok and np.all(np.isfinite(delta0)):
        region = stage2.omnibus(fit, delta0)
        if math.isfinite(region.p):
            rows[-1] |= {"p_region": region.p, "noncoverage": int(region.p < ALPHA)}
    return rows


def state_cells(st: Static, drawn: Drawn) -> tuple[list[int], list[N.Cells]]:
    """The pooled simulated cells of each state that has any: its codes and its cells (decontX library, donor and
    unit of each cell), without the cells of an absent block."""
    codes, cells = [], []
    whole = bool(drawn.present.all())
    for k in range(st.K):
        sl = slice(st.state_ptr[k], st.state_ptr[k + 1])
        keep = slice(None) if whole else drawn.present[st.cell_block[sl]]
        if not whole and not keep.any():
            continue
        codes.append(k)
        cells.append(N.Cells(drawn.ya[sl][keep], drawn.yb[sl][keep], st.lib_dx[sl][keep],
                             donor=st.cell_donor[sl][keep], unit=st.cell_unit[sl][keep]))
    return codes, cells


def naive_rows(methods, pooled: tuple, st: Static, f: Fitted, extra: dict, shifted: int = -1) -> list[dict]:
    """The rows of M0 and M0b (those of ``methods``) for every state, at the unadjusted level alpha, from one pass
    over the pooled cells: M0 compares a state with the profile's simulated cells of its other eligible states."""
    codes, cells = pooled
    pools = N.pool_statistics(cells) if len(codes) >= 2 else None
    delta0 = true_contrasts(f.mu["O"], np.array(codes, dtype=np.int64)) if len(codes) >= 2 else None
    out = []
    for method in methods:
        test = None if pools is None else N.m0(pools) if method == "M0" else N.m0b(pools)
        for k in range(st.K):
            rec = {"method": method, "scale": "O", "analysis": "", "unit": R.state_unit(k),
                   "state_code": int(st.state_code[k]), "n_donors": int(st.n_donors[k]), "counted": 0,
                   "shifted": _shifted(k, shifted, codes if k in codes else ())} | extra
            if test is None or k not in codes:
                out.append(rec | {"status": UNTESTABLE})
                continue
            i = codes.index(k)
            rec |= {"estimate": float(test.estimate[i]), "se": float(test.se[i]), "true_delta": float(delta0[i]),
                    "counted": int(len(codes) > 2 or i == 0)}
            if test.tested[i]:
                rec |= {"status": DECIDED, "decision": int(test.reject[i]), "p_value": float(test.p[i])}
            else:
                rec["status"] = UNTESTABLE if method == "M0" and pools.n[i] < N.M0_MIN_CELLS else R.NO_POOLED
            out.append(rec)
    return out


def replication_rows(base: dict, pooled: tuple, st: Static, f: Fitted) -> list[dict]:
    """The donor-replication count of ``cond.lung`` on the simulated cells: one row per state, ``decision`` 1 when
    its per-donor cell-level contrast has one sign and is significant in at least 3 donors."""
    codes, cells = pooled
    rep = N.donor_replication(cells) if len(codes) >= 2 else None
    delta0 = true_contrasts(f.mu["O"], np.array(codes, dtype=np.int64)) if len(codes) >= 2 else None
    out = []
    for k in range(st.K):
        rec = base | {"unit": R.state_unit(k), "state_code": int(st.state_code[k]), "n_donors": int(st.n_donors[k]),
                      "counted": 1}
        if rep is None or k not in codes:
            out.append(rec | {"status": UNTESTABLE})
            continue
        i = codes.index(k)
        out.append(rec | {"status": DECIDED, "decision": int(rep.replicated[i]), "n_pos": int(rep.n_pos[i]),
                          "n_neg": int(rep.n_neg[i]), "true_delta": float(delta0[i])})
    return out


def analyse(cell, r: int, st: Static, f: Fitted, drawn: Drawn, min_donors: int) -> list[dict]:
    """The record rows of one replicate: every row of ``cell.rows_at(r)`` on the simulated counts ``drawn`` of
    the profile, analysed as the application analyses a pair (module docstring)."""
    plan = cell.rows_at(r)
    methods = [row.method for row in plan]
    extra = {"profile": f.profile_id, "k_e": st.K}
    out = [{"method": R.DATASET, "unit": "", "scale": "", "analysis": "", "status": DECIDED,
            "n_blocks": st.n_blocks, "n_units": st.n_units, "n_cells": st.n_cells, "redraws": drawn.redraws,
            "absent": int((~drawn.present).sum()), "shifted": drawn.shifted + 1} | extra]
    if not plan:
        return out
    values = block_values(cell, r, st, drawn, do_l="M2-L" in methods)
    fits: dict[str, R.Scale] = {}

    def scale(s: str) -> R.Scale:
        if s not in fits:
            fits[s] = scale_fit(st, *combine(st, values[:, U.KERNEL_SCALES.index(s)]), min_donors)
        return fits[s]

    pooled = state_cells(st, drawn) if {"M0", "M0b", D.REPLICATION} & set(methods) else None
    naive = [m for m in methods if m in ("M0", "M0b")]
    if naive:
        out += naive_rows(naive, pooled, st, f, extra, drawn.shifted)
    for row in plan:
        base = {"method": row.method, "scale": row.scale, "analysis": ""} | extra
        if row.method in ("M2-O", "M2-L"):
            out += m2_rows(base, scale(row.scale), st, f, row.scale, drawn.shifted)
        elif row.method == "CWB":
            fit = scale("O").fit
            out.append(base | {"unit": R.OMNIBUS} | ({"status": UNTESTABLE} if fit is None else R.result_record(
                CMP.cwb(fit, common.rng(cell.stream(r, "cwb"))))))
        elif row.method == "memento":
            sl = slice(0, st.state_ptr[min(2, st.K)])               # the cells of the first two states
            keep = drawn.present[st.cell_block[sl]]
            ya, yb = drawn.ya[sl][keep], drawn.yb[sl][keep]
            other = np.maximum(st.lib_raw[sl][keep] - ya - yb, 0.0)
            res = CMP.memento_test(np.column_stack([ya, yb, other]), st.cell_state[sl][keep],
                                   st.cell_donor[sl][keep], 0, 1, cell.stream(r, "memento"))
            out.append(base | {"unit": R.PAIR, "size_genes": res.info.get("size_genes", R.MEMENTO_SIZE_GENES)}
                       | R.result_record(res))
        elif row.method == D.REPLICATION:
            out += replication_rows(base, pooled, st, f)
        elif row.method not in ("M0", "M0b"):
            raise ValueError(f"no analysis for the design row {row.method!r} of S5")
    return out


def replicate(cell, r: int, context: Context) -> list[dict]:
    """Replicate ``r`` of an arm of S5: the profile r mod the number of profiles of the arm's set, its simulated
    counts and the record rows of its analysis."""
    if cell.scenario != SCENARIO:
        raise ValueError(f"not a cell of S5: {cell.scenario} {cell.cell_id}")
    ps = context.sets[SETS[cell.value("arm")]]
    i = int(r) % len(ps.fitted)
    st, f = ps.static(i), ps.fitted[i]
    rows = analyse(cell, int(r), st, f, draw(cell, int(r), st, f, context.tau_lat, context.tau_run_lat), ps.j)
    for row in rows:
        row["replicate"] = int(r)
    return rows


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------


def _store(root, cell) -> Store:
    """The record store of a cell.  ``root`` is the folder of the C1 simulation outputs (``<OUT>/sim/cond``); the
    store adds the component folder itself."""
    return Store(Path(root).parent, cell.stem)


def stored(cell, root) -> int:
    """The number of replicates r < R of a cell that its store holds."""
    done = _store(root, cell).done()
    return sum(1 for r in range(cell.R) if r in done)


def _num(frame: pd.DataFrame, column: str) -> np.ndarray:
    return TB._num(frame, column)


def _flags(sub: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(decided, untestable, failed)`` of record rows by their status."""
    status = sub["status"].astype(object).to_numpy()
    decided, untestable = status == DECIDED, status == UNTESTABLE
    return decided, untestable, ~(decided | untestable)


def pooled_frame(cell, records: pd.DataFrame) -> pd.DataFrame:
    """The companion table of the null arm: per replicate r < R, with its profile id, the number m_r of testable
    M2-O contrasts (df >= 4; the two of a fit with two states once), the number x_r of them whose 95% interval
    excludes the true contrast, the number with a rejection against 0, and for the HTZ omnibus its testable flag
    and the indicator that its region excludes the true contrasts.  A replicate whose analysis failed (a failed
    fit, or a testable test without a statistic) counts as an event (``cond.fdr_claim_rule``): ``status`` holds the
    failure reason, each of its testable contrasts counts as not covered and as a rejection, and its region, when
    testable, as not covering; the contrasts and the region of a failed fit all count as testable."""
    row = cell.row("M2-O", "O")
    rec = records[(records["method"] == "M2-O") & (records["replicate"] < row.n)]
    states = rec[rec["unit"].astype(str).str.startswith("state ") & (_num(rec, "counted") == 1)]
    decided, untestable, failed = _flags(states)
    per = pd.DataFrame({"replicate": states["replicate"].to_numpy(), "m_r": ~untestable,
                        "x_r": (decided & (_num(states, "covered") == 0)) | failed,
                        "rejections_0": (decided & (_num(states, "decision") == 1)) | failed})
    per = per.groupby("replicate").sum()
    omnibus = rec[rec["unit"] == R.OMNIBUS].set_index("replicate")
    decided, untestable, failed = _flags(omnibus)
    out = pd.DataFrame({"replicate": omnibus.index.to_numpy(), "profile": omnibus["profile"].astype(str).to_numpy(),
                        "htz_testable": (~untestable).astype(np.int64),
                        "htz_noncoverage": ((decided & (_num(omnibus, "noncoverage") == 1)) | failed)
                        .astype(np.int64)})
    for c in ("m_r", "x_r", "rejections_0"):
        out[c] = per[c].reindex(out["replicate"]).fillna(0).to_numpy(np.int64)
    bad = pd.concat([states.loc[_flags(states)[2], ["replicate", "status"]],
                     omnibus.reset_index().loc[failed, ["replicate", "status"]]])
    reason = bad.drop_duplicates("replicate").set_index("replicate")["status"].astype(str)
    out["status"] = reason.reindex(out["replicate"]).fillna(DECIDED).to_numpy()
    bad = (out["status"] != DECIDED).to_numpy()
    for c in ("x_r", "rejections_0"):
        out[c] = np.where(bad, out["m_r"], out[c])
    out["htz_noncoverage"] = np.where(bad, out["htz_testable"], out["htz_noncoverage"])
    out["cell_id"], out["method"] = cell.cell_id, "M2-O"
    if len(out) != row.n:
        raise ValueError(f"{cell.cell_id}: the M2-O records do not hold one omnibus row per replicate")
    return out[POOLED_COLUMNS].sort_values(["replicate", "method"], kind="stable", ignore_index=True)


def cluster_rate(profile, test, event, label: str | None = None) -> dict:
    """A rate pooled over tests with the profile as the cluster (``shared.mc_interval``, named exception): the
    tests ``test`` and the events ``event`` among them (bool arrays over record rows) are summed per profile, the
    interval is Korn-Graubard over the profiles and the bootstrap, on the stream ``label``, resamples them."""
    test, event = np.asarray(test, dtype=bool), np.asarray(event, dtype=bool) & np.asarray(test, dtype=bool)
    by = pd.DataFrame({"p": np.asarray(profile, dtype=object), "x": event, "m": test}).groupby("p").sum()
    x, m = by["x"].to_numpy(np.int64), by["m"].to_numpy(np.int64)
    kg = intervals.korn_graubard(x, m)
    out = {"n_tests": kg.n_tests, "clusters": kg.clusters, "n": kg.n_tests, "x": kg.events,
           "rate": math.nan if kg.rate is None else kg.rate, "lo": kg.lower if kg.has_interval else math.nan,
           "hi": kg.upper if kg.has_interval else math.nan,
           "design_effect": math.nan if kg.design_effect is None else kg.design_effect}
    if label is not None and kg.n_tests:
        out["boot_lo"], out["boot_hi"] = summary.bootstrap_interval(np.column_stack([x, m]), summary.ratio_of_sums,
                                                                    label)
    return out


class _Spec(NamedTuple):
    """A row family of the summary table: its name after the method, the unit kind of its records ('state',
    'omnibus' or 'pair'), the event of a decided row, how a failure counts and the kind of its label."""
    name: str
    unit: str
    event: str
    failures: str = "excluded"
    label: str = TB.ARTEFACT


def _specs(method: str, arm: str) -> list[_Spec]:
    if method.startswith("M2-"):
        ruled = "event" if (method, arm) == ("M2-O", "null") else "excluded"
        out = [_Spec("contrast t", "state", "decision"), _Spec("TREAT", "state", "treat"),
               _Spec("omnibus", "omnibus", "decision")]
        if arm != "alt":                                # the truths are those of a constant latent correlation
            out += [_Spec("contrast CI", "state", "noncover", ruled, "coverage"),
                    _Spec("omnibus region", "omnibus", "noncoverage", ruled, "coverage")]
        return out
    if method == D.REPLICATION:
        return [_Spec("", "state", "decision", label="")]
    return [_Spec("", "state" if method in ("M0", "M0b") else "omnibus" if method == "CWB" else "pair", "decision")]


def _role(row, spec: _Spec) -> str:
    """The role that ``cond.fdr_claim_rule`` gives a row family: the pooled non-coverage of the contrast interval
    is its named row, the non-coverage of the HTZ region its veto row."""
    want = {"contrast CI": "named", "omnibus region": "veto"}.get(spec.name)
    return ";".join(f"{x.rule}:{x.role}" for x in row.roles if x.role == want)


def _event(sub: pd.DataFrame, what: str) -> np.ndarray:
    if what == "treat":
        return _num(sub, "p_treat") < ALPHA
    if what == "noncover":
        return _num(sub, "covered") == 0
    return _num(sub, what) == 1


def summarise(cell, records: pd.DataFrame, ps: ProfileSet, context: Context) -> list[dict]:
    """The rows of the summary table of one complete arm: per design row and test, the rate pooled over the
    profiles (rejections against 0, TREAT, non-coverage of the true contrasts, the omnibus, the replication
    count), overall, by donor-count band of the edge-state and by K_e class; in the alt arm for the shifted state
    and for the other states."""
    arm = cell.value("arm")
    bands = donor_bands(ps.j)
    data = records[records["method"] == R.DATASET]
    shared = {"scenario": SCENARIO, "cell_id": cell.cell_id, "j": ps.j, "n_profiles": len(ps.fitted), "tau": TAU,
              "tau_lat": context.tau_lat, "tau_run": TAU_RUN, "tau_run_lat": context.tau_run_lat,
              "sigma_bounds": sum(int(np.count_nonzero(f.bound)) for f in ps.fitted),
              "mean_x_real": float(np.mean([f.mean_x_real.mean() for f in ps.fitted])),
              "mean_x_sim": float(np.mean([f.mean_x_sim.mean() for f in ps.fitted])),
              "redraws": int(_num(data, "redraws").sum()), "absent": int(_num(data, "absent").sum())}
    out = []
    for row in cell.rows:
        rec = records[(records["method"] == row.method) & (records["scale"] == row.scale)
                      & (records["replicate"] < row.n)]
        unit = rec["unit"].astype(str)
        kinds = {"state": rec[unit.str.startswith("state ") & (_num(rec, "counted") == 1)],
                 "omnibus": rec[unit == R.OMNIBUS], "pair": rec[unit == R.PAIR]}
        bad = np.concatenate([x["replicate"].to_numpy()[_flags(x)[2]] for x in (kinds["state"], kinds["omnibus"])])
        for spec in _specs(row.method, arm):
            sub = kinds[spec.unit]
            decided, untestable, failed = _flags(sub)
            test, event = decided, decided & _event(sub, spec.event)
            if spec.failures == "event":                # every testable test of a failed replicate is an event
                test, event = ~untestable, event | np.isin(sub["replicate"].to_numpy(), bad)
            if spec.label == "coverage":                # a decided test without a truth on the scale is left out
                known = _num(sub, "covered" if spec.event == "noncover" else spec.event)
                test = test & (np.isfinite(known) | ~decided)
            klass = np.array([k_class(int(k)) for k in _num(sub, "k_e")], dtype=object)
            band = band_index(_num(sub, "n_donors"), bands) if spec.unit == "state" else None
            sets = [("all", np.ones(len(sub), dtype=bool))]
            if arm == "alt" and spec.unit == "state":
                on = _num(sub, "shifted") == 1
                sets = [("shifted", on), ("other", ~on)]
            parts = [(name, "all", "all", mask) for name, mask in sets]
            name, mask = sets[0]                        # bands and classes: every state, or the shifted state
            if band is not None:
                parts += [(name, b, "all", mask & (band == i)) for i, (b, _, _) in enumerate(bands)]
            parts += [(name, "all", k, mask & (klass == k)) for k, _, _ in K_CLASSES]
            method = f"{row.method} {spec.name}".strip()
            for state_set, band_name, k_name, mask in parts:
                if not (mask & test).any() and (band_name, k_name) != ("all", "all"):
                    continue                            # an empty band or class is left out
                token = (method.replace(" ", "_"), state_set, f"band={band_name}", f"K={k_name}")
                rate = cluster_rate(sub["profile"].astype(str).to_numpy()[mask], test[mask], event[mask],
                                    cell.mcboot("plasmode", *token))
                reps = sub["replicate"].to_numpy()
                n_decided = int(len(np.unique(reps[mask & test])))
                new = shared | {
                    "method": method, "scale": row.scale, "unit": spec.unit, "class": row.cls, "state_set": state_set,
                    "band": band_name, "k_class": k_name, "R": row.n, "n_decided": n_decided,
                    "n_untestable": row.n - n_decided, "n_failed": int((failed & mask).sum()),
                    "n_events": int((decided & _event(sub, spec.event) & mask).sum()), "failures": spec.failures,
                    "role": _role(row, spec) if (band_name, k_name) == ("all", "all") else "", "label_kind": "",
                    "label": ""} | rate
                if spec.label == TB.ARTEFACT and arm == "null":
                    new |= {"label_kind": "band", "label": summary.band_label(rate["lo"], rate["hi"])}
                elif spec.label == "coverage":
                    wording = summary.coverage_label(rate["lo"], rate["hi"], "non_coverage")
                    new |= {"label_kind": "coverage", "label": summary.class_wording(wording, row.cls, n_decided)}
                if spec.unit == "state":
                    used = mask & test
                    truth, est = _num(sub, "true_delta")[used], _num(sub, "estimate")[used]
                    if len(truth) and np.isfinite(truth).any():
                        new |= {"true_delta": float(np.nanmean(truth)),
                                "true_abs_delta_median": float(np.nanmedian(np.abs(truth)))}
                    if spec.name == "contrast t" and np.isfinite(est).any():
                        new |= {"estimate_mean": float(np.nanmean(est)), "se_mean": float(np.nanmean(
                            _num(sub, "se")[used]))}
                        if np.isfinite(est - truth).any():
                            new["bias_delta"] = float(np.nanmean(est - truth))
                out.append(new)
    return out


def switch_rows(cell, pooled: pd.DataFrame) -> list[dict]:
    """The count rows of ``sim.switch_register`` entry 3 that the null arm gives, from its companion table: the
    pooled non-coverage of the M2-O contrast interval (role named: ``n_decided`` replicates with m_r >= 1,
    ``n_tests`` = sum m_r, ``n_failed`` the tests of failed replicates, ``n_events`` = sum x_r over the others) and
    the non-coverage of the HTZ region over its testable replicates (role veto)."""
    R_, failed = len(pooled), (pooled["status"] != DECIDED).to_numpy()
    m, x = pooled["m_r"].to_numpy(), pooled["x_r"].to_numpy()
    ht, hx = pooled["htz_testable"].to_numpy() == 1, pooled["htz_noncoverage"].to_numpy() == 1
    base = {"entry": ENTRY, "rule": D.FDR_CLAIM, "cell_id": cell.cell_id, "method": "M2-O", "R": R_,
            "replicates": f"0-{R_ - 1}"}
    return [base | {"role": "named", "candidate": "", "decision": "non-coverage", "n_decided": int((m >= 1).sum()),
                    "n_untestable": int((m < 1).sum()), "n_failed": int(m[failed].sum()),
                    "n_events": int(x[~failed].sum()), "n_tests": int(m.sum())},
            base | {"role": "veto", "candidate": "point_null", "decision": "region non-coverage",
                    "n_decided": int(ht.sum()), "n_untestable": int((~ht).sum()), "n_failed": int((ht & failed).sum()),
                    "n_events": int((ht & hx & ~failed).sum()), "n_tests": int(ht.sum())}]


def _frame(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=columns)
    for c in INTEGERS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").round().astype("Int64")
    return out


def tables(cells, root, context: Context) -> dict[str, pd.DataFrame]:
    """The tables of S5 from the stored records of its arms under ``root``: ``sim_cond_plasmode`` (one row per
    arm, method, scale, donor-count band and K_e class), the companion table ``sim_cond_s5_pooled`` of the null
    arm, sorted by replicate and method, and under ``switch_inputs`` the count rows of ``sim.switch_register``
    entry 3.  An arm whose replicates are not all stored is left out and named in ``context.skipped`` and in the
    ``skipped`` entry of every frame's ``attrs``."""
    cells = [c for c in cells if c.scenario == SCENARIO]
    counts = [(c, stored(c, root)) for c in cells]
    skipped = [(c.stem, n, c.R) for c, n in counts if n != c.R]
    rows, switch = [], []
    pooled = pd.DataFrame(columns=POOLED_COLUMNS)
    for cell in (c for c, n in counts if n == c.R):
        records = _store(root, cell).read()
        records = records[records["replicate"] < cell.R]
        rows += summarise(cell, records, context.sets[SETS[cell.value("arm")]], context)
        if cell.value("arm") == "null":
            pooled = pooled_frame(cell, records)
            switch = switch_rows(cell, pooled)
    out = {TABLE: _frame(rows, COLUMNS), COMPANION: pooled, SWITCH: _frame(switch, SWITCH_COLUMNS)}
    context.skipped[:] = skipped
    for frame in out.values():
        frame.attrs["skipped"] = list(skipped)
    return out
