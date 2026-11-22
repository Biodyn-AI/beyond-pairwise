"""Data generator of the C1 simulation study: the cell-level scenarios, and large units on common random numbers.

One replicate dataset holds the counts of one TF-target pair (a, b) in the cells of J donors per state and K = 4
states.  :func:`draw` gives the dataset of replicate r of a design cell from the stream ``cell.label(r)``; the
analysis code of ``sagmb.cond`` reads its units as it reads the label blocks of the application.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``sim.cond_generator``: each state is observed in exactly J donors drawn without replacement from a pool of
  D = ceil(J / 0.7) donors; one unit per donor-state; cells per unit n = min(``shared.block_cap``,
  max(``shared.block_min_cells``, round(nbar x LogNormal(0, 0.5)))); per cell a depth s_i with
  log s_i = log S + eta_j + N(0, sd_lib^2), eta_j ~ N(0, sd_eta^2); latent log-rates
  L_ig = m_gk + alpha_jg + sigma_g eps_ig, alpha_jg ~ N(0, 0.3^2), (eps_ia, eps_ib) bivariate standard normal with
  correlation rho_jk = tanh(atanh(rho_k) + b_j + u_jk), b_j and u_jk ~ N(0, tau_lat^2 / 2); counts
  Y_ig ~ Poisson(s_i exp(L_ig)); rest of the library Z_i ~ Poisson(s_i), lib_nondom = Y_ia + Y_ib + Z_i; raw counts
  equal the decontX counts; a unit that fails ``shared.block_gene_detection`` for a gene of the pair is redrawn from
  the continuing data stream, at most 1,000 times (counted), and a donor-state that never passes is absent (counted).
* The scenario keys, each of which changes one thing: ``sim.cond_s0`` (identical states), ``sim.cond_s1`` (state 1
  differs in the TF detection, the depth, the library spread or the latent sigma), ``sim.cond_s2`` (both log-means
  raised in state 1), ``sim.cond_s2b`` (state 1 a mixture of two sub-states with donor-specific shares),
  ``sim.cond_s3`` (a latent effect in state 1, in every donor or in a random half of them, stream
  ``<data stream>.half``), ``sim.cond_s6`` (200 genes: the pair, 48 markers, 150 background genes),
  ``sim.cond_compositional`` (a dominant share f_i and lib_all = lib_nondom / (1 - f_i)), ``sim.cond_run`` (two 10X
  runs per unit with run effects), ``sim.cond_misspec`` (zero-inflated counts; gamma latent rates on a Gaussian
  copula) and ``sim.cond_dvar`` (one block per replicate).
* ``sim.streams``: every draw comes from ``common.rng(label)``; the dataset of a replicate from its dataset label.
* ``sim.cond_taucal`` and ``sim.cond_truth``, for the large units of the calibration and of the truths: the donor
  effects, the cell-level normals and libraries and the uniforms of inverse-CDF Poisson draws are drawn once on
  a stream, and a unit is a deterministic function of its parameters (:func:`crn_donor`, :func:`crn_cells`,
  :func:`crn_counts`, :func:`poisson_ppf`).

The parameters of a cell (:class:`Params`) come from ``calibrate.params``; this module solves nothing.

Order of the draws of a dataset on its stream: the J donors of each state (states in order); the donor effects of
every pool donor (alpha, eta, b), the donor-state effects u and the unit sizes of every (donor, state); the sub-state
shares of the pool donors (S2b); the run shares, run effects and run mean shifts (run arm); then the cells of all
units at once, units sorted by donor and then by state (depth noise, latent normals, sub-states, counts, zero
inflation, rest of the library, dominant share); then, round by round, the cells of the units that failed the
detection rule.

Readings, where the texts are silent: a redrawn unit keeps its donor, state, size and effects, and only its cells
are drawn again; 0.5 is the standard deviation of the log of the unit size; in S2b sub-state 1 has the calibrated
log-means and sub-state 2 has both raised, and each cell of a state-1 unit is in sub-state 2 with probability pi_j;
in the run arm the larger run takes round-half-up(share x n) cells and is run 0, the share is drawn uniformly from
the empirical values, and each run and gene has its own mean shift; lib_all is a real number and no dominant count is
drawn; the S6 library is the sum of the 200 gene counts and Z, and each of its genes has its own donor effect; the
block of D-var has no donor effect (alpha = 0, eta = 0) and its latent correlation is the stated rho.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy import special

from sagmb import common
from sagmb.cond import stats as S
from sagmb.cond import unit as U

K_STATES = 4
SD_ALPHA = 0.3                  # SD of the donor effect alpha_jg on a log-mean
SD_LOG_N = 0.5                  # SD of the log of the unit size
MAX_REDRAWS = 1000              # redraws of a unit that fails the detection rule
SD_RUN_SHIFT = 0.1              # SD of a run mean shift of a log-rate (run arm)
ZERO_P = 0.2                    # probability of a structural zero (zero-inflated arm)
S6_GENES, S6_MARKERS, S6_MARKER_SHIFT = 200, 12, 1.0      # genes; markers per true state; their log-mean shift
BLOCK_CAP = int(common.PRESPECIFIED["shared"]["block_cap"])
BLOCK_MIN = int(common.PRESPECIFIED["shared"]["block_min_cells"])
SQRT2 = math.sqrt(2.0)
SEQ_MAX = 30.0                  # Poisson means up to this take the sequential inverse CDF
N_DONOR_NORMALS = 16            # donor-level normals of a large unit: alpha (2), eta, b, u, pi, run effects (2),
#                                 run mean shifts (4), spare (4)
N_CELL_UNIFORMS = 6             # per cell: the counts of a and b, the rest, sub-state or dominant share, zeros (2)


def pool(J: int) -> int:
    """Donor pool D = ceil(J / 0.7), in integers (ceil(10 J / 7))."""
    return -(-10 * int(J) // 7)


def unit_cells(nbar: float, z) -> np.ndarray:
    """Cells per unit, n = min(cap, max(minimum, round(nbar exp(0.5 z)))), for standard normals ``z``."""
    n = np.rint(nbar * np.exp(SD_LOG_N * np.asarray(z, dtype=float)))
    return np.clip(n, BLOCK_MIN, BLOCK_CAP).astype(np.int64)


def run_split(share, n):
    """Cells of the larger run of a unit of ``n`` cells: round-half-up(share x n), at most n."""
    return np.minimum(n, np.floor(np.asarray(share) * n + 0.5).astype(np.int64))


# ----------------------------------------------------------------------------
# Parameters and containers
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Law:
    """The law of the cells of one state: what a large unit of the calibration or of the truths needs.

    ``m`` and ``sigma``: log-means and latent SDs of the pair; ``rho``: the state's latent correlation before the
    donor effects; ``S``, ``sd_lib``, ``sd_eta``: depth, within-unit and between-donor SD of the log depth;
    ``tau_lat``: SD of b + u.  Arms: ``zero_p`` (probability of a structural zero), ``gamma`` (gamma latent
    rates), ``s_pi`` and ``delta_sub`` (sub-state mixture), ``beta`` (law of the dominant share; the unit is then
    read with lib_all), ``others`` (log-means and SDs of the other genes of the library, S6) and ``run``
    (tau_run_lat, SD of the run mean shifts, the run shares).  Hashable: equal laws are computed once.
    """
    m: tuple[float, float]
    sigma: tuple[float, float]
    rho: float
    S: float
    sd_lib: float
    sd_eta: float
    tau_lat: float
    sd_alpha: float = SD_ALPHA
    zero_p: float = 0.0
    gamma: bool = False
    delta_sub: float = 0.0
    s_pi: float | None = None
    beta: tuple[float, float] | None = None
    others: tuple | None = None
    run: tuple | None = None


@dataclass(frozen=True, eq=False)
class Params:
    """What :func:`draw` needs for a design cell (``calibrate.params``).

    Per state k (rows) and gene (columns; the pair is genes 0 and 1): ``m`` log-means m_gk and ``sigma``; per
    state: ``rho`` (latent correlation rho_k), ``S`` (depth) and ``sd_lib``.  ``tau_lat``: SD of b + u.
    ``n_cells``: D-var, one block of this size without donor effects.  ``zero_p``, ``gamma``: the
    misspecification arms.  ``delta_sub``, ``s_pi``: S2b (state 1 only).  ``half_rho``: S3 half-donor arm, the
    latent correlation of state 1 in a random half of its donors.  ``beta`` (K, 2): law of the dominant share per
    state.  ``run_shares``, ``tau_run_lat``, ``sd_run_shift``: run arm.  ``markers`` (genes,): the true state of
    which a gene is a marker, -1 for the others (S6).  ``report``: the values that the tables print for the cell
    (detection pair, sigma_g, m_g, tau, tau_b, tau_lat, tau_run, tau_run,lat, latent effect).
    """
    scenario: str
    J: int
    nbar: float
    m: np.ndarray
    sigma: np.ndarray
    rho: np.ndarray
    S: np.ndarray
    sd_lib: np.ndarray
    sd_eta: float
    tau_lat: float
    sd_alpha: float = SD_ALPHA
    n_cells: int | None = None
    zero_p: float = 0.0
    gamma: bool = False
    delta_sub: float = 0.0
    s_pi: float | None = None
    half_rho: float | None = None
    beta: np.ndarray | None = None
    run_shares: np.ndarray | None = None
    tau_run_lat: float = 0.0
    sd_run_shift: float = SD_RUN_SHIFT
    markers: np.ndarray | None = None
    report: dict = field(default_factory=dict)

    @property
    def K(self) -> int:
        return int(self.m.shape[0])

    def law(self, k: int, rho: float | None = None) -> Law:
        """The law of state ``k`` (0-based), with the latent correlation ``rho`` in place of the state's own."""
        others = None
        if self.m.shape[1] > 2:
            others = (tuple(float(x) for x in self.m[k, 2:]), tuple(float(x) for x in self.sigma[k, 2:]))
        run = None
        if self.run_shares is not None:
            run = (float(self.tau_run_lat), float(self.sd_run_shift), tuple(float(x) for x in self.run_shares))
        mixed = self.s_pi is not None and k == 0
        return Law(m=(float(self.m[k, 0]), float(self.m[k, 1])),
                   sigma=(float(self.sigma[k, 0]), float(self.sigma[k, 1])),
                   rho=float(self.rho[k] if rho is None else rho), S=float(self.S[k]),
                   sd_lib=float(self.sd_lib[k]), sd_eta=float(self.sd_eta), tau_lat=float(self.tau_lat),
                   sd_alpha=float(self.sd_alpha), zero_p=float(self.zero_p), gamma=bool(self.gamma),
                   delta_sub=float(self.delta_sub) if mixed else 0.0, s_pi=float(self.s_pi) if mixed else None,
                   beta=None if self.beta is None else (float(self.beta[k, 0]), float(self.beta[k, 1])),
                   others=others, run=run)


@dataclass(frozen=True, eq=False)
class Unit:
    """One simulated unit (a donor-state with one label block).

    ``donor``: index in the donor pool; ``state``: 0-based; ``block``: its cells as a ``stats.Block`` (``counts``
    (n_genes, n_cells) with the pair as genes 0 and 1, ``lib`` = lib_nondom; raw counts equal the decontX counts).
    Per-cell arrays, None outside their scenario: ``run`` (run arm, 0 for the larger run and 1), ``lib_all``
    (compositional arm), ``substate`` (S2b, 0 or 1) and ``true_state`` (S6).
    """
    donor: int
    state: int
    block: S.Block
    run: np.ndarray | None = None
    lib_all: np.ndarray | None = None
    substate: np.ndarray | None = None
    true_state: np.ndarray | None = None


@dataclass(frozen=True, eq=False)
class Dataset:
    """A replicate dataset: ``units`` sorted by donor and then by state, the number ``K`` of states, and ``info``:
    ``pool`` (donors of the pool), ``redraws`` (unit redraws), ``absent`` (donor-states that never passed the
    detection rule) with ``absent_units`` ((donor, state) pairs), ``rho`` (the latent correlation of each unit,
    aligned with ``units``; (units, 2) in the run arm), and, in their scenarios, ``half_donors`` (S3 half-donor arm:
    the donors of state 1 that carry the effect), ``pi`` (S2b: the sub-state share of each unit, 0 outside state
    1), ``share`` (run arm: the larger run's share of each unit) and ``markers`` (S6)."""
    units: list[Unit]
    K: int
    info: dict


# ----------------------------------------------------------------------------
# Latent rates
# ----------------------------------------------------------------------------


def gamma_factor(eps, sigma) -> np.ndarray:
    """Q(Phi(eps)), Q the quantile function of the Gamma law with shape k = 1 / (exp(sigma^2) - 1) and scale
    1 / k: mean 1 and the squared coefficient of variation of the lognormal factor exp(sigma eps)
    (``sim.cond_misspec`` (b)).  The upper half is taken from the survival function, which keeps its precision."""
    eps = np.asarray(eps, dtype=float)
    k = np.broadcast_to(1.0 / np.expm1(np.square(sigma)), eps.shape)
    upper = eps > 0
    out = np.empty(eps.shape)
    out[upper] = special.gammainccinv(k[upper], special.ndtr(-eps[upper]))
    out[~upper] = special.gammaincinv(k[~upper], special.ndtr(eps[~upper]))
    return out / k


def latent_rate(log_level, sigma, eps, gamma: bool = False) -> np.ndarray:
    """The Poisson mean s exp(L) of a cell: exp(log_level + sigma eps), ``log_level`` = log s + m + alpha; in the
    gamma arm exp(log_level) Q(Phi(eps)) (:func:`gamma_factor`)."""
    if gamma:
        return np.exp(log_level) * gamma_factor(eps, sigma)
    return np.exp(log_level + sigma * eps)


# ----------------------------------------------------------------------------
# A replicate dataset
# ----------------------------------------------------------------------------


def draw(cell, r: int, params: Params) -> Dataset:
    """The dataset of replicate ``r`` of a design cell, from the stream ``cell.label(r)``.

    ``cell``: a cell of ``design.cells()`` of a cell-level scenario (S0, S1, S2, S2b, S3, S6, the compositional,
    run and misspecification arms, D-var); ``params``: its parameters.  The order of the draws is stated in the
    module docstring; a sub-stream is taken only through ``cell.stream(r, token)`` (the half-donor arm).
    """
    p = params
    if cell.scenario != p.scenario:
        raise ValueError(f"parameters of scenario {p.scenario!r} for a cell of {cell.scenario!r}")
    rng = common.rng(cell.label(r))
    n_genes, K = p.m.shape[1], p.K
    info: dict = {}
    if p.n_cells is not None:                           # D-var: one block, no donor or donor-state effect
        n_pool = 1
        donor = state = np.zeros(1, dtype=np.int64)
        alpha, log_depth, t = np.zeros((1, n_genes)), np.log(p.S[:1]), np.arctanh(p.rho[:1])
        n = np.array([p.n_cells], dtype=np.int64)
    else:
        n_pool = pool(p.J)
        member = np.zeros((n_pool, K), dtype=bool)
        for k in range(K):                              # the J donors of state k
            member[rng.permutation(n_pool)[: p.J], k] = True
        donor, state = np.nonzero(member)               # units sorted by donor, then state
        alpha = (p.sd_alpha * rng.standard_normal((n_pool, n_genes)))[donor]
        log_depth = np.log(p.S[state]) + (p.sd_eta * rng.standard_normal(n_pool))[donor]
        b, u = rng.standard_normal(n_pool), rng.standard_normal((n_pool, K))
        n = unit_cells(p.nbar, rng.standard_normal((n_pool, K)))[donor, state]
        base = p.rho[state].astype(float)
        if p.half_rho is not None:                      # a random half of state 1's donors carries the effect
            first = donor[state == 0]
            half = common.rng(cell.stream(r, "half")).permutation(len(first))[: len(first) // 2]
            info["half_donors"] = np.sort(first[half])
            base[(state == 0) & np.isin(donor, info["half_donors"])] = p.half_rho
        t = np.arctanh(base) + p.tau_lat * (b[donor] + u[donor, state]) / SQRT2
    n_units = len(donor)
    level = p.m[state] + alpha                          # (units, genes): m_gk + alpha_jg
    sigma, sd_lib = p.sigma[state], p.sd_lib[state]
    pi = n0 = h = shift = beta = None
    if p.s_pi is not None:                              # S2b: the share of sub-state 2 in state 1, per donor
        pi = np.where(state == 0, special.expit(p.s_pi * rng.standard_normal(n_pool))[donor], 0.0)
    if p.run_shares is not None:                        # run arm: share of the larger run, run effects and shifts
        share = np.asarray(p.run_shares)[rng.integers(0, len(p.run_shares), (n_pool, K))][donor, state]
        n0 = run_split(share, n)
        h = (p.tau_run_lat * rng.standard_normal((n_pool, K, 2)))[donor, state]
        shift = (p.sd_run_shift * rng.standard_normal((n_pool, K, 2, n_genes)))[donor, state]
        info["share"] = share
    if p.beta is not None:
        beta = p.beta[state]

    start = np.concatenate([[0], np.cumsum(n)])
    total = int(start[-1])
    counts, lib = np.empty((n_genes, total)), np.empty(total)
    lib_all = np.empty(total) if beta is not None else None
    substate = np.zeros(total, dtype=np.int8) if pi is not None else None
    run = np.zeros(total, dtype=np.int8) if n0 is not None else None
    min_nonzero, min_fraction = S.DETECTION["min_nonzero"], S.DETECTION["min_fraction"]

    def fill(idx: np.ndarray) -> np.ndarray:
        """Draw the cells of the units ``idx`` and return those that fail the detection rule."""
        ni = n[idx]
        off = np.concatenate([[0], np.cumsum(ni)])
        cell_unit = np.repeat(idx, ni)                  # the unit of each cell
        within = np.arange(off[-1]) - np.repeat(off[:-1], ni)
        where = slice(None) if len(idx) == n_units else start[cell_unit] + within
        logs = log_depth[cell_unit] + sd_lib[cell_unit] * rng.standard_normal(off[-1])
        eps = rng.standard_normal((n_genes, off[-1]))
        lev, tc = level[cell_unit].T, t[cell_unit]
        if n0 is not None:
            which = (within >= n0[cell_unit]).astype(np.int8)
            tc = tc + h[cell_unit, which]
            lev = lev + shift[cell_unit, which].T
            run[where] = which
        if pi is not None:
            second = rng.random(off[-1]) < pi[cell_unit]
            lev[:2] += p.delta_sub * second             # lev is a fresh array (fancy indexing above)
            substate[where] = second
        rho = np.tanh(tc)
        eps[1] = rho * eps[0] + np.sqrt(1.0 - rho * rho) * eps[1]
        y = rng.poisson(latent_rate(logs + lev, sigma[cell_unit].T, eps, p.gamma))
        if p.zero_p:
            y[:2] *= rng.random((2, off[-1])) >= p.zero_p
        rest = rng.poisson(np.exp(logs))
        counts[:, where] = y
        lib[where] = y.sum(axis=0) + rest
        if beta is not None:
            lib_all[where] = lib[where] / (1.0 - rng.beta(beta[cell_unit, 0], beta[cell_unit, 1]))
        nonzero = np.add.reduceat((y[:2] > 0).astype(np.int64), off[:-1], axis=1)
        passed = ((nonzero >= min_nonzero) & (nonzero >= min_fraction * ni)).all(axis=0)
        return idx[~passed]

    failed = fill(np.arange(n_units))
    redraws = 0
    for _ in range(MAX_REDRAWS):
        if not len(failed):
            break
        redraws += len(failed)
        failed = fill(failed)
    present = np.ones(n_units, dtype=bool)
    present[failed] = False

    def cut(a, i):
        return None if a is None else a[start[i]:start[i + 1]]

    units = []
    for i in np.flatnonzero(present):
        sl = slice(start[i], start[i + 1])
        units.append(Unit(donor=int(donor[i]), state=int(state[i]), block=S.Block(counts=counts[:, sl], lib=lib[sl]),
                          run=cut(run, i), lib_all=cut(lib_all, i), substate=cut(substate, i),
                          true_state=np.full(int(n[i]), state[i], dtype=np.int8) if p.markers is not None else None))
    rho_unit = np.tanh(t if h is None else t[:, None] + h)
    info.update(pool=n_pool, redraws=int(redraws), absent=int(len(failed)),
                absent_units=tuple((int(donor[i]), int(state[i])) for i in failed), rho=rho_unit[present])
    if pi is not None:
        info["pi"] = pi[present]
    if "share" in info:
        info["share"] = info["share"][present]
    if p.markers is not None:
        info["markers"] = p.markers
    return Dataset(units=units, K=K, info=info)


# ----------------------------------------------------------------------------
# Large units on common random numbers (tau calibration, truths)
# ----------------------------------------------------------------------------


@njit(cache=True)
def _ppf_sequential(u, mean, seq_max, out):
    """Poisson inverse CDF by summing the mass function from 0, for means up to ``seq_max``; a larger mean gets
    -1 (the caller takes the other route).  Returns the number of such entries."""
    todo = 0
    for i in range(u.shape[0]):
        lam = mean[i]
        if not lam <= seq_max:
            out[i] = -1.0
            todo += 1
            continue
        mass = np.exp(-lam)
        below = mass
        k = 0
        while below < u[i]:
            k += 1
            mass *= lam / k
            below += mass
            if k > lam and mass < 1e-18 * below:        # the tail left is below the resolution of the sum
                break
        out[i] = k
    return todo


def _ppf_search(u: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Poisson inverse CDF for any mean: a Cornish-Fisher start, then steps of 1 on the exact CDF."""
    z = special.ndtri(u)
    k = np.maximum(np.floor(mean + np.sqrt(mean) * z + (z * z - 1.0) / 6.0 + 0.5), 0.0)
    up = special.pdtr(k, mean) < u
    while up.any():
        k[up] += 1.0
        up[up] = special.pdtr(k[up], mean[up]) < u[up]
    down = k > 0
    down[down] = special.pdtr(k[down] - 1.0, mean[down]) >= u[down]
    while down.any():
        k[down] -= 1.0
        again = k[down] > 0
        again[again] = special.pdtr(k[down][again] - 1.0, mean[down][again]) >= u[down][again]
        down[down] = again
    return k


def poisson_ppf(u, mean) -> np.ndarray:
    """The smallest k with P(Poisson(mean) <= k) >= u, elementwise (float array): the inverse-CDF Poisson draw of a
    uniform ``u``, so that a count is a non-decreasing function of its mean on common random numbers."""
    u = np.ascontiguousarray(u, dtype=np.float64)
    mean = np.ascontiguousarray(np.broadcast_to(mean, u.shape), dtype=np.float64)
    out = np.empty(u.shape)
    if _ppf_sequential(u.ravel(), mean.ravel(), SEQ_MAX, out.ravel()):
        large = out < 0
        out[large] = _ppf_search(u[large], mean[large])
    return out


def crn_donor(rng: np.random.Generator, n_other: int = 0) -> tuple:
    """The donor-level draws of one donor of a large-unit stream: standard normals (alpha_a, alpha_b, eta, b, u,
    the sub-state share, two run effects, four run mean shifts, four spare), two uniforms (the run share, one
    spare) and, with ``n_other`` other genes in the library, their donor effects."""
    return (rng.standard_normal(N_DONOR_NORMALS), rng.random(2),
            rng.standard_normal(n_other) if n_other else None)


def crn_cells(rng: np.random.Generator, n: int, n_other: int = 0) -> tuple:
    """The cell-level draws of one unit of ``n`` cells: normals (eps_a, the part of eps_b independent of eps_a,
    the depth noise), uniforms (the counts of a and b, the rest of the library, the sub-state or the dominant
    share, the structural zeros of a and b) and, with ``n_other`` other genes, their latent normals."""
    return (rng.standard_normal((3, n)), rng.random((N_CELL_UNIFORMS, n)),
            rng.standard_normal((n_other, n)) if n_other else None)


def crn_counts(law: Law, donor: tuple, cells: tuple, t=None, shift=(0.0, 0.0),
               scratch: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(y_a, y_b, lib)`` of one unit under ``law``, a deterministic function of the draws ``donor`` and ``cells``.

    ``t``: atanh of the unit's latent correlation, in place of atanh(rho) + b + u of the donor draws (a second
    state of the donor, a 10X run); ``shift``: added to the two log-means (a run mean shift).  ``lib`` is
    lib_nondom, or lib_all under a law with a dominant share.  ``scratch``: a dict of one donor in which laws that
    share their depth share the rest of the library.
    """
    zd, ud, zo_donor = donor
    zc, uc, zo_cells = cells
    n = zc.shape[1]
    logs = math.log(law.S) + law.sd_eta * zd[2] + law.sd_lib * zc[2]
    if t is None:
        t = math.atanh(law.rho) + law.tau_lat * (zd[3] + zd[4]) / SQRT2
    level_a = law.m[0] + law.sd_alpha * zd[0] + shift[0]
    level_b = law.m[1] + law.sd_alpha * zd[1] + shift[1]
    if law.run is not None:                             # two runs with their effects and mean shifts
        tau_run_lat, sd_shift, shares = law.run
        share = shares[min(int(ud[0] * len(shares)), len(shares) - 1)]
        which = (np.arange(n) >= run_split(share, n)).astype(np.intp)
        t = t + tau_run_lat * zd[6:8][which]
        level_a = level_a + sd_shift * zd[8:10][which]
        level_b = level_b + sd_shift * zd[10:12][which]
    if law.s_pi is not None:                            # sub-state 2: both log-means raised
        second = law.delta_sub * (uc[3] < special.expit(law.s_pi * zd[5]))
        level_a, level_b = level_a + second, level_b + second
    rho = np.tanh(t)
    eps_b = rho * zc[0] + np.sqrt(1.0 - rho * rho) * zc[1]
    ya = poisson_ppf(uc[0], latent_rate(logs + level_a, law.sigma[0], zc[0], law.gamma))
    yb = poisson_ppf(uc[1], latent_rate(logs + level_b, law.sigma[1], eps_b, law.gamma))
    if law.zero_p:
        ya, yb = ya * (uc[4] >= law.zero_p), yb * (uc[5] >= law.zero_p)
    key = (law.S, law.sd_lib, law.sd_eta, law.others)
    rest = None if scratch is None else scratch.get(key)
    if rest is None:
        mean = np.exp(logs)
        if law.others is not None:                      # the other genes of the library: a sum of Poisson counts
            m_other, sd_other = (np.asarray(x) for x in law.others)
            core = None if scratch is None else scratch.get(("core", law.others[1], law.sd_alpha))
            if core is None:
                core = np.exp(law.sd_alpha * zo_donor[:, None] + sd_other[:, None] * zo_cells)
                if scratch is not None:
                    scratch[("core", law.others[1], law.sd_alpha)] = core
            mean = mean * (1.0 + np.exp(m_other) @ core)
        rest = poisson_ppf(uc[2], mean)
        if scratch is not None:
            scratch[key] = rest
    lib = ya + yb + rest
    if law.beta is not None:
        lib = lib / (1.0 - special.betaincinv(law.beta[0], law.beta[1], uc[3]))
    return ya, yb, lib


def unit_z(ya, yb, lib, scales=("O",)) -> np.ndarray:
    """Fisher z of one unit on each of ``scales`` (among O, D and L), NaN where it is undefined, by the compiled
    route ``unit.pair_z``.  The jackknife allocation is a fixed deal: its variance is not read here."""
    out = U.pair_z(ya, yb, lib, U.deal(len(lib)), do_d="D" in scales, do_l="L" in scales)
    return np.array([out[U.KERNEL_SCALES.index(s), U.Z] for s in scales])
