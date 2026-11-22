"""C1 comparator methods of the simulations: M1, PB1, HKSJ, the cluster wild bootstrap, M3 and the memento wrapper.

Keys followed (``PRESPECIFIED`` of ``sagmb.common``):

* ``sim.cond_methods``: M1 = cell-level permutation of the state labels over the pooled cells of two states,
  statistic z_1 - z_2, B = 199, p = (1 + b) / (B + 1); PB1 = unweighted donor-state z, ordinary least squares on
  one-hot states, CR2, Satterthwaite t; HKSJ = REML random-effects meta-analysis of the paired donor differences of
  two states with the Hartung-Knapp-Sidik-Jonkman interval and t with J' - 1 degrees of freedom; the CWB comparator
  = the CR2 Wald omnibus against a null-imposed cluster wild bootstrap (common mean, the weights and CR2 adjustment
  matrices of the fit reused, draws vectorised, Webb six-point weights with at most 16 clusters and Rademacher
  weights otherwise, B_max = 399 with Besag-Clifford stopping at h = 20 exceedances); M3 on two states with exact
  enumeration for J' <= 16 and otherwise random sign vectors with Besag-Clifford stopping (h = 20, B_max = 1,999).
* ``cond.methods_roles``: M3 = donor sign-flip test of the paired donor differences d_j = zeta_jk - zeta_jl over the
  J' donors with both states, statistic the weighted mean of d_j with fixed weights 1 / (v_jk + v_jl), two-sided,
  exact enumeration of the 2^J' sign vectors for J' <= 16 (minimum p 2^(1 - J')), else B = 9,999 random sign vectors
  with p = (1 + b) / (B + 1) (the form of the application).
* ``cond.memento`` and the decision-log row ``memento_install``: memento-de 0.1.3 as a two-group comparison of the
  pair's correlation, on raw counts, with the donor as its replicate variable in the form its documentation supports
  (groups donor x state, donor indicators as covariates), capture rate 0.25, 5,000 resamples, ``resample_rep`` not
  used, its random numbers seeded from the memento stream, a rejection at p < 0.05 with its default normal
  approximation.  On the three count columns of a single-pair simulation (gene a, gene b, the rest of the
  library) the package cannot choose the genes of its cell size factors, so the wrapper puts every column into
  them (:func:`memento_test`).
* ``shared.resampling_rules``: (ii) an exact enumeration replaces sampling when the number of distinct draws is at
  most B; (iii) Besag-Clifford sequential stopping (stop at the h = 20th exceedance, p = h / L after L draws,
  otherwise (b + 1) / (B_max + 1)); ``shared.p_value_empirical``; ``shared.alpha``.
* ``sim.cond_generator``: the draws of a method come from the sub-stream ``<data stream>.<token>`` with the tokens
  ``cwb``, ``m1``, ``m3`` and ``memento``; the caller makes that generator with ``sagmb.common.rng`` and passes it
  (:func:`memento_test` takes the label itself, because the package takes an integer seed).
* ``sim.run_rules`` (ii): the status of a result is ``'decided'``, ``'untestable'`` or the failure reason.

Inputs.  The donor-level methods (PB1, HKSJ, CWB, M3) take, for one gene pair on one scale, the donor-state values
of ``cond.donor_state_value``: one Fisher-z value ``zeta`` with its variance ``v`` per donor and state, with integer
``state`` and ``donor`` codes, as ``stage2.fit`` takes them.  M1 and memento take cells.

Results.  Every method returns a :class:`Result` and does not raise on its data.  A method that returns a decision
has status ``'decided'``; ``'untestable'`` means that the design lacks what the test needs (no donor with both
states, a state without rows or cells, a gene that memento's own filter drops), with the reason in ``note``; any
other status is the reason of a failure (a value that is not finite, a statistic that does not exist, an error
inside memento).  Misuse raises ``ValueError``: arrays of different lengths, two rows of one donor in one state, a
missing generator where draws are needed.

A decision is ``p <= alpha`` with alpha = ``shared.alpha`` (for memento ``p < alpha``, as its decision row writes
it; its p-value is continuous).  With B + 1 a multiple of 20 this loses no level to discreteness: M1 calls at
b <= 9 of 199, and a Besag-Clifford test with h = 20 calls exactly when fewer than 20 of its first 399 draws
exceed, whatever its B_max >= 399.  A draw exceeds when its statistic is at least the observed one; statistics
equal up to rounding (``TIE_TOL``, ``SIGN_TOL``) count as equal, and a resampled statistic that does not exist
counts as an exceedance.

Order of the draws (one generator per method and replicate).  M1: B successive ``rng.permutation(labels)`` of the
0/1 labels of the pooled cells, in the order the cells are passed.  CWB: one call for all B_max x J weights (row b
is draw b; columns in increasing donor code).  M3: one call for all B x J' signs (row b is draw b; columns in
increasing donor code).  The stream of a method is therefore used up to the same point whether or not it stops.
"""
from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.special import stdtr
from scipy.stats import rankdata

from sagmb.common import PRESPECIFIED, seed_for
from sagmb.cond import stage2
from sagmb.cond import stats as S

ALPHA = float(PRESPECIFIED["shared"]["alpha"])
DECIDED = "decided"            # the status words of a replicate record (sim.run_rules (ii))
UNTESTABLE = "untestable"
BAD_VALUES = "a value or a variance that is not finite or not positive"

H_STOP = 20                    # Besag-Clifford: stop at the 20th exceedance (shared.resampling_rules)
M1_B = 199                     # permutations of M1 (sim.cond_methods)
CWB_B_MAX = 399                # draws of the cluster wild bootstrap (sim.cond_methods)
CWB_WEBB_MAX = 16              # Webb six-point weights up to this number of clusters, Rademacher above
CWB_FIRST = 100                # the Wald statistics are computed for the first 100 draws, then for the rest
M3_EXACT_MAX = 16              # exact enumeration of the 2^J' sign vectors up to this J'
M3_B_MAX_SIM = 1999            # simulation form of M3 above 16 donors: Besag-Clifford with this B_max
M3_B_APP = 9999                # application form of M3 above 16 donors: this many sign vectors, no stopping
TIE_TOL = 1e-9                 # M1, CWB: a resampled statistic within this relative distance below the observed
#                                one equals it (the same labelling or weights computed along another route)
SIGN_TOL = 1e-12               # M3: the same, relative to sum_j |w_j d_j| (sums of at most a few dozen terms)
REML_TOL = 1e-12               # HKSJ: the bisection for tau^2 stops at this width, relative to mean(s) + tau^2
REML_MAX_DOUBLINGS = 200       # HKSJ: doublings of the upper bound of the bisection before it gives up
MEMENTO_CAPTURE_RATE = 0.25    # row memento_install: the documented factor of 10x 3' v3 at full saturation
MEMENTO_NUM_BOOT = 5000        # row memento_install: the default of the documented two-group test
MEMENTO_MIN_PERC_GROUP = 0.9   # the gene filter of the package's two-group wrapper (binary_test_2d)
MEMENTO_SHRINKAGE = 0.5        # the shrinkage of the size factors, the default of the package's setup_memento

# Webb (2014) six-point weights: mean 0, variance 1, each with probability 1/6
WEBB = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])


# ----------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Result:
    """What a comparator returns.

    ``status``: ``'decided'``, ``'untestable'`` (reason in ``note``) or the reason of a failure; ``reject`` is the
    decision at ``shared.alpha`` and None without one; ``p`` the p-value; ``statistic`` the test statistic (M1:
    z_k - z_l; PB1 and HKSJ: t; CWB: the CR2 Wald statistic; M3: the weighted mean difference; memento: its
    coefficient over its standard error); ``estimate``, ``se`` and ``df`` where the method has them (PB1: the
    contrast; HKSJ: the mean difference, its HKSJ standard error and J' - 1, from which the interval is
    estimate +- t_(df, 0.975) se; M3: the weighted mean difference; memento: the correlation difference and its
    bootstrap standard error).  ``n_units``: donors of the fit (PB1), clusters (CWB), donors with both states J'
    (HKSJ, M3, memento), pooled cells (M1).  ``n_draws``: resampling draws used (B, the B_stop of a stopped test,
    the number of enumerated vectors of an exact test, memento's resamples); ``n_exceed``: the exceedances among
    them; ``stopped``: the test stopped at its h-th exceedance; ``exact``: an exact enumeration.  ``testable`` is
    False only for a PB1 contrast below the floor of 4 degrees of freedom of ``cond.stage2`` (its p-value and
    decision are returned all the same, as ``stage2.Contrast`` does).  ``info`` holds what else a table may print.
    """

    method: str
    status: str = DECIDED
    note: str = ""
    statistic: float = math.nan
    p: float = math.nan
    reject: bool | None = None
    estimate: float = math.nan
    se: float = math.nan
    df: float = math.nan
    n_units: int = 0
    n_draws: int = 0
    n_exceed: int = 0
    stopped: bool = False
    exact: bool = False
    testable: bool = True
    info: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """True when the method returned a decision."""
        return self.status == DECIDED

    def row(self) -> dict:
        """The columns of a replicate record (``sim.run_rules`` (ii)) that this result fills, and the counts that
        a table may need; the caller adds the replicate, the unit and its own columns."""
        return {"method": self.method, "decision": None if self.reject is None else int(self.reject),
                "p_value": self.p, "estimate": self.estimate, "se": self.se, "df": self.df, "status": self.status,
                "statistic": self.statistic, "n_units": self.n_units, "n_draws": self.n_draws,
                "n_exceed": self.n_exceed, "note": self.note}


def _decided(method: str, p: float, strict: bool = False, **fields) -> Result:
    """A result with a decision at ``shared.alpha``: p <= alpha, or p < alpha when ``strict``."""
    p = float(p)
    return Result(method=method, p=p, reject=bool(p < ALPHA if strict else p <= ALPHA), **fields)


def sequential_p(exceed, h: int | None = H_STOP) -> tuple[float, int, int, bool]:
    """The p-value of a Monte Carlo test from the exceedance indicators of its draws, in the order drawn.

    Besag-Clifford stopping (``shared.resampling_rules``): the test stops at the ``h``-th exceedance; when that
    falls on draw L, p = h / L; when the B = ``len(exceed)`` draws hold b < h exceedances, p = (1 + b) / (B + 1).
    ``h`` None is the test with a fixed B, p = (1 + b) / (B + 1) (``shared.p_value_empirical``).  Returns
    ``(p, draws used, exceedances among them, stopped)``; indicators after the stopping draw are not read.
    """
    exceed = np.asarray(exceed, dtype=bool)
    if h is not None:
        hits = np.flatnonzero(exceed)
        if hits.size >= h:
            used = int(hits[h - 1]) + 1
            return h / used, used, h, True
    b = int(np.count_nonzero(exceed))
    return (1 + b) / (exceed.size + 1), int(exceed.size), b, False


# ----------------------------------------------------------------------------
# Donor-state rows and paired differences
# ----------------------------------------------------------------------------


def paired_differences(zeta, v, state, donor, k: int, l: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(d, s, donors)`` over the J' donors with a row in both states ``k`` and ``l``, in increasing donor code:
    d_j = zeta_jk - zeta_jl and s_j = v_jk + v_jl, the variance of d_j (the two values come from different cells,
    so their sampling errors are independent)."""
    zeta = np.asarray(zeta, dtype=float)
    v = np.asarray(v, dtype=float)
    state = np.asarray(state)
    donor = np.asarray(donor)
    if not (zeta.ndim == 1 and zeta.shape == v.shape == state.shape == donor.shape):
        raise ValueError("zeta, v, state and donor must be one-dimensional and of one length")
    if k == l:
        raise ValueError("the two states must differ")
    ik, il = np.flatnonzero(state == k), np.flatnonzero(state == l)
    dk, dl = donor[ik], donor[il]
    if np.unique(dk).size != dk.size or np.unique(dl).size != dl.size:
        raise ValueError("a donor has two rows in one state: the methods take one donor-state value per donor "
                         "and state")
    donors, pk, pl = np.intersect1d(dk, dl, assume_unique=True, return_indices=True)
    return zeta[ik[pk]] - zeta[il[pl]], v[ik[pk]] + v[il[pl]], donors


def _pairs(d, s) -> tuple[np.ndarray, np.ndarray, bool]:
    d = np.ascontiguousarray(d, dtype=np.float64)
    s = np.ascontiguousarray(s, dtype=np.float64)
    if d.ndim != 1 or d.shape != s.shape:
        raise ValueError("d and s must be one-dimensional and of one length")
    return d, s, bool(np.all(np.isfinite(d)) and np.all(np.isfinite(s)) and np.all(s > 0))


# ----------------------------------------------------------------------------
# PB1: unweighted donor-state z
# ----------------------------------------------------------------------------


def pb1(zeta, state, donor, k: int) -> Result:
    """PB1 of ``sim.cond_methods``: ordinary least squares of the donor-state values on one-hot states (the state
    means), CR2 covariance clustered on donor with an identity working model, and the Satterthwaite t-test of the
    contrast of state ``k`` against the unweighted mean of the other states (E2 of ``cond.estimands``, the contrast
    that M2 tests), through ``stage2.fit`` with unit weights.  The variances of the values are not used.

    ``testable`` is False below 4 degrees of freedom; the p-value and the decision are returned all the same, and
    the caller applies the floor where its key does.
    """
    method = "PB1"
    zeta = np.asarray(zeta, dtype=float)
    ones = np.ones(zeta.shape)
    fit = stage2.fit(zeta, ones, state, donor, weights=ones)
    if not fit.ok:
        return Result(method, status=fit.status, n_units=fit.n_donors)
    if fit.states.size < 2 or k not in fit.states:
        return Result(method, status=UNTESTABLE, note=f"state {k} without a row, or no other state",
                      n_units=fit.n_donors)
    c = stage2.contrast(fit, k)
    if not c.ok:
        return Result(method, status="no statistic: a standard error of zero or no degrees of freedom",
                      estimate=c.delta, se=c.se, df=c.df, n_units=fit.n_donors, testable=c.testable)
    return _decided(method, c.p, statistic=c.t, estimate=c.delta, se=c.se, df=c.df, n_units=fit.n_donors,
                    testable=c.testable)


# ----------------------------------------------------------------------------
# HKSJ: REML random-effects meta-analysis of the paired differences
# ----------------------------------------------------------------------------


@njit(cache=True)
def _reml_score(d, s, tau2):   # pragma: no cover (compiled)
    """d'PPd - tr P with W = diag(1 / (s + tau2)) and P = W - W 1 1'W / 1'W1: twice the derivative in tau^2 of
    the restricted log-likelihood of d_j ~ N(mu, s_j + tau^2)."""
    sw = 0.0
    sw2 = 0.0
    swd = 0.0
    for i in range(d.size):
        w = 1.0 / (s[i] + tau2)
        sw += w
        sw2 += w * w
        swd += w * d[i]
    mu = swd / sw
    dppd = 0.0
    for i in range(d.size):
        r = (d[i] - mu) / (s[i] + tau2)
        dppd += r * r
    return dppd - (sw - sw2 / sw)


@njit(cache=True)
def _reml_kernel(d, s, tol, max_doublings):   # pragma: no cover (compiled)
    """REML fit of d_j ~ N(mu, s_j + tau^2), at least two values: ``(tau2, mu, rss, sw, evaluations, converged)``
    with rss = sum_j w_j (d_j - mu)^2 and sw = sum_j w_j at w_j = 1 / (s_j + tau2).

    tau^2 is 0 when the REML score at 0 is not positive, and otherwise the root of the score between 0 and an
    upper bound at which the score is negative (the mean of s plus the variance of d, doubled as often as
    needed), found by bisection to a width of ``tol`` times the mean of s + tau^2.  ``converged`` is False only
    when no such upper bound is found.
    """
    k = d.size
    mean = 0.0
    sbar = 0.0
    for i in range(k):
        mean += d[i]
        sbar += s[i]
    mean /= k
    sbar /= k
    ss = 0.0
    for i in range(k):
        ss += (d[i] - mean) ** 2
    tau2 = 0.0
    converged = True
    evaluations = 1
    if _reml_score(d, s, 0.0) > 0.0:
        lo = 0.0
        hi = sbar + ss / (k - 1)
        doublings = 0
        while _reml_score(d, s, hi) > 0.0 and doublings < max_doublings:
            lo = hi
            hi *= 2.0
            doublings += 1
        evaluations += doublings + 1
        if doublings == max_doublings:
            converged = False
        else:
            while hi - lo > tol * (sbar + hi):
                mid = 0.5 * (lo + hi)
                if _reml_score(d, s, mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
                evaluations += 1
            tau2 = 0.5 * (lo + hi)
    sw = 0.0
    swd = 0.0
    for i in range(k):
        w = 1.0 / (s[i] + tau2)
        sw += w
        swd += w * d[i]
    mu = swd / sw
    rss = 0.0
    for i in range(k):
        rss += (d[i] - mu) ** 2 / (s[i] + tau2)
    return tau2, mu, rss, sw, evaluations, converged


def hksj_paired(d, s) -> Result:
    """HKSJ of ``sim.cond_methods`` on the paired differences ``d`` with variances ``s``: REML random-effects
    meta-analysis, mean mu = sum w d / sum w at w = 1 / (s + tau^2), the Hartung-Knapp-Sidik-Jonkman variance
    sum w (d - mu)^2 / ((J' - 1) sum w) and t = mu / se on J' - 1 degrees of freedom (metafor: ``rma(d, s,
    method = "REML", test = "knha")``, without the ad hoc truncation of the variance factor at 1).

    The REML tau^2 is the root of the REML score, found by bisection (``_reml_kernel``); it is the value that the
    Fisher scoring of metafor converges to.  Fisher scoring itself is not used: on some inputs its steps overshoot
    the root in turn and it does not converge.  ``info['tau2']`` is the estimate."""
    method = "HKSJ"
    d, s, good = _pairs(d, s)
    k = d.size
    if k < 2:
        return Result(method, status=UNTESTABLE, note="fewer than two donors with both states", n_units=k)
    if not good:
        return Result(method, status=BAD_VALUES, n_units=k)
    tau2, mu, rss, sw, evaluations, converged = _reml_kernel(d, s, REML_TOL, REML_MAX_DOUBLINGS)
    if not converged:
        return Result(method, status="no REML estimate: the score stays positive", n_units=k)
    info = {"tau2": tau2, "evaluations": evaluations}
    if rss <= np.finfo(float).eps:
        return Result(method, status="no statistic: the differences are identical", estimate=mu, se=0.0, df=k - 1.0,
                      n_units=k, info=info)
    se = math.sqrt(rss / ((k - 1) * sw))
    t = mu / se
    return _decided(method, 2.0 * float(stdtr(k - 1.0, -abs(t))), statistic=t, estimate=mu, se=se, df=k - 1.0,
                    n_units=k, info=info)


def hksj(zeta, v, state, donor, k: int, l: int) -> Result:
    """HKSJ of state ``k`` against state ``l`` over the donors with both (:func:`paired_differences`,
    :func:`hksj_paired`)."""
    d, s, _ = paired_differences(zeta, v, state, donor, k, l)
    return hksj_paired(d, s)


# ----------------------------------------------------------------------------
# CWB: the CR2 Wald omnibus against a null-imposed cluster wild bootstrap
# ----------------------------------------------------------------------------


def wild_weights(rng: np.random.Generator, n_clusters: int, n_draws: int = CWB_B_MAX) -> np.ndarray:
    """Wild bootstrap weights, array (n_draws, n_clusters), row b the weights of draw b: Webb six-point weights
    when there are at most 16 clusters, Rademacher weights otherwise (``sim.cond_methods``).  One call of the
    generator."""
    if n_clusters <= CWB_WEBB_MAX:
        return WEBB[rng.integers(0, 6, size=(n_draws, n_clusters))]
    return 1.0 - 2.0 * rng.integers(0, 2, size=(n_draws, n_clusters))


def cwb(fit: stage2.Fit, rng: np.random.Generator | None = None, *, weights=None) -> Result:
    """The CWB comparator of ``sim.cond_methods`` for a stage-2 fit (``stage2.fit``; in the simulations the fit of
    M2 on scale O).

    The statistic is the CR2 Wald statistic Q of equal state means (``stage2.wald``; the HTZ F of the omnibus is
    Q times a factor that depends on the design and the weights only, so both order the draws alike).  The null
    model is a common mean with the weights of the fit, mu0 = sum w zeta / sum w, with residuals e0 = zeta - mu0.
    Draw b multiplies the residuals of each donor (cluster) by that donor's weight g_jb, y*_b = mu0 + g_jb e0, and
    its statistic is the Wald statistic of y*_b computed with the weights and the CR2 adjustment matrices of the
    fit (``stage2.refit``; tau^2 is not estimated again), for all draws of a batch at once.  The null residuals
    are not multiplied by adjustment matrices.

    Weights: Webb six-point when the fit has at most 16 donors, Rademacher otherwise (:func:`wild_weights`), drawn
    in one call for B_max = 399 draws; Besag-Clifford stopping at the 20th exceedance (:func:`sequential_p`).  The
    statistics are computed for the first 100 draws and, when the test has not stopped, for the rest.  With at
    most 3 donors the 6^J weight vectors are fewer than B_max and are enumerated (``shared.resampling_rules``
    (ii)): p is the share of them whose statistic is at least the observed one.

    ``weights`` (n_draws, n_donors), columns in the order of ``fit.donors``, replaces the draws (tests).
    """
    method = "CWB"
    J = fit.n_donors
    if not fit.ok:
        return Result(method, status=fit.status, n_units=J)
    if fit.states.size < 2:
        return Result(method, status=UNTESTABLE, note="one state: no omnibus", n_units=J)
    q_obs = float(stage2.wald(fit))
    if not math.isfinite(q_obs):
        return Result(method, status="no statistic: the covariance of the constraints is singular", n_units=J)
    mu0 = float(fit.w @ fit.zeta) / float(fit.w.sum())
    e0 = fit.zeta - mu0
    bound = q_obs * (1.0 - TIE_TOL)
    kind = "webb" if J <= CWB_WEBB_MAX else "rademacher"
    undefined = 0

    def exceed(g: np.ndarray) -> np.ndarray:
        nonlocal undefined
        q = stage2.wald(fit, mu0 + e0 * g[:, fit.j])
        undefined += int(np.count_nonzero(np.isnan(q)))
        return ~(q < bound)                              # a statistic that does not exist exceeds

    if weights is None and kind == "webb" and 6 ** J <= CWB_B_MAX:
        ex = exceed(np.array(list(itertools.product(WEBB, repeat=J))))
        b = int(np.count_nonzero(ex))
        return _decided(method, b / ex.size, statistic=q_obs, n_units=J, n_draws=int(ex.size), n_exceed=b,
                        exact=True, info={"weights": kind, "undefined": undefined})
    if weights is None:
        if rng is None:
            raise ValueError("the cluster wild bootstrap draws weights: pass the generator of the cwb stream")
        g = wild_weights(rng, J)
    else:
        g = np.asarray(weights, dtype=float)
        if g.ndim != 2 or g.shape[1] != J:
            raise ValueError(f"weights must have one column per donor of the fit ({J})")
        kind = "given"
    ex = np.zeros(g.shape[0], dtype=bool)
    done = 0
    while done < ex.size:
        stop = min(ex.size, CWB_FIRST) if done == 0 else ex.size
        ex[done:stop] = exceed(g[done:stop])
        done = stop
        if np.count_nonzero(ex[:done]) >= H_STOP:
            break
    p, used, b, stopped = sequential_p(ex[:done], H_STOP)
    return _decided(method, p, statistic=q_obs, n_units=J, n_draws=used, n_exceed=b, stopped=stopped,
                    info={"weights": kind, "undefined": undefined})


# ----------------------------------------------------------------------------
# M3: donor sign-flip test of the paired differences
# ----------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _sign_patterns(m: int) -> np.ndarray:
    """All 2^m sign vectors of length m as rows (the first row all +1); read-only."""
    bits = (np.arange(1 << m)[:, None] >> np.arange(m)[None, :]) & 1
    out = 1.0 - 2.0 * bits
    out.setflags(write=False)
    return out


def sign_flip_count(u) -> tuple[int, int]:
    """``(c, 2^J)``: the number c of the 2^J sign vectors s with |sum_j s_j u_j| >= |sum_j u_j|, the identity and
    its negative included (so c >= 2).  The sums of the two halves of u under all their sign patterns are formed
    once and added pairwise, which enumerates every sign vector; J at most 16 costs 65,536 additions."""
    u = np.asarray(u, dtype=float)
    if u.ndim != 1 or u.size > 20:
        raise ValueError("the enumeration takes a vector of at most 20 values")
    half = u.size // 2
    a = _sign_patterns(half) @ u[:half]
    b = _sign_patterns(u.size - half) @ u[half:]
    bound = abs(a[0] + b[0]) - SIGN_TOL * float(np.abs(u).sum())
    return int(np.count_nonzero(np.abs(a[:, None] + b[None, :]) >= bound)), 1 << u.size


def m3_paired(d, s, rng: np.random.Generator | None = None, form: str = "simulation") -> Result:
    """M3 of ``cond.methods_roles`` on the paired differences ``d`` with variances ``s``: the sign-flip test of
    T = sum w d / sum w with the fixed weights w = 1 / s, two-sided.

    With J' <= 16 donors the 2^J' sign vectors are enumerated and p is the share of them with |T(s)| >= |T|
    (minimum 2^(1 - J'); no generator is needed).  Above 16 donors random sign vectors are drawn, each sign +1 or
    -1 with probability 1/2: ``form='simulation'`` (``sim.cond_methods``) uses Besag-Clifford stopping with
    h = 20 and B_max = 1,999; ``form='application'`` (``cond.methods_roles``) uses B = 9,999 vectors without
    stopping and p = (1 + b) / (B + 1).
    """
    method = "M3"
    if form not in ("simulation", "application"):
        raise ValueError(f"form must be 'simulation' or 'application', not {form!r}")
    d, s, good = _pairs(d, s)
    J = d.size
    if J == 0:
        return Result(method, status=UNTESTABLE, note="no donor with both states")
    if not good:
        return Result(method, status=BAD_VALUES, n_units=J)
    w = 1.0 / s
    u = w * d
    t = float(u.sum() / w.sum())
    if J <= M3_EXACT_MAX:
        count, total = sign_flip_count(u)
        return _decided(method, count / total, statistic=t, estimate=t, n_units=J, n_draws=total, n_exceed=count,
                        exact=True)
    if rng is None:
        raise ValueError("M3 with more than 16 donors draws sign vectors: pass the generator of the m3 stream")
    n_draws, h = (M3_B_MAX_SIM, H_STOP) if form == "simulation" else (M3_B_APP, None)
    signs = 1.0 - 2.0 * rng.integers(0, 2, size=(n_draws, J), dtype=np.uint8)
    bound = abs(float(u.sum())) - SIGN_TOL * float(np.abs(u).sum())
    p, used, b, stopped = sequential_p(np.abs(signs @ u) >= bound, h)
    return _decided(method, p, statistic=t, estimate=t, n_units=J, n_draws=used, n_exceed=b, stopped=stopped)


def m3(zeta, v, state, donor, k: int, l: int, rng: np.random.Generator | None = None,
       form: str = "simulation") -> Result:
    """M3 of state ``k`` against state ``l`` over the donors with both (:func:`paired_differences`,
    :func:`m3_paired`)."""
    d, s, _ = paired_differences(zeta, v, state, donor, k, l)
    return m3_paired(d, s, rng, form)


# ----------------------------------------------------------------------------
# M1: cell-level permutation of the state labels
# ----------------------------------------------------------------------------


def m1_statistic(xa, xb, first) -> float:
    """z_k - z_l of one labelling of the pooled cells, by scipy and numpy: z = Fisher z (clip 0.999) of the
    Pearson correlation of the midranks of ``xa`` and ``xb`` within the cells of a label (``first`` True: state
    k), the midranks taken anew within each label.  NaN when a gene has no variance within a label.  The reference
    of the compiled kernel."""
    xa, xb = np.asarray(xa, dtype=float), np.asarray(xb, dtype=float)
    first = np.asarray(first, dtype=bool)
    z = []
    for cells in (first, ~first):
        if cells.sum() < 2:
            return math.nan
        ra, rb = rankdata(xa[cells]), rankdata(xb[cells])
        if np.ptp(ra) == 0 or np.ptp(rb) == 0:
            return math.nan
        z.append(float(S.fisher_z(np.corrcoef(ra, rb)[0, 1], "O")))
    return z[0] - z[1]


@njit(cache=True)
def _m1_kernel(run_a, n_a, run_b, n_b, labels, clip):   # pragma: no cover (compiled)
    """z_1 - z_0 for every row of ``labels`` (n_draws, n_cells; values 0 or 1), NaN where it does not exist.

    ``run_a`` and ``run_b`` are the tie runs of the two genes over all cells, numbered in increasing order of the
    value (``n_a``, ``n_b`` of them).  The midranks within a label follow from the number of cells of each run
    that carry the label, so no draw sorts anything; midranks and their sums of squares and products are multiples
    of 1/4 and exact.
    """
    n_draws, n = labels.shape
    out = np.full(n_draws, np.nan)
    cnt_a = np.empty((n_a, 2), np.int64)
    cnt_b = np.empty((n_b, 2), np.int64)
    mid_a = np.empty((n_a, 2))
    mid_b = np.empty((n_b, 2))
    size = np.empty(2, np.int64)
    ss_a = np.empty(2)
    ss_b = np.empty(2)
    sab = np.empty(2)
    for b in range(n_draws):
        lab = labels[b]
        cnt_a[:, :] = 0
        cnt_b[:, :] = 0
        size[0] = 0
        size[1] = 0
        for i in range(n):
            g = lab[i]
            cnt_a[run_a[i], g] += 1
            cnt_b[run_b[i], g] += 1
            size[g] += 1
        for g in range(2):
            centre = 0.5 * (size[g] + 1)
            below = 0
            total = 0.0
            for u in range(n_a):
                c = cnt_a[u, g]
                x = below + 0.5 * (c + 1) - centre
                mid_a[u, g] = x
                total += c * x * x
                below += c
            ss_a[g] = total
            below = 0
            total = 0.0
            for u in range(n_b):
                c = cnt_b[u, g]
                x = below + 0.5 * (c + 1) - centre
                mid_b[u, g] = x
                total += c * x * x
                below += c
            ss_b[g] = total
            sab[g] = 0.0
        if not (ss_a[0] > 0.0 and ss_a[1] > 0.0 and ss_b[0] > 0.0 and ss_b[1] > 0.0):
            continue
        for i in range(n):
            g = lab[i]
            sab[g] += mid_a[run_a[i], g] * mid_b[run_b[i], g]
        r1 = sab[1] / np.sqrt(ss_a[1] * ss_b[1])
        r0 = sab[0] / np.sqrt(ss_a[0] * ss_b[0])
        out[b] = np.arctanh(min(max(r1, -clip), clip)) - np.arctanh(min(max(r0, -clip), clip))
    return out


def m1(ya, yb, lib, state, k: int, l: int, rng: np.random.Generator, n_perm: int = M1_B) -> Result:
    """M1 of ``sim.cond_methods``: cell-level permutation of the state labels of the pooled cells of states ``k``
    and ``l``.

    ``ya``, ``yb`` and ``lib`` are the counts of the two genes and the library of every cell, ``state`` the state
    code of every cell; cells of other states are left out.  Per state, z is the Fisher z (clip 0.999) of the
    Spearman correlation, the Pearson correlation of midranks, of x = log1p(1e4 Y / lib) over all cells of the
    state pooled over donors (scale O of ``cond.scales`` on pooled cells, as ``cond.naive_methods`` defines z_k).
    The statistic is z_k - z_l, two-sided.  Each of the ``n_perm`` = 199 draws is a random permutation of the
    labels over the pooled cells (the two group sizes are kept), with the midranks taken anew within each permuted
    group; p = (1 + b) / (B + 1) with b the draws with |z*_k - z*_l| >= |z_k - z_l|.
    """
    method = "M1"
    ya, yb, lib = (np.asarray(a, dtype=float) for a in (ya, yb, lib))
    state = np.asarray(state)
    if not (ya.ndim == 1 and ya.shape == yb.shape == lib.shape == state.shape):
        raise ValueError("ya, yb, lib and state must be one-dimensional and of one length")
    if k == l:
        raise ValueError("the two states must differ")
    keep = (state == k) | (state == l)
    ya, yb, lib, first = ya[keep], yb[keep], lib[keep], state[keep] == k
    n, n_k = int(first.size), int(first.sum())
    if n_k < 2 or n - n_k < 2:
        return Result(method, status=UNTESTABLE, note="a state with fewer than two cells", n_units=n)
    if not (np.all(np.isfinite(ya)) and np.all(np.isfinite(yb)) and np.all(np.isfinite(lib)) and np.all(lib > 0)
            and np.all(ya >= 0) and np.all(yb >= 0)):
        return Result(method, status="a count or a library that is not finite or not positive", n_units=n)
    values_a, run_a = np.unique(np.log1p(S.LOG_SCALE * ya / lib), return_inverse=True)
    values_b, run_b = np.unique(np.log1p(S.LOG_SCALE * yb / lib), return_inverse=True)
    labels = np.empty((n_perm + 1, n), dtype=np.uint8)
    labels[0] = first
    for b in range(1, n_perm + 1):
        labels[b] = rng.permutation(labels[0])
    t = _m1_kernel(run_a.astype(np.int64), values_a.size, run_b.astype(np.int64), values_b.size, labels,
                   S.CLIP["O"])
    info = {"n_k": n_k, "n_l": n - n_k}
    if not math.isfinite(t[0]):
        return Result(method, status="no statistic: a gene without variance in the pooled cells of a state",
                      n_units=n, info=info)
    exceed = ~(np.abs(t[1:]) < abs(t[0]) * (1.0 - TIE_TOL))          # an undefined draw exceeds
    b = int(np.count_nonzero(exceed))
    info["undefined"] = int(np.count_nonzero(np.isnan(t[1:])))
    return _decided(method, (1 + b) / (n_perm + 1), statistic=float(t[0]), estimate=float(t[0]), n_units=n,
                    n_draws=n_perm, n_exceed=b, info=info)


# ----------------------------------------------------------------------------
# memento
# ----------------------------------------------------------------------------


def memento_seed(stream: str) -> int:
    """The integer seed that memento receives for the stream label ``stream`` (``<data stream>.memento`` in a
    simulation, ``<stage stream>.memento`` in a placebo): the seed of ``sagmb.common.rng(stream)`` modulo 2^32."""
    return seed_for(stream) % (1 << 32)


def memento_size_factors(counts) -> np.ndarray:
    """Cell size factors by memento's formula with every column in its gene mask: with N_i the total count of
    cell i over the columns of ``counts`` and N' = N + median(N), the size factor is N'_i / median(N') x
    median(N) (the package's ``_estimate_size_factor`` at its default shrinkage 0.5)."""
    total = np.asarray(counts, dtype=np.float64).sum(axis=1)
    shrunk = total + np.quantile(total, MEMENTO_SHRINKAGE)
    return shrunk / np.median(shrunk) * np.median(total)


def memento_test(counts, state, donor, k: int, l: int, stream: str, *, size_genes: str = "all",
                 donor_effects: bool = True, capture_rate: float = MEMENTO_CAPTURE_RATE,
                 num_boot: int = MEMENTO_NUM_BOOT) -> Result:
    """memento (memento-de 0.1.3) as the two-group comparison of the correlation of one gene pair between the
    states ``k`` and ``l`` (``cond.memento``, decision-log row ``memento_install``).

    ``counts`` (n_cells, n_genes >= 2): raw counts, the pair in the first two columns; in a single-pair simulation
    the third column is the rest of the library.  ``state`` and ``donor``: integer codes per cell; cells of other
    states are left out.  ``stream``: the label of the memento stream; :func:`memento_seed` of it is passed as
    ``random_state``, the only source of memento's random numbers in this call (with a seed the package draws
    nothing from the global numpy generator, which is therefore not seeded).

    The calls are those of the package's two-group wrapper ``binary_test_2d`` (``setup_memento`` with the
    capture-rate column and its defaults, ``create_groups``, ``compute_1d_moments`` with ``min_perc_group`` 0.9,
    ``compute_2d_moments``, ``ht_2d_moments``, ``get_2d_ht_result``) with what the decision row adds: the groups
    are donor x state, the treatment is the indicator of state ``k``, the covariates are one indicator per donor
    (donor fixed effects; a donor with one of the two states is absorbed by its indicator), ``capture_rate`` 0.25,
    ``num_boot`` 5,000, one process, ``resample_rep`` not used, the default normal approximation of the p-value.
    ``estimate`` is memento's coefficient (the correlation of state ``k`` minus that of state ``l``), ``se`` its
    bootstrap standard error and ``reject`` is p < ``shared.alpha``.  ``donor_effects=False`` is the cell-level
    form that the decision row gives the donor-split and run-split placebos, in which no donor has both
    pseudo-states: the same groups, no donor indicators.

    Size factors.  The package computes the size factor of a cell from the counts of its least variable genes
    (the lowest tenth by residual variance about a mean-variance curve fitted across genes).  On the three columns
    of a single-pair simulation that rule has nothing to work with: the rest column has no positive variance
    estimate and is left out, the curve through the two remaining genes fits them exactly, and rounding decides
    whether gene a, gene b or both are the 'least variable' genes.  The size factor then comes from the counts of
    the tested genes themselves; it is not finite when that count has a median of zero over the cells (detection
    below one half), and otherwise a gene divided by its own count has no positive variance estimate or the test
    runs on that normalisation.  ``size_genes='all'`` (the default here) therefore keeps the package's formula
    and puts every column passed into it (:func:`memento_size_factors`), which makes the size factor a function of
    the cell's total count; the mean-variance curve stays degenerate on three columns and does not enter the
    correlation test.  ``size_genes='package'`` leaves the choice of the genes to the package, for a matrix with
    enough other genes.

    Returns ``'untestable'`` when a gene of the pair does not pass memento's expression filter or, with donor
    effects, no donor has both states among memento's groups (at least 10 cells), and a failure status, never an
    exception, when the package is missing or a call inside it fails (``note`` then holds the message).
    """
    method = "memento"
    if size_genes not in ("all", "package"):
        raise ValueError(f"size_genes must be 'all' or 'package', not {size_genes!r}")
    counts = np.asarray(counts)
    state = np.asarray(state)
    donor = np.asarray(donor)
    if counts.ndim != 2 or counts.shape[1] < 2 or state.shape != (counts.shape[0],) or donor.shape != state.shape:
        raise ValueError("counts must be (n_cells, n_genes >= 2) and state and donor (n_cells,)")
    if k == l:
        raise ValueError("the two states must differ")
    keep = (state == k) | (state == l)
    counts, state, donor = counts[keep], state[keep], donor[keep]
    if not ((state == k).any() and (state == l).any()):
        return Result(method, status=UNTESTABLE, note="a state without cells")
    if not (np.all(np.isfinite(counts)) and np.all(counts >= 0)):
        return Result(method, status="a count that is not finite or negative")
    seed = memento_seed(stream)
    info = {"seed": seed, "size_genes": size_genes, "donor_effects": bool(donor_effects),
            "capture_rate": float(capture_rate)}
    try:
        import anndata
        import memento
        import pandas as pd
        from scipy.sparse import csr_matrix

        genes = ["a", "b"] + [f"other{i}" for i in range(counts.shape[1] - 2)]
        obs = pd.DataFrame({"state": (state == k).astype(int), "donor": np.unique(donor, return_inverse=True)[1],
                            "capture_rate": float(capture_rate)}, index=[str(i) for i in range(state.size)])
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            adata = anndata.AnnData(X=csr_matrix(counts.astype(np.float64)), obs=obs, var=pd.DataFrame(index=genes))
            memento.setup_memento(adata, q_column="capture_rate")
            if size_genes == "all":
                adata.obs["memento_size_factor"] = memento_size_factors(counts)
            size = adata.obs["memento_size_factor"].to_numpy(dtype=float)
            if not (np.all(np.isfinite(size)) and np.all(size > 0)):
                return Result(method, status="failed: size factors that are not finite and positive", info=info)
            memento.create_groups(adata, label_columns=["state", "donor"])
            groups = memento.get_groups(adata)           # the donor x state groups that memento keeps
            n_both = int((groups.groupby("donor")["state"].nunique() == 2).sum())
            info["groups"] = int(len(groups))
            if donor_effects and n_both == 0:
                return Result(method, status=UNTESTABLE, note="no donor with both states", info=info)
            if groups["state"].nunique() < 2:
                return Result(method, status=UNTESTABLE, note="a state without a group of 10 cells", info=info)
            memento.compute_1d_moments(adata, min_perc_group=MEMENTO_MIN_PERC_GROUP)
            if not {"a", "b"} <= set(adata.var_names):
                return Result(method, status=UNTESTABLE, n_units=n_both, info=info,
                              note="a gene of the pair does not pass memento's expression filter")
            memento.compute_2d_moments(adata, [("a", "b")])
            covariate = pd.get_dummies(groups["donor"].astype("category")).astype(float) if donor_effects else None
            memento.ht_2d_moments(adata, treatment=groups[["state"]], covariate=covariate, num_boot=int(num_boot),
                                  verbose=0, num_cpus=1, random_state=seed)
            out = memento.get_2d_ht_result(adata)
        coef, se, p = (float(out[c].iloc[0]) for c in ("corr_coef", "corr_se", "corr_pval"))
    except Exception as exc:                     # a failed call reports failure and does not raise
        return Result(method, status=f"failed: {type(exc).__name__}", note=" ".join(str(exc).split())[:200],
                      info=info)
    if not math.isfinite(p):
        return Result(method, status="no p-value from memento", estimate=coef, se=se, n_units=n_both, info=info)
    z = coef / se if se > 0 else math.nan
    return _decided(method, p, strict=True, statistic=z, estimate=coef, se=se, n_units=n_both,
                    n_draws=int(num_boot), info=info)
