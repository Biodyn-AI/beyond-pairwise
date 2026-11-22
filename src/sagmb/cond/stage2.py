"""C1 stage 2: the donor-clustered fit of the state means of one edge, its contrasts and its omnibus test.

Keys followed: ``cond.stage2`` (rows, one-hot design, moment tau^2, working weights, CR2 covariance clustered on
donor, contrast t with Satterthwaite degrees of freedom, TREAT p-value, testability, HTZ omnibus),
``cond.estimands`` (E1 state means, E2 contrast, E3 omnibus null, E4 interval null, the C score),
``shared.margins`` (m = cond_m_fisher_z) and ``shared.alpha`` (the 95% interval).  ``sim.cond_j_min_size`` and
``cond.l_scale_switch`` are the reason why a failed fit is reported and never raised and why p-values exist below
the testability floor; ``sim.cond_s4b`` asks for the compiled kernel :func:`fit_many` and for its agreement with
the plain path; ``sim.cond_s5`` for the omnibus against given contrast values; ``sim.cond_methods`` for fixed
weights (the unweighted comparator) and for the reuse of the weights and adjustment matrices of a fit
(:func:`refit`, :func:`wald`).

Input, for one edge on one scale: one row per donor j and eligible state k with a donor-state value, the Fisher-z
value ``zeta`` and its sampling variance ``v``; ``state`` and ``donor`` are integer codes.  A donor need not have a
row in every state, and has at most one row per state (that is what a donor-state value is).

Model and estimators
--------------------
X is the one-hot state design without intercept (K columns).  With w0 = 1/v and mu0 the w0-weighted state means,
Q = sum w0 (zeta - X mu0)^2 and tau^2 = max(0, (Q - (N - K)) / (sum w0 - tr((X'W0X)^-1 X'W0^2 X))).  The working
weights are w = 1/(v + tau^2), the fit is mu = (X'WX)^-1 X'W zeta, and the working model of the CR2 covariance
(Pustejovsky and Tipton 2018) is Phi = W^-1.

Because a donor has at most one row per state, the matrices of that paper reduce to row-wise quantities.  With
S_k the sum of w over the rows of state k (M = (X'WX)^-1 = diag(1/S_k)) and the leverage h_i = w_i / S_k(i):

* the block of I - H of a donor is diagonal, so its CR2 adjustment matrix A_j = D_j' B_j^(-1/2) D_j is diag(a_i)
  with a_i = (1 - h_i)^(-1/2);
* V = sum_j s_j s_j', where s_jk = a_i h_i e_i for the row i of donor j in state k (e the residual) and 0 when the
  donor has no row in k;
* with g_jk = h_i / S_k and psi_jk = a_i h_i / sqrt(S_k) (0 without a row), the K x K matrix
  Z_kl = sum_j (g_jk g_jl - psi_jk^2 psi_jl^2) + (sum_j psi_jk psi_jl)^2 holds everything the degrees of freedom
  need: a contrast c'mu has the Satterthwaite nu = (sum_k c_k^2 / S_k)^2 / sum_kl c_k^2 c_l^2 Z_kl, and the q
  constraints C mu = d have the HTZ eta = q (q + 1) / sum_kl Z_kl (Pi_kk Pi_ll + Pi_kl^2) with
  Pi = C'(C M C')^-1 C (Tipton and Pustejovsky 2015), which for the q = K - 1 constraints of equal state means
  is diag(S) - S S' / sum(S).

The tests compare these closed forms with the matrix formulas of the two papers, written out densely, and with
clubSandwich (vcovCR type CR2, coef_test, linear_contrast and Wald_test with test HTZ).

Failure
-------
A fit does not raise on its data.  ``Fit.ok`` is False, with the reason in ``Fit.status``, when there is no row, a
value or a variance is not finite, a variance is not positive, or a state has fewer than two rows (its leverage is
1, so CR2 does not exist); every estimate is then NaN.  A contrast or an omnibus whose statistic does not exist (a
standard error of zero; a singular covariance of the constraints, which needs fewer donors than constraints; an
omnibus without denominator degrees of freedom, eta - q + 1 <= 0) has NaN in its statistic and p-value and
``ok = False``.  The omnibus rule is stated on the degrees of freedom because a singular covariance is recognised
by a Cholesky pivot of the size of rounding error, which two implementations can read differently: every singular
case met has eta - q + 1 < 0, so both paths return NaN there whatever the pivot.  The residuals of a state whose
values are identical up to rounding are set to exactly zero, so that such a standard error is zero and not a
rounding error.  A TREAT p-value is at most 1 (the two tails sum to 1 at t = 0 and can exceed it by one unit of
rounding; the sum is cut at 1).  The callers count these results as their keys say (in the simulations, as an
event).  Misuse does raise ``ValueError``: arrays
of different lengths, two rows of one donor in one state, a state code the fit does not hold, given contrast
values that do not sum to zero.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.special import fdtrc, stdtr, stdtrit

from ..common import PRESPECIFIED

M_FISHER_Z = float(PRESPECIFIED["shared"]["margins"]["cond_m_fisher_z"])     # the TREAT margin m
ALPHA = float(PRESPECIFIED["shared"]["alpha"])                               # intervals have level 1 - ALPHA
DF_MIN = 4.0           # a contrast with nu < 4, and an omnibus with eta - q + 1 < 4, is not testable
DF_TOL = 1e-9          # a df within this of the floor reaches it (an exact 4 computed as 3.9999999999999996)
PIVOT_TOL = 1e-12      # relative Cholesky pivot at or below which the covariance of the constraints is singular
SUM_TOL = 1e-6         # the contrasts of any state means sum to zero; a given delta0 must do so within this
RESID_TOL = 1e-12      # residuals of a state below this, relative to its values (root weighted sums of squares),
#                        are the rounding error of identical values and are set to zero
CODE_MAX = 4096        # integer codes in [0, CODE_MAX) index the lookup tables of the kernel as they are

STATUS = ("ok",
          "no row, or a value, variance or weight that is not finite or not positive",
          "a state with fewer than two rows")


# ----------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Fit:
    """The stage-2 fit of one edge (``cond.stage2``).

    ``states`` are the K sorted state codes of the rows and ``donors`` the J sorted donor codes; ``mu`` the state
    means, ``V`` their CR2 covariance (K x K), ``tau2`` the moment estimate (the fixed value when one was given,
    NaN with fixed weights) and ``Q`` the heterogeneity statistic of its numerator.  The row arrays are in the
    order of the input: ``k`` and ``j`` the positions of the row's state and donor in ``states`` and ``donors``,
    ``w`` the working weights, ``resid`` the residuals, ``leverage`` h_i and ``adjust`` a_i, the diagonal of the
    CR2 adjustment matrices.  ``S`` (K,) holds the weight sums of the states and ``Z`` (K x K) the matrix of the
    module docstring from which every degree of freedom is computed.
    """

    states: np.ndarray
    donors: np.ndarray
    mu: np.ndarray
    V: np.ndarray
    tau2: float
    Q: float
    n_rows: int
    n_donors: int
    ok: bool
    status: str
    zeta: np.ndarray
    v: np.ndarray
    k: np.ndarray
    j: np.ndarray
    w: np.ndarray
    resid: np.ndarray
    leverage: np.ndarray
    adjust: np.ndarray
    S: np.ndarray
    Z: np.ndarray

    def adjustment_matrices(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per donor, in the order of ``donors``: the indices of its rows and its CR2 adjustment matrix A_j."""
        out = []
        for d in range(self.donors.size):
            rows = np.flatnonzero(self.j == d)
            out.append((rows, np.diag(self.adjust[rows])))
        return out


@dataclass(frozen=True)
class Contrast:
    """A contrast of the state means: estimate, CR2 standard error, Satterthwaite df, t, two-sided p at m = 0,
    the interval of level 1 - ``ALPHA``, the TREAT p-value of the interval null |delta| <= m, and ``testable``
    (df >= 4).  ``t``, ``p``, ``lo``, ``hi`` and ``p_treat`` exist whenever se > 0 and df > 0, also below the
    floor; ``testable`` says only that the df reach the floor, so a testable contrast with ``ok = False`` is a
    testable contrast whose statistic does not exist."""

    delta: float
    se: float
    df: float
    t: float
    p: float
    lo: float
    hi: float
    p_treat: float
    testable: bool

    @property
    def ok(self) -> bool:
        """False when the statistic does not exist (failed fit, se = 0, no df): t and the p-values are then NaN."""
        return math.isfinite(self.p)


@dataclass(frozen=True)
class Omnibus:
    """HTZ Wald test of q = K - 1 constraints: F = (eta - q + 1) Q / (eta q) on (df1, df2) = (q, eta - q + 1)
    degrees of freedom; ``testable`` is df2 >= 4, whether or not the statistic exists.  F and ``p`` exist whenever
    df2 > 0 and the Wald statistic does; both are NaN when df2 <= 0 (no F distribution, and the case of every
    singular covariance of the constraints)."""

    F: float
    df1: int
    df2: float
    p: float
    eta: float
    testable: bool

    @property
    def ok(self) -> bool:
        """False when the statistic does not exist: a failed fit, a singular covariance of the constraints, or no
        denominator degrees of freedom (eta - q + 1 <= 0)."""
        return math.isfinite(self.F)


@dataclass(frozen=True, eq=False)
class ManyFits:
    """The fits of many edges (:func:`fit_many`).

    Per edge (arrays of length n_edges): ``ok`` and ``status`` (index into ``STATUS``), ``n_states``, ``n_rows``,
    ``n_donors``, ``tau2``, ``Q``, ``c_score``, and the omnibus of equal state means ``F``, ``df1``, ``df2``,
    ``p_omnibus``, ``eta``, ``omnibus_testable``.  Per edge and state, in the order of the edges and, within an
    edge, of its sorted state codes (the entries of edge i are ``state_ptr[i]:state_ptr[i + 1]``): ``edge``,
    ``state``, ``rows`` (the rows, that is donors, of the state), ``mu``, and the contrast of the state against
    the unweighted mean of the edge's other states, ``delta``, ``se``, ``df``, ``t``, ``p``, ``lo``, ``hi``,
    ``p_treat``, ``testable``.
    """

    ok: np.ndarray
    status: np.ndarray
    n_states: np.ndarray
    n_rows: np.ndarray
    n_donors: np.ndarray
    tau2: np.ndarray
    Q: np.ndarray
    c_score: np.ndarray
    F: np.ndarray
    df1: np.ndarray
    df2: np.ndarray
    p_omnibus: np.ndarray
    eta: np.ndarray
    omnibus_testable: np.ndarray
    state_ptr: np.ndarray
    edge: np.ndarray
    state: np.ndarray
    rows: np.ndarray
    mu: np.ndarray
    delta: np.ndarray
    se: np.ndarray
    df: np.ndarray
    t: np.ndarray
    p: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    p_treat: np.ndarray
    testable: np.ndarray

    def family(self) -> tuple[np.ndarray, np.ndarray]:
        """The testable contrasts as the multiplicity families count them (``cond.stage2``: for K_e = 2 the two
        contrasts are one test and count once): ``(index, edge_ptr)``, where ``index`` points into the per-state
        arrays and the tests of edge i are ``index[edge_ptr[i]:edge_ptr[i + 1]]`` (K'_e of them; none for an edge
        outside the families).  Of the two contrasts of an edge with two states the first is kept.  A testable
        contrast whose statistic does not exist keeps its NaN p-value here; the caller counts it as its key says
        before a screen, which takes no NaN."""
        keep = self.testable.copy()
        two = np.flatnonzero(self.n_states == 2)
        keep[self.state_ptr[two] + 1] = False
        index = np.flatnonzero(keep)
        ptr = np.concatenate(([0], np.cumsum(keep)))[self.state_ptr]
        return index, ptr

    def point_null_p(self) -> np.ndarray:
        """Omnibus p-values of the point-null family, NaN outside it: an edge is in the family when its omnibus
        is testable and it has a testable contrast (``cond.stage2``: an edge without one is outside the
        multiplicity families).  An edge of :attr:`failed` is NaN too; the caller counts it first."""
        _, ptr = self.family()
        inside = self.omnibus_testable & (np.diff(ptr) > 0)
        return np.where(inside, self.p_omnibus, np.nan)

    @property
    def failed(self) -> np.ndarray:
        """Per edge: True when its analysis failed, that is, the fit failed (``ok`` False), or a testable
        contrast or the testable omnibus of the edge has no statistic (NaN p-value).  ``sim.cond_j_min_size`` and
        ``cond.fdr_claim_rule`` say how the simulations count it (as an event)."""
        missing = np.concatenate(([0], np.cumsum(self.testable & np.isnan(self.p))))[self.state_ptr]
        return ~self.ok | (np.diff(missing) > 0) | (self.omnibus_testable & np.isnan(self.p_omnibus))


# ----------------------------------------------------------------------------
# The plain path: one edge
# ----------------------------------------------------------------------------


def _rows(zeta, v, state, donor) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    zeta = np.asarray(zeta, dtype=float)
    v = np.asarray(v, dtype=float)
    state = np.asarray(state)
    donor = np.asarray(donor)
    if not (zeta.ndim == v.ndim == state.ndim == donor.ndim == 1):
        raise ValueError("zeta, v, state and donor must be one-dimensional")
    if not (zeta.size == v.size == state.size == donor.size):
        raise ValueError("zeta, v, state and donor must have the same length")
    for name, a in (("state", state), ("donor", donor)):
        if a.size and a.dtype.kind not in "iu":
            raise ValueError(f"{name} must hold integer codes")
    return zeta, v, state.astype(np.int64), donor.astype(np.int64)


def _failed(states, donors, zeta, v, k, j, code: int) -> Fit:
    K, N = states.size, zeta.size
    nan_k, nan_n = np.full(K, np.nan), np.full(N, np.nan)
    return Fit(states=states, donors=donors, mu=nan_k, V=np.full((K, K), np.nan), tau2=math.nan, Q=math.nan,
               n_rows=N, n_donors=donors.size, ok=False, status=STATUS[code], zeta=zeta, v=v, k=k, j=j, w=nan_n,
               resid=nan_n, leverage=nan_n, adjust=nan_n, S=nan_k, Z=np.full((K, K), np.nan))


def fit(zeta, v, state, donor, *, tau2: float | None = None, weights=None) -> Fit:
    """Stage-2 fit of one edge (``cond.stage2``): moment tau^2, working weights 1/(v + tau^2), weighted state
    means and their CR2 covariance clustered on donor with working model Phi = W^-1.

    ``zeta`` and ``v`` are the donor-state values and their variances, ``state`` and ``donor`` integer codes, one
    row per donor and state.  ``tau2`` fixes the heterogeneity variance instead of the moment estimate (the REML
    sensitivity); ``weights`` fixes the working weights themselves, with Phi = W^-1 as before (unit weights give
    ordinary least squares with an identity working model, the unweighted comparator of ``sim.cond_methods``);
    ``v`` then enters ``Q`` only, and ``tau2`` is NaN.  The result reports failure in ``ok`` and ``status`` and
    does not raise on its data (module docstring).
    """
    zeta, v, state, donor = _rows(zeta, v, state, donor)
    if tau2 is not None and weights is not None:
        raise ValueError("give tau2 or weights, not both")
    N = zeta.size
    states, k = np.unique(state, return_inverse=True)
    donors, j = np.unique(donor, return_inverse=True)
    K, J = states.size, donors.size
    if np.unique(j * K + k).size != N:
        raise ValueError("a donor has two rows in one state: stage 2 takes one donor-state value per donor and state")
    wfix = None
    if weights is not None:
        wfix = np.asarray(weights, dtype=float)
        if wfix.shape != zeta.shape:
            raise ValueError("weights must have one entry per row")
    good = N > 0 and bool(np.all(np.isfinite(zeta)) and np.all(np.isfinite(v)) and np.all(v > 0))
    if good and wfix is not None:
        good = bool(np.all(np.isfinite(wfix)) and np.all(wfix > 0))
    if good and tau2 is not None:
        good = math.isfinite(tau2) and tau2 >= 0
    if not good:
        return _failed(states, donors, zeta, v, k, j, 1)
    if np.bincount(k, minlength=K).min() < 2:
        return _failed(states, donors, zeta, v, k, j, 2)

    X = np.zeros((N, K))
    X[np.arange(N), k] = 1.0
    # moment tau^2, as the key writes it
    w0 = 1.0 / v
    XtW0 = (X * w0[:, None]).T
    M0 = np.linalg.inv(XtW0 @ X)
    mu0 = M0 @ (XtW0 @ zeta)
    Q = float(np.sum(w0 * (zeta - X @ mu0) ** 2))
    denom = float(np.sum(w0) - np.trace(M0 @ ((X * (w0 ** 2)[:, None]).T @ X)))
    if not denom > 0:
        return _failed(states, donors, zeta, v, k, j, 2)
    if wfix is not None:
        t2, w = math.nan, wfix
    else:
        t2 = max(0.0, (Q - (N - K)) / denom) if tau2 is None else float(tau2)
        w = 1.0 / (v + t2)
    # weighted fit
    S = X.T @ w
    mu = (X.T @ (w * zeta)) / S
    resid = zeta - X @ mu
    flat = X.T @ (w * resid ** 2) <= RESID_TOL ** 2 * (X.T @ (w * zeta ** 2))
    resid[flat[k]] = 0.0
    h = w / S[k]
    if np.any(1.0 - h <= 0.0):
        return _failed(states, donors, zeta, v, k, j, 2)
    # CR2: row-wise adjustment, donor sums of the adjusted scores
    a = 1.0 / np.sqrt(1.0 - h)
    b = a * h
    score = np.zeros((J, K))
    score[j, k] = b * resid
    V = score.T @ score
    g = np.zeros((J, K))
    g[j, k] = h / S[k]
    psi = np.zeros((J, K))
    psi[j, k] = b / np.sqrt(S[k])
    Z = g.T @ g - (psi ** 2).T @ (psi ** 2) + (psi.T @ psi) ** 2
    return Fit(states=states, donors=donors, mu=mu, V=V, tau2=t2, Q=Q, n_rows=N, n_donors=J, ok=True,
               status=STATUS[0], zeta=zeta, v=v, k=k, j=j, w=w, resid=resid, leverage=h, adjust=a, S=S, Z=Z)


def _margin(m: float) -> float:
    m = float(m)
    if not (math.isfinite(m) and m >= 0):
        raise ValueError(f"the margin m must be finite and >= 0, not {m}")
    return m


def _contrast_stats(delta: float, se: float, df: float, m: float) -> Contrast:
    """t, p-values and interval of an estimate with its standard error and df (``cond.stage2``)."""
    testable = math.isfinite(df) and df >= DF_MIN - DF_TOL
    if math.isfinite(delta) and math.isfinite(se) and se > 0 and math.isfinite(df) and df > 0:
        t = delta / se
        at = abs(t)
        p = 2.0 * float(stdtr(df, -at))
        half = float(stdtrit(df, 1.0 - ALPHA / 2.0)) * se
        shift = m / se
        p_treat = min(1.0, float(stdtr(df, -(at - shift))) + float(stdtr(df, -(at + shift))))
        return Contrast(delta, se, df, t, p, delta - half, delta + half, p_treat, testable)
    nan = math.nan
    return Contrast(delta, se, df, nan, nan, nan, nan, nan, testable)


def linear(fit_: Fit, c, m: float = M_FISHER_Z) -> Contrast:
    """The contrast c'mu of a fit: CR2 t with Satterthwaite df (HTZ with q = 1), two-sided p at m = 0, interval
    delta +- t_(nu, 1 - alpha/2) se, and the TREAT p-value F_nu(-(|t| - m/se)) + F_nu(-(|t| + m/se)) of the
    interval null |c'mu| <= m (``cond.stage2``), cut at 1 (the sum can exceed 1 by one unit of rounding at
    t = 0).  ``c`` has one entry per state of the fit, in its order."""
    m = _margin(m)
    c = np.asarray(c, dtype=float)
    if c.shape != fit_.mu.shape:
        raise ValueError(f"the contrast must have one entry per state of the fit ({fit_.mu.size})")
    if not fit_.ok:
        nan = math.nan
        return Contrast(nan, nan, nan, nan, nan, nan, nan, nan, False)
    delta = float(c @ fit_.mu)
    var = float(c @ fit_.V @ c)
    se = math.sqrt(var) if var > 0 else 0.0
    cc = c * c
    den = float(cc @ fit_.Z @ cc)
    df = float(cc @ (1.0 / fit_.S)) ** 2 / den if den > 0 else math.nan
    return _contrast_stats(delta, se, df, m)


def _position(fit_: Fit, k: int) -> int:
    pos = int(np.searchsorted(fit_.states, k))
    if pos >= fit_.states.size or fit_.states[pos] != k:
        raise ValueError(f"state {k} is not a state of the fit ({fit_.states.tolist()})")
    return pos


def contrast(fit_: Fit, k: int, m: float = M_FISHER_Z) -> Contrast:
    """The primary contrast E2 of ``cond.estimands`` for the state with code ``k``: delta_k = mu_k minus the
    unweighted mean of the fit's other states, tested as in :func:`linear`.  With two states delta_1 = -delta_2:
    the two contrasts are one test, and a caller counts it once.  A fit with one state has no contrast (NaN)."""
    pos = _position(fit_, k)
    K = fit_.states.size
    if K < 2:
        nan = math.nan
        _margin(m)
        return Contrast(nan, nan, nan, nan, nan, nan, nan, nan, False)
    c = np.full(K, -1.0 / (K - 1))
    c[pos] = 1.0
    return linear(fit_, c, m)


def _quad_inv(A: np.ndarray, d: np.ndarray) -> np.ndarray:
    """d' A^-1 d for stacked symmetric matrices A (..., q, q) and vectors d (..., q), by Cholesky; NaN where A is
    not positive definite to the relative pivot ``PIVOT_TOL``."""
    try:
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(d))):
            raise np.linalg.LinAlgError
        L = np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        if A.ndim == 2:
            return np.asarray(math.nan)
        return np.array([_quad_inv(a, x) for a, x in zip(A, d)])
    pivot = np.diagonal(L, axis1=-2, axis2=-1) ** 2 / np.diagonal(A, axis1=-2, axis2=-1)
    z = np.linalg.solve(L, d[..., None])[..., 0]
    return np.where(pivot.min(axis=-1) > PIVOT_TOL, np.sum(z * z, axis=-1), np.nan)


def refit(fit_: Fit, y) -> tuple[np.ndarray, np.ndarray]:
    """State means and CR2 covariance of other responses on the rows of a fit, with the fit's weights and
    adjustment matrices kept (tau^2 is not estimated again): ``y`` of shape (N,) or (B, N), one response vector
    per row, gives ``mu`` (B, K) and ``V`` (B, K, K).  This is what a wild bootstrap of the fit recomputes per
    draw (``sim.cond_methods``)."""
    if not fit_.ok:
        raise ValueError(f"the fit failed ({fit_.status})")
    Y = np.atleast_2d(np.asarray(y, dtype=float))
    N, K, J = fit_.n_rows, fit_.states.size, fit_.n_donors
    if Y.ndim != 2 or Y.shape[1] != N:
        raise ValueError(f"y must have {N} entries per response vector")
    X = np.zeros((N, K))
    X[np.arange(N), fit_.k] = 1.0
    mu = ((Y * fit_.w) @ X) / fit_.S
    resid = Y - mu[:, fit_.k]
    flat = ((fit_.w * resid ** 2) @ X) <= RESID_TOL ** 2 * ((fit_.w * Y ** 2) @ X)
    resid[flat[:, fit_.k]] = 0.0
    score = np.zeros((Y.shape[0], J * K))
    score[:, fit_.j * K + fit_.k] = resid * (fit_.adjust * fit_.leverage)
    score = score.reshape(Y.shape[0], J, K)
    return mu, score.transpose(0, 2, 1) @ score


def _delta0(fit_: Fit, delta0) -> np.ndarray | None:
    if delta0 is None:
        return None
    d0 = np.asarray(delta0, dtype=float)
    if d0.shape != fit_.mu.shape or not np.all(np.isfinite(d0)):
        raise ValueError(f"delta0 must hold one finite contrast value per state of the fit ({fit_.mu.size})")
    if abs(float(d0.sum())) > SUM_TOL:
        raise ValueError("delta0 does not sum to zero: the contrasts of every state against the mean of the others "
                         "do, so these values are not the contrasts of any state means")
    return d0


def wald(fit_: Fit, y=None, delta0=None) -> np.ndarray:
    """Wald statistic Q = (C mu - d)' (C V C')^-1 (C mu - d) of the K - 1 constraints that every contrast delta_k
    equals ``delta0[k]`` (equal state means when ``delta0`` is None), with the CR2 covariance.  ``y`` None takes
    the fit itself (one value); otherwise one statistic per response vector of :func:`refit`.  NaN where C V C'
    is singular.  The statistic does not depend on the choice of the K - 1 constraints; the differences from the
    last state are used, mu_a - mu_K = (K - 1)/K (delta_a - delta_K)."""
    d0 = _delta0(fit_, delta0)
    if y is None:
        if not fit_.ok:
            return np.float64(math.nan)
        mu, V = fit_.mu[None, :], fit_.V[None, :, :]
    else:
        mu, V = refit(fit_, y)
    q = fit_.states.size - 1
    if q < 1:
        return np.full(mu.shape[0], np.nan) if y is not None else np.float64(math.nan)
    d = mu[:, :q] - mu[:, q:]
    if d0 is not None:
        d = d - (q / (q + 1.0)) * (d0[:q] - d0[q])
    A = V[:, :q, :q] - V[:, :q, q:] - V[:, q:, :q] + V[:, q:, q:]
    Q = _quad_inv(A, d)
    return Q[0] if y is None else Q


def omnibus(fit_: Fit, delta0=None) -> Omnibus:
    """HTZ Wald test (Tipton and Pustejovsky 2015) of the omnibus null E3 of ``cond.estimands``, equal state
    means; with ``delta0`` (one value per state of the fit, summing to zero), of the null that every contrast
    delta_k equals ``delta0[k]``, whose rejection at level alpha is the non-coverage of the HTZ confidence region
    for those values (``sim.cond_s5``).  F = (eta - q + 1) Q / (eta q) on (q, eta - q + 1) df with q = K - 1; not
    testable when eta - q + 1 < 4 (``cond.stage2``); F and p are NaN when eta - q + 1 <= 0 or the covariance of
    the constraints is singular.  eta does not depend on ``delta0``."""
    d0 = _delta0(fit_, delta0)
    q = fit_.states.size - 1
    if not fit_.ok or q < 1:
        return Omnibus(math.nan, q, math.nan, math.nan, math.nan, False)
    Q = float(wald(fit_, delta0=d0))
    S = fit_.S
    Pi = np.diag(S) - np.outer(S, S) / S.sum()
    dPi = np.diag(Pi)
    sum_var = float(np.sum(fit_.Z * (np.outer(dPi, dPi) + Pi ** 2)))
    return _omnibus_stats(Q, q, q * (q + 1.0) / sum_var if sum_var > 0 else math.nan)


def _omnibus_stats(Q: float, q: int, eta: float) -> Omnibus:
    df2 = eta - q + 1.0
    testable = math.isfinite(df2) and df2 >= DF_MIN - DF_TOL
    if not (math.isfinite(Q) and math.isfinite(eta) and df2 > 0):   # no statistic without denominator df
        return Omnibus(math.nan, q, df2, math.nan, eta, testable)
    F = df2 * Q / (eta * q)
    return Omnibus(F, q, df2, float(fdtrc(q, df2, F)), eta, testable)


def c_score(fit_: Fit) -> float:
    """C_e of ``cond.estimands``: (K - 1)^-1 [sum_k (mu_k - mean mu)^2 - tr(P V)] with P = I - 11'/K and V the CR2
    covariance of the state means: the between-state variance of the estimated means minus its bias under equal
    means; it may be negative.  The key defines it on scale O; the caller passes the fit of that scale."""
    K = fit_.states.size
    if not fit_.ok or K < 2:
        return math.nan
    d = fit_.mu - fit_.mu.mean()
    return float((d @ d - (np.trace(fit_.V) - fit_.V.sum() / K)) / (K - 1))


# ----------------------------------------------------------------------------
# The compiled kernel: many edges
# ----------------------------------------------------------------------------


@njit(cache=True, error_model="numpy")
def _kernel(zeta, v, sidx, didx, edge_ptr, n_sc, n_dc, mode, tau2_fix, wfix):   # pragma: no cover (compiled)
    """Fits of the edges ``edge_ptr[e]:edge_ptr[e + 1]`` by the closed forms of the module docstring.

    ``sidx`` and ``didx`` are state and donor indices in [0, n_sc) and [0, n_dc); ``mode`` 0 estimates tau^2, 1
    takes ``tau2_fix[e]``, 2 takes the weights ``wfix``.  Returns the per-edge arrays (status, K, J, tau2, Q,
    Wald statistic, eta, C score), the pointer of the per-state arrays, and those arrays (state index, rows, mu,
    delta, se, df).  Status 3 marks an edge in which a donor has two rows in one state.
    """
    n_edges = edge_ptr.size - 1
    n_total = zeta.size
    nmax = 0
    for e in range(n_edges):
        if edge_ptr[e + 1] - edge_ptr[e] > nmax:
            nmax = edge_ptr[e + 1] - edge_ptr[e]
    kmax = max(1, min(nmax, n_sc))
    nmax = max(1, nmax)

    status = np.zeros(n_edges, np.int8)
    e_k = np.zeros(n_edges, np.int64)
    e_j = np.zeros(n_edges, np.int64)
    e_tau2 = np.full(n_edges, np.nan)
    e_q = np.full(n_edges, np.nan)
    e_wald = np.full(n_edges, np.nan)
    e_eta = np.full(n_edges, np.nan)
    e_cs = np.full(n_edges, np.nan)
    state_ptr = np.zeros(n_edges + 1, np.int64)
    s_code = np.zeros(n_total, np.int64)
    s_rows = np.zeros(n_total, np.int64)
    s_mu = np.full(n_total, np.nan)
    s_delta = np.full(n_total, np.nan)
    s_se = np.full(n_total, np.nan)
    s_df = np.full(n_total, np.nan)

    slot = np.full(n_sc, -1, np.int64)
    dslot = np.full(n_dc, -1, np.int64)
    codes = np.empty(kmax, np.int64)
    kk = np.empty(nmax, np.int64)
    jj = np.empty(nmax, np.int64)
    w = np.empty(nmax)
    u = np.empty(nmax)
    g = np.empty(nmax)
    psi = np.empty(nmax)
    start = np.empty(nmax + 1, np.int64)
    cursor = np.empty(nmax, np.int64)
    order = np.empty(nmax, np.int64)
    mark = np.zeros(kmax, np.int64)
    stamp = 0
    cnt = np.empty(kmax, np.int64)
    S0 = np.empty(kmax)
    S0q = np.empty(kmax)
    Sy0 = np.empty(kmax)
    S = np.empty(kmax)
    Sy = np.empty(kmax)
    rss = np.empty(kmax)
    tss = np.empty(kmax)
    mu = np.empty(kmax)
    c = np.empty(kmax)
    dvec = np.empty(kmax)
    adiag = np.empty(kmax)
    V = np.empty((kmax, kmax))
    GG = np.empty((kmax, kmax))
    PP = np.empty((kmax, kmax))
    PS = np.empty((kmax, kmax))
    Z = np.empty((kmax, kmax))
    A = np.empty((kmax, kmax))

    pos = 0
    for e in range(n_edges):
        lo = edge_ptr[e]
        n = edge_ptr[e + 1] - lo
        # states (sorted) and donors (order of appearance) of the edge
        K = 0
        bad = n == 0
        for i in range(n):
            s = sidx[lo + i]
            if slot[s] < 0:
                slot[s] = 0
                codes[K] = s
                K += 1
            x = zeta[lo + i]
            y = v[lo + i]
            if not (np.isfinite(x) and np.isfinite(y) and y > 0):
                bad = True
            if mode == 2 and not (np.isfinite(wfix[lo + i]) and wfix[lo + i] > 0):
                bad = True
        if mode == 1 and not (np.isfinite(tau2_fix[e]) and tau2_fix[e] >= 0):
            bad = True
        for a in range(1, K):
            s = codes[a]
            b = a - 1
            while b >= 0 and codes[b] > s:
                codes[b + 1] = codes[b]
                b -= 1
            codes[b + 1] = s
        for r in range(K):
            slot[codes[r]] = r
            cnt[r] = 0
        J = 0
        for i in range(n):
            d = didx[lo + i]
            if dslot[d] < 0:
                dslot[d] = J
                J += 1
            jj[i] = dslot[d]
            kk[i] = slot[sidx[lo + i]]
            cnt[kk[i]] += 1
        for i in range(n):
            slot[sidx[lo + i]] = -1
            dslot[didx[lo + i]] = -1
        e_k[e] = K
        e_j[e] = J
        for r in range(K):
            s_code[pos + r] = codes[r]
            s_rows[pos + r] = cnt[r]
        base = pos
        pos += K
        state_ptr[e + 1] = pos
        # two rows of a donor in one state: counting sort of the rows by donor, then a stamp per donor
        for d in range(J + 1):
            start[d] = 0
        for i in range(n):
            start[jj[i] + 1] += 1
        for d in range(J):
            start[d + 1] += start[d]
            cursor[d] = start[d]
        for i in range(n):
            order[cursor[jj[i]]] = i
            cursor[jj[i]] += 1
        dup = False
        for d in range(J):
            stamp += 1
            for a in range(start[d], start[d + 1]):
                r = kk[order[a]]
                if mark[r] == stamp:
                    dup = True
                mark[r] = stamp
        if dup:
            status[e] = 3
            continue
        if bad:
            status[e] = 1
            continue
        few = False
        for r in range(K):
            if cnt[r] < 2:
                few = True
        if few:
            status[e] = 2
            continue

        # moment tau^2
        for r in range(K):
            S0[r] = 0.0
            S0q[r] = 0.0
            Sy0[r] = 0.0
        for i in range(n):
            w0 = 1.0 / v[lo + i]
            r = kk[i]
            S0[r] += w0
            S0q[r] += w0 * w0
            Sy0[r] += w0 * zeta[lo + i]
        q_het = 0.0
        for i in range(n):
            r = kk[i]
            x = zeta[lo + i] - Sy0[r] / S0[r]
            q_het += x * x / v[lo + i]
        sum_w0 = 0.0
        trace = 0.0
        for r in range(K):
            sum_w0 += S0[r]
            trace += S0q[r] / S0[r]
        denom = sum_w0 - trace
        if not denom > 0:
            status[e] = 2
            continue
        if mode == 0:
            t2 = (q_het - (n - K)) / denom
            if t2 < 0:
                t2 = 0.0
        elif mode == 1:
            t2 = tau2_fix[e]
        else:
            t2 = np.nan

        # weighted fit and row-wise CR2 quantities
        for r in range(K):
            S[r] = 0.0
            Sy[r] = 0.0
        for i in range(n):
            if mode == 2:
                w[i] = wfix[lo + i]
            else:
                w[i] = 1.0 / (v[lo + i] + t2)
            S[kk[i]] += w[i]
            Sy[kk[i]] += w[i] * zeta[lo + i]
        for r in range(K):
            mu[r] = Sy[r] / S[r]
            rss[r] = 0.0
            tss[r] = 0.0
        for i in range(n):
            r = kk[i]
            x = zeta[lo + i] - mu[r]
            rss[r] += w[i] * x * x
            tss[r] += w[i] * zeta[lo + i] * zeta[lo + i]
        full = False
        for i in range(n):
            r = kk[i]
            h = w[i] / S[r]
            if 1.0 - h <= 0.0:
                full = True
                break
            a_i = 1.0 / np.sqrt(1.0 - h)
            b_i = a_i * h
            if rss[r] <= RESID_TOL * RESID_TOL * tss[r]:
                u[i] = 0.0
            else:
                u[i] = b_i * (zeta[lo + i] - mu[r])
            g[i] = h / S[r]
            psi[i] = b_i / np.sqrt(S[r])
        if full:
            status[e] = 2
            continue

        # donor sums: V and the matrix Z of the degrees of freedom
        for r in range(K):
            for l in range(K):
                V[r, l] = 0.0
                GG[r, l] = 0.0
                PP[r, l] = 0.0
                PS[r, l] = 0.0
        for d in range(J):
            for a in range(start[d], start[d + 1]):
                i = order[a]
                r = kk[i]
                for b in range(start[d], a + 1):
                    i2 = order[b]
                    l = kk[i2]
                    x1 = u[i] * u[i2]
                    x2 = g[i] * g[i2]
                    x3 = psi[i] * psi[i2]
                    V[r, l] += x1
                    GG[r, l] += x2
                    PP[r, l] += x3 * x3
                    PS[r, l] += x3
                    if l != r:
                        V[l, r] += x1
                        GG[l, r] += x2
                        PP[l, r] += x3 * x3
                        PS[l, r] += x3
        for r in range(K):
            for l in range(K):
                Z[r, l] = GG[r, l] - PP[r, l] + PS[r, l] * PS[r, l]

        e_tau2[e] = t2
        e_q[e] = q_het
        for r in range(K):
            s_mu[base + r] = mu[r]
        if K < 2:
            continue

        # contrasts: each state against the unweighted mean of the others
        other = -1.0 / (K - 1)
        for r in range(K):
            for l in range(K):
                c[l] = other
            c[r] = 1.0
            delta = 0.0
            var = 0.0
            num = 0.0
            den = 0.0
            for l in range(K):
                delta += c[l] * mu[l]
                num += c[l] * c[l] / S[l]
                for l2 in range(K):
                    var += c[l] * c[l2] * V[l, l2]
                    den += c[l] * c[l] * c[l2] * c[l2] * Z[l, l2]
            s_delta[base + r] = delta
            s_se[base + r] = np.sqrt(var) if var > 0 else 0.0
            if den > 0:
                s_df[base + r] = num * num / den

        # omnibus: Wald statistic of the differences from the last state, by Cholesky, and eta
        q = K - 1
        for a in range(q):
            dvec[a] = mu[a] - mu[q]
            for b in range(q):
                A[a, b] = V[a, b] - V[a, q] - V[q, b] + V[q, q]
            adiag[a] = A[a, a]
        solved = True
        for a in range(q):
            x = A[a, a]
            for l in range(a):
                x -= A[a, l] * A[a, l]
            if not x > PIVOT_TOL * adiag[a]:
                solved = False
                break
            A[a, a] = np.sqrt(x)
            for b in range(a + 1, q):
                y = A[b, a]
                for l in range(a):
                    y -= A[b, l] * A[a, l]
                A[b, a] = y / A[a, a]
        if solved:
            q_wald = 0.0
            for a in range(q):
                x = dvec[a]
                for l in range(a):
                    x -= A[a, l] * dvec[l]
                dvec[a] = x / A[a, a]
                q_wald += dvec[a] * dvec[a]
            e_wald[e] = q_wald
        s_tot = 0.0
        for r in range(K):
            s_tot += S[r]
        sum_var = 0.0
        for r in range(K):
            p_rr = S[r] - S[r] * S[r] / s_tot
            for l in range(K):
                p_ll = S[l] - S[l] * S[l] / s_tot
                p_rl = -S[r] * S[l] / s_tot
                if r == l:
                    p_rl += S[r]
                sum_var += Z[r, l] * (p_rr * p_ll + p_rl * p_rl)
        if sum_var > 0:
            e_eta[e] = q * (q + 1.0) / sum_var

        # C score
        mean = 0.0
        for r in range(K):
            mean += mu[r]
        mean /= K
        ss = 0.0
        tr = 0.0
        tot = 0.0
        for r in range(K):
            ss += (mu[r] - mean) * (mu[r] - mean)
            tr += V[r, r]
            for l in range(K):
                tot += V[r, l]
        e_cs[e] = (ss - (tr - tot / K)) / (K - 1)

    return status, e_k, e_j, e_tau2, e_q, e_wald, e_eta, e_cs, state_ptr, s_code, s_rows, s_mu, s_delta, s_se, s_df


def _codes(a, name: str) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Indices in [0, n) of integer codes: the codes themselves when they are small and non-negative, otherwise
    their ranks, with the sorted codes to map the indices back."""
    a = np.asarray(a)
    if a.size and a.dtype.kind not in "iu":
        raise ValueError(f"{name} must hold integer codes")
    a = np.ascontiguousarray(a, dtype=np.int64)
    if a.size == 0:
        return a, None, 1
    if a.min() >= 0 and a.max() < CODE_MAX:
        return a, None, int(a.max()) + 1
    values, inverse = np.unique(a, return_inverse=True)
    return np.ascontiguousarray(inverse, dtype=np.int64), values, values.size


def fit_many(zeta, v, state, donor, edge_ptr, m: float = M_FISHER_Z, *, tau2=None, weights=None) -> ManyFits:
    """The stage-2 fits, contrasts and omnibus tests of many edges in one call (the compiled kernel of
    ``sim.cond_s4b``): the rows of edge i are ``edge_ptr[i]:edge_ptr[i + 1]`` of ``zeta``, ``v``, ``state`` and
    ``donor``.  Per edge and state it returns what :func:`contrast` returns for that state (at margin ``m``) and
    per edge what :func:`omnibus` (equal state means) and :func:`c_score` return, and agrees with them to 1e-10.
    ``tau2`` (a value or one per edge) and ``weights`` (one per row) have the meaning they have in :func:`fit`.
    A failed fit is reported in ``ok`` and ``status``, with NaN estimates, as in :func:`fit`.
    """
    m = _margin(m)
    zeta = np.ascontiguousarray(zeta, dtype=np.float64)
    v = np.ascontiguousarray(v, dtype=np.float64)
    edge_ptr = np.ascontiguousarray(edge_ptr, dtype=np.int64)
    sidx, s_values, n_sc = _codes(state, "state")
    didx, _, n_dc = _codes(donor, "donor")
    if not (zeta.ndim == v.ndim == sidx.ndim == didx.ndim == edge_ptr.ndim == 1):
        raise ValueError("zeta, v, state, donor and edge_ptr must be one-dimensional")
    if not (zeta.size == v.size == sidx.size == didx.size):
        raise ValueError("zeta, v, state and donor must have the same length")
    if edge_ptr.size < 1 or edge_ptr[0] != 0 or edge_ptr[-1] != zeta.size or np.any(np.diff(edge_ptr) < 0):
        raise ValueError("edge_ptr must rise from 0 to the number of rows")
    n_edges = edge_ptr.size - 1
    if tau2 is not None and weights is not None:
        raise ValueError("give tau2 or weights, not both")
    mode, tau2_fix, wfix = 0, np.zeros(1), np.zeros(1)
    if tau2 is not None:
        mode = 1
        tau2_fix = np.ascontiguousarray(np.broadcast_to(np.asarray(tau2, dtype=np.float64), (n_edges,)))
    if weights is not None:
        mode = 2
        wfix = np.ascontiguousarray(weights, dtype=np.float64)
        if wfix.shape != zeta.shape:
            raise ValueError("weights must have one entry per row")

    (status, n_states, n_donors, tau2_hat, q_het, q_wald, eta, cs, state_ptr, s_code, s_rows, mu, delta, se,
     df) = _kernel(zeta, v, sidx, didx, edge_ptr, n_sc, n_dc, mode, tau2_fix, wfix)
    if np.any(status == 3):
        bad = int(np.flatnonzero(status == 3)[0])
        raise ValueError(f"a donor has two rows in one state (edge {bad}): stage 2 takes one donor-state value per "
                         "donor and state")
    n = int(state_ptr[-1])
    s_code, s_rows, mu, delta, se, df = (np.ascontiguousarray(a[:n]) for a in (s_code, s_rows, mu, delta, se, df))
    if s_values is not None:
        s_code = s_values[s_code]

    # contrasts: t, p-values and interval, as _contrast_stats
    t, p, lo, hi, p_treat = (np.full(n, np.nan) for _ in range(5))
    good = np.isfinite(delta) & np.isfinite(se) & (se > 0) & np.isfinite(df) & (df > 0)
    d_, s_, f_ = delta[good], se[good], df[good]
    t_ = d_ / s_
    at = np.abs(t_)
    half = stdtrit(f_, 1.0 - ALPHA / 2.0) * s_
    shift = m / s_
    t[good] = t_
    p[good] = 2.0 * stdtr(f_, -at)
    lo[good] = d_ - half
    hi[good] = d_ + half
    p_treat[good] = np.minimum(1.0, stdtr(f_, -(at - shift)) + stdtr(f_, -(at + shift)))
    testable = np.isfinite(df) & (df >= DF_MIN - DF_TOL)

    # omnibus: F, df and p, as _omnibus_stats
    q = n_states - 1
    df2 = eta - q + 1.0
    exists = np.isfinite(q_wald) & np.isfinite(eta) & (df2 > 0)     # no statistic without denominator df
    F = np.full(n_edges, np.nan)
    p_omnibus = np.full(n_edges, np.nan)
    F[exists] = df2[exists] * q_wald[exists] / (eta[exists] * q[exists])
    p_omnibus[exists] = fdtrc(q[exists], df2[exists], F[exists])
    omnibus_testable = np.isfinite(df2) & (df2 >= DF_MIN - DF_TOL)

    return ManyFits(ok=status == 0, status=status, n_states=n_states, n_rows=np.diff(edge_ptr), n_donors=n_donors,
                    tau2=tau2_hat, Q=q_het, c_score=cs, F=F, df1=q, df2=df2, p_omnibus=p_omnibus, eta=eta,
                    omnibus_testable=omnibus_testable, state_ptr=state_ptr,
                    edge=np.repeat(np.arange(n_edges), np.diff(state_ptr)), state=s_code, rows=s_rows, mu=mu,
                    delta=delta, se=se, df=df, t=t, p=p, lo=lo, hi=hi, p_treat=p_treat, testable=testable)
