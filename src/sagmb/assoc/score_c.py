"""C4 property C: the conditionality score C of an edge in a donor half.

Keys followed (``PRESPECIFIED``): ``assoc.score_c`` (the formula, the states that enter a half's fit, the missing
score for K < 2, negative values kept, unit test (i)), ``cond.stage2`` (the working model of the application
form: one row per donor and state, weights 1 / (v + tau^2), state means, CR2 covariance clustered on donor) and
the arm-H sentences of ``sim.assoc_dgp`` on C ("C^(h)_e is computed by the formula of assoc.score_c on the half's
donors.  The weights are 1/(v + tau^2) with the true tau^2 and v, and V_e is the model covariance from the true
variance components (CR2 is not run in the simulation), with multiplicity weights in bootstrap replicates").

The formula
-----------
With K the number of states that enter, mu the K state means and V their covariance,

    C = (K - 1)^-1 [mu' P_K mu - tr(P_K V)],    P_K = I_K - 1 1' / K,

that is, the between-state variance of the estimated means minus its bias under the covariance V
(:func:`formula`, one edge or a batch).  C is missing (NaN) when K < 2 and is never truncated at 0.

Rows, and the states that enter
-------------------------------
A row is a donor-state value of an edge: one per eligible state k of the edge (eligible in the full data at
J_min) and donor j with an eligible unit of k for the edge.  A state enters the fit of a half when at least 2
distinct donors of the half have a row in it.  The copies of a donor in a bootstrap replicate are one donor.

Three forms
-----------
* **Application, no copies** (:func:`fit_half`, :func:`score_fit`, :func:`score_half`,
  :func:`score_half_many`): the rows of the half's donors in the entering states go to the stage-2 fit of
  ``sagmb.cond.stage2`` (moment tau^2 unless one is given), and C is its ``c_score``: the formula with the CR2
  covariance of the same fit.  The full-data C_e is the same fit on all donors.
* **Application, with copies** (a bootstrap replicate, in which the rows of a donor enter tau^2 and the bread
  with its multiplicity m_j and its cluster score is multiplied by m_j): **not built here**.  It needs a stage-2
  fit with donor multiplicities, which ``sagmb.cond.stage2`` does not have; it belongs to the application stage,
  together with unit test (ii) of ``assoc.score_c``.
* **Model covariance** (:func:`model_scores`, :func:`model_parts`; arm H of the simulation): the donor-state
  values follow zeta_jk = mu_k + b_j + u_jk + e_jk with var(b) = ``var_b`` (one effect per donor, shared by its
  states), var(u) = ``var_u`` and var(e_jk) = v_jk, independent across donors.  With m_j the multiplicity of
  donor j in the half (0 = absent), tau^2 = var_b + var_u, w_jk = 1 / (v_jk + tau^2) and W_k = sum_j m_j w_jk over
  the half's donors with a row in k:

      mu^_k = sum_j m_j w_jk zeta_jk / W_k,
      Cov(mu^_k, mu^_k') = var_b sum_j m_j^2 w_jk w_jk' / (W_k W_k')      (donors with a row in both states),
      Var(mu^_k) = that sum at k' = k, plus sum_j m_j^2 w_jk^2 (var_u + v_jk) / W_k^2   (= sum_j m_j^2 w_jk / W_k^2),

  and C is the formula with this covariance, so that C is unbiased for the between-state variance of the true
  means of the entering states, (K - 1)^-1 sum_k (mu_k - mean mu)^2, whatever the multiplicities.  A copy
  repeats the donor's values, hence m_j in the mean and m_j^2 in the covariance.

Scaling in lambda
-----------------
When the within variances and both variance components are proportional to one number lambda, the ratios
m_j w_jk / W_k do not depend on it.  For zeta = mu + sqrt(lambda) x, with x the noise at lambda = 1,

    C(lambda) = c0 + sqrt(lambda) c1 + lambda c2,

where c0 is the between-state variance of the true means of the entering states, c1 twice their centred cross
product with the weighted means of the noise, divided by K - 1, and c2 the score of the noise alone at
lambda = 1 (:func:`model_parts`, :func:`combine`).  One pass therefore serves every lambda of a calibration.

The kernel
----------
:func:`model_scores` and :func:`model_parts` evaluate every edge and half in one compiled loop, parallel over
edges.  The rows of an edge do not depend on the half, so each edge is unpacked once into dense vectors over
donors, one per state, and a half then costs four dot products per state with its multiplicity vector, one
division per state, and one short dot product per donor of the half; nothing is allocated per edge or half.
The compiler may reorder and fuse the terms of these sums (vector code): a result can differ from another
order of summation in its last digits, and is the same from run to run and for any number of threads.  The rows
are passed as a boolean array (edges, states, donors) or, built once per structure, in the compact form
:class:`Rows` of :func:`compact`.  The kernel keeps the donors of a state as the bits of one integer: at most 62
donors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from ..cond import stage2

MAX_DONORS = 62          # the donors of a state are the bits of one signed 64-bit integer in the kernel
_TASKS = 64              # parallel tasks of the kernel; task t takes the edges t, t + 64, ... (even loads)
_FASTMATH = {"reassoc", "contract"}      # sums may be reordered and fused; NaN and infinity keep their meaning


# ----------------------------------------------------------------------------
# The formula
# ----------------------------------------------------------------------------


def formula(mu, V, enter=None):
    """C = (K - 1)^-1 [mu' P_K mu - tr(P_K V)] with P_K = I_K - 1 1' / K (``assoc.score_c``).

    ``mu`` has shape (..., S) and ``V`` (..., S, S).  ``enter`` (..., S), boolean, marks the states that enter
    (all of them when it is None); K is their number, and the entries of ``mu`` and ``V`` of the other states are
    not read (they may be NaN).  Returns a float for one edge (``mu`` one-dimensional), otherwise an array of
    shape ``mu.shape[:-1]``.  NaN where K < 2; negative values are kept.
    """
    mu = np.asarray(mu, dtype=float)
    V = np.asarray(V, dtype=float)
    if mu.ndim < 1 or V.shape != mu.shape + mu.shape[-1:]:
        raise ValueError(f"mu of shape (..., S) needs V of shape (..., S, S), not {mu.shape} and {V.shape}")
    if enter is None:
        enter = np.ones(mu.shape, dtype=bool)
    else:
        enter = np.asarray(enter)
        if enter.dtype != bool or enter.shape != mu.shape:
            raise ValueError("enter must be a boolean array of the shape of mu")
    K = enter.sum(axis=-1)
    safe = np.maximum(K, 2)
    mean = np.where(enter, mu, 0.0).sum(axis=-1) / safe
    d = np.where(enter, mu - mean[..., None], 0.0)
    both = enter[..., :, None] & enter[..., None, :]
    Vin = np.where(both, V, 0.0)
    trace = np.trace(Vin, axis1=-2, axis2=-1)
    c = ((d * d).sum(axis=-1) - (trace - Vin.sum(axis=(-2, -1)) / safe)) / (safe - 1)
    c = np.where(K >= 2, c, np.nan)
    return float(c) if mu.ndim == 1 else c


# ----------------------------------------------------------------------------
# Application form without copies: the stage-2 fit of a half
# ----------------------------------------------------------------------------


def _edge_of_rows(n_rows: int, edge_ptr) -> tuple[np.ndarray, np.ndarray]:
    if edge_ptr is None:
        return np.zeros(n_rows, dtype=np.int64), np.array([0, n_rows], dtype=np.int64)
    ptr = np.asarray(edge_ptr, dtype=np.int64)
    if ptr.ndim != 1 or ptr.size < 1 or ptr[0] != 0 or ptr[-1] != n_rows or np.any(np.diff(ptr) < 0):
        raise ValueError("edge_ptr must rise from 0 to the number of rows")
    return np.repeat(np.arange(ptr.size - 1, dtype=np.int64), np.diff(ptr)), ptr


def entering_rows(state, donor, half_donors=None, edge_ptr=None) -> np.ndarray:
    """The rows that enter the fit of a half (``assoc.score_c``), as a boolean array over the rows.

    ``state`` and ``donor`` are the integer codes of the rows (the donor-state values of the edge's eligible
    states), and the rows of edge i are ``edge_ptr[i]:edge_ptr[i + 1]`` (one edge when ``edge_ptr`` is None).
    ``half_donors`` holds the donor codes of the half (None: every donor, the full data).  A row enters when its
    donor is in the half and at least 2 distinct donors of the half have a row in its state for its edge.
    """
    state = np.asarray(state)
    donor = np.asarray(donor)
    if state.ndim != 1 or donor.shape != state.shape:
        raise ValueError("state and donor must be one-dimensional and of the same length")
    for name, a in (("state", state), ("donor", donor)):
        if a.size and a.dtype.kind not in "iu":
            raise ValueError(f"{name} must hold integer codes")
    n = state.size
    edge, ptr = _edge_of_rows(n, edge_ptr)
    in_half = np.ones(n, dtype=bool) if half_donors is None else np.isin(donor, np.asarray(half_donors))
    if n == 0:
        return in_half
    s_idx = np.unique(state, return_inverse=True)[1].astype(np.int64)
    d_idx = np.unique(donor, return_inverse=True)[1].astype(np.int64)
    n_s, n_d = int(s_idx.max()) + 1, int(d_idx.max()) + 1
    edge_state = edge * n_s + s_idx
    distinct = np.unique(edge_state[in_half] * n_d + d_idx[in_half]) // n_d      # one entry per distinct donor
    n_donors = np.bincount(distinct, minlength=(ptr.size - 1) * n_s)
    return in_half & (n_donors[edge_state] >= 2)


def fit_half(zeta, v, state, donor, half_donors=None, *, tau2: float | None = None) -> stage2.Fit:
    """The stage-2 fit of one edge on a half without copies: ``sagmb.cond.stage2.fit`` on the rows of
    :func:`entering_rows`.  ``zeta`` and ``v`` are the donor-state values and their variances, one row per donor
    and state; ``tau2`` fixes the heterogeneity variance in place of the moment estimate.  With no entering
    state the fit has ``ok = False``.  A half with copies needs a fit with multiplicities, which does not exist
    (module docstring)."""
    zeta = np.asarray(zeta, dtype=float)
    v = np.asarray(v, dtype=float)
    state = np.asarray(state)
    donor = np.asarray(donor)
    keep = entering_rows(state, donor, half_donors)
    if zeta.shape != keep.shape or v.shape != keep.shape:
        raise ValueError("zeta, v, state and donor must have the same length")
    return stage2.fit(zeta[keep], v[keep], state[keep], donor[keep], tau2=tau2)


def score_fit(fit_: stage2.Fit) -> float:
    """C of a stage-2 fit: the formula with the fit's state means and their CR2 covariance
    (``sagmb.cond.stage2.c_score``); NaN when the fit failed or holds fewer than 2 states."""
    return stage2.c_score(fit_)


def score_half(zeta, v, state, donor, half_donors=None, *, tau2: float | None = None) -> float:
    """C^(h)_e of one edge on a half without copies (the full-data C_e when ``half_donors`` is None):
    :func:`score_fit` of :func:`fit_half`."""
    return score_fit(fit_half(zeta, v, state, donor, half_donors, tau2=tau2))


def score_half_many(zeta, v, state, donor, edge_ptr, half_donors=None, *, tau2=None) -> np.ndarray:
    """C^(h)_e of many edges on a half without copies, by the compiled stage-2 kernel
    (``sagmb.cond.stage2.fit_many``); the rows of edge i are ``edge_ptr[i]:edge_ptr[i + 1]``.  ``tau2`` is None
    (moment estimate), a value or one value per edge.  Returns an array (n_edges,), NaN where fewer than 2 states
    enter or the fit failed.  Agrees with :func:`score_half` edge by edge."""
    zeta = np.asarray(zeta, dtype=float)
    v = np.asarray(v, dtype=float)
    state = np.asarray(state)
    donor = np.asarray(donor)
    keep = entering_rows(state, donor, half_donors, edge_ptr)
    if zeta.shape != keep.shape or v.shape != keep.shape:
        raise ValueError("zeta, v, state and donor must have the same length")
    edge, ptr = _edge_of_rows(keep.size, edge_ptr)
    n_edges = ptr.size - 1
    kept_ptr = np.concatenate(([0], np.cumsum(np.bincount(edge[keep], minlength=n_edges)))).astype(np.int64)
    fits = stage2.fit_many(zeta[keep], v[keep], state[keep], donor[keep], kept_ptr, tau2=tau2)
    return np.where(fits.ok & (fits.n_states >= 2), fits.c_score, np.nan)


# ----------------------------------------------------------------------------
# Model-covariance form: the rows of a structure in compact form
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Rows:
    """The rows of a structure: its eligible (edge, state, donor) triples, sorted by edge, then state, then donor.

    ``ptr`` (n_edges + 1,): the rows of edge e are ``ptr[e]:ptr[e + 1]``; ``edge``, ``state`` and ``donor``
    (n_rows,), int64, are the indices of each row.  An array with one value per row, in this order, is the
    compact form of an (n_edges, n_states, n_donors) array (:meth:`gather`, :meth:`scatter`).  Build it with
    :func:`compact`: the kernel relies on the order.
    """

    n_edges: int
    n_states: int
    n_donors: int
    ptr: np.ndarray
    edge: np.ndarray
    state: np.ndarray
    donor: np.ndarray

    @property
    def n_rows(self) -> int:
        return int(self.edge.size)

    @property
    def shape(self) -> tuple[int, int, int]:
        """(n_edges, n_states, n_donors), the shape of the dense form."""
        return self.n_edges, self.n_states, self.n_donors

    def gather(self, dense) -> np.ndarray:
        """The values of an (n_edges, n_states, n_donors) array at the rows, shape (n_rows,)."""
        dense = np.asarray(dense)
        if dense.shape != self.shape:
            raise ValueError(f"expected shape {self.shape}, not {dense.shape}")
        return dense[self.edge, self.state, self.donor]

    def scatter(self, values, fill: float = np.nan) -> np.ndarray:
        """The (n_edges, n_states, n_donors) array that holds ``values`` (n_rows,) at the rows and ``fill``
        elsewhere."""
        values = np.asarray(values, dtype=float)
        if values.shape != (self.n_rows,):
            raise ValueError(f"expected {self.n_rows} values, one per row")
        dense = np.full(self.shape, fill, dtype=float)
        dense[self.edge, self.state, self.donor] = values
        return dense

    def mask(self) -> np.ndarray:
        """The boolean eligibility array (n_edges, n_states, n_donors)."""
        dense = np.zeros(self.shape, dtype=bool)
        dense[self.edge, self.state, self.donor] = True
        return dense


def compact(elig) -> Rows:
    """The compact form of a boolean eligibility array (n_edges, n_states, n_donors): ``elig[e, k, j]`` says that
    donor j has an eligible unit of state k for edge e (and k is an eligible state of e).  Built once per
    structure."""
    elig = np.asarray(elig)
    if elig.ndim != 3 or elig.dtype != bool:
        raise ValueError("elig must be a boolean array of shape (n_edges, n_states, n_donors)")
    n_edges, n_states, n_donors = elig.shape
    edge, state, donor = (np.ascontiguousarray(a, dtype=np.int64) for a in np.nonzero(elig))
    ptr = np.concatenate(([0], np.cumsum(np.bincount(edge, minlength=n_edges)))).astype(np.int64)
    return Rows(n_edges=n_edges, n_states=n_states, n_donors=n_donors, ptr=ptr, edge=edge, state=state, donor=donor)


def _rows(rows) -> Rows:
    return rows if isinstance(rows, Rows) else compact(rows)


def _values(x, rows: Rows, name: str) -> np.ndarray:
    """One float64 value per row from a compact (n_rows,) or a dense (n_edges, n_states, n_donors) array; the
    values at the rows must be finite (the kernel multiplies the value of an absent donor by 0)."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape == (rows.n_rows,):
        x = np.ascontiguousarray(x)
    elif x.shape == rows.shape:
        x = np.ascontiguousarray(x[rows.edge, rows.state, rows.donor])
    else:
        raise ValueError(f"{name} must have shape {rows.shape} or ({rows.n_rows},), one value per row; it has "
                         f"{x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be finite at every row")
    return x


def _halves(mult, n_donors: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per half, from the multiplicity matrix (n_donors, H): the multiplicities as an (H, D) array, the pointer
    and the list of its donors, and the donors as the bits of an integer."""
    m = np.asarray(mult, dtype=np.float64)
    if m.ndim == 1:
        m = m[:, None]
    if m.ndim != 2 or m.shape[0] != n_donors:
        raise ValueError(f"the multiplicity matrix must have shape ({n_donors}, H), not {m.shape}")
    if not np.all(np.isfinite(m)) or np.any(m < 0):
        raise ValueError("multiplicities must be finite and >= 0 (0 = the donor is not in the half)")
    if n_donors > MAX_DONORS:
        raise ValueError(f"the kernel takes at most {MAX_DONORS} donors, not {n_donors}")
    m_rows = np.ascontiguousarray(m.T)                                # (H, D)
    present = m_rows > 0
    h_ptr = np.concatenate(([0], np.cumsum(present.sum(axis=1)))).astype(np.int64)
    h_donor = np.ascontiguousarray(np.nonzero(present)[1], dtype=np.int64)
    h_bits = (present.astype(np.int64) << np.arange(n_donors, dtype=np.int64)).sum(axis=1).astype(np.int64)
    return m_rows, h_ptr, h_donor, h_bits


def _weights(rows: Rows, v, var_b: float, var_u: float) -> tuple[np.ndarray, float]:
    """The weight 1 / (v + tau^2) of each row, tau^2 = var_b + var_u, and var_b as a float."""
    var_b, var_u = float(var_b), float(var_u)
    if not (math.isfinite(var_b) and math.isfinite(var_u) and var_b >= 0 and var_u >= 0):
        raise ValueError("var_b and var_u must be finite and >= 0")
    v = np.asarray(v, dtype=np.float64)
    if v.shape != (rows.n_states, rows.n_donors):
        raise ValueError(f"v must have shape {(rows.n_states, rows.n_donors)} (states, donors), not {v.shape}")
    total = v[rows.state, rows.donor] + (var_b + var_u)
    if not np.all(np.isfinite(total)) or np.any(total <= 0):
        raise ValueError("v + var_b + var_u must be finite and > 0 in every (state, donor) that has a row")
    return np.ascontiguousarray(1.0 / total), var_b


def n_entering(rows, mult) -> np.ndarray:
    """K of every edge and half: the number of states that enter, int16 (n_edges, H).  A state enters when at
    least 2 distinct donors with a positive multiplicity in the half have a row in it.  ``rows`` is a
    :class:`Rows` or a boolean array (n_edges, n_states, n_donors); ``mult`` the multiplicity matrix
    (n_donors, H)."""
    rows = _rows(rows)
    m_rows, _, _, _ = _halves(mult, rows.n_donors)
    present = (m_rows > 0).astype(np.float32)                         # (H, D)
    out = np.zeros((rows.n_edges, present.shape[0]), dtype=np.int16)
    for k in range(rows.n_states):
        at = rows.state == k
        has = np.zeros((rows.n_edges, rows.n_donors), dtype=np.float32)
        has[rows.edge[at], rows.donor[at]] = 1.0
        out += (has @ present.T) >= 2.0
    return out


# ----------------------------------------------------------------------------
# Model-covariance form: the kernel
# ----------------------------------------------------------------------------


@njit(cache=True, parallel=True, error_model="numpy", fastmath=_FASTMATH)
def _kernel(ptr, r_state, r_donor, r_w, r_x, n_states, m_rows, h_ptr, h_donor, h_bits, var_b, mu, parts,
            out, out0, out1):                                          # pragma: no cover (compiled)
    """C of every edge and half under the model covariance (module docstring).

    Rows ``ptr[e]:ptr[e + 1]`` of edge e, sorted by state then donor, with state ``r_state``, donor ``r_donor``,
    weight ``r_w`` = 1 / (v + tau^2) and value ``r_x``.  Halves: ``m_rows`` (H, D) the multiplicities; the
    donors of half h are ``h_donor[h_ptr[h]:h_ptr[h + 1]]`` and the bits of ``h_bits[h]``.  Writes ``out``
    (n_edges, H): the score of the values ``r_x``.  With ``parts``, ``mu`` (n_edges, n_states) holds true state
    means and ``out0``, ``out1`` receive c0 and c1 of the module docstring (``r_x`` is then the noise and ``out``
    is c2).

    Per state of a half: W = sum m w, N = sum m w x, T = sum m^2 w and Q = sum m^2 w^2 over the donors, so that
    mu^ = N / W, Var(mu^) = T / W^2 (w (v + tau^2) = 1), and the covariances of the states sum to
    var_b [sum_j m_j^2 (sum_k w_jk / W_k)^2 - sum_k Q_k / W_k^2] over the pairs k != k'.  Sums of squares about a
    mean are taken about the first entering state (the pivot) in one pass: sum (x - mean)^2 =
    sum d^2 - (sum d)^2 / K with d = x - pivot.
    """
    n_edges = ptr.size - 1
    n_halves, D = m_rows.shape
    S = n_states
    n_tasks = min(n_edges, _TASKS)
    for task in prange(n_tasks):
        ew = np.zeros((S, D))             # w of the row (local state, donor), 0 where there is no row
        ex = np.zeros((S, D))             # w x value
        e2 = np.zeros((S, D))             # w^2
        et = np.zeros((D, S))             # w again, donor-major: (donor, local state)
        e_bits = np.zeros(S, np.int64)    # the donors with a row in each local state, as bits
        k_of = np.zeros(S, np.int64)      # the state index of each local state
        inv = np.zeros(S)                 # 1 / W_k of an entering state, 0 otherwise
        mt = np.zeros(S)                  # true mean of each local state (parts)
        for e in range(task, n_edges, n_tasks):
            # unpack the edge: one dense vector over donors per state that has a row
            ew[:, :] = 0.0
            ex[:, :] = 0.0
            e2[:, :] = 0.0
            et[:, :] = 0.0
            ke = 0
            last = -1
            for i in range(ptr[e], ptr[e + 1]):
                k = r_state[i]
                if k != last:
                    k_of[ke] = k
                    e_bits[ke] = 0
                    ke += 1
                    last = k
                kk = ke - 1
                j = r_donor[i]
                w = r_w[i]
                ew[kk, j] = w
                ex[kk, j] = w * r_x[i]
                e2[kk, j] = w * w
                et[j, kk] = w
                e_bits[kk] |= np.int64(1) << j
            if parts:
                for kk in range(ke):
                    mt[kk] = mu[e, k_of[kk]]
            for h in range(n_halves):
                hb = h_bits[h]
                K = 0
                piv_x = 0.0
                sum_d = 0.0
                sum_dd = 0.0
                piv_t = 0.0
                sum_t = 0.0
                sum_tt = 0.0
                sum_td = 0.0
                tr_v = 0.0                # sum_k T_k / W_k^2 = tr V
                sum_q = 0.0               # sum_k Q_k / W_k^2
                for kk in range(ke):
                    both = e_bits[kk] & hb
                    if (both & (both - 1)) == 0:          # fewer than 2 distinct donors: the state stays out
                        inv[kk] = 0.0
                        continue
                    W = 0.0
                    N = 0.0
                    T = 0.0
                    Q = 0.0
                    for j in range(D):
                        m = m_rows[h, j]
                        W += m * ew[kk, j]
                        N += m * ex[kk, j]
                        m *= m
                        T += m * ew[kk, j]
                        Q += m * e2[kk, j]
                    iw = 1.0 / W
                    inv[kk] = iw
                    x = N * iw
                    if K == 0:
                        piv_x = x
                    d = x - piv_x
                    sum_d += d
                    sum_dd += d * d
                    tr_v += T * iw * iw
                    sum_q += Q * iw * iw
                    if parts:
                        if K == 0:
                            piv_t = mt[kk]
                        t = mt[kk] - piv_t
                        sum_t += t
                        sum_tt += t * t
                        sum_td += t * d
                    K += 1
                if K < 2:
                    out[e, h] = np.nan
                    if parts:
                        out0[e, h] = np.nan
                        out1[e, h] = np.nan
                    continue
                # sum over the half's donors of m^2 (sum_k w_jk / W_k)^2
                off = 0.0
                for a in range(h_ptr[h], h_ptr[h + 1]):
                    j = h_donor[a]
                    g = 0.0
                    for kk in range(ke):
                        g += inv[kk] * et[j, kk]
                    g *= m_rows[h, j]
                    off += g * g
                # tr(P V) = (1 - 1/K) tr V - (1/K) sum_{k != k'} V_kk',  sum_{k != k'} V_kk' = var_b (off - sum_q)
                rk = 1.0 / K
                rk1 = 1.0 / (K - 1)
                tr_pv = (1.0 - rk) * tr_v - var_b * (off - sum_q) * rk
                out[e, h] = (sum_dd - sum_d * sum_d * rk - tr_pv) * rk1
                if parts:
                    out0[e, h] = (sum_tt - sum_t * sum_t * rk) * rk1
                    out1[e, h] = 2.0 * (sum_td - sum_t * sum_d * rk) * rk1


def model_scores(zeta, rows, v, var_b: float, var_u: float, mult) -> np.ndarray:
    """C of every edge and half by the formula with the model covariance of the weighted state means (arm H of
    ``sim.assoc_dgp``; module docstring).

    ``zeta``: the donor-state values, (n_edges, n_states, n_donors) (read at the rows only) or (n_rows,) in the
    order of :class:`Rows`; finite at every row.  ``rows``: a :class:`Rows` or the boolean eligibility array
    (n_edges, n_states, n_donors).  ``v`` (n_states, n_donors): the within variance of a donor-state value, the
    same for every edge (read where a row exists).  ``var_b``: the variance of the donor effect shared by the
    states of a donor; ``var_u``: that of the donor-state effect; tau^2 = var_b + var_u.  ``mult``
    (n_donors, H): ``mult[j, h]`` = the copies of donor j in half h, 0 when absent (a column of ones is the full
    data; one half may be given as a vector).

    Returns float64 (n_edges, H); NaN where fewer than 2 states enter; negative values are kept.
    """
    rows = _rows(rows)
    x = _values(zeta, rows, "zeta")
    r_w, var_b = _weights(rows, v, var_b, var_u)
    m_rows, h_ptr, h_donor, h_bits = _halves(mult, rows.n_donors)
    out = np.empty((rows.n_edges, h_ptr.size - 1))
    none = np.empty((1, 1))
    _kernel(rows.ptr, rows.state, rows.donor, r_w, x, rows.n_states, m_rows, h_ptr, h_donor, h_bits, var_b,
            none, False, out, none, none)
    return out


def model_parts(mu, noise, rows, v, var_b: float, var_u: float, mult) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The three parts (c0, c1, c2), each float64 (n_edges, H), of the model-covariance score of
    zeta = mu + sqrt(lambda) noise at any lambda: C(lambda) = c0 + sqrt(lambda) c1 + lambda c2 (:func:`combine`).

    ``mu`` (n_edges, n_states): the true state means (read at the states with a row only).  ``noise``: the value
    b + u + e of every row at lambda = 1, dense or compact as ``zeta`` of :func:`model_scores`.  ``v``,
    ``var_b`` and ``var_u`` are the variances at lambda = 1.  The result at lambda equals
    ``model_scores(mu + sqrt(lambda) noise, rows, lambda v, lambda var_b, lambda var_u, mult)``.  c0 is the
    between-state variance of the true means of the states that enter the half (of fewer states than the edge
    has when one stays out).  All three are NaN where fewer than 2 states enter.
    """
    rows = _rows(rows)
    mu = np.ascontiguousarray(mu, dtype=np.float64)
    if mu.shape != (rows.n_edges, rows.n_states):
        raise ValueError(f"mu must have shape {(rows.n_edges, rows.n_states)} (edges, states), not {mu.shape}")
    if not np.all(np.isfinite(mu[rows.edge, rows.state])):
        raise ValueError("mu must be finite in every state that has a row")
    x = _values(noise, rows, "noise")
    r_w, var_b = _weights(rows, v, var_b, var_u)
    m_rows, h_ptr, h_donor, h_bits = _halves(mult, rows.n_donors)
    shape = (rows.n_edges, h_ptr.size - 1)
    c0, c1, c2 = np.empty(shape), np.empty(shape), np.empty(shape)
    _kernel(rows.ptr, rows.state, rows.donor, r_w, x, rows.n_states, m_rows, h_ptr, h_donor, h_bits, var_b,
            mu, True, c2, c0, c1)
    return c0, c1, c2


def combine(c0, c1, c2, lam: float) -> np.ndarray:
    """C at lambda from the parts of :func:`model_parts`: c0 + sqrt(lambda) c1 + lambda c2."""
    lam = float(lam)
    if not (math.isfinite(lam) and lam >= 0):
        raise ValueError(f"lambda must be finite and >= 0, not {lam}")
    return c0 + math.sqrt(lam) * c1 + lam * c2
