"""C4 gate: the within-property pilot quantities, the projection of the standard error, and the gate outcome.

Keys followed (``PRESPECIFIED``): ``assoc.gate`` (pilot quantities, projection, outcome and the columns of the gate
row), ``assoc.kappa_se_rule`` (SE^0 with a replicate's own pilot quantities), the application conditions of
``assoc.m_latent_rule`` (when a pair with M is not assessable) and ``sim.assoc_methods`` (the pilot quantities
that every simulated replicate records).

Pilot quantities (no quantity here combines the values of two properties: each icc is a function of one
property's half-scores, and a pair enters only through which edges have both scores):

* icc^X_T = sum_a [(sum_{e in a} x_e)^2 - sum_{e in a} x_e^2] / (P_T s_x^2) over the TFs a, for the half-score x
  of one half (the rank-inverse-normal score of a continuous property, the 0/1 indicator of a binary one),
  centred over the edges used, with P_T = sum_a n_a (n_a - 1) over those edges and s_x^2 = sum_e x_e^2 / n; the
  numerator is the sum of x_e x_e' over the ordered pairs of distinct edges of one TF.  icc^X_G is the same over
  targets (:func:`icc`).
* Per pair (:func:`pilot_pair`), the edges used in a split are the pair's edges: those with both scores in both
  halves of the split.  n, P_T and P_G are counted on them and averaged over the splits (n_XY is that n); each of
  the 2 x R values of an icc (two halves of R = 50 splits) is computed on them, set to 0 when negative, and the
  values are averaged.  Without missing scores every split uses every edge.
* deff^_XY = max(1, 1 + (P_T / n) icc^X_T icc^Y_T + (P_G / n) icc^X_G icc^Y_G).

Projection: SE^0 = sqrt(deff^ / (n - 3)) / sqrt(rel^_X rel^_Y) x f, with f = 1 for two continuous properties and
f = sqrt(p (1 - p)) / phi(Phi^-1(p)) for a pair with a binary property at mean half prevalence p; SE_z = k SE^0.
Projected TOST power at rho = 0 = max(0, 2 Phi(atanh(Delta) / SE_z - z_q) - 1), z_q = Phi^-1(1 - alpha / 3);
MDE = tanh((Phi^-1(1 - alpha / 6) + Phi^-1(0.80)) SE_z).  The normal quantiles are computed, not taken at their
printed roundings (2.128, 3.24, 0.674), so that the n needed for power 0.5 is the n at which the projected power
is 0.5.

:func:`gate_outcome` is the outcome as a pure function of the pilot quantities and of the values
app.assoc_reliability_floor, app.assoc_kappa_se, app.assoc_kappa_se_m, app.assoc_m_assessable and
app.assoc_m_pi_min; it returns the columns of the gate row and writes nothing.
"""
from __future__ import annotations

import math
from typing import Mapping, NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.special import ndtr, ndtri

from ..common import PRESPECIFIED

ALPHA = float(PRESPECIFIED["shared"]["alpha"])
DELTA = float(PRESPECIFIED["shared"]["margins"]["assoc_Delta_rho"])
E4_MIN_APPLICATION = 200          # |E4| below it: 'no_application'
E4_MIN = 500                      # criterion (a)
POWER_MIN = 0.5                   # criterion (c)
M_REL_MIN = 0.50                  # assoc.m_latent_rule: the smallest latent reliability of M simulated
X_REL_MIN = 0.25                  # assoc.m_latent_rule: the bound on the other property of a pair with M
PROPERTIES = ("C", "L", "M")
PAIRS = ("CL", "CM", "LM")
GATE_COLUMNS = ("outcome", "n_e4", "fail_a", "fail_b", "fail_c", "pair_assessable", "needed_pair", "needed_n",
                "needed_rel_prod")
_PHI_INV_HALF_POWER = float(ndtri(0.75))       # power 0.5: 2 Phi(x) - 1 = 0.5 at x = Phi^-1(0.75) (printed 0.674)


def is_none(value) -> bool:
    """True for an app value that is 'none' (the string, or None)."""
    return value is None or (isinstance(value, str) and value == "none")


# ----------------------------------------------------------------------------
# Node sharing: P_T, P_G and the icc of one property
# ----------------------------------------------------------------------------


class Nodes(NamedTuple):
    """The TF and target of every edge as indicator matrices (nodes x edges), built once per structure."""

    tf: sp.csr_matrix
    tg: sp.csr_matrix

    @property
    def n(self) -> int:
        return self.tf.shape[1]


def _indicator(group, n_groups: int | None) -> sp.csr_matrix:
    g = np.asarray(group)
    if g.ndim != 1 or g.dtype.kind not in "iu":
        raise ValueError("the node of every edge is a one-dimensional integer array")
    k = int(g.max()) + 1 if n_groups is None else int(n_groups)
    if g.size and (g.min() < 0 or g.max() >= k):
        raise ValueError("node index out of range")
    return sp.csr_matrix((np.ones(g.size), (g, np.arange(g.size))), shape=(k, g.size))


def nodes(tf, tg, n_T: int | None = None, n_G: int | None = None) -> Nodes:
    """Indicator matrices of the TF index ``tf`` and the target index ``tg`` of the edges (shape (n,) each)."""
    out = Nodes(_indicator(tf, n_T), _indicator(tg, n_G))
    if out.tf.shape[1] != out.tg.shape[1]:
        raise ValueError("tf and tg need one entry per edge")
    return out


def _as_indicator(group, n_groups: int | None = None) -> sp.csr_matrix:
    return group if sp.issparse(group) else _indicator(group, n_groups)


def shared_pairs(group, mask=None, n_groups: int | None = None):
    """P = sum_a n_a (n_a - 1), the ordered pairs of distinct edges that share a node, over all edges or, with a
    boolean ``mask`` of shape (n,) or (n, H), over the edges where it is true (one value per column)."""
    ind = _as_indicator(group, n_groups)
    if mask is None:
        cnt = np.asarray(ind.sum(axis=1)).ravel()
        return float(np.sum(cnt * (cnt - 1.0)))
    m = np.asarray(mask, dtype=float)
    cnt = ind @ m
    out = np.sum(cnt * (cnt - 1.0), axis=0)
    return float(out) if m.ndim == 1 else out


def _centred(x) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, bool]:
    """(centred scores with 0 where missing, n per column, the mask of the edges with a score or None when every
    edge has one, whether the input was one-dimensional)."""
    xa = np.asarray(x, dtype=float)
    one = xa.ndim == 1
    xa = xa[:, None] if one else xa
    if xa.ndim != 2:
        raise ValueError("x must be (n,) or (n, H) with the edges on axis 0")
    used = np.isfinite(xa)
    if used.all():
        return xa - xa.mean(axis=0), np.full(xa.shape[1], float(xa.shape[0])), None, one
    n = used.sum(axis=0).astype(float)
    mean = np.where(used, xa, 0.0).sum(axis=0) / np.maximum(n, 1.0)
    return np.where(used, xa - mean, 0.0), n, used, one


def _icc(xc: np.ndarray, n: np.ndarray, used: np.ndarray | None, ind: sp.csr_matrix) -> np.ndarray:
    if xc.shape[0] != ind.shape[1]:
        raise ValueError("x needs one row per edge")
    if used is None:
        cnt = np.asarray(ind.sum(axis=1)).ravel()
        p = np.full(xc.shape[1], float(np.sum(cnt * (cnt - 1.0))))
    else:
        cnt = ind @ used.astype(float)
        p = np.sum(cnt * (cnt - 1.0), axis=0)
    ss = np.einsum("ij,ij->j", xc, xc)
    sums = ind @ xc
    num = np.einsum("ij,ij->j", sums, sums) - ss
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(p > 0, num / (p * (ss / np.maximum(n, 1.0))), 0.0)
    return np.where(ss > 0, out, np.nan)


def icc(x, group, n_groups: int | None = None):
    """icc^X of the half-scores ``x`` over the nodes ``group`` (the TF or the target of each edge).

    ``x``: (n,) or (n, H), one column per half, NaN where the edge is not used; each column is centred over its
    edges that are used, P is counted on those edges and s_x^2 has the divisor n (their number).  ``group``: the
    node index of each edge, or its indicator matrix (``Nodes.tf`` or ``Nodes.tg``).  The value is not floored at
    0 here.  It is 0 when no two edges with a score share a node (P = 0: the term of deff^ vanishes) and NaN when
    the column has no variation (a half in which a binary property has prevalence 0 or 1 gives no quantity).
    """
    xc, n, used, one = _centred(x)
    out = _icc(xc, n, used, _as_indicator(group, n_groups))
    return float(out[0]) if one else out


def _floored_mean(values: np.ndarray) -> float:
    """Mean of the values set to 0 when negative; those without variation (NaN) are left out."""
    v = values[~np.isnan(values)]
    return float(np.mean(np.maximum(v, 0.0))) if v.size else math.nan


def mean_icc(x1, x2, group, n_groups: int | None = None) -> float:
    """The pilot icc of one property: the icc of each half of each split (``x1``, ``x2``: (n, R), half 1 and
    half 2), set to 0 when negative, averaged over the 2 R values (those without variation are left out)."""
    ind = _as_indicator(group, n_groups)
    return _floored_mean(np.concatenate([np.atleast_1d(icc(x1, ind)), np.atleast_1d(icc(x2, ind))]))


def mean_half_prevalence(m1, m2) -> float:
    """p, the mean over the 2 R halves of the prevalence of a 0/1 indicator (``m1``, ``m2``: (n, R); NaN = no
    score for the edge in that half)."""
    vals = [np.atleast_1d(np.nanmean(np.asarray(m, dtype=float), axis=0)) for m in (m1, m2)]
    return float(np.mean(np.concatenate(vals)))


# ----------------------------------------------------------------------------
# deff^ of a pair
# ----------------------------------------------------------------------------


def deff_hat(n, p_t, p_g, icc_x_t, icc_y_t, icc_x_g, icc_y_g):
    """deff^_XY = max(1, 1 + (P_T / n) icc^X_T icc^Y_T + (P_G / n) icc^X_G icc^Y_G)."""
    n = np.asarray(n, dtype=float)
    out = np.maximum(1.0, 1.0 + (p_t / n) * icc_x_t * icc_y_t + (p_g / n) * icc_x_g * icc_y_g)
    return float(out) if out.ndim == 0 else out


class PilotPair(NamedTuple):
    """Pilot quantities of one pair: ``n`` = n_XY, ``p_t`` and ``p_g`` (split means on the edges with both
    scores), the four pilot icc and deff^."""

    n: float
    p_t: float
    p_g: float
    icc_x_t: float
    icc_x_g: float
    icc_y_t: float
    icc_y_g: float
    deff: float


def pilot_pair(x1, x2, y1, y2, nd: Nodes) -> PilotPair:
    """The pilot quantities of the pair (X, Y) from its half-scores on the R splits.

    ``x1``, ``x2``, ``y1``, ``y2``: (n, R) arrays, half 1 and half 2 of each split, NaN where the edge has no score
    (rank-inverse-normal scores for a continuous property, the 0/1 indicator for a binary one).  Every quantity
    of a split is taken on the edges with X and Y in both of its halves."""
    arrs = [np.asarray(a, dtype=float) for a in (x1, x2, y1, y2)]
    arrs = [a[:, None] if a.ndim == 1 else a for a in arrs]
    if len({a.shape for a in arrs}) != 1 or arrs[0].ndim != 2 or arrs[0].shape[0] != nd.n:
        raise ValueError("the four half-score arrays need the same shape (n, R)")
    both = np.isfinite(arrs[0]) & np.isfinite(arrs[1]) & np.isfinite(arrs[2]) & np.isfinite(arrs[3])
    if both.all():
        n = float(nd.n)
        p_t, p_g = shared_pairs(nd.tf), shared_pairs(nd.tg)
    else:
        arrs = [np.where(both, a, np.nan) for a in arrs]
        n = float(both.sum(axis=0).mean())
        p_t = float(np.mean(shared_pairs(nd.tf, both)))
        p_g = float(np.mean(shared_pairs(nd.tg, both)))
    cen = [_centred(a) for a in arrs]
    val = {}
    for name, ind in (("t", nd.tf), ("g", nd.tg)):
        for prop, (a, b) in (("x", (cen[0], cen[1])), ("y", (cen[2], cen[3]))):
            val[prop + name] = _floored_mean(np.concatenate([_icc(a[0], a[1], a[2], ind),
                                                             _icc(b[0], b[1], b[2], ind)]))
    deff = deff_hat(n, p_t, p_g, val["xt"], val["yt"], val["xg"], val["yg"]) if n > 0 else math.nan
    return PilotPair(n, p_t, p_g, val["xt"], val["xg"], val["yt"], val["yg"], deff)


# ----------------------------------------------------------------------------
# Projection
# ----------------------------------------------------------------------------


def biserial_factor(p):
    """f = sqrt(p (1 - p)) / phi(Phi^-1(p)): the standard-error factor of a biserial correlation at rho = 0 for
    a binary property of prevalence p (NaN outside (0, 1))."""
    p = np.asarray(p, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = ndtri(p)
        out = np.sqrt(p * (1.0 - p)) / (np.exp(-0.5 * q * q) / math.sqrt(2.0 * math.pi))
    out = np.where((p > 0) & (p < 1), out, np.nan)
    return float(out) if out.ndim == 0 else out


def se0(deff, n, rel_x, rel_y, p=None):
    """SE^0 = sqrt(deff^ / (n - 3)) / sqrt(rel^_X rel^_Y) x f; f = 1, or :func:`biserial_factor` of the mean half
    prevalence ``p`` for a pair with a binary property.  NaN unless both rel^ > 0 and n > 3."""
    deff, n, rel_x, rel_y = (np.asarray(a, dtype=float) for a in (deff, n, rel_x, rel_y))
    f = 1.0 if p is None else biserial_factor(p)
    ok = (rel_x > 0) & (rel_y > 0) & (n > 3)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.sqrt(deff / np.where(ok, n - 3.0, np.nan)) / np.sqrt(np.where(ok, rel_x * rel_y, np.nan)) * f
    return float(out) if out.ndim == 0 else out


def z_q(alpha: float = ALPHA) -> float:
    """Phi^-1(1 - alpha / 3), the critical value of the first Holm step of the TOST (2.128 at alpha = 0.05)."""
    return float(ndtri(1.0 - float(alpha) / 3.0))


def z_mde(alpha: float = ALPHA) -> float:
    """Phi^-1(1 - alpha / 6) + Phi^-1(0.80), the multiplier of the MDE (3.24 at alpha = 0.05): the first Holm step
    of the two-sided association test at power 0.80."""
    return float(ndtri(1.0 - float(alpha) / 6.0) + ndtri(0.80))


def tost_power(se_z, alpha: float = ALPHA, delta: float = DELTA):
    """Projected TOST power at rho = 0: max(0, 2 Phi(atanh(Delta) / SE_z - z_q) - 1); NaN for a NaN SE_z."""
    se_z = np.asarray(se_z, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.maximum(0.0, 2.0 * ndtr(math.atanh(delta) / se_z - z_q(alpha)) - 1.0)
    out = np.where(se_z > 0, out, np.nan)
    return float(out) if out.ndim == 0 else out


def mde(se_z, alpha: float = ALPHA):
    """MDE = tanh((Phi^-1(1 - alpha / 6) + Phi^-1(0.80)) SE_z)."""
    out = np.tanh(z_mde(alpha) * np.asarray(se_z, dtype=float))
    return float(out) if out.ndim == 0 else out


def needed_n(k: float, f: float, deff: float, rel_x: float, rel_y: float, alpha: float = ALPHA,
             delta: float = DELTA) -> float:
    """The n at which the projected power is 0.5 at the pilot reliabilities:
    n - 3 = k^2 f^2 deff^ (z_q + Phi^-1(0.75))^2 / (rel^_X rel^_Y atanh(Delta)^2)."""
    if not (rel_x > 0 and rel_y > 0):
        return math.nan
    c = (z_q(alpha) + _PHI_INV_HALF_POWER) / math.atanh(delta)
    return 3.0 + k * k * f * f * deff * c * c / (rel_x * rel_y)


def needed_rel_product(k: float, f: float, deff: float, n: float, alpha: float = ALPHA,
                       delta: float = DELTA) -> float:
    """The product rel_X rel_Y at which the projected power is 0.5 at the observed n (the same equation solved
    for the product)."""
    if not n > 3:
        return math.nan
    c = (z_q(alpha) + _PHI_INV_HALF_POWER) / math.atanh(delta)
    return k * k * f * f * deff * c * c / (n - 3.0)


# ----------------------------------------------------------------------------
# Floor conditions and the gate outcome
# ----------------------------------------------------------------------------


def below_floor(rel: Mapping[str, float], p_m: float, floor, kappa_m, m_assessable, m_pi_min) -> dict:
    """Per property, whether it is below the floor in the sense of criterion (b).

    C and L: rel^ < floor.  M: rel^_M < floor, or a condition of ``assoc.m_latent_rule``: app.assoc_m_assessable
    false, app.assoc_kappa_se_m 'none', min(p, 1 - p) < app.assoc_m_pi_min, or rel^_M < 0.50.  A rel^ that is NaN
    is below the floor."""
    fl = float(floor)
    out = {x: not (rel[x] >= fl) for x in ("C", "L")}
    m_bad = (not bool(m_assessable)) or is_none(kappa_m) or is_none(m_pi_min)
    if not m_bad:
        m_bad = (not (min(p_m, 1.0 - p_m) >= float(m_pi_min))) or (not (rel["M"] >= max(fl, M_REL_MIN)))
    out["M"] = bool(m_bad)
    return out


def pairs_assessable(rel: Mapping[str, float], below: Mapping[str, bool], floor) -> dict:
    """Per pair, whether it is pilot-assessable: neither property below the floor (:func:`below_floor`) and, for
    a pair with M, the other property's rel^ >= max(floor, 0.25)."""
    fl = float(floor)
    out = {}
    for pair in PAIRS:
        x, y = pair[0], pair[1]
        ok = not below[x] and not below[y]
        if ok and y == "M":
            ok = bool(rel[x] >= max(fl, X_REL_MIN))
        out[pair] = ok
    return out


def pair_projections(rel: Mapping[str, float], p_m: float, n_xy: Mapping[str, float], deff: Mapping[str, float],
                     kappa, kappa_m, alpha: float = ALPHA, delta: float = DELTA) -> dict:
    """Per pair, the projection columns of the pilot table: ``se0``, ``k``, ``f``, ``se_z``, ``power``, ``mde``.

    k = app.assoc_kappa_se for (C, L) and app.assoc_kappa_se_m for the pairs with M; with k 'none' the projection
    is NaN."""
    out = {}
    for pair in PAIRS:
        x, y = pair[0], pair[1]
        with_m = y == "M"
        k = kappa_m if with_m else kappa
        f = biserial_factor(p_m) if with_m else 1.0
        s0 = se0(deff[pair], n_xy[pair], rel[x], rel[y], p_m if with_m else None)
        kk = math.nan if is_none(k) else float(k)
        se_z = kk * s0
        out[pair] = {"se0": s0, "k": kk, "f": f, "se_z": se_z, "power": tost_power(se_z, alpha, delta),
                     "mde": mde(se_z, alpha)}
    return out


def gate_outcome(n_e4: int, rel: Mapping[str, float] | None = None, p_m: float = math.nan,
                 n_xy: Mapping[str, float] | None = None, deff: Mapping[str, float] | None = None, *,
                 floor, kappa, kappa_m, m_assessable, m_pi_min, alpha: float = ALPHA,
                 delta: float = DELTA) -> dict:
    """The gate row of ``assoc.gate`` as a dict with the columns ``GATE_COLUMNS``.

    ``n_e4``: |E4| at J_min.  Pilot quantities: ``rel`` = rel^ of 'C', 'L' and 'M' (tetrachoric for M), ``p_m`` =
    the mean half prevalence of m, ``n_xy`` and ``deff`` = n_XY and deff^ of the pairs 'CL', 'CM' and 'LM' (not
    read when |E4| < 200 or when the outcome is 'not_evaluated').  App values: ``floor``, ``kappa``, ``kappa_m``
    and ``m_pi_min`` are numbers or 'none'; ``m_assessable`` is a bool.

    'no_application' if |E4| < 200; otherwise 'not_evaluated' if the floor or kappa is 'none'; otherwise 'pass'
    when (a) |E4| >= 500, (b) at most one property is below the floor and (c) some pilot-assessable pair has
    projected power >= 0.5, and 'fail' when one of them does not hold.  ``needed_pair`` is the pilot-assessable
    pair with the smallest n needed for power 0.5 (the first of CL, CM, LM among equal ones), with its needed n
    and the reliability product needed at its observed n; 'none' and NaN when no pair is pilot-assessable.
    """
    row = {"outcome": "", "n_e4": int(n_e4), "fail_a": False, "fail_b": False, "fail_c": False,
           "pair_assessable": False, "needed_pair": "none", "needed_n": math.nan, "needed_rel_prod": math.nan}
    if n_e4 < E4_MIN_APPLICATION:
        row["outcome"] = "no_application"
        return row
    if is_none(floor) or is_none(kappa):
        row["outcome"] = "not_evaluated"
        return row
    if rel is None or n_xy is None or deff is None:
        raise ValueError("the gate needs the pilot quantities once |E4| >= 200 and the floor and kappa are set")
    below = below_floor(rel, p_m, floor, kappa_m, m_assessable, m_pi_min)
    assessable = pairs_assessable(rel, below, floor)
    proj = pair_projections(rel, p_m, n_xy, deff, kappa, kappa_m, alpha, delta)
    fail_a = n_e4 < E4_MIN
    fail_b = sum(below.values()) > 1
    fail_c = not any(assessable[pair] and proj[pair]["power"] >= POWER_MIN for pair in PAIRS)
    row["outcome"] = "fail" if (fail_a or fail_b or fail_c) else "pass"
    if row["outcome"] == "fail":
        row["fail_a"], row["fail_b"], row["fail_c"] = bool(fail_a), bool(fail_b), bool(fail_c)
    row["pair_assessable"] = any(assessable.values())
    best_pair, best = None, math.inf
    for pair in PAIRS:
        if not assessable[pair]:
            continue
        need = needed_n(proj[pair]["k"], proj[pair]["f"], deff[pair], rel[pair[0]], rel[pair[1]], alpha, delta)
        key = need if need == need else math.inf
        if best_pair is None or key < best:
            best_pair, best = pair, key
            row["needed_n"] = need
    if best_pair is not None:
        row["needed_pair"] = best_pair
        row["needed_rel_prod"] = needed_rel_product(proj[best_pair]["k"], proj[best_pair]["f"], deff[best_pair],
                                                    n_xy[best_pair], alpha, delta)
    return row
