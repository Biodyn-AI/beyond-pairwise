"""Residualisation of the C4 partial family: half-scores regressed on natural cubic splines of the covariates.

Keys followed (``PRESPECIFIED``): ``assoc.partial`` (before the rank-inverse-normal transform each half-score of
C and L is residualised by OLS, w_e-weighted in a bootstrap replicate, on natural cubic splines with df = 3 of the
covariates; interior knots at the tertiles over the edges; a covariate with fewer than 3 distinct values at the
knots enters linearly) and ``sim.assoc_methods`` (P-partial-half and P-partial-full: splines of the 6 design
covariates plus the covariate of the half or of the full data).

The probit residual biserial of ``assoc.partial`` (the descriptive partial association of the pairs with M) is not
built in this module.

* Basis of one covariate (:func:`spline_basis`).  Knots: the minimum and the maximum over the edges (boundary)
  and the two tertiles (interior; the default linear quantile rule, unweighted also in a bootstrap replicate).
  With four distinct knots the basis has 3 columns that, with the intercept, span the natural cubic splines with
  those knots (cubic between knots, two continuous derivatives, linear beyond the boundary knots): df = 3.  With
  exactly three distinct values among the four knots the basis is that of the three distinct knots (2 columns);
  with two the covariate enters linearly (1 column); a constant covariate adds no column.
* Design of a half: the intercept, the bases of the fixed covariates (the same for every half) and the bases of
  the half-specific covariates (one column of values per half; their knots are those of the half's own values).
* Residuals: y - X b with b the least-squares fit, or the weighted least-squares fit with the edge weights w_e.
  An edge without a score (NaN) is left out of the fit of that half and stays NaN; an edge of weight 0 does not
  enter the fit and has the residual y_e - x_e' b (the rank transform that follows is unweighted over all edges).
  When the design is rank-deficient on the edges in the fit, their residuals are still unique; those of the
  edges of weight 0 are not, and b is then the minimum-norm solution in the columns used (:func:`ols_residuals`).

:func:`residualise` is the plain form for one half (a least-squares solve of the full design).
:func:`residualise_block` does many halves at once: the fixed part of the design is orthonormalised once
(:class:`FixedBasis`); per half the normal equations of the fixed columns and of the few half-specific columns are
formed by matrix products and solved in a batch; a half whose normal matrix is not safely positive definite, or
whose covariate has fewer than four distinct knots, is refitted by the plain least-squares solve.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

DF = 3                  # columns of the basis of a covariate with four distinct knots
RANK_TOL = 1e-10        # a direction of the fixed design with a relative singular value below it is dropped
PIVOT_TOL = 1e-8        # smallest pivot (1 - R^2 of a column on the earlier ones) accepted by the batch solver
BLOCK = 64              # halves per block of the batch solver


# ----------------------------------------------------------------------------
# Natural cubic spline basis of one covariate
# ----------------------------------------------------------------------------


def tertiles(x) -> tuple[np.ndarray, np.ndarray]:
    """First and second tertile on the last axis by the linear quantile rule (the default of ``numpy.quantile``
    and of R): with the sorted values x_(0) <= ... <= x_(n-1) and h = (n - 1) q, the quantile is
    x_(floor h) + (h - floor h) (x_(floor h + 1) - x_(floor h)).  Unweighted."""
    x = np.asarray(x, dtype=float)
    n = x.shape[-1]
    if n == 0:
        raise ValueError("no values")
    out = []
    pos = [(n - 1) / 3.0, 2.0 * (n - 1) / 3.0]
    lo_i = [min(int(np.floor(h)), n - 1) for h in pos]
    kth = sorted({i for j in lo_i for i in (j, min(j + 1, n - 1))})
    part = np.partition(x, kth, axis=-1)
    for h, j in zip(pos, lo_i):
        a, b = part[..., j], part[..., min(j + 1, n - 1)]
        out.append(np.minimum(a + (h - j) * (b - a), b))
    return out[0], out[1]


def knots(x) -> np.ndarray:
    """The distinct values, in increasing order, among the four knots of a covariate over the edges: minimum,
    first and second tertile (:func:`tertiles`) and maximum."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("a covariate is a one-dimensional array of finite values")
    t1, t2 = tertiles(x)
    return np.unique(np.array([x.min(), float(t1), float(t2), x.max()]))


def natural_spline(x, k) -> np.ndarray:
    """Columns that, with a constant, span the natural cubic splines with the K >= 2 increasing knots ``k``:
    shape (n, K - 1).

    With u = (x - k_1) / (k_K - k_1) and t the knots on that scale, the columns are u and N_j = d_j - d_{K-1} for
    j = 1, ..., K - 2, where d_j(u) = [(u - t_j)^3_+ - (u - 1)^3_+] / (1 - t_j) (the truncated-power form; each N_j
    is linear beyond the last knot).  K = 2 gives the linear column alone."""
    x = np.asarray(x, dtype=float)
    k = np.asarray(k, dtype=float)
    if k.ndim != 1 or k.size < 2 or np.any(np.diff(k) <= 0):
        raise ValueError("at least two increasing knots are needed")
    u = (x - k[0]) / (k[-1] - k[0])
    t = (k - k[0]) / (k[-1] - k[0])
    last = np.maximum(u - 1.0, 0.0) ** 3

    def d(j: int) -> np.ndarray:
        return (np.maximum(u - t[j], 0.0) ** 3 - last) / (1.0 - t[j])

    cols = [u]
    if k.size > 2:
        d_ref = d(k.size - 2)
        cols.extend(d(j) - d_ref for j in range(k.size - 2))
    return np.column_stack(cols)


def spline_basis(x) -> np.ndarray:
    """The basis of one covariate (no intercept): 3 columns with four distinct knots, 2 with three, the linear
    column with two, and no column for a constant covariate."""
    x = np.asarray(x, dtype=float)
    k = knots(x)
    if k.size < 2:
        return np.empty((x.size, 0))
    return natural_spline(x, k)


def design(n: int, fixed_cov=None, half_cov=None) -> np.ndarray:
    """The design of one half: the intercept, then the basis of each fixed covariate (columns of ``fixed_cov``,
    (n, c)) and of each half-specific covariate (columns of ``half_cov``, (n, c') or (n,))."""
    cols = [np.ones((int(n), 1))]
    for cov in (fixed_cov, half_cov):
        if cov is None:
            continue
        c = np.asarray(cov, dtype=float)
        c = c[:, None] if c.ndim == 1 else c
        if c.ndim != 2 or c.shape[0] != n:
            raise ValueError("covariates need the edges on axis 0")
        cols.extend(spline_basis(c[:, j]) for j in range(c.shape[1]))
    return np.hstack(cols)


# ----------------------------------------------------------------------------
# Plain least squares (one half)
# ----------------------------------------------------------------------------


def ols_residuals(y, X, w=None) -> np.ndarray:
    """Residuals y - X b of the (weighted) least-squares fit of ``y`` (n,) on the columns of ``X`` (n, d).

    Rows with a NaN in ``y`` are left out and stay NaN.  ``w``: non-negative weights (n,); a row of weight 0 does
    not enter the fit and has the residual y - x' b.  A rank-deficient design takes the minimum-norm solution
    (the residuals of the rows in the fit do not depend on that choice)."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if y.ndim != 1 or X.ndim != 2 or X.shape[0] != y.size:
        raise ValueError("y must be (n,) and X (n, d)")
    rows = np.isfinite(y)
    out = np.full(y.size, np.nan)
    if not rows.any():
        return out
    Xr, yr = X[rows], y[rows]
    if w is None:
        b = np.linalg.lstsq(Xr, yr, rcond=None)[0]
    else:
        w = np.asarray(w, dtype=float)
        if w.shape != y.shape:
            raise ValueError("one weight per edge")
        _check_weights(w)
        s = np.sqrt(w[rows])
        b = np.linalg.lstsq(Xr * s[:, None], yr * s, rcond=None)[0]
    out[rows] = yr - Xr @ b
    return out


def residualise(y, fixed_cov=None, half_cov=None, w=None) -> np.ndarray:
    """Residuals of one half-score ``y`` (n,) on the splines of the fixed covariates ``fixed_cov`` (n, c) and of
    the covariates of the half ``half_cov`` (n, c') or (n,), by OLS or, with ``w`` (n,), weighted."""
    y = np.asarray(y, dtype=float)
    return ols_residuals(y, design(y.size, fixed_cov, half_cov), w)


# ----------------------------------------------------------------------------
# Many halves at once
# ----------------------------------------------------------------------------


class FixedBasis:
    """The part of the design that every half shares: the intercept and the bases of the fixed covariates.

    ``Q``: (n, p) orthonormal columns with the same span (a collinear direction is dropped); ``n_design``: the
    number of columns before that.  Built once per structure by :func:`fixed_basis`."""

    def __init__(self, design_matrix: np.ndarray):
        X = np.asarray(design_matrix, dtype=float)
        if X.ndim != 2 or X.shape[1] < 1 or not np.all(np.isfinite(X)):
            raise ValueError("the fixed design is a finite (n, d) matrix with the intercept")
        u, s, _ = np.linalg.svd(X, full_matrices=False)
        self.Q = np.ascontiguousarray(u[:, s > RANK_TOL * s[0]])
        self.n_design = X.shape[1]
        self._pairs: np.ndarray | None = None

    @property
    def n(self) -> int:
        return self.Q.shape[0]

    @property
    def p(self) -> int:
        return self.Q.shape[1]

    @property
    def pairs(self) -> np.ndarray:
        """Products Q_i Q_j of the column pairs i <= j, (n, p (p + 1) / 2): a weighted Gram matrix Q' W Q of
        every half of a block is then one matrix product with the weights."""
        if self._pairs is None:
            i, j = np.triu_indices(self.p)
            self._pairs = np.ascontiguousarray(self.Q[:, i] * self.Q[:, j])
        return self._pairs


def fixed_basis(fixed_cov=None, n: int | None = None) -> FixedBasis:
    """The :class:`FixedBasis` of the fixed covariates ``fixed_cov`` (n, c); with None, the intercept alone (``n``
    edges)."""
    if fixed_cov is None:
        if n is None:
            raise ValueError("without fixed covariates the number of edges is needed")
        return FixedBasis(np.ones((int(n), 1)))
    c = np.asarray(fixed_cov, dtype=float)
    c = c[:, None] if c.ndim == 1 else c
    return FixedBasis(design(c.shape[0], c))


def _half_columns(covs_t: Sequence[np.ndarray], hb: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The spline columns of the half-specific covariates of a block.

    ``covs_t``: per covariate an array (Hb, n), one row per half.  Returns S (Hb, 3 c', n) and, per half, whether
    every covariate has four distinct knots (the columns of the other halves are zero: they are refitted)."""
    S = np.zeros((hb, DF * len(covs_t), n))
    regular = np.ones(hb, dtype=bool)
    for c, g in enumerate(covs_t):
        lo, hi = g.min(axis=1), g.max(axis=1)
        if not np.all(np.isfinite(lo + hi)):
            raise ValueError("covariates must be finite")
        q1, q2 = tertiles(g)
        reg = (lo < q1) & (q1 < q2) & (q2 < hi)
        span = np.where(reg, hi - lo, 1.0)
        t1 = np.where(reg, (q1 - lo) / span, 1.0 / 3.0)[:, None]
        t2 = np.where(reg, (q2 - lo) / span, 2.0 / 3.0)[:, None]
        u, n3, n4 = S[:, DF * c], S[:, DF * c + 1], S[:, DF * c + 2]
        np.subtract(g, lo[:, None], out=u)
        u /= span[:, None]
        v = np.maximum(u - t2, 0.0)                    # d_3 = (u - t_2)^3_+ / (1 - t_2)
        d3 = v * v
        d3 *= v
        d3 /= 1.0 - t2
        np.multiply(u, u, out=n3)                      # N_3 = u^3 - d_3 (the first knot is 0 on this scale)
        n3 *= u
        n3 -= d3
        np.subtract(u, t1, out=v)                      # N_4 = (u - t_1)^3_+ / (1 - t_1) - d_3
        np.maximum(v, 0.0, out=v)
        np.multiply(v, v, out=n4)
        n4 *= v
        n4 /= 1.0 - t1
        n4 -= d3
        S[~reg, DF * c:DF * (c + 1)] = 0.0
        regular &= reg
    return S, regular


def _cholesky_ok(A: np.ndarray) -> np.ndarray:
    """Per matrix of the stack ``A`` (unit diagonal), whether its Cholesky factor exists with every pivot
    >= ``PIVOT_TOL``."""
    try:
        L = np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        ok = np.zeros(A.shape[0], dtype=bool)
        for h in range(A.shape[0]):
            try:
                ok[h] = np.min(np.diag(np.linalg.cholesky(A[h]))) ** 2 >= PIVOT_TOL
            except np.linalg.LinAlgError:
                pass
        return ok
    return np.min(np.einsum("hii->hi", L), axis=1) ** 2 >= PIVOT_TOL


def _solve(fixed: FixedBasis, Yt: np.ndarray, S: np.ndarray, Wt: np.ndarray | None,
           gram: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least-squares residuals of a block by the normal equations.

    ``Yt``: (Hb, m, n) finite scores of m properties; ``S``: (Hb, q, n) half-specific columns; ``Wt``: None, (n,)
    or (Hb, n); ``gram``: with weights (Hb, n), their products with ``fixed.pairs`` when already known.  Returns
    the residuals (Hb, m, n) and, per half, whether the solve is accepted."""
    Q = fixed.Q
    hb, m, n = Yt.shape
    p, q = Q.shape[1], S.shape[1]
    d = p + q
    A = np.zeros((hb, d, d))
    rhs = np.empty((hb, d, m))
    if Wt is None:
        WS, WY = S, Yt
        A[:, np.arange(p), np.arange(p)] = 1.0
    elif Wt.ndim == 1:
        A[:, :p, :p] = Q.T @ (Wt[:, None] * Q)
        WS, WY = S * Wt, Yt * Wt
    else:
        i, j = np.triu_indices(p)
        g = Wt @ fixed.pairs if gram is None else gram
        A[:, i, j] = g
        A[:, j, i] = g
        WS, WY = S * Wt[:, None, :], Yt * Wt[:, None, :]
    rhs[:, :p, :] = (WY.reshape(hb * m, n) @ Q).reshape(hb, m, p).transpose(0, 2, 1)
    if q:
        c = (WS.reshape(hb * q, n) @ Q).reshape(hb, q, p)
        A[:, p:, :p] = c
        A[:, :p, p:] = c.transpose(0, 2, 1)
        A[:, p:, p:] = np.einsum("hkn,hln->hkl", WS, S)
        for j in range(m):
            rhs[:, p:, j] = np.einsum("hkn,hn->hk", WS, Yt[:, j, :])
    diag = np.einsum("hii->hi", A)
    ok = np.all(diag > 0, axis=1) & np.all(np.isfinite(A), axis=(1, 2))
    A[~ok] = np.eye(d)
    rhs[~ok] = 0.0
    scale = 1.0 / np.sqrt(np.einsum("hii->hi", A))
    A *= scale[:, :, None] * scale[:, None, :]
    good = _cholesky_ok(A)
    A[~good] = np.eye(d)
    ok &= good
    beta = np.linalg.solve(A, rhs * scale[:, :, None]) * scale[:, :, None]
    resid = Yt - (beta[:, :p, :].transpose(0, 2, 1).reshape(hb * m, p) @ Q.T).reshape(hb, m, n)
    if q:
        resid -= np.ascontiguousarray(beta[:, p:, :].transpose(0, 2, 1)) @ S
    return resid, ok


def _block(fixed: FixedBasis, Yt: np.ndarray, covs_t: Sequence[np.ndarray], Wt: np.ndarray | None,
           gram: np.ndarray | None = None) -> np.ndarray:
    """Residuals (Hb, m, n) of one block; ``Yt`` (Hb, m, n) may hold NaN; ``Wt`` and ``gram`` as in ``_solve``."""
    hb, m, n = Yt.shape
    S, regular = _half_columns(covs_t, hb, n)
    fin = np.isfinite(Yt)
    if fin.all():
        R, ok = _solve(fixed, Yt, S, Wt, gram)
    else:
        R = np.empty_like(Yt)
        ok = np.ones(hb, dtype=bool)
        for j in range(m):
            mask = fin[:, j, :]
            if mask.all():
                Rj, okj = _solve(fixed, Yt[:, j:j + 1, :], S, Wt, gram)
            else:
                Wj = mask.astype(float) if Wt is None else Wt * mask
                Rj, okj = _solve(fixed, np.where(mask, Yt[:, j, :], 0.0)[:, None, :], S, Wj)
            R[:, j, :] = Rj[:, 0, :]
            ok &= okj
        R[~fin] = np.nan
    for h in np.flatnonzero(~(ok & regular)):
        X = np.hstack([fixed.Q] + [spline_basis(g[h]) for g in covs_t])
        w = None if Wt is None else (Wt if Wt.ndim == 1 else Wt[h])
        for j in range(m):
            R[h, j, :] = ols_residuals(Yt[h, j, :], X, w)
    return R


def _check_weights(w: np.ndarray) -> None:
    if w.size and not (w.min() >= 0 and np.isfinite(w.max())):
        raise ValueError("weights are finite and non-negative")


def residualise_block(scores, fixed: FixedBasis, half_cov=None, weights=None, block: int = BLOCK):
    """Residuals of the half-scores of many halves on the fixed and the half-specific covariates.

    ``scores``: an array (n, H), one column per half, or a sequence of such arrays (several properties that share
    covariates and weights; NaN = no score, left out of that half's fit and kept NaN).  ``fixed``: the
    :class:`FixedBasis` of the fixed covariates.  ``half_cov``: None, an array (n, H) with the covariate of each
    half in its column, or a sequence of such arrays; the knots of a column are the tertiles of that column.
    ``weights``: None (OLS), (n,) (the same edge weights for every half) or (n, K) with K a divisor of H: weight
    column k serves the H / K consecutive halves k H / K, ..., (k + 1) H / K - 1 (K = H: one column per half; the
    halves of one bootstrap replicate are adjacent columns and share its weights).  Returns residuals of the same
    shape as ``scores`` (a list for a sequence).
    """
    single = isinstance(scores, np.ndarray)
    ys = [np.asarray(s, dtype=float) for s in ([scores] if single else scores)]
    if not ys or any(y.ndim != 2 or y.shape != ys[0].shape for y in ys):
        raise ValueError("scores are arrays (n, H) of one shape")
    n, H = ys[0].shape
    if n != fixed.n:
        raise ValueError("the fixed basis has another number of edges")
    if half_cov is None:
        covs = []
    else:
        covs = [np.asarray(c, dtype=float) for c in ([half_cov] if isinstance(half_cov, np.ndarray) else half_cov)]
    if any(c.shape != (n, H) for c in covs):
        raise ValueError("a half-specific covariate has the shape (n, H) of the scores")
    W = None if weights is None else np.asarray(weights, dtype=float)
    per = 1
    if W is not None:
        if W.ndim not in (1, 2) or W.shape[0] != n or (W.ndim == 2 and (W.shape[1] == 0 or H % W.shape[1])):
            raise ValueError("weights have the shape (n,) or (n, K) with K a divisor of the number of halves")
        if W.ndim == 1:
            _check_weights(W)
        else:
            per = H // W.shape[1]
    out = [np.empty((n, H)) for _ in ys]
    for h0 in range(0, H, int(block)):
        sl = slice(h0, min(h0 + int(block), H))
        Yt = np.stack([y[:, sl].T for y in ys], axis=1)
        covs_t = [np.ascontiguousarray(c[:, sl].T) for c in covs]
        Wt, gram = W, None
        if W is not None and W.ndim == 2:
            col = np.arange(sl.start, sl.stop) // per          # the weight column of each half of the block
            Wk = np.ascontiguousarray(W[:, col[0]:col[-1] + 1].T)
            _check_weights(Wk)
            Wt, gram = (Wk, None) if per == 1 else (Wk[col - col[0]], (Wk @ fixed.pairs)[col - col[0]])
        R = _block(fixed, Yt, covs_t, Wt, gram)
        for j, o in enumerate(out):
            o[:, sl] = R[:, j, :].T
    return out[0] if single else out
