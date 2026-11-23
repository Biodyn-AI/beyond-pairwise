"""Factor-adjusted triangle-closure test (``motifs.closure_test``).

The test works on the latent scale of the S1 copula k-factor fit at k*.  With the latent correlation ``rho``, the
loadings ``lam`` and the clipped uniquenesses ``psi`` of a fit, the residual matrix is R^U = rho - lam lam' with
``psi`` on its diagonal, and r^U_uv = R^U_uv / sqrt(R^U_uu R^U_vv) is the correlation of u and v given the k*
programs F.  For a triangle {u, v, w} of the observed network (S1, kappa = 10) and its pair {u, v} with third
node w,

    r_uv|F   = r^U_uv,
    r_uv|w,F = (r^U_uv - r^U_uw r^U_vw) / sqrt((1 - (r^U_uw)^2) (1 - (r^U_vw)^2)),

and z = atanh(r) with |r| clipped at 0.999.

* :func:`tests`: the tests of every triangle.  Every pair is tested given F and given F and its third node, except
  the TF-TF pair of a two-TF triangle, which is tested given F only (its third node is a non-TF, which can only be
  a common child): 5 tests for a two-TF and 6 for a three-TF triangle.
* :func:`z_values`: z of every test from one fit; only the entries of R^U that the tests need are computed, so the
  same call serves the full-data fit and every fold fit.
* :func:`evaluate`: the standard error of z is the leave-one-group-out jackknife SE over the D fold fits (the donor
  folds of ``motifs.jackknife``, fold fits at fixed k* with aligned loadings; in a simulation without donors the
  folds leave out one of G = 10 pseudo-donor groups, :func:`pseudo_donor_groups`), t = z / SE against the
  t distribution with ``df`` degrees of freedom (floor(D_Kish) - 1 with donor folds, 9 with 10 groups), two-sided p.
* :func:`calls`: p_max of a triangle = the largest p of its tests (an intersection-union test at level 0.05,
  without adjustment, of the null that at least one tested partial correlation is 0); the triangle is
  'FFL-compatible' if p_max <= 0.05 and 'closure-explained' otherwise.  :func:`shares`: the FFL-compatible share
  of the triangles, also among two-TF and three-TF triangles (estimand E9).
* :func:`fisher_reference`: z against the standard error 1 / sqrt(n - k* - 3 - m), m = 1 given the third node and
  0 otherwise; an iid-cell comparison only.

Failures: a test with a non-finite z (in the full-data fit or in a fold) or a zero standard error has no t and no
p (both NaN); a triangle with such a test has no call.  Both are counted (``Result.failed``, the third value of
:func:`calls`, ``Shares.n_failed``).

Gene order: genes 0..n_tf-1 are the TFs; a triangle is a row (u, v, w) with u < v < w, so u and v are TFs.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import stats

from sagmb import common

ALPHA = 0.05                 # nominal level of the intersection-union test
R_CLIP = 0.999               # |r| is clipped here before atanh
GROUPS = 10                  # pseudo-donor groups of a simulation without donors (df = 9)
SHARE_GROUPS = ("all", "two_tf", "three_tf")


class Tests(NamedTuple):
    """The tests of all triangles, one entry per test, in the order of the triangles.

    ``tri`` is the row of the triangle, ``(u, v)`` the tested pair (u < v), ``w`` the third node and ``given_w``
    whether the test conditions on ``w`` next to the programs.
    """
    tri: np.ndarray
    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    given_w: np.ndarray


class Result(NamedTuple):
    """Statistic, two-sided p-value and standard error of every test; a failed test has ``t`` and ``p`` NaN."""
    t: np.ndarray
    p: np.ndarray
    se: np.ndarray

    @property
    def failed(self) -> np.ndarray:
        return ~np.isfinite(self.p)


class Shares(NamedTuple):
    """FFL-compatible shares over the groups of ``SHARE_GROUPS`` (all, two-TF and three-TF triangles).

    ``share = n_ffl / n_tri`` over every triangle of the group; ``n_failed`` of them have no call, so the share
    among the triangles with a call is ``n_ffl / (n_tri - n_failed)``.
    """
    share: np.ndarray
    n_ffl: np.ndarray
    n_tri: np.ndarray
    n_failed: np.ndarray


def tests(triangles: np.ndarray, n_tf: int) -> Tests:
    """The tests of each triangle (rows ``(a, b, c)``, a < b < c, a and b TFs).

    Order within a triangle: the pairs (a, b), (a, c), (b, c), each first given F and then given F and its third
    node:

        (a, b | F), (a, b | c, F), (a, c | F), (a, c | b, F), (b, c | F), (b, c | a, F).

    A two-TF triangle (c is a non-TF) has no test (a, b | c, F), so its five tests are the first and the last four.
    """
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    if np.any(a < 0) or np.any(a >= b) or np.any(b >= c) or np.any(b >= n_tf):
        raise ValueError("a triangle is a row (u, v, w) with 0 <= u < v < w and u, v TFs")
    n = len(tri)
    u = np.stack([a, a, a, a, b, b], axis=1)
    v = np.stack([b, b, c, c, c, c], axis=1)
    w = np.stack([c, c, b, b, a, a], axis=1)
    given = np.tile(np.array([False, True, False, True, False, True]), (n, 1))
    keep = np.ones((n, 6), dtype=bool)
    keep[:, 1] = c < n_tf
    index = np.repeat(np.arange(n, dtype=np.int64), 6).reshape(n, 6)
    return Tests(index[keep], u[keep], v[keep], w[keep], given[keep])


def residual_correlation(rho: np.ndarray, lam: np.ndarray, psi: np.ndarray, i, j) -> np.ndarray:
    """r^U_ij = (rho_ij - lam_i . lam_j) / sqrt(psi_i psi_j) for index arrays ``i != j`` (float64).

    The diagonal of R^U is the clipped uniqueness ``psi`` (1 - ||lam_j||^2 except in Heywood cases), so the value
    can exceed 1 in absolute value for a Heywood gene; it is not clipped here.  A gene without a positive ``psi``
    gives NaN.
    """
    i = np.asarray(i, dtype=np.intp)
    j = np.asarray(j, dtype=np.intp)
    lam = np.asarray(lam)
    psi = np.asarray(psi, dtype=np.float64)
    r = np.asarray(rho[i, j], dtype=np.float64)
    if lam.shape[1]:
        r = r - np.einsum("ij,ij->i", lam[i].astype(np.float64, copy=False), lam[j].astype(np.float64, copy=False))
    pi, pj = psi[i], psi[j]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((pi > 0) & (pj > 0), r / np.sqrt(pi * pj), np.nan)


def z_values(rho: np.ndarray, lam: np.ndarray, psi: np.ndarray, tests: Tests) -> np.ndarray:
    """z = atanh(r) of every test from one fit, r = r_uv|F or r_uv|w,F, |r| clipped at 0.999.

    ``rho`` is the latent correlation ``(p, p)`` with unit diagonal, ``lam`` the loadings ``(p, k)`` and ``psi`` the
    clipped uniquenesses ``(p,)``.  Only the final r is clipped: in the partial correlation given the third node a
    residual correlation with |r^U_uw| >= 1 or |r^U_vw| >= 1 (a Heywood gene) has no value, and z is NaN.  A
    non-finite value stays non-finite.
    """
    u, v, w = tests.u, tests.v, tests.w
    g = np.asarray(tests.given_w, dtype=bool)
    r = residual_correlation(rho, lam, psi, u, v)
    if g.any():
        r_uw = residual_correlation(rho, lam, psi, u[g], w[g])
        r_vw = residual_correlation(rho, lam, psi, v[g], w[g])
        a, b = 1.0 - r_uw * r_uw, 1.0 - r_vw * r_vw
        with np.errstate(divide="ignore", invalid="ignore"):
            r[g] = np.where((a > 0) & (b > 0), (r[g] - r_uw * r_vw) / np.sqrt(a * b), np.nan)
    return common.fisher_z(r, clip=R_CLIP)


def jackknife_se(z_folds: np.ndarray) -> np.ndarray:
    """Leave-one-group-out jackknife SE of each test: sqrt((D - 1)/D sum_d (z_(-d) - mean_d z_(-d))^2).

    ``z_folds`` is ``(D, n_tests)``, row d the z values of the fit without group d.  The values are shifted by the
    first fold before the mean is taken, which leaves the SE unchanged and makes it exactly 0 when every fold has
    the same value (for example every fold at the clip).
    """
    zf = np.asarray(z_folds, dtype=np.float64)
    if zf.ndim != 2 or zf.shape[0] < 2:
        raise ValueError("z_folds must be (D, n_tests) with D >= 2 folds")
    d = zf.shape[0]
    dev = zf - zf[0]
    dev = dev - dev.mean(axis=0)
    return np.sqrt((d - 1) / d * np.sum(dev * dev, axis=0))


def evaluate(z: np.ndarray, z_folds: np.ndarray, df: float) -> Result:
    """t = z / SE with the jackknife SE over the folds, two-sided p from the t distribution with ``df`` degrees of
    freedom (floor(D_Kish) - 1 with donor folds; 9 with 10 pseudo-donor groups).

    A test with a non-finite z, a non-finite fold value or a zero SE is a failure: ``t`` and ``p`` are NaN.
    """
    if not df >= 1:
        raise ValueError(f"df must be at least 1, not {df}")
    z = np.asarray(z, dtype=np.float64)
    se = jackknife_se(z_folds)
    if se.shape != z.shape:
        raise ValueError("z and z_folds do not hold the same tests")
    ok = np.isfinite(z) & np.isfinite(se) & (se > 0)
    t = np.full(z.shape, np.nan)
    p = np.full(z.shape, np.nan)
    t[ok] = z[ok] / se[ok]
    p[ok] = 2.0 * stats.t.sf(np.abs(t[ok]), df)
    return Result(t, p, se)


def calls(tests: Tests, p: np.ndarray, n_tri: int, alpha: float = ALPHA
          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(p_max, ffl_compatible, failed)`` per triangle.

    p_max is the largest p of the triangle's tests; the triangle is 'FFL-compatible' if p_max <= ``alpha`` and
    'closure-explained' otherwise (``~ffl_compatible & ~failed``).  A triangle with a failed test (p NaN) has no
    call: its p_max is NaN, ``ffl_compatible`` False and ``failed`` True.
    """
    p = np.asarray(p, dtype=np.float64)
    tri = np.asarray(tests.tri, dtype=np.intp)
    bad = ~np.isfinite(p)
    failed = np.bincount(tri, weights=bad, minlength=n_tri) > 0
    failed |= np.bincount(tri, minlength=n_tri) == 0
    p_max = np.full(n_tri, -np.inf)
    np.maximum.at(p_max, tri, np.where(bad, -np.inf, p))
    p_max[failed] = np.nan
    return p_max, ~failed & (p_max <= alpha), failed


def shares(ffl_compatible: np.ndarray, triangles: np.ndarray, n_tf: int, failed: np.ndarray | None = None
           ) -> Shares:
    """The FFL-compatible share of the triangles, over all, the two-TF and the three-TF triangles (E9).

    The denominator of a share is every triangle of its group; a triangle without a call (``failed``) is not
    FFL-compatible and is counted in ``n_failed``.  A group without a triangle has share NaN.
    """
    ffl = np.asarray(ffl_compatible, dtype=bool)
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    bad = np.zeros(len(tri), dtype=bool) if failed is None else np.asarray(failed, dtype=bool)
    three = tri[:, 2] < n_tf
    groups = (np.ones(len(tri), dtype=bool), ~three, three)
    n_tri = np.array([g.sum() for g in groups], dtype=np.int64)
    n_ffl = np.array([(ffl & g).sum() for g in groups], dtype=np.int64)
    n_failed = np.array([(bad & g).sum() for g in groups], dtype=np.int64)
    share = np.full(3, np.nan)
    np.divide(n_ffl, n_tri, out=share, where=n_tri > 0)
    return Shares(share, n_ffl, n_tri, n_failed)


def fisher_reference(z: np.ndarray, n: int, k: int, given_w: np.ndarray) -> Result:
    """The Fisher-z reference: z against the standard error 1 / sqrt(n - k - 3 - m), m = 1 for a test given the
    third node and 0 otherwise, with a two-sided normal p.  ``n`` cells, ``k`` = k* programs.  It treats the cells
    as independent and is reported as a comparison only.
    """
    z = np.asarray(z, dtype=np.float64)
    dof = n - k - 3 - np.asarray(given_w, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.where(dof > 0, 1.0 / np.sqrt(dof), np.nan)
        t = z / se
    return Result(t, 2.0 * stats.norm.sf(np.abs(t)), se)


def pseudo_donor_groups(label: str, n: int, G: int = GROUPS) -> np.ndarray:
    """Group 0..G-1 of each of ``n`` cells for a dataset without donors (stream suffix ``closure_groups``).

    The cells are dealt to the groups in turn in the order of one permutation drawn from ``common.rng(label)``, so
    the groups have equal size when G divides n (200 each at n = 2,000) and sizes that differ by at most 1
    otherwise.  Fold d of the closure test is the dataset without group d.
    """
    groups = np.empty(n, dtype=np.int64)
    groups[common.rng(label).permutation(n)] = np.arange(n) % G
    return groups


# the names start with 'test': keep pytest from collecting them where a test module imports them by name
tests.__test__ = False
Tests.__test__ = False
