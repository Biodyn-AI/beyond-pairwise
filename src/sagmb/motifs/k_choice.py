"""The number of factors of the copula k-factor null: eigenvalue-ratio estimate, k_ct, k*, the k member, the k grid.

Key followed (``PRESPECIFIED`` of ``sagmb.common``): ``motifs.k_choice``.

* :func:`eigen_ratio`: k_hat = the Ahn-Horenstein eigenvalue-ratio estimate on the latent correlation rho_tilde of
  a dataset (``motifs.n4``): mu_1 >= ... >= mu_51 its largest eigenvalues (``eigsh``), k_hat = argmax over
  1 <= k <= 50 of mu_k / mu_(k+1), ties to the smaller k (:func:`ratio_argmax`).
* :func:`k_ct`: the number of states (in simulation: cell types) with at least 1% of the dataset's cells, in exact
  integer arithmetic (100 x count >= n).
* :func:`k_star`: the primary k* = max(k_hat, k_ct); :func:`k_member`: min(2 k*, 50), the k of the core-set
  member; :func:`k_grid`: {1, 2, 5, 10, 20, 50} united with {k_hat, k_ct, k*, min(2 k*, 50)}.

k is never chosen from triangle counts, theta values or labels: no function here reads them.

Numerical settings that the key leaves open: ``eigsh`` (largest algebraic) runs on the float64 matrix from the
normalised vector of ones with tolerance :data:`EIG_TOL`; a matrix with at most k_max + 2 rows takes the dense
solver.  A ratio whose denominator is not positive counts as infinite when its numerator is positive (the matrix
has no further positive eigenvalue) and is never chosen otherwise.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy.sparse.linalg import eigsh

K_MAX = 50
K_BASE = (1, 2, 5, 10, 20, 50)
EIG_TOL = 1e-10                # relative accuracy asked of eigsh


def top_eigenvalues(rho: np.ndarray, m: int) -> np.ndarray:
    """The ``m`` largest (algebraic) eigenvalues of the symmetric matrix ``rho`` in decreasing order (all of them
    if it has fewer rows); float64."""
    A = np.asarray(rho, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("rho must be a square matrix")
    p = A.shape[0]
    if p <= m + 1:
        return np.linalg.eigvalsh(A)[::-1][:m].copy()
    mu = eigsh(A, k=m, which="LA", v0=np.full(p, 1.0 / math.sqrt(p)), tol=EIG_TOL, return_eigenvectors=False)
    return np.sort(mu)[::-1]


def ratio_argmax(mu: np.ndarray, k_max: int = K_MAX) -> int:
    """argmax over 1 <= k <= k_max of mu_k / mu_(k+1) for eigenvalues ``mu`` in decreasing order (mu[0] is mu_1);
    ties go to the smaller k.  With fewer than k_max + 1 eigenvalues k runs to their number minus 1."""
    mu = np.asarray(mu, dtype=np.float64)
    m = min(int(k_max), mu.size - 1)
    if mu.ndim != 1 or m < 1:
        raise ValueError("at least two eigenvalues are needed")
    if np.any(np.diff(mu) > 0):
        raise ValueError("the eigenvalues must be in decreasing order")
    num, den = mu[:m], mu[1:m + 1]
    ratio = np.where(num > 0, np.inf, -np.inf)
    np.divide(num, den, out=ratio, where=den > 0)
    return int(np.argmax(ratio)) + 1


def eigen_ratio(rho: np.ndarray, k_max: int = K_MAX) -> tuple[int, np.ndarray]:
    """``(k_hat, mu)``: the eigenvalue-ratio estimate of the number of factors of ``rho`` and its ``k_max + 1``
    largest eigenvalues in decreasing order."""
    mu = top_eigenvalues(rho, int(k_max) + 1)
    return ratio_argmax(mu, k_max), mu


def k_ct(type_counts: Iterable[int]) -> int:
    """The number of states or cell types with at least 1% of the cells: 100 x count >= n, n the sum of the
    counts, in integer arithmetic."""
    counts = []
    for c in type_counts:
        if int(c) != c:
            raise ValueError("cell counts must be integers")
        counts.append(int(c))
    n = sum(counts)
    if n <= 0 or min(counts) < 0:
        raise ValueError("cell counts must be non-negative with a positive sum")
    return sum(1 for c in counts if 100 * c >= n)


def k_star(k_hat: int, k_ct: int) -> int:
    """The primary k* = max(k_hat, k_ct)."""
    return max(int(k_hat), int(k_ct))


def k_member(k_star: int) -> int:
    """min(2 k*, 50): the k of the core-set member (equal to k* when k* = 50)."""
    return min(2 * int(k_star), K_MAX)


def k_grid(k_hat: int, k_ct: int) -> tuple[int, ...]:
    """The k grid {1, 2, 5, 10, 20, 50} united with {k_hat, k_ct, k*, min(2 k*, 50)}, in increasing order."""
    ks = max(int(k_hat), int(k_ct))
    return tuple(sorted(set(K_BASE) | {int(k_hat), int(k_ct), ks, min(2 * ks, K_MAX)}))
