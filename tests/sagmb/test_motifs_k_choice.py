"""Tests of the choice of the number of factors (``sagmb.motifs.k_choice``; key ``motifs.k_choice``).

* the eigenvalue-ratio estimate on spiked matrices, its eigenvalues against ``numpy.linalg.eigvalsh``, the dense
  solver of small matrices, the tie rule and the ratios with a non-positive denominator;
* k_ct at the type sizes of the simulation arms and at the 1% boundary, in integers;
* k*, the k member and the k grid;
* the estimate on the latent correlation of zero-inflated copula data with three factors.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_motifs_k_choice.py``
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import ndtri

from sagmb.common import rng
from sagmb.motifs import copula
from sagmb.motifs import k_choice as K


def spiked(label: str, p: int, k: int, n: int = 600) -> np.ndarray:
    """The sample correlation matrix of n draws of a model with k strong factors; float32 as a latent correlation."""
    gen = rng(label)
    lam = gen.uniform(0.3, 0.7, (p, k)) * gen.choice([-1.0, 1.0], (p, k))
    Z = gen.standard_normal((n, k)) @ lam.T + gen.standard_normal((n, p))
    return np.corrcoef(Z.T).astype(np.float32)


def brute_force_k_hat(mu: np.ndarray, k_max: int = 50) -> int:
    best, best_ratio = 0, -np.inf
    for k in range(1, min(k_max, len(mu) - 1) + 1):
        ratio = mu[k - 1] / mu[k]
        if ratio > best_ratio:                                                     # strict: a tie keeps the smaller k
            best, best_ratio = k, ratio
    return best


@pytest.mark.parametrize("k_true", [1, 4, 9])
def test_eigen_ratio_on_a_spiked_matrix(k_true):
    rho = spiked(f"test.motifs_k_choice.spiked.{k_true}", p=300, k=k_true)
    k_hat, mu = K.eigen_ratio(rho)
    dense = np.linalg.eigvalsh(rho.astype(np.float64))[::-1][:51]
    assert mu.shape == (51,) and mu.dtype == np.float64 and np.all(np.diff(mu) <= 0)
    np.testing.assert_allclose(mu, dense, atol=1e-8)
    assert k_hat == k_true == brute_force_k_hat(dense)
    again = K.eigen_ratio(rho)
    assert again[0] == k_hat and np.array_equal(again[1], mu)                      # no random start vector


def test_eigen_ratio_k_max_and_small_matrices():
    rho = spiked("test.motifs_k_choice.small", p=53, k=3)                          # 53 rows: the Lanczos solver
    for p in (53, 52, 30, 6):                                                      # 52 rows or fewer: the dense one
        sub = rho[:p, :p]
        k_hat, mu = K.eigen_ratio(sub)
        dense = np.linalg.eigvalsh(sub.astype(np.float64))[::-1]
        assert mu.size == min(51, p)
        np.testing.assert_allclose(mu, dense[:51], atol=1e-8)
        assert k_hat == brute_force_k_hat(dense[:51])
        assert k_hat == 3 or p == 6                                                # 6 genes do not show 3 factors
    k_hat, mu = K.eigen_ratio(rho, k_max=2)                                        # the argmax stays within k_max
    assert mu.size == 3 and k_hat == brute_force_k_hat(mu, 2) and k_hat <= 2
    np.testing.assert_allclose(K.top_eigenvalues(rho, 5), np.linalg.eigvalsh(rho.astype(np.float64))[::-1][:5],
                               atol=1e-8)
    with pytest.raises(ValueError):
        K.eigen_ratio(np.ones((3, 4)))


def test_ratio_argmax_ties_and_non_positive_eigenvalues():
    assert K.ratio_argmax([8.0, 4.0, 2.0, 1.0, 1.0]) == 1                          # ratios 2, 2, 2, 1: the smaller k
    assert K.ratio_argmax([9.0, 3.0, 1.5, 0.5, 0.25]) == 1                         # ratios 3, 2, 3, 2: the first 3
    assert K.ratio_argmax([9.0, 6.0, 1.5, 0.5, 0.25]) == 2                         # ratios 1.5, 4, 3, 2
    assert K.ratio_argmax([5.0, 4.0, 3.0, 0.1]) == 3
    assert K.ratio_argmax([5.0, 4.0, 3.0, 0.1], k_max=2) == 2                      # ratios 1.25, 1.33
    assert K.ratio_argmax([3.0, 2.0, 0.0, 0.0]) == 2                               # no further positive eigenvalue
    assert K.ratio_argmax([3.0, 2.0, -1.0, -2.0]) == 2
    assert K.ratio_argmax([3.0, 2.9, 2.8, 0.0, -1.0, -2.0]) == 3
    assert K.ratio_argmax([2.0, 1.0]) == 1
    with pytest.raises(ValueError):
        K.ratio_argmax([2.0])
    with pytest.raises(ValueError):
        K.ratio_argmax([1.0, 2.0, 0.5])                                            # not in decreasing order


def test_k_ct_at_the_arm_sizes():
    assert K.k_ct([919, 551, 331, 199]) == 4                                       # 2,000 cells, shares 0.6^c, C = 4
    assert K.k_ct([808, 485, 291, 174, 105, 63, 38, 23, 13]) == 8                  # C = 9: 13 cells are below 1%
    assert K.k_ct(np.array([808, 485, 291, 174, 105, 63, 38, 23, 13], dtype=np.int32)) == 8
    assert K.k_ct([99, 1]) == 2                                                    # exactly 1% counts
    assert K.k_ct([199, 1]) == 1
    assert K.k_ct([1999, 20, 1]) == 1 and K.k_ct([1980, 20]) == 2
    big = 99 * 10 ** 15                                                            # 1% exactly at (big, 10^15)
    assert K.k_ct([big - 1, 10 ** 15]) == 2 and K.k_ct([big, 10 ** 15]) == 2       # integers: no rounding of a float
    assert K.k_ct([big + 1, 10 ** 15]) == 1
    assert K.k_ct([5, 0, 0]) == 1 and K.k_ct((n for n in (30, 30, 40))) == 3
    assert K.k_ct([919.0, 551.0, 331.0, 199.0]) == 4
    for bad in ([919.5, 551], [], [0, 0], [5, -1]):
        with pytest.raises(ValueError):
            K.k_ct(bad)


def test_k_star_member_and_grid():
    assert K.k_star(3, 4) == 4 and K.k_star(12, 10) == 12 and K.k_star(7, 7) == 7
    assert K.k_member(4) == 8 and K.k_member(25) == 50 and K.k_member(30) == 50 and K.k_member(50) == 50
    assert K.k_grid(3, 4) == (1, 2, 3, 4, 5, 8, 10, 20, 50)
    assert K.k_grid(30, 10) == (1, 2, 5, 10, 20, 30, 50)
    assert K.k_grid(1, 1) == (1, 2, 5, 10, 20, 50)
    assert K.k_grid(50, 8) == (1, 2, 5, 8, 10, 20, 50)
    assert K.k_grid(6, 10) == (1, 2, 5, 6, 10, 20, 50)
    for k_hat in range(1, 51):
        for k_ct in (1, 4, 8, 10):
            grid = K.k_grid(k_hat, k_ct)
            ks = K.k_star(k_hat, k_ct)
            assert set(grid) == {1, 2, 5, 10, 20, 50, k_hat, k_ct, ks, K.k_member(ks)}
            assert list(grid) == sorted(grid) and len(set(grid)) == len(grid)


def test_eigen_ratio_on_the_latent_correlation_of_copula_data():
    gen = rng("test.motifs_k_choice.copula")
    n, p, k = 1500, 120, 3
    lam = np.zeros((p, k))
    lam[np.arange(p), np.arange(p) % k] = gen.uniform(0.5, 0.8, p)
    Z = gen.standard_normal((n, k)) @ lam.T + gen.standard_normal((n, p)) * np.sqrt(1 - (lam ** 2).sum(axis=1))
    X = np.where(Z > ndtri(gen.uniform(0.2, 0.8, p)), np.exp(Z), 0.0).astype(np.float32)
    lat = copula.latent(X)
    k_hat, mu = K.eigen_ratio(lat.rho)
    assert k_hat == 3 and mu.size == 51
    counts = [900, 400, 185, 15, 0]
    assert K.k_star(k_hat, K.k_ct(counts)) == 4 and K.k_member(4) == 8             # 15 of 1,500 is exactly 1%
