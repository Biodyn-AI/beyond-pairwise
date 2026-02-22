"""Permutation test for regime-dependent edge score differences.

Tests whether the difference in mean edge scores between high and low
TF-expression regimes exceeds what would be expected under random
cell-label shuffling.
"""

import numpy as np
from typing import Tuple


def permutation_delta_test(
    edge_scores_high: np.ndarray,
    edge_scores_low: np.ndarray,
    n_permutations: int = 10_000,
    seed: int = 42,
) -> Tuple[float, float, np.ndarray]:
    """Two-sided permutation test for edge score difference across regimes.

    Parameters
    ----------
    edge_scores_high : np.ndarray
        Edge scores computed on cells in the high-expression regime.
    edge_scores_low : np.ndarray
        Edge scores computed on cells in the low-expression regime.
    n_permutations : int
        Number of random permutations (default 10,000).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    observed_delta : float
        Observed difference in mean edge scores (high - low).
    p_value : float
        Two-sided permutation p-value.
    null_distribution : np.ndarray
        Array of permuted deltas forming the null distribution.
    """
    rng = np.random.default_rng(seed)

    observed_delta = np.mean(edge_scores_high) - np.mean(edge_scores_low)

    # Pool all scores and permute regime labels
    pooled = np.concatenate([edge_scores_high, edge_scores_low])
    n_high = len(edge_scores_high)

    null_distribution = np.empty(n_permutations)
    for i in range(n_permutations):
        perm = rng.permutation(pooled)
        null_distribution[i] = np.mean(perm[:n_high]) - np.mean(perm[n_high:])

    # Two-sided p-value
    p_value = np.mean(np.abs(null_distribution) >= np.abs(observed_delta))

    return observed_delta, p_value, null_distribution
