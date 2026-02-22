"""Lagged cross-correlation for temporal directionality assessment.

Computes the pseudotime-lagged cross-correlation between TF and target
gene expression to assess whether TF expression changes precede target
changes, consistent with a causal TF -> target relationship.
"""

import numpy as np
from typing import Tuple


def compute_lagged_xcorr(
    tf_expression: np.ndarray,
    target_expression: np.ndarray,
    pseudotime: np.ndarray,
    max_lag: int = 5,
    n_bins: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute lagged cross-correlation between TF and target along pseudotime.

    Parameters
    ----------
    tf_expression : np.ndarray
        TF expression values for each cell.
    target_expression : np.ndarray
        Target gene expression values for each cell.
    pseudotime : np.ndarray
        Pseudotime values for each cell.
    max_lag : int
        Maximum lag (in bins) to compute (default 5).
    n_bins : int
        Number of pseudotime bins for smoothing (default 100).

    Returns
    -------
    lags : np.ndarray
        Array of lag values from -max_lag to +max_lag.
    correlations : np.ndarray
        Cross-correlation at each lag value.
    """
    # Bin cells by pseudotime
    order = np.argsort(pseudotime)
    tf_sorted = tf_expression[order]
    tgt_sorted = target_expression[order]

    n_cells = len(order)
    bin_size = max(1, n_cells // n_bins)

    # Compute binned means
    tf_binned = np.array([
        np.mean(tf_sorted[i * bin_size:(i + 1) * bin_size])
        for i in range(n_bins)
        if i * bin_size < n_cells
    ])
    tgt_binned = np.array([
        np.mean(tgt_sorted[i * bin_size:(i + 1) * bin_size])
        for i in range(n_bins)
        if i * bin_size < n_cells
    ])

    n = min(len(tf_binned), len(tgt_binned))
    tf_binned = tf_binned[:n]
    tgt_binned = tgt_binned[:n]

    # Normalize
    tf_norm = (tf_binned - np.mean(tf_binned)) / (np.std(tf_binned) + 1e-12)
    tgt_norm = (tgt_binned - np.mean(tgt_binned)) / (np.std(tgt_binned) + 1e-12)

    # Cross-correlation at each lag
    lags = np.arange(-max_lag, max_lag + 1)
    correlations = np.zeros(len(lags))

    for i, lag in enumerate(lags):
        if lag >= 0:
            correlations[i] = np.mean(tf_norm[:n - lag] * tgt_norm[lag:])
        else:
            correlations[i] = np.mean(tf_norm[-lag:] * tgt_norm[:n + lag])

    return lags, correlations


def assess_lag_consistency(
    lags: np.ndarray,
    correlations: np.ndarray,
) -> Tuple[bool, int, float]:
    """Assess whether peak correlation is at a positive lag (TF leads target).

    Parameters
    ----------
    lags : np.ndarray
        Array of lag values.
    correlations : np.ndarray
        Cross-correlation at each lag.

    Returns
    -------
    is_consistent : bool
        True if peak correlation occurs at a positive lag.
    peak_lag : int
        The lag at which maximum correlation occurs.
    peak_corr : float
        The correlation value at the peak lag.
    """
    peak_idx = np.argmax(correlations)
    peak_lag = lags[peak_idx]
    peak_corr = correlations[peak_idx]
    is_consistent = peak_lag > 0

    return is_consistent, int(peak_lag), float(peak_corr)
