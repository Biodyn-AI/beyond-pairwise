"""Changepoint detection for edge score trajectories across cell states.

Identifies abrupt transitions in edge strength as a function of
ordered cell states (e.g., pseudotime or expression gradient).
"""

import numpy as np
from typing import List, Tuple


def detect_edge_changepoints(
    ordered_scores: np.ndarray,
    min_segment_length: int = 20,
    penalty: float = 3.0,
) -> List[int]:
    """Detect changepoints in an ordered edge score series.

    Uses a simple binary segmentation approach with BIC-like penalty.

    Parameters
    ----------
    ordered_scores : np.ndarray
        Edge scores ordered by pseudotime or expression gradient.
    min_segment_length : int
        Minimum number of cells in each segment (default 20).
    penalty : float
        Penalty factor per changepoint to avoid overfitting (default 3.0).

    Returns
    -------
    changepoints : list of int
        Indices where changepoints are detected.
    """
    n = len(ordered_scores)
    if n < 2 * min_segment_length:
        return []

    changepoints = []
    _binary_segmentation(
        ordered_scores, 0, n, min_segment_length, penalty, changepoints
    )
    changepoints.sort()
    return changepoints


def _binary_segmentation(
    scores: np.ndarray,
    start: int,
    end: int,
    min_seg: int,
    penalty: float,
    changepoints: List[int],
) -> None:
    """Recursive binary segmentation for changepoint detection."""
    n = end - start
    if n < 2 * min_seg:
        return

    segment = scores[start:end]
    total_var = np.var(segment) * n

    # Find the split that maximally reduces variance
    best_gain = 0.0
    best_split = -1

    for k in range(min_seg, n - min_seg):
        left_var = np.var(segment[:k]) * k
        right_var = np.var(segment[k:]) * (n - k)
        gain = total_var - (left_var + right_var)
        if gain > best_gain:
            best_gain = gain
            best_split = k

    # Accept changepoint if gain exceeds penalty
    if best_gain > penalty * np.log(n) and best_split > 0:
        cp = start + best_split
        changepoints.append(cp)
        _binary_segmentation(scores, start, cp, min_seg, penalty, changepoints)
        _binary_segmentation(scores, cp, end, min_seg, penalty, changepoints)
