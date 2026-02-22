"""Ceiling-effect analysis for edge score conditionality.

Quantifies what fraction of edges are already near their maximum
possible score, which limits the observable dynamic range of
conditionality.
"""

import numpy as np
from typing import Tuple


def compute_ceiling_fraction(
    edge_scores: np.ndarray,
    ceiling_threshold: float = 0.95,
) -> Tuple[float, np.ndarray]:
    """Compute fraction of edges at or above a ceiling threshold.

    Parameters
    ----------
    edge_scores : np.ndarray
        Array of edge scores, assumed to be in [0, 1] or
        normalized to [0, 1].
    ceiling_threshold : float
        Threshold above which an edge is considered at ceiling
        (default 0.95).

    Returns
    -------
    ceiling_fraction : float
        Proportion of edges at or above the ceiling.
    at_ceiling : np.ndarray
        Boolean mask indicating which edges are at ceiling.
    """
    # Normalize to [0, 1] if needed
    score_min, score_max = edge_scores.min(), edge_scores.max()
    if score_max > 1.0 or score_min < 0.0:
        normed = (edge_scores - score_min) / (score_max - score_min + 1e-12)
    else:
        normed = edge_scores

    at_ceiling = normed >= ceiling_threshold
    ceiling_fraction = np.mean(at_ceiling)

    return ceiling_fraction, at_ceiling
