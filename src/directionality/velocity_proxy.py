"""RNA velocity-based directionality proxy.

Uses spliced/unspliced RNA ratios to estimate whether the TF is in an
up-regulatory or down-regulatory state, and checks consistency with
inferred edge direction.
"""

import numpy as np
from typing import Tuple


def velocity_direction_score(
    tf_velocity: np.ndarray,
    target_velocity: np.ndarray,
    edge_sign: int = 1,
) -> Tuple[float, float]:
    """Score directional consistency between velocity vectors and edge sign.

    For an activating edge (sign=+1), we expect TF velocity and target
    velocity to be positively correlated (both going up or both going down).
    For a repressing edge (sign=-1), we expect anti-correlation.

    Parameters
    ----------
    tf_velocity : np.ndarray
        RNA velocity values for the TF gene across cells.
    target_velocity : np.ndarray
        RNA velocity values for the target gene across cells.
    edge_sign : int
        Expected sign of the regulatory edge: +1 (activation) or -1 (repression).

    Returns
    -------
    consistency_score : float
        Fraction of cells where velocity directions agree with edge sign.
    mean_product : float
        Mean of (sign * tf_velocity * target_velocity), positive if consistent.
    """
    # Cells where both velocities are nonzero
    valid = (tf_velocity != 0) & (target_velocity != 0)
    if np.sum(valid) == 0:
        return 0.0, 0.0

    tf_v = tf_velocity[valid]
    tgt_v = target_velocity[valid]

    # Directional product: positive means same direction
    products = edge_sign * tf_v * tgt_v
    consistency_score = np.mean(products > 0)
    mean_product = np.mean(products)

    return float(consistency_score), float(mean_product)
