"""Quality card generation for GRN inference assessment.

Produces a structured quality summary card that reports per-dimension
scores and an overall assessment for a given GRN inference method
applied to a given dataset.
"""

import pandas as pd
from typing import Dict, Any


def generate_quality_card(
    tissue: str,
    conditionality_metrics: Dict[str, float],
    directionality_metrics: Dict[str, float],
    motif_metrics: Dict[str, float],
    cross_dim_rho: float,
) -> Dict[str, Any]:
    """Generate a structured quality card for a GRN evaluation.

    Parameters
    ----------
    tissue : str
        Tissue name (e.g., 'immune', 'lung', 'kidney').
    conditionality_metrics : dict
        Keys: 'significant_fraction', 'ceiling_fraction', 'n_changepoints'.
    directionality_metrics : dict
        Keys: 'lag_consistency', 'velocity_consistency', 'perturbation_fraction'.
    motif_metrics : dict
        Keys: 'ffl_zscore', 'fbl_zscore', 'sign_coherence'.
    cross_dim_rho : float
        Maximum absolute cross-dimension correlation.

    Returns
    -------
    card : dict
        Structured quality card with overall and per-dimension scores.
    """
    # Score each dimension on a 0-1 scale based on thresholds
    cond_score = min(1.0, conditionality_metrics.get("significant_fraction", 0) / 0.5)
    dir_score = min(1.0, directionality_metrics.get("velocity_consistency", 0) / 0.5)
    motif_score = min(1.0, max(
        motif_metrics.get("ffl_zscore", 0) / 5.0,
        motif_metrics.get("fbl_zscore", 0) / 10.0,
    ))

    # Overall score: geometric mean of dimension scores
    import numpy as np
    overall = np.exp(np.mean(np.log([max(s, 0.01) for s in [cond_score, dir_score, motif_score]])))

    card = {
        "tissue": tissue,
        "overall_score": round(float(overall), 3),
        "dimensions": {
            "conditionality": {
                "score": round(float(cond_score), 3),
                **conditionality_metrics,
            },
            "directionality": {
                "score": round(float(dir_score), 3),
                **directionality_metrics,
            },
            "motifs": {
                "score": round(float(motif_score), 3),
                **motif_metrics,
            },
        },
        "orthogonality": {
            "max_abs_rho": round(float(cross_dim_rho), 3),
            "is_orthogonal": abs(cross_dim_rho) < 0.15,
        },
    }

    return card
