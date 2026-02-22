"""Cross-dimension correlation analysis.

Tests whether the three evaluation dimensions (conditionality,
directionality, motifs) are orthogonal or redundant by computing
pairwise Spearman correlations across edge-level scores.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Tuple


def compute_cross_dimension_correlations(
    edge_scores: pd.DataFrame,
    dim_cols: list = None,
) -> pd.DataFrame:
    """Compute pairwise Spearman correlations across evaluation dimensions.

    Parameters
    ----------
    edge_scores : pd.DataFrame
        Edge-level DataFrame with columns for each dimension's score.
    dim_cols : list of str, optional
        Column names for the three dimension scores. Default:
        ['conditionality_score', 'directionality_score', 'motif_score'].

    Returns
    -------
    corr_matrix : pd.DataFrame
        Pairwise Spearman correlation matrix with p-values.
    """
    if dim_cols is None:
        dim_cols = [
            "conditionality_score",
            "directionality_score",
            "motif_score",
        ]

    results = []
    for i, col_a in enumerate(dim_cols):
        for j, col_b in enumerate(dim_cols):
            if i >= j:
                continue
            rho, pval = stats.spearmanr(
                edge_scores[col_a], edge_scores[col_b],
                nan_policy="omit",
            )
            results.append({
                "dim_a": col_a,
                "dim_b": col_b,
                "spearman_rho": rho,
                "p_value": pval,
            })

    return pd.DataFrame(results)


def test_orthogonality(
    corr_results: pd.DataFrame,
    threshold: float = 0.15,
) -> Tuple[bool, float]:
    """Test whether all cross-dimension correlations are below threshold.

    Parameters
    ----------
    corr_results : pd.DataFrame
        Output from ``compute_cross_dimension_correlations``.
    threshold : float
        Maximum allowable |rho| for orthogonality (default 0.15).

    Returns
    -------
    is_orthogonal : bool
        True if all |rho| < threshold.
    max_abs_rho : float
        Maximum absolute correlation observed.
    """
    max_abs_rho = corr_results["spearman_rho"].abs().max()
    return max_abs_rho < threshold, float(max_abs_rho)
