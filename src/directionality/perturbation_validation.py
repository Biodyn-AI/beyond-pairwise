"""Perturbation-based validation of edge directionality.

Checks whether knocking down a predicted upstream TF produces
detectable expression changes in predicted downstream targets,
using external perturbation datasets (e.g., Replogle et al.).
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple


def perturbation_attenuation_test(
    perturbation_effects: pd.DataFrame,
    edge_list: pd.DataFrame,
    effect_col: str = "log2fc",
    pval_col: str = "pvalue",
    alpha: float = 0.05,
) -> Dict[str, Tuple[float, float, int]]:
    """Test whether predicted targets show differential expression upon TF knockdown.

    Parameters
    ----------
    perturbation_effects : pd.DataFrame
        Perturbation screen results with columns: 'perturbed_gene',
        'target_gene', effect_col, pval_col.
    edge_list : pd.DataFrame
        Predicted edges with columns: 'tf', 'target', 'score'.
    effect_col : str
        Column name for log2 fold-change (default 'log2fc').
    pval_col : str
        Column name for p-value (default 'pvalue').
    alpha : float
        Significance threshold (default 0.05).

    Returns
    -------
    results : dict
        Maps each TF to (fraction_significant, mean_effect, n_targets).
    """
    results = {}

    for tf in edge_list["tf"].unique():
        # Get predicted targets for this TF
        predicted_targets = set(
            edge_list.loc[edge_list["tf"] == tf, "target"]
        )

        # Filter perturbation data for this TF's knockdown
        tf_perturbation = perturbation_effects[
            perturbation_effects["perturbed_gene"] == tf
        ]

        if tf_perturbation.empty:
            continue

        # Check overlap with predicted targets
        overlap = tf_perturbation[
            tf_perturbation["target_gene"].isin(predicted_targets)
        ]

        if overlap.empty:
            continue

        n_sig = (overlap[pval_col] < alpha).sum()
        fraction_sig = n_sig / len(overlap)
        mean_effect = overlap[effect_col].abs().mean()

        results[tf] = (float(fraction_sig), float(mean_effect), len(overlap))

    return results
