"""Regime partitioning for cell-state conditionality analysis.

Partitions cells into expression-level regimes (high / low) for each
TF gene, enabling regime-specific edge score comparisons.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict


def partition_regimes(
    expression_matrix: np.ndarray,
    gene_index: int,
    method: str = "median",
) -> Tuple[np.ndarray, np.ndarray]:
    """Split cells into high and low regimes based on TF expression.

    Parameters
    ----------
    expression_matrix : np.ndarray
        Cells x genes expression matrix.
    gene_index : int
        Column index of the transcription factor gene.
    method : str
        Splitting method: 'median' (default) or 'tertile'.

    Returns
    -------
    high_mask : np.ndarray
        Boolean mask for cells in the high-expression regime.
    low_mask : np.ndarray
        Boolean mask for cells in the low-expression regime.
    """
    values = expression_matrix[:, gene_index]

    if method == "median":
        threshold = np.median(values)
        high_mask = values >= threshold
        low_mask = values < threshold
    elif method == "tertile":
        lo_thresh = np.percentile(values, 33.3)
        hi_thresh = np.percentile(values, 66.7)
        high_mask = values >= hi_thresh
        low_mask = values <= lo_thresh
    else:
        raise ValueError(f"Unknown partitioning method: {method}")

    return high_mask, low_mask


def assign_cells_to_regimes(
    adata,
    tf_genes: list,
    method: str = "median",
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Assign cells to regimes for each TF in the gene list.

    Parameters
    ----------
    adata : anndata.AnnData
        Annotated data matrix with .X expression values.
    tf_genes : list of str
        List of transcription factor gene names.
    method : str
        Splitting method passed to ``partition_regimes``.

    Returns
    -------
    regimes : dict
        Maps each TF name to (high_mask, low_mask) tuple.
    """
    gene_names = list(adata.var_names)
    X = adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()

    regimes = {}
    for tf in tf_genes:
        if tf not in gene_names:
            continue
        idx = gene_names.index(tf)
        high_mask, low_mask = partition_regimes(X, idx, method=method)
        regimes[tf] = (high_mask, low_mask)

    return regimes
