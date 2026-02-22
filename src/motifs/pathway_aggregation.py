"""Pathway-level aggregation of motif enrichment results.

Maps enriched motifs to KEGG/Reactome pathways to assess whether
motif enrichment concentrates in biologically coherent pathways.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional


def aggregate_by_pathway(
    motif_results: pd.DataFrame,
    pathway_map: Dict[str, List[str]],
    zscore_col: str = "z_score",
    gene_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Aggregate motif enrichment results by biological pathway.

    Parameters
    ----------
    motif_results : pd.DataFrame
        Per-motif results with columns for genes involved and z-scores.
    pathway_map : dict
        Maps pathway name to list of gene symbols in that pathway.
    zscore_col : str
        Column name for the motif z-score (default 'z_score').
    gene_cols : list of str, optional
        Column names containing gene identifiers (default ['gene_a', 'gene_b', 'gene_c']).

    Returns
    -------
    pathway_summary : pd.DataFrame
        One row per pathway with columns: 'pathway', 'n_motifs',
        'mean_zscore', 'max_zscore', 'genes'.
    """
    if gene_cols is None:
        gene_cols = ["gene_a", "gene_b", "gene_c"]

    rows = []
    for pathway, pathway_genes in pathway_map.items():
        pathway_set = set(pathway_genes)

        # Find motifs where all constituent genes are in this pathway
        mask = motif_results[gene_cols].apply(
            lambda row: all(g in pathway_set for g in row), axis=1
        )
        matching = motif_results[mask]

        if matching.empty:
            continue

        rows.append({
            "pathway": pathway,
            "n_motifs": len(matching),
            "mean_zscore": matching[zscore_col].mean(),
            "max_zscore": matching[zscore_col].max(),
            "genes": sorted(
                set(g for col in gene_cols for g in matching[col].unique())
            ),
        })

    return pd.DataFrame(rows).sort_values("mean_zscore", ascending=False)
