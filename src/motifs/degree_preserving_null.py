"""Degree-preserving null model for motif enrichment testing.

Generates randomized networks that preserve the in-degree and out-degree
sequence of the original GRN, enabling z-score computation for motif
counts.
"""

import numpy as np
import networkx as nx
from typing import Dict, List


def generate_null_ensemble(
    G: nx.DiGraph,
    n_rewirings: int = 1000,
    n_networks: int = 100,
    seed: int = 42,
) -> List[nx.DiGraph]:
    """Generate an ensemble of degree-preserving random directed graphs.

    Uses the directed edge-swap algorithm that preserves both in-degree
    and out-degree sequences while randomizing the network topology.

    Parameters
    ----------
    G : nx.DiGraph
        Original directed regulatory network.
    n_rewirings : int
        Number of edge swaps per null network (default 1000).
    n_networks : int
        Number of null networks to generate (default 100).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    null_ensemble : list of nx.DiGraph
        List of degree-preserving randomized networks.
    """
    rng = np.random.default_rng(seed)
    null_ensemble = []

    for i in range(n_networks):
        G_null = G.copy()
        # Perform directed edge swaps
        try:
            nx.directed_edge_swap(
                G_null,
                nswap=n_rewirings,
                max_tries=n_rewirings * 10,
                seed=int(rng.integers(0, 2**31)),
            )
        except nx.NetworkXAlgorithmError:
            # If swapping fails (e.g., too few edges), keep partially swapped
            pass

        null_ensemble.append(G_null)

    return null_ensemble


def compute_motif_zscore(
    observed_count: int,
    null_counts: np.ndarray,
) -> float:
    """Compute z-score for a motif count relative to null distribution.

    Parameters
    ----------
    observed_count : int
        Motif count in the observed network.
    null_counts : np.ndarray
        Motif counts across the null ensemble.

    Returns
    -------
    z_score : float
        Standard z-score: (observed - mean_null) / std_null.
    """
    null_mean = np.mean(null_counts)
    null_std = np.std(null_counts)

    if null_std < 1e-12:
        return 0.0 if observed_count == null_mean else np.inf

    return (observed_count - null_mean) / null_std
