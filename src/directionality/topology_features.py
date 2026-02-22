"""Topology-based features for directionality assessment.

Computes network topology features (in-degree, out-degree, betweenness)
that characterize whether inferred edge directions produce biologically
plausible regulatory architectures.
"""

import numpy as np
import networkx as nx
from typing import Dict


def compute_topology_features(
    edge_list: list,
    directed: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Compute topology features for a directed regulatory network.

    Parameters
    ----------
    edge_list : list of tuples
        List of (source, target, weight) tuples.
    directed : bool
        Whether to build a directed graph (default True).

    Returns
    -------
    features : dict
        Per-node dictionary with keys: 'in_degree', 'out_degree',
        'betweenness', 'hub_score', 'authority_score'.
    """
    if directed:
        G = nx.DiGraph()
    else:
        G = nx.Graph()

    for src, tgt, w in edge_list:
        G.add_edge(src, tgt, weight=w)

    # Degree features
    in_deg = dict(G.in_degree()) if directed else {}
    out_deg = dict(G.out_degree()) if directed else {}

    # Betweenness centrality
    betweenness = nx.betweenness_centrality(G, weight="weight")

    # HITS (hub and authority scores) for directed graphs
    if directed and len(G) > 0:
        try:
            hubs, authorities = nx.hits(G, max_iter=300)
        except nx.PowerIterationFailedConvergence:
            hubs = {n: 0.0 for n in G.nodes()}
            authorities = {n: 0.0 for n in G.nodes()}
    else:
        hubs = {n: 0.0 for n in G.nodes()}
        authorities = {n: 0.0 for n in G.nodes()}

    features = {}
    for node in G.nodes():
        features[node] = {
            "in_degree": in_deg.get(node, 0),
            "out_degree": out_deg.get(node, 0),
            "betweenness": betweenness.get(node, 0.0),
            "hub_score": hubs.get(node, 0.0),
            "authority_score": authorities.get(node, 0.0),
        }

    return features
