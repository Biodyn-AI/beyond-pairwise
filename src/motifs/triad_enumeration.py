"""Triad enumeration and classification for motif analysis.

Enumerates all directed three-node subgraphs (triads) in the inferred
GRN and classifies them into feed-forward loops (FFLs), feedback loops,
and other canonical triad types.
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Tuple
from collections import Counter


# Canonical triad types relevant to GRN analysis
TRIAD_TYPES = {
    "FFL": "Feed-Forward Loop",
    "FBL": "Feedback Loop",
    "cascade": "Regulatory Cascade",
    "mutual": "Mutual Regulation",
    "fan_out": "Fan-Out (co-regulation)",
    "fan_in": "Fan-In (co-regulated)",
    "other": "Other triad type",
}


def enumerate_triads(
    G: nx.DiGraph,
) -> Dict[str, int]:
    """Count triads by type in a directed graph.

    Parameters
    ----------
    G : nx.DiGraph
        Directed regulatory network.

    Returns
    -------
    counts : dict
        Maps triad type name to count.
    """
    triad_census = nx.triadic_census(G)
    # Map NetworkX triad codes to biologically meaningful names
    counts = {
        "FFL": triad_census.get("030T", 0),
        "FBL": triad_census.get("030C", 0),
        "cascade": triad_census.get("021D", 0) + triad_census.get("021U", 0),
        "mutual": triad_census.get("102", 0),
        "fan_out": triad_census.get("021C", 0),
        "fan_in": triad_census.get("021D", 0),
    }
    return counts


def classify_triad(
    edges: List[Tuple[str, str]],
) -> str:
    """Classify a three-node subgraph into a triad type.

    Parameters
    ----------
    edges : list of (source, target) tuples
        Directed edges among exactly three nodes.

    Returns
    -------
    triad_type : str
        One of the canonical triad type names.
    """
    nodes = set()
    for s, t in edges:
        nodes.add(s)
        nodes.add(t)

    if len(nodes) != 3:
        return "other"

    G = nx.DiGraph()
    G.add_edges_from(edges)

    # Check for FFL: A->B, A->C, B->C (or permutations)
    node_list = list(nodes)
    for a in node_list:
        successors_a = set(G.successors(a))
        for b in successors_a:
            successors_b = set(G.successors(b))
            common = successors_a & successors_b
            if common:
                return "FFL"

    # Check for feedback loop: A->B->C->A (cycle)
    try:
        cycles = list(nx.simple_cycles(G))
        if any(len(c) == 3 for c in cycles):
            return "FBL"
    except nx.NetworkXError:
        pass

    return "other"
