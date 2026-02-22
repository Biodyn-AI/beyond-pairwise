"""Sign coherence analysis for regulatory motifs.

Evaluates whether edges within motifs have coherent activation /
repression signs, which is a hallmark of genuine regulatory circuits.
"""

import numpy as np
from typing import Dict, List, Tuple


def compute_sign_coherence(
    motif_edges: List[List[Tuple[str, str, float]]],
    motif_type: str = "FFL",
) -> Dict[str, float]:
    """Compute sign coherence statistics for a set of motifs.

    For FFLs (A->B, A->C, B->C), a coherent FFL has:
    - Coherent type 1: all three edges are activating (+,+,+)
    - Coherent type 2: two repressing, one activating (+,-,-)
    - Incoherent: mixed signs that don't follow type 1 or type 2

    Parameters
    ----------
    motif_edges : list of list of (source, target, sign) tuples
        Each inner list contains the edges of one motif instance,
        where sign is +1 (activation) or -1 (repression).
    motif_type : str
        Type of motif: 'FFL' or 'FBL' (default 'FFL').

    Returns
    -------
    stats : dict
        Keys: 'n_motifs', 'coherent_fraction', 'type1_fraction',
        'type2_fraction', 'incoherent_fraction'.
    """
    if not motif_edges:
        return {
            "n_motifs": 0,
            "coherent_fraction": 0.0,
            "type1_fraction": 0.0,
            "type2_fraction": 0.0,
            "incoherent_fraction": 0.0,
        }

    n = len(motif_edges)
    coherent = 0
    type1 = 0
    type2 = 0

    for edges in motif_edges:
        signs = [e[2] for e in edges]

        if motif_type == "FFL":
            # Type 1: all positive or all negative product = +1
            product = np.prod(signs)
            n_negative = sum(1 for s in signs if s < 0)

            if n_negative == 0:
                type1 += 1
                coherent += 1
            elif n_negative == 2:
                type2 += 1
                coherent += 1

    return {
        "n_motifs": n,
        "coherent_fraction": coherent / n,
        "type1_fraction": type1 / n,
        "type2_fraction": type2 / n,
        "incoherent_fraction": 1.0 - coherent / n,
    }
