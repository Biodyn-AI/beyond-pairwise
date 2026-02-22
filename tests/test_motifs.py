"""Unit tests for the motifs module."""

import numpy as np
import networkx as nx
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from motifs.triad_enumeration import enumerate_triads, classify_triad
from motifs.degree_preserving_null import generate_null_ensemble, compute_motif_zscore
from motifs.sign_coherence import compute_sign_coherence


class TestTriadEnumeration:
    """Tests for triad enumeration and classification."""

    def test_ffl_detection(self):
        """Feed-forward loop (A->B, A->C, B->C) should be detected."""
        G = nx.DiGraph()
        G.add_edges_from([("A", "B"), ("A", "C"), ("B", "C")])
        counts = enumerate_triads(G)
        assert counts["FFL"] >= 1

    def test_classify_ffl(self):
        """FFL edges should be classified correctly."""
        edges = [("A", "B"), ("A", "C"), ("B", "C")]
        assert classify_triad(edges) == "FFL"

    def test_classify_fbl(self):
        """Feedback loop (A->B, B->C, C->A) should be classified as FBL."""
        edges = [("A", "B"), ("B", "C"), ("C", "A")]
        assert classify_triad(edges) == "FBL"

    def test_empty_graph(self):
        """Empty graph should have zero counts."""
        G = nx.DiGraph()
        counts = enumerate_triads(G)
        assert all(v == 0 for v in counts.values())


class TestDegreePreservingNull:
    """Tests for degree-preserving null model generation."""

    def test_preserves_degree_sequence(self):
        """Null networks should preserve in/out degree sequences."""
        G = nx.DiGraph()
        G.add_edges_from([
            ("A", "B"), ("A", "C"), ("B", "C"), ("C", "D"),
            ("D", "A"), ("B", "D"),
        ])
        null_ensemble = generate_null_ensemble(G, n_networks=5, seed=42)

        for G_null in null_ensemble:
            orig_in = sorted(dict(G.in_degree()).values())
            null_in = sorted(dict(G_null.in_degree()).values())
            assert orig_in == null_in

    def test_zscore_extreme(self):
        """Z-score for value far from null should be large."""
        observed = 100
        null_counts = np.array([10, 12, 11, 9, 13, 10, 11, 12, 10, 11])
        z = compute_motif_zscore(observed, null_counts)
        assert z > 5.0


class TestSignCoherence:
    """Tests for motif sign coherence analysis."""

    def test_all_positive_ffl(self):
        """All-positive FFL should be type 1 coherent."""
        motifs = [[("A", "B", 1), ("A", "C", 1), ("B", "C", 1)]]
        stats = compute_sign_coherence(motifs, motif_type="FFL")
        assert stats["type1_fraction"] == 1.0
        assert stats["coherent_fraction"] == 1.0

    def test_empty_motif_list(self):
        """Empty list should return zero counts."""
        stats = compute_sign_coherence([], motif_type="FFL")
        assert stats["n_motifs"] == 0
