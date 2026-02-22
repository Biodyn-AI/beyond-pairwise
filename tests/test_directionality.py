"""Unit tests for the directionality module."""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from directionality.lagged_correlation import compute_lagged_xcorr, assess_lag_consistency
from directionality.velocity_proxy import velocity_direction_score
from directionality.topology_features import compute_topology_features


class TestLaggedCorrelation:
    """Tests for lagged cross-correlation computation."""

    def test_self_correlation_peaks_at_zero(self):
        """Auto-correlation should peak at lag 0."""
        rng = np.random.default_rng(42)
        n = 500
        signal = np.sin(np.linspace(0, 4 * np.pi, n)) + rng.normal(0, 0.1, n)
        pseudotime = np.linspace(0, 1, n)

        lags, corrs = compute_lagged_xcorr(signal, signal, pseudotime, max_lag=5)
        peak_idx = np.argmax(corrs)
        assert lags[peak_idx] == 0

    def test_lag_consistency_positive_lag(self):
        """Positive peak lag should be flagged as consistent."""
        lags = np.array([-3, -2, -1, 0, 1, 2, 3])
        corrs = np.array([0.1, 0.2, 0.3, 0.5, 0.8, 0.6, 0.3])
        is_consistent, peak_lag, peak_corr = assess_lag_consistency(lags, corrs)
        assert is_consistent == True
        assert peak_lag == 1


class TestVelocityProxy:
    """Tests for velocity direction scoring."""

    def test_concordant_velocities(self):
        """Perfectly concordant velocities should give score near 1.0."""
        tf_vel = np.array([1, 1, 1, -1, -1])
        tgt_vel = np.array([1, 1, 1, -1, -1])
        score, _ = velocity_direction_score(tf_vel, tgt_vel, edge_sign=1)
        assert score == 1.0

    def test_discordant_velocities(self):
        """Perfectly discordant velocities should give score near 0.0."""
        tf_vel = np.array([1, 1, 1, -1, -1])
        tgt_vel = np.array([-1, -1, -1, 1, 1])
        score, _ = velocity_direction_score(tf_vel, tgt_vel, edge_sign=1)
        assert score == 0.0


class TestTopologyFeatures:
    """Tests for network topology feature computation."""

    def test_simple_chain(self):
        """Chain A->B->C should give correct in/out degrees."""
        edges = [("A", "B", 1.0), ("B", "C", 1.0)]
        features = compute_topology_features(edges)
        assert features["A"]["out_degree"] == 1
        assert features["A"]["in_degree"] == 0
        assert features["C"]["in_degree"] == 1
        assert features["C"]["out_degree"] == 0

    def test_hub_node(self):
        """Hub with many outgoing edges should have high hub score."""
        edges = [(f"hub", f"t{i}", 1.0) for i in range(10)]
        features = compute_topology_features(edges)
        assert features["hub"]["out_degree"] == 10
