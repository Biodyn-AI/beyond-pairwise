"""Unit tests for the conditionality module."""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from conditionality.regime_partitioning import partition_regimes
from conditionality.permutation_test import permutation_delta_test
from conditionality.ceiling_effect import compute_ceiling_fraction
from conditionality.changepoint import detect_edge_changepoints


class TestRegimePartitioning:
    """Tests for regime partitioning logic."""

    def test_median_split_balanced(self):
        """Median split should produce roughly equal partitions."""
        rng = np.random.default_rng(42)
        X = rng.normal(0, 1, (100, 5))
        high, low = partition_regimes(X, gene_index=0, method="median")
        assert abs(high.sum() - low.sum()) <= 1

    def test_tertile_split_excludes_middle(self):
        """Tertile split should have fewer cells in each group than median."""
        rng = np.random.default_rng(42)
        X = rng.normal(0, 1, (300, 5))
        high, low = partition_regimes(X, gene_index=0, method="tertile")
        # Each tertile should have roughly 1/3 of cells
        assert high.sum() < 150
        assert low.sum() < 150

    def test_invalid_method_raises(self):
        """Unknown method should raise ValueError."""
        X = np.ones((10, 2))
        with pytest.raises(ValueError, match="Unknown"):
            partition_regimes(X, gene_index=0, method="invalid")


class TestPermutationTest:
    """Tests for permutation delta test."""

    def test_identical_distributions(self):
        """Identical distributions should produce non-significant p-value."""
        rng = np.random.default_rng(42)
        scores = rng.normal(0, 1, 200)
        delta, pval, null = permutation_delta_test(
            scores[:100], scores[100:], n_permutations=1000, seed=42
        )
        assert pval > 0.05

    def test_different_distributions(self):
        """Clearly different distributions should produce significant p-value."""
        high = np.ones(100) * 10.0
        low = np.zeros(100)
        delta, pval, _ = permutation_delta_test(
            high, low, n_permutations=1000, seed=42
        )
        assert pval < 0.01
        assert delta == pytest.approx(10.0, abs=0.01)


class TestCeilingEffect:
    """Tests for ceiling fraction computation."""

    def test_all_at_ceiling(self):
        """All scores at 1.0 should give ceiling fraction of 1.0."""
        scores = np.ones(100)
        frac, mask = compute_ceiling_fraction(scores, ceiling_threshold=0.95)
        assert frac == 1.0
        assert mask.all()

    def test_none_at_ceiling(self):
        """Low scores should give ceiling fraction of 0.0."""
        scores = np.zeros(100)
        frac, mask = compute_ceiling_fraction(scores, ceiling_threshold=0.95)
        assert frac == 0.0


class TestChangepoint:
    """Tests for changepoint detection."""

    def test_no_changepoints_in_constant(self):
        """Constant series should have no changepoints."""
        scores = np.ones(100)
        cps = detect_edge_changepoints(scores)
        assert len(cps) == 0

    def test_detects_step_change(self):
        """Clear step function should produce at least one changepoint."""
        scores = np.concatenate([np.zeros(50), np.ones(50)])
        cps = detect_edge_changepoints(scores, min_segment_length=10)
        assert len(cps) >= 1
        # Changepoint should be near index 50
        assert any(abs(cp - 50) < 10 for cp in cps)
