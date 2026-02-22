"""Dimension 2: Temporal directionality analysis.

Tests whether inferred TF-to-target edge directions are temporally
faithful using lagged correlations, RNA velocity, and perturbation data.
"""

from .lagged_correlation import compute_lagged_xcorr, assess_lag_consistency
from .velocity_proxy import velocity_direction_score
from .perturbation_validation import perturbation_attenuation_test
from .topology_features import compute_topology_features
