"""Dimension 1: Cell-state conditionality analysis.

Tests whether inferred GRN edge strengths vary meaningfully across
cell states defined by expression-level regime partitioning.
"""

from .regime_partitioning import partition_regimes, assign_cells_to_regimes
from .permutation_test import permutation_delta_test
from .ceiling_effect import compute_ceiling_fraction
from .changepoint import detect_edge_changepoints
