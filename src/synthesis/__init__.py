"""Cross-dimension synthesis analysis.

Computes correlations across the three evaluation dimensions
(conditionality, directionality, motifs) and generates composite
quality cards for GRN inference assessment.
"""

from .cross_dimension_correlation import compute_cross_dimension_correlations
from .quality_card import generate_quality_card
