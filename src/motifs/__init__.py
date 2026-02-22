"""Dimension 3: Higher-order circuit structure analysis.

Tests whether inferred GRN edges organize into enriched motif
architectures (feed-forward loops, feedback loops) beyond what
degree-preserving null models predict.
"""

from .triad_enumeration import enumerate_triads, classify_triad
from .degree_preserving_null import generate_null_ensemble
from .sign_coherence import compute_sign_coherence
from .pathway_aggregation import aggregate_by_pathway
