"""C4, association among the three per-edge properties (conditionality C, lead-lag L, motif participation M).

``splits``: the donor-half splits; ``estimator``: split-half reliabilities, cross-fitted correlations and the
disattenuated correlation; ``bootstrap``: the donor and TF x target bootstrap; ``decision``: intervals, tests and
outcomes; ``gate``: the within-property pilot quantities and the projection; ``partial``: the residualised
(partial) family; ``score_c``: the conditionality score; ``design``: the edge set E4 and its design quantities,
from one-gene and design inputs only.

The same functions serve the simulations (``sagmb.sim.assoc``) and the application.
"""
