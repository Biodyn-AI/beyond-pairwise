"""Simulation layer of the SAGMB analysis (PRESPECIFIED section ``sim``).

``intervals``: the Monte Carlo intervals of ``shared.mc_interval``; ``c4_model``: the operating characteristics of
the C4 switch rules under the truncated normal law that ``sim.switch_register`` states; ``design_thresholds``: the
design-threshold checks of ``sim.replicate_policy`` (D) on the inputs that ``sim.design_inputs`` pins.  The
simulation stages build on them after F1.
"""
