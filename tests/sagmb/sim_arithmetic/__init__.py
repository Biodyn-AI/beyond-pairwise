"""The committed arithmetic test of the F1 keys: its harness (``harness``) and its entry modules (``entries_*``).

``tests/sagmb/test_sim_arithmetic.py`` collects every module ``entries_<name>.py`` of this package; each defines
``register(reg)`` and fills the :class:`harness.Registry` it is given with anchored figures and flag lists.
"""
