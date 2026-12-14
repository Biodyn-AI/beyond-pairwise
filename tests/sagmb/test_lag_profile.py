"""Cross-check the analytic profiles, the scalar null and the shared donor variance."""
from itertools import combinations

import numpy as np
from numpy.testing import assert_allclose

from sagmb.leadlag import theta
from sagmb.leadlag.lag_profile import (
    FREQUENCIES, WINDOW, alternatives, evaluate_profiles, infer_profiles, lag_contrasts,
)


def test_formula_matches_correlogram_on_primary_grid():
    w = theta.window(WINDOW)
    angle = 2 * np.pi * theta.lattice() / (w.grid.size * np.diff(w.grid)[0])
    low, high = FREQUENCIES
    coefficients = np.array([0.3, -0.5])
    x = np.cos(low * angle) + np.cos(high * angle)
    y = np.cos(low * angle) + coefficients @ np.stack([np.sin(low * angle), np.sin(high * angle)])
    rho, _ = theta.lag_correlations(np.column_stack([x, y]), [0], [1], WINDOW, spearman=False)
    assert_allclose(evaluate_profiles(coefficients), lag_contrasts(rho)[:, 0], atol=1e-13)


def test_truth_and_strength_of_alternatives():
    null, coherent, cancelling = map(evaluate_profiles, alternatives().values())
    assert_allclose(null, 0)
    assert (coherent > 0).all()
    assert abs(cancelling.mean()) < 1e-14
    assert cancelling.min() < 0 < cancelling.max()
    assert_allclose(np.mean(coherent ** 2), np.mean(cancelling ** 2))


def test_equal_donor_halves_recover_variance_of_a_mean():
    donor_values = np.array([0.03, -0.08, 0.12, -0.04, 0.1, 0.17])
    half = np.array([donor_values[list(s)].mean() for s in combinations(range(6), 3)])
    half_profile = np.tile(half[:, None], (1, 3))
    full_profile = np.full(3, donor_values.mean())
    estimates = infer_profiles(full_profile, half_profile, np.ones(half.size), 5)
    assert_allclose(estimates['signed_se'], donor_values.std(ddof=1) / np.sqrt(6))
    assert_allclose(estimates['lag_se'], estimates['signed_se'])
    assert_allclose(estimates['omnibus_p'], min(1, 3 * estimates['signed_p']))


def test_reciprocal_directions_share_one_symmetry_hypothesis():
    from sagmb.leadlag.lag_profile import distinct_symmetry_tests
    import pandas as pd

    values = pd.Series([.02, .02, .9], index=pd.MultiIndex.from_tuples([("A", "B"), ("B", "A"), ("A", "C")]))
    assert_allclose(distinct_symmetry_tests(values).to_numpy(), [.02, .9])
