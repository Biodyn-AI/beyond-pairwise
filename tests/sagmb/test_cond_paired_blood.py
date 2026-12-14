"""A two-donor hand calculation and reference implementations of the benchmark tests."""
import numpy as np
from scipy import stats

from sagmb.cond import paired_blood, stage2


def test_assignments_use_intact_pairs_and_account_for_complements():
    flips = list(paired_blood.assignments(3))
    assert len(flips) == 4
    np.testing.assert_array_equal(flips[0], [False, False, False])
    assert len({tuple(x) for f in flips for x in (f, ~f)}) == 8


def test_dgca_uses_cell_counts_ranks_and_the_spearman_variance():
    genes = np.array([[0, 0, 2, 1, 4, 8, 3, 0, 2, 5],
                      [1, 0, 1, 2, 3, 1, 2, 0, 3, 1]])
    lib = np.ones(10) * 99
    state = np.array([False] * 4 + [True] * 6)
    delta, p = paired_blood.pooled_test(genes, lib, np.array([[0, 1]]), state)
    rs = [stats.spearmanr(*genes[:, state == s]).statistic for s in (False, True)]
    expected = np.arctanh(rs[1]) - np.arctanh(rs[0])
    np.testing.assert_allclose(delta, [expected])
    np.testing.assert_allclose(p, [2 * stats.norm.sf(abs(expected) / np.sqrt(1.06 * (1 + 1 / 3)))])


def test_paired_contrast_agrees_with_paired_t_and_individual_cr2_fit():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(2, 7, 2))
    v = rng.uniform(.03, .15, size=z.shape)
    flips = np.array([False, True, True, False, True, False, False])
    obs = paired_blood.donor_tests(z, v, flips)
    for edge in range(len(z)):
        relabeled = z[edge].copy()
        relabeled[flips] = relabeled[flips, ::-1]
        contrast = stats.ttest_rel(relabeled[:, 1], relabeled[:, 0])
        np.testing.assert_allclose(obs['paired_p'][edge], contrast.pvalue)
        labels = (np.tile([0, 1], 7).reshape(7, 2) ^ flips[:, None]).ravel()
        fit = stage2.fit(z[edge].ravel(), v[edge].ravel(), labels, np.repeat(np.arange(7), 2))
        cr2 = stage2.contrast(fit, 1, m=0)
        np.testing.assert_allclose(obs['cr2_delta'][edge], cr2.delta)
        np.testing.assert_allclose(obs['cr2_lo'][edge], cr2.lo)
        assert np.isclose(obs['cr2_p'][edge], cr2.p) if cr2.testable else np.isnan(obs['cr2_p'][edge])


def test_exact_p_values_count_all_ties_including_the_observed_assignment():
    # The smaller DGCA p-value corresponds to the more extreme two-sided z-score.
    analytic = np.array([[.03, .6], [.03, .1], [.8, .2], [.4, .5]])
    np.testing.assert_array_equal(paired_blood.exact_block_p(analytic),
                                  [[.5, 1], [.5, .25], [1, .5], [.75, .75]])
