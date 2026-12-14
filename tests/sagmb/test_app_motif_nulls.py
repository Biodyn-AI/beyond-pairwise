import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sagmb.motifs import app_nulls, graph, scores


def test_independent_permutation_preserves_each_gene_in_every_stratum():
    expression = np.arange(64).reshape(16, 4)
    strata = [np.arange(12), np.arange(12, 15), np.arange(15, 16)]
    permuted = app_nulls.permute_columns(expression, strata, np.random.default_rng(42))
    for rows in strata:
        np.testing.assert_array_equal(np.sort(permuted[rows], axis=0), expression[rows])
    assert not np.array_equal(permuted[:12, 0] // 4, permuted[:12, 1] // 4)


def test_depth_groups_keep_ties_and_cell_types_separate():
    cells = pd.DataFrame({"donor_id": ["D"] * 8, "10X_run": ["R"] * 8,
                          "cell_type": ["A"] * 6 + ["B"] * 2,
                          "lib_decontx_nondom": [10, 10, 10, 10, 20, 30, 10, 10]})
    groups = app_nulls.depth_strata(cells)
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(8))
    assert any(np.array_equal(rows, np.arange(4)) for rows in groups)
    assert any(np.array_equal(rows, [6, 7]) for rows in groups)


def test_rank_graph_matches_direct_spearman_enumeration():
    expression = np.random.default_rng(7).poisson(1.3, (31, 8))
    keys = graph.tie_keys("test:alveolar", 3, 8)
    observed = app_nulls.ranked_edges(scores.midranks(expression), 3, keys, 10)
    expected = graph.top_edges(np.abs(spearmanr(expression).statistic[:3]), keys, 10)
    np.testing.assert_array_equal(observed, expected)


def test_both_nulls_use_the_same_observed_graph(monkeypatch):
    monkeypatch.setattr(app_nulls, "DRAWS", 50)
    cells = pd.DataFrame({"donor_id": np.repeat(["a", "b"], 40), "10X_run": "r", "cell_type": "c",
                          "lib_decontx_nondom": np.arange(80) + 10})
    panel = pd.DataFrame({"is_tf": [True] * 6 + [False] * 34})
    expression = np.random.default_rng(42).poisson(1.3, (80, 40))
    summary = app_nulls.compare(cells, panel, expression)
    assert set(summary.null) == {"degree_swap", "stratified_permutation"}
    assert summary.groupby("edges").triangles.nunique().eq(1).all()
    swaps = summary[summary.null.eq("degree_swap")]
    np.testing.assert_array_equal(swaps.null_tf_dyads_mean, swaps.tf_dyads)
    assert summary.p_upper.between(1/51, 1).all()
