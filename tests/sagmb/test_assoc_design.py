"""Tests of the C4 design builder (``sagmb.assoc.design``) on tiny hand-made files.

The files under ``tmp_path`` hold 9 donors, 3 analysis states, 8 reference pairs and two lineage gene tables,
small enough for E1, the screen, the union over the lineages and the eligible donors to be listed by hand below.
"""
from __future__ import annotations

import statistics

import numpy as np
import pandas as pd
import pytest

from sagmb import common
from sagmb.assoc import design as e4
from sagmb.assoc import splits as sp
from sagmb.sim.assoc import inputs as si

# ----------------------------------------------------------------------------
# The tiny design
# ----------------------------------------------------------------------------

DONORS = ("TSP1", "TSP10", "TSP2", "TSP3", "TSP4", "TSP5", "TSP6", "TSP7", "TSP8")      # code-point order
STATES = ("alpha", "beta", "gamma")
N_JK = np.array([[10, 5, 1], [20, 5, 2], [30, 5, 3], [40, 5, 4], [50, 5, 5], [60, 5, 6], [70, 5, 0], [80, 5, 0],
                 [90, 0, 0]])
CELLS = N_JK.sum(axis=1)                                    # 16, 27, 38, 49, 60, 71, 75, 85, 90; total 511
PAIRS = (("TF_A", "G1"), ("TF_A", "G2"), ("TF_A", "G3"), ("TF_A", "TF_B"), ("TF_B", "G1"), ("TF_B", "G4"),
         ("TF_C", "G2"), ("TF_C", "G5"))
ALL, FIRST8, FIRST6 = DONORS, DONORS[:8], DONORS[:6]
# the donors with a passing block per (edge, state); an edge-state with fewer than 5 donors is not stored
PASSING = {
    (0, "alpha"): ALL, (0, "beta"): FIRST8, (0, "gamma"): DONORS[:5],
    (1, "alpha"): FIRST8, (1, "beta"): FIRST6,
    (2, "alpha"): ALL,
    (3, "alpha"): ALL, (3, "gamma"): FIRST6,
    (4, "alpha"): DONORS[1:], (4, "beta"): FIRST8,
    (5, "beta"): DONORS[2:7], (5, "gamma"): DONORS[1:6],
    (6, "alpha"): ALL, (6, "beta"): FIRST8, (6, "gamma"): FIRST6,
    (7, "alpha"): ALL, (7, "beta"): FIRST8,
}
# by hand: eligible states (>= J donors) per edge, then E1 = at least 2 of them
E1_J5 = (0, 1, 3, 4, 5, 6, 7)       # edge 2 has one state
E1_J8 = (0, 4, 6, 7)                # edges 1, 3 and 5 keep one state or none at 8 donors
# gene tables of the two lineages: (id, is_tf, n_nonzero, r2_t); n_cells 1000 and 500
GENES_B = (("TF_A", True, 100, 0.5),        # exactly 10%: detected; kept
           ("TF_B", True, 99, 0.5),         # 9.9%: not detected
           ("TF_C", True, 500, 0.01),       # R2 exactly at the threshold: kept
           ("TF_D", True, 700, 0.2), ("G1", False, 400, 0.2),
           ("G2", False, 400, 0.009),       # detected, R2 below the threshold
           ("G3", False, 999, 0.9),
           ("G4", False, 300, float("nan")),    # no R2: not kept
           ("G5", False, 150, 0.3), ("GX", False, 50, 0.9))
GENES_M = (("TF_A", True, 60, 0.02), ("TF_B", True, 50, 0.3), ("TF_C", True, 49, 0.9), ("G1", False, 250, 0.5),
           ("G2", False, 100, 0.011), ("G3", False, 200, 0.0), ("G4", False, 80, 0.05), ("G5", False, 500, 0.6))
# by hand: kept in B_plasma: TF_A, TF_C, TF_D, G1, G3, G5; in mono_macro: TF_A, TF_B, G1, G2, G4, G5
E2_B = (0, 2, 7)
E2_M = (0, 1, 3, 4, 5)
E4_J5 = (0, 1, 3, 4, 5, 7)          # E1(5) without edge 6 (in no E2); edge 2 is in E2 but not in E1
E4_J8 = (0, 4, 7)
GENE_TABLE = {"TF_A": (0.50, 1.0), "TF_B": (0.40, 2.0), "TF_C": (0.30, 3.0), "TF_D": (0.1, 0.1), "G1": (0.9, 0.5),
              "G2": (0.8, 1.5), "G3": (0.7, 2.5), "G4": (0.6, 0.25), "G5": (0.2, 4.0)}      # detection, mean_x
LINEAGE_CELLS = {
    "B_plasma": {("TSP1", "B cell"): 3, ("TSP1", "plasma cell"): 2, ("TSP10", "B cell"): 1,
                 ("TSP2", "plasma cell"): 4, ("TSP5", "B cell"): 2, ("TSP5", "plasma cell"): 1},
    "mono_macro": {("TSP1", "classical monocyte"): 2, ("TSP1", "intermediate monocyte"): 1,
                   ("TSP1", "macrophage"): 3, ("TSP3", "macrophage"): 5, ("TSP8", "classical monocyte"): 4},
}
COUNTS_B = np.array([[3, 2], [1, 0], [0, 4], [0, 0], [0, 0], [2, 1], [0, 0], [0, 0], [0, 0]])
COUNTS_M = np.array([[2, 1, 3], [0, 0, 0], [0, 0, 0], [0, 0, 5], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0],
                     [4, 0, 0]])


def _frames() -> dict:
    """The tables of the tiny design."""
    blocks, set_blocks = [], []
    block_of: dict = {}

    def add(donor, state, tissue, n, block):
        blocks.append({"block_id": f"{donor}|{tissue}|{state}|3p", "dataset": "immune", "donor": donor,
                       "tissue": tissue, "state": state, "stratum": "3p", "n_in_cap": n, "eligible": True,
                       "regime_eligible": True})
        set_blocks.append({"block": block, "block_id": f"{donor}|{tissue}|{state}|3p", "donor_id": donor,
                           "state": state, "n_in_cap": n})
        block_of.setdefault((donor, state), []).append(block)

    number = 3
    for j, donor in enumerate(DONORS):
        for k, state in enumerate(STATES):
            if not N_JK[j, k]:
                continue
            if (donor, state) == ("TSP1", "alpha"):             # two label blocks of one donor and state
                add(donor, state, "blood", 4, number)
                add(donor, state, "marrow", 6, number + 1)
            else:
                add(donor, state, "blood", int(N_JK[j, k]), number)
            number += 7
    blocks += [                                                 # rows that the filter leaves out
        {"block_id": "TSP1|blood|alpha|5p", "dataset": "immune", "donor": "TSP1", "tissue": "blood",
         "state": "alpha", "stratum": "5p", "n_in_cap": 100, "eligible": True, "regime_eligible": True},
        {"block_id": "L1|lung|alpha|3p", "dataset": "lung", "donor": "L1", "tissue": "lung", "state": "alpha",
         "stratum": "3p", "n_in_cap": 100, "eligible": True, "regime_eligible": True},
        {"block_id": "TSP9|blood|alpha|3p", "dataset": "immune", "donor": "TSP9", "tissue": "blood",
         "state": "alpha", "stratum": "3p", "n_in_cap": 7, "eligible": False, "regime_eligible": True},
        {"block_id": "TSP1|blood|delta|3p", "dataset": "immune", "donor": "TSP1", "tissue": "blood",
         "state": "delta", "stratum": "3p", "n_in_cap": 9, "eligible": True, "regime_eligible": False}]

    es, listed = [], []
    for (edge, state), donors in sorted(PASSING.items()):
        mine = []
        for donor in donors:
            own = block_of[(donor, state)]
            # edge 2 passes in one of the two alpha blocks of TSP1, the other edges in both
            mine += own[1:] if (edge == 2 and len(own) == 2) else own
        es.append({"dataset": "immune", "edge": edge, "tf": PAIRS[edge][0], "target": PAIRS[edge][1],
                   "state": state, "n_donors": len(donors), "n_blocks": len(mine), "block_start": len(listed)})
        listed += sorted(mine)

    rows = [("immune", "E_ref", pd.NA, tf, tg) for tf, tg in PAIRS]
    rows += [("immune", "E1", 5, *PAIRS[e]) for e in E1_J5] + [("immune", "E1", 8, *PAIRS[e]) for e in E1_J8]
    rows += [("lung", "E_ref", pd.NA, "TF_A", "G9"), ("lung", "lung_pairs", pd.NA, "TF_A", "G9")]
    membership = pd.DataFrame(rows, columns=["dataset", "set", "j_min", "tf", "target"])
    membership["j_min"] = membership["j_min"].astype("Int64")
    membership.insert(3, "lineage", "")

    def gene_frame(genes, n_cells):
        return pd.DataFrame({"ensembl_id": [g[0] for g in genes], "set": "E_forced", "is_tf": [g[1] for g in genes],
                             "n_nonzero": [g[2] for g in genes], "n_cells": n_cells,
                             "detect_frac": [g[2] / n_cells for g in genes], "r2_t": [g[3] for g in genes]})

    def cell_frame(counts):
        donor, state = [], []
        for (d, s), n in counts.items():
            donor += [d] * n
            state += [s] * n
        return pd.DataFrame({"row": range(len(donor)), "donor": donor, "state": state, "u": 0.5})

    return {
        "blocks": pd.DataFrame(blocks), "set_blocks": pd.DataFrame(set_blocks), "edge_states": pd.DataFrame(es),
        "edge_state_blocks": pd.DataFrame({"block": np.array(listed, dtype=np.int32)}), "membership": membership,
        "gene_temporal.B_plasma": gene_frame(GENES_B, 1000), "gene_temporal.mono_macro": gene_frame(GENES_M, 500),
        "cells.B_plasma": cell_frame(LINEAGE_CELLS["B_plasma"]),
        "cells.mono_macro": cell_frame(LINEAGE_CELLS["mono_macro"]),
        "genes": pd.DataFrame({"col": range(len(GENE_TABLE)), "ensembl_id": list(GENE_TABLE),
                               "detection": [v[0] for v in GENE_TABLE.values()],
                               "mean_x": [v[1] for v in GENE_TABLE.values()]}),
        "outcomes": pd.DataFrame({"entry": [1, 1, 1, 2], "rule": ["cond.j_min_rule"] * 3 + ["cond.other"],
                                  "value": ["5", "5", "5", "0.5"], "outcome": "evaluated"}),
    }


def _write(root, change=None) -> e4.Sources:
    """Write the tiny design under ``root`` (``change`` may alter the frames first) and return its sources."""
    frames = _frames()
    if change is not None:
        change(frames)
    tables, out = root / "tables", root / "out"
    for lin in e4.LINEAGES:
        (out / "pseudotime" / lin).mkdir(parents=True, exist_ok=True)
        frames[f"gene_temporal.{lin}"].to_parquet(out / "pseudotime" / lin / "gene_temporal.parquet")
        frames[f"cells.{lin}"].to_parquet(out / "pseudotime" / lin / "cells.parquet")
    (out / "design_sets" / "immune").mkdir(parents=True, exist_ok=True)
    (out / "marginals" / "immune").mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    frames["membership"].to_parquet(out / "design_sets" / "membership.parquet")
    frames["set_blocks"].to_parquet(out / "design_sets" / "immune" / "blocks.parquet")
    frames["edge_states"].to_parquet(out / "design_sets" / "immune" / "edge_states.parquet")
    frames["edge_state_blocks"].to_parquet(out / "design_sets" / "immune" / "edge_state_blocks.parquet")
    frames["genes"].to_parquet(out / "marginals" / "immune" / "dataset_genes.parquet")
    frames["blocks"].to_csv(tables / "design_blocks.csv", index=False)
    frames["outcomes"].to_csv(tables / "sim_cond_switch_outcomes.csv", index=False)
    return e4.sources(tables=tables, out=out)


@pytest.fixture(scope="module")
def design(tmp_path_factory):
    src = _write(tmp_path_factory.mktemp("tiny"))
    assert not src.pinned
    return e4.build(src)


def _donor_set(elig_row) -> set[str]:
    return {DONORS[j] for j in np.flatnonzero(elig_row)}


# ----------------------------------------------------------------------------
# Donors, weights, counts
# ----------------------------------------------------------------------------


def test_donors_weights_and_state_counts(design):
    assert design.donors == DONORS and design.states == STATES and design.D == 9
    assert np.array_equal(design.n_jk, N_JK)                    # the 5' row, the lung row, the ineligible block
    assert design.cells.tolist() == [16, 27, 38, 49, 60, 71, 75, 85, 90]        # and the other state are left out
    assert np.allclose(design.w, CELLS / 511) and abs(design.w.sum() - 1) < 1e-15
    assert e4.kish(design.w) == pytest.approx(511 ** 2 / float((CELLS ** 2).sum()))
    assert e4.kish([0.25] * 4) == pytest.approx(4.0)
    assert design.lineages == ("B_plasma", "mono_macro")
    assert design.lineage_states == (("B cell", "plasma cell"),
                                     ("classical monocyte", "intermediate monocyte", "macrophage"))
    assert np.array_equal(design.lineage_counts[0], COUNTS_B) and np.array_equal(design.lineage_counts[1], COUNTS_M)
    assert design.split_states == ("analysis|alpha", "analysis|beta", "analysis|gamma", "B_plasma|B cell",
                                   "B_plasma|plasma cell", "mono_macro|classical monocyte",
                                   "mono_macro|intermediate monocyte", "mono_macro|macrophage")
    assert np.array_equal(design.split_counts, np.concatenate([N_JK, COUNTS_B, COUNTS_M], axis=1))
    assert design.j_star == 5
    assert not design.cells.flags.writeable and not design.split_counts.flags.writeable


def test_application_splits_follow_their_streams(design):
    s = design.splits
    assert s.order.shape == (50, 9) and s.half.shape == (50, 9) and s.W.shape == (50, 2)
    for r in (0, 7, 49):
        order = common.rng(f"assoc.split.r{r:02d}").permutation(9)
        assert s.order[r].tolist() == order.tolist()
        assert s.half[r].tolist() == sp.split_reference(order, design.split_counts).tolist()
        assert s.W[r, 0] == CELLS[s.half[r] == 1].sum() / 511 and s.W[r, 1] == CELLS[s.half[r] == 2].sum() / 511
    sizes = (s.half == 1).sum(axis=1)
    assert set(np.maximum(sizes, 9 - sizes).tolist()) == {5}        # a half closes at ceil(9 / 2) donors
    assert np.array_equal(sp.split_batch(s.order, design.split_counts), s.half)
    assert (s.ties >= 0).all() and len(s.ties) == 50
    assert len({tuple(o) for o in s.order.tolist()}) == 50


# ----------------------------------------------------------------------------
# E1, the screen, E2 and E4
# ----------------------------------------------------------------------------


def test_screen_counts_and_e2(design):
    b, m = design.screen["B_plasma"], design.screen["mono_macro"]
    assert (b["n_tf_detected"], b["n_tf_kept"], b["n_gene_detected"], b["n_gene_kept"]) == (3, 3, 8, 6)
    assert (m["n_tf_detected"], m["n_tf_kept"], m["n_gene_detected"], m["n_gene_kept"]) == (2, 2, 7, 6)
    assert (b["n_e2_pairs"], b["n_e2_tfs"], b["n_e2_targets"]) == (len(E2_B), 2, 3)
    assert (m["n_e2_pairs"], m["n_e2_tfs"], m["n_e2_targets"]) == (len(E2_M), 2, 4)
    assert design.e2_union == len(set(E2_B) | set(E2_M)) == 7 and design.e2_both == 1
    kept, counts = e4.screen(_frames()["gene_temporal.B_plasma"])
    assert kept == {"TF_A", "TF_C", "TF_D", "G1", "G3", "G5"} and counts["n_gene_kept"] == 6
    kept, _ = e4.screen(_frames()["gene_temporal.mono_macro"])
    assert kept == {"TF_A", "TF_B", "G1", "G2", "G4", "G5"}
    frame = _frames()["gene_temporal.B_plasma"]
    with pytest.raises(ValueError):
        e4.screen(pd.concat([frame, frame.iloc[:1]]))


def test_e1_and_e4_by_hand(design):
    assert design.n_eref == 8
    # E1(5): targets G1, G2, TF_B, G4, G5; E1(8): targets G1, G2, G5
    assert design.e1 == {5: (7, 3, 5), 8: (4, 3, 3), 12: (0, 0, 0), 16: (0, 0, 0)}
    assert design.e4_sizes == {5: 6, 8: 3, 12: 0, 16: 0}
    a, b = design.e4[5], design.e4[8]
    assert a.edge.tolist() == list(E4_J5) and b.edge.tolist() == list(E4_J8)
    assert list(zip(a.tf_id, a.target_id)) == [PAIRS[e] for e in E4_J5]
    assert a.tf_ids == ("TF_A", "TF_B", "TF_C") and a.target_ids == ("G1", "G2", "G4", "G5", "TF_B")
    assert a.tf.tolist() == [0, 0, 0, 1, 1, 2] and a.tg.tolist() == [0, 1, 4, 0, 2, 3]
    assert (a.n, a.n_T, a.n_G) == (6, 3, 5)
    assert b.tf.tolist() == [0, 1, 2] and b.tg.tolist() == [0, 0, 1] and b.target_ids == ("G1", "G5")
    # the lineage set of each edge: (B_plasma, mono_macro)
    assert a.lineage.tolist() == [[True, True], [False, True], [False, True], [False, True], [False, True],
                                  [True, False]]
    assert b.lineage.tolist() == [[True, True], [False, True], [True, False]]
    for J in (12, 16):
        e = design.e4[J]
        assert e.n == 0 and e.elig.shape == (0, 3, 9) and e.cov.shape == (0, 6) and e.tf_ids == ()


def test_eligible_states_and_donors_by_hand(design):
    a, b = design.e4[5], design.e4[8]
    assert a.K.tolist() == [3, 2, 2, 2, 2, 2] and b.K.tolist() == [2, 2, 2]
    assert a.elig.shape == (6, 3, 9) and a.elig.dtype == bool
    for i, edge in enumerate(E4_J5):
        for k, state in enumerate(STATES):
            want = set(PASSING.get((edge, state), ()))          # every stored edge-state has >= 5 donors
            assert _donor_set(a.elig[i, k]) == want
    # at J = 8 the gamma state of edge 0 (5 donors) is not eligible, and edge 4 keeps alpha (8 donors) and beta
    assert _donor_set(b.elig[0, 0]) == set(ALL) and _donor_set(b.elig[0, 1]) == set(FIRST8)
    assert not b.elig[0, 2].any()
    assert _donor_set(b.elig[1, 0]) == set(DONORS[1:]) and _donor_set(b.elig[1, 1]) == set(FIRST8)
    # a donor with two passing blocks of a state counts once
    assert int(a.elig[0, 0].sum()) == 9
    # no donor is eligible in a state in which it has no cell
    assert not (a.elig & (N_JK.T == 0)[None]).any()


def test_e1_from_the_functions():
    f = _frames()
    es_edge, es_state, has = e4.edge_state_donors(f["edge_states"], f["edge_state_blocks"], f["set_blocks"], DONORS,
                                                  STATES)
    assert has.shape == (len(PASSING), 9)
    for i, ((edge, state), donors) in enumerate(sorted(PASSING.items())):
        assert es_edge[i] == edge and STATES[es_state[i]] == state and _donor_set(has[i]) == set(donors)
    for J, want in ((5, E1_J5), (8, E1_J8)):
        member, _ = e4.e1_members(8, es_edge, has, J)
        assert tuple(np.flatnonzero(member)) == want
    member, eligible = e4.e1_members(8, es_edge, has, 9)    # 9 donors: the alpha state of edges 0, 2, 3, 6 and 7,
    assert not member.any() and int(eligible.sum()) == 5    # so no pair has 2 states
    ref_tf, ref_target = e4.reference_pairs(f["membership"])
    assert list(zip(ref_tf, ref_target)) == list(PAIRS)
    assert e4.listed_e1(f["membership"], 5) == {PAIRS[e] for e in E1_J5}
    assert e4.listed_e1(f["membership"], 8) == {PAIRS[e] for e in E1_J8} and e4.listed_e1(f["membership"], 12) == set()
    kept_b, _ = e4.screen(f["gene_temporal.B_plasma"])
    assert tuple(np.flatnonzero(e4.e2_members(ref_tf, ref_target, kept_b))) == E2_B


# ----------------------------------------------------------------------------
# Sizes, covariates, Z
# ----------------------------------------------------------------------------


def test_sizes_by_lineage_set(design):
    a = design.e4[5]
    s = a.sizes()
    # TF_A has 3 edges, TF_B 2, TF_C 1: P_T = 6 + 2; G1 has 2 edges: P_G = 2
    assert (s["n_edges"], s["n_tfs"], s["n_targets"], s["P_T"], s["P_G"]) == (6, 3, 5, 8, 2)
    assert s["tf_out_degree"] == pytest.approx({"min": 1.0, "q25": 1.5, "median": 2.0, "q75": 2.5, "q90": 2.8,
                                                "max": 3.0, "mean": 2.0})
    assert s["target_in_degree"]["max"] == 2.0 and s["target_in_degree"]["mean"] == pytest.approx(6 / 5)
    assert a.sizes("both_lineages")["n_edges"] == 1 and a.sizes("one_lineage")["n_edges"] == 5
    assert a.sizes("B_plasma_only")["n_edges"] == 1
    m = a.sizes("mono_macro_only")                  # edges 1, 3, 4, 5: TF_A and TF_B with 2 edges each
    assert (m["n_edges"], m["n_tfs"], m["n_targets"], m["P_T"], m["P_G"]) == (4, 2, 4, 4, 0)
    t = e4.size_table(design)
    assert len(t) == 4 * len(e4.SUBSETS) and set(t["J"]) == {5, 8, 12, 16}
    row = t[(t["J"] == 8) & (t["subset"] == "all")].iloc[0]
    assert (row["n_edges"], row["n_tfs"], row["n_targets"], row["P_T"], row["P_G"]) == (3, 3, 2, 0, 2)
    empty = t[(t["J"] == 16) & (t["subset"] == "all")].iloc[0]
    assert empty["n_edges"] == 0 and np.isnan(empty["tf_out_degree_max"])
    with pytest.raises(ValueError):
        a.subset("AT2_AT1_only")


def test_pair_counts_against_a_double_loop():
    g = common.rng("test.assoc.design.pairs")
    tf, tg = g.integers(0, 6, 40), g.integers(0, 15, 40)
    assert e4.pair_counts(tf) == sum(tf[i] == tf[j] for i in range(40) for j in range(40) if i != j)
    assert e4.pair_counts(tg) == sum(tg[i] == tg[j] for i in range(40) for j in range(40) if i != j)
    s = e4.sizes(tf, tg)
    assert s["n_tfs"] == len(set(tf.tolist())) and s["n_targets"] == len(set(tg.tolist()))
    assert e4.sizes([], [])["n_edges"] == 0 and e4.sizes([], [])["tf_out_degree"] == {}
    assert e4.degree_summary([0, 0, 4, 2, 0])["mean"] == 3.0     # nodes without an edge are not counted


def test_covariates_and_z(design):
    a = design.e4[5]
    # log mean TF, detection TF, log mean target, detection target, out-degree and in-degree over E_ref
    want = [[1.0, 0.5, 0.5, 0.9, 4, 2], [1.0, 0.5, 1.5, 0.8, 4, 2], [1.0, 0.5, 2.0, 0.4, 4, 1],
            [2.0, 0.4, 0.5, 0.9, 2, 2], [2.0, 0.4, 0.25, 0.6, 2, 1], [3.0, 0.3, 4.0, 0.2, 2, 1]]
    assert np.allclose(a.cov, want) and a.cov.shape == (6, len(e4.COVARIATES))
    x, y = [r[0] for r in want], [r[2] for r in want]
    zx = [(v - statistics.fmean(x)) / statistics.pstdev(x) for v in x]
    zy = [(v - statistics.fmean(y)) / statistics.pstdev(y) for v in y]
    total = [p + q for p, q in zip(zx, zy)]
    z = [(v - statistics.fmean(total)) / statistics.pstdev(total) for v in total]
    assert np.allclose(a.Z, z) and abs(a.Z.mean()) < 1e-12 and a.Z.std() == pytest.approx(1.0)
    assert np.array_equal(e4.standardise([2.0, 2.0]), [0.0, 0.0])
    # at J = 8 the covariates are the same per gene, and Z is standardised over the three edges of that set
    b = design.e4[8]
    assert np.allclose(b.cov[:, 0], [1.0, 2.0, 3.0]) and np.allclose(b.cov[:, 4], [4, 2, 2])
    assert b.Z.std() == pytest.approx(1.0)


# ----------------------------------------------------------------------------
# Refused inputs
# ----------------------------------------------------------------------------


def test_refused_inputs(tmp_path):
    def other_e1(f):                                # the stored E1 list lacks a pair that the blocks give
        m = f["membership"]
        f["membership"] = m[~((m["set"] == "E1") & (m["tf"] == "TF_C") & (m["target"] == "G5"))]

    def other_state(f):                             # a passing block of an alpha edge-state is a beta block
        beta = f["set_blocks"].loc[f["set_blocks"]["state"] == "beta", "block"].iloc[0]
        f["edge_state_blocks"].loc[0, "block"] = beta

    def other_donor(f):                             # a lineage cell of a donor that is not an analysis donor
        f["cells.B_plasma"] = pd.concat([f["cells.B_plasma"], pd.DataFrame(
            {"row": [99], "donor": ["TSP9"], "state": ["B cell"], "u": [0.1]})], ignore_index=True)

    def other_lineage_state(f):
        f["cells.mono_macro"].loc[0, "state"] = "neutrophil"

    def missing_gene(f):
        f["genes"] = f["genes"][f["genes"]["ensembl_id"] != "G5"]

    def other_blocks(f):                            # the blocks of the stored sets are not those of design_blocks
        f["set_blocks"].loc[0, "n_in_cap"] += 1

    def other_count(f):                             # the stored donor count of an edge-state is wrong
        f["edge_states"].loc[0, "n_donors"] = 7

    def two_j(f):
        f["outcomes"].loc[0, "value"] = "8"

    for i, change in enumerate((other_e1, other_state, other_donor, other_lineage_state, missing_gene, other_blocks,
                                other_count, two_j)):
        with pytest.raises(ValueError):
            e4.build(_write(tmp_path / f"case{i}", change))


def test_j_star_and_sources(tmp_path):
    p = tmp_path / "outcomes.csv"
    pd.DataFrame({"entry": [1, 1, 3], "value": ["12", "12", "none"]}).to_csv(p, index=False)
    assert e4.read_j_star(p) == 12
    pd.DataFrame({"entry": [1, 3], "value": ["6", "none"]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        e4.read_j_star(p)                           # not a J candidate
    pd.DataFrame({"entry": [2], "value": ["5"]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        e4.read_j_star(p)                           # no row of entry 1
    assert e4.sources().pinned and e4.sources().tables == common.TABLES and e4.sources().out == common.OUT
    assert not e4.sources(out=tmp_path).pinned and not e4.sources(tables=tmp_path).pinned


# ----------------------------------------------------------------------------
# The simulator's inputs from the same files
# ----------------------------------------------------------------------------


def test_simulator_inputs_from_the_tiny_files(tmp_path, design):
    inp = si.build(_write(tmp_path / "again"))
    assert inp.J_main == 5 and inp.j_star == 5 and inp.arm_g == ()      # the other sets have fewer than 200 edges
    assert dict(inp.e4_sizes) == {5: 6, 8: 3, 12: 0, 16: 0} and list(inp.structures) == [5]
    s = inp.main
    assert (s.n, s.n_T, s.n_G, s.P_T, s.P_G, s.D) == (6, 3, 5, 8, 2, 9)
    assert s.tf.tolist() == [0, 0, 0, 1, 1, 2] and s.tg.tolist() == [0, 1, 4, 0, 2, 3]
    assert np.array_equal(s.elig, design.e4[5].elig) and np.array_equal(s.K, [3, 2, 2, 2, 2, 2])
    assert np.array_equal(s.n_jk, N_JK) and np.array_equal(s.N_state, design.split_counts)
    assert s.deff(0.2, 0.1) == pytest.approx(1 + 8 / 6 * 0.04 + 2 / 6 * 0.01)
    assert np.array_equal(inp.split_half, design.splits.half) and np.array_equal(inp.split_W, design.splits.W)
    t = si.rows(inp)
    value = {(q, J, sub, i): v for q, J, sub, i, v in t[list(si.COLUMNS[:5])].itertuples(index=False, name=None)}
    assert value[("n_edges", "8", "all", "")] == "3" and value[("P_G", "8", "all", "")] == "2"
    assert value[("n_edges", "16", "all", "")] == "0" and value[("n_e1_pairs", "5", "", "")] == "7"
    assert value[("screen_n_tf_kept", "", "B_plasma", "")] == "3" and value[("n_e2_pairs", "", "B_plasma", "")] == "3"
    assert value[("n_e2_targets", "", "mono_macro", "")] == "4"
    assert value[("n_e2_pairs", "", "any_lineage", "")] == "7" and value[("donor_cells", "", "", "TSP10")] == "27"
    assert value[("state_cells", "", "", "TSP1|mono_macro|macrophage")] == "3"
    assert si.check(inp, si.write(inp, tmp_path / "table.csv")) == []


# ----------------------------------------------------------------------------
# The real design (needs the stored files; deselected by default)
# ----------------------------------------------------------------------------


@pytest.mark.data
def test_real_design_gives_the_figures_of_the_keys():
    needed = [common.OUT / "design_sets" / "membership.parquet", common.TABLES / "design_blocks.csv",
              common.OUT / "pseudotime" / "B_plasma" / "gene_temporal.parquet"]
    if not all(p.exists() for p in needed):
        pytest.skip("the stored design files are not on this machine")
    d = e4.build()
    # assoc.splits and sim.assoc_structure: 20 donors, 160,090 cells, Kish number 8.56, largest weight 0.173
    assert len(d.donors) == 20 and list(d.donors) == sorted(d.donors)
    assert int(d.cells.sum()) == 160_090 and len(d.states) == 10 and d.split_counts.shape == (20, 15)
    assert round(e4.kish(d.w), 2) == 8.56 and round(float(d.w.max()), 3) == 0.173
    # assoc.e4: the screen keeps 405 of 598 detected TFs and 3,871 of 5,115 detected E genes in B_plasma, and 422
    # of 622 and 4,146 of 5,594 in mono_macro
    b, m = d.screen["B_plasma"], d.screen["mono_macro"]
    assert (b["n_tf_kept"], b["n_tf_detected"], b["n_gene_kept"], b["n_gene_detected"]) == (405, 598, 3871, 5115)
    assert (m["n_tf_kept"], m["n_tf_detected"], m["n_gene_kept"], m["n_gene_detected"]) == (422, 622, 4146, 5594)
    # shared.edge_sets: E_ref and E1 at the four J candidates (pairs, TFs, targets)
    assert d.n_eref == 17_110
    assert d.e1 == {5: (12638, 380, 2829), 8: (12597, 379, 2820), 12: (11290, 354, 2591), 16: (6222, 240, 1639)}
    # E4 is nested in J, inside E1 and inside the union of the two E2
    sizes = d.e4_sizes
    assert sizes[5] >= sizes[8] >= sizes[12] >= sizes[16] > 0 and sizes[5] <= min(d.e1[5][0], d.e2_union)
    assert set(d.e4[16].edge.tolist()) <= set(d.e4[12].edge.tolist()) <= set(d.e4[5].edge.tolist())
    assert d.e4[5].K.min() >= 2 and d.e4[5].K.max() <= 10 and d.j_star in e4.J_CANDIDATES
    assert (d.splits.half == 1).sum(axis=1).tolist() == [10] * 50
