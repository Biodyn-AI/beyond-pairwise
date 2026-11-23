"""Tests of ``sagmb.leadlag.matching``: bins, pools, the ladder, the draws and the diagnostics.

The reference is a slow implementation with Python sets and loops written here (``slow_match``); it follows the
order of the draws that the module states, so a result must be reproduced from the two generators alone.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from sagmb.leadlag import matching as mt

RANKED = ("detect_frac", "mean_log", "r2_t")


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------


def ladder_table(n: int = 60) -> pd.DataFrame:
    """Gene i has rank i in every variable, so decile, quintile and tercile cells are runs of consecutive genes."""
    i = np.arange(n)
    return pd.DataFrame({"ensembl_id": [f"g{k:03d}" for k in i], "is_tf": False, "detect_frac": i / n,
                         "mean_log": i.astype(float), "r2_t": 0.01 + i / (2.0 * n), "cls": "monotone",
                         "q": i / n, "net_change": True})


def random_table(seed: int, n: int = 170, n_tf: int = 28, noise: float = 0.05) -> pd.DataFrame:
    """Nearly comonotone variables with ties in detection, a minority class, genes without net change, shuffled
    ids: joint cells are dense for some genes and thin for others, so every level of the ladder occurs."""
    g = np.random.default_rng(seed)
    z = g.normal(size=n)
    ids = [f"ENSG{k:011d}" for k in g.choice(10**6, size=n, replace=False)]
    is_tf = np.zeros(n, dtype=bool)
    is_tf[g.choice(n, size=n_tf, replace=False)] = True
    net = g.random(n) < 0.8

    def noisy():
        return z + noise * g.normal(size=n)

    return pd.DataFrame({
        "ensembl_id": ids, "is_tf": is_tf, "detect_frac": np.round(1.0 / (1.0 + np.exp(-noisy())), 2),
        "mean_log": noisy(), "r2_t": 0.05 + 0.02 * noisy(),
        "cls": np.where(g.random(n) < 0.85, "monotone", "landmark"),
        "q": np.where(net, np.round(0.5 + 0.15 * noisy(), 2), np.nan), "net_change": net})


def random_pairs(table: pd.DataFrame, seed: int, n_targets: int = 40):
    """Pairs (some targets are TFs), and excluded sets that hold the pair targets, other genes and unknown ids."""
    g = np.random.default_rng(1000 + seed)
    ids = table["ensembl_id"].to_numpy()
    tfs = g.choice(ids[table["is_tf"].to_numpy()], size=20, replace=False)
    targets = g.choice(ids, size=n_targets, replace=False)
    pairs = []
    for t in targets:
        for a in g.choice(tfs, size=int(g.integers(1, 5)), replace=False):
            if a != t:
                pairs.append((str(a), str(t)))
    excluded = {str(a): {t for b, t in pairs if b == a} | set(g.choice(ids, size=8, replace=False).tolist())
                | {"ENSGX_not_in_table"} for a in tfs}
    return pairs, excluded


def run(table, pairs, excluded, seed_c=0, seed_d=1, **kw) -> mt.Matching:
    return mt.match(table, [a for a, _ in pairs], [t for _, t in pairs], excluded,
                    np.random.default_rng(seed_c), np.random.default_rng(seed_d), **kw)


def id_sets(table, side: mt.MatchedSide) -> dict:
    ids = table["ensembl_id"].to_numpy().astype(str)
    return {ids[g]: [ids[k] for k in row if k >= 0] for g, row in zip(side.gene, side.members)}


# ----------------------------------------------------------------------------
# The slow reference
# ----------------------------------------------------------------------------


def slow_match(table, pairs, excluded, rng_c, rng_d, m=3, r=3, halfrise=False):
    ids = [str(x) for x in table["ensembl_id"]]
    n = len(ids)
    col = {c: dict(zip(ids, table[c].tolist())) for c in table.columns}

    def ranks(c, genes):
        return {g: i for i, g in enumerate(sorted(genes, key=lambda g: (float(col[c][g]), g)))}

    rk = {c: ranks(c, ids) for c in RANKED}
    moving = [g for g in ids if col["net_change"][g]]
    q_rank = ranks("q", moving)

    def half(g, k):
        return (k * q_rank[g]) // len(moving) if g in q_rank else "no net change"

    def cell(g, level, role):
        if level < 3:
            k = (10, 5, 3)[level]
            c = tuple((k * rk[v][g]) // n for v in RANKED) + (col["cls"][g],)
            if role == "decoy":
                return c + (half(g, k),)
            return c + (half(g, 5),) if halfrise else c
        if role == "decoy":
            return col["cls"][g], g in q_rank
        return (col["cls"][g], half(g, 5)) if halfrise else (col["cls"][g],)

    def climb(g, pool, size, rng, role):
        counts = [sum(cell(h, lev, role) == cell(g, lev, role) for h in pool) for lev in range(4)]
        for lev in range(3):
            cand = [h for h in pool if cell(h, lev, role) == cell(g, lev, role)]
            if len(cand) >= size:
                return sorted(cand[i] for i in rng.choice(len(cand), size=size, replace=False)), lev, counts
        cand = sorted((h for h in pool if cell(h, 3, role) == cell(g, 3, role)),
                      key=lambda h: (sum(abs(rk[v][g] - rk[v][h]) for v in RANKED), h))
        return sorted(cand[:size]), 3, counts

    non_tf = [g for g in sorted(ids) if not col["is_tf"][g]]
    controls, decoys = {}, {}
    for g in sorted({t for _, t in pairs}):
        out = set().union(*[set(excluded[a]) for a, t in pairs if t == g])
        pool = [h for h in non_tf if h != g and h not in out]
        controls[g] = climb(g, pool, m, rng_c, "control") + (pool,)
    for a in sorted({a for a, _ in pairs}):
        out = set(excluded[a])
        for b, t in pairs:
            if b == a:
                out |= {t} | set(controls[t][0])
        pool = [h for h in non_tf if h != a and h not in out]
        decoys[a] = climb(a, pool, r, rng_d, "decoy") + (pool,)
    return controls, decoys


def assert_side(table, side: mt.MatchedSide, slow: dict, size: int):
    ids = table["ensembl_id"].to_numpy().astype(str)
    assert list(ids[side.gene]) == sorted(slow)
    for i, g in enumerate(ids[side.gene]):
        members, level, counts, pool = slow[g]
        assert [ids[k] for k in side.members[i] if k >= 0] == members
        assert np.all(side.members[i, len(members):] == -1)
        assert side.n[i] == len(members) and side.level[i] == level and side.n_pool[i] == len(pool)
        assert sorted(ids[side.pool[i]]) == pool
        assert side.n_level[i].tolist() == counts
        assert bool(side.few_level0[i]) == (counts[0] < 5)
    assert side.size == size


# ----------------------------------------------------------------------------
# Bins
# ----------------------------------------------------------------------------


def test_ranks_and_bins_equal_a_brute_force_rank():
    table = random_table(3)
    ids = table["ensembl_id"].tolist()
    n = len(ids)
    b = mt.reference_bins(table)
    assert sorted(ids) == [ids[i] for i in b.order]
    for j, c in enumerate(RANKED):
        assert table[c].duplicated().any() or c != "detect_frac"          # detection has ties
        ordered = sorted(range(n), key=lambda i: (table[c].iloc[i], ids[i]))
        rank = np.empty(n, dtype=int)
        rank[ordered] = np.arange(n)
        assert np.array_equal(b.rank[:, j], rank)
        assert np.array_equal(mt.ordinal_rank(table[c], ids), rank)
        for k, got in ((10, b.decile), (5, b.quintile), (3, b.tercile)):
            assert got[:, j].tolist() == [math.floor(k * x / n) for x in rank]
            sizes = np.bincount(got[:, j], minlength=k)
            assert sizes.max() - sizes.min() <= 1 and sizes.sum() == n
            assert np.all(np.diff(got[ordered, j]) >= 0)


def test_tied_values_are_ranked_by_gene_id_in_text_order():
    ids = ["b", "a10", "a9", "c", "A"]
    rank = mt.ordinal_rank([1.0, 1.0, 1.0, 0.5, 1.0], ids)
    assert rank.tolist() == [4, 2, 3, 0, 1]            # c first by value, then 'A' < 'a10' < 'a9' < 'b'
    assert mt.quantile_bin(np.arange(7), 7, 3).tolist() == [0, 0, 0, 1, 1, 2, 2]
    with pytest.raises(ValueError):
        mt.ordinal_rank([1.0, np.nan], ["a", "b"])


def test_half_rise_bins_are_cut_among_the_genes_with_a_net_change():
    table = random_table(5)
    ids = table["ensembl_id"].tolist()
    b = mt.reference_bins(table)
    moving = [i for i in range(len(ids)) if table["net_change"].iloc[i]]
    assert 0 < len(moving) < len(ids) and table["q"].isna().any()
    ordered = sorted(moving, key=lambda i: (table["q"].iloc[i], ids[i]))
    for k in (10, 5, 3):
        want = np.full(len(ids), -1)
        for pos, i in enumerate(ordered):
            want[i] = (k * pos) // len(moving)
        assert np.array_equal(b.half_rise[k], want)
    assert np.array_equal(b.half_rise[10] == mt.NO_NET_CHANGE, ~table["net_change"].to_numpy())


def test_bins_do_not_depend_on_the_row_order_and_the_matching_table_is_sorted():
    table = random_table(7)
    perm = np.random.default_rng(0).permutation(len(table))
    a, b = mt.reference_bins(table), mt.reference_bins(table.iloc[perm].reset_index(drop=True))
    assert np.array_equal(a.rank[perm], b.rank) and np.array_equal(a.half_rise[5][perm], b.half_rise[5])
    frame = a.frame()
    assert frame["ensembl_id"].tolist() == sorted(table["ensembl_id"])
    pd.testing.assert_frame_equal(frame, b.frame())
    assert frame.columns[:3].tolist() == ["ensembl_id", "is_tf", "rank_detect_frac"]
    assert set(frame["cls"]) == {"monotone", "landmark"} and frame["bin3_q"].min() == -1


def test_class_codes_labels_or_booleans_and_input_errors():
    table = random_table(2)
    mono = (table["cls"] == "monotone").to_numpy()
    as_bool = table.assign(cls=mono)
    as_code = table.assign(cls=np.where(mono, 1, 0).astype(np.int8))
    want = np.where(mono, mt.MONOTONE, mt.LANDMARK)
    for t in (table, as_bool, as_code):
        b = mt.reference_bins(t)
        assert b.cls.dtype == np.int8 and np.array_equal(b.cls, want) and np.array_equal(b.monotone, mono)
    assert mt.class_codes(["undefined", "landmark", "monotone"]).tolist() == [-1, 0, 1]
    assert mt.class_codes(np.array([-1, 0, 1])).tolist() == [-1, 0, 1]
    as_dict = {c: table[c].to_numpy() for c in table.columns}
    assert np.array_equal(mt.reference_bins(as_dict).rank, mt.reference_bins(table).rank)
    pairs, excluded = random_pairs(table, 2)
    by_label, by_code = run(table, pairs, excluded), run(as_code, pairs, excluded)
    assert np.array_equal(by_label.targets.members, by_code.targets.members)
    assert np.array_equal(by_label.tfs.members, by_code.tfs.members)
    bad = [table.assign(cls="other"), table.assign(cls=1.0), table.assign(cls=2),
           table.assign(ensembl_id=["dup"] * len(table)), table.assign(r2_t=np.nan),
           table.assign(q=np.nan)]
    for t in bad:
        with pytest.raises(ValueError):
            mt.reference_bins(t)


def test_an_undefined_class_is_a_category_of_its_own():
    table = ladder_table()
    table["cls"] = np.where(table["ensembl_id"].isin(["g000", "g001", "g040"]), -1, 1)
    table.loc[table["ensembl_id"] == "g059", "is_tf"] = True
    res = run(table, [("g059", "g000"), ("g059", "g002")], {"g059": []})
    sets = id_sets(table, res.targets)
    assert sets["g000"] == ["g001", "g040"] and res.targets.level.tolist() == [3, 0]
    assert sets["g002"] == names(3, 6)                  # g000 and g001 of its decile cell are of the other class
    assert res.bins.frame()["cls"].value_counts().to_dict() == {"monotone": 57, "undefined": 3}


def test_an_empty_pair_set_gives_empty_sides():
    res = mt.match(ladder_table(), [], [], {}, np.random.default_rng(0), np.random.default_rng(1))
    assert res.targets.members.shape == (0, 3) and res.tfs.members.shape == (0, 3)
    assert res.pair_kept.shape == (0,) and res.counts["n_pairs_kept"] == 0 and res.counts["n_control_genes"] == 0
    assert res.levels["targets"].tolist() == [0, 0, 0, 0]
    assert all(math.isnan(row["smd"]) for row in res.balance)


def test_level_codes_separate_exactly_the_cells_of_each_level():
    table = random_table(11)
    b = mt.reference_bins(table)
    mono, net = b.monotone, b.net_change
    for role, halfrise in (("control", False), ("control", True), ("decoy", False)):
        codes = mt.level_codes(b, role, halfrise)
        assert codes.shape == (4, len(table))
        for lev, k in enumerate((10, 5, 3)):
            parts = [b.bins[k][:, 0], b.bins[k][:, 1], b.bins[k][:, 2], mono]
            if role == "decoy":
                parts.append(b.half_rise[k])
            elif halfrise:
                parts.append(b.half_rise[5])
            cells = list(zip(*[p.tolist() for p in parts]))
            same = np.array([[x == y for y in cells] for x in cells])
            assert np.array_equal(codes[lev][:, None] == codes[lev][None, :], same)
        last = list(zip(mono.tolist(), net.tolist())) if role == "decoy" else (
            list(zip(mono.tolist(), b.half_rise[5].tolist())) if halfrise else mono.tolist())
        same = np.array([[x == y for y in last] for x in last])
        assert np.array_equal(codes[3][:, None] == codes[3][None, :], same)
    with pytest.raises(ValueError):
        mt.level_codes(b, "target")


# ----------------------------------------------------------------------------
# Pools
# ----------------------------------------------------------------------------


def test_pools_equal_set_arithmetic():
    g = np.random.default_rng(4)
    n, n_t, n_a = 40, 9, 6
    is_tf = g.random(n) < 0.25
    targets = np.sort(g.choice(n, size=n_t, replace=False))
    tfs = np.sort(g.choice(n, size=n_a, replace=False))
    pairs = sorted({(int(g.integers(n_a)), int(g.integers(n_t))) for _ in range(20)})
    pair_a = np.array([p[0] for p in pairs])
    pair_t = np.array([p[1] for p in pairs])
    excl = g.random((n_a, n)) < 0.2
    controls = np.full((n_t, 3), -1)
    for i in range(n_t):
        k = int(g.integers(0, 4))
        controls[i, :k] = g.choice(n, size=k, replace=False)

    everyone = set(range(n))
    non_tf = {j for j in everyone if not is_tf[j]}
    pool_t = mt.target_pools(is_tf, targets, pair_a, pair_t, excl)
    assert pool_t.shape == (n_t, n)
    for i in range(n_t):
        out = set()
        for a, t in pairs:
            if t == i:
                out |= set(np.flatnonzero(excl[a]).tolist())
        assert set(np.flatnonzero(pool_t[i]).tolist()) == non_tf - {int(targets[i])} - out
    pool_a = mt.tf_pools(is_tf, tfs, targets, pair_a, pair_t, excl, controls)
    assert pool_a.shape == (n_a, n)
    for a in range(n_a):
        out = set(np.flatnonzero(excl[a]).tolist()) | {int(tfs[a])}
        for b, t in pairs:
            if b == a:
                out |= {int(targets[t])} | {int(c) for c in controls[t] if c >= 0}
        assert set(np.flatnonzero(pool_a[a]).tolist()) == non_tf - out
    # a sparse exclusion matrix gives the same pools
    from scipy import sparse
    assert np.array_equal(mt.target_pools(is_tf, targets, pair_a, pair_t, sparse.csr_matrix(excl)), pool_t)


def test_exclusion_matrix_ignores_unknown_ids_and_needs_every_tf():
    ids = ["g2", "g0", "g1", "g3"]
    m = mt.exclusion_matrix(ids, ["g3", "g0"], {"g3": ["g1", "zz", "g2", "g1"], "g0": []}).toarray() > 0
    assert m.tolist() == [[True, False, True, False], [False, False, False, False]]
    with pytest.raises(ValueError):
        mt.exclusion_matrix(ids, ["g3", "g0"], {"g3": []})


# ----------------------------------------------------------------------------
# The ladder on constructed tables
# ----------------------------------------------------------------------------


def one_target(table, target="g000", tf="g059", excluded=(), **kw):
    table = table.copy()
    table.loc[table["ensembl_id"] == tf, "is_tf"] = True
    return table, run(table, [(tf, target)], {tf: set(excluded)}, **kw)


def names(lo, hi):
    return [f"g{k:03d}" for k in range(lo, hi)]


def test_level_0_holds_the_decile_cell():
    table, res = one_target(ladder_table())
    t = res.targets
    assert t.level.tolist() == [0] and t.n.tolist() == [3] and t.n_pool.tolist() == [58]
    assert t.n_level.tolist() == [[5, 11, 19, 58]] and not t.few_level0[0]        # 5 is not fewer than 5
    assert set(id_sets(table, t)["g000"]) < set(names(1, 6))
    assert res.pair_kept.tolist() == [True] and res.counts["n_pairs_kept"] == 1


def test_level_1_when_the_decile_cell_is_too_small():
    table = ladder_table()
    table.loc[table["ensembl_id"].isin(names(1, 5)), "is_tf"] = True               # the cell keeps one pool gene
    table, res = one_target(table)
    t = res.targets
    assert t.level.tolist() == [1] and t.n_level[0, :3].tolist() == [1, 7, 15] and t.few_level0[0]
    assert set(id_sets(table, t)["g000"]) < set(names(5, 12))


def test_level_2_when_the_quintile_cell_is_too_small():
    table, res = one_target(ladder_table(), excluded=names(1, 11))
    t = res.targets
    assert t.level.tolist() == [2] and t.n_level[0].tolist() == [0, 1, 9, 48]
    assert set(id_sets(table, t)["g000"]) < set(names(11, 20))


def test_level_3_takes_the_nearest_genes_of_the_class_without_a_draw():
    table = ladder_table()
    table.loc[table["ensembl_id"] == "g040", "cls"] = "landmark"            # nearest in rank, other class
    out = [g for g in names(20, 40) if g != "g030"]
    rng_c = np.random.default_rng(5)
    t2 = table.copy()
    t2.loc[t2["ensembl_id"] == "g059", "is_tf"] = True
    res = mt.match(t2, ["g059"], ["g030"], {"g059": out}, rng_c, np.random.default_rng(6), m=3)
    t = res.targets
    assert t.level.tolist() == [3] and t.n_level[0].tolist() == [0, 0, 0, 38]
    # distances 3 |i - 30|: g019 (33), g041 (33), g018 (36), g042 (36)
    assert id_sets(t2, t)["g030"] == ["g018", "g019", "g041"]                      # the tie at 36 goes to g018
    assert rng_c.random() == np.random.default_rng(5).random()                     # level 3 took no draw


def test_level_3_ties_follow_the_gene_id_not_the_row_or_the_rank():
    table = ladder_table()
    table.loc[table["ensembl_id"] == "g041", "ensembl_id"] = "a041"                # the later gene, the smaller id
    out = [g for g in names(20, 41) if g != "g030"]                                # nearest: ranks 19 and 41, tied
    table, res = one_target(table, target="g030", excluded=out, m=1)
    assert res.targets.level.tolist() == [3] and id_sets(table, res.targets)["g030"] == ["a041"]
    table, res = one_target(ladder_table(), target="g030", excluded=out, m=1)
    assert id_sets(table, res.targets)["g030"] == ["g019"]
    # the same on a table whose rows are in another order
    shuffled = ladder_table().iloc[np.random.default_rng(2).permutation(60)].reset_index(drop=True)
    table, res = one_target(shuffled, target="g030", excluded=out, m=1)
    assert id_sets(table, res.targets)["g030"] == ["g019"]


def test_shortfall_takes_every_pool_gene_and_an_empty_pool_removes_the_pairs():
    table = ladder_table()
    table.loc[table["ensembl_id"].isin(["g000", "g031", "g055"]), "cls"] = "landmark"
    table.loc[table["ensembl_id"].isin(["g058", "g059"]), "is_tf"] = True
    table.loc[table["ensembl_id"] == "g010", "cls"] = "landmark"
    pairs = [("g059", "g000"), ("g058", "g000"), ("g059", "g020"), ("g058", "g010")]
    res = run(table, pairs, {"g059": ["g031"], "g058": ["g055"]})
    sets = id_sets(table, res.targets)
    # g000: landmark, the two other landmark pool genes g031 and g055 are excluded by its two TFs; g010 remains
    assert sets["g000"] == ["g010"] and sets["g020"] and len(sets["g020"]) == 3
    # g010: landmark; its TF g058 excludes g055; g000 and g031 remain
    assert sets["g010"] == ["g000", "g031"]
    t = res.targets
    assert t.n.tolist() == [1, 2, 3] and t.level.tolist()[:2] == [3, 3]
    assert t.shortfall.tolist() == [True, True, False] and not t.none.any()
    assert res.counts["n_targets_shortfall"] == 2 and res.counts["n_targets_none"] == 0
    assert res.pair_kept.all()

    res = run(table, pairs, {"g059": ["g031", "g010", "g055"], "g058": ["g055", "g031", "g010"]})
    t = res.targets
    assert id_sets(table, t)["g000"] == [] and t.n[0] == 0 and t.level[0] == 3 and t.none[0]
    assert np.all(t.members[0] == -1)
    assert res.pair_kept.tolist() == [False, False, True, True]
    c = res.counts
    assert (c["n_pairs"], c["n_pairs_kept"], c["n_pairs_no_control"], c["n_pairs_no_decoy"]) == (4, 2, 2, 0)
    assert c["n_targets_none"] == 1 and c["n_targets"] == 3 and c["n_tfs"] == 2
    lv = res.levels_frame()
    assert lv.loc[(lv["side"] == "targets") & (lv["level"] == 3), "n_none"].item() == 1
    assert lv["n_units"].sum() == 5 and res.levels["targets"].sum() == 3


def test_a_tf_without_decoys_removes_its_pairs():
    table = ladder_table()
    table.loc[table["ensembl_id"] == "g059", ["is_tf", "cls"]] = [True, "landmark"]   # no landmark pool gene
    table.loc[table["ensembl_id"] == "g058", "is_tf"] = True
    res = run(table, [("g059", "g000"), ("g058", "g000"), ("g058", "g030")], {"g059": [], "g058": []})
    assert res.tfs.n.tolist() == [3, 0] and res.pair_kept.tolist() == [False, True, True]
    assert res.counts["n_pairs_no_decoy"] == 1 and res.counts["n_tfs_none"] == 1
    assert res.counts["n_pairs_no_control_no_decoy"] == 0


def test_more_controls_than_genes():
    table = ladder_table(8)
    table.loc[table["ensembl_id"] == "g007", "is_tf"] = True
    res = run(table, [("g007", "g003")], {"g007": ["g001"]}, m=20, r=20)
    assert res.targets.members.shape == (1, 20) and res.targets.n.tolist() == [5]
    assert id_sets(table, res.targets)["g003"] == ["g000", "g002", "g004", "g005", "g006"]
    assert res.tfs.n.tolist() == [0]                    # every other pool gene is in the matched set of its target


def test_decoys_match_the_half_rise_bin_and_at_level_3_the_category():
    table = ladder_table()
    table.loc[table["ensembl_id"] == "g000", "is_tf"] = True
    table.loc[table["ensembl_id"].isin(["g001", "g002"]), "net_change"] = False
    res = run(table, [("g000", "g050")], {"g000": []})
    a = res.tfs
    # decile cell of g000: g001..g005; g001 and g002 have no net change, so exactly three candidates stay
    assert a.level.tolist() == [0] and a.n_level[0, 0] == 3 and id_sets(table, a)["g000"] == names(3, 6)
    # controls ignore the half-rise bin: target g050 keeps its whole decile cell
    assert res.targets.n_level[0, 0] == 5

    # level 3: the TF has no net change; its nearest genes with a net change are passed over
    table = ladder_table()
    table.loc[table["ensembl_id"] == "g030", "is_tf"] = True
    table["net_change"] = ~table["ensembl_id"].isin(["g030", "g010", "g045", "g046", "g050"])
    res = run(table, [("g030", "g059")], {"g030": []})
    # rank distances 3 |i - 30|: g045 (45), g046 (48), then g010 and g050 tied at 60: the smaller id
    assert res.tfs.level.tolist() == [3] and id_sets(table, res.tfs)["g030"] == ["g010", "g045", "g046"]
    assert res.tfs.n_level[0].tolist() == [0, 0, 0, 4]


def test_decoys_avoid_the_tf_targets_and_their_matched_sets():
    table = ladder_table()
    table.loc[table["ensembl_id"] == "g000", "is_tf"] = True
    for seed in range(25):
        res = run(table, [("g000", "g001")], {"g000": ["g001"]}, seed_c=seed, seed_d=seed + 50)
        controls = id_sets(table, res.targets)["g001"]
        decoys = id_sets(table, res.tfs)["g000"]
        assert set(controls) < set(names(2, 6)) and res.targets.level[0] == 0
        # the cell of the TF keeps one pool gene (g002..g005 minus the three controls), so the TF is at level 1
        assert res.tfs.n_level[0, 0] == 1 and res.tfs.level[0] == 1 and res.tfs.n_pool[0] == 59 - 1 - 3
        assert not set(decoys) & ({"g000", "g001"} | set(controls))
        assert set(decoys) < set(names(2, 12))


# ----------------------------------------------------------------------------
# Against the slow reference
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("kw", [dict(), dict(halfrise_controls=True), dict(m=20, r=2)])
def test_match_equals_the_slow_reference(kw):
    seen_t, seen_a, short = set(), set(), 0
    for seed in range(8):
        table = random_table(seed)
        pairs, excluded = random_pairs(table, seed)
        res = run(table, pairs, excluded, seed_c=seed, seed_d=seed + 99, **kw)
        m, r = kw.get("m", 3), kw.get("r", 3)
        controls, decoys = slow_match(table, pairs, excluded, np.random.default_rng(seed),
                                      np.random.default_rng(seed + 99), m=m, r=r,
                                      halfrise=kw.get("halfrise_controls", False))
        assert_side(table, res.targets, controls, m)
        assert_side(table, res.tfs, decoys, r)
        ids = table["ensembl_id"].to_numpy().astype(str)
        kept = [len(controls[t][0]) > 0 and len(decoys[a][0]) > 0 for a, t in pairs]
        assert res.pair_kept.tolist() == kept
        assert [ids[g] for g in res.targets.gene[res.pair_target_index]] == [t for _, t in pairs]
        assert [ids[g] for g in res.tfs.gene[res.pair_tf_index]] == [a for a, _ in pairs]
        seen_t |= set(res.targets.level.tolist())
        seen_a |= set(res.tfs.level.tolist())
        short += int(res.targets.shortfall.sum() + res.tfs.shortfall.sum())
    if not kw:
        assert seen_t == {0, 1, 2, 3} and seen_a == {0, 1, 2, 3}      # the tables exercise every level
    if kw.get("m") == 20:
        assert short > 0


def test_structure_of_the_sets():
    for seed in range(4):
        table = random_table(seed)
        pairs, excluded = random_pairs(table, seed)
        res = run(table, pairs, excluded, seed_c=seed)
        ids = table["ensembl_id"].to_numpy().astype(str)
        is_tf = dict(zip(ids, table["is_tf"]))
        controls, decoys = id_sets(table, res.targets), id_sets(table, res.tfs)
        assert len(controls) == len({t for _, t in pairs})             # one matched set per target gene
        for g, members in controls.items():
            out = set().union(*[excluded[a] for a, t in pairs if t == g])
            assert len(set(members)) == len(members) and members == sorted(members)
            assert g not in members and not any(is_tf[k] for k in members) and not set(members) & out
        for a, members in decoys.items():
            out = set(excluded[a])
            for b, t in pairs:
                if b == a:
                    out |= {t} | set(controls[t])
            assert len(set(members)) == len(members) and a not in members
            assert not any(is_tf[k] for k in members) and not set(members) & out
        # the controls of a gene are the same in all of its pairs
        by_pair = res.pair_controls()
        for (a, t), row in zip(pairs, by_pair):
            assert [ids[k] for k in row if k >= 0] == controls[t]
        for (a, t), row in zip(pairs, res.pair_decoys()):
            assert [ids[k] for k in row if k >= 0] == decoys[a]
        assert np.array_equal(res.targets.sets()[:, 0], res.targets.gene)
        assert np.array_equal(res.targets.sets()[:, 1:], res.targets.members)


def test_half_rise_sensitivity_matches_the_quintile_category_at_every_level():
    seen = set()
    for seed in range(6):
        table = random_table(seed)
        pairs, excluded = random_pairs(table, seed)
        res = run(table, pairs, excluded, halfrise_controls=True)
        plain = run(table, pairs, excluded)
        cat = res.bins.half_rise[5]
        for g, row, lev in zip(res.targets.gene, res.targets.members, res.targets.level):
            assert all(cat[k] == cat[g] for k in row if k >= 0)
            seen.add(int(lev))
        assert np.all(res.targets.n_level <= plain.targets.n_level)
    assert 3 in seen and len(seen) >= 3


# ----------------------------------------------------------------------------
# The draws
# ----------------------------------------------------------------------------


def test_the_draw_is_uniform_over_the_subsets_of_a_small_cell():
    table = ladder_table()
    table.loc[table["ensembl_id"] == "g059", "is_tf"] = True
    cell = names(1, 6)
    subsets = {s: 0 for s in itertools.combinations(cell, 3)}
    n_runs = 3000
    for seed in range(n_runs):
        res = run(table, [("g059", "g000")], {"g059": []}, seed_c=seed, seed_d=0)
        subsets[tuple(id_sets(table, res.targets)["g000"])] += 1
    counts = np.array(list(subsets.values()))
    assert len(subsets) == 10 and counts.sum() == n_runs and counts.min() > 0
    chi2 = float(((counts - n_runs / 10) ** 2 / (n_runs / 10)).sum())
    assert chi2 < 27.88                                  # the 0.999 quantile of chi-square with 9 df
    inclusion = {g: sum(c for s, c in subsets.items() if g in s) / n_runs for g in cell}
    assert max(abs(p - 0.6) for p in inclusion.values()) < 0.03


def test_a_result_is_a_function_of_the_two_generators():
    table = random_table(1)
    pairs, excluded = random_pairs(table, 1)
    a, b = run(table, pairs, excluded, 3, 4), run(table, pairs, excluded, 3, 4)
    assert np.array_equal(a.targets.members, b.targets.members) and np.array_equal(a.tfs.members, b.tfs.members)
    assert a.counts == b.counts and a.balance == b.balance
    c = run(table, pairs, excluded, 5, 4)
    assert not np.array_equal(a.targets.members, c.targets.members)
    d = run(table, pairs, excluded, 3, 6)
    assert np.array_equal(a.targets.members, d.targets.members)        # the decoy generator leaves the controls
    assert not np.array_equal(a.tfs.members, d.tfs.members)

    # the rows of the table and the order of the pairs do not matter: only ids do
    perm = np.random.default_rng(8).permutation(len(table))
    shuffled = table.iloc[perm].reset_index(drop=True)
    e = run(shuffled, pairs[::-1], excluded, 3, 4)
    assert id_sets(table, a.targets) == id_sets(shuffled, e.targets)
    assert id_sets(table, a.tfs) == id_sets(shuffled, e.tfs)
    assert e.pair_kept.tolist() == a.pair_kept.tolist()[::-1]


def test_one_choice_call_per_unit_matched_below_level_3():
    table, _ = one_target(ladder_table())
    rng_c, rng_d = np.random.default_rng(21), np.random.default_rng(22)
    res = mt.match(table, ["g059"], ["g000"], {"g059": []}, rng_c, rng_d)
    twin = np.random.default_rng(21)
    pick = twin.choice(5, size=3, replace=False)
    assert id_sets(table, res.targets)["g000"] == sorted(names(1, 6)[i] for i in pick)
    assert rng_c.random() == twin.random()
    assert res.tfs.level.tolist() == [0] and rng_d.random() != np.random.default_rng(22).random()


def test_input_errors_of_match():
    table = random_table(0)
    pairs, excluded = random_pairs(table, 0)
    a, t = pairs[0]
    with pytest.raises(ValueError, match="outside the reference set"):
        run(table, pairs + [(a, "ENSG_unknown")], excluded)
    with pytest.raises(ValueError, match="more than once"):
        run(table, pairs + [pairs[0]], excluded)
    with pytest.raises(ValueError, match="no entry"):
        run(table, pairs, {k: v for k, v in excluded.items() if k != a})
    with pytest.raises(ValueError):
        run(table, pairs, excluded, m=0)
    with pytest.raises(ValueError):
        mt.match(table, [a], [t, t], excluded, np.random.default_rng(0), np.random.default_rng(0))


# ----------------------------------------------------------------------------
# Counts and diagnostics
# ----------------------------------------------------------------------------


def hand_side(gene, members, n) -> mt.MatchedSide:
    members = np.asarray(members)
    z = np.zeros(len(gene), dtype=int)
    return mt.MatchedSide(gene=np.asarray(gene), members=members, n=np.asarray(n), level=z,
                          pool=np.zeros((len(gene), 1), dtype=bool),
                          n_level=np.zeros((len(gene), 4), dtype=int), few_level0=z.astype(bool),
                          size=members.shape[1])


def test_standardised_difference_closed_form():
    side = hand_side([0, 1, 5], [[2, 3, -1], [4, -1, -1], [-1, -1, -1]], [2, 1, 0])
    x = np.array([1.0, 3.0, 0.0, 2.0, 5.0, 100.0])
    d = mt.standardised_difference(x, side)
    # units 1 and 3 (the unit without a matched gene is left out): mean 2, variance 1
    # matched: 0 and 2 with weight 1/2, 5 with weight 1: mean 3, variance (4.5 + 0.5 + 4) / 2 = 4.5
    assert (d["n_units"], d["n_matched"]) == (2, 3)
    assert d["mean_units"] == pytest.approx(2.0) and d["mean_matched"] == pytest.approx(3.0)
    assert d["sd_pooled"] == pytest.approx(math.sqrt(2.75)) and d["smd"] == pytest.approx(-1 / math.sqrt(2.75))

    # an indicator: p1 = 1/2, p2 = (1/2 + 1) / 2 = 3/4
    ind = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    d = mt.standardised_difference(ind, side)
    assert d["smd"] == pytest.approx((0.5 - 0.75) / math.sqrt((0.25 + 0.1875) / 2))

    # restricted to valid genes: units {0}, matched {2 (weight 1/2), 4 (weight 1)}
    valid = np.array([True, False, True, False, True, True])
    d = mt.standardised_difference(x, side, valid)
    mean = (0.5 * 0.0 + 1.0 * 5.0) / 1.5
    var = (0.5 * mean ** 2 + (5.0 - mean) ** 2) / 1.5
    assert (d["n_units"], d["n_matched"]) == (1, 2) and d["mean_units"] == 1.0
    assert d["smd"] == pytest.approx((1.0 - mean) / math.sqrt(var / 2))

    # equal constants give 0, an empty group gives NaN
    assert mt.standardised_difference(np.ones(6), side)["smd"] == 0.0
    assert math.isnan(mt.standardised_difference(x, hand_side([0], [[-1]], [0]))["smd"])
    assert math.isnan(mt.standardised_difference(x, side, np.zeros(6, dtype=bool))["smd"])


def test_balance_and_counts_equal_brute_force_loops():
    table = random_table(6)
    pairs, excluded = random_pairs(table, 6)
    res = run(table, pairs, excluded)
    frame = res.balance_frame()
    assert frame["side"].tolist() == ["targets"] * 6 + ["tfs"] * 6
    assert frame["variable"].tolist()[:6] == ["detect_frac", "mean_log", "r2_t", "monotone", "net_change",
                                              "q"]
    values = {"detect_frac": table["detect_frac"].to_numpy(), "mean_log": table["mean_log"].to_numpy(),
              "r2_t": table["r2_t"].to_numpy(), "monotone": (table["cls"] == "monotone").to_numpy(float),
              "net_change": table["net_change"].to_numpy(float), "q": table["q"].to_numpy()}
    net = table["net_change"].to_numpy()
    for side_name, side in (("targets", res.targets), ("tfs", res.tfs)):
        for name, x in values.items():
            xs, ws, us = [], [], []
            for g, row, n in zip(side.gene, side.members, side.n):
                if n == 0:
                    continue
                if name != "q" or net[g]:
                    us.append(x[g])
                for k in row[:n]:
                    if name != "q" or net[k]:
                        xs.append(x[k])
                        ws.append(1.0 / n)
            xs, ws, us = np.array(xs), np.array(ws), np.array(us)
            mean_m = np.average(xs, weights=ws)
            var_m = np.average((xs - mean_m) ** 2, weights=ws)
            want = (us.mean() - mean_m) / math.sqrt((us.var() + var_m) / 2)
            got = frame[(frame["side"] == side_name) & (frame["variable"] == name)].iloc[0]
            assert got["smd"] == pytest.approx(want, abs=1e-12) and got["n_units"] == len(us)
            assert got["n_matched"] == len(xs)
    # the class is matched at every level, and for decoys also net change or not
    assert frame.loc[frame["variable"] == "monotone", "smd"].tolist() == [0.0, 0.0]
    assert frame.loc[(frame["side"] == "tfs") & (frame["variable"] == "net_change"), "smd"].item() == 0.0

    c = res.counts
    used_c = [k for row in res.targets.members for k in row if k >= 0]
    used_d = [k for row in res.tfs.members for k in row if k >= 0]
    for name, used in (("control", used_c), ("decoy", used_d)):
        times = pd.Series(used).value_counts()
        assert c[f"n_{name}_genes"] == len(times) and c[f"n_{name}_genes_reused"] == int((times > 1).sum())
        assert c[f"max_{name}_reuse"] == int(times.max())
    assert c["n_genes"] == len(table) and c["n_pairs"] == len(pairs)
    assert c["n_targets_few_level0"] == int((res.targets.n_level[:, 0] < 5).sum())
    assert c["n_tfs_few_level0"] == int(res.tfs.few_level0.sum())
    assert c["n_pairs_kept"] == c["n_pairs"] - c["n_pairs_no_control"] - c["n_pairs_no_decoy"] \
        + c["n_pairs_no_control_no_decoy"]
    lv = res.levels_frame()
    assert lv.loc[lv["side"] == "targets", "n_units"].tolist() == res.levels["targets"].tolist()
    assert (lv["n_complete"] + lv["n_shortfall"] + lv["n_none"]).tolist() == lv["n_units"].tolist()
    out = res.targets.frame(table["ensembl_id"])
    assert out["gene"].tolist() == sorted({t for _, t in pairs})
    assert out["matched"].tolist() == [";".join(v) for v in id_sets(table, res.targets).values()]
