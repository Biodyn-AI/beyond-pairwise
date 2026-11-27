"""Tests of the structure object of the C4 simulation (``sagmb.sim.assoc.inputs``): the synthetic inputs, the
design effect, the choice of the structures from a design object, and the table.  No real file is read here; the
builder on files is tested in ``test_assoc_design.py``.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from sagmb import common
from sagmb.assoc import design as e4
from sagmb.assoc import splits as sp
from sagmb.sim.assoc import inputs as si


@pytest.fixture(scope="module")
def inp():
    return si.synthetic(0)


# ----------------------------------------------------------------------------
# Synthetic inputs
# ----------------------------------------------------------------------------


def test_synthetic_shapes_and_invariants(inp):
    assert inp.J_main == 5 and inp.source == "synthetic.0" and inp.D == 20 and inp.n_splits == 50
    s = inp.main
    assert s is inp.structure() and s is inp.structures[5]
    assert (s.n, s.n_T, s.n_G, s.D) == (600, 40, 150, 20)
    assert s.tf.shape == s.tg.shape == s.K.shape == s.Z.shape == (600,)
    assert s.tf.dtype == s.tg.dtype == s.K.dtype == np.int64
    assert set(s.tf.tolist()) == set(range(40)) and set(s.tg.tolist()) == set(range(150))
    assert len({(a, c) for a, c in zip(s.tf.tolist(), s.tg.tolist())}) == 600        # distinct edges
    assert s.tf_degree.sum() == 600 and s.tf_degree.min() >= 1 and s.tg_degree.min() >= 1
    assert s.tf_degree.max() >= 2 * s.tf_degree.mean()                               # unequal degrees
    # donors: unequal weights that sum to 1, some empty donor-state groups, every state with several donors
    assert s.w.shape == (20,) and abs(s.w.sum() - 1) < 1e-12 and s.w.max() > 4 * s.w.min()
    assert 1 < e4.kish(s.w) < 16
    assert s.n_jk.shape == (20, 10) and (s.n_jk == 0).any() and ((s.n_jk > 0).sum(axis=0) >= 6).all()
    assert np.array_equal(inp.cells, s.n_jk.sum(axis=1)) and np.allclose(s.w, inp.cells / inp.cells.sum())
    # the count matrix of the split rule: 10 analysis terms, then 2 and 3 lineage terms
    assert s.N_state.shape == (20, 15) and len(s.state_names) == 15
    assert np.array_equal(s.N_state[:, :10], s.n_jk) and len(set(s.state_names)) == 15
    assert all(name.startswith("analysis|") for name in s.state_names[:10])
    # arm H: K between 2 and 10, the dense eligibility array, donors eligible only where they have cells
    assert s.elig.shape == (600, 10, 20) and s.elig.dtype == bool
    assert s.K.min() >= 2 and s.K.max() <= 10 and len(set(s.K.tolist())) >= 5
    assert np.array_equal(s.K, s.elig.any(axis=2).sum(axis=1))
    donors_per_state = s.elig.sum(axis=2)
    assert (donors_per_state[donors_per_state > 0] >= 5).all()                       # eligible at J = 5
    assert not (s.elig & (s.n_jk.T == 0)[None]).any()
    # covariates and Z
    assert s.cov.shape == (600, 6) and np.isfinite(s.cov).all()
    assert abs(s.Z.mean()) < 1e-12 and s.Z.std() == pytest.approx(1.0)
    assert np.allclose(s.Z, e4.standardised_sum(s.cov[:, 0], s.cov[:, 2]))
    assert (s.cov[:, 4] >= s.tf_degree[s.tf]).all() and (s.cov[:, 5] >= s.tg_degree[s.tg]).all()
    assert s.lineage.shape == (600, 2) and s.lineage.any(axis=1).all() and s.lineage.all(axis=1).any()
    for a in (s.tf, s.elig, s.cov, s.w, s.N_state, inp.split_half, inp.split_W):
        assert not a.flags.writeable


def test_synthetic_other_structures_are_nested(inp):
    assert inp.arm_g == (8, 12, 16) and list(inp.structures) == [5, 8, 12, 16]
    sizes = [inp.e4_sizes[J] for J in (5, 8, 12, 16)]
    assert sizes == sorted(sizes, reverse=True) and sizes[0] == 600 and sizes[-1] >= 200
    for J, s in inp.structures.items():
        assert s.J == J and s.n == inp.e4_sizes[J]
        assert set(s.tf.tolist()) == set(range(s.n_T)) and set(s.tg.tolist()) == set(range(s.n_G))
        donors_per_state = s.elig.sum(axis=2)
        assert (donors_per_state[donors_per_state > 0] >= J).all() and s.K.min() >= 2
        assert np.array_equal(s.w, inp.w) and np.array_equal(s.N_state, inp.N_state)
        assert abs(s.Z.mean()) < 1e-12
    assert inp.structures[16].K.max() < inp.structures[5].K.max()        # fewer states reach 16 donors
    with pytest.raises(KeyError):
        si.synthetic(0, n_edges=250).structure(16)                      # below 200 edges: no structure


def test_synthetic_splits_follow_the_rule(inp):
    assert inp.split_order.shape == (50, 20) and inp.split_half.shape == (50, 20) and inp.split_W.shape == (50, 2)
    assert all(sorted(o) == list(range(20)) for o in inp.split_order.tolist())
    assert ((inp.split_half == 1).sum(axis=1) == 10).all() and set(np.unique(inp.split_half)) == {1, 2}
    for r in (0, 13, 49):
        assert inp.split_half[r].tolist() == sp.split_reference(inp.split_order[r], inp.N_state).tolist()
        assert inp.split_W[r, 0] == pytest.approx(inp.w[inp.split_half[r] == 1].sum())
    assert np.allclose(inp.split_W.sum(axis=1), 1.0)
    assert si.split_ties(inp).shape == (50,)
    bad = np.array(inp.split_half)
    bad[3] = 3 - bad[3]                                                 # the mirrored split is not the rule's
    with pytest.raises(ValueError):
        si.split_ties(dataclasses.replace(inp, split_half=bad))


def test_synthetic_is_reproducible_and_sized_by_its_arguments():
    a, b, c = si.synthetic(3, n_tf=12, n_target=40, n_edges=120), si.synthetic(3, 12, 40, 120), si.synthetic(4, 12,
                                                                                                             40, 120)
    for name in ("tf", "tg", "K", "elig", "cov", "Z", "w", "N_state"):
        assert np.array_equal(getattr(a.main, name), getattr(b.main, name))
    assert np.array_equal(a.split_half, b.split_half) and np.array_equal(a.split_W, b.split_W)
    assert not np.array_equal(a.main.cov, c.main.cov) and not np.array_equal(a.split_order, c.split_order)
    assert (a.main.n, a.main.n_T, a.main.n_G) == (120, 12, 40) and list(a.structures) == [5]
    assert set(a.e4_sizes) == {5, 8, 12, 16} and a.arm_g == ()
    low = si.synthetic(3, 12, 40, 120, min_size=20)
    assert len(low.structures) > 1 and low.g_min_size == 20
    g = common.rng("sim.assoc.inputs.synthetic.3")                      # the stream of the inputs
    assert g.lognormal(0.0, 1.2, 12).shape == (12,)
    small = si.synthetic(1, n_tf=5, n_target=9, n_edges=20, n_donors=8, n_states=4, n_splits=6)
    assert small.main.elig.shape == (20, 4, 8) and small.main.N_state.shape == (8, 9) and small.n_splits == 6
    assert ((small.split_half == 1).sum(axis=1) == 4).all() and small.main.K.max() <= 4
    for kwargs in ({"n_tf": 30, "n_target": 30, "n_edges": 50}, {"n_tf": 3, "n_target": 4, "n_edges": 13},
                   {"n_donors": 5}, {"n_states": 1}):
        with pytest.raises(ValueError):
            si.synthetic(0, **kwargs)


# ----------------------------------------------------------------------------
# The design effect
# ----------------------------------------------------------------------------


def test_design_effect_by_hand():
    # a TF with 3 edges and one with 1; one target shared by two edges: P_T = 3 x 2, P_G = 2 x 1
    tf, tg = np.array([0, 0, 0, 1]), np.array([0, 1, 2, 2])
    assert e4.pair_counts(tf) == 6 and e4.pair_counts(tg) == 2
    assert si.design_effect(4, 6, 2, 0.2, 0.1) == pytest.approx(1 + 1.5 * 0.04 + 0.5 * 0.01)
    assert si.design_effect(4, 6, 2, 0.0, 0.0) == 1.0
    assert si.design_effect(100, 0, 0, 0.4, 0.2) == 1.0                 # no shared node: no inflation


def test_design_effect_is_the_variance_inflation_of_the_cross_product(inp):
    # two independent properties with unit variance whose covariance between two edges is s_T when they share
    # the TF and s_G when they share the target: cov(X_e Y_e, X_f Y_f) = cov(X_e, X_f) cov(Y_e, Y_f), so the
    # variance of the mean cross-product is sum of the squared covariance matrix / n^2 = deff / n
    for s in (inp.main, inp.structures[16]):
        for s_T, s_G in ((0.2, 0.1), (0.4, 0.2)):
            C = (s_T * (s.tf[:, None] == s.tf[None, :]) + s_G * (s.tg[:, None] == s.tg[None, :])
                 + (1 - s_T - s_G) * np.eye(s.n))
            assert s.deff(s_T, s_G) == pytest.approx((C ** 2).sum() / s.n, rel=1e-12)
            assert s.n_eff(s_T, s_G) == pytest.approx(s.n ** 2 / (C ** 2).sum(), rel=1e-12)
    assert inp.main.deff(0.4, 0.2) == pytest.approx(1 + 4 * (inp.main.deff(0.2, 0.1) - 1))
    assert inp.main.P_T == int((inp.main.tf_degree * (inp.main.tf_degree - 1)).sum())


# ----------------------------------------------------------------------------
# A structure refuses arrays that do not fit
# ----------------------------------------------------------------------------


def _fields(s: si.Structure) -> dict:
    return {f.name: getattr(s, f.name) for f in dataclasses.fields(s) if f.init}


def test_structure_refuses_inconsistent_arrays(inp):
    s = inp.main
    ok = _fields(s)
    assert si.Structure(**ok).n == s.n
    tf = np.array(s.tf)
    tf[tf == 0] = 1                                 # TF index 0 has no edge any more (and edges may repeat)
    K = np.array(s.K)
    K[0] += 1
    elig = np.array(s.elig)
    j, k = np.argwhere(s.n_jk == 0)[0]
    elig[0, k, j] = True                            # a donor eligible in a state in which it has no cell
    w = np.array(s.w)
    w[0] += 0.01
    dup_tf, dup_tg = np.array(s.tf), np.array(s.tg)
    dup_tf[1], dup_tg[1] = dup_tf[0], dup_tg[0]     # the same edge twice
    cov = np.array(s.cov)
    cov[5, 2] = np.nan
    for change in ({"tf": tf}, {"K": K}, {"elig": elig}, {"w": w}, {"tf": dup_tf, "tg": dup_tg}, {"cov": cov},
                   {"Z": s.Z[:-1]}, {"n_T": s.n_T + 1}, {"elig": s.elig[:, :, :-1]}, {"n_jk": s.n_jk[:, :-1]}):
        with pytest.raises(ValueError):
            si.Structure(**{**ok, **change})
    with pytest.raises(ValueError):                 # the inputs need the donor design of their structures
        dataclasses.replace(inp, w=np.full(20, 0.05))
    with pytest.raises(ValueError):
        dataclasses.replace(inp, J_main=7)


# ----------------------------------------------------------------------------
# From a design object: the main structure and the arm-G structures
# ----------------------------------------------------------------------------


def _edge_set(s: si.Structure, J: int, n: int) -> e4.EdgeSet:
    """The first ``n`` edges of a structure as the E4 of J (ids made up, codes re-indexed)."""
    tf_id = np.array([f"T{i:03d}" for i in s.tf[:n]], dtype=object)
    tg_id = np.array([f"G{i:03d}" for i in s.tg[:n]], dtype=object)
    tf_ids, tf = (), np.zeros(0, dtype=np.int64)
    tg_ids, tg = (), np.zeros(0, dtype=np.int64)
    if n:
        names, tf = np.unique(tf_id.astype(str), return_inverse=True)
        tf_ids = tuple(names.tolist())
        names, tg = np.unique(tg_id.astype(str), return_inverse=True)
        tg_ids = tuple(names.tolist())
    return e4.EdgeSet(J=J, edge=np.arange(n), tf_id=tf_id, target_id=tg_id, tf=tf, tg=tg, tf_ids=tf_ids,
                      target_ids=tg_ids, lineage=s.lineage[:n], K=s.K[:n], elig=s.elig[:n], cov=s.cov[:n],
                      Z=e4.standardised_sum(s.cov[:n, 0], s.cov[:n, 2]) if n else np.zeros(0))


def _design(inp: si.Inputs, j_star: int, sizes: dict[int, int]) -> e4.Design:
    s = inp.main
    return e4.Design(
        donors=inp.donors, states=inp.analysis_states, cells=inp.cells, w=inp.w, n_jk=inp.n_jk,
        lineages=("B_plasma", "mono_macro"), lineage_states=(("a", "b"), ("c", "d", "e")),
        lineage_counts=(inp.N_state[:, 10:12], inp.N_state[:, 12:]), split_states=inp.state_names,
        split_counts=inp.N_state, n_eref=1000, e1={J: (n + 50, 40, 150) for J, n in sizes.items()},
        screen={"B_plasma": {"n_tf_detected": 30, "n_tf_kept": 20}, "mono_macro": {"n_tf_detected": 31,
                                                                                  "n_tf_kept": 21}},
        e2_union=700, e2_both=300, e4={J: _edge_set(s, J, n) for J, n in sizes.items()}, j_star=j_star,
        splits=e4.Splits(order=inp.split_order, half=inp.split_half, W=inp.split_W, ties=np.zeros(50)))


def test_from_design_chooses_the_structures():
    big = si.synthetic(2, n_tf=40, n_target=150, n_edges=600)
    sizes = {5: 600, 8: 520, 12: 199, 16: 0}
    a = si.from_design(_design(big, 5, sizes))
    assert a.J_main == 5 and a.j_star == 5 and a.arm_g == (8,) and list(a.structures) == [5, 8]
    assert dict(a.e4_sizes) == sizes and a.source == "design" and a.g_min_size == 200
    assert a.main.n == 600 and a.structures[8].n == 520
    assert np.array_equal(a.main.tf, big.main.tf) and np.array_equal(a.main.elig, big.main.elig)
    assert a.structures[8].n_T == len(set(big.main.tf[:520].tolist()))
    # J* = 8 with at least 500 edges: the main structure is E4 at 8, and E4 at 5 is an arm-G structure
    b = si.from_design(_design(big, 8, sizes))
    assert b.J_main == 8 and b.j_star == 8 and b.arm_g == (5,) and b.main.n == 520
    # J* = 12 with fewer than 500 edges: the main structure is E4 at 5
    c = si.from_design(_design(big, 12, sizes))
    assert c.J_main == 5 and c.j_star == 12 and c.arm_g == (8,)
    # the table carries the sizes of the sets without a structure and the counts of the design object
    t = si.rows(a)
    value = {(q, J, sub, i): v for q, J, sub, i, v in t[list(si.COLUMNS[:5])].itertuples(index=False, name=None)}
    assert value[("n_edges", "12", "all", "")] == "199" and value[("n_edges", "16", "all", "")] == "0"
    assert value[("n_e4_pairs", "12", "", "")] == "199" and value[("n_e1_pairs", "8", "", "")] == "570"
    assert value[("screen_n_tf_kept", "", "mono_macro", "")] == "21" and value[("n_eref_pairs", "", "", "")] == "1000"
    assert value[("n_e2_pairs", "", "both_lineages", "")] == "300"
    assert ("deff", "12", "shares=0.2,0.1", "") not in value and ("deff", "8", "shares=0.2,0.1", "") in value


def test_load_builds_once(monkeypatch, inp):
    calls = []

    def fake(src=None):
        calls.append(src)
        return inp

    monkeypatch.setattr(si, "build", fake)
    si.load.cache_clear()
    try:
        assert si.load() is inp and si.load() is inp and calls == [None]
    finally:
        si.load.cache_clear()


# ----------------------------------------------------------------------------
# The table
# ----------------------------------------------------------------------------


def test_rows_hold_the_structure(inp):
    t = si.rows(inp)
    assert tuple(t.columns) == si.COLUMNS and all(isinstance(v, str) for v in t.to_numpy().ravel())
    assert not t.duplicated(list(si.COLUMNS[:4])).any() and (t["derivation"] != "").all()
    value = {(q, J, sub, i): v for q, J, sub, i, v in t[list(si.COLUMNS[:5])].itertuples(index=False, name=None)}
    assert value[("j_star", "", "", "")] == "5" and value[("J_main", "", "", "")] == "5"
    for J, s in inp.structures.items():
        assert value[("n_e4_pairs", str(J), "", "")] == str(s.n)
        got = [int(value[(q, str(J), "all", "")]) for q in ("n_edges", "n_tfs", "n_targets", "P_T", "P_G")]
        assert got == [s.n, s.n_T, s.n_G, s.P_T, s.P_G]
        assert float(value[("deff", str(J), "shares=0.2,0.1", "")]) == s.deff(0.2, 0.1)
        assert float(value[("n_eff", str(J), "shares=0.4,0.2", "")]) == s.n_eff(0.4, 0.2)
        assert float(value[("tf_out_degree", str(J), "all", "max")]) == s.tf_degree.max()
        assert float(value[("target_in_degree", str(J), "all", "mean")]) == pytest.approx(s.n / s.n_G)
        by_k = {int(i): int(v) for (q, j, _, i), v in value.items() if q == "n_edges_K" and j == str(J)}
        assert by_k == {int(k): int(n) for k, n in enumerate(np.bincount(s.K)) if n}
        assert int(value[("n_edge_states", str(J), "", "")]) == s.K.sum()
        assert int(value[("n_edge_state_donors", str(J), "", "")]) == s.elig.sum()
        # the lineage-set classes partition the edges
        one, both = (int(value[("n_edges", str(J), c, "")]) for c in ("one_lineage", "both_lineages"))
        only = [int(value[("n_edges", str(J), f"{lin}_only", "")]) for lin in e4.LINEAGES]
        assert one + both == s.n and sum(only) == one
    assert [float(value[("donor_weight", "", "", d)]) for d in inp.donors] == inp.w.tolist()
    assert [int(value[("donor_cells", "", "", d)]) for d in inp.donors] == inp.cells.tolist()
    assert float(value[("kish_donors", "", "", "")]) == e4.kish(inp.w)
    cells = np.zeros_like(inp.N_state)
    for (q, _, _, i), v in value.items():
        if q == "state_cells":
            donor, term = i.split("|", 1)
            cells[inp.donors.index(donor), inp.state_names.index(term)] = int(v)
    assert np.array_equal(cells, inp.N_state)
    for r in (0, 49):
        assert [int(c) for c in value[("split_half", "", "", f"r{r:02d}")]] == inp.split_half[r].tolist()
        assert value[("split_order", "", "", f"r{r:02d}")].split(";") == [inp.donors[j] for j in inp.split_order[r]]
        assert [float(value[("half_weight", "", "", f"r{r:02d}.h{h}")]) for h in (1, 2)] == inp.split_W[r].tolist()
    assert int(value[("n_splits_with_tie", "", "", "")]) == int((si.split_ties(inp) > 0).sum())


def test_write_and_check(tmp_path, inp):
    path = si.write(inp, tmp_path / "sub" / si.TABLE_NAME)
    assert path.name == "sim_assoc_structure.csv" and si.table_path().name == si.TABLE_NAME
    assert si.check(inp, path) == []
    first = path.read_bytes()
    assert b"\r" not in first and si.write(inp, path).read_bytes() == first      # the bytes follow from the inputs
    t = si.read_table(path)
    assert t.equals(si.rows(inp))

    def differences(change) -> list[str]:
        u = t.copy()
        u = change(u)
        u.to_csv(tmp_path / "changed.csv", index=False, lineterminator="\n")
        return si.check(inp, tmp_path / "changed.csv")

    def set_value(quantity, value):
        def change(u):
            u.loc[u.index[u["quantity"] == quantity][0], "value"] = value
            return u
        return change

    assert len(differences(set_value("P_T", "1"))) == 1 and "P_T" in differences(set_value("P_T", "1"))[0]
    assert len(differences(set_value("split_half", "1" * 20))) == 1
    w0 = float(t.loc[t["quantity"] == "donor_weight", "value"].iloc[0])
    assert differences(set_value("donor_weight", repr(w0 * (1 + 1e-12)))) == []      # another platform's last digits
    assert len(differences(set_value("donor_weight", repr(w0 * (1 + 1e-6))))) == 1
    assert differences(lambda u: u.assign(derivation="")) == []                      # a comment, not compared
    missing = differences(lambda u: u[u["quantity"] != "kish_donors"])
    assert len(missing) == 1 and missing[0].startswith("missing from the table")
    extra = differences(lambda u: pd.concat([u, u.iloc[[0]].assign(quantity="other")], ignore_index=True))
    assert len(extra) == 1 and extra[0].startswith("not a row of the inputs")
    assert len(differences(lambda u: pd.concat([u, u.iloc[[0]]], ignore_index=True))) == 1      # a repeated row
    assert differences(lambda u: u.drop(columns="subset"))[0].startswith("columns")
    assert si.check(si.synthetic(1), path) != []
    assert si.fmt(0.1) == "0.1" and si.fmt(np.int64(7)) == "7" and si.fmt("x") == "x" and si.fmt(2.0) == "2.0"
    with pytest.raises(ValueError):
        si.fmt(float("nan"))
