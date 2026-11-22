"""Tests of the design values of the C1 simulator (``sagmb.sim.cond.inputs``).

On the hand-made design of ``test_design_sets`` (written in the layout of the stored files):

* depth and library spreads against a brute-force loop over the cells; medians, percentiles and half-up rounding of
  the detection targets against values worked out by hand and against the known E1 edge-states;
* the Beta fit against scipy's quantile function; the largest-run shares against a hand-made run table;
* the S4b incidence against nested loops over edges, states, units and blocks, with hand-worked weights;
* the S5 profiles: the draw, the stream labels, the blocks and the cells of each profile.

``-m data``: the real stored inputs against every value that the keys print (S = 4,545.5; depths 10,543 and 3,074;
quantiles 0.431 / 0.715 and 0.320 / 0.416; 494 blocks with quartiles 0.521 / 0.612 / 0.773; |E1| at each J).

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_cond_inputs.py`` (``-m data`` for the real inputs)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sagmb import common
from sagmb.data import design_sets as ds
from sagmb.data import marginals as mg
from sagmb.sim import intervals
from sagmb.sim.cond import inputs as I
from test_design_sets import (D, REF, eid, gene_table, immune_frac, immune_spec, lung_frac, lung_spec, write_dataset,
                              write_tables)

E1_STATES = {("TFA", "G1"): "XYZ", ("TFA", "G2"): "XYZ", ("TFA", "G3"): "XY", ("TFA", "G4"): "YZ",
             ("TFA", "TFB"): "XYZ", ("TFB", "G5"): "XZ"}            # the eligible states of E1 at 5 donors


@pytest.fixture(scope="module")
def design(tmp_path_factory):
    root = tmp_path_factory.mktemp("inputs")
    written = {"immune": write_dataset(root, "immune", immune_spec(), gene_table(), immune_frac, seed=1),
               "lung": write_dataset(root, "lung", lung_spec(), gene_table(), lung_frac, seed=2)}
    tables = write_tables(root, written)
    ds.write({d: ds.build_sets(d, root / "marginals", REF) for d in ds.DATASETS}, root / "sets")
    src = I.sources(tables, root / "marginals", root / "pinned", root / "sets")
    return {"src": src, "written": written, "root": root}


def analysis_cells(w: dict) -> pd.DataFrame:
    """The in-cap cells of the eligible 3' blocks of the analysis states, with donor, state and log library."""
    b = w["blocks"]
    b = b[b["eligible"] & (b["stratum"] == "3p") & b["state"].isin(w["analysis_states"])].set_index("block_id")
    c = w["cells"].join(b[["state", "tissue_in_publication", "n_qc"]], on="block_id", how="inner")
    return c.assign(l=np.log(c["lib_decontx_nondom"]))


# ----------------------------------------------------------------------------- libraries
def test_depth_and_library_spread_against_the_cells(design):
    c = analysis_cells(design["written"]["immune"])
    want = {}
    for state, cs in c.groupby("state"):
        ss = sum(((g["l"] - g["l"].mean()) ** 2).sum() for _, g in cs.groupby("block_id"))
        donor_means = [g["l"].mean() for _, g in cs.groupby("donor_id")]
        want[state] = (np.sqrt(ss / (len(cs) - cs["block_id"].nunique())), np.std(donor_means, ddof=1),
                       np.median(cs["lib_decontx_nondom"]))
    g = I.generator_inputs(design["src"])
    assert list(g.states.index) == ["X", "Y", "Z"]                    # W has 6 donors: not an analysis state
    for state, (sd_w, sd_d, med) in want.items():
        assert g.states.loc[state, ["sd_within", "sd_donor", "lib_decontx_nondom_median"]].tolist() == \
            pytest.approx([sd_w, sd_d, med], rel=1e-9)
    assert g.S == pytest.approx(np.median([v[2] for v in want.values()]), rel=1e-9)
    assert g.sd_lib == pytest.approx(np.median([v[0] for v in want.values()]), rel=1e-9)
    assert g.sd_eta == pytest.approx(np.median([v[1] for v in want.values()]), rel=1e-9)
    s1 = I.s1_inputs(design["src"])
    by = {k: max(want, key=lambda s: want[s][k]) for k in (0, 2)}
    assert (s1.depth_largest_state, s1.sd_lib_largest_state) == (by[2], by[0])
    assert s1.depth_largest == pytest.approx(want[by[2]][2]) and s1.sd_lib_largest == pytest.approx(want[by[0]][0])
    assert s1.depth_smallest == pytest.approx(min(v[2] for v in want.values()))
    assert s1.sd_lib_smallest == pytest.approx(min(v[0] for v in want.values()))


def test_library_spread_closed_form():
    blocks = pd.DataFrame({"row": [0, 1, 2], "state": "K", "donor_id": ["a", "a", "b"]})
    cells = [np.array([1.0, 3.0]), np.array([2.0, 2.0, 5.0]), np.array([7.0, 9.0, 11.0])]
    t = I.library_spread(blocks, [len(x) for x in cells], [x.sum() for x in cells], [(x ** 2).sum() for x in cells])
    # within: (2 + 6 + 8) / (8 - 3); donors: a has the mean 13 / 5 of its five cells, b has 9
    assert t.loc["K", "sd_within"] == pytest.approx(np.sqrt(16 / 5))
    assert t.loc["K", "sd_donor"] == pytest.approx(abs(9 - 13 / 5) / np.sqrt(2))
    assert t.loc["K", ["n_blocks", "n_donors", "n_cells"]].tolist() == [3, 2, 8]


# ----------------------------------------------------------------------------- targets
def test_targets_medians_percentiles_and_half_up_rounding():
    t = I.detection_targets([0.25, 0.5, 0.125, 0.625], [0.125, 0.125, 0.375, 0.875], [-0.125, 0.5, 0.25, 0.0],
                            [-0.125] * 4)
    # even count: mean of the middle values, 0.375 -> 0.38 half up (round() gives 0.38 or 0.37 by float luck)
    assert (t.d_tf, t.d_target, t.r_tf, t.r_target) == (0.38, 0.25, 0.13, -0.13)
    # sorted TF detections 0.125, 0.25, 0.5, 0.625: 20% at position 0.6, 75% at position 2.25
    assert t.unrounded["low_tf"] == pytest.approx(0.2) and t.unrounded["high_tf"] == pytest.approx(0.53125)
    assert t.pairs == {"median": (0.38, 0.25), "low": (0.2, 0.13), "high": (0.53, 0.5)}
    assert t.n_edge_states == 4 and I.round_half_up(0.125) == 0.13 and I.round_half_up(-0.125) == -0.13
    assert I.round_half_up(0.3949) == 0.39 and float(intervals.round_half_up(0.125, "0.01")) == 0.13
    with pytest.raises(ValueError):
        I.detection_targets([0.1, np.nan], [0.1, 0.2], [0.1, 0.2], [0.1, 0.2])


def test_targets_are_taken_over_the_e1_edge_states_at_five_donors(design):
    w, src = design["written"]["immune"], design["src"]
    sg = pd.read_parquet(mg.paths("immune", src.marginals)["state_genes"])
    sg = sg[sg["stratum"] == "3p"].set_index(["state", "symbol"])
    rows = [(a, b, k) for (a, b), states in E1_STATES.items() for k in states]
    assert len(rows) == 15                                             # (TFA, GLOW, Z) is stored but not in E1
    want = I.detection_targets(*[[sg.loc[(k, g), c] for a, b, k in rows for g in [(a, b)[i]]]
                                 for c, i in (("detection", 0), ("detection", 1), ("R_hat", 0), ("R_hat", 1))])
    got = I.generator_inputs(src).targets
    assert got == want and got.n_edge_states == 15
    m = I.edge_state_marginals("immune", 5, src)
    sym = dict(zip(w["genes"]["ensembl_id"], w["genes"]["symbol"]))
    sets = ds.read_sets("immune", src.sets)
    assert sorted(zip([sym[x] for x in sets.tf[m["edge"]]], [sym[x] for x in sets.target[m["edge"]]],
                      m["state"])) == sorted(rows)
    assert len(I.edge_state_marginals("immune", 16, src)) == 6        # three pairs in X and Z
    assert np.allclose(m["mean_x_tf"], 1.5 * m["det_tf"])


# ----------------------------------------------------------------------------- Beta fit, runs, table rows
@pytest.mark.parametrize("a,b", [(2.0, 5.0), (17.0, 29.0), (0.6, 0.8), (1.0, 1.0), (40.0, 3.0)])
def test_beta_fit_recovers_the_law_of_its_quantiles(a, b):
    q25, q75 = stats.beta(a, b).ppf([0.25, 0.75])
    assert I.beta_from_quantiles(q25, q75) == pytest.approx((a, b), rel=1e-6)


def test_beta_fit_special_cases():
    assert I.beta_from_quantiles(0.25, 0.75) == pytest.approx((1.0, 1.0), rel=1e-8)       # the uniform law
    a, b = I.beta_from_quantiles(0.4, 0.6)
    assert a == pytest.approx(b) and a > 1                                                 # symmetric about 0.5
    fa, fb = I.beta_from_quantiles(0.431, 0.715)
    assert stats.beta(fa, fb).ppf([0.25, 0.75]) == pytest.approx([0.431, 0.715], abs=1e-9)
    for bad in ((0.5, 0.5), (0.6, 0.4), (0.0, 0.5), (0.2, 1.0)):
        with pytest.raises(ValueError):
            I.beta_from_quantiles(*bad)


def test_largest_run_share():
    runs = pd.DataFrame(
        [("b1", "immune", "3p", "K", 300), ("b1", "immune", "3p", "K", 200),                  # 0.6
         ("b2", "immune", "3p", "K", 100), ("b2", "immune", "3p", "K", 100), ("b2", "immune", "3p", "K", 50),  # 0.4
         ("b3", "immune", "3p", "K", 500),                                                    # one run
         ("b4", "immune", "3p", "K", 90), ("b4", "immune", "3p", "K", 0),                     # in-cap cells in one run
         ("b5", "immune", "5p", "K", 10), ("b5", "immune", "5p", "K", 10),                    # 10x 5'
         ("b6", "immune", "3p", "other", 10), ("b6", "immune", "3p", "other", 10),            # not an analysis state
         ("b7", "lung", "3p", "K", 10), ("b7", "lung", "3p", "K", 10),
         ("b8", "immune", "3p", "K", 30), ("b8", "immune", "3p", "K", 10)],                   # 0.75
        columns=["block_id", "dataset", "stratum", "state", "n_in_cap"])
    shares = I.largest_run_shares(runs, ["K"])
    assert shares.tolist() == [0.4, 0.6, 0.75]
    assert I.RunShares(shares).quartiles == pytest.approx((0.5, 0.6, 0.675))               # linear interpolation


def test_run_shares_and_calibration_rows_of_the_design(design, monkeypatch):
    c = analysis_cells(design["written"]["immune"])
    want = sorted(g.value_counts().max() / len(g) for _, g in c.groupby("block_id")["10X_run"] if g.nunique() >= 2)
    r = I.run_shares(design["src"])
    assert r.shares.tolist() == pytest.approx(want) and 0 < len(want) < c["block_id"].nunique()
    monkeypatch.setattr(I, "COMPOSITIONAL_STATES", ("X", "Y"))
    comp = I.compositional_inputs(design["src"])
    lib = pd.read_csv(design["src"].tables / "design_libraries.csv").set_index(["dataset", "stratum", "state"])
    for state in ("X", "Y"):
        q = lib.loc[("immune", "3p", state), ["nonlibrary_fraction_q25", "nonlibrary_fraction_q75"]].tolist()
        assert list(comp.quantiles[state]) == q
        assert stats.beta(*comp.beta[state]).ppf([0.25, 0.75]) == pytest.approx(q, abs=1e-9)
    t = I.calibration_rows(design["src"]).set_index("quantity")
    g = I.generator_inputs(design["src"])
    assert list(t.columns) == ["value", "source", "derivation"] and t.index.is_unique and len(t) == 29
    assert t.loc["S", "value"] == g.S and t.loc["pair.low.target", "value"] == g.targets.pairs["low"][1]
    assert t.loc["run.blocks", "value"] == len(want) and t.loc["comp.X.beta_a", "value"] == comp.beta["X"][0]
    assert t["source"].str.startswith(("{TABLES}/", "{OUT}/")).all() and t["value"].notna().all()


# ----------------------------------------------------------------------------- S4b incidence
def nested(inc: I.Incidence) -> dict:
    """{(tf, target): {state: {unit: [(block_id, n_in_cap, n_qc, w, d_tf, d_target)]}}} from the arrays."""
    bd, out = inc.blocks, {}
    for e in range(inc.n_edges):
        states = out.setdefault((inc.tf[e], inc.target[e]), {})
        for i in range(inc.es_ptr[e], inc.es_ptr[e + 1]):
            units = states.setdefault(bd.states[inc.es_state[i]], {})
            for r in range(inc.row_ptr[i], inc.row_ptr[i + 1]):
                sl = slice(inc.blk_ptr[r], inc.blk_ptr[r + 1])
                p = inc.blk_block[sl]
                assert (bd.unit[p] == inc.row_unit[r]).all() and (bd.donor[p] == inc.row_donor[r]).all()
                assert (bd.donor_state[p] == inc.row_donor_state[r]).all()
                assert inc.row_v0[r] == pytest.approx((inc.blk_w[sl] ** 2 / (inc.blk_n[sl] - 3)).sum(), rel=1e-12)
                units[int(inc.row_unit[r])] = [
                    (bd.block_id[q], int(n), int(nq), float(w), float(a), float(b))
                    for q, n, nq, w, a, b in zip(p, inc.blk_n[sl], inc.blk_n_qc[sl], inc.blk_w[sl],
                                                 inc.blk_d_tf[sl], inc.blk_d_target[sl])]
    return out


def brute(design, j: int) -> dict:
    """The same structure by loops over the stored sets, the block index and the detection counts."""
    w, sets = design["written"]["immune"], ds.read_sets("immune", design["src"].sets)
    b = w["blocks"].set_index("row")
    col = dict(zip(w["genes"]["ensembl_id"], w["genes"]["col"]))
    unit_code = {u: k for k, u in enumerate(sorted(
        {(r.state, r.donor_id, r.tissue_in_publication) for r in b.loc[sets.blocks["block"]].itertuples()}))}
    out = {}
    for e in np.flatnonzero(sets.members(j)):
        tf, tg = sets.tf[e], sets.target[e]
        for i in np.flatnonzero((sets.es_edge == e) & sets.eligible(j)):
            units = {}
            for row in sets.blocks_of(i):
                r = b.loc[row]
                units.setdefault(unit_code[r.state, r.donor_id, r.tissue_in_publication], []).append(row)
            for u, rows in units.items():
                tot = sum(b.loc[x, "n_qc"] for x in rows)
                units[u] = [(b.loc[x, "block_id"], int(b.loc[x, "n_in_cap"]), int(b.loc[x, "n_qc"]),
                             b.loc[x, "n_qc"] / tot, w["n_nonzero"][x, col[tf]] / b.loc[x, "n_in_cap"],
                             w["n_nonzero"][x, col[tg]] / b.loc[x, "n_in_cap"]) for x in sorted(rows)]
            out.setdefault((tf, tg), {})[sets.states[sets.es_state[i]]] = units
    return out


@pytest.mark.parametrize("j,n_edges", [(5, 6), (8, 5), (12, 4), (16, 3)])
def test_incidence_against_nested_loops(design, j, n_edges):
    inc = I.s4b_incidence(j, design["src"])
    got, want = nested(inc), brute(design, j)
    assert inc.n_edges == n_edges == len(want) and got.keys() == want.keys()
    for edge in want:
        assert got[edge].keys() == want[edge].keys()
        for state in want[edge]:
            g, w = got[edge][state], want[edge][state]
            assert g.keys() == w.keys()
            for u in w:
                assert [x[:3] for x in g[u]] == [x[:3] for x in w[u]]
                assert np.allclose([x[3:] for x in g[u]], [x[3:] for x in w[u]], rtol=1e-12, atol=0)
    assert (inc.es_donors >= j).all() and (np.diff(inc.es_ptr) >= 2).all()
    assert list(inc.tf) == list(ds.members("immune", "E1", j, design["src"].sets)["tf"])       # list order


def test_incidence_units_weights_and_shared_codes(design):
    inc = I.s4b_incidence(5, design["src"])
    got, bd = nested(inc), inc.blocks
    unit = {(bd.states[bd.state[p]], bd.donors[bd.donor[p]], bd.tissues[bd.tissue[p]]): int(bd.unit[p])
            for p in range(len(bd.block))}
    g3y = got[eid("TFA"), eid("G3")]["Y"]                               # Spleen blocks of D00 to D04
    assert sorted(g3y) == sorted(unit["Y", d, "Spleen"] for d in D[:5])
    assert g3y[unit["Y", "D00", "Spleen"]] == [("D00|Spleen|Y|3p", 500, 600, 1.0, 0.6, 0.5)]   # capped at 500 cells
    g1z = got[eid("TFA"), eid("G1")]["Z"]
    assert len(g1z) == 17                                               # 18 label blocks in 17 units
    two = g1z[unit["Z", "D00", "Blood"]]                               # 700 and 100 QC cells, 500 and 100 in cap
    assert [x[:4] for x in two] == [("D00|Blood|Z naive|3p", 500, 700, 0.875), ("D00|Blood|Z|3p", 100, 100, 0.125)]
    r = list(inc.row_unit).index(unit["Z", "D00", "Blood"])
    assert inc.row_v0[r] == pytest.approx(0.875 ** 2 / 497 + 0.125 ** 2 / 97, rel=1e-12)
    g1y = got[eid("TFA"), eid("G1")]["Y"]                               # 9 donors, two tissues each: 18 units
    assert len(g1y) == 18
    e = list(zip(inc.tf, inc.target)).index((eid("TFA"), eid("G1")))
    i = inc.es_ptr[e] + 1                                               # states X, Y, Z in order
    rows = slice(inc.row_ptr[i], inc.row_ptr[i + 1])
    assert len(set(inc.row_donor[rows])) == inc.es_donors[i] == 9 == len(set(inc.row_donor_state[rows]))
    assert inc.row_v0[rows].tolist() == pytest.approx([1 / (n - 3) for n in inc.blk_n[inc.blk_ptr[rows]]])
    assert inc.n_tf == 2 and inc.n_target == 6 and (inc.edge_tf == (inc.tf == eid("TFA"))).all()   # TFB id < TFA id
    assert bd.n_units == 16 + 18 + 17 and bd.n_donor_states == 16 + 9 + 17 and len(bd.donors) == 17
    lung = I.s4b_incidence(4, design["src"], dataset="lung")
    assert lung.n_edges == 6 and (lung.es_donors == 4).all() and (lung.blk_w == 1).all()


# ----------------------------------------------------------------------------- S5 profiles
def test_profile_draw_and_stream_labels():
    assert I.profile_label("immune") == "sim.cond.s5.profiles" and I.profile_label("lung") == "sim.cond.s5lung.profiles"
    d = I.draw_profiles(1000, "sim.cond.s5.profiles")
    assert len(d) == len(set(d)) == 200 and d.min() >= 0 and d.max() < 1000
    assert np.array_equal(d, common.rng("sim.cond.s5.profiles").choice(1000, size=200, replace=False))
    assert not np.array_equal(d, I.draw_profiles(1000, "sim.cond.s5lung.profiles"))
    assert sorted(I.draw_profiles(200, "x")) == list(range(200))
    with pytest.raises(ValueError):
        I.draw_profiles(199, "x")


def test_profile_designs(design):
    src, w = design["src"], design["written"]["immune"]
    d = I.s5_design(5, "immune", src, n_profiles=4)
    sets = ds.read_sets("immune", src.sets)
    member = np.flatnonzero(sets.members(5))
    assert [p.edge for p in d.profiles] == list(member[common.rng("sim.cond.s5.profiles").choice(6, 4, replace=False)])
    assert [p.profile_id for p in d.profiles] == ["000", "001", "002", "003"] and d.j == 5
    sym = dict(zip(w["genes"]["ensembl_id"], w["genes"]["symbol"]))
    sg = pd.read_parquet(mg.paths("immune", src.marginals)["state_genes"])
    sg = sg[sg["stratum"] == "3p"].set_index(["state", "symbol"])
    cells = w["cells"].sort_values(["block_id", "cap_rank"])
    for p in d.profiles:
        states = [d.blocks.states[k] for k in p.states]
        assert "".join(states) == E1_STATES[sym[p.tf], sym[p.target]]
        for gene, det, r, mean_x in ((sym[p.tf], p.det_tf, p.r_tf, p.mean_x_tf),
                                     (sym[p.target], p.det_target, p.r_target, p.mean_x_target)):
            assert det.tolist() == [sg.loc[(k, gene), "detection"] for k in states]
            assert r.tolist() == [sg.loc[(k, gene), "R_hat"] for k in states]
            assert mean_x.tolist() == [sg.loc[(k, gene), "mean_x"] for k in states]
        pc = d.profile_cells(p)
        for i, k in enumerate(states):
            es = np.flatnonzero((sets.es_edge == p.edge) & (sets.es_state == sets.states.index(k)))[0]
            blocks = p.blocks[p.block_ptr[i]:p.block_ptr[i + 1]]
            assert sorted(d.blocks.block[blocks]) == sorted(sets.blocks_of(es)) and p.n_donors[i] == sets.es_donors[es]
            assert (np.diff(d.blocks.unit[blocks]) >= 0).all()                     # blocks of a unit together
            ids = d.blocks.block_id[blocks]
            want = pd.concat([cells[cells["block_id"] == b] for b in ids])
            mine = pc.state == i
            assert pc.lib_decontx[mine].tolist() == want["lib_decontx_nondom"].tolist()
            assert pc.lib_raw[mine].tolist() == want["lib_raw_nondom"].tolist()
            assert [d.cells.runs[r] for r in pc.run[mine]] == want["10X_run"].tolist()
            assert [d.blocks.donors[x] for x in pc.donor[mine]] == want["donor_id"].tolist()
            assert (ids[pc.block[mine] - p.block_ptr[i]] == want["block_id"].to_numpy()).all()
        assert len(pc.lib_raw) == d.blocks.n_in_cap[p.blocks].sum()
    d16 = I.s5_design(16, "immune", src, n_profiles=3)                 # at 16 donors Y (9 donors) is not eligible
    assert all("".join(d16.blocks.states[k] for k in p.states) == "XZ" and (p.n_donors >= 16).all()
               for p in d16.profiles) and len({p.edge for p in d16.profiles}) == 3
    lung = I.s5_design(arm="lung", src=src, n_profiles=6)
    assert lung.label == "sim.cond.s5lung.profiles" and lung.j == 4 and len({p.edge for p in lung.profiles}) == 6
    assert all((p.n_donors == 4).all() and len(p.states) >= 2 for p in lung.profiles)
    assert len(lung.cells.lib_raw) == 12 * 80                           # P, Q and R: 4 blocks of 80 cells each
    with pytest.raises(ValueError):
        I.s5_design(5, "immune", src, n_profiles=7)                     # E1 at 5 donors has 6 pairs
    with pytest.raises(ValueError):
        I.s5_design(None, "immune", src)
    with pytest.raises(ValueError):
        I.s5_design(5, "kidney", src)


# ----------------------------------------------------------------------------- real inputs (one-gene and design)
@pytest.fixture(scope="module")
def real(tmp_path_factory):
    need = [mg.paths(d)[k] for d in ds.DATASETS for k in ("sums", "blocks", "genes", "dataset_genes", "state_genes")]
    need += [common.OUT / "pinned" / d / "cells_design.parquet" for d in ds.DATASETS]
    if not all(p.exists() for p in need):
        pytest.skip("the stored marginals outputs or per-cell copies are absent")
    out = tmp_path_factory.mktemp("sets")
    ds.write({d: ds.build_sets(d) for d in ds.DATASETS}, out)
    return I.sources(sets=out)


def printed(x: float, resolution: str) -> str:
    return str(intervals.round_half_up(x, resolution))


@pytest.mark.data
def test_real_design_values_printed_by_the_keys(real):
    g = I.generator_inputs(real)
    assert g.S == 4545.5 and len(g.states) == 10                                    # sim.cond_generator
    s1 = I.s1_inputs(real)                                                          # sim.cond_s1 (ii)
    assert (s1.depth_largest, s1.depth_largest_state) == (10543.0, "classical monocyte")
    assert (s1.depth_smallest, s1.depth_smallest_state) == (3074.0, "mast cell")
    comp = I.compositional_inputs(real)                                             # sim.cond_compositional
    assert [printed(q, "0.001") for q in comp.quantiles["plasma cell"]] == ["0.431", "0.715"]
    assert [printed(q, "0.001") for q in comp.quantiles["B cell"]] == ["0.320", "0.416"]
    for state, q in comp.quantiles.items():
        assert stats.beta(*comp.beta[state]).ppf([0.25, 0.75]) == pytest.approx(q, abs=1e-9)
    r = I.run_shares(real)                                                          # sim.cond_run
    assert len(r.shares) == 494 and [printed(q, "0.001") for q in r.quartiles] == ["0.521", "0.612", "0.773"]


@pytest.mark.data
def test_real_derived_values_at_the_reference_run(real):
    """Values that no key prints (each key states their rule): recorded here so that a change of an input or of a
    reading shows."""
    g = I.generator_inputs(real)
    t = g.targets
    assert t.n_edge_states == 76_790
    assert (t.d_tf, t.d_target, t.r_tf, t.r_target) == (0.39, 0.36, 0.37, 0.36)
    assert t.pairs == {"median": (0.39, 0.36), "low": (0.19, 0.18), "high": (0.62, 0.59)}
    assert (g.sd_lib, g.sd_eta) == pytest.approx((0.43790, 0.28709), abs=5e-6)
    s1 = I.s1_inputs(real)
    assert (s1.sd_lib_largest_state, s1.sd_lib_smallest_state) == ("plasma cell", "neutrophil")
    assert (s1.sd_lib_largest, s1.sd_lib_smallest) == pytest.approx((0.86976, 0.34775), abs=5e-6)
    assert len(I.calibration_rows(real)) == 29


@pytest.mark.data
@pytest.mark.parametrize("j,n_e1", [(5, 12_638), (8, 12_597), (12, 11_290), (16, 6_222)])   # sim.cond_s4b
def test_real_incidence(real, j, n_e1):
    inc = I.s4b_incidence(j, real)
    assert inc.n_edges == n_e1 and (inc.es_donors >= j).all() and (np.diff(inc.es_ptr) >= 2).all()
    rows_per_es = np.diff(inc.row_ptr)
    es_of_row = np.repeat(np.arange(len(rows_per_es)), rows_per_es)
    donors = pd.DataFrame({"es": es_of_row, "donor": inc.row_donor}).drop_duplicates().groupby("es").size()
    assert np.array_equal(donors.to_numpy(), inc.es_donors)            # the donors of the unit rows
    row_of_blk = np.repeat(np.arange(len(inc.row_unit)), np.diff(inc.blk_ptr))
    assert np.allclose(np.bincount(row_of_blk, weights=inc.blk_w), 1.0)
    for d in (inc.blk_d_tf, inc.blk_d_target):                         # each gene passes block detection
        assert (d >= 0.05).all() and (np.rint(d * inc.blk_n) >= 5).all() and (d <= 1).all()
    assert (inc.blocks.state[inc.blk_block] == np.repeat(inc.es_state, rows_per_es)[row_of_blk]).all()
    assert (inc.blk_n == np.minimum(inc.blk_n_qc, 500)).all() and inc.blk_n.min() >= 50


@pytest.mark.data
def test_real_profiles(real):
    for arm, j, n_members in (("immune", 5, 12_638), ("immune", 16, 6_222), ("lung", None, None)):
        d = I.s5_design(j, arm, real)
        assert len(d.profiles) == len({p.edge for p in d.profiles}) == 200
        sets = ds.read_sets(arm, real.sets)
        assert sets.members(d.j)[[p.edge for p in d.profiles]].all()
        if n_members:
            assert int(sets.members(d.j).sum()) == n_members
        for p in d.profiles[:25]:
            pc = d.profile_cells(p)
            assert len(p.states) >= 2 and (p.n_donors >= d.j).all()
            assert len(pc.lib_raw) == d.blocks.n_in_cap[p.blocks].sum()
            assert (pc.lib_raw > 0).all() and (pc.lib_decontx > 0).all() and not np.isnan(p.r_tf).any()
            assert (p.det_tf >= 0.1).all() and (p.det_target >= 0.1).all()          # both genes in U_k
            for i in range(len(p.states)):
                assert len(set(pc.donor[pc.state == i])) == p.n_donors[i]
        assert len(d.cells.lib_raw) == d.blocks.n_in_cap.sum()
        bd, cd = d.blocks, d.cells                                      # the committed run table, cell by cell
        blk = np.repeat(np.arange(len(bd.block)), np.diff(cd.cell_ptr))
        got = pd.DataFrame({"block_id": bd.block_id[blk], "run": np.array(cd.runs, dtype=object)[cd.run]})
        got = got.groupby(["block_id", "run"]).size().sort_index()
        runs = pd.read_csv(common.TABLES / "design_runs.csv")
        runs = runs[(runs["dataset"] == arm) & runs["block_id"].isin(set(bd.block_id)) & (runs["n_in_cap"] > 0)]
        want = runs.set_index(["block_id", "run"])["n_in_cap"].sort_index()
        assert got.index.equals(want.index) and (got.to_numpy() == want.to_numpy()).all()
