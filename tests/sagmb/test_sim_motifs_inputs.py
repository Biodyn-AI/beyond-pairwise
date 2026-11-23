"""Tests of the real-design inputs of the C3 simulation (``sagmb.sim.motifs.inputs``).

* largest remainder against an integer-arithmetic loop written here, with its tie orders (blocks by the code point
  of block_id, groups by donor id then state name);
* libraries, pooling and the within-state SD against closed forms; detection pools, E_ref and the hub share on a
  hand-made gene table and reference list, the hub share by a second route;
* ``build`` on a hand-made source folder, field by field, and the table: exact round trip, identical bytes on a
  second write, refused edits (rows added, dropped or moved; a derived row, or a row that another one derives
  from, changed by 1e-6 relative or more), and a derived row changed in its last digit, which is read as written;
* on the committed design tables (default run): every value that ``sim.motifs_real_design_inputs`` and
  ``motifs.cells`` print for the subsample, the arm-A composition and the libraries;
* synthetic inputs: shapes, order rules, determinism;
* ``-m data``: the stored dataset-level gene table and the reference table: 785 and 9,805 genes, 79 hub TFs and
  s_hub by two more routes.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_motifs_inputs.py`` (``-m data`` for the stored inputs)
"""
from __future__ import annotations

import dataclasses
import math
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from sagmb import common
from sagmb.common import PRESPECIFIED
from sagmb.sim.motifs import design as D
from sagmb.sim.motifs import inputs as I

KEY = PRESPECIFIED["sim"]["motifs_real_design_inputs"]
CELLS = PRESPECIFIED["motifs"]["cells"]
GENERATOR = PRESPECIFIED["sim"]["motifs_generator"]
# state as the key writes it (the tables add a comma), arm-A count, share, L_c and sigma_c as printed
PRINTED = (("CD8-positive alpha-beta T cell", 868, "0.2167", "3,759", "0.498"),
           ("CD4-positive alpha-beta T cell", 755, "0.1888", "4,168", "0.569"),
           ("macrophage", 636, "0.1587", "10,283", "0.891"), ("B cell", 473, "0.1184", "4,460", "0.611"),
           ("neutrophil", 343, "0.0860", "3,644", "0.436"), ("plasma cell", 315, "0.0787", "7,301.5", "1.111"),
           ("natural killer cell", 230, "0.0574", "4,631", "0.499"),
           ("classical monocyte", 182, "0.0459", "10,543", "0.710"),
           ("mature NK T cell", 104, "0.0260", "4,794", "0.639"), ("mast cell", 94, "0.0235", "3,074", "0.528"))


def half_up(x, places: str) -> str:
    """``x`` (a float at its shortest decimal, or a Fraction to 28 digits) rounded half up."""
    d = Decimal(x.numerator) / Decimal(x.denominator) if isinstance(x, Fraction) else Decimal(repr(float(x)))
    return str(d.quantize(Decimal(places), rounding=ROUND_HALF_UP))


def slow_largest_remainder(weights: list[int], total: int, keys: list) -> list[int]:
    """Integer weights only: floors and integer remainders, the extras by decreasing remainder, ties by key."""
    s = sum(weights)
    out = [w * total // s for w in weights]
    for i in sorted(range(len(weights)), key=lambda i: (-(weights[i] * total % s), keys[i]))[: total - sum(out)]:
        out[i] += 1
    return out


def kish(counts) -> Fraction:
    return Fraction(int(sum(counts)) ** 2, int(sum(int(c) ** 2 for c in counts)))


# ----------------------------------------------------------------------------- largest remainder and tie orders
def test_largest_remainder_against_integer_arithmetic():
    g = common.rng("test.sim.motifs.inputs.largest_remainder")
    for _ in range(200):
        w = g.integers(0, 40, int(g.integers(2, 12))).tolist()
        w[0] += 1
        total = int(g.integers(0, 300))
        got = I.largest_remainder(w, total)
        assert got.tolist() == slow_largest_remainder(w, total, list(range(len(w)))) and got.sum() == total
        assert all(abs(Fraction(int(a)) - Fraction(x * total, sum(w))) < 1 for a, x in zip(got, w))
    assert I.largest_remainder([1, 1, 1], 2).tolist() == [1, 1, 0]             # ties in the order given
    assert I.largest_remainder([Fraction(3, 5) ** c for c in (1, 2, 3, 4)], 2000).tolist() == [919, 551, 331, 199]
    assert I.largest_remainder([0.5, 0.25, 0.25], 2).tolist() == [1, 1, 0]     # a float at its binary value
    for bad in (([0, 0], 3), ([1, -1, 2], 3), ([1, 2], -1)):
        with pytest.raises(ValueError):
            I.largest_remainder(*bad)


def block_table(rows) -> pd.DataFrame:
    cols = ["block_id", "dataset", "donor", "state", "stratum", "n_in_cap", "eligible", "regime_eligible"]
    return pd.DataFrame([(f"{d}|t|{s}|{k}", ds, d, s, k, n, e, r) for ds, d, s, k, n, e, r in rows], columns=cols)


def test_subsample_filters_and_breaks_ties_by_code_point_of_block_id():
    b = block_table([("immune", "TSP2", "B cell", "3p", 30, True, True),
                     ("immune", "TSP10", "B cell", "3p", 30, True, True),
                     ("immune", "TSP1", "T cell, alpha", "3p", 30, True, True),
                     ("immune", "TSP1", "B cell", "5p", 500, True, True),         # 10x 5'
                     ("lung", "TSP1", "B cell", "3p", 500, True, True),           # another dataset
                     ("immune", "TSP3", "B cell", "3p", 500, False, True),        # block not eligible
                     ("immune", "TSP3", "rare", "3p", 500, True, False)])         # state not regime-eligible
    sub = I.subsample(b, n=4)
    # quota 4/3 each: the one extra cell goes to the first id by code point ('0' sorts before '|')
    assert sub["block_id"].tolist() == ["TSP10|t|B cell|3p", "TSP1|t|T cell, alpha|3p", "TSP2|t|B cell|3p"]
    assert "TSP10|" < "TSP1|" < "TSP2|" and sub["n_b"].tolist() == [2, 1, 1] and sub["N_b"].tolist() == [30] * 3
    assert I.subsample(b, n=5)["n_b"].tolist() == [2, 2, 1]
    text = b.assign(eligible=b["eligible"].map(str), regime_eligible=b["regime_eligible"].map(str))
    assert I.subsample(text, n=4).equals(sub)                                    # flags stored as text
    with pytest.raises(ValueError):
        I.subsample(b[b["dataset"] == "kidney"])


def test_group_counts_and_composition_ties_by_donor_then_state():
    sub = pd.DataFrame({"donor": ["D2", "D10", "D10", "D2", "D2", "D7"], "state": ["b", "b", "a", "a", "c", "z"],
                        "n_b": [3, 3, 3, 2, 1, 0]})
    donors, states, counts = I.donor_state_counts(sub)
    assert donors == ("D10", "D2")                          # code-point order; D7 has no subsample cell
    assert states == ("b", "a", "c")                        # by decreasing count (6, 5, 1); 'z' has no cell
    assert counts.tolist() == [[3, 3, 0], [3, 2, 1]]
    tied = np.array([[1, 1], [1, 1]])                       # all remainders equal: donor id first, then state name
    assert I.compose(tied, ("D10", "D2"), ("b", "a"), 5).tolist() == [[1, 2], [1, 1]]
    assert I.compose(tied, ("D10", "D2"), ("b", "a"), 6).tolist() == [[2, 2], [1, 1]]
    assert I.compose(tied, ("D10", "D2"), ("b", "a"), 7).tolist() == [[2, 2], [1, 2]]
    x = I.synthetic(3, n_tf=7, n_target=11)
    for n in (4000, 50_000, 137):                           # the same rule at every n, zero groups stay empty
        got = x.composition(n)
        groups = sorted((d, s) for d in x.donors for s in x.states)
        w = [int(x.subsample_counts[x.donors.index(d), x.states.index(s)]) for d, s in groups]
        want = dict(zip(groups, slow_largest_remainder(w, n, groups)))
        assert got.sum() == n and all(got[i, j] == want[(d, s)] for i, d in enumerate(x.donors)
                                      for j, s in enumerate(x.states))
        assert not got[x.subsample_counts == 0].any()


# ----------------------------------------------------------------------------- libraries, pools, hub share
def test_libraries_pooling_and_within_state_sd():
    t = pd.DataFrame({"dataset": ["immune"] * 4 + ["lung"], "stratum": ["3p", "3p", "5p", "3p", "3p"],
                      "state": ["x", "y, z", "x", "w", "x"], "regime_eligible": [True, True, True, False, True],
                      "lib_decontx_nondom_q25": [1000.0, 2000.0, 1.0, 1.0, 1.0],
                      "lib_decontx_nondom_median": [2000.0, 3000.5, 9.0, 9.0, 9.0],
                      "lib_decontx_nondom_q75": [4000.0, 3000.0, 5.0, 5.0, 5.0]})
    lib = I.state_libraries(t)
    assert list(lib.index) == ["x", "y, z"] and lib["L_c"].tolist() == [2000.0, 3000.5]
    assert lib["sigma_c"].tolist() == pytest.approx([math.log(4) / 1.349, math.log(1.5) / 1.349], rel=1e-15)
    L, sigma_l = I.pooled_library([100.0, 400.0], [0.3, 0.9], [0.5, 0.5])
    assert L == pytest.approx(200.0, rel=1e-14) and sigma_l == pytest.approx(math.sqrt(0.45), rel=1e-14)
    L, sigma_l = I.pooled_library([100.0, 400.0, 7.0], [0.3, 0.9, 5.0], [3, 1, 0])      # weights need not sum to 1
    assert L == pytest.approx(100 ** 0.75 * 400 ** 0.25, rel=1e-14)
    assert sigma_l == pytest.approx(math.sqrt(0.75 * 0.09 + 0.25 * 0.81), rel=1e-14)
    sd = I.within_state_sd([0.5, 0.2, 0.1, 0.21])
    assert sd.tolist() == pytest.approx([math.sqrt(0.21), 0.05, 0.05, math.sqrt(0.21 ** 2 - 0.04)], rel=1e-14)
    # with the donor library factor of the generator, whose log-SD is this module's one constant
    assert I.DONOR_LIBRARY_LOG_SD == 0.2 and "donor library factor exp(N(0, 0.2^2))" in GENERATOR
    assert I.WITHIN_FLOOR == 0.05 and "sqrt(max(sigma_c^2 - 0.2^2, 0.05^2))" in KEY
    assert all(math.hypot(sd[i], I.DONOR_LIBRARY_LOG_SD) == pytest.approx(c) for i, c in ((0, 0.5), (3, 0.21)))


def gene_table() -> pd.DataFrame:
    rows = [("ENSG05", "TFA", "x", True, True, 0.5), ("ENSG03", "TFB", "x", True, True, 0.2),
            ("ENSG09", "TFC", "x", True, True, 0.9), ("ENSG01", "TFD", "x", True, True, 0.1),
            ("ENSG07", "TFE", "x", True, False, 0.05), ("ENSG02", "G1", "x", False, True, 0.3),
            ("ENSG04", "G2", "x", False, True, 0.4), ("ENSG06", "nan", "g3-alt", False, True, 1.0),
            ("ENSG08", "G4", "x", False, False, 0.02), ("ENSG10", "G5", "x", False, True, 0.6)]
    g = pd.DataFrame(rows, columns=["ensembl_id", "symbol", "feature_name", "is_tf", "in_U_10pct", "detection"])
    return g.assign(col=np.arange(len(g)))


REFERENCE = pd.DataFrame(
    [("TFA", "G1"), ("TFA", "G2"), ("TFA", "TFB"), ("TFB", "G1"), ("TFB", "G2"), ("TFC", "G1"), ("TFC", "G5"),
     ("TFC", "G3-ALT"),                                      # mapped by feature name
     ("TFC", "G4"), ("TFE", "G1"), ("G1", "G2"), ("TFA", "TFA"), ("XYZ", "G1")],        # five pairs outside E_ref
    columns=["tf_symbol", "target_symbol"])
E_REF = {("ENSG05", "ENSG02"), ("ENSG05", "ENSG04"), ("ENSG05", "ENSG03"), ("ENSG03", "ENSG02"),
         ("ENSG03", "ENSG04"), ("ENSG09", "ENSG02"), ("ENSG09", "ENSG10"), ("ENSG09", "ENSG06")}


def test_detection_pools_reference_edges_and_hub_share():
    genes = gene_table()
    tf_ids, det_tf, target_ids, det_target = I.detection_pools(genes)
    assert tf_ids == ("ENSG01", "ENSG03", "ENSG05", "ENSG09") and det_tf.tolist() == [0.1, 0.2, 0.5, 0.9]
    assert target_ids == ("ENSG02", "ENSG04", "ENSG06", "ENSG10") and det_target.tolist() == [0.3, 0.4, 1.0, 0.6]
    for bad in (genes.assign(detection=0.0), genes.assign(detection=1.5), genes.assign(ensembl_id="ENSG01")):
        with pytest.raises(ValueError):
            I.detection_pools(bad)
    tf, target = I.reference_edges(genes, REFERENCE)
    assert set(zip(tf, target)) == E_REF and len(tf) == 8
    # degrees: TFA 3, TFC 3, TFB 2, TFD 0; one hub of four TFs: the tie goes to the smaller id
    assert I.hub_tfs(tf, tf_ids) == ["ENSG05"] and I.hub_share(tf, tf_ids) == (3 / 8, 1, 3, 8)
    assert I.hub_tfs(tf, tf_ids, Fraction(1, 2)) == ["ENSG05", "ENSG09"]
    assert I.hub_share(tf, tf_ids, Fraction(3, 4)) == (1.0, 3, 8, 8)
    assert I.hub_tfs(["b", "a10", "a9"], ["a9", "b", "a10", "c"], Fraction(1, 2)) == ["a10", "a9"]   # code point
    assert I.hub_tfs([], ["t2", "t1"], Fraction(1, 2)) == ["t1"]                # degree 0 everywhere
    with pytest.raises(ValueError):
        I.hub_share(["ENSG02"], tf_ids)                                        # a TF outside T
    with pytest.raises(ValueError):
        I.hub_share([], tf_ids)


# ----------------------------------------------------------------------------- build and the table
@pytest.fixture
def small(tmp_path):
    """A hand-made source folder: two analysis states, three donors, the gene table and reference above."""
    blocks = block_table([("immune", "TSP2", "B cell", "3p", 30, True, True),
                          ("immune", "TSP10", "B cell", "3p", 45, True, True),
                          ("immune", "TSP10", "T cell, alpha", "3p", 60, True, True),
                          ("immune", "TSP1", "T cell, alpha", "3p", 77, True, True),
                          ("immune", "TSP1", "T cell, alpha", "5p", 500, True, True)])
    libraries = pd.DataFrame({"dataset": "immune", "stratum": "3p", "state": ["B cell", "T cell, alpha"],
                              "regime_eligible": True, "lib_decontx_nondom_q25": [1000.0, 2000.0],
                              "lib_decontx_nondom_median": [2000.0, 3000.5],
                              "lib_decontx_nondom_q75": [4000.0, 3000.0]})
    universe = pd.DataFrame({"dataset": ["immune", "immune"], "state": ["B cell", "U (union of the analysis states)"],
                             "n_genes_10pct": [5, 8], "n_tfs_10pct": [2, 4]})
    tables, marginals = tmp_path / "tables", tmp_path / "marginals"
    (marginals / "immune").mkdir(parents=True)
    tables.mkdir()
    blocks.to_csv(tables / "design_blocks.csv", index=False)
    libraries.to_csv(tables / "design_libraries.csv", index=False)
    universe.to_csv(tables / "design_universe.csv", index=False)
    gene_table().to_parquet(marginals / "immune" / "dataset_genes.parquet", index=False)
    return I.sources(tables, marginals, REFERENCE)


def test_build_from_a_source_folder_field_by_field(small):
    assert I.sources().pinned and not small.pinned and I.sources().tables == common.TABLES
    x = I.build(small)
    n_b = slow_largest_remainder([45, 60, 77, 30], 20_000, [0, 1, 2, 3])        # blocks in code-point order of id
    assert x.donors == ("TSP1", "TSP10", "TSP2") and x.states == ("T cell, alpha", "B cell")
    assert x.subsample_counts.tolist() == [[n_b[2], 0], [n_b[1], n_b[0]], [0, n_b[3]]] and x.n_subsample == 20_000
    assert x.state_shares.tolist() == [(n_b[1] + n_b[2]) / 20_000, (n_b[0] + n_b[3]) / 20_000]
    assert x.L_c.tolist() == [3000.5, 2000.0]
    assert x.sigma_c.tolist() == pytest.approx([math.log(1.5) / 1.349, math.log(4) / 1.349], rel=1e-15)
    assert x.L == pytest.approx(math.exp(float(x.state_shares @ np.log(x.L_c))), rel=1e-14)
    assert x.sigma_l == pytest.approx(math.sqrt(float(x.state_shares @ x.sigma_c ** 2)), rel=1e-14)
    assert x.sigma_within.tolist() == I.within_state_sd(x.sigma_c).tolist()
    assert (x.tf_ids, x.det_tf.tolist()) == (("ENSG01", "ENSG03", "ENSG05", "ENSG09"), [0.1, 0.2, 0.5, 0.9])
    assert (x.n_hub, x.n_hub_pairs, x.n_ref_pairs, x.s_hub) == (1, 3, 8, 0.375)
    assert [(r, p) for r, p, _ in x.sources] == [
        ("genes", "{OUT}/marginals/immune/dataset_genes.parquet"), ("libraries", "{TABLES}/design_libraries.csv"),
        ("blocks", "{TABLES}/design_blocks.csv"), ("reference", "supplied reference pairs"),
        ("universe", "{TABLES}/design_universe.csv")]
    assert x.sources[2][2] == common.sha256_file(small.tables / "design_blocks.csv")
    with pytest.raises(ValueError):
        x.det_tf[0] = 0.5                                                       # arrays are read-only
    u = pd.read_csv(small.tables / "design_universe.csv")
    u.assign(n_tfs_10pct=[2, 5]).to_csv(small.tables / "design_universe.csv", index=False)
    with pytest.raises(ValueError, match="design_universe.csv states"):
        I.build(small)


def set_value(t: pd.DataFrame, quantity: str, value: str) -> pd.DataFrame:
    """The table with the value of the last row of a quantity replaced."""
    out = t.copy()
    out.loc[out.index[out["quantity"] == quantity][-1], "value"] = value
    return out


def test_table_round_trip_is_exact_and_refuses_edits(small, tmp_path):
    for x in (I.build(small), I.synthetic(1, n_tf=30, n_target=50, n_donors=4, n_states=3)):
        p = I.write(x, tmp_path / "out" / "t.csv")
        t = pd.read_csv(p, dtype=str, keep_default_na=False)
        assert tuple(t.columns) == I.COLUMNS and t.equals(I.rows(x)) and b"\r" not in p.read_bytes()
        y = I.read(p)
        assert x.equals(y) and y.equals(x) and y.composition(4000).tolist() == x.composition(4000).tolist()
        assert I.write(y, tmp_path / "out" / "again.csv").read_bytes() == p.read_bytes()
        assert I.write(x, p).read_bytes() == (tmp_path / "out" / "again.csv").read_bytes()
        n = Counter(t["quantity"])
        groups = int((x.subsample_counts > 0).sum())
        assert n["detection"] == len(x.tf_ids) + len(x.target_ids) and n["subsample_count"] == groups
        assert n["L_c"] == n["sigma_c"] == n["sigma_within"] == n["state_share"] == len(x.states)
        assert set(n) == set(I.QUANTITY_ROLES) and (t["derivation"] != "").all()
        det = t[t["quantity"] == "detection"]
        assert det["is_tf"].tolist() == ["True"] * len(x.tf_ids) + ["False"] * len(x.target_ids)
        assert det["ensembl_id"].tolist() == list(x.tf_ids + x.target_ids)
        hub = t[t["quantity"] == "s_hub"].iloc[0]                               # two files: both paths, both hashes
        assert hub["source"].split("; ") == [x.sources[3][1], x.sources[0][1]]
        assert hub["sha256"].split("; ") == [x.sources[3][2], x.sources[0][2]]
        arm_a = t[t["quantity"] == "arm_a_count"]
        assert arm_a["value"].astype(int).sum() == I.N_ARM_A == D.cell("A", "A1").n
        edits = {"the arm-A counts": t.assign(value=t["value"].where(t["quantity"] != "arm_a_count", "1")),
                 "a subsample count": set_value(t, "subsample_count", "1"), "a pool size": set_value(t, "n_tf", "1"),
                 "a row less": t.iloc[:-1], "a row more": pd.concat([t, t.iloc[[0]]]),
                 "reordered": pd.concat([t.iloc[[1, 0]], t.iloc[2:]]), "a column less": t.drop(columns="sha256"),
                 "no shares": t[t["quantity"] != "state_share"], "no L": t[t["quantity"] != "L"]}
        for name, bad in edits.items():
            bad.to_csv(tmp_path / "bad.csv", index=False, lineterminator="\n")
            with pytest.raises(ValueError):
                I.read(tmp_path / "bad.csv")
        # a derived row follows from the rows it derives from within a relative 1e-9: an edit of such a row by
        # 1e-6 relative or more, or of a row that another one derives from, is refused by the recomputation
        derived = {"n_hub": set_value(t, "n_hub", str(x.n_hub + 1)),
                   "sigma_c": set_value(t, "sigma_c", "0.75"),                  # sigma_within and sigma_l follow
                   "L_c": set_value(t, "L_c", "5000.0"),                        # L follows
                   "n_hub_pairs": set_value(t, "n_hub_pairs", str(x.n_hub_pairs - 1))}      # s_hub follows
        float_rows = {"L": "L", "sigma_l": "sigma_l", "sigma_within": "sigma_within", "state_share": "state_shares",
                      "s_hub": "s_hub"}                                         # quantity -> field of the object
        for quantity in float_rows:
            v = float(t.loc[t["quantity"] == quantity, "value"].iloc[-1])
            for name, factor in (("by half", 1.5), ("up 1e-6", 1 + 1e-6), ("down 1e-6", 1 - 1e-6)):
                derived[f"{quantity} {name}"] = set_value(t, quantity, I.fmt(factor * v))
        for name, bad in derived.items():
            bad.to_csv(tmp_path / "bad.csv", index=False, lineterminator="\n")
            with pytest.raises(ValueError, match="does not follow from the rows it derives from"):
                I.read(tmp_path / "bad.csv")
        # the last digit of a derived row may differ (another C library): the table is read, with its own value
        for quantity, field in float_rows.items():
            v = float(t.loc[t["quantity"] == quantity, "value"].iloc[-1])
            for other in (math.nextafter(v, math.inf), math.nextafter(v, 0.0), v * (1 + 1e-12)):
                edited = set_value(t, quantity, I.fmt(other))
                edited.to_csv(tmp_path / "close.csv", index=False, lineterminator="\n")
                z = I.read(tmp_path / "close.csv")
                assert np.ravel(getattr(z, field))[-1] == other != v and not z.equals(x)
                assert I.rows(z).equals(edited)                                # written back as it was read
        want = I.derived_values(x)                  # on the platform that wrote the table the rows are exact
        assert set(want) == {"state_share", "sigma_within", "L", "sigma_l", "n_hub", "s_hub"}
        assert all([float(v) for v in t.loc[t["quantity"] == q, "value"]] == v for q, v in want.items())
    assert (I.DERIVED_REL_TOL, I.DERIVED_ABS_TOL) == (1e-9, 1e-12)
    zero = dataclasses.replace(x, n_hub_pairs=0, s_hub=0.0)        # a derived value at zero: the absolute tolerance
    t = pd.read_csv(I.write(zero, tmp_path / "zero.csv"), dtype=str, keep_default_na=False)
    assert I.read(tmp_path / "zero.csv").equals(zero)
    set_value(t, "s_hub", "1e-13").to_csv(tmp_path / "close.csv", index=False, lineterminator="\n")
    assert I.read(tmp_path / "close.csv").s_hub == 1e-13
    set_value(t, "s_hub", "1e-09").to_csv(tmp_path / "bad.csv", index=False, lineterminator="\n")
    with pytest.raises(ValueError, match="does not follow from the rows it derives from"):
        I.read(tmp_path / "bad.csv")
    assert not x.equals(I.synthetic(2, n_tf=30, n_target=50, n_donors=4, n_states=3))
    assert [I.fmt(v) for v in (3, np.int64(4), 3759.0, 0.1 + 0.2, np.float64(1e-17))] == \
        ["3", "4", "3759.0", "0.30000000000000004", "1e-17"]
    assert all(float(I.fmt(v)) == v for v in (0.1 + 0.2, 1 / 3, 5e-324, 0.6968439509059030))
    with pytest.raises(ValueError):
        I.fmt(float("nan"))


def test_synthetic_inputs_have_the_real_shapes_and_orders():
    x = I.synthetic()
    assert x.det_tf.shape == (785,) and x.det_target.shape == (9805,) and x.subsample_counts.shape == (20, 10)
    assert len(x.states) == 10 and len(x.donors) == 20 and x.n_subsample == 20_000 and x.n_hub == 79
    for a in (x.det_tf, x.det_target):
        assert a.dtype == np.float64 and (a > 0).all() and (a < 1).all()
    assert list(x.donors) == sorted(x.donors) and x.donors[:3] == ("D1", "D10", "D11")      # code-point order
    totals = x.subsample_counts.sum(axis=0)
    assert list(x.states) == sorted(x.states, key=lambda s: (-totals[x.states.index(s)], s))
    assert x.state_shares.tolist() == (totals / 20_000).tolist() and (np.diff(totals) <= 0).all()
    assert (x.subsample_counts == 0).any() and (x.subsample_counts.sum(axis=1) > 0).all()
    assert 0.1 < x.s_hub < 1 and x.s_hub == x.n_hub_pairs / x.n_ref_pairs
    assert (x.sigma_within <= x.sigma_c).all() and x.L_c.min() < x.L < x.L_c.max()
    a = x.composition(4000)
    assert a.shape == (20, 10) and a.dtype == np.int64 and a.sum() == 4000
    assert x.equals(I.synthetic(0)) and not x.equals(I.synthetic(1))
    assert tuple(f.name for f in dataclasses.fields(I.Inputs))[:12] == (
        "det_tf", "det_target", "states", "L_c", "sigma_c", "sigma_within", "L", "sigma_l", "s_hub", "donors",
        "subsample_counts", "state_shares")
    with pytest.raises(ValueError):
        dataclasses.replace(x, donors=x.donors[:-1])                            # fields that do not fit


# ----------------------------------------------------------------------------- the committed design tables
@pytest.fixture(scope="module")
def committed():
    sub = I.subsample(pd.read_csv(common.TABLES / "design_blocks.csv"))
    donors, states, counts = I.donor_state_counts(sub)
    lib = I.state_libraries(pd.read_csv(common.TABLES / "design_libraries.csv")).loc[list(states)]
    return {"sub": sub, "donors": donors, "states": states, "counts": counts, "lib": lib}


def test_subsample_values_printed_by_motifs_cells(committed):
    sub = committed["sub"]
    assert "160,090 cells in 529 blocks of 10 states and 20 donors" in CELLS
    assert (int(sub["N_b"].sum()), len(sub), sub["state"].nunique(), sub["donor"].nunique()) == (160_090, 529, 10, 20)
    ids = sub["block_id"].tolist()
    assert ids == sorted(ids) and sub["n_b"].tolist() == slow_largest_remainder(sub["N_b"].tolist(), 20_000, ids)
    assert "n_b from 6 to 63, median 37; 475 blocks with n_b >= 10 holding 19,571 cells" in CELLS
    n_b = sub["n_b"]
    assert (n_b.min(), n_b.max(), n_b.median(), int((n_b >= 10).sum()), int(n_b[n_b >= 10].sum())) == \
        (6, 63, 37, 475, 19_571)
    assert n_b.sum() == 20_000 and (n_b <= sub["N_b"]).all()
    by_donor = committed["counts"].sum(axis=1)                  # Kish 8.55 and largest share 0.174
    assert "Kish effective number 8.55 and largest share 0.174" in CELLS
    assert half_up(kish(by_donor), "0.01") == "8.55"
    assert half_up(Fraction(int(by_donor.max()), 20_000), "0.001") == "0.174"
    assert math.floor(kish(by_donor)) - 1 == 7                  # df of the arm-A and immune intervals


def test_composition_and_library_values_printed_by_the_inputs_key(committed):
    states, counts, lib = committed["states"], committed["counts"], committed["lib"]
    assert [s.replace(",", "") for s in states] == [p[0] for p in PRINTED]      # the order of (iv)
    assert committed["donors"] == tuple(sorted(committed["donors"])) and len(committed["donors"]) == 20
    arm_a = I.compose(counts, committed["donors"], states, 4000)
    assert arm_a.sum(axis=0).tolist() == [p[1] for p in PRINTED]
    assert all(f"{name} {n}" in KEY for name, n, *_ in PRINTED)
    shares = [half_up(Fraction(int(c), 20_000), "0.0001") for c in counts.sum(axis=0)]
    assert shares == [p[2] for p in PRINTED] and ", ".join(shares) in KEY
    for (name, _, _, L, sigma), L_c, sigma_c in zip(PRINTED, lib["L_c"], lib["sigma_c"]):
        assert f"{name} {L} / {sigma}" in KEY
        assert f"{L_c:,.1f}".rstrip("0").rstrip(".") == L and half_up(sigma_c, "0.001") == sigma
    L, sigma_l = I.pooled_library(lib["L_c"], lib["sigma_c"], counts.sum(axis=0) / 20_000)
    assert "(S1 values 5,125 and 0.673)" in KEY and (f"{L:,.0f}", half_up(sigma_l, "0.001")) == ("5,125", "0.673")
    assert ("20 donors with 3 to 694 cells, Kish effective number 8.55; 138 groups, 92 of them with >= 10 cells "
            "holding 3,816 cells, median 13 cells") in KEY
    by_donor, groups = arm_a.sum(axis=1), arm_a[arm_a > 0]
    assert (len(by_donor), by_donor.min(), by_donor.max(), half_up(kish(by_donor), "0.01")) == (20, 3, 694, "8.55")
    assert (len(groups), int((groups >= 10).sum()), int(groups[groups >= 10].sum()), np.median(groups)) == \
        (138, 92, 3816, 13)
    assert int((counts > 0).sum()) == 138                       # every group of the subsample keeps a cell


# ----------------------------------------------------------------------------- the stored inputs (-m data)
@pytest.fixture(scope="module")
def real():
    from sagmb.data import pinning
    genes = common.OUT / "marginals" / "immune" / "dataset_genes.parquet"
    reference = common.INPUTS / "collectri_omnipath_2026-10-07.parquet"
    if not (genes.exists() and reference.exists() and pinning.table_path().exists()):
        pytest.skip("the stored gene table, the reference table or the pin table is absent")
    return I.build()


@pytest.mark.data
def test_real_pools_and_hub_share_by_other_routes(real, committed, tmp_path):
    from sagmb.data import marginals as mg
    from sagmb.data import pinning
    x = real
    assert "(785 and 9,805 genes, S1 values of design_universe.csv)" in KEY and "ceil(0.1 x 785) = 79" in KEY
    assert (len(x.det_tf), len(x.det_target), x.n_hub) == (785, 9805, 79)
    assert list(x.tf_ids) == sorted(x.tf_ids) and list(x.target_ids) == sorted(x.target_ids)
    assert not set(x.tf_ids) & set(x.target_ids)
    for det in (x.det_tf, x.det_target):
        assert (det > 0).all() and (det < 1).all()              # no detection equals 1 exactly
    # route 2: E_ref rebuilt here with dictionaries (symbol, else feature name), degrees with a Counter
    genes = pd.read_parquet(pinning.pinned_path(common.OUT / "marginals" / "immune" / "dataset_genes.parquet"))
    by = [{}, {}]
    for d, column in zip(by, ("symbol", "feature_name")):
        for name, gene in zip(genes[column].astype(str).str.upper(), genes["ensembl_id"]):
            d.setdefault(name, []).append(gene)
    in_u, tfs = set(genes.loc[genes["in_U_10pct"], "ensembl_id"]), set(x.tf_ids)
    pairs = {(a, b) for u, v in mg.reference_pairs().itertuples(index=False)
             for a in (by[0].get(u) or by[1].get(u) or []) for b in (by[0].get(v) or by[1].get(v) or [])
             if a != b and a in tfs and b in in_u}
    top = sorted(Counter(a for a, _ in pairs).values(), reverse=True)[:79]
    assert (len(pairs), sum(top)) == (x.n_ref_pairs, x.n_hub_pairs) == (17_110, 11_923)
    assert 0 < x.s_hub == sum(top) / len(pairs) < 1 and half_up(x.s_hub, "0.0001") == "0.6968"
    edge_sets = pd.read_csv(common.TABLES / "design_edge_sets.csv")
    e_ref = edge_sets[(edge_sets["dataset"] == "immune") & (edge_sets["edge_set"] == "E_ref")
                      & (edge_sets["universe_threshold"] == 0.1)]
    assert e_ref["n_pairs"].tolist() == [x.n_ref_pairs]
    # route 3: the membership list of the design_sets stage, where it is stored
    members = common.OUT / "design_sets" / "membership.parquet"
    if members.exists():
        m = pd.read_parquet(members)
        m = m[(m["dataset"] == "immune") & (m["set"] == "E_ref")]
        assert sum(sorted(Counter(m["tf"]).values(), reverse=True)[:79]) / len(m) == x.s_hub
    # the fields from the design tables, the pinned hashes and the table
    assert x.donors == committed["donors"] and x.states == committed["states"]
    assert x.subsample_counts.tolist() == committed["counts"].tolist()
    assert x.L_c.tolist() == committed["lib"]["L_c"].tolist()
    pins = pinning.read_table().set_index("path")["sha256"]
    assert all(sha == pins[path] for role, path, sha in x.sources if role != "reference")
    assert x.sources[3][1] == "{INPUTS}/collectri_omnipath_2026-10-07.parquet" and len(x.sources[3][2]) == 64
    p = I.write(x, tmp_path / I.TABLE_NAME)
    y = I.read(p)
    assert x.equals(y) and I.write(y, tmp_path / "again.csv").read_bytes() == p.read_bytes()
    assert len(I.rows(x)) == 10_590 + 4 * 10 + 8 + 2 * 138
