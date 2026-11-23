"""Tests of the pinned inputs of the C2 simulation (``sagmb.sim.leadlag.inputs``).

* the mimic size against decimal half-up rounding and the donor allocation against an integer-arithmetic loop
  written here; L_med and s_lib against ``statistics``; the quantile function against a loop; the gap window
  against an enumeration of every pair of order statistics and against ``pseudotime.gap_statistic``;
* the cell quantities, the design values and the gene pools on hand-made tables, value by value;
* on the synthetic tables: every derived scalar and every pool against a direct computation written here (plain
  loops, exact fractions, ``math.erf``), and ``build`` on the same tables written to a folder;
* the table: exact round trip, identical bytes on a second write, edits that are not read;
* on the committed design tables (default run): the S1 values that the sim keys print;
* ``-m data``: the pinned lineage files: the S1 values of the keys (N_L, D_L, D_Kish, n_O, the pseudo-state
  shares, rho_lib, the gap, the non-library fractions, the donor rule, the mimic sizes), each derived value by a
  second route, and the screen-pass shares against ``design_thresholds.screen_pass_shares``.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_leadlag_inputs.py`` (``-m data`` for the stored inputs)
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import statistics
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from sagmb import common
from sagmb.common import PRESPECIFIED
from sagmb.sim.leadlag import inputs as I

SIM = PRESPECIFIED["sim"]
SCREEN = PRESPECIFIED["leadlag"]["evaluability_screen"]
GAP = PRESPECIFIED["leadlag"]["gap_flag"]


def half_up(x, places: str) -> str:
    """``x`` (a float at its shortest decimal, or a Fraction to 28 digits) rounded half up."""
    d = Decimal(x.numerator) / Decimal(x.denominator) if isinstance(x, Fraction) else Decimal(repr(float(x)))
    return str(d.quantize(Decimal(places), rounding=ROUND_HALF_UP))


def slow_allocation(weights: list[int], total: int) -> list[int]:
    """Integer weights only: floors and integer remainders, the extras by decreasing remainder, ties in order."""
    s = sum(weights)
    out = [w * total // s for w in weights]
    for i in sorted(range(len(weights)), key=lambda i: (-(weights[i] * total % s), i))[: total - sum(out)]:
        out[i] += 1
    return out


def brute_gap(t, frac: Fraction) -> tuple[float, float, float]:
    """(statistic, lower time, upper time) of the widest interval between two of the times whose open interior
    holds fewer than frac n of them: every pair is tried, the interior is counted by value; the first at a tie."""
    s = sorted(float(x) for x in t)
    best = (-1.0, 0.0, 0.0)
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            if sum(s[i] < x < s[j] for x in s) < frac * len(s) and s[j] - s[i] > best[0]:
                best = (s[j] - s[i], s[i], s[j])
    return best[0] / (s[-1] - s[0]), best[1], best[2]


def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def pass_probability(detect: float, r2: float) -> float:
    """Phi((detect_frac - 0.10)/0.01) Phi((r2_t - 0.01)/0.003) of sim.leadlag_mimic."""
    return phi((detect - 0.10) / 0.01) * phi((r2 - 0.01) / 0.003)


def direct_gene_sets(gt: pd.DataFrame, dg: pd.DataFrame, ref: pd.DataFrame) -> dict:
    """The screened genes, the screened TFs and the E2 pairs of one lineage by plain loops and exact fractions."""
    det, r2_min = Fraction(str(SCREEN["detection_primary"])), SCREEN["r2_t_min"]
    rec = {r.ensembl_id: r for r in gt.itertuples()}
    screened = {g for g, r in rec.items()
                if Fraction(int(r.n_nonzero), int(r.n_cells)) >= det and r.r2_t >= r2_min}
    by_symbol, by_feature = defaultdict(list), defaultdict(list)
    for r in dg.itertuples():
        by_symbol[str(r.symbol).upper()].append(r)
        by_feature[str(r.feature_name).upper()].append(r)
    in_u = dict(zip(dg["ensembl_id"], dg[I.universe_column()]))
    pairs = set()
    for x, y in zip(ref["tf_symbol"], ref["target_symbol"]):
        for a in by_symbol.get(x) or by_feature.get(x) or []:
            for b in by_symbol.get(y) or by_feature.get(y) or []:
                if (a.ensembl_id != b.ensembl_id and a.is_tf and in_u[a.ensembl_id] and in_u[b.ensembl_id]
                        and a.ensembl_id in screened and b.ensembl_id in screened):
                    pairs.add((a.ensembl_id, b.ensembl_id))
    return {"rec": rec, "screened": screened, "tfs": sorted(g for g in screened if rec[g].is_tf),
            "pairs": sorted(pairs), "targets": sorted({b for _, b in pairs})}


@pytest.fixture(scope="module")
def frames():
    return I.synthetic_frames()


@pytest.fixture(scope="module")
def syn():
    return I.synthetic()


@pytest.fixture(scope="module")
def folder(frames, tmp_path_factory):
    """The synthetic tables written as the stages write the real ones; the sources that name the folder."""
    root = tmp_path_factory.mktemp("leadlag_inputs")
    tables, out = root / "tables", root / "out"
    tables.mkdir()
    frames["lineages"].to_csv(tables / "design_lineages.csv", index=False)
    frames["libraries"].to_csv(tables / "design_libraries.csv", index=False)
    for lineage in I.LINEAGES:
        d = out / "pseudotime" / lineage
        d.mkdir(parents=True)
        frames["cells"][lineage].to_parquet(d / "cells.parquet")
        frames["gene_temporal"][lineage].to_parquet(d / "gene_temporal.parquet")
        frames["gene_split"][lineage].to_csv(d / "gene_split.csv", index=False)
    for dataset, genes in frames["genes"].items():
        (out / "marginals" / dataset).mkdir(parents=True)
        genes.to_parquet(out / "marginals" / dataset / "dataset_genes.parquet")
    return I.sources(tables=tables, out=out, reference=frames["reference"])


# ----------------------------------------------------------------------------- cells: sizes, libraries, times
def test_mimic_size_is_half_up_and_allocation_is_largest_remainder(syn):
    for n_l, n in ((31779, 7900), (18641, 4700), (2794, 700), (1000, 300), (600, 200), (199, 0), (200, 100)):
        assert I.mimic_cells(n_l) == n == int(half_up(Fraction(n_l, 4) / 100, "1")) * 100
    assert round(1000 / 4, -2) == 200                                  # the built-in rounds the half to even
    g = common.rng("test.sim.leadlag.inputs.allocation")
    for lin in syn:
        for n in (lin.n_mimic, lin.N_L, 0, 1, int(g.integers(2, 5000))):
            got = lin.allocation(n)
            assert got.tolist() == slow_allocation(lin.N_d.tolist(), n) and got.sum() == n
            assert all(abs(Fraction(int(a)) - Fraction(int(w) * n, lin.N_L)) < 1 for a, w in zip(got, lin.N_d))
        assert np.array_equal(lin.allocation(lin.N_L), lin.N_d)
    two = dataclasses.replace(syn["AT2_AT1"].scalars(), N_L=4, D_L=4, donors=("S1", "S10", "S2", "S3"),
                              N_d=[1, 1, 1, 1])
    assert two.allocation(2).tolist() == [1, 1, 0, 0]                  # ties of the remainder by donor code


def test_library_scalars_against_statistics():
    g = common.rng("test.sim.leadlag.inputs.library")
    for n in (2, 3, 10, 11, 500, 501):
        lib = np.rint(np.exp(g.normal(8.0, 0.8, n))) + 1.0
        logs = [math.log(x) for x in lib]
        l_med, s_lib = I.library_scalars(lib)
        assert math.isclose(l_med, math.exp(statistics.median(logs)), rel_tol=1e-13)
        assert math.isclose(s_lib, statistics.stdev(logs), rel_tol=1e-12)
        if n % 2:
            assert l_med == statistics.median(lib.tolist())            # an odd number: the middle library itself
        assert I.library_scalars(g.permutation(lib)) == (l_med, s_lib)  # the cell order does not matter
    assert I.library_scalars([4.0, 9.0]) == (6.0, statistics.stdev([math.log(4.0), math.log(9.0)]))
    for bad in ([5.0], [3.0, 0.0, 2.0], [1.0, float("nan")]):
        with pytest.raises(ValueError):
            I.library_scalars(bad)


def test_quantile_function_against_a_loop():
    g = common.rng("test.sim.leadlag.inputs.quantile")
    v = np.sort(g.random(37))
    n = len(v)

    def slow(p: float) -> float:
        pos = [(k + 0.5) / n for k in range(n)]
        if p <= pos[0]:
            return v[0]
        if p >= pos[-1]:
            return v[-1]
        k = max(i for i in range(n) if pos[i] <= p)
        return v[k] + (v[k + 1] - v[k]) * (p - pos[k]) / (pos[k + 1] - pos[k])

    p = np.concatenate([g.random(200), [0.0, 1.0, 0.5 / n, 1 - 0.5 / n, 1e-9]])
    assert np.allclose(I.quantile_function(v, p), [slow(x) for x in p], rtol=0, atol=1e-15)
    assert np.array_equal(I.quantile_function(v, (np.arange(n) + 0.5) / n), v)      # each cell gets its own value
    assert np.allclose(I.quantile_function(v, np.arange(1, n) / n), (v[1:] + v[:-1]) / 2, rtol=0, atol=1e-15)
    assert I.quantile_function(v, [-1.0, 0.0, 1.0, 2.0]).tolist() == [v[0], v[0], v[-1], v[-1]]
    assert I.quantile_function([0.25], [0.0, 0.7]).tolist() == [0.25, 0.25]
    assert (np.diff(I.quantile_function(v, np.linspace(0, 1, 500))) >= 0).all()


def test_gap_window_against_an_enumeration_of_all_pairs():
    from sagmb.leadlag import pseudotime as ptime
    assert I.gap_cell_frac() == Fraction(str(GAP["window_cell_frac"])) == Fraction(1, 200)
    g = common.rng("test.sim.leadlag.inputs.gap")
    cases = [(g.random(n), f) for n in (2, 3, 40, 97) for f in ("0.005", "0.05", "0.2", "0.4")]
    cases += [(g.integers(0, 9, n).astype(float), f) for n in (30, 60) for f in ("0.05", "0.1", "0.3")]   # many ties
    cases += [(np.concatenate([g.random(50) * 0.3, 0.7 + g.random(50) * 0.3, [0.5]]), "0.05")]            # a hole
    for t, f in cases:
        win = I.gap_window(t, f)
        stat, lo, hi = brute_gap(t, Fraction(f))
        assert math.isclose(win.statistic, stat, rel_tol=1e-12) and (t[win.lo], t[win.hi]) == (lo, hi)
        assert win.statistic == ptime.gap_statistic(t, float(f))
    t = np.concatenate([g.random(50) * 0.3, 0.7 + g.random(50) * 0.3, [0.5]])
    win = I.gap_window(t, "0.05")                   # the widest window spans the hole on one side of its one cell
    assert t[win.hi] - t[win.lo] > 0.4 and sum(t[win.lo] < x < t[win.hi] for x in t) == 5
    assert I.gap_window(np.array([0.0, 1.0, 2.0, 2.0, 3.0, 4.0]), "0.2")[1:] == (0, 2)     # the first of equal widths
    assert I.gap_window([0.3, 0.1, 0.9], "0.99") == (1.0, 1, 2)                           # the whole range
    for bad in ([0.5], [0.2, 0.2, 0.2], [0.1, float("inf")]):
        with pytest.raises(ValueError):
            I.gap_window(bad)


def test_cell_values_on_a_small_table():
    cells = pd.DataFrame({
        "donor": ["S2", "S10", "S1", "S10", "S2", "S10", "S2", "S1"],
        "lib_decontx_nondom": [100.0, 400.0, 900.0, 1600.0, 123.0, 2500.0, 77.0, 3600.0],
        "dpt": [0.0, 0.5, 0.05, 0.1, np.inf, 0.4, np.nan, 0.5],
        "u": [1 / 12, 10 / 12, 3 / 12, 5 / 12, np.nan, 7 / 12, np.nan, 10 / 12]})
    v = I.cell_values(cells)
    assert v["donors"] == ("S1", "S10", "S2") and v["N_d"].tolist() == [2, 3, 1]       # code-point order of the ids
    assert v["cell_donor"].tolist() == [2, 1, 0, 1, 1, 0]                               # the rows with a finite DPT
    assert v["cell_lib"].tolist() == [100.0, 400.0, 900.0, 1600.0, 2500.0, 3600.0]
    assert v["dpt_max"] == 0.5 and v["cell_dpt"].tolist() == [0.0, 1.0, 0.1, 0.2, 0.8, 1.0]
    assert v["dpt_sorted"].tolist() == [0.0, 0.1, 0.2, 0.8, 1.0, 1.0]
    assert v["L_med"] == math.sqrt(900.0 * 1600.0) == 1200.0
    logs = [math.log(x) for x in v["cell_lib"]]
    assert math.isclose(v["s_lib"], statistics.stdev(logs), rel_tol=1e-13)
    # 6 cells and frac 1/200: no cell may lie inside, so the window is the widest step, 0.2 -> 0.8
    assert v["gap_dpt"] == (0.2, 0.8) and v["gap_u"] == (5 / 12, 7 / 12) and math.isclose(v["gap_statistic"], 0.6)
    for column, value in (("u", 1.0), ("u", np.nan), ("lib_decontx_nondom", 0.0), ("dpt", -0.1)):
        bad = cells.copy()
        bad.loc[2, column] = value
        with pytest.raises(ValueError):
            I.cell_values(bad)


# ----------------------------------------------------------------------------- design tables and gene pools
def test_design_values_on_small_tables():
    lineages = pd.DataFrame([
        {"lineage": "other", "dataset": "d2", "root_state": "a", "terminal_state": "b", "n_cells": 10, "n_donors": 2,
         "kish_donors": 1.5, "n_O": 7, "n_nonfinite": 0, "n_lib_O_excluded": 0, "gap": 0.1, "gap_flag": False,
         "n_donors_rule": 1, "donor_rule_pass": False, "plasmode_spearman": 0.5, "libsize_placebo_spearman": 0.2,
         "n_root_state": 4, "cells_by_state": "a=4;b=6"},
        {"lineage": "lin", "dataset": "d1", "root_state": "r, one", "terminal_state": "t=two", "n_cells": 200,
         "n_donors": 9, "kish_donors": 6.25, "n_O": 31, "n_nonfinite": 3, "n_lib_O_excluded": 2, "gap": 0.31,
         "gap_flag": "True", "n_donors_rule": 8, "donor_rule_pass": True, "plasmode_spearman": 0.75,
         "libsize_placebo_spearman": -0.125, "n_root_state": 90, "cells_by_state": "r, one=90;mid=40;t=two=70"}])
    libraries = pd.DataFrame(
        [(d, s, state, f) for d, s, state, f in (
            ("d1", "3p", "r, one", 0.25), ("d1", "5p", "r, one", 0.9), ("d1", "3p", "t=two", 0.5),
            ("d1", "3p", "mid", 0.7), ("d2", "3p", "r, one", 0.8), ("d2", "3p", "a", 0.1), ("d2", "3p", "b", 0.2))],
        columns=["dataset", "stratum", "state", "nonlibrary_fraction_median"])
    v = I.design_values(lineages, libraries, "lin")
    assert v == {"dataset": "d1", "root_state": "r, one", "terminal_state": "t=two", "N_L": 195, "D_L": 9,
                 "D_kish": 6.25, "n_O": 31, "q_root": 0.45, "q_term": 0.35, "gap": 0.31, "gap_flag": True,
                 "rho_lib": -0.125, "f_nonlib_root": 0.25, "f_nonlib_term": 0.5, "n_donors_rule": 8,
                 "donor_rule_pass": True, "plasmode_spearman": 0.75}
    assert I.design_values(lineages, libraries, "other")["gap_flag"] is False
    with pytest.raises(ValueError):
        I.design_values(lineages, libraries, "absent")
    with pytest.raises(ValueError):                                    # no 10x 3' row of the terminal state
        I.design_values(lineages, libraries[libraries["state"] != "t=two"], "lin")


def test_gene_pools_on_a_hand_made_table():
    from sagmb.sim import design_thresholds
    u = I.universe_column()
    rows = [  # id, symbol, feature name, TF, in U, set, cells with a count (of 1,000), R2_t
        ("G09", "TFA", "TFA", True, True, "E_forced", 400, 0.20),      # screened TF with pairs
        ("G02", "TFB", "TFB", True, True, "E_forced", 100, 0.01),      # screened at both bounds, no screened target
        ("G07", "TFC", "TFC", True, True, "E_forced", 99, 0.50),       # one cell below 10%
        ("G04", "TFD", "TFD", True, True, "E_forced", 500, 0.0099),    # R2_t below 0.01
        ("G05", "TFE", "TFE", True, False, "E_forced", 500, 0.30),     # screened, outside U
        ("G01", "X1", "X1", False, True, "E_forced", 300, 0.05),       # target of TFA
        ("G08", "ALT", "X2", False, True, "E_forced", 250, 0.02),      # mapped by its feature name
        ("G03", "X3", "X3", False, True, "E_forced", 600, np.nan),     # no R2_t
        ("G06", "X4", "X4", False, False, "E_forced", 600, 0.40),      # outside U
        ("G10", "X5", "X5", False, True, "E_extra", 700, 0.25),        # an E_extra gene can be screened
        ("G11", "X6", "X6", False, True, "E_extra", 20, -0.001),       # flat
        ("G12", "X7", "X7", False, True, "E_extra", 30, np.nan)]       # not in the E_extra pool
    gt = pd.DataFrame([{"ensembl_id": i, "set": s, "is_tf": tf, "n_nonzero": k, "n_cells": 1000,
                        "detect_frac": k / 1000, "r2_t": r} for i, _, _, tf, _, s, k, r in rows])
    dg = pd.DataFrame([{"ensembl_id": i, "symbol": sym, "feature_name": feat, "is_tf": tf, u: in_u}
                       for i, sym, feat, tf, in_u, _, _, _ in rows] + [
                           {"ensembl_id": "G99", "symbol": "ORD", "feature_name": "ORD", "is_tf": False, u: True}])
    dg.insert(0, "col", np.arange(len(dg)))
    ref = pd.DataFrame([("TFA", "X1"), ("TFA", "X2"), ("TFA", "TFA"), ("TFA", "TFB"), ("TFA", "X3"), ("TFA", "X4"),
                        ("TFA", "ORD"), ("TFA", "NOWHERE"), ("TFA", "X5"), ("TFB", "TFC"), ("TFC", "X1"),
                        ("TFD", "X1"), ("TFE", "X1"), ("X1", "X5"), ("TFB", "TFD")],
                       columns=["tf_symbol", "target_symbol"])
    p = I.gene_pools(gt, dg, ref)
    assert p["tf_ids"] == ("G02", "G05", "G09") and p["tf_detect"].tolist() == [0.1, 0.5, 0.4]
    assert p["tf_r2"].tolist() == [0.01, 0.30, 0.20]
    assert p["target_ids"] == ("G01", "G02", "G08", "G10") and p["target_detect"].tolist() == [0.3, 0.1, 0.25, 0.7]
    assert p["target_r2"].tolist() == [0.05, 0.01, 0.02, 0.25]
    pairs = [(p["tf_ids"][i], p["target_ids"][j]) for i, j in zip(p["e2_tf"], p["e2_target"])]
    assert pairs == [("G09", "G01"), ("G09", "G02"), ("G09", "G08"), ("G09", "G10")]
    assert p["extra_ids"] == ("G10", "G11") and p["extra_detect"].tolist() == [0.7, 0.02]
    assert p["extra_r2"].tolist() == [0.25, -0.001]
    assert (p["med_detect_tf"], p["med_r2_tf"]) == (0.4, 0.20)
    assert (p["med_detect_tgt"], p["med_r2_tgt"]) == ((0.25 + 0.3) / 2, (0.02 + 0.05) / 2)
    q_tf = statistics.fmean(pass_probability(d, r) for d, r in ((0.1, 0.01), (0.5, 0.30), (0.4, 0.20)))
    q_tgt = statistics.fmean(pass_probability(d, r) for d, r in ((0.3, 0.05), (0.1, 0.01), (0.25, 0.02), (0.7, 0.25)))
    assert math.isclose(p["q_tf"], q_tf, rel_tol=1e-12) and math.isclose(p["q_tgt"], q_tgt, rel_tol=1e-12)
    assert math.isclose(q_tf, (0.25 + 2) / 3, rel_tol=1e-9)            # a gene at both bounds passes again 1 in 4
    shares = design_thresholds.screen_pass_shares(gt, dg, ref)
    assert (shares["q_tf"], shares["q_tgt"]) == (p["q_tf"], p["q_tgt"])
    assert (shares["n_screened_tfs"], shares["n_e2_targets"], shares["n_e2_pairs"]) == (3, 4, 4)
    shuffled = I.gene_pools(gt.iloc[::-1], dg, ref.iloc[::-1])          # the order of the tables does not matter
    assert all(np.array_equal(p[k], shuffled[k]) for k in p if k != "shares")


# ----------------------------------------------------------------------------- synthetic tables: direct routes
def test_synthetic_scalars_and_pools_follow_from_the_tables(syn, frames):
    design = frames["lineages"].set_index("lineage")
    lib = frames["libraries"]
    for lin in syn:
        row, cells = design.loc[lin.lineage], frames["cells"][lin.lineage]
        f = cells[np.isfinite(cells["dpt"])]
        assert len(f) == len(cells) - 3 == lin.N_L and lin.D_L == f["donor"].nunique() == row["n_donors"]
        counts = f["donor"].value_counts()
        assert list(lin.donors) == sorted(counts.index) and lin.N_d.tolist() == [counts[d] for d in lin.donors]
        assert (lin.D_kish, lin.n_O, lin.gap, lin.rho_lib) == (row["kish_donors"], row["n_O"], row["gap"],
                                                               row["libsize_placebo_spearman"])
        assert math.isclose(lin.D_kish, lin.N_L ** 2 / int((lin.N_d ** 2).sum()), rel_tol=1e-5)
        states = cells["state"].value_counts()
        assert lin.q_root == states[lin.root_state] / len(cells) == (cells["root_state"]).mean()
        assert lin.q_term == states[lin.terminal_state] / len(cells)
        for state, value in ((lin.root_state, lin.f_nonlib_root), (lin.terminal_state, lin.f_nonlib_term)):
            hit = lib[(lib["dataset"] == lin.dataset) & (lib["stratum"] == "3p") & (lib["state"] == state)]
            assert len(hit) == 1 and value == hit["nonlibrary_fraction_median"].iloc[0]
        # cells
        logs = np.log(f["lib_decontx_nondom"].to_numpy())
        assert math.isclose(lin.L_med, math.exp(np.median(logs)), rel_tol=1e-13)
        assert math.isclose(lin.s_lib, logs.std(ddof=1), rel_tol=1e-12) and lin.log_L_med == math.log(lin.L_med)
        assert lin.dpt_max == f["dpt"].max() == I.SYNTHETIC_DPT_MAX
        assert np.array_equal(lin.cell_dpt, f["dpt"].to_numpy() / lin.dpt_max)
        assert np.array_equal(lin.cell_u, f["u"].to_numpy()) and np.array_equal(lin.cell_lib, f["lib_decontx_nondom"])
        assert [lin.donors[k] for k in lin.cell_donor] == f["donor"].tolist()
        assert np.array_equal(lin.dpt_sorted, np.sort(lin.cell_dpt))
        win = I.gap_window(lin.cell_dpt)
        assert float(f"{win.statistic:.6g}") == lin.gap and lin.gap_flag == (lin.gap > GAP["threshold"])
        assert lin.gap_dpt == (lin.cell_dpt[win.lo], lin.cell_dpt[win.hi])
        assert lin.gap_u == (lin.cell_u[win.lo], lin.cell_u[win.hi])
        assert math.isclose(lin.gap_dpt[1] - lin.gap_dpt[0], win.statistic, rel_tol=1e-12)    # scaled DPT: range 1
        inside = (lin.cell_u > lin.gap_u[0]) & (lin.cell_u < lin.gap_u[1])
        assert np.array_equal(inside, (lin.cell_dpt > lin.gap_dpt[0]) & (lin.cell_dpt < lin.gap_dpt[1]))
        assert inside.sum() < GAP["window_cell_frac"] * lin.N_L <= inside.sum() + 1    # the most cells allowed
        assert lin.in_gap(lin.cell_u).sum() >= inside.sum() + 2 and not lin.in_gap([0.0, 1.0]).any()
        # genes
        d = direct_gene_sets(frames["gene_temporal"][lin.lineage], frames["genes"][lin.dataset], frames["reference"])
        rec = d["rec"]
        assert list(lin.tf_ids) == d["tfs"] and list(lin.target_ids) == d["targets"]
        assert [(lin.tf_ids[i], lin.target_ids[j]) for i, j in zip(lin.e2_tf, lin.e2_target)] == d["pairs"]
        assert lin.J_L == len(d["pairs"]) and lin.n_tf == len(d["tfs"]) and lin.n_target == len(d["targets"])
        extra = sorted(g for g, r in rec.items() if r.set == "E_extra" and math.isfinite(r.r2_t))
        assert list(lin.extra_ids) == extra and lin.n_extra == len(extra) == 299      # one E_extra gene has no R2_t
        assert lin.n_extra_flat == sum(rec[g].r2_t < 0.01 for g in extra) > 50
        for ids, detect, r2 in ((lin.extra_ids, lin.extra_detect, lin.extra_r2),
                                (lin.tf_ids, lin.tf_detect, lin.tf_r2),
                                (lin.target_ids, lin.target_detect, lin.target_r2)):
            assert detect.tolist() == [rec[g].n_nonzero / rec[g].n_cells for g in ids]
            assert r2.tolist() == [rec[g].r2_t for g in ids]
        assert (lin.med_detect_tf, lin.med_r2_tf) == (statistics.median(lin.tf_detect), statistics.median(lin.tf_r2))
        assert (lin.med_detect_tgt, lin.med_r2_tgt) == (statistics.median(lin.target_detect),
                                                        statistics.median(lin.target_r2))
        assert (lin.r_tf, lin.r_tgt) == (lin.med_r2_tf, lin.med_r2_tgt)
        q_tf = statistics.fmean(pass_probability(p, r) for p, r in zip(lin.tf_detect, lin.tf_r2))
        q_tgt = statistics.fmean(pass_probability(p, r) for p, r in zip(lin.target_detect, lin.target_r2))
        assert math.isclose(lin.q_tf, q_tf, rel_tol=1e-12) and math.isclose(lin.q_tgt, q_tgt, rel_tol=1e-12)
        assert lin.q_pass == lin.q_tf * lin.q_tgt and 0.5 < lin.q_pass < 1


def test_synthetic_inputs_have_the_structure_of_the_real_ones(syn, frames):
    assert I.synthetic() is syn and syn.names == I.LINEAGES and len(syn) == 3      # cached; arrays are read-only
    again = I.synthetic_frames()
    for key in ("cells", "gene_temporal", "gene_split"):
        assert all(frames[key][lin].equals(again[key][lin]) for lin in I.LINEAGES)
    b = syn["B_plasma"]
    assert b.gap_flag and b.gap > 0.25 and b.donor_rule_pass and b.D_L == 10 and b.n_target >= 100
    assert b.gap_dpt[0] < 0.45 < 0.65 < b.gap_dpt[1] and 0 < b.gap_u[1] - b.gap_u[0] < 0.01     # the sparse window
    assert not syn["mono_macro"].gap_flag and not syn["mono_macro"].donor_rule_pass and syn["AT2_AT1"].D_L == 4
    assert b.donors[:3] == ("S1", "S10", "S2") and b.n_mimic == 800 and b.dataset == "immune"
    with pytest.raises(KeyError):
        syn["B_cell"]
    for lin in syn:
        assert isinstance(lin, I.Lineage) and lin.N_d.sum() == lin.N_L and 200 < lin.N_L < 5000
        for name in ("cell_u", "cell_dpt", "cell_lib", "N_d", "tf_r2", "e2_tf"):
            with pytest.raises(ValueError):
                getattr(lin, name)[0] = 0
        assert lin.cell_u.min() > 0 and lin.cell_u.max() < 1 and lin.cell_dpt.min() == 0 and lin.cell_dpt.max() == 1
        assert np.array_equal(lin.dpt_quantile(lin.cell_u), lin.cell_dpt)             # tied cells share u and dpt
        assert len(np.unique(lin.cell_dpt)) < lin.N_L                                 # there are ties
        for k in range(lin.D_L):
            cells = lin.donor_cells(k)
            assert len(cells) == lin.N_d[k] and (lin.cell_donor[cells] == k).all() and (np.diff(cells) > 0).all()
        assert (lin.tf_detect >= 0.1).all() and (lin.tf_r2 >= 0.01).all() and (lin.target_r2 >= 0.01).all()
        assert lin.tf_r2.min() == 0.01 and (lin.extra_r2 < 0).any()                    # the bound itself is screened
        assert len(set(zip(lin.e2_tf.tolist(), lin.e2_target.tolist()))) == lin.J_L > 300
        assert len(np.unique(lin.e2_target)) == lin.n_target and set(lin.tf_ids) & set(lin.target_ids)
        assert not lin.equals(lin.scalars()) and lin.scalars().equals(lin.scalars())
        assert not hasattr(lin.scalars(), "cell_u")
    one = I.synthetic(seed=1, lineages=("mono_macro",), n_donors=(5,), cells_per_donor=150)
    assert one.names == ("mono_macro",) and one["mono_macro"].D_L == 5 and one["mono_macro"].N_L < 1500
    assert not one["mono_macro"].equals(syn["mono_macro"])


def test_build_reads_the_tables_of_a_folder(syn, folder):
    assert I.sources().pinned and not folder.pinned and I.sources().out == common.OUT
    built = I.build(folder)
    assert built.names == I.LINEAGES
    for lin, ref in zip(built, syn):
        assert dataclasses.replace(lin, sources=ref.sources).equals(ref)
        assert tuple(r for r, _, _ in lin.sources) == I.ROLES
        want = {"lineages": ("{TABLES}/design_lineages.csv", folder.tables / "design_lineages.csv"),
                "libraries": ("{TABLES}/design_libraries.csv", folder.tables / "design_libraries.csv"),
                "genes": (f"{{OUT}}/marginals/{lin.dataset}/dataset_genes.parquet",
                          folder.out / "marginals" / lin.dataset / "dataset_genes.parquet")}
        for role, name in I.LINEAGE_FILES.items():
            want[role] = (f"{{OUT}}/pseudotime/{lin.lineage}/{name}", folder.out / "pseudotime" / lin.lineage / name)
        for role, listed, sha in lin.sources[:-1]:
            assert (listed, sha) == (want[role][0], hashlib.sha256(want[role][1].read_bytes()).hexdigest())
        assert lin.sources[-1] == ("reference", "supplied reference pairs", "")
    assert set(I.LINEAGE_FILES.values()) == {"cells.parquet", "gene_temporal.parquet", "gene_split.csv"}
    only = I.build(folder, lineages=("AT2_AT1",))
    assert only.names == ("AT2_AT1",) and only["AT2_AT1"].equals(built["AT2_AT1"])
    # a gene split or a cells table of another run does not fit the design table
    bad = folder.out / "pseudotime" / "mono_macro" / "gene_split.csv"
    kept = bad.read_bytes()
    try:
        split = pd.read_csv(bad)
        split.loc[split["set"] == "O", "set"] = ["O2"] + ["O"] * (int((split["set"] == "O").sum()) - 1)
        split.to_csv(bad, index=False)
        with pytest.raises(ValueError, match="mono_macro"):
            I.build(folder, lineages=("mono_macro",))
    finally:
        bad.write_bytes(kept)


# ----------------------------------------------------------------------------- the table
def test_table_round_trip_is_exact(syn, folder, tmp_path):
    t = I.rows(syn)
    assert tuple(t.columns) == I.COLUMNS and (t.dtypes == object).all()
    assert t.groupby("lineage", sort=False).size().to_dict() == {s.lineage: 31 + 4 + 2 * s.D_L for s in syn}
    assert list(dict.fromkeys(t["quantity"])) == list(I.QUANTITIES)
    b = t[t["lineage"] == "B_plasma"].set_index(["quantity", "index"])["value"]
    lin = syn["B_plasma"]
    assert b[("N_L", "")] == str(lin.N_L) and b[("L_med", "")] == repr(lin.L_med) and b[("gap_flag", "")] == "True"
    assert b[("q_root", lin.root_state)] == repr(lin.q_root) and b[("gap_u", "hi")] == repr(lin.gap_u[1])
    assert [int(b[("N_d", d)]) for d in lin.donors] == lin.N_d.tolist()
    assert [int(b[("n_mimic_d", d)]) for d in lin.donors] == slow_allocation(lin.N_d.tolist(), 800)
    assert float(b[("q_pass", "")]) == lin.q_tf * lin.q_tgt
    path = I.write(syn, tmp_path / "sub" / I.TABLE_NAME)
    back = I.read(path)
    assert back.equals(syn.scalars()) and not back.equals(syn) and type(back["B_plasma"]) is I.Scalars
    assert I.rows(back).equals(t) and back["mono_macro"].allocation(500).sum() == 500
    first = path.read_bytes()
    assert I.write(back, path).read_bytes() == first and b"\r" not in first and not list(path.parent.glob("*.tmp"))
    # the table of a build names its files and their hashes; the values are those of the synthetic inputs
    built = I.rows(I.build(folder))
    assert built[["lineage", "quantity", "index", "value", "derivation"]].equals(
        t[["lineage", "quantity", "index", "value", "derivation"]])
    row = built[(built["lineage"] == "AT2_AT1") & (built["quantity"] == "J_L")].iloc[0]
    assert row["source"] == ("{OUT}/pseudotime/AT2_AT1/gene_temporal.parquet; {OUT}/marginals/lung/"
                             "dataset_genes.parquet; supplied reference pairs")
    assert [len(h) for h in row["sha256"].split("; ")] == [64, 64, 0]
    assert I.read(I.write(I.build(folder), tmp_path / "built.csv")).equals(I.build(folder).scalars())
    # edits are not read
    lines = first.decode().splitlines()
    k = next(i for i, x in enumerate(lines) if x.startswith("mono_macro,n_mimic_d,S3,"))
    edits = (lines[:k] + lines[k + 1:],                                            # a row dropped
             lines[:k] + [lines[k + 1], lines[k]] + lines[k + 2:],                 # two rows exchanged
             lines[:k] + [lines[k].replace(",S3,", ",S3,1", 1)] + lines[k + 1:],   # a derived value changed
             [x for x in lines if not x.startswith("AT2_AT1,q_tgt,")],             # a quantity missing
             [lines[0].replace("index", "donor")] + lines[1:])                     # a column renamed
    for edited in edits:
        p = tmp_path / "edited.csv"
        p.write_text("\n".join(edited) + "\n")
        with pytest.raises(ValueError):
            I.read(p)


# ----------------------------------------------------------------------------- the committed design tables
def test_committed_design_values_are_the_s1_values_of_the_keys():
    from sagmb.leadlag import pseudotime as ptime
    assert I.STRATUM == ptime.primary_stratum() and I.FLAT_R2 == SCREEN["r2_t_min"]
    assert I.LINEAGES == tuple(PRESPECIFIED["leadlag"]["lineages"]) == ("B_plasma", "mono_macro", "AT2_AT1")
    lineages = pd.read_csv(common.TABLES / "design_lineages.csv")
    libraries = pd.read_csv(common.TABLES / "design_libraries.csv")
    v = {lin: I.design_values(lineages, libraries, lin) for lin in I.LINEAGES}

    def printed(name: str, form) -> str:
        return " / ".join(form(v[lin][name]) for lin in I.LINEAGES)

    key = SIM["leadlag_inputs"]
    assert f"N_L = {printed('N_L', '{:,}'.format)} lineage cells" in key
    assert printed("N_L", str) == "31779 / 18641 / 2794"
    assert f"D_L = {printed('D_L', str)} donors" in key and printed("D_L", str) == "16 / 12 / 4"
    assert f"D_Kish = {printed('D_kish', lambda x: half_up(x, '0.01'))}," in key
    assert printed("D_kish", lambda x: half_up(x, "0.01")) == "8.07 / 7.61 / 3.75"
    assert f"n_O = {printed('n_O', '{:,}'.format)} (B_plasma" in key and printed("n_O", str) == "3052 / 3050 / 3270"
    assert f"rho_lib = {half_up(v['B_plasma']['rho_lib'], '0.001')} (B_plasma" in key
    assert half_up(v["B_plasma"]["rho_lib"], "0.001") == "0.365" and v["B_plasma"]["rho_lib"] == 0.364802
    shares = "; ".join(f"{lin} {half_up(v[lin]['q_root'], '0.001')} / {half_up(v[lin]['q_term'], '0.001')}"
                       for lin in I.LINEAGES)
    assert shares == "B_plasma 0.597 / 0.403; mono_macro 0.389 / 0.431; AT2_AT1 0.716 / 0.284"
    assert f"({shares})" in SIM["leadlag_root"]
    assert [v[lin]["dataset"] for lin in I.LINEAGES] == ["immune", "immune", "lung"]
    b = v["B_plasma"]
    assert (b["root_state"], b["terminal_state"]) == ("B cell", "plasma cell")
    assert f"gap statistic {half_up(b['gap'], '0.001')}, flagged" in SIM["leadlag_mimic"] and b["gap_flag"]
    assert half_up(b["gap"], "0.001") == "0.215" and not v["mono_macro"]["gap_flag"] and not v["AT2_AT1"]["gap_flag"]
    ofat = f"from {half_up(b['f_nonlib_root'], '0.001')} to {half_up(b['f_nonlib_term'], '0.001')}, the"
    assert ofat == "from 0.369 to 0.581, the" and ofat in SIM["leadlag_ofat"]
    assert "rho_lib = 0.365, B_plasma's libsize_placebo_spearman" in SIM["leadlag_ofat"]
    rule = [(v[lin]["n_donors_rule"], v[lin]["D_L"], v[lin]["donor_rule_pass"]) for lin in I.LINEAGES]
    assert rule == [(11, 16, True), (6, 12, False), (2, 4, False)]
    assert ("B_plasma passes leadlag.donor_rule (11 of 16 donors), mono_macro (6 of 12) and AT2_AT1 (2 of 4) are "
            "under M7c") in SIM["leadlag_mimic"]
    spearman = printed("plasmode_spearman", lambda x: half_up(x, "0.001"))
    assert spearman == "0.858 / 0.931 / 0.247" and f"plasmode_spearman ({spearman} for" in SIM["leadlag_plasmode"]
    sizes = {lin: I.mimic_cells(v[lin]["N_L"]) for lin in I.LINEAGES}
    assert sizes == {"B_plasma": 7900, "mono_macro": 4700, "AT2_AT1": 700}
    assert ("n = 7,900 for B_plasma (N_L = 31,779) and 4,700 for mono_macro (N_L = 18,641)") in SIM["leadlag_mimic"]


# ----------------------------------------------------------------------------- the pinned lineage files (-m data)
@pytest.fixture(scope="module")
def real():
    from sagmb.data import inputs as reference_inputs
    from sagmb.data import pinning
    need = [common.OUT / "pseudotime" / lin / name for lin in I.LINEAGES for name in I.LINEAGE_FILES.values()]
    need += [common.OUT / "marginals" / d / "dataset_genes.parquet" for d in ("immune", "lung")]
    need += [common.INPUTS / reference_inputs.read_manifest()["references"]["collectri"]["file"], pinning.table_path()]
    if not all(p.exists() for p in need):
        pytest.skip("a stored lineage file, a gene table, the reference table or the pin table is absent")
    return I.build()


@pytest.mark.data
def test_real_inputs_have_the_s1_values_of_the_keys(real, tmp_path):
    key = SIM["leadlag_inputs"]
    got = {name: [getattr(real[lin], name) for lin in I.LINEAGES] for name in ("N_L", "D_L", "n_O", "n_mimic")}
    assert got == {"N_L": [31779, 18641, 2794], "D_L": [16, 12, 4], "n_O": [3052, 3050, 3270],
                   "n_mimic": [7900, 4700, 700]}
    assert "N_L = 31,779 / 18,641 / 2,794 lineage cells with a finite DPT, D_L = 16 / 12 / 4 donors" in key
    assert "D_Kish = 8.07 / 7.61 / 3.75, n_O = 3,052 / 3,050 / 3,270" in key
    assert [half_up(real[lin].D_kish, "0.01") for lin in I.LINEAGES] == ["8.07", "7.61", "3.75"]
    assert [(half_up(s.q_root, "0.001"), half_up(s.q_term, "0.001")) for s in real] == [
        ("0.597", "0.403"), ("0.389", "0.431"), ("0.716", "0.284")]
    b = real["B_plasma"]
    assert half_up(b.rho_lib, "0.001") == "0.365" and half_up(b.gap, "0.001") == "0.215" and b.gap_flag
    assert (half_up(b.f_nonlib_root, "0.001"), half_up(b.f_nonlib_term, "0.001")) == ("0.369", "0.581")
    assert [(s.n_donors_rule, s.donor_rule_pass) for s in real] == [(11, True), (6, False), (2, False)]
    assert [half_up(s.plasmode_spearman, "0.001") for s in real] == ["0.858", "0.931", "0.247"]
    # the mimic designs: n = 7,900 and 4,700 over the 16 and 12 real donors by largest remainder
    for lin, n in (("B_plasma", 7900), ("mono_macro", 4700)):
        s = real[lin]
        alloc = s.allocation(s.n_mimic)
        assert alloc.sum() == n == s.n_mimic and alloc.tolist() == slow_allocation(s.N_d.tolist(), n)
        assert all(abs(Fraction(int(a)) - Fraction(int(w) * n, s.N_L)) < 1 for a, w in zip(alloc, s.N_d))
        assert alloc.min() >= 1 and list(s.donors) == sorted(s.donors) and len(s.donors) == s.D_L
    assert b.allocation(7900).tolist() == [308, 154, 1373, 21, 88, 119, 1005, 249, 997, 1293, 153, 1145, 11, 190,
                                           773, 21]
    assert b.donors[:3] == ("TSP1", "TSP10", "TSP14") and b.N_d.tolist()[:3] == [1238, 620, 5524]
    # the table of the real inputs
    path = I.write(real, tmp_path / I.TABLE_NAME)
    assert I.read(path).equals(real.scalars()) and len(I.rows(real)) == 3 * 35 + 2 * (16 + 12 + 4) == 169
    assert set(I.rows(real)["source"].str.split("; ").explode()) == {r[1] for s in real for r in s.sources}
    for s in real:                                                      # the values to report
        print(f"\n{s.lineage}: L_med {s.L_med!r} s_lib {s.s_lib!r} gap_u {s.gap_u} gap_dpt {s.gap_dpt}\n"
              f"  screened TFs {s.n_tf}, E2 targets {s.n_target}, E2 pairs J_L {s.J_L}, E_extra pool {s.n_extra} "
              f"({s.n_extra_flat} flat)\n  medians: detect_tf {s.med_detect_tf!r} r2_tf {s.med_r2_tf!r} "
              f"detect_tgt {s.med_detect_tgt!r} r2_tgt {s.med_r2_tgt!r}\n  q_TF {s.q_tf!r} q_tgt {s.q_tgt!r} "
              f"q_TF q_tgt {s.q_pass!r}; n_mimic {s.n_mimic}")


@pytest.mark.data
def test_real_inputs_by_other_routes(real):
    from scipy import stats

    from sagmb.data import marginals, pinning
    from sagmb.leadlag import pseudotime as ptime
    from sagmb.sim import design_thresholds
    design = pd.read_csv(common.TABLES / "design_lineages.csv").set_index("lineage")
    edges = pd.read_csv(common.TABLES / "design_edge_sets.csv")
    ref = marginals.reference_pairs()
    for s in real:
        row = design.loc[s.lineage]
        d = common.OUT / "pseudotime" / s.lineage
        cells = pd.read_parquet(pinning.pinned_path(d / "cells.parquet"))
        gt = pd.read_parquet(pinning.pinned_path(d / "gene_temporal.parquet"))
        split = pd.read_csv(pinning.pinned_path(d / "gene_split.csv"))
        dg = pd.read_parquet(pinning.pinned_path(common.OUT / "marginals" / s.dataset / "dataset_genes.parquet"))
        # cells: every lineage cell has a finite DPT; u is the quantile time; the design values follow
        assert len(cells) == s.N_L == row["n_cells"] and cells["finite"].all() and np.isfinite(cells["dpt"]).all()
        assert np.array_equal(cells["u"].to_numpy(), ptime.quantile_time(cells["dpt"].to_numpy()))
        assert np.array_equal(s.cell_u, cells["u"].to_numpy())
        assert np.array_equal(s.cell_lib, cells["lib_decontx_nondom"])
        assert s.dpt_max == 1.0 and np.array_equal(s.cell_dpt, cells["dpt"].to_numpy())
        assert [s.donors[k] for k in s.cell_donor] == cells["donor"].tolist()
        assert s.N_d.tolist() == [int((cells["donor"] == x).sum()) for x in s.donors]
        assert float(f"{ptime.kish_n(cells['donor']):.6g}") == s.D_kish
        assert float(f"{s.N_L ** 2 / int((s.N_d ** 2).sum()):.6g}") == s.D_kish
        assert s.q_root == cells["root_state"].mean() == (cells["state"] == s.root_state).mean()
        assert s.q_term == (cells["state"] == s.terminal_state).mean()
        assert float(f"{stats.spearmanr(s.cell_lib, s.cell_u)[0]:.6g}") == s.rho_lib
        logs = np.log(cells["lib_decontx_nondom"].to_numpy())
        assert math.isclose(s.L_med, math.exp(np.median(logs)), rel_tol=1e-13)
        assert math.isclose(s.s_lib, logs.std(ddof=1), rel_tol=1e-12)
        # the gap window: its statistic is the table's gap; its open interior holds fewer than 0.5% of the cells
        win = I.gap_window(s.cell_dpt)
        assert win.statistic == ptime.gap_statistic(cells["dpt"].to_numpy()) and float(f"{win.statistic:.6g}") == s.gap
        assert math.isclose(s.gap_dpt[1] - s.gap_dpt[0], win.statistic, rel_tol=1e-12)        # the DPT range is 1
        inside = int(((s.cell_u > s.gap_u[0]) & (s.cell_u < s.gap_u[1])).sum())
        assert inside == math.ceil(Fraction(1, 200) * s.N_L) - 1 and s.in_gap(s.cell_u).sum() == inside + 2
        assert math.isclose(s.gap_u[1] - s.gap_u[0], (inside + 1) / s.N_L, rel_tol=1e-9)
        assert np.array_equal(s.dpt_quantile(s.cell_u), s.cell_dpt)
        # genes: the split, the screen counts of the design table, the E_extra pool
        assert s.n_O == int((split["set"] == "O").sum()) and s.n_tf == row["n_tf_screen"]
        assert s.n_extra == row["n_E_extra"] == int((gt["set"] == "E_extra").sum())
        by_id = gt.set_index("ensembl_id")
        assert list(s.extra_ids) == sorted(gt.loc[gt["set"] == "E_extra", "ensembl_id"])
        assert np.array_equal(s.extra_detect, by_id.loc[list(s.extra_ids), "detect_frac"])
        assert np.array_equal(s.extra_r2, by_id.loc[list(s.extra_ids), "r2_t"]) and s.extra_detect.min() >= 0.01
        assert s.n_extra_flat == int((s.extra_r2 < 0.01).sum())
        # E2 and the shares: by plain loops, and by the function of the design-threshold checks
        direct = direct_gene_sets(gt, dg, ref)
        assert len(direct["screened"]) == row["n_E_screen"]
        assert list(s.tf_ids) == direct["tfs"] and list(s.target_ids) == direct["targets"]
        assert [(s.tf_ids[i], s.target_ids[j]) for i, j in zip(s.e2_tf, s.e2_target)] == direct["pairs"]
        assert np.array_equal(s.tf_r2, by_id.loc[list(s.tf_ids), "r2_t"])
        assert np.array_equal(s.target_detect, by_id.loc[list(s.target_ids), "detect_frac"])
        shares = design_thresholds.screen_pass_shares(gt, dg, ref)
        assert (s.q_tf, s.q_tgt, s.J_L, s.n_tf, s.n_target) == (
            shares["q_tf"], shares["q_tgt"], shares["n_e2_pairs"], shares["n_screened_tfs"], shares["n_e2_targets"])
        assert len(np.unique(s.e2_tf)) == shares["n_e2_tfs"]
        q_tf = statistics.fmean(pass_probability(p, r) for p, r in zip(s.tf_detect, s.tf_r2))
        q_tgt = statistics.fmean(pass_probability(p, r) for p, r in zip(s.target_detect, s.target_r2))
        assert math.isclose(s.q_tf, q_tf, rel_tol=1e-12) and math.isclose(s.q_tgt, q_tgt, rel_tol=1e-12)
        assert s.med_r2_tf == np.median(by_id.loc[direct["tfs"], "r2_t"])
        assert s.med_detect_tgt == np.median(by_id.loc[direct["targets"], "detect_frac"])
        listed = edges[(edges["edge_set"] == "E2 lineage detection") & (edges["lineage"] == s.lineage)
                       & np.isclose(edges["detection_threshold"], 0.1)]
        assert listed["n_pairs"].tolist() == [shares["n_eref_pairs_detected"]] and s.J_L < listed["n_pairs"].iloc[0]
    assert [s.J_L for s in real] == [6156, 8018, 10479] and [s.n_tf for s in real] == [405, 422, 596]
