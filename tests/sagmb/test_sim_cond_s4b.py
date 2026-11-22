"""Tests of S4b, multiplicity at application scale (``sagmb.sim.cond.s4b``).

A small incidence is written by hand (3 TFs, 4 targets, 12 edges, 6 donors, 3 states, one or two tissues per
donor-state, some units with two label blocks); nothing of the real design is read.

* the kappa of a label block: the nearest D-var cell by n, then by detection, ties to the smaller ratio; kappa_r
  and the variance terms of a unit against loops over the blocks;
* the estimated variance against the formula of the key, with its floor;
* the unit values: the donor-state values of a replicate rebuilt from the same streams by loops over edges,
  states, donors and units (which edges share which draws), and the variance shares on one large draw;
* the truth cells: numbers of shifted edges (half-up rounding, the counts that the key and the register state),
  disjoint edge draws, one eligible state per shifted edge, the contrasts;
* V_r, D_r and FDP_r, the stage-1 and point-null counts and the power counts on a hand-made example, with and
  without an edge whose analysis failed; the truth flag of a stage-1 selection over every eligible state of the
  edge (an edge whose only false contrast is not testable);
* the tables from hand-written records: FWER and realised FDR with their intervals, the companion table, the
  count rows of the rule, pooled power, an incomplete cell left out and named;
* ``prepare`` twice, and a replicate twice, give the same numbers.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_cond_s4b.py``
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from sagmb import common
from sagmb.cond import multiplicity as M
from sagmb.cond import stage2
from sagmb.cond import unit as U
from sagmb.sim import intervals, store, summary
from sagmb.sim.cond import calibrate as C
from sagmb.sim.cond import design as D
from sagmb.sim.cond import inputs as I
from sagmb.sim.cond import s4b

N_TF, N_TARGET, N_DONORS, N_STATES = 3, 4, 6, 3


def calibration() -> C.Calibration:
    return C.Calibration([C.row(f"pair.{name}.{gene}", v, "") for name, pair in
                          (("low", (0.19, 0.18)), ("median", (0.39, 0.36))) for gene, v in zip(C.GENES, pair)])


def varcal(step: float = 0.01) -> pd.DataFrame:
    """A D-var summary table: the scale-O ratio of the unfloored jackknife of the rho = 0 cells, and rows that the
    match must not read (another estimate, another scale, rho = 0.3)."""
    rows = []
    for i, cell in enumerate(D.cells("dvar")):
        for method, scale, ratio in ((s4b.KAPPA_ESTIMATE, "O", 1.0 + step * i), ("jackknife", "O", 9.0),
                                     (s4b.KAPPA_ESTIMATE, "L", 7.0)):
            rows.append({"scenario": "dvar", "cell_id": cell.cell_id, "method": method, "scale": scale,
                         "ratio": ratio})
    return pd.DataFrame(rows)


def make_incidence(seed: int = 1, j: int = 5) -> tuple[I.Incidence, dict]:
    """A hand-made incidence in the layout of ``inputs.s4b_incidence`` and the nested description it was built
    from: ``spec[edge][state]`` = list of units, each ``(unit, donor, donor_state, [blocks])``."""
    rng = np.random.default_rng(seed)
    b = []
    for s in range(N_STATES):
        for d in range(N_DONORS):
            for t in range(1 + (d + s) % 2):
                for _ in range(1 + ((3 * d + s + t) % 5 == 0)):
                    b.append((s, d, t, int(rng.integers(50, 400)), int(rng.integers(60, 900))))
    b = pd.DataFrame(b, columns=["state", "donor", "tissue", "n_in_cap", "n_qc"])
    unit = pd.factorize(pd.MultiIndex.from_frame(b[["state", "donor", "tissue"]]), sort=True)[0]
    ds = pd.factorize(pd.MultiIndex.from_frame(b[["state", "donor"]]), sort=True)[0]
    bd = I.BlockDesign(dataset="immune", block=np.arange(len(b)), block_id=np.array([f"b{i}" for i in b.index], object),
                       donor=b["donor"].to_numpy(np.int32), tissue=b["tissue"].to_numpy(np.int32),
                       state=b["state"].to_numpy(np.int32), unit=unit.astype(np.int32),
                       donor_state=ds.astype(np.int32), n_in_cap=b["n_in_cap"].to_numpy(np.int64),
                       n_qc=b["n_qc"].to_numpy(np.int64), donors=tuple(f"D{d}" for d in range(N_DONORS)),
                       tissues=("T0", "T1"), states=("X", "Y", "Z"), position=np.arange(len(b)))
    d_tf, d_tg = rng.uniform(0.05, 0.95, (len(b), N_TF)), rng.uniform(0.05, 0.95, (len(b), N_TARGET))
    a = {k: [] for k in ("edge_tf", "edge_target", "es_n", "es_state", "es_donors", "row_n", "row_unit", "row_donor",
                         "row_ds", "row_v0", "blk_n_row", "blk_block", "blk_n", "blk_n_qc", "blk_w", "blk_d_tf",
                         "blk_d_tg")}
    spec = []
    for e in range(N_TF * N_TARGET):
        tf, tg = divmod(e, N_TARGET)
        states = [0, 1, 2] if e % 3 else [e % 2, 2]                 # K_e = 3, or 2 for every third edge
        a["edge_tf"].append(tf), a["edge_target"].append(tg), a["es_n"].append(len(states))
        spec.append({})
        for s in states:
            keep = b.index[(b["state"] == s) & ~((b["donor"] == e % N_DONORS) & (s == states[0]))]
            a["es_state"].append(s), a["es_donors"].append(b.loc[keep, "donor"].nunique())
            units = sorted(set(unit[keep]))
            a["row_n"].append(len(units))
            spec[e][s] = []
            for u in units:
                ub = [i for i in keep if unit[i] == u]
                w = b.loc[ub, "n_qc"].to_numpy(float) / b.loc[ub, "n_qc"].sum()
                n = b.loc[ub, "n_in_cap"].to_numpy(float)
                a["row_unit"].append(u), a["row_donor"].append(b.loc[ub[0], "donor"]), a["row_ds"].append(ds[ub[0]])
                a["row_v0"].append(float(np.sum(w ** 2 / (n - 3)))), a["blk_n_row"].append(len(ub))
                for name, values in (("blk_block", ub), ("blk_n", n), ("blk_n_qc", b.loc[ub, "n_qc"]), ("blk_w", w),
                                     ("blk_d_tf", d_tf[ub, tf]), ("blk_d_tg", d_tg[ub, tg])):
                    a[name] += list(values)
                spec[e][s].append((u, int(b.loc[ub[0], "donor"]), int(ds[ub[0]]), ub))
    arr = {k: np.array(v) for k, v in a.items()}
    inc = I.Incidence(
        j=j, blocks=bd, edge=np.arange(len(spec)), tf=np.array([f"TF{x}" for x in arr["edge_tf"]], object),
        target=np.array([f"G{x}" for x in arr["edge_target"]], object), edge_tf=arr["edge_tf"].astype(np.int32),
        edge_target=arr["edge_target"].astype(np.int32), n_tf=N_TF, n_target=N_TARGET, es_ptr=I._ptr(arr["es_n"]),
        es_state=arr["es_state"].astype(np.int32), es_donors=arr["es_donors"].astype(np.int32),
        row_ptr=I._ptr(arr["row_n"]), row_unit=arr["row_unit"].astype(np.int32),
        row_donor=arr["row_donor"].astype(np.int32), row_donor_state=arr["row_ds"].astype(np.int32),
        row_v0=arr["row_v0"], blk_ptr=I._ptr(arr["blk_n_row"]), blk_block=arr["blk_block"].astype(np.int32),
        blk_n=arr["blk_n"].astype(np.int32), blk_n_qc=arr["blk_n_qc"].astype(np.int32), blk_w=arr["blk_w"],
        blk_d_tf=arr["blk_d_tf"], blk_d_target=arr["blk_d_tg"])
    return inc, {"spec": spec, "blocks": b, "d_tf": d_tf, "d_tg": d_tg}


@pytest.fixture(scope="module")
def made():
    inc, how = make_incidence()
    cells = s4b.kappa_cells(varcal(), calibration())
    return {"inc": inc, "ctx": s4b.build(inc, cells), "cells": cells} | how


def small(cell, n: int):
    return dataclasses.replace(cell, R=n, rows=tuple(dataclasses.replace(x, n=min(n, x.n)) for x in cell.rows))


# ----------------------------------------------------------------------------- kappa and the variance terms
def test_kappa_cells_are_the_rho_zero_ratios_of_the_unfloored_jackknife():
    cells = s4b.kappa_cells(varcal(), calibration())
    assert len(cells) == 28 and sorted(set(cells["n"])) == [50, 100, 200, 500]
    by = cells.set_index("cell_id")
    assert by.loc["n=50,pair=0.05_0.5,rho=0", ["d_a", "d_b"]].tolist() == [0.05, 0.5]
    assert by.loc["n=200,pair=low,rho=0", ["d_a", "d_b"]].tolist() == [0.19, 0.18]
    assert by.loc["n=500,pair=median,rho=0", ["d_a", "d_b"]].tolist() == [0.39, 0.36]
    first = [c.cell_id for c in D.cells("dvar")].index("n=50,pair=0.05_0.05,rho=0")
    assert by.loc["n=50,pair=0.05_0.05,rho=0", "ratio"] == pytest.approx(1.0 + 0.01 * first)
    with pytest.raises(ValueError):
        s4b.kappa_cells(varcal().query("cell_id != 'n=100,pair=low,rho=0'"), calibration())


def test_block_kappa_takes_the_nearest_cell_then_the_smaller_ratio():
    cells = pd.DataFrame({"n": [50, 50, 50, 200, 200, 200], "d_a": [0.1, 0.5, 0.3, 0.1, 0.5, 0.9],
                          "d_b": [0.1, 0.5, 0.3, 0.1, 0.5, 0.1], "ratio": [1.1, 1.2, 0.7, 1.4, 1.5, 1.6]})
    # 99 cells is nearer to 50 in log n (sqrt(50 x 200) = 100); 101 is nearer to 200
    got = s4b.block_kappa([99, 101, 60, 60, 400, 400], [0.12, 0.12, 0.45, 0.2, 0.3, 0.8],
                          [0.4, 0.4, 0.5, 0.2, 0.3, 0.3], cells)
    # block 0: max(|.1-.12|, |.1-.4|) = .3, (.38, .1) -> .38, (.18, .1) -> .18: the third cell
    # block 3: (0.2, 0.2) is at 0.1 from the first and from the third cell: a tie, the smaller ratio 0.7
    # block 4: among n = 200, (0.3, 0.3) is at 0.2 from the first two cells: the smaller ratio 1.4
    assert got.tolist() == [0.7, 1.4, 1.2, 0.7, 1.4, 1.6]
    assert s4b.block_kappa(np.array([99.0] * 5), [0.12] * 5, [0.4] * 5, cells, chunk=2).tolist() == [0.7] * 5


def test_unit_terms_and_kappa_r_equal_loops_over_the_blocks(made):
    inc, ctx, cells, b = made["inc"], made["ctx"], made["cells"], made["blocks"]
    r = 0
    for e, by_state in enumerate(made["spec"]):
        tf, tg = divmod(e, N_TARGET)
        for s, units in by_state.items():
            for _, _, _, ub in units:
                w = b.loc[ub, "n_qc"].to_numpy(float) / b.loc[ub, "n_qc"].sum()
                n = b.loc[ub, "n_in_cap"].to_numpy(float)
                kappa = [float(s4b.block_kappa([n[i]], [made["d_tf"][ub[i], tf]], [made["d_tg"][ub[i], tg]], cells)[0])
                         for i in range(len(ub))]
                v0 = float(np.sum(w ** 2 / (n - 3)))
                kappa_r = float(np.sum(w ** 2 * np.array(kappa) / (n - 3))) / v0
                assert ctx.row_v0[r] == pytest.approx(v0, rel=1e-12) == pytest.approx(inc.row_v0[r], rel=1e-12)
                assert ctx.kappa_row[r] == pytest.approx(kappa_r, rel=1e-12)
                assert ctx.row_sd[r] ** 2 == pytest.approx(1.06 * v0, rel=1e-12)                # v_r
                assert ctx.row_kv[r] == pytest.approx(kappa_r * 1.06 * v0 / 19, rel=1e-12)
                r += 1
    assert r == len(ctx.row_v0) and s4b.CHI_DF == 19 and s4b.FIELLER == 1.06


def test_estimated_variance_is_the_formula_of_the_key_with_its_floor():
    v0 = np.array([0.004, 0.004, 0.01])
    kappa, x = np.array([1.2, 1.2, 1.1]), np.array([30.0, 5.0, 19.0])
    got = s4b.variance_estimate(v0, kappa * 1.06 * v0 / 19, x)
    want = [max(a, k * 1.06 * a * c / 19) for a, k, c in zip(v0, kappa, x)]
    assert got == pytest.approx(want, rel=1e-14)
    assert got[1] == v0[1]                              # 1.2 x 1.06 x 5 / 19 < 1: the floor sum w^2 / (n - 3)
    assert got[0] > v0[0] and got[2] == pytest.approx(1.1 * 1.06 * 0.01)       # at X = 19: kappa_r v_r
    assert s4b.variance_estimate(v0, 0.9 * 1.06 * v0 / 19, x)[2] == v0[2]       # kappa 0.9: 0.954 v0, the floor


# ----------------------------------------------------------------------------- unit values
def test_donor_state_values_of_a_replicate_equal_loops_on_the_same_streams(made):
    """zeta_r = mu_ek + b_ej + u_ejk + eps_r with the draws shared as the key states, the estimated variance from
    the stream .vhat, and the donor-state value by ``unit.donor_state_value``."""
    inc, ctx, spec = made["inc"], made["ctx"], made["spec"]
    cell, r = D.cell("s4b", "T2"), 3
    truth = s4b.draw_truth(cell, r, ctx)
    zeta, v = s4b.draw_values(cell, r, ctx, truth.mu)
    n_units, n_ds = inc.blocks.n_units, inc.blocks.n_donor_states
    rng = common.rng("sim.cond.s4b.T2.rep0003")
    n_rows = len(inc.row_unit)
    pairs = sorted({(e, d) for e, by in enumerate(spec) for units in by.values() for _, d, _, _ in units})
    F, G, E = (rng.standard_normal(n).reshape(shape) for n, shape in
               ((N_TF * n_units, (N_TF, n_units)), (N_TARGET * n_units, (N_TARGET, n_units)), (n_rows, (n_rows,))))
    F1, G1 = rng.standard_normal(N_TF * n_ds).reshape(N_TF, n_ds), rng.standard_normal(N_TARGET * n_ds).reshape(
        N_TARGET, n_ds)
    E1 = rng.standard_normal(len(zeta))
    F2, G2 = rng.standard_normal(N_TF * N_DONORS).reshape(N_TF, N_DONORS), rng.standard_normal(
        N_TARGET * N_DONORS).reshape(N_TARGET, N_DONORS)
    E2 = dict(zip(pairs, rng.standard_normal(len(pairs))))
    X = common.rng("sim.cond.s4b.T2.rep0003.vhat").chisquare(19, n_rows)
    a, c, half = math.sqrt(0.3), math.sqrt(0.4), 0.05 / math.sqrt(2)
    row = out = es = 0
    for e, by_state in enumerate(spec):
        tf, tg = divmod(e, N_TARGET)
        for s, units in by_state.items():
            for d in sorted({u[1] for u in units}):
                mine = [u for u in units if u[1] == d]
                zs, vs = [], []
                for u, _, code, _ in mine:
                    v_r = 1.06 * inc.row_v0[row]
                    eps = math.sqrt(v_r) * (a * F[tf, u] + a * G[tg, u] + c * E[row])
                    u_ejk = half * (a * F1[tf, code] + a * G1[tg, code] + c * E1[out])
                    b_ej = half * (a * F2[tf, d] + a * G2[tg, d] + c * E2[(e, d)])
                    zs.append(truth.mu[es] + b_ej + u_ejk + eps)
                    vs.append(max(inc.row_v0[row], ctx.kappa_row[row] * v_r * X[row] / 19))
                    row += 1
                want = U.donor_state_value(np.array(zs), np.array(vs))
                assert (zeta[out], v[out]) == pytest.approx(want, rel=1e-11, abs=1e-13)
                assert (ctx.ds_state[out], ctx.ds_donor[out], ctx.ds_t[out]) == (s, d, len(mine))
                out += 1
            es += 1
    assert out == len(zeta) == ctx.n_rows and row == n_rows
    assert ctx.edge_ptr.tolist() == np.concatenate(([0], np.cumsum(
        [sum(len({u[1] for u in units}) for units in by.values()) for by in spec]))).tolist()


def test_dependence_structure_has_the_stated_shares_on_one_large_draw():
    """Entries of one TF (or one target) in one column share the F (G) draw: correlation 0.3; nothing is shared
    between columns; the three shares sum to a unit variance."""
    n_tf, n_target, n_cols = 30, 40, 500
    tf, tg, col = (x.ravel() for x in np.meshgrid(np.arange(n_tf), np.arange(n_target), np.arange(n_cols),
                                                  indexing="ij"))
    f, g, e = s4b.structure(np.random.default_rng(5), n_tf, n_target, n_cols, tf * n_cols + col, tg * n_cols + col,
                            parts=True)
    shape = (n_tf, n_target, n_cols)
    assert np.ptp(f.reshape(shape), axis=1).max() == 0 and np.ptp(g.reshape(shape), axis=0).max() == 0
    assert len(np.unique(e)) == e.size and len(np.unique(f)) == n_tf * n_cols and len(np.unique(g)) == n_target * n_cols
    x = s4b.structure(np.random.default_rng(5), n_tf, n_target, n_cols, tf * n_cols + col, tg * n_cols + col)
    assert x == pytest.approx(math.sqrt(0.3) * f + math.sqrt(0.3) * g + math.sqrt(0.4) * e, abs=1e-12)
    x = x.reshape(shape)
    assert x.var() == pytest.approx(1.0, abs=0.02)

    def corr(u, w):
        return float(np.corrcoef(u.ravel(), w.ravel())[0, 1])

    assert corr(x[:, 0], x[:, 1]) == pytest.approx(0.3, abs=0.02)          # same TF and column, two targets
    assert corr(x[0], x[1]) == pytest.approx(0.3, abs=0.02)                # same target and column, two TFs
    assert corr(x[0, 0], x[1, 1]) == pytest.approx(0.0, abs=0.03)          # same column, nothing else shared
    assert corr(x[:, :, 0], x[:, :, 1]) == pytest.approx(0.0, abs=0.03)    # same edge, two columns


# ----------------------------------------------------------------------------- truths
def test_numbers_of_shifted_edges_are_rounded_half_up():
    # the counts of sim.switch_register entry 3 at J* = 5, 8, 12 and 16
    for n, t2, t3 in ((12638, 632, 1264), (12597, 630, 1260), (11290, 565, 1129), (6222, 311, 622)):
        assert s4b.shifted_counts("T2", n)[1] == t2 and s4b.shifted_counts("T3", n)[1] == t3
    assert s4b.shifted_counts("T1", 12638) == (2528, 0) and s4b.shifted_counts("T0", 12638) == (0, 0)
    assert s4b.shifted_counts("T2", 10) == (2, 1) and s4b.shifted_counts("T3", 30) == (6, 3)     # 0.5 -> 1
    assert s4b.shifted_counts("T1", 12) == (2, 0) and s4b.shifted_counts("T1", 13) == (3, 0)     # 2.4, 2.6
    with pytest.raises(ValueError):
        s4b.shifted_counts("T4", 10)
    assert s4b.delta_classes() == pytest.approx((0.15, 0.2, 0.3))
    assert [s4b.all_null(c, f) for c in ("T0", "T1", "T2") for f in s4b.FAMILIES] == \
        [True, True, True, True, True, False, False, False, False]


@pytest.mark.parametrize("name", ["T0", "T1", "T2", "T3"])
def test_truth_cells_have_the_stated_numbers_and_disjoint_edges(made, name):
    ctx, spec = made["ctx"], made["spec"]
    cell = D.cell("s4b", name)
    n_sub, n_large = {"T0": (0, 0), "T1": (2, 0), "T2": (2, 1), "T3": (2, 1)}[name]      # 12 edges: 2.4, 0.6, 1.2
    seen = set()
    for r in range(6):
        t = s4b.draw_truth(cell, r, ctx)
        shifted = np.flatnonzero(t.shift)
        assert len(shifted) == n_sub + n_large == len(np.flatnonzero(t.mu))               # one state per edge
        assert sorted(np.round(t.shift[shifted], 12))[:n_sub] == [0.05] * n_sub
        assert all(x in (0.2, 0.3) for x in sorted(t.shift[shifted])[n_sub:])
        for e in shifted:
            es = t.shift_es[e]
            assert ctx.es_ptr[e] <= es < ctx.es_ptr[e + 1] and abs(t.mu[es]) == t.shift[e]
        assert np.all(t.shift_es[t.shift == 0] == -1)
        for e, by in enumerate(spec):                                                     # the contrasts, by loops
            mu = t.mu[ctx.es_ptr[e]:ctx.es_ptr[e + 1]]
            want = [mu[k] - (mu.sum() - mu[k]) / (len(by) - 1) for k in range(len(by))]
            assert t.delta[ctx.es_ptr[e]:ctx.es_ptr[e + 1]] == pytest.approx(want, abs=1e-15)
        seen.add(tuple(t.mu))
        again = s4b.draw_truth(cell, r, ctx)
        assert np.array_equal(again.mu, t.mu) and np.array_equal(again.shift_es, t.shift_es)
    assert len(seen) == (1 if name == "T0" else 6)                                        # drawn anew per replicate
    assert M.interval_null(s4b.draw_truth(D.cell("s4b", "T1"), 0, ctx).delta).all()       # T1: every one sub-margin


# ----------------------------------------------------------------------------- counts on a hand-made example
def bare_context(k, donors, j=5) -> s4b.Context:
    """A context that holds only what :func:`s4b.analyse` reads next to given fits."""
    es_ptr = I._ptr(k)
    bands = s4b.donor_bands(j)
    zero = np.zeros(0)
    return s4b.Context(
        j_star=j, n_edges=len(k), n_tf=1, n_target=1, n_units=1, n_donor_states=1, n_donors=1, es_ptr=es_ptr,
        es_edge=np.repeat(np.arange(len(k)), k), es_donors=np.array(donors), es_band=s4b.band_index(donors, bands),
        edge_k=np.array(k), bands=bands, row_ds=zero, row_f=zero, row_g=zero, row_sd=zero, row_v0=zero, row_kv=zero,
        ds_es=np.zeros(7), ds_f=zero, ds_g=zero, ds_ed=zero, ds_t=zero, ds_state=zero, ds_donor=zero, edge_ptr=zero,
        ed_f=zero, ed_g=zero, kappa=pd.DataFrame(), kappa_row=zero)


def hand_fits(k, p_treat, testable, p_omnibus, omnibus_testable, ok=None) -> stage2.ManyFits:
    n, e = sum(k), len(k)
    nan_s, nan_e = np.full(n, np.nan), np.full(e, np.nan)
    state_ptr = I._ptr(k)
    return stage2.ManyFits(
        ok=np.ones(e, dtype=bool) if ok is None else np.array(ok), status=np.zeros(e, np.int8), n_states=np.array(k),
        n_rows=np.zeros(e, np.int64), n_donors=np.zeros(e, np.int64), tau2=np.zeros(e), Q=nan_e, c_score=nan_e,
        F=nan_e, df1=np.array(k) - 1, df2=nan_e, p_omnibus=np.array(p_omnibus, float), eta=nan_e,
        omnibus_testable=np.array(omnibus_testable), state_ptr=state_ptr, edge=np.repeat(np.arange(e), k),
        state=np.concatenate([np.arange(x) for x in k]), rows=np.zeros(n, np.int64), mu=nan_s, delta=nan_s, se=nan_s,
        df=nan_s, t=nan_s, p=np.array(p_treat, float), lo=nan_s, hi=nan_s, p_treat=np.array(p_treat, float),
        testable=np.array(testable))


K = [2, 3, 3, 2, 3]
P_TREAT = [1e-6, 1e-6, 1e-4, 0.5, 0.9, 1e-3, 0.8, 0.5, 0.9, 0.9, 0.5, 0.5, 0.5]
TESTABLE = [True, True, True, True, True, True, True, False, True, True, False, False, False]
DONORS = [5, 9, 12, 12, 16, 6, 6, 6, 16, 16, 7, 7, 7]


def hand_truth(ctx) -> s4b.Truth:
    mu = np.zeros(13)
    mu[[0, 2, 8]] = 0.2, 0.3, 0.05                      # edge 0: 0.2; edge 1: 0.3 (the others at -0.15); edge 3: 0.05
    return s4b.Truth(mu, s4b.contrasts(mu, ctx.es_edge, ctx.edge_k), np.array([0.2, 0.3, 0, 0.05, 0]),
                     np.array([0, 2, -1, 8, -1]))


def by_unit(rows) -> dict:
    return {x["unit"]: x for x in rows}


def test_false_calls_and_power_on_a_hand_example():
    """Stage 1: p_e = (1e-6, 3e-4, 2e-3, 0.9) over the four edges with a testable contrast: BH selects three.
    Stage 2 at 0.05 x 3 / 4: one call in each selected edge; the call of edge 2 is false.  Point-null family: the
    edges 0, 1 and 2 (edge 3 has no testable omnibus, edge 4 no testable contrast); BH calls 0 and 2."""
    ctx = bare_context(K, DONORS)
    fits = hand_fits(K, P_TREAT, TESTABLE, [1e-3, 0.2, 0.01, 0.5, 1e-4], [True, True, True, False, True])
    rows = by_unit(s4b.analyse(ctx, None, None, hand_truth(ctx), fits))
    got = {f: tuple(rows[f][c] for c in ("V", "D", "fdp", "n_family", "n_null", "decision", "status"))
           for f in s4b.FAMILIES}
    assert got == {"meaningful": (1, 3, 1 / 3, 7, 3, 1, "decided"), "stage1": (1, 3, 1 / 3, 4, 2, 1, "decided"),
                   "point_null": (1, 2, 0.5, 3, 1, 1, "decided")}
    power = {u: (x["n_alt"], x["n_called"], x["family"], x["effect"], x["band"]) for u, x in rows.items()
             if u.startswith("power")}
    assert power == {
        "power meaningful 0.2 5-7": (1, 1, "meaningful", 0.2, "5-7"),       # edge 0: its two contrasts once
        "power meaningful 0.3 12-15": (1, 1, "meaningful", 0.3, "12-15"),
        "power meaningful 0.15 12-15": (1, 0, "meaningful", 0.15, "12-15"),
        "power meaningful 0.15 16+": (1, 0, "meaningful", 0.15, "16+"),
        "power stage1 0.2 5-7": (1, 1, "stage1", 0.2, "5-7"), "power stage1 0.3 12-15": (1, 1, "stage1", 0.3, "12-15"),
        "power point_null 0.2 5-7": (1, 1, "point_null", 0.2, "5-7"),
        "power point_null 0.3 12-15": (1, 0, "point_null", 0.3, "12-15")}
    data = rows[""]
    assert (data["n_testable"], data["n_selected"], data["level2"]) == (9, 3, pytest.approx(0.0375))
    assert (data["n_shift_sub"], data["n_shift_large"], data["n_failed_edges"]) == (1, 2, 0)


def test_stage1_truth_flag_runs_over_every_eligible_state_testable_or_not():
    """``sim.cond_s4b``: 'of stage-1 selections (null: max_k |delta_ek| <= m)'.  Edge 2 has three states; its third
    state is shifted by 0.2 and is not testable, and the contrasts of its two testable states are -0.1, on the
    boundary of the interval null.  The edge is selected through its first contrast.  Its stage-1 hypothesis is
    false (max_k |delta| = 0.2), so the selection is no false selection, although no testable contrast of the edge
    is a false null; the call on its first contrast is a false meaningful call all the same."""
    ctx = bare_context(K, DONORS)
    mu = np.zeros(13)
    mu[[0, 2, 7, 8]] = 0.2, 0.3, 0.2, 0.05              # as the hand example, and edge 2: its untestable state
    truth = s4b.Truth(mu, s4b.contrasts(mu, ctx.es_edge, ctx.edge_k), np.array([0.2, 0.3, 0.2, 0.05, 0]),
                      np.array([0, 2, 7, 8, -1]))
    assert truth.delta[5:8] == pytest.approx([-0.1, -0.1, 0.2]) and not TESTABLE[7] and TESTABLE[5] and TESTABLE[6]
    assert M.interval_null(truth.delta[5:7]).all() and not M.interval_null(truth.delta[7])
    fits = hand_fits(K, P_TREAT, TESTABLE, [1e-3, 0.2, 0.01, 0.5, 1e-4], [True, True, True, False, True])
    rows = by_unit(s4b.analyse(ctx, None, None, truth, fits))
    got = {f: tuple(rows[f][c] for c in ("V", "D", "n_family", "n_null")) for f in s4b.FAMILIES}
    # the same three selections and calls as in the hand example; only the truth of edge 2 differs
    assert got["meaningful"] == (1, 3, 7, 3)            # the call on the first contrast of edge 2: a true null
    assert got["stage1"] == (0, 3, 4, 1)                # edge 2 is no true null of stage 1: only edge 3 is
    assert got["point_null"] == (0, 2, 3, 0)            # edges 0, 1 and 2 are shifted: no true point null among them
    power = {u: (x["n_alt"], x["n_called"]) for u, x in rows.items() if u.startswith("power stage1")}
    # the selected edge 2 counts in the power of stage 1, at the |mu| and the donor band (6 donors) of its state
    assert power == {"power stage1 0.2 5-7": (2, 2), "power stage1 0.3 12-15": (1, 1)}
    assert "power meaningful 0.2 5-7" in rows and rows["power meaningful 0.2 5-7"]["n_alt"] == 1    # edge 0 only
    # with the flag over the testable contrasts alone the selection of edge 2 would be a false one
    index, ptr = fits.family()
    assert M.edge_null(M.interval_null(truth.delta[index]), ptr).tolist() == [False, False, True, True, True]
    assert M.edge_null(M.interval_null(truth.delta), ctx.es_ptr).tolist() == [False, False, False, True, True]


def test_an_edge_whose_analysis_failed_leaves_the_families_and_fails_the_replicate():
    ctx = bare_context(K, DONORS)
    fits = hand_fits(K, P_TREAT, TESTABLE, [1e-3, 0.2, 0.01, 0.5, 1e-4], [True, True, True, False, True],
                     ok=[True, True, False, True, True])
    rows = by_unit(s4b.analyse(ctx, None, None, hand_truth(ctx), fits))
    # without edge 2: p_e = (1e-6, 3e-4, 0.9), two selections with one true call each; point-null: edge 0 only
    assert [(rows[f]["V"], rows[f]["D"], rows[f]["n_family"]) for f in s4b.FAMILIES] == \
        [(0, 2, 5), (0, 2, 3), (0, 1, 2)]
    assert all(rows[f]["status"].startswith("failed analysis: 1 edges") for f in s4b.FAMILIES)
    assert rows[""]["n_failed_edges"] == 1 and rows[""]["status"] == "decided"
    with pytest.raises(RuntimeError):
        s4b.analyse(bare_context(K[:4], DONORS[:10]), None, None, hand_truth(ctx), fits)


# ----------------------------------------------------------------------------- a replicate, prepare
def test_prepare_and_a_replicate_are_reproducible(made, tmp_path):
    root = tmp_path / "sim" / "cond"
    with pytest.raises(ValueError):
        s4b.prepare(calibration(), root, 8, incidence=made["inc"], varcal=varcal())       # the incidence is at J = 5
    one = s4b.prepare(calibration(), root, 5, incidence=made["inc"], varcal=varcal())
    path = tmp_path / "varcal.csv"
    varcal().to_csv(path, index=False)
    two = s4b.prepare(calibration(), root, incidence=made["inc"], varcal=path)
    for f in dataclasses.fields(s4b.Context):
        x, y = getattr(one, f.name), getattr(two, f.name)
        assert (np.array_equal(x, y) if isinstance(x, np.ndarray) else x.equals(y) if isinstance(x, pd.DataFrame)
                else x == y), f.name
    kept = pd.read_csv(root / "work" / "s4b_kappa.csv", float_precision="round_trip")
    assert kept["ratio"].tolist() == one.kappa["ratio"].tolist() and len(kept) == 28
    assert {x["quantity"]: x["value"] for x in one.rows}["s4b.n_edges"] == 12 and len(one.rows) == 5 + 28 + 3
    cell = D.cell("s4b", "T3")
    a, b = s4b.replicate(cell, 2, one), s4b.replicate(cell, 2, two)
    assert a == b and a != s4b.replicate(cell, 3, one)
    rows = by_unit(a)
    assert set(s4b.FAMILIES) <= set(rows) and all(x["replicate"] == 2 for x in a)
    assert rows[""]["n_edges"] == 12 and rows[""]["n_edge_states"] == one.n_edge_states == 32
    for f in s4b.FAMILIES:
        assert 0 <= rows[f]["V"] <= rows[f]["D"] <= rows[f]["n_family"] and rows[f]["n_null"] <= rows[f]["n_family"]
    # the same replicate through the estimator modules: stage 2 of every edge, the family, the screen
    truth = s4b.draw_truth(cell, 2, one)
    fits = stage2.fit_many(*s4b.draw_values(cell, 2, one, truth.mu), one.ds_state, one.ds_donor, one.edge_ptr)
    index, ptr = fits.family()
    scr = M.screen(fits.p_treat[index], ptr)
    want = M.false_calls(scr.calls, M.interval_null(truth.delta[index]))
    assert (rows["meaningful"]["V"], rows["meaningful"]["D"], rows["meaningful"]["n_family"]) == \
        (want.V, want.D, len(index))
    assert rows["stage1"]["n_family"] == int((np.diff(ptr) > 0).sum()) and rows["stage1"]["D"] == scr.n_selected
    assert rows[""]["n_testable"] == int(fits.testable.sum()) and np.array_equal(fits.state, made["inc"].es_state)
    assert store.records(a)["method"].isin(["dataset", "M2-O"]).all()
    with pytest.raises(ValueError):
        s4b.replicate(D.cell("s4a", "A"), 0, one)
    with pytest.raises(ValueError):
        s4b.prepare(calibration(), root, varcal=varcal())                    # no J* and no incidence


def test_dvar_ratios_from_stored_records(tmp_path, monkeypatch):
    root = tmp_path / "sim" / "cond"
    every = s4b.dvar_cells()
    cells = tuple(small(c, 4) for c in every[:2])
    monkeypatch.setattr(s4b, "dvar_cells", lambda: cells)
    z = {cells[0].cell_id: [0.1, 0.3, 0.2, 0.6], cells[1].cell_id: [0.0, 0.2, -0.2, 0.4]}
    for cell in cells:
        rows = []
        for r in range(4):
            for scale, shift in (("O", 0.0), ("L", 1.0)):
                rows.append({"replicate": r, "method": D.DVAR, "unit": "block", "scale": scale,
                             "status": "untestable" if (r == 3 and scale == "O" and cell is cells[1]) else "decided",
                             "estimate": z[cell.cell_id][r] + shift, "v_jackknife_raw": 0.01 * (r + 1) + shift})
        store.Store(tmp_path / "sim", cell.stem).write(range(4), rows)
    got = s4b.dvar_ratios(root).set_index("cell_id")["ratio"]
    assert got[cells[0].cell_id] == pytest.approx(0.025 / np.var(z[cells[0].cell_id], ddof=1))
    assert got[cells[1].cell_id] == pytest.approx(0.02 / np.var(z[cells[1].cell_id][:3], ddof=1))
    assert s4b.dvar_summary(root).equals(s4b.dvar_ratios(root)) and s4b.stored(cells[0], root) == 4
    monkeypatch.setattr(s4b, "dvar_cells", lambda: (small(every[0], 5),))                 # one replicate short
    monkeypatch.setattr(common, "TABLES", tmp_path / "none")
    with pytest.raises(FileNotFoundError):
        s4b.dvar_summary(root)


# ----------------------------------------------------------------------------- tables
def family_records(r, counts, status="decided") -> list[dict]:
    """The family rows of a replicate from ``{family: (V, D)}``."""
    return [{"replicate": r, "method": "M2-O", "scale": "O", "unit": f, "status": status, "decision": int(v > 0),
             "V": v, "D": d, "fdp": v / max(d, 1), "n_family": 20, "n_null": 15} for f, (v, d) in counts.items()]


def power_record(r, family, effect, band, n_alt, n_called) -> dict:
    return {"replicate": r, "method": "M2-O", "scale": "O", "unit": f"power {family} {effect} {band}",
            "status": "decided", "family": family, "effect": effect, "band": band, "n_alt": n_alt,
            "n_called": n_called}


def dataset_record(r) -> dict:
    return {"replicate": r, "method": "dataset", "unit": "", "scale": "", "status": "decided", "n_edge_states": 32,
            "n_testable": 24}


def test_tables_from_hand_written_records(made, tmp_path):
    root, ctx = tmp_path / "sim" / "cond", made["ctx"]
    cells = {name: small(D.cell("s4b", name), 4) for name in ("T0", "T1", "T2", "T3")}
    fwer = {"T0": [(0, 0), (1, 1), (0, 0), (0, 0)], "T1": [(0, 0), (0, 0), (2, 2), (0, 0)]}
    point = {"T0": [(0, 0), (0, 0), (0, 0), (3, 3)], "T1": [(1, 4), (0, 5), (2, 4), (0, 0)]}
    for name in ("T0", "T1"):
        rows = []
        for r in range(4):
            failed = "failed analysis: 1 edges without a fit or a statistic" if (name, r) == ("T1", 3) else "decided"
            rows += family_records(r, {"meaningful": fwer[name][r], "stage1": fwer[name][r],
                                       "point_null": point[name][r]}, failed) + [dataset_record(r)]
        store.Store(tmp_path / "sim", cells[name].stem).write(range(4), rows)
    v_d = [(1, 10), (0, 8), (3, 12), (0, 0)]
    rows = []
    for r in range(4):
        rows += family_records(r, {"meaningful": v_d[r], "stage1": (0, 5), "point_null": (1, 9)}) + [dataset_record(r)]
        rows += [power_record(r, "meaningful", 0.3, "5-7", 4, r), power_record(r, "meaningful", 0.3, "8-11", 2, 1)]
    rows.append(power_record(2, "meaningful", 0.2, "5-7", 3, 2))
    store.Store(tmp_path / "sim", cells["T2"].stem).write(range(4), rows)
    store.Store(tmp_path / "sim", cells["T3"].stem).write(range(2), [x for x in rows if x["replicate"] < 2])
    out = s4b.tables(list(cells.values()) + [D.cell("s0", "J=8,nbar=200,tau=0.05,rho0=0.3,pair=median")], root, ctx)
    assert set(out) == {"sim_cond_fdr", "sim_cond_s4b_fdp", "switch_inputs"}
    skipped = [("sim.cond.s4b.T3", 2, 4)]
    assert ctx.skipped == skipped and all(f.attrs["skipped"] == skipped for f in out.values())
    t = out["sim_cond_fdr"]
    assert list(t.columns) == s4b.COLUMNS and "T3" not in set(t["cell_id"])

    def one(cell_id, family, metric, **more):
        q = t[(t["cell_id"] == cell_id) & (t["family"] == family) & (t["metric"] == metric)]
        for k, v in more.items():
            q = q[q[k] == v]
        assert len(q) == 1, (cell_id, family, metric, more, len(q))
        return q.iloc[0]

    # T0: every family is null: the FWER with its Clopper-Pearson interval
    row = one("T0", "meaningful", "FWER")
    assert (row["R"], row["n_decided"], row["n_failed"], row["n_events"], row["x"], row["n"]) == (4, 4, 0, 1, 1, 4)
    assert (row["rate"], row["lo"], row["hi"]) == (0.25, *intervals.clopper_pearson(1, 4))
    assert row["interval"] == "Clopper-Pearson" and row["role"] == "cond.fdr_claim_rule:named" and row["class"] == "D"
    assert row["method"] == "M2-O meaningful calls: FWER" and row["testable_fraction"] == 0.75
    assert one("T0", "stage1", "FWER")["role"] == "" and one("T0", "point_null", "FWER")["x"] == 1
    # T1: a failed replicate is an event of the FWER and has FDP 1 in the point-null family
    row = one("T1", "meaningful", "FWER")
    assert (row["n_failed"], row["n_events"], row["x"], row["rate"]) == (1, 1, 2, 0.5)
    row = one("T1", "point_null", "FDR")
    fdp = np.array([0.25, 0.0, 0.5, 1.0])
    lo, hi = summary.bootstrap_interval(fdp, np.mean, "sim.cond.s4b.T1.mcboot.point_null")
    assert (row["rate"], row["lo"], row["hi"], row["interval"]) == (fdp.mean(), lo, hi, "replicate bootstrap")
    assert (row["fwer"], row["V_mean"], row["D_mean"], row["n_family_mean"]) == (0.75, 0.75, 3.25, 20)
    # T2: the realised FDR is the mean of FDP_r
    row = one("T2", "meaningful", "FDR")
    fdp = np.array([0.1, 0.0, 0.25, 0.0])
    assert row["rate"] == pytest.approx(fdp.mean()) and row["n_events"] == 2 and row["method"].endswith("FDR")
    assert (row["lo"], row["hi"]) == summary.bootstrap_interval(fdp, np.mean, D.cell("s4b", "T2").mcboot("meaningful"))
    assert (row["j_star"], row["n_edges"], row["n_shift_sub"], row["n_shift_large"]) == (5, 12, 2, 1)
    # power: pooled over the replicates, Korn-Graubard with the replicate as the cluster
    row = one("T2", "meaningful", "power", effect=0.3, band="5-7")
    kg = intervals.korn_graubard([0, 1, 2, 3], [4, 4, 4, 4])
    assert (row["x"], row["n_tests"], row["clusters"], row["rate"], row["lo"], row["hi"]) == \
        (6, 16, 4, 0.375, kg.lower, kg.upper)
    assert row["method"] == "M2-O meaningful calls: power at |delta| = 0.3, donors 5-7"
    row = one("T2", "meaningful", "power", effect=0.3, band="all")
    assert (row["x"], row["n_tests"], row["design_effect"]) == (10, 24, pytest.approx(
        intervals.korn_graubard([1, 2, 3, 4], [6, 6, 6, 6]).design_effect))
    assert (row["boot_lo"], row["boot_hi"]) == summary.bootstrap_interval(
        np.column_stack([[1, 2, 3, 4], [6] * 4]), summary.ratio_of_sums,
        "sim.cond.s4b.T2.mcboot.power.meaningful.effect=0.3.band=all")
    row = one("T2", "meaningful", "power", effect=0.2, band="all")
    assert (row["x"], row["n_tests"], row["clusters"], row["n_decided"], row["n_untestable"]) == (2, 3, 1, 1, 3)
    assert math.isnan(row["lo"]) and "T2+T3" not in set(t["cell_id"])            # one cluster; T3 is not complete
    # the companion table: T1 to T3 only, sorted by replicate and method
    c = out["sim_cond_s4b_fdp"]
    assert list(c.columns) == s4b.FDP_COLUMNS and set(c["cell_id"]) == {"T1", "T2"} and len(c) == 2 * 4 * 3
    assert c["replicate"].is_monotonic_increasing
    ok = c["status"] == "decided"
    assert np.allclose(c.loc[ok, "FDP_r"], c.loc[ok, "V_r"] / np.maximum(c.loc[ok, "D_r"], 1))
    bad = c[~ok]
    assert set(bad["cell_id"]) == {"T1"} and set(bad["replicate"]) == {3} and (bad["FDP_r"] == 1.0).all()
    assert c[(c["cell_id"] == "T2") & (c["family"] == "meaningful")][["V_r", "D_r"]].values.tolist() == \
        [list(x) for x in v_d]
    # the count rows of the rule
    s = out["switch_inputs"]
    assert list(s.columns) == s4b.SWITCH_COLUMNS and len(s) == 6 and (s["entry"] == 3).all()
    got = {(x.cell_id, x.candidate): (x.R, x.n_decided, x.n_untestable, x.n_failed, x.n_events, x.replicates,
                                      x.role, x.rule, x.decision) for x in s.itertuples()}
    assert got[("T0", "meaningful")] == (4, 4, 0, 0, 1, "0-3", "named", "cond.fdr_claim_rule", "false call")
    assert got[("T1", "meaningful")][:5] == (4, 4, 0, 1, 1) and got[("T1", "point_null")][:5] == (4, 4, 0, 1, 2)
    assert got[("T0", "point_null")][:5] == (4, 4, 0, 0, 1) and got[("T2", "meaningful")][:5] == (4, 4, 0, 0, 2)


def test_power_is_pooled_over_t2_and_t3_when_both_are_complete(made, tmp_path):
    root, ctx = tmp_path / "sim" / "cond", made["ctx"]
    cells = [small(D.cell("s4b", name), 2) for name in ("T2", "T3")]
    for cell, called in zip(cells, ((1, 2), (3, 0))):
        rows = []
        for r in range(2):
            rows += family_records(r, {f: (0, 1) for f in s4b.FAMILIES}) + [dataset_record(r)]
            rows.append(power_record(r, "meaningful", 0.3, "8-11", 4, called[r]))
        if cell.cell_id == "T3":
            rows.append(power_record(1, "meaningful", 0.15, "8-11", 2, 1))
        store.Store(tmp_path / "sim", cell.stem).write(range(2), rows)
    t = s4b.tables(cells, root, ctx)["sim_cond_fdr"]
    both = t[t["cell_id"] == "T2+T3"]
    assert both["metric"].tolist() == ["power", "power"] and both["band"].tolist() == ["all", "all"]
    row = both[both["effect"] == 0.3].iloc[0]
    kg = intervals.korn_graubard([1, 2, 3, 0], [4, 4, 4, 4])
    assert (row["x"], row["n_tests"], row["clusters"], row["R"], row["rate"], row["hi"]) == \
        (6, 16, 4, 4, 0.375, kg.upper)
    row = both[both["effect"] == 0.15].iloc[0]                    # T2 has no such hypothesis: zero counts
    assert (row["x"], row["n_tests"], row["clusters"], row["R"]) == (1, 2, 1, 4) and ctx.skipped == []
