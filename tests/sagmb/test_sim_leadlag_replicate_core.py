"""Tests of ``sagmb.sim.leadlag.replicate_core`` on made-up inputs (``inputs.synthetic``), 600 cells, pools of 8
sets and 20 draws per method: the layout of the rows of a dataset against the design's method list, the same rows
on a second call, the estimates against direct calls of ``pipeline.run_statistics``, p-values and limits against
direct calls of the method functions with the generator of the same label, the truth columns against the truth
look-ups, the oriented truth, coverage and sign fields against their definitions, the screen and the primary pair
set, both libraries of ofat9, the in-sample mode, the size-formula rows, the diagnostics against direct
computation, and failures (a method, the ordering, a gene without counts, an error of the code)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from sagmb import common
from sagmb.leadlag import curves as cv
from sagmb.leadlag import naive, resid
from sagmb.leadlag import pipeline as pl
from sagmb.leadlag import pseudotime as ptime
from sagmb.leadlag import size_formula as sf
from sagmb.sim import store
from sagmb.sim.leadlag import design as dsg
from sagmb.sim.leadlag import dgp, inputs, truth
from sagmb.sim.leadlag import replicate_core as rc

N, N_SETS, B, ITER = 600, 8, 20, 3
W = len(rc.WINDOWS)
PAIR_METHODS = {"M1", "M2", "M3", "M4", "M5", "M5z", "M6", "M11", "M12", "M13", rc.ESTIMATE, rc.SIZE_FORMULA}


def small(name: str) -> dsg.Design:
    return dataclasses.replace(dsg.design(name), n=N)


@pytest.fixture(scope="module")
def inp():
    return inputs.synthetic()


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return tmp_path_factory.mktemp("leadlag")


@pytest.fixture(scope="module")
def core(inp, root):
    return rc.prepare(small("core"), inp, root, n_sets=N_SETS)


@pytest.fixture(scope="module")
def core_rows(core):
    return rc.analyse(core, 0, B=B, iaaft_iter=ITER)


@pytest.fixture(scope="module")
def ofat3(inp, root, core):
    return rc.prepare(small("ofat3"), inp, root, n_sets=N_SETS)


@pytest.fixture(scope="module")
def ofat9(inp, root, core):
    return rc.prepare(small("ofat9"), inp, root, n_sets=N_SETS)


@pytest.fixture(scope="module")
def ofat9_rows(ofat9):
    return rc.analyse(ofat9, 2, B=B)


def pick(rows: pd.DataFrame, **where) -> pd.DataFrame:
    keep = np.ones(len(rows), dtype=bool)
    for name, value in where.items():
        keep &= (rows[name] == value).to_numpy()
    return rows[keep].sort_values(["pair", "window"], kind="stable")


def grid(rows: pd.DataFrame, column: str) -> np.ndarray:
    """A column of the rows of one method and quantity as (pairs, windows)."""
    return rows[column].to_numpy(dtype=float, na_value=np.nan).reshape(-1, W)


def run_of(ctx, r: int, mode: str, library: str = "lib_nondom"):
    """The dataset of a replicate with its ordering, expression and full-data statistics, by direct calls."""
    ds = ctx.dataset(r)
    order, t = rc.ordering(ds, mode)
    X = rc.evaluation(ds, library)
    ix, iy = rc.pair_index(ds)
    return ds, order, t, X, ix, iy, pl.run_statistics(order, ds.donor, X, ix, iy)


def same(a, b) -> None:
    np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=1e-12, atol=1e-12,
                               equal_nan=True)


# ----------------------------------------------------------------------------
# Context
# ----------------------------------------------------------------------------


def test_prepare_loads_or_builds_the_parameter_sets_and_the_pool_truths(inp, root, core, ofat3):
    assert rc.prepare(small("core"), inp, root, n_sets=N_SETS) is core                    # kept per process
    assert dgp.params_path(root, "core").exists() and dgp.params_path(root, "ofat3").exists()
    loaded = rc.parameters(small("core"), inp, root)                                       # read from the file
    np.testing.assert_array_equal(loaded.ordering.a, core.params.ordering.a)
    assert loaded.n_sets == N_SETS and loaded.kappa == core.params.kappa
    # a one-factor design takes the sets of the core and has its own kappa and its own truths
    assert ofat3.params.sets == "core" and ofat3.params.design == "ofat3"
    np.testing.assert_array_equal(ofat3.params.ordering.a, core.params.ordering.a)
    np.testing.assert_array_equal(ofat3.params.target[("pulse", "M_aff")].amp,
                                  core.params.target[("pulse", "M_aff")].amp)
    assert set(ofat3.truths) == set(ofat3.params.target) and set(core.truths) == set(core.params.target)
    assert core.truths[("sigmoid", "M_ident")].bandwidths == (0.025, 0.05, 0.1)
    assert core.truths[("sigmoid", "M_aff")].bandwidths == (0.05,)
    assert ofat3.truths[("", "M_flat")].bandwidths == (0.05,)
    assert np.all(np.isfinite(core.truths[("pulse", "M_del005")].r_res))
    # the truths are those of truth.py under the law of the design
    lw = dgp.law(core.design, core.lineage, core.params.kappa)
    t = core.params.target[("pulse", "M_hill08")]
    direct = truth.pair_truth(truth.FocalSets("M_hill08", core.params.tf["pulse"].genes, t.a, t.amp, t.shape),
                              truth.design_law(lw.focal, lw.library))
    same(core.truths[("pulse", "M_hill08")].a_p, direct.a_p)
    same(core.truths[("pulse", "M_hill08")].r_res, direct.r_res)
    for name in ("mimic_B_plasma", "m10"):
        with pytest.raises(ValueError):
            rc.prepare(name, inp, root)
    # the layout of a replicate, its label and the label of a timing-only dataset
    assert [p.tf_set for p in core.pairs(3)] == [p.tf_set % N_SETS for p in dsg.pairs("core", 3)]
    assert core.label(4) == "sim.leadlag.core.rep004" and core.label(1, timing=True) == "sim.leadlag.core.timing1"
    assert ofat3.dataset(0, timing=True).label == dsg.timing_label("ofat3", 0)


# ----------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------


def expected_counts(d: dsg.Design, r: int) -> dict:
    """Rows per (mode, library, method, quantity, bandwidth) from the design's lists, written out here."""
    P = dsg.n_pairs(d)
    mech = [p.mechanism for p in dsg.pairs(d, r)]
    out = {}
    for mode in d.modes:
        for lib in d.libraries:
            est = dsg.estimates(d, mode)
            add = lambda method, quantity, n, h=0.05: out.__setitem__((mode, lib, method, quantity, h), n)
            add("estimate", "theta_P", P * W)
            if mode != dsg.IN_SAMPLE:
                add("estimate", "peak_lag", P * W)
            for q in ("theta_S",):
                if q in est:
                    add("estimate", q, P * W)
            for q in ("Delta_half", "r_res"):
                if q in est:
                    add("estimate", q, P)
            for m in dsg.methods(d, mode, r):
                if m.variant:
                    k = sum(x in m.mechanisms for x in mech)
                    for h in m.bandwidths:
                        add("M3", "theta_P", k * W, h)
                    flat_unrel = sum(x in ("M_flat", "M_unrel") for x in mech)
                    for h in (0.025, 0.05, 0.1):
                        add("size_formula", "pred_size", (flat_unrel + (h == 0.05) * mech.count("M_ident")) * W, h)
                elif m.name in ("M1", "M2"):
                    add(m.name, "D", 2 * P, -1.0)
                elif m.name in ("M3", "M4", "M5", "M5z"):
                    add(m.name, "theta_P", P * W)
                elif m.name == "M6":
                    add("M6", "theta_P", P * W)
                    add("M6", "theta_S", P * W)
                    if "Delta_half" in est:
                        add("M6", "Delta_half", P)
                elif m.name == "M11":
                    add("M11", "theta_P", P * W)
                    add("M11", "r_res", P)
                elif m.name == "M12":
                    add("M12", "r_res", P)
                elif m.name == "M13":
                    add("M13", "leap", P * W, -1.0)
    return out


def check_layout(rows: pd.DataFrame, d: dsg.Design, r: int) -> None:
    assert tuple(rows.columns) == rc.COLUMNS and rc.COLUMNS[:len(store.CORE)] == store.CORE
    assert set(rc.TEXT + rc.INTEGERS + rc.FLOATS + rc.FLAGS + store.CORE) == set(rc.COLUMNS)
    for name in rc.TEXT + ("method", "unit", "status"):
        assert all(isinstance(v, str) for v in rows[name])
    for name in rc.INTEGERS + ("replicate",):
        assert rows[name].dtype == np.int64
    for name in rc.FLOATS + store.FLOATS:
        assert rows[name].dtype == np.float64
    for name in rc.FLAGS + ("decision",):
        assert rows[name].dtype == pd.Int8Dtype()
    assert not rows.duplicated(["replicate", "method", "unit"]).any()
    assert (rows["replicate"] == r).all() and (rows["design"] == d.name).all()
    typed = store.records(rows)                                     # what the store writes
    assert list(typed.columns) == list(rows.columns) and len(typed) == len(rows)
    assert rows["df"].isna().all()
    pr = rows[rows["pair"] >= 0]
    assert set(pr["method"]) <= PAIR_METHODS and set(rows["method"]) - PAIR_METHODS == {rc.DIAGNOSTICS, rc.TIMING}
    units = [rc.unit(a, b, c, e, f, g, h) for a, b, c, e, f, g, h in zip(
        pr["mode"], pr["library"], pr["pair"], pr["quantity"], pr["window"], pr["bandwidth"], pr["side"])]
    assert units == list(pr["unit"])
    # the factors of a pair row are those of the design's layout
    layout = {p.index: p for p in dsg.pairs(d, r)}
    for i, mech, prof, cell, slot in zip(pr["pair"], pr["mechanism"], pr["profile"], pr["cell"], pr["slot"]):
        p = layout[i]
        assert (mech, prof, cell, slot) == (p.mechanism, p.profile, p.cell, p.slot)
    # every method of the design's list is there, with the rows of its pairs and windows, and nothing else
    got = pr.assign(h=pr["bandwidth"].fillna(-1.0)).groupby(["mode", "library", "method", "quantity", "h"]).size()
    assert got.to_dict() == {k: v for k, v in expected_counts(d, r).items() if v}
    for m in dsg.methods(d, None, r):
        sub = pr[(pr["mode"] == m.mode) & (pr["method"] == m.name)]
        assert (sub["B"] == B).all() and len(sub)
    assert (pr.loc[pr["method"].isin([rc.ESTIMATE, rc.SIZE_FORMULA]), "B"] == 0).all()


def test_rows_of_a_core_dataset_have_the_documented_layout(core, core_rows):
    rows = core_rows
    check_layout(rows, core.design, 0)
    pr = rows[rows["pair"] >= 0]
    assert set(rows["status"]) <= {rc.DECIDED, rc.NOT_FINITE}
    done = pr[pr["status"] == rc.DECIDED]
    assert len(done) > 0.99 * len(pr) and np.isfinite(done["estimate"]).all()
    # a decided test has a p-value and a decision; a decided interval its limits, a decision and no p-value
    tests = done[done["side"].ne("") & ~done["method"].isin(["M6", "M12"])]
    assert np.isfinite(tests["p_value"]).all() and tests["decision"].notna().all()
    same(tests["decision"].astype(float), tests["p_value"] <= 0.05 + 1e-12)
    assert set(tests.loc[tests["method"] == "M13", "side"]) == {rc.ONE_SIDED}
    assert set(tests.loc[tests["method"] == "M1", "side"]) == {rc.ONE_SIDED, rc.TWO_SIDED}
    assert tests.loc[tests["method"].isin(["M1", "M2"]), ["consistent", "expressed"]].notna().all().all()
    iv = done[done["method"].isin(["M6", "M12"])]
    assert np.isfinite(iv[["lower", "upper", "variance", "se"]]).all().all() and iv["p_value"].isna().all()
    same(iv["decision"].astype(float), ~((iv["lower"] <= 0) & (0 <= iv["upper"])))
    assert (iv["n_draws"] == B).all() and (tests["n_draws"] == B).all()
    same(iv["se"] ** 2, iv["variance"])
    points = done[done["method"].isin([rc.ESTIMATE, rc.SIZE_FORMULA])]
    assert points["decision"].isna().all() and points["p_value"].isna().all()
    # a row that is not decided lacks a finite value
    odd = pr[pr["status"] == rc.NOT_FINITE]
    assert (~np.isfinite(odd["estimate"]) | ~np.isfinite(odd["p_value"]) | ~np.isfinite(odd["lower"])).all()


def test_second_call_gives_the_same_rows(core, core_rows):
    again = rc.analyse(core, 0, B=B, iaaft_iter=ITER)
    pd.testing.assert_frame_equal(again.drop(columns="seconds"), core_rows.drop(columns="seconds"))
    t = rc.timings(again)
    assert list(t.columns) == ["replicate", "mode", "library", "block", "seconds"] and (t["seconds"] >= 0).all()
    blocks = set(zip(t["mode"], t["library"], t["block"]))
    assert {("", "", "total"), ("", "", "dataset"), ("oracle", "", "ordering"), ("gene-split", "lib_nondom", "M5"),
            ("oracle", "lib_nondom", "M3.h0025"), ("oracle", "lib_nondom", "size_formula.related"),
            ("in-sample", "lib_nondom", "statistics"), ("oracle", "lib_nondom", "diagnostics")} <= blocks
    other = rc.analyse(core, 0, B=B, iaaft_iter=ITER, timing=True)          # another dataset, never a replicate
    assert not np.allclose(pick(other, method="estimate", quantity="theta_P")["estimate"],
                           pick(core_rows, method="estimate", quantity="theta_P")["estimate"], equal_nan=True)


# ----------------------------------------------------------------------------
# Estimates, methods and truths against direct calls
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["oracle", "gene-split", "in-sample"])
def test_estimates_and_pair_columns_equal_direct_calls_of_the_pipeline(core, core_rows, mode):
    ds, order, t, X, ix, iy, st = run_of(core, 0, mode)
    est = core_rows[(core_rows["method"] == "estimate") & (core_rows["mode"] == mode)]
    tp = pick(est, quantity="theta_P")
    same(grid(tp, "estimate"), st.stack("theta_p"))
    same(grid(tp, "a_hat"), st.stack("a_p"))
    same(grid(tp, "s_hat"), st.stack("s"))
    same(grid(tp, "rho0"), st.stack("rho0"))
    same(grid(tp, "evaluable"), st.stack("evaluable"))
    same(grid(tp, "screened")[:, 0], st.pair_screened)
    same(grid(tp, "landmark")[:, 0], st.cls[ix] == cv.LANDMARK)
    same(grid(tp, "cls_y")[:, 0], st.cls[iy])
    same(grid(tp, "both_monotone")[:, 0], (st.cls[ix] == cv.MONOTONE) & (st.cls[iy] == cv.MONOTONE))
    same(grid(tp, "detect_x")[:, 0], np.asarray((ds.Y[:, ds.tf] != 0).sum(axis=0)).ravel() / ds.n)
    same(grid(tp, "r2t_y")[:, 0], st.r2_t[iy])
    pair7 = tp[tp["pair"] == 7]                                             # one pair, read by its unit
    assert list(pair7["unit"]) == [f"{mode}.lib_nondom.p007.theta_P.{w}.h005.na" for w in ("L005", "L010", "L020")]
    same(pair7["estimate"], [st.windows[lam].theta_p[7] for lam in (0.05, 0.1, 0.2)])
    if mode == "in-sample":
        return
    same(grid(pick(est, quantity="theta_S"), "estimate"), st.stack("theta_s"))
    peak = pick(est, quantity="peak_lag")
    same(grid(peak, "estimate"), st.stack("peak_lag"))
    same(grid(peak, "at_boundary"), st.stack("at_boundary"))
    dh = pick(est, quantity="Delta_half")
    same(dh["estimate"], st.delta_half)
    same(dh["reported"].astype(float), st.both_monotone)
    same(grid(pick(est, quantity="theta_S"), "reported")[:, 0], st.landmark)
    same(pick(est, quantity="r_res")["estimate"], resid.r_res(st.run, X, ix, iy, ds.lib, fit=st.fit))


def test_times_of_the_legacy_methods_and_orderings(core):
    ds = core.dataset(0)
    order, t = rc.ordering(ds, "oracle")
    assert order.kind == pl.ORACLE and t is not None
    np.testing.assert_array_equal(t, ds.tau)
    np.testing.assert_array_equal(order.u, ptime.quantile_time(ds.u_star))
    n_o = ds.n_ordering
    order, t = rc.ordering(ds, "gene-split")
    x, lib = pl.ordering_expression(ds.Y[:, :n_o])
    direct = pl.dpt_ordering(x, lib > 0, ds.root, ds.terminal)
    np.testing.assert_array_equal(order.u, direct.u)
    same(t, direct.dpt / direct.dpt.max())
    inside, _ = rc.ordering(ds, "in-sample")
    x2, lib2 = pl.ordering_expression(ds.Y[:, :n_o], ds.Y[:, n_o:])
    np.testing.assert_array_equal(inside.u, pl.dpt_ordering(x2, lib2 > 0, ds.root, ds.terminal).u)
    assert x2.shape[1] == ds.n_genes and not np.array_equal(inside.u, order.u)
    same(rc.scaled_dpt([0.0, 2.0, np.inf, np.nan, 1.0]), [0.0, 1.0, np.nan, np.nan, 0.5])
    with pytest.raises(ValueError):
        rc.ordering(ds, "two-group")
    ix, iy = rc.pair_index(ds)
    np.testing.assert_array_equal(ix, 2 * np.arange(88))
    np.testing.assert_array_equal(n_o + iy, ds.target)


def test_p_values_and_limits_equal_direct_calls_with_the_generator_of_the_label(core, core_rows):
    for mode in ("oracle", "gene-split"):
        ds, order, t, X, ix, iy, st = run_of(core, 0, mode)
        rng = lambda name: common.rng(dsg.Streams(ds.label).method(name))
        assert dsg.Streams(ds.label).method("M3") == "sim.leadlag.core.rep000.M3"
        rows = core_rows[core_rows["mode"] == mode]
        m3 = naive.m3(st.run, X, ix, iy, rng("M3"), B=B, s=st.orientation(), fit=st.fit)
        got = pick(rows, method="M3", variant="")
        same(grid(got, "p_value"), np.stack([m3.windows[lam].p for lam in rc.WINDOWS], axis=1))
        same(grid(got, "variance"), np.stack([m3.windows[lam].variance for lam in rc.WINDOWS], axis=1))
        same(grid(got, "estimate"), st.stack("theta_p"))
        m4 = naive.m4(st.fit.m, ix, iy, rng("M4"), B=B, s=st.orientation())
        same(grid(pick(rows, method="M4"), "p_value"), np.stack([m4[lam].p for lam in rc.WINDOWS], axis=1))
        m1 = naive.m1(t, X, ix, iy, rng("M1"), B=B)
        same(pick(rows, method="M1", side=rc.ONE_SIDED)["p_value"], m1.p_leads)
        same(pick(rows, method="M1", side=rc.TWO_SIDED)["p_value"], m1.p_two_sided)
        same(pick(rows, method="M1", side=rc.TWO_SIDED)["estimate"], m1.d)
        same(pick(rows, method="M1", side=rc.TWO_SIDED)["consistent"].astype(float), m1.consistent)
        m2 = naive.m2(t, X, ix, iy, rng("M2"), B=B)
        same(pick(rows, method="M2", side=rc.ONE_SIDED)["p_value"], m2.p_leads)
        m6 = naive.m6(st.run, X, ix, iy, rng("M6"), B=B, s=st.orientation(), fit=st.fit)
        for quantity, res in (("theta_P", m6.theta_p), ("theta_S", m6.theta_s)):
            got = pick(rows, method="M6", quantity=quantity)
            same(grid(got, "lower"), np.stack([res[lam].lower for lam in rc.WINDOWS], axis=1))
            same(grid(got, "upper"), np.stack([res[lam].upper for lam in rc.WINDOWS], axis=1))
            same(grid(got, "variance"), np.stack([res[lam].variance for lam in rc.WINDOWS], axis=1))
        same(pick(rows, method="M6", quantity="Delta_half")["upper"], m6.delta_half.upper)
        m12 = resid.m12(st.run, X, ix, iy, ds.lib, rng("M12"), B=B, fit=st.fit)
        same(pick(rows, method="M12")["lower"], m12.lower)
        same(pick(rows, method="M12")["estimate"], m12.estimate)
        m11 = resid.m11(st.run, X, ix, iy, ds.lib, rng("M11"), B=B, s=st.orientation(), fit=st.fit)
        same(pick(rows, method="M11", quantity="r_res")["p_value"], m11.p_r_res)
        same(grid(pick(rows, method="M11", quantity="theta_P"), "p_value"),
             np.stack([m11.theta[lam].p for lam in rc.WINDOWS], axis=1))
        m13 = naive.m13(order.u, X, ix, iy, rng("M13"), B=B)
        same(grid(pick(rows, method="M13"), "p_value"), np.stack([m13[lam].p for lam in rc.WINDOWS], axis=1))
        same(grid(pick(rows, method="M13"), "estimate"), np.stack([m13[lam].estimate for lam in rc.WINDOWS], axis=1))
        m5 = naive.m5(st.fit.m, ix, iy, rng("M5"), B=B, s=st.orientation(), max_iter=ITER)
        same(grid(pick(rows, method="M5"), "p_value"), np.stack([m5[lam].p for lam in rc.WINDOWS], axis=1))


def test_truth_columns_equal_the_truth_lookups(core, core_rows):
    ds = core.dataset(0)
    tr = core.pair_truth(ds.pairs)
    assert tr.bandwidths == (0.025, 0.05, 0.1) and len(tr) == 88
    for mode in ("oracle", "gene-split", "in-sample"):
        tp = pick(core_rows, method="estimate", mode=mode, quantity="theta_P")
        same(grid(tp, "a_star"), tr.a_p[:, :, 1])
        same(grid(tp, "s_true"), tr.s[:, :, 1])
        same(grid(tp, "truth"), tr.theta_p[:, :, 1])
        same(grid(tp, "truth_sec"), tr.theta_p_sec)
        same(grid(tp, "a_star_sec"), tr.a_p_sec)
        same(grid(tp, "s_sec"), tr.s_sec)
        same(grid(tp, "truth_defined"), np.isfinite(tr.theta_p[:, :, 1]))
        same(grid(tp, "cls_x_true")[:, 0], tr.cls_x[:, 1])
        same(grid(tp, "both_monotone_true")[:, 0], tr.both_monotone[:, 1])
        for flag in ("by_convention", "rates_are_sizes", "p5"):
            same(grid(tp, flag)[:, 0], getattr(tr, flag))
    rows = core_rows[core_rows["mode"] == "gene-split"]
    ts = pick(rows, method="M6", quantity="theta_S")
    same(grid(ts, "a_star"), tr.a_s[:, :, 1])
    same(grid(ts, "truth"), tr.theta_s[:, :, 1])
    same(grid(ts, "truth_sec"), tr.theta_s_sec)
    peak = pick(rows, method="estimate", quantity="peak_lag")
    same(grid(peak, "truth"), tr.peak_lag[:, :, 1])
    same(grid(peak, "truth_sec"), tr.peak_lag_sec)
    same(grid(peak, "truth_oriented"), tr.peak_lag[:, :, 1])
    assert grid(peak, "a_star").size and np.isnan(grid(peak, "a_star")).all()
    dh = pick(rows, method="M6", quantity="Delta_half")
    same(dh["truth"], tr.delta_half[:, 1])
    same(dh["truth_sec"], tr.delta_half_sec)
    for method in ("estimate", "M11", "M12"):
        rr = pick(rows, method=method, quantity="r_res")
        same(rr["truth"], tr.r_res[:, 1])
        same(rr["truth_oriented"], tr.r_res[:, 1])
        assert rr["truth_sec"].isna().all()
    # a pair without a truth at a window is flagged and kept: the peak lag of an M_flat pair has none
    flat = peak[peak["mechanism"] == "M_flat"]
    assert len(flat) == 8 * W and (flat["truth_defined"] == 0).all() and flat["truth"].isna().all()
    assert (flat["status"] == rc.DECIDED).all() and np.isfinite(flat["estimate"]).all()
    # the rows at the other bandwidths read the truths of those bandwidths
    oracle = core_rows[core_rows["mode"] == "oracle"]
    for h, k in ((0.025, 0), (0.1, 2)):
        v = pick(oracle, method="M3", variant=dsg.SIZE_FORMULA, bandwidth=h)
        sel = v["pair"].to_numpy()[::W]
        assert set(v["mechanism"]) == {"M_flat", "M_ident", "M_unrel"} and sel.size == 24
        same(grid(v, "a_star"), tr.a_p[sel, :, k])
        same(grid(v, "s_true"), tr.s[sel, :, k])
        same(grid(v, "cls_x_true")[:, 0], tr.cls_x[sel, k])
    # rows without a truth of their own
    for method in ("M1", "M13", rc.SIZE_FORMULA):
        sub = oracle[oracle["method"] == method]
        assert sub["truth_defined"].isna().all() and sub["truth"].isna().all()
    # every row with a window at h = 0.05, or without a bandwidth, carries the orientation of its pair there
    s_hat = grid(pick(oracle, method="estimate", quantity="theta_P"), "s_hat")
    same(grid(pick(oracle, method="M13"), "s_hat"), s_hat)
    same(grid(pick(oracle, method="M5z"), "s_hat"), s_hat)
    assert oracle.loc[oracle["window"].isna(), "s_hat"].isna().all()


def test_oriented_truth_coverage_and_sign_fields_use_s_hat(core_rows):
    pr = core_rows[(core_rows["pair"] >= 0) & core_rows["quantity"].isin(["theta_P", "theta_S"])
                   & (core_rows["method"] != rc.SIZE_FORMULA)]
    s_hat, s_true, a = (pr[c].to_numpy() for c in ("s_hat", "s_true", "a_star"))
    est, t, oriented = (pr[c].to_numpy() for c in ("estimate", "truth", "truth_oriented"))
    assert np.isin(s_hat[np.isfinite(s_hat)], [-1.0, 1.0]).all()
    same(oriented, np.where(a == 0, 0.0, s_hat * a))
    same(pr["a_hat"], s_hat * est)                                          # the estimate is s_hat A_hat
    differs = pr["s_differs"].to_numpy(dtype=float, na_value=np.nan)
    both = np.isfinite(s_hat) & np.isfinite(s_true)
    same(differs, np.where(both, s_hat != s_true, np.nan))
    flipped = (differs == 1) & (a != 0) & np.isfinite(a)
    assert flipped.sum() >= 10                                              # datasets with s_hat != s_true exist
    same(oriented[flipped], -t[flipped])                                    # there the oriented truth is not theta_true
    same(oriented[differs == 0], t[differs == 0])
    for column, target in (("sign_error", t), ("sign_error_oriented", oriented)):
        valid = np.isfinite(est) & np.isfinite(target) & (est != 0) & (target != 0)
        same(pr[column].to_numpy(dtype=float, na_value=np.nan), np.where(valid, est * target < 0, np.nan))
    assert (pr.loc[pr["truth"] == 0, "sign_error"].isna()).all()            # a truth of 0 has no type-S outcome
    iv = core_rows[core_rows["method"].isin(["M6", "M12"]) & (core_rows["status"] == rc.DECIDED)]
    lo, hi, target = (iv[c].to_numpy() for c in ("lower", "upper", "truth_oriented"))
    same(iv["covers"].to_numpy(dtype=float, na_value=np.nan),
         np.where(np.isfinite(target), (lo <= target) & (target <= hi), np.nan))
    m6 = iv[(iv["method"] == "M6") & (iv["quantity"] == "theta_P")]
    assert m6["covers"].notna().all() and set(m6["covers"]) == {0, 1}
    assert core_rows.loc[~core_rows["method"].isin(["M6", "M12"]), "covers"].isna().all()


def test_screen_and_primary_pair_set(inp, root, core, core_rows):
    for rows in (core_rows, rc.analyse(rc.prepare(small("ofat6"), inp, root, n_sets=N_SETS), 1, B=4)):
        pr = rows[rows["pair"] >= 0]
        flat = (pr["mechanism"] == "M_flat").to_numpy()
        screened = pr["screened"].to_numpy(dtype=bool)
        passes = (pr[["detect_x", "detect_y"]].to_numpy() >= 0.1).all(axis=1) \
            & (pr[["r2t_x", "r2t_y"]].to_numpy() >= 0.01).all(axis=1)
        np.testing.assert_array_equal(screened, passes)
        primary = pr["primary_set"].to_numpy(dtype=bool)
        if (rows["design"] == "ofat6").all():                               # reported over all pairs as primary
            assert primary.all() and not screened.all()
        else:
            np.testing.assert_array_equal(primary, screened | flat)
            assert primary[flat].all()
    # one screen outcome per mode: the R2_t is that along the mode's own u
    by_mode = core_rows[core_rows["pair"] >= 0].groupby(["mode", "pair"])["r2t_x"].nunique()
    assert (by_mode == 1).all()
    r2 = core_rows[(core_rows["method"] == "estimate") & (core_rows["quantity"] == "theta_P")
                   & (core_rows["window"] == 0.1)].pivot(index="pair", columns="mode", values="r2t_x")
    assert not np.allclose(r2["oracle"], r2["gene-split"])


def test_ofat9_is_analysed_under_both_libraries(ofat9, ofat9_rows):
    rows = ofat9_rows
    check_layout(rows, ofat9.design, 2)
    assert set(rows.loc[rows["pair"] >= 0, "library"]) == {"lib_nondom", "lib_all"}
    assert set(rows.loc[rows["pair"] >= 0, "mode"]) == {"gene-split"}
    assert set(rows.loc[rows["pair"] >= 0, "method"]) == {"estimate", "M1", "M3", "M6"}
    ds = ofat9.dataset(2)
    assert ds.lib_all is not None and not np.allclose(ds.lib_all, ds.lib)
    tr = ofat9.pair_truth(ds.pairs)
    for library, lib in (("lib_nondom", ds.lib), ("lib_all", ds.lib_all)):
        _, order, t, X, ix, iy, st = run_of(ofat9, 2, "gene-split", library)
        np.testing.assert_array_equal(X.toarray(), pl.evaluation_expression(ds.Y[:, ds.n_ordering:], lib).toarray())
        sub = rows[rows["library"] == library]
        tp = pick(sub, method="estimate", quantity="theta_P")
        same(grid(tp, "estimate"), st.stack("theta_p"))
        same(grid(tp, "a_star"), tr.a_p[:, :, 0])                           # both judged against the same truth
        same(pick(sub, method="estimate", quantity="r_res")["estimate"],
             resid.r_res(st.run, X, ix, iy, lib, fit=st.fit))
        m3 = naive.m3(st.run, X, ix, iy, common.rng(dsg.Streams(ds.label).method("M3")), B=B, s=st.orientation(),
                      fit=st.fit)
        same(grid(pick(sub, method="M3"), "p_value"), np.stack([m3.windows[lam].p for lam in rc.WINDOWS], axis=1))
        diag = sub[sub["method"] == rc.DIAGNOSTICS].set_index("quantity")["estimate"]
        assert diag["spearman_lib_u"] == pytest.approx(pl.run_diagnostics(order, ds.donor, lib)["spearman_lib_u"])
    a, b = (pick(rows, method="estimate", quantity="theta_P", library=x)["estimate"].to_numpy()
            for x in ("lib_nondom", "lib_all"))
    assert not np.allclose(a, b)                                            # the closure changes the estimates


def test_rows_go_through_the_record_store(ofat3, tmp_path):
    st = store.Store(tmp_path, dsg.store_label("ofat3"))
    assert store.run(st, 2, lambda r: rc.analyse(ofat3, r, B=4), batch=1) == 2 and st.done() == {0, 1}
    back = st.read()
    assert tuple(back.columns) == rc.COLUMNS and set(back["replicate"]) == {0, 1}
    direct = rc.analyse(ofat3, 1, B=4).sort_values(["method", "unit"], kind="stable", ignore_index=True)
    stored = back[back["replicate"] == 1].reset_index(drop=True)
    assert (stored.dtypes == direct.dtypes).all()
    pd.testing.assert_frame_equal(stored.drop(columns="seconds"), direct.drop(columns="seconds"))
    assert not np.allclose(back.loc[back["replicate"] == 0, "estimate"], stored["estimate"], equal_nan=True)


def test_in_sample_mode_has_point_estimates_only(core_rows):
    rows = core_rows[core_rows["mode"] == "in-sample"]
    assert set(rows["method"]) == {rc.ESTIMATE, rc.DIAGNOSTICS, rc.TIMING}
    pr = rows[rows["pair"] >= 0]
    assert set(pr["quantity"]) == {"theta_P"} and len(pr) == 88 * W
    assert pr["decision"].isna().all() and pr["p_value"].isna().all() and pr["lower"].isna().all()
    assert pr["screened"].notna().all() and pr["s_hat"].notna().all() and pr["landmark"].notna().all()


def test_size_formula_rows_exist_for_the_cells_of_the_key_and_no_others(core, core_rows, ofat9_rows):
    assert not (ofat9_rows["method"] == rc.SIZE_FORMULA).any()
    rows = core_rows[core_rows["method"] == rc.SIZE_FORMULA]
    assert set(rows["mode"]) == {"oracle"} and set(rows["quantity"]) == {"pred_size"}
    cells = set(zip(rows["mechanism"], rows["profile"], rows["bandwidth"], rows["curves"]))
    want = {("M_ident", p, 0.05, "related") for p in dsg.PROFILES}
    want |= {("M_unrel", p, h, "unrelated") for p in dsg.PROFILES for h in (0.025, 0.05, 0.1)}
    want |= {("M_flat", "", h, "unrelated") for h in (0.025, 0.05, 0.1)}
    assert cells == want and len(want) == 11
    per_cell = rows.groupby(["mechanism", "profile", "bandwidth", "window"]).size()        # one row per pair
    assert len(per_cell) == 11 * W
    assert all(n == (8 if key[0] == "M_flat" else 4) for key, n in per_cell.items())
    # M3 runs at the other bandwidths for the three mechanisms, in the oracle mode only
    variant = core_rows[core_rows["variant"] == dsg.SIZE_FORMULA]
    assert set(variant["method"]) == {"M3"} and set(variant["mode"]) == {"oracle"}
    assert set(zip(variant["mechanism"], variant["bandwidth"])) == {
        (m, h) for m in ("M_flat", "M_ident", "M_unrel") for h in (0.025, 0.1)}
    # the predictions equal direct calls
    ds, order, t, X, ix, iy, st = run_of(core, 0, "oracle")
    rng = lambda: common.rng(dsg.Streams(ds.label).method("M3"))
    oracle = core_rows[core_rows["mode"] == "oracle"]
    m3 = naive.m3(st.run, X, ix, iy, rng(), B=B, s=st.orientation(), fit=st.fit)
    un = pick(rows, curves="unrelated", bandwidth=0.05)
    sel = un["pair"].to_numpy()[::W]
    direct = [sf.unrelated_prediction(sf.acf(st.fit.m), m3.acf, ix[sel], iy[sel], lam) for lam in rc.WINDOWS]
    same(grid(un, "estimate"), np.stack([d.size for d in direct], axis=1))
    same(grid(un, "de"), np.stack([d.de for d in direct], axis=1))
    same(grid(un, "v_tot"), np.stack([d.v_shape for d in direct], axis=1))
    same(grid(un, "v_null"), np.stack([d.v_shape_star for d in direct], axis=1))
    rel = pick(rows, curves="related")
    ident = rel["pair"].to_numpy()[::W]
    v_m6 = grid(pick(oracle, method="M6", quantity="theta_P"), "variance")[ident]
    v_null = grid(pick(oracle, method="M3", variant=""), "variance")[ident]
    same(grid(rel, "estimate"), sf.predicted_size(0.0, v_m6, v_null))
    same(grid(rel, "v_tot"), v_m6)
    same(grid(rel, "v_null"), v_null)
    # at another bandwidth: the curves of that bandwidth, their own orientation and their own shuffle curves
    h = 0.025
    v = pick(oracle, method="M3", variant=dsg.SIZE_FORMULA, bandwidth=h)
    pairs = v["pair"].to_numpy()[::W]
    run_h = st.run.at_bandwidth(h)
    fit_h = run_h.fit(X)
    m3h = naive.m3(run_h, X, ix[pairs], iy[pairs], rng(), B=B, fit=fit_h)
    same(grid(v, "p_value"), np.stack([m3h.windows[lam].p for lam in rc.WINDOWS], axis=1))
    same(grid(v, "s_hat"), np.stack([m3h.windows[lam].s for lam in rc.WINDOWS], axis=1))
    stats_h = pl.run_statistics(order, ds.donor, X, ix, iy, h=h)
    same(grid(v, "estimate"), stats_h.stack("theta_p")[pairs])
    un_h = pick(rows, curves="unrelated", bandwidth=h)
    sel_h = un_h["pair"].to_numpy()[::W]
    direct = [sf.unrelated_prediction(sf.acf(fit_h.m), m3h.acf, ix[sel_h], iy[sel_h], lam) for lam in rc.WINDOWS]
    same(grid(un_h, "estimate"), np.stack([d.size for d in direct], axis=1))
    assert not np.allclose(grid(un_h, "estimate"), grid(un, "estimate"))


def test_diagnostics_equal_direct_computation(core, core_rows):
    for mode in ("oracle", "gene-split"):
        ds, order, t, X, ix, iy, st = run_of(core, 0, mode)
        d = core_rows[(core_rows["method"] == rc.DIAGNOSTICS) & (core_rows["mode"] == mode)]
        assert (d["unit"] == mode + ".lib_nondom." + d["quantity"]).all() and (d["pair"] == -1).all()
        v = d.set_index("quantity")["estimate"]
        dg = pl.run_diagnostics(order, ds.donor, ds.lib, time=ds.tau if mode == "oracle" else None,
                                n_lineage=core.lineage.N_L)
        for name in ("cramers_v_donor", "spearman_lib_u", "gap", "d_kish", "n_donors", "top_donor_share"):
            assert v[name] == pytest.approx(dg[name], nan_ok=True)
        assert v["donor_rule_pass"] == float(dg["donor_rule"]["pass"])
        assert v["min_cells_per_tertile"] == pytest.approx(20 * N / core.lineage.N_L)
        assert v["n_cells"] == N and v["n_finite"] == order.n_finite and v["ordering_ok"] == 1
        assert v["n_excluded"] + v["n_nonfinite"] == N - order.n_finite
        assert ("auc_flag" in v.index) == (mode == "gene-split")
        if mode == "gene-split":
            assert v["auc"] == pytest.approx(order.auc) and v["auc_flag"] == float(order.auc_flag)
        else:
            assert v["spearman_u_ustar"] == pytest.approx(1.0)
        # the ordering genes: detection over all cells and R2_t along the mode's u, by the stage's own function
        n_o = ds.n_ordering
        x_o = pl.evaluation_expression(ds.Y[:, :n_o], ds.lib)
        detection = np.asarray((ds.Y[:, :n_o] != 0).sum(axis=0)).ravel() / ds.n
        r2 = ptime.temporal_r2(x_o, order.u, pl.donor_names(ds.donor))[0]
        for q in range(10, 100, 10):
            assert v[f"ordering_detection_d{q}"] == pytest.approx(np.quantile(detection, q / 100))
            assert v[f"ordering_r2t_d{q}"] == pytest.approx(np.nanquantile(r2, q / 100), rel=1e-8, abs=1e-10)
        assert v["ordering_n_r2t"] == np.isfinite(r2).sum()


# ----------------------------------------------------------------------------
# Failures
# ----------------------------------------------------------------------------


def test_a_failure_of_a_method_gives_a_status_and_not_an_exception(core, core_rows, monkeypatch):
    def fails(*args, **kwargs):
        raise np.linalg.LinAlgError("made to fail")

    monkeypatch.setattr(naive, "m6", fails)
    rows = rc.analyse(core, 0, B=B, iaaft_iter=ITER)
    rows, before = (f[f["method"] != rc.TIMING].reset_index(drop=True) for f in (rows, core_rows))
    assert len(rows) == len(before) and list(rows["unit"]) == list(before["unit"])           # the planned rows
    m6 = rows[rows["method"] == "M6"]
    assert len(m6) == 2 * (2 * 88 * W + 88) and (m6["status"] == "failed: LinAlgError").all()
    assert (m6["note"] == "M6: made to fail").all()
    assert m6["decision"].isna().all() and m6[["estimate", "lower", "upper", "covers"]].isna().all().all()
    assert np.isfinite(m6.loc[m6["quantity"] == "theta_P", ["truth_oriented", "s_hat"]]).all().all()  # truths stay
    related = rows[(rows["method"] == rc.SIZE_FORMULA) & (rows["curves"] == "related")]
    assert len(related) == 8 * W and (related["status"] == "failed: LinAlgError").all()        # it rests on M6
    rest = rows[(rows["method"] != "M6") & ~((rows["method"] == rc.SIZE_FORMULA) & (rows["curves"] == "related"))]
    pd.testing.assert_frame_equal(rest, before.loc[rest.index])                              # nothing else moved


def test_m12_on_a_run_with_one_donor_is_untestable(core, core_rows, monkeypatch):
    m12 = core_rows[core_rows["method"] == "M12"]                            # eight donors: an interval per pair
    assert set(m12["status"]) == {rc.DECIDED} and set(m12["note"]) == {""} and (m12["n_draws"] == B).all()
    dataset = rc.Context.dataset

    def one_donor(self, r, timing=False):               # the same dataset with every cell in one donor
        ds = dataset(self, r, timing)
        return dataclasses.replace(ds, donor=np.zeros_like(ds.donor), donors=1)

    monkeypatch.setattr(rc.Context, "dataset", one_donor)
    rows = rc.analyse(core, 0, B=B, iaaft_iter=ITER)
    assert list(rows.loc[rows["method"] != rc.TIMING, "unit"]) == list(
        core_rows.loc[core_rows["method"] != rc.TIMING, "unit"])                         # the planned rows
    m12 = rows[rows["method"] == "M12"]
    # no donor-cluster bootstrap with one donor: the estimate, no interval, the status 'untestable' with its reason
    assert len(m12) == 2 * 88 and set(m12["status"]) == {rc.UNTESTABLE} == {store.UNTESTABLE}
    assert set(m12["note"]) == {rc.FEW_DONORS} and np.isfinite(m12["estimate"]).all() and (m12["n_draws"] == 0).all()
    assert m12[["lower", "upper", "variance", "se"]].isna().all().all()
    assert m12["decision"].isna().all() and m12["covers"].isna().all()
    assert np.isfinite(m12["truth"]).all() and (m12["B"] == B).all()         # the truth and the factors stay
    estimate = rows[(rows["method"] == rc.ESTIMATE) & (rows["quantity"] == rc.R_RES)]
    key = ["mode", "pair"]
    same(m12.sort_values(key)["estimate"], estimate.sort_values(key)["estimate"])       # r_res of the data
    # no other row is untestable, and the other methods have their results on one donor
    rest = rows[rows["method"] != "M12"]
    assert not (rest["status"] == rc.UNTESTABLE).any() and not rest["note"].eq(rc.FEW_DONORS).any()
    for name in ("M3", "M6", "M11"):
        assert set(rest.loc[rest["method"] == name, "status"]) == {rc.DECIDED}, name


def test_a_failed_ordering_a_gene_without_counts_and_an_error_of_the_code(ofat3, monkeypatch):
    base = rc.analyse(ofat3, 0, B=B)
    check_layout(base, ofat3.design, 0)
    assert set(base.loc[base["pair"] >= 0, "method"]) == {"estimate", "M1", "M3", "M6"}
    # a gene without a count: the rows of its pair are 'not finite', the others keep their values
    evaluation = rc.evaluation

    def without_a_gene(ds, library="lib_nondom"):
        X = evaluation(ds, library).tolil()
        X[:, 2 * 5 + 1] = 0.0
        return X.tocsr()

    monkeypatch.setattr(rc, "evaluation", without_a_gene)
    rows = rc.analyse(ofat3, 0, B=B)
    pr = rows[rows["pair"] >= 0]
    odd = pr[pr["status"] != rc.DECIDED]
    assert set(odd["pair"]) == {5} and set(odd["status"]) == {rc.NOT_FINITE}
    assert set(odd["quantity"]) == {"theta_P", "theta_S", "peak_lag", "r_res"} and odd["decision"].isna().all()
    five = pr[pr["pair"] == 5]
    assert (five["screened"] == 0).all() and (five["evaluable"].dropna() == 0).all()
    m1 = pr[(pr["pair"] == 5) & (pr["method"] == "M1")]                      # the legacy score is 0 with p = 1
    assert (m1["status"] == rc.DECIDED).all() and (m1["p_value"] == 1).all() and (m1["expressed"] == 0).all()
    monkeypatch.setattr(rc, "evaluation", evaluation)
    # an ordering that failed: every pair row of the mode carries the failure, with its factors and truths
    ordering = rc.ordering

    def no_ordering(ds, mode):
        order, t = ordering(ds, mode)
        return pl.Ordering(pl.DPT, np.full(ds.n, np.nan), order.cells, status="no_root_state_cells",
                           dpt=np.full(ds.n, np.nan)), np.full(ds.n, np.nan)

    monkeypatch.setattr(rc, "ordering", no_ordering)
    rows = rc.analyse(ofat3, 0, B=B)
    pr = rows[rows["pair"] >= 0]
    assert list(pr["unit"]) == list(base.loc[base["pair"] >= 0, "unit"])
    assert (pr["status"] == "failed: ordering").all() and (pr["note"] == "ordering: no_root_state_cells").all()
    assert pr[["estimate", "p_value", "s_hat", "screened"]].isna().all().all() and pr["decision"].isna().all()
    same(pr["truth"], base.loc[base["pair"] >= 0, "truth"])
    diag = rows[rows["method"] == rc.DIAGNOSTICS].set_index("quantity")
    assert diag.loc["ordering_ok", "estimate"] == 0 and diag.loc["ordering_ok", "note"] == "no_root_state_cells"
    assert "cramers_v_donor" not in diag.index
    monkeypatch.setattr(rc, "ordering", ordering)
    # a method that raises for its data in one of the known ways is a failure of that method only
    def too_few(*args, **kwargs):
        raise ValueError("a run needs at least 3 cells of positive weight with a finite u")

    monkeypatch.setattr(naive, "m3", too_few)
    rows = rc.analyse(ofat3, 0, B=B)
    bad = rows[rows["status"] != rc.DECIDED]
    assert set(bad["method"]) == {"M3"} and set(bad["status"]) == {"failed: ValueError"} and len(bad) == 48 * W
    assert rc.is_method_failure(ZeroDivisionError()) and rc.is_method_failure(FloatingPointError())
    assert not rc.is_method_failure(ValueError("shapes do not match")) and not rc.is_method_failure(KeyError("x"))
    # any other exception is an error of the code and is raised

    def bug(*args, **kwargs):
        raise ValueError("shapes do not match")

    monkeypatch.setattr(naive, "m3", bug)
    with pytest.raises(ValueError, match="shapes do not match"):
        rc.analyse(ofat3, 0, B=B)
