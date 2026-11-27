"""Tests of ``sagmb.sim.leadlag.replicate_mimic``: the rows of one dataset of a mimic design.

Every dataset is small (400 cells of the made-up lineages of ``inputs.synthetic()``, 4 sets per focal pool, 6 or 20
donor halves, 12 draws of M3 and M6, 4 reorderings of the expected placebo curves).  The values of the rows are
compared with the same quantities computed here from the dataset and the labels: the half statistics by plain
calls of ``curves`` and ``theta`` and the inference by ``halfsample.infer``; the placebo ordering by the draws the
labels give.  Nothing is summarised over datasets.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sagmb import common
from sagmb.leadlag import curves as cv
from sagmb.leadlag import halfsample as hs
from sagmb.leadlag import pipeline as pl
from sagmb.leadlag import pseudotime as pt
from sagmb.leadlag import theta as th
from sagmb.sim import store
from sagmb.sim.leadlag import design as dsg
from sagmb.sim.leadlag import dgp, inputs, truth
from sagmb.sim.leadlag import replicate_mimic as rm

N_CELLS, N_SETS, B, N_REORDER = 400, 4, 12, 4
WINDOWS = dsg.WINDOWS
P = 100
HALF_METHODS = ("M7", "M7c", "M8", "M9")


def small(name: str, **halves: int) -> dsg.Design:
    """A mimic design with 400 cells and the numbers of halves given."""
    d = dsg.design(name)
    return dataclasses.replace(d, n=N_CELLS, n_rule="fixed", halves=tuple((k, halves.get(k, s)) for k, s in d.halves))


def frame(rows) -> pd.DataFrame:
    return store.records(rows)


def pick(df: pd.DataFrame, method: str, mode: str, curves: str = "adjusted") -> pd.DataFrame:
    """The rows of a method on a run, by pair and window."""
    sub = df[(df["method"] == method) & (df["mode"] == mode) & (df["curves"] == curves)]
    return sub.sort_values(["pair", "window"], kind="stable").reset_index(drop=True)


def grid(sub: pd.DataFrame, column: str) -> np.ndarray:
    """A column of the rows of every pair at every window as (pairs, windows)."""
    return sub[column].to_numpy(dtype=float).reshape(P, len(WINDOWS))


@pytest.fixture(scope="module")
def inp():
    return inputs.synthetic()


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return tmp_path_factory.mktemp("leadlag_mimic")


def context(name: str, inp, root, **halves: int) -> rm.Context:
    return rm.prepare(small(name, **halves), inp, root, n_sets=N_SETS, B=B, n_reorder=N_REORDER)


@pytest.fixture(scope="module")
def ctx(inp, root):
    return context("mimic_B_plasma", inp, root, donor=6)


@pytest.fixture(scope="module")
def rows(ctx):
    return frame(rm.analyse(ctx, 0))


@pytest.fixture(scope="module")
def mono(inp, root):
    return frame(rm.analyse(context("mimic_mono_macro", inp, root, donor=6, cell=4), 0))


@pytest.fixture(scope="module")
def dataset(ctx):
    """Replicate 0 generated here, with x of the focal genes and the pair indices."""
    pairs = rm.replicate_pairs(ctx, 0)
    ds = dgp.dataset(ctx.design, 0, ctx.params, ctx.lineage, pairs=pairs)
    X = pl.evaluation_expression(ds.Y[:, ds.n_ordering:], ds.lib)
    return ds, X, 2 * np.arange(P), 2 * np.arange(P) + 1, truth.lookup(ctx.truths, pairs)


def rank_time(t, cells) -> np.ndarray:
    """u = (midrank - 1/2) / n of ``t`` within ``cells``, NaN for the other cells."""
    u = np.full(t.size, np.nan)
    u[cells] = (stats.rankdata(t[cells]) - 0.5) / cells.size
    return u


def run_values(u, donor, X, ix, iy, s=None, adjust=True):
    """The fit of every focal gene along ``u`` and the pair statistics at the three windows."""
    fit = cv.Run(u, donor, dsg.H, adjust=adjust).fit(X)
    st = th.pair_statistics_windows(fit.m, ix, iy, WINDOWS, s=s)
    return fit, {name: np.stack([getattr(st[lam], name) for lam in WINDOWS], axis=-1)
                 for name in ("theta_p", "theta_s", "s")}


def half_values(orders, donor, X, ix, iy, s_hat, adjust=True):
    """theta_P, theta_S (halves, pairs, windows) and Delta_half (halves, pairs) along the u of each half."""
    s = {lam: s_hat[:, w] for w, lam in enumerate(WINDOWS)}
    out = {"theta_p": [], "theta_s": [], "delta_half": []}
    for u in orders:
        fit, st = run_values(u, donor, X, ix, iy, s, adjust)
        out["theta_p"].append(st["theta_p"])
        out["theta_s"].append(st["theta_s"])
        out["delta_half"].append(th.delta_half(cv.half_rise_position(fit.m), ix, iy))
    return {k: np.stack(v) for k, v in out.items()}


# ----------------------------------------------------------------------------
# prepare
# ----------------------------------------------------------------------------


def test_prepare_saves_the_parameter_sets_and_a_full_size_design_takes_those_of_its_mimic(ctx, inp, root):
    assert dgp.params_path(root, "mimic_B_plasma").exists()
    assert rm.prepare(ctx.design, inp, root, n_sets=N_SETS, B=B, n_reorder=N_REORDER) is ctx      # kept per process
    assert rm.params_root(root / dgp.PARAMS_DIR) == rm.params_root(root) == root
    full = context("fullmimic_B_plasma", inp, root, donor=6)
    assert dgp.params_path(root, "fullmimic_B_plasma").exists()
    assert (full.params.design, full.params.sets, full.params.n_sets) == ("fullmimic_B_plasma", "mimic_B_plasma", 4)
    np.testing.assert_array_equal(full.params.ordering.a, ctx.params.ordering.a)
    for key, tr in ctx.truths.items():                  # the same law, so the same truths
        np.testing.assert_allclose(full.truths[key].a_p, tr.a_p, rtol=0, atol=1e-12)
        assert tr.bandwidths == (dsg.H,) and tr.windows == WINDOWS and len(tr) == N_SETS
    again = rm.design_params("fullmimic_B_plasma", inp["B_plasma"], root)                         # read, not built
    np.testing.assert_array_equal(again.target[("pulse", "M_aff")].a, full.params.target[("pulse", "M_aff")].a)
    with pytest.raises(ValueError):
        rm.prepare("core", inp, root)


def test_a_replicate_takes_its_sets_modulo_a_reduced_pool_and_a_timing_dataset_its_own_label(ctx):
    pairs, layout = rm.replicate_pairs(ctx, 3), dsg.pairs("mimic_B_plasma", 3)
    assert [p.tf_set for p in pairs] == [q.tf_set % N_SETS for q in layout]
    assert [(p.index, p.mechanism, p.profile) for p in pairs] == [(q.index, q.mechanism, q.profile) for q in layout]
    timing, rep = rm.load_dataset(ctx, 0, timing=True), rm.load_dataset(ctx, 0)
    assert timing.label == "sim.leadlag.mimic_B_plasma.timing0" and rep.label == "sim.leadlag.mimic_B_plasma.rep000"
    assert timing.n == rep.n == N_CELLS and timing.X.shape == (N_CELLS, 2 * P) and rep.eta is None
    assert not np.array_equal(timing.u_star, rep.u_star)
    assert rm.load_dataset(ctx, 0, keep_rates=True).eta.shape == (N_CELLS, 2 * P)


# ----------------------------------------------------------------------------
# The rows of a dataset
# ----------------------------------------------------------------------------


def test_the_rows_are_the_documented_layout(ctx, rows, tmp_path):
    assert set(rows["method"]) == {"M7", "M8", "M9", "M6", "M3", rm.DATASET}
    assert not rows.duplicated(["method", "unit"]).any() and set(rows["status"]) == {store.DECIDED}
    full = pick(rows, "M7", dsg.GENE_SPLIT)
    assert len(full) == P * len(WINDOWS)
    assert full["unit"].iloc[4] == "gene-split.p001.L010" and full["window"].iloc[4] == 0.1
    assert pick(rows, "M7", dsg.TWO_GROUP, "unadjusted")["unit"].iloc[0] == "two-group.unadjusted.p000.L005"
    layout = dsg.pairs("mimic_B_plasma", 0)
    for column in ("mechanism", "profile", "cell"):
        assert full[column].tolist()[::3] == [getattr(p, column) for p in layout]
    assert full["delay0"].sum() == 3 * 64 and set(full["bandwidth"]) == {dsg.H} and set(full["halves"]) == {"donor"}
    assert (full["rates_are_sizes"] == 0).all() and full["by_convention"].sum() == 3 * 4      # the M_flat pairs
    assert (full["primary_set"] == ((full["screened"] == 1) | (full["mechanism"] == "M_flat"))).all()
    half = rm.PAIR_COLUMNS + rm.RUN_COLUMNS + rm.TRUTH_COLUMNS + rm.INFERENCE_COLUMNS
    expected = {"M7": half + rm.COMPARATOR_COLUMNS + rm.PEAK_COLUMNS, "M8": half, "M9": half,
                "M6": rm.PAIR_COLUMNS + rm.RUN_COLUMNS + rm.TRUTH_COLUMNS + rm.M6_COLUMNS,
                "M3": rm.PAIR_COLUMNS + rm.RUN_COLUMNS + rm.TRUTH_COLUMNS + rm.M3_COLUMNS}
    for mode in ctx.design.modes:
        for method, columns in expected.items():
            sub = pick(rows, method, mode)
            assert set(columns) <= set(sub.columns), method
            unused = {c for c in columns if sub[c].isna().all()}
            allowed = {"window", "a_star", "s_true", "s_hat", "s_differs", "a_hat"} if method == "M9" else set()
            assert unused <= allowed | {"sign_error", "sign_error_oriented"}, (method, unused)
            assert set(sub["design_row"]) == {rm.FIRST if method in ("M6", "M3") else rm.ALL}
            assert "note" not in sub.columns or sub["note"].isna().all()
    placebo = pick(rows, "M7", dsg.TWO_GROUP).dropna(axis=1, how="all")
    assert set(rm.EXPECTED_COLUMNS + rm.EXPECTED_TEST_COLUMNS) <= set(placebo.columns)
    # M8 for the pairs whose TF is of estimated landmark class, M9 for those with two monotone genes
    for mode in ctx.design.modes:
        m7 = pick(rows, "M7", mode)
        landmark = m7["landmark"].to_numpy()[::3] == 1
        monotone = m7["both_monotone"].to_numpy()[::3] == 1
        assert sorted(set(pick(rows, "M8", mode)["pair"])) == np.flatnonzero(landmark).tolist()
        assert len(pick(rows, "M8", mode)) == 3 * landmark.sum()
        m9 = rows[(rows["method"] == "M9") & (rows["mode"] == mode)]
        assert sorted(m9["pair"]) == np.flatnonzero(monotone).tolist() and m9["window"].isna().all()
        assert set(m9["quantity"]) == {rm.DELTA_HALF} and set(pick(rows, "M8", mode)["quantity"]) == {rm.THETA_S}
    st = store.Store(tmp_path, dsg.store_label("mimic_B_plasma"))
    st.write([0], rows)
    back = st.read()
    assert back.shape == rows.shape and st.done() == {0}


def test_a_second_call_gives_the_same_rows(ctx, rows):
    again = frame(rm.analyse(ctx, 0))
    keep = [c for c in rows.columns if not c.startswith("seconds")]
    assert list(again.columns) == list(rows.columns) and len(keep) < len(rows.columns)
    pd.testing.assert_frame_equal(again[keep], rows[keep], check_exact=True)


def test_m7_m8_and_m9_equal_halfsample_infer_on_half_statistics_computed_here(ctx, rows, dataset):
    ds, X, ix, iy, tr = dataset
    cells = np.arange(ds.n)
    fit, full = run_values(rank_time(ds.u_star, cells), ds.donor, X, ix, iy)
    s_hat = full["s"]
    halves = pl.donor_halves(ds.donor, 6, common.rng("sim.leadlag.mimic_B_plasma.rep000.halves"))
    assert len(halves) == 6
    hv = half_values([rank_time(ds.u_star, h.cells) for h in halves], ds.donor, X, ix, iy, s_hat)
    r = np.array([len(h.donors) / (ds.donors - len(h.donors)) for h in halves])
    df = hs.reference_df(np.bincount(ds.donor))
    m7 = pick(rows, "M7", dsg.ORACLE)
    inf = hs.infer(full["theta_p"], hv["theta_p"], r, df, null=s_hat * tr.a_p[:, :, 0])
    close = dict(rtol=1e-9, atol=1e-11, equal_nan=True)
    for column, value in (("estimate", inf.estimate), ("variance", inf.variance), ("se", inf.se),
                          ("lower", inf.ref().lower), ("upper", inf.ref().upper), ("p_value", inf.ref().p),
                          ("p_truth", inf.ref().p_null), ("covers", inf.ref().covers),
                          ("n_finite_halves", inf.n_finite), ("lower_donors", inf.ref("donors").lower),
                          ("p_value_satterthwaite", inf.ref("satterthwaite").p),
                          ("upper_normal", inf.ref("normal").upper), ("p_truth_normal", inf.ref("normal").p_null)):
        np.testing.assert_allclose(grid(m7, column), value, err_msg=column, **close)
    assert set(m7["df"]) == {df["kish"]} and set(m7["df_donors"]) == {ds.donors - 1.0} and set(m7["n_halves"]) == {6}
    assert np.isinf(m7["df_normal"]).all() and inf.estimable.all()
    # one pair in full: the interval is the estimate -+ t sqrt(V), and V the weighted mean of squared deviations
    row = m7[(m7["pair"] == 9) & (m7["window"] == 0.1)].iloc[0]
    theta_h = hv["theta_p"][:, 9, 1]
    v = np.mean(r * (theta_h - theta_h.mean()) ** 2)
    crit = stats.t.ppf(0.975, df["kish"])
    np.testing.assert_allclose([row["variance"], row["lower"], row["upper"]],
                               [v, row["estimate"] - crit * np.sqrt(v), row["estimate"] + crit * np.sqrt(v)], rtol=1e-9)
    # M8 on theta_S of the landmark pairs, M9 on Delta_half of the pairs with two monotone genes
    cls = cv.monotonicity_class(fit.m)[0]
    landmark = cls[ix] == cv.LANDMARK
    inf8 = hs.infer(np.where(landmark[:, None], full["theta_s"], np.nan), hv["theta_s"], r, df,
                    null=s_hat * tr.a_s[:, :, 0])
    m8 = pick(rows, "M8", dsg.ORACLE)
    for column, value in (("estimate", inf8.estimate), ("variance", inf8.variance), ("upper", inf8.ref().upper),
                          ("p_truth", inf8.ref().p_null), ("truth_oriented", inf8.null)):
        np.testing.assert_allclose(m8[column].to_numpy().reshape(-1, 3), value[landmark], err_msg=column, **close)
    both = (cls[ix] == cv.MONOTONE) & (cls[iy] == cv.MONOTONE)
    delta = th.delta_half(cv.half_rise_position(fit.m), ix, iy)
    inf9 = hs.infer(np.where(both, delta, np.nan), hv["delta_half"], r, df, null=tr.delta_half[:, 0])
    m9 = rows[(rows["method"] == "M9") & (rows["mode"] == dsg.ORACLE)].sort_values("pair")
    assert both.any() and landmark.any()
    for column, value in (("estimate", inf9.estimate), ("variance", inf9.variance), ("lower", inf9.ref().lower),
                          ("p_value", inf9.ref().p), ("p_truth", inf9.ref().p_null), ("truth", tr.delta_half[:, 0]),
                          ("truth_oriented", tr.delta_half[:, 0]), ("truth_sec", tr.delta_half_sec)):
        np.testing.assert_allclose(m9[column].to_numpy(dtype=float), value[both], err_msg=column, **close)
    np.testing.assert_array_equal(m9["both_monotone_true"].to_numpy(), tr.both_monotone[both, 0].astype(float))


def test_the_oriented_truth_uses_s_hat(ctx, rows, dataset):
    tr = dataset[4]
    n_flipped = 0
    for mode in ctx.design.modes:
        m7 = pick(rows, "M7", mode)
        s_hat, a_star = grid(m7, "s_hat"), grid(m7, "a_star")
        np.testing.assert_array_equal(a_star, tr.a_p[:, :, 0])
        np.testing.assert_array_equal(grid(m7, "truth_oriented"), np.where(a_star == 0, 0.0, s_hat * a_star))
        np.testing.assert_array_equal(grid(m7, "truth"), tr.theta_p[:, :, 0])
        np.testing.assert_array_equal(grid(m7, "truth_sec"), tr.theta_p_sec)
        np.testing.assert_array_equal(grid(m7, "a_hat"), grid(m7, "estimate") * s_hat)
        differs = grid(m7, "s_differs")
        np.testing.assert_array_equal(differs[np.isfinite(differs)], (s_hat != tr.s[:, :, 0])[np.isfinite(differs)])
        # the interval is judged against s_hat A*, also where s_hat is not s_true
        est = grid(m7, "estimable") == 1
        inside = (grid(m7, "lower") <= s_hat * a_star) & (s_hat * a_star <= grid(m7, "upper"))
        np.testing.assert_array_equal(grid(m7, "covers")[est], inside[est].astype(float))
        flipped = (s_hat != tr.s[:, :, 0]) & (a_star != 0)      # the orientation is not that of the truth curves
        n_flipped += int(flipped.sum())
        assert (differs[flipped] == 1).all()
        np.testing.assert_array_equal(grid(m7, "truth_oriented")[flipped], -grid(m7, "truth")[flipped])
        signs = grid(m7, "sign_error")[flipped] + grid(m7, "sign_error_oriented")[flipped]
        np.testing.assert_array_equal(signs, 1.0)       # wrong against one of the two truths, right against the other
        m8 = pick(rows, "M8", mode)
        np.testing.assert_allclose(m8["truth_oriented"], np.where(m8["a_star"] == 0, 0.0, m8["s_hat"] * m8["a_star"]),
                                   rtol=0, atol=0)
    assert n_flipped > 0                                # the dataset has such pairs
    cols = rm.truth_columns(np.array([0.2, 0.2, 0.0, 0.0]), np.array([1.0, 1.0, np.nan, 1.0]),
                            np.array([0.2, 0.2, 0.0, 0.0]), np.array([0.1, 0.1, 0.0, 0.0]),
                            np.array([-1.0, 1.0, 1.0, np.nan]))
    np.testing.assert_array_equal(cols["truth_oriented"], [-0.2, 0.2, 0.0, 0.0])
    np.testing.assert_array_equal(cols["truth"], [0.2, 0.2, 0.0, 0.0])
    np.testing.assert_array_equal(cols["s_differs"], [1.0, 0.0, np.nan, np.nan])
    np.testing.assert_array_equal(cols["truth_defined"], [1.0, 1.0, 1.0, 1.0])


def test_the_sign_error_is_the_wrong_sign_against_a_truth_that_is_not_zero(rows):
    out = rm.sign_error([0.3, -0.3, 0.3, 0.0, 0.3, np.nan], [0.1, 0.1, -0.1, 0.1, 0.0, 0.1])
    np.testing.assert_array_equal(out, [0.0, 1.0, 1.0, np.nan, np.nan, np.nan])
    sub = rows[rows["method"].isin(("M7", "M8", "M3", "M6")) & (rows["truth"] != 0) & rows["truth"].notna()]
    np.testing.assert_array_equal(sub["sign_error"], (sub["estimate"] * sub["truth"] < 0).astype(float))
    np.testing.assert_array_equal(sub["sign_error_oriented"],
                                  (sub["estimate"] * sub["truth_oriented"] < 0).astype(float))
    ident = rows[rows["method"].isin(("M7", "M3")) & (rows["mechanism"] == "M_ident") & (rows["curves"] == "adjusted")
                 & (rows["mode"] != dsg.TWO_GROUP)]
    assert len(ident) and ident["sign_error"].isna().all() and (ident["truth"] == 0).all()     # no type-S outcome


def test_coverage_and_the_rejection_of_the_truth_are_complementary_at_005(rows, mono):
    for df in (rows, mono):
        sub = df[df["method"].isin(HALF_METHODS) & (df["truth_defined"] == 1)]
        assert len(sub) > 1500 and (sub["estimable"] == 1).all()
        np.testing.assert_array_equal(sub["covers"] + sub["reject_truth_05"], 1.0)
        np.testing.assert_array_equal(sub["not_covered"], 1.0 - sub["covers"])
        for token, level in rm.LEVELS.items():
            np.testing.assert_array_equal(sub[f"reject_truth_{token}"], (sub["p_truth"] <= level).astype(float))
        np.testing.assert_array_equal(sub["decision"].astype(float), (sub["p_value"] <= 0.05).astype(float))
        m7 = sub[sub["method"] == "M7"]
        for ref in rm.COMPARATORS:
            np.testing.assert_array_equal(m7[f"not_covered_{ref}"], (m7[f"p_truth_{ref}"] <= 0.05).astype(float))
            np.testing.assert_array_equal(m7[f"decision_{ref}"], (m7[f"p_value_{ref}"] <= 0.05).astype(float))
        placebo = m7[m7["mode"] == dsg.TWO_GROUP]
        np.testing.assert_array_equal(placebo["covers_expected"] + placebo["reject_expected_05"], 1.0)
        np.testing.assert_array_equal(placebo["reject_expected_05"], (placebo["p_expected"] <= 0.05).astype(float))


def test_a_pair_that_is_not_estimable_is_flagged_decided_and_not_covered(ctx, monkeypatch):
    kept = pl.OracleOrderings.half

    def half(self, h, rng=None):                        # one of the six halves has no ordering
        if h.half_id == 2:
            raise ValueError("forced")
        return kept(self, h, rng)

    monkeypatch.setattr(pl.OracleOrderings, "half", half)
    df = frame(rm.analyse(ctx, 100))                    # 5 of 6 halves: S' < 0.9 S for every pair
    assert set(df["status"]) == {store.DECIDED} and set(df["method"]) == {"M7", "M8", "M9", rm.DATASET}
    lost = df[df["method"].isin(HALF_METHODS) & (df["mode"] == dsg.ORACLE)]
    assert len(lost) > 300 and set(lost["n_halves"]) == {6.0} and set(lost["n_finite_halves"]) == {5.0}
    for column, value in (("estimable", 0.0), ("covers", 0.0), ("not_covered", 1.0), ("reject_truth_05", 0.0),
                          ("reject_truth_001", 0.0), ("not_covered_normal", 1.0), ("decision_donors", 0.0)):
        assert set(lost[column].dropna()) == {value}, column
    assert (lost["decision"] == 0).all() and lost[["lower", "upper", "p_value", "p_truth"]].isna().all().all()
    assert np.isfinite(lost["estimate"]).all() and np.isfinite(lost["variance"]).all()
    other = df[df["method"].isin(HALF_METHODS) & (df["mode"] == dsg.GENE_SPLIT)]
    assert (other["estimable"] == 1).all() and set(other["n_finite_halves"]) == {6.0}
    summary = df[df["method"] == rm.DATASET].set_index("unit")
    assert summary.loc[dsg.ORACLE, "n_halves_failed_donor"] == 1 and summary.loc[dsg.ORACLE, "n_halves_donor"] == 6
    assert summary.loc[dsg.GENE_SPLIT, "n_halves_failed_donor"] == 0


def test_a_failed_dpt_of_one_half_leaves_the_half_among_the_s_halves(inp, root, monkeypatch):
    ctx20 = context("fullmimic_B_plasma", inp, root, donor=20)
    kept, calls = pt.run_dpt, []

    def run_dpt(x, *args, **kw):
        calls.append(x.shape[0])
        if len(calls) == 5:                             # the full data first, then the halves: the fourth half
            raise RuntimeError("forced")
        return kept(x, *args, **kw)

    monkeypatch.setattr(pt, "run_dpt", run_dpt)
    df = frame(rm.analyse(ctx20, 0))
    assert len(calls) == 21 and calls[0] == N_CELLS and max(calls[1:]) < N_CELLS
    assert set(df["status"]) == {store.DECIDED}
    m7 = pick(df, "M7", dsg.GENE_SPLIT)
    assert set(m7["n_halves"]) == {20.0} and set(m7["n_finite_halves"]) == {19.0}       # 19 >= 0.9 x 20
    assert (m7["estimable"] == 1).all() and np.isfinite(m7["lower"]).all()
    summary = df[df["method"] == rm.DATASET].iloc[0]
    assert summary["n_halves_failed_donor"] == 1 and summary["n_halves_donor"] == 20 and summary["extras"] == 0


def test_a_failed_full_data_run_gives_the_planned_rows_with_the_failure(ctx, monkeypatch):
    def full(self, rng=None):
        raise RuntimeError("forced")

    monkeypatch.setattr(pl.DPTOrderings, "full", full)
    df = frame(rm.analyse(ctx, 100))
    failed = df[df["mode"] == dsg.GENE_SPLIT]
    assert set(failed["status"]) == {"failed: RuntimeError"} and set(failed["method"]) == {"M7", rm.DATASET}
    assert set(failed["note"]) == {"ordering: forced"}
    assert len(failed) == 3 * P + 1 and failed["estimate"].isna().all() and failed["decision"].isna().all()
    assert "screened" not in failed.dropna(axis=1, how="all").columns
    assert set(df[df["mode"] == dsg.ORACLE]["status"]) == {store.DECIDED}


def _forced(*args, **kwargs):
    raise ValueError("forced")


@pytest.mark.parametrize("module, name, note", [
    (truth, "two_group_truth", "placebo truth: forced"),                # the truth and theta_expected
    (pl.TwoGroupOrderings, "half", "placebo orderings: forced"),        # the placebo order of a half
])
def test_a_data_error_in_the_placebo_block_keeps_the_rows_of_the_modes(ctx, rows, monkeypatch, module, name, note):
    monkeypatch.setattr(module, name, _forced)
    df = frame(rm.analyse(ctx, 0))                      # no exception: the dataset is stored and the shard goes on
    placebo, before = df[df["mode"] == dsg.TWO_GROUP], rows[rows["mode"] == dsg.TWO_GROUP]
    lost, planned = (f[f["method"] != rm.DATASET] for f in (placebo, before))
    # every planned placebo row of both curve variants, in the same order, with the failure and no value
    assert len(lost) == 2 * 2 * 3 * P and list(lost["unit"]) == list(planned["unit"])
    assert list(lost["method"]) == list(planned["method"]) and list(lost["curves"]) == list(planned["curves"])
    assert set(lost["status"]) == {"failed: ValueError"} and set(lost["note"]) == {note}
    assert set(lost["design_row"]) == {rm.FIRST} and list(lost["halves"]) == list(planned["halves"])
    for column in ("estimate", "decision", "p_value", "truth_oriented", "theta_expected", "screened"):
        assert column not in lost.columns or lost[column].isna().all(), column
    for column in ("pair", "mechanism", "profile", "delay0", "window"):              # the columns of the pair stay
        assert list(lost[column]) == list(planned[column]), column
    data = placebo[placebo["method"] == rm.DATASET]
    assert len(data) == 1 and data["status"].iloc[0] == "failed: ValueError" and data["note"].iloc[0] == note
    assert data["extras"].iloc[0] == 1 and data["n_cells"].iloc[0] == N_CELLS
    # the rows of the two modes, the rows of the rules among them, are those of the run without the error
    kept, same = df[df["mode"] != dsg.TWO_GROUP], rows[rows["mode"] != dsg.TWO_GROUP]
    names = [c for c in kept.columns if c in same.columns and not c.startswith("seconds")]
    assert {c for c in same.columns if c not in kept.columns and same[c].notna().any()} == set()
    assert kept[[c for c in kept.columns if c not in same.columns]].isna().all().all()   # 'note': the placebo's
    pd.testing.assert_frame_equal(kept[names].reset_index(drop=True), same[names].reset_index(drop=True),
                                  check_dtype=False)
    pool = kept[(kept["method"] == "M7") & (kept["mode"] == dsg.GENE_SPLIT) & (kept["pool_delay0"] == 1)]
    assert len(pool) > 0 and set(pool["status"]) == {store.DECIDED} and pool["not_covered"].notna().all()


def test_a_data_error_of_the_pseudo_state_labels_gives_failure_rows_and_no_exception(ctx, monkeypatch):
    def overlap(root, terminal):
        raise ValueError("the root and the terminal mask have one shape and share no cell")

    monkeypatch.setattr(pl, "state_labels", overlap)
    df = frame(rm.analyse(ctx, 0))
    note = "pseudo-states: the root and the terminal mask have one shape and share no cell"
    assert set(df["status"]) == {"failed: ValueError"} and set(df["note"]) == {note}
    assert set(df["method"]) == {"M7", "M6", "M3", rm.DATASET}                  # the planned rows: no M8, no M9
    for mode in ctx.design.modes:                       # as after a failed full-data run: the columns of the pair
        sub = df[(df["mode"] == mode) & (df["method"] != rm.DATASET)]
        assert sorted(sub["method"].value_counts().items()) == [("M3", 3 * P), ("M6", 3 * P), ("M7", 3 * P)]
        assert "screened" not in sub.dropna(axis=1, how="all").columns and sub["estimate"].isna().all()
        assert set(sub.loc[sub["method"] == "M7", "design_row"]) == {rm.ALL} and sub["delay0"].sum() == 3 * 3 * 64
    placebo = df[(df["mode"] == dsg.TWO_GROUP) & (df["method"] != rm.DATASET)]
    assert len(placebo) == 2 * 2 * 3 * P and set(placebo["curves"]) == {"adjusted", "unadjusted"}
    summary = df[df["method"] == rm.DATASET].set_index("unit")
    assert sorted(summary.index) == sorted([*ctx.design.modes, dsg.TWO_GROUP]) and (summary["extras"] == 1).all()
    assert summary.loc[dsg.GENE_SPLIT, "ordering_status"] == "ok"               # the ordering itself was made


def test_the_landmark_pool_follows_the_estimated_class(ctx, rows, dataset):
    ds, X, ix, iy, _ = dataset
    fit = cv.Run(rank_time(ds.u_star, np.arange(ds.n)), ds.donor, dsg.H).fit(X)
    cls = cv.monotonicity_class(fit.m)[0].astype(float)
    m7 = pick(rows, "M7", dsg.ORACLE).iloc[::3]
    assert m7["cls_x"].tolist() == cls[ix].tolist() and m7["cls_y"].tolist() == cls[iy].tolist()
    estimated = (m7["cls_x"] == cv.LANDMARK).to_numpy()
    by_design, by_truth = (m7["profile"] == "pulse").to_numpy(), (m7["cls_x_true"] == cv.LANDMARK).to_numpy()
    delay0, screened = m7["delay0"].to_numpy() == 1, m7["screened"].to_numpy() == 1
    assert (estimated != by_design)[delay0].any() and (estimated != by_truth)[delay0].any()
    np.testing.assert_array_equal(m7["landmark"].to_numpy() == 1, estimated)
    np.testing.assert_array_equal(m7["both_monotone"].to_numpy() == 1,
                                  (cls[ix] == cv.MONOTONE) & (cls[iy] == cv.MONOTONE))
    np.testing.assert_array_equal(m7["pool_landmark"].to_numpy() == 1, delay0 & screened & estimated)
    np.testing.assert_array_equal(m7["pool_delay0"].to_numpy() == 1, delay0 & screened)
    assert delay0.sum() == 64 and [p.mechanism in dsg.DELAY0 for p in dsg.pairs("mimic_B_plasma", 0)] == delay0.tolist()
    m8 = pick(rows, "M8", dsg.ORACLE)
    assert sorted(set(m8["pair"])) == np.flatnonzero(estimated).tolist()
    np.testing.assert_array_equal(m8["pool_landmark"].to_numpy() == 1,
                                  (delay0 & screened)[m8["pair"].to_numpy(dtype=int)])
    # the screen is that of the run: detection in at least 10% of the cells and R2_t >= 0.01 along its u
    detected = np.asarray((X != 0).sum(axis=0)).ravel() * 10 >= ds.n
    ok = detected & (fit.r2 >= 0.01)
    np.testing.assert_array_equal(screened, ok[ix] & ok[iy])


def test_the_dataset_rows_hold_the_design_diagnostics(ctx, rows, dataset):
    ds = dataset[0]
    summary = rows[rows["method"] == rm.DATASET].set_index("unit")
    assert list(summary.index) == [dsg.ORACLE, dsg.GENE_SPLIT, dsg.TWO_GROUP]
    lin = ctx.lineage
    for mode in ctx.design.modes:
        row, m7 = summary.loc[mode], pick(rows, "M7", mode).iloc[::3]
        assert (row["n_cells"], row["n_pairs"], row["n_delay0"], row["extras"]) == (N_CELLS, P, 64, 1)
        assert row["n_delay0_screened"] == m7["pool_delay0"].sum()
        assert row["n_landmark_pool"] == m7["pool_landmark"].sum()
        assert row["share_screened_delay0"] == m7["pool_delay0"].sum() / 64
        assert row["share_landmark_delay0"] == (m7["landmark"] * m7["delay0"]).sum() / 64
        assert row["share_screened_design"] == lin.q_pass and row["share_landmark_design"] == 0.5
        assert row["min_cells_per_tertile"] == 20 * N_CELLS / lin.N_L and row["min_cells_key"] == 20
        assert row["n_left_out"] == N_CELLS - row["n_finite"] == row["n_excluded"] + row["n_nonfinite"]
        assert row["df_kish"] == m7["df"].iloc[0] and row["n_halves_donor"] == 6
        assert row["donor_rule_pass"] == float(row["n_donors_meeting"] >= 8)
        assert -1 <= row["spearman_half_min_donor"] <= row["spearman_half_median_donor"] <= 1
        assert row["seconds_total"] >= row["seconds_halves_donor"] > 0
    oracle = summary.loc[dsg.ORACLE]
    assert oracle["spearman_half_min_donor"] == pytest.approx(1.0, abs=1e-12)     # u* ranked again: the same order
    u = rank_time(ds.u_star, np.arange(ds.n))
    np.testing.assert_allclose(oracle["spearman_lib_u"], stats.spearmanr(ds.lib, u)[0], rtol=1e-12)
    np.testing.assert_allclose(oracle["cramers_v_donor"], pt.cramers_v(ds.donor, np.minimum((u * 10).astype(int), 9)))
    np.testing.assert_allclose(oracle["d_kish"], ds.n ** 2 / (np.bincount(ds.donor) ** 2).sum())
    assert oracle["spearman_u_ustar"] == pytest.approx(1.0, abs=1e-12)
    assert 0.5 < summary.loc[dsg.GENE_SPLIT, "spearman_u_ustar"] < 1 and summary.loc[dsg.GENE_SPLIT, "n_hvg"] > 3
    # fidelity: deciles of detection and of R2_t of the ordering genes (R2_t by the function of the S1 stage)
    counts = ds.Y[:, :ds.n_ordering]
    detection = np.asarray((counts != 0).sum(axis=0)).ravel() / ds.n
    r2 = pt.temporal_r2(pl.evaluation_expression(counts, ds.lib), u, pl.donor_names(ds.donor))[0]
    have = np.isfinite(r2)
    for q in rm.DECILES:
        np.testing.assert_allclose(oracle[f"ordering_detection_d{q}"], np.quantile(detection, q / 100), rtol=1e-12)
        np.testing.assert_allclose(oracle[f"ordering_r2t_d{q}"], np.quantile(r2[have], q / 100), rtol=1e-6, atol=1e-9)
    assert oracle["ordering_n_r2t"] == have.sum() <= ds.n_ordering
    passes = (detection * 10 >= 1) & have & (np.where(have, r2, 0) >= 0.01)
    np.testing.assert_allclose(oracle["ordering_screen_share"], passes.mean(), rtol=1e-12)
    # the share of focal TF centres in the gap window: the 96 TFs with a profile
    pairs = rm.replicate_pairs(ctx, 0)
    centres = np.array([ctx.params.tf[p.profile].shape.centre[p.tf_set] for p in pairs if p.profile])
    inside = int(((centres >= lin.gap_u[0]) & (centres <= lin.gap_u[1])).sum())
    assert rm.gap_share(ctx, pairs) == (96, inside) and oracle["n_tf_centres_in_gap"] == inside
    wide = dataclasses.replace(ctx, lineage=dataclasses.replace(lin, gap_u=(0.29, 0.61)))
    assert rm.gap_share(wide, pairs) == (96, 96)
    assert summary.loc[dsg.TWO_GROUP, "n_reorder"] == N_REORDER and summary.loc[dsg.TWO_GROUP, "design_row"] == rm.FIRST


# ----------------------------------------------------------------------------
# The first-100 rule, the M7c arm, the placebo
# ----------------------------------------------------------------------------


def test_the_first_100_datasets_also_run_m6_m3_and_the_placebo(ctx, rows, inp, root):
    assert rm.has_extras("mimic_B_plasma", 99) and not rm.has_extras("mimic_B_plasma", 100)
    assert rm.has_extras("mimic_mono_macro", 49) and not rm.has_extras("fullmimic_B_plasma", 0)
    later = frame(rm.analyse(ctx, 100))
    assert set(later["method"]) == {"M7", "M8", "M9", rm.DATASET} and set(later["mode"]) == set(ctx.design.modes)
    assert set(later["design_row"]) == {rm.ALL} and (later[later["method"] == rm.DATASET]["extras"] == 0).all()
    first = rows[rows["design_row"] == rm.FIRST]
    assert set(first["method"]) == {"M6", "M3", "M7", rm.DATASET}
    assert set(first[first["method"] == "M7"]["mode"]) == {dsg.TWO_GROUP}
    assert set(rows[rows["mode"] == dsg.TWO_GROUP]["design_row"]) == {rm.FIRST}
    for mode in ctx.design.modes:                       # M6: V_M6, its interval, and V_M7 / V_M6
        m6, m7, m3 = pick(rows, "M6", mode), pick(rows, "M7", mode), pick(rows, "M3", mode)
        np.testing.assert_array_equal(m6["estimate"], m7["estimate"])
        np.testing.assert_array_equal(m3["estimate"], m7["estimate"])
        np.testing.assert_array_equal(m6["v_m7"], m7["variance"])
        np.testing.assert_allclose(m6["v_ratio"], m7["variance"] / m6["variance"], rtol=1e-12)
        np.testing.assert_allclose(m6["se"] ** 2, m6["variance"], rtol=1e-12)
        assert set(m6["n_draws"]) == set(m3["n_draws"]) == {B} and (m6["lower"] <= m6["upper"]).all()
        inside = (m6["lower"] <= m6["truth_oriented"]) & (m6["truth_oriented"] <= m6["upper"])
        np.testing.assert_array_equal(m6["covers"], inside * 1.0)
        np.testing.assert_array_equal(m6["decision"].astype(float), ((m6["lower"] > 0) | (m6["upper"] < 0)) * 1.0)
        steps = m3["p_value"] * (B + 1)                 # p = (1 + b) / (B + 1)
        np.testing.assert_allclose(steps, np.round(steps), atol=1e-9)
        np.testing.assert_array_equal(m3["decision"].astype(float), (m3["p_value"] <= 0.05) * 1.0)
    full = frame(rm.analyse(context("fullmimic_B_plasma", inp, root, donor=6), 0))
    assert set(full["method"]) == {"M7", "M8", "M9", rm.DATASET} and set(full["mode"]) == {dsg.GENE_SPLIT}
    assert set(full["design"]) == {"fullmimic_B_plasma"} and len(pick(full, "M7", dsg.GENE_SPLIT)) == 3 * P


def test_the_m7c_arm_runs_only_where_the_design_has_cell_halves(rows, mono):
    assert "M7c" not in set(rows["method"]) and "n_halves_cell" not in rows.columns
    arm = mono[mono["method"] == "M7c"]
    assert sorted(set(zip(arm["mode"], arm["curves"]))) == [
        (dsg.GENE_SPLIT, "adjusted"), (dsg.ORACLE, "adjusted"), (dsg.TWO_GROUP, "adjusted"),
        (dsg.TWO_GROUP, "unadjusted")]
    assert len(arm) == 4 * 3 * P and set(arm["halves"]) == {"cell"} and set(arm["n_halves"]) == {4.0}
    assert arm[list(rm.COMPARATOR_COLUMNS)].isna().all().all() and set(arm["quantity"]) == {rm.THETA_P}
    donor = mono[mono["method"] == "M7"]
    assert set(donor["halves"]) == {"donor"} and set(donor["n_halves"]) == {6.0}
    for mode in (dsg.ORACLE, dsg.GENE_SPLIT):           # the same full-data estimate and df, another variance
        a, b = pick(mono, "M7c", mode), pick(mono, "M7", mode)
        np.testing.assert_array_equal(a["estimate"], b["estimate"])
        np.testing.assert_array_equal(a["df"], b["df"])
        assert not np.allclose(a["variance"], b["variance"])
    summary = mono[mono["method"] == rm.DATASET].set_index("unit")
    assert (summary["n_halves_cell"] == 4).all() and (summary["n_halves_donor"] == 6).all()
    assert len(summary) == 3 and summary.loc[dsg.ORACLE, "donor_rule_pass"] == 0      # 6 donors: below 8


def test_the_placebo_rows_for_both_kinds_of_curves(ctx, rows, dataset):
    ds, X, ix, iy, _ = dataset
    label = "sim.leadlag.mimic_B_plasma.rep000"
    members = (np.flatnonzero(ds.root), np.flatnonzero(~ds.root))

    def two_group(rng, cells=None):                     # the root-state cells first, each group in random order
        a, b = (members if cells is None else tuple(np.intersect1d(m, cells) for m in members))
        order = np.concatenate([rng.permutation(a), rng.permutation(b)])
        u = np.full(ds.n, np.nan)
        u[order] = (np.arange(order.size) + 0.5) / order.size
        return u

    u = two_group(common.rng(label + ".two_group"))
    halves = pl.donor_halves(ds.donor, 6, common.rng(label + ".halves"))
    orders = [two_group(common.rng(f"{label}.two_group.donor.h{h.half_id:03d}"), h.cells) for h in halves]
    r = np.array([h.r for h in halves])
    df = hs.reference_df(np.bincount(ds.donor))
    reorder = truth.two_group_orders(common.rng(label + ".two_group_expected"), ds.root, N_REORDER)
    expected = truth.cell_expectation(np.log(ds.focal_mean / ds.lib[:, None]), ds.lib)
    a_star = truth.two_group_truth(None, expected, ds.root, ds.donor, ix, iy, orders=reorder).a_p
    a_observed = truth.two_group_truth(None, X, ds.root, ds.donor, ix, iy, orders=reorder).a_p
    close = dict(rtol=1e-9, atol=1e-11, equal_nan=True)
    for curves, adjust in (("adjusted", True), ("unadjusted", False)):
        m7, m3 = pick(rows, "M7", dsg.TWO_GROUP, curves), pick(rows, "M3", dsg.TWO_GROUP, curves)
        assert len(m7) == len(m3) == 3 * P and set(m7["status"]) | set(m3["status"]) == {store.DECIDED}
        _, full = run_values(u, ds.donor, X, ix, iy, adjust=adjust)
        s_hat = full["s"]
        np.testing.assert_allclose(grid(m7, "estimate"), full["theta_p"], **close)
        np.testing.assert_array_equal(grid(m3, "estimate"), grid(m7, "estimate"))
        value = s_hat * a_star if adjust else np.zeros_like(s_hat)
        value_expected = s_hat * a_observed if adjust else np.zeros_like(s_hat)
        np.testing.assert_allclose(grid(m7, "truth_oriented"), value, **close)
        np.testing.assert_allclose(grid(m7, "theta_expected"), value_expected, **close)
        np.testing.assert_array_equal(grid(m3, "truth_oriented"), grid(m7, "truth_oriented"))
        hv = half_values(orders, ds.donor, X, ix, iy, s_hat, adjust)
        inf = hs.infer(full["theta_p"], hv["theta_p"], r, df, null=value)
        inf_expected = hs.infer(full["theta_p"], hv["theta_p"], r, df, null=value_expected)
        for column, target in (("variance", inf.variance), ("lower", inf.ref().lower), ("p_value", inf.ref().p),
                               ("p_truth", inf.ref().p_null), ("p_expected", inf_expected.ref().p_null),
                               ("covers_expected", inf_expected.ref().covers),
                               ("p_truth_donors", inf.ref("donors").p_null)):
            np.testing.assert_allclose(grid(m7, column), target, err_msg=f"{curves} {column}", **close)
        assert set(m3["n_draws"]) == {B} and (m3["p_value"] > 0).all()
    plain = pick(rows, "M7", dsg.TWO_GROUP, "unadjusted")
    assert (plain["a_star"] == 0).all() and (plain["a_expected"] == 0).all() and plain["s_true"].isna().all()
    assert not np.allclose(grid(pick(rows, "M7", dsg.TWO_GROUP), "estimate"), grid(plain, "estimate"))
    assert (pick(rows, "M7", dsg.TWO_GROUP)["a_star"] != 0).any()
