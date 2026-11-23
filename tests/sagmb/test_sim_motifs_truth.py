"""Tests of the C3 simulation truths (``sagmb.sim.motifs.truth``) on small cells: a real design cell with a few
hundred cells and a hundred genes under a name that no design cell has (so no label of the study is drawn), made-up
inputs (``inputs.synthetic``) and small truth sizes.  Files are written only under pytest's temporary folders.

* the term statistics (log of a mean, mean of logs, delta-method standard error, zero counts, ratios without a
  value) against direct numpy on hand-made counts and against a Monte Carlo SD;
* the Monte Carlo error with two and with four terms, the lower limit and the oracle by hand;
* the units of the design cells (no draw): datasets, sizes, names, shards;
* a generator term recomputed step by step for a replicate dataset (the first full-data N3b labels) and a fresh
  one (the ``n3b`` labels), for S1 and S2, with a brute-force triangle count;
* an N4 term recomputed step by step for one N4 dataset (fit to the large dataset, draw on the 3-digit label, PIT
  ranks written out, zero fractions and tie keys of the large dataset), and its S2 form against ``n4w.fit``;
* the assembled table: exactly the k values passed, the forms of the terms, the Monte Carlo error; four large
  datasets and the lower limit; arm M per replicate;
* unfinished truths: three of four large datasets, a missing generator batch, a replicate of arm M without its
  generator batch and units of other sizes give rows that are not complete, without a truth, a Monte Carlo
  error or a lower limit, and ``incomplete`` names what they lack; the complete case is unchanged;
* resumption: a second call computes nothing, a missing file is computed again and equal, one generation per
  large dataset;
* a known answer: one Gaussian program, no regulation, fitted at k = 1 gives truths near 0, and at k = 0 a
  theta_true far above 0.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_motifs_truth.py``
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sagmb import common
from sagmb.motifs import graph, n4, n4w, scores, swaps
from sagmb.sim.motifs import design, generator, inputs, truth

INP = inputs.synthetic(seed=3, n_tf=60, n_target=300, n_donors=4, n_states=3)
SMALL = dict(n=400, n_tf=20, n_target=80, n_types=3, k_extra=0, k0=2, R=2)
CELL_A = replace(design.cell("A", "A3"), name="T3", **SMALL)
SIZE_A = truth.Sizes(n_gen=6, n_big=1500, n_n4=8, n_inner=5, batch=4)
CELL_M = replace(design.cell("M", "k03_none"), name="k0t_none", **{**SMALL, "n": 300, "R": 100})
SIZE_M = truth.Sizes(n_gen=5, n_big=1200, n_n4=6, n_inner=4, batch=50)
N_TF, P = CELL_A.n_tf, CELL_A.p
T3_975 = 3.182446305284263                      # the 0.975 quantile of t with 3 degrees of freedom


def run(cell, work, root, ranks="pit"):
    return {u.name: truth.run_unit(u, INP, root, ranks) for u in work}


@pytest.fixture(scope="module")
def arm_a(tmp_path_factory):
    root = tmp_path_factory.mktemp("truth_a")
    work = truth.units(CELL_A, [2, 4], ks_s2=[2], size=SIZE_A)
    return root, work, run(CELL_A, work, root)


def brute_tri(edges, p):
    A = np.zeros((p, p))
    A[edges[:, 0], edges[:, 1]] = A[edges[:, 1], edges[:, 0]] = 1
    return int(round(np.trace(A @ A @ A) / 6))


def n3b_mean(edges, labels):
    return float(swaps.null_draws(edges, N_TF, P, "n3b", labels, factor=100).tri.mean())


def pick(rows, **eq):
    for col, v in eq.items():
        rows = rows[rows[col] == v]
    return rows


# ----------------------------------------------------------------------------
# Term statistics, Monte Carlo error, lower limit, oracle
# ----------------------------------------------------------------------------


def test_summary_against_numpy():
    x = np.array([12, 0, 7, 30, 0, 5], dtype=float)
    s = truth.summary(x)
    assert s.log_mean == pytest.approx(np.log(x.mean()))
    assert s.log_mean_se == pytest.approx(x.std(ddof=1) / np.sqrt(6) / x.mean())
    logs = np.log(x[x > 0])
    assert s.mean_log == pytest.approx(logs.mean())
    assert s.mean_log_se == pytest.approx(logs.std(ddof=1) / 2.0)
    assert (s.n, s.n_zero, s.n_undefined) == (6, 2, 0)
    zero = truth.summary([0, 0, 0])
    assert math.isnan(zero.log_mean) and math.isnan(zero.mean_log) and (zero.n, zero.n_zero) == (3, 3)
    one = truth.summary([4.0])
    assert one.log_mean == pytest.approx(np.log(4)) and math.isnan(one.log_mean_se) and math.isnan(one.mean_log_se)
    with pytest.raises(ValueError):
        truth.summary([1.0, -1.0])


def test_delta_method_se_against_monte_carlo():
    g = common.rng("test.sim_motifs_truth.delta")
    x = g.poisson(30.0, size=(4000, 50)).astype(float)
    s = [truth.summary(row) for row in x]
    assert np.mean([v.log_mean_se for v in s]) == pytest.approx(np.std([v.log_mean for v in s]), rel=0.05)
    assert np.mean([v.mean_log_se for v in s]) == pytest.approx(np.std([v.mean_log for v in s]), rel=0.05)


def test_ratios_zero_counts_and_missing_values():
    r = truth.ratios([4, 0, 3, 0, 5], [2.0, 0.0, 0.0, np.nan, 2.5])
    np.testing.assert_array_equal(r, [2.0, 0.0, np.nan, 0.0, 2.0])
    s = truth.summary(r)
    assert (s.n, s.n_zero, s.n_undefined) == (4, 2, 1)
    assert s.log_mean == pytest.approx(np.log(1.0)) and s.mean_log == pytest.approx(np.log(2.0))


def test_mc_error_lower_limit_and_oracle_by_hand():
    assert truth.mc_error([1.0, 1.3]) == pytest.approx(0.15)                     # half the absolute difference
    four = np.array([1.0, 1.3, 0.9, 1.2])
    sd = math.sqrt(((four - four.mean()) ** 2).sum() / 3)
    assert truth.mc_error(four) == pytest.approx(sd / 2)                          # the SD of the four over 2
    assert math.isnan(truth.mc_error([1.0])) and math.isnan(truth.mc_error([1.0, np.nan]))
    assert truth.lower_limit(0.4, four, 0.05) == pytest.approx(0.4 - T3_975 * math.sqrt(sd ** 2 / 4 + 0.05 ** 2))
    assert math.isnan(truth.lower_limit(0.4, [1.0], 0.05)) and math.isnan(truth.lower_limit(0.4, four, np.nan))
    phi = design.cell("M", "k03_phi100")
    assert truth.oracle(phi, 5.0, [100, 140, 120]) == pytest.approx(5.0 - math.log(120.0))
    assert math.isnan(truth.oracle(phi, 5.0, [0, 0])) and math.isnan(truth.oracle(phi, 5.0))
    assert truth.oracle(design.cell("M", "k03_none"), 5.0, [100, 140]) == 0.0
    assert truth.oracle(design.cell("M", "k03_none"), 5.0) == 0.0


def test_assembly_of_hand_made_counts(tmp_path):
    def write(stem, source, tri, null, big=None, k=None):
        rows = [dict(arm="A", cell="T3", rep=None, source=source, big=big, k=k, score="s1", kappa=10.0, K=200,
                     dataset="x", index=i, tri=t, null_mean=m, n_const=0, ranks="pit" if source == "n4" else "",
                     iterations=None, converged=None, n_heywood=None, n_nonpositive=None)
                for i, (t, m) in enumerate(zip(tri, null))]
        path = tmp_path / "truth" / "A_T3" / f"{stem}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        truth._frame(rows).to_parquet(path, index=False)

    write("gen.b000", "gen", [4, 0, 6, 2], [2.0, 1.0, 3.0, 0.0])            # ratios 2, 0, 2 and one without a value
    write("big0.k03.s1", "n4", [3, 5], [1.5, 2.5], 0, 3)
    write("big1.k03.s1", "n4", [0, 0], [1.0, 1.0], 1, 3)                    # no triangle: this term has no log
    write("big0.k05.s1", "n4", [3, 5], [1.5, 2.5], 0, 5)
    write("big1.k05.s1", "n4", [2, 6], [1.0, 2.0], 1, 5)
    made = truth.Sizes(n_gen=4, n_big=0, n_n4=2, n_inner=0, batch=4)       # the sizes of these hand-made files
    t = truth.assemble(tmp_path, CELL_A, size=made).set_index(["k", "statistic"])
    assert t["complete"].all() and len(truth.incomplete(tmp_path, CELL_A, made)) == 0
    assert t.loc[3, "truth"].isna().all() and t["flagged"].all() and list(t.loc[3, "n4_n_zero"]) == [2, 2]
    assert t.loc[(5, "theta"), "truth"] == pytest.approx(math.log(3.0) - math.log(4.0))
    assert t.loc[(5, "theta"), "mc_error"] == pytest.approx(0.0, abs=1e-12)
    n4_cal = [math.log(2.0), (math.log(2.0) + math.log(3.0)) / 2]
    assert t.loc[(5, "theta_cal"), "truth"] == pytest.approx(math.log(4.0 / 3.0) - np.mean(n4_cal))
    assert t.loc[(5, "theta_cal"), "mc_error"] == pytest.approx(abs(n4_cal[0] - n4_cal[1]) / 2)
    assert t.loc[(5, "theta_cal"), "truth_log_mean"] == pytest.approx(
        math.log(4.0 / 3.0) - (math.log(2.0) + math.log(2.5)) / 2)
    assert tuple(t.loc[(5, "theta"), ["gen_n", "gen_n_zero", "gen_n_undefined", "n4_n"]]) == (4, 1, 0, 4)
    assert tuple(t.loc[(5, "theta_cal"), ["gen_n", "gen_n_zero", "gen_n_undefined", "n4_n"]]) == (3, 1, 1, 4)
    # against the sizes of the key (200 generator datasets, 200 N4 datasets) the same files are unfinished work
    short, lacks = truth.assemble(tmp_path, CELL_A), truth.incomplete(tmp_path, CELL_A)
    assert tuple(lacks.columns) == truth.INCOMPLETE_COLUMNS and len(lacks) == len(short) == 4
    assert not short["complete"].any() and short[["truth", "mc_error", "truth_log_mean"]].isna().all().all()
    assert set(lacks["missing"]) == {"generator datasets: 4 of 200; large dataset 0: 2 of 200 N4 datasets; "
                                     "large dataset 1: 2 of 200 N4 datasets"}
    assert (set(lacks["gen_datasets"]), set(lacks["gen_planned"]), set(lacks["n_big"]), set(lacks["big_planned"])) \
        == ({4}, {200}, {2}, {2})
    np.testing.assert_array_equal(short["n4_term"], t.reset_index()["n4_term"])     # the terms stay


# ----------------------------------------------------------------------------
# Units of the design (nothing is drawn)
# ----------------------------------------------------------------------------


def test_units_of_the_design_cells():
    a1, a4 = design.cell("A", "A1"), design.cell("A", "A4")
    assert truth.sizes(a1) == truth.Sizes(200, 50_000, 200, 20, 25) and truth.sizes(a4).n_gen == 200
    work = truth.units(a1, [9, 18, 10], ks_s2=[10, 9])
    gen = [u for u in work if u.kind == "gen"]
    fits = [u for u in work if u.kind == "n4"]
    datasets = [d for u in gen for d in u.datasets]
    assert len(gen) == 8 and all(u.scores == ("s1", "s2") for u in gen)
    assert datasets == [("rep", r, r) for r in range(120)] + [("truth_gen", j, 120 + j) for j in range(80)]
    assert [u.stem for u in fits] == [f"big{j}.k{k}.{s}" for j in (0, 1) for k, ss in
                                      (("09", "12"), ("10", "12"), ("18", "1")) for s in ("s" + c for c in ss)]
    assert all(u.blocks and (u.n_big, u.n_n4, u.n_inner) == (50_000, 200, 20) for u in fits)
    assert fits[-1].group == "sim.motifs.A.A1.truth.big.1" and fits[-1].name == "A_A1/big1.k18.s1"
    assert truth.kappas(a1) == (10, 2.5) and truth.kappas(a1, "s2") == (10,)
    assert all(u.scores == ("s1", "s2") for u in truth.units(a1, [9]) if u.kind == "gen")    # A1 has S2 rows
    work4 = truth.units(a4, [9])
    assert [u.big for u in work4 if u.kind == "n4"] == [0, 1, 2, 3] and not any(u.blocks for u in work4)
    assert all(u.scores == ("s1",) for u in work4) and sum(len(u.datasets) for u in work4) == 200
    for n in (2, 3):                                             # a large dataset stays in one process
        parts = [truth.shard(work, i, n) for i in range(n)]
        assert sorted(u.name for part in parts for u in part) == sorted(u.name for u in work)
        assert all(len({u.name in {v.name for v in part} for u in work if u.group == g}) == 1
                   for part in parts for g in {u.group for u in work})
    m = design.cell("M", "k03_phi100")
    work_m = truth.units(m, {4: 5, 0: 3})
    assert [u.stem for u in work_m] == ["rep000.gen.b000", "rep000.big.k03.s1", "rep004.gen.b000",
                                        "rep004.big.k05.s1"]
    assert work_m[0].datasets == tuple(("truth_gen", j, j) for j in range(50)) and work_m[1].n_big == 25_000
    assert work_m[3].group == "sim.motifs.M.k03_phi100.rep004.truth.big" and truth.kappas(m) == (10,)
    for bad in (lambda: truth.units(m, {7: 3}), lambda: truth.units(m, [3]),
                lambda: truth.units(design.cell("PSI", "psi030"), [3]), lambda: truth.units(a1, [100]),
                lambda: truth.units(a1, {0: 9})):
        with pytest.raises(ValueError):
            bad()


# ----------------------------------------------------------------------------
# Arm A: the generator term and the N4 term, step by step
# ----------------------------------------------------------------------------


def test_generator_rows_step_by_step(arm_a):
    _, _, frames = arm_a
    rows = pd.concat([frames["A_T3/gen.b000"], frames["A_T3/gen.b001"]])
    assert len(rows) == 6 * 3 and set(rows["source"]) == {"gen"} and rows["k"].isna().all()
    labels = [f"sim.motifs.A.T3.rep00{r}" for r in (0, 1)] + [f"sim.motifs.A.T3.truth.gen.00{j}" for j in range(4)]
    assert list(pick(rows, score="s1", kappa=10.0).sort_values("index")["dataset"]) == labels
    params = generator.parameters(CELL_A, design.parts(CELL_A, "rep", 0), INP)
    cases = (("rep", 1, None, lambda lab, kap, g: f"{lab}.graph_null.s1.kap{kap}.n3b.g{g:04d}"),
             ("truth_gen", None, 2, lambda lab, kap, g: f"{lab}.n3b.deg{g:02d}.kap{kap}"))
    for kind, r, j, inner in cases:
        label = design.dataset_label(CELL_A, kind, r, j)
        ds = generator.dataset(CELL_A, params, design.parts(CELL_A, kind, r, j), INP)
        const = (ds.X != 0).sum(axis=0) < 5
        keys = common.rng(f"{label}.tie_key").random(graph.n_candidates(N_TF, P))
        S1 = np.abs(scores.corr_block(scores.midranks(ds.X), N_TF))
        for score, S in (("s1", S1), ("s2", scores.s2(ds.X, ds.block, N_TF).S)):
            edges = graph.top_edges(S, keys, 200, const)
            for kappa, K, kap in ((10.0, 200, "100"), (2.5, 50, "025"))[:2 if score == "s1" else 1]:
                row = pick(rows, dataset=label, score=score, kappa=kappa)
                assert len(row) == 1 and int(row["K"].iloc[0]) == K and int(row["n_const"].iloc[0]) == const.sum()
                assert int(row["tri"].iloc[0]) == brute_tri(edges[:K], P)
                null = n3b_mean(edges[:K], [inner(label, kap, g) for g in range(5)])
                assert float(row["null_mean"].iloc[0]) == pytest.approx(null, rel=1e-12)
    assert np.array_equal(np.bincount(truth.block_design(INP, 400), minlength=12), np.bincount(ds.block, minlength=12))
    assert np.all(np.diff(truth.block_design(INP, 400)) >= 0)


def test_n4_rows_step_by_step(arm_a):
    _, _, frames = arm_a
    big = "sim.motifs.A.T3.truth.big.1"
    params = generator.parameters(CELL_A, design.parts(CELL_A, "rep", 0), INP)
    ds = generator.dataset(CELL_A, params, design.parts(CELL_A, "truth_big", j=1), INP, n=1500)
    assert ds.X.shape == (1500, P) and np.array_equal(np.bincount(ds.block, minlength=12),
                                                      INP.composition(1500).ravel())
    keys = common.rng(f"{big}.tie_key").random(graph.n_candidates(N_TF, P))
    k, b, n = 4, 3, 400
    model = n4.fit(ds.X, k)
    np.testing.assert_array_equal(model.pi, (ds.X == 0).mean(axis=0))            # zero fractions of the large one
    F, E = n4.draw(f"{big}.n4.k04.rep003", n, k, P)
    Z, _ = n4.latent_values(model, F, E)
    zero = Z <= stats.norm.ppf(model.pi)                                          # PIT ranks written out
    n0 = zero.sum(axis=0)
    V = np.where(zero, (n0 + 1) / 2.0, (n + 1) * stats.norm.cdf(Z.astype(float))).astype(np.float32)
    const = n - n0 < 5
    S = np.abs(scores.corr_block(V, N_TF))
    S[:, const] = 0
    S[const[:N_TF], :] = 0
    edges = graph.top_edges(S, keys, 200, const)
    rows = pick(frames["A_T3/big1.k04.s1"], index=b)
    assert len(frames["A_T3/big1.k04.s1"]) == 8 * 2 and set(rows["ranks"]) == {"pit"} and set(rows["big"]) == {1}
    for kappa, K, kap in ((10.0, 200, "100"), (2.5, 50, "025")):
        row = pick(rows, kappa=kappa).iloc[0]
        assert row["tri"] == brute_tri(edges[:K], P) and row["dataset"] == big and row["k"] == k
        null = n3b_mean(edges[:K], [f"{big}.n4cal.k04.rep003.deg{j:02d}.kap{kap}" for j in range(5)])
        assert row["null_mean"] == pytest.approx(null, rel=1e-12)
        assert row["iterations"] == model.info["iterations"] and row["n_heywood"] == model.info["n_heywood"]
    # S2: the within-block fit to the large dataset, datasets with the block design of 400 cells
    model_w = n4w.fit(ds.X, ds.block, 2)
    mine = truth.fit_within(truth.within_blocks(ds.X, ds.block), 2)
    for name in ("rho", "pi", "lam", "psi", "nonzero", "elig", "rows"):
        np.testing.assert_array_equal(getattr(mine, name), getattr(model_w, name))
    assert mine.info == model_w.info and mine.W is None
    F, E = n4.draw(f"{big}.n4.k02.rep005", n, 2, P)
    inner = {200: [f"{big}.n4cal.k02.rep005.deg{j:02d}.kap100" for j in range(5)]}
    rep = n4w.replicate_design(model_w, F, E, truth.block_design(INP, n), N_TF, keys, [200], inner=inner)
    row = pick(frames["A_T3/big1.k02.s2"], index=5).iloc[0]
    assert (row["tri"], row["ranks"], row["kappa"]) == (rep.tri[0], "exact", 10.0)
    assert row["null_mean"] == pytest.approx(rep.null_mean[0], rel=1e-12)


def test_assembled_table(arm_a):
    root, work, frames = arm_a
    table = truth.assemble(root, CELL_A, size=SIZE_A)
    assert tuple(table.columns) == truth.TABLE_COLUMNS and truth.done(root) == {u.name for u in work}
    assert table["complete"].all() and len(truth.incomplete(root, CELL_A, SIZE_A)) == 0
    got = sorted(set(zip(table["score"], table["kappa"], table["k"], table["statistic"])))
    want = [("s1", kap, k, s) for kap in (2.5, 10.0) for k in (2, 4) for s in ("theta", "theta_cal")]
    assert got == sorted(want + [("s2", 10.0, 2, s) for s in ("theta", "theta_cal")])    # exactly the k passed
    assert table["rep"].isna().all() and set(table["n_big"]) == {2} and table["lower"].isna().all()
    gen = pick(pd.concat([frames["A_T3/gen.b000"], frames["A_T3/gen.b001"]]), score="s1", kappa=10.0)
    tri, null = gen["tri"].to_numpy(float), gen["null_mean"].to_numpy()
    per_big = []
    for j in (0, 1):
        r = pick(frames[f"A_T3/big{j}.k04.s1"], kappa=10.0)
        per_big.append((np.log(r["tri"].mean()), np.log(r["tri"] / r["null_mean"]).mean(),
                        np.log(r["tri"]).mean(), np.log((r["tri"] / r["null_mean"]).mean())))
    t = pick(table, score="s1", kappa=10.0, k=4).set_index("statistic")
    lm, cal_ml, ml, cal_lm = np.mean(per_big, axis=0)
    assert t.loc["theta", "gen_term"] == pytest.approx(np.log(tri.mean()))
    assert t.loc["theta", "gen_se"] == pytest.approx(tri.std(ddof=1) / math.sqrt(6) / tri.mean())
    assert t.loc["theta", "n4_term"] == pytest.approx(lm) and t.loc["theta", "truth"] == pytest.approx(
        np.log(tri.mean()) - lm)
    assert t.loc["theta", "mc_error"] == pytest.approx(abs(per_big[0][0] - per_big[1][0]) / 2)
    assert t.loc["theta", "truth_mean_log"] == pytest.approx(np.log(tri).mean() - ml)
    assert t.loc["theta_cal", "gen_term"] == pytest.approx(np.log((tri / null).mean()))      # log of the mean ratio
    assert t.loc["theta_cal", "n4_term"] == pytest.approx(cal_ml)                            # mean of the log ratio
    assert t.loc["theta_cal", "truth"] == pytest.approx(np.log((tri / null).mean()) - cal_ml)
    assert t.loc["theta_cal", "mc_error"] == pytest.approx(abs(per_big[0][1] - per_big[1][1]) / 2)
    assert t.loc["theta_cal", "truth_log_mean"] == pytest.approx(np.log((tri / null).mean()) - cal_lm)
    assert t.loc["theta_cal", "truth_mean_log"] == pytest.approx(np.log(tri / null).mean() - cal_ml)
    assert set(t["gen_n"]) == {6} and set(t["n4_n"]) == {16} and set(t["ranks"]) == {"pit"} and not t["flagged"].any()
    low = pick(table, score="s1", kappa=2.5)                    # small counts: zeros are counted and flagged
    zeros = pick(pd.concat(frames.values()), score="s1", kappa=2.5, source="gen")["tri"].eq(0).sum()
    assert set(low["gen_n_zero"]) == {zeros} and (low["flagged"] == ((low["gen_n_zero"] + low["n4_n_zero"]
                                                                       + low["n4_n_undefined"]) > 0)).all()
    assert len(truth.assemble(root, CELL_M)) == 0 and len(truth.terms(root, CELL_M)) == 0


def test_units_resume(arm_a, monkeypatch):
    root, work, frames = arm_a
    calls = []
    real = generator.dataset

    def counted(cell, params, parts, inp, n=None, **kw):
        calls.append(n)
        return real(cell, params, parts, inp, n=n, **kw)

    monkeypatch.setattr(generator, "dataset", counted)
    again = run(CELL_A, work, root)                              # nothing is computed
    assert calls == [] and all(again[name].equals(frames[name]) for name in frames)
    gone = [u for u in work if u.stem in ("gen.b001", "big0.k02.s1", "big0.k02.s2", "big0.k04.s1")]
    for u in gone:
        truth.unit_path(root, u).unlink()
    assert truth.done(root) == {u.name for u in work} - {u.name for u in gone}
    truth.clear_cache()
    for name, frame in run(CELL_A, work, root).items():
        pd.testing.assert_frame_equal(frame, frames[name])
    assert calls == [None, None, 1500]                           # two generator datasets, one large dataset
    assert not [f for f in root.rglob("*") if f.is_file() and f.suffix != ".parquet"]
    with pytest.raises(ValueError):
        truth.run_unit(work[0], INP, root, ranks="midrank")


# ----------------------------------------------------------------------------
# Four large datasets; arm M; a known answer
# ----------------------------------------------------------------------------


def test_four_large_datasets_and_lower_limit(tmp_path, monkeypatch):
    monkeypatch.setitem(design.TRUTH_BIG, "T4", 4)
    cell = replace(design.cell("A", "A4"), name="T4", **{**SMALL, "n": 300})
    size = truth.Sizes(n_gen=4, n_big=900, n_n4=5, n_inner=3, batch=2)
    work = truth.units(cell, [2], size=size)
    assert [u.stem for u in work] == ["gen.b000", "gen.b001"] + [f"big{j}.k02.s1" for j in range(4)]
    run(cell, work, tmp_path)
    terms, table = truth.terms(tmp_path, cell), truth.assemble(tmp_path, cell, size=size)
    assert set(table["n_big"]) == {4} and len(table) == 4 and table["complete"].all()
    assert len(truth.incomplete(tmp_path, cell, size)) == 0
    for statistic, quantity, form in (("theta", "tri", "log_mean"), ("theta_cal", "ratio", "mean_log")):
        row = pick(table, statistic=statistic, kappa=10.0).iloc[0]
        per_big = pick(terms, source="n4", quantity=quantity, kappa=10.0)[form].to_numpy()
        gen = pick(terms, source="gen", quantity=quantity, kappa=10.0).iloc[0]
        sd = np.std(per_big, ddof=1)
        assert len(per_big) == 4 and row["truth"] == pytest.approx(gen["log_mean"] - per_big.mean())
        assert row["mc_error"] == pytest.approx(sd / 2) and row["n4_sd"] == pytest.approx(sd)
        assert row["lower"] == pytest.approx(row["truth"] - T3_975 * math.sqrt(sd ** 2 / 4 + gen["log_mean_se"] ** 2))
    blank = ["truth", "truth_log_mean", "truth_mean_log", "mc_error", "lower"]
    stay = ["gen_term", "gen_se", "gen_log_mean", "gen_mean_log", "gen_n", "gen_n_zero", "flagged", "ranks"]
    units = {u.stem: u for u in work}

    # three of the four large datasets: no truth, no Monte Carlo error, no lower limit (not a limit with t_2)
    truth.unit_path(tmp_path, units["big3.k02.s1"]).unlink()
    part, lacks = truth.assemble(tmp_path, cell, size=size), truth.incomplete(tmp_path, cell, size)
    assert not part["complete"].any() and part[blank].isna().all().all() and set(part["n_big"]) == {3}
    pd.testing.assert_frame_equal(part[stay], table[stay])                       # the generator term stays
    three = pick(terms, source="n4", quantity="tri", kappa=10.0)["log_mean"].to_numpy()[:3]
    assert pick(part, statistic="theta", kappa=10.0)["n4_term"].iloc[0] == pytest.approx(three.mean())
    assert set(part["n4_n"] + part["n4_n_undefined"]) == {15} and np.isfinite(part["n4_sd"]).all()
    assert list(lacks[list(truth.TABLE_COLUMNS[:7])].itertuples(index=False)) \
        == list(part[list(truth.TABLE_COLUMNS[:7])].itertuples(index=False))
    assert set(lacks["missing"]) == {"large datasets without a unit: 3 (of 4)"}
    assert (set(lacks["n_big"]), set(lacks["big_planned"]), set(lacks["gen_datasets"])) == ({3}, {4}, {4})

    # all four large datasets again, one of the two generator batches missing
    truth.run_unit(units["big3.k02.s1"], INP, tmp_path)
    truth.unit_path(tmp_path, units["gen.b001"]).unlink()
    part, lacks = truth.assemble(tmp_path, cell, size=size), truth.incomplete(tmp_path, cell, size)
    assert not part["complete"].any() and part[blank].isna().all().all() and set(part["n_big"]) == {4}
    assert set(part["gen_n"] + part["gen_n_undefined"]) == {2}                   # the term of the first batch
    assert np.isfinite(pick(part, kappa=10.0)["gen_term"]).all()
    n4_cols = ["n4_term", "n4_se", "n4_sd", "n4_log_mean", "n4_mean_log", "n4_n"]
    pd.testing.assert_frame_equal(part[n4_cols], table[n4_cols])
    assert set(lacks["missing"]) == {"generator datasets: 2 of 4"} and set(lacks["gen_planned"]) == {4}

    # every unit there again: the table of the complete case, value for value
    truth.run_unit(units["gen.b001"], INP, tmp_path)
    pd.testing.assert_frame_equal(truth.assemble(tmp_path, cell, size=size), table)
    assert not truth.assemble(tmp_path, cell, size=dataclasses.replace(size, n_n4=6))["complete"].any()


def test_arm_m_truths_per_replicate(tmp_path):
    work = truth.units(CELL_M, {3: 3, 0: 2}, size=SIZE_M)
    frames = run(CELL_M, work, tmp_path, ranks="exact")
    table = truth.assemble(tmp_path, CELL_M, size=SIZE_M)
    assert list(table["rep"]) == [0, 0, 3, 3] and list(table["k"]) == [2, 2, 3, 3] and set(table["kappa"]) == {10.0}
    assert table["complete"].all()
    assert table["mc_error"].isna().all() and table["lower"].isna().all() and set(table["n_big"]) == {1}
    assert np.isfinite(table[["truth", "gen_se", "n4_se"]].to_numpy()).all() and set(table["ranks"]) == {"exact"}
    assert set(table["gen_n"]) == {5} and set(table["n4_n"]) == {6}
    params = generator.parameters(CELL_M, design.parts(CELL_M, "rep", 3), INP)   # the parameters of replicate 3
    label = "sim.motifs.M.k0t_none.rep003.truth.gen.004"
    ds = generator.dataset(CELL_M, params, design.parts(CELL_M, "truth_gen", 3, 4), INP)
    keys = common.rng(f"{label}.tie_key").random(graph.n_candidates(N_TF, P))
    edges = graph.top_edges(scores.s1(ds.X, N_TF), keys, 200, graph.constant_genes(ds.X))
    row = pick(frames["M_k0t_none/rep003.gen.b000"], dataset=label).iloc[0]
    assert (row["tri"], row["rep"], row["index"]) == (brute_tri(edges, P), 3, 4)
    assert row["null_mean"] == pytest.approx(n3b_mean(edges, [f"{label}.n3b.deg{g:02d}.kap100" for g in range(4)]))
    big = "sim.motifs.M.k0t_none.rep003.truth.big"                               # one large dataset, n = 1,200
    X = generator.dataset(CELL_M, params, design.parts(CELL_M, "truth_big", 3), INP, n=1200).X
    F, E = n4.draw(f"{big}.n4.k03.rep002", CELL_M.n, 3, P)
    keys = common.rng(f"{big}.tie_key").random(graph.n_candidates(N_TF, P))
    rep = n4.replicate(n4.fit(X, 3), F, E, N_TF, keys, [200], ranks="exact")
    assert pick(frames["M_k0t_none/rep003.big.k03.s1"], index=2)["tri"].iloc[0] == rep.tri[0]
    truth.unit_path(tmp_path, work[2]).unlink()                                  # the generator batch of rep 3
    part, lacks = truth.assemble(tmp_path, CELL_M, size=SIZE_M), truth.incomplete(tmp_path, CELL_M, SIZE_M)
    assert list(part["complete"]) == [True, True, False, False] and list(lacks["rep"]) == [3, 3]
    assert part["truth"].isna().tolist() == [False, False, True, True] and np.isfinite(part["n4_term"]).all()
    assert set(lacks["missing"]) == {"generator datasets: 0 of 5"} and set(lacks["big_planned"]) == {1}
    pd.testing.assert_frame_equal(part.iloc[:2], table.iloc[:2])


def test_one_gaussian_program_gives_a_truth_near_zero(tmp_path):
    """No regulation, one standard-normal program and the latent values observed (O1): the generator is a
    one-factor Gaussian model, so the N4 fit at k = 1 to a large dataset is the generator and both truths are 0 up
    to Monte Carlo error; at k = 0 (independent genes) theta_true is far above 0."""
    cell = replace(design.cell("M", "k03_none"), name="k0t_one", n=500, n_tf=25, n_target=100, n_types=1,
                   k_extra=1, k0=1, obs="O1")
    size = truth.Sizes(n_gen=40, n_big=6000, n_n4=40, n_inner=5, batch=50)
    work = truth.units(cell, {0: (0, 1)}, size=size)
    run(cell, work, tmp_path, ranks="exact")
    table = truth.assemble(tmp_path, cell, size=size).set_index(["k", "statistic"])
    assert table["complete"].all()
    for statistic in ("theta", "theta_cal"):
        right = table.loc[(1, statistic)]
        se = math.hypot(right["gen_se"], right["n4_se"])
        assert se < 0.02 and abs(right["truth"]) < 4 * se
    wrong = table.loc[(0, "theta")]                              # the count of an independence world is far below
    assert wrong["truth"] > 2.0 and wrong["truth"] > 20 * math.hypot(wrong["gen_se"], wrong["n4_se"])
    assert not table["flagged"].any()
