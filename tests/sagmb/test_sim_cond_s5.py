"""Tests of S5, the plasmode on the real design (``sagmb.sim.cond.s5``).

The profile designs are written by hand (6 donors, 3 states, one or two tissues per donor-state, some units with
two label blocks, 10X runs shared by the blocks of a donor and tissue, 60 to 110 cells per block with made-up
libraries); nothing of the real design is read, and every count is simulated.

* donor-count bands and K_e classes;
* marginals: the solved m and sigma reproduce the detection and reliability targets (the formulas against loops
  and numerical integration, and once against a large simulated sample), the bounds of sigma;
* the design of a profile as arrays against the description it was written from;
* truths: the units rebuilt from the stream by loops, exact zero contrasts for identical states, the doubling rule;
* ``prepare``: reproducible, read back from the calibration rows and from its working file;
* a replicate: the round-robin of the profiles, the counts rebuilt from the stream (which cells share b, u, g and
  h), the redraw rule, the M2 rows against direct calls of the estimator modules, M0 and M0b, the replication
  count, memento on the first two states;
* the M2 rows on a hand-built fit: true contrasts, coverage, the region test, the two contrasts of K_e = 2 once;
* tables from hand-written records: m_r, x_r and the HTZ columns of the companion table, the count rows of the
  rule, pooled rates with the profile as the cluster, bands and classes, an incomplete arm left out and named.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_cond_s5.py``
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest
from scipy import integrate

from sagmb import common
from sagmb.cond import comparators as CMP
from sagmb.cond import naive as N
from sagmb.cond import stage2
from sagmb.cond import unit as U
from sagmb.sim import intervals, store, summary
from sagmb.sim.cond import calibrate as C
from sagmb.sim.cond import design as D
from sagmb.sim.cond import generator as G
from sagmb.sim.cond import inputs as I
from sagmb.sim.cond import replicate as R
from sagmb.sim.cond import s5

N_DONORS = 6
SIZES = dataclasses.replace(C.SIZES, truth_donors=4, truth_donors_max=8, truth_cells=300, truth_se=1.0)
TAU_LAT, TAU_RUN_LAT = 0.22, 0.09
FAILED = "failed fit: a state with fewer than two rows"


def calibration() -> C.Calibration:
    tid, rid = C.tau_id(0.05, 0.3, "median"), C.tau_run_id(0.02)
    rows = [C.row(f"taucal.{tid}.{k}", v, "") for k, v in (("tau_lat", TAU_LAT), ("tau", 0.05), ("tau_b", 0.03),
                                                           ("tau_u", 0.04))]
    return C.Calibration(rows + [C.row(f"taucal.{rid}.{k}", v, "") for k, v in (("tau_run_lat", TAU_RUN_LAT),
                                                                                 ("tau_run", 0.02))])


def make_design(name: str = "immune", j: int = 5, seed: int = 3) -> tuple[I.S5Design, pd.DataFrame, pd.DataFrame]:
    """A hand-made design in the layout of ``inputs.s5_design`` with three profiles, and the tables it was built
    from: the label blocks (state, donor, tissue, cells) and the cells (block, run id, libraries)."""
    rng = np.random.default_rng(seed)
    blocks, cells = [], []
    for s in range(3):
        for d in range(N_DONORS):
            for t in range(1 + ((d + s) % 3 == 0)):
                for _ in range(1 + ((d + 2 * s + t) % 4 == 0)):
                    n = int(rng.integers(60, 110))
                    raw = np.maximum(300, np.rint(rng.lognormal(math.log(3000) + 0.2 * (d % 3 - 1), 0.4, n)))
                    split = n // 2 if (d + s) % 2 == 0 else n                 # one or two 10X runs
                    for i in range(n):
                        cells.append((len(blocks), f"r{d}{t}{'a' if i < split else 'b'}", int(raw[i]),
                                      int(round(0.9 * raw[i]))))
                    blocks.append((s, d, t, n, n + int(rng.integers(0, 300))))
    b = pd.DataFrame(blocks, columns=["state", "donor", "tissue", "n_in_cap", "n_qc"])
    c = pd.DataFrame(cells, columns=["block", "run", "lib_raw", "lib_dx"])
    unit = pd.factorize(pd.MultiIndex.from_frame(b[["state", "donor", "tissue"]]), sort=True)[0]
    ds = pd.factorize(pd.MultiIndex.from_frame(b[["state", "donor"]]), sort=True)[0]
    bd = I.BlockDesign(dataset=name, block=np.arange(len(b)), block_id=np.array([f"b{i}" for i in b.index], object),
                       donor=b["donor"].to_numpy(np.int32), tissue=b["tissue"].to_numpy(np.int32),
                       state=b["state"].to_numpy(np.int32), unit=unit.astype(np.int32),
                       donor_state=ds.astype(np.int32), n_in_cap=b["n_in_cap"].to_numpy(np.int64),
                       n_qc=b["n_qc"].to_numpy(np.int64), donors=tuple(f"D{d}" for d in range(N_DONORS)),
                       tissues=("T0", "T1"), states=("X", "Y", "Z"), position=np.arange(len(b)))
    run, runs = pd.factorize(c["run"], sort=True)
    cd = I.CellDesign(cell_ptr=I._ptr(b["n_in_cap"]), lib_decontx=c["lib_dx"].to_numpy(np.int64),
                      lib_raw=c["lib_raw"].to_numpy(np.int64), run=run.astype(np.int32), runs=tuple(runs))
    det = np.array([[0.45, 0.5], [0.6, 0.4], [0.35, 0.7]])                    # per state: TF, target
    rel = np.array([[0.35, 0.4], [0.5, 0.3], [0.25, 0.6]])
    profiles = []
    for i, (states, drop) in enumerate((((0, 1, 2), None), ((0, 2), (0, 0)), ((1, 2), None))):
        pos = [b.index[(b["state"] == s) & ~((b["state"] == drop[0]) & (b["donor"] == drop[1]) if drop else False)]
               for s in states]
        k = list(states)
        profiles.append(I.Profile(
            profile_id=f"{i:03d}", edge=10 + i, tf=f"TF{i}", target=f"G{i}", states=np.array(k, np.int32),
            n_donors=np.array([b.loc[p, "donor"].nunique() for p in pos], np.int32),
            blocks=np.concatenate(pos).astype(np.int64), block_ptr=I._ptr([len(p) for p in pos]), det_tf=det[k, 0],
            det_target=det[k, 1], r_tf=rel[k, 0], r_target=rel[k, 1], mean_x_tf=2.0 * det[k, 0],
            mean_x_target=2.0 * det[k, 1]))
    return I.S5Design(arm=name, j=j, label=I.profile_label(name), blocks=bd, cells=cd, profiles=tuple(profiles)), b, c


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    root = tmp_path_factory.mktemp("s5") / "sim" / "cond"
    designs, tables = {}, {}
    for name, j, seed in (("immune", 5, 3), ("lung", 4, 4)):
        designs[name], *tables[name] = make_design(name, j, seed)
    ctx = s5.prepare(calibration(), root, 5, designs=designs, sizes=SIZES)
    return {"root": root, "designs": designs, "tables": tables, "ctx": ctx}


def small(cell, n: int):
    return dataclasses.replace(cell, R=n, rows=tuple(dataclasses.replace(x, n=min(n, x.n)) for x in cell.rows))


def without(cell, *methods):
    return dataclasses.replace(cell, rows=tuple(x for x in cell.rows if x.method not in methods))


def by_key(rows) -> dict:
    return {(x["method"], x["unit"]): x for x in rows}


# ----------------------------------------------------------------------------- bands and classes
def test_donor_bands_and_k_classes():
    assert [b[0] for b in s5.donor_bands(5)] == ["5-7", "8-11", "12-15", "16+"]
    assert [b[0] for b in s5.donor_bands(8)] == ["8-11", "12-15", "16+"]          # the first band is empty
    assert [b[0] for b in s5.donor_bands(12)] == ["12-15", "16+"] and [b[0] for b in s5.donor_bands(16)] == ["16+"]
    assert s5.donor_bands(6)[0] == ("6-7", 6, 7) and s5.donor_bands(4)[0] == ("4-7", 4, 7)
    assert s5.band_index([5, 7, 8, 11, 12, 15, 16, 20, 4], s5.donor_bands(5)).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, -1]
    assert s5.band_index([8, 12, 19, 7], s5.donor_bands(8)).tolist() == [0, 1, 2, -1]
    assert [s5.k_class(k) for k in (2, 3, 5, 6, 10)] == ["2", "3-5", "3-5", "6+", "6+"]
    assert (s5.TAU, s5.TAU_RUN, s5.RHO0, s5.DELTA_ALT) == (0.05, 0.02, 0.3, 0.3)
    assert s5.SETS == {"null": "immune", "alt": "immune", "lung": "lung"}


# ----------------------------------------------------------------------------- marginals
def test_detection_and_reliability_formulas():
    raw = np.array([900.0, 2500.0, 2500.0, 4000.0, 12000.0])
    lib = s5.library(raw)
    assert lib.share.tolist() == [0.2, 0.4, 0.2, 0.2] and lib.inv_mean == pytest.approx(np.mean(1 / raw))
    m, sigma = -8.2, 1.3
    x, w = np.polynomial.hermite_e.hermegauss(40)
    sd = math.sqrt(sigma ** 2 + 0.3 ** 2)
    want = np.mean([sum(wi / math.sqrt(2 * math.pi) * (1 - math.exp(-s * math.exp(m + sd * xi)))
                        for xi, wi in zip(x, w)) for s in raw])
    assert s5.detection(m, sigma, lib) == pytest.approx(want, rel=1e-12)

    def exact(s):                                       # the integral over alpha + sigma eps ~ N(0, sd^2)
        return integrate.quad(lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
                              * (1 - math.exp(-s * math.exp(m + sd * z))), -12, 12, epsabs=1e-13)[0]

    # the 40-node rule against the integral itself: the accuracy of the quadrature that the key prescribes
    assert s5.detection(m, sigma, lib) == pytest.approx(np.mean([exact(s) for s in raw]), abs=1e-6)
    # reliability: within-block variance of lambda over that of Y / s, each averaged over the donor effect alpha
    def over_alpha(f):
        return integrate.quad(lambda a: math.exp(-a * a / 2) / math.sqrt(2 * math.pi) * f(0.3 * a), -12, 12)[0]

    signal = over_alpha(lambda a: math.exp(2 * (m + a) + sigma ** 2) * math.expm1(sigma ** 2))
    noise = over_alpha(lambda a: math.exp(m + a + sigma ** 2 / 2)) * np.mean(1 / raw)
    assert s5.reliability(m, sigma, lib) == pytest.approx(signal / (signal + noise), rel=1e-9)


@pytest.mark.parametrize("d, r", [(0.2, 0.3), (0.6, 0.5), (0.9, 0.8), (0.11, 0.05), (0.39, 0.37)])
def test_solved_marginals_reproduce_their_targets(d, r):
    lib = s5.library(np.rint(np.random.default_rng(7).lognormal(math.log(4000), 0.5, 3000)))
    sigma, m, bound = s5.solve_gene(d, r, lib)
    assert bound == 0 and 0.1 < sigma < 3
    assert s5.detection(m, sigma, lib) == pytest.approx(d, abs=1e-10)
    assert s5.reliability(m, sigma, lib) == pytest.approx(r, abs=1e-8)
    assert s5.solve_m(d, sigma, lib) == pytest.approx(m, abs=1e-10)


def test_reliability_out_of_reach_takes_the_nearer_bound_and_keeps_the_detection():
    lib = s5.library(np.rint(np.random.default_rng(8).lognormal(math.log(4000), 0.5, 500)))
    for r, bound, sigma in ((1.0, 1, 3.0), (-0.05, -1, 0.1), (math.nan, -1, 0.1), (1e-9, -1, 0.1)):
        got = s5.solve_gene(0.4, r, lib)
        assert (got[0], got[2]) == (sigma, bound)
        assert s5.detection(got[1], sigma, lib) == pytest.approx(0.4, abs=1e-10)
    lo, hi = (s5.reliability(s5.solve_m(0.4, s, lib), s, lib) for s in (0.1, 3.0))
    assert 0 < lo < 0.05 and hi > 0.99                  # the reachable range at this detection
    sigma, m, bound = s5.solve_gene(1.0, 0.5, lib)      # a detection of 1 is solved at 1 - 1e-6
    assert bound == 0 and s5.detection(m, sigma, lib) == pytest.approx(1 - 1e-6, abs=1e-10)


def test_simulated_cells_have_the_target_detection_and_reliability():
    """One large sample from the law of a state: 400 donors of 300 cells, libraries drawn from the state."""
    rng = np.random.default_rng(11)
    raw = np.rint(rng.lognormal(math.log(3500), 0.45, 2000))
    d, r = 0.35, 0.4
    sigma, m, _ = s5.solve_gene(d, r, s5.library(raw))
    s = rng.choice(raw, (400, 300))
    y = rng.poisson(s * np.exp(m + 0.3 * rng.standard_normal((400, 1)) + sigma * rng.standard_normal((400, 300))))
    assert (y > 0).mean() == pytest.approx(d, abs=0.01)
    yt = y / s
    within = ((yt - yt.mean(axis=1, keepdims=True)) ** 2).sum() / (yt.size - 400)        # pooled within-block
    assert (within - (y / s ** 2).mean()) / within == pytest.approx(r, abs=0.04)


# ----------------------------------------------------------------------------- the design of a profile
def test_static_design_equals_the_description(made):
    design = made["designs"]["immune"]
    b, c = made["tables"]["immune"]
    for p in design.profiles:
        st = s5.static(design, p)
        cells = c[c["block"].isin(p.blocks)]
        cells = pd.concat([cells[cells["block"] == i] for i in p.blocks])                  # block-major
        blk = b.loc[cells["block"]]
        assert st.K == len(p.states) and st.n_cells == len(cells) and st.n_blocks == len(p.blocks)
        assert np.array_equal(st.lib_raw, cells["lib_raw"]) and np.array_equal(st.lib_dx, cells["lib_dx"])
        assert np.array_equal(st.state_code[st.cell_state], blk["state"])
        donors = sorted(set(b.loc[p.blocks, "donor"]))
        assert np.array_equal(np.array(donors)[st.cell_donor], blk["donor"]) and st.n_donor_codes == len(donors)
        for name, columns in (("cell_unit", ["state", "donor", "tissue"]), ("cell_run", None)):
            key = blk[columns].apply(tuple, axis=1).to_numpy() if columns else cells["run"].to_numpy()
            codes = getattr(st, name)                           # one code per unit, and per 10X run
            assert len(set(zip(codes, key))) == len(set(codes)) == len(set(key))
        assert st.n_units == len(set(st.cell_unit)) and st.n_runs == cells["run"].nunique()
        assert np.array_equal(st.block_n_qc, b.loc[p.blocks, "n_qc"]) and np.array_equal(st.n_donors, p.n_donors)
        assert np.array_equal(np.diff(st.block_ptr), b.loc[p.blocks, "n_in_cap"])
        assert np.array_equal(np.diff(st.state_ptr), np.bincount(st.cell_state))
        units = b.loc[p.blocks].groupby(["state", "donor", "tissue"]).size()
        assert st.unit_blocks.tolist() == units.tolist() and (st.unit_blocks == 2).any()
        assert st.ds_units.tolist() == units.groupby(level=[0, 1]).size().tolist() and (st.ds_units == 2).any()
        assert np.array_equal(st.ds_state[st.unit_ds], st.unit_state)
        assert np.array_equal(st.ds_donor[st.unit_ds], st.unit_donor)
        assert st.n_ds == b.loc[p.blocks, ["state", "donor"]].drop_duplicates().shape[0] == int(p.n_donors.sum())


# ----------------------------------------------------------------------------- truths
def test_unit_z_is_the_statistic_of_the_application():
    rng = np.random.default_rng(2)
    raw = np.rint(rng.lognormal(8, 0.4, 500))
    dx = np.rint(0.85 * raw)
    eps = rng.standard_normal(500)
    ya = rng.poisson(raw * np.exp(-8 + eps)).astype(float)
    yb = rng.poisson(raw * np.exp(-7.5 + 0.6 * eps + 0.8 * rng.standard_normal(500))).astype(float)
    want = U.pair_z(ya, yb, dx, U.deal(500), None, None, raw, False, True)
    assert s5.unit_z(ya, yb, dx, raw) == pytest.approx((want[0, U.Z], want[2, U.Z]), abs=1e-12)
    flat = rng.poisson(raw * math.exp(-8)).astype(float)               # no latent variance: R-hat near 0
    z_o, z_l = s5.unit_z(flat, yb, dx, raw)
    assert math.isfinite(z_o) and math.isnan(z_l)
    assert math.isnan(U.pair_z(flat, yb, dx, U.deal(500), None, None, raw, False, True)[2, U.Z])


def test_truth_units_rebuilt_from_the_stream(made):
    design = made["designs"]["immune"]
    p, f = design.profiles[0], made["ctx"].sets["immune"].fitted[0]
    st = s5.static(design, p)
    sizes = dataclasses.replace(SIZES, truth_donors=3, truth_donors_max=3)
    got = s5.profile_truth(st, f.m, f.sigma, "sim.cond.truth.s5.000", TAU_LAT, TAU_RUN_LAT, sizes)
    assert s5.truth_label("immune", "000") == "sim.cond.truth.s5.000"
    assert s5.truth_label("lung", "017") == "sim.cond.truth.s5lung.017"
    rng = common.rng("sim.cond.truth.s5.000")
    n, z, x = sizes.truth_cells, np.empty((3, 3, 2)), np.zeros((3, 2))
    for d in range(3):
        zd = rng.standard_normal(6)                                    # alpha_a, alpha_b, b, u, g, h
        eps, uni = rng.standard_normal((2, n)), rng.random((3, n))
        rho = math.tanh(math.atanh(0.3) + TAU_LAT * (zd[2] + zd[3] + zd[4]) / math.sqrt(2) + TAU_RUN_LAT * zd[5])
        for k in range(3):
            sl = slice(st.state_ptr[k], st.state_ptr[k + 1])
            libs = sorted(zip(st.lib_raw[sl], st.lib_dx[sl]))          # the state's cells by library
            raw, dx = (np.array([libs[min(int(u * len(libs)), len(libs) - 1)][i] for u in uni[0]]) for i in (0, 1))
            ya = G.poisson_ppf(uni[1], raw * np.exp(f.m[k, 0] + 0.3 * zd[0] + f.sigma[k, 0] * eps[0]))
            yb = G.poisson_ppf(uni[2], raw * np.exp(f.m[k, 1] + 0.3 * zd[1] + f.sigma[k, 1]
                                                    * (rho * eps[0] + math.sqrt(1 - rho ** 2) * eps[1])))
            out = U.pair_z(ya, yb, dx, U.deal(n), None, None, raw, False, True)
            z[d, k] = out[0, U.Z], out[2, U.Z]
            x[k] += np.log1p(1e4 * ya / dx).mean() / 3, np.log1p(1e4 * yb / dx).mean() / 3
    assert got["mean_x"] == pytest.approx(x, rel=1e-12) and got["n_donors"] == 3
    contrast = np.eye(3) - (1 - np.eye(3)) / 2
    for i, s in enumerate(("O", "L")):
        assert got["mu"][s] == pytest.approx(np.nanmean(z[:, :, i], axis=0), abs=1e-12, nan_ok=True)
        full = z[~np.isnan(z[:, :, i]).any(axis=1), :, i]
        if len(full) >= 2:
            assert got["delta"][s] == pytest.approx((full @ contrast.T).mean(axis=0), abs=1e-12)
            assert got["se"][s] == pytest.approx((full @ contrast.T).std(axis=0, ddof=1) / math.sqrt(len(full)))
    assert np.isfinite(got["delta"]["O"]).all() and abs(got["delta"]["O"].sum()) < 1e-12


def test_truth_of_identical_states_is_zero_and_the_doubling_rule(made):
    design = made["designs"]["immune"]
    st = s5.static(design, design.profiles[2])
    n = int(st.state_ptr[1])
    twin = dataclasses.replace(st, lib_raw=np.tile(st.lib_raw[:n], 2), lib_dx=np.tile(st.lib_dx[:n], 2),
                               state_ptr=np.array([0, n, 2 * n]))
    m, sigma = np.tile([[-8.0, -8.5]], (2, 1)), np.tile([[1.0, 1.2]], (2, 1))
    strict = dataclasses.replace(SIZES, truth_se=1e-9)
    same = s5.profile_truth(twin, m, sigma, "sim.cond.truth.s5.777", TAU_LAT, TAU_RUN_LAT, strict)
    assert same["delta"]["O"].tolist() == [0.0, 0.0] and same["se"]["O"].tolist() == [0.0, 0.0]
    assert same["n_donors"] == 4 and not same["flagged"] and same["mu"]["O"][0] == same["mu"]["O"][1]
    other = m + np.array([[0.0, 0.0], [0.7, 0.0]])                     # another detection in state 2
    moved = s5.profile_truth(twin, other, sigma, "sim.cond.truth.s5.777", TAU_LAT, TAU_RUN_LAT, strict)
    assert moved["n_donors"] == 8 and moved["flagged"] and moved["delta"]["O"][0] == -moved["delta"]["O"][1] != 0
    loose = s5.profile_truth(twin, other, sigma, "sim.cond.truth.s5.777", TAU_LAT, TAU_RUN_LAT, SIZES)
    assert loose["n_donors"] == 4 and not loose["flagged"] and loose["mu"]["O"][0] == same["mu"]["O"][0]


# ----------------------------------------------------------------------------- prepare
def test_prepare_is_reproducible_and_reads_its_rows_back(made, tmp_path, monkeypatch):
    ctx, designs = made["ctx"], made["designs"]
    again = s5.prepare(calibration(), tmp_path / "a" / "cond", 5, designs=designs, sizes=SIZES)

    def same(x: s5.Context, y: s5.Context) -> bool:
        return all(np.array_equal(getattr(f, name)[s] if s else getattr(f, name), getattr(g, name)[s] if s else
                                  getattr(g, name), equal_nan=True)
                   for name_ in x.sets for f, g in zip(x.sets[name_].fitted, y.sets[name_].fitted)
                   for name, s in (("m", None), ("sigma", None), ("bound", None), ("mean_x_real", None),
                                   ("mean_x_sim", None), ("mu", "O"), ("mu", "L"), ("delta", "O"), ("delta", "L"),
                                   ("se", "O"), ("se", "L")))

    assert same(ctx, again) and again.rows == ctx.rows and (ctx.tau_lat, ctx.tau_run_lat) == (TAU_LAT, TAU_RUN_LAT)
    assert sorted(x.name for x in (made["root"] / "work").iterdir()) == ["s5_profiles.csv", "s5lung_profiles.csv"]
    names = {x["quantity"] for x in ctx.rows}
    assert {"s5.j", "s5lung.j", "s5.000.edge", "s5.001.TF.sigma.2", "s5lung.002.target.mean_x_sim.1",
            "truth.s5.000.O.delta.3", "truth.s5.001.L.mu.2", "truth.s5lung.002.O.se.1", "truth.s5.000.n_donors",
            "s5.sigma_bounds"} <= names
    values = {x["quantity"]: x["value"] for x in ctx.rows}
    assert (values["s5.j"], values["s5lung.j"], values["s5.n_profiles"], values["s5.001.K"]) == (5, 4, 3, 2)
    assert values["s5.001.n_donors.1"] == 5 and values["s5.001.state.2"] == 2 and values["s5.001.edge"] == 11
    fitted = ctx.sets["immune"].fitted
    assert values["truth.s5.000.O.delta.3"] == fitted[0].delta["O"][2] and [f.K for f in fitted] == [3, 2, 2]
    assert fitted[1].mean_x_real.tolist() == [[0.9, 1.0], [0.7, 1.4]]
    # nothing is computed again when the rows are in the calibration table, or in the working file
    monkeypatch.setattr(s5, "fit_profile", lambda *a, **k: pytest.fail("computed again"))
    from_table = s5.prepare(calibration().add(ctx.rows), tmp_path / "b" / "cond", 5, designs=designs, sizes=SIZES)
    from_file = s5.prepare(calibration(), made["root"], 5, designs=designs, sizes=SIZES)
    assert same(ctx, from_table) and same(ctx, from_file) and not (tmp_path / "b").exists()
    assert from_table.rows == ctx.rows == from_file.rows
    other = calibration().add(ctx.rows).add([C.row(f"taucal.{C.tau_id(0.05, 0.3, 'median')}.tau_lat", 0.3, "")])
    with pytest.raises(pytest.fail.Exception):          # another tau_lat: the stored rows are not this design
        s5.prepare(other, tmp_path / "c" / "cond", 5, designs=designs, sizes=SIZES)
    # an interrupted call resumes: the working file holds the profiles computed so far
    monkeypatch.undo()
    monkeypatch.setattr(s5, "CHECKPOINT", 1)
    calls, fit = [], s5.fit_profile

    def stop_at_third(name, design, p, *a, **k):
        calls.append(p.profile_id)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return fit(name, design, p, *a, **k)

    monkeypatch.setattr(s5, "fit_profile", stop_at_third)
    with pytest.raises(KeyboardInterrupt):
        s5.prepare(calibration(), tmp_path / "e" / "cond", 5, designs=designs, sizes=SIZES, sets=("immune",))
    kept = C.read(s5.work_file(tmp_path / "e" / "cond", "immune"))
    assert "truth.s5.001.flagged" in kept and "s5.002.edge" not in kept and kept["s5.n_profiles"] == 3
    resumed = s5.prepare(calibration(), tmp_path / "e" / "cond", 5, designs=designs, sizes=SIZES, sets=("immune",))
    assert calls == ["000", "001", "002", "002"] and list(resumed.sets) == ["immune"]
    assert resumed.rows == [x for x in ctx.rows if x["quantity"].startswith(("s5.", "truth.s5."))]
    with pytest.raises(ValueError):
        s5.prepare(calibration(), tmp_path / "d" / "cond", designs={"lung": designs["lung"]})


# ----------------------------------------------------------------------------- a replicate
def test_round_robin_and_reproducible_replicates(made):
    ctx = made["ctx"]
    cell = D.cell("s5", "arm=alt")
    seen = {}
    for r in (0, 1, 3, 4, 5):
        rows = s5.replicate(cell, r, ctx)
        data = by_key(rows)[("dataset", "")]
        K = [3, 2, 2][r % 3]
        assert data["profile"] == f"{r % 3:03d}" and data["k_e"] == K and all(x["replicate"] == r for x in rows)
        assert data["shifted"] == int(common.rng(f"sim.cond.arm=alt.rep{r:04d}.alt").integers(0, K)) + 1
        assert sorted({x["method"] for x in rows}) == ["CWB", "M0", "M0b", "M2-L", "M2-O", "dataset"]
        states = [x for x in rows if x["method"] == "M2-O" and x["unit"].startswith("state")]
        assert [x["unit"] for x in states] == [f"state {k + 1}" for k in range(K)]
        assert [x["counted"] for x in states] == ([1, 1, 1] if K == 3 else [1, 0])
        # the contrast of the shifted state; with two states the one test of the edge, which is the first row
        assert [x["shifted"] for x in states] == ([int(k + 1 == data["shifted"]) for k in range(K)] if K == 3
                                                  else [1, int(data["shifted"] == 2)])
        naive = [x["shifted"] for x in rows if x["method"] == "M0b"]
        assert naive == [x["shifted"] for x in states]
        assert [x["n_donors"] for x in states] == made["designs"]["immune"].profiles[r % 3].n_donors.tolist()
        seen[r] = rows
    assert s5.replicate(cell, 4, ctx) == seen[4] and seen[1] != seen[4]              # the same profile, other draws
    assert len(store.records(seen[0])) == len(seen[0])
    with pytest.raises(ValueError):
        s5.replicate(D.cell("s4b", "T0"), 0, ctx)


def test_counts_rebuilt_from_the_stream(made):
    """b per donor, u per donor-state, g per unit (donor, tissue, state) and h per 10X run, also across states."""
    design, ctx = made["designs"]["immune"], made["ctx"]
    b, c = made["tables"]["immune"]
    p, f = design.profiles[0], ctx.sets["immune"].fitted[0]
    st, cell = s5.static(design, p), D.cell("s5", "arm=null")
    r = next(r for r in range(0, 30, 3) if s5.draw(cell, r, st, f, TAU_LAT, TAU_RUN_LAT).redraws == 0)
    drawn = s5.draw(cell, r, st, f, TAU_LAT, TAU_RUN_LAT)
    cells = pd.concat([c[c["block"] == i] for i in p.blocks]).join(b, on="block")
    ds = sorted(set(zip(cells["state"], cells["donor"])))
    units = sorted(set(zip(cells["state"], cells["donor"], cells["tissue"])))
    runs = sorted(set(cells["run"]))
    assert len({(d, t) for _, d, t in units}) < len(runs) < len(p.blocks)             # runs span blocks and states
    rng = common.rng(f"sim.cond.arm=null.rep{r:04d}")
    alpha = 0.3 * rng.standard_normal((N_DONORS, 2))
    zb, zu, zg, zh = (rng.standard_normal(n) for n in (N_DONORS, len(ds), len(units), len(runs)))
    eps = rng.standard_normal((2, len(cells)))
    mean = np.empty((2, len(cells)))
    for i, x in enumerate(cells.itertuples()):
        t = math.atanh(0.3) + TAU_LAT * (zb[x.donor] + zu[ds.index((x.state, x.donor))]
                                         + zg[units.index((x.state, x.donor, x.tissue))]) / math.sqrt(2)
        rho = math.tanh(t + TAU_RUN_LAT * zh[runs.index(x.run)])
        e = (eps[0, i], rho * eps[0, i] + math.sqrt(1 - rho ** 2) * eps[1, i])
        for g in (0, 1):
            mean[g, i] = x.lib_raw * math.exp(f.m[x.state, g] + alpha[x.donor, g] + f.sigma[x.state, g] * e[g])
    y = rng.poisson(mean)
    assert np.array_equal(drawn.ya, y[0]) and np.array_equal(drawn.yb, y[1])
    assert drawn.present.all() and drawn.shifted == -1 and drawn.ya.dtype == float


def test_a_block_that_fails_detection_is_redrawn_and_then_absent(made, monkeypatch):
    design, ctx = made["designs"]["immune"], made["ctx"]
    f0 = ctx.sets["immune"].fitted[0]
    st, cell = s5.static(design, design.profiles[0]), without(D.cell("s5", "arm=null"), "memento")
    m = f0.m.copy()
    m[0, 0] -= 12.0                                     # the TF is never detected in state 1
    f = dataclasses.replace(f0, m=m)
    monkeypatch.setattr(G, "MAX_REDRAWS", 3)
    drawn = s5.draw(cell, 0, st, f, TAU_LAT, TAU_RUN_LAT)
    first = st.cell_state[st.block_ptr[:-1]] == 0
    assert np.array_equal(drawn.present, ~first) and drawn.redraws >= 3 * first.sum()
    rows = by_key(s5.analyse(cell, 0, st, f, drawn, 5))
    assert (rows[("dataset", "")]["absent"], rows[("dataset", "")]["redraws"]) == (first.sum(), drawn.redraws)
    # state 1 has no donor left: the fit holds the states 2 and 3, whose two contrasts are one test
    assert [rows[("M2-O", f"state {k}")]["counted"] for k in (1, 2, 3)] == [0, 1, 0]
    assert rows[("M2-O", "state 1")]["status"] == "untestable" and rows[("M0b", "state 1")]["status"] == "untestable"
    assert rows[("M2-O", "state 2")]["true_delta"] == pytest.approx(f.mu["O"][1] - f.mu["O"][2])
    assert rows[("M2-O", "state 3")]["true_delta"] == pytest.approx(f.mu["O"][2] - f.mu["O"][1])
    assert rows[("M2-O", "units")]["donors_1"] == 0 and rows[("M2-O", "units")]["n_states"] == 2
    assert [rows[("M0", f"state {k}")]["counted"] for k in (1, 2, 3)] == [0, 1, 0]


def test_rows_equal_direct_calls_of_the_estimator_modules(made):
    design, ctx = made["designs"]["immune"], made["ctx"]
    b, c = made["tables"]["immune"]
    p, f = design.profiles[0], ctx.sets["immune"].fitted[0]
    st, cell, r = s5.static(design, p), D.cell("s5", "arm=alt"), 6
    drawn = s5.draw(cell, r, st, f, TAU_LAT, TAU_RUN_LAT)
    rows = by_key(s5.analyse(cell, r, st, f, drawn, 5))
    rng = common.rng(f"sim.cond.arm=alt.rep{r:04d}.jk")
    info = b.loc[p.blocks].reset_index(drop=True)
    for scale, k in (("O", 0), ("L", 2)):
        block = []
        rng = common.rng(f"sim.cond.arm=alt.rep{r:04d}.jk")
        for i in range(len(info)):
            sl = slice(st.block_ptr[i], st.block_ptr[i + 1])
            groups = U.jackknife_groups(sl.stop - sl.start, rng)
            block.append(U.pair_z(drawn.ya[sl], drawn.yb[sl], st.lib_dx[sl], groups, drawn.ya[sl], drawn.yb[sl],
                                  st.lib_raw[sl], False, True)[k])
        block = np.array(block)
        zeta, v, state, donor = [], [], [], []
        for (s, d), mine in info.groupby(["state", "donor"]):
            unit = [U.unit_statistic(block[u.index, U.Z], block[u.index, U.V], u["n_qc"].to_numpy(float),
                                     eligible=block[u.index, U.ELIGIBLE] > 0) for _, u in mine.groupby("tissue")]
            value = U.donor_state_value(np.array([x[0] for x in unit]), np.array([x[1] for x in unit]))
            if not math.isnan(value[0]):
                zeta.append(value[0]), v.append(value[1]), state.append(s), donor.append(d)
        zeta, v, state, donor = (np.array(x) for x in (zeta, v, state, donor))
        keep = np.isin(state, np.flatnonzero(np.bincount(state, minlength=3) >= 5))          # J* = 5 donors
        fit = stage2.fit(zeta[keep], v[keep], state[keep], donor[keep]) if len(set(state[keep])) >= 2 else None
        for j in range(3):
            got = rows[(f"M2-{scale}", f"state {j + 1}")]
            if fit is None or j not in fit.states:
                assert got["status"] == "untestable"
                continue
            want = stage2.contrast(fit, j)
            assert [got[x] for x in ("estimate", "se", "df", "p_value", "lo", "hi", "p_treat")] == pytest.approx(
                [want.delta, want.se, want.df, want.p, want.lo, want.hi, want.p_treat], rel=1e-10)
            truth = s5.true_contrasts(f.mu[scale], fit.states)[list(fit.states).index(j)]
            assert got["true_delta"] == pytest.approx(truth, nan_ok=True)
            if math.isfinite(truth):
                assert got["covered"] == int(want.lo <= truth <= want.hi)
        if fit is not None and scale == "O":
            om = rows[("M2-O", "omnibus")]
            assert om["p_value"] == pytest.approx(stage2.omnibus(fit).p)
            assert om["p_region"] == pytest.approx(stage2.omnibus(fit, s5.true_contrasts(f.mu["O"], fit.states)).p)
            assert om["noncoverage"] == int(om["p_region"] < 0.05)
            assert rows[("CWB", "omnibus")]["p_value"] == CMP.cwb(fit, common.rng(
                f"sim.cond.arm=alt.rep{r:04d}.cwb")).p
    # M0 and M0b on the pooled cells of the three states
    cells = [N.Cells(drawn.ya[sl], drawn.yb[sl], st.lib_dx[sl]) for sl in
             (slice(st.state_ptr[k], st.state_ptr[k + 1]) for k in range(3))]
    pools = N.pool_statistics(cells)
    for method, test in (("M0", N.m0(pools)), ("M0b", N.m0b(pools))):
        for j in range(3):
            got = rows[(method, f"state {j + 1}")]
            assert (got["estimate"], got["se"], got["p_value"], got["decision"]) == pytest.approx(
                (test.estimate[j], test.se[j], test.p[j], int(test.reject[j])))
            assert got["true_delta"] == pytest.approx(f.delta["O"][j]) and got["counted"] == 1


def test_lung_arm_and_memento(made, monkeypatch):
    ctx = made["ctx"]
    rows = s5.replicate(D.cell("s5", "arm=lung"), 1, ctx)
    keyed = by_key(rows)
    assert sorted({x["method"] for x in rows}) == ["CWB", "M2-O", "dataset", "replication count"]
    ps = ctx.sets["lung"]
    st, f = ps.static(1), ps.fitted[1]
    drawn = s5.draw(D.cell("s5", "arm=lung"), 1, st, f, TAU_LAT, TAU_RUN_LAT)
    cells = [N.Cells(drawn.ya[sl], drawn.yb[sl], st.lib_dx[sl], donor=st.cell_donor[sl]) for sl in
             (slice(st.state_ptr[k], st.state_ptr[k + 1]) for k in range(2))]
    rep = N.donor_replication(cells)
    for k in range(2):
        got = keyed[("replication count", f"state {k + 1}")]
        assert (got["decision"], got["n_pos"], got["n_neg"]) == (int(rep.replicated[k]), rep.n_pos[k], rep.n_neg[k])
        assert got["true_delta"] == pytest.approx(f.delta["O"][k]) and got["status"] == "decided"
    assert keyed[("dataset", "")]["shifted"] == 0 and ps.j == 4
    calls = []

    def stub(counts, state, donor, k, l, stream, **how):
        calls.append((counts, state, donor, k, l, stream))
        return CMP.Result("memento", p=0.2, reject=False, estimate=0.1, se=0.05, info={"size_genes": "all"})

    monkeypatch.setattr(CMP, "memento_test", stub)
    cell = D.cell("s5", "arm=null")
    got = by_key(s5.replicate(cell, 0, ctx))[("memento", R.PAIR)]
    assert (got["p_value"], got["decision"], got["size_genes"], got["scale"]) == (0.2, 0, "all", "raw")
    counts, state, donor, k, l, stream = calls[0]
    st = ctx.sets["immune"].static(0)
    n = int(st.state_ptr[2])                            # the cells of the first two states of the profile
    drawn = s5.draw(cell, 0, st, ctx.sets["immune"].fitted[0], TAU_LAT, TAU_RUN_LAT)
    assert (k, l, stream) == (0, 1, "sim.cond.arm=null.rep0000.memento") and counts.shape == (n, 3)
    assert np.array_equal(counts[:, 0], drawn.ya[:n]) and np.array_equal(state, st.cell_state[:n])
    assert np.array_equal(counts[:, 2], np.maximum(st.lib_raw[:n] - drawn.ya[:n] - drawn.yb[:n], 0))
    assert ("memento", R.PAIR) not in by_key(s5.replicate(cell, 501, ctx))            # the first 500 replicates


# ----------------------------------------------------------------------------- M2 rows on a hand-built fit
def test_m2_rows_on_a_hand_built_fit(made):
    ctx, design = made["ctx"], made["designs"]["immune"]
    st = s5.static(design, design.profiles[0])
    rng = np.random.default_rng(4)
    zeta, v = 0.3 + 0.05 * rng.standard_normal(st.n_ds), np.full(st.n_ds, 0.004)
    sc = s5.scale_fit(st, zeta, v, 5)
    fit = stage2.fit(zeta, v, st.ds_state, st.ds_donor)
    assert sc.fit.mu.tolist() == fit.mu.tolist() and sc.donors.tolist() == [6, 6, 6] and sc.eligible.all()
    base = {"method": "M2-O", "scale": "O", "analysis": ""}
    f = dataclasses.replace(ctx.sets["immune"].fitted[0], mu={"O": fit.mu.copy(), "L": fit.mu.copy()})
    rows = s5.m2_rows(dict(base), sc, st, f, "O")
    assert [x["unit"] for x in rows] == ["units", "state 1", "state 2", "state 3", "omnibus"]
    for k in range(3):                                  # the truth at the estimate: covered, the region holds it
        assert rows[1 + k]["true_delta"] == pytest.approx(stage2.contrast(fit, k).delta, abs=1e-15)
        assert (rows[1 + k]["covered"], rows[1 + k]["counted"], rows[1 + k]["state_code"]) == (1, 1, k)
    assert rows[-1]["p_region"] == pytest.approx(1.0) and rows[-1]["noncoverage"] == 0
    far = dataclasses.replace(f, mu={"O": fit.mu + np.array([0.5, 0.0, 0.0])})
    rows = s5.m2_rows(dict(base), sc, st, far, "O", shifted=1)
    want = stage2.omnibus(fit, s5.true_contrasts(far.mu["O"], fit.states))
    assert (rows[-1]["p_region"], rows[-1]["noncoverage"]) == (pytest.approx(want.p), 1) and want.p < 0.05
    assert [x["covered"] for x in rows[1:4]] == [0, 0, 0] and [x["shifted"] for x in rows[1:4]] == [0, 1, 0]
    assert rows[1]["true_delta"] == pytest.approx(stage2.contrast(fit, 0).delta + 0.5)
    # a state below the donor minimum leaves the fit: two states, one test, true contrasts among the two
    short = zeta.copy()
    short[np.flatnonzero(st.ds_state == 1)[:2]] = np.nan
    sc2 = s5.scale_fit(st, short, v, 5)
    assert sc2.donors.tolist() == [6, 4, 6] and sc2.fit.states.tolist() == [0, 2]
    rows = s5.m2_rows(dict(base), sc2, st, f, "O")
    assert [x["counted"] for x in rows[1:4]] == [1, 0, 0] and rows[2]["status"] == "untestable"
    assert rows[3]["true_delta"] == pytest.approx(f.mu["O"][2] - f.mu["O"][0]) and "true_delta" not in rows[2]
    assert s5.scale_fit(st, short, v, 7).fit is None                           # no state with 7 donors
    none = s5.m2_rows(dict(base), s5.scale_fit(st, short, v, 7), st, f, "O")
    assert [x["status"] for x in none[1:]] == ["untestable"] * 4 and "noncoverage" not in none[-1]
    assert s5.true_contrasts([0.1, 0.4, 0.7], np.array([0, 2])).tolist() == pytest.approx([-0.6, 0.6])


def test_combine_is_the_unit_statistic_and_the_donor_state_value(made):
    design = made["designs"]["immune"]
    st = s5.static(design, design.profiles[1])
    rng = np.random.default_rng(9)
    values = np.zeros((st.n_blocks, 6))
    values[:, U.Z], values[:, U.V] = rng.normal(0.3, 0.1, st.n_blocks), rng.uniform(0.002, 0.01, st.n_blocks)
    values[:, U.ELIGIBLE] = rng.random(st.n_blocks) > 0.15
    zeta, v = s5.combine(st, values)
    unit_of_block = np.repeat(np.arange(st.n_units), st.unit_blocks)
    for i in range(st.n_ds):
        units = []
        for u in np.flatnonzero(st.unit_ds == i):
            blk = np.flatnonzero((unit_of_block == u) & (values[:, U.ELIGIBLE] > 0))
            w = st.block_n_qc[blk] / st.block_n_qc[blk].sum()
            if len(blk):                                # zeta_r = sum w_l zeta_rl, v_r = sum w_l^2 v_rl
                units.append((float(w @ values[blk, U.Z]), float(w ** 2 @ values[blk, U.V])))
        if units:                                       # equal weights per tissue
            assert zeta[i] == pytest.approx(np.mean([x[0] for x in units]))
            assert v[i] == pytest.approx(sum(x[1] for x in units) / len(units) ** 2)
        else:
            assert math.isnan(zeta[i]) and math.isnan(v[i])
    assert np.isnan(zeta).sum() < st.n_ds


# ----------------------------------------------------------------------------- tables
def contrast(r, k, profile, k_e, n_donors, status="decided", testable=1, covered=1, decision=0, counted=1,
             method="M2-O", **more) -> dict:
    out = {"replicate": r, "method": method, "scale": "O", "unit": f"state {k}", "status": status,
           "profile": profile, "k_e": k_e, "n_donors": n_donors, "counted": counted, "true_delta": 0.02 * k,
           "state_code": k - 1, "shifted": 0}
    if status == "decided":
        out |= {"testable": testable, "covered": covered, "decision": decision, "p_value": 0.01 if decision else 0.5,
                "p_treat": 0.9, "estimate": 0.02 * k + 0.01, "se": 0.05, "df": 6.0}
    elif status == "untestable":
        out |= {"testable": 0}
    return out | more


def omnibus(r, profile, k_e, status="decided", noncoverage=0, decision=0) -> dict:
    out = {"replicate": r, "method": "M2-O", "scale": "O", "unit": "omnibus", "status": status, "profile": profile,
           "k_e": k_e}
    return out | ({"testable": 1, "noncoverage": noncoverage, "decision": decision} if status == "decided" else {})


def null_records() -> list[dict]:
    """Five replicates of the null arm on the profiles 000 (K_e = 3; replicates 0, 1), 001 (K_e = 2; 2, 3) and
    002 (K_e = 3; 4)."""
    no_stat = R.NO_STATISTIC
    rows = [contrast(0, 1, "000", 3, 5), contrast(0, 2, "000", 3, 9, covered=0, decision=1),
            contrast(0, 3, "000", 3, 12, status="untestable"), omnibus(0, "000", 3, noncoverage=1),
            contrast(1, 1, "000", 3, 5), contrast(1, 2, "000", 3, 9), contrast(1, 3, "000", 3, 12, decision=1),
            omnibus(1, "000", 3),
            contrast(2, 1, "001", 2, 16, covered=0, decision=1), contrast(2, 2, "001", 2, 16, covered=0, decision=1,
                                                                          counted=0),
            omnibus(2, "001", 2, status="untestable"),
            contrast(3, 1, "001", 2, 16, status=FAILED), contrast(3, 2, "001", 2, 16, status=FAILED, counted=0),
            omnibus(3, "001", 2, status=FAILED),
            contrast(4, 1, "002", 3, 5), contrast(4, 2, "002", 3, 9, status=no_stat, testable=1),
            contrast(4, 3, "002", 3, 12, status="untestable"), omnibus(4, "002", 3)]
    for r, profile, k_e in ((0, "000", 3), (1, "000", 3), (2, "001", 2), (3, "001", 2), (4, "002", 3)):
        rows.append({"replicate": r, "method": "dataset", "unit": "", "scale": "", "status": "decided",
                     "profile": profile, "k_e": k_e, "redraws": r, "absent": int(r == 3)})
        rows.append({"replicate": r, "method": "M2-O", "scale": "O", "unit": "units", "status": "decided",
                     "profile": profile, "k_e": k_e})
        for k in range(1, k_e + 1):
            rows.append(contrast(r, k, profile, k_e, [5, 9, 12][k - 1], decision=int(r == 1), method="M0b",
                                 counted=int(k_e > 2 or k == 1)))
    return rows


def test_tables_from_hand_written_records(made, tmp_path):
    root, ctx = tmp_path / "sim" / "cond", made["ctx"]
    null, alt = small(D.cell("s5", "arm=null"), 5), small(D.cell("s5", "arm=alt"), 5)
    store.Store(tmp_path / "sim", null.stem).write(range(5), null_records())
    store.Store(tmp_path / "sim", alt.stem).write(range(3), [x for x in null_records() if x["replicate"] < 3])
    assert (tmp_path / "sim" / "cond" / "arm=null.parquet").is_dir()
    out = s5.tables([null, alt, D.cell("s4b", "T0")], root, ctx)
    assert set(out) == {"sim_cond_plasmode", "sim_cond_s5_pooled", "switch_inputs"}
    skipped = [("sim.cond.arm=alt", 3, 5)]
    assert ctx.skipped == skipped and all(x.attrs["skipped"] == skipped for x in out.values())
    # the companion table: m_r, x_r, rejections against 0 and the HTZ columns
    c = out["sim_cond_s5_pooled"]
    assert list(c.columns) == s5.POOLED_COLUMNS and c["replicate"].tolist() == [0, 1, 2, 3, 4]
    assert c["profile"].tolist() == ["000", "000", "001", "001", "002"] and set(c["cell_id"]) == {"arm=null"}
    got = c[["m_r", "x_r", "rejections_0", "htz_testable", "htz_noncoverage"]].values.tolist()
    assert got == [[2, 1, 1, 1, 1],                     # two testable contrasts, one interval misses, region misses
                   [3, 0, 1, 1, 0],
                   [1, 1, 1, 0, 0],                     # K_e = 2: the two contrasts once; omnibus not testable
                   [1, 1, 1, 1, 1],                     # a failed fit: its contrast and its region count as events
                   [2, 2, 2, 1, 1]]                     # a testable contrast without a statistic: a failed replicate
    assert c["status"].tolist() == ["decided", "decided", "decided", FAILED, R.NO_STATISTIC]
    # the count rows of the rule
    s = out["switch_inputs"].set_index("role")
    assert list(out["switch_inputs"].columns) == s5.SWITCH_COLUMNS and (s["entry"] == 3).all()
    named = s.loc["named", ["R", "n_decided", "n_untestable", "n_failed", "n_events", "n_tests"]].tolist()
    assert named == [5, 5, 0, 3, 2, 9] and named[3] + named[4] == c["x_r"].sum() and named[5] == c["m_r"].sum()
    assert s.loc["veto", ["R", "n_decided", "n_untestable", "n_failed", "n_events"]].tolist() == [5, 4, 1, 2, 1]
    assert (s.loc["veto", "candidate"], s.loc["named", "decision"], s.loc["named", "cell_id"]) == \
        ("point_null", "non-coverage", "arm=null")
    # the summary table
    t = out["sim_cond_plasmode"]
    assert list(t.columns) == s5.COLUMNS and set(t["cell_id"]) == {"arm=null"}

    def one(method, band="all", k_class="all"):
        q = t[(t["method"] == method) & (t["band"] == band) & (t["k_class"] == k_class)]
        assert len(q) == 1, (method, band, k_class, len(q))
        return q.iloc[0]

    row = one("M2-O contrast CI")                       # the pooled non-coverage, the profile as the cluster
    kg = intervals.korn_graubard([1, 2, 2], [5, 2, 2])
    assert (row["x"], row["n_tests"], row["clusters"], row["rate"], row["lo"], row["hi"]) == \
        (5, 9, 3, 5 / 9, kg.lower, kg.upper)
    assert (row["x"], row["n_tests"]) == (c["x_r"].sum(), c["m_r"].sum()) and row["failures"] == "event"
    assert (row["R"], row["n_decided"], row["class"], row["label_kind"]) == (5, 5, "D", "coverage")
    assert row["label"] == summary.class_wording(summary.coverage_label(kg.lower, kg.upper, "non_coverage"), "D", 5)
    assert row["role"] == "cond.fdr_claim_rule:named" and one("M2-O contrast t")["role"] == ""
    assert one("M2-O omnibus region")["role"] == "cond.fdr_claim_rule:veto"
    assert one("M2-O contrast CI", band="5-7")["role"] == ""
    assert (row["boot_lo"], row["boot_hi"]) == summary.bootstrap_interval(
        np.array([[1, 5], [2, 2], [2, 2]]), summary.ratio_of_sums,
        "sim.cond.arm=null.mcboot.plasmode.M2-O_contrast_CI.all.band=all.K=all")
    row = one("M2-O omnibus region")
    assert (row["x"], row["n_tests"], row["clusters"]) == (3, 4, 3) == (c["htz_noncoverage"].sum(), 4, 3)
    row = one("M2-O contrast t")                        # rejections against 0: a band label, failures left out
    assert (row["x"], row["n_tests"], row["n_failed"], row["failures"], row["label_kind"]) == (3, 7, 2, "excluded",
                                                                                              "band")
    kg = intervals.korn_graubard([2, 1, 0], [5, 1, 1])
    assert (row["lo"], row["hi"], row["label"]) == (kg.lower, kg.upper, summary.band_label(kg.lower, kg.upper))
    assert row["true_delta"] == pytest.approx(np.mean([0.02, 0.04, 0.02, 0.04, 0.06, 0.02, 0.02]))
    assert row["bias_delta"] == pytest.approx(0.01) and row["se_mean"] == pytest.approx(0.05)
    got = {b: (one("M2-O contrast t", band=b)["x"], one("M2-O contrast t", band=b)["n_tests"])
           for b in ("5-7", "8-11", "12-15", "16+")}
    assert got == {"5-7": (0, 3), "8-11": (1, 2), "12-15": (1, 1), "16+": (1, 1)}
    assert (one("M2-O contrast t", k_class="3-5")["x"], one("M2-O contrast t", k_class="3-5")["n_tests"]) == (2, 6)
    assert one("M2-O contrast t", k_class="2")["n_tests"] == 1
    assert t[(t["method"] == "M2-O contrast t") & (t["k_class"] == "6+")].empty             # an empty class
    assert t[(t["method"] == "M2-O omnibus") & (t["band"] != "all")].empty                 # one test per replicate
    row = one("M0b")
    assert (row["x"], row["n_tests"], row["clusters"], row["label_kind"]) == (3, 11, 3, "band")     # K_e = 2 once
    assert math.isnan(one("M2-L contrast t")["rate"]) and one("M2-L contrast t")["n_tests"] == 0
    assert (row["j"], row["n_profiles"], row["tau_lat"], row["redraws"], row["absent"]) == (5, 3, TAU_LAT, 10, 1)
    assert row["mean_x_real"] == pytest.approx(np.mean([f.mean_x_real.mean() for f in ctx.sets["immune"].fitted]))


def test_alt_arm_rows_for_the_shifted_state_and_the_others(made, tmp_path):
    root, ctx = tmp_path / "sim" / "cond", made["ctx"]
    alt = small(D.cell("s5", "arm=alt"), 3)
    rows = [contrast(0, 1, "000", 3, 5, decision=1, shifted=1), contrast(0, 2, "000", 3, 9),
            contrast(0, 3, "000", 3, 12, decision=1), omnibus(0, "000", 3, decision=1),
            contrast(1, 1, "000", 3, 5), contrast(1, 2, "000", 3, 9, shifted=1), contrast(1, 3, "000", 3, 12),
            omnibus(1, "000", 3),
            contrast(2, 1, "001", 2, 16, decision=1, shifted=1), contrast(2, 2, "001", 2, 16, counted=0, shifted=1),
            omnibus(2, "001", 2, decision=1)]
    rows += [{"replicate": r, "method": "dataset", "unit": "", "scale": "", "status": "decided", "profile": "000",
              "k_e": 3, "redraws": 0, "absent": 0, "shifted": 1} for r in range(3)]
    store.Store(tmp_path / "sim", alt.stem).write(range(3), rows)
    out = s5.tables([alt], root, ctx)
    assert out["sim_cond_s5_pooled"].empty and out["switch_inputs"].empty and ctx.skipped == []
    assert list(out["sim_cond_s5_pooled"].columns) == s5.POOLED_COLUMNS
    t = out["sim_cond_plasmode"]
    t = t[t["method"] == "M2-O contrast t"].set_index(["state_set", "band", "k_class"])
    got = {k: (int(v["x"]), int(v["n_tests"])) for k, v in t.iterrows()}
    assert got == {("shifted", "all", "all"): (2, 3), ("other", "all", "all"): (1, 4),
                   ("shifted", "5-7", "all"): (1, 1), ("shifted", "8-11", "all"): (0, 1),
                   ("shifted", "16+", "all"): (1, 1), ("shifted", "all", "3-5"): (1, 2),
                   ("shifted", "all", "2"): (1, 1)}
    assert (t["label"] == "").all() and (t["label_kind"] == "").all()             # a power: no label
    assert t.loc[("shifted", "all", "all"), "true_delta"] == pytest.approx(np.mean([0.02, 0.04, 0.02]))
    every = out["sim_cond_plasmode"]
    assert not every["method"].str.contains("CI|region").any()                    # no coverage rows in the alt arm
    assert every[every["method"] == "M2-O omnibus"]["x"].tolist()[0] == 2


def test_replicates_pass_through_the_store_and_the_tables(made, tmp_path, monkeypatch):
    monkeypatch.setattr(CMP, "memento_test", lambda *a, **k: CMP.Result("memento", p=0.5, reject=False))
    root, ctx = tmp_path / "sim" / "cond", made["ctx"]
    cells = [small(D.cell("s5", f"arm={arm}"), 3) for arm in ("null", "alt", "lung")]
    for cell in (cells[0], cells[2]):
        assert store.run(store.Store(root.parent, cell.stem), cell.R, lambda r: s5.replicate(cell, r, ctx)) == 3
        assert s5.stored(cell, root) == 3
    out = s5.tables(cells, root, ctx)
    t, pooled = out["sim_cond_plasmode"], out["sim_cond_s5_pooled"]
    assert set(t["cell_id"]) == {"arm=null", "arm=lung"} and ctx.skipped == [("sim.cond.arm=alt", 0, 3)]
    assert pooled["profile"].tolist() == ["000", "001", "002"] and (pooled["status"] == "decided").all()
    rec = store.Store(root.parent, cells[0].stem).read()
    states = rec[(rec["method"] == "M2-O") & rec["unit"].str.startswith("state") & (rec["counted"] == 1)]
    assert pooled["m_r"].tolist() == states.groupby("replicate")["testable"].sum().astype(int).tolist()
    assert pooled["x_r"].tolist() == (states["testable"].eq(1) & states["covered"].eq(0)).groupby(
        states["replicate"]).sum().tolist()
    null = t[t["cell_id"] == "arm=null"].set_index(["method", "band", "k_class"])
    assert null.loc[("M2-O contrast CI", "all", "all"), "n_tests"] == pooled["m_r"].sum()
    assert null.loc[("M2-O contrast CI", "all", "all"), "x"] == pooled["x_r"].sum()
    assert null.loc[("memento", "all", "all"), "n_tests"] == 3 and null.loc[("M0", "all", "all"), "n_tests"] == 5
    lung = t[t["cell_id"] == "arm=lung"].set_index(["method", "band", "k_class"])
    assert lung.loc[("replication count", "all", "all"), "n_tests"] == 3 + 2 + 2            # every edge-state
    assert lung.loc[("replication count", "4-7", "all"), "n_tests"] == 7 and lung["j"].eq(4).all()
    assert set(lung.index.get_level_values(0)) == {"CWB", "M2-O TREAT", "M2-O contrast CI", "M2-O contrast t",
                                                   "M2-O omnibus", "M2-O omnibus region", "replication count"}
