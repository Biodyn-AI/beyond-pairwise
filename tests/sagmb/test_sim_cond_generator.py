"""Tests of the data generator of the C1 simulation (``sagmb.sim.cond.generator``), on the small hand-made design
values of ``test_sim_cond_calibrate``:

* the donor pool, the donors of each state and the unit sizes; a dataset from its label, replicate by replicate;
* the counts of an S0 dataset against a loop over its units written from the key text;
* the defining feature of each scenario in a drawn dataset: the shifted detection of S1 (i), the two sub-states of
  S2b, the half of the donors of the half-donor arm, the two runs, the zero inflation and the gamma factor, the 200
  genes of S6, the dominant share, the single block of D-var;
* a run-arm dataset with shares as close to 1 as the real ones (a unit with one run, or with a second run of a few
  cells) through the analysis of a replicate;
* the redraw rule on a detection so low that units fail;
* the large units on common random numbers: the inverse-CDF Poisson draw against scipy, counts as a monotone
  function of their parameters, and the unit z against the numpy reference of ``sagmb.cond.stats``.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_cond_generator.py``
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy import integrate, stats

from sagmb import common
from sagmb.cond import stats as S
from sagmb.sim.cond import calibrate as C
from sagmb.sim.cond import design as D
from sagmb.sim.cond import generator as G
from test_sim_cond_calibrate import VALUES, table


@pytest.fixture(scope="module")
def cal() -> C.Calibration:
    return table()


def pooled(ds: G.Dataset, state: int, what=lambda u: u.block.counts) -> np.ndarray:
    """The cells of the units of one state, side by side."""
    return np.concatenate([what(u) for u in ds.units if u.state == state], axis=-1)


# ----------------------------------------------------------------------------- design of a dataset
def test_donor_pool_donors_per_state_and_unit_sizes(cal):
    assert [G.pool(J) for J in (4, 5, 6, 8, 12, 16, 24)] == [6, 8, 9, 12, 18, 23, 35]
    assert all(G.pool(J) == math.ceil(J / 0.7) for J in (4, 5, 6, 8, 12, 16, 24)) and G.pool(7) == 10
    z = common.rng("test.sim_cond_generator.sizes").standard_normal(2000)
    want = [min(500, max(50, round(200 * math.exp(0.5 * x)))) for x in z]
    assert G.unit_cells(200, z).tolist() == want and {50, 500} <= set(want)
    for J, nbar in ((4, 50), (5, 200), (16, 800)):
        cell = D.cell("s0", f"J={J},nbar={nbar},tau=0.05,rho0=0.3,pair=median")
        ds = G.draw(cell, 3, C.params(cell, cal))
        pairs = [(u.donor, u.state) for u in ds.units]
        assert ds.K == 4 and ds.info["pool"] == G.pool(J) and pairs == sorted(set(pairs))      # one unit per pair
        assert [sum(k == s for _, s in pairs) for k in range(4)] == [J] * 4                     # J donors per state
        assert {d for d, _ in pairs} <= set(range(G.pool(J)))
        n = np.array([u.block.n_cells for u in ds.units])
        assert n.min() >= 50 and n.max() <= 500 and len(ds.info["rho"]) == len(ds.units) == 4 * J
        for u in ds.units[:5]:
            y, lib = u.block.counts, u.block.lib
            assert y.shape == (2, len(lib)) and u.block.raw is None and u.block.lib_raw is None
            assert np.all(y >= 0) and np.all(y == np.rint(y)) and np.all(lib >= y.sum(axis=0))
            assert u.run is None and u.lib_all is None and u.substate is None and u.true_state is None
            assert S.detected(u.block).all()


def test_dataset_comes_from_its_label_and_changes_with_the_replicate(cal, monkeypatch):
    cell = D.cell("s0", "J=4,nbar=50,tau=0.1,rho0=0,pair=low")
    p = C.params(cell, cal)
    labels = []
    rng = common.rng
    monkeypatch.setattr(G.common, "rng", lambda label: labels.append(label) or rng(label))
    a, b, c = G.draw(cell, 7, p), G.draw(cell, 7, p), G.draw(cell, 8, p)
    assert labels == [cell.label(7), cell.label(7), cell.label(8)]
    assert labels[0] == "sim.cond.s0.J=4,nbar=50,tau=0.1,rho0=0,pair=low.rep0007"
    assert len(a.units) == len(b.units) and a.info["redraws"] == b.info["redraws"]
    for u, v in zip(a.units, b.units):
        assert (u.donor, u.state) == (v.donor, v.state)
        assert np.array_equal(u.block.counts, v.block.counts) and np.array_equal(u.block.lib, v.block.lib)
    assert [u.block.n_cells for u in a.units] != [u.block.n_cells for u in c.units]
    other = D.cell("s0", "J=4,nbar=50,tau=0.1,rho0=0.3,pair=low")
    assert [u.block.n_cells for u in G.draw(other, 7, C.params(other, cal)).units] != [u.block.n_cells for u in a.units]
    with pytest.raises(ValueError, match="scenario"):
        G.draw(D.cell("s2", "Delta_mix=1.0"), 0, p)


def test_counts_of_an_s0_dataset_against_a_loop_over_its_units(cal):
    cell = D.cell("s0", "J=5,nbar=200,tau=0.1,rho0=0.3,pair=median")
    p, r = C.params(cell, cal), 2
    ds = G.draw(cell, r, p)
    assert ds.info["redraws"] == 0                      # the loop below draws every unit once
    m, sig, tau_lat = p.m[0], p.sigma[0], p.tau_lat
    rng = common.rng(cell.label(r))
    pool = math.ceil(5 / 0.7)
    donors = [sorted(rng.permutation(pool)[:5]) for _ in range(4)]
    za, zeta = rng.standard_normal((pool, 2)), rng.standard_normal(pool)
    zb, zu, zn = rng.standard_normal(pool), rng.standard_normal((pool, 4)), rng.standard_normal((pool, 4))
    units = sorted((j, k) for k in range(4) for j in donors[k])
    size = {u: min(500, max(50, round(200 * math.exp(0.5 * zn[u])))) for u in units}
    total = sum(size.values())
    zl, e = rng.standard_normal(total), rng.standard_normal((2, total))
    lam, depth, rho, at = np.empty((2, total)), np.empty(total), {}, 0
    for j, k in units:
        sl = slice(at, at + size[(j, k)])
        at = sl.stop
        depth[sl] = np.exp(math.log(VALUES.S) + VALUES.sd_eta * zeta[j] + VALUES.sd_lib * zl[sl])
        rho[(j, k)] = math.tanh(math.atanh(0.3) + tau_lat / math.sqrt(2) * zb[j] + tau_lat / math.sqrt(2) * zu[j, k])
        eps_b = rho[(j, k)] * e[0, sl] + math.sqrt(1 - rho[(j, k)] ** 2) * e[1, sl]
        lam[0, sl] = depth[sl] * np.exp(m[0] + 0.3 * za[j, 0] + sig[0] * e[0, sl])
        lam[1, sl] = depth[sl] * np.exp(m[1] + 0.3 * za[j, 1] + sig[1] * eps_b)
    y, rest = rng.poisson(lam), rng.poisson(depth)
    assert [(u.donor, u.state) for u in ds.units] == units
    assert np.array_equal(np.concatenate([u.block.counts for u in ds.units], axis=1), y)
    assert np.array_equal(np.concatenate([u.block.lib for u in ds.units]), y.sum(axis=0) + rest)
    assert np.allclose(ds.info["rho"], [rho[u] for u in units], atol=1e-12)


# ----------------------------------------------------------------------------- scenarios
def test_s1_factor_i_shifts_the_tf_detection_of_state_1(cal):
    cell = D.cell("s1", "factor=i,rho0=0.3")
    ds = G.draw(cell, 0, C.params(cell, cal))
    det = np.array([(pooled(ds, k) > 0).mean(axis=1) for k in range(4)])
    assert det[0, 0] > 0.38 and np.all(det[1:, 0] < 0.2)                # TF: 0.5 in state 1, 0.1 in states 2-4
    assert np.all(np.abs(det[:, 1] - 0.45) < 0.12)                      # the target keeps the median detection
    depth = D.cell("s1", "factor=ii,rho0=0")                            # (ii): the depth of state 1 is the largest
    lib = G.draw(depth, 0, C.params(depth, cal))
    med = [np.median(pooled(lib, k, lambda u: u.block.lib)) for k in range(4)]
    assert med[0] > 3 * max(med[1:]) and 6000 < med[0] < 13000 and all(1300 < x < 3000 for x in med[1:])


def test_s2b_state_1_is_a_mixture_of_two_sub_states(cal):
    cell = D.cell("s2b", "Delta_sub=1.0,rho0=0,s_pi=1.0")
    ds = G.draw(cell, 1, C.params(cell, cal))
    first = [u for u in ds.units if u.state == 0]
    pi = ds.info["pi"][[i for i, u in enumerate(ds.units) if u.state == 0]]
    assert len(first) == 16 and all(set(np.unique(u.substate)) == {0, 1} for u in first)
    assert all(u.substate is not None and not u.substate.any() for u in ds.units if u.state != 0)
    assert np.all(ds.info["pi"][[u.state != 0 for u in ds.units]] == 0) and np.all((pi > 0) & (pi < 1))
    assert 0.1 < pi.std() < 0.3                                         # logistic(N(0, 1)) has SD 0.21
    share = np.array([u.substate.mean() for u in first])
    n = np.array([u.block.n_cells for u in first])
    assert np.all(np.abs(share - pi) < 4 * np.sqrt(pi * (1 - pi) / n))  # each cell in sub-state 2 with probability pi_j
    sub, y = pooled(ds, 0, lambda u: u.substate), pooled(ds, 0)
    ratio = y[:, sub == 1].mean(axis=1) / y[:, sub == 0].mean(axis=1)
    assert np.all((1.9 < ratio) & (ratio < 3.9))                        # both log-means up by 1.0: a factor e
    same = D.cell("s2b", "Delta_sub=0.5,rho0=0.3,s_pi=0")
    assert set(G.draw(same, 0, C.params(same, cal)).info["pi"]) == {0.0, 0.5}      # s_pi = 0: equal shares


def test_s3_effect_in_every_donor_or_in_a_random_half(cal, monkeypatch):
    ids = ("arm=full,delta_1=0.15,J=8,nbar=200,tau=0.05", "arm=half,delta_1=0.15,J=8,nbar=200,tau=0.05")
    reach = [C.row(f"reach.{i}.{name}", 0, "stated") for i in ids for name in ("high", "unreachable")]
    full, half = (D.cell("s3", i) for i in ids)
    rho_1 = math.tanh(math.atanh(0.3) + 0.8)
    p_full, p_half = (replace(C.params(c, cal.add(reach), effect=0.8), tau_lat=0.0) for c in (full, half))
    labels = []
    rng = common.rng
    monkeypatch.setattr(G.common, "rng", lambda label: labels.append(label) or rng(label))
    ds = G.draw(full, 0, p_full)
    assert all(x == pytest.approx(rho_1 if u.state == 0 else 0.3) for u, x in zip(ds.units, ds.info["rho"]))
    assert labels == [full.label(0)] and "half_donors" not in ds.info
    ds = G.draw(half, 4, p_half)
    assert labels[1:] == [half.label(4), half.stream(4, "half")] and labels[2].endswith(".rep0004.half")
    chosen, first = set(ds.info["half_donors"].tolist()), {u.donor for u in ds.units if u.state == 0}
    assert len(chosen) == 4 and chosen < first and len(first) == 8      # half of state 1's 8 donors
    for u, x in zip(ds.units, ds.info["rho"]):
        assert x == pytest.approx(rho_1 if u.state == 0 and u.donor in chosen else 0.3)
    assert set(G.draw(half, 5, p_half).info["half_donors"].tolist()) != chosen


def test_run_arm_two_runs_per_unit(cal):
    cell = D.cell("run", "J=8,nbar=200,tau_run=0.05")
    p = C.params(cell, cal)
    ds = G.draw(cell, 0, p)
    assert ds.info["rho"].shape == (32, 2) and set(ds.info["share"]) <= set(VALUES.run_shares)
    assert len(set(ds.info["share"])) > 1
    for u, share, rho in zip(ds.units, ds.info["share"], ds.info["rho"]):
        n, n0 = u.block.n_cells, int(math.floor(share * u.block.n_cells + 0.5))
        assert u.run.tolist() == [0] * n0 + [1] * (n - n0) and n0 >= n - n0             # the larger run first
        assert rho[0] != rho[1] and abs(math.atanh(rho[0]) - math.atanh(rho[1])) < 6 * math.sqrt(2) * p.tau_run_lat
    none = G.draw(D.cell("run", "J=8,nbar=200,tau_run=0"), 0, C.params(D.cell("run", "J=8,nbar=200,tau_run=0"), cal))
    assert np.array_equal(none.info["rho"][:, 0], none.info["rho"][:, 1])               # no latent run effect
    assert G.run_split(0.5, 51) == 26 and G.run_split(0.999, 50) == 50 and G.run_split(0.61, 200) == 122


def test_run_arm_with_shares_close_to_one_goes_through_the_analysis(cal):
    """``sim.cond_run``: 'each unit's cells are split into 2 10X runs, with the larger run's share drawn from the
    empirical distribution of the largest-run share'.  The largest empirical shares are close to 1 (0.998), so the
    larger run can take every cell of a unit, or all but a few.  M0b and M2-O read such a unit whole; the simulated
    run-split placebo tests a unit only when both runs hold 50 cells and pass the detection rule."""
    from sagmb.sim import store
    from sagmb.sim.cond import replicate as R
    cell = D.cell("run", "J=8,nbar=200,tau_run=0.05")
    p = replace(C.params(cell, cal), run_shares=np.array([0.62, 0.99, 0.998]))
    ds = G.draw(cell, 0, p)
    n = np.array([u.block.n_cells for u in ds.units])
    second = np.array([int((u.run == 1).sum()) for u in ds.units])
    larger = [min(k, int(math.floor(s * k + 0.5))) for s, k in zip(ds.info["share"], n)]      # round half up
    assert second.tolist() == (n - larger).tolist() and set(ds.info["share"]) == {0.62, 0.99, 0.998}
    assert (second == 0).sum() >= 3 and ((second > 0) & (second < 4)).sum() >= 3 and (second >= 50).sum() >= 3
    assert all(u.run.tolist() == [0] * (k - m) + [1] * m for u, k, m in zip(ds.units, n, second))
    rows = R.analyse(cell, 0, ds)                       # every row of the plan, without an error
    assert {x["method"] for x in rows} == {"dataset", "M0b", "M2-O", D.RUN_SPLIT}
    assert len(store.records(rows)) == len(rows)        # and they are records that a store takes
    whole = {(x["method"], x["unit"]): x for x in rows if x["method"] in ("M0b", "M2-O")}
    assert whole[("M2-O", "units")]["n_units"] == whole[("M2-O", "units")]["n_eligible"] == len(ds.units) == 32
    for method in ("M0b", "M2-O"):                      # a unit with one run is a unit like the others
        x = whole[(method, "state 1")]
        assert x["status"] == "decided" and x["decision"] in (0, 1) and 0 < x["p_value"] <= 1
    split = [x for x in rows if x["method"] == D.RUN_SPLIT]
    assert [x["unit"] for x in split] == [f"donor {u.donor} state {u.state + 1}" for u in ds.units]
    assert [(x["n_run0"], x["n_run1"]) for x in split] == list(zip((n - second).tolist(), second.tolist()))
    low, share = S.DETECTION["min_nonzero"], S.DETECTION["min_fraction"]
    for u, x in zip(ds.units, split):                   # the rule of the placebo, on the cells of each run
        tested = True
        for run in (0, 1):
            y = u.block.counts[:, u.run == run]
            nonzero = (y > 0).sum(axis=1)
            tested &= y.shape[1] >= 50 and bool(np.all((nonzero >= low) & (nonzero >= share * y.shape[1])))
        assert x["status"] == ("decided" if tested else "untestable"), x["unit"]
        assert ("decision" in x and 0 <= x["p_value"] <= 1) if tested else "decision" not in x
    assert 0 < sum(x["status"] == "decided" for x in split) <= sum(second >= 50) < len(split)
    assert G.run_split(0.998, 250) == 250 and G.run_split(0.998, 251) == 250 and G.run_split(0.99, 50) == 50


def test_misspecification_arms(cal):
    cell = D.cell("misspec", "arm=zip,J=8,rho0=0.3")
    p = C.params(cell, cal)
    zip_, plain = G.draw(cell, 0, p), G.draw(cell, 0, replace(p, zero_p=0.0))
    assert zip_.info["redraws"] == plain.info["redraws"] == 0           # the counts before the zeros are the same
    y0, y1 = (np.concatenate([u.block.counts for u in ds.units], axis=1) for ds in (plain, zip_))
    assert np.all((y1 == y0) | (y1 == 0))
    zeroed = (y1[y0 > 0] == 0).mean()
    assert abs(zeroed - 0.2) < 4 * math.sqrt(0.16 / (y0 > 0).sum()) and (y1 > 0).mean() < (y0 > 0).mean()
    # the gamma factor: the Gamma quantile of Phi(eps), with mean 1 and the lognormal factor's squared CV
    eps = np.linspace(-6, 6, 241)
    for sigma in (0.5, 0.8, 1.6):
        k = 1 / math.expm1(sigma ** 2)
        want = stats.gamma.ppf(stats.norm.cdf(eps), k, scale=1 / k)
        assert np.allclose(G.gamma_factor(eps, sigma), want, rtol=1e-8, atol=1e-300)
        moment = lambda q: integrate.quad(lambda z: stats.norm.pdf(z) * G.gamma_factor(z, sigma) ** q, -9, 9,
                                          limit=200)[0]
        assert moment(1) == pytest.approx(1.0, abs=1e-6) and moment(2) - 1 == pytest.approx(math.expm1(sigma ** 2),
                                                                                           rel=1e-4)
    assert np.allclose(G.latent_rate(np.log(2.0), 0.8, eps, gamma=True), 2.0 * G.gamma_factor(eps, 0.8))
    assert np.allclose(G.latent_rate(np.log(2.0), 0.8, eps), 2.0 * np.exp(0.8 * eps))
    gcell = D.cell("misspec", "arm=gamma,J=16,rho0=0")
    units = G.draw(gcell, 0, C.params(gcell, cal)).units
    det = (np.concatenate([u.block.counts for u in units], axis=1) > 0).mean(axis=1)
    assert np.all(np.abs(det - VALUES.d) < 0.08)                        # m solved for the detection under the arm


def test_s6_has_200_genes_with_markers(cal):
    cell = D.cell("s6", "Delta_ab=1.0,arm=with,rho0=0")
    ds = G.draw(cell, 0, C.params(cell, cal))
    markers = ds.info["markers"]
    assert len(ds.units) == 64 and ds.info["pool"] == 23 and markers.shape == (200,)
    assert all(u.block.counts.shape[0] == 200 and np.all(u.true_state == u.state) for u in ds.units)
    assert all(np.all(u.block.lib >= u.block.counts.sum(axis=0)) for u in ds.units)     # the 200 genes and Z
    mean = np.array([pooled(ds, k).mean(axis=1) for k in range(4)])     # (state, gene)
    for k in range(4):
        up = mean[k, markers == k].mean() / np.delete(mean, k, axis=0)[:, markers == k].mean()
        assert 2.0 < up < 3.7                                           # log-mean +1.0 in their state
    assert abs(mean[0, markers == -1][2:].mean() / mean[1:, markers == -1][:, 2:].mean() - 1) < 0.15   # background
    assert np.all(mean[0, :2] > 1.8 * mean[1:, :2].mean(axis=0))        # Delta_ab = 1.0 on a and b in state 1


def test_compositional_arm_dominant_share(cal):
    cell = D.cell("comp", "rho0=0.3")
    ds = G.draw(cell, 0, C.params(cell, cal))
    f = [1 - pooled(ds, k, lambda u: u.block.lib) / pooled(ds, k, lambda u: u.lib_all) for k in range(4)]
    assert all(np.all((x > 0) & (x < 1)) for x in f)
    assert abs(f[0].mean() - 3.0 / 5.5) < 0.02 and all(abs(x.mean() - 17.0 / 46.0) < 0.01 for x in f[1:])
    assert stats.kstest(f[1], stats.beta(17.0, 29.0).cdf).pvalue > 1e-3


def test_dvar_one_block_without_donor_effects(cal):
    cell = D.cell("dvar", "n=100,pair=0.5_0.5,rho=0.6")
    p = C.params(cell, cal)
    sets = [G.draw(cell, r, p) for r in range(40)]
    assert all(len(ds.units) == 1 and ds.K == 1 and ds.info["pool"] == 1 for ds in sets)
    assert all(ds.units[0].block.n_cells == 100 and ds.info["rho"].tolist() == [0.6] for ds in sets)
    det = np.mean([(ds.units[0].block.counts > 0).mean(axis=1) for ds in sets], axis=0)
    assert np.all(np.abs(det - 0.5) < 0.04)                             # the block itself has the stated detection


def test_large_units_follow_the_law_of_the_replicate_units(cal):
    # 60 blocks of D-var (no donor effects) pooled, against one large unit of the same law on its own stream
    cell = D.cell("dvar", "n=500,pair=0.5_0.5,rho=0.6")
    p = C.params(cell, cal)
    blocks = [G.draw(cell, r, p).units[0].block for r in range(60)]
    y, lib = np.concatenate([b.counts for b in blocks], axis=1), np.concatenate([b.lib for b in blocks])
    rng = common.rng("test.sim_cond_generator.law")
    ya, yb, big = G.crn_counts(p.law(0), G.crn_donor(rng), G.crn_cells(rng, 30_000))
    assert np.all(np.abs((y > 0).mean(axis=1) - [(ya > 0).mean(), (yb > 0).mean()]) < 0.015)
    assert np.all(np.abs(y.mean(axis=1) / [ya.mean(), yb.mean()] - 1) < 0.1)
    assert abs(np.median(lib) / np.median(big) - 1) < 0.02 and abs(np.log(lib).std() / np.log(big).std() - 1) < 0.03
    z = np.mean([G.unit_z(b.counts[0], b.counts[1], b.lib)[0] for b in blocks])
    assert abs(z - G.unit_z(ya, yb, big)[0]) < 0.03 and z > 0.1         # the latent correlation 0.6 on scale O


# ----------------------------------------------------------------------------- redraw rule
def test_units_that_fail_the_detection_rule_are_redrawn(cal, monkeypatch):
    cell = D.cell("s0", "J=4,nbar=50,tau=0,rho0=0,pair=low")
    p = C.params(cell, cal)
    low = replace(p, m=p.m - 1.3)                       # detection near 0.08: 5 non-zero cells of 50 often fail
    ds = G.draw(cell, 0, low)
    assert ds.info["redraws"] > 5 and ds.info["absent"] == 0 and len(ds.units) == 16
    assert all(S.detected(u.block).all() for u in ds.units)
    monkeypatch.setattr(G, "MAX_REDRAWS", 0)            # no redraw: the units that passed are the same units
    once = G.draw(cell, 0, low)
    assert once.info["redraws"] == 0 and 0 < once.info["absent"] == 16 - len(once.units)
    assert len(once.info["absent_units"]) == once.info["absent"]
    kept = {(u.donor, u.state): u for u in ds.units}
    assert all(np.array_equal(u.block.counts, kept[(u.donor, u.state)].block.counts) for u in once.units)
    assert all(kept[pair].block.n_cells == n for pair, n in
               zip([(u.donor, u.state) for u in ds.units], [u.block.n_cells for u in ds.units]))
    monkeypatch.setattr(G, "MAX_REDRAWS", 3)            # a donor-state that never passes is absent and counted
    never = G.draw(cell, 0, replace(p, m=p.m - 30.0))
    assert never.units == [] and never.info["absent"] == 16 and never.info["redraws"] == 3 * 16
    assert len(never.info["rho"]) == 0 and never.info["absent_units"] == tuple(sorted(never.info["absent_units"]))


# ----------------------------------------------------------------------------- large units
def test_inverse_cdf_poisson_draw_against_scipy():
    rng = common.rng("test.sim_cond_generator.ppf")
    for scale in (0.02, 0.7, 12.0, 60.0, 4000.0):       # both routes: the sum from 0 and the search
        mean, u = scale * np.exp(rng.standard_normal(5000)), rng.random(5000)
        assert np.array_equal(G.poisson_ppf(u, mean), stats.poisson.ppf(u, mean))
    u = rng.random(2000)
    k = np.array([G.poisson_ppf(u, np.full(2000, x)) for x in (0.0, 0.5, 5.0, 29.9, 30.1, 300.0)])
    assert np.all(np.diff(k, axis=0) >= 0) and not k[0].any()           # a count never falls when its mean rises
    assert G.poisson_ppf(np.array([0.0, 0.999999]), np.array([3.0, 3.0])).tolist() == [0.0, 14.0]


def test_large_units_are_a_deterministic_function_of_their_parameters(cal):
    law = C.pair_law(cal, "median", 0.3, 0.4)
    rng = common.rng("test.sim_cond_generator.crn")
    donor, cells = G.crn_donor(rng), G.crn_cells(rng, 4000)
    ya, yb, lib = G.crn_counts(law, donor, cells)
    again = G.crn_counts(law, donor, cells, scratch={})
    assert all(np.array_equal(x, y) for x, y in zip((ya, yb, lib), again))
    up = G.crn_counts(replace(law, m=(law.m[0] + 0.5, law.m[1])), donor, cells)
    assert np.all(up[0] >= ya) and (up[0] > ya).mean() > 0.1 and np.array_equal(up[1], yb)
    assert np.array_equal(up[2] - up[0], lib - ya)                      # the rest of the library is unchanged
    shifted = G.crn_counts(law, donor, cells, shift=(0.5, 0.0))
    assert np.array_equal(shifted[0], up[0])
    rho = G.crn_counts(replace(law, rho=0.9), donor, cells)
    assert np.array_equal(rho[0], ya) and not np.array_equal(rho[1], yb)
    t = math.atanh(0.9) + law.tau_lat * (donor[0][3] + donor[0][4]) / math.sqrt(2)
    assert np.array_equal(G.crn_counts(law, donor, cells, t=t)[1], rho[1])
    # arms: structural zeros, a dominant share, two sub-states, two runs
    zeros = G.crn_counts(replace(law, zero_p=0.2), donor, cells)
    assert np.all((zeros[0] == ya) | (zeros[0] == 0)) and abs((zeros[0][ya > 0] == 0).mean() - 0.2) < 0.04
    share = G.crn_counts(replace(law, beta=(3.0, 2.5)), donor, cells)[2]
    assert np.all(share > lib) and abs((1 - lib / share).mean() - 3.0 / 5.5) < 0.02
    mixed = G.crn_counts(replace(law, s_pi=1.0, delta_sub=1.0), donor, cells)
    assert np.all(mixed[0] >= ya) and 0.02 < (mixed[0] > ya).mean() < 0.6
    runs = G.crn_counts(replace(law, run=(0.5, 0.1, (0.75,))), donor, cells)
    assert not np.array_equal(runs[1][:3000], yb[:3000]) and not np.array_equal(runs[1][3000:], yb[3000:])
    # the other genes of the S6 library: the rest is a Poisson count of a larger mean
    assert G.crn_donor(rng, 5)[2].shape == (5,) and G.crn_cells(rng, 10, 5)[2].shape == (5, 10)
    donor6, cells6 = donor[:2] + (rng.standard_normal(5),), cells[:2] + (rng.standard_normal((5, 4000)),)
    others = replace(law, others=((math.log(0.05),) * 5, (0.8,) * 5))
    with_others = G.crn_counts(others, donor6, cells6)
    assert np.array_equal(with_others[0], ya) and np.all(with_others[2] >= lib)
    assert (with_others[2] / lib).mean() == pytest.approx(1 + 5 * 0.05 * math.exp(0.32 + 0.045), rel=0.25)
    # the z of a unit: the compiled route against the numpy reference, every scale
    z = G.unit_z(ya, yb, lib, ("O", "D", "L"))
    block = S.Block(counts=np.array([ya, yb]), lib=lib)
    want = [S.fisher_z(S.block_r(block, (0, 1), s)[0][0], s) for s in ("O", "D", "L")]
    assert np.allclose(z, want, atol=1e-10) and G.unit_z(ya, yb, lib)[0] == pytest.approx(want[0], abs=1e-10)
    assert G.unit_z(rho[0], rho[1], rho[2])[0] > z[0] + 0.05            # a larger latent correlation shows on O
