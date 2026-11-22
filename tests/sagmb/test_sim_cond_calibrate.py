"""Tests of the calibration of the C1 simulator (``sagmb.sim.cond.calibrate``), on a small hand-made set of
design values (no data file):

* the gene calibration: both targets by an independent quadrature (tight) and by an independent simulation written
  from the key text (loose); a detection that is solved again keeps sigma; the bounds of sigma;
* the tau calibration: the bisection rule on a known function; tau_lat = 0 for tau = 0; a solved tau_lat gives the
  target on a fresh stream within Monte Carlo error; the shared part tau_b; the run arm;
* the reachability rule on stated ceilings, and the tau_lat at which each ceiling and each maximum is computed;
* the laws that are not tau targets: which they are, their realised tau against a loop written from the key text,
  what ``params`` reports for a cell, and the step that adds them to a table that holds the rest of step 0;
* the table round trip; the parameters of every cell-level design cell.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_cond_calibrate.py``
"""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import integrate, stats

from sagmb import common
from sagmb.sim import labels
from sagmb.sim.cond import calibrate as C
from sagmb.sim.cond import design as D
from sagmb.sim.cond import generator as G

VALUES = C.Values(S=3000.0, sd_lib=0.4, sd_eta=0.25, d=(0.5, 0.45), R=(0.45, 0.4),
                  pairs={"median": (0.5, 0.45), "low": (0.25, 0.2), "high": (0.7, 0.65)}, depth=(9000.0, 2000.0),
                  sd_lib_range=(0.8, 0.3), beta=((3.0, 2.5), (17.0, 29.0)), run_shares=(0.52, 0.6, 0.75, 0.9))
TINY = C.Sizes(tau_donors=10, tau_cells=300, run_cells=150, truth_donors=6, truth_donors_max=6, truth_cells=300)
SD_REST = math.sqrt(0.4 ** 2 + 0.25 ** 2 + 0.3 ** 2)


HIGH = tuple(C.tau_id(tau, 0.3, "high") for tau in (0.05, 0.10))        # the laws of the S3 cells at the high pair


def table(values: C.Values = VALUES, tau_lat: float = 0.3) -> C.Calibration:
    """The gene calibration of ``values`` with stated (not solved) tau rows for every target, and stated realised
    values for every law that is not a target (the nominal tau, as for the targets)."""
    rows = []
    for tau, rho0, pair in C.TAU_TARGETS + C.TAU_ZERO:
        key = f"taucal.{C.tau_id(tau, rho0, pair)}"
        lat = tau_lat if tau else 0.0
        rows += [C.row(f"{key}.{name}", v, "stated") for name, v in
                 (("tau_lat", lat), ("tau", float(tau)), ("tau_b", 0.7 * tau), ("tau_u", 0.7 * tau))]
    for tau_run in (0,) + C.TAU_RUN_TARGETS:
        key = f"taucal.{C.tau_run_id(tau_run)}"
        rows += [C.row(f"{key}.tau_run_lat", 4.0 * tau_run, "stated"), C.row(f"{key}.tau_run", tau_run, "stated")]
    cal = C.Calibration(values.rows() + C.gene_rows(values)).add(rows)
    rows = []
    for law_id in tuple(C.laws(cal)) + HIGH:            # without reachability rows no S3 cell is at the high pair
        tau = float(labels.parse_cell_id(law_id)[0][1])
        rows += [C.row(f"taucal.{law_id}.{name}", v, "stated") for name, v in
                 (("tau", tau), ("tau_b", 0.7 * tau), ("tau_u", 0.7 * tau), ("at_tau_lat", tau_lat))]
    return cal.add(rows)


def numbered(cal: C.Calibration) -> tuple[C.Calibration, dict]:
    """``cal`` with a different stated realised tau for every law id that it holds, and these values by id."""
    ids = sorted({q[len("taucal."):-len(".tau")] for q in cal.rows["quantity"]
                  if q.startswith("taucal.tau=") and q.endswith(".tau")})
    stated = {i: 0.01 + 0.001 * n for n, i in enumerate(ids)}
    rows = [C.row(f"taucal.{i}.{name}", f * v, "stated") for i, v in stated.items()
            for name, f in (("tau", 1.0), ("tau_b", 0.5), ("tau_u", 0.25))]
    return cal.add(rows), stated


def reach(ids, high=()) -> list[dict]:
    """Stated reachability rows of S3 cells: at the high pair for the ids of ``high``, never unreachable."""
    return [C.row(f"reach.{i}.{name}", float(name == "high" and i in high), "stated")
            for i in ids for name in ("high", "unreachable")]


@pytest.fixture(scope="module")
def cal() -> C.Calibration:
    return table()


def exact_detection(m, sigma, S, sd_rest, gamma=False):
    """P(Y > 0) by adaptive quadrature over the normal part (and the exact gamma transform)."""
    if gamma:
        k = 1.0 / math.expm1(sigma ** 2)
        zero = lambda z: (1.0 + math.exp(math.log(S) + m + sd_rest * z) / k) ** -k
    else:
        w = math.hypot(sigma, sd_rest)
        zero = lambda z: math.exp(-math.exp(math.log(S) + m + w * z))
    return 1.0 - integrate.quad(lambda z: stats.norm.pdf(z) * zero(z), -12, 12, epsabs=1e-13, epsrel=1e-13,
                                limit=400)[0]


# ----------------------------------------------------------------------------- gene calibration
def test_gene_calibration_meets_both_targets_by_independent_quadrature(cal):
    for i, g in enumerate(C.GENES):
        sigma, m = cal[f"sigma.{g}"], cal[f"m.median.{g}"]
        assert 0.1 < sigma < 3.0 and cal[f"sigma.{g}.bound"] == 0
        assert exact_detection(m, sigma, VALUES.S, SD_REST) == pytest.approx(VALUES.d[i], abs=1e-7)
        # reliability from the lognormal moments, each integrated numerically over eps, alpha, eta and the library
        mean = lambda sd, power: integrate.quad(lambda z: stats.norm.pdf(z) * math.exp(power * sd * z), -15, 15)[0]
        var_lam = math.exp(2 * m) * mean(0.3, 2) * (mean(sigma, 2) - mean(sigma, 1) ** 2)
        noise = math.exp(m) * mean(sigma, 1) * mean(0.3, 1) * mean(0.4, -1) * mean(0.25, -1) / VALUES.S
        assert var_lam / (var_lam + noise) == pytest.approx(VALUES.R[i], abs=1e-7)
        assert cal[f"R.median.{g}"] == pytest.approx(VALUES.R[i], abs=1e-9)
    # the one rule over the sum of the four normals against the tensor rule with 40 nodes in each of them
    x, w = C.GH_X, C.GH_W
    sigma, m = cal["sigma.TF"], cal["m.median.TF"]
    lib_eta = (0.4 * x[:, None] + 0.25 * x[None, :]).ravel()
    w_lib_eta = (w[:, None] * w[None, :]).ravel()
    inner = np.array([w_lib_eta @ np.exp(-np.exp(math.log(3000.0) + m + c + lib_eta))
                      for c in (sigma * x[:, None] + 0.3 * x[None, :]).ravel()])
    assert 1.0 - (w[:, None] * w[None, :]).ravel() @ inner == pytest.approx(0.5, abs=1e-6)


def test_gene_calibration_by_an_independent_simulation(cal):
    rng = common.rng("test.sim_cond_calibrate.genes")
    n_donors, n_cells = 400, 2500
    for i, g in enumerate(C.GENES):
        sigma, m = cal[f"sigma.{g}"], cal[f"m.median.{g}"]
        alpha, eta = 0.3 * rng.standard_normal((n_donors, 1)), 0.25 * rng.standard_normal((n_donors, 1))
        s = np.exp(math.log(3000.0) + eta + 0.4 * rng.standard_normal((n_donors, n_cells)))
        lam = np.exp(m + alpha + sigma * rng.standard_normal((n_donors, n_cells)))
        y = rng.poisson(s * lam)
        assert (y > 0).mean() == pytest.approx(VALUES.d[i], abs=0.015)
        ratio = lam.var(axis=1, ddof=1).mean() / (y / s).var(axis=1, ddof=1).mean()
        assert ratio == pytest.approx(VALUES.R[i], abs=0.03)


def test_a_detection_that_is_solved_again_keeps_sigma(cal):
    sig = {g: cal[f"sigma.{g}"] for g in C.GENES}
    assert sum(q.startswith("sigma.") and not q.endswith(".bound") for q in cal.rows["quantity"]) == 2
    solved = [("low", 0.25, 0.2, {}), ("high", 0.7, 0.65, {}), ("s6", 0.3, 0.3, {}), ("zip", 0.5, 0.45, {"zip": 1}),
              ("gamma", 0.5, 0.45, {"gamma": True})]
    for name, d_tf, d_target, arm in solved:
        for g, d in zip(C.GENES, (d_tf, d_target)):
            share = 0.8 if "zip" in arm else 1.0                        # zeros included: 0.8 P(Y > 0) = d
            got = share * exact_detection(cal[f"m.{name}.{g}"], sig[g], 3000.0, SD_REST, gamma="gamma" in arm)
            assert got == pytest.approx(d, abs=1e-6)
            assert cal[f"det.{name}.{g}"] == pytest.approx(d, abs=1e-9)
    assert exact_detection(cal["m.s1_i.state1.TF"], sig["TF"], 3000.0, SD_REST) == pytest.approx(0.5, abs=1e-6)
    assert exact_detection(cal["m.s1_i.other.TF"], sig["TF"], 3000.0, SD_REST) == pytest.approx(0.1, abs=1e-6)
    for g, d in zip(C.GENES, VALUES.d):                                 # (iv): twice the sigma, the same detection
        assert exact_detection(cal[f"m.s1_iv.state1.{g}"], 2 * sig[g], 3000.0, SD_REST) == pytest.approx(d, abs=1e-4)
        assert cal[f"R.s1_iv.state1.{g}"] > cal[f"R.median.{g}"]
        # (ii), (iii) and S2 keep m and sigma: the detection follows the depth, the spread and the shift
        assert cal[f"det.s1_ii.state1.{g}"] > d > cal[f"det.s1_ii.other.{g}"]
        assert cal[f"det.s2.Delta_mix=1.0.{g}"] == pytest.approx(
            exact_detection(cal[f"m.median.{g}"] + 1.0, sig[g], 3000.0, SD_REST), abs=1e-6)
    # D-var: a block without donor effects has the stated detection (within-unit spread of the library only)
    for g, d in (("TF", 0.05), ("TF", 0.25), ("target", 0.9), ("target", 0.45)):
        assert exact_detection(cal[C.dvar_key(g, d)], sig[g], 3000.0, 0.4) == pytest.approx(d, abs=1e-7)
    assert C.dvar_key("TF", 0.05) == "m.dvar.0.05.TF"


def test_reliability_target_outside_the_reachable_range_takes_the_bound():
    assert C.solve_gene(0.5, 1e-6, 3000.0, 0.4, 0.25)[::2] == (0.1, -1)
    assert C.solve_gene(0.5, 1.0 - 1e-12, 3000.0, 0.4, 0.25)[::2] == (3.0, 1)
    r = [C.reliability(C.solve_m(0.5, s, 3000.0, SD_REST), s, 3000.0, 0.4, 0.25) for s in (0.1, 0.5, 1.0, 2.0, 3.0)]
    assert np.all(np.diff(r) > 0)                                       # what the bisection on sigma relies on
    with pytest.raises(ValueError):
        C.solve_m(0.85, 1.0, 3000.0, SD_REST, zero_p=0.2)               # above 1 - 0.2: no such detection


# ----------------------------------------------------------------------------- tau calibration
def test_bisection_rule_on_a_known_function():
    calls = []

    def f(x):
        calls.append(x)
        return 0.02 + 0.2 * x

    sol = C.bisect_tau(f, 0.1)
    assert calls[:3] == [0.0, 1.5, 0.75] and sol["trials"] == len(calls)
    assert abs(sol["value"] - 0.1) <= C.TAU_TOL and sol["value"] == f(sol["x"]) and sol["bound"] == 0
    assert (sol["floor"], sol["ceiling"]) == (0.02, pytest.approx(0.32))
    # the first trial within the tolerance is taken: 0.75 -> 0.17, 0.375 -> 0.095
    assert sol["x"] == 0.375
    low, high = C.bisect_tau(f, 0.01), C.bisect_tau(f, 0.5)
    assert (low["x"], low["value"], low["bound"]) == (0.0, 0.02, -1)
    assert (high["x"], high["bound"]) == (1.5, 1) and high["value"] == pytest.approx(0.32)


def test_tau_calibration_gives_the_target_on_a_fresh_stream(cal):
    sizes = C.Sizes(tau_donors=150, tau_cells=2500)
    rows = {x["quantity"]: x["value"] for x in
            C.tau_rows(cal, sizes, targets=((0.20, 0.3, "high"),), zero=((0, 0.3, "high"),), run_targets=())}
    key = f"taucal.{C.tau_id(0.20, 0.3, 'high')}"
    tau_lat, tau = rows[f"{key}.tau_lat"], rows[f"{key}.tau"]
    assert 0.0 < tau_lat < 1.5 and rows[f"{key}.bound"] == 0 and abs(tau - 0.2) <= C.TAU_TOL
    assert rows[f"{key}.floor"] < 0.2 < rows[f"{key}.ceiling"]
    assert 0.0 <= rows[f"{key}.tau_b"] <= tau and rows[f"{key}.tau_u"] == pytest.approx(
        math.sqrt(tau ** 2 - rows[f"{key}.tau_b"] ** 2))
    # a fresh stream: the covariance of the two units' z at the solved tau_lat, within Monte Carlo error
    z = C.donor_units("test.sim_cond_calibrate.fresh", C.pair_law(cal, "high", 0.3, tau_lat), 150, 2500)
    fresh = math.sqrt(np.cov(z[:, 0], z[:, 1])[0, 1])
    se = math.sqrt(2.0 / 150) * z.var(ddof=1) / (2 * 0.2)               # delta method on sqrt(cov)
    assert abs(fresh - 0.2) < 4 * math.sqrt(2) * se
    # tau = 0: tau_lat = 0, and the realised tau (donor effects alpha and eta alone) is reported
    zero = f"taucal.{C.tau_id(0, 0.3, 'high')}"
    assert rows[f"{zero}.tau_lat"] == 0.0 and rows[f"{zero}.trials"] == 1 and 0.0 <= rows[f"{zero}.tau"] < 0.06
    assert f"{zero}.floor" not in rows


def test_calibration_units_share_what_the_key_says():
    law = G.Law(m=(-7.5, -7.6), sigma=(0.9, 0.9), rho=0.3, S=3000.0, sd_lib=0.4, sd_eta=0.0, tau_lat=0.8,
                sd_alpha=0.0)
    label = "test.sim_cond_calibrate.units"
    z = C.donor_units(label, law, 120, 3000)
    third = C.donor_units(label, law, 120, 3000, third=True)
    assert np.array_equal(z, C.donor_units(label, law, 120, 3000))      # the same draws at every call
    cache = {}
    assert np.array_equal(z, C.donor_units(label, law, 120, 3000, cache=cache))
    assert np.array_equal(z, C.donor_units(label, law, 120, 3000, cache=cache)) and len(cache) == 240
    tau2, tau_b2 = np.cov(z[:, 0], z[:, 1])[0, 1], np.cov(z[:, 0], third)[0, 1]
    assert tau2 > 0.01 and 0.25 < tau_b2 / tau2 < 0.8                   # b is half of the variance of b + u
    # without latent heterogeneity and donor effects the two units of a donor are independent
    flat = C.donor_units(label, G.Law(**{**law.__dict__, "tau_lat": 0.0}), 120, 3000)
    assert abs(np.corrcoef(flat.T)[0, 1]) < 0.3 and flat.std() < 0.05
    # run arm: the difference between the runs grows with the latent run effect; without it and without mean
    # shifts the two cell sets of a unit give independent differences
    none = C.run_units(label, law, 0.0, 100, 1500, sd_shift=0.0)
    some = C.run_units(label, law, 0.6, 100, 1500, sd_shift=0.0)
    assert none.shape == (100, 2) and abs(np.corrcoef(none.T)[0, 1]) < 0.3
    assert np.cov(some.T)[0, 1] / 2 > 0.01 > abs(np.cov(none.T)[0, 1] / 2)


def test_tau_run_rows_and_target_lookup(cal):
    sizes = C.Sizes(tau_donors=40, run_cells=800)
    rows = {x["quantity"]: x["value"] for x in C.tau_rows(cal, sizes, targets=(), zero=(), run_targets=(0.05,))}
    key = f"taucal.{C.tau_run_id(0.05)}"
    assert key == "taucal.tau_run=0.05,rho0=0.3,pair=median" and C.tau_label(C.tau_run_id(0.05)).startswith(
        "sim.cond.taucal.tau_run=0.05")
    assert rows[f"{key}.bound"] in (-1, 0, 1) and 0.0 <= rows[f"{key}.tau_run_lat"] <= 1.5
    assert rows["taucal.tau_run=0,rho0=0.3,pair=median.tau_run_lat"] == 0.0
    # a (tau, rho0, pair) that is not a target uses the target with the same tau and rho0 at the median pair
    assert cal.tau(0.05, 0.6, "low")["target"] == "median" and cal.tau(0.1, 0, "low")["target"] == "low"
    assert C.tau_id(0.10, 0, "median") == "tau=0.1,rho0=0,pair=median" and len(C.TAU_TARGETS) == 15
    with pytest.raises(KeyError):
        cal.tau(0.3, 0, "median")


# ----------------------------------------------------------------------------- reachability
def test_reachability_rule_on_stated_ceilings(cal, monkeypatch):
    from sagmb.sim.cond import truth as T
    # the targets of rho0 = 0.3, each with its own stated tau_lat (the low pair has targets, the high pair none)
    lat = {(0.05, "median"): 0.23, (0.05, "low"): 0.47, (0.1, "median"): 0.56, (0.1, "low"): 1.5}
    cal = cal.add([C.row(f"taucal.{C.tau_id(tau, 0.3, pair)}.tau_lat", v, "stated") for (tau, pair), v in lat.items()])
    pair_of = {cal[f"m.{pair}.TF"]: pair for pair in ("low", "median", "high")}
    ceiling = {"median": 0.17, "high": 0.29, "low": 0.10}
    seen = []

    def fake(crn, mix, sizes, n=None, mu_scales=()):
        law = mix[0][0][0]
        assert {state[0][0].tau_lat for state in mix} == {law.tau_lat} and len(mix) == 4
        seen.append((crn.label, law.rho, pair_of[law.m[0]], law.tau_lat))
        return SimpleNamespace(delta=np.array([[ceiling[pair_of[law.m[0]]], 0, 0, 0]]), se=np.full((1, 4), 0.001))

    monkeypatch.setattr(T, "monte_carlo", fake)
    ids = ["arm=full,delta_1=0.15,J=8,nbar=200,tau=0.05", "arm=full,delta_1=0.2,J=8,nbar=200,tau=0.05",
           "arm=full,delta_1=0.3,J=8,nbar=200,tau=0.05", "arm=half,delta_1=0.3,J=8,nbar=200,tau=0.05",
           "arm=boundary,delta_1=0.1,J=5,nbar=200,tau=0.05", "arm=full,delta_1=0.2,J=4,nbar=50,tau=0.1"]
    rows = {x["quantity"]: x["value"] for x in C.reach_rows(cal, TINY, cells=[D.cell("s3", i) for i in ids])}
    got = [(rows[f"reach.{i}.high"], rows[f"reach.{i}.unreachable"]) for i in ids]
    # median; high; unreachable; as its full-donor cell; median; high
    assert got == [(0, 0), (1, 0), (1, 1), (1, 1), (0, 0), (1, 0)]
    assert rows["reach.arm=full,J=8,nbar=200,tau=0.05.max.median"] == 0.17
    assert rows["reach.arm=full,J=8,nbar=200,tau=0.05.max.high"] == 0.29
    assert "reach.arm=boundary,J=5,nbar=200,tau=0.05.max.high" not in rows          # not needed: not computed
    assert [rows[f"reach.ceiling.tau=0.05.{p}"] for p in ("low", "median", "high")] == [0.10, 0.17, 0.29]
    assert rows["reach.s4a.B.delta_1=0.15.high"] == 0 and rows["reach.s4a.B.high"] == 0
    # sim.cond_taucal: a (tau, rho0, detection) that is a target runs at its own tau_lat, any other at that of the
    # median pair.  The ceiling 'at the low, median and high pairs' (sim.cond_truth) is therefore computed at the
    # tau_lat of the low-pair target at the low pair, and of the median-pair target at the two other pairs
    want = {(tau, pair): lat[(tau, pair if (tau, pair) in lat else "median")]
            for tau in (0.05, 0.1) for pair in ("low", "median", "high")}
    at_ceiling = [x[1:] for x in seen if x[0] == "sim.cond.truth.s3.ceiling"]
    assert at_ceiling == [(0.95, pair, want[(tau, pair)]) for tau in (0.05, 0.1) for pair in ("low", "median", "high")]
    assert want[(0.1, "low")] == 1.5 != want[(0.1, "median")] and want[(0.05, "high")] == 0.23
    for (tau, pair), tau_lat in want.items():
        assert rows[f"reach.ceiling.tau={tau}.{pair}.tau_lat"] == tau_lat
        assert rows[f"reach.ceiling.tau={tau}.{pair}.se"] == 0.001
    # a cell runs at the median or at the high pair, at the tau_lat of the median-pair target: so do its maxima
    assert [x[1:] for x in seen if x[0] == "sim.cond.truth.arm=full,J=8,nbar=200,tau=0.05"] == \
        [(0.95, "median", 0.23), (0.95, "high", 0.23)]
    assert [x[1:] for x in seen if x[0] == "sim.cond.truth.arm=full,J=4,nbar=50,tau=0.1"] == \
        [(0.95, "median", 0.56), (0.95, "high", 0.56)]
    assert [x[1:] for x in seen if x[0] == "sim.cond.truth.s4a.B"] == \
        [(pytest.approx(math.sqrt(0.95 - 0.09)), "median", 0.23)]
    table_ = cal.add([C.row(k, v, "stated") for k, v in rows.items()])
    with pytest.raises(ValueError, match="unreachable"):
        C.params(D.cell("s3", ids[2]), table_, effect=1.0)
    high = C.params(D.cell("s3", ids[1]), table_, effect=1.0)
    assert high.report["pair"] == "high" and high.tau_lat == 0.23
    # a table whose ceilings were computed at another tau_lat, or without a record of it: only those are computed
    assert C.missing(table_, cells=())[0] == []
    old = table_.add([C.row("reach.ceiling.tau=0.1.low.tau_lat", 0.56, "the tau_lat of the median pair")])
    old = C.Calibration(old.rows[old.rows["quantity"] != "reach.ceiling.tau=0.05.high.tau_lat"])
    assert C.missing(old, cells=())[0] == [(0.05, "high"), (0.1, "low")]
    seen.clear()
    again = C.complete(old, TINY, cells=())
    assert [x[1:] for x in seen] == [(0.95, "high", 0.23), (0.95, "low", 1.5)]
    assert again["reach.ceiling.tau=0.1.low.tau_lat"] == 1.5 and C.missing(again, cells=())[0] == []


# ----------------------------------------------------------------------------- laws that are not tau targets
S3_IDS = ("arm=full,delta_1=0.15,J=8,nbar=200,tau=0.05", "arm=full,delta_1=0.2,J=8,nbar=200,tau=0.05",
          "arm=half,delta_1=0.2,J=8,nbar=200,tau=0.05", "arm=full,delta_1=0.2,J=4,nbar=50,tau=0.1")


def designed_laws() -> set:
    """The ids of the laws that are not tau targets, written from the design keys: under sim.cond_s1 state 1 and
    states 2-4 differ from the median pair under (i), (ii) and (iii), and state 1 alone under (iv); sim.cond_s2
    raises both log-means in state 1; sim.cond_s2b makes state 1 a mixture; sim.cond_s6 shifts a and b in true
    state 1 by Delta_ab; the lib_all analysis of sim.cond_compositional reads the units with the dominant share of
    their state; sim.cond_misspec changes the law of the counts in every state."""
    out = set()
    for rho0 in ("0", "0.3", "0.6"):
        base = f"tau=0.05,rho0={rho0},pair=median"
        out |= {f"{base},factor={f},state={s}" for f in ("i", "ii", "iii") for s in ("state1", "other")}
        out.add(f"{base},factor=iv,state=state1")
    out |= {f"tau=0.05,rho0=0,pair=median,Delta_mix={d},state=state1" for d in ("0.5", "1.0", "2.0")}
    for rho0 in ("0", "0.3"):
        base = f"tau=0.05,rho0={rho0},pair=median"
        out |= {f"{base},Delta_sub={d},s_pi={s},state=state1" for d in ("0.5", "1.0") for s in ("0", "0.5", "1.0")}
        out |= {f"{base},lib=lib_all,state={s}" for s in ("state1", "other")}
        out |= {f"{base},arm={arm}" for arm in ("zip", "gamma")}
        out.add(f"tau=0.05,rho0={rho0},pair=s6,Delta_ab=1.0,state=state1")
    return out


def test_laws_that_are_not_tau_targets(cal):
    assert len(C.TARGET_IDS) == 19 and "tau=0,rho0=0.3,pair=low" in C.TARGET_IDS and HIGH[0] not in C.TARGET_IDS
    found = C.laws(cal)                                 # without reachability rows: no S3 cell
    assert set(found) == designed_laws() and len(found) == 46
    with_s3 = cal.add(reach(S3_IDS, high=S3_IDS[1:]))
    found = C.laws(with_s3)
    assert set(found) == designed_laws() | set(HIGH)
    assert set(found[HIGH[0]].cells) == set(S3_IDS[1:3]) and found[HIGH[1]].cells == (S3_IDS[3],)
    assert found[HIGH[1]].target == "tau=0.1,rho0=0.3,pair=median"
    assert set(found["tau=0.05,rho0=0,pair=median,arm=zip"].cells) == {"arm=zip,J=8,rho0=0", "arm=zip,J=16,rho0=0"}
    # S4a builds its own units: were its cells moved to the high pair, they would be at the high-pair law
    assert HIGH[0] in C.laws(cal.add([C.row("reach.s4a.B.high", 1, "stated")])) and HIGH[0] not in C.laws(cal)
    # what each law changes against the law of its target, from the design values of the table
    sig, med = (cal["sigma.TF"], cal["sigma.target"]), (cal["m.median.TF"], cal["m.median.target"])
    target = {rho0: C.pair_law(cal, "median", rho0, 0.3) for rho0 in (0, 0.3, 0.6)}
    s1 = "tau=0.05,rho0=0.6,pair=median,factor="
    want = {
        HIGH[0]: C.pair_law(cal, "high", 0.3, 0.3),
        s1 + "i,state=state1": replace(target[0.6], m=(cal["m.s1_i.state1.TF"], med[1])),
        s1 + "i,state=other": replace(target[0.6], m=(cal["m.s1_i.other.TF"], med[1])),
        s1 + "ii,state=state1": replace(target[0.6], S=9000.0),
        s1 + "ii,state=other": replace(target[0.6], S=2000.0),
        s1 + "iii,state=state1": replace(target[0.6], sd_lib=0.8),
        s1 + "iii,state=other": replace(target[0.6], sd_lib=0.3),
        s1 + "iv,state=state1": replace(target[0.6], sigma=(2 * sig[0], 2 * sig[1]),
                                         m=(cal["m.s1_iv.state1.TF"], cal["m.s1_iv.state1.target"])),
        "tau=0.05,rho0=0,pair=median,Delta_mix=2.0,state=state1": replace(target[0], m=(med[0] + 2.0, med[1] + 2.0)),
        "tau=0.05,rho0=0.3,pair=median,Delta_sub=0.5,s_pi=1.0,state=state1": replace(target[0.3], delta_sub=0.5,
                                                                                    s_pi=1.0),
        "tau=0.05,rho0=0,pair=s6,Delta_ab=1.0,state=state1": replace(
            C.pair_law(cal, "s6", 0, 0.3), m=(cal["m.s6.TF"] + 1.0, cal["m.s6.target"] + 1.0)),
        "tau=0.05,rho0=0.3,pair=median,lib=lib_all,state=state1": replace(target[0.3], beta=(3.0, 2.5)),
        "tau=0.05,rho0=0.3,pair=median,lib=lib_all,state=other": replace(target[0.3], beta=(17.0, 29.0)),
        "tau=0.05,rho0=0,pair=median,arm=zip": replace(target[0], m=(cal["m.zip.TF"], cal["m.zip.target"]),
                                                       zero_p=0.2),
        "tau=0.05,rho0=0.3,pair=median,arm=gamma": replace(target[0.3], gamma=True,
                                                           m=(cal["m.gamma.TF"], cal["m.gamma.target"])),
    }
    for law_id, law in want.items():
        assert found[law_id].law == law, law_id
    # one id, one law (the two high-pair laws differ by their tau_lat alone, which this table states as one value)
    assert len({spec.law for i, spec in found.items() if i != HIGH[1]}) == len(found) - 1
    assert found[HIGH[1]].law == found[HIGH[0]].law
    assert C.laws(with_s3.add([C.row("taucal.tau=0.1,rho0=0.3,pair=median.tau_lat", 0.56, "stated")]))[
        HIGH[1]].law == replace(found[HIGH[0]].law, tau_lat=0.56)
    # every state of every cell: its law is the law stored under its id, and a state that is reported as
    # calibrated has the law of the calibration units of a target (in the run arm with the run effects, which the
    # key calibrates as tau_run; in S6 with the other genes of the library)
    n = {True: 0, False: 0}
    for c in D.step_cells(1):
        if c.scenario not in C.LAW_SCENARIOS or (c.scenario == "s3" and c.cell_id not in S3_IDS):
            continue
        p = C.params(c, with_s3, effect=0.0 if c.scenario == "s3" else None)
        rep = p.report
        pair = "s6" if c.scenario == "s6" else rep["pair"]
        for k in range(4):
            law = replace(p.law(k), rho=float(c.value("rho0")), others=None, beta=None, run=None)
            law_id = rep["tau_laws"][k]
            assert bool(rep["tau_calibrated_states"][k]) == (law_id in C.TARGET_IDS)
            if law_id in C.TARGET_IDS:
                assert law == C.pair_law(with_s3, pair, c.value("rho0"), p.tau_lat), (c.cell_id, k)
                assert law_id == C.tau_id(c.value("tau"), c.value("rho0"), pair)
            else:
                assert law == found[law_id].law and C.cell_key(c) in found[law_id].cells, (c.cell_id, k)
            if "lib_all" in rep:
                assert replace(p.law(k), rho=float(c.value("rho0"))) == found[rep["lib_all"]["tau_laws"][k]].law
        assert rep["tau_calibrated"] == all(rep["tau_calibrated_states"])
        n[rep["tau_calibrated"]] += 1
        calibrated = c.scenario in ("s0", "run", "comp") or c.cell_id == S3_IDS[0] or (
            c.scenario == "s1" and c.value("factor") == "baseline") or (c.scenario == "s6" and not c.value("Delta_ab"))
        assert rep["tau_calibrated"] == calibrated, c.cell_id
    assert n == {True: 228 + 12 + 2 + 1 + 3 + 4, False: 12 + 3 + 12 + 4 + 8 + 3}


def test_realised_tau_of_a_law_that_is_not_a_target(cal):
    """sim.cond_taucal: tau is 'the within-state between-donor SD of the scale-O donor-state z at large n', from
    'the covariance over donors of the two units' scale-O z' (two units per donor that share alpha, eta, b and u),
    and tau_b^2 'the covariance ... of two units of one donor in two different states (shared alpha, eta and b,
    independent u, identical marginals)'.  The loop below is written from that text for the high-pair law at the
    tau_lat of the median-pair target."""
    sizes = C.Sizes(tau_donors=150, tau_cells=2500)
    spec = C.laws(cal.add(reach(S3_IDS, high=S3_IDS[1:])))[HIGH[0]]
    rows = {x["quantity"]: x["value"] for x in C.law_rows(HIGH[0], spec, sizes)}
    law = G.Law(m=(cal["m.high.TF"], cal["m.high.target"]), sigma=(cal["sigma.TF"], cal["sigma.target"]), rho=0.3,
                S=3000.0, sd_lib=0.4, sd_eta=0.25, tau_lat=cal.tau(0.05, 0.3, "median")["tau_lat"])
    rng = common.rng("sim.cond.taucal.tau=0.05,rho0=0.3,pair=high")
    z, donors = np.empty((150, 2)), []
    for d in range(150):
        donors.append(G.crn_donor(rng))
        for i in range(2):
            z[d, i] = G.unit_z(*G.crn_counts(law, donors[d], G.crn_cells(rng, 2500)))[0]
    third = np.empty(150)
    for d, donor in enumerate(donors):                  # the donor's alpha, eta and b, and a u of its own
        t = math.atanh(0.3) + law.tau_lat * (donor[0][3] + rng.standard_normal()) / math.sqrt(2)
        third[d] = G.unit_z(*G.crn_counts(law, donor, G.crn_cells(rng, 2500), t=t))[0]
    tau2, tau_b2 = np.cov(z[:, 0], z[:, 1])[0, 1], np.cov(z[:, 0], third)[0, 1]
    key = f"taucal.{HIGH[0]}"
    assert 0 < tau_b2 < tau2
    assert rows[f"{key}.tau"] == pytest.approx(math.sqrt(tau2), abs=1e-12)
    assert rows[f"{key}.tau_b"] == pytest.approx(math.sqrt(tau_b2), abs=1e-12)
    assert rows[f"{key}.tau_u"] == pytest.approx(math.sqrt(tau2 - tau_b2), abs=1e-12)
    assert rows[f"{key}.at_tau_lat"] == law.tau_lat and rows[f"{key}.mean_z"] == pytest.approx(z.mean())
    assert set(rows) == {f"{key}.{name}" for name in ("tau", "tau_b", "tau_u", "at_tau_lat", "mean_z")}
    # the same tau_lat gives another tau under another law: the median pair, on its own stream, is well below
    median = replace(law, m=(cal["m.median.TF"], cal["m.median.target"]))
    zm = C.donor_units("test.sim_cond_calibrate.median", median, 150, 2500)
    tau_median = math.sqrt(np.cov(zm[:, 0], zm[:, 1])[0, 1])
    se = math.sqrt(2.0 / 150) * z.var(ddof=1) / (2 * rows[f"{key}.tau"])        # delta method on sqrt(cov)
    assert rows[f"{key}.tau"] - tau_median > 4 * math.sqrt(2) * se
    # nothing is solved for the law: no tau_lat under its id, so the cell still runs at the target's tau_lat
    stored = cal.add([C.row(k, v, "") for k, v in rows.items()])
    assert stored.tau(0.05, 0.3, "high") == cal.tau(0.05, 0.3, "high") and stored.tau(0.05, 0.3, "high")["target"] == \
        "median"
    assert stored.law(HIGH[0]) == {"tau": rows[f"{key}.tau"], "tau_b": rows[f"{key}.tau_b"],
                                   "tau_u": rows[f"{key}.tau_u"]} and cal.law("tau=0.3,rho0=0,pair=median") is None


def test_report_gives_the_realised_values_of_the_cells_own_laws(cal):
    """sim.cond_metrics: the tables print 'the cell's realised scale-O tau, tau_b, tau_lat'.  Every law has another
    stated value here, so each entry of the report shows the law it was read from."""
    table_, v = numbered(cal.add(reach(S3_IDS, high=S3_IDS[1:])))

    def report(scenario, cell_id):
        return C.params(D.cell(scenario, cell_id), table_, effect=0.5 if scenario == "s3" else None).report

    def scalars(rep):
        return rep["tau_real"], rep["tau_b"], rep["tau_u"], rep["tau_law"], rep["tau_calibrated"]

    # a target: its own values
    low = "tau=0.1,rho0=0,pair=low"
    rep = report("s0", "J=5,nbar=50,tau=0.1,rho0=0,pair=low")
    assert scalars(rep) == (v[low], 0.5 * v[low], 0.25 * v[low], low, True) and rep["tau_target"] == low
    assert rep["tau"] == 0.1 and rep["tau_lat"] == 0.3 and rep["tau_states"].tolist() == [v[low]] * 4
    assert rep["tau_laws"] == (low,) * 4 and rep["tau_calibrated_states"].all()
    assert scalars(report("s0", "J=4,nbar=50,tau=0,rho0=0,pair=median"))[3:] == ("tau=0,rho0=0,pair=median", True)
    # S3: at the median pair the target; at the high pair the high-pair law, at the tau_lat of the median target
    median = "tau=0.05,rho0=0.3,pair=median"
    assert scalars(report("s3", S3_IDS[0])) == (v[median], 0.5 * v[median], 0.25 * v[median], median, True)
    for cell_id, law_id in ((S3_IDS[1], HIGH[0]), (S3_IDS[2], HIGH[0]), (S3_IDS[3], HIGH[1])):
        rep = report("s3", cell_id)
        assert scalars(rep) == (v[law_id], 0.5 * v[law_id], 0.25 * v[law_id], law_id, False)
        assert rep["tau_target"] == law_id.replace("high", "median") and rep["tau_lat"] == 0.3
        assert rep["pair"] == "high" and v[law_id] != v[rep["tau_target"]]
    # the misspecification arms: one law in every state, not the target's
    for arm in ("zip", "gamma"):
        law_id = f"tau=0.05,rho0=0.3,pair=median,arm={arm}"
        rep = report("misspec", f"arm={arm},J=16,rho0=0.3")
        assert scalars(rep)[:1] + scalars(rep)[3:] == (v[law_id], law_id, False) and rep["tau_target"] == median
        assert rep["tau_states"].tolist() == [v[law_id]] * 4
    # state 1 and states 2-4 with different laws: the plain entries are those of states 2-4
    base = "tau=0.05,rho0=0.6,pair=median"
    rep = report("s1", "factor=i,rho0=0.6")
    first, other = (f"{base},factor=i,state={s}" for s in ("state1", "other"))
    assert scalars(rep) == (v[other], 0.5 * v[other], 0.25 * v[other], other, False)
    assert rep["tau_states"].tolist() == [v[first]] + [v[other]] * 3 and rep["tau_laws"] == (first,) + (other,) * 3
    assert rep["tau_b_states"].tolist() == [0.5 * v[first]] + [0.5 * v[other]] * 3
    assert rep["tau_u_states"].tolist() == [0.25 * v[first]] + [0.25 * v[other]] * 3
    assert not rep["tau_calibrated_states"].any()
    for scenario, cell_id, law_id, target in (
            ("s1", "factor=iv,rho0=0.6", f"{base},factor=iv,state=state1", base),
            ("s2", "Delta_mix=1.0", "tau=0.05,rho0=0,pair=median,Delta_mix=1.0,state=state1", None),
            ("s2b", "Delta_sub=1.0,rho0=0.3,s_pi=0.5", f"{median},Delta_sub=1.0,s_pi=0.5,state=state1", median),
            ("s6", "Delta_ab=1.0,arm=without,rho0=0.3", "tau=0.05,rho0=0.3,pair=s6,Delta_ab=1.0,state=state1",
             "tau=0.05,rho0=0.3,pair=s6")):
        target = target or "tau=0.05,rho0=0,pair=median"
        rep = report(scenario, cell_id)
        assert scalars(rep) == (v[target], 0.5 * v[target], 0.25 * v[target], target, False), cell_id
        assert rep["tau_states"].tolist() == [v[law_id]] + [v[target]] * 3
        assert rep["tau_calibrated_states"].tolist() == [False, True, True, True]
    for scenario, cell_id, law_id in (("s1", "factor=baseline,rho0=0.6", base),
                                      ("s6", "Delta_ab=0,arm=with,rho0=0.3", "tau=0.05,rho0=0.3,pair=s6"),
                                      ("run", "J=16,nbar=800,tau_run=0.05", median)):
        assert scalars(report(scenario, cell_id))[::3] == (v[law_id], law_id)
        assert report(scenario, cell_id)["tau_calibrated"] is True
    assert report("run", "J=16,nbar=800,tau_run=0.05")["tau_run_real"] == 0.05
    # the compositional arm: lib_nondom is the target; the lib_all analysis has the laws with the dominant share
    rep = report("comp", "rho0=0.3")
    first, other = (f"{median},lib=lib_all,state={s}" for s in ("state1", "other"))
    assert scalars(rep) == (v[median], 0.5 * v[median], 0.25 * v[median], median, True)
    assert scalars(rep["lib_all"]) == (v[other], 0.5 * v[other], 0.25 * v[other], other, False)
    assert rep["lib_all"]["tau_states"].tolist() == [v[first]] + [v[other]] * 3
    assert "lib_all" not in report("s0", "J=5,nbar=50,tau=0.1,rho0=0,pair=low")
    # a table that does not hold a law gives no value for it, never the value of the target
    bare = C.Calibration(table_.rows[~table_.rows["quantity"].str.contains("pair=high|arm=zip|factor=iv")])
    for scenario, cell_id in (("s3", S3_IDS[1]), ("misspec", "arm=zip,J=8,rho0=0")):
        rep = C.params(D.cell(scenario, cell_id), bare, effect=0.5).report
        assert all(math.isnan(rep[name]) for name in ("tau_real", "tau_b", "tau_u")) and not rep["tau_calibrated"]
    rep = C.params(D.cell("s1", "factor=iv,rho0=0.6"), bare).report
    assert rep["tau_real"] == v[base] and np.isnan(rep["tau_states"]).tolist() == [True, False, False, False]
    # the data do not change: with or without the rows of the laws, the generator gets the same parameters
    n = 0
    for c in D.step_cells(1):
        if c.scenario not in C.LAW_SCENARIOS or (c.scenario == "s3" and c.cell_id not in S3_IDS):
            continue
        a, b = (C.params(c, t, effect=0.5 if c.scenario == "s3" else None) for t in (table_, bare))
        for name in ("m", "sigma", "rho", "S", "sd_lib"):
            assert np.array_equal(getattr(a, name), getattr(b, name)), (c.cell_id, name)
        assert (a.tau_lat, a.sd_eta, a.zero_p, a.gamma, a.s_pi, a.tau_run_lat) == \
            (b.tau_lat, b.sd_eta, b.zero_p, b.gamma, b.s_pi, b.tau_run_lat)
        assert a.tau_lat == table_.tau(c.value("tau"), c.value("rho0"), c.value("pair") if c.scenario == "s0"
                                       else "s6" if c.scenario == "s6" else "median")["tau_lat"]
        n += 1
    assert n == 228 + 15 + 3 + 12 + 4 + 8 + 2 + 12 + 8


def test_the_last_part_of_step_0_on_a_table_that_holds_the_rest(step0, monkeypatch, tmp_path):
    """A table written before the laws were evaluated (the gene calibration, the tau calibration, the reachability
    checks with ceilings whose tau_lat is not recorded): the step adds what is missing, solves no target again,
    and goes on from a saved table after an interruption."""
    taken = step0.rows["quantity"].str.contains(r"^reach\.ceiling\..*\.tau_lat$|\.at_tau_lat$")
    names = set(step0.rows["quantity"][taken])
    laws = C.laws(step0)
    names |= {f"taucal.{i}.{x}" for i in laws for x in ("tau", "tau_b", "tau_u", "mean_z")}
    old = C.Calibration(step0.rows[~step0.rows["quantity"].isin(names)])
    assert len(laws) >= 46 and len(old.rows) == len(step0.rows) - 6 - 5 * len(laws)
    ceilings, todo = C.missing(old)
    assert len(ceilings) == 6 and list(todo) == list(laws)

    def never(*args, **kwargs):
        raise AssertionError("a target is not solved again and no reachability check is repeated")

    for name in ("tau_rows", "bisect_tau", "reach_rows", "gene_rows", "run_units"):
        monkeypatch.setattr(C, name, never)
    evaluated, saved = [], []
    law_rows = C.law_rows
    monkeypatch.setattr(C, "law_rows", lambda i, spec, sizes: evaluated.append(i) or law_rows(i, spec, sizes))
    full = C.complete(old, TINY, save=saved.append)
    assert evaluated == list(laws) and len(saved) == 1 + len(laws)      # after the ceilings and after each law
    assert C.missing(full) == ([], {}) and C.complete(full, TINY) is full
    # the table of a whole run, value by value; every row of the earlier table is kept as it was
    assert set(full.rows["quantity"]) == set(step0.rows["quantity"])
    assert all(full[q] == step0[q] or (math.isnan(full[q]) and math.isnan(step0[q])) for q in step0.rows["quantity"])
    assert all(full.get(q) == old[q] for q in old.rows["quantity"] if not q.startswith("reach.ceiling."))
    # a run that stops after the ceilings and five laws goes on from the table it saved
    evaluated.clear()
    kept = []

    def save(table_):
        kept.append(table_)
        if len(kept) == 6:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        C.complete(old, TINY, save=save)
    assert evaluated == list(laws)[:5] and C.missing(kept[-1])[0] == [] and len(C.missing(kept[-1])[1]) == len(laws) - 5
    resumed = C.complete(C.read(C.write(kept[-1], tmp_path / C.TABLE)), TINY)      # from the file, as a new run
    assert evaluated == list(laws)                      # each law once, in the two calls together
    assert all(resumed[q] == full[q] or math.isnan(full[q]) for q in full.rows["quantity"])
    # a law whose target was solved again at another tau_lat is evaluated again
    target = "tau=0.05,rho0=0.6,pair=median"
    moved = full.add([C.row(f"taucal.{target}.tau_lat", 0.9, "stated")])
    assert set(C.missing(moved)[1]) == {i for i, spec in laws.items() if spec.target == target} and \
        len(C.missing(moved)[1]) == 7


# ----------------------------------------------------------------------------- table and parameters
def test_table_round_trip_and_rows(cal, tmp_path):
    path = C.write(cal, tmp_path / "sub" / C.TABLE)
    back = C.read(path)
    assert back.rows.equals(cal.rows) and list(back.rows.columns) == C.COLUMNS
    assert all(back[q] == cal[q] for q in cal.rows["quantity"])        # exact: 17 significant digits
    assert cal["S"] == 3000.0 and cal.pair("low") == (0.25, 0.2) and "nothing" not in cal
    assert np.array_equal(cal.run_shares(), [0.52, 0.6, 0.75, 0.9])
    more = cal.add([C.row("S", 1.0, "replaced"), C.row("new", float("nan"), "not a number")])
    assert more["S"] == 1.0 and len(more.rows) == len(cal.rows) + 1 and cal["S"] == 3000.0
    assert math.isnan(C.read(C.write(more, tmp_path / "more.csv"))["new"])
    with pytest.raises(KeyError, match="no quantity"):
        cal["nothing"]
    with pytest.raises(ValueError, match="twice"):
        C.Calibration([C.row("a", 1, ""), C.row("a", 2, "")])


def test_load_values_takes_the_design_values_of_the_inputs(monkeypatch):
    from sagmb.sim.cond import inputs as I
    targets = I.detection_targets([0.5, 0.5, 0.2, 0.7], [0.4, 0.5, 0.2, 0.7], [0.45] * 4, [0.4] * 4)
    gen = I.GeneratorInputs(S=3000.0, sd_lib=0.4, sd_eta=0.25, targets=targets,
                            states=__import__("pandas").DataFrame({"x": [1, 2]}))
    s1 = I.S1Inputs(9000.0, "a", 2000.0, "b", 0.8, "c", 0.3, "d")
    comp = I.CompositionalInputs(quantiles={s: (0.3, 0.5) for s in I.COMPOSITIONAL_STATES},
                                 beta=dict(zip(I.COMPOSITIONAL_STATES, ((3.0, 2.5), (17.0, 29.0)))))
    for name, value in (("generator_inputs", gen), ("s1_inputs", s1), ("compositional_inputs", comp),
                        ("run_shares", I.RunShares(np.array([0.52, 0.6, 0.75, 0.9])))):
        monkeypatch.setattr(I, name, lambda src=None, value=value: value)
    v = C.load_values(src="unused")
    assert (v.S, v.d, v.R, v.depth, v.sd_lib_range) == (3000.0, (0.5, 0.45), (0.45, 0.4), (9000.0, 2000.0), (0.8, 0.3))
    assert v.beta == ((3.0, 2.5), (17.0, 29.0)) and v.run_shares == (0.52, 0.6, 0.75, 0.9)
    rows = {x["quantity"]: x for x in v.rows()}
    assert rows["S"]["source"] == I.T_LIBRARIES and "median over the 2 immune" in rows["S"]["derivation"]
    assert rows["comp.plasma_cell.q25"]["value"] == 0.3 and rows["run.blocks"]["value"] == 4     # kept in the table
    assert rows["run.shares.2"]["value"] == 0.75 and len(rows) == len(v.rows())
    assert {x["quantity"] for x in VALUES.rows()} <= set(rows)          # every name the calibration reads


@pytest.fixture(scope="module")
def step0() -> C.Calibration:
    return C.run(VALUES, TINY)                                          # the plumbing only: numbers mean nothing


def test_run_at_tiny_sizes_and_parameters_of_every_cell(step0):
    cal = step0
    for tau, rho0, pair in C.TAU_TARGETS + C.TAU_ZERO:
        assert 0.0 <= cal.tau(tau, rho0, pair)["tau_lat"] <= 1.5
    assert "reach.ceiling.tau=0.1.high" in cal and "reach.s4a.B.high" in cal
    n = 0
    for c in D.cells():
        if c.scenario in ("s4a", "s4b", "s5"):
            with pytest.raises(ValueError):
                C.params(c, cal)
            continue
        if c.scenario == "s3" and cal[f"reach.{C.cell_key(c)}.unreachable"]:
            continue
        p = C.params(c, cal, effect=0.4 if c.scenario == "s3" else None)
        assert p.scenario == c.scenario and p.m.shape == p.sigma.shape and p.tau_lat >= 0.0
        n += 1
    assert n > 300
    with pytest.raises(ValueError, match="latent effect"):
        C.params(D.cell("s3", "arm=boundary,delta_1=0.1,J=5,nbar=200,tau=0.05"), cal)


def test_parameters_of_the_scenarios(cal):
    sig = np.array([cal["sigma.TF"], cal["sigma.target"]])
    med = np.array([cal["m.median.TF"], cal["m.median.target"]])
    p = C.params(D.cell("s0", "J=5,nbar=50,tau=0.1,rho0=0.3,pair=low"), cal)
    assert (p.J, p.nbar, p.K) == (5, 50.0, 4) and np.all(p.rho == 0.3) and p.tau_lat == 0.3
    assert np.allclose(p.m, [cal["m.low.TF"], cal["m.low.target"]]) and p.report["pair"] == "low"
    assert C.params(D.cell("s0", "J=4,nbar=50,tau=0,rho0=0,pair=median"), cal).tau_lat == 0.0
    s1 = {f: C.params(D.cell("s1", f"factor={f},rho0=0.6"), cal) for f in ("i", "ii", "iii", "iv", "baseline")}
    assert np.allclose(s1["i"].m[:, 0], [cal["m.s1_i.state1.TF"]] + [cal["m.s1_i.other.TF"]] * 3)
    assert np.allclose(s1["i"].m[:, 1], med[1]) and np.allclose(s1["i"].sigma, sig)
    assert list(s1["ii"].S) == [9000.0, 2000.0, 2000.0, 2000.0] and np.allclose(s1["ii"].m, med)
    assert list(s1["iii"].sd_lib) == [0.8, 0.3, 0.3, 0.3] and np.all(s1["iii"].S == 3000.0)
    assert np.allclose(s1["iv"].sigma, [2 * sig, sig, sig, sig]) and np.allclose(s1["iv"].m[1:], med)
    assert np.allclose(s1["iv"].m[0], [cal["m.s1_iv.state1.TF"], cal["m.s1_iv.state1.target"]])
    assert np.allclose(s1["baseline"].m, med) and np.all(s1["baseline"].rho == 0.6)
    s2 = C.params(D.cell("s2", "Delta_mix=2.0"), cal)
    assert np.allclose(s2.m, [med + 2.0, med, med, med]) and np.all(s2.rho == 0.0)
    s2b = C.params(D.cell("s2b", "Delta_sub=0.5,rho0=0.3,s_pi=0"), cal)
    assert (s2b.delta_sub, s2b.s_pi) == (0.5, 0.0) and s2b.law(0).s_pi == 0.0 and s2b.law(1).s_pi is None
    half = C.params(D.cell("s3", "arm=half,delta_1=0.2,J=16,nbar=200,tau=0.05"),
                    cal.add([C.row("reach.arm=half,delta_1=0.2,J=16,nbar=200,tau=0.05.high", 0, ""),
                             C.row("reach.arm=half,delta_1=0.2,J=16,nbar=200,tau=0.05.unreachable", 0, "")]),
                    effect=0.5)
    assert np.all(half.rho == 0.3) and half.half_rho == pytest.approx(math.tanh(math.atanh(0.3) + 0.5))
    s6 = C.params(D.cell("s6", "Delta_ab=1.0,arm=without,rho0=0"), cal)
    assert s6.m.shape == (4, 200) and np.all(s6.sigma[:, 1:] == sig[1]) and np.all(s6.sigma[:, 0] == sig[0])
    assert [int((s6.markers == k).sum()) for k in (-1, 0, 1, 2, 3)] == [152, 12, 12, 12, 12]
    base = np.r_[cal["m.s6.TF"], np.full(199, cal["m.s6.target"])]
    assert np.allclose(s6.m[2] - base, (s6.markers == 2) * 1.0)
    assert np.allclose((s6.m[0] - base)[:2], 1.0) and np.allclose(s6.m[0, 2:] - base[2:], s6.markers[2:] == 0)
    comp = C.params(D.cell("comp", "rho0=0.3"), cal)
    assert comp.beta.tolist() == [[3.0, 2.5]] + [[17.0, 29.0]] * 3 and comp.law(1).beta == (17.0, 29.0)
    run = C.params(D.cell("run", "J=8,nbar=800,tau_run=0.02"), cal)
    assert run.tau_run_lat == pytest.approx(0.08) and list(run.run_shares) == [0.52, 0.6, 0.75, 0.9]
    assert run.report["tau_run"] == 0.02 and run.law(0).run[0] == pytest.approx(0.08)
    zp = C.params(D.cell("misspec", "arm=zip,J=8,rho0=0"), cal)
    gm = C.params(D.cell("misspec", "arm=gamma,J=16,rho0=0.3"), cal)
    assert zp.zero_p == 0.2 and not zp.gamma and np.allclose(zp.m, [cal["m.zip.TF"], cal["m.zip.target"]])
    assert gm.gamma and gm.zero_p == 0.0 and gm.report["pair"] == "median"
    dv = C.params(D.cell("dvar", "n=100,pair=0.05_0.5,rho=0.6"), cal)
    assert (dv.n_cells, dv.K, dv.tau_lat, dv.sd_alpha, dv.sd_eta) == (100, 1, 0.0, 0.0, 0.0) and dv.rho[0] == 0.6
    assert np.allclose(dv.m, [[cal[C.dvar_key("TF", 0.05)], cal[C.dvar_key("target", 0.5)]]])
    low = C.params(D.cell("dvar", "n=50,pair=low,rho=0"), cal)
    assert np.allclose(low.m, [[cal[C.dvar_key("TF", 0.25)], cal[C.dvar_key("target", 0.2)]]])
