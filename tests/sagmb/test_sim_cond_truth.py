"""Tests of the true estimands of the C1 simulation (``sagmb.sim.cond.truth``), on the small hand-made design
values of ``test_sim_cond_calibrate`` and small truth runs:

* the closed forms: rho_lambda against a two-dimensional quadrature, mu^L against adaptive quadrature and against
  a large simulated unit, the attenuation curve of E6 against the same unit, the TREAT boundary range;
* the truth streams; the units on common random numbers (first donors kept, a loop over the stream), the Monte
  Carlo means, contrasts and SEs against a direct computation, the doubling rule;
* delta = 0 by construction in S0; the number of donors and the Monte Carlo SE behind a reported state mean, against
  loops over the truth streams; the closed form of scale L where the key gives one and Monte Carlo elsewhere;
* the bisection of an effect size and the truths of the three S3 arms; the rows of the calibration table.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_cond_truth.py``
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy import integrate, stats

from sagmb import common
from sagmb.sim.cond import calibrate as C
from sagmb.sim.cond import design as D
from sagmb.sim.cond import generator as G
from sagmb.sim.cond import truth as T
from test_sim_cond_calibrate import table

SMALL = C.Sizes(truth_donors=24, truth_donors_max=48, truth_cells=1500, truth_se=0.02)
S3 = {arm: f"arm={arm},delta_1={d},J=8,nbar=200,tau=0.05" for arm, d in
      (("full", 0.15), ("half", 0.15), ("boundary", 0.1))}
S3_OUT = "arm=full,delta_1=0.3,J=8,nbar=200,tau=0.05"


@pytest.fixture(scope="module")
def cal() -> C.Calibration:
    rows = [C.row(f"reach.{i}.{name}", 0, "stated") for i in S3.values() for name in ("high", "unreachable")]
    rows += [C.row(f"reach.{S3_OUT}.high", 1, "stated"), C.row(f"reach.{S3_OUT}.unreachable", 1, "stated")]
    return table().add(rows)


def sig(cal) -> tuple[float, float]:
    return cal["sigma.TF"], cal["sigma.target"]


# ----------------------------------------------------------------------------- closed forms
def test_rho_lambda_against_a_two_dimensional_quadrature():
    x, w = C.GH_X, C.GH_W
    sa, sb = 0.8, 1.1
    for rho in (-0.9, -0.3, 0.0, 0.3, 0.95):
        la = np.exp(sa * x)[:, None]
        lb = np.exp(sb * (rho * x[:, None] + math.sqrt(1 - rho * rho) * x[None, :]))
        mean = lambda f: float(w @ (f * w[None, :]).sum(axis=1))
        cov = mean(la * lb) - mean(la * np.ones_like(lb)) * mean(lb)
        var_a = mean(la ** 2 * np.ones_like(lb)) - mean(la * np.ones_like(lb)) ** 2
        var_b = mean(lb ** 2) - mean(lb) ** 2
        assert T.rho_lambda(rho, sa, sb) == pytest.approx(cov / math.sqrt(var_a * var_b), abs=1e-7)
    assert T.rho_lambda(1.0, 0.7, 0.7) == pytest.approx(1.0) and T.rho_lambda(0.0, 0.7, 1.3) == 0.0
    assert T.e6(0.5, 0.8, 1.1, 0.4, 0.9) == pytest.approx(T.rho_lambda(0.5, 0.8, 1.1) * 0.6)


def test_state_means_of_scales_l_and_l2_against_adaptive_quadrature():
    sa, sb, rho, tau = 0.8, 0.9, 0.3, 0.4
    f = lambda z: stats.norm.pdf(z) * math.atanh(T.rho_lambda(math.tanh(math.atanh(rho) + tau * z), sa, sb))
    assert T.mu_l(rho, sa, sb, tau) == pytest.approx(integrate.quad(f, -10, 10, epsabs=1e-12)[0], abs=1e-8)
    assert T.mu_l(rho, sa, sb, 0.0) == pytest.approx(math.atanh(T.rho_lambda(rho, sa, sb)))
    assert T.mu_l(0.999999, 0.5, 0.5, 0.0) == pytest.approx(math.atanh(0.99))          # the clip of scale L
    assert T.mu_l(0.6, sa, sb, 0.3) < T.mu_l(0.6, 0.5 * sa, 0.5 * sb, 0.3)              # a larger sigma attenuates
    assert T.mu_l2(rho, 0.0) == pytest.approx(math.atanh(rho)) and T.mu_l2(0.0, 0.7) == pytest.approx(0.0, abs=1e-12)
    assert T.mu_l2(rho, 0.3) == pytest.approx(math.atanh(rho), abs=1e-9)                # symmetric about atanh(rho)
    # TREAT at the boundary: the one-sided rate alpha; the range widens with the truth SE
    assert T.treat_boundary_range(0.1, 0.0, 0.03) == pytest.approx((0.05, 0.05))
    lo, hi = T.treat_boundary_range(0.1, 0.002, 0.03)
    assert lo == pytest.approx(stats.norm.cdf(-0.004 / 0.03 - stats.norm.ppf(0.95))) and lo < 0.05 < hi
    assert T.treat_boundary_range(-0.1, 0.002, 0.03) == pytest.approx((lo, hi))
    assert np.allclose(T.contrast_matrix(4) @ [1.0, 0.0, 0.0, 0.0], [1.0, -1 / 3, -1 / 3, -1 / 3])


def test_closed_forms_against_a_large_simulated_unit(cal):
    law = replace(C.pair_law(cal, "high", 0.6, 0.0), sd_alpha=0.0, sd_eta=0.0)
    rng = common.rng("test.sim_cond_truth.large")
    donor, cells = G.crn_donor(rng), G.crn_cells(rng, 400_000)
    ya, yb, lib = G.crn_counts(law, donor, cells)
    z_l = G.unit_z(ya, yb, lib, ("L",))[0]
    assert z_l == pytest.approx(T.mu_l(0.6, *law.sigma, 0.0), abs=0.03)                 # scale L: rho_lambda
    # E6: the correlation of Y / s is rho_lambda sqrt(R_a R_b), with the unit's own reliabilities
    r = [C.reliability(m, s, law.S, law.sd_lib, 0.0, 0.0) for m, s in zip(law.m, law.sigma)]
    s = np.exp(math.log(law.S) + law.sd_lib * cells[0][2])              # the true depth of each cell
    assert np.corrcoef(ya / s, yb / s)[0, 1] == pytest.approx(T.e6(0.6, *law.sigma, *r), abs=0.02)
    assert T.e6(0.6, *law.sigma, *r) < 0.6 * T.rho_lambda(0.6, *law.sigma)


# ----------------------------------------------------------------------------- streams, units, Monte Carlo
def test_truth_stream_labels():
    assert T.stream(D.cell("s3", "arm=full,delta_1=0.05,J=4,nbar=50,tau=0.1")) == \
        "sim.cond.truth.arm=full,J=4,nbar=50,tau=0.1"                                   # without the effect size
    assert T.stream(D.cell("s0", "J=16,nbar=200,tau=0.05,rho0=0.3,pair=median")) == \
        "sim.cond.truth.s0.J=16,nbar=200,tau=0.05,rho0=0.3,pair=median"
    assert T.stream(D.cell("misspec", "arm=zip,J=8,rho0=0")) == "sim.cond.truth.arm=zip,J=8,rho0=0"
    assert T.stream(D.cell("s2b", "Delta_sub=1.0,rho0=0,s_pi=1.0")) == \
        "sim.cond.truth.s2b.Delta_sub=1.0,rho0=0,s_pi=1.0"
    assert T.stream(D.cell("s4a", "B")) == "sim.cond.truth.s4a.B"
    assert len({T.stream(c) for c in D.cells("s3")}) == 24 and len({T.stream(c) for c in D.cells("misspec")}) == 8


def test_units_on_common_random_numbers_and_the_doubling_rule(cal):
    base = C.pair_law(cal, "median", 0.3, 0.3)
    other = replace(base, rho=0.8)
    label = "test.sim_cond_truth.crn"
    crn = T.Crn(label, ("O", "D"), 1500)
    z8 = crn.z([base, other], 8)
    assert z8[base].shape == (8, 2) and not np.allclose(z8[base], z8[other])
    z16 = T.Crn(label, ("O", "D"), 1500).z([other, base, base], 16)
    assert np.array_equal(z16[base][:8], z8[base]) and np.array_equal(crn.z([base], 16)[base], z16[base])
    rng = common.rng(label)                             # a loop over the stream: one donor after the other
    for d in range(3):
        donor, cells = G.crn_donor(rng), G.crn_cells(rng, 1500)
        assert np.array_equal(G.unit_z(*G.crn_counts(other, donor, cells), ("O", "D")), z16[other][d])
    # means, contrasts and SEs against a direct computation on the per-donor z
    mix = [((other, 1.0),), ((base, 1.0),), ((base, 0.5), (other, 0.5)), ((base, 1.0),)]
    res = T.monte_carlo(crn, mix, SMALL, n=16)
    z = np.stack([z16[other], z16[base], 0.5 * (z16[base] + z16[other]), z16[base]])           # (state, donor, scale)
    for i in range(2):
        diff = np.array([z[k, :, i] - np.delete(z[:, :, i], k, axis=0).mean(axis=0) for k in range(4)])
        assert np.allclose(res.mu[i], z[:, :, i].mean(axis=1)) and np.allclose(res.delta[i], diff.mean(axis=1))
        assert np.allclose(res.se[i], diff.std(axis=1, ddof=1) / 4.0)
        assert np.allclose(res.se_mu[i], z[:, :, i].std(axis=1, ddof=1) / 4.0)
    assert res.n_donors == 16 and res.scales == ("O", "D") and res.n_used.tolist() == [16, 16]
    # identical states: every per-donor difference is 0 (to rounding), so the run stays at its first number of donors
    same = T.monte_carlo(crn, [((base, 1.0),)] * 4, SMALL)
    assert same.n_donors == 24 and np.abs(same.delta).max() < 1e-15 and same.se.max() < 1e-15 and not same.flagged
    # the doubling rule: up to the largest number of donors while an SE exceeds the bound, then flagged
    tight = T.monte_carlo(crn, mix, replace(SMALL, truth_se=1e-4))
    loose = T.monte_carlo(crn, mix, replace(SMALL, truth_se=1.0))
    assert (tight.n_donors, tight.flagged, loose.n_donors, loose.flagged) == (48, True, 24, False)
    assert np.nanmax(tight.se) > 1e-4 and len(crn._z[base]) == 48
    mu_rule = T.monte_carlo(crn, [((base, 1.0),)] * 4, replace(SMALL, truth_se=1e-4), mu_scales=("O",))
    assert mu_rule.n_donors == 48 and not mu_rule.flagged               # the SE of mu doubles but does not flag


def test_bisection_of_an_effect_size():
    calls = []

    def f(x):
        calls.append(x)
        return 0.2 * x

    x, value, trials = T.bisect_effect(f, 0.1, 1.5)
    assert calls[:2] == [1.5, 0.75] and trials == len(calls) and abs(value - 0.1) <= T.EFFECT_TOL
    assert value == 0.2 * x and abs(x - 0.5) <= 0.01
    assert T.bisect_effect(f, 0.31, 1.5)[:2] == (1.5, pytest.approx(0.3))      # not reached: the largest effect


# ----------------------------------------------------------------------------- truths of design cells
def test_delta_is_zero_by_construction_in_s0(cal):
    cell = D.cell("s0", "J=16,nbar=200,tau=0.05,rho0=0.3,pair=median")
    t = T.truth(cell, cal, SMALL)
    assert t.scales == ("O", "D", "L") and t.n_donors == 24 and not t.flagged and t.lib_all is None and t.K == 4
    for s in t.scales:
        assert t.how[s] == "construction" and not t.delta[s].any() and not t.se[s].any()
        assert np.all(t.mu[s] == t.mu[s][0])
    assert t.mu["L"][0] == pytest.approx(T.mu_l(0.3, *sig(cal), 0.3))
    assert 0.02 < t.mu["O"][0] < t.mu["L"][0] and t.se_mu["O"][0] > 0 and t.se_mu["L"][0] == 0   # O is attenuated
    assert T.truth(D.cell("dvar", "n=50,pair=low,rho=0"), cal).scales == ()             # no stage 2, no truth
    with pytest.raises(ValueError):
        T.truth(D.cell("s4a", "B"), cal, SMALL)


def test_true_state_means_are_reported_with_their_donors_and_their_se(cal):
    """``sim.cond_truth``: 'mu_k = the mean over donors of the scale's Fisher z of one 10,000-cell unit per donor ...
    200 donors, doubled (up to 3,200) until the Monte Carlo SE of each delta_k, computed from the per-donor
    differences, is <= 0.002'.  The rule looks at delta: where the states share one law every per-donor difference
    is 0 and mu_k stays the mean of the first number of donors, whatever its own SE.  The loops below draw the
    truth units of two cells from their streams and give the number of donors and the SE that must be reported."""
    def units(label, laws, n):
        rng = common.rng(label)
        z = np.empty((n, len(laws), 2))
        for d in range(n):
            donor, cells = G.crn_donor(rng), G.crn_cells(rng, SMALL.truth_cells)
            z[d] = [G.unit_z(*G.crn_counts(law, donor, cells), ("O", "D")) for law in laws]
        return z

    base = G.Law(m=(cal["m.median.TF"], cal["m.median.target"]), sigma=sig(cal), rho=0.3, S=3000.0, sd_lib=0.4,
                 sd_eta=0.25, tau_lat=0.3)
    # S0: one law, delta = 0 by construction; a bound that no SE of a mean could meet changes nothing
    cell = D.cell("s0", "J=16,nbar=200,tau=0.05,rho0=0.3,pair=median")
    sizes = replace(SMALL, truth_se=1e-9)
    t = T.truth(cell, cal, sizes)
    z = units("sim.cond.truth.s0.J=16,nbar=200,tau=0.05,rho0=0.3,pair=median", [base], 24)[:, 0]
    assert t.n_donors == sizes.truth_donors == 24 and not t.flagged
    for i, s in enumerate(("O", "D")):
        assert np.allclose(t.mu[s], z[:, i].mean(), atol=1e-12)
        assert np.allclose(t.se_mu[s], z[:, i].std(ddof=1) / math.sqrt(24), atol=1e-12)
        assert not t.se[s].any() and t.se_mu[s][0] > 0.002      # the SE of mu is not bounded by the rule
    assert not t.se_mu["L"].any()                               # the closed form has no Monte Carlo error
    stored = {x["quantity"]: x["value"] for x in T.rows(t, cell)}
    key = f"truth.{C.cell_key(cell)}"
    assert stored[f"{key}.n_donors"] == 24 and stored[f"{key}.O.se_mu.3"] == t.se_mu["O"][2]
    back = T.truth(cell, T.store(cal, t, cell))                 # what a table reads
    assert back.n_donors == 24 and np.array_equal(back.se_mu["O"], t.se_mu["O"])
    # S1 (i): two laws, delta is not 0; the donors are doubled while the SE of a delta exceeds the bound
    cell = D.cell("s1", "factor=i,rho0=0.3")
    laws = [replace(base, m=(cal[f"m.s1_i.{where}.TF"], base.m[1])) for where in ("state1", "other")]
    z = units("sim.cond.truth.s1.factor=i,rho0=0.3", laws, 48)

    def se_delta(n):                                    # state k against the unweighted mean of the others
        states = np.stack([z[:n, 0], z[:n, 1], z[:n, 1], z[:n, 1]])                # (state, donor, scale)
        diff = np.stack([states[k] - np.delete(states, k, axis=0).mean(axis=0) for k in range(4)])
        return diff.std(axis=1, ddof=1) / math.sqrt(n)                             # (state, scale)

    for bound in (0.5 * se_delta(24).max(), 2.0 * se_delta(24).max(), 0.5 * se_delta(48).max()):
        t = T.truth(cell, cal, replace(SMALL, truth_se=bound))
        n = 24 if se_delta(24).max() <= bound else 48
        assert t.n_donors == n and t.flagged == bool(se_delta(n).max() > bound)
        for i, s in enumerate(("O", "D")):
            assert np.allclose(t.se[s], se_delta(n)[:, i], atol=1e-12)
            assert np.allclose(t.mu[s], z[:n, [0, 1, 1, 1], i].mean(axis=0), atol=1e-12)
            assert np.allclose(t.se_mu[s], z[:n, [0, 1, 1, 1], i].std(axis=0, ddof=1) / math.sqrt(n), atol=1e-12)
    assert [T.truth(cell, cal, replace(SMALL, truth_se=b)).n_donors for b in (1.0, 1e-9)] == [24, 48]


def test_scale_l_closed_form_and_monte_carlo_by_scenario(cal):
    sa, sb = sig(cal)
    t1 = T.truth(D.cell("s1", "factor=i,rho0=0.3"), cal, SMALL)
    assert t1.scales == ("O", "D", "L", "L2") and t1.how == {"O": "Monte Carlo", "D": "Monte Carlo",
                                                              "L": "closed form", "L2": "closed form"}
    assert not t1.delta["L"].any() and not t1.delta["L2"].any()         # rho_lambda depends on rho and sigma only
    assert abs(t1.delta["O"][0]) > 0.01 and t1.se["O"][0] > 0           # the detection changes the O estimand
    assert np.allclose(t1.delta["O"][1:], -t1.delta["O"][0] / 3) and t1.delta["O"].sum() == pytest.approx(0)
    t4 = T.truth(D.cell("s1", "factor=iv,rho0=0.3"), cal, SMALL)
    want = T.mu_l(0.3, 2 * sa, 2 * sb, 0.3) - T.mu_l(0.3, sa, sb, 0.3)
    assert t4.delta["L"][0] == pytest.approx(want) and want < -0.05 and not t4.delta["L2"].any()
    t2 = T.truth(D.cell("s2", "Delta_mix=2.0"), cal, SMALL)
    assert not t2.delta["L"].any() and t2.how["L"] == "closed form" and t2.how["O"] == "Monte Carlo"
    tb = T.truth(D.cell("s2b", "Delta_sub=1.0,rho0=0,s_pi=1.0"), cal, SMALL)
    assert tb.how["L"] == "Monte Carlo" and tb.delta["O"][0] > 0.02 and tb.delta["L"][0] > 0.02   # the mixture
    tz = T.truth(D.cell("misspec", "arm=zip,J=8,rho0=0.3"), cal, SMALL)
    assert all(tz.how[s] == "construction" and not tz.delta[s].any() for s in ("O", "D", "L"))
    assert tz.se_mu["L"][0] > 0 and tz.mu["L"][0] < T.mu_l(0.3, sa, sb, 0.3) - 0.02    # Monte Carlo, zeros attenuate
    assert tz.n_donors == 48 and not tz.flagged                         # doubled for the SE of mu on scale L
    comp = T.truth(D.cell("comp", "rho0=0.3"), cal, SMALL)
    assert all(not comp.delta[s].any() and comp.how[s] == "construction" for s in ("O", "D", "L"))
    assert comp.of("lib_all") is comp.lib_all and comp.of("lib_nondom") is comp and comp.of() is comp
    assert comp.lib_all.how == {s: "Monte Carlo" for s in ("O", "D", "L")}
    assert abs(comp.lib_all.delta["L"][0]) > 0.02 and comp.lib_all.se["L"][0] > 0
    run = T.truth(D.cell("run", "J=8,nbar=200,tau_run=0.05"), cal, SMALL)
    assert run.scales == ("O",) and not run.delta["O"].any() and run.mu["O"][0] > 0.02
    s6 = [T.truth(D.cell("s6", f"Delta_ab={d},arm=with,rho0=0.3"), cal, replace(SMALL, truth_donors=8,
                                                                                  truth_donors_max=8, truth_cells=800))
          for d in ("0", "1.0")]
    assert s6[0].how["O"] == "construction" and not s6[0].delta["O"].any()             # markers alone: symmetric
    assert s6[1].how["O"] == "Monte Carlo" and s6[1].delta["O"].any() and s6[1].scales == ("O",)


def test_s3_truths_bisection_half_donor_arm_and_unreachable_cell(cal):
    full, half, boundary = (D.cell("s3", S3[arm]) for arm in ("full", "half", "boundary"))
    sizes = replace(SMALL, truth_se=0.01)
    t = T.truth(full, cal, sizes)
    top = math.atanh(0.95) - math.atanh(0.3)
    assert abs(t.delta["O"][0] - 0.15) <= T.EFFECT_TOL and 0 < t.latent["Delta"] < top and t.latent["trials"] >= 2
    assert t.latent["rho_1"] == pytest.approx(math.tanh(math.atanh(0.3) + t.latent["Delta"])) and not t.unreachable
    assert (t.latent["high"], t.latent["target"]) == (0, 0.15) and t.scales == ("O", "L")
    assert t.how["L"] == "closed form"
    sa, sb = sig(cal)
    mu_1, mu_0 = T.mu_l(t.latent["rho_1"], sa, sb, 0.3), T.mu_l(0.3, sa, sb, 0.3)
    assert np.allclose(t.mu["L"], [mu_1, mu_0, mu_0, mu_0]) and t.delta["L"][0] == pytest.approx(mu_1 - mu_0)
    p = C.params(full, cal, truth=t)
    assert p.rho[0] == pytest.approx(t.latent["rho_1"]) and np.all(p.rho[1:] == 0.3) and p.report["Delta"] > 0
    # the half-donor arm applies the Delta of the full-donor cell to half of the donors: a donor mixture
    stored = T.store(cal, t, full)
    assert stored[f"truth.{S3['full']}.Delta"] == t.latent["Delta"]
    th = T.truth(half, stored, sizes)
    assert th.latent["Delta"] == t.latent["Delta"] and th.latent["trials"] == 0
    assert th.mu["L"][0] == pytest.approx(0.5 * (mu_1 + mu_0))
    assert th.delta["L"][0] == pytest.approx(0.5 * (mu_1 - mu_0))
    assert 0.03 < th.delta["O"][0] < 0.12                               # about half of 0.15, on its own stream
    assert C.params(half, T.store(stored, th, half)).half_rho == pytest.approx(t.latent["rho_1"])
    assert T.truth(half, cal, sizes).latent["Delta"] == t.latent["Delta"]               # computed when not stored
    tb = T.truth(boundary, cal, sizes)
    assert abs(tb.delta["O"][0] - 0.1) <= T.EFFECT_TOL and tb.latent["Delta"] < t.latent["Delta"]
    # a cell recorded as unreachable has no truth and no parameters
    out = T.truth(D.cell("s3", S3_OUT), cal, sizes)
    assert out.unreachable and out.scales == () and out.latent == {"high": 1.0, "target": 0.3}
    back = T.truth(D.cell("s3", S3_OUT), T.store(cal, out, D.cell("s3", S3_OUT)))
    assert back.unreachable and back.latent == out.latent


def test_truth_rows_round_trip_through_the_calibration_table(cal, tmp_path, monkeypatch):
    cells = [D.cell("s1", "factor=iv,rho0=0.3"), D.cell("comp", "rho0=0"), D.cell("s3", S3["boundary"]),
             D.cell("dvar", "n=50,pair=low,rho=0")]
    truths = [T.truth(c, cal, SMALL) for c in cells]
    table_ = cal
    for c, t in zip(cells, truths):
        assert T.from_rows(c, table_) is None
        table_ = T.store(table_, t, c)
    assert f"truth.{C.cell_key(cells[0])}.L.delta.1" in table_
    assert f"truth.{C.cell_key(cells[1])}.lib_all.O.mu.4" in table_
    back = C.read(C.write(table_, tmp_path / C.TABLE))
    monkeypatch.setattr(T, "monte_carlo", None)                         # read back, never computed again
    for c, t in zip(cells, truths):
        got = T.truth(c, back)
        for a, b in ((got, t), (got.lib_all, t.lib_all)):
            assert (a is None) == (b is None)
            if a is not None:
                assert a.scales == b.scales and a.how == b.how and a.latent == b.latent
                assert (a.n_donors, a.flagged, a.unreachable, a.K) == (b.n_donors, b.flagged, b.unreachable, b.K)
                assert all(np.array_equal(getattr(a, name)[s], getattr(b, name)[s])
                           for name in ("mu", "delta", "se", "se_mu") for s in a.scales)
