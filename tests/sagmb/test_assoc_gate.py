"""Tests of ``sagmb.assoc.gate``: the icc and deff^ pilot quantities, SE^0, the projection and the gate outcome.

The icc is checked against a double loop over the pairs of edges that share a node and on simulated scores with a
known node variance share; the pilot of a pair against a slow implementation written here; the projection against
its closed forms; the outcome against the cases and the joint constraints that ``assoc.gate`` lists.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from sagmb.assoc import gate as gt


def _graph(rng, n=240, n_t=12, n_g=40):
    return rng.integers(0, n_t, n), rng.integers(0, n_g, n), n_t, n_g


def _icc_loops(x, group):
    """icc by the double loop: the sum of x_e x_e' over ordered pairs e != e' of one node, over P s_x^2, on the
    edges with a score."""
    idx = [e for e in range(len(x)) if not math.isnan(x[e])]
    mean = sum(x[e] for e in idx) / len(idx)
    xc = {e: x[e] - mean for e in idx}
    num, pairs = 0.0, 0
    for e in idx:
        for f in idx:
            if e != f and group[e] == group[f]:
                num += xc[e] * xc[f]
                pairs += 1
    s2 = sum(v * v for v in xc.values()) / len(idx)
    return (num / (pairs * s2) if pairs else 0.0), pairs


def test_icc_against_the_double_loop_over_edge_pairs():
    rng = np.random.default_rng(1)
    tf, tg, n_t, n_g = _graph(rng)
    x = rng.standard_normal((240, 4)) + 0.8 * rng.standard_normal((n_t, 4))[tf]
    x[:, 3] = (x[:, 3] > 0.5).astype(float)                   # a 0/1 indicator
    x[rng.random(240) < 0.2, 1] = np.nan                      # a half with missing scores
    x[rng.random(240) < 0.1, 3] = np.nan
    for group, k in ((tf, n_t), (tg, n_g)):
        got = gt.icc(x, group, k)
        for h in range(4):
            want, pairs = _icc_loops(x[:, h].tolist(), group.tolist())
            assert got[h] == pytest.approx(want, rel=1e-10, abs=1e-12)
            assert gt.icc(x[:, h], group) == pytest.approx(want, rel=1e-10, abs=1e-12)
            mask = ~np.isnan(x[:, h])
            assert gt.shared_pairs(group, mask, k) == pairs
        np.testing.assert_array_equal(gt.shared_pairs(group, ~np.isnan(x), k),
                                      [gt.shared_pairs(group, ~np.isnan(x[:, h]), k) for h in range(4)])
    nd = gt.nodes(tf, tg, n_t, n_g)
    np.testing.assert_allclose(gt.icc(x, nd.tf), gt.icc(x, tf, n_t), rtol=1e-13)
    cnt = np.bincount(tf, minlength=n_t)
    assert gt.shared_pairs(nd.tf) == float(np.sum(cnt * (cnt - 1)))
    # no two edges share a node: 0; no variation: NaN
    assert gt.icc(rng.standard_normal(5), np.arange(5)) == 0.0
    assert math.isnan(gt.icc(np.ones(6), np.array([0, 0, 1, 1, 2, 2])))
    with pytest.raises(ValueError):
        gt.icc(x, np.array([0.5, 1.0]))


def test_icc_recovers_a_known_node_variance_share():
    rng = np.random.default_rng(2)
    n_t, n_g = 300, 300
    tf, tg = np.divmod(rng.permutation(n_t * n_g)[:12000], n_g)       # 12,000 distinct edges
    for s_t, s_g in ((0.2, 0.1), (0.4, 0.2), (0.0, 0.3)):
        x = (math.sqrt(s_t) * rng.standard_normal((n_t, 60))[tf] + math.sqrt(s_g) * rng.standard_normal((n_g, 60))[tg]
             + math.sqrt(1 - s_t - s_g) * rng.standard_normal((12000, 60)))
        assert np.mean(gt.icc(x, tf, n_t)) == pytest.approx(s_t, abs=0.01)
        assert np.mean(gt.icc(x, tg, n_g)) == pytest.approx(s_g, abs=0.01)
    # the indicator of a latent score with a TF share: positive and below the latent share
    m = (x > 1.0).astype(float)
    assert 0.02 < np.mean(gt.icc(m, tg, n_g)) < 0.3


def _pilot_slow(x1, x2, y1, y2, tf, tg):
    """Pilot quantities of a pair by loops over splits and halves (the reading of the module docstring)."""
    r_splits = x1.shape[1]
    n, p_t, p_g = [], [], []
    for r in range(r_splits):
        both = ~(np.isnan(x1[:, r]) | np.isnan(x2[:, r]) | np.isnan(y1[:, r]) | np.isnan(y2[:, r]))
        n.append(int(both.sum()))
        for group, acc in ((tf, p_t), (tg, p_g)):
            cnt = np.bincount(group[both])
            acc.append(int(np.sum(cnt * (cnt - 1))))
    out = {"n": np.mean(n), "p_t": np.mean(p_t), "p_g": np.mean(p_g)}
    for prop, (a, b) in (("x", (x1, x2)), ("y", (y1, y2))):
        for name, group in (("t", tf), ("g", tg)):
            vals = []
            for half in (a, b):
                for r in range(r_splits):
                    both = ~(np.isnan(x1[:, r]) | np.isnan(x2[:, r]) | np.isnan(y1[:, r]) | np.isnan(y2[:, r]))
                    v = _icc_loops(np.where(both, half[:, r], np.nan).tolist(), group.tolist())[0]
                    vals.append(max(v, 0.0))
            out[f"icc_{prop}_{name}"] = np.mean(vals)
    out["deff"] = max(1.0, 1.0 + out["p_t"] / out["n"] * out["icc_x_t"] * out["icc_y_t"]
                      + out["p_g"] / out["n"] * out["icc_x_g"] * out["icc_y_g"])
    return out


@pytest.mark.parametrize("missing", [False, True])
def test_pilot_pair_against_a_slow_implementation(missing):
    rng = np.random.default_rng(3)
    tf, tg, n_t, n_g = _graph(rng, n=150, n_t=10, n_g=25)
    r_splits = 5
    halves = []
    for share in (0.5, 0.5, 0.3, 0.3):
        a = rng.standard_normal((n_t, r_splits))[tf] * math.sqrt(share)
        halves.append(a + 0.4 * rng.standard_normal((n_g, r_splits))[tg] + rng.standard_normal((150, r_splits)))
    x1, x2, y1, y2 = halves
    y1 = (y1 > 0.3).astype(float)                              # a binary property
    y2 = (y2 > 0.3).astype(float)
    alt = np.empty(150)                                        # signs alternate within a TF: a negative icc
    alt[np.argsort(tf, kind="stable")] = np.resize([1.0, -1.0], 150)
    x2[:, 0] = alt + 0.01 * rng.standard_normal(150)
    assert gt.icc(x2[:, 0], tf) < -0.05
    if missing:
        x1[rng.random(x1.shape) < 0.15] = np.nan
        y2[rng.random(y2.shape) < 0.1] = np.nan
    got = gt.pilot_pair(x1, x2, y1, y2, gt.nodes(tf, tg, n_t, n_g))
    want = _pilot_slow(x1, x2, y1, y2, tf, tg)
    for key, value in want.items():
        assert getattr(got, key) == pytest.approx(value, rel=1e-10), key
    assert got.deff > 1.0
    if missing:                                                # the icc of X is taken on the pair's edges
        assert got.n < 150.0 and abs(gt.mean_icc(x1, x2, tf, n_t) - got.icc_x_t) > 1e-6
    else:
        assert got.n == 150.0
        assert gt.mean_icc(x1, x2, tf, n_t) == pytest.approx(want["icc_x_t"], rel=1e-10)
    with pytest.raises(ValueError):
        gt.pilot_pair(x1, x2, y1, y2[:, :3], gt.nodes(tf, tg, n_t, n_g))


def test_negative_icc_values_are_set_to_zero_before_averaging():
    tf = np.repeat(np.arange(50), 2)                           # two edges per TF, opposite scores: icc = -1
    tg = np.arange(100)
    rng = np.random.default_rng(4)
    v = rng.standard_normal(50)
    neg = np.column_stack([np.repeat(v, 2) * np.tile([1.0, -1.0], 50)] * 3)
    pos = np.column_stack([np.repeat(rng.standard_normal(50), 2) for _ in range(3)])          # icc = +1
    assert gt.icc(neg, tf)[0] == pytest.approx(-1.0) and gt.icc(pos, tf)[0] == pytest.approx(1.0)
    assert gt.mean_icc(neg, pos, tf) == pytest.approx(0.5)     # (0 + 0 + 0 + 1 + 1 + 1) / 6, not 0
    p = gt.pilot_pair(neg, pos, pos, pos, gt.nodes(tf, tg))
    assert p.p_t == 100.0 and p.p_g == 0.0 and p.icc_x_g == 0.0
    assert p.deff == pytest.approx(1.0 + (100 / 100) * 0.5 * 1.0)
    assert gt.deff_hat(100.0, 50.0, 10.0, 0.0, 0.5, 0.2, 0.0) == 1.0
    assert gt.mean_half_prevalence(np.array([[1.0, 0.0], [0.0, 0.0], [np.nan, 1.0]]), np.ones((3, 2))) == \
        pytest.approx((0.5 + 1 / 3 + 1 + 1) / 4)


def test_factor_and_standard_error():
    for p in (0.05, 0.1, 0.25, 0.5, 0.9):
        want = math.sqrt(p * (1 - p)) / stats.norm.pdf(stats.norm.ppf(p))
        assert gt.biserial_factor(p) == pytest.approx(want, rel=1e-12)
        assert gt.biserial_factor(1 - p) == pytest.approx(want, rel=1e-10)
    assert gt.biserial_factor(0.5) == pytest.approx(math.sqrt(math.pi / 2))
    assert math.isnan(gt.biserial_factor(0.0)) and math.isnan(gt.biserial_factor(1.0))
    assert gt.se0(8.3, 5003, 0.5, 0.25) == pytest.approx(math.sqrt(8.3 / 5000) / math.sqrt(0.125))
    assert gt.se0(8.3, 5003, 0.5, 0.25, p=0.1) == pytest.approx(gt.se0(8.3, 5003, 0.5, 0.25) * gt.biserial_factor(0.1))
    assert math.isnan(gt.se0(2.0, 100, -0.1, -0.2)) and math.isnan(gt.se0(2.0, 100, 0.0, 0.5))
    assert math.isnan(gt.se0(2.0, 3, 0.5, 0.5))
    np.testing.assert_allclose(gt.se0(np.array([1.0, 4.0]), 103, 0.5, 0.5), [0.2, 0.4])


def test_projection_constants_and_closed_forms():
    # the normal quantiles are computed; they round to the figures that the key prints
    assert round(gt.z_q(0.05), 3) == 2.128 and round(gt.z_mde(0.05), 2) == 3.24
    assert round(gt._PHI_INV_HALF_POWER, 3) == 0.674
    assert gt.z_q() == stats.norm.ppf(1 - 0.05 / 3)
    assert gt.z_mde() == pytest.approx(stats.norm.ppf(1 - 0.05 / 6) + stats.norm.ppf(0.80), rel=1e-14)
    a = math.atanh(0.2)
    for se in (0.02, 0.05, 0.08, 0.2):
        # P(-a + z_q SE < Z SE < a - z_q SE) for a standard normal Z, 0 when the region is empty
        want = max(0.0, stats.norm.cdf(a / se - gt.z_q()) - stats.norm.cdf(-(a / se - gt.z_q())))
        assert gt.tost_power(se) == pytest.approx(want, abs=1e-14)
        assert gt.mde(se) == pytest.approx(math.tanh(gt.z_mde() * se))
    assert gt.tost_power(0.2) == 0.0 and gt.tost_power(1e-4) == pytest.approx(1.0)
    assert math.isnan(gt.tost_power(math.nan)) and math.isnan(gt.tost_power(0.0))
    assert gt.tost_power(a / (gt.z_q() + stats.norm.ppf(0.75))) == pytest.approx(0.5, abs=1e-12)
    np.testing.assert_allclose(gt.tost_power(np.array([0.02, 0.2]), delta=0.3),
                               [2 * stats.norm.cdf(math.atanh(0.3) / 0.02 - gt.z_q()) - 1, 0.0])
    # the needed n and the needed reliability product put the projected power at 0.5
    for k, p, deff, rx, ry in ((1.2, None, 8.3, 0.4, 0.3), (1.5, 0.1, 12.0, 0.6, 0.55)):
        f = 1.0 if p is None else gt.biserial_factor(p)
        n_need = gt.needed_n(k, f, deff, rx, ry)
        assert gt.tost_power(k * gt.se0(deff, n_need, rx, ry, p)) == pytest.approx(0.5, abs=1e-10)
        prod = gt.needed_rel_product(k, f, deff, 4000.0)
        assert gt.tost_power(k * gt.se0(deff, 4000.0, prod, 1.0, p)) == pytest.approx(0.5, abs=1e-10)
        assert n_need - 3 == pytest.approx(k * k * f * f * deff * (gt.z_q() + stats.norm.ppf(0.75)) ** 2
                                           / (rx * ry * a * a))
    assert math.isnan(gt.needed_n(1.0, 1.0, 2.0, 0.0, 0.5)) and math.isnan(gt.needed_rel_product(1.0, 1.0, 2.0, 3.0))


APP = dict(floor=0.25, kappa=1.1, kappa_m=1.2, m_assessable=True, m_pi_min=0.05)
REL = {"C": 0.6, "L": 0.5, "M": 0.7}
N_XY = {"CL": 5000.0, "CM": 5200.0, "LM": 5100.0}
DEFF = {"CL": 2.0, "CM": 1.5, "LM": 1.2}


def _gate(n_e4=6000, rel=None, p_m=0.3, n_xy=None, deff=None, **app):
    return gt.gate_outcome(n_e4, REL if rel is None else rel, p_m, N_XY if n_xy is None else n_xy,
                           DEFF if deff is None else deff, **{**APP, **app})


def test_gate_outcome_cases():
    row = _gate()
    assert tuple(row) == gt.GATE_COLUMNS
    assert row["outcome"] == "pass" and row["n_e4"] == 6000 and row["pair_assessable"] is True
    assert (row["fail_a"], row["fail_b"], row["fail_c"]) == (False, False, False)
    # needed_pair: the smallest needed n among the pilot-assessable pairs, with its two needed values
    f = gt.biserial_factor(0.3)
    need = {"CL": gt.needed_n(1.1, 1.0, 2.0, 0.6, 0.5), "CM": gt.needed_n(1.2, f, 1.5, 0.6, 0.7),
            "LM": gt.needed_n(1.2, f, 1.2, 0.5, 0.7)}
    assert row["needed_pair"] == min(need, key=need.get) == "CL" and row["needed_n"] == need["CL"]
    assert row["needed_rel_prod"] == gt.needed_rel_product(1.1, 1.0, 2.0, 5000.0)
    proj = gt.pair_projections(REL, 0.3, N_XY, DEFF, 1.1, 1.2)
    assert proj["CM"]["se_z"] == pytest.approx(1.2 * gt.se0(1.5, 5200.0, 0.6, 0.7, 0.3))
    assert proj["CL"]["power"] == gt.tost_power(1.1 * gt.se0(2.0, 5000.0, 0.6, 0.5)) > 0.5
    # the needed pair is the one with the smallest needed n, not the first pair
    row = _gate(deff={"CL": 30.0, "CM": 1.5, "LM": 1.2})
    need["CL"] = gt.needed_n(1.1, 1.0, 30.0, 0.6, 0.5)
    assert row["needed_pair"] == min(need, key=need.get) == "LM" and row["needed_n"] == need["LM"]
    assert row["needed_rel_prod"] == gt.needed_rel_product(1.2, f, 1.2, 5100.0)
    # no application, not evaluated: nothing else is filled, the pilot is not read
    assert gt.gate_outcome(199, **APP)["outcome"] == "no_application"
    assert _gate(n_e4=200, floor="none")["outcome"] == "not_evaluated"
    row = _gate(kappa="none")
    assert row["outcome"] == "not_evaluated" and row["pair_assessable"] is False and row["needed_pair"] == "none"
    assert math.isnan(row["needed_n"]) and math.isnan(row["needed_rel_prod"])
    assert gt.gate_outcome(300, floor=None, kappa=1.1, kappa_m=1.2, m_assessable=True,
                           m_pi_min=0.05)["outcome"] == "not_evaluated"
    with pytest.raises(ValueError):
        gt.gate_outcome(300, **APP)
    # (a): 499 edges fail, 500 pass
    assert _gate(n_e4=500)["outcome"] == "pass"
    row = _gate(n_e4=499)
    assert (row["outcome"], row["fail_a"], row["fail_b"], row["fail_c"]) == ("fail", True, False, False)
    assert row["needed_pair"] == "CL"                          # still recorded: a pair is pilot-assessable
    # (b): two properties below the floor fail (and then no pair is assessable, so (c) fails too)
    row = _gate(rel={"C": 0.2, "L": 0.24, "M": 0.7})
    assert (row["outcome"], row["fail_b"], row["fail_c"], row["pair_assessable"]) == ("fail", True, True, False)
    assert row["needed_pair"] == "none" and math.isnan(row["needed_n"])
    row = _gate(rel={"C": 0.2, "L": 0.5, "M": 0.7})            # one below: (b) holds, (L, M) carries the gate
    assert row["outcome"] == "pass" and row["needed_pair"] == "LM"
    assert _gate(rel={"C": 0.25, "L": 0.25, "M": 0.5})["fail_b"] is False     # at the bounds: not below
    # (c): low power
    row = _gate(deff={"CL": 400.0, "CM": 400.0, "LM": 400.0})
    assert (row["outcome"], row["fail_a"], row["fail_b"], row["fail_c"]) == ("fail", False, False, True)
    assert row["pair_assessable"] is True and row["needed_pair"] == "CL"
    assert row["needed_n"] > 5000 and row["needed_rel_prod"] > 0.6 * 0.5


def test_gate_conditions_of_the_binary_property():
    below = gt.below_floor(REL, 0.1, 0.25, 1.4, True, 0.05)
    assert below == {"C": False, "L": False, "M": False}
    assert _gate(p_m=0.1)["outcome"] == "pass"
    for kwargs in (dict(m_assessable=False), dict(kappa_m="none"), dict(m_pi_min=0.25), dict(m_pi_min="none"),
                   dict(rel={"C": 0.6, "L": 0.5, "M": 0.49})):
        row = _gate(p_m=0.1, **kwargs)
        assert row["outcome"] == "pass" and row["needed_pair"] == "CL"         # (C, L) alone carries the gate
        rel = kwargs.pop("rel", REL)
        app = {**APP, **kwargs}
        b = gt.below_floor(rel, 0.1, app["floor"], app["kappa_m"], app["m_assessable"], app["m_pi_min"])
        assert b["M"] is True
        assert gt.pairs_assessable(rel, b, 0.25) == {"CL": True, "CM": False, "LM": False}
    assert gt.below_floor(REL, 0.96, 0.25, 1.4, True, 0.05)["M"] is True       # min(p, 1 - p) = 0.04 < 0.05
    assert gt.below_floor(REL, 0.95, 0.25, 1.4, True, 0.05)["M"] is False
    assert gt.below_floor({"C": math.nan, "L": 0.5, "M": 0.6}, 0.1, 0.25, 1.4, True, 0.05)["C"] is True
    assert gt.below_floor({"C": 0.6, "L": 0.5, "M": 0.7}, 0.1, 0.80, 1.4, True, 0.05)["M"] is True   # floor > 0.50
    # the other property of a pair with M needs rel^ >= max(floor, 0.25)
    rel = {"C": 0.2, "L": 0.5, "M": 0.7}
    b = gt.below_floor(rel, 0.1, 0.10, 1.4, True, 0.05)
    assert b == {"C": False, "L": False, "M": False}
    assert gt.pairs_assessable(rel, b, 0.10) == {"CL": True, "CM": False, "LM": True}
    # with kappa_m 'none' the projection of the pairs with M is NaN
    proj = gt.pair_projections(REL, 0.1, N_XY, DEFF, 1.1, "none")
    assert math.isnan(proj["CM"]["power"]) and math.isnan(proj["LM"]["mde"]) and proj["CL"]["power"] > 0


def test_gate_rows_satisfy_the_joint_constraints_of_the_key():
    rng = np.random.default_rng(9)
    seen = set()

    def pick(*options):
        return options[int(rng.integers(len(options)))]

    for _ in range(3000):
        rel = {x: pick(0.05, 0.2, 0.3, 0.55, 0.9) for x in "CLM"}
        row = gt.gate_outcome(
            pick(150, 300, 499, 500, 4000), rel, pick(0.03, 0.1, 0.4), {p: pick(300.0, 3000.0) for p in gt.PAIRS},
            {p: pick(1.0, 8.0, 60.0) for p in gt.PAIRS}, floor=pick("none", 0.10, 0.10, 0.25, 0.25, 0.50, 0.80),
            kappa=pick("none", 1.1, 1.1, 1.1), kappa_m=pick("none", 1.3), m_assessable=pick(True, True, False),
            m_pi_min=pick("none", 0.05, 0.25))
        out = row["outcome"]
        seen.add(out)
        assert out in ("pass", "fail", "no_application", "not_evaluated")
        assert out == "fail" or not (row["fail_a"] or row["fail_b"] or row["fail_c"])
        assert out not in ("no_application", "not_evaluated") or not row["pair_assessable"]
        assert out != "pass" or row["pair_assessable"]
        assert not (out == "fail" and not row["pair_assessable"]) or row["fail_c"]
        assert (row["needed_pair"] == "none") == (not row["pair_assessable"])
        assert math.isnan(row["needed_n"]) == (row["needed_pair"] == "none")
        assert out != "fail" or (row["fail_a"] or row["fail_b"] or row["fail_c"])
    assert seen == {"pass", "fail", "no_application", "not_evaluated"}
