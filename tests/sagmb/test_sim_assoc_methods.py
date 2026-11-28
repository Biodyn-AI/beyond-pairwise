"""Tests of ``sagmb.sim.assoc.methods``: every method against a slow computation written here on small arrays.

Rank transforms by ``scipy.stats.rankdata``, correlations by ``numpy.corrcoef`` and ``numpy.cov(aweights=...)`` in
loops over splits and weight draws, N1 by ``scipy.stats.spearmanr``, the partial hooks by ``numpy.linalg.lstsq``;
one sanity test on a simulated additive-error model on a small random bipartite graph.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats
from scipy.special import ndtri

from sagmb.assoc import decision as dc
from sagmb.assoc import estimator as est
from sagmb.assoc import gate
from sagmb.assoc import partial as pt
from sagmb.sim.assoc import design
from sagmb.sim.assoc import methods as M


def _graph(rng, n=240, n_t=20, n_g=60):
    tf, tg = rng.integers(0, n_t, n), rng.integers(0, n_g, n)
    return tf, tg, n_t, n_g, gate.nodes(tf, tg, n_t, n_g)


def _rin(col):
    """Rank-inverse-normal scores of one column by scipy (average ranks over the defined entries)."""
    out = np.full(col.shape, np.nan)
    ok = ~np.isnan(col)
    out[ok] = ndtri((stats.rankdata(col[ok]) - 0.5) / ok.sum())
    return out


def _rin2(a):
    return np.column_stack([_rin(a[:, j]) for j in range(a.shape[1])])


def _corr(u, v, w=None):
    ok = ~(np.isnan(u) | np.isnan(v))
    if w is None:
        return float(np.corrcoef(u[ok], v[ok])[0, 1])
    c = np.cov(u[ok], v[ok], aweights=w[ok])
    return float(c[0, 1] / math.sqrt(c[0, 0] * c[1, 1]))


def _zmean(values):
    return math.tanh(float(np.mean(np.arctanh(np.clip(values, -0.999, 0.999)))))


def _slow_estimate(tx1, tx2, ty1, ty2, w=None):
    """rel_x, rel_y, r^x, rhohat (clipped), per-split arrays: loops over the splits."""
    R = tx1.shape[1]
    rx = [_corr(tx1[:, r], tx2[:, r], w) for r in range(R)]
    ry = [_corr(ty1[:, r], ty2[:, r], w) for r in range(R)]
    rc = [0.5 * (_corr(tx1[:, r], ty2[:, r], w) + _corr(tx2[:, r], ty1[:, r], w)) for r in range(R)]
    rel_x, rel_y, r_cross = _zmean(rx), _zmean(ry), _zmean(rc)
    rho = r_cross / math.sqrt(rel_x * rel_y) if rel_x > 0 and rel_y > 0 else math.nan
    return rel_x, rel_y, r_cross, rho, np.array(rx), np.array(ry), np.array(rc)


def _scores(rng, n, R, rho=0.4, noise=1.0, missing=0.0):
    t = rng.standard_normal((n, 2)) @ np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]])).T
    out = [t[:, [j]] + noise * rng.standard_normal((n, R)) for j in (0, 0, 1, 1)]
    if missing:
        out[0][rng.random((n, R)) < missing] = np.nan
        out[3][rng.random((n, R)) < missing] = np.nan
    return out


def _plain(*rows):
    """Every value of a row is a plain float, int, str or None of the kind its field declares."""
    for r in rows:
        for field, value in r.items():
            if field in M.FLOAT_FIELDS:
                assert type(value) is float, field
            elif field in M.FLAG_FIELDS:
                assert value is None or (type(value) is int and value in (0, 1)), field
            elif field in M.COUNT_FIELDS:
                assert value is None or type(value) is int, field
            else:
                assert field == "status" and value in M.STATUSES
    return True


def test_field_names():
    assert set(M.FIELDS) == set(design.METHODS)
    companion = ("status", "truth", "rhohat", "z_hat", "clipped", "rel_x", "rel_y", "rel_x_unres", "rel_y_unres", "B",
                 "n_relstar_x", "n_relstar_y", "n_relstar_any", "covered", "eq_claim", "eq_claim_a3", "se_boot",
                 "se_0", "deff", "p_half")
    for method in design.BOOT_METHODS:
        assert set(companion) <= set(M.FIELDS[method]) and len(set(M.FIELDS[method])) == len(M.FIELDS[method])
    assert M.FIELDS["P-RIN"] == M.FIELDS["P-partial-full"] == M.POINT_FIELDS
    kinds = [M.FLOAT_FIELDS, M.FLAG_FIELDS, M.COUNT_FIELDS, M.TEXT_FIELDS]
    assert sum(len(k) for k in kinds) == len(M.ALL_FIELDS) == len(frozenset().union(*kinds))
    r = M.row("P", {"status": "ok", "rhohat": 0.1, "other": 5}, {"B": 500}, covered=1)
    assert tuple(r) == M.FIELDS["P"] and r["rhohat"] == 0.1 and r["B"] == 500 and r["covered"] == 1
    assert math.isnan(r["se_boot"]) and r["eq_claim"] is None and r["n_relstar_any"] is None
    with pytest.raises(KeyError):
        M.row("N1", {"status": "ok"}, se_boot=0.1)
    with pytest.raises(KeyError):
        M.row("N1", {"rhohat": 0.1})
    assert M.STATUSES == ("ok", "no finite rhohat", "failed tetrachoric or biserial fit", "failed split")


@pytest.mark.parametrize("missing", [0.0, 0.08])
def test_point_against_loops_over_the_splits(missing):
    rng = np.random.default_rng(1)
    tf, tg, n_t, n_g, nd = _graph(rng)
    x1, x2, y1, y2 = _scores(rng, 240, 6, missing=missing)
    p = M.point(x1, x2, y1, y2, nd, truth=0.4)
    t = [_rin2(a) for a in (x1, x2, y1, y2)]
    for got, want in zip(p.scores, t):
        np.testing.assert_allclose(got, want, rtol=1e-12, equal_nan=True)
    rel_x, rel_y, r_cross, rho, rx, ry, rc = _slow_estimate(*t)
    row = p.row
    assert tuple(row) == M.POINT_FIELDS and row["status"] == "ok" and row["truth"] == 0.4
    assert row["rel_x"] == pytest.approx(rel_x, rel=1e-10) and row["rel_y"] == pytest.approx(rel_y, rel=1e-10)
    assert row["r_cross"] == pytest.approx(r_cross, rel=1e-10) and row["rhohat"] == pytest.approx(rho, rel=1e-10)
    assert row["z_hat"] == pytest.approx(math.atanh(rho), rel=1e-10) and row["clipped"] == 0
    assert (row["n_rel_x"], row["n_rel_y"], row["n_cross"]) == (6, 6, 6) and math.isnan(row["p_half"])
    assert math.isnan(row["rel_x_unres"]) and math.isnan(row["rel_y_unres"])
    # missing shares: an edge is missing in a split when a half lacks the score
    assert row["miss_x"] == pytest.approx(np.mean(np.isnan(x1) | np.isnan(x2)))
    assert row["miss_y"] == pytest.approx(np.mean(np.isnan(y1) | np.isnan(y2)))
    # pilot quantities and SE^0 = sqrt(deff / (n - 3)) / sqrt(rel_x rel_y)
    pilot = gate.pilot_pair(*t, nd)
    assert row["n_xy"] == pilot.n and row["deff"] == pytest.approx(pilot.deff, rel=1e-12)
    assert (row["icc_x_t"], row["icc_x_g"], row["icc_y_t"], row["icc_y_g"]) == pytest.approx(
        (pilot.icc_x_t, pilot.icc_x_g, pilot.icc_y_t, pilot.icc_y_g), rel=1e-10)
    assert row["se_0"] == pytest.approx(math.sqrt(pilot.deff / (pilot.n - 3)) / math.sqrt(rel_x * rel_y), rel=1e-10)
    assert (row["n_xy"] < 240) == bool(missing)
    # P-split: the per-split ratio averaged on z
    ratio = rc / np.sqrt(rx * ry)
    assert p.psplit["rhohat"] == pytest.approx(_zmean(ratio), rel=1e-10) and p.psplit["status"] == "ok"
    assert (p.psplit["n_used"], p.psplit["n_dropped"]) == (6, 0) and tuple(p.psplit) == M.PSPLIT_FIELDS
    assert p.psplit["z_hat"] == pytest.approx(math.atanh(p.psplit["rhohat"]))
    # the same from scores transformed beforehand
    assert _plain(row, p.psplit)
    q = M.point_from_scores(*M.transform(x1, x2), *M.transform(y1, y2), nd, 0.4)
    assert {k: v for k, v in q.row.items() if v == v} == {k: v for k, v in row.items() if v == v}


def test_point_latent_and_rin_of_a_zero_inflated_score():
    rng = np.random.default_rng(2)
    tf, tg, n_t, n_g, nd = _graph(rng, n=400)
    x1, x2, y1, y2 = _scores(rng, 400, 5, rho=0.5, noise=0.6)
    yo1, yo2 = np.maximum(y1 - 0.8, 0.0), np.maximum(y2 - 0.8, 0.0)          # observed: zero for most edges
    lat = M.point(x1, x2, yo1, yo2, nd, 0.5, binary_y=True)
    m1, m2 = (yo1 > 0).astype(float), (yo2 > 0).astype(float)
    np.testing.assert_array_equal(lat.scores[2], m1)
    tx1, tx2 = _rin2(x1), _rin2(x2)
    rel_m = _zmean([est.tetrachoric(m1[:, r], m2[:, r])[0] for r in range(5)])
    r_cross = _zmean([0.5 * (est.biserial(tx1[:, r], m2[:, r]) + est.biserial(tx2[:, r], m1[:, r]))
                      for r in range(5)])
    rel_x = _zmean([_corr(tx1[:, r], tx2[:, r]) for r in range(5)])
    row = lat.row
    assert row["rel_y"] == pytest.approx(rel_m, rel=1e-9) and row["rel_x"] == pytest.approx(rel_x, rel=1e-10)
    assert row["rhohat"] == pytest.approx(r_cross / math.sqrt(rel_x * rel_m), rel=1e-9)
    p_half = float(np.mean([m.mean(axis=0) for m in (m1, m2)]))
    assert row["p_half"] == pytest.approx(p_half) and 0.1 < p_half < 0.4
    f = math.sqrt(p_half * (1 - p_half)) / stats.norm.pdf(stats.norm.ppf(p_half))
    assert row["se_0"] == pytest.approx(math.sqrt(row["deff"] / (400 - 3)) / math.sqrt(rel_x * rel_m) * f, rel=1e-9)
    assert lat.binary_y and not lat.binary_x and lat.psplit["status"] == "ok" and _plain(row, lat.psplit)
    # P-RIN: the observed score as a continuous property, average ranks for the ties at zero
    prin = M.point(x1, x2, yo1, yo2, nd, 0.5)
    np.testing.assert_allclose(prin.scores[2], _rin2(yo1), rtol=1e-12)
    want = _slow_estimate(tx1, tx2, _rin2(yo1), _rin2(yo2))
    assert prin.row["rhohat"] == pytest.approx(want[3], rel=1e-10) and math.isnan(prin.row["p_half"])
    assert abs(prin.row["rhohat"] - row["rhohat"]) > 1e-3


def test_status_of_the_point_part():
    rng = np.random.default_rng(3)
    tf, tg, n_t, n_g, nd = _graph(rng)
    x1, x2, y1, y2 = _scores(rng, 240, 4)
    neg = M.point(x1, -x1 + 0.1 * rng.standard_normal(x1.shape), y1, y2, nd)          # rel^_X < 0
    assert neg.row["status"] == "ok" and neg.row["rel_x"] < 0 and math.isnan(neg.row["rhohat"])
    assert math.isnan(neg.row["z_hat"]) and math.isnan(neg.row["se_0"]) and neg.row["clipped"] == 0
    assert neg.psplit["status"] == "no finite rhohat" and neg.psplit["n_dropped"] == 4 and neg.psplit["n_used"] == 0
    none = M.point(x1, x2, np.zeros_like(y1), np.zeros_like(y2), nd, binary_y=True)   # prevalence 0 in every half
    assert none.row["status"] == "no finite rhohat" and math.isnan(none.row["rel_y"]) and none.row["n_rel_y"] == 0
    assert none.row["p_half"] == 0.0
    yo1, yo2 = (y1 > 0.5).astype(float), (y2 > 0.5).astype(float)
    fail = M.point(x1, x2, yo1, yo2, nd, binary_y=True, max_iter=1)                   # the fit cannot converge
    assert fail.block.failed[0] and fail.row["status"] == "failed tetrachoric or biserial fit" == fail.psplit["status"]
    assert M.point(x1, x2, yo1, yo2, nd, binary_y=True).row["status"] == "ok"
    big = M.point(x1, x2, x1, x2, nd)                                                 # the same property twice
    assert big.row["clipped"] == 1 and big.row["rhohat"] == 0.999


def _block(rel_x, rel_y, z):
    b = len(z)
    return est.PairBlock(np.asarray(rel_x), np.asarray(rel_y), np.tanh(z), np.tanh(z), np.zeros(b, bool),
                         np.asarray(z), np.full(b, 2), np.full(b, 2), np.full(b, 2), np.zeros(b, bool), None)


def test_boot_part_against_counting():
    rng = np.random.default_rng(4)
    B = 500
    z = 0.12 + 0.06 * rng.standard_normal(B)
    rel_x, rel_y = 0.3 + 0.2 * rng.standard_normal(B), 0.5 + 0.2 * rng.standard_normal(B)
    rel_y[:3] = np.nan
    z[:3] = np.nan                                             # a rel* that is not defined: no z*
    z[(rel_x <= 0) | (rel_y <= 0)] = np.nan
    truth = 0.15
    b = M.boot(_block(rel_x, rel_y, z), truth)
    bad_x, bad_y = rel_x <= 0, rel_y <= 0
    keep = ~(bad_x | bad_y) & ~np.isnan(z)
    s = np.sort(z[keep])
    n = s.size
    k, k2 = (n + 1) // 20, (n + 1) // 40
    row = b.row
    assert tuple(row) == M.BOOT_FIELDS and row["B"] == 500 and row["B_kept"] == n < 480
    assert (row["n_relstar_x"], row["n_relstar_y"]) == (int(bad_x.sum()), int(bad_y.sum()))
    assert row["n_relstar_any"] == int((bad_x | bad_y).sum()) > 25 and row["n_star_undefined"] == 3
    np.testing.assert_array_equal(np.sort(b.z_kept), s)
    assert (row["z_lo90"], row["z_hi90"], row["z_lo95"], row["z_hi95"]) == (s[k - 1], s[n - k], s[k2 - 1], s[n - k2])
    assert row["se_boot"] == pytest.approx((s[n - k] - s[k - 1]) / 3.29)
    assert row["covered"] == int(s[k2 - 1] <= math.atanh(truth) <= s[n - k2]) == 1
    p_a = min(1.0, 2 * (1 + min((s <= 0).sum(), (s >= 0).sum())) / (n + 1))
    assert row["p_assoc"] == p_a and row["assoc_claim"] == int(p_a <= 0.05)
    for delta, tag in ((0.1, "p_eq_01"), (0.2, "p_eq_02"), (0.3, "p_eq_03")):
        a = math.atanh(delta)
        assert row[tag] == (1 + max((s <= -a).sum(), (s >= a).sum())) / (n + 1)
    assert (row["eq_claim_01"], row["eq_claim"], row["eq_claim_03"]) == \
        (int(row["p_eq_01"] <= 0.05), int(row["p_eq_02"] <= 0.05), int(row["p_eq_03"] <= 0.05)) == (0, 0, 1)
    assert row["eq_claim_a3"] == int(row["p_eq_02"] <= 0.05 / 3) == 0
    assert row["rel_star_x"] == pytest.approx(rel_x[keep].mean()) and row["rel_star_y"] == pytest.approx(
        rel_y[keep].mean())
    # a tight sample around 0.1: equivalent at alpha and at alpha / 3, and associated
    tight = M.boot(_block(np.full(B, 0.5), np.full(B, 0.5), 0.1 + 0.01 * rng.standard_normal(B)), 0.5).row
    assert (tight["eq_claim"], tight["eq_claim_a3"], tight["assoc_claim"], tight["covered"]) == (1, 1, 1, 0)
    assert tight["B_kept"] == 500 and tight["n_relstar_any"] == 0
    # too few kept values for an interval: no coverage statement, no claim; no truth: no coverage statement
    few = M.boot(_block(np.r_[np.full(30, 0.5), np.full(470, -0.1)], np.full(B, 0.5), z), 0.1).row
    assert few["B_kept"] <= 30 and math.isnan(few["z_lo95"]) and few["covered"] is None and few["assoc_claim"] == 0
    assert few["n_relstar_x"] == 470 and M.boot(_block(rel_x, rel_y, z)).row["covered"] is None
    full = M.row("P", {"status": "ok", "truth": truth}, row)
    assert full["B_kept"] == n and math.isnan(full["rhohat"]) and _plain(row, tight, few, full)
    # the replicates may come in blocks
    parts = [_block(rel_x[i:i + 200], rel_y[i:i + 200], z[i:i + 200]) for i in (0, 200, 400)]
    joined = M.boot(parts, truth)
    assert {k: v for k, v in joined.row.items() if v == v} == {k: v for k, v in row.items() if v == v}
    np.testing.assert_array_equal(joined.z_kept, b.z_kept)


def test_boot_and_the_library_exclusions_agree_on_random_blocks():
    """The exclusion rule of ``assoc.bootstrap`` has two implementations, ``methods.boot`` (the rows) and
    ``bootstrap.exclusions`` (the library): counts, the kept replicates and B' must agree."""
    from sagmb.assoc import bootstrap as BT

    rng = np.random.default_rng(14)
    for trial in range(40):
        B = int(rng.integers(20, 600))
        rel_x = rng.normal(0.15 * (trial % 4), 0.25, B)
        rel_y = rng.normal(0.1, 0.3, B)
        z = rng.normal(0.1, 0.2, B)
        for a, share in ((rel_x, 0.05), (rel_y, 0.05), (z, 0.08)):     # rel* or rhohat* not defined
            a[rng.random(B) < share] = np.nan
        rel_x[rng.random(B) < 0.05] = 0.0                                # rel* = 0 exactly is excluded
        z[rng.random(B) < 0.03] = np.arctanh(0.999)                      # a clipped rhohat*
        z[((rel_x <= 0) | (rel_y <= 0)) & (rng.random(B) < 0.5)] = np.nan   # an excluded replicate with or without z*
        block = _block(rel_x, rel_y, z)
        ex, got = BT.exclusions(block), M.boot(block)
        row = got.row
        assert (row["n_relstar_x"], row["n_relstar_y"], row["n_relstar_any"]) == (
            ex.n_relstar_x, ex.n_relstar_y, ex.n_relstar_any)
        assert (row["B"], row["B_kept"], row["n_star_undefined"]) == (B, ex.n_kept, ex.n_undefined)
        np.testing.assert_array_equal(got.z_kept, z[ex.kept])
        # and the mean rel* over all B of the library is the form the rows report next to rel^
        all_x, all_y = BT.mean_relstar(block)
        assert all_x == pytest.approx(np.nanmean(rel_x), nan_ok=True) and all_y == pytest.approx(
            np.nanmean(rel_y), nan_ok=True)


def test_edge_weights_are_those_of_the_bootstrap_library():
    from sagmb.assoc import bootstrap as BT

    assert M.edge_weights is BT.edge_weights


def test_pig50_against_a_loop_over_the_weight_draws():
    rng = np.random.default_rng(5)
    tf, tg, n_t, n_g, nd = _graph(rng, n=180, n_t=15, n_g=40)
    x1, x2, y1, y2 = _scores(rng, 180, 4, rho=0.3, noise=1.5, missing=0.05)
    p = M.point(x1, x2, y1, y2, nd, 0.3)
    w_tf, w_tg = M.draw_pigeonhole(np.random.default_rng(50), n_t, n_g, 40)
    W = M.edge_weights(w_tf, w_tg, tf, tg)
    np.testing.assert_array_equal(W, w_tf[tf] * w_tg[tg])
    t = [_rin2(a) for a in (x1, x2, y1, y2)]
    z, n_bad = [], 0
    for b in range(40):
        rel_x, rel_y, r_cross, rho, *_ = _slow_estimate(*t, w=W[:, b])
        if rel_x <= 0 or rel_y <= 0:
            n_bad += 1
        else:
            z.append(math.atanh(max(-0.999, min(0.999, rho))))
    got = M.pig50(p, W, 0.3)
    np.testing.assert_allclose(got.z_kept, z, rtol=1e-8, atol=1e-10)
    assert got.row["B"] == 40 and got.row["B_kept"] == len(z) and got.row["n_relstar_any"] == n_bad
    s = np.sort(z)
    k = (len(z) + 1) // 20
    assert got.row["z_lo90"] == pytest.approx(s[k - 1]) and got.row["z_hi90"] == pytest.approx(s[len(z) - k])
    full = M.pig50_row(p, W, 0.3)
    assert tuple(full) == M.PIG50_FIELDS and full["rhohat"] == p.row["rhohat"] and full["status"] == "ok"
    assert full["se_boot"] == got.row["se_boot"] and full["truth"] == 0.3 and _plain(full)
    with pytest.raises(ValueError):
        M.edge_weights(w_tf, w_tg[:, :5], tf, tg)


def test_n1_n2_against_scipy():
    rng = np.random.default_rng(6)
    for n, rho, ties in ((300, 0.0, False), (300, 0.12, False), (500, 0.3, True), (60, 0.2, False)):
        x = rng.standard_normal(n)
        y = rho * x + math.sqrt(1 - rho * rho) * rng.standard_normal(n)
        if ties:
            y = np.maximum(y - 0.5, 0.0)
        x[:7] = np.nan
        y[5:11] = np.nan
        ok = ~(np.isnan(x) | np.isnan(y))
        r = float(stats.spearmanr(x[ok], y[ok])[0])
        z, se = math.atanh(r), math.sqrt(1.06 / (ok.sum() - 3))
        r1, r2 = M.n1_n2(x, y, truth=rho)
        assert tuple(r1) == M.N1_FIELDS and tuple(r2) == M.N2_FIELDS
        for rw in (r1, r2):
            assert rw["status"] == "ok" and rw["n_xy"] == ok.sum() == n - 11 and rw["truth"] == rho
            assert rw["rhohat"] == pytest.approx(r, abs=1e-12) and rw["z_hat"] == pytest.approx(z, abs=1e-12)
            assert rw["se_z"] == pytest.approx(se, rel=1e-12)
        p = 2 * stats.norm.sf(abs(z) / se)
        assert r1["p_assoc"] == pytest.approx(p, rel=1e-9) and r1["assoc_claim"] == int(p <= 0.05)
        assert r1["orthogonal"] == int(p > 0.05) == 1 - r1["assoc_claim"]
        assert (r1["z_lo95"], r1["z_hi95"]) == pytest.approx((z - 1.96 * se, z + 1.96 * se))
        assert r1["covered"] == int(abs(z - math.atanh(rho)) <= 1.96 * se)
        assert (r2["z_lo90"], r2["z_hi90"]) == pytest.approx((z - 1.645 * se, z + 1.645 * se))
        for delta, tag, level in ((0.1, "01", 0.05), (0.2, "02", 0.05), (0.3, "03", 0.05), (0.2, "a3", 0.05 / 3)):
            a, q = math.atanh(delta), stats.norm.ppf(1 - level)
            inside = (-a < z - q * se) and (z + q * se < a)                 # the TOST as an interval
            claim = r2["eq_claim" if tag == "02" else f"eq_claim_{tag}"]
            assert claim == int(inside)
            if tag != "a3":
                assert r2[f"p_eq_{tag}"] == pytest.approx(max(stats.norm.cdf((z - a) / se),
                                                              stats.norm.sf((z + a) / se)), rel=1e-9)
    r1, r2 = M.n1_n2(np.ones(20), rng.standard_normal(20))                  # a constant score: no statistic
    assert r1["status"] == "no finite rhohat" == r2["status"] and r1["orthogonal"] is None and r2["eq_claim"] is None
    assert math.isnan(r1["p_assoc"]) and r1["covered"] is None and _plain(r1, r2, *M.n1_n2(x, y, 0.1))
    assert M.n1_n2(np.arange(3.0), np.arange(3.0))[0]["status"] == "no finite rhohat"   # n - 3 = 0
    assert M.n1_n2(x, y)[0]["covered"] is None                              # no truth given


def test_n3_against_a_loop_over_the_reweightings():
    rng = np.random.default_rng(7)
    tf, tg, n_t, n_g, nd = _graph(rng, n=300, n_t=25, n_g=70)
    x = rng.standard_normal(300) + rng.standard_normal(n_t)[tf]
    y = 0.3 * x + rng.standard_normal(300)
    row = M.n3(x, y, tf, tg, n_t, n_g, np.random.default_rng(99), truth=0.2, B=60)
    # the draws: n_T TF indices per reweighting in one call, then n_G target indices, counted
    g = np.random.default_rng(99)
    i_tf, i_tg = g.integers(0, n_t, size=(60, n_t)), g.integers(0, n_g, size=(60, n_g))
    tx, ty = _rin(x), _rin(y)
    z_star = []
    for b in range(60):
        w = np.bincount(i_tf[b], minlength=n_t)[tf] * np.bincount(i_tg[b], minlength=n_g)[tg]
        z_star.append(math.atanh(_corr(tx, ty, w.astype(float))))
    se = float(np.std(z_star, ddof=1))
    r1 = M.n1_n2(x, y, 0.2)[0]
    assert tuple(row) == M.N3_FIELDS and (row["B"], row["B_kept"]) == (60, 60) and row["status"] == "ok"
    assert row["se_z"] == pytest.approx(se, rel=1e-9) and row["z_hat"] == r1["z_hat"] and row["rhohat"] == r1["rhohat"]
    z = row["z_hat"]
    assert (row["z_lo95"], row["z_hi95"]) == pytest.approx((z - 1.96 * se, z + 1.96 * se))
    assert row["covered"] == int(abs(z - math.atanh(0.2)) <= 1.96 * se)
    assert row["p_assoc"] == pytest.approx(2 * stats.norm.sf(abs(z) / se), rel=1e-9)
    a = math.atanh(0.3)
    assert row["p_eq_03"] == pytest.approx(max(stats.norm.cdf((z - a) / se), stats.norm.sf((z + a) / se)), rel=1e-9)
    assert row["eq_claim_03"] == int(row["p_eq_03"] <= 0.05) and row["eq_claim_a3"] == int(row["p_eq_02"] <= 0.05 / 3)
    assert se > r1["se_z"] and _plain(row)                     # the TF share of X widens the pigeonhole SE
    w_tf, w_tg = M.draw_pigeonhole(np.random.default_rng(99), n_t, n_g, 60)
    assert w_tf.shape == (n_t, 60) and w_tg.shape == (n_g, 60) and w_tf.dtype == np.int64
    assert np.all(w_tf.sum(axis=0) == n_t) and np.all(w_tg.sum(axis=0) == n_g)
    np.testing.assert_array_equal(w_tf[:, 3], np.bincount(i_tf[3], minlength=n_t))
    np.testing.assert_array_equal(w_tg[:, 59], np.bincount(i_tg[59], minlength=n_g))


def test_partial_hooks_against_lstsq():
    rng = np.random.default_rng(8)
    tf, tg, n_t, n_g, nd = _graph(rng, n=260, n_t=40, n_g=80)
    n, H = 260, 6
    cov = np.column_stack([rng.standard_normal(n_t)[tf], rng.uniform(size=n_t)[tf], rng.standard_normal(n_g)[tg],
                           rng.uniform(size=n_g)[tg], np.log1p(np.bincount(tf, minlength=n_t)[tf]),
                           np.log1p(np.bincount(tg, minlength=n_g)[tg])])
    q = cov[:, [0]] + rng.standard_normal((n, 1))
    g1, g2 = q + 0.3 * rng.standard_normal((n, H)), q + 0.3 * rng.standard_normal((n, H))
    x1, x2, y1, y2 = (a + 0.6 * q for a in _scores(rng, n, H, rho=0.3))
    W = (rng.poisson(1.0, size=(n, 3)) + 1).astype(float)      # one weight column for two adjacent splits

    def resid(y, g, w=None):
        out = np.empty_like(y)
        for h in range(H):
            X = pt.design(n, cov, g[:, h])
            s = np.ones(n) if w is None else np.sqrt(w[:, h // 2])
            out[:, h] = y[:, h] - X @ np.linalg.lstsq(X * s[:, None], y[:, h] * s, rcond=None)[0]
        return out

    want = [resid(x1, g1), resid(x2, g2), resid(y1, g1), resid(y2, g2)]
    for got, ref in zip(M.partial_scores(x1, x2, y1, y2, cov, g1, g2), want):
        np.testing.assert_allclose(got, ref, atol=1e-9)
    raw = M.point(x1, x2, y1, y2, nd, 0.3)
    half = M.partial_point(x1, x2, y1, y2, pt.fixed_basis(cov), g1, g2, nd, 0.3, unres=raw)
    ref = M.point(*want, nd, 0.3)
    for key in ("rhohat", "rel_x", "rel_y", "r_cross", "deff", "se_0"):
        assert half.row[key] == pytest.approx(ref.row[key], rel=1e-8)
    assert (half.row["rel_x_unres"], half.row["rel_y_unres"]) == (raw.row["rel_x"], raw.row["rel_y"])
    assert half.row["rel_x"] < raw.row["rel_x"] and tuple(half.row) == M.POINT_FIELDS    # the nuisance is removed
    # the full-data form: G^full = (G^(1) + G^(2)) / 2 of the split in both halves
    gf = M.full_covariate(g1, g2)
    np.testing.assert_allclose(gf, (g1 + g2) / 2)
    full = M.partial_point(x1, x2, y1, y2, cov, gf, gf, nd, 0.3)
    ref = M.point(resid(x1, gf), resid(x2, gf), resid(y1, gf), resid(y2, gf), nd, 0.3)
    assert full.row["rhohat"] == pytest.approx(ref.row["rhohat"], rel=1e-8) and math.isnan(full.row["rel_x_unres"])
    assert abs(full.row["rhohat"] - half.row["rhohat"]) > 1e-4
    # a block of bootstrap replicates: weighted residuals, unweighted transform, weighted estimator
    blk = M.partial_block(x1, x2, y1, y2, cov, g1, g2, W, splits_per_replicate=2)
    wres = [_rin2(a) for a in (resid(x1, g1, W), resid(x2, g2, W), resid(y1, g1, W), resid(y2, g2, W))]
    for b in range(3):
        cols = [a[:, 2 * b:2 * b + 2] for a in wres]
        rel_x, rel_y, r_cross, rho, *_ = _slow_estimate(*cols, w=W[:, b])
        assert blk.rel_x[b] == pytest.approx(rel_x, rel=1e-8) and blk.rhohat[b] == pytest.approx(rho, rel=1e-8)
    assert M.boot(blk, 0.3).row["B"] == 3


def test_mom_against_the_formula():
    rng = np.random.default_rng(9)
    n, R = 300, 8
    x1, x2, y1, y2 = _scores(rng, n, R, rho=0.5, noise=0.8)
    xf, yf = 0.5 * (x1[:, 0] + x2[:, 0]), 0.5 * (y1[:, 0] + y2[:, 0])
    dx, dy = x1 - x2, y1 - y2
    cov = np.cov(xf, yf)[0, 1] - np.mean(np.mean(dx * dy, axis=1) / 4)
    vx = np.var(xf, ddof=1) - np.mean(np.mean(dx * dx, axis=1) / 4)
    vy = np.var(yf, ddof=1) - np.mean(np.mean(dy * dy, axis=1) / 4)
    row = M.mom(xf, yf, x1, x2, y1, y2, truth=0.5)
    assert tuple(row) == M.MOM_FIELDS and row["status"] == "ok" and row["n_xy"] == n and row["clipped"] == 0
    assert row["rhohat"] == pytest.approx(cov / math.sqrt(vx * vy), rel=1e-10)
    assert row["z_hat"] == pytest.approx(math.atanh(row["rhohat"])) and row["cov"] == pytest.approx(cov)
    assert (row["var_x"], row["var_y"]) == pytest.approx((vx, vy)) and abs(row["rhohat"] - 0.5) < 0.2
    bad = M.mom(xf * 0.01, yf, x1, x2, y1, y2)                 # the error variance exceeds the variance: no value
    assert bad["status"] == "no finite rhohat" and math.isnan(bad["z_hat"]) and bad["clipped"] is None
    assert _plain(row, bad)


def test_sanity_on_an_additive_error_model():
    """Scores = a per-edge value with TF, target and edge parts, correlated 0.5 across two properties, plus donor
    errors; half-scores are means over 10 of 20 donors.  P recovers the correlation, N1 is attenuated."""
    rng = np.random.default_rng(10)
    n_t, n_g, n, D, R, rho = 60, 300, 900, 20, 50, 0.5
    tf, tg = rng.integers(0, n_t, n), rng.integers(0, n_g, n)
    nd = gate.nodes(tf, tg, n_t, n_g)
    L = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]])).T
    p_hat, n1_hat, split_hat, mom_hat, cover, se_ratio = [], [], [], [], [], []
    for _ in range(4):
        t = (math.sqrt(0.2) * (rng.standard_normal((n_t, 2)) @ L)[tf]
             + math.sqrt(0.1) * (rng.standard_normal((n_g, 2)) @ L)[tg]
             + math.sqrt(0.7) * rng.standard_normal((n, 2)) @ L)
        err = math.sqrt(20 / 3) * rng.standard_normal((2, n, D))             # half reliability 0.6, full 0.75
        V = np.zeros((D, R))
        for r in range(R):
            V[rng.permutation(D)[:D // 2], r] = 1.0
        half = [t[:, [j]] + err[j] @ (v / v.sum(axis=0)) for j in (0, 1) for v in (V, 1.0 - V)]
        full = [t[:, j] + err[j].mean(axis=1) for j in (0, 1)]
        p = M.point(*half, nd, rho)
        assert p.row["status"] == "ok" and 0.5 < p.row["rel_x"] < 0.7 and 0.5 < p.row["rel_y"] < 0.7
        p_hat.append(p.row["rhohat"])
        split_hat.append(p.psplit["rhohat"])
        n1_hat.append(M.n1_n2(*full, rho)[0]["rhohat"])
        mom_hat.append(M.mom(*full, *half, rho)["rhohat"])
        # a donor bootstrap with pigeonhole weights: 100 replicates of two splits each
        B = 100
        w_tf, w_tg = M.draw_pigeonhole(rng, n_t, n_g, B)
        cols = [[], [], [], []]
        for b in range(B):
            m = np.bincount(rng.integers(0, D, D), minlength=D).astype(float)
            for _s in range(2):
                h = np.zeros(D)
                h[rng.permutation(D)[:D // 2]] = 1.0
                for i, (j, v) in enumerate(((0, m * h), (0, m * (1 - h)), (1, m * h), (1, m * (1 - h)))):
                    cols[i].append(t[:, j] + err[j] @ (v / v.sum()))
        blk = est.evaluate_block(*(est.rin(np.column_stack(c)) for c in cols),
                                 weights=M.edge_weights(w_tf, w_tg, tf, tg), splits_per_replicate=2)
        bt = M.boot(blk, rho).row
        assert bt["B_kept"] == B and bt["z_lo95"] < p.row["z_hat"] < bt["z_hi95"] and bt["assoc_claim"] == 1
        assert bt["rel_star_x"] < p.row["rel_x"]               # the bootstrap reliabilities are attenuated
        cover.append(bt["covered"])
        se_ratio.append(bt["se_boot"] / p.row["se_0"])
    assert abs(np.mean(p_hat) - rho) < 0.08 and abs(np.mean(split_hat) - rho) < 0.08
    assert abs(np.mean(mom_hat) - rho) < 0.08
    assert 0.25 < np.mean(n1_hat) < 0.42 and np.mean(n1_hat) < np.mean(p_hat) - 0.08
    assert sum(cover) >= 3 and 0.6 < np.mean(se_ratio) < 4.0    # two splits per replicate: wider than SE^0
    assert dc.ALPHA == M.ALPHA == 0.05
