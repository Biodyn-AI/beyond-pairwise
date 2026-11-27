"""Tests of the association bootstrap (``sagmb.assoc.bootstrap``; keys ``assoc.bootstrap``, ``assoc.splits``
(bootstrap replicates), ``assoc.estimator``, ``sim.assoc_grid`` (one stream per replicate)).

* the five draws of a replicate against the same generator calls written out here, and the state in which the
  generator is handed back; the law of the pigeonhole weights;
* the splits of a block: copies of a donor in one half, the closing size counted in draws, the exact split rule
  row by row, the weight matrix of the halves and its column order;
* the whole run (blocks, weights, transforms, estimator, concatenation) against a loop written here that builds
  every replicate from scratch: draws by hand, splits by the exact rule, half-scores by sums over donors, the
  transform by ``scipy.stats.rankdata``, weighted Pearson correlations by ``numpy.cov(aweights=)``, the table of a
  0/1 property by counting, the biserial correlation by its definition; with missing scores;
* reproducibility: the same generators give the same result, the block size changes nothing, unit weights give
  the unweighted estimator on the same draws;
* the exclusion counts and the mean rel* against hand counts, and against the count of the decision module;
* a sanity check on a small bipartite graph with node effects and donor errors: the bootstrap SD of z* is of the
  order of the SD of z^ over a few datasets.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_assoc_bootstrap.py``
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtri
from scipy.stats import norm, rankdata

from sagmb.assoc import bootstrap as BT
from sagmb.assoc import decision
from sagmb.assoc import estimator as E
from sagmb.assoc import splits as SP
from sagmb.common import rng

BOTH = {"P": (BT.CONTINUOUS, BT.CONTINUOUS), "latent": (BT.CONTINUOUS, BT.BINARY)}


# ----------------------------------------------------------------------------
# A small case and its half-scores
# ----------------------------------------------------------------------------


def make_case(label: str, n_tf: int = 6, n_tg: int = 30, n: int = 120, donors: int = 8, terms: int = 3,
              noise: float = 1.0):
    """A bipartite graph in which every TF and target has an edge, state counts, donor weights, true values of two
    properties and donor errors (their size times ``noise``)."""
    gen = rng(label)
    tf = gen.permutation(np.concatenate([np.arange(n_tf), gen.integers(0, n_tf, n - n_tf)]))
    tg = np.concatenate([gen.integers(0, n_tg, n - n_tg), np.arange(n_tg)])
    counts = gen.integers(20, 400, (donors, terms))
    tx = gen.standard_normal(n)
    ex = noise * gen.standard_normal((n, donors))
    return SimpleNamespace(n=n, n_tf=n_tf, n_tg=n_tg, donors=donors, tf=tf, tg=tg, counts=counts,
                           w=counts.sum(axis=1) / counts.sum(), tx=tx,
                           ty=0.5 * tx + math.sqrt(0.75) * gen.standard_normal(n), ex=ex,
                           ey=0.4 * ex + noise * gen.standard_normal((n, donors)), cut=0.6, lost=np.arange(0, n, 9))


def half_scores(case, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """X and Y of the halves of V: the true value plus the weighted mean of the donor errors, copies counted.  X is
    missing on the edges ``case.lost`` in a half without donor 0."""
    share = V * case.w[:, None]
    share = share / share.sum(axis=0)
    x = case.tx[:, None] + case.ex @ share
    x[np.ix_(case.lost, V[0] == 0)] = np.nan
    return x, case.ty[:, None] + case.ey @ share


def scores_of(case, seen: list | None = None):
    """The ``scores`` function of a run: 'P' on (X, Y), 'latent' on (X, Y - cut) with Y as 1{Y > cut}."""
    def scores(block):
        if seen is not None:
            seen.append(block)
        x, y = half_scores(case, block.V)
        return {"P": (x, y), "latent": (x, y - case.cut)}
    return scores


def generators(label: str, n: int) -> list:
    return [rng(f"{label}.b{b:03d}") for b in range(n)]


def draws_by_hand(gen, case):
    """The five draws of a replicate, written out."""
    mult = np.bincount(gen.integers(0, case.donors, size=case.donors), minlength=case.donors)
    drawn = np.flatnonzero(mult > 0)
    order1 = gen.permutation(drawn)
    order2 = gen.permutation(drawn)
    w_tf = np.bincount(gen.integers(0, case.n_tf, size=case.n_tf), minlength=case.n_tf)
    w_tg = np.bincount(gen.integers(0, case.n_tg, size=case.n_tg), minlength=case.n_tg)
    return mult, (order1, order2), w_tf, w_tg


# ----------------------------------------------------------------------------
# The slow estimator of one replicate
# ----------------------------------------------------------------------------


def slow_half(case, truth, errors, members: dict) -> np.ndarray:
    """The half-score of every edge by sums over the donors of the half (donor -> multiplicity)."""
    out = np.empty(case.n)
    total = sum(m * case.w[j] for j, m in members.items())
    for e in range(case.n):
        out[e] = truth[e] + sum(m * case.w[j] * errors[e, j] for j, m in members.items()) / total
    return out


def slow_rin(x: np.ndarray) -> np.ndarray:
    out = np.full(x.shape, np.nan)
    ok = ~np.isnan(x)
    out[ok] = ndtri((rankdata(x[ok], method="average") - 0.5) / ok.sum())
    return out


def slow_corr(x, y, w) -> float:
    ok = ~(np.isnan(x) | np.isnan(y))
    if w[ok].sum() <= 0:
        return math.nan
    c = np.cov(x[ok], y[ok], aweights=w[ok], ddof=0)
    return c[0, 1] / math.sqrt(c[0, 0] * c[1, 1]) if c[0, 0] > 1e-13 and c[1, 1] > 1e-13 else math.nan


def slow_tetrachoric(m1, m2, w) -> float:
    table = [0.0, 0.0, 0.0, 0.0]
    for a, b, weight in zip(m1, m2, w):
        if not (math.isnan(a) or math.isnan(b)):
            table[(1 - int(a)) * 2 + (1 - int(b))] += weight                # (1, 1), (1, 0), (0, 1), (0, 0)
    return float(E.tetrachoric_table(*table)[0])


def slow_biserial(x, m, w) -> float:
    ok = ~(np.isnan(x) | np.isnan(m))
    if w[ok].sum() <= 0:
        return math.nan
    p = float(np.average(m[ok], weights=w[ok]))
    return slow_corr(x, m, w) * math.sqrt(p * (1 - p)) / norm.pdf(norm.ppf(p)) if 0 < p < 1 else math.nan


def slow_z_average(values) -> float:
    z = [math.atanh(min(max(v, -0.999), 0.999)) for v in values if not math.isnan(v)]
    return math.tanh(sum(z) / len(z)) if z else math.nan


def slow_replicate(case, gen, unit_weights: bool = False) -> dict:
    """One bootstrap replicate from scratch: draws, splits, half-scores, transforms, estimator; both variants."""
    mult, orders, w_tf, w_tg = draws_by_hand(gen, case)
    w = np.array([1.0 if unit_weights else float(w_tf[case.tf[e]] * w_tg[case.tg[e]]) for e in range(case.n)])
    halves = [SP.split_reference(order, case.counts, mult) for order in orders]
    per_split = {name: {"rel_x": [], "rel_y": [], "cross": []} for name in BOTH}
    for half in halves:
        x, y, m = [], [], []
        for h in (1, 2):
            members = {j: int(mult[j]) for j in range(case.donors) if half[j] == h}
            raw = slow_half(case, case.tx, case.ex, members)
            if 0 not in members:
                raw[case.lost] = np.nan
            x.append(slow_rin(raw))
            raw_y = slow_half(case, case.ty, case.ey, members)
            y.append(slow_rin(raw_y))
            m.append((raw_y - case.cut > 0).astype(float))
        rel_x = slow_corr(x[0], x[1], w)
        per_split["P"]["rel_x"].append(rel_x)
        per_split["P"]["rel_y"].append(slow_corr(y[0], y[1], w))
        per_split["P"]["cross"].append((slow_corr(x[0], y[1], w) + slow_corr(x[1], y[0], w)) / 2)
        per_split["latent"]["rel_x"].append(rel_x)
        per_split["latent"]["rel_y"].append(slow_tetrachoric(m[0], m[1], w))
        per_split["latent"]["cross"].append((slow_biserial(x[0], m[1], w) + slow_biserial(x[1], m[0], w)) / 2)
    out = {"mult": mult, "half": np.stack(halves, axis=1), "w_tf": w_tf, "w_tg": w_tg}
    for name, q in per_split.items():
        rel_x, rel_y, cross = (slow_z_average(q[k]) for k in ("rel_x", "rel_y", "cross"))
        rhohat, clipped = math.nan, False
        if rel_x > 0 and rel_y > 0 and not math.isnan(cross):
            raw = cross / math.sqrt(rel_x * rel_y)
            rhohat, clipped = min(max(raw, -0.999), 0.999), abs(raw) > 0.999
        out[name] = {"rel_x": rel_x, "rel_y": rel_y, "r_cross": cross, "rhohat": rhohat, "clipped": clipped,
                     "split_rel_y": q["rel_y"]}
    return out


def assert_same_result(a: BT.BootResult, b: BT.BootResult) -> None:
    for name in a.pairs:
        for field in E.PairBlock._fields[:-1]:
            np.testing.assert_array_equal(getattr(a.pairs[name], field), getattr(b.pairs[name], field), err_msg=field)
        for field in E.SplitQuantities._fields:
            np.testing.assert_array_equal(getattr(a.pairs[name].split, field), getattr(b.pairs[name].split, field))
    for field in ("w_tf", "w_tg", "mult", "half"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


# ----------------------------------------------------------------------------
# Draws
# ----------------------------------------------------------------------------


def test_the_five_draws_of_a_replicate_in_their_order():
    case = make_case("test.assoc_bootstrap.case")
    for b in range(5):
        gen, twin = rng(f"test.assoc_bootstrap.draw.{b}"), rng(f"test.assoc_bootstrap.draw.{b}")
        mult, orders, w_tf, w_tg = BT.draw_replicate(gen, case.donors, case.n_tf, case.n_tg)
        hand_mult, hand_orders, hand_tf, hand_tg = draws_by_hand(twin, case)
        np.testing.assert_array_equal(mult, hand_mult)
        for s in range(2):
            np.testing.assert_array_equal(orders[s, :len(hand_orders[s])], hand_orders[s])
            assert (orders[s, len(hand_orders[s]):] == -1).all()
        np.testing.assert_array_equal(w_tf, hand_tf)
        np.testing.assert_array_equal(w_tg, hand_tg)
        assert (mult.sum(), w_tf.sum(), w_tg.sum()) == (case.donors, case.n_tf, case.n_tg)
        assert gen.random() == twin.random()                     # handed back after exactly these draws
    # the weights of a unit over many draws: Multinomial(n; uniform) has mean 1 and variance 1 - 1/n
    gen = rng("test.assoc_bootstrap.pigeonhole")
    w = np.stack([BT.pigeonhole(gen, 30) for _ in range(3000)])
    assert (w.sum(axis=1) == 30).all() and w.var() == pytest.approx(1 - 1 / 30, abs=0.03)
    np.testing.assert_allclose(w.mean(axis=0), 1.0, atol=0.08)
    with pytest.raises(ValueError):
        BT.pigeonhole(gen, 0)


def test_a_block_of_draws_and_the_properties_of_its_splits():
    case = make_case("test.assoc_bootstrap.splits", donors=20, terms=5)
    nb = 150
    gens = generators("test.assoc_bootstrap.splits", nb)
    d = BT.draw_block(gens, case.counts, case.n_tf, case.n_tg)
    assert d.mult.shape == (20, nb) and d.half.shape == (20, nb, 2) and d.V.shape == (20, 4 * nb)
    assert d.w_tf.shape == (case.n_tf, nb) and d.w_tg.shape == (case.n_tg, nb)
    assert all(a is b for a, b in zip(d.generators, gens))
    rep, split, half = BT.columns(nb)
    np.testing.assert_array_equal(rep[:6], [0, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(split[:6], [0, 0, 1, 1, 0, 0])
    np.testing.assert_array_equal(half[:6], [0, 1, 0, 1, 0, 1])
    twins = generators("test.assoc_bootstrap.splits", nb)
    closing = SP.closing_size(20)
    past = 0
    for b in range(nb):
        mult, orders, w_tf, w_tg = draws_by_hand(twins[b], case)
        np.testing.assert_array_equal(d.mult[:, b], mult)
        np.testing.assert_array_equal(d.w_tf[:, b], w_tf)
        np.testing.assert_array_equal(d.w_tg[:, b], w_tg)
        assert gens[b].random() == twins[b].random()
        for s in range(2):
            h = d.half[:, b, s]
            np.testing.assert_array_equal(h, SP.split_reference(orders[s], case.counts, mult))     # the exact rule
            np.testing.assert_array_equal(h == 0, mult == 0)     # every drawn donor in one half, with its copies
            sizes = [int(mult[h == k].sum()) for k in (1, 2)]
            assert sum(sizes) == 20 and min(sizes) > 0
            for k in (1, 2):
                col = 4 * b + 2 * s + (k - 1)
                np.testing.assert_array_equal(d.V[:, col], np.where(h == k, mult, 0))
                # a half passes the closing size only with a donor whose copies carry it past
                if sizes[k - 1] > closing:
                    past += 1
                    assert (sizes[k - 1] - mult[(h == k) & (mult > 1)] < closing).any()
    assert past < nb                                             # most halves hold exactly the closing size
    assert (d.half[:, :, 0] != d.half[:, :, 1]).any()            # the two splits of a replicate differ
    w = BT.edge_weights(d.w_tf, d.w_tg, case.tf, case.tg)
    assert w.dtype == np.float64 and w.shape == (case.n, nb)
    for e in (0, 17, 119):
        np.testing.assert_array_equal(w[e], d.w_tf[case.tf[e]] * d.w_tg[case.tg[e]])


# ----------------------------------------------------------------------------
# The run
# ----------------------------------------------------------------------------


def test_run_against_replicates_built_from_scratch():
    case = make_case("test.assoc_bootstrap.case")
    nb = 7
    seen: list = []
    out = BT.run(generators("test.assoc_bootstrap.run", nb), scores_of(case, seen), BOTH, tf=case.tf, tg=case.tg,
                 counts=case.counts, block_size=3)
    assert [blk.first for blk in seen] == [0, 3, 6] and [blk.V.shape[1] for blk in seen] == [12, 12, 4]
    assert seen[0].weights.shape == (case.n, 3) and len(seen[2].generators) == 1
    slow = [slow_replicate(case, gen) for gen in generators("test.assoc_bootstrap.run", nb)]
    for field in ("mult", "half", "w_tf", "w_tg"):
        np.testing.assert_array_equal(getattr(out, field), np.stack([s[field] for s in slow], axis=1))
    for name in BOTH:
        block = out.pairs[name]
        assert block.rhohat.shape == (nb,) and block.split.rel_x.shape == (nb, 2)
        for field in ("rel_x", "rel_y", "r_cross", "rhohat"):
            np.testing.assert_allclose(getattr(block, field), [s[name][field] for s in slow], rtol=0, atol=1e-9,
                                       err_msg=f"{name} {field}")
        np.testing.assert_array_equal(block.clipped, [s[name]["clipped"] for s in slow])
        np.testing.assert_allclose(block.z, np.arctanh([s[name]["rhohat"] for s in slow]), rtol=0, atol=1e-8)
        np.testing.assert_allclose(block.split.rel_y, [s[name]["split_rel_y"] for s in slow], rtol=0, atol=1e-9)
        assert not block.failed.any()
    assert np.isnan(half_scores(case, seen[0].V)[0]).any()       # the case has missing scores
    # the donor-only form: the same draws, w_e = 1
    seen_unit: list = []
    unit = BT.run(generators("test.assoc_bootstrap.run", nb), scores_of(case, seen_unit), BOTH, tf=case.tf,
                  tg=case.tg, counts=case.counts, block_size=4, unit_weights=True)
    assert all(blk.weights is None for blk in seen_unit)
    slow = [slow_replicate(case, gen, unit_weights=True) for gen in generators("test.assoc_bootstrap.run", nb)]
    for field in ("mult", "half", "w_tf", "w_tg"):
        np.testing.assert_array_equal(getattr(unit, field), getattr(out, field))
    for name in BOTH:
        for field in ("rel_x", "rel_y", "r_cross", "rhohat"):
            np.testing.assert_allclose(getattr(unit.pairs[name], field), [s[name][field] for s in slow], rtol=0,
                                       atol=1e-9, err_msg=f"unit {name} {field}")
    assert not np.allclose(unit.pairs["P"].rel_x, out.pairs["P"].rel_x)


def test_same_generators_same_result_and_the_block_size_changes_nothing():
    case = make_case("test.assoc_bootstrap.case")
    nb = 11

    def result(block_size, timings=None):
        gens = generators("test.assoc_bootstrap.repro", nb)
        out = BT.run(gens, scores_of(case), BOTH, tf=case.tf, tg=case.tg, counts=case.counts, n_tf=case.n_tf,
                     n_tg=case.n_tg, block_size=block_size, timings=timings)
        return out, [g.random() for g in gens]
    timings = {"scores": 1.0}
    first, state = result(4, timings)
    assert set(timings) == set(BT.STAGES) and timings["scores"] > 1.0 and min(timings.values()) >= 0
    for block_size in (4, 1, 5, 100):
        again, again_state = result(block_size)
        assert_same_result(first, again)
        assert again_state == state                              # every generator is left in the same state
    other = BT.run(generators("test.assoc_bootstrap.other", nb), scores_of(case), BOTH, tf=case.tf, tg=case.tg,
                   counts=case.counts)
    assert not np.array_equal(other.mult, first.mult)


def test_transforms_shared_arrays_and_refused_inputs(monkeypatch):
    x = np.array([[0.3, -1.0], [0.0, np.nan], [-0.0, 2.5], [np.inf, -np.inf], [1e-300, 7.0]])
    np.testing.assert_array_equal(BT.transform(x, BT.BINARY), [[1, 0], [0, np.nan], [0, 1], [1, 0], [1, 1]])
    np.testing.assert_array_equal(BT.transform(x, BT.CONTINUOUS), E.rin(x))
    with pytest.raises(ValueError):
        BT.transform(x, "ordinal")
    case = make_case("test.assoc_bootstrap.case")
    d = BT.draw_block(generators("test.assoc_bootstrap.shared", 4), case.counts, case.n_tf, case.n_tg)
    w = BT.edge_weights(d.w_tf, d.w_tg, case.tf, case.tg)
    x, y = half_scores(case, d.V)
    calls = []
    plain = BT.transform
    monkeypatch.setattr(BT, "transform", lambda a, kind: calls.append(kind) or plain(a, kind))
    kinds = {"xy": BOTH["P"], "yx": BOTH["P"], "xm": BOTH["latent"]}
    out = BT.evaluate({"xy": (x, y), "yx": (y, x), "xm": (x, y)}, kinds, w)
    assert sorted(calls) == [BT.BINARY, BT.CONTINUOUS, BT.CONTINUOUS]          # x and y once each, y once as 0/1
    np.testing.assert_array_equal(out["xy"].rel_x, out["yx"].rel_y)
    np.testing.assert_allclose(out["xy"].rhohat, out["yx"].rhohat, rtol=0, atol=1e-13)
    rx, ry = E.rin(x), E.rin(y)
    direct = E.evaluate_block(rx[:, 0::2], rx[:, 1::2], ry[:, 0::2], ry[:, 1::2], weights=w, splits_per_replicate=2)
    np.testing.assert_array_equal(out["xy"].rhohat, direct.rhohat)
    joined = BT.concatenate([out["xy"], out["yx"]])
    assert joined.z.shape == (8,) and joined.split.r_cross.shape == (8, 2)
    np.testing.assert_array_equal(joined.rel_x[4:], out["yx"].rel_x)
    gens = generators("test.assoc_bootstrap.refused", 3)
    common = {"tf": case.tf, "tg": case.tg, "counts": case.counts}
    for bad_scores, bad_kinds in ((lambda blk: {"P": (x, y)}, {"P": BOTH["P"]}),                 # 16 columns, not 12
                                  (lambda blk: {"Q": half_scores(case, blk.V)}, {"P": BOTH["P"]}),
                                  (scores_of(case), {"P": (BT.CONTINUOUS, "ordinal"), "latent": BOTH["latent"]})):
        with pytest.raises(ValueError):
            BT.run(gens, bad_scores, bad_kinds, **common)
    for bad in ({"n_tf": case.n_tf - 1}, {"block_size": 0}, {"tf": case.tf[:-1]}):
        with pytest.raises(ValueError):
            BT.run(gens, scores_of(case), BOTH, **{**common, **bad})
    with pytest.raises(ValueError):
        BT.run([], scores_of(case), BOTH, **common)


# ----------------------------------------------------------------------------
# Exclusions
# ----------------------------------------------------------------------------


def test_exclusion_counts_and_mean_relstar():
    nan = np.nan
    rel_x = np.array([0.3, -0.1, 0.0, nan, 0.5, 0.2, 0.4, -0.3])
    rel_y = np.array([0.4, 0.3, 0.2, 0.1, -0.2, 0.3, 0.6, nan])
    z = np.array([0.1, nan, nan, nan, nan, -0.2, nan, nan])     # 3 and 6: no rel* <= 0 and no rhohat*
    empty = E.SplitQuantities(*(np.zeros((8, 2)),) * 4)
    block = E.PairBlock(rel_x, rel_y, z, np.tanh(z), np.zeros(8, bool), z, *(np.full(8, 2),) * 3, np.zeros(8, bool),
                        empty)
    ex = BT.exclusions(block)
    # rel*_X <= 0 in replicates 1, 2, 7; rel*_Y <= 0 in 4; a NaN rel* is not '<= 0' and is counted apart
    assert (ex.n_relstar_x, ex.n_relstar_y, ex.n_relstar_any, ex.n_undefined, ex.n_kept) == (3, 1, 4, 2, 2)
    np.testing.assert_array_equal(ex.kept, [True, False, False, False, False, True, False, False])
    assert ex.n_relstar_any + ex.n_undefined + ex.n_kept == 8
    assert ex.n_kept == decision.n_kept(block.z)                 # B' as the intervals count it
    mean_x, mean_y = BT.mean_relstar(block)
    assert mean_x == pytest.approx(np.mean([0.3, -0.1, 0.0, 0.5, 0.2, 0.4, -0.3]))
    assert mean_y == pytest.approx(np.mean([0.4, 0.3, 0.2, 0.1, -0.2, 0.3, 0.6]))
    assert BT.mean_relstar(block, ex.kept) == pytest.approx((0.25, 0.35))
    # on a run with large errors, where many rel* are not positive: a replicate is kept exactly when it has a z*
    case = make_case("test.assoc_bootstrap.noisy", noise=5.0)
    out = BT.run(generators("test.assoc_bootstrap.exclusions", 60), scores_of(case), BOTH, tf=case.tf, tg=case.tg,
                 counts=case.counts)
    for name in BOTH:
        ex = BT.exclusions(out.pairs[name])
        blk = out.pairs[name]
        by_hand = sum(rx <= 0 or ry <= 0 for rx, ry in zip(blk.rel_x, blk.rel_y))
        assert ex.n_relstar_any == by_hand and ex.n_undefined == 0 and ex.n_kept == 60 - by_hand
        np.testing.assert_array_equal(ex.kept, ~np.isnan(blk.z))
        assert ex.n_kept == decision.n_kept(blk.z)
        assert max(ex.n_relstar_x, ex.n_relstar_y) <= ex.n_relstar_any <= ex.n_relstar_x + ex.n_relstar_y
        assert 5 <= ex.n_relstar_any <= 55
        mean_x, _ = BT.mean_relstar(blk)
        assert mean_x == pytest.approx(np.mean(blk.rel_x[~np.isnan(blk.rel_x)])) and abs(mean_x) < 0.3


# ----------------------------------------------------------------------------
# Sanity: the spread of z* against the spread of z^
# ----------------------------------------------------------------------------


def test_bootstrap_sd_of_z_is_of_the_order_of_the_sampling_sd():
    """Additive errors on a bipartite graph of 1,500 edges, 40 TFs, 200 targets and 20 donors; TF, target and edge
    components (shares 0.2, 0.1, 0.7) of the true values and of the donor errors are drawn anew in each of 12
    datasets.  rho = 0.3, reliability 0.5 at equal halves.  Twelve datasets fix the SD of z^ to about a fifth of
    its value, so the bounds are wide: this is a check of the order of magnitude, not an operating
    characteristic."""
    case = make_case("test.assoc_bootstrap.sanity", n_tf=40, n_tg=200, n=1500, donors=20, terms=4)
    shares = (math.sqrt(0.2), math.sqrt(0.1), math.sqrt(0.7))
    rho, sd_error = 0.3, math.sqrt(0.5)

    def node_sum(a, b, g):
        return shares[0] * a[case.tf] + shares[1] * b[case.tg] + shares[2] * g

    z_hat, rel_hat, sd_star, rel_star, kept = [], [], [], [], []
    for data in range(12):
        gen = rng(f"test.assoc_bootstrap.sanity.data{data}")
        parts_x = [gen.standard_normal(size) for size in (case.n_tf, case.n_tg, case.n)]
        parts_y = [rho * p + math.sqrt(1 - rho * rho) * gen.standard_normal(p.shape) for p in parts_x]
        tx, ty = node_sum(*parts_x), node_sum(*parts_y)
        errors = [sd_error * node_sum(*(gen.standard_normal((size, 20)) for size in (case.n_tf, case.n_tg, case.n)))
                  / np.sqrt(case.w) for _ in range(2)]

        def scores(V):
            share = V * case.w[:, None]
            share = share / share.sum(axis=0)
            return tx[:, None] + errors[0] @ share, ty[:, None] + errors[1] @ share
        # the point estimate on 10 splits of the 20 donors
        orders = np.stack([gen.permutation(20) for _ in range(10)])
        x, y = (E.rin(a) for a in scores(SP.halves_matrix(SP.split_batch(orders, case.counts))))
        point = E.evaluate_block(x[:, 0::2], x[:, 1::2], y[:, 0::2], y[:, 1::2])
        z_hat.append(point.z[0])
        rel_hat.append(point.rel_x[0])
        out = BT.run(generators(f"test.assoc_bootstrap.sanity.data{data}", 60), lambda blk: {"P": scores(blk.V)},
                     {"P": BOTH["P"]}, tf=case.tf, tg=case.tg, counts=case.counts)
        ex = BT.exclusions(out.pairs["P"])
        kept.append(ex.n_kept)
        sd_star.append(np.std(out.pairs["P"].z[ex.kept], ddof=1))
        rel_star.append(BT.mean_relstar(out.pairs["P"])[0])
    assert min(kept) == 60
    assert np.mean(z_hat) == pytest.approx(math.atanh(rho), abs=0.08)
    assert np.mean(rel_hat) == pytest.approx(0.5, abs=0.05)
    ratio = float(np.mean(sd_star)) / float(np.std(z_hat, ddof=1))
    assert 0.8 < ratio < 4.0, ratio
    # donor copies about double the error variance of a half: rel* near 1 / (1 + 2 (1 - rel) / rel) = 1/3
    assert np.mean(rel_star) == pytest.approx(1 / 3, abs=0.06)
