"""Tests of the donor-half split rule and of the C4 application labels (``sagmb.assoc.splits``, ``.streams``).

The rule is checked against an independent slow implementation written here (it evaluates the imbalance of the
two candidate halves from scratch, in rational arithmetic) and on small cases worked by hand.
"""
from __future__ import annotations

import time
from fractions import Fraction

import numpy as np
import pytest

from sagmb import common
from sagmb.assoc import splits as sp
from sagmb.assoc import streams


# ----------------------------------------------------------------------------
# An independent slow implementation
# ----------------------------------------------------------------------------


def _imbalance(members: dict[int, int], counts, mult, totals) -> Fraction:
    """D of an assignment {donor: half}, every N_k recomputed from the members."""
    out = Fraction(0)
    for k, N in enumerate(totals):
        if N == 0:
            continue
        n1 = sum(mult[j] * counts[j][k] for j, h in members.items() if h == 1)
        n2 = sum(mult[j] * counts[j][k] for j, h in members.items() if h == 2)
        out += Fraction(abs(n1 - n2), N)
    return out


def slow_split(order, counts, mult=None) -> list[int]:
    counts = [[int(v) for v in row] for row in np.asarray(counts)]
    D = len(counts)
    mult = [1] * D if mult is None else [int(v) for v in mult]
    drawn = [int(j) for j in order if j >= 0 and mult[j] > 0]
    total = sum(mult)
    closing = -(-total // 2)
    totals = [sum(mult[j] * counts[j][k] for j in range(D)) for k in range(len(counts[0]))]
    members: dict[int, int] = {}
    for j in drawn:
        draws = {h: sum(mult[i] for i, g in members.items() if g == h) for h in (1, 2)}
        room = [h for h in (1, 2) if draws[h] + mult[j] <= closing]
        if len(room) == 1:
            members[j] = room[0]
            continue
        d1 = _imbalance({**members, j: 1}, counts, mult, totals)
        d2 = _imbalance({**members, j: 2}, counts, mult, totals)
        if d1 < d2:
            members[j] = 1
        elif d2 < d1:
            members[j] = 2
        elif draws[2] < draws[1]:
            members[j] = 2
        else:
            members[j] = 1
    return [members.get(j, 0) for j in range(D)]


def _random_case(g, D, K, kind):
    """Counts of a kind that makes ties likely or not."""
    if kind == "sparse_small":                      # small integers, many zeros: many exact ties
        counts = g.integers(0, 3, (D, K)) * (g.random((D, K)) < 0.6)
    elif kind == "duplicates":                      # donors with identical counts, and donors without cells
        base = g.integers(0, 50, (max(2, D // 3), K))
        counts = base[g.integers(0, len(base), D)]
        counts[g.integers(0, D)] = 0
    elif kind == "equal_states":                    # states with equal totals: ties with non-zero terms
        half = g.integers(1, 6, (D, max(1, K // 2)))
        counts = np.concatenate([half, half[g.permutation(D)]], axis=1)[:, :K]
    else:                                           # realistic: unequal donors, some empty groups
        counts = (g.gamma(0.5, 2000.0, (D, K)) * (g.random((D, K)) < 0.7)).astype(np.int64)
    return np.ascontiguousarray(counts, dtype=np.int64)


# ----------------------------------------------------------------------------
# Hand-worked cases
# ----------------------------------------------------------------------------


def test_four_donors_one_state_by_hand():
    # counts 4, 3, 2, 1 (N = 10), closing size 2.  Donor 0: tie, half 1 (A = 4).  Donor 1: |7| against |1|: half 2.
    # Donor 2: |3| against |-1|: half 2, which is then closed.  Donor 3: half 1.  Final imbalance 0.
    counts = np.array([[4], [3], [2], [1]])
    steps: list = []
    half = sp.split_reference([0, 1, 2, 3], counts, steps=steps)
    assert half.tolist() == [1, 2, 2, 1]
    assert steps == [(0, 1, sp.TIE_HALF1), (1, 2, sp.IMBALANCE), (2, 2, sp.IMBALANCE), (3, 1, sp.CLOSED)]
    assert sp.imbalance(half, counts) == 0
    assert sp.split([0, 1, 2, 3], counts).tolist() == [1, 2, 2, 1]
    # another order: donor 3 (1) half 1; donor 2 (2): |3| against |-1|: half 2; donor 1 (3): |2| against |-4|:
    # half 1, which is then closed; donor 0: half 2.  D = |4 - 6| / 10
    half = sp.split_reference([3, 2, 1, 0], counts)
    assert half.tolist() == [2, 1, 2, 1]
    assert sp.imbalance(half, counts) == Fraction(1, 5)


def test_ties_fewer_donors_then_half_one():
    # donor 0 goes to half 1 (first donor).  Donor 1 has no cell: the imbalance ties, half 2 has fewer donors.
    # Donor 2 equals donor 0: half 2 (imbalance).  Donor 3: no cell again, halves hold 1 and 2 donors: half 1.
    counts = np.array([[3, 1], [0, 0], [3, 1], [0, 0], [1, 1], [1, 1]])
    steps: list = []
    half = sp.split_reference([0, 1, 2, 3, 4, 5], counts, steps=steps)
    assert [s[2] for s in steps[:4]] == [sp.TIE_HALF1, sp.TIE_DRAWS, sp.IMBALANCE, sp.TIE_DRAWS]
    assert half[:4].tolist() == [1, 2, 2, 1]
    # then A = (3, 1) - (3, 1) = 0 with 2 donors each: donor 4 ties and goes to half 1, which is then closed
    # (3 of 6 donors), so donor 5 goes to half 2
    assert steps[4:] == [(4, 1, sp.TIE_HALF1), (5, 2, sp.CLOSED)]
    assert sp.split([0, 1, 2, 3, 4, 5], counts).tolist() == half.tolist() == [1, 2, 2, 1, 1, 2]


def test_closing_with_an_odd_number_of_donors():
    # 5 donors, closing size 3; donor 0 holds 10 of 14 cells: donors 1 to 3 fill half 2, which closes, and donor 4
    # goes to half 1 although half 2 would give the smaller imbalance (6/14 against 8/14)
    counts = np.array([[10], [1], [1], [1], [1]])
    steps: list = []
    half = sp.split_reference([0, 1, 2, 3, 4], counts, steps=steps)
    assert half.tolist() == [1, 2, 2, 2, 1]
    assert steps[-1] == (4, 1, sp.CLOSED)
    assert sp.imbalance(half, counts) == Fraction(8, 14)
    assert sp.closing_size(5) == 3 and sp.closing_size(20) == 10 and sp.closing_size(1) == 1


def test_multiplicities_by_hand():
    counts = np.array([[5], [4], [3]])
    # multiplicities 2, 1, 1: 4 draws, closing size 2.  Donor 0 (2 draws) fills half 1; the others go to half 2
    steps: list = []
    assert sp.split_reference([0, 1, 2], counts, [2, 1, 1], steps=steps).tolist() == [1, 2, 2]
    assert [s[2] for s in steps] == [sp.TIE_HALF1, sp.CLOSED, sp.CLOSED]
    # a donor that neither half can take without passing the closing size: multiplicities 3, 1 (closing size 2).
    # Donor 1 first: half 1 (A = 1).  Donor 0 (3 draws, 6 cells of N = 7): |1 + 6| against |1 - 6|: half 2
    counts = np.array([[2], [1]])
    steps = []
    half = sp.split_reference([1, 0], counts, [3, 1], steps=steps)
    assert half.tolist() == [2, 1] and steps[1] == (0, 2, sp.IMBALANCE)
    assert sp.imbalance(half, counts, [3, 1]) == Fraction(5, 7)
    # a donor with multiplicity 0 gets half 0 and is passed over wherever it stands in the order
    counts = np.array([[5], [9], [4], [3]])
    assert sp.split_reference([1, 0, 2, 3], counts, [2, 0, 1, 1]).tolist() == [1, 0, 2, 2]
    assert sp.split([1, 0, 2, 3], counts, [2, 0, 1, 1]).tolist() == [1, 0, 2, 2]
    assert sp.split([0, 2, 3, -1], counts, [2, 0, 1, 1]).tolist() == [1, 0, 2, 2]


def test_a_half_that_cannot_take_the_copies_is_passed_over():
    # 6 draws, closing size 3.  Donor 0 (1 cell): half 1.  Donor 1 (5): half 2 (A = -4).  Donor 2 (1): |-3| against
    # |-5|: half 1, which then holds 2 draws.  Donor 3 has 2 copies (2 cells): the imbalance prefers half 1
    # (|-2| against |-6|), but half 1 would hold 4 draws and half 2 can take it (3 draws): half 2.  Donor 4: half 1.
    counts = np.array([[1], [5], [1], [1], [1]])
    mult = [1, 1, 1, 2, 1]
    steps: list = []
    half = sp.split_reference([0, 1, 2, 3, 4], counts, mult, steps=steps)
    assert half.tolist() == [1, 2, 1, 2, 1]
    assert steps[3] == (3, 2, sp.CLOSED) and steps[4] == (4, 1, sp.CLOSED)
    assert sp.split([0, 1, 2, 3, 4], counts, mult).tolist() == [1, 2, 1, 2, 1]
    assert slow_split([0, 1, 2, 3, 4], counts, mult) == [1, 2, 1, 2, 1]


def test_a_tie_with_terms_that_cancel_is_decided_exactly():
    # after donors 0 and 1, A = (2, -2) and N = (3, 3); donor 2 = (1, 1) changes the two terms by +2/3 and -2/3:
    # an exact tie whose terms are not zero.  The kernel hands the split to the exact rule: half 1 (equal draws)
    counts = np.array([[2, 0], [0, 2], [1, 1]], dtype=np.int64)
    order = np.array([[0, 1, 2]], dtype=np.int64)
    half, flag = np.zeros((1, 3), dtype=np.int8), np.zeros(1, dtype=np.uint8)
    sp._kernel(order, np.ones((1, 3), dtype=np.int64), counts, half, flag)
    assert flag[0] == 1
    steps: list = []
    assert sp.split_reference(order[0], counts, steps=steps).tolist() == [1, 2, 1]
    assert steps[2] == (2, 1, sp.TIE_HALF1)
    assert sp.split_batch(order, counts).tolist() == [[1, 2, 1]]
    # three states with N = (2, 3, 6): after donors 0 and 1, A = (1, -2, -5), and donor 2 = (1, 1, 1) changes the
    # terms by 2/2 - 2/3 - 2/6 = 0.  In floating point the sum is not zero (about 6e-17): only the exact rule sees
    # the tie
    counts = np.array([[1, 0, 0], [0, 2, 5], [1, 1, 1]], dtype=np.int64)
    assert 2 * (1 / 2) - 2 * (1 / 3) - 2 * (1 / 6) != 0.0
    sp._kernel(order, np.ones((1, 3), dtype=np.int64), counts, half, flag)
    assert flag[0] == 1
    steps = []
    assert sp.split_reference(order[0], counts, steps=steps).tolist() == [1, 2, 1]
    assert [s[2] for s in steps] == [sp.TIE_HALF1, sp.TIE_DRAWS, sp.TIE_HALF1]
    assert sp.split_batch(order, counts).tolist() == [[1, 2, 1]] and slow_split(order[0], counts) == [1, 2, 1]


# ----------------------------------------------------------------------------
# The rule against the slow implementation, the kernel against the rule
# ----------------------------------------------------------------------------


def test_reference_and_kernel_equal_the_slow_implementation():
    g = common.rng("test.assoc.splits.slow")
    n_cases = n_ties = n_mult = 0
    for kind in ("sparse_small", "duplicates", "equal_states", "realistic"):
        for _ in range(12):
            D, K = int(g.integers(2, 10)), int(g.integers(1, 6))
            counts = _random_case(g, D, K, kind)
            orders = np.stack([g.permutation(D) for _ in range(30)])
            mults = np.ones((30, D), dtype=np.int64)
            for b in range(15, 30):                 # half of the cases with multiplicities
                mults[b] = sp.draw_multiplicities(g, D)
            got = sp.split_batch(orders, counts, mults)
            for b in range(30):
                want = slow_split(orders[b], counts, mults[b])
                steps: list = []
                assert sp.split_reference(orders[b], counts, mults[b], steps=steps).tolist() == want
                assert got[b].tolist() == want
                n_ties += sum(s[2] in (sp.TIE_DRAWS, sp.TIE_HALF1) for s in steps[1:])
                n_mult += int(mults[b].max() > 1)
                n_cases += 1
    assert n_cases == 1440 and n_ties > 300 and n_mult > 400     # ties beyond the first donor are well covered


def test_kernel_equals_reference_on_thousands_of_cases():
    g = common.rng("test.assoc.splits.kernel")
    n_cases = n_exact = 0
    for kind in ("sparse_small", "duplicates", "equal_states", "realistic", "realistic"):
        for _ in range(8):
            D, K = int(g.integers(2, 25)), int(g.integers(1, 16))
            counts = _random_case(g, D, K, kind)
            B = 120
            mults = np.ones((B, D), dtype=np.int64)
            orders = np.full((B, D), -1, dtype=np.int64)
            for b in range(B):
                if b % 2:
                    mults[b] = sp.draw_multiplicities(g, D)
                    orders[b] = sp.draw_order(g, D, mults[b])
                else:
                    orders[b] = sp.draw_order(g, D)
            half, flag = np.zeros((B, D), dtype=np.int8), np.zeros(B, dtype=np.uint8)
            sp._kernel(orders, mults, counts, half, flag)
            assert (flag < 2).all()
            n_exact += int((flag == 1).sum())
            got = sp.split_batch(orders, counts, mults)
            for b in range(B):
                assert got[b].tolist() == sp.split_reference(orders[b], counts, mults[b]).tolist()
            n_cases += B
    assert n_cases == 4800
    assert n_exact > 0                              # some cases went through the exact decision of a near tie


def test_properties_of_a_split():
    g = common.rng("test.assoc.splits.properties")
    for D in (7, 20):
        counts = _random_case(g, D, 15, "realistic")
        orders = np.stack([sp.draw_order(g, D) for _ in range(200)])
        half = sp.split_batch(orders, counts)
        assert set(np.unique(half)) == {1, 2}
        n1 = (half == 1).sum(axis=1)
        assert (np.maximum(n1, D - n1) == sp.closing_size(D)).all()          # a half closes at ceil(D / 2)
        assert (half[np.arange(200), orders[:, 0]] == 1).all()               # the first donor ties: half 1
        mults = np.stack([sp.draw_multiplicities(g, D) for _ in range(200)])
        orders = np.stack([sp.draw_order(g, D, m) for m in mults])
        half = sp.split_batch(orders, counts, mults)
        assert ((half == 0) == (mults == 0)).all()                           # every drawn donor in one half
        d1, d2 = (mults * (half == 1)).sum(axis=1), (mults * (half == 2)).sum(axis=1)
        assert (d1 + d2 == D).all()
        over = np.maximum(d1, d2) > sp.closing_size(D)
        for b in np.flatnonzero(over):          # passed only with a donor that neither half could take
            steps: list = []
            sp.split_reference(orders[b], counts, mults[b], steps=steps)
            draws, passed = [0, 0], False
            for j, h, reason in steps:
                m = int(mults[b, j])
                if draws[h - 1] + m > sp.closing_size(D):
                    assert reason != sp.CLOSED and draws[2 - h] + m > sp.closing_size(D)
                    passed = True
                draws[h - 1] += m
            assert passed
        # a state term without a cell among the drawn donors is left out: the split does not change
        padded = np.concatenate([counts, np.zeros((D, 1), dtype=np.int64)], axis=1)
        assert np.array_equal(sp.split_batch(orders, padded, mults), half)


def test_imbalance_of_a_split():
    g = common.rng("test.assoc.splits.imbalance")
    for _ in range(20):
        D, K = int(g.integers(2, 9)), int(g.integers(1, 5))
        counts = _random_case(g, D, K, "sparse_small")
        mult = sp.draw_multiplicities(g, D)
        half = sp.split_reference(sp.draw_order(g, D, mult), counts, mult)
        totals = [int((mult * counts[:, k]).sum()) for k in range(K)]
        members = {j: int(h) for j, h in enumerate(half) if h}
        assert sp.imbalance(half, counts, mult) == _imbalance(members, counts.tolist(), mult.tolist(), totals)
    # two donors with the same counts in opposite halves balance exactly; all donors in one half: one per state
    counts = np.array([[4, 2], [4, 2]])
    assert sp.imbalance([1, 2], counts) == 0 and sp.imbalance([1, 1], counts) == 2


def test_invalid_inputs():
    counts = np.array([[1, 2], [3, 4], [5, 6]])
    with pytest.raises(ValueError):
        sp.split_reference([0, 1], counts)                      # a donor is missing
    with pytest.raises(ValueError):
        sp.split_reference([0, 1, 1, 2], counts)                # a donor twice
    with pytest.raises(ValueError):
        sp.split_reference([0, 1, 3], counts)                   # an unknown donor
    with pytest.raises(ValueError):
        sp.split_reference([0, 1, 2], -counts)
    with pytest.raises(ValueError):
        sp.split_reference([0, 1, 2], counts, [1, -1, 1])
    with pytest.raises(ValueError):
        sp.split_reference([0, 1, 2], counts, [0, 0, 0])
    for bad in ([[0, 1, -1]], [[0, 1, 1]], [[0, 1, 5]]):
        with pytest.raises(ValueError):
            sp.split_batch(np.array(bad), counts)
    with pytest.raises(ValueError):
        sp.split_batch(np.array([[0, 1, 2]]), counts, np.array([[0, 0, 0]]))
    with pytest.raises(ValueError):
        sp.closing_size(0)


# ----------------------------------------------------------------------------
# Weights, the weight matrix, the draws
# ----------------------------------------------------------------------------


def test_half_weights_and_halves_matrix():
    half = np.array([[1, 2, 2, 1], [2, 0, 1, 1]])
    cells = np.array([10, 20, 30, 40])
    W = sp.half_weights(half[0], cells)
    assert W.tolist() == [0.5, 0.5]
    W = sp.half_weights(half, cells, np.array([[1, 1, 1, 1], [2, 0, 1, 1]]))
    assert np.allclose(W, [[0.5, 0.5], [70 / 90, 20 / 90]]) and np.allclose(W.sum(axis=1), 1.0)
    w = cells / cells.sum()
    assert np.allclose(sp.half_weights(half[0], w), [0.5, 0.5])
    with pytest.raises(ValueError):
        sp.half_weights(np.zeros(4, dtype=int), cells)
    V = sp.halves_matrix(half, np.array([[1, 1, 1, 1], [2, 0, 1, 1]]))
    assert V.shape == (4, 4)
    assert V.T.tolist() == [[1, 0, 0, 1], [0, 1, 1, 0], [0, 0, 1, 1], [2, 0, 0, 0]]
    assert sp.halves_matrix(half[0]).T.tolist() == [[1, 0, 0, 1], [0, 1, 1, 0]]
    # W_h from the weight matrix: the share of the weighted cells in each column
    assert np.allclose((V * cells[:, None]).sum(axis=0).reshape(2, 2) / [[100], [90]], W)


def test_draws_follow_the_generator():
    D = 20
    a, b = np.random.default_rng(7), np.random.default_rng(7)
    assert sp.draw_order(a, D).tolist() == b.permutation(D).tolist()
    mult = sp.draw_multiplicities(a, D)
    want = np.bincount(b.integers(0, D, size=D), minlength=D)
    assert mult.tolist() == want.tolist() and mult.sum() == D
    order = sp.draw_order(a, D, mult)
    present = np.flatnonzero(want)
    assert order[:len(present)].tolist() == b.permutation(present).tolist()
    assert (order[len(present):] == -1).all() and sorted(order[:len(present)].tolist()) == present.tolist()
    # one generator per bootstrap replicate: the donor draw, then the order of split 1, then that of split 2
    a, b = np.random.default_rng(11), np.random.default_rng(11)
    mult, orders = sp.draw_replicate(a, D)
    assert mult.tolist() == sp.draw_multiplicities(b, D).tolist()
    assert orders.shape == (2, D)
    assert orders[0].tolist() == sp.draw_order(b, D, mult).tolist()
    assert orders[1].tolist() == sp.draw_order(b, D, mult).tolist()
    assert a.random() == b.random()                 # nothing else was drawn
    with pytest.raises(ValueError):
        sp.draw_order(a, 3, [0, 0, 0])


def test_a_batch_of_a_thousand_splits_is_fast():
    g = common.rng("test.assoc.splits.timing")
    counts = _random_case(g, 20, 15, "realistic")
    mults = np.stack([sp.draw_multiplicities(g, 20) for _ in range(1000)])
    orders = np.stack([sp.draw_order(g, 20, m) for m in mults])
    sp.split_batch(orders, counts, mults)           # compiles
    best = min(_timed(sp.split_batch, orders, counts, mults) for _ in range(5))
    assert best < 0.05                              # a few milliseconds on the reference machine; 50 ms allowed


def _timed(f, *args) -> float:
    t = time.perf_counter()
    f(*args)
    return time.perf_counter() - t


# ----------------------------------------------------------------------------
# Application labels
# ----------------------------------------------------------------------------


def test_application_labels():
    assert streams.split(0) == "assoc.split.r00" and streams.split(49) == "assoc.split.r49"
    assert streams.splits()[7] == "assoc.split.r07" and len(set(streams.splits())) == 50
    assert streams.boot(12) == "assoc.boot.b012"
    assert streams.boot_donors(499) == "assoc.boot.b499.donors"
    assert streams.boot_pigeon(0) == "assoc.boot.b000.pigeon"
    assert streams.boot_pigeon(199, "dorothea_ab") == "assoc.boot.b199.pigeon.dorothea_ab"
    assert streams.boot_pigeon(3, "trrust_v2") == "assoc.boot.b003.pigeon.trrust_v2"
    assert streams.boot_split(12, 1) == "assoc.boot.b012.split1" and streams.boot_split(12, 2).endswith(".split2")
    assert streams.half_root("B_plasma", 7, 1) == "assoc.half_root.B_plasma.r07.h1"
    assert streams.half_root_boot("mono_macro", 12, 2, 1) == "assoc.half_root.mono_macro.b012.s2.h1"
    assert [streams.controls(i) for i in (1, 2, 3)] == ["assoc.controls.1", "assoc.controls.2", "assoc.controls.3"]
    assert [streams.app_timing(b) for b in range(5)] == [f"assoc.app_timing.b{b}" for b in range(5)]
    for bad in (lambda: streams.split(50), lambda: streams.split(-1), lambda: streams.split(True),
                lambda: streams.boot_donors(500), lambda: streams.boot_pigeon(200, "trrust_v2"),
                lambda: streams.boot_pigeon(1, "chip"), lambda: streams.boot_split(1, 3),
                lambda: streams.half_root("AT2_AT1", 0, 1), lambda: streams.half_root("B_plasma", 0, 0),
                lambda: streams.half_root_boot("B_plasma", 0, 3, 1), lambda: streams.controls(0),
                lambda: streams.controls(4), lambda: streams.app_timing(5)):
        with pytest.raises(ValueError):
            bad()
    # every label seeds its own generator
    labels = [streams.split(1), streams.boot_donors(1), streams.boot_pigeon(1), streams.boot_split(1, 1),
              streams.boot_split(1, 2), streams.half_root("B_plasma", 1, 1), streams.half_root("B_plasma", 1, 2),
              streams.half_root_boot("B_plasma", 1, 1, 1), streams.controls(1), streams.app_timing(1)]
    assert len({common.seed_for(x) for x in labels}) == len(labels)
