"""Tests of the decision labels of a C3 interval (``sagmb.motifs.labels``): each label at and around +-delta, the
strict inequalities, non-finite intervals, the label of a point, the delta grid and the flag texts as the frozen
key writes them.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_motifs_labels.py``
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from sagmb.common import PRESPECIFIED
from sagmb.motifs import labels as L

D = math.log(1.10)
EPS = 1e-9


def test_delta_and_grid():
    assert L.DELTA == D and round(L.DELTA, 4) == 0.0953
    assert PRESPECIFIED["shared"]["margins"]["motifs_delta_log_ratio"] == "log(1.10)"
    assert L.DELTA_GRID == (math.log(1.05), math.log(1.20))
    assert L.LABELS == ("explained", "excess", "deficit (null misfit)", "inconclusive")


@pytest.mark.parametrize("lower, upper, expected", [
    (-D + EPS, D - EPS, "explained"),                   # just inside the margin on both sides
    (-0.01, 0.02, "explained"),
    (-D, D - EPS, "inconclusive"),                      # touching -delta is not 'explained'
    (-D + EPS, D, "inconclusive"),                      # touching +delta is not 'explained'
    (D + EPS, 0.5, "excess"),
    (D, 0.5, "inconclusive"),                           # a lower limit equal to delta is not 'excess'
    (-0.5, -D - EPS, "deficit (null misfit)"),
    (-0.5, -D, "inconclusive"),                         # an upper limit equal to -delta is not 'deficit'
    (0.0, 0.5, "inconclusive"),                         # straddles +delta
    (-0.5, 0.0, "inconclusive"),                        # straddles -delta
    (-0.5, 0.5, "inconclusive"),                        # wider than the margin
])
def test_label_at_and_around_delta(lower, upper, expected):
    assert L.label(lower, upper) == expected


def test_non_finite_and_invalid_intervals():
    for lower, upper in ((math.nan, 0.0), (0.0, math.nan), (-math.inf, 0.0), (0.2, math.inf), (math.nan, math.nan),
                         (np.float64("nan"), np.float64(0.1))):
        assert L.label(lower, upper) == L.NOT_FINITE == "not finite"
    assert L.NOT_FINITE not in L.LABELS
    with pytest.raises(ValueError):
        L.label(0.2, 0.1)
    with pytest.raises(ValueError):
        L.label(0.0, 0.1, delta=0.0)


def test_point_label_and_decisive():
    assert L.point_label(0.0) == "explained" and L.point_label(D - EPS) == "explained"
    assert L.point_label(D + EPS) == "excess" and L.point_label(-D - EPS) == "deficit (null misfit)"
    assert L.point_label(D) == "inconclusive" and L.point_label(-D) == "inconclusive"   # exactly on the margin
    assert L.point_label(math.nan) == "not finite"
    assert L.point_label(0.08, delta=math.log(1.05)) == "excess"
    assert [L.is_decisive(x) for x in L.LABELS + (L.NOT_FINITE,)] == [False, True, True, False, False]


def test_grid_labels_are_recomputed_from_the_same_interval():
    lo, hi = math.log(1.05), math.log(1.20)
    assert L.grid_labels(-0.03, 0.03) == {lo: "explained", hi: "explained"}
    assert L.grid_labels(0.06, 0.15) == {lo: "excess", hi: "explained"}
    assert L.grid_labels(-0.07, 0.07) == {lo: "inconclusive", hi: "explained"}
    assert L.label(0.06, 0.15) == "inconclusive"                        # at the primary delta
    assert L.grid_labels(-0.3, -0.19) == {lo: "deficit (null misfit)", hi: "deficit (null misfit)"}
    assert L.grid_labels(math.nan, 0.1) == {lo: "not finite", hi: "not finite"}


def test_flag_texts_are_those_of_the_key():
    text = PRESPECIFIED["motifs"]["labels"]
    for flag in L.FLAGS:
        assert f"'{flag}'" in text
    for name in L.LABELS:
        assert f"'{name}'" in text
    assert len(set(L.FLAGS)) == 6


def test_mc_budget_condition():
    quarter = D / 4
    assert not L.mc_budget_not_met(0.0) and not L.mc_budget_not_met((0.9 * quarter) ** 2)
    assert L.mc_budget_not_met((1.1 * quarter) ** 2)
    assert not L.mc_budget_not_met(0.0238 ** 2)         # the printed rounding of delta/4 lies below the exact value
    assert L.mc_budget_not_met(0.02383 ** 2)
    assert L.mc_budget_not_met(math.nan) and L.mc_budget_not_met(math.inf) and L.mc_budget_not_met(-1.0)
