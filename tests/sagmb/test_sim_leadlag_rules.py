"""Tests of the switching rules of the C2 simulation study (``sagmb.sim.leadlag.rules``).

Every table is written by hand; nothing is simulated.

* rule 4: conditions (a) and (b) against an explicit loop over the resamples on the same stream label, the veto
  against Beta quantiles of scipy, the lower limit 0 of (a), the margin 0.025 at 4, 5 and 6 discordant datasets of
  400 (5 gives exactly 0.025), the veto at 13 and 14 of 100, the tie rule, a failure counted each way;
* rules 5 and 6: the pooled limit against ``intervals.korn_graubard`` and against the formula written here, both
  sides of 0.075 for the pooled cell and for a veto cell, a veto cell without tests, a pair that is not estimable
  and a failed pair as events, rule 6 with rule 5 'descriptive', the reported sigmoid row;
* unevaluable entries (an absent cell, too few decided datasets), the chosen window, the register's figures of
  the operating characteristics, determinism, an empty folder, the file written.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_leadlag_rules.py``
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sagmb import common
from sagmb.common import PRESPECIFIED
from sagmb.sim import intervals as I
from sagmb.sim import summary
from sagmb.sim.leadlag import rules as R

NULL, ALT, W = R.NULL_CELLS, R.ALT_CELLS, R.WINDOWS
REGISTER = PRESPECIFIED["sim"]["switch_register"]["entries"][3:6]
MIMIC, FULL = "mimic_B_plasma", "fullmimic_B_plasma"


# ----------------------------------------------------------------------------- hand-made tables
def decisions(n_null: int = 20, n_alt: int = 20, gain=()) -> dict:
    """The M10 decision per (cell, window) and dataset: 1, 0 or None (failed).  No rejection anywhere, except
    that every dataset of the alternative cells rejects at the windows of ``gain``."""
    d = {(c, w): [0] * (n_null if c in NULL else n_alt) for c in R.M10_CELLS for w in W}
    for w in gain:
        for c in ALT:
            d[(c, w)] = [1] * n_alt
    return d


def paired(d: dict) -> pd.DataFrame:
    rows = [{"cell": c, "replicate": r, "window": w, "decision": np.nan if v is None else v, "failed": int(v is None)}
            for (c, w), values in d.items() for r, v in enumerate(values)]
    return pd.DataFrame(rows)


def recompute(d: dict, candidate: float, B: int = 2000):
    """The limits of (a) and (b) by an explicit loop over the resamples, with the failures coded here."""
    g = common.rng(f"switch.leadlag_lambda.{candidate!r}.mcboot")
    code = {}
    for c in R.M10_CELLS:
        null = c in NULL
        code[c] = (np.array([(1 if null else 0) if v is None else v for v in d[(c, candidate)]]),
                   np.array([(0 if null else 1) if v is None else v for v in d[(c, 0.1)]]))
    gains, increases = [], {c: [] for c in NULL}
    for _ in range(B):
        at_candidate, at_default = [], []
        for c in R.M10_CELLS:                           # one draw of datasets per cell, used for both windows
            n = len(code[c][0])
            idx = g.integers(0, n, size=n)
            a, e = int(code[c][0][idx].sum()), int(code[c][1][idx].sum())
            if c in NULL:
                increases[c].append((a - e) / n)
            else:
                at_candidate.append(a / n)
                at_default.append(e / n)
        gains.append(min(at_candidate) - min(at_default))
    return (float(np.quantile(gains, 0.025)), float(np.quantile(gains, 0.975)),
            {c: float(np.quantile(v, 0.975)) for c, v in increases.items()})


def spread(k: int, datasets: int) -> list[int]:
    """k events over the datasets, as evenly as possible."""
    return [k // datasets + (r < k % datasets) for r in range(datasets)]


def cell(entry, cell_id, role, x, m, design=MIMIC, lost=None, failed=None, windows=W) -> list[dict]:
    lost, failed = lost or [0] * len(x), failed or [0] * len(x)
    return [{"entry": entry, "cell_id": cell_id, "role": role, "design": design, "window": w, "replicate": r,
             "x": x[r], "m": m[r], "n_not_estimable": lost[r], "n_failed": failed[r]}
            for w in windows for r in range(len(x))]


def pooled(n: int = 40, **over) -> pd.DataFrame:
    """The pooled table of entries 5 and 6 on n datasets, every cell well inside its criterion; ``over`` replaces
    cells by rows made with :func:`cell` (key: '<entry>_<cell id with _ for .>') or drops them (None)."""
    half = [r % 2 for r in range(n)]
    cells = {f"5_{R.POOL}": cell(5, R.POOL, "named", [2] * n, [64] * n),
             f"5_{R.FULLMIMIC}": cell(5, R.FULLMIMIC, "veto", [2] * n, [64] * n, design=FULL),
             f"6_{R.LANDMARK_POOL}": cell(6, R.LANDMARK_POOL, "named", [1] * n, [32] * n),
             f"6_{R.LANDMARK_SIGMOID}": cell(6, R.LANDMARK_SIGMOID, "reported", half, [16] * n)}
    cells |= {f"5_{c.replace('.', '_')}": cell(5, c, "veto", half, [8] * n) for c in R.M7_VETO_CELLS[:-1]}
    cells |= {f"6_{c.replace('.', '_')}": cell(6, c, "veto", half, [8] * n) for c in R.PULSE_CELLS}
    unknown = set(over) - set(cells)
    assert not unknown, unknown
    cells |= over
    return pd.DataFrame([row for rows in cells.values() if rows is not None for row in rows])


def one(result, clause, **where) -> pd.Series:
    rows = result.rows[result.rows["clause"] == clause]
    for k, v in where.items():
        rows = rows[np.isclose(rows[k], v)] if isinstance(v, float) else rows[rows[k] == v]
    assert len(rows) == 1, (clause, where, len(rows))
    return rows.iloc[0]


# ----------------------------------------------------------------------------- constants and arithmetic
def test_constants_follow_the_keys():
    assert (R.BOUND, R.MARGIN, R.ALPHA, R.DEFAULT, R.CANDIDATES) == (0.075, 0.025, 0.05, 0.1, (0.05, 0.2))
    assert NULL == ("H0_null", "H0_late", "H0_select") and ALT == ("H1_0.02", "H1_0.05", "H1_0.10")
    assert R.M10_CELLS == NULL + ALT
    assert R.stream(0.05) == "switch.leadlag_lambda.0.05.mcboot"
    assert R.stream(0.20) == "switch.leadlag_lambda.0.2.mcboot"
    assert len(R.M7_VETO_CELLS) == 9 and R.M7_VETO_CELLS[0] == "M_ident.sigmoid" and R.M7_VETO_CELLS[-1] == "fullmimic"
    assert R.PULSE_CELLS == ("M_ident.pulse", "M_aff.pulse", "M_hill02.pulse", "M_hill08.pulse")
    for entry, e in zip((4, 5, 6), REGISTER):
        assert e["entry"] == entry and R.ENTRY[entry] == (e["rule_key"], e["app_keys"][0])
    assert float(REGISTER[0]["protected"]) == R.PROTECTED[4]
    assert all(e["protected"].startswith("'descriptive'") for e in REGISTER[1:])
    assert R.PROTECTED[5] == R.PROTECTED[6] == "descriptive"
    rule = PRESPECIFIED["leadlag"]["m7_calls_rule"]
    assert "B_plasma passes; mono_macro and AT2_AT1 are under M7c" in rule
    assert [k for k, v in R.DONOR_RULE.items() if v[0]] == ["B_plasma"]
    assert {k: v[1:] for k, v in R.DONOR_RULE.items()} == {"B_plasma": (11, 16), "mono_macro": (6, 12),
                                                          "AT2_AT1": (2, 4)}


def test_operating_characteristics_of_the_register():
    assert [R.effective_count(v) for v in (2.5, 2.49, 1159.42, 0.4)] == [3, 2, 1159, 0]
    pool = 16000 / 6.9                                  # entry 5 at the planning design effect
    assert round(R.p_pass(pool, 0.05), 4) == 0.9986 and round(R.p_pass(pool, 0.06), 3) == 0.795
    assert round(R.p_pass(pool, 0.075), 3) == 0.021
    assert round((1 - R.p_veto(290, 0.05)) ** 8, 4) == 0.9998
    assert [round(R.p_veto(290, r), 2) for r in (0.10, 0.12, 0.15)] == [0.31, 0.72, 0.98]
    assert R.p_veto(928, 0.05) == pytest.approx(2.6e-8, rel=0.02) and round(R.p_veto(928, 0.075), 3) == 0.020
    assert [round(R.p_veto(928, r), 2) for r in (0.09, 0.10)] == [0.36, 0.75]
    calls = R.p_pass(pool, 0.05) * (1 - R.p_veto(290, 0.05)) ** 8 * (1 - R.p_veto(928, 0.05))
    bound = R.p_pass(pool, 0.075) * (1 - R.p_veto(290, 0.075)) ** 8 * (1 - R.p_veto(928, 0.075))
    assert round(calls, 3) == 0.998 and round(bound, 3) == 0.017
    assert [round(R.p_pass(16000 * s / 6.9, 0.05), 3) for s in (0.5, 0.45, 0.40)] == [0.937, 0.906, 0.857]
    assert round((1 - R.p_veto(290, 0.05)) ** 4, 4) == 0.9999
    assert R.p_veto(1085, 0.05) == pytest.approx(6.2e-9, rel=0.01)      # entry 4: P(veto | calibrated M10)
    assert R.p_veto(0.3, 0.5) == 0.0 and R.p_pass(0.3, 0.05) == 0.0
    # the two counts behind the probabilities, by direct Beta quantiles
    x = I.max_passing_count(2319, 0.075)
    assert stats.beta.ppf(0.975, x + 1, 2319 - x) <= 0.075 < stats.beta.ppf(0.975, x + 2, 2319 - x - 1)
    assert R.p_pass(2319, 0.05) == pytest.approx(stats.binom.cdf(x, 2319, 0.05))


def test_resampled_sums_is_the_explicit_loop():
    values = [np.array([[1, 0], [0, 0], [1, 1], [0, 1], [1, 0]]), np.array([[0, 1], [1, 1], [0, 0]])]
    got = R.resampled_sums(values, "switch.leadlag_lambda.0.05.mcboot", B=50)
    g = common.rng("switch.leadlag_lambda.0.05.mcboot")
    for b in range(50):
        for c, v in enumerate(values):                  # resample by resample, the cells in order
            idx = g.integers(0, len(v), size=len(v))
            assert got[b, c].tolist() == [sum(v[i][0] for i in idx), sum(v[i][1] for i in idx)]
    assert got.shape == (50, 2, 2)
    assert np.array_equal(got, R.resampled_sums(values, "switch.leadlag_lambda.0.05.mcboot", B=50))
    assert not np.array_equal(got, R.resampled_sums(values, "switch.leadlag_lambda.0.2.mcboot", B=50))
    with pytest.raises(ValueError):
        R.resampled_sums([np.zeros((0, 2), dtype=int)], "switch.leadlag_lambda.0.05.mcboot", B=5)


def test_a_failure_counts_against_the_candidate():
    d = decisions(3, 3)
    for c in ("H0_null", "H1_0.02"):
        for w in W:
            d[(c, w)] = [1, 0, None]
    cells, absent = R.datasets(paired(d))
    assert not absent and cells["H0_null"].null and not cells["H1_0.02"].null
    assert R.coded(cells["H0_null"], 0.05, True).tolist() == [1, 0, 1]      # at L', null: a rejection
    assert R.coded(cells["H0_null"], 0.1, False).tolist() == [1, 0, 0]      # at 0.1, null: a non-rejection
    assert R.coded(cells["H1_0.02"], 0.2, True).tolist() == [1, 0, 0]       # at L', alternative: a non-rejection
    assert R.coded(cells["H1_0.02"], 0.1, False).tolist() == [1, 0, 1]      # at 0.1, alternative: a rejection
    res = R.lambda_window(paired(d), B=20)
    assert res.detail["failures"][("H0_null", 0.05)] == 1 and res.detail["failures"][("H1_0.05", 0.05)] == 0
    shown = res.rows[(res.rows["clause"] == "reported") & (res.rows["cell_id"] == "H0_null")]
    assert shown["x"].tolist() == [2, 1, 2] and shown["n"].tolist() == [3, 3, 3]
    assert shown["n_failed"].tolist() == [1, 1, 1] and shown["rate_without_failures"].tolist() == [0.5, 0.5, 0.5]
    shown = res.rows[(res.rows["clause"] == "reported") & (res.rows["cell_id"] == "H1_0.02")]
    assert shown["x"].tolist() == [1, 2, 1]


# ----------------------------------------------------------------------------- rule 4
def test_lambda_clauses_against_an_explicit_loop():
    d = decisions(60, 40)
    for j, c in enumerate(NULL):                        # a few rejections and failures in the null cells
        d[(c, 0.05)] = [1] * (3 + j) + [None] + [0] * (56 - j)
        d[(c, 0.1)] = [0, 1, 1, None] + [0] * 56
        d[(c, 0.2)] = [1] * 2 + [0] * 57 + [None]
    d[("H0_late", 0.05)] = [1] * 4 + [None] + [0] * 295     # 300 datasets, nearly the same rejections: (b) holds
    d[("H0_late", 0.1)] = [1] * 4 + [0] * 296
    d[("H0_late", 0.2)] = [1] * 3 + [0] * 297
    d[("H0_select", 0.2)] = [1] * 12 + [0] * 47 + [None]    # 13 of 60 at 0.2: a veto
    for j, c in enumerate(ALT):                         # powers near 0.75, 0.5 and 0.55, with failures
        d[(c, 0.05)] = ([1, 1, 1, 0] * 10)[j:] + [None] * j
        d[(c, 0.1)] = [1, 0] * 19 + [None, 0]
        d[(c, 0.2)] = [1, 0, 1, 0, 0] * 4 + [1] * (16 + j) + [0] * (4 - j)
    res = R.lambda_window(paired(d))
    for w in R.CANDIDATES:
        lower, upper, increases = recompute(d, w)
        cand = res.detail["candidates"][w]
        row = one(res, "(a)", window=w)
        assert row["cell_id"] == "H1_0.02+H1_0.05+H1_0.10" and row["role"] == "named"
        assert (row["lower"], row["upper"]) == pytest.approx((lower, upper), abs=1e-12)
        assert cand.gain_lower == row["lower"] and cand.a == (lower > 0) and row["pass"] == ("pass" if lower > 0
                                                                                              else "fail")
        assert row["R"] == 120 and row["n_decided"] == 120 and f"stream {R.stream(w)}" in row["note"]
        powers = [np.mean([0 if v is None else v for v in d[(c, w)]]) for c in ALT]
        defaults = [np.mean([1 if v is None else v for v in d[(c, 0.1)]]) for c in ALT]
        assert row["estimate"] == pytest.approx(min(powers) - min(defaults), abs=1e-12)
        for c in NULL:
            row = one(res, "(b)", window=w, cell_id=c)
            assert row["upper"] == pytest.approx(increases[c], abs=1e-12) and row["role"] == "named"
            assert cand.b[c] == (increases[c] < 0.025) and row["pass"] == ("pass" if cand.b[c] else "fail")
            x, n = sum(1 if v is None else v for v in d[(c, w)]), len(d[(c, w)])    # failures are rejections
            row = one(res, "veto", window=w, cell_id=c)
            assert (row["x"], row["n"], row["role"]) == (x, n, "veto")
            assert row["lower"] == pytest.approx(stats.beta.ppf(0.025, x, n - x + 1), abs=1e-12)
            assert row["upper"] == pytest.approx(stats.beta.ppf(0.975, x + 1, n - x), abs=1e-12)
            assert cand.vetoes[c] == (row["lower"] > 0.075) and row["pass"] == ("fail" if cand.vetoes[c] else "pass")
        assert cand.qualifies == (cand.a and all(cand.b.values()) and not any(cand.vetoes.values()))
        assert one(res, "candidate", window=w)["pass"] == ("pass" if cand.qualifies else "fail")
    near, far = (res.detail["candidates"][w] for w in R.CANDIDATES)
    assert near.a and not far.a and near.b == far.b == {"H0_null": False, "H0_late": True, "H0_select": False}
    assert far.vetoes == {"H0_null": False, "H0_late": False, "H0_select": True} and not any(near.vetoes.values())
    assert res.value == 0.1 and res.outcome == "evaluated" and res.reason == ""    # (b) fails at 0.05
    assert res.oc[R.OC_VETO]["H0_late"] == pytest.approx(stats.binom.sf(I.min_vetoing_count(300, 0.075) - 1, 300, 0.05))
    assert res.oc[R.OC_CALIBRATED]["H0_null"] == I.bradley_probabilities(60, 0.05, summary.BRADLEY_BAND)["calibrated"]


def test_lambda_switch_tie_and_lower_limit_zero():
    assert R.lambda_window(paired(decisions(gain=(0.05,))), B=50).value == 0.05
    res = R.lambda_window(paired(decisions(gain=(0.2,))), B=50)
    assert res.value == 0.2 and res.rows["value"].unique().tolist() == ["0.2"]
    assert res.detail["qualifies"] == {0.05: False, 0.2: True}
    assert one(res, "(a)", window=0.05)["lower"] == 0.0 and one(res, "(a)", window=0.05)["pass"] == "fail"
    res = R.lambda_window(paired(decisions(gain=(0.05, 0.2))), B=50)        # both lower limits are 1: the tie
    assert res.value == 0.05 and [res.detail["candidates"][w].gain_lower for w in R.CANDIDATES] == [1.0, 1.0]
    assert "tie" in one(res, "entry")["note"]
    d = decisions(gain=(0.05, 0.2))
    for c in ALT:
        d[(c, 0.05)] = [1, 0] * 10                      # power 0.5 at 0.05 against 1 at 0.2
    res = R.lambda_window(paired(d), B=200)
    assert res.detail["qualifies"] == {0.05: True, 0.2: True} and res.value == 0.2
    for c in ALT:
        d[(c, 0.05)], d[(c, 0.2)] = d[(c, 0.2)], d[(c, 0.05)]
    assert R.lambda_window(paired(d), B=200).value == 0.05
    res = R.lambda_window(paired(decisions()), B=50)                        # equal decisions: 0.1 stays
    assert res.value == 0.1 and res.outcome == "evaluated" and res.detail["qualifies"] == {0.05: False, 0.2: False}


@pytest.mark.parametrize("discordant, upper, passes", [(4, 0.02, True), (5, 0.025, False), (6, 0.0275, False)])
def test_lambda_size_margin(discordant, upper, passes):
    d = decisions(gain=(0.05,))
    for w in W:
        d[("H0_null", w)] = [0] * 400
    d[("H0_null", 0.05)] = [1] * discordant + [0] * (400 - discordant)
    assert recompute(d, 0.05)[2]["H0_null"] == upper                        # 5 of 400: exactly 0.025
    res = R.lambda_window(paired(d))
    row = one(res, "(b)", window=0.05, cell_id="H0_null")
    assert row["upper"] == upper and row["pass"] == ("pass" if passes else "fail")
    assert row["estimate"] == discordant / 400 and res.value == (0.05 if passes else 0.1)
    assert one(res, "veto", window=0.05, cell_id="H0_null")["pass"] == "pass"


@pytest.mark.parametrize("x, vetoes", [(13, False), (14, True)])
def test_lambda_veto_by_one_cell(x, vetoes):
    d = decisions(100, 20, gain=(0.05,))
    for w in W:                                         # the same datasets reject at every window: (b) holds
        d[("H0_late", w)] = [1] * x + [0] * (100 - x)
    assert (stats.beta.ppf(0.025, x, 100 - x + 1) > 0.075) == vetoes
    res = R.lambda_window(paired(d), B=50)
    cand = res.detail["candidates"][0.05]
    assert cand.a and all(cand.b.values()) and cand.vetoes == {"H0_null": False, "H0_late": vetoes,
                                                               "H0_select": False}
    assert one(res, "veto", window=0.05, cell_id="H0_late")["pass"] == ("fail" if vetoes else "pass")
    assert one(res, "(b)", window=0.05, cell_id="H0_late")["pass"] == "pass"
    assert res.value == (0.1 if vetoes else 0.05)


def test_lambda_failures_decide():
    d = decisions(gain=(0.05,))
    d[("H1_0.05", 0.05)] = [None] * 20                  # failed at L' in an alternative cell: no power there
    res = R.lambda_window(paired(d), B=50)
    assert res.value == 0.1 and not res.detail["candidates"][0.05].a
    d = decisions(gain=(0.05,))
    for c in ALT:
        d[(c, 0.1)] = [None] * 20                       # failed at 0.1 in the alternative cells: rejections there
    assert R.lambda_window(paired(d), B=50).detail["candidates"][0.05].gain == 0.0
    d = decisions(100, 20, gain=(0.05,))
    d[("H0_null", 0.05)] = [None] * 30 + [0] * 70       # failed at L' in a null cell: rejections
    cand = R.lambda_window(paired(d), B=200).detail["candidates"][0.05]
    assert not cand.b["H0_null"] and cand.vetoes["H0_null"] and cand.veto_rate["H0_null"].x == 30
    d = decisions(100, 20, gain=(0.05,))
    d[("H0_null", 0.05)] = [1] * 10 + [0] * 90
    d[("H0_null", 0.1)] = [None] * 10 + [0] * 90        # failed at 0.1 in a null cell: no rejection there
    cand = R.lambda_window(paired(d), B=200).detail["candidates"][0.05]
    assert cand.increase["H0_null"][0] == 0.1 and not cand.b["H0_null"]
    d[("H0_null", 0.1)] = [1] * 10 + [0] * 90           # the same datasets reject at 0.1: no increase
    assert R.lambda_window(paired(d), B=200).detail["candidates"][0.05].b["H0_null"]


def test_lambda_unevaluable_and_table_errors():
    d = decisions(gain=(0.05,))
    full = paired(d)
    res = R.lambda_window(full[full["cell"] != "H0_late"], B=50)            # an absent cell
    assert (res.value, res.outcome, res.reason) == (0.1, "unevaluable", "H0_late: no row in the tables")
    assert set(res.rows["outcome"]) == {"unevaluable"} and set(res.rows["value"]) == {"0.1"}
    assert res.rows.loc[res.rows["clause"].isin(["entry", "candidate"]), "status"].tolist() == ["unevaluable"] * 3
    assert one(res, "(a)", window=0.05)["note"].startswith("not computed") and not res.detail["candidates"]
    assert one(res, "veto", window=0.05, cell_id="H0_null")["n"] == 20      # the cells present keep their counts
    assert one(res, "veto", window=0.05, cell_id="H0_late")["note"] == R.ABSENT
    res = R.lambda_window(full[~((full["cell"] == "H1_0.10") & (full["window"] == 0.2))], B=50)
    assert res.reason == "H1_0.10: no row at window 0.2" and res.value == 0.1
    res = R.lambda_window(full[~((full["cell"] == "H0_null") & (full["window"] == 0.1) & (full["replicate"] == 3))])
    assert res.reason.startswith("H0_null: the datasets differ between the windows (20 at 0.05, 19 at 0.1")
    stated = pd.DataFrame([{"entry": 4, "cell_id": "H0_select", "role": "named", "window": w, "R": 41} for w in W])
    res = R.lambda_window(full, stated, B=50)                               # 20 of 41 datasets decided
    assert res.outcome == "unevaluable" and res.value == 0.1
    assert res.reason == "H0_select: n_decided 20 of R 41 (decided fraction below 0.5)"
    assert one(res, "candidate", window=0.05)["pass"] == "pass" and res.detail["qualifies"][0.05]
    assert one(res, "(b)", window=0.05, cell_id="H0_select")["R"] == 41
    stated["R"] = 40                                                        # exactly half: read
    assert R.lambda_window(full, stated, B=50).value == 0.05
    assert R.lambda_window(None).outcome == "unevaluable" and R.lambda_window(full.iloc[:0]).value == 0.1
    with pytest.raises(ValueError, match="more than one row"):
        R.lambda_window(pd.concat([full, full.iloc[:1]]), B=5)
    bad = full.copy()
    bad.loc[0, "decision"] = 2
    with pytest.raises(ValueError, match="not 0 or 1"):
        R.lambda_window(bad, B=5)
    with pytest.raises(ValueError, match="lacks the columns"):
        R.lambda_window(full.drop(columns="failed"), B=5)
    blank = full.copy()                                 # a row without a decision is a failure
    blank.loc[(blank["cell"] == "H0_null") & (blank["window"] == 0.05) & (blank["replicate"] < 2), "decision"] = np.nan
    assert R.lambda_window(blank, B=5).detail["failures"][("H0_null", 0.05)] == 2


# ----------------------------------------------------------------------------- rules 5 and 6
def test_pooled_cell_against_korn_graubard_and_the_formula():
    x, m = [0, 3, 1, 0, 2, 5], [10, 12, 8, 0, 9, 11]
    lost, failed = [0, 1, 1, 0, 0, 2], [1, 0, 0, 0, 2, 0]
    table = pd.DataFrame(cell(5, R.POOL, "named", x, m, lost=lost, failed=failed))
    got = R.pooled_cell(table, 5, R.POOL, "named", 0.1)
    events = np.array(x) + np.array(failed)             # a failed pair is an event among the m tests
    kg = I.korn_graubard(events, m)
    c = got.columns
    assert (c["lower"], c["upper"], c["n_eff"], c["design_effect"]) == (kg.lower, kg.upper, kg.n_eff, kg.design_effect)
    N, X = sum(m), int(events.sum())
    p = X / N
    used = [(a, b) for a, b in zip(events, m) if b >= 1]
    v = len(used) / (len(used) - 1) * sum((a - p * b) ** 2 for a, b in used) / N ** 2
    n_eff = min(N, p * (1 - p) / v)
    assert c["n_eff"] == pytest.approx(n_eff) and c["design_effect"] == pytest.approx(N / n_eff)
    assert c["lower"] == pytest.approx(stats.beta.ppf(0.025, p * n_eff, n_eff - p * n_eff + 1))
    assert c["upper"] == pytest.approx(stats.beta.ppf(0.975, p * n_eff + 1, n_eff - p * n_eff))
    assert (c["R"], c["n_decided"], c["n_untestable"], c["n_tests"], c["x"], c["n"]) == (6, 5, 1, 50, 14, 50)
    assert (c["n_failed"], c["n_events"], c["n_not_estimable"], c["design"]) == (3, 11, 4, MIMIC)
    assert c["rate"] == 14 / 50 and c["rate_without_failures"] == 11 / 47
    assert c["rate_without_not_estimable"] == 10 / 46 and c["decided_fraction"] == 5 / 6
    assert R.pooled_cell(table, 5, R.POOL, "named", 0.1, [{"entry": 5, "cell_id": R.POOL, "role": "named",
                                                           "window": 0.1, "R": 9}]).R == 9
    assert R.pooled_cell(table, 6, R.POOL, "named", 0.1) is None
    assert R.pooled_cell(table, 5, R.POOL, "veto", 0.1) is None and R.pooled_cell(None, 5, R.POOL, "named", 0.1) is None
    with pytest.raises(ValueError, match="n_not_estimable <= x <= m - n_failed"):
        R.pooled_cell(pd.DataFrame(cell(5, R.POOL, "named", [3], [3], failed=[1])), 5, R.POOL, "named", 0.1)
    with pytest.raises(ValueError, match="more than one row"):
        R.pooled_cell(pd.concat([table, table]), 5, R.POOL, "named", 0.1)


def boundary(datasets: int, m: int, side: str) -> int:
    """The smallest number of events, spread evenly, at which the Korn-Graubard upper limit exceeds 0.075
    ('upper') or the lower limit does ('lower')."""
    for k in range(1, datasets * m):
        kg = I.korn_graubard(spread(k, datasets), [m] * datasets)
        if (kg.upper if side == "upper" else kg.lower) > 0.075:
            return k
    raise AssertionError


def test_m7_calls_and_the_pooled_limit():
    res = R.m7_calls(pooled())
    assert (res.value, res.outcome, res.reason, res.protected) == ("calls", "evaluated", "", "descriptive")
    assert res.detail["members"] == {"B_plasma": "calls", "mono_macro": "descriptive", "AT2_AT1": "descriptive"}
    assert res.detail["precondition"] is True and res.detail["vetoing"] == ()
    donors = res.rows[res.rows["clause"] == "(i)"]
    assert donors["candidate"].tolist() == ["B_plasma", "mono_macro", "AT2_AT1"]
    assert donors["pass"].tolist() == ["pass", "fail", "fail"] and donors["note"].iloc[0] == "11 of 16 donors"
    named = res.rows[res.rows["role"] == "named"]
    assert len(named) == 1 and named["cell_id"].iloc[0] == "pool" and named["clause"].iloc[0] == "(ii)"
    veto = res.rows[res.rows["role"] == "veto"]
    assert veto["cell_id"].tolist() == list(R.M7_VETO_CELLS) and set(veto["pass"]) == {"pass"}
    assert veto["design"].tolist() == [MIMIC] * 8 + [FULL] and set(res.rows["window"].dropna()) == {0.1}
    k = boundary(40, 64, "upper")                       # both sides of 0.075 for the pooled upper limit
    for events, value in ((k - 1, "calls"), (k, "descriptive")):
        res = R.m7_calls(pooled(**{"5_pool": cell(5, R.POOL, "named", spread(events, 40), [64] * 40)}))
        row = one(res, "(ii)")
        kg = I.korn_graubard(spread(events, 40), [64] * 40)
        assert (row["upper"], row["rate"], row["n_tests"]) == (kg.upper, events / 2560, 2560)
        assert (row["upper"] <= 0.075) == (value == "calls") and row["pass"] == ("pass" if value == "calls" else "fail")
        assert res.value == value and res.outcome == "evaluated" and res.detail["pooled_pass"] == (value == "calls")
    assert res.oc[R.OC_POOLED_NOMINAL] == R.p_pass(kg.n_eff, 0.05)
    quiet = math.prod(1 - R.p_veto(c.rate.n_eff, 0.05) for c in res.detail["veto"].values())
    assert res.oc[R.OC_NO_VETO] == pytest.approx(quiet) and len(res.detail["veto"]) == 9
    assert res.oc[R.OC_CALLS_NOMINAL] == pytest.approx(R.p_pass(kg.n_eff, 0.05) * quiet)
    shown = res.rows[res.rows["clause"] == R.C_OC]
    assert shown["decision"].tolist() == list(res.oc) and shown["operating_characteristic"].tolist() == list(
        res.oc.values())


@pytest.mark.parametrize("key, name", [("5_M_hill02_pulse", "M_hill02.pulse"), ("5_fullmimic", "fullmimic")])
def test_m7_veto_by_one_cell(key, name):
    m, design = (64, FULL) if name == "fullmimic" else (8, MIMIC)
    k = boundary(40, m, "lower")
    for events, vetoes in ((k - 1, False), (k, True)):
        res = R.m7_calls(pooled(**{key: cell(5, name, "veto", spread(events, 40), [m] * 40, design=design)}))
        row = res.rows[(res.rows["role"] == "veto") & (res.rows["cell_id"] == name)].iloc[0]
        assert row["lower"] == I.korn_graubard(spread(events, 40), [m] * 40).lower
        assert (row["lower"] > 0.075) == vetoes and row["pass"] == ("fail" if vetoes else "pass")
        assert res.value == ("descriptive" if vetoes else "calls") and res.outcome == "evaluated"
        assert res.detail["vetoing"] == ((name,) if vetoes else ()) and res.detail["pooled_pass"] is True
        assert (name in one(res, "entry")["note"]) == vetoes


def test_m7_veto_cells_without_an_interval_and_the_decided_fraction():
    none = cell(5, "M_aff.sigmoid", "veto", [0] * 40, [0] * 40)             # no test: no veto
    lone = cell(5, "M_aff.pulse", "veto", [8] + [0] * 39, [8] + [0] * 39)   # one dataset with tests, all events
    few = cell(5, "M_ident.pulse", "veto", [0, 1] + [0] * 38, [8, 8] + [0] * 38)   # exempt from the fraction
    res = R.m7_calls(pooled(**{"5_M_aff_sigmoid": none, "5_M_aff_pulse": lone, "5_M_ident_pulse": few}))
    assert res.value == "calls" and res.outcome == "evaluated"
    veto = res.rows[res.rows["role"] == "veto"].set_index("cell_id")
    assert veto.loc["M_aff.sigmoid", "note"] == "no veto: no tests (N = 0)"
    assert veto.loc["M_aff.sigmoid", "pass"] == veto.loc["M_aff.pulse", "pass"] == "pass"
    assert veto.loc["M_aff.pulse", "note"].startswith("no veto: fewer than 2") and veto.loc["M_aff.pulse", "rate"] == 1
    assert veto.loc["M_ident.pulse", "n_decided"] == 2 and math.isnan(veto.loc["M_aff.sigmoid", "upper"])
    for tested, outcome in ((19, "unevaluable"), (20, "evaluated")):        # the named cell: below half, half
        x, m = [2] * tested + [0] * (40 - tested), [64] * tested + [0] * (40 - tested)
        res = R.m7_calls(pooled(**{"5_pool": cell(5, R.POOL, "named", x, m)}))
        assert res.outcome == outcome and res.value == ("calls" if tested == 20 else "descriptive")
        assert one(res, "(ii)")["pass"] == "pass" and one(res, "(ii)")["n_decided"] == tested
    assert R.m7_calls(pooled(**{"5_pool": cell(5, R.POOL, "named", [2] * 19 + [0] * 21, [64] * 19 + [0] * 21)})
                      ).reason == "pool: n_decided 19 of R 40 (decided fraction below 0.5)"
    stated = [{"entry": 5, "cell_id": R.POOL, "role": "named", "window": 0.1, "R": 81}]
    assert R.m7_calls(pooled(), counts=stated).outcome == "unevaluable"     # R of the input table
    stated[0]["R"] = 80
    assert R.m7_calls(pooled(), counts=stated).value == "calls"
    res = R.m7_calls(pooled(**{"5_pool": None}))                            # an absent named cell
    assert (res.value, res.outcome, res.reason) == ("descriptive", "unevaluable", "pool: no row at window 0.1")
    assert one(res, "(ii)")["note"] == R.ABSENT and one(res, "(ii)")["pass"] == "" and not res.oc
    assert one(res, "entry")["status"] == "unevaluable" and res.detail["pooled_pass"] is None
    res = R.m7_calls(pooled(**{"5_fullmimic": None}))                       # an absent veto cell
    assert res.outcome == "unevaluable" and res.reason == "fullmimic (veto): no row at window 0.1"
    assert one(res, "(ii)")["pass"] == "pass" and res.value == "descriptive"
    assert R.m7_calls(None).outcome == "unevaluable" and len(R.m7_calls(None).detail["missing"]) == 10


def test_m7_not_estimable_and_failed_pairs_are_events():
    x = spread(64, 40)                                  # 64 of 2,560 pairs not covered: 0.025
    assert R.m7_calls(pooled(**{"5_pool": cell(5, R.POOL, "named", x, [64] * 40)})).value == "calls"
    lost = [8] * 40                                     # 320 more pairs, not estimable: counted as not covered
    res = R.m7_calls(pooled(**{"5_pool": cell(5, R.POOL, "named", [a + 8 for a in x], [64] * 40, lost=lost)}))
    row = one(res, "(ii)")
    assert res.value == "descriptive" and row["pass"] == "fail" and row["rate"] == 384 / 2560
    assert row["rate_without_not_estimable"] == 64 / 2240 and row["n_not_estimable"] == 320
    res = R.m7_calls(pooled(**{"5_pool": cell(5, R.POOL, "named", x, [64] * 40, failed=[8] * 40)}))
    row = one(res, "(ii)")                              # 320 failed pairs: events among the 2,560 tests
    assert res.value == "descriptive" and (row["x"], row["n_events"], row["n_failed"]) == (384, 64, 320)
    assert row["rate"] == 384 / 2560 and row["rate_without_failures"] == 64 / 2240


def test_theta_s_role():
    table = pooled()
    res = R.theta_s_role(table, calls="calls")
    assert (res.value, res.outcome, res.protected) == ("tested", "evaluated", "descriptive")
    assert res.detail["members"]["B_plasma"] == "tested" and res.detail["members"]["AT2_AT1"] == "descriptive"
    named = res.rows[res.rows["role"] == "named"]
    assert named["cell_id"].tolist() == ["landmark_pool"] and named["clause"].tolist() == ["(i)"]
    assert res.rows.loc[res.rows["role"] == "veto", "cell_id"].tolist() == list(R.PULSE_CELLS)
    assert one(res, "reported")["cell_id"] == "landmark_sigmoid" and one(res, "reported")["role"] == ""
    assert one(res, "reported")["n_tests"] == 640 and one(res, "reported")["rate"] == 20 / 640
    assert res.oc[R.OC_TESTED_NOMINAL] == pytest.approx(res.oc[R.OC_POOLED_NOMINAL] * res.oc[R.OC_NO_VETO])
    for calls in ("descriptive", R.m7_calls(pooled(**{"5_pool": None}))):   # rule 5 'descriptive' or unevaluable
        res = R.theta_s_role(table, calls=calls)
        assert (res.value, res.outcome) == ("descriptive", "evaluated") and res.detail["pooled_pass"] is True
        assert one(res, "(i)")["pass"] == "pass" and one(res, "rule 5")["pass"] == "fail"
        assert set(res.rows.loc[res.rows["role"] == "veto", "pass"]) == {"pass"}
        assert "rule 5" in one(res, "entry")["note"]
    k = boundary(40, 32, "upper")                       # the pooled landmark rate, both sides of 0.075
    for events, value in ((k - 1, "tested"), (k, "descriptive")):
        over = {"6_landmark_pool": cell(6, R.LANDMARK_POOL, "named", spread(events, 40), [32] * 40)}
        res = R.theta_s_role(pooled(**over), calls="calls")
        assert res.value == value and one(res, "(i)")["upper"] == I.korn_graubard(spread(events, 40), [32] * 40).upper
    k = boundary(40, 8, "lower")                        # a pulse cell, both sides
    for events, value in ((k - 1, "tested"), (k, "descriptive")):
        over = {"6_M_aff_pulse": cell(6, "M_aff.pulse", "veto", spread(events, 40), [8] * 40)}
        res = R.theta_s_role(pooled(**over), calls="calls")
        assert res.value == value and res.detail["vetoing"] == (("M_aff.pulse",) if value == "descriptive" else ())
    over = {"6_M_aff_pulse": cell(6, "M_aff.pulse", "veto", [0] * 40, [0] * 40),            # no test: no veto
            "6_landmark_sigmoid": cell(6, R.LANDMARK_SIGMOID, "reported", [16] * 40, [16] * 40)}   # read by no clause
    res = R.theta_s_role(pooled(**over), calls="calls")
    assert res.value == "tested" and one(res, "reported")["rate"] == 1.0
    res = R.theta_s_role(pooled(**{"6_landmark_sigmoid": None}), calls="calls")
    assert res.value == "tested" and one(res, "reported")["note"] == R.ABSENT
    res = R.theta_s_role(pooled(**{"6_landmark_pool": None}), calls="calls")
    assert (res.value, res.outcome, res.reason) == ("descriptive", "unevaluable", "landmark_pool: no row at window 0.1")
    x, m = [1] * 19 + [0] * 21, [32] * 19 + [0] * 21
    res = R.theta_s_role(pooled(**{"6_landmark_pool": cell(6, R.LANDMARK_POOL, "named", x, m)}), calls="calls")
    assert res.outcome == "unevaluable" and one(res, "(i)")["pass"] == "pass" and res.value == "descriptive"
    assert R.theta_s_role(pooled(**{"6_M_ident_pulse": None}), calls="calls").outcome == "unevaluable"
    with pytest.raises(ValueError):
        R.theta_s_role(table, calls="tested")


def test_rules_5_and_6_read_the_chosen_window_only():
    bad = {"5_pool": cell(5, R.POOL, "named", [2] * 40, [64] * 40, windows=(0.05,))
           + cell(5, R.POOL, "named", [32] * 40, [64] * 40, windows=(0.1, 0.2)),
           "6_M_aff_pulse": cell(6, "M_aff.pulse", "veto", [0, 1] * 20, [8] * 40, windows=(0.05,))
           + cell(6, "M_aff.pulse", "veto", [8] * 40, [8] * 40, windows=(0.1, 0.2))}
    table = pooled(**bad)
    at = {w: R.m7_calls(table, w) for w in W}
    assert [at[w].value for w in W] == ["calls", "descriptive", "descriptive"]
    assert set(at[0.05].rows["window"].dropna()) == {0.05} and at[0.05].detail["window"] == 0.05
    assert [R.theta_s_role(table, w, "calls").value for w in W] == ["tested", "descriptive", "descriptive"]
    tables = {R.POOLED: table, R.PAIRED: paired(decisions(gain=(0.05,)))}
    res = R.evaluate(tables, B=50)                      # rule 4 gives 0.05
    assert [res[k].value for k in (4, 5, 6)] == [0.05, "calls", "tested"]
    tables[R.PAIRED] = paired(decisions())              # rule 4 keeps 0.1
    res = R.evaluate(tables, B=50)
    assert [res[k].value for k in (4, 5, 6)] == [0.1, "descriptive", "descriptive"]
    assert [res[k].outcome for k in (4, 5, 6)] == ["evaluated"] * 3
    res = R.evaluate({R.POOLED: table}, B=50)           # rule 4 unevaluable: the protected window 0.1
    assert res[4].outcome == "unevaluable" and res[5].detail["window"] == 0.1 and res[5].outcome == "evaluated"
    with pytest.raises(ValueError):
        R.m7_calls(table, 0.3)


# ----------------------------------------------------------------------------- order, files
def test_evaluate_is_deterministic_and_ignores_the_row_order():
    d = decisions(30, 20, gain=(0.2,))
    d[("H0_null", 0.2)] = [1, 0, None] * 10
    d[("H1_0.05", 0.2)] = [1, 1, 0, None] * 5
    tables = {R.PAIRED: paired(d), R.POOLED: pooled()}
    first, again = R.evaluate(tables), R.evaluate(tables)
    shuffled = R.evaluate({k: t.sample(frac=1.0, random_state=3) for k, t in tables.items()})
    for k in (4, 5, 6):
        pd.testing.assert_frame_equal(first[k].rows, again[k].rows)
        pd.testing.assert_frame_equal(first[k].rows, shuffled[k].rows)
        assert list(first[k].rows.columns) == R.COLUMNS
    assert list(first) == [4, 5, 6]


def test_an_empty_folder_and_the_file(tmp_path):
    assert R.read_tables(tmp_path) == {}
    res = R.evaluate(R.read_tables(tmp_path))
    assert [res[k].value for k in (4, 5, 6)] == [0.1, "descriptive", "descriptive"]
    assert [res[k].outcome for k in (4, 5, 6)] == ["unevaluable"] * 3 and not any(res[k].evaluated for k in res)
    path = R.write(res, tmp_path / "out" / f"{R.OUTCOMES}.csv")
    assert path == tmp_path / "out" / "sim_leadlag_switch_outcomes.csv"
    out = pd.read_csv(path)
    assert list(out.columns) == R.COLUMNS and set(out["outcome"]) == {"unevaluable"} and out["reason"].notna().all()
    assert out.groupby("entry")["value"].first().tolist() == ["0.1", "descriptive", "descriptive"]

    d = decisions(gain=(0.05,))
    d[("H1_0.10", 0.1)] = [None, 1] + [0] * 18
    paired(d).to_csv(tmp_path / f"{R.PAIRED}.csv", index=False)
    pooled().to_csv(tmp_path / f"{R.POOLED}.csv", index=False)
    pd.DataFrame([{"entry": 5, "cell_id": R.POOL, "role": "named", "method": "M7", "window": w, "decision": "text",
                   "R": 40} for w in W]).to_csv(tmp_path / f"{R.SWITCH_INPUTS}.csv", index=False)
    read = R.read_tables(tmp_path)
    assert set(read) == {R.PAIRED, R.POOLED, R.SWITCH_INPUTS} and "H1_0.10" in set(read[R.PAIRED]["cell"])
    res = R.evaluate(read, B=100)
    memory = R.evaluate({R.PAIRED: paired(d), R.POOLED: pooled()}, B=100)
    for k in (4, 5, 6):
        pd.testing.assert_frame_equal(res[k].rows, memory[k].rows)
    assert [res[k].value for k in (4, 5, 6)] == [0.05, "calls", "tested"]
    plain = pd.read_csv(R.write(res, tmp_path / "plain.csv"), keep_default_na=False)
    noted = pd.read_csv(R.write(res, tmp_path / "noted.csv", note="written from an incomplete run"),
                        keep_default_na=False)
    assert len(plain) == len(noted) == sum(len(res[k].rows) for k in res)
    assert all(n == "written from an incomplete run" or n.endswith("; written from an incomplete run")
               for n in noted["note"])
    assert plain.drop(columns="note").equals(noted.drop(columns="note")) and (plain["note"] != noted["note"]).all()
    assert plain["entry"].tolist() == sorted(plain["entry"]) and set(plain["outcome"]) == {"evaluated"}
    assert plain.loc[plain["entry"] == 4, "value"].astype(str).unique().tolist() == ["0.05"]
    assert (plain[plain["role"] == "named"].groupby("entry").size().tolist()) == [8, 1, 1]
    assert set(plain["role"]) == {"", "named", "veto"} and set(plain["pass"]) == {"", "pass", "fail"}
