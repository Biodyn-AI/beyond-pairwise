"""Tests of the summary tables of the C4 simulation (``sagmb.sim.assoc.tables``).

Every count, rate, limit, label and mean of hand-made record rows is recomputed here by hand, by a loop or by
scipy.  The cells are cells of the design with a small R; no dataset is simulated.
"""
from __future__ import annotations

import csv
import dataclasses
import io
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sagmb import common
from sagmb.sim import intervals, store
from sagmb.sim.assoc import design as D
from sagmb.sim.assoc import replicate as RP
from sagmb.sim.assoc import rules
from sagmb.sim.assoc import tables as T

SIZES = {5: (9399.0, 1.0e6, 2.0e5), 8: (9390.0, 1.0e6, 2.0e5), 12: (8655.0, 9.0e5, 1.8e5), 16: (5119.0, 5.0e5, 1.0e5)}
E4 = {J: s[0] for J, s in SIZES.items()}
A_NULL = "arm=A,rho=0,rel_x=0.25,rel_y=0.25,omega=0"            # with the bootstrap, class D
A_CLAIM = "arm=A,rho=0.2,rel_x=0.5,rel_y=0.5,omega=0"           # with the bootstrap, class D
A_POINT = "arm=A,rho=0.3,rel_x=0.5,rel_y=0.5,omega=0"           # point only, class P
C_BOOT = "arm=C,rho=0.2,rel_x=0.5,rel_y=0.5"                    # with the bootstrap, class P
B_NULL, B_CLAIM = "arm=B,rho=0,rel_x=0.5,rel_y=0.5", "arm=B,rho=0.2,rel_x=0.5,rel_y=0.5"
E_CLAIM = "arm=E,rho=0.2,rel_x=0.5,rel_y=0.5,pi=0.1"
H_NULL, H_CLAIM = "arm=H,rho=0,rel=0.5", "arm=H,rho=0.2,rel=0.5"
FAILED = "failed: LinAlgError"


def cell(cell_id: str, R: int | None = None) -> D.Cell:
    c = D.cell(cell_id, E4)
    return c if R is None else dataclasses.replace(c, R=R)


def rec(r: int, method: str, unit: str = "", status: str = "ok", **values) -> dict:
    """A record row with every column of the store; a column without a value is missing."""
    assert not set(values) - set(RP.COLUMNS), set(values) - set(RP.COLUMNS)
    row = {c: "" if c in RP.TEXT_COLUMNS else math.nan if c in RP.FLOAT_COLUMNS else None for c in RP.COLUMNS}
    row.update(replicate=r, method=method, unit=unit, status=status, **values)
    return row


def group(method: str, n: int, unit: str = "", **columns) -> pd.DataFrame:
    """n typed record rows of one method; a column is a scalar or a sequence of n values."""
    rows = []
    for r in range(n):
        values = {k: (v[r] if isinstance(v, (list, tuple, np.ndarray)) else v) for k, v in columns.items()}
        rows.append(rec(r, method, unit, values.pop("status", "ok"), **values))
    return RP.typed(rows)


def ones(k: int, n: int) -> list[int]:
    return [1] * k + [0] * (n - k)


def pick(rows: list[dict], quantity: str, candidate: float | None = None) -> dict:
    found = [r for r in rows if r["quantity"] == quantity
             and (math.isnan(r["candidate"]) if candidate is None else r["candidate"] == candidate)]
    assert len(found) == 1, (quantity, candidate, len(found))
    return found[0]


def quantities(rows: list[dict]) -> set[str]:
    return {r["quantity"] for r in rows}


def cp(x: int, n: int) -> tuple[float, float]:
    """Clopper-Pearson 95% limits by the Beta quantiles of scipy."""
    return (0.0 if x == 0 else float(stats.beta.ppf(0.025, x, n - x + 1)),
            1.0 if x == n else float(stats.beta.ppf(0.975, x + 1, n - x)))


def same_rate(row: dict, x: int, n: int) -> None:
    assert (row["x"], row["n"]) == (x, n)
    if n == 0:
        assert all(math.isnan(row[k]) for k in ("value", "lo", "hi")) and row["interval"] == ""
        return
    assert row["value"] == pytest.approx(x / n, rel=1e-13) and row["interval"] == "Clopper-Pearson"
    assert (row["lo"], row["hi"]) == pytest.approx(cp(x, n), rel=1e-10, abs=1e-14)


def word(x: int, n: int, row_class: str = "D") -> str:
    """The label of a rate with nominal level 0.05, from scipy's limits."""
    if n == 0:
        return "none"
    lo, hi = cp(x, n)
    if lo >= 0.025 and hi <= 0.075:
        return "calibrated" if row_class == "D" else f"within the band at R = {n}"
    if lo > 0.075:
        return "anti-conservative"
    if hi < 0.025:
        return "conservative"
    return "unclear" if row_class == "D" and n >= 1000 else f"not resolved at R = {n}"


def mean_limits(v) -> tuple[float, float, float]:
    v = np.asarray(v, dtype=float)
    half = 1.96 * math.sqrt(sum((v - v.mean()) ** 2) / (v.size - 1)) / math.sqrt(v.size)
    return float(v.mean()), float(v.mean() - half), float(v.mean() + half)


def same_mean(row: dict, v) -> None:
    assert row["n"] == len(v)
    assert (row["value"], row["lo"], row["hi"]) == pytest.approx(mean_limits(v), rel=1e-12, abs=1e-15)


def boot_p(n: int, **columns) -> pd.DataFrame:
    """n rows of a bootstrapped P with every decision; the keyword columns replace the defaults."""
    base = dict(truth=0.0, rhohat=0.01, z_hat=math.atanh(0.01), clipped=0, rel_x=0.3, rel_y=0.3, B=500,
                n_relstar_x=0, n_relstar_y=0, n_relstar_any=0, covered=1, assoc_claim=0, eq_claim_01=0, eq_claim=0,
                eq_claim_03=0, eq_claim_a3=0, se_boot=0.05, se_0=0.04, deff=2.0, rel_star_x_all=0.29,
                rel_star_y_all=0.31)
    method = columns.pop("method", "P")
    return group(method, n, columns.pop("unit", ""), **{**base, **columns})


# ----------------------------------------------------------------------------
# The metrics table, quantity by quantity
# ----------------------------------------------------------------------------


def test_mean_bias_rmse_and_sd_with_their_limits_and_the_failure_share():
    rho = [0.1, 0.3, 0.2, 0.4]
    rows = [rec(r, "N2", truth=0.25, rhohat=v, z_hat=math.atanh(v)) for r, v in enumerate(rho)]
    rows.append(rec(4, "N2", status="no finite rhohat", truth=0.25))
    out = T.method_rows(cell(A_POINT), "", "N2", RP.typed(rows))
    sd = math.sqrt((0.15 ** 2 + 0.05 ** 2 + 0.05 ** 2 + 0.15 ** 2) / 3)
    m, b = pick(out, "mean_rhohat"), pick(out, "bias")
    assert (m["R"], m["n"], m["n_failed"], m["class"], m["cell_id"]) == (5, 4, 1, "P", A_POINT)
    assert (m["value"], m["lo"], m["hi"]) == pytest.approx((0.25, 0.25 - 0.98 * sd, 0.25 + 0.98 * sd), rel=1e-12)
    assert (b["value"], b["lo"], b["hi"]) == pytest.approx((0.0, -0.98 * sd, 0.98 * sd), abs=1e-14)
    e2 = (np.arctanh(rho) - math.atanh(0.25)) ** 2
    mse, lo, hi = mean_limits(e2)
    r = pick(out, "rmse_z")
    assert (r["value"], r["lo"], r["hi"]) == pytest.approx((math.sqrt(mse), math.sqrt(max(lo, 0.0)), math.sqrt(hi)))
    s = pick(out, "sd_z")
    assert s["value"] == pytest.approx(np.std(np.arctanh(rho), ddof=1)) and math.isnan(s["lo"]) and s["n"] == 4
    same_rate(pick(out, "failure"), 1, 5)
    # the cell is at rho = 0.3: only the claim rate at Delta = 0.3 is nominal (no decision here: 'none')
    assert {row["quantity"]: row["label"] for row in out if row.get("label")} == {"eq_claim_03": "none"}
    assert {"eq_claim_01", "eq_claim_02", "eq_claim_03", "eq_claim_a3"} <= quantities(out)
    assert not {"non_coverage", "assoc_claim", "orthogonal", "clipped", "rms_se"} & quantities(out)


def test_which_decisions_a_method_has_and_which_rates_are_nominal():
    def names(cell_id, method, pair=""):
        return [(q, nominal) for q, _, nominal in T.decisions_of(cell(cell_id), pair, method)]

    eq = [("eq_claim_01", False), ("eq_claim_02", False), ("eq_claim_03", False), ("eq_claim_a3", False)]
    assert names(A_NULL, "P") == [("non_coverage", True), ("assoc_claim", True)] + eq
    assert names(A_NULL, "P-pig50") == names(A_NULL, "P") == names(A_NULL, "N3")
    assert names(A_NULL, "N1") == [("non_coverage", True), ("assoc_claim", True)] and names(A_NULL, "N2") == eq
    assert names(A_POINT, "P") == [] and names(A_NULL, "P-split") == [] and names(A_NULL, "MoM") == []
    claim = [("eq_claim_01", False), ("eq_claim_02", True), ("eq_claim_03", False), ("eq_claim_a3", False)]
    assert names(A_CLAIM, "P") == [("non_coverage", True), ("assoc_claim", False)] + claim
    assert names(H_CLAIM, "P", "LM") == names(A_CLAIM, "P") and names(E_CLAIM, "P-latent") == names(A_CLAIM, "P")
    assert names("arm=A,rho=0.1,rel_x=0.5,rel_y=0.5,omega=0", "N2")[0] == ("eq_claim_01", True)
    # arm B: the truth of P is the marginal correlation, that of the partial methods the rho of the cell
    assert names(B_NULL, "P")[1] == ("assoc_claim", False) and names(B_NULL, "P-partial-half")[1][1] is True
    assert names(B_CLAIM, "P")[3] == ("eq_claim_02", False) and names(B_CLAIM, "P-partial-half")[3][1] is True


def test_rates_carry_clopper_pearson_limits_and_the_label_of_their_class():
    n = 1000
    g = boot_p(n, covered=ones(950, n), assoc_claim=ones(75, n), eq_claim=ones(110, n))
    out = T.method_rows(cell(A_NULL), "", "P", g)                        # class D, rho = 0
    nc, ac, eq = pick(out, "non_coverage"), pick(out, "assoc_claim"), pick(out, "eq_claim_02")
    same_rate(nc, 50, n), same_rate(ac, 75, n), same_rate(eq, 110, n)
    assert nc["label"] == "calibrated" and ac["label"] == "unclear" and "label" not in eq
    lo, hi = np.array([cp(x, n) for x in range(n + 1)]).T               # P(calibrated | size 0.05) by enumeration
    p = float(stats.binom.pmf(np.arange(n + 1), n, 0.05)[(lo >= 0.025) & (hi <= 0.075)].sum())
    assert nc["p_calibrated"] == pytest.approx(p, rel=1e-9) and p == pytest.approx(0.875, abs=5e-4)
    assert pick(out, "non_coverage_assessable", 0.25)["label"] == "calibrated"
    none = pick(out, "non_coverage_assessable", 0.5)                    # rel^ = 0.3: no assessable row
    same_rate(none, 0, 0)
    assert none["label"] == "none" and math.isnan(none["p_calibrated"])
    same_rate(pick(out, "clipped"), 0, n)

    # below 1,000 rows 'unclear' is 'not resolved'; failures and rows without a decision are not in n
    covered = ones(740, 800) + [None] * 5
    status = ["ok"] * 800 + [FAILED] * 2 + ["ok"] * 3
    out = T.method_rows(cell(A_NULL), "", "P", boot_p(805, covered=covered, status=status))
    nc = pick(out, "non_coverage")
    same_rate(nc, 60, 800)
    assert (nc["R"], nc["n_failed"], nc["label"]) == (805, 2, "not resolved at R = 800")
    same_rate(pick(out, "failure"), 2, 805)

    # class P: 'within the band' and 'not resolved' at any n; the other labels as they are
    g = boot_p(n, truth=0.2, covered=ones(950, n), assoc_claim=ones(925, n), eq_claim=ones(110, n))
    out = T.method_rows(cell(C_BOOT), "", "P", g)
    assert pick(out, "non_coverage")["label"] == "within the band at R = 1000"
    assert pick(out, "eq_claim_02")["label"] == "anti-conservative" and "label" not in pick(out, "assoc_claim")
    g = boot_p(n, truth=0.2, covered=ones(925, n), eq_claim=0)
    out = T.method_rows(cell(C_BOOT), "", "P", g)
    assert pick(out, "non_coverage")["label"] == "not resolved at R = 1000"
    assert pick(out, "eq_claim_02")["label"] == "conservative" and "label" not in pick(out, "eq_claim_a3")


def test_orthogonal_rate_of_n1_and_clipping_share_of_mom():
    g = group("N1", 8, truth=0.2, rhohat=0.1, z_hat=0.1, orthogonal=[1, 1, 0, 1, 0, 1, 1, None], covered=1,
              assoc_claim=[0, 0, 1, 0, 1, 0, 0, None], status=["ok"] * 7 + ["no finite rhohat"])
    out = T.method_rows(cell(A_POINT), "", "N1", g)
    same_rate(pick(out, "orthogonal"), 5, 7), same_rate(pick(out, "assoc_claim"), 2, 7)
    assert pick(out, "orthogonal")["n_failed"] == 1 and "label" not in pick(out, "orthogonal")
    out = T.method_rows(cell(A_POINT), "", "MoM", group("MoM", 5, truth=0.3, rhohat=1.2, z_hat=3.8,
                                                         clipped=[1, 0, 1, 1, 0]))
    same_rate(pick(out, "clipped"), 3, 5)
    assert pick(out, "mean_rhohat")["value"] == pytest.approx(1.2) and "mean_rel_x" not in quantities(out)


ASSESS = [  # rel_x, rel_y, n_relstar_any, status, covered, eq_claim
    (0.60, 0.60, 0, "ok", 1, 0), (0.60, 0.12, 0, "ok", 0, 0), (0.30, 0.90, 26, "ok", 1, 1),
    (0.85, 0.85, 25, "ok", 0, 1), (0.20, 0.20, 3, "ok", 1, 0), (0.55, 0.70, 0, FAILED, None, None),
    (math.nan, math.nan, None, "failed split", None, None), (0.90, 0.90, None, FAILED, None, None),
    (0.05, 0.50, 40, "ok", None, None), (0.50, 0.50, 0, "ok", 1, 1), (0.26, 0.55, 2, "ok", 0, 0),
]


@pytest.mark.parametrize("cell_id, method, floors", [(A_CLAIM, "P", (0.0, 0.0)), (E_CLAIM, "P-latent", (0.25, 0.50)),
                                                     (B_CLAIM, "P-partial-half", (0.25, 0.25))])
def test_not_assessable_shares_and_the_rates_among_the_assessable_rows(cell_id, method, floors):
    rel_x, rel_y, n_any, status, covered, eq = (list(v) for v in zip(*ASSESS))
    g = boot_p(len(ASSESS), method=method, truth=0.2, rel_x=rel_x, rel_y=rel_y, n_relstar_any=n_any, status=status,
               covered=covered, eq_claim=eq)
    out = T.method_rows(cell(cell_id), "", method, g)
    for r in D.FLOOR_CANDIDATES:
        tx, ty = max(r, floors[0]), max(r, floors[1])
        assert rules.thresholds(T.ENTRY_OF[method], r) == (tx, ty)
        a, below, excluded = [], 0, 0
        for x, y, k, s, _, _ in ASSESS:                                  # the rule, row by row
            reach = x >= tx and y >= ty
            a.append(reach and (s != "ok" if k is None else k <= 25))
            below += int(not reach)                                      # a missing rel^ counts here
            excluded += int(k is not None and k > 25)
        same_rate(pick(out, "not_assessable", r), len(ASSESS) - sum(a), len(ASSESS))
        same_rate(pick(out, "not_assessable_rel", r), below, len(ASSESS))
        same_rate(pick(out, "not_assessable_relstar", r), excluded, len(ASSESS))
        decided = [i for i, row in enumerate(ASSESS) if a[i] and row[3] == "ok" and row[4] is not None]
        nc, claim = pick(out, "non_coverage_assessable", r), pick(out, "eq_claim_02_assessable", r)
        same_rate(nc, sum(1 - ASSESS[i][4] for i in decided), len(decided))
        same_rate(claim, sum(ASSESS[i][5] for i in decided), len(decided))
        failed = sum(1 for i, row in enumerate(ASSESS) if a[i] and row[3] != "ok")
        assert nc["n_failed"] == claim["n_failed"] == failed and nc["R"] == len(ASSESS)
        assert nc["label"] == word(nc["x"], nc["n"]) and claim["label"] == word(claim["x"], claim["n"])
        assert nc["p_calibrated"] == 0.0 or not decided                  # no interval inside the band below n = 325
        same_rate(pick(out, "eq_claim_a3_assessable", r), 0, len(decided))
    same_rate(pick(out, "non_coverage"), 3, 7)                           # every 'ok' row with an interval
    assert not {"expected_count", "kappa_ratio", "tost_power_realised"} & quantities(out)     # rho = 0.2


def test_pilot_means_rel_star_and_the_standard_errors_against_the_sd_of_z():
    n = 40
    k = np.arange(n)
    se, z = 0.05 + 0.01 * np.sin(k), 0.1 * np.cos(1.7 * k)
    rel_x, star_x = 0.25 + 0.002 * k, 0.24 + 0.003 * np.cos(k)
    status = ["ok"] * n
    status[3], status[17] = "no finite rhohat", FAILED
    se_gap = se.copy()
    se_gap[9] = math.nan                                                # an 'ok' row without an SE^boot
    c = cell(A_NULL)
    g = boot_p(n, z_hat=list(z), se_boot=list(se_gap), rel_x=list(rel_x), rel_star_x_all=list(star_x), status=status)
    out = T.method_rows(c, "", "P", g)
    ok = np.array([s == "ok" for s in status])
    same_mean(pick(out, "mean_rel_x"), rel_x[ok]), same_mean(pick(out, "mean_rel_star_x"), star_x[ok])
    same_mean(pick(out, "rel_star_diff_x"), (star_x - rel_x)[ok])
    same_mean(pick(out, "mean_se_0"), [0.04] * 38), same_mean(pick(out, "rel_star_diff_y"), [0.31 - 0.3] * 38)
    assert pick(out, "mean_deff")["n_failed"] == 2

    use = ok & np.isfinite(se_gap)
    rms = pick(out, "rms_se")
    ms, lo, hi = mean_limits(se[use] ** 2)
    assert (rms["n"], rms["interval"]) == (37, "roots of the mean-square interval")
    assert (rms["value"], rms["lo"], rms["hi"]) == pytest.approx((math.sqrt(ms), math.sqrt(lo), math.sqrt(hi)))

    def statistic(s, v):
        return math.sqrt(float(np.mean(s ** 2))) / math.sqrt(float(np.sum((v - v.mean()) ** 2)) / (v.size - 1))

    def looped(s, v):                                                   # the replicate bootstrap, as a loop
        gen, values = common.rng(f"sim.assoc.{A_NULL}.mcboot"), []
        for _ in range(2000):
            i = gen.integers(0, s.size, size=s.size)
            values.append(statistic(s[i], v[i]))
        return tuple(np.quantile(values, [0.025, 0.975]))

    ratio = pick(out, "se_sd_ratio")
    assert (ratio["n"], ratio["interval"], ratio["n_failed"]) == (37, "replicate bootstrap", 2)
    assert ratio["value"] == pytest.approx(statistic(se[use], z[use]), rel=1e-12)
    assert (ratio["lo"], ratio["hi"]) == pytest.approx(looped(se[use], z[use]), rel=1e-10)
    assert ratio["lo"] < ratio["value"] < ratio["hi"]
    assert D.mcboot_label(c) == f"sim.assoc.{A_NULL}.mcboot"

    # P-pig50 reads its SE^boot and N3 its own standard error; P-pig50 has no point rows, N3 no rel*
    pig = T.method_rows(c, "", "P-pig50", group("P-pig50", n, truth=0.0, z_hat=list(z), se_boot=list(se), covered=1))
    assert pick(pig, "se_sd_ratio")["value"] == pytest.approx(statistic(se, z), rel=1e-12)
    assert not {"mean_rhohat", "bias", "rmse_z", "mean_rel_star_x", "not_assessable"} & quantities(pig)
    same_rate(pick(pig, "non_coverage"), 0, n)
    n3 = T.method_rows(c, "", "N3", group("N3", n, truth=0.0, rhohat=0.0, z_hat=list(z), se_z=list(se), se_boot=9.0))
    r3 = pick(n3, "se_sd_ratio")
    assert (r3["lo"], r3["hi"]) == pytest.approx(looped(se, z), rel=1e-10) and "mean_rel_star_x" not in quantities(n3)
    assert pick(n3, "rms_se")["value"] == pytest.approx(math.sqrt(float(np.mean(se ** 2))))
    assert "se_sd_ratio" not in quantities(T.method_rows(c, "", "N1", group("N1", 5, truth=0.0, rhohat=0.1, z_hat=0.1,
                                                                             se_z=0.02)))


def test_kappa_cells_have_the_expected_count_the_realised_count_and_the_ratio():
    n = 12
    k = np.arange(n)
    z, se_boot, se_0 = 0.03 * np.sin(2.0 * k), 0.05 + 0.002 * k, 0.04 + 0.001 * np.cos(k)
    rel = [0.3] * 9 + [0.2, 0.3, 0.3]                                   # row 9 is not assessable at 0.25
    status = ["ok"] * 10 + [FAILED, "ok"]
    se_0[11] = math.nan                                                 # rel^ <= 0 in the pilot: no SE^0
    c = cell(A_NULL)
    g = boot_p(n, z_hat=list(z), se_boot=list(se_boot), se_0=list(se_0), rel_x=rel, status=status)
    out = T.method_rows(c, "", "P", g, SIZES)
    for r, a in ((0.1, list(range(12))), (0.15, list(range(12))), (0.25, [i for i in range(12) if i != 9])):
        assert pick(out, "expected_count", r)["value"] == rules.expected_count(c, r, SIZES) > 50
        count = pick(out, "assessable_count", r)
        assert (count["n"], count["value"], count["n_failed"]) == (len(a), float(len(a)), 1)
        i = np.array([j for j in a if j not in (10, 11)])
        u, v = z[i] / se_0[i], se_boot[i] / se_0[i]
        ratio = pick(out, "kappa_ratio", r)
        sd_u = math.sqrt(float(np.sum((u - u.mean()) ** 2)) / (u.size - 1))
        assert ratio["n"] == i.size and ratio["value"] == pytest.approx(max(sd_u, math.sqrt(float(np.mean(v ** 2)))))
    assert all(row["candidate"] <= 0.25 for row in out if row["quantity"] in ("expected_count", "kappa_ratio"))
    assert "expected_count" not in quantities(T.method_rows(c, "", "P", g))          # no sizes, no count
    assert "kappa_ratio" in quantities(T.method_rows(c, "", "P", g))
    # the arms of the rule: each pair of arm H; not arm B
    h = T.method_rows(cell(H_NULL), "LM", "P", boot_p(n, unit="LM", rel_x=0.6, rel_y=0.6), SIZES)
    assert pick(h, "expected_count", 0.5)["value"] == rules.expected_count(cell(H_NULL), 0.5, SIZES)
    assert pick(h, "kappa_ratio", 0.5)["pair"] == "LM" and "kappa_ratio" in quantities(h)
    b = T.method_rows(cell(B_NULL), "", "P-partial-half", boot_p(n, method="P-partial-half"), SIZES)
    assert not {"expected_count", "assessable_count", "kappa_ratio"} & quantities(b)
    assert T.enters(49.9999995) and not T.enters(49.99999949) and not T.enters(None)
    assert all(T.enters(e) == rules.enters(e) for e in (49.9999995, 49.99999949, 50.0, 12.5, 250.0))


def test_level_pools_of_entry_12_have_the_summed_counts_and_the_pooled_ratio():
    # every rho = 0 boot cell of entry 12 at level >= 0.5, at R = 4: every E_c < 50, so every level pools
    units = D.kappa_cells(0.5, E4) + D.kappa_latent_cells(0.5, 0.05)
    small = {u.cell.cell_id: dataclasses.replace(u.cell, R=4) for u in units}
    rows, kept = [], {}
    for i, u in enumerate(units):
        for r in range(4):
            rel = 0.4 if (i + r) % 5 == 0 else 0.9                       # not assessable at 0.5 and 0.8
            row = dict(cell_id=u.cell.cell_id, pair=u.pair, method=u.method, replicate=r, status="ok", rel_x=rel,
                       rel_y=rel, n_relstar_any=26 if (i, r) == (3, 1) else 0, z_hat=0.03 * math.sin(i + 3 * r),
                       se_boot=0.05 + 0.001 * (i + r), se_0=0.04 + 0.002 * math.cos(i * r), covered=1, eq_claim=0)
            if (i, r) == (0, 3):
                row.update(status=FAILED, z_hat=math.nan, se_boot=math.nan, n_relstar_any=None)
            rows.append(row)
            kept[(u.unit_id, u.method, r)] = row
    companion = T.frame(T.REPLICATES, rows)
    complete = set(small)
    out = T.pool_rows(companion, small.values(), complete, SIZES)

    def by_hand(r, method, level):
        members = [u for u in units if u.method == method and u.level == level]
        tx, ty = (r, r) if method == "P" else (max(r, 0.25), max(r, 0.50))
        n_a = failed = 0
        u_all, v_all = [], []
        for m in members:
            for k in range(4):
                row = kept[(m.unit_id, method, k)]
                count = row["n_relstar_any"]
                if not (row["rel_x"] >= tx and row["rel_y"] >= ty and (count is None or count <= 25)):
                    continue
                n_a += 1
                if row["status"] != "ok":
                    failed += 1
                    continue
                u_all.append(row["z_hat"] / row["se_0"]), v_all.append(row["se_boot"] / row["se_0"])
        u_all, v_all = np.array(u_all), np.array(v_all)
        sd = math.sqrt(float(np.sum((u_all - u_all.mean()) ** 2)) / (u_all.size - 1))
        ratio = max(sd, math.sqrt(float(np.mean(v_all ** 2))))
        e_c = math.fsum(rules.expected_count(small[m.cell.cell_id], r, SIZES) for m in members)
        return 4 * len(members), e_c, n_a, failed, u_all.size, ratio

    want = [(r, "P", lv) for r in D.FLOOR_CANDIDATES for lv in (0.5, 0.8) if lv >= r]
    want += [(r, "P-latent", 0.5) for r in D.FLOOR_CANDIDATES if r <= 0.5]
    assert len(out) == 3 * len(want)
    for r, method, level in want:
        R, e_c, n_a, failed, n, ratio = by_hand(r, method, level)
        label = D.pool_label(method, level)
        assert label == f"pool={method},level={level}"
        e, a, k = (row for row in out if (row["candidate"], row["method"], row["cell_id"]) == (r, method, label))
        assert (e["quantity"], a["quantity"], k["quantity"]) == ("expected_count", "assessable_count", "kappa_ratio")
        assert e["value"] == pytest.approx(e_c, rel=1e-14) and e["R"] == a["R"] == k["R"] == R
        assert (a["n"], a["value"], a["n_failed"]) == (n_a, float(n_a), failed)
        assert (k["n"], k["n_failed"], k["pair"], k["class"]) == (n, failed, "", "D")
        assert k["value"] == pytest.approx(ratio, rel=1e-12)
    # a pool with a cell that is not complete has no row; no sizes, no pool
    h = next(u.cell.cell_id for u in units if u.arm == "H")
    less = T.pool_rows(companion, small.values(), complete - {h}, SIZES)
    assert {row["cell_id"] for row in less} == {"pool=P,level=0.8", "pool=P-latent,level=0.5"}
    assert T.pool_rows(companion, small.values(), complete, None) == []
    # at the R of the design every cell at level >= 0.5 enters alone (E_c >= 50; arm G at exactly 50): no pool
    assert T.pool_rows(companion, [D.cell(c, E4) for c in small], complete, SIZES) == []


def test_realised_and_projected_tost_power_at_rho_zero():
    n = 10
    se_0 = np.array([0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.04, 0.06, 0.20, 0.07])
    rel = [0.6] * 8 + [0.3, 0.6]                                        # row 8 is not assessable at 0.5
    a3 = [1, 1, 0, 0, 0, 0, 1, 1, 1, None]
    status = ["ok"] * 9 + [FAILED]
    g = boot_p(n, se_0=list(se_0), rel_x=rel, rel_y=rel, eq_claim_a3=a3, status=status)

    def power(se):                                                      # assoc.gate, with scipy's normal law
        return np.maximum(0.0, 2.0 * stats.norm.cdf(math.atanh(0.2) / se - stats.norm.ppf(1.0 - 0.05 / 3.0)) - 1.0)

    c = cell("arm=A,rho=0,rel_x=0.5,rel_y=0.5,omega=0")
    out = T.method_rows(c, "", "P", g)
    companion = T.frame(T.REPLICATES, T.companion_rows(c, g))
    for r, rows in ((0.25, range(9)), (0.5, range(8))):
        real, projected = pick(out, "tost_power_realised", r), pick(out, "tost_power_projected", r)
        # the failure (row 9, assessable) is in n and is no claim, as the outcome file of the rules counts it
        same_rate(real, sum(a3[i] for i in rows), len(rows) + 1)
        same_mean(projected, power(se_0[list(rows)]))
        assert real["n_failed"] == projected["n_failed"] == 1 and "label" not in real
        twin = pick(out, "eq_claim_a3_assessable", r)                   # the same claims, the failure left out
        same_rate(twin, real["x"], len(rows))
        rule = rules.kappa_se(companion, SIZES, r, B=20).detail["power"][(c.cell_id, "P")]
        assert (rule["n"], rule["x"], rule["realised"]) == (real["n"], real["x"], real["value"])
    # by hand at SE^0 = 0.05: atanh(0.2) / 0.05 - 2.128 = 1.927, 2 Phi(1.927) - 1 = 0.946
    assert power(np.array([0.05]))[0] == pytest.approx(0.946, abs=5e-4) and power(np.array([0.2]))[0] == 0.0
    # arm B: both bootstrapped methods, P (truth rho_marg) and the partial method (truth 0); no power at rho = 0.2
    b = cell(B_NULL)
    for method in ("P-partial-half", "P"):
        got = T.method_rows(b, "", method, boot_p(n, method=method, rel_x=rel, rel_y=rel, eq_claim_a3=a3))
        same_rate(pick(got, "tost_power_realised", 0.5), 4, 9)
    assert "tost_power_realised" not in quantities(T.method_rows(cell(B_CLAIM), "", "P", boot_p(n)))
    pig = T.method_rows(cell(A_NULL), "", "P-pig50", boot_p(n, method="P-pig50"))
    assert "tost_power_realised" not in quantities(pig)


# ----------------------------------------------------------------------------
# The tables from stores
# ----------------------------------------------------------------------------


def full_rows(c: D.Cell, r: int) -> list[dict]:
    """The rows of replicate r of a cell: every method and pair, with floats that have no short decimal form."""
    out = []
    for k, (method, pair) in enumerate(D.rows(c)):
        v = math.sin(1.0 + r + 0.37 * k) / 3.0
        row = rec(r, method, pair, truth=c.rho, rhohat=v, z_hat=math.atanh(v))
        if method in T.ESTIMATORS:
            row.update(clipped=0, rel_x=0.1 + 0.2 + r / 7.0, rel_y=1.0 / 3.0 + r / 11.0, deff=1.0 + r / 3.0,
                       se_0=0.01 + 1e-17 + r / 13.0, p_half=0.1 + r / 19.0 if method == "P-latent" else math.nan)
        if method in ("P-partial-half", "P-partial-full"):
            row.update(rel_x_unres=0.7 - r / 23.0, rel_y_unres=2.0 / 3.0)
        if (method, pair) in D.boot_rows(c) or method == T.PIG50:
            row.update(B=500, n_relstar_x=r, n_relstar_y=2 * r, n_relstar_any=3 * r, covered=r % 2, assoc_claim=0,
                       eq_claim_01=0, eq_claim=(r + k) % 2, eq_claim_03=1, eq_claim_a3=0, se_boot=0.02 + r / 17.0,
                       rel_star_x_all=0.3, rel_star_y_all=0.3)
        if method == "N1":
            row.update(orthogonal=r % 2, covered=1, assoc_claim=1 - r % 2, se_z=0.01)
        if method == "P-partial-half" and r == 1:                       # a bootstrap run that failed
            row.update(status=FAILED, B=None, n_relstar_x=None, n_relstar_y=None, n_relstar_any=None, covered=None,
                       eq_claim=None, eq_claim_a3=None, se_boot=math.nan, note="singular")
        out.append(row)
    return out


CALIBRATION_TEXT = (
    "arm,unit,quantity,value,target,achieved,steps,flag,lo,hi,mc_se,n,stream\n"
    'A,"arm=A,rho=0,rel_x=0.1,rel_y=0.1,omega=0",sigma_x,1.2345678901234567,0.1,0.10000000000000002,,ok,,,,50,\n'
    'H,"arm=H,rho=0.2",truth_CL,0.18370000000000003,,,,,,,0.001,100,sim.assoc.H.truth\n')


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("sim") / "assoc"
    cells = [cell(H_CLAIM, 3), cell(B_NULL, 2), cell("arm=A,rho=0.1,rel_x=0.5,rel_y=0.5,omega=0", 2),
             cell(T.ORTH_CELL, 3), cell("arm=A,rho=0,rel_x=0.5,rel_y=0.5,omega=0", 2),
             cell("arm=F,rho=0,rel_x=0.5,rel_y=0.5", 6)]
    held = {c.cell_id: list(range(c.R)) for c in cells}
    held[cells[4].cell_id] = [0, 1, 2]                                  # a replicate at R: not read
    held[cells[5].cell_id] = [0, 1, 2, 3]                               # short of its R = 6
    rows = {}
    for c in cells:
        st, reps = store.Store(root.parent, c.label), held[c.cell_id]
        rows[c.cell_id] = {r: full_rows(c, r) for r in reps}
        for part in (reps[-1:], reps[:-1]):                             # the last replicate is written first
            st.write(part, [row for r in part for row in rows[c.cell_id][r]])
    (root / "params").mkdir(parents=True)
    (root / "params" / "calibration.csv").write_text(CALIBRATION_TEXT, encoding="utf-8")
    built = T.build(root, cells, SIZES)
    return dict(root=root, cells=cells, rows=rows, built=built)


def test_the_tables_have_their_columns_and_an_incomplete_cell_is_left_out_and_listed(world):
    built, short = world["built"], world["cells"][5].cell_id
    assert list(built) == list(T.TABLES) + [T.INCOMPLETE]
    assert all(list(built[name].columns) == T.COLUMNS[name] for name in T.TABLES)
    lacking = built[T.INCOMPLETE]
    assert lacking.to_dict("records") == [{"cell_id": short, "label": f"sim.assoc.{short}", "stored": 4, "R": 6}]
    pd.testing.assert_frame_equal(T.incomplete(world["root"], world["cells"]), lacking)
    assert len(T.incomplete(world["root"], world["cells"][:5])) == 0
    for name in (T.REPLICATES, T.METRICS):
        assert short not in set(built[name]["cell_id"])
    metrics = built[T.METRICS]
    assert list(dict.fromkeys(metrics["cell_id"])) == [c.cell_id for c in world["cells"][:5]]       # order given
    extra = world["cells"][4]                                           # the replicate at R = 2 is not read
    assert set(metrics.loc[metrics["cell_id"] == extra.cell_id, "R"]) == {2}
    assert not metrics.duplicated(["cell_id", "pair", "method", "quantity", "candidate"]).any()
    assert set(metrics.loc[metrics["cell_id"] == H_CLAIM, "pair"]) == {"CL", "LM"}
    assert metrics["R"].dtype == "Int64" and metrics["value"].dtype == float and metrics["label"].dtype == object


def test_the_companion_table_holds_the_bootstrapped_rows_in_order_with_the_values_of_the_records(world):
    companion, cells = world["built"][T.REPLICATES], world["cells"][:5]
    keys = sorted((c.cell_id, pair, r, method) for c in cells for r in range(c.R) for method, pair in D.boot_rows(c))
    assert len(keys) == 3 * 2 + 2 * 2 + 0 + 3 + 2
    assert list(companion[["cell_id", "pair", "replicate", "method"]].itertuples(index=False, name=None)) == keys
    assert set(companion["method"]) == {"P", "P-partial-half"} and set(companion["pair"]) == {"", "CL", "LM"}
    for got in companion.to_dict("records"):
        source = next(row for row in world["rows"][got["cell_id"]][got["replicate"]]
                      if (row["method"], row["unit"]) == (got["method"], got["pair"]))
        assert got["status"] == source["status"]
        for name in T.COLUMNS[T.REPLICATES][5:]:
            want = source[name]
            if want is None or (isinstance(want, float) and math.isnan(want)):
                assert pd.isna(got[name]), name
            else:
                assert got[name] == want and type(want)(got[name]) == want, name      # exact, floats included
    assert companion["covered"].dtype == "Int8" and companion["B"].dtype == "Int64"
    assert companion["replicate"].dtype == np.int64 and companion["rel_x"].dtype == float
    inputs = rules.switch_inputs(companion)                             # the rules take the table as it is
    assert list(inputs.columns) == rules.INPUT_COLUMNS


def test_written_files_are_plain_csv_and_the_companion_table_reads_back_as_built(world, tmp_path):
    built = world["built"]
    paths = T.write_tables(world["root"], tmp_path / "out", built=built)
    assert [p.name for p in paths] == [f"{name}.csv" for name in T.TABLES]
    text = paths[0].read_bytes()
    assert b"\r" not in text and text.endswith(b"\n")
    assert text.split(b"\n")[0].decode() == ",".join(T.COLUMNS[T.REPLICATES])
    pd.testing.assert_frame_equal(T.read_replicates(paths[0]), built[T.REPLICATES], check_exact=True)
    lines = [dict(zip(T.COLUMNS[T.REPLICATES], line)) for line in csv.reader(io.StringIO(text.decode()))][1:]
    first = lines[0]                                                    # counts and flags without a decimal point
    assert (first["cell_id"], first["pair"], first["replicate"]) == ("arm=A,rho=0,rel_x=0.5,rel_y=0.5,omega=0", "", "0")
    assert [first[k] for k in ("clipped", "B", "n_relstar_any", "covered", "eq_claim", "eq_claim_a3")] == \
        ["0", "500", "0", "0", "1", "0"]
    assert first["rel_x"] == repr(0.1 + 0.2) and first["p_half"] == "" and first["rel_x_unres"] == ""
    (failed,) = [line for line in lines if line["status"] == FAILED]    # missing values are empty
    assert [failed[k] for k in ("B", "n_relstar_any", "covered", "eq_claim", "se_boot")] == [""] * 5
    assert failed["rel_x_unres"] == repr(0.7 - 1 / 23.0) and failed["method"] == "P-partial-half"
    assert paths[3].read_text(encoding="utf-8") == CALIBRATION_TEXT     # copied as it was stored
    again = T.write_tables(world["root"], tmp_path / "again", world["cells"], sizes=SIZES)
    assert [p.read_bytes() for p in again] == [p.read_bytes() for p in paths]
    read = rules.read_tables(tmp_path / "out")[T.REPLICATES]
    assert len(read) == len(built[T.REPLICATES]) and list(read["pair"].unique()) == ["", "CL", "LM"]
    metrics = pd.read_csv(paths[1], keep_default_na=False)
    assert list(metrics.columns) == T.COLUMNS[T.METRICS] and len(metrics) == len(built[T.METRICS])
    with pytest.raises(ValueError, match="needs the cells"):
        T.write_tables(world["root"], tmp_path / "none")


def test_the_rules_read_the_companion_file_to_twelve_digits_and_count_the_same(world, tmp_path):
    built = world["built"][T.REPLICATES]
    T.write_tables(world["root"], tmp_path, built=world["built"])
    read = rules.read_tables(tmp_path)[T.REPLICATES]                   # as the command line hands it to the rules
    exact = pd.read_csv(tmp_path / f"{T.REPLICATES}.csv", float_precision="round_trip", keep_default_na=False,
                        na_values=[""], dtype={"pair": str})
    assert list(read.columns) == T.COLUMNS[T.REPLICATES] and len(read) == len(built) == len(exact)
    for c in T.COLUMNS[T.REPLICATES]:
        a, b, e = (x[c] for x in (built, read, exact))
        if c in T.TEXT:
            assert list(a) == list(b.astype(str)) == list(e.fillna("").astype(str)), c
            continue
        a, b, e = (np.asarray(pd.to_numeric(x), dtype=float) for x in (a, b, e))
        nan = np.isnan(a)
        assert np.array_equal(nan, np.isnan(b)) and np.array_equal(nan, np.isnan(e)), c
        assert np.array_equal(a[~nan], e[~nan]), c                     # round-trip parsing gives every value back
        if c not in RP.FLOAT_COLUMNS:
            assert np.array_equal(a[~nan], b[~nan]), c                  # counts and flags exactly
        else:       # pandas' default float parser keeps 17 digits, leading zeros included: not exact
            assert np.allclose(a[~nan], b[~nan], rtol=1e-11, atol=0.0), c
    pd.testing.assert_frame_equal(rules.switch_inputs(read), rules.switch_inputs(built))


def test_the_summary_of_the_world_holds_only_the_quantity_whose_cells_are_complete(world):
    summary_table = world["built"][T.SUMMARY]
    assert list(summary_table["quantity"]) == ["orth_rate"]            # every other quantity lacks a cell
    row = summary_table.iloc[0]
    assert (row["cell"], row["n"], row["x"], row["status"], row["label"]) == (T.ORTH_CELL, 3, 1, "complete", "")
    assert (row["value"], row["lo"], row["hi"]) == pytest.approx((1 / 3, *cp(1, 3)))
    assert math.isnan(row["candidate"])


def test_an_empty_root_gives_tables_without_rows_and_the_root_is_a_folder_named_assoc(tmp_path):
    root = tmp_path / "assoc"
    cells = [cell(A_NULL, 2), cell(H_NULL, 2)]
    built = T.build(root, cells)
    assert all(len(built[name]) == 0 and list(built[name].columns) == T.COLUMNS[name] for name in T.TABLES)
    assert list(built[T.INCOMPLETE]["stored"]) == [0, 0]
    paths = T.write_tables(root, built=built)
    assert paths[0].parent == root / "tables" and paths[2].read_text() == ",".join(T.COLUMNS[T.SUMMARY]) + "\n"
    assert T.tables_dir(T.default_root()) == common.TABLES and T.tables_dir(root, tmp_path / "x") == tmp_path / "x"
    with pytest.raises(ValueError, match="named 'assoc'"):
        T.build(tmp_path / "elsewhere", cells)
    with pytest.raises(ValueError, match="no columns"):
        T.frame(T.SUMMARY, [{"quantity": "orth_rate", "rate": 0.5}])


# ----------------------------------------------------------------------------
# The summary table on constructed cells
# ----------------------------------------------------------------------------


def crow(cell_id: str, r: int, pair: str = "", method: str = "P", status: str = "ok", rel: float = 0.9,
         n_any: int | None = 0, covered: int | None = 1, eq: int | None = 0, rhohat: float = 0.2) -> dict:
    """A row of the companion table."""
    return {"cell_id": cell_id, "pair": pair, "method": method, "replicate": r, "status": status, "truth": 0.2,
            "rhohat": rhohat, "z_hat": math.atanh(rhohat), "rel_x": rel, "rel_y": rel, "B": 500,
            "n_relstar_any": n_any, "covered": covered, "eq_claim": eq, "eq_claim_a3": 0, "se_boot": 0.05,
            "se_0": 0.04}


def test_orth_rate_is_the_rate_of_n1_in_its_cell():
    kept = {T.ORTH_CELL: group("N1", 9, orthogonal=[1, 1, 0, 1, 0, 1, 1, None, 1], rhohat=0.1, rel_x=math.nan,
                               status=["ok"] * 7 + ["no finite rhohat", "ok"])}
    kept[T.ORTH_CELL] = pd.concat([kept[T.ORTH_CELL], group("P", 4, orthogonal=None, rhohat=0.2)])
    (row,) = T.orth_rows(kept, {T.ORTH_CELL})
    assert (row["quantity"], row["cell"], row["n"], row["x"], row["status"]) == ("orth_rate", T.ORTH_CELL, 8, 6,
                                                                                 "complete")
    assert (row["value"], row["lo"], row["hi"]) == pytest.approx((0.75, *cp(6, 8)))
    assert T.orth_rows(kept, set()) == []


def test_claim_band_rate_with_clopper_pearson_and_with_korn_graubard_limits():
    top = "arm=A,rho=0.2,rel_x=0.8,rel_y=0.8,omega=0"
    # r = 0.80: one arm-A unit.  30 rows: 3 below 0.8, 1 with 26 exclusions; 2 claims and 1 failure among the rest
    rows = [crow(top, r, rel=0.7 if r < 3 else 0.85, n_any=26 if r == 3 else 0, eq=int(r in (5, 6, 0)),
                 status=FAILED if r == 9 else "ok") for r in range(30)]
    companion = T.frame(T.REPLICATES, rows)
    (row,) = T.claim_band_rows(companion, {top})                         # the pools of r <= 0.5 need other cells
    assert (row["candidate"], row["n"], row["x"], row["status"]) == (0.8, 26, 3, "complete")
    assert (row["value"], row["lo"], row["hi"]) == pytest.approx((3 / 26, *cp(3, 26)))
    assert row["label"] == "not resolved at R = 26"

    # r <= 0.50: three arm-A units, one arm-F unit and the two pairs of an arm-H cell, replicates as clusters
    singles = [A_CLAIM, "arm=A,rho=0.2,rel_x=0.5,rel_y=0.5,omega=0.3", top, "arm=F,rho=0.2,rel_x=0.5,rel_y=0.5"]
    rows, x_r, m_r = [], [], []
    for i, cid in enumerate(singles):
        for r in range(6):
            rows.append(crow(cid, r, rel=0.05 if r == 5 else 0.6, eq=int(r == i)))
            if r != 5:
                x_r.append(int(r == i)), m_r.append(1)
    pairs = {0: ((0.6, 1, "ok"), (0.6, 0, "ok")), 1: ((0.6, 0, "ok"), (0.05, 1, "ok")), 2: ((0.05, 1, "ok"),) * 2,
             3: ((0.6, 1, "ok"),) * 2, 4: ((0.6, 0, "ok"),) * 2, 5: ((0.05, 0, "ok"), (0.6, None, FAILED))}
    for r, both in pairs.items():                                        # (rel, claim, status) of CL and of LM
        for pair, (rel, eq, status) in zip(("CL", "LM"), both):
            rows.append(crow(H_CLAIM, r, pair, rel=rel, eq=eq, status=status))
    x_r += [1, 0, 2, 0, 1]                                               # replicates 0, 1, 3, 4, 5 of arm H
    m_r += [2, 1, 2, 2, 1]
    companion = T.frame(T.REPLICATES, rows)
    kg = intervals.korn_graubard(x_r, m_r)
    out = T.claim_band_rows(companion, set(singles) | {H_CLAIM})
    assert [row["candidate"] for row in out] == list(D.FLOOR_CANDIDATES)
    for row in out[:4]:
        assert (row["n"], row["x"]) == (sum(m_r), sum(x_r)) == (28, 8)
        assert (row["value"], row["lo"], row["hi"]) == pytest.approx((kg.rate, kg.lower, kg.upper), rel=1e-12)
        assert row["label"] == ("anti-conservative" if kg.lower > 0.075 else "not resolved at R = 28")
    assert (out[4]["n"], out[4]["x"]) == (0, 0) and out[4]["label"] == "none"      # no row reaches 0.8
    assert all(math.isnan(out[4][k]) for k in ("value", "lo", "hi"))
    assert [row["candidate"] for row in T.claim_band_rows(companion, set(singles))] == [0.8]     # without arm H


def test_an_ok_row_without_a_decision_is_counted_and_is_an_event_among_the_assessable_rows():
    """10 assessable 'ok' P rows of the arm-A cell at (0.8, 0.8), 3 of them without an interval and without a claim
    (B' < 39): the rates among the assessable rows count them as the rule does, and every rate row says how many
    rows had no decision."""
    top = "arm=A,rho=0.2,rel_x=0.8,rel_y=0.8,omega=0"
    none3 = [None] * 3 + [0] * 7
    g = boot_p(10, truth=0.2, rel_x=0.85, rel_y=0.85, covered=[None] * 3 + [1] * 7, eq_claim=none3,
               assoc_claim=none3, eq_claim_01=none3, eq_claim_03=none3, eq_claim_a3=none3)
    out = T.method_rows(cell(top), "", "P", g)
    for r in D.FLOOR_CANDIDATES:
        claim, nc = pick(out, "eq_claim_02_assessable", r), pick(out, "non_coverage_assessable", r)
        same_rate(claim, 3, 10)                                          # 0 of 7 before the undecided rows count
        same_rate(nc, 3, 10)
        assert claim["n_no_decision"] == nc["n_no_decision"] == 3 and claim["n_failed"] == 0
        assert pick(out, "not_assessable", r)["n_no_decision"] == 0
    plain = pick(out, "eq_claim_02")                                     # a rate over all rows leaves them out of n
    same_rate(plain, 0, 7)
    assert plain["n_no_decision"] == 3 and pick(out, "failure")["n_no_decision"] == 0
    assert all(isinstance(row["n_no_decision"], int) for row in out if "n_no_decision" in row)
    # the rule's reading of the same rows: the claim band of criterion (iv) at 0.80 is this one unit
    companion = T.frame(T.REPLICATES, T.companion_rows(cell(top), g))
    (band,) = T.claim_band_rows(companion, {top})
    assert (band["candidate"], band["n"], band["x"]) == (0.8, 10, 3)
    read = rules.claim_band(companion, 0.8)
    assert (read.columns["n"], read.columns["x"]) == (10, 3)
    metrics = T.frame(T.METRICS, out)
    assert list(metrics.columns) == T.COLUMNS[T.METRICS] and str(metrics["n_no_decision"].dtype) == "Int64"


def bias_cells(big: dict[str, int]) -> list[D.Cell]:
    """Every cell with the bootstrap of arms A and F at R = 1, so that none qualifies, but those of ``big``."""
    return [dataclasses.replace(c, R=big.get(c.cell_id, 1)) for c in D.cells(E4) if c.boot and c.arm in T.BIAS_ARMS]


def test_bias_max_hi_takes_the_largest_value_the_first_cell_id_of_a_tie_and_none_without_a_cell():
    mid, top, low = "arm=A,rho=0,rel_x=0.5,rel_y=0.5,omega=0", "arm=A,rho=0,rel_x=0.8,rel_y=0.8,omega=0", A_NULL
    wide = "arm=A,rho=0,rel_x=0.1,rel_y=0.8,omega=0"                   # after top in the grid, first by its id
    values = [0.02, -0.04, 0.10, 0.06, 0.01]

    def rows_of(cid, shift=0.0):
        rows = [crow(cid, r, rel=0.85 if r < 3 else 0.6, rhohat=v + shift) for r, v in enumerate(values)]
        rows.append(crow(cid, 5, rel=0.85, rhohat=0.9, status=FAILED))  # a failure is no estimate
        rows.append(crow(cid, 6, rel=0.85, rhohat=0.9, n_any=26))       # not assessable
        return rows

    def hi(v, rho=0.0):
        v = np.asarray(v)
        return abs(v.mean() - rho) + 1.96 * math.sqrt(sum((v - v.mean()) ** 2) / (v.size - 1)) / math.sqrt(v.size)

    companion = T.frame(T.REPLICATES, rows_of(mid) + rows_of(top) + rows_of(low, shift=-0.01) + rows_of(wide))
    assert T.bias_hi(companion[companion["cell_id"] == mid], 0.0, 0.5) == (pytest.approx(hi(values)), 5)
    assert T.bias_hi(companion[companion["cell_id"] == mid], 0.0, 0.8) == (pytest.approx(hi(values[:3])), 3)
    grid = [c.cell_id for c in D.cells() if c.boot and c.arm == "A"]
    assert grid.index(top) < grid.index(wide) and wide < mid < top
    cells = bias_cells({mid: 1000, top: 1000, low: 1000, wide: 1000})
    out = T.bias_rows(companion, cells, {mid, top, low, wide}, SIZES)
    assert [row["candidate"] for row in out] == list(D.FLOOR_CANDIDATES)
    low_values = [v - 0.01 for v in values]
    assert hi(low_values) < hi(values)
    # wide (level 0.1), mid and top tie at r = 0.1; from r = 0.15 mid and top: the first cell id is attained
    for row, first in zip(out[:4], (wide, mid, mid, mid)):
        assert (row["cell"], row["n"], row["status"]) == (first, 5, "complete")
        assert row["value"] == pytest.approx(hi(values), rel=1e-12)
    assert (out[4]["cell"], out[4]["n"]) == (top, 3) and out[4]["value"] == pytest.approx(hi(values[:3]))
    assert all(row.get("x") is None and "lo" not in row for row in out)

    none = T.bias_rows(companion, bias_cells({}), set(), SIZES)         # no cell has an expected count >= 50
    assert [(row["cell"], row["n"]) for row in none] == [("none", None)] * 5
    assert all(math.isnan(row["value"]) for row in none)
    table = T.frame(T.SUMMARY, none)
    assert table["n"].isna().all() and list(table["cell"]) == ["none"] * 5
    # a qualifying cell without its replicates: no row at the candidates at which it qualifies
    assert [row["candidate"] for row in T.bias_rows(companion, cells, {top, low, wide}, SIZES)] == [0.8]
    assert T.bias_rows(companion, cells, {mid, top, low, wide}, None) == []
    # a qualifying cell with fewer than 2 estimates has no value
    one = T.frame(T.REPLICATES, [crow(top, 0, rhohat=0.3)])
    alone = T.bias_rows(one, bias_cells({top: 1000}), {top}, SIZES)
    assert [(row["cell"], row["n"]) for row in alone] == [("none", None)] * 5


def test_shared_differences_are_means_of_cell_differences_with_the_pooled_monte_carlo_error():
    pairs = [(np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 2.0, 5.0])), (np.array([2.0, 4.0]), np.array([1.0, 1.5]))]
    out = T.shared_difference(pairs)
    d = ((2.0 - 2.0) + (3.0 - 1.25)) / 2
    var = 1.0 / 3 + (14.0 / 3) / 4 + 2.0 / 2 + 0.125 / 2                 # the four squared MC SEs
    assert out["n"] == 2 and out["value"] == pytest.approx(d)
    assert (out["lo"], out["hi"]) == pytest.approx((d - 1.96 * math.sqrt(var) / 2, d + 1.96 * math.sqrt(var) / 2))
    assert math.isnan(T.shared_difference([(np.array([1.0]), np.array([1.0, 2.0]))])["value"])

    arm_d = [c for c in D.cells() if c.arm == "D"]
    partner = {c.cell_id: c.cell_id.replace("arm=D", "arm=A") + ",omega=0" for c in arm_d}
    assert len(arm_d) == 6 and T.summary_cells() == {T.ORTH_CELL} | set(partner) | set(partner.values())
    kept, rel, rho = {}, {}, {}
    for i, cid in enumerate(list(partner) + list(partner.values())):
        rel_y = [0.2 + 0.01 * i, 0.3, 0.25 + 0.02 * i, -0.1, 0.4]
        rhohat = [0.5, 0.45 + 0.01 * i, 0.6, math.nan, 0.9]
        status = ["ok"] * 4 + [FAILED]
        kept[cid] = pd.concat([group("P", 5, rel_y=rel_y, rel_x=0.3, rhohat=rhohat, status=status),
                               group("N1", 5, rel_y=9.0, rel_x=9.0, rhohat=9.0)])
        rel[cid], rho[cid] = np.array(rel_y[:4]), np.array(rhohat[:3])  # row 3: rel^_Y <= 0; row 4: a failure
    complete = set(kept)
    rows = {row["quantity"]: row for row in T.shared_rows(kept, complete)}
    want = T.shared_difference([(rel[d], rel[a]) for d, a in partner.items()])
    assert rows["shared_rel_diff"] == {"quantity": "shared_rel_diff", **want, "status": "complete"} and want["n"] == 6
    half = 1.96 * math.sqrt(sum(v.var(ddof=1) / v.size for v in rel.values())) / 6
    assert want["hi"] - want["value"] == pytest.approx(half) and len(rel) == 12
    assert want["value"] == pytest.approx(np.mean([rel[d].mean() - rel[a].mean() for d, a in partner.items()]))
    high = [c.cell_id for c in arm_d if c.rho == 0.5]
    want = T.shared_difference([(rho[d], rho[partner[d]]) for d in high])
    assert rows["shared_rho_diff"]["value"] == pytest.approx(want["value"]) and rows["shared_rho_diff"]["n"] == 2
    assert rows["shared_rho_diff"]["lo"] == pytest.approx(want["lo"]) and len(high) == 2
    # without one rho = 0 cell the first quantity is not written, the second still is
    less = complete - {arm_d[0].cell_id}
    assert [row["quantity"] for row in T.shared_rows(kept, less)] == ["shared_rho_diff"]
    assert T.shared_rows(kept, complete - {partner[high[0]]}) == []
    listed = T.summary_rows(T.frame(T.REPLICATES, []), kept, [], complete)
    assert [row["quantity"] for row in listed] == ["orth_rate", "shared_rel_diff", "shared_rho_diff"]
    assert listed[0]["n"] == 0 and math.isnan(listed[0]["value"])      # its cell is an arm-A cell of the pairs
