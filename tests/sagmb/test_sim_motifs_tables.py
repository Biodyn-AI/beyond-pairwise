"""Tests of the summary tables of the C3 simulation study (``sagmb.sim.motifs.tables``).

No dataset is simulated.  The replicate records of a handful of small cells are written by hand in the layout of
``sagmb.sim.motifs.replicate``, with known counts, through ``store.Store`` under a temporary folder; the truths are
small frames given in place of ``truth.assemble``.  Each table is then checked on one or more rows against a direct
computation written here: counts by the planting formulas, Clopper-Pearson limits by Beta quantiles of scipy, the
Korn-Graubard interval by its formula and by ``intervals.korn_graubard`` fed by hand, Newcombe's paired interval
and the exact McNemar test by independent code, t intervals by scipy.

* the units of every record format are read by one function;
* sizes, powers and the PSI 'rejection rate', their labels in the class-X wording (never 'calibrated'), the
  one-sided statements at the counts that the key prints, the size formula and the QQ data;
* bias and RMSE with failures left out and counted, the estimand gap and the cell-level oracle;
* provenance shares; the pooled closure rates per cell and per arm with the expected-cells arithmetic;
* arm-A labels with the failures in their own column, the cross-table, coverage at both df against the truth of
  the dataset's own k, v_s and the k distributions;
* paired contrasts and arm PSI against its paired cell; the diagnostics;
* the three switch tables, on which ``rules.evaluate`` returns the outcomes that the planted counts imply;
* an incomplete cell is left out and listed, absent truths give empty columns, a second write is byte-identical.

Run: ``cd repo && python -m pytest -q tests/sagmb/test_sim_motifs_tables.py``
"""
from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sagmb.motifs import labels as L
from sagmb.sim import intervals as I
from sagmb.sim import labels as labels_module
from sagmb.sim import store
from sagmb.sim import summary as S
from sagmb.sim.motifs import design, rules, truth
from sagmb.sim.motifs import tables as T

DECIDED, NOT_FINITE = store.DECIDED, L.NOT_FINITE
THETA_REJECT, CAL_REJECT, K0_REJECT, N4R_REJECT = {0, 2, 4, 5, 10, 15}, {0, 1, 5, 6, 8, 9, 10, 15}, {0, 2}, {0, 1}
PSI_REJECT = {0, 1, 2, 3, 4}
SHIFT = {"k00_phi000": 0, "k03_phi000": 1, "k08_phi000": 2}
CAL, THETA = "primary.s1.kap100.theta_cal", "primary.s1.kap100.theta"
N3B = "s1.kap100.n3b.tri.b199"
N1M = "s1.kap100.n1.m.b199"
R_OF = {("M", "k00_phi000"): 6, ("M", "k00_phi100"): 4, ("M", "k03_none"): 20, ("M", "k03_phi000"): 8,
        ("M", "k03_phi100"): 4, ("M", "k08_none"): 5, ("M", "k08_phi000"): 10, ("M", "k08_phi100"): 4,
        ("PSI", "psi030"): 8, ("CLO", "phi000"): 5, ("CLO", "phi100"): 4, ("A", "A1"): 120, ("A", "A2"): 6,
        ("A", "A3"): 6, ("A", "A4"): 8}
STORED = {("M", "k08_none"): 3}                             # an incomplete cell


# ----------------------------------------------------------------------------- planted records
def rec(r, method, unit, design_row="all", status=DECIDED, **fields) -> dict:
    return {"replicate": r, "method": method, "unit": unit, "design_row": design_row, "status": status} | fields


def none_rows(c, r) -> list[dict]:
    """Arm M, k03_none (a null cell with per-rep truths on reps 0-4)."""
    k, fail = 3 + r % 2, r >= 18
    test = {} if fail else {"decision": int(r < 3), "decision_up": int(r in (0, 5)),
                            "p_value": 0.01 if r < 3 else (r + 1) / 25, "p_up": 0.5}
    cal = {} if r == 7 else {"estimate": 0.05 - 0.01 * r, "decision": int(r in CAL_REJECT), "decision_up": 0,
                             "p_value": 0.4}
    return [
        rec(r, "dataset", "", k_hat=k, k_ct=3, k_star=k, k_member=2 * k, ranks="pit", phi_short=0, n_const=r % 3),
        rec(r, "observed", "s1.kap100", tri=10 + r, m=r % 3),
        rec(r, "graph_null", N3B, "nulls", NOT_FINITE if fail else DECIDED, obs=10 + r, null_mean=5 + 0.1 * r,
            null_sd=2.0, ratio=(10 + r) / (5 + 0.1 * r), formula=4 + 0.2 * r, factor=300 if r >= 15 else 100,
            repeated=int(r >= 15), mixed=1, accept_rate=0.4 + 0.01 * r, **test),
        rec(r, "graph_null", N1M, "nulls", decision=int(r % 4 == 0), decision_up=0, p_value=0.3),
        rec(r, "n4", "s1.kstar.kap100.theta", "n4", estimate=math.nan if r == 3 else 0.1 + 0.01 * r, k=k,
            decision=int(r in THETA_REJECT), decision_up=int(r % 10 == 0), p_value=0.5, obs=10 + r, rep_mean=8.0,
            B=39, fit_iterations=10 + r % 2, fit_converged=int(r != 6), n_heywood=2 * int(r == 2), n_lower_clip=0,
            rep_zero=int(r == 4)),
        rec(r, "n4", "s1.kstar.kap100.theta_cal", "n4", NOT_FINITE if r == 7 else DECIDED, k=k, **cal),
        rec(r, "n4", "s1.k0.kap100.theta", "n4_k0", estimate=0.105 + 0.01 * r, k=3, decision=int(r in K0_REJECT),
            decision_up=0, p_value=0.5),
        rec(r, "n4r", "n4r", "n4r", estimate=0.2, k=k, decision=int(r in N4R_REJECT), decision_up=0, p_value=0.5,
            c=2.0 if r == 0 else 1.0, target=0.3, pilot_tau=0.31, pilot_tau_min=0.305 if r == 1 else 0.29,
            pilot_tau_max=0.32, mean_floor=1.5, n_evaluations=3, accept_rate=0.6),
        rec(r, "provenance", "ffl.prog", n_tri=2, n_common_parent=0, n_outside_path=1),
        rec(r, "provenance", "none.noprog", n_tri=8 + r, n_common_parent=1, n_outside_path=0),
        rec(r, "timing", "total", seconds=36.0 + r), rec(r, "timing", "n4.k03", seconds=1.0),
        rec(r, "timing", "n4.k04", seconds=2.0), rec(r, "timing", "nulls", seconds=0.5)]


def phi0_rows(c, r) -> list[dict]:
    """The three arm-M phi = 0 cells: the pool of the arm-level size M and the k0 contrasts."""
    s, k = SHIFT[c.name], c.k0 + 1
    rows = [
        rec(r, "dataset", "", k_star=k, k_hat=k, phi_hat=0.01 * r - 0.02, phi_short=int(r == 1), ranks="exact"),
        rec(r, "observed", "s1.kap100", tri=20 + r, m=1 + r % 2),
        rec(r, "graph_null", N1M, "nulls", decision=int((r + s) % 3 == 0), decision_up=int((r + s) % 3 == 0),
            p_value=0.2),
        rec(r, "n4", "s1.kstar.kap100.theta", "n4", estimate=0.3 + 0.01 * r, k=k, decision=int((r + s) % 2 == 0),
            decision_up=0, p_value=0.2),
        rec(r, "n4", "s1.kstar.kap100.theta_m", "n4", estimate=0.1 * r - 0.2 * s, k=k, decision=int(r == 0),
            decision_up=0, p_value=0.2),
        rec(r, "n5", "test", "n5", obs=20 + r, n5_mean=15.0 + s + 0.5 * r, n5_n=39, B=39, decision=int(r == 0),
            decision_up=0, p_value=0.3)]
    if c.name == "k03_phi000" and r == 7:                   # the closure block failed: its three share rows only
        return rows + [rec(r, "closure_share", g, "closure", "failed: LinAlgError", note="closure: singular")
                       for g in ("all", "two_tf", "three_tf")]
    share = {"true_share": 0.05, "share_fisher": 0.2, "n_tri": 30, "n_called": 3, "n_failed": 1, "n_true_ffl": 1,
             "df": 9}
    return rows + [
        rec(r, "closure_share", "all", "closure", estimate=0.1 + 0.01 * r, fit_iterations=12, fit_converged=1,
            n_heywood=0, n_fold_failed=int(r == 0), fold_not_converged=0, **share),
        rec(r, "closure_share", "two_tf", "closure", estimate=0.1, **share),
        rec(r, "closure_share", "three_tf", "closure", "untestable", n_tri=0, df=9),
        rec(r, "closure_test", "F.dsep.other", "closure", n_tests=40, n_decided=38, n_reject=(r + s) % 4, n_failed=2,
            n_decided_fisher=40, n_reject_fisher=5),
        rec(r, "closure_test", "Fw.dcon.other", "closure", n_tests=20, n_decided=20, n_reject=10 + r, n_failed=0,
            n_decided_fisher=20, n_reject_fisher=12),
        rec(r, "closure_triangle", "null.none.noprog", "closure", n_tri=25, n_called=(r * (s + 1)) % 3, n_failed=1,
            n_called_fisher=4, n_failed_fisher=0),
        rec(r, "closure_triangle", "null.cascade.prog", "closure", n_tri=4, n_called=int(r == 0), n_failed=0,
            n_called_fisher=0, n_failed_fisher=0),
        rec(r, "closure_triangle", "alt.ffl.noprog", "closure", n_tri=1, n_called=1, n_failed=0, n_called_fisher=1,
            n_failed_fisher=0)]


def phi1_rows(c, r) -> list[dict]:
    """The three arm-M phi = 1.0 cells: the pool of the arm-level power; N5 for the oracle."""
    k = c.k0 + 1
    return [
        rec(r, "dataset", "", k_star=k, k_hat=k, phi_hat=1.0),
        rec(r, "observed", "s1.kap100", tri=30 + r, m=0),
        rec(r, "n4", "s1.kstar.kap100.theta", "n4", estimate=0.4 + 0.01 * r, k=k, decision=1, decision_up=1,
            p_value=0.025),
        rec(r, "n5", "test", "n5", obs=30 + r, n5_mean=20.0 + r, n5_n=39, B=39, decision=int(r < 3), decision_up=1,
            p_value=0.025),
        rec(r, "closure_share", "all", "closure", estimate=0.5, true_share=0.4, n_tri=15, n_called=7, n_failed=1,
            df=9),
        rec(r, "closure_triangle", "alt.ffl.prog", "closure", n_tri=10, n_called=6 + r % 2, n_failed=1,
            n_called_fisher=8, n_failed_fisher=0),
        rec(r, "closure_triangle", "null.none.noprog", "closure", n_tri=5, n_called=0, n_failed=0, n_called_fisher=0,
            n_failed_fisher=0)]


def clo_rows(c, r) -> list[dict]:
    called = int(r % 2 == 0) if c.name == "phi000" else 0
    return [
        rec(r, "dataset", "", k_star=4, k_hat=4),
        rec(r, "closure_share", "all", "closure", estimate=called / 12, true_share=0.0, n_tri=12, n_called=called,
            n_failed=0, df=9, fit_iterations=9, fit_converged=1, n_heywood=0),
        rec(r, "closure_triangle", "null.none.noprog", "closure", n_tri=12, n_called=called, n_failed=0,
            n_called_fisher=0, n_failed_fisher=0)]


def psi_rows(c, r) -> list[dict]:
    return [
        rec(r, "dataset", "", k_star=4, n_mutual=45, psi_c=0.0 if r == 6 else 0.5 + 0.05 * r, psi_c_zero=int(r == 6)),
        rec(r, "observed", "s1.kap100", tri=25, m=3 + r % 3),
        rec(r, "graph_null", N1M, "nulls", decision=int(r in PSI_REJECT), decision_up=int(r in PSI_REJECT),
            p_value=0.1),
        rec(r, "n4", "s1.kstar.kap100.theta_m", "n4", estimate=math.nan if r == 2 else 0.5 + 0.1 * r, k=4,
            decision=int(r < 5), decision_up=0, p_value=0.1)]


def label_row(r, unit, design_row, label, est=0.0, k=10, v=0.001, status=DECIDED, **fields) -> dict:
    """A ``label`` row: the interval est +- 0.05 at df = floor(D_Kish) - 1 and est +- 0.015 at D - 1."""
    if status != DECIDED:
        extra = {"label": NOT_FINITE} if status == NOT_FINITE else {}
        return rec(r, "label", unit, design_row, status, k=k, **extra, **fields)
    return rec(r, "label", unit, design_row, label=label, decision=int(label in L.DECISIVE), estimate=est,
               lower=est - 0.05, upper=est + 0.05, lower_d1=est - 0.015, upper_d1=est + 0.015, k=k, v=v,
               flag_mc=int(r % 10 == 0), flag_budget=0, **fields)


def a1_cal(r) -> str:
    return L.EXCESS if r < 4 else L.DEFICIT if r < 6 else L.INCONCLUSIVE if r < 16 else L.EXPLAINED


def a1_rows(c, r) -> list[dict]:
    """A1: theta_cal with 4 'excess' and one non-finite interval (x = 5 of 120), theta with 10 and two (x = 12)."""
    k = 10 if r < 80 else 11
    rows = [rec(r, "dataset", "", k_hat=9 if r < 80 else 11, k_ct=10, k_star=k, D=20, d_kish=8.55),
            label_row(r, CAL, "jackknife", a1_cal(r), est=0.001 * (r % 7), k=k,
                      status=NOT_FINITE if r == 119 else DECIDED),
            label_row(r, THETA, "jackknife", L.EXCESS if r < 10 else L.EXPLAINED, est=0.01, k=k,
                      status=NOT_FINITE if r >= 118 else DECIDED)]
    if r < 40:
        member = L.DEFICIT if r < 2 else L.EXCESS if r == 2 else L.EXPLAINED
        rows += [label_row(r, "primary.s2.kap100.theta_cal", "s2", L.EXCESS if r < 5 else L.EXPLAINED, k=k,
                           status="failed: ValueError" if r == 39 else DECIDED),
                 label_row(r, "primary.s2.kap100.theta", "s2", L.EXPLAINED, k=k),
                 label_row(r, "kmember.s1.kap100.theta_cal", "k_member", member, k=20 if r < 30 else 50,
                           k_equal=int(r >= 30))]
    return rows


def null_a_rows(c, r) -> list[dict]:
    rows = [rec(r, "dataset", "", k_hat=9, k_ct=10, k_star=10)]
    for unit in (CAL, THETA):
        bad = c.name == "A3" and r == 5 and unit == CAL      # a failed jackknife
        rows.append(label_row(r, unit, "jackknife", L.EXPLAINED, v=0.002, status=NOT_FINITE if bad else DECIDED))
    return rows


def a4_rows(c, r) -> list[dict]:
    cal = L.EXPLAINED if r < 3 else L.EXCESS if r < 7 else L.INCONCLUSIVE
    return [rec(r, "dataset", "", k_hat=9, k_ct=10, k_star=10), label_row(r, CAL, "jackknife", cal, est=0.3),
            label_row(r, THETA, "jackknife", L.EXPLAINED if r == 0 else L.EXCESS, est=0.3,
                      status=NOT_FINITE if r == 7 else DECIDED)]


def rows_of(c):
    if c.arm == "A":
        return {"A1": a1_rows, "A4": a4_rows}.get(c.name, null_a_rows)
    if c.arm == "M":
        return none_rows if c.regulation == "none" else phi0_rows if c.phi == 0 else phi1_rows
    return psi_rows if c.arm == "PSI" else clo_rows


def truth_frame(rows) -> pd.DataFrame:
    """Truths as ``truth.assemble`` gives them: (rep, score, k, statistic, truth, mc_error, lower, gen_term)."""
    names = ("rep", "score", "k", "statistic", "truth", "mc_error", "lower", "gen_term")
    out = pd.DataFrame([dict(zip(names, row)) for row in rows])
    return out.assign(kappa=10.0, truth_log_mean=out["truth"] + 0.01, truth_mean_log=out["truth"] - 0.01,
                      gen_se=0.03, n4_se=0.04, flagged=False)


NAN = math.nan
TRUTHS = {
    "sim.motifs.M.k03_none": truth_frame(
        [(r, "s1", 3 + r % 2, "theta", 0.02 * r, NAN, NAN, 1.0 + 0.1 * r) for r in range(5)]
        + [(r, "s1", 3 + r % 2, "theta_cal", 0.01 * r, NAN, NAN, 1.0) for r in range(5)]),
    "sim.motifs.M.k03_phi100": truth_frame(
        [(r, "s1", 4, "theta", 0.35, NAN, NAN, 3.0 + 0.1 * r) for r in range(4)]
        + [(r, "s1", 4, "theta_cal", 0.3, NAN, NAN, 1.0) for r in range(4)]),
    "sim.motifs.A.A1": truth_frame(
        [(None, "s1", 10, "theta_cal", 0.02, 0.005, NAN, 2.0), (None, "s1", 11, "theta_cal", 0.2, 0.02, NAN, 2.0),
         (None, "s1", 10, "theta", 0.0, 0.001, NAN, 2.0), (None, "s1", 11, "theta", 0.0, 0.001, NAN, 2.0)]
        + [(None, "s2", k, stat, 0.0, 0.001, NAN, 2.0) for k in (10, 11) for stat in ("theta_cal", "theta")]),
    "sim.motifs.A.A2": truth_frame([(None, "s1", 10, stat, 0.0, 0.001, NAN, 2.0) for stat in ("theta_cal", "theta")]),
    "sim.motifs.A.A3": truth_frame([(None, "s1", 10, stat, 0.0, 0.001, NAN, 2.0) for stat in ("theta_cal", "theta")]),
    "sim.motifs.A.A4": truth_frame([(None, "s1", 10, "theta_cal", 0.3, 0.01, 0.2, 2.0),
                                    (None, "s1", 10, "theta", 0.4, 0.01, 0.25, 2.0)]),
}


def given_truths(root, c) -> pd.DataFrame:
    return TRUTHS.get(c.label, pd.DataFrame(columns=list(truth.TABLE_COLUMNS)))


def write(root, c, replicates=None) -> None:
    reps = list(range(c.R) if replicates is None else replicates)
    fn = rows_of(c)
    store.Store(root.parent, c.label).write(reps, [row for r in reps for row in fn(c, r)])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("c3") / "motifs"
    cells = [dataclasses.replace(c, R=R_OF[(c.arm, c.name)]) for c in design.cells() if (c.arm, c.name) in R_OF]
    for c in cells:
        write(root, c, range(STORED[(c.arm, c.name)]) if (c.arm, c.name) in STORED else None)
    patch = pytest.MonkeyPatch()
    patch.setattr(truth, "assemble", given_truths)
    yield SimpleNamespace(root=root, cells=cells, built=T.build(root, cells))
    patch.undo()


# ----------------------------------------------------------------------------- independent arithmetic
def cp(x, n) -> tuple[float, float]:
    """Clopper-Pearson two-sided 95% limits by Beta quantiles."""
    return (0.0 if x == 0 else float(stats.beta.ppf(0.025, x, n - x + 1)),
            1.0 if x == n else float(stats.beta.ppf(0.975, x + 1, n - x)))


def kg(x, m) -> tuple[float, float, float, float]:
    """(rate, lower, upper, n_eff) of a pooled rate by the Korn-Graubard rule of ``shared.mc_interval``."""
    x, m = np.asarray(x, dtype=float), np.asarray(m, dtype=float)
    use = m >= 1
    N, X, clusters = m.sum(), x.sum(), int(use.sum())
    p = X / N
    v = clusters / (clusters - 1) * ((x[use] - p * m[use]) ** 2).sum() / N ** 2
    n_eff = min(N, clusters) if p in (0.0, 1.0) else min(N, p * (1 - p) / v) if v > 0 else N
    return (p,) + cp(p * n_eff, n_eff) + (n_eff,)


def newcombe(a, b, c, d) -> tuple[float, float]:
    """Newcombe (1998) method 10 for p1 - p2 on paired data: a both, b first only, c second only, d neither."""
    n, z = a + b + c + d, stats.norm.ppf(0.975)

    def wilson(x):
        p = x / n
        centre, half = (p + z * z / (2 * n)), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)

    p1, p2 = (a + b) / n, (a + c) / n
    (l1, u1), (l2, u2) = wilson(a + b), wilson(a + c)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    num = a * d - b * c
    num = num - n / 2 if num > n / 2 else 0.0 if num >= 0 else num
    phi = num / math.sqrt(den) if den else 0.0
    down = math.sqrt((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2)
    up = math.sqrt((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2)
    return p1 - p2 - down, p1 - p2 + up


def bradley(lo, hi) -> str:
    return ("calibrated" if lo >= 0.025 and hi <= 0.075 else "anti-conservative" if lo > 0.075
            else "conservative" if hi < 0.025 else "unclear")


def t_limits(values) -> tuple[float, float, float]:
    v = np.asarray(values, dtype=float)
    se = v.std(ddof=1) / math.sqrt(v.size)
    half = stats.t.ppf(0.975, v.size - 1) * se
    return se, v.mean() - half, v.mean() + half


def one(table: pd.DataFrame, **where) -> pd.Series:
    mask = np.ones(len(table), dtype=bool)
    for column, value in where.items():
        mask &= (table[column] == value).to_numpy(dtype=bool, na_value=False)
    assert mask.sum() == 1, (where, int(mask.sum()))
    return table[mask].iloc[0]


def approx(value, rel=1e-9, abs=1e-12):
    return pytest.approx(value, rel=rel, abs=abs)


# ----------------------------------------------------------------------------- units
def test_parse_unit_reads_every_format_of_the_record_layout():
    assert T.parse_unit("dataset", "") == {}
    for score in ("s1", "s2", "fadj", "lw"):
        for token, kappa in (("kap025", 2.5), ("kap050", 5.0), ("kap100", 10.0), ("kap200", 20.0)):
            assert T.parse_unit("observed", f"{score}.{token}") == {"score": score, "kappa": kappa}
            for null in ("n1", "n1b", "n3", "n3b"):
                for stat in ("tri", "m"):
                    for B in (199, 39):
                        assert T.parse_unit("graph_null", f"{score}.{token}.{null}.{stat}.b{B:03d}") == {
                            "score": score, "kappa": kappa, "null": null, "statistic": stat, "B": B}
    for role in ("kstar", "k0", "kmis_low", "kmis_high", "kmember"):
        for stat in ("theta", "theta_cal", "theta_m"):
            assert T.parse_unit("n4", f"s1.{role}.kap025.{stat}") == {"score": "s1", "role": role, "kappa": 2.5,
                                                                       "statistic": stat}
    assert T.parse_unit("n4", "s2.kstar.kap100.theta_cal")["score"] == "s2"
    assert [T.parse_unit("n4r", u) for u in ("n4r", "n4r_nott")] == [{"variant": "n4r"}, {"variant": "n4r_nott"}]
    assert [T.parse_unit("n5", u) for u in ("test", "oracle")] == [{"kind": "test"}, {"kind": "oracle"}]
    for member, score, stat in (("primary", "s1", "theta"), ("kmember", "s1", "theta_cal"), ("primary", "s2", "theta")):
        assert T.parse_unit("label", f"{member}.{score}.kap100.{stat}") == {
            "member": member, "score": score, "kappa": 10.0, "statistic": stat}
    assert T.parse_unit("closure_test", "Fw.dsep.other") == {"given": "Fw", "dsep": 1, "true_ffl": 0}
    assert T.parse_unit("closure_test", "F.dcon.ffl") == {"given": "F", "dsep": 0, "true_ffl": 1}
    classes = ("ffl", "cascade", "common_regulator", "co_regulation", "one_arc", "none", "mutual")
    for name in classes:
        for token, flag in (("prog", 1), ("noprog", 0)):
            assert T.parse_unit("provenance", f"{name}.{token}") == {"prov_class": name, "shares_program": flag}
            for null, held in (("null", 1), ("alt", 0)):
                assert T.parse_unit("closure_triangle", f"{null}.{name}.{token}") == {
                    "iu_null": held, "prov_class": name, "shares_program": flag}
    assert [T.parse_unit("closure_share", g)["group"] for g in ("all", "two_tf", "three_tf")] == ["all", "two_tf",
                                                                                                  "three_tf"]
    blocks = ("generate", "observe", "k", "truth", "nulls", "n3b_kappa", "jackknife", "s2", "fit", "closure", "n4r",
              "n4r_nott", "n5", "n5_oracle", "variants", "total")
    assert [T.parse_unit("timing", b) for b in blocks] == [{"block": b} for b in blocks]
    assert T.parse_unit("timing", "n4.k07") == {"block": "n4", "k": 7}
    for method, unit in (("observed", "s1"), ("graph_null", "s1.kap100.n9.tri.b199"), ("n4", "s1.kstar.kap100.tri"),
                         ("label", "primary.s1.kap10.theta"), ("closure_share", "four_tf"), ("dataset", "x"),
                         ("graph_null", "s1.kap100.n3b.tri.199"), ("unknown", "x"), ("timing", "")):
        with pytest.raises(ValueError):
            T.parse_unit(method, unit)


# ----------------------------------------------------------------------------- size and power
def test_size_row_counts_limits_label_and_size_formula(world):
    table = world.built[T.SIZE_POWER]
    row = one(table, cell="k03_none", unit=N3B, quantity="rejection_rate", side="two-sided")
    assert [row[c] for c in ("R", "n_decided", "n_untestable", "n_failed", "n_events", "n", "x", "B")] == \
        [20, 20, 0, 2, 3, 18, 3, 199]
    lo, hi = cp(3, 18)
    assert (row["rate"], row["lo"], row["hi"]) == (approx(3 / 18), approx(lo), approx(hi))
    assert row["kind"] == "size against H0_prog" and row["test"] == "N3b Tri" and row["design_row"] == "nulls"
    assert row["label"] == "not resolved at R = 18" and row["p_calibrated"] == S.p_calibrated(18) == 0.0
    assert row["one_sided"] == "" and row["class"] == "X" and row["hypothesis"] == "H0_prog"
    r = np.arange(20)
    obs, null, formula = 10.0 + r, 5 + 0.1 * r, 4 + 0.2 * r
    assert row["obs_mean"] == approx(obs.mean()) and row["null_mean"] == approx(null.mean())
    assert row["ratio_mean"] == approx((obs / null).mean()) and row["ratio_formula"] == approx((obs / formula).mean())
    mu_w, sigma_w, mu_0, sigma_0 = obs.mean(), obs.std(ddof=1), formula.mean(), 2.0
    predicted = stats.norm.cdf((mu_w - mu_0 - 1.96 * sigma_0) / sigma_w) + \
        stats.norm.cdf((mu_0 - 1.96 * sigma_0 - mu_w) / sigma_w)
    poisson = stats.norm.cdf((mu_w - mu_0 - 1.96 * math.sqrt(mu_0)) / sigma_w) + \
        stats.norm.cdf((mu_0 - 1.96 * math.sqrt(mu_0) - mu_w) / sigma_w)
    assert [row[c] for c in ("mu_w", "sigma_w", "formula_mean", "sigma_0")] == [approx(v) for v in (
        mu_w, sigma_w, mu_0, sigma_0)]
    assert row["predicted_size"] == approx(predicted) and row["poisson_size"] == approx(poisson)
    assert row["predicted_size_mc"] == approx(stats.norm.cdf((mu_w - null.mean() - 3.92) / sigma_w)
                                              + stats.norm.cdf((null.mean() - 3.92 - mu_w) / sigma_w))
    assert hi < predicted and row["agreement"] == "formula over-predicts"
    m = 0.3 * 1100 / 3                                      # k = k0 programs, m genes expected on one program
    assert (row["clique_k"], row["clique_m"]) == (3, approx(m))
    assert row["clique_limit"] == approx(3 * m * (m - 1) / (m - 2) ** 2)
    upper = one(table, cell="k03_none", unit=N3B, quantity="rejection_rate", side="upper")
    assert (upper["x"], upper["n"], upper["n_failed"]) == (2, 18, 2) and math.isnan(upper["predicted_size"])
    assert (upper["lo"], upper["hi"]) == tuple(approx(v) for v in cp(2, 18))


def test_kinds_of_rate_tests_of_n4_and_a_decided_test_with_a_failed_estimate(world):
    table = world.built[T.SIZE_POWER]
    rates = table[table["quantity"] == "rejection_rate"]
    kinds = rates.groupby("cell")["kind"].agg(lambda v: sorted(set(v))).to_dict()
    assert kinds["psi030"] == ["rejection rate"] and kinds["k03_phi100"] == ["power"]
    assert kinds["k03_phi000"] == ["size against H0_FFL"] and kinds["k03_none"] == ["size against H0_prog"]
    assert set(rates.loc[rates["cell"].isin(["psi030", "k03_phi100"]), "label"]) == {""}
    assert "k08_none" not in set(table["cell"]) and "A1" not in set(table["cell"])     # incomplete; no test rows
    theta = one(rates, cell="k03_none", unit="s1.kstar.kap100.theta", side="two-sided")
    assert (theta["test"], theta["statistic"], theta["role"], theta["B"]) == ("N4 Tri", "tri", "kstar", 39)
    assert (theta["n"], theta["x"], theta["n_failed"]) == (20, 6, 0)        # rep 3: a NaN estimate, a decided test
    assert theta["ratio_mean"] == approx(((10.0 + np.arange(20)) / 8.0).mean())
    cal = one(rates, cell="k03_none", unit="s1.kstar.kap100.theta_cal", side="two-sided")
    assert (cal["test"], cal["n"], cal["x"], cal["n_failed"]) == ("N4 ratio", 19, 8, 1)
    assert one(rates, cell="k03_none", unit="s1.kstar.kap100.theta", side="upper")["x"] == 2
    n5 = one(rates, cell="k03_phi100", unit="test", side="two-sided")
    assert (n5["test"], n5["x"], n5["n"], n5["label"]) == ("N5 Tri", 3, 4, "") and math.isnan(n5["p_calibrated"])
    assert one(rates, cell="k03_none", unit="n4r", side="two-sided")["test"] == "N4+R Tri"


def test_one_sided_statements_at_the_counts_of_the_key_and_class_wording(world):
    def said(x, n):
        return T.one_sided(*I.clopper_pearson(x, n))

    assert (said(14, 100), said(13, 100), said(9, 50), said(8, 50)) == (T.ANTI, "", T.ANTI, "")
    assert (said(4, 100), said(5, 100), said(5, 120), said(6, 120)) == (T.NOT_ANTI, "", T.NOT_ANTI, "")
    assert said(0, 40) == said(0, 50) == T.NOT_ANTI and said(1, 50) == "" and said(0, 30) == ""
    assert T.bradley_columns(0.03, 0.07, "X", 1200)["label"] == "within the band at R = 1200"
    assert T.bradley_columns(0.03, 0.07, "D", 1200)["label"] == "calibrated"
    assert T.bradley_columns(0.0, 0.2, "X", 50) == {"label": "not resolved at R = 50", "one_sided": "",
                                                    "p_calibrated": S.p_calibrated(50)}
    assert T.bradley_columns(0.0, 0.2, "D", 1200, 400.4)["p_calibrated"] == S.p_calibrated(400)
    for name, column in ((T.SIZE_POWER, "label"), (T.CLOSURE, "label"), (T.LABELS, "coverage_label")):
        table = world.built[name]
        printed = set(table.loc[table["class"] == "X", column])
        assert not printed & {"calibrated", "unclear"} and any(v.startswith("not resolved at R = ") for v in printed)


def test_qq_data_are_empirical_quantiles_of_the_two_sided_p_values(world):
    table = world.built[T.SIZE_POWER]
    qq = table[(table["cell"] == "k03_none") & (table["unit"] == N3B) & (table["quantity"] == "p_quantile")]
    assert list(qq["level"]) == list(T.QQ_LEVELS) and set(qq["n"]) == {18} and set(qq["side"]) == {"two-sided"}
    p = np.sort([0.01] * 3 + [(r + 1) / 25 for r in range(3, 18)])
    for level, quantile, ecdf in zip(qq["level"], qq["p_quantile"], qq["p_ecdf"]):
        assert quantile == p[math.ceil(level * 18 - 1e-9) - 1] and ecdf == approx(np.mean(p <= level))
    assert not ((table["quantity"] == "p_quantile") & table["cell"].isin(["psi030", "k03_phi100"])).any()


# ----------------------------------------------------------------------------- bias, estimand gap, oracle
def test_arm_m_bias_rmse_and_estimand_gap_with_t_intervals(world):
    table = world.built[T.BIAS]
    row = one(table, cell="k03_none", quantity="estimator_error", statistic="theta")
    e = np.array([0.1 + 0.01 * r - 0.02 * r for r in (0, 1, 2, 4)])          # rep 3 has no finite estimate
    assert [row[c] for c in ("R", "n", "n_failed", "n_no_truth")] == [5, 4, 1, 0] and row["interval"] == "t"
    se, lo, hi = t_limits(e)
    assert [row[c] for c in ("bias", "bias_se", "bias_lo", "bias_hi")] == [approx(v) for v in (e.mean(), se, lo, hi)]
    _, lo2, hi2 = t_limits(e * e)
    assert [row[c] for c in ("rmse", "rmse_lo", "rmse_hi")] == [approx(v) for v in (
        math.sqrt((e * e).mean()), math.sqrt(max(lo2, 0.0)), math.sqrt(hi2))]
    truths = np.array([0.0, 0.02, 0.04, 0.08])
    assert row["truth"] == approx(truths.mean()) and row["truth_se"] == approx(0.05)
    assert row["truth_log_mean"] == approx(truths.mean() + 0.01) and row["bias_log_mean"] == approx(e.mean() - 0.01)
    assert row["bias_mean_log"] == approx(e.mean() + 0.01) and math.isnan(row["truth_mc_error"])
    cal = one(table, cell="k03_none", quantity="estimator_error", statistic="theta_cal")
    assert (cal["n"], cal["bias"]) == (5, approx(np.mean([0.05 - 0.02 * r for r in range(5)])))

    gap = one(table, cell="k03_none", quantity="estimand_gap")                # no regulation: the oracle is 0
    g = np.array([0.02 * r for r in range(5)])
    assert [gap[c] for c in ("n", "value", "se", "lo", "hi", "oracle")] == [5] + [approx(v) for v in (
        g.mean(), *t_limits(g), 0.0)]
    gap = one(table, cell="k03_phi100", quantity="estimand_gap")
    oracle = np.array([3.0 + 0.1 * r - math.log(20.0 + r) for r in range(4)])
    assert [gap[c] for c in ("n", "value", "se", "lo", "hi")] == [4] + [approx(v) for v in (
        (0.35 - oracle).mean(), *t_limits(0.35 - oracle))]
    assert gap["oracle"] == approx(oracle.mean()) and gap["statistic"] == "theta"


def test_cell_level_oracle_and_its_replicate_bootstrap(world):
    table = world.built[T.BIAS]
    none = one(table, cell="k03_none", quantity="oracle_cell")
    assert (none["value"], none["interval"], none["n"]) == (0.0, "0 by definition", 0)
    row = one(table, cell="k03_phi100", quantity="oracle_cell")
    assert row["value"] == approx(math.log(31.5) - math.log(21.5)) and (row["n"], row["n_n5"]) == (4, 156)
    values = np.array([[30.0 + r, 39 * (20.0 + r), 39.0] for r in range(4)])
    lo, hi = S.bootstrap_interval(values, lambda v: math.log(v[:, 0].mean()) - math.log(v[:, 1].sum() / v[:, 2].sum()),
                                  "sim.motifs.M.k03_phi100.mcboot.oracle")
    assert (row["lo"], row["hi"]) == (approx(lo), approx(hi)) and lo < row["value"] < hi
    s = SHIFT["k08_phi000"]                                 # N5 means that differ by replicate
    means = np.array([15.0 + s + 0.5 * r for r in range(10)])
    assert one(table, cell="k08_phi000", quantity="oracle_cell")["value"] == approx(
        math.log(np.mean(20.0 + np.arange(10))) - math.log(means.mean()))


def test_arm_a_bias_against_the_truth_of_each_dataset_own_k(world):
    table = world.built[T.BIAS]
    rows = table[(table["cell"] == "A1") & (table["member"] == "primary") & (table["score"] == "s1")
                 & (table["statistic"] == "theta_cal")]
    r = np.arange(119)                                      # rep 119: no finite estimate
    e = 0.001 * (r % 7) - np.where(r < 80, 0.02, 0.2)
    row = rows[rows["k"].isna()].iloc[0]
    assert [row[c] for c in ("R", "n", "n_failed", "n_no_truth")] == [120, 119, 1, 0]
    half = 1.96 * e.std(ddof=1) / math.sqrt(119)
    assert [row[c] for c in ("bias", "bias_se", "bias_lo", "bias_hi")] == [approx(v) for v in (
        e.mean(), e.std(ddof=1) / math.sqrt(119), e.mean() - half, e.mean() + half)]
    half2 = 1.96 * (e * e).std(ddof=1) / math.sqrt(119)
    assert [row[c] for c in ("rmse", "rmse_lo", "rmse_hi")] == [approx(v) for v in (
        math.sqrt((e * e).mean()), math.sqrt((e * e).mean() - half2), math.sqrt((e * e).mean() + half2))]
    assert row["truth_mc_error"] == approx(0.02) and row["interval"] == T.NORMAL_INTERVAL
    k10, k11 = (rows[rows["k"] == k].iloc[0] for k in (10, 11))
    assert (k10["n"], k10["truth"], k10["truth_mc_error"]) == (80, approx(0.02), approx(0.005))
    assert (k11["n"], k11["n_failed"], k11["bias"]) == (39, 1, approx(e[80:].mean()))
    member = one(table, cell="A1", member="kmember", statistic="theta_cal", n_no_truth=40)
    assert (member["n"], member["R"]) == (0, 40) and math.isnan(member["bias"])
    assert one(table[table["k"].isna()], cell="A4", statistic="theta")["truth_lower"] == approx(0.25)


# ----------------------------------------------------------------------------- provenance
def test_provenance_shares_with_t_intervals_over_datasets(world):
    table = world.built[T.PROVENANCE]
    r = np.arange(20)
    row = one(table, cell="k03_none", prov_class="ffl", shares_program="prog")
    share = 2 / (10.0 + r)
    assert [row[c] for c in ("R", "n", "n_no_triangle", "n_tri", "n_outside_path", "n_common_parent")] == \
        [20, 20, 0, 40, 20, 0]
    assert [row[c] for c in ("share", "share_se", "share_lo", "share_hi")] == [approx(v) for v in (
        share.mean(), *t_limits(share))]
    assert row["pooled_share"] == approx(40 / 390) and row["outside_path_share"] == approx(0.5)
    margin = one(table, cell="k03_none", prov_class="ffl", shares_program="any")
    assert (margin["n_tri"], margin["share"]) == (40, approx(share.mean()))
    other = one(table, cell="k03_none", prov_class="any", shares_program="noprog")
    assert (other["n_tri"], other["common_parent_share"]) == (350, approx(20 / 350))
    assert other["mean_tri"] == approx(np.mean(8.0 + r))


# ----------------------------------------------------------------------------- closure
def test_closure_rates_per_cell_are_pooled_over_datasets(world):
    table = world.built[T.CLOSURE]
    cell = table[table["cell"] == "k03_phi000"]
    r = np.arange(7)                                        # replicate 7: the closure block failed
    x, m = np.append((r + 1) % 4, 0), np.append(np.full(7, 38), 0)
    row = one(cell, quantity="test_size", given="F")
    assert [row[c] for c in ("datasets", "n_failed_datasets", "clusters", "n_tests", "n_failed", "x")] == \
        [8, 1, 7, 266, 14, int(x.sum())]
    found = I.korn_graubard(x, m)
    rate, lo, hi, n_eff = kg(x, m)
    assert (found.rate, found.lower, found.upper, found.n_eff) == tuple(approx(v, rel=1e-7) for v in (
        rate, lo, hi, n_eff))
    assert [row[c] for c in ("rate", "lo", "hi", "n_eff", "design_effect")] == [approx(v) for v in (
        found.rate, found.lower, found.upper, found.n_eff, 266 / found.n_eff)]
    boot = S.bootstrap_interval(np.column_stack([x, m]).astype(float), S.ratio_of_sums,
                                "sim.motifs.M.k03_phi000.mcboot.closure.test_size.F")
    assert (row["boot_lo"], row["boot_hi"]) == tuple(approx(v) for v in boot) and row["interval"] == "Korn-Graubard"
    assert row["label"] == S.class_wording(bradley(lo, hi), "X", 7) and row["kind"] == "size"
    assert row["p_calibrated"] == S.p_calibrated(n_eff) and row["one_sided"] == T.one_sided(lo, hi)
    assert (row["fisher_n"], row["fisher_x"], row["fisher_rate"]) == (280, 35, approx(0.125))
    assert one(cell, quantity="test_size", given="all")["x"] == row["x"]     # the Fw tests here are not d-separated
    other = one(cell, quantity="test_nonffl_rate", given="Fw")
    assert (other["x"], other["n_tests"], other["label"]) == (int((10 + r).sum()), 140, "")
    assert other["kind"] == "non-FFL rejection rate (not a size)"

    size = one(cell, quantity="triangle_size", prov_class="all")
    called = (r * 2) % 3 + (r == 0)                         # triangles without a call are left out and counted
    assert (size["x"], size["n_tests"], size["n_failed"]) == (int(called.sum()), 7 * 28, 7)
    assert (size["rate"], size["lo"], size["hi"]) == tuple(approx(v, rel=1e-7) for v in kg(called, np.full(7, 28))[:3])
    cascade = one(cell, quantity="triangle_size", prov_class="cascade")
    assert (cascade["x"], cascade["n_tests"]) == (1, 28)
    power = one(cell, quantity="triangle_power")
    assert (power["x"], power["n_tests"], power["rate"], power["n_eff"], power["label"]) == (7, 7, 1.0, 7.0, "")
    assert (power["lo"], power["hi"]) == (approx(cp(7, 7)[0]), 1.0)

    bias = one(cell, quantity="share_bias", group="all")
    d = 0.1 + 0.01 * r - 0.05
    half = 1.96 * d.std(ddof=1) / math.sqrt(7)
    assert [bias[c] for c in ("datasets", "n_failed_datasets", "n_untestable", "clusters", "n_tests", "x")] == \
        [8, 1, 0, 7, 210, 21]
    assert [bias[c] for c in ("bias", "bias_lo", "bias_hi", "fisher_bias", "true_share_mean")] == [
        approx(v) for v in (d.mean(), d.mean() - half, d.mean() + half, 0.15, 0.05)]
    assert one(cell, quantity="share_bias", group="three_tf")["n_untestable"] == 7


def test_arm_level_closure_rows_with_cells_per_label_and_expected_cells(world):
    table = world.built[T.CLOSURE]
    x, m, own = [], [], []
    for name, R in (("k00_phi000", 6), ("k03_phi000", 8), ("k08_phi000", 10)):
        r = np.arange(R if name != "k03_phi000" else 7)
        xs, ms = (r * (SHIFT[name] + 1)) % 3 + (r == 0), np.full(r.size, 28)
        if name == "k03_phi000":
            xs, ms = np.append(xs, 0), np.append(ms, 0)
        x, m = np.append(x, xs), np.append(m, ms)
        own.append((name, int(r.size)) + kg(xs, ms))
    row = one(table, quantity="arm_size", pool="M")
    assert row["cell"] == "k00_phi000+k03_phi000+k08_phi000" and row["arm"] == "M" and row["class"] == "X"
    assert [row[c] for c in ("datasets", "n_failed_datasets", "clusters", "n_cells", "n_tests", "x")] == \
        [24, 1, 23, 3, 23 * 28, int(x.sum())]
    found = I.korn_graubard(x, m)
    assert [row[c] for c in ("rate", "lo", "hi", "n_eff", "design_effect")] == [approx(v) for v in (
        found.rate, found.lower, found.upper, found.n_eff, found.n_tests / found.n_eff)]
    assert (row["rate"], row["lo"], row["hi"]) == tuple(approx(v, rel=1e-7) for v in kg(x, m)[:3])
    pooled = bradley(found.lower, found.upper)
    assert row["label"] == S.class_wording(pooled, "X", 23) and "calibrated" not in row["label"]
    assert (row["boot_lo"], row["boot_hi"]) == tuple(approx(v) for v in S.bootstrap_interval(
        np.column_stack([x, m]), S.ratio_of_sums, "sim.motifs.M.mcboot.closure_size"))

    cell_labels = [bradley(lo, hi) for _, _, _, lo, hi, _ in own]
    assert row["cells_same_label"] == sum(b == pooled for b in cell_labels)
    expected = 0.0                                          # exact binomial arithmetic at each cell's rounded n_eff
    for _, _, _, _, _, n_eff in own:
        n = max(1, math.floor(n_eff + 0.5))
        expected += sum(stats.binom.pmf(k, n, 0.05) for k in range(n + 1) if bradley(*cp(k, n)) == pooled)
    assert row["cells_expected"] == approx(expected, rel=1e-8) and 0 < expected <= 3
    assert T.expected_cells([n_eff for *_, n_eff in own], pooled) == approx(expected, rel=1e-8)
    assert [row[c] for c in ("cells_anti_conservative", "cells_conservative", "cells_within_band",
                             "cells_not_resolved", "cells_none")] == [
        cell_labels.count(b) for b in ("anti-conservative", "conservative", "calibrated", "unclear", "none")]
    assert row["cell_labels"] == "; ".join(f"{name}: {S.class_wording(b, 'X', n)}"
                                           for (name, n, *_), b in zip(own, cell_labels))

    clo = one(table, quantity="arm_size", pool="CLO")       # the phi = 1.0 cell has no call: n_eff = min(N, R+)
    assert (clo["cell"], clo["datasets"], clo["x"], clo["n_tests"]) == ("phi000+phi100", 9, 3, 108)
    assert one(table, cell="phi100", quantity="triangle_size", prov_class="all")["n_eff"] == 4.0
    power = one(table, quantity="arm_power", pool="power")
    calls = np.array([6 + r % 2 for r in range(4)] * 3)
    assert (power["datasets"], power["x"], power["n_tests"], power["label"]) == (12, int(calls.sum()), 108, "")
    by_hand = kg(calls, np.full(12, 9))[:3]
    assert (power["rate"], power["lo"], power["hi"]) == tuple(approx(v, rel=1e-7) for v in by_hand)
    assert pd.isna(power["cells_same_label"]) and power["kind"] == "power"
    assert (power["boot_lo"], power["boot_hi"]) == tuple(approx(v) for v in S.bootstrap_interval(
        np.column_stack([calls, np.full(12, 9)]).astype(float), S.ratio_of_sums, "sim.motifs.M.mcboot.closure_power"))
    assert not (table["pool"] == "A").any()                 # no closure rows in the arm-A cells written here
    assert T.expected_cells([10.0, math.nan], "unclear") != T.expected_cells([10.0, math.nan], "unclear")
    assert T.expected_cells([0.2], "unclear") == approx(1.0)                # n = 1: every count is 'unclear'


# ----------------------------------------------------------------------------- labels (arm A)
def test_label_rates_keep_failures_in_their_own_column(world):
    table = world.built[T.LABELS]
    rates = table[(table["cell"] == "A1") & (table["quantity"] == "label_rate")]
    row = one(rates, unit=CAL, label=L.EXCESS)
    assert [row[c] for c in ("R", "n_decided", "n_failed", "n", "x", "x_rule", "n_rule")] == [120, 120, 1, 119, 4, 5,
                                                                                               120]
    assert (row["rate"], row["lo"], row["hi"]) == (approx(4 / 119), *(approx(v) for v in cp(4, 119)))
    assert (row["rate_rule"], row["lo_rule"], row["hi_rule"]) == (approx(5 / 120), *(approx(v) for v in cp(5, 120)))
    assert row["hi_rule"] <= 0.10 and row["error_kind"] == "false 'excess'" and row["class"] == "D"
    theta = one(rates, unit=THETA, label=L.EXCESS)
    assert (theta["x"], theta["n"], theta["n_failed"], theta["x_rule"]) == (10, 118, 2, 12) and theta["lo_rule"] > 0.05
    deficit = one(rates, unit=CAL, label=L.DEFICIT)
    assert (deficit["x"], deficit["error_kind"]) == (2, "false 'deficit'") and pd.isna(deficit["x_rule"])
    assert one(rates, unit=CAL, label=L.INCONCLUSIVE)["x"] == 10 and one(rates, unit=CAL, label=L.EXPLAINED)["x"] == 103
    decisive = one(rates, unit=CAL, label="decisive")
    assert (decisive["x"], decisive["x_rule"], decisive["n_rule"]) == (6, 7, 120)
    member = one(rates, unit="kmember.s1.kap100.theta_cal", label="decisive")
    assert [member[c] for c in ("R", "n", "x", "n_k_equal")] == [40, 40, 3, 10] and member["class"] == "X"
    assert (member["lo"], member["hi"]) == tuple(approx(v) for v in cp(3, 40))
    s2 = one(rates, unit="primary.s2.kap100.theta_cal", label="decisive")   # a failed S2 fit
    assert (s2["x"], s2["n"], s2["n_failed"], s2["x_rule"], s2["n_rule"]) == (5, 39, 1, 6, 40)
    a4 = one(table, cell="A4", quantity="label_rate", unit=CAL, label=L.EXPLAINED)
    assert (a4["x"], a4["n"]) == (3, 8) and a4["error_kind"].startswith("'explained'")
    assert one(table, cell="A3", quantity="label_rate", unit=CAL, label=L.DEFICIT)["error_kind"] == ""


def test_cross_table_against_the_point_label_of_the_truth_at_the_dataset_k(world):
    table = world.built[T.LABELS]
    cross = table[(table["cell"] == "A1") & (table["quantity"] == "cross_table") & (table["unit"] == CAL)]
    assert len(cross) == 25 and cross["x"].sum() == 120
    truths = {10: 0.02, 11: 0.2}
    true = [L.point_label(truths[10 if r < 80 else 11]) for r in range(120)]
    seen = [NOT_FINITE if r == 119 else a1_cal(r) for r in range(120)]
    assert set(true) == {L.EXPLAINED, L.EXCESS}
    for a in T.DATASET_LABELS:
        for b in T.TRUE_LABELS:
            assert one(cross, label=a, true_label=b)["x"] == sum(s == a and t == b for s, t in zip(seen, true)), (a, b)
    assert one(cross, label=L.EXCESS, true_label=L.EXPLAINED)["x"] == 4
    assert one(cross, label=NOT_FINITE, true_label=L.EXCESS)["x"] == 1
    counts = table[(table["cell"] == "A1") & (table["quantity"] == "true_label") & (table["unit"] == CAL)]
    assert one(counts, true_label=L.EXCESS)["x"] == 40 and one(counts, true_label=L.EXPLAINED)["x"] == 80
    member = table[(table["cell"] == "A1") & (table["quantity"] == "true_label")
                   & (table["unit"] == "kmember.s1.kap100.theta_cal")]
    assert one(member, true_label=T.NO_TRUTH)["x"] == 40    # no truth at the member k


def test_coverage_at_both_df_reads_the_truth_of_the_dataset_own_k(world):
    table = world.built[T.LABELS]
    cov = table[(table["cell"] == "A1") & (table["quantity"] == "coverage") & (table["unit"] == CAL)]
    kish = one(cov, df_form="kish", subset="all")           # est +- 0.05 covers 0.02 (k = 10), not 0.2 (k = 11)
    assert [kish[c] for c in ("R", "n", "x", "n_failed", "n_no_truth", "x_rule", "n_rule")] == [120, 119, 80, 1, 0, 80,
                                                                                                 120]
    assert (kish["lo"], kish["hi"]) == tuple(approx(v) for v in cp(80, 119)) and kish["class"] == "D"
    assert kish["coverage_label"] == "under-covering" and kish["rate_rule"] == approx(80 / 120)
    d1 = one(cov, df_form="d1", subset="all")               # est +- 0.015 covers 0.02 only where est >= 0.005
    covering = sum(1 for r in range(80) if 0.001 * (r % 7) + 0.015 >= 0.02)
    assert (d1["x"], d1["n"], d1["class"]) == (covering, 119, "X") and covering == 22
    small = one(cov, df_form="kish", subset=T.SMALL_MC)     # the truth at k = 11 has a Monte Carlo error > delta / 10
    assert (small["x"], small["n"], small["n_failed"]) == (80, 80, 0) and 0.02 > L.DELTA / 10 > 0.005
    assert small["coverage_label"] == S.class_wording(S.coverage_label(*cp(80, 80)), "X", 80)
    a4 = one(table, cell="A4", quantity="coverage", unit=THETA, df_form="kish", subset="all")
    assert (a4["x"], a4["n"], a4["n_failed"]) == (0, 7, 1)   # est 0.3 +- 0.05 against the truth 0.4
    pooled = one(table, cell="A1+A2+A3+A4", quantity="coverage", statistic="theta_cal", df_form="kish", subset="all")
    assert [pooled[c] for c in ("x", "n", "n_failed", "x_rule", "n_rule")] == [99, 138, 2, 99, 140]
    assert pooled["class"] == "D" and pooled["coverage_label"] == "under-covering"
    assert (pooled["lo_rule"], pooled["hi_rule"]) == tuple(approx(v) for v in cp(99, 140))


def test_v_s_flag_shares_and_k_distributions(world):
    table = world.built[T.LABELS]
    v = one(table, cell="A1", quantity="v_s", unit=CAL)
    assert (v["n"], v["n_failed"], v["mean"], v["median"], v["max"]) == (119, 1, approx(0.001), approx(0.001),
                                                                         approx(0.001))
    flag = one(table, cell="A1", quantity="flag_mc", unit=CAL)
    assert (flag["x"], flag["n"], flag["n_failed"]) == (12, 119, 1) and flag["hi"] == approx(cp(12, 119)[1])
    assert one(table, cell="A1", quantity="flag_budget", unit=CAL)["x"] == 0
    assert one(table, cell="A1", quantity="k_hat", value=9)["x"] == 80
    assert one(table, cell="A1", quantity="k_hat", value=11)["x"] == 40
    assert [one(table, cell="A1", quantity="k_star", value=k)["x"] for k in (10, 11)] == [80, 40]
    assert set(table["arm"]) == {"A"}


# ----------------------------------------------------------------------------- paired contrasts, arm PSI
def test_paired_rates_with_mcnemar_and_newcombe(world):
    table = world.built[T.PAIRED]
    cell = table[table["cell"] == "k03_none"]
    row = one(cell, contrast="theta vs theta_cal", quantity="rejection", side="two-sided")
    assert [row[c] for c in ("R", "n", "n_dropped", "both", "first_only", "second_only", "neither")] == \
        [20, 19, 1, 4, 2, 4, 9]
    lo, hi = newcombe(4, 2, 4, 9)
    assert (row["difference"], row["lo"], row["hi"]) == (approx(-2 / 19), approx(lo), approx(hi))
    assert row["mcnemar_p"] == approx(2 * stats.binom.cdf(2, 6, 0.5)) == approx(0.6875)
    assert (row["rate_first"], row["rate_second"]) == (approx(6 / 19), approx(8 / 19))
    assert row["first"] == "n4:s1.kstar.kap100.theta" and row["second"] == "n4:s1.kstar.kap100.theta_cal"
    k0 = one(cell, contrast="k* vs k0", quantity="rejection", side="two-sided")
    assert [k0[c] for c in ("n", "both", "first_only", "second_only", "neither")] == [20, 2, 4, 0, 14]
    assert k0["mcnemar_p"] == approx(2 * 0.5 ** 4) and (k0["lo"], k0["hi"]) == tuple(approx(v) for v in newcombe(
        2, 4, 0, 14))
    plus_r = one(cell, contrast="N4 vs N4+R", quantity="rejection", side="two-sided")
    assert [plus_r[c] for c in ("both", "first_only", "second_only")] == [1, 5, 1]
    assert T.mcnemar_exact(0, 0) == 1.0 and T.mcnemar_exact(5, 1) == approx(2 * 7 / 64)

    pair = one(table, cell="k00_phi000", contrast="k0 = 0 vs k0 = 3", quantity="rejection", side="two-sided",
               first=f"graph_null:{N1M}")                  # reps 0-5 of both cells: {0, 3} against {2, 5}
    assert pair["cell_second"] == "k03_phi000"
    assert [pair[c] for c in ("R", "n", "both", "first_only", "second_only", "neither")] == [6, 6, 0, 2, 2, 2]
    assert len(table[(table["contrast"] == "k0 = 3 vs k0 = 8") & (table["cell"] == "k03_phi000")]) > 0
    s2 = one(table, cell="A1", contrast="S1 vs S2", quantity=f"label {L.EXCESS}", first=f"label:{CAL}")
    assert [s2[c] for c in ("R", "n", "n_dropped", "both", "first_only", "second_only", "neither")] == \
        [40, 39, 1, 4, 0, 1, 34]


def test_paired_t_intervals_for_bias_and_estimates(world):
    table = world.built[T.PAIRED]
    row = one(table, cell="k03_none", contrast="theta vs theta_cal", quantity="bias")
    a = np.array([0.1 - 0.01 * r for r in (0, 1, 2, 4)])    # errors of theta; rep 3 has no estimate
    b = np.array([0.05 - 0.02 * r for r in (0, 1, 2, 4)])   # errors of theta_cal
    ci = stats.ttest_rel(a, b).confidence_interval(0.95)
    assert [row[c] for c in ("R", "n", "n_dropped")] == [20, 4, 16] and row["interval"] == "paired t"
    assert [row[c] for c in ("difference", "lo", "hi", "mean_first", "mean_second")] == [approx(v) for v in (
        (a - b).mean(), ci.low, ci.high, a.mean(), b.mean())]
    est = one(table, cell="k03_none", contrast="k* vs k0", quantity="estimate",
              first="n4:s1.kstar.kap100.theta")
    assert (est["n"], est["n_dropped"], est["difference"]) == (19, 1, approx(-0.005))


def test_psi_against_its_paired_cell_by_replicate(world):
    table = world.built[T.PSI]
    r = np.arange(8)
    m = one(table, quantity="M")
    d = (3 + r % 3) - (1 + r % 2)
    assert (m["cell"], m["cell_second"], m["n"]) == ("psi030", "k03_phi000", 8)
    assert [m[c] for c in ("difference", "se", "lo", "hi")] == [approx(v) for v in (d.mean(), *t_limits(d))]
    theta_m = one(table, quantity="estimate")
    assert (theta_m["n"], theta_m["n_dropped"], theta_m["difference"]) == (7, 1, approx(0.7))
    test = one(table, quantity="rejection", side="two-sided", first=f"graph_null:{N1M}")
    assert [test[c] for c in ("n", "both", "first_only", "second_only", "neither")] == [8, 1, 4, 1, 2]
    assert (test["lo"], test["hi"]) == tuple(approx(v) for v in newcombe(1, 4, 1, 2))
    assert test["mcnemar_p"] == approx(2 * stats.binom.cdf(1, 5, 0.5)) and test["difference"] == approx(3 / 8)
    n4 = one(table, quantity="rejection", side="two-sided", first="n4:s1.kstar.kap100.theta_m")
    assert [n4[c] for c in ("both", "first_only", "second_only", "neither")] == [1, 4, 0, 3]
    arcs, c = one(table, quantity="n_mutual"), one(table, quantity="psi_c")
    assert (arcs["mean"], arcs["min"], arcs["max"], arcs["n"]) == (45.0, 45.0, 45.0, 8)
    assert (c["x"], c["min"], c["mean"]) == (1, 0.0, approx(np.mean([0.0 if i == 6 else 0.5 + 0.05 * i for i in r])))


# ----------------------------------------------------------------------------- diagnostics
def test_diagnostics_of_design_fits_failures_and_wall_time(world):
    table = world.built[T.DIAGNOSTICS]
    cell = table[table["cell"] == "k03_none"]
    repeated = one(cell, quantity="null_repeated", item=N3B)
    assert (repeated["x"], repeated["n"], repeated["rate"], repeated["max"]) == (5, 20, 0.25, 300.0)
    assert (repeated["lo"], repeated["hi"]) == tuple(approx(v) for v in cp(5, 20))
    assert one(cell, quantity="accept_rate", item=N3B)["mean"] == approx(0.4 + 0.01 * 9.5)
    assert [one(cell, quantity="k_star", item=k)["x"] for k in ("3", "4")] == [10, 10]
    assert one(cell, quantity="ranks", item="pit")["x"] == 20
    fit = "n4:s1.kstar"
    assert (one(cell, quantity="fit_not_converged", item=fit)["x"], one(cell, quantity="fit_iterations",
                                                                        item=fit)["mean"]) == (1, 10.5)
    heywood = one(cell, quantity="heywood", item=fit)
    assert (heywood["x"], heywood["mean"], heywood["max"]) == (1, approx(0.1), 2.0)
    assert one(cell, quantity="n4r_c_at_end", item="n4r:n4r")["x"] == 1
    assert one(cell, quantity="n4r_target_outside_pilots", item="n4r:n4r")["x"] == 1
    assert one(cell, quantity="n4r_tau_gap", item="n4r:n4r")["mean"] == approx(0.01)
    assert one(cell, quantity="zero_replicates", item="n4:s1.kstar.kap100.theta")["x"] == 1
    assert one(cell, quantity="zero_triangles", item="observed:s1.kap100")["x"] == 0
    nulls = one(cell, quantity="failures", item="graph_null:nulls")
    assert (nulls["n"], nulls["x"], nulls["replicates"], nulls["R"]) == (40, 2, 2, 20)
    status = one(cell, quantity="failure_status", item="n4:n4")
    assert (status["text"], status["x"]) == (NOT_FINITE, 1)
    n4 = one(cell, quantity="seconds", item="n4")           # the two N4 runs of a replicate together
    assert (n4["n"], n4["mean"], n4["total"]) == (20, 3.0, 60.0)
    assert one(cell, quantity="seconds", item="total")["hours"] == approx(sum(36.0 + r for r in range(20)) / 3600)
    phi = table[table["cell"] == "k03_phi000"]
    assert one(phi, quantity="phi_short")["x"] == 1 and one(phi, quantity="phi_hat")["min"] == approx(-0.02)
    assert one(phi, quantity="failure_status", item="closure_share:closure")["text"] == "failed: LinAlgError"
    assert one(phi, quantity="n_fold_failed", item="closure:all")["x"] == 1


# ----------------------------------------------------------------------------- switch tables and the rules
def test_switch_tables_are_what_the_rules_read(world):
    counts, a4, vs = (world.built[name] for name in (T.SWITCH_INPUTS, T.A4_LABELS, T.VS))
    assert list(counts.columns) == list(rules.COUNT_COLUMNS) and list(a4.columns) == list(rules.A4_COLUMNS)
    assert list(vs.columns) == list(rules.VS_COLUMNS)
    assert all(str(counts[c].dtype) == "Int64" for c in ("entry", "R", "n_decided", "n_untestable", "n_failed",
                                                         "n_events"))

    def row(entry, cell_id, role, candidate):
        found = one(counts, entry=entry, cell_id=cell_id, role=role, candidate=candidate)
        return [int(found[c]) for c in ("R", "n_decided", "n_untestable", "n_failed", "n_events")]

    assert row(7, "A1", "excess", "theta_cal") == [120, 120, 0, 1, 4]
    assert row(7, "A1", "excess", "theta") == [120, 120, 0, 2, 10]
    assert row(7, "A4", "explained", "theta_cal") == [8, 8, 0, 0, 3]
    assert row(7, "A4", "explained", "theta") == [8, 8, 0, 1, 1]
    assert row(7, "A1", "coverage", "theta_cal") == [120, 120, 0, 1, 80]     # a non-finite interval does not cover
    assert row(7, "A1", "coverage_d1", "theta_cal") == [120, 120, 0, 1, 22]
    assert row(7, "A3", "coverage", "theta_cal") == [6, 6, 0, 1, 5] and row(7, "A4", "coverage", "theta")[4] == 0
    assert row(8, "A1", "s2_decisive", "theta_cal") == [40, 40, 0, 1, 5]
    assert row(8, "A1", "s2_decisive", "theta") == [40, 40, 0, 0, 0]
    assert row(9, "A1", "vs", "theta") == [120, 120, 0, 2, 0] and row(9, "A3", "vs", "theta_cal") == [6, 6, 0, 1, 0]
    assert len(counts) == 2 * (2 + 4 + 4 + 1 + 3)

    assert len(a4) == 16 and list(a4["replicate"][:4]) == [0, 0, 1, 1]
    failed = one(a4, replicate=7, statistic="theta")
    assert (failed["label"], failed["failed"], failed["k_star"]) == (NOT_FINITE, 1, 10)
    first = one(a4, replicate=0, statistic="theta_cal")
    assert (first["label"], first["failed"], first["truth"], first["truth_mc_error"], first["truth_lower"]) == (
        L.EXPLAINED, 0, 0.3, 0.01, 0.2)
    assert len(vs) == 2 * (120 + 6 + 6) and set(vs["cell_id"]) == {"A1", "A2", "A3"}
    assert math.isnan(one(vs, cell_id="A3", replicate=5, statistic="theta_cal")["v_s"])      # kept, not dropped
    assert vs["v_s"].isna().sum() == 4 and one(vs, cell_id="A2", replicate=0, statistic="theta")["v_s"] == 0.002


def test_rules_return_the_outcomes_that_the_planted_counts_imply(world, tmp_path):
    written = T.write_tables(world.root, tmp_path, world.cells, built=world.built)
    assert set(written) == set(T.TABLES) and all(path.name == f"{name}.csv" for name, path in written.items())
    assert not (tmp_path / "incomplete.csv").exists()
    for tables in ({name: world.built[name] for name in (T.SWITCH_INPUTS, T.A4_LABELS, T.VS)},
                   rules.read_tables(tmp_path)):
        out = rules.evaluate(tables)
        seven = out[7]                                      # theta_cal: 5 of 120 passes; theta: 12 of 120 fails
        assert seven.outcome == "evaluated" and seven.value == "theta_cal"
        assert seven.detail["status"] == {"theta_cal": "pass", "theta": "fail"} and seven.detail["flag"] == ""
        assert (seven.detail["statuses"]["theta_cal"].x, seven.detail["statuses"]["theta"].x) == (5, 12)
        paired = seven.detail["paired"]                     # a failure is a false 'explained' of theta only
        assert (paired.both, paired.first_only, paired.second_only, paired.neither) == (1, 2, 1, 4)
        assert seven.detail["evaluable"] is True
        eight = out[8]                                      # 5 decisive and one failure of 40: the defect test
        assert (eight.value, eight.detail["x"], eight.detail["n"]) == ("ratio_only", 6, 40)
        nine = out[9]
        assert nine.value == 10 and nine.detail["N0"] == {"theta_cal": 132, "theta": 132} and nine.detail["met"]
        assert nine.detail["exceed"][(10, "theta_cal")] == 2          # the two non-finite v_s count as +infinity
        cover = out["coverage_flag"]
        assert cover.value == "flagged" and (cover.detail["coverage"].x, cover.detail["coverage"].n) == (99, 140)


# ----------------------------------------------------------------------------- incomplete cells, absent truths, files
def test_incomplete_cell_is_left_out_and_listed(world):
    short = world.built[T.INCOMPLETE]
    assert short.to_dict("records") == [{"cell": "sim.motifs.M.k08_none", "stored": 3, "R": 5}]
    assert T.incomplete(world.root, world.cells).equals(short)
    assert list(world.built) == list(T.TABLES) + [T.INCOMPLETE]
    for name in T.TABLES:
        table = world.built[name]
        assert len(table) and list(table.columns) == T.COLUMNS[name]
        if "cell" in table.columns:
            assert not table["cell"].astype(str).str.contains("k08_none").any(), name
    with pytest.raises(ValueError):
        T.build(world.root.parent, world.cells)             # the root is the folder named 'motifs'


def test_absent_truths_give_empty_columns_and_no_coverage_row(tmp_path, monkeypatch):
    root = tmp_path / "motifs"
    cells = [dataclasses.replace(design.cell("A", "A3"), R=6), dataclasses.replace(design.cell("M", "k03_none"), R=20)]
    for c in cells:
        write(root, c)
    monkeypatch.setattr(truth, "assemble", lambda root, c: pd.DataFrame(columns=list(truth.TABLE_COLUMNS)))
    built = T.build(root, cells)
    assert not len(built[T.INCOMPLETE])
    bias = built[T.BIAS]
    error = bias[bias["quantity"] == "estimator_error"]
    assert (error["n"] == 0).all() and error["bias"].isna().all() and error["truth"].isna().all()
    assert one(error, cell="A3", statistic="theta", k=10)["n_no_truth"] == 6
    assert one(error, cell="k03_none", statistic="theta")["n_no_truth"] == 4
    labels = built[T.LABELS]
    assert one(labels, quantity="true_label", unit=CAL, true_label=T.NO_TRUTH)["x"] == 6
    cover = one(labels, quantity="coverage", unit=CAL, df_form="kish", subset="all")
    assert (cover["n"], cover["n_no_truth"], cover["coverage_label"]) == (0, 6, "none") and math.isnan(cover["rate"])
    counts = built[T.SWITCH_INPUTS]
    assert set(counts["role"]) == {"vs"} and not len(built[T.A4_LABELS])
    out = rules.evaluate({name: built[name] for name in (T.SWITCH_INPUTS, T.A4_LABELS, T.VS)})
    assert out["coverage_flag"].value == "not evaluated" and out[7].outcome == "unevaluable"
    assert T.write_tables(root, tmp_path / "out", cells, built=built).keys() == {
        name for name in T.TABLES if len(built[name])}


def test_a_second_write_is_byte_identical(world, tmp_path):
    first = T.write_tables(world.root, tmp_path / "a", world.cells, built=world.built)
    second = T.write_tables(world.root, tmp_path / "b", world.cells)          # built again from the store
    assert first.keys() == second.keys()
    for name in first:
        assert first[name].read_bytes() == second[name].read_bytes(), name
    head = (tmp_path / "a" / f"{T.SWITCH_INPUTS}.csv").read_text().splitlines()
    assert head[0] == ",".join(rules.COUNT_COLUMNS) and head[1] == "7,A1,excess,theta_cal,120,120,0,1,4"
    assert labels_module.mcboot_label("sim.motifs.CLO", "closure_size") == "sim.motifs.CLO.mcboot.closure_size"
