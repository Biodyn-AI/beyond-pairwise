"""Paper assets of the association component (association among edge properties).

Run from the repository root::

    cd repo && PYTHONPATH=src python paper/sagmb/assets/assoc.py

Reads the committed simulation tables ``data/sagmb/tables/sim_assoc_{metrics,summary,structure,
switch_outcomes,calibration}.csv`` and the frozen analysis plan ``sagmb.common.PRESPECIFIED`` (design
constants only), and writes into ``paper/sagmb/``:

* ``numbers_assoc.tex``: the number macros ``\\Assoc...`` of the association sections, each with a comment that
  names its source table, rows and column;
* ``figures/fig_assoc_sim.pdf`` and ``.png`` (300 dpi): the main simulation figure;
* ``tables/tabS_assoc_*.tex``: the supplementary tables (booktabs);
* ``tables/tab_oc_rows_assoc.tex``: body rows (six columns) of the main operating-characteristics table.

Nothing here simulates or draws a random number: every value is read from a table or is a fixed design
constant of the plan.  The companion table ``sim_assoc_replicates.csv`` is not read (every quantity used here is
in the metrics, summary and outcome tables).
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.common import PRESPECIFIED
from sagmb.paper_assets import style as S

TABLES = common.TABLES
PAPER = common.PAPER
FIG_DIR = PAPER / "figures"
TAB_DIR = PAPER / "tables"
NUMBERS = PAPER / "numbers_assoc.tex"

REL = ["0.1", "0.15", "0.25", "0.5", "0.8"]          # design reliability levels as the cell ids write them
REL_TXT = {"0.1": "0.10", "0.15": "0.15", "0.25": "0.25", "0.5": "0.50", "0.8": "0.80"}
UNEQ = [("0.1", "0.8"), ("0.15", "0.8"), ("0.25", "0.8")]
PAIRS8 = [(r, r) for r in REL] + UNEQ


# ----------------------------------------------------------------------------- reading
def read(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"sim_assoc_{name}.csv")


METRICS = read("metrics")
METRICS["pair"] = METRICS["pair"].fillna("")
SUMMARY = read("summary")
STRUCT = read("structure")
OUTCOMES = read("switch_outcomes")
CALIB = read("calibration")


def cid(arm: str, rho, rx=None, ry=None, omega=None, pi=None, J=None, rel=None) -> str:
    """Cell id in the grammar of the simulation design (factor order rho, rel_x, rel_y / rel, omega, pi, J)."""
    parts = [f"arm={arm}", f"rho={rho}"]
    if rel is not None:
        parts.append(f"rel={rel}")
    else:
        parts += [f"rel_x={rx}", f"rel_y={ry}"]
    if omega is not None:
        parts.append(f"omega={omega}")
    if pi is not None:
        parts.append(f"pi={pi}")
    if J is not None:
        parts.append(f"J={J}")
    return ",".join(parts)


def A(rho, rx, ry=None, omega="0") -> str:
    return cid("A", rho, rx, rx if ry is None else ry, omega=omega)


def row(cell: str, method: str, quantity: str, cand=None, pair: str = "") -> pd.Series:
    m = METRICS
    sel = (m.cell_id == cell) & (m.method == method) & (m.quantity == quantity) & (m.pair == pair)
    sel &= m.candidate.isna() if cand is None else np.isclose(m.candidate, cand)
    out = m[sel]
    if len(out) != 1:
        raise KeyError(f"{len(out)} rows for {cell} {pair} {method} {quantity} {cand}")
    return out.iloc[0]


def val(cell, method, quantity, cand=None, pair="") -> float:
    return float(row(cell, method, quantity, cand, pair)["value"])


def struct(quantity, J=None, subset=None, index=None) -> float:
    s = STRUCT[STRUCT.quantity == quantity]
    s = s[s.J.isna()] if J is None else s[np.isclose(s.J, J)]
    if subset is not None:
        s = s[s.subset == subset]
    if index is not None:
        s = s[s["index"] == index]
    if len(s) != 1:
        raise KeyError(f"{len(s)} structure rows for {quantity} J={J} {subset} {index}")
    return float(s.iloc[0]["value"])


def outcome(entry, clause, candidate=None, **kw) -> pd.Series:
    o = OUTCOMES[(OUTCOMES.entry == entry) & (OUTCOMES.clause == clause)]
    if candidate is not None:
        o = o[np.isclose(o.candidate.astype(float), candidate)]
    for k, v in kw.items():
        o = o[o[k] == v]
    if len(o) != 1:
        raise KeyError(f"{len(o)} outcome rows for {entry} {clause} {candidate} {kw}")
    return o.iloc[0]


def plan_number(text: str, pattern: str) -> str:
    """A design constant quoted in the frozen plan text (first group of ``pattern``)."""
    m = re.search(pattern, text)
    if not m:
        raise KeyError(pattern)
    return m.group(1)


# ----------------------------------------------------------------------------- formatting
def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}"


def num(x: float, d: int = 3) -> str:
    s = f"{x:.{d}f}"
    if float(s) == 0.0:
        s = s.lstrip("-")
    if s.startswith("-"):
        s = r"\ensuremath{-}" + s[1:]
    return s


def integer(x) -> str:
    s = f"{int(round(float(x))):,}"
    return s.replace(",", "{,}")


def reltxt(r: str) -> str:
    return REL_TXT.get(r, r)


class Macros:
    def __init__(self):
        self.items: list[tuple[str, str, str]] = []

    def add(self, name: str, value: str, source: str) -> None:
        if not re.fullmatch(r"Assoc[A-Za-z]+", name):
            raise ValueError(f"macro name {name!r} must be 'Assoc' followed by letters only")
        if any(n == name for n, _, _ in self.items):
            raise ValueError(f"duplicate macro {name}")
        self.items.append((name, value, source))

    def get(self, name: str) -> str:
        return next(v for n, v, _ in self.items if n == name)

    def write(self, path: Path) -> None:
        lines = ["% Number macros of the association component (sections sec_methods_assoc, sec_sim_assoc,",
                 "% app_proofs_assoc and supp_assoc).  Generated by paper/sagmb/assets/assoc.py from the committed",
                 "% tables data/sagmb/tables/sim_assoc_*.csv and the design constants of PRESPECIFIED; do not edit.",
                 "% Run from the repository root: PYTHONPATH=src python paper/sagmb/assets/assoc.py", ""]
        for n, v, s in self.items:
            lines.append(f"% {s}")
            lines.append(f"\\newcommand{{\\{n}}}{{{v}}}")
        path.write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- macros
def build_macros() -> Macros:
    M = Macros()
    P = PRESPECIFIED
    met = "sim_assoc_metrics.csv"

    # --- design constants of the plan
    M.add("AssocAlphaPct", f"{100 * P['shared']['alpha']:g}", "PRESPECIFIED shared.alpha, in percent")
    M.add("AssocCIPct", plan_number(P["shared"]["mc_interval"], r"the Monte Carlo (\d+)% CI"),
          "PRESPECIFIED shared.mc_interval, 'the Monte Carlo 95% CI' (level of every Monte Carlo interval)")
    M.add("AssocDelta", f"{P['shared']['margins']['assoc_Delta_rho']:g}",
          "PRESPECIFIED shared.margins.assoc_Delta_rho (equivalence margin on the correlation scale)")
    dec = P["assoc"]["decision"]
    dlo, dhi = re.search(r"Delta sensitivities ([\d.]+) and ([\d.]+)", dec).groups()
    M.add("AssocDeltaLow", dlo, "PRESPECIFIED assoc.decision, 'The Delta sensitivities 0.1 and 0.3'")
    M.add("AssocDeltaHigh", dhi, "PRESPECIFIED assoc.decision, 'The Delta sensitivities 0.1 and 0.3'")
    M.add("AssocNSplits", plan_number(P["assoc"]["splits"], r"R = (\d+) donor-half splits"),
          "PRESPECIFIED assoc.splits, 'R = 50 donor-half splits'")
    M.add("AssocB", plan_number(P["assoc"]["bootstrap"], r"B = (\d+) replicates"),
          "PRESPECIFIED assoc.bootstrap, 'B = 500 replicates'")
    M.add("AssocExclMax", plan_number(P["assoc"]["bootstrap"], r"\(more than (\d+)\)"),
          "PRESPECIFIED assoc.bootstrap, exclusion count 'more than 25' of the B replicates")
    M.add("AssocClip", plan_number(P["assoc"]["estimator"], r"clipped to \[-[\d.]+, ([\d.]+)\]"),
          "PRESPECIFIED assoc.estimator, clip of rhohat")
    gate = P["assoc"]["gate"]
    M.add("AssocGateMinEdges", plan_number(gate, r"\(a\) \|E4\| >= (\d+)"), "PRESPECIFIED assoc.gate, (a)")
    M.add("AssocGatePower", plan_number(gate, r"projected power >= (\d+(?:\.\d+)?)"), "PRESPECIFIED assoc.gate, (c)")
    M.add("AssocGateMRel", plan_number(P["assoc"]["m_latent_rule"], r"rel\^_M < ([\d.]+), the smallest"),
          "PRESPECIFIED assoc.m_latent_rule, bound on the tetrachoric reliability of M")
    cands = sorted(OUTCOMES[(OUTCOMES.entry == 10) & (OUTCOMES.clause == "candidate")].candidate.astype(float))
    M.add("AssocFloorCands", ", ".join(f"{c:.2f}" for c in cands[:-1]) + f" and {cands[-1]:.2f}",
          "sim_assoc_switch_outcomes.csv, entry 10, clause 'candidate': the candidate floors")
    crit = outcome(10, "(i)", 0.10, decision="non-coverage")["criterion"]
    bound = float(re.search(r"<= ([\d.]+)", crit).group(1))
    M.add("AssocRuleBoundPct", pct(bound), "sim_assoc_switch_outcomes.csv, entry 10 (i) at 0.10, column criterion "
          "'upper limit <= 0.075', in percent")
    M.add("AssocDonorThreshold", integer(struct("J_main")), "sim_assoc_structure.csv, quantity J_main, value")

    dgp = P["sim"]["assoc_dgp"]
    st, sg, se = re.search(r"variances \(([\d.]+), ([\d.]+), ([\d.]+)\)", dgp).groups()
    stf, sgf, sef = re.search(r"arm F: ([\d.]+), ([\d.]+), ([\d.]+)\)", dgp).groups()
    for n, v in [("AssocShareT", st), ("AssocShareG", sg), ("AssocShareE", se),
                 ("AssocShareTStrong", stf), ("AssocShareGStrong", sgf), ("AssocShareEStrong", sef)]:
        M.add(n, v, "PRESPECIFIED sim.assoc_dgp, variance shares of the TF, target and edge components "
              "(strong node sharing: arm F)")
    M.add("AssocOmega", plan_number(P["sim"]["assoc_grid"], r"omega in \{0, ([\d.]+)\}"),
          "PRESPECIFIED sim.assoc_grid, arm A, correlation omega of the two properties' donor errors")
    M.add("AssocPsi", plan_number(dgp, r"psi = ([\d.]+)\."), "PRESPECIFIED sim.assoc_dgp, arm D, psi")
    M.add("AssocNuisDelta", plan_number(dgp, r"delta = ([\d.]+), and g_e"), "PRESPECIFIED sim.assoc_dgp, arm B, delta")
    M.add("AssocLagNoise", plan_number(dgp, r"sign\(r0_e \+ ([\d.]+) xi"),
          "PRESPECIFIED sim.assoc_dgp, arm H, scale of the half-specific orientation noise")
    M.add("AssocHCalibReps", plan_number(dgp, r"on (\d+) calibration replicates drawn at rho = 0"),
          "PRESPECIFIED sim.assoc_dgp, arm H, calibration replicates of lambda and sigma_M")
    M.add("AssocHTruthDraws", plan_number(dgp, r"Monte Carlo over (\d+) draws"),
          "PRESPECIFIED sim.assoc_dgp, arm H, draws of the Monte Carlo truth")

    grid = P["sim"]["assoc_grid"]
    rhos = re.search(r"A, main .*?rho in \{([^}]*)\}", grid).group(1).split(", ")
    M.add("AssocRhoList", ", ".join(rhos[:-1]) + f" and {rhos[-1]}", "PRESPECIFIED sim.assoc_grid, arm A, rho values")
    M.add("AssocRhoSet", ", ".join(rhos), "PRESPECIFIED sim.assoc_grid, arm A, rho values (comma list for math)")
    M.add("AssocRhoTwo", "0.2", "PRESPECIFIED sim.assoc_grid: the design correlation rho = 0.2 (cells 'rho=0.2')")
    M.add("AssocRhoHigh", rhos[-1], "PRESPECIFIED sim.assoc_grid, arm A: the largest rho")
    pis = re.search(r"E, zero-inflated Y: pi in \{([^}]*)\}", grid).group(1).split(", ")
    pis = [f"{float(v):.2f}" for v in pis]
    M.add("AssocPiList", ", ".join(pis[:-1]) + f" and {pis[-1]}", "PRESPECIFIED sim.assoc_grid, arm E, prevalences")
    M.add("AssocPiSet", ", ".join(pis), "PRESPECIFIED sim.assoc_grid, arm E, prevalences (comma list for math)")
    M.add("AssocPiLow", pis[0], "PRESPECIFIED sim.assoc_grid, arm E, smallest prevalence")
    for r, word in zip(REL, ["Ten", "Fifteen", "Quarter", "Half", "Eighty"]):
        M.add(f"AssocRel{word}", reltxt(r), "PRESPECIFIED sim.assoc_grid, arm A, a design reliability level")

    # --- structure (sim_assoc_structure.csv)
    M.add("AssocNEdges", integer(struct("n_edges", 5, "all")), "sim_assoc_structure.csv, n_edges, J = 5, subset all")
    M.add("AssocNTFs", integer(struct("n_tfs", 5, "all")), "sim_assoc_structure.csv, n_tfs, J = 5, subset all")
    M.add("AssocNTargets", integer(struct("n_targets", 5, "all")),
          "sim_assoc_structure.csv, n_targets, J = 5, subset all")
    for word, J in [("One", 8), ("Two", 12), ("Three", 16)]:
        M.add(f"AssocGJ{word}", str(J), "sim_assoc_structure.csv, J of the other structures (arm G)")
        M.add(f"AssocGEdges{word}", integer(struct("n_edges", J, "all")),
              f"sim_assoc_structure.csv, n_edges, J = {J}, subset all")
    M.add("AssocNDonors", integer(struct("n_donors")), "sim_assoc_structure.csv, n_donors")
    M.add("AssocKish", f"{struct('kish_donors'):.2f}", "sim_assoc_structure.csv, kish_donors")
    M.add("AssocMaxWeight", f"{struct('max_donor_weight'):.2f}", "sim_assoc_structure.csv, max_donor_weight")
    w = np.sort(STRUCT[STRUCT.quantity == "donor_weight"].value.astype(float).to_numpy())[::-1]
    k = int(np.argmax(np.cumsum(w) >= 0.8)) + 1
    M.add("AssocTopDonorCount", str(k), "sim_assoc_structure.csv, donor_weight rows: number of largest donors "
          "holding at least 80% of the cells")
    M.add("AssocTopDonorShare", pct(w[:k].sum()), "sim_assoc_structure.csv, donor_weight rows: their share, %")
    hw = STRUCT[STRUCT.quantity == "half_weight"].value.astype(float)
    M.add("AssocHalfShareMin", pct(hw.min()), "sim_assoc_structure.csv, half_weight rows (50 splits): minimum, %")
    M.add("AssocHalfShareMax", pct(hw.max()), "sim_assoc_structure.csv, half_weight rows (50 splits): maximum, %")
    M.add("AssocDeff", f"{struct('deff', 5, 'shares=0.2,0.1'):.1f}",
          "sim_assoc_structure.csv, deff, J = 5, subset shares=0.2,0.1")
    M.add("AssocDeffStrong", f"{struct('deff', 5, 'shares=0.4,0.2'):.1f}",
          "sim_assoc_structure.csv, deff, J = 5, subset shares=0.4,0.2")

    # --- size of the study (sim_assoc_metrics.csv: R of the failure rows, one per cell, method P or P-latent)
    cells = METRICS[~METRICS.cell_id.str.startswith("pool")]
    R = cells[cells.quantity == "failure"].groupby("cell_id").R.max()
    boot = set(cells[(cells.quantity == "non_coverage")
                     & cells.method.isin(["P", "P-latent", "P-partial-half"])].cell_id)
    M.add("AssocNCells", integer(len(R)), f"{met}: number of distinct cell ids")
    M.add("AssocNBootCells", integer(len(boot)), f"{met}: cells with a non_coverage row of P, P-latent or "
          "P-partial-half (the cells with the bootstrap)")
    M.add("AssocNReps", integer(R.sum()), f"{met}: sum over cells of R (rows 'failure', maximum over methods)")
    M.add("AssocNBootReps", integer(R[R.index.isin(boot)].sum()), f"{met}: the same sum over the bootstrap cells")
    M.add("AssocRepsHigh", integer(R[A("0", "0.25")]), f"{met}: R of cell {A('0', '0.25')}")
    M.add("AssocRepsLow", integer(R[A("0", "0.5")]), f"{met}: R of cell {A('0', '0.5')}")
    M.add("AssocNMainCells", integer(sum(c.startswith("arm=A,") for c in R.index)), f"{met}: cells of arm A")

    # --- attenuation and accuracy
    for r, word in zip(REL, ["Ten", "Fifteen", "Quarter", "Half", "Eighty"]):
        M.add(f"AssocNaiveMean{word}", num(val(A("0.2", r), "N1", "mean_rhohat")),
              f"{met}: {A('0.2', r)}, N1, mean_rhohat, value")
    bias = cells[(cells.quantity == "bias") & cells.cell_id.isin(boot)]
    arms = bias.cell_id.str.extract(r"arm=([A-H])")[0]
    ok = ((bias.method == "P") & arms.isin(["A", "C", "F", "G"])) | ((bias.method == "P-latent") & (arms == "E"))
    M.add("AssocBiasMaxAll", num(bias[ok].value.abs().max()),
          f"{met}: max |bias| of P (bootstrap cells of arms A, C, F, G) and P-latent (arm E), value")
    mainb = bias[(bias.method == "P") & (arms == "A")]
    lowrel = mainb.cell_id.str.contains("rel_x=0.1,")
    M.add("AssocBiasMaxMain", num(mainb[~lowrel].value.abs().max()),
          f"{met}: max |bias| of P over the arm-A bootstrap cells with min reliability > 0.10, value")

    # --- correlated errors (omega = 0.3)
    om = [A("0", r, ry, "0.3") for r, ry in PAIRS8]
    v = [val(c, "N1", "assoc_claim") for c in om]
    M.add("AssocCorrNaiveAssocMin", pct(min(v)), f"{met}: N1 assoc_claim, arm A rho = 0, omega = 0.3, "
          "eight reliability pairs: minimum, %")
    M.add("AssocCorrNaiveAssocMax", pct(max(v)), f"{met}: the same, maximum, %")
    M.add("AssocCorrNaiveMean", num(val(A("0", "0.1", omega="0.3"), "N1", "mean_rhohat")),
          f"{met}: {A('0', '0.1', omega='0.3')}, N1, mean_rhohat")
    M.add("AssocCorrPMean", num(val(A("0", "0.1", omega="0.3"), "P", "mean_rhohat")),
          f"{met}: {A('0', '0.1', omega='0.3')}, P, mean_rhohat")

    # --- naive methods, arm A, omega = 0
    v = [val(A("0", r, ry), "N1", "assoc_claim") for r, ry in PAIRS8]
    M.add("AssocNaiveFalseAssocMin", pct(min(v)), f"{met}: N1 assoc_claim, arm A rho = 0, omega = 0, eight "
          "reliability pairs: minimum, %")
    M.add("AssocNaiveFalseAssocMax", pct(max(v)), f"{met}: the same, maximum, %")
    for r, word in zip(["0.1", "0.15"], ["Ten", "Fifteen"]):
        M.add(f"AssocOrth{word}", pct(val(A("0.2", r), "N1", "orthogonal")),
              f"{met}: {A('0.2', r)}, N1, orthogonal, %")
    o = SUMMARY[SUMMARY.quantity == "orth_rate"].iloc[0]
    M.add("AssocOrthQuarter", pct(o.value), "sim_assoc_summary.csv, quantity orth_rate, value, %")
    M.add("AssocOrthQuarterLo", pct(o.lo), "sim_assoc_summary.csv, quantity orth_rate, lo, %")
    M.add("AssocOrthQuarterHi", pct(o.hi), "sim_assoc_summary.csv, quantity orth_rate, hi, %")
    v = [val(A("0", r, ry), "N3", "assoc_claim") for r, ry in PAIRS8]
    M.add("AssocPigFalseAssocMin", pct(min(v)), f"{met}: N3 assoc_claim, arm A rho = 0, omega = 0, eight pairs, min, %")
    M.add("AssocPigFalseAssocMax", pct(max(v)), f"{met}: the same, maximum, %")
    v = [val(A("0.2", r), "N3", "eq_claim_02") for r in ["0.1", "0.15", "0.25"]]
    M.add("AssocPigFalseEqLowMin", pct(min(v)), f"{met}: N3 eq_claim_02, arm A rho = 0.2, omega = 0, equal "
          "reliabilities 0.10, 0.15, 0.25: minimum, %")
    M.add("AssocPigFalseEqHalf", pct(val(A("0.2", "0.5"), "N3", "eq_claim_02")),
          f"{met}: {A('0.2', '0.5')}, N3, eq_claim_02, %")
    M.add("AssocPigFalseEqEighty", pct(val(A("0.2", "0.8"), "N3", "eq_claim_02")),
          f"{met}: {A('0.2', '0.8')}, N3, eq_claim_02, %")
    r_ = row(A("0.2", "0.25"), "N3", "eq_claim_02")
    M.add("AssocPigFalseEqQuarter", pct(r_.value), f"{met}: {A('0.2', '0.25')}, N3, eq_claim_02, value, %")
    M.add("AssocPigFalseEqQuarterLo", pct(r_.lo), f"{met}: the same row, lo, %")
    M.add("AssocPigFalseEqQuarterHi", pct(r_.hi), f"{met}: the same row, hi, %")
    v = [val(A("0.2", r), "N2", "eq_claim_02") for r in ["0.1", "0.15", "0.25"]]
    M.add("AssocUsualFalseEqLow", pct(min(v)), f"{met}: N2 eq_claim_02, arm A rho = 0.2, omega = 0, equal "
          "reliabilities up to 0.25: minimum, %")

    # --- the proposed estimator and its bootstrap, arm A
    bootA = [c for c in boot if c.startswith("arm=A,")]
    v0 = [val(c, "P", "assoc_claim") for c in bootA if ",rho=0," in c]
    M.add("AssocPFalseAssocMax", pct(max(v0)), f"{met}: P assoc_claim, arm-A bootstrap cells at rho = 0: max, %")
    v2 = [val(c, "P", "eq_claim_02") for c in bootA if ",rho=0.2," in c]
    M.add("AssocPFalseEqMax", pct(max(v2)), f"{met}: P eq_claim_02, arm-A bootstrap cells at rho = 0.2: max, %")
    nc = [val(c, "P", "non_coverage") for c in boot if re.match(r"arm=[ACFG],", c)]
    M.add("AssocPNonCovMax", pct(max(nc)), f"{met}: P non_coverage, bootstrap cells of arms A, C, F, G: max, %")
    for r, word in zip(["0.1", "0.15", "0.25", "0.5", "0.8"], ["Ten", "Fifteen", "Quarter", "Half", "Eighty"]):
        M.add(f"AssocSERatio{word}", f"{val(A('0', r), 'P', 'se_sd_ratio'):.1f}",
              f"{met}: {A('0', r)}, P, se_sd_ratio")
    for r, word in zip(["0.25", "0.5", "0.8"], ["Quarter", "Half", "Eighty"]):
        M.add(f"AssocRelStar{word}", f"{val(A('0', r), 'P', 'mean_rel_star_x'):.2f}",
              f"{met}: {A('0', r)}, P, mean_rel_star_x")
        M.add(f"AssocTostPower{word}", pct(val(A("0", r), "P", "eq_claim_02")),
              f"{met}: {A('0', r)}, P, eq_claim_02, %")
        M.add(f"AssocTostPowerHolm{word}", pct(val(A("0", r), "P", "eq_claim_a3")),
              f"{met}: {A('0', r)}, P, eq_claim_a3, %")
        M.add(f"AssocAssocPower{word}", pct(val(A("0.2", r), "P", "assoc_claim")),
              f"{met}: {A('0.2', r)}, P, assoc_claim, %")
    eqc = [(r, val(A("0", r), "P-pig50", "eq_claim_02")) for r in ["0.25", "0.5"]]
    M.add("AssocPigFiftyPowerQuarter", pct(eqc[0][1]), f"{met}: {A('0', '0.25')}, P-pig50, eq_claim_02, %")
    M.add("AssocPigFiftyPowerHalf", pct(eqc[1][1]), f"{met}: {A('0', '0.5')}, P-pig50, eq_claim_02, %")
    eqcells = [A(rho, r) for rho in ["0", "0.2"] for r in REL]
    v = [val(c, "P-pig50", "non_coverage") for c in eqcells]
    M.add("AssocPigFiftyNonCovMin", pct(min(v)), f"{met}: P-pig50 non_coverage, arm A omega = 0, rho 0 and 0.2, "
          "equal reliabilities: minimum, %")
    M.add("AssocPigFiftyNonCovMax", pct(max(v)), f"{met}: the same, maximum, %")
    v = [val(A("0", r), "P-pig50", "se_sd_ratio") for r in REL]
    M.add("AssocPigFiftySERatioMin", f"{min(v):.2f}", f"{met}: P-pig50 se_sd_ratio, arm A rho = 0, omega = 0, "
          "equal reliabilities: minimum")
    M.add("AssocPigFiftySERatioMax", f"{max(v):.2f}", f"{met}: the same, maximum")
    v = [val(cid("F", rho, r, r), "P-pig50", "non_coverage") for rho in ["0", "0.2"] for r in ["0.25", "0.5"]]
    M.add("AssocPigFiftyStrongMin", pct(min(v)), f"{met}: P-pig50 non_coverage, arm F: minimum, %")
    M.add("AssocPigFiftyStrongMax", pct(max(v)), f"{met}: P-pig50 non_coverage, arm F: maximum, %")
    M.add("AssocStrongPower", pct(val(cid("F", "0.2", "0.5", "0.5"), "P", "assoc_claim")),
          f"{met}: {cid('F', '0.2', '0.5', '0.5')}, P, assoc_claim, %")
    M.add("AssocExclTen", pct(val(A("0", "0.1"), "P", "not_assessable_relstar", 0.10)),
          f"{met}: {A('0', '0.1')}, P, not_assessable_relstar, candidate 0.10, %")
    M.add("AssocDeffHat", f"{val(A('0', '0.25'), 'P', 'mean_deff'):.1f}", f"{met}: {A('0', '0.25')}, P, mean_deff")

    # --- method of moments (arm A)
    M.add("AssocMoMQuarter", num(val(A("0.2", "0.25"), "MoM", "mean_rhohat")),
          f"{met}: {A('0.2', '0.25')}, MoM, mean_rhohat")
    M.add("AssocMoMQuarterHigh", num(val(A("0.5", "0.25"), "MoM", "mean_rhohat")),
          f"{met}: {A('0.5', '0.25')}, MoM, mean_rhohat")
    M.add("AssocMoMTen", num(val(A("0.2", "0.1"), "MoM", "mean_rhohat")), f"{met}: {A('0.2', '0.1')}, MoM, mean_rhohat")

    # --- score-generated errors (arm H)
    hb = {(rho, rel, pr): val(cid("H", rho, rel=rel), "P", "bias", pair=pr)
          for rho in ["0", "0.2"] for rel in ["0.25", "0.5"] for pr in ["CL", "LM"]}
    M.add("AssocHBiasCLMax", num(max(abs(v) for (a, b, p), v in hb.items() if p == "CL")),
          f"{met}: arm H, pair CL, P, bias: max |value| over the four cells")
    lm = [v for (a, b, p), v in hb.items() if p == "LM"]
    M.add("AssocHBiasLMMin", num(min(lm)), f"{met}: arm H, pair LM, P, bias: minimum over the four cells")
    M.add("AssocHBiasLMMax", num(max(lm)), f"{met}: arm H, pair LM, P, bias: maximum over the four cells")
    for rho, word in [("0", "Zero"), ("0.2", "Two")]:
        r_ = row(cid("H", rho, rel="0.5"), "P", "non_coverage", pair="LM")
        M.add(f"AssocHNonCov{word}", pct(r_.value), f"{met}: {cid('H', rho, rel='0.5')}, pair LM, P, non_coverage, %")
        M.add(f"AssocHNonCov{word}Lo", pct(r_.lo), f"{met}: the same row, lo, %")
        M.add(f"AssocHNonCov{word}Hi", pct(r_.hi), f"{met}: the same row, hi, %")
    v = [val(cid("H", rho, rel="0.25"), "P", "non_coverage", pair="LM") for rho in ["0", "0.2"]]
    M.add("AssocHNonCovQuarterMax", pct(max(v)), f"{met}: arm H, rel 0.25, pair LM, P, non_coverage: max, %")
    v = [val(cid("H", rho, rel=rel), "P-pig50", "non_coverage", pair="LM") for rho in ["0", "0.2"]
         for rel in ["0.25", "0.5"]]
    M.add("AssocHPigMin", pct(min(v)), f"{met}: arm H, pair LM, P-pig50, non_coverage: minimum, %")
    M.add("AssocHPigMax", pct(max(v)), f"{met}: arm H, pair LM, P-pig50, non_coverage: maximum, %")
    M.add("AssocHNaiveLM", num(val(cid("H", "0", rel="0.5"), "N1", "mean_rhohat", pair="LM")),
          f"{met}: {cid('H', '0', rel='0.5')}, pair LM, N1, mean_rhohat")

    # --- zero-inflated property (arm E)
    E = [c for c in cells.cell_id.unique() if c.startswith("arm=E,")]
    bl = [abs(val(c, "P-latent", "bias")) for c in E]
    M.add("AssocLatentBiasMax", num(max(bl)), f"{met}: arm E, P-latent, bias: max |value| over the 18 cells")
    nc = [row(c, "P-latent", "non_coverage") for c in E if c in boot]
    M.add("AssocLatentNonCovMax", pct(max(r_.value for r_ in nc)),
          f"{met}: arm E bootstrap cells, P-latent, non_coverage: maximum, %")
    br = {c: val(c, "P-RIN", "bias") for c in E}
    worst = min(br, key=br.get)
    M.add("AssocRINBiasMax", num(-br[worst], 2), f"{met}: arm E, P-RIN, bias: largest downward value "
          f"(cell {worst}), sign removed")

    # --- nuisance covariate (arm B)
    for rho, word in [("0", "Zero"), ("0.2", "Two")]:
        for r, w2 in [("0.25", "Quarter"), ("0.5", "Half")]:
            c = cid("B", rho, r, r)
            M.add(f"AssocPartHalf{word}{w2}", num(val(c, "P-partial-half", "mean_rhohat")),
                  f"{met}: {c}, P-partial-half, mean_rhohat")
            M.add(f"AssocPartFull{word}{w2}", num(val(c, "P-partial-full", "mean_rhohat")),
                  f"{met}: {c}, P-partial-full, mean_rhohat")
    c = cid("B", "0.2", "0.25", "0.25")
    M.add("AssocMargQuarter", num(val(c, "P", "mean_rhohat")), f"{met}: {c}, P, mean_rhohat")
    tm = val(c, "P", "mean_rhohat") - val(c, "P", "bias")
    M.add("AssocMargTruth", num(tm), f"{met}: {c}, P, mean_rhohat minus bias (the marginal truth)")

    # --- shared error (arm D; summary table)
    for q, word in [("shared_rel_diff", "SharedRelDiff"), ("shared_rho_diff", "SharedRhoDiff")]:
        s = SUMMARY[SUMMARY.quantity == q].iloc[0]
        M.add(f"Assoc{word}", num(s.value), f"sim_assoc_summary.csv, quantity {q}, value")
        M.add(f"Assoc{word}Lo", num(s.lo), f"sim_assoc_summary.csv, quantity {q}, lo")
        M.add(f"Assoc{word}Hi", num(s.hi), f"sim_assoc_summary.csv, quantity {q}, hi")
        if q == "shared_rho_diff":
            M.add("AssocSharedRhoDrop", num(-s.value), f"sim_assoc_summary.csv, quantity {q}, value, sign removed")
    for r, word in [("0.25", "Quarter"), ("0.5", "Half")]:
        c = cid("D", "0.5", r, r)
        r_ = row(c, "P", "mean_rhohat")
        M.add(f"AssocShared{word}", num(r_.value), f"{met}: {c}, P, mean_rhohat, value")
        M.add(f"AssocShared{word}Lo", num(r_.lo), f"{met}: the same row, lo")
        M.add(f"AssocShared{word}Hi", num(r_.hi), f"{met}: the same row, hi")
        # the per-reliability analog of shared_rel_diff: mean over rho of the arm-D mean rel^_Y of P minus that of
        # the arm-A cell with omega = 0 (the definition of shared_rel_diff in sim_assoc_summary.csv, by level)
        d = [val(cid("D", rho, r, r), "P", "mean_rel_y") - val(A(rho, r), "P", "mean_rel_y")
             for rho in ["0", "0.2", "0.5"]]
        M.add(f"AssocSharedRelDiff{word}", num(float(np.mean(d))),
              f"{met}: mean over rho in (0, 0.2, 0.5) of [arm=D,rho,rel_x=rel_y={r}, P, mean_rel_y] minus "
              f"[arm=A,rho,rel_x=rel_y={r},omega=0, P, mean_rel_y]")

    # --- per-split variant against the proposed estimator, arm A (all cells, both omega)
    biasA = cells[(cells.quantity == "bias") & cells.cell_id.str.startswith("arm=A,")]
    rx_ = biasA.cell_id.str.extract(r"rel_x=([\d.]+)")[0].astype(float)
    ry_ = biasA.cell_id.str.extract(r"rel_y=([\d.]+)")[0].astype(float)
    sp_ = biasA.method == "P-split"
    M.add("AssocBiasMaxMainAll", num(biasA[biasA.method == "P"].value.abs().max()),
          f"{met}: arm A, all cells (omega 0 and 0.3), P, bias: max |value|")
    M.add("AssocSplitBiasTen", num(biasA[sp_ & np.isclose(rx_, 0.1) & np.isclose(ry_, 0.1)].value.abs().max()),
          f"{met}: arm A, rel_x = rel_y = 0.1 (omega 0 and 0.3), P-split, bias: max |value| (rho = 0.5, omega = 0)")
    M.add("AssocSplitBiasFifteen",
          num(biasA[sp_ & np.isclose(rx_, 0.15) & np.isclose(ry_, 0.15)].value.abs().max()),
          f"{met}: arm A, rel_x = rel_y = 0.15 (omega 0 and 0.3), P-split, bias: max |value|")
    M.add("AssocSplitBiasRest", num(biasA[sp_ & (np.minimum(rx_, ry_) >= 0.25)].value.abs().max()),
          f"{met}: arm A, cells with both reliabilities >= 0.25 (omega 0 and 0.3), P-split, bias: max |value|")
    fb = [abs(val(cid("F", rho, r, r), "P", "bias")) for rho in ["0", "0.2"] for r in ["0.25", "0.5"]]
    M.add("AssocStrongBiasMax", num(max(fb)), f"{met}: arm F, P, bias: max |value| over the four cells")
    gb = cells[(cells.quantity == "bias") & cells.cell_id.str.startswith("arm=G,") & (cells.method == "P")]
    M.add("AssocOtherSetsBiasMax", num(gb.value.abs().max()), f"{met}: arm G, P, bias: max |value| over the cells")

    # --- rule outcomes (sim_assoc_switch_outcomes.csv)
    so = "sim_assoc_switch_outcomes.csv"
    M.add("AssocFloor", str(outcome(10, "entry")["value"]), f"{so}: entry 10, clause entry, value")
    p1 = outcome(10, "(i)", 0.10, decision="non-coverage")
    M.add("AssocPooledNonCovTen", pct(p1.rate), f"{so}: entry 10, (i), candidate 0.10, non-coverage, rate, %")
    M.add("AssocPooledNonCovTenHi", pct(p1.upper), f"{so}: the same row, upper, %")
    p3 = outcome(10, "(iii)", 0.50)
    M.add("AssocDepartureHalf", pct(p3.rate), f"{so}: entry 10, (iii), candidate 0.50, rate, %")
    oc = outcome(10, "operating characteristic", 0.10, decision="P(floor = candidate | nominal)")
    M.add("AssocOCTen", f"{float(oc.operating_characteristic):.2f}",
          f"{so}: entry 10, operating characteristic, candidate 0.10, 'P(floor = candidate | nominal)'")
    p8 = outcome(10, "(i)", 0.80, decision="non-coverage")
    M.add("AssocPooledNonCovEighty", pct(p8.rate), f"{so}: entry 10, (i), candidate 0.80, non-coverage, rate, %")
    M.add("AssocPooledNonCovEightyHi", pct(p8.upper), f"{so}: the same row, upper, %")
    M.add("AssocPooledNEighty", integer(p8.n), f"{so}: the same row, n")
    v10 = OUTCOMES[(OUTCOMES.entry == 10) & (OUTCOMES.clause == "(v)")]
    v10 = v10[np.isclose(v10.candidate.astype(float), 0.80)]
    M.add("AssocFloorUnits", integer(v10.cell_id.nunique()),
          f"{so}: entry 10, clause (v), candidate 0.80: number of distinct units (cell_id)")
    M.add("AssocFloorUnitsEighty", integer(int((v10.groupby("cell_id").n.max() > 0).sum())),
          f"{so}: the same rows: units with at least one replicate assessable at the candidate (n > 0)")
    d3 = OUTCOMES[(OUTCOMES.entry == 10) & (OUTCOMES.clause == "(iii)")].candidate.astype(float)
    if np.isclose(d3, 0.80).any():
        raise ValueError("the departure criterion (iii) has units at 0.80; the text says it has none")
    p3hi = outcome(10, "(iii)", 0.50)
    M.add("AssocDepartureHalfHi", pct(p3hi.upper), f"{so}: entry 10, (iii), candidate 0.50, upper, %")
    k = outcome(12, "cell", 0.80)
    M.add("AssocKappa", str(outcome(12, "entry", 0.80)["value"]), f"{so}: entry 12, app.assoc_kappa_se, value")
    M.add("AssocKappaRatio", f"{float(k.estimate):.2f}", f"{so}: entry 12, clause cell, estimate (ratio)")
    M.add("AssocKappaN", integer(k.n_decided), f"{so}: entry 12, clause cell, n_decided")
    M.add("AssocKappaR", integer(k.R), f"{so}: entry 12, clause cell, R")
    M.add("AssocKappaAssessPct", pct(float(k.n_decided) / float(k.R)), f"{so}: entry 12, cell, n_decided / R, %")
    tp = outcome(12, "TOST power", 0.80, cell_id=A("0", "0.8"))
    M.add("AssocKappaTostReal", pct(tp.rate), f"{so}: entry 12, TOST power, {A('0', '0.8')}, rate, %")
    M.add("AssocKappaTostProj", pct(tp.estimate), f"{so}: the same row, estimate (projected), %")
    cb = SUMMARY[(SUMMARY.quantity == "claim_band_eq_rate") & np.isclose(SUMMARY.candidate, 0.8)].iloc[0]
    M.add("AssocClaimBandEighty", pct(cb.value), "sim_assoc_summary.csv, claim_band_eq_rate, candidate 0.8, value, %")
    M.add("AssocClaimBandEightyN", integer(cb.n), "sim_assoc_summary.csv, the same row, n")
    bm = SUMMARY[(SUMMARY.quantity == "bias_max_hi") & np.isclose(SUMMARY.candidate, 0.8)].iloc[0]
    M.add("AssocBiasMaxHiEighty", num(bm.value), "sim_assoc_summary.csv, bias_max_hi, candidate 0.8, value")
    return M


# ----------------------------------------------------------------------------- figure
def build_figure(M: Macros) -> list[str]:
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    S.apply_style()
    mpl.rcParams.update({"font.size": 8.0, "axes.labelsize": 8.0, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
                         "legend.fontsize": 8.0})
    fig = Figure(figsize=(S.FULL_W, 12.0 * S.CM))
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 12, left=0.075, right=0.985, bottom=0.085, top=0.86, wspace=3.4, hspace=0.42)
    axa, axb, axc = fig.add_subplot(gs[0, 0:4]), fig.add_subplot(gs[0, 4:8]), fig.add_subplot(gs[0, 8:12])
    axd, axe, axf = fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6]), fig.add_subplot(gs[1, 8:12])
    x = np.arange(len(REL))
    xt = [reltxt(r) for r in REL]
    sty = {"P": S.series(0), "P-pig50": S.series(1), "N3": S.series(2), "N": S.series(3)}
    names = {"P": "Disattenuated, donor and TF×target bootstrap (proposed)",
             "P-pig50": "Disattenuated, TF×target weights on fixed splits",
             "N3": "Spearman, TF×target bootstrap",
             "N": "Spearman, usual standard error"}

    def line(ax, key, ys, lo=None, hi=None, label=None, **kw):
        st = dict(sty[key])
        st.update(kw)
        ys = np.asarray(ys, float)
        if lo is not None:
            err = np.vstack([ys - np.asarray(lo, float), np.asarray(hi, float) - ys])
            ax.errorbar(x, ys, yerr=err, label=label, markersize=4, linewidth=1.0, elinewidth=0.7, **st)
        else:
            ax.plot(x, ys, label=label, markersize=4, linewidth=1.0, **st)

    def rates(method, quantity, rho):
        rs = [row(A(rho, r), method, quantity) for r in REL]
        return ([100 * r_.value for r_ in rs], [100 * r_.lo for r_ in rs], [100 * r_.hi for r_ in rs])

    def xaxis(ax):
        ax.set_xticks(x, xt)
        ax.set_xlabel("Split-half reliability")
        ax.set_xlim(-0.3, len(REL) - 0.7)

    # (a) mean estimate against reliability
    for rho in ["0.2", "0.5"]:
        ax = axa
        ax.axhline(float(rho), **S.REFERENCE)
        rs = [row(A(rho, r), "P", "mean_rhohat") for r in REL]
        line(ax, "P", [r_.value for r_ in rs], [r_.lo for r_ in rs], [r_.hi for r_ in rs])
        rs = [row(A(rho, r), "N1", "mean_rhohat") for r in REL]
        line(ax, "N", [r_.value for r_ in rs], [r_.lo for r_ in rs], [r_.hi for r_ in rs])
        ax.text(len(REL) - 0.75, float(rho) + 0.015, f"true ρ = {rho}", ha="right", va="bottom", fontsize=8)
    axa.set_ylim(0, 0.6)
    axa.set_ylabel("Mean estimate of ρ")
    xaxis(axa)

    # (b) false association at rho = 0
    alpha = 100 * PRESPECIFIED["shared"]["alpha"]
    for key, meth in [("P", "P"), ("P-pig50", "P-pig50"), ("N3", "N3"), ("N", "N1")]:
        line(axb, key, *rates(meth, "assoc_claim", "0"), label=names[key])
    axb.axhline(alpha, **S.REFERENCE)
    axb.set_ylim(-1, 50)
    axb.set_ylabel("Association claimed, ρ = 0 (%)")
    xaxis(axb)

    # (c) false equivalence at rho = Delta
    for key, meth in [("P", "P"), ("P-pig50", "P-pig50"), ("N3", "N3"), ("N", "N2")]:
        line(axc, key, *rates(meth, "eq_claim_02", "0.2"))
    axc.axhline(alpha, **S.REFERENCE)
    axc.set_ylim(-2, 102)
    axc.set_ylabel("Equivalence claimed, ρ = Δ (%)")
    xaxis(axc)

    # (d) power of the equivalence test at rho = 0
    for key in ["P", "P-pig50"]:
        line(axd, key, *rates(key, "eq_claim_02", "0"))
    axd.set_ylim(-2, 102)
    axd.set_ylabel("Equivalence claimed, ρ = 0 (%)")
    xaxis(axd)

    # (e) bootstrap SE against the Monte Carlo SD of z-hat
    for key in ["P", "P-pig50", "N3"]:
        rs = [row(A("0", r), key, "se_sd_ratio") for r in REL]
        line(axe, key, [r_.value for r_ in rs], [r_.lo for r_ in rs], [r_.hi for r_ in rs])
    axe.axhline(1.0, **S.REFERENCE)
    axe.set_yscale("log")
    axe.set_yticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    axe.minorticks_off()
    axe.set_ylim(0.8, 12)
    axe.set_ylabel(r"RMS(SE) / SD($\hat{z}$) at $\rho = 0$")
    xaxis(axe)

    # (f) bias under the departures
    fr = [("Main, naive Spearman", A("0.2", "0.25"), "N1", "", "N", True),
          ("Main", A("0.2", "0.25"), "P", "", "P", True),
          ("Correlated errors", A("0.2", "0.25", omega="0.3"), "P", "", "P", True),
          ("Strong node sharing", cid("F", "0.2", "0.25", "0.25"), "P", "", "P", True),
          ("Shared error", cid("D", "0.5", "0.25", "0.25"), "P", "", "P", True),
          ("Zero-inflated, latent", cid("E", "0.5", "0.25", "0.8", pi="0.05"), "P-latent", "", "P", True),
          ("Zero-inflated, ranks", cid("E", "0.5", "0.25", "0.8", pi="0.05"), "P-RIN", "", "P", False),
          ("Nuisance, half covariates", cid("B", "0.2", "0.25", "0.25"), "P-partial-half", "", "P", True),
          ("Nuisance, full-data covariates", cid("B", "0.2", "0.25", "0.25"), "P-partial-full", "", "P", False),
          ("Score errors, C×L", cid("H", "0", rel="0.5"), "P", "CL", "P", True),
          ("Score errors, L×M, ρ = 0", cid("H", "0", rel="0.5"), "P", "LM", "P", True),
          ("Score errors, L×M, ρ = 0.2", cid("H", "0.2", rel="0.5"), "P", "LM", "P", True)]
    axf.axvline(0.0, **S.REFERENCE)
    for i, (lab, c, meth, pr, key, filled) in enumerate(fr):
        r_ = row(c, meth, "bias", pair=pr)
        st = dict(sty[key])
        st.pop("linestyle")
        y = len(fr) - 1 - i
        axf.errorbar([r_.value], [y], xerr=[[r_.value - r_.lo], [r_.hi - r_.value]], linestyle="none",
                     markersize=4, elinewidth=0.7, markerfacecolor=st["color"] if filled else "white",
                     markeredgecolor=st["color"], **{k: v for k, v in st.items()})
    axf.set_yticks(range(len(fr)), [f[0] for f in fr][::-1])
    axf.set_ylim(-0.6, len(fr) - 0.4)
    axf.set_xlim(-0.22, 0.12)
    axf.set_xlabel("Bias (mean estimate − truth)")
    axf.tick_params(axis="y", length=0)

    for ax, letter in zip([axa, axb, axc, axd, axe, axf], "ABCDEF"):
        S.panel_label(ax, letter, dx=-0.16 if ax is not axf else -0.02)
    handles, labels = axb.get_legend_handles_labels()
    a_h, _ = axa.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=2.6,
               columnspacing=1.5)

    problems = S.figure_problems(fig) + S.greyscale_problems(fig)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    old = os.environ.get("SOURCE_DATE_EPOCH")
    os.environ["SOURCE_DATE_EPOCH"] = S.SOURCE_DATE_EPOCH
    try:
        fig.savefig(FIG_DIR / "fig_assoc_sim.pdf", metadata={"CreationDate": None, "Creator": None})
        fig.savefig(FIG_DIR / "fig_assoc_sim.png", dpi=300)
    finally:
        if old is None:
            os.environ.pop("SOURCE_DATE_EPOCH", None)
        else:
            os.environ["SOURCE_DATE_EPOCH"] = old
    return problems


# ----------------------------------------------------------------------------- tables
HEADER = "% Generated by paper/sagmb/assets/assoc.py from data/sagmb/tables/sim_assoc_*.csv; do not edit.\n"


def table(name: str, caption: str, label: str, colspec: str, head: list[str], body: list[str],
          note: str = "", size: str = r"\footnotesize", colsep: str = "") -> None:
    lines = [HEADER.rstrip("\n"), r"\begin{table}[tbp]", r"\centering", size, rf"\caption{{{caption}}}",
             rf"\label{{{label}}}"] + ([rf"\setlength{{\tabcolsep}}{{{colsep}}}"] if colsep else []) + [
             rf"\begin{{tabular}}{{@{{}}{colspec}@{{}}}}", r"\toprule"]
    lines += head + [r"\midrule"] + body + [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\par\smallskip", r"\begin{minipage}{\linewidth}\footnotesize", note, r"\end{minipage}"]
    lines.append(r"\end{table}")
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n")


def p1(x) -> str:
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}"


def n3(x) -> str:
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else num(x)


def maybe(cell, method, quantity, cand=None, pair=""):
    try:
        return val(cell, method, quantity, cand, pair)
    except KeyError:
        return float("nan")


def ci(cell, method, quantity, pair="", oc=False) -> str:
    r_ = row(cell, method, quantity, pair=pair)
    if oc:
        return f"{100 * r_.value:.1f}\\% ({100 * r_.lo:.1f}--{100 * r_.hi:.1f})"
    return f"{100 * r_.value:.1f} ({100 * r_.lo:.1f}, {100 * r_.hi:.1f})"


def build_tables(M: Macros) -> None:
    cells = METRICS[~METRICS.cell_id.str.startswith("pool")]
    R = cells[cells.quantity == "failure"].groupby("cell_id").R.max()
    boot = set(cells[(cells.quantity == "non_coverage")
                     & cells.method.isin(["P", "P-latent", "P-partial-half"])].cell_id)

    # --- scenarios
    def arm_cells(a):
        return [c for c in R.index if c.startswith(f"arm={a},")]

    def rr(a):
        v = sorted({int(R[c]) for c in arm_cells(a)})
        return ", ".join(integer(x) for x in v)

    desc = {
        "A": ("Main", r"independent errors; $\omega \in \{0, " + M.get("AssocOmega") + r"\}$",
              r"$\rho \in \{0, 0.1, 0.2, 0.3, 0.5\}$; eight reliability pairs; $\omega$"),
        "B": ("Nuisance covariate", r"shared covariate $Q_e$ ($\delta = " + M.get("AssocNuisDelta") +
              r"$), heteroscedastic errors", r"$\rho \in \{0, 0.2\}$; two reliability pairs"),
        "C": ("TF-level association", r"only the TF components correlated", r"$\rho \in \{0.1, 0.2\}$; two pairs"),
        "D": ("Shared error", r"error component common to both halves ($\psi = " + M.get("AssocPsi") + r"$)",
              r"$\rho \in \{0, 0.2, 0.5\}$; two pairs"),
        "E": ("Zero-inflated property", r"$Y$ observed as $\max(Y - c_h, 0)$",
              r"$\pi \in \{0.05, 0.10, 0.25\}$; $\rho \in \{0, 0.2, 0.5\}$; two pairs"),
        "F": ("Strong node sharing", r"variance shares (" + ", ".join(
              M.get(k) for k in ["AssocShareTStrong", "AssocShareGStrong", "AssocShareEStrong"]) + ")",
              r"$\rho \in \{0, 0.2\}$; two pairs"),
        "G": ("Other edge sets", r"edge sets at donor thresholds " + ", ".join(
              M.get(k) for k in ["AssocGJOne", "AssocGJTwo", "AssocGJThree"]), r"$\rho = 0$; three pairs"),
        "H": ("Score-generated errors", r"$C$ and $L$ generated through their score formulas; $M$ with additive errors",
              r"$\rho \in \{0, 0.2\}$; $R \in \{0.25, 0.50\}$"),
    }
    meth = {"A": "naive, P, P-split, P-pig50, MoM", "B": "naive, P, P-split, P-partial-half, P-partial-full",
            "C": "naive, P, P-split", "D": "naive, P, P-split", "E": "naive, P-latent, P-RIN, P-split",
            "F": "naive, P, P-split, P-pig50", "G": "naive, P, P-split, P-pig50", "H": "N1, P, P-pig50"}
    body = []
    for a in "ABCDEFGH":
        nm, d, f = desc[a]
        nb = sum(c in boot for c in arm_cells(a))
        rg = "\\raggedright "
        body.append(f"{rg}{nm} & {rg}{d} & {rg}{f} & {len(arm_cells(a))} ({nb}) & {rg}{rr(a)} & {meth[a]} \\\\")
    body.append(r"\midrule")
    body.append(rf"\emph{{All}} & & & {M.get('AssocNCells')} ({M.get('AssocNBootCells')}) & "
                rf"{M.get('AssocNReps')} in all & \\")
    table("tabS_assoc_scenarios", "Simulation scenarios of the association study. Cells: number of design cells "
          "(in parentheses, those with the bootstrap). Replicates: the replicates per cell.",
          "tab:S-assoc-scenarios", r"p{2.0cm}p{3.5cm}p{3.3cm}rp{1.45cm}p{2.5cm}",
          [r"Scenario & Data-generating change & Factors & Cells & Replicates & Methods \\"], body,
          note=r"Naive: N1, N2 and N3 (Table~\ref{tab:S-assoc-methods}). Reliability pairs of the main scenario: "
               r"$(R_X, R_Y)$ equal at 0.10, 0.15, 0.25, 0.50 or 0.80, or $(0.10, 0.80)$, $(0.15, 0.80)$, "
               r"$(0.25, 0.80)$; the other scenarios use $(0.25, 0.25)$ and $(0.50, 0.50)$, the zero-inflated scenario "
               r"$(0.25, 0.80)$ and $(0.50, 0.50)$ with the latent reliability of $Y$, and the other-edge-sets "
               r"scenario also "
               r"$(0.10, 0.80)$. Score-generated errors: one reliability level $R$ for all three properties, pairs "
               r"$(C, L)$ and $(L, M)$.")

    # --- methods
    mb = [
        r"N1 & Spearman correlation of the full-data scores; $z$ test with variance $1.06/(n-3)$; "
        r"`unrelated' when $p > 0.05$ & naive \\",
        r"N2 & equivalence test on the same $z$ with that variance & naive \\",
        r"N3 & Spearman correlation of the full-data scores; standard error and percentile interval from "
        r"TF$\times$target multinomial reweighting, no donor resampling & naive \\",
        r"P & disattenuated estimator with the donor and TF$\times$target bootstrap & proposed \\",
        r"P-split & per-split ratio $\hat r_{XY,r}/(\hat R_{X,r}\hat R_{Y,r})^{1/2}$ averaged on the $z$ scale "
        r"(point estimate) & comparator \\",
        r"P-pig50 & TF$\times$target weights of P's replicates applied to the fixed half-scores of the splits "
        r"(no donor resampling) & comparator \\",
        r"P-latent & tetrachoric and biserial form of P for the 0/1 indicator of the zero-inflated property & "
        r"proposed \\",
        r"P-RIN & P on the zero-inflated score with tied ranks (point estimate) & not used \\",
        r"P-partial-half & partial form, half-score covariates of each half & proposed (secondary) \\",
        r"P-partial-full & partial form, full-data covariates (point estimate) & not used \\",
        r"MoM & method of moments on the full-data scores with split-half error variances (point estimate) & "
        r"sensitivity \\",
    ]
    table("tabS_assoc_methods", "Methods compared in the association simulations.", "tab:S-assoc-methods",
          r"lp{10.5cm}l", [r"Label & Definition & Role \\"], mb)

    # --- design quantities
    body = []
    for J in [5, 8, 12, 16]:
        body.append(" & ".join([str(J), integer(struct("n_edges", J, "all")), integer(struct("n_tfs", J, "all")),
                                integer(struct("n_targets", J, "all")), integer(struct("P_T", J, "all")),
                                integer(struct("P_G", J, "all")), f"{struct('deff', J, 'shares=0.2,0.1'):.2f}",
                                f"{struct('deff', J, 'shares=0.4,0.2'):.2f}"]) + r" \\")
    table("tabS_assoc_design", "Edge sets of the simulation (the real TF--target graph at each donor threshold) "
          "and the first-order design effect of a correlation over its edges.", "tab:S-assoc-design",
          "rrrrrrrr", [r"Donor threshold & Edges $n$ & TFs & Targets & $P_T$ & $P_G$ & $\mathrm{deff}$, main & "
                       r"$\mathrm{deff}$, strong sharing \\"], body,
          note=r"$P_T = \sum_a n_a(n_a - 1)$ and $P_G = \sum_c n_c(n_c - 1)$ over the TFs $a$ and targets $c$ "
               r"with $n_a$, $n_c$ edges; $\mathrm{deff} = 1 + (P_T/n)s_T^2 + (P_G/n)s_G^2$ at the variance shares "
               r"$(s_T, s_G)$ of the main scenario $(" + M.get("AssocShareT") + ", " + M.get("AssocShareG") +
               r")$ and of strong node sharing $(" + M.get("AssocShareTStrong") + ", " + M.get("AssocShareGStrong")
               + r")$ (Proposition~\ref{prop:assoc-deff}). The main structure is the edge set at threshold "
               + M.get("AssocDonorThreshold") + r". Donors: " + M.get("AssocNDonors") + r", Kish effective number "
               + M.get("AssocKish") +
               r", largest cell share " + M.get("AssocMaxWeight") + r"; in the stored draw of " +
               M.get("AssocNSplits") + r" splits of the rule (each replicate draws its own) one half holds between "
               + M.get("AssocHalfShareMin") + r"\% and " + M.get("AssocHalfShareMax") + r"\% of the cells.")

    # --- main scenario: point estimates of all cells
    body = []
    for rho in ["0", "0.1", "0.2", "0.3", "0.5"]:
        for rx, ry in PAIRS8:
            c0, c3 = A(rho, rx, ry, "0"), A(rho, rx, ry, "0.3")
            body.append(" & ".join([rho, reltxt(rx), reltxt(ry), n3(val(c0, "N1", "mean_rhohat")),
                                    n3(val(c0, "P", "mean_rhohat")), n3(val(c0, "P-split", "mean_rhohat")),
                                    n3(maybe(c0, "MoM", "mean_rhohat")), n3(val(c3, "N1", "mean_rhohat")),
                                    n3(val(c3, "P", "mean_rhohat"))]) + r" \\")
        if rho != "0.5":
            body.append(r"\addlinespace")
    table("tabS_assoc_main_point", "Main scenario: mean estimates over the replicates of each cell, without "
          r"($\omega = 0$) and with ($\omega = " + M.get("AssocOmega") + r"$) errors correlated across the two "
          "properties within a donor. The truth is $\\rho$.", "tab:S-assoc-main-point", "rrrrrrrrr",
          [r" & & & \multicolumn{4}{c}{$\omega = 0$} & \multicolumn{2}{c}{$\omega = " + M.get("AssocOmega") +
           r"$} \\", r"\cmidrule(lr){4-7}\cmidrule(l){8-9}",
           r"$\rho$ & $R_X$ & $R_Y$ & N1 & P & P-split & MoM & N1 & P \\"], body,
          note=r"Replicates per cell: " + M.get("AssocRepsHigh") + r" or " + M.get("AssocRepsLow") +
               r" (Table~\ref{tab:S-assoc-scenarios}); Monte Carlo intervals of the bootstrap cells are in "
               r"Table~\ref{tab:S-assoc-main-boot}. MoM: mean over the replicates in which it is defined.",
          size=r"\scriptsize")

    # --- main scenario: bootstrap cells
    bootA = sorted([c for c in boot if c.startswith("arm=A,")],
                   key=lambda c: (c.split("omega=")[1], float(re.search(r"rho=([\d.]+)", c).group(1)),
                                  float(re.search(r"rel_x=([\d.]+)", c).group(1)),
                                  float(re.search(r"rel_y=([\d.]+)", c).group(1))))
    body = []
    for c in bootA:
        rho = re.search(r"rho=([\d.]+)", c).group(1)
        rx = re.search(r"rel_x=([\d.]+)", c).group(1)
        ry = re.search(r"rel_y=([\d.]+)", c).group(1)
        omg = c.split("omega=")[1]
        b = row(c, "P", "bias")
        body.append(" & ".join([
            rho, reltxt(rx), reltxt(ry), omg, integer(R[c]), f"{num(b.value)} ({num(b.lo)}, {num(b.hi)})",
            p1(val(c, "P", "non_coverage")), p1(val(c, "P", "assoc_claim")), p1(val(c, "P", "eq_claim_02")),
            p1(val(c, "P", "eq_claim_a3")), f"{val(c, 'P', 'se_sd_ratio'):.2f}",
            f"{val(c, 'P', 'mean_rel_star_x'):.2f}", p1(val(c, "P-pig50", "non_coverage")),
            p1(val(c, "P-pig50", "assoc_claim")), p1(val(c, "P-pig50", "eq_claim_02"))]) + r" \\")
    table("tabS_assoc_main_boot", "Main scenario, cells with the bootstrap: bias of the proposed estimator P with "
          "its Monte Carlo interval and the rates (\\%) of its 95\\% interval and tests, next to the fixed-split "
          "comparator P-pig50.", "tab:S-assoc-main-boot", "rrrrrlrrrrrrrrr",
          [r" & & & & & \multicolumn{7}{c}{P} & \multicolumn{3}{c}{P-pig50} \\",
           r"\cmidrule(lr){6-12}\cmidrule(l){13-15}",
           r"$\rho$ & $R_X$ & $R_Y$ & $\omega$ & Reps & Bias & NC & Assoc & Eq & Eq$_{\alpha/3}$ & SE/SD & "
           r"$\bar R^*_X$ & NC & Assoc & Eq \\"], body,
          note=r"NC: non-coverage of $\operatorname{atanh}\rho$ by the 95\% interval (nominal " +
               M.get("AssocAlphaPct") + r"\%). Assoc: association claimed ($p_A \le \alpha$). Eq: equivalence "
               r"within $\pm\Delta$, $\Delta = " + M.get("AssocDelta") + r"$, claimed at level $\alpha$; "
               r"Eq$_{\alpha/3}$ at level $\alpha/3$ (first Holm step). SE/SD: RMS of the bootstrap standard "
               r"error over the Monte Carlo SD of $\hat z$. $\bar R^*_X$: mean bootstrap reliability of $X$. "
               r"Rates over all replicates, before the reliability floor.", size=r"\scriptsize", colsep="3.5pt")

    # --- naive methods at rho = 0 and 0.2
    body = []
    for omg in ["0", "0.3"]:
        for rx, ry in PAIRS8:
            c0, c2 = A("0", rx, ry, omg), A("0.2", rx, ry, omg)
            body.append(" & ".join([omg, reltxt(rx), reltxt(ry), p1(val(c0, "N1", "assoc_claim")),
                                    p1(val(c0, "N3", "assoc_claim")), p1(val(c0, "N3", "non_coverage")),
                                    f"{val(c0, 'N3', 'se_sd_ratio'):.2f}", p1(val(c2, "N1", "orthogonal")),
                                    p1(val(c2, "N2", "eq_claim_02")), p1(val(c2, "N3", "eq_claim_02"))]) + r" \\")
        if omg == "0":
            body.append(r"\addlinespace")
    table("tabS_assoc_naive", "Main scenario: rates (\\%) of the naive methods. At $\\rho = 0$, the "
          "association-claim rate is a false-association rate; at $\\rho = \\Delta$, the equivalence-claim rate "
          "is a false-equivalence rate (both nominal " + M.get("AssocAlphaPct") + "\\%).", "tab:S-assoc-naive",
          "rrrrrrrrrr",
          [r" & & & \multicolumn{4}{c}{$\rho = 0$} & \multicolumn{3}{c}{$\rho = " + M.get("AssocDelta") + r"$} \\",
           r"\cmidrule(lr){4-7}\cmidrule(l){8-10}",
           r"$\omega$ & $R_X$ & $R_Y$ & N1 assoc & N3 assoc & N3 NC & N3 SE/SD & N1 `unrelated' & N2 eq & "
           r"N3 eq \\"], body,
          note=r"N1 `unrelated': $p > 0.05$ of N1, the reading `not significant, therefore unrelated'. "
               r"Correlated errors ($\omega > 0$) bias the full-data correlation, so N1 and N3 then also miss "
               r"the truth by much more than attenuation alone.", size=r"\scriptsize")

    # --- departures: B, C, D, F, G
    body = []

    def dep(name, c, method, truthnote=""):
        b = row(c, method, "bias")
        mean = val(c, method, "mean_rhohat")
        truth = mean - b.value
        nc = maybe(c, method, "non_coverage")
        ac = maybe(c, method, "assoc_claim")
        eq = maybe(c, method, "eq_claim_02")
        return " & ".join([name, method, num(truth), num(mean), f"{num(b.value)} ({num(b.lo)}, {num(b.hi)})",
                           p1(nc), p1(ac), p1(eq)]) + r" \\"

    for c in [cid("B", rho, r, r) for rho in ["0", "0.2"] for r in ["0.25", "0.5"]]:
        rho, r = re.search(r"rho=([\d.]+)", c).group(1), re.search(r"rel_x=([\d.]+)", c).group(1)
        for meth in ["P", "P-partial-half", "P-partial-full"]:
            body.append(dep(rf"Nuisance, $\rho = {rho}$, $R = {reltxt(r)}$", c, meth))
    body.append(r"\addlinespace")
    for c in [cid("C", rho, r, r) for rho in ["0.1", "0.2"] for r in ["0.25", "0.5"]]:
        rho, r = re.search(r"rho=([\d.]+)", c).group(1), re.search(r"rel_x=([\d.]+)", c).group(1)
        body.append(dep(rf"TF-level, $\rho = {rho}$, $R = {reltxt(r)}$", c, "P"))
    body.append(r"\addlinespace")
    for c in [cid("D", rho, r, r) for rho in ["0", "0.2", "0.5"] for r in ["0.25", "0.5"]]:
        rho, r = re.search(r"rho=([\d.]+)", c).group(1), re.search(r"rel_x=([\d.]+)", c).group(1)
        body.append(dep(rf"Shared error, $\rho = {rho}$, $R = {reltxt(r)}$", c, "P"))
    body.append(r"\addlinespace")
    for c in [cid("F", rho, r, r) for rho in ["0", "0.2"] for r in ["0.25", "0.5"]]:
        rho, r = re.search(r"rho=([\d.]+)", c).group(1), re.search(r"rel_x=([\d.]+)", c).group(1)
        body.append(dep(rf"Strong sharing, $\rho = {rho}$, $R = {reltxt(r)}$", c, "P"))
    body.append(r"\addlinespace")
    for J in ["8", "12", "16"]:
        for rx, ry in [("0.25", "0.25"), ("0.5", "0.5"), ("0.1", "0.8")]:
            c = cid("G", "0", rx, ry, J=J)
            body.append(dep(rf"Edge set, threshold {J}, $({reltxt(rx)}, {reltxt(ry)})$", c, "P"))
    table("tabS_assoc_depart", "Departure scenarios with continuous properties: truth, mean estimate, bias with "
          "its Monte Carlo interval, and rates (\\%) of the 95\\% interval and tests.", "tab:S-assoc-depart",
          "llrrlrrr", [r"Cell & Method & Truth & Mean & Bias & NC & Assoc & Eq \\"], body,
          note=r"Nuisance covariate: the truth of P is the marginal correlation $(\rho + \delta^2)/(1 + \delta^2)$, "
               r"that of the partial forms is $\rho$. TF-level association: only the TF components are correlated. "
               r"Shared error: the split-half reliability of $Y$ is inflated (Proposition~\ref{prop:assoc-shared}). "
               r"Rates are given where the method has the bootstrap (`--' otherwise); NC, Assoc and Eq as in "
               r"Table~\ref{tab:S-assoc-main-boot}.", size=r"\scriptsize")

    # --- zero-inflated property
    body = []
    for rx, ry in [("0.25", "0.8"), ("0.5", "0.5")]:
        for pi in ["0.05", "0.1", "0.25"]:
            for rho in ["0", "0.2", "0.5"]:
                c = cid("E", rho, rx, ry, pi=pi)
                bl, brn = row(c, "P-latent", "bias"), row(c, "P-RIN", "bias")
                body.append(" & ".join([
                    f"({reltxt(rx)}, {reltxt(ry)})", reltxt(pi) if pi != "0.1" else "0.10", rho, integer(R[c]),
                    f"{num(bl.value)} ({num(bl.lo)}, {num(bl.hi)})", p1(maybe(c, "P-latent", "non_coverage")),
                    p1(maybe(c, "P-latent", "eq_claim_02")), f"{num(brn.value)} ({num(brn.lo)}, {num(brn.hi)})",
                    num(val(c, "N1", "mean_rhohat"))]) + r" \\")
        body.append(r"\addlinespace") if rx == "0.25" else None
    table("tabS_assoc_zero", "Zero-inflated property: the latent form P-latent (tetrachoric reliability, biserial "
          "cross-fitted correlation) against the rank treatment P-RIN of the zero-inflated score.",
          "tab:S-assoc-zero", "lrrrlrrlr",
          [r"$(R_X, R_Y)$ & $\pi$ & $\rho$ & Reps & P-latent bias & NC & Eq & P-RIN bias & N1 mean \\"], body,
          note=r"$\pi$: prevalence of a non-zero value; $R_Y$ is the latent reliability. The truth is $\rho$ on "
               r"the latent scale. Rates (\%) where the cell has the bootstrap.", size=r"\scriptsize")

    # --- score-generated errors
    body = []
    for rho in ["0", "0.2"]:
        for rel in ["0.25", "0.5"]:
            c = cid("H", rho, rel=rel)
            for pr in ["CL", "LM"]:
                b = row(c, "P", "bias", pair=pr)
                mean = val(c, "P", "mean_rhohat", pair=pr)
                body.append(" & ".join([
                    rho, reltxt(rel), {"CL": "$(C, L)$", "LM": "$(L, M)$"}[pr], integer(R[c]), num(mean - b.value),
                    num(mean), f"{num(b.value)} ({num(b.lo)}, {num(b.hi)})", ci(c, "P", "non_coverage", pr),
                    p1(val(c, "P", "eq_claim_02", pair=pr)), p1(val(c, "P-pig50", "non_coverage", pair=pr)),
                    num(val(c, "N1", "mean_rhohat", pair=pr))]) + r" \\")
    table("tabS_assoc_score", "Score-generated errors: the conditionality and lead-lag properties are generated "
          "through their score formulas from simulated donor-state values and orientations; motif participation has "
          "additive errors.",
          "tab:S-assoc-score", "rrlrrrlrrrr",
          [r"$\rho$ & $R$ & Pair & Reps & Truth & Mean & Bias & NC (95\% CI) & Eq & NC P-pig50 & N1 mean \\"],
          body, note=r"Truth: the Monte Carlo correlation of the rank-inverse-normal population values over the "
                     r"edges (" + M.get("AssocHTruthDraws") + r" draws). Rates in \%.", size=r"\scriptsize")

    # --- reliability floor rule
    # the candidates, the level of the vetoing units and the lower level of the claim band, read from the rule's
    # outcome rows and from the frozen text of the rule
    cands = sorted({round(float(c), 2) for c in OUTCOMES[(OUTCOMES.entry == 10) & (OUTCOMES.clause == "candidate")]
                    .candidate})
    vetoing = OUTCOMES[(OUTCOMES.entry == 10) & (OUTCOMES.clause == "(v)") & (OUTCOMES["pass"] == "fail")]
    veto_rel = {re.search(r"rel=([0-9.]+)", c).group(1) for c in vetoing.cell_id}
    if len(veto_rel) != 1 or set(vetoing.cell_id.str.split(":").str[-1]) != {"LM"}:
        raise ValueError("the vetoing units of the floor rule are not the (L, M) units of one reliability level")
    veto_rel = REL_TXT[veto_rel.pop()]
    band_min = plan_number(PRESPECIFIED["assoc"]["reliability_floor_rule"], r"level >= max\(r, ([\d.]+)\)")
    body = []
    for c in cands:
        def cell(cl, dec="non-coverage"):
            try:
                o = outcome(10, cl, c, decision=dec)
            except KeyError:
                return "--"
            return f"{100 * o.rate:.1f} ({100 * o.upper:.1f})"
        veto = OUTCOMES[(OUTCOMES.entry == 10) & (OUTCOMES.clause == "(v)") & np.isclose(
            OUTCOMES.candidate.astype(float), c) & (OUTCOMES["pass"] == "fail")]
        vt = "; ".join(f"{100 * o.rate:.1f} ({100 * o.lower:.1f})" for _, o in veto.iterrows()) or "none"
        oc = outcome(10, "operating characteristic", c, decision="P(floor = candidate | nominal)")
        cand = outcome(10, "candidate", c)
        body.append(" & ".join([f"{c:.2f}", cell("(i)"), cell("(i)", "equivalence claim"), cell("(ii)"),
                                cell("(iii)"), cell("(iv)", "equivalence claim"), vt, cand["pass"],
                                f"{float(oc.operating_characteristic):.3f}"]) + r" \\")
    table("tabS_assoc_floor", "The reliability-floor rule: rates (\\%) of the pooled criteria with their upper "
          "95\\% limits in parentheses, the vetoing units with their lower limits, the outcome at each candidate, "
          "and the probability that the rule chooses the candidate if every unit had its nominal error rate.",
          "tab:S-assoc-floor", "rllllllll",
          [r"Floor & (i) NC & (i) Eq & (ii) NC & (iii) NC & (iv) Eq & (v) vetoes & Passes & $P$(chosen) \\"],
          body,
          note=r"Rates over the replicates assessable at the candidate (both split-half reliabilities at least the "
               r"candidate and at most " + M.get("AssocExclMax") + r" of the " + M.get("AssocB") +
               r" bootstrap replicates with a non-positive reliability). A criterion holds when the upper limit "
               r"is at most " + M.get("AssocRuleBoundPct") + r"\%; a unit vetoes when its lower limit exceeds it. "
               r"(i) all units pooled; (ii) main-scenario units at or below the candidate; (iii) the strong "
               r"node-sharing and score-generated units at the lowest level at or above the candidate; (iv) "
               r"equivalence claims at $\rho = \Delta$ in units of level at least $\max(r, " + band_min + r")$; (v) "
               r"vetoes. The vetoing units are the two score-generated cells of the pair $(L, M)$ at reliability "
               + veto_rel + r". "
               r"Pools with score-generated units use Korn--Graubard limits \citep{korn1998} over replicate clusters, the others "
               r"Clopper--Pearson limits \citep{clopper1934}. $P$(chosen): at the realized assessable counts, from simulated event counts "
               r"at the nominal rates.", size=r"\scriptsize")

    # --- the four rules
    kpct = plan_number(PRESPECIFIED["assoc"]["kappa_se_rule"], r"the ([\d.]+)% percentile of ratio")
    rows = [
        ("Reliability floor", r"smallest candidate passing (i)--(v)", M.get("AssocFloor"),
         r"all lower candidates vetoed by the score-generated $(L, M)$ units at reliability " + veto_rel),
        ("Zero-inflated property", "smallest prevalence whose units keep coverage and equivalence claims",
         "not assessable", r"no unit has both reliabilities at or above the floor " + M.get("AssocFloor")),
        ("Standard-error factor $\\kappa$", kpct + r"\% limit of $\max\{\mathrm{SD}(u), \mathrm{RMS}(v)\}$",
         M.get("AssocKappa") + r" (continuous pairs); none (pairs with $M$)",
         r"one unit: main scenario, $\rho = 0$, reliability " + M.get("AssocRelEighty") + ", " +
         M.get("AssocKappaN") + " of " +
         M.get("AssocKappaR") + r" replicates assessable, ratio " + M.get("AssocKappaRatio")),
        ("Partial family", "partial $(C, L)$ keeps coverage and equivalence claims", "not testable",
         r"no nuisance-covariate unit has both reliabilities at or above the floor"),
    ]
    body = [" & ".join([r"\raggedright " + c for c in r_[:-1]] + [r_[-1]]) + r" \\" for r_ in rows]
    table("tabS_assoc_rules", "Outcomes of the four switching rules of the association component.",
          "tab:S-assoc-rules", r"p{2.5cm}p{3.9cm}p{2.8cm}p{5.2cm}",
          [r"Rule & Criterion & Outcome & Reason \\"], body,
          note=r"$u = \hat z/\mathrm{SE}^0$ and $v = \mathrm{SE}^{\mathrm{boot}}/\mathrm{SE}^0$, with "
               r"$\mathrm{SE}^0$ the projected standard error of the gate at factor one. The rules are applied in "
               r"this order, each at the values the earlier ones gave.", size=r"\footnotesize")

    # --- operating-characteristic rows of the main table (six columns, body rows only)
    nom = M.get("AssocAlphaPct") + r"\%"
    oc_rows = [
        ("Association", r"Main, $\rho = 0$, $R = 0.25$", "Spearman, usual SE", "false association",
         ci(A("0", "0.25"), "N1", "assoc_claim", oc=True)),
        ("Association", r"Main, $\rho = \Delta$, $R = 0.25$", r"Spearman, TF$\times$target bootstrap",
         "false equivalence", ci(A("0.2", "0.25"), "N3", "eq_claim_02", oc=True)),
        ("Association", r"Main, $\rho = 0$, $R = 0.25$", "Disattenuated, proposed bootstrap", "non-coverage",
         ci(A("0", "0.25"), "P", "non_coverage", oc=True)),
        ("Association", r"Main, $\rho = 0$, $R = 0.25$", r"Disattenuated, TF$\times$target weights",
         "non-coverage", ci(A("0", "0.25"), "P-pig50", "non_coverage", oc=True)),
        ("Association", r"Score errors, $(L, M)$, $\rho = 0$, $R = 0.50$", "Disattenuated, proposed bootstrap",
         "non-coverage", ci(cid("H", "0", rel="0.5"), "P", "non_coverage", "LM", oc=True)),
    ]
    lines = [HEADER.rstrip("\n"), "% Body rows of the operating-characteristics table: Component & Scenario & "
             "Method & Quantity & Nominal & Simulated (95% Monte Carlo interval), rates in percent."]
    # a scenario repeated from the row above reads 'As above' (keeps the main table short)
    oc_rows = [r if i == 0 or r[1] != oc_rows[i - 1][1] else (r[0], "As above") + tuple(r[2:])
               for i, r in enumerate(oc_rows)]
    lines += [" & ".join([a, b, c, d, nom, e]) + r" \\" for a, b, c, d, e in oc_rows]
    (TAB_DIR / "tab_oc_rows_assoc.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    M = build_macros()
    M.write(NUMBERS)
    build_tables(M)
    problems = build_figure(M)
    print(f"wrote {NUMBERS.relative_to(common.REPO)} ({len(M.items)} macros), figures/fig_assoc_sim.pdf/.png, "
          f"tables tabS_assoc_*.tex and tab_oc_rows_assoc.tex")
    for p in problems:
        print("FIGURE CHECK:", p)


if __name__ == "__main__":
    main()
