"""Paper assets of the motif-enrichment component: number macros, the main simulation figure and the tables.

Run from the repository root::

    PYTHONPATH=src python paper/sagmb/assets/motifs.py

Reads only the committed simulation tables ``data/sagmb/tables/sim_motifs_*.csv`` and the design constants of
``PRESPECIFIED`` (through ``sagmb.common`` and ``sagmb.sim.motifs.design``).  Writes, under ``paper/sagmb/``:

* ``numbers_motifs.tex``: one ``\\newcommand{\\Motif...}`` per number of the motif sections, each with a comment
  naming its source table, rows and column;
* ``figures/fig_motifs_sim.pdf`` and ``.png`` (300 dpi): the main simulation figure;
* ``tables/tabS_motifs_*.tex``: the bodies (``tabular``) of the supplementary tables;
* ``tables/tab_oc_rows_motifs.tex``: booktabs body rows of the main operating-characteristics table.

Conventions: rates are printed in percent with one decimal; Clopper-Pearson (or, for rates pooled over the
triangles of each dataset, Korn-Graubard) 95% limits are the ``lo`` and ``hi`` columns of the tables.  Tests of
an excess of triangles are read one-sided (``side == 'upper'``); the Monte Carlo tests of the copula nulls and of
M are read two-sided, as the method list specifies them.
"""
from __future__ import annotations

import math
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.sim.motifs import design

REPO = Path(__file__).resolve().parents[3]
TABLES = REPO / "data" / "sagmb" / "tables"
PAPER = REPO / "paper" / "sagmb"
FIGURES = PAPER / "figures"
TABDIR = PAPER / "tables"
P = common.PRESPECIFIED
ALPHA = float(P["shared"]["alpha"])
DELTA = math.log(float(re.fullmatch(r"log\(([0-9.]+)\)", P["shared"]["margins"]["motifs_delta_log_ratio"]).group(1)))


# ------------------------------------------------------------------------------------------------------------
# Reading
# ------------------------------------------------------------------------------------------------------------
def read(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"sim_motifs_{name}.csv")


SP = read("size_power")
LAB = read("labels")
BIAS = read("bias")
CLO = read("closure")
PROV = read("provenance")
DIAG = read("diagnostics")
PSI = read("psi")
OUT = read("switch_outcomes")


def one(df: pd.DataFrame, what: str) -> pd.Series:
    if len(df) != 1:
        raise ValueError(f"{what}: {len(df)} rows")
    return df.iloc[0]


def sp(arm: str, cell: str, unit: str, side: str = "upper") -> pd.Series:
    d = SP[(SP.quantity == "rejection_rate") & (SP.arm == arm) & (SP.cell == cell) & (SP.unit == unit)
           & (SP.side == side)]
    return one(d, f"size_power {arm} {cell} {unit} {side}")


def lab(cell: str, unit: str, label: str, quantity: str = "label_rate") -> pd.Series:
    d = LAB[(LAB.quantity == quantity) & (LAB.cell == cell) & (LAB.unit == unit) & (LAB.label == label)]
    return one(d, f"labels {cell} {unit} {label}")


def cov(cell: str, unit: str = "primary.s1.kap100.theta_cal", df_form: str = "kish") -> pd.Series:
    d = LAB[(LAB.quantity == "coverage") & (LAB.cell == cell) & (LAB.unit == unit) & (LAB.df_form == df_form)
            & (LAB.subset == "all")]
    return one(d, f"coverage {cell} {unit} {df_form}")


def clo(arm: str, cell: str, quantity: str, given: str | None = None, prov: str | None = None,
        group: str | None = None) -> pd.Series:
    d = CLO[(CLO.arm == arm) & (CLO.cell == cell) & (CLO.quantity == quantity)]
    if given is not None:
        d = d[d.given == given]
    if prov is not None:
        d = d[d.prov_class == prov]
    if group is not None:
        d = d[d.group == group]
    return one(d, f"closure {arm} {cell} {quantity} {given} {prov} {group}")


def prov(arm: str, cell: str, cls: str) -> pd.Series:
    d = PROV[(PROV.arm == arm) & (PROV.cell == cell) & (PROV.prov_class == cls) & (PROV.shares_program == "any")]
    return one(d, f"provenance {arm} {cell} {cls}")


def bias(cell: str, statistic: str, member: str = "primary", score: str = "s1", kappa: float = 10.0) -> pd.Series:
    d = BIAS[(BIAS.arm == "A") & (BIAS.cell == cell) & (BIAS.quantity == "estimator_error") & (BIAS.member == member)
             & (BIAS.score == score) & (BIAS.kappa == kappa) & (BIAS.statistic == statistic) & BIAS.k.isna()]
    return one(d, f"bias {cell} {statistic}")


def diag(arm: str, cell: str, quantity: str, item: str | None = None) -> pd.Series:
    d = DIAG[(DIAG.arm == arm) & (DIAG.cell == cell) & (DIAG.quantity == quantity)]
    if item is not None:
        d = d[d.item == item]
    return one(d, f"diagnostics {arm} {cell} {quantity} {item}")


def outcome(entry: int, clause: str, candidate: str | None = None, extra: dict | None = None) -> pd.Series:
    d = OUT[(OUT.entry == entry) & (OUT.clause == clause)]
    if candidate is not None:
        d = d[d.candidate == candidate]
    for k, v in (extra or {}).items():
        d = d[d[k] == v]
    return one(d, f"outcome {entry} {clause} {candidate} {extra}")


# ------------------------------------------------------------------------------------------------------------
# Formatting
# ------------------------------------------------------------------------------------------------------------
def fint(x) -> str:
    """An integer with the thousands separator of numbers.tex (1{,}940)."""
    n = int(round(float(x)))
    s = f"{abs(n):,}".replace(",", "{,}")
    return ("-" if n < 0 else "") + s


def _half_up(v: float, digits: int) -> str:
    """``v`` rounded half up (away from zero) at ``digits`` decimals, from its shortest decimal representation."""
    q = Decimal(1).scaleb(-digits)
    d = Decimal(repr(float(v))).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = abs(d)
    return f"{d:.{digits}f}"


def fpct(x, digits: int = 1) -> str:
    return _half_up(100.0 * float(x), digits)


def fdec(x, digits: int = 2) -> str:
    s = _half_up(float(x), digits)
    return f"\\ensuremath{{{s}}}" if s.startswith("-") else s


def fnum(x, digits: int = 2) -> str:
    """A signed decimal for use inside math or text (minus as a text minus)."""
    return fdec(x, digits)


MACROS: list[tuple[str, str, str]] = []


def macro(name: str, value: str, source: str) -> str:
    if not re.fullmatch(r"Motif[A-Za-z]+", name):
        raise ValueError(f"bad macro name {name}")
    if any(m[0] == name for m in MACROS):
        raise ValueError(f"duplicate macro {name}")
    MACROS.append((name, value, source))
    return value


def rate_macros(stem: str, row: pd.Series, source: str, digits: int = 1, limits: bool = True,
                count: bool = False) -> None:
    """``stem`` = rate in percent; ``stem Lo``/``Hi`` = its 95% limits; ``stem X``/``N`` = the counts."""
    macro(stem, fpct(row["rate"], digits), f"{source} | column rate (x 100)")
    if limits:
        macro(stem + "Lo", fpct(row["lo"], digits), f"{source} | column lo (x 100)")
        macro(stem + "Hi", fpct(row["hi"], digits), f"{source} | column hi (x 100)")
    if count:
        macro(stem + "X", fint(row["x"]), f"{source} | column x")
        macro(stem + "N", fint(row["n"]), f"{source} | column n")


# ------------------------------------------------------------------------------------------------------------
# Design constants
# ------------------------------------------------------------------------------------------------------------
CELLS = {(c.arm, c.name): c for c in design.cells()}
SMALL = [("M", f"k{k:02d}_none") for k in (0, 3, 8)]
GAUSS_NONE = [("O1", f"k{k:02d}_none") for k in (0, 3, 8)]
WORDS = {0: "zero", 3: "three", 8: "eight", 9: "nine", 29: "twentynine"}
NAMEK = {0: "Zero", 3: "Three", 8: "Eight"}


def design_macros() -> None:
    rows = DIAG[DIAG.quantity == "n_const"]
    total = int(rows.R.sum())
    if total != sum(design.N_DATASETS.values()):
        raise ValueError("dataset count of the diagnostics differs from the design")
    src = "sim_motifs_diagnostics.csv | quantity == 'n_const' (one row per design cell)"
    macro("MotifDatasets", fint(total), f"{src} | column R | sum")
    macro("MotifDesignCells", fint(len(rows)), f"{src} | rows | count")
    for arm, stem in (("M", "MotifSmallCountR"), ("O1", "MotifGaussR"), ("A", "MotifLargeR"), ("PSI", "MotifPsiR"),
                      ("CLO", "MotifCloR")):
        macro(stem, fint(rows[rows.arm == arm].R.sum()), f"{src} and arm == '{arm}' | column R | sum")
    m0, a1 = CELLS[("M", "k00_none")], CELLS[("A", "A1")]
    srcd = "PRESPECIFIED sim.motifs_tier1 via sagmb.sim.motifs.design.cells()"
    macro("MotifSmallN", fint(m0.n), f"{srcd} | arm M | n (cells)")
    macro("MotifSmallTF", fint(m0.n_tf), f"{srcd} | arm M | |T|")
    macro("MotifSmallTarget", fint(m0.n_target), f"{srcd} | arm M | |H|")
    macro("MotifSmallNullR", fint(CELLS[("M", "k03_none")].R), f"{srcd} | arm M null cells | R")
    macro("MotifSmallKThree", fint(CELLS[("M", "k03_none")].k0), f"{srcd} | arm M, cells k03 | k0 (programs)")
    macro("MotifSmallKEight", fint(CELLS[("M", "k08_none")].k0), f"{srcd} | arm M, cells k08 | k0 (programs)")
    macro("MotifGaussCellR", fint(CELLS[("O1", "k03_none")].R), f"{srcd} | arm O1 | R per cell")
    macro("MotifSmallAltR", fint(CELLS[("M", "k03_phi100")].R), f"{srcd} | arm M alternative cells | R")
    macro("MotifLargeN", fint(a1.n), f"{srcd} | arm A | n (cells)")
    macro("MotifLargeTF", fint(a1.n_tf), f"{srcd} | arm A | |T|")
    macro("MotifLargeTarget", fint(a1.n_target), f"{srcd} | arm A | |H|")
    macro("MotifLargeStates", fint(a1.n_types), f"{srcd} | arm A | cell states")
    macro("MotifLargeKZero", fint(a1.k0), f"{srcd} | cell A1 | k0 (programs)")
    macro("MotifLargeKZeroExtra", fint(CELLS[("A", "A2")].k0), f"{srcd} | cell A2 | k0 (programs)")
    macro("MotifLargeUnlabeled", fint(CELLS[("A", "A2")].k_extra), f"{srcd} | cell A2 | unlabeled programs")
    for cell, stem in (("A1", "MotifAOneR"), ("A2", "MotifATwoR"), ("A3", "MotifAThreeR"), ("A4", "MotifAFourR")):
        macro(stem, fint(CELLS[("A", cell)].R), f"{srcd} | cell {cell} | R")
    macro("MotifSmallCloR", fint(CELLS[("CLO", "phi100")].R), f"{srcd} | arm CLO | R per cell")
    inp = read("inputs")
    macro("MotifLargeDonors", fint(inp[inp.quantity == "arm_a_count"].donor.nunique()),
          "sim_motifs_inputs.csv | quantity == 'arm_a_count' | column donor | distinct values")
    macro("MotifHubShare", fpct(one(inp[inp.quantity == "s_hub"], "s_hub")["value"], 1),
          "sim_motifs_inputs.csv | quantity == 's_hub' | column value (x 100)")
    macro("MotifKappa", fint(design.KAPPA_PRIMARY), "sagmb.sim.motifs.design.KAPPA_PRIMARY (PRESPECIFIED motifs.budget)")
    macro("MotifLargeK", fint(math.floor(design.KAPPA_PRIMARY * a1.n_tf + 0.5)),
          "= floor(kappa |T| + 1/2) at kappa = 10 and |T| of arm A (PRESPECIFIED motifs.budget)")
    ratio = re.fullmatch(r"log\(([0-9.]+)\)", P["shared"]["margins"]["motifs_delta_log_ratio"]).group(1)
    macro("MotifMarginRatio", ratio, "PRESPECIFIED shared.margins.motifs_delta_log_ratio | the ratio inside log()")
    macro("MotifMarginLog", f"{math.log(float(ratio)):.3f}", "= log of MotifMarginRatio")
    macro("MotifAlphaPct", fint(100 * float(P["shared"]["alpha"])), "PRESPECIFIED shared.alpha (x 100)")
    macro("MotifConfPct", fint(100 * (1 - float(P["shared"]["alpha"]))), "= 100 (1 - PRESPECIFIED shared.alpha): "
          "the level of the Monte Carlo intervals of shared.mc_interval and of the jackknife interval")
    macro("MotifNominalExcessPct", f"{100 * float(P['shared']['alpha']) / 2:.1f}",
          "= PRESPECIFIED shared.alpha / 2 (x 100): one tail of the 95% interval")
    macro("MotifExcessBoundPct", fint(100 * 4 * float(P["shared"]["alpha"]) / 2),
          "PRESPECIFIED motifs.label_oc_rule: pass bound 0.10 = four times the nominal 0.025 (x 100)")
    macro("MotifBGraph", fint(design.B_GRAPH), "sagmb.sim.motifs.design.B_GRAPH (PRESPECIFIED motifs.graph_nulls)")
    macro("MotifBNfour", fint(design.B_N4), "sagmb.sim.motifs.design.B_N4 (PRESPECIFIED sim.motifs_methods)")
    macro("MotifBFold", fint(design.B_FOLD), "sagmb.sim.motifs.design.B_FOLD (PRESPECIFIED sim.motifs_methods)")
    macro("MotifBDeg", fint(design.B_DEG), "sagmb.sim.motifs.design.B_DEG (PRESPECIFIED motifs.n4 (5))")
    dk = diag("A", "A1", "d_kish")["mean"]
    macro("MotifDKish", f"{dk:.2f}", "sim_motifs_diagnostics.csv | arm A, cell A1, quantity d_kish | column mean")
    macro("MotifDf", fint(math.floor(dk) - 1), "= floor(D_Kish) - 1 (PRESPECIFIED motifs.jackknife)")
    macro("MotifPseudoGroups", fint(design.CLOSURE_GROUPS), "sagmb.sim.motifs.design.CLOSURE_GROUPS")
    macro("MotifPseudoDf", fint(design.CLOSURE_GROUPS - 1), "= pseudo-donor groups - 1")
    macro("MotifTruthBigN", fint(design.TRUTH_BIG_N["A"]), "sagmb.sim.motifs.design.TRUTH_BIG_N['A']")
    macro("MotifTruthGen", fint(design.TRUTH_GEN["A"]), "sagmb.sim.motifs.design.TRUTH_GEN['A']")


# ------------------------------------------------------------------------------------------------------------
# Results
# ------------------------------------------------------------------------------------------------------------
TRI = {"n1": "s1.kap100.n1.tri.b199", "n1b": "s1.kap100.n1b.tri.b199", "n3": "s1.kap100.n3.tri.b199",
       "n3b": "s1.kap100.n3b.tri.b199"}
UNIT_PLAIN, UNIT_CAL, UNIT_M = "s1.kstar.kap100.theta", "s1.kstar.kap100.theta_cal", "s1.kstar.kap100.theta_m"
PRIM_CAL, PRIM_PLAIN = "primary.s1.kap100.theta_cal", "primary.s1.kap100.theta"


def graph_null_macros() -> None:
    s = "sim_motifs_size_power.csv | quantity rejection_rate, side upper"
    for k in (0, 3, 8):
        r = sp("M", f"k{k:02d}_none", TRI["n3b"])
        macro(f"MotifRwBlockSmall{NAMEK[k]}", fpct(r.rate), f"{s}, arm M, cell k{k:02d}_none, unit {TRI['n3b']} | rate")
        r = sp("M", f"k{k:02d}_none", TRI["n1"])
        macro(f"MotifRwLegacySmall{NAMEK[k]}", fpct(r.rate), f"{s}, arm M, cell k{k:02d}_none, unit {TRI['n1']} | rate")
    r = sp("A", "A1", TRI["n3b"])
    rate_macros("MotifRwBlockLargeNine", r, f"{s}, cell A1, unit {TRI['n3b']}", count=True)
    r = sp("A", "A2", TRI["n3b"])
    macro("MotifRwBlockLargeTwentynine", fpct(r.rate), f"{s}, cell A2, unit {TRI['n3b']} | rate")
    macro("MotifRwBlockLargeTwentynineX", fint(r.x), f"{s}, cell A2, unit {TRI['n3b']} | column x")
    macro("MotifRwBlockLargeTwentynineN", fint(r.R), f"{s}, cell A2, unit {TRI['n3b']} | column R")
    # N1: scenarios without regulation (counts) in which the projected null graphs hold more triangles than the data
    none_cells = list(SMALL) + [("A", "A1"), ("A", "A2")]
    more = [sp(a, c, TRI["n1"]) for a, c in none_cells]
    macro("MotifLegacyMoreTriX", fint(sum(r.null_mean > r.obs_mean for r in more)),
          f"{s}, unit {TRI['n1']}, arm M cells k00/k03/k08_none and cells A1, A2 | rows with column null_mean > "
          "column obs_mean | count")
    macro("MotifLegacyMoreTriN", fint(len(more)), f"{s}, unit {TRI['n1']}, arm M cells k00/k03/k08_none and cells "
          "A1, A2 | rows | count")
    macro("MotifRwLegacyLargeNine", fpct(sp("A", "A1", TRI["n1"]).rate), f"{s}, cell A1, unit {TRI['n1']} | rate")
    macro("MotifRwLegacyLargeTwentynine", fpct(sp("A", "A2", TRI["n1"]).rate),
          f"{s}, cell A2, unit {TRI['n1']} | rate")
    # regulation at chance level (phi = 0) and planted, count data: block-preserving null
    reg = [(a, c) for (a, c), cl in CELLS.items() if a in ("M", "A", "PSI") and cl.regulation == "phi"]
    vals = [sp(a, c, TRI["n3b"]).rate for a, c in reg]
    macro("MotifRwBlockRegMin", fpct(min(vals)), f"{s}, arms M, PSI, A, every cell with regulation, unit "
          f"{TRI['n3b']} | rate | minimum over {len(vals)} cells")
    vals = [sp("M", f"k{k:02d}_phi000", TRI["n1"]).rate for k in (0, 3, 8)]
    macro("MotifRwLegacyChanceMin", fpct(min(vals)), f"{s}, arm M, cells k00/k03/k08_phi000, unit {TRI['n1']} | "
          "rate | minimum")
    macro("MotifRwLegacyChanceMax", fpct(max(vals)), f"{s}, arm M, cells k00/k03/k08_phi000, unit {TRI['n1']} | "
          "rate | maximum")
    macro("MotifRwLegacyChanceLarge", fpct(sp("A", "A3", TRI["n1"]).rate), f"{s}, cell A3, unit {TRI['n1']} | rate")
    # observed and null mean triangles, large design without regulation
    r = sp("A", "A1", TRI["n3b"])
    macro("MotifAOneTriObs", fint(r.obs_mean), f"{s}, cell A1, unit {TRI['n3b']} | column obs_mean")
    macro("MotifAOneTriBlockNull", fint(r.null_mean), f"{s}, cell A1, unit {TRI['n3b']} | column null_mean")
    # the TF-TF dyad count under the directed swap: every cell of the main part
    cells = [(a, c) for (a, c) in CELLS if a in ("M", "PSI", "A")]
    vals = [sp(a, c, "s1.kap100.n1.m.b199").rate for a, c in cells]
    macro("MotifDyadLegacyMin", fpct(min(vals)), "sim_motifs_size_power.csv | rejection_rate, side upper, unit "
          f"s1.kap100.n1.m.b199, arms M, PSI, A ({len(vals)} cells) | rate | minimum")
    # Gaussian arm without regulation
    vals = [sp("O1", c, TRI["n3b"]).rate for c in ("k03_none", "k08_none")]
    macro("MotifGaussRwProgMin", fpct(min(vals)), f"{s}, arm O1, cells k03_none and k08_none, unit {TRI['n3b']} | "
          "rate | minimum")
    vals = [sp("O1", "k00_none", TRI[n]).rate for n in TRI]
    macro("MotifGaussRwNothingMin", fpct(min(vals)), f"{s}, arm O1, cell k00_none, units of N1, N1b, N3, N3b | "
          "rate | minimum")
    macro("MotifGaussRwNothingMax", fpct(max(vals)), f"{s}, arm O1, cell k00_none, units of N1, N1b, N3, N3b | "
          "rate | maximum")
    macro("MotifGaussRwBlockNothing", fpct(sp("O1", "k00_none", TRI["n3b"]).rate),
          f"{s}, arm O1, cell k00_none, unit {TRI['n3b']} | rate")


def copula_macros() -> None:
    s = "sim_motifs_labels.csv | quantity label_rate"
    r = lab("A1", PRIM_PLAIN, "excess")
    macro("MotifAOneExcessPlainX", fint(r.x), f"{s}, cell A1, unit {PRIM_PLAIN}, label excess | column x")
    macro("MotifAOneExcessPlain", fpct(r.rate), f"{s}, cell A1, unit {PRIM_PLAIN}, label excess | rate")
    r = lab("A1", PRIM_CAL, "excess")
    macro("MotifAOneExcessCalX", fint(r.x), f"{s}, cell A1, unit {PRIM_CAL}, label excess | column x")
    rate_macros("MotifAOneExcessCal", r, f"{s}, cell A1, unit {PRIM_CAL}, label excess")
    r = lab("A1", PRIM_CAL, "inconclusive")
    macro("MotifAOneInconclusiveCalX", fint(r.x), f"{s}, cell A1, unit {PRIM_CAL}, label inconclusive | column x")
    # 'explained' never reached without regulation (A1 and A2, calibrated statistic)
    xs = [lab(c, PRIM_CAL, "explained") for c in ("A1", "A2")]
    macro("MotifExplainedNoneX", fint(sum(r.x for r in xs)), f"{s}, cells A1 and A2, unit {PRIM_CAL}, label "
          "explained | column x | sum")
    macro("MotifExplainedNoneN", fint(sum(r.n for r in xs)), f"{s}, cells A1 and A2, unit {PRIM_CAL}, label "
          "explained | column n | sum")
    xs = [lab(c, PRIM_CAL, "explained") for c in ("A1", "A2", "A3", "A4")]
    macro("MotifExplainedAllX", fint(sum(r.x for r in xs)), f"{s}, cells A1-A4, unit {PRIM_CAL}, label explained | "
          "column x | sum")
    macro("MotifExplainedAllN", fint(sum(r.n for r in xs)), f"{s}, cells A1-A4, unit {PRIM_CAL}, label explained | "
          "column n | sum")
    macro("MotifATwoInconclusiveX", fint(lab("A2", PRIM_CAL, "inconclusive").x),
          f"{s}, cell A2, unit {PRIM_CAL}, label inconclusive | column x")
    # 'deficit', the true label of the calibrated estimand without regulation, never reached (A1 and A2)
    for c in ("A1", "A2"):
        tl = LAB[(LAB.quantity == "true_label") & (LAB.cell == c) & (LAB.unit == PRIM_CAL) & (LAB.x > 0)]
        if one(tl, f"true label {c}").true_label != "deficit (null misfit)":
            raise ValueError(f"the true calibrated label of {c} is not 'deficit'")
    xs = [lab(c, PRIM_CAL, "deficit (null misfit)") for c in ("A1", "A2")]
    macro("MotifDeficitNoneX", fint(sum(r.x for r in xs)), f"{s}, cells A1 and A2, unit {PRIM_CAL}, label "
          "deficit (null misfit) | column x | sum (true label of both cells: deficit, quantity true_label)")
    macro("MotifDeficitNoneN", fint(sum(r.n for r in xs)), f"{s}, cells A1 and A2, unit {PRIM_CAL}, label "
          "deficit (null misfit) | column n | sum")
    # power of the label: 'excess' with regulation (truth above the margin)
    for cell, stem in (("A3", "MotifAThreeExcessCalX"), ("A4", "MotifAFourExcessCalX")):
        macro(stem, fint(lab(cell, PRIM_CAL, "excess").x), f"{s}, cell {cell}, unit {PRIM_CAL}, label excess | x")
    for cell, stem in (("A3", "MotifAThreeDeficitPlainX"), ("A4", "MotifAFourDeficitPlainX")):
        macro(stem, fint(lab(cell, PRIM_PLAIN, "deficit (null misfit)").x),
              f"{s}, cell {cell}, unit {PRIM_PLAIN}, label deficit (null misfit) | x")
    # truths and bias (estimates against theta_true(k*))
    sb = "sim_motifs_bias.csv | arm A, quantity estimator_error, member primary, score s1, kappa 10, k empty"
    b = bias("A1", "theta_cal")
    macro("MotifAOneTruthCal", fnum(b.truth), f"{sb}, cell A1, statistic theta_cal | column truth")
    macro("MotifAOneMeanCal", fnum(b.estimate_mean), f"{sb}, cell A1, statistic theta_cal | column estimate_mean")
    macro("MotifAOneBiasCal", fnum(b.bias), f"{sb}, cell A1, statistic theta_cal | column bias")
    b = bias("A1", "theta")
    macro("MotifAOneTruthPlain", fnum(b.truth), f"{sb}, cell A1, statistic theta | column truth")
    macro("MotifATwoTruthCal", fnum(bias("A2", "theta_cal").truth), f"{sb}, cell A2, statistic theta_cal | "
          "column truth")
    for cell, stem in (("A3", "MotifAThreeTruthCal"), ("A4", "MotifAFourTruthCal")):
        macro(stem, fnum(bias(cell, "theta_cal").truth), f"{sb}, cell {cell}, statistic theta_cal | column truth")
    # coverage of the calibrated statistic (the flag counts every arm-A dataset)
    sc = "sim_motifs_labels.csv | quantity coverage, unit primary.s1.kap100.theta_cal, df_form kish, subset all"
    r = cov("A1+A2+A3+A4")
    macro("MotifCoverageX", fint(r.x_rule), f"{sc}, cell A1+A2+A3+A4 | column x_rule")
    macro("MotifCoverageN", fint(r.n_rule), f"{sc}, cell A1+A2+A3+A4 | column n_rule")
    macro("MotifCoverage", fpct(r.rate_rule), f"{sc}, cell A1+A2+A3+A4 | column rate_rule (x 100)")
    macro("MotifCoverageLo", fpct(r.lo_rule), f"{sc}, cell A1+A2+A3+A4 | column lo_rule (x 100)")
    macro("MotifCoverageHi", fpct(r.hi_rule), f"{sc}, cell A1+A2+A3+A4 | column hi_rule (x 100)")
    r = cov("A1")
    macro("MotifCoverageAOneX", fint(r.x_rule), f"{sc}, cell A1 | column x_rule")
    others = [cov(c) for c in ("A2", "A3", "A4")]
    macro("MotifCoverageOthersX", fint(sum(o.x_rule for o in others)), f"{sc}, cells A2, A3, A4 | x_rule | sum")
    macro("MotifCoverageOthersN", fint(sum(o.n_rule for o in others)), f"{sc}, cells A2, A3, A4 | n_rule | sum")
    r = cov("A1+A2+A3+A4", df_form="d1")
    macro("MotifCoverageDOne", fpct(r.rate_rule), "sim_motifs_labels.csv | quantity coverage, unit "
          "primary.s1.kap100.theta_cal, df_form d1, subset all, cell A1+A2+A3+A4 | rate_rule (x 100)")
    r = cov("A1+A2+A3+A4", unit=PRIM_PLAIN)
    macro("MotifCoveragePlain", fpct(r.rate_rule), "sim_motifs_labels.csv | quantity coverage, unit "
          "primary.s1.kap100.theta, df_form kish, subset all, cell A1+A2+A3+A4 | rate_rule (x 100)")
    # Monte Carlo tests on the copula null (two-sided, as specified), the null that the label does not use
    s2 = "sim_motifs_size_power.csv | quantity rejection_rate, side two-sided"
    r = sp("A", "A1", UNIT_CAL, "two-sided")
    macro("MotifAOneMcCal", fpct(r.rate), f"{s2}, cell A1, unit {UNIT_CAL} | rate")
    for k in (0, 3, 8):
        r = sp("M", f"k{k:02d}_none", UNIT_CAL, "two-sided")
        macro(f"MotifMcCalSmall{NAMEK[k]}", fpct(r.rate), f"{s2}, arm M, cell k{k:02d}_none, unit {UNIT_CAL} | rate")
    r = sp("A", "A1", UNIT_PLAIN, "two-sided")
    macro("MotifAOneNullTriPlain", fint(r.null_mean), f"{s2}, cell A1, unit {UNIT_PLAIN} | column null_mean")
    # Gaussian arm without regulation: the copula null, both statistics, two-sided
    vals = [sp("O1", c, u, "two-sided").rate for c in ("k00_none", "k03_none", "k08_none") for u in (UNIT_PLAIN,
                                                                                                  UNIT_CAL)]
    macro("MotifGaussCopMin", fpct(min(vals)), f"{s2}, arm O1, cells k00/k03/k08_none, units {UNIT_PLAIN} and "
          f"{UNIT_CAL} | rate | minimum")
    macro("MotifGaussCopMax", fpct(max(vals)), f"{s2}, arm O1, cells k00/k03/k08_none, units {UNIT_PLAIN} and "
          f"{UNIT_CAL} | rate | maximum")
    # the null with regulation (N4+R): calibration target and test
    sd = "sim_motifs_diagnostics.csv | quantity n4r_target_outside_pilots, item n4r:n4r"
    d = DIAG[(DIAG.quantity == "n4r_target_outside_pilots") & (DIAG.item == "n4r:n4r")]
    main = d[d.arm.isin(["M", "A"])]
    macro("MotifRegNullOutX", fint(main.x.sum()), f"{sd}, arms M and A | column x | sum")
    macro("MotifRegNullOutN", fint(main.n.sum()), f"{sd}, arms M and A | column n | sum")
    g = d[d.arm == "O1"]
    macro("MotifRegNullOutGaussX", fint(g.x.sum()), f"{sd}, arm O1 | column x | sum")
    macro("MotifRegNullOutGaussN", fint(g.n.sum()), f"{sd}, arm O1 | column n | sum")
    for k in (0, 3, 8):
        macro(f"MotifRegNullSmall{NAMEK[k]}", fpct(sp("M", f"k{k:02d}_none", "n4r", "two-sided").rate),
              f"{s2}, arm M, cell k{k:02d}_none, unit n4r | rate")
    r = sp("A", "A3", "n4r", "two-sided")
    macro("MotifRegNullAThreeX", fint(r.x), f"{s2}, cell A3, unit n4r | column x")
    # within-block score and the k member (descriptive)
    macro("MotifSTwoDecisiveX", fint(lab("A1", "primary.s2.kap100.theta_cal", "decisive").x_rule),
          "sim_motifs_labels.csv | label_rate, cell A1, unit primary.s2.kap100.theta_cal, label decisive | x_rule")
    macro("MotifSTwoR", fint(lab("A1", "primary.s2.kap100.theta_cal", "decisive").n_rule),
          "sim_motifs_labels.csv | label_rate, cell A1, unit primary.s2.kap100.theta_cal, label decisive | n_rule")
    # mutual regulation (arm PSI): theta_M test against its paired cell
    r = one(PSI[(PSI.quantity == "rejection") & (PSI["first"] == "n4:s1.kstar.kap100.theta_m")
                & (PSI.side == "two-sided")], "psi theta_m")
    macro("MotifPsiMutual", fint(one(PSI[PSI.quantity == "n_mutual"], "n_mutual")["mean"]),
          "sim_motifs_psi.csv | quantity n_mutual | column mean")
    macro("MotifPsiRejMutual", fpct(r.rate_first), "sim_motifs_psi.csv | quantity rejection, first "
          "n4:s1.kstar.kap100.theta_m, side two-sided | column rate_first (x 100)")
    macro("MotifPsiRejPaired", fpct(r.rate_second), "sim_motifs_psi.csv | quantity rejection, first "
          "n4:s1.kstar.kap100.theta_m, side two-sided | column rate_second (x 100)")
    # planting reached
    s3 = "sim_motifs_diagnostics.csv | arm M, cell k03_phi100"
    macro("MotifPlantShortX", fint(diag("M", "k03_phi100", "phi_short").x), f"{s3}, quantity phi_short | column x")
    macro("MotifPlantShortN", fint(diag("M", "k03_phi100", "phi_short").n), f"{s3}, quantity phi_short | column n")
    macro("MotifPlantReached", fdec(diag("M", "k03_phi100", "phi_hat")["mean"], 2),
          f"{s3}, quantity phi_hat | column mean")
    # k* in arm A
    ks = DIAG[(DIAG.arm == "A") & (DIAG.quantity == "k_star")]
    if ks["item"].nunique() != 1:
        raise ValueError("k* varies in arm A")
    macro("MotifAKStar", fint(float(ks["item"].iloc[0])), "sim_motifs_diagnostics.csv | arm A, quantity k_star | "
          "column item (one value in every dataset)")


def closure_macros() -> None:
    s = "sim_motifs_closure.csv | quantity test_size, given all"
    vals = [clo("M", f"k{k:02d}_none", "test_size", "all").rate for k in (0, 3, 8)]
    macro("MotifSingleSmallNoneMin", fpct(min(vals), 0), f"{s}, arm M, cells k00/k03/k08_none | rate | minimum")
    macro("MotifSingleSmallNoneMax", fpct(max(vals), 0), f"{s}, arm M, cells k00/k03/k08_none | rate | maximum")
    macro("MotifSingleAOne", fpct(clo("A", "A1", "test_size", "all").rate), f"{s}, cell A1 | rate")
    macro("MotifSingleATwo", fpct(clo("A", "A2", "test_size", "all").rate), f"{s}, cell A2 | rate")
    reg = [(a, c) for (a, c), cl in CELLS.items() if a in ("M", "A") and cl.regulation == "phi"]
    vals = [clo(a, c, "test_size", "all").rate for a, c in reg]
    macro("MotifSingleRegMin", fpct(min(vals), 0), f"{s}, arms M and A, cells with regulation | rate | minimum")
    macro("MotifSingleRegMax", fpct(max(vals), 0), f"{s}, arms M and A, cells with regulation | rate | maximum")
    sa = "sim_motifs_closure.csv | quantity arm_size"
    rM = one(CLO[(CLO.quantity == "arm_size") & (CLO.pool == "M")], "arm size M")
    rate_macros("MotifClosureSizeM", rM, f"{sa}, pool M (cells k00/k03/k08_phi000)")
    macro("MotifClosureSizeMDatasets", fint(rM.datasets), f"{sa}, pool M | column datasets")
    rA = one(CLO[(CLO.quantity == "arm_size") & (CLO.pool == "A")], "arm size A")
    rate_macros("MotifClosureSizeA", rA, f"{sa}, pool A (cells A1 and A3)")
    macro("MotifClosureSizeADatasets", fint(rA.datasets), f"{sa}, pool A | column datasets")
    macro("MotifClosureFisherA", fpct(rA.fisher_rate), f"{sa}, pool A | column fisher_rate (x 100)")
    rC = one(CLO[(CLO.quantity == "arm_size") & (CLO.pool == "CLO")], "arm size CLO")
    rate_macros("MotifClosureSizeClo", rC, f"{sa}, pool CLO (both cells)")
    rP = one(CLO[(CLO.quantity == "arm_power")], "arm power")
    rate_macros("MotifClosurePower", rP, "sim_motifs_closure.csv | quantity arm_power (cells k00/k03/k08_phi100)")
    macro("MotifClosurePowerX", fint(rP.x), "sim_motifs_closure.csv | quantity arm_power | column x")
    macro("MotifClosurePowerN", fint(rP.n_tests), "sim_motifs_closure.csv | quantity arm_power | column n_tests")
    st = "sim_motifs_closure.csv | quantity triangle_size, prov_class all"
    macro("MotifTriSizeAOne", fpct(clo("A", "A1", "triangle_size", prov="all").rate), f"{st}, cell A1 | rate")
    macro("MotifTriSizeAThree", fpct(clo("A", "A3", "triangle_size", prov="all").rate), f"{st}, cell A3 | rate")
    # the cells inside the two pools of arm_size
    rA1, rA3 = clo("A", "A1", "triangle_size", prov="all"), clo("A", "A3", "triangle_size", prov="all")
    if int(rA1.n_tests + rA3.n_tests) != int(rA.n_tests):
        raise ValueError("pool A is not A1 + A3")
    macro("MotifClosurePoolAOneShare", fpct(rA1.n_tests / rA.n_tests),
          f"{st}, cell A1 | column n_tests / column n_tests of quantity arm_size, pool A (x 100)")
    rate_macros("MotifTriSizeChanceZero", clo("M", "k00_phi000", "triangle_size", prov="all"),
                f"{st}, arm M, cell k00_phi000")
    macro("MotifTriSizeChanceEight", fpct(clo("M", "k08_phi000", "triangle_size", prov="all").rate),
          f"{st}, arm M, cell k08_phi000 | rate")
    for k in (0, 3, 8):
        macro(f"MotifTriSizeSmallNone{NAMEK[k]}", fpct(clo("M", f"k{k:02d}_none", "triangle_size", prov="all").rate),
              f"{st}, arm M, cell k{k:02d}_none | rate")
    r3 = clo("M", "k03_none", "triangle_size", prov="all")
    macro("MotifTriSizeSmallNoneThreeLo", fpct(r3.lo), f"{st}, arm M, cell k03_none | column lo (x 100)")
    macro("MotifTriSizeSmallNoneThreeHi", fpct(r3.hi), f"{st}, arm M, cell k03_none | column hi (x 100)")
    vals = [clo("M", f"k00_phi{p}", "triangle_size", prov="all").rate for p in ("000", "025", "050", "100")]
    macro("MotifTriSizeRegZeroMin", fpct(min(vals)), f"{st}, arm M, cells k00_phi* | rate | minimum")
    macro("MotifTriSizeRegZeroMax", fpct(max(vals)), f"{st}, arm M, cells k00_phi* | rate | maximum")
    sp_ = "sim_motifs_closure.csv | quantity triangle_power"
    for cell, stem in (("A3", "MotifPowerAThree"), ("A4", "MotifPowerAFour")):
        r = clo("A", cell, "triangle_power")
        macro(stem + "X", fint(r.x), f"{sp_}, cell {cell} | column x")
        macro(stem + "N", fint(r.n_tests), f"{sp_}, cell {cell} | column n_tests")
    vals = [clo("CLO", c, "triangle_power").rate for c in ("phi000", "phi100")]
    macro("MotifPowerCloMin", fpct(min(vals)), f"{sp_}, arm CLO, both cells | rate | minimum")
    macro("MotifPowerCloMax", fpct(max(vals)), f"{sp_}, arm CLO, both cells | rate | maximum")
    # without measurement error (arm O1): single tests without regulation, power with regulation at chance level
    vals = [clo("O1", c, "test_size", "all").rate for c in ("k03_none", "k08_none")]
    macro("MotifGaussSingleProgMin", fpct(min(vals)), f"{s}, arm O1, cells k03_none and k08_none | rate | minimum")
    macro("MotifGaussSingleProgMax", fpct(max(vals)), f"{s}, arm O1, cells k03_none and k08_none | rate | maximum")
    for k in (0, 3, 8):
        macro(f"MotifGaussPower{NAMEK[k]}", fpct(clo("O1", f"k{k:02d}_phi000", "triangle_power").rate, 0),
              f"{sp_}, arm O1, cell k{k:02d}_phi000 | rate")
    vals = [clo("O1", f"k{k:02d}_phi{p}", "test_size", "all").rate for k in (0, 3, 8) for p in ("000", "050")]
    macro("MotifGaussSingleRegMin", fpct(min(vals), 0), f"{s}, arm O1, cells with regulation | rate | minimum")
    macro("MotifGaussSingleRegMax", fpct(max(vals), 0), f"{s}, arm O1, cells with regulation | rate | maximum")
    r = clo("O1", "k00_none", "triangle_size", prov="all")
    macro("MotifGaussNothingTri", fint(r.n_tests / r.datasets),
          f"{st}, arm O1, cell k00_none | column n_tests / column datasets (triangles with a call per dataset)")
    macro("MotifGaussNothingSingle", fpct(clo("O1", "k00_none", "test_size", "all").rate, 1),
          f"{s}, arm O1, cell k00_none | rate")
    rate_macros("MotifGaussNothingTriSize", r, f"{st}, arm O1, cell k00_none")
    vals = [clo("O1", c, "triangle_size", prov="all").rate for c in ("k03_none", "k08_none")]
    macro("MotifGaussTriSizeProgMax", fpct(max(vals), 2), f"{st}, arm O1, cells k03_none and k08_none | rate | "
          "maximum (two decimals)")
    # provenance: true feed-forward share of the network's triangles
    sv = "sim_motifs_provenance.csv | shares_program any"
    reg_small = [("M", c) for (a, c), cl in CELLS.items() if a == "M" and cl.regulation == "phi"]
    vals = [prov(a, c, "ffl").share for a, c in reg_small]
    macro("MotifProvFflSmallMin", fpct(min(vals)), f"{sv}, arm M, cells with regulation, class ffl | share | min")
    macro("MotifProvFflSmallMax", fpct(max(vals)), f"{sv}, arm M, cells with regulation, class ffl | share | max")
    vals = [prov(a, c, "none").share for a, c in reg_small]
    macro("MotifProvNoneSmallMin", fpct(min(vals), 0), f"{sv}, arm M, cells with regulation, class none | share | min")
    macro("MotifProvNoneSmallMax", fpct(max(vals), 0), f"{sv}, arm M, cells with regulation, class none | share | max")
    vals = [prov("A", c, "ffl").share for c in ("A3", "A4")]
    macro("MotifProvFflLargeMin", fpct(min(vals), 2), f"{sv}, cells A3 and A4, class ffl | share | minimum")
    macro("MotifProvFflLargeMax", fpct(max(vals), 2), f"{sv}, cells A3 and A4, class ffl | share | maximum")
    vals = [prov("A", c, "none").share for c in ("A3", "A4")]
    macro("MotifProvNoneLargeMin", fpct(min(vals), 0), f"{sv}, cells A3 and A4, class none | share | minimum")
    macro("MotifProvNoneLargeMax", fpct(max(vals), 0), f"{sv}, cells A3 and A4, class none | share | maximum")
    vals = [prov("O1", c, "ffl").share for c in ("k00_phi000", "k03_phi000", "k08_phi000", "k00_phi050",
                                                 "k03_phi050", "k08_phi050")]
    macro("MotifProvFflGaussMin", fpct(min(vals)), f"{sv}, arm O1, cells with regulation, class ffl | share | min")
    macro("MotifProvFflGaussMax", fpct(max(vals)), f"{sv}, arm O1, cells with regulation, class ffl | share | max")


def rule_macros() -> None:
    s = "sim_motifs_switch_outcomes.csv"
    r = outcome(7, "entry")
    macro("MotifPrimaryOutcome", "the calibrated statistic" if r.value == "theta_cal" else "the plain statistic",
          f"{s} | entry 7, clause entry | column value (theta_cal: the calibrated statistic)")
    r = outcome(7, "candidate", "theta")
    macro("MotifPlainExcessLo", fpct(r.lower), f"{s} | entry 7, clause candidate, candidate theta | column lower")
    for prob, stem in ((0.025, "MotifOcNominal"), (0.0375, "MotifOcOneHalf")):
        d = OUT[(OUT.entry == 7) & (OUT.clause == "operating characteristic")
                & (OUT.decision == f"P(pass | false-'excess' rate {prob})")]
        macro(stem, fdec(one(d, stem)["operating_characteristic"], 3), f"{s} | entry 7, operating characteristic, decision "
              f"P(pass | false-'excess' rate {prob}) | column operating_characteristic")
    r = outcome(7, "coverage_flag")
    macro("MotifCoverageFlag", "flagged" if r.status == "flagged" else "not flagged",
          f"{s} | entry 7, clause coverage_flag | column status")
    r = outcome(8, "entry")
    macro("MotifSTwoOutcome", "keeps its label" if r.value == "label" else "enters through its ratio only",
          f"{s} | entry 8, clause entry | column value (label: keeps its label)")
    d = OUT[(OUT.entry == 8) & (OUT.clause == "operating characteristic")
            & (OUT.decision == "P('ratio_only' | decisive rate 0.10)")]
    macro("MotifSTwoOcTwice", fdec(one(d, "s2 oc")["operating_characteristic"], 3), f"{s} | entry 8, operating characteristic, "
          "decision P('ratio_only' | decisive rate 0.10) | column operating_characteristic")
    r = outcome(9, "entry")
    macro("MotifBFoldStart", fint(r.value), f"{s} | entry 9, clause entry | column value")
    for cand, stem in (("theta_cal", "MotifBFoldBoundCal"), ("theta", "MotifBFoldBoundPlain")):
        d = OUT[(OUT.entry == 9) & (OUT.clause == "candidate B") & (OUT.candidate == "100") & (OUT.statistic == cand)]
        macro(stem, fdec(one(d, stem)["upper"], 3), f"{s} | entry 9, clause candidate B, candidate 100, statistic "
              f"{cand} | column upper")
    macro("MotifBFoldTarget", f"{DELTA / 4:.3f}", "= delta / 4, delta = log of PRESPECIFIED "
          "shared.margins.motifs_delta_log_ratio (PRESPECIFIED motifs.b_fold_rule)")


# ------------------------------------------------------------------------------------------------------------
# Figure
# ------------------------------------------------------------------------------------------------------------
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"


def figure() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "font.family": "DejaVu Sans",
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    alpha = 100 * ALPHA
    W, H = 16 / 2.54, 13.6 / 2.54
    fig = plt.figure(figsize=(W, H))

    def eb(ax, x, rows, col, mk, filled, name):
        y = np.array([100 * r.rate for r in rows])
        lo = np.array([100 * r.lo for r in rows])
        hi = np.array([100 * r.hi for r in rows])
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt=mk, ms=4.4, color=col, mfc=col if filled else "white",
                    mec=col, mew=1.0, elinewidth=0.8, capsize=0, label=name, zorder=3)

    # (a) graph nulls in worlds without regulation
    ax = fig.add_axes([0.085, 0.645, 0.905, 0.235])
    cells = [("M", "k00_none", "0"), ("M", "k03_none", "3"), ("M", "k08_none", "8"), ("A", "A1", "9"),
             ("A", "A2", "29"), ("O1", "k00_none", "0"), ("O1", "k03_none", "3"), ("O1", "k08_none", "8")]
    series = [("n1", "N1: directed swap", GREY, "D", True),
              ("n1b", "N1b: directed swap, no self-loops", GREY, "D", False),
              ("n3", "N3: degree-preserving swap", BLUE, "o", False),
              ("n3b", "N3b: TF-TF and TF-target degrees kept", BLUE, "o", True)]
    xs = np.array([0, 1, 2, 3.4, 4.4, 5.9, 6.9, 7.9])
    for j, (null, name, col, mk, filled) in enumerate(series):
        eb(ax, xs + (j - 1.5) * 0.15, [sp(a, c, TRI[null]) for a, c, _ in cells], col, mk, filled, name)
    ax.axhline(alpha, color="black", lw=0.7, ls="--", zorder=1)
    ax.text(xs[-1] + 0.45, alpha + 2.5, "nominal", ha="right", va="bottom", fontsize=7)
    for xv in ((xs[2] + xs[3]) / 2, (xs[4] + xs[5]) / 2):
        ax.axvline(xv, color="#b5b4af", lw=0.6, zorder=0)
    ax.set_xticks(xs)
    ax.set_xticklabels([c[2] for c in cells])
    ax.set_xlim(xs[0] - 0.45, xs[-1] + 0.45)
    ax.set_ylim(-3, 104)
    ax.set_ylabel("Rejection rate (%)")
    ax.set_xlabel("Programs", labelpad=1)
    for xm, txt in ((1, "small design, counts"), (3.9, "large design, counts"), (6.9, "small design, Gaussian")):
        ax.text(xm, 106, txt, ha="center", va="bottom", fontsize=7.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0.04, 1.12), ncol=2, frameon=False, handletextpad=0.2,
              columnspacing=2.0, borderaxespad=0)
    ax.grid(axis="y", color="#e1e0d9", lw=0.5, zorder=0)
    fig.text(0.008, 0.985, "a", fontweight="bold", fontsize=9, va="top")

    # (b) labels of the two copula-null statistics in the large design
    ax = fig.add_axes([0.105, 0.17, 0.30, 0.36])
    order = [("excess", ORANGE, "///"), ("inconclusive", "#d9d8d3", ""), ("deficit (null misfit)", BLUE, "\\\\\\"),
             ("explained", AQUA, "xxx")]
    groups = [("A1", "no regulation, 9 programs"), ("A2", "no regulation, 29 programs"),
              ("A3", "regulation, loops at chance level"), ("A4", "regulation, loops planted")]
    ypos, names, shares, truths = [], [], [], []
    for g, (cell, title) in enumerate(groups):
        base = 3 - g
        ax.text(0, base * 3.2 + 1.75, title, ha="left", va="bottom", fontsize=7.5)
        for i, (unit, sname) in enumerate(((PRIM_CAL, "calibrated"), (PRIM_PLAIN, "plain"))):
            ypos.append(base * 3.2 + 1.15 - 0.9 * i)
            names.append(sname)
            shares.append([100 * lab(cell, unit, lb).x / lab(cell, unit, lb).n for lb, _, _ in order])
            tl = LAB[(LAB.quantity == "true_label") & (LAB.cell == cell) & (LAB.unit == unit) & (LAB.x > 0)]
            truths.append(one(tl, "true label").true_label.replace(" (null misfit)", ""))
    shares = np.array(shares)
    left = np.zeros(len(shares))
    for j, (lb, col, hatch) in enumerate(order):
        ax.barh(ypos, shares[:, j], left=left, height=0.72, color=col, hatch=hatch, edgecolor="white", lw=0.6)
        left += shares[:, j]
    for y, t in zip(ypos, truths):
        ax.text(102, y, t, va="center", fontsize=7)
    ax.text(102, 3 * 3.2 + 1.75, "true label", ha="left", va="bottom", fontsize=7.5, style="italic")
    ax.set_yticks(ypos)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.1, 12.4)
    ax.set_xlabel("Share of datasets (%)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [Patch(facecolor=c, hatch=h, edgecolor="white", label=l) for l, c, h in order]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.27, -0.2), ncol=2, frameon=False,
              handlelength=1.8, columnspacing=1.0, borderaxespad=0)
    fig.text(0.008, 0.575, "b", fontweight="bold", fontsize=9, va="top")

    # (c) closure test in worlds with regulation and feed-forward loops at chance level
    ax = fig.add_axes([0.655, 0.17, 0.335, 0.36])
    cc = [("M", "k00_phi000", "0"), ("M", "k03_phi000", "3"), ("M", "k08_phi000", "8"),
          ("O1", "k00_phi000", "0"), ("O1", "k03_phi000", "3"), ("O1", "k08_phi000", "8"), ("A", "A3", "9")]
    xs = np.array([0, 1, 2, 3.4, 4.4, 5.4, 6.8])
    qs = [("single tests, pair d-separated (size)", lambda a, c: clo(a, c, "test_size", "all"), GREY, "s", True),
          ("triangles whose null holds (size)", lambda a, c: clo(a, c, "triangle_size", prov="all"), ORANGE, "^",
           True),
          ("true feed-forward triangles (power)", lambda a, c: clo(a, c, "triangle_power"), BLUE, "o", False)]
    for j, (name, f, col, mk, filled) in enumerate(qs):
        eb(ax, xs + (j - 1) * 0.2, [f(a, c) for a, c, _ in cc], col, mk, filled, name)
    ax.axhline(alpha, color="black", lw=0.7, ls="--", zorder=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([c[2] for c in cc])
    ax.set_xlabel("Programs", labelpad=1)
    for xm, txt in ((1, "small,\ncounts"), (4.4, "small,\nGaussian"), (6.8, "large,\ncounts")):
        ax.text(xm, 79, txt, ha="center", va="bottom", fontsize=7)
    for xv in (2.7, 6.1):
        ax.axvline(xv, color="#b5b4af", lw=0.6, zorder=0)
    ax.set_ylim(-2, 92)
    ax.set_xlim(-0.45, 7.25)
    ax.set_ylabel("Rate (%)")
    ax.grid(axis="y", color="#e1e0d9", lw=0.5, zorder=0)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.2, -0.2), ncol=1, frameon=False, handletextpad=0.3,
              borderaxespad=0)
    fig.text(0.545, 0.575, "c", fontweight="bold", fontsize=9, va="top")

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig_motifs_sim.pdf")
    fig.savefig(FIGURES / "fig_motifs_sim.png", dpi=300)
    plt.close(fig)



# ------------------------------------------------------------------------------------------------------------
# Tables
# ------------------------------------------------------------------------------------------------------------
def cell_name(arm: str, cell: str) -> str:
    c = CELLS[(arm, cell)]
    reg = "none" if c.regulation == "none" else f"$\\phi={c.phi:g}$"
    if arm == "A":
        return {"A1": "large, 9 progr., none", "A2": "large, 29 progr., none", "A3": "large, 9 progr., $\\phi=0$",
                "A4": "large, 9 progr., $\\phi=1$"}[cell]
    if arm == "PSI":
        return "small, 3 progr., mutual pairs"
    if arm == "CLO":
        return f"small Gaussian (closure only), 3 progr., {reg}"
    obs = "Gaussian" if arm == "O1" else "counts"
    return f"small {obs}, {c.k0} progr., {reg}"


def rate_ci(r: pd.Series, digits: int = 1) -> str:
    if pd.isna(r["rate"]):
        return "--"
    if pd.isna(r["lo"]):
        return f"{100 * r['rate']:.{digits}f}"
    return f"{100 * r['rate']:.{digits}f} ({100 * r['lo']:.0f}, {100 * r['hi']:.0f})"


ORDER = [("M", c) for c in ("k00_none", "k00_phi000", "k00_phi025", "k00_phi050", "k00_phi100", "k03_none",
                            "k03_phi000", "k03_phi025", "k03_phi050", "k03_phi100", "k08_none", "k08_phi000",
                            "k08_phi025", "k08_phi050", "k08_phi100")] + [("PSI", "psi030")] + \
        [("A", c) for c in ("A1", "A2", "A3", "A4")] + [("O1", c) for c in ("k00_none", "k00_phi000", "k00_phi050",
                                                                             "k03_none", "k03_phi000", "k03_phi050",
                                                                             "k08_none", "k08_phi000",
                                                                             "k08_phi050")] + \
        [("CLO", "phi000"), ("CLO", "phi100")]


def write(name: str, text: str) -> None:
    TABDIR.mkdir(parents=True, exist_ok=True)
    (TABDIR / name).write_text(text)


HEAD = ("% GENERATED by paper/sagmb/assets/motifs.py from data/sagmb/tables/sim_motifs_*.csv; do not edit.\n")


def tab_design() -> None:
    lines = [HEAD, "\\begin{tabular}{@{}llllrrrl@{}}", "\\toprule",
             "Scenario & Cells $n$ & TFs & Targets & Programs & Datasets per scenario & Datasets & Observation \\\\",
             "\\midrule"]
    groups = [("Small, counts: no regulation; regulation at $\\phi=0$, $0.25$, $0.5$, $1$", "M", None),
              ("Small, counts, mutual TF pairs ($\\psi=0.3$)", "PSI", None),
              ("Small, Gaussian, closure test only ($\\phi=0$, $1$)", "CLO", None),
              ("Large (immune design), no regulation", "A", ("A1", "A2")),
              ("Large (immune design), regulation at $\\phi=0$ and $\\phi=1$", "A", ("A3", "A4")),
              ("Small, Gaussian: no regulation; $\\phi=0$, $0.5$", "O1", None)]
    for name, arm, sub in groups:
        cs = [c for (a, n), c in CELLS.items() if a == arm and (sub is None or n in sub)]
        progs = ", ".join(str(k) for k in sorted({c.k0 for c in cs}))
        rs = ", ".join(str(r) for r in sorted({c.R for c in cs}, reverse=True))
        obs = "negative binomial" if cs[0].obs == "O2" else "Gaussian"
        lines.append(f"{name} & {fint(cs[0].n)} & {cs[0].n_tf} & {fint(cs[0].n_target)} & {progs} & {rs} & "
                     f"{fint(sum(c.R for c in cs))} & {obs} \\\\")
    lines += ["\\midrule", f"All & & & & & & {fint(sum(c.R for c in CELLS.values()))} & \\\\", "\\bottomrule",
              "\\end{tabular}", ""]
    write("tabS_motifs_design.tex", "\n".join(lines))


def tab_graphnull() -> None:
    lines = [HEAD, "\\begin{tabular}{@{}lrlllll@{}}", "\\toprule",
             "Scenario & $R$ & N1 & N1b & N3 & N3b & N1, $M$ \\\\", "\\midrule"]
    for arm, cell in ORDER:
        if arm == "CLO":
            continue
        r = sp(arm, cell, TRI["n1"])
        vals = [rate_ci(sp(arm, cell, TRI[n])) for n in ("n1", "n1b", "n3", "n3b")]
        vals.append(rate_ci(sp(arm, cell, "s1.kap100.n1.m.b199")))
        lines.append(f"{cell_name(arm, cell)} & {int(r.R)} & " + " & ".join(vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write("tabS_motifs_graphnull.tex", "\n".join(lines))


def tab_copula() -> None:
    lines = [HEAD, "\\begin{tabular}{@{}lrlllll@{}}", "\\toprule",
             "Scenario & $R$ & $\\theta$ (one-sided) & $\\theta^{\\mathrm{cal}}$ (one-sided) & "
             "$\\theta$ (two-sided) & $\\theta^{\\mathrm{cal}}$ (two-sided) & $\\theta^{M}$ (two-sided) \\\\",
             "\\midrule"]
    for arm, cell in ORDER:
        if arm == "CLO":
            continue
        r = sp(arm, cell, UNIT_CAL)
        vals = [rate_ci(sp(arm, cell, UNIT_PLAIN)), rate_ci(sp(arm, cell, UNIT_CAL)),
                rate_ci(sp(arm, cell, UNIT_PLAIN, "two-sided")), rate_ci(sp(arm, cell, UNIT_CAL, "two-sided")),
                rate_ci(sp(arm, cell, UNIT_M, "two-sided"))]
        lines.append(f"{cell_name(arm, cell)} & {int(r.R)} & " + " & ".join(vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write("tabS_motifs_copula.tex", "\n".join(lines))


def tab_regnull() -> None:
    lines = [HEAD, "\\begin{tabular}{@{}lrllr@{}}", "\\toprule",
             "Scenario & $R$ & Rejection, two-sided & Mean $\\mathrm{Tri}_{\\mathrm{obs}}$ / mean null $\\mathrm{Tri}$ "
             "& Target out of reach \\\\", "\\midrule"]
    for arm, cell in ORDER:
        d = SP[(SP.quantity == "rejection_rate") & (SP.arm == arm) & (SP.cell == cell) & (SP.unit == "n4r")
               & (SP.side == "two-sided")]
        if d.empty:
            continue
        r = one(d, "n4r")
        t = diag(arm, cell, "n4r_target_outside_pilots", "n4r:n4r")
        lines.append(f"{cell_name(arm, cell)} & {int(r.R)} & {rate_ci(r)} & {r.obs_mean:.0f} / {r.null_mean:.0f} & "
                     f"{int(t.x)} of {int(t.n)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write("tabS_motifs_regnull.tex", "\n".join(lines))


def tab_labels() -> None:
    DF = math.floor(diag("A", "A1", "d_kish")["mean"]) - 1
    lines = [HEAD, "\\begin{tabular}{@{}llrrrrlrrrr@{}}", "\\toprule",
             "Scenario & Statistic & Excess & Inconcl. & Deficit & Explained & True label & Truth & Mean estimate & "
             f"Covered, df $={DF}$ & Covered, df $=D-1$ \\\\", "\\midrule"]
    for cell in ("A1", "A2", "A3", "A4"):
        for unit, stat, sname in ((PRIM_PLAIN, "theta", "plain $\\hat\\theta$"),
                                  (PRIM_CAL, "theta_cal", "calibrated $\\hat\\theta^{\\mathrm{cal}}$")):
            n = [int(lab(cell, unit, lb).x) for lb in ("excess", "inconclusive", "deficit (null misfit)",
                                                        "explained")]
            tl = LAB[(LAB.quantity == "true_label") & (LAB.cell == cell) & (LAB.unit == unit) & (LAB.x > 0)]
            b = bias(cell, stat)
            ck, cd = cov(cell, unit), cov(cell, unit, "d1")
            lines.append(f"{cell_name('A', cell)} & {sname} & {n[0]} & {n[1]} & {n[2]} & {n[3]} & "
                         f"{one(tl, 'tl').true_label.replace(' (null misfit)', '')} & "
                         f"{fdec(b.truth)} & {fdec(b.estimate_mean)} & {int(ck.x_rule)}/{int(ck.n_rule)} & "
                         f"{int(cd.x_rule)}/{int(cd.n_rule)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write("tabS_motifs_labels.tex", "\n".join(lines))


def tab_closure() -> None:
    lines = [HEAD, "\\begin{tabular}{@{}lrllllll@{}}", "\\toprule",
             "Scenario & $R$ & Single, given $F$ & Single, given $F$, $w$ & Triangle size & Triangle size, iid "
             "reference & Power & Share bias \\\\", "\\midrule"]
    for arm, cell in ORDER:
        if arm == "PSI":
            continue
        d = CLO[(CLO.arm == arm) & (CLO.cell == cell)]
        if d.empty:
            continue
        gF, gW = clo(arm, cell, "test_size", "F"), clo(arm, cell, "test_size", "Fw")
        tr = clo(arm, cell, "triangle_size", prov="all")
        pw = clo(arm, cell, "triangle_power")
        sb = clo(arm, cell, "share_bias", group="all")
        fis = "--" if pd.isna(tr.fisher_rate) else f"{100 * tr.fisher_rate:.1f}"
        bias_s = fdec(100 * sb.bias, 1) if not pd.isna(sb.bias) else "--"
        lines.append(f"{cell_name(arm, cell)} & {int(tr.datasets)} & {rate_ci(gF)} & {rate_ci(gW)} & "
                     f"{rate_ci(tr)} & {fis} & {rate_ci(pw)} & {bias_s} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write("tabS_motifs_closure.tex", "\n".join(lines))


def tab_provenance() -> None:
    classes = [("ffl", "FFL"), ("cascade", "Cascade"), ("common_regulator", "Common reg."),
               ("co_regulation", "Co-reg."), ("one_arc", "One arc"), ("none", "None"), ("mutual", "Mutual")]
    lines = [HEAD, "\\begin{tabular}{@{}lr" + "r" * len(classes) + "@{}}", "\\toprule",
             "Scenario & Mean Tri & " + " & ".join(c[1] for c in classes) + " \\\\", "\\midrule"]
    for arm, cell in ORDER:
        if CELLS[(arm, cell)].regulation == "none":
            continue
        tri = sum(prov(arm, cell, c).mean_tri for c, _ in classes)
        vals = [f"{100 * prov(arm, cell, c).share:.2f}" for c, _ in classes]
        lines.append(f"{cell_name(arm, cell)} & {tri:.0f} & " + " & ".join(vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    write("tabS_motifs_provenance.tex", "\n".join(lines))


def tab_rules() -> None:
    e7c, e7t = outcome(7, "candidate", "theta_cal"), outcome(7, "candidate", "theta")
    cf = outcome(7, "coverage_flag")
    e8 = outcome(8, "named cell", "theta_cal")
    b100 = OUT[(OUT.entry == 9) & (OUT.clause == "candidate B") & (OUT.candidate == "100")]
    bc, bt = one(b100[b100.statistic == "theta_cal"], "b"), one(b100[b100.statistic == "theta"], "b")
    lines = [HEAD, "\\begin{tabular}{@{}p{2.6cm}p{5.2cm}p{3.2cm}p{3.6cm}@{}}", "\\toprule",
             "Rule & Simulated input & Criterion & Outcome \\\\", "\\midrule",
             f"Primary statistic & false `excess' in large design without regulation: calibrated "
             f"{int(e7c.x)} of {int(e7c.n)} (upper limit {100 * e7c.upper:.1f}\\%), plain {int(e7t.x)} of "
             f"{int(e7t.n)} (lower limit {100 * e7t.lower:.1f}\\%) & pass if upper limit $\\le$ "
             f"{fint(100 * 4 * ALPHA / 2)}\\%; fail if lower limit $>$ {fint(100 * ALPHA)}\\% & calibrated statistic "
             f"stays primary (calibrated {e7c.status}, plain {e7t.status}) \\\\",
             f"Coverage flag & {int(cf.x)} of {int(cf.n)} intervals cover (95\\% interval "
             f"{100 * cf.lower:.1f}--{100 * cf.upper:.1f}\\%) & flagged if upper limit $<$ 95\\% & every interval "
             f"carries `coverage below nominal in simulation' \\\\",
             f"Within-block score & decisive labels without regulation: {int(e8.x)} of {int(e8.n)} (lower limit "
             f"{100 * e8.lower:.1f}\\%) & ratio only if lower limit $>$ {fint(100 * ALPHA)}\\% & keeps its label "
             f"(low resolution) \\\\",
             f"Fold replicates & Monte Carlo standard error bound at {int(float(bc.candidate))} fold replicates: "
             f"{bc.upper:.3f} (calibrated), {bt.upper:.3f} (plain) & bound $\\le \\delta/4 = "
             f"{DELTA / 4:.3f}$ & no candidate qualifies: protected maximum of "
             f"{int(float(outcome(9, 'entry').value))} \\\\",
             "\\bottomrule", "\\end{tabular}", ""]
    write("tabS_motifs_rules.tex", "\n".join(lines))


def tab_oc_rows() -> None:
    """Six-column body rows: Component & Scenario & Method & Quantity & Nominal & Simulated (interval)."""
    def cell(v, lo, hi) -> str:
        return f"{100 * v:.1f}\\% ({100 * lo:.1f}--{100 * hi:.1f})"
    a1 = sp("A", "A1", TRI["n3b"])
    cal = lab("A1", PRIM_CAL, "excess")
    pl = lab("A1", PRIM_PLAIN, "excess")
    cv = cov("A1+A2+A3+A4")
    sA = one(CLO[(CLO.quantity == "arm_size") & (CLO.pool == "A")], "A")
    pw = one(CLO[CLO.quantity == "arm_power"], "power")
    s3 = clo("M", "k03_none", "triangle_size", prov="all")
    alpha = f"{fint(100 * float(P['shared']['alpha']))}\\%"
    nom_ex = f"{100 * float(P['shared']['alpha']) / 2:.1f}\\%"
    # the plain statistic's own estimand is above the margin in A1 (true label 'excess'), so its 'excess' labels are
    # not errors for that estimand and the row carries no nominal rate
    tl = one(LAB[(LAB.quantity == "true_label") & (LAB.cell == "A1") & (LAB.unit == PRIM_PLAIN) & (LAB.x > 0)],
             "true label A1 plain").true_label
    rows = [
        ("Motifs", "Large, no regulation, 9 programs", "Block degree-preserving rewiring (N3b)",
         "Rejection, triangle excess", alpha, cell(a1.rate, a1.lo, a1.hi)),
        ("Motifs", "Large, no regulation, 9 programs", "Copula null, plain statistic",
         f"`excess' labels (true label of its estimand `{tl}')", "--", cell(pl.rate, pl.lo, pl.hi)),
        ("Motifs", "Large, no regulation, 9 programs", "Copula null, calibrated statistic",
         "False `excess' labels", nom_ex, cell(cal.rate, cal.lo, cal.hi)),
        ("Motifs", "Large, all four scenarios", "Calibrated statistic, donor jackknife",
         "Interval coverage", "95\\%", cell(cv.rate_rule, cv.lo_rule, cv.hi_rule)),
        ("Motifs", "Large, no regulation and loops at chance", "Closure test, donor folds",
         "Size, triangles whose null holds (pooled)", alpha, cell(sA.rate, sA.lo, sA.hi)),
        ("Motifs", "Small, counts, no regulation, 3 programs", "Closure test, pseudo-donor groups",
         "Size, triangles whose null holds", alpha, cell(s3.rate, s3.lo, s3.hi)),
        ("Motifs", "Small, counts, loops planted", "Closure test, pseudo-donor groups",
         "Power, true feed-forward triangles", "--", cell(pw.rate, pw.lo, pw.hi)),
    ]
    # a scenario repeated from the row above reads 'As above' (keeps the main table short)
    rows = [r if i == 0 or r[1] != rows[i - 1][1] else (r[0], "As above") + tuple(r[2:]) for i, r in enumerate(rows)]
    lines = [HEAD.rstrip("\n")]
    for r in rows:
        if len(r) != 6:
            raise ValueError("an operating-characteristics row needs six columns")
        lines.append(" & ".join(r) + " \\\\")
    write("tab_oc_rows_motifs.tex", "\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------------------------
def write_numbers() -> None:
    out = ["% paper/sagmb/numbers_motifs.tex -- GENERATED by paper/sagmb/assets/motifs.py from",
           "% data/sagmb/tables/sim_motifs_*.csv and PRESPECIFIED; do not edit.  One macro per number of the motif",
           "% sections; the comment above each names its source table, rows and column.", ""]
    for name, value, source in MACROS:
        out.append(f"% {source}")
        out.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    (PAPER / "numbers_motifs.tex").write_text("\n".join(out) + "\n")


def main() -> None:
    design_macros()
    graph_null_macros()
    copula_macros()
    closure_macros()
    rule_macros()
    write_numbers()
    figure()
    tab_design()
    tab_graphnull()
    tab_copula()
    tab_regnull()
    tab_labels()
    tab_closure()
    tab_provenance()
    tab_rules()
    tab_oc_rows()
    print(f"{len(MACROS)} macros; figure and tables written under {PAPER.relative_to(REPO)}")


if __name__ == "__main__":
    main()
