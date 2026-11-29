"""Cell-state contrasts: number macros, the main simulation figure and the tables of the manuscript.

Run from the repository root::

    PYTHONPATH=src python paper/sagmb/assets/cond.py

Reads the committed simulation tables ``data/sagmb/tables/sim_cond_*.csv`` and the frozen settings
``sagmb.common.PRESPECIFIED`` (sections ``cond``, ``sim`` and ``shared``), and writes into ``paper/sagmb/``:

* ``numbers_cond.tex``: the macros ``\\Cond...`` that the cell-state sections use for every number, each with a
  comment naming its source table, rows and column;
* ``figures/fig_cond_sim.pdf`` and ``figures/fig_cond_sim.png`` (300 dpi): the main simulation figure;
* ``tables/tabS_cond_*.tex``: the supplementary tables (booktabs);
* ``tables/tab_oc_rows_cond.tex``: body rows (six columns) of the main table of operating characteristics.

Rounding: percentages to one decimal (two decimals below one percent), correlations and Fisher-z values to two
or three decimals, half up on the unrounded value (``sagmb.sim.intervals.round_half_up``).  The script draws no
random number and reads no expression data.
"""
from __future__ import annotations

import math
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from sagmb.common import PRESPECIFIED as P            # noqa: E402
from sagmb.paper_assets import style as S             # noqa: E402
from sagmb.sim.intervals import as_fraction, round_half_up  # noqa: E402

TABLES = REPO / "data" / "sagmb" / "tables"
PAPER = REPO / "paper" / "sagmb"
FIG_DIR = PAPER / "figures"
TAB_DIR = PAPER / "tables"
NUMBERS = PAPER / "numbers_cond.tex"
FIG_NAME = "fig_cond_sim"
FIG_J, FIG_RHO = 16, 0.3                  # panel A: strict-null cells at J = 16, rho0 = 0.3, median detection
POW_NBAR, POW_TAU = 200, "0.05"           # panel C and the prose: power cells at nbar = 200, tau = 0.05
POW_J_LOW, POW_J_HIGH, POW_J_FOUR = 8, 16, 4  # power cells quoted in the prose
POW_DELTA_LOW, POW_DELTA_MID = "0.05", "0.15"

# ----------------------------------------------------------------------------------------------- formatting


def _round(x, res: str) -> str:
    return str(round_half_up(x, res))


def pct(x, nd: int | None = None) -> str:
    """A proportion as a percentage: one decimal, two below one percent (exact rational arithmetic)."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    v = as_fraction(x) * 100
    if nd is None:
        nd = 2 if abs(v) < 1 and v != 0 else 1
    out = _round(v, "0." + "0" * (nd - 1) + "1") if nd > 0 else _round(v, "1")
    if out.lstrip("-").strip("0.") == "":
        out = out.lstrip("-")
    return "\\ensuremath{-}" + out[1:] if out.startswith("-") else out


def dec(x, nd: int) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    out = _round(x, "0." + "0" * (nd - 1) + "1") if nd > 0 else _round(x, "1")
    if out.lstrip("-").strip("0.") == "":
        out = out.lstrip("-")
    return "\\ensuremath{-}" + out[1:] if out.startswith("-") else out


def integer(n) -> str:
    s = f"{int(round(float(n))):,}"
    return s.replace(",", "{,}")


def ci(row, nd: int | None = None, lo: str = "lo", hi: str = "hi", rate: str = "rate") -> str:
    """'4.5 (3.8, 5.3)': a rate with its Monte Carlo interval, in percent."""
    r, a, b = row[rate], row[lo], row[hi]
    if not np.isfinite(r):
        return "--"
    if not (np.isfinite(a) and np.isfinite(b)):
        return pct(r, nd)
    if nd is None:
        nd = 2 if max(abs(r), abs(b)) * 100 < 1 and r != 0 else 1
    return f"{pct(r, nd)} ({pct(a, nd)}, {pct(b, nd)})"


def tex_escape(s: str) -> str:
    return s.replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")


def key_number(section: str, key: str, pattern: str, group: int = 1) -> str:
    """A number quoted in a frozen key text (regex group)."""
    text = P[section][key]
    m = re.search(pattern, text if isinstance(text, str) else str(text))
    if m is None:
        raise KeyError(f"{section}.{key}: pattern {pattern!r} not found")
    return m.group(group)


DF_MIN = None            # filled in main(): cond.stage2 testability floor
MIN_DECIDED = 100       # display rule of the supplementary tables: cells with fewer decided replicates show a dash
MIN_TESTABLE = 50       # display rule of the power table


def limit_pct() -> str:
    """The rule limit of the switching rules (cond.j_min_rule), as a percentage."""
    return pct(key_number("cond", "j_min_rule", r"upper limit of the size of M2-O is <= ([0-9.]+)"), 1)


def set_text(values) -> str:
    vals = [str(v) for v in values]
    return vals[0] if len(vals) == 1 else ", ".join(vals[:-1]) + f" and {vals[-1]}"


def cell_values(ids: pd.Series, factor: str) -> list:
    """The distinct values of one factor of the cell ids, in increasing order, as written in the ids."""
    vals = ids.str.extract(rf"(?:^|,){factor}=([^,]+)")[0].dropna().unique()
    try:
        return sorted(vals, key=float)
    except ValueError:
        return sorted(vals)


def r_text(df: pd.DataFrame) -> str:
    rs = sorted(int(r) for r in df.R.dropna().unique())
    return f"$R={integer(rs[0])}$" if len(rs) == 1 else "$R$ from " + integer(rs[0]) + " to " + integer(rs[-1])


# ----------------------------------------------------------------------------------------------- macros


class Macros:
    NAME = re.compile(r"^Cond[A-Za-z]+$")

    def __init__(self) -> None:
        self.items: list[tuple[str, str, str]] = []
        self.names: set[str] = set()

    def add(self, name: str, value, source: str) -> str:
        if not self.NAME.match(name):
            raise ValueError(f"macro name {name!r} must be Cond followed by letters")
        if name in self.names:
            raise ValueError(f"macro {name} defined twice")
        self.names.add(name)
        self.items.append((name, str(value), source))
        return str(value)

    def write(self, path: Path) -> None:
        lines = ["% paper/sagmb/numbers_cond.tex -- GENERATED by paper/sagmb/assets/cond.py from",
                 "% data/sagmb/tables/sim_cond_*.csv and sagmb.common.PRESPECIFIED; do not edit.",
                 "% Percentages to one decimal (two below one percent), half up on the unrounded value.", ""]
        for name, value, source in self.items:
            lines.append(f"% {source}")
            lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
        path.write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------------------- data


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}.csv")


def s0_frame(size: pd.DataFrame) -> pd.DataFrame:
    s = size[size.scenario == "s0"].copy()
    f = s.cell_id.str.extract(r"J=(\d+),nbar=(\d+),tau=([\d.]+),rho0=([\d.]+),pair=(\w+)")
    s["J"], s["nbar"] = f[0].astype(int), f[1].astype(int)
    s["tau"], s["rho0"], s["pair"] = f[2].astype(float), f[3].astype(float), f[4]
    return s


def one(df: pd.DataFrame, **conds) -> pd.Series:
    m = np.ones(len(df), dtype=bool)
    for k, v in conds.items():
        m &= (df[k] == v).to_numpy()
    sub = df[m]
    if len(sub) != 1:
        raise LookupError(f"{len(sub)} rows for {conds}")
    return sub.iloc[0]


# ----------------------------------------------------------------------------------------------- numbers


def build_numbers(T: dict) -> tuple[Macros, dict]:
    M = Macros()
    ctx: dict = {}
    size, s0 = T["size"], T["s0"]

    # --- design constants (PRESPECIFIED)
    M.add("CondK", key_number("sim", "cond_generator", r"K = (\d+) states"),
          "PRESPECIFIED sim.cond_generator: 'K = <n> states'")
    M.add("CondPoolFrac", key_number("sim", "cond_generator", r"ceil\(J/([0-9.]+)\)"),
          "PRESPECIFIED sim.cond_generator: donor pool D = ceil(J / <x>)")
    M.add("CondJackGroups", key_number("cond", "unit_variance", r"G = (\d+) groups"),
          "PRESPECIFIED cond.unit_variance: 'G = <n> groups'")
    M.add("CondJackMinGroups", key_number("cond", "unit_variance", r"G' < (\d+)"),
          "PRESPECIFIED cond.unit_variance: block ineligible with G' < <n> defined groups")
    M.add("CondClipO", key_number("cond", "scales", r"clipped at ([0-9.]+) on O"),
          "PRESPECIFIED cond.scales: |r| clipped at <x> on O and D")
    M.add("CondRhatMin", key_number("cond", "scales", r"R-hat >= ([0-9.]+)"),
          "PRESPECIFIED cond.scales: scale L defined when R-hat >= <x> for both genes")
    M.add("CondMargin", P["shared"]["margins"]["cond_m_fisher_z"],
          "PRESPECIFIED shared.margins.cond_m_fisher_z (TREAT margin m, Fisher-z scale)")
    alpha = float(P["shared"]["alpha"])
    M.add("CondAlphaPct", _round(as_fraction(alpha) * 100, "1"), "PRESPECIFIED shared.alpha, in percent")
    M.add("CondLevelPct", _round((1 - as_fraction(alpha)) * 100, "1"),
          "PRESPECIFIED shared.alpha: confidence level 1 - alpha, in percent")
    M.add("CondMcLevelPct", key_number("shared", "mc_interval", r"the Monte Carlo (\d+)% CI"),
          "PRESPECIFIED shared.mc_interval: level of the Monte Carlo intervals, percent")
    M.add("CondQ", key_number("cond", "screen_multiplicity", r"BH at q = ([0-9.]+)"),
          "PRESPECIFIED cond.screen_multiplicity: BH at q = <x>")
    M.add("CondDfMin", key_number("cond", "stage2", r"nu < (\d+) is 'not testable'"),
          "PRESPECIFIED cond.stage2: contrast with nu < <n> is not testable")
    M.add("CondRuleLimit", key_number("cond", "j_min_rule", r"upper limit of the size of M2-O is <= ([0-9.]+)"),
          "PRESPECIFIED cond.j_min_rule: Monte Carlo 95% upper limit <= <x>")
    M.add("CondBlockMin", integer(P["shared"]["block_min_cells"]), "PRESPECIFIED shared.block_min_cells")
    M.add("CondBlockCap", integer(P["shared"]["block_cap"]), "PRESPECIFIED shared.block_cap")
    M.add("CondPermB", key_number("sim", "cond_methods", r"B = (\d+), p = \(1 \+ b\)"),
          "PRESPECIFIED sim.cond_methods: M1 permutations B")
    M.add("CondShareFT", key_number("sim", "cond_s4b", r"T1 (\d+)% of edges"),
          "PRESPECIFIED sim.cond_s4b: T1 share of edges with a sub-margin shift (percent)")
    M.add("CondShareTtwo", key_number("sim", "cond_s4b", r"T2 = T1 plus (\d+)% of edges"),
          "PRESPECIFIED sim.cond_s4b: T2 share of edges with a large shift (percent)")
    M.add("CondShareTthree", key_number("sim", "cond_s4b", r"T3 = T1 plus (\d+)% such edges"),
          "PRESPECIFIED sim.cond_s4b: T3 share of edges with a large shift (percent)")
    M.add("CondDepShare", key_number("sim", "cond_s4b", r"dependence share ([0-9.]+) is an assumption"),
          "PRESPECIFIED sim.cond_s4b: share of the unit noise shared by edges of one TF (assumption)")
    M.add("CondTauSFour", key_number("sim", "cond_s4b", r"scale-O tau = ([0-9.]+) as defined"),
          "PRESPECIFIED sim.cond_s4b: heterogeneity tau of the application-scale simulation")

    # --- calibration targets (sim_cond_calibration.csv, quantity column)
    cal = T["cal"].set_index("quantity")["value"]
    depth = _round(cal["S"], "0.1")
    whole, frac = depth.split(".")
    M.add("CondDepth", f"{integer(whole)}.{frac}", "sim_cond_calibration.csv | quantity S | value (median "
          "non-dominant library size)")
    for nm, q in [("CondDetTF", "d_TF"), ("CondDetTarget", "d_target"), ("CondRelTF", "R_TF"),
                  ("CondRelTarget", "R_target"), ("CondDetLowTF", "pair.low.TF"),
                  ("CondDetLowTarget", "pair.low.target"), ("CondDetHighTF", "pair.high.TF"),
                  ("CondDetHighTarget", "pair.high.target")]:
        M.add(nm, dec(cal[q], 2), f"sim_cond_calibration.csv | quantity {q} | value")
    M.add("CondCeilLow", dec(cal["reach.ceiling.tau=0.05.low"], 2),
          "sim_cond_calibration.csv | quantity reach.ceiling.tau=0.05.low | value (attenuation ceiling)")
    M.add("CondCeilMedian", dec(cal["reach.ceiling.tau=0.05.median"], 2),
          "sim_cond_calibration.csv | quantity reach.ceiling.tau=0.05.median | value")
    M.add("CondCeilHigh", dec(cal["reach.ceiling.tau=0.05.high"], 2),
          "sim_cond_calibration.csv | quantity reach.ceiling.tau=0.05.high | value")
    unreach = cal[[q.startswith("reach.") and q.endswith(".unreachable") for q in cal.index]]
    M.add("CondUnreachable", integer((unreach == 1).sum()),
          "sim_cond_calibration.csv | quantity reach.<cell>.unreachable == 1 | count of power cells not run")

    # --- counts of cells and datasets (every summary table; the pooled S4b row T2+T3 is not a cell)
    frames = []
    for key in ("size", "scale", "mixture", "power", "cluster", "comp", "run", "varcal", "plasmode", "fdr"):
        g = T[key].groupby(["scenario", "cell_id"]).R.max().reset_index()
        frames.append(g)
    cells = pd.concat(frames).drop_duplicates(["scenario", "cell_id"])
    cells = cells[cells.cell_id != "T2+T3"]
    ctx["cells"] = cells
    M.add("CondCellsTotal", integer(len(cells)), "all sim_cond summary tables | distinct (scenario, cell_id) | count")
    M.add("CondDatasetsTotal", integer(cells.R.sum()), "all sim_cond summary tables | distinct cells | sum of R")
    M.add("CondFamilies", integer(cells.scenario.nunique()), "all sim_cond summary tables | distinct scenario")
    M.add("CondNullCells", integer((cells.scenario == "s0").sum()), "sim_cond_size.csv | scenario s0 | cells")
    Js = sorted(s0.J.unique())
    M.add("CondNullJList", ", ".join(str(j) for j in Js),
          "sim_cond_size.csv | scenario s0 | distinct J of cell_id")
    nb = sorted(s0.nbar.unique())
    M.add("CondNullNbarList", ", ".join(str(n) for n in nb),
          "sim_cond_size.csv | scenario s0 | distinct nbar of cell_id")
    taus = sorted(s0.tau.unique())
    M.add("CondNullTauList", ", ".join(dec(t, 2) for t in taus),
          "sim_cond_size.csv | scenario s0 | distinct tau of cell_id")

    # --- strict null: donor-level contrast test (cells with >= 100 decided replicates)
    d2 = s0[(s0.method == "M2-O contrast t") & (s0.n >= 100)]
    ctx["d2"] = d2
    M.add("CondNullDonorCells", integer(len(d2)),
          "sim_cond_size.csv | s0, method M2-O contrast t, n >= 100 decided | count")
    M.add("CondNullDonorMed", pct(d2.rate.median()), "same rows | rate | median, percent")
    M.add("CondNullDonorMin", pct(d2.rate.min()), "same rows | rate | min, percent")
    M.add("CondNullDonorMax", pct(d2.rate.max()), "same rows | rate | max, percent")
    M.add("CondNullCovMin", pct(d2.coverage.min()), "same rows | coverage | min, percent")
    M.add("CondNullCovMax", pct(d2.coverage.max()), "same rows | coverage | max, percent")
    byj = d2.groupby("J").rate.median()
    M.add("CondNullDonorMedJMin", pct(byj.min()), "same rows | rate | median by J, smallest, percent")
    M.add("CondNullDonorMedJMax", pct(byj.max()), "same rows | rate | median by J, largest, percent")
    for nm, meth in [("Pooled", "M0"), ("Within", "M0b"), ("Perm", "M1"), ("Memento", "memento")]:
        x = s0[(s0.method == meth) & (s0.n >= 100)]
        M.add(f"CondNull{nm}Cells", integer(len(x)), f"sim_cond_size.csv | s0, method {meth}, n >= 100 | count")
        M.add(f"CondNull{nm}Med", pct(x.rate.median()), "same rows | rate | median, percent")
        M.add(f"CondNull{nm}Min", pct(x.rate.min()), "same rows | rate | min, percent")
        M.add(f"CondNull{nm}Max", pct(x.rate.max()), "same rows | rate | max, percent")
    comp = s0[s0.method.isin(["PB1", "HKSJ", "CWB"]) & (s0.n >= 100)]
    M.add("CondNullCompMin", pct(comp.rate.min()), "sim_cond_size.csv | s0, methods PB1 HKSJ CWB, n >= 100 | rate min")
    M.add("CondNullCompMax", pct(comp.rate.max()), "same rows | rate | max, percent")
    m3 = s0[(s0.method == "M3")]
    M.add("CondNullSignMaxSmallJ", pct(m3[m3.J <= 6].rate.max()),
          "sim_cond_size.csv | s0, method M3, J <= 6 | rate | max, percent")

    # size formula of the within-state cell-level test (M0b) in the strict null
    f = s0[s0.method == "M0b"]
    M.add("CondFormulaCorr", dec(np.corrcoef(f.rate, f.predicted)[0, 1], 3),
          "sim_cond_size.csv | s0, method M0b | Pearson correlation of rate and predicted over cells")
    M.add("CondFormulaConsistent", integer((f.agreement == "consistent").sum()),
          "same rows | agreement == consistent | count")
    M.add("CondFormulaUnder", integer((f.agreement == "formula under-predicts").sum()),
          "same rows | agreement == formula under-predicts | count")
    M.add("CondFormulaOver", integer((f.agreement == "formula over-predicts").sum()),
          "same rows | agreement == formula over-predicts | count")
    diff = (f.rate - f.predicted)
    M.add("CondFormulaDiffMin", pct(diff.min()), "same rows | rate - predicted | min, percentage points")
    M.add("CondFormulaDiffMax", pct(diff.max()), "same rows | rate - predicted | max, percentage points")
    M.add("CondFormulaUnderTauZero", integer(((f.tau == 0) & (f.agreement == "formula under-predicts")).sum()),
          "sim_cond_size.csv | s0, M0b, tau = 0 | agreement == formula under-predicts | count")
    cov_band = re.search(r"lies in \[([0-9.]+), ([0-9.]+)\]", P["shared"]["coverage_rule"])
    M.add("CondCovBandLo", pct(cov_band.group(1), 1), "PRESPECIFIED shared.coverage_rule: lower end of the band, percent")
    M.add("CondCovBandHi", pct(cov_band.group(2), 1), "PRESPECIFIED shared.coverage_rule: upper end of the band, percent")
    t0 = f[f.tau == 0].predicted
    M.add("CondFormulaTauZero", pct(t0.median()), "same rows, tau = 0 | predicted | median, percent")
    M.add("CondFormulaTauZeroMin", pct(t0.min()), "same rows, tau = 0 | predicted | min, percent")
    M.add("CondFormulaTauZeroMax", pct(t0.max()), "same rows, tau = 0 | predicted | max, percent")
    # size of the nominal test at tau = 0 when f = 1.06 (cond.size_formula, Fieller value): 2 Phi(-z / sqrt(1.06))
    from scipy import special as _sp
    f_fieller = float(key_number("cond", "size_formula", r"Fieller variant ([0-9.]+) x"))
    z = float(_sp.ndtri(1.0 - alpha / 2.0))
    M.add("CondFieller", dec(f_fieller, 2), "PRESPECIFIED cond.size_formula: Fieller variance factor f (top of the band)")
    M.add("CondRhoPos", dec(max(s0.rho0.unique()), 1), "sim_cond_size.csv | scenario s0 | largest rho0 of cell_id "
          "(also the rho0 of the cluster-then-test cells named in the prose)")
    M.add("CondSizeFiellerBound", pct(2.0 * float(_sp.ndtr(-z / math.sqrt(f_fieller)))),
          "computed: 2 Phi(-z_(1 - alpha/2) / sqrt(f)), alpha = PRESPECIFIED shared.alpha, f = 1.06 of "
          "PRESPECIFIED cond.size_formula (Fieller variant), percent")
    f0 = f[f.tau == 0]
    top = f0.loc[f0.rate.idxmax()]
    M.add("CondFormulaTauZeroObsMax", pct(top.rate), f"sim_cond_size.csv | s0, M0b, tau = 0, largest rate (cell "
          f"{top.cell_id}) | rate, percent")
    M.add("CondFormulaTauZeroObsLo", pct(top.lo), "same row | lo, percent")
    M.add("CondFormulaTauZeroObsHi", pct(top.hi), "same row | hi, percent")
    M.add("CondFormulaTauZeroObsPred", pct(top.predicted), "same row | predicted, percent")
    M.add("CondFormulaUnderTauZeroRho", integer(((f0.rho0 == 0.3) & (f0.agreement == "formula under-predicts")).sum()),
          "sim_cond_size.csv | s0, M0b, tau = 0, rho0 = 0.3 | agreement == formula under-predicts | count")
    dv = s0[(s0.method == "D-var 1/(n - 3)") & (s0.scale == "O") & (s0.tau == 0) & (s0.rho0 == 0.3)]
    M.add("CondFTauZeroMin", dec((1.0 / dv.ratio).min(), 2), "sim_cond_size.csv | s0, method D-var 1/(n - 3), "
          "scale O, tau = 0, rho0 = 0.3 | 1 / ratio (variance factor f = Monte Carlo variance x (n - 3)) | min")
    M.add("CondFTauZeroMax", dec((1.0 / dv.ratio).max(), 2), "same rows | 1 / ratio | max")
    # permutation and memento comparators: the design of their strict-null cells
    for nm, meth in [("Perm", "M1"), ("Memento", "memento")]:
        x = s0[(s0.method == meth) & (s0.n >= 100)]
        if nm == "Perm":
            nbs, js = sorted(x.nbar.unique()), sorted(x.J.unique())
            if len(nbs) != 1:
                raise RuntimeError("the comparator cells span several nbar; the prose names one")
            M.add("CondNullPermNbar", integer(nbs[0]), "sim_cond_size.csv | s0, methods M1 and memento, n >= 100 | "
                  "nbar of cell_id (one value)")
            M.add("CondNullPermJList", set_text(js), "same rows | distinct J of cell_id")
        elif sorted(x.nbar.unique()) != nbs or sorted(x.J.unique()) != js:
            raise RuntimeError("memento and permutation cells differ in design; the prose says they share it")
    x = s0[(s0.method == "memento") & (s0.n >= 100) & (s0.tau == 0)]
    M.add("CondNullMementoTauZeroMin", pct(x.rate.min()), "sim_cond_size.csv | s0, memento, n >= 100, tau = 0 | "
          "rate | min, percent")
    M.add("CondNullMementoTauZeroMax", pct(x.rate.max()), "same rows | rate | max, percent")

    # representative strict-null cell for the operating-characteristics rows
    rep = "J=16,nbar=200,tau=0.1,rho0=0.3,pair=median"
    ctx["rep"] = rep
    for nm, meth in [("Pooled", "M0"), ("Within", "M0b"), ("Donor", "M2-O contrast t"), ("Memento", "memento"),
                     ("Perm", "M1")]:
        r = one(s0, method=meth, cell_id=rep)
        M.add(f"CondRep{nm}", pct(r.rate), f"sim_cond_size.csv | s0, cell {rep}, method {meth} | rate, percent")
        M.add(f"CondRep{nm}Lo", pct(r.lo), "same row | lo, percent")
        M.add(f"CondRep{nm}Hi", pct(r.hi), "same row | hi, percent")
    rr = one(s0, method="M2-O contrast t", cell_id=rep)
    M.add("CondRepDonorCov", pct(rr.coverage), f"sim_cond_size.csv | s0, cell {rep}, M2-O contrast t | coverage")

    # --- J_min rule (switch outcomes, entry 1)
    so = T["switch_out"]
    e1 = so[so.entry == 1]
    jval = e1.value.dropna().unique()
    M.add("CondJmin", integer(float(jval[0])), "sim_cond_switch_outcomes.csv | entry 1 | value (outcome J_min)")
    e1c = e1[e1.cell_id.notna()]
    M.add("CondJminCells", integer(len(e1c)), "sim_cond_switch_outcomes.csv | entry 1, rows with a cell | count")
    M.add("CondJminCellsPerRung", integer(e1c.groupby("clause").size().iloc[0]),
          "same rows | cells per clause (rung or check)")
    M.add("CondJminPass", integer((e1c["pass"] == "pass").sum()), "same rows | pass == pass | count")
    M.add("CondJminUpperMax", dec(e1c.upper.max(), 3), "same rows | upper | max (Clopper-Pearson upper limit)")
    four = e1c[e1c.clause == "rung J = 4"]
    M.add("CondJfourUpperMax", dec(four.upper.max(), 3), "same rows, clause rung J = 4 | upper | max")
    d4 = s0[(s0.method == "M2-O contrast t") & (s0.J == 4)]
    M.add("CondJfourTestableMax", pct(d4.testable_fraction.max()),
          "sim_cond_size.csv | s0, J = 4, M2-O contrast t | testable_fraction | max, percent")
    d5 = s0[(s0.method == "M2-O contrast t") & (s0.J == 5)]
    M.add("CondJfiveTestableMin", pct(d5.testable_fraction.min()),
          "sim_cond_size.csv | s0, J = 5, M2-O contrast t | testable_fraction | min, percent")
    M.add("CondJfiveTestableMed", pct(d5.testable_fraction.median()), "same rows | testable_fraction | median")

    # --- latent-scale rule (entry 2)
    e2 = so[(so.entry == 2) & so.cell_id.notna()]
    named, veto = e2[e2.role == "named"], e2[e2.role == "veto"]
    M.add("CondLNamed", integer(len(named)), "sim_cond_switch_outcomes.csv | entry 2, role named | count")
    M.add("CondLNamedPass", integer((named["pass"] == "pass").sum()), "same rows | pass == pass | count")
    M.add("CondLNamedFail", integer((named["pass"] == "fail").sum()), "same rows | pass == fail | count")
    fails = named[named["pass"] == "fail"]
    M.add("CondLFailMin", pct(fails.rate.min()), "same rows, failing | rate | min, percent")
    M.add("CondLFailMax", pct(fails.rate.max()), "same rows, failing | rate | max, percent")
    M.add("CondLVeto", integer(len(veto)), "sim_cond_switch_outcomes.csv | entry 2, role veto | count")
    M.add("CondLVetoFired", integer((veto["pass"] != "pass").sum()), "same rows | pass != pass | count")
    lval = so[(so.entry == 2)].value.dropna().unique()[0]
    M.add("CondLOutcome", "descriptive" if str(lval).lower() == "false" else "inferential",
          "sim_cond_switch_outcomes.csv | entry 2 | value (false = scale L descriptive)")

    # --- FDR rule (entry 3) and the application-scale simulation
    e3 = so[so.entry == 3]
    val = str(e3.value.dropna().unique()[0])
    M.add("CondFdrOutcome", "both" if val == "meaningful=true;point_null=true" else val,
          "sim_cond_switch_outcomes.csv | entry 3 | value")
    fdr = T["fdr"]
    for nm, cell, fam, metric in [("TzeroMeaningful", "T0", "meaningful", "FWER"),
                                  ("TzeroPoint", "T0", "point_null", "FWER"),
                                  ("TtwoMeaningful", "T2", "meaningful", "FDR"),
                                  ("TthreeMeaningful", "T3", "meaningful", "FDR"),
                                  ("TtwoPoint", "T2", "point_null", "FDR"),
                                  ("TthreePoint", "T3", "point_null", "FDR"),
                                  ("TonePoint", "T1", "point_null", "FDR")]:
        r = one(fdr, cell_id=cell, family=fam, metric=metric)
        M.add(f"CondFdr{nm}", pct(r.rate), f"sim_cond_fdr.csv | cell {cell}, family {fam}, metric {metric} | rate")
        M.add(f"CondFdr{nm}Hi", pct(r.hi), "same row | hi (upper limit)")
        if nm == "TzeroMeaningful":
            M.add("CondFdrTzeroX", integer(r.x), "same row | x (replicates with a false call)")
            M.add("CondFdrTzeroR", integer(r.R), "same row | R")
    r = one(fdr, cell_id="T3", family="meaningful", metric="FDR")
    M.add("CondFdrTthreeMeaningfulLo", pct(r.lo, 2), "sim_cond_fdr.csv | T3 meaningful FDR | lo")
    M.add("CondFdrTthreeMeaningfulHiTwo", pct(r.hi, 2), "sim_cond_fdr.csv | T3 meaningful FDR | hi")
    M.add("CondFdrTthreeR", integer(r.R), "same row | R")
    M.add("CondFdrTtwoR", integer(one(fdr, cell_id="T2", family="meaningful", metric="FDR").R),
          "sim_cond_fdr.csv | T2 meaningful FDR | R")
    M.add("CondEdges", integer(r.n_edges), "sim_cond_fdr.csv | n_edges (E1 edges at the provisional J*)")
    M.add("CondEdgeStates", integer(r.n_edge_states), "sim_cond_fdr.csv | n_edge_states")
    for nm, eff in [("Two", 0.2), ("Three", 0.3), ("Fifteen", 0.15)]:
        r = one(fdr, cell_id="T2+T3", family="meaningful", metric="power", effect=eff, band="all")
        M.add(f"CondFdrPower{nm}", pct(r.rate), f"sim_cond_fdr.csv | T2+T3, meaningful, power, effect {eff}, "
              "band all | rate")
    for nm, band in [("Low", "5-7"), ("High", "16+")]:
        r = one(fdr, cell_id="T3", family="meaningful", metric="power", effect=0.2, band=band)
        M.add(f"CondFdrPowerTwo{nm}", pct(r.rate), f"sim_cond_fdr.csv | T3, meaningful, power, 0.2, band {band}")

    # --- plasmode (S5) null arm, block truth reading
    pl = T["plasmode"]
    nul = pl[(pl.cell_id == "arm=null") & (pl.band == "all") & (pl.k_class == "all")]
    for nm, meth in [("Pooled", "M0"), ("Within", "M0b"), ("Memento", "memento"), ("Donor", "M2-O contrast t"),
                     ("Noncov", "M2-O contrast CI"), ("Region", "M2-O omnibus region"),
                     ("Treat", "M2-O TREAT"), ("Cwb", "CWB"), ("LNoncov", "M2-L contrast CI")]:
        r = one(nul, method=meth)
        M.add(f"CondPlas{nm}", pct(r.rate), f"sim_cond_plasmode.csv | arm=null, band all, k_class all, "
              f"method {meth} | rate")
        if nm in ("Noncov", "Donor", "Pooled", "Region"):
            M.add(f"CondPlas{nm}Lo", pct(r.lo), "same row | lo")
            M.add(f"CondPlas{nm}Hi", pct(r.hi), "same row | hi")
    r = one(nul, method="M2-O contrast t")
    M.add("CondPlasTrueAbs", dec(r.true_abs_delta_median, 3), "sim_cond_plasmode.csv | arm=null, M2-O contrast t "
          "| true_abs_delta_median (median |true scale-O contrast|)")
    M.add("CondPlasProfiles", integer(r.n_profiles), "same row | n_profiles")
    M.add("CondPlasR", integer(r.R), "same row | R")
    M.add("CondPlasTests", integer(r.n), "same row | n (testable contrasts)")
    rm = one(nul, method="memento")
    M.add("CondPlasMementoR", integer(rm.R), "sim_cond_plasmode.csv | arm=null, band all, k_class all, method memento "
          "| R")
    pooled = T["s5_pooled"]
    lit = pooled.x_r_state.sum() / pooled.m_r.sum()
    M.add("CondPlasNoncovLiteral", pct(lit), "sim_cond_s5_pooled.csv | sum x_r_state / sum m_r (pooled-library "
          "truth units)")
    blk = pooled.x_r_block.sum() / pooled.m_r.sum()
    ctx["plas_block_check"] = blk
    e3ii = one(e3[e3.cell_id.notna()], clause="(ii)")
    M.add("CondFdrNoncovHi", pct(e3ii.upper), "sim_cond_switch_outcomes.csv | entry 3, clause (ii) | upper")
    alt = pl[(pl.cell_id == "arm=alt") & (pl.band == "all") & (pl.k_class == "all")]
    r = one(alt, method="M2-O contrast t", state_set="shifted")
    M.add("CondPlasAltPower", pct(r.rate), "sim_cond_plasmode.csv | arm=alt, M2-O contrast t, shifted | rate")
    r = one(alt, method="M2-O contrast t", state_set="other")
    M.add("CondPlasAltOther", pct(r.rate), "sim_cond_plasmode.csv | arm=alt, M2-O contrast t, other | rate")

    # --- power (S3)
    pw = T["power"]
    s3 = pw[(pw.scenario == "s3") & (pw.method == "M2-O contrast t")]
    tr = pw[(pw.scenario == "s3") & (pw.method == "M2-O TREAT")]

    def cell(arm, d, J, nbar, tau):
        return f"arm={arm},delta_1={d},J={J},nbar={nbar},tau={tau}"
    for nm, J, d in [("EightFive", 8, 0.05), ("EightFifteen", 8, 0.15), ("SixteenFive", 16, 0.05),
                     ("SixteenFifteen", 16, 0.15), ("TwelveFive", 12, 0.05), ("TwelveFifteen", 12, 0.15)]:
        r = one(s3, cell_id=cell("full", d, J, 200, 0.05))
        M.add(f"CondPow{nm}", pct(r.rate), f"sim_cond_power.csv | s3, M2-O contrast t, {cell('full', d, J, 200, 0.05)}"
              " | rate")
        if nm == "EightFifteen":
            M.add("CondPowEightFifteenLo", pct(r.lo), "same row | lo")
            M.add("CondPowEightFifteenHi", pct(r.hi), "same row | hi")
    four = s3[s3.cell_id.str.contains(",J=4,")]
    M.add("CondPowFourTestableMax", pct(four.testable_fraction.max()),
          "sim_cond_power.csv | s3, M2-O contrast t, J = 4 | testable_fraction | max")
    for nm, d in [("Fifteen", 0.15), ("Twenty", 0.2)]:
        r = one(tr, cell_id=cell("full", d, 16, 200, 0.05))
        M.add(f"CondTreatSixteen{nm}", pct(r.rate), f"sim_cond_power.csv | s3, M2-O TREAT, "
              f"{cell('full', d, 16, 200, 0.05)} | rate")
    r = one(tr, cell_id=cell("full", 0.15, 8, 200, 0.05))
    M.add("CondTreatEightFifteen", pct(r.rate), f"sim_cond_power.csv | s3, M2-O TREAT, {cell('full', 0.15, 8, 200, 0.05)}"
          " | rate")
    M.add("CondTreatEightFifteenLo", pct(r.lo), "same row | lo")
    M.add("CondTreatEightFifteenHi", pct(r.hi), "same row | hi")
    for J in (8, 16):
        r = one(tr, cell_id=f"arm=boundary,delta_1=0.1,J={J},nbar=200,tau=0.05")
        nm = {8: "Eight", 16: "Sixteen"}[J]
        M.add(f"CondTreatBoundary{nm}", pct(r.rate), f"sim_cond_power.csv | s3, M2-O TREAT, boundary J={J} | rate")
        M.add(f"CondTreatBoundary{nm}Hi", pct(r.hi), "same row | hi")
        if J == 8:
            M.add("CondTreatBoundaryEightLo", pct(r.lo), "same row | lo")
    bt = tr[tr.cell_id.str.startswith("arm=boundary")]
    M.add("CondTreatBoundaryTrueMin", dec(bt.true_delta.min(), 3), "sim_cond_power.csv | s3, M2-O TREAT, boundary arm "
          "| true_delta | min")
    M.add("CondTreatBoundaryTrueMax", dec(bt.true_delta.max(), 3), "same rows | true_delta | max")
    r = one(s3, cell_id=cell("half", 0.15, 8, 200, 0.05))
    M.add("CondPowHalfEight", pct(r.rate), f"sim_cond_power.csv | s3, M2-O contrast t, {cell('half', 0.15, 8, 200, 0.05)}"
          " | rate")
    M.add("CondPowHalfTrue", dec(r.true_delta, 3), "same row | true_delta (scale O)")
    hi = s3[s3.cell_id.str.startswith("arm=full,delta_1=0.2,") & s3.cell_id.str.endswith("nbar=200,tau=0.05")]
    if set(hi.pair) != {"high"}:
        raise RuntimeError("the delta_1 = 0.2 power cells are not all at the high detection pair")
    M.add("CondPowDeltaHigh", "0.20", "sim_cond_power.csv | s3 cell_id delta_1 of the panel C points at the high "
          "detection pair (rows of CondPowTwentyTau)")
    M.add("CondPowTwentyTau", dec(hi.tau.max(), 2), "sim_cond_power.csv | s3, M2-O contrast t, arm=full, delta_1=0.2, "
          "nbar=200, tau=0.05 (pair high) | tau (realized scale-O heterogeneity) | max")
    M.add("CondPowCells", integer(pw[pw.scenario == "s3"].cell_id.nunique()),
          "sim_cond_power.csv | s3 | distinct cell_id (run cells)")
    cov = s3[s3.n >= 100].coverage
    M.add("CondPowCovMin", pct(cov.min()), "sim_cond_power.csv | s3, M2-O contrast t, n >= 100 | coverage | min")
    M.add("CondPowCovMax", pct(cov.max()), "same rows | coverage | max")

    # --- latent null with marginal differences (S1) and attenuation
    sc = T["scale"]
    for nm, cid in [("Det", "factor=i,rho0=0.3"), ("Spread", "factor=iii,rho0=0"), ("Base", "factor=baseline,rho0=0.3")]:
        for mn, meth in [("Donor", "M2-O contrast t"), ("Within", "M0b"), ("Depth", "M2-D contrast t"),
                         ("Latent", "M2-L contrast t")]:
            r = one(sc, cell_id=cid, method=meth)
            M.add(f"CondLat{nm}{mn}", pct(r.rate), f"sim_cond_scale.csv | {cid}, {meth} | rate")
        r = one(sc, cell_id=cid, method="M2-O contrast t")
        M.add(f"CondLat{nm}True", dec(r.true_delta, 3), f"sim_cond_scale.csv | {cid}, M2-O contrast t | true_delta")
        M.add(f"CondLat{nm}Cov", pct(r.coverage), "same row | coverage")
    r = one(sc, cell_id="factor=iv,rho0=0", method="M2-O contrast t")
    M.add("CondLatSdDonor", pct(r.rate), "sim_cond_scale.csv | factor=iv,rho0=0 (latent sigma doubled in state 1), "
          "M2-O contrast t | rate")
    M.add("CondLatSdDonorLo", pct(r.lo), "same row | lo")
    M.add("CondLatSdDonorHi", pct(r.hi), "same row | hi")
    M.add("CondLatSdTrue", dec(r.true_delta, 3), "same row | true_delta")
    r = one(sc, cell_id="factor=baseline,rho0=0.3", method="M2-O contrast t")
    M.add("CondAttObs", dec(r.true_mu, 3), "sim_cond_scale.csv | factor=baseline,rho0=0.3, M2-O contrast t | true_mu "
          "(scale-O Fisher z of state 1)")
    M.add("CondAttPred", dec(r.e6_z, 3), "same row | e6_z (Proposition 2 curve, Fisher z)")
    rl = one(sc, cell_id="factor=baseline,rho0=0.3", method="M2-L contrast t")
    M.add("CondAttLatentScale", dec(math.tanh(rl.true_mu), 3),
          "sim_cond_scale.csv | factor=baseline,rho0=0.3, M2-L contrast t | tanh(true_mu) (rho_lambda)")
    M.add("CondAttRho", "0.3", "sim_cond_scale.csv | cell factor=baseline,rho0=0.3 | rho0 of the cell id")

    # --- mixture null (S2)
    mx = T["mixture"]
    r = one(mx, scenario="s2", cell_id="Delta_mix=1.0", method="M0", unit="state 2")
    M.add("CondMixPooledTwo", pct(r.rate), "sim_cond_mixture.csv | s2, Delta_mix=1.0, M0, state 2 | rate")
    M.add("CondMixRS", dec(r.r_s_mean, 3), "same row | r_s_mean (between-state term of the comparator pool)")
    r = one(mx, scenario="s2", cell_id="Delta_mix=1.0", method="M0", unit="state 1")
    M.add("CondMixPooledOne", pct(r.rate), "sim_cond_mixture.csv | s2, Delta_mix=1.0, M0, state 1 | rate")
    x = mx[(mx.scenario == "s2") & (mx.method == "M2-O contrast t")]
    M.add("CondMixDonorMin", pct(x.rate.min()), "sim_cond_mixture.csv | s2, M2-O contrast t | rate | min")
    M.add("CondMixDonorMax", pct(x.rate.max()), "same rows | rate | max")

    # --- cluster-then-test (S6)
    cl = T["cluster"]
    for nm, arm in [("Without", "without"), ("With", "with")]:
        cid = f"Delta_ab=1.0,arm={arm},rho0=0"
        rc = one(cl, cell_id=cid, method="M2-O contrast t", analysis="cluster")
        ro = one(cl, cell_id=cid, method="M2-O contrast t", analysis="oracle")
        rd = one(cl, cell_id=cid, method="cluster minus oracle")
        M.add(f"CondClust{nm}", pct(rc.rate), f"sim_cond_cluster.csv | {cid}, M2-O contrast t, cluster | rate")
        M.add(f"CondClust{nm}Oracle", pct(ro.rate), f"sim_cond_cluster.csv | {cid}, M2-O contrast t, oracle | rate")
        M.add(f"CondClust{nm}Diff", pct(rd.rate), f"sim_cond_cluster.csv | {cid}, cluster minus oracle | rate")
        M.add(f"CondClust{nm}DiffLo", pct(rd.lo, 1), "same row | lo")
        M.add(f"CondClust{nm}DiffHi", pct(rd.hi), "same row | hi")
    dd = cl[cl.method == "cluster minus oracle"]
    M.add("CondClustCells", integer(len(dd)), "sim_cond_cluster.csv | method cluster minus oracle | count of cells")
    M.add("CondClustDiffMin", pct(dd.rate.min(), 1), "same rows | rate (paired difference) | min, percentage points")
    M.add("CondClustDiffMax", pct(dd.rate.max(), 1), "same rows | rate (paired difference) | max, percentage points")
    M.add("CondClustAbove", integer((dd.label == "above").sum()), "same rows | label == above | count")
    M.add("CondClustBelow", integer((dd.label == "below").sum()), "same rows | label == below | count")
    big = dd.loc[dd.rate.idxmax()]
    if big.cell_id != "Delta_ab=1.0,arm=without,rho0=0.3":
        raise RuntimeError("the largest cluster-then-test difference moved; the prose names its cell")
    rc = one(cl, cell_id=big.cell_id, method="M2-O contrast t", analysis="cluster")
    ro = one(cl, cell_id=big.cell_id, method="M2-O contrast t", analysis="oracle")
    M.add("CondClustBigCluster", pct(rc.rate), f"sim_cond_cluster.csv | {big.cell_id}, M2-O contrast t, cluster | rate")
    M.add("CondClustBigOracle", pct(ro.rate), f"sim_cond_cluster.csv | {big.cell_id}, M2-O contrast t, oracle | rate")
    M.add("CondClustBigTrue", dec(ro.true_delta, 3), "same row | true_delta (oracle states, scale O)")
    sm = dd.loc[dd.rate.idxmin()]
    if sm.cell_id != "Delta_ab=1.0,arm=with,rho0=0.3":
        raise RuntimeError("the smallest cluster-then-test difference moved; the prose names its cell")
    mis = cl[cl.method == "misclassification"]
    M.add("CondClustMisMin", pct(mis.rate.min()), "sim_cond_cluster.csv | misclassification | rate | min")
    M.add("CondClustMisMax", pct(mis.rate.max()), "same rows | rate | max")

    # --- compositional, run and misspecification arms
    cp = T["comp"]
    x = cp[(cp.method == "M2-O contrast t") & (cp.analysis == "lib_nondom")]
    M.add("CondCompDonorMin", pct(x.rate.min()), "sim_cond_comp.csv | M2-O contrast t, lib_nondom | rate | min")
    M.add("CondCompDonorMax", pct(x.rate.max()), "same rows | rate | max")
    x = cp[(cp.method == "M0b") & (cp.analysis == "lib_nondom")]
    M.add("CondCompWithinMin", pct(x.rate.min()), "sim_cond_comp.csv | M0b, lib_nondom | rate | min")
    M.add("CondCompWithinMax", pct(x.rate.max()), "same rows | rate | max")
    x = cp[(cp.method == "M2-O contrast t") & (cp.analysis == "lib_all")]
    M.add("CondCompAllDonorMin", pct(x.rate.min()), "sim_cond_comp.csv | M2-O contrast t, lib_all | rate | min")
    M.add("CondCompAllDonorMax", pct(x.rate.max()), "same rows | rate | max")
    M.add("CondCompAllTrueMin", dec(x.true_delta.min(), 3), "same rows | true_delta (scale O, lib_all analysis) | min")
    M.add("CondCompAllTrueMax", dec(x.true_delta.max(), 3), "same rows | true_delta | max")
    rn = T["run"]
    x = rn[rn.method == "M2-O contrast t"]
    M.add("CondRunDonorMin", pct(x.rate.min()), "sim_cond_run.csv | M2-O contrast t | rate | min")
    M.add("CondRunDonorMax", pct(x.rate.max()), "same rows | rate | max")
    x = rn[rn.method == "M0b"]
    M.add("CondRunWithinMin", pct(x.rate.min()), "sim_cond_run.csv | M0b | rate | min")
    M.add("CondRunWithinMax", pct(x.rate.max()), "same rows | rate | max")
    M.add("CondRunConsistent", integer((x.agreement == "consistent").sum()),
          "sim_cond_run.csv | M0b | agreement == consistent | count")
    M.add("CondRunCells", integer(len(x)), "sim_cond_run.csv | M0b | count of cells")
    ms = size[(size.scenario == "misspec") & (size.method == "M2-O contrast t")]
    M.add("CondMisDonorMin", pct(ms.rate.min()), "sim_cond_size.csv | misspec, M2-O contrast t | rate | min")
    M.add("CondMisDonorMax", pct(ms.rate.max()), "same rows | rate | max")

    # --- variance calibration (D-var)
    vc = T["varcal"]
    for nm, meth in [("Raw", "jackknife before floor"), ("Floor", "jackknife"), ("Inv", "1/(n - 3)"),
                     ("Fieller", "1.06/(n - 3)")]:
        x = vc[(vc.method == meth) & (vc.scale == "O")].ratio
        M.add(f"CondVar{nm}Med", dec(x.median(), 2), f"sim_cond_varcal.csv | method {meth}, scale O | ratio | median")
        M.add(f"CondVar{nm}Min", dec(x.min(), 2), "same rows | ratio | min")
        M.add(f"CondVar{nm}Max", dec(x.max(), 2), "same rows | ratio | max")
    x = vc[(vc.method == "1/(n - 3)") & (vc.scale == "O")]
    lo_row = x.loc[x.ratio.idxmin()]
    M.add("CondVarInvFMax", dec(1.0 / lo_row.ratio, 2), f"sim_cond_varcal.csv | method 1/(n - 3), scale O, smallest "
          f"ratio (cell {lo_row.cell_id}) | 1 / ratio (variance factor f)")
    M.add("CondVarInvFMaxDet", dec(float(lo_row.d_a), 2), "same row | d_a (detection of both genes, = d_b)")
    if float(lo_row.d_a) != float(lo_row.d_b):
        raise RuntimeError("the prose names one detection for both genes")
    M.add("CondVarInvFMaxRho", re.search(r"rho=([\d.]+)", lo_row.cell_id).group(1), "same row | rho of cell_id")
    x = vc[(vc.method == "1/(n - 3)") & (vc.scale == "L")].ratio
    M.add("CondVarInvLMed", dec(x.median(), 2), "sim_cond_varcal.csv | method 1/(n - 3), scale L | ratio | median")
    M.add("CondVarCells", integer(vc.cell_id.nunique()), "sim_cond_varcal.csv | distinct cell_id")

    # --- design values quoted in the prose and the figure caption (from the cell ids and R of the tables)
    rhos = sorted(s0.rho0.unique())
    M.add("CondNullRhoList", ", ".join(dec(r, 1) if r else "0" for r in rhos),
          "sim_cond_size.csv | scenario s0 | distinct rho0 of cell_id")
    fig_cells = s0[(s0.J == FIG_J) & (s0.rho0 == FIG_RHO) & (s0.pair == "median") & (s0.method == "M0b")]
    M.add("CondFigJ", integer(FIG_J), "figure panel A: s0 cells with J = <n> (cell_id)")
    M.add("CondFigRho", dec(FIG_RHO, 1), "figure panel A: s0 cells with rho0 = <x> (cell_id)")
    M.add("CondFigRmain", integer(fig_cells[fig_cells.tau < 0.2].R.max()),
          "sim_cond_size.csv | s0 cells of panel A with tau <= 0.10 | R")
    M.add("CondFigRtau", integer(fig_cells[fig_cells.tau == 0.2].R.max()),
          "sim_cond_size.csv | s0 cells of panel A with tau = 0.20 | R")
    M.add("CondFigTauMax", dec(fig_cells.tau.max(), 2), "sim_cond_size.csv | s0 cells of panel A | tau | max")
    pcells = pw[(pw.scenario == "s3") & pw.cell_id.str.contains(f"nbar={POW_NBAR},tau={POW_TAU}") &
                pw.cell_id.str.startswith("arm=full")]
    M.add("CondPowNbar", integer(POW_NBAR), "power cells of panel C and of the prose: nbar of cell_id")
    M.add("CondPowTau", POW_TAU, "power cells of panel C and of the prose: tau of cell_id")
    M.add("CondPowR", integer(pcells.R.max()), "sim_cond_power.csv | s3 power cells of panel C | R")
    M.add("CondPowJLow", integer(POW_J_LOW), "sim_cond_power.csv | s3 cell_id J of the rows CondPowEight...")
    M.add("CondPowJHigh", integer(POW_J_HIGH), "sim_cond_power.csv | s3 cell_id J of the rows CondPowSixteen...")
    M.add("CondPowJFour", integer(POW_J_FOUR), "sim_cond_power.csv | s3 cell_id J of the rows of CondPowFourTestableMax")
    M.add("CondPowDeltaLow", POW_DELTA_LOW, "sim_cond_power.csv | s3 cell_id delta_1 of the rows CondPow...Five")
    M.add("CondPowDeltaMid", POW_DELTA_MID, "sim_cond_power.csv | s3 cell_id delta_1 of the rows CondPow...Fifteen")
    targets = sorted({float(x) for x in pw[pw.scenario == "s3"].cell_id.str.extract(r"delta_1=([\d.]+)")[0]})
    planned = key_number("sim", "cond_s3", r"delta_1 in \{([0-9., ]+)\}")
    top = max(float(t) for t in planned.split(","))
    M.add("CondPowDeltaTop", dec(top, 2), "PRESPECIFIED sim.cond_s3: largest planned delta_1 (not run: unreachable)")
    if top in targets and not pw[(pw.scenario == "s3") & pw.cell_id.str.contains(f"delta_1={top}")].empty:
        raise RuntimeError("the largest power target was run; the prose says it was not")
    M.add("CondFdrEffMid", "0.2", "sim_cond_fdr.csv | effect 0.2 (rows of CondFdrPowerTwo)")
    M.add("CondFdrEffHigh", "0.3", "sim_cond_fdr.csv | effect 0.3 (rows of CondFdrPowerThree)")
    e1c = so[(so.entry == 1) & so.cell_id.notna()]
    rungs = sorted({int(c.split("=")[1]) for c in e1c.clause if c.startswith("rung")})
    checks = sorted({int(c.split("=")[1]) for c in e1c.clause if c.startswith("check")})
    M.add("CondJminRungList", ", ".join(map(str, rungs)), "sim_cond_switch_outcomes.csv | entry 1 | J of the rung clauses")
    M.add("CondJminCheckList", ", ".join(map(str, checks)), "sim_cond_switch_outcomes.csv | entry 1 | J of the check "
          "clauses")
    M.add("CondMinDecided", integer(MIN_DECIDED), "display rule: strict-null cells with at least this many decided "
          "replicates enter the summaries CondNullDonor...")
    M.add("CondLatRho", "0.3", "sim_cond_scale.csv | cell factor=i,rho0=0.3 (rows of CondLatDet...)")
    M.add("CondClustK", key_number("sim", "cond_s6", r"k-means with k = (\d+)"),
          "PRESPECIFIED sim.cond_s6: k of k-means")

    # --- generator and truth constants quoted in the supplement (PRESPECIFIED)
    gen = ("sim", "cond_generator")
    M.add("CondUnitSD", key_number(*gen, r"LogNormal\(0, ([0-9.]+)\)"),
          "PRESPECIFIED sim.cond_generator: cells per unit n = min(cap, max(min, round(nbar LogNormal(0, <x>))))")
    M.add("CondGHNodes", key_number(*gen, r"(\d+)-node Gauss-Hermite"),
          "PRESPECIFIED sim.cond_generator: Gauss-Hermite nodes of the gene calibration")
    M.add("CondSigmaLo", key_number(*gen, r"sigma_g in \[([0-9.]+), ([0-9.]+)\]"),
          "PRESPECIFIED sim.cond_generator: bisection range of sigma_g, lower end")
    M.add("CondSigmaHi", key_number(*gen, r"sigma_g in \[([0-9.]+), ([0-9.]+)\]", 2),
          "PRESPECIFIED sim.cond_generator: bisection range of sigma_g, upper end")
    M.add("CondRedrawMax", key_number(*gen, r"at most ([0-9,]+) times").replace(",", "{,}"),
          "PRESPECIFIED sim.cond_generator: redraws of a unit that fails block detection")
    M.add("CondLowPctile", key_number(*gen, r"'low' = the (\d+)th and 'high' = the (\d+)th"),
          "PRESPECIFIED sim.cond_generator: percentile of the low detection pair")
    M.add("CondHighPctile", key_number(*gen, r"'low' = the (\d+)th and 'high' = the (\d+)th", 2),
          "PRESPECIFIED sim.cond_generator: percentile of the high detection pair")
    M.add("CondAlphaSD", key_number(*gen, r"alpha_jg ~ N\(0, ([0-9.]+)\^2\)"),
          "PRESPECIFIED sim.cond_generator: SD of the donor mean effects alpha_jg")
    tru = ("sim", "cond_truth")
    M.add("CondTruthDonors", key_number(*tru, r"(\d+) donors, doubled \(up to ([0-9,]+)\)"),
          "PRESPECIFIED sim.cond_truth: initial truth donors")
    M.add("CondTruthDonorsMax", key_number(*tru, r"(\d+) donors, doubled \(up to ([0-9,]+)\)", 2).replace(",", "{,}"),
          "PRESPECIFIED sim.cond_truth: largest number of truth donors")
    M.add("CondTruthSE", key_number(*tru, r"differences, is <= ([0-9.]+)"),
          "PRESPECIFIED sim.cond_truth: Monte Carlo SE bound of each true contrast")
    M.add("CondTruthCells", key_number(*tru, r"one ([0-9,]+)-cell unit per donor").replace(",", "{,}"),
          "PRESPECIFIED sim.cond_truth: cells of a truth unit")
    return M, ctx


# ----------------------------------------------------------------------------------------------- figure


def build_figure(T: dict) -> None:
    s0, pl, pw = T["s0"], T["plasmode"], T["power"]
    fig = S.new_figure(S.FULL_W_CM, 6.2)
    import matplotlib as mpl
    mpl.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.labelsize": 8})
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.0])
    axa, axb, axc = (fig.add_subplot(gs[0, i]) for i in range(3))

    # (a) strict null, J = 16, rho0 = 0.3, median pair: size against cells per unit
    taus = [0.0, 0.05, 0.1, 0.2]
    sub = s0[(s0.J == FIG_J) & (s0.rho0 == FIG_RHO) & (s0.pair == "median")]
    nbars = [50, 200, 800]
    for i, tau in enumerate(taus):
        st = S.series(i)
        cells = sub[sub.tau == tau]
        w = cells[cells.method == "M0b"].set_index("nbar").loc[nbars]
        d = cells[cells.method == "M2-O contrast t"].set_index("nbar").loc[nbars]
        x = np.array(nbars, dtype=float)
        axa.plot(x, w.predicted, color=st["color"], linestyle=st["linestyle"], linewidth=0.9, marker=None)
        axa.errorbar(x, w.rate, yerr=[w.rate - w.lo, w.hi - w.rate], color=st["color"], marker=st["marker"],
                     linestyle="none", markersize=3.8, elinewidth=0.7)
        axa.errorbar(x * 1.12, d.rate, yerr=[d.rate - d.lo, d.hi - d.rate], color=st["color"],
                     marker=st["marker"], markerfacecolor="white", linestyle="none", markersize=3.8,
                     elinewidth=0.7)
        lab = r"$\tau=$" + dec(tau, 2) if i == len(taus) - 1 else dec(tau, 2)
        ytext = float(w.predicted.loc[800]) + (0.012 if tau == 0 else 0.0)
        axa.text(1200, ytext, lab, color=st["color"], fontsize=8, va="center", ha="left")
    axa.axhline(float(P["shared"]["alpha"]), **S.REFERENCE)
    axa.set_xscale("log")
    axa.set_xlim(38, 3600)
    axa.set_xticks(nbars)
    axa.set_xticklabels([str(n) for n in nbars])
    axa.minorticks_off()
    axa.set_xlabel(r"mean cells per unit $\bar n$ (log scale)")
    axa.set_ylabel("rejection rate under the strict null")
    axa.set_ylim(0, 0.85)
    axa.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    h1 = axa.errorbar([], [], yerr=[], color="black", marker="o", linestyle="none", markersize=3.8)
    h2 = axa.errorbar([], [], yerr=[], color="black", marker="o", markerfacecolor="white", linestyle="none",
                      markersize=3.8)
    (h3,) = axa.plot([], [], color="black", linestyle="-", linewidth=0.9)
    axa.legend([h1, h2, h3], ["within-state cell-level test", "donor-level test", "Proposition 1"],
               loc="upper left", handletextpad=0.3, borderaxespad=0.1, handlelength=1.6)
    S.panel_label(axa, "A", dx=-0.2)

    # (b) plasmode on the real design, null arm
    nul = pl[(pl.cell_id == "arm=null") & (pl.band == "all") & (pl.k_class == "all")]
    rows = [("M0", "pooled-cell test"), ("M0b", "within-state\ncell-level test"), ("memento", "memento"),
            ("M2-O contrast t", "donor-level test"), ("M2-O contrast CI", "donor-level interval\nmisses true contrast")]
    y = np.arange(len(rows))[::-1]
    for yi, (meth, lab) in zip(y, rows):
        r = one(nul, method=meth)
        donor = meth.startswith("M2-O")
        col = S.OI["blue"] if donor else "#c0c0c0"
        hatch = "////" if meth == "M2-O contrast CI" else None
        axb.barh(yi, r.rate, height=0.62, color="white" if hatch else col, edgecolor=col if hatch else "none",
                 hatch=hatch, linewidth=0.8)
        axb.errorbar(r.rate, yi, xerr=[[r.rate - r.lo], [r.hi - r.rate]], color="black", elinewidth=0.7,
                     linestyle="none", marker=None, capsize=1.5)
    axb.axvline(float(P["shared"]["alpha"]), **S.REFERENCE)
    axb.set_yticks(y)
    axb.set_yticklabels([lab for _, lab in rows])
    axb.set_xlim(0, 0.8)
    axb.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    axb.set_xlabel("rejection rate of zero (bars) or\nnon-coverage (hatched), real design")
    S.panel_label(axb, "B", dx=-0.62)

    # (c) power, nbar = 200, tau = 0.05
    s3 = pw[pw.scenario == "s3"]
    ds = [0.05, 0.15, 0.2]
    for i, J in enumerate([8, 12, 16]):
        st = S.series(i)
        for meth, ls, face in [("M2-O contrast t", "-", st["color"]), ("M2-O TREAT", "--", "white")]:
            vals = [one(s3, method=meth, cell_id=f"arm=full,delta_1={d},J={J},nbar={POW_NBAR},tau={POW_TAU}")
                    for d in ds]
            axc.plot(ds, [v.rate for v in vals], color=st["color"], marker=st["marker"], linestyle=ls,
                     markerfacecolor=face, markersize=3.8, linewidth=0.9,
                     label=(f"$J={J}$" if meth == "M2-O contrast t" else None))
    axc.axhline(float(P["shared"]["alpha"]), **S.REFERENCE)
    axc.set_xticks(ds)
    axc.set_xticklabels([dec(d, 2) for d in ds])
    axc.set_xlim(0.04, 0.21)
    axc.set_xlabel(r"true contrast $\delta_1$ (scale O, Fisher $z$)")
    axc.set_ylabel("power")
    axc.set_ylim(0, 1.32)
    axc.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axc.text(0.042, 1.31, "solid: test of $\\delta_1=0$\ndashed: TREAT for $|\\delta_1|\\leq m$", fontsize=8,
             va="top", ha="left")
    axc.legend(loc="upper left", bbox_to_anchor=(0.0, 0.875), ncol=3, handlelength=1.4, columnspacing=0.7,
               handletextpad=0.3, borderaxespad=0.0)
    S.panel_label(axc, "C", dx=-0.2)

    problems = S.figure_problems(fig) + S.greyscale_problems(fig)
    if problems:
        print("figure checks:", problems)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    import os
    os.environ["SOURCE_DATE_EPOCH"] = S.SOURCE_DATE_EPOCH
    fig.savefig(FIG_DIR / f"{FIG_NAME}.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
    fig.savefig(FIG_DIR / f"{FIG_NAME}.png", dpi=300, metadata={"Software": None})


# ----------------------------------------------------------------------------------------------- tables


def write_table(name: str, caption: str, label: str, colspec: str, header: list[str], body: list[str],
                note: str | None = None, size: str = r"\footnotesize", sources: str = "", sep: str | None = None) -> None:
    lines = [f"% provenance: paper/sagmb/tables/{name}.tex generated by paper/sagmb/assets/cond.py from {sources}",
             r"\begin{table}[tbp]", r"\centering", size] + ([f"\\setlength{{\\tabcolsep}}{{{sep}}}"] if sep else []) + [
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{colspec}}}", r"\toprule"]
    lines += header
    lines.append(r"\midrule")
    lines += body
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if note:
        lines += [r"\par\smallskip", r"\begin{minipage}{\linewidth}\footnotesize", note, r"\end{minipage}"]
    lines.append(r"\end{table}")
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    (TAB_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n")


def med_range(x: pd.Series) -> str:
    x = x.dropna()
    if len(x) == 0:
        return "--"
    if len(x) == 1:
        return pct(x.iloc[0], 1)
    return f"{pct(x.median(), 1)} [{pct(x.min(), 1)}, {pct(x.max(), 1)}]"


METHOD_NAMES = {
    "M0": "pooled-cell test",
    "M0b": "within-state cell-level test",
    "M1": "cell-level permutation",
    "memento": "memento",
    "PB1": "unweighted donor-level fit",
    "HKSJ": "paired meta-analysis (HKSJ)",
    "M3": "donor sign-flip test",
    "CWB": "cluster wild bootstrap",
    "M2-O contrast t": "donor-level test, scale O",
    "M2-O omnibus": "donor-level omnibus, scale O",
    "M2-O TREAT": "donor-level TREAT, scale O",
    "M2-D contrast t": "donor-level test, scale D",
    "M2-L contrast t": "donor-level test, scale L",
}


def mname(code: str) -> str:
    """Reader-facing name of a method row of the tables (no internal method codes in the paper)."""
    fixed = {"M0": "pooled-cell test", "M0b": "within-state cell-level test", "M1": "cell-level permutation",
             "memento": "memento", "CWB": "cluster wild bootstrap", "PB1": "unweighted donor-level fit",
             "HKSJ": "paired meta-analysis", "M3": "donor sign-flip test",
             "replication count": "donor replication count"}
    if code in fixed:
        return fixed[code]
    m = re.match(r"M2-(O|D|L2|L) (.+)", code)
    if m:
        part = {"contrast t": "test", "contrast CI": "interval", "omnibus region": "omnibus region"}.get(
            m.group(2), m.group(2))
        return f"donor-level {part}, scale {m.group(1)}"
    return code


def tab_methods() -> None:
    B = key_number("sim", "cond_methods", r"B = (\d+), p = \(1 \+ b\)")
    rows = [
        ("pooled-cell test", "cells", r"Fisher $z$ of the Spearman correlation of all cells of state $k$ against all "
         r"cells of the other states, variance $1/(n_k-3)+1/(n_{-k}-3)$, normal", "standard"),
        ("within-state cell-level test", "cells", r"$z_k$ against the mean of the other states' $z_l$ with the "
         r"matching sum of $1/(n-3)$ variances, normal", "standard"),
        ("cell-level permutation", "cells", f"permutation of state labels over the pooled cells of states 1 and 2, "
         f"$B={B}$", "comparator"),
        ("memento", "cells, donors", r"method-of-moments differential correlation of raw counts, donor-by-state "
         r"groups with donor indicators \citep{kim2024}", "comparator"),
        ("unweighted donor-level fit", "donor-states", r"ordinary least squares on the donor-state values, CR2, "
         r"Satterthwaite $t$", "comparator"),
        ("paired meta-analysis (HKSJ)", "donors", r"random-effects meta-analysis of paired donor differences, "
         r"Hartung--Knapp--Sidik--Jonkman interval \citep{hartung2001,sidik2002}", "comparator"),
        ("donor sign-flip test", "donors", r"exact sign-flip test of paired donor differences", "comparator"),
        ("cluster wild bootstrap", "donors", r"CR2 Wald omnibus against a null-imposed wild bootstrap clustered on "
         r"donor \citep{cameron2008,webb2023}", "comparator"),
        ("donor-level test (scales O, D, L)", "donor-states", r"weighted fit with moment $\hat\tau^2$, CR2 "
         r"clustered on donor, Satterthwaite $t$, TREAT and HTZ omnibus (Section~\ref{sec:methods-cond})",
         "proposed"),
    ]
    body = [f"{a} & {b} & {c} & {d} \\\\" for a, b, c, d in rows]
    write_table("tabS_cond_methods", "Methods compared in the cell-state simulations. Scale O: rank correlation of "
                "log-normalized counts; scale D: the same after regression on log depth within the block; scale L: "
                "moment estimate of the correlation of the Poisson rates.", "tab:S-cond-methods",
                r"@{}p{3.3cm}p{1.8cm}p{7.6cm}l@{}", [r"Method & Unit & Statistic and reference & Role \\"], body,
                sources="PRESPECIFIED sim.cond_methods, cond.naive_methods, cond.stage2")


def tab_scenarios(ctx: dict, T: dict) -> None:
    cells = ctx["cells"]
    n4a = integer(T["power"][T["power"].scenario == "s4a"].n_edges.max())
    n5 = integer(T["plasmode"].n_profiles.max())
    desc = {
        "s0": ("strict null", r"identical marginals and correlation; $J$, $\bar n$, $\tau$, $\rho_0$, detection"),
        "s1": ("latent null with marginal differences", r"state 1 differs in detection, depth, depth spread or "
               r"latent SD"),
        "s2": ("mixture null", r"both genes shifted in state 1, $\rho_0=0$"),
        "s2b": ("sub-state mixture", r"state 1 a donor-varying mixture of two sub-states"),
        "s3": ("power", r"latent effect giving a scale-O $\delta_1$; full, half-donor and boundary arms"),
        "s4a": ("multi-edge, shared genes", n4a + r" edges on a bipartite graph with shared TFs and targets"),
        "s4b": ("application-scale multiplicity", r"summary-level, real edge incidence; truth configurations T0--T3"),
        "s5": ("plasmode", n5 + r" real profile edges, real donors, blocks, runs and cell libraries"),
        "s6": ("cluster-then-test", r"states found by $k$-means on simulated expression"),
        "comp": ("compositional", r"a dominant pseudo-gene whose share differs between states"),
        "run": ("run", r"two sequencing runs per unit with run effects"),
        "misspec": ("misspecification", r"zero-inflated counts or gamma latent rates"),
        "dvar": ("variance calibration", r"single blocks; variance estimates against Monte Carlo variance"),
    }
    order = ["s0", "s1", "s2", "s2b", "s3", "s4a", "s4b", "s5", "s6", "comp", "run", "misspec", "dvar"]
    body = []
    for sc in order:
        g = cells[cells.scenario == sc]
        name, d = desc[sc]
        rs = sorted(g.R.unique())
        rtxt = integer(rs[0]) if len(rs) == 1 else f"{integer(rs[0])}--{integer(rs[-1])}"
        body.append(f"{name} & {d} & {integer(len(g))} & {rtxt} & {integer(g.R.sum())} \\\\")
    body.append(r"\midrule")
    body.append(f"all & & {integer(len(cells))} & & {integer(cells.R.sum())} \\\\")
    write_table("tabS_cond_scenarios", "Scenario families of the cell-state simulation: design cells, replicates per "
                "cell and simulated datasets.", "tab:S-cond-scenarios", r"@{}p{3.4cm}p{7.6cm}rrr@{}",
                [r"Scenario & Design & Cells & $R$ per cell & Datasets \\"], body,
                sources="data/sagmb/tables/sim_cond_*.csv (distinct scenario and cell, maximum R)")


def tab_null(T: dict) -> None:
    s0 = T["s0"]
    meths = ["M0", "M0b", "M2-O contrast t", "M2-O omnibus"]
    body = []
    for J in sorted(s0.J.unique()):
        x = s0[s0.J == J]
        vals = []
        for m in meths:
            y = x[(x.method == m) & (x.n >= MIN_DECIDED)]
            vals.append(med_range(y.rate))
        d = x[(x.method == "M2-O contrast t") & (x.n >= MIN_DECIDED)]
        cov = med_range(d.coverage)
        tf = x[x.method == "M2-O contrast t"].testable_fraction
        ncell = x.cell_id.nunique()
        body.append(f"{J} & {ncell} & " + " & ".join(vals) + f" & {cov} & {pct(tf.median(), 1)} \\\\")
    j4 = int(s0.J.min())
    note = (f"Median [range] over the cells with at least {MIN_DECIDED} decided replicates, in percent. Rates of the "
            f"donor-level test count only testable replicates ($\\nu\\geq {DF_MIN}$), except in the $J={j4}$ cells of "
            f"the donor-minimum rule, where no contrast reaches the floor and the test is read at any $\\nu$. "
            f"Testable: median share of replicates with $\\nu\\geq {DF_MIN}$. A dash: no cell with {MIN_DECIDED} "
            f"decided replicates.")
    write_table("tabS_cond_null", "Strict null: size of the cell-level and donor-level tests and coverage of the "
                "donor-level 95\\% interval, by donors per state $J$.", "tab:S-cond-null",
                r"@{}rrlllllr@{}",
                [r"$J$ & Cells & Pooled-cell & Within-state cell & Donor-level $t$ & Donor omnibus & "
                 r"Coverage & Testable \\"], body, note=note, size=r"\scriptsize", sep="4pt",
                sources="sim_cond_size.csv (scenario s0)")

    # comparators
    meths = ["M1", "memento", "PB1", "HKSJ", "M3", "CWB"]
    body = []
    for J in sorted(s0.J.unique()):
        x = s0[s0.J == J]
        vals = [med_range(x[(x.method == m) & (x.n >= MIN_DECIDED)].rate) for m in meths]
        body.append(f"{J} & " + " & ".join(vals) + " \\\\")
    sub = s0[s0.method.isin(["M1", "memento"])]
    nb, js = set_text(sorted(sub.nbar.unique())), set_text(sorted(sub.J.unique()))
    a = key_number("shared", "alpha", r"([0-9.]+)") if isinstance(P["shared"]["alpha"], str) else P["shared"]["alpha"]
    write_table("tabS_cond_null_comp", "Strict null: size of the comparator methods by donors per state $J$ "
                f"(median [range] over cells with at least {MIN_DECIDED} decided replicates, percent).",
                "tab:S-cond-null-comp", r"@{}rllllll@{}",
                [r"$J$ & Cell permutation & memento & Unweighted fit & HKSJ & Sign-flip & Wild bootstrap \\"], body,
                size=r"\scriptsize",
                note=(f"The cell-level permutation and memento were run in the cells with $\\bar n={nb}$ and "
                      f"$J$ of {js} only. The donor sign-flip test cannot reach $p<{a}$ with few donors "
                      r"(minimum $p=2^{1-J'}$)."), sources="sim_cond_size.csv (scenario s0)")


def tab_formula(T: dict) -> None:
    s0 = T["s0"]
    f = s0[s0.method == "M0b"]
    body = []
    for tau in sorted(f.tau.unique()):
        x = f[f.tau == tau]
        diff = x.rate - x.predicted
        body.append(f"{dec(tau, 2)} & {len(x)} & {med_range(x.rate)} & {med_range(x.predicted)} & "
                    f"{pct(diff.median(), 1)} & {(x.agreement == 'consistent').sum()} & "
                    f"{(x.agreement == 'formula under-predicts').sum()} & "
                    f"{(x.agreement == 'formula over-predicts').sum()} \\\\")
    rn = T["run"]
    for meth, lab in [("M0b", "run arm, within-state test"), ("run-split placebo", "run arm, run-split placebo")]:
        x = rn[rn.method == meth]
        diff = x.rate - x.predicted
        body.append(f"\\multicolumn{{1}}{{l}}{{{lab}}} & {len(x)} & {med_range(x.rate)} & {med_range(x.predicted)} & "
                    f"{pct(diff.median(), 1)} & {(x.agreement == 'consistent').sum()} & "
                    f"{(x.agreement == 'formula under-predicts').sum()} & "
                    f"{(x.agreement == 'formula over-predicts').sum()} \\\\")
    write_table("tabS_cond_formula", "Size of the within-state cell-level test observed in the strict null and the "
                "run arm against the size predicted by Proposition~\\ref{prop:cond-size}.", "tab:S-cond-formula",
                r"@{}lrllrrrr@{}",
                [r"$\tau$ & Cells & Observed & Predicted & Difference & Consistent & Under & Over \\"], body,
                size=r"\scriptsize",
                note=(r"Percent; median [range] over cells. Consistent: the Monte Carlo interval of the observed size "
                      r"overlaps the prediction band (the formula evaluated with $f=1$ and $f="
                      + key_number("cond", "size_formula", r"f = ([0-9.]+) at moderate correlation") + r"$); under (over): "
                      r"the observed size lies above (below) the band. Predictions use the realized cell counts, the "
                      r"calibrated $\tau$, its shared part $\tau_b$ and, in the run arm, $\tau_{\mathrm{run}}$."),
                sources="sim_cond_size.csv (s0, M0b), sim_cond_run.csv")


def tab_rules(T: dict) -> None:
    so = T["switch_out"]
    e1 = so[(so.entry == 1) & so.cell_id.notna()]
    body = []
    for clause in ["rung J = 4", "rung J = 8", "rung J = 12", "check J = 5", "check J = 16"]:
        x = e1[e1.clause == clause]
        i = x.upper.idxmax()
        body.append(f"{clause.replace('J = ', '$J=')}$ & {len(x)} & {(x['pass'] == 'pass').sum()} & "
                    f"{pct(x.rate.max(), 1)} & {dec(x.upper.max(), 3)} & {tex_escape(x.loc[i, 'cell_id'])} \\\\")
    jmin = int(float(so[so.entry == 1].value.dropna().iloc[0]))
    mc = key_number("shared", "mc_interval", r"Monte Carlo (\d+)% CI")
    lim = key_number("cond", "j_min_rule", r"is <= ([0-9.]+)")
    note = (f"Criterion of every cell: Clopper--Pearson {mc}\\% upper limit \\citep{{clopper1934}} of the size of the donor-level contrast "
            f"test $\\leq {lim}$ with at least half of the "
            f"replicates decided; {r_text(e1)} per cell. Outcome: $J_{{\\min}}={jmin}$. Rungs are read in the order "
            f"of $J$; the checks enter no rung.")
    write_table("tabS_cond_jmin", "Rule for the minimum number of donors per state: cells per rung and check, "
                "passing cells, largest size and largest upper limit.", "tab:S-cond-jmin", r"@{}lrrrrl@{}",
                [r"Rung or check & Cells & Pass & Largest size (\%) & Largest upper limit & Cell of the largest "
                 r"limit \\"], body, note=note, sources="sim_cond_switch_outcomes.csv (entry 1)")

    e2 = so[(so.entry == 2) & so.cell_id.notna()]
    named = e2[e2.role == "named"]
    body = []
    for _, r in named.iterrows():
        body.append(f"{tex_escape(r.cell_id)} & {integer(r.n)} & {ci(r, lo='lower', hi='upper')} & {r['pass']} \\\\")
    veto = e2[e2.role == "veto"]
    note = (f"Size of the scale-L contrast test of state 1 in percent with its Clopper--Pearson interval \\citep{{clopper1934}}, over the "
            f"replicates in which the scale-L contrast is testable. A named cell passes when the upper limit is at "
            f"most {key_number('cond', 'j_min_rule', r'is <= ([0-9.]+)')}. The {len(veto)} veto cells (strict null, "
            f"$J$ of {set_text(cell_values(veto.cell_id, 'J'))}) vetoed in {(veto['pass'] != 'pass').sum()} cases. "
            f"Outcome: scale L stays "
            f"descriptive ({(named['pass'] == 'fail').sum()} of {len(named)} named cells fail).")
    write_table("tabS_cond_lscale", "Rule for inference on the measurement-corrected scale L: the named cells.",
                "tab:S-cond-lscale", r"@{}lrll@{}", [r"Cell & Testable replicates & Size (\%) & Outcome \\"], body,
                note=note, sources="sim_cond_switch_outcomes.csv (entry 2)")

    e3 = so[(so.entry == 3) & so.cell_id.notna()]
    body = []
    for _, r in e3.iterrows():
        est = r.rate if np.isfinite(r.rate) else r.estimate
        lo, hi = r.lower, r.upper
        val = (f"{pct(est, 2) if np.isfinite(est) else '--'} ({pct(lo, 2)}, {pct(hi, 2)})" if np.isfinite(lo)
               else "--")
        body.append(f"{tex_escape(str(r.clause))} & {tex_escape(str(r.cell_id))} & "
                    f"{integer(r.n) if np.isfinite(r.n) else '--'} & {val} & {tex_escape(str(r.interval))} & "
                    f"{r['pass']} \\\\")
    note = (r"Percent. (i): FWER (T0, T1; Clopper--Pearson \citeyearpar{clopper1934}) or realized FDR (T2, T3; replicate-bootstrap "
            r"percentile interval) of the meaningful calls and of the point-null family; (ii): pooled non-coverage "
            r"of the donor-level interval in the plasmode null arm (Korn--Graubard \citeyearpar{korn1998}, profiles as clusters); (iii): no "
            r"`size not verified' label. Each upper limit must be at most " + limit_pct() + r"\%; the veto fires "
            r"when the lower limit of the omnibus-region non-coverage exceeds " + limit_pct() + r"\%. Outcome: the "
            r"false-discovery statement is made for both families.")
    write_table("tabS_cond_fdrrule", "Rule for the false-discovery statement: clauses and their Monte Carlo limits.",
                "tab:S-cond-fdrrule", r"@{}llrlll@{}",
                [r"Clause & Cell & $n$ & Estimate (interval) & Interval & Outcome \\"], body, note=note,
                sources="sim_cond_switch_outcomes.csv (entry 3)")


def tab_latent(T: dict) -> None:
    sc = T["scale"]
    fac = {"i": "TF detection", "ii": "depth", "iii": "depth spread", "iv": "latent SD", "baseline": "none"}
    body = []
    for cid in sc.cell_id.unique():
        m = re.match(r"factor=(\w+),rho0=([\d.]+)", cid)
        g = sc[sc.cell_id == cid]
        o = one(g, method="M2-O contrast t")
        vals = [ci(one(g, method=mm)) for mm in ["M2-O contrast t", "M2-D contrast t", "M2-L contrast t", "M0b"]]
        mem = g[g.method == "memento"]
        memv = pct(mem.rate.iloc[0], 1) if len(mem) else "--"
        lt = one(g, method="M2-L contrast t").true_delta
        body.append(f"{fac[m.group(1)]} & {m.group(2)} & {dec(o.true_delta, 3)} & {dec(lt, 3)} & " + " & ".join(vals)
                    + f" & {memv} \\\\")
    s1 = re.search(r"J = (\d+), nbar = (\d+), tau = ([0-9.]+)", P["sim"]["cond_s1"])
    note = (f"Rejection rates of the contrast of state 1 in percent with Monte Carlo intervals; $J={s1.group(1)}$, "
            f"$\\bar n={s1.group(2)}$, $\\tau={s1.group(3)}$, {r_text(sc[sc.method.str.startswith('M2-')])}. "
            r"True $\delta$: the true contrast of state 1 on scale O and on scale L. Where "
            r"the true contrast is not zero the rate is a rate of true observed-scale differences at a constant "
            r"latent correlation (artifactual conditionality), not a size.")
    write_table("tabS_cond_latent", "Latent null with marginal differences: state 1 differs from the other states in "
                "one marginal factor at a constant latent correlation $\\rho_0$.", "tab:S-cond-latent",
                r"@{}lrrrllll r@{}",
                [r"Factor & $\rho_0$ & True $\delta^{O}$ & True $\delta^{L}$ & Donor O & Donor D & "
                 r"Donor L & Within-state cell & memento \\"], body, note=note, size=r"\scriptsize", sep="4pt",
                sources="sim_cond_scale.csv")


def tab_power(T: dict) -> None:
    pw = T["power"]
    s3 = pw[pw.scenario == "s3"]
    body = []
    combos = s3[s3.cell_id.str.startswith("arm=full")].cell_id.str.extract(
        r"J=(\d+),nbar=(\d+),tau=([\d.]+)").drop_duplicates().astype({0: int, 1: int, 2: float})
    combos = combos.sort_values([0, 1, 2])
    for J, nbar, tau in combos.itertuples(index=False):
        J, nbar, tau = int(J), int(nbar), float(tau)
        vals = []
        for d in [0.05, 0.15, 0.2]:
            for meth in ["M2-O contrast t", "M2-O TREAT"]:
                cid = f"arm=full,delta_1={d},J={J},nbar={nbar},tau={dec(tau, 2) if tau != 0.1 else '0.1'}"
                g = s3[(s3.cell_id == cid) & (s3.method == meth)]
                vals.append(pct(g.rate.iloc[0], 1) if len(g) and g.n.iloc[0] >= MIN_TESTABLE else "--")
        tf = s3[(s3.cell_id == f"arm=full,delta_1=0.15,J={J},nbar={nbar},tau={'0.1' if tau == 0.1 else '0.05'}") &
                (s3.method == "M2-O contrast t")].testable_fraction
        body.append(f"{J} & {nbar} & {dec(tau, 2)} & " + " & ".join(vals) + f" & {pct(tf.iloc[0], 1)} \\\\")
    body.append(r"\midrule")
    for cid in s3[s3.cell_id.str.startswith("arm=half")].cell_id.unique():
        m = re.search(r"delta_1=([\d.]+),J=(\d+)", cid)
        t = one(s3, cell_id=cid, method="M2-O contrast t")
        tr = one(s3, cell_id=cid, method="M2-O TREAT")
        body.append(f"\\multicolumn{{3}}{{l}}{{half-donor, target {m.group(1)}, $J={m.group(2)}$}} & "
                    f"\\multicolumn{{6}}{{l}}{{true $\\delta_1={dec(t.true_delta, 3)}$: test {pct(t.rate, 1)}, "
                    f"TREAT {pct(tr.rate, 1)}}} & {pct(t.testable_fraction, 1)} \\\\")
    for cid in s3[s3.cell_id.str.startswith("arm=boundary")].cell_id.unique():
        m = re.search(r"J=(\d+)", cid)
        t = one(s3, cell_id=cid, method="M2-O contrast t")
        tr = one(s3, cell_id=cid, method="M2-O TREAT")
        body.append(f"\\multicolumn{{3}}{{l}}{{boundary $\\delta_1=m$, $J={m.group(1)}$}} & "
                    f"\\multicolumn{{6}}{{l}}{{true $\\delta_1={dec(t.true_delta, 3)}$: test {pct(t.rate, 1)}, "
                    f"TREAT size {ci(tr)}}} & {pct(t.testable_fraction, 1)} \\\\")
    full = s3[s3.cell_id.str.startswith("arm=full")]
    bnd = s3[s3.cell_id.str.startswith("arm=boundary")]
    planned = key_number("sim", "cond_s3", r"delta_1 in \{([0-9., ]+)\}")
    top = dec(max(float(t) for t in planned.split(",")), 2)
    note = (r"Power in percent of the donor-level contrast test of $\delta_1=0$ ($t$) and of TREAT for "
            f"$|\\delta_1|\\leq m$, {r_text(full)} per cell (boundary arm {r_text(bnd)}); a dash: fewer than "
            f"{MIN_TESTABLE} testable replicates. Testable: share of replicates with $\\nu\\geq {DF_MIN}$ (at the middle "
            f"target for the main rows). The target {top} is above the attenuation ceiling and was not run.")
    write_table("tabS_cond_power", "Power of the donor-level test by donors per state $J$, cells per unit $\\bar n$, "
                "heterogeneity $\\tau$ and true scale-O contrast $\\delta_1$.", "tab:S-cond-power",
                r"@{}rrrrrrrrrr@{}",
                [r"& & & \multicolumn{2}{c}{$\delta_1=0.05$} & \multicolumn{2}{c}{$\delta_1=0.15$} & "
                 r"\multicolumn{2}{c}{$\delta_1=0.20$} & \\",
                 r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
                 r"$J$ & $\bar n$ & $\tau$ & $t$ & TREAT & $t$ & TREAT & $t$ & TREAT & Testable \\"], body,
                note=note, sources="sim_cond_power.csv (scenario s3)")


def tab_mult(T: dict) -> None:
    fdr = T["fdr"]
    bands_order = [b for b in ["5-7", "8-11", "12-15", "16+"] if b in set(fdr.band.dropna())]
    body = []
    for cell in ["T0", "T1", "T2", "T3"]:
        for fam, lab in [("meaningful", "meaningful calls"), ("stage1", "stage-1 selections"),
                         ("point_null", "point-null family")]:
            g = fdr[(fdr.cell_id == cell) & (fdr.family == fam) & fdr.metric.isin(["FWER", "FDR"])]
            if not len(g):
                continue
            r = g.iloc[0]
            body.append(f"{cell} & {lab} & {r.metric} & {integer(r.R)} & {ci(r, nd=2)} & {dec(r.D_mean, 1)} \\\\")
    body.append(r"\midrule")
    for fam, lab in [("meaningful", "meaningful calls"), ("point_null", "point-null family")]:
        for eff in [0.15, 0.2, 0.3] if fam == "meaningful" else [0.05, 0.2, 0.3]:
            g = fdr[(fdr.cell_id == "T2+T3") & (fdr.family == fam) & (fdr.metric == "power") &
                    (fdr.effect == eff) & (fdr.band == "all")]
            if not len(g):
                continue
            r = g.iloc[0]
            bands = []
            for band in bands_order:
                gb = fdr[(fdr.cell_id == "T3") & (fdr.family == fam) & (fdr.metric == "power") &
                         (fdr.effect == eff) & (fdr.band == band)]
                bands.append(pct(gb.rate.iloc[0], 1) if len(gb) else "--")
            body.append(f"T2+T3 & {lab}, power at $|\\delta|={dec(eff, 2)}$ & power & {integer(r.R)} & {ci(r)} & "
                        f"T3 by donors: {', '.join(bands)} \\\\")
    k4 = P["sim"]["cond_s4b"]
    t1 = re.search(r"T1 (\d+)% of edges with one uniformly drawn eligible state at mu = \+-([0-9.]+)", k4)
    t23 = re.search(r"T2 = T1 plus (\d+)% of edges with one state at mu = \+-([0-9.]+) or \+-([0-9.]+)", k4)
    t3s = key_number("sim", "cond_s4b", r"T3 = T1 plus (\d+)% such edges")
    bands = [b for b in ["5-7", "8-11", "12-15", "16+"] if b in set(fdr.band.dropna())]
    note = (r"Percent. $|E|=" + integer(fdr.n_edges.iloc[0]) + r"$ edges with " + integer(fdr.n_edge_states.iloc[0])
            + f" eligible edge-states (the real incidence at $J_{{\\min}}={int(fdr.j_star.iloc[0])}$). T0: no shift; "
            f"T1: {t1.group(1)}\\% of edges with one state shifted by $\\pm{t1.group(2)}$ (below the margin); T2 and "
            f"T3: T1 plus {t23.group(1)}\\% and {t3s}\\% of edges with one state shifted by $\\pm{t23.group(2)}$ or "
            f"$\\pm{t23.group(3)}$. "
            r"In T0 (all families) and T1 (meaningful calls, stage-1 selections) "
            r"every hypothesis is null and the FDR equals the FWER (Clopper--Pearson \citeyearpar{clopper1934} interval); otherwise the mean "
            r"false-discovery proportion with its replicate-bootstrap interval, and power with the Korn--Graubard "
            r"interval \citep{korn1998}. Calls: mean number of calls per replicate. T3 by donors: power in the edge-state bands of "
            + set_text([b.replace("-", "--").replace("+", " or more") for b in bands]) + " donors.")
    write_table("tabS_cond_mult", "Multiplicity at application scale: error rates and power of the two-stage screen "
                "and of the point-null family.", "tab:S-cond-mult", r"@{}llrrll@{}",
                [r"Truth & Family & Metric & $R$ & Estimate (interval) & Calls \\"], body, note=note,
                size=r"\scriptsize", sources="sim_cond_fdr.csv")

    pw = T["power"]
    a = pw[pw.scenario == "s4a"]
    body = []
    for _, r in a.iterrows():
        ec = r.edge_class if isinstance(r.edge_class, str) else "all null edges"
        m_ec = re.match(r"(sibling_of_)?delta_1=([\d.]+)", ec)
        if m_ec:
            ec = ("sibling of " if m_ec.group(1) else "") + f"$\\delta_1={m_ec.group(2)}$"
        meth = mname(r.method) if not r.method.startswith("M2-O ") or "contrast" in r.method or r.method in (
            "M2-O TREAT", "M2-O omnibus") else r.method.replace("M2-O ", "donor-level ")
        body.append(f"{r.cell_id} & {tex_escape(meth)} & {r.unit} & {ec} & "
                    f"{ci(r)} \\\\")
    ne = {c: integer(a[a.edge_class == c].n_edges.max()) for c in ["delta_1=0.15", "delta_1=0.05"]}
    gk = re.search(r"(\d+) edges on a bipartite graph of (\d+) TFs and (\d+) targets", P["sim"]["cond_s4a"])
    note = (f"Percent. Cell A: every edge null; cell B: {ne['delta_1=0.15']} edges with $\\delta_1=0.15$ and "
            f"{ne['delta_1=0.05']} with $\\delta_1=0.05$ in state 1. A sibling edge shares its target with a non-null "
            r"edge; through the bound on the target's coefficients its true contrast is small but not zero, so its "
            f"rate is not a size. {r_text(a)}.")
    write_table("tabS_cond_multiedge", f"Multi-edge check with shared genes ({gk.group(1)} edges, {gk.group(2)} TFs, "
                f"{gk.group(3)} targets): "
                "per-edge rejection rates and family error rates.", "tab:S-cond-multiedge", r"@{}llllr@{}",
                [r"Cell & Method & Unit & Edge class & Rate (interval) \\"], body, note=note, size=r"\scriptsize",
                sources="sim_cond_power.csv (scenario s4a)")


def tab_plasmode(T: dict) -> None:
    pl = T["plasmode"]
    body = []
    for arm in ["arm=null", "arm=alt", "arm=lung"]:
        g = pl[(pl.cell_id == arm) & (pl.band == "all") & (pl.k_class == "all")]
        for _, r in g.iterrows():
            if r.n_decided == 0:
                continue
            ss = "" if r.state_set == "all" else f" ({r.state_set})"
            lab = r.label if isinstance(r.label, str) else ""
            body.append(f"{arm.split('=')[1]} & {tex_escape(mname(r.method))}{ss} & {integer(r.n)} & {ci(r)} & "
                        f"{tex_escape(lab)} \\\\")
    body.append(r"\midrule")
    g = pl[(pl.cell_id == "arm=null") & (pl.k_class == "all") & (pl.band != "all") &
           pl.method.isin(["M2-O contrast CI", "M2-O contrast t"])]
    for _, r in g.iterrows():
        body.append(f"null, donors {r.band.replace('-', '--').replace('+', ' or more')} & {tex_escape(mname(r.method))} & "
                    f"{integer(r.n)} & {ci(r)} & "
                    f"median $|\\delta|$ {dec(r.true_abs_delta_median, 3)} \\\\")
    shift = key_number("sim", "cond_s5", r"latent Delta = ([0-9.]+) in one uniformly drawn")
    lung_j = key_number("cond", "eligibility", r"all (\d+) donors with a passing block")
    note = (f"Percent. Null arm: constant latent correlation; alternative arm: a latent shift of {shift} in one state; "
            f"lung-like arm: the lung design with {lung_j} donors, in which no donor-level contrast is testable. Rates against "
            r"zero are rates of true observed-scale differences (the true contrasts are not zero), not sizes. "
            r"Contrast CI and omnibus region: non-coverage of the true contrasts. Intervals: Korn--Graubard \citep{korn1998} with the "
            r"profile as cluster. Truth computed per label block as the analysis combines blocks; with truth units "
            r"that pool the libraries of a state the pooled non-coverage reads "
            + pct(T["s5_pooled"].x_r_state.sum() / T["s5_pooled"].m_r.sum(), 1) + r"\%.")
    write_table("tabS_cond_plasmode", f"Plasmode on the real immune design ({integer(pl.n_profiles.max())} profile "
                "edges): rejection rates and "
                "interval non-coverage.", "tab:S-cond-plasmode", r"@{}llrll@{}",
                [r"Arm & Method & $n$ & Rate (interval) & Label \\"], body, note=note, size=r"\scriptsize",
                sources="sim_cond_plasmode.csv, sim_cond_s5_pooled.csv")


def tab_cluster(T: dict) -> None:
    cl = T["cluster"]
    body = []
    for cid in cl.cell_id.unique():
        g = cl[cl.cell_id == cid]
        m = re.match(r"Delta_ab=([\d.]+),arm=(\w+),rho0=([\d.]+)", cid)
        c = one(g, method="M2-O contrast t", analysis="cluster")
        o = one(g, method="M2-O contrast t", analysis="oracle")
        dlt = one(g, method="cluster minus oracle")
        mis = one(g, method="misclassification")
        body.append(f"{m.group(1)} & {m.group(2)} & {m.group(3)} & {ci(c)} & {ci(o)} & {dec(o.true_delta, 3)} & "
                    f"{pct(dlt.rate, 1)} ({pct(dlt.lo, 1)}, {pct(dlt.hi, 1)}) & {pct(mis.rate, 1)} \\\\")
    k6 = P["sim"]["cond_s6"]
    kk = key_number("sim", "cond_s6", r"k-means with k = (\d+)")
    ng = key_number("sim", "cond_s6", r"nbar = \d+, (\d+) genes")
    dab = max(cell_values(cl.cell_id, "Delta_ab"), key=float)
    note = (f"Percent. Cluster: states found by $k$-means ($k={kk}$) on simulated expression of {ng} genes, with (arm "
            r"`with') or without (arm `without') the pair genes; oracle: the true states in the same replicates. "
            f"With $\\Delta_{{ab}}={dab}$ the pair genes are markers of true state 1, and the oracle contrast is not "
            f"zero on scale O (co-detection). Difference: paired, within replicates. {r_text(cl)}.")
    write_table("tabS_cond_cluster", "Cluster-then-test: rejection rates of the donor-level test with clustered and "
                "true states.", "tab:S-cond-cluster", r"@{}rlrlllll@{}",
                [r"$\Delta_{ab}$ & Arm & $\rho_0$ & Cluster states & True states & True $\delta$ & Difference & "
                 r"Misclassified \\"], body, note=note, size=r"\scriptsize", sources="sim_cond_cluster.csv")


def tab_arms(T: dict) -> None:
    mx, cp, rn, size = T["mixture"], T["comp"], T["run"], T["size"]
    body = []
    s2 = mx[mx.scenario == "s2"]
    for cid in s2.cell_id.unique():
        g = s2[s2.cell_id == cid]
        for unit in ["state 1", "state 2"]:
            vals = [ci(one(g, method=mm, unit=unit)) for mm in ["M0", "M0b", "M2-O contrast t"]]
            rs = one(g, method="M0", unit=unit).r_s_mean
            lab = "$\\Delta=" + cid.split("=")[1] + "$"
            body.append(f"mixture null, {lab}, {unit} & " + " & ".join(vals) + f" & {dec(rs, 3)} \\\\")
    body.append(r"\midrule")
    for cid in cp.cell_id.unique():
        for an in ["lib_nondom", "lib_all"]:
            g = cp[(cp.cell_id == cid) & (cp.analysis == an)]
            vals = ["--", ci(one(g, method="M0b")), ci(one(g, method="M2-O contrast t"))]
            lab = "$\\rho_0=" + cid.split("=")[1] + "$"
            depth = "non-dominant" if an == "lib_nondom" else "all-gene"
            td = dec(one(g, method="M2-O contrast t").true_delta, 3)
            body.append(f"compositional, {lab}, {depth} depth & " + " & ".join(vals) + f" & {td} \\\\")
    body.append(r"\midrule")
    for cid in rn.cell_id.unique():
        g = rn[rn.cell_id == cid]
        mm = re.match(r"J=(\d+),nbar=(\d+),tau_run=([\d.]+)", cid)
        lab = f"$J={mm.group(1)}$, $\\bar n={mm.group(2)}$, $\\tau_{{\\mathrm{{run}}}}={mm.group(3)}$"
        vals = [ci(one(g, method="run-split placebo")), ci(one(g, method="M0b")), ci(one(g, method="M2-O contrast t"))]
        body.append(f"run arm, {lab} & " + " & ".join(vals) + " & 0 \\\\")
    body.append(r"\midrule")
    ms = size[size.scenario == "misspec"]
    for cid in ms.cell_id.unique():
        g = ms[ms.cell_id == cid]
        vals = ["--", "--", ci(one(g, method="M2-O contrast t"))]
        mm = re.match(r"arm=(\w+),J=(\d+),rho0=([\d.]+)", cid)
        lab = f"{mm.group(1)}, $J={mm.group(2)}$, $\\rho_0={mm.group(3)}$"
        body.append(f"misspecified, {lab} & " + " & ".join(vals) + " & 0 \\\\")
    s2k = re.search(r"J = (\d+), nbar = (\d+)", P["sim"]["cond_s2"])
    note = (f"Percent with Monte Carlo intervals; $J={s2k.group(1)}$ and $\\bar n={s2k.group(2)}$ unless the row says "
            r"otherwise. Mixture "
            r"null: state 1 shifted in both genes' means by $\Delta$; the pooled-cell comparator of state 2 contains "
            r"the shifted state; $r_S$: the between-state term of that comparator's pooled correlation "
            r"(Proposition~\ref{prop:cond-split}). Compositional: with all-gene depth the estimand moves (true "
            r"$\delta\neq0$). Run arm: first column the run-split placebo. Misspecified: zero-inflated (zip) or gamma "
            r"latent rates.")
    write_table("tabS_cond_arms", "Mixture null, compositional, run and misspecification arms: rejection rates of "
                "the cell-level and donor-level tests.", "tab:S-cond-arms", r"@{}p{5.6cm}llll@{}",
                [r"Arm and cell & Pooled-cell (placebo) & Within-state cell & Donor-level & True $\delta$ or $r_S$ \\"],
                body, note=note, size=r"\scriptsize",
                sources="sim_cond_mixture.csv, sim_cond_comp.csv, sim_cond_run.csv, sim_cond_size.csv")


def tab_substate(T: dict) -> None:
    mx = T["mixture"]
    s2b = mx[mx.scenario == "s2b"]
    body = []
    for cid in s2b.cell_id.unique():
        g = s2b[s2b.cell_id == cid]
        m = re.match(r"Delta_sub=([\d.]+),rho0=([\d.]+),s_pi=([\d.]+)", cid)
        o = one(g, method="M2-O contrast t")
        body.append(f"{m.group(1)} & {m.group(2)} & {m.group(3)} & {dec(o.true_delta, 3)} & {ci(o)} & "
                    f"{ci(one(g, method='M0b'))} & {dec(o.tau2_inflation, 2)} \\\\")
    note = (r"Percent. State 1 is a mixture of two sub-states whose log-means differ by $\Delta_{\mathrm{sub}}$; "
            r"donor $j$'s sub-state share is logistic$(N(0,s_\pi^2))$. The annotated-state contrast contains the "
            r"between-sub-state component (true $\delta\neq0$), so the rates are not sizes. $\hat\tau^2$ ratio: mean "
            r"$\hat\tau^2$ over the calibrated $\tau^2$. $J=" + key_number("sim", "cond_s2b", r"J = (\d+)")
            + r"$, $\bar n=" + key_number("sim", "cond_s2b", r"nbar = (\d+)") + "$, " + r_text(s2b) + ".")
    write_table("tabS_cond_substate", "Sub-state mixture: rejection rates of the state-1 contrast.",
                "tab:S-cond-substate", r"@{}rrrrllr@{}",
                [r"$\Delta_{\mathrm{sub}}$ & $\rho_0$ & $s_\pi$ & True $\delta^{O}$ & Donor-level & Within-state cell"
                 r" & $\hat\tau^2$ ratio \\"], body, note=note, sources="sim_cond_mixture.csv (scenario s2b)")


def tab_dvar(T: dict) -> None:
    vc = T["varcal"]
    body = []
    for meth, lab in [("1/(n - 3)", r"$1/(n-3)$"), ("1.06/(n - 3)", r"$1.06/(n-3)$ \citep{fieller1957}"), ("Bonett-Wright",
                      r"Bonett--Wright \citeyearpar{bonett2000}"), ("jackknife before floor", "grouped jackknife"),
                      ("jackknife", "grouped jackknife, floored")]:
        vals = []
        for scale in ["O", "D", "L"]:
            x = vc[(vc.method == meth) & (vc.scale == scale)].ratio
            vals.append(f"{dec(x.median(), 2)} [{dec(x.min(), 2)}, {dec(x.max(), 2)}]")
        body.append(f"{lab} & " + " & ".join(vals) + " \\\\")
    ids = pd.Series(vc.cell_id.unique())
    ns, rhos = cell_values(ids, "n"), cell_values(ids, "rho")
    npairs = len(cell_values(ids, "pair"))
    note = (r"Ratio of the mean variance estimate to the Monte Carlo variance of the block Fisher $z$; median "
            r"[range] over " + integer(vc.cell_id.nunique()) + f" cells (block sizes {set_text(ns)} cells, {npairs} "
            f"detection pairs, latent correlation {set_text(rhos)}; {r_text(vc)} each). A ratio below one means the "
            r"estimate is too small (anti-conservative tests). The floor is $1/(n-3)$.")
    write_table("tabS_cond_dvar", "Variance calibration of the within-block Fisher $z$ by scale.", "tab:S-cond-dvar",
                r"@{}llll@{}", [r"Variance estimate & Scale O & Scale D & Scale L \\"], body, note=note,
                sources="sim_cond_varcal.csv")


def oc_rows(T: dict, ctx: dict) -> None:
    s0, pl, fdr, pw = T["s0"], T["plasmode"], T["fdr"], T["power"]
    rep = ctx["rep"]
    m = re.match(r"J=(\d+),nbar=(\d+),tau=([\d.]+),rho0=([\d.]+)", rep)
    alpha = _round(as_fraction(P["shared"]["alpha"]) * 100, "1")
    scen = (f"Strict null, $J={m.group(1)}$, $\\bar n={m.group(2)}$, $\\tau={dec(float(m.group(3)), 2)}$, "
            f"$\\rho_0={dec(float(m.group(4)), 1)}$, median detection")
    if not rep.endswith("pair=median"):
        raise RuntimeError("the representative cell is not at the median detection pair")
    r0 = one(s0, method="M0", cell_id=rep)
    r2 = one(s0, method="M2-O contrast t", cell_id=rep)
    nul = pl[(pl.cell_id == "arm=null") & (pl.band == "all") & (pl.k_class == "all")]
    rc = one(nul, method="M2-O contrast CI")
    t3 = one(fdr, cell_id="T3", family="meaningful", metric="FDR")
    share = key_number("sim", "cond_s4b", r"T3 = T1 plus (\d+)% such edges")
    q = _round(as_fraction(key_number("cond", "screen_multiplicity", r"BH at q = ([0-9.]+)")) * 100, "1")
    pcid = f"arm=full,delta_1={POW_DELTA_MID},J={POW_J_LOW},nbar={POW_NBAR},tau={POW_TAU}"
    pw8 = one(pw, scenario="s3", method="M2-O contrast t", cell_id=pcid)
    tr8 = one(pw, scenario="s3", method="M2-O TREAT", cell_id=pcid)
    bcid = f"arm=boundary,delta_1=0.1,J={POW_J_LOW},nbar={POW_NBAR},tau={POW_TAU}"
    trb = one(pw, scenario="s3", method="M2-O TREAT", cell_id=bcid)
    margin = P["shared"]["margins"]["cond_m_fisher_z"]
    def iv(row, nd=None):
        r, a, b = row["rate"], row["lo"], row["hi"]
        if nd is None:
            nd = 2 if max(abs(r), abs(b)) * 100 < 1 and r != 0 else 1
        return f"{pct(r, nd)}\\% ({pct(a, nd)}--{pct(b, nd)})"
    comp = "Cell-state contrasts"
    rows = [
        (comp, scen, "Pooled-cell test", "Size", f"{alpha}\\%", iv(r0)),
        (comp, scen, "Donor-level test", "Size", f"{alpha}\\%", iv(r2)),
        (comp, f"Plasmode on the real design, {integer(rc.n_profiles)} profile pairs", "Donor-level 95\\% interval",
         "Non-coverage of the true contrast", f"{alpha}\\%", iv(rc)),
        (comp, f"{integer(t3.n_edges)} edges, {share}\\% with a large shift", "Two-stage screen",
         "FDR, meaningful calls", f"{q}\\%", iv(t3, 2)),
        (comp, f"Margin boundary $|\\delta_1|=m={margin}$, $J={POW_J_LOW}$, $\\bar n={POW_NBAR}$", "TREAT",
         "Size at the boundary", f"{alpha}\\%", iv(trb)),
        (comp, f"Power, $J={POW_J_LOW}$, $\\bar n={POW_NBAR}$, $\\delta_1={POW_DELTA_MID}$", "Donor-level test",
         "Power", "--", iv(pw8)),
        (comp, f"Power, $J={POW_J_LOW}$, $\\bar n={POW_NBAR}$, $\\delta_1={POW_DELTA_MID}$",
         "TREAT ($|\\delta_1|\\leq m$)", "Power", "--", iv(tr8)),
    ]
    lines = ["% provenance: paper/sagmb/tables/tab_oc_rows_cond.tex generated by paper/sagmb/assets/cond.py from",
             "% sim_cond_size.csv, sim_cond_plasmode.csv, sim_cond_fdr.csv, sim_cond_power.csv (body rows only)"]
    # a scenario repeated from the row above reads 'As above' (keeps the main table short)
    rows = [r if i == 0 or r[1] != rows[i - 1][1] else (r[0], "As above") + tuple(r[2:]) for i, r in enumerate(rows)]
    lines += [" & ".join(r) + r" \\" for r in rows]
    (TAB_DIR / "tab_oc_rows_cond.tex").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------------------- main


def load() -> dict:
    T = {"size": read("sim_cond_size"), "scale": read("sim_cond_scale"), "mixture": read("sim_cond_mixture"),
         "power": read("sim_cond_power"), "cluster": read("sim_cond_cluster"), "comp": read("sim_cond_comp"),
         "run": read("sim_cond_run"), "varcal": read("sim_cond_varcal"), "plasmode": read("sim_cond_plasmode"),
         "fdr": read("sim_cond_fdr"), "s5_pooled": read("sim_cond_s5_pooled"),
         "switch_out": read("sim_cond_switch_outcomes"), "cal": read("sim_cond_calibration")}
    T["s0"] = s0_frame(T["size"])
    return T


def main() -> None:
    global DF_MIN
    DF_MIN = key_number("cond", "stage2", r"nu < (\d+) is 'not testable'")
    T = load()
    M, ctx = build_numbers(T)
    M.write(NUMBERS)
    build_figure(T)
    tab_methods()
    tab_scenarios(ctx, T)
    tab_null(T)
    tab_formula(T)
    tab_rules(T)
    tab_latent(T)
    tab_power(T)
    tab_mult(T)
    tab_plasmode(T)
    tab_cluster(T)
    tab_arms(T)
    tab_substate(T)
    tab_dvar(T)
    oc_rows(T, ctx)
    print(f"wrote {NUMBERS.relative_to(REPO)} ({len(M.items)} macros), figure {FIG_NAME}, tables in "
          f"{TAB_DIR.relative_to(REPO)}")


if __name__ == "__main__":
    main()
