"""Paper assets of the lead-lag component: number macros, the simulation figure and the tables.

Reads only the committed simulation tables ``data/sagmb/tables/sim_leadlag_*.csv`` and constants of the code
(``sagmb.common.PRESPECIFIED``, the module constants of ``sagmb.leadlag``, which follow it, and the pairs per
dataset of the simulation design ``sagmb.sim.leadlag.design``), and writes

* ``paper/sagmb/numbers_leadlag.tex``: one ``\\newcommand{\\Lead...}`` per number of the lead-lag text, each with
  a comment that names its source table, rows and column;
* ``paper/sagmb/figures/fig_leadlag_sim.pdf`` and ``.png`` (300 dpi): the main simulation figure;
* ``paper/sagmb/tables/tabS_leadlag_*.tex``: the supplementary tables (booktabs, full table environments);
* ``paper/sagmb/tables/tab_oc_rows_leadlag.tex``: booktabs body rows of the main table of operating
  characteristics (six columns, no table environment).

Run from the repository root: ``PYTHONPATH=src python paper/sagmb/assets/leadlag.py``.

Conventions.  Rates are printed as percentages with one decimal, ratios and correlations with two or three
decimals, counts with a thin-space thousands separator (``1{,}085``).  Unless a row says otherwise, a rate is the
one of the lag window 0.10, the bandwidth 0.05, the screened pairs, the estimated (gene-split) pseudotime and the
profile-pooled cell; the filters of every macro are written in its comment.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sagmb.common import PRESPECIFIED  # noqa: E402
from sagmb.leadlag import curves as cv  # noqa: E402
from sagmb.leadlag import halfsample as hs  # noqa: E402
from sagmb.leadlag import m10 as m10m  # noqa: E402
from sagmb.leadlag import matching as mt  # noqa: E402
from sagmb.leadlag import naive as nv  # noqa: E402
from sagmb.leadlag import theta as th  # noqa: E402
from sagmb.sim.leadlag import design as sim_design  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
TABLES = REPO / "data" / "sagmb" / "tables"
PAPER = REPO / "paper" / "sagmb"
OUT_NUMBERS = PAPER / "numbers_leadlag.tex"
OUT_FIG = PAPER / "figures" / "fig_leadlag_sim"
OUT_TABLES = PAPER / "tables"

W = 0.1                    # the primary lag window (checked against the window rule's outcome below)
H = 0.05                   # the bandwidth of every primary row
NO_DELAY = ("M_ident", "M_aff", "M_hill02", "M_hill08")
DELAYED = ("M_del002", "M_del005", "M_del010", "M_kin002", "M_kin005")
FIXED_DELAYS = (("M_del002", 0.02), ("M_del005", 0.05), ("M_del010", 0.10))
MECH_ORDER = ("M_flat", "M_ident", "M_aff", "M_hill02", "M_hill08", "M_del002", "M_del005", "M_del010",
              "M_kin002", "M_kin005", "M_unrel")
MECH_NAME = {
    "M_flat": "flat genes", "M_ident": "identical curves", "M_aff": "affine link",
    "M_hill02": r"Hill link, $K=0.2$", "M_hill08": r"Hill link, $K=0.8$",
    "M_del002": r"delay $0.02$", "M_del005": r"delay $0.05$", "M_del010": r"delay $0.10$",
    "M_kin002": r"kinetic delay $0.02$", "M_kin005": r"kinetic delay $0.05$", "M_unrel": "unrelated curves",
}
# Methods of the core design: display name and the row filter of sim_leadlag_core.csv.
CORE_METHODS = {
    "legacy": ("Legacy", dict(method="M1", estimand="D", side="one-sided", Lambda=None, h=None)),
    "velocity": ("Velocity", dict(method="M2", estimand="D", side="one-sided", Lambda=None, h=None)),
    "leap": ("LEAP-style", dict(method="M13", estimand="leap", side="one-sided", Lambda=W, h=None)),
    "shift": ("Shift", dict(method="M4", estimand="theta_P", side="two-sided", Lambda=W, h=H)),
    "iaaft": ("IAAFT", dict(method="M5", estimand="theta_P", side="two-sided", Lambda=W, h=H)),
    "zerophase": ("Zero-phase", dict(method="M5z", estimand="theta_P", side="two-sided", Lambda=W, h=H)),
    "boot": ("Cell boot.", dict(method="M6", estimand="theta_P", side="two-sided", Lambda=W, h=H)),
    "shuffle": ("Cell shuffle", dict(method="M3", estimand="theta_P", side="two-sided", Lambda=W, h=H)),
}
FIG_METHODS = ("legacy", "leap", "zerophase", "boot", "shuffle")
FIG_METHOD_NAME = {"legacy": "legacy shuffle\npipeline", "leap": "LEAP-style\nstatistic",
                   "zerophase": "zero-cross-phase\nsurrogate", "boot": "cell\nbootstrap",
                   "shuffle": "cell-level\nshuffle"}
OFAT_NAME = {
    ("core", "lib_nondom"): "core design",
    ("ofat1", "lib_nondom"): "uniform density",
    ("ofat2", "lib_nondom"): "sparse window",
    ("ofat3", "lib_nondom"): r"$n=1{,}000$ cells",
    ("ofat4", "lib_nondom"): "one donor",
    ("ofat5", "lib_nondom"): "strong donor confounding",
    ("ofat6", "lib_nondom"): r"focal detection $0.10$",
    ("ofat7", "lib_nondom"): "zero inflation",
    ("ofat8", "lib_nondom"): "depth trend along time",
    ("ofat9", "lib_nondom"): "compositional trend",
    ("ofat9", "lib_all"): "same, all-gene library",
}
GLOBAL_CELLS = ("H0_null", "H0_select", "H0_late", "H1_0.02", "H1_0.05", "H1_0.10")
GLOBAL_NAME = {"H0_null": "targets unrelated to the factors", "H0_select": "targets selected for time signal",
               "H0_late": "late-gene targets", "H1_0.02": r"delay $0.02$", "H1_0.05": r"delay $0.05$",
               "H1_0.10": r"delay $0.10$"}
GLOBAL_METHODS = {"M10": "matched test", "M10_TF": "without decoys", "M10_pair": "pair-level replacement",
                  "M10u": "unmatched random genes"}

# ---------------------------------------------------------------------------------------------------------------
# Formatting and the macro registry
# ---------------------------------------------------------------------------------------------------------------

MACROS: list[tuple[str, str, str]] = []


def mac(name: str, value: str, source: str) -> str:
    """Register the macro ``\\name`` with its value and its provenance comment."""
    if not re.fullmatch(r"Lead[A-Za-z]+", name):
        raise ValueError(f"macro name {name!r} must be 'Lead' followed by letters")
    if any(n == name for n, _, _ in MACROS):
        raise ValueError(f"macro {name!r} defined twice")
    MACROS.append((name, value, source))
    return value


def _neg(s: str) -> str:
    return r"\ensuremath{-" + s[1:] + "}" if s.startswith("-") else s


def pct(rate: float) -> str:
    """A rate as a percentage with one decimal."""
    if not np.isfinite(rate):
        raise ValueError("rate is not finite")
    return _neg(f"{100 * rate:.1f}")


def dec(x: float, k: int) -> str:
    return _neg(f"{x:.{k}f}")


def cnt(n: float) -> str:
    """An integer count with the thousands separator of numbers.tex."""
    n = int(round(float(n)))
    s = f"{abs(n):,}".replace(",", "{,}")
    return ("-" if n < 0 else "") + s


def bw(x: float) -> str:
    """A bandwidth or window: two decimals, three when the third is not zero (0.025)."""
    return f"{x:.2f}" if math.isclose(round(x, 2), x) else f"{x:.3f}"


def num(x: float) -> str:
    """A design constant: integers as counts, other values in their shortest decimal form."""
    x = float(x)
    if x == int(x):
        return cnt(x)
    return _neg(f"{x:g}")


# ---------------------------------------------------------------------------------------------------------------
# Tables and row selection
# ---------------------------------------------------------------------------------------------------------------


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / name)


CORE = load("sim_leadlag_core.csv")
OFAT = load("sim_leadlag_ofat.csv")
MIMIC = load("sim_leadlag_mimic.csv")
M10 = load("sim_leadlag_m10.csv")
SIZE = load("sim_leadlag_size_formula.csv")
DIAG = load("sim_leadlag_diagnostics.csv")
OUTC = load("sim_leadlag_switch_outcomes.csv")
INDEG = load("sim_leadlag_m10_indegree.csv")


def sel(df: pd.DataFrame, **kw) -> pd.DataFrame:
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        if v is None:
            m &= df[k].isna()
        elif isinstance(v, float):
            col = pd.to_numeric(df[k], errors="coerce")
            m &= np.isclose(col.fillna(np.inf), v) & col.notna()
        else:
            m &= df[k] == v
    return df[m]


def one(df: pd.DataFrame, **kw) -> pd.Series:
    r = sel(df, **kw)
    if len(r) != 1:
        raise LookupError(f"{len(r)} rows for {kw}")
    return r.iloc[0]


def filt(kw: dict) -> str:
    return ", ".join(f"{k}={'empty' if v is None else v}" for k, v in kw.items())


def core_row(key: str, mech: str, mode: str = "gene-split", quantity: str = "rejection", table=None,
             design: str | None = None, library: str = "lib_nondom") -> tuple[pd.Series, dict]:
    df = CORE if table is None else table
    kw = dict(CORE_METHODS[key][1])
    kw.update(mechanism=mech, mode=mode, quantity=quantity, pair_set="screened", library=library,
              profile=None if mech == "M_flat" else "pooled")
    if design is not None:
        kw["design"] = design
    return one(df, **kw), kw


def mimic_row(design: str, cell: str, quantity: str, mode: str = "gene-split", method: str = "M7",
              halves: str | None = "donor", reference: str | None = "kish", lam: float | None = W,
              estimand: str = "theta_P", curves: str = "adjusted", level: float | None = 0.05) -> tuple[pd.Series, dict]:
    kw = dict(design=design, cell=cell, quantity=quantity, mode=mode, method=method, halves=halves,
              reference=reference, Lambda=lam, estimand=estimand, curves=curves, pair_set="screened", h=H)
    r = sel(MIMIC, **kw)
    if len(r) > 1 and level is not None:
        kw["level"] = level
    return one(MIMIC, **kw), kw


def mcell(profile: str | None, mech: str) -> str:
    return f"mechanism={mech}" if profile is None else f"profile={profile},mechanism={mech}"


def m10_row(cell: str, quantity: str = "rejection", mode: str = "gene-split", method: str = "M10",
            lam: float = W, level: float | None = 0.05) -> tuple[pd.Series, dict]:
    kw = dict(cell=cell, quantity=quantity, mode=mode, method=method, Lambda=lam)
    if quantity == "rejection":
        kw["level"] = level
    return one(M10, **kw), kw


def diag(design: str, quantity: str, mode: str = "gene-split", cell: str | None = None,
         library: str | None = None) -> tuple[pd.Series, dict]:
    kw = dict(design=design, quantity=quantity, mode=mode)
    if cell is not None:
        kw["cell"] = cell
    if library is not None:
        kw["library"] = library
    r = sel(DIAG, **kw)
    if len(r) > 1 and cell is None:
        kw["cell"] = None
    return one(DIAG, **kw), kw


# ---------------------------------------------------------------------------------------------------------------
# Macros
# ---------------------------------------------------------------------------------------------------------------


def macros_constants() -> None:
    sh = PRESPECIFIED["shared"]
    ll = PRESPECIFIED["leadlag"]
    mac("LeadAlphaPct", num(100 * float(sh["alpha"])), "PRESPECIFIED shared.alpha, in percent (nominal level)")
    alpha = float(sh["alpha"])
    mac("LeadConfPct", num(100 * (1 - alpha)), "PRESPECIFIED shared.alpha: confidence level 1 - alpha, in percent")
    mac("LeadBradleyLoPct", num(100 * alpha / 2), "PRESPECIFIED shared.alpha: Bradley band lower end alpha/2, in percent")
    mac("LeadBradleyHiPct", num(100 * 1.5 * alpha), "PRESPECIFIED shared.alpha: Bradley band upper end 1.5 alpha, in "
        "percent")
    mac("LeadBandwidth", bw(cv.BANDWIDTH), "sagmb.leadlag.curves.BANDWIDTH (leadlag.curves: h)")
    mac("LeadBandwidthSmall", bw(cv.BANDWIDTHS[0]), "sagmb.leadlag.curves.BANDWIDTHS[0] (core-set variant)")
    mac("LeadBandwidthLarge", bw(cv.BANDWIDTHS[2]), "sagmb.leadlag.curves.BANDWIDTHS[2] (core-set variant)")
    mac("LeadBins", cnt(cv.N_BINS), "sagmb.leadlag.curves.N_BINS (leadlag.curves: equal bins of u)")
    mac("LeadLatticePoints", cnt(cv.N_LATTICE), "sagmb.leadlag.curves.N_LATTICE (points of the evaluation lattice "
        "of [0, 1])")
    mac("LeadBackfitRounds", cnt(cv.BACKFIT_ROUNDS), "sagmb.leadlag.curves.BACKFIT_ROUNDS (leadlag.curves)")
    mac("LeadWindowSmall", dec(th.LAMBDAS[0], 2), "sagmb.leadlag.theta.LAMBDAS[0] (candidate lag window)")
    mac("LeadWindowLarge", dec(th.LAMBDAS[2], 2), "sagmb.leadlag.theta.LAMBDAS[2] (candidate lag window)")
    mac("LeadMonotoneRtwo", dec(cv.MONOTONE_MIN_R2, 2),
        "sagmb.leadlag.curves.MONOTONE_MIN_R2 (leadlag.monotonicity_class: isotonic R2 threshold)")
    mac("LeadScreenDetectionPct", num(100 * float(ll["evaluability_screen"]["detection_primary"])),
        "PRESPECIFIED leadlag.evaluability_screen.detection_primary, in percent")
    mac("LeadScreenRtwo", num(ll["evaluability_screen"]["r2_t_min"]),
        "PRESPECIFIED leadlag.evaluability_screen.r2_t_min")
    mac("LeadHalvesApp", cnt(ll["half_samples"]["S"]), "PRESPECIFIED leadlag.half_samples.S (application)")
    mac("LeadEstimableShare", num(hs.MIN_SHARE[0] / hs.MIN_SHARE[1]),
        "sagmb.leadlag.halfsample.MIN_SHARE (leadlag.m7: S' < 0.9 S is not estimable)")
    mac("LeadMinDonors", cnt(ll["donor_rule"]["min_donors"]), "PRESPECIFIED leadlag.donor_rule.min_donors")
    mac("LeadMinTertileCells", cnt(ll["donor_rule"]["min_cells_per_tertile"]),
        "PRESPECIFIED leadlag.donor_rule.min_cells_per_tertile (cells of a qualifying donor in every pseudotime tertile)")
    mac("LeadQBH", num(hs.Q_BH), "sagmb.leadlag.halfsample.Q_BH (leadlag.m7: BH level)")
    mac("LeadControls", cnt(mt.M_CONTROLS), "sagmb.leadlag.matching.M_CONTROLS (controls per target)")
    mac("LeadDecoys", cnt(mt.R_DECOYS), "sagmb.leadlag.matching.R_DECOYS (decoys per TF)")
    mac("LeadPermB", cnt(m10m.B_PERMUTATION), "sagmb.leadlag.m10.B_PERMUTATION (application permutations)")
    mac("LeadPigeonB", cnt(m10m.B_BOOTSTRAP), "sagmb.leadlag.m10.B_BOOTSTRAP (application pigeonhole resamples)")
    mac("LeadSimStopH", cnt(sim_design.M10_H), "sagmb.sim.leadlag.design.M10_H (simulation: Besag-Clifford stopping "
        "at this number of exceedances)")
    mac("LeadSimPermBMax", cnt(sim_design.M10_B_MAX), "sagmb.sim.leadlag.design.M10_B_MAX (simulation: largest "
        "number of permutations of the sequential global test)")
    mac("LeadLegacyBins", cnt(nv.LEGACY_BINS), "sagmb.leadlag.naive.LEGACY_BINS (legacy pipeline)")
    mac("LeadLegacyLags", cnt(nv.LEGACY_MAX_LAG), "sagmb.leadlag.naive.LEGACY_MAX_LAG (legacy pipeline, bins)")
    mac("LeadVelocitySigma", num(nv.VELOCITY_SIGMA), "sagmb.leadlag.naive.VELOCITY_SIGMA (velocity proxy: Gaussian "
        "smooth of the bin means, standard deviation in bins)")
    mac("LeadSimB", cnt(nv.B_SIMULATION), "sagmb.leadlag.naive.B_SIMULATION (null draws per method in simulation)")
    dpt = ll["dpt"]
    mac("LeadHVG", cnt(dpt["hvg_n"]), "PRESPECIFIED leadlag.dpt.hvg_n")
    mac("LeadPCs", cnt(dpt["n_pcs"]), "PRESPECIFIED leadlag.dpt.n_pcs")
    mac("LeadNeighbors", cnt(dpt["n_neighbors"]), "PRESPECIFIED leadlag.dpt.n_neighbors")
    mac("LeadDCs", cnt(dpt["n_dcs"]), "PRESPECIFIED leadlag.dpt.n_dcs")
    bound = one(OUTC, entry=5, clause="(ii)")["criterion"]
    b = float(re.search(r"<= ([0-9.]+)", bound).group(1))
    mac("LeadRuleBoundPct", pct(b), "sim_leadlag_switch_outcomes.csv | entry=5, clause=(ii) | criterion (bound)")
    veto = one(OUTC, entry=4, clause="veto", candidate=0.05, cell_id="H0_null")["criterion"]
    vb = float(re.search(r"> ([0-9.]+)", veto).group(1))
    if not math.isclose(vb, b):
        raise ValueError("the veto bound of the window rule differs from the bound of the call rule")
    margin = one(OUTC, entry=4, clause="(b)", candidate=0.05, cell_id="H0_null")["criterion"]
    mac("LeadRuleMarginPct", pct(float(re.search(r"< ([0-9.]+)", margin).group(1))),
        "sim_leadlag_switch_outcomes.csv | entry=4, clause=(b) | criterion (size margin)")


def macros_designs() -> None:
    def dmean(design, quantity, mode="gene-split", cell=None):
        r, kw = diag(design, quantity, mode=mode, cell=cell)
        return float(r["mean"]), f"sim_leadlag_diagnostics.csv | {filt(kw)} | mean"

    v, s = dmean("core", "n_cells")
    mac("LeadCoreCells", cnt(v), s)
    v, s = dmean("core", "n_donors")
    mac("LeadCoreDonors", cnt(v), s)
    r = one(CORE, method="M6", estimand="theta_P", mechanism="M_flat", mode="gene-split", quantity="rejection",
            pair_set="all", Lambda=W, h=H, profile=None)
    cells = sel(CORE, method="M6", estimand="theta_P", mode="gene-split", quantity="rejection", pair_set="all",
                Lambda=W, h=H)
    cells = cells[cells.profile.isin(["pulse", "sigmoid"])]
    pairs = (cells.n_tests / cells.R).sum() + r.n_tests / r.R
    mac("LeadCorePairs", cnt(pairs), "sim_leadlag_core.csv | method=M6, estimand=theta_P, gene-split, rejection, "
        "pair_set=all, Lambda=0.1 | sum over the mechanism x profile cells and M_flat of n_tests / R")
    mac("LeadCoreR", cnt(r.R), "sim_leadlag_core.csv | the row above | R")
    ofat_designs = sorted(OFAT.design.unique())
    mac("LeadOfatDesigns", cnt(len(ofat_designs)), "sim_leadlag_ofat.csv | distinct values of design")
    rs = {int(one(OFAT, design=d, method="M6", estimand="theta_P", mechanism="M_flat", quantity="rejection",
                  pair_set="screened", Lambda=W, h=H, library="lib_nondom").R) for d in ofat_designs}
    if len(rs) != 1:
        raise ValueError("one-factor designs differ in R")
    mac("LeadOfatR", cnt(rs.pop()), "sim_leadlag_ofat.csv | M6 theta_P M_flat rows of each design | R (equal)")
    for design, stem in (("mimic_B_plasma", "Mimic"), ("fullmimic_B_plasma", "Full"), ("mimic_mono_macro", "Mono")):
        v, s = dmean(design, "n_cells")
        mac(f"Lead{stem}Cells", cnt(v), s)
        v, s = dmean(design, "n_donors")
        mac(f"Lead{stem}Donors", cnt(v), s)
        r, kw = diag(design, "n_cells")
        mac(f"Lead{stem}R", cnt(r.R), f"sim_leadlag_diagnostics.csv | {filt(kw)} | R")
    v, s = dmean("mimic_B_plasma", "n_halves_donor")
    mac("LeadHalvesSim", cnt(v), s)
    v, s = dmean("mimic_B_plasma", "n_pairs")
    mac("LeadMimicPairs", cnt(v), s)
    v, s = dmean("mimic_B_plasma", "df_kish")
    mac("LeadMimicDf", dec(v, 2), s)
    mac("LeadMimicKish", dec(v + 1, 2), s + " plus 1 (D_Kish = df + 1)")
    v, s = dmean("mimic_mono_macro", "n_halves_cell")
    mac("LeadCellHalvesSim", cnt(v), s)
    v, s = dmean("m10", "n_target", cell="H0_null")
    mac("LeadGlobalTargets", cnt(v), s)
    v, s = dmean("m10", "n_tf", cell="H0_null")
    mac("LeadGlobalTFs", cnt(v), s)
    v, s = dmean("m10", "n_pairs", cell="H0_null")
    mac("LeadGlobalPairs", cnt(v), s)
    v, s = dmean("m10", "n_target_flat", cell="H0_null")
    mac("LeadGlobalFlatTargets", dec(v, 1), s)
    r, kw = m10_row("H0_null")
    mac("LeadGlobalNullR", cnt(r.R), f"sim_leadlag_m10.csv | {filt(kw)} | R")
    r, kw = m10_row("H1_0.02")
    mac("LeadGlobalAltR", cnt(r.R), f"sim_leadlag_m10.csv | {filt(kw)} | R")
    deg1 = one(INDEG, in_degree=1)
    mac("LeadGlobalDegOnePct", pct(deg1.share_graph), "sim_leadlag_m10_indegree.csv | in_degree=1 | share_graph")
    mac("LeadRefDegOnePct", pct(deg1.share_reference),
        "sim_leadlag_m10_indegree.csv | in_degree=1 | share_reference")
    # Datasets and designs: each design's R (each one-factor design, each mimic, the core and the six global cells)
    total = int(sel(DIAG, design="core", quantity="n_cells", mode="gene-split").iloc[0].R)
    total += sum(int(sel(DIAG, design=d, quantity="n_cells", mode="gene-split").iloc[0].R) for d in ofat_designs)
    for d in ("mimic_B_plasma", "fullmimic_B_plasma", "mimic_mono_macro"):
        total += int(diag(d, "n_cells")[0].R)
    total += sum(int(m10_row(c)[0].R) for c in GLOBAL_CELLS)
    mac("LeadDatasetsTotal", cnt(total), "sim_leadlag_diagnostics.csv (n_cells rows, gene-split) and "
        "sim_leadlag_m10.csv (M10 rejection rows at 0.10) | R | sum over the core, one-factor, mimic and global designs")
    n_designs = 1 + len(ofat_designs) + 3 + 1
    mac("LeadDesignsTotal", cnt(n_designs), "core + one-factor designs + three mimics + the global-test design")
    sh = diag("mimic_B_plasma", "share_tf_centres_in_gap")
    mac("LeadMimicGapShare", pct(float(sh[0]["mean"])), f"sim_leadlag_diagnostics.csv | {filt(sh[1])} | mean")


def macros_core() -> None:
    def rate(key, mech, mode="gene-split", quantity="rejection"):
        r, kw = core_row(key, mech, mode=mode, quantity=quantity)
        return float(r.rate), f"sim_leadlag_core.csv | {filt(kw)} | rate"

    stems = {"legacy": "Legacy", "leap": "Leap", "zerophase": "Zero", "boot": "Boot", "shuffle": "Shuffle"}
    for key, stem in stems.items():
        v, s = rate(key, "M_flat")
        mac(f"Lead{stem}Flat", pct(v), s)
        v, s = rate(key, "M_unrel")
        mac(f"Lead{stem}Unrel", pct(v), s)
        vals = [rate(key, m)[0] for m in NO_DELAY]
        src = rate(key, NO_DELAY[0])[1].replace("mechanism=M_ident", "mechanism in " + "/".join(NO_DELAY))
        mac(f"Lead{stem}NoDelayLo", pct(min(vals)), src + " | min")
        mac(f"Lead{stem}NoDelayHi", pct(max(vals)), src + " | max")
        vals = [rate(key, m)[0] for m in DELAYED]
        src = rate(key, DELAYED[0])[1].replace("mechanism=M_del002", "mechanism in " + "/".join(DELAYED))
        mac(f"Lead{stem}DelayLo", pct(min(vals)), src + " | min")
        mac(f"Lead{stem}DelayHi", pct(max(vals)), src + " | max")
    for key, stem in (("legacy", "Legacy"), ("leap", "Leap"), ("zerophase", "Zero")):
        v, s = rate(key, "M_flat", mode="oracle")
        mac(f"Lead{stem}FlatOracle", pct(v), s)
    v, s = rate("boot", "M_del010", mode="oracle")
    mac("LeadBootDelTenOracle", pct(v), s)
    v, s = rate("boot", "M_del010")
    mac("LeadBootDelTen", pct(v), s)
    v, s = rate("boot", "M_unrel", mode="oracle", quantity="non_coverage")
    mac("LeadBootUnrelNoncovOracle", pct(v), s)
    v, s = rate("boot", "M_unrel", quantity="non_coverage")
    mac("LeadBootUnrelNoncov", pct(v), s)
    v, s = rate("boot", "M_unrel", mode="oracle")
    mac("LeadBootUnrelOracle", pct(v), s)
    v, s = rate("shuffle", "M_del010", mode="oracle")
    mac("LeadShuffleDelTenOracle", pct(v), s)
    sh = one(CORE, quantity="shift_oracle_to_gene_split", mechanism="M_del010", Lambda=W, profile="pooled",
             pair_set="screened")
    mac("LeadCoreShiftDelTen", dec(sh.value, 3), "sim_leadlag_core.csv | quantity=shift_oracle_to_gene_split, "
        "mechanism=M_del010, Lambda=0.1, profile=pooled, screened | value")
    ins = sel(CORE, quantity="shift_gene_split_to_in_sample", Lambda=W, profile="pooled", pair_set="screened")
    mac("LeadInSampleShiftMax", dec(ins.value.abs().max(), 3), "sim_leadlag_core.csv | quantity="
        "shift_gene_split_to_in_sample, Lambda=0.1, profile=pooled, screened | max of |value| over mechanisms")
    for stem, mode in (("", "gene-split"), ("Oracle", "oracle")):
        r, kw = diag("core", "spearman_u_ustar", mode=mode) if mode != "oracle" else (None, None)
        if r is not None:
            mac("LeadCoreSpearmanTime", dec(r["mean"], 2), f"sim_leadlag_diagnostics.csv | {filt(kw)} | mean")
    r, kw = diag("core", "spearman_lib_u")
    mac("LeadCoreSpearmanDepth", dec(r["mean"], 2), f"sim_leadlag_diagnostics.csv | {filt(kw)} | mean")


def macros_ofat() -> None:
    def rate(key, mech, design, library="lib_nondom", quantity="rejection"):
        r, kw = core_row(key, mech, table=OFAT, design=design, library=library, quantity=quantity)
        return float(r.rate), f"sim_leadlag_ofat.csv | {filt(kw)} | rate"

    for design, stem in (("ofat1", "Uniform"), ("ofat2", "Sparse"), ("ofat3", "Small")):
        v, s = rate("boot", "M_del005", design)
        mac(f"LeadOfat{stem}BootDelFive", pct(v), s)
    r, kw = core_row("boot", "M_del005")
    mac("LeadBootDelFive", pct(r.rate), f"sim_leadlag_core.csv | {filt(kw)} | rate")
    v, s = rate("boot", "M_unrel", "ofat4")
    mac("LeadOfatOneDonorBootUnrel", pct(v), s)
    v, s = rate("legacy", "M_flat", "ofat5")
    mac("LeadOfatStrongLegacyFlat", pct(v), s)


def macros_mimic() -> None:
    d = "mimic_B_plasma"
    r, kw = mimic_row(d, "pool=delay0", "non_coverage")
    src = f"sim_leadlag_mimic.csv | {filt(kw)}"
    mac("LeadMimicNoncov", pct(r.rate), src + " | rate")
    mac("LeadMimicNoncovLo", pct(r.lo), src + " | lo (Korn-Graubard)")
    mac("LeadMimicNoncovHi", pct(r.hi), src + " | hi (Korn-Graubard)")
    mac("LeadMimicNoncovX", cnt(r.n_events), src + " | n_events")
    mac("LeadMimicNoncovN", cnt(r.n_tests), src + " | n_tests")
    mac("LeadMimicNoncovDeff", dec(r.deff, 2), src + " | deff")
    r, kw = mimic_row(d, "pool=delay0", "non_coverage", mode="oracle")
    mac("LeadMimicNoncovOracle", pct(r.rate), f"sim_leadlag_mimic.csv | {filt(kw)} | rate")
    cells0 = [(p, m) for p in ("pulse", "sigmoid") for m in NO_DELAY]

    def rates(quantity, mode, cells):
        out = []
        for p, m in cells:
            rr, kk = mimic_row(d, mcell(p, m), quantity, mode=mode)
            out.append(float(rr.rate))
        return out, f"sim_leadlag_mimic.csv | design={d}, cells profile x mechanism in {'/'.join(NO_DELAY)}, " \
                    f"{mode}, M7, donor halves, kish, Lambda=0.1, screened, quantity={quantity} | rate"

    v, s = rates("non_coverage", "oracle", cells0)
    mac("LeadMimicNoncovOracleLo", pct(min(v)), s + " | min")
    mac("LeadMimicNoncovOracleHi", pct(max(v)), s + " | max")
    v, s = rates("rejection", "oracle", cells0)
    mac("LeadMimicCallOracleLo", pct(min(v)), s + " | min")
    mac("LeadMimicCallOracleHi", pct(max(v)), s + " | max")
    others = [c for c in cells0 if c != ("pulse", "M_hill08")]
    v, s = rates("rejection", "gene-split", others)
    mac("LeadMimicCallLo", pct(min(v)), s + " | min over the cells other than pulse x M_hill08")
    mac("LeadMimicCallHi", pct(max(v)), s + " | max over the cells other than pulse x M_hill08")
    r, kw = mimic_row(d, mcell("pulse", "M_hill08"), "rejection")
    mac("LeadMimicCallHillPulse", pct(r.rate), f"sim_leadlag_mimic.csv | {filt(kw)} | rate")
    # power: delays with a peaked (pulse) and a rising (sigmoid) factor
    for p, stem in (("pulse", "Peak"), ("sigmoid", "Rise")):
        g, o = [], []
        for m, delta in FIXED_DELAYS:
            rg, kg = mimic_row(d, mcell(p, m), "rejection")
            ro, ko = mimic_row(d, mcell(p, m), "rejection", mode="oracle")
            g.append(float(rg.rate))
            o.append(float(ro.rate))
            tok = {0.02: "Two", 0.05: "Five", 0.10: "Ten"}[delta]
            mac(f"LeadMimicPower{stem}{tok}Oracle", pct(ro.rate), f"sim_leadlag_mimic.csv | {filt(ko)} | rate")
            mac(f"LeadMimicPower{stem}{tok}", pct(rg.rate), f"sim_leadlag_mimic.csv | {filt(kg)} | rate")
        base = f"sim_leadlag_mimic.csv | design={d}, profile={p}, M_del002/005/010, M7, donor, kish, Lambda=0.1, " \
               "screened, rejection"
        mac(f"LeadMimicPower{stem}Lo", pct(min(g)), base + ", gene-split | min of rate")
        mac(f"LeadMimicPower{stem}Hi", pct(max(g)), base + ", gene-split | max of rate")
        mac(f"LeadMimicPower{stem}OracleLo", pct(min(o)), base + ", oracle | min of rate")
        mac(f"LeadMimicPower{stem}OracleHi", pct(max(o)), base + ", oracle | max of rate")
    for m, tok in (("M_del005", "Five"), ("M_del010", "Ten")):
        r, kw = mimic_row(d, mcell("pulse", m), "non_coverage")
        mac(f"LeadMimicNoncovPeak{tok}", pct(r.rate), f"sim_leadlag_mimic.csv | {filt(kw)} | rate")
        r, kw = mimic_row(d, mcell("pulse", m), "non_coverage", mode="oracle")
        mac(f"LeadMimicNoncovPeak{tok}Oracle", pct(r.rate), f"sim_leadlag_mimic.csv | {filt(kw)} | rate")
    r, kw = mimic_row(d, mcell("pulse", "M_del010"), "shift_oracle_to_gene_split", level=None)
    mac("LeadMimicShiftPeakTen", dec(r.value, 2), f"sim_leadlag_mimic.csv | {filt(kw)} | value (mean shift of the "
        "estimate from the true time to the estimated pseudotime)")
    # variance ratio half-sample / cell bootstrap
    for mode, stem in (("gene-split", ""), ("oracle", "Oracle")):
        r, kw = mimic_row(d, "pool=delay0", "v_ratio_median", mode=mode, method="M6", halves=None, reference=None)
        mac(f"LeadMimicVarRatio{stem}", dec(r.value, 2), f"sim_leadlag_mimic.csv | {filt(kw)} | value")
    # cell bootstrap in the mimic
    v = []
    for p in ("pulse", "sigmoid"):
        for m in ("M_aff", "M_hill02", "M_hill08"):
            v.append(float(mimic_row(d, mcell(p, m), "rejection", method="M6", halves=None, reference=None)[0].rate))
    base = f"sim_leadlag_mimic.csv | design={d}, M6, gene-split, Lambda=0.1, screened, cells M_aff/M_hill02/M_hill08 x " \
           "both profiles"
    mac("LeadMimicBootInstLo", pct(min(v)), base + ", rejection | min of rate")
    mac("LeadMimicBootInstHi", pct(max(v)), base + ", rejection | max of rate")
    v = []
    for p in ("pulse", "sigmoid"):
        for m in ("M_aff", "M_hill02", "M_hill08"):
            v.append(float(mimic_row(d, mcell(p, m), "non_coverage", method="M6", halves=None,
                                     reference=None)[0].rate))
    mac("LeadMimicBootInstNoncovLo", pct(min(v)), base + ", non_coverage | min of rate")
    mac("LeadMimicBootInstNoncovHi", pct(max(v)), base + ", non_coverage | max of rate")
    # pseudotime accuracy
    r, kw = diag(d, "spearman_u_ustar")
    mac("LeadMimicSpearmanTime", dec(r["mean"], 2), f"sim_leadlag_diagnostics.csv | {filt(kw)} | mean")
    r, kw = diag("fullmimic_B_plasma", "spearman_u_ustar")
    mac("LeadFullSpearmanTime", dec(r["mean"], 2), f"sim_leadlag_diagnostics.csv | {filt(kw)} | mean")
    r, kw = diag("mimic_mono_macro", "spearman_u_ustar")
    mac("LeadMonoSpearmanTime", dec(r["mean"], 2), f"sim_leadlag_diagnostics.csv | {filt(kw)} | mean")
    r, kw = diag(d, "spearman_half_median_donor")
    mac("LeadMimicHalfSpearman", dec(r["mean"], 2), f"sim_leadlag_diagnostics.csv | {filt(kw)} | mean")
    r, kw = diag(d, "spearman_lib_u")
    mac("LeadMimicSpearmanDepth", dec(r["mean"], 2), f"sim_leadlag_diagnostics.csv | {filt(kw)} | mean")
    # two-group placebo
    r, kw = mimic_row(d, "pool=all", "rejection", mode="two-group")
    mac("LeadPlaceboX", cnt(r.n_events), f"sim_leadlag_mimic.csv | {filt(kw)} | n_events")
    mac("LeadPlaceboN", cnt(r.n_tests), f"sim_leadlag_mimic.csv | {filt(kw)} | n_tests")
    mac("LeadPlaceboR", cnt(r.R), f"sim_leadlag_mimic.csv | {filt(kw)} | R")
    # reference comparators (pooled delay-0 non-coverage)
    for ref, stem in (("donors", "Donors"), ("satterthwaite", "Satt"), ("normal", "Normal")):
        r, kw = mimic_row(d, "pool=delay0", "non_coverage", reference=ref)
        mac(f"LeadMimicNoncov{stem}", pct(r.rate), f"sim_leadlag_mimic.csv | {filt(kw)} | rate")
    # full size
    f = "fullmimic_B_plasma"
    r, kw = mimic_row(f, "pool=delay0", "non_coverage")
    src = f"sim_leadlag_mimic.csv | {filt(kw)}"
    mac("LeadFullNoncov", pct(r.rate), src + " | rate")
    mac("LeadFullNoncovX", cnt(r.n_events), src + " | n_events")
    mac("LeadFullNoncovN", cnt(r.n_tests), src + " | n_tests")
    g = [float(mimic_row(f, mcell("pulse", m), "rejection")[0].rate) for m, _ in FIXED_DELAYS]
    mac("LeadFullPowerPeakLo", pct(min(g)), f"sim_leadlag_mimic.csv | design={f}, profile=pulse, M_del002/005/010, "
        "M7, donor, kish, Lambda=0.1, screened, gene-split, rejection | min of rate")
    mac("LeadFullPowerPeakHi", pct(max(g)), f"sim_leadlag_mimic.csv | same rows | max of rate")
    for m, tok in (("M_del005", "Five"), ("M_del010", "Ten")):
        r, kw = mimic_row(f, mcell("pulse", m), "non_coverage")
        mac(f"LeadFullNoncovPeak{tok}", pct(r.rate), f"sim_leadlag_mimic.csv | {filt(kw)} | rate")
    r, kw = mimic_row(f, mcell("pulse", "M_kin005"), "rejection")
    mac("LeadFullPowerKinPeak", pct(r.rate), f"sim_leadlag_mimic.csv | {filt(kw)} | rate")
    r, kw = mimic_row(f, mcell("pulse", "M_hill08"), "rejection")
    mac("LeadFullCallHillPulse", pct(r.rate), f"sim_leadlag_mimic.csv | {filt(kw)} | rate")
    r, kw = mimic_row(f, mcell("pulse", "M_hill08"), "non_coverage")
    mac("LeadFullNoncovHillPulse", pct(r.rate), f"sim_leadlag_mimic.csv | {filt(kw)} | rate")
    # monocyte to macrophage: donor halves and cell halves
    mo = "mimic_mono_macro"
    r, kw = mimic_row(mo, "pool=delay0", "non_coverage")
    mac("LeadMonoNoncov", pct(r.rate), f"sim_leadlag_mimic.csv | {filt(kw)} | rate")
    r, kw = mimic_row(mo, "pool=delay0", "non_coverage", method="M7c", halves="cell")
    mac("LeadMonoNoncovCell", pct(r.rate), f"sim_leadlag_mimic.csv | {filt(kw)} | rate")


def macros_global() -> None:
    for c, tok in (("H1_0.02", "Small"), ("H1_0.05", "Mid"), ("H1_0.10", "Large")):
        r, kw = m10_row(c)
        mac(f"LeadDelay{tok}", c.split("_")[1], f"sim_leadlag_m10.csv | {filt(kw)} | the delay in the cell name")
    for cell, stem in (("H0_null", "Null"), ("H0_select", "Select"), ("H0_late", "Late")):
        r, kw = m10_row(cell)
        src = f"sim_leadlag_m10.csv | {filt(kw)}"
        mac(f"LeadGlobal{stem}", pct(r.rate), src + " | rate")
        mac(f"LeadGlobal{stem}Lo", pct(r.lo), src + " | lo (Clopper-Pearson)")
        mac(f"LeadGlobal{stem}Hi", pct(r.hi), src + " | hi (Clopper-Pearson)")
    for lam, tok in ((0.05, "Small"), (0.2, "Large")):
        r, kw = m10_row("H0_late", lam=lam)
        src = f"sim_leadlag_m10.csv | {filt(kw)}"
        mac(f"LeadGlobalLate{tok}", pct(r.rate), src + " | rate")
        mac(f"LeadGlobalLate{tok}Lo", pct(r.lo), src + " | lo (Clopper-Pearson)")
        mac(f"LeadGlobalLate{tok}Hi", pct(r.hi), src + " | hi (Clopper-Pearson)")
    r, kw = m10_row("H0_late", mode="oracle")
    mac("LeadGlobalLateOracle", pct(r.rate), f"sim_leadlag_m10.csv | {filt(kw)} | rate")
    r, kw = m10_row("H0_null", mode="oracle")
    mac("LeadGlobalNullOracle", pct(r.rate), f"sim_leadlag_m10.csv | {filt(kw)} | rate")
    for cell, tok in (("H1_0.02", "Two"), ("H1_0.05", "Five"), ("H1_0.10", "Ten")):
        r, kw = m10_row(cell)
        mac(f"LeadGlobalPower{tok}", pct(r.rate), f"sim_leadlag_m10.csv | {filt(kw)} | rate")
        r, kw = m10_row(cell, level=0.025)
        mac(f"LeadGlobalPower{tok}Holm", pct(r.rate), f"sim_leadlag_m10.csv | {filt(kw)} | rate")
        r, kw = m10_row(cell, mode="oracle")
        mac(f"LeadGlobalPower{tok}Oracle", pct(r.rate), f"sim_leadlag_m10.csv | {filt(kw)} | rate")
    r, kw = m10_row("H1_0.02", lam=0.2)
    mac("LeadGlobalPowerTwoLarge", pct(r.rate), f"sim_leadlag_m10.csv | {filt(kw)} | rate")
    r, kw = m10_row("H0_late", method="M10_TF")
    mac("LeadGlobalLateNoDecoy", pct(r.rate), f"sim_leadlag_m10.csv | {filt(kw)} | rate")
    r, kw = m10_row("H0_null", method="M10_pair")
    mac("LeadGlobalNullPairwise", pct(r.rate), f"sim_leadlag_m10.csv | {filt(kw)} | rate")
    r, kw = m10_row("H0_select", method="M10u")
    mac("LeadGlobalSelectUnmatched", pct(r.rate), f"sim_leadlag_m10.csv | {filt(kw)} | rate")
    cov = sel(M10, quantity="coverage_pigeonhole", mode="gene-split", method="M10", Lambda=W)
    mac("LeadGlobalCoverLo", pct(cov.rate.min()), "sim_leadlag_m10.csv | quantity=coverage_pigeonhole, gene-split, "
        "M10, Lambda=0.1, the six cells | min of rate")
    mac("LeadGlobalCoverHi", pct(cov.rate.max()), "sim_leadlag_m10.csv | same rows | max of rate")
    r, kw = m10_row("H0_late", quantity="coverage_pigeonhole")
    mac("LeadGlobalLateCover", pct(r.rate), f"sim_leadlag_m10.csv | {filt(kw)} | rate")
    for cell, stem in (("H0_null", "Null"), ("H0_select", "Select")):
        r, kw = m10_row(cell, quantity="coverage_pigeonhole")
        mac(f"LeadGlobal{stem}Cover", pct(r.rate), f"sim_leadlag_m10.csv | {filt(kw)} | rate")
    for q, stem in (("mean_truth_T", "Truth"), ("mean_Theta_TF", "ThetaTF"), ("mean_Theta_decoy", "ThetaDecoy")):
        r, kw = m10_row("H0_late", quantity=q)
        mac(f"LeadGlobalLate{stem}", dec(r.value, 3), f"sim_leadlag_m10.csv | {filt(kw)} | value")
    r, kw = m10_row("H0_null", quantity="evaluable_share")
    mac("LeadGlobalNullEvaluable", pct(r.value), f"sim_leadlag_m10.csv | {filt(kw)} | value")


def macros_rules() -> None:
    e = one(OUTC, entry=4, clause="entry")
    if not math.isclose(float(e.value), W):
        raise ValueError("the window rule did not keep 0.10: the primary rows of this script are wrong")
    mac("LeadWindowPrimary", dec(float(e.value), 2), "sim_leadlag_switch_outcomes.csv | entry=4, clause=entry | value")
    for cand, tok in ((0.05, "Small"), (0.2, "Large")):
        r = one(OUTC, entry=4, clause="(a)", candidate=cand)
        mac(f"LeadRuleWindow{tok}Lower", dec(r.lower, 3),
            f"sim_leadlag_switch_outcomes.csv | entry=4, clause=(a), candidate={cand} | lower")
        mac(f"LeadRuleWindow{tok}Gain", pct(r.estimate),
            f"sim_leadlag_switch_outcomes.csv | entry=4, clause=(a), candidate={cand} | estimate (in points)")
    r = one(OUTC, entry=4, clause="veto", candidate=0.05, cell_id="H0_late")
    mac("LeadRuleVetoLateLower", pct(r.lower),
        "sim_leadlag_switch_outcomes.csv | entry=4, clause=veto, candidate=0.05, cell_id=H0_late | lower")
    r = one(OUTC, entry=5, clause="(ii)")
    src = "sim_leadlag_switch_outcomes.csv | entry=5, clause=(ii)"
    mac("LeadRuleCallsRate", dec(100 * r.rate, 2), src + " | rate, in percent with two decimals")
    mac("LeadRuleCallsUpper", dec(100 * r.upper, 2), src + " | upper, in percent with two decimals")
    mac("LeadRuleCallsOutcome", str(r.value), src + " | value (the outcome of the rule)")
    v = sel(OUTC, entry=5, clause="(iii)")
    vm = v[v.design == "mimic_B_plasma"]
    mac("LeadRuleCallsVetoMax", pct(vm.rate.max()),
        "sim_leadlag_switch_outcomes.csv | entry=5, clause=(iii), design=mimic_B_plasma | max of rate")
    vf = one(OUTC, entry=5, clause="(iii)", design="fullmimic_B_plasma")
    mac("LeadRuleCallsVetoFull", pct(vf.rate),
        "sim_leadlag_switch_outcomes.csv | entry=5, clause=(iii), design=fullmimic_B_plasma | rate")
    r = one(OUTC, entry=6, clause="(i)")
    src = "sim_leadlag_switch_outcomes.csv | entry=6, clause=(i)"
    mac("LeadRuleRankRate", dec(100 * r.rate, 2), src + " | rate, in percent with two decimals")
    mac("LeadRuleRankUpper", dec(100 * r.upper, 2), src + " | upper, in percent with two decimals")
    mac("LeadRuleRankOutcome", str(r.value), src + " | value (the outcome of the rule)")
    mac("LeadRuleRankN", cnt(r.n), src + " | n (landmark-pool tests)")


def macros_size() -> None:
    s = sel(SIZE, Lambda=W)
    mac("LeadSizeInside", cnt(int(s.inside.sum())), "sim_leadlag_size_formula.csv | Lambda=0.1 | sum of inside")
    mac("LeadSizeComparisons", cnt(len(s)), "sim_leadlag_size_formula.csv | Lambda=0.1 | number of rows")
    fl = s[s.mechanism == "M_flat"]
    mac("LeadSizeFlatInside", cnt(int(fl.inside.sum())), "sim_leadlag_size_formula.csv | Lambda=0.1, M_flat | sum of inside")
    mac("LeadSizeFlatN", cnt(len(fl)), "sim_leadlag_size_formula.csv | Lambda=0.1, M_flat | rows")
    idt = s[s.mechanism == "M_ident"]
    mac("LeadSizeIdentInside", cnt(int(idt.inside.sum())), "sim_leadlag_size_formula.csv | Lambda=0.1, M_ident | "
        "sum of inside")
    mac("LeadSizeIdentN", cnt(len(idt)), "sim_leadlag_size_formula.csv | Lambda=0.1, M_ident | rows")
    un = s[s.mechanism == "M_unrel"]
    mac("LeadSizeUnrelInside", cnt(int(un.inside.sum())), "sim_leadlag_size_formula.csv | Lambda=0.1, M_unrel | "
        "sum of inside")
    mac("LeadSizeUnrelN", cnt(len(un)), "sim_leadlag_size_formula.csv | Lambda=0.1, M_unrel | rows")
    r = one(SIZE, mechanism="M_unrel", profile="pulse", h=0.025, Lambda=0.2)
    src = "sim_leadlag_size_formula.csv | M_unrel, pulse, h=0.025, Lambda=0.2"
    mac("LeadSizeUnrelWidePred", pct(r.pred), src + " | pred")
    mac("LeadSizeUnrelWideSim", pct(r.rate), src + " | rate")
    r = one(SIZE, mechanism="M_unrel", profile="sigmoid", h=0.05, Lambda=W)
    src = "sim_leadlag_size_formula.csv | M_unrel, sigmoid, h=0.05, Lambda=0.1"
    mac("LeadSizeUnrelPrimaryPred", pct(r.pred), src + " | pred")
    mac("LeadSizeUnrelPrimarySim", pct(r.rate), src + " | rate")


def write_numbers() -> None:
    lines = ["% paper/sagmb/numbers_leadlag.tex -- GENERATED by paper/sagmb/assets/leadlag.py from the committed",
             "% tables data/sagmb/tables/sim_leadlag_*.csv and code constants; do not edit.  Provenance per macro:",
             "% <table> | <row filter> | <column> [| aggregation].  Rates are percentages with one decimal unless",
             "% the comment says otherwise.", ""]
    for name, value, source in MACROS:
        lines.append(f"% {source}")
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    OUT_NUMBERS.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------------------------------------------

BLUE, ORANGE, AQUA, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#0b0b0b"


def figure() -> None:
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "font.family": "serif", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(16 / 2.54, 11.5 / 2.54), constrained_layout=True)
    alpha = 100 * float(PRESPECIFIED["shared"]["alpha"])

    # (a) core design: share of pairs called by each naive method, four groups of pairs
    ax = axes[0, 0]
    groups = (("flat genes", ("M_flat",), "o", GREY, "none"),
              ("no delay", NO_DELAY, "s", BLUE, BLUE),
              ("unrelated curves", ("M_unrel",), "^", ORANGE, ORANGE),
              ("true delay", DELAYED, "D", AQUA, AQUA))
    for i, key in enumerate(FIG_METHODS):
        y0 = len(FIG_METHODS) - 1 - i
        for j, (lab, mechs, mk, col, face) in enumerate(groups):
            vals = [100 * core_row(key, m)[0].rate for m in mechs]
            y = y0 + 0.27 - 0.18 * j
            if len(vals) > 1:
                ax.plot([min(vals), max(vals)], [y, y], color=col, lw=1.6, solid_capstyle="round")
            ax.plot([np.mean(vals)], [y], marker=mk, ms=4.5, mec=col, mfc=face, mew=1.0, ls="none",
                    label=lab if i == 0 else None)
    ax.axvline(alpha, color=INK, lw=0.6, ls=":")
    ax.set_yticks(range(len(FIG_METHODS)))
    ax.set_yticklabels([FIG_METHOD_NAME[k] for k in FIG_METHODS][::-1])
    ax.set_xlim(-2, 102)
    ax.set_xlabel("pairs called (%)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.03, -0.02), frameon=False, handletextpad=0.2,
              borderaxespad=0.2, labelspacing=0.3)
    ax.text(-0.02, 1.02, "(a)", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")

    # (b) B cell to plasma mimic: rejection of theta = 0 against the delay, true and estimated time
    ax = axes[0, 1]
    deltas = [0.0] + [dlt for _, dlt in FIXED_DELAYS]
    mechs = ["M_aff"] + [m for m, _ in FIXED_DELAYS]
    styles = ((("pulse", "oracle"), "peaked, true time", "o", "-", BLUE, BLUE),
              (("sigmoid", "oracle"), "rising, true time", "s", "-", ORANGE, ORANGE),
              (("pulse", "gene-split"), "peaked, estimated", "o", "--", BLUE, "white"),
              (("sigmoid", "gene-split"), "rising, estimated", "s", "--", ORANGE, "white"))
    for (prof, mode), lab, mk, ls, col, face in styles:
        rows = [mimic_row("mimic_B_plasma", mcell(prof, m), "rejection", mode=mode)[0] for m in mechs]
        y = np.array([100 * r.rate for r in rows])
        lo = np.array([100 * r.lo for r in rows])
        hi = np.array([100 * r.hi for r in rows])
        x = np.array(deltas) + (0.0012 if mode == "oracle" else -0.0012)
        ax.errorbar(x, y, yerr=[y - lo, hi - y], color=col, ls=ls, lw=1.2, marker=mk, ms=4, mfc=face, mec=col,
                    mew=1.0, capsize=0, elinewidth=0.7, label=lab)
    ax.axhline(alpha, color=INK, lw=0.6, ls=":")
    ax.set_xticks(deltas)
    ax.set_xticklabels(["0"] + [f"{d:.2f}" for d in deltas[1:]])
    ax.set_xlabel(r"true delay $\delta$ (fraction of the time axis)")
    ax.set_ylabel(r"rejection of $\theta_P=0$ (% of pairs)")
    ax.set_ylim(-3, 103)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.15), frameon=False, handlelength=2.2, borderaxespad=0.2,
              labelspacing=0.3)
    ax.text(-0.02, 1.02, "(b)", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")

    # (c) global matched test: rejection rate under the three nulls at the three windows
    ax = axes[1, 0]
    wstyle = ((0.05, "o", GREY, "none"), (0.1, "s", BLUE, BLUE), (0.2, "^", ORANGE, ORANGE))
    nulls = ("H0_null", "H0_select", "H0_late")
    for k, (lam, mk, col, face) in enumerate(wstyle):
        for i, c in enumerate(nulls):
            r = m10_row(c, lam=lam)[0]
            x = i + (k - 1) * 0.22
            ax.errorbar([x], [100 * r.rate], yerr=[[100 * (r.rate - r.lo)], [100 * (r.hi - r.rate)]], color=col,
                        marker=mk, ms=4.5, mfc=face, mec=col, mew=1.0, ls="none", elinewidth=0.8, capsize=0,
                        label=(rf"$\Lambda={lam:.2f}$" if i == 0 else None))
    ax.axhspan(alpha / 2, 1.5 * alpha, color="#e9e8e4", lw=0, zorder=0)
    ax.axhline(alpha, color=INK, lw=0.6, ls=":")
    ax.set_xticks(range(len(nulls)))
    ax.set_xticklabels(["unrelated\ntargets", "selected\ntargets", "late-gene\ntargets"])
    ax.set_ylabel("rejection rate, global null (%)")
    ax.set_ylim(0, 32)
    ax.legend(loc="upper left", frameon=False, borderaxespad=0.2)
    ax.text(-0.02, 1.02, "(c)", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")

    # (d) global matched test: power against the delay at the three windows, and with the true time
    ax = axes[1, 1]
    alts = ("H1_0.02", "H1_0.05", "H1_0.10")
    xs = [0.02, 0.05, 0.10]
    for lam, mk, col, face in wstyle:
        rows = [m10_row(c, lam=lam)[0] for c in alts]
        y = np.array([100 * r.rate for r in rows])
        ax.errorbar(xs, y, yerr=[y - 100 * np.array([r.lo for r in rows]), 100 * np.array([r.hi for r in rows]) - y],
                    color=col, marker=mk, ms=4.5, mfc=face, mec=col, mew=1.0, lw=1.2, elinewidth=0.7, capsize=0,
                    label=rf"$\Lambda={lam:.2f}$")
    rows = [m10_row(c, mode="oracle")[0] for c in alts]
    ax.plot(xs, [100 * r.rate for r in rows], color=BLUE, ls="--", lw=1.0, marker="s", ms=4, mfc="white", mec=BLUE,
            label=r"$\Lambda=0.10$, true time")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:.2f}" for x in xs])
    ax.set_xlabel(r"true delay $\delta$ (fraction of the time axis)")
    ax.set_ylabel("power, global test (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", frameon=False, borderaxespad=0.2, labelspacing=0.3)
    ax.text(-0.02, 1.02, "(d)", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG.with_suffix(".pdf"))
    fig.savefig(OUT_FIG.with_suffix(".png"), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------------

PROV = "% provenance: paper/sagmb/tables/{name}.tex generated by paper/sagmb/assets/leadlag.py from data/sagmb/tables/{src}"


def stack(text: str) -> str:
    """A table header on two lines (split at the last space before the middle)."""
    words = text.split(" ")
    if len(words) < 2:
        return text
    best = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))))
    return r"\shortstack{" + " ".join(words[:best]) + r"\\" + " ".join(words[best:]) + "}"


def sg(x: float, k: int = 1) -> str:
    """A signed number for a table cell, with a math minus."""
    return f"{x:.{k}f}".replace("-", "$-$")


def p1(rate: float) -> str:
    return "--" if not np.isfinite(rate) else f"{100 * rate:.1f}"


def ci(rate: float, lo: float, hi: float) -> str:
    return f"{100 * rate:.1f} ({100 * lo:.1f}--{100 * hi:.1f})"


def write_table(name: str, src: str, body: list[str]) -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    (OUT_TABLES / f"{name}.tex").write_text(PROV.format(name=name, src=src) + "\n" + "\n".join(body) + "\n")


def table_core() -> None:
    keys = list(CORE_METHODS)
    # pairs per dataset of the caption: flat genes from the table (every flat pair is analyzed), the other
    # mechanisms from the design of the simulation (both profiles together)
    r = core_row("boot", "M_flat")[0]
    n_flat = int(sel(CORE, method="M6", estimand="theta_P", mechanism="M_flat", mode="gene-split",
                     quantity="rejection", pair_set="all", Lambda=W, h=H).iloc[0].n_tests)
    if n_flat % int(r.R) or n_flat // int(r.R) != sim_design.cell("core", "M_flat").pairs:
        raise ValueError("caption of tabS_leadlag_core: flat pairs per dataset differ from the design")
    per_mech = {sum(c.pairs for c in sim_design.cells("core") if c.mechanism == m) for m in MECH_ORDER
                if m != "M_flat"}
    if len(per_mech) != 1:
        raise ValueError("caption of tabS_leadlag_core: mechanisms differ in their pairs per dataset")
    body = [r"\begin{table}[tbp]", r"\centering", r"\footnotesize",
            r"\caption{Core design of the lead-lag simulation: percentage of screened pairs called by each method at "
            r"the lag window $\LeadWindowPrimary$ and bandwidth $\LeadBandwidth$, profiles pooled (\LeadCoreR{} "
            rf"datasets; {n_flat // int(r.R)} pairs per dataset for flat genes and {per_mech.pop()} for every other "
            r"mechanism, half with a peaked and half with a rising factor). "
            r"Rows without a delay give a size against the null of the row (no lead-lag asymmetry, or no relation "
            r"for unrelated curves), the delay rows give power. Legacy: the legacy shuffle pipeline, one-sided "
            r"`factor leads'; Velocity: the same on a velocity proxy; LEAP-style: maximum lagged correlation with "
            r"permuted target values; Shift, IAAFT, Zero-phase: surrogates of the target curve (circular shift, "
            r"iterated amplitude-adjusted Fourier transform, zero cross-phase) for $\theta_P$; Cell boot.: Poisson "
            r"cell bootstrap of $\theta_P$ with the pseudotime fixed; Cell shuffle: cell-level shuffle of the "
            r"ordering for $\theta_P$.}",
            r"\label{tab:S-leadlag-core}",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{@{}l" + "r" * len(keys) + "@{}}", r"\toprule",
            "Mechanism & " + " & ".join(stack(CORE_METHODS[k][0]) for k in keys) + r" \\"]
    for mode, title in (("gene-split", "Estimated pseudotime (gene split)"), ("oracle", "True time")):
        body += [r"\midrule", rf"\multicolumn{{{len(keys) + 1}}}{{@{{}}l}}{{\emph{{{title}}}}} \\"]
        for m in MECH_ORDER:
            cells = []
            for k in keys:
                try:
                    cells.append(p1(core_row(k, m, mode=mode)[0].rate))
                except LookupError:
                    cells.append("--")
            body.append(MECH_NAME[m] + " & " + " & ".join(cells) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    if cnt(r.R) != dict((n, v) for n, v, _ in MACROS)["LeadCoreR"]:
        raise ValueError("caption of tabS_leadlag_core: R differs from the macro LeadCoreR")
    write_table("tabS_leadlag_core", "sim_leadlag_core.csv", body)


def table_ofat() -> None:
    mechs = ("M_flat", "M_ident", "M_aff", "M_hill08", "M_del005", "M_unrel")
    methods = (("legacy", "Legacy"), ("boot", "Cell boot."), ("shuffle", "Cell shuffle"))
    body = [r"\begin{table}[tbp]", r"\centering", r"\footnotesize",
            r"\caption{One-factor variants of the core design (estimated pseudotime, lag window $\LeadWindowPrimary$, "
            r"screened pairs, profiles pooled; \LeadOfatR{} datasets per design): percentage of pairs called by the legacy pipeline, "
            r"the cell bootstrap and the cell-level shuffle. Each variant changes one factor of the core design "
            r"with the same simulated genes. Under the depth trend and the compositional trend the rows of flat "
            r"genes are call rates under a trend that is not expression, not sizes. The compositional trend is analyzed "
            r"with the library of non-dominant genes (primary) and with the all-gene library.}",
            r"\label{tab:S-leadlag-ofat}",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{@{}p{3.4cm}l" + "r" * len(mechs) + "@{}}", r"\toprule",
            "Design & Method & " + " & ".join(stack(MECH_NAME[m]) for m in mechs) + r" \\", r"\midrule"]
    for (design, lib), dname in OFAT_NAME.items():
        for i, (k, mname) in enumerate(methods):
            cells = []
            for m in mechs:
                if design == "core":
                    r = core_row(k, m)[0]
                else:
                    r = core_row(k, m, table=OFAT, design=design, library=lib)[0]
                cells.append(p1(r.rate))
            body.append((dname if i == 0 else "") + f" & {mname} & " + " & ".join(cells) + r" \\")
        if (design, lib) != list(OFAT_NAME)[-1]:
            body.append(r"\addlinespace[2pt]")
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_table("tabS_leadlag_ofat", "sim_leadlag_ofat.csv and sim_leadlag_core.csv", body)


def table_mimic() -> None:
    body = [r"\begin{table}[tbp]", r"\centering", r"\footnotesize",
            r"\caption{Donor half-sample inference in the B cell to plasma cell mimics (lag window $\LeadWindowPrimary$, "
            r"$t$ reference with Kish degrees of freedom, screened pairs). Quarter size: \LeadMimicCells{} cells, "
            r"\LeadMimicR{} datasets; full size: \LeadFullCells{} cells, \LeadFullR{} datasets; \LeadMimicDonors{} "
            r"donors and \LeadHalvesSim{} donor halves per dataset, each half with its own pseudotime. Reject: "
            r"percentage of pairs whose \LeadConfPct\% interval excludes "
            r"$0$; miss: percentage whose interval misses the true $\theta_P$. Tests: screened pairs pooled over the "
            r"datasets with the estimated pseudotime. For flat genes the truth is $0$ by convention, and both columns are "
            r"call rates.}",
            r"\label{tab:S-leadlag-mimic}",
            r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
            r" & & \multicolumn{3}{c}{Quarter size, estimated} & \multicolumn{2}{c}{Quarter size, true time} & "
            r"\multicolumn{2}{c}{Full size, estimated} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
            r"Factor & Mechanism & Tests & Reject & Miss & Reject & Miss & Reject & Miss \\", r"\midrule"]

    def cells(cell):
        out = []
        for design, mode in (("mimic_B_plasma", "gene-split"), ("mimic_B_plasma", "oracle"),
                             ("fullmimic_B_plasma", "gene-split")):
            rj = mimic_row(design, cell, "rejection", mode=mode)[0]
            nc = mimic_row(design, cell, "non_coverage", mode=mode)[0]
            if design == "mimic_B_plasma" and mode == "gene-split":
                out.append(cnt(rj.n_tests).replace("{,}", ","))
            out += [p1(rj.rate), p1(nc.rate)]
        return out

    body.append(r"-- & " + MECH_NAME["M_flat"] + " & " + " & ".join(cells(mcell(None, "M_flat"))) + r" \\")
    for prof, pname in (("pulse", "peaked"), ("sigmoid", "rising")):
        body.append(r"\addlinespace[2pt]")
        for i, m in enumerate(MECH_ORDER[1:]):
            if m == "M_kin002":
                continue
            body.append((pname if i == 0 else "") + " & " + MECH_NAME[m] + " & " + " & ".join(cells(mcell(prof, m)))
                        + r" \\")
    body += [r"\midrule", r"\multicolumn{2}{@{}l}{pooled, no delay} & " + " & ".join(cells("pool=delay0")) + r" \\",
             r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    # the caption gives one donor count and one number of donor halves for both designs
    for q in ("n_donors", "n_halves_donor"):
        if diag("mimic_B_plasma", q)[0]["mean"] != diag("fullmimic_B_plasma", q)[0]["mean"]:
            raise ValueError(f"caption of tabS_leadlag_mimic: {q} differs between the two mimics")
    write_table("tabS_leadlag_mimic", "sim_leadlag_mimic.csv", body)


def table_halfsample() -> None:
    refs = (("kish", r"$t$, Kish df"), ("donors", r"$t$, $D-1$ df"), ("satterthwaite", r"$t$, Satterthwaite df"),
            ("normal", "normal"))
    body = [r"\begin{table}[tbp]", r"\centering", r"\footnotesize",
            r"\caption{Reference distributions and variance of the half-sample interval (estimated pseudotime, lag "
            r"window $\LeadWindowPrimary$, screened pairs). Top: percentage of the pairs without a delay (identical "
            r"curves, affine and Hill links, both factor profiles) whose \LeadConfPct\% interval misses the true $\theta_P$, by reference "
            r"distribution and design, with the Korn--Graubard interval \citep{korn1998}; for monocyte to macrophage also with cell "
            r"halves in place of donor halves. Middle: median over pairs of the ratio of the half-sample variance "
            r"to the cell-bootstrap variance. Bottom: the two-group placebo ordering of the quarter-size mimic "
            r"(root-state cells first, then all others, each group in random order; first \LeadPlaceboR{} datasets).}",
            r"\label{tab:S-leadlag-halfsample}",
            r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
            r" & B to plasma, quarter & B to plasma, full & Monocyte to macrophage \\", r"\midrule",
            r"\multicolumn{4}{@{}l}{\emph{Miss rate, pairs without a delay}} \\"]
    for ref, rname in refs:
        row = []
        for design in ("mimic_B_plasma", "fullmimic_B_plasma", "mimic_mono_macro"):
            r = mimic_row(design, "pool=delay0", "non_coverage", reference=ref)[0]
            row.append(ci(r.rate, r.lo, r.hi))
        body.append(rname + " & " + " & ".join(row) + r" \\")
    r = mimic_row("mimic_mono_macro", "pool=delay0", "non_coverage", method="M7c", halves="cell")[0]
    body.append(r"cell halves, $t$, Kish df & -- & -- & " + ci(r.rate, r.lo, r.hi) + r" \\")
    body += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{Median variance ratio, half samples to cell bootstrap}} \\"]
    for mode, mname in (("gene-split", "estimated pseudotime"), ("oracle", "true time")):
        row = []
        for design in ("mimic_B_plasma", "fullmimic_B_plasma", "mimic_mono_macro"):
            try:
                r = mimic_row(design, "pool=delay0", "v_ratio_median", mode=mode, method="M6", halves=None,
                              reference=None)[0]
                row.append(f"{r.value:.2f}")
            except LookupError:
                row.append("--")
        body.append(mname + " & " + " & ".join(row) + r" \\")
    body += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{Two-group placebo (quarter size): rejections / tests}} \\"]
    for method, curves, mname in (("M7", "adjusted", "half samples, donor-adjusted curves"),
                                  ("M7", "unadjusted", "half samples, unadjusted curves"),
                                  ("M3", "adjusted", "cell-level shuffle, donor-adjusted curves"),
                                  ("M3", "unadjusted", "cell-level shuffle, unadjusted curves")):
        r = mimic_row("mimic_B_plasma", "pool=all", "rejection", mode="two-group", method=method,
                      halves="donor" if method == "M7" else None, reference="kish" if method == "M7" else None,
                      curves=curves)[0]
        body.append(mname + rf" & {int(r.n_events)} / {cnt(r.n_tests).replace('{,}', ',')} & & \\")
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_table("tabS_leadlag_halfsample", "sim_leadlag_mimic.csv", body)


def table_global() -> None:
    body = [r"\begin{table}[tbp]", r"\centering", r"\footnotesize",
            r"\caption{Global matched test: rejection rate (percentage of datasets) of the global null at the nominal "
            r"level \LeadAlphaPct\%, by scenario and lag window, with the Clopper--Pearson interval "
            r"\citep{clopper1934} for the matched test on the estimated pseudotime (\LeadGlobalNullR{} datasets per "
            r"null scenario, \LeadGlobalAltR{} per delay). True time: the matched "
            r"test on the true time. The comparators replace the decoy-adjusted contrast by the factor's own "
            r"asymmetry (without decoys), draw an independent control for every pair (pair-level replacement) or "
            r"replace the targets by unmatched random genes. Coverage: percentage of datasets whose pigeonhole "
            r"interval covers the dataset's true contrast.}",
            r"\label{tab:S-leadlag-global}",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{@{}p{3.2cm}lrrrrrr@{}}", r"\toprule",
            r"Scenario & $\Lambda$ & " + " & ".join(stack(x) for x in ("Matched test", "True time", "Without decoys",
                                                                    "Pair-level replacement", "Unmatched genes",
                                                                    "Coverage")) + r" \\",
            r"\midrule"]
    for c in GLOBAL_CELLS:
        for i, lam in enumerate((0.05, 0.1, 0.2)):
            r = m10_row(c, lam=lam)[0]
            row = [ci(r.rate, r.lo, r.hi), p1(m10_row(c, lam=lam, mode="oracle")[0].rate)]
            row += [p1(m10_row(c, lam=lam, method=m)[0].rate) for m in ("M10_TF", "M10_pair", "M10u")]
            row.append(p1(m10_row(c, quantity="coverage_pigeonhole", lam=lam)[0].rate))
            body.append((GLOBAL_NAME[c] if i == 0 else "") + f" & ${lam:.2f}$ & " + " & ".join(row) + r" \\")
        if c != GLOBAL_CELLS[-1]:
            body.append(r"\addlinespace[2pt]")
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    # the caption gives one number of datasets for the null scenarios and one for the delays
    for cells_, ref in ((("H0_null", "H0_select", "H0_late"), "H0_null"), (("H1_0.02", "H1_0.05", "H1_0.10"), "H1_0.02")):
        if {int(m10_row(c, lam=lam)[0].R) for c in cells_ for lam in (0.05, 0.1, 0.2)} != {int(m10_row(ref)[0].R)}:
            raise ValueError("caption of tabS_leadlag_global: the numbers of datasets differ between scenarios")
    write_table("tabS_leadlag_global", "sim_leadlag_m10.csv", body)


def table_size() -> None:
    body = [r"\begin{table}[tbp]", r"\centering", r"\footnotesize",
            r"\caption{Predicted against simulated size of the cell-level shuffle test of $\theta_P$ in the core "
            r"design with the true time (\LeadCoreR{} datasets). Predicted: the mean over pairs of the size formula of "
            r"Proposition~\ref{prop:leadlag-shuffle}; simulated: the rejection rate with its Korn--Graubard "
            r"interval \citep{korn1998}; inside: whether the prediction lies in that interval. The planned comparisons "
            r"are the rows at $\Lambda=\LeadWindowPrimary$.}",
            r"\label{tab:S-leadlag-size}",
            r"\begin{tabular}{@{}llllrrl@{}}", r"\toprule",
            r"Pairs & Factor & $h$ & $\Lambda$ & Predicted & Simulated & Inside \\", r"\midrule"]
    s = SIZE.sort_values(["mechanism", "profile", "h", "Lambda"], na_position="first")
    for _, r in s.iterrows():
        prof = {"pulse": "peaked", "sigmoid": "rising"}.get(r.profile, "--")
        body.append(f"{MECH_NAME[r.mechanism]} & {prof} & ${r.h:g}$ & ${r.Lambda:.2f}$ & {p1(r.pred)} & "
                    f"{ci(r.rate, r.lo, r.hi)} & {'yes' if bool(r.inside) else 'no'}" + r" \\")
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    if set(SIZE.R.astype(int)) != {int(core_row("boot", "M_flat", mode="oracle")[0].R)}:
        raise ValueError("caption of tabS_leadlag_size: R differs from that of the core design")
    write_table("tabS_leadlag_size", "sim_leadlag_size_formula.csv", body)


def table_rules() -> None:
    body = [r"\begin{table}[tbp]", r"\centering", r"\footnotesize",
            r"\caption{The three switching rules of the lead-lag component and their outcomes, read from the "
            r"simulation (rates in percent; limits are \LeadConfPct\% Monte Carlo limits: dataset-bootstrap percentile "
            r"limits of paired differences, Clopper--Pearson \citeyearpar{clopper1934} limits of one test per dataset, "
            r"Korn--Graubard \citeyearpar{korn1998} limits of pooled tests).}",
            r"\label{tab:S-leadlag-rules}",
            r"\begin{tabular}{@{}p{3.6cm}p{5.6cm}rrl@{}}", r"\toprule",
            r"Rule & Clause & Estimate & Limit & Passes \\", r"\midrule"]
    yes = {"pass": "yes", "fail": "no"}

    def bound(entry, clause, **kw) -> str:
        """The bound of a criterion ('upper limit < 0.025') in percent."""
        crit = sel(OUTC, entry=entry, clause=clause, **kw).criterion.unique()
        if len(crit) != 1:
            raise ValueError(f"entry {entry} {clause}: more than one criterion")
        return f"{100 * float(re.search(r'([0-9.]+)$', crit[0].strip()).group(1)):g}"
    b4, v4 = bound(4, "(b)"), bound(4, "veto")
    b5, v5, b6, v6 = bound(5, "(ii)"), bound(5, "(iii)"), bound(6, "(i)"), bound(6, "(ii)")
    for cand in (0.05, 0.2):
        r = one(OUTC, entry=4, clause="(a)", candidate=cand)
        body.append(rf"Lag window: $\Lambda={cand:.2f}$ instead of ${W:.2f}$ & power gain, minimum over the three "
                    rf"delays (lower limit $>0$) & {sg(100 * r.estimate)} & {sg(100 * r.lower)} & {yes[r['pass']]} \\")
        for c in ("H0_null", "H0_select", "H0_late"):
            rb = one(OUTC, entry=4, clause="(b)", candidate=cand, cell_id=c)
            rv = one(OUTC, entry=4, clause="veto", candidate=cand, cell_id=c)
            body.append(rf" & size increase, {GLOBAL_NAME[c]} (upper limit $<{b4}$) & {sg(100 * rb.estimate)} & "
                        rf"{sg(100 * rb.upper)} & {yes[rb['pass']]} \\")
            body.append(rf" & veto: size at $\Lambda={cand:.2f}$, {GLOBAL_NAME[c]} (lower limit $>{v4}$) & "
                        rf"{100 * rv.rate:.1f} & {100 * rv.lower:.1f} & {'no veto' if rv['pass'] == 'pass' else 'veto'} \\")
        body.append(r"\addlinespace[2pt]")
    e = one(OUTC, entry=4, clause="entry")
    body.append(rf"\emph{{Outcome}} & the window stays at $\Lambda={float(e.value):.2f}$ & & & \\")
    body.append(r"\midrule")
    r = one(OUTC, entry=5, clause="(ii)")
    body.append(r"Per-pair calls, B cell to plasma & pooled miss rate of the pairs without a delay, quarter-size "
                rf"mimic (upper limit $\le {b5}$) & {100 * r.rate:.2f} & {100 * r.upper:.2f} & {yes[r['pass']]} \\")
    v = sel(OUTC, entry=5, clause="(iii)")
    worst = v.loc[v.lower.idxmax()]
    body.append(rf" & veto: largest lower limit of the {len(v)} veto cells (lower limit $>{v5}$) & {100 * worst.rate:.2f} & "
                rf"{100 * worst.lower:.2f} & no veto \\")
    if (v["pass"] != "pass").any():
        raise ValueError("a veto cell of rule 5 vetoes: the table text is wrong")
    body.append(rf"\emph{{Outcome}} & per-pair calls: {one(OUTC, entry=5, clause='entry').value} & & & \\")
    body.append(r"\midrule")
    r = one(OUTC, entry=6, clause="(i)")
    body.append(r"Rank-based $\theta_S$, B cell to plasma & pooled miss rate of the landmark pairs, quarter-size "
                rf"mimic (upper limit $\le {b6}$) & {100 * r.rate:.2f} & {100 * r.upper:.2f} & {yes[r['pass']]} \\")
    v = sel(OUTC, entry=6, clause="(ii)")
    worst = v.loc[v.lower.idxmax()]
    if (v["pass"] != "pass").any():
        raise ValueError("a veto cell of rule 6 vetoes: the table text is wrong")
    body.append(rf" & veto: largest lower limit of the {len(v)} peaked-factor cells (lower limit $>{v6}$) & "
                rf"{100 * worst.rate:.2f} & {100 * worst.lower:.2f} & no veto \\")
    body.append(rf"\emph{{Outcome}} & $\theta_S$: {one(OUTC, entry=6, clause='entry').value} & & & \\")
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_table("tabS_leadlag_rules", "sim_leadlag_switch_outcomes.csv", body)


def table_oc_rows() -> None:
    """Rows of the main table of operating characteristics: Component & Scenario & Method & Quantity & Nominal &
    Simulated (interval)."""
    alpha = f"{100 * float(PRESPECIFIED['shared']['alpha']):g}" + r"\%"

    def cip(r) -> str:
        """A rate and its interval in the format of the other components' rows: 5.3\% (4.0--6.8)."""
        return f"{100 * r.rate:.1f}" + r"\%" + f" ({100 * r.lo:.1f}--{100 * r.hi:.1f})"
    rows = []
    for cell, scen in (("H0_null", "global null, targets unrelated to the factors"),
                       ("H0_late", "global null, late-gene targets"),
                       ("H0_select", "global null, targets selected for time signal")):
        r = m10_row(cell)[0]
        rows.append(["Lead-lag", scen + rf" ($\Lambda={W:.2f}$)", "matched global test", "rejection rate", alpha,
                     cip(r)])
    r = mimic_row("mimic_B_plasma", "pool=delay0", "non_coverage")[0]
    rows.append(["Lead-lag", "B cell to plasma mimic, pairs without a delay", "donor half-sample interval",
                 "miss rate", alpha, cip(r)])
    r = mimic_row("mimic_B_plasma", mcell("pulse", "M_del010"), "rejection")[0]
    ro = mimic_row("mimic_B_plasma", mcell("pulse", "M_del010"), "rejection", mode="oracle")[0]
    rows.append(["Lead-lag", rf"B cell to plasma mimic, delay ${dict(FIXED_DELAYS)['M_del010']:.2f}$, peaked factor",
                 "donor half-sample interval", r"power (true time: " + f"{100 * ro.rate:.1f}" + r"\%)", "--", cip(r)])
    r = mimic_row("mimic_B_plasma", mcell("pulse", "M_del010"), "non_coverage")[0]
    rows.append(["Lead-lag", rf"B cell to plasma mimic, delay ${dict(FIXED_DELAYS)['M_del010']:.2f}$, peaked factor",
                 "donor half-sample interval", "miss rate", alpha, cip(r)])
    r = core_row("legacy", "M_ident")[0]
    rows.append(["Lead-lag", "core design, identical curves", "legacy shuffle pipeline",
                 r"`factor leads' rate", alpha, cip(r)])
    lines = [PROV.format(name="tab_oc_rows_leadlag", src="sim_leadlag_m10.csv, sim_leadlag_mimic.csv and "
                         "sim_leadlag_core.csv"),
             "% body rows only: Component & Scenario & Method & Quantity & Nominal & Simulated (interval); rates in"
             " percent, estimated pseudotime"]
    # a scenario repeated from the row above reads 'As above' (keeps the main table short)
    rows = [r if i == 0 or r[1] != rows[i - 1][1] else [r[0], "As above"] + list(r[2:]) for i, r in enumerate(rows)]
    for row in rows:
        if len(row) != 6:
            raise ValueError("an operating-characteristics row must have six columns")
        lines.append(" & ".join(row) + r" \\")
    (OUT_TABLES / "tab_oc_rows_leadlag.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    macros_rules()
    macros_constants()
    macros_designs()
    macros_core()
    macros_ofat()
    macros_mimic()
    macros_global()
    macros_size()
    write_numbers()
    figure()
    table_core()
    table_ofat()
    table_mimic()
    table_halfsample()
    table_global()
    table_size()
    table_rules()
    table_oc_rows()
    print(f"wrote {OUT_NUMBERS.relative_to(REPO)} ({len(MACROS)} macros), {OUT_FIG.relative_to(REPO)}.pdf/.png "
          f"and the tables in {OUT_TABLES.relative_to(REPO)}")


if __name__ == "__main__":
    main()
