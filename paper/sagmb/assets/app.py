"""Paper assets of the real-data example (lead-lag along the B cell to plasma cell lineage).

Run from the repository root::

    PYTHONPATH=src python paper/sagmb/assets/app.py [--tables DIR] [--out DIR]

Reads the committed tables ``data/sagmb/tables/app_leadlag_*.csv`` (written by ``python -m
sagmb.leadlag.app_example tables``), the design table ``design_lineages.csv``, two simulation tables for the
simulation results that the section quotes next to the real-data results (``sim_leadlag_switch_outcomes.csv``:
the global test under late-gene targets; ``sim_leadlag_mimic.csv``: the power of the per-pair procedure at the
full real size) and the frozen plan ``PRESPECIFIED`` (design constants), and writes into ``paper/sagmb/``:

* ``numbers_app.tex``: the macros ``\\App...`` of the section, each with a comment naming its source table, the
  rows and the column;
* ``figures/fig_app_leadlag.pdf`` and ``.png`` (300 dpi): the figure of the section;
* ``tables/tab_app_naive_calibrated.tex``: the main table (naive and calibrated procedures on the same pairs);
* ``tables/tabS_app_*.tex``: the supplementary tables (pair sets, global test, placebos, named pairs).

Rounding: percentages to one decimal, statistics to three decimals (four for T and its interval, which are
small), counts with a thousands separator.  Nothing here draws a random number or reads expression data.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from sagmb.common import PRESPECIFIED as P  # noqa: E402
from sagmb.leadlag import halfsample as hs  # noqa: E402
from sagmb.leadlag import m10 as m10mod  # noqa: E402
from sagmb.paper_assets import style as S  # noqa: E402

TABLES = REPO / "data" / "sagmb" / "tables"
PAPER = REPO / "paper" / "sagmb"
LAM = 0.1                                  # the primary window (checked against the rule outcome below)
ALPHA = float(P["shared"]["alpha"])
METHOD_NAME = {"M1": "Legacy pipeline", "M13": "LEAP-style statistic", "M4": "Circular shift",
               "M5z": "Zero-cross-phase surrogate", "M6": "Cell bootstrap, pseudotime fixed",
               "M3": "Cell-level shuffle", "M7": r"Donor half-samples, $\theta_P$",
               "M8": r"Donor half-samples, $\theta_S$"}
NAIVE = ("M1", "M13", "M4", "M5z", "M6", "M3")
CALIB = ("M7", "M8")
FIG_SHORT = {"M1": "legacy\npipeline", "M13": "LEAP-\nstyle", "M4": "circular\nshift", "M5z": "zero-\nphase",
             "M6": "cell\nboot.", "M3": "cell\nshuffle", "M7": "halves\n" + r"$\theta_P$",
             "M8": "halves\n" + r"$\theta_S$"}

MACROS: list[tuple[str, str, str]] = []


def mac(name: str, value: str, source: str) -> str:
    if not re.fullmatch(r"App[A-Za-z]+", name):
        raise ValueError(f"macro name {name!r} must be 'App' followed by letters")
    if any(n == name for n, _, _ in MACROS):
        raise ValueError(f"macro {name!r} defined twice")
    MACROS.append((name, value, source))
    return value


def _neg(s: str) -> str:
    return r"\ensuremath{-" + s[1:] + "}" if s.startswith("-") else s


def pct(rate: float) -> str:
    if not np.isfinite(rate):
        raise ValueError("rate is not finite")
    return _neg(f"{100 * rate:.1f}")


def pct_nc(rate: float) -> str:
    """A percentage, or 'not computed' for a limit that a pool without an interval does not have."""
    return pct(rate) if np.isfinite(rate) else "not computed"


def dec(x: float, k: int = 3) -> str:
    if not np.isfinite(x):
        raise ValueError("value is not finite")
    s = f"{x:.{k}f}"
    if float(s) == 0 and s.startswith("-"):
        s = s[1:]
    return _neg(s)


def pexpr(p: float) -> str:
    """A p-value as a statement for the prose: '$p=0.561$' or '$p<0.001$' (the macro carries the relation)."""
    v = pval(p)
    return r"\ensuremath{p<0.001}" if v.startswith(r"\ensuremath{<") else rf"\ensuremath{{p={v}}}"


def pval(p: float) -> str:
    """A p-value: three decimals, or '< 0.001' as a bound below that (the permutation floor is 1/(B+1))."""
    if not np.isfinite(p):
        raise ValueError("p is not finite")
    return r"\ensuremath{<0.001}" if p < 0.001 else f"{p:.3f}"


def sci(x: float, k: int = 1) -> str:
    """A small positive number in scientific notation, mantissa with ``k`` decimals."""
    if not np.isfinite(x) or x <= 0:
        raise ValueError("sci needs a finite positive number")
    e = int(math.floor(math.log10(x)))
    m = x / 10 ** e
    if round(m, k) >= 10:
        m, e = m / 10, e + 1
    return rf"\ensuremath{{{m:.{k}f}\times10^{{{e}}}}}"


def cnt(n: float) -> str:
    n = int(round(float(n)))
    s = f"{abs(n):,}".replace(",", "{,}")
    return ("-" if n < 0 else "") + s


def read(tables: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(tables / name)


def one(df: pd.DataFrame, **kw) -> pd.Series:
    m = pd.Series(True, index=df.index)
    for k, v in kw.items():
        if isinstance(v, float):
            col = pd.to_numeric(df[k], errors="coerce")
            m &= np.isclose(col.fillna(np.inf), v)
        elif v is None:
            m &= df[k].isna()
        else:
            m &= df[k].astype(str) == str(v)
    r = df[m]
    if len(r) != 1:
        raise LookupError(f"{len(r)} rows for {kw}")
    return r.iloc[0]


def filt(kw: dict) -> str:
    return ", ".join(f"{k}={'empty' if v is None else v}" for k, v in kw.items())


# ---------------------------------------------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------------------------------------------


def numbers(T: Path) -> dict:
    """Register every macro; returns the frames the figure and the tables use."""
    out = {}
    outc = read(T, "sim_leadlag_switch_outcomes.csv")
    lam_rule = float(one(outc, entry=4, clause="entry")["value"])
    if not math.isclose(lam_rule, LAM):
        raise ValueError(f"the window rule gives {lam_rule}, not {LAM}")
    calls_rule = str(one(outc, entry=5, clause="entry", candidate="B_plasma")["value"])
    role_rule = str(one(outc, entry=6, clause="entry", candidate="B_plasma")["value"])
    src_rules = "sim_leadlag_switch_outcomes.csv, rows entry=4/5/6, clause=entry, column value"
    mac("AppWindow", f"{LAM:.2f}", src_rules + " (rule 4)")
    mac("AppWindowSmall", f"{min(w for w in (0.05, 0.1, 0.2)):.2f}", "PRESPECIFIED leadlag.grid_lags candidates")
    mac("AppWindowLarge", f"{max(w for w in (0.05, 0.1, 0.2)):.2f}", "PRESPECIFIED leadlag.grid_lags candidates")
    if calls_rule != "calls" or role_rule != "tested":
        raise ValueError("the rule outcomes for B_plasma are not 'calls' and 'tested'")

    # design of the lineage
    dl = read(T, "design_lineages.csv")
    lin = one(dl, lineage="B_plasma")
    s = "design_lineages.csv, row lineage=B_plasma, column "
    mac("AppCells", cnt(lin["n_cells"]), s + "n_cells")
    mac("AppCellsB", cnt(int(re.search(r"B cell=(\d+)", lin["cells_by_state"]).group(1))), s + "cells_by_state")
    mac("AppCellsPlasma", cnt(int(re.search(r"plasma cell=(\d+)", lin["cells_by_state"]).group(1))),
        s + "cells_by_state")
    mac("AppDonors", cnt(lin["n_donors"]), s + "n_donors")
    mac("AppTissues", cnt(lin["n_tissues"]), s + "n_tissues")
    mac("AppKish", dec(lin["kish_donors"], 2), s + "kish_donors")
    mac("AppDf", dec(lin["kish_donors"] - 1, 2), s + "kish_donors, minus 1 (leadlag.m7: df = D_Kish - 1)")
    mac("AppDonorsRule", cnt(lin["n_donors_rule"]), s + "n_donors_rule")
    mac("AppMinDonors", cnt(P["leadlag"]["donor_rule"]["min_donors"]), "PRESPECIFIED leadlag.donor_rule.min_donors")
    mac("AppHalves", cnt(lin["donor_halves_done"]), s + "donor_halves_done")
    mac("AppHalfRhoMedian", dec(lin["donor_half_spearman_median"], 2), s + "donor_half_spearman_median")
    mac("AppHalfRhoMin", dec(lin["donor_half_spearman_min"], 2), s + "donor_half_spearman_min")
    mac("AppOrderingGenes", cnt(lin["n_O"]), s + "n_O")
    mac("AppProjRho", dec(lin["proj_placebo_abs_spearman_median"], 2), s + "proj_placebo_abs_spearman_median")
    mac("AppLibRho", dec(lin["libsize_placebo_spearman"], 2), s + "libsize_placebo_spearman")
    mac("AppDetection", f"{P['leadlag']['evaluability_screen']['detection_primary']:.2f}",
        "PRESPECIFIED leadlag.evaluability_screen.detection_primary")
    mac("AppRtwoMin", f"{P['leadlag']['evaluability_screen']['r2_t_min']:.2f}",
        "PRESPECIFIED leadlag.evaluability_screen.r2_t_min")
    mac("AppBandwidth", f"{0.05:.2f}", "PRESPECIFIED leadlag.curves (h = 0.05)")
    hv = re.search(r"h = ([0-9.]+) and h = ([0-9.]+)", P["leadlag"]["robustness_core_set"])
    mac("AppBandwidthSmall", hv.group(1), "PRESPECIFIED leadlag.robustness_core_set (i), the smaller bandwidth")
    mac("AppBandwidthLarge", f"{float(hv.group(2)):.2f}", "PRESPECIFIED leadlag.robustness_core_set (i), the larger "
        "bandwidth")
    mac("AppDetectionLow", f"{P['leadlag']['evaluability_screen']['detection_sensitivity']:.2f}",
        "PRESPECIFIED leadlag.evaluability_screen.detection_sensitivity")
    dh = re.search(r"detection ([0-9.]+) and ([0-9.]+)\.", P["leadlag"]["sensitivities"])
    if not math.isclose(float(dh.group(1)), float(P["leadlag"]["evaluability_screen"]["detection_sensitivity"])):
        raise ValueError("the detection sensitivities of the plan changed")
    mac("AppDetectionHigh", f"{float(dh.group(2)):.2f}", "PRESPECIFIED leadlag.sensitivities, pair-set level "
        "(the second detection threshold)")
    mac("AppQ", f"{hs.Q_BH:.2f}", "PRESPECIFIED leadlag.confirmatory (BH q = 0.05; halfsample.Q_BH)")
    mac("AppAlpha", f"{100 * ALPHA:.0f}", "PRESPECIFIED shared.alpha, as a percentage")
    mac("AppAlphaLevel", f"{ALPHA:.2f}", "PRESPECIFIED shared.alpha (the level of an unadjusted rejection)")
    mac("AppBradleyHi", f"{150 * ALPHA:.1f}", "PRESPECIFIED shared.alpha: upper end 1.5 alpha of Bradley's band, "
        "in percent")
    gthr = float(P["leadlag"]["gap_flag"]["threshold"])
    gflag = str(lin["gap_flag"]) in ("True", "1", "1.0")
    if gflag != (float(lin["gap"]) > gthr):
        raise ValueError("the gap flag of B_plasma does not match its statistic and threshold")
    mac("AppGap", dec(lin["gap"], 2), s + "gap")
    mac("AppGapThreshold", f"{gthr:.2f}", "PRESPECIFIED leadlag.gap_flag.threshold")
    mac("AppGapCellShare", f"{100 * float(P['leadlag']['gap_flag']['window_cell_frac']):.1f}",
        "PRESPECIFIED leadlag.gap_flag.window_cell_frac, in percent")
    if not gflag:
        raise ValueError("the text states that B_plasma is gap-flagged; design_lineages.csv says it is not")
    # the pigeonhole bootstrap and the Besag-Clifford stopping of the extra placebo draws (plan and code constants)
    if f"B = {m10mod.B_BOOTSTRAP:,}" not in P["leadlag"]["m10"]:
        raise ValueError("the pigeonhole B of the code is not the plan's")
    mac("AppGlobalBBoot", cnt(m10mod.B_BOOTSTRAP), "PRESPECIFIED leadlag.m10, Interval (B = 2,000; m10.B_BOOTSTRAP)")
    bc = re.search(r"h = (\d+), B_max = ([\d,]+)", P["leadlag"]["placebo_details"])
    if int(bc.group(1)) != int(m10mod.H_STOP):
        raise ValueError("the Besag-Clifford h of the code is not the plan's")
    mac("AppBCh", bc.group(1), "PRESPECIFIED leadlag.placebo_details (iv), Besag-Clifford h (m10.H_STOP)")
    mac("AppBCBmax", cnt(int(bc.group(2).replace(",", ""))), "PRESPECIFIED leadlag.placebo_details (iv), B_max")

    # pair sets
    ps = read(T, "app_leadlag_pair_sets.csv")
    s = "app_leadlag_pair_sets.csv, rows lineage=B_plasma, pair_set=e2, step="
    r = lambda step, ps_="e2": one(ps, lineage="B_plasma", pair_set=ps_, step=step)  # noqa: E731
    mac("AppPairsMapped", cnt(r("mapped")["n_pairs"]), s + "mapped, column n_pairs")
    mac("AppPairsDetected", cnt(r("lineage detection")["n_pairs"]), s + "lineage detection, column n_pairs")
    mac("AppPairsDesign", cnt(r("lineage detection")["design_n_pairs"]), s + "lineage detection, column design_n_pairs")
    mac("AppPairsDesignDiff", cnt(abs(r("lineage detection")["design_n_pairs"] - r("lineage detection")["n_pairs"])),
        s + "lineage detection, |design_n_pairs - n_pairs|")
    # the text says: the rebuilt primary set is smaller than the design count, the other two rebuilt sets larger
    d_prim = int(r("lineage detection")["n_pairs"]) - int(r("lineage detection")["design_n_pairs"])
    d_det = int(r("lineage detection", "e2_det005")["n_pairs"]) - int(r("lineage detection", "e2_det005")["design_n_pairs"])
    mono_row = one(ps, lineage="mono_macro", pair_set="e2", step="lineage detection")
    d_mono = int(mono_row["n_pairs"]) - int(mono_row["design_n_pairs"])
    if not (d_prim < 0 < d_det and d_mono > 0):
        raise ValueError(f"signs of the design-count differences changed: {d_prim}, {d_det}, {d_mono}")
    mac("AppPairsDesignDiffDetLow", cnt(d_det), "app_leadlag_pair_sets.csv, row lineage=B_plasma, pair_set=e2_det005, "
        "step=lineage detection, n_pairs - design_n_pairs (positive: the rebuilt set is larger)")
    mac("AppPairsDesignDiffMono", cnt(d_mono), "app_leadlag_pair_sets.csv, row lineage=mono_macro, pair_set=e2, "
        "step=lineage detection, n_pairs - design_n_pairs (positive: the rebuilt set is larger)")
    mac("AppPairsRtwoFail", cnt(r("fails R2_t only")["n_pairs"]), s + "fails R2_t only, column n_pairs")
    e2 = r("screened (evaluable)")
    mac("AppPairs", cnt(e2["n_pairs"]), s + "screened (evaluable), column n_pairs")
    mac("AppPairsTFs", cnt(e2["n_tfs"]), s + "screened (evaluable), column n_tfs")
    mac("AppPairsTargets", cnt(e2["n_targets"]), s + "screened (evaluable), column n_targets")
    for key, name in (("dorothea_ab", "Dorothea"), ("trrust", "Trrust"), ("e2_det005", "DetLow")):
        mac(f"AppPairs{name}", cnt(r("screened (evaluable)", key)["n_pairs"]),
            f"app_leadlag_pair_sets.csv, rows lineage=B_plasma, pair_set={key}, step=screened (evaluable), column n_pairs")
    out["pair_sets"] = ps

    # diagnostics
    dg = read(T, "app_leadlag_diagnostics.csv")
    d = lambda q: float(one(dg, lineage="B_plasma", state="all", quantity=q)["value"])  # noqa: E731
    s = "app_leadlag_diagnostics.csv, row lineage=B_plasma, state=all, quantity="
    mac("AppMonotoneTFShare", pct(d("monotone_tf_pair_share")), s + "monotone_tf_pair_share, column value")
    mac("AppLandmarkShare", pct(d("landmark_tf_pair_share")), s + "landmark_tf_pair_share, column value")
    mac("AppBothMonotoneShare", pct(d("both_monotone_pair_share")), s + "both_monotone_pair_share, column value")
    mac("AppReferenceGenes", cnt(d("n_reference_genes")), s + "n_reference_genes, column value")

    # methods on the real pairs
    mt = read(T, "app_leadlag_methods.csv")
    out["methods"] = mt
    s = "app_leadlag_methods.csv, row method={m}{w}, column {c}"
    for m, tag in (("M1", "Legacy"), ("M13", "Leap"), ("M4", "Shift"), ("M5z", "Phase"), ("M6", "Boot"),
                   ("M3", "Shuffle"), ("M7", "Halves"), ("M8", "HalvesS")):
        kw = dict(method=m) if m == "M1" else dict(method=m, window=LAM)
        if m == "M1":
            kw["side"] = "one-sided"
        row = one(mt, **kw)
        w = f", window={LAM}" if m != "M1" else ", side=one-sided"
        mac(f"AppRate{tag}", pct(row["rate05"]), s.format(m=m, w=w, c="rate05 (share of tested pairs with p <= 0.05)"))
        if m in ("M1", "M13", "M4", "M5z", "M7", "M8"):
            mac(f"AppBH{tag}", cnt(row["n_bh"]), s.format(m=m, w=w, c="n_bh"))
    for m, tag in (("M7", "Halves"), ("M8", "HalvesS")):
        row = one(mt, method=m, window=LAM)
        mac(f"AppLead{tag}", cnt(row["n_bh_lead"]), s.format(m=m, w=f", window={LAM}", c="n_bh_lead"))
        mac(f"AppLag{tag}", cnt(row["n_bh_lag"]), s.format(m=m, w=f", window={LAM}", c="n_bh_lag"))
        mac(f"AppTested{tag}", cnt(row["n_pairs"]), s.format(m=m, w=f", window={LAM}", c="n_pairs"))
    m1 = one(mt, method="M1", side="one-sided")
    mac("AppBHLegacyConsistent", cnt(m1["n_bh_lead"]), s.format(m="M1", w=", side=one-sided",
                                                                c="n_bh_lead (BH and the peak-lag rule)"))
    m1t = one(mt, method="M1", side="two-sided")
    mac("AppRateLegacyTwo", pct(m1t["rate05"]), s.format(m="M1", w=", side=two-sided", c="rate05"))
    for lam, tag in ((0.05, "Small"), (0.2, "Large")):
        row = one(mt, method="M7", window=lam)
        mac(f"AppBHHalves{tag}", cnt(row["n_bh"]), s.format(m="M7", w=f", window={lam}", c="n_bh"))

    # calls of the sensitivities (M7 at the primary window)
    ca = read(T, "app_leadlag_calls.csv")
    s = "app_leadlag_calls.csv, row method=M7, pair_set=e2, window=0.1, analysis={a}, column {c}"
    for a, tag in (("h0025", "HSmall"), ("h01", "HLarge"), ("unadjusted", "Unadj")):
        row = one(ca, method="M7", pair_set="e2", window=LAM, analysis=a)
        mac(f"AppBHHalves{tag}", cnt(int(row["n_lead"]) + int(row["n_lag"])), s.format(a=a, c="n_lead + n_lag"))
    # calls over every window, bandwidth and the unadjusted curves (M7 and M8 of B_plasma)
    cb = ca[ca["lineage"] == "B_plasma"].copy()
    cb["n_calls"] = pd.to_numeric(cb["n_lead"]).fillna(0) + pd.to_numeric(cb["n_lag"]).fillna(0)
    mac("AppCallsPrimaryAll", cnt(cb[cb["pair_set"] == "e2"]["n_calls"].sum()),
        "app_leadlag_calls.csv, rows lineage=B_plasma, pair_set=e2 (methods M7 and M8, every analysis and window), "
        "sum of n_lead + n_lag")
    other = cb[(cb["pair_set"] != "e2") & (cb["n_calls"] > 0)]
    if set(other["pair_set"]) - {"trrust"} or set(np.round(other["window"].astype(float), 2)) - {0.2}:
        raise ValueError("the text says that only the TRRUST pairs at the window 0.20 gave calls")
    mac("AppCallsOtherMax", cnt(other["n_calls"].max() if len(other) else 0),
        "app_leadlag_calls.csv, rows lineage=B_plasma, pair_set other than e2, maximum of n_lead + n_lag over the rows "
        "(all of them pair_set=trrust, window=0.2)")
    row = one(ca, method="M7", pair_set="e2", window=LAM, analysis="primary")
    mac("AppNotEstimable", cnt(row["n_not_estimable"]), s.format(a="primary", c="n_not_estimable"))
    mac("AppPMinHalves", sci(row["p_min"]), s.format(a="primary", c="p_min"))
    mac("AppBHFirst", sci(row["bh_first_threshold"]), s.format(a="primary", c="bh_first_threshold (q / n_pairs)"))
    row = one(ca, method="M8", pair_set="e2", window=LAM, analysis="primary")
    mac("AppPMinHalvesS", sci(row["p_min"]), "app_leadlag_calls.csv, row method=M8, pair_set=e2, window=0.1, "
        "analysis=primary, column p_min")
    out["calls"] = ca

    # placebos
    pl_ = read(T, "app_leadlag_placebo.csv")
    out["placebo"] = pl_
    out["draws"] = read(T, "app_leadlag_placebo_m10_draws.csv")
    s = "app_leadlag_placebo.csv, row placebo={p}, draw_set={ds}, method={m}, test={t}{w}, column {c}"
    for m, t, tag in (("M1", "tf_leads", "Legacy"), ("M3", "two_sided", "Shuffle"), ("M7", "theta_expected", "Halves"),
                      ("M7", "theta_zero", "HalvesZero"), ("M13", "tf_leads", "Leap")):
        kw = dict(placebo="two_group", draw_set="stored", method=m, test=t)
        if m != "M1":
            kw["window"] = LAM
        row = one(pl_, **kw)
        w = f", window={LAM}" if m != "M1" else ""
        mac(f"AppTwoGroup{tag}", pct(row["rate"]), s.format(p="two_group", ds="stored", m=m, t=t, w=w, c="rate"))
        if t != "theta_zero":
            mac(f"AppTwoGroup{tag}Lo", pct_nc(row["lo"]), s.format(p="two_group", ds="stored", m=m, t=t, w=w, c="lo"))
            mac(f"AppTwoGroup{tag}Hi", pct_nc(row["hi"]), s.format(p="two_group", ds="stored", m=m, t=t, w=w, c="hi"))
            mac(f"AppTwoGroup{tag}Label", str(row["label"]),
                s.format(p="two_group", ds="stored", m=m, t=t, w=w, c="label (Bradley rule)"))
        if m == "M13":
            mac("AppTwoGroupLeapDraws", cnt(row["n_draws"]), s.format(p="two_group", ds="stored", m=m, t=t, w=w,
                                                                       c="n_draws"))
    row = one(pl_, placebo="two_group", draw_set="stored", method="M1", test="tf_leads")
    mac("AppTwoGroupDraws", cnt(row["n_draws"]), s.format(p="two_group", ds="stored", m="M1", t="tf_leads", w="",
                                                          c="n_draws"))
    row = one(pl_, placebo="two_group", draw_set="stored", method="M7", test="theta_expected", window=LAM)
    mac("AppTwoGroupThetaExpected", dec(row["mean_abs_theta_expected"], 3),
        s.format(p="two_group", ds="stored", m="M7", t="theta_expected", w=f", window={LAM}",
                 c="mean_abs_theta_expected"))
    m10s = one(pl_, placebo="two_group", draw_set="stored", method="M10", test="two_sided", window=LAM)
    mac("AppTwoGroupGlobalRej", cnt(m10s["n_events"]), s.format(p="two_group", ds="stored", m="M10", t="two_sided",
                                                                w=f", window={LAM}", c="n_events"))
    try:
        m10a = one(pl_, placebo="two_group", draw_set="all", method="M10", test="two_sided", window=LAM)
    except LookupError:
        m10a = m10s
    ds = "all" if m10a is not m10s else "stored"
    mac("AppTwoGroupGlobalAllRej", cnt(m10a["n_events"]), s.format(p="two_group", ds=ds, m="M10", t="two_sided",
                                                                   w=f", window={LAM}", c="n_events"))
    mac("AppTwoGroupGlobalAllDraws", cnt(m10a["n_draws"]), s.format(p="two_group", ds=ds, m="M10", t="two_sided",
                                                                     w=f", window={LAM}", c="n_draws"))
    mac("AppTwoGroupGlobalAll", pct(m10a["rate"]), s.format(p="two_group", ds=ds, m="M10", t="two_sided",
                                                            w=f", window={LAM}", c="rate"))
    mac("AppTwoGroupGlobalAllLo", pct(m10a["lo"]), s.format(p="two_group", ds=ds, m="M10", t="two_sided",
                                                            w=f", window={LAM}", c="lo"))
    mac("AppTwoGroupGlobalAllHi", pct(m10a["hi"]), s.format(p="two_group", ds=ds, m="M10", t="two_sided",
                                                            w=f", window={LAM}", c="hi"))
    mac("AppTwoGroupGlobalAllLabel", str(m10a["label"]), s.format(p="two_group", ds=ds, m="M10", t="two_sided",
                                                                  w=f", window={LAM}", c="label"))
    mac("AppBCDraws", cnt(int(m10a["n_draws"]) - int(m10s["n_draws"])),
        "app_leadlag_placebo.csv, rows placebo=two_group, method=M10, test=two_sided, window=0.1, column n_draws: "
        "draw_set=all minus draw_set=stored (the draws with Besag-Clifford stopping)")
    for m, t, tag in (("M1", "tf_leads", "Legacy"), ("M3", "two_sided", "Shuffle"), ("M7", "theta_zero", "Halves"),
                      ("M10", "two_sided", "Global")):
        kw = dict(placebo="random_projection", draw_set="stored", method=m, test=t)
        if m != "M1":
            kw["window"] = LAM
        row = one(pl_, **kw)
        w = f", window={LAM}" if m != "M1" else ""
        col = "n_events" if m == "M10" else "rate"
        val = cnt(row[col]) if m == "M10" else pct(row["rate"])
        mac(f"AppProj{tag}", val, s.format(p="random_projection", ds="stored", m=m, t=t, w=w, c=col))
        kw["placebo"] = "library_size"
        row = one(pl_, **kw)
        val = cnt(row[col]) if m == "M10" else pct(row["rate"])
        mac(f"AppLib{tag}", val, s.format(p="library_size", ds="stored", m=m, t=t, w=w, c=col))
    row = one(pl_, placebo="random_projection", draw_set="stored", method="M1", test="tf_leads")
    mac("AppProjDraws", cnt(row["n_draws"]), s.format(p="random_projection", ds="stored", m="M1", t="tf_leads", w="",
                                                      c="n_draws"))

    # the global test
    gt = read(T, "app_leadlag_m10.csv")
    out["m10"] = gt
    s = "app_leadlag_m10.csv, row lineage={l}, analysis={a}, Lambda={w}, column {c}"
    prim = one(gt, lineage="B_plasma", analysis="e2.u", Lambda=LAM)
    for c, tag, k in (("T", "T", 4), ("lo_T", "TLo", 4), ("hi_T", "THi", 4), ("Theta_TF", "ThetaTF", 4),
                      ("lo_Theta_TF", "ThetaTFLo", 4), ("hi_Theta_TF", "ThetaTFHi", 4), ("Theta_decoy", "ThetaDecoy", 4),
                      ("lo_Theta_decoy", "ThetaDecoyLo", 4), ("hi_Theta_decoy", "ThetaDecoyHi", 4)):
        mac(f"AppGlobal{tag}", dec(prim[c], k), s.format(l="B_plasma", a="e2.u", w=LAM, c=c))
    mac("AppGlobalP", pexpr(prim["p_T"]), s.format(l="B_plasma", a="e2.u", w=LAM, c="p_T"))
    mac("AppGlobalPTF", pexpr(prim["p_Theta_TF"]), s.format(l="B_plasma", a="e2.u", w=LAM, c="p_Theta_TF"))
    mac("AppGlobalPDecoy", pexpr(prim["p_Theta_decoy"]), s.format(l="B_plasma", a="e2.u", w=LAM, c="p_Theta_decoy"))
    mac("AppGlobalJ", cnt(prim["J"]), s.format(l="B_plasma", a="e2.u", w=LAM, c="J"))
    mac("AppGlobalB", cnt(prim["B"]), s.format(l="B_plasma", a="e2.u", w=LAM, c="B"))
    holm = prim["p_holm"]
    mac("AppGlobalPHolm", pexpr(holm) if np.isfinite(holm) else "not computed",
        s.format(l="B_plasma", a="e2.u", w=LAM, c="p_holm"))
    for a, w, tag in (("e2.u", 0.05, "WSmall"), ("e2.u", 0.2, "WLarge"), ("e2.u.h0025", LAM, "HSmall"),
                      ("e2.u.h01", LAM, "HLarge"), ("e2_halfrise.u", LAM, "Halfrise"), ("dorothea_ab.u", LAM, "Dorothea"),
                      ("trrust.u", LAM, "Trrust"), ("e2_det005.u", LAM, "DetLow")):
        r = one(gt, lineage="B_plasma", analysis=a, Lambda=w)
        mac(f"AppGlobalT{tag}", dec(r["T"], 4), s.format(l="B_plasma", a=a, w=w, c="T"))
        mac(f"AppGlobalP{tag}", pexpr(r["p_T"]), s.format(l="B_plasma", a=a, w=w, c="p_T"))
        mac(f"AppGlobalTLo{tag}", dec(r["lo_T"], 4), s.format(l="B_plasma", a=a, w=w, c="lo_T"))
        mac(f"AppGlobalTHi{tag}", dec(r["hi_T"], 4), s.format(l="B_plasma", a=a, w=w, c="hi_T"))
        if np.isfinite(r["p_holm"]):
            mac(f"AppGlobalPHolm{tag}", pexpr(r["p_holm"]), s.format(l="B_plasma", a=a, w=w, c="p_holm"))
    mono = gt[(gt["lineage"] == "mono_macro") & (gt["analysis"] == "e2.u") & np.isclose(gt["Lambda"], LAM)]
    if len(mono) == 1:
        mr = mono.iloc[0]
        mac("AppMonoT", dec(mr["T"], 4), s.format(l="mono_macro", a="e2.u", w=LAM, c="T"))
        mac("AppMonoP", pexpr(mr["p_T"]), s.format(l="mono_macro", a="e2.u", w=LAM, c="p_T"))
        mac("AppMonoJ", cnt(mr["J"]), s.format(l="mono_macro", a="e2.u", w=LAM, c="J"))
        mac("AppMonoPHolm", pexpr(mr["p_holm"]), s.format(l="mono_macro", a="e2.u", w=LAM, c="p_holm"))
    rb = read(T, "app_leadlag_robustness.csv")
    mac("AppRobustLabel", str(one(rb, lineage="B_plasma", member="primary")["label"]),
        "app_leadlag_robustness.csv, row lineage=B_plasma, member=primary, column label")
    bal = read(T, "app_leadlag_matching_balance.csv")
    bq = one(bal, lineage="B_plasma", analysis="e2.u", side="targets", variable="q")
    mac("AppBalanceQ", dec(bq["smd"], 2),
        "app_leadlag_matching_balance.csv, row lineage=B_plasma, analysis=e2.u, side=targets, variable=q, column smd")
    bqt = one(bal, lineage="B_plasma", analysis="e2.u", side="tfs", variable="q")
    mac("AppBalanceQTF", dec(bqt["smd"], 2),
        "app_leadlag_matching_balance.csv, row lineage=B_plasma, analysis=e2.u, side=tfs, variable=q, column smd")
    mac("AppBalanceQTargets", dec(bq["mean_units"], 3), "app_leadlag_matching_balance.csv, row lineage=B_plasma, "
        "analysis=e2.u, side=targets, variable=q, column mean_units (mean half-rise position of the targets)")
    mac("AppBalanceQControls", dec(bq["mean_matched"], 3), "app_leadlag_matching_balance.csv, row lineage=B_plasma, "
        "analysis=e2.u, side=targets, variable=q, column mean_matched (mean half-rise position of their controls)")
    if not bq["mean_units"] < bq["mean_matched"]:
        raise ValueError("the text says that the targets rise earlier than their controls")
    bqh = one(bal, lineage="B_plasma", analysis="e2_halfrise.u", side="targets", variable="q")
    mac("AppBalanceQHalfrise", dec(bqh["smd"], 2), "app_leadlag_matching_balance.csv, row lineage=B_plasma, "
        "analysis=e2_halfrise.u, side=targets, variable=q, column smd")
    out["balance"] = bal

    # named pairs
    nm = read(T, "app_leadlag_pairs_named.csv")
    out["named"] = nm
    s = "app_leadlag_pairs_named.csv, row tf={a}, target={b}, column {c}"
    for a, b, tag in (("IRF4", "PRDM1", "IrfPrdm"), ("PRDM1", "XBP1", "PrdmXbp")):
        hit = nm[(nm["tf"] == a) & (nm["target"] == b)]
        if len(hit) == 1:
            h = hit.iloc[0]
            mac(f"AppNamed{tag}", dec(h["theta_p"], 3), s.format(a=a, b=b, c="theta_p"))
            mac(f"AppNamed{tag}Lo", dec(h["lo"], 3), s.format(a=a, b=b, c="lo"))
            mac(f"AppNamed{tag}Hi", dec(h["hi"], 3), s.format(a=a, b=b, c="hi"))
            mac(f"AppNamed{tag}Call", str(h["call"]), s.format(a=a, b=b, c="call"))

    # simulation results quoted next to the real-data results
    s = "sim_leadlag_switch_outcomes.csv, row entry=4, clause=reported, cell_id=H0_late, window={w}, column rate"
    late = outc[(outc["entry"] == 4) & (outc["clause"] == "reported") & (outc["cell_id"] == "H0_late")]
    mac("AppSimLate", pct(float(late[np.isclose(late["window"], LAM)]["rate"].iloc[0])), s.format(w=LAM))
    mac("AppSimLateLarge", pct(float(late[np.isclose(late["window"], 0.2)]["rate"].iloc[0])), s.format(w=0.2))
    lo_late = float(late[np.isclose(late["window"], LAM)]["lower"].iloc[0])
    mac("AppSimLateLo", pct(lo_late), s.format(w=LAM).replace("column rate", "column lower (Clopper-Pearson)"))
    mac("AppSimLateHi", pct(float(late[np.isclose(late["window"], LAM)]["upper"].iloc[0])),
        s.format(w=LAM).replace("column rate", "column upper (Clopper-Pearson)"))
    if not lo_late > 1.5 * ALPHA:
        raise ValueError("the text says the simulated late-gene lower limit exceeds the Bradley upper end")
    h1 = outc[(outc["entry"] == 4) & (outc["clause"] == "reported") & (outc["cell_id"] == "H1_0.02")]
    s1 = "sim_leadlag_switch_outcomes.csv, row entry=4, clause=reported, cell_id=H1_0.02, window={w}, column rate"
    mac("AppSimDelayTwo", f"{float(str(h1['cell_id'].iloc[0]).split('_')[1]):.2f}",
        "sim_leadlag_switch_outcomes.csv, cell_id H1_0.02 (the delay of the cell, the smallest simulated one)")
    mac("AppSimPowerGlobalTwo", pct(float(h1[np.isclose(h1["window"], LAM)]["rate"].iloc[0])), s1.format(w=LAM))
    mac("AppSimPowerGlobalTwoLarge", pct(float(h1[np.isclose(h1["window"], 0.2)]["rate"].iloc[0])), s1.format(w=0.2))
    sm = read(T, "sim_leadlag_m10.csv")
    s2 = ("sim_leadlag_m10.csv, row cell=H0_late, mode=gene-split, method=M10, Lambda=0.1, quantity={q}, column value "
          "(mean over datasets)")
    for q, tag in (("mean_Theta_TF", "ThetaTF"), ("mean_Theta_decoy", "ThetaDecoy")):
        row = one(sm, cell="H0_late", mode="gene-split", method="M10", Lambda=LAM, quantity=q)
        mac(f"AppSimLate{tag}", dec(row["value"], 3), s2.format(q=q))
    nul = outc[(outc["entry"] == 4) & (outc["clause"] == "reported") & (outc["cell_id"] == "H0_null")]
    mac("AppSimNull", pct(float(nul[np.isclose(nul["window"], LAM)]["rate"].iloc[0])),
        "sim_leadlag_switch_outcomes.csv, row entry=4, clause=reported, cell_id=H0_null, window=0.1, column rate")
    mm = read(T, "sim_leadlag_mimic.csv")
    kw = dict(design="fullmimic_B_plasma", mode="gene-split", method="M7", halves="donor", reference="kish",
              pair_set="screened", kind="power", Lambda=LAM, h=0.05, profile="pulse")
    sub = mm
    for k, v in kw.items():
        sub = sub[np.isclose(pd.to_numeric(sub[k]), v)] if isinstance(v, float) else sub[sub[k] == v]
    sub = sub[sub["mechanism"].isin(["M_del002", "M_del005", "M_del010"])]   # fixed delays, as on the true-time side
    if len(sub) != 3:
        raise LookupError(f"{len(sub)} full-size power rows")
    src = "sim_leadlag_mimic.csv, rows " + filt(kw) + ", mechanism in {M_del002, M_del005, M_del010}, column rate"
    mac("AppSimPowerLo", pct(sub["rate"].min()), src + " (minimum)")
    mac("AppSimPowerHi", pct(sub["rate"].max()), src + " (maximum)")
    src_n = "sim_leadlag_mimic.csv, rows " + filt(kw) + ", mechanism in {M_del002, M_del005, M_del010}, column "
    mac("AppSimPowerTestsLo", cnt(sub["n_tests"].min()), src_n + "n_tests (minimum)")
    mac("AppSimPowerTestsHi", cnt(sub["n_tests"].max()), src_n + "n_tests (maximum)")
    if sub["R"].nunique() != 1:
        raise ValueError("the full-size power rows differ in their number of datasets")
    mac("AppSimPowerR", cnt(sub["R"].iloc[0]), src_n + "R (datasets per delay)")
    kw2 = dict(kw, design="mimic_B_plasma", mode="oracle")
    sub2 = mm
    for k, v in kw2.items():
        sub2 = sub2[np.isclose(pd.to_numeric(sub2[k]), v)] if isinstance(v, float) else sub2[sub2[k] == v]
    sub2 = sub2[sub2["mechanism"].isin(["M_del002", "M_del005", "M_del010"])]
    src2 = "sim_leadlag_mimic.csv, rows " + filt(kw2) + ", mechanism in {M_del002, M_del005, M_del010}, column rate"
    mac("AppSimPowerTrueLo", pct(sub2["rate"].min()), src2 + " (minimum)")
    mac("AppSimPowerTrueHi", pct(sub2["rate"].max()), src2 + " (maximum)")
    if sub2["R"].nunique() != 1:
        raise ValueError("the true-time power rows differ in their number of datasets")
    mac("AppSimPowerTrueR", cnt(sub2["R"].iloc[0]), src2.replace("column rate", "column R (datasets per delay)"))
    return out


def write_numbers(path: Path) -> None:
    lines = ["% Numbers of the real-data example (lead-lag along the B cell to plasma cell lineage).",
             "% Written by paper/sagmb/assets/app.py from data/sagmb/tables; do not edit by hand.", ""]
    for name, value, source in MACROS:
        lines.append(f"% {source}")
        lines.append(rf"\newcommand{{\{name}}}{{{value}}}")
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------------

PROV = "% Generated by paper/sagmb/assets/app.py from data/sagmb/tables/{src}; do not edit by hand."


def write_table(out: Path, name: str, src: str, body: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.tex").write_text(PROV.format(src=src) + "\n" + "\n".join(body) + "\n")


def _rate_cell(df, **kw) -> str:
    try:
        r = one(df, **kw)
    except LookupError:
        return "--"
    return pct(r["rate"]) if np.isfinite(r["rate"]) else "--"


def table_main(fr: dict, out: Path) -> None:
    mt, plc = fr["methods"], fr["placebo"]
    body = [r"\begin{table}[tbp]", r"\centering", r"\footnotesize",
            r"\caption{Naive and calibrated procedures on the same curated pairs of the B cell to plasma cell lineage "
            rf"(\AppPairs{{}} CollecTRI pairs that pass the evaluability screen; $\theta_S$ for the \AppTestedHalvesS{{}} "
            r"pairs with a landmark factor) at the lag window $\AppWindow$. "
            r"Real ordering: percentage of pairs with an unadjusted $p\le\AppAlphaLevel$ (for the cell bootstrap, an "
            r"interval that excludes zero) and the number of pairs called at false-discovery rate $\AppQ$ "
            r"(Benjamini--Hochberg within the lineage; for the legacy pipeline and the LEAP-style statistic the "
            r"one-sided test that the factor leads; for the circular shift and the zero-cross-phase surrogate the "
            r"two-sided test, whose calls include both signs). "
            r"Placebo orderings: the same per-pair percentage along orderings without lead-lag structure, pooled over "
            rf"the \AppTwoGroupDraws{{}} stored two-group orderings (B cells first, plasma cells after, each group in "
            rf"random order; for the LEAP-style statistic the first \AppTwoGroupLeapDraws{{}}) and the "
            rf"\AppProjDraws{{}} random-projection orderings. "
            r"On the two-group orderings the donor half-samples test the expected value of $\theta_P$ under the "
            r"placebo; every other procedure tests zero. "
            r"--: not computed.}",
            r"\label{tab:app-naive-calibrated}",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
            r" & \multicolumn{2}{c}{Real ordering} & \multicolumn{2}{c}{Placebo orderings (\%)} \\",
            r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
            r"Procedure & $p\le\AppAlphaLevel$ (\%) & Calls at FDR & Two-group & Random projection \\", r"\midrule",
            r"\multicolumn{5}{@{}l}{\emph{Naive}} \\"]
    test = {"M1": "tf_leads", "M13": "tf_leads", "M3": "two_sided"}
    for m in NAIVE + CALIB:
        if m == "M7":
            body.append(r"\multicolumn{5}{@{}l}{\emph{Calibrated}} \\")
        kw = dict(method=m, side="one-sided") if m == "M1" else dict(method=m, window=LAM)
        row = one(mt, **kw)
        calls = "--" if not np.isfinite(row["n_bh"]) else cnt(row["n_bh"])
        if m in CALIB:
            calls = rf"{cnt(row['n_bh'])} ({cnt(row['n_bh_lead'])}/{cnt(row['n_bh_lag'])})"
        if m == "M1":
            tg = _rate_cell(plc, placebo="two_group", draw_set="stored", method="M1", test="tf_leads")
            pr = _rate_cell(plc, placebo="random_projection", draw_set="stored", method="M1", test="tf_leads")
        elif m == "M7":
            tg = _rate_cell(plc, placebo="two_group", draw_set="stored", method="M7", test="theta_expected", window=LAM)
            pr = _rate_cell(plc, placebo="random_projection", draw_set="stored", method="M7", test="theta_zero",
                            window=LAM)
        elif m in test:
            tg = _rate_cell(plc, placebo="two_group", draw_set="stored", method=m, test=test[m], window=LAM)
            pr = _rate_cell(plc, placebo="random_projection", draw_set="stored", method=m, test=test[m], window=LAM)
        else:
            tg = pr = "--"
        body.append(f"{METHOD_NAME[m]} & {pct(row['rate05'])} & {calls} & {tg} & {pr}" + r" \\")
    body += [r"\bottomrule", r"\end{tabular}",
             r"\par\smallskip\parbox{\linewidth}{\footnotesize Calls of the donor half-samples: total (positive / "
             r"negative estimates); a call states that the asymmetry is not zero.}",
             r"\end{table}"]
    write_table(out, "tab_app_naive_calibrated", "app_leadlag_methods.csv and app_leadlag_placebo.csv", body)


def table_pairsets(fr: dict, out: Path) -> None:
    ps = fr["pair_sets"]
    ps = ps[ps["lineage"] == "B_plasma"]
    sets = (("e2", "CollecTRI"), ("e2_det005", r"\shortstack{CollecTRI,\\detection $\AppDetectionLow$}"),
            ("dorothea_ab", r"\shortstack{DoRothEA\\A/B}"), ("trrust", r"\shortstack{TRRUST\\v2}"))
    steps = (("mapped", "mapped to genes of the data"), ("TF a Lambert TF", "factor a listed transcription factor"),
             ("outside excluded classes", "no mitochondrial, ribosomal or hemoglobin gene"),
             ("lineage detection", "both genes detected in the lineage"),
             ("fails R2_t only", r"\quad of these, a gene with low $R^2_t$"),
             ("screened (evaluable)", "evaluable (both genes pass the screen)"))
    body = [r"\begin{table}[tbp]", r"\centering", r"\footnotesize",
            r"\caption{Pair sets of the real-data example: CollecTRI (primary), the same at the detection threshold "
            r"$\AppDetectionLow$, and the two reference sensitivities. Pairs after each step of the construction, and "
            r"the factors and targets of the evaluable pairs; the evaluability screen requires detection in at least "
            rf"the threshold share of the lineage's cells and a temporal $R^2_t\ge\AppRtwoMin$. The example does not "
            rf"apply the dataset's gene universe. After the detection step the committed design count of the primary "
            rf"set is \AppPairsDesign{{}} pairs, \AppPairsDesignDiff{{}} more than the rebuilt set; the rebuilt set "
            rf"at detection $\AppDetectionLow$ has \AppPairsDesignDiffDetLow{{}} pairs more than its design count, and "
            rf"the rebuilt primary set of the monocyte to macrophage lineage \AppPairsDesignDiffMono{{}} more.}}",
            r"\label{tab:tabS_app_pairsets}", r"\setlength{\tabcolsep}{5pt}",
            r"\begin{tabular}{@{}l" + "r" * len(sets) + "@{}}", r"\toprule",
            "Step & " + " & ".join(n for _, n in sets) + r" \\", r"\midrule"]
    last = []
    for key, label in steps:
        cells = []
        for k, _ in sets:
            r = ps[(ps["pair_set"] == k) & (ps["step"] == key)]
            cells.append("--" if r.empty else cnt(r["n_pairs"].iloc[0]))
            if key == "screened (evaluable)":
                last.append("--" if r.empty else f"{cnt(r['n_tfs'].iloc[0])} / {cnt(r['n_targets'].iloc[0])}")
        body.append(f"{label} & " + " & ".join(cells) + r" \\")
    body.append("factors / targets of the evaluable pairs & " + " & ".join(last) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_table(out, "tabS_app_pairsets", "app_leadlag_pair_sets.csv", body)


def table_m10(fr: dict, out: Path) -> None:
    gt = fr["m10"]
    rows = (("B_plasma", "e2.u", LAM, "Primary: CollecTRI, $h=0.05$"),
            ("B_plasma", "e2.u", 0.05, r"Lag window $0.05$"), ("B_plasma", "e2.u", 0.2, r"Lag window $0.20$"),
            ("B_plasma", "e2.u.h0025", LAM, r"Bandwidth $0.025$"), ("B_plasma", "e2.u.h01", LAM, r"Bandwidth $0.10$"),
            ("B_plasma", "e2_halfrise.u", LAM, "Controls also matched on half-rise"),
            ("B_plasma", "e2_det005.u", LAM, r"Detection $0.05$"), ("B_plasma", "dorothea_ab.u", LAM, "DoRothEA A/B"),
            ("B_plasma", "trrust.u", LAM, "TRRUST v2"), ("mono_macro", "e2.u", LAM, "Monocyte to macrophage"))
    body = [r"\begin{table}[tbp]", r"\centering", r"\footnotesize",
            r"\caption{The matched global test along the B cell to plasma cell lineage: $T$ with its \LeadConfPct\% "
            r"pigeonhole interval (percentile interval of \AppGlobalBBoot{} bootstrap draws that resample factors and "
            r"targets), the two-sided permutation $p$-value ($\AppGlobalB$ permutations; in parentheses the "
            r"Holm-adjusted $p$ over the two lineages, recomputed within each variant of the window and the "
            r"bandwidth), the number of pairs $J$, and the descriptive parts $\Theta_{\mathrm{TF}}$ (factors) and "
            r"$\Theta_{\mathrm{decoy}}$ (decoys), $T=\Theta_{\mathrm{TF}}-\Theta_{\mathrm{decoy}}$. Rows below the "
            r"first are the robustness variants (window, bandwidth) and the sensitivities (half-rise matching, "
            r"detection screen, references); the last row is the second lineage, computed for the Holm family only. "
            r"The interval and the test refer to different reference distributions (the test permutes each target "
            r"with its controls, the interval resamples the genes), so an interval can contain zero while "
            r"$p\le\AppAlphaLevel$, as at the bandwidth \AppBandwidthSmall. In the simulation the test rejects in "
            r"\AppSimLate\% of datasets whose targets were late genes at the window \AppWindow{} and in "
            r"\AppSimLateLarge\% at \AppWindowLarge.}",
            r"\label{tab:tabS_app_m10}", r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
            r"Analysis & $J$ & $T$ & \LeadConfPct\% interval & $p$ (Holm) & $\Theta_{\mathrm{TF}}$ & "
            r"$\Theta_{\mathrm{decoy}}$ \\",
            r"\midrule"]
    for lin, a, w, label in rows:
        r = gt[(gt["lineage"] == lin) & (gt["analysis"] == a) & np.isclose(gt["Lambda"], w)]
        if r.empty:
            continue
        r = r.iloc[0]
        p = pval(r["p_T"]) + (rf" ({pval(r['p_holm'])})" if np.isfinite(r["p_holm"]) else "")
        ci = (f"[{dec(r['lo_T'], 4)}, {dec(r['hi_T'], 4)}]" if np.isfinite(r.get("lo_T", np.nan)) else "--")
        body.append(f"{label} & {cnt(r['J'])} & {dec(r['T'], 4)} & {ci} & {p} & {dec(r['Theta_TF'], 4)} & "
                    f"{dec(r['Theta_decoy'], 4)}" + r" \\")
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_table(out, "tabS_app_m10", "app_leadlag_m10.csv", body)


def table_placebo(fr: dict, out: Path) -> None:
    plc = fr["placebo"]
    items = (("M1", "tf_leads", None, "Legacy pipeline, `factor leads'"), ("M1", "two_sided", None, "Legacy, two-sided"),
             ("M13", "tf_leads", LAM, "LEAP-style statistic"), ("M3", "two_sided", LAM, "Cell-level shuffle"),
             ("M7", "theta_expected", LAM, r"Half-samples, $\theta_P=\theta_{\mathrm{exp}}$"),
             ("M7", "theta_zero", LAM, r"Half-samples, $\theta_P=0$"), ("M10", "two_sided", LAM, "Global test"))
    kinds = (("two_group", "Two-group"), ("random_projection", "Random projection"), ("library_size", "Library size"))
    body = [r"\begin{table}[tbp]", r"\centering", r"\footnotesize",
            r"\caption{Rejections at the nominal \AppAlpha\% level along the placebo orderings of the B cell to plasma "
            r"cell lineage (window \AppWindow): per-pair percentages pooled over the stored orderings (the LEAP-style "
            r"statistic on the first \AppTwoGroupLeapDraws{} of the \AppTwoGroupDraws{} two-group orderings only), "
            r"with the Korn--Graubard \LeadConfPct\% interval (draw as the cluster, degrees-of-freedom correction) and "
            r"the Bradley label on the two-group orderings, where the null of no lead-lag holds by construction; for "
            r"the global test, rejections out of the orderings (Clopper--Pearson). The stored orderings use "
            r"$B=\AppGlobalB$ permutations for the global test; the \AppBCDraws{} further two-group orderings of the "
            r"last row use Besag--Clifford sequential stopping ($h=\AppBCh$, at most \AppBCBmax{} permutations), a "
            r"departure from the plan (Section~\ref{sec:S-app}). The random-projection and library-size rates are "
            r"call rates along orderings without temporal meaning, not sizes: these orderings correlate with the "
            rf"pseudotime (median $|\rho|$ \AppProjRho{{}} and \AppLibRho{{}}). --: not computed.}}",
            r"\label{tab:tabS_app_placebo}", r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
            "Procedure & " + " & ".join(n for _, n in kinds) + r" & Two-group label \\", r"\midrule"]
    for m, t, w, label in items:
        cells, lab = [], ""
        for k, _ in kinds:
            kw = dict(placebo=k, draw_set="stored", method=m, test=t)
            if w is not None:
                kw["window"] = w
            try:
                r = one(plc, **kw)
            except LookupError:
                cells.append("--")
                continue
            if m == "M10":
                cells.append(f"{cnt(r['n_events'])} of {cnt(r['n_draws'])}")
            elif k == "two_group" and np.isfinite(r["lo"]):
                cells.append(f"{pct(r['rate'])} [{pct(r['lo'])}, {pct(r['hi'])}]")
            else:
                cells.append(pct(r["rate"]))
            if k == "two_group":
                lab = str(r["label"]) if isinstance(r["label"], str) else ""
        body.append(f"{label} & " + " & ".join(cells) + f" & {lab}" + r" \\")
    try:
        r = one(plc, placebo="two_group", draw_set="all", method="M10", test="two_sided", window=LAM)
        body.append(rf"Global test, all two-group draws & {cnt(r['n_events'])} of {cnt(r['n_draws'])} "
                    rf"[{pct(r['lo'])}, {pct(r['hi'])}\%] & & & {r['label']} \\")
    except LookupError:
        pass
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_table(out, "tabS_app_placebo", "app_leadlag_placebo.csv", body)


def table_named(fr: dict, out: Path) -> None:
    nm = fr["named"]
    nm = nm[nm["named"].astype(str) == "True"]
    any_landmark = bool(nm["landmark"].astype(str).eq("True").any())
    body = [r"\begin{table}[tbp]", r"\centering", r"\footnotesize",
            r"\caption{Curated pairs among the transcription factors of the plasma-cell program that are evaluable "
            r"in the lineage: $\theta_P$ with its donor half-sample \LeadConfPct\% interval and $p$-value at the window "
            r"\AppWindow, the Benjamini--Hochberg label (lead, lag or undetermined; a label other than undetermined "
            r"states that the asymmetry is not zero; every pair of the lineage is undetermined, because no pair was "
            r"called), whether both curves are of monotone class (a delay is then not identified), and the peak "
            r"lag." + (" No factor of these pairs has a landmark curve, so none has "
                                                 r"$\theta_S$.}" if not any_landmark else "}"),
            r"\label{tab:tabS_app_named}", r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{@{}llrrrllr@{}}", r"\toprule",
            r"Factor & Target & $\theta_P$ & \LeadConfPct\% interval & $p$ & Label & Both monotone & Peak lag \\",
            r"\midrule"]
    for _, r in nm.iterrows():
        mono = "yes" if str(r.get("both_monotone", "")) == "True" else "no"
        body.append(f"{r['tf']} & {r['target']} & {dec(r['theta_p'], 3)} & [{dec(r['lo'], 3)}, {dec(r['hi'], 3)}] & "
                    f"{pval(r['p'])} & {r['call']} & {mono} & {dec(r['peak_lag'], 2)}" + r" \\")
    if nm.empty:
        body.append(r"\multicolumn{8}{@{}l}{none of these pairs is evaluable} \\")
    body += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_table(out, "tabS_app_named", "app_leadlag_pairs_named.csv", body)


# ---------------------------------------------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------------------------------------------


def figure(fr: dict, out: Path) -> None:
    """A: per-pair rejection percentages of every procedure on the real ordering and on the two placebo families;
    B: T of the global test with its pigeonhole interval, primary and variants, next to the T of the two-group
    placebo orderings."""
    mt, plc, gt = fr["methods"], fr["placebo"], fr["m10"]
    fig = S.new_figure(S.FULL_W_CM, 7.6)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0])
    ax = fig.add_subplot(gs[0, 0])
    order = NAIVE + CALIB
    x = np.arange(len(order))
    real, tg, pr = [], [], []
    test = {"M1": "tf_leads", "M13": "tf_leads", "M3": "two_sided"}
    for m in order:
        kw = dict(method=m, side="one-sided") if m == "M1" else dict(method=m, window=LAM)
        real.append(100 * one(mt, **kw)["rate05"])

        def get(kind, t, w):
            try:
                k2 = dict(placebo=kind, draw_set="stored", method=m, test=t)
                if w is not None:
                    k2["window"] = w
                return 100 * one(plc, **k2)["rate"]
            except LookupError:
                return np.nan
        if m == "M1":
            tg.append(get("two_group", "tf_leads", None))
            pr.append(get("random_projection", "tf_leads", None))
        elif m == "M7":
            tg.append(get("two_group", "theta_expected", LAM))
            pr.append(get("random_projection", "theta_zero", LAM))
        elif m in test:
            tg.append(get("two_group", test[m], LAM))
            pr.append(get("random_projection", test[m], LAM))
        else:
            tg.append(np.nan)
            pr.append(np.nan)
    st0, st1, st2 = S.series(0), S.series(1), S.series(2)
    ax.plot(x - 0.18, real, linestyle="none", marker=st0["marker"], color=st0["color"], markersize=4.5,
            label="real pseudotime")
    ax.plot(x, tg, linestyle="none", marker=st1["marker"], color=st1["color"], markersize=4.0, markerfacecolor="white",
            label="two-group placebo")
    ax.plot(x + 0.18, pr, linestyle="none", marker=st2["marker"], color=st2["color"], markersize=4.0,
            label="random-projection placebo")
    ax.axhline(100 * ALPHA, **S.REFERENCE)
    ax.axvline(len(NAIVE) - 0.5, color="#000000", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([FIG_SHORT[m] for m in order], fontsize=7.5)
    ax.set_ylabel(rf"pairs with $p\leq{ALPHA:.2f}$ (%)")
    ax.set_ylim(-3, 103)
    ax.text(len(NAIVE) / 2 - 0.5, 101, "naive", ha="center", va="bottom", fontsize=8)
    ax.text(len(NAIVE) + 0.5, 101, "calibrated", ha="center", va="bottom", fontsize=8)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.99), fontsize=7.5, handletextpad=0.3, borderaxespad=0.2)
    S.panel_label(ax, "a", dx=-0.1, dy=1.03)

    ax2 = fig.add_subplot(gs[0, 1])
    rows = (("e2.u", LAM, "primary"), ("e2.u", 0.05, r"$\Lambda=0.05$"), ("e2.u", 0.2, r"$\Lambda=0.20$"),
            ("e2.u.h0025", LAM, r"$h=0.025$"), ("e2.u.h01", LAM, r"$h=0.10$"),
            ("e2_halfrise.u", LAM, "half-rise\nmatched"), ("dorothea_ab.u", LAM, "DoRothEA"), ("trrust.u", LAM, "TRRUST"))
    ys = np.arange(len(rows))[::-1] + 1.0
    for y, (a, w, _) in zip(ys, rows):
        r = gt[(gt["lineage"] == "B_plasma") & (gt["analysis"] == a) & np.isclose(gt["Lambda"], w)].iloc[0]
        ax2.plot([r["lo_T"], r["hi_T"]], [y, y], color=st0["color"], linewidth=1.0, linestyle="-", marker="")
        ax2.plot([r["T"]], [y], linestyle="none", marker=st0["marker"], color=st0["color"], markersize=4,
                 markerfacecolor=st0["color"] if r["p_T"] <= ALPHA else "white")
    dr = fr["draws"]
    dr = dr[(dr["placebo"] == "two_group") & np.isclose(dr["window"], LAM)]["T"].to_numpy(float)
    dr = dr[np.isfinite(dr)]
    if dr.size:
        jy = np.array(S.jitter(dr.size, 0.5))
        ax2.plot(dr, 0.0 + jy, linestyle="none", marker=".", color=st1["color"], markersize=1.5)
    ax2.axvline(0, **S.REFERENCE)
    ax2.set_yticks(np.r_[ys, 0.0])
    ax2.set_yticklabels([lab for _, _, lab in rows] + [f"two-group\nplacebos ({dr.size})"], fontsize=7.5)
    ax2.set_xlabel(r"global test statistic $T$")
    S.panel_label(ax2, "b", dx=-0.35, dy=1.03)
    out.mkdir(parents=True, exist_ok=True)
    probs = S.greyscale_problems(fig)
    if probs:
        raise ValueError("; ".join(probs))
    with S.opaque(fig):
        fig.savefig(out / "fig_app_leadlag.pdf")
        fig.savefig(out / "fig_app_leadlag.png", dpi=300)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=Path, default=TABLES)
    ap.add_argument("--out", type=Path, default=PAPER)
    a = ap.parse_args(argv)
    fr = numbers(a.tables)
    write_numbers(a.out / "numbers_app.tex")
    table_main(fr, a.out / "tables")
    table_pairsets(fr, a.out / "tables")
    table_m10(fr, a.out / "tables")
    table_placebo(fr, a.out / "tables")
    table_named(fr, a.out / "tables")
    figure(fr, a.out / "figures")
    print(f"wrote numbers_app.tex ({len(MACROS)} macros), the figure and 5 tables under {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
