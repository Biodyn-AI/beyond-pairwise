"""Tests of the C2 summary tables and switch tables (``sagmb.sim.leadlag.tables``).

The records are written by hand in the three layouts (core and one-factor; mimic; global test) and stored with
``store.Store`` under ``tmp_path``: a handful of replicates per design, several parts per store, sparse columns,
failed blocks, a pair that is not estimable and a dataset without a full-data run.  Every table value that a test
reads is computed again from those frames with plain pandas, numpy and scipy: Clopper-Pearson limits from the Beta
quantiles, the Korn-Graubard interval from ``intervals.korn_graubard``, a dataset bootstrap from an explicit loop
over the stream of the cell.  The counts of the switch tables are formed in other terms than the module's (a
failed run from the status of its ``dataset`` row and the pair layout, a test from ``truth_defined``).  A second
store of mimic_B_plasma holds a failed gene-split run among the first 100 datasets and decided pool pairs without
a truth.  The last two tests pass the rows of the replicate modules themselves through the tables: two tiny
datasets (made-up inputs) of the core, of mimic_B_plasma and of one cell of the global test.
"""
from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sagmb import common
from sagmb.sim import intervals, summary
from sagmb.sim.leadlag import design as dsg
from sagmb.sim.leadlag import dgp, inputs, m10design
from sagmb.sim.leadlag import replicate_core as rc
from sagmb.sim.leadlag import replicate_m10 as r10
from sagmb.sim.leadlag import replicate_mimic as rmm
from sagmb.sim.leadlag import rules
from sagmb.sim.leadlag import tables as T
from sagmb.sim.store import Store

W = (0.05, 0.1, 0.2)
ORACLE, SPLIT, INSAMPLE, PLACEBO = dsg.ORACLE, dsg.GENE_SPLIT, dsg.IN_SAMPLE, dsg.TWO_GROUP
CORE_PAIRS = (("M_ident", "sigmoid"), ("M_ident", "sigmoid"), ("M_ident", "pulse"), ("M_ident", "pulse"),
              ("M_unrel", "sigmoid"), ("M_unrel", "pulse"), ("M_del005", "sigmoid"), ("M_flat", ""))
MIMIC_PAIRS = (("M_ident", "sigmoid"), ("M_ident", "pulse"), ("M_aff", "sigmoid"), ("M_aff", "pulse"),
               ("M_hill02", "pulse"), ("M_hill08", "sigmoid"), ("M_del005", "pulse"), ("M_flat", ""))
MIMIC_REPS = (0, 1, 2, 100, 101)        # three datasets of the first-100 rule and two after it
NO_RUN = 101                            # the gene-split run of this dataset failed
NULL_P = (0.01, 0.025, 0.03, 0.05, 0.2, 0.9)       # M10 p-values of H0_null, gene-split, window 0.1


def flag(product: float):
    """A sign-error flag: 1 for a negative product, 0 for a positive one, missing at 0."""
    return None if product == 0 or not math.isfinite(product) else int(product < 0)


# ----------------------------------------------------------------------------
# Records in the core layout
# ----------------------------------------------------------------------------


def core_frame(rows: list[dict]) -> pd.DataFrame:
    """Rows as the replicate module types them: the 70 columns, text '', integers -1 (B: 0), floats NaN, flags
    and decisions as nullable Int8."""
    df = pd.DataFrame(rows)
    out = {}
    for name in rc.COLUMNS:
        col = df[name] if name in df.columns else pd.Series([None] * len(df))
        if name == "replicate":
            out[name] = col.astype(np.int64)
        elif name in rc.TEXT + ("method", "unit", "status"):
            out[name] = col.astype(object).where(col.notna(), "")
        elif name in rc.INTEGERS:
            out[name] = col.astype(float).fillna(0 if name == "B" else -1).astype(np.int64)
        elif name in rc.FLAGS + ("decision",):
            out[name] = pd.array(col.astype(float).to_numpy(), dtype="Int8")
        else:
            out[name] = col.astype(float)
    return pd.DataFrame(out, columns=list(rc.COLUMNS))


def core_rows(design: str, reps, modes, libraries=("lib_nondom",), seed: int = 1, sizes: int = 1) -> list[dict]:
    g = np.random.default_rng(seed)
    rows: list[dict] = []

    def add(base, method, quantity, window=math.nan, bandwidth=0.05, side=rc.TWO_SIDED, status=rc.DECIDED, **values):
        unit = rc.unit(base["mode"], base["library"], base["pair"], quantity, window, bandwidth, side)
        if values.get("variant"):
            unit += ".v"
        rows.append({**base, "method": method, "quantity": quantity, "window": window, "bandwidth": bandwidth,
                     "side": side, "status": status, "unit": unit, **values})

    for r in reps:
        for mode in modes:
            for lib in libraries:
                for name, value in (("auc", 0.8 + 0.01 * r), ("gap_flag", float(r % 2)),
                                    ("cramers_v_donor", math.nan if r == 1 else 0.25)):
                    rows.append({"replicate": r, "method": rc.DIAGNOSTICS, "unit": f"{mode}.{lib}.{name}",
                                 "status": rc.DECIDED if math.isfinite(value) else rc.NOT_FINITE, "design": design,
                                 "mode": mode, "library": lib, "quantity": name, "estimate": value})
                rows.append({"replicate": r, "method": rc.TIMING, "unit": f"{mode}.{lib}.M3", "status": rc.DECIDED,
                             "design": design, "mode": mode, "library": lib, "quantity": "M3",
                             "seconds": 1.5 + r + len(mode)})
                for i, (mech, prof) in enumerate(CORE_PAIRS):
                    flat = mech == dsg.FLAT
                    screened = int(i == 0 or g.random() < 0.7)
                    base = {"replicate": r, "design": design, "mode": mode, "library": lib, "mechanism": mech,
                            "profile": prof, "cell": dsg.cell_id(mech, prof), "pair": i, "screened": screened,
                            "primary_set": int(screened or flat), "landmark": int(prof == "pulse"),
                            "both_monotone": int(i % 2 == 0), "both_monotone_true": int(prof != "pulse"),
                            "rates_are_sizes": int(flat) * sizes}
                    tested = mode != INSAMPLE
                    failed = (r, mode) == (2, SPLIT)            # the M3 block of this dataset and mode failed
                    for lam in W:
                        a = 0.0 if flat else float(np.round(g.normal(0.1, 0.05), 4))
                        s_true = math.nan if flat else float(g.choice([-1.0, 1.0]))
                        s_hat = float(g.choice([-1.0, 1.0])) if flat or g.random() < 0.3 else s_true
                        truth, oriented = (0.0, 0.0) if flat else (s_true * a, s_hat * a)
                        est = oriented + float(np.round(g.normal(0.0, 0.08), 4))
                        tr = {"a_star": a, "s_true": s_true, "s_hat": s_hat, "truth": truth,
                              "truth_oriented": oriented, "truth_sec": truth - 0.01, "truth_defined": 1,
                              "s_differs": None if flat else int(s_hat != s_true)}
                        sign = {"sign_error": flag(est * truth), "sign_error_oriented": flag(est * oriented)}
                        add(base, rc.ESTIMATE, rc.THETA_P, lam, side="", estimate=est, reported=1, **tr, **sign)
                        lag = float(np.round(g.integers(-5, 6) * 0.01, 2))
                        add(base, rc.ESTIMATE, rc.PEAK_LAG, lam, side="", estimate=lag, reported=1,
                            truth=0.0 if flat else 0.02, truth_oriented=0.0 if flat else 0.02,
                            truth_sec=0.0 if flat else 0.01, truth_defined=0 if flat else 1,
                            s_differs=tr["s_differs"])
                        ts = {**tr, "truth": truth / 2, "truth_oriented": oriented / 2, "truth_sec": truth / 2}
                        add(base, rc.ESTIMATE, rc.THETA_S, lam, side="", estimate=est / 2 + 0.01,
                            reported=base["landmark"], **ts)
                        if not tested:
                            continue
                        p = float(np.round(g.random() * 0.2, 3))
                        if mech == "M_unrel" and mode == ORACLE:    # a profile-dependent rate: 1 against 0
                            p = 0.01 if prof == "sigmoid" else 0.5
                        if failed:
                            add(base, "M3", rc.THETA_P, lam, status="failed: LinAlgError", reported=1, **tr)
                        else:
                            add(base, "M3", rc.THETA_P, lam, estimate=est, p_value=p, decision=int(p <= 0.05),
                                reported=1, **tr, **sign)
                        lower, upper = est - 0.1, est + 0.1
                        add(base, "M6", rc.THETA_P, lam, estimate=est, lower=lower, upper=upper,
                            decision=int(not lower <= 0 <= upper), covers=int(lower <= oriented <= upper),
                            reported=1, **tr, **sign)
                        add(base, "M6", rc.THETA_S, lam, estimate=est / 2, lower=est / 2 - 0.04,
                            upper=est / 2 + 0.04, decision=int(abs(est / 2) > 0.04),
                            covers=int(abs(est / 2 - oriented / 2) <= 0.04), reported=base["landmark"], **ts)
                        p11 = float(np.round(g.random() * 0.15, 3))
                        add(base, "M11", rc.THETA_P, lam, estimate=est, p_value=p11, decision=int(p11 <= 0.05),
                            reported=1, **tr, **sign)
                        p13 = float(np.round(g.random() * 0.12, 3))
                        add(base, "M13", rc.LEAP, lam, bandwidth=math.nan, side=rc.ONE_SIDED, estimate=0.3,
                            p_value=p13, decision=int(p13 <= 0.05), reported=1)
                        if mode == ORACLE and mech in (dsg.FLAT, "M_ident", "M_unrel"):
                            p3 = float(np.round(g.random() * 0.2, 3))
                            add(base, "M3", rc.THETA_P, lam, bandwidth=0.025, variant=dsg.SIZE_FORMULA, estimate=est,
                                p_value=p3, decision=int(p3 <= 0.05), reported=1, **tr, **sign)
                            for h in (0.025, 0.05) if mech != "M_ident" else (0.05,):
                                none = (r, i, lam, h) == (1, 4, 0.1, 0.05)       # a pair without a prediction
                                add(base, rc.SIZE_FORMULA, rc.PRED_SIZE, lam, bandwidth=h, side="",
                                    status=rc.NOT_FINITE if none else rc.DECIDED,
                                    curves="related" if mech == "M_ident" else "unrelated",
                                    estimate=math.nan if none else float(np.round(0.03 + 0.1 * g.random(), 4)))
                    d_true, d_hat = 0.05, float(np.round(g.normal(0.05, 0.03), 4))
                    dh = {"truth": d_true, "truth_oriented": d_true, "truth_sec": d_true + 0.02, "truth_defined": 1,
                          "reported": base["both_monotone"]}
                    add(base, rc.ESTIMATE, rc.DELTA_HALF, side="", estimate=d_hat, **dh)
                    rr = {"truth": 0.1, "truth_oriented": 0.1, "truth_defined": 1, "reported": 1}
                    r_hat = float(np.round(g.normal(0.1, 0.05), 4))
                    add(base, rc.ESTIMATE, rc.R_RES, side="", estimate=r_hat, **rr)
                    if not tested:
                        continue
                    add(base, "M6", rc.DELTA_HALF, estimate=d_hat, lower=d_hat - 0.04, upper=d_hat + 0.04,
                        decision=int(abs(d_hat) > 0.04), covers=int(abs(d_hat - d_true) <= 0.04), **dh)
                    add(base, "M12", rc.R_RES, estimate=r_hat, lower=r_hat - 0.06, upper=r_hat + 0.06,
                        decision=int(abs(r_hat) > 0.06), covers=int(abs(r_hat - 0.1) <= 0.06), **rr)
                    p11 = float(np.round(g.random() * 0.15, 3))
                    add(base, "M11", rc.R_RES, estimate=r_hat, p_value=p11, decision=int(p11 <= 0.05), **rr)
                    for side in (rc.ONE_SIDED, rc.TWO_SIDED):
                        p1 = float(np.round(g.random() * 0.2, 3))
                        add(base, "M1", rc.LEGACY_D, bandwidth=math.nan, side=side, estimate=0.2, p_value=p1,
                            decision=int(p1 <= 0.05), reported=1)
    return rows


# ----------------------------------------------------------------------------
# Records in the mimic layout
# ----------------------------------------------------------------------------


def mimic_rows(design: str, reps, modes, extras: bool = True, seed: int = 2, no_run: int = NO_RUN,
               no_truth=()) -> list[dict]:
    """``no_run``: the dataset whose gene-split full-data run failed (among the first 100 datasets its planned M6
    and M3 rows are lost too).  ``no_truth``: (replicate, mode, pair, window) of decided M7 and M8 rows without a
    truth: ``truth_defined`` 0 and no coverage value."""
    g = np.random.default_rng(seed)
    rows: list[dict] = []
    blank = {"truth_defined": 0.0, "truth": math.nan, "truth_oriented": math.nan, "not_covered": math.nan,
             "covers": math.nan, "reject_truth_005": math.nan, "reject_truth_001": math.nan,
             "sign_error": None, "sign_error_oriented": None,
             **{f"not_covered_{ref}": math.nan for ref in rmm.COMPARATORS}}
    for r in reps:
        first = extras and r < 100
        for mode in modes:
            failed = mode == SPLIT and r == no_run
            data = {"replicate": r, "method": rmm.DATASET, "unit": mode, "design": design, "mode": mode,
                    "design_row": rmm.ALL, "status": rmm.NO_ORDERING if failed else "decided", "n_cells": 7900.0,
                    "seconds_total": 60.0 + r, "seconds_ordering": 2.0, "extras": float(first)}
            rows.append(data | ({"note": "ordering: too_few_hvg"} if failed else
                                {"ordering_status": "ok", "auc": 0.9, "gap_flag": float(r % 2),
                                 "share_screened_delay0": 0.75}))
            for i, (mech, prof) in enumerate(MIMIC_PAIRS):
                flat = mech == dsg.FLAT
                pair = {"design": design, "mode": mode, "curves": rmm.ADJUSTED, "bandwidth": 0.05, "pair": float(i),
                        "cell": dsg.cell_id(mech, prof), "mechanism": mech, "profile": prof,
                        "delay0": float(mech in dsg.DELAY0), "rates_are_sizes": 0.0,
                        "both_monotone_true": float(prof != "pulse")}
                half = {**pair, "design_row": rmm.ALL, "halves": "donor"}
                if failed:                              # the planned M7 rows, with the columns of the pair only
                    planned = [(half, "M7")] + ([({**pair, "design_row": rmm.FIRST, "halves": ""}, m) for m in (
                        "M6", "M3")] if first else [])
                    rows += [{**cols, "replicate": r, "method": method, "status": rmm.NO_ORDERING,
                              "unit": f"{mode}.p{i:03d}.{dsg.window_token(w)}", "quantity": rmm.THETA_P, "window": w,
                              "note": "ordering: too_few_hvg"} for cols, method in planned for w in W]
                    continue
                screened = float(i in (0, 3) or g.random() < 0.75)
                landmark = float(prof == "pulse" and (i, r) != (4, 2))  # dataset 2: one pulse TF is not landmark
                run = {"screened": screened, "primary_set": float(screened or flat), "landmark": landmark,
                       "both_monotone": float(prof == "sigmoid"), "pool_delay0": pair["delay0"] * screened,
                       "pool_landmark": pair["delay0"] * screened * landmark}
                for w in W:
                    a = 0.0 if flat else float(np.round(g.normal(0.1, 0.05), 4))
                    s_true = math.nan if flat else float(g.choice([-1.0, 1.0]))
                    s_hat = float(g.choice([-1.0, 1.0])) if flat or g.random() < 0.3 else s_true
                    truth, oriented = (0.0, 0.0) if flat else (s_true * a, s_hat * a)
                    est = oriented + float(np.round(g.normal(0.0, 0.08), 4))
                    tr = {"a_star": a, "s_true": s_true, "s_hat": s_hat, "truth": truth, "truth_oriented": oriented,
                          "truth_sec": truth - 0.01, "truth_defined": 1.0,
                          "s_differs": math.nan if flat else float(s_hat != s_true)}
                    sign = {"sign_error": flag(est * truth), "sign_error_oriented": flag(est * oriented)}
                    unit = f"{mode}.p{i:03d}.{dsg.window_token(w)}"
                    lost = (r, mode, i, w) == (1, SPLIT, 3, 0.1)            # a pair that is not estimable
                    missed = float(lost or g.random() < 0.25)
                    m7 = {**half, **run, **tr, **sign, "replicate": r, "method": "M7", "unit": unit,
                          "status": "decided", "quantity": rmm.THETA_P, "window": w, "estimate": est,
                          "p_value": math.nan if lost else float(np.round(g.random() * 0.2, 3)),
                          "estimable": float(not lost), "not_covered": missed, "covers": 1.0 - missed,
                          "reject_truth_005": 0.0 if lost else float(missed and g.random() < 0.6),
                          "reject_truth_001": 0.0, "peak_lag": float(g.integers(-5, 6) * 0.01),
                          "peak_lag_true": 0.02, "peak_lag_true_sec": 0.01}
                    m7["decision"] = 0.0 if lost else float(m7["p_value"] <= 0.05)
                    for ref in rmm.COMPARATORS:
                        m7[f"decision_{ref}"] = float(g.random() < 0.4)
                        m7[f"not_covered_{ref}"] = float(g.random() < 0.3)
                    if (r, mode, i, w) == (2, SPLIT, 2, 0.2):               # no finite estimate on the full data
                        m7 = {**half, **run, "replicate": r, "method": "M7", "unit": unit, "status": rmm.NOT_FINITE,
                              "quantity": rmm.THETA_P, "window": w}
                    elif (r, mode, i, w) in no_truth:                       # decided, and no truth to judge it by
                        m7.update(blank)
                    rows.append(m7)
                    if landmark:
                        m8 = float(g.random() < 0.3)
                        rows.append({**half, **run, **tr, **sign, "replicate": r, "method": "M8", "unit": unit,
                                     "status": "decided", "quantity": rmm.THETA_S, "window": w, "estimate": est / 2,
                                     "p_value": 0.2, "decision": 0.0, "estimable": 1.0, "not_covered": m8,
                                     "reject_truth_005": 0.0, "reject_truth_001": 0.0})
                        if (r, mode, i, w) in no_truth:
                            rows[-1].update({k: v for k, v in blank.items() if not k.startswith("not_covered_")})
                    if first:
                        extra = {**pair, **run, **tr, **sign, "replicate": r, "unit": unit, "status": "decided",
                                 "design_row": rmm.FIRST, "halves": "", "quantity": rmm.THETA_P, "window": w,
                                 "estimate": est}
                        m6 = float(g.random() < 0.3)
                        rows.append({**extra, "method": "M6", "decision": float(g.random() < 0.5), "not_covered": m6,
                                     "v_ratio": float(np.round(0.5 + g.random(), 3))})
                        p3 = float(np.round(g.random() * 0.2, 3))
                        rows.append({**extra, "method": "M3", "p_value": p3, "decision": float(p3 <= 0.05)})
                if run["both_monotone"]:
                    rows.append({**half, **run, "replicate": r, "method": "M9", "unit": f"{mode}.p{i:03d}",
                                 "status": "decided", "quantity": rmm.DELTA_HALF, "window": math.nan,
                                 "estimate": 0.06, "p_value": 0.5, "decision": 0.0, "estimable": 1.0,
                                 "truth": 0.05, "truth_oriented": 0.05, "truth_sec": 0.04, "truth_defined": 1.0,
                                 "not_covered": float(g.random() < 0.3), "reject_truth_005": 0.0,
                                 "reject_truth_001": 0.0})
        if not first:
            continue
        rows.append({"replicate": r, "method": rmm.DATASET, "unit": PLACEBO, "design": design, "mode": PLACEBO,
                     "design_row": rmm.FIRST, "status": "decided", "n_cells": 7900.0, "seconds_total": 30.0})
        for curves in dsg.BOTH_CURVES:
            for i, (mech, prof) in enumerate(MIMIC_PAIRS):
                for w in W:
                    expected = 0.0 if curves == rmm.UNADJUSTED else float(np.round(g.normal(0.0, 0.02), 4))
                    p3 = float(np.round(g.random() * 0.2, 3))
                    both = {"replicate": r, "unit": f"{PLACEBO}.{curves}.p{i:03d}.{dsg.window_token(w)}",
                            "status": "decided", "design": design, "design_row": rmm.FIRST, "mode": PLACEBO,
                            "curves": curves, "quantity": rmm.THETA_P, "bandwidth": 0.05, "window": w,
                            "pair": float(i), "cell": dsg.cell_id(mech, prof), "mechanism": mech, "profile": prof,
                            "delay0": float(mech in dsg.DELAY0), "rates_are_sizes": 0.0, "screened": 1.0,
                            "primary_set": float(i != 6), "truth": expected, "truth_oriented": expected,
                            "truth_defined": 1.0, "theta_expected": expected, "estimate": expected + 0.01}
                    rows.append({**both, "method": "M3", "halves": "", "p_value": p3, "decision": float(p3 <= 0.05)})
                    rows.append({**both, "method": "M7", "halves": "donor", "p_value": 0.5,
                                 "decision": float(g.random() < 0.3), "estimable": 1.0,
                                 "not_covered": float(g.random() < 0.3),
                                 "not_covered_expected": float(g.random() < 0.3), "reject_truth_005": 0.0,
                                 "reject_truth_001": 0.0})
    return rows


# ----------------------------------------------------------------------------
# Records of the global test
# ----------------------------------------------------------------------------


def m10_rows(cell: dsg.M10Cell, reps, seed: int = 3) -> list[dict]:
    g = np.random.default_rng(seed)
    rows: list[dict] = []
    for r in reps:
        rows.append({"replicate": r, "method": r10.TIMING, "unit": "generate", "status": "decided", "design": "m10",
                     "cell": cell.key_name, "mode": "", "quantity": "generate", "seconds": 3.0 + r})
        for mode in r10.MODES:
            rows.append({"replicate": r, "method": r10.DIAGNOSTICS, "unit": mode, "status": "decided",
                         "design": "m10", "cell": cell.key_name, "mode": mode, "n_cells": 3000, "n_pairs": 292,
                         "ordering_status": "ok", "auc_flag": int(r == 0), "seconds": 5.0 + r})
            for w in W:
                n_screened, J = 200 + r, 150 + 10 * r + int(100 * w)
                counts = {"replicate": r, "unit": r10.unit(mode, w), "design": "m10", "cell": cell.key_name,
                          "mode": mode, "window": w, "n_pairs": 292, "n_screened": n_screened}
                shared = {**counts, "J": J, "evaluable_share": n_screened / 292,
                          "T": float(np.round(g.normal(0, 0.01), 4)), "Theta_TF": 0.02 + 0.001 * r,
                          "Theta_decoy": 0.01, "truth_T": 0.001 * (r + 1)}
                for k, name in enumerate(T.M10_TESTS):
                    p = float(np.round(g.random() * (0.3 if cell.null else 0.06), 3))
                    if (cell.name, mode, w, name) == ("H0_null", SPLIT, 0.1, "M10"):
                        p = NULL_P[r]
                    gone = (cell.name, r, mode, w, name) == ("H0_null", 3, SPLIT, 0.2, "M10")
                    row = {**(counts if gone else shared), "method": name, "statistic": r10.STATISTIC[name]}
                    rows.append(row | ({"status": r10.NO_PAIR, "J": 0, "note": "no pair"} if gone else
                                       {"status": "decided", "p_value": p, "estimate": shared["T"],
                                        "decision": int(p <= 0.05), "decision_holm": int(p <= 0.025)}))
                for name in (r10.PIGEONHOLE, r10.TARGETBOOT):
                    lower = shared["truth_T"] - (0.004 if g.random() < 0.7 else -0.001)
                    row = {**shared, "method": name, "statistic": "T", "status": "decided", "estimate": shared["T"],
                           "lower": lower, "upper": lower + 0.006, "decision": int(lower > 0)}
                    if (r, mode, w, name) == (1, ORACLE, 0.05, r10.PIGEONHOLE):       # no truth for this dataset
                        row["truth_T"] = math.nan
                    else:
                        row["covers"] = int(lower <= row["truth_T"] <= lower + 0.006)
                    rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# The stores and the tables
# ----------------------------------------------------------------------------


def put(root, name: str, cell, parts) -> None:
    st = Store(root.parent, dsg.store_label(name, cell))
    for reps, rows in parts:
        st.write(reps, rows, timing={r: (10.0 + r, 1000 + r) for r in reps})


def of(rows: list[dict], reps) -> list[dict]:
    return [row for row in rows if row["replicate"] in reps]


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> SimpleNamespace:
    root = tmp_path_factory.mktemp("c2") / "sim" / "leadlag"
    core = core_frame(core_rows("core", range(4), dsg.MODES))
    put(root, "core", None, [((0, 1), core[core["replicate"] < 2]), ((2, 3), core[core["replicate"] >= 2])])
    ofat9 = core_frame(core_rows("ofat9", range(3), (SPLIT,), dsg.LIBRARIES, seed=5, sizes=0))
    put(root, "ofat9", None, [((0, 1, 2), ofat9)])
    mimic = mimic_rows("mimic_B_plasma", MIMIC_REPS, (ORACLE, SPLIT))
    put(root, "mimic_B_plasma", None, [((0, 1), of(mimic, (0, 1))), ((2,), of(mimic, (2,))),
                                       ((100, 101), of(mimic, (100, 101)))])
    full = mimic_rows("fullmimic_B_plasma", (0, 1, 2), (SPLIT,), extras=False, seed=7)
    full = [row for row in full if row["method"] in ("M7", rmm.DATASET)]
    put(root, "fullmimic_B_plasma", None, [((0, 1, 2), full)])
    mono = [{"replicate": r, "method": rmm.DATASET, "unit": ORACLE, "status": "decided", "mode": ORACLE,
             "design": "mimic_mono_macro", "n_cells": 4700.0} for r in range(50)]
    put(root, "mimic_mono_macro", None, [(tuple(range(50)), mono)])
    null, alt = dsg.m10_cell("H0_null"), dsg.m10_cell("H1_0.02")
    m10 = {"H0_null": m10_rows(null, range(6)), "H1_0.02": m10_rows(alt, range(4), seed=4)}
    put(root, "m10", "H0_null", [((0, 1, 2), of(m10["H0_null"], (0, 1, 2))),
                                 ((3, 4, 5), of(m10["H0_null"], (3, 4, 5)))])
    put(root, "m10", "H1_0.02", [((0, 1, 2, 3), m10["H1_0.02"])])
    built = T.build(root)
    return SimpleNamespace(root=root, built=built, core=core, ofat9=ofat9, mimic=pd.DataFrame(mimic),
                           full=pd.DataFrame(full), m10={k: pd.DataFrame(v) for k, v in m10.items()})


def pick(table: pd.DataFrame, **where) -> pd.Series:
    """The one row of a table with these values (NaN matches a missing value)."""
    mask = np.ones(len(table), dtype=bool)
    for name, value in where.items():
        col = table[name]
        missing = isinstance(value, float) and math.isnan(value)
        mask &= (col.isna() if missing else col == value).to_numpy(dtype=bool, na_value=False)
    assert mask.sum() == 1, (where, int(mask.sum()))
    return table[mask].iloc[0]


def tallies(sub: pd.DataFrame, event: str, reps, decided: bool = True):
    """x_r, m_r and the failed tests per dataset by a plain loop: a test is a decided row with an event value."""
    x, m, f = [], [], []
    for r in reps:
        g = sub[sub["replicate"] == r]
        ok = g[event].notna() & ((g["status"] == "decided") if decided else True)
        x.append(int((g.loc[ok, event] == 1).sum()))
        m.append(int(ok.sum()))
        f.append(int((g["status"] != "decided").sum()) if decided else 0)
    return np.array(x), np.array(m), np.array(f)


def loop_bootstrap(label: str, n: int, statistic) -> tuple[float, float]:
    """A dataset bootstrap by an explicit loop over the stream ``label``: 2,000 resamples of n indices."""
    g = common.rng(label)
    values = [statistic(g.integers(0, n, size=n)) for _ in range(2000)]
    if not np.all(np.isfinite(values)):
        return math.nan, math.nan
    return tuple(np.quantile(values, [0.025, 0.975]))


def pooled(x, m, f, label: str | None) -> dict:
    """The columns of a pooled rate from per-dataset counts: Korn-Graubard and the looped bootstrap."""
    kg = intervals.korn_graubard(x, m)
    out = {"R": len(x), "n_decided": int((m >= 1).sum()), "n_untestable": int((m + f == 0).sum()),
           "n_failed": int(f.sum()), "n_events": int(x.sum()), "n_tests": int(m.sum()),
           "rate": x.sum() / m.sum() if m.sum() else math.nan,
           "lo": math.nan if kg.lower is None else kg.lower, "hi": math.nan if kg.upper is None else kg.upper,
           "deff": math.nan if kg.design_effect is None else kg.design_effect}
    if label is not None and m.sum():
        with np.errstate(divide="ignore", invalid="ignore"):
            out["boot_lo"], out["boot_hi"] = loop_bootstrap(label, len(x), lambda i: x[i].sum() / m[i].sum())
    return out


def same(row: pd.Series, expected: dict) -> None:
    for name, value in expected.items():
        got = row[name]
        if isinstance(value, str):
            assert got == value, (name, got, value)
        elif value is None:
            assert pd.isna(got), (name, got)
        else:
            assert float(got) == pytest.approx(value, rel=1e-9, abs=1e-12, nan_ok=True), (name, got, value)


def core_where(df: pd.DataFrame, **where) -> pd.DataFrame:
    """Rows of a record frame; a missing float (h or Lambda) is matched by NaN."""
    mask = np.ones(len(df), dtype=bool)
    for name, value in where.items():
        col = df[name]
        if isinstance(value, float) and math.isnan(value):
            mask &= col.isna().to_numpy()
        elif isinstance(value, (tuple, list)):
            mask &= col.isin(value).to_numpy()
        else:
            mask &= (col == value).to_numpy(dtype=bool, na_value=False)
    return df[mask]


# ----------------------------------------------------------------------------
# Tables as a whole
# ----------------------------------------------------------------------------


def test_every_table_has_its_columns_and_is_written_as_canonical_csv(world, tmp_path):
    built = world.built
    assert list(built) == list(T.TABLES) + [T.INCOMPLETE]
    for name in T.TABLES:
        assert list(built[name].columns) == T.COLUMNS[name]
    filled = [n for n in T.TABLES if len(built[n])]
    assert T.TIER2 not in filled and set(filled) == set(T.TABLES) - {T.TIER2}
    paths = T.write_tables(world.root, built=built)             # a root that is not the default one
    assert [p.name for p in paths] == [f"{n}.csv" for n in T.TABLES]
    assert all(p.parent == world.root / "tables" for p in paths)
    # a table without a row is written with its header only
    assert (world.root / "tables" / f"{T.TIER2}.csv").read_text() == ",".join(T.COLUMNS[T.TIER2]) + "\n"
    other = T.write_tables(world.root, tmp_path / "out", built=built)
    assert [p.read_bytes() for p in other] == [p.read_bytes() for p in paths]
    text = (world.root / "tables" / f"{T.SWITCH_PAIRED}.csv").read_text()
    assert text.startswith("cell,replicate,window,decision,failed\nH0_null,0,0.05,") and "\r" not in text
    assert "H0_null,3,0.2,,1\n" in text                         # a failed test: no decision
    assert "H1_0.02,0,0.1," in text                             # the names of the keys, floats as 0.1
    back = pd.read_csv(world.root / "tables" / f"{T.CORE}.csv")
    assert back.shape == built[T.CORE].shape and set(back["Lambda"].dropna()) == set(W)
    assert set(built[T.CORE]["design"]) == {"core"} and set(built[T.OFAT]["design"]) == {"ofat9"}
    assert set(built[T.MIMIC]["design"]) == {"mimic_B_plasma", "fullmimic_B_plasma"}


def test_root_convention_and_table_folder(world, tmp_path):
    assert T.default_root() == common.OUT / "sim" / "leadlag"
    assert T.tables_dir(T.default_root()) == common.TABLES
    assert T.tables_dir(world.root) == world.root / "tables" and T.tables_dir(world.root, tmp_path) == tmp_path
    with pytest.raises(ValueError, match="leadlag"):
        T.build(tmp_path / "elsewhere")
    assert T.records(world.root, dsg.block("m10", "H1_0.02")).path == world.root / "m10" / "H1_002.parquet"
    assert T.stored(world.root, dsg.block("mimic_B_plasma")).tolist() == list(MIMIC_REPS)


def test_an_empty_root_gives_empty_tables_and_lists_every_block(tmp_path):
    root = tmp_path / "sim" / "leadlag"
    built = T.build(root)
    assert all(len(built[name]) == 0 and list(built[name].columns) == T.COLUMNS[name] for name in T.TABLES)
    short = T.incomplete(built)
    assert list(short.columns) == T.INCOMPLETE_COLUMNS
    assert short["label"].tolist() == [b.label for b in dsg.blocks(tier=1)]
    assert (short["stored"] == 0).all() and short["R"].tolist() == [b.R for b in dsg.blocks(tier=1)]
    # every table is written with its header only, so that a file of an earlier call never stays in place
    folder = root / "tables"
    folder.mkdir(parents=True)
    for name in (T.TIER2, T.SWITCH_POOLED, T.SWITCH_PAIRED):
        (folder / f"{name}.csv").write_text("a,b\n1,2\n")                  # tables of an earlier call
    paths = T.write_tables(root, built=built)
    assert [p.name for p in paths] == [f"{n}.csv" for n in T.TABLES]
    for name, path in zip(T.TABLES, paths):
        assert path.read_text() == ",".join(T.COLUMNS[name]) + "\n", name
    found = rules.read_tables(folder)                               # the rules read them as tables without rows
    assert set(found) == {T.SWITCH_INPUTS, T.SWITCH_POOLED, T.SWITCH_PAIRED}
    assert all(len(t) == 0 for t in found.values())
    outcome = rules.evaluate(found)
    assert {k: (r.outcome, r.value) for k, r in outcome.items()} == {
        4: ("unevaluable", 0.1), 5: ("unevaluable", "descriptive"), 6: ("unevaluable", "descriptive")}


def test_incomplete_lists_planned_and_stored_counts(world):
    short = T.incomplete(world.built).set_index("label")
    assert "sim.leadlag.mimic_mono_macro" not in short.index            # its 50 replicates are stored
    assert short.loc["sim.leadlag.core", ["stored", "R"]].tolist() == [4, 100]
    assert short.loc["sim.leadlag.mimic_B_plasma", ["stored", "R"]].tolist() == [5, 250]
    assert short.loc["sim.leadlag.m10.H0_null", ["design", "cell", "stored", "R"]].tolist() == ["m10", "H0_null", 6,
                                                                                               1085]
    assert short.loc["sim.leadlag.m10.H1_002", "stored"] == 4 and short.loc["sim.leadlag.m10.H0_late", "stored"] == 0
    assert short.loc["sim.leadlag.ofat1", "stored"] == 0 and len(short) == len(dsg.blocks(tier=1)) - 1
    only = T.incomplete(T.build(world.root, ["mimic_mono_macro", "ofat9"]))
    assert only["design"].tolist() == ["ofat9"]


def test_a_replicate_at_or_after_R_and_an_unselected_design_are_not_read(world, tmp_path):
    root = tmp_path / "sim" / "leadlag"
    rows = [{"replicate": r, "method": rmm.DATASET, "unit": ORACLE, "status": "decided", "mode": ORACLE,
             "design": "mimic_mono_macro", "n_cells": 100.0 + r} for r in (0, 50)]
    put(root, "mimic_mono_macro", None, [((0, 50), rows)])
    built = T.build(root, "mimic_mono_macro")
    row = pick(built[T.DIAGNOSTICS], quantity="n_cells")
    assert (row["R"], row["n"], row["mean"]) == (1, 1, 100.0)
    assert T.incomplete(built)[["stored", "R"]].values.tolist() == [[1, 50]]
    assert set(T.build(world.root, ["core"])[T.DIAGNOSTICS]["design"]) == {"core"}


# ----------------------------------------------------------------------------
# Helpers of the module against plain arithmetic
# ----------------------------------------------------------------------------


def test_split_groups_rows_by_sorted_keys_with_missing_values_last():
    keys = {"a": pd.Categorical(["y", "x", "y", "x", "y"], categories=["x", "y"]),
            "b": np.array([0.1, math.nan, 0.05, math.nan, 0.1]), "c": "fixed"}
    got = [(key["a"], key["b"], key["c"], idx.tolist()) for key, idx in T._split(keys, 5)]
    assert [g[0] for g in got] == ["x", "y", "y"] and math.isnan(got[0][1]) and got[0][3] == [1, 3]
    assert got[1][1:] == (0.05, "fixed", [2]) and got[2][1:] == (0.1, "fixed", [0, 4])
    assert list(T._split(keys, 0)) == []


def test_the_bootstrap_draws_are_those_of_the_shared_layer_and_depend_on_the_label_only():
    label = dsg.mcboot_label("core", "profile=pulse,mechanism=M_ident", "core")
    x, m = np.array([1, 0, 3, 2, 0, 1.0]), np.array([4, 4, 3, 4, 0, 2.0])
    C = T._resamples(label, 6)
    g = common.rng(label)
    for b in range(5):                                  # resample b is integers(0, n, size=n) of one generator
        assert np.array_equal(C[b], np.bincount(g.integers(0, 6, size=6), minlength=6))
    assert C.shape == (2000, 6) and (C.sum(axis=1) == 6).all()
    expected = summary.bootstrap_interval(np.column_stack([x, m]), summary.ratio_of_sums, label)
    assert T.boot_ratio(x, m, label) == pytest.approx(expected, rel=1e-12)
    assert T.boot_ratio(x, m, label) == T.boot_ratio(x, m, label)
    assert T.boot_ratio(x, m, label) != T.boot_ratio(x, m, label + "x")
    assert T.pooled_columns(x, m, None, label)["boot_lo"] == pytest.approx(expected[0], rel=1e-12)
    empty = np.array([0, 0, 2.0]), np.array([0, 0, 3.0])          # a resample without a test: no interval
    assert all(math.isnan(v) for v in T.boot_ratio(*empty, label))
    x2, m2 = np.array([0, 2, 1, 1, 2, 0.0]), np.array([3, 3, 3, 3, 3, 3.0])
    loop = loop_bootstrap(label, 6, lambda i: x[i].sum() / m[i].sum() - x2[i].sum() / m2[i].sum())
    assert T.boot_difference(x, m, x2, m2, label) == pytest.approx(loop, rel=1e-12)


def test_the_bootstrap_of_a_pooled_median_equals_a_loop_over_resampled_datasets():
    label = dsg.mcboot_label("mimic_B_plasma", "pool=delay0", "mimic")
    g = np.random.default_rng(11)
    rep = np.array([0, 0, 0, 1, 1, 3, 3, 3, 3, 4])      # dataset 2 has no value
    values = g.random(rep.size)
    per = [values[rep == r] for r in range(5)]
    loop = loop_bootstrap(label, 5, lambda i: float(np.median(np.concatenate([per[k] for k in i])))
                          if sum(per[k].size for k in i) else math.nan)
    got = T.boot_median(values, rep, 5, label, chunk=64)
    assert got == pytest.approx(loop, rel=1e-12, nan_ok=True)
    full = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    per = [values[full == r] for r in range(5)]
    loop = loop_bootstrap(label, 5, lambda i: float(np.median(np.concatenate([per[k] for k in i]))))
    assert T.boot_median(values, full, 5, label) == pytest.approx(loop, rel=1e-12)
    assert math.isfinite(loop[0])


def test_pooled_columns_follow_the_korn_graubard_rules():
    x, m, f = np.array([2, 0, 0, 3]), np.array([8, 8, 0, 6]), np.array([0, 0, 0, 2])
    got = T.pooled_columns(x, m, f)
    N, p, R = 22, 5 / 22, 3
    v = R / (R - 1) * (((x - p * m)[m > 0]) ** 2).sum() / N ** 2
    n_eff = min(N, p * (1 - p) / v)
    assert got["n_eff"] == pytest.approx(n_eff) and got["deff"] == pytest.approx(N / n_eff)
    assert got["lo"] == pytest.approx(stats.beta.ppf(0.025, p * n_eff, n_eff - p * n_eff + 1))
    assert got["hi"] == pytest.approx(stats.beta.ppf(0.975, p * n_eff + 1, n_eff - p * n_eff))
    assert (got["R"], got["n_decided"], got["n_untestable"], got["n_failed"], got["n_events"], got["n_tests"]) == (
        4, 3, 1, 2, 5, 22)
    none = T.pooled_columns(np.zeros(3), np.array([5, 5, 5]))    # a rate of 0: n_eff = min(N, R_+) = 3
    assert (none["rate"], none["lo"], none["n_eff"]) == (0.0, 0.0, 3.0)
    assert none["hi"] == pytest.approx(1 - 0.025 ** (1 / 3))
    one = T.pooled_columns(np.array([1, 0]), np.array([4, 0]))    # one dataset with a test: no interval
    assert one["rate"] == 0.25 and math.isnan(one["lo"]) and math.isnan(one["deff"])
    nothing = T.pooled_columns(np.zeros(2), np.zeros(2), label="sim.leadlag.core.mcboot.core")
    assert nothing["n_tests"] == 0 and all(math.isnan(nothing[k]) for k in ("rate", "lo", "hi", "boot_lo"))


def test_labels_on_the_boundaries_and_in_the_words_of_the_row_class():
    def label(lower, upper, kind=T.BRADLEY, row_class="X", n=100):
        return T.label_columns(lower, upper, kind, row_class, n)["label"]

    assert label(0.025, 0.075) == "within the band at R = 100" and label(0.025, 0.075, row_class="D") == "calibrated"
    assert label(0.0249, 0.075) == "not resolved at R = 100"
    assert label(0.025, 0.0751, n=250) == "not resolved at R = 250"
    assert label(0.0249, 0.0751, row_class="D", n=1085) == "unclear"
    assert label(0.0249, 0.0751, row_class="D", n=250) == "not resolved at R = 250"
    assert label(0.0751, 0.2) == "anti-conservative" and label(0.075, 0.2) == "not resolved at R = 100"
    assert label(0.0, 0.0249) == "conservative" and label(0.0, 0.025) == "not resolved at R = 100"
    assert label(math.nan, math.nan) == "none"
    assert label(0.0751, 0.2, T.COVERS) == "under-covering" and label(0.0, 0.0249, T.COVERS) == "over-covering"
    assert label(0.03, 0.07, T.COVERS) == "within the band at R = 100"
    assert label(0.03, 0.07, T.COVERS, "D") == "calibrated"
    got = T.label_columns(0.03, 0.07, T.BRADLEY, "X", 250, 289.6)
    assert got["p_calibrated"] == summary.p_calibrated(290) and T.p_calibrated(math.nan) != T.p_calibrated(math.nan)
    assert T.label_columns(0.03, 0.07, T.BRADLEY, "X", 1000)["p_calibrated"] == pytest.approx(0.875, abs=5e-4)
    with pytest.raises(ValueError):
        T.label_columns(0.0, 0.1, "size", "X", 10)


def test_the_profile_rule_both_ways_and_without_an_interval():
    label = dsg.contrast_label("core", "M_unrel", "core")
    m = np.full(6, 4.0)
    apart = T.profile_contrast(np.full(6, 4.0), m, np.zeros(6), m, label)       # 1 against 0 in every resample
    assert apart == {"diff": 1.0, "diff_lo": 1.0, "diff_hi": 1.0, "profile_dependent": True}
    x1, x2 = np.array([1, 0, 2, 1, 0, 1.0]), np.array([0, 1, 1, 2, 1, 0.0])
    close = T.profile_contrast(x1, m, x2, m, label)
    loop = loop_bootstrap(label, 6, lambda i: x1[i].sum() / 24 - x2[i].sum() / 24)
    assert close["profile_dependent"] is False and close["diff"] == pytest.approx(0.0)
    assert (close["diff_lo"], close["diff_hi"]) == pytest.approx(loop, rel=1e-12) and loop[0] < 0 < loop[1]
    lower = T.profile_contrast(np.zeros(6), m, np.full(6, 2.0), m, label)
    assert lower["profile_dependent"] is True and lower["diff_hi"] == -0.5
    missing = T.profile_contrast(x1, m, x2, np.zeros(6), label)
    assert missing["profile_dependent"] is None and math.isnan(missing["diff"])
    sparse = T.profile_contrast(x1, m, np.array([1.0, 0, 0, 0, 0, 0]), np.array([2.0, 0, 0, 0, 0, 0]), label)
    assert sparse["profile_dependent"] is None and math.isnan(sparse["diff_lo"]) and sparse["diff"] == pytest.approx(
        5 / 24 - 0.5)


def test_mean_columns_and_cell_ids():
    v = np.array([0.1, -0.2, 0.4, math.nan, 0.3])
    mean, lower, upper = intervals.mean_interval(v[np.isfinite(v)])
    assert T.mean_columns(v) == {"n": 4, "value": mean, "value_lo": lower, "value_hi": upper}
    mse = np.array([0.04, 0.01, 0.09])
    centre, low, high = intervals.mean_interval(mse)
    got = T.mean_columns(mse, root=True)
    assert (got["value"], got["value_lo"], got["value_hi"]) == pytest.approx(
        (math.sqrt(centre), math.sqrt(max(low, 0.0)), math.sqrt(high)))
    assert T.mean_columns(np.array([0.0, 0.0, 0.5]), root=True)["value_lo"] == 0.0     # floored at 0
    assert T.mean_columns([2.0]) == pytest.approx({"n": 1, "value": 2.0, "value_lo": math.nan, "value_hi": math.nan},
                                                  nan_ok=True)
    assert T.mean_columns([])["n"] == 0
    assert T.cell_id("", "pulse", "M_ident") == "profile=pulse,mechanism=M_ident"
    assert T.cell_id("", "", "M_flat") == "mechanism=M_flat" and T.cell_id("", "pooled", "M_aff") == \
        "profile=pooled,mechanism=M_aff"
    assert (T.cell_id("delay0", "pooled", ""), T.cell_id("landmark", "pooled", ""), T.cell_id("all", "", "")) == (
        dsg.POOL_DELAY0, dsg.POOL_LANDMARK, "pool=all")
    assert T.cell_id("landmark", "sigmoid", "") == dsg.LANDMARK_SIGMOID


# ----------------------------------------------------------------------------
# sim_leadlag_core and sim_leadlag_ofat
# ----------------------------------------------------------------------------

M3_SPLIT = {"mode": SPLIT, "method": "M3", "estimand": "theta_P", "h": 0.05, "quantity": T.REJECTION}
M3_ORACLE = dict(M3_SPLIT, mode=ORACLE)


def test_core_rejection_rows_are_the_pooled_rates_of_the_stored_decisions(world):
    table, df = world.built[T.CORE], world.core
    for lam in W:
        for pair_set in T.PAIR_SETS:
            sub = core_where(df, method="M3", mode=SPLIT, mechanism="M_ident", profile="sigmoid", window=lam,
                             bandwidth=0.05)
            if pair_set == T.SCREENED:
                sub = sub[sub["primary_set"] == 1]
            x, m, f = tallies(sub, "decision", range(4))
            expected = pooled(x, m, f, "sim.leadlag.core.profile=sigmoid,mechanism=M_ident.mcboot.core")
            row = pick(table, **M3_SPLIT, mechanism="M_ident", profile="sigmoid", Lambda=lam, pair_set=pair_set)
            same(row, expected | {"kind": "size against H0_sym", "class": "X", "side": rc.TWO_SIDED,
                                  "library": "lib_nondom", "design": "core"})
            n_eff = intervals.korn_graubard(x, m).n_eff
            assert row["n_eff"] == pytest.approx(n_eff) and row["p_calibrated"] == summary.p_calibrated(n_eff)
            label = summary.class_wording(summary.bradley_label(expected["lo"], expected["hi"]), "X", 3)
            assert row["label"] == label and "R = 3" in label
            ok = sub[(sub["status"] == "decided")]
            deciles = np.quantile(ok["p_value"].to_numpy(dtype=float), np.arange(1, 10) / 10)
            assert row[[f"p_d{q}" for q in T.DECILES]].to_numpy(dtype=float) == pytest.approx(deciles)
    row = pick(table, **M3_SPLIT, mechanism="M_ident", profile="sigmoid", Lambda=0.1, pair_set=T.ALL)
    assert (row["R"], row["n_decided"], row["n_untestable"], row["n_failed"], row["n_tests"]) == (4, 3, 0, 2, 6)


def test_core_kinds_and_which_rows_carry_a_bradley_label(world):
    table = world.built[T.CORE]
    rows = table[(table["quantity"] == T.REJECTION) & (table["profile"] != dsg.POOLED)]
    kinds = rows.groupby("mechanism")["kind"].agg(lambda s: sorted(set(s)))
    assert kinds["M_ident"] == ["rejection rate of Delta_half = 0", "size against H0_sym"]
    assert kinds["M_flat"] == ["size against H0_shuf"]          # its Delta_half is not reported in this fixture
    assert kinds["M_unrel"] == ["rejection rate of Delta_half = 0", "size against the common driver"]
    assert kinds["M_del005"] == ["power", "rejection rate of Delta_half = 0"]
    sized = rows["kind"].str.startswith("size")
    assert (rows.loc[sized, "label"] != "").all() and (rows.loc[~sized, "label"] == "").all()
    assert rows.loc[~sized, [f"p_d{q}" for q in T.DECILES]].isna().all().all()
    assert set(rows["method"]) == {"M1", "M3", "M6", "M13"}             # M11 and M12 are not tests of theta = 0
    assert set(rows.loc[rows["method"] == "M1", "side"]) == {rc.ONE_SIDED, rc.TWO_SIDED}
    assert rows.loc[rows["method"] == "M1", ["h", "Lambda"]].isna().all().all()
    assert set(rows.loc[rows["method"] == "M3", "h"]) == {0.025, 0.05}  # the rows of the other bandwidth
    assert set(rows.loc[(rows["method"] == "M3") & (rows["h"] == 0.025), "mode"]) == {ORACLE}
    assert not ((table["mode"] == INSAMPLE) & table["quantity"].isin([T.REJECTION, T.NON_COVERAGE])).any()


def test_core_profile_pooled_rows_and_the_profile_rule(world):
    table, df = world.built[T.CORE], world.core
    reps = range(4)
    for mech, dependent in (("M_unrel", True), ("M_ident", False)):
        for pair_set in T.PAIR_SETS:
            sub = core_where(df, method="M3", mode=ORACLE, mechanism=mech, window=0.1, bandwidth=0.05)
            if pair_set == T.SCREENED:
                sub = sub[sub["primary_set"] == 1]
            parts = {p: tallies(sub[sub["profile"] == p], "decision", reps) for p in dsg.PROFILES}
            x, m, f = (parts["sigmoid"][k] + parts["pulse"][k] for k in range(3))
            where = dict(M3_ORACLE, mechanism=mech, Lambda=0.1, pair_set=pair_set)
            row = pick(table, **where, profile=dsg.POOLED)
            same(row, pooled(x, m, f, f"sim.leadlag.core.profile=pooled,mechanism={mech}.mcboot.core"))
            (x1, m1, _), (x2, m2, _) = parts["sigmoid"], parts["pulse"]
            diff = x1.sum() / m1.sum() - x2.sum() / m2.sum()
            with np.errstate(divide="ignore", invalid="ignore"):
                lower, upper = loop_bootstrap(f"sim.leadlag.core.mechanism={mech}.mcboot.core.profile_diff", 4,
                                              lambda i: x1[i].sum() / m1[i].sum() - x2[i].sum() / m2[i].sum())
            excludes = None if math.isnan(lower) else bool(lower > 0 or upper < 0)
            for profile in dsg.PROFILES + (dsg.POOLED,):
                one = pick(table, **where, profile=profile)
                same(one, {"diff": diff, "diff_lo": lower, "diff_hi": upper})
                assert (None if pd.isna(one["profile_dependent"]) else bool(one["profile_dependent"])) == excludes
                assert (one["label"] != "") == (profile != dsg.POOLED or excludes is False)
            if pair_set == T.ALL:
                assert excludes is dependent
    unrel = pick(table, **M3_ORACLE, mechanism="M_unrel", Lambda=0.1, pair_set=T.ALL, profile=dsg.POOLED)
    assert unrel["diff"] == 1.0 and unrel["label"] == "" and pd.isna(unrel["p_calibrated"])
    assert pick(table, **M3_ORACLE, mechanism="M_unrel", Lambda=0.1, pair_set=T.ALL, profile="sigmoid")["rate"] == 1.0
    flat = pick(table, **M3_ORACLE, mechanism="M_flat", Lambda=0.1, pair_set=T.ALL)
    assert flat["profile"] == "" and pd.isna(flat["profile_dependent"]) and pd.isna(flat["diff"])
    assert not ((table["mechanism"] == "M_flat") & (table["profile"] == dsg.POOLED)).any()


def test_core_non_coverage_reads_the_reported_pairs_and_the_meaningful_truths(world):
    table, df = world.built[T.CORE], world.core
    base = {"mode": ORACLE, "quantity": T.NON_COVERAGE, "pair_set": T.ALL, "mechanism": "M_ident", "profile": "pulse"}
    df = df.assign(not_covered=1 - df["covers"].astype(float))
    cell = "sim.leadlag.core.profile=pulse,mechanism=M_ident.mcboot.core"
    sub = core_where(df, method="M6", mode=ORACLE, mechanism="M_ident", profile="pulse", quantity="theta_P", window=0.2)
    row = pick(table, **base, method="M6", estimand="theta_P", Lambda=0.2)
    expected = pooled(*tallies(sub, "not_covered", range(4)), cell)
    same(row, expected | {"kind": "non-coverage of the oriented truth"})
    assert row["label"] == summary.class_wording(
        summary.coverage_label(expected["lo"], expected["hi"], scale="non_coverage"), "X", 4)
    sub = core_where(df, method="M6", mode=ORACLE, mechanism="M_ident", profile="pulse", quantity="theta_S", window=0.2)
    assert (sub["reported"] == 1).all()                         # pulse TFs are the landmark pairs of this fixture
    same(pick(table, **base, method="M6", estimand="theta_S", Lambda=0.2),
         pooled(*tallies(sub, "not_covered", range(4)), cell))
    sig = table[(table["quantity"] == T.NON_COVERAGE) & (table["estimand"] == "theta_S")]
    assert set(sig["profile"]) == {"pulse", dsg.POOLED}         # no landmark pair with a sigmoid TF
    dh = table[(table["quantity"] == T.NON_COVERAGE) & (table["estimand"] == "Delta_half")]
    assert set(dh["profile"]) == {"sigmoid", dsg.POOLED} and set(dh["kind"]) == {"non-coverage of the truth"}
    sub = core_where(df, method="M6", mode=SPLIT, mechanism="M_unrel", profile="sigmoid", quantity="Delta_half")
    sub = sub[(sub["reported"] == 1) & (sub["both_monotone_true"] == 1)]
    row = pick(table, mode=SPLIT, quantity=T.NON_COVERAGE, pair_set=T.ALL, mechanism="M_unrel", profile="sigmoid",
               method="M6", estimand="Delta_half")
    same(row, pooled(*tallies(sub, "not_covered", range(4)), "sim.leadlag.core.profile=sigmoid,mechanism=M_unrel"
                                                              ".mcboot.core"))
    assert math.isnan(row["Lambda"]) and row["n_tests"] == 4
    sub = core_where(df, method="M12", mode=SPLIT, mechanism="M_flat")
    row = pick(table, mode=SPLIT, quantity=T.NON_COVERAGE, pair_set=T.ALL, mechanism="M_flat", method="M12")
    same(row, pooled(*tallies(sub, "not_covered", range(4)), "sim.leadlag.core.mechanism=M_flat.mcboot.core")
         | {"estimand": "r_res", "kind": "non-coverage of the truth"})
    assert row["label"] != ""


def test_m11_and_m12_decisions_stand_under_their_own_quantities(world):
    table, df = world.built[T.CORE], world.core
    own = table[table["quantity"].isin(list(T.COUPLING.values()))]
    assert set(own["quantity"]) == {"rejection_m11_theta", "rejection_m11_rres", "rejection_m12_rres"}
    assert set(own["method"]) == {"M11", "M12"} and set(own["mode"]) == {ORACLE, SPLIT}
    assert not table[(table["quantity"] == T.REJECTION)]["method"].isin(["M11", "M12"]).any()
    null = own["mechanism"] == "M_unrel"
    assert set(own.loc[null, "kind"]) == {"size against no within-cell coupling (M_unrel)"}
    assert (own.loc[null & (own["profile"] != dsg.POOLED), "label"] != "").all()
    assert (own.loc[~null, "label"] == "").all() and not own.loc[~null, "kind"].str.contains("size").any()
    assert set(own.loc[~null & (own["method"] == "M12"), "kind"]) == {
        "call rate of r_res != 0 (within-cell coupling present)"}
    for quantity, method, estimand, lam in (("rejection_m11_theta", "M11", "theta_P", 0.05),
                                            ("rejection_m11_rres", "M11", "r_res", math.nan),
                                            ("rejection_m12_rres", "M12", "r_res", math.nan)):
        sub = core_where(df, method=method, mode=SPLIT, mechanism="M_unrel", profile="pulse", quantity=estimand,
                         window=lam)
        row = pick(table, quantity=quantity, mode=SPLIT, mechanism="M_unrel", profile="pulse", Lambda=lam,
                   pair_set=T.ALL)
        same(row, pooled(*tallies(sub, "decision", range(4)),
                         "sim.leadlag.core.profile=pulse,mechanism=M_unrel.mcboot.core") | {"estimand": estimand})
    types = table[table["quantity"].isin([T.TYPE_S, T.TYPE_S_ORIENTED])]
    assert set(types["method"]) == {"M3", "M6", "M13"}          # not M11; M1 has no window to join a truth on


def test_type_s_rates_on_the_theta_rows_and_for_m13_by_the_joined_truth(world):
    table, df = world.built[T.CORE], world.core
    cell = "sim.leadlag.core.profile=sigmoid,mechanism=M_del005.mcboot.core"
    where = {"mode": ORACLE, "mechanism": "M_del005", "profile": "sigmoid", "pair_set": T.ALL}
    for quantity, column in ((T.TYPE_S, "sign_error"), (T.TYPE_S_ORIENTED, "sign_error_oriented")):
        for method, estimand in (("M6", "theta_P"), ("M3", "theta_P")):
            sub = core_where(df, method=method, mode=ORACLE, mechanism="M_del005", quantity=estimand, window=0.1,
                             bandwidth=0.05)
            sub = sub[sub["decision"] == 1]
            x, m, _ = tallies(sub, column, range(4), decided=False)
            row = pick(table, **where, quantity=quantity, method=method, estimand=estimand, Lambda=0.1, h=0.05)
            same(row, pooled(x, m, np.zeros(4, dtype=int), cell) | {"label": "", "n_failed": 0})
            assert row["n_tests"] == int(sub[column].notna().sum())
    truth = core_where(df, method=rc.ESTIMATE, mode=ORACLE, quantity="theta_P").set_index(
        ["replicate", "pair", "window"])
    m13 = core_where(df, method="M13", mode=ORACLE, mechanism="M_del005", window=0.2)
    m13 = m13[m13["decision"] == 1]
    for quantity, column in ((T.TYPE_S, "truth"), (T.TYPE_S_ORIENTED, "truth_oriented")):
        x, m = np.zeros(4, dtype=int), np.zeros(4, dtype=int)
        for _, r in m13.iterrows():
            value = float(truth.loc[(r["replicate"], r["pair"], 0.2), column])
            if value != 0:                              # a 'TF leads' call is wrong where the truth is negative
                m[r["replicate"]] += 1
                x[r["replicate"]] += int(value < 0)
        assert m.sum() > 0
        row = pick(table, **where, quantity=quantity, method="M13", Lambda=0.2)
        same(row, pooled(x, m, np.zeros(4, dtype=int), cell) | {"estimand": "leap", "side": rc.ONE_SIDED})
    flat = table[(table["quantity"] == T.TYPE_S) & (table["mechanism"] == "M_flat")]
    assert len(flat) == 0                               # a truth of exactly 0 has no type-S outcome


def test_core_orientation_and_share_rows(world):
    table, df = world.built[T.CORE], world.core
    est = core_where(df, method=rc.ESTIMATE, quantity="theta_P")
    cell = "sim.leadlag.core.profile=sigmoid,mechanism=M_ident.mcboot.core"
    for mode in dsg.MODES:
        sub = est[(est["mode"] == mode) & (est["mechanism"] == "M_ident") & (est["profile"] == "sigmoid")]
        at = sub[(sub["window"] == 0.2) & (sub["primary_set"] == 1)]
        row = pick(table, quantity=T.S_DIFFERS, mode=mode, mechanism="M_ident", profile="sigmoid", Lambda=0.2,
                   pair_set=T.SCREENED)
        same(row, pooled(*tallies(at, "s_differs", range(4), decided=False), cell)
             | {"method": rc.ESTIMATE, "estimand": "theta_P", "label": ""})
        one = sub[sub["window"] == 0.1]
        for quantity, column in ((T.SCREEN_SHARE, "screened"), (T.LANDMARK_SHARE, "landmark")):
            row = pick(table, quantity=quantity, mode=mode, mechanism="M_ident", profile="sigmoid")
            same(row, pooled(*tallies(one, column, range(4), decided=False), cell) | {"pair_set": T.ALL})
            assert math.isnan(row["Lambda"]) and row["n_tests"] == 8
    assert pick(table, quantity=T.LANDMARK_SHARE, mode=ORACLE, mechanism="M_ident", profile=dsg.POOLED)["rate"] == 0.5
    assert len(table[(table["quantity"] == T.S_DIFFERS) & (table["mechanism"] == "M_flat")]) == 0


def dataset_means(sub: pd.DataFrame, error, reps) -> np.ndarray:
    """The mean of ``error`` over the rows of each dataset that has one."""
    sub = sub.assign(_e=np.asarray(error, dtype=float))
    sub = sub[np.isfinite(sub["_e"])]
    return np.array([sub.loc[sub["replicate"] == r, "_e"].mean() for r in reps if (sub["replicate"] == r).any()])


def test_core_bias_rmse_and_smoothing_bias_take_the_dataset_as_the_replicate(world):
    table, df = world.built[T.CORE], world.core
    est = core_where(df, method=rc.ESTIMATE, mode=SPLIT, mechanism="M_ident", profile="sigmoid")
    est = est[est["primary_set"] == 1]
    where = {"mode": SPLIT, "mechanism": "M_ident", "profile": "sigmoid", "pair_set": T.SCREENED,
             "method": rc.ESTIMATE}
    theta = est[(est["quantity"] == "theta_P") & (est["window"] == 0.05)]
    for suffix, column in (("", "truth_oriented"), ("_true", "truth")):
        error = (theta["estimate"] - theta[column]).to_numpy(dtype=float)
        per = dataset_means(theta, error, range(4))
        mean, lower, upper = intervals.mean_interval(per)
        row = pick(table, **where, quantity=T.BIAS + suffix, estimand="theta_P", Lambda=0.05)
        same(row, {"value": mean, "value_lo": lower, "value_hi": upper, "n": per.size, "n_values": len(theta),
                   "R": 4, "label": ""})
        mse, low, high = intervals.mean_interval(dataset_means(theta, error ** 2, range(4)))
        row = pick(table, **where, quantity=T.RMSE + suffix, estimand="theta_P", Lambda=0.05)
        same(row, {"value": math.sqrt(mse), "value_lo": math.sqrt(max(low, 0.0)), "value_hi": math.sqrt(high)})
    assert pick(table, **where, quantity=T.SMOOTHING, estimand="theta_P", Lambda=0.05)["value"] == pytest.approx(0.01)
    lag = est[(est["quantity"] == "peak_lag") & (est["window"] == 0.1) & (est["s_differs"] == 0)]
    per = dataset_means(lag, (lag["estimate"] - lag["truth"]).to_numpy(dtype=float), range(4))
    row = pick(table, **where, quantity=T.BIAS, estimand="peak_lag", Lambda=0.1)
    assert row["value"] == pytest.approx(per.mean()) and row["n_values"] == len(lag)       # s_hat = s_true only
    assert len(table[(table["quantity"] == T.BIAS + "_true") & ~table["estimand"].isin(["theta_P", "theta_S"])]) == 0
    dh = core_where(df, method=rc.ESTIMATE, mode=SPLIT, mechanism="M_ident", profile="sigmoid", quantity="Delta_half")
    dh = dh[(dh["reported"] == 1) & (dh["both_monotone_true"] == 1)]
    row = pick(table, mode=SPLIT, mechanism="M_ident", profile="sigmoid", pair_set=T.ALL, quantity=T.BIAS,
               estimand="Delta_half")
    assert row["value"] == pytest.approx(dataset_means(dh, dh["estimate"] - 0.05, range(4)).mean())
    assert row["n_values"] == len(dh) == 4              # pair 0 only: pair 1 is not reported
    assert pick(table, mode=SPLIT, mechanism="M_ident", profile="sigmoid", pair_set=T.ALL, quantity=T.SMOOTHING,
                estimand="Delta_half")["value"] == pytest.approx(-0.02)
    pulse = table[(table["estimand"] == "Delta_half") & (table["profile"] == "pulse")]
    assert len(pulse[pulse["quantity"].isin([T.BIAS, T.SMOOTHING])]) == 0      # no monotone truth curves


def test_core_shifts_between_modes_join_the_pairs_of_a_dataset(world):
    table, df = world.built[T.CORE], world.core
    est = core_where(df, method=rc.ESTIMATE, quantity="theta_P", mechanism="M_unrel", window=0.1)
    keys = ["replicate", "pair"]
    for a, b in ((ORACLE, SPLIT), (SPLIT, INSAMPLE)):
        j = est[est["mode"] == a].merge(est[est["mode"] == b], on=keys, suffixes=("_a", "_b"))
        quantity = "shift_" + f"{a}_to_{b}".replace("-", "_")
        for pair_set in T.PAIR_SETS:
            use = j[(j["primary_set_a"] == 1) & (j["primary_set_b"] == 1)] if pair_set == T.SCREENED else j
            for profile in dsg.PROFILES + (dsg.POOLED,):
                sub = use if profile == dsg.POOLED else use[use["profile_a"] == profile]
                per = dataset_means(sub, sub["estimate_b"] - sub["estimate_a"], range(4))
                found = table[(table["quantity"] == quantity) & (table["mechanism"] == "M_unrel")
                              & (table["profile"] == profile) & (table["pair_set"] == pair_set)
                              & (table["Lambda"] == 0.1)]
                if not per.size:
                    assert len(found) == 0
                    continue
                row = found.iloc[0]
                assert len(found) == 1 and row["mode"] == b and row["method"] == rc.ESTIMATE
                assert (row["n"], row["n_values"]) == (per.size, len(sub))
                assert row["value"] == pytest.approx(per.mean())
                if per.size > 1:
                    assert (row["value_lo"], row["value_hi"]) == pytest.approx(intervals.mean_interval(per)[1:])
    assert set(table.loc[table["quantity"].str.startswith("shift"), "quantity"]) == {
        "shift_oracle_to_gene_split", "shift_gene_split_to_in_sample"}


def test_ofat9_has_a_row_per_library_and_call_rates_for_m_flat(world):
    table, df = world.built[T.OFAT], world.ofat9
    assert set(table["library"]) == set(dsg.LIBRARIES) and set(table["mode"]) == {SPLIT}
    for lib in dsg.LIBRARIES:
        sub = core_where(df, method="M3", library=lib, mechanism="M_flat", window=0.05, bandwidth=0.05)
        row = pick(table, quantity=T.REJECTION, method="M3", library=lib, mechanism="M_flat", Lambda=0.05,
                   pair_set=T.SCREENED)
        same(row, pooled(*tallies(sub, "decision", range(3)), "sim.leadlag.ofat9.mechanism=M_flat.mcboot.ofat")
             | {"kind": T.CALL_RATE, "label": "", "design": "ofat9"})
        assert row[[f"p_d{q}" for q in T.DECILES]].isna().all()
    events = set()
    for lib in dsg.LIBRARIES:
        sub = core_where(df, method="M6", quantity="theta_P", library=lib, mechanism="M_ident", profile="sigmoid",
                         window=0.2)
        row = pick(table, quantity=T.REJECTION, method="M6", estimand="theta_P", library=lib, mechanism="M_ident",
                   profile="sigmoid", Lambda=0.2, pair_set=T.ALL)
        same(row, pooled(*tallies(sub, "decision", range(3)),
                         "sim.leadlag.ofat9.profile=sigmoid,mechanism=M_ident.mcboot.ofat") | {"n_tests": 6})
        events.add(tuple(sub["decision"].tolist()))
    assert len(events) == 2                             # the two libraries have their own decisions
    cover = pick(table, quantity=T.NON_COVERAGE, method="M6", estimand="theta_P", library="lib_all",
                 mechanism="M_flat", Lambda=0.2, pair_set=T.ALL)
    assert cover["kind"] == "call rate (the truth is 0 by convention)" and cover["label"] == ""
    core_flat = pick(world.built[T.CORE], quantity=T.NON_COVERAGE, method="M6", estimand="theta_P", mode=SPLIT,
                     mechanism="M_flat", Lambda=0.2, pair_set=T.ALL)
    assert core_flat["kind"] == "non-coverage of the oriented truth" and core_flat["label"] != ""


def test_size_formula_rows_compare_the_mean_prediction_with_the_simulated_rate(world):
    table, df = world.built[T.SIZE_FORMULA], world.core
    assert len(table) == 3 * 8 and set(table["design"]) == {"core"}        # per window: 2 + 4 + 2 comparisons
    assert set(map(tuple, table[["mechanism", "curves"]].drop_duplicates().values)) == {
        ("M_flat", "unrelated"), ("M_unrel", "unrelated"), ("M_ident", "related")}
    inside = []
    for _, row in table.iterrows():
        mech, prof, h, lam = row["mechanism"], row["profile"], row["h"], row["Lambda"]
        sf = core_where(df, method=rc.SIZE_FORMULA, mode=ORACLE, mechanism=mech, profile=prof, bandwidth=h, window=lam)
        sf = sf[sf["primary_set"] == 1]
        has = sf[sf["status"] == "decided"]
        assert (row["n_pred"], row["n_no_pred"]) == (len(has), len(sf) - len(has))
        assert row["pred"] == pytest.approx(has["estimate"].mean())
        m3 = core_where(df, method="M3", mode=ORACLE, mechanism=mech, profile=prof, bandwidth=h, window=lam)
        m3 = m3[m3["primary_set"] == 1]
        expected = pooled(*tallies(m3, "decision", range(4)),
                          f"sim.leadlag.core.{dsg.cell_id(mech, prof)}.mcboot.size_formula")
        same(row, expected)
        if math.isnan(expected["lo"]):
            assert pd.isna(row["inside"])
        else:
            inside.append(bool(row["inside"]))
            assert row["inside"] == (expected["lo"] <= row["pred"] <= expected["hi"])
    assert len(inside) > 5
    gone = pick(table, mechanism="M_unrel", profile="sigmoid", h=0.05, Lambda=0.1)
    screened = core_where(df, method=rc.SIZE_FORMULA, replicate=1, pair=4, window=0.1, bandwidth=0.05)
    assert gone["n_no_pred"] == int(screened["primary_set"].iloc[0])        # the pair without a prediction


# ----------------------------------------------------------------------------
# sim_leadlag_mimic
# ----------------------------------------------------------------------------

M7_SPLIT = {"design": "mimic_B_plasma", "mode": SPLIT, "method": "M7", "curves": rmm.ADJUSTED}
ALL_REPS, FIRST_REPS = MIMIC_REPS, MIMIC_REPS[:3]


def mimic_where(df: pd.DataFrame, **where) -> pd.DataFrame:
    return core_where(df, **where)


def test_mimic_non_coverage_per_cell_per_pool_and_per_reference(world):
    table, df = world.built[T.MIMIC], world.mimic
    m7 = mimic_where(df, method="M7", mode=SPLIT, window=0.1)
    cell = m7[(m7["mechanism"] == "M_aff") & (m7["profile"] == "pulse") & (m7["primary_set"] == 1)]
    x, m, _ = tallies(cell, "not_covered", ALL_REPS)
    f = np.array(cell_counts(df, 5, 0.1, ALL_REPS, "M_aff", "pulse")["n_failed"])    # a cell of entry 5: the failed
    assert f.tolist() == [0, 0, 0, 0, 1]                                             # run by design membership
    row = pick(table, **M7_SPLIT, quantity=T.NON_COVERAGE, reference="kish", Lambda=0.1, pair_set=T.SCREENED,
               mechanism="M_aff", profile="pulse")
    same(row, pooled(x, m, f, "sim.leadlag.mimic_B_plasma.profile=pulse,mechanism=M_aff.mcboot.mimic")
         | {"cell": "profile=pulse,mechanism=M_aff", "pool": "", "halves": "donor", "class": "D", "level": 0.05,
            "kind": "non-coverage of the oriented truth", "estimand": "theta_P"})
    assert row["n_not_estimable"] == int((cell["estimable"] == 0).sum())
    pool = m7[m7["pool_delay0"] == 1]
    x, m, _ = tallies(pool, "not_covered", ALL_REPS)
    f = np.array(cell_counts(df, 5, 0.1, ALL_REPS)["n_failed"])
    delay0 = sum(mech in dsg.DELAY0 for mech, _ in MIMIC_PAIRS)
    row = pick(table, **M7_SPLIT, quantity=T.NON_COVERAGE, reference="kish", Lambda=0.1, pair_set=T.SCREENED,
               pool="delay0")
    same(row, pooled(x, m, f, "sim.leadlag.mimic_B_plasma.pool=delay0.mcboot.mimic")
         | {"cell": dsg.POOL_DELAY0, "profile": dsg.POOLED, "mechanism": "", "class": "D"})
    # the dataset without a run: its delay-0 pairs are failed tests of the row, as in the switch table
    assert (row["R"], row["n_untestable"], row["n_failed"], row["n_decided"]) == (5, 0, delay0, 4)
    assert row["n_not_estimable"] == 1 and row["label"] == summary.class_wording(
        summary.coverage_label(row["lo"], row["hi"], scale="non_coverage"), "D", 4)
    every = m7[m7["delay0"] == 1]
    row = pick(table, **M7_SPLIT, quantity=T.NON_COVERAGE, reference="kish", Lambda=0.1, pair_set=T.ALL,
               pool="delay0")
    same(row, pooled(*tallies(every[every["truth_defined"] == 1], "not_covered", ALL_REPS),
                     "sim.leadlag.mimic_B_plasma.pool=delay0.mcboot.mimic") | {"class": "X"})
    assert (row["n_untestable"], row["n_failed"]) == (1, 0)     # no rule cell: the rows of the failed run have no
                                                                # truth and are not read; the dataset has no test
    for ref in rmm.COMPARATORS:
        row = pick(table, **M7_SPLIT, quantity=T.NON_COVERAGE, reference=ref, Lambda=0.1, pair_set=T.SCREENED,
                   pool="delay0")
        same(row, pooled(*tallies(pool, f"not_covered_{ref}", ALL_REPS),
                         "sim.leadlag.mimic_B_plasma.pool=delay0.mcboot.mimic") | {"class": "X"})
        row = pick(table, **M7_SPLIT, quantity=T.REJECTION, reference=ref, Lambda=0.1, pair_set=T.SCREENED,
                   pool="delay0")
        assert row["n_events"] == int((pool[f"decision_{ref}"] == 1).sum())
    oracle = pick(table, design="mimic_B_plasma", mode=ORACLE, method="M7", quantity=T.NON_COVERAGE,
                  reference="kish", Lambda=0.1, pair_set=T.SCREENED, pool="delay0")
    assert oracle["class"] == "X" and oracle["R"] == 5
    full = pick(table, design="fullmimic_B_plasma", method="M7", quantity=T.NON_COVERAGE, reference="kish",
                Lambda=0.1, pair_set=T.SCREENED, pool="delay0")
    sub = mimic_where(world.full, method="M7", window=0.1, pool_delay0=1.0)
    x, m, _ = tallies(sub, "not_covered", (0, 1, 2))
    same(full, pooled(x, m, np.array(cell_counts(world.full, 5, 0.1, (0, 1, 2))["n_failed"]),
                      "sim.leadlag.fullmimic_B_plasma.pool=delay0.mcboot.mimic") | {"class": "D"})
    cell = pick(table, design="fullmimic_B_plasma", method="M7", quantity=T.NON_COVERAGE, reference="kish",
                Lambda=0.1, pair_set=T.SCREENED, mechanism="M_ident", profile="sigmoid")
    assert cell["class"] == "X"                         # only the pooled cell of the full-size design is read


def test_mimic_landmark_pool_rows_of_m8_and_the_monotone_truths_of_m9(world):
    table, df = world.built[T.MIMIC], world.mimic
    m8 = mimic_where(df, method="M8", mode=SPLIT, window=0.2)
    base = {"design": "mimic_B_plasma", "mode": SPLIT, "method": "M8", "quantity": T.NON_COVERAGE, "Lambda": 0.2,
            "pair_set": T.SCREENED}
    pool = m8[m8["pool_landmark"] == 1]
    row = pick(table, **base, pool="landmark", profile=dsg.POOLED)
    x, m, _ = tallies(pool, "not_covered", ALL_REPS)
    f = np.array(cell_counts(df, 6, 0.2, ALL_REPS)["n_failed"])  # entry 6: the pulse pairs of the failed run
    assert f.tolist() == [0, 0, 0, 0, sum(mech in dsg.DELAY0 and prof == "pulse" for mech, prof in MIMIC_PAIRS)]
    same(row, pooled(x, m, f, "sim.leadlag.mimic_B_plasma.pool=landmark.mcboot.mimic")
         | {"cell": dsg.POOL_LANDMARK, "class": "D", "estimand": "theta_S", "reference": "kish"})
    assert not ((table["method"] == "M8") & (table["pool"] == "delay0")).any()
    assert len(table[(table["method"] == "M8") & (table["pool"] == "landmark") & (table["profile"] == "sigmoid")]) == 0
    veto = pick(table, **base, pool="", mechanism="M_ident", profile="pulse")
    x, m, _ = tallies(pool[pool["mechanism"] == "M_ident"], "not_covered", ALL_REPS)
    same(veto, pooled(x, m, np.array(cell_counts(df, 6, 0.2, ALL_REPS, "M_ident", "pulse")["n_failed"]),
                      "sim.leadlag.mimic_B_plasma.profile=pulse,mechanism=M_ident.mcboot.mimic") | {"class": "D"})
    other = pick(table, **base, pool="", mechanism="M_del005", profile="pulse")
    assert other["class"] == "X"                        # not a delay-0 mechanism: no rule reads it
    m9 = table[(table["method"] == "M9") & (table["quantity"] == T.NON_COVERAGE)]
    assert set(m9["profile"]) == {"sigmoid", dsg.POOLED} and m9["Lambda"].isna().all()
    sub = mimic_where(df, method="M9", mode=ORACLE, delay0=1.0)
    row = pick(m9, design="mimic_B_plasma", mode=ORACLE, pool="delay0", pair_set=T.ALL)
    same(row, pooled(*tallies(sub[sub["both_monotone_true"] == 1], "not_covered", ALL_REPS),
                     "sim.leadlag.mimic_B_plasma.pool=delay0.mcboot.mimic") | {"kind": "non-coverage of the truth"})


def test_mimic_rejection_of_the_truth_counts_a_pair_that_is_not_estimable(world):
    table, df = world.built[T.MIMIC], world.mimic
    pool = mimic_where(df, method="M7", mode=SPLIT, window=0.1, pool_delay0=1.0)
    assert (pool["estimable"] == 0).sum() == 1
    for token, level in (("005", 0.005), ("001", 0.001)):
        sub = pool.assign(_e=np.where(pool["estimable"] == 0, 1.0, pool[f"reject_truth_{token}"]))
        row = pick(table, **M7_SPLIT, quantity=T.TRUTH_REJECTION, level=level, Lambda=0.1, pair_set=T.SCREENED,
                   pool="delay0")
        same(row, pooled(*tallies(sub, "_e", ALL_REPS), "sim.leadlag.mimic_B_plasma.pool=delay0.mcboot.mimic")
             | {"label": "", "kind": "rejection rate of the oriented truth", "class": "X"})
    assert pick(table, **M7_SPLIT, quantity=T.TRUTH_REJECTION, level=0.001, Lambda=0.1, pair_set=T.SCREENED,
                pool="delay0")["n_events"] == 1         # the pair that is not estimable
    assert set(table.loc[table["quantity"] == T.TRUTH_REJECTION, "level"]) == {0.005, 0.001}
    assert set(table.loc[table["quantity"] == T.TRUTH_REJECTION, "method"]) == {"M7", "M8", "M9"}


def test_mimic_rows_of_the_first_100_rule_have_their_own_datasets(world):
    table, df = world.built[T.MIMIC], world.mimic
    for method, event, quantity in (("M6", "not_covered", T.NON_COVERAGE), ("M3", "decision", T.REJECTION),
                                    ("M6", "decision", T.REJECTION)):
        sub = mimic_where(df, method=method, mode=ORACLE, window=0.05, pool_delay0=1.0)
        assert set(sub["replicate"]) == set(FIRST_REPS)
        row = pick(table, design="mimic_B_plasma", mode=ORACLE, method=method, quantity=quantity, Lambda=0.05,
                   pair_set=T.SCREENED, pool="delay0")
        same(row, pooled(*tallies(sub, event, FIRST_REPS), "sim.leadlag.mimic_B_plasma.pool=delay0.mcboot.mimic")
             | {"R": 3, "reference": "", "halves": "", "class": "X"})
    kinds = table[(table["method"] == "M3") & (table["quantity"] == T.REJECTION) & (table["mode"] == ORACLE)]
    assert set(kinds.loc[kinds["mechanism"] == "M_flat", "kind"]) == {T.CALL_RATE}
    assert set(kinds.loc[kinds["pool"] == "delay0", "kind"]) == {
        "size against H0_sym and 'no delay' (the delay-0 pairs)"}
    assert set(kinds.loc[kinds["mechanism"] == "M_del005", "kind"]) == {T.POWER}
    assert (kinds.loc[kinds["mechanism"] == "M_aff", "kind"] == "size against 'no delay'").all()


def test_mimic_median_variance_ratio_with_its_dataset_bootstrap(world):
    table, df = world.built[T.MIMIC], world.mimic
    sub = mimic_where(df, method="M6", mode=SPLIT, window=0.2, delay0=1.0)
    per = [sub.loc[sub["replicate"] == r, "v_ratio"].to_numpy(dtype=float) for r in FIRST_REPS]
    loop = loop_bootstrap("sim.leadlag.mimic_B_plasma.pool=delay0.mcboot.mimic", 3,
                          lambda i: float(np.median(np.concatenate([per[k] for k in i]))))
    row = pick(table, design="mimic_B_plasma", mode=SPLIT, quantity=T.V_RATIO, Lambda=0.2, pair_set=T.ALL,
               pool="delay0")
    same(row, {"value": float(np.median(np.concatenate(per))), "value_lo": loop[0], "value_hi": loop[1], "R": 3,
               "n": 3, "n_values": sum(p.size for p in per), "method": "M6", "kind": "median V_M7 / V_M6"})
    assert pd.isna(row["rate"]) and row["label"] == ""


def test_mimic_placebo_rows_pool_every_pair(world):
    table, df = world.built[T.MIMIC], world.mimic
    rows = table[table["mode"] == PLACEBO]
    assert set(rows["pool"]) == {"all"} and set(rows["cell"]) == {"pool=all"} and set(rows["R"]) == {3}
    label = "sim.leadlag.mimic_B_plasma.pool=all.mcboot.mimic"
    for curves, kind, labelled in ((rmm.UNADJUSTED, "size on the two-group placebo (truth 0)", True),
                                   (rmm.ADJUSTED, "rejection rate on the two-group placebo", False)):
        for method in ("M3", "M7"):
            sub = mimic_where(df, method=method, mode=PLACEBO, curves=curves, window=0.1)
            sub = sub[sub["primary_set"] == 1]
            row = pick(rows, quantity=T.REJECTION, method=method, curves=curves, Lambda=0.1, pair_set=T.SCREENED,
                       reference="kish" if method == "M7" else "")
            same(row, pooled(*tallies(sub, "decision", FIRST_REPS), label) | {"kind": kind, "class": "X"})
            assert (row["label"] != "") == labelled and row["n_tests"] == 3 * 7
        sub = mimic_where(df, method="M7", mode=PLACEBO, curves=curves, window=0.1)
        for quantity, event in ((T.NON_COVERAGE, "not_covered"), (T.EXPECTED_NON_COVERAGE, "not_covered_expected")):
            row = pick(rows, quantity=quantity, method="M7", curves=curves, Lambda=0.1, pair_set=T.ALL)
            same(row, pooled(*tallies(sub, event, FIRST_REPS), label))
            assert row["label"] != "" and row["n_tests"] == 3 * 8
        per = dataset_means(sub, sub["theta_expected"].abs(), FIRST_REPS)
        row = pick(rows, quantity=T.EXPECTED_SIZE, method="M7", curves=curves, Lambda=0.1, pair_set=T.ALL)
        assert row["value"] == pytest.approx(per.mean()) and (row["value"] == 0) == (curves == rmm.UNADJUSTED)
    assert not rows["quantity"].isin([T.S_DIFFERS, T.BIAS, T.V_RATIO]).any()


def test_mimic_errors_orientation_type_s_and_shift(world):
    table, df = world.built[T.MIMIC], world.mimic
    base = {"design": "mimic_B_plasma", "mode": ORACLE, "pair_set": T.ALL, "mechanism": "M_del005",
            "profile": "pulse"}
    m7 = mimic_where(df, method="M7", mode=ORACLE, mechanism="M_del005", window=0.05)
    per = dataset_means(m7, m7["estimate"] - m7["truth_oriented"], ALL_REPS)
    row = pick(table, **base, method="M7", quantity=T.BIAS, estimand="theta_P", Lambda=0.05)
    same(row, dict(zip(("value", "value_lo", "value_hi"), intervals.mean_interval(per))) | {"n": 5, "R": 5})
    same_sign = m7[m7["s_differs"] == 0]
    per = dataset_means(same_sign, same_sign["peak_lag"] - same_sign["peak_lag_true"], ALL_REPS)
    row = pick(table, **base, method="M7", quantity=T.BIAS, estimand="peak_lag", Lambda=0.05)
    assert row["value"] == pytest.approx(per.mean()) and row["n_values"] == len(same_sign)
    assert pick(table, **base, method="M7", quantity=T.SMOOTHING, estimand="peak_lag", Lambda=0.05)["value"] == \
        pytest.approx(0.01)
    cell = "sim.leadlag.mimic_B_plasma.profile=pulse,mechanism=M_del005.mcboot.mimic"
    row = pick(table, **base, method="M7", quantity=T.S_DIFFERS, Lambda=0.05)
    same(row, pooled(*tallies(m7, "s_differs", ALL_REPS, decided=False), cell))
    at = mimic_where(df, method="M7", mode=ORACLE, mechanism="M_del005", window=0.1)
    row = pick(table, **base, method="M7", quantity=T.SCREEN_SHARE)
    same(row, pooled(*tallies(at, "screened", ALL_REPS, decided=False), cell))
    hit = m7[m7["decision"] == 1]
    row = pick(table, **base, method="M7", quantity=T.TYPE_S, Lambda=0.05, reference="kish")
    x, m, _ = tallies(hit, "sign_error", ALL_REPS, decided=False)
    same(row, pooled(x, m, np.zeros(5, dtype=int), cell))
    both = mimic_where(df, method="M7", mechanism="M_del005", window=0.2)
    j = both[both["mode"] == ORACLE].merge(both[both["mode"] == SPLIT], on=["replicate", "pair"], suffixes=("_a", "_b"))
    j = j[j["status_b"] == "decided"]
    per = dataset_means(j, j["estimate_b"] - j["estimate_a"], ALL_REPS)
    row = pick(table, design="mimic_B_plasma", mode=SPLIT, quantity="shift_oracle_to_gene_split", Lambda=0.2,
               pair_set=T.ALL, mechanism="M_del005", profile="pulse")
    assert row["value"] == pytest.approx(per.mean()) and (row["n"], row["R"], row["method"]) == (4, 5, "M7")
    assert len(table[(table["design"] == "fullmimic_B_plasma") & table["quantity"].str.startswith("shift")]) == 0


# ----------------------------------------------------------------------------
# sim_leadlag_m10
# ----------------------------------------------------------------------------


def clopper_pearson(x: int, n: int) -> tuple[float, float]:
    lower = 0.0 if x == 0 else float(stats.beta.ppf(0.025, x, n - x + 1))
    upper = 1.0 if x == n else float(stats.beta.ppf(0.975, x + 1, n - x))
    return lower, upper


def test_m10_rejection_at_both_levels_with_clopper_pearson_limits_and_labels(world):
    table, df = world.built[T.M10], world.m10["H0_null"]
    base = {"cell": "H0_null", "mode": SPLIT, "method": "M10", "Lambda": 0.1, "quantity": T.REJECTION}
    for level, x in ((0.05, 4), (0.025, 2)):            # p <= level on the stored p-values
        assert x == sum(p <= level for p in NULL_P)
        row = pick(table, **base, level=level)
        lower, upper = clopper_pearson(x, 6)
        same(row, {"R": 6, "n_decided": 6, "n_untestable": 0, "n_failed": 0, "n_events": x, "rate": x / 6,
                   "lo": lower, "hi": upper, "kind": T.SIZE, "class": "D"})
    row = pick(table, **base, level=0.05)
    assert row["label"] == "anti-conservative" and row["claim"] == T.ANTI and row["p_calibrated"] == 0.0
    assert row[[f"p_d{q}" for q in T.DECILES]].to_numpy(dtype=float) == pytest.approx(
        np.quantile(NULL_P, np.arange(1, 10) / 10))
    holm = pick(table, **base, level=0.025)
    assert holm["label"] == "" and holm["claim"] == "" and pd.isna(holm["p_d10"])
    lost = pick(table, **dict(base, Lambda=0.2), level=0.05)       # the failed test is left out of the rate
    sub = df[(df["method"] == "M10") & (df["mode"] == SPLIT) & (df["window"] == 0.2)]
    ok = sub[sub["status"] == "decided"]
    x = int((ok["decision"] == 1).sum())
    same(lost, {"R": 6, "n_decided": 6, "n_failed": 1, "n_events": x, "rate": x / 5}
         | dict(zip(("lo", "hi"), clopper_pearson(x, 5))))
    assert lost["label"] == summary.class_wording(summary.bradley_label(lost["lo"], lost["hi"]), "D", 5)
    assert lost["claim"] == (T.NOT_ANTI if lost["lo"] <= 0.075 else T.ANTI)
    oracle = pick(table, cell="H0_null", mode=ORACLE, method="M10u", Lambda=0.05, quantity=T.REJECTION, level=0.05)
    sub = df[(df["method"] == "M10u") & (df["mode"] == ORACLE) & (df["window"] == 0.05)]
    assert oracle["class"] == "P" and oracle["n_events"] == int((sub["decision"] == 1).sum())
    assert oracle["label"] == summary.class_wording(summary.bradley_label(oracle["lo"], oracle["hi"]), "P", 6)
    alt = world.m10["H1_0.02"]
    for name in T.M10_TESTS:
        sub = alt[(alt["method"] == name) & (alt["mode"] == SPLIT) & (alt["window"] == 0.05)]
        for level in (0.05, 0.025):
            row = pick(table, cell="H1_0.02", mode=SPLIT, method=name, Lambda=0.05, quantity=T.REJECTION, level=level)
            x = int((sub["p_value"] <= level).sum())
            same(row, {"R": 4, "n_events": x, "kind": T.POWER, "label": "", "claim": ""}
                 | dict(zip(("lo", "hi"), clopper_pearson(x, 4))))
    assert set(table["cell"]) == {"H0_null", "H1_0.02"}
    assert set(table.loc[table["quantity"] == T.REJECTION, "method"]) == set(T.M10_TESTS)


def test_m10_coverage_of_each_truth_and_of_the_cell_mean(world):
    table, df = world.built[T.M10], world.m10["H0_null"]
    for mode, lam in ((ORACLE, 0.05), (SPLIT, 0.2)):
        truth = df[(df["method"] == "M10") & (df["mode"] == mode) & (df["window"] == lam)]["truth_T"]
        centre = float(truth.dropna().mean())
        for name, quantity in T.COVERAGE.items():
            sub = df[(df["method"] == name) & (df["mode"] == mode) & (df["window"] == lam)]
            judged = sub[sub["covers"].notna()]
            x, n = int((judged["covers"] == 1).sum()), len(judged)
            row = pick(table, cell="H0_null", mode=mode, method="M10", Lambda=lam, quantity=quantity)
            same(row, {"R": 6, "n_decided": n, "n_untestable": 6 - n, "n_failed": 0, "n_events": x, "rate": x / n}
                 | dict(zip(("lo", "hi"), clopper_pearson(x, n))))
            assert row["label"] == summary.class_wording(summary.coverage_label(row["lo"], row["hi"]),
                                                         "P" if mode == ORACLE else "D", n)
            assert pd.isna(row["level"]) and pd.isna(row["value"])
            x = int(((sub["lower"] <= centre) & (centre <= sub["upper"])).sum())
            row = pick(table, cell="H0_null", mode=mode, method="M10", Lambda=lam, quantity=quantity + T.CELL_MEAN)
            same(row, {"R": 6, "n_decided": 6, "n_events": x, "value": centre}
                 | dict(zip(("lo", "hi"), clopper_pearson(x, 6))))
    row = pick(table, cell="H0_null", mode=ORACLE, method="M10", Lambda=0.05, quantity="coverage_pigeonhole")
    assert row["n_untestable"] == 1                     # a decided interval of a dataset without a truth


def test_m10_means_and_shares_over_datasets(world):
    table, df = world.built[T.M10], world.m10["H1_0.02"]
    sub = df[(df["method"] == "M10") & (df["mode"] == SPLIT) & (df["window"] == 0.2)]
    for quantity, values in (("mean_T", sub["T"]), ("mean_Theta_TF", sub["Theta_TF"]),
                             ("mean_Theta_decoy", sub["Theta_decoy"]), ("mean_truth_T", sub["truth_T"]),
                             (T.EVALUABLE_SHARE, sub["n_screened"] / 292), (T.STATISTIC_SHARE, sub["J"] / 292)):
        v = values.to_numpy(dtype=float)
        row = pick(table, cell="H1_0.02", mode=SPLIT, method="M10", Lambda=0.2, quantity=quantity)
        half = 1.96 * v.std(ddof=1) / math.sqrt(4)
        same(row, {"R": 4, "n": 4, "value": v.mean(), "value_lo": v.mean() - half, "value_hi": v.mean() + half})
    null = pick(table, cell="H0_null", mode=SPLIT, method="M10", Lambda=0.2, quantity="mean_T")
    assert (null["R"], null["n"]) == (6, 5)             # the failed test has no statistic


# ----------------------------------------------------------------------------
# The switch tables
# ----------------------------------------------------------------------------


def test_switch_paired_holds_the_m10_decisions_of_the_gene_split_mode(world):
    table = world.built[T.SWITCH_PAIRED]
    expected = []
    for name in ("H0_null", "H1_0.02"):
        df = world.m10[name]
        sub = df[(df["method"] == "M10") & (df["mode"] == SPLIT)].sort_values(["replicate", "window"])
        for _, r in sub.iterrows():
            bad = r["status"] != "decided"
            expected.append((name, int(r["replicate"]), float(r["window"]), None if bad else int(r["decision"]),
                             int(bad)))
    assert len(table) == (6 + 4) * 3 == len(expected)
    got = [(c, int(r), float(w), None if pd.isna(d) else int(d), int(f)) for c, r, w, d, f in table.itertuples(
        index=False)]
    assert got == expected and sum(f for *_, f in got) == 1
    assert [t for t in got if t[4]] == [("H0_null", 3, 0.2, None, 1)]
    assert [t[3] for t in got if t[0] == "H0_null" and t[2] == 0.1] == [1, 1, 1, 1, 0, 0]


def cell_counts(df: pd.DataFrame, entry: int, window: float, reps, mech=None, prof=None) -> dict:
    """x, m, n_not_estimable, n_failed and n_no_truth per dataset of a pooled cell of entry 5 or 6, by a plain loop
    over the records and in other terms than the module's: a dataset whose gene-split run failed is known by the
    status of its ``dataset`` row and gives the pairs of the cell by the pair layout (the delay-0 pairs; entry 6:
    those with a pulse design TF); a test is a decided row of the pool whose truth is defined."""
    method, flag_column = ("M7", "pool_delay0") if entry == 5 else ("M8", "pool_landmark")
    layout = [i for i, (m, p) in enumerate(MIMIC_PAIRS) if m in dsg.DELAY0 and mech in (None, m) and prof in (None, p)]
    by_design = [i for i in layout if entry == 5 or MIMIC_PAIRS[i][1] == "pulse"]
    runs = df[(df["method"] == rmm.DATASET) & (df["mode"] == SPLIT)].set_index("replicate")["status"]
    here = df[(df["method"] == method) & (df["mode"] == SPLIT) & (df["window"] == window)
              & (df["curves"] == rmm.ADJUSTED) & df["pair"].isin(layout)]
    out = {k: [] for k in ("x", "m", "n_not_estimable", "n_failed", "n_no_truth")}
    for r in reps:
        if runs[r] != "decided":                        # no run: no screen outcome, every pair of the design fails
            counts = (0, len(by_design), 0, len(by_design), 0)
        else:
            pool = here[(here["replicate"] == r) & (here[flag_column] == 1)]
            decided = pool[pool["status"] == "decided"]
            judged = decided[decided["truth_defined"] == 1]
            failed = len(pool) - len(decided)
            counts = (int((judged["not_covered"] == 1).sum()), len(judged) + failed,
                      int((judged["estimable"] == 0).sum()), failed, len(decided) - len(judged))
        for name, value in zip(out, counts):
            out[name].append(value)
    return out


SWITCH_CELLS = (
    [(5, "pool", "named", "mimic_B_plasma", None, None)]
    + [(5, f"{m}.{p}", "veto", "mimic_B_plasma", m, p) for p in dsg.PROFILES for m in dsg.DELAY0]
    + [(5, "fullmimic", "veto", "fullmimic_B_plasma", None, None), (6, "landmark_pool", "named", "mimic_B_plasma",
                                                                    None, None)]
    + [(6, f"{m}.pulse", "veto", "mimic_B_plasma", m, "pulse") for m in dsg.DELAY0]
    + [(6, "landmark_sigmoid", "reported", "mimic_B_plasma", None, "sigmoid")])


def test_switch_pooled_counts_of_every_cell_dataset_and_window(world):
    table = world.built[T.SWITCH_POOLED]
    assert list(map(tuple, table[["entry", "cell_id", "role", "design"]].drop_duplicates().values)) == [
        c[:4] for c in SWITCH_CELLS]
    seen = 0
    for entry, cell, role, name, mech, prof in SWITCH_CELLS:
        df, reps = (world.mimic, MIMIC_REPS) if name == "mimic_B_plasma" else (world.full, (0, 1, 2))
        rows = table[(table["entry"] == entry) & (table["cell_id"] == cell)]
        assert rows["replicate"].tolist() == [r for r in reps for _ in W] and rows["window"].tolist() == list(W) * len(
            reps)                                       # every dataset has a row, by replicate and window
        for w in W:
            expected = cell_counts(df, entry, w, reps, mech, prof)
            got = rows[rows["window"] == w]
            for column, values in expected.items():
                assert got[column].tolist() == values, (entry, cell, w, column)
            seen += sum(expected["m"])
    assert seen > 100
    pool = table[(table["entry"] == 5) & (table["cell_id"] == "pool") & (table["window"] == 0.1)].set_index("replicate")
    delay0 = sum(m in dsg.DELAY0 for m, _ in MIMIC_PAIRS)
    assert pool.loc[NO_RUN, ["x", "m", "n_failed"]].tolist() == [0, delay0, delay0]    # by design membership
    assert pool.loc[1, "n_not_estimable"] == 1 and pool.loc[1, "x"] >= 1
    late = table[(table["entry"] == 5) & (table["cell_id"] == "pool") & (table["window"] == 0.2)].set_index("replicate")
    assert late.loc[2, "n_failed"] == int(world.mimic.query(
        "method == 'M7' and status == 'not finite' and pool_delay0 == 1").shape[0])    # a row without an estimate
    landmark = table[(table["entry"] == 6) & (table["window"] == 0.05)].set_index(["cell_id", "replicate"])
    pulse = sum(m in dsg.DELAY0 and p == "pulse" for m, p in MIMIC_PAIRS)
    assert landmark.loc[("landmark_pool", NO_RUN), ["m", "n_failed"]].tolist() == [pulse, pulse]
    assert landmark.loc[("landmark_sigmoid", NO_RUN), "m"] == 0 and (landmark.loc["landmark_sigmoid", "m"] == 0).all()
    assert landmark.loc[("M_hill02.pulse", 2), "m"] == 0        # its TF is not of landmark class in this dataset
    assert (table["x"] + table["n_failed"] <= table["m"]).all() and (table["n_not_estimable"] <= table["x"]).all()
    assert (table["n_no_truth"] == 0).all()             # every decided pool pair of these stores has a truth


def test_switch_inputs_sum_the_companion_tables(world):
    inputs, pooled_table, paired = (world.built[n] for n in (T.SWITCH_INPUTS, T.SWITCH_POOLED, T.SWITCH_PAIRED))
    four = inputs[inputs["entry"] == 4]
    assert four[["cell_id", "role"]].drop_duplicates().values.tolist() == [
        ["H0_null", "named"], ["H1_0.02", "named"], ["H0_null", "veto"]]
    assert four["window"].tolist() == list(W) * 3 and set(four["method"]) == {"M10"} and four["n_tests"].isna().all()
    for _, row in four.iterrows():
        sub = paired[(paired["cell"] == row["cell_id"]) & (paired["window"] == row["window"])]
        assert row[["R", "n_decided", "n_untestable", "n_failed", "n_events", "first_replicate",
                    "last_replicate"]].tolist() == [len(sub), len(sub), 0, int(sub["failed"].sum()),
                                                    int(sub["decision"].sum()), 0, len(sub) - 1]
    row = pick(four, cell_id="H0_null", role="named", window=0.2)
    assert (row["R"], row["n_failed"]) == (6, 1) and row["decision"] == T.SWITCH_DECISIONS[4]
    rest = inputs[inputs["entry"] != 4]
    assert list(map(tuple, rest[["entry", "cell_id", "role"]].drop_duplicates().values)) == [
        c[:3] for c in SWITCH_CELLS]
    assert len(rest) == 3 * len(SWITCH_CELLS) and len(inputs) == len(rest) + 9
    for _, row in rest.iterrows():
        sub = pooled_table[(pooled_table["entry"] == row["entry"]) & (pooled_table["cell_id"] == row["cell_id"])
                           & (pooled_table["window"] == row["window"])]
        full = row["cell_id"] == "fullmimic"
        assert row[["R", "n_decided", "n_untestable", "n_failed", "n_events", "n_tests", "first_replicate",
                    "last_replicate"]].tolist() == [
            len(sub), int((sub["m"] >= 1).sum()), int((sub["m"] == 0).sum()), int(sub["n_failed"].sum()),
            int(sub["x"].sum()), int(sub["m"].sum()), 0, 2 if full else 101]
        assert row["method"] == ("M7" if row["entry"] == 5 else "M8") and row["decision"] == T.SWITCH_DECISIONS[
            row["entry"]]
    assert T.switch_cell_id(dsg.rule_rows(4)[3]) == "H1_0.02"
    assert [T.switch_cell_id(r) for r in dsg.rule_rows(6)] == [c[1] for c in SWITCH_CELLS if c[0] == 6]


def mirrored(table: pd.DataFrame, entry: int, name: str, mech, prof, window: float) -> pd.DataFrame:
    """The rows of ``sim_leadlag_mimic`` that mirror a cell of entry 5 or 6 at a window (one, or none when the
    cell has no judged pair): the non-coverage in the gene-split mode over the screened pairs under the reference
    of the method."""
    method, pool = ("M7", "delay0") if entry == 5 else ("M8", "landmark")
    keep = ((table["design"] == name) & (table["mode"] == SPLIT) & (table["method"] == method)
            & (table["curves"] == rmm.ADJUSTED) & (table["reference"] == "kish") & (table["Lambda"] == window)
            & (table["quantity"] == T.NON_COVERAGE) & (table["pair_set"] == T.SCREENED))
    if mech is None:                                    # a pool: both profiles, or its pairs with one profile
        keep &= (table["pool"] == pool) & (table["profile"] == (prof or dsg.POOLED))
    else:
        keep &= (table["pool"] == "") & (table["mechanism"] == mech) & (table["profile"] == prof)
    return table[keep.to_numpy()]


def check_mirrored_rows(built: dict, records: dict) -> int:
    """Every row of the mimic table that mirrors a rule cell against the switch tables and against counts formed
    here: the failed and the untestable datasets of the switch table, the events, and the decided tests."""
    table, inputs = built[T.MIMIC], built[T.SWITCH_INPUTS]
    seen = 0
    for entry, cell, role, name, mech, prof in SWITCH_CELLS:
        if name not in records:
            continue
        df, reps = records[name]
        for w in W:
            c = {k: np.array(v) for k, v in cell_counts(df, entry, w, reps, mech, prof).items()}
            switch = pick(inputs, entry=entry, cell_id=cell, role=role, window=w)
            assert switch[["n_failed", "n_events", "n_tests", "n_untestable"]].tolist() == [
                c["n_failed"].sum(), c["x"].sum(), c["m"].sum(), (c["m"] == 0).sum()]
            rows = mirrored(table, entry, name, mech, prof, w)
            if (c["m"] - c["n_failed"]).sum() == 0 and not len(rows):
                continue                                # no decided test of the cell in any dataset: no table row
            assert len(rows) == 1, (entry, cell, w)
            row = rows.iloc[0]
            assert row[["n_failed", "n_untestable", "n_events", "n_tests", "n_not_estimable", "R"]].tolist() == [
                switch["n_failed"], switch["n_untestable"], switch["n_events"],
                switch["n_tests"] - switch["n_failed"], c["n_not_estimable"].sum(), len(reps)], (entry, cell, w)
            assert row["n_decided"] == ((c["m"] - c["n_failed"]) >= 1).sum()
            assert row["class"] == ("X" if role == "reported" else "D")
            seen += 1
    return seen


def test_the_rule_cells_of_the_mimic_table_count_failed_tests_as_the_switch_table(world):
    seen = check_mirrored_rows(world.built, {"mimic_B_plasma": (world.mimic, MIMIC_REPS),
                                             "fullmimic_B_plasma": (world.full, (0, 1, 2))})
    assert seen >= 3 * 12                               # the pool, its cells, the full-size pool, the landmark pool
    table = world.built[T.MIMIC]
    pool = mirrored(table, 5, "mimic_B_plasma", None, None, 0.2).iloc[0]
    delay0 = sum(m in dsg.DELAY0 for m, _ in MIMIC_PAIRS)
    assert pool["n_failed"] == delay0 + 1               # the run without an ordering, and a row without an estimate
    # T.rule_row names the cells: the reference of the method, screened pairs, the gene-split mode, adjusted curves
    P = T._Pairs("mimic_B_plasma", np.array(MIMIC_REPS), pd.DataFrame({"replicate": np.zeros(0, dtype=np.int64),
                                                                     "status": pd.Categorical([])}))
    key = {"mode": SPLIT, "curves": rmm.ADJUSTED, "method": "M7", "pool": "delay0", "profile": dsg.POOLED,
           "mechanism": "", "pair_set": T.SCREENED}
    found = P.rule_row(key, T.NON_COVERAGE, "kish")
    assert (found.entry, found.role, found.cell) == (5, "named", dsg.POOL_DELAY0)
    pulse = dict(key, method="M8", pool="", profile="pulse", mechanism="M_aff")
    assert (P.rule_row(pulse, T.NON_COVERAGE).entry, P.rule_row(pulse, T.NON_COVERAGE).role) == (6, "veto")
    assert P.rule_row(dict(key, method="M8", pool="landmark", profile="sigmoid"), T.NON_COVERAGE).role == "reported"
    for other in (dict(key, mode=ORACLE), dict(key, pair_set=T.ALL), dict(key, curves=rmm.UNADJUSTED),
                  dict(key, method="M7c"), dict(key, pool="all"), dict(pulse, mechanism="M_del005"),
                  dict(pulse, method="M7", profile="pulse", mechanism="M_del005")):
        assert P.rule_row(other, T.NON_COVERAGE, "kish") is None
    assert P.rule_row(key, T.REJECTION, "kish") is None and P.rule_row(key, T.NON_COVERAGE, "donors") is None


SECOND_REPS = (0, 1, 2, 100)            # three datasets of the first-100 rule; the gene-split run of dataset 1 failed
NO_TRUTH = ((0, SPLIT, 0, 0.1), (0, SPLIT, 3, 0.1), (2, SPLIT, 3, 0.1), (100, SPLIT, 3, 0.2))


@pytest.fixture(scope="module")
def second(tmp_path_factory) -> SimpleNamespace:
    """mimic_B_plasma with a failed gene-split run among the first 100 datasets (its M7, M6 and M3 rows carry the
    columns of the pair only) and four decided pool pairs without a truth (pair 0, and pair 3 with a pulse TF)."""
    root = tmp_path_factory.mktemp("c2_second") / "sim" / "leadlag"
    mimic = mimic_rows("mimic_B_plasma", SECOND_REPS, (ORACLE, SPLIT), seed=11, no_run=1, no_truth=NO_TRUTH)
    put(root, "mimic_B_plasma", None, [((0, 1), of(mimic, (0, 1))), ((2, 100), of(mimic, (2, 100)))])
    return SimpleNamespace(root=root, built=T.build(root, ["mimic_B_plasma"]), mimic=pd.DataFrame(mimic))


def test_a_decided_pool_pair_without_a_truth_is_no_test_of_a_rule(second):
    table, df = second.built[T.SWITCH_POOLED], second.mimic
    assert list(table.columns)[-1] == "n_no_truth" and str(table["n_no_truth"].dtype) == "Int64"
    blank = df[(df["method"].isin(["M7", "M8"])) & (df["status"] == "decided") & (df["truth_defined"] == 0)
               & (df["mode"] == SPLIT)]
    assert len(blank) == 4 + 3 and blank["not_covered"].isna().all()         # M7, and M8 of the pulse pair
    for entry, cell, role, name, mech, prof in SWITCH_CELLS:
        if name != "mimic_B_plasma":
            continue
        rows = table[(table["entry"] == entry) & (table["cell_id"] == cell)]
        for w in W:
            expected = cell_counts(df, entry, w, SECOND_REPS, mech, prof)
            for column, values in expected.items():
                assert rows.loc[rows["window"] == w, column].tolist() == values, (entry, cell, w, column)
    pool = table[(table["entry"] == 5) & (table["cell_id"] == "pool")].set_index(["window", "replicate"])
    assert pool.loc[0.1, "n_no_truth"].tolist() == [2, 0, 1, 0] and pool.loc[0.2, "n_no_truth"].tolist() == [0, 0, 0, 1]
    assert pool.loc[0.05, "n_no_truth"].sum() == 0
    landmark = table[(table["entry"] == 6) & (table["cell_id"] == "landmark_pool")].set_index(["window", "replicate"])
    assert landmark.loc[0.1, "n_no_truth"].tolist() == [1, 0, 1, 0]
    # such a pair is outside m: with it inside, and never inside x, the rule would count it as covered
    m7 = df[(df["method"] == "M7") & (df["mode"] == SPLIT) & (df["window"] == 0.1) & (df["pool_delay0"] == 1)]
    decided = [int(((m7["replicate"] == r) & (m7["status"] == "decided")).sum()) for r in SECOND_REPS]
    got = pool.loc[0.1]
    assert (got["m"] - got["n_failed"] + got["n_no_truth"]).tolist() == decided
    assert (got["m"] - got["n_failed"]).tolist() == [decided[0] - 2, 0, decided[2] - 1, decided[3]]
    assert (table["x"] + table["n_failed"] <= table["m"]).all()
    # the sums of the input table and the row of the summary table follow; the rules read the table by column
    # name: the added column changes nothing for them
    assert check_mirrored_rows(second.built, {"mimic_B_plasma": (df, SECOND_REPS)}) >= 3 * 10
    cell = rules.pooled_cell(table, 5, "pool", "named", 0.1)
    assert cell.columns["n_tests"] == int(got["m"].sum())
    assert cell.columns["x"] == int((got["x"] + got["n_failed"]).sum())
    same_cell = rules.pooled_cell(table.drop(columns="n_no_truth"), 5, "pool", "named", 0.1)
    assert same_cell.columns == cell.columns
    found = rules.evaluate({T.SWITCH_POOLED: table, T.SWITCH_INPUTS: second.built[T.SWITCH_INPUTS]})
    assert set(found) == {4, 5, 6} and found[5].detail is not None


def test_a_failed_gene_split_run_among_the_first_100_datasets(second):
    table, df = second.built[T.MIMIC], second.mimic
    first = SECOND_REPS[:3]
    gone = df[(df["replicate"] == 1) & (df["mode"] == SPLIT) & (df["method"] != rmm.DATASET)]
    assert set(gone["method"]) == {"M7", "M6", "M3"} and set(gone["status"]) == {rmm.NO_ORDERING}
    assert gone[["screened", "primary_set", "pool_delay0", "truth_defined", "estimate"]].isna().all().all()
    label = "sim.leadlag.mimic_B_plasma.pool=delay0.mcboot.mimic"
    delay0 = sum(m in dsg.DELAY0 for m, _ in MIMIC_PAIRS)
    base = {"design": "mimic_B_plasma", "mode": SPLIT, "Lambda": 0.05, "pool": "delay0"}
    for method in ("M3", "M6"):
        sub = mimic_where(df, method=method, mode=SPLIT, window=0.05, delay0=1.0)
        assert set(sub["replicate"]) == set(first)
        # every pair: the planned rows of the failed run are failed tests of the rejection rate ...
        row = pick(table, **base, method=method, quantity=T.REJECTION, pair_set=T.ALL)
        same(row, pooled(*tallies(sub, "decision", first), label) | {"R": 3, "class": "X"})
        assert (row["n_failed"], row["n_untestable"], row["n_decided"]) == (delay0, 0, 2)
        # ... the screened pairs: they have no screen outcome, so the dataset has no test of the row
        row = pick(table, **base, method=method, quantity=T.REJECTION, pair_set=T.SCREENED)
        same(row, pooled(*tallies(sub[sub["primary_set"] == 1], "decision", first), label) | {"R": 3})
        assert (row["n_failed"], row["n_untestable"], row["n_decided"]) == (0, 1, 2)
    # a rate against a truth does not read the rows of the failed run, which carry none
    sub = mimic_where(df, method="M6", mode=SPLIT, window=0.05, delay0=1.0)
    row = pick(table, **base, method="M6", quantity=T.NON_COVERAGE, pair_set=T.ALL)
    same(row, pooled(*tallies(sub[sub["truth_defined"] == 1], "not_covered", first), label) | {"R": 3})
    assert (row["n_failed"], row["n_untestable"]) == (0, 1)
    ratio = pick(table, **base, quantity=T.V_RATIO, pair_set=T.ALL)
    assert (ratio["R"], ratio["n"]) == (3, 2)
    # the M7 row of the rule cell counts the run by design membership, at every window
    for w in W:
        row = mirrored(table, 5, "mimic_B_plasma", None, None, w).iloc[0]
        assert row["n_failed"] >= delay0 and row["n_untestable"] == 0 and row["R"] == 4
    # the diagnostics: the failures by status, and R of the two-group rows is the datasets that have the placebo
    diag = second.built[T.DIAGNOSTICS]
    status = diag[(diag["quantity"] == "status") & (diag["mode"] == SPLIT)].set_index("item")
    for method in ("M7", "M6", "M3"):
        assert status.loc[f"{method}: {rmm.NO_ORDERING}", ["n", "x"]].tolist() == [1, len(MIMIC_PAIRS) * 3]
    assert status.loc[f"dataset: {rmm.NO_ORDERING}", ["n", "x", "R"]].tolist() == [1, 1, 4]
    placebo = diag[diag["mode"] == PLACEBO]
    assert len(placebo) and set(placebo["R"]) == {3} and set(diag.loc[diag["mode"] != PLACEBO, "R"]) == {4}
    same(pick(placebo, quantity="seconds", item="total"), {"R": 3, "n": 3, "total": 90.0})


def test_rows_with_the_status_untestable_are_neither_tests_nor_failures(tmp_path):
    root = tmp_path / "sim" / "leadlag"
    rows = core_rows("ofat4", range(3), (ORACLE,), seed=13)
    for row in rows:                                    # M12 without an interval: in two datasets, and for M_flat
        if row["method"] == "M12" and (row["replicate"] != 1 or row["mechanism"] == "M_flat"):
            row.update(status=rc.UNTESTABLE, lower=math.nan, upper=math.nan, decision=None, covers=None,
                       note=rc.FEW_DONORS)
    frame = core_frame(rows)
    put(root, "ofat4", None, [((0, 1, 2), frame)])
    built = T.build(root, ["ofat4"])
    table = built[T.OFAT]
    base = {"design": "ofat4", "mode": ORACLE, "method": "M12", "pair_set": T.ALL}
    for quantity, event in (("rejection_m12_rres", "decision"), (T.NON_COVERAGE, "not_covered")):
        row = pick(table, **base, quantity=quantity, mechanism="M_unrel", profile="pulse")
        sub = core_where(frame, method="M12", mechanism="M_unrel", profile="pulse", replicate=1)
        assert (row["R"], row["n_decided"], row["n_untestable"], row["n_failed"], row["n_tests"]) == (3, 1, 2, 0, 1)
        assert row["n_events"] == int((sub["covers"] == 0).sum() if event == "not_covered" else sub["decision"].sum())
        # a cell without any interval keeps its row: no test, no failure, no rate
        row = pick(table, **base, quantity=quantity, mechanism="M_flat")
        assert (row["R"], row["n_decided"], row["n_untestable"], row["n_failed"], row["n_tests"]) == (3, 0, 3, 0, 0)
        assert pd.isna(row["rate"]) and pd.isna(row["lo"])
    status = built[T.DIAGNOSTICS]
    status = status[status["quantity"] == "status"].set_index("item")
    assert status.loc["M12: untestable", ["n", "x"]].tolist() == [3, 2 * len(CORE_PAIRS) + 1]


# ----------------------------------------------------------------------------
# sim_leadlag_diagnostics and Tier 2
# ----------------------------------------------------------------------------


def test_diagnostics_summarise_each_quantity_per_design_and_mode(world):
    table = world.built[T.DIAGNOSTICS]
    row = pick(table, design="core", mode=SPLIT, quantity="auc")
    values = 0.8 + 0.01 * np.arange(4)
    same(row, {"R": 4, "n": 4, "mean": values.mean(), "sd": values.std(ddof=1), "min": 0.8, "median": 0.815,
               "max": 0.83, "library": "lib_nondom", "item": "", "cell": ""})
    assert pd.isna(row["hours"]) and pd.isna(row["x"])
    assert pick(table, design="core", mode=ORACLE, quantity="gap_flag")["mean"] == 0.5
    assert pick(table, design="core", mode=ORACLE, quantity="cramers_v_donor")["n"] == 3   # one has no value
    seconds = 1.5 + np.arange(4) + len(SPLIT)
    same(pick(table, design="core", mode=SPLIT, quantity="seconds", item="M3"),
         {"n": 4, "total": seconds.sum(), "hours": seconds.sum() / 3600, "mean": seconds.mean()})
    status = table[(table["design"] == "core") & (table["quantity"] == "status")].set_index(["mode", "item"])
    assert status.loc[(SPLIT, "M3: failed: LinAlgError"), ["n", "x"]].tolist() == [1, 8 * 3]
    assert status.loc[(ORACLE, "diagnostics: not finite"), ["n", "x"]].tolist() == [1, 1]
    assert status.loc[(ORACLE, "size_formula: not finite"), "x"] == 1
    wall = pick(table, design="core", quantity="wall_seconds")
    same(wall, {"R": 4, "n": 4, "total": 46.0, "hours": 46.0 / 3600, "item": "replicate"})
    assert pick(table, design="core", quantity="peak_rss")["max"] == 1003
    assert set(table.loc[table["design"] == "ofat9", "library"]) == set(dsg.LIBRARIES) | {""}
    mimic = table[table["design"] == "mimic_B_plasma"]
    same(pick(mimic, mode=SPLIT, quantity="auc"), {"R": 5, "n": 4, "mean": 0.9})
    same(pick(mimic, mode=SPLIT, quantity="gap_flag"), {"n": 4, "mean": 0.25})
    same(pick(mimic, mode=SPLIT, quantity="seconds", item="total"), {"n": 5, "total": 5 * 60.0 + 204})
    same(pick(mimic, mode=PLACEBO, quantity="seconds", item="total"), {"n": 3, "total": 90.0, "hours": 0.025})
    # R of the rows of the two-group placebo: the datasets of the first-100 rule, which alone have it
    assert set(mimic.loc[mimic["mode"] == PLACEBO, "R"]) == {3} and set(mimic.loc[mimic["mode"] != PLACEBO, "R"]) == {5}
    assert pick(mimic, mode=ORACLE, quantity="ordering_status", item="ok")[["n", "x"]].tolist() == [5, 5]
    assert pick(mimic, mode=SPLIT, quantity="ordering_status", item="ok")["x"] == 4
    lost = mimic[(mimic["quantity"] == "status") & (mimic["mode"] == SPLIT)].set_index("item")
    delay = len(MIMIC_PAIRS) * 3
    assert lost.loc[f"M7: {rmm.NO_ORDERING}", ["n", "x"]].tolist() == [1, delay]
    assert lost.loc[f"dataset: {rmm.NO_ORDERING}", "x"] == 1 and lost.loc["M7: not finite", "x"] == 1
    assert not {"pair", "estimate", "window", "delay0"} & set(mimic["quantity"])
    assert pick(table, design="mimic_mono_macro", quantity="n_cells")[["R", "n", "mean"]].tolist() == [50, 50, 4700.0]
    m10 = table[(table["design"] == "m10") & (table["cell"] == "H0_null")]
    same(pick(m10, mode=SPLIT, quantity="auc_flag"), {"R": 6, "n": 6, "mean": 1 / 6})
    same(pick(m10, mode=SPLIT, quantity="seconds", item="mode"), {"total": 6 * 5.0 + 15, "n": 6})
    same(pick(m10, mode="", quantity="seconds", item="generate"), {"total": 6 * 3.0 + 15})
    assert pick(m10, mode=SPLIT, quantity="status", item=f"M10: {r10.NO_PAIR}")[["n", "x"]].tolist() == [1, 1]
    assert pick(m10, mode=ORACLE, quantity="ordering_status", item="ok")["x"] == 6
    assert set(table.loc[table["design"] == "m10", "cell"]) == {"H0_null", "H1_0.02"}


def test_a_tier2_design_goes_to_its_own_table_when_it_is_named(world, tmp_path):
    root = tmp_path / "sim" / "leadlag"
    frame = core_frame(core_rows("core_n10000", range(2), (ORACLE, SPLIT), seed=9))
    put(root, "core_n10000", None, [((0, 1), frame)])
    assert all(len(v) == 0 for k, v in T.build(root).items() if k != T.INCOMPLETE)     # Tier 1 only by default
    built = T.build(root, ["core_n10000"])
    assert len(built[T.TIER2]) and len(built[T.CORE]) == 0 and len(built[T.SIZE_FORMULA]) == 0
    assert set(built[T.TIER2]["design"]) == {"core_n10000"} and len(built[T.DIAGNOSTICS])
    sub = core_where(frame, method="M3", mode=SPLIT, mechanism="M_flat", window=0.1, bandwidth=0.05)
    row = pick(built[T.TIER2], **M3_SPLIT, mechanism="M_flat", Lambda=0.1, pair_set=T.ALL)
    same(row, pooled(*tallies(sub, "decision", range(2)), "sim.leadlag.core_n10000.mechanism=M_flat.mcboot.tier2"))
    assert T.incomplete(built)[["label", "stored", "R"]].values.tolist() == [["sim.leadlag.core_n10000", 2, 50]]
    paths = T.write_tables(root, built=built)
    assert [p.name for p in paths] == [f"{n}.csv" for n in T.TABLES]
    assert [p.name for p in paths if len(p.read_text().splitlines()) > 1] == [f"{T.DIAGNOSTICS}.csv", f"{T.TIER2}.csv"]


def test_a_second_build_and_another_split_into_parts_give_the_same_tables(world, tmp_path):
    again = T.build(world.root, ["core", "mimic_B_plasma", "m10"])
    for name in (T.CORE, T.SIZE_FORMULA, T.M10, T.SWITCH_PAIRED):
        pd.testing.assert_frame_equal(again[name], world.built[name])
    first = world.built[T.MIMIC]
    pd.testing.assert_frame_equal(again[T.MIMIC], first[first["design"] == "mimic_B_plasma"].reset_index(drop=True))
    assert set(again[T.DIAGNOSTICS]["design"]) == {"core", "mimic_B_plasma", "m10"}
    root = tmp_path / "sim" / "leadlag"                 # the same records, stored in other parts and another order
    core, mimic = world.core, world.mimic.to_dict("records")
    put(root, "core", None, [((3,), core[core["replicate"] == 3]), ((0, 1, 2), core[core["replicate"] < 3])])
    put(root, "mimic_B_plasma", None, [((101, 2), of(mimic, (2, 101))), ((0, 1, 100), of(mimic, (0, 1, 100)))])
    other = T.build(root, ["core", "mimic_B_plasma"])
    for name in (T.CORE, T.SIZE_FORMULA, T.MIMIC, T.SWITCH_POOLED):
        pd.testing.assert_frame_equal(other[name], again[name])
    inputs = again[T.SWITCH_INPUTS]
    pd.testing.assert_frame_equal(other[T.SWITCH_INPUTS], inputs[inputs["entry"] != 4].reset_index(drop=True))


# ----------------------------------------------------------------------------
# The rows of the replicate modules through the tables (tiny made-up datasets)
# ----------------------------------------------------------------------------

CORE_QUANTITIES = {T.REJECTION, *T.COUPLING.values(), T.NON_COVERAGE, T.TYPE_S, T.TYPE_S_ORIENTED, T.S_DIFFERS,
                   T.SCREEN_SHARE, T.LANDMARK_SHARE, T.BIAS, T.RMSE, T.BIAS + "_true", T.RMSE + "_true", T.SMOOTHING,
                   "shift_oracle_to_gene_split", "shift_gene_split_to_in_sample"}
MIMIC_QUANTITIES = (CORE_QUANTITIES - set(T.COUPLING.values()) - {"shift_gene_split_to_in_sample"}) | {
    T.TRUTH_REJECTION, T.V_RATIO, T.EXPECTED_NON_COVERAGE, T.EXPECTED_SIZE}


@pytest.fixture(scope="module")
def joined(tmp_path_factory) -> SimpleNamespace:
    """Replicates 0 and 1 of the core (600 cells), of mimic_B_plasma (400 cells, 6 donor halves) and of the cell
    H0_null of the global test (600 cells, a graph of 20 targets), analysed by the replicate modules on the
    made-up inputs, stored and summarised."""
    base = tmp_path_factory.mktemp("c2_join")
    root, params, inp = base / "sim" / "leadlag", base / "params", inputs.synthetic()
    ctx = rc.prepare(dataclasses.replace(dsg.design("core"), n=600), inp, params, n_sets=8)
    core = pd.concat([rc.analyse(ctx, r, B=20, iaaft_iter=3) for r in (0, 1)], ignore_index=True)
    put(root, "core", None, [((0, 1), core)])
    d = dsg.design("mimic_B_plasma")
    d = dataclasses.replace(d, n=400, n_rule="fixed", halves=tuple((kind, 6) for kind, _ in d.halves))
    ctx = rmm.prepare(d, inp, params, n_sets=4, B=12, n_reorder=4)
    mimic = [row for r in (0, 1) for row in rmm.analyse(ctx, r)]
    put(root, "mimic_B_plasma", None, [((0, 1), mimic)])
    sizes = m10design.Sizes(targets=20, tf_sets=12, pool_sets=80, late_sets=20, pool_genes=120, candidates=60)
    des = m10design.build(inp, dgp.build_params("core", inp, n_sets=1), sizes)
    m10 = [row for r in (0, 1) for row in r10.analyse("H0_null", r, des, inp, n=600)]
    put(root, "m10", "H0_null", [((0, 1), m10)])
    return SimpleNamespace(built=T.build(root, ["core", "mimic_B_plasma", "m10"]), core=core,
                           mimic=pd.DataFrame(mimic), m10=pd.DataFrame(m10))


def has_value(col: pd.Series) -> bool:
    return bool((col.notna() & (col.astype(object) != "")).any())


def test_the_rows_of_the_replicate_modules_have_every_column_that_the_tables_read(joined):
    pair = joined.core[joined.core["pair"] >= 0]
    for name in T._CORE_READ:
        assert has_value(joined.core[name] if name == "seconds" else pair[name]), name
    for name in T._MIMIC_PAIR:
        assert has_value(joined.mimic[name]), name
    for name in ("mode", "window", "p_value", "decision", "lower", "upper", "covers", "truth_T", "T", "Theta_TF",
                 "Theta_decoy", "n_screened", "n_pairs", "J", "seconds", "ordering_status"):
        assert has_value(joined.m10[name]), name
    assert set(joined.core["method"]) == set(dsg.CORE_METHODS) | {rc.ESTIMATE, rc.SIZE_FORMULA, rc.DIAGNOSTICS,
                                                                  rc.TIMING}
    assert set(joined.mimic["method"]) == {"M7", "M8", "M9", "M6", "M3", rmm.DATASET}
    assert set(joined.m10["method"]) == set(r10.METHODS) | {r10.DIAGNOSTICS, r10.TIMING}


def test_tables_of_the_rows_of_the_replicate_modules(joined):
    built, rows = joined.built, joined.core
    core = built[T.CORE]
    assert set(core["quantity"]) == CORE_QUANTITIES
    assert set(core["method"]) == set(dsg.CORE_METHODS) | {rc.ESTIMATE} and set(core["mode"]) == set(dsg.MODES)
    assert core.loc[core["quantity"] == T.REJECTION, "kind"].str.startswith(("size", "power", "rejection")).all()
    sub = rows[(rows["method"] == "M4") & (rows["mode"] == SPLIT) & (rows["mechanism"] == "M_aff")
               & (rows["profile"] == "pulse") & (rows["window"] == 0.2) & (rows["primary_set"] == 1)]
    row = pick(core, quantity=T.REJECTION, method="M4", mode=SPLIT, mechanism="M_aff", profile="pulse", Lambda=0.2,
               pair_set=T.SCREENED)
    same(row, pooled(*tallies(sub, "decision", (0, 1)), "sim.leadlag.core.profile=pulse,mechanism=M_aff.mcboot.core")
         | {"kind": "size against 'no delay'", "h": 0.05, "estimand": "theta_P"})
    sizes = built[T.SIZE_FORMULA]
    assert len(sizes) == 33 and (sizes["n_pred"] > 0).all() and sizes["rate"].notna().all()
    assert sizes.groupby("Lambda").size().tolist() == [11, 11, 11]         # the 11 comparisons of each window
    mimic, records = built[T.MIMIC], joined.mimic
    assert set(mimic["quantity"]) == MIMIC_QUANTITIES
    assert set(mimic["reference"]) == set(dsg.REFERENCES) | {""} and set(mimic["pool"]) == {"", "delay0", "landmark",
                                                                                           "all"}
    data = records[(records["method"] == rmm.DATASET) & (records["mode"] == SPLIT)].sort_values("replicate")
    pools = built[T.SWITCH_POOLED]
    for w in W:                             # the pools of the rules against the counts of the replicate module
        for entry, cell, column in ((5, "pool", "n_delay0_screened"), (6, "landmark_pool", "n_landmark_pool")):
            got = pools[(pools["entry"] == entry) & (pools["cell_id"] == cell) & (pools["window"] == w)]
            assert got["m"].tolist() == data[column].astype(int).tolist() and (got["x"] <= got["m"]).all()
    cells = pools[(pools["entry"] == 5) & (pools["role"] == "veto") & (pools["window"] == 0.1)]
    assert cells.groupby("replicate")["m"].sum().tolist() == data["n_delay0_screened"].astype(int).tolist()
    row = pick(mimic, mode=SPLIT, method="M7", quantity=T.NON_COVERAGE, reference="kish", Lambda=0.1,
               pair_set=T.SCREENED, pool="delay0")
    at = pools[(pools["entry"] == 5) & (pools["cell_id"] == "pool") & (pools["window"] == 0.1)]
    assert (row["n_events"], row["n_tests"], row["class"]) == (at["x"].sum(), at["m"].sum(), "D")
    m10 = built[T.M10]
    assert len(m10) == 2 * 3 * (2 * 4 + 4 + 6) and set(m10["cell"]) == {"H0_null"}
    assert m10.loc[m10["quantity"] != T.REJECTION, "method"].eq("M10").all()
    paired = built[T.SWITCH_PAIRED]
    assert paired[["replicate", "window"]].values.tolist() == [[r, w] for r in (0, 1) for w in W]
    assert set(built[T.DIAGNOSTICS]["design"]) == {"core", "mimic_B_plasma", "m10"}
    assert (built[T.DIAGNOSTICS]["n"] > 0).all()
    # the failed halves of each dataset (halves without an ordering or curves) are a quantity of the diagnostics
    diag = built[T.DIAGNOSTICS]
    halves = diag[(diag["design"] == "mimic_B_plasma") & (diag["quantity"] == "n_halves_failed_donor")]
    assert sorted(halves["mode"]) == sorted([ORACLE, SPLIT, PLACEBO]) and (halves[["R", "n"]] == 2).all().all()
    for mode in (ORACLE, SPLIT, PLACEBO):
        stored = records.loc[(records["method"] == rmm.DATASET) & (records["mode"] == mode), "n_halves_failed_donor"]
        row = pick(halves, mode=mode)
        assert (row["max"], row["mean"]) == (stored.max(), stored.mean()) and stored.notna().all()
