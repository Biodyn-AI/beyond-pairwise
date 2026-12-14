"""Exploratory paired differential correlations in Tabula Sapiens blood T cells.

Run from the repo with PYTHONPATH=src python -m sagmb.cond.paired_blood.
The empirical null is induced by uniform reassignment of intact blocks within
each donor. Complementary assignments give identical two-sided tests.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

from sagmb import common
from sagmb.cond import multiplicity, stage2, unit
from sagmb.cond import stats as cond_stats
from sagmb.data import extracted

STATES = ("CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell")
PANEL_SIZE = 256
ALPHA = .05
JACK_SEED = 1208261


def assignments(n_donors):
    """Enumerate one representative of each complementary pair of assignments."""
    for tail in product((False, True), repeat=n_donors - 1):
        yield np.array((False, *tail))


def pooled_test(counts, lib, edges, state):
    """DGCA's analytical Spearman option (dCor.R), orienting all effects CD8 minus CD4."""
    z, variance = [], 0.0
    for level in (False, True):
        keep = state == level
        r, _ = cond_stats.block_r(cond_stats.Block(counts[:, keep], lib=lib[keep]), edges, "O")
        z.append(np.arctanh(r))
        variance += 1.06 / (keep.sum() - 3)
    delta = z[1] - z[0]
    return delta, 2 * stats.norm.sf(np.abs(delta) / np.sqrt(variance))


def exact_block_p(analytic_p):
    """Tail fraction at each assignment of the same two-sided pooled statistic."""
    return stats.rankdata(analytic_p, axis=0, method="max") / len(analytic_p)


def donor_tests(z, v, flips):
    """Run the paired t and the primary CR2 point-null test on identical block summaries."""
    n_edges, n_donors, _ = z.shape
    signed = (z[:, :, 1] - z[:, :, 0]) * np.where(flips, -1, 1)
    paired = stats.ttest_1samp(signed, 0, axis=1)
    # Both the jackknife variance and the effect stay with their original block.
    labels = np.tile(np.array([0, 1]) ^ flips[:, None], (n_edges, 1)).ravel()
    donor = np.tile(np.repeat(np.arange(n_donors), 2), n_edges)
    fit = stage2.fit_many(z.ravel(), v.ravel(), labels, donor,
                          np.arange(n_edges + 1) * (2 * n_donors), m=0)
    cd8 = fit.state_ptr[1:] - 1
    return dict(paired_delta=signed.mean(axis=1), paired_p=paired.pvalue,
                cr2_delta=fit.delta[cd8], cr2_lo=fit.lo[cd8], cr2_hi=fit.hi[cd8],
                cr2_df=fit.df[cd8], cr2_p=np.where(fit.testable[cd8], fit.p[cd8], np.nan))


def read_blood():
    paths = extracted.paths("immune")
    blocks = pd.read_csv(common.TABLES / "design_blocks.csv")
    blocks = blocks[(blocks.dataset == "immune") & (blocks.stratum == "3p") & (blocks.tissue == "Blood")
                    & blocks.cell_type.isin(STATES) & blocks.eligible]
    blocks = blocks[blocks.groupby("donor").cell_type.transform("nunique").eq(2)]
    cells = pd.read_parquet(paths["cells"], columns=["row", "block_id", "in_cap", "lib_decontx_nondom"])
    cells = cells[cells.in_cap].merge(blocks[["block_id", "donor", "cell_type"]], on="block_id",
                                      validate="many_to_one").sort_values("row").reset_index(drop=True)
    genes = pd.read_parquet(paths["genes"]).sort_values("col").reset_index(drop=True)
    if not np.array_equal(genes.col, np.arange(len(genes))):
        raise ValueError('gene table does not match the extract column order')
    counts = extracted.read_counts("immune", "decontx", rows=cells.row)
    # Every gene in the panel passes the same detection rule in every physical block.
    # This intersection is invariant under any reassignment of labels within donors.
    eligible = np.ones(len(genes), bool)
    min_detection = np.ones(len(genes))
    for ix in cells.groupby("block_id").indices.values():
        hits = np.asarray((counts[ix] > 0).sum(axis=0)).ravel()
        eligible &= (hits >= cond_stats.DETECTION["min_nonzero"]) & (
            hits >= cond_stats.DETECTION["min_fraction"] * len(ix))
        min_detection = np.minimum(min_detection, hits / len(ix))
    member = pd.read_parquet(common.OUT / "design_sets" / "membership.parquet")
    pairs = member[(member.dataset == "immune") & (member["set"] == "E_ref")][["tf", "target"]].drop_duplicates()
    genes_ok = genes.ensembl_id[eligible]
    pairs = pairs[pairs.tf.isin(genes_ok) & pairs.target.isin(genes_ok) & pairs.tf.ne(pairs.target)].copy()
    total = len(pairs)
    pairs["order_hash"] = [hashlib.sha256(f"{a}|{b}".encode()).hexdigest() for a, b in pairs.itertuples(index=False)]
    pairs = pairs.sort_values("order_hash").head(PANEL_SIZE)
    pairs = pairs.drop(columns="order_hash").reset_index(drop=True)
    index = genes.set_index("ensembl_id")
    endpoints = np.column_stack([pairs[c].map(index.col) for c in ("tf", "target")])
    for c in ("tf", "target"):
        pairs[c + "_symbol"] = pairs[c].map(index.symbol)
    pairs["min_detection"] = min_detection[endpoints].min(axis=1)
    cols, inverse = np.unique(endpoints, return_inverse=True)
    return cells, counts[:, cols].T.toarray(), inverse.reshape(endpoints.shape), pairs, total


def run():
    cells, counts, edges, pairs, n_eligible = read_blood()
    donor_names, donor = np.unique(cells.donor, return_inverse=True)
    state = cells.cell_type.eq(STATES[1]).to_numpy()
    lib = cells.lib_decontx_nondom.to_numpy(float)
    z = np.empty((len(edges), len(donor_names), 2))
    v = np.empty_like(z)
    rng = np.random.default_rng(JACK_SEED)
    for j in range(len(donor_names)):
        for s in (0, 1):
            ix = (donor == j) & (state == s)
            block = cond_stats.Block(counts[:, ix], lib=lib[ix])
            groups = unit.jackknife_groups(block.n_cells, rng)
            fit = unit.block_z(block, edges, ("O",), groups)["O"]
            if not fit.eligible.all():
                raise RuntimeError("an edge lacks a defined block correlation or sampling variance")
            z[:, j, s] = fit.z
            v[:, j, s] = fit.v

    fits = []
    for flips in assignments(len(donor_names)):
        fit = donor_tests(z, v, flips)
        fit["dgca_delta"], fit["dgca_p"] = pooled_test(counts, lib, edges, state ^ flips[donor])
        fits.append(fit)
    exact_p = exact_block_p(np.stack([fit["dgca_p"] for fit in fits]))

    null = []
    for assignment, fit in enumerate(fits):
        fit["dgca_block_p"] = exact_p[assignment]
        if assignment == 0:
            pairs = pairs.assign(**fit)
        for method in ("dgca", "dgca_block", "paired", "cr2"):
            p = fit[method + "_p"]
            ok = np.isfinite(p)
            calls = multiplicity.bh(p[ok], q=ALPHA)
            null.append(dict(assignment=assignment, method=method, n_testable=ok.sum(),
                             nominal_rejections=(p[ok] < ALPHA).sum(), bh_rejections=calls.sum()))
    by_assignment = pd.DataFrame(null)
    summary = by_assignment.groupby("method")[["n_testable", "nominal_rejections"]].sum()
    summary = summary.rename(columns={"n_testable": "swap_testable", "nominal_rejections": "swap_rejections"})
    summary = summary.join(by_assignment[by_assignment.assignment.eq(0)].set_index("method").drop(columns="assignment"))
    summary["n_donors"] = len(donor_names)
    summary["cd4_cells"], summary["cd8_cells"] = (~state).sum(), state.sum()
    summary["n_panel"], summary["n_eligible"] = len(pairs), n_eligible
    summary["full_assignments"] = 2 ** len(donor_names)
    summary["evaluated_assignments"] = by_assignment.assignment.nunique()
    summary["swap_rate"] = summary.swap_rejections / summary.swap_testable
    for name, table in (("pairs", pairs), ("swaps", by_assignment), ("summary", summary.reset_index())):
        table.to_csv(common.TABLES / f"paired_blood_{name}.csv", index=False, float_format="%.12g")


def paper_assets():
    """Generate the manuscript numbers and comparison table from the portable CSVs."""
    summary = pd.read_csv(common.TABLES / "paired_blood_summary.csv").set_index("method")
    pairs = pd.read_csv(common.TABLES / "paired_blood_pairs.csv")
    row = summary.loc["dgca"]
    example = pairs.loc[pairs.min_detection.idxmax()]
    method_names = {"dgca": "DGCA, analytical", "dgca_block": "DGCA statistic, donor swaps",
                    "paired": "Paired donor $t$", "cr2": "Donor meta-regression (CR2)"}
    numbers = {"Donors": int(row.n_donors), "CDfour": f"{int(row.cd4_cells):,}",
               "CDeight": f"{int(row.cd8_cells):,}", "Panel": int(row.n_panel),
               "Eligible": f"{int(row.n_eligible):,}", "Assignments": int(row.full_assignments),
               "Unique": int(row.evaluated_assignments), "Alpha": f"{100 * ALPHA:g}",
               "Example": f"{example.tf_symbol}--{example.target_symbol}",
               "ExampleDetect": f"{100 * example.min_detection:.0f}",
               "Delta": f"{example.cr2_delta:.3f}", "Low": f"{example.cr2_lo:.3f}",
               "High": f"{example.cr2_hi:.3f}", "AnalyticBH": int(row.bh_rejections)}
    definitions = ["% Generated from paired_blood_summary.csv and paired_blood_pairs.csv."]
    for name, value in numbers.items():
        definitions.append(r"\newcommand{\Blood" + name + "}{" + str(value).replace(",", "{,}") + "}")
    (common.PAPER / "numbers_paired_blood.tex").write_text("\n".join(definitions) + "\n")

    table = [r"% Generated from paired_blood_summary.csv.",
             r"\begin{table}[tbp]", r"\centering\small",
             r"\caption{Differential correlation between blood CD8 and CD4 T cells. "
             r"Observed counts are out of \BloodPanel{} pairs. The last column gives the percentage "
             r"of pair--assignment combinations rejected at the nominal \BloodAlpha\% level after "
             r"relabeling entire blocks within donors. Every method could evaluate every combination.}",
             r"\label{tab:paired-blood}",
             r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Observed state labels} & Random labels \\",
             r"\cmidrule(lr){2-3}",
             r"Method & Nominal & BH & Rejected (\%) \\", r"\midrule"]
    for key, name in method_names.items():
        row = summary.loc[key]
        table.append(f"{name} & {int(row.nominal_rejections)} & {int(row.bh_rejections)} & "
                     + f"{100*row.swap_rate:.2f} " + r"\\")
    table.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (common.PAPER / "tables" / "tab_paired_blood.tex").write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only", action="store_true", help="rebuild the paper assets from the CSVs")
    if not parser.parse_args().tables_only:
        run()
    paper_assets()
