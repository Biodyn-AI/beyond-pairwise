"""Exploratory comparison of two triangle-count nulls on Tabula Sapiens alveolar cells.

Run from the repository root with PYTHONPATH=src python -m sagmb.motifs.app_nulls.
The lung extract is the output of sagmb.data.extract. Both nulls use the same
genes, edge budgets, tie keys and observed cells. Report all three budgets.
"""
import argparse

import numpy as np
import pandas as pd

from sagmb import common
from sagmb.data import extracted
from sagmb.motifs import graph, scores, swaps


CELL_TYPES = ("pulmonary alveolar type 1 cell", "pulmonary alveolar type 2 cell")
TF_COUNT, OTHER_COUNT = 60, 300
KAPPAS = (5, graph.KAPPA_PRIMARY, 20)
DRAWS = 199
STREAM = "alveolar_motif_comparison"


def depth_strata(cells):
    """Separate library-depth quartiles within each donor, cell type and sequencing run.

    Keep equal library sizes together, even when a group has fewer than four bins.
    The returned integer positions index the rows of the expression matrix.
    """
    strata = []
    for rows in cells.groupby(["donor_id", "cell_type", "10X_run"], observed=True).indices.values():
        sizes = cells.iloc[rows]["lib_decontx_nondom"].to_numpy()
        cuts = np.quantile(sizes, [0.25, 0.5, 0.75])
        bins = np.searchsorted(cuts, sizes)
        strata.extend(rows[bins == group] for group in np.unique(bins))
    return strata


def permute_columns(matrix, strata, rng):
    """Independently permute each gene across cells within each observed stratum."""
    permuted = np.empty_like(matrix)
    for rows in strata:
        permuted[rows] = rng.permuted(matrix[rows], axis=0)
    return permuted


def ranked_edges(ranks, n_tf, keys, max_edges):
    """Ranking already-midranked columns also works after shuffling their rows."""
    return graph.top_edges(np.abs(scores.corr_block(ranks, n_tf)), keys, max_edges)


def alveolar_panel(extract_dir=None):
    cells = extracted.read_cells("lung", base=extract_dir)
    keep = cells.cell_type.isin(CELL_TYPES) & cells.stratum.eq("3p")
    cells = cells.loc[keep].reset_index(drop=True)
    # A full read followed by a row slice avoids thousands of small compressed HDF5 reads.
    counts = extracted.read_counts("lung", "decontx", base=extract_dir)[cells.row.to_numpy(), :]
    genes = extracted.read_genes("lung", base=extract_dir).sort_values("col").reset_index(drop=True)
    if not np.array_equal(genes.col.to_numpy(), np.arange(counts.shape[1])):
        raise ValueError("Lung gene table does not match the columns of the count matrix")
    genes["detected_cells"] = np.asarray((counts > 0).sum(axis=0)).ravel()
    eligible = genes[genes.gene_class.fillna("").eq("") & (genes.detected_cells >= graph.MIN_NONZERO)]
    ordered = eligible.sort_values(["detected_cells", "ensembl_id"], ascending=[False, True])
    panel = pd.concat([ordered[ordered.is_tf].head(TF_COUNT), ordered[~ordered.is_tf].head(OTHER_COUNT)])
    if len(panel) != TF_COUNT + OTHER_COUNT:
        raise ValueError("Too few eligible genes in the lung extract")
    expression = extracted.log1p_cp10k(counts[:, panel.col.to_numpy()], cells.lib_decontx_nondom.to_numpy())
    return cells, panel[["ensembl_id", "symbol", "is_tf", "detected_cells"]], expression.toarray()


def compare(cells, panel, expression):
    ranks = scores.midranks(expression)
    n_tf, p = int(panel.is_tf.sum()), len(panel)
    keys = graph.tie_keys(STREAM, n_tf, p)
    budgets = [k * n_tf for k in KAPPAS]
    edges = ranked_edges(ranks, n_tf, keys, max(budgets))
    strata = depth_strata(cells)
    shuffled_counts = {k: [] for k in budgets}
    shuffled_dyads = {k: [] for k in budgets}
    for b in range(DRAWS):
        rng = common.rng(f"{STREAM}/shuffle/{b}")
        permuted = permute_columns(ranks, strata, rng)
        perm_edges = ranked_edges(permuted, n_tf, keys, max(budgets))
        for k in budgets:
            stats = graph.stats(perm_edges[:k], n_tf, p)
            shuffled_counts[k].append(stats.tri)
            shuffled_dyads[k].append(stats.m)

    rows = []
    for k in budgets:
        observed = graph.stats(edges[:k], n_tf, p)
        labels = [f"{STREAM}/swap/{k}/{b}" for b in range(DRAWS)]
        checks = [f"{STREAM}/mix/{k}/{b}" for b in range(swaps.MIX_GRAPHS * len(swaps.MIX_FACTORS))]
        mixed = swaps.mixing(edges[:k], n_tf, p, "n3b", labels, checks)
        null_draws = [("degree_swap", mixed.draws.tri, mixed.draws.m),
                      ("stratified_permutation", shuffled_counts[k], shuffled_dyads[k])]
        for null, counts, dyads in null_draws:
            summary = dict(null=null, edges=k, triangles=observed.tri, tf_dyads=observed.m,
                           draws=len(counts), null_tf_dyads_mean=np.mean(dyads),
                           null_mean=np.mean(counts), null_sd=np.std(counts, ddof=1),
                           null_q025=np.quantile(counts, 0.025), null_q975=np.quantile(counts, 0.975),
                           p_upper=swaps.mc_p(observed.tri, counts)[0], cells=len(cells),
                           donors=cells.donor_id.nunique(), runs=cells["10X_run"].nunique(),
                           strata=len(strata), tf=n_tf, non_tf=p-n_tf)
            if null == "degree_swap":
                summary.update(attempts_per_edge=mixed.factor,
                               mixing_check_passed=not mixed.steps[-1].failed)
            rows.append(summary)
    return pd.DataFrame(rows)


def write_assets(summary):
    """Generate the numeric statements and table directly from the comparison results."""
    swap = summary[summary.null.eq("degree_swap")].set_index("edges")
    shuffle = summary[summary.null.eq("stratified_permutation")].set_index("edges")
    primary = swap.loc[graph.KAPPA_PRIMARY * TF_COUNT]
    second = shuffle.loc[graph.KAPPA_PRIMARY * TF_COUNT]
    macros = {"Cells": int(primary.cells), "Donors": int(primary.donors), "Runs": int(primary.runs),
              "Strata": int(primary.strata), "TF": int(primary.tf), "Other": int(primary.non_tf),
              "Draws": int(primary.draws), "Edges": int(primary.name), "Obs": int(primary.triangles),
              "Swap": f"{primary.null_mean:.1f}", "Shuffle": f"{second.null_mean:.1f}",
              "Dyads": int(primary.tf_dyads), "ShuffleDyads": f"{second.null_tf_dyads_mean:.1f}"}
    (common.PAPER / "numbers_alveolar_motifs.tex").write_text("".join(
        rf"\newcommand{{\AlvMotif{key}}}{{{value}}}" + "\n" for key, value in macros.items()))
    lines = [r"\begin{tabular}{rrrrrr}", r"\toprule",
             r"Edges & Triangles & \multicolumn{2}{c}{Degree-preserving swaps}"
             r" & \multicolumn{2}{c}{Stratified permutations}\\",
             r" & observed & Mean (SD) & $p$ & Mean (SD) & $p$\\", r"\midrule"]
    for k, row in swap.iterrows():
        other = shuffle.loc[k]
        lines.append(f"{k} & {int(row.triangles)} & {row.null_mean:.1f} ({row.null_sd:.1f}) & {row.p_upper:.3f}"
                     f" & {other.null_mean:.1f} ({other.null_sd:.1f}) & {other.p_upper:.3f}" + r"\\")
    (common.PAPER / "tables" / "tab_alveolar_motifs.tex").write_text(
        "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--extract-dir", help="directory with the lung extract files, overriding SAGMB_OUT_EXT")
    source.add_argument("--tables-only", action="store_true", help="rebuild manuscript assets from the saved CSV")
    args = parser.parse_args()
    summary_path = common.TABLES / "app_alveolar_motif_nulls.csv"
    if not args.tables_only:
        cells, panel, expression = alveolar_panel(args.extract_dir)
        summary = compare(cells, panel, expression)
        panel.to_csv(common.TABLES / "app_alveolar_motif_panel.csv", index=False)
        summary.to_csv(summary_path, index=False, float_format="%.8g")
    write_assets(pd.read_csv(summary_path))


if __name__ == "__main__":
    main()
