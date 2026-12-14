"""Rebuild the BioSystems charts from the deposited analysis tables.

Run from the repository root with python paper/biosystems/graphics/make_figures.py.
"""
import csv
from math import isclose
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
TABLES = HERE.parents[2] / "data" / "sagmb" / "tables"
META = {"CreationDate": None, "ModDate": None}
INK, GRAY, GRID = "#192f40", "#405462", "#dce3e6"
SWAP, PERM, MEAN, OMNI = "#a5440d", "#007570", "#5289b0", "#63365d"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRAY,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .65, "xtick.color": GRAY, "ytick.color": INK,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True,
    "legend.frameon": False, "legend.borderaxespad": 0, "legend.borderpad": 0,
    "legend.handlelength": 1.15, "legend.handletextpad": .45,
})


def table(name, *keys):
    with (TABLES / f"{name}.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    index = {tuple(row[k] for k in keys): row for row in rows}
    assert len(index) == len(rows), f"Duplicate keys in {name}"
    return index


def read_counts():
    lung = table("app_alveolar_motif_nulls", "edges", "null")
    counts = {}
    for edges in (300, 600, 1200):
        swap, perm = [lung[str(edges), k] for k in ("degree_swap", "stratified_permutation")]
        assert swap["triangles"] == perm["triangles"]
        assert swap["draws"] == perm["draws"] == "199"
        observed = int(swap["triangles"])
        assert float(swap["null_q975"]) < observed < float(perm["null_q025"])
        counts[edges] = (swap, observed, perm)
    return counts


def rate(row, count, denominator, fraction):
    # Reconstruct each percentage from its own denominator before plotting.
    value = int(row[count]) / int(row[denominator])
    assert isclose(value, float(row[fraction]))
    return 100 * value


def panel_label(fig, x, y, letter, title):
    fig.text(x, y, letter, weight="bold", fontsize=11, va="baseline")
    fig.text(x + .041, y, title, weight="bold", fontsize=9.6, va="baseline")


def lung_panel(fig, counts):
    panel_label(fig, .012, .956, "A", "Triangles in alveolar cell co-expression networks")
    ax = fig.add_axes([.154, .608, .817, .265])
    ax.set_xscale("log")
    ax.set_xlim(14, 4100)
    ax.set_ylim(-.45, 2.67)
    ticks = [20, 50, 100, 200, 500, 1000, 2000, 4000]
    ax.minorticks_off()
    ax.set_xticks(ticks, [f"{v:,}" for v in ticks])
    ax.set_xlabel("Triangle count (log scale)", labelpad=5)
    ax.set_yticks([2, 1, 0], [f"{e:,} edges" for e in counts])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=.55)

    groups = [(SWAP, "s", "Degree-preserving swaps"),
              (INK, "o", "Observed"),
              (PERM, "D", "Stratified expression permutations")]
    handles = [Line2D([], [], marker=shape, color=color, ls="", markersize=5,
                      label=label) for color, shape, label in groups]
    fig.legend(handles=handles, ncols=3, loc="center", bbox_to_anchor=(.50, .908))
    for i, (swap, observed, perm) in enumerate(counts.values()):
        y = 2 - i
        means = [float(swap["null_mean"]), observed, float(perm["null_mean"])]
        ax.hlines(y, means[0], means[-1], color="#acbbc2", lw=.85)
        for (color, marker, _), x, row in zip(groups, means, [swap, None, perm]):
            if row:
                lo, hi = float(row["null_q025"]), float(row["null_q975"])
                ax.hlines(y, lo, hi, lw=1.6, color=color)
                ax.vlines([lo, hi], y - .135, y + .135, lw=.9, color=color)
            ax.plot(x, y, marker, color=color, ms=4 if row else 5.1)
            ax.annotate(f"{x:,.1f}" if row else f"{x:,}", (x, y),
                        xytext=(0, 5), textcoords="offset points", ha="center",
                        weight="normal" if row else "bold", color=color,
                        bbox=dict(fc="white", ec="none", pad=.15))


def rejection_axes(fig, left, n, labels, xlabel):
    ax = fig.add_axes([left, .091, .299, .291])
    ax.set_xlim(0, 20)
    ax.set_ylim(n - .5, -.5)
    ax.set_xticks(range(0, 21, 5))
    ax.set_yticks(range(n), labels)
    ax.set_xlabel(xlabel, labelpad=5)
    ax.grid(axis="x", color=GRID, lw=.55)
    ax.axvline(5, color=GRAY, lw=.85, ls=(0, (3, 2)), zorder=.8)
    return ax


def rate_bar(ax, y, pct, height, color):
    ax.barh(y, pct, height=height, color=color)
    ax.annotate(f"{pct:.2f}", (max(5, pct), y), xytext=(3, 0), textcoords="offset points",
                va="center", bbox=dict(fc="white", ec="none", pad=.15))


def blood_panel(fig):
    rows = table("paired_blood_summary", "method")
    panel_label(fig, .012, .467, "B", "Label swaps in blood T cells")
    fig.text(.054, .424, "CD4 and CD8 blocks within donors", color=GRAY, va="center")
    methods = {"dgca": "DGCA analytic", "dgca_block": "DGCA swaps",
               "paired": "Paired $t$", "cr2": "Donor CR2"}
    ax = rejection_axes(fig, .155, 4, list(methods.values()), "Rejections (%)")
    for i, method in enumerate(methods):
        row = rows[method,]
        assert int(row["swap_testable"]) == 256 * 64
        pct = rate(row, "swap_rejections", "swap_testable", "swap_rate")
        rate_bar(ax, i, pct, .50, INK)


def lag_panel(fig):
    rows = table("lag_profile_simulation", "scenario", "method")
    panel_label(fig, .514, .467, "C", "Simulated lag profiles")
    handles = [Patch(color=MEAN, label="Signed mean"), Patch(color=OMNI, label="Omnibus")]
    fig.legend(handles=handles, ncols=2, loc="center left", bbox_to_anchor=(.555, .424))
    scenarios = ["Symmetric", "One direction", "Cancelling"]
    ax = rejection_axes(fig, .665, 3, scenarios, "Calibrated rejections (%)")
    for i, scenario in enumerate(scenarios):
        for method, dy, color in [("Signed mean", -.175, MEAN), ("All-lag symmetry", .175, OMNI)]:
            row = rows[scenario, method]
            assert row["calibration_datasets"] == "4000" and row["datasets"] == "2000"
            pct = rate(row, "calibrated_rejections", "datasets", "calibrated_rate")
            rate_bar(ax, i + dy, pct, .27, color)


def graphical_abstract(triple):
    swap, observed, perm = triple
    fig = plt.figure(figsize=(5, 2))
    fig.text(.5, .871, "Triangle enrichment depends on the null model",
             fontsize=11.6, weight="bold", ha="center")
    detail = (f'{int(swap["cells"]):,} alveolar cells   •   {swap["donors"]} donors'
              f'   •   {swap["edges"]} co-expression edges')
    fig.text(.5, .748, detail, fontsize=9.2, ha="center", color=GRAY)
    ax = fig.add_axes([.407, .195, .533, .491])
    ax.set_xlim(0, 1050)
    ax.set_xticks([0, 250, 500, 750, 1000], ["0", "250", "500", "750", "1,000"])
    ax.set_xlabel("Triangle count", fontsize=9, labelpad=3)
    ax.set_ylim(2.5, -.5)
    ax.set_yticks(range(3), ["Degree-preserving swaps", "Observed network",
                             "Stratified expression null"], fontsize=9.1)
    ax.get_yticklabels()[1].set_weight("bold")
    ax.grid(axis="x", color=GRID, lw=.6)
    for i, (value, color) in enumerate([(float(swap["null_mean"]), SWAP), (observed, INK),
                                         (float(perm["null_mean"]), PERM)]):
        ax.barh(i, value, height=.60, color=color)
        label = f"{value:,}" if i == 1 else f"Mean {value:,.1f}"
        ax.annotate(label, (value, i), xytext=(4 if i == 0 else -4, 0),
                    textcoords="offset points", ha="left" if i == 0 else "right",
                    va="center", color=SWAP if i == 0 else "white", weight="bold", fontsize=9,
                    bbox=dict(fc="white", ec="none", pad=.25) if i == 0 else None)
    fig.savefig(HERE / "Graphical_abstract.pdf", metadata=META)
    fig.savefig(HERE / "Graphical_abstract.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    counts = read_counts()
    figure = plt.figure(figsize=(158 / 25.4, 120 / 25.4))
    lung_panel(figure, counts)
    blood_panel(figure)
    lag_panel(figure)
    figure.savefig(HERE / "Figure1.pdf", metadata=META)
    plt.close(figure)
    graphical_abstract(counts[600])
