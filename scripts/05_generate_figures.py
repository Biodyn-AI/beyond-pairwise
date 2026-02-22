#!/usr/bin/env python3
"""Generate publication figures for the paper.

Usage:
    python scripts/05_generate_figures.py

Input:
    - data/processed/ (all result CSVs from scripts 01-04)

Output:
    - paper/figures/fig1_conditionality.pdf
    - paper/figures/fig2_directionality.pdf
    - paper/figures/fig3_motifs.pdf
    - paper/figures/fig4_replication.pdf
    - paper/figures/fig5_crossaxis.pdf
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

TISSUES = ["immune", "lung", "kidney"]
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")


def fig1_conditionality():
    """Figure 1: Cell-state conditionality results."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle("Cell-State Conditionality", fontsize=14, fontweight="bold")

    for i, tissue in enumerate(TISSUES):
        path = os.path.join(DATA_DIR, f"{tissue}_conditionality_results.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)

        # Panel A: p-value distribution
        ax = axes[0, 0] if i == 0 else axes[0, 1] if i == 1 else axes[1, 0]
        ax.hist(df["p_value"], bins=50, alpha=0.7, label=tissue)
        ax.axvline(0.05, color="red", linestyle="--", alpha=0.5)
        ax.set_xlabel("Permutation p-value")
        ax.set_ylabel("Count")
        ax.set_title(f"{tissue.capitalize()}")
        ax.legend()

    # Panel D: summary across tissues
    axes[1, 1].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_conditionality.pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  fig1_conditionality.pdf")


def fig2_directionality():
    """Figure 2: Temporal directionality results."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.suptitle("Temporal Directionality", fontsize=14, fontweight="bold")

    for i, tissue in enumerate(TISSUES):
        path = os.path.join(DATA_DIR, f"{tissue}_directionality_results.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)

        ax = axes[i // 2, i % 2]
        ax.hist(df["peak_lag"], bins=range(-6, 7), alpha=0.7, label=tissue)
        ax.axvline(0, color="red", linestyle="--", alpha=0.5)
        ax.set_xlabel("Peak lag (bins)")
        ax.set_ylabel("Count")
        ax.set_title(f"{tissue.capitalize()}")

    axes[1, 1].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_directionality.pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  fig2_directionality.pdf")


def fig3_motifs():
    """Figure 3: Higher-order motif enrichment."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Higher-Order Circuit Enrichment", fontsize=14, fontweight="bold")

    ffl_z, fbl_z = [], []
    for tissue in TISSUES:
        path = os.path.join(DATA_DIR, f"{tissue}_motif_enrichment.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, index_col=0)
        if "FFL" in df.index:
            ffl_z.append(df.loc["FFL", "z_score"])
        if "FBL" in df.index:
            fbl_z.append(df.loc["FBL", "z_score"])

    if ffl_z:
        axes[0].bar(TISSUES[:len(ffl_z)], ffl_z, color="steelblue", alpha=0.8)
        axes[0].set_ylabel("z-score")
        axes[0].set_title("Feed-Forward Loop Enrichment")
        axes[0].axhline(1.96, color="red", linestyle="--", alpha=0.5, label="p<0.05")
        axes[0].legend()

    if fbl_z:
        axes[1].bar(TISSUES[:len(fbl_z)], fbl_z, color="coral", alpha=0.8)
        axes[1].set_ylabel("z-score")
        axes[1].set_title("Feedback Loop Enrichment")
        axes[1].axhline(1.96, color="red", linestyle="--", alpha=0.5, label="p<0.05")
        axes[1].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_motifs.pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  fig3_motifs.pdf")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    print("Generating figures...")

    fig1_conditionality()
    fig2_directionality()
    fig3_motifs()

    print("Figure generation complete.")


if __name__ == "__main__":
    main()
