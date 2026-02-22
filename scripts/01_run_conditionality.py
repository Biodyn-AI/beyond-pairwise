#!/usr/bin/env python3
"""Run cell-state conditionality analysis (Dimension 1).

Usage:
    python scripts/01_run_conditionality.py --tissue immune
    python scripts/01_run_conditionality.py --tissue lung --method tertile

Input:
    - data/raw/{tissue}_tabula_sapiens.h5ad  (Tabula Sapiens anndata)
    - data/raw/{tissue}_edge_scores.csv      (scGPT edge scores)

Output:
    - data/processed/{tissue}_conditionality_results.csv
    - data/processed/{tissue}_ceiling_analysis.csv
    - data/processed/{tissue}_changepoints.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc

# Add src/ to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from conditionality import (
    assign_cells_to_regimes,
    permutation_delta_test,
    compute_ceiling_fraction,
    detect_edge_changepoints,
)


def main():
    parser = argparse.ArgumentParser(description="Cell-state conditionality analysis")
    parser.add_argument("--tissue", required=True, choices=["immune", "lung", "kidney"])
    parser.add_argument("--method", default="median", choices=["median", "tertile"])
    parser.add_argument("--n-perms", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    raw_dir = os.path.join(data_dir, "raw")
    out_dir = os.path.join(data_dir, "processed")
    os.makedirs(out_dir, exist_ok=True)

    # Load data
    print(f"Loading {args.tissue} data...")
    adata = sc.read_h5ad(os.path.join(raw_dir, f"{args.tissue}_tabula_sapiens.h5ad"))
    edges = pd.read_csv(os.path.join(raw_dir, f"{args.tissue}_edge_scores.csv"))

    tf_genes = edges["tf"].unique().tolist()

    # Step 1: Regime partitioning
    print(f"Partitioning cells into regimes (method={args.method})...")
    regimes = assign_cells_to_regimes(adata, tf_genes, method=args.method)

    # Step 2: Permutation tests for each edge
    print(f"Running permutation tests ({args.n_perms} permutations)...")
    results = []
    for _, row in edges.iterrows():
        tf, target = row["tf"], row["target"]
        if tf not in regimes:
            continue
        high_mask, low_mask = regimes[tf]
        scores_high = np.array([row.get("score_high", row["score"])])
        scores_low = np.array([row.get("score_low", row["score"])])

        delta, pval, _ = permutation_delta_test(
            scores_high, scores_low, n_permutations=args.n_perms, seed=args.seed
        )
        results.append({
            "tf": tf, "target": target,
            "delta": delta, "p_value": pval,
            "significant": pval < 0.05,
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        os.path.join(out_dir, f"{args.tissue}_conditionality_results.csv"),
        index=False,
    )
    sig_frac = results_df["significant"].mean() * 100
    print(f"Significant pairs: {sig_frac:.1f}%")

    # Step 3: Ceiling effect analysis
    print("Computing ceiling effect...")
    all_scores = edges["score"].values
    ceiling_frac, _ = compute_ceiling_fraction(all_scores)
    ceiling_df = pd.DataFrame([{
        "tissue": args.tissue,
        "ceiling_fraction": ceiling_frac,
        "n_edges": len(all_scores),
    }])
    ceiling_df.to_csv(
        os.path.join(out_dir, f"{args.tissue}_ceiling_analysis.csv"),
        index=False,
    )
    print(f"Ceiling fraction: {ceiling_frac:.1%}")

    print("Done.")


if __name__ == "__main__":
    main()
