#!/usr/bin/env python3
"""Run temporal directionality analysis (Dimension 2).

Usage:
    python scripts/02_run_directionality.py --tissue immune

Input:
    - data/raw/{tissue}_tabula_sapiens.h5ad
    - data/raw/{tissue}_edge_scores.csv
    - data/raw/perturbation_effects.csv  (optional, Replogle et al.)

Output:
    - data/processed/{tissue}_directionality_results.csv
    - data/processed/{tissue}_topology_features.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from directionality import (
    compute_lagged_xcorr,
    assess_lag_consistency,
    velocity_direction_score,
    perturbation_attenuation_test,
    compute_topology_features,
)


def main():
    parser = argparse.ArgumentParser(description="Temporal directionality analysis")
    parser.add_argument("--tissue", required=True, choices=["immune", "lung", "kidney"])
    parser.add_argument("--max-lag", type=int, default=5)
    args = parser.parse_args()

    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    raw_dir = os.path.join(data_dir, "raw")
    out_dir = os.path.join(data_dir, "processed")
    os.makedirs(out_dir, exist_ok=True)

    # Load data
    print(f"Loading {args.tissue} data...")
    adata = sc.read_h5ad(os.path.join(raw_dir, f"{args.tissue}_tabula_sapiens.h5ad"))
    edges = pd.read_csv(os.path.join(raw_dir, f"{args.tissue}_edge_scores.csv"))

    gene_names = list(adata.var_names)
    X = adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()

    # Pseudotime (requires pre-computation via diffusion pseudotime)
    if "dpt_pseudotime" not in adata.obs.columns:
        print("Computing diffusion pseudotime...")
        sc.tl.diffmap(adata)
        sc.tl.dpt(adata)
    pseudotime = adata.obs["dpt_pseudotime"].values

    # Step 1: Lagged cross-correlation
    print("Computing lagged cross-correlations...")
    results = []
    for _, row in edges.iterrows():
        tf, target = row["tf"], row["target"]
        if tf not in gene_names or target not in gene_names:
            continue

        tf_idx = gene_names.index(tf)
        tgt_idx = gene_names.index(target)

        lags, corrs = compute_lagged_xcorr(
            X[:, tf_idx], X[:, tgt_idx], pseudotime, max_lag=args.max_lag
        )
        is_consistent, peak_lag, peak_corr = assess_lag_consistency(lags, corrs)

        results.append({
            "tf": tf, "target": target,
            "peak_lag": peak_lag, "peak_corr": peak_corr,
            "lag_consistent": is_consistent,
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        os.path.join(out_dir, f"{args.tissue}_directionality_results.csv"),
        index=False,
    )
    lag_cons = results_df["lag_consistent"].mean() * 100
    print(f"Lag consistency: {lag_cons:.1f}%")

    # Step 2: Topology features
    print("Computing topology features...")
    edge_tuples = [
        (row["tf"], row["target"], row["score"])
        for _, row in edges.iterrows()
    ]
    topo = compute_topology_features(edge_tuples)
    topo_df = pd.DataFrame.from_dict(topo, orient="index")
    topo_df.index.name = "gene"
    topo_df.to_csv(os.path.join(out_dir, f"{args.tissue}_topology_features.csv"))

    print("Done.")


if __name__ == "__main__":
    main()
