#!/usr/bin/env python3
"""Run higher-order circuit structure analysis (Dimension 3).

Usage:
    python scripts/03_run_motifs.py --tissue immune
    python scripts/03_run_motifs.py --tissue lung --n-null 200

Input:
    - data/raw/{tissue}_edge_scores.csv

Output:
    - data/processed/{tissue}_motif_counts.csv
    - data/processed/{tissue}_motif_enrichment.csv
    - data/processed/{tissue}_pathway_motifs.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from motifs import (
    enumerate_triads,
    generate_null_ensemble,
    compute_sign_coherence,
    aggregate_by_pathway,
)
from motifs.degree_preserving_null import compute_motif_zscore


def main():
    parser = argparse.ArgumentParser(description="Higher-order motif analysis")
    parser.add_argument("--tissue", required=True, choices=["immune", "lung", "kidney"])
    parser.add_argument("--n-null", type=int, default=100)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    raw_dir = os.path.join(data_dir, "raw")
    out_dir = os.path.join(data_dir, "processed")
    os.makedirs(out_dir, exist_ok=True)

    # Load edge scores
    print(f"Loading {args.tissue} edges...")
    edges = pd.read_csv(os.path.join(raw_dir, f"{args.tissue}_edge_scores.csv"))

    # Threshold edges to build network
    strong = edges[edges["score"] >= args.score_threshold]
    G = nx.DiGraph()
    for _, row in strong.iterrows():
        G.add_edge(row["tf"], row["target"], weight=row["score"])

    print(f"Network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Step 1: Enumerate triads
    print("Enumerating triads...")
    observed_counts = enumerate_triads(G)
    counts_df = pd.DataFrame([observed_counts])
    counts_df["tissue"] = args.tissue
    counts_df.to_csv(
        os.path.join(out_dir, f"{args.tissue}_motif_counts.csv"), index=False
    )

    # Step 2: Null model enrichment
    print(f"Generating {args.n_null} null networks...")
    null_ensemble = generate_null_ensemble(
        G, n_rewirings=G.number_of_edges() * 3,
        n_networks=args.n_null, seed=args.seed
    )

    enrichment = {}
    for motif_type in ["FFL", "FBL"]:
        null_counts = np.array([
            enumerate_triads(G_null).get(motif_type, 0) for G_null in null_ensemble
        ])
        z = compute_motif_zscore(observed_counts.get(motif_type, 0), null_counts)
        enrichment[motif_type] = {
            "observed": observed_counts.get(motif_type, 0),
            "null_mean": np.mean(null_counts),
            "null_std": np.std(null_counts),
            "z_score": z,
        }

    enrichment_df = pd.DataFrame(enrichment).T
    enrichment_df.index.name = "motif_type"
    enrichment_df["tissue"] = args.tissue
    enrichment_df.to_csv(
        os.path.join(out_dir, f"{args.tissue}_motif_enrichment.csv")
    )

    for mt, vals in enrichment.items():
        print(f"  {mt}: z = {vals['z_score']:.2f}")

    print("Done.")


if __name__ == "__main__":
    main()
