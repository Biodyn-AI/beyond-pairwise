#!/usr/bin/env python3
"""Run cross-dimension synthesis analysis.

Usage:
    python scripts/04_run_synthesis.py

Input:
    - data/processed/{tissue}_conditionality_results.csv
    - data/processed/{tissue}_directionality_results.csv
    - data/processed/{tissue}_motif_enrichment.csv

Output:
    - data/processed/cross_dimension_correlations.csv
    - data/processed/quality_cards.json
"""

import os
import sys
import json

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from synthesis import compute_cross_dimension_correlations, generate_quality_card
from synthesis.cross_dimension_correlation import test_orthogonality


TISSUES = ["immune", "lung", "kidney"]


def main():
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

    all_corrs = []
    quality_cards = {}

    for tissue in TISSUES:
        cond_path = os.path.join(data_dir, f"{tissue}_conditionality_results.csv")
        dir_path = os.path.join(data_dir, f"{tissue}_directionality_results.csv")
        motif_path = os.path.join(data_dir, f"{tissue}_motif_enrichment.csv")

        if not all(os.path.exists(p) for p in [cond_path, dir_path, motif_path]):
            print(f"Skipping {tissue}: missing result files")
            continue

        cond = pd.read_csv(cond_path)
        dire = pd.read_csv(dir_path)
        motif = pd.read_csv(motif_path, index_col=0)

        # Merge edge-level scores for correlation analysis
        merged = cond[["tf", "target", "delta"]].rename(
            columns={"delta": "conditionality_score"}
        )
        dir_merge = dire[["tf", "target", "peak_corr"]].rename(
            columns={"peak_corr": "directionality_score"}
        )
        merged = merged.merge(dir_merge, on=["tf", "target"], how="inner")
        merged["motif_score"] = 0.0  # Placeholder for edge-level motif participation

        # Cross-dimension correlations
        if len(merged) > 10:
            corrs = compute_cross_dimension_correlations(merged)
            corrs["tissue"] = tissue
            all_corrs.append(corrs)

            is_orth, max_rho = test_orthogonality(corrs)
            print(f"{tissue}: max |rho| = {max_rho:.3f}, orthogonal = {is_orth}")

            # Quality card
            card = generate_quality_card(
                tissue=tissue,
                conditionality_metrics={
                    "significant_fraction": cond["significant"].mean(),
                },
                directionality_metrics={
                    "lag_consistency": dire["lag_consistent"].mean(),
                    "velocity_consistency": 0.0,  # Requires velocity data
                },
                motif_metrics={
                    "ffl_zscore": motif.loc["FFL", "z_score"] if "FFL" in motif.index else 0,
                    "fbl_zscore": motif.loc["FBL", "z_score"] if "FBL" in motif.index else 0,
                },
                cross_dim_rho=max_rho,
            )
            quality_cards[tissue] = card

    if all_corrs:
        all_corrs_df = pd.concat(all_corrs, ignore_index=True)
        all_corrs_df.to_csv(
            os.path.join(data_dir, "cross_dimension_correlations.csv"), index=False
        )

    if quality_cards:
        with open(os.path.join(data_dir, "quality_cards.json"), "w") as f:
            json.dump(quality_cards, f, indent=2)

    print("Synthesis complete.")


if __name__ == "__main__":
    main()
