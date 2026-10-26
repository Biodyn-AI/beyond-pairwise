# Legacy code and manuscript (retired)

Until October 2026 this repository held the code and manuscript of "Beyond Pairwise Edges" / "Cell-State
Conditionality, Temporal Fidelity, and Circuit Architecture in scGPT-Derived Gene Regulatory Networks". That
version is preserved at the tag `legacy-genes-genomics-2026` (commit 8ea5ab1). It is **retired**. Its text and
numbers should not be cited or reused.

A pre-submission audit in October 2026 compared the manuscript with the analyses behind it and found:

- **No scGPT analysis.** The manuscript described edge scores from scGPT in-silico interventions, but no such
  analysis was run. The analyses behind its figures were expression co-expression statistics: within-state
  Spearman correlations, lagged correlations along diffusion pseudotime, and Spearman / partial-correlation /
  mutual-information edge scores.
- **A figure drawn from random numbers.** The "dimension independence" panel (`paper/figures/panel_5A.png`) was
  drawn with `np.random` (seed 42) in `paper/generate_figures.py`, and its title carried a hard-coded
  "rho = 0.08". No analysis supports the cross-dimension correlations or the orthogonality claim.
- **Unsupported numbers.** Many numbers in the tables and text disagree with, or are absent from, the stored
  outputs of the source analyses.
- **Non-functional code.** The code at the tag reproduces none of the published numbers:
  - the permutation test was called on single-element arrays, so it always returned p = 1;
  - the motif score of the synthesis step was a constant placeholder;
  - the `data/processed/` directory was empty.
- **Statistical problems in the source analyses.**
  - Cells were treated as independent although they are nested in donors.
  - The pseudotime-shuffle null tests association with time, not lead-lag.
  - With symmetric correlation scores, every TF-TF edge is mutual, so a directed degree-preserving swap null
    manufactures "feedback" enrichment.
  - That swap null could also create self-loops.
- **A false AI-use statement.** A manuscript version stated that no AI systems were used, which was not true.

The paper has been rebuilt from scratch on branch `sagmb`. It is now a statistical paper on null models and
dependence in beyond-pairwise evaluation of single-cell co-expression networks. It reruns every analysis on
Tabula Sapiens, generates every number by a script, and makes no foundation-model claim. See `README.md`.
