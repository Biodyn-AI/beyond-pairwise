# Beyond Pairwise: Multi-Dimensional Evaluation of scGPT Gene Regulatory Networks

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Code, data, and manuscript for the paper:

> Kendiukhov, I. (2026). *Cell-State Conditionality, Temporal Fidelity, and Circuit Architecture in scGPT-Derived Gene Regulatory Networks.* Department of Computer Science, University of Tubingen.

## Overview

Standard evaluation of GRN inference from single-cell foundation models treats every predicted edge as a static, context-free object and scores it against pairwise reference databases. This work presents a systematic evaluation framework that tests three biologically motivated dimensions omitted by conventional benchmarks:

1. **Cell-state conditionality** &mdash; Do inferred edge strengths vary meaningfully across cell states?
2. **Temporal directionality** &mdash; Is the inferred TF&rarr;target direction temporally faithful?
3. **Higher-order circuit structure** &mdash; Do edges organize into enriched motif architectures (feed-forward loops, feedback loops)?

We evaluate scGPT-derived GRNs across three Tabula Sapiens tissues (immune, lung, kidney) and show that these three dimensions are largely orthogonal (|&rho;| < 0.15), arguing that pairwise benchmarks alone give an incomplete picture of GRN inference quality.

## Repository Structure

```
beyond-pairwise/
├── README.md
├── LICENSE                      # MIT License
├── requirements.txt             # Python dependencies (pip)
├── environment.yml              # Conda environment
├── setup.py                     # Package installation
│
├── src/                         # Analysis modules
│   ├── conditionality/          # Dimension 1: cell-state conditionality
│   │   ├── regime_partitioning.py
│   │   ├── permutation_test.py
│   │   ├── ceiling_effect.py
│   │   └── changepoint.py
│   ├── directionality/          # Dimension 2: temporal directionality
│   │   ├── lagged_correlation.py
│   │   ├── velocity_proxy.py
│   │   ├── perturbation_validation.py
│   │   └── topology_features.py
│   ├── motifs/                  # Dimension 3: higher-order circuits
│   │   ├── triad_enumeration.py
│   │   ├── degree_preserving_null.py
│   │   ├── sign_coherence.py
│   │   └── pathway_aggregation.py
│   └── synthesis/               # Cross-dimension analysis
│       ├── cross_dimension_correlation.py
│       └── quality_card.py
│
├── scripts/                     # Runnable analysis pipeline
│   ├── 01_run_conditionality.py
│   ├── 02_run_directionality.py
│   ├── 03_run_motifs.py
│   ├── 04_run_synthesis.py
│   └── 05_generate_figures.py
│
├── data/
│   ├── raw/                     # Raw input data (not tracked; see Data Setup)
│   └── processed/               # Intermediate results
│
├── paper/                       # Manuscript (LaTeX)
│   ├── main.tex                 # Source (formatted for Genes & Genomics)
│   ├── main.pdf                 # Compiled PDF
│   ├── generate_figures.py      # Figure generation script
│   └── figures/                 # All figure files (PNG + PDF)
│
└── tests/                       # Unit tests
    ├── test_conditionality.py
    ├── test_directionality.py
    └── test_motifs.py
```

## Quick Start

### Installation

```bash
git clone https://github.com/Biodyn-AI/beyond-pairwise.git
cd beyond-pairwise

# Option 1: pip
pip install -r requirements.txt

# Option 2: conda
conda env create -f environment.yml
conda activate beyond-pairwise
```

### Data Setup

Raw data from Tabula Sapiens is available through the [CZ CELLxGENE portal](https://cellxgene.cziscience.com/). scGPT edge scores are computed using the [scGPT checkpoint](https://github.com/bowang-lab/scGPT).

1. Download Tabula Sapiens immune, lung, and kidney `.h5ad` files from CELLxGENE
2. Place them in `data/raw/`
3. Run edge-score extraction (see script headers for details)

### Running the Analysis

```bash
# Each dimension independently
python scripts/01_run_conditionality.py --tissue immune
python scripts/02_run_directionality.py --tissue immune
python scripts/03_run_motifs.py --tissue immune

# Cross-dimension synthesis
python scripts/04_run_synthesis.py

# Reproduce paper figures
python scripts/05_generate_figures.py
```

### Building the Paper

```bash
cd paper
pdflatex main.tex && pdflatex main.tex
```

## Key Results

| Dimension | Metric | Immune | Lung | Kidney |
|-----------|--------|--------|------|--------|
| Conditionality | Significant pairs (%) | 46.0 | 38.7 | 33.3 |
| Conditionality | Ceiling effect (%) | 80.8 | 76.2 | 82.4 |
| Directionality | Lag consistency (%) | 21.4 | 19.4 | 22.2 |
| Directionality | Velocity consistency (%) | 44.6 | 38.7 | 44.4 |
| Motifs | FFL enrichment *z* | 3.37 | 4.93 | 1.42 |
| Motifs | Feedback enrichment *z* | 27.79 | 22.41 | 18.67 |

All cross-dimension correlations satisfy |&rho;| < 0.15, confirming orthogonality.

## Citation

```bibtex
@article{kendiukhov2026beyond,
  title={Cell-State Conditionality, Temporal Fidelity, and Circuit Architecture
         in scGPT-Derived Gene Regulatory Networks},
  author={Kendiukhov, Ihor},
  year={2026},
  institution={University of T{\"u}bingen}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
