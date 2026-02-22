# Beyond Pairwise Edges: Cell-State Conditionality, Temporal Directionality, and Higher-Order Circuit Structure in Foundation-Model Gene Regulatory Networks

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This repository contains the code, data, and analysis scripts accompanying the paper:

> Kendiukhov, I. (2026). *Beyond Pairwise Edges: Cell-State Conditionality, Temporal Directionality, and Higher-Order Circuit Structure in Foundation-Model Gene Regulatory Networks.* University of Tübingen.

## Overview

Standard evaluation of GRN inference from single-cell foundation models treats every predicted edge as a static, context-free object. This paper presents a systematic "beyond pairwise" evaluation framework that tests three biologically important dimensions omitted by conventional benchmarks:

1. **Cell-state conditionality**: Do inferred edge strengths vary meaningfully across cell states?
2. **Temporal directionality**: Is the inferred TF→target direction temporally faithful?
3. **Higher-order circuit structure**: Do edges organize into enriched motif architectures?

We show that these three dimensions are largely orthogonal (|ρ| < 0.15), arguing that pairwise benchmarks alone give an incomplete picture of GRN inference quality.

## Repository Structure

```
repo/
├── README.md               # This file
├── LICENSE                  # MIT License
├── requirements.txt         # Python dependencies
├── environment.yml          # Conda environment specification
├── setup.py                 # Package installation
│
├── src/                     # Source code (analysis modules)
│   ├── conditionality/      # Dimension 1: cell-state conditionality
│   │   ├── __init__.py
│   │   ├── regime_partitioning.py
│   │   ├── permutation_test.py
│   │   ├── ceiling_effect.py
│   │   └── changepoint.py
│   │
│   ├── directionality/      # Dimension 2: temporal directionality
│   │   ├── __init__.py
│   │   ├── lagged_correlation.py
│   │   ├── velocity_proxy.py
│   │   ├── perturbation_validation.py
│   │   └── topology_features.py
│   │
│   ├── motifs/              # Dimension 3: higher-order circuits
│   │   ├── __init__.py
│   │   ├── triad_enumeration.py
│   │   ├── degree_preserving_null.py
│   │   ├── sign_coherence.py
│   │   └── pathway_aggregation.py
│   │
│   └── synthesis/           # Cross-dimension analysis
│       ├── __init__.py
│       ├── cross_dimension_correlation.py
│       └── quality_card.py
│
├── scripts/                 # Runnable analysis scripts
│   ├── 01_run_conditionality.py
│   ├── 02_run_directionality.py
│   ├── 03_run_motifs.py
│   ├── 04_run_synthesis.py
│   └── 05_generate_figures.py
│
├── data/                    # Data directory
│   ├── raw/                 # Raw input data (not tracked; see instructions)
│   │   └── .gitkeep
│   └── processed/           # Processed intermediate results
│       └── .gitkeep
│
├── paper/                   # Manuscript
│   ├── main.tex
│   ├── main.pdf
│   ├── figures/             # Generated figure PDFs
│   └── supplementary/       # Supplementary materials
│
└── tests/                   # Unit tests
    ├── test_conditionality.py
    ├── test_directionality.py
    └── test_motifs.py
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/Biodyn-AI/circuit-structure.git
cd circuit-structure

# Option 1: pip
pip install -r requirements.txt

# Option 2: conda
conda env create -f environment.yml
conda activate circuit-structure
```

### Data Setup

Raw data from Tabula Sapiens is available through the [CZ CELLxGENE portal](https://cellxgene.cziscience.com/).
scGPT edge scores are computed using the [scGPT-human checkpoint](https://github.com/bowang-lab/scGPT).

1. Download Tabula Sapiens immune, lung, and kidney tissues from CELLxGENE
2. Place `.h5ad` files in `data/raw/`
3. Run edge score extraction (see `scripts/01_run_conditionality.py` header for details)

### Running the Analysis

```bash
# Run each dimension analysis
python scripts/01_run_conditionality.py --tissue immune
python scripts/02_run_directionality.py --tissue immune
python scripts/03_run_motifs.py --tissue immune

# Cross-dimension synthesis
python scripts/04_run_synthesis.py

# Generate paper figures
python scripts/05_generate_figures.py
```

### Building the Paper

```bash
cd paper
pdflatex main.tex
pdflatex main.tex  # second pass for references
```

## Key Results

| Dimension | Key Metric | Immune | Lung | Kidney |
|-----------|-----------|--------|------|--------|
| Conditionality | Significant pairs (%) | 46.0 | 38.7 | 33.3 |
| Conditionality | Ceiling effect (%) | 80.8 | 76.2 | 82.4 |
| Directionality | Lag consistency (%) | 21.4 | 19.4 | 22.2 |
| Directionality | Velocity consistency (%) | 44.6 | 38.7 | 44.4 |
| Motifs | FFL enrichment z | 3.37 | 4.93 | 1.42 |
| Motifs | Feedback enrichment z | 27.79 | 22.41 | 18.67 |

Cross-dimension correlations are all |ρ| < 0.15, confirming orthogonality.

## Citation

```bibtex
@article{kendiukhov2026beyond,
  title={Beyond Pairwise Edges: Cell-State Conditionality, Temporal Directionality,
         and Higher-Order Circuit Structure in Foundation-Model Gene Regulatory Networks},
  author={Kendiukhov, Ihor},
  year={2026},
  institution={University of T{\"u}bingen}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
