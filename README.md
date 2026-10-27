# Null models and dependence in beyond-pairwise evaluation of single-cell co-expression networks

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Analysis code and manuscript sources for a statistical paper in preparation for *Statistical Applications in
Genetics and Molecular Biology* (I. Kendiukhov, University of Tübingen).

> **Status: in development (stage S0, infrastructure).** No results are reported yet. The earlier version of this
> repository ("Beyond Pairwise Edges" / "Cell-State Conditionality, Temporal Fidelity, and Circuit Architecture in
> scGPT-Derived Gene Regulatory Networks") is retired; see [LEGACY.md](LEGACY.md). It remains available at the tag
> `legacy-genes-genomics-2026` and should not be cited or reused.

## The question

Evaluations of single-cell co-expression networks increasingly ask questions beyond the single edge:

1. **C1, cell state.** Does a transcription factor-target association differ between cell states?
2. **C2, lead-lag.** Does the factor's expression profile precede the target's along pseudotime?
3. **C3, motifs.** Does a thresholded network contain more feed-forward triangles, or more factor-factor
   "feedback" dyads, than a null model predicts?
4. **C4, association.** Are these per-edge properties related to each other?

The paper asks what the tests in common use for these questions actually test, and how to make them test what is
claimed. Three dependence structures are the focus:

- cells nested in donors;
- smooth pseudotime profiles estimated from the same genes;
- symmetric and transitive correlation scores.

Each component combines three kinds of evidence:

- an identity or size-distortion formula for the standard test;
- simulations with known truth;
- real-data placebo contrasts on Tabula Sapiens, which measure each test's real-data size.

The objects studied are co-expression networks. No regulation or causal direction is inferred.

## Layout

```
src/sagmb/
  common.py            paths, PRESPECIFIED analysis decisions, seeds, thread caps, load guard, freeze guard
  decisions.py         dated decision log and freeze points (decisions_<module>.py hold each module's rows)
  data/inputs.py       reference inputs and Tabula Sapiens source files: fetch, register, verify (SHA-256)
  data/extract.py      stage S1: streaming extraction of the count layers into CSR extracts (capped per block;
                       kidney uncapped)
  data/extracted.py    the extracted-data format, its writer and readers
  data/states.py       cell_type -> analysis state (state map, excluded states, regime eligibility)
  data/marginals.py    stage S1: one-gene marginals, design tables and the gate-G1 design summary
  leadlag/pseudotime.py stage S1: lineage cells, gene split, DPT on ordering genes, half-sample DPTs
  stages.py            stage registry of the pipeline (implemented and planned stages, freeze levels)
  reproduce_all.py     single entry point: runs stages in dependency order, timings, manifests
  paper_assets/        number macros (numbers.tex), LaTeX tables, figure style, manuscript checker
  make_paper_assets.py CLI for the paper assets
  release_check.py     fresh-copy check: a clean copy of the repository regenerates the same tables
configs/sagmb/         freeze.json and configuration snapshots
data/sagmb/inputs/     inputs_manifest.json (the reference files themselves are fetched, not committed)
data/sagmb/tables/     every analysis table (CSV), the decision log analysis_decisions.csv, MANIFEST.sha256
paper/sagmb/           manuscript, supplement, references, submission builders
tests/sagmb/           pytest suite
```

Large intermediate outputs are written outside the repository:
- `../outputs/sagmb/` (override with `SAGMB_OUT`);
- `SAGMB_OUT_EXT` for expression extracts.

## Data

**Tabula Sapiens.** CELLxGENE Discover collection
[e5f58829-1a66-40b5-a624-9046778e74f5](https://cellxgene.cziscience.com/collections/e5f58829-1a66-40b5-a624-9046778e74f5),
schema 7.0.0, CC BY 4.0. Dataset versions:

| Dataset | Version | Role |
|---|---|---|
| Immune | `e62b0182-368f-4875-8ac1-f49e3d5eda60` | primary |
| Lung | `40f8b1a3-9f76-4ac4-8761-32078555ed4e` | descriptive |
| Kidney | `65ca6e36-73b0-4c88-b0f3-7b23b48844ad` | run-split placebo |

Set `SAGMB_EXT` to the directory that holds the files. `python -m sagmb.data.inputs h5ad` records their
metadata and SHA-256 values in the manifest.

**Regulatory references and gene tables:**
- CollecTRI and DoRothEA (via the OmniPath web service);
- TRRUST v2;
- the Lambert et al. (2018) human TF list;
- the HGNC complete set.

They are not redistributed. `python -m sagmb.data.inputs fetch --download` retrieves them from the recorded
upstream URLs, and `... verify` checks them against the SHA-256 values in `data/sagmb/inputs/inputs_manifest.json`.
Some upstream services change their content over time. The script installs a download only when its bytes or
its table content match the recorded copy, and otherwise reports the mismatch; the analysis refers to the recorded
version.

## Environment

The development environment is `environment-sagmb.yml` (Python 3.10, conda-forge). The exact versions of every
imported distribution are written to `requirements-sagmb.lock`. LaTeX needs `latexmk`, `pdflatex`, `natbib`,
`lineno` and `mathptmx`.

## Reproducing the paper

Run everything from the repository root with the environment's Python. `src/` must be on the path:

```bash
export PYTHONPATH=src
python -m sagmb.reproduce_all --list
python -m sagmb.reproduce_all --dry-run
python -m sagmb.reproduce_all --only decisions inputs paper_assets
python -m sagmb.reproduce_all --check-manifest
python -m pytest -q                      # data tests deselected; python -m pytest -q -m data reads local files
```

Individual stages:

```bash
python -m sagmb.decisions write all
python -m sagmb.decisions validate
python -m sagmb.data.inputs fetch
python -m sagmb.data.inputs verify
python -m sagmb.make_paper_assets all
python -m sagmb.make_paper_assets check
python -m sagmb.make_paper_assets refs --check
python -m sagmb.release_check --dest <empty directory> --only decisions inputs
```

Stage S1 (data layer; marginal and design quantities only, before F1). The three heavy stages need the Tabula
Sapiens files and wait for the load guard; `g1_summary` rebuilds the design tables and the gate-G1 summary
(`../outputs/sagmb/reports/g1_design_summary.md`) once the pseudotime outputs exist:

```bash
python -m sagmb.reproduce_all --only extract marginals pseudotime g1_summary --wait-busy 600 \
    --stage-args pseudotime=--restart-halves     # the S1 rerun after gate G1 (stored halves of another protocol)
python -m sagmb.data.extract all --dry-run          # selection and block counts from obs only (seconds)
python -m sagmb.data.extract all                    # immune, lung, kidney; --resume after an interruption
python -m sagmb.data.extract kidney --verify-only   # re-compare random cells with the source
python -m sagmb.data.marginals all                  # then: python -m sagmb.data.marginals tables
python -m sagmb.data.marginals check                # no output holds a statistic of two genes
python -m sagmb.leadlag.pseudotime all              # then: python -m sagmb.leadlag.pseudotime tables
python -m sagmb.leadlag.pseudotime all --restart-halves  # discard stored halves of another protocol (else exit 1)
```

Smoke runs on the 20k immune subset (`immune_subset_20000`, tests only) must point every output elsewhere
(`--out`, `--tables-dir`, `--reports-dir`, `--pseudotime-dir`); the modules refuse to write a smoke run into the
committed tables. The design tables are `data/sagmb/tables/design_{qc,blocks,states,state_review,universe,
edge_sets,donors,libraries,runs,run_ladder,lineages}.csv`.

Options of `reproduce_all`:
- `--tables-only`, `--from STAGE`, `--only STAGE ...`, `--skip STAGE ...`;
- `--repeat-check`;
- `--write-manifest` / `--check-manifest`;
- `--write-requirements` / `--write-environment`;
- `--force-busy`, `--wait-busy MIN`, `--busy-poll S`;
- `--stage-args STAGE=ARGS` (repeatable; appends ARGS to the stage's commands, e.g. `pseudotime=--restart-halves`);
- `--allow-dirty` (run a heavy stage on uncommitted code; recorded in the timing rows).

A heavy stage is refused (exit 75) while the machine is loaded (1-minute load average above 8 or less than
8 GiB of free memory), waits up to `--wait-busy MIN` minutes for the load to drop, or runs anyway with
`--force-busy`. The pseudotime stage checks the guard again between half-samples (`SAGMB_WAIT_BUSY`,
`SAGMB_FORCE_BUSY`). Every stage records its wall time and peak memory in
`data/sagmb/tables/pipeline_stage_timings.csv`, with the git head and whether its code was committed. A heavy
stage is refused (exit 3) on a working tree with uncommitted code unless `--allow-dirty` is given.

The S0 stages (`decisions`, `inputs`, `paper_assets`) and the S1 stages (`extract`, `marginals`, `pseudotime`,
`g1_summary`) are implemented. The later stages are registered as *planned* in `src/sagmb/stages.py` and refuse
to run.

## Prespecification

Every analysis choice that could be tuned on the application data is fixed in `PRESPECIFIED`
(`src/sagmb/common.py`). Each one is logged with its date in `data/sagmb/tables/analysis_decisions.csv`. The
values are frozen at two points:

- **F1:** the data layer, the simulation and component designs, and the rules that choose among alternatives
  from simulation results. It is written before any simulation runs.
- **F2:** the application settings, set by applying those rules by script. It is written before any
  application statistic is computed.

Every stage after a freeze refuses to run if the frozen values changed, unless the change is recorded as a dated
`post_hoc` row in the log. Looks at application data before a freeze are disclosed as `pre_freeze_look` rows.

## License

MIT; see [LICENSE](LICENSE).
