# How null models shape biological interpretation of single-cell co-expression networks

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Analysis code and results for the study by Ihor Kendiukhov, University of Tübingen. The primary study uses simulations with known structure and a B-cell to plasma-cell trajectory from Tabula Sapiens. Three exploratory comparisons examine how conclusions change when a different null model, unit of replication or summary of timing is used.

[Reproduce the comparisons](#empirical-comparisons) · [Comparison figure (PDF)](paper/biosystems/graphics/Figure1.pdf) · [Methods search](data/sagmb/literature/README.md) · [Primary study](#reproducing-the-paper)

![The lung network contained 570 triangles. Rewiring predicted 179.3 on average, while stratified expression permutations predicted 992.6.](paper/biosystems/graphics/Graphical_abstract.png)

| Exploratory comparison | What changed | Results |
| --- | --- | --- |
| [Alveolar cells](src/sagmb/motifs/app_nulls.py) | The 600-edge lung network had 570 triangles. Rewiring while preserving degrees gave a mean of 179.3. Rebuilding after shuffling expression within donor, cell type, sequencing run and depth groups gave 992.6. | [Counts at three edge budgets](data/sagmb/tables/app_alveolar_motif_nulls.csv) · [Gene panel](data/sagmb/tables/app_alveolar_motif_panel.csv) |
| [Paired blood T cells](src/sagmb/cond/paired_blood.py) | For 256 gene pairs across seven donors, the pooled analytical test rejected 16.62% of randomly labelled contrasts at a nominal 5%. Calibrating the same statistic with intact donor blocks gave 4.69%. | [Summary](data/sagmb/tables/paired_blood_summary.csv) · [Pairs](data/sagmb/tables/paired_blood_pairs.csv) · [Label swaps](data/sagmb/tables/paired_blood_swaps.csv) |
| [Lag profiles](src/sagmb/leadlag/lag_profile.py) | Opposing differences across lags can cancel in a signed mean. Only 248 of 6,155 fitted B-cell lineage profiles changed sign across the ten lags. This is a descriptive count. | [Simulation](data/sagmb/tables/lag_profile_simulation.csv) · [Screen](data/sagmb/tables/lag_profile_screen.csv) · [Named pairs](data/sagmb/tables/lag_profile_named.csv) |

These analyses examine co-expression. An undirected triangle does not establish a regulatory circuit, and inferred pseudotime does not measure elapsed time.

**Version history.** The [original release](https://github.com/Biodyn-AI/beyond-pairwise/tree/v1.0-sagmb) is archived under *Null models and dependence in beyond-pairwise evaluation of single-cell co-expression networks* ([primary code and tables](https://doi.org/10.5281/zenodo.24658122), [supporting outputs](https://doi.org/10.5281/zenodo.24658127)). Its [manuscript](paper/sagmb/main.tex) and [supplement](paper/sagmb/supplement.tex) describe the primary study. The three exploratory comparisons above are additions on `main`. Cite the Git commit used when reproducing them. The [legacy project](LEGACY.md) is retired.

## The question

The study asks how the choice of a statistical comparison changes what can be inferred from a co-expression network.

1. **Cell state (C1).** Does the association between a transcription factor and a target differ between cell states across donors?
2. **Lead–lag (C2).** Does the factor's expression profile precede the target's along an inferred trajectory?
3. **Motifs (C3).** Can shared expression programs or the distribution of gene degrees account for clustering?
4. **Association (C4).** How do measurement error and shared genes affect comparisons of these properties across edges?

The primary analyses combine mathematical results and simulations with known truth. The atlas applications illustrate how conclusions change in observed data, where regulatory truth is unknown. The association among edge properties (C4) is evaluated in simulation only.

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
  data/pinning.py      pinned simulation inputs: sim_design_inputs.csv, internal-disk copies, verified reader
  data/design_sets.py  membership lists of the edge sets (E_ref, E1 at every donor-count candidate, lung pairs) with
                       their eligible edge-states, donors and label blocks, from one-gene indicators
  leadlag/pseudotime.py stage S1: lineage cells, gene split, DPT on ordering genes, half-sample DPTs
  cond/stats.py        C1: within-block statistics of a gene pair on scales O, D, L and L2; Fisher z
  cond/unit.py         C1: grouped jackknife variance, unit statistic, donor-state value
  cond/stage2.py       C1: moment tau^2, CR2 covariance, Satterthwaite t, TREAT, HTZ omnibus, many-edge kernel
  cond/multiplicity.py C1: interval-null screen (BH or BY, Holm), point-null family, false-call counts
  cond/naive.py        C1: cell-level tests M0 and M0b, the size-distortion formula, the E5a decomposition
  cond/comparators.py  C1: comparators M1, PB1, HKSJ, cluster wild bootstrap, sign-flip test M3, memento wrapper
  sim/labels.py        cell ids and random-number stream labels in the grammar of sim.streams
  sim/store.py         replicate records of a design cell (part files, resume by replicate, run loop with shards)
  sim/summary.py       labels of the Monte Carlo rates, replicate bootstrap, paired differences, counts
  sim/cond/design.py   the 463 design cells of the C1 simulation with their replicate counts and analysis plans
  sim/cond/inputs.py   design values of the C1 simulator from the pinned inputs (libraries, detection and
                       reliability targets, E1 incidence, plasmode profiles)
  sim/cond/calibrate.py, generator.py, truth.py   calibration table, simulated datasets, true estimands
  sim/cond/replicate.py, tables.py   every planned method on one dataset; the summary tables of sim.cond_metrics
  sim/cond/s4a.py, s4b.py, s5.py, s6.py   the scenarios with their own generator or analysis
  sim/cond/rules.py    the three C1 switching rules as functions of the simulation tables
  sim/cond/run.py, __main__.py   command line of the C1 simulation
  motifs/streams.py    C3: labels of every method draw (application and simulation forms)
  motifs/graph.py, scores.py   C3: candidate pairs, edge budget, triangle and dyad statistics; scores S1 and S2
  motifs/swaps.py      C3: swap chains of the graph nulls N1, N1b, N3, N3b, Monte Carlo p-values, mixing rule
  motifs/copula.py, k_choice.py   C3: latent correlation by the zero-inflated bridge, factoring, the choice of k
  motifs/n4.py, n4w.py, n4r.py   C3: the copula k-factor null N4, its within-block form, the null with regulation
  motifs/jackknife.py, labels.py   C3: donor-jackknife variance and interval, the four labels
  motifs/closure.py, size_formula.py   C3: the triangle-closure test; analytic triangle expectations
  motifs/pipeline.py   C3: the analysis of one dataset as composable blocks
  sim/motifs/design.py, inputs.py   the cells of the C3 simulation; its real-design inputs
  sim/motifs/generator.py, dsep.py, truth.py   known-truth datasets, d-separation and provenance, true values
  sim/motifs/replicate.py, tables.py   the method list of each arm on one replicate; the summary tables
  sim/motifs/rules.py  the three C3 switching rules and the coverage flag as functions of the simulation tables
  sim/motifs/run.py, __main__.py   command line of the C3 simulation
  leadlag/streams.py   C2: labels of the application draws
  leadlag/curves.py    C2: gene curves on the lattice with donor effects, R2_t, class, half-rise position, screen
  leadlag/theta.py     C2: grid and lags of each window, theta_P, theta_S, orientation, peak lag, Delta_half
  leadlag/halfsample.py   C2: half-sample inference M7, M7c, M8, M9 as pure functions; BH calls
  leadlag/matching.py, m10.py   C2: matched controls and decoys; the global test with its comparators and intervals
  leadlag/naive.py, resid.py   C2: M1 to M6 and M13; the residual correlation with M12 and the surrogate M11
  leadlag/size_formula.py   C2: size-distortion formula of the shuffle test
  leadlag/pipeline.py  C2: orderings, donor and cell halves, pair statistics and the half-sample block of one run
  sim/leadlag/design.py, inputs.py   the designs of the C2 simulation; its inputs and derived scalars
  sim/leadlag/shapes.py, expect.py   gene shapes and mechanisms; exact expectations and calibration
  sim/leadlag/dgp.py, truth.py   cells, libraries, parameter pools and counts; truths of genes and pairs
  sim/leadlag/m10design.py   the design of the global test: graph, pools, cells
  sim/leadlag/replicate_core.py, replicate_mimic.py, replicate_m10.py   the analysis of one dataset as record rows
  sim/leadlag/tables.py, rules.py   summary and switch tables; the three C2 switching rules
  sim/leadlag/run.py, __main__.py   command line of the C2 simulation
  sim/intervals.py     Monte Carlo intervals of shared.mc_interval, its count tables, half-up decimal rounding
  sim/c4_model.py      C4 operating-characteristic model shared by register entries 10-13 of sim.switch_register
  sim/design_thresholds.py design-threshold checks of sim.replicate_policy (D)
  stages.py            stage registry of the pipeline (implemented and planned stages, freeze levels)
  reproduce_all.py     single entry point: runs stages in dependency order, timings, manifests
  paper_assets/        number macros (numbers.tex), LaTeX tables, figure style, manuscript checker,
                       licensed-sentence guard and exactly-one check
  make_paper_assets.py CLI for the paper assets
  release_check.py     fresh-copy check: a clean copy of the repository regenerates the same tables
configs/sagmb/         freeze.json and configuration snapshots
data/sagmb/inputs/     inputs_manifest.json (the reference files themselves are fetched, not committed)
data/sagmb/tables/     every analysis table (CSV), the decision log analysis_decisions.csv, MANIFEST.sha256
paper/sagmb/           primary article, supplement, references and table fragments
paper/biosystems/graphics/   comparison plots and their generator
data/sagmb/literature/      PubMed queries and records
tests/sagmb/           pytest suite; sim_arithmetic/ holds the harness and entry modules of the arithmetic test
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
| Lung | `40f8b1a3-9f76-4ac4-8761-32078555ed4e` | exploratory alveolar motif comparison |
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
imported distribution are written to `requirements-sagmb.lock` by
`PYTHONPATH=src python -m sagmb.reproduce_all --write-requirements`.

The lock also pins memento-de 0.1.3, the replicate-aware comparator of C1 (prespecified key `cond.memento`), by
version, whether or not a module imports it. The comment above its line records the wheel the pipeline environment
was installed from (`memento_de-0.1.3-py3-none-any.whl`) and the wheel's SHA-256, the digest PyPI publishes. pip
does not check a hash in a comment; to check it, compare it with `shasum -a 256` of the wheel that
`python -m pip download memento-de==0.1.3 --no-deps --only-binary=:all: -d <dir>` fetches. Writing the lock fails
when memento-de is not installed, is installed at another version, or its `direct_url.json` (the install record
of PEP 610) names another archive, an archive without a SHA-256, or a directory or VCS checkout. An install that
leaves no `direct_url.json` (from an index, or by a tool that writes none) keeps no record of its wheel, so then
only the version is checked.

Besides memento-de, the lock pins the runtime dependencies that it declares, at their installed versions: its
`Requires-Dist` entries that need no extra and whose environment marker, if any, holds in the running
interpreter, first level only (not their own dependencies). A dependency that the lock does not pin otherwise
gets a line that ends with `# declared dependency of memento-de`. Writing the lock also fails when one of them is
not installed or its installed version does not satisfy the version range that memento-de declares for it.

`environment-sagmb.yml` installs memento-de 0.1.3 from PyPI with pip; such an install keeps no record of its
wheel, so only its version is checked.

After F1 the lock is frozen: the F1 freeze note cites the SHA-256 of `requirements-sagmb.lock` (prespecified key
`cond.memento`). Once `configs/sagmb/freeze.json` records F1, `--write-requirements` keeps an existing lock and
overwrites it only with `--after-freeze-row ROW_ID`, the id of the decision-log row that authorises the rewrite.
The row must:
- appear exactly once in `data/sagmb/tables/analysis_decisions.csv`;
- be dated on a later day than the F1 freeze (a row of the freeze day may predate the freeze);
- have one of the decision log's statuses other than `superseded`;
- have a non-blank id on one line (the header records it on comment lines).

The rewritten lock's header records the row (id, status, date and the freeze date) and the command that
regenerates the file. Nothing is written and the command exits 2 when:
- the lock exists and no row is named;
- a named row fails one of these tests (also for a lock that does not exist);
- the freeze file cannot be read, or, when a row is named, the decision log cannot be read.

Before F1 the lock is written without a row. Naming a row before F1 is refused, since no lock is frozen yet, and
`--after-freeze-row` without `--write-requirements` is refused too (both exit 2). A lock that does not exist needs
no row. A row named for it all the same is checked in the same way and recorded in the header: the lock that the
F1 note cites was removed, and the row records under which it was replaced.

```bash
PYTHONPATH=src python -m sagmb.reproduce_all --write-requirements                            # before F1 or no lock
PYTHONPATH=src python -m sagmb.reproduce_all --write-requirements --after-freeze-row ROW_ID  # after F1: rewrite
```

LaTeX needs `latexmk`, `pdflatex`, `natbib`, `lineno` and `mathptmx`.

## Reproducing the paper

This section covers the original four simulation studies and lineage application. Use the [empirical comparison commands](#empirical-comparisons) separately to run the three additional analyses.

Run everything from the repository root with the environment's Python. `src/` must be on the path:

```bash
export PYTHONPATH=src
python -m sagmb.reproduce_all --list
python -m sagmb.reproduce_all --dry-run
python -m sagmb.reproduce_all --only decisions inputs paper_assets
python -m sagmb.reproduce_all --check-manifest
python -m pytest -q                      # markers data and arithmetic deselected: -m data, -m arithmetic
python -m pytest -q -m data              # tests that read local files outside the repository (skipped if absent)
python -m pytest -q -m key_files         # tests on the drafted F1 key files of SAGMB_DRAFT_KEY_DIR (else skipped)
python -m pytest -q -m arithmetic        # the arithmetic test (hours; key source below) and the C4 planning prints
```

Tests marked `key_files` read the drafted F1 key files (`keys_*.json`) from the folder that the environment
variable `SAGMB_DRAFT_KEY_DIR` names; the folder is outside the repository, and the tests skip when it is unset.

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

Licensed sentences (the outcome sentences, frozen at F1). The keys `cond.licensed_sentences`,
`leadlag.licensed_sentences`, `motifs.licensed_sentences` and `assoc.licensed_sentences` (C1 to C4) group
sentences into result slots and give each sentence a condition: a Python expression (literals, comparisons, `in`
over a tuple, `and`, `or`, `not`) over `numbers.tex` macros, written `{nName}` (a number) or `{wName}` (a wording
choice). The key that binds a macro declares its value domain and the joint constraints between macros, on lines
that begin `- condition-macro domains: ` and `- joint constraints: `. In an interval domain, `-inf` and `inf` are
bounds, not values.

```bash
python -m sagmb.paper_assets.licensed check                # exactly-one check of every slot (keys of PRESPECIFIED)
python -m sagmb.paper_assets.licensed check --key-dir DIR  # the same on drafted key files DIR/keys_*.json
python -m sagmb.paper_assets.licensed check --slots        # also one line per slot (with or without --key-dir)
```

Since the F1 write the four keys are in `PRESPECIFIED`, and `check` without `--key-dir` checks them as written (before
the write it reported them missing and exited 1). `--key-dir` reads key texts from the files `keys_*.json` of DIR
instead, the drafted key files from which the keys were written: each an object with a list `keys` of `{key, text}`
items.

The check enumerates, slot by slot, assignments of points of the declared domains in two passes. An assignment is
admissible when it satisfies the joint constraints that apply to the slot, and the check prints the counts of
admissible assignments of each pass per component. NaN and 'none' are tried wherever a domain declares them, and a
count only at integers. A template member (a quoted member that contains `<...>` and stands for every string of
that form) is tried as filled instances that the slot names nowhere and as the strings of its form that the slot
names. Macros compared with each other share their points, so every order and every tie between them is tried.

- The first pass is the one that `shared.wording_rule` describes: an interval is tried at, between and beyond the
  literals that the slot's conditions compare it with. Its counts of admissible assignments are the reported ones;
  `check` prints those of the second pass marked `with constraint points`.
- The second pass, with constraint points, also takes the literals, the compared macros and the strings of the
  joint constraints that apply to the slot. Except for the order comparison below, each of its points then stands
  for a region on which every condition and every applied constraint keeps its truth value. So this pass covers
  every admissible assignment, also in a region that only a joint constraint delimits, which the first pass can
  miss.

Two limits hold for both passes. First, a template member is tried only at the instances and strings above, so an
order comparison (`<`, `<=`, `>`, `>=`) of a wording macro with a template member is not covered, and both passes
can pass a slot that the guard refuses at an instance that they do not try. Compare such a macro with `==`, `!=`,
`in` or `not in` only. Second, a joint constraint applies to a slot only when the slot's conditions read every
macro that it names. So a pass can try, and fail at, an assignment that only a constraint which does not apply to
the slot excludes; this hides no gap.

A slot passes only when both passes do; otherwise `check` exits 1. A pass fails when an admissible assignment has
no true condition or more than one, when a condition or a constraint cannot be evaluated, or when none of the
assignments that it tries is admissible. It also fails when it is not enumerated: more than 2,000,000 assignments
in the slot, or macros with template members compared with each other that share no template member. A pass also
fails when a selected sentence would print a condition macro at a value that the guard refuses to print.
Sentences that no admissible assignment selects are listed as information and fail no slot. Key texts outside the
format stop the check before it enumerates anything (exit 1); slots whose conditions read a macro without a
declared domain are listed together in one such error.

The guard `sagmb.paper_assets.licensed.guard(texts, values)` (a function; no command runs it yet) takes the key
texts by key name and the macro values of one outcome by macro name (`nName`, `wName`) and returns the selected
sentence of every slot. Like the check, it stops on key texts outside the format (`LicensedError`). It raises
`GuardError`, with the problems it finds, on:
- a missing value;
- a value outside its declared domain (`-inf` and `inf` lie outside every interval);
- a violated joint constraint, or one that cannot be evaluated (every constraint whose macros all have values,
  also one that applies to no slot);
- a slot with no true condition or more than one, or with a condition that cannot be evaluated;
- a selected sentence that would print a macro whose value is NaN, an infinite number, a boolean or 'none'.

Tests: `python -m pytest -q tests/sagmb/test_licensed_sentences.py`. The check on the drafted F1 key files, which
are outside the repository, is deselected by default; it runs with
`python -m pytest -q -m key_files tests/sagmb/test_licensed_sentences.py` when `SAGMB_DRAFT_KEY_DIR` names their
folder, and is skipped otherwise.

The written F1 keys. `python -m pytest -q tests/sagmb/test_prespecified_f1.py` checks the keys as `PRESPECIFIED` holds
them: their formats, the declared domains and joint constraints, exactly one sentence per slot in every admissible
outcome, no macro with two specifications (the component parts of `numbers.tex` are not written yet), and the
constants that code reads from key texts. Run as a script
(`PYTHONPATH=src python tests/sagmb/test_prespecified_f1.py`), the file prints the counts it records. The rows of the
F1 write in the decision log are those of the row module `f1` (`python -m sagmb.decisions write f1`, also part of
`write all`); `python -m pytest -q tests/sagmb/test_decisions_f1.py` checks them: one row per key with the value
written, the rows of the author's decisions, public wording, and that every key and row that a row cites exists. The
write also changes four rows of the row module `paper_assets`: it restates `pa_wording_exactly_one` (the earlier text
stays as `pa_wording_exactly_one~s0`, superseded), adds `pa_assoc_outcome_labels` and extends the note of
`pa_tost_outcomes`; `python -m pytest -q tests/sagmb/test_paper_assets_decisions.py` checks them.

Stage S1 (data layer; marginal and design quantities only, before F1). The three heavy stages need the Tabula
Sapiens files and wait for the load guard; `g1_summary` rebuilds the design tables and the gate-G1 summary
(`../outputs/sagmb/reports/g1_design_summary.md`) once the pseudotime outputs exist:

```bash
python -m sagmb.reproduce_all --only extract marginals pseudotime g1_summary --wait-busy 600 \
    --stage-args pseudotime=--restart-halves     # the S1 rerun after gate G1 (stored halves of another protocol)
python -m sagmb.data.extract all --dry-run          # selection and block counts from obs and indptr only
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

Pinned simulation inputs (stage `pin_inputs`, key `sim.design_inputs`). Before F1,
`data/sagmb/tables/sim_design_inputs.csv` pins every file of application data that a simulation or the design_sets
stage reads (classes (a)-(c) of `sim.design_inputs`). Not rows: the outputs of design_sets and assoc_design, which
are written after F1; the extract files on the external drive (the stages read the copies below instead); the run
records (`extract_meta.json`, `marginals_meta.json`, `run_info.json`, `copy_meta.json`); and the reference inputs,
which `data/sagmb/inputs/inputs_manifest.json` pins. The table has one row per file, with the columns `path`
(`{TABLES}/...` or `{OUT}/...`, never a machine path), `sha256` and `rows`, sorted by path, with LF line ends and
no index; the F1 freeze note cites its SHA-256. Its 43 rows are:
- the seven committed design tables that the keys name as inputs,
  `design_{blocks,edge_sets,libraries,lineages,runs,states,universe}.csv`;
- the marginals outputs of immune and lung (five files each) and the pseudotime outputs of the three lineages (six
  files each), pinned where they are on the internal disk;
- copies on the internal disk, under `../outputs/sagmb/pinned/`: the per-cell design columns of the in-cap cells of
  immune and lung (`<dataset>/cells_design.parquet`, never `observation_joinid`), and the decontX counts of each
  lineage's screened E genes, stored one row per gene (`<lineage>/counts_decontx_screened_E.h5`, with its gene
  index `<lineage>/genes_screened_E.parquet`).

A count copy is identified by the content hash of its CSR arrays, every other file by the SHA-256 of its bytes. A
stage reads a pinned input only through `sagmb.data.pinning.pinned_path(path)`. `path` is the listed form
(`{OUT}/marginals/immune/state_genes.parquet`) or a file-system path under the folder of `{TABLES}`
(`data/sagmb/tables`) or of `{OUT}` (`../outputs/sagmb/`, or `SAGMB_OUT`), expressed against its root as written: a
folder of a root that is a symbolic link elsewhere inside that root keeps its listed path, and a link that leads
outside its root or onto the external drive is refused as in the listed form. `pinned_path` returns the resolved
path once the file's identity and rows equal its row, and raises on an unlisted, missing or changed file, on a
missing table and on a path outside `{TABLES}` and `{OUT}` or on the external drive. Each row of
`sagmb.data.pinning.REQUIRED` also carries the keys that make a stage read the file; the docstring of `Required`
states when a key is listed. The key lists are documentation, which the tests check: no stage reads them, and the
table holds only `path`, `sha256` and `rows`.

The stage comes after `g1_summary` and before the gate `freeze_F1`. Before F1 it runs
`python -m sagmb.data.pinning copy`, then `python -m sagmb.data.pinning write --expect-run 20261027_120053_112085`.
That id is the S1 run after gate G1 (`shared.s1_reference_run`), so `write` refuses marginals and pseudotime
outputs written by another run. The stage is heavy because `copy` reads the external drive: it waits for the load
guard and runs only on committed code. The tables-only path runs `python -m sagmb.data.pinning check`. The check is
light, recomputes every row, writes nothing and exits 1 on any difference; before the pinning has run, it reports
the table missing.

Once the F1 freeze is written (`configs/sagmb/freeze.json` records F1; the write of the F1 keys does not count),
`copy` and `write` refuse to overwrite the pins, so every run of the stage takes `check`, on the full path too. The
stage is then light, with no load guard and no dirty guard. The dry run shows the check, while `--list` shows the
registered commands. On the full path (a run or a dry run), a freeze file that cannot be read refuses any selection
that holds the stage, before anything runs (exit 2).

`--repeat-check` compares `data/sagmb/tables/sim_design_inputs.csv` and these copies under
`../outputs/sagmb/pinned/`:
- `<dataset>/cells_design.parquet`;
- `<lineage>/genes_screened_E.parquet`;
- `<lineage>/counts_decontx_screened_E.h5`.

It does not compare the run record `copy_meta.json`.

```bash
python -m sagmb.reproduce_all --only pin_inputs --wait-busy 600     # before F1: copy, then write (after F1: check)
python -m sagmb.reproduce_all --tables-only --only pin_inputs       # the check only (light)
python -m sagmb.reproduce_all --dry-run --only pin_inputs           # the commands a run would take now
python -m sagmb.data.pinning copy [--wait-busy MIN | --force-busy]  # the only step that reads the external drive
python -m sagmb.data.pinning write [--expect-run RUN_ID]            # writes the table and prints its SHA-256
python -m sagmb.data.pinning check                                  # recomputes every row; exit 1 on a difference
python -m pytest -q tests/sagmb/test_pinning.py                     # synthetic fixtures; -m data: the real files
python -m pytest -q -m key_files tests/sagmb/test_pinning.py        # drafted F1 key files (SAGMB_DRAFT_KEY_DIR)
```

What each command refuses or reports:
- `copy` refuses before it reads anything when an `{OUT}` row resolves onto the external drive (for example with
  `SAGMB_OUT` set there). It refuses before it writes anything when the pseudotime outputs do not give the design
  values of the committed `design_lineages.csv`, or when an extract is not the one that `design_lineages.csv`, its
  decontX count file, its `extract_meta.json` and the dataset's `marginals_meta.json` record. It copies bytes and
  computes no statistic on any count. It checks the extract again after the copies and writes `copy_meta.json` only
  when nothing changed; every copy is then checked against an allowlist (design columns only, no
  `observation_joinid`, one gene axis).
- `write` refuses an `{OUT}` row on the external drive, copies that fail the allowlist or have no
  `copy_meta.json`, a missing or unreadable input, a marginals output without its `marginals_meta.json` or whose
  bytes differ from it, copies read from another extract than that meta records, an unfinished pseudotime run or
  one whose design values are not those of `design_lineages.csv`, and, with `--expect-run`, outputs of another
  `reproduce_all` run.
- `check` lists each difference: identity, rows, a missing or unreadable file, a required path not listed or a
  listed one not required, non-canonical bytes and the copy allowlist. With an `{OUT}` row refused, it lists the
  refused rows and reads no copy.

The load guard of `copy` is that of a heavy stage. It is checked before the first read of the external drive and
before each copy: while the machine is busy, `copy` polls every 60 s for at most `--wait-busy MIN` minutes
(default `SAGMB_WAIT_BUSY`, else 0) and then exits 75; `--force-busy` or `SAGMB_FORCE_BUSY=1` skips it. Once
`configs/sagmb/freeze.json` records F1, `copy` refuses to overwrite an existing copy and `write` an existing table.
Exit codes: 0 ok; 1 refused or a difference found; 75 the machine stayed busy (`copy`).

The tests run on synthetic fixtures; the test of the committed table skips while the F1 sections are pending, and
`-m data` checks the real files (skipped when they are absent). The key-file test is marked `data` too, so
`-m data` runs it as well, and `-m key_files` runs it alone (skipped without `SAGMB_DRAFT_KEY_DIR`). It checks that
the drafted F1 key texts still hold the phrases that the key lists of `REQUIRED` rest on, that every key of a row
is a drafted or `PRESPECIFIED` key, and that a key whose text names a committed design table is on that table's
row, except the keys that name it only for the real-data application and `sim.design_inputs`, which requires every
row. With `-m key_files`, `tests/sagmb/test_reproduce_all.py` also checks that the run that the stage passes to
`write --expect-run` is the one that the drafted `shared.s1_reference_run` names.

The fresh-copy check (`python -m sagmb.release_check --dest <empty directory> ...`) moves the copy's committed
tables aside, so a table counts as reproduced only if the tables-only run writes it again. It keeps two kinds of
table in place:
- the tables a run updates rather than writes: `analysis_decisions.csv`, `pipeline_stage_timings.csv` and
  `pipeline_release_check.csv`;
- `sim_design_inputs.csv`.

Only `python -m sagmb.data.pinning write` writes `sim_design_inputs.csv`, and the stage runs it on its full path
before F1 only. The tables-only check reads the table against the pinned files and never writes it. The kept table
is still compared, so a run that changes it fails the check. The tables-only check opens the pinned count copies
with h5py, and the input trace (`--trace-inputs`) does not see such reads, so a supporting archive built from a
traced run must add these copies itself:

```bash
python -m sagmb.release_check --release-archive ../outputs/sagmb/pipeline/logs/<run id> \
    --archive-extra 'outputs/sagmb/pinned/*/counts_decontx_screened_E.h5'
python -m pytest -q tests/sagmb/test_reproduce_all.py tests/sagmb/test_release_check.py   # stage, lock, kept table
```

Options of `reproduce_all`:
- `--tables-only`, `--from STAGE`, `--only STAGE ...`, `--skip STAGE ...`;
- `--repeat-check`;
- `--write-manifest` / `--check-manifest`;
- `--write-requirements [--after-freeze-row ROW_ID]` / `--write-environment`;
- `--force-busy`, `--wait-busy MIN`, `--busy-poll S`;
- `--stage-args STAGE=ARGS` (repeatable; appends ARGS to the stage's commands, e.g. `pseudotime=--restart-halves`);
- `--allow-dirty` (run a heavy stage on uncommitted code; recorded in the timing rows).

A heavy stage is refused (exit 75) while the machine is loaded (1-minute load average above 8 or less than
8 GiB of free memory), waits up to `--wait-busy MIN` minutes for the load to drop, or runs anyway with
`--force-busy`. The pseudotime stage checks the guard again between half-samples (`SAGMB_WAIT_BUSY`,
`SAGMB_FORCE_BUSY`). Every stage records its wall time and peak memory in
`data/sagmb/tables/pipeline_stage_timings.csv`, with the git head and whether its code was committed. A heavy
stage is refused (exit 3) on a working tree with uncommitted code unless `--allow-dirty` is given.

The S0 stages (`decisions`, `inputs`, `paper_assets`), the S1 stages (`extract`, `marginals`, `pseudotime`,
`g1_summary`) and the pinning stage `pin_inputs` are implemented. The later stages are registered as *planned* in
`src/sagmb/stages.py` and refuse to run.

Simulation layer (`src/sagmb/sim/`; no stage runs it yet, and the simulation stages build on it after F1).
`sagmb.sim.intervals` implements the interval clauses of `shared.mc_interval`, which the C4 model, the
design-threshold checks and the arithmetic test share:
- Clopper-Pearson intervals by Beta quantiles;
- per n, the largest passing count (upper limit at most a threshold) and the smallest vetoing count (lower limit
  above it), and their tables for n = 0, ..., n_max (`passing_table`, `vetoing_table`);
- Korn-Graubard pooled rates, with the degrees-of-freedom factor of exception (3), in scalar and array forms;
- the Bradley label probabilities, the mean and RMSE intervals, and half-up decimal rounding (never `round()` on a
  float).

C4 model (`sagmb.sim.c4_model`): the operating-characteristic model shared by register entries 10-13 of
`sim.switch_register` (`assoc.reliability_floor_rule`, `assoc.m_latent_rule`, `assoc.kappa_se_rule`,
`assoc.partial_rule`). It is design arithmetic only: it reads no file, `PRESPECIFIED` or simulation output.
- The law of rel^ is N(rel, (0.75 k (1 - rel^2))^2 / n_eff), truncated to [max(-0.5, rel - 7 SD),
  min(0.999, rel + 7 SD)] and renormalised there, SD being the standard deviation of that normal law, as register
  entry 10 and `assoc.kappa_se_rule` state it (`TRUNC_SD`, `TRUNC_LOW`, `TRUNC_HIGH`). Given rel^, a bootstrap
  replicate's rel* is N(g, (1.1 k (1 - g^2))^2 / n_eff) with g = rel^ / (rel^ + a (1 - rel^)) and the noise
  factor a = 2.13 (`A_NOISE`). A replicate is excluded when more than 25 of its B = 500 bootstrap replicates have
  rel*_X <= 0 or rel*_Y <= 0. k = 1 for a continuous property and k = f^2 for a tetrachoric one
  (`tetrachoric_factor`).
- The integration method is always a parameter: `EXACT` (the stated law: composite Gauss-Legendre, each threshold
  an integration limit), `GRID801` (the planning grid) or `EVEN1600`.
- The deff of the main structure is a parameter `deff` (default 8.3, `DEFF_MAIN`) of `unit_neff`,
  `category_probs`, `sim_floor` and `expected_count`. Arm F is read at n_eff deff / (1 + 4 (deff - 1))
  (`deff_arm_f`; 8.3 / 30.2 at the design deff). Arm G takes n_e / n_eff through `KappaCell.size`: |E1(J)| /
  |E1(J*)| in the register's projection (`arm_g_sizes`), and n_c(J) / n_eff from the `assoc.e4` sizes at the
  application.
- The model draws of entries 10, 11 and 13 (`sim_floor`, `sim_m_latent`, `sim_partial`) read the count tables of
  `shared.mc_interval` from `sagmb.sim.intervals`: `passing_table`, the largest count whose upper limit is
  <= 0.075, and `vetoing_table`, the smallest count whose lower limit is > 0.075, for n = 0 to max(60,000, the
  design's total R). `cp_tables(nmax)` returns both for n = 0, ..., nmax (default 60,000); the module keeps no copy
  of their Clopper-Pearson arithmetic. The tables are cached, four at a time, and are read-only. n = 0 has no
  interval, so its entries are -1 and 1. Any nmax >= 0 is accepted. Building the 60,000 tables takes about 3 s of
  CPU, once per process.
- Entry 12: the design-expected counts E_c (`expected_count`) and the units of the maximum (`kappa_units`); each
  E_c and each level-pool sum is rounded to six decimals before it is compared with 50 (`round_count`).
- Every simulation takes a numpy Generator or an integer seed.

```bash
python -m pytest -q tests/sagmb/test_c4_model.py tests/sagmb/test_sim_intervals.py   # about 19 s
python -m pytest -q -m arithmetic tests/sagmb/test_c4_model.py   # 39 tests, about 4 min: the planning prints
python -m pytest -q -m key_files tests/sagmb/test_c4_model.py    # drafted F1 key files (SAGMB_DRAFT_KEY_DIR)
```

- The default run checks the constants and units of the approved package, that the tables are the shared count
  tables (at single n and as whole arrays), the truncated law, and the planning outputs of the model at their
  seeds.
- The default run also compares `kg_upper`, the Korn-Graubard upper limit of the arm-H dependence bound
  (`sim_floor` with `h_dep='full'`), with the rule of `sagmb.sim.intervals`. Wherever there is an interval, it
  equals `kg_limits` bit for bit on the statistics of the same pools: 50,000 random pools, the 360,000 pools of the
  bound at the planning seed, and pools with R_+ = 2, p_hat 0 or 1, or a large N. On the pools' replicate lists it
  agrees with `korn_graubard` within 1e-13 (relative). A pool without an interval (N = 0 or R_+ = 1) licenses
  under neither. `kg_upper` computes in the type of its counts, so it gives another limit for integer counts whose
  N^2 overflows (int64 from N = 3,037,000,500, int32 from 46,341) and for float32 or float16 counts; these cases
  are marked xfail. `sim_floor` passes int64 counts, so no model draw is affected.
- The arithmetic run reproduces every printed planning figure of the model at its seeds and includes a table to
  n = 2^18 = 262,144.
- The key-file test checks that the model's numbers occur in the drafted F1 key texts, among them the truncated law
  in register entry 10 and `assoc.kappa_se_rule` with the truncation constants 7, -0.5 and 0.999.

Design-threshold checks (`sagmb.sim.design_thresholds`, `sim.replicate_policy` (D)). The module computes by planning
arithmetic, with no simulator code and no application outcome, the design quantities on which the operating
characteristics of register entries 1, 2, 3 and 6 of `sim.switch_register` depend. It compares each with the boundary
count that its rule key gives (2,061 and 2,003 of 3,000, 50 of 500), the largest FDP SD (0.06935, printed 0.069) or
its trigger (s_F1 < 0.453, strict); an expected count is rounded to six decimals before the comparison.
`sim.replicate_policy` (D) asks for these checks before `PRESPECIFIED` is written; they ran on the pinned inputs
before the F1 write (rows `f1w_thresholds_pass` and `sim_cap_01` of the decision log).
- Entry 1 (`cond.j_min_rule`): the expected testable count (CR2 df >= 4) of each of the 30 check cells at J = 5
  and J = 16, from the key's design Monte Carlo, computed twice: on the stream of the planning run that the key
  names (2,000 replicates per cell), and at 300,000 replicates per cell with the seed label and the draws of the
  arithmetic test's entry module, judged by the whole 95% interval (a cell whose interval straddles the boundary is
  undecided). The key's low end 0.77 of the J = 5 testable fractions is the second computation's value; the
  planning run gave 0.777. A check whose two verdicts differ is `undecided` too.
- Entry 2 (`cond.l_scale_switch`): the expected L-testable counts of the 24 named cells, and of the 42 veto cells
  among their first 500 replicates; a veto cell below 50 is not read, and the figures are restated on the cells
  read. The entry states one unit L-eligibility for both detection pairs, the pooled planning value 0.5325
  (0.75 x 0.71), because no design quantity gives a pair-specific value; the 18 low-pair veto cells are computed at
  it, and the record's list `not_computed_at_own_pair` is empty. The list names the cells of a pair only when a
  caller gives that pair no value; they then take the value of the median pair.
- Entry 3 (`cond.fdr_claim_rule`): the per-replicate FDP SD of the S4b cells T2 and T3 at J* = 5, 8, 12 and 16 and
  the design effect 10, with |E1(J*)| from the pinned `design_edge_sets.csv`.
- Entry 6 (`leadlag.theta_s_rule`): the pool share s_F1 of mimic_B_plasma, from the pinned `gene_temporal.parquet`
  of B_plasma and `dataset_genes.parquet` of immune, with CollecTRI from the hash-checked reference registry.
- Entries 10, 11 and 13 (`assoc.reliability_floor_rule`, `assoc.m_latent_rule`, `assoc.partial_rule`): their C4
  figures are computed and classified once, by the arithmetic test below. Each run with `--arithmetic-report`
  copies into the records every figure of these entries that has a flag role, from the JSON report of the
  arithmetic test (format 2 or later), with the report's SHA-256.

```bash
python -m sagmb.sim.design_thresholds run --out FILE                  # entries 1, 2, 3 and 6
python -m sagmb.sim.design_thresholds run --out FILE --entries 1 2    # no pinned input needed (about 2.5 min)
python -m sagmb.sim.design_thresholds run --out FILE --arithmetic-report REPORT                    # and 10, 11, 13
python -m sagmb.sim.design_thresholds run --out FILE --entries 10 11 13 --arithmetic-report REPORT  # C4 alone
python -m pytest -q tests/sagmb/test_design_thresholds.py             # under a minute
```

FILE gets one JSON record per check: 13 for entries 1, 2, 3 and 6, and two for each C4 entry (its low-resolution
and its low-protection list). It also holds the SHA-256 of the module's file as it was imported (`code_sha256`; an
edit made while the run goes on does not change it) and, with entry 1, the seeds of its two computations. Each
record holds:
- entry, rule key, check, figure, threshold and boundary;
- the verdict: `pass`, `fail` (with its low-resolution or low-protection flag), `restated` (a veto cell not read)
  or `undecided`;
- for a failed check of entries 1, 2, 3 and 6, the R that would restore it and its cost at the planning unit
  costs, per failing cell and for the check (a cell whose decided fraction is below 0.5 has no such R, and its
  check is not restorable);
- the operating characteristic and the SHA-256 of every input read, with the cells (entries 1 and 2), the cell
  and its design (entry 3), the screen-pass shares (entry 6) or the copied figures (entries 10, 11 and 13).

With `--arithmetic-report`, FILE also records what the run read of the report: its format, rule and thresholds,
its key source (kind, number of keys, the SHA-256 of every key file read and the F1 hash of `PRESPECIFIED`, not
its location), its pinned-input table, its `code` and `code_files` (null for a report written before the harness
recorded `code_files`), its counts and the modules that did not load.

Entry 3's restoring R does not depend on J*, so its cost runs from the smallest to the largest |E1(J*)| at the
planning stage-2 fit cost of 0.5 ms; the cost at the 3 ms sensitivity is listed as
`cost_cpu_h_at_3ms_sensitivity`. A C4 record is `fail` with its list's flag when a figure misses its threshold,
`undecided` when none misses but one straddles it or has no flag (or the list has no figure), else `pass`;
`new_flags` names the misses that the entry's flag lists do not hold. In the records' maps and lists
(`operating_characteristic`, `classification`), a figure is named by its id. When two entry modules register the
same id, it is named `id (module)`, so both figures keep their values and verdicts. The report lists this case
among its cross-module problems, and the records of the entry hold that problem too.

Pinned files are read only through `sagmb.data.pinning.pinned_path`, so entries 3 and 6 need the pinning step first;
entries 1, 2, 10, 11 and 13 read no pinned input. A refused or malformed input stops the run before any computation:
the command prints `refused: ...; nothing written` and exits 1. The report is refused when it is not one of the
arithmetic test's from format 2 on, when its thresholds are not the module's, and when the figures with a flag role of
an entry that the run copies are missing, malformed or held twice for one module. Entries 10, 11 or 13 without the
report, or the report without one of them, is a usage error (exit 2). Paths are written as `{TABLES}/...`,
`{OUT}/...`, `{INPUTS}/...` or `{REPO}/...`, a report outside these by its file name. Entry 1's two computations take
about two minutes of CPU on one thread and entry 2 under a second; a run of entries 1, 2, 3 and 6 on the pinned inputs
took about two and a half minutes in all; entries 10, 11 and 13 compute no figure.

The tests compare entry 1's recomputation with the arithmetic test's entry module at 2,000 replicates per cell. At
that size every cell is one batch, so the test also compares the two modules' batch formula, max(5,000,
2,000,000 // D^2) designs, in their source. `-m data` runs the real check on the pinned inputs (skipped when they
or CollecTRI are absent) and copies the C4 records from the report that `SAGMB_ARITHMETIC_REPORT` names, which must
hold entries 10, 11 and 13 (skipped without it); `-m key_files` checks that the drafted F1 key texts still hold the
phrases that the constants come from, and that the drafted `sim.switch_register` gives entries 1, 2, 3, 6, 10, 11
and 13 the rule keys of their records.

Arithmetic test of the F1 key figures (`tests/sagmb/test_sim_arithmetic.py`, harness
`tests/sagmb/sim_arithmetic/harness.py`, marker `arithmetic`). The test recomputes the figures that the F1 keys
state from the numbers in the keys: the Clopper-Pearson cut-offs of `shared.mc_interval`, the pass probabilities of
the entries of `sim.switch_register`, the budget sums, and the design values that the committed tables of
`data/sagmb/tables` determine. It compares each with the figure as printed, under the rule approved on 2026-11-09:
- An exact figure agrees when its value, rounded half up at the printed resolution, equals the printed one.
- A Monte Carlo figure agrees when the 95% interval of its recomputation contains a value that rounds to the
  printed figure. The recomputation uses at least 300,000 draws, with fixed seeds: derived from the figure's id for
  its own draws, and from the shared label for draws that several figures share.
- A bound holds when the whole interval of a Monte Carlo result satisfies it. For an exact result it holds when
  the value, or its rounding half up at the printed resolution, satisfies it.
- A range is compared endpoint by endpoint, an 'about' figure at its stated resolution.
- Anything else is a changed figure. A changed figure is reported; the test is never adjusted to make it agree.

Each entry module `tests/sagmb/sim_arithmetic/entries_<name>.py` registers its anchored figures, in the format that
the harness docstring gives. An anchor is an exact passage of the key text that occurs once.
- A figure names the `occurrence` of a printed value that repeats inside its anchor.
- A figure whose recomputation reads files through `sagmb.data.pinning.pinned_path` declares `pinned_inputs=True`.
- A figure's own draws come from `ctx.rng()` or `ctx.rng(label)`, seeded by `common.seed_for('arithmetic.<id>')`
  or `common.seed_for('arithmetic.<id>.<label>')`. Draws that several figures share come from
  `ctx.shared(label, fn)`, seeded by `common.seed_for('arithmetic.shared.<label>')` and computed once per run. A
  figure id is therefore neither `shared` nor `shared.<...>`, and registration refuses both.

The entry modules:
- `entries_reference`: the reference arithmetic of the framework keys (`shared.mc_interval`,
  `sim.replicate_policy`, `cond.fdr_claim_rule`, `motifs.placebo`, `sim.motifs_metrics`) and the Clopper-Pearson
  statements that other keys quote.
- `entries_budget`: the budget sums of `sim.budget` and of the component compute keys, in decimal arithmetic.
- `entries_e02`, `entries_e04`, `entries_e05_e06`, `entries_e07`, `entries_e08`, `entries_e09`: register entries
  2, 4, 5 and 6, 7, 8 and 9 of `sim.switch_register`, with the keys they quote and the low-resolution and
  low-protection lists of `sim.replicate_policy` (D).
- `entries_e01`: register entry 1 (`cond.j_min_rule`), with `sim.cond_j_min_size` and the cell counts of
  `sim.cond_s0` that it quotes (the entry states no low-resolution and no low-protection case). It recomputes:
  - by exact binomial arithmetic: the largest passing count, the rung pass probabilities, the one-cell figure,
    P(J_min = 5), P(J = 4 passes and J = 8 fails), the label probabilities of the J = 5 check at the stated
    testable fractions, and the testable count 2,061 of 3,000 from which the 30 check cells pass with a
    probability of at least 0.90, with its fraction;
  - by Monte Carlo, with 300,000 draws per (J, nbar, tau) and fixed seeds: the CR2 testable fractions, the J = 5
    check and its label rate (one shared computation, which `entries_e03` also reads);
  - the equal-weight df range at J = 4, over every design.

  Each figure is recomputed at the parameters that its own passage states. A restatement elsewhere in the entry,
  or a constant of the design model that a key states, raises an error when it differs from the text, so that a
  change of either passage is seen:
  - the Direct figures at the cells and the R of the Direct passage, which must be those of the named cells, its
    cell count also that of the rung statement; the one-cell figure at the size that its passage names, which must
    be the 1.5 x nominal that the passage also states;
  - the J = 4 rung, the first rung of the criterion's order, at the decided fraction of the criterion, which must
    be that of the testability passage's exception; P(J_min = 5) at the J_min that its passage names, which must be
    the one that the first rung gives; P(J = 4 passes and J = 8 fails) at the rungs that its passage names;
  - the J = 5 and J = 16 checks at the cells and the R of the entry's check cells ('the same 30 cells at J = 5 and
    at J = 16, scale O, R = 3,000', read by `check_design`), not at those of the rule cells; a label at the check
    that the criterion's label clause names;
  - the largest passing count at the count of its own passage; the testable count 2,061 and its fraction at the
    cells, size, target and count of their passage, and the fraction bound 0.69 at its own target and at the
    cells, size and count of the passage of 2,061;
  - the design model of the testable fractions: the df floor of the testability passage; the states, donor pool,
    cell law and effect split of `sim.cond_generator`, with the clip of `shared.block_min_cells` and
    `shared.block_cap`; the contrast of the entry's decision; the variances of `shared.fisher_z_variance` and
    `cond.unit_variance`; and the cells of the named and check cells. The J = 4 df range is at the contrast of
    `sim.cond_j_min_size`;
  - every cell at the pass limit and the decided-fraction floor of the criterion (a cell below the floor fails),
    at the Clopper-Pearson level of the limits passage, which must be that of `sagmb.sim.intervals`, and at the
    nominal size of the rung statement, except where another passage states the size: the testable count 2,061,
    its fraction and the fraction bound 0.69 at the size 0.05 of the passage of 2,061, the rung figure 0.813 with
    every cell at the size 0.055 of its passage, and one cell of the one-cell figure at the 0.075 of its passage.
- `entries_e03`: register entry 3 (`cond.fdr_claim_rule`) at J* = 5, 8, 12 and 16, with the figures of the entry
  that `cond.fdr_claim_rule` and `sim.cond_s5` quote. It recomputes:
  - T0 to T3 and the point-null T0 and T1 (Clopper-Pearson and the normal approximation of the replicate
    bootstrap), and the PRDS bound q m0/m of the point-null family;
  - the S5 HTZ veto (exact binomial over the effective counts);
  - (iii): 1 at J* = 8 and 12, where no label applies; the J = 16 check exactly, at the testable fraction 1.000
    that the entry states; the J = 5 check as entry 1's Monte Carlo of its testable fractions, computed by the
    code of `entries_e01` on the same shared draws;
  - the profile-clustered Korn-Graubard rule (ii), by Monte Carlo with 300,000 runs per law and fixed seeds;
  - the joint figures, products whose 95% interval is the other factors times the interval of their (ii) factor.
    At J* = 5, (iii) is a Monte Carlo factor too: its 95% interval is the range of the check's pass probability
    over the 95% Clopper-Pearson intervals of the testable fractions, and every J* = 5 product and bound takes the
    interval from the other factors times the lower limits of (iii) and (ii) to the other factors times their
    upper limits;
  - the low-resolution case and its fix, the restatements of the boundary clause, and the package not chosen.

  Each figure is recomputed at the parameters that its own passage states, also where another passage states the
  same value:
  - the limits of its family's clause of the criterion: the point-null T0, T1, T2 and T3 at those of the
    point-null clause (the point-null T2 and T3 otherwise as for the meaningful family);
  - the error rate, the non-coverage and the design effect. The point-null passage names no error rate for T0, so
    the point-null T0 is at the FWER of the passage that states T0, and the point-null T1 at the FDR and the SD
    bound of the point-null passage. The q of the PRDS bound is the BH level of the point-null family
    (`cond.screen_multiplicity`). A point-null joint figure takes its veto factor at the non-coverage of the veto
    statement that it follows: at n_eff 500, or, for a figure 'at any count', at the largest false-veto
    probability over the counts;
  - the between-profile SD: an extreme joint figure at J* = 5, 8 or 12 that names none (the point-null ones and
    those of the package not chosen) at SD 0, and the point-null ones of J* = 16 at the SDs of their parenthesis;
  - the planning case of (ii): K_e = 6 / 6 / 5 and SD 0.02 of the (ii) bound's parenthesis at J* = 5, 8 and 12,
    and at J* = 16 the K_e = 2 that the J* = 16 passage of (ii) states, with the SD of the joint figures' planning
    case, the one passage that states it there. The joint figures take their own planning case
    (K_e = 6 / 6 / 5 / 2, SD 0.02);
  - the |mu| of a power; the J of a (iii) check, the one that the (iii) passage names, at the cells and the R of
    entry 1's check cells (`entries_e01.check_design`), the J = 5 check in entry 1's design model; the J* of the
    low-resolution case and of its fix.

  The design of the named cells comes from the keys that run them, and every restatement of it in the entry is
  checked by an exact figure of its own.
- `entries_e10`: register entry 10 (`assoc.reliability_floor_rule`) at J* = 5, 8, 12 and 16. It also covers the
  figures of entry 10 that `assoc.reliability_floor_rule`, register entries 11-13, `assoc.m_latent_rule` and
  `assoc.partial_rule` quote: 447 figures in all.
  - Exact figures: the n_eff of each J* and the caps on it; |E1(J)| from `data/sagmb/tables/design_edge_sets.csv`;
    the unit counts; the exclusion threshold of an equal pair; the assessable counts at a pair's own level; and
    the veto probabilities.
  - Monte Carlo figures come from `sagmb.sim.c4_model.sim_floor`. Each scenario and n_eff gets one shared set of
    draws: 2,400,000 for the nominal figures at the n_eff with four-decimal figures, 300,000 otherwise. They are
    the per-candidate pass probabilities, the floor probabilities, the most likely nominal floor that the entry
    states in words, the arm-H dependence bound, and the protection and low-protection figures.
  - The module declares the entry's low-resolution and low-protection cases per J* for the flag check of
    `sim.replicate_policy` (D).
- `entries_e11`, `entries_e12`, `entries_e13`: register entries 11, 12 and 13 (`assoc.m_latent_rule`,
  `assoc.kappa_se_rule`, `assoc.partial_rule`) at J* = 5, 8, 12 and 16, over the n_eff that entry 10 states. They
  also recompute the figures of these entries that other keys quote or restate:
  - the rule keys: their quotes of the operating characteristic, the R and unit counts of their units line, the
    smallest simulated reliabilities, and the bounds of their application conditions;
  - `sim.assoc_grid` and `sim.budget`: the R and unit counts of the named cells;
  - `sim.assoc_metrics`: the macros nAssocKappaPctl, nAssocMRelMin, nAssocMXMin = nAssocPartRelMin and
    nAssocMPiMin;
  - `assoc.gate`, `assoc.decision` and `assoc.partial`: the bounds 0.50 and max(floor, 0.25) of their application
    conditions.

  The model is `sagmb.sim.c4_model` under its exact law, with the law, noise factor, deff and n_eff that entry 10
  states. Entries 11 and 13 use model draws (`c4_model.sim_m_latent`, `c4_model.sim_partial`): 1,200,000 per
  nominal figure and 300,000 per other figure, in calls of 100,000 on one generator with fixed seeds; every figure
  that reads one scenario, floor, n_eff and draw count shares one set of draws. Entry 12 computes the
  design-expected counts E_c by exact integration (`c4_model.expected_count`), each E_c and each pool sum rounded
  to six decimals before it is compared with 50, and its per-unit coverage of the percentile-bootstrap limit from
  300,000 trials of 2,000 resamples per n (`c4_model.sd_limit_trials`). The modules declare the low-resolution and
  low-protection cases of entries 11 and 13 per J*; entry 12 has none. Each module's docstring lists the readings
  of the key texts that it takes, with the alternative.
- `entries_design`: the design values computed from the committed design tables (`data/sagmb/tables/design_*.csv`,
  the S1 values that the keys quote).
  - Every printed copy of such a value in the keys it covers gets its own row. When a key prints a value twice,
    each copy is compared: the immune |U| and |T_U| each time `sim.motifs_tier1` prints them, and the C3 in-cap
    cell count each time `motifs.cells` states it.
  - The arm-A |T| at which `sim.motifs_generator` states its arc counts is compared with the |T| that
    `sim.motifs_tier1` derives from `design_universe.csv`.
  - k_ct follows the clause of `motifs.k_choice` that applies to the dataset. The immune and lung C3 cells use the
    application clause: the states with >= 1% of the C3 cells. An arm-A dataset uses the simulation clause: the
    cell types with >= 1% of the dataset's cells.
  - The arithmetic is exact rational. Largest remainders break ties in the order the keys state (the string
    order of block_id, compared by code point; donor id, then state).
  - The design constants that the keys state (the subsample n, the arm-A n and p, k_extra, the 1% of k_ct, the
    run-split minima) are read from the texts.
- `entries_s1`: the S1 design values that the F1 keys quote and that no other entry module covers, each recomputed
  exactly from the committed design tables through the table helpers of `entries_design`:
  - the edge-set sizes of `shared.edge_sets`, `sim.cond_s4b` and `assoc.e4`;
  - the donors that keep C4 out of lung, kidney and the 10x 5' stratum;
  - J_d and its half (`assoc.splits`), and |T| and K of `assoc.score_m`;
  - df = floor(D_Kish) - 1 of `motifs.closure_test` and `sim.motifs_methods`, with D_Kish exact from the integer
    donor cell counts;
  - the edge-property rows of `motifs.outputs`;
  - the library, depth and run values of `sim.cond_compositional`, `sim.cond_metrics` and `sim.cond_run`;
  - the donor clusters, df factors, donor splits and coin draws of the C1 placebos, and the lung donors of
    `cond.lung`;
  - the C2 values n_O and plasmode_spearman, the N_L of mimic_AT2_AT1 (the lineage cells with a finite full-data
    DPT: n_cells - n_lib_O_excluded - n_nonfinite of `design_lineages.csv`) and its donor halves.

  No figure of this module reads a marginals or pseudotime output.

The modules that read the committed design tables (`entries_design`, `entries_s1`, `entries_e03`, `entries_e10`)
read them through `sagmb.data.pinning.pinned_path` once `data/sagmb/tables/sim_design_inputs.csv` exists (the
pinning step writes it before F1). A table is refused, and every figure that reads it is an `error`, when the pin
table does not list it, when its SHA-256 or rows differ from its row, or when its bytes change while it is read.
Until the pin table exists, the modules read the tables directly, without a hash check. A figure that reads a table
declares `pinned_inputs` exactly when the pin table exists at its registration.

The harness tests run on synthetic texts and need no key file, and they are part of the default run
(`python -m pytest -q`); they also check that every entry module imports and registers cleanly, so a module's
registration must compute nothing. `pytest.ini` deselects the marker `arithmetic` by default
(`-m "not data and not arithmetic"`), so the default run never runs the arithmetic test itself. `-m arithmetic`
runs it:

```bash
python -m pytest -q tests/sagmb/test_sim_arithmetic.py      # the harness tests (seconds)
SAGMB_ARITHMETIC_REPORT=<report.json> \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 \
    python -m pytest -q -m arithmetic tests/sagmb/test_sim_arithmetic.py      # every entry module, on PRESPECIFIED
```

Run times on one thread, measured on `-k` runs of the entry modules: register entry 12 about 1 h 38 min, almost all
of it its per-unit coverage (n = 1,000 alone about 51 min); entry 10 about 37 min; entry 11 about 5 min; entry 13
under a minute. Entry 1 takes about 2 min, almost all of it the Monte Carlo of its testable fractions. Entry 3
takes about 4 min after entry 1, whose testable fractions it reads, and about 5.5 min alone, when it computes them
itself. The other modules take seconds. A full run takes the sum, roughly two and a half hours. Add
`-k entries_<name>` to run the test of one entry module, for several
`-k 'entries_e11 or entries_e12 or entries_e13'`. `-k anchors` runs only the test with no computation (seconds):
it loads every entry module, checks that every anchor and every threshold clause resolves in the key source, and
checks the rules over the entry modules.

Key source. Since the F1 write, `pending_f1` of `PRESPECIFIED` is empty and the test reads `PRESPECIFIED` only:
run the command above without `SAGMB_ARITHMETIC_KEY_DIR`. Setting the variable is now an error. What counts here
is the write of the keys, not the F1 freeze. Before the write, while `pending_f1` was not empty, the test read two
sources together: the keys that `PRESPECIFIED` already held, and the drafted key files `keys_*.json` of the
directory that `SAGMB_ARITHMETIC_KEY_DIR` named. Each file is an object with a list `keys` of `{key, text}` items.
The texts were therefore those that `PRESPECIFIED` holds since the write. In that state:
- A drafted key that `PRESPECIFIED` already holds is an error. So is a key drafted twice, a directory without a
  file `keys_*.json`, and a file that is not JSON or holds no list `keys`.
- The drafted files are read only through that variable, never by default. Without it, or when it names no
  directory, the tests skip and write no report.

Report. The JSON report goes to the file that `SAGMB_ARITHMETIC_REPORT` names; name a file outside the
repository. Without the variable it goes to `arithmetic_report.json` in pytest's temporary directory. It holds one
record per figure:
- its key, field and anchor;
- the printed values, with their occurrence;
- whether it reads pinned inputs;
- the recomputation, with its 95% interval and its draws;
- the seeds the figure used, also when its recomputation raised;
- its run time.

Each record has one of five verdicts:
- `agrees`: the figure agrees under the rule above;
- `changed`: it does not;
- `undecided`: the figure agrees, but it has a role in the flags of `sim.replicate_policy` (D) and its interval
  straddles the threshold of that role;
- `not run`: the figure reads pinned inputs while `data/sagmb/tables/sim_design_inputs.csv` does not exist; the
  record gives the reason. Once the table exists the figure runs like any other, and a refusal of `pinned_path`
  is then an `error`;
- `error`: the figure could not be evaluated, for one of these reasons:
  - a missing anchor;
  - a recomputation that raised;
  - a pinned read without `pinned_inputs=True` while `data/sagmb/tables/sim_design_inputs.csv` does not exist
    (its message says to declare it);
  - a result of the wrong kind;
  - too few draws;
  - a Monte Carlo result that drew none of the figure's fixed seeds.

The report also holds:
- `counts`, the number of records per verdict;
- `entry_modules`, the entry modules of the package, and `load_errors`, those that failed to import or register
  (they have no record);
- the flag problems, and the rules over the entry modules that the run checked: ids unique across the modules, and
  the flag lists of an entry declared once, by the module that registers its role figures;
- the key source: its kind, the key directory by its name only, the SHA-256 of every key file read and the F1
  hash of `PRESPECIFIED`;
- `pinned_table`: the path of `sim_design_inputs.csv` and its SHA-256 (null while it does not exist);
- the code that ran, in two records:
  - `code`: the git head, the dirty flag and the SHA-256 of `git status --porcelain`. That digest holds only the
    status and the name of each changed file, and of an untracked directory only its name, so it stays the same
    when a file that is already modified or untracked changes again, or when a file is added to an untracked
    directory.
  - `code_files`: the SHA-256 of each of these files, keyed by its path relative to the repository, never an
    absolute path: `tests/sagmb/sim_arithmetic/harness.py`; every `*.py` file of `src/sagmb/sim/` (also one that
    no entry module imports, such as `design_thresholds.py`), `src/sagmb/data/pinning.py` and
    `src/sagmb/common.py`; and every entry module the run loads, also one that fails to register, with the modules
    of the package that it imports. `entries_e03` imports `entries_e01`, `entries_e12` and `entries_e13` import
    `entries_e11`, and `entries_s1` imports `entries_design`, so a run with `-k entries_e12` records
    `entries_e11` too.
  - Each file is hashed when the run first reaches it: the harness and the `src` modules when the run starts, an
    entry module and the modules of the package that it imports when the run first loads it. A load that imports
    a file's module, or a check whose recomputation imports it inside a function, hashes the file again, so that
    the record holds the bytes the module runs from. This covers a `src` module that no earlier load imported (in
    a run of `tests/sagmb/test_sim_arithmetic.py`, `pinning.py` and `c4_model.py` are imported by the first load
    of an entry module that uses them). It also covers an entry module whose earlier import failed: a failed
    import keeps no module, so the next load of it (its `test_entry_module` after the anchors test) imports the
    file anew. An entry module whose import fails again records the bytes of its last attempt, the one whose error
    `load_errors` holds. A module that has been imported is not imported again, so an edit made while the run goes
    on does not change its record. A module imported before the run starts is recorded as it was when the run
    first reached it: the harness and the modules it imports, which are imported at collection, and in a run that
    also collects other test files (`python -m pytest -q -m arithmetic`) the modules that those import.

Equal `code_files` in two reports therefore mean that the two runs ran the same versions of these files (of a
`src` file that neither the harness nor an entry module of the run imports, directly or through another module,
only that its bytes were the same), up to an edit made between a file's import and its hash: for a module
imported at collection, before the run first reached it; for the others, during the load or check that imported
it. They do not mean that the rest of the code, the environment or the inputs were the same:
- `code_files` holds no other file of the code that ran, for example not the test file
  `tests/sagmb/test_sim_arithmetic.py` or `src/sagmb/data/extracted.py`, which `pinning.py` imports;
- the report records no package versions, and the draws and the quantiles also depend on numpy and scipy;
- until `sim_design_inputs.csv` exists, the modules read the committed design tables directly, and the report
  holds no hash of them: the `sha256` of `pinned_table` is null, and `code` sees a modified table only by its
  name. Once the table exists, a table that differs from its row is refused, and `pinned_table` holds the SHA-256
  of the pin table.

The report records no absolute path. The test fails on any of these:
- a `changed`, `undecided` or `error` record;
- a flag problem;
- a broken rule over the entry modules;
- a module that does not load.

A `not run` record fails nothing.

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

### Work after the F1 freeze

The decision row `proc_after_f1` (row module `after_f1`, `src/sagmb/decisions_after_f1.py`;
`python -m sagmb.decisions write after_f1`, also part of `write all`) states how the work after F1 is done.

- The scientific content of the F1 keys is implemented as written.
- The F1 texts that prescribe enforcement of the process by code are not implemented. The guards that existed at
  F1 stay; none is added.
- No `PRESPECIFIED` text is edited after F1. A departure from an F1 text is a dated row whose id begins `dev_`.
  The meaning that the code gives to a text that allows more than one, where the choice can change a number, a
  table or a claim, is a dated row whose id begins `int_`.
- The order of work is unchanged: simulations first, then the switching rules fix the application settings, and
  no statistic of two genes is computed on the application data before that.
- The components are built and simulated one at a time (C1, C3, C2, C4).

Tests of the C1 code and of the shared simulation layer (part of the default run):

```bash
cd repo && PYTHONPATH=src python -m pytest -q tests/sagmb/test_cond_stats.py tests/sagmb/test_cond_unit.py \
  tests/sagmb/test_cond_stage2.py tests/sagmb/test_cond_multiplicity.py tests/sagmb/test_sim_labels.py \
  tests/sagmb/test_sim_store.py tests/sagmb/test_sim_summary.py tests/sagmb/test_sim_cond_design.py
```

The C1 simulation (key `sim.cond_sequencing`; outputs under `../outputs/sagmb/sim/cond/`, summary tables in
`data/sagmb/tables/`). Every command can be given again after an interruption: stored truths and replicates
are kept.

```bash
cd repo && export PYTHONPATH=src
python -m sagmb.sim.cond calibrate                  # step 0 and the truths of step 1 (one process)
python -m sagmb.sim.cond run --step 1 --shard 0/2   # first process
python -m sagmb.sim.cond run --step 1 --shard 1/2   # second process
python -m sagmb.sim.cond status --step 1            # at any time
python -m sagmb.sim.cond tables --step 1
python -m sagmb.sim.cond jstar                      # provisional donor minimum from the S0 records
python -m sagmb.sim.cond calibrate --step 3         # S4b and S5 prepared at that value (one process)
python -m sagmb.sim.cond run --step 3 --shard 0/2
python -m sagmb.sim.cond run --step 3 --shard 1/2
python -m sagmb.sim.cond tables --step 3
python -m sagmb.sim.cond timing                     # wall time per replicate and projected CPU-hours
```

`run --limit N` stores only the first N replicates of each selected cell. Tests of the simulator:
`python -m pytest -q tests/sagmb -k "sim_cond or cond_naive or cond_comparators"`.

Membership lists of the edge sets (one-gene indicators and design quantities only; no count matrix is read):

```bash
cd repo && PYTHONPATH=src python -m sagmb.data.design_sets build   # writes ../outputs/sagmb/design_sets/
cd repo && PYTHONPATH=src python -m sagmb.data.design_sets check   # every count against design_edge_sets.csv
cd repo && PYTHONPATH=src python -m pytest -q tests/sagmb/test_design_sets.py tests/sagmb/test_sim_cond_inputs.py
```

With `-m data` the last command also compares the values that the F1 keys print (set sizes, library
quantities, quantiles) with the pinned inputs.

The C3 simulation (keys `sim.motifs_*`; outputs under `../outputs/sagmb/sim/motifs/`, summary tables
`data/sagmb/tables/sim_motifs_*.csv`). The decision rows whose ids begin `int_c3_` and `dev_c3_` state how the
code reads the keys and where it departs from them. Every command can be given again after an interruption.

```bash
cd repo && export PYTHONPATH=src
python -m sagmb.sim.motifs inputs                # the real-design inputs table (inputs --check compares)
python -m sagmb.sim.motifs pilot                 # PIT pilot of each Tier 1 cell on its timing-only dataset
python -m sagmb.sim.motifs run --shard 0/2       # first process
python -m sagmb.sim.motifs run --shard 1/2       # second process
python -m sagmb.sim.motifs status                # at any time
python -m sagmb.sim.motifs timing                # recorded cost per arm and the Tier 2 condition
python -m sagmb.sim.motifs pilot --tier 2        # Tier 2 (arm O1), if it runs
python -m sagmb.sim.motifs run --tier 2 --shard 0/2
python -m sagmb.sim.motifs run --tier 2 --shard 1/2
python -m sagmb.sim.motifs truth --shard 0/2     # true values at the realised k, after the replicates
python -m sagmb.sim.motifs truth --shard 1/2
python -m sagmb.sim.motifs tables                # tables, then the three rules (tables --tier 1 without Tier 2)
```

`run --limit N` stores only the first N replicates of each selected cell, and `--root <folder>/sim/motifs` keeps
a trial run with its tables in a folder of its own. `tables` lists the cells and true values that are not
complete and then writes no rule outcome (exit status 4) unless `--partial` is given. A file `STOP` in the root
ends `pilot`, `run` and `truth` after the replicate in hand. Tests of the C3 code (part of the default run):
`python -m pytest -q tests/sagmb -k "motifs"`.

The stored tables come from the complete run (1,490 Tier 1 and 450 Tier 2 datasets, no failed replicate):
`sim_motifs_size_power.csv` (rejection rates of the graph nulls, N4, N4+R and N5), `sim_motifs_labels.csv`
(label rates, coverage and interval diagnostics of arm A), `sim_motifs_bias.csv`, `sim_motifs_paired.csv`,
`sim_motifs_psi.csv`, `sim_motifs_closure.csv` (closure test), `sim_motifs_provenance.csv` and
`sim_motifs_diagnostics.csv`. The outcomes of the three C3 switching rules and of the coverage flag are in
`sim_motifs_switch_outcomes.csv`, with their inputs in `sim_motifs_switch_inputs.csv`,
`sim_motifs_switch_a4_labels.csv` and `sim_motifs_switch_vs.csv`.

The C2 simulation (keys `sim.leadlag_*`; outputs under `../outputs/sagmb/sim/leadlag/`, summary tables
`data/sagmb/tables/sim_leadlag_*.csv`). The decision rows whose ids begin `int_c2_` and `dev_c2_` state how the
code reads the keys and where it departs from them (the plasmode spike-ins and the count-split designs are not
part of this round). Every command can be given again after an interruption.

```bash
cd repo && export PYTHONPATH=src
python -m sagmb.sim.leadlag inputs               # the table of derived design scalars (inputs --check compares)
python -m sagmb.sim.leadlag calibrate            # parameter files of every Tier 1 design, once, before the shards
python -m sagmb.sim.leadlag run --shard 0/2      # first process (--design NAME ... selects designs)
python -m sagmb.sim.leadlag run --shard 1/2      # second process
python -m sagmb.sim.leadlag status               # at any time
python -m sagmb.sim.leadlag timing               # recorded cost per design against the plan's figure
python -m sagmb.sim.leadlag tables               # tables, then the three rules (exit status 4 while incomplete)
python -m sagmb.sim.leadlag rules                # the rules alone, from the switch tables
```

`run --limit N` stores only the first N replicates of each selected design, and `--root <folder>/sim/leadlag`
keeps a trial run with its parameter files and tables in a folder of its own. `tables` with a selection of
designs needs `--out-dir` and writes no rule outcome; the outcomes wait for the designs that the rules read (the
six cells of the global test and the two B cell to plasma mimic designs). A file `STOP` in the root ends `run`
after the replicate in hand. A long process replaces itself with a fresh one from time to time to bound its
memory. Tests of the C2 code (part of the default run): `python -m pytest -q tests/sagmb -k "leadlag"`.

The C4 simulation (keys `sim.assoc_*` and the four rule keys `assoc.reliability_floor_rule`,
`assoc.m_latent_rule`, `assoc.kappa_se_rule`, `assoc.partial_rule`; estimators in `src/sagmb/assoc/`, simulator
in `src/sagmb/sim/assoc/`; outputs under `../outputs/sagmb/sim/assoc/`, summary tables
`data/sagmb/tables/sim_assoc_*.csv`). It is built on the edge set E4 of the stored one-gene lists (9,399 edges at
the donor threshold of the first component) with the 20 analysis donors and their 50 donor-half splits; the
decision rows whose ids begin `int_c4_` and `dev_c4_` state how the code reads the keys and where it departs from
them (the application-stage parts of the keys are not part of this round). Every command can be given again after
an interruption.

```bash
cd repo && export PYTHONPATH=src
python -m sagmb.sim.assoc inputs                 # sim_assoc_structure.csv from the design files (--check compares)
python -m sagmb.sim.assoc calibrate              # error scales of every cell and the arm-H constants, once
python -m sagmb.sim.assoc run --shard 0/2        # first process (--arm A ... or --cell <cell id> ... selects)
python -m sagmb.sim.assoc run --shard 1/2        # second process
python -m sagmb.sim.assoc status                 # at any time: replicates and rows by status word
python -m sagmb.sim.assoc timing                 # recorded cost per arm
python -m sagmb.sim.assoc tables                 # tables, then rules 10 to 13 (exit status 4 while incomplete)
python -m sagmb.sim.assoc rules                  # the rules alone, from the companion table
```

`run --limit N` stores only the first N replicates of each selected cell, and `--root <folder>/sim/assoc` keeps a
trial run with its calibration and tables in a folder of its own. `tables` with a selection of cells needs
`--out-dir` and writes no rule outcome; the rules refuse a companion table that misses a replicate of a cell. A
file `STOP` in the root ends `run` after the replicate in hand. Tests of the C4 code (part of the default run):
`python -m pytest -q tests/sagmb -k "assoc"`.

The stored tables come from the complete run (81,300 replicates in 129 cells, 10.45 process-hours; 31 rows without
a finite estimate, all of the method-of-moments comparator at reliability 0.10): `sim_assoc_metrics.csv` (bias,
error, coverage, claim rates, assessability by floor candidate, pilot quantities, bootstrap widths and
reliabilities, power), `sim_assoc_summary.csv` (the quantities the paper reads), `sim_assoc_calibration.csv` (the
calibrated error scales and the arm-H constants), `sim_assoc_structure.csv` (the design scalars of the structure).
The outcomes of rules 10 to 13 are in `sim_assoc_switch_outcomes.csv`, with their inputs in
`sim_assoc_switch_inputs.csv` and the companion table `sim_assoc_replicates.csv`.

The reference values of the stage-2 tests come from the R package clubSandwich
(`tests/sagmb/fixtures/cond_stage2/make_fixtures.R` writes `clubsandwich_cr2.json`; the tests read the JSON and
need no R).

## Manuscript and the real-data example

The primary manuscript analyses include the four simulation studies and the B cell to plasma cell example. The additional blood, lag-profile and lung comparisons are documented below.

Real-data example (reads only the internal copies of the screened counts and the pseudotimes of the data stage,
`outputs/sagmb/pinned/B_plasma/` and `outputs/sagmb/pseudotime/B_plasma/`; about 3.3 process-hours on two
processes; writes `outputs/sagmb/app/leadlag_example/` and `data/sagmb/tables/app_leadlag_*.csv`):

```bash
# from the repository root
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 caffeinate -i nice -n 10 \
  python -m sagmb.leadlag.app_example run --lineage B_plasma
PYTHONPATH=src python -m sagmb.leadlag.app_example tables
```

Number macros, figures and tables of the manuscript, one script per part (each reads the committed tables and
writes `paper/sagmb/numbers_<part>.tex`, its figure and its tables):

```bash
for part in frame cond leadlag motifs assoc app; do PYTHONPATH=src python paper/sagmb/assets/$part.py; done
PYTHONPATH=src python -m sagmb.make_paper_assets refs     # reference lists of the manuscript and the supplement
PYTHONPATH=src python -m sagmb.make_paper_assets check    # literal numbers, references, floats
```

Then compile as `paper/sagmb/README.md` describes (supplement and manuscript alternately). Tests:
`python -m pytest -q tests/sagmb/test_manuscript_skeleton.py tests/sagmb/test_checker.py tests/sagmb/test_app_leadlag_example.py`.

## Empirical comparisons

### Rebuild the figure and tables offline

Run these commands from the repository root in the [study environment](#environment). They verify the recorded checksums, regenerate the seven LaTeX fragments and three graphic files, and run the focused tests. No atlas download or network connection is needed once the packages are installed.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m sagmb.reproduce_all --check-manifest
python -m sagmb.cond.paired_blood --tables-only
python -m sagmb.leadlag.lag_profile tables
python -m sagmb.motifs.app_nulls --tables-only
python paper/biosystems/graphics/make_figures.py
python -m pytest -q tests/sagmb/test_cond_paired_blood.py tests/sagmb/test_lag_profile.py tests/sagmb/test_app_motif_nulls.py
```

The [plotting script](paper/biosystems/graphics/make_figures.py) reads three CSV files and writes the comparison figure and graphical abstract under `paper/biosystems/graphics/`. The three analysis modules also produce number macros and table fragments under `paper/sagmb/` and `paper/sagmb/tables/`. To repeat the seeded simulation without the atlas, run `python -m sagmb.leadlag.lag_profile simulation` followed by `python -m sagmb.leadlag.lag_profile tables`.

**Which pairs were evaluated?** The design screen matched approved gene symbols and fell back to the atlas feature name. The lineage analysis used approved symbols only. The design included one additional pair, CREB1–NDUFA4, whose target is now labelled COXFA4 (ENSG00000189043). This accounts for 6,156 design pairs and 6,155 tested pairs. The exploratory lag analysis uses the same 6,155 tested pairs.

## Restore inputs for empirical recomputation

Use a fresh working copy if you want to retain the original CSVs and input manifest. Keep the environment exports above. The full steps below require substantial local storage for atlas files, extracts and archived outputs. Stop on any failed checksum or missing required file.

### 1. Restore the primary outputs

Place the archive, its checksum file and `hgnc_complete_set_full.tsv` from the [supporting deposit](https://doi.org/10.5281/zenodo.24658127) in `outputs/downloads/` below the repository root. The archive expands to `outputs/sagmb/`. It supplies per-block statistics, cell and gene tables, donor half-orderings and the primary pair list. The code reads these through `SAGMB_OUT`. The two other variables below select the atlas root and the parent of the derived `extract/` directory.

```bash
export SAGMB_OUT="$PWD/outputs/sagmb"
export SAGMB_EXT="$PWD/outputs/external"
export SAGMB_OUT_EXT="$PWD/outputs_ext"
mkdir -p "$SAGMB_EXT/single_cell_mechinterp/data/raw" "$SAGMB_OUT_EXT"
(cd outputs/downloads && shasum -a 256 -c sagmb_supporting_outputs.tar.gz.sha256)
tar -xzf outputs/downloads/sagmb_supporting_outputs.tar.gz
shasum -a 256 -c outputs/SUPPORTING_OUTPUTS.sha256
```

### 2. Match the reference versions and atlas files

The [input manifest](data/sagmb/inputs/inputs_manifest.json) records the source URLs, licenses, version identifiers and checksums. Place authorized copies of the Lambert human transcription factor list (`humantfs_lambert2018.csv`) and CollecTRI (`collectri_omnipath_2026-10-07.parquet`, academic OmniPath access) alongside the HGNC file in `outputs/downloads/`. The command below uses local files first and tries the recorded providers for missing files. Omit `--download` for local copies only. CollecTRI is needed for the blood panel. The other two references are needed to construct the atlas extracts.

Use the [Tabula Sapiens collection](https://cellxgene.cziscience.com/collections/e5f58829-1a66-40b5-a624-9046778e74f5) distributed by CZ CELLxGENE Discover (schema 7.0.0, CC BY 4.0, [Tabula Sapiens Consortium, 2022](https://doi.org/10.1126/science.abl4896)). Save these dataset versions under `$SAGMB_EXT/single_cell_mechinterp/data/raw/`.

- [Immune](https://datasets.cellxgene.cziscience.com/e62b0182-368f-4875-8ac1-f49e3d5eda60.h5ad) as `tabula_sapiens_immune.h5ad`
- [Lung](https://datasets.cellxgene.cziscience.com/40f8b1a3-9f76-4ac4-8761-32078555ed4e.h5ad) as `tabula_sapiens_lung.h5ad`

Provider releases can change. The reference installer requires a matching file checksum or matching table content. Exact recomputation depends on access to the recorded versions under the applicable terms. If an upstream file has changed, obtain a version-matched authorized copy or use the supplied results. Check the original atlas hashes before registration updates file metadata. The verification command lists absent inputs from the larger primary study. Only the two atlas files and three references named above are needed here. Each of those five should show `ok`.

```bash
python -m sagmb.data.inputs fetch --only lambert hgnc collectri --from-dir outputs/downloads --download
python -m sagmb.data.inputs verify --h5ad --content
python -m sagmb.data.inputs h5ad --only immune lung --hash
python -m sagmb.data.extract immune --layer both
python -m sagmb.data.extract lung --layer decontx
```

Both immune layers are required to match the archived extract identity when restoring screened B-cell counts. The alveolar analysis uses decontX counts from the lung extract.

### 3. Rebuild the blood panel and the screened lineage counts

The block design is included in `design_blocks.csv`. Build the reference membership file in `$SAGMB_OUT/design_sets/` from the restored marginals, and check its counts.

```bash
python -m sagmb.data.design_sets build
python -m sagmb.data.design_sets check
```

The following command verifies the immune extract against the primary marginals, reconstructs the screened B-cell counts and gene index under `$SAGMB_OUT/pinned/B_plasma/`, and checks the outputs against `sim_design_inputs.csv`. An existing complete pair of files is verified in place. If only one exists, restore both in a clean working copy.

```bash
python - <<'PYCOUNTS'
from sagmb.data import pinning

paths = pinning.count_copy_paths("B_plasma")
if not any(path.exists() for path in paths.values()):
    issues, identities = pinning.extract_check(("immune",))
    if issues:
        raise RuntimeError("; ".join(issues))
    pinning.copy_counts("B_plasma", identities["immune"])
for path in paths.values():
    print(pinning.pinned_path(path))
PYCOUNTS
```

### 4. Run the comparisons

```bash
python -m sagmb.cond.paired_blood
python -m sagmb.leadlag.lag_profile all
python -m sagmb.motifs.app_nulls
```

The lag command uses the half-orderings in `$SAGMB_OUT/pseudotime/B_plasma/` and `$SAGMB_OUT/app/leadlag_example/B_plasma/pairs.parquet`. Use `python -m sagmb.leadlag.lag_profile application` to rerun only its empirical part. An existing version-matched lung extract can be used directly with `python -m sagmb.motifs.app_nulls --extract-dir "$SAGMB_OUT_EXT/extract/lung"`. It requires `cells.parquet`, `genes.parquet` and `counts_decontx.h5`.

## License

MIT. See [LICENSE](LICENSE).
