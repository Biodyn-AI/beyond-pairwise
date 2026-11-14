"""Declarative stage registry of the SAGMB pipeline, in dependency order.

``sagmb.reproduce_all`` runs these stages; this module only describes them (adapted from the ``STAGES``
registry of subproject 24 ``src/r2/reproduce_all.py``, flattened to one record per stage).  A stage is

* ``commands``: argument tuples run one after another as ``python -m <args>`` (``args[0]`` is a
  ``sagmb.*`` module), each in a fresh subprocess with the thread caps of ``common.thread_env``;
* ``tables_commands``: the commands of the tables-only run when they differ (e.g. ``tables`` only
  re-summarises stored replicates); empty means the full commands;
* ``group``, ``heavy`` (waits for the machine-load guard; tables commands are never heavy),
  ``freeze`` (``None``, ``"F1"`` or ``"F2"``: ``common.freeze_guard`` must pass before the stage runs),
  ``tables_only`` (on the path that rebuilds every table from stored outputs, without the 19.8 GB file);
* ``outputs``: paths or globs compared by ``--repeat-check`` (the SHA-256 of a file's bytes; for an HDF5 file the
  SHA-256 of its content, see ``reproduce_all.h5_content_sha256``); relative to the repository root, or with the
  placeholders ``{TABLES}``, ``{CONFIGS}``, ``{PAPER}``, ``{INPUTS}``, ``{OUT}``, ``{OUT_EXT}``, ``{REPORTS}``,
  ``{REPO}`` (resolved from ``sagmb.common`` when used).  Inside the repository they are also the files a run
  may change without making the working tree count as changed code (``reproduce_all``'s dirty guard);
* ``two_gene``: the stage computes a statistic of two genes (pairwise association, motif count).  The
  outcome-blindness rule of the plan (section 4) is that such stages need F2: before F2 only marginal
  and design quantities are computed.  ``problems`` enforces it.
* ``frozen_after``: ``None``, or the freeze level (``"F1"``, ``"F2"``) that freezes the stage's outputs.  Once that
  freeze is written (``common.read_freeze``) every run takes the stage's ``tables_commands``, light, on the full path
  too (``reproduce_all.frozen_view``), because its full commands refuse to overwrite frozen outputs: pin_inputs after
  F1, whose copy and write refuse once F1 is written, while check recomputes every pin.
* ``status``: ``implemented`` or ``planned``.  Planned stages carry the provisional commands of the plan's
  layout (``planning/SAGMB_REFRAME_PLAN.md`` sections 4, 5 and 7; design annex section 6) and refuse to run.

The freeze stages are gates: the pipeline never writes a freeze.  The author writes F1 at gate G1
(``python -m sagmb.decisions freeze F1 --note ...``) and F2 at gate G2, after the switching rules were
applied to the simulation output; in a run the gate passes only when its freeze exists and PRESPECIFIED
still matches it.

``RUN_SPECIFIC_TABLES`` names the tables of ``data/sagmb/tables`` that record a run rather than an analysis
result.  It is the one list that ``sagmb.reproduce_all`` (table manifest, repeat check) and
``sagmb.release_check`` (table comparison) leave out.  ``is_junk`` is the one rule for file-system debris
(``.DS_Store``, ``Thumbs.db`` and the AppleDouble files ``._<name>`` that macOS writes next to every file on a
non-Apple volume such as the exFAT extract drive): no manifest, output hash, input list, archive or release copy
of either module lists such a file.

``S1_REFERENCE_RUN`` is the run of the F1 key shared.s1_reference_run (the S1 run after gate G1).  The write command
of the pinning stage names it (``--expect-run``), so the stage pins only marginals and pseudotime outputs whose stage
records name that run.

    PYTHONPATH=src python -m sagmb.reproduce_all --list
"""
from __future__ import annotations

from dataclasses import dataclass

from .decisions import ROW_MODULES

# Table stem (file name without .csv / .json) -> what it records.  Every run, or every release check, appends to
# or rewrites these, so a rerun that reproduces every analysis table still changes them.
RUN_SPECIFIC_TABLES: dict[str, str] = {
    "pipeline_stage_timings": "wall time, peak memory, machine load and git state of each step of a run",
    "pipeline_environment": "machine, software versions, date and per-stage git state of a run",
    "pipeline_release_check": "the summary rows of each sagmb.release_check run",
}

# File-system debris that no stage writes: Finder / Explorer files and the AppleDouble companions "._<name>"
# (resource forks and extended attributes) that macOS creates on exFAT, FAT and network volumes
JUNK_NAMES = frozenset({".DS_Store", "Thumbs.db"})
JUNK_PREFIX = "._"


def is_junk(name: str) -> bool:
    """``name`` (a file name, not a path) is file-system debris: never hashed, listed, archived or copied."""
    return name in JUNK_NAMES or name.startswith(JUNK_PREFIX)


IMPLEMENTED = "implemented"
PLANNED = "planned"
STATUSES = (IMPLEMENTED, PLANNED)
FREEZE_LEVELS = (None, "F1", "F2")
GROUPS = ("setup", "data", "freeze", "simulation", "pairwise", "application", "legacy", "sensitivity", "assets",
          "release")

Command = tuple[str, ...]          # the arguments after ``python -m``


@dataclass(frozen=True)
class Stage:
    name: str
    commands: tuple[Command, ...]
    group: str
    heavy: bool = False
    freeze: str | None = None
    tables_only: bool = False
    outputs: tuple[str, ...] = ()
    status: str = PLANNED
    tables_commands: tuple[Command, ...] = ()
    two_gene: bool = False
    # once this freeze is written the stage's outputs are frozen: a run takes its tables_commands (light)
    frozen_after: str | None = None
    note: str = ""

    def commands_for(self, tables_only: bool) -> tuple[Command, ...]:
        return self.tables_commands if (tables_only and self.tables_commands) else self.commands

    def heavy_for(self, tables_only: bool) -> bool:
        return self.heavy and not (tables_only and self.tables_commands)

    def modules(self, tables_only: bool = False) -> list[str]:
        return list(dict.fromkeys(c[0] for c in self.commands_for(tables_only)))


def _tables(module: str) -> tuple[Command, ...]:
    return ((module, "tables"),)


# design tables of sagmb.data.marginals (its DESIGN_TABLES), written by ``marginals all`` and again by ``tables``;
# run_ladder: the nested run-split ladder of a dataset extracted without a cap (kidney, gate G1)
MARGINALS_DESIGN_TABLES = ("qc", "blocks", "states", "state_review", "universe", "edge_sets", "donors", "libraries",
                           "runs", "run_ladder")
# shared.s1_reference_run: the S1 run after gate G1, whose id the marginals metas and pseudotime run records hold
# (code_state.run_id); not the earlier run whose extract layers it reused
S1_REFERENCE_RUN = "20261027_120053_112085"

STAGES: tuple[Stage, ...] = (
    # ------------------------------------------------------------------ S0: set-up
    Stage("decisions", tuple(("sagmb.decisions", "write", m) for m in ROW_MODULES) + (("sagmb.decisions", "validate"),),
          "setup", tables_only=True, outputs=("{TABLES}/analysis_decisions.csv",), status=IMPLEMENTED,
          note="rewrites the decision-log rows of every module in decisions.ROW_MODULES (idempotent), then validates"),
    Stage("inputs", (("sagmb.data.inputs", "verify"),), "setup", tables_only=True, status=IMPLEMENTED,
          note="SHA-256 of every reference input against data/sagmb/inputs/inputs_manifest.json; licensed copies "
               "are fetched first with python -m sagmb.data.inputs fetch"),
    # ------------------------------------------------------------------ S1: data layer (outcome-blind, before F1)
    Stage("extract", (("sagmb.data.extract", "all"),), "data", heavy=True,
          outputs=("{OUT_EXT}/extract/*/cells.parquet", "{OUT_EXT}/extract/*/genes.parquet",
                   "{OUT_EXT}/extract/*/blocks.parquet", "{OUT_EXT}/extract/*/block_runs.parquet",
                   "{OUT_EXT}/extract/*/counts_*.h5"),
          status=IMPLEMENTED,
          note="streams the Tabula Sapiens h5ad files (decontX: QC data pass + extraction pass; raw: one pass) into "
               "CSR extracts of protein-coding genes on the external drive (capped per block; kidney uncapped by "
               "shared.extract_cells_by_dataset), deduplicated by observation_joinid; checkpointed (--resume), "
               "free-space guard, random-sample verification against the source; lib_<layer>_nondom is recomputed "
               "from the count file when the library rule changes; 'all' also writes the run-specific "
               "cross_extract_dedup.json (extract_meta.json holds the timestamp-free identity and timings and is not "
               "hashed; the count files are compared by "
               "content, since their bytes depend on --target-nnz and the resume history; a complete layer is "
               "reused, so a repeat check that re-extracts needs --stage-args extract=--force)"),
    Stage("marginals", (("sagmb.data.marginals", "all"),), "data", heavy=True, tables_only=True,
          tables_commands=_tables("sagmb.data.marginals"),
          outputs=tuple(f"{{TABLES}}/design_{t}.csv" for t in MARGINALS_DESIGN_TABLES)
          + ("{OUT}/marginals/*/*.parquet", "{OUT}/marginals/*/block_sums.h5", "{OUT}/marginals/*/design/*.csv"),
          status=IMPLEMENTED,
          note="per-block sums of both count layers (block_sums.h5, compared by content) and per-state gene sums "
               "(detection, mean, variance, reliability on the log scale), libraries, blocks, states, universe, "
               "edge-set sizes from one-gene detection, donors, 10X runs (marginal and design quantities only; a "
               "two-gene check runs on every output; marginals_meta.json holds timings and is not hashed)"),
    Stage("pseudotime", (("sagmb.leadlag.pseudotime", "all"),), "data", heavy=True, tables_only=True,
          tables_commands=_tables("sagmb.leadlag.pseudotime"),
          outputs=("{TABLES}/design_lineages.csv", "{OUT}/pseudotime/*/*.parquet", "{OUT}/pseudotime/*/*.csv",
                   "{OUT}/pseudotime/*/*.txt", "{OUT}/pseudotime/*/diagnostics.json",
                   "{OUT}/pseudotime/*/halves/*.parquet", "{OUT}/pseudotime/*/halves/design.json"),
          status=IMPLEMENTED,
          note="lineage cells, gene split (C2 pair-set genes and TFs forced to E), DPT on O under PRESPECIFIED "
               "leadlag (root rule, ordering libraries), R2_t of E genes, plasmode on O2, placebo (random "
               "projections, library size, two-group) and sensitivity orderings, resumable donor half-sample DPTs "
               "with their placebos (cell halves under M7c), lineage diagnostics; outcome-blind; load guard between "
               "halves; stored halves of another protocol are refused (exit 1) unless the stage gets "
               "--restart-halves (reproduce_all --stage-args pseudotime=--restart-halves), and a repeat run resumes "
               "them; run_info.json and the per-half .json records hold timings and are not hashed"),
    Stage("g1_summary", (("sagmb.data.marginals", "tables"),), "data", tables_only=True,
          outputs=tuple(f"{{TABLES}}/design_{t}.csv" for t in MARGINALS_DESIGN_TABLES)
          + ("{REPORTS}/g1_design_summary.md",), status=IMPLEMENTED,
          note="design tables and the gate-G1 design summary rebuilt after the pseudotime stage, so the summary "
               "carries the lineage sections and the E2 detection counts"),
    Stage("pin_inputs", (("sagmb.data.pinning", "copy"),
                         ("sagmb.data.pinning", "write", "--expect-run", S1_REFERENCE_RUN)), "data", heavy=True,
          tables_only=True, tables_commands=(("sagmb.data.pinning", "check"),), frozen_after="F1",
          outputs=("{TABLES}/sim_design_inputs.csv", "{OUT}/pinned/*/cells_design.parquet",
                   "{OUT}/pinned/*/genes_screened_E.parquet", "{OUT}/pinned/*/counts_decontx_screened_E.h5"),
          status=IMPLEMENTED,
          note="pins the simulation inputs before F1 (sim.design_inputs): copy writes the internal-disk copies of "
               "the per-cell design columns (immune, lung) and of each lineage's screened E-gene decontX counts (the "
               "only read of the external drive, after the extract identity checks; heavy, so committed code only), "
               "write hashes every file written before F1 that a simulation or design_sets reads into "
               "sim_design_inputs.csv and prints the SHA-256 that the F1 freeze note cites; write --expect-run "
               "refuses marginals and pseudotime outputs written by another run than that of shared.s1_reference_run "
               "(stages.S1_REFERENCE_RUN); once F1 is written copy and write refuse to overwrite, so every run takes "
               "check only (frozen_after F1: light, every row recomputed, exit 1 on a difference), as the tables-only "
               "path always does (a release copy needs the pinned files from the supporting archive); copy_meta.json "
               "is a run record and is not hashed"),
    Stage("freeze_F1", (("sagmb.decisions", "validate"),), "freeze", freeze="F1", tables_only=True,
          note="gate G1: passes only when F1 (data layer, simulation designs, switching rules) is written and "
               "PRESPECIFIED still matches it"),
    # ------------------------------------------------------------------ S2: simulations and plasmodes (under F1)
    Stage("sim_cond", (("sagmb.sim.cond", "run"),), "simulation", heavy=True, freeze="F1", tables_only=True,
          tables_commands=_tables("sagmb.sim.cond"), outputs=("{TABLES}/sim_cond_*.csv",),
          note="C1 simulations and the S5 plasmode on the real design"),
    Stage("sim_leadlag", (("sagmb.sim.leadlag", "run"),), "simulation", heavy=True, freeze="F1", tables_only=True,
          tables_commands=_tables("sagmb.sim.leadlag"), outputs=("{TABLES}/sim_leadlag_*.csv",),
          note="C2 counterexamples, simulations and the spike-in plasmode (independent ordering)"),
    Stage("sim_motifs", (("sagmb.sim.motifs", "run"),), "simulation", heavy=True, freeze="F1", tables_only=True,
          tables_commands=_tables("sagmb.sim.motifs"), outputs=("{TABLES}/sim_motifs_*.csv",),
          note="C3 Tier 1 simulations of the motif nulls"),
    Stage("sim_assoc", (("sagmb.sim.assoc", "run"),), "simulation", heavy=True, freeze="F1", tables_only=True,
          tables_commands=_tables("sagmb.sim.assoc"), outputs=("{TABLES}/sim_assoc_*.csv",),
          note="C4 simulation"),
    Stage("freeze_F2", (("sagmb.decisions", "switches", "--check"), ("sagmb.decisions", "validate")), "freeze",
          freeze="F2", tables_only=True,
          note="gate G2: the F1 switching rules applied to the simulation output by script (their outcomes are "
               "decision-log rows); the stage re-derives them and passes only when F2 is written and matches"),
    # ------------------------------------------------------------------ S3: two-gene statistics (after F2)
    Stage("unitstats", (("sagmb.data.unitstats", "all"),), "pairwise", heavy=True, freeze="F2", two_gene=True,
          outputs=("{OUT_EXT}/unitstats",),
          note="per-block statistics of the pair-set edges and their matched controls"),
    Stage("blockstats", (("sagmb.data.blockstats", "all"),), "pairwise", heavy=True, freeze="F2", two_gene=True,
          outputs=("{OUT_EXT}/blocks",),
          note="per-donor sums of the within-block z-matrices of the in-cap cells (the inputs of the C4 motif score; "
               "the C3 score S2 is computed by motifs_app on the C3 cells)"),
    Stage("cond_app", (("sagmb.cond.app", "all"),), "application", heavy=True, freeze="F2", two_gene=True,
          tables_only=True, tables_commands=_tables("sagmb.cond.app"), outputs=("{TABLES}/cond_*.csv",),
          note="C1 application: analytic CR2, interval-null screen, placebos, variance components"),
    Stage("leadlag_app", (("sagmb.leadlag.app", "all"),), "application", heavy=True, freeze="F2", two_gene=True,
          tables_only=True, tables_commands=_tables("sagmb.leadlag.app"), outputs=("{TABLES}/leadlag_*.csv",),
          note="C2 application: lead-lag statistics, placebo orderings, decoy-TF contrast"),
    Stage("motifs_app", (("sagmb.motifs.app", "all"),), "application", heavy=True, freeze="F2", two_gene=True,
          tables_only=True, tables_commands=_tables("sagmb.motifs.app"), outputs=("{TABLES}/motifs_*.csv",),
          note="C3 application across k: nulls N1-N4, CRN jackknife, closure test"),
    Stage("assoc_gate", (("sagmb.assoc.gate", "all"),), "application", freeze="F2", two_gene=True,
          tables_only=True, outputs=("{TABLES}/assoc_gate*.csv",),
          note="outcome-blind gate of the C4 application (reliabilities of the per-edge scores)"),
    Stage("assoc_app", (("sagmb.assoc.app", "all"),), "application", heavy=True, freeze="F2", two_gene=True,
          tables_only=True, tables_commands=_tables("sagmb.assoc.app"), outputs=("{TABLES}/assoc_*.csv",),
          note="C4 application (supplement), run only when the gate opens"),
    Stage("legacy", (("sagmb.cond.legacy", "all"), ("sagmb.leadlag.legacy", "all"), ("sagmb.motifs.legacy", "all")),
          "legacy", heavy=True, freeze="F2", two_gene=True, tables_only=True,
          tables_commands=(("sagmb.cond.legacy", "tables"), ("sagmb.leadlag.legacy", "tables"),
                           ("sagmb.motifs.legacy", "tables")),
          outputs=("{TABLES}/legacy_*.csv",),
          note="reproductions of the legacy sp28 / sp29 / sp34 numbers (supplement); never reused as results"),
    Stage("sensitivity", (("sagmb.sensitivity", "all"),), "sensitivity", heavy=True, freeze="F2", two_gene=True,
          tables_only=True, tables_commands=_tables("sagmb.sensitivity"), outputs=("{TABLES}/sens_*.csv",),
          note="the robustness core sets of plan section 4 and the other reported sensitivities"),
    # ------------------------------------------------------------------ S4/S5: paper assets and release check
    Stage("paper_assets", (("sagmb.make_paper_assets", "all"),), "assets", tables_only=True,
          outputs=("{PAPER}/numbers.tex", "{PAPER}/tables/*.tex", "{PAPER}/figures/*", "{PAPER}/references_*.tex",
                   "{REPORTS}/binding_number_audit.csv"),
          status=IMPLEMENTED, note="manuscript tables, figures and prose-number macros from data/sagmb/tables"),
    Stage("release", (("sagmb.release_check", "--dest", "<empty directory outside the repository>"),), "release",
          heavy=True,
          note="run separately (never by reproduce_all, which it calls itself): fresh copy of the tracked files "
               "plus the supporting archive, tables-only run and hash comparison"),
)


def by_name(registry: tuple[Stage, ...] | list[Stage] = STAGES) -> dict[str, Stage]:
    return {s.name: s for s in registry}


def problems(registry: tuple[Stage, ...] | list[Stage] = STAGES) -> list[str]:
    """Inconsistencies of a registry (empty list if none).

    Besides the field values, a stage that needs freeze ``L`` must come after the gate ``freeze_L`` when
    that gate is in the registry, every two-gene stage needs F2, and no stage declares a run-specific table
    as an output.  A stage frozen after ``L`` (``frozen_after``) needs tables commands, which a run takes once ``L``
    is written, and can run its full commands only before ``L``: it needs a lower freeze level than ``L`` and comes
    before the gate ``freeze_L`` when that gate is in the registry.
    """
    errs = []
    names = [s.name for s in registry]
    for n in sorted({n for n in names if names.count(n) > 1}):
        errs.append(f"stage name {n!r} used more than once")
    idx = {s.name: i for i, s in enumerate(registry)}
    for i, s in enumerate(registry):
        if not s.name or not s.name.replace("_", "").isalnum():
            errs.append(f"stage name {s.name!r} is not an identifier")
        if s.status not in STATUSES:
            errs.append(f"{s.name}: status {s.status!r} not in {STATUSES}")
        if s.group not in GROUPS:
            errs.append(f"{s.name}: group {s.group!r} not in {GROUPS}")
        if s.freeze not in FREEZE_LEVELS:
            errs.append(f"{s.name}: freeze {s.freeze!r} not in {FREEZE_LEVELS}")
        for c in s.commands + s.tables_commands:
            if not c or not all(isinstance(x, str) and x for x in c):
                errs.append(f"{s.name}: malformed command {c!r}")
        if not s.commands:
            errs.append(f"{s.name}: no command")
        if s.tables_commands and not s.tables_only:
            errs.append(f"{s.name}: tables_commands given but the stage is not on the tables-only path")
        if s.two_gene and s.freeze != "F2":
            errs.append(f"{s.name}: computes two-gene statistics, so it needs F2 (has {s.freeze})")
        run_specific = [t for t in RUN_SPECIFIC_TABLES for pat in s.outputs if f"{{TABLES}}/{t}." in pat]
        if run_specific:
            errs.append(f"{s.name}: declares the run-specific table(s) {', '.join(run_specific)} as output "
                        "(the repeat check leaves them out)")
        gate = f"freeze_{s.freeze}" if s.freeze else None
        if gate and gate != s.name and gate in idx and idx[gate] > i:
            errs.append(f"{s.name}: needs {s.freeze} but comes before the gate {gate}")
        if s.frozen_after is not None:
            later = f"freeze_{s.frozen_after}"
            if s.frozen_after not in FREEZE_LEVELS[1:] or not s.tables_commands:
                errs.append(f"{s.name}: frozen_after {s.frozen_after!r} needs a freeze level and tables_commands")
            elif s.freeze in FREEZE_LEVELS and FREEZE_LEVELS.index(s.freeze) >= FREEZE_LEVELS.index(s.frozen_after):
                errs.append(f"{s.name}: needs {s.freeze} but is frozen after {s.frozen_after}, so its full commands "
                            "never run")
            elif later in idx and idx[later] < i:
                errs.append(f"{s.name}: frozen after {s.frozen_after} but comes after the gate {later}, so its full "
                            "commands never run")
    return errs
