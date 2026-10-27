"""Decision-log rows of the pipeline entry point (module ``pipeline``: ``sagmb.stages``, ``sagmb.reproduce_all``,
``sagmb.release_check``): implementation choices that do not depend on any result.

``DESIGN_G1`` holds the code fixes C2, C3, C6 and C7 of the gate-G1 validation of the S1 run (dated 2026-10-27).
They change how runs are recorded and checked, not any analysis, and use no design quantity of the data.  A row
whose text they change keeps its 2026-10-26 version, written with the S0 scaffolding, as ``<id>~s0``
(superseded): the suffix names the stage of the replaced row, as ``~s0`` in decisions_s0 and ``~s1`` in
decisions_s1, decisions_extract, decisions_marginals and decisions_leadlag.

    python -m sagmb.decisions write pipeline
"""
from __future__ import annotations

DATE = "2026-10-26"
DATE_G1 = "2026-10-27"
SRC = "src/sagmb/stages.py, src/sagmb/reproduce_all.py"
SRC_RC = "src/sagmb/release_check.py"
# note suffix of the G1 rows: decided after the full S1 run, on pipeline records only
AFTER_S1 = "decided after the full S1 run; no quantity of the data enters"

DESIGN = [
    ("pipe_two_gene_after_f2", "Outcome blindness in the stage registry: every stage that computes a statistic of "
     "two genes (pairwise association, motif count) is registered with freeze F2 and placed after the freeze_F2 "
     "gate; stages before F2 compute marginal and design quantities only (stages.problems and the registry tests "
     "enforce it; each stage calls common.freeze_guard before it runs)",
     f"{SRC}; plan section 4 stage order"),
    ("pipe_freeze_gates", "The pipeline never writes a freeze: the freeze_F1 / freeze_F2 stages are gates that pass "
     "only when the author has written the freeze (python -m sagmb.decisions freeze F1|F2) and PRESPECIFIED still "
     "matches its hash; --post-hoc <id> needs an existing post_hoc row and is exported to the stages as "
     "SAGMB_POST_HOC", f"{SRC}; common.freeze_guard"),
    ("pipe_planned_refuse", "A selection that contains a planned stage, or an implemented stage whose module is "
     "missing, is refused before any stage runs (exit 2), so a partial run is never reported as a reproduction",
     f"{SRC} preflight"),
    ("pipe_machine_guard", "Heavy stages run only when common.machine_status() is ok (1-minute load <= 8, free memory "
     ">= 8 GiB); otherwise they are refused (exit 75) or, with --wait-busy, polled; --force-busy is recorded in the "
     "timing row; stages run one command at a time, each in a fresh subprocess with common.thread_env()",
     f"{SRC}; g0_machine_priority"),
    ("pipe_manifest_scope", "data/sagmb/tables/MANIFEST.sha256 covers data/sagmb/tables/*.csv, configs/sagmb/*.json, "
     "data/sagmb/inputs/inputs_manifest.json and paper/sagmb/numbers.tex, without lock and temporary files and "
     "without the run-specific tables of stages.RUN_SPECIFIC_TABLES (the list release_check uses), so "
     "--check-manifest after a rerun or a release check tests that the tables and the prose numbers were "
     "reproduced; the check also rejects a path listed twice, a path not in normal form, an absolute or out-of-root "
     "path and a listed file it does not cover; it is written only on request", f"{SRC} manifest_files"),
    ("pipe_environment_no_paths", "pipeline_environment.json records the Python environment as kind, name and "
     "interpreter path relative to its prefix, and replaces the environment prefix, repository root and home "
     "directory by placeholders in every string, so the committed record holds no private absolute path",
     f"{SRC} python_environment, scrub_paths"),
]

# 2026-10-26 (S0) versions of rows that DESIGN_G1 replaces (kept as <id>~s0, superseded)
SUPERSEDED = [
    ("pipe_repeat_check", "Determinism is checked by running a stage twice (--repeat-check) and comparing the "
     "SHA-256 of its declared outputs; a difference fails the run", f"{SRC} output_hashes"),
    ("pipe_timing_record", "Wall time, peak RSS (largest ru_maxrss of os.wait4 over the stage's command processes), "
     "CPU time, exit code and 1-minute load of every executed stage run are appended to "
     "data/sagmb/tables/pipeline_stage_timings.csv; logs go to <SAGMB_OUT>/pipeline/logs/<run id>/",
     f"{SRC} run_command, append_timings"),
]

DESIGN_G1 = [
    ("pipe_repeat_check", "Determinism is checked by running a stage twice (--repeat-check) and comparing the "
     "identities of its declared outputs; a difference fails the run. The identity of a file is the SHA-256 of its "
     "bytes; that of an HDF5 file (.h5, .hdf5) is h5_content_sha256, a SHA-256 over every group and dataset in "
     "sorted path order (path, attributes by name, dtype, shape and values, little-endian), because the bytes of "
     "the extract count files depend on --target-nnz and on the resume history (chunking, resizes, truncations); "
     "an unreadable HDF5 file never counts as identical. The marginals stage declares block_sums.h5 and its "
     "per-dataset design/*.csv, and g1_summary the design tables it rewrites. A stage that reuses complete outputs "
     "compares them with themselves unless told to recompute (e.g. --stage-args extract=--force)",
     f"{SRC} output_hashes, h5_content_sha256; gate-G1 validation, code fix C6; {AFTER_S1}"),
    ("pipe_timing_record", "Wall time, peak RSS (largest ru_maxrss of os.wait4 over the stage's command processes), "
     "CPU time, exit code, 1-minute load and the code at the start of every executed stage run (git_head, and the "
     "dirty guard's dirty_code, code_sha256 and allow_dirty) are appended to "
     "data/sagmb/tables/pipeline_stage_timings.csv; code_sha256 is a SHA-256 over the uncommitted code files "
     "(path and content of each), empty on committed code, so with the head it identifies the code that ran; the "
     "whole-tree state of common.git_state() (dirty flag, digest of git status --porcelain) is not a column, since "
     "inside a recorded run it always lists the driver's own records (pipeline_environment.json is rewritten "
     "before the first stage), whatever the code; a table with the earlier header (without the three git-state "
     "columns) is migrated in place at the next append, its rows keeping every value and the new columns empty; "
     "logs go to <SAGMB_OUT>/pipeline/logs/<run id>/",
     f"{SRC} run_command, append_timings, code_sha256, OLD_TIMING_COLUMNS; gate-G1 validation, code fixes C2 and "
     f"C3; {AFTER_S1}"),
    ("pipe_git_state_per_stage", "The git state is read at the start of every stage run, after the freeze and "
     "machine-load guards (a wait can last hours), and recorded in that stage's timing row and in "
     "pipeline_environment.json (run.stages: full head, dirty_code, code_sha256), instead of one head read when "
     "the driver starts; the top-level git fields of pipeline_environment.json are those of the driver start, "
     "before the run has written anything. The stage's subprocesses get the head and the dirty guard's state "
     "(SAGMB_GIT_HEAD, SAGMB_GIT_DIRTY_CODE, SAGMB_GIT_CODE_SHA256), which reproduce_all.stage_git_state returns "
     "to a stage for its meta: inside a run a stage's own common.git_state() reports a dirty tree whatever the "
     "code, because the driver's records in data/sagmb/tables have changed, so its dirty flag and digest say "
     "nothing about the code and the timing row (or stage_git_state) is the record of the code that ran. The "
     "driver of the full S1 run (20261027_003715_739039) read the head 20 s before the code it ran was committed, "
     "so its four S1 timing rows and the environment record named the parent commit ac2a121; they were corrected "
     "to 506d6d4 before they were committed",
     f"{SRC} git_record, git_env, stage_git_state, run; common.git_state; gate-G1 validation, code fix C2; "
     f"{AFTER_S1}"),
    ("pipe_dirty_guard", "Heavy stages run only on committed code: a stage run is refused (exit 3) when the working "
     "tree differs from the head in a file that counts as code, i.e. any changed, deleted or untracked file not "
     "ignored by git, except the files a run writes itself (everything under data/sagmb/tables, the requirements "
     "lock, the declared stage outputs inside the repository); the test runs once before any stage when the "
     "selection holds a heavy stage and again at the start of every stage run; --allow-dirty or "
     "SAGMB_ALLOW_DIRTY=1 overrides it, recorded in the timing row (allow_dirty) with the changed files in run.log "
     "and the code that ran identified by the head and code_sha256 (the porcelain digest names the changed files "
     "only, so two different edits of one file would hash alike), and exported to the stages as "
     "SAGMB_ALLOW_DIRTY=1; light stages and runs outside a git checkout (a release copy, git state recorded empty) "
     "are never refused. The release-check summary row records the SHA-256 of git status --porcelain next to "
     "worktree_dirty",
     f"{SRC} code_changes, code_sha256, git_record; {SRC_RC} make_copy; gate-G1 validation, code fix C3; "
     f"{AFTER_S1}"),
    ("pipe_junk_files", "File-system debris (stages.is_junk: .DS_Store, Thumbs.db and the AppleDouble files ._<name> "
     "that macOS writes next to every file on the exFAT extract drive) is left out of every repeat-check hash, the "
     "table manifest, the requirements scan, the release file list and copy, the supporting archive and its member "
     "check (debris members of a repacked archive are not extracted), the input lists read from run logs and the "
     "table and paper-asset comparisons",
     f"{SRC} is_junk, output_hashes, manifest_files; {SRC_RC}; gate-G1 validation, code fix C7; {AFTER_S1}"),
    ("pipe_stage_args", "--stage-args STAGE=ARGS appends ARGS (shell-split) to every command of a selected stage, so "
     "that a stage option the registry does not pass reaches the stage through the pipeline and is recorded in the "
     "commands column of the timing row and in the logs (the S1 rerun after gate G1 passes "
     "pseudotime=--restart-halves, since the stored half-samples were made under the earlier protocol); the "
     "machine-load options are refused there, being the pipeline's own, also abbreviated (a prefix of "
     "--force-busy or --wait-busy that the stage's argparse would expand to it, i.e. one that is not itself an "
     "option of the stage's modules: --force is refused for marginals and pseudotime, kept for extract, which has "
     "a --force option); an unknown or unselected stage is refused (exit 2)",
     f"{SRC} parse_stage_args, stage_owned_option, module_options, with_stage_args; gate-G1 rerun; {AFTER_S1}"),
]


def rows() -> list[dict]:
    out = [dict(id=i, date=DATE, status="module_design", item=it, note=n) for i, it, n in DESIGN]
    out += [dict(id=f"{i}~s0", date=DATE, status="superseded", item=it, note=f"{n}; superseded on {DATE_G1} ({i})")
            for i, it, n in SUPERSEDED]
    out += [dict(id=i, date=DATE_G1, status="module_design", item=it, note=n) for i, it, n in DESIGN_G1]
    return out
