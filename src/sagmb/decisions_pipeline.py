"""Decision-log rows of the pipeline entry point (module ``pipeline``: ``sagmb.stages``, ``sagmb.reproduce_all``):
implementation choices that do not depend on any result.

    python -m sagmb.decisions write pipeline
"""
from __future__ import annotations

DATE = "2026-10-26"
SRC = "src/sagmb/stages.py, src/sagmb/reproduce_all.py"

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
    ("pipe_repeat_check", "Determinism is checked by running a stage twice (--repeat-check) and comparing the "
     "SHA-256 of its declared outputs; a difference fails the run", f"{SRC} output_hashes"),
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
    ("pipe_timing_record", "Wall time, peak RSS (largest ru_maxrss of os.wait4 over the stage's command processes), "
     "CPU time, exit code and 1-minute load of every executed stage run are appended to "
     "data/sagmb/tables/pipeline_stage_timings.csv; logs go to <SAGMB_OUT>/pipeline/logs/<run id>/",
     f"{SRC} run_command, append_timings"),
]


def rows() -> list[dict]:
    return [dict(id=i, date=DATE, status="module_design", item=it, note=n) for i, it, n in DESIGN]
