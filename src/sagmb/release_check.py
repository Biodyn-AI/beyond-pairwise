"""Fresh-copy release check of the tables-only path, and the supporting archive of stored outputs.

Adapted from subproject 24 ``src/r2/release_check.py`` (fresh copy, table and paper-asset comparison) and
``src/r2/reproduce_all.py --release-archive`` / ``--trace-inputs`` (supporting archive from a traced run).

Table check (default)
---------------------
Simulates a fresh clone without committing anything.  It

1. copies exactly the files a commit of the working tree would contain (``git ls-files -co
   --exclude-standard`` in the repository) into an empty directory outside biodyn-work, the external drive and
   the output roots (inside them, the copy's derived paths ``common.SP`` / ``common.BW`` would reach real data);
2. optionally extracts the supporting archive (``--archive``): the archive's SHA-256 sidecar
   (``<archive>.sha256``) must match, every member must lie under ``outputs/sagmb/`` or ``outputs_ext/sagmb/``
   and may not overwrite a repository file, and every extracted file must match the member list
   ``outputs/SUPPORTING_OUTPUTS.sha256``;
3. moves the committed tables of ``data/sagmb/tables`` out of the copy's table directory (except
   ``KEEP_TABLES``: those a run updates rather than writes, and ``sim_design_inputs.csv``, which the tables-only
   path checks against the pinned files but never writes), so that a table counts as reproduced only if the run
   wrote it again;
4. checks that the copy imports its own ``sagmb`` package with every output path inside the copy, then runs
   ``python -m sagmb.reproduce_all --tables-only`` in the copy, with the selection and machine-load options
   given here (``--only``, ``--skip``, ``--force-busy``, ``--wait-busy``, ``--trace-inputs``) passed on;
   while stages are still planned, ``--tables-only`` alone is refused (exit 2), so S0 checks pass ``--only
   decisions inputs``.  Environment (``clean_env``): ``PYTHONPATH`` = the copy's
   ``src`` only, ``SAGMB_OUT`` / ``SAGMB_OUT_EXT`` inside the copy, ``SAGMB_EXT`` a directory that does not
   exist, so neither the Tabula Sapiens files nor the external drive are reachable; BLAS/OpenMP pools capped
   at ``PRESPECIFIED['shared']['threads_per_process']``);
5. compares the SHA-256 of every ``data/sagmb/tables/*.csv`` of the copy with the working tree's tables at
   copy time (snapshot in the copy).  ``RUN_SPECIFIC_TABLES`` are listed but not compared; the decision log
   is compared as a set of rows; a difference confined to run-time columns (``TIMING_COL``) is reported as
   such; any other difference, a missing or an extra table, a failed run or (with ``--trace-inputs``) a data
   file read outside the copy fails the check.

``--paper-assets`` (on an existing copy, after the table check) refreshes the copy's code and paper sources
from the working tree (keeping the copy's regenerated tables), moves the copy's generated assets
(``paper/sagmb/numbers.tex``, ``paper/sagmb/tables/*.tex``) aside, runs ``python -m sagmb.make_paper_assets
<step>`` for each of ``--asset-steps`` (default ``all``, the command of the ``paper_assets`` stage) in the copy
and compares the regenerated assets with the ones moved
aside: identical, identical apart from time stamps in provenance lines, different only in run-time macros
(``\\nPipe*``), or different.

Supporting archive (``--release-archive RUN_LOG_DIR``)
-----------------------------------------------------
Builds ``outputs/release/sagmb_supporting_outputs.tar.gz`` (next to ``SAGMB_OUT``; default
``../outputs/release`` of the repository) from the input list of a run: ``RUN_LOG_DIR/inputs.txt``, or a file
given directly, with one path per line (absolute; relative paths are taken from the repository root, or from
``SAGMB_OUT`` / ``SAGMB_OUT_EXT`` when they start with ``outputs/sagmb/`` / ``outputs_ext/sagmb/``; a
directory stands for every file under it), or the per-step trace files ``RUN_LOG_DIR/trace/*.txt`` (lines
``R|W|L <tab> pid <tab> path``, read in file-name order; a file counts when it was read before the run wrote
it).  Every listed file under ``SAGMB_OUT`` / ``SAGMB_OUT_EXT`` becomes a member (named as in the copy, so
the archive extracts at the root of a clone); files of the repository, fetched reference inputs, the Python
environment and files elsewhere are not archived and are reported (``outside`` and untracked repository
files: a fresh clone lacks them, exit code 1).  ``--archive-extra`` adds globs in the archive layout
(``outputs/sagmb/...``), e.g. for the files a stage opens only through a C library, which the trace does not see:
the pinned count copies ``outputs/sagmb/pinned/*/counts_decontx_screened_E.h5``, which the tables-only check of the
pin_inputs stage reads with h5py.  Written with it: the SHA-256 sidecar, the member list with the SHA-256 of every file
(also inside the archive), a README and a JSON record.  The archive bytes depend only on the members and
their modification times (sorted members, normalised owners and modes, gzip header time 0).

Usage (from the repository root; light, but the copy run takes as long as the tables-only path)::

    PYTHONPATH=src python -m sagmb.release_check --dest <empty dir outside biodyn-work> \\
        [--archive ../outputs/release/sagmb_supporting_outputs.tar.gz] [--only STAGE ... | --skip STAGE ...] \\
        [--force-busy | --wait-busy MIN] [--trace-inputs] [--keep-tables] [--with-inputs]
    PYTHONPATH=src python -m sagmb.release_check --dest <empty dir> --only decisions inputs      # in S0
    PYTHONPATH=src python -m sagmb.release_check --dest <dir> --dry-run        # what would be copied and run
    PYTHONPATH=src python -m sagmb.release_check --dest <existing copy> --compare-only
    PYTHONPATH=src python -m sagmb.release_check --dest <existing copy> --paper-assets [--asset-steps all]
    PYTHONPATH=src python -m sagmb.release_check --release-archive <SAGMB_OUT>/pipeline/logs/<run id> \\
        [--archive-extra 'outputs/sagmb/sim/*/summary.csv' ...]

File-system debris (``stages.is_junk``: ``.DS_Store``, ``Thumbs.db`` and the AppleDouble files ``._<name>`` that
macOS writes next to every file on the exFAT extract drive) is never copied, archived, extracted, listed in a
member list, read as an input list or compared.

Results: ``<SAGMB_OUT>/release_check/{compare.csv, summary.json, copy_run.out}`` and, for the paper assets,
``{paper_assets_compare.csv, summary_paper_assets.json, copy_paper_assets_run.out}``; one row per check
(``tables``, ``paper_assets``) in ``data/sagmb/tables/pipeline_release_check.csv`` (a procedural record,
itself excluded from the comparison; the git head, whether the working tree was dirty and the SHA-256 of its
``git status --porcelain`` when the copy was made).  The copy is left in place.  Layout of the copy::

    <dest>/                         repository files (git ls-files -co --exclude-standard)
    <dest>/outputs/sagmb/           SAGMB_OUT of the copy (archive members outputs/sagmb/...)
    <dest>/outputs_ext/sagmb/       SAGMB_OUT_EXT of the copy (archive members outputs_ext/sagmb/...)
    <dest>/outputs/release_copy.json, reference_tables/, tables_committed/, paper_assets_committed/
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from . import common
from .stages import RUN_SPECIFIC_TABLES, is_junk

PY = sys.executable

# Archive layout: members are named as they lie in the copy (and in a clone with the archive extracted at its root)
ARC_OUT = "outputs/sagmb"                     # -> SAGMB_OUT of the copy
ARC_OUT_EXT = "outputs_ext/sagmb"             # -> SAGMB_OUT_EXT of the copy
ARC_LIST = "outputs/SUPPORTING_OUTPUTS.sha256"
ARCHIVE_NAME = "sagmb_supporting_outputs.tar.gz"
NO_EXT = "_no_external_data"                  # SAGMB_EXT of the copy; never created
MARKER = "outputs/release_copy.json"
REFERENCE = "outputs/reference_tables"        # the working tree's tables at copy time
TABLES_ASIDE = "outputs/tables_committed"
ASSETS_ASIDE = "outputs/paper_assets_committed"
# temporary files, never archived or copied as inputs (file-system debris: stages.is_junk)
JUNK_SUFFIXES = (".tmp", ".lock", ".pyc", ".mismatch")    # .mismatch: a download that failed its SHA-256

# Tables that describe a run rather than an analysis result: listed in compare.csv, never compared.
# RUN_SPECIFIC_TABLES (imported from .stages) is the one list shared with reproduce_all
# The decision log: each module replaces its own rows, so a rerun may change only the row order.
ROW_SET_TABLES = {"analysis_decisions"}
# Committed tables a run updates rather than writes from scratch, and the pinned simulation inputs: only the full
# pin_inputs stage writes sim_design_inputs (sagmb.data.pinning write, before F1), and its tables-only command
# (pinning check) reads it without writing.  All other tables are moved aside in the copy.
KEEP_TABLES = {"analysis_decisions", "pipeline_stage_timings", "pipeline_release_check", "sim_design_inputs"}
# Columns that record when or how fast something ran, not an analysis result.
TIMING_COL = re.compile(r"(^|_)(runtime|wall_time|elapsed|timestamp|written|started|finished|checked_at|built_at|"
                        r"build_time|time_s|seconds)(_|$)", re.I)
# Library caches, settings and the Python environment (not data).
ENV_PATH = re.compile(r"/(site-packages|dist-packages)/|/\.(matplotlib|bokeh|cache|config|jupyter|keras|local)/|"
                      r"/\.condarc$|/numba_cache/|/__pycache__/")

# Paper assets: generated by make_paper_assets (one subprocess per step, in this order; ``all`` is the command of
# the paper_assets stage of sagmb.stages)
PAPER_ASSET_STEPS = ("all",)
ASSET_GLOBS = ("numbers.tex", "tables/*.tex", "references_*.tex")
_TS = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?")
_PROV = re.compile(r"provenance:|^%?\s*Generated |generated by|\(modified \d{4}-", re.I)
_TIMING_MACRO = re.compile(r"^\\newcommand\{\\nPipe[A-Za-z]*\}")

COMPARE_COLUMNS = ["table", "status", "regenerated", "sha256_repo", "sha256_copy", "differing_columns",
                   "n_differing_cells", "note"]
ASSET_COLUMNS = ["asset", "status", "sha256_repo", "sha256_copy", "detail"]
SUMMARY_COLUMNS = ["check", "date", "git_head", "worktree_dirty", "dirty_sha256", "n_files", "n_identical",
                   "n_timing_only", "n_different", "n_missing", "n_only_in_copy", "n_excluded", "copy_run_exit",
                   "archive_sha256", "result"]
CHECKS = ("tables", "paper_assets")
FAIL_STATUSES = ("differs", "missing_in_copy", "only_in_copy")


def result_dir() -> Path:
    return Path(common.OUT) / "release_check"


def release_dir() -> Path:
    return Path(common.OUT).parent / "release"


def summary_table() -> Path:
    return Path(common.TABLES) / "pipeline_release_check.csv"


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _glob(d: Path, pattern: str) -> list[Path]:
    """``Path(d).glob(pattern)`` without file-system debris, sorted."""
    return sorted(p for p in Path(d).glob(pattern) if not is_junk(p.name))


# =============================================================================================
# Repository file list and destination
# =============================================================================================


def _git(repo: Path, *args: str) -> bytes:
    try:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        err = getattr(e, "stderr", b"") or b""
        raise SystemExit(f"git {' '.join(args)} failed in {repo}: {err.decode(errors='replace').strip() or e}")


def release_files(repo: Path | None = None) -> list[str]:
    """Files a commit of the working tree would contain: tracked + untracked, not ignored, present on disk; never
    file-system debris (an AppleDouble ``._*`` file is not ignored by the repository's .gitignore)."""
    repo = Path(repo or common.REPO)
    out = _git(repo, "ls-files", "-co", "--exclude-standard", "-z")
    return sorted({f for f in out.decode().split("\0")
                   if f and not is_junk(f.rsplit("/", 1)[-1]) and (repo / f).is_file()})


def worktree_dirty(repo: Path | None = None) -> bool:
    return bool(_git(Path(repo or common.REPO), "status", "--porcelain").strip())


def _module_in(files, module: str) -> bool:
    """``python -m sagmb.<module>`` can run from the file list (module file or package with __main__)."""
    fs = set(files)
    return f"src/sagmb/{module}.py" in fs or f"src/sagmb/{module}/__main__.py" in fs


def _inside(p, root) -> bool:
    a, r = os.path.realpath(p), os.path.realpath(root)
    return a == r or a.startswith(r.rstrip(os.sep) + os.sep)


def check_destination(dest: Path, must_be_empty: bool = True) -> Path:
    """Resolve ``dest``; refuse a location inside the repository, biodyn-work, the external drive or an output
    root, a file, and (``must_be_empty``) a non-empty directory."""
    dest = Path(dest).expanduser().resolve()
    roots = (("the repository", common.REPO), ("biodyn-work", common.BW), ("the external drive", common.EXT),
             ("SAGMB_OUT", common.OUT), ("SAGMB_OUT_EXT", common.OUT_EXT))
    for name, root in roots:
        if _inside(dest, root):
            raise SystemExit(f"the release copy must be outside {name} ({root}): there the copy's derived paths "
                             "(common.SP, common.BW) or outputs would reach the real data")
    if dest.exists() and not dest.is_dir():
        raise SystemExit(f"{dest} is not a directory")
    if must_be_empty and dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} is not empty; give an empty or new directory")
    return dest


def read_marker(dest: Path) -> dict:
    m = Path(dest) / MARKER
    if not m.is_file():
        raise SystemExit(f"{dest} is not a release copy made by this check (no {MARKER}); run the table check first")
    return json.loads(m.read_text())


# =============================================================================================
# Supporting archive: verification and extraction
# =============================================================================================


def _allowed_member(m: tarfile.TarInfo) -> bool:
    name = m.name
    if not name or name.startswith("/") or "\\" in name or ".." in name.split("/"):
        return False
    roots = (ARC_OUT, ARC_OUT_EXT)
    if m.isdir():
        d = name.rstrip("/")
        return any(r == d or r.startswith(d + "/") or d.startswith(r + "/") for r in roots)
    if not m.isfile():
        return False                        # no links, devices or fifos
    return name == ARC_LIST or any(name.startswith(r + "/") for r in roots)


def verify_archive(archive: Path) -> dict:
    """Check the SHA-256 sidecar and the member names of a supporting archive (nothing is extracted)."""
    archive = Path(archive).expanduser().resolve()
    if not archive.is_file():
        raise SystemExit(f"archive {archive} not found")
    side = Path(str(archive) + ".sha256")
    if not side.is_file():
        raise SystemExit(f"no SHA-256 sidecar {side.name} next to the archive")
    tok = side.read_text().split()
    want = tok[0].lower() if tok else ""
    got = common.sha256_file(archive)
    if got != want:
        raise SystemExit(f"archive SHA-256 {got} does not match its sidecar ({want or 'empty'})")
    with tarfile.open(archive, "r:gz") as tf:
        members = tf.getmembers()
    bad = [m.name for m in members if not _allowed_member(m)]
    if bad:
        raise SystemExit(f"{len(bad)} archive members outside {ARC_OUT}/ and {ARC_OUT_EXT}/ or not regular files, "
                         f"e.g. {bad[:3]}")
    files = [m for m in members if m.isfile() and not _junk_member(m)]
    if ARC_LIST not in {m.name for m in files}:
        raise SystemExit(f"the archive has no member list {ARC_LIST}")
    return dict(path=str(archive), sha256=got, n_members=len(files), bytes=sum(m.size for m in files))


def _junk_member(m: tarfile.TarInfo) -> bool:
    """File-system debris, e.g. the ``._*`` members that macOS tar adds when an archive is repacked there."""
    return is_junk(m.name.rstrip("/").rsplit("/", 1)[-1])


def verify_member_list(root: Path) -> int:
    """Every file of ``ARC_LIST`` exists under ``root`` with its SHA-256, and no unlisted file was extracted
    (file-system debris that the volume adds next to the extracted files is ignored)."""
    root = Path(root)
    listed: dict[str, str] = {}
    for ln in (root / ARC_LIST).read_text().splitlines():
        if ln.strip():
            h, rel = ln.split("  ", 1)
            listed[rel] = h
    bad = [r for r, h in listed.items() if not (root / r).is_file() or common.sha256_file(root / r) != h]
    found = {p.relative_to(root).as_posix() for d in (ARC_OUT, ARC_OUT_EXT) if (root / d).is_dir()
             for p in (root / d).rglob("*") if p.is_file() and not is_junk(p.name)}
    extra = sorted(found - set(listed))
    if bad or extra:
        raise SystemExit(f"extracted archive does not match {ARC_LIST}: {len(bad)} missing or changed "
                         f"(e.g. {bad[:3]}), {len(extra)} unlisted (e.g. {extra[:3]})")
    return len(listed)


def extract_archive(archive: Path, dest: Path) -> int:
    """Extract a verified archive into the copy (without file-system debris members) and check every file against
    the member list."""
    with tarfile.open(archive, "r:gz") as tf:
        members = [m for m in tf.getmembers() if not _junk_member(m)]
        clash = [m.name for m in members if m.isfile() and (Path(dest) / m.name).exists()]
        if clash:
            raise SystemExit(f"archive members would overwrite files of the copy, e.g. {clash[:3]}")
        tf.extractall(dest, members=members, filter="data")
    return verify_member_list(dest)


# =============================================================================================
# The copy
# =============================================================================================


def make_copy(dest: Path, archive: Path | None = None, keep_tables: bool = False,
              with_inputs: bool = False) -> dict:
    """Copy the release files into the empty ``dest``, extract the archive, snapshot the working tree's tables
    and move the committed tables aside.  Returns the copy's record (also in ``<dest>/outputs/release_copy.json``)."""
    repo = Path(common.REPO)
    dest = check_destination(dest)
    files = release_files(repo)
    if not _module_in(files, "reproduce_all"):
        raise SystemExit("src/sagmb/reproduce_all.py is not part of the release (missing, or untracked and ignored)")
    arc = verify_archive(archive) if archive is not None else None
    repo_bytes = sum((repo / f).stat().st_size for f in files)
    dest.mkdir(parents=True, exist_ok=True)
    common.check_free_space(dest, 1.2 * (repo_bytes + (arc["bytes"] if arc else 0)) / 2**30 + 1.0)
    for f in files:
        q = dest / f
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / f, q)
    inputs = []
    if with_inputs:   # the gitignored reference copies, as `python -m sagmb.data.inputs fetch` would leave them
        have = set(files)
        for p in sorted(Path(common.INPUTS).rglob("*")):
            rel = p.relative_to(repo).as_posix()
            if p.is_file() and rel not in have and not is_junk(p.name) and not p.name.endswith(JUNK_SUFFIXES):
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest / rel)
                inputs.append(rel)
    n_verified = extract_archive(Path(arc["path"]), dest) if arc else 0
    tables_rel = Path(common.TABLES).relative_to(repo)
    ref = dest / REFERENCE
    ref.mkdir(parents=True)
    for t in _glob(common.TABLES, "*.csv"):
        shutil.copy2(t, ref / t.name)
    moved = []
    if not keep_tables:
        aside = dest / TABLES_ASIDE
        aside.mkdir(parents=True)
        for t in _glob(dest / tables_rel, "*.csv"):
            if t.stem not in KEEP_TABLES:
                shutil.move(str(t), aside / t.name)
                moved.append(t.stem)
    for d in (ARC_OUT, ARC_OUT_EXT):
        (dest / d).mkdir(parents=True, exist_ok=True)
    gs = common.git_state()
    marker = dict(created=_now(), source_repo=str(repo), git_head=gs["git_head"],
                  worktree_dirty=worktree_dirty(repo), dirty_sha256=gs["dirty_sha256"],
                  n_repo_files=len(files), bytes_repo_files=repo_bytes,
                  archive=arc, n_archive_verified=n_verified, inputs_copied=inputs,
                  tables_moved_aside=moved, kept_tables=sorted(KEEP_TABLES), keep_tables=keep_tables)
    common.write_json(marker, dest / MARKER)
    return marker


def clean_env(dest: Path, base: dict | None = None) -> dict:
    """Environment of the copy's runs: no route to the working tree, the outputs or the external drive."""
    dest = Path(dest)
    src = dict(os.environ if base is None else base)
    real = [str(p) for p in (common.EXT, common.SP, common.OUT, common.OUT_EXT)]
    ext = Path(common.EXT).parts
    if len(ext) > 2 and ext[1] == "Volumes":          # anything else on the external drive
        real.append(str(Path(*ext[:3])))
    drop = {"PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"}
    env = {k: v for k, v in src.items()
           if k not in drop and not k.startswith("SAGMB_")
           and (k == "PATH" or not any(r in v for r in real))}
    env.update(PYTHONPATH=str(dest / "src"), SAGMB_OUT=str(dest / ARC_OUT), SAGMB_OUT_EXT=str(dest / ARC_OUT_EXT),
               SAGMB_EXT=str(dest / NO_EXT), GIT_CEILING_DIRECTORIES=str(dest.parent),
               PYTHONDONTWRITEBYTECODE="1")
    env.setdefault("MPLBACKEND", "Agg")
    return common.thread_env(None, base=env)


_IMPORT_PROBE = ("import json, sagmb, sagmb.common as c; print(json.dumps(dict(package=sagmb.__file__, "
                 "REPO=str(c.REPO), OUT=str(c.OUT), OUT_EXT=str(c.OUT_EXT), EXT=str(c.EXT))))")


def import_check(dest: Path, env: dict) -> dict:
    """The copy imports its own ``sagmb`` and resolves every root inside the copy (the external root absent)."""
    r = subprocess.run([PY, "-c", _IMPORT_PROBE], cwd=dest, env=env, capture_output=True, text=True)
    if r.returncode or not r.stdout.strip():
        raise SystemExit(f"the copy's sagmb package does not import:\n{r.stderr[-2000:]}")
    got = json.loads(r.stdout.strip().splitlines()[-1])
    bad = {k: v for k, v in got.items() if not _inside(v, dest)}
    if bad:
        raise SystemExit(f"the copy resolves paths outside itself: {bad}")
    if Path(got["EXT"]).exists():
        raise SystemExit(f"the copy's external root {got['EXT']} exists")
    return got


def _python(args: list[str], dest: Path, env: dict, log: Path) -> int:
    """Run ``python <args>`` in the copy; output appended to ``log``.  The only call that runs pipeline code."""
    argv = [PY, *args]
    common.ensure_dir(Path(log).parent)
    with open(log, "a") as fh:
        fh.write(f"# {_now()} {' '.join(argv)} (cwd {dest})\n")
        fh.flush()
        rc = subprocess.run(argv, cwd=dest, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        fh.write(f"# {_now()} exit {rc}\n")
    return rc


def copy_run_args(only=None, skip=None, force_busy: bool = False, wait_busy: float | None = None,
                  trace: bool = False) -> list[str]:
    """Options passed on to the copy's ``reproduce_all --tables-only``."""
    args = (["--only", *only] if only else []) + (["--skip", *skip] if skip else [])
    if force_busy:
        args.append("--force-busy")
    if wait_busy:
        args += ["--wait-busy", f"{wait_busy:g}"]
    return args + (["--trace-inputs"] if trace else [])


def run_copy(dest: Path, env: dict, run_args: list[str] | None = None) -> int:
    log = result_dir() / "copy_run.out"
    log.unlink(missing_ok=True)
    return _python(["-m", "sagmb.reproduce_all", "--tables-only", *(run_args or [])], dest, env, log)


# =============================================================================================
# Table comparison
# =============================================================================================


def _diagnose(a: Path, b: Path, dest: Path) -> tuple[str, str, int | str, str]:
    """(status, differing columns, number of differing cells, note) of two CSVs with different bytes."""
    import pandas as pd
    try:
        x = pd.read_csv(a, dtype=str, keep_default_na=False)
        y = pd.read_csv(b, dtype=str, keep_default_na=False)
    except Exception as e:                      # noqa: BLE001 - any parse failure is a difference
        return "differs", "", "", f"not comparable as CSV: {type(e).__name__}"
    if list(x.columns) != list(y.columns) or x.shape != y.shape:
        return "differs", "", "", f"shape {x.shape} vs {y.shape}" + (
            ", columns differ" if list(x.columns) != list(y.columns) else "")
    ne = x.ne(y)
    cols = [c for c in x.columns if ne[c].any()]
    note = ""
    if any(str(dest) in v for c in cols for v in y.loc[ne[c], c]):
        note = "contains the copy's absolute path (path assumption)"
    status = "timing_columns_only" if cols and not note and all(TIMING_COL.search(c) for c in cols) else "differs"
    return status, ";".join(cols), int(ne.values.sum()), note


def compare_tables(dest: Path, ref: Path, regenerated: set[str] | None = None) -> list[dict]:
    """One row per table of ``ref`` (the working tree at copy time) or of the copy's table directory."""
    dest = Path(dest)
    tdir = dest / Path(common.TABLES).relative_to(common.REPO)
    a = {p.name: p for p in _glob(ref, "*.csv")}
    b = {p.name: p for p in _glob(tdir, "*.csv")}
    rows = []
    for name in sorted(set(a) | set(b)):
        stem = name[:-4]
        r = dict(table=stem, status="", regenerated=stem in (regenerated or set()),
                 sha256_repo=common.sha256_file(a[name]) if name in a else "",
                 sha256_copy=common.sha256_file(b[name]) if name in b else "",
                 differing_columns="", n_differing_cells="", note="")
        if stem in RUN_SPECIFIC_TABLES:
            r["status"], r["note"] = "excluded_run_specific", RUN_SPECIFIC_TABLES[stem]
        elif name not in b:
            r["status"] = "missing_in_copy"
        elif name not in a:
            r["status"] = "only_in_copy"
        elif r["sha256_repo"] == r["sha256_copy"]:
            r["status"] = "identical"
        else:
            la, lb = a[name].read_text().splitlines(), b[name].read_text().splitlines()
            if stem in ROW_SET_TABLES and la[:1] == lb[:1] and sorted(la[1:]) == sorted(lb[1:]):
                r["status"] = "same_rows_reordered"
            else:
                r["status"], r["differing_columns"], r["n_differing_cells"], r["note"] = _diagnose(
                    a[name], b[name], dest)
        rows.append(r)
    return rows


def _input_lines(path: Path):
    """(kind, path) of an input list: plain paths are reads; ``R|W|L <tab> pid <tab> path`` trace lines."""
    for ln in Path(path).read_text(errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = ln.split("\t", 2)
        if len(parts) == 3 and parts[0] in ("R", "W", "L"):
            yield parts[0], parts[2]
        else:
            yield "R", s


def _log_lists(run_dir: Path) -> tuple[list[Path], str]:
    run_dir = Path(run_dir)
    if run_dir.is_file():
        return [run_dir], "list"
    if (run_dir / "inputs.txt").is_file():
        return [run_dir / "inputs.txt"], "list"
    if (run_dir / "trace").is_dir():
        return _glob(run_dir / "trace", "*.txt"), "trace"
    raise SystemExit(f"{run_dir}: no inputs.txt and no trace/ directory")


def _is_environment(p: str) -> bool:
    return bool(ENV_PATH.search(p)) or any(_inside(p, r) for r in {sys.prefix, sys.base_prefix, sys.exec_prefix})


def reads_outside(dest: Path) -> dict:
    """Files the copy's run read outside the copy (from its traced run logs, if any), split into data files (a
    fresh clone does not have them) and Python environment / library-cache files."""
    dest = Path(dest)
    logs = dest / ARC_OUT / "pipeline" / "logs"
    lists = _glob(logs, "*/inputs.txt") + _glob(logs, "*/trace/*.txt") if logs.is_dir() else []
    out: dict = {"traced": bool(lists), "data": [], "environment": 0}
    seen = set()
    for f in lists:
        for kind, p in _input_lines(f):
            if kind != "R" or p in seen or not os.path.isabs(p) or _inside(p, dest) or not Path(p).is_file():
                continue
            seen.add(p)
            if _is_environment(p):
                out["environment"] += 1
            else:
                out["data"].append(p)
    return out


# =============================================================================================
# Summary table (one row per check)
# =============================================================================================


def summary_row(check: str, statuses: list[str], copy_run_exit, marker: dict, extra_fail: bool = False) -> dict:
    c = Counter(statuses)
    n_excl = c["excluded_run_specific"]
    n_diff, n_miss, n_only = c["differs"], c["missing_in_copy"], c["only_in_copy"]
    ok = copy_run_exit == 0 and n_diff == n_miss == n_only == 0 and not extra_fail
    arc = marker.get("archive") or {}
    return dict(check=check, date=dt.date.today().isoformat(), git_head=marker.get("git_head", ""),
                worktree_dirty=marker.get("worktree_dirty", ""), dirty_sha256=marker.get("dirty_sha256", ""),
                n_files=len(statuses) - n_excl,
                n_identical=c["identical"] + c["same_rows_reordered"] + c["provenance_only"],
                n_timing_only=c["timing_columns_only"] + c["timing_only"], n_different=n_diff, n_missing=n_miss,
                n_only_in_copy=n_only, n_excluded=n_excl,
                copy_run_exit="" if copy_run_exit is None else copy_run_exit,
                archive_sha256=arc.get("sha256", ""), result="pass" if ok else "fail")


def _write_csv(rows: list[dict], columns: list[str], path: Path) -> None:
    common.ensure_dir(Path(path).parent)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(buf.getvalue())
    os.replace(tmp, path)


def write_summary_row(row: dict, path: Path | None = None, drop: tuple[str, ...] = ()) -> Path:
    """Replace the row of ``row['check']`` (and drop the rows of ``drop``) in ``pipeline_release_check.csv``."""
    path = Path(path or summary_table())
    old = []
    if path.is_file():
        with open(path, newline="") as fh:
            old = list(csv.DictReader(fh))
    gone = set(drop) | {row["check"]}
    rows = [r for r in old if r.get("check") not in gone] + [row]
    rows.sort(key=lambda r: CHECKS.index(r["check"]) if r["check"] in CHECKS else len(CHECKS))
    _write_csv(rows, SUMMARY_COLUMNS, path)
    return path


@contextmanager
def _exclusive(d: Path):
    common.ensure_dir(d)
    fh = open(Path(d) / ".release_check.lock", "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise SystemExit(f"another release check holds {d}/.release_check.lock")
    try:
        yield
    finally:
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()


def finish_table_check(dest: Path, marker: dict, new_copy: bool = False) -> int:
    """Compare the copy's tables, write compare.csv, summary.json and the ``tables`` summary row (for a
    ``new_copy``, an earlier paper-asset check, made on another copy, is dropped as stale)."""
    dest = Path(dest)
    ref = dest / REFERENCE
    rows = compare_tables(dest, ref, set(marker.get("tables_moved_aside") or []))
    _write_csv(rows, COMPARE_COLUMNS, result_dir() / "compare.csv")
    outside = reads_outside(dest)
    changed = sorted(p.stem for p in _glob(common.TABLES, "*.csv") if p.stem not in RUN_SPECIFIC_TABLES and (
        not (ref / p.name).is_file() or common.sha256_file(p) != common.sha256_file(ref / p.name)))
    statuses = [r["status"] for r in rows]
    rc = marker.get("copy_run_exit")
    summary = dict(dest=str(dest), finished=_now(), copy=marker, counts=dict(Counter(statuses)),
                   failing=[r["table"] for r in rows if r["status"] in FAIL_STATUSES],
                   timing_columns_only=[f"{r['table']} ({r['differing_columns']})" for r in rows
                                        if r["status"] == "timing_columns_only"],
                   reads_outside_copy=outside, changed_in_working_tree_since_copy=changed,
                   load1=os.getloadavg()[0])
    common.write_json(summary, result_dir() / "summary.json")
    row = summary_row("tables", statuses, rc, marker, extra_fail=bool(outside["data"]))
    if new_copy:
        (result_dir() / "summary_paper_assets.json").unlink(missing_ok=True)
    write_summary_row(row, drop=("paper_assets",) if new_copy else ())
    print(json.dumps({k: summary[k] for k in ("counts", "failing", "timing_columns_only")}, indent=2))
    if outside["data"]:
        print(f"data files read outside the copy: {outside['data'][:10]}")
    if changed:
        print(f"working-tree tables changed since the copy was made (not compared): {changed}")
    print(f"tables: {row['result']} (copy run exit {rc}) -> {result_dir() / 'compare.csv'}, {summary_table()}")
    return 0 if row["result"] == "pass" else 1


def table_check(dest: Path, archive: Path | None = None, run_args: list[str] | None = None,
                keep_tables: bool = False, with_inputs: bool = False) -> int:
    marker = make_copy(dest, archive, keep_tables, with_inputs)
    dest = check_destination(dest, must_be_empty=False)
    arc = marker["archive"]
    print(f"copy: {marker['n_repo_files']} repository files"
          + (f" + {arc['n_members']} archive members ({marker['n_archive_verified']} verified)" if arc else "")
          + f" in {dest}; {len(marker['tables_moved_aside'])} tables moved aside", flush=True)
    env = clean_env(dest)
    marker["import_check"] = import_check(dest, env)
    marker["copy_run_args"] = list(run_args or [])
    marker["copy_run_exit"] = run_copy(dest, env, run_args)
    common.write_json(marker, dest / MARKER)
    return finish_table_check(dest, marker, new_copy=True)


# =============================================================================================
# Paper assets in the copy (--paper-assets)
# =============================================================================================


def _norm_lines(text: str) -> list[str]:
    return [_TS.sub("<TS>", ln) if _PROV.search(ln) else ln for ln in text.splitlines()]


def compare_asset(a: Path, b: Path) -> tuple[str, str]:
    """Status of a regenerated asset ``b`` against the committed ``a``: identical, provenance_only (time stamps in
    provenance lines), timing_only (only ``\\nPipe*`` run-time macros), differs or missing_in_copy."""
    if not b.is_file():
        return "missing_in_copy", ""
    if a.read_bytes() == b.read_bytes():
        return "identical", ""
    la, lb = _norm_lines(a.read_text(errors="replace")), _norm_lines(b.read_text(errors="replace"))
    if la == lb:
        return "provenance_only", ""
    diff = [(x, y) for x, y in zip(la, lb) if x != y]
    if len(la) == len(lb) and all(_TIMING_MACRO.match(x) and _TIMING_MACRO.match(y) for x, y in diff):
        return "timing_only", "; ".join(f"{x} -> {y}" for x, y in diff[:5])
    detail = "; ".join(f"{x[:100]!r} -> {y[:100]!r}" for x, y in diff[:3])
    return "differs", detail or f"{len(la)} vs {len(lb)} lines"


def asset_files(root: Path) -> list[str]:
    root = Path(root)
    return sorted({p.relative_to(root).as_posix() for g in ASSET_GLOBS for p in _glob(root, g) if p.is_file()})


def sync_sources(dest: Path) -> int:
    """Refresh the copy's code and paper sources from the working tree (the release files), keeping the copy's
    own regenerated tables; a kept table the copy lacks is added."""
    repo, dest = Path(common.REPO), Path(dest)
    trel = Path(common.TABLES).relative_to(repo).as_posix() + "/"
    n = 0
    for f in release_files(repo):
        if f.startswith(trel) and not (Path(f).stem in KEEP_TABLES and not (dest / f).exists()):
            continue
        (dest / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / f, dest / f)
        n += 1
    return n


def paper_assets_check(dest: Path, steps=PAPER_ASSET_STEPS) -> int:
    dest = check_destination(dest, must_be_empty=False)
    marker = read_marker(dest)
    if not _module_in(release_files(), "make_paper_assets"):
        raise SystemExit("src/sagmb/make_paper_assets.py is not part of the release")
    n_sync = sync_sources(dest)
    paper = dest / Path(common.PAPER).relative_to(common.REPO)
    aside = dest / ASSETS_ASIDE
    if aside.exists():
        shutil.rmtree(aside)
    aside.mkdir(parents=True)
    for rel in asset_files(paper):
        (aside / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(paper / rel), aside / rel)
    (paper / "tables").mkdir(parents=True, exist_ok=True)
    env = clean_env(dest)
    import_check(dest, env)
    log = result_dir() / "copy_paper_assets_run.out"
    log.unlink(missing_ok=True)
    rc = 0
    for step in steps:
        rc = _python(["-m", "sagmb.make_paper_assets", step], dest, env, log)
        if rc:
            break
    want, have = asset_files(aside), asset_files(paper)
    rows = []
    for rel in sorted(set(want) | set(have)):
        a, b = aside / rel, paper / rel
        st, det = compare_asset(a, b) if rel in want else ("only_in_copy", "")
        rows.append(dict(asset=rel, status=st, sha256_repo=common.sha256_file(a) if a.is_file() else "",
                         sha256_copy=common.sha256_file(b) if b.is_file() else "", detail=det))
    _write_csv(rows, ASSET_COLUMNS, result_dir() / "paper_assets_compare.csv")
    statuses = [r["status"] for r in rows]
    summary = dict(dest=str(dest), finished=_now(), steps=list(steps), n_sources_synced=n_sync, copy_run_exit=rc,
                   counts=dict(Counter(statuses)), failing=[r["asset"] for r in rows if r["status"] in FAIL_STATUSES])
    common.write_json(summary, result_dir() / "summary_paper_assets.json")
    row = summary_row("paper_assets", statuses, rc, marker)
    write_summary_row(row)
    print(json.dumps({k: summary[k] for k in ("copy_run_exit", "counts", "failing")}, indent=2))
    print(f"paper assets: {row['result']} -> {result_dir() / 'paper_assets_compare.csv'}, {summary_table()}")
    return 0 if row["result"] == "pass" else 1


# =============================================================================================
# Supporting archive (--release-archive)
# =============================================================================================


def _resolve_listed(p: str) -> Path:
    if os.path.isabs(p):
        return Path(p)
    for pre, root in ((ARC_OUT, common.OUT), (ARC_OUT_EXT, common.OUT_EXT)):
        if p == pre or p.startswith(pre + "/"):
            return Path(root) / p[len(pre):].lstrip("/")
    return Path(common.REPO) / p


def run_inputs(source: Path) -> tuple[list[Path], str]:
    """Files a run read before writing them (first-read order) and the kind of list they came from."""
    lists, how = _log_lists(source)
    written, needed = set(), {}
    for f in lists:
        for kind, p in _input_lines(f):
            q = os.path.abspath(_resolve_listed(p))
            if kind == "W":
                written.add(q)
            elif kind == "R" and q not in written:
                needed.setdefault(q, f.name)
    return [Path(q) for q in needed], how


def _rel_to(p: Path, root) -> str | None:
    """``p`` relative to ``root`` (without resolving links in ``p`` first, then resolved), or None."""
    for a in dict.fromkeys((os.path.abspath(p), os.path.realpath(p))):
        for r in dict.fromkeys((os.path.abspath(root), os.path.realpath(root))):
            if a.startswith(r.rstrip(os.sep) + os.sep):
                return Path(a).relative_to(r).as_posix()
    return None


def classify(p: Path, release: set[str]) -> tuple[str, str]:
    """(kind, archive name) of an input file: archive, own_output, in_repo, fetched_input, repo_untracked,
    environment or outside."""
    for pre, root in ((ARC_OUT, common.OUT), (ARC_OUT_EXT, common.OUT_EXT)):
        rel = _rel_to(p, root)
        if rel is not None:
            if pre == ARC_OUT and rel.split("/")[0] == "release_check":
                return "own_output", ""
            return "archive", f"{pre}/{rel}"
    rel = _rel_to(p, common.REPO)
    if rel is not None:
        if rel in release:
            return "in_repo", rel
        if _rel_to(p, common.INPUTS) is not None:
            return "fetched_input", rel
        return "repo_untracked", rel
    return ("environment" if _is_environment(str(p)) else "outside"), ""


class _HashingReader:
    """File reader that hashes what tarfile copies, so the member list matches the archived bytes."""

    def __init__(self, fh):
        self.fh, self.h = fh, hashlib.sha256()

    def read(self, n: int = -1) -> bytes:
        b = self.fh.read(n)
        self.h.update(b)
        return b


def _norm_info(ti: tarfile.TarInfo) -> tarfile.TarInfo:
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    ti.mtime = int(ti.mtime)
    ti.mode = 0o644
    return ti


def build_release_archive(source: Path, extra: list[str] | None = None, out_dir: Path | None = None) -> dict:
    """Write the supporting archive, its sidecar, member list, README and JSON record into ``out_dir``."""
    out_dir = Path(out_dir or release_dir())
    needed, how = run_inputs(source)
    paths = list(needed)
    for e in extra or []:
        q = _resolve_listed(e)
        paths += sorted(Path(q.anchor).glob(str(q.relative_to(q.anchor)))) if any(c in e for c in "*?[") else [q]
    release = set(release_files())
    members: dict[str, Path] = {}
    report: dict[str, list[str]] = {k: [] for k in ("missing", "in_repo", "fetched_input", "repo_untracked",
                                                    "environment", "outside", "own_output")}
    for q in paths:
        for f in (sorted(x for x in q.rglob("*") if x.is_file()) if q.is_dir() else [q]):
            if is_junk(f.name) or f.name.endswith(JUNK_SUFFIXES):
                continue
            if not f.is_file():
                report["missing"].append(str(f))
                continue
            kind, name = classify(f, release)
            if kind == "archive":
                members.setdefault(name, f)
            elif str(f) not in report[kind]:
                report[kind].append(str(f))
    if report["missing"]:
        raise SystemExit(f"{len(report['missing'])} listed inputs no longer exist (the archive would be "
                         f"incomplete), e.g. {report['missing'][:3]}")
    names = sorted(members)
    size = sum(members[n].stat().st_size for n in names)
    common.ensure_dir(out_dir)
    common.check_free_space(out_dir, 1.05 * size / 2**30 + 0.5)
    archive = out_dir / ARCHIVE_NAME
    tmp = out_dir / (ARCHIVE_NAME + ".tmp")
    lines = []
    with open(tmp, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT, dereference=True) as tf:
        for n in names:
            ti = _norm_info(tf.gettarinfo(str(members[n]), arcname=n))
            with open(members[n], "rb") as fh:
                r = _HashingReader(fh)
                tf.addfile(ti, r)
            lines.append(f"{r.h.hexdigest()}  {n}")
        listing = ("\n".join(lines) + "\n" if lines else "").encode()
        ti = tarfile.TarInfo(ARC_LIST)
        ti.size, ti.mode = len(listing), 0o644
        ti.mtime = max((int(members[n].stat().st_mtime) for n in names), default=0)
        tf.addfile(ti, io.BytesIO(listing))
    os.replace(tmp, archive)
    sha = common.sha256_file(archive)
    (out_dir / (ARCHIVE_NAME + ".sha256")).write_text(f"{sha}  {ARCHIVE_NAME}\n")
    (out_dir / ARCHIVE_NAME.replace(".tar.gz", ".files.sha256")).write_bytes(listing)
    by_dir: dict[str, list[int]] = {}
    for n in names:
        k = "/".join(n.split("/")[:3])
        by_dir.setdefault(k, [0, 0])
        by_dir[k][0] += 1
        by_dir[k][1] += members[n].stat().st_size
    info = dict(created=_now(), source=str(source), list_kind=how, n_listed=len(needed),
                extra_patterns=list(extra or []), n_files=len(names), bytes_uncompressed=size,
                bytes_archive=archive.stat().st_size, sha256=sha, git_head=common.git_head(), by_dir=by_dir,
                not_archived={k: v for k, v in report.items() if k != "missing"})
    common.write_json(info, out_dir / ARCHIVE_NAME.replace(".tar.gz", ".json"))
    write_archive_readme(info, out_dir)
    return info


def write_archive_readme(info: dict, out_dir: Path) -> Path:
    mib = 2**20
    na = info["not_archived"]
    rows = "\n".join(f"| `{k}/` | {v[0]:,} | {v[1] / mib:,.1f} |" for k, v in sorted(info["by_dir"].items()))
    outside = "\n".join(f"- `{p}`" for p in na["outside"] + na["repo_untracked"]) or "- none"
    fetch = (f"\n- {len(na['fetched_input'])} reference inputs under `data/sagmb/inputs/` are not archived; they "
             "are fetched by `PYTHONPATH=src python -m sagmb.data.inputs fetch` (SHA-256 in "
             "`data/sagmb/inputs/inputs_manifest.json`).") if na["fetched_input"] else ""
    txt = f"""# Supporting outputs of the SAGMB analysis (tables-only reproduction)

`{ARCHIVE_NAME}` holds the stored outputs that `python -m sagmb.reproduce_all --tables-only` reads and that the
repository does not contain: the pipeline writes its outputs outside the repository (`SAGMB_OUT`, internal disk;
`SAGMB_OUT_EXT`, external drive). With it, every table in `data/sagmb/tables/` is regenerated from a fresh clone
without the Tabula Sapiens files.

- Archive: `{ARCHIVE_NAME}`, {info['n_files']:,} files, {info['bytes_uncompressed'] / mib:,.1f} MiB extracted,
  {info['bytes_archive'] / mib:,.1f} MiB compressed; SHA-256 in `{ARCHIVE_NAME}.sha256`.
- Member list with the SHA-256 of every file: `{ARCHIVE_NAME.replace('.tar.gz', '.files.sha256')}` (inside the
  archive as `{ARC_LIST}`).
- Members: every file under `SAGMB_OUT` / `SAGMB_OUT_EXT` in the input list of the run ({info['list_kind']},
  {info['n_listed']:,} listed paths) plus the patterns {', '.join(f'`{e}`' for e in info['extra_patterns']) or 'none'};
  members are named `{ARC_OUT}/...` and `{ARC_OUT_EXT}/...`. Repository files are in the clone.{fetch}
- Read by the run but neither in the repository nor in the archive (a fresh clone does not have them):
{outside}

## Use

```bash
cd beyond-pairwise                                              # root of a clone (branch sagmb)
(cd <download dir> && shasum -a 256 -c {ARCHIVE_NAME}.sha256)
tar -xzf <download dir>/{ARCHIVE_NAME}                          # creates {ARC_OUT}/ and {ARC_OUT_EXT}/
shasum -a 256 -c {ARC_LIST}
export SAGMB_OUT="$PWD/{ARC_OUT}" SAGMB_OUT_EXT="$PWD/{ARC_OUT_EXT}" \\
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PYTHONPATH=src python -m sagmb.reproduce_all --tables-only
```

`PYTHONPATH=src python -m sagmb.release_check --dest <empty dir> --archive <download dir>/{ARCHIVE_NAME}` runs
the same check on a copy of a working tree.

## Contents by directory

| directory | files | MiB (extracted) |
|---|---:|---:|
{rows}
"""
    p = Path(out_dir) / "README_supporting_outputs.md"
    p.write_text(txt)
    return p


# =============================================================================================
# CLI
# =============================================================================================


def dry_run(dest: Path, archive: Path | None, run_args: list[str]) -> int:
    dest = check_destination(dest)
    files = release_files()
    print(f"would copy {len(files)} files ({sum((Path(common.REPO) / f).stat().st_size for f in files) / 2**20:.1f} "
          f"MiB) from {common.REPO} to {dest}")
    print(f"reproduce_all in the release: {_module_in(files, 'reproduce_all')}; make_paper_assets: "
          f"{_module_in(files, 'make_paper_assets')}")
    if archive is not None:
        arc = verify_archive(archive)
        print(f"archive {arc['path']}: sha256 {arc['sha256']}, {arc['n_members']} members, "
              f"{arc['bytes'] / 2**20:.1f} MiB")
    tables = sorted(p.stem for p in _glob(common.TABLES, "*.csv"))
    print(f"tables: {len(tables)}; kept in the copy: {sorted(set(tables) & KEEP_TABLES)}; not compared: "
          f"{sorted(set(tables) & set(RUN_SPECIFIC_TABLES))}")
    args = ["-m", "sagmb.reproduce_all", "--tables-only", *run_args]
    env = clean_env(dest)
    print(f"would run: {PY} {' '.join(args)} (cwd {dest})")
    print("environment: " + " ".join(f"{k}={env[k]}" for k in ("PYTHONPATH", "SAGMB_OUT", "SAGMB_OUT_EXT",
                                                                 "SAGMB_EXT", "OMP_NUM_THREADS")))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sagmb.release_check", description=__doc__.split("\n")[0])
    ap.add_argument("--dest", type=Path, help="release copy: an empty directory outside biodyn-work")
    ap.add_argument("--archive", type=Path, help="supporting archive (tar.gz with a .sha256 sidecar) to extract")
    ap.add_argument("--only", nargs="+", metavar="STAGE", help="passed to the copy's reproduce_all --only")
    ap.add_argument("--skip", nargs="+", metavar="STAGE", default=[], help="passed to reproduce_all --skip")
    ap.add_argument("--force-busy", action="store_true", help="passed to reproduce_all (skip its load guard)")
    ap.add_argument("--wait-busy", type=float, metavar="MIN", help="passed to reproduce_all (wait for the machine)")
    ap.add_argument("--trace-inputs", action="store_true", help="pass --trace-inputs to the copy's run")
    ap.add_argument("--keep-tables", action="store_true",
                    help="leave the committed tables in the copy (default: move them aside, so each must be rewritten)")
    ap.add_argument("--with-inputs", action="store_true",
                    help="also copy the gitignored reference inputs of data/sagmb/inputs (as a fetch would)")
    ap.add_argument("--dry-run", action="store_true", help="show what would be copied and run; write nothing")
    ap.add_argument("--compare-only", action="store_true", help="only compare the tables of an existing copy")
    ap.add_argument("--paper-assets", action="store_true",
                    help="on an existing copy: regenerate numbers.tex and the LaTeX tables there and compare them")
    ap.add_argument("--asset-steps", nargs="+", default=list(PAPER_ASSET_STEPS),
                    help="make_paper_assets subcommands for --paper-assets, run in this order")
    ap.add_argument("--release-archive", type=Path, metavar="RUN_LOG_DIR",
                    help="build the supporting archive from RUN_LOG_DIR/inputs.txt or RUN_LOG_DIR/trace/*.txt "
                         "(or from an input-list file)")
    ap.add_argument("--archive-extra", nargs="*", default=[],
                    help="extra paths or globs for --release-archive (absolute, or outputs/sagmb/..., "
                         "outputs_ext/sagmb/...)")
    a = ap.parse_args(argv)
    if a.release_archive is not None:
        with _exclusive(release_dir()):
            info = build_release_archive(a.release_archive, a.archive_extra)
        na = info["not_archived"]
        print(f"{release_dir() / ARCHIVE_NAME}: {info['n_files']} files, {info['bytes_uncompressed'] / 2**20:.1f} "
              f"MiB extracted, {info['bytes_archive'] / 2**20:.1f} MiB archive, sha256 {info['sha256']}")
        print("not archived: " + ", ".join(f"{k} {len(v)}" for k, v in na.items()))
        for p in (na["outside"] + na["repo_untracked"])[:20]:
            print(f"    read but not in a fresh clone: {p}")
        return 1 if (na["outside"] or na["repo_untracked"]) else 0
    if a.dest is None:
        ap.error("--dest is required (or --release-archive)")
    if sum(map(bool, (a.dry_run, a.compare_only, a.paper_assets))) > 1:
        ap.error("--dry-run, --compare-only and --paper-assets exclude each other")
    run_args = copy_run_args(a.only, a.skip, a.force_busy, a.wait_busy, a.trace_inputs)
    if a.dry_run:
        return dry_run(a.dest, a.archive, run_args)
    with _exclusive(result_dir()):
        if a.paper_assets:
            return paper_assets_check(a.dest, a.asset_steps)
        if a.compare_only:
            dest = check_destination(a.dest, must_be_empty=False)
            return finish_table_check(dest, read_marker(dest))
        return table_check(a.dest, a.archive, run_args, a.keep_tables, a.with_inputs)


if __name__ == "__main__":
    sys.exit(main())
