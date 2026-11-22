"""Dated decision log and freeze points of the SAGMB analysis.

The log ``data/sagmb/tables/analysis_decisions.csv`` has one row per decision,
with columns ``module, id, date, status, item, note``:

* ``prespecified``: fixed before any statistic of the stage it governs was seen;
  a row ``pre.<section>.<key>`` exists for every top-level key of every
  PRESPECIFIED section;
* ``author_decision``: decided by the author at a gate (G0-G4);
* ``module_design``: an implementation choice that does not depend on results;
* ``sensitivity``: an analysis reported alongside a primary one;
* ``pre_freeze_look``: a look at application data before the freeze that
  covers it, disclosed in the supplement;
* ``post_hoc``: a change made after results of the stage were seen;
* ``superseded``: kept for the record, no longer in force.

Each module owns its rows; ``write_module_rows`` replaces them in place, so
rerunning a module's writer is idempotent.  Once a freeze is written, the
``pre.<section>.<key>`` rows of the sections it covers are locked: their item
and date can no longer change and they cannot be removed (a change is recorded
by marking the row ``superseded`` and adding a ``post_hoc`` row).
``write_freeze`` records the hash of the PRESPECIFIED sections covered by a
freeze level (see ``common.FREEZE_SECTIONS``); ``common.freeze_guard`` makes the
stages after it refuse to run if they changed.

Rows that name people, other manuscripts or private paths go to the private log
``common.PRIVATE_DECISION_LOG`` outside the repository (``private_rows()`` of a
row module); the public log only refers to them neutrally.

    python -m sagmb.decisions write s0        # (re)write the rows of module s0
    python -m sagmb.decisions validate        # schema, statuses, dates, coverage of written freezes
    python -m sagmb.decisions coverage F1     # PRESPECIFIED keys without a row
    python -m sagmb.decisions freeze F1 --note "..."
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import importlib
import io
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from . import common

COLUMNS = ["module", "id", "date", "status", "item", "note"]
STATUSES = {"prespecified", "author_decision", "module_design", "sensitivity", "pre_freeze_look", "post_hoc",
            "superseded"}
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# modules whose rows live in sagmb.decisions_<module>
ROW_MODULES = ("s0", "s1", "g1", "f1", "inputs", "extract", "marginals", "leadlag", "paper_assets", "pipeline",
               "after_f1")


def _log_path(path: Path | None) -> Path:
    return Path(path) if path is not None else common.DECISION_LOG


@contextmanager
def _locked(path: Path):
    common.ensure_dir(path.parent)
    lock = path.with_suffix(path.suffix + ".lock")
    with open(lock, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def read_log(path: Path | None = None) -> pd.DataFrame:
    p = _log_path(path)
    if not p.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(p, dtype=str, keep_default_na=False)[COLUMNS]


def validate(df: pd.DataFrame) -> list[str]:
    """Problems with the log (empty list if none)."""
    errs = []
    if list(df.columns) != COLUMNS:
        errs.append(f"columns {list(df.columns)} != {COLUMNS}")
        return errs
    dup = df[df.duplicated(["module", "id"], keep=False)]
    for _, r in dup.iterrows():
        errs.append(f"duplicate (module, id) = ({r['module']}, {r['id']})")
    dup_id = df[df.duplicated("id", keep=False)]
    for i in sorted(set(dup_id["id"])):
        errs.append(f"id {i!r} used by more than one module")
    for _, r in df.iterrows():
        if r["status"] not in STATUSES:
            errs.append(f"{r['id']}: unknown status {r['status']!r}")
        if not _DATE.match(str(r["date"])):
            errs.append(f"{r['id']}: date {r['date']!r} is not YYYY-MM-DD")
        if not str(r["item"]).strip():
            errs.append(f"{r['id']}: empty item")
        if str(r["id"]).startswith("pre.") and r["status"] not in ("prespecified", "superseded"):
            errs.append(f"{r['id']}: pre.* rows must be prespecified (or superseded)")
    return errs


def _write(df: pd.DataFrame, path: Path) -> None:
    errs = validate(df)
    if errs:
        raise ValueError("decision log invalid:\n  " + "\n  ".join(errs))
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(buf.getvalue())
    os.replace(tmp, path)


def _frozen_sections() -> dict[str, str]:
    """Section -> date of the earliest written freeze that covers it."""
    out: dict[str, str] = {}
    for level, e in sorted(common.read_freeze().items(), key=lambda kv: kv[1]["date"]):
        for s in e.get("sections", common.FREEZE_SECTIONS.get(level, ())):
            out.setdefault(s, e["date"])
    return out


def _check_frozen_rows(old: pd.DataFrame, new: pd.DataFrame) -> None:
    """Refuse to change or drop a pre.* row of a section covered by a written freeze."""
    frozen = _frozen_sections()
    if not frozen:
        return
    by_id = new.set_index("id")
    for _, r in old.iterrows():
        rid = str(r["id"])
        parts = rid.split(".")
        if not (rid.startswith("pre.") and len(parts) >= 3 and r["status"] in ("prespecified", "superseded")):
            continue
        fdate = frozen.get(parts[1])
        if fdate is None or str(r["date"]) > fdate:
            continue
        if rid not in by_id.index:
            raise ValueError(f"{rid} is covered by a freeze written on {fdate} and cannot be removed")
        n = by_id.loc[rid]
        if (str(n["item"]), str(n["date"])) != (str(r["item"]), str(r["date"])):
            raise ValueError(f"{rid} is covered by a freeze written on {fdate}: its item and date cannot change; "
                             "mark it superseded and add a post_hoc row instead")
        if n["status"] not in ("prespecified", "superseded"):
            raise ValueError(f"{rid}: a frozen pre.* row can only become superseded")


def write_module_rows(module: str, rows: list[dict], path: Path | None = None) -> pd.DataFrame:
    """Replace the rows of ``module`` by ``rows`` (each a dict with id, date, status, item, note).

    The module's rows keep the position of its first existing row, so rewriting
    a module never reorders the log.
    """
    p = _log_path(path)
    new = pd.DataFrame([{"module": module, **{k: str(r.get(k, "")) for k in COLUMNS if k != "module"}}
                        for r in rows], columns=COLUMNS)
    with _locked(p):
        old = read_log(p)
        mine = old["module"] == module
        _check_frozen_rows(old[mine], new)
        if mine.any():
            first = int(mine.to_numpy().nonzero()[0][0])
            before = old.iloc[:first][~mine.iloc[:first]]
            after = old.iloc[first:][~mine.iloc[first:]]
            df = pd.concat([before, new, after], ignore_index=True)
        else:
            df = pd.concat([old, new], ignore_index=True)
        _write(df, p)
    return df


def has_row(row_id: str, status: str | None = None, path: Path | None = None) -> bool:
    df = read_log(path)
    m = df["id"] == row_id
    if status is not None:
        m &= df["status"] == status
    return bool(m.any())


# ----------------------------------------------------------------------------
# PRESPECIFIED coverage and freezes
# ----------------------------------------------------------------------------


def prespecified_key_ids(sections=None) -> list[str]:
    """``pre.<section>.<key>`` for every top-level key of the selected PRESPECIFIED sections."""
    secs = sections if sections is not None else [s for s in common.PRESPECIFIED if s != "pending_f1"]
    return [f"pre.{s}.{k}" for s in secs for k in common.PRESPECIFIED[s]]


def coverage(level: str | None = None, path: Path | None = None, on_or_before: str | None = None) -> list[str]:
    """PRESPECIFIED key ids that have no prespecified row (dated on or before ``on_or_before`` if given)."""
    secs = common.FREEZE_SECTIONS[level] if level else None
    df = read_log(path)
    df = df[df["status"] == "prespecified"]
    if on_or_before is not None:
        df = df[df["date"] <= on_or_before]
    have = set(df["id"])
    return [k for k in prespecified_key_ids(secs) if k not in have]


def write_freeze(level: str, note: str, path: Path | None = None, freeze_file: Path | None = None,
                 today: str | None = None, supersede: str | None = None) -> dict:
    """Record freeze ``level``: the hash of its PRESPECIFIED sections, the date and the git head."""
    if level not in common.FREEZE_SECTIONS:
        raise ValueError(f"unknown freeze level {level!r}")
    secs = common.FREEZE_SECTIONS[level]
    if common.PRESPECIFIED["pending_f1"]:
        raise ValueError(f"cannot write {level}: sections still pending "
                         f"{common.PRESPECIFIED['pending_f1']} (PRESPECIFIED['pending_f1'])")
    empty = [s for s in secs if not common.PRESPECIFIED[s]]
    if empty:
        raise ValueError(f"cannot write {level}: empty PRESPECIFIED sections {empty}")
    if level == "F2":
        try:
            common.freeze_guard("F1")
        except common.FreezeError as e:
            raise ValueError(f"cannot write F2 before a matching F1: {e}") from e
    today = today or dt.date.today().isoformat()
    missing = coverage(level, path, on_or_before=today)
    if missing:
        raise ValueError(f"cannot write {level}: no prespecified row for {missing[:10]}"
                         + (" ..." if len(missing) > 10 else ""))
    ff = Path(freeze_file) if freeze_file is not None else common.FREEZE_FILE
    fr = __import__("json").loads(ff.read_text()) if ff.exists() else {}
    if level in fr and supersede is None:
        raise ValueError(f"{level} already written on {fr[level]['date']}; pass supersede=<post_hoc row id>")
    if supersede is not None and not has_row(supersede, status="post_hoc", path=path):
        raise ValueError(f"supersede={supersede!r}: no post_hoc row with that id")
    entry = {"hash": common.prespecified_hash(secs), "sections": list(secs), "date": today,
             "git_head": common.git_head(), "note": note}
    if supersede is not None:
        entry["supersedes"] = fr.get(level)
        entry["post_hoc_row"] = supersede
    fr[level] = entry
    common.write_json(fr, ff)
    return entry


def write_rows(module: str, path: Path | None = None, private_path: Path | None = None) -> pd.DataFrame:
    """Write the public rows of ``module`` and, if the module has any, its private rows.

    Private rows go to ``common.PRIVATE_DECISION_LOG`` (outside the repository)
    and are skipped when that directory does not exist, e.g. in a fresh clone.
    """
    mod = importlib.import_module(f"sagmb.decisions_{module}")
    df = write_module_rows(module, mod.rows(), path)
    if hasattr(mod, "private_rows"):
        pp = Path(private_path) if private_path is not None else common.PRIVATE_DECISION_LOG
        if pp.parent.exists():
            write_module_rows(module, mod.private_rows(), pp)
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sagmb.decisions")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="(re)write the rows of one module, or of all row modules")
    w.add_argument("module", choices=ROW_MODULES + ("all",))
    sub.add_parser("validate")
    c = sub.add_parser("coverage")
    c.add_argument("level", nargs="?", choices=sorted(common.FREEZE_SECTIONS))
    f = sub.add_parser("freeze")
    f.add_argument("level", choices=sorted(common.FREEZE_SECTIONS))
    f.add_argument("--note", required=True)
    f.add_argument("--supersede", help="id of the post_hoc row that justifies rewriting the freeze")
    a = ap.parse_args(argv)
    if a.cmd == "write":
        for m in (ROW_MODULES if a.module == "all" else (a.module,)):
            df = write_rows(m)
            print(f"{common.DECISION_LOG.name}: {len(df)} rows ({(df['module'] == m).sum()} in module {m})")
        return 0
    if a.cmd == "validate":
        errs = validate(read_log())
        for lvl, e in sorted(common.read_freeze().items()):
            errs += [f"{lvl}: {k} has no prespecified row dated on or before {e['date']}"
                     for k in coverage(lvl, on_or_before=e["date"])]
        print("\n".join(errs) if errs else "decision log OK")
        return 1 if errs else 0
    if a.cmd == "coverage":
        miss = coverage(a.level)
        print("\n".join(miss) if miss else "all PRESPECIFIED keys have a prespecified row")
        return 1 if miss else 0
    if a.cmd == "freeze":
        e = write_freeze(a.level, a.note, supersede=a.supersede)
        print(f"{a.level} written: {e['hash'][:16]} ({e['date']})")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
