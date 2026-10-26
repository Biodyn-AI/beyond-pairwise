"""Registry and builder of the manuscript tables (``paper/sagmb/tables/<name>.tex``).

    cd repo && PYTHONPATH=src python -m sagmb.make_paper_assets tables [NAME ...] [--out-dir DIR] [--check-latex]

Each entry of :data:`REGISTRY` maps a table name to a function that returns a rendered
:class:`textable.Table`; main tables are named ``tab_*``, supplementary tables ``tabS_*``.  Later stages add
their builders here (or in a module imported here).  The S0 entry ``tabS_decision_status`` summarises the
decision log by status, to exercise the machinery.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

from . import textable as X

# statuses of the decision log (sagmb.decisions.STATUSES) in reporting order, with their meaning
STATUS_MEANING = [
    ("prespecified", "fixed before any statistic of the stage it governs was seen"),
    ("author_decision", "decided by the author at a gate"),
    ("module_design", "implementation choice that does not depend on results"),
    ("sensitivity", "analysis reported alongside a primary one"),
    ("pre_freeze_look", "look at application data before the freeze that covers it"),
    ("post_hoc", "change made after results of the stage were seen"),
    ("superseded", "kept for the record, no longer in force"),
]


def tab_decision_status() -> X.Table:
    t = X.Table("tabS_decision_status", "Entries of the dated decision log by status.")
    df = t.read("analysis_decisions.csv", "all modules")
    body = []
    for status, meaning in STATUS_MEANING:
        sel = df[df["status"] == status]
        body.append([X.tex(status.replace("_", " ")), X.tex(meaning),
                     t.d(len(sel), "count", [(r, "status") for _, r in sel.iterrows()])])
    total = t.d(len(df), "count", [(r, "status") for _, r in df.iterrows()])
    body += [("midrule",), [r"\emph{All}", "", total]]
    head = "Status & Meaning & Entries" + t.footnote(r"Over all modules of \texttt{analysis\_decisions.csv}.")
    t.render(r"@{}lp{9cm}r@{}", [head], body)
    return t


REGISTRY: dict[str, Callable[[], X.Table]] = {
    "tabS_decision_status": tab_decision_status,
}


def build(names=None, write: bool = True, out_dir: Path | None = None) -> dict[str, X.Table]:
    """Build the selected tables (all by default); write them unless ``write`` is False."""
    names = list(REGISTRY) if not names else list(names)
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise KeyError(f"unknown tables {unknown}; known: {sorted(REGISTRY)}")
    out = {}
    for n in names:
        t = REGISTRY[n]()
        if t.name != n:
            raise ValueError(f"builder of {n} returned table {t.name}")
        if write:
            t.write(out_dir)
        out[n] = t
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sagmb.make_paper_assets tables")
    ap.add_argument("names", nargs="*", help="tables to build (default: all)")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--check-latex", action="store_true", help="compile every table standalone with pdflatex")
    a = ap.parse_args(argv)
    built = build(a.names, write=True, out_dir=a.out_dir)
    print(f"[tables] wrote {len(built)} tables: {', '.join(built) or '-'}")
    rc = 0
    if a.check_latex:
        res = X.compile_problems({n: t.tex for n, t in built.items()})
        if not res and built:
            print("[tables] pdflatex not found; LaTeX check skipped")
        for n, probs in res.items():
            if probs:
                rc = 1
                print(f"[tables] {n}: " + "; ".join(probs))
        if res and not rc:
            print(f"[tables] {len(res)} tables compile cleanly")
    return rc


if __name__ == "__main__":
    sys.exit(main())
