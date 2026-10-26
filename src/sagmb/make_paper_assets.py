"""Build and check the manuscript assets of the SAGMB paper from ``data/sagmb/tables/*.csv``.

Adapted from subproject 24 ``src/r2/make_paper_assets.py``.  Usage::

    cd repo && PYTHONPATH=src python -m sagmb.make_paper_assets numbers [--check]
    cd repo && PYTHONPATH=src python -m sagmb.make_paper_assets tables [NAME ...] [--out-dir DIR] [--check-latex]
    cd repo && PYTHONPATH=src python -m sagmb.make_paper_assets figures [NAME ...] [--out-dir DIR]
    cd repo && PYTHONPATH=src python -m sagmb.make_paper_assets refs [--check]
    cd repo && PYTHONPATH=src python -m sagmb.make_paper_assets check
    cd repo && PYTHONPATH=src python -m sagmb.make_paper_assets all

* ``numbers``  ``paper/sagmb/numbers.tex`` (one macro per number or wording choice, with provenance and
  guards) and ``outputs/sagmb/reports/binding_number_audit.csv``, then the number-binding rules
  (``--check``: write nothing, fail if ``numbers.tex`` is not current);
* ``tables``   ``paper/sagmb/tables/*.tex`` (``--check-latex``: compile each table with pdflatex);
* ``figures``  ``paper/sagmb/figures/*.{pdf,tif,eps}`` + alt text;
* ``refs``     ``paper/sagmb/references_main.tex`` and ``references_supplement.tex``: the entries of the curated
  ``references.tex`` that each document cites (``paper_assets/bibliography.py``; ``--check``: write nothing, fail
  if one is not current);
* ``check``    every rule of ``paper_assets/checker.py`` plus ``numbers --check`` (the submission gate: it also
  fails on draft markers such as ``\\TODO``);
* ``all``      tables, figures, refs, numbers: every generated asset (the command of the ``paper_assets`` stage of
  ``sagmb.stages``, also run by ``release_check``); it fails on a generation error or a number-binding problem,
  not on the format rules of ``check``.

The exit code is 1 if any step reports a problem.
"""
from __future__ import annotations

import sys

COMMANDS = ("numbers", "tables", "figures", "refs", "check", "all")


def _numbers(argv: list[str]) -> int:
    from .paper_assets import prose_numbers
    return prose_numbers.main(argv)


def _tables(argv: list[str]) -> int:
    from .paper_assets import tables
    return tables.main(argv)


def _figures(argv: list[str]) -> int:
    from .paper_assets import figures
    return figures.main(argv)


def _refs(argv: list[str]) -> int:
    from .paper_assets import bibliography
    return bibliography.main(argv)


def _check(argv: list[str]) -> int:
    from .paper_assets import checker, prose_numbers
    if argv:
        print(f"[check] takes no arguments: {argv}")
        return 2
    rc = prose_numbers.build(write=False, check_only=True, verbose=False)
    probs = [p for p in checker.check_paper() if p.kind not in prose_numbers.BINDING_KINDS]
    checker.report(probs, "[check]")
    return 1 if rc or probs else 0


RUN = {"numbers": _numbers, "tables": _tables, "figures": _figures, "refs": _refs, "check": _check}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd not in COMMANDS:
        print(f"unknown command {cmd!r}; one of {', '.join(COMMANDS)}\n")
        print(__doc__)
        return 2
    if cmd != "all":
        return int(RUN[cmd](rest) or 0)
    if rest:
        print(f"'all' takes no arguments: {rest}")
        return 2
    rc = 0
    for step in ("tables", "figures", "refs", "numbers"):
        rc |= int(RUN[step]([]) or 0)
    return rc


if __name__ == "__main__":
    sys.exit(main())
