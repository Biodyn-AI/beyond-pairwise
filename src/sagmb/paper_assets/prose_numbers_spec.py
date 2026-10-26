"""Macro specifications of ``paper/sagmb/numbers.tex`` (rules in ``prose_numbers.py``).

Adapted from subproject 24 ``src/r2/paper_assets/prose_numbers_spec.py``.  The specification is split into
parts, one module ``numbers_<part>.py`` per stage or component with a ``specs()`` function (like the
decision-log rows in ``sagmb.decisions_<module>.py``), concatenated in :data:`PARTS` order (the manuscript
order).  A macro name is defined once over all parts (``prose_numbers.validate_names``).

Every entry names its source: a CSV of ``data/sagmb/tables`` with a row filter and a column (and an
aggregation where needed), a ``PRESPECIFIED`` constant, a frozen configuration value or code constant, an
expression over earlier macros, or a prespecified wording rule.  The constructors below keep the parts short.

Naming: ``\\n`` + topic + qualifier, letters only (``\\nBlockMinCells``); intervals ``Lo``/``Hi``; ranges
``Min``/``Max``; wording macros ``\\w`` + topic (``\\wCondSizeSzero``).  Write ``Szero``, ``Cone`` ... for
identifiers with digits (S0, C1), because LaTeX names cannot hold digits.

    cd repo && PYTHONPATH=src python -m sagmb.make_paper_assets numbers
"""
from __future__ import annotations

import importlib

from .prose_numbers import Num, bradley, tost  # noqa: F401  (re-exported for the parts)

PARTS = ("s0",)


def N(name: str, csv: str, query: str | None, col: str, fmt: str = "r2", **kw) -> Num:
    """A value (or aggregation) of a CSV column over the rows selected by ``query``."""
    return Num(name, csv=csv, query=query, col=col, fmt=fmt, **kw)


def C(name: str, const: str, fmt: str, **kw) -> Num:
    """A constant: ``PRESPECIFIED:<path>``, ``json:<file>:<key>`` or ``code:<file>:<NAME>``."""
    return Num(name, const=const, fmt=fmt, **kw)


def E(name: str, expr: str, fmt: str, **kw) -> Num:
    """An expression over earlier macros (``{nName}``)."""
    return Num(name, expr=expr, fmt=fmt, **kw)


def W(name: str, cases: list, otherwise: str | None = None, **kw) -> Num:
    """A wording macro: the text of the one case whose condition holds."""
    return Num(name, cases=cases, otherwise=otherwise, **kw)


def CI(name: str, csv: str, query: str | None, col: str, lo: str, hi: str, fmt: str = "r2", note: str = "",
       **kw) -> list[Num]:
    """Estimate and interval: macros ``name``, ``nameLo``, ``nameHi``."""
    return [N(name, csv, query, col, fmt, note=note, **kw),
            N(name + "Lo", csv, query, lo, fmt, note=(note + "; lower limit").strip("; "), **kw),
            N(name + "Hi", csv, query, hi, fmt, note=(note + "; upper limit").strip("; "), **kw)]


def RNG(name: str, csv: str, query: str | None, col: str, fmt: str = "r2", note: str = "", **kw) -> list[Num]:
    """Range over the selected rows: macros ``nameMin``, ``nameMax``."""
    return [N(name + "Min", csv, query, col, fmt, agg="min", note=note, **kw),
            N(name + "Max", csv, query, col, fmt, agg="max", note=note, **kw)]


def specs() -> list[Num]:
    out: list[Num] = []
    for part in PARTS:
        out += importlib.import_module(f"{__package__}.numbers_{part}").specs()
    return out
